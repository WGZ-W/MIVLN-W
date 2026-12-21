"""Collect a small, unreviewed navigation pilot for each complete local scene."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

from scripts.benchmark_manifest import PROJECT_ROOT, read_json, sha256
from scripts.hssd_collect import exclusive
from scripts.hssd_gap_collection import UNREVIEWED_PILOT
from scripts.hssd_visual_dataset import require_disjoint
from scripts.public_inputs import write_json


def pilot_spec(catalog, preview):
    """Choose distinct metadata categories with usable close-up evidence."""
    scene = catalog["scene_config"]
    height, width = scene["resolution"]
    usable = []
    for target in catalog["targets"]:
        frame = preview["targets"].get(target["target_id"], {})
        if (target["category"] in ("unknown", "") or target["geometry"]["anchor_distance_m"] < 2
                or not 64 <= frame.get("same_category_pixels", 0) < height * width):
            continue
        usable.append(target)
    usable.sort(key=lambda target: (target["geometry"]["anchor_distance_m"], target["target_id"]))
    # Keep original A close enough for a quick smoke run. Pick a B from a
    # distinct category with a separate stop, plus a third catalog reference.
    distinct = {}
    for target in usable:
        distinct.setdefault(target["category"], target)
    if len(distinct) < 3:
        raise ValueError("Fewer than three distinct usable target categories")
    a = next(iter(distinct.values()))
    b = next((target for target in usable if target["category"] != a["category"]
              and math.dist(a["stop_position"], target["stop_position"]) >= 1), None)
    if b is None:
        raise ValueError("No separate second goal for the pilot")
    spare = next(target for category, target in distinct.items()
                 if category not in (a["category"], b["category"]))
    a_id, b_id = a["target_id"], b["target_id"]
    return {"scene_id": scene["scene_id"], "review_source": UNREVIEWED_PILOT,
            "reviewer": "automatic metadata selection; human review pending",
            "descriptions": {target["target_id"]: "the " + target["category"].replace("_", " ")
                             for target in (a, b, spare)},
            "groups": {"unclassified": [[a_id.removeprefix("target_"), b_id.removeprefix("target_"),
                                         "Distinct categories and separate sampled stop poses."]]},
            "cancel_original_goals": [a_id]}


def run_scene(row, output, args, spec_builder=pilot_spec):
    """Run the existing scene and gap commands; keep failures with their logs."""
    scene = row["scene_id"]
    directory = output / scene
    directory.mkdir(exist_ok=True)
    # A stopped or unsuccessful attempt is preserved. New attempts never
    # overwrite reference evidence, even if the script was interrupted.
    number = max((int(path.name.removeprefix("attempt_")) for path in directory.glob("attempt_*")
                  if path.name.removeprefix("attempt_").isdigit()), default=0) + 1
    attempt = directory / f"attempt_{number:03}"
    attempt.mkdir()
    assets, prepared, run, audit = (attempt / name for name in ("assets", "prepared", "run", "audit"))
    spec_path, log_path = attempt / "pilot_spec.json", attempt / "commands.log"
    result = {"attempt": str(attempt), "log": str(log_path), "planned_cases": 0,
              "accepted_cases": 0, "run_dir": None, "audit": None, "error": None}
    env = {**os.environ, "HSSD_PYTHON": sys.executable, "HSSD_GPU_ID": str(args.gpu_id),
           "HSSD_SEED": str(args.seed), "HSSD_SCENE_WORK_DIR": str(assets),
           "HSSD_DATASET_CONFIG": str(args.dataset_config)}

    def command(stage, *values, check=True):
        with log_path.open("a", encoding="utf-8") as log:
            print(f"\n[{stage}]", file=log, flush=True)
            child = subprocess.run(list(map(str, values)), cwd=PROJECT_ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, check=False)
        if check and child.returncode:
            raise ValueError(f"{stage} exited with status {child.returncode}")

    gap = (sys.executable, "-B", "-m", "scripts.hssd_gap_collection")
    try:
        command("scene preparation", "bash", PROJECT_ROOT / "scripts/collect_hssd_scene.sh",
                "prepare", scene, f"pilot_{number:03}")
        catalog, preview = assets / "catalog/catalog.json", assets / "previews/preview.json"
        write_json(spec_path, spec_builder(read_json(catalog), read_json(preview)))
        command("case preparation", *gap, "prepare", "--spec", spec_path, "--catalog", catalog,
                "--previews", preview, "--batch", f"all_{scene}", "--timing", "middle",
                "--output-dir", prepared)
        manifest = read_json(prepared / "manifest.json")
        result["planned_cases"] = manifest["planned_cases"]
        if not manifest["slots"]:
            raise ValueError(f"No runnable cases: {manifest['prepare_failures']}")
        # Audit the roster even if some individual episode commands failed.
        command("navigation", *gap, "run", "--input-dir", prepared, "--gpu-id", args.gpu_id,
                "--output-dir", run, check=False)
        result["run_dir"] = str(run)
        command("audit", *gap, "audit", "--input-dir", run, "--output-dir", audit)
        audit_file = audit / "audit.json"
        accepted = read_json(audit_file)["accepted_count"]
        status = "collected" if accepted == manifest["planned_cases"] else "partial" if accepted else "failed"
        result.update(status=status, accepted_cases=accepted, audit=str(audit_file))
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.update(status="failed", error=str(error))
    write_json(attempt / "result.json", result)
    return result


def collect(args, spec_builder=pilot_spec, *, cases_per_family=None, reserve_pairs=None):
    inventory = args.inventory.resolve()
    output = args.output_dir.resolve()
    args.dataset_config = args.dataset_config.resolve(strict=True)
    require_disjoint(output, [inventory, args.dataset_config.parent])
    entries = read_json(inventory)
    scene_ids = [entry["scene_id"] for entry in entries]
    if (not scene_ids or len(scene_ids) != len(set(scene_ids))
            or any(not re.fullmatch(r"[0-9]+(_[0-9]+)?", scene) for scene in scene_ids)):
        raise ValueError("Expected unique HSSD scene IDs from the local asset inventory")
    eligible = [entry for entry in entries if entry["status"] == "complete"]
    gpu_ids = tuple(getattr(args, "gpu_ids", None) or (args.gpu_id,))
    if any(gpu < 0 for gpu in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("GPU IDs must be unique and nonnegative")
    # Bind the denominator and collection settings, while allowing a trial
    # limit to be lifted and the job to move to another available GPU.
    request = {"inventory": str(inventory), "inventory_sha256": sha256(inventory),
               "dataset_config": str(args.dataset_config), "dataset_sha256": sha256(args.dataset_config),
               "seed": args.seed, "review_source": UNREVIEWED_PILOT}
    if cases_per_family is not None:
        request.update(cases_per_family=cases_per_family, reserve_pairs=reserve_pairs)
    with exclusive(output):
        request_path, summary_path = output / "request.json", output / "summary.json"
        if request_path.exists():
            if read_json(request_path) != request:
                raise ValueError("Collection inputs changed. Choose a fresh output directory.")
        else:
            if any(path.name != ".lock" for path in output.iterdir()):
                raise ValueError("Use an empty directory for a new scene collection.")
            write_json(request_path, request)
        reports = (read_json(summary_path)["scenes"] if summary_path.exists() else
                   {entry["scene_id"]: {"status": "pending" if entry["status"] == "complete" else "skipped_assets",
                                        "asset_status": entry["status"], "accepted_cases": 0}
                    for entry in entries})

        active_scenes = {}

        def save():
            # Leave the previous resume state readable if writing is interrupted.
            pending = summary_path.with_suffix(".pending.json")
            write_json(pending, {"review_source": UNREVIEWED_PILOT, "release_ready": False,
                       "planned_scenes": len(entries), "complete_assets": len(eligible),
                       "by_status": dict(Counter(row["status"] for row in reports.values())),
                       "accepted_cases": sum(row["accepted_cases"] for row in reports.values()),
                       "active_scenes": active_scenes,
                       **({"selected_cases": sum(row.get("selected_count", 0) for row in reports.values()),
                           "target_cases_per_scene": 2 * cases_per_family}
                          if cases_per_family is not None else {}),
                       "scenes": reports})
            pending.replace(summary_path)

        save()
        wanted = set(getattr(args, "scene_id", ()))
        if unknown := wanted - set(scene_ids):
            raise ValueError(f"Unknown scene IDs: {', '.join(sorted(unknown))}")
        selected = [entry for entry in eligible if not wanted or entry["scene_id"] in wanted][:args.limit]
        todo = [entry for entry in selected if reports[entry["scene_id"]]["status"] != "collected"]

        def run_entry(entry, gpu):
            # Each worker writes only its own scene subtree. The dispatcher
            # holds the existing output lock and owns all summary updates.
            worker_args = SimpleNamespace(**{**vars(args), "gpu_id": gpu})
            if spec_builder is pilot_spec:
                return run_scene(entry, output, worker_args)
            return run_scene(entry, output, worker_args, spec_builder)

        def record(entry, gpu, result):
            scene = entry["scene_id"]
            previous = reports[scene]
            if cases_per_family is not None and result["audit"]:
                audit = read_json(Path(result["audit"]))
                counts = Counter(row["task_type"] for row in audit["rows"]
                                 if row["condition"] == "oracle" and row["case_id"] in audit["accepted_cases"])
                result["selected_count"] = sum(min(counts[family], cases_per_family)
                                               for family in ("replacement", "subgoal"))
                result["status"] = ("collected" if result["selected_count"] == 2 * cases_per_family
                                    else "partial" if result["selected_count"] else "failed")
            # Keep the successful subset if a retry has less usable evidence.
            if (result.get("selected_count", result["accepted_cases"])
                    >= previous.get("selected_count", previous["accepted_cases"])):
                reports[scene] = {"asset_status": "complete", **result}
            active_scenes.pop(scene)
            save()
            print(f"{scene} GPU {gpu}: {result['status']}, {result['accepted_cases']} accepted cases", flush=True)

        def begin(index, entry, gpu):
            scene = entry["scene_id"]
            active_scenes[scene] = gpu
            print(f"[{index}/{len(todo)}] {scene}: collecting on GPU {gpu}", flush=True)

        if len(gpu_ids) == 1:
            gpu = gpu_ids[0]
            for index, entry in enumerate(todo, 1):
                begin(index, entry, gpu)
                save()
                record(entry, gpu, run_entry(entry, gpu))
        elif todo:
            # Keep at most one scene per GPU in flight. A freed GPU
            # immediately takes the next unfinished scene in inventory order.
            remaining = iter(enumerate(todo, 1))
            with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
                pending = {}

                def submit_next(gpu):
                    item = next(remaining, None)
                    if item is not None:
                        index, entry = item
                        begin(index, entry, gpu)
                        pending[pool.submit(run_entry, entry, gpu)] = entry, gpu

                for gpu in gpu_ids:
                    submit_next(gpu)
                save()
                while pending:
                    finished = next(as_completed(pending))
                    entry, gpu = pending.pop(finished)
                    record(entry, gpu, finished.result())
                    submit_next(gpu)
                    save()
        print(f"See {summary_path}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=PROJECT_ROOT / "outputs/hssd_scene_inventory_001/scenes.json")
    parser.add_argument("--dataset-config", type=Path,
                        default=PROJECT_ROOT / "data/versioned_data/hssd-hab/hssd-hab.scene_dataset_config.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Only attempt the first N asset-complete scenes")
    args = parser.parse_args()
    if args.gpu_id < 0 or args.seed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("GPU ID and seed must be nonnegative; limit must be positive")
    try:
        return collect(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"HSSD collection failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
