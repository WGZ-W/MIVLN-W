"""Plan or execute a quota-aware HSSD collection batch from reviewed pairs.

Use the same work directory to reuse completed stages. An interrupted stage
gets a new attempt directory so partial runs remain available for diagnosis.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys

from scripts import benchmark_collection as collection
from scripts import hssd_gap_collection as gap
from scripts.benchmark_manifest import PROJECT_ROOT, read_json, sha256, within
from scripts.benchmark_splits import read_jsonl
from scripts.hssd_visual_dataset import require_disjoint
from scripts.public_inputs import write_json
from scripts.relatedness_geometry import pose_matches


def deficits(coverage, scene, timing="middle"):
    by_scene = (coverage["quota_by_scene"] if timing == "middle"
                else coverage.get("timing_variants", {}).get(timing, {}))
    data = by_scene.get(scene)
    return {f"{family}/{level}": data[family][level]["shortfall"] if data else target
            for family, levels in collection.QUOTAS.items() for level, target in levels.items()}


def existing_keys(cases, scene, config, timing="middle"):
    """Identify an exact scenario at this anchor. Direction and task type matter."""
    anchor = {"position": config["start_position"], "rotation_xyzw": config["start_rotation_xyzw"]}
    keys = set()
    for case in cases:
        if case["scene_group"] != scene or case["timing"] != timing:
            continue
        c, family = case["config"], case["task_type"]
        start = {"position": c["start_position"], "rotation_xyzw": c["start_rotation_xyzw"]}
        if not pose_matches(anchor, start):
            continue
        update = c["events"][0]["task_update"]
        keys.add((family, c["initial_goal"], update.get("new_goal") or update.get("subgoal")))
    return keys


def select(bank, remaining, existing, max_cases, reverse=False):
    """Round-robin over quota buckets and prefer a shared A across relation levels."""
    if max_cases < 1:
        raise ValueError("max_cases must be positive")
    descriptions = bank["descriptions"]
    if not set(bank["groups"]) <= set(gap.LEVELS):
        raise ValueError("Unknown relation level in candidate bank")
    pairs = {}
    for level in gap.LEVELS:
        for raw_a, raw_b, reason in bank["groups"].get(level, []):
            if not all(re.fullmatch(r"[0-9]+", value) for value in (raw_a, raw_b)) or not reason.strip():
                raise ValueError("Pair needs numeric target suffixes and a rationale")
            a, b = f"target_{raw_a}", f"target_{raw_b}"
            if a == b or any(not descriptions.get(g, "").strip() for g in (a, b)):
                raise ValueError(f"Pair needs two distinct reviewed descriptions: {a} -> {b}")
            if (a, b) in pairs:
                raise ValueError(f"Duplicate or conflicting reviewed pair: {a} -> {b}")
            pairs[a, b] = (level, reason)
    if reverse:
        for (a, b), (level, reason) in list(pairs.items()):
            if (b, a) in pairs and pairs[b, a][0] != level:
                raise ValueError(f"Conflicting reverse relation: {a}, {b}")
            pairs.setdefault((b, a), (level, "沿用已审核实例对的关联关系，交换原目标和介入目标。 " + reason))
    candidates = {bucket: [] for bucket in remaining}
    skipped_existing = 0
    for (a, b), (level, reason) in pairs.items():
        for family in gap.FAMILIES:
            key = family, a, b
            if key in existing:
                skipped_existing += 1
            else:
                candidates[f"{family}/{level}"].append((family, a, b, reason))
    cancels = bank.get("cancel_original_goals", [])
    if len(cancels) != len(set(cancels)):
        raise ValueError("Duplicate cancellation goal")
    for a in cancels:
        if not descriptions.get(a, "").strip():
            raise ValueError(f"Cancellation goal has no reviewed description: {a}")
        key = "cancel_task", a, None
        if key in existing:
            skipped_existing += 1
        else:
            candidates["cancel_task/not_applicable"].append((*key, ""))

    chosen, by_bucket = [], Counter()
    used_levels = {}
    while len(chosen) < max_cases:
        progress = False
        for bucket, pool in candidates.items():
            if len(chosen) == max_cases:
                break
            if by_bucket[bucket] >= remaining[bucket] or not pool:
                continue
            level = bucket.split("/")[1]
            # Shared starts make later geometry comparisons possible. Native
            # preparation measures those distances and records any mismatch.
            i = next((i for i, (_, a, _, _) in enumerate(pool)
                      if used_levels.get(a, set()) - {level, "not_applicable"}), 0)
            family, a, b, reason = pool.pop(i)
            chosen.append((family, level, a, b, reason))
            used_levels.setdefault(a, set()).add(level)
            by_bucket[bucket] += 1
            progress = True
        if not progress:
            break

    spec = {"scene_id": bank["scene_id"], "descriptions": descriptions,
            "reviewer": bank.get("reviewer", "Reviewed bank"),
            "review_source": "operator_supplied_reviewed_bank",
            "groups": {level: [] for level in gap.LEVELS},
            "task_types_by_pair": {}, "cancel_original_goals": []}
    for family, level, a, b, reason in chosen:
        if b is None:
            spec["cancel_original_goals"].append(a)
        else:
            key = f"{a}->{b}"
            if key not in spec["task_types_by_pair"]:
                spec["groups"][level].append([a.removeprefix("target_"), b.removeprefix("target_"), reason])
            spec["task_types_by_pair"].setdefault(key, []).append(family)
    report = {"requested_cases": len(chosen), "skipped_already_collected": skipped_existing,
              "by_bucket": {bucket: {"deficit": n, "selected": by_bucket[bucket],
                                      "available_after_selection": len(candidates[bucket]),
                                      "missing_from_bank": max(0, n-by_bucket[bucket]-len(candidates[bucket]))}
                            for bucket, n in remaining.items()},
              "selected": [{"task_type": family, "level": level, "initial_goal": a, "updated_goal": b}
                           for family, level, a, b, _ in chosen]}
    return spec, report


def plan(args):
    dataset, catalog, preview, bank = (p.resolve() for p in
                                        (args.input_dir, args.catalog, args.previews, args.reviewed_pairs))
    manifest = read_json(dataset / "manifest.json")
    if manifest["kind"] != collection.KIND:
        raise ValueError("Expected an HSSD intervention collection")
    for name in ("coverage.json", "private/cases.jsonl"):
        if sha256(within(dataset, name)) != manifest["output_files"][name]:
            raise ValueError(f"Collection index changed: {name}")
    config = read_json(catalog)["scene_config"]
    candidates = read_json(bank)
    if candidates["scene_id"] != config["scene_id"]:
        raise ValueError("Candidate bank and catalog refer to different scenes")
    scene = f"{config['scene_id']}@{config['scene_sha256']}"
    cases = read_jsonl(dataset / "private/cases.jsonl")
    timing = args.timing
    spec, report = select(candidates, deficits(read_json(dataset / "coverage.json"), scene, timing),
                          existing_keys(cases, scene, config, timing), args.max_cases, args.include_reverse)
    # The parent digest differentiates new batches that use the same candidate
    # bank. Preserve a deterministic name when resuming the same inputs.
    parent_sha, bank_sha = sha256(dataset / "manifest.json"), sha256(bank)
    batch = f"scene_{config['scene_id']}_auto_{parent_sha[:8]}_{bank_sha[:8]}"
    inputs = {"kind": "hssd_automatic_collection_request_v1", "batch": batch,
              "dataset": str(dataset), "parent_manifest_sha256": parent_sha,
              "bank": str(bank), "bank_sha256": bank_sha, "catalog": str(catalog), "catalog_sha256": sha256(catalog),
              "previews": str(preview), "previews_sha256": sha256(preview),
              "include_reverse": args.include_reverse, "max_cases": args.max_cases}
    # Preserve the default request and batch ID so completed middle
    # preparations still resume in their original work directories.
    if timing != "middle":
        batch += f"_{timing}"
        inputs.update(batch=batch, timing=timing)
    return inputs, spec, {**report, "scene_group": scene, "batch": batch, "timing": timing}


@contextmanager
def exclusive(work):
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Collection is already running in {work}") from error
        yield


def choose_attempt(work, stage, marker):
    """Reuse a completed stage. Keep incomplete attempts for troubleshooting."""
    attempts = sorted(work.glob(f"{stage}_[0-9][0-9][0-9]"))
    for path in reversed(attempts):
        if (path / marker).is_file():
            return path, True
    number = int(attempts[-1].name.rsplit("_", 1)[1]) + 1 if attempts else 1
    return work / f"{stage}_{number:03}", False


def invoke(module, *args):
    command = [sys.executable, "-B", "-m", module, *map(str, args)]
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


def collect(args):
    if args.workers < 1 or args.gpu_id < 0:
        raise ValueError("Workers must be positive and GPU ID nonnegative")
    request, spec, report = plan(args)
    timing = report["timing"]
    work = args.work_dir.resolve()
    require_disjoint(work, [args.input_dir, args.catalog.parent, args.previews.parent, args.reviewed_pairs])
    with exclusive(work):
        request_file, spec_file = work / "request.json", work / "selected_pairs.json"
        if request_file.exists():
            if read_json(request_file) != request or read_json(spec_file) != spec:
                raise ValueError("Inputs or selection changed; use a fresh work directory")
        else:
            if any(path.name != ".lock" for path in work.iterdir()):
                raise ValueError("Use an empty work directory for a new collection")
            write_json(spec_file, spec)
            write_json(work / "plan.json", report)
            write_json(request_file, request)
        if not report["requested_cases"]:
            write_json(work / "result.json", {"status": "nothing_to_collect", **report})
            print("No new eligible cases in the reviewed bank. See plan.json for quota gaps.", flush=True)
            return 0

        prepared, done = choose_attempt(work, "prepare", "manifest.json")
        if not done and invoke("scripts.hssd_gap_collection", "prepare", "--spec", spec_file,
                               "--catalog", request["catalog"], "--previews", request["previews"],
                               "--batch", request["batch"], "--timing", timing, "--output-dir", prepared):
            raise ValueError("CPU preparation failed; inspect the attempted stage")
        preparation = gap.load(prepared)
        if (preparation["sources"].get(str(spec_file)) != sha256(spec_file)
                or preparation.get("timing", "middle") != timing):
            raise ValueError("Saved preparation was built from another selection or timing")
        if not preparation["slots"] or args.prepare_only:
            state = "prepared" if preparation["slots"] else "no_prepared_cases"
            write_json(work / "result.json", {"status": state, "prepared_dir": str(prepared),
                       "timing": timing,
                       "slots": len(preparation["slots"]), "prepare_failures": preparation["prepare_failures"]})
            print(f"Status {state}. See {work / 'result.json'}", flush=True)
            return 0 if preparation["slots"] else 1

        run, done = choose_attempt(work, "run", "execution_status.json")
        if not done:
            collection.verify(args.input_dir.resolve())
            invoke("scripts.hssd_gap_collection", "run", "--input-dir", prepared, "--output-dir", run,
                   "--gpu-id", args.gpu_id, "--workers", args.workers)
            if not (run / "execution_status.json").is_file():
                raise ValueError("GPU run interrupted; resume to start a new attempt")
        audit, done = choose_attempt(work, "audit", "audit.json")
        if not done and invoke("scripts.hssd_gap_collection", "audit", "--input-dir", run, "--output-dir", audit):
            raise ValueError("CPU audit failed; inspect run and audit evidence")
        audited = read_json(audit / "audit.json")
        if Path(audited["source_run"]) != run or Path(audited["prepared_dir"]) != prepared:
            raise ValueError("Saved audit does not belong to the selected run")
        if not audited["accepted_cases"]:
            write_json(work / "result.json", {"status": "no_accepted_cases", "timing": timing,
                       "audit": str(audit / "audit.json"),
                       "selected_cases": report["requested_cases"], "shortfall": deficits(
                           read_json(args.input_dir / "coverage.json"), report["scene_group"], timing)})
            print("No accepted cases. See the audit before changing the candidate bank.", flush=True)
            return 1

        dataset, done = choose_attempt(work, "dataset", "manifest.json")
        if not done and invoke("scripts.hssd_merge_collection", "--input-dir", request["dataset"],
                               "--gap-audit", audit / "audit.json", "--output-dir", dataset):
            raise ValueError("Merge or verification failed")
        collection.verify(dataset)
        source = read_json(dataset / "manifest.json")["source_files"]
        if (source.get(str(audit / "audit.json")) != sha256(audit / "audit.json")
                or source.get(str(args.input_dir.resolve() / "manifest.json")) != request["parent_manifest_sha256"]):
            raise ValueError("Saved dataset does not belong to this collection request")
        added = read_json(dataset / "collection_status.json")["batches"][-1]["added_cases"]
        result = {"status": "merged", "timing": timing, "dataset": str(dataset), "audit": str(audit / "audit.json"),
                  "selected_cases": report["requested_cases"], "accepted_cases": audited["accepted_count"],
                  "added_cases": added,
                  "shortfall": deficits(read_json(dataset / "coverage.json"), report["scene_group"], timing)}
        write_json(work / "result.json", result)
        print(result, flush=True)
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "collect"):
        command = commands.add_parser(name)
        for path in ("input-dir", "catalog", "previews", "reviewed-pairs"):
            command.add_argument("--" + path, required=True, type=Path)
        command.add_argument("--max-cases", default=12, type=int)
        command.add_argument("--timing", choices=gap.REFERENCE_TIMINGS, default="middle",
                             help="Deliver before the action at 25%%, 50%% or 75%% of reference-route travel")
        command.add_argument("--include-reverse", action="store_true",
                             help="Allow reverse directions for reviewed symmetric relation labels")
        if name == "collect":
            command.add_argument("--work-dir", required=True, type=Path)
            command.add_argument("--gpu-id", default=0, type=int)
            command.add_argument("--workers", default=1, type=int)
            command.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(plan(args)[2], ensure_ascii=False, indent=2))
            return 0
        return collect(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"Automatic collection failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
