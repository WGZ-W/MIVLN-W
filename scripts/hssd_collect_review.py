"""Collect ten paired-target cases per HSSD scene and export human review evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import partial
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from scripts import annotate_relatedness as annotation
from scripts import hssd_collect_all as batch
from scripts import hssd_pair_panorama as panorama
from scripts.benchmark_manifest import PROJECT_ROOT, read_json, sha256
from scripts.benchmark_splits import read_jsonl
from scripts.hssd_batch_reachability import DEFAULT_DATASET
from scripts.hssd_visual_dataset import disjoint_output
from scripts.public_inputs import write_json, write_lines
from scripts.render_relatedness_layouts import render_layouts


FAMILIES = ("replacement", "subgoal")
PER_FAMILY = 5
QUOTAS = {"strong": 4, "weak": 4, "independent": 2}


def collection_spec(catalog, preview, *, reserve_pairs):
    """Choose stable instance pairs over a range of spatial separations."""
    height, width = catalog["scene_config"]["resolution"]
    candidates = [row for row in catalog["targets"]
                  if row["category"] not in ("", "unknown")
                  and row["geometry"]["anchor_distance_m"] >= 2
                  and 64 <= preview["targets"].get(row["target_id"], {}).get("same_category_pixels", 0)
                  < height * width]
    candidates.sort(key=lambda row: (row["geometry"]["anchor_distance_m"], row["target_id"]))
    if len(candidates) < 3:
        raise ValueError("Fewer than three usable target instances with close-ups")
    options = []
    for index, a in enumerate(candidates):
        for b in candidates[index + 1:]:
            distance = math.dist(a["stop_position"], b["stop_position"])
            if a["category"] != b["category"] and distance >= 1:
                options.append((distance, a["target_id"], b["target_id"]))
    options.sort()
    if not options:
        raise ValueError("No usable pair with distinct categories and stopping points")
    amount = min(len(options), PER_FAMILY + reserve_pairs)
    # Interleave near, intermediate and far thirds. This samples different
    # geometry without assigning relationship labels from distance.
    buckets = [options[i * len(options) // 3:(i + 1) * len(options) // 3] for i in range(3)]
    selected = []
    while len(selected) < amount:
        for bucket in buckets:
            if bucket and len(selected) < amount:
                selected.append(bucket.pop(len(bucket) // 2))
    by_category = defaultdict(list)
    for row in candidates:
        by_category[row["category"].replace("_", " ")].append(row["target_id"])
    descriptions = {}
    for name, target_ids in by_category.items():
        for rank, target_id in enumerate(target_ids, 1):
            # These drafts distinguish instances for automatic collection.
            # The rank follows the catalog's measured stop distance from the
            # shared start. Human language review is still pending.
            descriptions[target_id] = (f"the {name}" if len(target_ids) == 1 else
                                       f"the {name} ranked {rank} by walking distance from the start")
    return {"scene_id": catalog["scene_config"]["scene_id"],
            "review_source": batch.UNREVIEWED_PILOT, "reviewer": "automatic candidate selection",
            "descriptions": descriptions,
            "groups": {"unclassified": [[a.removeprefix("target_"), b.removeprefix("target_"),
                                         f"Distinct categories; stop separation {distance:.2f} m."]
                                        for distance, a, b in selected]},
            "cancel_original_goals": []}


def audited_pairs(audit):
    """Retain audited reserves until their relationship has been reviewed."""
    accepted = set(audit["accepted_cases"])
    groups = defaultdict(dict)
    for row in audit["rows"]:
        if row["condition"] == "oracle" and row["case_id"] in accepted and row["task_type"] in FAMILIES:
            group = groups[row["relation_id"]]
            if row["task_type"] in group:
                raise ValueError("Duplicate audited task family for the same pair")
            group[row["task_type"]] = row
    return [(identity, [group[family] for family in FAMILIES if family in group])
            for identity, group in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))]


def export_inputs(scene, source, output):
    audit_path = Path(source["audit"])
    audit = read_json(audit_path)
    preview = Path(source["attempt"]) / "assets/previews/preview.json"
    views = annotation.load_views(preview)
    pairs = []
    for identity, selected in audited_pairs(audit):
        configs = [read_json(Path(audit["source_run"]) / row["directory"] / "private/config.json")
                   for row in selected]
        first = configs[0]
        update = first["events"][0]["task_update"]
        a, b = first["initial_goal"], update.get("new_goal") or update["subgoal"]
        for config in configs:
            candidate = config["events"][0]["task_update"]
            if (config["scene_id"], config["scene_sha256"], config["initial_goal"],
                candidate.get("new_goal") or candidate.get("subgoal")) != (scene, views[0]["scene_sha256"], a, b):
                raise ValueError(f"Audited task does not match preview evidence: {identity}")
        pair = annotation.build_pair(identity, views, a, b, metadata=first["goal_metadata"])
        pair["cases"] = [
            {"case_id": row["case_id"], "task_type": row["task_type"],
             "oracle_dir": str(Path(audit["source_run"]) / row["directory"]),
             "ignore_dir": str(Path(audit["source_run"]) / Path(row["directory"]).parent / "ignore")}
            for row in selected
        ]
        pairs.append(pair)
    write_json(output / "pairs.json", {"kind": "hssd_relatedness_inputs_v1", "pairs": pairs,
               "sources": {str(path): sha256(path) for path in (audit_path, preview)}})
    return views, pairs


def export_panoramas(views, pairs, output, gpu_id):
    import habitat_sim
    from scripts.run_navigation import make_configuration, load_navigation_mesh

    config, source_targets, _ = views
    config = {**config, "resolution": [panorama.SIZE] * 2, "semantic_sensor": True}
    scene_path = (PROJECT_ROOT / config["scene"]).resolve()
    config["scene"] = str(scene_path)
    native = make_configuration(config, scene_path, gpu_id)
    for sensor in native.agents[0].sensor_specifications:
        sensor.hfov = 90
    output.mkdir()
    records = {}
    with habitat_sim.Simulator(native) as sim:
        load_navigation_mesh(sim.pathfinder, config)
        for number, pair in enumerate(pairs, 1):
            identity = pair["pair_id"]
            try:
                image, record = panorama.capture(sim, config, pair, source_targets)
                path = output / f"pair_{number:04d}.png"
                image.save(path)
                records[identity] = {**record, "path": str(path), "sha256": sha256(path)}
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                records[identity] = {"error": str(error)}
    write_json(output / "panoramas.json", records)
    return records


def write_review(output, pairs, layouts, panoramas, predictions):
    fields = ("pair_id", "case_ids", "target_a", "target_b", "label_proposal", "model_reason",
              "prediction_status", "layout", "panorama", "panorama_error", "panorama_a_visible", "panorama_b_visible",
              "reviewed_label", "reviewer", "review_note")
    index = ["# 关联性人工审核", "", "请结合两个目标近景、A/B 俯视定位和 RGB 全景检查模型建议。"
             "审核结果填入 review.csv 的 reviewed_label，备注可填在 review_note。", ""]

    def relative(binding):
        return os.path.relpath(binding["path"], output) if binding.get("path") else ""

    with (output / "review.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for pair in pairs:
            identity = pair["pair_id"]
            prediction = predictions.get(identity, {})
            locations = panoramas.get(identity, {})
            images = {"layout": relative(layouts.get(identity, {})), "panorama": relative(locations)}
            visible = locations.get("positions", {})
            writer.writerow({"pair_id": identity, "case_ids": " ".join(row["case_id"] for row in pair["cases"]),
                             "target_a": pair["a"]["target_id"], "target_b": pair["b"]["target_id"],
                             "label_proposal": prediction.get("label", ""), "model_reason": prediction.get("reason", ""),
                             "prediction_status": prediction.get("status", "missing"), **images,
                             "panorama_error": locations.get("error", ""),
                             "panorama_a_visible": bool(visible.get("a")) if visible else "",
                             "panorama_b_visible": bool(visible.get("b")) if visible else ""})
            index.extend([f"## {identity}", "",
                          f"A — {pair['a']['name']} ({pair['a']['target_id']}) · "
                          f"B — {pair['b']['name']} ({pair['b']['target_id']})", ""])
            for label, path in {**images, "A 近景": relative(pair["a"]["rgb"]),
                                "B 近景": relative(pair["b"]["rgb"])}.items():
                if path:
                    index.extend([f"![{label}]({path})", ""])
    (output / "review_index.md").write_text("\n".join(index), encoding="utf-8")


def review(args):
    summary = read_json(args.collection_dir / "summary.json")
    request = read_json(args.collection_dir / "request.json")
    if summary["review_source"] != batch.UNREVIEWED_PILOT or request.get("cases_per_family") != PER_FAMILY:
        raise ValueError("Use a ten-case collection from this entry point")
    scenes = summary["scenes"]
    if unknown := set(args.scene_id) - set(scenes):
        raise ValueError(f"Unknown collected scenes: {', '.join(sorted(unknown))}")
    output = disjoint_output(args.output_dir, [args.collection_dir])
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for scene, source in scenes.items():
        if args.scene_id and scene not in args.scene_id:
            continue
        report = reports[scene] = {"candidate_cases": 0, "target_by_relatedness": QUOTAS,
                                   "review_pairs": 0, "prelabelled_pairs": 0, "panoramas_with_both": 0,
                                   "errors": {}, "collection_status": source["status"]}
        try:
            if source.get("audit") and source["accepted_cases"]:
                folder = output / scene
                views, pairs = export_inputs(scene, source, folder / "inputs")
                count = sum(len(pair["cases"]) for pair in pairs)
                report.update(candidate_cases=count, review_pairs=len(pairs))
                if pairs:
                    review_scene(folder, views, pairs, report, args)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as error:
            report["errors"]["review"] = str(error)
        write_json(output / "summary.json", reports)
        print(f"{scene}: {report['candidate_cases']} candidate cases, {report['prelabelled_pairs']} prelabels",
              flush=True)
    return 0


def review_scene(folder, views, pairs, report, args):
    inputs = folder / "inputs"
    layouts, panoramas, predictions = {}, {}, {}
    try:
        render_layouts(inputs, folder / "layouts")
        layouts = read_json(folder / "layouts/layouts.json")["images"]
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as error:
        report["errors"]["layouts"] = str(error)
    try:
        panoramas = export_panoramas(views, pairs, folder / "panoramas", args.gpu_id)
        report["panoramas_with_both"] = sum(all(row.get("positions", {}).get(role) for role in ("a", "b"))
                                             for row in panoramas.values())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as error:
        report["errors"]["panoramas"] = str(error)
    try:
        annotation.predict(SimpleNamespace(input_dir=inputs, output_dir=folder / "predictions",
                                           mode="visual_geometry", base_url=args.base_url,
                                           model=args.model, timeout=args.timeout))
        predictions = {row["pair_id"]: row for row in read_jsonl(folder / "predictions/predictions.jsonl")}
        report["prelabelled_pairs"] = sum(row.get("label") in annotation.LEVELS for row in predictions.values())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        report["errors"]["predictions"] = str(error)
    write_review(folder, pairs, layouts, panoramas, predictions)


def select_reviewed_cases(pairs, rows):
    """Apply the quotas to task cases using only explicit human labels."""
    reviews = {row["pair_id"]: row for row in rows}
    if len(reviews) != len(rows) or set(reviews) != {pair["pair_id"] for pair in pairs}:
        raise ValueError("The review CSV must contain one row per exported pair")
    available = {level: {family: [] for family in FAMILIES} for level in QUOTAS}
    pending = 0
    case_ids = set()
    for pair in pairs:
        identity = pair["pair_id"]
        review_row = reviews[identity]
        label = review_row["reviewed_label"]
        cases = pair["cases"]
        ids = [case["case_id"] for case in cases]
        if (ids != review_row["case_ids"].split() or len(ids) != len(set(ids))
                or case_ids.intersection(ids)):
            raise ValueError(f"Unexpected cases for review pair {identity}")
        case_ids.update(ids)
        if label in ("", "needs_review"):
            pending += len(cases)
            continue
        if label not in QUOTAS:
            raise ValueError(f"Unknown human label for {identity}: {label}")
        for case in cases:
            available[label][case["task_type"]].append({
                **case, "pair_id": identity, "scene_id": pair["scene_id"],
                "target_a": pair["a"]["target_id"], "target_b": pair["b"]["target_id"],
                "relatedness_level": label, "relatedness_source": "human_review",
                "review_note": review_row.get("review_note", ""),
            })

    selected, coverage = [], {}
    family_counts = dict.fromkeys(FAMILIES, 0)
    for level, quota in QUOTAS.items():
        queues = available[level]
        count = sum(map(len, queues.values()))
        chosen = dict.fromkeys(FAMILIES, 0)
        # First give each family an equal share of each quota. When one
        # family lacks candidates, fill it from the same relationship class.
        for _ in range(min(count, quota)):
            family = min((f for f in FAMILIES if queues[f]),
                         key=lambda f: (chosen[f], family_counts[f], FAMILIES.index(f)))
            selected.append(queues[family].pop(0))
            chosen[family] += 1
            family_counts[family] += 1
        coverage[level] = {"target": quota, "reviewed_available": count,
                           "selected": sum(chosen.values()), "shortfall": max(0, quota - count),
                           "by_task_type": chosen}
    return selected, {"by_relatedness": coverage, "by_task_type": family_counts,
                      "selected_cases": len(selected), "pending_cases": pending,
                      "quota_met": len(selected) == sum(QUOTAS.values())}


def finalize(args):
    from scripts.hssd_review_web import ReviewStore

    store = ReviewStore(args.review_dir)
    catalog = store.catalog()
    known = set(catalog["collection"]) | {row["id"] for row in catalog["scenes"]}
    if unknown := set(args.scene_id) - known:
        raise ValueError(f"Unknown review scenes: {', '.join(sorted(unknown))}")
    scenes = sorted(set(args.scene_id) or known)
    if not scenes:
        raise ValueError("No review scenes found")
    output = disjoint_output(args.output_dir, [args.review_dir])
    output.mkdir(parents=True, exist_ok=False)
    selected, reports = [], {}
    for scene in scenes:
        folder = store.root / scene
        pair_path, csv_path = folder / "inputs/pairs.json", folder / "review.csv"
        pairs, rows, source = [], [], {}
        if csv_path.is_file():
            source = {str(path): sha256(path) for path in (pair_path, csv_path)}
            package = read_json(pair_path)
            if package["kind"] != "hssd_relatedness_inputs_v1":
                raise ValueError(f"Unsupported review package for {scene}")
            pairs = package["pairs"]
            if any(pair["scene_id"] != scene for pair in pairs):
                raise ValueError(f"Foreign scene in review inputs for {scene}")
            _, _, rows = store.table(scene)
            if any(sha256(Path(path)) != digest for path, digest in source.items()):
                raise ValueError(f"Review files changed while reading scene {scene}")
        cases, report = select_reviewed_cases(pairs, rows)
        reports[scene] = {**report, "sources": source}
        selected.extend(cases)
    write_lines(output / "cases.jsonl", selected)
    write_json(output / "summary.json", {"target_by_relatedness": QUOTAS,
                                         "selected_cases": len(selected), "scenes": reports})
    print(f"Selected {len(selected)} cases across {len(scenes)} scenes. See {output / 'summary.json'}")
    return 0 if all(report["quota_met"] for report in reports.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="Collect Oracle/Ignore trajectories and run the existing audit")
    collect.add_argument("--inventory", type=Path, default=PROJECT_ROOT / "outputs/hssd_scene_inventory_001/scenes.json")
    collect.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASET)
    collect.add_argument("--seed", type=int, default=42)
    collect.add_argument("--limit", type=int)
    collect.add_argument("--scene-id", action="append", default=[], help="Collect only these scene IDs; repeatable")
    collect.add_argument("--reserve-pairs", type=int, default=3)
    devices = collect.add_mutually_exclusive_group()
    devices.add_argument("--gpu-id", type=int, default=0, help="Collect sequentially on one GPU")
    devices.add_argument("--gpu-ids", type=int, nargs="+",
                         help="Collect scenes in parallel, one scene per GPU, e.g. --gpu-ids 0 1 3")
    audit = commands.add_parser("review", help="Build Qwen proposals and editable review evidence")
    audit.add_argument("--collection-dir", type=Path, required=True)
    audit.add_argument("--scene-id", action="append", default=[])
    audit.add_argument("--base-url", default="http://127.0.0.1:8017/v1")
    audit.add_argument("--model", default="qwen3.5-9b")
    audit.add_argument("--timeout", type=float, default=120)
    audit.add_argument("--gpu-id", type=int, default=0)
    for command in (collect, audit):
        command.add_argument("--output-dir", type=Path, required=True)
    selection = commands.add_parser("finalize", help="Select 4 strong, 4 weak and 2 independent human-reviewed cases per scene")
    selection.add_argument("--review-dir", type=Path, required=True)
    selection.add_argument("--scene-id", action="append", default=[])
    selection.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    gpu_ids = getattr(args, "gpu_ids", None) or [getattr(args, "gpu_id", 0)]
    if any(gpu < 0 for gpu in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        parser.error("GPU IDs must be unique and nonnegative")
    try:
        if args.command == "finalize":
            return finalize(args)
        if args.command == "review":
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                parser.error("Timeout must be positive and finite")
            return review(args)
        if min(args.seed, args.reserve_pairs) < 0 or (args.limit is not None and args.limit < 1):
            parser.error("Seed and reserve pairs must be nonnegative; limit must be positive")
        return batch.collect(args, partial(collection_spec, reserve_pairs=args.reserve_pairs),
                             cases_per_family=PER_FAMILY, reserve_pairs=args.reserve_pairs)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        print(f"HSSD reviewed collection failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
