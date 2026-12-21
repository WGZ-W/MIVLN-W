"""Append independently audited runs to a new evaluator-side collection version."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from scripts import benchmark_collection as collection
from scripts import strong_relatedness_navigation as strong
from scripts.benchmark_audit import snapshot
from scripts.benchmark_manifest import read_json, sha256, within
from scripts.benchmark_splits import read_jsonl
from scripts.hssd_gap_collection import UNREVIEWED_PILOT, load
from scripts.hssd_visual_dataset import disjoint_output
from scripts.public_inputs import write_json, write_lines


def signature(case):
    """Detect repeated physical tasks independently of the display IDs."""
    config = case["config"]
    event = config["events"][0]
    return (case["scene_group"], tuple(config["start_position"]), tuple(config["start_rotation_xyzw"]),
            config["initial_goal"], config["task_type"], event["trigger"]["value"],
            tuple(sorted(event["task_update"].items())))


def merge(args):
    collection.verify(args.input_dir)
    cases = read_jsonl(args.input_dir / "private/cases.jsonl")
    episodes = read_jsonl(args.input_dir / "private/episodes.jsonl")
    # Original cases retain priority when a later review offers the same task.
    seen = {signature(case) for case in cases}
    counts = Counter((case["scene_group"], case["timing"], case["task_type"], case["relatedness_level"])
                     for case in cases)
    sources = dict(read_json(args.input_dir / "manifest.json")["source_files"])
    parent = args.input_dir.resolve() / "manifest.json"
    sources[str(parent)] = sha256(parent)
    protected = [args.input_dir, *map(Path, [row["episode_dir"] for row in episodes])]
    accepted_batches, rejected = [], []

    def add_rows(rows, allowed, run_dir, files, levels, label_provenance, audit_path):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["case_id"]].append(row)
        selected = 0
        expected = {row["case_id"] for row in rows}
        if not set(allowed) <= expected:
            raise ValueError("Audited accepted IDs differ from run roster")
        for name, group in grouped.items():
            if name not in allowed:
                rejected.append({"case_id": name, "audit": str(audit_path), "reason": "not_accepted_by_audit"})
                continue
            if len(group) != 2 or {r["condition"] for r in group} != {"oracle", "ignore"} or not all(r["passed"] for r in group):
                raise ValueError(f"Accepted case does not have two passing branch records: {name}")
            config = read_json(within(run_dir, group[0]["directory"]) / "private/config.json")
            scene = f"{config['scene_id']}@{config['scene_sha256']}"
            ident = f"{scene}/{name}"
            case = {"case_id": ident, "source_case_id": name, "base_task_id": config["base_task_id"],
                    "scene_group": scene, "scene_id": config["scene_id"], "scene_sha256": config["scene_sha256"],
                    "task_type": config["task_type"], "relatedness_level": levels[name],
                    "label_provenance": label_provenance, "timing": config["timing"], "split": "unassigned",
                    "config": config}
            key = signature(case)
            if key in seen:
                rejected.append({"case_id": name, "audit": str(audit_path), "reason": "duplicate_physical_case"})
                continue
            bucket = scene, case["timing"], case["task_type"], case["relatedness_level"]
            if counts[bucket] >= collection.QUOTAS[case["task_type"]][case["relatedness_level"]]:
                rejected.append({"case_id": name, "audit": str(audit_path), "reason": "accepted_reserve_beyond_quota"})
                continue
            seen.add(key)
            counts[bucket] += 1
            cases.append(case)
            selected += 1
            for row in group:
                folder = within(run_dir, row["directory"])
                condition = row["condition"]
                episodes.append({"episode_id": f"{ident}/{condition}", "case_id": ident, "condition": condition,
                                 "accepted": True, "task_success": row["task_success"],
                                 "episode_dir": str(folder), "files_sha256": collection.members(folder, files, run_dir),
                                 "metrics": row})
        sources[str(audit_path)] = sha256(audit_path)
        accepted_batches.append({"audit": str(audit_path), "added_cases": selected})

    for run_arg, audit_arg in args.strong_batch:
        run_dir, audit_path = Path(run_arg).resolve(), Path(audit_arg).resolve()
        prepared = Path(read_json(run_dir / "manifest.json")["prepared_dir"])
        roots = {"run": run_dir, "prepared": prepared}
        before = snapshot(roots)
        report = strong.check_run(run_dir)
        if before != snapshot(roots) or read_json(audit_path) != {**report, "audited_files_unchanged": True}:
            raise ValueError(f"Strong batch does not match its native audit: {run_dir}")
        allowed = {row["case_id"] for row in report["episodes"]
                   if report["passed"]}
        add_rows(report["episodes"], allowed, run_dir, before["run"],
                 {name: "strong" for name in allowed}, "approved_instance_relation_with_delegated_language_review", audit_path)
        protected += [run_dir, prepared, audit_path.parent]
    for audit_arg in args.gap_audit:
        audit_path = audit_arg.resolve()
        report = read_json(audit_path)
        run_dir, prepared = Path(report["source_run"]), Path(report["prepared_dir"])
        plan = load(prepared)
        if plan.get("review_source") == UNREVIEWED_PILOT:
            raise ValueError(f"Unreviewed pilot runs belong in their own index: {audit_path}")
        if (report["kind"] != "hssd_gap_collection_audit_v1"
                or snapshot({"run": run_dir, "prepared": prepared}) != report["source_files"]):
            raise ValueError(f"Collection run no longer matches its audited bytes: {run_dir}")
        if "timing" in plan:
            # Preserve the reference evidence in the merged index so later
            # read-only verification can detect changes to the timing source.
            for prefix in plan["prefixes"].values():
                reference = prefix["trigger_reference"]
                sources[reference["path"]] = reference["sha256"]
        levels = {row["case_id"]: row["level"] for row in plan["slots"]}
        provenance = ("operator_supplied_reviewed_bank" if plan.get("review_source") == "operator_supplied_reviewed_bank"
                      else "delegated_instance_and_language_review")
        add_rows(report["rows"], report["accepted_cases"], run_dir, report["source_files"]["run"],
                 levels, provenance, audit_path)
        rejected.extend({**failure, "audit": str(audit_path), "reason": "prepare_failed"}
                        for failure in report["prepare_failures"])
        protected += [run_dir, prepared, audit_path.parent]
    bases, coverage = collection.inventory(cases, episodes)
    gaps = {scene: sum(cell["shortfall"] for levels in types.values() for cell in levels.values())
            for scene, types in coverage["quota_by_scene"].items()}
    gap = sum(gaps.values())
    output = disjoint_output(args.output_dir, protected)
    output.mkdir(parents=True)
    write_lines(output / "base_tasks.jsonl", bases)
    write_lines(output / "private/cases.jsonl", cases)
    write_lines(output / "private/episodes.jsonl", episodes)
    write_json(output / "coverage.json", coverage)
    write_json(output / "collection_status.json",
               {"scene_quota_met": gap == 0, "shortfall": gap, "shortfall_by_scene": gaps,
                "batches": accepted_batches, "excluded": rejected})
    names = ("base_tasks.jsonl", "private/cases.jsonl", "private/episodes.jsonl", "coverage.json", "collection_status.json")
    write_json(output / "manifest.json", {"kind": collection.KIND, "visibility": "evaluator_only",
               "source_files": sources, "output_files": {name: sha256(output / name) for name in names},
               "code_sha256": sha256(Path(__file__))})
    collection.verify(output)
    print(f"Collected {len(cases)} cases and {len(episodes)} audited episodes. Quota shortfall: {gap}.", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strong-batch", nargs=2, action="append", metavar=("RUN_DIR", "AUDIT_JSON"), default=[])
    parser.add_argument("--gap-audit", type=Path, action="append", default=[])
    return merge(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
