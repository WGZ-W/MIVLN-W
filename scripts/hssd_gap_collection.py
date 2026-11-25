"""Prepare and audit a versioned HSSD collection batch.

Each ordered relation gets one fixed middle prefix and two intervention types.
RGB collection uses the existing Habitat V backend and native replay audit.
The manually delegated review in the batch spec is recorded as agent review.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

from mivln import benchmark_navigation as nav
from scripts import hssd_targets as targets
from scripts import hssd_visual_navigation as visual
from scripts.benchmark_audit import snapshot
from scripts.benchmark_manifest import PROJECT_ROOT, read_json, sha256, within
from scripts.hssd_visual_dataset import disjoint_output
from scripts.public_inputs import write_json, write_lines
from scripts.relatedness_geometry import pose_matches
from scripts.strong_relatedness_navigation import validate_prefix
from scripts.strong_relatedness_pilot import FAMILIES, compare_distances, make_case, paired_distances, plan_new_prefix


OUTPUTS = PROJECT_ROOT / "outputs"
CATALOG = OUTPUTS / "hssd_reachable_catalog_001/catalog.json"
PREVIEWS = OUTPUTS / "hssd_reachable_previews_001/preview.json"
LEVELS = ("strong", "weak", "independent")
PREP_KIND = "hssd_gap_collection_preparation_v1"
RUN_KIND = "hssd_gap_collection_run_v1"
# Keep the audited first-scene preparations readable after adding scene inputs.
FIRST_SCENE_PREP_CODE = "721ac0aff2cd3f1e8a83ba0d41e869ce17cf24e3a0de273ec53ff745785ed1b4"


def evidence_roots(plan):
    """Protect original collection inputs and preview images from reuse as outputs."""
    return [Path(plan.get("source_catalog", CATALOG)).parent,
            Path(plan.get("source_previews", PREVIEWS)).parent, *map(Path, plan["sources"])]


def prepare(args):
    catalog_path, preview_path = args.catalog.resolve(), args.previews.resolve()
    spec, catalog, previews = map(read_json, (args.spec, catalog_path, preview_path))
    output = disjoint_output(args.output_dir, [args.spec, catalog_path.parent, preview_path.parent])
    scene = catalog["scene_config"]
    if (spec["scene_id"] != scene["scene_id"]
            or previews["candidate_identity"] != targets.candidate_identity(catalog)
            or previews["catalog_sha256"] != sha256(catalog_path)):
        raise ValueError("Spec, scene and preview identity must agree")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.batch):
        raise ValueError("Use letters, numbers, underscores or hyphens in the batch name")
    descriptions = spec["descriptions"]
    objects = {r["target_id"]: r for r in catalog["targets"]}
    source = {str(p.resolve()): sha256(p) for p in (args.spec, catalog_path, preview_path)}
    goals = set()
    pairs, ordered = [], set()
    for level in LEVELS:
        for i, (a, b, reason) in enumerate(spec["groups"][level], 1):
            a, b = f"target_{a}", f"target_{b}"
            if a == b or (a, b) in ordered:
                raise ValueError(f"Duplicate or self-directed candidate: {a} -> {b}")
            ordered.add((a, b))
            goals.update((a, b))
            pairs.append({"pair_id": f"{args.batch}_{level}_{i:02}", "level": level,
                          "initial_goal": a, "inserted_or_replacement_goal": b,
                          "initial_description_draft": descriptions[a], "updated_description_draft": descriptions[b],
                          "rationale": reason})
    if not pairs:
        raise ValueError("Empty collection spec")
    for key in goals:
        obj, record = objects[key], previews["targets"][key]
        targets.check_preview_record(record, key)
        if any(record[name] != obj[name] for name in ("stop_position", "template_id", "source_instance_index")):
            raise ValueError(f"Preview does not match {key}")
        obj["review"] = {"status": "approved", "reviewer": "Codex",
                         "description": descriptions[key], "scope": "delegated_target_reference_review",
                         "preview": {"path": str(preview_path), "sha256": source[str(preview_path)]}}
    targets.validate_catalog(catalog)
    # Reverse pilot tasks may already use the same scene, initial goal and
    # complete start pose. Reuse their base IDs so collection counts stay honest.
    known_bases = {}
    for name in ("pilot", "reverse", "living_dining"):
        directory = OUTPUTS / f"hssd_strong_{name}_prepare_001"
        for path in sorted((directory / "configs").glob("*.json")):
            c = read_json(path)
            if c["scene_id"] != scene["scene_id"] or c["scene_sha256"] != scene["scene_sha256"]:
                continue
            key = (c["initial_goal"], tuple(c["start_position"]), tuple(c["start_rotation_xyzw"]))
            if known_bases.setdefault(key, c["base_task_id"]) != c["base_task_id"]:
                raise ValueError(f"Existing base task identity conflict: {key}")
    cancel_goals = set(spec.get("cancel_original_goals", []))
    if cancel_goals - {p["initial_goal"] for p in pairs}:
        raise ValueError("Cancellation goals require a referenced A prefix in this batch")
    prefixes, geometry, configs, slots, failures = {}, {}, {}, [], []
    for pair in pairs:
        pair_id = pair["pair_id"]
        a, b = pair["initial_goal"], pair["inserted_or_replacement_goal"]
        points = {key: objects[key]["stop_position"] for key in (a, b)}
        replay = None
        try:
            if a not in prefixes:
                replay = visual.NativeReplay(scene)
                step, trace = plan_new_prefix(scene, points[a], replay)
                replay.close()
                replay = None
                prefixes[a] = {"actions": [row["action"] for row in trace[1:step+1]],
                               "pose_before_delivery": {name: trace[step][name] for name in ("position", "rotation_xyzw")},
                               "delivered_step": step, "reference_steps": len(trace)-1}
            prefix = prefixes[a]
            replay = visual.NativeReplay(scene)
            for action in prefix["actions"]:
                replay.act(action)
            if not pose_matches(replay.pose(), prefix["pose_before_delivery"]):
                raise ValueError("Native action replay differs from the reference prefix")
            geometry[pair_id] = paired_distances(replay, points[a], points[b])
            key = a, tuple(scene["start_position"]), tuple(scene["start_rotation_xyzw"])
            base = known_bases.get(key, f"{scene['scene_id']}@{scene['scene_sha256']}/gap_anchor_{a}")
            for family in FAMILIES:
                config = make_case(scene, pair, family, base, points, prefix["delivered_step"])
                config.update(execution_scope=visual.SCOPE, language_status="delegated_review",
                              terminal_alignment={"enabled": True, "yaw_tolerance_degrees": config["yaw_tolerance_degrees"],
                                                  "max_turn_actions": 24},
                              terminal_visibility={"enabled": True, "min_pixels": 64},
                              goal_metadata={g: {field: objects[g][field] for field in
                                                ("template_id", "source_instance_index", "category")} for g in (a, b)})
                case = config["episode_id"]
                configs[case] = config
                for condition in visual.CONDITIONS:
                    slots.append({"case_id": case, "relation_id": pair_id, "task_type": family,
                                  "level": pair["level"], "condition": condition,
                                  "directory": f"episodes/{case}/{condition}"})
                if family == "replacement" and a in cancel_goals:
                    # Cancellation reuses the same physical prefix and budget.
                    # The evaluator still measures A for the Ignore branch.
                    cancel_goals.remove(a)
                    case = f"{args.batch}_cancel_{a}_middle"
                    cancel = deepcopy(config)
                    cancel.update(episode_id=case, task_type="cancel_task", cancel_protocol="cancel_task_v1",
                                  goal_positions={a: points[a]}, goal_metadata={a: config["goal_metadata"][a]},
                                  events=[{"event_id": case + "_event", "utterance": "Cancel the task. Stop now.",
                                           "trigger": {"type": "step", "value": prefix["delivered_step"]},
                                           "task_update": {"operation": "cancel_task"}}])
                    configs[case] = nav.validate_case(cancel)
                    for condition in visual.CONDITIONS:
                        slots.append({"case_id": case, "relation_id": pair_id, "task_type": "cancel_task",
                                      "level": "not_applicable", "condition": condition,
                                      "directory": f"episodes/{case}/{condition}"})
        except (RuntimeError, ValueError) as error:
            failures.append({"pair_id": pair_id, "error": str(error)})
        finally:
            if replay is not None:
                replay.close()
    output.mkdir(parents=True)
    write_json(output / "catalog.json", catalog)
    catalog_path = output / "catalog.json"
    hashes = {}
    for case, config in configs.items():
        config["catalog_source"] = {"path": str(catalog_path), "sha256": sha256(catalog_path)}
        path = output / "configs" / (case + ".json")
        write_json(path, config)
        hashes[case] = sha256(path)
    # Record measured comparisons across levels on the same prefix. They are
    # diagnostics for the later controlled comparison, not a feasibility gate.
    comparisons = []
    for left in pairs:
        for right in pairs:
            l, r = left["pair_id"], right["pair_id"]
            if (l >= r or l not in geometry or r not in geometry or left["level"] == right["level"]
                    or left["initial_goal"] != right["initial_goal"]):
                continue
            comparisons.append({"pairs": [l, r], "metrics": {f: compare_distances(f, geometry[l], geometry[r])
                                                              for f in FAMILIES}})
    for a in sorted(cancel_goals):
        failures.append({"case_id": f"{args.batch}_cancel_{a}_middle", "error": "No usable A prefix"})
    write_json(output / "manifest.json", {"kind": PREP_KIND, "sources": source, "pairs": pairs, "slots": slots,
               "source_catalog": str(catalog_path), "source_previews": str(preview_path),
               "planned_cases": 2*len(pairs) + len(set(spec.get("cancel_original_goals", []))),
               "prefixes": prefixes, "geometry": geometry, "distance_comparisons": comparisons,
               "config_hashes": hashes, "catalog_sha256": sha256(catalog_path), "prepare_failures": failures,
               "review_source": "assistant_review_delegated_by_user", "code_sha256": sha256(Path(__file__))})
    print(f"Prepared {len(configs)} cases and {len(slots)} slots. Preparation failures: {failures}", flush=True)
    return 0


def load(directory):
    manifest = read_json(directory / "manifest.json")
    valid_code = (manifest["code_sha256"] == sha256(Path(__file__)) or
                  ("source_catalog" not in manifest and manifest["code_sha256"] == FIRST_SCENE_PREP_CODE))
    if (manifest["kind"] != PREP_KIND or not valid_code
            or manifest["catalog_sha256"] != sha256(directory / "catalog.json")):
        raise ValueError("Prepared code or catalog changed")
    for p, h in manifest["sources"].items():
        if sha256(p) != h:
            raise ValueError(f"Collection source changed: {p}")
    return manifest


def config_for(directory, manifest, slot):
    path = within(directory, f"configs/{slot['case_id']}.json")
    if sha256(path) != manifest["config_hashes"][slot["case_id"]]:
        raise ValueError("Prepared case config changed")
    return read_json(path)


def episode(args):
    directory = args.input_dir.resolve()
    plan = load(directory)
    slot = plan["slots"][args.slot]
    config = config_for(directory, plan, slot)
    output = disjoint_output(args.output_dir, [directory, *evidence_roots(plan)])
    output.mkdir(parents=True)
    prefix = plan["prefixes"][config["initial_goal"]]["actions"]
    backend = None
    try:
        backend = visual.HabitatBackend(config, args.gpu_id, output)
        policy = visual.OraclePolicy(config, backend, slot["condition"])

        def callback(request, assets):
            step = request["step"]
            if step >= len(prefix):
                return policy(request, assets)
            action = prefix[step]
            policy.trace.append({"step": step, "phase": "fixed_prefix", "action": action,
                                 "policy_goal": config["initial_goal"]})
            return json.dumps({"action": action})

        result = nav.run_episode(config, backend, callback)
        visual.write_result(output, config, result)
        write_lines(output / "private/policy_trace.jsonl", policy.trace)
        return int(result["interface_error"] is not None)
    except Exception as error:
        write_json(output / "private/slot_error.json", {"error": f"{type(error).__name__}: {error}"})
        return 1
    finally:
        if backend is not None:
            backend.close()


def run(args):
    directory = args.input_dir.resolve()
    plan = load(directory)
    output = disjoint_output(args.output_dir, [directory, *evidence_roots(plan)])
    (output / "logs").mkdir(parents=True)
    write_json(output / "manifest.json", {"kind": RUN_KIND, "prepared_dir": str(directory),
               "prepared_sha256": sha256(directory / "manifest.json"), "slots": plan["slots"], "gpu_id": args.gpu_id})

    def worker(item):
        i, slot = item
        path = within(output, slot["directory"])
        cmd = [sys.executable, "-B", "-m", "scripts.hssd_gap_collection", "episode", "--input-dir", str(directory),
               "--output-dir", str(path), "--gpu-id", str(args.gpu_id), "--slot", str(i)]
        with (output / "logs" / f"{i:03}.log").open("w", encoding="utf-8") as log:
            child = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"{i+1}/{len(plan['slots'])} {slot['case_id']} {slot['condition']} exit={child.returncode}", flush=True)
        return {"case_id": slot["case_id"], "condition": slot["condition"], "returncode": child.returncode}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(worker, enumerate(plan["slots"])))
    write_json(output / "execution_status.json", results)
    return int(any(row["returncode"] != 0 for row in results))


def audit(args):
    run_dir = args.input_dir.resolve()
    run_plan = read_json(run_dir / "manifest.json")
    directory = Path(run_plan["prepared_dir"])
    plan = load(directory)
    if (run_plan["kind"] != RUN_KIND or run_plan["slots"] != plan["slots"]
            or run_plan["prepared_sha256"] != sha256(directory / "manifest.json")):
        raise ValueError("Run roster differs from its preparation")
    statuses = read_json(run_dir / "execution_status.json")
    if len(statuses) != len(plan["slots"]):
        raise ValueError("Run status denominator is incomplete")
    output = disjoint_output(args.output_dir, [run_dir, directory, *evidence_roots(plan)])
    roots = {"run": run_dir, "prepared": directory}
    before = snapshot(roots)
    traces, invalid_relations, rows = {}, set(), []
    for slot, status in zip(plan["slots"], statuses):
        row = {**slot, "passed": False, "task_success": False}
        try:
            if (status["returncode"] != 0 or status["case_id"] != slot["case_id"]
                    or status["condition"] != slot["condition"]):
                raise ValueError(f"Execution failed or absent: {status}")
            config = config_for(directory, plan, slot)
            result, trace = visual.audit_episode(within(run_dir, slot["directory"]), config)
            row.update(result)
            k = config["events"][0]["trigger"]["value"]
            record = validate_prefix(plan["prefixes"][config["initial_goal"]], k, trace)
            relation = slot["relation_id"]
            if traces.setdefault(relation, record) != record:
                invalid_relations.add(relation)
                raise ValueError("Physical or RGB prefix differs between the four branches")
            at_a = nav.goal_complete(config, trace["trajectory"][-1]["measurements"], config["initial_goal"])
            valid = result["evidence_valid"] and result["intervention_received"] and result["stopped_step"] is not None
            valid = valid and not result["semantic_violations"] and result["interface_error"] is None
            expected = result["task_success"] if slot["condition"] == "oracle" else not result["task_success"] and at_a
            row["passed"] = bool(valid and expected)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as error:
            row.update(error=str(error), passed=False)
        rows.append(row)
    accepted_cases = sorted({row["case_id"] for row in rows if row["relation_id"] not in invalid_relations
                             and all(r["passed"] for r in rows if r["case_id"] == row["case_id"])})
    after = snapshot(roots)
    if after != before:
        raise ValueError("Source trees changed during audit")
    write_json(output / "audit.json", {"kind": "hssd_gap_collection_audit_v1", "source_run": str(run_dir),
               "prepared_dir": str(directory), "rows": rows, "accepted_cases": accepted_cases,
               "prepare_failures": plan["prepare_failures"], "invalid_prefix_relations": sorted(invalid_relations),
               "accepted_count": len(accepted_cases), "source_files": before})
    print(f"Accepted {len(accepted_cases)} of {plan.get('planned_cases', len(plan['pairs'])*2)} planned cases", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    prep = cmds.add_parser("prepare")
    prep.add_argument("--spec", required=True, type=Path)
    prep.add_argument("--batch", default="gap01")
    prep.add_argument("--catalog", type=Path, default=CATALOG)
    prep.add_argument("--previews", type=Path, default=PREVIEWS)
    for name in ("run", "episode", "audit"):
        command = cmds.add_parser(name)
        command.add_argument("--input-dir", required=True, type=Path)
        if name != "audit":
            command.add_argument("--gpu-id", default=0, type=int)
        if name == "episode":
            command.add_argument("--slot", required=True, type=int)
        if name == "run":
            command.add_argument("--workers", default=1, type=int)
    for command in (prep, cmds.choices["run"], cmds.choices["episode"], cmds.choices["audit"]):
        command.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    return {"prepare": prepare, "run": run, "episode": episode, "audit": audit}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
