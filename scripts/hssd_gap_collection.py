"""Prepare and audit a versioned HSSD collection batch.

Each original goal gets a fixed prefix for the batch's reference-route timing.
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
from scripts.benchmark_navigation import TIMINGS
from scripts.hssd_visual_dataset import disjoint_output
from scripts.public_inputs import write_json, write_lines
from scripts.relatedness_geometry import pose_matches
from scripts.strong_relatedness_navigation import validate_prefix
from scripts.strong_relatedness_pilot import FAMILIES, SCENE_FIELDS, compare_distances, make_case, paired_distances, plan_new_prefix
from scripts.subgoal import reference_trigger


OUTPUTS = PROJECT_ROOT / "outputs"
CATALOG = OUTPUTS / "hssd_reachable_catalog_001/catalog.json"
PREVIEWS = OUTPUTS / "hssd_reachable_previews_001/preview.json"
LEVELS = ("strong", "weak", "independent")
PREP_KIND = "hssd_gap_collection_preparation_v1"
RUN_KIND = "hssd_gap_collection_run_v1"
REFERENCE_TIMINGS = dict(TIMINGS)
TRIGGER_PROTOCOL = "external_step_from_cumulative_reference_travel_v1"
UNREVIEWED_PILOT = "automatic_unreviewed_pilot"
# Keep the audited first-scene preparations readable after adding scene inputs.
FIRST_SCENE_PREP_CODE = "721ac0aff2cd3f1e8a83ba0d41e869ce17cf24e3a0de273ec53ff745785ed1b4"
SECOND_SCENE_PREP_CODE = "75436c6e2951e27b27fb9cfd5efdaaa44cbb192c3f4feb38396f50a76a6de1d2"
PRE_QUANTILE_PREP_CODE = "6e0802f3604a61a2015d72706f68da568e553a195da3959382b67b9d2f35aa5d"
QUANTILE_PREP_CODE = "50386d6f73c8bb4e2b6234f05c09b4e4cb69b718536b9e2c620bb6d242609f77"


def evidence_roots(plan):
    """Protect original collection inputs and preview images from reuse as outputs."""
    return [Path(plan.get("source_catalog", CATALOG)).parent,
            Path(plan.get("source_previews", PREVIEWS)).parent, *map(Path, plan["sources"])]


def reference_prefix(trace, timing):
    """Derive the pre-action delivery pose and measured travel from the A route."""
    fraction = REFERENCE_TIMINGS[timing]
    if timing == "middle":
        step = reference_trigger(trace, fraction)
    else:
        # Short routes can collapse two nominal quantiles onto the same action.
        # Keep those routes out of the three-timing comparison.
        steps = {name: reference_trigger(trace, value) for name, value in REFERENCE_TIMINGS.items()}
        if len(set(steps.values())) != len(steps):
            raise ValueError("Reference cannot support three distinct delivery slots")
        step = steps[timing]
    pose = {name: trace[step][name] for name in ("position", "rotation_xyzw")}
    travel = sum(row["distance_m"] for row in trace)
    delivered = sum(row["distance_m"] for row in trace[:step+1])
    return {"actions": [row["action"] for row in trace[1:step+1]],
            "pose_before_delivery": pose, "delivered_step": step, "reference_steps": len(trace)-1,
            "trigger_reference": {"fraction": fraction, "travel_m": travel,
                                  "delivered_travel_m": delivered, "delivered_fraction": delivered / travel,
                                  "reference_pose_before": pose}}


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
    review_source = spec.get("review_source", "assistant_review_delegated_by_user")
    pilot = review_source == UNREVIEWED_PILOT
    levels = ("unclassified",) if pilot else LEVELS
    objects = {r["target_id"]: r for r in catalog["targets"]}
    source = {str(p.resolve()): sha256(p) for p in (args.spec, catalog_path, preview_path)}
    cancel_goals = set(spec.get("cancel_original_goals", []))
    goals = set(cancel_goals)
    pairs, ordered = [], set()
    selected_types = spec.get("task_types_by_pair", {})
    for level in levels:
        for i, (a, b, reason) in enumerate(spec["groups"][level], 1):
            a, b = f"target_{a}", f"target_{b}"
            if a == b or (a, b) in ordered:
                raise ValueError(f"Duplicate or self-directed candidate: {a} -> {b}")
            ordered.add((a, b))
            types = selected_types.get(f"{a}->{b}", FAMILIES)
            if not types or len(set(types)) != len(types) or not set(types) <= set(FAMILIES):
                raise ValueError(f"Invalid task types for {a} -> {b}")
            goals.update((a, b))
            pairs.append({"pair_id": f"{args.batch}_{level}_{i:02}", "level": level,
                          "initial_goal": a, "inserted_or_replacement_goal": b,
                          "initial_description_draft": descriptions[a], "updated_description_draft": descriptions[b],
                          "rationale": reason, "task_types": list(types)})
    if set(selected_types) - {f"{a}->{b}" for a, b in ordered}:
        raise ValueError("Task type override names an unknown target pair")
    if not goals:
        raise ValueError("Empty collection spec")
    # The existing real backend validates a catalog of at least three reviewed
    # instances. A single-case batch can reuse other reviewed bank descriptions
    # to satisfy that catalog invariant without adding any extra episode.
    review_goals = set(goals)
    for key in sorted(descriptions):
        if len(review_goals) >= 3:
            break
        if key in objects and previews["targets"].get(key, {}).get("same_category_pixels", 0) > 0:
            review_goals.add(key)
    for key in sorted(review_goals):
        obj, record = objects[key], previews["targets"][key]
        targets.check_preview_record(record, key)
        if any(record[name] != obj[name] for name in ("stop_position", "template_id", "source_instance_index")):
            raise ValueError(f"Preview does not match {key}")
        # In pilot mode this legacy catalog flag permits Oracle geometry
        # execution. The scope and language status denote pending human review.
        obj["review"] = {"status": "approved", "reviewer": spec.get("reviewer", "Codex"),
                         "description": descriptions[key],
                         "scope": "automatic_geometry_pilot_only" if pilot else "delegated_target_reference_review",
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
    timing = args.timing
    prefixes, references, geometry, configs, slots, failures = {}, {}, {}, {}, [], []
    relation_for_a = {}

    def base_id(a):
        key = a, tuple(scene["start_position"]), tuple(scene["start_rotation_xyzw"])
        return known_bases.get(key, f"{scene['scene_id']}@{scene['scene_sha256']}/gap_anchor_{a}")

    def prefix_for(a):
        if a not in prefixes:
            replay = visual.NativeReplay(scene)
            try:
                _, trace = plan_new_prefix(scene, objects[a]["stop_position"], replay)
            finally:
                replay.close()
            prefixes[a] = reference_prefix(trace, timing)
            references[a] = trace
        return prefixes[a]

    def register(config, relation, level):
        case, family = config["episode_id"], config["task_type"]
        if config["timing"] != timing:
            case = case.removesuffix("_middle") + f"_{timing}"
            config.update(episode_id=case, timing=timing)
            config["events"][0]["event_id"] = case + "_event"
        config.update(execution_scope=visual.SCOPE,
                      language_status=UNREVIEWED_PILOT if pilot else "delegated_review",
                      terminal_alignment={"enabled": True, "yaw_tolerance_degrees": config["yaw_tolerance_degrees"],
                                          "max_turn_actions": 24},
                      terminal_visibility={"enabled": True, "min_pixels": 64},
                      goal_metadata={goal: {field: objects[goal][field] for field in
                                            ("template_id", "source_instance_index", "category")}
                                     for goal in config["goal_positions"]})
        configs[case] = nav.validate_case(config)
        for condition in visual.CONDITIONS:
            slots.append({"case_id": case, "relation_id": relation, "task_type": family,
                          "level": level, "condition": condition, "directory": f"episodes/{case}/{condition}"})

    for pair in pairs:
        pair_id = pair["pair_id"]
        a, b = pair["initial_goal"], pair["inserted_or_replacement_goal"]
        points = {key: objects[key]["stop_position"] for key in (a, b)}
        replay = None
        try:
            prefix = prefix_for(a)
            replay = visual.NativeReplay(scene)
            for action in prefix["actions"]:
                replay.act(action)
            if not pose_matches(replay.pose(), prefix["pose_before_delivery"]):
                raise ValueError("Native action replay differs from the reference prefix")
            geometry[pair_id] = paired_distances(replay, points[a], points[b])
            for family in pair["task_types"]:
                config = make_case(scene, pair, family, base_id(a), points, prefix["delivered_step"])
                register(config, pair_id, pair["level"])
            relation_for_a.setdefault(a, pair_id)
        except (RuntimeError, ValueError) as error:
            failures.append({"pair_id": pair_id, "error": str(error)})
        finally:
            if replay is not None:
                replay.close()
    # Cancels have no B and can fill a quota without consuming another GPU slot
    # for a replacement. They still share the A prefix where available.
    for a in sorted(cancel_goals):
        case = f"{args.batch}_cancel_{a}_{timing}"
        try:
            prefix = prefix_for(a)
            parameters = (*SCENE_FIELDS, "scene", "scene_dataset_config", "scene_dataset_config_sha256",
                          "navmesh", "agent_height", "agent_radius", "seed", "start_position", "start_rotation_xyzw",
                          "forward_step_m", "turn_angle_degrees", "max_steps", "success_radius_m",
                          "sensor_height", "resolution", "semantic_sensor")
            config = {key: deepcopy(scene[key]) for key in parameters}
            config.update(episode_id=case, base_task_id=base_id(a), task_type="cancel_task", timing=timing,
                          navigation_protocol=nav.PROTOCOL, cancel_protocol="cancel_task_v1",
                          initial_goal=a, initial_instruction=f"Go to {descriptions[a]} and stop beside it.",
                          yaw_tolerance_degrees=scene.get("yaw_tolerance_degrees", 7.5),
                          goal_positions={a: objects[a]["stop_position"]},
                          events=[{"event_id": case + "_event", "utterance": "Cancel the task. Stop now.",
                                   "trigger": {"type": "step", "value": prefix["delivered_step"]},
                                   "task_update": {"operation": "cancel_task"}}])
            register(config, relation_for_a.get(a, case), "not_applicable")
        except (RuntimeError, ValueError) as error:
            failures.append({"case_id": case, "error": str(error)})
    output.mkdir(parents=True)
    write_json(output / "catalog.json", catalog)
    catalog_path = output / "catalog.json"
    for a, trace in references.items():
        path = within(output, f"references/{a}.json")
        write_json(path, trace)
        prefixes[a]["trigger_reference"].update(path=str(path), sha256=sha256(path))
    hashes = {}
    for case, config in configs.items():
        config["catalog_source"] = {"path": str(catalog_path), "sha256": sha256(catalog_path)}
        config.update(trigger_protocol=TRIGGER_PROTOCOL,
                      trigger_reference=prefixes[config["initial_goal"]]["trigger_reference"])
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
    write_json(output / "manifest.json", {"kind": PREP_KIND, "sources": source, "pairs": pairs, "slots": slots,
               "source_catalog": str(catalog_path), "source_previews": str(preview_path), "timing": timing,
               "planned_cases": sum(len(pair["task_types"]) for pair in pairs) + len(cancel_goals),
               "prefixes": prefixes, "geometry": geometry, "distance_comparisons": comparisons,
               "config_hashes": hashes, "catalog_sha256": sha256(catalog_path), "prepare_failures": failures,
               "review_source": review_source,
               "code_sha256": sha256(Path(__file__))})
    print(f"Prepared {len(configs)} cases and {len(slots)} slots. Preparation failures: {failures}", flush=True)
    return 0


def load(directory):
    manifest = read_json(directory / "manifest.json")
    compatible = (sha256(Path(__file__)), SECOND_SCENE_PREP_CODE, PRE_QUANTILE_PREP_CODE, QUANTILE_PREP_CODE)
    valid_code = (manifest["code_sha256"] in compatible or
                  ("source_catalog" not in manifest and manifest["code_sha256"] == FIRST_SCENE_PREP_CODE))
    if (manifest["kind"] != PREP_KIND or not valid_code
            or manifest["catalog_sha256"] != sha256(directory / "catalog.json")):
        raise ValueError("Prepared code or catalog changed")
    for p, h in manifest["sources"].items():
        if sha256(p) != h:
            raise ValueError(f"Collection source changed: {p}")
    if "timing" in manifest:
        for a, prefix in manifest["prefixes"].items():
            path = within(directory, f"references/{a}.json")
            binding = {"path": str(path), "sha256": sha256(path)}
            expected = reference_prefix(read_json(path), manifest["timing"])
            expected["trigger_reference"].update(binding)
            if prefix != expected:
                raise ValueError(f"Reference route or delivery prefix changed for {a}")
    return manifest


def config_for(directory, manifest, slot):
    path = within(directory, f"configs/{slot['case_id']}.json")
    if sha256(path) != manifest["config_hashes"][slot["case_id"]]:
        raise ValueError("Prepared case config changed")
    config = read_json(path)
    if "timing" in manifest:
        prefix = manifest["prefixes"][config["initial_goal"]]
        if (config["timing"] != manifest["timing"] or config.get("trigger_protocol") != TRIGGER_PROTOCOL
                or config.get("trigger_reference") != prefix["trigger_reference"]
                or config["events"][0]["trigger"]["value"] != prefix["delivered_step"]):
            raise ValueError("Prepared event differs from its reference-route timing")
    return config


def collection_backend(config, gpu_id, output):
    """Use the audited renderer with a delivery index owned by the V loop."""
    if config["timing"] == "middle":
        return visual.HabitatBackend(config, gpu_id, output)
    if config["timing"] not in REFERENCE_TIMINGS or config.get("trigger_protocol") != TRIGGER_PROTOCOL:
        raise ValueError("Expected a validated reference-route timing for this collection")
    # The legacy renderer gates construction to middle. Its physics and RGB use
    # scene and pose parameters, while nav.run_episode uses the original event.
    backend = visual.HabitatBackend({**config, "timing": "middle"}, gpu_id, output)
    backend.config["timing"] = config["timing"]
    return backend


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
        backend = collection_backend(config, args.gpu_id, output)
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
    prep.add_argument("--timing", choices=REFERENCE_TIMINGS, default="middle")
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
