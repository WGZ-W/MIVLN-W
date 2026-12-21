"""Inventory every local HSSD scene and count reachable runtime object instances."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import sys

from scripts.benchmark_manifest import PROJECT_ROOT, read_json
from scripts.check_hssd import export_objects, inspect_assets
from scripts.hssd_reachability import coverage, inventory, sample_stop
from scripts.hssd_visual_dataset import disjoint_output
from scripts.public_inputs import write_json


DEFAULT_DATASET = PROJECT_ROOT / "data/versioned_data/hssd-hab/hssd-hab.scene_dataset_config.json"
SCENE_SUFFIX = ".scene_instance.json"
FIELDS = ("scene_id", "status", "declared_rigid_instances", "runtime_rigid_instances",
          "reachable_instances", "no_stopping_point_found", "sampling_errors",
          "source_mapping_ambiguous", "error")


def runtime_inventory(path, scene_id, classes, source, args):
    """Build a furniture-aware navmesh without cameras or navigation episodes."""
    import habitat_sim
    import numpy as np

    configuration = habitat_sim.SimulatorConfiguration()
    configuration.scene_dataset_config_file = str(path)
    configuration.scene_id = scene_id
    configuration.create_renderer = False
    configuration.enable_physics = True
    agent = habitat_sim.agent.AgentConfiguration()
    agent.height, agent.radius = args.agent_height, args.agent_radius
    with habitat_sim.Simulator(habitat_sim.Configuration(configuration, [agent])) as sim:
        settings = habitat_sim.NavMeshSettings()
        settings.set_defaults()
        settings.agent_height, settings.agent_radius = agent.height, agent.radius
        settings.include_static_objects = True
        mesh = sim.pathfinder
        if not sim.recompute_navmesh(mesh, settings) or not mesh.is_loaded or mesh.num_islands < 1:
            raise RuntimeError("Failed to build furniture-aware navigation mesh")
        mesh.seed(args.seed)
        island = max(range(mesh.num_islands), key=mesh.island_area)
        anchor = np.asarray(mesh.get_random_navigable_point(island_index=island), dtype=np.float32)
        if not np.isfinite(anchor).all() or not mesh.is_navigable(anchor):
            raise RuntimeError("Failed to find a navigable start on the largest island")

        # Runtime IDs are unique within this scene load. Check all runtime
        # instances, including repeated templates, exactly once.
        objects = export_objects(sim, classes, source)
        for obj in objects:
            try:
                obj["geometry"] = sample_stop(mesh, obj, anchor)
                obj["status"] = "reachable" if obj["geometry"] else "no_stopping_point_found"
                obj["error"] = None
            except (ValueError, RuntimeError, KeyError, TypeError) as error:
                obj.update(status="error", error=str(error), geometry=None)
        return anchor.tolist(), island, objects


def inspect_scene(path, result, args):
    """Keep the source roster even when a mesh or object dependency is missing."""
    scene_id = result["scene_id"]
    scene = read_json(path)
    declared = scene.get("object_instances", [])
    result["declared_rigid_instances"] = len(declared)
    assets, resolved, _, classes = inspect_assets(args.dataset_config, scene_id)
    by_index = {obj["source_instance_index"]: obj for obj in resolved}
    source = [by_index.get(index, {"source_instance_index": index,
                                 "template_id": Path(obj["template_name"]).name.removesuffix(".object_config.json"),
                                 "category": "unknown"})
              for index, obj in enumerate(declared)]
    record = {"stage": scene.get("stage_instance"),
              "articulated_instances": scene.get("articulated_object_instances", []),
              "asset_audit": assets, "source_instances": source, "runtime_instances": None}
    if not assets["passed"]:
        result.update(status="assets_incomplete", error=f"{len(assets['issues'])} asset issues")
        return record
    try:
        anchor, island, objects = runtime_inventory(args.dataset_config, scene_id, classes, source, args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        result.update(status="error", error=str(error))
        return record

    def cached_geometry(obj):
        if obj["status"] == "error":
            raise ValueError(obj["error"])
        return obj["geometry"]

    counts = Counter(obj["status"] for obj in objects)
    by_category = {}
    for obj in objects:
        by_category.setdefault(obj["category"], Counter())[obj["status"]] += 1
    mappings = inventory(source, objects, cached_geometry)
    mapping_counts = coverage(mappings)["by_status"]
    # Equal counts alone could conceal one missing and one extra template.
    roster_matches = (Counter(obj["template_id"] for obj in source) ==
                      Counter(obj["template_id"] for obj in objects))
    result.update(status="checked" if roster_matches and not counts["error"] else "partial",
                  runtime_rigid_instances=len(objects), reachable_instances=counts["reachable"],
                  no_stopping_point_found=counts["no_stopping_point_found"], sampling_errors=counts["error"],
                  source_mapping_ambiguous=mapping_counts["mapping_ambiguous"],
                  error=None if roster_matches else "Source and runtime template counts differ")
    record.update(anchor_position=anchor, anchor_island=island, runtime_instances=objects,
                  source_reachability=mappings, source_by_status=mapping_counts,
                  runtime_by_category=by_category,
                  runtime_matches_source_template_counts=roster_matches)
    return record


def save_progress(output, rows, args):
    statuses = Counter(row["status"] for row in rows)
    accounted = [row for row in rows if row["reachable_instances"] is not None]
    write_json(output / "summary.json", {
        "scope": "runtime_rigid_instances_largest_island_single_anchor_same_floor_sampled_stop",
        "dataset_config": str(args.dataset_config), "seed": args.seed,
        "agent_height_m": args.agent_height, "agent_radius_m": args.agent_radius,
        "selected_scenes": len(rows), "by_status": dict(statuses),
        "scenes_with_runtime_counts": len(accounted),
        "confirmed_reachable_runtime_instances": sum(row["reachable_instances"] for row in accounted),
        "scenes": rows,
    })


def run(args):
    # Discover directly from dataset configs so scenes absent from older
    # collection manifests are also included.
    args.dataset_config = args.dataset_config.resolve()
    if not args.dataset_config.is_file():
        raise ValueError(f"Dataset configuration missing: {args.dataset_config}")
    paths = sorted((args.dataset_config.parent / "scenes").glob(f"*{SCENE_SUFFIX}"))
    known = {path.name.removesuffix(SCENE_SUFFIX) for path in paths}
    if unknown := set(args.scene_id) - known:
        raise ValueError(f"Unknown scene IDs: {', '.join(sorted(unknown))}")
    if args.scene_id:
        paths = [path for path in paths if path.name.removesuffix(SCENE_SUFFIX) in args.scene_id]
    if not paths:
        raise ValueError("No local HSSD scene configurations")
    # Fail once if the native environment is absent instead of recording a
    # misleading per-scene dataset failure.
    import habitat_sim  # noqa: F401

    output = disjoint_output(args.output_dir, [args.dataset_config.parent])
    output.mkdir(parents=True, exist_ok=False)
    rows = [{**dict.fromkeys(FIELDS), "scene_id": path.name.removesuffix(SCENE_SUFFIX),
             "status": "not_checked"} for path in paths]
    save_progress(output, rows, args)
    details = output / "scenes"
    details.mkdir()
    for path, row in zip(paths, rows):
        try:
            record = inspect_scene(path, row, args)
            write_json(details / f"{row['scene_id']}.json", record)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            row.update(status="error", error=f"{type(error).__name__}: {error}")
        save_progress(output, rows, args)
        print(f"{row['scene_id']} {row['status']} {row['reachable_instances']}", flush=True)
    with (output / "scenes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return 1 if any(row["status"] != "checked" for row in rows) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", action="append", default=[], help="Audit selected scenes only; repeatable")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agent-height", type=float, default=1.5)
    parser.add_argument("--agent-radius", type=float, default=0.1)
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.agent_height, args.agent_radius)):
        parser.error("Agent dimensions must be positive and finite")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    try:
        return run(args)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"HSSD reachability inventory failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
