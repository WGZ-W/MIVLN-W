"""Render wide-angle HSSD RGB evidence for a frozen relatedness pair roster."""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
import sys

from scripts.annotate_relatedness import bound_file
from scripts.benchmark_manifest import PROJECT_ROOT, read_json, sha256, unique_records
from scripts.public_inputs import fresh_output, write_json


HFOV = 100
HEIGHT, WIDTH = 432, 768


def candidate_positions(pathfinder, stops):
    """Sample around the pair on the same floor as either reviewed stop pose."""
    import numpy as np

    points = {}
    for anchor in (*stops, (stops[0] + stops[1]) / 2):
        offsets = [(0.0, 0.0)]
        offsets.extend((radius * math.cos(angle), radius * math.sin(angle))
                       for radius, angle in itertools.product((1.5, 3.0), np.arange(8) * math.pi / 4))
        for dx, dz in offsets:
            requested = anchor + [dx, 0, dz]
            snapped = np.asarray(pathfinder.snap_point(requested.astype(np.float32)), dtype=np.float32)
            if (np.isfinite(snapped).all() and abs(snapped[1] - anchor[1]) <= 0.25
                    and np.linalg.norm((snapped - requested)[[0, 2]]) <= 0.65
                    and pathfinder.is_navigable(snapped)):
                points.setdefault(tuple(np.round(snapped, 2)), snapped)
    if not points:
        raise ValueError("No navigable camera positions near the target pair")
    return list(points.values())


def category_support(semantic, camera, forward, center, semantic_id):
    """Use category pixels near the projected centre as a view-selection cue."""
    import numpy as np

    if semantic_id <= 0:
        return 0
    offset = center - camera
    depth = float(offset @ forward)
    if depth <= 0.1:
        return 0
    # Habitat cameras look along local -Z. Use an upright basis and the
    # horizontal FOV to project the known object centre to the image.
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    focal = (WIDTH / 2) / math.tan(math.radians(HFOV / 2))
    x = round(WIDTH / 2 + focal * (offset @ right) / depth)
    y = round(HEIGHT / 2 - focal * (offset @ up) / depth)
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
        return 0
    region = semantic[max(0, y - 24):y + 25, max(0, x - 24):x + 25]
    return int(np.count_nonzero(region == semantic_id))


def best_view(sim, positions, targets, sensor_height, *, joint):
    import habitat_sim
    import numpy as np
    from habitat_sim.utils.common import quat_from_coeffs

    centers = [np.asarray(target["center_xyz"]) for target in targets]
    aim = np.mean(centers, axis=0)
    best_rank, best = None, None
    for position in positions:
        camera = position + [0, sensor_height, 0]
        offset = aim - camera
        flat = float(np.linalg.norm(offset[[0, 2]]))
        if flat < 0.75:
            continue
        yaw = math.atan2(-offset[0], -offset[2])
        pitch = math.atan2(offset[1], flat)
        yaw_rot = quat_from_coeffs(np.array([0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]))
        tilt = quat_from_coeffs(np.array([math.sin(pitch / 2), 0, 0, math.cos(pitch / 2)]))
        rotation = yaw_rot * tilt
        pose = habitat_sim.AgentState()
        pose.position, pose.rotation = position, yaw_rot
        agent = sim.initialize_agent(0, pose)
        pose = agent.get_state()
        for sensor in pose.sensor_states.values():
            sensor.rotation = rotation
        agent.set_state(pose, reset_sensors=False, infer_sensor_states=False)
        obs = sim.get_sensor_observations()
        counts = [category_support(obs["semantic"], camera, offset / np.linalg.norm(offset), center,
                                   target["semantic_id"])
                  for center, target in zip(centers, targets)]
        # For joint shots, require evidence for both subjects in the same view.
        # Category pixels only rank shots. Instance visibility still needs review.
        if joint and min(counts) < 20:
            continue
        rank = (min(min(counts), 200), -abs(flat - 3.0))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = (obs["rgb"][:, :, :3].copy(),
                    {"camera_xyz": camera.tolist(), "aim_xyz": aim.tolist(),
                     "rotation_xyzw": [*rotation.imag.tolist(), float(rotation.real)],
                     "category_pixels_near_projected_centres": counts})
    if best is None and not joint:
        raise ValueError("No contextual camera pose can aim at target")
    return best


def render_pair(sim, pair, sensor_height):
    import numpy as np
    from PIL import Image, ImageDraw

    targets = [pair["a"], pair["b"]]
    stops = [np.asarray(target["stop_position"]) for target in targets]
    positions = candidate_positions(sim.pathfinder, stops)
    joint = best_view(sim, positions, targets, sensor_height, joint=True)
    if joint is not None:
        rgb, pose = joint
        return Image.fromarray(rgb), "joint", [pose]
    # Combine two views into one model image so baseline and wide runs can
    # use the same service limit of three images per request.
    combined = Image.new("RGB", (WIDTH, 2 * (HEIGHT + 20)), "white")
    poses = []
    draw = ImageDraw.Draw(combined)
    for index, target in enumerate(targets):
        rgb, pose = best_view(sim, positions, [target], sensor_height, joint=False)
        top = index * (HEIGHT + 20)
        draw.text((8, top + 4), f"View toward {'AB'[index]}", fill="black")
        combined.paste(Image.fromarray(rgb), (0, top + 20))
        poses.append(pose)
    return combined, "separate", poses


def render(args):
    import habitat_sim
    from scripts.hssd_targets import load_geometry, project_path
    from scripts.run_navigation import make_configuration, load_navigation_mesh

    source = args.input_dir / "pairs.json"
    pairs_digest = sha256(source)
    manifest = read_json(source)
    if manifest["kind"] != "hssd_relatedness_inputs_v1":
        raise ValueError("Unsupported pair package")
    pairs = unique_records(manifest["pairs"], "pair_id")
    config = read_json(args.scene_config)
    if not pairs or any("scene_inputs" not in pair for pair in pairs.values()):
        raise ValueError("Run annotate_relatedness prepare to include the camera source metadata")
    _, provenance = load_geometry(config)
    for pair in pairs.values():
        if pair["scene_id"] != config["scene_id"]:
            raise ValueError("Use a pair package and simulator config for the same single scene")
        for key, binding in {**pair["scene_inputs"], "navmesh": pair["navmesh"]}.items():
            if bound_file(binding) != Path(provenance[key]).resolve():
                raise ValueError(f"Pair and simulator configuration use different {key} paths")
    config.update(resolution=[HEIGHT, WIDTH], semantic_sensor=True)
    native = make_configuration(config, project_path(config["scene"]), args.gpu_id)
    for sensor in native.agents[0].sensor_specifications:
        sensor.hfov = HFOV

    output = fresh_output(args.output_dir, args.input_dir)
    output.mkdir(parents=True)
    images = {}
    index = ["# HSSD wide-angle pair review", "",
             "Category pixels rank candidate views. Check each target instance against its close-up.", ""]
    with habitat_sim.Simulator(native) as sim:
        load_navigation_mesh(sim.pathfinder, config)
        for number, (identity, pair) in enumerate(pairs.items(), 1):
            image, framing, poses = render_pair(sim, pair, config["sensor_height"])
            path = output / f"pair_{number:04d}.png"
            image.save(path)
            images[identity] = {"path": str(path), "sha256": sha256(path),
                                "framing": framing, "poses": poses}
            index.extend([f"## {identity}", "",
                          f"A — {pair['a']['name']} · B — {pair['b']['name']} ({framing})", "",
                          f"![Wide-angle RGB]({path.name})", ""])
    write_json(output / "wide_views.json",
               {"kind": "hssd_relatedness_wide_v1", "pairs_sha256": pairs_digest,
                "hfov_degrees": HFOV, "resolution_hw": [HEIGHT, WIDTH], "images": images})
    (output / "review_index.md").write_text("\n".join(index), encoding="utf-8")
    print(f"Rendered {len(images)} wide-angle evidence images to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-config", type=Path,
                        default=PROJECT_ROOT / "configs/simulator/hssd_navigation_001.json")
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    try:
        render(args)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"Wide-angle rendering failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
