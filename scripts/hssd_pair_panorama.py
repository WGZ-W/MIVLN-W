"""Render four cardinal RGB views from one pose and locate exact A/B instances."""
from __future__ import annotations

import math
from pathlib import Path

from scripts import terminal_view


SIZE = 384
MIN_PIXELS = 16


def capture(sim, config, pair, source_targets):
    import habitat_sim
    import numpy as np
    from habitat_sim.utils.common import quat_from_coeffs
    from PIL import Image, ImageDraw

    targets = terminal_view.resolve_instances(sim, Path(config["scene"]), {
        role: source_targets[pair[role]["target_id"]] for role in ("a", "b")})
    stops = [np.asarray(pair[role]["stop_position"], dtype=np.float32) for role in ("a", "b")]
    midpoint = (stops[0] + stops[1]) / 2
    snapped = np.asarray(sim.pathfinder.snap_point(midpoint), dtype=np.float32)
    candidates = [*stops, np.asarray(config["start_position"], dtype=np.float32)]
    if np.isfinite(snapped).all() and np.linalg.norm(snapped - midpoint) <= 1:
        candidates.insert(0, snapped)

    best = None
    for position in candidates:
        if not sim.pathfinder.is_navigable(position):
            continue
        strip = Image.new("RGB", (SIZE * 4, SIZE))
        draw = ImageDraw.Draw(strip)
        boxes = {role: [] for role in targets}
        for panel in range(4):
            # Habitat faces local -Z. Four 90-degree views cover one turn,
            # with a separate perspective projection in each panel.
            yaw = panel * math.pi / 2
            state = habitat_sim.AgentState()
            state.position = position
            state.rotation = quat_from_coeffs(np.array([0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]))
            agent = sim.initialize_agent(0, state)
            rgb = sim.get_sensor_observations()["rgb"][:, :, :3]
            strip.paste(Image.fromarray(rgb), (panel * SIZE, 0))
            for role, target in targets.items():
                report, mask, _ = terminal_view.measure_visibility(sim, agent, target, MIN_PIXELS)
                if not report["instance_visible"]:
                    continue
                y, x = np.where(mask)
                # Pixel coordinates are relative to the full exported strip.
                box = [int(x.min()) + panel * SIZE, int(y.min()),
                       int(x.max()) + panel * SIZE, int(y.max())]
                boxes[role].append({"panel": panel, "xyxy": box, "pixels": report["instance_pixels"]})
                color = "#68c9ff" if role == "a" else "#ffad61"
                draw.rectangle(box, outline=color, width=3)
                draw.text((box[0] + 2, max(0, box[1] - 12)), role.upper(), fill=color, stroke_width=1)
        rank = (sum(bool(items) for items in boxes.values()),
                min(sum(item["pixels"] for item in items) for items in boxes.values()),
                sum(item["pixels"] for items in boxes.values() for item in items))
        if best is None or rank > best[0]:
            best = rank, strip, {"agent_position_xyz": position.tolist(), "sensor_height_m": config["sensor_height"],
                                 "panel_yaw_degrees": [0, 90, 180, 270], "panel_hfov_degrees": 90,
                                 "positions": boxes}
    if best is None:
        raise ValueError("No navigable panorama camera pose")
    return best[1:]
