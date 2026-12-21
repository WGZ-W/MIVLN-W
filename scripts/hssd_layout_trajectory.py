"""Project recorded Oracle world positions onto the A/B top-down map."""
from __future__ import annotations

import math


def project_trajectory(trajectory, event, geometry, *, completion_step=None, goal_stops=None):
    panels = geometry["panels"]
    origin_x, origin_z = geometry["world_origin_xz"]
    scale = geometry["meters_per_pixel"]
    tolerance = geometry["panel_height_tolerance_m"]
    delivered = event["delivered_step"]

    def locate(point):
        x, y, z = point
        nearest = min(range(len(panels)), key=lambda index: abs(y - panels[index]["height_m"]))
        panel = panels[nearest]
        col, row = round((x - origin_x) / scale), round((z - origin_z) / scale)
        if (abs(y - panel["height_m"]) > tolerance
                or not (0 <= col < panel["map_width_px"] and 0 <= row < panel["map_height_px"])):
            return None
        return nearest, [panel["map_x"] + col, panel["map_y"] + row]

    before, after, resume, omitted = [], [], [], 0
    points = [row["position"] for row in trajectory]
    locations = [locate(point) for point in points]
    for index, (first, second) in enumerate(zip(locations, locations[1:]), 1):
        if math.dist(points[index - 1], points[index]) <= 1e-6:
            continue
        # Draw only within the same displayed slice. A straight line across
        # two separate floor panels would invent a connection between them.
        if first is None or second is None or first[0] != second[0]:
            omitted += 1
            continue
        # Action k begins after delivery when k equals delivered_step.
        step = trajectory[index]["step"]
        if step < delivered:
            segments = before
        elif completion_step is not None and step > completion_step:
            segments = resume
        else:
            segments = after
        segments.append([first[1], second[1]])
    locations_by_stage = {"start": points[0], "intervention": event["pose_before"]["position"]}
    if trajectory[-1]["action"] == "STOP":
        locations_by_stage["stop"] = points[-1]
    if completion_step is not None:
        completion = next(row for row in trajectory if row["step"] == completion_step)
        if completion["action"] != "COMPLETE_SUBGOAL":
            raise ValueError("Audited subgoal completion has no corresponding trajectory action")
        locations_by_stage["subgoal_complete"] = completion["position"]
    for role, position in (goal_stops or {}).items():
        locations_by_stage[f"goal_{role}"] = position
    markers = {}
    for role, position in locations_by_stage.items():
        location = locate(position)
        if location is not None:
            markers[role] = location[1]
    return {"width": geometry["image_width_px"], "height": geometry["image_height_px"],
            "before": before, "after": after, "resume": resume, "markers": markers,
            "omitted_segments": omitted, "delivered_step": delivered,
            "completion_step": completion_step, "stop_step": trajectory[-1]["step"]}
