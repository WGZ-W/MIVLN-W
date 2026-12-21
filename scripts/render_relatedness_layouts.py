"""Render pair-marked, scene-wide HSSD navigation maps without a simulator."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

from scripts.annotate_relatedness import bound_file
from scripts.benchmark_manifest import read_json, sha256, unique_records
from scripts.public_inputs import fresh_output, write_json


HEIGHT_TOLERANCE_M = 0.30
MAP_SIDE_PX = 560
PADDING = 24
MARKER_COLORS = {"a": "#005bbb", "b": "#ab3100"}


def floor_panel(pathfinder, height, spacing, lower, roles):
    """Draw an X/Z slice with X increasing rightward and Z downward."""
    from PIL import Image, ImageDraw

    walkable = pathfinder.get_topdown_view(spacing, height, HEIGHT_TOLERANCE_M)
    if not walkable.any():
        raise ValueError(f"No walkable surface near height {height:.2f} m")
    mask = Image.fromarray(walkable.astype("uint8") * 255)
    width, depth = mask.size
    panel = Image.new("RGB", (max(width + 2 * PADDING, 280), depth + 3 * PADDING), "white")
    plan = Image.new("RGB", mask.size, "#303948")
    plan.paste("#e5e8eb", (0, 0, width, depth), mask)
    panel.paste(plan, (PADDING, PADDING))
    draw = ImageDraw.Draw(panel)
    draw.text((PADDING, 6), f"Navigation floor slice at Y = {height:.2f} m", fill="black")

    for role, target in roles:
        x, _, z = target["center_xyz"]
        if not (math.isfinite(x) and math.isfinite(z)):
            raise ValueError("Object centre must have finite X/Z coordinates")
        # Use the mesh origin and sampling scale. Object centres may sit
        # outside the walkable raster, so the margin also holds nearby markers.
        col = PADDING + round((x - lower[0]) / spacing)
        row = PADDING + round((z - lower[2]) / spacing)
        if not (2 <= col < width + 2 * PADDING - 2 and 2 <= row < depth + 2 * PADDING - 2):
            raise ValueError(f"Object {role.upper()} is outside the navigation-map extent")
        color = MARKER_COLORS[role]
        draw.ellipse((col - 2, row - 2, col + 2, row + 2), fill=color, outline="white")
        # Put the A and B callouts on opposite sides of their centre points.
        direction = -1 if role == "a" else 1
        label_x = min(max(col + 20 * direction, 10), panel.width - 12)
        label_y = min(max(row + 17 * direction, 20), panel.height - 29)
        draw.line((col, row, label_x, label_y), fill=color, width=2)
        draw.ellipse((label_x - 9, label_y - 9, label_x + 9, label_y + 9), fill=color)
        draw.text((label_x - 3, label_y - 6), role.upper(), fill="white")
    bar_y = PADDING + depth + 15
    distance = 1 if width * spacing < 10 else 2
    bar_end = PADDING + round(distance / spacing)
    draw.line((PADDING, bar_y, bar_end, bar_y), fill="black", width=3)
    draw.text((bar_end + 7, bar_y - 6), f"{distance} m", fill="black")
    return panel, {"height_m": height, "map_x": PADDING, "map_y": PADDING,
                   "map_width_px": width, "map_height_px": depth}


def render_pair(pathfinder, pair, *, with_geometry=False):
    from PIL import Image

    lower, upper = pathfinder.get_bounds()
    spacing = max(float(upper[axis] - lower[axis]) for axis in (0, 2)) / MAP_SIDE_PX
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Invalid navigation-mesh map extent")
    roles = [(role, pair[role]) for role in ("a", "b")]
    a_height, b_height = (target["stop_height_m"] for _, target in roles)
    # Stop poses provide floor height; the object centres can be above it.
    if not (math.isfinite(a_height) and math.isfinite(b_height)):
        raise ValueError("Stop heights must be finite")
    if abs(a_height - b_height) <= HEIGHT_TOLERANCE_M:
        image, panel = floor_panel(pathfinder, (a_height + b_height) / 2, spacing, lower, roles)
        panels = [panel]
    else:
        (first, a_panel), (second, b_panel) = (
            floor_panel(pathfinder, target["stop_height_m"], spacing, lower, [(role, target)])
            for role, target in roles)
        image = Image.new("RGB", (first.width + second.width, max(first.height, second.height)), "#eff0f2")
        image.paste(first, (0, 0))
        image.paste(second, (first.width, 0))
        panels = [a_panel, {**b_panel, "map_x": b_panel["map_x"] + first.width}]
    geometry = {"image_width_px": image.width, "image_height_px": image.height,
                "world_origin_xz": [float(lower[0]), float(lower[2])], "meters_per_pixel": spacing,
                "panel_height_tolerance_m": HEIGHT_TOLERANCE_M, "panels": panels}
    return (image, geometry) if with_geometry else image


def render_layouts(input_dir, output_dir):
    from habitat_sim import PathFinder

    source = input_dir / "pairs.json"
    pairs_digest = sha256(source)
    manifest = read_json(source)
    if manifest["kind"] != "hssd_relatedness_inputs_v1":
        raise ValueError("Unsupported pair package")
    pairs = unique_records(manifest["pairs"], "pair_id")
    if not pairs or any("navmesh" not in pair for pair in pairs.values()):
        raise ValueError("Run annotate_relatedness prepare to build inputs with layout metadata")
    output = fresh_output(output_dir, input_dir)
    output.mkdir(parents=True)
    pathfinders, images = {}, {}
    for number, (identity, pair) in enumerate(pairs.items(), 1):
        mesh = pair["navmesh"]
        key = mesh["path"], mesh["sha256"]
        if key not in pathfinders:
            pathfinder = PathFinder()
            if not pathfinder.load_nav_mesh(str(bound_file(mesh))):
                raise ValueError(f"Cannot load navigation mesh: {mesh['path']}")
            pathfinders[key] = pathfinder
        path = output / f"pair_{number:04d}.png"
        image, geometry = render_pair(pathfinders[key], pair, with_geometry=True)
        image.save(path)
        images[identity] = {"path": str(path), "sha256": sha256(path), "geometry": geometry}
    write_json(output / "layouts.json",
               {"kind": "hssd_relatedness_layouts_v1", "pairs_sha256": pairs_digest, "images": images})
    print(f"Rendered {len(images)} pair maps in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        render_layouts(args.input_dir, args.output_dir)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Relatedness layout rendering failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
