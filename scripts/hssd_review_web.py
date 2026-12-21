"""Serve a local browser interface for the HSSD relatedness review CSVs."""
from __future__ import annotations

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import urlsplit

from scripts.annotate_relatedness import bound_file
from scripts.benchmark_manifest import PROJECT_ROOT, read_json, sha256
from scripts.hssd_layout_trajectory import project_trajectory
from scripts.render_relatedness_layouts import render_pair


EDITABLE = ("reviewed_label", "review_note")
LABELS = {"", "strong", "weak", "independent", "needs_review"}
SCENE_ID = re.compile(r"[0-9]+(?:_[0-9]+)?")
HTML = Path(__file__).with_suffix(".html")


class ReviewStore:
    def __init__(self, root):
        self.root = root.resolve()
        if not self.root.is_dir():
            raise ValueError(f"Review directory does not exist: {root}")
        self.lock = Lock()

    def table(self, scene):
        if not SCENE_ID.fullmatch(scene):
            raise ValueError("Invalid scene ID")
        path = self.root / scene / "review.csv"
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Review CSV points outside the review directory")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            columns, rows = reader.fieldnames or [], list(reader)
        ids = [row.get("pair_id") for row in rows]
        if (not {"pair_id", *EDITABLE} <= set(columns) or len(set(columns)) != len(columns)
                or any(None in row or None in row.values() for row in rows)
                or not all(ids) or len(ids) != len(set(ids))):
            raise ValueError(f"Invalid review CSV: {scene}")
        return path, columns, rows

    def catalog(self):
        summary_path = self.root / "summary.json"
        summary = read_json(summary_path) if summary_path.is_file() else {}
        scenes = []
        for folder in sorted(self.root.iterdir()):
            if SCENE_ID.fullmatch(folder.name) and (folder / "review.csv").is_file():
                _, _, rows = self.table(folder.name)
                scenes.append({"id": folder.name, "total": len(rows), "reviewed": sum(
                    row["reviewed_label"] in LABELS - {"", "needs_review"} for row in rows)})
        return {"scenes": scenes, "collection": summary}

    def image_paths(self, scene, rows):
        folder = self.root / scene
        pairs = self.pair_records(scene)
        for index, row in enumerate(rows):
            pair = pairs[row["pair_id"]]
            images = {"a": PROJECT_ROOT / pair["a"]["rgb"]["path"],
                      "b": PROJECT_ROOT / pair["b"]["rgb"]["path"]}
            for kind in ("layout", "panorama"):
                if row.get(kind):
                    images[kind] = folder / row[kind]
            # Serve named PNGs from this pair only. Close-ups can live in a
            # separate collection folder under the same project.
            yield index, {key: path.resolve() for key, path in images.items()
                          if path.suffix.lower() == ".png" and path.is_file()
                          and path.resolve().is_relative_to(PROJECT_ROOT.resolve())}

    def pair_records(self, scene):
        package = read_json(self.root / scene / "inputs/pairs.json")
        return {row["pair_id"]: row for row in package["pairs"]}

    def scene(self, scene):
        _, _, rows = self.table(scene)
        pairs = self.pair_records(scene)
        for index, paths in self.image_paths(scene, rows):
            row = rows[index]
            row["images"] = {kind: f"/images/{scene}/{index}/{kind}" for kind in paths}
            row["oracle_tracks"] = [
                {"case_id": case["case_id"], "task_type": case["task_type"],
                 "url": f"/api/scenes/{scene}/oracle/{index}/{number}"}
                for number, case in enumerate(pairs[row["pair_id"]].get("cases", []))
                if case.get("oracle_dir") and "layout" in paths
            ]
        return rows

    def oracle_track(self, scene, index, number):
        _, _, rows = self.table(scene)
        pair_id = rows[index]["pair_id"]
        pair = self.pair_records(scene)[pair_id]
        case = pair["cases"][number]
        private = (PROJECT_ROOT / case["oracle_dir"] / "private").resolve()
        if not private.is_relative_to(PROJECT_ROOT.resolve()) or private.parent.name != "oracle":
            raise ValueError("Invalid Oracle evidence directory")
        folder = self.root / scene
        layouts = read_json(folder / "layouts/layouts.json")
        layout = layouts["images"][pair_id]
        if (layouts["pairs_sha256"] != sha256(folder / "inputs/pairs.json")
                or bound_file(layout) != self.image(scene, index, "layout")):
            raise ValueError("Top-down map does not match the reviewed pair")
        geometry = layout.get("geometry")
        if geometry is None:
            # Older review exports lack the map transform. Reconstruct it
            # from the bound mesh on the CPU without writing review files.
            try:
                from habitat_sim import PathFinder
            except ImportError as error:
                raise ValueError("旧版俯视图需要用 Habitat 环境启动审核网页。") from error
            mesh = PathFinder()
            if not mesh.load_nav_mesh(str(bound_file(pair["navmesh"]))):
                raise ValueError("Cannot load the reviewed navigation mesh")
            from PIL import Image, ImageChops

            reconstructed, geometry = render_pair(mesh, pair, with_geometry=True)
            with Image.open(self.image(scene, index, "layout")) as existing:
                if (existing.size != reconstructed.size or
                        ImageChops.difference(existing.convert("RGB"), reconstructed).getbbox()):
                    raise ValueError("旧版俯视图与导航网格重建结果不一致，请重新导出俯视图。")
        events = read_json(private / "events.json")
        config = read_json(private / "config.json")
        if len(events) != 1 or config["episode_id"] != case["case_id"]:
            raise ValueError("Expected one delivered event and matching Oracle episode")
        trajectory = read_json(private / "trajectory.json")
        metrics = read_json(private / "metrics.json")
        if not metrics["task_success"] or trajectory[-1]["action"] != "STOP":
            raise ValueError("Expected an accepted Oracle episode with a recorded STOP")
        a_id, b_id = pair["a"]["target_id"], pair["b"]["target_id"]
        completion_steps = [row["step"] for row in metrics["completions"]
                            if row["valid"] and row["goal_id"] == b_id]
        is_subgoal = config["task_type"] == "subgoal"
        if (config["initial_goal"] != a_id or
                events[0]["task_update"].get("subgoal" if is_subgoal else "new_goal") != b_id
                or len(completion_steps) != int(is_subgoal)):
            raise ValueError("Recorded Oracle targets do not match the selected pair")
        result = project_trajectory(trajectory, events[0], geometry,
                                    completion_step=completion_steps[0] if is_subgoal else None,
                                    goal_stops={role: config["goal_positions"][target]
                                                for role, target in (("a", a_id), ("b", b_id))})
        terminal = a_id if is_subgoal else b_id
        return {**result, "utterance": config["events"][0]["utterance"],
                "terminal_role": "A" if is_subgoal else "B",
                "terminal_distance_m": trajectory[-1]["measurements"][terminal]["distance_m"]}

    def image(self, scene, index, kind):
        _, _, rows = self.table(scene)
        return dict(self.image_paths(scene, rows))[index][kind]

    def save(self, scene, pair_id, previous, edits):
        if not isinstance(previous, dict) or not isinstance(edits, dict) or set(edits) != set(EDITABLE):
            raise ValueError("Expected the label and note fields")
        if any(not isinstance(edits[key], str) for key in EDITABLE):
            raise ValueError("Review fields must be strings")
        if edits["reviewed_label"] not in LABELS:
            raise ValueError("Invalid reviewed label")
        with self.lock:
            path, columns, rows = self.table(scene)
            row = next((row for row in rows if row["pair_id"] == pair_id), None)
            if row is None:
                raise FileNotFoundError("Pair no longer exists")
            if previous != {key: row[key] for key in EDITABLE}:
                raise ReviewConflict("这条记录已更新，请刷新后再修改。")
            row.update(edits)
            # Keep all evidence columns, row order and blank cells. Replace
            # atomically only after writing the whole original CSV schema.
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
                    temporary = Path(stream.name)
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(rows)
                temporary.chmod(path.stat().st_mode & 0o777)
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return {key: row[key] for key in EDITABLE}


class ReviewConflict(Exception):
    pass


class ReviewHandler(BaseHTTPRequestHandler):
    def send_content(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def respond(self, value, status=200):
        self.send_content(status, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode())

    def local_host(self):
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        return self.headers.get("Host") in allowed

    def do_GET(self):
        if not self.local_host():
            self.respond({"error": "Use localhost to open the review page"}, 403)
            return
        path = urlsplit(self.path).path
        try:
            if path == "/":
                self.send_content(200, "text/html; charset=utf-8", HTML.read_bytes())
            elif path == "/api/scenes":
                self.respond(self.server.store.catalog())
            elif match := re.fullmatch(r"/api/scenes/([0-9_]+)", path):
                self.respond(self.server.store.scene(match[1]))
            elif match := re.fullmatch(r"/api/scenes/([0-9_]+)/oracle/([0-9]+)/([0-9]+)", path):
                self.respond(self.server.store.oracle_track(match[1], int(match[2]), int(match[3])))
            elif match := re.fullmatch(r"/images/([0-9_]+)/([0-9]+)/(a|b|layout|panorama)", path):
                image = self.server.store.image(match[1], int(match[2]), match[3])
                self.send_content(200, "image/png", image.read_bytes())
            else:
                self.respond({"error": "Not found"}, 404)
        except (FileNotFoundError, KeyError, IndexError):
            self.respond({"error": "Review file or image not found"}, 404)
        except (ValueError, OSError) as error:
            self.respond({"error": str(error)}, 400)

    def do_POST(self):
        host = self.headers.get("Host")
        if not self.local_host() or self.headers.get("Origin") != f"http://{host}":
            self.respond({"error": "Open the review page locally to save changes"}, 403)
            return
        try:
            match = re.fullmatch(r"/api/scenes/([0-9_]+)/save", self.path)
            if match is None:
                self.respond({"error": "Not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 65536:
                raise ValueError("Invalid review request")
            body = json.loads(self.rfile.read(length))
            self.respond(self.server.store.save(match[1], body["pair_id"], body["previous"], body["edits"]))
        except ReviewConflict as error:
            self.respond({"error": str(error)}, 409)
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.respond({"error": str(error)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler) as server:
            server.store = ReviewStore(args.review_dir)
            print(f"Review page: http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
