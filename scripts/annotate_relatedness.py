"""Prepare, predict and score offline A/B relatedness labels for HSSD."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import math
from pathlib import Path
import sys
from urllib.error import HTTPError

from mivln.task_update import strict_json
from scripts.benchmark_manifest import PROJECT_ROOT, read_json, sha256, unique_records
from scripts.benchmark_splits import read_jsonl
from scripts.predict_task_updates import complete_payload, encode, endpoint_for
from scripts.public_inputs import fresh_output, write_json, write_lines
from scripts.relatedness_geometry import load_review


OUTPUTS = PROJECT_ROOT / "outputs"
DEFAULT_REVIEW_DIR = OUTPUTS / "benchmark_relatedness_review_002"
LEVELS = ("strong", "weak", "independent")
MODES = ("names", "visual_geometry")
LAYOUT_MODE = "visual_geometry_layout"
WIDE_MODE = "visual_geometry_wide"
PROMPT = """Classify the relationship between the two specific objects A and B in an indoor navigation task.
strong: a direct local spatial or functional relationship, such as objects forming one activity area.
weak: a shared room, functional zone or meaningful passage without a direct local or functional pairing.
independent: no meaningful shared local context or direct functional or semantic relationship; a shared home alone is insufficient.
needs_review: available evidence cannot distinguish these categories reliably.
An image of each object may come from a different viewpoint. A planar distance alone does not establish room membership.
Ground your answer in the evidence provided. Do not assume an unseen room or layout.
Return exactly one JSON object with keys "label" and "reason". Use one of the four labels above and a short reason. No Markdown."""


def bound_file(binding):
    path = (PROJECT_ROOT / binding["path"]).resolve()
    if sha256(path) != binding["sha256"]:
        raise ValueError(f"Evidence file changed: {path}")
    return path


def load_views(preview_path):
    preview = read_json(preview_path)
    catalog = read_json(bound_file({"path": preview["catalog"], "sha256": preview["catalog_sha256"]}))
    return catalog["scene_config"], unique_records(catalog["targets"], "target_id"), preview["targets"]


def build_pair(pair_id, views, a_id, b_id, *, metadata=None, approved_images=None):
    scene, targets, previews = views
    row = {"pair_id": pair_id, "scene_id": scene["scene_id"]}
    positions = []
    for role, identity in (("a", a_id), ("b", b_id)):
        target, preview = targets[identity], previews[identity]
        if any(target[field] != preview[field] for field in ("template_id", "source_instance_index", "stop_position")):
            raise ValueError(f"Image and catalog identify different objects: {pair_id}/{identity}")
        if metadata is not None and any(target[field] != metadata[identity][field]
                                        for field in ("template_id", "source_instance_index")):
            raise ValueError(f"Case and image identify different objects: {pair_id}/{identity}")
        rgb = next(item for item in preview["files"] if Path(item["path"]).name == "rgb.png")
        if approved_images is not None and rgb["sha256"] != approved_images[identity]:
            raise ValueError(f"Image does not match human-reviewed evidence: {pair_id}/{identity}")
        bound_file(rgb)
        name = (metadata or {}).get(identity, {}).get("category", target["category"])
        center = target["world_aabb"]["center"]
        row[role] = {"target_id": identity, "name": name.replace("_", " "), "rgb": rgb,
                     "center_xyz": center, "stop_height_m": target["stop_position"][1],
                     "stop_position": target["stop_position"], "semantic_id": target["semantic_id"]}
        positions.append((center[0], center[2]))
    # This is horizontal separation of object centres, measured in the HSSD
    # X/Z plane. No room identity or traversable distance is derived from it.
    row["horizontal_distance_m"] = round(math.dist(*positions), 2)
    row["navmesh"] = {"path": scene["navmesh"], "sha256": scene["navmesh_sha256"]}
    row["scene_inputs"] = {key: {"path": scene[key], "sha256": scene[f"{key}_sha256"]}
                           for key in ("scene", "scene_dataset_config")}
    return row


def validation_pairs(review=DEFAULT_REVIEW_DIR):
    strong_file = PROJECT_ROOT / "configs/hssd_strong_pairs_102344280.json"
    strong = read_json(strong_file)
    if strong["review_scope"] != "approved_strong_instance_relation_only":
        raise ValueError("Expected the approved strong instance-pair set")
    strong_preview = OUTPUTS / "hssd_reachable_previews_001/preview.json"
    original_preview = OUTPUTS / "hssd_catalog_preview_002/preview.json"
    strong_views, original_views = load_views(strong_preview), load_views(original_preview)
    if any(views[0]["scene_sha256"] != strong["scene_sha256"] for views in (strong_views, original_views)):
        raise ValueError("Reference labels and previews belong to different scenes")
    pairs, labels = [], {}
    for item in strong["pairs"]:
        identity = item["pair_id"]
        pairs.append(build_pair(identity, strong_views, item["initial_goal"],
                                item["inserted_or_replacement_goal"], approved_images=item["rgb_sha256"]))
        labels[identity] = "strong"
    candidates = OUTPUTS / "benchmark_relatedness_candidates_001"
    _, roster, decisions = load_review(candidates, review)
    # Reversed pairs describe the same association. Keep one example per
    # unordered pair so the validation cannot count a relation twice.
    seen = {}
    for candidate in roster:
        identity = candidate["case_id"]
        a_id, b_id = candidate["initial_goal"], candidate["updated_goal"]
        pair = frozenset((a_id, b_id))
        decision = decisions[identity]
        if candidate["scene_sha256"] != strong["scene_sha256"]:
            raise ValueError(f"Reference case belongs to a different scene: {identity}")
        if decision["decision"] != "approve":
            continue
        level = decision["relatedness_level"]
        if pair in seen:
            if seen[pair] != level:
                raise ValueError(f"Reversed pair has conflicting labels: {identity}")
            continue
        pairs.append(build_pair(identity, original_views, a_id, b_id, metadata=candidate["goal_metadata"]))
        labels[identity] = seen[pair] = level
    return pairs, labels, (strong_file, strong_preview, original_preview,
                           candidates / "manifest.json", review / "review.json")


def pilot_pairs(summary_path):
    pairs, seen = [], set()
    summary = read_json(summary_path)
    if summary["review_source"] != "automatic_unreviewed_pilot":
        raise ValueError("Expected the automatic HSSD collection summary")
    for scene, record in summary["scenes"].items():
        if not record["accepted_cases"]:
            continue
        audit = read_json(record["audit"])
        views = load_views(Path(record["attempt"]) / "assets/previews/preview.json")
        for row in audit["rows"]:
            if (row["condition"] != "oracle" or row["case_id"] not in audit["accepted_cases"]
                    or row["task_type"] == "cancel_task"):
                continue
            config = read_json(Path(audit["source_run"]) / row["directory"] / "private/config.json")
            update = config["events"][0]["task_update"]
            a_id, b_id = config["initial_goal"], update.get("new_goal") or update["subgoal"]
            key = scene, a_id, b_id
            if key in seen:
                continue
            if views[0]["scene_sha256"] != config["scene_sha256"]:
                raise ValueError(f"Pilot RGB is from a different scene version: {scene}")
            pairs.append(build_pair("/".join(key), views, a_id, b_id, metadata=config["goal_metadata"]))
            seen.add(key)
    return pairs, {}, (summary_path,)


def prepare(args):
    pairs, labels, sources = (pilot_pairs(args.pilot_summary) if args.pilot_summary
                              else validation_pairs(args.review_dir))
    if not pairs:
        raise ValueError("No A/B pairs available")
    unique_records(pairs, "pair_id")
    output = fresh_output(args.output_dir)
    manifest = {"kind": "hssd_relatedness_inputs_v1", "pairs": pairs,
                "sources": {str(path.resolve()): sha256(path) for path in sources}}
    write_json(output / "pairs.json", manifest)
    if labels:
        write_json(output / "references.json",
                   {"pairs_sha256": sha256(output / "pairs.json"), "labels": labels})
    print(f"Prepared {len(pairs)} pairs in {output}. Reference labels: {dict(Counter(labels.values()))}")


def payload_for(pair, mode, model, layout=None, wide=None):
    names = f"A: {pair['a']['name']}\nB: {pair['b']['name']}"
    content = names
    if mode in ("visual_geometry", LAYOUT_MODE, WIDE_MODE):
        separation = pair["horizontal_distance_m"]
        content = [{"type": "text", "text": f"{names}\nHorizontal centre distance: {separation} m."}]
        for role in ("a", "b"):
            content.extend(image_parts(f"RGB close-up of object {role.upper()}:", pair[role]["rgb"]))
        if mode == LAYOUT_MODE:
            content.extend(image_parts(
                "Scene-wide top-down navigation map at the target floor height(s). "
                "A/B mark object centres. Light areas are walkable for the configured agent. "
                "Dark areas lack walkable surface in this slice and may include furniture, "
                "walls or space outside the house. The map has no room labels. Use the map "
                "with the RGB views to assess shared local context and take uncertainty into account.",
                layout,
            ))
        if mode == WIDE_MODE:
            framing = ("The camera was aimed to include both targets in one view."
                       if wide["framing"] == "joint"
                       else "The panels come from separate viewpoints aimed at A and B respectively. "
                            "Their placement in this image does not imply adjacency.")
            content.extend(image_parts(
                "Additional wide-angle RGB context. " + framing +
                " Use the close-ups to identify the targets and check visible layout. "
                "A target may be occluded. Ground claims in visible evidence.", wide))
    # Only the stated cues are sent. Pair IDs, source file names, reference
    # labels, navigation outcomes and past answers stay out of the prompt.
    return {"model": model, "messages": [{"role": "system", "content": PROMPT},
                                         {"role": "user", "content": content}],
            "temperature": 0, "max_tokens": 256, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}


def image_parts(caption, binding):
    encoded = base64.b64encode(bound_file(binding).read_bytes()).decode("ascii")
    return [{"type": "text", "text": caption},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}]


def parse_annotation(raw):
    answer = strict_json(raw)
    if (not isinstance(answer, dict) or set(answer) != {"label", "reason"}
            or answer["label"] not in (*LEVELS, "needs_review")
            or not isinstance(answer["reason"], str) or not answer["reason"].strip()):
        raise ValueError("Expected a valid relatedness label and a nonempty reason")
    return answer


def load_image_evidence(directory, filename, kind, source, pairs):
    path = directory / filename
    record = read_json(path)
    if (record["kind"] != kind or record["pairs_sha256"] != sha256(source)
            or set(record["images"]) != set(pairs)):
        raise ValueError(f"{filename} does not match the input pair package")
    return record["images"], sha256(path)


def predict(args):
    source = args.input_dir / "pairs.json"
    manifest = read_json(source)
    if manifest["kind"] != "hssd_relatedness_inputs_v1":
        raise ValueError("Unsupported pair package")
    pairs = unique_records(manifest["pairs"], "pair_id")
    modes = {"both": MODES, "all": (*MODES, LAYOUT_MODE),
             "compare_wide": ("visual_geometry", WIDE_MODE)}.get(args.mode, (args.mode,))
    layout_images, wide_images, evidence_digests = {}, {}, {}
    if LAYOUT_MODE in modes:
        if args.layout_dir is None:
            raise ValueError("Layout mode requires --layout-dir")
        layout_images, evidence_digests["layouts_sha256"] = load_image_evidence(
            args.layout_dir, "layouts.json", "hssd_relatedness_layouts_v1", source, pairs)
    if WIDE_MODE in modes:
        if args.wide_dir is None:
            raise ValueError("Wide-angle mode requires --wide-dir")
        wide_images, evidence_digests["wide_views_sha256"] = load_image_evidence(
            args.wide_dir, "wide_views.json", "hssd_relatedness_wide_v1", source, pairs)
    endpoint = endpoint_for(args.base_url)
    output = fresh_output(args.output_dir, args.input_dir)
    output.mkdir(parents=True)
    (output / "system_prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    path = output / "predictions.jsonl"
    statuses = Counter()
    # Save each response as soon as it arrives. A failed HTTP call still
    # occupies its planned slot and keeps the comparison denominator fixed.
    with path.open("x", encoding="utf-8") as stream:
        for identity, pair in pairs.items():
            for mode in modes:
                row = {"pair_id": identity, "mode": mode, "raw": None, "status": "request_error"}
                try:
                    payload = payload_for(pair, mode, args.model,
                                          layout=layout_images.get(identity), wide=wide_images.get(identity))
                    row["raw"], row["response"] = complete_payload(endpoint, payload, "", args.timeout)
                    row.update(status="invalid_response")
                    row.update(parse_annotation(row["raw"]), status="ok")
                except HTTPError as error:
                    row["error"] = f"{error}: {error.read(2048).decode('utf-8', errors='replace')}"
                except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                    row["error"] = str(error)
                statuses[row["status"]] += 1
                stream.write(encode(row) + "\n")
                stream.flush()
                print(f"{identity} {mode}: {row.get('label', row['status'])}", flush=True)
    write_json(output / "run.json", {"pairs_sha256": sha256(source), "predictions_sha256": sha256(path),
               "model": args.model, "base_url": args.base_url, "modes": modes, "timeout": args.timeout,
               "temperature": 0, "max_tokens": 256, "thinking_mode": "off",
               "by_status": dict(statuses),
               **evidence_digests})


def score(args):
    reference = read_json(args.input_dir / "references.json")
    source_digest = sha256(args.input_dir / "pairs.json")
    run = read_json(args.predictions_dir / "run.json")
    path = args.predictions_dir / "predictions.jsonl"
    if (reference["pairs_sha256"] != source_digest or run["pairs_sha256"] != source_digest
            or run["predictions_sha256"] != sha256(path)):
        raise ValueError("Reference, request or prediction binding changed")
    labels = reference["labels"]
    predictions = read_jsonl(path)
    expected = {(identity, mode) for identity in labels for mode in run["modes"]}
    actual = {(row["pair_id"], row["mode"]) for row in predictions}
    if actual != expected or len(actual) != len(predictions):
        raise ValueError("Prediction roster does not match the validation cases and modes")
    output = fresh_output(args.output_dir, args.input_dir)
    output = fresh_output(output, args.predictions_dir)
    results, detail = {}, []
    for mode in run["modes"]:
        confusion = {label: Counter() for label in LEVELS}
        for row in predictions:
            if row["mode"] != mode:
                continue
            gold = labels[row["pair_id"]]
            predicted = row["label"] if row["status"] == "ok" else row["status"]
            confusion[gold][predicted] += 1
            detail.append({**row, "reference_label": gold, "correct": gold == predicted})
        correct = sum(confusion[label][label] for label in LEVELS)
        classified = sum(row[label] for row in confusion.values() for label in LEVELS)
        results[mode] = {"correct": correct, "total": len(labels), "accuracy": correct / len(labels),
                         "classified": classified, "coverage": classified / len(labels),
                         "prediction_status": dict(Counter(row["status"] for row in predictions
                                                           if row["mode"] == mode)),
                         "confusion": confusion}
    write_json(output / "summary.json", {"model": run["model"], "modes": results})
    write_lines(output / "comparison.jsonl", detail)
    print(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--pilot-summary", type=Path, help="Prepare accepted automatic A/B pairs without reference labels")
    build.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR,
                       help="Select the human review version for the labelled validation pairs")
    infer = commands.add_parser("predict")
    infer.add_argument("--base-url", default="http://127.0.0.1:8017/v1")
    infer.add_argument("--model", default="qwen3.5-9b")
    infer.add_argument("--mode", choices=(*MODES, LAYOUT_MODE, WIDE_MODE,
                                          "both", "all", "compare_wide"), default="both")
    infer.add_argument("--layout-dir", type=Path, help="Bound layout images from scripts.render_relatedness_layouts")
    infer.add_argument("--wide-dir", type=Path, help="Bound RGB images from scripts.render_relatedness_wide")
    infer.add_argument("--timeout", type=float, default=120)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--predictions-dir", type=Path, required=True)
    for command in (infer, evaluate):
        command.add_argument("--input-dir", type=Path, required=True)
    for command in (build, infer, evaluate):
        command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "predict" and (not math.isfinite(args.timeout) or args.timeout <= 0):
            raise ValueError("Timeout must be positive and finite")
        {"prepare": prepare, "predict": predict, "score": score}[args.command](args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        print(f"Relatedness annotation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
