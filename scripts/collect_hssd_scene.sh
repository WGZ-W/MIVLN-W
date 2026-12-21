#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Run from the repository root with the Habitat Python environment.

  bash scripts/collect_hssd_scene.sh prepare SCENE_ID PREPARATION_TAG
  bash scripts/collect_hssd_scene.sh plan SCENE_ID PREPARATION_TAG INPUT_DIR [TIMING] [MAX_CASES]
  bash scripts/collect_hssd_scene.sh collect SCENE_ID PREPARATION_TAG INPUT_DIR [TIMING] [MAX_CASES]

TIMING defaults to middle, MAX_CASES defaults to 7.
Preparation writes previews/review_index.md and reviewed_pairs.json under
outputs/hssd_scene_<SCENE_ID>_<PREPARATION_TAG>. Fill in the bank after reviewing
the RGB close-ups. INPUT_DIR is an existing verified collection package.

Optional environment variables:
  HSSD_PYTHON          Habitat Python executable (default: python)
  HSSD_GPU_ID          Assigned GPU index (default: 0)
  HSSD_SEED            Start-pose sampling seed for prepare (default: 42)
  HSSD_DATASET_CONFIG  HSSD dataset config path (default: repository HSSD data)
  HSSD_BATCH_TAG       Collection attempt label (default: 001)
  HSSD_PREPARE_ONLY    Set to 1 for CPU batch preparation before collecting
  HSSD_SCENE_WORK_DIR  Override the per-scene directory (used by the batch runner)
USAGE
}

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  usage
  exit 0
fi
if (( $# < 3 )); then
  usage >&2
  exit 1
fi

command_name=$1
scene=$2
preparation_tag=$3
shift 3
[[ "$scene" =~ ^[0-9]+(_[0-9]+)?$ ]] || fail "Invalid HSSD scene ID: $scene"
[[ "$preparation_tag" =~ ^[A-Za-z0-9_-]+$ ]] || fail "Invalid preparation tag: $preparation_tag"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
hssd_python=${HSSD_PYTHON:-python}
gpu_id=${HSSD_GPU_ID:-0}
work=${HSSD_SCENE_WORK_DIR:-"outputs/hssd_scene_${scene}_${preparation_tag}"}
bank="$work/reviewed_pairs.json"

case "$command_name" in
  prepare)
    (( $# == 0 )) || fail "prepare expects only a scene ID and preparation tag"
    mkdir -p outputs
    mkdir "$work" || fail "Choose a fresh preparation tag. Existing scene evidence is at $work"
    dataset_config=${HSSD_DATASET_CONFIG:-data/scene_datasets/hssd-hab/hssd-hab.scene_dataset_config.json}
    "$hssd_python" -B -m scripts.check_hssd --scene-id "$scene" --dataset-config "$dataset_config" \
      --gpu-id "$gpu_id" --seed "${HSSD_SEED:-42}" --output-dir "$work/smoke"

    # Bind the actual smoke pose and navmesh to the existing agent/sensor settings.
    "$hssd_python" -B - "$work" "$scene" <<'PY'
import json
from pathlib import Path
import sys

from scripts.benchmark_manifest import read_json, sha256

work, scene = Path(sys.argv[1]), sys.argv[2]
smoke = work / "smoke"
assets = read_json(smoke / "assets.json")
metrics = read_json(smoke / "metrics.json")
if not assets["passed"] or not metrics["success"] or metrics["scene_id"] != scene:
    raise SystemExit(f"Scene smoke check did not pass for {scene}")
pose = read_json(smoke / "trajectory.json")[0]
smoke_config = read_json(smoke / "config.json")
dataset = Path(assets["dataset_config"])
instance = dataset.parent / "scenes" / f"{scene}.scene_instance.json"
config = read_json("configs/simulator/hssd_navigation_102344049.json")
config.update(scene_id=scene, start_position=pose["position"], start_rotation_xyzw=pose["rotation_xyzw"],
              goal_positions={"inventory_anchor": pose["position"]}, seed=smoke_config["seed"],
              agent_height=smoke_config["agent_height"], agent_radius=smoke_config["agent_radius"],
              sensor_height=smoke_config["sensor_height"], resolution=[smoke_config["resolution"]] * 2)
for key, path in (("scene", instance), ("scene_dataset_config", dataset), ("navmesh", smoke / "scene.navmesh")):
    config[key] = str(path.resolve())
    config[key + "_sha256"] = sha256(path)
with (work / "navigation.json").open("x", encoding="utf-8") as stream:
    json.dump(config, stream, indent=2)
    stream.write("\n")
PY
    "$hssd_python" -B -m scripts.hssd_reachability --source-dir "$work/smoke" \
      --base-config "$work/navigation.json" --output-dir "$work/reachability"
    "$hssd_python" -B -m scripts.hssd_reachable_previews prepare --input-dir "$work/reachability" \
      --source-dir "$work/smoke" --base-config "$work/navigation.json" --output-dir "$work/catalog"
    "$hssd_python" -B -m scripts.hssd_reachable_previews preview --catalog "$work/catalog/catalog.json" \
      --gpu-id "$gpu_id" --output-dir "$work/previews"

    # The new bank starts empty. Copy only accepted instance IDs and descriptions into it.
    cat > "$bank" <<JSON
{
  "scene_id": "$scene",
  "reviewer": "",
  "descriptions": {},
  "groups": {"strong": [], "weak": [], "independent": []},
  "cancel_original_goals": []
}
JSON
    printf 'Review %s/previews/review_index.md and fill %s\n' "$work" "$bank"
    ;;
  plan|collect)
    (( $# >= 1 && $# <= 3 )) || fail "$command_name expects INPUT_DIR [TIMING] [MAX_CASES]"
    input_dir=$1
    timing=${2:-middle}
    max_cases=${3:-7}
    case "$timing" in
      early|middle|late) ;;
      *) fail "Choose early, middle or late for TIMING" ;;
    esac
    batch_tag=${HSSD_BATCH_TAG:-001}
    [[ "$batch_tag" =~ ^[A-Za-z0-9_-]+$ ]] || fail "Invalid HSSD_BATCH_TAG: $batch_tag"
    [[ -f "$bank" && -f "$work/previews/preview.json" ]] || fail "Prepare $work before collecting"

    # The collector uses the bank supplied by the operator. Require an identified
    # reviewer and at least one approved pair or cancellation anchor.
    "$hssd_python" -B - "$bank" <<'PY'
from pathlib import Path
import sys

from scripts.benchmark_manifest import read_json

bank_path = Path(sys.argv[1])
bank = read_json(bank_path)
reviewer = bank.get("reviewer")
if not isinstance(reviewer, str) or not reviewer.strip():
    raise SystemExit(f"Fill in the reviewer in {bank_path}")
if not any(bank["groups"].values()) and not bank["cancel_original_goals"]:
    raise SystemExit(f"Add at least one reviewed candidate to {bank_path}")
PY
    options=(--input-dir "$input_dir" --catalog "$work/catalog/catalog.json"
      --previews "$work/previews/preview.json" --reviewed-pairs "$bank"
      --timing "$timing" --max-cases "$max_cases")
    if [[ "$command_name" == collect ]]; then
      batch_dir="$work/collect_${timing}_${batch_tag}"
      options+=(--work-dir "$batch_dir" --gpu-id "$gpu_id" --workers 1)
      if [[ "${HSSD_PREPARE_ONLY:-0}" == 1 ]]; then
        options+=(--prepare-only)
      fi
      printf 'Collection status will be written to %s/result.json\n' "$batch_dir"
    fi
    "$hssd_python" -B -m scripts.hssd_collect "$command_name" "${options[@]}"
    ;;
  *)
    usage >&2
    fail "Unknown command: $command_name"
    ;;
esac
