"""Quota selection and resume must preserve reviewed identities and failed attempts."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.hssd_collect import choose_attempt, deficits, existing_keys, select
from scripts.hssd_gap_collection import TRIGGER_PROTOCOL, collection_backend, reference_prefix


class AutomaticCollectionTests(unittest.TestCase):
    def bank(self):
        return {"scene_id": "s", "descriptions": {
                    "target_001": "the island", "target_002": "the dining table",
                    "target_003": "the labelled bed"},
                "groups": {"strong": [["001", "002", "same room"]],
                           "independent": [["001", "003", "separate rooms"]]},
                "cancel_original_goals": ["target_003"]}

    def test_fills_only_missing_types_and_allows_standalone_cancel(self):
        counts = {bucket: 0 for bucket in deficits({"quota_by_scene": {}}, "s@sha")}
        counts["subgoal/strong"] = counts["cancel_task/not_applicable"] = 1
        spec, report = select(self.bank(), counts, set(), 5)
        self.assertEqual(report["requested_cases"], 2)
        self.assertEqual(spec["task_types_by_pair"], {"target_001->target_002": ["subgoal"]})
        self.assertEqual(spec["cancel_original_goals"], ["target_003"])

    def test_existing_exact_anchor_and_direction_are_skipped(self):
        scene = "s@sha"
        cfg = {"start_position": [0, 0, 0], "start_rotation_xyzw": [0, 0, 0, 1],
               "initial_goal": "target_001", "events": [{"task_update": {"new_goal": "target_002"}}]}
        cases = [{"scene_group": scene, "timing": "middle", "task_type": "replacement", "config": cfg}]
        counts = {bucket: 0 for bucket in deficits({"quota_by_scene": {}}, scene)}
        counts["replacement/strong"] = 2
        spec, report = select(self.bank(), counts, existing_keys(cases, scene, cfg), 5, reverse=True)
        self.assertEqual(report["skipped_already_collected"], 1)
        self.assertEqual(report["by_bucket"]["replacement/strong"]["missing_from_bank"], 1)
        self.assertEqual(spec["task_types_by_pair"], {"target_002->target_001": ["replacement"]})
        self.assertEqual(existing_keys(cases, scene, cfg, "early"), set())

    def test_middle_deficit_does_not_limit_timing_variant(self):
        scene = "s@sha"
        types = {"replacement": {level: {"shortfall": 0} for level in ("strong", "weak", "independent")},
                 "subgoal": {level: {"shortfall": 0} for level in ("strong", "weak", "independent")},
                 "cancel_task": {"not_applicable": {"shortfall": 0}}}
        coverage = {"quota_by_scene": {scene: types}}
        self.assertEqual(deficits(coverage, scene)["replacement/strong"], 0)
        self.assertEqual(deficits(coverage, scene, "early")["replacement/strong"], 15)
        coverage["timing_variants"] = {"early": {scene: types}}
        self.assertEqual(deficits(coverage, scene, "early")["replacement/strong"], 0)
        self.assertEqual(deficits(coverage, scene, "late")["replacement/strong"], 15)

    def test_resume_preserves_partial_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            partial = work / "run_001"
            partial.mkdir()
            self.assertEqual(choose_attempt(work, "run", "execution_status.json"), (work / "run_002", False))
            (work / "run_002").mkdir()
            (work / "run_002" / "execution_status.json").write_text("[]")
            self.assertEqual(choose_attempt(work, "run", "execution_status.json"), (work / "run_002", True))
            self.assertTrue(partial.is_dir())


class ReferenceRouteTimingTests(unittest.TestCase):
    def trace(self, distances):
        return [{"action": "INITIALIZE" if index == 0 else "STOP" if index == len(distances)-1
                 else "MOVE_FORWARD" if distance else "TURN_LEFT",
                 "distance_m": distance, "position": [sum(distances[:index+1]), 0, 0],
                 "rotation_xyzw": [0, 0, 0, 1]}
                for index, distance in enumerate(distances)]

    def test_uses_travelled_metres_and_the_pose_before_the_delivered_action(self):
        trace = self.trace([0, 1, 0, 0, 1, 1, 1, 1, 0])
        for timing, step, fraction, delivered in (("early", 4, .25, .4), ("middle", 5, .5, .6),
                                                   ("late", 6, .75, .8)):
            with self.subTest(timing=timing):
                result = reference_prefix(trace, timing)
                self.assertEqual(result["delivered_step"], step)
                self.assertEqual(result["actions"], [row["action"] for row in trace[1:step+1]])
                self.assertEqual(result["pose_before_delivery"]["position"], trace[step]["position"])
                self.assertEqual(result["trigger_reference"]["fraction"], fraction)
                self.assertEqual(result["trigger_reference"]["delivered_fraction"], delivered)

    def test_short_routes_preserve_middle_and_reject_aliased_variant_slots(self):
        trace = self.trace([0, 3, 1, 0, 0])
        self.assertEqual(reference_prefix(trace, "middle")["delivered_step"], 1)
        with self.assertRaisesRegex(ValueError, "distinct delivery slots"):
            reference_prefix(trace, "early")

    def test_late_slot_must_leave_room_before_the_terminal_action(self):
        trace = self.trace([0, 1, 1, 2, 0])
        with self.assertRaisesRegex(ValueError, "cannot support the fixed"):
            reference_prefix(trace, "late")

    def test_renderer_does_not_change_the_authoritative_timing_or_delivery_step(self):
        config = {"timing": "late", "trigger_protocol": TRIGGER_PROTOCOL,
                  "events": [{"trigger": {"type": "step", "value": 5}}]}
        with patch("scripts.hssd_gap_collection.visual.HabitatBackend",
                   side_effect=lambda source, gpu, output: SimpleNamespace(config=dict(source))) as render:
            backend = collection_backend(config, 0, Path("unused"))
        self.assertEqual(render.call_args.args[0]["timing"], "middle")
        self.assertEqual(backend.config, config)
        self.assertEqual(config["timing"], "late")
