"""Collection duplicate detection follows task semantics and physical starts."""

from copy import deepcopy
import unittest

from scripts.hssd_merge_collection import signature


class CollectionSignatureTests(unittest.TestCase):
    def test_repeated_execution_metadata_does_not_create_another_case(self):
        original = {
            "scene_group": "scene@hash", "case_id": "first",
            "config": {
                "start_position": [0, 0, 0], "start_rotation_xyzw": [0, 0, 0, 1],
                "initial_goal": "A", "task_type": "replacement", "seed": 7,
                "events": [{"trigger": {"value": 5},
                            "task_update": {"operation": "replace_goal", "old_goal": "A", "new_goal": "B"}}],
            },
        }
        repeated = deepcopy(original)
        repeated["case_id"] = "second"
        repeated["config"]["seed"] = 11
        repeated["config"]["events"][0]["utterance"] = "Go to B instead."
        self.assertEqual(signature(original), signature(repeated))
        repeated["config"]["events"][0]["task_update"]["new_goal"] = "C"
        self.assertNotEqual(signature(original), signature(repeated))
