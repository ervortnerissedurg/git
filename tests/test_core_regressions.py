import unittest

from core.knowledge_graph import build_ai_intro_graph
from core.path_planner import PathPlanner
from core.student_profile import StudentProfile


class CoreRegressionTests(unittest.TestCase):
    def test_student_profile_from_dict_uses_real_default_factories(self):
        first = StudentProfile.from_dict({"name": "first"})
        second = StudentProfile.from_dict({"name": "second"})

        self.assertEqual(first.preferred_format, [])
        self.assertEqual(first.interests, [])
        self.assertEqual(first.knowledge_basis, {})
        self.assertIsInstance(first.preferred_format, list)
        self.assertIsInstance(first.knowledge_basis, dict)

        first.interests.append("machine learning")
        self.assertEqual(second.interests, [])

    def test_ai_graph_max_depth_uses_all_nodes(self):
        stats = build_ai_intro_graph().get_stats()
        self.assertEqual(stats["max_depth"], 8)

    def test_learning_pace_limits_path_length(self):
        kg = build_ai_intro_graph()
        planner = PathPlanner(kg, llm_client=object())
        goal = "\u7efc\u5408\u63d0\u5347"
        style = "\u89c6\u89c9\u578b"

        cases = {
            "\u7ec6\u81f4\u6df1\u5165": 4,
            "\u4e2d\u7b49": 6,
            "\u5feb\u901f": 10,
            "\u5feb\u901f\u63a8\u8fdb": 10,
        }
        for pace, expected_steps in cases.items():
            with self.subTest(pace=pace):
                profile = StudentProfile(
                    learning_pace=pace,
                    goal_orientation=goal,
                    cognitive_style=style,
                )
                plan = planner.plan(profile, use_llm_review=False)
                self.assertEqual(plan.total_steps, expected_steps)


if __name__ == "__main__":
    unittest.main()
