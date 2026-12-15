import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from debate import (  # noqa: E402
    Agent,
    Argument,
    ConsensusMetrics,
    DebateEngine,
    build_demo_agents,
    compute_metrics,
    opposing_pressure,
    supporting_boost,
    update_confidence,
)


class TestArgument(unittest.TestCase):
    def test_weight(self):
        a = Argument("x", strength=0.8, credibility=0.5)
        self.assertAlmostEqual(a.weight(), 0.4)

    def test_clamp(self):
        a = Argument("x", strength=5, credibility=-1)
        self.assertEqual(a.strength, 1.0)
        self.assertEqual(a.credibility, 0.0)

    def test_to_dict(self):
        self.assertIn("text", Argument("x").to_dict())


class TestAgent(unittest.TestCase):
    def test_history_initialized(self):
        a = Agent("a", True)
        self.assertEqual(len(a.confidence_history), 1)

    def test_evidence_top3(self):
        a = Agent("a", True)
        for i in range(5):
            a.add_argument(Argument(str(i), strength=(i + 1) / 5, credibility=1.0))
        # 取最强的三条: 0.6,0.8,1.0 -> 均值 0.8
        self.assertAlmostEqual(a.evidence_strength(), 0.8, places=3)

    def test_no_evidence(self):
        self.assertEqual(Agent("a", True).evidence_strength(), 0.0)


class TestUpdateRules(unittest.TestCase):
    def test_opposing_pressure(self):
        a = Agent("a", True, 0.6)
        a.add_argument(Argument("x", 0.9, 0.9))
        opp = Agent("b", False, 0.7)
        opp.add_argument(Argument("y", 0.8, 0.8))
        self.assertGreater(opposing_pressure(a, [a, opp]), 0.0)

    def test_supporting_boost(self):
        a = Agent("a", True)
        ally = Agent("b", True)
        ally.add_argument(Argument("z", 1.0, 1.0))
        self.assertGreater(supporting_boost(a, [a, ally]), 0.0)

    def test_update_stays_in_range(self):
        a = Agent("a", True, 0.9, 1.0)
        for _ in range(20):
            v = update_confidence(a, [a], lr=0.5)
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)


class TestMetrics(unittest.TestCase):
    def test_empty(self):
        m = compute_metrics([], 1)
        self.assertTrue(m.converged)

    def test_unanimous_low_polarization(self):
        agents = [Agent(f"a{i}", True, 0.7) for i in range(3)]
        m = compute_metrics(agents, 1)
        self.assertEqual(m.polarization, 0.0)
        self.assertAlmostEqual(m.support_share, 1.0)

    def test_disagreement_positive(self):
        agents = [Agent("a", True, 0.95), Agent("b", False, 0.1)]
        m = compute_metrics(agents, 1)
        self.assertGreater(m.disagreement, 0.0)

    def test_to_dict(self):
        m = compute_metrics([Agent("a", True)], 2)
        self.assertIn("disagreement", m.to_dict())


class TestDebateEngine(unittest.TestCase):
    def test_step_appends_metric(self):
        e = DebateEngine("命题", build_demo_agents())
        e.step(1)
        self.assertEqual(len(e.metrics), 1)

    def test_run_produces_verdict(self):
        e = DebateEngine("命题", build_demo_agents())
        v = e.run(max_rounds=8)
        self.assertIn(v.outcome, ("支持", "反对", "僵持"))
        self.assertTrue(e.metrics)

    def test_confidence_history_grows(self):
        e = DebateEngine("命题", build_demo_agents())
        before = len(e.agents[0].confidence_history)
        e.run(max_rounds=3)
        self.assertGreater(len(e.agents[0].confidence_history), before)

    def test_json_roundtrip(self):
        e = DebateEngine("命题", build_demo_agents())
        e.run(max_rounds=3)
        self.assertIn("命题", e.to_json())
        self.assertIn("agents", e.to_json())

    def test_single_side_no_crash(self):
        e = DebateEngine("命题", [Agent("a", True, 0.7)])
        v = e.run(max_rounds=3)
        self.assertIn(v.outcome, ("支持", "反对", "僵持"))


if __name__ == "__main__":
    unittest.main()
