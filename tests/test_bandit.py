"""Tests for the LinUCB retrieval-depth/abstention learner and reward. No neural nets."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.bandit import CONTEXT_DIM, LinUCBPolicy, compute_reward, extract_context
from rag.config import BANDIT_ARM_K, BANDIT_ARMS
from rag.pipeline import RagPipeline
from rag.store import Index
from rag.types import Chunk, Generation


def _chunk(idx: int, text: str) -> Chunk:
    return Chunk(f"docs/doc.md#{idx}", "docs/doc.md", idx, text)


class RewardTests(unittest.TestCase):
    def test_correct_answer_reward_subtracts_token_cost(self) -> None:
        reward = compute_reward(
            abstained=False,
            correct=True,
            tokens_used=100,
            token_cost_lambda=0.001,
        )
        self.assertAlmostEqual(reward, 0.9, places=6)

    def test_wrong_answer_reward_penalizes_more_than_abstaining(self) -> None:
        wrong = compute_reward(
            abstained=False,
            correct=False,
            tokens_used=100,
            token_cost_lambda=0.001,
        )
        abstain = compute_reward(
            abstained=True,
            correct=None,
            tokens_used=0,
            token_cost_lambda=0.001,
        )
        self.assertAlmostEqual(wrong, -2.1, places=6)
        self.assertAlmostEqual(abstain, 0.0, places=6)
        self.assertLess(wrong, abstain)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            compute_reward(abstained=False, correct=None, tokens_used=10)
        with self.assertRaises(ValueError):
            compute_reward(abstained=True, correct=None, token_cost_lambda=-0.1)


class ContextTests(unittest.TestCase):
    def test_extract_context_shape_and_values(self) -> None:
        hits = [
            (_chunk(0, "a" * 250), 0.85),
            (_chunk(1, "b" * 100), 0.55),
            (_chunk(2, "c" * 100), 0.40),
        ]
        ctx = extract_context("Where are notes stored?", hits, max_chars=500)
        self.assertEqual(ctx.shape, (CONTEXT_DIM,))
        self.assertAlmostEqual(ctx[0], 1.0, places=6)
        self.assertAlmostEqual(ctx[1], 0.85, places=6)
        self.assertAlmostEqual(ctx[2], 0.30, places=6)
        self.assertAlmostEqual(ctx[3], 0.45, places=6)
        self.assertAlmostEqual(ctx[4], 0.60, places=6)
        self.assertAlmostEqual(ctx[5], 4 / 20.0, places=6)
        self.assertAlmostEqual(ctx[6], 0.50, places=6)

    def test_extract_context_handles_empty_hits(self) -> None:
        ctx = extract_context("Hello", [])
        self.assertEqual(ctx.shape, (CONTEXT_DIM,))
        self.assertAlmostEqual(ctx[0], 1.0, places=6)
        self.assertTrue(np.allclose(ctx[1:5], 0.0))


class LinUCBTests(unittest.TestCase):
    def test_default_arms_cover_1_3_5_and_abstain(self) -> None:
        policy = LinUCBPolicy()
        self.assertEqual(policy.arms, BANDIT_ARMS)
        self.assertEqual(policy.arm_k, BANDIT_ARM_K)
        self.assertEqual(policy.arm_k["abstain"], 0)
        self.assertEqual(policy.arm_k["retrieve_1"], 1)
        self.assertEqual(policy.arm_k["retrieve_3"], 3)
        self.assertEqual(policy.arm_k["retrieve_5"], 5)

    def test_exploration_bonus_decreases_with_observations(self) -> None:
        policy = LinUCBPolicy(alpha=1.0, reg_lambda=1.0)
        x = np.array([1.0, 0.8, 0.2, 0.3, 0.6, 0.25, 0.5], dtype=np.float64)
        before = policy.select_arm(x).exploration_bonuses["retrieve_1"]
        policy.update("retrieve_1", x, 0.9)
        after = policy.select_arm(x).exploration_bonuses["retrieve_1"]
        self.assertLess(after, before)

    def test_learns_depth_and_abstention_on_synthetic_contexts(self) -> None:
        policy = LinUCBPolicy(alpha=0.1, reg_lambda=0.01)
        high_conf = np.array([1.0, 0.95, 0.45, 0.55, 0.65, 0.2, 0.5], dtype=np.float64)
        medium_conf = np.array([1.0, 0.60, 0.05, 0.10, 0.55, 0.3, 0.5], dtype=np.float64)
        low_conf = np.array([1.0, 0.15, 0.01, 0.02, 0.14, 0.2, 0.5], dtype=np.float64)

        for _ in range(30):
            policy.update("retrieve_1", high_conf, 0.95)
            policy.update("retrieve_3", high_conf, 0.80)
            policy.update("retrieve_5", high_conf, 0.65)
            policy.update("abstain", high_conf, 0.0)

            policy.update("retrieve_1", medium_conf, -2.05)
            policy.update("retrieve_3", medium_conf, 0.85)
            policy.update("retrieve_5", medium_conf, 0.70)
            policy.update("abstain", medium_conf, 0.0)

            policy.update("retrieve_1", low_conf, -2.05)
            policy.update("retrieve_3", low_conf, -2.15)
            policy.update("retrieve_5", low_conf, -2.25)
            policy.update("abstain", low_conf, 0.0)

        self.assertEqual(policy.select_arm(high_conf).arm, "retrieve_1")
        self.assertEqual(policy.select_arm(medium_conf).arm, "retrieve_3")
        self.assertEqual(policy.select_arm(low_conf).arm, "abstain")

    def test_sub_two_thirds_accuracy_prefers_abstain_when_greedy(self) -> None:
        # With +1 correct / -2 wrong, expected reward is < 0 whenever accuracy < 2/3.
        policy = LinUCBPolicy(alpha=0.0, reg_lambda=1.0)
        x = np.array([1.0, 0.5, 0.05, 0.1, 0.45, 0.2, 0.5], dtype=np.float64)
        # 50% accuracy: 5 correct (+1) and 5 wrong (-2) -> mean -0.5 < 0 (abstain)
        for i in range(10):
            policy.update("retrieve_1", x, 1.0 if i % 2 == 0 else -2.0)
            policy.update("retrieve_3", x, 1.0 if i % 2 == 0 else -2.0)
            policy.update("retrieve_5", x, 1.0 if i % 2 == 0 else -2.0)
            policy.update("abstain", x, 0.0)
        self.assertEqual(policy.select_arm(x).arm, "abstain")

    def test_save_and_load_roundtrip(self) -> None:
        policy = LinUCBPolicy(alpha=0.75, reg_lambda=1.5)
        x = np.array([1.0, 0.7, 0.1, 0.2, 0.5, 0.3, 0.4], dtype=np.float64)
        policy.update("retrieve_3", x, 0.88)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "linucb_state.json"
            policy.save(path)
            loaded = LinUCBPolicy.load(path)

        self.assertEqual(loaded.alpha, 0.75)
        self.assertEqual(loaded.reg_lambda, 1.5)
        self.assertEqual(loaded.counts["retrieve_3"], 1)
        self.assertAlmostEqual(loaded.total_rewards["retrieve_3"], 0.88, places=6)
        self.assertTrue(np.allclose(loaded.A["retrieve_3"], policy.A["retrieve_3"]))
        self.assertTrue(np.allclose(loaded.b["retrieve_3"], policy.b["retrieve_3"]))


class _FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([np.array([1.0, 0.0], dtype=np.float32) for _ in texts])


class _RecordingGenerator:
    def __init__(self) -> None:
        self.seen_counts: list[int] = []

    def generate(self, question: str, passages: list[Chunk]) -> Generation:
        self.seen_counts.append(len(passages))
        return Generation(
            text="Notes live in Northstar.",
            shown=list(passages),
            prompt_tokens=20 * len(passages),
        )


class BanditPipelineTests(unittest.TestCase):
    def _index(self) -> Index:
        chunks = [_chunk(i, f"chunk {i}") for i in range(6)]
        vectors = np.array(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.8, 0.2],
                [0.7, 0.3],
                [0.6, 0.4],
                [0.1, 0.9],
            ],
            dtype=np.float32,
        )
        return Index(chunks, vectors, meta={})

    def test_pipeline_uses_bandit_arm_depth_and_updates_on_feedback(self) -> None:
        policy = LinUCBPolicy(alpha=0.0, reg_lambda=1.0)
        # Seed retrieve_3 as the clearly best arm
        dummy_x = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.15, 0.014], dtype=np.float64)
        policy.update("retrieve_3", dummy_x, 1.0)

        gen = _RecordingGenerator()
        pipeline = RagPipeline(self._index(), _FakeEmbedder(), gen, bandit=policy)
        answer = pipeline.ask("Where are notes?")

        self.assertEqual(answer.arm, "retrieve_3")
        self.assertEqual(gen.seen_counts, [3])
        self.assertFalse(answer.abstained)
        self.assertEqual(answer.prompt_tokens, 60)

        reward = pipeline.record_feedback(answer, correct=True, token_cost_lambda=0.001)
        self.assertAlmostEqual(reward, 1.0 - 0.06, places=6)
        self.assertEqual(policy.counts["retrieve_3"], 2)


if __name__ == "__main__":
    unittest.main()
