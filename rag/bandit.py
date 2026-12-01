"""LinUCB contextual bandit for retrieval-depth and abstention decisions.

Actions (arms):
- abstain    (k=0): return "I don't know." without calling the generator.
- retrieve_1 (k=1): pass the top-1 retrieved chunk to the generator.
- retrieve_3 (k=3): pass the top-3 retrieved chunks to the generator.
- retrieve_5 (k=5): pass the top-5 retrieved chunks to the generator.

Reward:
- +1.0 for a correct answer
- -2.0 for a wrong answer
-  0.0 for abstaining
- minus (token_cost_lambda * tokens_used)

Because wrong answers carry a -2.0 penalty while abstaining scores 0.0,
the break-even accuracy before token cost is 2/3 (~66.7%). Early in
training when the learner is uncertain, it can collapse into abstaining
almost always unless exploration (alpha * UCB bonus) is active.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag.config import (
    BANDIT_ALPHA,
    BANDIT_ARM_K,
    BANDIT_ARMS,
    BANDIT_LAMBDA,
    BANDIT_TOKEN_COST,
    MAX_CHARS,
)
from rag.types import Chunk

CONTEXT_DIM = 7


def extract_context(
    question: str,
    hits: list[tuple[Chunk, float]],
    max_chars: int = MAX_CHARS,
) -> np.ndarray:
    """Build a bounded 7D context vector from the query and ranked hits.

    Features:
    0: bias (1.0)
    1: top1_score (cosine similarity of rank-1 hit, 0.0 if no hits)
    2: score_gap_1_2 (top1 - top2, 0.0 if < 2 hits)
    3: score_gap_1_3 (top1 - top3, 0.0 if < 3 hits)
    4: mean_top3_score (mean similarity over up to top-3 hits)
    5: query_len_norm (word count / 20.0, clipped to [0, 1])
    6: top1_len_norm (top-1 chunk char length / max_chars, clipped to [0, 1])
    """
    scores = [float(score) for _chunk, score in hits]
    top1 = scores[0] if scores else 0.0
    gap_1_2 = max(0.0, top1 - scores[1]) if len(scores) >= 2 else 0.0
    gap_1_3 = max(0.0, top1 - scores[2]) if len(scores) >= 3 else 0.0
    top3 = scores[:3]
    mean_top3 = sum(top3) / len(top3) if top3 else 0.0

    word_count = len(question.strip().split())
    query_len_norm = min(word_count / 20.0, 1.0)

    if hits and max_chars > 0:
        top1_len_norm = min(len(hits[0][0].text) / float(max_chars), 1.0)
    else:
        top1_len_norm = 0.0

    return np.array(
        [
            1.0,
            top1,
            gap_1_2,
            gap_1_3,
            mean_top3,
            query_len_norm,
            top1_len_norm,
        ],
        dtype=np.float64,
    )


def compute_reward(
    abstained: bool,
    correct: bool | None,
    tokens_used: int | None = 0,
    token_cost_lambda: float = BANDIT_TOKEN_COST,
) -> float:
    """Compute the scalar bandit reward for one decision.

    - Abstaining: 0.0 - token_cost_lambda * tokens_used (usually 0 tokens)
    - Correct answer: +1.0 - token_cost_lambda * tokens_used
    - Wrong answer: -2.0 - token_cost_lambda * tokens_used
    """
    if token_cost_lambda < 0:
        raise ValueError("token_cost_lambda must be non-negative")
    tokens = max(0, int(tokens_used or 0))
    token_penalty = float(token_cost_lambda) * tokens
    if abstained:
        return 0.0 - token_penalty
    if correct is None:
        raise ValueError("correct must be True or False when abstained is False")
    base = 1.0 if correct else -2.0
    return base - token_penalty


@dataclass
class ArmDecision:
    """Result of a single LinUCB arm selection."""

    arm: str
    k: int
    ucb_scores: dict[str, float]
    expected_rewards: dict[str, float]
    exploration_bonuses: dict[str, float]


class LinUCBPolicy:
    """Disjoint LinUCB contextual bandit over retrieval depth and abstention."""

    def __init__(
        self,
        arms: tuple[str, ...] = BANDIT_ARMS,
        arm_k: dict[str, int] | None = None,
        context_dim: int = CONTEXT_DIM,
        alpha: float = BANDIT_ALPHA,
        reg_lambda: float = BANDIT_LAMBDA,
    ) -> None:
        if not arms:
            raise ValueError("LinUCBPolicy requires at least one arm")
        if context_dim < 1:
            raise ValueError("context_dim must be at least 1")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        if reg_lambda <= 0:
            raise ValueError("reg_lambda must be positive")

        self.arms = tuple(arms)
        self.arm_k = dict(BANDIT_ARM_K if arm_k is None else arm_k)
        for arm in self.arms:
            if arm not in self.arm_k:
                raise ValueError(f"Missing retrieval depth k for arm {arm!r}")

        self.context_dim = int(context_dim)
        self.alpha = float(alpha)
        self.reg_lambda = float(reg_lambda)

        self.A: dict[str, np.ndarray] = {
            arm: self.reg_lambda * np.eye(self.context_dim, dtype=np.float64)
            for arm in self.arms
        }
        self.b: dict[str, np.ndarray] = {
            arm: np.zeros(self.context_dim, dtype=np.float64)
            for arm in self.arms
        }
        self.counts: dict[str, int] = {arm: 0 for arm in self.arms}
        self.total_rewards: dict[str, float] = {arm: 0.0 for arm in self.arms}

    def select_arm(
        self,
        context: np.ndarray,
        available_arms: tuple[str, ...] | None = None,
    ) -> ArmDecision:
        """Select the arm with the highest Upper Confidence Bound."""
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.context_dim:
            raise ValueError(
                f"Expected context of dim {self.context_dim}, got {x.shape[0]}"
            )

        candidates = self.arms if available_arms is None else tuple(available_arms)
        if not candidates:
            raise ValueError("available_arms cannot be empty")

        ucb_scores: dict[str, float] = {}
        expected_rewards: dict[str, float] = {}
        exploration_bonuses: dict[str, float] = {}

        best_arm = candidates[0]
        best_ucb = float("-inf")

        for arm in candidates:
            A_inv = np.linalg.inv(self.A[arm])
            theta = A_inv @ self.b[arm]
            mean = float(theta @ x)
            variance = max(0.0, float(x @ A_inv @ x))
            bonus = self.alpha * float(np.sqrt(variance))
            ucb = mean + bonus

            expected_rewards[arm] = mean
            exploration_bonuses[arm] = bonus
            ucb_scores[arm] = ucb

            if ucb > best_ucb + 1e-12:
                best_ucb = ucb
                best_arm = arm

        return ArmDecision(
            arm=best_arm,
            k=self.arm_k[best_arm],
            ucb_scores=ucb_scores,
            expected_rewards=expected_rewards,
            exploration_bonuses=exploration_bonuses,
        )

    def update(self, arm: str, context: np.ndarray, reward: float) -> None:
        """Update ridge regression statistics A_a and b_a for the chosen arm."""
        if arm not in self.A:
            raise ValueError(f"Unknown arm: {arm!r}")
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.context_dim:
            raise ValueError(
                f"Expected context of dim {self.context_dim}, got {x.shape[0]}"
            )
        r = float(reward)
        self.A[arm] = self.A[arm] + np.outer(x, x)
        self.b[arm] = self.b[arm] + r * x
        self.counts[arm] += 1
        self.total_rewards[arm] += r

    def theta(self, arm: str) -> np.ndarray:
        """Return the current ridge regression weight vector for an arm."""
        if arm not in self.A:
            raise ValueError(f"Unknown arm: {arm!r}")
        return np.linalg.solve(self.A[arm], self.b[arm])

    def to_dict(self) -> dict:
        return {
            "arms": list(self.arms),
            "arm_k": dict(self.arm_k),
            "context_dim": self.context_dim,
            "alpha": self.alpha,
            "reg_lambda": self.reg_lambda,
            "A": {arm: self.A[arm].tolist() for arm in self.arms},
            "b": {arm: self.b[arm].tolist() for arm in self.arms},
            "counts": dict(self.counts),
            "total_rewards": dict(self.total_rewards),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> LinUCBPolicy:
        policy = cls(
            arms=tuple(payload["arms"]),
            arm_k={str(k): int(v) for k, v in payload["arm_k"].items()},
            context_dim=int(payload["context_dim"]),
            alpha=float(payload["alpha"]),
            reg_lambda=float(payload["reg_lambda"]),
        )
        for arm in policy.arms:
            policy.A[arm] = np.asarray(payload["A"][arm], dtype=np.float64)
            policy.b[arm] = np.asarray(payload["b"][arm], dtype=np.float64)
            policy.counts[arm] = int(payload.get("counts", {}).get(arm, 0))
            policy.total_rewards[arm] = float(
                payload.get("total_rewards", {}).get(arm, 0.0)
            )
        return policy

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LinUCBPolicy:
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)
