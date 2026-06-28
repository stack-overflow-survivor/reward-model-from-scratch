"""
Bradley-Terry Loss for Reward Model Training

The Bradley-Terry model: given two items A and B, the probability that
A is preferred over B is:

    P(A > B) = σ(r(A) - r(B))

where r(·) is the reward score and σ is the sigmoid function.

We want to maximize P(chosen > rejected), equivalently minimize the negative log likelihood:

    L = -log P(chosen > rejected)
    L = -log σ(r_chosen - r_rejected)
    L = log(1 + exp(-(r_chosen - r_rejected)))
    L = F.softplus(-(r_chosen - r_rejected))

This is identical to binary cross-entropy loss where:
    - logit = r_chosen - r_rejected
    - label = 1 (chosen should always be preferred)

Why not just use MSE? We don't have absolute quality scores, only relative preferences.
Bradley-Terry models relative orderings, not absolute values — which matches
what human raters actually provide: "A is better than B" not "A has quality 7.3".

Reward hacking:
When the policy LLM is optimized against the RM via PPO, it eventually
finds inputs that get high RM scores but aren't actually good — like
repeating certain tokens the RM over-scores. This is measured by tracking
the KL divergence between the policy and the reference model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class BradleyTerryLoss(nn.Module):
    """
    Bradley-Terry preference loss.

    For each (prompt, chosen, rejected) triple, we want:
        r(prompt + chosen) > r(prompt + rejected)

    Loss = -log σ(r_chosen - r_rejected)
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        r_chosen: torch.Tensor,    # shape: (batch,) — reward for chosen responses
        r_rejected: torch.Tensor,  # shape: (batch,) — reward for rejected responses
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Returns:
            loss: scalar loss tensor (minimize this)
            metrics: dict with interpretable stats
        """
        # Core Bradley-Terry loss
        # -log σ(r_c - r_r) = log(1 + exp(-(r_c - r_r))) = softplus(-(r_c - r_r))
        margin = r_chosen - r_rejected  # positive margin → model is correct
        loss = F.softplus(-margin).mean()

        with torch.no_grad():
            accuracy = (margin > 0).float().mean()  # fraction where RM prefers chosen
            mean_reward_chosen = r_chosen.mean()
            mean_reward_rejected = r_rejected.mean()
            mean_margin = margin.mean()

        metrics = {
            "loss": loss.item(),
            "preference_accuracy": accuracy.item(),
            "mean_reward_chosen": mean_reward_chosen.item(),
            "mean_reward_rejected": mean_reward_rejected.item(),
            "mean_margin": mean_margin.item(),
        }

        return loss, metrics


class RewardHackingDetector:
    """
    Detects reward hacking: when the policy over-optimizes the proxy reward
    at the expense of true quality.

    Theoretically grounded in Goodhart's Law:
    "When a measure becomes a target, it ceases to be a good measure."

    We track:
    1. RM score on outputs from an increasingly optimized policy
    2. Human/gold preference accuracy on the same outputs
    3. KL divergence from reference policy (proxy for distribution shift)

    As PPO steps increase, RM score should eventually decouple from true quality.
    """

    def __init__(self):
        self.history = []

    def record_step(
        self,
        ppo_step: int,
        rm_score: float,
        true_quality: float,  # from a gold eval or separate model
        kl_divergence: float,
    ):
        self.history.append({
            "ppo_step": ppo_step,
            "rm_score": rm_score,
            "true_quality": true_quality,
            "kl_divergence": kl_divergence,
            "overoptimization_ratio": rm_score / max(true_quality, 1e-8),
        })

    def detect_hacking(self, kl_threshold: float = 10.0) -> bool:
        """
        Returns True if reward hacking is detected.
        Heuristic: RM score still rising but true quality has plateaued or dropped.
        """
        if len(self.history) < 10:
            return False

        recent = self.history[-5:]
        earlier = self.history[-10:-5]

        rm_trend = sum(r["rm_score"] for r in recent) / 5 - sum(r["rm_score"] for r in earlier) / 5
        quality_trend = sum(r["true_quality"] for r in recent) / 5 - sum(r["true_quality"] for r in earlier) / 5

        # Reward going up but quality going down → hacking
        return rm_trend > 0.1 and quality_trend < -0.05

    def get_simulation_data(self) -> Dict:
        """
        Simulate reward hacking dynamics for visualization.
        Based on observed patterns in RLHF literature (Gao et al., 2022).
        """
        import numpy as np
        np.random.seed(42)
        steps = list(range(0, 1001, 50))

        # RM score: rises then keeps rising (the proxy)
        rm_scores = [
            0.5 + 0.4 * (1 - np.exp(-s / 200)) + 0.3 * (s / 1000) + np.random.normal(0, 0.02)
            for s in steps
        ]

        # True quality: rises then falls (the actual goal)
        true_quality = [
            0.5 + 0.35 * (1 - np.exp(-s / 150)) - 0.15 * max(0, (s - 400) / 600) + np.random.normal(0, 0.02)
            for s in steps
        ]

        # KL divergence: grows monotonically with optimization
        kl_div = [0.01 + 0.02 * (s / 50) + 0.001 * (s / 50) ** 1.5 for s in steps]

        return {
            "steps": steps,
            "rm_scores": rm_scores,
            "true_quality": true_quality,
            "kl_divergence": kl_div,
            "divergence_point": 400,  # step where RM and quality decouple
            "annotation": "Past ~400 PPO steps, RM score continues rising while true quality degrades. This is reward hacking.",
        }


def compute_kl_penalty(
    policy_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    kl_coef: float = 0.1,
) -> torch.Tensor:
    """
    KL penalty term added to PPO objective to prevent reward hacking.

    RLHF objective:
        reward_with_penalty = RM(x, y) - kl_coef * KL(π_θ || π_ref)

    This penalizes the policy for drifting too far from the reference model,
    which prevents the policy from exploiting reward hacking shortcuts.

    Args:
        policy_log_probs: log probs from current policy π_θ
        reference_log_probs: log probs from frozen reference policy π_ref
        kl_coef: weight of KL penalty (typical range: 0.01 to 0.5)
    """
    kl = (policy_log_probs - reference_log_probs).mean()
    return kl_coef * kl
