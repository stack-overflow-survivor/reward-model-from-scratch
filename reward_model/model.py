"""
Reward Model Architecture

A reward model takes a (prompt, response) pair and outputs a scalar score
representing how "good" the response is according to human preferences.

Architecture: pretrained language model backbone + linear scalar head
  - Backbone: DistilBERT (66M params, fast, good for demonstration)
  - Scalar head: Linear(hidden_size, 1) — one number per response
  - No softmax — raw scalar, sign doesn't matter, only relative ordering does

During RLHF:
  1. Collect human preference pairs (response A is better than response B)
  2. Train RM to assign higher score to preferred response
  3. Use RM as reward signal for PPO fine-tuning of the policy LLM
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig
from typing import Optional, Tuple


class RewardModel(nn.Module):
    """
    Reward Model: backbone LM + scalar head.

    Input: tokenized (prompt + response) pair
    Output: scalar reward score (higher = more preferred)

    The key design choice: we pool the last token's hidden state
    (like a GPT-style model) or the [CLS] token (BERT-style).
    For decoder-only models, last-token pooling is standard.
    """

    def __init__(self, backbone_name: str = "distilbert-base-uncased"):
        super().__init__()
        self.backbone_name = backbone_name
        config = AutoConfig.from_pretrained(backbone_name)

        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden_size = config.hidden_size  # 768 for DistilBERT

        # Scalar head: maps pooled representation to a single reward value
        self.reward_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

        # Initialize head with small weights for training stability
        for module in self.reward_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Returns reward scalar for each item in the batch.
        Shape: (batch_size,)
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # DistilBERT outputs: last_hidden_state [batch, seq_len, hidden]
        # Use [CLS] token (position 0) as the sequence representation
        cls_hidden = outputs.last_hidden_state[:, 0, :]  # [batch, hidden]

        reward = self.reward_head(cls_hidden)  # [batch, 1]
        return reward.squeeze(-1)  # [batch]

    def get_rewards_for_pair(
        self,
        chosen_input_ids: torch.Tensor,
        chosen_attention_mask: torch.Tensor,
        rejected_input_ids: torch.Tensor,
        rejected_attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience method: compute rewards for a preference pair."""
        r_chosen = self.forward(chosen_input_ids, chosen_attention_mask)
        r_rejected = self.forward(rejected_input_ids, rejected_attention_mask)
        return r_chosen, r_rejected

    def score_text(self, text: str, tokenizer, device: str = "cpu") -> float:
        """Score a single text string (for inference)."""
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(device)
        with torch.no_grad():
            reward = self.forward(**inputs)
        return reward.item()


def create_reward_model(backbone_name: str = "distilbert-base-uncased") -> Tuple:
    """Factory: create model + tokenizer pair."""
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    model = RewardModel(backbone_name=backbone_name)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[RewardModel] {backbone_name}: {n_params/1e6:.1f}M trainable parameters")
    return model, tokenizer
