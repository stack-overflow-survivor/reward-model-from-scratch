---
title: Reward Model from Scratch
emoji: 🧠
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
short_description: Bradley-Terry RM trained on HH-RLHF from scratch
python_version: "3.10"
---

# Reward Model From Scratch

Trains a DistilBERT reward model with Bradley Terry loss on Anthropic preference pairs.

**Status:** Research code | **Stack:** Python, PyTorch, Gradio | **Run:** `python app.py`

[Architecture](#system-architecture) · [Capabilities](#core-capabilities) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks-and-evaluation)

## Core Capabilities

Most RLHF tutorials use prebuilt RM libraries. This project implements the **full reward model training pipeline from first principles**:

* **Bradley Terry loss**: derived mathematically, implemented in pure PyTorch
* **Architecture**: DistilBERT backbone + scalar head (66M params)
* **Dataset**: Anthropic HH RLHF (human helpfulness preference pairs)
* **Reward hacking**: shown in simulation with KL divergence tracking

## The Math

The Bradley Terry model assigns each response a latent quality score r. The probability that response A is preferred over B:

```
P(A ≻ B) = σ(r_A - r_B)
```

Loss = negative log likelihood of observed preferences:
```
L = -log σ(r_chosen - r_rejected)
  = softplus(-(r_chosen - r_rejected))
```

**Why not MSE?** Humans assign relative preferences ("A is better than B"), not absolute quality scores ("A is 7.3/10"). Bradley Terry models exactly ordinal comparisons, not cardinal values.

## Benchmarks And Evaluation

Accuracy figures below are the expected range stated in the training code. No recorded run log, checkpoint, or results file is in this repo.

| Metric | Value |
|---|---|
| Dataset | Anthropic HH RLHF (10K train pairs) |
| Model | DistilBERT base + scalar head |
| Random baseline | 50% preference accuracy |
| Expected after 2 epochs | 70 to 72% preference accuracy |

## Reward Hacking And Goodhart Law

> "When a measure becomes a target, it ceases to be a good measure."

When PPO optimizes against the RM, the policy can learn to exploit proxy reward signals. In the simulation in this repo, RM score keeps rising while true quality falls.

**Mitigation**: KL penalty in the RLHF objective:
```
reward = RM(prompt, response) - β * KL(π_θ || π_ref)
```

## System Architecture

```
reward_model/
├── model.py   # RewardModel: backbone + scalar head
├── loss.py    # BradleyTerryLoss, RewardHackingDetector, KL penalty
└── train.py   # Full training loop, PreferenceDataset, training curves
```

## Quickstart

```bash
git clone https://github.com/stack-overflow-survivor/reward-model-from-scratch
cd reward-model-from-scratch
pip install -r requirements.txt

# Train from scratch on HH-RLHF
python -c "
from reward_model.train import RewardModelTrainer, TrainingConfig, load_hh_rlhf_data
train_data, eval_data = load_hh_rlhf_data(max_train=10000, max_eval=1000)
trainer = RewardModelTrainer(TrainingConfig())
trainer.train(train_data, eval_data)
"

# Run the Gradio demo
python app.py
```

## References

* [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT / RLHF paper)
* [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (reward hacking paper)
* [Anthropic HH RLHF Dataset](https://huggingface.co/datasets/Anthropic/hh-rlhf)

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
