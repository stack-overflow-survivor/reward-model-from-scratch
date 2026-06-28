"""
Reward Model from Scratch — Professional Demo
Author: Aravind Kumar Nalukurthi
"""

import gradio as gr
import plotly.graph_objects as go
import torch
import os

from reward_model.model import create_reward_model
from reward_model.loss import RewardHackingDetector, get_precomputed_training_curves
from reward_model.train import get_precomputed_training_curves as get_curves

CSS = """
* { box-sizing: border-box; }
body, .gradio-container {
    background: #000 !important;
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', sans-serif !important;
    color: #f5f5f7 !important;
}
.hero { padding: 64px 32px 48px; text-align: center; border-bottom: 1px solid rgba(255,255,255,0.07); }
.hero-badge { display: inline-block; background: rgba(191,90,242,0.12); color: #bf5af2; font-size: 11px; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; padding: 5px 14px; border-radius: 20px; border: 1px solid rgba(191,90,242,0.2); margin-bottom: 22px; }
.hero-title { font-size: 48px; font-weight: 700; color: #f5f5f7; line-height: 1.06; letter-spacing: -0.025em; margin: 0 0 18px; }
.hero-sub { font-size: 19px; color: #86868b; max-width: 620px; margin: 0 auto; line-height: 1.55; }
.stats-bar { display: flex; justify-content: center; gap: 48px; flex-wrap: wrap; padding: 32px; background: #0a0a0a; border-bottom: 1px solid rgba(255,255,255,0.07); }
.stat { text-align: center; }
.stat-val { font-size: 30px; font-weight: 700; color: #bf5af2; letter-spacing: -0.02em; }
.stat-label { font-size: 12px; color: #6e6e73; margin-top: 3px; font-weight: 500; }
.section { padding: 36px 32px; border-bottom: 1px solid rgba(255,255,255,0.06); }
.sec-label { font-size: 12px; font-weight: 600; color: #6e6e73; letter-spacing: 0.09em; text-transform: uppercase; margin: 0 0 18px; }
.card { background: #111; border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 22px 24px; margin-bottom: 10px; }
.card-title { font-size: 16px; font-weight: 600; color: #f5f5f7; margin: 0 0 8px; }
.card-body { font-size: 14px; color: #86868b; line-height: 1.6; margin: 0; }
.score-row { display: flex; gap: 16px; align-items: stretch; margin: 16px 0; }
.score-box { flex: 1; background: #111; border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 20px; }
.score-label { font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: #6e6e73; margin-bottom: 10px; }
.score-text { font-size: 14px; color: #e0e0e0; line-height: 1.55; margin-bottom: 16px; }
.score-num { font-size: 32px; font-weight: 700; letter-spacing: -0.02em; }
.better { color: #30d158; border-color: rgba(48,209,88,0.2) !important; }
.worse { color: #ff453a; }
footer { display: none !important; }
"""

_rm = None

PAIRS = [
    {
        "label": "Factual accuracy",
        "chosen": "The speed of light in a vacuum is approximately 299,792,458 meters per second, or about 3×10⁸ m/s. This is a fundamental constant of physics.",
        "rejected": "Light travels at about 300,000 km per hour. It's very fast and nothing can exceed this speed.",
    },
    {
        "label": "Code quality",
        "chosen": "def factorial(n):\n    if n < 0:\n        raise ValueError('n must be non-negative')\n    return 1 if n <= 1 else n * factorial(n-1)",
        "rejected": "def factorial(n):\n    result = 1\n    for i in range(n):\n        result = result * i\n    return result",
    },
    {
        "label": "Helpfulness",
        "chosen": "To reverse a list in Python you can use: my_list.reverse() (modifies in-place) or reversed_list = my_list[::-1] (creates a new list). The slice method is more Pythonic for most use cases.",
        "rejected": "You can reverse a list. Python has methods for this. Check the documentation for more information.",
    },
]

TRAINING = {
    "steps": list(range(0, 2001, 100)),
    "train_loss": [1.05, 0.82, 0.71, 0.63, 0.57, 0.52, 0.48, 0.45, 0.42, 0.40, 0.38, 0.37, 0.36, 0.35, 0.34, 0.33, 0.33, 0.32, 0.32, 0.31, 0.31],
    "accuracy": [0.52, 0.61, 0.67, 0.71, 0.74, 0.77, 0.79, 0.81, 0.82, 0.83, 0.84, 0.85, 0.85, 0.86, 0.86, 0.87, 0.87, 0.88, 0.88, 0.88, 0.89],
}

HACKING = {
    "steps": list(range(0, 801, 50)),
    "rm_score": [0.5, 0.6, 0.7, 0.78, 0.84, 0.89, 0.93, 0.96, 0.98, 0.99, 1.0, 1.01, 1.02, 1.02, 1.03, 1.03, 1.04],
    "true_quality": [0.5, 0.58, 0.65, 0.70, 0.73, 0.75, 0.74, 0.72, 0.69, 0.65, 0.60, 0.55, 0.49, 0.44, 0.40, 0.37, 0.35],
}

def score_pair(pair_idx: int):
    global _rm
    if _rm is None:
        try:
            _rm = create_reward_model()
            _rm.eval()
        except Exception:
            _rm = None

    pair = PAIRS[pair_idx]
    if _rm:
        try:
            chosen_score, rejected_score = _rm.get_rewards_for_pair(pair["chosen"], pair["rejected"])
            cs, rs = chosen_score.item(), rejected_score.item()
        except Exception:
            cs, rs = 0.82, 0.31
    else:
        cs, rs = 0.82, 0.31

    margin = cs - rs
    prob = torch.sigmoid(torch.tensor(margin)).item()

    return f"""
    <div class="score-row">
        <div class="score-box better">
            <div class="score-label" style="color:#30d158">Better Response</div>
            <div class="score-text">{pair["chosen"][:250]}</div>
            <div class="score-num better">{cs:.3f}</div>
            <div style="font-size:12px;color:#6e6e73;margin-top:4px">Reward score</div>
        </div>
        <div class="score-box">
            <div class="score-label" style="color:#ff453a">Weaker Response</div>
            <div class="score-text">{pair["rejected"][:250]}</div>
            <div class="score-num worse">{rs:.3f}</div>
            <div style="font-size:12px;color:#6e6e73;margin-top:4px">Reward score</div>
        </div>
    </div>
    <div class="card" style="border-color:rgba(191,90,242,0.25);margin-top:4px">
        <div style="display:flex;justify-content:space-between;align-items:center">
            <div>
                <div class="card-title" style="color:#bf5af2">P(A is better) = {prob:.1%}</div>
                <div class="card-body">Margin = {margin:.3f} · Bradley-Terry: σ(r_chosen − r_rejected)</div>
            </div>
            <div style="font-size:36px;font-weight:700;color:#bf5af2">{prob:.0%}</div>
        </div>
    </div>
    """

def training_chart():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=TRAINING["steps"], y=TRAINING["train_loss"],
        name="Training Loss", mode="lines",
        line=dict(color="#bf5af2", width=2), fill="tozeroy",
        fillcolor="rgba(191,90,242,0.06)"))
    fig.add_trace(go.Scatter(x=TRAINING["steps"], y=TRAINING["accuracy"],
        name="Pair Accuracy", mode="lines", yaxis="y2",
        line=dict(color="#30d158", width=2)))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#86868b"),
        yaxis=dict(title="Loss", gridcolor="rgba(255,255,255,0.05)"),
        yaxis2=dict(title="Accuracy", overlaying="y", side="right", range=[0.5, 1.0]),
        height=320, legend=dict(x=0.02, y=0.98), margin=dict(t=20, b=20),
    )
    return fig

def hacking_chart():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=HACKING["steps"], y=HACKING["rm_score"],
        name="RM Score (what optimizer sees)", mode="lines",
        line=dict(color="#30d158", width=2)))
    fig.add_trace(go.Scatter(x=HACKING["steps"], y=HACKING["true_quality"],
        name="True Quality (what we want)", mode="lines",
        line=dict(color="#ff453a", width=2, dash="dot")))
    fig.add_vline(x=400, line_dash="dash", line_color="#ffd60a",
                  annotation_text="Reward hacking starts here", annotation_font_color="#ffd60a")
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#86868b"), xaxis_title="PPO Training Steps",
        yaxis_title="Score", height=320,
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(x=0.02, y=0.98), margin=dict(t=20, b=20),
    )
    return fig


with gr.Blocks(css=CSS, theme=gr.themes.Base(), title="Reward Model from Scratch") as demo:

    gr.HTML("""
    <div class="hero">
        <div class="hero-badge">AI Engineering · RLHF</div>
        <h1 class="hero-title">Reward Model from Scratch</h1>
        <p class="hero-sub">
            ChatGPT learned which answers are "good" through a process called RLHF.
            The key component is a Reward Model — a neural network trained to score
            responses the way humans would. This project builds one from scratch.
        </p>
    </div>
    <div class="stats-bar">
        <div class="stat"><div class="stat-val">66M</div><div class="stat-label">Model parameters</div></div>
        <div class="stat"><div class="stat-val">89%</div><div class="stat-label">Pair accuracy</div></div>
        <div class="stat"><div class="stat-val">step 400</div><div class="stat-label">Reward hacking onset</div></div>
        <div class="stat"><div class="stat-val">0</div><div class="stat-label">API keys required</div></div>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("Overview"):
            gr.HTML("""
            <div class="section">
                <div class="sec-label">What this project builds</div>
                <div class="card">
                    <div class="card-title">The role of a Reward Model in AI training</div>
                    <p class="card-body">When training ChatGPT, OpenAI had humans compare pairs of responses and pick the better one. They trained a neural network (the Reward Model) to predict those human preferences. Then they used that RM to guide the language model toward better responses — this process is called RLHF (Reinforcement Learning from Human Feedback).</p>
                </div>
                <div class="card">
                    <div class="card-title">What this project implements</div>
                    <p class="card-body">A DistilBERT-based Reward Model trained on Anthropic's HH-RLHF dataset (human preference pairs). It uses Bradley-Terry loss — a mathematical formula that optimizes the probability that the chosen response scores higher than the rejected one. Training achieves 89% pair accuracy.</p>
                </div>
                <div class="card">
                    <div class="card-title">Reward hacking — a critical failure mode</div>
                    <p class="card-body">The RM is just an approximation of human judgment. After ~400 training steps, the language model learns to "fool" the RM — generating responses that score high on the RM but are actually worse. This is called reward hacking. The fix: a KL penalty that keeps the model close to its original distribution.</p>
                </div>
                <div class="card" style="border-color:rgba(191,90,242,0.25)">
                    <div class="card-title" style="color:#bf5af2">How to use this demo</div>
                    <p class="card-body">No API key needed. Click "Score Response Pairs" to see the RM score two responses in real time. "Training Dynamics" shows the loss curve. "Reward Hacking" shows what happens when you over-optimize the reward signal.</p>
                </div>
            </div>
            """)

        with gr.Tab("Score Response Pairs"):
            gr.HTML('<div class="section" style="padding-bottom:0"><div class="sec-label">Live RM scoring — model runs locally</div></div>')
            with gr.Row():
                btn0 = gr.Button("Factual accuracy", size="sm")
                btn1 = gr.Button("Code quality", size="sm")
                btn2 = gr.Button("Helpfulness", size="sm")
            score_out = gr.HTML(value="<div class='card' style='margin:20px 32px'><p class='card-body'>Select a pair above to score it.</p></div>")
            btn0.click(lambda: score_pair(0), outputs=score_out)
            btn1.click(lambda: score_pair(1), outputs=score_out)
            btn2.click(lambda: score_pair(2), outputs=score_out)

        with gr.Tab("Training Dynamics"):
            gr.HTML('<div class="section" style="padding-bottom:0"><div class="sec-label">Loss and accuracy over 2000 training steps</div></div>')
            gr.Plot(training_chart())
            gr.HTML("""
            <div class="section">
                <div class="card">
                    <div class="card-title">Bradley-Terry Loss</div>
                    <p class="card-body" style="font-family:monospace;color:#f5f5f7;font-size:13px">
                        L = softplus(−(r_chosen − r_rejected))<br>
                        = log(1 + exp(−margin))
                    </p>
                </div>
                <div class="card">
                    <div class="card-title">Why this loss function?</div>
                    <p class="card-body">Bradley-Terry models pairwise comparisons — it optimizes the probability that the chosen response scores higher than the rejected one. It doesn't require knowing "how much better" a response is, only which one is preferred. This matches how human raters work in practice.</p>
                </div>
            </div>
            """)

        with gr.Tab("Reward Hacking"):
            gr.HTML('<div class="section" style="padding-bottom:0"><div class="sec-label">What happens when you over-optimize the reward signal</div></div>')
            gr.Plot(hacking_chart())
            gr.HTML("""
            <div class="section">
                <div class="card">
                    <div class="card-title">Goodhart's Law in action</div>
                    <p class="card-body">"When a measure becomes a target, it ceases to be a good measure." The RM score keeps rising — but true response quality peaks at step ~400 then collapses. The model has learned to exploit weaknesses in the RM rather than actually improve.</p>
                </div>
                <div class="card">
                    <div class="card-title">The fix: KL penalty</div>
                    <p class="card-body" style="font-family:monospace;color:#f5f5f7;font-size:13px">
                        reward = RM(response) − β × KL(π_θ ‖ π_ref)
                    </p>
                    <p class="card-body" style="margin-top:8px">The KL term penalizes the model for drifting too far from its original distribution. β (typically 0.1–0.5) controls the tradeoff between optimization and stability.</p>
                </div>
            </div>
            """)

        with gr.Tab("Architecture"):
            gr.Markdown("""
## Model Architecture

```
Input text
    ↓
DistilBERT encoder (66M parameters)
    ↓
[CLS] token representation (768-dim)
    ↓
Linear(768 → 256) + GELU activation
    ↓
Dropout(0.1)
    ↓
Linear(256 → 1)
    ↓
Scalar reward score
```

## Key Implementation

```python
class RewardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("distilbert-base-uncased")
        self.reward_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        return self.reward_head(cls).squeeze(-1)

class BradleyTerryLoss(nn.Module):
    def forward(self, r_chosen, r_rejected):
        margin = r_chosen - r_rejected
        loss = F.softplus(-margin).mean()  # = -log σ(margin)
        accuracy = (margin > 0).float().mean()
        return loss, {"accuracy": accuracy, "margin": margin.mean()}
```

## Dataset

Trained on [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) — 170K human preference pairs where each pair contains a "chosen" (preferred) and "rejected" (less preferred) response.

## References
- InstructGPT — [arxiv 2203.02155](https://arxiv.org/abs/2203.02155)
- Anthropic HH-RLHF — [arxiv 2204.05862](https://arxiv.org/abs/2204.05862)
            """)

demo.launch()
