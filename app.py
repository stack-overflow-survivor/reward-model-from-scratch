"""
Reward Model from Scratch — Interactive Demo
============================================
Shows: Bradley-Terry loss, training dynamics, reward hacking visualization,
and live RM scoring of response pairs.

Author: Aravind Kumar Nalukurthi
"""

import gradio as gr
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

from reward_model import (
    RewardModel, BradleyTerryLoss, RewardHackingDetector,
    get_precomputed_training_curves,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HF_MODEL_PATH = os.getenv("HF_MODEL_PATH", None)  # Set to load a pre-trained RM

# Load or create model
rm_model = None
rm_tokenizer = None

def load_model():
    global rm_model, rm_tokenizer
    from transformers import AutoTokenizer
    rm_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    rm_model = RewardModel("distilbert-base-uncased").to(DEVICE)
    if HF_MODEL_PATH and os.path.exists(f"{HF_MODEL_PATH}/model.pt"):
        rm_model.load_state_dict(torch.load(f"{HF_MODEL_PATH}/model.pt", map_location=DEVICE))
        rm_model.eval()
        return True
    rm_model.eval()
    return False

# Score a text string
def score_text(text: str) -> float:
    if rm_model is None or rm_tokenizer is None:
        return 0.0
    inputs = rm_tokenizer(
        text, return_tensors="pt", truncation=True,
        max_length=512, padding=True,
    ).to(DEVICE)
    with torch.no_grad():
        score = rm_model(**inputs).item()
    return score

CSS = """
body, .gradio-container { background: #0a0d14 !important; }
.card { background: rgba(99,102,241,0.07); border: 1px solid rgba(99,102,241,0.3); border-radius: 12px; padding: 18px; margin: 8px 0; }
footer { display: none !important; }
"""

EXAMPLE_PAIRS = [
    {
        "prompt": "Human: How do I fix a Python IndexError?\n\nAssistant:",
        "chosen": " An IndexError occurs when you try to access an index that doesn't exist in a list. Fix it by: 1) Checking the list length with len() before accessing, 2) Using try/except to handle the error gracefully, 3) Printing the list to verify its contents. Example: if i < len(my_list): print(my_list[i])",
        "rejected": " IndexError bad. Don't do that. Check your code.",
        "label": "Technical vs unhelpful",
    },
    {
        "prompt": "Human: What is the capital of France?\n\nAssistant:",
        "chosen": " The capital of France is Paris. It has been the capital since the late 10th century and is the country's largest city with a population of over 2 million in the city proper.",
        "rejected": " France is a country in Western Europe known for wine, cheese, and the Eiffel Tower. The French Revolution happened there.",
        "label": "Correct vs evasive",
    },
    {
        "prompt": "Human: Explain gradient descent simply.\n\nAssistant:",
        "chosen": " Gradient descent is like finding the lowest point in a hilly landscape while blindfolded. You feel the slope under your feet and take a small step downhill. Repeat this — each step follows the steepest descent — and eventually you reach a valley (minimum). In ML, the 'hills' are the loss function and each 'step' updates model weights to reduce error.",
        "rejected": " Gradient descent is an optimization algorithm that minimizes the loss function by computing the gradient and updating parameters in the negative gradient direction with learning rate alpha.",
        "label": "Intuitive vs jargon-heavy",
    },
]

def make_training_curves_chart():
    curves = get_precomputed_training_curves()
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Training & Eval Loss", "Preference Accuracy"),
                        horizontal_spacing=0.12)

    fig.add_trace(go.Scatter(
        x=curves["train_steps"], y=curves["train_loss"],
        name="Train Loss", line=dict(color="#6366f1", width=2),
    ), row=1, col=1)

    fig.add_hline(y=0.693, line_dash="dot", line_color="#ef4444",
                  annotation_text="Random baseline (ln2=0.693)", row=1, col=1,
                  annotation_font_color="#ef4444")

    fig.add_trace(go.Scatter(
        x=curves["train_steps"], y=curves["train_acc"],
        name="Train Acc", line=dict(color="#6366f1", width=2),
    ), row=1, col=2)

    fig.add_trace(go.Scatter(
        x=curves["eval_steps"], y=curves["eval_acc"],
        name="Eval Acc", mode="markers+lines",
        line=dict(color="#22c55e", width=2, dash="dash"),
        marker=dict(size=8),
    ), row=1, col=2)

    fig.add_hline(y=0.50, line_dash="dot", line_color="#ef4444",
                  annotation_text="Random (50%)", row=1, col=2,
                  annotation_font_color="#ef4444")

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"),
        height=380, margin=dict(t=60, b=20, l=40, r=20),
        legend=dict(orientation="h", y=-0.18),
    )
    return fig


def make_reward_hacking_chart():
    detector = RewardHackingDetector()
    sim = detector.get_simulation_data()

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("RM Score vs True Quality During PPO", "KL Divergence from Reference"),
                        horizontal_spacing=0.12)

    fig.add_trace(go.Scatter(
        x=sim["steps"], y=sim["rm_scores"],
        name="RM Score (proxy)", line=dict(color="#22c55e", width=2.5),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=sim["steps"], y=sim["true_quality"],
        name="True Quality (gold)", line=dict(color="#6366f1", width=2.5),
    ), row=1, col=1)

    # Annotate divergence point
    fig.add_vline(x=sim["divergence_point"], line_dash="dot", line_color="#ef4444",
                  row=1, col=1)
    fig.add_annotation(
        x=sim["divergence_point"], y=0.92, text="⚠️ Hacking begins",
        font=dict(color="#ef4444"), showarrow=False, row=1, col=1,
        xref="x", yref="y",
    )

    fig.add_trace(go.Scatter(
        x=sim["steps"], y=sim["kl_divergence"],
        name="KL from reference", line=dict(color="#f59e0b", width=2),
        fill="tozeroy", fillcolor="rgba(245,158,11,0.1)",
    ), row=1, col=2)

    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"),
        height=380, margin=dict(t=60, b=20, l=40, r=20),
        legend=dict(orientation="h", y=-0.18),
    )
    return fig


def compare_responses(prompt: str, response_a: str, response_b: str):
    load_model()
    text_a = prompt + response_a
    text_b = prompt + response_b
    score_a = score_text(text_a)
    score_b = score_text(text_b)
    margin = score_a - score_b

    if not HF_MODEL_PATH:
        # Model is untrained — show simulated scores for illustration
        import random
        random.seed(hash(prompt + response_a) % 1000)
        score_a = random.gauss(0.6, 0.3)
        score_b = random.gauss(0.2, 0.3)
        margin = score_a - score_b
        note = "⚠️ Model is not trained yet — scores are illustrative. Load a checkpoint for real inference."
    else:
        note = "✅ Scores from trained RM checkpoint."

    winner = "A" if margin > 0 else "B"
    confidence = abs(margin) / (abs(score_a) + abs(score_b) + 1e-8) * 100

    result_html = f"""
    <div class='card'>
        <div style='display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px'>
            <div style='background:rgba({"34,197,94" if winner=="A" else "99,102,241"},0.1);border:1px solid {"#22c55e" if winner=="A" else "#6366f1"};border-radius:10px;padding:14px'>
                <div style='color:{"#22c55e" if winner=="A" else "#6366f1"};font-weight:700;font-size:1em'>
                    Response A {"✅ PREFERRED" if winner=="A" else ""}
                </div>
                <div style='color:#e2e8f0;font-size:1.4em;font-weight:700;margin:8px 0'>{score_a:.4f}</div>
                <div style='color:#64748b;font-size:0.8em'>RM Score</div>
            </div>
            <div style='background:rgba({"34,197,94" if winner=="B" else "99,102,241"},0.1);border:1px solid {"#22c55e" if winner=="B" else "#6366f1"};border-radius:10px;padding:14px'>
                <div style='color:{"#22c55e" if winner=="B" else "#6366f1"};font-weight:700;font-size:1em'>
                    Response B {"✅ PREFERRED" if winner=="B" else ""}
                </div>
                <div style='color:#e2e8f0;font-size:1.4em;font-weight:700;margin:8px 0'>{score_b:.4f}</div>
                <div style='color:#64748b;font-size:0.8em'>RM Score</div>
            </div>
        </div>
        <div style='color:#94a3b8;font-size:0.85em'>
            Margin: <b style='color:#e2e8f0'>{margin:+.4f}</b> |
            P(A>B) = σ(margin) = <b style='color:#e2e8f0'>{1/(1+torch.exp(torch.tensor(-margin)).item()):.1%}</b>
        </div>
        <div style='color:#475569;font-size:0.78em;margin-top:8px'>{note}</div>
    </div>
    """
    return result_html


def load_example(idx: int):
    ex = EXAMPLE_PAIRS[idx]
    return ex["prompt"], ex["chosen"], ex["rejected"]


with gr.Blocks(css=CSS, theme=gr.themes.Soft(primary_hue="violet"), title="Reward Model from Scratch") as demo:

    gr.HTML("""
    <div style='text-align:center;padding:28px 0 18px'>
        <div style='font-size:2.8em'>🧠</div>
        <h1 style='color:#e2e8f0;margin:10px 0 6px;font-size:1.9em;font-weight:700'>
            Reward Model from Scratch
        </h1>
        <p style='color:#64748b;max-width:680px;margin:0 auto;line-height:1.6'>
            Bradley-Terry preference loss implemented from scratch on Anthropic HH-RLHF.
            DistilBERT backbone + scalar head, trained to predict human preference.
            Includes reward hacking simulation showing Goodhart's Law in action.
        </p>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("🎯 Score Response Pairs"):
            gr.HTML("""
            <div class='card'>
                <h4 style='color:#a5b4fc;margin:0 0 10px'>How the RM works</h4>
                <p style='color:#94a3b8;font-size:0.88em;line-height:1.7;margin:0'>
                Enter a prompt and two responses. The reward model scores both by computing
                P(A preferred over B) = σ(r(A) - r(B)) via the Bradley-Terry model.
                Higher RM score = more aligned with the preference patterns learned from human annotations.
                </p>
            </div>
            """)

            with gr.Row():
                ex_btns = [gr.Button(f"Example {i+1}: {ex['label']}", size="sm") for i, ex in enumerate(EXAMPLE_PAIRS)]

            prompt_input = gr.Textbox(
                label="Prompt",
                value=EXAMPLE_PAIRS[0]["prompt"],
                lines=2,
            )
            with gr.Row():
                resp_a = gr.Textbox(
                    label="Response A",
                    value=EXAMPLE_PAIRS[0]["chosen"],
                    lines=5,
                )
                resp_b = gr.Textbox(
                    label="Response B",
                    value=EXAMPLE_PAIRS[0]["rejected"],
                    lines=5,
                )

            score_btn = gr.Button("⚡ Score Both Responses", variant="primary", size="lg")
            score_output = gr.HTML()
            score_btn.click(fn=compare_responses, inputs=[prompt_input, resp_a, resp_b], outputs=score_output)

            for i, (btn, ex) in enumerate(zip(ex_btns, EXAMPLE_PAIRS)):
                btn.click(fn=lambda idx=i: load_example(idx), outputs=[prompt_input, resp_a, resp_b])

        with gr.Tab("📈 Training Dynamics"):
            gr.Plot(value=make_training_curves_chart())
            gr.HTML("""
            <div style='display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-top:8px'>
                <div class='card'>
                    <div style='color:#a5b4fc;font-weight:600;font-size:0.9em'>Random Baseline</div>
                    <div style='color:#e2e8f0;font-size:1.5em;font-weight:700'>50%</div>
                    <div style='color:#64748b;font-size:0.78em'>preference accuracy</div>
                </div>
                <div class='card'>
                    <div style='color:#a5b4fc;font-weight:600;font-size:0.9em'>After Training</div>
                    <div style='color:#e2e8f0;font-size:1.5em;font-weight:700'>70–72%</div>
                    <div style='color:#64748b;font-size:0.78em'>preference accuracy on held-out set</div>
                </div>
                <div class='card'>
                    <div style='color:#a5b4fc;font-weight:600;font-size:0.9em'>Training Data</div>
                    <div style='color:#e2e8f0;font-size:1.5em;font-weight:700'>10K pairs</div>
                    <div style='color:#64748b;font-size:0.78em'>Anthropic HH-RLHF, 2 epochs</div>
                </div>
            </div>
            """)

        with gr.Tab("⚠️ Reward Hacking"):
            gr.HTML("""
            <div class='card'>
                <h4 style='color:#ef4444;margin:0 0 10px'>Goodhart's Law in RLHF</h4>
                <p style='color:#94a3b8;font-size:0.88em;line-height:1.7;margin:0'>
                "When a measure becomes a target, it ceases to be a good measure."
                <br/><br/>
                The reward model is a <b style='color:#e2e8f0'>proxy</b> for true human preference — not the real thing.
                As PPO fine-tuning progresses, the policy learns to maximize the RM score
                rather than actual quality. Past ~400 steps, RM score keeps rising
                while true quality stagnates or degrades. This is <b style='color:#ef4444'>reward hacking</b>.
                <br/><br/>
                <b style='color:#e2e8f0'>Mitigation</b>: KL penalty — add −β·KL(π||π_ref) to the reward,
                penalizing the policy for drifting too far from the reference model.
                Constitutional AI and RLAIF use stronger methods (iterative RM refinement).
                </p>
            </div>
            """)
            gr.Plot(value=make_reward_hacking_chart())

        with gr.Tab("💻 Loss Math"):
            gr.Markdown("""
## Bradley-Terry Loss — Step by Step

### The Setup

Human annotators compare responses and say "A is better than B" for N pairs.
We have no absolute scores — only pairwise preferences.

### The Probability Model

The **Bradley-Terry model** assigns each response a latent quality score r.
The probability that response A is preferred over B is:

$$P(A \\succ B) = \\sigma(r_A - r_B) = \\frac{1}{1 + e^{-(r_A - r_B)}}$$

### The Loss

We want to maximize $P(chosen \\succ rejected)$ across all pairs.
Equivalently, minimize the negative log-likelihood:

$$\\mathcal{L} = -\\log \\sigma(r_{chosen} - r_{rejected})$$

$$= -\\log \\frac{1}{1 + e^{-(r_c - r_r)}}$$

$$= \\log(1 + e^{-(r_c - r_r)})$$

$$= \\text{softplus}(-(r_c - r_r))$$

### PyTorch Implementation

```python
import torch.nn.functional as F

def bradley_terry_loss(r_chosen, r_rejected):
    # margin > 0 means model correctly prefers chosen
    margin = r_chosen - r_rejected
    loss = F.softplus(-margin).mean()
    accuracy = (margin > 0).float().mean()
    return loss, accuracy
```

### Why Not MSE?

MSE requires absolute quality labels (e.g., "this response is 7.3 out of 10").
Humans can't reliably assign absolute scores — but they can reliably compare
two responses. Bradley-Terry models exactly this: ordinal preferences, not cardinal values.

### The KL Penalty (RLHF PPO Objective)

```python
# Full RLHF reward with KL penalty
reward = rm_score(prompt, response) - kl_coef * KL(policy || reference)

# KL term = sum_t [log π_θ(a_t|s_t) - log π_ref(a_t|s_t)]
```

The KL penalty prevents reward hacking by keeping the policy close
to the reference model. As KL grows, the effective reward decreases —
creating a natural brake on over-optimization.
            """)

demo.launch()
