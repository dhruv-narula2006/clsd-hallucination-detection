"""
CLSD - Week 1: Layer-wise embedding extraction + first-pass drift scoring
---------------------------------------------------------------------------
What this script does:
  1. Loads a set of claims with hallucination labels (0 = grounded, 1 = hallucinated)
  2. Runs each claim through a frozen encoder (BERT/RoBERTa/DeBERTa) and pulls the
     [CLS] token embedding from EVERY layer, not just the final one
  3. Computes four candidate "drift" scores per claim from that layer sequence
  4. Saves everything to disk (embeddings + scores) and plots histograms so you
     can see by eye whether hallucinated vs. grounded claims separate

CPU-only. No GPU required. Designed to run on a SMALL SUBSET first (a few
hundred claims) so you get fast feedback before scaling up.

--------------------------------------------------------------------------
SETUP (run once in your terminal):

    python -m venv venv
    venv\\Scripts\\activate        (Windows)   OR   source venv/bin/activate   (Mac/Linux)

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers pandas numpy matplotlib scikit-learn

--------------------------------------------------------------------------
USAGE:

    Demo mode (no data needed, just checks your setup works):
        python extract_clsd.py --demo

    Real data mode (expects a CSV with a text column and a label column):
        python extract_clsd.py --input claims.csv --text_col claim --label_col label

    Options:
        --model_name   HuggingFace model id (default: bert-base-uncased)
        --max_samples  cap how many rows to process (default: 300, keep small for Week 1)
        --output_dir   where to save results (default: ./clsd_output)

--------------------------------------------------------------------------
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------

def load_data(input_path, text_col, label_col, max_samples):
    df = pd.read_csv(input_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Expected columns '{text_col}' and '{label_col}' in {input_path}. "
            f"Found columns: {list(df.columns)}"
        )
    df = df[[text_col, label_col]].dropna()
    if max_samples is not None:
        df = df.head(max_samples)
    print(f"Loaded {len(df)} rows from {input_path}")
    return df[text_col].tolist(), df[label_col].astype(int).tolist()


def make_demo_data():
    """Small synthetic set so you can test the pipeline without any dataset file."""
    grounded = [
        "Water boils at 100 degrees Celsius at sea level.",
        "The Eiffel Tower is located in Paris, France.",
        "Mount Everest is the tallest mountain above sea level.",
        "The human heart has four chambers.",
        "Photosynthesis converts sunlight into chemical energy in plants.",
    ]
    hallucinated = [
        "The Eiffel Tower was built in 1953 by a team of Japanese engineers.",
        "Water boils at 250 degrees Celsius under normal atmospheric pressure.",
        "The human heart has eleven chambers connected by copper wiring.",
        "Mount Everest was formed last century due to volcanic activity in Nepal.",
        "Photosynthesis was invented by Isaac Newton in 1687.",
    ]
    texts = grounded + hallucinated
    labels = [0] * len(grounded) + [1] * len(hallucinated)
    return texts, labels


# ---------------------------------------------------------------------------
# Step 2: Extract per-layer [CLS] embeddings
# ---------------------------------------------------------------------------

def extract_layerwise_embeddings(texts, model_name, batch_size=8, pooling="cls"):
    """
    Returns a numpy array of shape (num_claims, num_layers, hidden_dim).

    pooling="cls"  -> the [CLS] token at every layer (original approach)
    pooling="mean" -> the average of all real (non-padding) token embeddings
                       at every layer, using the attention mask so padding
                       tokens don't get averaged in
    """
    print(f"Loading model: {model_name} (CPU), pooling={pooling}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True, use_safetensors=True)
    model.eval()

    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            outputs = model(**inputs)

            if pooling == "cls":
                # [CLS] token (position 0) at every layer
                layer_stack = torch.stack(
                    [layer[:, 0, :] for layer in outputs.hidden_states], dim=1
                )  # (batch_size, num_layers+1, hidden_dim)

            elif pooling == "mean":
                # mean over real tokens only (mask out padding) at every layer
                attn_mask = inputs["attention_mask"].unsqueeze(-1).float()  # (batch, seq_len, 1)
                layer_reps = []
                for layer in outputs.hidden_states:
                    summed = (layer * attn_mask).sum(dim=1)
                    counts = attn_mask.sum(dim=1).clamp(min=1e-8)
                    layer_reps.append(summed / counts)
                layer_stack = torch.stack(layer_reps, dim=1)  # (batch_size, num_layers+1, hidden_dim)

            else:
                raise ValueError(f"Unknown pooling '{pooling}', use 'cls' or 'mean'")

            all_embeddings.append(layer_stack.numpy())
            print(f"  processed {min(i + batch_size, len(texts))}/{len(texts)} claims")

    return np.concatenate(all_embeddings, axis=0)  # (num_claims, num_layers, hidden_dim)


# ---------------------------------------------------------------------------
# Step 3: Compute drift scores from the layer sequence
# ---------------------------------------------------------------------------

def cosine_distance(a, b):
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return 1.0 - float(np.dot(a_norm, b_norm))


def compute_drift_scores(layer_embeddings):
    """
    layer_embeddings: shape (num_layers, hidden_dim) for ONE claim
    Returns a dict of four candidate drift scores.
    """
    num_layers = layer_embeddings.shape[0]
    step_distances = [
        cosine_distance(layer_embeddings[i], layer_embeddings[i + 1])
        for i in range(num_layers - 1)
    ]
    step_distances = np.array(step_distances)

    late_start = max(0, len(step_distances) - 4)  # last ~4 transitions

    return {
        "clsd_sum": float(np.sum(step_distances)),
        "clsd_var": float(np.var(step_distances)),
        "clsd_late": float(np.sum(step_distances[late_start:])),
        "clsd_peak": float(np.max(step_distances)),
    }


# ---------------------------------------------------------------------------
# Step 4: Save + visualize
# ---------------------------------------------------------------------------

def save_results(output_dir, texts, labels, layer_embeddings, drift_rows):
    os.makedirs(output_dir, exist_ok=True)

    # Full layer-wise embeddings (heavier file, kept for later analysis)
    np.save(os.path.join(output_dir, "layer_embeddings.npy"), layer_embeddings)

    # Lightweight table: text, label, and all drift scores
    df = pd.DataFrame(drift_rows)
    df.insert(0, "label", labels)
    df.insert(0, "text", texts)
    df.to_csv(os.path.join(output_dir, "drift_scores.csv"), index=False)

    print(f"\nSaved:")
    print(f"  {output_dir}/layer_embeddings.npy  (shape {layer_embeddings.shape})")
    print(f"  {output_dir}/drift_scores.csv")
    return df


def plot_separation(df, output_dir):
    import matplotlib
    matplotlib.use("Agg")  # no display needed, just save to file
    import matplotlib.pyplot as plt

    metrics = ["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    for ax, metric in zip(axes.flatten(), metrics):
        grounded_vals = df[df["label"] == 0][metric]
        halluc_vals = df[df["label"] == 1][metric]
        ax.hist(grounded_vals, bins=15, alpha=0.6, label="grounded (0)", color="tab:blue")
        ax.hist(halluc_vals, bins=15, alpha=0.6, label="hallucinated (1)", color="tab:red")
        ax.set_title(metric)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "drift_separation.png")
    plt.savefig(out_path, dpi=150)
    print(f"  {out_path}  <-- open this to eyeball separation")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CLSD Week 1: layer-wise extraction + drift scoring")
    parser.add_argument("--demo", action="store_true", help="Run on small synthetic data to test setup")
    parser.add_argument("--input", type=str, default=None, help="Path to CSV with claims + labels")
    parser.add_argument("--text_col", type=str, default="text", help="Column name for claim text")
    parser.add_argument("--label_col", type=str, default="label", help="Column name for label (0/1)")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", help="HuggingFace model id")
    parser.add_argument("--pooling", type=str, default="cls", choices=["cls", "mean"],
                         help="How to represent each layer: 'cls' token or 'mean' of all tokens")
    parser.add_argument("--max_samples", type=int, default=300, help="Cap number of claims processed")
    parser.add_argument("--output_dir", type=str, default="./clsd_output", help="Where to save results")
    args = parser.parse_args()

    if args.demo:
        texts, labels = make_demo_data()
    elif args.input:
        texts, labels = load_data(args.input, args.text_col, args.label_col, args.max_samples)
    else:
        raise SystemExit("Provide either --demo or --input <path_to_csv.csv>")

    layer_embeddings = extract_layerwise_embeddings(texts, args.model_name, pooling=args.pooling)

    drift_rows = [compute_drift_scores(layer_embeddings[i]) for i in range(len(texts))]

    df = save_results(args.output_dir, texts, labels, layer_embeddings, drift_rows)
    plot_separation(df, args.output_dir)

    print("\nDone. Quick summary by label:")
    print(df.groupby("label")[["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]].mean())


if __name__ == "__main__":
    main()