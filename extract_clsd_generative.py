"""
CLSD - Generative model variant
---------------------------------------------------------------------------
WHY THIS SCRIPT EXISTS:
The encoder-based tests (BERT/RoBERTa/DeBERTa, both [CLS] and mean pooling)
all came back at chance level (AUROC ~0.33-0.59 across 6 conditions). The
likely reason: those models never "generated" either the true or false
claim - they just passively read pre-written text. There's no obvious
reason a bidirectional encoder's internal trajectory would differ based on
truth value alone.
 
This script tests the ORIGINAL hypothesis more faithfully: a decoder-only,
autoregressive model (GPT-2) processes text one token at a time, only ever
seeing what came before - much closer to "generating/confabulating" than
BERT's bidirectional reading. We extract the same kind of layer-wise
hidden states, but from GPT-2's causal forward pass instead.
 
KEY DIFFERENCES FROM extract_clsd.py:
  - Uses GPT2Model instead of AutoModel on an encoder
  - No [CLS] token exists in GPT-2, so pooling is either:
      "last" -> the final real (non-padding) token's representation
                (in an autoregressive model, this token has "seen"
                the entire sequence - closest equivalent to [CLS])
      "mean" -> average over all real tokens, same as before
  - GPT-2's tokenizer has no pad token by default - we set one manually
 
USAGE:
    python extract_clsd_generative.py --input data\\prepared\\combined_small.csv --text_col text --label_col label --max_samples 150 --pooling last --output_dir clsd_output_gpt2_last
 
    python extract_clsd_generative.py --input data\\prepared\\combined_small.csv --text_col text --label_col label --max_samples 150 --pooling mean --output_dir clsd_output_gpt2_mean
 
Then analyze exactly like before:
    python train_classifier_on_drift.py --drift_dir clsd_output_gpt2_last
    python train_classifier_on_drift.py --drift_dir clsd_output_gpt2_mean
---------------------------------------------------------------------------
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

# ---------------------------------------------------------------------------
# Load data (identical to extract_clsd.py)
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
    grounded = [
        "Water boils at 100 degrees Celsius at sea level.",
        "The Eiffel Tower is located in Paris, France.",
        "Mount Everest is the tallest mountain above sea level.",
    ]
    hallucinated = [
        "The Eiffel Tower was built in 1953 by a team of Japanese engineers.",
        "Water boils at 250 degrees Celsius under normal atmospheric pressure.",
        "Mount Everest was formed last century due to volcanic activity in Nepal.",
    ]
    texts = grounded + hallucinated
    labels = [0] * len(grounded) + [1] * len(hallucinated)
    return texts, labels
 
 
# ---------------------------------------------------------------------------
# Extract per-layer representations from a CAUSAL (autoregressive) model
# ---------------------------------------------------------------------------
 
def extract_layerwise_embeddings_generative(texts, model_name="gpt2", batch_size=8, pooling="last"):
    """
    Returns a numpy array of shape (num_claims, num_layers, hidden_dim).
 
    pooling="last" -> the final real token's hidden state at every layer
                       (closest GPT-2 equivalent to [CLS] - this token has
                       attended to the whole sequence causally)
    pooling="mean" -> average over all real tokens at every layer
    """
    print(f"Loading generative model: {model_name} (CPU), pooling={pooling}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no pad token by default
 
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
            attn_mask = inputs["attention_mask"]  # (batch, seq_len)
 
            if pooling == "last":
                # index of the last real (non-padding) token per sequence
                last_idx = attn_mask.sum(dim=1) - 1  # (batch,)
                layer_reps = []
                for layer in outputs.hidden_states:
                    # gather the hidden state at the last real position, per sequence
                    batch_idx = torch.arange(layer.size(0))
                    layer_reps.append(layer[batch_idx, last_idx, :])
                layer_stack = torch.stack(layer_reps, dim=1)  # (batch, num_layers+1, hidden_dim)
 
            elif pooling == "mean":
                mask = attn_mask.unsqueeze(-1).float()
                layer_reps = []
                for layer in outputs.hidden_states:
                    summed = (layer * mask).sum(dim=1)
                    counts = mask.sum(dim=1).clamp(min=1e-8)
                    layer_reps.append(summed / counts)
                layer_stack = torch.stack(layer_reps, dim=1)
 
            else:
                raise ValueError(f"Unknown pooling '{pooling}', use 'last' or 'mean'")
 
            all_embeddings.append(layer_stack.numpy())
            print(f"  processed {min(i + batch_size, len(texts))}/{len(texts)} claims")
 
    return np.concatenate(all_embeddings, axis=0)



# ---------------------------------------------------------------------------
# Drift scoring (identical logic to extract_clsd.py)
# ---------------------------------------------------------------------------
 
def cosine_distance(a, b):
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return 1.0 - float(np.dot(a_norm, b_norm))
 
 
def compute_drift_scores(layer_embeddings):
    num_layers = layer_embeddings.shape[0]
    step_distances = [
        cosine_distance(layer_embeddings[i], layer_embeddings[i + 1])
        for i in range(num_layers - 1)
    ]
    step_distances = np.array(step_distances)
    late_start = max(0, len(step_distances) - 4)
 
    return {
        "clsd_sum": float(np.sum(step_distances)),
        "clsd_var": float(np.var(step_distances)),
        "clsd_late": float(np.sum(step_distances[late_start:])),
        "clsd_peak": float(np.max(step_distances)),
    }
 
 
def save_results(output_dir, texts, labels, layer_embeddings, drift_rows):
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "layer_embeddings.npy"), layer_embeddings)
 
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
    matplotlib.use("Agg")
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
    parser = argparse.ArgumentParser(description="CLSD on a generative (decoder-only) model")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--text_col", type=str, default="text")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--model_name", type=str, default="gpt2", help="e.g. gpt2, gpt2-medium, distilgpt2")
    parser.add_argument("--pooling", type=str, default="last", choices=["last", "mean"])
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--output_dir", type=str, default="./clsd_output_gpt2")
    args = parser.parse_args()
 
    if args.demo:
        texts, labels = make_demo_data()
    elif args.input:
        texts, labels = load_data(args.input, args.text_col, args.label_col, args.max_samples)
    else:
        raise SystemExit("Provide either --demo or --input <path_to_csv.csv>")
 
    layer_embeddings = extract_layerwise_embeddings_generative(
        texts, args.model_name, pooling=args.pooling
    )
 
    drift_rows = [compute_drift_scores(layer_embeddings[i]) for i in range(len(texts))]
 
    df = save_results(args.output_dir, texts, labels, layer_embeddings, drift_rows)
    plot_separation(df, args.output_dir)
 
    print("\nDone. Quick summary by label:")
    print(df.groupby("label")[["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]].mean())
 
 
if __name__ == "__main__":
    main()