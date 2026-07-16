"""
CLSD - Encoder-decoder model variant (Flan-T5)
---------------------------------------------------------------------------
WHY THIS SCRIPT EXISTS:
Encoders (BERT/RoBERTa/DeBERTa): no signal at all - passive bidirectional
reading, no generation-like mechanism.
GPT-2 (decoder-only, causal): a real signal, but concentrated almost
entirely in one dataset's length artifact (confirmed down to raw layer-0
embeddings in the layer ablation).

Flan-T5 is architecturally different from both: it has a BIDIRECTIONAL
ENCODER (like BERT) that builds a full-context representation of the
claim, AND an AUTOREGRESSIVE DECODER (like GPT-2) that processes text
token-by-token, but conditioned on the encoder's full representation via
cross-attention at every layer. This tests whether "generation grounded in
full context" behaves differently from "generation with only causal
context" (GPT-2) or "reading with no generation at all" (BERT etc).

SETUP USED HERE:
The claim text is used as BOTH the encoder input and the decoder input
(teacher-forced reconstruction) - the decoder is effectively re-processing
the same claim it just encoded, autoregressively, layer by layer, letting
us extract the same kind of layer-wise drift signal as before, but from
the decoder side this time.

USAGE:
    python extract_clsd_t5.py --input data\\prepared_600\\combined_small.csv --text_col text --label_col label --max_samples 600 --pooling last --output_dir clsd_output_t5_last

    python extract_clsd_t5.py --input data\\prepared_600\\combined_small.csv --text_col text --label_col label --max_samples 600 --pooling mean --output_dir clsd_output_t5_mean

Then analyze exactly like before:
    python cross_validate_drift.py --drift_dir clsd_output_t5_last
---------------------------------------------------------------------------
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


def load_data(input_path, text_col, label_col, max_samples):
    df = pd.read_csv(input_path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Expected columns '{text_col}' and '{label_col}'. Found: {list(df.columns)}")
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


def extract_layerwise_embeddings_t5(texts, model_name="google/flan-t5-small", batch_size=8, pooling="last"):
    """
    Returns a numpy array of shape (num_claims, num_decoder_layers+1, hidden_dim),
    extracted from the DECODER's hidden states (cross-attention conditioned on
    the encoder), using the claim text as both encoder input and decoder
    (teacher-forced) input.
    """
    print(f"Loading encoder-decoder model: {model_name} (CPU), pooling={pooling}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True, use_safetensors=True)
    model.eval()

    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc_inputs = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=128
            )
            # Teacher-force the decoder with the SAME claim text (reconstruction-style),
            # correctly shifted right with the T5 decoder start token.
            decoder_input_ids = model._shift_right(enc_inputs["input_ids"])

            outputs = model(
                input_ids=enc_inputs["input_ids"],
                attention_mask=enc_inputs["attention_mask"],
                decoder_input_ids=decoder_input_ids,
                output_hidden_states=True,
            )

            # outputs.decoder_hidden_states: tuple of (num_decoder_layers+1) tensors,
            # each (batch, seq_len, hidden_dim)
            decoder_hidden_states = outputs.decoder_hidden_states
            attn_mask = enc_inputs["attention_mask"]  # decoder_input_ids has same length/mask as input here

            if pooling == "last":
                last_idx = attn_mask.sum(dim=1) - 1
                layer_reps = []
                for layer in decoder_hidden_states:
                    batch_idx = torch.arange(layer.size(0))
                    layer_reps.append(layer[batch_idx, last_idx, :])
                layer_stack = torch.stack(layer_reps, dim=1)

            elif pooling == "mean":
                mask = attn_mask.unsqueeze(-1).float()
                layer_reps = []
                for layer in decoder_hidden_states:
                    summed = (layer * mask).sum(dim=1)
                    counts = mask.sum(dim=1).clamp(min=1e-8)
                    layer_reps.append(summed / counts)
                layer_stack = torch.stack(layer_reps, dim=1)

            else:
                raise ValueError(f"Unknown pooling '{pooling}', use 'last' or 'mean'")

            all_embeddings.append(layer_stack.numpy())
            print(f"  processed {min(i + batch_size, len(texts))}/{len(texts)} claims")

    return np.concatenate(all_embeddings, axis=0)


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


def main():
    parser = argparse.ArgumentParser(description="CLSD on an encoder-decoder model's decoder (Flan-T5)")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--text_col", type=str, default="text")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--model_name", type=str, default="google/flan-t5-small")
    parser.add_argument("--pooling", type=str, default="last", choices=["last", "mean"])
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--output_dir", type=str, default="./clsd_output_t5")
    args = parser.parse_args()

    if args.demo:
        texts, labels = make_demo_data()
    elif args.input:
        texts, labels = load_data(args.input, args.text_col, args.label_col, args.max_samples)
    else:
        raise SystemExit("Provide either --demo or --input <path_to_csv.csv>")

    layer_embeddings = extract_layerwise_embeddings_t5(texts, args.model_name, pooling=args.pooling)

    drift_rows = [compute_drift_scores(layer_embeddings[i]) for i in range(len(texts))]

    df = save_results(args.output_dir, texts, labels, layer_embeddings, drift_rows)
    plot_separation(df, args.output_dir)

    print("\nDone. Quick summary by label:")
    print(df.groupby("label")[["clsd_sum", "clsd_var", "clsd_late", "clsd_peak"]].mean())


if __name__ == "__main__":
    main()