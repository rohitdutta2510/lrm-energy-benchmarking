"""
BERT Token Predictor — Batch inference on test split
======================================================
Loads the best checkpoint produced by bert_token_predictor.py,
runs predictions on data/test.csv, assigns predicted token classes,
sorts the dataset by predicted class, and writes the result back.
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, BertConfig
import torch.nn as nn

# ── paths (must match bert_token_predictor.py) ────────────────────────────────
MODEL_DIR  = "./models/bert_token_model"
DATA_PATH  = "../../datasets/std_infer/math500-budget3k.csv"
OUT_PATH   = "./math500-budget3ksorted.csv"
BERT_NAME  = "bert-base-uncased"
MAX_LEN    = 512
BATCH_SIZE = 16

# token-count → class mapping (derived from training data quantiles)
CLASS_BINS = [0, 324, 1558, 2346, 3804, 7518, float("inf")]
CLASS_IDS  = [0,   1,    2,    3,    4,    5]   # bin i → class CLASS_IDS[i]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ── model (must mirror bert_token_predictor.py) ───────────────────────────────
def _load_bert(name: str) -> BertModel:
    try:
        return BertModel.from_pretrained(name)
    except Exception:
        print("WARNING: HuggingFace unreachable — using random BERT weights.")
        return BertModel(BertConfig())


def _load_tokenizer(name: str) -> BertTokenizer:
    try:
        return BertTokenizer.from_pretrained(name)
    except Exception:
        import tempfile
        specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        words    = [f"word{i}" for i in range(29995)]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            for tok in specials + words:
                f.write(tok + "\n")
            vocab_path = f.name
        return BertTokenizer(vocab_file=vocab_path)


class BertTokenPredictor(nn.Module):
    def __init__(self, n_subjects, n_levels=5,
                 subject_emb_dim=16, level_emb_dim=8,
                 dropout=0.1, bert_name=BERT_NAME):
        super().__init__()
        self.bert        = _load_bert(bert_name)
        hidden           = self.bert.config.hidden_size
        self.subject_emb = nn.Embedding(n_subjects, subject_emb_dim)
        self.level_emb   = nn.Embedding(n_levels,   level_emb_dim)
        head_in = hidden + subject_emb_dim + level_emb_dim
        self.regressor = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, input_ids, attention_mask, token_type_ids, subject, level):
        out  = self.bert(input_ids=input_ids,
                         attention_mask=attention_mask,
                         token_type_ids=token_type_ids)
        cls  = out.last_hidden_state[:, 0, :]
        feat = torch.cat([cls,
                          self.subject_emb(subject),
                          self.level_emb(level)], dim=-1)
        return self.regressor(feat).squeeze(-1)


# ── dataset ───────────────────────────────────────────────────────────────────
class InferenceDataset(Dataset):
    def __init__(self, problems, subjects, levels, tokenizer, subject_enc):
        self.problems   = problems.tolist()
        self.subjects   = subject_enc.transform(subjects.tolist())
        self.levels     = levels.tolist()
        self.tokenizer  = tokenizer

    def __len__(self):
        return len(self.problems)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.problems[idx],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "subject": torch.tensor(self.subjects[idx], dtype=torch.long),
            "level":   torch.tensor(self.levels[idx] - 1, dtype=torch.long),
        }


# ── helpers ───────────────────────────────────────────────────────────────────
def tokens_to_class(token_counts: np.ndarray) -> np.ndarray:
    """Map raw token counts to class IDs using the training-time bins."""
    return np.digitize(token_counts, CLASS_BINS[1:-1], right=True)  # 0-indexed within [1,5]


def tokens_to_class_label(token_counts: np.ndarray) -> list[str]:
    """Return human-readable interval label for each predicted token count."""
    labels = []
    edges  = CLASS_BINS[1:]   # [324, 1558, 2346, 3804, 7518, inf]
    for tc in token_counts:
        for i, edge in enumerate(edges[:-1]):
            if tc <= edge:
                lo = CLASS_BINS[i]
                hi = CLASS_BINS[i + 1]
                labels.append(f"({lo}, {hi}]")
                break
        else:
            lo = CLASS_BINS[-2]
            labels.append(f"({lo}, 40000.0]")
    return labels


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ckpt_path = os.path.join(MODEL_DIR, "best_model.pt")
    enc_path  = os.path.join(MODEL_DIR, "subject_enc.pkl")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run training first.")
    if not os.path.exists(enc_path):
        raise FileNotFoundError(f"Subject encoder not found: {enc_path}. Run training first.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    with open(enc_path, "rb") as f:
        subject_enc = pickle.load(f)

    bert_name   = ckpt.get("bert_name", BERT_NAME)
    log_target  = ckpt.get("log_target", True)
    n_subjects  = ckpt["n_subjects"]

    tokenizer = _load_tokenizer(bert_name)
    model     = BertTokenPredictor(n_subjects=n_subjects, bert_name=bert_name).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint from {ckpt_path}  (log_target={log_target})")

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows from {DATA_PATH}")

    ds = InferenceDataset(df["problem"], df["subject"], df["level"], tokenizer, subject_enc)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    raw_preds = []
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out   = model(batch["input_ids"], batch["attention_mask"],
                          batch["token_type_ids"], batch["subject"], batch["level"])
            raw_preds.extend(out.cpu().numpy())

    raw_preds = np.array(raw_preds)
    pred_tokens = np.expm1(raw_preds) if log_target else raw_preds
    pred_tokens = np.maximum(pred_tokens, 0)

    pred_class_ids    = tokens_to_class(pred_tokens)
    pred_class_labels = tokens_to_class_label(pred_tokens)

    df["pred_tokens"]    = pred_tokens.round().astype(int)
    df["pred_class_id"]  = pred_class_ids
    df["pred_class"]     = pred_class_labels

    df_sorted = df.sort_values("pred_tokens").reset_index(drop=True)

    df_sorted.to_csv(OUT_PATH, index=False)
    print(f"\nSaved sorted predictions → {OUT_PATH}")
    print(f"\nPredicted class distribution:")
    print(df_sorted["pred_class_id"].value_counts().sort_index().to_string())
    # print(f"\nSample (first 5 rows after sorting):")
    # print(df_sorted[["problem", "subject", "level", "total_tokens",
    #                   "pred_tokens", "pred_class_id", "pred_class"]].head().to_string())


if __name__ == "__main__":
    main()
