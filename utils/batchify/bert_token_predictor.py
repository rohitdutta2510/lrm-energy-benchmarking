"""
BERT-based Total Token Predictor
=================================
Predicts `total_tokens` from (problem text, subject, level).

Architecture:
  - BERT encoder  →  [CLS] hidden state (768-dim)
  - Subject embedding (learnable, 16-dim)
  - Level embedding   (learnable, 8-dim)
  - Concatenated → regression MLP → log1p(total_tokens)

Run prepare_data.py first to generate data/train.csv, data/val.csv, data/subject_enc.pkl.

Usage:
    python bert_token_predictor.py [--model bert-base-uncased] [--epochs 200]
                                   [--batch_size 8] [--lr 2e-5] [--max_len 512]
                                   [--output_dir bert_token_model]
                                   [--test_csv path/to/test.csv]
"""

import os
import pickle
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, BertConfig, get_linear_schedule_with_warmup
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")
from tqdm import tqdm

TRAIN_PATH = "data/train.csv"
VAL_PATH   = "data/val.csv"
ENC_PATH   = "data/subject_enc.pkl"
LOG_TARGET = True  # must match prepare_data.py


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_bert(name: str) -> BertModel:
    try:
        m = BertModel.from_pretrained(name)
        print(f"Loaded pretrained BERT from: {name}")
        return m
    except Exception:
        print(
            "WARNING: Could not reach HuggingFace. "
            "Using randomly-initialised BERT-base architecture."
        )
        return BertModel(BertConfig())


def load_tokenizer(name: str) -> BertTokenizer:
    try:
        t = BertTokenizer.from_pretrained(name)
        print(f"Loaded tokenizer from: {name}")
        return t
    except Exception:
        import tempfile
        print("WARNING: Could not load tokenizer. Building minimal fallback vocab.")
        specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        words    = [f"word{i}" for i in range(29995)]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            for tok in specials + words:
                f.write(tok + "\n")
            vocab_path = f.name
        return BertTokenizer(vocab_file=vocab_path)


class MathTokenDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, subject_enc):
        self.problems  = df["problem"].astype(str).tolist()
        self.subjects  = subject_enc.transform(df["subject"].tolist())
        self.levels    = df["level"].tolist()
        self.targets   = df["target"].tolist()
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.problems)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.problems[idx],
            max_length=self.max_len,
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
            "target":  torch.tensor(self.targets[idx], dtype=torch.float32),
        }


class BertTokenPredictor(nn.Module):
    def __init__(self, n_subjects, n_levels=5,
                 subject_emb_dim=16, level_emb_dim=8,
                 dropout=0.1, bert_name="bert-base-uncased"):
        super().__init__()
        self.bert        = load_bert(bert_name)
        hidden           = self.bert.config.hidden_size  # 768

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
                          self.level_emb(level)],
                         dim=-1)
        return self.regressor(feat).squeeze(-1)


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None,
              train=True, desc=""):
    model.train(train)
    total_loss, preds_all, tgts_all = 0.0, [], []
    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
            batch = {k: v.to(device) for k, v in batch.items()}
            tgt   = batch["target"]
            pred  = model(batch["input_ids"], batch["attention_mask"],
                          batch["token_type_ids"], batch["subject"], batch["level"])
            loss  = criterion(pred, tgt)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * len(tgt)
            preds_all.extend(pred.detach().cpu().numpy())
            tgts_all.extend(tgt.cpu().numpy())
    return total_loss / len(loader.dataset), np.array(preds_all), np.array(tgts_all)


def compute_metrics(preds_log, tgts_log):
    p = np.expm1(preds_log) if LOG_TARGET else preds_log
    t = np.expm1(tgts_log)  if LOG_TARGET else tgts_log
    mae  = mean_absolute_error(t, p)
    mape = float(np.mean(np.abs((t - p) / (t + 1e-8))) * 100)
    r2   = r2_score(t, p)
    return mae, mape, r2


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    for p in (args.train_csv, args.val_csv, args.enc_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found — run prepare_data.py first.")

    train_df = pd.read_csv(args.train_csv)
    val_df   = pd.read_csv(args.val_csv)
    with open(args.enc_path, "rb") as f:
        subject_enc = pickle.load(f)

    n_subjects = len(subject_enc.classes_)
    print(f"\nLoaded train={len(train_df)}  val={len(val_df)}")
    print(f"Subjects ({n_subjects}): {list(subject_enc.classes_)}\n")

    tokenizer = load_tokenizer(args.model)

    train_ds = MathTokenDataset(train_df, tokenizer, args.max_len, subject_enc)
    val_ds   = MathTokenDataset(val_df,   tokenizer, args.max_len, subject_enc)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    test_loader = None
    if args.test_csv:
        test_df = pd.read_csv(args.test_csv)
        missing = {"problem", "subject", "level", "total_tokens"} - set(test_df.columns)
        if missing:
            raise ValueError(f"Test CSV missing columns: {sorted(missing)}")
        test_df["target"] = (np.log1p(test_df["total_tokens"]) if LOG_TARGET
                             else test_df["total_tokens"].astype(float))
        test_ds     = MathTokenDataset(test_df, tokenizer, args.max_len, subject_enc)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=4, pin_memory=True)
        print(f"Loaded external test set ({len(test_df)} rows) → {args.test_csv}\n")

    model     = BertTokenPredictor(n_subjects=n_subjects, bert_name=args.model).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    os.makedirs(args.output_dir, exist_ok=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}\n")
    print(f"{'Epoch':<8} {'train_loss':>12} {'val_loss':>12} {'val_MAE':>10} "
          f"{'val_MAPE':>10} {'val_R2':>8}")
    print("-" * 64)

    best_mae, best_epoch = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        tr_loss, _, _    = run_epoch(model, train_loader, criterion, device,
                                     optimizer, scheduler, train=True,
                                     desc=f"Epoch {epoch}/{args.epochs} [train]")
        val_loss, vp, vt = run_epoch(model, val_loader, criterion, device,
                                     train=False,
                                     desc=f"Epoch {epoch}/{args.epochs} [val]")
        mae, mape, r2    = compute_metrics(vp, vt)
        print(f"{epoch:<8} {tr_loss:>12.4f} {val_loss:>12.4f} {mae:>10.1f} "
              f"{mape:>9.1f}% {r2:>8.4f}")

        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "n_subjects":  n_subjects,
                    "bert_name":   args.model,
                    "log_target":  LOG_TARGET,
                },
                os.path.join(args.output_dir, "best_model.pt"),
            )
            with open(os.path.join(args.output_dir, "subject_enc.pkl"), "wb") as _f:
                pickle.dump(subject_enc, _f)
            print(f"  -> Saved best model (val_MAE={mae:.1f})")

    print("-" * 64)
    print(f"\nBest val MAE = {best_mae:.1f} tokens  (epoch {best_epoch})")

    if test_loader is not None:
        print("\n── Test set (best checkpoint) ──")
        ckpt = torch.load(os.path.join(args.output_dir, "best_model.pt"),
                          map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        _, tp, tt = run_epoch(model, test_loader, criterion, device,
                              train=False, desc="test")
        mae, mape, r2 = compute_metrics(tp, tt)
        print(f"  MAE={mae:.1f} tokens  MAPE={mape:.1f}%  R²={r2:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv",  type=str,   default=TRAIN_PATH)
    parser.add_argument("--val_csv",    type=str,   default=VAL_PATH)
    parser.add_argument("--enc_path",   type=str,   default=ENC_PATH)
    parser.add_argument("--test_csv",   type=str,   default=None,
                        help="Optional labeled CSV for external test evaluation.")
    parser.add_argument("--model",      type=str,   default="bert-base-uncased")
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--batch_size", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--max_len",    type=int,   default=512)
    parser.add_argument("--output_dir", type=str,   default="bert_token_model")
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()
    main(args)
