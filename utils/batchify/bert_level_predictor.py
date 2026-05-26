"""
Train a BERT classifier to predict math problem difficulty level (1–5)
from the problem text.

Usage:
    python bert_level_predictor.py [--model bert-base-uncased] [--epochs 5]
                                   [--batch_size 16] [--lr 2e-5] [--max_len 256]
                                   [--output_dir bert_level_model]
"""

import argparse
import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

TRAIN_PATH = "data/train.csv"
VAL_PATH   = "data/val.csv"
TEST_PATH  = "math500-baseline-tokens.csv"

# level values are 1–5; map to 0-indexed class ids
LEVEL_OFFSET = 1
NUM_LABELS = 5


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MathLevelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, has_labels: bool = True):
        self.texts = df["problem"].astype(str).tolist()
        self.labels = (df["level"] - LEVEL_OFFSET).tolist() if has_labels else None
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.has_labels = has_labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)
        if self.has_labels:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch, labels=labels)
            total_loss += out.loss.item()
            preds = out.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, all_preds, all_labels


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df   = pd.read_csv(VAL_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    train_ds = MathLevelDataset(train_df, tokenizer, args.max_len, has_labels=True)
    val_ds   = MathLevelDataset(val_df,   tokenizer, args.max_len, has_labels=True)
    test_ds  = MathLevelDataset(test_df,  tokenizer, args.max_len, has_labels=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=NUM_LABELS)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    os.makedirs(args.output_dir, exist_ok=True)
    best_val_acc = 0.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]"):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, device)

        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  -> Saved best model (val_acc={val_acc:.4f})")

    print(f"\nBest val accuracy: {best_val_acc:.4f} at epoch {best_epoch}")

    # Reload best model and evaluate on val for final report
    best_model = AutoModelForSequenceClassification.from_pretrained(args.output_dir)
    best_model.to(device)
    _, _, val_preds, val_labels = evaluate(best_model, val_loader, device)
    print("\nValidation classification report:")
    print(classification_report(
        val_labels, val_preds,
        target_names=[f"Level {i + LEVEL_OFFSET}" for i in range(NUM_LABELS)]
    ))

    # Predict on test set
    best_model.eval()
    test_preds = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting test"):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = best_model(**batch).logits
            preds = logits.argmax(dim=-1).cpu().numpy() + LEVEL_OFFSET
            test_preds.extend(preds.tolist())

    test_df = test_df.copy()
    test_df["predicted_level"] = test_preds
    out_path = os.path.join(args.output_dir, "test_predictions.csv")
    test_df.to_csv(out_path, index=False)
    print(f"\nTest predictions saved to {out_path}")

    if "level" in test_df.columns:
        test_acc = accuracy_score(test_df["level"], test_df["predicted_level"])
        print(f"Test accuracy: {test_acc:.4f}")
        print("\nTest classification report:")
        print(classification_report(
            test_df["level"], test_df["predicted_level"],
            target_names=[f"Level {i + LEVEL_OFFSET}" for i in range(NUM_LABELS)]
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      type=str, default="bert-base-uncased")
    parser.add_argument("--epochs",     type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--max_len",    type=int, default=512)
    parser.add_argument("--output_dir", type=str, default="bert_level_model")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()
    main(args)