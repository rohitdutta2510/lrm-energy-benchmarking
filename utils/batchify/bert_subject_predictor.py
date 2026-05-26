"""
Train a BERT classifier to predict math problem subject (7 classes)
from the problem text.

Usage:
    python bert_subject_predictor.py [--model bert-base-uncased] [--epochs 5]
                                     [--batch_size 16] [--lr 2e-5] [--max_len 256]
                                     [--output_dir bert_subject_model]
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
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

TRAIN_PATH = "data/train.csv"
VAL_PATH   = "data/val.csv"
TEST_PATH  = "math500-baseline-tokens.csv"

SUBJECTS = sorted([
    "Algebra", "Counting & Probability", "Geometry",
    "Intermediate Algebra", "Number Theory", "Prealgebra", "Precalculus",
])
NUM_LABELS = len(SUBJECTS)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MathSubjectDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, label_enc: LabelEncoder, has_labels: bool = True):
        self.texts = df["problem"].astype(str).tolist()
        self.labels = label_enc.transform(df["subject"]).tolist() if has_labels else None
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
    return total_loss / len(loader), accuracy_score(all_labels, all_preds), all_preds, all_labels


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    label_enc = LabelEncoder()
    label_enc.fit(SUBJECTS)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    train_df = pd.read_csv(TRAIN_PATH)
    val_df   = pd.read_csv(VAL_PATH)
    test_df  = pd.read_csv(TEST_PATH)

    train_ds = MathSubjectDataset(train_df, tokenizer, args.max_len, label_enc, has_labels=True)
    val_ds   = MathSubjectDataset(val_df,   tokenizer, args.max_len, label_enc, has_labels=True)
    test_ds  = MathSubjectDataset(test_df,  tokenizer, args.max_len, label_enc, has_labels=False)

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
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            train_loss += out.loss.item()

        avg_train_loss = train_loss / len(train_loader)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  -> Saved best model (val_acc={val_acc:.4f})")

    print(f"\nBest val accuracy: {best_val_acc:.4f} at epoch {best_epoch}")

    best_model = AutoModelForSequenceClassification.from_pretrained(args.output_dir)
    best_model.to(device)
    _, _, val_preds, val_labels = evaluate(best_model, val_loader, device)
    print("\nValidation classification report:")
    print(classification_report(
        val_labels, val_preds,
        target_names=label_enc.classes_,
    ))

    # Predict on test set
    best_model.eval()
    test_preds_idx = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting test"):
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = best_model(**batch).logits.argmax(dim=-1).cpu().numpy()
            test_preds_idx.extend(preds.tolist())

    test_df = test_df.copy()
    test_df["predicted_subject"] = label_enc.inverse_transform(test_preds_idx)
    out_path = os.path.join(args.output_dir, "test_predictions.csv")
    test_df.to_csv(out_path, index=False)
    print(f"\nTest predictions saved to {out_path}")

    if "subject" in test_df.columns:
        test_labels_idx = label_enc.transform(test_df["subject"])
        test_acc = accuracy_score(test_labels_idx, test_preds_idx)
        print(f"Test accuracy: {test_acc:.4f}")
        print("\nTest classification report:")
        print(classification_report(
            test_labels_idx, test_preds_idx,
            target_names=label_enc.classes_,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      type=str,   default="bert-base-uncased")
    parser.add_argument("--epochs",     type=int,   default=5)
    parser.add_argument("--batch_size", type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--max_len",    type=int,   default=256)
    parser.add_argument("--output_dir", type=str,   default="bert_subject_model")
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()
    main(args)
