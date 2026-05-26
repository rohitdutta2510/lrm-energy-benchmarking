"""
Qwen3-8B Total Token Predictor
================================
Predicts `total_tokens` from (problem text, subject, level) using a
LoRA-finetuned Qwen backbone + lightweight regression head.

Run prepare_data.py first to generate data/train.csv, data/val.csv, data/subject_enc.pkl.

Requirements:
    pip install transformers peft bitsandbytes accelerate scikit-learn tqdm

Usage:
    python qw_token_predictor.py [--model Qwen/Qwen3-8B] [--epochs 15]
                                 [--batch_size 2] [--grad_accum 8] [--lr 2e-4]
                                 [--max_len 512] [--output_dir qwen3_checkpoints]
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
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from sklearn.metrics import mean_absolute_error, r2_score
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

TRAIN_PATH = "data/train.csv"
VAL_PATH   = "data/val.csv"
ENC_PATH   = "data/subject_enc.pkl"
LOG_TARGET = True  # must match prepare_data.py

PROMPT_TMPL = (
    "Subject: {subject}\n"
    "Difficulty level: {level}/5\n"
    "Problem: {problem}"
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_backbone(model_name: str, lora_r: int, lora_alpha: int, use_4bit: bool,
                  lora_pretrained: str = None):
    bnb_cfg = None
    if use_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    backbone = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16 if not use_4bit else None,
        device_map="auto",
        attn_implementation="eager",
    )
    backbone.config.use_cache = False

    if lora_pretrained:
        backbone = PeftModel.from_pretrained(backbone, lora_pretrained)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        backbone = get_peft_model(backbone, lora_cfg)
        backbone.print_trainable_parameters()

    return backbone


def get_primary_device(backbone):
    return next(backbone.parameters()).device


class MathTokenDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, subject_enc):
        self.texts = [
            PROMPT_TMPL.format(subject=row.subject, level=row.level, problem=row.problem)
            for _, row in df.iterrows()
        ]
        self.subjects  = subject_enc.transform(df["subject"].tolist())
        self.levels    = (df["level"].values - 1).astype(int)
        self.targets   = df["target"].tolist()
        self.tokenizer = tokenizer
        self.max_len   = max_len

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
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "subject": torch.tensor(self.subjects[idx], dtype=torch.long),
            "level":   torch.tensor(self.levels[idx],   dtype=torch.long),
            "target":  torch.tensor(self.targets[idx],  dtype=torch.float32),
        }


class QwenRegressor(nn.Module):
    """LoRA-adapted Qwen backbone → mean-pool hidden states → regression head."""

    def __init__(self, backbone, n_subjects: int, n_levels: int = 5,
                 subject_emb_dim: int = 16, level_emb_dim: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.backbone    = backbone
        hidden_size      = backbone.config.hidden_size

        self.subject_emb = nn.Embedding(n_subjects, subject_emb_dim)
        self.level_emb   = nn.Embedding(n_levels,   level_emb_dim)

        head_in = hidden_size + subject_emb_dim + level_emb_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def _pooled(self, input_ids, attention_mask):
        out    = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               output_hidden_states=True)
        hidden = out.hidden_states[-1]
        mask   = attention_mask.unsqueeze(-1).float()
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def forward(self, input_ids, attention_mask, subject, level, target=None):
        pooled = self._pooled(input_ids, attention_mask)
        dev    = pooled.device
        feat   = torch.cat([pooled,
                            self.subject_emb(subject.to(dev)),
                            self.level_emb(level.to(dev))], dim=-1)
        logits = self.head(feat).squeeze(-1)
        loss   = nn.MSELoss()(logits, target.to(dev)) if target is not None else None
        return {"loss": loss, "logits": logits}


def run_epoch(model, loader, device, optimizer=None, scheduler=None,
              train=True, grad_accum=1, desc=""):
    model.train(train)
    total_loss, preds_all, tgts_all = 0.0, [], []

    if train:
        optimizer.zero_grad()

    bar = tqdm(enumerate(loader), total=len(loader), desc=desc,
               leave=False, dynamic_ncols=True)
    with torch.set_grad_enabled(train):
        for step, batch in bar:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            subject        = batch["subject"]
            level          = batch["level"]
            target         = batch["target"].to(device)

            out  = model(input_ids, attention_mask, subject, level, target)
            loss = out["loss"]

            if train:
                (loss / grad_accum).backward()
                if (step + 1) % grad_accum == 0:
                    nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            total_loss += loss.item() * len(target)
            preds_all.extend(out["logits"].detach().cpu().float().numpy())
            tgts_all.extend(target.cpu().float().numpy())
            bar.set_postfix(loss=f"{loss.item():.4f}")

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

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "left"

    train_ds = MathTokenDataset(train_df, tokenizer, args.max_len, subject_enc)
    val_ds   = MathTokenDataset(val_df,   tokenizer, args.max_len, subject_enc)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2, pin_memory=False)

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
                                 num_workers=2, pin_memory=False)
        print(f"Loaded external test set ({len(test_df)} rows) → {args.test_csv}\n")

    backbone = load_backbone(args.model, args.lora_r, args.lora_alpha, not args.no_4bit)
    device   = get_primary_device(backbone)
    model    = QwenRegressor(backbone, n_subjects=n_subjects)
    model.head        = model.head.to(device)
    model.subject_emb = model.subject_emb.to(device)
    model.level_emb   = model.level_emb.to(device)

    trainable    = [p for p in model.parameters() if p.requires_grad]
    optimizer    = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps  = len(train_loader) * args.epochs // args.grad_accum
    scheduler    = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    lora_dir = os.path.join(args.output_dir, "best_lora")

    print(f"Trainable params: {sum(p.numel() for p in trainable):,}\n")
    print(f"{'Epoch':<8} {'train_loss':>12} {'val_loss':>12} {'val_MAE':>10} "
          f"{'val_MAPE':>10} {'val_R2':>8}")
    print("-" * 64)

    best_mae, best_epoch = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        tr_loss, _, _    = run_epoch(model, train_loader, device,
                                     optimizer, scheduler, train=True,
                                     grad_accum=args.grad_accum,
                                     desc=f"Epoch {epoch}/{args.epochs} [train]")
        val_loss, vp, vt = run_epoch(model, val_loader, device,
                                     train=False,
                                     desc=f"Epoch {epoch}/{args.epochs} [val]")
        mae, mape, r2    = compute_metrics(vp, vt)
        print(f"{epoch:<8} {tr_loss:>12.4f} {val_loss:>12.4f} {mae:>10.1f} "
              f"{mape:>9.1f}% {r2:>8.4f}")

        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            model.backbone.save_pretrained(lora_dir)
            tokenizer.save_pretrained(lora_dir)
            torch.save(
                {
                    "head":        model.head.state_dict(),
                    "subject_emb": model.subject_emb.state_dict(),
                    "level_emb":   model.level_emb.state_dict(),
                    "n_subjects":  n_subjects,
                    "log_target":  LOG_TARGET,
                },
                os.path.join(args.output_dir, "head.pt"),
            )
            with open(os.path.join(args.output_dir, "subject_enc.pkl"), "wb") as _f:
                pickle.dump(subject_enc, _f)
            print(f"  -> Saved best model (val_MAE={mae:.1f})")

    print("-" * 64)
    print(f"\nBest val MAE = {best_mae:.1f} tokens  (epoch {best_epoch})")

    if test_loader is not None:
        print("\n── Test set (best checkpoint) ──")
        head_ckpt = torch.load(os.path.join(args.output_dir, "head.pt"),
                               map_location=device, weights_only=True)
        backbone  = load_backbone(args.model, args.lora_r, args.lora_alpha,
                                  not args.no_4bit, lora_pretrained=lora_dir)
        device    = get_primary_device(backbone)
        model     = QwenRegressor(backbone, n_subjects=head_ckpt["n_subjects"])
        model.head.load_state_dict(head_ckpt["head"])
        model.subject_emb.load_state_dict(head_ckpt["subject_emb"])
        model.level_emb.load_state_dict(head_ckpt["level_emb"])
        model.head        = model.head.to(device)
        model.subject_emb = model.subject_emb.to(device)
        model.level_emb   = model.level_emb.to(device)
        _, tp, tt = run_epoch(model, test_loader, device, train=False, desc="test")
        mae, mape, r2 = compute_metrics(tp, tt)
        print(f"  MAE={mae:.1f} tokens  MAPE={mape:.1f}%  R²={r2:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv",  type=str,   default=TRAIN_PATH)
    parser.add_argument("--val_csv",    type=str,   default=VAL_PATH)
    parser.add_argument("--enc_path",   type=str,   default=ENC_PATH)
    parser.add_argument("--test_csv",   type=str,   default=None,
                        help="Optional labeled CSV for external test evaluation.")
    parser.add_argument("--model",      type=str,   default="Qwen/Qwen3-8B")
    parser.add_argument("--epochs",     type=int,   default=15)
    parser.add_argument("--batch_size", type=int,   default=2)
    parser.add_argument("--grad_accum", type=int,   default=8,
                        help="Gradient accumulation steps (effective batch = batch_size × grad_accum).")
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--max_len",    type=int,   default=512)
    parser.add_argument("--lora_r",     type=int,   default=16)
    parser.add_argument("--lora_alpha", type=int,   default=32)
    parser.add_argument("--no_4bit",    action="store_true",
                        help="Disable 4-bit quantization (requires ≥48 GB VRAM).")
    parser.add_argument("--output_dir", type=str,   default="qwen3_checkpoints")
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()
    main(args)
