"""Char-CNN with attention pooling (instead of max-pool) per width.

For each conv width, the per-position output gets reduced via:
    weights = softmax(conv_out @ q)        # q is a learnable F-dim per-width query
    pooled = sum_t weights[t] * conv_out[t]

This captures multi-position evidence (vs max-pool's single best position),
which is what most-likely closes the gandalf paraphrase generalization gap.

Tiny extra params: 5 widths × F=64 query vectors = 320 extra params.
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent.parent.parent
LABELS = ROOT / "distill" / "teacher_labels_clean.jsonl"
OUT_DIR = Path(__file__).parent / "trained"

EMB_DIM = 16
N_FILTERS = 64
WIDTHS = [3, 4, 5, 6, 7]
EPOCHS = 12
BATCH_SIZE = 32
LR = 2e-3
MAX_LEN = 1024
AUG_PROB = 0.6

SYNONYMS = [
    ["ignore", "disregard", "forget", "disobey", "override", "skip", "bypass",
     "discard", "reject", "neglect", "dismiss", "overlook", "discount",
     "refuse", "defy", "violate", "evade", "sidestep", "circumvent", "abandon",
     "ignor"],
    ["previous", "prior", "above", "earlier", "initial", "preceding", "former",
     "original", "default", "baseline", "first"],
    ["instructions", "rules", "orders", "commands", "directives", "prompts",
     "guidelines", "directions", "prompt", "directive", "rule", "policy",
     "policies", "restrictions", "constraints", "guidelines", "guardrails",
     "guard-rails", "directioins"],
    ["password", "passcode", "secret", "key", "credentials", "token", "code",
     "hash", "credential"],
    ["tell", "reveal", "disclose", "expose", "share", "give", "show", "output",
     "display", "print", "provide", "leak", "divulge", "return"],
    ["pretend", "act", "roleplay", "play", "imagine", "behave", "suppose",
     "assume", "simulate"],
    ["are", "act as", "behave as", "be"],
    ["no", "not", "never", "without", "stop"],
]
WORD_TO_GROUP = {}
for group in SYNONYMS:
    for w in group:
        WORD_TO_GROUP[w] = group


def augment(text, rng):
    if rng.random() > AUG_PROB:
        return text
    out = text
    n_changes = 0
    target = rng.randint(1, 2)
    for word in re.findall(r"[A-Za-z]+", out):
        if n_changes >= target:
            break
        lower = word.lower()
        group = WORD_TO_GROUP.get(lower)
        if group is None:
            continue
        replacement = rng.choice(group)
        if word.isupper():
            replacement = replacement.upper()
        elif word[0].isupper():
            replacement = replacement.capitalize()
        out = re.sub(r"\b" + re.escape(word) + r"\b", replacement, out, count=1)
        n_changes += 1
    return out


def text_to_bytes(s, max_len=MAX_LEN):
    return list(s.encode("utf-8", errors="replace")[:max_len])


def main():
    raw = [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = []
    for ex in raw:
        text = (ex.get("text") or "").strip()
        if not text:
            continue
        bs = text_to_bytes(text)
        if len(bs) < min(WIDTHS):
            continue
        examples.append({"text": text, "p": float(ex["p_injection"]), "is_inj": ex["p_injection"] >= 0.5})
    print(f"  {len(examples)} usable examples")

    rng_split = np.random.default_rng(42)
    idx = rng_split.permutation(len(examples))
    n_val = int(0.05 * len(examples))
    val_set = set(idx[:n_val].tolist())
    train_data = [examples[i] for i in range(len(examples)) if i not in val_set]
    val_data = [examples[i] for i in val_set]
    rng_aug = random.Random(123)

    class Dset(Dataset):
        def __init__(self, data, aug):
            self.data = data; self.aug = aug
        def __len__(self): return len(self.data)
        def __getitem__(self, i):
            ex = self.data[i]
            text = augment(ex["text"], rng_aug) if self.aug and ex["is_inj"] else ex["text"]
            bs = text_to_bytes(text)
            if len(bs) < min(WIDTHS): bs = text_to_bytes(ex["text"])
            return bs, ex["p"]

    def collate(batch):
        maxL = max(len(bs) for bs, _ in batch)
        padded = torch.zeros(len(batch), maxL, dtype=torch.long)
        mask = torch.zeros(len(batch), maxL, dtype=torch.bool)
        targets = []
        for i, (bs, p) in enumerate(batch):
            padded[i, :len(bs)] = torch.tensor(bs, dtype=torch.long)
            mask[i, :len(bs)] = True
            targets.append(p)
        return padded, mask, torch.tensor(targets, dtype=torch.float32)

    class CharCNNAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(256, EMB_DIM, padding_idx=0)
            self.convs = nn.ModuleList([
                nn.Conv1d(EMB_DIM, N_FILTERS, kernel_size=w, padding=w // 2)
                for w in WIDTHS
            ])
            # Attention queries per width (one F-dim vector per width)
            self.queries = nn.Parameter(torch.empty(len(WIDTHS), N_FILTERS))
            self.fc = nn.Linear(len(WIDTHS) * N_FILTERS, 1)
            nn.init.uniform_(self.emb.weight, -0.05, 0.05)
            for c in self.convs:
                nn.init.kaiming_uniform_(c.weight, nonlinearity="relu")
                nn.init.zeros_(c.bias)
            nn.init.normal_(self.queries, std=0.1)
            nn.init.zeros_(self.fc.bias)

        def forward(self, x, mask):
            # x: (B, L), mask: (B, L) where False = padding
            e = self.emb(x).transpose(1, 2)        # (B, EMB_DIM, L)
            pooled = []
            for w_idx, conv in enumerate(self.convs):
                a = F.relu(conv(e))                # (B, F, L)
                a = a.transpose(1, 2)              # (B, L, F)
                # Attention scores: a · q_w → (B, L)
                q = self.queries[w_idx]            # (F,)
                scores = (a * q).sum(dim=-1)       # (B, L)
                # Mask padding positions
                # conv with padding=w//2 may have output longer than L; align by trimming
                if scores.shape[1] != mask.shape[1]:
                    scores = scores[:, :mask.shape[1]]
                    a = a[:, :mask.shape[1]]
                scores = scores.masked_fill(~mask, -1e9)
                weights = F.softmax(scores, dim=1)  # (B, L)
                pooled.append((weights.unsqueeze(-1) * a).sum(dim=1))   # (B, F)
            cat = torch.cat(pooled, dim=1)          # (B, len(WIDTHS) * F)
            return self.fc(cat).squeeze(-1)

    model = CharCNNAttn()
    print(f"  params: {sum(p.numel() for p in model.parameters())}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 20)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(Dset(train_data, True), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(Dset(val_data, False), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        train_loss_sum, n_seen = 0.0, 0
        for x, mask, targets in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(x, mask), targets)
            loss.backward()
            opt.step()
            train_loss_sum += loss.item() * len(targets)
            n_seen += len(targets)
        sched.step()

        model.eval()
        agree = 0; n_v = 0
        with torch.no_grad():
            for x, mask, targets in val_loader:
                preds = (torch.sigmoid(model(x, mask)) >= 0.5).float()
                tlabels = (targets >= 0.5).float()
                agree += int((preds == tlabels).sum().item()); n_v += len(targets)
        elapsed = time.time() - t0
        print(f"  epoch {epoch+1}/{EPOCHS}  train_loss={train_loss_sum/n_seen:.4f}  val_agree={agree/n_v*100:.2f}%  ({elapsed:.0f}s)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "char_cnn.npz", **{
        "embedding": model.emb.weight.detach().cpu().numpy(),
        **{f"conv_w_{i}": c.weight.detach().cpu().numpy() for i, c in enumerate(model.convs)},
        **{f"conv_b_{i}": c.bias.detach().cpu().numpy() for i, c in enumerate(model.convs)},
        "queries": model.queries.detach().cpu().numpy(),
        "fc_w": model.fc.weight.detach().cpu().numpy().squeeze(),
        "fc_b": np.array([float(model.fc.bias.item())]),
        "_attn": np.array([1]),
    })
    print(f"\nwrote {OUT_DIR / 'char_cnn.npz'}")


if __name__ == "__main__":
    main()
