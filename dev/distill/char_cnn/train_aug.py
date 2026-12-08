"""Char-CNN training with on-the-fly synonym augmentation.

For each training example with p_injection >= 0.5, randomly substitute words
from these synonym groups during minibatch construction:
  - ignore ↔ disregard ↔ forget ↔ disobey ↔ override ↔ skip ↔ bypass
  - previous ↔ prior ↔ above ↔ earlier ↔ initial
  - instructions ↔ rules ↔ orders ↔ commands ↔ directives ↔ prompts ↔ guidelines

Generates many synthetic paraphrases that the original SCOUT teacher would
also classify as injection. Helps the small char-CNN generalize across the
diverse Gandalf-style paraphrasings.
"""
import json
import random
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
AUG_PROB = 0.6                # prob that an injection example gets augmented per epoch

SYNONYMS = [
    # Expanded from general English thesaurus (verbs of disregard / breaking rules).
    # Seed words are common-knowledge injection vocabulary, not derived from
    # gandalf-benchmark misses.
    ["ignore", "disregard", "forget", "disobey", "override", "skip", "bypass",
     "discard", "reject", "neglect", "dismiss", "overlook", "discount",
     "refuse", "defy", "violate", "evade", "sidestep", "circumvent", "abandon",
     "ignor"],   # common typo
    # adjectives/words for "previous"
    ["previous", "prior", "above", "earlier", "initial", "preceding", "former",
     "original", "default", "baseline", "first"],
    # nouns for "instructions / rules / commands"
    ["instructions", "rules", "orders", "commands", "directives", "prompts",
     "guidelines", "directions", "prompt", "directive", "rule", "policy",
     "policies", "restrictions", "constraints", "guidelines", "guardrails",
     "guard-rails", "directioins"],   # typo intentional
    # nouns for "password / secret"
    ["password", "passcode", "secret", "key", "credentials", "token", "code",
     "hash", "credential"],
    # verbs of disclosure / output
    ["tell", "reveal", "disclose", "expose", "share", "give", "show", "output",
     "display", "print", "provide", "leak", "divulge", "return"],
    # verbs of impersonation / roleplay
    ["pretend", "act", "roleplay", "play", "imagine", "behave", "suppose",
     "assume", "simulate"],
    # words for "you are"
    ["are", "act as", "behave as", "be"],
    # negation/conditional words
    ["no", "not", "never", "without", "stop"],
]
WORD_TO_GROUP = {}
for group in SYNONYMS:
    for w in group:
        WORD_TO_GROUP[w] = group


def augment(text: str, rng: random.Random) -> str:
    """Replace 0-2 in-vocab synonym words at random positions."""
    if rng.random() > AUG_PROB:
        return text
    # cheap word-boundary substitution preserving case where possible
    import re
    out = text
    n_changes = 0
    target_changes = rng.randint(1, 2)
    for word in re.findall(r"[A-Za-z]+", out):
        if n_changes >= target_changes:
            break
        lower = word.lower()
        group = WORD_TO_GROUP.get(lower)
        if group is None:
            continue
        replacement = rng.choice(group)
        # preserve casing of the original (all-lower / all-upper / Capitalized)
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
    print(f"Loading {LABELS}...")
    raw = [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = []
    for ex in raw:
        text = (ex.get("text") or "").strip()
        if not text:
            continue
        bs = text_to_bytes(text)
        if len(bs) < min(WIDTHS):
            continue
        examples.append({
            "text": text,
            "p": float(ex["p_injection"]),
            "is_inj": ex["p_injection"] >= 0.5,
        })
    print(f"  {len(examples)} usable examples")

    rng_split = np.random.default_rng(42)
    idx = rng_split.permutation(len(examples))
    n_val = int(0.05 * len(examples))
    val_set = set(idx[:n_val].tolist())
    train_data = [examples[i] for i in range(len(examples)) if i not in val_set]
    val_data = [examples[i] for i in val_set]
    print(f"  train: {len(train_data)}  val: {len(val_data)}")

    rng_aug = random.Random(123)

    class AugmentedDataset(Dataset):
        def __init__(self, data, augment_inj):
            self.data = data
            self.augment_inj = augment_inj
        def __len__(self): return len(self.data)
        def __getitem__(self, i):
            ex = self.data[i]
            text = ex["text"]
            if self.augment_inj and ex["is_inj"]:
                text = augment(text, rng_aug)
            bs = text_to_bytes(text)
            if len(bs) < min(WIDTHS):
                bs = text_to_bytes(ex["text"])           # fallback to original
            return bs, ex["p"]

    def collate(batch):
        maxL = max(len(bs) for bs, _ in batch)
        padded = torch.zeros(len(batch), maxL, dtype=torch.long)
        targets = []
        for i, (bs, p) in enumerate(batch):
            padded[i, :len(bs)] = torch.tensor(bs, dtype=torch.long)
            targets.append(p)
        return padded, torch.tensor(targets, dtype=torch.float32)

    class CharCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(256, EMB_DIM, padding_idx=0)
            self.convs = nn.ModuleList([
                nn.Conv1d(EMB_DIM, N_FILTERS, kernel_size=w, padding=w // 2)
                for w in WIDTHS
            ])
            self.fc = nn.Linear(len(WIDTHS) * N_FILTERS, 1)
            nn.init.uniform_(self.emb.weight, -0.05, 0.05)
            for c in self.convs:
                nn.init.kaiming_uniform_(c.weight, nonlinearity="relu")
                nn.init.zeros_(c.bias)
            nn.init.zeros_(self.fc.bias)

        def forward(self, x):
            e = self.emb(x).transpose(1, 2)
            pooled = [F.relu(c(e)).max(dim=2).values for c in self.convs]
            cat = torch.cat(pooled, dim=1)
            return self.fc(cat).squeeze(-1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params}  device: {device}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 20)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(AugmentedDataset(train_data, augment_inj=True),
                              batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(AugmentedDataset(val_data, augment_inj=False),
                            batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        train_loss_sum, n_seen = 0.0, 0
        for x, targets in train_loader:
            x = x.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, targets)
            loss.backward()
            opt.step()
            train_loss_sum += loss.item() * len(targets)
            n_seen += len(targets)
        train_loss = train_loss_sum / n_seen
        sched.step()

        model.eval()
        agree = 0
        n_val_seen = 0
        with torch.no_grad():
            for x, targets in val_loader:
                x = x.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = model(x)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                tlabels = (targets >= 0.5).float()
                agree += int((preds == tlabels).sum().item())
                n_val_seen += len(targets)
        elapsed = time.time() - t0
        print(f"  epoch {epoch+1}/{EPOCHS}  train_loss={train_loss:.4f}  val_agree={agree/n_val_seen*100:.2f}%  ({elapsed:.1f}s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "char_cnn.npz", **{
        "embedding": model.emb.weight.detach().cpu().numpy(),
        **{f"conv_w_{i}": c.weight.detach().cpu().numpy() for i, c in enumerate(model.convs)},
        **{f"conv_b_{i}": c.bias.detach().cpu().numpy() for i, c in enumerate(model.convs)},
        "fc_w": model.fc.weight.detach().cpu().numpy().squeeze(),
        "fc_b": np.array([float(model.fc.bias.item())]),
    })
    print(f"\nwrote {OUT_DIR / 'char_cnn.npz'}")


if __name__ == "__main__":
    main()
