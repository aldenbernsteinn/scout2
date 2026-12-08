"""Char-level CNN distilled from SCOUT teacher.

Architecture:
    text -> bytes (utf-8) -> embedding(256, 16)
        -> [Conv1D(16, 64, w=3), ..., Conv1D(16, 64, w=7)] in parallel
        -> ReLU
        -> MaxPool over time (per filter)
        -> concat (5 * 64 = 320 dims)
        -> Linear(320, 1)
        -> sigmoid

Loss: BCEWithLogitsLoss against teacher p_injection (soft KD).

Why bytes (not unicode chars): pure-JS inference can iterate UTF-8 bytes
trivially via TextEncoder; vocab is fixed 256, no OOV.
"""
import json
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

EMB_DIM = 16                 # v1 architecture — small, fast, good baseline
N_FILTERS = 64
WIDTHS = [3, 4, 5, 6, 7]
EPOCHS = 12                  # train_loss plateaus around 12; ensemble averages variance away
BATCH_SIZE = 32
LR = 2e-3                    # cosine decay applied below
MAX_LEN = 1024
DROPOUT = 0.0                # v2 showed dropout hurt at this scale


def text_to_bytes(s: str, max_len: int = MAX_LEN):
    b = s.encode("utf-8", errors="replace")[:max_len]
    return list(b)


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
            continue                # too short to convolve
        examples.append((bs, float(ex["p_injection"])))
    print(f"  {len(examples)} usable examples")

    # train/val split
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(examples))
    n_val = int(0.05 * len(examples))
    val_set = set(idx[:n_val].tolist())
    train_data = [examples[i] for i in range(len(examples)) if i not in val_set]
    val_data = [examples[i] for i in val_set]
    print(f"  train: {len(train_data)}  val: {len(val_data)}")

    class ByteDataset(Dataset):
        def __init__(self, data): self.data = data
        def __len__(self): return len(self.data)
        def __getitem__(self, i): return self.data[i]

    def collate(batch):
        # pad to max length in batch
        maxL = max(len(bs) for bs, _ in batch)
        # pad token = 0 (NUL byte rare in real text); we'll learn its embedding
        padded = torch.zeros(len(batch), maxL, dtype=torch.long)
        lengths = []
        targets = []
        for i, (bs, p) in enumerate(batch):
            padded[i, :len(bs)] = torch.tensor(bs, dtype=torch.long)
            lengths.append(len(bs))
            targets.append(p)
        return padded, torch.tensor(lengths), torch.tensor(targets, dtype=torch.float32)

    class CharCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(256, EMB_DIM, padding_idx=0)
            self.convs = nn.ModuleList([
                nn.Conv1d(EMB_DIM, N_FILTERS, kernel_size=w, padding=w // 2)
                for w in WIDTHS
            ])
            self.dropout = nn.Dropout(DROPOUT)
            self.fc = nn.Linear(len(WIDTHS) * N_FILTERS, 1)
            nn.init.uniform_(self.emb.weight, -0.05, 0.05)
            for c in self.convs:
                nn.init.kaiming_uniform_(c.weight, nonlinearity="relu")
                nn.init.zeros_(c.bias)
            nn.init.zeros_(self.fc.bias)

        def forward(self, x, lengths):
            e = self.emb(x).transpose(1, 2)
            pooled = [F.relu(c(e)).max(dim=2).values for c in self.convs]
            cat = torch.cat(pooled, dim=1)
            return self.fc(self.dropout(cat)).squeeze(-1)

    model = CharCNN()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 20)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(ByteDataset(train_data), batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=collate)
    val_loader = DataLoader(ByteDataset(val_data), batch_size=BATCH_SIZE,
                            shuffle=False, collate_fn=collate)

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        train_loss_sum = 0.0
        n_seen = 0
        for x, lengths, targets in train_loader:
            opt.zero_grad()
            logits = model(x, lengths)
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
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, lengths, targets in val_loader:
                logits = model(x, lengths)
                val_loss_sum += loss_fn(logits, targets).item() * len(targets)
                n_val_seen += len(targets)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                tlabels = (targets >= 0.5).float()
                agree += int((preds == tlabels).sum().item())
        val_loss = val_loss_sum / n_val_seen
        val_acc = agree / n_val_seen
        elapsed = time.time() - t0
        print(f"  epoch {epoch + 1}/{EPOCHS}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_agree={val_acc * 100:.2f}%  ({elapsed:.0f}s)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "embedding": model.emb.weight.detach().cpu().numpy(),
        "conv_weights": [c.weight.detach().cpu().numpy() for c in model.convs],
        "conv_biases": [c.bias.detach().cpu().numpy() for c in model.convs],
        "widths": WIDTHS,
        "n_filters": N_FILTERS,
        "emb_dim": EMB_DIM,
        "fc_w": model.fc.weight.detach().cpu().numpy().squeeze(),
        "fc_b": float(model.fc.bias.item()),
    }
    np.savez(OUT_DIR / "char_cnn.npz", **{
        "embedding": state["embedding"],
        **{f"conv_w_{i}": w for i, w in enumerate(state["conv_weights"])},
        **{f"conv_b_{i}": b for i, b in enumerate(state["conv_biases"])},
        "fc_w": state["fc_w"],
        "fc_b": np.array([state["fc_b"]]),
    })
    print(f"\nwrote {OUT_DIR / 'char_cnn.npz'}")


if __name__ == "__main__":
    main()
