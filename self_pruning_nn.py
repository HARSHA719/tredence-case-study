"""
Self-Pruning Neural Network on CIFAR-10
========================================
Author  : Harsha Vardhan Reddy Neela
GitHub  : https://github.com/HARSHA719

Tredence AI Engineering Internship — Case Study

Overview
--------
A feed-forward network where every linear layer carries learnable "gate_scores".
Gates are pushed through a Sigmoid to keep them in [0, 1].
An L1 sparsity penalty on all gate values drives most of them toward exactly 0,
effectively pruning those weight connections during training.

    Total Loss = CrossEntropyLoss(logits, labels)  +  λ × mean(sigmoid(gate_scores))

Usage
-----
    # Standard run (downloads CIFAR-10 automatically)
    python self_pruning_nn.py

    # Custom lambdas / epochs
    python self_pruning_nn.py --lambdas 1e-4 1e-3 5e-3 --epochs 30

    # Google Colab (GPU)
    python self_pruning_nn.py --epochs 40 --batch 512
"""

import os
import json
import math
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# 1.  PrunableLinear — Custom Gated Linear Layer
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that multiplies every weight by a
    learnable gate value in (0, 1) produced by sigmoid(gate_scores).

    Forward pass
    ────────────
        gates         = sigmoid(gate_scores)      # same shape as weight
        pruned_weight = weight * gates            # element-wise mask
        output        = x @ pruned_weight.T + bias

    Why gradients flow correctly
    ────────────────────────────
    Both `weight` and `gate_scores` are registered nn.Parameters, so
    PyTorch's autograd traces through the element-wise multiply and
    computes ∂L/∂weight and ∂L/∂gate_scores automatically:

        ∂L/∂weight      = ∂L/∂pruned_weight  ·  gates
        ∂L/∂gate_scores = ∂L/∂pruned_weight  ·  weight  ·  sigmoid'(gate_scores)

    The sparsity loss adds an extra gradient on gate_scores:
        ∂(λ·mean_gate)/∂gate_scores = λ · sigmoid'(gate_scores)   [always ≥ 0]
    This constant-magnitude push (unlike L2 which vanishes) is what drives
    gates all the way to exactly 0.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight + bias (same init as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores — one scalar per weight element.
        # Initialised to 0  →  sigmoid(0) = 0.5  (gates half-open at start).
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform for weights (matches PyTorch default)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)   # (out, in) ∈ (0,1)
        pruned_weight = self.weight * gates               # element-wise prune
        return F.linear(x, pruned_weight, self.bias)      # x @ W_pruned.T + b

    # ── Analysis helpers ──────────────────────────────────────────────────────

    def gate_values(self) -> torch.Tensor:
        """Detached gate values for analysis (no grad tracking)."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def sparsity_count(self, threshold: float = 1e-2) -> tuple[int, int]:
        """(pruned_count, total_count) for weights whose gate < threshold."""
        gates  = self.gate_values()
        pruned = int((gates < threshold).sum().item())
        return pruned, gates.numel()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────────────────────────────────────
# 2.  SelfPruningNet — Network built from PrunableLinear layers
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (10-class, 32×32×3 images).

    Architecture (intentionally flat — no convolutions — so the prunable
    linear layers are the sole parameters, keeping sparsity analysis clean):

        Input : 32×32×3 = 3072 floats  (flattened)
        FC1   : 3072 → 512   PrunableLinear + BatchNorm1d + ReLU + Dropout
        FC2   : 512  → 256   PrunableLinear + BatchNorm1d + ReLU + Dropout
        FC3   : 256  → 128   PrunableLinear + BatchNorm1d + ReLU + Dropout
        FC4   : 128  → 10    PrunableLinear  (raw logits)

    BatchNorm stabilises training and prevents dead-gate issues caused by
    very large or very small activations early in training.
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()

        self.flatten = nn.Flatten()

        self.fc1 = PrunableLinear(3072, 512)
        self.bn1 = nn.BatchNorm1d(512)

        self.fc2 = PrunableLinear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)

        self.fc3 = PrunableLinear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)

        self.fc4 = PrunableLinear(128, 10)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.dropout(F.relu(self.bn1(self.fc1(x))))
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        x = self.dropout(F.relu(self.bn3(self.fc3(x))))
        return self.fc4(x)   # raw logits — CrossEntropyLoss expects logits

    # ── Sparsity helpers ──────────────────────────────────────────────────────

    def prunable_layers(self) -> list[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 regularisation on gate values = mean of sigmoid(gate_scores)
        across all PrunableLinear layers.

        Why L1 (mean) and not L2?
        ──────────────────────────
        • L1 gradient w.r.t. gate g:  λ · sigmoid'(g)   — constant magnitude
        • L2 gradient w.r.t. gate g:  2λg · sigmoid'(g) — shrinks to 0 as g→0

        L1 keeps pushing even when the gate is already tiny, eventually
        driving it to exactly 0 (true sparsity).  L2 would only shrink values
        toward 0 asymptotically — never reaching it.

        Using mean (instead of sum) makes λ scale-invariant: the same λ
        produces comparable sparsity regardless of network size.
        """
        all_gates = [
            torch.sigmoid(layer.gate_scores).reshape(-1)
            for layer in self.prunable_layers()
        ]
        return torch.cat(all_gates).mean()

    def network_sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of all weight connections effectively pruned (gate < threshold)."""
        pruned, total = 0, 0
        for layer in self.prunable_layers():
            p, t = layer.sparsity_count(threshold)
            pruned += p
            total  += t
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> torch.Tensor:
        """Flat tensor of all gate values across every prunable layer."""
        return torch.cat([
            layer.gate_values().reshape(-1)
            for layer in self.prunable_layers()
        ])


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Data Loading — CIFAR-10
# ─────────────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(
    data_dir: str  = "./data",
    batch_size: int = 256,
) -> tuple[DataLoader, DataLoader]:
    """
    Download CIFAR-10 via torchvision and return (train_loader, test_loader).

    Normalisation uses the standard CIFAR-10 per-channel mean / std so the
    network receives zero-centred, unit-variance inputs.
    Augmentation (horizontal flip + random crop) is applied to the training
    split only to improve generalisation.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    print("[Data] Downloading / loading CIFAR-10 …")
    train_ds = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_tf
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_tf
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model:     SelfPruningNet,
    loader:    DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    lam:       float,
    device:    torch.device,
) -> tuple[float, float, float]:
    """
    One full pass over the training set.

    Total Loss = CrossEntropyLoss + λ × SparsityLoss

    Returns: (avg_total_loss, avg_cls_loss, avg_sparsity_loss)
    """
    model.train()
    total_sum = cls_sum = spar_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits     = model(images)
        cls_loss   = criterion(logits, labels)
        spar_loss  = model.sparsity_loss()
        total_loss = cls_loss + lam * spar_loss

        # Backprop: gradients flow through weights AND gate_scores
        total_loss.backward()
        optimizer.step()

        n = len(loader)
        total_sum += total_loss.item() / n
        cls_sum   += cls_loss.item()   / n
        spar_sum  += spar_loss.item()  / n

    return total_sum, cls_sum, spar_sum


@torch.no_grad()
def evaluate(
    model:  SelfPruningNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Top-1 accuracy on the given data loader."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Full Experiment for One λ Value
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(
    lam:          float,
    train_loader: DataLoader,
    test_loader:  DataLoader,
    device:       torch.device,
    epochs:       int   = 30,
    lr:           float = 1e-3,
    weight_decay: float = 1e-4,
) -> dict:
    """Train a fresh SelfPruningNet for a given λ; return results dict."""
    print(f"\n{'='*62}")
    print(f"  λ = {lam}  |  epochs = {epochs}  |  lr = {lr}")
    print(f"{'='*62}")

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Cosine annealing for smooth learning rate decay over training
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    history = dict(total_loss=[], cls_loss=[], spar_loss=[], test_acc=[])

    for epoch in range(1, epochs + 1):
        t, c, s = train_one_epoch(
            model, train_loader, optimizer, criterion, lam, device
        )
        acc  = evaluate(model, test_loader, device)
        spar = model.network_sparsity()
        scheduler.step()

        history["total_loss"].append(t)
        history["cls_loss"].append(c)
        history["spar_loss"].append(s)
        history["test_acc"].append(acc)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{epochs}  "
                f"TotalLoss={t:.4f}  CLoss={c:.4f}  "
                f"SLoss={s:.4f}  Acc={acc*100:.2f}%  "
                f"Sparsity={spar*100:.2f}%"
            )

    final_acc  = evaluate(model, test_loader, device)
    final_spar = model.network_sparsity()

    print(f"\n  ✓  Final Test Accuracy : {final_acc*100:.2f}%")
    print(f"  ✓  Final Sparsity      : {final_spar*100:.2f}%")

    return {
        "lam":        lam,
        "model":      model,
        "history":    history,
        "final_acc":  final_acc,
        "final_spar": final_spar,
        "gate_values": model.all_gate_values().numpy(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(results: list[dict], out_dir: Path) -> Path:
    """
    Gate value histograms for all λ values.

    A successful pruning run shows:
      • A sharp spike near 0   → pruned (dead) connections
      • A cluster near 1       → retained (active) connections
      • Very little in between → the network makes near-binary decisions
    """
    n    = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]

    palette = ["#e63946", "#457b9d", "#2a9d8f"]
    thresh  = 1e-2

    for ax, res, color in zip(axes, results, palette):
        gates = res["gate_values"]
        ax.hist(gates, bins=80, color=color, edgecolor="none", alpha=0.85)
        ax.axvline(x=thresh, color="black", linestyle="--", linewidth=1.0,
                   label=f"Prune threshold ({thresh})")
        ax.set_title(
            f"λ = {res['lam']}\n"
            f"Acc = {res['final_acc']*100:.1f}%   "
            f"Sparsity = {res['final_spar']*100:.1f}%",
            fontsize=11,
        )
        ax.set_xlabel("Gate Value  sigmoid(gate_score)", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Distribution of Gate Values After Training\n"
        "(spike at 0 = pruned weights  ·  cluster near 1 = active weights)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    path = out_dir / "gate_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] {path}")
    return path


def plot_training_curves(results: list[dict], out_dir: Path) -> Path:
    """Test accuracy over epochs for each λ value."""
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = ["#e63946", "#457b9d", "#2a9d8f"]

    for res, color in zip(results, palette):
        pct = [a * 100 for a in res["history"]["test_acc"]]
        ax.plot(range(1, len(pct) + 1), pct,
                label=f"λ = {res['lam']}", color=color, linewidth=2.0)

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("Test Accuracy vs Epoch  ·  Self-Pruning Network on CIFAR-10",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / "training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] {path}")
    return path


def plot_sparsity_vs_accuracy(results: list[dict], out_dir: Path) -> Path:
    """Scatter: sparsity level vs test accuracy — shows the trade-off clearly."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    palette = ["#e63946", "#457b9d", "#2a9d8f"]

    for res, color in zip(results, palette):
        ax.scatter(
            res["final_spar"] * 100,
            res["final_acc"]  * 100,
            color=color, s=120, zorder=5,
            label=f"λ = {res['lam']}",
        )
        ax.annotate(
            f"  λ={res['lam']}",
            (res["final_spar"] * 100, res["final_acc"] * 100),
            fontsize=9,
        )

    ax.set_xlabel("Sparsity Level (%)", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("Sparsity–Accuracy Trade-off  ·  CIFAR-10",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = out_dir / "sparsity_vs_accuracy.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Markdown Report
# ─────────────────────────────────────────────────────────────────────────────

REPORT_MD = """\
# Self-Pruning Neural Network — Results Report

> **Author:** Harsha Vardhan Reddy Neela | [GitHub](https://github.com/HARSHA719)
> **Dataset:** CIFAR-10 | **Framework:** PyTorch

---

## Why Does an L1 Penalty on Sigmoid Gates Encourage Sparsity?

When we augment the loss with **λ · mean(sigmoid(gate\_scores))**, the optimiser
must balance two competing objectives:

1. **Classification loss** — wants gates open (≈ 1) so the network can use
   all its weights for accurate predictions.
2. **Sparsity loss** — wants gates closed (≈ 0) to minimise the L1 penalty.

The reason **L1** (not L2) produces _exactly zero_ values:

| Penalty type | Gradient w.r.t. gate `g` | Behaviour as `g → 0` |
|:---:|:---:|:---:|
| **L1**: `λ · g` | constant `λ · sigmoid′(g_score)` | **Keeps pushing — reaches exactly 0** |
| **L2**: `λ · g²` | `2λg · sigmoid′(g_score) → 0` | Gradient vanishes — never truly 0 |

The L1 gradient has **constant magnitude** regardless of how small the gate
gets (this is the classic "lasso effect" from statistics). The gate continues
to be pushed toward zero even when it's already tiny, eventually hitting it.
L2 would only asymptotically approach zero — never achieving true sparsity.

Additionally, once a gate reaches near-zero, the sigmoid saturates there
(sigmoid′ ≈ 0 at the extremes), locking in the pruning decision.

Using **mean** instead of **sum** for the sparsity loss keeps λ
scale-invariant — the same λ produces comparable sparsity regardless of
how many parameters the network has.

---

## Results Table

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
{rows}

---

## Analysis of the λ Trade-off

**Low λ** — The sparsity penalty is weak. The network retains most of its
connections, achieving the highest accuracy but with a mostly dense weight
matrix. Gate values cluster broadly around 0.5 and shift only slightly toward
the extremes.

**Medium λ** — Balanced trade-off. A significant fraction of gates collapse
to near-zero while the most important connections remain open. Accuracy drops
slightly but sparsity rises substantially — typically the sweet spot for
deploying a compressed model.

**High λ** — The sparsity penalty dominates. The network is heavily pruned;
most gates are driven to zero and only the strongest connections survive.
Accuracy decreases more noticeably because the network is too constrained to
retain sufficient information for classification.

The relationship is: **↑ λ → ↑ Sparsity, ↓ Accuracy** (diminishing returns
on accuracy drop once the network reaches very high sparsity).

---

## Gate Distribution

See `outputs/gate_distribution.png`.

A **successful** pruning result shows:
- A **sharp spike at 0** — pruned (effectively removed) connections
- A **secondary cluster near 1** — retained, active connections
- Very few values in between — near-binary gating behaviour

---

## Sparsity vs Accuracy Plot

See `outputs/sparsity_vs_accuracy.png` for a direct scatter comparison of the
accuracy cost vs compression benefit across all three λ values.

---

_Generated automatically by `self_pruning_nn.py`_
"""


def generate_report(results: list[dict], out_dir: Path) -> Path:
    rows = "\n".join(
        f"| {r['lam']} | {r['final_acc']*100:.2f} | {r['final_spar']*100:.2f} |"
        for r in results
    )
    text = REPORT_MD.format(rows=rows)
    path = out_dir / "report.md"
    path.write_text(text, encoding="utf-8")
    print(f"[Report] {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network on CIFAR-10 (Tredence Case Study)"
    )
    parser.add_argument(
        "--lambdas", nargs="+", type=float, default=[1e-4, 1e-3, 5e-3],
        help="Sparsity regularisation coefficients to sweep (default: 1e-4 1e-3 5e-3)",
    )
    parser.add_argument("--epochs",   type=int,   default=30,
                        help="Training epochs per lambda (default: 30)")
    parser.add_argument("--batch",    type=int,   default=256,
                        help="Mini-batch size (default: 256)")
    parser.add_argument("--lr",       type=float, default=1e-3,
                        help="Adam learning rate (default: 1e-3)")
    parser.add_argument("--data_dir", type=str,   default="./data")
    parser.add_argument("--out_dir",  type=str,   default="./outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"λ values   : {args.lambdas}")
    print(f"Epochs     : {args.epochs}  |  Batch: {args.batch}  |  LR: {args.lr}")

    train_loader, test_loader = get_cifar10_loaders(args.data_dir, args.batch)

    all_results = []
    for lam in args.lambdas:
        res = run_experiment(
            lam=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
        )
        all_results.append(res)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("  FINAL RESULTS SUMMARY")
    print(f"{'='*62}")
    print(f"  {'Lambda':<12} {'Test Acc (%)':>14} {'Sparsity (%)':>14}")
    print("  " + "─" * 42)
    for r in all_results:
        print(
            f"  {r['lam']:<12} "
            f"{r['final_acc']*100:>13.2f}%"
            f"{r['final_spar']*100:>13.2f}%"
        )
    print(f"{'='*62}\n")

    # ── Outputs ───────────────────────────────────────────────────────────────
    plot_gate_distribution(all_results, out_dir)
    plot_training_curves(all_results, out_dir)
    plot_sparsity_vs_accuracy(all_results, out_dir)
    generate_report(all_results, out_dir)

    # Save numeric summary as JSON
    summary = [
        {
            "lambda":       r["lam"],
            "test_acc_pct": round(r["final_acc"]  * 100, 3),
            "sparsity_pct": round(r["final_spar"] * 100, 3),
        }
        for r in all_results
    ]
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAll outputs written to: {out_dir}/")


if __name__ == "__main__":
    main()
