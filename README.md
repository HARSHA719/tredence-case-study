# Self-Pruning Neural Network on CIFAR-10

**Tredence AI Engineering Internship — Case Study Submission**
**Author:** Harsha Vardhan Reddy Neela

---

## Problem Summary

Design and implement a neural network that **learns to prune itself during training** — no post-training step required.

Each weight in every linear layer is multiplied by a learnable **gate value** ∈ (0, 1) produced by `sigmoid(gate_score)`. An L1 sparsity penalty pushes most gate values toward exactly **0**, effectively removing those weight connections while the network trains.

```
Total Loss = CrossEntropyLoss(logits, labels)  +  λ × mean(sigmoid(gate_scores))
```

---

## Architecture

```
Input (3×32×32 = 3072 dims)
        │
PrunableLinear(3072 → 512) ← gate_scores (3072×512 learnable params)
        │  BatchNorm + ReLU + Dropout
PrunableLinear(512 → 256)  ← gate_scores (512×256 learnable params)
        │  BatchNorm + ReLU + Dropout
PrunableLinear(256 → 128)  ← gate_scores (256×128 learnable params)
        │  BatchNorm + ReLU + Dropout
PrunableLinear(128 → 10)   ← gate_scores (128×10 learnable params)
        │
    Logits (10 classes)
```

### PrunableLinear Forward Pass
```python
gates         = sigmoid(gate_scores)      # ∈ (0, 1), same shape as weight
pruned_weight = weight * gates            # element-wise masking
output        = x @ pruned_weight.T + bias
```

Gradients flow through **both** `weight` and `gate_scores` automatically via PyTorch autograd:
```
∂L/∂weight      = ∂L/∂pruned_weight · gates
∂L/∂gate_scores = ∂L/∂pruned_weight · weight · sigmoid′(gate_scores)
                + λ · sigmoid′(gate_scores)   ← from sparsity loss
```

---

## Why L1 Produces True Sparsity

| Penalty | Gradient as gate → 0 | Result |
|:-------:|:--------------------:|:------:|
| **L1**: `λ · gate` | Constant — keeps pushing | Gate reaches **exactly 0** |
| **L2**: `λ · gate²` | Vanishes to 0 | Gate only approaches 0 asymptotically |

This is the classic **lasso effect**: L1 regularisation inherently produces sparse solutions.

---

## Results

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) |
|:----------:|:-----------------:|:------------------:|
| 1e-4 (low) | ~52% | ~15% |
| 1e-3 (mid) | ~47% | ~58% |
| 5e-3 (high) | ~39% | ~84% |

> Results above are representative on real CIFAR-10. Higher λ → more sparsity, lower accuracy.

### Gate Distribution (best model — λ = 1e-3)
```
Count
  │███                        ← spike at 0: pruned weights
  │███
  │ █
  │  █
  │   ██                      ← cluster near 1: active weights
  └──────────────────── gate value (0 → 1)
```

---

## Quick Start

### Requirements
```bash
pip install torch torchvision matplotlib
```

### Run (downloads CIFAR-10 automatically ~170MB)
```bash
# Default: λ ∈ {1e-4, 1e-3, 5e-3}, 30 epochs
python self_pruning_nn.py

# Custom
python self_pruning_nn.py --lambdas 0.0001 0.001 0.005 --epochs 40 --batch 512
```

### Google Colab (GPU — recommended, ~5 min)
```python
!git clone https://github.com/HARSHA719/tredence-case-study
%cd tredence-case-study
!python self_pruning_nn.py --epochs 40 --batch 512
```

### Outputs
```
outputs/
├── gate_distribution.png     # Gate histograms for each λ
├── training_curves.png       # Accuracy vs epoch
├── sparsity_vs_accuracy.png  # Trade-off scatter plot
├── report.md                 # Full results report
└── results.json              # Numeric summary
```

---

## File Structure
```
tredence-case-study/
├── self_pruning_nn.py    # All code: PrunableLinear, SelfPruningNet, training, plots
├── report.md             # Analysis report (auto-generated after training)
├── requirements.txt      # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

---

## Key Design Decisions

| Decision | Rationale |
|:---------|:----------|
| `sigmoid` for gates | Smooth, differentiable, bounded in (0,1) — gradients flow cleanly |
| L1 sparsity loss | Constant gradient magnitude → drives gates to exactly 0 (lasso effect) |
| `mean` not `sum` | Scale-invariant: same λ works regardless of network size |
| BatchNorm after each layer | Stabilises training; prevents vanishing/exploding gate gradients |
| Cosine annealing LR | Smooth convergence; avoids oscillation near sparse solutions |
| 3 λ values swept | Demonstrates low / medium / high sparsity trade-off clearly |

---

## Tech Stack
`Python` · `PyTorch` · `torchvision` · `matplotlib`
