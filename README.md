# Self-Pruning Neural Network (CIFAR-10)

## 📌 Overview
This project implements a **self-pruning neural network** where the model learns to remove unnecessary weights during training using a gating mechanism.

Instead of pruning after training, the network **dynamically prunes itself** using learnable gate parameters.

---

## ⚙️ Key Idea

Each weight in the network has a corresponding **gate value**:

- Gate = sigmoid(gate_score)
- Effective weight = weight × gate

If gate → 0 → weight is removed (pruned)

---

## 🧠 Model Architecture

Fully Connected Network:
- Input: 32×32×3 (CIFAR-10)
- FC1: 3072 → 512
- FC2: 512 → 256
- FC3: 256 → 10

Each layer is implemented using a **custom PrunableLinear layer**.

---

## 🔧 Custom Layer

### PrunableLinear
- Contains:
  - weight
  - bias
  - gate_scores (learnable)
- Forward pass:
```python
gates = sigmoid(gate_scores)
pruned_weights = weight * gates
