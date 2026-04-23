# Self-Pruning Neural Network

This project implements a neural network that learns to prune its own weights during training.

Instead of removing weights after training, each weight is associated with a learnable gate. During training, the model learns which connections are important and suppresses the rest.

## Key Idea

Each weight is modified as:

W' = W * sigmoid(G)

where G is a learnable gate parameter.

## How it works

- Gates are trained along with weights
- A sparsity loss (L1 on gates) encourages pruning
- Increasing lambda increases sparsity but reduces accuracy

## Results

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 0.001  | ~55%    | Low      |
| 0.01   | ~55%    | Medium   |
| 0.1    | ~50%    | High     |
| 1      | ~49%    | Very High |

## Run

```bash
python train.py