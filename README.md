# PyTorch Autograd Basics

Gradient descent from scratch using PyTorch's automatic differentiation (`autograd`). The notebook updates weights manually, with no optimizer and no `nn.Module`, so you can see exactly what happens in each training step.

## What's Inside

The notebook `autograd.ipynb` has two examples, both fitting a single weight `w` in the model `y_pred = w * x`.

### 1. Single-sample fit

| Setting | Value |
|---|---|
| Input `x` | `2.0` |
| Target `y_true` | `10.0` |
| Initial weight `w` | `3.0` |
| Learning rate | `0.1` |
| Iterations | `11` |
| Loss | `(y_pred - y_true)²` |

The weight converges to **5.0**, since `5 × 2 = 10`. The first gradient is `2 · x · (w·x − y) = 2 · 2 · (6 − 10) = -16`, which matches the notebook output.

### 2. Batch fit with Mean Squared Error

| Setting | Value |
|---|---|
| Inputs `x` | `[1, 2, 3, 4]` |
| Targets `y_true` | `[2, 4, 6, 8]` |
| Initial weight `w` | `0.0` |
| Learning rate | `0.1` |
| Epochs | `26` |
| Loss | `mean((y_pred - y_true)²)` |

The weight converges to **2.0**, since the data follows `y = 2x`.

Here the weight overshoots and oscillates around the target (0 → 3 → 1.5 → 2.25 → 1.875 → ...). The Hessian of the loss is `2 · mean(x²) = 15`, so each step multiplies the error by `1 − 0.1 · 15 = -0.5`. The sign flips every step while the magnitude halves. A smaller learning rate such as `0.01` would converge smoothly without oscillating.

## Concepts Covered

- Creating tensors with `requires_grad=True`
- Forward propagation
- Computing loss (squared error and MSE)
- Backpropagation with `loss.backward()`
- Reading gradients from `w.grad`
- Manual weight updates inside `torch.no_grad()`
- Resetting gradients with `w.grad.zero_()` (PyTorch accumulates gradients by default)

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/pytorch-autograd-basics.git
cd pytorch-autograd-basics
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter lab
```

Open `autograd.ipynb` and run the cells from top to bottom.

## Sample Output

```
Iteration: 1
Weight: 3.0
Loss: 16.0
Gradient: -16.0
----------------
Iteration: 2
Weight: 4.599999904632568
Loss: 0.6400002837181091
Gradient: -3.200000762939453
----------------
...
Iteration: 11
Weight: 5.0
Loss: 0.0
Gradient: 0.0
```

## Project Structure

```
pytorch-autograd-basics/
├── autograd.ipynb      # Gradient descent examples
├── requirements.txt    # Python dependencies
└── README.md
```

## Things to Try

- Change the learning rate and watch how convergence changes (try `0.01`, `0.2`, `0.5`)
- Remove `w.grad.zero_()` and see how accumulated gradients break training
- Add a bias term `b` so the model becomes `y = w*x + b`
- Replace the manual update with `torch.optim.SGD`

## License

This project is licensed under the MIT License. Feel free to use it for learning.
