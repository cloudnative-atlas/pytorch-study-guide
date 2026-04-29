# The Complete PyTorch Learning Guide
## Section 2: Autograd — How PyTorch Learns

---

# SECTION 2: Autograd — Automatic Differentiation

If Section 1 taught you the building blocks (tensors and operations), Section 2 teaches you the engine that makes those building blocks learn. Autograd is PyTorch's automatic differentiation system. It is the single most important subsystem in PyTorch, because without it, a neural network is just a fancy calculator — it can compute outputs, but it cannot improve. Autograd is what turns a static computation into a learning machine.

This section will take you from "I have heard the word gradient" to "I can trace exactly what happens when I call loss.backward() and why every weight in my model updates correctly."

---

## 2.1 The Big Picture — Why Autograd Exists

### 2.1.1 The Fundamental Problem of Learning

Imagine you have a neural network that takes an image and predicts whether it is a cat or a dog. On its very first attempt, the network's weights are random, so its predictions are garbage — roughly 50/50 guesses. You compute a **loss** — a single number that measures how wrong the predictions are. The loss is high because the model is terrible.

Now you face the fundamental question of learning: **which weights should you adjust, and by how much, to make the loss go down?**

The network might have millions of weights. You cannot try every possible adjustment — that would take longer than the age of the universe. You need a systematic way to compute, for each weight, "if I increase this weight by a tiny amount, does the loss go up or down, and by how much?"

That "how much the loss changes when a weight changes" is the **gradient** of the loss with respect to that weight. And computing gradients for every single weight simultaneously is exactly what autograd does.

### 2.1.2 What Autograd Does in One Sentence

Autograd records every mathematical operation you perform on tensors during the forward pass, and then uses that recording to compute the gradient of the final result (the loss) with respect to every tensor that requested gradient tracking — all in a single call to `.backward()`.

### 2.1.3 The Learning Cycle

The entire training process of a neural network repeats these steps thousands or millions of times:

**Step 1 — Forward Pass**: Feed input data through the model. Autograd silently records every operation (additions, multiplications, activations, etc.) in a structure called the **computation graph**.

**Step 2 — Compute Loss**: Compare the model's output to the correct answer using a loss function. The result is a single scalar tensor (the loss).

**Step 3 — Backward Pass**: Call `loss.backward()`. Autograd walks backward through the computation graph, applying the chain rule at each step to compute the gradient of the loss with respect to every weight. These gradients are stored in each weight tensor's `.grad` attribute.

**Step 4 — Weight Update**: The optimizer reads each weight's `.grad` and adjusts the weight in the direction that reduces the loss. The simplest update rule is: `weight = weight - learning_rate * weight.grad`.

**Step 5 — Zero Gradients**: Clear the `.grad` attributes so they do not accumulate across iterations.

Then repeat from Step 1 with the next batch of data.

Let us see this entire cycle in code before diving into the details.

```python
import torch
import torch.nn as nn

# A tiny model: one linear layer (2 inputs -> 1 output)
model = nn.Linear(2, 1)

# A tiny dataset: 4 samples
inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
targets = torch.tensor([[3.0], [7.0], [11.0], [15.0]])

# Loss function and optimizer
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# ONE training iteration:
predictions = model(inputs)             # Step 1: Forward pass (graph is built)
loss = loss_fn(predictions, targets)    # Step 2: Compute loss
loss.backward()                         # Step 3: Backward pass (gradients computed)
optimizer.step()                        # Step 4: Update weights using gradients
optimizer.zero_grad()                   # Step 5: Clear gradients for next iteration

print(f"Loss: {loss.item():.4f}")
for name, param in model.named_parameters():
    print(f"  {name}: value={param.data.flatten().tolist()}, grad={param.grad.flatten().tolist()}")
```

Every single thing in this code — `model(inputs)`, `loss_fn(...)`, `.backward()`, `optimizer.step()`, `optimizer.zero_grad()` — will be explained in full detail in this section and Section 4. For now, just see the shape of the cycle.

---

## 2.2 The Computation Graph — Autograd's Hidden Data Structure

### 2.2.1 What Is a Computation Graph?

When you write code like `y = a * b + c`, Python sees three separate operations: multiply `a` and `b` to get a temporary result, then add `c` to get `y`. A **computation graph** is a data structure that records these operations and their connections. Each operation is a **node** in the graph, and the data (tensors) flowing between operations are the **edges**.

PyTorch builds this graph dynamically as your code runs. Every time you perform an operation on a tensor that has `requires_grad=True`, PyTorch secretly records what operation was performed, what the inputs were, and what the output was. This recording is what makes `.backward()` possible — autograd walks backward through this recording to compute gradients.

### 2.2.2 Visualizing a Simple Computation Graph

Let us trace the graph for a simple computation and see exactly what PyTorch records.

```python
import torch

# Create "leaf" tensors with gradient tracking enabled
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)

# Perform operations — PyTorch builds the graph as we go
c = a * b       # Operation 1: multiplication
d = c + a       # Operation 2: addition
e = d ** 2      # Operation 3: squaring

# The computation graph looks like this:
#
#   a (leaf)  b (leaf)
#     \       /
#      * (mul)
#       |
#       c         a (reused)
#        \       /
#         + (add)
#           |
#           d
#           |
#         ** 2 (pow)
#           |
#           e  (the final output)

# Every intermediate tensor remembers which operation created it:
print(f"c was created by: {c.grad_fn}")    # MulBackward0
print(f"d was created by: {d.grad_fn}")    # AddBackward0
print(f"e was created by: {e.grad_fn}")    # PowBackward0
print(f"a.grad_fn = {a.grad_fn}")          # None (leaf tensor — not created by an operation)
print(f"b.grad_fn = {b.grad_fn}")          # None (leaf tensor)
```

The `grad_fn` attribute is the key to understanding the graph. Every tensor that was created by an operation (not directly by the user) has a `grad_fn` that points to the operation that created it. That operation in turn points to its input tensors, which have their own `grad_fn` values (or `None` if they are leaf tensors). This chain of `grad_fn` pointers IS the computation graph.

**Leaf tensors** are tensors that you create directly (with `torch.tensor()`, `torch.randn()`, etc.). They are the starting points of the graph. They have `grad_fn=None` because no operation created them. Model parameters (weights and biases) are leaf tensors.

**Non-leaf tensors** are tensors created by operations (like `c = a * b`). They have a `grad_fn` that records which operation created them.

### 2.2.3 Dynamic Graphs — Define-by-Run

PyTorch builds the computation graph dynamically, during execution. This is called **define-by-run** (or **eager execution**). Every time you run the forward pass, a new graph is built from scratch. This means you can use standard Python control flow (if/else, for loops, recursion) inside your model, and the graph will correctly reflect whichever path the code took during that particular execution.

```python
import torch

def dynamic_computation(x, use_square=True):
    """This function creates a DIFFERENT graph depending on use_square."""
    if use_square:
        return x ** 2          # Graph has a PowBackward node
    else:
        return x * 3 + 1      # Graph has MulBackward and AddBackward nodes

x = torch.tensor(4.0, requires_grad=True)

# Run 1: takes the squaring path
y1 = dynamic_computation(x, use_square=True)
y1.backward()
print(f"Path 1 (x²): dy/dx = {x.grad}")     # 2*x = 8.0

x.grad = None  # Clear gradient for next computation

# Run 2: takes the linear path
y2 = dynamic_computation(x, use_square=False)
y2.backward()
print(f"Path 2 (3x+1): dy/dx = {x.grad}")   # 3.0
```

This dynamic nature is one of PyTorch's biggest advantages. In TensorFlow 1.x, you had to define the graph first (including all possible branches) and then run it — making debugging and dynamic architectures much harder. PyTorch's approach means your code IS your graph, and you can debug it with standard Python tools like `print()` and `pdb`.

---

## 2.3 requires_grad — Telling PyTorch What to Track

### 2.3.1 The requires_grad Flag

Not every tensor needs gradient tracking. Input data, labels, and intermediate constants do not need gradients — only the model's learnable parameters do. The `requires_grad` flag tells PyTorch which tensors to track.

When `requires_grad=True` on a tensor, PyTorch records every operation performed on it. When `requires_grad=False` (the default), PyTorch skips the recording for efficiency.

```python
import torch

# By default, requires_grad is False
data = torch.tensor([1.0, 2.0, 3.0])
print(f"data.requires_grad = {data.requires_grad}")   # False

# For model weights, you set requires_grad=True
weight = torch.tensor([0.5, -0.3, 0.8], requires_grad=True)
print(f"weight.requires_grad = {weight.requires_grad}")  # True

# Any operation involving a requires_grad=True tensor produces
# a result that ALSO tracks gradients (it's "contagious")
output = data * weight   # data (no grad) * weight (grad) -> output (grad)
print(f"output.requires_grad = {output.requires_grad}")  # True!
print(f"output.grad_fn = {output.grad_fn}")              # MulBackward0
```

### 2.3.2 The Contagion Rule

If any input to an operation has `requires_grad=True`, the output will also have `requires_grad=True` (and will have a `grad_fn`). This is how gradient tracking propagates through the computation graph. Even though your input data does not require gradients, the outputs of layers do, because the layer's weights require gradients.

```python
import torch

x = torch.tensor([1.0, 2.0])                          # requires_grad=False
w = torch.tensor([0.5, 0.3], requires_grad=True)      # requires_grad=True

# Even though x has no grad, the result tracks gradients because w does
y = x * w + 1
print(f"x.requires_grad = {x.requires_grad}")          # False
print(f"w.requires_grad = {w.requires_grad}")          # True
print(f"y.requires_grad = {y.requires_grad}")          # True (inherited from w)
```

### 2.3.3 How nn.Module Handles requires_grad

When you create a PyTorch model using `nn.Module`, all the layer parameters (weights and biases) automatically have `requires_grad=True`. You never need to set it manually. The `nn.Parameter` class (which wraps a tensor as a learnable parameter) sets `requires_grad=True` in its constructor.

```python
import torch
import torch.nn as nn

layer = nn.Linear(5, 3)   # 5 inputs, 3 outputs

# All parameters automatically require gradients
for name, param in layer.named_parameters():
    print(f"{name}: shape={param.shape}, requires_grad={param.requires_grad}")
# weight: shape=torch.Size([3, 5]), requires_grad=True
# bias:   shape=torch.Size([3]),    requires_grad=True
```

### 2.3.4 Enabling and Disabling requires_grad

You can toggle gradient tracking on and off. This is useful for transfer learning (freezing pre-trained layers) and for fine-tuning (unfreezing specific layers).

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 5)

# Freeze all parameters (stop tracking gradients)
for param in model.parameters():
    param.requires_grad = False

# Now no gradients will be computed for this layer's weights
# This is how you freeze layers in transfer learning

# Unfreeze (enable gradient tracking again)
for param in model.parameters():
    param.requires_grad = True
```

---

## 2.4 The Backward Pass — Computing Gradients

### 2.4.1 How .backward() Works

When you call `.backward()` on a scalar tensor (a tensor with a single element), PyTorch walks backward through the computation graph, computing the gradient of that scalar with respect to every leaf tensor that has `requires_grad=True`. The gradients are stored in each leaf tensor's `.grad` attribute.

Let us trace through a complete example, manually computing the gradients alongside PyTorch to verify they match.

```python
import torch

# Create leaf tensors
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

# Forward pass: z = x² + 3xy + y²
z = x**2 + 3*x*y + y**2

# Compute gradients
z.backward()

# What did autograd compute?
# z = x² + 3xy + y²
# ∂z/∂x = 2x + 3y  = 2(2) + 3(3) = 4 + 9 = 13
# ∂z/∂y = 3x + 2y  = 3(2) + 2(3) = 6 + 6 = 12

print(f"z = {z.item()}")
print(f"∂z/∂x = {x.grad.item()} (expected: {2*2 + 3*3})")   # 13.0
print(f"∂z/∂y = {y.grad.item()} (expected: {3*2 + 2*3})")   # 12.0
```

### 2.4.2 The Chain Rule in Action

For a deeper computation (multiple operations chained together), autograd applies the chain rule automatically. Let us trace through a multi-step computation.

```python
import torch

x = torch.tensor(2.0, requires_grad=True)

# Multi-step computation:
# Step 1: a = x + 3        (a = 5)
# Step 2: b = a * a         (b = 25, which is a²)
# Step 3: c = b * 2         (c = 50)

a = x + 3       # a = x + 3
b = a * a        # b = a² = (x+3)²
c = b * 2        # c = 2a² = 2(x+3)²

c.backward()

# Chain rule:
# dc/dx = dc/db * db/da * da/dx
# dc/db = 2
# db/da = 2a = 2(x+3) = 2(5) = 10
# da/dx = 1
# dc/dx = 2 * 10 * 1 = 20

print(f"x = {x.item()}")
print(f"c = {c.item()}")
print(f"dc/dx = {x.grad.item()} (expected: 20)")  # 20.0

# Verify numerically (finite difference approximation)
h = 1e-5
x_val = 2.0
numerical_grad = (2*(x_val+h+3)**2 - 2*(x_val-h+3)**2) / (2*h)
print(f"Numerical verification: {numerical_grad:.4f}")
```

### 2.4.3 Backward Only Works on Scalars

`.backward()` can only be called on a scalar tensor (a tensor with exactly one element). This makes sense intuitively — "the gradient of the loss with respect to each weight" only makes sense when the loss is a single number. If you have a vector output and want gradients, you must either reduce it to a scalar first (e.g., sum or mean) or pass a `gradient` argument specifying how to weight each element.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * 2 + 1    # y = [3.0, 5.0, 7.0] — a vector, not a scalar

# This would FAIL:
# y.backward()  # RuntimeError: grad can be implicitly created only for scalar outputs

# Solution 1: Reduce to scalar first (most common approach)
loss = y.sum()    # 3 + 5 + 7 = 15 (now a scalar)
loss.backward()
print(f"Gradients after y.sum().backward(): {x.grad}")  # tensor([2., 2., 2.])
# d(sum(2x+1))/dx = 2 for each element

# Solution 2: Pass a gradient vector (advanced — used in certain architectures)
x.grad = None  # Clear gradients
y = x * 2 + 1
y.backward(torch.ones_like(y))  # Equivalent to y.sum().backward()
print(f"Gradients with ones vector: {x.grad}")  # tensor([2., 2., 2.])
```

In practice, you will almost always call `.backward()` on a scalar loss value, so Solution 1 is what you will use 99% of the time.

### 2.4.4 What .grad Contains After backward()

After calling `.backward()`, each leaf tensor with `requires_grad=True` has its `.grad` attribute populated with the gradient of the output (the thing you called `.backward()` on) with respect to that tensor. The gradient has the same shape as the tensor itself.

```python
import torch
import torch.nn as nn

# A more realistic example with a full layer
torch.manual_seed(42)
layer = nn.Linear(3, 2)   # 3 inputs, 2 outputs

# A single input sample
x = torch.tensor([[1.0, 2.0, 3.0]])   # Shape: [1, 3]
target = torch.tensor([[0.5, -0.5]])   # Shape: [1, 2]

# Forward pass
output = layer(x)                       # Shape: [1, 2]
loss = ((output - target) ** 2).sum()   # MSE-like loss (scalar)

# Backward pass
loss.backward()

# Inspect gradients
print(f"Output: {output.data}")
print(f"Loss: {loss.item():.4f}")
print(f"\nWeight gradient shape: {layer.weight.grad.shape}")   # [2, 3]
print(f"Weight gradient:\n{layer.weight.grad}")
print(f"\nBias gradient shape: {layer.bias.grad.shape}")       # [2]
print(f"Bias gradient: {layer.bias.grad}")

# The gradient tells the optimizer: "to reduce the loss, adjust each weight
# in the OPPOSITE direction of its gradient, proportional to its magnitude."
```

---

## 2.5 Gradient Accumulation — A Critical Gotcha

### 2.5.1 The Problem: Gradients Accumulate by Default

This is one of the most important things to understand about PyTorch, and it catches nearly every beginner. When you call `.backward()`, PyTorch **adds** the new gradients to whatever is already in `.grad`. It does NOT replace the old gradients. If you forget to clear gradients between iterations, they accumulate, and your model receives increasingly wrong update signals.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)

# Iteration 1
y1 = x ** 2       # y = 9, dy/dx = 2x = 6
y1.backward()
print(f"After iteration 1: x.grad = {x.grad}")   # 6.0 ✓

# Iteration 2 (WITHOUT clearing gradients!)
y2 = x ** 2
y2.backward()
print(f"After iteration 2: x.grad = {x.grad}")   # 12.0 ✗ (should be 6.0!)
# The gradient from iteration 1 (6.0) was ADDED to the gradient from
# iteration 2 (6.0), giving 12.0. This is WRONG for most training scenarios.
```

### 2.5.2 The Fix: Zero Gradients Before Each Backward Pass

You must clear gradients at the start of each training iteration. There are three equivalent ways to do this.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)

# Method 1: Set .grad to None (recommended — most memory efficient)
x.grad = None

# Method 2: Call .zero_() on the grad tensor
y = x ** 2
y.backward()
x.grad.zero_()   # Only works if x.grad is not None (i.e., after at least one backward)

# Method 3: Use the optimizer (the standard approach in training loops)
# optimizer.zero_grad()  # Zeros gradients for ALL parameters the optimizer manages

# Correct training iteration:
x.grad = None                       # Clear
y = x ** 2                          # Forward
y.backward()                        # Backward
print(f"Correct grad: {x.grad}")    # 6.0 ✓
```

In a real training loop, you will always use `optimizer.zero_grad()` at the start of each iteration. This is why every training loop you see has the pattern:

```python
# The universal training loop pattern:
for batch in dataloader:
    optimizer.zero_grad()           # Step 0: Clear gradients
    output = model(batch.inputs)    # Step 1: Forward pass
    loss = criterion(output, batch.targets)  # Step 2: Compute loss
    loss.backward()                 # Step 3: Backward pass
    optimizer.step()                # Step 4: Update weights
```

### 2.5.3 When Gradient Accumulation Is Intentional

There is one scenario where you WANT gradients to accumulate: **gradient accumulation for effective batch size scaling**. If your GPU cannot fit a batch size of 64, you can process 4 mini-batches of 16, accumulate the gradients, and then update once — mathematically equivalent to a batch size of 64.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# Simulate: we want effective batch size 64, but can only fit 16 per step
accumulation_steps = 4  # 4 mini-batches of 16 = effective batch of 64

optimizer.zero_grad()  # Zero once at the beginning

for i in range(accumulation_steps):
    # Simulate a mini-batch
    inputs = torch.randn(16, 10)
    targets = torch.randn(16, 2)

    output = model(inputs)
    loss = loss_fn(output, targets) / accumulation_steps  # Scale loss!
    loss.backward()   # Gradients ACCUMULATE across these 4 calls

# After 4 accumulation steps, update once
optimizer.step()
optimizer.zero_grad()
print(f"Updated with accumulated gradients from {accumulation_steps} mini-batches")
```

The division by `accumulation_steps` is important — it ensures the accumulated gradient has the same magnitude as if you had processed the full batch at once.

---

## 2.6 Detaching and Stopping Gradient Flow

### 2.6.1 torch.no_grad() — The Evaluation Context Manager

During inference (making predictions on new data) and evaluation (checking model performance on a validation set), you do not need gradients. Computing and storing the computation graph wastes time and memory. The `torch.no_grad()` context manager tells PyTorch to skip all gradient tracking within its block.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 5)
x = torch.randn(32, 10)

# WITH gradient tracking (default — for training)
output_train = model(x)
print(f"Training output requires_grad: {output_train.requires_grad}")   # True
print(f"Training output grad_fn:       {output_train.grad_fn}")        # AddmmBackward0

# WITHOUT gradient tracking (for evaluation/inference)
with torch.no_grad():
    output_eval = model(x)
    print(f"Eval output requires_grad: {output_eval.requires_grad}")   # False
    print(f"Eval output grad_fn:       {output_eval.grad_fn}")        # None
```

The benefits of `torch.no_grad()` during evaluation are significant. It is faster (no graph construction overhead) and uses less memory (no intermediate tensors stored for backward). For large models, this can mean the difference between fitting a batch in GPU memory or running out.

You will use `torch.no_grad()` in every evaluation function:

```python
import torch

def evaluate(model, dataloader, criterion, device):
    model.eval()                        # Set model to evaluation mode (affects dropout, batchnorm)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():              # Disable gradient tracking
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    model.train()                       # Set back to training mode
    return total_loss / len(dataloader), correct / total
```

### 2.6.2 The @torch.no_grad() Decorator

You can also use `torch.no_grad()` as a decorator on entire functions. This is equivalent to wrapping the entire function body in a `with torch.no_grad():` block.

```python
import torch

@torch.no_grad()
def predict(model, inputs):
    """Make predictions without tracking gradients."""
    return model(inputs)

# This is equivalent to:
def predict_v2(model, inputs):
    with torch.no_grad():
        return model(inputs)
```

### 2.6.3 tensor.detach() — Cutting the Graph at a Point

While `torch.no_grad()` disables tracking for an entire block of code, `tensor.detach()` creates a new tensor that shares the same data but is disconnected from the computation graph. It is a surgical cut at a specific point in the graph.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2   # y is connected to x via the computation graph

# Detach y: create a new tensor with the same value but no graph connection
y_detached = y.detach()
print(f"y.requires_grad:          {y.requires_grad}")           # True
print(f"y_detached.requires_grad: {y_detached.requires_grad}")  # False
print(f"y_detached.grad_fn:       {y_detached.grad_fn}")        # None

# Use cases for detach():
# 1. Converting to NumPy (must be detached and on CPU)
# np_array = tensor.detach().cpu().numpy()

# 2. Using a model's output as a fixed target (e.g., in GANs)
# target = teacher_model(x).detach()  # Stop gradients flowing into teacher

# 3. Implementing "stop gradient" in architectures like SimCLR, BYOL
```

### 2.6.4 model.eval() vs torch.no_grad()

These are different things that are often used together but serve different purposes.

`model.eval()` changes the behavior of certain layers that act differently during training and evaluation. Specifically, `nn.Dropout` stops randomly zeroing elements (it passes everything through unchanged), and `nn.BatchNorm` uses running statistics instead of batch statistics. `model.eval()` does NOT disable gradient computation.

`torch.no_grad()` disables gradient computation (no graph is built, no memory for backward pass). It does NOT change layer behavior.

In evaluation, you use BOTH:

```python
model.eval()                # Change layer behavior (dropout off, batchnorm uses running stats)
with torch.no_grad():      # Disable gradient tracking (save time and memory)
    predictions = model(test_data)
model.train()               # Restore training behavior
```

---

## 2.7 Practical Example — Linear Regression from Scratch

Let us build a complete machine learning model from scratch using only raw tensors and autograd, with no `nn.Module`, no `nn.Linear`, no optimizer class — just tensors, gradients, and manual weight updates. This strips away all abstractions and shows exactly what is happening under the hood.

### 2.7.1 The Problem

We will fit a line `y = wx + b` to data points. The model has two learnable parameters: the weight `w` (the slope) and the bias `b` (the y-intercept). We will generate synthetic data from the true relationship `y = 3x + 7 + noise`, and the model should learn that `w ≈ 3` and `b ≈ 7`.

### 2.7.2 The Complete Implementation

```python
import torch

# ============================================================
# Step 1: Generate synthetic data
# ============================================================
torch.manual_seed(42)

true_w = 3.0
true_b = 7.0
n_samples = 100

# X: 100 random values between 0 and 10
X = torch.rand(n_samples, 1) * 10
# Y: the true relationship plus Gaussian noise
Y = true_w * X + true_b + torch.randn(n_samples, 1) * 1.5

print(f"Data: X shape={X.shape}, Y shape={Y.shape}")
print(f"True parameters: w={true_w}, b={true_b}")
print()

# ============================================================
# Step 2: Initialize learnable parameters
# ============================================================
# These are the model's "weights" — the values it will learn.
# We initialize them randomly and tell PyTorch to track gradients.
w = torch.randn(1, requires_grad=True)   # Start with random slope
b = torch.zeros(1, requires_grad=True)   # Start with zero intercept

print(f"Initial parameters: w={w.item():.4f}, b={b.item():.4f}")
print()

# ============================================================
# Step 3: Define the forward pass and loss function
# ============================================================
def forward(X, w, b):
    """Compute predictions: y_hat = Xw + b"""
    return X * w + b

def mse_loss(predictions, targets):
    """Mean Squared Error: average of (prediction - target)²"""
    return ((predictions - targets) ** 2).mean()

# ============================================================
# Step 4: Training loop
# ============================================================
learning_rate = 0.01
n_epochs = 100

print("Training:")
for epoch in range(n_epochs):
    # --- Forward pass ---
    # Compute predictions using current w and b
    predictions = forward(X, w, b)

    # --- Compute loss ---
    loss = mse_loss(predictions, Y)

    # --- Backward pass ---
    # Compute gradients: d(loss)/dw and d(loss)/db
    loss.backward()

    # --- Update weights ---
    # We use torch.no_grad() because weight updates should NOT be
    # recorded in the computation graph (they are not part of the model).
    with torch.no_grad():
        w -= learning_rate * w.grad    # w = w - lr * d(loss)/dw
        b -= learning_rate * b.grad    # b = b - lr * d(loss)/db

    # --- Zero gradients ---
    # Critical! Without this, gradients accumulate across epochs.
    w.grad.zero_()
    b.grad.zero_()

    # --- Logging ---
    if (epoch + 1) % 20 == 0:
        print(f"  Epoch {epoch+1:3d}: loss={loss.item():.4f}, "
              f"w={w.item():.4f}, b={b.item():.4f}")

# ============================================================
# Step 5: Check results
# ============================================================
print(f"\nLearned: w={w.item():.4f} (true: {true_w}), "
      f"b={b.item():.4f} (true: {true_b})")
print(f"Final loss: {loss.item():.4f}")

# Make predictions with the learned model
test_x = torch.tensor([[5.0]])
test_pred = forward(test_x, w, b)
true_value = true_w * 5.0 + true_b
print(f"\nPrediction for x=5: {test_pred.item():.2f} (true: {true_value})")
```

### 2.7.3 What Happens at Each Step — In Detail

Let us trace exactly what autograd does during one epoch.

**Forward pass** (`predictions = X * w + b`): PyTorch builds a computation graph. The leaf tensors are `X` (no grad), `w` (grad), and `b` (grad). The graph records: multiply `X` by `w` (MulBackward), then add `b` (AddBackward). The result `predictions` has `requires_grad=True` because `w` and `b` do.

**Loss computation** (`loss = ((predictions - targets) ** 2).mean()`): More nodes are added to the graph: subtract targets (SubBackward), square (PowBackward), mean (MeanBackward). The result `loss` is a scalar with `requires_grad=True`.

**Backward pass** (`loss.backward()`): Autograd walks backward from `loss` through the graph, computing the chain of derivatives. It computes `d(loss)/d(predictions)`, then traces through the addition and multiplication to compute `d(loss)/dw` and `d(loss)/db`. These values are stored in `w.grad` and `b.grad`.

**Weight update** (`w -= lr * w.grad`): We adjust `w` in the direction that reduces the loss. Since the gradient points in the direction of steepest INCREASE, we subtract it to go DOWNHILL. The `torch.no_grad()` context prevents this arithmetic from being recorded in the graph (we do not want to differentiate the update step).

**Zero gradients** (`w.grad.zero_()`): We reset the gradient storage so the next epoch starts fresh.

### 2.7.4 Visualizing the Learning Process

```python
import torch

# Quick visualization of loss over training
torch.manual_seed(42)
X = torch.rand(100, 1) * 10
Y = 3.0 * X + 7.0 + torch.randn(100, 1) * 1.5

w = torch.randn(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

losses = []
w_history = []
b_history = []

for epoch in range(200):
    pred = X * w + b
    loss = ((pred - Y) ** 2).mean()
    loss.backward()

    with torch.no_grad():
        w -= 0.01 * w.grad
        b -= 0.01 * b.grad

    w.grad.zero_()
    b.grad.zero_()

    losses.append(loss.item())
    w_history.append(w.item())
    b_history.append(b.item())

# Print the trajectory
print("Epoch | Loss     | w      | b")
print("------|----------|--------|-------")
for i in [0, 10, 25, 50, 100, 199]:
    print(f"{i+1:5d} | {losses[i]:8.4f} | {w_history[i]:6.3f} | {b_history[i]:6.3f}")
```

---

## 2.8 Practical Example — Multi-Feature Regression with nn.Module

Now let us build the same kind of model but using PyTorch's `nn.Module` and `optim` — the standard way you will write models from now on. This shows how the raw autograd mechanics from Section 2.7 are wrapped in clean abstractions.

```python
import torch
import torch.nn as nn

# ============================================================
# Generate synthetic data: y = 2*x1 + 3*x2 - 1*x3 + 5 + noise
# ============================================================
torch.manual_seed(42)
n_samples = 200
true_weights = torch.tensor([2.0, 3.0, -1.0])
true_bias = 5.0

X = torch.randn(n_samples, 3)                    # 200 samples, 3 features
Y = X @ true_weights + true_bias + torch.randn(n_samples) * 0.5
Y = Y.unsqueeze(1)                                # [200] -> [200, 1]

print(f"X shape: {X.shape}, Y shape: {Y.shape}")
print(f"True weights: {true_weights.tolist()}, True bias: {true_bias}")
print()

# ============================================================
# Define the model
# ============================================================
model = nn.Linear(3, 1)     # 3 inputs -> 1 output

# Print initial (random) parameters
print("Initial parameters:")
print(f"  Weight: {model.weight.data.flatten().tolist()}")
print(f"  Bias:   {model.bias.data.item():.4f}")
print()

# ============================================================
# Setup loss function and optimizer
# ============================================================
criterion = nn.MSELoss()                             # Mean Squared Error
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)  # Stochastic Gradient Descent

# ============================================================
# Training loop
# ============================================================
print("Training:")
for epoch in range(200):
    # Forward pass
    predictions = model(X)                           # Calls model.forward(X)
    loss = criterion(predictions, Y)

    # Backward pass
    optimizer.zero_grad()                            # Zero gradients FIRST
    loss.backward()                                  # Compute gradients

    # Update weights
    optimizer.step()                                 # Apply gradients to weights

    if (epoch + 1) % 40 == 0:
        w = model.weight.data.flatten().tolist()
        b = model.bias.data.item()
        print(f"  Epoch {epoch+1}: loss={loss.item():.4f}, "
              f"w=[{w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}], b={b:.3f}")

# ============================================================
# Final results
# ============================================================
learned_w = model.weight.data.flatten().tolist()
learned_b = model.bias.data.item()
print(f"\nLearned:  w={[f'{x:.3f}' for x in learned_w]}, b={learned_b:.3f}")
print(f"True:     w={true_weights.tolist()}, b={true_bias}")
```

Notice how the training loop is nearly identical to the raw autograd version, but with cleaner abstractions: `model(X)` replaces the manual `X * w + b`, `criterion(...)` replaces the manual MSE computation, `optimizer.zero_grad()` replaces `w.grad.zero_()`, and `optimizer.step()` replaces the manual `w -= lr * w.grad`.

---

## 2.9 Understanding grad_fn and the Graph Structure

Every tensor created by an operation has a `grad_fn` attribute that records which operation created it. This is the backward function that autograd will call during `.backward()`. Understanding `grad_fn` helps you debug gradient issues and understand exactly what autograd is doing.

```python
import torch

x = torch.tensor(2.0, requires_grad=True)

a = x * 3           # grad_fn: MulBackward0
b = a + 2            # grad_fn: AddBackward0
c = b ** 2           # grad_fn: PowBackward0
d = torch.relu(c)    # grad_fn: ReluBackward0
e = d.sum()          # grad_fn: SumBackward0

print("=== Computation Graph (traced via grad_fn) ===")
print(f"x -> (no grad_fn, leaf tensor)")
print(f"a = x * 3     -> grad_fn: {a.grad_fn}")
print(f"b = a + 2     -> grad_fn: {b.grad_fn}")
print(f"c = b ** 2    -> grad_fn: {c.grad_fn}")
print(f"d = relu(c)   -> grad_fn: {d.grad_fn}")
print(f"e = d.sum()   -> grad_fn: {e.grad_fn}")
print()

# You can trace backwards through the graph:
print("=== Tracing backward from e ===")
node = e.grad_fn
while node is not None:
    print(f"  {type(node).__name__}")
    # Get the inputs to this node
    parents = node.next_functions
    if parents:
        # Follow the first input (for simplicity)
        node = parents[0][0]
    else:
        node = None
```

---

## 2.10 Common Autograd Pitfalls and Debugging

### 2.10.1 Pitfall: Using .item() or .numpy() Inside the Graph

If you convert a tensor to a Python number (`.item()`) or NumPy array (`.numpy()`) inside the forward pass, you break the computation graph at that point. Gradients cannot flow through Python numbers or NumPy arrays.

```python
import torch

x = torch.tensor(3.0, requires_grad=True)

# WRONG: extracting .item() breaks the graph
y_value = (x ** 2).item()     # y_value is a Python float, NOT a tensor
# You cannot call .backward() on a Python float

# RIGHT: keep everything as tensors until after .backward()
y = x ** 2                     # y is a tensor with grad_fn
y.backward()
print(f"Correct gradient: {x.grad}")  # 6.0
```

### 2.10.2 Pitfall: Modifying a Tensor In-Place After It Is in the Graph

In-place operations (like `tensor.add_(1)` or `tensor[0] = 5`) on tensors that are part of the computation graph can corrupt the graph and cause incorrect gradients or runtime errors.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * 2    # y is in the graph

# WRONG: modifying y in-place after it's in the graph
# y.add_(1)  # RuntimeError: a leaf Variable that requires grad
#            # is being used in an in-place operation

# RIGHT: use out-of-place operations
z = y + 1    # Creates a NEW tensor, doesn't modify y
```

### 2.10.3 Pitfall: Forgetting torch.no_grad() During Manual Weight Updates

When you manually update weights (as in the raw autograd example), you must use `torch.no_grad()`. Otherwise, the update itself gets recorded in the graph, which wastes memory and leads to errors on the next backward pass.

```python
import torch

w = torch.tensor(1.0, requires_grad=True)
y = w * 3
y.backward()

# WRONG: this records the update as part of the graph
# w = w - 0.1 * w.grad   # w is now a non-leaf tensor with grad_fn!

# RIGHT: use torch.no_grad()
with torch.no_grad():
    w -= 0.1 * w.grad     # In-place update, not tracked
w.grad.zero_()
```

### 2.10.4 Debugging Tool: Gradient Checking

If you suspect your gradients are wrong (e.g., after implementing a custom loss function), you can verify them numerically using finite differences. PyTorch provides `torch.autograd.gradcheck` for this.

```python
import torch

def my_function(x):
    """A custom computation."""
    return x ** 3 + 2 * x ** 2 - x + 5

x = torch.tensor(2.0, requires_grad=True)
y = my_function(x)
y.backward()
autograd_grad = x.grad.item()

# Numerical gradient check
h = 1e-5
numerical_grad = (my_function(torch.tensor(2.0 + h)).item() -
                  my_function(torch.tensor(2.0 - h)).item()) / (2 * h)

print(f"Autograd gradient:   {autograd_grad:.6f}")
print(f"Numerical gradient:  {numerical_grad:.6f}")
print(f"Difference:          {abs(autograd_grad - numerical_grad):.2e}")
# The difference should be very small (< 1e-5)
```

### 2.10.5 Debugging Tool: Printing the Gradient at Each Layer

During training, you can register hooks to print gradients as they flow backward through the network. This helps diagnose vanishing or exploding gradients.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(10, 50),
    nn.ReLU(),
    nn.Linear(50, 20),
    nn.ReLU(),
    nn.Linear(20, 1),
)

# Register hooks to print gradient norms at each layer
for name, layer in model.named_modules():
    if isinstance(layer, nn.Linear):
        layer.register_full_backward_hook(
            lambda module, grad_input, grad_output, name=name:
                print(f"  {name:15s} grad norm: {grad_output[0].norm():.4f}")
        )

# Run a forward and backward pass
x = torch.randn(8, 10)
y = model(x)
loss = y.sum()
print("Backward pass gradient norms:")
loss.backward()
```

---

## 2.11 Hands-On Code — Google Colab Cells

### Cell 1: Autograd Basics

```python
# ============================================================================
# CELL 1: Basic autograd — computing gradients
# ============================================================================
import torch

# Simple gradient computation
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1    # y = x² + 2x + 1

y.backward()

print("=== Simple Gradient ===")
print(f"x = {x.item()}")
print(f"y = x² + 2x + 1 = {y.item()}")
print(f"dy/dx = 2x + 2 = {x.grad.item()}")
print(f"Expected: {2 * x.item() + 2}")
print()

# Multi-variable gradient
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
z = a**2 * b + b**3
z.backward()

print("=== Multi-Variable Gradient ===")
print(f"z = a²b + b³")
print(f"∂z/∂a = 2ab = {a.grad.item()} (expected: {2*2*3})")
print(f"∂z/∂b = a² + 3b² = {b.grad.item()} (expected: {4 + 27})")
```

### Cell 2: The Computation Graph

```python
# ============================================================================
# CELL 2: Exploring the computation graph
# ============================================================================
import torch

x = torch.tensor(2.0, requires_grad=True)

# Build a multi-step computation
a = x * 3
b = a + 2
c = b ** 2
d = c.sin()

print("=== Computation Graph ===")
print(f"x (leaf)       grad_fn: {x.grad_fn}")
print(f"a = x * 3      grad_fn: {a.grad_fn}")
print(f"b = a + 2      grad_fn: {b.grad_fn}")
print(f"c = b ** 2     grad_fn: {c.grad_fn}")
print(f"d = sin(c)     grad_fn: {d.grad_fn}")
print()

# Check which tensors are leaf tensors
print(f"x is leaf: {x.is_leaf}")   # True
print(f"a is leaf: {a.is_leaf}")   # False
print(f"d is leaf: {d.is_leaf}")   # False
print()

# Compute gradients
d.backward()
print(f"dd/dx = {x.grad.item():.6f}")

# Numerical verification
h = 1e-7
f = lambda t: ((t * 3 + 2) ** 2).sin()
numerical = (f(torch.tensor(2.0 + h)).item() - f(torch.tensor(2.0 - h)).item()) / (2*h)
print(f"Numerical check: {numerical:.6f}")
```

### Cell 3: Gradient Accumulation Demo

```python
# ============================================================================
# CELL 3: Gradient accumulation (the critical gotcha)
# ============================================================================
import torch

x = torch.tensor(5.0, requires_grad=True)

# WITHOUT clearing gradients — WRONG!
print("=== Without Clearing Gradients (WRONG) ===")
for i in range(3):
    y = x ** 2
    y.backward()
    print(f"  Iteration {i+1}: x.grad = {x.grad.item()}")
# Gradients accumulate: 10, 20, 30 (should be 10 each time)

# WITH clearing gradients — CORRECT!
print("\n=== With Clearing Gradients (CORRECT) ===")
for i in range(3):
    x.grad = None   # Clear gradient
    y = x ** 2
    y.backward()
    print(f"  Iteration {i+1}: x.grad = {x.grad.item()}")
# Correct: 10, 10, 10
```

### Cell 4: torch.no_grad() and Detach

```python
# ============================================================================
# CELL 4: Disabling gradient tracking
# ============================================================================
import torch
import torch.nn as nn

model = nn.Linear(5, 3)
x = torch.randn(4, 5)

# Training mode: gradients are tracked
output_train = model(x)
print(f"Training: requires_grad={output_train.requires_grad}, "
      f"grad_fn={type(output_train.grad_fn).__name__}")

# Evaluation mode: no gradient tracking
with torch.no_grad():
    output_eval = model(x)
    print(f"No grad:  requires_grad={output_eval.requires_grad}, "
          f"grad_fn={output_eval.grad_fn}")

# Detach: cut gradient flow at a specific tensor
y = model(x)
y_detached = y.detach()
print(f"\nOriginal: requires_grad={y.requires_grad}")
print(f"Detached: requires_grad={y_detached.requires_grad}")

# Memory comparison
print(f"\nWith grad tracking:    {torch.cuda.memory_allocated() if torch.cuda.is_available() else 'N/A'}")
```

### Cell 5: Linear Regression from Scratch

```python
# ============================================================================
# CELL 5: Complete linear regression using raw autograd
# ============================================================================
import torch

torch.manual_seed(42)

# Generate data: y = 3x + 7 + noise
X = torch.rand(100, 1) * 10
Y = 3.0 * X + 7.0 + torch.randn(100, 1) * 1.5

# Initialize parameters
w = torch.randn(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

lr = 0.01
losses = []

for epoch in range(200):
    # Forward
    pred = X * w + b
    loss = ((pred - Y) ** 2).mean()

    # Backward
    loss.backward()

    # Update
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad

    # Zero grads
    w.grad.zero_()
    b.grad.zero_()

    losses.append(loss.item())

print(f"Learned: w={w.item():.3f} (true: 3.0), b={b.item():.3f} (true: 7.0)")
print(f"Loss: {losses[0]:.2f} -> {losses[-1]:.4f}")
```

### Cell 6: Same Model Using nn.Module

```python
# ============================================================================
# CELL 6: Linear regression using nn.Module and optimizer
# ============================================================================
import torch
import torch.nn as nn

torch.manual_seed(42)

# Data (same as Cell 5)
X = torch.rand(100, 1) * 10
Y = 3.0 * X + 7.0 + torch.randn(100, 1) * 1.5

# Model, loss, optimizer
model = nn.Linear(1, 1)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# Training
for epoch in range(200):
    predictions = model(X)
    loss = criterion(predictions, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

w = model.weight.item()
b = model.bias.item()
print(f"\nLearned: w={w:.3f} (true: 3.0), b={b:.3f} (true: 7.0)")
```

### Cell 7: Gradient Checking

```python
# ============================================================================
# CELL 7: Verifying gradients numerically
# ============================================================================
import torch

def my_loss(w, x, y):
    """Custom loss: mean squared error with L2 regularization."""
    pred = w * x
    mse = ((pred - y) ** 2).mean()
    reg = 0.1 * (w ** 2)
    return mse + reg

# True gradient via autograd
w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([3.0, 6.0, 9.0])

loss = my_loss(w, x, y)
loss.backward()
autograd_grad = w.grad.item()

# Numerical gradient via finite differences
h = 1e-5
loss_plus = my_loss(torch.tensor(2.0 + h), x, y).item()
loss_minus = my_loss(torch.tensor(2.0 - h), x, y).item()
numerical_grad = (loss_plus - loss_minus) / (2 * h)

print(f"Autograd gradient:  {autograd_grad:.6f}")
print(f"Numerical gradient: {numerical_grad:.6f}")
print(f"Absolute error:     {abs(autograd_grad - numerical_grad):.2e}")
print(f"Match: {'YES' if abs(autograd_grad - numerical_grad) < 1e-4 else 'NO'}")
```

### Cell 8: Visualizing Gradient Descent

```python
# ============================================================================
# CELL 8: Watching gradient descent optimize a 2D loss surface
# ============================================================================
import torch

# Minimize f(x, y) = (x - 3)² + (y + 1)² + 0.5*x*y
# Minimum is near (3, -1) but shifted slightly by the cross-term

def f(x, y):
    return (x - 3)**2 + (y + 1)**2 + 0.5 * x * y

x = torch.tensor(0.0, requires_grad=True)
y = torch.tensor(0.0, requires_grad=True)
lr = 0.1

print(f"{'Step':>4} {'x':>8} {'y':>8} {'f(x,y)':>10}")
print("-" * 35)

for step in range(30):
    loss = f(x, y)

    if step % 5 == 0:
        print(f"{step:4d} {x.item():8.4f} {y.item():8.4f} {loss.item():10.4f}")

    loss.backward()

    with torch.no_grad():
        x -= lr * x.grad
        y -= lr * y.grad

    x.grad.zero_()
    y.grad.zero_()

print(f"\nFinal: x={x.item():.4f}, y={y.item():.4f}, f={f(x,y).item():.6f}")
```

---

## 2.12 Section 2 Summary — What You Learned and Why It Matters

**Autograd** is PyTorch's automatic differentiation engine. It silently records every operation you perform on tensors (building a **computation graph**) and can then compute the gradient of any scalar output with respect to any input tensor, all in a single call to `.backward()`. This is the mechanism that makes neural networks learn.

**The computation graph** is a directed acyclic graph (DAG) that records which operations were performed and in which order. It is built dynamically during the forward pass ("define-by-run"), which means you can use standard Python control flow (if/else, loops) inside your model. Each tensor's `grad_fn` attribute points to the operation that created it, forming the chain that autograd follows during `.backward()`.

**`requires_grad`** is the flag that tells PyTorch which tensors to track. Model parameters (weights and biases) have `requires_grad=True` by default. Input data and labels typically have `requires_grad=False`. The flag is "contagious" — any operation involving a `requires_grad=True` tensor produces an output that also requires grad.

**`.backward()`** walks backward through the computation graph, applying the chain rule at each node to compute the gradient of the output with respect to every leaf tensor. The gradients are stored in each tensor's `.grad` attribute. `.backward()` can only be called on a scalar tensor (which is why loss functions always reduce to a single number).

**Gradient accumulation** is the default behavior: `.backward()` adds new gradients to `.grad` rather than replacing them. You must call `optimizer.zero_grad()` (or set `.grad = None`) at the start of each training iteration to prevent accumulation. The one exception is gradient accumulation for effective batch size scaling, where you intentionally accumulate across multiple mini-batches.

**`torch.no_grad()`** disables gradient tracking within its block. Use it during evaluation and inference to save time and memory. **`tensor.detach()`** creates a graph-disconnected copy of a tensor, useful for stopping gradient flow at specific points. **`model.eval()`** changes layer behavior (dropout, batchnorm) but does NOT disable gradient tracking — always pair it with `torch.no_grad()` during evaluation.

**The training loop pattern** that you will use in every PyTorch project is: zero gradients → forward pass → compute loss → backward pass → optimizer step. This five-line pattern is the heartbeat of deep learning training.

In Section 3, we will build on this foundation to create real neural network architectures using `nn.Module`. You now understand what happens under the hood when a model trains — Section 3 teaches you how to design the model itself.

---

*End of Section 2. Proceed to Section 3: Building Neural Networks with nn.Module when ready.*
