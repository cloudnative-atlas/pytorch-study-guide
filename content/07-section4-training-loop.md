# The Complete PyTorch Learning Guide
## Section 4: The Training Loop — Loss Functions, Optimizers, and Backpropagation

---

# SECTION 4: The Training Loop

Sections 1 through 3 gave you the building materials: tensors (Section 1), the ability to compute gradients (Section 2), and the ability to define neural network architectures (Section 3). Section 4 is where you assemble them into a working learning machine.

The training loop is the heartbeat of every deep learning project. It is the code that runs thousands or millions of times, each time making the model slightly better. Despite its central importance, the training loop follows a remarkably consistent pattern across nearly every project. Once you understand this pattern deeply — not just what each line does, but WHY it is there and what goes wrong if you change or remove it — you can train any model on any dataset.

This section covers the three major components of the training loop: loss functions (how to measure error), optimizers (how to update weights), and the engineering details that make training work reliably (learning rate scheduling, gradient clipping, early stopping, and metric tracking).

---

## 4.1 Jargon Buster — Training Terminology

### 4.1.1 The Training Process

**Training**: The process of adjusting a model's parameters (weights and biases) to minimize a loss function on a dataset. Training is iterative — the model sees the data many times, making small improvements each time. It is analogous to studying for an exam: you read the material (forward pass), check your answers against the answer key (loss computation), figure out what you got wrong and why (backward pass), and adjust your understanding (weight update).

**Inference (Prediction)**: Using a trained model to make predictions on new data, without updating weights. During inference, gradients are not needed (you use `torch.no_grad()` for efficiency). Inference is what happens in production after training is complete.

**Convergence**: When the loss stops decreasing meaningfully and the model has learned as much as it can from the data. A model that has converged does not benefit from further training. Convergence is not a single moment — the loss typically decreases rapidly at first, then gradually slows down, approaching but never quite reaching zero.

**Iteration (Step)**: One forward pass + backward pass + weight update on a single batch of data. If your dataset has 10,000 samples and your batch size is 100, one epoch has 100 iterations.

**Epoch**: One complete pass through the entire training dataset. After one epoch, every sample has been seen exactly once. Training typically runs for tens to hundreds of epochs, meaning the model sees each sample many times.

**Batch Size**: The number of samples processed together in one iteration. A batch of 32 means you compute the forward pass on 32 samples simultaneously, compute the average loss across those 32 samples, and then do a single backward pass and weight update. Larger batches give more stable gradient estimates (less noise) but use more GPU memory and can sometimes generalize worse than smaller batches.

### 4.1.2 Loss Function Terms

**Loss Function (Criterion, Cost Function, Objective Function)**: A function that takes the model's predictions and the true labels, and returns a single number measuring how wrong the predictions are. A perfect model would have a loss of zero. The entire point of training is to minimize this number. In PyTorch, loss functions are classes in `torch.nn` (like `nn.CrossEntropyLoss`, `nn.MSELoss`) and are typically assigned to a variable called `criterion` or `loss_fn`.

**Cross-Entropy Loss**: The standard loss function for classification tasks. It measures the "distance" between the model's predicted probability distribution and the true distribution (which has all probability on the correct class). Cross-entropy heavily punishes confident wrong predictions: if the model says 95% class A but the truth is class B, the penalty is much larger than if the model said 55% class A. In PyTorch, `nn.CrossEntropyLoss` expects raw logits (not probabilities) as input and integer class labels as targets. It internally applies log-softmax for numerical stability.

**Binary Cross-Entropy (BCE)**: A special case of cross-entropy for binary (two-class) classification. The model outputs a single number (probability of the positive class), and BCE compares it against the true label (0 or 1). In PyTorch, `nn.BCELoss` expects probabilities (after sigmoid), while `nn.BCEWithLogitsLoss` expects raw logits and applies sigmoid internally (preferred for numerical stability).

**Mean Squared Error (MSE)**: The standard loss function for regression tasks (predicting continuous values like prices, temperatures, or coordinates). It computes the average of the squared differences between predictions and targets: `MSE = mean((prediction - target)²)`. Squaring makes all differences positive and penalizes large errors more than small ones.

**Mean Absolute Error (MAE, L1 Loss)**: An alternative regression loss that computes the average of absolute differences: `MAE = mean(|prediction - target|)`. Unlike MSE, MAE does not penalize large errors disproportionately, making it more robust to outliers. In PyTorch, this is `nn.L1Loss`.

**Logits**: The raw, unnormalized output of the model before any final activation (softmax or sigmoid). For a 3-class classifier, the logits might be `[2.1, -0.5, 0.8]`. These are not probabilities. Applying softmax converts them to probabilities `[0.67, 0.05, 0.18]` that sum to 1. PyTorch's `nn.CrossEntropyLoss` expects logits, not probabilities — it applies log-softmax internally for numerical stability.

**Regularization Loss**: An additional term added to the main loss to penalize model complexity. The most common type is **weight decay** (L2 regularization), which adds `lambda * sum(weights²)` to the loss. This discourages any single weight from becoming too large, keeping the model simpler and less likely to overfit. In PyTorch, weight decay is a parameter of the optimizer (`weight_decay=1e-4`), not a separate loss term.

### 4.1.3 Optimizer Terms

**Optimizer**: An algorithm that uses the computed gradients to update the model's parameters. The optimizer decides HOW to use the gradient information — the simplest approach (SGD) is to subtract `learning_rate * gradient` from each weight, but more sophisticated optimizers (Adam, AdamW) adapt the learning rate individually for each parameter based on the history of gradients. In PyTorch, optimizers are classes in `torch.optim`.

**Learning Rate (lr)**: The most important hyperparameter in deep learning. It controls the size of each weight update step. If the learning rate is too large, the model overshoots the minimum (loss oscillates or diverges). If it is too small, training converges painfully slowly (and may get stuck in a bad local minimum). Typical starting values range from 0.1 (for SGD with momentum) to 0.001 (for Adam). Finding the right learning rate often requires experimentation.

**SGD (Stochastic Gradient Descent)**: The most fundamental optimizer. The update rule is: `weight = weight - lr * gradient`. "Stochastic" means it uses a random subset (mini-batch) of data per step rather than the entire dataset. SGD with momentum (which adds a "velocity" term that smooths the updates) is still competitive with modern optimizers when tuned well, and is the preferred optimizer for many computer vision tasks.

**Momentum**: An enhancement to SGD that accumulates a running average of past gradients and uses that average (instead of just the current gradient) to update weights. This smooths out noisy gradients and helps the optimizer build "momentum" in consistent directions, like a ball rolling downhill. Typical momentum value is 0.9, meaning the running average retains 90% of the previous velocity and adds 10% of the new gradient.

**Adam (Adaptive Moment Estimation)**: The most popular optimizer in deep learning, especially for NLP and smaller-scale tasks. Adam maintains two running averages per parameter: the mean of recent gradients (first moment, like momentum) and the mean of recent squared gradients (second moment, which estimates variance). It uses these to adapt the learning rate individually for each parameter — parameters with consistently large gradients get smaller updates, and parameters with small gradients get larger updates. This adaptive behavior makes Adam less sensitive to the initial learning rate choice.

**AdamW**: A corrected version of Adam that properly implements weight decay. In the original Adam paper, weight decay was incorrectly combined with the adaptive learning rate. AdamW fixes this by decoupling weight decay from the gradient-based updates. AdamW is the default optimizer for training transformers (BERT, GPT, etc.) and is generally preferred over Adam for any task where weight decay is used.

**Learning Rate Scheduler**: An algorithm that adjusts the learning rate during training according to a predefined schedule. Common strategies include step decay (multiply lr by 0.1 every N epochs), cosine annealing (smoothly decrease lr following a cosine curve), and warmup (start with a very small lr and gradually increase it to the target). Schedulers help because the optimal learning rate changes during training: a larger lr is useful early (to make quick progress) and a smaller lr is better later (to fine-tune into the minimum).

**Gradient Clipping**: A technique that limits the magnitude of gradients to prevent them from becoming too large (exploding gradients), which would cause the loss to diverge. After computing gradients with `loss.backward()` and before updating weights with `optimizer.step()`, you clip the gradient norms: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`. This is standard practice for training RNNs and transformers.

**Early Stopping**: A regularization technique where you stop training when the validation loss starts increasing (indicating overfitting), even if the training loss is still decreasing. You monitor the validation loss after each epoch and save the model whenever a new best is achieved. If the validation loss has not improved for a specified number of epochs (called "patience"), you stop training and use the saved best model.

---

## 4.2 Loss Functions — Measuring How Wrong the Model Is

A loss function takes two inputs — the model's predictions and the true answers (targets/labels) — and returns a single scalar number measuring the error. This scalar is what you call `.backward()` on to compute gradients. The choice of loss function depends entirely on the type of task you are solving.

### 4.2.1 nn.CrossEntropyLoss — Multi-Class Classification

This is the loss function you use when the task is "which one of N classes does this sample belong to?" — digit recognition (10 classes), image classification (1000 classes), sentiment analysis (positive/negative/neutral), and so on. It is by far the most commonly used loss function in deep learning.

`nn.CrossEntropyLoss` expects two inputs. The first is the model's raw output (logits), a float tensor of shape `[batch_size, num_classes]`. The second is the true class labels, a long (int64) tensor of shape `[batch_size]`, where each value is an integer from 0 to `num_classes - 1`. The loss function internally applies log-softmax to the logits and then computes the negative log-likelihood.

The mathematical formula is: `loss = -log(softmax(logits)[true_class])`. When the model assigns high probability to the correct class, `log(probability)` is close to 0 (low loss). When the model assigns low probability to the correct class, `log(probability)` is a large negative number (high loss). The minus sign makes the loss positive.

```python
import torch
import torch.nn as nn

# === Setup ===
criterion = nn.CrossEntropyLoss()

# === Example 1: Single sample ===
# Model outputs 3 logits for 3 classes
logits = torch.tensor([[2.0, 1.0, 0.1]])   # Shape: [1, 3] — batch of 1 sample
target = torch.tensor([0])                   # True class is 0 (first class)

loss = criterion(logits, target)
print(f"Logits: {logits[0].tolist()}")
print(f"Target: class {target.item()}")
print(f"Loss: {loss.item():.4f}")
# The model's highest logit (2.0) is at index 0, which IS the correct class.
# So the loss should be relatively low.

# === Example 2: Batch of samples ===
# 4 samples, 5 classes
logits = torch.tensor([
    [ 2.5,  1.2,  0.1, -0.5, -1.0],   # Sample 0: predicts class 0 (correct)
    [-1.0,  3.0,  0.5,  0.1,  0.2],   # Sample 1: predicts class 1 (correct)
    [ 0.5,  0.5,  0.5,  0.5,  0.5],   # Sample 2: uncertain (all equal)
    [ 0.1,  0.2,  0.3,  0.4,  3.0],   # Sample 3: predicts class 4 (wrong, true=0)
])
targets = torch.tensor([0, 1, 2, 0])   # True classes

loss = criterion(logits, targets)
print(f"\nBatch loss: {loss.item():.4f}")

# Let's see the per-sample loss to understand what's happening:
criterion_unreduced = nn.CrossEntropyLoss(reduction='none')
per_sample_loss = criterion_unreduced(logits, targets)
print(f"Per-sample losses: {per_sample_loss.tolist()}")
# Sample 0: low loss (confident and correct)
# Sample 1: low loss (confident and correct)
# Sample 2: medium loss (uncertain)
# Sample 3: high loss (confident and WRONG)

# === Manual computation to demystify ===
# For sample 0: logits = [2.5, 1.2, 0.1, -0.5, -1.0], true class = 0
probs_0 = torch.softmax(logits[0], dim=0)
manual_loss_0 = -torch.log(probs_0[0])   # -log(probability of true class)
print(f"\nSample 0 probabilities: {probs_0.tolist()}")
print(f"Sample 0 manual loss:   {manual_loss_0.item():.4f}")
print(f"Sample 0 CE loss:       {per_sample_loss[0].item():.4f}")
# These should match.
```

**Common mistakes with CrossEntropyLoss:**

First, do NOT apply softmax before passing logits to `nn.CrossEntropyLoss`. The loss function applies log-softmax internally. If you apply softmax first, you are double-softmaxing, which produces incorrect losses and gradients.

Second, targets must be `torch.long` (int64), not float. If your labels are floats, convert them with `.long()`.

Third, targets should be class indices (0, 1, 2, ..., N-1), not one-hot vectors. If your data has one-hot labels, convert them with `.argmax(dim=1)`.

### 4.2.2 nn.BCEWithLogitsLoss — Binary Classification

Use this when the task is "does this sample belong to class A or class B?" — spam detection (spam or not spam), disease screening (positive or negative), fraud detection (fraud or legitimate). The model outputs a single number (a logit) for each sample, and the loss function applies sigmoid internally to convert it to a probability.

```python
import torch
import torch.nn as nn

criterion = nn.BCEWithLogitsLoss()

# Model outputs 1 logit per sample (not 2 classes — just 1 number)
logits = torch.tensor([2.0, -1.0, 0.5, -3.0])   # Shape: [4]
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])     # Shape: [4] — must be float!

loss = criterion(logits, targets)
print(f"Logits:  {logits.tolist()}")
print(f"Targets: {targets.tolist()}")
print(f"Loss:    {loss.item():.4f}")

# What the model is predicting (after sigmoid):
probabilities = torch.sigmoid(logits)
print(f"Probabilities: {probabilities.tolist()}")
# Sample 0: P=0.88, target=1 -> good prediction (low loss)
# Sample 1: P=0.27, target=0 -> good prediction (low loss)
# Sample 2: P=0.62, target=1 -> okay prediction (medium loss)
# Sample 3: P=0.05, target=0 -> good prediction (low loss)

# IMPORTANT DIFFERENCES from CrossEntropyLoss:
# 1. Output size: 1 per sample (not num_classes)
# 2. Targets are FLOATS (0.0 or 1.0), not long integers
# 3. Loss function applies sigmoid internally
# 4. You compare predictions with 0.5 threshold for classification:
predicted_classes = (probabilities > 0.5).long()
print(f"Predicted: {predicted_classes.tolist()}")
print(f"Correct:   {(predicted_classes == targets.long()).tolist()}")
```

**When to use BCE vs CrossEntropy for 2-class problems:** You have two valid approaches. Approach A uses `nn.BCEWithLogitsLoss` with a single output neuron (model outputs shape `[batch, 1]`). Approach B uses `nn.CrossEntropyLoss` with two output neurons (model outputs shape `[batch, 2]`). Both work. BCE with 1 output is more memory-efficient. CrossEntropy with 2 outputs is more consistent if you later expand to more classes. Either choice is fine for most problems.

### 4.2.3 nn.MSELoss — Regression

Use this when the task is "predict a continuous number" — house prices, stock values, temperature forecasting, or any target that is a real number rather than a category.

```python
import torch
import torch.nn as nn

criterion = nn.MSELoss()

# Model predicts continuous values
predictions = torch.tensor([3.2, 5.1, 2.8, 7.4])
targets = torch.tensor([3.0, 5.0, 3.0, 7.0])

loss = criterion(predictions, targets)
print(f"Predictions: {predictions.tolist()}")
print(f"Targets:     {targets.tolist()}")
print(f"MSE Loss:    {loss.item():.4f}")

# Manual computation:
# MSE = mean((pred - target)²)
squared_errors = (predictions - targets) ** 2
manual_mse = squared_errors.mean()
print(f"Manual MSE:  {manual_mse.item():.4f}")
print(f"Individual squared errors: {squared_errors.tolist()}")
# [0.04, 0.01, 0.04, 0.16] -> mean = 0.0625
```

### 4.2.4 Other Important Loss Functions

```python
import torch
import torch.nn as nn

# === L1 Loss (Mean Absolute Error) ===
# More robust to outliers than MSE
l1 = nn.L1Loss()
pred = torch.tensor([3.0, 5.0, 100.0])   # 100.0 is a wildly wrong prediction
target = torch.tensor([3.0, 5.0, 5.0])
print(f"L1 Loss:  {l1(pred, target).item():.4f}")    # (0 + 0 + 95) / 3 = 31.67
print(f"MSE Loss: {nn.MSELoss()(pred, target).item():.4f}")  # (0 + 0 + 9025) / 3 = 3008.33
# MSE is massively affected by the outlier; L1 much less so.

# === Smooth L1 Loss (Huber Loss) ===
# Combines the best of MSE and L1: behaves like MSE for small errors
# (smooth, easy to optimize) and like L1 for large errors (robust to outliers).
# Used in object detection (Faster R-CNN, SSD).
huber = nn.SmoothL1Loss()
print(f"Huber:    {huber(pred, target).item():.4f}")

# === NLL Loss (Negative Log Likelihood) ===
# Used when you have already applied log_softmax to your outputs.
# CrossEntropyLoss = LogSoftmax + NLLLoss combined.
nll = nn.NLLLoss()
log_probs = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.1]]), dim=1)
target = torch.tensor([0])
print(f"NLL Loss: {nll(log_probs, target).item():.4f}")
```

### 4.2.5 Writing a Custom Loss Function

Sometimes the built-in loss functions do not fit your problem. You can write custom losses as plain Python functions (because autograd tracks all tensor operations) or as `nn.Module` subclasses (for losses with learnable parameters).

```python
import torch
import torch.nn as nn

# === Custom loss as a plain function ===
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """
    Focal Loss: a variant of cross-entropy that down-weights easy examples
    and focuses training on hard, misclassified examples.

    Used in object detection (RetinaNet) where most examples are easy
    negatives (background), and you want the model to focus on the
    few hard positives (actual objects).

    The key idea: multiply the standard CE loss by (1 - p_t)^gamma,
    where p_t is the model's predicted probability for the true class.
    When the model is confident and correct (p_t close to 1),
    (1 - p_t)^gamma is close to 0 -> loss is down-weighted.
    When the model is wrong (p_t close to 0),
    (1 - p_t)^gamma is close to 1 -> loss is unchanged.
    """
    # Compute standard cross-entropy
    ce_loss = nn.functional.cross_entropy(logits, targets, reduction='none')

    # Compute the predicted probability of the true class
    probs = torch.softmax(logits, dim=1)
    p_t = probs[torch.arange(len(targets)), targets]

    # Apply the focal modulation factor
    focal_weight = alpha * (1 - p_t) ** gamma
    loss = focal_weight * ce_loss

    return loss.mean()


# Test the custom loss
logits = torch.tensor([[2.0, 0.5, 0.1],    # Confident correct (class 0)
                        [0.1, 0.2, 0.3]])    # Uncertain (class 0 is true)
targets = torch.tensor([0, 0])

standard_loss = nn.CrossEntropyLoss()(logits, targets)
focal = focal_loss(logits, targets)
print(f"Standard CE Loss: {standard_loss.item():.4f}")
print(f"Focal Loss:       {focal.item():.4f}")
# Focal loss should be lower because it down-weights the easy (confident) example.
```

The key insight is that any function that takes tensors, performs differentiable operations, and returns a scalar can be used as a loss function. Autograd does not care whether the function is built-in or custom — it tracks all operations and computes gradients through all of them.

---

## 4.3 Optimizers — How Weights Get Updated

Once you have computed the gradients (via `loss.backward()`), the optimizer uses those gradients to update the model's parameters. Different optimizers use different strategies for how to translate gradients into weight changes.

### 4.3.1 torch.optim.SGD — The Foundation

SGD (Stochastic Gradient Descent) is the simplest optimizer. Its update rule is: `weight = weight - learning_rate * gradient`. With momentum, it maintains a "velocity" for each parameter that smooths out the updates.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 3)

# === Basic SGD (no momentum) ===
optimizer_basic = torch.optim.SGD(
    model.parameters(),    # WHICH parameters to update
    lr=0.01                # HOW big each step should be
)

# === SGD with momentum (standard for computer vision) ===
optimizer_momentum = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,          # Retain 90% of previous velocity
    weight_decay=1e-4      # L2 regularization strength
)

# What happens inside optimizer.step() with momentum:
# velocity = momentum * velocity + gradient
# weight = weight - lr * velocity
# The velocity builds up in directions where the gradient is consistently
# pointing the same way, allowing faster progress through narrow valleys
# in the loss landscape.

# === How to use the optimizer in a training step ===
x = torch.randn(32, 10)
target = torch.randint(0, 3, (32,))
criterion = nn.CrossEntropyLoss()

# Before the step: record a weight for comparison
weight_before = model.weight.data[0, 0].item()

# The training step:
optimizer_momentum.zero_grad()          # Clear old gradients
output = model(x)                       # Forward pass
loss = criterion(output, target)        # Compute loss
loss.backward()                         # Compute gradients

# Inspect the gradient before stepping:
print(f"Gradient for weight[0,0]: {model.weight.grad[0, 0].item():.6f}")

optimizer_momentum.step()               # UPDATE weights using gradients

weight_after = model.weight.data[0, 0].item()
print(f"Weight before: {weight_before:.6f}")
print(f"Weight after:  {weight_after:.6f}")
print(f"Change:        {weight_after - weight_before:.6f}")
```

### 4.3.2 torch.optim.Adam — The Default Choice

Adam adapts the learning rate for each parameter individually based on the history of its gradients. Parameters that have consistently large gradients get their learning rate reduced (to avoid overshooting), while parameters with small or sporadic gradients get their learning rate increased (to make faster progress). This adaptive behavior makes Adam work well "out of the box" with less hyperparameter tuning than SGD.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 3)

# === Adam optimizer ===
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,              # Starting learning rate (Adam is less sensitive to this)
    betas=(0.9, 0.999),    # Exponential decay rates for the moment estimates
                            # beta1=0.9: running mean of gradients (like momentum)
                            # beta2=0.999: running mean of squared gradients
    eps=1e-8,              # Small constant to prevent division by zero
    weight_decay=0.0       # L2 regularization (use AdamW instead if > 0)
)

# What happens inside Adam's optimizer.step():
# For each parameter p:
#   m = beta1 * m + (1 - beta1) * gradient          # Update mean estimate
#   v = beta2 * v + (1 - beta2) * gradient²          # Update variance estimate
#   m_hat = m / (1 - beta1^t)                        # Bias-corrected mean
#   v_hat = v / (1 - beta2^t)                        # Bias-corrected variance
#   p = p - lr * m_hat / (sqrt(v_hat) + eps)         # Update parameter
#
# The division by sqrt(v_hat) is the key: it normalizes the update by
# the typical gradient magnitude, making the effective step size similar
# across all parameters regardless of their gradient scale.

print(f"Optimizer: {optimizer}")
print(f"Defaults: {optimizer.defaults}")
```

### 4.3.3 torch.optim.AdamW — The Modern Standard

AdamW is Adam with properly decoupled weight decay. In standard Adam, weight decay was implemented incorrectly as L2 regularization added to the gradient, which interacts poorly with Adam's adaptive learning rates. AdamW fixes this by applying weight decay directly to the weights, separately from the gradient-based update. This seemingly small change leads to better generalization in practice.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 3)

# AdamW is the standard optimizer for training transformers
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,               # Learning rate
    weight_decay=0.01      # Weight decay strength (decoupled from gradients)
)

# AdamW is strongly recommended over Adam whenever you use weight_decay > 0.
# For weight_decay = 0, Adam and AdamW are identical.
```

### 4.3.4 Comparing Optimizers — When to Use Which

```python
import torch
import torch.nn as nn

# Let's compare how different optimizers train the same model on the same data.
torch.manual_seed(42)

# Generate synthetic data
X = torch.randn(200, 10)
true_w = torch.randn(10, 1)
Y = X @ true_w + 0.5 * torch.randn(200, 1)

def train_with_optimizer(opt_class, opt_kwargs, n_epochs=100):
    """Train a simple model and return the loss history."""
    torch.manual_seed(42)
    model = nn.Linear(10, 1)
    criterion = nn.MSELoss()
    optimizer = opt_class(model.parameters(), **opt_kwargs)

    losses = []
    for epoch in range(n_epochs):
        pred = model(X)
        loss = criterion(pred, Y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

# Train with each optimizer
sgd_losses = train_with_optimizer(
    torch.optim.SGD, {"lr": 0.01}
)
sgd_mom_losses = train_with_optimizer(
    torch.optim.SGD, {"lr": 0.01, "momentum": 0.9}
)
adam_losses = train_with_optimizer(
    torch.optim.Adam, {"lr": 0.001}
)
adamw_losses = train_with_optimizer(
    torch.optim.AdamW, {"lr": 0.001, "weight_decay": 0.01}
)

# Compare final losses
print(f"{'Optimizer':<20} {'Final Loss':>12} {'Loss at Epoch 10':>18}")
print("-" * 52)
for name, losses in [("SGD (lr=0.01)", sgd_losses),
                      ("SGD+Momentum", sgd_mom_losses),
                      ("Adam (lr=0.001)", adam_losses),
                      ("AdamW (wd=0.01)", adamw_losses)]:
    print(f"{name:<20} {losses[-1]:>12.4f} {losses[9]:>18.4f}")
```

**Rules of thumb for choosing an optimizer:**

SGD with momentum is the go-to for computer vision (CNNs on image datasets). It often achieves better final accuracy than Adam when you tune the learning rate and schedule carefully, but it requires more hyperparameter tuning. Most state-of-the-art image classification papers use SGD.

Adam or AdamW is the go-to for NLP (transformers, LSTMs), small datasets, research experiments, and when you want something that works well without extensive tuning. AdamW is preferred over Adam whenever weight decay is nonzero.

When in doubt, start with Adam/AdamW at `lr=1e-3` and `weight_decay=1e-2`. This combination works well across a wide range of tasks and is a safe default.

### 4.3.5 Per-Parameter Optimizer Settings

Sometimes you want different learning rates or weight decay values for different parts of the model. For example, in fine-tuning a pre-trained model, you might use a smaller learning rate for the pre-trained layers and a larger one for the newly added classification head. PyTorch supports this by passing parameter groups to the optimizer.

```python
import torch
import torch.nn as nn

class FineTuneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(    # Pre-trained layers (learn slowly)
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(128, 10)  # New layer (learn fast)

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

model = FineTuneModel()

# Different learning rates for different parts of the model:
optimizer = torch.optim.Adam([
    {"params": model.backbone.parameters(), "lr": 1e-5},   # Slow learning for backbone
    {"params": model.classifier.parameters(), "lr": 1e-3}, # Fast learning for new head
], weight_decay=1e-4)

print("Parameter groups:")
for i, group in enumerate(optimizer.param_groups):
    n_params = sum(p.numel() for p in group['params'])
    print(f"  Group {i}: lr={group['lr']}, params={n_params:,}")
```

---

## 4.4 Learning Rate Scheduling — Adapting lr During Training

The optimal learning rate changes during training. Early in training, you want larger steps to make quick progress. Later, you want smaller steps to fine-tune the weights without overshooting. Learning rate schedulers automate this adjustment.

### 4.4.1 StepLR — Multiply by Gamma Every N Epochs

The simplest scheduler: multiply the learning rate by a factor (gamma) every `step_size` epochs. For example, with `gamma=0.1` and `step_size=30`, the learning rate drops by 10x at epochs 30, 60, 90, etc.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# Drop lr by 10x every 30 epochs
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=30,      # Every 30 epochs
    gamma=0.1          # Multiply lr by 0.1
)

print("StepLR Schedule:")
for epoch in range(100):
    # ... training code ...
    scheduler.step()    # Call AFTER optimizer.step()!
    if epoch % 10 == 0:
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch:3d}: lr = {current_lr:.6f}")
```

### 4.4.2 CosineAnnealingLR — Smooth Cosine Decay

Decreases the learning rate following a cosine curve from the initial value to a minimum. This provides a smooth, gradual decay with no sudden drops. It is the most popular scheduler for modern training recipes.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# Cosine decay over 100 epochs, down to lr = 0.001
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=100,         # Total number of epochs
    eta_min=1e-6       # Minimum learning rate
)

print("Cosine Annealing Schedule:")
for epoch in range(100):
    scheduler.step()
    if epoch % 20 == 0:
        lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch:3d}: lr = {lr:.6f}")
```

### 4.4.3 ReduceLROnPlateau — React to Validation Loss

Instead of a fixed schedule, this scheduler monitors a metric (typically validation loss) and reduces the learning rate when the metric stops improving. This is "adaptive" in the sense that it responds to the model's actual training progress rather than a predetermined schedule.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Reduce lr by 10x when validation loss hasn't improved for 5 epochs
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',        # 'min' for loss (lower is better), 'max' for accuracy
    factor=0.1,        # Multiply lr by this factor when reducing
    patience=5,        # Wait 5 epochs before reducing
    verbose=True       # Print when lr changes
)

# In the training loop, call scheduler with the validation metric:
# for epoch in range(100):
#     train_one_epoch(model, train_loader, optimizer, criterion)
#     val_loss = evaluate(model, val_loader, criterion)
#     scheduler.step(val_loss)   # Pass the metric to the scheduler!
```

### 4.4.4 Warmup + Cosine Decay (The Modern Recipe)

Many modern training recipes (especially for transformers) use a warmup phase followed by cosine decay. During warmup, the learning rate linearly increases from 0 to the target value over the first few epochs. This prevents the large initial gradients from causing instability. After warmup, cosine decay smoothly reduces the learning rate to near zero.

```python
import torch
import torch.nn as nn
import math

model = nn.Linear(10, 1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

total_epochs = 100
warmup_epochs = 10

# Custom lambda scheduler for warmup + cosine decay
def lr_lambda(epoch):
    if epoch < warmup_epochs:
        # Linear warmup: lr goes from 0 to 1 (multiplied by base lr)
        return epoch / warmup_epochs
    else:
        # Cosine decay from 1 to 0
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

print("Warmup + Cosine Decay:")
for epoch in range(total_epochs):
    scheduler.step()
    if epoch % 10 == 0 or epoch < warmup_epochs:
        lr = optimizer.param_groups[0]['lr']
        phase = "warmup" if epoch < warmup_epochs else "decay"
        print(f"  Epoch {epoch:3d} ({phase:6s}): lr = {lr:.6f}")
```

---

## 4.5 The Complete Training Loop — Engineering Details

Now let us assemble everything into a production-quality training loop. Every line exists for a specific reason, and removing any of them introduces a bug. This is the template you will adapt for every project.

### 4.5.1 The Full Training Function

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    Train the model for one complete pass through the dataset.

    Args:
        model:      The neural network (nn.Module).
        dataloader: Yields (input_batch, label_batch) tuples.
        criterion:  Loss function (e.g., nn.CrossEntropyLoss).
        optimizer:  Optimizer (e.g., torch.optim.Adam).
        device:     torch.device ('cuda' or 'cpu').

    Returns:
        Average loss over all batches and overall accuracy.
    """
    # Set the model to TRAINING mode.
    # This activates dropout (randomly zeroing neurons) and tells
    # batchnorm to compute statistics from the current batch.
    # Forgetting this line means dropout stays off and batchnorm
    # uses stale running statistics, reducing training effectiveness.
    model.train()

    total_loss = 0.0    # Accumulator for the epoch's total loss
    correct = 0          # Count of correct predictions
    total = 0            # Count of total samples processed

    for batch_idx, (inputs, labels) in enumerate(dataloader):
        # --- Move data to the correct device ---
        # If the model is on GPU, the data must also be on GPU.
        # This line is a no-op if both are already on the same device.
        inputs = inputs.to(device)
        labels = labels.to(device)

        # --- Step 1: Zero the gradients ---
        # Gradients accumulate by default in PyTorch. If you forget
        # this line, the gradient from the previous batch is ADDED to
        # the current batch's gradient, producing wrong updates.
        # This must happen BEFORE the forward pass.
        optimizer.zero_grad()

        # --- Step 2: Forward pass ---
        # Feed the input through the model. Autograd silently records
        # every operation in the computation graph.
        # outputs shape: [batch_size, num_classes] (raw logits)
        outputs = model(inputs)

        # --- Step 3: Compute loss ---
        # Compare the model's predictions to the true labels.
        # Returns a scalar tensor (single number).
        loss = criterion(outputs, labels)

        # --- Step 4: Backward pass ---
        # Autograd walks backward through the computation graph,
        # computing the gradient of the loss with respect to every
        # parameter in the model. Gradients are stored in each
        # parameter's .grad attribute.
        loss.backward()

        # --- (Optional) Gradient clipping ---
        # Prevents exploding gradients by limiting the total gradient
        # norm across all parameters. Essential for RNNs and transformers.
        # For MLPs, you can usually omit this.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # --- Step 5: Update weights ---
        # The optimizer reads each parameter's .grad and adjusts the
        # parameter value in the direction that reduces the loss.
        # The specific update rule depends on the optimizer type
        # (SGD, Adam, AdamW, etc.).
        optimizer.step()

        # --- Track metrics ---
        total_loss += loss.item() * inputs.size(0)
        # loss.item() extracts the scalar as a Python float.
        # We multiply by batch size because the loss is already averaged
        # over the batch, and we want the total loss for the epoch.

        predicted = outputs.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
```

### 4.5.2 The Evaluation Function

```python
import torch

def evaluate(model, dataloader, criterion, device):
    """
    Evaluate the model on a dataset WITHOUT updating weights.

    Args and returns: same pattern as train_one_epoch.
    """
    # Set the model to EVALUATION mode.
    # This disables dropout (all neurons active) and tells batchnorm
    # to use running statistics instead of batch statistics.
    # Forgetting this line means dropout randomly zeros neurons during
    # evaluation, giving non-deterministic and degraded results.
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    # Disable gradient tracking for efficiency.
    # No computation graph is built, no intermediate tensors are stored.
    # This makes evaluation ~20% faster and uses significantly less memory.
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
```

### 4.5.3 The Full Training Script

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# Setup
# ============================================================
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Generate synthetic dataset
n_samples = 2000
n_features = 20
n_classes = 5

X = torch.randn(n_samples, n_features)
W_true = torch.randn(n_features, n_classes)
Y = (X @ W_true + 0.5 * torch.randn(n_samples, n_classes)).argmax(dim=1)

# Split into train (70%), validation (15%), test (15%)
n_train = int(0.7 * n_samples)
n_val = int(0.15 * n_samples)

indices = torch.randperm(n_samples)
train_idx = indices[:n_train]
val_idx = indices[n_train:n_train + n_val]
test_idx = indices[n_train + n_val:]

train_dataset = TensorDataset(X[train_idx], Y[train_idx])
val_dataset = TensorDataset(X[val_idx], Y[val_idx])
test_dataset = TensorDataset(X[test_idx], Y[test_idx])

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ============================================================
# Model, Loss, Optimizer, Scheduler
# ============================================================
model = nn.Sequential(
    nn.Linear(n_features, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 64),
    nn.BatchNorm1d(64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, n_classes),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

# ============================================================
# Training Loop with Early Stopping
# ============================================================
n_epochs = 50
best_val_loss = float('inf')
patience = 10
patience_counter = 0
best_model_state = None

print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | "
      f"{'Val Loss':>8} | {'Val Acc':>7} | {'LR':>10} | {'Status'}")
print("-" * 80)

for epoch in range(n_epochs):
    # Train for one epoch
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )

    # Evaluate on validation set
    val_loss, val_acc = evaluate(
        model, val_loader, criterion, device
    )

    # Update the learning rate
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']

    # Early stopping check
    status = ""
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_model_state = model.state_dict().copy()
        status = "*** best ***"
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1} "
                  f"(val loss hasn't improved for {patience} epochs)")
            break

    if (epoch + 1) % 5 == 0 or status:
        print(f"{epoch+1:5d} | {train_loss:10.4f} | {train_acc:8.1%} | "
              f"{val_loss:8.4f} | {val_acc:6.1%} | {current_lr:10.6f} | {status}")

# ============================================================
# Load Best Model and Evaluate on Test Set
# ============================================================
model.load_state_dict(best_model_state)
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
print(f"\n{'='*40}")
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.1%}")
print(f"Model params:  {sum(p.numel() for p in model.parameters()):,}")
```

### 4.5.4 Gradient Clipping — Preventing Exploding Gradients

Gradients can sometimes become extremely large (especially in RNNs and deep networks), causing the weight updates to be enormous and the loss to diverge to infinity. Gradient clipping limits the gradient magnitude to prevent this.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 5)
x = torch.randn(4, 10)
target = torch.randint(0, 5, (4,))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# Standard training step WITH gradient clipping:
optimizer.zero_grad()
loss = criterion(model(x), target)
loss.backward()

# Check gradient norm BEFORE clipping
total_norm_before = torch.nn.utils.clip_grad_norm_(
    model.parameters(), max_norm=float('inf')  # Don't actually clip, just measure
)

# Actually clip gradients
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0     # Limit the total gradient L2 norm to 1.0
)

# Check gradient norm AFTER clipping
total_norm_after = sum(
    p.grad.norm().item() ** 2 for p in model.parameters()
) ** 0.5

print(f"Gradient norm before clipping: {total_norm_before:.4f}")
print(f"Gradient norm after clipping:  {total_norm_after:.4f}")

optimizer.step()
```

---

## 4.6 Hands-On Code — Google Colab Cells

### Cell 1: Loss Functions Comparison

```python
# ============================================================================
# CELL 1: Comparing loss functions
# ============================================================================
import torch
import torch.nn as nn

# === CrossEntropyLoss for multi-class classification ===
ce = nn.CrossEntropyLoss()
logits = torch.tensor([[3.0, 1.0, 0.1],     # Confident correct
                        [0.5, 0.5, 0.5]])     # Uncertain
targets = torch.tensor([0, 1])
print(f"CE Loss: {ce(logits, targets).item():.4f}")
print(f"Per-sample: {nn.CrossEntropyLoss(reduction='none')(logits, targets).tolist()}\n")

# === BCEWithLogitsLoss for binary classification ===
bce = nn.BCEWithLogitsLoss()
logits_b = torch.tensor([2.0, -1.5, 0.3, -2.0])
targets_b = torch.tensor([1.0, 0.0, 1.0, 0.0])
print(f"BCE Loss: {bce(logits_b, targets_b).item():.4f}")
probs = torch.sigmoid(logits_b)
print(f"Predictions (sigmoid): {[f'{p:.2f}' for p in probs.tolist()]}\n")

# === MSELoss for regression ===
mse = nn.MSELoss()
pred = torch.tensor([3.1, 5.2, 2.7])
actual = torch.tensor([3.0, 5.0, 3.0])
print(f"MSE Loss: {mse(pred, actual).item():.4f}")
print(f"L1 Loss:  {nn.L1Loss()(pred, actual).item():.4f}")
```

### Cell 2: Optimizer Comparison

```python
# ============================================================================
# CELL 2: Comparing optimizers on the same problem
# ============================================================================
import torch
import torch.nn as nn

torch.manual_seed(42)
X = torch.randn(300, 10)
W = torch.randn(10, 1)
Y = X @ W + torch.randn(300, 1) * 0.5

configs = [
    ("SGD lr=0.01",       torch.optim.SGD,  {"lr": 0.01}),
    ("SGD+Mom lr=0.01",   torch.optim.SGD,  {"lr": 0.01, "momentum": 0.9}),
    ("Adam lr=0.01",      torch.optim.Adam, {"lr": 0.01}),
    ("Adam lr=0.001",     torch.optim.Adam, {"lr": 0.001}),
    ("AdamW lr=0.001",    torch.optim.AdamW,{"lr": 0.001, "weight_decay": 0.01}),
]

print(f"{'Optimizer':<20} {'Epoch 1':>8} {'Epoch 10':>9} {'Epoch 50':>9} {'Final':>8}")
print("-" * 58)

for name, opt_cls, kwargs in configs:
    torch.manual_seed(42)
    m = nn.Linear(10, 1)
    o = opt_cls(m.parameters(), **kwargs)
    c = nn.MSELoss()
    losses = []
    for ep in range(100):
        o.zero_grad()
        loss = c(m(X), Y)
        loss.backward()
        o.step()
        losses.append(loss.item())
    print(f"{name:<20} {losses[0]:8.4f} {losses[9]:9.4f} "
          f"{losses[49]:9.4f} {losses[-1]:8.4f}")
```

### Cell 3: Learning Rate Schedulers

```python
# ============================================================================
# CELL 3: Visualizing learning rate schedules
# ============================================================================
import torch
import torch.nn as nn
import math

model = nn.Linear(10, 1)

schedules = {}

# StepLR
opt = torch.optim.SGD(model.parameters(), lr=0.1)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.1)
lrs = []
for e in range(100):
    lrs.append(opt.param_groups[0]['lr'])
    sched.step()
schedules["StepLR"] = lrs

# CosineAnnealing
opt = torch.optim.SGD(model.parameters(), lr=0.1)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
lrs = []
for e in range(100):
    lrs.append(opt.param_groups[0]['lr'])
    sched.step()
schedules["CosineAnnealing"] = lrs

# Warmup + Cosine
opt = torch.optim.SGD(model.parameters(), lr=0.1)
warmup = 10
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep:
    ep / warmup if ep < warmup else
    0.5 * (1 + math.cos(math.pi * (ep - warmup) / (100 - warmup))))
lrs = []
for e in range(100):
    lrs.append(opt.param_groups[0]['lr'])
    sched.step()
schedules["Warmup+Cosine"] = lrs

# Print comparison at key epochs
print(f"{'Epoch':>5}", end="")
for name in schedules:
    print(f" | {name:>15}", end="")
print()
print("-" * 60)
for ep in [0, 5, 10, 20, 30, 50, 70, 90, 99]:
    print(f"{ep:5d}", end="")
    for name, lrs in schedules.items():
        print(f" | {lrs[ep]:15.6f}", end="")
    print()
```

### Cell 4: Complete Training Pipeline

```python
# ============================================================================
# CELL 4: Full training pipeline with all best practices
# ============================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Data ---
n, d, c = 1000, 15, 4
X = torch.randn(n, d)
Y = (X @ torch.randn(d, c)).argmax(1)
split = int(0.8 * n)
train_dl = DataLoader(TensorDataset(X[:split], Y[:split]), batch_size=64, shuffle=True)
val_dl = DataLoader(TensorDataset(X[split:], Y[split:]), batch_size=64)

# --- Model ---
model = nn.Sequential(
    nn.Linear(d, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(32, c),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)

# --- Training ---
best_val_acc = 0
for epoch in range(60):
    # Train
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item() * xb.size(0)
        train_correct += (out.argmax(1) == yb).sum().item()
        train_total += yb.size(0)
    scheduler.step()

    # Evaluate
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            val_correct += (out.argmax(1) == yb).sum().item()
            val_total += yb.size(0)

    t_acc = train_correct / train_total
    v_acc = val_correct / val_total
    marker = " *" if v_acc > best_val_acc else ""
    best_val_acc = max(best_val_acc, v_acc)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}: train_loss={train_loss/train_total:.4f}, "
              f"train_acc={t_acc:.1%}, val_acc={v_acc:.1%}{marker}")

print(f"\nBest validation accuracy: {best_val_acc:.1%}")
```

### Cell 5: Custom Loss Function

```python
# ============================================================================
# CELL 5: Writing and using a custom loss function
# ============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F

class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing: instead of hard targets (0 or 1), use soft targets
    like (0.05 and 0.9). This prevents the model from becoming
    overconfident and improves generalization.

    Standard CE target for class 2 out of 5: [0, 0, 1, 0, 0]
    Smoothed target (smoothing=0.1):          [0.02, 0.02, 0.92, 0.02, 0.02]
    """
    def __init__(self, num_classes, smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)

        # Create smoothed target distribution
        smooth_targets = torch.full_like(log_probs, self.smoothing / (self.num_classes - 1))
        smooth_targets.scatter_(1, targets.unsqueeze(1), self.confidence)

        # Compute loss as negative log likelihood with smooth targets
        loss = (-smooth_targets * log_probs).sum(dim=1).mean()
        return loss

# Compare standard CE vs label smoothing
logits = torch.randn(8, 5)
targets = torch.randint(0, 5, (8,))

ce_loss = nn.CrossEntropyLoss()(logits, targets)
ls_loss = LabelSmoothingLoss(num_classes=5, smoothing=0.1)(logits, targets)

print(f"Standard CE Loss:      {ce_loss.item():.4f}")
print(f"Label Smoothing Loss:  {ls_loss.item():.4f}")
```

---

## 4.7 Section 4 Summary — What You Learned and Why It Matters

**Loss functions** are the mathematical definition of "how wrong is the model?" Different tasks require different loss functions: `nn.CrossEntropyLoss` for multi-class classification (expects raw logits and long integer labels), `nn.BCEWithLogitsLoss` for binary classification (expects raw logits and float labels), and `nn.MSELoss` for regression (expects and produces float values). The loss must be a single scalar so that `.backward()` can compute gradients. You can also write custom loss functions as plain Python functions or `nn.Module` subclasses, because autograd tracks all differentiable tensor operations.

**Optimizers** translate gradients into weight updates. SGD with momentum is the workhorse for computer vision and achieves the best results with careful tuning. Adam and AdamW are the go-to for NLP, small datasets, and situations where you want good results without extensive hyperparameter search. AdamW is preferred over Adam whenever weight decay is used. Per-parameter optimizer groups let you use different learning rates for different parts of the model, which is essential for fine-tuning pre-trained models.

**Learning rate schedulers** adjust the learning rate during training. Step decay, cosine annealing, and warmup + cosine decay are the most common schedules. ReduceLROnPlateau adapts the learning rate based on actual training progress. The scheduler's `.step()` is always called after the optimizer's `.step()` (and after the epoch's validation, if using ReduceLROnPlateau).

**The training loop** follows a strict, consistent pattern: `model.train()` at the start, then for each batch: `optimizer.zero_grad()` → `outputs = model(inputs)` → `loss = criterion(outputs, targets)` → `loss.backward()` → (optional gradient clipping) → `optimizer.step()`. The evaluation loop uses `model.eval()` and `torch.no_grad()`. Every element of this pattern exists for a specific technical reason, and removing any of them introduces a bug.

**Early stopping** prevents overfitting by monitoring validation loss and stopping training when it starts increasing. You save the model's state dict whenever a new best validation loss is achieved and restore that best model at the end.

**Gradient clipping** prevents exploding gradients by limiting the total gradient norm before the optimizer step. It is essential for RNNs and transformers and good practice for any deep network.

In Section 5, we will build the data pipeline that feeds the training loop — `Dataset` classes, `DataLoader` configuration, data augmentation, and train/validation/test splitting. The training loop is the engine; the data pipeline is the fuel system.

---

*End of Section 4. Proceed to Section 5: Data Pipelines when ready.*
