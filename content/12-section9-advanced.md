# The Complete PyTorch Learning Guide
## Section 9: Advanced Patterns — Transfer Learning, Custom Layers, and GPU Optimization

---

# SECTION 9: Advanced Patterns

Sections 1 through 8 taught you how to build, train, evaluate, and save neural networks from scratch. That foundation is essential for understanding what is happening under the hood. But in practice, training a model entirely from scratch is rarely the best approach. Modern deep learning achieves its best results by standing on the shoulders of giants: using models that have already been trained on massive datasets and adapting them to your specific problem.

This section covers the advanced techniques that separate production-quality deep learning from textbook exercises. Transfer learning (the single most impactful technique in practical deep learning), custom layers and loss functions (for problems that do not fit standard building blocks), mixed-precision training (for faster training with less memory), and multi-GPU strategies (for scaling to larger models and datasets).

By the end of this section, you will be able to fine-tune a pre-trained ResNet to classify your own images with just a few hundred training examples, write custom PyTorch components that integrate seamlessly with the framework, and train models significantly faster using hardware-aware optimizations.

---

## 9.1 Jargon Buster — Advanced Terminology

**Transfer Learning**: The practice of taking a model that was trained on one task (usually a large, general task like ImageNet classification with 1.2 million images across 1000 classes) and adapting it to a different, usually smaller task (like classifying 500 medical images into 3 disease categories). The pre-trained model has already learned general visual features (edges, textures, shapes, object parts) that are useful for virtually any image task. Transfer learning is faster (you start with a good model instead of random weights), requires less data (the model already knows about visual features), and achieves better accuracy (especially when your dataset is small) compared to training from scratch.

**Pre-trained Model**: A model whose weights have been trained on a large dataset and are publicly available for download. Popular pre-trained models for images include ResNet, VGG, EfficientNet, and Vision Transformer (ViT), all trained on ImageNet. For text, popular pre-trained models include BERT, GPT, and RoBERTa, trained on massive text corpora. PyTorch provides pre-trained models through the `torchvision.models` module.

**Backbone (Feature Extractor)**: The convolutional or transformer layers of a pre-trained model that extract features from the input. The backbone is the part you typically keep (with its pre-trained weights) when doing transfer learning. It transforms raw pixels into a rich feature representation.

**Classification Head**: The final fully connected layer(s) that map the backbone's features to class predictions. When you adapt a pre-trained model to a new task, you replace the classification head (because your task has a different number of classes) and keep the backbone.

**Fine-tuning**: Training a pre-trained model on your specific task with a small learning rate. There are two common strategies. **Feature extraction** freezes the backbone entirely (no gradient updates) and only trains the new classification head. **Full fine-tuning** unfreezes the entire model and trains all layers with a small learning rate, allowing the backbone features to adapt slightly to the new task. Full fine-tuning generally gives better results but requires more data and more careful hyperparameter selection.

**Freezing**: Setting `requires_grad = False` for a parameter, which prevents the optimizer from updating it. Frozen layers act as fixed feature extractors. You freeze layers to prevent destroying the useful features learned during pre-training, especially when your dataset is small. Unfreezing is the reverse: setting `requires_grad = True` to allow updates.

**Mixed Precision Training (AMP)**: Training the model using a mix of 16-bit (float16 or bfloat16) and 32-bit (float32) floating-point numbers. The forward and backward passes use 16-bit for speed and memory savings, while the weight updates use 32-bit for numerical stability. On modern NVIDIA GPUs (Volta, Turing, Ampere, Hopper architectures), mixed precision can provide a 2x to 3x speedup and a 50% memory reduction with negligible impact on accuracy. PyTorch provides this through `torch.cuda.amp`.

**Gradient Scaling**: A technique used alongside mixed precision training to prevent gradients from underflowing to zero in float16. Small gradient values that are representable in float32 may round to zero in float16, causing the model to stop learning. The gradient scaler multiplies the loss by a large factor before the backward pass (keeping gradients in a representable range), then divides the weight updates by the same factor to compensate. PyTorch handles this automatically with `torch.cuda.amp.GradScaler`.

**Data Parallelism (DP)**: Distributing training across multiple GPUs by splitting each batch across GPUs. Each GPU has a copy of the model, processes a portion of the batch, and the gradients are averaged across GPUs before the weight update. PyTorch provides `nn.DataParallel` (simple but less efficient) and `DistributedDataParallel` (more complex but faster and scalable).

---

## 9.2 Transfer Learning — The Most Impactful Technique

### 9.2.1 Why Transfer Learning Works

A CNN trained on ImageNet has seen 1.2 million images across 1000 diverse categories: animals, vehicles, foods, buildings, plants, and hundreds of other object types. Through this massive exposure, its early layers have learned to detect universal visual features: edges in all orientations, color gradients, corner junctions, and basic textures. Its middle layers have learned to combine these into more complex patterns: fur textures, wheel shapes, window arrangements, and facial features. Its deep layers have learned to recognize high-level concepts: "this looks like a face," "this has four legs," "this is round and shiny."

These learned features are remarkably general. The edge detectors, texture recognizers, and shape detectors that a model learned from ImageNet are equally useful for medical images, satellite imagery, food photos, or any other visual domain. When you transfer these features to a new task, the model does not need to re-learn what an edge is or what a texture is. It only needs to learn which combination of already-known features corresponds to each class in your new task. This is why transfer learning can achieve strong performance even with just a few hundred training images.

### 9.2.2 Loading a Pre-trained Model

PyTorch provides pre-trained models through `torchvision.models`. Each model comes with weights trained on ImageNet.

```python
import torch
import torchvision.models as models

# Load a pre-trained ResNet-18 (18 layers, ~11M parameters).
# The 'weights' parameter specifies which pre-trained weights to use.
# IMAGENET1K_V1 means weights trained on ImageNet (1000 classes, version 1).
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Let us examine the architecture to understand what we are working with.
# ResNet-18 has these components:
#   conv1:    Initial 7x7 convolution (3 input channels -> 64 feature maps)
#   bn1:      Batch normalization after the first convolution
#   relu:     ReLU activation
#   maxpool:  Max pooling (reduces spatial size by half)
#   layer1:   First residual block group (64 -> 64 channels, 2 residual blocks)
#   layer2:   Second group (64 -> 128 channels, 2 blocks, spatial reduction)
#   layer3:   Third group (128 -> 256 channels, 2 blocks, spatial reduction)
#   layer4:   Fourth group (256 -> 512 channels, 2 blocks, spatial reduction)
#   avgpool:  Adaptive average pooling (reduces spatial dims to 1x1)
#   fc:       Final fully connected layer (512 -> 1000 classes)

# The part we KEEP (backbone): everything except 'fc'
# The part we REPLACE: 'fc' (because our task has different classes)

print("Architecture overview:")
print(f"  Backbone output features: {model.fc.in_features}")   # 512
print(f"  Original num classes:     {model.fc.out_features}")    # 1000

# Count parameters
total = sum(p.numel() for p in model.parameters())
print(f"  Total parameters: {total:,}")                         # ~11.7M
```

### 9.2.3 Strategy 1: Feature Extraction (Freeze Backbone, Train Head Only)

This is the simplest and fastest approach. You freeze the entire pre-trained backbone (no weight updates) and only train a new classification head. The backbone acts as a fixed feature extractor, converting images into 512-dimensional feature vectors, and the new head learns to classify those vectors into your categories.

This approach is best when your dataset is very small (a few hundred to a few thousand images), your domain is visually similar to ImageNet (everyday objects, animals, scenes), or you need a quick prototype.

```python
import torch
import torch.nn as nn
import torchvision.models as models

# Step 1: Load the pre-trained model
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Step 2: FREEZE the entire backbone.
# This sets requires_grad=False for every parameter in the model,
# which means the optimizer will not update these weights.
# The pre-trained features are preserved exactly as they were learned
# on ImageNet. This is like locking a textbook's content and only
# allowing notes to be written in the margins (the new head).
for param in model.parameters():
    param.requires_grad = False

# At this point, model.parameters() with requires_grad=True is EMPTY.
# The optimizer would have nothing to update.

# Step 3: REPLACE the classification head with one suited to our task.
# The original head is nn.Linear(512, 1000) for 1000 ImageNet classes.
# We replace it with a new head for our task (e.g., 5 classes).
# The new head's parameters automatically have requires_grad=True
# (because nn.Linear creates parameters with grad tracking by default).
num_classes = 5
model.fc = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes),
)

# Verify: only the new head's parameters require gradients
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters:     {total:,}")       # ~11.7M
print(f"Trainable parameters: {trainable:,}")    # ~131K (only the new head!)
print(f"Frozen parameters:    {total - trainable:,}")
# We are training less than 2% of the total parameters.
# This is why feature extraction is so fast and works with small datasets.

# Step 4: Create the optimizer with ONLY the trainable parameters.
# Passing model.parameters() would include frozen params (wasting memory
# in the optimizer's state). Instead, filter to only trainable ones.
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3    # Can use a relatively large LR since only the new head trains
)

# Step 5: Move to device and verify with a dummy forward pass.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

dummy = torch.randn(4, 3, 224, 224, device=device)
output = model(dummy)
print(f"\nInput:  {dummy.shape}")           # [4, 3, 224, 224]
print(f"Output: {output.shape}")             # [4, 5]
```

### 9.2.4 Strategy 2: Full Fine-tuning (Train Everything with a Small LR)

Full fine-tuning allows the pre-trained backbone to adapt its features to your specific domain. The backbone features, while excellent for general images, may not be optimal for specialized domains like medical imaging, satellite imagery, or industrial defect detection. Fine-tuning lets the edge detectors, texture recognizers, and shape detectors shift slightly to become more sensitive to the patterns that matter for your specific task.

The key technique is using **differential learning rates**: a very small learning rate for the pre-trained backbone (to make only gentle adjustments) and a larger learning rate for the new classification head (which must learn from scratch). This prevents the pre-trained features from being destroyed by large updates while still allowing them to adapt.

```python
import torch
import torch.nn as nn
import torchvision.models as models

# Step 1: Load pre-trained model and replace the head
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
num_classes = 5
model.fc = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes),
)

# Step 2: All parameters are trainable (no freezing)
# But we use DIFFERENT learning rates for different parts.

# Separate the backbone parameters from the head parameters.
# In ResNet, everything except model.fc is the backbone.
backbone_params = []
head_params = []

for name, param in model.named_parameters():
    if name.startswith("fc"):
        head_params.append(param)
    else:
        backbone_params.append(param)

print(f"Backbone parameters: {sum(p.numel() for p in backbone_params):,}")
print(f"Head parameters:     {sum(p.numel() for p in head_params):,}")

# Step 3: Create optimizer with parameter groups
# (Section 4.3.5 introduced per-parameter optimizer settings)
optimizer = torch.optim.AdamW([
    {"params": backbone_params, "lr": 1e-5},    # Very small LR for backbone
    {"params": head_params, "lr": 1e-3},         # 100x larger LR for new head
], weight_decay=1e-2)

# The backbone learns 100x more slowly than the head.
# This ratio (1e-5 vs 1e-3) is a common starting point for fine-tuning.
# If the backbone features are very different from your domain,
# try a larger backbone LR (1e-4). If they are similar, try 1e-5 or even 1e-6.

print(f"\nOptimizer parameter groups:")
for i, group in enumerate(optimizer.param_groups):
    n = sum(p.numel() for p in group['params'])
    print(f"  Group {i}: lr={group['lr']}, params={n:,}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

### 9.2.5 Strategy 3: Gradual Unfreezing

A middle ground between feature extraction and full fine-tuning. You start by training only the head (all backbone frozen), then progressively unfreeze backbone layers from the deepest to the shallowest, training for a few epochs after each unfreeze. This lets the model first learn a good head, then gently adapt the deeper backbone features without disrupting the shallower (more general) features.

```python
import torch
import torch.nn as nn
import torchvision.models as models

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(512, 5)

# Freeze everything initially
for param in model.parameters():
    param.requires_grad = False

# Unfreeze only the head
for param in model.fc.parameters():
    param.requires_grad = True

def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Phase 1: Train only the head (epochs 1-5)
print(f"Phase 1 (head only): {count_trainable(model):,} trainable params")

# Phase 2: Unfreeze layer4 (the deepest backbone block)
for param in model.layer4.parameters():
    param.requires_grad = True
print(f"Phase 2 (+layer4):   {count_trainable(model):,} trainable params")

# Phase 3: Unfreeze layer3
for param in model.layer3.parameters():
    param.requires_grad = True
print(f"Phase 3 (+layer3):   {count_trainable(model):,} trainable params")

# Phase 4: Unfreeze everything
for param in model.parameters():
    param.requires_grad = True
print(f"Phase 4 (all):       {count_trainable(model):,} trainable params")
```

### 9.2.6 Complete Transfer Learning Example

Here is a complete, runnable transfer learning pipeline using CIFAR-10 as the target dataset. This demonstrates the full workflow from loading a pre-trained model to achieving strong accuracy with minimal training.

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ================================================================
# DATA
# ================================================================
# ResNet expects 224x224 images, but CIFAR-10 has 32x32.
# We resize CIFAR-10 images to 224x224 and apply ImageNet normalization.
train_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
test_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_data = torchvision.datasets.CIFAR10('./data', True, download=True, transform=train_transform)
test_data = torchvision.datasets.CIFAR10('./data', False, download=True, transform=test_transform)

# Use a smaller subset for faster demonstration
train_loader = DataLoader(train_data, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_data, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

# ================================================================
# MODEL: Pre-trained ResNet-18 with a new head
# ================================================================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Freeze backbone
for param in model.parameters():
    param.requires_grad = False

# Replace head
model.fc = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 10),
)
model = model.to(device)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable:,} (out of {sum(p.numel() for p in model.parameters()):,})")

# ================================================================
# TRAINING
# ================================================================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)

print(f"\n{'Epoch':>5} | {'Train Acc':>9} | {'Test Acc':>8} | {'Time':>6}")
print("-" * 45)

for epoch in range(5):
    start = time.time()

    model.train()
    correct, total = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    train_acc = correct / total

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    test_acc = correct / total

    elapsed = time.time() - start
    print(f"{epoch+1:5d} | {train_acc:8.1%} | {test_acc:7.1%} | {elapsed:5.1f}s")

# With transfer learning, you should see ~85-90% test accuracy in just 5 epochs,
# compared to ~65-75% for a model trained from scratch in the same time.
```

---

## 9.3 Custom Layers and Loss Functions

Sometimes the standard building blocks do not fit your problem. PyTorch makes it straightforward to create custom components that integrate seamlessly with autograd, optimizers, and the rest of the framework.

### 9.3.1 Custom Layer as an nn.Module

Any computation that has learnable parameters should be an `nn.Module` subclass. You create `nn.Parameter` objects in `__init__` (which registers them for gradient tracking and optimizer updates) and define the computation in `forward`.

```python
import torch
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    """
    A custom implementation of scaled dot-product attention,
    the core operation inside transformer models.

    This is the mechanism that allows a model to "look at" different
    parts of the input when processing each position. For example,
    when processing the word "it" in "The cat sat on the mat because
    it was soft," attention lets the model "look at" the word "mat"
    to understand what "it" refers to.

    Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k)) @ V

    This layer has NO learnable parameters — it is a pure computation.
    The learnable projections that create Q, K, and V from the input
    are in the parent MultiHeadAttention module (not shown here).
    """

    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: [batch, seq_len, d_k]
            key:   [batch, seq_len, d_k]
            value: [batch, seq_len, d_v]
            mask:  [batch, 1, seq_len] (optional, True = attend, False = ignore)

        Returns:
            output: [batch, seq_len, d_v]
            attention_weights: [batch, seq_len, seq_len]
        """
        d_k = query.size(-1)

        # Step 1: Compute attention scores.
        # Q @ K.T gives a [seq_len, seq_len] matrix of "how much should
        # position i attend to position j?"
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        # Dividing by sqrt(d_k) prevents the dot products from growing
        # too large as the dimension increases, which would push softmax
        # into regions where its gradients are tiny.

        # Step 2: Apply mask (if provided).
        # Set masked positions to -infinity so softmax assigns them ~0 probability.
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Step 3: Softmax to get attention weights (probabilities).
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Step 4: Weighted sum of values.
        output = torch.matmul(attention_weights, value)

        return output, attention_weights


# Test the custom layer
attention = ScaledDotProductAttention(dropout=0.1)
batch_size, seq_len, d_model = 2, 10, 64
q = torch.randn(batch_size, seq_len, d_model)
k = torch.randn(batch_size, seq_len, d_model)
v = torch.randn(batch_size, seq_len, d_model)

output, weights = attention(q, k, v)
print(f"Input shape:             {q.shape}")
print(f"Output shape:            {output.shape}")
print(f"Attention weights shape: {weights.shape}")
print(f"Attention weights sum:   {weights[0, 0].sum():.4f}")  # Should be ~1.0
```

### 9.3.2 Custom Layer with Learnable Parameters

When your custom layer needs learnable parameters, you wrap tensors in `nn.Parameter`. This tells PyTorch to include them in `model.parameters()`, track their gradients, and update them with the optimizer.

```python
import torch
import torch.nn as nn

class LearnablePositionalEncoding(nn.Module):
    """
    A custom layer that adds learnable position embeddings to input sequences.

    In sequence models, the order of tokens matters, but attention treats
    all positions equally. Positional encodings inject position information.
    This version uses learnable embeddings (one vector per position),
    as opposed to the fixed sinusoidal encodings in the original Transformer.

    This layer HAS learnable parameters: one embedding vector per position.
    """

    def __init__(self, max_seq_length, d_model):
        super().__init__()
        # nn.Parameter wraps a tensor and registers it as a learnable parameter.
        # It will appear in model.parameters() and be updated by the optimizer.
        # We initialize from a normal distribution with small values.
        self.position_embeddings = nn.Parameter(
            torch.randn(1, max_seq_length, d_model) * 0.02
        )
        # Shape: [1, max_seq_length, d_model]
        # The leading 1 allows broadcasting across any batch size.

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_length, d_model]

        Returns:
            x + position embeddings (same shape as input)
        """
        seq_length = x.size(1)
        # Slice the embeddings to match the actual sequence length
        # (which may be shorter than max_seq_length)
        return x + self.position_embeddings[:, :seq_length, :]


# Test the custom layer
pos_enc = LearnablePositionalEncoding(max_seq_length=512, d_model=256)

# Check that the embeddings are registered as parameters
print(f"Parameters: {sum(p.numel() for p in pos_enc.parameters()):,}")
# 512 * 256 = 131,072 learnable values

for name, param in pos_enc.named_parameters():
    print(f"  {name}: shape={param.shape}, requires_grad={param.requires_grad}")

# Use in a forward pass
x = torch.randn(4, 100, 256)   # Batch of 4, 100 tokens, 256-dim embeddings
output = pos_enc(x)
print(f"\nInput shape:  {x.shape}")
print(f"Output shape: {output.shape}")  # Same shape, but with positions added
```

### 9.3.3 Custom Loss Function with Learnable Parameters

Some advanced loss functions have learnable parameters. For example, the "Focal Loss" modulation factor could be learned, or a contrastive loss might have a learnable temperature parameter. Making the loss an `nn.Module` allows its parameters to be optimized alongside the model.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LearnableTemperatureCELoss(nn.Module):
    """
    Cross-entropy loss with a learnable temperature parameter.

    Temperature scaling controls the "sharpness" of the softmax distribution.
    A high temperature (>1) makes the distribution more uniform (softer).
    A low temperature (<1) makes it more peaked (sharper).

    Making the temperature learnable allows the model to automatically
    calibrate its confidence levels during training.
    """

    def __init__(self, initial_temperature=1.0):
        super().__init__()
        # nn.Parameter makes this a learnable value.
        # We store the log of the temperature so that the actual temperature
        # is always positive (exp of anything is positive).
        self.log_temperature = nn.Parameter(
            torch.tensor(initial_temperature).log()
        )

    @property
    def temperature(self):
        """The actual temperature (always positive)."""
        return self.log_temperature.exp()

    def forward(self, logits, targets):
        """
        Compute cross-entropy loss with temperature scaling.
        logits are divided by temperature before softmax.
        """
        scaled_logits = logits / self.temperature
        return F.cross_entropy(scaled_logits, targets)


# Usage
criterion = LearnableTemperatureCELoss(initial_temperature=1.0)

# The temperature is a learnable parameter, so include it in the optimizer!
model = nn.Linear(10, 5)
optimizer = torch.optim.Adam(
    list(model.parameters()) + list(criterion.parameters()),
    lr=1e-3
)

# Training step
x = torch.randn(32, 10)
y = torch.randint(0, 5, (32,))
loss = criterion(model(x), y)
loss.backward()
optimizer.step()

print(f"Temperature: {criterion.temperature.item():.4f}")
print(f"Loss:        {loss.item():.4f}")
```

---

## 9.4 Mixed Precision Training (AMP) — Faster Training, Less Memory

### 9.4.1 Why Mixed Precision Works

Standard training uses float32 (32-bit floating point) for all computations. Mixed precision uses float16 (16-bit) for the forward and backward passes while keeping a float32 copy of the weights for the optimizer update. This works because the forward and backward passes are tolerant of reduced precision (the noise from float16 is small compared to the inherent noise from mini-batch training), while the weight update requires float32 precision (because updates are tiny relative to the weight values, and would be lost to rounding in float16).

The benefits are significant. Float16 tensors use half the memory of float32, so you can use twice the batch size or fit twice as large a model. Modern GPU tensor cores (available on NVIDIA V100, T4, A100, RTX 3090, and newer) execute float16 matrix multiplications significantly faster than float32.

### 9.4.2 Implementing AMP in PyTorch

PyTorch's AMP is implemented through two components: `autocast` (which automatically selects the right precision for each operation) and `GradScaler` (which prevents gradient underflow in float16).

```python
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

# This only provides benefits on CUDA GPUs with tensor cores.
# On CPU or older GPUs, it runs but provides no speedup.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = nn.Sequential(
    nn.Linear(1000, 2000),
    nn.ReLU(),
    nn.Linear(2000, 1000),
    nn.ReLU(),
    nn.Linear(1000, 10),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Create the gradient scaler.
# The scaler manages the loss scaling factor that prevents float16 gradients
# from underflowing to zero. It starts with a large scale factor and
# dynamically adjusts it during training.
scaler = GradScaler()

# ================================================================
# STANDARD TRAINING STEP (for comparison)
# ================================================================
x = torch.randn(64, 1000, device=device)
y = torch.randint(0, 10, (64,), device=device)

# Without AMP:
optimizer.zero_grad()
output = model(x)                    # float32
loss = criterion(output, y)          # float32
loss.backward()                      # float32
optimizer.step()
print(f"Standard: loss={loss.item():.4f}")

# ================================================================
# MIXED PRECISION TRAINING STEP
# ================================================================
optimizer.zero_grad()

# Step 1: Forward pass inside autocast context.
# autocast automatically runs operations in float16 where safe
# (matrix multiplications, convolutions) and keeps float32 where
# needed (reductions, normalization, loss computation).
with autocast():
    output = model(x)                # Mixed: some float16, some float32
    loss = criterion(output, y)      # Loss is computed in float32

# Step 2: Backward pass with gradient scaling.
# The scaler multiplies the loss by a large factor before backward(),
# so the gradients (which are in float16) do not underflow to zero.
scaler.scale(loss).backward()

# Step 3: Optimizer step with unscaling.
# The scaler unscales the gradients (divides by the same factor) before
# the optimizer uses them. If any gradients are inf/nan (due to the scaling
# being too aggressive), the scaler skips this step and reduces the scale.
scaler.step(optimizer)

# Step 4: Update the scale factor for the next iteration.
scaler.update()

print(f"AMP:      loss={loss.item():.4f}")

# ================================================================
# The training loop pattern with AMP
# ================================================================
# for epoch in range(num_epochs):
#     for inputs, labels in train_loader:
#         inputs, labels = inputs.to(device), labels.to(device)
#
#         optimizer.zero_grad()
#
#         with autocast():                     # <-- NEW: autocast context
#             outputs = model(inputs)
#             loss = criterion(outputs, labels)
#
#         scaler.scale(loss).backward()        # <-- CHANGED: scaler.scale(loss)
#         scaler.step(optimizer)               # <-- CHANGED: scaler.step
#         scaler.update()                      # <-- NEW: update scaler
```

### 9.4.3 Measuring the Speedup

```python
import torch
import torch.nn as nn
import time
from torch.cuda.amp import autocast, GradScaler

if torch.cuda.is_available():
    device = torch.device("cuda")
    model = nn.Sequential(
        nn.Linear(2048, 4096), nn.ReLU(),
        nn.Linear(4096, 4096), nn.ReLU(),
        nn.Linear(4096, 100),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(256, 2048, device=device)
    y = torch.randint(0, 100, (256,), device=device)

    # Warmup
    for _ in range(5):
        model(x)
    torch.cuda.synchronize()

    # Standard training speed
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    standard_time = time.time() - start

    # AMP training speed
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = GradScaler()
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        optimizer.zero_grad()
        with autocast():
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    amp_time = time.time() - start

    print(f"Standard: {standard_time:.2f}s for 100 steps")
    print(f"AMP:      {amp_time:.2f}s for 100 steps")
    print(f"Speedup:  {standard_time/amp_time:.2f}x")
else:
    print("GPU not available. AMP benefits require CUDA.")
```

---

## 9.5 Multi-GPU Training — Scaling Up

When a single GPU is not enough (the model does not fit in memory, or training takes too long), you can distribute the work across multiple GPUs.

### 9.5.1 DataParallel — The Simplest Multi-GPU Approach

`nn.DataParallel` wraps your model and automatically splits each batch across available GPUs. Each GPU processes a portion of the batch independently, and the gradients are gathered and averaged on the primary GPU. It requires only a single line of code to set up.

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))

if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
    model = nn.DataParallel(model)
    # DataParallel wraps the model. The original model is at model.module.
    # When saving, use: torch.save(model.module.state_dict(), path)
    # When loading, load into the unwrapped model first, then wrap.

model = model.to("cuda")

# Usage is identical to single-GPU training.
# DataParallel handles batch splitting and gradient gathering transparently.
x = torch.randn(64, 100, device="cuda")
output = model(x)      # Batch is split across GPUs automatically
print(f"Output: {output.shape}")
```

### 9.5.2 DistributedDataParallel — The Production Approach

`DistributedDataParallel` (DDP) is more efficient than `DataParallel` because it uses a separate process per GPU (avoiding Python's Global Interpreter Lock) and synchronizes gradients more efficiently using ring-allreduce communication. DDP is the standard for production multi-GPU training and is required for multi-node (multiple machine) training.

DDP requires a process launcher and initialization code, which is more complex than DataParallel. Here is the conceptual pattern (simplified for understanding; a full DDP script involves additional boilerplate for process group initialization).

```python
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Conceptual DDP setup (the actual launch uses torchrun or torch.distributed.launch)
# Each process handles one GPU.

# def setup(rank, world_size):
#     dist.init_process_group("nccl", rank=rank, world_size=world_size)
#     torch.cuda.set_device(rank)
#
# def train(rank, world_size):
#     setup(rank, world_size)
#     model = MyModel().to(rank)
#     model = DDP(model, device_ids=[rank])
#
#     # Training loop is identical to single-GPU, but each process
#     # handles a different portion of the data.
#     for data, labels in train_loader:
#         optimizer.zero_grad()
#         output = model(data.to(rank))
#         loss = criterion(output, labels.to(rank))
#         loss.backward()         # Gradients are synchronized across GPUs here
#         optimizer.step()
#
# Launch with: torchrun --nproc_per_node=4 train.py
# This launches 4 processes, one per GPU.

print("DDP is launched via command line:")
print("  torchrun --nproc_per_node=NUM_GPUS train_script.py")
print("Each process gets its own GPU and portion of the data.")
print("Gradients are synchronized automatically during backward().")
```

For most practical purposes, if you have 1-2 GPUs, DataParallel is sufficient. If you have 4 or more GPUs, or need to train across multiple machines, use DDP.

---

## 9.6 Hands-On Code — Google Colab Cells

### Cell 1: Transfer Learning — Feature Extraction

```python
# ============================================================================
# CELL 1: Transfer learning with frozen backbone
# ============================================================================
import torch
import torch.nn as nn
import torchvision.models as models

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Freeze backbone
for param in model.parameters():
    param.requires_grad = False

# Replace head for 5-class task
model.fc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 5))

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total: {total:,}, Trainable: {trainable:,} ({trainable/total:.1%})")

# Verify
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
dummy = torch.randn(2, 3, 224, 224, device=device)
print(f"Output shape: {model(dummy).shape}")
```

### Cell 2: Transfer Learning — Full Fine-tuning with Differential LR

```python
# ============================================================================
# CELL 2: Full fine-tuning with different learning rates
# ============================================================================
import torch
import torch.nn as nn
import torchvision.models as models

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(512, 5)

backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc")]
head_params = [p for n, p in model.named_parameters() if n.startswith("fc")]

optimizer = torch.optim.AdamW([
    {"params": backbone_params, "lr": 1e-5},
    {"params": head_params, "lr": 1e-3},
], weight_decay=1e-2)

for i, group in enumerate(optimizer.param_groups):
    n_params = sum(p.numel() for p in group['params'])
    print(f"Group {i}: lr={group['lr']}, params={n_params:,}")
```

### Cell 3: Custom Layer with Learnable Parameters

```python
# ============================================================================
# CELL 3: Building and testing a custom nn.Module layer
# ============================================================================
import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention: learns which channels matter."""
    def __init__(self, num_channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Linear(num_channels, num_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(num_channels // reduction, num_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        weights = self.squeeze(x).view(b, c)
        weights = self.excite(weights).view(b, c, 1, 1)
        return x * weights

# Test
attn = ChannelAttention(64)
x = torch.randn(4, 64, 16, 16)
out = attn(x)
print(f"Input:  {x.shape}")
print(f"Output: {out.shape}")
print(f"Params: {sum(p.numel() for p in attn.parameters()):,}")
```

### Cell 4: Mixed Precision Training

```python
# ============================================================================
# CELL 4: AMP (Automatic Mixed Precision) training example
# ============================================================================
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = nn.Sequential(
    nn.Linear(500, 1000), nn.ReLU(),
    nn.Linear(1000, 500), nn.ReLU(),
    nn.Linear(500, 10),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
x = torch.randn(128, 500, device=device)
y = torch.randint(0, 10, (128,), device=device)

if device.type == "cuda":
    from torch.cuda.amp import autocast, GradScaler
    scaler = GradScaler()

    for step in range(10):
        optimizer.zero_grad()
        with autocast():
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 3 == 0:
            print(f"Step {step}: loss={loss.item():.4f}, scale={scaler.get_scale():.0f}")
else:
    for step in range(10):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if step % 3 == 0:
            print(f"Step {step}: loss={loss.item():.4f} (no AMP on CPU)")
```

---

## 9.7 Section 9 Summary — What You Learned and Why It Matters

**Transfer learning** is the single most impactful technique in practical deep learning. Instead of training from random weights, you start with a model pre-trained on a large dataset (like ImageNet) and adapt it to your specific task. This gives you better accuracy, faster training, and the ability to work with small datasets. The three strategies are feature extraction (freeze backbone, train only the head), full fine-tuning (train everything with differential learning rates), and gradual unfreezing (progressively unlock layers). For most image tasks, transfer learning with a pre-trained ResNet, EfficientNet, or ViT is the recommended starting point. Training from scratch should only be done when your domain is radically different from ImageNet (medical imaging sometimes, but even there transfer learning usually helps) or when you have a massive dataset.

**Custom layers and loss functions** extend PyTorch's building blocks for problems that do not fit standard components. Any computation with learnable parameters becomes an `nn.Module` subclass with `nn.Parameter` attributes. Any differentiable computation can be a loss function (autograd tracks all tensor operations). Custom components integrate seamlessly with optimizers, device transfer, state dict saving, and the rest of the PyTorch ecosystem because they follow the same `nn.Module` protocol.

**Mixed precision training (AMP)** uses float16 for the forward and backward passes and float32 for weight updates. This provides 1.5x to 3x speedup and 50% memory reduction on modern NVIDIA GPUs with tensor cores. The implementation requires only three additions to the standard training loop: an `autocast()` context around the forward pass, a `GradScaler` that scales the loss before backward and unscales before the optimizer step, and a `scaler.update()` call after each step. AMP is essentially free performance and should be used whenever training on a compatible GPU.

**Multi-GPU training** distributes computation across multiple GPUs. `DataParallel` is the simplest approach (one line of code) but is less efficient due to Python's GIL. `DistributedDataParallel` is the production standard, using separate processes per GPU and efficient gradient synchronization. For 1-2 GPUs, DataParallel is adequate. For 4 or more GPUs or multi-machine training, DDP is required.

In Section 10, the final section, we will deploy a trained model as a REST API using FastAPI. Everything you have learned — from tensors (Section 1) to saving models (Section 8) to transfer learning (Section 9) — comes together in a production-ready inference server.

---

*End of Section 9. Proceed to Section 10: Production Deployment with FastAPI when ready.*
