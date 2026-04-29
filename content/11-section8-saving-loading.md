# The Complete PyTorch Learning Guide
## Section 8: Saving, Loading, and Exporting Models

---

# SECTION 8: Saving, Loading, and Exporting Models

Training a neural network can take hours, days, or even weeks. If your computer crashes, your Colab session times out, or you simply want to use the model tomorrow, you need to save it to disk. Beyond crash recovery, saving and loading models is essential for sharing trained models with colleagues, deploying models to production servers, resuming training from a checkpoint after an interruption, and comparing different versions of a model.

This section covers everything you need to know about persisting PyTorch models: the difference between saving weights only vs saving complete checkpoints, how to resume interrupted training seamlessly, how to export models for deployment in non-Python environments, and the common pitfalls that cause "I saved my model but I cannot load it" errors.

By the end of this section, you will be able to save any trained model, load it in any context (same machine, different machine, different PyTorch version), and prepare it for the FastAPI deployment we will build in Section 10.

---

## 8.1 Jargon Buster — Serialization Terminology

**Serialization**: The process of converting an in-memory object (like a PyTorch model with all its weight tensors) into a byte stream that can be written to a file on disk. **Deserialization** is the reverse: reading the byte stream from disk and reconstructing the original object in memory. When someone says "save a model," they mean serialize it. When they say "load a model," they mean deserialize it.

**State Dictionary (state_dict)**: A Python dictionary that maps each parameter name (like `"layer1.weight"` or `"layer2.bias"`) to its tensor value. Every `nn.Module` has a `state_dict()` method that returns this dictionary. The state dict contains ONLY the learned parameter values, not the model architecture (the class definition, layer types, or layer sizes). This is the recommended way to save models in PyTorch because it is architecture-independent — you can load a state dict into any model class that has the same parameter names and shapes.

**Checkpoint**: A snapshot of the complete training state at a specific point in time. A checkpoint contains the model's state dict, the optimizer's state dict (which includes momentum buffers, learning rate state, and other optimizer-internal variables), the current epoch number, the current loss or accuracy, and any other information needed to resume training exactly where you left off. Checkpoints are larger than bare state dicts because they include optimizer state, but they enable seamless training resumption.

**Pickle**: Python's built-in serialization format. `torch.save()` uses pickle under the hood to serialize Python objects (including tensors) to bytes. This means that any Python object that pickle can handle, `torch.save()` can save — including dictionaries, lists, and custom objects. The downside is that pickle files are Python-specific and version-sensitive; loading a pickle file requires having the same class definitions available.

**ONNX (Open Neural Network Exchange)**: An open standard format for representing machine learning models. Exporting a PyTorch model to ONNX creates a file that can be loaded and run by any ONNX-compatible runtime (ONNX Runtime, TensorRT, CoreML, etc.) without needing Python or PyTorch installed. ONNX export is the standard path for deploying models in production environments where Python overhead is unacceptable, such as mobile devices, embedded systems, or high-throughput servers.

**TorchScript**: PyTorch's own mechanism for converting a Python model into a serialized, optimizable representation that can be loaded and run without a Python interpreter. TorchScript models can be loaded in C++ applications, which is useful for deployment in environments where Python is not available. TorchScript is an alternative to ONNX for PyTorch-specific deployment.

**Weights**: Informal shorthand for "the model's learned parameters." When someone says "save the weights," they mean save the state dict. When they say "load pre-trained weights," they mean load a state dict from a model that was trained on a large dataset (like ImageNet).

**Model Artifact**: A general term for any file produced during or after training that is needed for deployment: the model weights file, the configuration file, the class name mapping, the normalization statistics, and any other metadata. A complete model artifact bundle contains everything needed to make predictions on new data without access to the training code or training data.

---

## 8.2 Saving and Loading State Dictionaries — The Recommended Approach

### 8.2.1 Why State Dicts Are Recommended Over Saving the Entire Model

PyTorch offers two approaches to saving: saving just the state dict (the parameter values) or saving the entire model object. The PyTorch documentation strongly recommends saving the state dict, and here is why.

When you save the entire model with `torch.save(model, path)`, PyTorch uses pickle to serialize the entire Python object, including its class definition reference. When you load it, pickle needs to find that exact class definition in the same module path. If you rename the file, move the class to a different module, or refactor your code in any way, loading will fail with an `ImportError` or `AttributeError`. This makes the saved file brittle and tightly coupled to your code structure.

When you save just the state dict with `torch.save(model.state_dict(), path)`, you save a plain dictionary of tensor values. To load it, you first create a fresh model instance (using whatever code you have now), then load the parameter values into it. This works even if you have refactored your code, because the state dict does not depend on where the class is defined — it only depends on the parameter names and shapes matching.

### 8.2.2 Saving a State Dict

```python
import torch
import torch.nn as nn

# Define and "train" a model (using random weights as a stand-in)
class MyModel(nn.Module):
    def __init__(self, input_size=20, hidden_size=64, num_classes=5):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = MyModel()

# Examine the state dict before saving.
# It is an OrderedDict mapping parameter names to tensors.
print("State dict keys:")
for key, value in model.state_dict().items():
    print(f"  {key:20s} shape={str(value.shape):20s} dtype={value.dtype}")
# Output:
#   fc1.weight           shape=torch.Size([64, 20])  dtype=torch.float32
#   fc1.bias             shape=torch.Size([64])       dtype=torch.float32
#   fc2.weight           shape=torch.Size([5, 64])    dtype=torch.float32
#   fc2.bias             shape=torch.Size([5])         dtype=torch.float32

# Save the state dict to a file.
# The .pth extension is the PyTorch convention (some use .pt instead).
# Both are valid; the extension is purely conventional.
save_path = "my_model_weights.pth"
torch.save(model.state_dict(), save_path)

print(f"\nModel saved to '{save_path}'")

# Check the file size
import os
file_size = os.path.getsize(save_path)
print(f"File size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
```

The saved file contains only the tensor values (the numbers), not the model architecture. It is a dictionary that looks like `{"fc1.weight": tensor(...), "fc1.bias": tensor(...), "fc2.weight": tensor(...), "fc2.bias": tensor(...)}`. This file is typically small for simple models (a few KB to a few MB) and large for big models (hundreds of MB to several GB for models like ResNet or BERT).

### 8.2.3 Loading a State Dict

To load a saved state dict, you must first create a model instance with the same architecture (same layer names, same layer sizes), then call `load_state_dict()` to fill in the parameter values from the saved file.

```python
import torch
import torch.nn as nn

# Step 1: Create a NEW model instance with the SAME architecture.
# This is a fresh model with random weights — it has not seen the saved values yet.
# The class definition must match the one used during saving: same layers,
# same names, same sizes. The actual Python file can be different.
model = MyModel(input_size=20, hidden_size=64, num_classes=5)

# At this point, model has random weights (just initialized).
print("Before loading:")
print(f"  fc1.weight[0,:3] = {model.fc1.weight.data[0, :3]}")

# Step 2: Load the state dict from disk.
# torch.load() deserializes the file back into a Python dictionary.
# The map_location parameter controls where the tensors are loaded.
# If the model was saved on GPU but you are loading on CPU (or vice versa),
# map_location handles the device mapping.
state_dict = torch.load(
    "my_model_weights.pth",
    map_location="cpu"          # Load to CPU regardless of where it was saved
    # Other options:
    # map_location="cuda:0"     # Load directly to GPU 0
    # map_location=device       # Load to your current device variable
)

# Step 3: Apply the loaded state dict to the model.
# This replaces the random weights with the saved (trained) weights.
model.load_state_dict(state_dict)

print("\nAfter loading:")
print(f"  fc1.weight[0,:3] = {model.fc1.weight.data[0, :3]}")
# The values are now the same as when the model was saved.

# Step 4: Set the model to evaluation mode for inference.
# (Section 2.6 explained why this matters: it disables dropout
# and switches batchnorm to use running statistics.)
model.eval()

# Now the model is ready for inference:
dummy_input = torch.randn(1, 20)
with torch.no_grad():
    output = model(dummy_input)
print(f"\nPrediction shape: {output.shape}")
print(f"Predicted class: {output.argmax(dim=1).item()}")
```

### 8.2.4 The map_location Parameter — Handling Device Mismatches

A common scenario: you train on a machine with a GPU and save the model, then want to load it on a machine without a GPU (or on a different GPU). Without `map_location`, loading fails because the saved tensors reference a CUDA device that does not exist on the loading machine.

```python
import torch

# Scenario: model was saved on GPU, loading on CPU
# Without map_location, this would fail with:
# RuntimeError: Attempting to deserialize object on a CUDA device but
# torch.cuda.is_available() is False.

# Solution: always specify map_location when loading
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state_dict = torch.load("my_model_weights.pth", map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)

# Best practice: always use map_location=device in your loading code.
# This makes your code portable across any hardware configuration.
```

### 8.2.5 Strict vs Non-Strict Loading

By default, `load_state_dict()` uses `strict=True`, which means every key in the state dict must match exactly with the model's parameters. If there are missing keys or unexpected keys, it raises an error. This strictness is a safety feature that prevents silently loading the wrong weights.

However, there are legitimate scenarios where you want a non-strict load, most commonly in transfer learning where you load pre-trained weights but have added or removed some layers.

```python
import torch
import torch.nn as nn

# Original model (what was saved)
class OriginalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(20, 64)
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        return self.classifier(torch.relu(self.backbone(x)))

# New model (has a different classifier head)
class NewModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(20, 64)       # Same as original
        self.dropout = nn.Dropout(0.3)           # NEW layer (not in saved weights)
        self.classifier = nn.Linear(64, 5)       # DIFFERENT size (5 classes vs 10)

    def forward(self, x):
        x = torch.relu(self.backbone(x))
        x = self.dropout(x)
        return self.classifier(x)

# Save the original model's weights
original = OriginalModel()
torch.save(original.state_dict(), "original_weights.pth")

# Try to load into the new model with strict=True (default)
new_model = NewModel()
saved_state = torch.load("original_weights.pth", map_location="cpu")

try:
    new_model.load_state_dict(saved_state, strict=True)
except RuntimeError as e:
    print(f"Strict loading failed (expected):\n  {e}\n")

# Load with strict=False: loads only the matching keys, ignores the rest
missing, unexpected = new_model.load_state_dict(saved_state, strict=False)
print(f"Missing keys (in model but not in saved file):  {missing}")
print(f"Unexpected keys (in saved file but not in model): {unexpected}")
# Missing: dropout and new classifier weights (they keep their random values)
# Unexpected: old classifier weights (they are ignored)
# The backbone weights ARE loaded successfully because the names and shapes match.
```

This pattern is the foundation of transfer learning (covered in Section 9): you load a pre-trained backbone with matching weights and let the new classification head train from scratch.

---

## 8.3 Saving Complete Checkpoints — Resuming Interrupted Training

A state dict saves only the model parameters. But to resume training seamlessly after an interruption (Colab timeout, server crash, deliberate pause), you need to save everything: the model state, the optimizer state (momentum buffers, adaptive learning rates), the scheduler state, the current epoch, the best validation score, and the training history. This complete package is called a **checkpoint**.

### 8.3.1 Why the Optimizer State Matters

The optimizer maintains internal state that affects how weights are updated. For SGD with momentum, this includes the velocity (running average of past gradients) for each parameter. For Adam, this includes both the first moment (gradient mean) and second moment (gradient variance) for each parameter, plus the step count for bias correction. If you resume training without restoring the optimizer state, the optimizer starts from scratch, which causes a spike in the learning rate effect and can destabilize training.

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 5)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Do a few training steps so the optimizer builds up internal state
for _ in range(10):
    loss = model(torch.randn(32, 10)).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Examine the optimizer's state dict
opt_state = optimizer.state_dict()
print("Optimizer state dict keys:")
print(f"  Top-level keys: {list(opt_state.keys())}")
# ['state', 'param_groups']

print(f"\n  Number of parameter states: {len(opt_state['state'])}")
# One state entry per parameter tensor

# Each parameter's state contains Adam's internal buffers:
first_param_state = opt_state['state'][0]
print(f"  Per-parameter state keys: {list(first_param_state.keys())}")
# ['step', 'exp_avg', 'exp_avg_sq']
# step:       how many updates this parameter has received
# exp_avg:    first moment (running mean of gradients) — same shape as the parameter
# exp_avg_sq: second moment (running mean of squared gradients) — same shape as parameter

print(f"  step: {first_param_state['step']}")
print(f"  exp_avg shape: {first_param_state['exp_avg'].shape}")
# If you don't save and restore this state, Adam "forgets" the gradient
# history it has built up, which can cause unstable training when you resume.
```

### 8.3.2 Saving a Complete Checkpoint

```python
import torch
import torch.nn as nn

# Assume these exist from your training loop:
# model, optimizer, scheduler, epoch, best_val_acc, history

model = nn.Linear(20, 5)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

# Simulate some training
epoch = 15
best_val_acc = 0.847
history = {"train_loss": [2.1, 1.5, 1.2], "val_loss": [2.3, 1.7, 1.4]}

# Save EVERYTHING needed to resume training
checkpoint = {
    # Model weights (the learned parameters)
    "model_state_dict": model.state_dict(),

    # Optimizer state (momentum buffers, adaptive LR state, step counts)
    "optimizer_state_dict": optimizer.state_dict(),

    # Scheduler state (current step, last LR values)
    "scheduler_state_dict": scheduler.state_dict(),

    # Training progress metadata
    "epoch": epoch,
    "best_val_acc": best_val_acc,
    "history": history,

    # Any other info you want to preserve
    "config": {
        "learning_rate": 1e-3,
        "batch_size": 64,
        "architecture": "Linear(20, 5)",
    },
}

# Save the checkpoint
checkpoint_path = "checkpoint_epoch15.pth"
torch.save(checkpoint, checkpoint_path)
print(f"Checkpoint saved to '{checkpoint_path}'")

import os
size_mb = os.path.getsize(checkpoint_path) / 1e6
print(f"File size: {size_mb:.2f} MB")
```

### 8.3.3 Resuming Training from a Checkpoint

This code shows how to load a checkpoint and continue training exactly where you left off, as if the interruption never happened.

```python
import torch
import torch.nn as nn

# Step 1: Create fresh model, optimizer, and scheduler
# (same architecture and hyperparameters as before)
model = nn.Linear(20, 5)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

# Step 2: Load the checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("checkpoint_epoch15.pth", map_location=device)

# Step 3: Restore ALL state
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
start_epoch = checkpoint["epoch"] + 1    # Resume from the NEXT epoch
best_val_acc = checkpoint["best_val_acc"]
history = checkpoint["history"]

model = model.to(device)

print(f"Resumed from epoch {checkpoint['epoch']}")
print(f"Best val accuracy so far: {best_val_acc:.1%}")
print(f"Current learning rate: {optimizer.param_groups[0]['lr']:.6f}")
print(f"Training history length: {len(history['train_loss'])} epochs recorded")

# Step 4: Continue the training loop from where you left off
# for epoch in range(start_epoch, total_epochs):
#     train_loss, train_acc = train_one_epoch(model, train_loader, ...)
#     val_loss, val_acc = evaluate(model, val_loader, ...)
#     scheduler.step()
#     ... (same training loop as before)
```

The key insight is that `start_epoch` is set to `checkpoint["epoch"] + 1`, so the training loop picks up at the next epoch after the one that was saved. The optimizer has its momentum buffers restored, the scheduler knows what epoch it is on (so the learning rate schedule continues smoothly), and the best validation accuracy is preserved (so early stopping works correctly across interruptions).

### 8.3.4 Checkpoint Management — Saving the Best Model During Training

In a real training loop, you typically save two types of checkpoints: the latest checkpoint (overwritten each epoch, for crash recovery) and the best checkpoint (saved whenever the validation metric improves, for final deployment).

```python
import torch
import torch.nn as nn
import os

def save_checkpoint(state, is_best, checkpoint_dir="checkpoints"):
    """
    Save a training checkpoint and optionally copy it as the best model.

    Args:
        state: Dictionary containing model_state_dict, optimizer_state_dict,
               epoch, metrics, and any other training state.
        is_best: Whether this checkpoint has the best validation performance so far.
        checkpoint_dir: Directory to save checkpoints in.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Always save the latest checkpoint (for crash recovery)
    latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
    torch.save(state, latest_path)

    # If this is the best model so far, save a separate copy
    if is_best:
        best_path = os.path.join(checkpoint_dir, "best_model.pth")
        torch.save(state, best_path)
        print(f"  New best model saved (val_acc={state.get('val_acc', 'N/A')})")


# Usage inside a training loop:
# for epoch in range(num_epochs):
#     train_loss, train_acc = train_one_epoch(...)
#     val_loss, val_acc = evaluate(...)
#
#     is_best = val_acc > best_val_acc
#     if is_best:
#         best_val_acc = val_acc
#
#     save_checkpoint({
#         "epoch": epoch,
#         "model_state_dict": model.state_dict(),
#         "optimizer_state_dict": optimizer.state_dict(),
#         "scheduler_state_dict": scheduler.state_dict(),
#         "train_loss": train_loss,
#         "val_acc": val_acc,
#         "best_val_acc": best_val_acc,
#     }, is_best=is_best)
```

---

## 8.4 Saving for Inference Only — Lightweight Deployment

When you are done training and only need the model for making predictions (inference), you do not need the optimizer state, scheduler state, or training history. A bare state dict is sufficient and produces a much smaller file.

### 8.4.1 The Minimal Inference Bundle

For deployment, you typically need the model weights plus some metadata that tells the deployment code how to recreate the model and preprocess the input data.

```python
import torch
import torch.nn as nn
import json

# Assume model is trained and evaluated

model = nn.Sequential(
    nn.Linear(20, 64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, 5),
)

# Save model weights
torch.save(model.state_dict(), "model_weights.pth")

# Save model metadata (everything needed to recreate the model and preprocess inputs)
metadata = {
    "architecture": "Sequential(Linear(20,64), ReLU, Dropout(0.3), Linear(64,5))",
    "input_size": 20,
    "num_classes": 5,
    "class_names": ["airplane", "automobile", "bird", "cat", "deer"],

    # Normalization parameters (computed from training data)
    # The deployment code needs these to preprocess new inputs the same way
    "normalization": {
        "mean": [0.0] * 20,     # Replace with actual training set means
        "std": [1.0] * 20,      # Replace with actual training set stds
    },

    # Training metadata (for documentation and reproducibility)
    "training": {
        "epochs": 50,
        "best_val_accuracy": 0.923,
        "optimizer": "AdamW",
        "learning_rate": 0.001,
    },
}

with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("Saved: model_weights.pth + model_metadata.json")
print("These two files are your complete deployment bundle.")
```

### 8.4.2 Loading for Inference

```python
import torch
import torch.nn as nn
import json

# Step 1: Load metadata to know how to build the model
with open("model_metadata.json", "r") as f:
    metadata = json.load(f)

# Step 2: Recreate the model architecture (must match what was saved)
model = nn.Sequential(
    nn.Linear(metadata["input_size"], 64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, metadata["num_classes"]),
)

# Step 3: Load the trained weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state_dict = torch.load("model_weights.pth", map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)

# Step 4: Set to evaluation mode (CRITICAL for inference)
# This disables dropout and switches batchnorm to running statistics.
# Forgetting this line means your model will produce different results
# every time you run it (due to random dropout), and batchnorm will
# use batch statistics instead of the stable running statistics.
model.eval()

# Step 5: Make predictions
class_names = metadata["class_names"]
norm_mean = torch.tensor(metadata["normalization"]["mean"])
norm_std = torch.tensor(metadata["normalization"]["std"])

# Simulate a new input sample
raw_input = torch.randn(1, metadata["input_size"])

# Preprocess the same way as training data
normalized_input = (raw_input - norm_mean) / norm_std
normalized_input = normalized_input.to(device)

# Predict
with torch.no_grad():
    logits = model(normalized_input)
    probs = torch.softmax(logits, dim=1)
    confidence, predicted_class = probs.max(dim=1)

print(f"Predicted: {class_names[predicted_class.item()]}")
print(f"Confidence: {confidence.item():.1%}")
```

---

## 8.5 Exporting to ONNX — Cross-Platform Deployment

ONNX (Open Neural Network Exchange) is an open standard that allows you to export a PyTorch model into a format that can be loaded and run by non-Python runtimes. This is important for deployment scenarios where Python overhead is unacceptable (mobile apps, embedded devices, high-throughput servers) or where you need to use a different framework's inference engine (TensorRT for NVIDIA optimization, CoreML for Apple devices, OpenVINO for Intel hardware).

### 8.5.1 Exporting a Model to ONNX

The ONNX export process works by tracing the model: PyTorch runs a dummy input through the model, records all the operations that occur, and converts them into the ONNX operation set. This means the model must be able to run on the dummy input (all shapes must be correct).

```python
import torch
import torch.nn as nn

# Define and "train" a model
class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 64),
            nn.ReLU(),
            nn.Linear(64, 5),
        )

    def forward(self, x):
        return self.net(x)

model = SimpleClassifier()
model.eval()   # ALWAYS set to eval mode before exporting

# Create a dummy input with the correct shape.
# ONNX export traces the model using this input to discover the computation graph.
# The batch dimension can be marked as dynamic (variable) below.
dummy_input = torch.randn(1, 20)

# Export to ONNX
onnx_path = "model.onnx"
torch.onnx.export(
    model,                          # The PyTorch model
    dummy_input,                    # A sample input (for tracing the graph)
    onnx_path,                      # Output file path

    # Mark the batch dimension as dynamic so the ONNX model can accept
    # any batch size, not just the size used in the dummy input.
    input_names=["input"],          # Name for the input in the ONNX graph
    output_names=["output"],        # Name for the output
    dynamic_axes={
        "input": {0: "batch_size"},   # Dimension 0 of input is variable
        "output": {0: "batch_size"},  # Dimension 0 of output is variable
    },
    opset_version=17,               # ONNX operator set version (17 is widely supported)
)

print(f"Model exported to '{onnx_path}'")
import os
print(f"ONNX file size: {os.path.getsize(onnx_path)/1024:.1f} KB")
```

### 8.5.2 Running the ONNX Model with ONNX Runtime

ONNX Runtime is a high-performance inference engine that can load and run ONNX models. It is faster than PyTorch for inference because it applies graph optimizations (operator fusion, memory planning) that PyTorch's eager execution mode does not.

```python
# pip install onnxruntime
import numpy as np

try:
    import onnxruntime as ort

    # Create an inference session from the ONNX file
    session = ort.InferenceSession("model.onnx")

    # Prepare input (ONNX Runtime uses NumPy arrays, not PyTorch tensors)
    input_data = np.random.randn(1, 20).astype(np.float32)

    # Run inference
    # The input name must match what we specified during export ("input")
    outputs = session.run(
        None,                                    # None = return all outputs
        {"input": input_data}                    # Input dictionary
    )

    output_array = outputs[0]                    # First (and only) output
    predicted_class = np.argmax(output_array, axis=1)

    print(f"ONNX Runtime output shape: {output_array.shape}")
    print(f"Predicted class: {predicted_class}")

    # Compare with PyTorch output to verify correctness
    import torch
    model = SimpleClassifier()
    model.eval()
    with torch.no_grad():
        pt_output = model(torch.tensor(input_data)).numpy()

    max_diff = np.max(np.abs(output_array - pt_output))
    print(f"Max difference between PyTorch and ONNX: {max_diff:.8f}")
    # Should be very small (< 1e-6), confirming the export is correct.

except ImportError:
    print("Install onnxruntime: pip install onnxruntime")
```

---

## 8.6 TorchScript — PyTorch's Native Export Format

TorchScript is PyTorch's built-in mechanism for serializing models into a format that can be loaded without the original Python class definition. Unlike state dicts (which require you to recreate the model class before loading), a TorchScript model is self-contained — it includes both the architecture and the weights in a single file.

### 8.6.1 Tracing vs Scripting

TorchScript offers two conversion methods. **Tracing** runs a dummy input through the model and records the operations. It works for models with no data-dependent control flow (no if/else that depends on the input values). **Scripting** analyzes the Python source code and compiles it directly, handling control flow correctly.

```python
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(20, 5)

    def forward(self, x):
        return self.linear(x)

model = MyModel()
model.eval()

# Method 1: Tracing (simpler, works for most models)
dummy_input = torch.randn(1, 20)
traced_model = torch.jit.trace(model, dummy_input)
traced_model.save("traced_model.pt")
print(f"Traced model saved. Size: {os.path.getsize('traced_model.pt')/1024:.1f} KB")

# Method 2: Scripting (handles control flow)
scripted_model = torch.jit.script(model)
scripted_model.save("scripted_model.pt")
print(f"Scripted model saved.")

# Loading a TorchScript model (no class definition needed!)
loaded = torch.jit.load("traced_model.pt")
output = loaded(torch.randn(1, 20))
print(f"TorchScript output: {output.shape}")
```

The key advantage of TorchScript over state dicts is that loading does not require the original class definition. You can ship the `.pt` file to a different machine that has PyTorch installed but does not have your model code, and it will work. This is useful for sharing models between teams.

---

## 8.7 Common Pitfalls and Best Practices

### 8.7.1 Pitfall: Forgetting model.eval() After Loading

This is the most common deployment bug. If you load a model and make predictions without calling `model.eval()`, dropout layers will randomly zero neurons (giving different predictions each time) and batchnorm layers will use batch statistics instead of the stable running statistics.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(10, 20),
    nn.Dropout(0.5),     # Random during training, disabled during eval
    nn.Linear(20, 5),
)

x = torch.randn(1, 10)

# WRONG: model is in training mode (default)
model.train()
results_wrong = [model(x).detach() for _ in range(3)]
print("Training mode (WRONG for inference):")
for i, r in enumerate(results_wrong):
    print(f"  Run {i}: {r[0, :3].tolist()}")
# Different values each time because dropout is active!

# CORRECT: set to eval mode
model.eval()
results_correct = [model(x).detach() for _ in range(3)]
print("\nEval mode (CORRECT for inference):")
for i, r in enumerate(results_correct):
    print(f"  Run {i}: {r[0, :3].tolist()}")
# Same values every time because dropout is disabled.
```

### 8.7.2 Pitfall: Size Mismatch When Loading State Dict

This occurs when the model architecture does not match the saved weights. The error message tells you exactly which parameter has the wrong shape.

```python
import torch
import torch.nn as nn

# Saved model had hidden_size=64
original = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 5))
torch.save(original.state_dict(), "original.pth")

# Trying to load into a model with hidden_size=128
different = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 5))
try:
    different.load_state_dict(torch.load("original.pth", map_location="cpu"))
except RuntimeError as e:
    print(f"Size mismatch error:\n  {e}")
    # The error will say something like:
    # "size mismatch for 0.weight: copying a param with shape [64, 20]
    #  from checkpoint, the shape in current model is [128, 20]."

# Fix: ensure the model architecture matches exactly.
# If you changed the architecture intentionally, use strict=False
# and accept that mismatched layers will keep their random values.
```

### 8.7.3 Best Practice: Version and Reproducibility Metadata

Always save enough metadata to reproduce the training process. Include the PyTorch version, the random seed, the data preprocessing parameters, and the model configuration.

```python
import torch
import sys

reproducibility_info = {
    "pytorch_version": torch.__version__,
    "python_version": sys.version,
    "cuda_available": torch.cuda.is_available(),
    "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    "random_seed": 42,
    "model_config": {
        "input_size": 20,
        "hidden_sizes": [128, 64],
        "num_classes": 5,
        "dropout": 0.3,
    },
    "training_config": {
        "optimizer": "AdamW",
        "lr": 1e-3,
        "weight_decay": 1e-2,
        "batch_size": 64,
        "epochs_trained": 50,
    },
    "normalization": {
        "mean": [0.0] * 20,
        "std": [1.0] * 20,
    },
}

# Save alongside the model
import json
with open("training_info.json", "w") as f:
    json.dump(reproducibility_info, f, indent=2)
print("Reproducibility metadata saved.")
```

---

## 8.8 Hands-On Code — Google Colab Cells

### Cell 1: Save and Load State Dict

```python
# ============================================================================
# CELL 1: Save and load model weights (state dict)
# ============================================================================
import torch
import torch.nn as nn

# Build and "train" a model
model = nn.Sequential(
    nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 5),
)

# Record a weight value before saving
original_weight = model[0].weight.data[0, 0].item()
print(f"Original weight[0,0]: {original_weight:.6f}")

# Save
torch.save(model.state_dict(), "model.pth")
print("Model saved.\n")

# Load into a FRESH model (simulating a new Python session)
fresh_model = nn.Sequential(
    nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 5),
)
print(f"Fresh model weight[0,0] (random): {fresh_model[0].weight.data[0, 0].item():.6f}")

fresh_model.load_state_dict(torch.load("model.pth", map_location="cpu"))
print(f"After loading weight[0,0]:        {fresh_model[0].weight.data[0, 0].item():.6f}")
print(f"Matches original: {fresh_model[0].weight.data[0, 0].item() == original_weight}")
```

### Cell 2: Complete Checkpoint Save/Resume

```python
# ============================================================================
# CELL 2: Save and resume training from a checkpoint
# ============================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)

# --- Setup ---
X = torch.randn(500, 10)
Y = (X @ torch.randn(10, 3)).argmax(1)
loader = DataLoader(TensorDataset(X, Y), batch_size=64, shuffle=True)

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
criterion = nn.CrossEntropyLoss()

# --- Train for 5 epochs, then save checkpoint ---
print("Phase 1: Training epochs 1-5")
for epoch in range(5):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        criterion(model(xb), yb).backward()
        optimizer.step()
    scheduler.step()
    acc = (model(X).argmax(1) == Y).float().mean()
    print(f"  Epoch {epoch+1}: acc={acc:.1%}, lr={optimizer.param_groups[0]['lr']:.5f}")

# Save checkpoint
torch.save({
    "epoch": 5,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
}, "checkpoint.pth")
print("\nCheckpoint saved at epoch 5.\n")

# --- Simulate restart: create fresh objects and resume ---
print("Phase 2: Resuming from checkpoint")
model2 = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=10, gamma=0.5)

ckpt = torch.load("checkpoint.pth", map_location="cpu")
model2.load_state_dict(ckpt["model_state_dict"])
opt2.load_state_dict(ckpt["optimizer_state_dict"])
sched2.load_state_dict(ckpt["scheduler_state_dict"])
start = ckpt["epoch"]

for epoch in range(start, start + 5):
    model2.train()
    for xb, yb in loader:
        opt2.zero_grad()
        criterion(model2(xb), yb).backward()
        opt2.step()
    sched2.step()
    acc = (model2(X).argmax(1) == Y).float().mean()
    print(f"  Epoch {epoch+1}: acc={acc:.1%}, lr={opt2.param_groups[0]['lr']:.5f}")

print(f"\nTraining seamlessly continued from epoch {start+1} to {start+5}.")
```

### Cell 3: ONNX Export and Inference

```python
# ============================================================================
# CELL 3: Export to ONNX and run with ONNX Runtime
# ============================================================================
import torch
import torch.nn as nn
import numpy as np

# Model
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 5))
model.eval()

# Export to ONNX
dummy = torch.randn(1, 10)
torch.onnx.export(
    model, dummy, "model.onnx",
    input_names=["features"],
    output_names=["logits"],
    dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)
print("Exported to model.onnx")

# Compare PyTorch vs ONNX Runtime
test_input = np.random.randn(5, 10).astype(np.float32)

# PyTorch inference
with torch.no_grad():
    pt_output = model(torch.tensor(test_input)).numpy()

try:
    import onnxruntime as ort
    sess = ort.InferenceSession("model.onnx")
    ort_output = sess.run(None, {"features": test_input})[0]

    print(f"\nPyTorch output[0]:      {pt_output[0, :3]}")
    print(f"ONNX Runtime output[0]: {ort_output[0, :3]}")
    print(f"Max difference: {np.max(np.abs(pt_output - ort_output)):.8f}")
except ImportError:
    print("\nInstall onnxruntime to compare: pip install onnxruntime")
```

### Cell 4: Inference-Ready Model Bundle

```python
# ============================================================================
# CELL 4: Creating a complete deployment bundle
# ============================================================================
import torch
import torch.nn as nn
import json
import os

# --- "Trained" model ---
model = nn.Sequential(
    nn.Linear(20, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 10),
)

# --- Save everything needed for deployment ---
bundle_dir = "deployment_bundle"
os.makedirs(bundle_dir, exist_ok=True)

# 1. Model weights
torch.save(model.state_dict(), f"{bundle_dir}/weights.pth")

# 2. Metadata
metadata = {
    "model_architecture": "Linear(20,64)->BN->ReLU->Dropout->Linear(64,10)",
    "input_size": 20,
    "num_classes": 10,
    "class_names": [f"class_{i}" for i in range(10)],
    "preprocessing": {
        "normalization": "z-score",
        "mean": [0.0] * 20,
        "std": [1.0] * 20,
    },
    "pytorch_version": torch.__version__,
    "performance": {
        "test_accuracy": 0.87,
        "test_f1_macro": 0.85,
    },
}
with open(f"{bundle_dir}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# 3. ONNX export for non-Python deployment
model.eval()
torch.onnx.export(
    model, torch.randn(1, 20), f"{bundle_dir}/model.onnx",
    input_names=["input"], output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    opset_version=17,
)

# Summary
print(f"Deployment bundle created in '{bundle_dir}/':")
for f in sorted(os.listdir(bundle_dir)):
    size = os.path.getsize(f"{bundle_dir}/{f}")
    print(f"  {f:25s} {size:>10,} bytes")
print("\nThis bundle contains everything needed for Section 10 (FastAPI deployment).")
```

---

## 8.9 Section 8 Summary — What You Learned and Why It Matters

**State dictionaries** are the recommended way to save PyTorch models. A state dict is a plain dictionary mapping parameter names to tensor values. Saving with `torch.save(model.state_dict(), path)` and loading with `model.load_state_dict(torch.load(path))` is the standard pattern. State dicts are architecture-independent (you can refactor your code without breaking saved models), portable across devices (using `map_location`), and small (they contain only the numbers, not the code). Always use `strict=True` (the default) unless you intentionally want to load partial weights for transfer learning.

**Checkpoints** extend state dicts by including the optimizer state, scheduler state, epoch number, and training metrics. Checkpoints enable seamless training resumption after interruptions. The optimizer state is critical because optimizers like Adam maintain per-parameter internal buffers (gradient means and variances) that affect how weights are updated. Without restoring these, resumed training behaves differently than continuous training. Always save the latest checkpoint every epoch (for crash recovery) and the best checkpoint whenever validation performance improves (for deployment).

**ONNX export** converts a PyTorch model into a cross-platform format that can be loaded by non-Python runtimes. This is the standard path for deploying models in production environments where Python overhead is unacceptable. The export process traces the model with a dummy input, so the model must be in eval mode and the dummy input must have correct shapes. Dynamic axes allow the exported model to accept variable batch sizes.

**TorchScript** is PyTorch's native serialization format that includes both the architecture and weights in a single file. Unlike state dicts, loading a TorchScript model does not require the original class definition. Tracing works for simple models, while scripting handles control flow.

**The deployment bundle** consists of the model weights file, a metadata JSON file (containing class names, normalization statistics, architecture description, and performance metrics), and optionally an ONNX export. This bundle contains everything a deployment server (like the FastAPI app we will build in Section 10) needs to load the model and make predictions without access to the training code or training data.

**Common pitfalls** include forgetting `model.eval()` after loading (causes random predictions due to active dropout), size mismatches between the model architecture and saved weights (fix by ensuring exact match or using `strict=False`), and device mismatches when loading GPU-saved models on CPU (fix with `map_location`).

In Section 9, we cover advanced patterns: transfer learning (loading pre-trained models and fine-tuning them), custom layers, mixed-precision training, and multi-GPU strategies. In Section 10, we deploy the model as a REST API using FastAPI.

---

*End of Section 8. Proceed to Section 9: Advanced Patterns when ready.*
