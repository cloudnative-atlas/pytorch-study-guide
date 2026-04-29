# The Complete PyTorch Learning Guide
## From Inception to Deployment — A Practitioner's Journey

---

## Full Course Roadmap

This guide is structured as a 10-section learning path. Each section builds on the previous one, and by the end, you will have taken a model from a blank Python file all the way to a production REST API served through FastAPI. Every section separates **conceptual explanation** from **hands-on code**, so you understand the *why* before you touch the *how*.

**Section 1** — Foundations: Prerequisites, Tensors, and the PyTorch Mental Model  
**Section 2** — Autograd: How PyTorch Learns (Automatic Differentiation)  
**Section 3** — Building Neural Networks with `nn.Module`  
**Section 4** — The Training Loop: Loss, Optimizers, and Backpropagation  
**Section 5** — Data Pipelines: Datasets and DataLoaders  
**Section 6** — End-to-End Project: Image Classification with a CNN  
**Section 7** — Model Evaluation, Metrics, and Debugging Strategies  
**Section 8** — Saving, Loading, and Exporting Models  
**Section 9** — Advanced Patterns: Transfer Learning, Custom Layers, GPU Optimization  
**Section 10** — Production Deployment with FastAPI  

---

# SECTION 1: Foundations — Prerequisites, Tensors, and the PyTorch Mental Model

---

## 1.1 Prerequisites You Actually Need

Before writing a single line of PyTorch, there are foundational skills that will make everything click faster. These are covered in the companion guides:

**Python Fluency Guide** covers variables, data types, functions, classes with inheritance, context managers, decorators, generators, the module system, and type hints — all explained with PyTorch-relevant examples.

**Python Jargon Buster** defines every keyword, programming term, abbreviation, and dunder method you will encounter in Python and machine learning code.

**Mathematics for Deep Learning** covers the exact linear algebra (vectors, matrices, matrix multiplication, norms), calculus (derivatives, chain rule, gradient descent), and probability/statistics (distributions, entropy, cross-entropy loss) that appear in PyTorch code.

**NumPy Complete Guide** teaches array operations that map directly to PyTorch's tensor API, including the key naming differences (`axis` vs `dim`, `clip` vs `clamp`).

If any of these feel unfamiliar, work through the relevant companion guide first. The investment pays for itself many times over.

---

## 1.2 What Is PyTorch? — The Mental Model

PyTorch is an open-source machine learning framework created by Meta AI (formerly Facebook AI Research). It is the most popular framework for deep learning research and is rapidly becoming the dominant choice for production deployment as well. But at its core, PyTorch is really just two things working together.

### 1.2.1 A Tensor Computation Library (Like NumPy, but Better)

The first thing PyTorch gives you is a library for creating and manipulating multi-dimensional arrays called **tensors**. You can add them, multiply them, reshape them, slice them, and move them between CPU and GPU. If this were all PyTorch did, it would simply be "NumPy with GPU support." But it does something much more powerful.

To give you an immediate feel for how similar PyTorch and NumPy are, here is a side-by-side comparison of the same operation in both libraries.

```python
# NumPy version:
import numpy as np
np_a = np.array([1.0, 2.0, 3.0])
np_b = np.array([4.0, 5.0, 6.0])
np_result = np_a + np_b                       # [5.0, 7.0, 9.0]
np_mean = np_result.mean()                     # 7.0

# PyTorch version (nearly identical syntax):
import torch
pt_a = torch.tensor([1.0, 2.0, 3.0])
pt_b = torch.tensor([4.0, 5.0, 6.0])
pt_result = pt_a + pt_b                       # tensor([5., 7., 9.])
pt_mean = pt_result.mean()                     # tensor(7.)
```

The syntax is almost identical. The critical differences are that PyTorch tensors can be moved to a GPU with a single `.to("cuda")` call, and PyTorch can automatically compute gradients through every operation — which is the foundation of how neural networks learn.

### 1.2.2 An Automatic Differentiation Engine (Autograd)

The second thing PyTorch gives you is a system that watches every mathematical operation you perform on tensors and silently builds a **computation graph** behind the scenes. A computation graph is a record of "which operations were performed in which order on which tensors." When you are done computing your result (say, a loss value that measures how wrong your model's prediction was), you can call `.backward()` on that result, and PyTorch will walk backwards through the entire computation graph, computing the derivative of the loss with respect to every single weight in your model. This is called **automatic differentiation**, and it is the engine that makes neural networks learn.

Here is a minimal example of autograd in action so you can see the entire cycle, even before we formally cover autograd in Section 2.

```python
import torch

# Create a tensor and tell PyTorch to track all operations on it
x = torch.tensor(3.0, requires_grad=True)

# Perform some computation (this builds the computation graph)
y = x ** 2 + 2 * x + 1    # y = x² + 2x + 1

# Compute gradients (derivatives) by walking backward through the graph
y.backward()

# The gradient dy/dx = 2x + 2 = 2(3) + 2 = 8
print(f"x = {x}")
print(f"y = {y}")
print(f"dy/dx = {x.grad}")   # tensor(8.)
```

PyTorch recorded that `y` was created by squaring `x`, multiplying `x` by 2, adding them, and adding 1. When you called `y.backward()`, PyTorch walked backward through all those recorded operations and computed the derivative of `y` with respect to `x` using the chain rule. The result (8.0) is stored in `x.grad`. In a real neural network, this same process computes the derivatives with respect to millions of weights simultaneously.

These two pieces together mean that you can write your model's computation in plain, readable Python (no special syntax, no separate graph definition language), and PyTorch handles all the gradient math for you. This "define by run" approach (as opposed to TensorFlow 1.x's "define then run" paradigm) is what made PyTorch so popular: your code IS the model, and you can use standard Python debugging tools, print statements, and control flow (if/else, loops) inside your model.

### 1.2.3 Where PyTorch Fits in the Ecosystem

It helps to understand what PyTorch is and what it is not, and how it relates to the other tools you will encounter in a machine learning project.

**PyTorch is not a data preprocessing library.** You will use Pandas, NumPy, OpenCV, or PIL/Pillow to load and clean your data before handing it to PyTorch. PyTorch's `DataLoader` helps you batch and shuffle data efficiently, but the actual reading and cleaning usually happens outside of PyTorch. Think of it as a division of labor: Pandas reads the CSV, NumPy cleans the numbers, and PyTorch takes the clean tensors and trains the model.

**PyTorch is not a deployment framework.** PyTorch trains and exports models, but to serve them in production, you pair it with something like FastAPI (which we will use in Section 10), TorchServe, ONNX Runtime, or Triton Inference Server. PyTorch's job ends when you have a trained model file. The deployment framework's job is to load that file and serve predictions over a network.

**PyTorch is not a high-level training framework.** Libraries like PyTorch Lightning, Hugging Face Transformers, and fast.ai wrap PyTorch in higher-level abstractions that reduce boilerplate. For example, PyTorch Lightning handles the training loop, logging, checkpointing, and multi-GPU distribution for you. This guide teaches raw PyTorch first so you understand what those abstractions are doing under the hood. Once you understand the raw mechanics, moving to Lightning or Hugging Face is straightforward.

### 1.2.4 The Typical PyTorch Workflow

A complete PyTorch project follows a consistent workflow. Understanding this workflow upfront gives you a mental map of where every concept fits.

**Step 1 — Data Preparation**: Load raw data (images, CSV, text) using standard Python libraries. Apply preprocessing (normalization, augmentation, tokenization). Wrap it in a PyTorch `Dataset` class and feed it through a `DataLoader` that handles batching and shuffling.

**Step 2 — Model Definition**: Define a neural network by creating a Python class that inherits from `torch.nn.Module`. In the `__init__` method, you declare the layers (linear layers, convolutional layers, etc.). In the `forward` method, you define how data flows through those layers.

**Step 3 — Training Loop**: For each epoch (one pass through the entire dataset), for each batch (a subset of the data), you perform a forward pass (feed input through the model to get predictions), compute the loss (how wrong the predictions are), perform a backward pass (`loss.backward()` to compute gradients), and update the weights (`optimizer.step()`).

**Step 4 — Evaluation**: After training, evaluate the model on data it has never seen (the test set) to measure real-world performance. Compute metrics like accuracy, precision, recall, and F1 score.

**Step 5 — Export and Deploy**: Save the trained model's weights. Load them into a serving framework (like FastAPI) that accepts input data over HTTP, runs it through the model, and returns predictions.

Every section of this guide corresponds to one or more of these steps. Section 1 (this section) covers the foundational tensor operations that underpin all five steps.

### 1.2.5 PyTorch vs TensorFlow — A Brief Comparison

You will inevitably encounter both frameworks, and people sometimes ask which to choose. The short answer is that both are excellent, and the choice often comes down to personal preference and ecosystem fit.

PyTorch dominates in academic research — the vast majority of papers published at top conferences (NeurIPS, ICML, ICLR) use PyTorch. Its "eager execution" model (operations run immediately, as in normal Python) makes debugging intuitive. You can insert `print()` statements and breakpoints anywhere.

TensorFlow (especially TF 2.x with Keras) is widely used in industry, particularly at Google and in production systems that rely on TensorFlow Serving, TensorFlow Lite (for mobile), or TensorFlow.js (for browsers). TensorFlow also has eager execution in version 2.x, but its graph compilation (`tf.function`) can offer performance benefits for production.

In recent years, the gap has narrowed significantly. PyTorch has invested heavily in production tooling (TorchScript, torch.compile, TorchServe), and TensorFlow has made its API more Pythonic. For this guide, we use PyTorch because its code reads like standard Python, which makes the underlying concepts clearer.

---

## 1.3 Setting Up Your Environment

### 1.3.1 Google Colab (Recommended for This Guide)

Google Colab gives you a free Jupyter notebook environment with PyTorch pre-installed and optional GPU access. To use it, go to [colab.research.google.com](https://colab.research.google.com), create a new notebook, and go to Runtime → Change runtime type → select "T4 GPU" under Hardware accelerator. That is all the setup you need. Every code cell in this guide is designed to run in Colab as-is.

Colab provides free access to NVIDIA T4 GPUs (16 GB VRAM), which is sufficient for all the exercises in this guide. Sessions time out after a period of inactivity (typically 90 minutes), and there are daily usage limits on free accounts. The paid Colab Pro tier provides longer sessions and access to faster GPUs (A100, V100).

Here is the verification cell you should run at the top of every Colab notebook.

```python
import torch
import numpy as np

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU name:        {torch.cuda.get_device_name(0)}")
    print(f"GPU memory:      {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device:    {device}")
```

### 1.3.2 Local Setup (If You Prefer)

If you want to run things locally, you need Python 3.8 or higher and pip. The installation command depends on whether you have an NVIDIA GPU. Visit [pytorch.org/get-started](https://pytorch.org/get-started/locally/) and use the selector tool to get the right command for your operating system, package manager (pip or conda), and CUDA version. A typical CPU-only install is `pip install torch torchvision`, while a CUDA install includes the CUDA toolkit version in the command (e.g., `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` for CUDA 12.1).

For the FastAPI deployment in Section 10, you will also need to install `fastapi`, `uvicorn`, and `pydantic`, but we will cover that when we get there.

### 1.3.3 Docker Setup (For Production Workflows)

If you prefer containerized environments (which is standard in production), NVIDIA provides official PyTorch Docker images through the NGC (NVIDIA GPU Cloud) catalog. These images come with PyTorch, CUDA, cuDNN, and other optimized libraries pre-installed. The command to run one is:

```bash
docker run --gpus all -it --rm nvcr.io/nvidia/pytorch:23.12-py3
```

This approach ensures a reproducible environment across development and production, which is particularly valuable when you reach the deployment stage in Section 10.

---

## 1.4 Tensors — The Fundamental Data Structure

### 1.4.1 What Is a Tensor, Really?

A tensor is a generalization of scalars, vectors, and matrices to arbitrary dimensions. That sounds abstract, so let us make it concrete with a hierarchy of examples that maps every dimension count to a real-world data type.

A **scalar** is a single number, like the temperature 72.5°F. In PyTorch, this is a 0-dimensional tensor. It has no axes and its shape is `[]` (empty). You would use a scalar to represent a single loss value, a single prediction probability, a single learning rate, or any individual number that comes out of or goes into a computation.

```python
import torch

scalar = torch.tensor(3.14)
print(f"Value: {scalar}")
print(f"Shape: {scalar.shape}")       # torch.Size([]) — empty, 0 dimensions
print(f"Dimensions: {scalar.ndim}")   # 0
print(f"As Python float: {scalar.item()}")  # 3.14 — .item() extracts the number
```

The `.item()` method is important. It converts a single-element tensor into a plain Python number. You will use this inside training loops to extract the loss value for logging: `loss_value = loss.item()`. Calling `.item()` on a tensor with more than one element raises an error — it only works for scalars.

A **vector** is an ordered list of numbers, like the RGB color [255, 128, 0]. In PyTorch, this is a 1-dimensional tensor with shape `[3]`. You would use a vector to represent a single data sample's features (for example, a patient's height, weight, age, blood pressure, and cholesterol — a vector of length 5), a single word embedding (a vector of 300 or 768 numbers capturing the word's meaning), the bias term of a neural network layer, or the output probabilities of a classifier (one probability per class).

```python
import torch

# A patient's health measurements (5 features)
patient = torch.tensor([170.0, 75.0, 35.0, 120.0, 200.0])
print(f"Patient features: {patient}")
print(f"Shape: {patient.shape}")      # torch.Size([5])
print(f"Height: {patient[0]}")        # 170.0 (indexing like a list)

# A word embedding (simplified — real ones are 300+ dimensions)
word_embedding = torch.randn(300)     # 300 random numbers representing a word
print(f"Embedding shape: {word_embedding.shape}")  # torch.Size([300])

# Model output probabilities for 10 classes
class_probs = torch.softmax(torch.randn(10), dim=0)
print(f"Class probabilities: {class_probs}")
print(f"Sum: {class_probs.sum():.4f}")  # 1.0000 (they form a valid distribution)
print(f"Predicted class: {class_probs.argmax()}")  # Index of highest probability
```

A **matrix** is a 2D grid of numbers, like a spreadsheet with rows and columns. In PyTorch, this is a 2-dimensional tensor with shape `[rows, columns]`. You would use a matrix to represent a batch of data samples (say, 32 patients, each with 5 features — shape `[32, 5]`), the weights of a neural network layer (a layer with 5 inputs and 3 outputs has a weight matrix of shape `[3, 5]`), an attention score matrix in a transformer (shape `[sequence_length, sequence_length]`), or a grayscale image (a 2D grid of pixel intensities, shape `[height, width]`).

```python
import torch

# A batch of 4 patients, each with 3 features
batch = torch.tensor([[170.0, 75.0, 120.0],
                       [165.0, 60.0, 110.0],
                       [180.0, 90.0, 130.0],
                       [155.0, 50.0, 100.0]])
print(f"Batch shape: {batch.shape}")     # torch.Size([4, 3])
print(f"Patient 0: {batch[0]}")          # tensor([170., 75., 120.])
print(f"All heights: {batch[:, 0]}")     # tensor([170., 165., 180., 155.])

# A weight matrix for a layer: 3 inputs -> 2 outputs
weights = torch.randn(2, 3)
print(f"Weight matrix shape: {weights.shape}")  # torch.Size([2, 3])

# Matrix multiply: all 4 patients transformed simultaneously
# (4,3) @ (3,2) -> (4,2) — each patient gets 2 output values
output = batch @ weights.T
print(f"Output shape: {output.shape}")   # torch.Size([4, 2])
```

A **3D tensor** adds a third axis. A common example is a single color image: it has 3 color channels (red, green, blue), each of which is a 2D grid of pixel intensities. So a 224×224 color image is a tensor of shape `[3, 224, 224]` — 3 channels, 224 rows, 224 columns. Another common 3D tensor is a batch of sequences in NLP: shape `[batch_size, sequence_length, embedding_dim]`, where each word in each sentence is represented by an embedding vector.

```python
import torch

# A color image: 3 channels (RGB), 224x224 pixels
image = torch.randn(3, 224, 224)
print(f"Image shape: {image.shape}")      # torch.Size([3, 224, 224])
print(f"Red channel shape: {image[0].shape}")   # torch.Size([224, 224])
print(f"Pixel at (0, 100, 150): {image[0, 100, 150]:.4f}")  # One pixel value

# A batch of 8 sentences, each 20 tokens long, each token a 256-dim embedding
text_batch = torch.randn(8, 20, 256)
print(f"Text batch shape: {text_batch.shape}")  # torch.Size([8, 20, 256])
print(f"First sentence shape: {text_batch[0].shape}")  # torch.Size([20, 256])
print(f"First word of first sentence: {text_batch[0, 0].shape}")  # torch.Size([256])
```

A **4D tensor** is a batch of 3D tensors. When training a neural network on images, you process multiple images at once for efficiency. A batch of 32 images, each 3×224×224, becomes a tensor of shape `[32, 3, 224, 224]`. This is the standard input shape for all image classification and object detection models. The four dimensions are: batch (which image), channels (which color), height (which row), width (which column).

```python
import torch

# A batch of 32 color images, each 3x224x224
image_batch = torch.randn(32, 3, 224, 224)
print(f"Image batch shape: {image_batch.shape}")   # torch.Size([32, 3, 224, 224])
print(f"Memory: {image_batch.numel() * 4 / 1e6:.1f} MB")  # ~18.8 MB (float32 = 4 bytes)

# Extract the 5th image (index 4):
fifth_image = image_batch[4]
print(f"5th image shape: {fifth_image.shape}")     # torch.Size([3, 224, 224])

# Extract all red channels from all images:
all_red_channels = image_batch[:, 0, :, :]
print(f"All red channels: {all_red_channels.shape}")  # torch.Size([32, 224, 224])
```

A **5D tensor** might represent a batch of video clips: `[batch, frames, channels, height, width]` or `[batch, channels, frames, height, width]` depending on the convention. A batch of 8 video clips, each 16 frames long, each frame a 3×112×112 image, would be shape `[8, 3, 16, 112, 112]`.

The key insight is that **all data, no matter its original form, gets converted into tensors before a neural network can process it.** Text gets tokenized into sequences of integers (2D tensors). Audio gets converted to spectrograms (2D tensors). Tabular data from a CSV becomes a matrix (2D tensor). Images become 3D or 4D tensors. Point clouds become 2D or 3D tensors. The first step of any deep learning project is figuring out how to represent your data as tensors.

### 1.4.2 Why Not Just Use Python Lists or NumPy?

Python lists are flexible, but they are terribly slow for numerical computation because each element is a full Python object with type information, reference counting, and memory allocation overhead. A list of 1 million floats consumes many times more memory than necessary and every operation requires Python's interpreter to loop through elements one at a time.

NumPy arrays solve the speed problem by storing elements in contiguous blocks of raw memory with a fixed data type, enabling fast vectorized operations implemented in C. PyTorch tensors do everything NumPy does, and add two critical capabilities.

**GPU Acceleration**: A single line of code (`.to("cuda")`) moves a tensor to an NVIDIA GPU, where operations run on thousands of parallel cores instead of the 8 to 16 cores of a typical CPU. Matrix multiplication on a GPU can be 50 to 100 times faster than on a CPU for large tensors. Since deep learning is fundamentally a series of matrix multiplications, this speedup is transformative.

**Automatic Differentiation**: PyTorch can silently record every operation performed on a tensor and later compute gradients (derivatives) through the entire chain of operations. This is the foundation of the backpropagation algorithm that makes neural networks learn. NumPy has no equivalent to this.

Here is a concrete comparison of all three approaches performing the same computation.

```python
import time
import numpy as np
import torch

size = 5_000_000

# === Python List ===
py_a = list(range(size))
py_b = list(range(size))
start = time.time()
py_result = [a + b for a, b in zip(py_a, py_b)]
py_time = time.time() - start
print(f"Python list: {py_time:.4f}s")

# === NumPy Array ===
np_a = np.arange(size, dtype=np.float32)
np_b = np.arange(size, dtype=np.float32)
start = time.time()
np_result = np_a + np_b
np_time = time.time() - start
print(f"NumPy array: {np_time:.4f}s  ({py_time/np_time:.0f}x faster than list)")

# === PyTorch Tensor (CPU) ===
pt_a = torch.arange(size, dtype=torch.float32)
pt_b = torch.arange(size, dtype=torch.float32)
start = time.time()
pt_result = pt_a + pt_b
pt_time = time.time() - start
print(f"PyTorch CPU: {pt_time:.4f}s  ({py_time/pt_time:.0f}x faster than list)")

# === PyTorch Tensor (GPU, if available) ===
if torch.cuda.is_available():
    pt_a_gpu = pt_a.to("cuda")
    pt_b_gpu = pt_b.to("cuda")
    torch.cuda.synchronize()
    start = time.time()
    pt_result_gpu = pt_a_gpu + pt_b_gpu
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"PyTorch GPU: {gpu_time:.4f}s  ({py_time/gpu_time:.0f}x faster than list)")
```

### 1.4.3 Data Types in PyTorch

Every element in a tensor has the same data type (abbreviated **dtype**), and PyTorch supports several. The data type determines how much memory each element uses and how much numerical precision it provides. Choosing the right dtype matters for memory efficiency, computational speed, and numerical stability.

**`torch.float32`** (also called `torch.float`) is the default for most operations. Neural network weights, inputs, and outputs are almost always float32. It provides a good balance between precision and memory usage, with about 7 decimal digits of precision. When you create a tensor from a Python list containing floats, PyTorch defaults to float32.

**`torch.float64`** (also called `torch.double`) offers about 15 decimal digits of precision but uses twice the memory and is slower on GPUs (GPU cores are optimized for 32-bit operations). You rarely need this in deep learning; it is more common in scientific computing where high precision is required (physics simulations, financial calculations).

**`torch.float16`** (also called `torch.half`) uses half the memory of float32, enabling you to fit larger models or bigger batches on the GPU. Mixed-precision training (using float16 for forward and backward passes, float32 for weight updates) is a standard technique for training large models efficiently. NVIDIA Ampere GPUs (A100, RTX 3090) also support `torch.bfloat16`, which has the same range as float32 but reduced precision, making it more numerically stable than float16 for training.

**`torch.int64`** (also called `torch.long`) is the default integer type. You use it for class labels (the integer that identifies which category a sample belongs to), indices, and token IDs in natural language processing. PyTorch's loss functions like `CrossEntropyLoss` expect labels as `torch.long` tensors. When you create a tensor from a list of integers, PyTorch defaults to int64.

**`torch.int32`**, **`torch.int16`**, and **`torch.int8`** are used in quantization, a technique for compressing models to make them smaller and faster at inference time. An int8 model uses 4 times less memory than a float32 model and can run significantly faster on hardware that supports integer operations.

**`torch.bool`** stores True/False values and is used for masks (selecting specific elements of a tensor based on a condition), attention masks in transformers (indicating which tokens are real vs padding), and logical operations.

```python
import torch

# Checking and converting dtypes
float_tensor = torch.tensor([1.0, 2.0, 3.0])
int_tensor = torch.tensor([1, 2, 3])

print(f"Float tensor dtype: {float_tensor.dtype}")  # torch.float32
print(f"Int tensor dtype: {int_tensor.dtype}")       # torch.int64

# Explicit dtype specification
specific = torch.tensor([1, 2, 3], dtype=torch.float32)
print(f"Specified dtype: {specific.dtype}")           # torch.float32

# Conversion methods (multiple equivalent approaches)
as_float = int_tensor.float()              # int64 -> float32
as_long = float_tensor.long()              # float32 -> int64 (truncates!)
as_half = float_tensor.half()              # float32 -> float16
as_bool = torch.tensor([0, 1, 0, 1]).bool()  # int -> bool

# The .to() method (most general)
as_float32 = int_tensor.to(torch.float32)
print(f"Converted: {as_float32}, dtype: {as_float32.dtype}")

# WARNING: float-to-int truncates, does NOT round!
values = torch.tensor([1.7, 2.3, 3.9])
truncated = values.long()
print(f"Float: {values} -> Long: {truncated}")  # tensor([1, 2, 3])
```

A common gotcha is mixing incompatible types. If you try to use a float32 tensor where int64 is expected (like as a class label in a loss function), you will get a runtime error. The safe practice is to always check and explicitly cast with `.float()`, `.long()`, or `.to(dtype=...)`.

### 1.4.4 Creating Tensors — The Complete Toolkit

There are many ways to create tensors in PyTorch. Each serves a specific purpose, and knowing which to use when saves time and avoids bugs.

**From Python data** — the most direct approach. PyTorch infers shape and dtype.

```python
import torch

# From a flat list -> 1D tensor
v = torch.tensor([1.0, 2.0, 3.0])

# From a nested list -> 2D tensor
m = torch.tensor([[1, 2, 3],
                   [4, 5, 6]])

# From a single number -> 0D tensor (scalar)
s = torch.tensor(42)

# With explicit dtype
labels = torch.tensor([0, 3, 1, 2], dtype=torch.long)  # Class labels must be long
```

**Factory functions** — create tensors of a specified shape with specific values.

```python
import torch

# All zeros (used for initializing accumulators, masks, etc.)
zeros = torch.zeros(3, 4)              # float32 by default

# All ones
ones = torch.ones(2, 3)

# All filled with a specific value
sevens = torch.full((2, 3), 7.0)

# Uninitialized (garbage values — faster than zeros, use when you will overwrite)
empty = torch.empty(2, 3)

# Identity matrix (useful in linear algebra, regularization)
eye = torch.eye(4)                     # 4x4 identity matrix

# Diagonal matrix from a vector
diag = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
```

**Random tensors** — critical for weight initialization, data augmentation, and testing.

```python
import torch

torch.manual_seed(42)                  # Reproducibility!

# Uniform distribution on [0, 1)
uniform = torch.rand(3, 4)

# Standard normal distribution (mean=0, std=1)
# This is the most common for weight initialization
normal = torch.randn(3, 4)

# Custom normal distribution
custom = torch.normal(mean=0.0, std=0.01, size=(3, 4))

# Random integers in a range [low, high)
# Used for generating random class labels, indices, etc.
rand_ints = torch.randint(low=0, high=10, size=(3, 4))

# Random permutation (for shuffling indices)
perm = torch.randperm(10)              # A random ordering of 0-9
print(f"Permutation: {perm}")
```

**Sequence generators** — create tensors with patterned values.

```python
import torch

# arange: like Python's range() but returns a tensor
a = torch.arange(10)                   # tensor([0, 1, 2, ..., 9])
b = torch.arange(0, 1, 0.1)           # tensor([0.0, 0.1, ..., 0.9])

# linspace: exactly N evenly spaced values (inclusive of both endpoints)
c = torch.linspace(0, 1, 5)           # tensor([0.0, 0.25, 0.5, 0.75, 1.0])
d = torch.linspace(-1, 1, 11)         # 11 values from -1 to 1

# logspace: evenly spaced on a log scale (useful for learning rate sweeps)
lr_range = torch.logspace(-5, -1, 5)  # tensor([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
```

**"Like" functions** — create tensors matching the shape and dtype of an existing tensor.

```python
import torch

template = torch.randn(3, 4)

zeros_like = torch.zeros_like(template)    # Same shape, dtype, device — filled with 0
ones_like = torch.ones_like(template)      # Same shape, dtype, device — filled with 1
rand_like = torch.rand_like(template)      # Same shape, dtype, device — random values

# This is invaluable when you need to create masks or accumulators
# that match an existing tensor's properties without hardcoding the shape.
```

**From NumPy** — bridging the data science ecosystem.

```python
import torch
import numpy as np

np_array = np.array([[1.0, 2.0], [3.0, 4.0]])

# Shared memory (changes in one affect the other)
shared = torch.from_numpy(np_array)

# Independent copy (safe, no shared memory)
copied = torch.tensor(np_array)

# Going back to NumPy (CPU only)
back_to_numpy = shared.numpy()
```

---

## 1.5 Tensor Operations In Depth

Every neural network is fundamentally a sequence of tensor operations. Understanding each category of operation deeply, knowing its purpose in the deep learning context, and being able to write it from memory is what separates someone who can use PyTorch from someone who understands PyTorch.

### 1.5.1 Element-wise Operations

Element-wise operations apply the same mathematical function to every corresponding pair of elements in two tensors (or every element in one tensor). Both tensors must have the same shape, unless broadcasting applies (covered in Section 1.6).

**Addition, Subtraction, Multiplication, Division** (`+`, `-`, `*`, `/`) all work element-wise. If tensor A contains `[1, 2, 3]` and tensor B contains `[10, 20, 30]`, then `A * B` produces `[10, 40, 90]`. This is NOT matrix multiplication — it is just multiplying each element at position i with the corresponding element at position i. This distinction is critical and is one of the most common sources of bugs for beginners.

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0, 4.0])
b = torch.tensor([10.0, 20.0, 30.0, 40.0])

print(f"a + b = {a + b}")      # tensor([11., 22., 33., 44.])
print(f"a - b = {a - b}")      # tensor([-9., -18., -27., -36.])
print(f"a * b = {a * b}")      # tensor([10., 40., 90., 160.]) — element-wise!
print(f"a / b = {a / b}")      # tensor([0.1, 0.1, 0.1, 0.1])
print(f"a ** 2 = {a ** 2}")    # tensor([1., 4., 9., 16.])

# Scalar operations (the scalar broadcasts to every element)
print(f"a + 100 = {a + 100}")  # tensor([101., 102., 103., 104.])
print(f"a * 0.5 = {a * 0.5}")  # tensor([0.5, 1.0, 1.5, 2.0])
```

**Use case — Residual connections**: In ResNet architectures, the input to a block is added element-wise to the block's output: `output = block(x) + x`. This simple addition is what makes ResNets able to train very deep networks (100+ layers) without degradation.

**Use case — Masking**: Element-wise multiplication by 0 or 1 selectively zeroes out elements. Dropout (a regularization technique) creates a random mask of 0s and 1s and multiplies it with the activations: `output = activations * mask`. This forces the network to be robust because different neurons are "dropped" randomly during each training step.

**Common mathematical functions** include `torch.sqrt()`, `torch.exp()`, `torch.log()`, `torch.abs()`, `torch.sin()`, and `torch.cos()`. Each applies the function to every element independently.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0, 4.0])

print(f"sqrt:  {torch.sqrt(x)}")       # tensor([1.0, 1.414, 1.732, 2.0])
print(f"exp:   {torch.exp(x)}")        # tensor([2.718, 7.389, 20.086, 54.598])
print(f"log:   {torch.log(x)}")        # tensor([0.0, 0.693, 1.099, 1.386])

# ReLU activation manually (the most popular activation function)
values = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
relu = torch.clamp(values, min=0)
print(f"ReLU({values}) = {relu}")       # tensor([0., 0., 0., 1., 2.])

# Sigmoid function (used for binary classification output)
sigmoid = torch.sigmoid(torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0]))
print(f"Sigmoid: {sigmoid}")            # Values squashed between 0 and 1

# Softmax (used for multi-class classification output)
logits = torch.tensor([2.0, 1.0, 0.1])
probs = torch.softmax(logits, dim=0)
print(f"Softmax({logits}) = {probs}")   # Positive, sums to 1.0
print(f"Sum: {probs.sum():.4f}")        # 1.0000
```

**Use case — Softmax for classification**: Every classification model ends with a softmax operation that converts raw scores (logits) into probabilities. The class with the highest probability is the prediction. You will use `torch.softmax()` or the equivalent built into `nn.CrossEntropyLoss` in every classification project.

**Comparison operations** like `>`, `<`, `==`, `>=` return boolean tensors.

```python
import torch

predictions = torch.tensor([0.9, 0.3, 0.7, 0.2, 0.8])
threshold = 0.5

above_threshold = predictions > threshold
print(f"Above 0.5: {above_threshold}")     # tensor([True, False, True, False, True])
print(f"Count above: {above_threshold.sum()}")  # tensor(3)
print(f"Fraction above: {above_threshold.float().mean():.2f}")  # 0.60
```

**Use case — Computing accuracy**: The most common metric in classification is accuracy: what fraction of predictions are correct? You compute it by comparing predicted classes to true classes with `==`, converting the boolean result to float, and taking the mean.

```python
import torch

predicted_classes = torch.tensor([3, 1, 4, 1, 5])
true_classes      = torch.tensor([3, 1, 4, 2, 5])

correct = (predicted_classes == true_classes).float()
accuracy = correct.mean()
print(f"Correct: {correct}")               # tensor([1., 1., 1., 0., 1.])
print(f"Accuracy: {accuracy:.0%}")         # 80%
```

### 1.5.2 Matrix Multiplication — The Core of Deep Learning

Matrix multiplication (also called matmul) is the mathematical operation that powers every neural network. If there is ONE operation you must understand deeply, it is this one. Every single layer in a fully connected network, every attention head in a transformer, and every filter application in a convolutional network ultimately involves matrix multiplication.

When you multiply matrix A of shape `[m, n]` by matrix B of shape `[n, p]`, the result is a matrix C of shape `[m, p]`. The inner dimensions (n) must match. Each element C[i, j] is computed by taking the dot product of row i of A with column j of B — that is, multiplying corresponding elements and summing the results.

**Why this matters for neural networks**: Consider a single fully-connected layer. It takes an input vector of size `n` (say, 5 features) and produces an output vector of size `p` (say, 3 outputs). The layer has a weight matrix W of shape `[p, n]` = `[3, 5]` and a bias vector b of shape `[p]` = `[3]`. The computation is: `output = input @ W.T + b`. This single matrix multiplication computes all 3 output values simultaneously, which is far more efficient than computing each output separately.

**Batched matrix multiplication**: In practice, you process many samples at once. If you have a batch of 32 input vectors, your input tensor has shape `[32, 5]`. Multiplying `[32, 5] @ [5, 3]` gives `[32, 3]` — all 32 samples processed in one operation.

```python
import torch

# ---- Basic matrix multiplication ----
A = torch.tensor([[1.0, 2.0, 3.0],    # Shape: [2, 3]
                   [4.0, 5.0, 6.0]])

B = torch.tensor([[7.0, 8.0],          # Shape: [3, 2]
                   [9.0, 10.0],
                   [11.0, 12.0]])

C = A @ B                              # [2,3] @ [3,2] -> [2,2]
print(f"A shape: {A.shape}")
print(f"B shape: {B.shape}")
print(f"C = A @ B:\n{C}")
# tensor([[ 58.,  64.],
#         [139., 154.]])

# Verify C[0,0] manually: dot product of row 0 of A with col 0 of B
# 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58 ✓

# ---- Simulating a neural network layer ----
torch.manual_seed(42)
batch_size = 4
input_features = 5
output_features = 3

inputs = torch.randn(batch_size, input_features)        # [4, 5]
weights = torch.randn(output_features, input_features)   # [3, 5]
bias = torch.randn(output_features)                      # [3]

# Forward pass: output = inputs @ weights.T + bias
output = inputs @ weights.T + bias     # [4,5] @ [5,3] + [3] -> [4,3]
print(f"\nNeural network layer simulation:")
print(f"Input:   {inputs.shape}")       # [4, 5]
print(f"Weights: {weights.shape}")      # [3, 5]
print(f"Output:  {output.shape}")       # [4, 3]
```

**Use case — Attention mechanism**: In transformer models (BERT, GPT), the attention operation is a series of matrix multiplications. Queries Q, Keys K, and Values V are all matrices. The attention scores are computed as `scores = Q @ K.T / sqrt(d)`, and the output is `attention = softmax(scores) @ V`. Understanding matrix multiplication makes the attention mechanism intuitive rather than mysterious.

**Use case — Embedding lookup as matrix multiplication**: When a language model looks up word embeddings, it can be viewed as multiplying a one-hot encoded input vector by the embedding matrix. If you have 50,000 words and 300-dimensional embeddings, the embedding matrix has shape `[50000, 300]`, and looking up word 42 is equivalent to multiplying a one-hot vector (all zeros except position 42) by this matrix.

**The critical distinction: `*` vs `@`**

```python
import torch

A = torch.tensor([[1.0, 2.0],
                   [3.0, 4.0]])
B = torch.tensor([[5.0, 6.0],
                   [7.0, 8.0]])

print(f"A * B (ELEMENT-WISE):\n{A * B}")
# tensor([[ 5., 12.],
#         [21., 32.]])
# 1*5=5, 2*6=12, 3*7=21, 4*8=32

print(f"\nA @ B (MATRIX MULTIPLY):\n{A @ B}")
# tensor([[19., 22.],
#         [43., 50.]])
# Completely different! This is the neural network operation.
```

Using `*` when you meant `@` (or vice versa) is one of the most common beginner mistakes. Your code will not crash — it will just produce wrong results, which is even worse. Always double-check which operation you need.

### 1.5.3 Reduction (Aggregation) Operations

Reduction operations take a tensor and "reduce" it by collapsing one or more dimensions through aggregation (summing, averaging, finding the max, etc.). The result has fewer dimensions than the input.

**Understanding the `dim` parameter**: The `dim` parameter specifies which dimension to collapse. The mental model is that **the dimension you specify is the dimension that disappears from the shape**. For a 2D tensor where dim=0 is rows and dim=1 is columns, `sum(dim=0)` collapses the row dimension (summing down each column), and `sum(dim=1)` collapses the column dimension (summing across each row).

```python
import torch

t = torch.tensor([[1.0, 2.0, 3.0],
                   [4.0, 5.0, 6.0],
                   [7.0, 8.0, 9.0]])

# No dim: reduce everything to a single scalar
print(f"sum() = {t.sum()}")                 # 45.0
print(f"mean() = {t.mean()}")               # 5.0

# dim=0: collapse rows (sum "downward" -> one value per column)
print(f"sum(dim=0) = {t.sum(dim=0)}")       # [12., 15., 18.]
# [1+4+7, 2+5+8, 3+6+9] — shape went from [3,3] to [3]

# dim=1: collapse columns (sum "rightward" -> one value per row)
print(f"sum(dim=1) = {t.sum(dim=1)}")       # [6., 15., 24.]
# [1+2+3, 4+5+6, 7+8+9] — shape went from [3,3] to [3]

# All reduction functions follow this pattern
print(f"\nmin(dim=1) values: {t.min(dim=1).values}")     # [1., 4., 7.]
print(f"max(dim=0) values: {t.max(dim=0).values}")       # [7., 8., 9.]
print(f"mean(dim=1):       {t.mean(dim=1)}")              # [2., 5., 8.]
print(f"std(dim=0):        {t.std(dim=0)}")               # Per-column std
```

**argmax and argmin**: These return the INDEX of the maximum or minimum value, not the value itself. This is how you convert model outputs (probabilities or scores for each class) into predicted class labels.

```python
import torch

# Model outputs: 3 samples, 5 classes
logits = torch.tensor([[0.1, 0.3, 0.9, 0.2, 0.5],   # Highest at index 2
                        [0.8, 0.1, 0.05, 0.03, 0.02], # Highest at index 0
                        [0.1, 0.1, 0.1, 0.1, 0.6]])   # Highest at index 4

predicted_classes = logits.argmax(dim=1)
print(f"Predicted classes: {predicted_classes}")  # tensor([2, 0, 4])
```

**Use case — Computing batch loss**: Loss functions typically return a scalar (the average loss over the batch). But sometimes you want per-sample losses for analysis. You compute the per-sample loss and then take the mean: `batch_loss = per_sample_losses.mean()`.

**Use case — Normalization**: Computing per-feature statistics for normalization requires reduction along the sample dimension. If your data has shape `[batch_size, features]`, you compute `mean = data.mean(dim=0)` to get one mean per feature, then broadcast-subtract: `normalized = (data - mean) / std`.

**keepdim parameter**: When you reduce along a dimension, that dimension disappears from the shape. Sometimes you need it to remain (as a size-1 dimension) so that broadcasting works correctly. The `keepdim=True` parameter does this.

```python
import torch

data = torch.tensor([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0]])  # Shape: [2, 3]

# Without keepdim
row_means = data.mean(dim=1)
print(f"Without keepdim: {row_means.shape}")  # [2] — lost a dimension

# With keepdim
row_means_kd = data.mean(dim=1, keepdim=True)
print(f"With keepdim:    {row_means_kd.shape}")  # [2, 1] — dimension preserved

# Now you can broadcast correctly
centered = data - row_means_kd          # [2,3] - [2,1] -> [2,3]
print(f"Centered:\n{centered}")
```

### 1.5.4 Reshaping Operations

Neural networks are chains of layers, and different layers expect different input shapes. You will reshape tensors constantly to match these expectations. Reshaping changes the logical layout of a tensor's elements (how many dimensions it has, how many elements per dimension) without changing the actual data values.

**`view()` and `reshape()`** change the shape of a tensor without changing the underlying data. If you have a tensor with 12 elements of shape `[3, 4]`, you can reshape it to `[4, 3]`, `[2, 6]`, `[12]`, `[1, 12]`, or any other shape whose dimensions multiply to 12. The `-1` shorthand tells PyTorch to calculate one dimension automatically.

```python
import torch

t = torch.arange(24, dtype=torch.float32)  # 24 elements, shape [24]

# Reshape to various dimensions
a = t.view(4, 6)        # [4, 6] — 4 rows, 6 columns
b = t.view(2, 3, 4)     # [2, 3, 4] — 3D tensor
c = t.view(-1, 6)       # [-1, 6] -> [4, 6] — PyTorch computes 24/6=4
d = t.view(8, -1)        # [8, -1] -> [8, 3] — PyTorch computes 24/8=3

print(f"view(4, 6):   {a.shape}")
print(f"view(2,3,4):  {b.shape}")
print(f"view(-1, 6):  {c.shape}")
print(f"view(8, -1):  {d.shape}")
```

The difference between `view()` and `reshape()`: `view()` requires the tensor to be stored contiguously in memory (which it usually is), while `reshape()` works even if it is not (by making a copy if needed). In practice, try `view()` first for performance, and use `reshape()` as a fallback if you get a "not contiguous" error.

**`unsqueeze(dim)` and `squeeze()`** add or remove dimensions of size 1. These are essential for making tensor shapes compatible for broadcasting or for matching the expected input format of a layer.

```python
import torch

v = torch.tensor([1.0, 2.0, 3.0])     # Shape: [3]

# unsqueeze adds a dimension of size 1
batch = v.unsqueeze(0)                 # Shape: [1, 3] — "a batch of 1 sample"
column = v.unsqueeze(1)                # Shape: [3, 1] — "a column vector"

print(f"Original:    {v.shape}")        # [3]
print(f"unsqueeze(0): {batch.shape}")   # [1, 3]
print(f"unsqueeze(1): {column.shape}")  # [3, 1]

# squeeze removes dimensions of size 1
weird = torch.zeros(1, 3, 1, 4, 1)
print(f"\nBefore squeeze: {weird.shape}")            # [1, 3, 1, 4, 1]
print(f"squeeze():      {weird.squeeze().shape}")     # [3, 4]
print(f"squeeze(0):     {weird.squeeze(0).shape}")    # [3, 1, 4, 1]
```

**Use case — Adding a batch dimension**: Many PyTorch models expect a batch dimension even for a single sample. If your input image is shape `[3, 224, 224]` (channels, height, width), you need `[1, 3, 224, 224]` (batch of 1). Use `image.unsqueeze(0)`.

**`flatten(start_dim)`** collapses multiple dimensions into one. In a convolutional neural network, after the convolutional layers produce a 4D tensor of shape `[batch, channels, height, width]`, you need to flatten the last three dimensions into one before passing to a fully connected layer.

```python
import torch

# After convolutional layers: [batch=8, channels=64, height=7, width=7]
conv_output = torch.randn(8, 64, 7, 7)

# Flatten everything from dim 1 onward
flat = conv_output.flatten(1)           # [8, 64*7*7] = [8, 3136]
print(f"Before flatten: {conv_output.shape}")  # [8, 64, 7, 7]
print(f"After flatten:  {flat.shape}")          # [8, 3136]

# This flat tensor can now be fed into nn.Linear(3136, num_classes)
```

**`permute()` and `transpose()`** reorder dimensions. This is critical for converting between different data format conventions.

```python
import torch

# PIL/NumPy images come as (Height, Width, Channels) — [224, 224, 3]
# PyTorch expects (Channels, Height, Width) — [3, 224, 224]
numpy_image = torch.randn(224, 224, 3)     # HWC format
pytorch_image = numpy_image.permute(2, 0, 1)  # CHW format
print(f"HWC: {numpy_image.shape}")         # [224, 224, 3]
print(f"CHW: {pytorch_image.shape}")        # [3, 224, 224]

# transpose swaps exactly two dimensions
matrix = torch.randn(3, 5)
transposed = matrix.transpose(0, 1)        # Swap rows and columns
print(f"Original: {matrix.shape}")          # [3, 5]
print(f"Transposed: {transposed.shape}")    # [5, 3]

# .T is shorthand for 2D transpose
print(f"matrix.T: {matrix.T.shape}")       # [5, 3]
```

**Use case — Transposing weights**: The formula for a linear layer is `output = input @ weights.T + bias`. The `.T` (transpose) is necessary because PyTorch stores weights as `[output_size, input_size]`, but matrix multiplication requires the weight matrix in `[input_size, output_size]` orientation. This transpose happens automatically inside `nn.Linear`, so you rarely need to do it manually, but understanding why it exists helps when debugging shape errors.

### 1.5.5 Indexing, Slicing, and Boolean Masking

Indexing and slicing in PyTorch work almost identically to NumPy. These operations let you extract specific elements, rows, columns, or sub-tensors.

```python
import torch

t = torch.tensor([[10, 20, 30, 40],
                   [50, 60, 70, 80],
                   [90, 100, 110, 120]])

# Basic indexing
print(f"Element [1, 2]:  {t[1, 2]}")       # 70
print(f"Row 0:           {t[0]}")           # tensor([10, 20, 30, 40])
print(f"Column 1:        {t[:, 1]}")        # tensor([20, 60, 100])

# Slicing (start:stop:step — stop is exclusive)
print(f"Rows 0-1:        {t[0:2]}")         # First two rows
print(f"Cols 1-2:\n{t[:, 1:3]}")            # All rows, columns 1 and 2
print(f"Every other row: {t[::2]}")         # Rows 0 and 2

# Boolean masking (select elements that meet a condition)
mask = t > 50
print(f"\nMask (t > 50):\n{mask}")
print(f"Selected: {t[mask]}")               # tensor([60, 70, 80, 90, 100, 110, 120])

# Fancy indexing (select specific indices)
rows = torch.tensor([0, 2])
cols = torch.tensor([1, 3])
print(f"\nt[{rows}, {cols}] = {t[rows, cols]}")  # tensor([20, 120])
```

**Use case — Extracting the predicted probability of the true class**: After softmax, you have probabilities for every class for every sample in the batch. To compute the loss, you need the probability of the correct class for each sample. This is done with fancy indexing.

```python
import torch

batch_size = 4
num_classes = 5

# Model output: probabilities for each class
probs = torch.softmax(torch.randn(batch_size, num_classes), dim=1)
true_labels = torch.tensor([2, 0, 4, 1])

# Extract the probability of the true class for each sample
true_class_probs = probs[torch.arange(batch_size), true_labels]
print(f"Probs shape:       {probs.shape}")         # [4, 5]
print(f"True labels:       {true_labels}")
print(f"True class probs:  {true_class_probs}")

# Cross-entropy loss is -log of these probabilities
loss = -torch.log(true_class_probs).mean()
print(f"Manual CE loss:    {loss:.4f}")
```

### 1.5.6 In-Place Operations

PyTorch supports in-place operations that modify a tensor directly rather than creating a new one. In-place operations are denoted by a trailing underscore: `add_()`, `mul_()`, `zero_()`, `fill_()`, etc. They save memory (no new tensor is allocated) but can cause issues with autograd because they modify the computation graph in place.

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0])
print(f"Before: {a}")

a.add_(10)                              # In-place: a = a + 10
print(f"After add_(10): {a}")           # tensor([11., 12., 13.])

a.mul_(2)                               # In-place: a = a * 2
print(f"After mul_(2): {a}")            # tensor([22., 24., 26.])

a.zero_()                               # In-place: set all elements to 0
print(f"After zero_(): {a}")            # tensor([0., 0., 0.])

a.fill_(42)                             # In-place: set all elements to 42
print(f"After fill_(42): {a}")          # tensor([42., 42., 42.])
```

The most important in-place operation in PyTorch is `optimizer.zero_grad()` and its equivalent `parameter.grad.zero_()`, which zeros out gradients at the start of each training step. We will cover this in detail in Section 4.

**Rule of thumb**: Avoid in-place operations on tensors that require gradients. PyTorch will raise an error if an in-place operation would corrupt the computation graph. For all other tensors, in-place operations are fine and can save memory.

---

## 1.6 Broadcasting — Implicit Shape Expansion

Broadcasting is one of the most powerful and most misunderstood features in PyTorch (and NumPy). It is a mechanism that allows you to perform operations on tensors of different shapes by automatically and virtually expanding the smaller tensor to match the larger one. No actual data is copied, so broadcasting is memory-efficient. Understanding broadcasting deeply will save you hours of debugging shape mismatch errors.

### 1.6.1 The Broadcasting Rules

PyTorch compares shapes element-wise, starting from the rightmost (trailing) dimension and moving left. At each position, two dimensions are compatible if they are equal, or if one of them is 1. If one tensor has fewer dimensions than the other, it is padded with 1s on the left.

Here is the process step by step. Suppose you want to add tensor A with shape `[3, 4]` and tensor B with shape `[4]`.

Step 1: Align shapes from the right. A is `[3, 4]`. B is `[4]`. Since B has fewer dimensions, pad it on the left with 1: B becomes `[1, 4]`.

Step 2: Compare each dimension from right to left. Rightmost: 4 vs 4 — equal, compatible. Next: 3 vs 1 — one of them is 1, compatible. The 1 expands to 3.

Step 3: Result shape is `[3, 4]`. B is virtually repeated 3 times along the first dimension.

```python
import torch

# Example 1: Vector + Matrix (most common pattern)
matrix = torch.tensor([[1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0]])     # Shape: [2, 3]

row_vector = torch.tensor([10.0, 20.0, 30.0])  # Shape: [3]
# Broadcasting: [3] -> [1, 3] -> [2, 3]

result = matrix + row_vector
print(f"Matrix [2,3] + Vector [3]:")
print(f"Result:\n{result}")
# tensor([[11., 22., 33.],
#         [14., 25., 36.]])
print()

# Example 2: Column vector + Matrix
col_vector = torch.tensor([[100.0],
                            [200.0]])           # Shape: [2, 1]
# Broadcasting: [2, 1] -> [2, 3]

result2 = matrix + col_vector
print(f"Matrix [2,3] + Column [2,1]:")
print(f"Result:\n{result2}")
# tensor([[101., 102., 103.],
#         [204., 205., 206.]])
print()

# Example 3: Column vector × Row vector -> Outer product
col = torch.tensor([[1.0], [2.0], [3.0]])      # Shape: [3, 1]
row = torch.tensor([[10.0, 20.0, 30.0, 40.0]]) # Shape: [1, 4]
# Broadcasting: [3, 1] * [1, 4] -> [3, 4]

outer = col * row
print(f"Outer product [3,1] * [1,4]:\n{outer}")
# tensor([[ 10.,  20.,  30.,  40.],
#         [ 20.,  40.,  60.,  80.],
#         [ 30.,  60.,  90., 120.]])
```

### 1.6.2 Common Broadcasting Patterns in Deep Learning

**Adding bias to batch output**: Every fully connected layer adds a bias vector (shape `[output_size]`) to a batch of outputs (shape `[batch_size, output_size]`). Broadcasting expands the bias across the batch dimension.

```python
import torch

batch_output = torch.randn(32, 10)    # 32 samples, 10 features each
bias = torch.randn(10)                # 10 bias values

# Broadcasting: [32, 10] + [10] -> [32, 10]
# The bias [10] is padded to [1, 10], then expanded to [32, 10]
result = batch_output + bias
print(f"Output + Bias: {batch_output.shape} + {bias.shape} -> {result.shape}")
```

**Data normalization (z-score)**: Subtract the per-feature mean and divide by the per-feature standard deviation. The statistics have shape `[features]` but the data has shape `[samples, features]`. Broadcasting handles the shape mismatch.

```python
import torch

torch.manual_seed(42)
data = torch.randn(100, 5) * 10 + 50  # 100 samples, 5 features

mean = data.mean(dim=0)                # [5] — one mean per feature
std = data.std(dim=0)                  # [5] — one std per feature

# Broadcasting: [100, 5] - [5] / [5] -> [100, 5]
normalized = (data - mean) / std

print(f"Before: means = {data.mean(dim=0).tolist()}")
print(f"After:  means = {[f'{x:.4f}' for x in normalized.mean(dim=0).tolist()]}")
print(f"After:  stds  = {[f'{x:.4f}' for x in normalized.std(dim=0).tolist()]}")
```

**Image normalization (ImageNet standard)**: Subtract per-channel mean and divide by per-channel std. The statistics have shape `[3, 1, 1]` (3 channels, broadcast across height and width).

```python
import torch

# A batch of images: [batch=16, channels=3, height=224, width=224]
images = torch.rand(16, 3, 224, 224)

# ImageNet normalization constants (per channel)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # [1, 3, 1, 1]
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)   # [1, 3, 1, 1]

# Broadcasting: [16, 3, 224, 224] - [1, 3, 1, 1] / [1, 3, 1, 1]
normalized_images = (images - mean) / std
print(f"Image batch: {images.shape} -> Normalized: {normalized_images.shape}")
```

**Masking with broadcasting**: Apply a 1D mask across multiple dimensions. For example, in sequence models, you might have a mask of shape `[batch_size, seq_length]` that you need to apply to attention scores of shape `[batch_size, num_heads, seq_length, seq_length]`.

```python
import torch

# Attention scores: [batch=2, heads=4, seq_len=5, seq_len=5]
scores = torch.randn(2, 4, 5, 5)

# Padding mask: [batch=2, seq_len=5] — True where tokens are real, False for padding
mask = torch.tensor([[True, True, True, False, False],
                      [True, True, True, True, False]])

# Reshape mask for broadcasting: [2, 1, 1, 5]
mask_expanded = mask.unsqueeze(1).unsqueeze(2)   # [2, 1, 1, 5]

# Broadcasting: [2, 4, 5, 5] with [2, 1, 1, 5]
masked_scores = scores.masked_fill(~mask_expanded, float('-inf'))
print(f"Scores: {scores.shape}, Mask: {mask_expanded.shape}")
print(f"Masked scores shape: {masked_scores.shape}")  # [2, 4, 5, 5]
# Positions corresponding to padding tokens are now -inf,
# so softmax will assign them probability 0.
```

### 1.6.3 When Broadcasting Fails

If two dimensions are different and neither is 1, broadcasting fails with a RuntimeError. Recognizing this error and knowing how to fix it is a critical debugging skill.

```python
import torch

a = torch.randn(3, 4)
b = torch.randn(3, 5)

try:
    c = a + b                          # [3, 4] + [3, 5] — 4 vs 5, neither is 1!
except RuntimeError as e:
    print(f"Error: {e}")
    # "The size of tensor a (4) must match the size of tensor b (5)
    #  at non-singleton dimension 1"

# Fix: make sure shapes are compatible by reshaping one of them
```

### 1.6.4 Debugging Broadcasting with expand_as

When you are confused about how broadcasting will behave, you can use `expand_as()` or `expand()` to explicitly see what the broadcasted shape would be. This makes the implicit expansion visible.

```python
import torch

vector = torch.tensor([1.0, 2.0, 3.0])        # [3]
matrix = torch.randn(4, 3)                    # [4, 3]

# What does 'vector' look like after broadcasting to match 'matrix'?
expanded = vector.unsqueeze(0).expand_as(matrix)
print(f"Vector [3] expanded to match [4,3]:\n{expanded}")
# The vector [1, 2, 3] is repeated 4 times to create a [4, 3] matrix.
# But broadcasting does this virtually — no memory is actually copied.
```

---

## 1.7 Device Management — CPU vs GPU

### 1.7.1 Why GPUs Are Faster for Deep Learning

A CPU has a few powerful cores (typically 8 to 16) optimized for sequential tasks with complex logic. Each core handles one task at a time but handles it very well, with sophisticated branch prediction, caching, and instruction reordering. A GPU has thousands of simpler cores optimized for parallel arithmetic. Each core is individually weak compared to a CPU core, but the sheer number of them working simultaneously makes GPUs incredibly fast for certain types of computation.

Matrix multiplication is inherently parallel: each element of the output matrix can be computed independently (it is just a dot product of one row and one column). When you multiply a `[1024, 512]` matrix by a `[512, 256]` matrix, there are 1024 × 256 = 262,144 output elements to compute, and a GPU can compute many of them simultaneously.

For a typical deep learning training loop (which is dominated by matrix multiplications and element-wise operations), a modern NVIDIA GPU provides 10x to 100x speedup over a CPU. This is not a micro-optimization — it is the difference between a model taking 10 minutes to train versus 10 hours.

### 1.7.2 The Device Model in PyTorch

Every tensor in PyTorch lives on a specific device: either `cpu` or `cuda:N` (where N is the GPU index, starting at 0). Apple Silicon users also have `mps` (Metal Performance Shaders) for GPU acceleration on M1/M2/M3/M4 chips. The fundamental rule is that **all tensors involved in an operation must be on the same device.** If you try to add a CPU tensor to a GPU tensor, PyTorch will raise a RuntimeError.

```python
import torch

# The standard device selection pattern
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Creating tensors directly on a device
t_cpu = torch.randn(3, 3)                     # Default: CPU
t_gpu = torch.randn(3, 3, device=device)      # Directly on GPU (if available)
print(f"CPU tensor device: {t_cpu.device}")
print(f"GPU tensor device: {t_gpu.device}")

# Moving tensors between devices
t_moved = t_cpu.to(device)                     # CPU -> GPU
t_back = t_moved.cpu()                         # GPU -> CPU
# Also valid: t_moved.to("cpu")

# Moving a model to GPU (you'll do this in every training script)
# model = MyModel()
# model = model.to(device)
# This moves ALL of the model's parameters (weights, biases) to the GPU.
```

### 1.7.3 The Standard Device-Portable Code Pattern

The best practice is to define a `device` variable at the top of your code and use it everywhere. This makes your code run on GPU when available and fall back to CPU transparently.

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create data on the device
data = torch.randn(32, 10, device=device)
labels = torch.randint(0, 5, (32,), device=device)

# Or move existing data to the device
# data = data.to(device)
# labels = labels.to(device)

# In a training loop, you'll see this pattern:
# for batch_data, batch_labels in train_loader:
#     batch_data = batch_data.to(device)
#     batch_labels = batch_labels.to(device)
#     output = model(batch_data)
#     loss = criterion(output, batch_labels)
```

### 1.7.4 Performance Comparison: CPU vs GPU

Here is a concrete benchmark you can run in Colab to see the GPU speedup firsthand.

```python
import torch
import time

if torch.cuda.is_available():
    sizes = [1024, 2048, 4096]
    for size in sizes:
        a_cpu = torch.randn(size, size)
        b_cpu = torch.randn(size, size)

        # CPU timing
        start = time.time()
        _ = a_cpu @ b_cpu
        cpu_time = time.time() - start

        # GPU timing
        a_gpu = a_cpu.cuda()
        b_gpu = b_cpu.cuda()
        torch.cuda.synchronize()              # Ensure GPU is ready
        start = time.time()
        _ = a_gpu @ b_gpu
        torch.cuda.synchronize()              # Wait for GPU to finish
        gpu_time = time.time() - start

        print(f"Size {size}x{size}: CPU={cpu_time:.4f}s, "
              f"GPU={gpu_time:.4f}s, Speedup={cpu_time/gpu_time:.1f}x")
else:
    print("GPU not available. Enable it in Colab: Runtime > Change runtime type > T4 GPU")
```

### 1.7.5 Common GPU Pitfalls and How to Fix Them

**Out of Memory (OOM)**: GPUs have limited memory (16 GB on a Tesla T4). If your batch size is too large or your model is too big, you will see a "CUDA out of memory" error. The fixes, in order of preference, are: reduce batch size, use gradient accumulation (simulate a large batch by accumulating gradients over multiple small batches), enable mixed-precision training (`torch.cuda.amp.autocast()`), use gradient checkpointing, or use a smaller model.

```python
import torch

# Checking GPU memory usage
if torch.cuda.is_available():
    print(f"Total GPU memory:     {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    print(f"Currently allocated:  {torch.cuda.memory_allocated() / 1e9:.3f} GB")
    print(f"Currently cached:     {torch.cuda.memory_reserved() / 1e9:.3f} GB")

    # If you hit OOM, try clearing the cache:
    torch.cuda.empty_cache()
```

**Forgetting to move tensors**: If your model is on GPU but you create a new tensor on CPU (which is the default), operations between them will fail. Always create tensors on the target device or move them immediately.

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# WRONG: creates on CPU, model is on GPU
# new_tensor = torch.zeros(3, 3)

# RIGHT: create directly on the target device
new_tensor = torch.zeros(3, 3, device=device)
```

**NumPy conversion**: `.numpy()` only works on CPU tensors with no gradient tracking. If your tensor is on GPU or requires gradients, you need the full pattern: `tensor.detach().cpu().numpy()`.

**Synchronization**: GPU operations are asynchronous. When you time GPU code, you must call `torch.cuda.synchronize()` before the timer starts and stops. Otherwise, you measure the time to queue the operation, not the time to execute it.

---

## 1.8 NumPy Interoperability

Since much of the data science ecosystem (Pandas, scikit-learn, matplotlib, OpenCV, PIL) operates on NumPy arrays, you need to convert between NumPy and PyTorch frequently. The conversion is designed to be seamless, but there are important subtleties around memory sharing.

### 1.8.1 NumPy to PyTorch

There are two ways to convert, and the difference is whether they share memory.

```python
import numpy as np
import torch

np_array = np.array([[1.0, 2.0], [3.0, 4.0]])

# Method 1: torch.from_numpy() — SHARES memory (fast, zero-copy)
shared_tensor = torch.from_numpy(np_array)
# Changes to np_array will be reflected in shared_tensor, and vice versa!

# Method 2: torch.tensor() — COPIES data (safe, independent)
copied_tensor = torch.tensor(np_array)
# This is an independent copy. Changes to one don't affect the other.

# Demonstrating shared memory:
np_array[0, 0] = 999.0
print(f"NumPy:       {np_array[0, 0]}")          # 999.0
print(f"from_numpy:  {shared_tensor[0, 0]}")     # 999.0 — changed!
print(f"torch.tensor: {copied_tensor[0, 0]}")    # 1.0 — unchanged

# Which to use?
# - from_numpy when you want efficiency and won't modify the original
# - torch.tensor when you need a safe, independent copy
```

### 1.8.2 PyTorch to NumPy

Converting back to NumPy has restrictions: the tensor must be on CPU and must not require gradients (or must be detached from the computation graph).

```python
import torch
import numpy as np

# Simple case: CPU tensor, no gradients
t = torch.tensor([1.0, 2.0, 3.0])
np_array = t.numpy()                          # Shares memory
print(f"NumPy array: {np_array}")

# GPU tensor: must move to CPU first
if torch.cuda.is_available():
    gpu_tensor = torch.randn(3, device="cuda")
    # gpu_tensor.numpy()  # ERROR! Can't convert CUDA tensor to NumPy
    np_from_gpu = gpu_tensor.cpu().numpy()    # Move to CPU first
    print(f"From GPU: {np_from_gpu}")

# Tensor with gradients: must detach first
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * 2
# y.numpy()  # ERROR! Can't convert tensor that requires grad
np_from_grad = y.detach().numpy()             # Detach from computation graph
print(f"From grad tensor: {np_from_grad}")

# THE UNIVERSAL SAFE PATTERN (works in every situation):
# np_array = tensor.detach().cpu().numpy()
# This handles GPU tensors, gradient-tracked tensors, and plain tensors.
```

### 1.8.3 Practical Workflow: Loading Data with Pandas/NumPy, Training with PyTorch

Here is a realistic example showing the typical data pipeline from raw data to PyTorch tensors.

```python
import numpy as np
import torch

# Step 1: Load data (normally you'd use pandas)
# Simulating: 50 samples, 4 features, 1 label column
np.random.seed(42)
raw_data = np.random.randn(50, 4).astype(np.float32)
raw_labels = np.random.randint(0, 3, size=50).astype(np.int64)

# Step 2: Preprocess with NumPy (normalize)
mean = raw_data.mean(axis=0)
std = raw_data.std(axis=0)
normalized_data = (raw_data - mean) / std

# Step 3: Convert to PyTorch tensors
features = torch.from_numpy(normalized_data)   # float32 tensor
labels = torch.from_numpy(raw_labels)          # int64 tensor (required for CE loss)

# Step 4: Move to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
features = features.to(device)
labels = labels.to(device)

print(f"Features: shape={features.shape}, dtype={features.dtype}, device={features.device}")
print(f"Labels:   shape={labels.shape}, dtype={labels.dtype}, device={labels.device}")
```

---

## 1.9 Real-World Use Cases for Tensor Operations

This section shows how tensor operations come together for each major data type you will encounter in deep learning projects. Each use case demonstrates the complete pipeline: what the raw data looks like, how it becomes a tensor, and what operations you perform on it.

### 1.9.1 Image Processing

A single color image is a 3D tensor of shape `[channels, height, width]`. The three channels are Red, Green, and Blue, each containing a 2D grid of intensity values (0 to 255 for integers, or 0.0 to 1.0 for floats).

```python
import torch

# Simulate a batch of 4 color images (3 channels, 64x64 pixels)
torch.manual_seed(42)
image_batch = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8)
print(f"Image batch shape: {image_batch.shape}")  # [4, 3, 64, 64]

# Convert to float and normalize to [0, 1]
images_float = image_batch.float() / 255.0

# Standard ImageNet normalization
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
normalized = (images_float - mean) / std

# Crop the center 32x32 region from all images
h_start, w_start = 16, 16
cropped = normalized[:, :, h_start:h_start+32, w_start:w_start+32]
print(f"Cropped shape: {cropped.shape}")  # [4, 3, 32, 32]

# Flip all images horizontally (data augmentation)
flipped = torch.flip(normalized, dims=[3])  # Flip along width dimension
print(f"Flipped shape: {flipped.shape}")  # [4, 3, 64, 64]

# Convert from CHW to HWC format (for matplotlib display)
display_image = normalized[0].permute(1, 2, 0)  # [3, 64, 64] -> [64, 64, 3]
print(f"Display format: {display_image.shape}")
```

### 1.9.2 Natural Language Processing

Text is converted to tensors through tokenization. Each word (or subword) is mapped to an integer ID using a vocabulary. A sentence becomes a 1D tensor of integer IDs, and a batch of sentences becomes a 2D tensor of shape `[batch_size, sequence_length]`.

```python
import torch

# Simulate a vocabulary: word -> integer ID
vocab = {"<pad>": 0, "the": 1, "cat": 2, "sat": 3, "on": 4,
         "mat": 5, "dog": 6, "ran": 7, "fast": 8}

# Tokenize sentences into integer IDs
sentences = [
    [1, 2, 3, 4, 1, 5],       # "the cat sat on the mat" (6 tokens)
    [1, 6, 7, 8],              # "the dog ran fast" (4 tokens)
    [1, 2, 7],                 # "the cat ran" (3 tokens)
]

# Pad to the same length (max length = 6)
max_len = max(len(s) for s in sentences)
padded = [s + [0] * (max_len - len(s)) for s in sentences]

# Convert to tensor
token_ids = torch.tensor(padded, dtype=torch.long)
print(f"Token IDs:\n{token_ids}")
print(f"Shape: {token_ids.shape}")        # [3, 6] — 3 sentences, 6 tokens each

# Create attention mask (1 for real tokens, 0 for padding)
attention_mask = (token_ids != 0).float()
print(f"Attention mask:\n{attention_mask}")

# Simulate embedding lookup: each token ID -> a vector of size 16
embedding_dim = 16
embedding_matrix = torch.randn(len(vocab), embedding_dim)
# Use the token IDs as indices into the embedding matrix
embedded = embedding_matrix[token_ids]    # Fancy indexing!
print(f"Embedded shape: {embedded.shape}")  # [3, 6, 16]
```

### 1.9.3 Tabular Data

A CSV file becomes a 2D tensor after converting categorical columns to numbers and handling missing values.

```python
import torch
import numpy as np

# Simulate a dataset: 100 customers with 6 features
np.random.seed(42)
n_samples = 100

# Mixed features (typical of business data)
age = np.random.normal(35, 10, n_samples)
income = np.random.normal(60000, 20000, n_samples)
credit_score = np.random.normal(700, 50, n_samples)
num_products = np.random.randint(1, 8, n_samples)
is_active = np.random.choice([0, 1], n_samples)         # Binary
tenure_years = np.random.exponential(3, n_samples)

# Stack into a feature matrix
features = np.column_stack([age, income, credit_score,
                             num_products, is_active, tenure_years])

# Labels: will the customer churn? (binary classification)
labels = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])

# Convert to PyTorch
X = torch.tensor(features, dtype=torch.float32)
y = torch.tensor(labels, dtype=torch.long)

# Normalize features (z-score)
mean = X.mean(dim=0)
std = X.std(dim=0)
X_normalized = (X - mean) / std

# Split into train/test (80/20)
n_train = int(0.8 * n_samples)
indices = torch.randperm(n_samples)
X_train, X_test = X_normalized[indices[:n_train]], X_normalized[indices[n_train:]]
y_train, y_test = y[indices[:n_train]], y[indices[n_train:]]

print(f"Training set: X={X_train.shape}, y={y_train.shape}")
print(f"Test set:     X={X_test.shape}, y={y_test.shape}")
print(f"Feature means after normalization: {X_normalized.mean(dim=0)}")
```

### 1.9.4 Time Series

Sensor readings over time are naturally sequential. The standard format is `[batch, sequence_length, features]`.

```python
import torch

# Simulate IoT sensor data: 50 devices, 100 timesteps, 3 sensors each
torch.manual_seed(42)
n_devices = 50
seq_length = 100
n_sensors = 3

# Generate realistic-looking time series with trends
time = torch.linspace(0, 10, seq_length)
data = torch.zeros(n_devices, seq_length, n_sensors)
for i in range(n_devices):
    # Temperature: sinusoidal pattern + noise
    data[i, :, 0] = 20 + 5 * torch.sin(time + torch.randn(1)) + torch.randn(seq_length) * 0.5
    # Pressure: gradual trend + noise
    data[i, :, 1] = 1013 + 2 * time + torch.randn(seq_length) * 1.0
    # Humidity: random walk
    data[i, :, 2] = 50 + torch.cumsum(torch.randn(seq_length) * 0.5, dim=0)

print(f"Time series shape: {data.shape}")  # [50, 100, 3]

# Common operations on time series:
# 1. Get the last timestep for each device (for prediction)
last_timestep = data[:, -1, :]
print(f"Last timestep shape: {last_timestep.shape}")  # [50, 3]

# 2. Compute rolling statistics
window = 10
rolling_mean = data.unfold(1, window, 1).mean(dim=-1)
print(f"Rolling mean shape: {rolling_mean.shape}")  # [50, 91, 3]

# 3. Normalize each sensor independently across time
mean = data.mean(dim=1, keepdim=True)   # [50, 1, 3]
std = data.std(dim=1, keepdim=True)     # [50, 1, 3]
normalized = (data - mean) / std        # Broadcasting: [50, 100, 3]
print(f"Normalized shape: {normalized.shape}")
```

### 1.9.5 Audio Processing

Audio signals are 1D time series of amplitude values. For deep learning, they are typically converted to spectrograms (2D representations of frequency content over time).

```python
import torch

# Simulate raw audio: 16000 samples per second (16 kHz), 2 seconds
sample_rate = 16000
duration = 2.0
n_samples = int(sample_rate * duration)

# Generate a simple audio signal (440 Hz sine wave + noise)
t = torch.linspace(0, duration, n_samples)
audio = torch.sin(2 * 3.14159 * 440 * t) + 0.1 * torch.randn(n_samples)
print(f"Raw audio shape: {audio.shape}")   # [32000]

# In practice, you'd convert this to a mel spectrogram using torchaudio:
# import torchaudio
# spectrogram = torchaudio.transforms.MelSpectrogram()(audio)
# Shape would be something like [1, n_mels, n_time_frames]

# For batch processing:
audio_batch = torch.randn(8, n_samples)   # 8 audio clips
print(f"Audio batch shape: {audio_batch.shape}")  # [8, 32000]
```

### 1.9.6 Graph and Point Cloud Data

For 3D computer vision and molecular modeling, data comes as point clouds (sets of 3D coordinates) or graphs (nodes with features and edges).

```python
import torch

# Point cloud: 1000 3D points (x, y, z) representing a 3D object
point_cloud = torch.randn(1000, 3)
print(f"Point cloud shape: {point_cloud.shape}")  # [1000, 3]

# Batch of point clouds (different objects might have different numbers of points,
# but are typically padded to the same size)
batch_points = torch.randn(8, 1024, 3)    # 8 objects, 1024 points each, xyz
print(f"Batch shape: {batch_points.shape}")  # [8, 1024, 3]

# Compute pairwise distances between all points in one cloud
# This is a matrix operation: each element [i,j] is the distance from point i to point j
points = point_cloud[:100]  # Use first 100 for demo
diff = points.unsqueeze(0) - points.unsqueeze(1)  # [100, 1, 3] - [1, 100, 3] -> [100, 100, 3]
distances = torch.sqrt((diff ** 2).sum(dim=2))     # [100, 100]
print(f"Distance matrix shape: {distances.shape}")
```

---

## 1.10 Hands-On Code — Google Colab Notebook

All explanations above come alive in the code below. Each cell is designed to run independently in Google Colab. Copy these into separate cells in a Colab notebook and run them sequentially.

---

### Cell 1: Environment Verification

```python
# ============================================================================
# CELL 1: Verify your environment
# ============================================================================
import torch
import numpy as np

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device name : {torch.cuda.get_device_name(0)}")
    print(f"GPU memory      : {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device    : {device}")
```

### Cell 2: Creating Tensors

```python
# ============================================================================
# CELL 2: Every way to create tensors
# ============================================================================
import torch

# From Python lists
scalar = torch.tensor(42)
vector = torch.tensor([1, 2, 3, 4, 5])
matrix = torch.tensor([[1, 2, 3], [4, 5, 6]])
tensor_3d = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])

print("=== From Lists ===")
print(f"Scalar: {scalar}, shape={scalar.shape}, ndim={scalar.ndim}")
print(f"Vector: {vector}, shape={vector.shape}")
print(f"Matrix shape: {matrix.shape}, 3D shape: {tensor_3d.shape}")
print()

# Factory functions
torch.manual_seed(42)
print("=== Factory Functions ===")
print(f"zeros(3,4) shape: {torch.zeros(3,4).shape}, dtype: {torch.zeros(3,4).dtype}")
print(f"ones(2,3):\n{torch.ones(2,3)}")
print(f"full(2,3, val=7):\n{torch.full((2,3), 7.0)}")
print(f"eye(3):\n{torch.eye(3)}")
print(f"rand(2,3):\n{torch.rand(2,3)}")
print(f"randn(2,3):\n{torch.randn(2,3)}")
print(f"randint(0,10, (2,3)):\n{torch.randint(0,10,(2,3))}")
print(f"arange(0,10,2): {torch.arange(0,10,2)}")
print(f"linspace(0,1,5): {torch.linspace(0,1,5)}")
```

### Cell 3: Tensor Properties and Type Casting

```python
# ============================================================================
# CELL 3: Properties and type casting
# ============================================================================
import torch

t = torch.rand(3, 4, 5)
print("=== Properties ===")
print(f"Shape:     {t.shape}")
print(f"Ndim:      {t.ndim}")
print(f"Dtype:     {t.dtype}")
print(f"Device:    {t.device}")
print(f"Numel:     {t.numel()}")
print(f"Req grad:  {t.requires_grad}")
print()

print("=== Type Casting ===")
int_t = torch.tensor([1, 2, 3])
print(f"Original:  {int_t.dtype}")
print(f".float():  {int_t.float().dtype}")
print(f".double(): {int_t.double().dtype}")
print(f".half():   {int_t.half().dtype}")
print(f".bool():   {torch.tensor([0,1,0,1]).bool()}")
```

### Cell 4: Element-wise Operations

```python
# ============================================================================
# CELL 4: Element-wise operations and math functions
# ============================================================================
import torch

a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])

print("=== Arithmetic ===")
print(f"a + b:\n{a + b}\n")
print(f"a * b (element-wise, NOT matmul):\n{a * b}\n")
print(f"a ** 2:\n{a ** 2}\n")

print("=== Math Functions ===")
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"ReLU (clamp min=0): {torch.clamp(x, min=0)}")
print(f"Sigmoid: {torch.sigmoid(x)}")
print(f"Exp: {torch.exp(torch.tensor([0.0, 1.0, 2.0]))}")
print(f"Log: {torch.log(torch.tensor([1.0, 2.718, 7.389]))}")

print("\n=== Computing Accuracy ===")
preds = torch.tensor([3, 1, 4, 1, 5])
labels = torch.tensor([3, 1, 4, 2, 5])
acc = (preds == labels).float().mean()
print(f"Accuracy: {acc:.0%}")
```

### Cell 5: Matrix Multiplication

```python
# ============================================================================
# CELL 5: Matrix multiplication — the heart of neural networks
# ============================================================================
import torch
torch.manual_seed(42)

# Basic matmul
A = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # [2, 3]
B = torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])  # [3, 2]
C = A @ B  # [2, 3] @ [3, 2] -> [2, 2]
print(f"A {A.shape} @ B {B.shape} = C {C.shape}")
print(f"C:\n{C}\n")

# Neural network layer simulation
batch_size, in_feat, out_feat = 4, 5, 3
inputs = torch.randn(batch_size, in_feat)
weights = torch.randn(out_feat, in_feat)
bias = torch.randn(out_feat)
output = inputs @ weights.T + bias
print(f"Layer: [{batch_size},{in_feat}] @ [{in_feat},{out_feat}] + [{out_feat}] = {output.shape}")
print(f"Output:\n{output}\n")

# CRITICAL: * vs @
print("=== * vs @ ===")
X = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
Y = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
print(f"X * Y (element-wise):\n{X * Y}")
print(f"X @ Y (matrix multiply):\n{X @ Y}")
```

### Cell 6: Reduction Operations

```python
# ============================================================================
# CELL 6: Reductions (sum, mean, max, argmax)
# ============================================================================
import torch

t = torch.tensor([[1.0, 2.0, 3.0],
                   [4.0, 5.0, 6.0],
                   [7.0, 8.0, 9.0]])
print(f"Tensor:\n{t}\n")

print(f"sum():      {t.sum()}")
print(f"sum(dim=0): {t.sum(dim=0)}  (collapse rows)")
print(f"sum(dim=1): {t.sum(dim=1)}  (collapse cols)")
print(f"mean():     {t.mean()}")
print(f"std(dim=0): {t.std(dim=0)}\n")

# argmax for classification
preds = torch.tensor([[0.1, 0.7, 0.2],
                       [0.8, 0.1, 0.1],
                       [0.3, 0.3, 0.4]])
classes = preds.argmax(dim=1)
print(f"Predictions:\n{preds}")
print(f"Predicted classes: {classes}")

# keepdim for broadcasting
data = torch.randn(5, 3)
mean = data.mean(dim=0, keepdim=True)
centered = data - mean
print(f"\nCentered means: {centered.mean(dim=0)}")
```

### Cell 7: Reshaping Operations

```python
# ============================================================================
# CELL 7: Reshaping (view, flatten, unsqueeze, permute)
# ============================================================================
import torch

t = torch.arange(24, dtype=torch.float32)
print(f"Original: shape={t.shape}\n")

print(f"view(4,6):   {t.view(4,6).shape}")
print(f"view(2,3,4): {t.view(2,3,4).shape}")
print(f"view(-1,6):  {t.view(-1,6).shape}\n")

v = torch.tensor([1.0, 2.0, 3.0])
print(f"unsqueeze(0): {v.unsqueeze(0).shape}")
print(f"unsqueeze(1): {v.unsqueeze(1).shape}\n")

s = torch.zeros(1, 3, 1, 4, 1)
print(f"Before squeeze: {s.shape}")
print(f"After squeeze:  {s.squeeze().shape}\n")

# CNN flatten pattern
conv_out = torch.randn(8, 64, 7, 7)
flat = conv_out.flatten(1)
print(f"CNN output: {conv_out.shape} -> flatten(1): {flat.shape}\n")

# Image format conversion
img_hwc = torch.randn(224, 224, 3)
img_chw = img_hwc.permute(2, 0, 1)
print(f"HWC {img_hwc.shape} -> CHW {img_chw.shape}")
```

### Cell 8: Indexing and Masking

```python
# ============================================================================
# CELL 8: Indexing, slicing, and boolean masking
# ============================================================================
import torch

t = torch.tensor([[10, 20, 30, 40],
                   [50, 60, 70, 80],
                   [90, 100, 110, 120]])

print("=== Indexing ===")
print(f"t[1, 2] = {t[1, 2]}")
print(f"Row 0:   {t[0]}")
print(f"Col 1:   {t[:, 1]}")
print(f"Slice:   {t[0:2, 1:3]}\n")

print("=== Boolean Masking ===")
mask = t > 50
print(f"Mask (>50):\n{mask}")
print(f"Selected: {t[mask]}\n")

# Manual ReLU via masking
x = torch.tensor([-3.0, -1.0, 0.0, 2.0, 5.0])
result = x.clone()
result[result < 0] = 0
print(f"ReLU: {x} -> {result}\n")

# Extracting true class probabilities (used in loss computation)
batch_size, num_classes = 4, 5
probs = torch.softmax(torch.randn(batch_size, num_classes), dim=1)
true_labels = torch.tensor([2, 0, 4, 1])
true_probs = probs[torch.arange(batch_size), true_labels]
print(f"True class probabilities: {true_probs}")
```

### Cell 9: Broadcasting

```python
# ============================================================================
# CELL 9: Broadcasting patterns
# ============================================================================
import torch

matrix = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
row = torch.tensor([10.0, 20.0, 30.0])
col = torch.tensor([[100.0], [200.0]])

print(f"Matrix [2,3] + Row [3]:\n{matrix + row}\n")
print(f"Matrix [2,3] + Col [2,1]:\n{matrix + col}\n")

# Normalization via broadcasting
torch.manual_seed(0)
data = torch.randn(5, 3) * 10 + 50
mean = data.mean(dim=0)
std = data.std(dim=0)
normalized = (data - mean) / std
print(f"Normalized means: {normalized.mean(dim=0)}")
print(f"Normalized stds:  {normalized.std(dim=0)}")
```

### Cell 10: Device Management and NumPy Interop

```python
# ============================================================================
# CELL 10: Device management and NumPy conversion
# ============================================================================
import torch
import numpy as np

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# NumPy -> PyTorch
np_arr = np.array([[1.0, 2.0], [3.0, 4.0]])
shared = torch.from_numpy(np_arr)
copied = torch.tensor(np_arr)
np_arr[0, 0] = 999
print(f"Shared memory demo:")
print(f"  from_numpy sees change: {shared[0, 0]}")
print(f"  torch.tensor is safe:   {copied[0, 0]}\n")

# Device transfer
t = torch.rand(3, 3)
t_device = t.to(device)
print(f"Tensor on {t_device.device}")
t_cpu = t_device.cpu()
as_numpy = t_cpu.numpy()
print(f"Back to NumPy: {as_numpy.shape}\n")

# GPU speed test
if torch.cuda.is_available():
    import time
    size = 4096
    a, b = torch.randn(size, size), torch.randn(size, size)
    start = time.time(); _ = a @ b; cpu_t = time.time() - start
    ag, bg = a.cuda(), b.cuda()
    torch.cuda.synchronize(); start = time.time()
    _ = ag @ bg
    torch.cuda.synchronize(); gpu_t = time.time() - start
    print(f"Matmul {size}x{size}: CPU={cpu_t:.3f}s, GPU={gpu_t:.4f}s, Speedup={cpu_t/gpu_t:.0f}x")
```

### Cell 11: Comprehensive Practice Exercise

```python
# ============================================================================
# CELL 11: End-to-end exercise — Student exam scores analysis
# ============================================================================
import torch

torch.manual_seed(42)

# Step 1: Generate data — 20 students, 4 subjects
raw = torch.stack([
    torch.normal(mean=72.0, std=12.0, size=(20,)),
    torch.normal(mean=65.0, std=15.0, size=(20,)),
    torch.normal(mean=78.0, std=10.0, size=(20,)),
    torch.normal(mean=70.0, std=13.0, size=(20,)),
], dim=1)
raw = torch.clamp(raw, min=0, max=100)
subjects = ["Math", "Science", "English", "History"]

print("=== Raw Data ===")
print(f"Shape: {raw.shape}")
for i, s in enumerate(subjects):
    print(f"  {s}: mean={raw[:,i].mean():.1f}, std={raw[:,i].std():.1f}")

# Step 2: Normalize
mean = raw.mean(dim=0)
std = raw.std(dim=0)
normalized = (raw - mean) / std
print(f"\n=== Normalized (should be ~0 mean, ~1 std) ===")
print(f"Means: {normalized.mean(dim=0).tolist()}")
print(f"Stds:  {[f'{x:.2f}' for x in normalized.std(dim=0).tolist()]}")

# Step 3: Find top students
avg = raw.mean(dim=1)
top3 = avg.argsort(descending=True)[:3]
print(f"\n=== Top 3 Students ===")
for rank, idx in enumerate(top3):
    print(f"  #{rank+1}: Student {idx.item()} — Avg: {avg[idx]:.1f}")

# Step 4: Subject correlations (which subjects scores move together?)
centered = raw - raw.mean(dim=0)
cov = (centered.T @ centered) / (raw.shape[0] - 1)
std_outer = raw.std(dim=0).unsqueeze(1) @ raw.std(dim=0).unsqueeze(0)
corr = cov / std_outer
print(f"\n=== Correlation Matrix ===")
print(f"{'':>10}", end="")
for s in subjects: print(f"{s:>10}", end="")
print()
for i, s in enumerate(subjects):
    print(f"{s:>10}", end="")
    for j in range(4):
        print(f"{corr[i,j]:>10.2f}", end="")
    print()

# Step 5: Ready for a neural network
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_input = normalized.to(device)
print(f"\n=== Ready for Model ===")
print(f"Shape: {model_input.shape}, Device: {model_input.device}, Dtype: {model_input.dtype}")
```

---

## 1.11 Section 1 Summary — What You Learned and Why It Matters

This section has given you the complete foundation for working with PyTorch. Here is a recap of every major concept and its role in the deep learning workflow.

**Tensors** are the fundamental data structure of deep learning. Every image, sentence, audio clip, and spreadsheet row must be converted into a tensor before any neural network can process it. You now know how to create tensors from Python lists, from factory functions, from random distributions, and from NumPy arrays. You know how to inspect their shape, data type, device location, and total number of elements.

**Element-wise operations** (addition, multiplication, exponentiation, mathematical functions) are used inside activation functions (ReLU, sigmoid), normalization (dividing by standard deviation), masking (dropout multiplies activations by random 0s and 1s), and residual connections (adding the input to the layer's output). Understanding that `*` is element-wise and `@` is matrix multiplication prevents one of the most common beginner bugs.

**Matrix multiplication** (`@`) is the single most important operation — it is what gives a neural network layer its ability to transform inputs into outputs. A single fully connected layer computes `output = input @ weights.T + bias`. A batch of inputs is processed simultaneously through a single matrix multiplication. Attention mechanisms in transformers are built from matrix multiplications. The speed of matrix multiplication on GPUs is what makes deep learning practical.

**Reduction operations** (sum, mean, max, argmax) are used to compute loss values (averaging per-sample losses across a batch), extract predicted classes (argmax of the output probabilities), aggregate statistics across batches (mean accuracy over an epoch), and compute normalization statistics (per-feature mean and standard deviation). The `dim` parameter controls which axis gets collapsed, and `keepdim=True` preserves the dimensionality for correct broadcasting.

**Reshaping operations** (view, reshape, flatten, unsqueeze, squeeze, permute) are the glue between layers. Different layer types expect different input shapes: convolutional layers expect 4D `[batch, channels, height, width]`, fully connected layers expect 2D `[batch, features]`, and recurrent layers expect 3D `[batch, sequence, features]`. Reshaping bridges these expectations. The `flatten(1)` operation that connects convolutional layers to fully connected layers is one of the most common reshaping patterns in image classification models.

**Broadcasting** lets you perform operations on tensors of different shapes without manually expanding them. It powers bias addition (adding a `[output_size]` bias to a `[batch_size, output_size]` output), normalization (subtracting a `[features]` mean from a `[samples, features]` dataset), and image normalization (subtracting `[3, 1, 1]` channel means from a `[batch, 3, H, W]` image batch). Understanding the three broadcasting rules (align from right, dimensions must be equal or 1, missing dimensions are padded with 1) prevents shape mismatch errors.

**Device management** (CPU vs GPU) is how you unlock the massive parallelism of modern GPUs. The standard pattern of defining `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` and using `.to(device)` everywhere makes your code portable between GPU and CPU environments. Moving data to GPU before computation and back to CPU for logging and NumPy conversion is a workflow you will follow in every PyTorch project.

**NumPy interoperability** bridges the data preprocessing ecosystem (Pandas, scikit-learn, matplotlib) with PyTorch's training ecosystem. `torch.from_numpy()` creates a shared-memory tensor (fast but coupled), while `torch.tensor()` creates an independent copy (safe). The universal safe conversion pattern `tensor.detach().cpu().numpy()` works from any device and any gradient state.

In the next section, we will explore **Autograd**, PyTorch's automatic differentiation engine. This is where tensors stop being "just arrays" and become the building blocks of a learning machine. Autograd is the mechanism that watches your computations and automatically figures out how to adjust every weight in your model to reduce error — and it is the most important concept to understand deeply before building your first neural network.

---

*End of Section 1. Proceed to Section 2: Autograd when ready.*
