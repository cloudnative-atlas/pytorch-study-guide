# Python Fluency Guide for PyTorch Practitioners
## Everything You Need Before Writing Your First Neural Network

---

## Why This Guide Exists

PyTorch is a Python library, and it leans heavily on Python's intermediate and advanced features. A typical PyTorch project uses classes with inheritance, context managers, decorators, generators, lambda functions, and the module/package system — all in the first few files. If any of these concepts feel unfamiliar, you will spend more time deciphering Python syntax than understanding deep learning concepts.

This guide covers every Python concept that appears in real PyTorch code, ordered from foundational to advanced. Each concept includes a clear explanation of what it does, why it exists, at least one standalone example, and a note on where it shows up in PyTorch. By the end, you will be able to read any PyTorch codebase fluently.

---

# PART 1: THE FOUNDATIONS

---

## 1.1 Variables and Data Types

A variable in Python is a name that refers to a value stored in memory. Unlike languages such as Java or C++, Python does not require you to declare the type of a variable — it figures out the type automatically based on the value you assign. This feature is called **dynamic typing**.

Python has several built-in data types, but only a handful appear regularly in machine learning code. Understanding what each one stores and how it behaves is the first step.

### 1.1.1 Numeric Types: int, float, and bool

An **integer** (`int`) represents a whole number with no decimal point. Python integers have unlimited precision, meaning they can be arbitrarily large. In PyTorch, integers are used for things like batch sizes, epoch counts, layer dimensions, and class labels.

A **float** represents a decimal number. Python floats are 64-bit (double precision) by default, providing about 15 digits of precision. In PyTorch, most computations use 32-bit floats (`torch.float32`) for a balance between precision and speed, but Python's native floats are 64-bit. Numbers like learning rates (0.001), loss values (0.3456), and accuracy percentages (0.92) are all floats.

A **boolean** (`bool`) is either `True` or `False`. Booleans are actually a subclass of integers in Python, where `True` equals 1 and `False` equals 0. This means you can do arithmetic with them — for example, `sum([True, False, True, True])` gives 3, which is a handy trick for counting how many predictions are correct.

```python
# ============================================================================
# Numeric types in Python
# ============================================================================

# --- Integers ---
batch_size = 32          # How many samples to process at once
num_epochs = 100         # How many times to loop through the entire dataset
num_classes = 10         # For a classifier with 10 categories (e.g., digits 0-9)
hidden_dim = 256         # Number of neurons in a hidden layer

print(f"batch_size type: {type(batch_size)}")  # <class 'int'>

# --- Floats ---
learning_rate = 0.001    # Controls how big each weight update step is
dropout_rate = 0.5       # Probability of zeroing a neuron during training
loss_value = 2.3456      # Output of a loss function (how wrong the model is)
accuracy = 0.9234        # 92.34% of predictions were correct

print(f"learning_rate type: {type(learning_rate)}")  # <class 'float'>

# --- Booleans ---
use_gpu = True           # Flag to decide whether to move data to GPU
is_training = True       # Models behave differently in training vs evaluation
verbose = False          # Whether to print detailed progress

# The arithmetic trick with booleans:
predictions_correct = [True, False, True, True, False, True]
num_correct = sum(predictions_correct)  # True=1, False=0, so sum counts Trues
total = len(predictions_correct)
accuracy = num_correct / total
print(f"Accuracy: {num_correct}/{total} = {accuracy:.2%}")  # "66.67%"
```

### 1.1.2 Type Conversion (Casting)

Sometimes you need to convert between types. Python provides built-in functions for this. In PyTorch, type conversion happens frequently — for example, when you load class labels from a CSV as strings and need to convert them to integers, or when you need to convert an integer count to a float for division.

```python
# ============================================================================
# Type conversion
# ============================================================================

# String to number (common when reading data from files)
epoch_str = "50"
epoch_num = int(epoch_str)       # "50" -> 50
lr_str = "0.001"
lr_num = float(lr_str)           # "0.001" -> 0.001

# Float to integer (truncates, does NOT round)
loss = 2.789
truncated = int(loss)            # 2 (not 3 — it chops off the decimal)
rounded = round(loss, 1)         # 2.8 (round to 1 decimal place)

# Number to string (for logging and display)
accuracy = 0.9456
message = "Model accuracy: " + str(accuracy)   # Must convert to str for concatenation
# But f-strings (covered later) are much better for this.

# Number to boolean
# In Python, 0, 0.0, None, empty string "", and empty collections are "falsy"
# Everything else is "truthy"
print(bool(0))       # False
print(bool(1))       # True
print(bool(-3.14))   # True  — any nonzero number is truthy
print(bool(""))      # False — empty string
print(bool("hello")) # True  — non-empty string
```

The truthiness concept matters because you will write code like `if torch.cuda.is_available():` which returns a boolean, or `if len(dataset):` which is True if the dataset has any elements (because a nonzero integer is truthy).

---

## 1.2 Strings and String Formatting

Strings are sequences of characters. In machine learning code, strings appear as file paths, model names, log messages, configuration keys, and label names. The most important string skill for PyTorch is **f-string formatting**, which you will use in every single training loop to print progress.

### 1.2.1 String Basics

```python
# ============================================================================
# String fundamentals
# ============================================================================

# Three ways to create strings (all equivalent for simple strings)
model_name = "ResNet50"
dataset = 'CIFAR-10'
description = """This is a multi-line string.
It can span multiple lines without escape characters.
Useful for docstrings (documentation inside functions and classes)."""

# String concatenation
full_name = model_name + " trained on " + dataset
print(full_name)  # "ResNet50 trained on CIFAR-10"

# String repetition
separator = "=" * 50
print(separator)  # "==================================================" (50 equal signs)

# String length
print(len(model_name))  # 8

# Checking substrings
print("Net" in model_name)     # True — "Net" appears inside "ResNet50"
print("VGG" in model_name)     # False

# Common string methods
path = "  /data/models/best_model.pth  "
print(path.strip())            # Removes leading/trailing whitespace
print(path.strip().split("/")) # ['', 'data', 'models', 'best_model.pth']
print("hello world".upper())   # "HELLO WORLD"
print("Hello World".lower())   # "hello world"
print("model_v2".replace("v2", "v3"))  # "model_v3"
```

### 1.2.2 f-Strings (Formatted String Literals)

f-strings are Python's most powerful and readable way to embed expressions inside strings. You prefix the string with `f` and place expressions inside curly braces `{}`. This is what you will use inside every training loop to print epoch numbers, loss values, and accuracy.

```python
# ============================================================================
# f-strings — you will use these hundreds of times in PyTorch code
# ============================================================================

epoch = 15
total_epochs = 100
train_loss = 0.3456
val_loss = 0.4123
accuracy = 0.9234

# Basic embedding of variables
print(f"Epoch {epoch}/{total_epochs}")
# Output: "Epoch 15/100"

# Formatting floats: .Nf means N decimal places
print(f"Train Loss: {train_loss:.4f}")
# Output: "Train Loss: 0.3456"

print(f"Accuracy: {accuracy:.2%}")
# Output: "Accuracy: 92.34%" — the % multiplies by 100 and adds %

# Padding and alignment (useful for neat log tables)
for name, value in [("train_loss", 0.345), ("val_loss", 0.412), ("accuracy", 0.923)]:
    print(f"  {name:<12}: {value:.4f}")
# Output:
#   train_loss  : 0.3450
#   val_loss    : 0.4120
#   accuracy    : 0.9230
# The <12 means "left-align in a field 12 characters wide"

# Expressions inside f-strings (any valid Python expression works)
import time
start = time.time()
# ... imagine some computation here ...
time.sleep(0.5)  # Simulate work
elapsed = time.time() - start
print(f"Completed in {elapsed:.2f} seconds")
# Output: "Completed in 0.50 seconds"

# f-strings with conditionals
use_gpu = True
print(f"Device: {'cuda' if use_gpu else 'cpu'}")
# Output: "Device: cuda"
```

Every PyTorch tutorial and codebase you read will have lines like `print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")` inside the training loop. The `.item()` call converts a single-element PyTorch tensor to a plain Python number, and `:.4f` formats it to 4 decimal places.

---

## 1.3 Data Structures

Python has four essential collection types. Each has different properties around ordering, mutability (whether you can change it after creation), and uniqueness. All four appear in PyTorch code.

### 1.3.1 Lists

A **list** is an ordered, mutable collection that can hold elements of any type. Lists are the most versatile collection in Python. In PyTorch, you use lists to accumulate loss values during training, store layer configurations, collect file paths for a dataset, and build up training histories for plotting.

```python
# ============================================================================
# Lists
# ============================================================================

# --- Creating lists ---
empty_list = []
losses = [2.5, 2.3, 2.1, 1.8, 1.5]  # Loss values from 5 epochs
layer_sizes = [784, 256, 128, 10]      # Architecture: input -> hidden -> hidden -> output
mixed = [42, "hello", True, 3.14]      # Lists can hold any type (but rarely should)

# --- Accessing elements ---
print(losses[0])    # 2.5 — first element (0-indexed)
print(losses[-1])   # 1.5 — last element
print(losses[1:3])  # [2.3, 2.1] — slice from index 1 to 2 (3 is excluded)

# --- Modifying lists ---
losses.append(1.2)          # Add to the end: [2.5, 2.3, 2.1, 1.8, 1.5, 1.2]
losses.insert(0, 3.0)       # Insert at index 0: [3.0, 2.5, 2.3, ...]
losses.extend([1.0, 0.8])   # Add multiple elements to the end
removed = losses.pop()      # Remove and return the last element (0.8)
losses.remove(3.0)          # Remove the first occurrence of value 3.0

print(f"Final losses: {losses}")
print(f"Length: {len(losses)}")
print(f"Min loss: {min(losses)}, Max loss: {max(losses)}")

# --- Sorting ---
sorted_losses = sorted(losses)              # Returns a NEW sorted list
losses.sort()                                # Sorts IN PLACE (modifies original)
losses.sort(reverse=True)                    # Sort descending (highest first)

# --- Checking membership ---
print(1.5 in losses)  # True — the value 1.5 exists in the list

# --- Iterating (the most common operation) ---
for i, loss in enumerate(losses):
    print(f"  Epoch {i+1}: loss = {loss:.4f}")
# enumerate() gives you both the index (i) and the value (loss) at each step.
# This is how you loop through training epochs and know which epoch you're on.
```

### 1.3.2 Tuples

A **tuple** is an ordered, **immutable** collection. Once created, you cannot change, add, or remove elements. Tuples are used when data should not be accidentally modified. In PyTorch, tensor shapes are returned as tuples (technically a named tuple called `torch.Size`), and function arguments that represent fixed configurations are often tuples.

```python
# ============================================================================
# Tuples
# ============================================================================

# --- Creating tuples ---
image_shape = (3, 224, 224)    # (channels, height, width) — a fixed property
coordinates = (10.5, 20.3)
single_element = (42,)         # The trailing comma is required for single-element tuples
empty_tuple = ()

# --- Accessing elements (same as lists) ---
channels = image_shape[0]      # 3
height = image_shape[1]        # 224

# --- Unpacking (assigning tuple elements to separate variables) ---
# This is EXTREMELY common in PyTorch code.
c, h, w = image_shape
print(f"Channels: {c}, Height: {h}, Width: {w}")

# Unpacking is used constantly with functions that return multiple values:
# In PyTorch, torch.max returns both the values and their indices:
# max_values, max_indices = torch.max(tensor, dim=1)

# You can also use _ to ignore values you don't need:
_, max_indices = (99.9, 5)  # We only care about the index, not the value
print(f"Index of max: {max_indices}")

# --- Tuples as dictionary keys (lists cannot be dictionary keys!) ---
# This works because tuples are immutable (hashable).
results = {}
results[(32, 0.001)] = 0.95     # batch_size=32, lr=0.001 -> accuracy=0.95
results[(64, 0.001)] = 0.93
results[(32, 0.01)]  = 0.88

# Look up the accuracy for a specific hyperparameter combination:
print(f"Accuracy for batch=32, lr=0.001: {results[(32, 0.001)]}")
```

### 1.3.3 Dictionaries

A **dictionary** (`dict`) is an unordered collection of key-value pairs. Keys must be unique and immutable (strings, numbers, or tuples). Dictionaries are the workhorse of configuration in PyTorch. Model hyperparameters, training configuration, optimizer settings, metric tracking, and even model weights (state dictionaries) are all stored as dictionaries.

```python
# ============================================================================
# Dictionaries
# ============================================================================

# --- Creating dictionaries ---
# Method 1: Curly brace syntax (most common)
config = {
    "model_name": "ResNet50",
    "batch_size": 32,
    "learning_rate": 0.001,
    "num_epochs": 100,
    "use_gpu": True,
    "hidden_layers": [256, 128, 64],  # Values can be any type, including lists
}

# Method 2: dict() constructor (useful when keys are simple strings)
optimizer_config = dict(lr=0.001, momentum=0.9, weight_decay=1e-4)

# --- Accessing values ---
print(config["model_name"])         # "ResNet50"
print(config.get("dropout", 0.5))   # 0.5 — .get() returns a default if key missing
# config["dropout"] would raise a KeyError since "dropout" doesn't exist.
# .get() is safer and very common in PyTorch code for optional configurations.

# --- Modifying dictionaries ---
config["dropout"] = 0.3             # Add a new key-value pair
config["batch_size"] = 64           # Update an existing value
del config["use_gpu"]               # Remove a key-value pair

# --- Checking for keys ---
if "learning_rate" in config:
    print(f"LR is set to {config['learning_rate']}")

# --- Iterating ---
# This pattern appears constantly when logging training metrics.
print("\n=== Training Configuration ===")
for key, value in config.items():
    print(f"  {key}: {value}")

# .keys() gives just keys, .values() gives just values, .items() gives both.

# --- Merging dictionaries (Python 3.9+) ---
defaults = {"batch_size": 32, "lr": 0.001, "epochs": 50}
overrides = {"lr": 0.01, "epochs": 100}  # User wants different lr and epochs
final_config = defaults | overrides       # overrides win on conflicts
print(f"\nMerged config: {final_config}")
# {'batch_size': 32, 'lr': 0.01, 'epochs': 100}

# In older Python: final_config = {**defaults, **overrides}

# --- Nested dictionaries ---
# PyTorch model state_dicts are nested structures.
training_history = {
    "epoch_1": {"train_loss": 2.3, "val_loss": 2.5, "accuracy": 0.45},
    "epoch_2": {"train_loss": 1.8, "val_loss": 2.1, "accuracy": 0.62},
    "epoch_3": {"train_loss": 1.2, "val_loss": 1.6, "accuracy": 0.78},
}

# Accessing nested values:
print(f"\nEpoch 2 val_loss: {training_history['epoch_2']['val_loss']}")
```

### 1.3.4 Sets

A **set** is an unordered collection of unique elements. Sets are less common than lists and dicts in PyTorch code, but they appear when you need to find unique class labels, check for duplicate file names, or compute intersections between groups.

```python
# ============================================================================
# Sets
# ============================================================================

# --- Creating sets ---
class_labels = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}  # 10 unique digit classes
augmentations = {"flip", "rotate", "crop", "color_jitter"}

# Duplicates are automatically removed:
predictions = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
print(f"Unique predictions: {predictions}")  # {1, 2, 3, 4, 5, 6, 9}

# --- Set operations ---
train_ids = {1, 2, 3, 4, 5, 6, 7, 8}
val_ids = {7, 8, 9, 10}

overlap = train_ids & val_ids       # Intersection: {7, 8} — DATA LEAK!
all_ids = train_ids | val_ids       # Union: {1, 2, 3, ..., 10}
train_only = train_ids - val_ids    # Difference: {1, 2, 3, 4, 5, 6}

# Catching data leakage between train and validation sets:
if train_ids & val_ids:
    print(f"WARNING: {len(overlap)} samples appear in both train and val!")
```

---

## 1.4 Control Flow

### 1.4.1 if / elif / else

Conditional logic is how your code makes decisions. In PyTorch, conditionals appear everywhere: choosing a device, selecting a loss function based on the task, adjusting behavior between training and evaluation, and implementing early stopping.

```python
# ============================================================================
# Conditional logic
# ============================================================================

# --- Basic if/elif/else ---
num_classes = 2

if num_classes == 2:
    loss_function = "BCEWithLogitsLoss"      # Binary classification
elif num_classes > 2:
    loss_function = "CrossEntropyLoss"        # Multi-class classification
else:
    loss_function = "MSELoss"                 # Regression (no classes)

print(f"Using: {loss_function}")

# --- Device selection (you will write this in every PyTorch project) ---
import torch
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")             # Apple Silicon GPU
    print("Using Apple MPS")
else:
    device = torch.device("cpu")
    print("Using CPU")

# --- Ternary operator (inline if/else) ---
# This compact form is extremely common in PyTorch for quick decisions.
device = "cuda" if torch.cuda.is_available() else "cpu"
mode = "train" if True else "eval"
label = "cat" if predicted_class == 0 else "dog"

# --- Truthiness in conditions ---
# Python treats certain values as "falsy": 0, 0.0, None, "", [], {}, set()
# Everything else is "truthy".
dataset = []
if not dataset:
    print("Dataset is empty!")  # This runs because an empty list is falsy.

# This pattern appears when checking if a GPU is available, if a list of
# results has any entries, or if an optional parameter was provided.
```

### 1.4.2 for Loops

The `for` loop is Python's primary iteration mechanism. Unlike C-style for loops that iterate with a counter, Python's for loop iterates directly over the elements of any iterable (list, tuple, string, dictionary, range, file, generator, etc.). In PyTorch, the training loop is literally a `for` loop that runs once per epoch, with a nested `for` loop that runs once per batch.

```python
# ============================================================================
# for loops
# ============================================================================

# --- Iterating over a list ---
layer_sizes = [784, 256, 128, 10]
for size in layer_sizes:
    print(f"Layer with {size} neurons")

# --- range() for counting loops ---
# range(start, stop, step) generates integers from start to stop-1.
num_epochs = 5
for epoch in range(num_epochs):
    print(f"Training epoch {epoch + 1}/{num_epochs}")
    # In actual PyTorch code, the entire training logic goes here.

# range with a step:
for i in range(0, 100, 20):
    print(f"Checkpoint at iteration {i}")  # 0, 20, 40, 60, 80

# --- enumerate() for index + value ---
# This is the most common pattern in PyTorch training loops.
class_names = ["cat", "dog", "bird", "fish"]
for idx, name in enumerate(class_names):
    print(f"Class {idx}: {name}")

# --- zip() for parallel iteration ---
# zip combines multiple iterables element-wise. It stops at the shortest.
train_losses = [2.5, 2.1, 1.7, 1.3, 0.9]
val_losses = [2.7, 2.4, 2.0, 1.6, 1.2]
for epoch, (t_loss, v_loss) in enumerate(zip(train_losses, val_losses)):
    print(f"Epoch {epoch+1}: train={t_loss:.2f}, val={v_loss:.2f}")

# --- Iterating over dictionaries ---
metrics = {"accuracy": 0.95, "precision": 0.93, "recall": 0.91, "f1": 0.92}
for metric_name, metric_value in metrics.items():
    print(f"{metric_name}: {metric_value:.2%}")

# --- Nested loops (batch processing within epochs) ---
num_epochs = 3
batches = ["batch_1", "batch_2", "batch_3"]  # Simplified
for epoch in range(num_epochs):
    for batch in batches:
        pass  # Process each batch — actual training happens here
    print(f"Epoch {epoch+1} complete")

# --- break and continue ---
# break exits the loop entirely; continue skips to the next iteration.
losses = [2.5, 2.1, 1.7, 0.05, 1.3]
for epoch, loss in enumerate(losses):
    if loss < 0.1:
        print(f"Early stopping at epoch {epoch}: loss {loss} is below threshold")
        break  # Stop training — the model is good enough
    print(f"Epoch {epoch}: loss={loss}")
```

### 1.4.3 while Loops

A `while` loop runs as long as a condition is True. They are less common than `for` loops in PyTorch but appear in scenarios like training until convergence (rather than for a fixed number of epochs), implementing learning rate warmup schedules, or waiting for a condition.

```python
# ============================================================================
# while loops
# ============================================================================

# --- Training until convergence ---
loss = 10.0
threshold = 0.01
epoch = 0
max_epochs = 1000

while loss > threshold and epoch < max_epochs:
    # Simulate training: loss decreases by ~10% each epoch
    loss *= 0.95
    epoch += 1
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: loss = {loss:.4f}")

print(f"Converged after {epoch} epochs (final loss: {loss:.4f})")
```

---

## 1.5 List Comprehensions

A **list comprehension** is a compact way to create a new list by applying an expression to each element of an iterable, optionally filtering with a condition. It is syntactic sugar for a `for` loop with an `append`, but it is faster (internally optimized by Python) and more readable once you get used to the pattern.

The general form is: `[expression for item in iterable if condition]`

```python
# ============================================================================
# List comprehensions
# ============================================================================

# --- Basic: transform every element ---
# Equivalent to: result = []; for x in range(10): result.append(x ** 2)
squares = [x ** 2 for x in range(10)]
print(squares)  # [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]

# --- With filtering ---
# Only include even numbers
even_squares = [x ** 2 for x in range(10) if x % 2 == 0]
print(even_squares)  # [0, 4, 16, 36, 64]

# --- String processing (common for building file lists) ---
import os
# Simulate a list of files in a directory
all_files = ["img001.jpg", "img002.png", "notes.txt", "img003.jpg", "data.csv"]
image_files = [f for f in all_files if f.endswith((".jpg", ".png"))]
print(image_files)  # ['img001.jpg', 'img002.png', 'img003.jpg']

# --- Nested comprehension (for 2D structures) ---
# Create a 3x3 identity-like structure
grid = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
print(grid)  # [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

# --- Dictionary comprehension ---
# Create a mapping from class index to class name
class_names = ["cat", "dog", "bird"]
idx_to_name = {idx: name for idx, name in enumerate(class_names)}
print(idx_to_name)  # {0: 'cat', 1: 'dog', 2: 'bird'}

# Reverse mapping (name to index) — useful for label encoding
name_to_idx = {name: idx for idx, name in enumerate(class_names)}
print(name_to_idx)  # {'cat': 0, 'dog': 1, 'bird': 2}

# --- Set comprehension ---
raw_labels = ["cat", "dog", "cat", "bird", "dog", "cat"]
unique_labels = {label for label in raw_labels}
print(unique_labels)  # {'cat', 'dog', 'bird'}

# --- Practical PyTorch example: building layer sizes ---
# Create a list of decreasing layer sizes for a neural network
input_size = 512
num_layers = 4
layer_sizes = [input_size // (2 ** i) for i in range(num_layers)]
print(f"Layer sizes: {layer_sizes}")  # [512, 256, 128, 64]
```

The key advantage of comprehensions over explicit loops is readability: once you can read them, a one-liner like `[f.stem for f in Path(data_dir).glob("*.jpg")]` immediately tells you "collect the names of all JPEG files."

---

# PART 2: FUNCTIONS

---

## 2.1 Defining Functions

A **function** is a reusable block of code that takes inputs (arguments), performs computation, and returns outputs. Functions are the primary way to organize code and avoid repetition. In PyTorch, you will write functions for data preprocessing, custom loss computations, training loops, evaluation routines, and utility operations.

### 2.1.1 Basic Function Definition

```python
# ============================================================================
# Functions — from basic to advanced
# ============================================================================

# --- The simplest function ---
def greet():
    """A function with no parameters and no return value."""
    print("Training started!")

greet()  # Calling the function

# --- Function with parameters and return value ---
def compute_accuracy(correct, total):
    """
    Compute classification accuracy.

    Args:
        correct: Number of correct predictions (int).
        total: Total number of predictions (int).

    Returns:
        Accuracy as a float between 0 and 1.
    """
    if total == 0:
        return 0.0
    return correct / total

acc = compute_accuracy(92, 100)
print(f"Accuracy: {acc:.2%}")  # "Accuracy: 92.00%"
```

The triple-quoted string at the top of the function is called a **docstring**. It documents what the function does, what arguments it takes, and what it returns. Writing docstrings is a good habit — PyTorch's own source code has docstrings on every public function, and they power the `help()` function and IDE tooltips.

### 2.1.2 Default Arguments

Default arguments let you provide values that are used when the caller does not specify them. This is how PyTorch allows flexible configuration — for example, `nn.Linear(in_features, out_features, bias=True)` defaults to including a bias term, but you can pass `bias=False` to disable it.

```python
# ============================================================================
# Default arguments
# ============================================================================

def create_optimizer(lr=0.001, momentum=0.9, weight_decay=0.0):
    """Simulate creating an optimizer with configurable hyperparameters."""
    config = {"lr": lr, "momentum": momentum, "weight_decay": weight_decay}
    print(f"Optimizer config: {config}")
    return config

# All three calls are valid:
create_optimizer()                        # Uses all defaults
create_optimizer(lr=0.01)                 # Override just the learning rate
create_optimizer(lr=0.01, weight_decay=1e-4)  # Override lr and weight_decay

# IMPORTANT WARNING: Never use a mutable object (list, dict) as a default!
# This is a common Python bug.

# BAD — the same list is shared across all calls:
def bad_append(item, my_list=[]):
    my_list.append(item)
    return my_list

# GOOD — use None and create a new list inside:
def good_append(item, my_list=None):
    if my_list is None:
        my_list = []
    my_list.append(item)
    return my_list
```

### 2.1.3 *args and **kwargs (Variable Arguments)

Sometimes you want a function to accept any number of arguments. `*args` collects extra positional arguments into a tuple, and `**kwargs` collects extra keyword arguments into a dictionary. This pattern appears extensively in PyTorch, especially in `nn.Module.__init__` where subclasses pass arguments to the parent class.

```python
# ============================================================================
# *args and **kwargs
# ============================================================================

# --- *args collects extra positional arguments into a tuple ---
def compute_mean(*values):
    """Accept any number of values and return their mean."""
    if not values:
        return 0.0
    return sum(values) / len(values)

print(compute_mean(1, 2, 3))           # 2.0
print(compute_mean(10, 20, 30, 40))    # 25.0

# --- **kwargs collects extra keyword arguments into a dictionary ---
def log_metrics(epoch, **metrics):
    """Log any set of metrics for a given epoch."""
    print(f"\nEpoch {epoch} Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

log_metrics(5, train_loss=0.342, val_loss=0.456, accuracy=0.912)
# Output:
# Epoch 5 Metrics:
#   train_loss: 0.3420
#   val_loss: 0.4560
#   accuracy: 0.9120

# --- Combining regular args, *args, and **kwargs ---
# The order must be: regular args, *args, keyword args, **kwargs
def flexible(required_arg, *args, optional_kwarg=True, **kwargs):
    print(f"Required: {required_arg}")
    print(f"Extra positional: {args}")
    print(f"Optional keyword: {optional_kwarg}")
    print(f"Extra keywords: {kwargs}")

flexible("hello", 1, 2, 3, optional_kwarg=False, x=10, y=20)

# --- Unpacking with * and ** (the reverse operation) ---
# Use * to unpack a list/tuple into function arguments
layer_dims = [784, 256, 10]
print("Dimensions: {} -> {} -> {}".format(*layer_dims))

# Use ** to unpack a dictionary into keyword arguments
optimizer_params = {"lr": 0.001, "momentum": 0.9}
# In real PyTorch: optimizer = torch.optim.SGD(model.parameters(), **optimizer_params)
# This is equivalent to: torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
```

### 2.1.4 Lambda Functions (Anonymous Functions)

A **lambda** is a small, unnamed function defined in a single expression. Lambdas are limited to one expression (no statements, no multi-line logic), but they are perfect for short operations that you pass to other functions. In PyTorch, lambdas appear in data transformations, custom sorting, and learning rate schedulers.

```python
# ============================================================================
# Lambda functions
# ============================================================================

# --- Basic lambda ---
# These two are equivalent:
def square(x):
    return x ** 2

square_lambda = lambda x: x ** 2

print(square(5))         # 25
print(square_lambda(5))  # 25

# --- Lambdas as arguments to other functions ---
# Sorting a list of tuples by the second element (e.g., sort by accuracy)
results = [("model_a", 0.85), ("model_b", 0.92), ("model_c", 0.78)]
results.sort(key=lambda x: x[1], reverse=True)
print("Models ranked by accuracy:")
for name, acc in results:
    print(f"  {name}: {acc:.2%}")
# model_b: 92.00%
# model_a: 85.00%
# model_c: 78.00%

# --- map() applies a function to every element ---
losses = [2.5, 1.8, 0.9, 0.3]
rounded_losses = list(map(lambda x: round(x, 1), losses))
print(f"Rounded: {rounded_losses}")

# --- filter() keeps only elements where the function returns True ---
losses = [2.5, 1.8, 0.09, 0.9, 0.03, 0.3]
converged = list(filter(lambda x: x < 0.1, losses))
print(f"Converged losses (< 0.1): {converged}")  # [0.09, 0.03]

# --- In PyTorch: learning rate schedule ---
# This is how you define a custom LR schedule with LambdaLR:
# scheduler = torch.optim.lr_scheduler.LambdaLR(
#     optimizer,
#     lr_lambda=lambda epoch: 0.95 ** epoch  # Decay LR by 5% each epoch
# )
```

### 2.1.5 Functions as First-Class Objects

In Python, functions are objects, just like integers and strings. You can assign them to variables, store them in lists, pass them as arguments, and return them from other functions. This concept is foundational for understanding callbacks, custom transforms, and the decorator pattern.

```python
# ============================================================================
# Functions as objects
# ============================================================================

# --- Assigning functions to variables ---
import math

activation = math.tanh   # No parentheses — we're storing the function, not calling it
result = activation(0.5)
print(f"tanh(0.5) = {result:.4f}")

# --- Storing functions in a dictionary (strategy pattern) ---
# This is exactly how you might select an activation function by name.
activations = {
    "relu": lambda x: max(0, x),
    "sigmoid": lambda x: 1 / (1 + math.exp(-x)),
    "tanh": math.tanh,
}

chosen = "relu"
output = activations[chosen](2.5)
print(f"{chosen}(2.5) = {output}")

# --- Passing functions as arguments ---
def apply_to_list(data, func):
    """Apply a function to every element of a list."""
    return [func(x) for x in data]

values = [-2, -1, 0, 1, 2]
relu_values = apply_to_list(values, lambda x: max(0, x))
print(f"ReLU applied: {relu_values}")  # [0, 0, 0, 1, 2]

# --- Returning functions from functions (closures) ---
def make_multiplier(factor):
    """Return a function that multiplies its input by 'factor'."""
    def multiplier(x):
        return x * factor
    return multiplier

double = make_multiplier(2)
triple = make_multiplier(3)
print(f"double(5) = {double(5)}")  # 10
print(f"triple(5) = {triple(5)}")  # 15

# This "closure" pattern appears in PyTorch's learning rate schedulers
# and custom transform pipelines.
```

---

# PART 3: OBJECT-ORIENTED PROGRAMMING (CLASSES)

This is the most critical section for PyTorch. Every neural network you build is a Python class that inherits from `torch.nn.Module`. If you understand classes and inheritance, PyTorch model definitions will feel natural. If you do not, they will feel like arcane rituals.

---

## 3.1 Classes — The Blueprint Concept

A **class** is a blueprint for creating objects. An object is a bundle of data (called **attributes**) and functions that operate on that data (called **methods**). The class defines what attributes and methods every object of that type will have, and each individual object (called an **instance**) has its own copy of the data.

The analogy is straightforward: a class is like an architectural blueprint for a house, and each house built from that blueprint is an instance. All houses have the same structure (rooms, doors, windows), but each house has its own color, address, and contents.

### 3.1.1 Defining a Class

```python
# ============================================================================
# Classes — the foundation of PyTorch models
# ============================================================================

class NeuralLayer:
    """
    A simplified representation of a neural network layer.
    This is not real PyTorch code — it demonstrates class syntax.
    """

    # __init__ is the constructor. It runs when you create a new instance.
    # 'self' refers to the specific instance being created.
    def __init__(self, input_size, output_size, activation="relu"):
        # These are INSTANCE ATTRIBUTES — each instance gets its own copy.
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        self.num_parameters = input_size * output_size + output_size  # weights + biases

    # This is an INSTANCE METHOD — it operates on the instance's data.
    def summary(self):
        """Print a summary of this layer."""
        print(f"Layer: {self.input_size} -> {self.output_size} "
              f"({self.activation}), params: {self.num_parameters}")

    def __repr__(self):
        """
        Define how this object looks when printed.
        __repr__ is a 'dunder' (double underscore) method — Python calls it
        automatically when you print() an object or inspect it in a REPL.
        """
        return (f"NeuralLayer(input={self.input_size}, output={self.output_size}, "
                f"activation='{self.activation}')")


# --- Creating instances ---
layer1 = NeuralLayer(784, 256)                          # Uses default activation
layer2 = NeuralLayer(256, 128, activation="tanh")       # Override activation
layer3 = NeuralLayer(128, 10, activation="softmax")     # Output layer

# --- Accessing attributes ---
print(f"Layer 1 output size: {layer1.output_size}")    # 256
print(f"Layer 2 activation: {layer2.activation}")       # tanh

# --- Calling methods ---
layer1.summary()  # Layer: 784 -> 256 (relu), params: 200960

# --- __repr__ in action ---
print(layer3)  # NeuralLayer(input=128, output=10, activation='softmax')

# --- Storing instances in a list (like nn.ModuleList) ---
network = [layer1, layer2, layer3]
total_params = sum(layer.num_parameters for layer in network)
print(f"\nTotal network parameters: {total_params:,}")
for layer in network:
    layer.summary()
```

### 3.1.2 The self Parameter

Every instance method in a Python class takes `self` as its first parameter. `self` is a reference to the specific instance that the method is being called on. When you write `layer1.summary()`, Python automatically passes `layer1` as the `self` argument. This is how the method knows which instance's data to use.

A common point of confusion: `self` is not a keyword — it is just a naming convention. You could technically call it anything, but using `self` is a universal Python convention that you should always follow.

Think of `self` as "me, the object." When `__init__` says `self.input_size = input_size`, it means "store this value as MY input_size attribute." When `summary` says `self.activation`, it means "MY activation value."

---

## 3.2 Inheritance — Building on Existing Classes

**Inheritance** lets a new class (the **child** or **subclass**) inherit all the attributes and methods of an existing class (the **parent** or **superclass**), and then add or override specific behaviors. This is the single most important OOP concept for PyTorch, because every model you write inherits from `torch.nn.Module`.

The child class gets all the parent's functionality "for free," and you only write the parts that are specific to your model. This is why PyTorch model definitions are so concise — `nn.Module` provides all the machinery for parameter tracking, GPU transfer, saving/loading, and training/eval mode switching. You just define the architecture and the forward pass.

```python
# ============================================================================
# Inheritance
# ============================================================================

# --- Parent class ---
class BaseModel:
    """A simplified base class (analogous to nn.Module)."""

    def __init__(self, model_name):
        self.model_name = model_name
        self.is_training = True
        self._parameters = {}  # Track parameters (simplified)

    def train(self):
        """Set the model to training mode."""
        self.is_training = True
        print(f"{self.model_name}: training mode ON")

    def eval(self):
        """Set the model to evaluation mode."""
        self.is_training = False
        print(f"{self.model_name}: evaluation mode ON")

    def num_parameters(self):
        """Count total parameters."""
        return sum(p for p in self._parameters.values())

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.model_name}')"


# --- Child class ---
class LinearClassifier(BaseModel):
    """
    A classifier that inherits from BaseModel.
    This mirrors how you inherit from nn.Module in PyTorch.
    """

    def __init__(self, input_size, num_classes, model_name="LinearClassifier"):
        # super().__init__() calls the PARENT's __init__ method.
        # This is MANDATORY in PyTorch: you must call super().__init__()
        # in every nn.Module subclass, or parameter tracking will break.
        super().__init__(model_name)

        # Now add child-specific attributes
        self.input_size = input_size
        self.num_classes = num_classes
        self._parameters["weights"] = input_size * num_classes
        self._parameters["biases"] = num_classes

    def forward(self, x):
        """
        Define the forward pass (how input becomes output).
        In real PyTorch, this is where you write the model's computation.
        """
        print(f"Processing input of size {x} through {self.input_size} -> {self.num_classes}")
        return f"output: {self.num_classes} class scores"


# --- Using the child class ---
model = LinearClassifier(input_size=784, num_classes=10)

# Methods inherited from BaseModel work automatically:
model.train()       # "LinearClassifier: training mode ON"
model.eval()        # "LinearClassifier: evaluation mode ON"
print(f"Parameters: {model.num_parameters()}")  # 7850 (784*10 + 10)

# Child's own method:
result = model.forward(784)
print(result)

# isinstance() checks inheritance
print(f"Is a BaseModel? {isinstance(model, BaseModel)}")         # True
print(f"Is a LinearClassifier? {isinstance(model, LinearClassifier)}")  # True
```

### 3.2.1 Method Overriding

A child class can **override** a parent method by defining a method with the same name. When you call that method on a child instance, the child's version runs instead of the parent's. This is how different PyTorch models have different forward passes — they all inherit from `nn.Module`, but each one overrides the `forward()` method with its own architecture.

```python
# ============================================================================
# Method overriding
# ============================================================================

class Animal:
    def speak(self):
        return "..."

class Dog(Animal):
    def speak(self):
        return "Woof!"   # Overrides Animal.speak()

class Cat(Animal):
    def speak(self):
        return "Meow!"   # Overrides Animal.speak()

# Polymorphism: same method name, different behavior based on type
animals = [Dog(), Cat(), Dog()]
for animal in animals:
    print(animal.speak())  # "Woof!", "Meow!", "Woof!"

# This is exactly what happens in PyTorch:
# model1 = ResNet()      # forward() does convolutions + residual connections
# model2 = Transformer() # forward() does self-attention + feed-forward
# Both inherit from nn.Module, both have forward(), but each does different things.
```

---

## 3.3 Dunder (Magic) Methods

Python classes have special methods whose names start and end with double underscores (`__`). These are called **dunder methods** (short for "double underscore") or **magic methods**. Python calls them automatically in specific situations. You have already seen `__init__` (called when creating an instance) and `__repr__` (called by `print()`). Here are the ones most relevant to PyTorch.

```python
# ============================================================================
# Dunder methods relevant to PyTorch
# ============================================================================

class Tensor:
    """A simplified tensor class to demonstrate dunder methods."""

    def __init__(self, data):
        self.data = data
        self.shape = (len(data),)

    def __repr__(self):
        """Called by print() and the REPL."""
        return f"Tensor({self.data})"

    def __len__(self):
        """Called by len(). PyTorch tensors support len()."""
        return len(self.data)

    def __getitem__(self, index):
        """Called by indexing with []. Enables tensor[0], tensor[1:3], etc."""
        return self.data[index]

    def __add__(self, other):
        """Called by the + operator. Enables tensor1 + tensor2."""
        if isinstance(other, Tensor):
            return Tensor([a + b for a, b in zip(self.data, other.data)])
        return Tensor([x + other for x in self.data])  # scalar addition

    def __mul__(self, other):
        """Called by the * operator."""
        if isinstance(other, Tensor):
            return Tensor([a * b for a, b in zip(self.data, other.data)])
        return Tensor([x * other for x in self.data])

    def __iter__(self):
        """Called by for loops. Enables 'for x in tensor:'."""
        return iter(self.data)

    def __call__(self, *args):
        """
        Called when you use the instance as a function: instance().
        THIS IS CRITICAL IN PYTORCH: when you write model(input),
        Python calls model.__call__(input), which internally calls
        model.forward(input) plus some bookkeeping for hooks and gradients.
        """
        print(f"Tensor called with args: {args}")
        return self.data


# --- Demonstration ---
t1 = Tensor([1, 2, 3])
t2 = Tensor([10, 20, 30])

print(t1)              # __repr__: Tensor([1, 2, 3])
print(len(t1))         # __len__: 3
print(t1[0])           # __getitem__: 1
print(t1 + t2)         # __add__: Tensor([11, 22, 33])
print(t1 * 5)          # __mul__: Tensor([5, 10, 15])
t1("hello")            # __call__: Tensor called with args: ('hello',)

for val in t1:          # __iter__
    print(val, end=" ")
print()
```

The most important dunder method for PyTorch is `__call__`. When you write `output = model(input_tensor)` in PyTorch, you are NOT calling `model.forward()` directly. You are calling `model.__call__()`, which is defined in `nn.Module` and does several things: runs any registered pre-forward hooks, calls `self.forward()`, and runs any registered post-forward hooks. This is why you should always use `model(x)` and never `model.forward(x)` — the hooks and autograd integration only work through `__call__`.

---

# PART 4: ESSENTIAL PYTHON PATTERNS

---

## 4.1 Exception Handling (try / except)

Errors (called **exceptions** in Python) are a normal part of programming. Rather than letting your program crash, you can **catch** exceptions and handle them gracefully. In PyTorch, exceptions commonly occur when tensor shapes are mismatched, when GPU memory runs out, or when data files are missing.

```python
# ============================================================================
# Exception handling
# ============================================================================

# --- Basic try/except ---
def safe_divide(a, b):
    try:
        result = a / b
    except ZeroDivisionError:
        print("Cannot divide by zero! Returning 0.")
        result = 0.0
    return result

print(safe_divide(10, 3))   # 3.333...
print(safe_divide(10, 0))   # "Cannot divide by zero!" -> 0.0

# --- Catching specific exceptions ---
def load_data(filepath):
    """Simulate loading a dataset with proper error handling."""
    try:
        # In real code: data = pd.read_csv(filepath)
        if not filepath.endswith(".csv"):
            raise ValueError(f"Expected .csv file, got: {filepath}")
        print(f"Successfully loaded {filepath}")
        return [1, 2, 3]  # Simulated data
    except FileNotFoundError:
        print(f"File not found: {filepath}")
        return None
    except ValueError as e:
        print(f"Invalid file: {e}")
        return None
    finally:
        # 'finally' ALWAYS runs, even if an exception occurred.
        # Use it for cleanup (closing files, releasing GPU memory).
        print("Load attempt finished.")

load_data("train_data.csv")
load_data("model.pth")

# --- GPU memory handling (a common PyTorch pattern) ---
# try:
#     output = model(huge_batch)
# except RuntimeError as e:
#     if "out of memory" in str(e):
#         torch.cuda.empty_cache()
#         # Try again with a smaller batch, or raise
#         print("GPU OOM! Try reducing batch size.")
#     else:
#         raise  # Re-raise if it's a different RuntimeError

# --- Raising your own exceptions ---
def validate_config(config):
    """Validate training configuration before starting."""
    if config["batch_size"] <= 0:
        raise ValueError(f"batch_size must be positive, got {config['batch_size']}")
    if config["learning_rate"] <= 0:
        raise ValueError(f"learning_rate must be positive, got {config['learning_rate']}")
    print("Configuration is valid.")

try:
    validate_config({"batch_size": -1, "learning_rate": 0.001})
except ValueError as e:
    print(f"Config error: {e}")
```

---

## 4.2 Context Managers (the with Statement)

A **context manager** is an object that defines setup and cleanup actions. The `with` statement ensures that cleanup happens automatically, even if an error occurs inside the block. The most familiar example is file handling — `with open(...)` guarantees the file is closed even if your code crashes midway.

In PyTorch, context managers are used for several critical operations: disabling gradient computation during evaluation (`torch.no_grad()`), enabling mixed-precision training (`torch.cuda.amp.autocast()`), and profiling performance (`torch.profiler.profile()`).

```python
# ============================================================================
# Context managers
# ============================================================================

# --- File handling (the classic example) ---
# Without context manager (BAD — file might stay open if an error occurs):
# f = open("data.txt", "w")
# f.write("hello")
# f.close()  # What if an error happens before this line?

# With context manager (GOOD — file is automatically closed):
with open("/tmp/training_log.txt", "w") as f:
    f.write("Epoch 1: loss=2.34\n")
    f.write("Epoch 2: loss=1.89\n")
# f is automatically closed here, even if an error occurred inside the block.

# Read it back:
with open("/tmp/training_log.txt", "r") as f:
    content = f.read()
    print(content)

# --- PyTorch: disabling gradient computation ---
# During evaluation, you do not need gradients (saves memory and speed).
# torch.no_grad() is a context manager that disables gradient tracking.
#
# with torch.no_grad():
#     predictions = model(test_data)
#     # Inside this block, no gradients are computed.
#     # This makes inference ~20% faster and uses less GPU memory.

# --- Writing your own context manager using a class ---
class Timer:
    """A context manager that times the code inside the 'with' block."""

    def __enter__(self):
        """Called when entering the 'with' block."""
        import time
        self.start = time.time()
        return self  # The value assigned to the 'as' variable

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Called when leaving the 'with' block (even if an error occurred).
        exc_type, exc_val, exc_tb describe the exception if one occurred.
        Return True to suppress the exception, False to let it propagate.
        """
        import time
        self.elapsed = time.time() - self.start
        print(f"Elapsed: {self.elapsed:.4f} seconds")
        return False  # Do not suppress exceptions

with Timer() as t:
    # Simulate some work
    total = sum(range(1_000_000))
# Output: "Elapsed: 0.0312 seconds" (approximately)

# --- Writing a context manager using a generator (simpler syntax) ---
from contextlib import contextmanager

@contextmanager
def training_phase(model_name):
    """Context manager for a training phase."""
    print(f"[{model_name}] Training started")
    yield  # Everything before yield is __enter__, everything after is __exit__
    print(f"[{model_name}] Training finished")

with training_phase("ResNet50"):
    print("  ... processing batches ...")
# Output:
# [ResNet50] Training started
#   ... processing batches ...
# [ResNet50] Training finished
```

---

## 4.3 Decorators

A **decorator** is a function that wraps another function to add behavior before or after it runs, without modifying the original function's code. The `@decorator` syntax is shorthand for `function = decorator(function)`.

Decorators appear in several places in PyTorch code. The `@torch.no_grad()` decorator is used on evaluation functions to disable gradient computation for the entire function. The `@staticmethod` and `@classmethod` decorators define methods that behave differently from regular instance methods. The `@property` decorator turns a method into something that looks like an attribute.

```python
# ============================================================================
# Decorators
# ============================================================================

import time
import functools

# --- Building a decorator from scratch ---
def timer_decorator(func):
    """A decorator that prints how long a function takes to run."""
    @functools.wraps(func)  # Preserves the original function's name and docstring
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)  # Call the original function
        elapsed = time.time() - start
        print(f"{func.__name__} took {elapsed:.4f}s")
        return result
    return wrapper

@timer_decorator
def slow_computation(n):
    """Simulate a slow computation."""
    return sum(i ** 2 for i in range(n))

result = slow_computation(1_000_000)
# Output: "slow_computation took 0.1234s"

# --- @staticmethod and @classmethod ---
class ModelConfig:
    """Demonstrates staticmethod and classmethod."""

    # Class attribute (shared across all instances)
    default_lr = 0.001

    def __init__(self, model_name, lr):
        self.model_name = model_name
        self.lr = lr

    @staticmethod
    def validate_lr(lr):
        """
        @staticmethod: a function that belongs to the class but does NOT
        access instance (self) or class (cls) data. It's just a utility
        function namespaced under the class.
        """
        if not 0 < lr < 1:
            raise ValueError(f"Learning rate must be between 0 and 1, got {lr}")
        return True

    @classmethod
    def from_dict(cls, config_dict):
        """
        @classmethod: receives the CLASS itself as the first argument (cls).
        Used as an alternative constructor — creates an instance from
        different input formats.
        """
        return cls(
            model_name=config_dict.get("model_name", "unnamed"),
            lr=config_dict.get("lr", cls.default_lr)
        )

# Using staticmethod (no instance needed):
ModelConfig.validate_lr(0.001)  # True

# Using classmethod as an alternative constructor:
config = ModelConfig.from_dict({"model_name": "BERT", "lr": 0.0001})
print(f"Created: {config.model_name}, lr={config.lr}")

# --- @property: makes a method look like an attribute ---
class TrainingRun:
    def __init__(self, train_losses, val_losses):
        self.train_losses = train_losses
        self.val_losses = val_losses

    @property
    def best_val_loss(self):
        """Access this like an attribute, but it computes on the fly."""
        return min(self.val_losses)

    @property
    def is_overfitting(self):
        """Check if val_loss is increasing while train_loss is decreasing."""
        if len(self.val_losses) < 2:
            return False
        return self.val_losses[-1] > self.val_losses[-2] and \
               self.train_losses[-1] < self.train_losses[-2]

run = TrainingRun(
    train_losses=[2.5, 2.0, 1.5, 1.0, 0.5],
    val_losses=[2.6, 2.2, 1.8, 1.9, 2.1]
)
# Note: NO parentheses — it looks like an attribute, not a method call.
print(f"Best val loss: {run.best_val_loss}")   # 1.8
print(f"Overfitting? {run.is_overfitting}")     # True
```

---

## 4.4 Iterators and Generators

An **iterator** is any object that produces a sequence of values one at a time when you call `next()` on it. A **generator** is a special kind of iterator that you create using a function with `yield` instead of `return`. Generators are memory-efficient because they produce values on demand (lazily) rather than storing them all in memory at once.

In PyTorch, the `DataLoader` is an iterator that yields batches of data one at a time. Understanding iterators and generators helps you write custom data pipelines and understand what happens behind the scenes when you write `for batch in dataloader:`.

```python
# ============================================================================
# Iterators and generators
# ============================================================================

# --- How iteration works under the hood ---
# When you write 'for x in something:', Python calls iter(something) to
# get an iterator, then calls next() on it repeatedly until StopIteration.

my_list = [10, 20, 30]
my_iter = iter(my_list)    # Get an iterator from the list
print(next(my_iter))       # 10
print(next(my_iter))       # 20
print(next(my_iter))       # 30
# next(my_iter) would raise StopIteration here — the sequence is exhausted.

# --- Generator functions (use 'yield' instead of 'return') ---
def count_up(start, end):
    """A generator that yields numbers from start to end."""
    current = start
    while current <= end:
        yield current      # Pause here, return current value, resume on next call
        current += 1

# Using the generator in a for loop:
for num in count_up(1, 5):
    print(num, end=" ")    # 1 2 3 4 5
print()

# --- Practical: generating batches of data ---
def batch_generator(data, batch_size):
    """
    Yield successive batches from data.
    This is a simplified version of what PyTorch's DataLoader does.
    """
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]

dataset = list(range(100))  # 100 data points
for batch_idx, batch in enumerate(batch_generator(dataset, batch_size=32)):
    print(f"Batch {batch_idx}: {len(batch)} samples, first={batch[0]}, last={batch[-1]}")
# Batch 0: 32 samples, first=0, last=31
# Batch 1: 32 samples, first=32, last=63
# Batch 2: 32 samples, first=64, last=95
# Batch 3: 4 samples, first=96, last=99

# --- Generator expressions (like list comprehensions but lazy) ---
# List comprehension: creates ALL values in memory immediately
big_list = [x ** 2 for x in range(1_000_000)]  # 1M integers in memory

# Generator expression: creates values one at a time (uses almost no memory)
big_gen = (x ** 2 for x in range(1_000_000))   # Parentheses instead of brackets
# You can iterate over big_gen just like big_list, but it uses ~0 memory.

# Useful for computing totals without creating temporary lists:
total = sum(x ** 2 for x in range(1_000_000))  # No intermediate list created
print(f"Sum of squares: {total}")
```

---

## 4.5 Type Hints

**Type hints** (also called type annotations) are optional labels that declare the expected types of function parameters and return values. They do not change how the code runs (Python ignores them at runtime), but they provide three major benefits: better IDE autocompletion, clearer documentation, and the ability to use tools like `mypy` to catch type errors before running the code.

Modern PyTorch code and almost all professional Python code uses type hints. You should be comfortable reading them even if you do not write them everywhere.

```python
# ============================================================================
# Type hints
# ============================================================================
from typing import List, Dict, Tuple, Optional, Union

# --- Basic type hints ---
def compute_accuracy(correct: int, total: int) -> float:
    """Type hints: correct is int, total is int, returns float."""
    return correct / total

# --- Common types ---
def train_one_epoch(
    model,                                    # No annotation (complex PyTorch type)
    train_loader,                             # Also complex
    optimizer,
    epoch: int,                               # Simple types get annotations
    device: str = "cpu",
    verbose: bool = True,
) -> Tuple[float, float]:
    """
    Returns a tuple of (train_loss, train_accuracy).
    The return type Tuple[float, float] tells the reader exactly what to expect.
    """
    train_loss = 0.345   # Simulated
    train_acc = 0.912
    return train_loss, train_acc

# --- Optional (value can be the specified type OR None) ---
def load_checkpoint(path: str) -> Optional[Dict]:
    """Returns a dictionary if the file exists, or None if it doesn't."""
    import os
    if os.path.exists(path):
        return {"epoch": 10, "model_state": "..."}
    return None

# --- Union (value can be one of several types) ---
def set_device(device: Union[str, int]) -> str:
    """Accept either a string like 'cuda' or an integer GPU index like 0."""
    if isinstance(device, int):
        return f"cuda:{device}"
    return device

# --- List, Dict, Tuple with element types ---
def log_metrics(epoch: int, metrics: Dict[str, float]) -> None:
    """None return type means the function returns nothing meaningful."""
    for name, value in metrics.items():
        print(f"Epoch {epoch} | {name}: {value:.4f}")

log_metrics(5, {"loss": 0.342, "accuracy": 0.912})
```

---

# PART 5: MODULES AND PACKAGES

---

## 5.1 The Import System

Python organizes code into **modules** (single `.py` files) and **packages** (directories containing multiple modules). The `import` statement is how you bring code from one module into another. Understanding imports is essential because every PyTorch project starts with a series of import statements that bring in the framework's components.

### 5.1.1 Import Syntax

```python
# ============================================================================
# The import system
# ============================================================================

# --- Method 1: Import the entire module ---
import math
result = math.sqrt(16)    # Must use the module name as a prefix
print(result)              # 4.0

# --- Method 2: Import specific names from a module ---
from math import sqrt, pi
result = sqrt(16)          # No prefix needed — name is directly available
print(pi)                  # 3.141592653589793

# --- Method 3: Import with an alias ---
import numpy as np                    # 'np' is the universal alias for NumPy
import torch.nn as nn                 # 'nn' is the universal alias for torch.nn
import torch.nn.functional as F       # 'F' is the universal alias for functional ops
import matplotlib.pyplot as plt       # 'plt' for plotting

# These aliases are conventions, not requirements, but they are SO universally
# used that deviating from them would confuse every reader of your code.

# --- Method 4: Import everything (generally avoid this) ---
from math import *
# This imports ALL public names from math. The problem is that it pollutes
# your namespace — you cannot tell where a name came from when reading the code.
# Acceptable in quick scripts and notebooks, but avoid in production code.
```

### 5.1.2 Standard PyTorch Imports

Almost every PyTorch file starts with the same set of imports. Understanding what each one provides will make any PyTorch code immediately readable.

```python
# ============================================================================
# The standard PyTorch import block — you will see this in every project
# ============================================================================

import torch                          # Core library: tensors, autograd, CUDA
import torch.nn as nn                 # Neural network building blocks
                                       #   nn.Linear, nn.Conv2d, nn.ReLU, nn.Module
import torch.nn.functional as F       # Functional versions of nn operations
                                       #   F.relu(), F.softmax(), F.cross_entropy()
import torch.optim as optim           # Optimizers: SGD, Adam, AdamW, etc.
from torch.utils.data import (
    Dataset,                           # Base class for custom datasets
    DataLoader,                        # Batching, shuffling, parallel loading
)
import torchvision                    # Computer vision utilities
import torchvision.transforms as transforms  # Image preprocessing/augmentation

# Additional common imports for a complete project:
import numpy as np                    # Numerical computing
import matplotlib.pyplot as plt       # Plotting training curves
from pathlib import Path              # Modern file path handling
from tqdm import tqdm                 # Progress bars for training loops
import os                             # Operating system utilities
import json                           # Configuration file handling
import logging                        # Structured logging
```

### 5.1.3 Creating Your Own Modules

When your project grows beyond a single notebook, you split code into modules. A module is just a `.py` file. A package is a directory with an `__init__.py` file (which can be empty).

```python
# ============================================================================
# Project structure example
# ============================================================================
# A typical PyTorch project looks like this:
#
# my_project/
# ├── train.py              # Main training script
# ├── evaluate.py           # Evaluation script
# ├── config.py             # Hyperparameters and settings
# ├── models/               # Package (directory with __init__.py)
# │   ├── __init__.py       # Makes 'models' a package (can be empty)
# │   ├── resnet.py         # ResNet model definition
# │   └── transformer.py    # Transformer model definition
# ├── data/                 # Package
# │   ├── __init__.py
# │   ├── dataset.py        # Custom dataset classes
# │   └── transforms.py     # Data augmentation pipelines
# └── utils/                # Package
#     ├── __init__.py
#     ├── metrics.py         # Accuracy, F1, etc.
#     └── visualization.py   # Plotting functions
#
# From train.py, you would import like this:
# from models.resnet import ResNet50
# from data.dataset import ImageDataset
# from utils.metrics import compute_accuracy

# --- __init__.py controls what gets exported ---
# If models/__init__.py contains:
#   from .resnet import ResNet50
#   from .transformer import TransformerModel
# Then you can import like:
#   from models import ResNet50, TransformerModel
# Instead of:
#   from models.resnet import ResNet50
```

---

## 5.2 The pathlib Module (Modern File Paths)

The `pathlib` module provides an object-oriented way to work with file paths. It is cleaner than the older `os.path` approach and is the recommended way to handle paths in modern Python. You will use it to construct paths to datasets, model checkpoints, and log files.

```python
# ============================================================================
# pathlib — modern path handling
# ============================================================================

from pathlib import Path

# --- Creating paths ---
data_dir = Path("/home/user/datasets")
model_dir = Path("models") / "checkpoints"   # / operator joins paths!
# This is much cleaner than: os.path.join("models", "checkpoints")

# --- Useful properties ---
model_path = Path("/home/user/models/resnet50_epoch10.pth")
print(f"Name      : {model_path.name}")       # "resnet50_epoch10.pth"
print(f"Stem      : {model_path.stem}")       # "resnet50_epoch10" (no extension)
print(f"Suffix    : {model_path.suffix}")     # ".pth"
print(f"Parent    : {model_path.parent}")     # "/home/user/models"
print(f"Exists?   : {model_path.exists()}")   # False (path doesn't exist)

# --- Creating directories ---
output_dir = Path("/tmp/training_output")
output_dir.mkdir(parents=True, exist_ok=True)
# parents=True creates intermediate directories
# exist_ok=True doesn't raise an error if it already exists

# --- Listing files (extremely useful for building datasets) ---
import tempfile, os
# Create some dummy files for demonstration
tmp = Path(tempfile.mkdtemp())
for i in range(5):
    (tmp / f"image_{i:03d}.jpg").touch()
(tmp / "notes.txt").touch()

# List all .jpg files
jpg_files = sorted(tmp.glob("*.jpg"))
print(f"\nJPG files: {[f.name for f in jpg_files]}")
# ['image_000.jpg', 'image_001.jpg', ..., 'image_004.jpg']

# Recursive glob (searches subdirectories too)
all_files = list(tmp.rglob("*.*"))
print(f"All files: {[f.name for f in all_files]}")

# --- Building a dataset file list (real-world pattern) ---
# data_dir = Path("data/train")
# image_paths = sorted(data_dir.glob("**/*.jpg"))  # All JPGs in all subdirs
# labels = [p.parent.name for p in image_paths]     # Folder name = class label
```

---

## 5.3 JSON for Configuration Files

JSON is the most common format for saving and loading configuration in machine learning projects. Python's built-in `json` module handles reading and writing JSON files. You will use JSON to store training hyperparameters, model architectures, and experiment results.

```python
# ============================================================================
# JSON for configuration
# ============================================================================

import json

# --- Writing a config file ---
config = {
    "model": {
        "name": "ResNet50",
        "num_classes": 10,
        "pretrained": True,
    },
    "training": {
        "batch_size": 32,
        "learning_rate": 0.001,
        "num_epochs": 100,
        "optimizer": "Adam",
    },
    "data": {
        "train_path": "/data/train",
        "val_path": "/data/val",
        "image_size": [224, 224],
    }
}

config_path = "/tmp/experiment_config.json"
with open(config_path, "w") as f:
    json.dump(config, f, indent=2)  # indent=2 makes it human-readable
print(f"Config saved to {config_path}")

# --- Reading a config file ---
with open(config_path, "r") as f:
    loaded_config = json.load(f)

print(f"Model: {loaded_config['model']['name']}")
print(f"LR: {loaded_config['training']['learning_rate']}")
print(f"Image size: {loaded_config['data']['image_size']}")
```

---

# PART 6: PUTTING IT ALL TOGETHER — A COMPLETE PYTORCH PATTERN

This final section shows you how every concept from this guide comes together in a realistic PyTorch model definition. Read through this code and identify where each concept appears. If you can read this fluently, you are ready for Section 1 of the PyTorch guide.

```python
# ============================================================================
# A complete PyTorch model definition using everything we have learned
# ============================================================================
# This is real, runnable PyTorch code (if torch is installed).
# Comments identify which Python concept from this guide is being used.
# ============================================================================

import torch                          # [IMPORT] core library
import torch.nn as nn                 # [IMPORT with ALIAS]
import torch.nn.functional as F       # [IMPORT with ALIAS]
from typing import Tuple, Optional    # [TYPE HINTS]


class SimpleClassifier(nn.Module):    # [CLASS] with [INHERITANCE] from nn.Module
    """
    A simple feed-forward classifier.
    [DOCSTRING] documenting the class.
    """

    # [CLASS ATTRIBUTE] shared across all instances
    supported_activations = {"relu", "tanh", "gelu"}  # [SET]

    def __init__(                      # [DUNDER METHOD] constructor
        self,                          # [SELF] reference to this instance
        input_size: int,               # [TYPE HINT]
        hidden_size: int = 256,        # [DEFAULT ARGUMENT]
        num_classes: int = 10,
        dropout: float = 0.3,
        activation: str = "relu",
    ):
        super().__init__()             # [SUPER()] — MUST call parent's __init__

        # [CONDITIONAL] to validate input
        if activation not in self.supported_activations:  # [SET membership check]
            raise ValueError(          # [EXCEPTION raising]
                f"Unsupported activation: {activation}. "  # [F-STRING]
                f"Choose from {self.supported_activations}"
            )

        # [INSTANCE ATTRIBUTES] — defining the layers
        self.layer1 = nn.Linear(input_size, hidden_size)   # Matrix: [hidden, input]
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)

        # [DICTIONARY] mapping strings to functions — [FUNCTIONS AS OBJECTS]
        self._activations = {          # [DICT]
            "relu": F.relu,
            "tanh": torch.tanh,
            "gelu": F.gelu,
        }
        self.activation_fn = self._activations[activation]  # [DICT lookup]

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [METHOD OVERRIDE]
        """
        Forward pass: input tensor -> class scores.
        [DOCSTRING] with [TYPE HINTS].
        """
        # Each line is a tensor operation.
        # self.activation_fn is a [FUNCTION STORED IN A VARIABLE].
        x = self.activation_fn(self.layer1(x))   # [__CALL__] on nn.Linear
        x = self.dropout(x)
        x = self.activation_fn(self.layer2(x))
        x = self.dropout(x)
        x = self.output_layer(x)
        return x

    @property                          # [DECORATOR] — makes this a computed attribute
    def num_parameters(self) -> int:
        """Count total trainable parameters."""
        # [GENERATOR EXPRESSION] inside sum()
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:         # [DUNDER METHOD]
        return (f"SimpleClassifier("
                f"params={self.num_parameters:,})")  # [F-STRING with comma formatting]


# --- Using the model ---

# [TERNARY OPERATOR] for device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# [CREATING AN INSTANCE] with [KEYWORD ARGUMENTS]
model = SimpleClassifier(
    input_size=784,
    hidden_size=128,
    num_classes=10,
    dropout=0.2,
    activation="relu",
)
model = model.to(device)               # Move to GPU if available

print(model)                           # Calls [__REPR__]
print(f"Parameters: {model.num_parameters:,}")  # Uses [@PROPERTY]

# Simulate a forward pass
# [CONTEXT MANAGER] to disable gradient computation
with torch.no_grad():
    dummy_input = torch.randn(4, 784).to(device)  # Batch of 4, 784 features
    output = model(dummy_input)         # Calls [__CALL__] -> forward()
    predicted = output.argmax(dim=1)    # [TENSOR OPERATION]

print(f"Input shape: {dummy_input.shape}")     # [F-STRING]
print(f"Output shape: {output.shape}")
print(f"Predictions: {predicted}")

# --- Training loop skeleton ---
# This uses [FOR LOOP], [ENUMERATE], [TUPLE UNPACKING], [F-STRING]
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # [**KWARGS-style]
loss_fn = nn.CrossEntropyLoss()

losses = []                            # [LIST] to accumulate history
num_epochs = 3                         # [INT]

for epoch in range(num_epochs):        # [FOR LOOP with RANGE]
    # Simulate batches
    for batch_idx in range(5):         # [NESTED LOOP]
        fake_data = torch.randn(32, 784).to(device)
        fake_labels = torch.randint(0, 10, (32,)).to(device)

        output = model(fake_data)
        loss = loss_fn(output, fake_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    losses.append(loss.item())         # [LIST.APPEND], .item() converts tensor->float
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {losses[-1]:.4f}")  # [F-STRING]

# Check for overfitting
if len(losses) >= 2 and losses[-1] > losses[-2]:  # [CONDITIONAL] with [INDEXING]
    print("Warning: loss increased — possible overfitting!")
```

---

## Quick Reference: Where Each Concept Appears in PyTorch

**Variables and types** appear everywhere: batch_size (int), learning_rate (float), use_gpu (bool), model_name (str).

**f-strings** are used in every training loop to print epoch progress, loss values, and accuracy.

**Lists** store training loss history, layer configurations, file paths for datasets, and prediction results.

**Tuples** are returned by `tensor.shape`, by `torch.max()` (values and indices), and used for fixed configurations like image dimensions.

**Dictionaries** store model state (`model.state_dict()`), optimizer state, hyperparameter configs, and metric logs.

**for loops** drive the training loop (over epochs) and the batch loop (over data), which are the two innermost loops of every PyTorch project.

**List comprehensions** build file lists for datasets, extract specific values from results, and create layer configurations.

**Functions** encapsulate training steps, evaluation routines, data transforms, and utility computations.

**Lambda functions** appear in learning rate schedulers, data transforms, and custom sorting.

**Classes with inheritance** are the structural foundation: every model is a class inheriting from `nn.Module`, every dataset is a class inheriting from `Dataset`.

**`super().__init__()`** must be called in every `nn.Module` subclass, or parameter tracking breaks silently.

**`__call__`** is why `model(x)` works — it triggers `nn.Module.__call__()`, which calls your `forward()` method.

**Context managers** (`with torch.no_grad():`) are used in every evaluation function to disable gradient computation.

**Decorators** like `@torch.no_grad()` and `@property` appear in model and utility code.

**Generators** power `DataLoader` iteration and efficient data pipelines.

**Type hints** make function signatures self-documenting and enable IDE support.

**Imports** with standard aliases (`nn`, `F`, `optim`, `np`, `plt`) are universal conventions.

**pathlib** handles all file path construction for datasets, checkpoints, and logs.

**Exception handling** catches GPU OOM errors, missing files, and invalid configurations.

---

*You are now Python-fluent for PyTorch. Proceed to Section 1 of the PyTorch guide with confidence.*
