# NumPy — The Complete Foundation for PyTorch
## Everything You Need to Know, from First Array to Advanced Operations

---

## Why Learn NumPy Before PyTorch?

NumPy (Numerical Python) is the foundational numerical computing library in Python. PyTorch's tensor API was intentionally designed to mirror NumPy's array API — roughly 80% of PyTorch tensor operations have the same name, same behavior, and same syntax as their NumPy equivalents. The differences are small but important: PyTorch uses `dim` where NumPy uses `axis`, PyTorch tensors can live on GPUs, and PyTorch tensors can track operations for automatic differentiation.

Learning NumPy first gives you two advantages. First, you will be immediately fluent in PyTorch's tensor operations because the API is nearly identical. Second, NumPy is used extensively in the data preparation pipeline that feeds into PyTorch — loading CSV files, preprocessing images with PIL/OpenCV, computing statistics, and building custom datasets all involve NumPy.

This guide teaches NumPy from the ground up, with every concept connected forward to its PyTorch equivalent.

---

# PART 1: THE FUNDAMENTALS

---

## 1.1 What Is NumPy and Why Does It Exist?

Python lists are general-purpose containers that can hold any type of object. This flexibility comes at a cost: each element in a Python list is a full Python object with type information, reference counting, and memory allocation overhead. A list of 1 million floats consumes far more memory than the raw numbers require, and every operation (addition, multiplication) requires Python's interpreter to loop through elements one at a time, checking types and dispatching to the correct implementation at each step.

NumPy solves this by storing numbers in contiguous blocks of raw memory with a fixed data type, exactly like arrays in C or Fortran. This has three consequences. First, memory usage is dramatically lower (a NumPy array of 1 million float64 values uses about 8 MB, while a Python list of the same values uses about 28 MB). Second, operations are executed by highly optimized C and Fortran code under the hood, making them 10 to 100 times faster than equivalent Python loops. Third, NumPy provides a rich vocabulary of vectorized operations (operations that apply to entire arrays at once) that eliminate the need for explicit loops.

```python
import numpy as np
import time

# Speed comparison: Python list vs NumPy array
size = 1_000_000

# Python list approach (slow)
python_list = list(range(size))
start = time.time()
python_result = [x ** 2 for x in python_list]
python_time = time.time() - start

# NumPy approach (fast)
numpy_array = np.arange(size)
start = time.time()
numpy_result = numpy_array ** 2            # No loop needed — operates on entire array
numpy_time = time.time() - start

print(f"Python list: {python_time:.4f} seconds")
print(f"NumPy array: {numpy_time:.4f} seconds")
print(f"NumPy is {python_time / numpy_time:.0f}x faster")
# Typically 20-50x faster for this operation
```

---

## 1.2 Installing and Importing NumPy

NumPy comes pre-installed in Google Colab and most scientific Python distributions (Anaconda, Miniconda). If you need to install it manually, use `pip install numpy`. The universal convention is to import NumPy with the alias `np`. Every single tutorial, book, and codebase you will ever encounter uses this alias — do not deviate from it.

```python
import numpy as np

# Verify the installation
print(f"NumPy version: {np.__version__}")

# The 'np' alias is so universal that writing 'numpy.array()' instead of
# 'np.array()' would immediately mark your code as unusual.
```

---

## 1.3 Creating Arrays — Every Method You Need

A NumPy array (formally `numpy.ndarray`) is a grid of values, all of the same type, indexed by a tuple of non-negative integers. The number of dimensions is called the **rank** of the array. The **shape** is a tuple of integers giving the size along each dimension.

### 1.3.1 From Python Lists

The most direct way to create an array is from a Python list using `np.array()`. NumPy infers the shape from the nesting structure and the data type from the values.

```python
import numpy as np

# 1D array (vector) from a flat list
v = np.array([1, 2, 3, 4, 5])
print(f"1D array: {v}")
print(f"Shape: {v.shape}")                # (5,) — one dimension with 5 elements
print(f"Dimensions: {v.ndim}")            # 1
print(f"Data type: {v.dtype}")            # int64 (inferred from integers)
print()

# 2D array (matrix) from a nested list
m = np.array([[1, 2, 3],
              [4, 5, 6]])
print(f"2D array:\n{m}")
print(f"Shape: {m.shape}")                # (2, 3) — 2 rows, 3 columns
print(f"Dimensions: {m.ndim}")            # 2
print()

# 3D array from a doubly-nested list
t = np.array([[[1, 2], [3, 4]],
              [[5, 6], [7, 8]]])
print(f"3D array shape: {t.shape}")       # (2, 2, 2)
print(f"Dimensions: {t.ndim}")            # 3
print()

# Specifying data type explicitly
float_array = np.array([1, 2, 3], dtype=np.float32)
print(f"Float array: {float_array}, dtype: {float_array.dtype}")  # float32
# This matters in deep learning: PyTorch default is float32,
# while NumPy default for integers is int64.
```

### 1.3.2 Factory Functions — Generating Arrays from Specifications

NumPy provides functions that create arrays of specific shapes filled with specific values. These are used constantly for initialization, testing, and placeholder creation.

```python
import numpy as np

# --- Zeros: all elements are 0.0 ---
zeros_1d = np.zeros(5)                    # Shape: (5,)
zeros_2d = np.zeros((3, 4))              # Shape: (3, 4) — note the tuple!
print(f"Zeros (3x4):\n{zeros_2d}")
print(f"Dtype: {zeros_2d.dtype}")         # float64 (NumPy default)
print()

# --- Ones: all elements are 1.0 ---
ones = np.ones((2, 3))
print(f"Ones (2x3):\n{ones}")
print()

# --- Full: all elements are a specified value ---
sevens = np.full((2, 3), 7.0)
print(f"Full of 7s:\n{sevens}")
print()

# --- Empty: uninitialized memory (garbage values, NOT zeros!) ---
# Faster than zeros() because it skips initialization.
# Only use when you will immediately overwrite all values.
empty = np.empty((2, 3))
print(f"Empty (garbage values):\n{empty}")
print("WARNING: These are NOT zeros — they are whatever was in memory!")
print()

# --- Eye / Identity: 1s on the diagonal, 0s elsewhere ---
identity = np.eye(3)
print(f"Identity (3x3):\n{identity}")
print()

# --- Diagonal: creates a diagonal matrix from a 1D array ---
diag = np.diag([1, 2, 3])
print(f"Diagonal matrix:\n{diag}")
print()

# PyTorch equivalents:
# np.zeros -> torch.zeros
# np.ones  -> torch.ones
# np.full  -> torch.full
# np.empty -> torch.empty
# np.eye   -> torch.eye
```

### 1.3.3 Sequence Generators

```python
import numpy as np

# --- arange: like Python's range() but returns an array ---
# arange(start, stop, step) — stop is EXCLUDED
a = np.arange(10)                         # [0, 1, 2, ..., 9]
b = np.arange(2, 10)                      # [2, 3, 4, ..., 9]
c = np.arange(0, 10, 2)                   # [0, 2, 4, 6, 8]
d = np.arange(0, 1, 0.2)                  # [0.0, 0.2, 0.4, 0.6, 0.8] — works with floats
print(f"arange(10): {a}")
print(f"arange(0, 10, 2): {c}")
print(f"arange(0, 1, 0.2): {d}")
print()

# --- linspace: N evenly spaced values between start and stop (INCLUSIVE) ---
# Unlike arange, you specify the NUMBER of values, not the step size.
# This is safer for floats because you always get exactly N values.
e = np.linspace(0, 1, 5)                 # [0.0, 0.25, 0.5, 0.75, 1.0]
f = np.linspace(0, 10, 3)                # [0.0, 5.0, 10.0]
print(f"linspace(0, 1, 5): {e}")
print(f"linspace(0, 10, 3): {f}")
print()

# --- logspace: evenly spaced on a log scale ---
# Useful for learning rate ranges in hyperparameter search
g = np.logspace(-4, -1, 4)               # 10^-4 to 10^-1, 4 values
print(f"logspace(-4, -1, 4): {g}")        # [0.0001, 0.001, 0.01, 0.1]
```

### 1.3.4 Random Arrays

Random number generation is critical in deep learning for weight initialization, data shuffling, dropout masks, and data augmentation. NumPy provides a comprehensive random module.

```python
import numpy as np

# Set seed for reproducibility — same seed gives same "random" numbers every time.
# Essential for reproducible experiments.
np.random.seed(42)

# --- Uniform random [0, 1) ---
uniform = np.random.rand(2, 3)           # 2x3 array of random floats in [0, 1)
print(f"Uniform [0,1):\n{uniform}\n")

# --- Standard normal (Gaussian) with mean=0, std=1 ---
normal = np.random.randn(2, 3)           # 2x3 array from N(0, 1)
print(f"Standard normal:\n{normal}\n")

# --- Custom normal distribution ---
custom_normal = np.random.normal(loc=100, scale=15, size=(2, 3))
print(f"Normal(mean=100, std=15):\n{custom_normal}\n")

# --- Random integers ---
integers = np.random.randint(0, 10, size=(3, 4))  # Random ints in [0, 10)
print(f"Random integers [0,10):\n{integers}\n")

# --- Random choice (sampling from a list) ---
classes = np.array(["cat", "dog", "bird", "fish"])
samples = np.random.choice(classes, size=5, replace=True)
print(f"Random choices: {samples}\n")

# --- Shuffle (in-place randomization of order) ---
indices = np.arange(10)
np.random.shuffle(indices)                # Modifies in-place
print(f"Shuffled indices: {indices}")
# Used to shuffle training data at the start of each epoch.

# --- Permutation (like shuffle, but returns a new array) ---
perm = np.random.permutation(10)
print(f"Permutation: {perm}")

# PyTorch equivalents:
# np.random.rand     -> torch.rand
# np.random.randn    -> torch.randn
# np.random.randint  -> torch.randint
# np.random.seed(42) -> torch.manual_seed(42)
```

### 1.3.5 "Like" Functions — Matching an Existing Array's Shape

```python
import numpy as np

template = np.array([[1.0, 2.0], [3.0, 4.0]])

# Create arrays with the same shape and dtype as 'template'
z = np.zeros_like(template)               # Same shape, filled with zeros
o = np.ones_like(template)                # Same shape, filled with ones
r = np.random.rand(*template.shape)       # Same shape, random values

print(f"Template:\n{template}")
print(f"Zeros like:\n{z}")
print(f"Random like:\n{r}")

# PyTorch equivalents:
# np.zeros_like -> torch.zeros_like
# np.ones_like  -> torch.ones_like
```

---

## 1.4 Array Properties — The Metadata You Need

Every NumPy array carries metadata that describes its structure. You will check these properties constantly when debugging shape mismatches.

```python
import numpy as np

arr = np.random.randn(3, 4, 5)

print("=== Array Properties ===")
print(f"Shape:       {arr.shape}")         # (3, 4, 5)
print(f"Dimensions:  {arr.ndim}")          # 3
print(f"Data type:   {arr.dtype}")         # float64
print(f"Total elems: {arr.size}")          # 60 (= 3 * 4 * 5)
print(f"Bytes/elem:  {arr.itemsize}")      # 8 (float64 = 8 bytes)
print(f"Total bytes: {arr.nbytes}")        # 480 (= 60 * 8)

# --- Changing data type ---
int_arr = np.array([1.7, 2.3, 3.9])
as_int = int_arr.astype(np.int32)         # Truncates (does NOT round)
print(f"\nFloat: {int_arr}")
print(f"As int32: {as_int}")               # [1, 2, 3] — truncated!

# PyTorch equivalents:
# arr.shape     -> tensor.shape
# arr.ndim      -> tensor.ndim
# arr.dtype     -> tensor.dtype
# arr.size      -> tensor.numel()
# arr.astype()  -> tensor.to(dtype=...) or tensor.float(), tensor.long()
```

---

# PART 2: OPERATIONS

---

## 2.1 Element-wise Arithmetic

When you use arithmetic operators (`+`, `-`, `*`, `/`, `**`) between two arrays of the same shape, the operation is applied to each corresponding pair of elements. This is called **vectorized** operation because it processes the entire array (vector) at once, without an explicit loop.

```python
import numpy as np

a = np.array([1.0, 2.0, 3.0, 4.0])
b = np.array([10.0, 20.0, 30.0, 40.0])

print("=== Element-wise Arithmetic ===")
print(f"a + b = {a + b}")                 # [11. 22. 33. 44.]
print(f"a - b = {a - b}")                 # [-9. -18. -27. -36.]
print(f"a * b = {a * b}")                 # [10. 40. 90. 160.]
print(f"a / b = {a / b}")                 # [0.1 0.1 0.1 0.1]
print(f"a ** 2 = {a ** 2}")               # [1. 4. 9. 16.]
print(f"a // 2 = {a // 2}")               # [0. 1. 1. 2.] — floor division
print(f"a % 3  = {a % 3}")                # [1. 2. 0. 1.] — modulo
print()

# --- Scalar operations (scalar broadcast to every element) ---
print(f"a + 100 = {a + 100}")             # [101. 102. 103. 104.]
print(f"a * 3   = {a * 3}")               # [3. 6. 9. 12.]
print(f"1 / a   = {1 / a}")               # [1.0, 0.5, 0.333, 0.25]
```

### 2.1.1 Why Vectorization Matters

The fundamental rule of NumPy performance is: never use Python loops when you can use vectorized operations. A Python `for` loop iterates one element at a time through the Python interpreter. A NumPy vectorized operation dispatches the entire computation to optimized C code that processes elements in bulk, often using SIMD (Single Instruction, Multiple Data) CPU instructions that handle 4 or 8 numbers simultaneously.

```python
import numpy as np
import time

size = 1_000_000
a = np.random.randn(size)
b = np.random.randn(size)

# SLOW: Python loop
start = time.time()
result_loop = np.empty(size)
for i in range(size):
    result_loop[i] = a[i] + b[i]
loop_time = time.time() - start

# FAST: Vectorized operation
start = time.time()
result_vectorized = a + b
vec_time = time.time() - start

print(f"Python loop:  {loop_time:.4f}s")
print(f"Vectorized:   {vec_time:.4f}s")
print(f"Speedup:      {loop_time / vec_time:.0f}x")
print(f"Results match: {np.allclose(result_loop, result_vectorized)}")
```

---

## 2.2 Mathematical Functions

NumPy provides vectorized versions of all common mathematical functions. Each function operates element-wise on arrays.

```python
import numpy as np

a = np.array([0.0, 0.5, 1.0, 2.0, 3.0])

print("=== Exponential and Logarithmic ===")
print(f"exp(a)     = {np.exp(a)}")         # e^x for each element
print(f"log(a+1)   = {np.log(a + 1)}")     # Natural log (add 1 to avoid log(0))
print(f"log2(a+1)  = {np.log2(a + 1)}")    # Log base 2
print(f"log10(a+1) = {np.log10(a + 1)}")   # Log base 10
print()

print("=== Trigonometric ===")
angles = np.array([0, np.pi/6, np.pi/4, np.pi/3, np.pi/2])
print(f"sin = {np.sin(angles)}")
print(f"cos = {np.cos(angles)}")
print()

print("=== Rounding ===")
values = np.array([1.2, 2.5, 3.7, -1.3, -2.8])
print(f"floor = {np.floor(values)}")       # Round down: [1. 2. 3. -2. -3.]
print(f"ceil  = {np.ceil(values)}")        # Round up:   [2. 3. 4. -1. -2.]
print(f"round = {np.round(values)}")       # Round to nearest: [1. 2. 4. -1. -3.]
print()

print("=== Other Useful Functions ===")
print(f"abs    = {np.abs(np.array([-3, -1, 0, 2, 5]))}")  # [3, 1, 0, 2, 5]
print(f"sqrt   = {np.sqrt(np.array([1, 4, 9, 16, 25]))}")  # [1, 2, 3, 4, 5]
print(f"square = {np.square(np.array([1, 2, 3, 4, 5]))}")  # [1, 4, 9, 16, 25]

# Clipping (clamping) — restrict values to a range
raw = np.array([-5, -2, 0, 3, 8, 15])
clipped = np.clip(raw, 0, 10)
print(f"clip([-5..15], 0, 10) = {clipped}")  # [0, 0, 0, 3, 8, 10]
# np.clip with min=0 is effectively ReLU activation!
relu_output = np.clip(raw, 0, None)       # No upper bound
print(f"ReLU({raw}) = {relu_output}")      # [0, 0, 0, 3, 8, 15]

# PyTorch equivalents:
# np.exp    -> torch.exp
# np.log    -> torch.log
# np.sqrt   -> torch.sqrt
# np.clip   -> torch.clamp
# np.abs    -> torch.abs
```

---

## 2.3 Comparison Operations

Comparisons between arrays produce boolean arrays (arrays of True/False values). These are essential for masking, filtering, and computing accuracy.

```python
import numpy as np

a = np.array([1, 5, 3, 8, 2])
b = np.array([2, 4, 3, 7, 6])

print("=== Comparisons (return boolean arrays) ===")
print(f"a > b  : {a > b}")                # [False True False True False]
print(f"a < b  : {a < b}")                # [True False False False True]
print(f"a == b : {a == b}")               # [False False True False False]
print(f"a >= 3 : {a >= 3}")               # [False True True True False]
print()

# --- Counting and checking ---
mask = a > 3
print(f"Elements > 3: {a[mask]}")          # [5, 8] — boolean indexing
print(f"Count > 3: {np.sum(mask)}")        # 2 (True=1, False=0)
print(f"Any > 7? {np.any(a > 7)}")        # True (8 > 7)
print(f"All > 0? {np.all(a > 0)}")        # True (all are positive)
print()

# --- Computing classification accuracy ---
predictions = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
labels      = np.array([3, 1, 4, 1, 5, 8, 2, 6, 5, 4])
correct = predictions == labels            # Boolean array
accuracy = np.mean(correct)                # True=1, False=0, mean = fraction correct
print(f"Predictions: {predictions}")
print(f"Labels:      {labels}")
print(f"Correct:     {correct}")
print(f"Accuracy:    {accuracy:.1%}")      # "80.0%"

# np.where: conditional selection (like a vectorized if/else)
result = np.where(a > 3, a, 0)            # If a>3, keep a; else, put 0
print(f"\nwhere(a>3, a, 0): {result}")     # [0, 5, 0, 8, 0]

# PyTorch equivalents:
# np.any    -> torch.any
# np.all    -> torch.all
# np.where  -> torch.where
```

---

## 2.4 Aggregation (Reduction) Operations

Aggregation functions reduce an array to a smaller result by combining elements. They can operate on the entire array (producing a scalar) or along a specific axis (collapsing one dimension).

### 2.4.1 Understanding the axis Parameter

The `axis` parameter in NumPy (equivalent to `dim` in PyTorch) specifies which dimension to collapse. This confuses everyone at first, so let us build a solid mental model.

For a 2D array with shape (rows, columns), `axis=0` means "operate along the row axis" — which means you collapse the rows, producing one value per column. `axis=1` means "operate along the column axis" — which means you collapse the columns, producing one value per row.

The key insight is that **the axis you specify is the axis that disappears from the shape**. If you start with shape (3, 4) and do `sum(axis=0)`, the result has shape (4,) — axis 0 (size 3) was removed. If you do `sum(axis=1)`, the result has shape (3,) — axis 1 (size 4) was removed.

```python
import numpy as np

data = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]])

print(f"Data (3x3):\n{data}\n")

# --- No axis: reduce everything to a single scalar ---
print(f"sum() = {data.sum()}")             # 45 (sum of all 9 elements)
print(f"mean() = {data.mean()}")           # 5.0
print()

# --- axis=0: collapse rows -> one value per column ---
# Think: "sum downward"
print(f"sum(axis=0) = {data.sum(axis=0)}")
# [1+4+7, 2+5+8, 3+6+9] = [12, 15, 18]
# Shape went from (3,3) to (3,) — the first dimension (3 rows) was removed
print()

# --- axis=1: collapse columns -> one value per row ---
# Think: "sum rightward"
print(f"sum(axis=1) = {data.sum(axis=1)}")
# [1+2+3, 4+5+6, 7+8+9] = [6, 15, 24]
# Shape went from (3,3) to (3,) — the second dimension (3 cols) was removed
print()

# --- All aggregation functions follow the same pattern ---
print("=== Full set of aggregations ===")
print(f"min(axis=1)  = {data.min(axis=1)}")    # [1, 4, 7] — min of each row
print(f"max(axis=0)  = {data.max(axis=0)}")    # [7, 8, 9] — max of each column
print(f"mean(axis=1) = {data.mean(axis=1)}")   # [2, 5, 8] — mean of each row
print(f"std(axis=0)  = {data.std(axis=0)}")    # Per-column standard deviation
print()

# --- argmin / argmax: return the INDEX of the min/max ---
predictions = np.array([[0.1, 0.7, 0.2],      # Sample 0: class 1 is highest
                          [0.8, 0.1, 0.1],      # Sample 1: class 0 is highest
                          [0.3, 0.3, 0.4]])      # Sample 2: class 2 is highest

predicted_classes = predictions.argmax(axis=1)
print(f"Predictions:\n{predictions}")
print(f"Predicted classes: {predicted_classes}")  # [1, 0, 2]
# This is exactly how you get the predicted class from model output!

# PyTorch equivalents:
# np.sum(a, axis=0)    -> tensor.sum(dim=0)
# np.mean(a, axis=1)   -> tensor.mean(dim=1)
# np.argmax(a, axis=1) -> tensor.argmax(dim=1)
# NOTE: NumPy uses 'axis', PyTorch uses 'dim' — same concept, different name!
```

### 2.4.2 keepdims — Preserving Shape for Broadcasting

When you reduce along an axis, the result has one fewer dimension. Sometimes you need to maintain the original number of dimensions so that the result can be broadcast back against the original array. The `keepdims=True` parameter does this by keeping the reduced axis as a size-1 dimension instead of removing it.

```python
import numpy as np

data = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])   # Shape: (2, 3)

# Without keepdims:
row_means = data.mean(axis=1)
print(f"Row means:     {row_means}, shape: {row_means.shape}")
# [2.0, 5.0], shape: (2,) — we lost a dimension

# With keepdims:
row_means_kd = data.mean(axis=1, keepdims=True)
print(f"Row means (kd): {row_means_kd.flatten()}, shape: {row_means_kd.shape}")
# [[2.0], [5.0]], shape: (2, 1) — same ndim as original

# Why keepdims matters: center each row by subtracting its mean
centered = data - row_means_kd             # (2,3) - (2,1) -> broadcasting works!
print(f"Centered:\n{centered}")
# [[-1. 0. 1.]
#  [-1. 0. 1.]]
```

---

## 2.5 Matrix Operations

```python
import numpy as np

A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])

# --- Matrix multiplication ---
C = A @ B                                 # The @ operator
D = np.matmul(A, B)                       # Equivalent function
E = np.dot(A, B)                          # Also works for 2D arrays
print(f"A @ B:\n{C}")
# [[19 22]
#  [43 50]]
print()

# CRITICAL: A * B is element-wise, A @ B is matrix multiplication!
print(f"A * B (WRONG for matmul):\n{A * B}")
# [[ 5 12]
#  [21 32]]
print()

# --- Transpose ---
print(f"A.T:\n{A.T}")
print()

# --- Determinant ---
det = np.linalg.det(A)
print(f"det(A) = {det:.1f}")              # -2.0

# --- Inverse ---
A_inv = np.linalg.inv(A)
print(f"A inverse:\n{A_inv}")
print(f"A @ A_inv (should be identity):\n{np.round(A @ A_inv)}")
print()

# --- Solving linear systems (Ax = b) ---
# More numerically stable than computing A_inv @ b
b = np.array([1, 2])
x = np.linalg.solve(A, b)
print(f"Solution to Ax = b: x = {x}")
print(f"Verification: A @ x = {A @ x}")   # Should equal b
```

---

# PART 3: INDEXING AND SLICING

Indexing is how you access specific elements, rows, columns, or sub-arrays. NumPy's indexing is powerful and flexible — and PyTorch's tensor indexing is virtually identical.

---

## 3.1 Basic Indexing

```python
import numpy as np

a = np.array([10, 20, 30, 40, 50])

# --- Single element access ---
print(f"a[0]  = {a[0]}")                  # 10 (first element, 0-indexed)
print(f"a[2]  = {a[2]}")                  # 30 (third element)
print(f"a[-1] = {a[-1]}")                 # 50 (last element)
print(f"a[-2] = {a[-2]}")                 # 40 (second to last)
print()

# --- 2D array indexing ---
m = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12]])

print(f"m[0, 0] = {m[0, 0]}")             # 1 (row 0, col 0)
print(f"m[1, 2] = {m[1, 2]}")             # 7 (row 1, col 2)
print(f"m[2, -1] = {m[2, -1]}")           # 12 (row 2, last col)
print()

# --- Entire row or column ---
print(f"Row 1:    {m[1]}")                # [5, 6, 7, 8]
print(f"Col 2:    {m[:, 2]}")             # [3, 7, 11] — all rows, column 2
```

## 3.2 Slicing

Slicing extracts a sub-array using the `start:stop:step` notation. The start is inclusive, the stop is exclusive, and step controls the stride. Any of these can be omitted: `a[:]` gives everything, `a[::2]` gives every other element, `a[::-1]` reverses the array.

```python
import numpy as np

a = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90])

print("=== 1D Slicing ===")
print(f"a[2:5]   = {a[2:5]}")             # [20, 30, 40] — indices 2, 3, 4
print(f"a[:4]    = {a[:4]}")              # [0, 10, 20, 30] — first 4 elements
print(f"a[6:]    = {a[6:]}")              # [60, 70, 80, 90] — from index 6 onward
print(f"a[::2]   = {a[::2]}")            # [0, 20, 40, 60, 80] — every other element
print(f"a[::-1]  = {a[::-1]}")           # [90, 80, ..., 0] — reversed
print(f"a[-3:]   = {a[-3:]}")            # [70, 80, 90] — last 3 elements
print()

# --- 2D Slicing ---
m = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12],
              [13, 14, 15, 16]])

print("=== 2D Slicing ===")
print(f"Top-left 2x2:\n{m[0:2, 0:2]}")
# [[1, 2],
#  [5, 6]]

print(f"Bottom-right 2x2:\n{m[2:, 2:]}")
# [[11, 12],
#  [15, 16]]

print(f"Every other row, all cols:\n{m[::2, :]}")
# [[1, 2, 3, 4],
#  [9, 10, 11, 12]]

print(f"All rows, every other col:\n{m[:, ::2]}")
# [[1, 3],
#  [5, 7],
#  [9, 11],
#  [13, 15]]
```

### 3.2.1 Important: Slices Are Views, Not Copies

A critical difference between NumPy arrays and Python lists: when you slice a NumPy array, you get a **view** — a window into the same underlying memory. Modifying the slice modifies the original array. This is efficient (no data copying) but can cause subtle bugs if you are not aware of it.

```python
import numpy as np

original = np.array([10, 20, 30, 40, 50])
my_slice = original[1:4]                  # [20, 30, 40] — a VIEW, not a copy

print(f"Before: original = {original}")
my_slice[0] = 999                         # This modifies the original!
print(f"After:  original = {original}")   # [10, 999, 30, 40, 50] — changed!

# To get an independent copy, use .copy():
safe_slice = original[1:4].copy()
safe_slice[0] = 0
print(f"After copy mod: original = {original}")  # Unchanged

# PyTorch behaves similarly: slices share memory.
# Use tensor.clone() to get an independent copy.
```

---

## 3.3 Boolean (Mask) Indexing

Boolean indexing selects elements based on a condition. You create a boolean array (mask) of the same shape and use it as an index. Elements where the mask is `True` are selected, and those where it is `False` are excluded.

```python
import numpy as np

data = np.array([15, 22, 8, 35, 12, 27, 3, 19])

# --- Creating a mask ---
mask = data > 20
print(f"Data: {data}")
print(f"Mask (>20): {mask}")              # [F T F T F T F F]

# --- Using the mask to select elements ---
selected = data[mask]
print(f"Selected: {selected}")             # [22, 35, 27]
print()

# --- Practical: filter outliers ---
scores = np.array([85, 92, 45, 78, 99, 23, 67, 88, 91, 5])
valid_mask = (scores >= 30) & (scores <= 100)  # Note: use & for element-wise AND
valid_scores = scores[valid_mask]
print(f"All scores:   {scores}")
print(f"Valid scores: {valid_scores}")
print()

# --- Using masks to modify elements ---
data_copy = data.copy()
data_copy[data_copy < 10] = 0             # Set all values below 10 to zero
print(f"After zeroing <10: {data_copy}")  # [15, 22, 0, 35, 12, 27, 0, 19]

# --- Combining conditions ---
# IMPORTANT: use & (and), | (or), ~ (not) for element-wise boolean operations
# Do NOT use Python's 'and', 'or', 'not' — those don't work on arrays!
a = np.arange(20)
mask = (a >= 5) & (a <= 15)               # Between 5 and 15 (inclusive)
print(f"Between 5 and 15: {a[mask]}")
```

---

## 3.4 Fancy (Integer Array) Indexing

You can use an array of integers as an index to select specific elements in a specific order. This is called fancy indexing. Unlike basic slicing, fancy indexing always returns a copy.

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90])

# --- Select specific indices ---
indices = np.array([0, 3, 5, 7])
selected = arr[indices]
print(f"arr[{indices}] = {selected}")      # [10, 40, 60, 80]

# --- Reorder elements ---
order = np.array([4, 2, 0, 3, 1])
reordered = arr[order]
print(f"Reordered: {reordered}")           # [50, 30, 10, 40, 20]

# --- 2D fancy indexing ---
m = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

# Select specific (row, col) pairs:
rows = np.array([0, 1, 2])
cols = np.array([2, 0, 1])
selected = m[rows, cols]
print(f"m[(0,2), (1,0), (2,1)] = {selected}")  # [3, 4, 8]

# This pattern is used to extract the predicted probability of the true class:
# probs = model_output[range(batch_size), true_labels]
```

---

# PART 4: RESHAPING AND COMBINING

---

## 4.1 Reshaping Arrays

```python
import numpy as np

a = np.arange(12)
print(f"Original: {a}, shape: {a.shape}")  # [0..11], shape (12,)
print()

# --- reshape: change the shape without changing the data ---
b = a.reshape(3, 4)                       # 3 rows, 4 columns
print(f"reshape(3,4):\n{b}")
print(f"Shape: {b.shape}")
print()

# Using -1 to auto-calculate one dimension:
c = a.reshape(-1, 6)                      # -1 means "figure it out" -> (2, 6)
print(f"reshape(-1, 6):\n{c}")
print(f"Shape: {c.shape}")                # (2, 6)
print()

# --- flatten: collapse to 1D ---
flat = b.flatten()                        # Always returns a copy
print(f"flatten: {flat}, shape: {flat.shape}")

ravel = b.ravel()                         # Returns a view (when possible)
print(f"ravel:   {ravel}, shape: {ravel.shape}")
print()

# --- Transpose ---
print(f"b.T:\n{b.T}")                    # Rows become columns and vice versa
print(f"b.T shape: {b.T.shape}")          # (4, 3)
print()

# --- newaxis / expand_dims: add a dimension of size 1 ---
v = np.array([1, 2, 3])                  # Shape: (3,)

row = v[np.newaxis, :]                    # Shape: (1, 3) — row vector
col = v[:, np.newaxis]                    # Shape: (3, 1) — column vector
print(f"Original shape: {v.shape}")
print(f"Row vector: {row.shape}")
print(f"Col vector: {col.shape}")

# Alternative: np.expand_dims
row2 = np.expand_dims(v, axis=0)          # Same as v[np.newaxis, :]
col2 = np.expand_dims(v, axis=1)          # Same as v[:, np.newaxis]

# --- squeeze: remove dimensions of size 1 ---
weird = np.zeros((1, 3, 1, 4, 1))
squeezed = np.squeeze(weird)
print(f"\nBefore squeeze: {weird.shape}")  # (1, 3, 1, 4, 1)
print(f"After squeeze:  {squeezed.shape}") # (3, 4)

# PyTorch equivalents:
# np.reshape      -> tensor.view or tensor.reshape
# np.flatten      -> tensor.flatten
# np.newaxis      -> tensor.unsqueeze
# np.squeeze      -> tensor.squeeze
# np.expand_dims  -> tensor.unsqueeze
# np.transpose    -> tensor.permute or tensor.transpose
```

---

## 4.2 Combining Arrays

```python
import numpy as np

a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])

# --- Concatenate: join along an existing axis ---
# axis=0: stack vertically (add more rows)
vert = np.concatenate([a, b], axis=0)
print(f"Vertical concat (axis=0):\n{vert}")
# [[1 2] [3 4] [5 6] [7 8]] — shape (4, 2)

# axis=1: stack horizontally (add more columns)
horiz = np.concatenate([a, b], axis=1)
print(f"\nHorizontal concat (axis=1):\n{horiz}")
# [[1 2 5 6] [3 4 7 8]] — shape (2, 4)
print()

# --- vstack / hstack: convenience shortcuts ---
v = np.vstack([a, b])                     # Same as concatenate axis=0
h = np.hstack([a, b])                     # Same as concatenate axis=1
print(f"vstack shape: {v.shape}")          # (4, 2)
print(f"hstack shape: {h.shape}")          # (2, 4)
print()

# --- stack: creates a NEW axis ---
# Unlike concatenate (which joins along existing axis),
# stack creates a new dimension.
stacked = np.stack([a, b], axis=0)        # Stack along a new first axis
print(f"stack(axis=0) shape: {stacked.shape}")  # (2, 2, 2)
# Think: 2 matrices of shape (2, 2) stacked into a 3D array

stacked1 = np.stack([a, b], axis=1)
print(f"stack(axis=1) shape: {stacked1.shape}")  # (2, 2, 2) — different arrangement

# --- split: the reverse of concatenate ---
parts = np.split(vert, 2, axis=0)        # Split into 2 parts along rows
print(f"\nSplit result: {[p.shape for p in parts]}")  # [(2,2), (2,2)]

# PyTorch equivalents:
# np.concatenate -> torch.cat
# np.stack       -> torch.stack
# np.vstack      -> torch.vstack
# np.split       -> torch.split
```

---

# PART 5: BROADCASTING

Broadcasting is NumPy's mechanism for performing operations on arrays of different shapes. It eliminates the need to manually expand arrays to matching shapes.

---

## 5.1 The Broadcasting Rules

When operating on two arrays, NumPy compares their shapes element-wise, starting from the trailing (rightmost) dimensions. Two dimensions are compatible when they are equal, or one of them is 1. If one array has fewer dimensions, it is padded with 1s on the left.

```python
import numpy as np

# --- Rule 1: Equal dimensions are compatible ---
a = np.ones((3, 4))                      # Shape: (3, 4)
b = np.ones((3, 4))                      # Shape: (3, 4)
c = a + b                                # Works: shapes match exactly
print(f"(3,4) + (3,4) -> {c.shape}")     # (3, 4)
print()

# --- Rule 2: Dimension of size 1 expands to match ---
a = np.ones((3, 4))                      # Shape: (3, 4)
b = np.ones((1, 4))                      # Shape: (1, 4)
c = a + b                                # b's first dim (1) expands to 3
print(f"(3,4) + (1,4) -> {c.shape}")     # (3, 4)

a = np.ones((3, 4))                      # Shape: (3, 4)
b = np.ones((3, 1))                      # Shape: (3, 1)
c = a + b                                # b's second dim (1) expands to 4
print(f"(3,4) + (3,1) -> {c.shape}")     # (3, 4)
print()

# --- Rule 3: Missing dimensions are padded with 1 on the left ---
a = np.ones((3, 4))                      # Shape:    (3, 4)
b = np.ones(4)                           # Shape:       (4,)
# b is padded to:                        # Shape:    (1, 4)
# Then (1, 4) expands to (3, 4)
c = a + b
print(f"(3,4) + (4,) -> {c.shape}")      # (3, 4)
print()

# --- Common pattern: add bias to batch output ---
batch_output = np.random.randn(32, 10)   # 32 samples, 10 outputs
bias = np.random.randn(10)               # 10 bias values
result = batch_output + bias              # (32, 10) + (10,) -> (32, 10)
print(f"batch + bias: ({batch_output.shape}) + ({bias.shape}) -> {result.shape}")
print()

# --- Data normalization using broadcasting ---
data = np.random.randn(100, 5) * 10 + 50 # 100 samples, 5 features
mean = data.mean(axis=0)                  # Shape: (5,)
std = data.std(axis=0)                    # Shape: (5,)
normalized = (data - mean) / std          # (100,5) - (5,) / (5,) -> (100,5)
print(f"Normalized mean: {normalized.mean(axis=0).round(4)}")  # ~[0, 0, 0, 0, 0]
print(f"Normalized std:  {normalized.std(axis=0).round(4)}")   # ~[1, 1, 1, 1, 1]
```

### 5.1.1 Incompatible Shapes

If two dimensions are different and neither is 1, broadcasting fails.

```python
import numpy as np

a = np.ones((3, 4))
b = np.ones((3, 5))
try:
    c = a + b                             # (3,4) + (3,5) — 4 and 5 don't match!
except ValueError as e:
    print(f"Broadcasting error: {e}")
```

---

# PART 6: PRACTICAL APPLICATIONS

---

## 6.1 Data Normalization Pipeline

```python
import numpy as np

np.random.seed(42)

# Simulate a dataset: 200 samples, 4 features with different scales
raw_data = np.column_stack([
    np.random.normal(170, 10, 200),        # Height (cm): mean 170, std 10
    np.random.normal(70, 15, 200),         # Weight (kg): mean 70, std 15
    np.random.normal(120, 20, 200),        # Blood pressure: mean 120, std 20
    np.random.normal(37, 0.5, 200),        # Body temp (°C): mean 37, std 0.5
])

print("=== Raw Data Statistics ===")
for i, name in enumerate(["Height", "Weight", "BP", "Temp"]):
    print(f"  {name}: mean={raw_data[:, i].mean():.1f}, std={raw_data[:, i].std():.1f}")

# Z-score normalization
mean = raw_data.mean(axis=0)               # Per-feature mean
std = raw_data.std(axis=0)                 # Per-feature std
normalized = (raw_data - mean) / std       # Broadcasting: (200,4) - (4,) / (4,)

print("\n=== Normalized Data Statistics ===")
for i, name in enumerate(["Height", "Weight", "BP", "Temp"]):
    print(f"  {name}: mean={normalized[:, i].mean():.4f}, std={normalized[:, i].std():.4f}")

# Min-Max normalization (alternative: scale to [0, 1])
data_min = raw_data.min(axis=0)
data_max = raw_data.max(axis=0)
minmax_normalized = (raw_data - data_min) / (data_max - data_min)

print("\n=== Min-Max Normalized (should be in [0, 1]) ===")
print(f"  Min per feature: {minmax_normalized.min(axis=0)}")
print(f"  Max per feature: {minmax_normalized.max(axis=0)}")
```

---

## 6.2 Image Manipulation

```python
import numpy as np

# Simulate a color image: 3 channels (RGB), 8x8 pixels
np.random.seed(42)
image = np.random.randint(0, 256, size=(3, 8, 8), dtype=np.uint8)
print(f"Image shape: {image.shape}")       # (3, 8, 8) — PyTorch format: (C, H, W)

# --- Channel conversion ---
# PyTorch uses (C, H, W) but many image libraries use (H, W, C)
image_hwc = np.transpose(image, (1, 2, 0))  # (3,8,8) -> (8,8,3)
print(f"HWC format: {image_hwc.shape}")

image_chw = np.transpose(image_hwc, (2, 0, 1))  # (8,8,3) -> (3,8,8)
print(f"CHW format: {image_chw.shape}")

# --- Normalize pixel values to [0, 1] ---
image_float = image.astype(np.float32) / 255.0
print(f"Pixel range: [{image_float.min():.3f}, {image_float.max():.3f}]")

# --- Standard ImageNet normalization ---
imagenet_mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)  # (3, 1, 1)
imagenet_std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)   # (3, 1, 1)
normalized = (image_float - imagenet_mean) / imagenet_std
# Broadcasting: (3,8,8) - (3,1,1) / (3,1,1) -> (3,8,8)
print(f"Normalized shape: {normalized.shape}")
print(f"Normalized range: [{normalized.min():.3f}, {normalized.max():.3f}]")

# --- Batch of images ---
batch = np.random.randn(32, 3, 224, 224).astype(np.float32)
print(f"\nBatch shape: {batch.shape}")     # (32, 3, 224, 224)
# This is the standard input format for PyTorch image models:
# (batch_size, channels, height, width)
```

---

## 6.3 Implementing the Softmax Function

```python
import numpy as np

def softmax(x):
    """
    Compute softmax along the last axis.
    Subtract max for numerical stability (prevents overflow in exp).
    """
    # x can be 1D (single sample) or 2D (batch)
    x_shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Single sample
logits = np.array([2.0, 1.0, 0.1])
probs = softmax(logits)
print(f"Logits:  {logits}")
print(f"Softmax: {probs}")
print(f"Sum:     {probs.sum():.4f}")       # 1.0000
print()

# Batch of samples (2D)
batch_logits = np.array([[2.0, 1.0, 0.1],
                          [0.5, 2.5, 0.3],
                          [1.0, 1.0, 1.0]])
batch_probs = softmax(batch_logits)
print(f"Batch softmax:\n{batch_probs}")
print(f"Row sums: {batch_probs.sum(axis=1)}")  # [1.0, 1.0, 1.0]
print(f"Predicted classes: {batch_probs.argmax(axis=1)}")  # [0, 1, 0 or 1 or 2]
```

---

## 6.4 Computing Accuracy and a Confusion Matrix

```python
import numpy as np

# Simulate model outputs for 100 samples, 5 classes
np.random.seed(42)
num_samples = 100
num_classes = 5

logits = np.random.randn(num_samples, num_classes)
true_labels = np.random.randint(0, num_classes, size=num_samples)

# Step 1: Get predicted classes
predicted_labels = logits.argmax(axis=1)

# Step 2: Compute accuracy
correct = (predicted_labels == true_labels)
accuracy = correct.mean()
print(f"Accuracy: {accuracy:.1%}")

# Step 3: Build a confusion matrix
# confusion[i, j] = number of samples with true label i predicted as j
confusion = np.zeros((num_classes, num_classes), dtype=int)
for true, pred in zip(true_labels, predicted_labels):
    confusion[true, pred] += 1

print(f"\nConfusion Matrix:\n{confusion}")
print(f"\nDiagonal (correct predictions): {np.diag(confusion)}")
print(f"Total correct: {np.trace(confusion)}")  # Sum of diagonal
print(f"Accuracy check: {np.trace(confusion) / num_samples:.1%}")

# Per-class accuracy
for cls in range(num_classes):
    cls_total = confusion[cls].sum()
    cls_correct = confusion[cls, cls]
    if cls_total > 0:
        print(f"  Class {cls}: {cls_correct}/{cls_total} = {cls_correct/cls_total:.1%}")
```

---

## 6.5 NumPy to PyTorch Conversion Cheat Sheet

This is the final reference that bridges your NumPy knowledge to PyTorch. Keep this handy as you transition.

```python
import numpy as np
# import torch  # Uncomment when running with PyTorch

# ============================================================
# CREATION
# ============================================================
# NumPy                          PyTorch
# ----------------------------   ----------------------------
# np.array([1, 2, 3])           torch.tensor([1, 2, 3])
# np.zeros((3, 4))              torch.zeros(3, 4)
# np.ones((3, 4))               torch.ones(3, 4)
# np.full((3, 4), 7)            torch.full((3, 4), 7)
# np.empty((3, 4))              torch.empty(3, 4)
# np.eye(3)                     torch.eye(3)
# np.arange(0, 10, 2)           torch.arange(0, 10, 2)
# np.linspace(0, 1, 5)          torch.linspace(0, 1, 5)
# np.random.randn(3, 4)         torch.randn(3, 4)
# np.random.rand(3, 4)          torch.rand(3, 4)
# np.random.randint(0, 10, (3,)) torch.randint(0, 10, (3,))
# np.random.seed(42)            torch.manual_seed(42)

# ============================================================
# PROPERTIES
# ============================================================
# arr.shape                     tensor.shape
# arr.ndim                      tensor.ndim
# arr.dtype                     tensor.dtype
# arr.size                      tensor.numel()
# arr.T                         tensor.T

# ============================================================
# OPERATIONS
# ============================================================
# a + b                         a + b          (identical)
# a * b                         a * b          (identical, element-wise)
# a @ b                         a @ b          (identical, matrix multiply)
# np.dot(a, b)                  torch.matmul(a, b)
# np.sum(a, axis=0)             a.sum(dim=0)         # axis -> dim !
# np.mean(a, axis=1)            a.mean(dim=1)
# np.max(a, axis=0)             a.max(dim=0)
# np.argmax(a, axis=1)          a.argmax(dim=1)
# np.exp(a)                     torch.exp(a)
# np.log(a)                     torch.log(a)
# np.sqrt(a)                    torch.sqrt(a)
# np.clip(a, 0, 1)              torch.clamp(a, 0, 1)   # clip -> clamp !
# np.abs(a)                     torch.abs(a)
# np.where(cond, a, b)          torch.where(cond, a, b)

# ============================================================
# RESHAPING
# ============================================================
# arr.reshape(3, 4)             tensor.view(3, 4) or tensor.reshape(3, 4)
# arr.flatten()                 tensor.flatten()
# np.expand_dims(arr, 0)        tensor.unsqueeze(0)
# np.squeeze(arr)               tensor.squeeze()
# np.transpose(arr, (2,0,1))    tensor.permute(2, 0, 1)

# ============================================================
# COMBINING
# ============================================================
# np.concatenate([a,b], axis=0)  torch.cat([a,b], dim=0)
# np.stack([a, b], axis=0)       torch.stack([a, b], dim=0)

# ============================================================
# CONVERSION
# ============================================================
# torch.from_numpy(np_array)    # NumPy -> PyTorch (shares memory!)
# tensor.numpy()                # PyTorch -> NumPy (CPU only, shares memory)
# tensor.detach().cpu().numpy() # Safe conversion from any device

# ============================================================
# KEY NAMING DIFFERENCES
# ============================================================
# NumPy uses 'axis'             PyTorch uses 'dim'
# np.clip                       torch.clamp
# np.concatenate                torch.cat
# arr.size (total elements)     tensor.numel()
# arr.astype(np.float32)        tensor.to(torch.float32) or tensor.float()
```

---

*End of NumPy Guide. You now have the complete NumPy foundation that maps directly to PyTorch's tensor API. Every operation you learned here will transfer with minimal syntax changes.*
