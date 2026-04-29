# Mathematics for Deep Learning — Just Enough to Be Dangerous
## Every Concept You Need, Explained with Intuition, Examples, and Python Code

---

## Why This Guide Exists

Deep learning rests on three mathematical pillars: linear algebra, calculus, and probability/statistics. You do not need a degree in any of these to build and train neural networks — PyTorch handles the heavy computation for you. But you DO need conceptual understanding to debug problems, interpret results, choose architectures, and read documentation without feeling lost.

This guide teaches you the exact subset of mathematics that appears in real PyTorch code. Every concept comes with a plain English explanation (what it is), geometric intuition (how to picture it), a Python/NumPy code example (how to compute it), and a note on where it shows up in deep learning (why it matters). No proofs, no unnecessary formalism — just the understanding you need to be effective.

---

# PART 1: LINEAR ALGEBRA — THE LANGUAGE OF NEURAL NETWORKS

Linear algebra is the branch of mathematics that deals with vectors, matrices, and the operations on them. If deep learning had a native language, it would be linear algebra. Every neural network layer, every batch of data, every weight update — they are all expressed as linear algebra operations on tensors.

---

## 1.1 Scalars — Single Numbers

A **scalar** is a single number. That is it. It could be an integer like 42 or a float like 3.14. Scalars are 0-dimensional — they have no direction, no axes, no shape. They are just a magnitude.

In deep learning, scalars appear as the loss value (a single number measuring how wrong your model is), the learning rate (a single number controlling step size), individual weights and biases, and accuracy percentages.

```python
import numpy as np

# Scalars in Python are just regular numbers
learning_rate = 0.001
loss = 2.3456
temperature = 98.6

# In NumPy, a scalar can also be a 0-dimensional array
scalar_array = np.array(42)
print(f"Value: {scalar_array}")
print(f"Shape: {scalar_array.shape}")     # () — empty tuple means 0 dimensions
print(f"Dimensions: {scalar_array.ndim}")  # 0

# Scalar operations: the familiar arithmetic
print(f"Addition: {3 + 5}")               # 8
print(f"Multiplication: {3 * 5}")         # 15
print(f"Power: {2 ** 10}")                # 1024
```

---

## 1.2 Vectors — Ordered Lists of Numbers

A **vector** is an ordered list of numbers. Each number in the vector is called a **component** or **element**. The number of elements is called the **dimension** or **length** of the vector. A vector with 3 elements is a 3-dimensional vector.

### 1.2.1 What Vectors Represent

Think of a vector as a point in space, or equivalently, as an arrow from the origin to that point. A 2D vector like [3, 4] is a point in a 2D plane (3 units right, 4 units up). A 3D vector like [1, 2, 3] is a point in 3D space.

In deep learning, vectors represent data. A single patient with 5 health measurements (height, weight, blood pressure, heart rate, cholesterol) is a 5-dimensional vector like [170, 75, 120, 72, 200]. Each dimension corresponds to a specific feature. A word in a language model is represented as a vector of hundreds of numbers called an **embedding** — each dimension captures some aspect of the word's meaning. The output of a classification model is a vector of scores, one per class.

### 1.2.2 Vector Operations

```python
import numpy as np

# Creating vectors
v1 = np.array([1.0, 2.0, 3.0])
v2 = np.array([4.0, 5.0, 6.0])

# --- Vector Addition ---
# Add corresponding elements. Both vectors must have the same length.
# Geometrically: place the tail of v2 at the tip of v1.
v_sum = v1 + v2
print(f"v1 + v2 = {v_sum}")               # [5. 7. 9.]

# --- Scalar Multiplication ---
# Multiply every element by the same number.
# Geometrically: stretches or shrinks the arrow.
v_scaled = 3 * v1
print(f"3 * v1 = {v_scaled}")             # [3. 6. 9.]

# Multiplying by -1 reverses the direction:
v_reversed = -1 * v1
print(f"-1 * v1 = {v_reversed}")          # [-1. -2. -3.]

# --- Element-wise Multiplication (Hadamard Product) ---
# Multiply corresponding elements. NOT the dot product.
v_elementwise = v1 * v2
print(f"v1 * v2 (element-wise) = {v_elementwise}")  # [4. 10. 18.]

# --- Vector Length (Magnitude / Norm) ---
# The "length" of the arrow. Computed using the Pythagorean theorem
# generalized to N dimensions: ||v|| = sqrt(v1² + v2² + ... + vN²)
# This is called the L2 norm or Euclidean norm.
magnitude = np.linalg.norm(v1)
print(f"||v1|| = {magnitude:.4f}")         # 3.7417 = sqrt(1² + 2² + 3²) = sqrt(14)

# Manually:
manual_magnitude = np.sqrt(np.sum(v1 ** 2))
print(f"Manual: {manual_magnitude:.4f}")   # Same: 3.7417
```

### 1.2.3 The Dot Product — The Most Important Operation

The **dot product** (also called the inner product or scalar product) takes two vectors of the same length and produces a single number (a scalar). You compute it by multiplying corresponding elements and then summing the results.

For vectors a = [a1, a2, a3] and b = [b1, b2, b3], the dot product is: a·b = a1×b1 + a2×b2 + a3×b3.

The dot product has a deep geometric meaning: it measures how much two vectors point in the same direction. If two vectors are perfectly aligned (pointing the same way), their dot product is large and positive. If they are perpendicular (at 90°), their dot product is exactly 0. If they point in opposite directions, their dot product is large and negative.

This geometric interpretation is why the dot product is so fundamental to deep learning. A neuron in a neural network computes the dot product of its weights with its input — it is literally measuring "how similar is this input to what I am looking for?" If the input aligns with the weights, the output is large (strong activation). If the input is unrelated, the output is near zero.

```python
import numpy as np

a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])

# --- Computing the dot product ---
dot_product = np.dot(a, b)
print(f"a · b = {dot_product}")            # 32.0 = 1*4 + 2*5 + 3*6

# Alternative: use the @ operator
dot_product_alt = a @ b
print(f"a @ b = {dot_product_alt}")        # 32.0 (same)

# Manual computation:
manual = sum(ai * bi for ai, bi in zip(a, b))
print(f"Manual: {manual}")                 # 32.0

# --- Geometric interpretation: similarity ---
# Cosine similarity = dot product / (||a|| * ||b||)
# Ranges from -1 (opposite) to 0 (perpendicular) to 1 (identical direction)

cos_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
print(f"Cosine similarity: {cos_sim:.4f}") # 0.9746 — very similar directions

# Perpendicular vectors have dot product = 0:
v_right = np.array([1.0, 0.0])
v_up = np.array([0.0, 1.0])
print(f"Perpendicular dot: {np.dot(v_right, v_up)}")  # 0.0

# --- THE NEURON CONNECTION ---
# A single neuron does: output = dot(weights, input) + bias
# This is EXACTLY a dot product followed by adding a number.
weights = np.array([0.5, -0.3, 0.8])
input_data = np.array([1.0, 2.0, 3.0])
bias = 0.1

neuron_output = np.dot(weights, input_data) + bias
print(f"Neuron output: {neuron_output}")   # 0.5*1 + (-0.3)*2 + 0.8*3 + 0.1 = 2.4
# The neuron is computing: "how much does this input match my weights?"
```

---

## 1.3 Matrices — 2D Grids of Numbers

A **matrix** is a 2D rectangular grid of numbers organized into rows and columns. A matrix with m rows and n columns is called an "m by n" matrix, written as m×n. The element at row i and column j is written as A[i, j] or Aᵢⱼ.

### 1.3.1 What Matrices Represent

In deep learning, matrices represent three critical things.

**Batches of data**: If each data sample is a vector of n features, and you have m samples, you stack them into an m×n matrix. Row i is sample i, and column j is feature j. A batch of 32 images with 784 pixels each is a 32×784 matrix.

**Weight matrices**: The learnable parameters of a fully connected layer are stored in a matrix. If a layer takes n inputs and produces p outputs, its weight matrix has shape p×n. This single matrix encodes all the connections between the input neurons and the output neurons.

**Transformations**: Multiplying a vector by a matrix transforms it — rotates it, scales it, projects it, or some combination. A neural network is essentially a sequence of matrix transformations (with nonlinear activation functions between them).

```python
import numpy as np

# Creating matrices
A = np.array([[1, 2, 3],
              [4, 5, 6]])

print(f"Matrix A:\n{A}")
print(f"Shape: {A.shape}")                # (2, 3) — 2 rows, 3 columns
print(f"Element at row 0, col 2: {A[0, 2]}")  # 3
print(f"Entire row 1: {A[1]}")            # [4, 5, 6]
print(f"Entire column 0: {A[:, 0]}")      # [1, 4]

# --- Special Matrices ---

# Identity matrix: 1s on the diagonal, 0s everywhere else.
# Multiplying by the identity matrix leaves a vector/matrix unchanged.
# Think of it as "multiplying by 1" for matrices.
I = np.eye(3)
print(f"Identity matrix (3x3):\n{I}")
# [[1. 0. 0.]
#  [0. 1. 0.]
#  [0. 0. 1.]]

# Zero matrix: all zeros. Used for initialization.
Z = np.zeros((2, 3))

# Diagonal matrix: nonzero values only on the diagonal.
D = np.diag([2, 3, 4])
print(f"Diagonal matrix:\n{D}")
# [[2 0 0]
#  [0 3 0]
#  [0 0 4]]
```

### 1.3.2 Matrix Transpose

The **transpose** of a matrix flips it across its diagonal — rows become columns and columns become rows. If A has shape m×n, then A transposed (written Aᵀ) has shape n×m.

The transpose shows up constantly in deep learning. The weight matrix of a linear layer is stored as [output_size, input_size], but matrix multiplication requires it to be [input_size, output_size], so you transpose it. The formula for a fully connected layer is: output = input @ W.T + bias.

```python
import numpy as np

A = np.array([[1, 2, 3],
              [4, 5, 6]])
print(f"A shape: {A.shape}")              # (2, 3)
print(f"A:\n{A}")

A_T = A.T                                 # Transpose
print(f"A.T shape: {A_T.shape}")          # (3, 2)
print(f"A.T:\n{A_T}")
# [[1 4]
#  [2 5]
#  [3 6]]
# Row 0 of A [1, 2, 3] became column 0 of A.T

# Transpose of a vector:
v = np.array([1, 2, 3])                   # Shape: (3,) — a 1D array
# In NumPy, transposing a 1D array does nothing (still 1D).
# To get a column vector, reshape:
v_col = v.reshape(-1, 1)                  # Shape: (3, 1)
v_row = v.reshape(1, -1)                  # Shape: (1, 3)
print(f"Column vector:\n{v_col}")
print(f"Row vector:\n{v_row}")
```

### 1.3.3 Matrix Multiplication — The Core of Deep Learning

Matrix multiplication is the operation that makes neural networks work. It is NOT element-wise multiplication (that is a completely different operation). Matrix multiplication combines rows of the first matrix with columns of the second matrix using dot products.

**The Rule**: To multiply matrix A (shape m×n) by matrix B (shape n×p), the inner dimensions must match (both n). The result C has shape m×p. Each element C[i, j] is the dot product of row i of A and column j of B.

**Intuition**: Think of matrix multiplication as applying many dot products at once. If A contains 32 data samples (rows) and B contains the weights to transform each sample, then A @ B computes all 32 transformations simultaneously.

```python
import numpy as np

# A is 2x3, B is 3x2 -> Result is 2x2
A = np.array([[1, 2, 3],
              [4, 5, 6]])     # Shape: (2, 3)

B = np.array([[7, 8],
              [9, 10],
              [11, 12]])      # Shape: (3, 2)

C = A @ B                    # Matrix multiplication
print(f"A (2x3) @ B (3x2) = C (2x2):\n{C}")
# [[58  64]
#  [139 154]]

# How C[0, 0] = 58 is computed:
# Dot product of row 0 of A with column 0 of B:
# 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
row0_A = A[0]          # [1, 2, 3]
col0_B = B[:, 0]       # [7, 9, 11]
print(f"Manual C[0,0] = {np.dot(row0_A, col0_B)}")  # 58

# --- WHY THIS IS THE CORE OF DEEP LEARNING ---
# A single fully-connected layer does: output = input @ weights.T + bias

# 4 patients, each with 3 measurements (features)
inputs = np.array([[170, 75, 120],     # Patient 1
                    [165, 60, 110],     # Patient 2
                    [180, 90, 130],     # Patient 3
                    [155, 50, 100]])    # Patient 4
# Shape: (4, 3) — 4 samples, 3 features

# Layer weights: transform 3 features into 2 outputs (e.g., risk scores)
weights = np.array([[0.1, -0.2, 0.05],  # Output neuron 1's weights
                     [0.3, 0.1, -0.1]])  # Output neuron 2's weights
# Shape: (2, 3) — 2 outputs, 3 inputs

bias = np.array([0.5, -0.3])            # One bias per output neuron

# Forward pass:
# inputs (4,3) @ weights.T (3,2) + bias (2,) = output (4,2)
output = inputs @ weights.T + bias
print(f"\nLayer output (4 patients, 2 risk scores):\n{output}")
# Each row is one patient's two risk scores.
# All 4 patients processed simultaneously via matrix multiplication.
```

### 1.3.4 Why Inner Dimensions Must Match

The requirement that inner dimensions match is not an arbitrary rule — it reflects what the operation means. When you multiply A (m×n) by B (n×p), each dot product involves a row of A (length n) and a column of B (length n). The dot product requires both vectors to have the same length. If the inner dimensions do not match, the dot products are impossible.

This is the most common error in neural network code: shape mismatches. If your linear layer expects 784 input features but you feed it a tensor with 256 features, you get a runtime error because the inner dimensions (784 vs 256) do not match.

```python
import numpy as np

# This works: (2,3) @ (3,4) -> inner dims both 3
A = np.random.randn(2, 3)
B = np.random.randn(3, 4)
C = A @ B                    # Shape: (2, 4) — works!

# This FAILS: (2,3) @ (5,4) -> inner dims 3 vs 5
A = np.random.randn(2, 3)
B = np.random.randn(5, 4)
try:
    C = A @ B
except ValueError as e:
    print(f"Shape mismatch error: {e}")
    # "matmul: Input operand 1 has a mismatch in its core dimension 0,
    #  with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 5 is different from 3)"
```

### 1.3.5 Element-wise Operations on Matrices

When you use `+`, `-`, `*`, or `/` between two matrices of the same shape, the operation applies to each corresponding pair of elements independently. This is completely different from matrix multiplication.

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(f"A * B (element-wise):\n{A * B}")
# [[ 5 12]
#  [21 32]]
# 1*5=5, 2*6=12, 3*7=21, 4*8=32

print(f"\nA @ B (matrix multiply):\n{A @ B}")
# [[19 22]
#  [43 50]]
# Completely different result! Different operation!

# THE CRITICAL DISTINCTION FOR PYTORCH:
# A * B -> element-wise (Hadamard product)
# A @ B -> matrix multiplication (the neural network operation)
```

---

## 1.4 Norms — Measuring Size

A **norm** is a function that measures the "size" or "length" of a vector or matrix. Different norms measure size differently, and each has specific uses in deep learning.

### 1.4.1 L1 Norm (Manhattan Distance)

The L1 norm is the sum of the absolute values of all elements. It is called "Manhattan distance" because it measures distance along grid lines (like walking city blocks in Manhattan — you cannot walk diagonally).

In deep learning, L1 regularization (adding the L1 norm of weights to the loss) encourages **sparsity** — it pushes many weights exactly to zero, effectively removing connections and simplifying the model.

```python
import numpy as np

v = np.array([3, -4, 2])
l1_norm = np.sum(np.abs(v))               # |3| + |-4| + |2| = 3 + 4 + 2 = 9
print(f"L1 norm: {l1_norm}")              # 9

# Using NumPy's built-in:
print(f"L1 norm: {np.linalg.norm(v, ord=1)}")  # 9.0
```

### 1.4.2 L2 Norm (Euclidean Distance)

The L2 norm is the square root of the sum of squared elements. It is the "straight line" distance from the origin to the point represented by the vector. This is the most common norm in deep learning.

L2 regularization (also called weight decay) adds the L2 norm of weights to the loss. This discourages any single weight from becoming too large, keeping the model smooth and well-behaved.

```python
import numpy as np

v = np.array([3, 4])
l2_norm = np.sqrt(np.sum(v ** 2))         # sqrt(9 + 16) = sqrt(25) = 5
print(f"L2 norm: {l2_norm}")              # 5.0

# The classic 3-4-5 right triangle!
# Using NumPy:
print(f"L2 norm: {np.linalg.norm(v)}")    # 5.0 (L2 is the default)

# Normalizing a vector (making its length = 1):
v_normalized = v / np.linalg.norm(v)
print(f"Normalized: {v_normalized}")       # [0.6, 0.8]
print(f"Length of normalized: {np.linalg.norm(v_normalized):.4f}")  # 1.0000
```

### 1.4.3 Unit Vectors and Normalization

A **unit vector** is a vector with a length (L2 norm) of exactly 1. You create one by dividing a vector by its norm. This process is called **normalization** (specifically, L2 normalization).

Normalization is important because it lets you compare directions independent of magnitude. Cosine similarity between two unit vectors is simply their dot product, which is very fast to compute. Word embeddings are often normalized so that similar words have high dot products.

```python
import numpy as np

v = np.array([3.0, 4.0, 0.0])
v_unit = v / np.linalg.norm(v)            # Divide by length -> unit vector
print(f"Unit vector: {v_unit}")           # [0.6, 0.8, 0.0]
print(f"Length: {np.linalg.norm(v_unit):.4f}")  # 1.0000

# Cosine similarity between two unit vectors is just their dot product:
a = np.array([1.0, 0.0])  # Already a unit vector (points right)
b = np.array([0.707, 0.707])  # Approximately a unit vector (points 45°)
cos_sim = np.dot(a, b)
print(f"Cosine similarity: {cos_sim:.4f}")  # ~0.707 (45° angle)
```

---

## 1.5 Linear Transformations — What Matrices DO

A matrix is not just a table of numbers — it represents a **transformation**. When you multiply a vector by a matrix, you transform it into a new vector. Different matrices produce different transformations: rotations, reflections, scaling, projections, and combinations of these.

This is exactly what a neural network layer does. The weight matrix defines a transformation. The input vector goes in, gets transformed, and comes out as a new vector in a (possibly different) space. Training a neural network means finding the right transformations (weight matrices) so that the final output matches the desired answer.

```python
import numpy as np

# --- Scaling ---
# A diagonal matrix scales each axis independently.
scale_matrix = np.array([[2, 0],
                          [0, 3]])
point = np.array([1, 1])
scaled = scale_matrix @ point
print(f"Scaling [1,1] by [2x, 3x]: {scaled}")  # [2, 3]

# --- Rotation ---
# A rotation matrix rotates points around the origin.
# For angle θ: [[cos θ, -sin θ], [sin θ, cos θ]]
import math
theta = math.radians(90)  # 90 degrees
rotation = np.array([[math.cos(theta), -math.sin(theta)],
                      [math.sin(theta), math.cos(theta)]])
point = np.array([1.0, 0.0])
rotated = rotation @ point
print(f"Rotating [1,0] by 90°: {rotated}")  # [0, 1] (approximately)

# --- Projection (dimensionality reduction) ---
# A non-square matrix can change dimensions.
# This is what a neural network layer does: project from one space to another.
projection = np.array([[1, 0, 0],
                        [0, 1, 0]])  # Shape: (2, 3) — projects 3D to 2D
point_3d = np.array([3, 4, 5])
point_2d = projection @ point_3d
print(f"Projecting 3D->2D: {point_3d} -> {point_2d}")  # [3, 4] — z is dropped

# A NEURAL NETWORK LAYER IS A LEARNED PROJECTION:
# nn.Linear(784, 256) learns a 256×784 matrix that projects
# 784-dimensional input into 256-dimensional space.
```

---

## 1.6 Eigenvalues and Eigenvectors (Brief Intuition)

An **eigenvector** of a matrix is a special vector that, when the matrix is applied to it, only gets scaled (stretched or shrunk) but not rotated. The **eigenvalue** is the scaling factor. If Av = λv, then v is an eigenvector and λ is the corresponding eigenvalue.

You do not need to compute eigenvalues by hand for deep learning, but understanding the concept helps with techniques like Principal Component Analysis (PCA) for dimensionality reduction, understanding why certain neural networks are unstable (exploding or vanishing gradients relate to eigenvalues of weight matrices), and batch normalization theory.

```python
import numpy as np

A = np.array([[2, 1],
              [1, 2]])

eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")       # [3. 1.]
print(f"Eigenvectors:\n{eigenvectors}")

# Verify: A @ v should equal eigenvalue * v
v = eigenvectors[:, 0]                     # First eigenvector
lam = eigenvalues[0]                       # First eigenvalue (3.0)
print(f"\nA @ v     = {A @ v}")
print(f"lambda * v = {lam * v}")           # Should be the same
```

---

# PART 2: CALCULUS — HOW NEURAL NETWORKS LEARN

Calculus is the mathematics of change. While linear algebra tells you how to compute the output of a neural network, calculus tells you how to improve it. Specifically, calculus gives you **derivatives** — the mathematical tool that answers the question: "If I nudge this weight slightly, how much does the loss change?"

The good news is that PyTorch's Autograd engine computes all derivatives automatically. You will never do calculus by hand. But understanding what derivatives mean and how the chain rule works will make training behavior, learning rates, and gradient-based debugging intuitive.

---

## 2.1 Derivatives — The Slope of Change

A **derivative** measures how fast a function's output changes when you change its input. If you have a function y = f(x), the derivative dy/dx tells you: "For a tiny increase in x, how much does y change?"

### 2.1.1 Geometric Intuition

The derivative at a point is the **slope of the tangent line** at that point. If the function is going uphill (increasing), the derivative is positive. If the function is going downhill (decreasing), the derivative is negative. If the function is at a peak or valley (a local maximum or minimum), the derivative is zero.

This is why derivatives are the key to optimization. The loss function measures how wrong your model is. You want to find the weights that minimize the loss. The derivative tells you which direction to move (positive or negative) and how steeply the loss is changing. You then step in the direction that decreases the loss.

### 2.1.2 Common Derivatives You Will Encounter

You do not need to memorize derivative rules, but recognizing the most common ones helps when reading papers and documentation.

```python
import numpy as np
import matplotlib
# These are the mathematical functions and their derivatives.
# f(x)              f'(x) (derivative)
# -----             ---------------------
# x²                2x                    (power rule)
# x³                3x²                   (power rule)
# xⁿ                n * x^(n-1)           (general power rule)
# e^x               e^x                   (exponential — its own derivative!)
# ln(x)             1/x                   (natural log)
# sin(x)            cos(x)
# constant (e.g. 5) 0                     (constants don't change)

# Let's compute a derivative numerically (how a computer approximates it):
def f(x):
    return x ** 2                          # f(x) = x²

def numerical_derivative(f, x, h=1e-7):
    """
    Approximate the derivative using the 'finite difference' method.
    df/dx ≈ (f(x+h) - f(x-h)) / (2h)
    """
    return (f(x + h) - f(x - h)) / (2 * h)

x = 3.0
approx_derivative = numerical_derivative(f, x)
exact_derivative = 2 * x                  # We know d(x²)/dx = 2x

print(f"f(x) = x² at x=3:")
print(f"  Numerical derivative: {approx_derivative:.6f}")
print(f"  Exact derivative:     {exact_derivative:.6f}")
# Both should be ~6.0 (2 * 3 = 6)
# At x=3, the slope of x² is 6 — meaning if x increases by 0.01, y increases by ~0.06
```

### 2.1.3 What "Gradient" Means

When a function has multiple inputs (like a neural network with thousands of weights), the derivative with respect to each input is called a **partial derivative**. The collection of all partial derivatives is called the **gradient**. The gradient is a vector that points in the direction of steepest increase of the function.

For a loss function L that depends on weights w1, w2, ..., wN, the gradient is:
∇L = [∂L/∂w1, ∂L/∂w2, ..., ∂L/∂wN]

To minimize the loss, you move in the opposite direction of the gradient (because the gradient points uphill, and you want to go downhill). This is called **gradient descent**.

```python
import numpy as np

# Simple example: f(x, y) = x² + y²
# Partial derivatives: ∂f/∂x = 2x, ∂f/∂y = 2y
# Gradient at (3, 4): ∇f = [2*3, 2*4] = [6, 8]

def f(x, y):
    return x**2 + y**2

def gradient_f(x, y):
    """The gradient of f(x, y) = x² + y²"""
    df_dx = 2 * x                         # Partial derivative with respect to x
    df_dy = 2 * y                         # Partial derivative with respect to y
    return np.array([df_dx, df_dy])

point = np.array([3.0, 4.0])
grad = gradient_f(point[0], point[1])
print(f"Gradient at (3, 4): {grad}")       # [6. 8.]
print(f"Direction: points toward steepest INCREASE of f")
print(f"To MINIMIZE f, move in direction: {-grad}")  # [-6. -8.]

# --- GRADIENT DESCENT: iteratively move downhill ---
learning_rate = 0.1
position = np.array([3.0, 4.0])

print("\nGradient Descent Steps:")
for step in range(10):
    grad = gradient_f(position[0], position[1])
    position = position - learning_rate * grad   # Move opposite to gradient
    loss = f(position[0], position[1])
    if step % 2 == 0:
        print(f"  Step {step}: position={position}, loss={loss:.4f}")
# Watch the loss decrease toward 0 and the position approach [0, 0]!
```

---

## 2.2 The Chain Rule — Derivatives Through Layers

The **chain rule** is the mathematical rule for computing the derivative of a composite function — a function made by chaining other functions together. If y = f(g(x)), then dy/dx = f'(g(x)) × g'(x). In words: "the derivative of the outer function evaluated at the inner result, times the derivative of the inner function."

### 2.2.1 Why the Chain Rule Matters for Deep Learning

A neural network is a chain of functions. The input goes through layer 1, then layer 2, then layer 3, and so on. The loss function is at the end. To update the weights of layer 1, you need to know how the loss changes when you change those weights. But the loss is many layers away! The chain rule lets you "chain" the derivatives through all the intermediate layers to get the answer.

This process of computing gradients from the output back to the input, layer by layer, is called **backpropagation**. Backpropagation is just the chain rule applied systematically through the network.

```python
import numpy as np

# Example: y = (3x + 2)²
# This is a composite function: outer = u², inner = u = 3x + 2
# Chain rule: dy/dx = d(u²)/du * du/dx = 2u * 3 = 2(3x+2) * 3 = 6(3x+2)

def inner(x):
    return 3 * x + 2

def outer(u):
    return u ** 2

def composed(x):
    return outer(inner(x))

x = 1.0
# Forward pass (just like a neural network forward pass):
u = inner(x)                              # u = 3*1 + 2 = 5
y = outer(u)                              # y = 5² = 25

# Backward pass (chain rule — just like backpropagation):
dy_du = 2 * u                             # Derivative of outer: d(u²)/du = 2u = 10
du_dx = 3                                 # Derivative of inner: d(3x+2)/dx = 3
dy_dx = dy_du * du_dx                     # Chain rule: multiply them = 30

print(f"x = {x}")
print(f"u = inner(x) = {u}")
print(f"y = outer(u) = {y}")
print(f"dy/dx = dy/du * du/dx = {dy_du} * {du_dx} = {dy_dx}")

# Verify numerically:
h = 1e-7
numerical = (composed(x + h) - composed(x - h)) / (2 * h)
print(f"Numerical verification: {numerical:.6f}")  # ~30.0

# --- A 3-LAYER CHAIN (like a 3-layer neural network) ---
# y = sin(exp(x²))
# Layer 1: a = x²       -> da/dx = 2x
# Layer 2: b = exp(a)   -> db/da = exp(a)
# Layer 3: y = sin(b)   -> dy/db = cos(b)
# Chain rule: dy/dx = dy/db * db/da * da/dx = cos(b) * exp(a) * 2x

x = 0.5
a = x ** 2                               # 0.25
b = np.exp(a)                             # ~1.284
y = np.sin(b)                             # ~0.961

dy_db = np.cos(b)                         # ~0.276
db_da = np.exp(a)                         # ~1.284
da_dx = 2 * x                            # 1.0

dy_dx = dy_db * db_da * da_dx            # ~0.354
print(f"\n3-layer chain rule: dy/dx = {dy_dx:.6f}")

# This is EXACTLY what PyTorch's autograd does, but for thousands of parameters
# and millions of operations. It records every operation during the forward pass,
# then applies the chain rule in reverse during .backward().
```

---

## 2.3 Partial Derivatives — One Variable at a Time

When a function has multiple inputs, a **partial derivative** with respect to one input measures how the output changes when you nudge ONLY that one input, keeping all others fixed.

For a neural network loss function that depends on thousands of weights, you need the partial derivative with respect to each weight individually. Together, these form the gradient vector.

```python
import numpy as np

# f(x, y) = x²y + 3xy² - 5
# ∂f/∂x = 2xy + 3y²     (treat y as a constant, differentiate with respect to x)
# ∂f/∂y = x² + 6xy      (treat x as a constant, differentiate with respect to y)

def f(x, y):
    return x**2 * y + 3 * x * y**2 - 5

# At point (2, 3):
x, y = 2.0, 3.0
print(f"f({x}, {y}) = {f(x, y)}")         # 4*3 + 3*2*9 - 5 = 12 + 54 - 5 = 61

# Partial derivative with respect to x (nudge x, hold y):
df_dx = 2*x*y + 3*y**2
print(f"∂f/∂x at (2,3) = {df_dx}")        # 2*2*3 + 3*9 = 12 + 27 = 39

# Partial derivative with respect to y (nudge y, hold x):
df_dy = x**2 + 6*x*y
print(f"∂f/∂y at (2,3) = {df_dy}")        # 4 + 36 = 40

# Gradient = [∂f/∂x, ∂f/∂y] = [39, 40]
gradient = np.array([df_dx, df_dy])
print(f"Gradient: {gradient}")

# Numerical verification:
h = 1e-7
num_df_dx = (f(x+h, y) - f(x-h, y)) / (2*h)
num_df_dy = (f(x, y+h) - f(x, y-h)) / (2*h)
print(f"Numerical gradient: [{num_df_dx:.4f}, {num_df_dy:.4f}]")
```

---

## 2.4 Gradient Descent — The Optimization Algorithm

**Gradient descent** is the algorithm that neural networks use to learn. It iteratively adjusts weights to minimize the loss function by taking steps in the direction opposite to the gradient.

The update rule is: w_new = w_old - learning_rate × gradient

The **learning rate** controls how big each step is. Too large and you overshoot the minimum (the loss oscillates or explodes). Too small and convergence is painfully slow. Finding the right learning rate is one of the most important hyperparameter decisions in deep learning.

```python
import numpy as np

# Minimize f(w) = (w - 3)² + 1
# The minimum is clearly at w = 3, where f(3) = 1.
# Derivative: f'(w) = 2(w - 3)

def f(w):
    return (w - 3)**2 + 1

def df(w):
    return 2 * (w - 3)

# Start far from the minimum
w = 10.0
learning_rate = 0.1

print("=== Gradient Descent ===")
print(f"Target: w=3.0, f(w)=1.0")
print(f"Starting: w={w}, f(w)={f(w)}")
print()

for epoch in range(20):
    gradient = df(w)
    w = w - learning_rate * gradient       # THE gradient descent update
    if epoch % 4 == 0:
        print(f"Epoch {epoch:2d}: w={w:.4f}, f(w)={f(w):.4f}, gradient={gradient:.4f}")

print(f"\nFinal: w={w:.6f} (target: 3.0)")
print(f"Final: f(w)={f(w):.6f} (target: 1.0)")
```

### 2.4.1 Variants of Gradient Descent

**Batch Gradient Descent** computes the gradient using the entire dataset. Accurate but slow for large datasets.

**Stochastic Gradient Descent (SGD)** computes the gradient using a single random sample. Fast but noisy (the gradient estimate is very rough).

**Mini-batch Gradient Descent** is the standard approach: compute the gradient using a small batch (e.g., 32 samples). This balances accuracy and speed, and the noise actually helps escape local minima. When people say "SGD" in deep learning, they usually mean mini-batch gradient descent.

**Adam (Adaptive Moment Estimation)** adapts the learning rate for each parameter based on the history of gradients. It is the most popular optimizer because it works well out of the box for most problems.

---

## 2.5 Key Functions and Their Derivatives

These specific functions appear throughout deep learning. Knowing their shapes and derivatives builds intuition for model behavior.

### 2.5.1 Sigmoid Function

The sigmoid function squashes any real number into the range (0, 1). It is shaped like an S-curve. It was historically used as an activation function (turning a neuron's raw output into something between 0 and 1), and is still used in the output layer for binary classification (interpreting the output as a probability).

σ(x) = 1 / (1 + e^(-x))

Its derivative is: σ'(x) = σ(x) × (1 - σ(x))

A notable property is that the derivative is maximum at x=0 (where σ = 0.5) and approaches 0 for very large or very small x. This causes the **vanishing gradient problem**: for extreme inputs, the gradient nearly vanishes, and learning stalls. This is one reason ReLU replaced sigmoid as the default activation.

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

x = np.linspace(-6, 6, 13)
print("x       | sigmoid(x) | sigmoid'(x)")
print("--------|------------|------------")
for xi in x:
    print(f"{xi:7.1f} | {sigmoid(xi):10.4f} | {sigmoid_derivative(xi):10.4f}")

# Notice: sigmoid(0) = 0.5, sigmoid'(0) = 0.25 (maximum derivative)
# sigmoid(±6) ≈ 0 or 1, sigmoid'(±6) ≈ 0 (vanishing gradient!)
```

### 2.5.2 ReLU (Rectified Linear Unit)

ReLU is the most widely used activation function. It is dead simple: ReLU(x) = max(0, x). If x is positive, it passes through unchanged. If x is negative, it becomes zero.

Its derivative is: 1 if x > 0, 0 if x < 0 (undefined at exactly 0, but set to 0 in practice).

ReLU is popular because it is fast to compute, does not have the vanishing gradient problem for positive values, and empirically works very well.

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

x = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
print(f"x:        {x}")
print(f"ReLU(x):  {relu(x)}")
print(f"ReLU'(x): {relu_derivative(x)}")
# ReLU(x):  [0. 0. 0. 0. 1. 2. 3.]
# ReLU'(x): [0. 0. 0. 0. 1. 1. 1.]
```

### 2.5.3 Softmax Function

Softmax converts a vector of raw scores (called **logits**) into a probability distribution — a vector of positive numbers that sum to 1. Each output can be interpreted as the model's confidence that the input belongs to that class. This is the standard output function for multi-class classification.

softmax(xᵢ) = e^(xᵢ) / Σⱼ e^(xⱼ)

```python
import numpy as np

def softmax(x):
    # Subtract max for numerical stability (prevents overflow in exp)
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

logits = np.array([2.0, 1.0, 0.1])        # Raw model outputs
probs = softmax(logits)

print(f"Logits:        {logits}")
print(f"Probabilities: {probs}")
print(f"Sum:           {probs.sum():.4f}")  # 1.0000 (they form a distribution)
print(f"Predicted class: {np.argmax(probs)}")  # 0 (highest probability)

# The class with the highest logit gets the highest probability,
# but softmax also considers the relative differences between logits.
```

---

# PART 3: PROBABILITY AND STATISTICS — UNDERSTANDING DATA AND UNCERTAINTY

Probability and statistics help you understand your data, evaluate your model, and interpret its outputs. Every time a model outputs a probability, every time you compute accuracy on a test set, every time you look at a loss curve — you are using statistical concepts.

---

## 3.1 Basic Statistics — Describing Data

### 3.1.1 Mean (Average)

The **mean** is the sum of all values divided by the count. It tells you the "center" of your data. In deep learning, you compute the mean of losses across a batch, the mean accuracy across epochs, and the mean of features for normalization.

```python
import numpy as np

values = np.array([10, 20, 30, 40, 50])
mean = np.mean(values)                    # (10+20+30+40+50) / 5 = 30
print(f"Mean: {mean}")                    # 30.0

# Per-feature mean for normalization (very common):
data = np.array([[170, 75, 120],          # 3 patients, 3 features each
                  [165, 60, 110],
                  [180, 90, 130]])
feature_means = data.mean(axis=0)         # Mean of each column
print(f"Feature means: {feature_means}")  # [171.67, 75.0, 120.0]
```

### 3.1.2 Variance and Standard Deviation

**Variance** measures how spread out the values are from the mean. It is the average of the squared differences from the mean. **Standard deviation** is the square root of the variance — it is in the same units as the original data, making it more interpretable.

A high standard deviation means the values are spread out. A low standard deviation means they cluster tightly around the mean. In deep learning, batch normalization computes the mean and standard deviation of each feature across a batch and uses them to normalize the data to mean=0 and std=1.

```python
import numpy as np

values = np.array([2, 4, 4, 4, 5, 5, 7, 9])
mean = np.mean(values)                    # 5.0
variance = np.var(values)                 # Average of squared deviations from mean
std_dev = np.std(values)                  # Square root of variance

print(f"Values: {values}")
print(f"Mean: {mean}")
print(f"Variance: {variance:.4f}")        # 4.0
print(f"Std Dev: {std_dev:.4f}")          # 2.0

# Manual computation:
deviations = values - mean                # How far each value is from the mean
squared_devs = deviations ** 2            # Square to make all positive
manual_variance = np.mean(squared_devs)
print(f"\nManual variance: {manual_variance:.4f}")  # 4.0

# Standard normalization (z-score normalization):
# Makes data have mean=0 and std=1
normalized = (values - mean) / std_dev
print(f"\nNormalized: {normalized}")
print(f"Normalized mean: {np.mean(normalized):.4f}")  # ~0
print(f"Normalized std:  {np.std(normalized):.4f}")   # ~1
```

### 3.1.3 Min, Max, Median, and Percentiles

```python
import numpy as np

data = np.array([3, 7, 1, 9, 4, 6, 2, 8, 5, 10])
print(f"Min:     {np.min(data)}")          # 1
print(f"Max:     {np.max(data)}")          # 10
print(f"Median:  {np.median(data)}")       # 5.5 (middle value)
print(f"25th percentile: {np.percentile(data, 25)}")  # 3.25
print(f"75th percentile: {np.percentile(data, 75)}")  # 7.75

# Min-Max normalization: scale to [0, 1]
normalized = (data - np.min(data)) / (np.max(data) - np.min(data))
print(f"\nMin-Max normalized: {normalized}")
# All values are now between 0 and 1
```

---

## 3.2 Probability — Quantifying Uncertainty

A **probability** is a number between 0 and 1 that represents how likely an event is. 0 means impossible, 1 means certain, and 0.5 means equally likely to happen or not happen.

### 3.2.1 Probability Distributions

A **probability distribution** describes all possible outcomes of a random process and their probabilities. In deep learning, the output of a classification model (after softmax) is a probability distribution over classes.

```python
import numpy as np

# A probability distribution over 5 classes:
# Must be non-negative and sum to 1.
probs = np.array([0.1, 0.05, 0.7, 0.1, 0.05])
print(f"Probabilities: {probs}")
print(f"Sum: {probs.sum()}")               # 1.0
print(f"Most likely class: {np.argmax(probs)}")  # 2 (probability 0.7)

# Sampling from a distribution:
# Draw 10 random class labels according to these probabilities
samples = np.random.choice(5, size=10, p=probs)
print(f"Random samples: {samples}")        # Mostly 2s (the most probable class)
```

### 3.2.2 Normal (Gaussian) Distribution

The **normal distribution** is the most important distribution in machine learning. It is the bell-shaped curve defined by two parameters: the mean μ (center of the bell) and the standard deviation σ (width of the bell). About 68% of values fall within 1σ of the mean, 95% within 2σ, and 99.7% within 3σ.

Neural network weights are typically initialized by drawing random numbers from a normal distribution. Input features are often normalized to have a standard normal distribution (mean=0, std=1). The loss landscape of a well-trained model roughly follows a normal distribution around the minimum.

```python
import numpy as np

# Standard normal: mean=0, std=1
samples = np.random.randn(10000)
print(f"Mean: {samples.mean():.4f}")       # ~0
print(f"Std:  {samples.std():.4f}")        # ~1

# Custom normal: mean=100, std=15 (like IQ scores)
iq_scores = np.random.normal(loc=100, scale=15, size=10000)
print(f"\nIQ Mean: {iq_scores.mean():.1f}")
print(f"IQ Std:  {iq_scores.std():.1f}")
print(f"Between 85-115 (±1σ): {np.mean((iq_scores > 85) & (iq_scores < 115)):.1%}")
# Should be ~68%

# Weight initialization in neural networks:
# PyTorch uses variations of normal distribution initialization.
# Xavier init: std = sqrt(2 / (fan_in + fan_out))
fan_in, fan_out = 784, 256
xavier_std = np.sqrt(2.0 / (fan_in + fan_out))
weights = np.random.normal(0, xavier_std, size=(fan_out, fan_in))
print(f"\nXavier weights: mean={weights.mean():.6f}, std={weights.std():.6f}")
print(f"Expected std: {xavier_std:.6f}")
```

### 3.2.3 Uniform Distribution

A **uniform distribution** assigns equal probability to all values in a range. `np.random.uniform(0, 1)` gives you a random number where every value between 0 and 1 is equally likely. Uniform distributions are used in certain weight initialization schemes and data augmentation (random rotations from 0° to 360°, random crops from any position).

```python
import numpy as np

# Uniform between 0 and 1
samples = np.random.uniform(0, 1, size=10000)
print(f"Min: {samples.min():.4f}, Max: {samples.max():.4f}")
print(f"Mean: {samples.mean():.4f}")       # ~0.5 (midpoint)

# Uniform integers (like random class labels for testing)
random_labels = np.random.randint(0, 10, size=20)
print(f"Random labels: {random_labels}")
```

---

## 3.3 Information Theory — The Mathematics of Loss Functions

### 3.3.1 Entropy

**Entropy** measures the uncertainty or "surprise" in a probability distribution. A distribution where one outcome has probability 1.0 (certainty) has entropy 0. A uniform distribution (maximum uncertainty) has maximum entropy. In deep learning, entropy appears in the cross-entropy loss function.

```python
import numpy as np

def entropy(probs):
    """Compute the entropy of a probability distribution."""
    # Filter out zeros to avoid log(0) = -infinity
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

# Certain distribution (no surprise):
certain = np.array([1.0, 0.0, 0.0])
print(f"Entropy of [1, 0, 0]: {entropy(certain):.4f}")  # 0.0

# Uniform distribution (maximum surprise):
uniform = np.array([1/3, 1/3, 1/3])
print(f"Entropy of [1/3, 1/3, 1/3]: {entropy(uniform):.4f}")  # 1.585

# Somewhere in between:
partial = np.array([0.7, 0.2, 0.1])
print(f"Entropy of [0.7, 0.2, 0.1]: {entropy(partial):.4f}")  # 1.157
```

### 3.3.2 Cross-Entropy Loss

**Cross-entropy** measures the "distance" between two probability distributions: the model's predicted distribution and the true distribution (the correct answer). When the model is confident and correct, cross-entropy is low. When the model is wrong or uncertain, cross-entropy is high.

Cross-entropy loss is THE standard loss function for classification in deep learning. It is implemented in PyTorch as `nn.CrossEntropyLoss`.

```python
import numpy as np

def cross_entropy_loss(predicted_probs, true_class):
    """
    Compute cross-entropy loss for a single sample.
    predicted_probs: array of probabilities for each class (from softmax)
    true_class: integer index of the correct class
    """
    # Cross-entropy = -log(probability of the true class)
    return -np.log(predicted_probs[true_class])

# Model is confident and CORRECT:
probs_good = np.array([0.05, 0.9, 0.05])  # Predicts class 1 with 90% confidence
true_class = 1
loss_good = cross_entropy_loss(probs_good, true_class)
print(f"Confident + correct: loss = {loss_good:.4f}")   # Low loss (~0.105)

# Model is confident but WRONG:
probs_bad = np.array([0.9, 0.05, 0.05])   # Predicts class 0 with 90% confidence
loss_bad = cross_entropy_loss(probs_bad, true_class)     # But true class is 1
print(f"Confident + wrong: loss = {loss_bad:.4f}")       # High loss (~2.996)

# Model is uncertain:
probs_unsure = np.array([0.33, 0.34, 0.33])
loss_unsure = cross_entropy_loss(probs_unsure, true_class)
print(f"Uncertain: loss = {loss_unsure:.4f}")             # Medium loss (~1.079)

# KEY INSIGHT: Cross-entropy heavily punishes confident wrong predictions.
# -log(0.05) ≈ 3.0, but -log(0.9) ≈ 0.1
# This strong penalty for confident mistakes is what drives effective learning.
```

### 3.3.3 Mean Squared Error (MSE) Loss

For regression tasks (predicting continuous values like house prices or temperatures), the standard loss function is **Mean Squared Error**: the average of the squared differences between predicted and actual values.

```python
import numpy as np

predictions = np.array([3.2, 5.1, 2.8, 7.4])
actual = np.array([3.0, 5.0, 3.0, 7.0])

# MSE = mean of (prediction - actual)²
differences = predictions - actual
squared_diffs = differences ** 2
mse = np.mean(squared_diffs)

print(f"Predictions: {predictions}")
print(f"Actual:      {actual}")
print(f"Differences: {differences}")
print(f"Squared:     {squared_diffs}")
print(f"MSE:         {mse:.4f}")           # 0.0625
```

---

## 3.4 Overfitting and the Bias-Variance Tradeoff

Understanding this conceptual framework is crucial for training neural networks, even though it involves statistics rather than direct computation.

**Bias** is error from oversimplifying the model. A model with high bias underfits — it is too simple to capture the patterns in the data (like fitting a straight line to clearly curved data).

**Variance** is error from being too sensitive to training data. A model with high variance overfits — it memorizes the training data (including noise) but fails on new data (like fitting a wildly wiggly curve through every point).

The goal is to find the sweet spot: complex enough to capture real patterns, but not so complex that it memorizes noise. Techniques like regularization (L1, L2, dropout), early stopping, and data augmentation all help manage this tradeoff.

```python
import numpy as np

# Simulating overfitting vs underfitting
np.random.seed(42)

# True relationship: y = 2x + 1 (with noise)
x_train = np.linspace(0, 10, 20)
y_train = 2 * x_train + 1 + np.random.randn(20) * 2  # Add noise

# Underfitting: constant prediction (too simple)
y_pred_underfit = np.full_like(y_train, np.mean(y_train))
mse_underfit = np.mean((y_train - y_pred_underfit) ** 2)

# Good fit: linear prediction
coeffs = np.polyfit(x_train, y_train, 1)  # Fit a degree-1 polynomial (line)
y_pred_good = np.polyval(coeffs, x_train)
mse_good = np.mean((y_train - y_pred_good) ** 2)

# Overfitting: high-degree polynomial (too complex)
coeffs_over = np.polyfit(x_train, y_train, 15)  # Fit a degree-15 polynomial
y_pred_overfit = np.polyval(coeffs_over, x_train)
mse_overfit = np.mean((y_train - y_pred_overfit) ** 2)

print(f"Underfitting (constant) MSE: {mse_underfit:.2f}")   # High
print(f"Good fit (linear) MSE:       {mse_good:.2f}")       # Low
print(f"Overfitting (degree 15) MSE: {mse_overfit:.2f}")    # Very low (suspiciously!)
# The overfit model has the LOWEST training error, but it would perform
# terribly on new data because it memorized the noise.
```

---

## 3.5 Quick Reference: Where Each Math Concept Appears in PyTorch

**Vectors**: Every input sample, every weight vector, every bias vector, every embedding.

**Matrices**: Weight matrices in `nn.Linear`, batch data tensors, attention score matrices.

**Matrix Multiplication**: The `@` operator, `torch.matmul`, every `nn.Linear` forward pass, attention mechanisms.

**Transpose**: `tensor.T`, `tensor.transpose()`, used inside `nn.Linear` to align weight dimensions.

**Norms**: `torch.norm()`, L2 regularization via `weight_decay` in optimizers, gradient clipping with `torch.nn.utils.clip_grad_norm_`.

**Derivatives/Gradients**: Computed automatically by `loss.backward()`, stored in `parameter.grad`, used by optimizers in `optimizer.step()`.

**Chain Rule**: The engine behind `loss.backward()` — backpropagation IS the chain rule.

**Sigmoid**: `torch.sigmoid()`, `nn.Sigmoid()`, output of binary classifiers.

**ReLU**: `torch.relu()`, `nn.ReLU()`, `F.relu()`, the default activation function.

**Softmax**: `torch.softmax()`, `F.softmax()`, built into `nn.CrossEntropyLoss`.

**Mean/Std**: `tensor.mean()`, `tensor.std()`, used in normalization and batch norm.

**Normal Distribution**: `torch.randn()`, weight initialization, dropout noise.

**Cross-Entropy**: `nn.CrossEntropyLoss()`, the standard classification loss.

**MSE**: `nn.MSELoss()`, the standard regression loss.

---

*End of Mathematics Guide. You now have the mathematical foundation for every concept in the PyTorch Learning Guide.*
