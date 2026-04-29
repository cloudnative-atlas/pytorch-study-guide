# The Complete PyTorch Learning Guide
## Section 3: Building Neural Networks with nn.Module

---

# SECTION 3: Building Neural Networks with nn.Module

In Section 1, you learned how to create and manipulate tensors — the raw building blocks. In Section 2, you learned how autograd computes gradients — the engine that makes learning possible. Section 3 is where these two pieces come together to build actual neural networks.

Every neural network in PyTorch is a Python class that inherits from `torch.nn.Module`. This single base class provides all the infrastructure for parameter management, device transfer, saving/loading, and training/evaluation mode switching. You just define the architecture (which layers to use) and the forward pass (how data flows through those layers). Everything else — gradient tracking, parameter counting, serialization — is handled for you.

By the end of this section, you will be able to design, build, and understand any feedforward neural network architecture.

---

## 3.1 Jargon Buster — Neural Network Terminology

Before writing any code, let us define every term you will encounter in this section. Deep learning has an enormous amount of jargon, and encountering an undefined term mid-explanation breaks the learning flow. Read through these definitions first, then refer back as needed.

### 3.1.1 Architecture and Structure Terms

**Neural Network**: A computational model inspired (very loosely) by the brain. It consists of layers of interconnected "neurons" (mathematical functions) that transform input data into output predictions. Despite the biological metaphor, a neural network is really just a sequence of matrix multiplications and nonlinear functions. Every time someone says "neural network," they mean "a differentiable function composed of parameterized layers."

**Architecture**: The specific arrangement and configuration of layers in a neural network. When someone says "the architecture is a 3-layer MLP with hidden sizes 256 and 128," they are describing which layers exist, in what order, and with what sizes. Choosing an architecture is a design decision — there is no single best architecture for all problems. Common architectures include MLPs (for tabular data), CNNs (for images), RNNs and Transformers (for sequences), and U-Nets (for image segmentation).

**Model**: In practice, "model" and "neural network" are used interchangeably. Technically, a model is a broader term that includes the architecture plus its learned parameters (weights). When you save a model to disk, you are saving both the architecture definition and the weight values.

**Layer**: A single transformation step in a neural network. A layer takes an input tensor, applies some computation (usually a matrix multiplication plus a bias addition), and produces an output tensor. Layers are the building blocks that you stack together to form a complete network. PyTorch provides many layer types as classes inside `torch.nn`, such as `nn.Linear`, `nn.Conv2d`, `nn.LSTM`, `nn.BatchNorm1d`, and `nn.Dropout`.

**Neuron (Node, Unit)**: A single computational unit within a layer. A neuron receives inputs (either from the original data or from the previous layer), computes a weighted sum of those inputs, adds a bias, and passes the result through an activation function. In practice, you never work with individual neurons — you work with entire layers, which compute all their neurons simultaneously via matrix multiplication. When someone says "a hidden layer with 256 neurons," they mean the layer's output has 256 values, each computed by one neuron.

**Weight**: A learnable parameter that the network adjusts during training. Weights determine how strongly each input contributes to each output. In a fully connected layer with 5 inputs and 3 outputs, there are 5 × 3 = 15 weights, organized in a 3×5 matrix. Weights start random and are refined through gradient descent.

**Bias**: An additional learnable parameter added to the weighted sum before the activation function. Each neuron has one bias value. The bias allows the activation to shift horizontally, enabling the network to learn patterns that do not pass through the origin. A layer with 3 outputs has 3 bias values. In PyTorch, biases are optional — most layers have them by default, but you can disable them with `bias=False`.

**Parameter**: A general term for any learnable value in the network. Weights and biases are both parameters. When PyTorch documentation says "model parameters," it means all the tensors that have `requires_grad=True` and are registered with the model. The `model.parameters()` method returns an iterator over all of them.

**Hyperparameter**: A setting that controls the training process or the architecture but is NOT learned from data. Examples include learning rate, batch size, number of epochs, number of hidden layers, hidden layer size, dropout rate, and activation function choice. You set hyperparameters before training starts. "Hyperparameter tuning" is the process of trying different combinations to find the best ones.

### 3.1.2 Layer and Flow Terms

**Input Layer**: The first layer of the network, which receives the raw data. In PyTorch, you typically do not define a separate "input layer" — the first `nn.Linear` layer implicitly defines its input size through the `in_features` parameter.

**Hidden Layer**: Any layer between the input and the output. Hidden layers perform intermediate transformations that extract progressively more abstract features from the data. A network with more hidden layers is "deeper" (hence "deep learning"). A single hidden layer with enough neurons can theoretically approximate any function, but deeper networks are more parameter-efficient and often generalize better.

**Output Layer**: The final layer that produces the model's prediction. Its size depends on the task: 1 neuron for binary classification (output a probability), N neurons for N-class classification (output a probability for each class), or 1 neuron for regression (output a continuous value).

**Forward Pass**: The process of feeding input data through the network from input to output, layer by layer. Each layer takes the previous layer's output as its input. In PyTorch, you define the forward pass in the `forward()` method of your model class. When you write `output = model(input)`, PyTorch calls the `forward()` method internally.

**Backward Pass (Backpropagation)**: The process of computing gradients by walking backward through the computation graph (built during the forward pass), applying the chain rule at each step. This was covered in detail in Section 2. You trigger it with `loss.backward()`.

**Feedforward Network**: A network where data flows in one direction only — from input to output, with no loops or cycles. Each layer's output feeds into the next layer. This is the simplest and most common architecture type. All the networks in this section are feedforward.

**MLP (Multi-Layer Perceptron)**: A specific type of feedforward network consisting entirely of fully connected (linear) layers with activation functions between them. "Perceptron" is a historical term for a single neuron. An MLP is multiple layers of perceptrons. Despite the old-fashioned name, MLPs are still widely used for tabular data and as components inside larger architectures (e.g., the feed-forward sub-networks inside transformers).

### 3.1.3 Activation Function Terms

**Activation Function**: A nonlinear function applied after each layer's linear computation. Without activation functions, stacking multiple linear layers would be equivalent to a single linear layer (because a linear function of a linear function is still linear). Activation functions introduce nonlinearity, which gives the network the ability to learn complex, nonlinear patterns. Common choices are ReLU, Sigmoid, Tanh, GELU, and Softmax.

**ReLU (Rectified Linear Unit)**: The most popular activation function. `ReLU(x) = max(0, x)`. If the input is positive, it passes through unchanged. If negative, it becomes zero. ReLU is popular because it is fast to compute, does not suffer from vanishing gradients for positive values, and empirically works well. Its main weakness is "dead neurons" — if a neuron's output becomes negative for all inputs, the gradient is always zero, and the neuron never recovers. Variants like Leaky ReLU and GELU address this.

**Sigmoid**: Squashes input to the range (0, 1). `Sigmoid(x) = 1 / (1 + e^(-x))`. Used in the output layer for binary classification (interpreting the output as a probability) and inside LSTM gates. Rarely used as a hidden layer activation anymore because it suffers from vanishing gradients for extreme inputs and its outputs are not zero-centered.

**Tanh (Hyperbolic Tangent)**: Squashes input to the range (-1, 1). Similar to sigmoid but zero-centered, which can make optimization easier. Used inside RNNs and LSTMs. Like sigmoid, it suffers from vanishing gradients for extreme inputs.

**Softmax**: Converts a vector of raw scores (logits) into a probability distribution — a vector of positive numbers that sum to 1. Used in the output layer for multi-class classification. Softmax is applied across a dimension (usually the class dimension), not element-wise. In PyTorch, softmax is usually built into the loss function (`nn.CrossEntropyLoss` applies log-softmax internally), so you rarely apply it explicitly during training.

**GELU (Gaussian Error Linear Unit)**: A smooth approximation of ReLU that is used in modern transformer models (BERT, GPT). Unlike ReLU, which has a sharp corner at zero, GELU transitions smoothly, which can improve training stability.

**Logits**: The raw, unnormalized output of a model before any activation function like softmax or sigmoid is applied. If your model outputs `[2.1, -0.5, 0.8]` for a 3-class problem, those numbers are logits. Applying softmax converts them to probabilities. Many PyTorch loss functions (like `nn.CrossEntropyLoss`) expect logits as input, not probabilities — they apply softmax internally for numerical stability.

### 3.1.4 Training and Regularization Terms

**Epoch**: One complete pass through the entire training dataset. If you have 10,000 training samples and a batch size of 100, one epoch consists of 100 iterations (batches). Training typically runs for tens to hundreds of epochs.

**Batch (Mini-batch)**: A subset of the training data processed together in one forward/backward pass. Instead of computing the gradient using all 10,000 samples (slow) or just 1 sample (noisy), you use a batch of, say, 32 samples as a compromise. The gradient computed on a batch is a noisy but unbiased estimate of the true gradient.

**Overfitting**: When a model performs well on training data but poorly on new (unseen) data. The model has memorized the training data, including its noise, rather than learning generalizable patterns. Signs of overfitting: training loss keeps decreasing while validation loss starts increasing.

**Underfitting**: When a model performs poorly on both training and new data. The model is too simple to capture the patterns in the data. Signs: both training and validation loss are high.

**Regularization**: Techniques to prevent overfitting by adding constraints or noise to the training process. Common regularization methods include dropout, weight decay (L2 regularization), data augmentation, early stopping, and batch normalization.

**Dropout**: A regularization technique that randomly sets a fraction of neuron outputs to zero during each training forward pass. This prevents the network from relying too heavily on any single neuron and forces it to learn redundant representations. During evaluation, dropout is disabled and all neurons are active (outputs are scaled appropriately). The dropout rate (e.g., 0.5) is the probability of zeroing each neuron.

**Batch Normalization (BatchNorm)**: A technique that normalizes the inputs to each layer to have zero mean and unit variance across the batch. This stabilizes and accelerates training. During evaluation, BatchNorm uses running statistics computed during training rather than batch statistics.

---

## 3.2 The nn.Module Class — Anatomy of a PyTorch Model

### 3.2.1 What nn.Module Provides

`torch.nn.Module` is the base class for all neural network components in PyTorch. When you inherit from it, your class automatically gains the following capabilities without you writing a single extra line of code.

**Parameter registration and tracking**: Any `nn.Module` attribute that is an `nn.Parameter` or another `nn.Module` is automatically registered. The `model.parameters()` method returns all registered parameters (recursively, through nested modules), which you pass to the optimizer.

**Device transfer**: Calling `model.to(device)` moves ALL registered parameters and buffers to the specified device (CPU or GPU) in a single call. Without this, you would need to move each weight tensor individually.

**State dictionary**: `model.state_dict()` returns a dictionary mapping parameter names to their values. This is what you save to disk and load later. `model.load_state_dict(state_dict)` restores the parameters from a saved dictionary.

**Training/evaluation mode**: `model.train()` and `model.eval()` toggle a flag that changes the behavior of layers like Dropout and BatchNorm. You do not need to manage this flag yourself — calling the method propagates the mode to all sub-modules.

**String representation**: `print(model)` displays a readable summary of the architecture, showing all layers and their configurations.

**Parameter counting**: You can count total parameters with a one-liner: `sum(p.numel() for p in model.parameters())`.

### 3.2.2 The Minimal Model — Line by Line

Let us build the simplest possible model and explain every single line. This is the pattern you will follow for every model you ever write in PyTorch.

```python
import torch                      # Core PyTorch library
import torch.nn as nn             # Neural network module (layers, loss functions, Module base class)

class SimpleModel(nn.Module):
    """
    A minimal neural network with one hidden layer.

    Architecture:
        Input (4 features)
        -> Linear layer (4 -> 8) + ReLU activation
        -> Linear layer (8 -> 3)
        Output (3 class scores / logits)

    This class INHERITS from nn.Module. Inheritance means SimpleModel
    gets all of nn.Module's methods (parameters(), to(), state_dict(),
    train(), eval(), etc.) for free. We only need to define two things:
    __init__ (what layers exist) and forward (how data flows through them).
    """

    def __init__(self):
        """
        The constructor. Called once when you create an instance of the model.

        THIS IS WHERE YOU DEFINE THE LAYERS.

        Every layer you create here and assign to self.something is
        automatically registered as part of the model. PyTorch knows about
        it, tracks its parameters, and will move it to GPU when you call
        model.to(device).
        """

        # CRITICAL: You MUST call the parent class constructor first.
        # This initializes nn.Module's internal bookkeeping: the parameter
        # registry, the sub-module registry, the training flag, the hooks
        # list, and other internal state. If you forget this line, NOTHING
        # will work — parameters won't be tracked, .to() won't move weights,
        # and state_dict() will be empty.
        super().__init__()

        # Define a fully connected layer: 4 inputs -> 8 outputs.
        # Internally, this creates a weight matrix of shape [8, 4] and
        # a bias vector of shape [8], both with requires_grad=True.
        # The 8×4 = 32 weights are initialized randomly (Kaiming uniform).
        # The 8 biases are initialized to a small random range.
        self.hidden = nn.Linear(
            in_features=4,     # Number of input values (must match your data)
            out_features=8     # Number of output values (you choose this)
        )
        # self.hidden is now a registered sub-module of SimpleModel.
        # Its parameters will appear in model.parameters().

        # Define the activation function.
        # ReLU has no learnable parameters — it just applies max(0, x).
        # You CAN define it here as a module (registered, shows in print(model))
        # or use the functional version F.relu() in forward() instead.
        self.activation = nn.ReLU()

        # Define the output layer: 8 inputs (matching hidden's output) -> 3 outputs.
        # The 3 outputs correspond to 3 classes in a classification problem.
        self.output = nn.Linear(
            in_features=8,     # Must match the previous layer's out_features!
            out_features=3     # Number of classes
        )

    def forward(self, x):
        """
        Define the forward pass — how data flows through the layers.

        THIS IS WHERE YOU DEFINE THE COMPUTATION.

        Args:
            x: Input tensor of shape [batch_size, 4].
               The 4 must match self.hidden's in_features.

        Returns:
            Output tensor of shape [batch_size, 3].
            These are raw logits (unnormalized scores), NOT probabilities.
            Apply softmax to get probabilities, or pass directly to
            nn.CrossEntropyLoss (which applies log-softmax internally).
        """

        # Step 1: Pass input through the hidden layer.
        # x has shape [batch_size, 4].
        # self.hidden applies: output = x @ weight.T + bias
        # Result shape: [batch_size, 8].
        x = self.hidden(x)

        # Step 2: Apply the activation function.
        # ReLU(x) = max(0, x), applied element-wise.
        # Shape is unchanged: [batch_size, 8].
        # Without this nonlinearity, the two linear layers would collapse
        # into a single linear transformation, making the hidden layer useless.
        x = self.activation(x)

        # Step 3: Pass through the output layer.
        # Shape: [batch_size, 8] -> [batch_size, 3].
        x = self.output(x)

        # Return the logits (raw scores, not probabilities).
        return x
```

### 3.2.3 Creating and Using the Model

```python
import torch
import torch.nn as nn

# Assume SimpleModel is defined as above

# === Instantiation ===
# This calls __init__(), which creates all the layers and their parameters.
model = SimpleModel()

# === Printing the architecture ===
# nn.Module provides a nice __repr__ that shows all registered sub-modules.
print(model)
# Output:
# SimpleModel(
#   (hidden): Linear(in_features=4, out_features=8, bias=True)
#   (activation): ReLU()
#   (output): Linear(in_features=8, out_features=3, bias=True)
# )

# === Counting parameters ===
total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal parameters: {total_params}")
# hidden: 4*8 weights + 8 biases = 40
# output: 8*3 weights + 3 biases = 27
# Total: 67

# === Listing all parameters with names ===
print("\nAll parameters:")
for name, param in model.named_parameters():
    print(f"  {name:20s} shape={str(param.shape):15s} numel={param.numel()}")
# hidden.weight        shape=torch.Size([8, 4])   numel=32
# hidden.bias          shape=torch.Size([8])       numel=8
# output.weight        shape=torch.Size([3, 8])    numel=24
# output.bias          shape=torch.Size([3])       numel=3

# === Making a prediction (forward pass) ===
# Create a fake batch: 16 samples, each with 4 features.
fake_input = torch.randn(16, 4)

# Call the model as a function — this calls __call__(), which internally
# calls forward() plus any registered hooks. NEVER call model.forward(x)
# directly — always use model(x).
output = model(fake_input)
print(f"\nInput shape:  {fake_input.shape}")    # [16, 4]
print(f"Output shape: {output.shape}")           # [16, 3]
print(f"Output (first sample): {output[0].detach()}")  # 3 logit values

# === Getting predicted classes ===
predicted_classes = output.argmax(dim=1)
print(f"Predicted classes: {predicted_classes}")  # 16 class indices (0, 1, or 2)
```

### 3.2.4 Why model(x) and NOT model.forward(x)

This is a critical point that deserves its own subsection. When you write `output = model(fake_input)`, Python calls the `__call__` method that `nn.Module` defines. This method does more than just calling your `forward()`:

First, it runs any registered **pre-forward hooks** (functions that transform the input before the forward pass). Then it calls `self.forward(x)` — the method you defined. Then it runs any registered **post-forward hooks** (functions that transform the output or perform side effects like logging). It also handles the autograd machinery correctly.

If you call `model.forward(x)` directly, you bypass the hooks and some internal bookkeeping, which can lead to subtle bugs in complex architectures.

The rule is simple: always use `model(x)`, never `model.forward(x)`.

---

## 3.3 The Building Blocks — PyTorch Layer Types

PyTorch provides dozens of layer types in the `torch.nn` module. This section covers the ones you will use most frequently, with a deep explanation of what each one does mathematically, what its parameters are, and when to use it.

### 3.3.1 nn.Linear — The Fully Connected Layer

`nn.Linear` is the most fundamental layer type. It applies the transformation: `output = input @ weight.T + bias`. Every input feature is connected to every output feature through a learnable weight, which is why it is called "fully connected" (or "dense" in TensorFlow terminology).

```python
import torch
import torch.nn as nn

# Create a linear layer: 5 inputs -> 3 outputs
layer = nn.Linear(in_features=5, out_features=3)

# What does this create internally?
# A weight matrix of shape [out_features, in_features] = [3, 5]
# A bias vector of shape [out_features] = [3]
print(f"Weight shape: {layer.weight.shape}")   # torch.Size([3, 5])
print(f"Bias shape:   {layer.bias.shape}")     # torch.Size([3])
print(f"Weight values:\n{layer.weight.data}")
print(f"Bias values:   {layer.bias.data}")

# How does the computation work?
x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])  # Shape: [1, 5] — 1 sample, 5 features

# The layer computes: output = x @ weight.T + bias
# x is [1, 5], weight.T is [5, 3], so output is [1, 3]
output = layer(x)
print(f"\nInput:  {x.shape} -> Output: {output.shape}")
print(f"Output: {output.data}")

# Manual verification:
manual_output = x @ layer.weight.T + layer.bias
print(f"Manual: {manual_output.data}")  # Should match exactly

# With a batch of inputs:
batch = torch.randn(32, 5)        # 32 samples, 5 features each
batch_output = layer(batch)        # [32, 5] @ [5, 3] + [3] -> [32, 3]
print(f"\nBatch: {batch.shape} -> {batch_output.shape}")

# Without bias (sometimes used in specific architectures):
layer_no_bias = nn.Linear(5, 3, bias=False)
print(f"\nNo-bias layer weight: {layer_no_bias.weight.shape}")  # [3, 5]
# layer_no_bias.bias is None
```

**When to use nn.Linear**: Any time you need a general-purpose transformation from one size to another. It is the default building block for tabular data models, the final classification head of image and NLP models, and the feed-forward sub-networks inside transformer blocks.

**How to choose in_features**: This must match the size of the input data (or the output of the previous layer). If you are processing images that have been flattened to 784 pixels (28×28), use `in_features=784`. If the previous layer has 256 outputs, use `in_features=256`.

**How to choose out_features**: This is a design decision. For hidden layers, common choices are 128, 256, 512, or 1024 — larger values give the layer more capacity to learn complex patterns but use more memory and computation. For the output layer, `out_features` must equal the number of classes (for classification) or the number of predicted values (for regression).

### 3.3.2 Activation Functions as Modules

Activation functions are nonlinear functions applied after linear layers. They are what give neural networks the ability to learn nonlinear patterns. PyTorch provides activation functions both as modules (objects you instantiate) in `torch.nn` and as simple functions in `torch.nn.functional`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])

# === ReLU: max(0, x) ===
# The default choice for hidden layers in most architectures.
relu_module = nn.ReLU()
print(f"ReLU (module):     {relu_module(x)}")       # [0, 0, 0, 1, 3]
print(f"ReLU (functional): {F.relu(x)}")             # Same result

# === LeakyReLU: x if x > 0, else 0.01*x ===
# Addresses the "dying ReLU" problem: negative inputs get a small
# nonzero gradient (0.01) instead of zero, so neurons can recover.
leaky = nn.LeakyReLU(negative_slope=0.01)
print(f"LeakyReLU:         {leaky(x)}")              # [-0.03, -0.01, 0, 1, 3]

# === Sigmoid: 1 / (1 + e^(-x)) — squashes to (0, 1) ===
# Used for binary classification output (probability of class 1).
print(f"Sigmoid:           {torch.sigmoid(x)}")      # [0.047, 0.269, 0.5, 0.731, 0.953]

# === Tanh: squashes to (-1, 1) ===
# Zero-centered, used inside RNNs and LSTMs.
print(f"Tanh:              {torch.tanh(x)}")          # [-0.995, -0.762, 0, 0.762, 0.995]

# === GELU: used in transformers (BERT, GPT) ===
# A smooth approximation of ReLU.
gelu = nn.GELU()
print(f"GELU:              {gelu(x)}")                # [-0.004, -0.159, 0, 0.841, 2.996]

# === Softmax: converts logits to probabilities (sums to 1) ===
# Used at the output for multi-class classification.
logits = torch.tensor([2.0, 1.0, 0.1])
probs = F.softmax(logits, dim=0)
print(f"\nLogits:   {logits}")
print(f"Softmax:  {probs}")
print(f"Sum:      {probs.sum():.4f}")                # 1.0000

# === Module vs Functional: when to use which? ===
# Module (nn.ReLU()): Define in __init__, use in forward. Shows up in print(model).
# Functional (F.relu): Call directly in forward(). Does NOT show in print(model).
# Both are equally valid. Module style is slightly more verbose but makes the
# architecture more visible when you print the model.
```

### 3.3.3 nn.Dropout — Regularization by Random Zeroing

Dropout is a regularization technique that randomly sets a fraction of the neurons' outputs to zero during training. This forces the network to learn redundant representations (no single neuron can be relied upon), which reduces overfitting. During evaluation, dropout is disabled and all neurons are active.

```python
import torch
import torch.nn as nn

# Create a dropout layer that zeros 50% of neurons during training
dropout = nn.Dropout(p=0.5)
# p=0.5 means each element has a 50% chance of being set to zero.
# The remaining elements are scaled by 1/(1-p) = 2 to preserve the
# expected sum. This scaling is called "inverted dropout."

x = torch.ones(1, 10)  # A tensor of ten 1.0 values

# In training mode (default), dropout is active:
dropout.train()  # Ensure training mode
output_train = dropout(x)
print(f"Training mode: {output_train}")
# Some elements are 0, others are 2.0 (scaled by 1/(1-0.5) = 2)

# In evaluation mode, dropout is completely disabled:
dropout.eval()
output_eval = dropout(x)
print(f"Eval mode:     {output_eval}")
# All elements are 1.0 (no dropout, no scaling)

# This is why model.eval() is critical during evaluation!
# If you forget it, dropout will randomly zero neurons during inference,
# giving you non-deterministic and degraded predictions.
```

**Why the scaling?** During training with p=0.5, roughly half the neurons are zeroed. The remaining neurons have their values doubled (multiplied by 2) so that the expected total output remains the same as without dropout. During evaluation, all neurons are active, so no scaling is needed. This "inverted dropout" approach means the evaluation code does not need any special handling — the model just works.

**How to choose p**: Common values are 0.1 to 0.5. Higher values mean more aggressive regularization. For simple problems or small datasets, p=0.5 works well. For complex models or large datasets, p=0.1 to 0.3 is more common. The output layer typically does not have dropout.

### 3.3.4 nn.BatchNorm1d — Normalizing Layer Inputs

Batch Normalization normalizes the inputs to a layer across the batch dimension, making training faster and more stable. For each feature, it computes the mean and standard deviation across all samples in the batch, normalizes to zero mean and unit variance, and then applies a learnable scale (gamma) and shift (beta) that let the network undo the normalization if needed.

```python
import torch
import torch.nn as nn

# BatchNorm for a layer with 4 features
bn = nn.BatchNorm1d(num_features=4)
# This creates learnable parameters:
#   gamma (weight): initialized to 1, shape [4]
#   beta (bias):    initialized to 0, shape [4]
# And running statistics (not parameters, but tracked state):
#   running_mean: initialized to 0, shape [4]
#   running_var:  initialized to 1, shape [4]

print(f"Gamma (weight): {bn.weight.data}")
print(f"Beta (bias):    {bn.bias.data}")
print(f"Running mean:   {bn.running_mean}")
print(f"Running var:    {bn.running_var}")

# During training: normalizes using batch statistics
x = torch.randn(32, 4) * 5 + 10  # Data with mean ~10, std ~5
bn.train()
output = bn(x)
print(f"\nTraining: output mean ~{output.mean(dim=0).data}")  # ~0
print(f"Training: output std  ~{output.std(dim=0).data}")     # ~1

# During evaluation: uses accumulated running statistics
bn.eval()
output_eval = bn(x)
# Uses running_mean and running_var computed during training
```

**When to use BatchNorm**: It is most commonly placed after a linear or convolutional layer and before the activation function (though some architectures place it after the activation). BatchNorm is standard in CNNs and often used in MLPs. It is less common in transformer architectures, which typically use LayerNorm instead.

### 3.3.5 nn.Sequential — Quick Layer Stacking

`nn.Sequential` is a container that chains multiple layers into a single module. Data flows through the layers in the order they are added. It is a shortcut for simple architectures where each layer's output feeds directly into the next layer.

```python
import torch
import torch.nn as nn

# Build a 3-layer MLP using Sequential:
model = nn.Sequential(
    nn.Linear(784, 256),     # Layer 1: 784 inputs -> 256 outputs
    nn.ReLU(),               # Activation after layer 1
    nn.Dropout(0.3),         # 30% dropout for regularization
    nn.Linear(256, 128),     # Layer 2: 256 -> 128
    nn.ReLU(),               # Activation after layer 2
    nn.Dropout(0.3),         # Another dropout
    nn.Linear(128, 10),      # Output layer: 128 -> 10 classes
)

print(model)
# Sequential(
#   (0): Linear(in_features=784, out_features=256, bias=True)
#   (1): ReLU()
#   (2): Dropout(p=0.3)
#   (3): Linear(in_features=256, out_features=128, bias=True)
#   (4): ReLU()
#   (5): Dropout(p=0.3)
#   (6): Linear(in_features=128, out_features=10, bias=True)
# )

# Using the model is exactly the same:
x = torch.randn(32, 784)     # Batch of 32 flattened 28x28 images
output = model(x)             # Data flows through all 7 components
print(f"Output shape: {output.shape}")  # [32, 10]

# Count parameters:
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}")
# 784*256 + 256 + 256*128 + 128 + 128*10 + 10 = 235,146
```

**Sequential vs custom class**: `nn.Sequential` is convenient for simple, linear stacks of layers. But when you need skip connections, multiple inputs, branching paths, or custom logic in the forward pass, you must write a custom `nn.Module` class with an explicit `forward()` method.

---

## 3.4 Building Real Architectures — From Simple to Complex

### 3.4.1 A Complete MLP for Tabular Classification

This is a production-quality MLP with dropout, batch normalization, and configurable architecture. Every line is explained.

```python
import torch
import torch.nn as nn

class TabularClassifier(nn.Module):
    """
    A Multi-Layer Perceptron for tabular (CSV/spreadsheet) data classification.

    This model takes a row of numerical features and predicts which class
    the sample belongs to. It uses batch normalization for training stability
    and dropout for regularization.

    Args:
        input_size:  Number of input features (columns in your dataset).
        hidden_sizes: List of integers specifying the size of each hidden layer.
                      For example, [256, 128, 64] creates three hidden layers.
        num_classes: Number of output classes (e.g., 10 for digit classification).
        dropout:     Dropout probability for regularization (0 = no dropout).
    """

    def __init__(self, input_size, hidden_sizes, num_classes, dropout=0.3):
        super().__init__()
        # super().__init__() calls nn.Module's constructor, which sets up
        # the internal registries for parameters and sub-modules. Every
        # nn.Module subclass MUST call this in __init__. Forgetting it
        # means model.parameters() returns nothing and model.to(device)
        # has no effect.

        # We will build the layers dynamically based on hidden_sizes.
        # nn.ModuleList is a container that registers all modules inside it.
        # You MUST use nn.ModuleList instead of a plain Python list, because
        # plain lists are invisible to nn.Module — their parameters won't
        # be tracked, won't be moved to GPU, and won't be saved.
        self.layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        # Build hidden layers
        prev_size = input_size
        for hidden_size in hidden_sizes:
            # Each hidden block consists of:
            # 1. Linear layer (the learnable transformation)
            # 2. BatchNorm (normalizes outputs for stable training)
            # 3. Dropout (regularization to prevent overfitting)
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.batch_norms.append(nn.BatchNorm1d(hidden_size))
            self.dropouts.append(nn.Dropout(dropout))
            prev_size = hidden_size
            # prev_size tracks the output size of the current layer,
            # which becomes the input size of the next layer.

        # Output layer (no activation — loss function handles it)
        self.output_layer = nn.Linear(prev_size, num_classes)

        # Activation function (shared across all hidden layers)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Forward pass: input features -> class logits.

        Args:
            x: Tensor of shape [batch_size, input_size]

        Returns:
            Tensor of shape [batch_size, num_classes] — raw logits.
        """
        # Pass through each hidden block: Linear -> BatchNorm -> ReLU -> Dropout
        for linear, bn, drop in zip(self.layers, self.batch_norms, self.dropouts):
            x = linear(x)      # Linear transformation
            x = bn(x)          # Normalize across the batch
            x = self.relu(x)   # Nonlinear activation
            x = drop(x)        # Randomly zero neurons (training only)

        # Output layer: no activation, no dropout, no batchnorm.
        # The raw logits go directly to the loss function.
        x = self.output_layer(x)
        return x


# === Instantiate the model ===
model = TabularClassifier(
    input_size=20,                     # 20 features in the dataset
    hidden_sizes=[256, 128, 64],       # 3 hidden layers
    num_classes=5,                     # 5-class classification problem
    dropout=0.3                        # 30% dropout
)

print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

# === Test with fake data ===
fake_data = torch.randn(32, 20)        # Batch of 32 samples, 20 features
output = model(fake_data)
print(f"\nInput:  {fake_data.shape}")    # [32, 20]
print(f"Output: {output.shape}")          # [32, 5]

# === Get predicted classes ===
predictions = output.argmax(dim=1)
print(f"Predictions: {predictions[:10]}")  # First 10 predicted class indices
```

### 3.4.2 Understanding nn.ModuleList vs Python list

This distinction is critical and catches many beginners. If you store layers in a regular Python list, PyTorch has no knowledge of them — their parameters will not appear in `model.parameters()`, they will not move to GPU with `model.to(device)`, and they will not be saved with `model.state_dict()`.

```python
import torch
import torch.nn as nn

class WrongModel(nn.Module):
    """BROKEN: layers stored in a plain Python list."""
    def __init__(self):
        super().__init__()
        # WRONG: plain list is invisible to nn.Module
        self.layers = [nn.Linear(10, 10) for _ in range(3)]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class CorrectModel(nn.Module):
    """CORRECT: layers stored in nn.ModuleList."""
    def __init__(self):
        super().__init__()
        # RIGHT: nn.ModuleList is a registered container
        self.layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(3)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

wrong = WrongModel()
correct = CorrectModel()

print(f"Wrong model parameters:   {sum(p.numel() for p in wrong.parameters())}")
# 0! The layers are invisible!

print(f"Correct model parameters: {sum(p.numel() for p in correct.parameters())}")
# 330 (3 layers x (10*10 weights + 10 biases))
```

Similarly, `nn.ModuleDict` is the dictionary equivalent of `nn.ModuleList` — use it when you want to store modules with named keys.

### 3.4.3 A Network with Skip Connections (Residual Block)

Skip connections (also called residual connections) are the key innovation that made very deep networks (50+ layers) trainable. The idea is simple: instead of learning a transformation `f(x)`, the network learns the **residual** `f(x) + x`. If the optimal transformation is close to the identity (which it often is in deep networks), learning a small residual is easier than learning the full transformation.

```python
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """
    A single residual block: two linear layers with a skip connection.

    The skip connection adds the input directly to the output:
        output = activation(linear2(activation(linear1(x)))) + x

    For this addition to work, the input and output must have the
    same shape. That means hidden_size must equal input_size.
    """

    def __init__(self, size):
        super().__init__()
        # Both layers preserve the dimension (size -> size)
        # so the skip connection (addition) is dimensionally valid.
        self.linear1 = nn.Linear(size, size)
        self.linear2 = nn.Linear(size, size)
        self.bn1 = nn.BatchNorm1d(size)
        self.bn2 = nn.BatchNorm1d(size)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Save the input for the skip connection
        identity = x

        # Main path: linear -> batchnorm -> relu -> linear -> batchnorm
        out = self.linear1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.linear2(out)
        out = self.bn2(out)

        # Skip connection: add the original input to the transformed output.
        # This is the "residual" in "residual network."
        # Gradients flow through BOTH the main path AND the skip connection,
        # which prevents vanishing gradients in deep networks.
        out = out + identity

        # Final activation after the addition
        out = self.relu(out)
        return out


class ResidualNetwork(nn.Module):
    """
    A complete network with an input projection, multiple residual blocks,
    and an output head.
    """

    def __init__(self, input_size, hidden_size, num_blocks, num_classes):
        super().__init__()

        # Project input to the hidden dimension
        # (so the residual blocks can add input + output)
        self.input_projection = nn.Linear(input_size, hidden_size)

        # Stack multiple residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_size) for _ in range(num_blocks)
        ])

        # Classification head
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # Project to hidden dimension
        x = self.input_projection(x)

        # Pass through all residual blocks
        for block in self.blocks:
            x = block(x)

        # Classify
        x = self.classifier(x)
        return x


# === Create and test the model ===
model = ResidualNetwork(
    input_size=20,
    hidden_size=64,
    num_blocks=4,       # 4 residual blocks = 8 linear layers in the main path
    num_classes=5
)

print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

x = torch.randn(32, 20)
output = model(x)
print(f"Output shape: {output.shape}")    # [32, 5]
```

This is the pattern behind ResNet (for images, using convolutional layers instead of linear layers), and it appears in many modern architectures. Notice that **you cannot build this with `nn.Sequential`** because the skip connection requires access to the original input `x` inside the forward pass — you need the custom `forward()` method.

### 3.4.4 A Multi-Input Network

Sometimes your model needs to accept multiple different inputs — for example, an image and a text description, or numerical features and categorical features. PyTorch makes this easy because `forward()` is just a Python method that can accept any number of arguments.

```python
import torch
import torch.nn as nn

class MultiInputModel(nn.Module):
    """
    A model that accepts two different types of input:
    1. Numerical features (continuous values like age, income)
    2. Categorical features (encoded as integer IDs)

    It processes each input type separately, then combines them
    for the final prediction.
    """

    def __init__(self, num_numerical, num_categories, embedding_dim,
                 hidden_size, num_classes):
        super().__init__()

        # Embedding layer for categorical features.
        # nn.Embedding is a lookup table: given an integer ID,
        # it returns the corresponding row from a learnable matrix.
        # This converts discrete categories into continuous vectors
        # that the network can process.
        self.embedding = nn.Embedding(
            num_embeddings=num_categories,  # Size of vocabulary
            embedding_dim=embedding_dim     # Size of each embedding vector
        )

        # Separate processing branches
        self.numerical_branch = nn.Sequential(
            nn.Linear(num_numerical, hidden_size),
            nn.ReLU(),
        )

        self.categorical_branch = nn.Sequential(
            nn.Linear(embedding_dim, hidden_size),
            nn.ReLU(),
        )

        # Combined processing after concatenation
        self.combined = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # *2 because we concatenate
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, numerical_features, categorical_ids):
        """
        Args:
            numerical_features: float tensor [batch_size, num_numerical]
            categorical_ids:    long tensor  [batch_size] (integer IDs)
        """
        # Process numerical features
        num_out = self.numerical_branch(numerical_features)   # [batch, hidden]

        # Process categorical features
        embedded = self.embedding(categorical_ids)             # [batch, embed_dim]
        cat_out = self.categorical_branch(embedded)           # [batch, hidden]

        # Combine by concatenating along the feature dimension
        combined = torch.cat([num_out, cat_out], dim=1)       # [batch, hidden*2]

        # Final prediction
        output = self.combined(combined)                       # [batch, num_classes]
        return output


# === Create and test ===
model = MultiInputModel(
    num_numerical=10,        # 10 numerical features
    num_categories=50,       # 50 possible category values
    embedding_dim=16,        # Each category maps to a 16-dim vector
    hidden_size=64,
    num_classes=3
)

numerical = torch.randn(32, 10)                  # 32 samples, 10 features
categorical = torch.randint(0, 50, (32,))         # 32 samples, 1 category each

output = model(numerical, categorical)
print(f"Output shape: {output.shape}")             # [32, 3]
```

---

## 3.5 Weight Initialization — Where Parameters Start

The initial values of the weights significantly affect training. If weights start too large, activations explode (gradients become NaN). If weights start too small, activations vanish (gradients approach zero). Proper initialization keeps activations and gradients in a healthy range throughout the network.

### 3.5.1 Default Initialization

PyTorch's `nn.Linear` uses **Kaiming Uniform** initialization by default (also called He initialization), which is designed for layers followed by ReLU activation. It initializes weights from a uniform distribution with bounds calculated based on the input size. For most cases, the default initialization works well and you do not need to change it.

### 3.5.2 Custom Initialization

When you need different initialization (e.g., for specific architectures or research purposes), you can apply custom initialization using `torch.nn.init` functions.

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
)

# === Apply custom initialization ===
def init_weights(module):
    """
    Custom weight initialization function.
    Applied recursively to all sub-modules via model.apply().
    """
    if isinstance(module, nn.Linear):
        # Xavier (Glorot) initialization: good for sigmoid/tanh activations.
        # Draws weights from a distribution scaled by 1/sqrt(fan_in + fan_out).
        nn.init.xavier_uniform_(module.weight)

        # Initialize biases to zero (common practice)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

# model.apply() calls the function on every sub-module recursively
model.apply(init_weights)

# Verify:
print(f"Layer 0 weight mean: {model[0].weight.mean():.6f}")
print(f"Layer 0 weight std:  {model[0].weight.std():.4f}")
print(f"Layer 0 bias:        {model[0].bias[:5]}")  # Should be all zeros

# === Other initialization methods ===
layer = nn.Linear(100, 50)

# Kaiming (He) initialization: best for ReLU activations
nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')

# Normal distribution with specified mean and std
nn.init.normal_(layer.weight, mean=0.0, std=0.01)

# Constant value
nn.init.constant_(layer.bias, 0.0)

# Orthogonal initialization (used in RNNs)
nn.init.orthogonal_(layer.weight)

print(f"\nKaiming weight std: {layer.weight.std():.4f}")
```

---

## 3.6 Model Inspection and Debugging Tools

### 3.6.1 Printing the Architecture

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 10),
)

# Print the full architecture
print("=== Architecture ===")
print(model)

# Count total and trainable parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Detailed parameter breakdown
print("\n=== Parameter Details ===")
for name, param in model.named_parameters():
    frozen = "" if param.requires_grad else " (FROZEN)"
    print(f"  {name:30s} shape={str(param.shape):20s} "
          f"numel={param.numel():>8,}{frozen}")
```

### 3.6.2 Checking Shapes with a Dry Run

One of the most common debugging techniques is to pass a dummy tensor through the model and check the shape at each step. This catches dimension mismatches before you start training.

```python
import torch
import torch.nn as nn

class DebugModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(20, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 5)
        self.relu = nn.ReLU()

    def forward(self, x):
        print(f"  Input:         {x.shape}")

        x = self.layer1(x)
        print(f"  After layer1:  {x.shape}")

        x = self.relu(x)
        print(f"  After ReLU:    {x.shape}")

        x = self.layer2(x)
        print(f"  After layer2:  {x.shape}")

        x = self.relu(x)
        x = self.layer3(x)
        print(f"  After layer3:  {x.shape}")

        return x

model = DebugModel()
print("Shape trace:")
dummy = torch.randn(4, 20)   # 4 samples, 20 features
output = model(dummy)
# Once you confirm shapes are correct, remove the print statements.
```

### 3.6.3 Moving Models Between Devices

```python
import torch
import torch.nn as nn

model = nn.Linear(10, 5)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Move the ENTIRE model (all parameters and buffers) to the device
model = model.to(device)

# Check where the parameters live
print(f"Model device: {next(model.parameters()).device}")

# IMPORTANT: input data must also be on the same device!
x = torch.randn(32, 10, device=device)
output = model(x)
print(f"Output device: {output.device}")
```

---

## 3.7 Hands-On Code — Google Colab Cells

### Cell 1: Your First nn.Module

```python
# ============================================================================
# CELL 1: Building your first nn.Module model
# ============================================================================
import torch
import torch.nn as nn

class FirstModel(nn.Module):
    def __init__(self):
        super().__init__()  # ALWAYS call this first
        self.layer1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(8, 3)

    def forward(self, x):
        x = self.layer1(x)   # [batch, 4] -> [batch, 8]
        x = self.relu(x)      # Nonlinearity (shape unchanged)
        x = self.layer2(x)   # [batch, 8] -> [batch, 3]
        return x

model = FirstModel()
print(model)
print(f"\nParameters: {sum(p.numel() for p in model.parameters())}")

x = torch.randn(16, 4)
output = model(x)
print(f"\nInput:  {x.shape}")
print(f"Output: {output.shape}")
print(f"Predictions: {output.argmax(dim=1)}")
```

### Cell 2: nn.Sequential Shortcut

```python
# ============================================================================
# CELL 2: Building the same model with nn.Sequential
# ============================================================================
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
)

print(model)
print(f"\nParameters: {sum(p.numel() for p in model.parameters()):,}")

x = torch.randn(32, 784)
output = model(x)
print(f"Input: {x.shape} -> Output: {output.shape}")
```

### Cell 3: Configurable MLP

```python
# ============================================================================
# CELL 3: A configurable MLP with BatchNorm and Dropout
# ============================================================================
import torch
import torch.nn as nn

class ConfigurableMLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, num_classes, dropout=0.3):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

# Test different architectures easily:
small = ConfigurableMLP(20, [64, 32], 5)
medium = ConfigurableMLP(20, [256, 128, 64], 5)
large = ConfigurableMLP(20, [512, 256, 128, 64], 5)

for name, m in [("Small", small), ("Medium", medium), ("Large", large)]:
    params = sum(p.numel() for p in m.parameters())
    x = torch.randn(8, 20)
    out = m(x)
    print(f"{name:6s}: {params:>8,} params, output shape: {out.shape}")
```

### Cell 4: Residual Network

```python
# ============================================================================
# CELL 4: Residual (skip connection) network
# ============================================================================
import torch
import torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(size, size),
            nn.BatchNorm1d(size),
            nn.ReLU(),
            nn.Linear(size, size),
            nn.BatchNorm1d(size),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + x)   # Skip connection!

class ResNet(nn.Module):
    def __init__(self, input_size, hidden, num_blocks, num_classes):
        super().__init__()
        self.proj = nn.Linear(input_size, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.proj(x)
        x = self.blocks(x)
        return self.head(x)

model = ResNet(20, 64, 4, 5)
print(model)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Output: {model(torch.randn(8, 20)).shape}")
```

### Cell 5: Complete Training Example

```python
# ============================================================================
# CELL 5: Complete training loop with an nn.Module model
# ============================================================================
import torch
import torch.nn as nn

torch.manual_seed(42)

# === Generate synthetic classification data ===
n_samples = 500
n_features = 10
n_classes = 3

X = torch.randn(n_samples, n_features)
# Create labels based on a simple rule (so the model can learn something)
true_weights = torch.randn(n_features, n_classes)
logits = X @ true_weights
Y = logits.argmax(dim=1)

# Train/test split
n_train = 400
X_train, X_test = X[:n_train], X[n_train:]
Y_train, Y_test = Y[:n_train], Y[n_train:]

# === Define model ===
model = nn.Sequential(
    nn.Linear(n_features, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, n_classes),
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# === Training loop ===
print("Training:")
for epoch in range(50):
    model.train()
    predictions = model(X_train)
    loss = criterion(predictions, Y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        # Evaluate on test set
        model.eval()
        with torch.no_grad():
            test_preds = model(X_test)
            test_loss = criterion(test_preds, Y_test)
            accuracy = (test_preds.argmax(dim=1) == Y_test).float().mean()

        print(f"  Epoch {epoch+1:3d}: train_loss={loss.item():.4f}, "
              f"test_loss={test_loss.item():.4f}, test_acc={accuracy:.1%}")

# === Final evaluation ===
model.eval()
with torch.no_grad():
    final_preds = model(X_test).argmax(dim=1)
    final_acc = (final_preds == Y_test).float().mean()
print(f"\nFinal test accuracy: {final_acc:.1%}")
```

### Cell 6: Weight Initialization

```python
# ============================================================================
# CELL 6: Custom weight initialization
# ============================================================================
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(100, 50),
    nn.ReLU(),
    nn.Linear(50, 10),
)

print("=== Before Custom Init ===")
print(f"Layer 0 weight std: {model[0].weight.std():.4f}")
print(f"Layer 0 bias mean:  {model[0].bias.mean():.4f}")

def custom_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        nn.init.zeros_(m.bias)

model.apply(custom_init)

print("\n=== After Custom Init ===")
print(f"Layer 0 weight std: {model[0].weight.std():.4f}")
print(f"Layer 0 bias mean:  {model[0].bias.mean():.4f}")
```

### Cell 7: Model Inspection

```python
# ============================================================================
# CELL 7: Inspecting and understanding a model
# ============================================================================
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 10),
)

print("=== Architecture ===")
print(model)

print("\n=== Parameter Summary ===")
total = 0
for name, param in model.named_parameters():
    total += param.numel()
    grad = "trainable" if param.requires_grad else "frozen"
    print(f"  {name:25s} {str(param.shape):20s} {param.numel():>8,}  {grad}")
print(f"  {'TOTAL':25s} {'':20s} {total:>8,}")

print("\n=== State Dict Keys ===")
for key in model.state_dict().keys():
    print(f"  {key}")

print(f"\n=== Device ===")
print(f"Parameters on: {next(model.parameters()).device}")
```

---

## 3.8 Section 3 Summary — What You Learned and Why It Matters

**nn.Module** is the base class for every neural network in PyTorch. You inherit from it, define layers in `__init__`, and define the forward computation in `forward()`. Calling `super().__init__()` is mandatory. Using `model(x)` instead of `model.forward(x)` is required for hooks and autograd integration. These two rules are non-negotiable — violating either one causes subtle, hard-to-debug failures.

**Layers** are the building blocks you compose into a network. `nn.Linear` is the fundamental fully connected layer that computes `output = input @ weight.T + bias`. `nn.ReLU`, `nn.Sigmoid`, `nn.GELU`, and other activation functions introduce the nonlinearity that allows networks to learn complex patterns. `nn.Dropout` randomly zeros neurons during training for regularization. `nn.BatchNorm1d` normalizes layer inputs for training stability. Understanding what each layer does mathematically (not just what API to call) is what separates someone who uses PyTorch from someone who understands it.

**nn.Sequential** is a shortcut for simple linear stacks of layers. When you need skip connections, multiple inputs, conditional computation, or any custom logic in the forward pass, you write a custom `nn.Module` class with an explicit `forward()` method.

**nn.ModuleList and nn.ModuleDict** are registered containers that make dynamically constructed layers visible to the model's parameter tracking system. Never use plain Python lists or dicts to store layers — their parameters will be invisible to the optimizer, invisible to `.to(device)`, and invisible to `state_dict()`.

**Weight initialization** determines where parameters start. PyTorch's defaults (Kaiming for Linear layers) are good for most cases. When you need custom initialization, use `nn.init` functions and `model.apply()`.

**The complete training loop** brings together everything from Sections 1 through 3: create tensors (Section 1), define a model with `nn.Module` (Section 3), compute gradients with autograd (Section 2), and update weights with an optimizer. The pattern is always: `model.train()` → `optimizer.zero_grad()` → `output = model(input)` → `loss = criterion(output, target)` → `loss.backward()` → `optimizer.step()`.

In Section 4, we will go deeper into the training loop itself — loss functions, optimizers, learning rate schedulers, and the engineering details that make training work reliably in practice.

---

*End of Section 3. Proceed to Section 4: The Training Loop when ready.*
