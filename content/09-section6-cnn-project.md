# The Complete PyTorch Learning Guide
## Section 6: End-to-End Project — Image Classification with a CNN

---

# SECTION 6: End-to-End Image Classification with a CNN

This is the section where everything comes together. In Sections 1 through 5, you learned individual skills: creating tensors (Section 1), computing gradients (Section 2), defining neural networks (Section 3), running the training loop (Section 4), and building data pipelines (Section 5). Section 6 weaves all of these into a single, complete project that you can run from start to finish in a Google Colab notebook.

We will build an image classifier that recognizes objects in photographs using a **Convolutional Neural Network (CNN)**. Along the way, you will encounter new concepts specific to computer vision (convolutions, pooling, feature maps), and I will explain each one with the same depth and intuitiveness you have come to expect from this guide. Every piece of code will be traced back to the section where the underlying concept was taught, so you can see exactly how the foundations support the full structure.

By the end of this section, you will have a trained model that achieves meaningful accuracy on a real image dataset, and you will understand every single line of code that made it happen.

---

## 6.1 Jargon Buster — Computer Vision and CNN Terminology

Before we build anything, let us define every new term that will appear in this section. Some of these terms build on concepts from earlier sections (which will be noted), and some are entirely new.

**Convolutional Neural Network (CNN)**: A type of neural network specifically designed for grid-structured data like images. Instead of connecting every input pixel to every neuron (as a fully connected layer would), a CNN uses small learnable filters that slide across the image, detecting local patterns like edges, textures, and shapes. This design has two major advantages: it dramatically reduces the number of parameters (making the model feasible for large images), and it makes the model translation-invariant (it can detect a cat whether the cat is in the top-left or bottom-right of the image).

**Convolution (in the deep learning sense)**: The core operation of a CNN. A small grid of learnable weights (called a filter or kernel) slides across the input image. At each position, the filter is multiplied element-wise with the overlapping patch of the image, and the results are summed to produce a single output value. This operation is repeated at every position across the image, producing a 2D output called a feature map. Think of it as the filter asking "does the pattern I am looking for exist at this location?" at every location in the image.

**Filter (Kernel)**: A small matrix of learnable weights, typically 3x3 or 5x5, that detects a specific pattern in the image. A 3x3 filter has 9 learnable weights. In the early layers of a CNN, filters learn to detect simple patterns like horizontal edges, vertical edges, and color gradients. In deeper layers, filters detect increasingly complex patterns like textures, object parts, and eventually whole objects. A convolutional layer has multiple filters, each learning to detect a different pattern.

**Feature Map (Activation Map)**: The 2D output produced by sliding one filter across the input. If the filter detects horizontal edges, the feature map will have high values at locations where horizontal edges exist and low values elsewhere. A convolutional layer with 32 filters produces 32 feature maps, each highlighting a different type of pattern. The collection of all feature maps from one layer is a 3D tensor of shape [num_filters, height, width].

**Channel**: A single 2D "slice" of an image or feature map. A color image has 3 channels (Red, Green, Blue). After the first convolutional layer, the number of channels equals the number of filters in that layer. The terms "channel" and "feature map" are often used interchangeably when referring to the output of a convolutional layer.

**Stride**: How many pixels the filter moves at each step as it slides across the image. A stride of 1 means the filter moves one pixel at a time (producing an output nearly the same size as the input). A stride of 2 means the filter moves two pixels at a time (producing an output roughly half the size of the input). Larger strides reduce the spatial dimensions more aggressively.

**Padding**: Adding extra pixels (usually zeros) around the border of the image before applying the convolution. Without padding, the output feature map is smaller than the input (because the filter cannot extend past the edges). With "same" padding (padding=1 for a 3x3 filter), the output has the same spatial dimensions as the input. Padding preserves spatial information at the borders of the image.

**Pooling**: A downsampling operation that reduces the spatial dimensions (height and width) of the feature maps. The most common type is **Max Pooling**, which slides a small window (typically 2x2) across the feature map and takes the maximum value in each window. This reduces the size by a factor of 2 in each dimension (a 32x32 feature map becomes 16x16). Pooling serves two purposes: it reduces the computational cost of subsequent layers, and it provides a degree of translational invariance (the exact position of a feature matters less).

**Receptive Field**: The region of the original input image that influences a single pixel in a feature map. In the first convolutional layer with a 3x3 filter, each output pixel "sees" a 3x3 patch of the input. In the second layer (also 3x3), each output pixel sees a 5x5 patch of the original input. As you go deeper, the receptive field grows, allowing deeper layers to detect patterns that span larger portions of the image. This is how CNNs build a hierarchy from local features (edges) to global features (objects).

**Feature Extraction (Backbone)**: The convolutional part of a CNN that progressively transforms the raw image into a compact representation of its contents. The backbone consists of alternating convolutional layers and pooling layers that reduce spatial dimensions while increasing the number of channels (feature maps). By the end of the backbone, a 224x224x3 image might be represented as a 7x7x512 feature volume, where each of the 512 channels captures a different high-level concept.

**Classification Head**: The fully connected layers at the end of a CNN that take the extracted features and produce class predictions. The feature volume from the backbone is first flattened into a 1D vector (using the `flatten` operation from Section 1.5), then passed through one or more `nn.Linear` layers (from Section 3.3) that map it to the number of output classes.

**Data Augmentation**: The practice of applying random transformations (flipping, cropping, rotating, color changes) to training images to artificially increase the diversity of the training set. Augmentation is one of the most effective techniques for preventing overfitting in image classification, especially when the dataset is small. We covered the transform pipeline in Section 5.4.

---

## 6.2 How Convolutions Work — Building Intuition

Before writing any CNN code, let us build a deep, intuitive understanding of what a convolution actually does. This understanding will make every design decision in the architecture feel natural rather than arbitrary.

### 6.2.1 The Sliding Window Analogy

Imagine you are looking at a large photograph through a tiny magnifying glass that shows only a 3x3 pixel area. You start at the top-left corner and note what you see. Then you slide the magnifying glass one pixel to the right and note what you see there. You continue sliding across the entire row, then move down one pixel and repeat. By the time you have scanned the entire image, you have a complete set of observations about what is happening at every 3x3 location.

Now imagine that your magnifying glass is not just a passive window but an active pattern detector. It has 9 numbers (the filter weights) that it multiplies with the 9 pixels it currently sees, and it sums the products into a single "score." If the 9 pixels match the pattern the filter is looking for, the score is high. If they do not match, the score is low. The collection of all these scores, arranged in the same spatial layout as the image, is the feature map.

This is exactly what a convolutional layer does. The filter (magnifying glass) slides across the image (the photograph), computing a score at each location (the feature map).

### 6.2.2 A Concrete Example in Code

Let us perform a convolution manually on a tiny image to see every number and understand the mechanics completely.

```python
import torch
import torch.nn as nn

# A tiny 5x5 grayscale image (1 channel).
# Think of this as pixel brightness values (0=black, 1=white).
# This particular pattern has bright pixels forming a vertical line
# in the middle column.
image = torch.tensor([[
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
]]).unsqueeze(0)  # Shape: [1, 1, 5, 5] — [batch, channels, height, width]

# Create a convolutional layer with 1 filter of size 3x3.
# We will manually set the filter weights to detect vertical edges.
conv = nn.Conv2d(
    in_channels=1,      # Input has 1 channel (grayscale)
    out_channels=1,     # We want 1 output feature map (1 filter)
    kernel_size=3,      # Filter is 3x3 pixels
    padding=0,          # No padding (output will be smaller than input)
    bias=False          # Disable bias for clarity
)

# Manually set the filter weights to a vertical edge detector.
# This filter has negative values on the left, zeros in the middle,
# and positive values on the right. When it overlaps a vertical edge
# (dark-to-bright transition from left to right), the sum is large.
vertical_edge_filter = torch.tensor([[
    [[-1.0, 0.0, 1.0],
     [-1.0, 0.0, 1.0],
     [-1.0, 0.0, 1.0]]
]])
conv.weight.data = vertical_edge_filter

# Apply the convolution
output = conv(image)

print("Input image (5x5):")
print(image.squeeze())
print(f"\nFilter (3x3):")
print(vertical_edge_filter.squeeze())
print(f"\nOutput feature map (3x3):")
print(output.squeeze().detach())
# The output shows where vertical edges are in the image.

# Let us trace the computation for the center pixel of the output.
# The filter is centered at position (1,1) of the output,
# which means it overlaps rows 0-2 and columns 0-2 of the input.
# The 3x3 patch of the input at that position is:
patch = image[0, 0, 0:3, 0:3]
print(f"\nPatch at output position (1,1):")
print(patch)
# Element-wise multiply and sum:
manual_result = (patch * vertical_edge_filter.squeeze()).sum()
print(f"Manual computation: {manual_result.item()}")
print(f"Conv2d output at (1,1): {output[0, 0, 1, 1].item()}")
# They should match exactly.
```

### 6.2.3 From Edges to Objects — The Hierarchy of Features

A CNN typically has many convolutional layers stacked on top of each other. Each layer detects patterns in the output of the previous layer. This creates a hierarchy of progressively more complex features.

In the first layer, the filters learn to detect simple, local patterns: horizontal edges, vertical edges, diagonal edges, and color gradients. These are the most basic visual features, present in every image regardless of its content.

In the second and third layers, the filters combine edge detections from the first layer into more complex patterns: corners, curves, textures (like fur, wood grain, or fabric), and small shapes (like circles or rectangles). Each filter in these layers has a larger effective receptive field because it operates on the already-processed output of the previous layers.

In the deeper layers, the filters combine textures and shapes into recognizable object parts: eyes, wheels, windows, legs. By the final convolutional layer, the feature maps represent high-level, abstract concepts: "this looks like a face," "this looks like a car," "this looks like a building."

This hierarchy is not programmed by the engineer. It emerges naturally from training. The gradient descent process discovers that detecting edges first, then textures, then parts, then objects is the most effective strategy for the classification task. This is one of the most remarkable properties of deep learning.

### 6.2.4 Multiple Channels — How Filters Handle Color Images

A color image has 3 channels (Red, Green, Blue), so the input to the first convolutional layer is a 3D tensor of shape [3, height, width]. A single filter in this layer is not a 2D grid but a 3D block: it has dimensions [3, kernel_height, kernel_width]. The filter has separate weights for each input channel, and the convolution computes the element-wise product across all channels simultaneously, summing everything into a single 2D output.

If the first convolutional layer has 32 filters, each of shape [3, 3, 3] (3 input channels, 3x3 spatial), the layer produces 32 output feature maps. The next layer's filters then have shape [32, 3, 3] (32 input channels from the previous layer, 3x3 spatial). This is why the number of channels typically increases through the network: 3 -> 32 -> 64 -> 128 -> 256.

```python
import torch
import torch.nn as nn

# A color image: 3 channels, 32x32 pixels
image = torch.randn(1, 3, 32, 32)   # [batch=1, channels=3, H=32, W=32]

# First conv layer: 3 input channels -> 16 output channels (16 filters)
conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)

# Each of the 16 filters has shape [3, 3, 3]:
# 3 input channels x 3x3 spatial = 27 weights per filter
print(f"Conv1 weight shape: {conv1.weight.shape}")
# torch.Size([16, 3, 3, 3]) — 16 filters, each [3, 3, 3]
print(f"Conv1 parameters: {conv1.weight.numel() + conv1.bias.numel()}")
# 16 * 3 * 3 * 3 = 432 weights + 16 biases = 448 parameters

output1 = conv1(image)
print(f"\nInput:  {image.shape}")      # [1, 3, 32, 32]
print(f"Output: {output1.shape}")       # [1, 16, 32, 32]
# The spatial dimensions stayed the same (32x32) because we used padding=1.
# The channel dimension changed from 3 to 16 (16 feature maps).

# Second conv layer: 16 input channels -> 32 output channels
conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
output2 = conv2(output1)
print(f"After conv2: {output2.shape}")  # [1, 32, 32, 32]
# Now we have 32 feature maps, each capturing a different pattern.
```

### 6.2.5 Pooling — Shrinking the Spatial Dimensions

After each convolutional layer (or every few layers), we apply pooling to reduce the spatial dimensions. The most common form is **Max Pooling** with a 2x2 window and stride 2: it divides the feature map into non-overlapping 2x2 blocks and keeps only the maximum value from each block. This halves both the height and the width.

```python
import torch
import torch.nn as nn

# A feature map: 1 sample, 1 channel, 4x4 spatial
feature_map = torch.tensor([[
    [[1.0, 3.0, 2.0, 4.0],
     [5.0, 6.0, 7.0, 8.0],
     [9.0, 2.0, 1.0, 3.0],
     [4.0, 7.0, 6.0, 5.0]]
]])

pool = nn.MaxPool2d(kernel_size=2, stride=2)
pooled = pool(feature_map)

print(f"Before pooling: {feature_map.shape}")  # [1, 1, 4, 4]
print(f"After pooling:  {pooled.shape}")        # [1, 1, 2, 2]
print(f"\nOriginal:\n{feature_map.squeeze()}")
print(f"\nPooled:\n{pooled.squeeze()}")
# Top-left 2x2 block: [1, 3, 5, 6] -> max = 6
# Top-right 2x2 block: [2, 4, 7, 8] -> max = 8
# Bottom-left 2x2 block: [9, 2, 4, 7] -> max = 9
# Bottom-right 2x2 block: [1, 3, 6, 5] -> max = 6
# Result: [[6, 8], [9, 6]]

# With a realistic feature volume:
features = torch.randn(1, 64, 32, 32)     # 64 channels, 32x32 spatial
pooled = pool(features)
print(f"\nRealistic: {features.shape} -> {pooled.shape}")
# [1, 64, 32, 32] -> [1, 64, 16, 16]
# Channels stay the same (64). Spatial shrinks by 2x in each direction.
```

Pooling is important because it progressively reduces the amount of computation needed (fewer spatial positions means fewer multiplications) and because it increases each neuron's effective receptive field (after pooling, a 3x3 filter on the reduced feature map covers a 6x6 region of the original input). The information is not "lost" by pooling because the most important signal (the maximum activation) is preserved.

### 6.2.6 The CNN Pipeline: Convolve, Activate, Pool, Repeat

The typical CNN pattern alternates convolution, activation (ReLU), and pooling. Each cycle extracts more abstract features from a smaller spatial area. After several cycles, the spatial dimensions are small enough (say, 7x7 or 4x4) that we can flatten the feature volume and pass it through fully connected layers for classification.

```
Input Image: [batch, 3, 32, 32]

    ┌─ Conv2d(3, 32, 3, padding=1)    →  [batch, 32, 32, 32]  (32 feature maps)
    │  ReLU()                          →  [batch, 32, 32, 32]
    │  MaxPool2d(2)                    →  [batch, 32, 16, 16]  (spatial halved)
    │
    ├─ Conv2d(32, 64, 3, padding=1)   →  [batch, 64, 16, 16]  (64 feature maps)
    │  ReLU()                          →  [batch, 64, 16, 16]
    │  MaxPool2d(2)                    →  [batch, 64, 8, 8]    (spatial halved)
    │
    ├─ Conv2d(64, 128, 3, padding=1)  →  [batch, 128, 8, 8]   (128 feature maps)
    │  ReLU()                          →  [batch, 128, 8, 8]
    │  MaxPool2d(2)                    →  [batch, 128, 4, 4]   (spatial halved)
    │
    ├─ Flatten(1)                      →  [batch, 128*4*4] = [batch, 2048]
    │
    ├─ Linear(2048, 256) + ReLU        →  [batch, 256]
    │  Dropout(0.5)
    │
    └─ Linear(256, 10)                 →  [batch, 10]  (10 class logits)
```

Notice the pattern: as we go deeper, the spatial dimensions shrink (32 -> 16 -> 8 -> 4) while the number of channels grows (3 -> 32 -> 64 -> 128). This is the fundamental trade-off in CNNs: we are condensing spatial detail into increasingly rich feature descriptions.

---

## 6.3 Building the CNN Model — Line by Line

Now let us build a complete CNN model class, explaining every line, every parameter choice, and every design decision.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ImageClassifier(nn.Module):
    """
    A Convolutional Neural Network for image classification.

    This model follows the classic CNN architecture pattern:
    1. Feature extraction: alternating Conv2d + ReLU + MaxPool2d blocks
       that progressively extract higher-level features from the image.
    2. Classification: fully connected layers that map the extracted
       features to class probabilities.

    The architecture is designed for 32x32 color images (like CIFAR-10).
    For 224x224 images (like ImageNet), you would add more convolutional
    blocks or use a pre-trained backbone (covered in Section 9).

    Args:
        num_classes: The number of output categories. For CIFAR-10 this is 10.
                     For a cat-vs-dog classifier, this would be 2.
    """

    def __init__(self, num_classes=10):
        # Call the parent constructor to initialize nn.Module's internals.
        # (Section 3.2.2 explained why this is mandatory.)
        super().__init__()

        # ================================================================
        # FEATURE EXTRACTION BLOCK 1
        # ================================================================
        # The first convolutional layer receives the raw image.
        # Input shape: [batch, 3, 32, 32] — 3 channels (RGB), 32x32 pixels.
        #
        # nn.Conv2d parameters:
        #   in_channels=3:    The image has 3 color channels (RGB).
        #   out_channels=32:  This layer has 32 filters. Each filter learns
        #                     to detect a different pattern (edges, colors, etc.).
        #                     32 is a common starting point. More filters =
        #                     more capacity but more computation and memory.
        #   kernel_size=3:    Each filter is 3x3 pixels. This is the most
        #                     common size — large enough to detect edges and
        #                     small patterns, small enough to be efficient.
        #   padding=1:        Add 1 pixel of zeros around the image border.
        #                     With a 3x3 filter and padding=1, the output
        #                     spatial dimensions equal the input (32x32).
        #                     Without padding, the output would be 30x30
        #                     (losing 2 pixels, one on each side).
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=32, kernel_size=3, padding=1
        )
        # After conv1: [batch, 32, 32, 32]
        # Parameters: 32 filters * (3 channels * 3 * 3 weights + 1 bias) = 32 * 28 = 896

        # Batch normalization after the convolution, before the activation.
        # (Section 3.3.4 explained BatchNorm.) For 2D feature maps, we use
        # BatchNorm2d (not BatchNorm1d which is for flat vectors).
        # The argument is the number of channels in the feature maps.
        self.bn1 = nn.BatchNorm2d(32)

        # ================================================================
        # FEATURE EXTRACTION BLOCK 2
        # ================================================================
        # Takes the 32 feature maps from block 1 and produces 64 feature maps.
        # The input spatial size is now 16x16 (after pooling in the forward pass).
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=3, padding=1
        )
        # After conv2: [batch, 64, 16, 16]
        self.bn2 = nn.BatchNorm2d(64)

        # ================================================================
        # FEATURE EXTRACTION BLOCK 3
        # ================================================================
        # Takes 64 feature maps and produces 128 feature maps.
        # Input spatial size is 8x8 (after second pooling).
        self.conv3 = nn.Conv2d(
            in_channels=64, out_channels=128, kernel_size=3, padding=1
        )
        # After conv3: [batch, 128, 8, 8]
        self.bn3 = nn.BatchNorm2d(128)

        # ================================================================
        # POOLING
        # ================================================================
        # Max pooling with a 2x2 window and stride 2.
        # This halves the spatial dimensions each time it is applied.
        # We define it once and reuse it (it has no learnable parameters).
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ================================================================
        # CLASSIFICATION HEAD
        # ================================================================
        # After 3 conv+pool blocks on a 32x32 input:
        #   32x32 -> pool -> 16x16 -> pool -> 8x8 -> pool -> 4x4
        # With 128 channels, the feature volume is [batch, 128, 4, 4].
        # Flattening gives 128 * 4 * 4 = 2048 features.
        #
        # nn.Linear (Section 3.3.1) transforms this flat vector into
        # class scores.
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

        # Dropout (Section 3.3.3) for regularization.
        # Applied only in the classification head, not in the conv layers.
        # p=0.5 means each neuron has a 50% chance of being zeroed during training.
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        """
        Define how data flows through the network.

        This method is called by model(x) (via __call__, as explained in
        Section 3.2.4). It receives a batch of images and returns a batch
        of class logits.

        Args:
            x: Input tensor of shape [batch_size, 3, 32, 32].
               The 3 channels are RGB. Pixel values should be normalized
               (not raw 0-255 integers).

        Returns:
            Tensor of shape [batch_size, num_classes] — raw logits.
            These are NOT probabilities. Pass them to nn.CrossEntropyLoss
            (which applies log-softmax internally) or to torch.softmax()
            if you want probabilities.
        """
        # ---- Block 1: Conv -> BatchNorm -> ReLU -> Pool ----
        # Input x: [batch, 3, 32, 32]
        x = self.conv1(x)          # [batch, 32, 32, 32] — 32 feature maps, same spatial size
        x = self.bn1(x)            # [batch, 32, 32, 32] — normalized (shape unchanged)
        x = F.relu(x)              # [batch, 32, 32, 32] — negative values set to zero
        x = self.pool(x)           # [batch, 32, 16, 16] — spatial halved by max pooling

        # ---- Block 2: Conv -> BatchNorm -> ReLU -> Pool ----
        x = self.conv2(x)          # [batch, 64, 16, 16] — 64 feature maps
        x = self.bn2(x)            # [batch, 64, 16, 16]
        x = F.relu(x)              # [batch, 64, 16, 16]
        x = self.pool(x)           # [batch, 64, 8, 8]   — spatial halved again

        # ---- Block 3: Conv -> BatchNorm -> ReLU -> Pool ----
        x = self.conv3(x)          # [batch, 128, 8, 8]  — 128 feature maps
        x = self.bn3(x)            # [batch, 128, 8, 8]
        x = F.relu(x)              # [batch, 128, 8, 8]
        x = self.pool(x)           # [batch, 128, 4, 4]  — spatial halved again

        # ---- Transition: Flatten ----
        # The feature volume [batch, 128, 4, 4] must become a flat vector
        # [batch, 2048] before it can enter the fully connected layers.
        # (Section 1.5.4 explained the flatten operation.)
        # flatten(1) means "flatten from dimension 1 onward, keep dim 0 (batch)"
        x = x.flatten(1)           # [batch, 128*4*4] = [batch, 2048]

        # ---- Classification Head: FC -> ReLU -> Dropout -> FC ----
        x = self.fc1(x)            # [batch, 256]
        x = F.relu(x)              # [batch, 256]
        x = self.dropout(x)        # [batch, 256] — randomly zeros 50% during training
        x = self.fc2(x)            # [batch, num_classes] — the final logits

        return x
```

### 6.3.1 Verifying the Model with a Shape Trace

Before training, we always run a dummy input through the model to verify that all the shapes connect correctly. A single wrong dimension will cause a runtime error, and catching it now saves time.

```python
import torch

model = ImageClassifier(num_classes=10)

# Create a fake batch that matches CIFAR-10 dimensions
dummy_input = torch.randn(4, 3, 32, 32)   # 4 images, 3 channels, 32x32

# Run the forward pass
dummy_output = model(dummy_input)

print(f"Input shape:  {dummy_input.shape}")    # [4, 3, 32, 32]
print(f"Output shape: {dummy_output.shape}")    # [4, 10]
print(f"Output (logits for first sample): {dummy_output[0].detach()}")
print()

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print()

# Detailed parameter breakdown by layer
print("Parameter breakdown:")
for name, param in model.named_parameters():
    print(f"  {name:25s} shape={str(param.shape):25s} params={param.numel():>8,}")
```

### 6.3.2 Understanding the Parameter Count

Let us manually compute the parameter count to verify our understanding. This exercise connects directly to the tensor shapes from Section 1.4 and the layer mechanics from Section 3.3.

The first convolutional layer (`conv1`) has 32 filters, each of shape [3, 3, 3] (3 input channels, 3x3 spatial). That is 32 x (3 x 3 x 3) = 32 x 27 = 864 weights plus 32 biases, totaling 896 parameters. Each filter produces one feature map by sliding across the entire image, but the filter itself has only 27 weights regardless of the image size. This parameter sharing is what makes CNNs efficient: a fully connected layer processing a 32x32x3 = 3072-pixel image with 32 outputs would need 3072 x 32 = 98,304 weights, over 100x more than the convolutional layer.

The first batch normalization layer (`bn1`) has 32 learnable scale (gamma) parameters and 32 learnable shift (beta) parameters, totaling 64. It also maintains 32 running_mean and 32 running_var values, but these are buffers (not parameters) and are not updated by the optimizer.

The first fully connected layer (`fc1`) connects 2048 inputs to 256 outputs: 2048 x 256 = 524,288 weights plus 256 biases = 524,544 parameters. This single layer has more parameters than all three convolutional layers combined, which is typical. The convolutional layers are parameter-efficient because of weight sharing; the fully connected layers are not.

---

## 6.4 The Complete Project — Step by Step

Now let us assemble the entire project: data loading, model definition, training, and evaluation. This is the code you will run in Colab. Each step is explained in depth, and every section of the guide it connects to is referenced.

### 6.4.1 Step 1: Setup and Configuration

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time

# ================================================================
# CONFIGURATION
# ================================================================
# Centralizing all hyperparameters in one place makes it easy to
# experiment with different settings. This is a best practice for
# any machine learning project. (Section 4.1 defined hyperparameters
# as settings you choose before training starts.)

config = {
    "batch_size": 128,        # Samples per batch (Section 5.3)
    "learning_rate": 0.001,   # Adam's initial LR (Section 4.3)
    "weight_decay": 1e-4,     # L2 regularization strength (Section 4.1)
    "epochs": 25,             # Number of passes through the training data
    "num_classes": 10,        # CIFAR-10 has 10 classes
    "patience": 7,            # Early stopping patience (Section 4.5)
}

# Device selection (Section 1.7)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

### 6.4.2 Step 2: Data Pipeline

This step builds the complete data pipeline from Section 5: download the dataset, define transform pipelines (with augmentation for training, without for testing), create DataLoaders with proper configuration, and inspect the data to verify everything is correct.

```python
# ================================================================
# DATA TRANSFORMS (Section 5.4)
# ================================================================
# Training transforms include random augmentations that artificially
# increase the diversity of the training set, helping prevent overfitting.

train_transform = transforms.Compose([
    # Randomly crop a 32x32 patch from a 40x40 padded image.
    # This shifts the image by up to 4 pixels in any direction,
    # teaching the model that object position is not important.
    transforms.RandomCrop(32, padding=4),

    # Randomly flip the image horizontally with 50% probability.
    # A car facing left is still a car facing right.
    transforms.RandomHorizontalFlip(),

    # Convert PIL Image to PyTorch tensor and scale pixels from [0, 255] to [0, 1].
    transforms.ToTensor(),

    # Normalize each channel to approximately zero mean and unit variance
    # using statistics computed from the CIFAR-10 training set.
    # (Section 5.4 explained why we use training-set statistics.)
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    ),
])

# Test transforms: NO random augmentation.
# Evaluation must be deterministic (same image always gives same result).
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    ),
])

# ================================================================
# DOWNLOAD AND LOAD DATASETS (Section 5.6)
# ================================================================
train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=test_transform
)

# CIFAR-10 class names (for human-readable output)
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

print(f"Training samples:   {len(train_dataset):,}")     # 50,000
print(f"Test samples:       {len(test_dataset):,}")       # 10,000
print(f"Classes:            {len(class_names)}")
print(f"Image shape:        {train_dataset[0][0].shape}") # [3, 32, 32]
print(f"Classes:            {class_names}")

# ================================================================
# DATALOADERS (Section 5.3)
# ================================================================
train_loader = DataLoader(
    train_dataset,
    batch_size=config["batch_size"],
    shuffle=True,           # Randomize order each epoch (essential for training)
    num_workers=2,          # Parallel data loading (2 background processes)
    pin_memory=True,        # Faster CPU-to-GPU transfer
)

test_loader = DataLoader(
    test_dataset,
    batch_size=256,         # Larger batch for evaluation (no gradients = less memory)
    shuffle=False,          # Never shuffle test data
    num_workers=2,
    pin_memory=True,
)

# Verify by examining one batch
images, labels = next(iter(train_loader))
print(f"\nBatch images shape: {images.shape}")     # [128, 3, 32, 32]
print(f"Batch labels shape: {labels.shape}")        # [128]
print(f"Label values: {labels[:10].tolist()}")
print(f"Label names:  {[class_names[l] for l in labels[:10].tolist()]}")
```

### 6.4.3 Step 3: Model, Loss, Optimizer, Scheduler

```python
# ================================================================
# MODEL (Section 3 + Section 6.3)
# ================================================================
# We use the ImageClassifier class defined in Section 6.3.
# (In a Colab notebook, the class definition would be in a previous cell.)

model = ImageClassifier(num_classes=config["num_classes"])
model = model.to(device)   # Move ALL parameters to GPU (Section 1.7)
print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

# ================================================================
# LOSS FUNCTION (Section 4.2)
# ================================================================
# CrossEntropyLoss for multi-class classification.
# It expects raw logits (not softmax probabilities) and integer labels.
criterion = nn.CrossEntropyLoss()

# ================================================================
# OPTIMIZER (Section 4.3)
# ================================================================
# AdamW with weight decay for regularization.
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config["learning_rate"],
    weight_decay=config["weight_decay"]
)

# ================================================================
# LEARNING RATE SCHEDULER (Section 4.4)
# ================================================================
# Cosine annealing smoothly reduces the learning rate from the initial
# value to near zero over the course of training. This allows large
# steps early (fast progress) and small steps late (fine-tuning).
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=config["epochs"]
)
```

### 6.4.4 Step 4: The Training and Evaluation Functions

These functions follow the exact pattern from Section 4.5, adapted for our CNN and with detailed metric tracking.

```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Train the model for one complete pass through the training dataset.

    This function implements the training loop from Section 4.5:
    for each batch: zero_grad -> forward -> loss -> backward -> clip -> step.
    """
    model.train()   # Enable dropout and use batch statistics for batchnorm

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        # Move data to GPU (Section 1.7)
        images = images.to(device)
        labels = labels.to(device)

        # The five-step training pattern (Section 4.5):
        optimizer.zero_grad()                    # Clear old gradients
        outputs = model(images)                  # Forward pass (builds graph)
        loss = criterion(outputs, labels)        # Compute loss (scalar)
        loss.backward()                          # Compute gradients via autograd
        torch.nn.utils.clip_grad_norm_(          # Clip gradients (Section 4.5.4)
            model.parameters(), max_norm=1.0
        )
        optimizer.step()                         # Update weights

        # Track metrics
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        # outputs.max(1) returns (values, indices) along dim=1.
        # The indices are the predicted class for each sample.
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        # predicted.eq(labels) returns a boolean tensor (True where correct).
        # .sum().item() counts the number of correct predictions.

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    """
    Evaluate the model on a dataset without updating weights.

    Uses model.eval() and torch.no_grad() as explained in Section 2.6.
    """
    model.eval()    # Disable dropout, use running stats for batchnorm

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():   # No gradient tracking (saves memory and time)
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc
```

### 6.4.5 Step 5: The Training Loop with Early Stopping

```python
# ================================================================
# TRAINING LOOP (Section 4.5 — the full pattern)
# ================================================================
best_test_acc = 0.0
best_model_state = None
patience_counter = 0
history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "lr": []}

print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | "
      f"{'Test Loss':>9} | {'Test Acc':>8} | {'LR':>10} | {'Time':>6} | Status")
print("-" * 90)

total_start = time.time()

for epoch in range(config["epochs"]):
    epoch_start = time.time()

    # Train for one epoch
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )

    # Evaluate on the test set
    test_loss, test_acc = evaluate(
        model, test_loader, criterion, device
    )

    # Update the learning rate schedule
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']

    # Record history for analysis
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)
    history["lr"].append(current_lr)

    # Early stopping check (Section 4.5)
    epoch_time = time.time() - epoch_start
    status = ""
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_counter = 0
        status = "*** new best ***"
    else:
        patience_counter += 1

    print(f"{epoch+1:5d} | {train_loss:10.4f} | {train_acc:8.1%} | "
          f"{test_loss:9.4f} | {test_acc:7.1%} | {current_lr:10.6f} | "
          f"{epoch_time:5.1f}s | {status}")

    if patience_counter >= config["patience"]:
        print(f"\nEarly stopping: test accuracy hasn't improved for "
              f"{config['patience']} epochs.")
        break

total_time = time.time() - total_start
print(f"\nTraining complete in {total_time:.1f}s ({total_time/60:.1f} minutes)")
print(f"Best test accuracy: {best_test_acc:.1%}")
```

### 6.4.6 Step 6: Load Best Model and Final Evaluation

```python
# ================================================================
# LOAD THE BEST MODEL (Section 8 preview)
# ================================================================
# During training, we saved the model state whenever test accuracy improved.
# Now we restore that best state for final evaluation.
model.load_state_dict(best_model_state)

# Final evaluation on the test set
final_loss, final_acc = evaluate(model, test_loader, criterion, device)
print(f"Final Test Loss:     {final_loss:.4f}")
print(f"Final Test Accuracy: {final_acc:.1%}")

# ================================================================
# PER-CLASS ACCURACY
# ================================================================
# This tells us which classes the model finds easy and which it struggles with.
model.eval()
class_correct = [0] * config["num_classes"]
class_total = [0] * config["num_classes"]

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)

        for i in range(labels.size(0)):
            label = labels[i].item()
            class_total[label] += 1
            if predicted[i].item() == label:
                class_correct[label] += 1

print(f"\n{'Class':<12} {'Correct':>8} {'Total':>6} {'Accuracy':>9}")
print("-" * 38)
for i in range(config["num_classes"]):
    acc = class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    print(f"{class_names[i]:<12} {class_correct[i]:>8} {class_total[i]:>6} {acc:>8.1%}")
```

### 6.4.7 Step 7: Making Predictions on Individual Images

```python
# ================================================================
# INFERENCE: Predicting on a single image
# ================================================================
# This is what you would do in a production setting (Section 10 preview).

model.eval()

# Get a single test image
test_image, true_label = test_dataset[0]   # One image from the test set
print(f"True label: {class_names[true_label]}")

# The model expects a BATCH, so we add a batch dimension.
# (Section 1.5.4 explained unsqueeze for adding dimensions.)
input_tensor = test_image.unsqueeze(0).to(device)
# Shape: [1, 3, 32, 32] — a batch of 1 image

with torch.no_grad():
    logits = model(input_tensor)               # [1, 10] — logits for 10 classes
    probabilities = F.softmax(logits, dim=1)   # [1, 10] — probabilities summing to 1
    confidence, predicted_class = probabilities.max(1)

print(f"Predicted:  {class_names[predicted_class.item()]}")
print(f"Confidence: {confidence.item():.1%}")
print(f"All probabilities:")
for i, (name, prob) in enumerate(zip(class_names, probabilities[0])):
    bar = "#" * int(prob.item() * 50)
    print(f"  {name:>10}: {prob.item():.3f} {bar}")
```

---

## 6.5 Analyzing Training Results — What to Look For

After training, the history dictionary contains the loss and accuracy curves. Analyzing these curves tells you whether training went well and guides your next steps.

```python
# Print the training history as a table for analysis
print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | "
      f"{'Test Loss':>9} | {'Test Acc':>8} | {'Gap':>6}")
print("-" * 60)
for i in range(len(history["train_loss"])):
    gap = history["train_acc"][i] - history["test_acc"][i]
    print(f"{i+1:5d} | {history['train_loss'][i]:10.4f} | "
          f"{history['train_acc'][i]:8.1%} | "
          f"{history['test_loss'][i]:9.4f} | "
          f"{history['test_acc'][i]:7.1%} | {gap:5.1%}")
```

There are three patterns to watch for in the training curves.

**Healthy training** shows both training and test loss decreasing together, with test loss slightly above training loss. The gap between training and test accuracy is small (under 5-10%). This means the model is learning genuinely useful features that generalize to unseen data.

**Overfitting** shows training loss continuing to decrease while test loss starts to increase after some point. The training accuracy keeps climbing (eventually toward 100%) while test accuracy plateaus or drops. The gap between the two widens over time. Solutions include adding more dropout, increasing weight decay, adding data augmentation, using a smaller model, or stopping training earlier (early stopping).

**Underfitting** shows both training and test loss remaining high, or decreasing very slowly. The model is not learning effectively. Solutions include using a larger model (more layers or more filters), increasing the learning rate, training for more epochs, or reducing regularization (less dropout, less weight decay).

---

## 6.6 Improving the Model — Next Steps

Once you have a baseline model working, there are systematic ways to improve it. Each of these connects to concepts covered throughout the guide.

**Data augmentation** (Section 5.4) is usually the highest-impact improvement. Adding more augmentations (random rotation, random erasing, mixup, cutout) forces the model to learn more robust features. Stronger augmentation allows you to train for more epochs without overfitting.

**Architecture changes** (Section 3.4) can increase model capacity. Adding more convolutional blocks, increasing the number of filters, or adding residual connections (Section 3.4.3) lets the model learn more complex features. However, larger models need more data and more regularization.

**Learning rate tuning** (Section 4.4) is one of the most impactful hyperparameter changes. Try learning rates from 1e-4 to 1e-2 on a logarithmic scale. A learning rate that is 2x too large will cause unstable training (oscillating loss). A learning rate that is 2x too small will just train more slowly.

**Transfer learning** (Section 9 preview) is the single most effective technique for image classification. Instead of training from scratch, you start with a model pre-trained on ImageNet (millions of images, 1000 classes) and fine-tune it on your specific task. Pre-trained models already know how to detect edges, textures, and object parts, so they only need to learn your specific classes.

---

## 6.7 Hands-On Code — Single Colab Cell (Complete Pipeline)

The following cell contains the entire project in one runnable block. Copy it into a Google Colab notebook (with GPU enabled) and run it. All the class definitions, data loading, training, and evaluation happen in sequence.

```python
# ============================================================================
# COMPLETE CIFAR-10 CNN PIPELINE — Run in Google Colab with GPU
# ============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import time

# --- Config ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# --- Model ---
class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# --- Data ---
train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
test_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
train_data = torchvision.datasets.CIFAR10('./data', True, download=True, transform=train_tf)
test_data = torchvision.datasets.CIFAR10('./data', False, download=True, transform=test_tf)
train_dl = DataLoader(train_data, 128, shuffle=True, num_workers=2, pin_memory=True)
test_dl = DataLoader(test_data, 256, shuffle=False, num_workers=2, pin_memory=True)
classes = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
print(f"Train: {len(train_data)}, Test: {len(test_data)}")

# --- Setup ---
model = CNN(10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# --- Train ---
best_acc = 0
for epoch in range(30):
    model.train()
    t_loss, t_correct, t_total = 0, 0, 0
    start = time.time()
    for imgs, labs in train_dl:
        imgs, labs = imgs.to(device), labs.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        t_loss += loss.item() * imgs.size(0)
        t_correct += (out.argmax(1) == labs).sum().item()
        t_total += labs.size(0)
    scheduler.step()

    model.eval()
    e_correct, e_total = 0, 0
    with torch.no_grad():
        for imgs, labs in test_dl:
            imgs, labs = imgs.to(device), labs.to(device)
            e_correct += (model(imgs).argmax(1) == labs).sum().item()
            e_total += labs.size(0)

    t_acc, e_acc = t_correct/t_total, e_correct/e_total
    best = " *" if e_acc > best_acc else ""
    best_acc = max(best_acc, e_acc)
    if (epoch+1) % 5 == 0 or best:
        print(f"Epoch {epoch+1:2d}: loss={t_loss/t_total:.4f} "
              f"train={t_acc:.1%} test={e_acc:.1%} "
              f"lr={optimizer.param_groups[0]['lr']:.5f} "
              f"time={time.time()-start:.1f}s{best}")

print(f"\nBest test accuracy: {best_acc:.1%}")

# --- Per-class ---
model.eval()
cls_ok = [0]*10; cls_n = [0]*10
with torch.no_grad():
    for imgs, labs in test_dl:
        imgs, labs = imgs.to(device), labs.to(device)
        preds = model(imgs).argmax(1)
        for p, l in zip(preds, labs):
            cls_n[l.item()] += 1
            if p.item() == l.item(): cls_ok[l.item()] += 1
print(f"\n{'Class':<12} Accuracy")
for i in range(10):
    print(f"{classes[i]:<12} {cls_ok[i]/cls_n[i]:.1%}")
```

---

## 6.8 Section 6 Summary — What You Learned and Why It Matters

This section brought together every concept from the entire guide into a single, working project. Let us trace the connections explicitly.

**Tensors (Section 1)** appear as the image batches `[batch, 3, 32, 32]`, the label vectors `[batch]`, the weight matrices inside every layer, the logit outputs `[batch, 10]`, and the loss scalar. Every tensor operation you learned (element-wise operations, matrix multiplication, reshaping with `flatten`, indexing with `argmax`) was used in this project.

**Autograd (Section 2)** powers the entire training loop. When you call `loss.backward()`, autograd walks backward through every convolution, batch normalization, ReLU activation, pooling operation, and linear layer, computing the gradient of the loss with respect to every single weight in the model. The `torch.no_grad()` context manager disables this during evaluation.

**nn.Module (Section 3)** provides the structure. The `ImageClassifier` class inherits from `nn.Module`, defines layers in `__init__`, and defines the data flow in `forward()`. Every layer type used in the CNN (`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `Linear`, `Dropout`) is an `nn.Module` subclass that we studied in Section 3.3.

**The Training Loop (Section 4)** is the engine. The five-step pattern (zero_grad, forward, loss, backward, step) runs for every batch. `CrossEntropyLoss` measures the error, `AdamW` updates the weights, `CosineAnnealingLR` adjusts the learning rate, gradient clipping prevents instability, and early stopping prevents overfitting.

**Data Pipelines (Section 5)** provide the fuel. `torchvision.datasets.CIFAR10` loads the data, `transforms.Compose` builds the preprocessing and augmentation pipeline, and `DataLoader` handles batching, shuffling, and parallel loading. The training loader shuffles and augments; the test loader does neither.

**New CNN concepts (Section 6)** introduced convolutions (filters that detect local patterns), pooling (downsampling for efficiency and invariance), feature maps (the output of each filter), and the progressive hierarchy from edges to textures to objects. The architectural pattern of increasing channels while decreasing spatial dimensions is the fundamental design principle of all CNNs.

The model you built in this section achieves approximately 85-90% accuracy on CIFAR-10, which is a solid result for a model trained from scratch without advanced techniques. State-of-the-art models achieve over 99% using techniques like transfer learning (Section 9), which we will cover later.

In Section 7, we will go deeper into model evaluation: confusion matrices, precision, recall, F1 score, and debugging strategies for when your model is not performing as expected.

---

*End of Section 6. Proceed to Section 7: Model Evaluation, Metrics, and Debugging when ready.*
