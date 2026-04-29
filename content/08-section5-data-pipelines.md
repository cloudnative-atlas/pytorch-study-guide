# The Complete PyTorch Learning Guide
## Section 5: Data Pipelines — Datasets and DataLoaders

---

# SECTION 5: Data Pipelines — Datasets and DataLoaders

Every neural network is only as good as the data it learns from. You can have the most sophisticated architecture and the most carefully tuned optimizer, but if your data pipeline is broken — if the labels are wrong, the normalization is off, the batches are poorly constructed, or the train/test split leaks information — the model will fail silently. It will train, it will produce numbers, but those numbers will be meaningless.

Section 5 teaches you how to build robust, efficient data pipelines in PyTorch. You will learn how to wrap any data source (CSV files, image folders, text corpora, databases) into PyTorch's `Dataset` abstraction, how to feed that data to your model efficiently through `DataLoader`, and how to apply transformations (normalization, augmentation) that improve both training speed and generalization.

By the end of this section, you will be able to take any dataset you encounter in the real world and prepare it for training in PyTorch.

---

## 5.1 Jargon Buster — Data Pipeline Terminology

**Dataset**: In PyTorch, a `Dataset` is any Python object that implements two methods: `__len__()` (returns the total number of samples) and `__getitem__(index)` (returns the sample at a given index). Think of it as a smart container that knows how many items it has and can retrieve any individual item by its index number. PyTorch provides the `torch.utils.data.Dataset` base class that you subclass to create your own datasets.

**DataLoader**: A `DataLoader` wraps a `Dataset` and provides automatic batching (grouping individual samples into batches), shuffling (randomizing the order of samples each epoch), parallel data loading (using multiple CPU worker processes to load data while the GPU trains), and memory pinning (pre-staging data in page-locked CPU memory for faster GPU transfer). You never iterate over a `Dataset` directly in a training loop — you always go through a `DataLoader`.

**Sample (Example, Instance)**: A single data point in your dataset. For image classification, one sample is one image plus its label. For NLP, one sample is one sentence plus its label. For regression, one sample is one row of features plus the target value.

**Batch**: A group of samples processed together. If your batch size is 32, the DataLoader groups 32 individual samples into a single tensor for efficient GPU computation. The model sees the entire batch at once during the forward pass, computes a single averaged loss, and updates its weights once.

**Transform (Preprocessing, Augmentation)**: A function applied to each sample before it enters the model. Transforms fall into two categories. **Preprocessing transforms** are applied consistently to all data (training, validation, and test): resizing images to a fixed size, converting to tensors, normalizing pixel values. **Augmentation transforms** are applied only during training and introduce random variations: random cropping, horizontal flipping, color jittering, rotation. Augmentations artificially increase the effective size and diversity of the training set, which reduces overfitting.

**Shuffling**: Randomizing the order in which samples are presented to the model during each epoch. Shuffling is essential for training because it prevents the model from learning spurious patterns based on the order of the data (for example, if all "cat" images happen to be at the beginning of the dataset and all "dog" images at the end). You always shuffle the training data but never shuffle the validation or test data (because shuffling does not affect evaluation, and a fixed order makes results reproducible).

**Worker (num_workers)**: The number of background CPU processes that load and preprocess data in parallel while the GPU is busy training on the current batch. Setting `num_workers > 0` overlaps data loading with GPU computation, preventing the GPU from sitting idle waiting for data. A typical value is 2 to 8, depending on your CPU and I/O speed. Setting `num_workers=0` means data loading happens in the main process (simple but slower).

**Collate Function**: The function that takes a list of individual samples from the Dataset and combines them into a single batch tensor. The default collate function works when all samples have the same shape (it simply stacks them). When samples have variable lengths (like sentences of different word counts), you need a custom collate function that pads shorter sequences to match the longest one.

**Pin Memory**: When `pin_memory=True`, the DataLoader copies tensors into CUDA-pinned (page-locked) memory before returning them. This makes the CPU-to-GPU transfer faster because the GPU can access pinned memory directly without going through the operating system's paging mechanism. Always set `pin_memory=True` when training on GPU.

**Train/Validation/Test Split**: Dividing your dataset into three non-overlapping subsets. The **training set** (typically 70-80% of data) is what the model learns from. The **validation set** (10-15%) is used during training to monitor performance on unseen data and tune hyperparameters. The **test set** (10-15%) is held back completely until the very end, used only once to report the final performance. The validation set guides your decisions (when to stop training, which model to keep); the test set measures how well those decisions generalized.

**Data Leakage**: When information from the validation or test set inadvertently influences the training process, producing overly optimistic performance estimates. Common causes include normalizing the entire dataset (including validation/test) before splitting (the normalization statistics "see" validation data), shuffling before splitting (if samples are correlated, like consecutive video frames), and applying the same random augmentation seed across splits. Always split first, then compute statistics only on the training set.

**Epoch Boundary**: The point at which the DataLoader has yielded every sample in the dataset exactly once. When iterating with a `for` loop, the loop automatically ends at the epoch boundary. At the start of each new epoch, if `shuffle=True`, the DataLoader re-randomizes the order.

---

## 5.2 The Dataset Class — Wrapping Your Data

### 5.2.1 The Simplest Dataset: TensorDataset

If your data is already in tensors (or can be easily converted), `TensorDataset` is the quickest way to create a dataset. You pass it one or more tensors of equal length (same size in the first dimension), and it pairs corresponding elements together.

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

# Suppose we have 100 samples, each with 5 features, and binary labels
features = torch.randn(100, 5)          # Shape: [100, 5]
labels = torch.randint(0, 2, (100,))    # Shape: [100] — values are 0 or 1

# TensorDataset pairs features[i] with labels[i] for each index i.
# It implements __len__ (returns 100) and __getitem__ (returns a tuple
# of the i-th element from each tensor).
dataset = TensorDataset(features, labels)

# Let's verify what it does by examining a single sample:
sample = dataset[0]
# sample is a TUPLE of tensors: (features[0], labels[0])
print(f"Dataset length: {len(dataset)}")         # 100
print(f"Sample type:    {type(sample)}")          # <class 'tuple'>
print(f"Sample[0] (features): shape={sample[0].shape}, values={sample[0][:3]}...")
print(f"Sample[1] (label):    {sample[1]}")
# The [0] element is the feature tensor for sample 0 (shape [5]).
# The [1] element is the label scalar for sample 0 (a single integer).

# You can also verify that indexing works correctly for any sample:
print(f"\nSample 42: features shape={dataset[42][0].shape}, label={dataset[42][1]}")
print(f"Sample 99: features shape={dataset[99][0].shape}, label={dataset[99][1]}")

# TensorDataset can pair any number of tensors (not just two):
# For example, if you also have sample weights:
weights = torch.ones(100)
dataset_with_weights = TensorDataset(features, labels, weights)
feat, lab, wt = dataset_with_weights[0]
print(f"\n3-tensor dataset: feat shape={feat.shape}, label={lab}, weight={wt}")
```

`TensorDataset` is great for tabular data, preprocessed embeddings, or any scenario where your entire dataset fits in memory as tensors. Its limitation is that it requires all data to be loaded into memory at once, which is impractical for large image or text datasets.

### 5.2.2 Writing a Custom Dataset Class

For most real-world projects, you need a custom `Dataset` class. The contract is simple: inherit from `torch.utils.data.Dataset` and implement exactly two methods. `__len__` must return the total number of samples. `__getitem__` must accept an integer index and return the sample at that index (typically as a tuple of input tensor and label tensor).

The design philosophy is that `__getitem__` loads and preprocesses a single sample on demand. The DataLoader calls `__getitem__` multiple times (potentially in parallel workers) and assembles the returned samples into batches. This lazy loading approach means you can work with datasets far larger than your RAM.

Let us build a custom dataset for a CSV file step by step, with every line explained.

```python
import torch
from torch.utils.data import Dataset
import numpy as np

class CSVDataset(Dataset):
    """
    A custom Dataset for tabular data stored in a CSV-like format.

    This class demonstrates the full pattern for building any custom
    dataset in PyTorch. The three essential components are:
    1. __init__:    Load or index the data (but don't preprocess everything yet).
    2. __len__:     Return the total number of samples.
    3. __getitem__: Load, preprocess, and return a single sample by index.

    In a real project, __init__ would use pandas to read the CSV file.
    Here we simulate the data with NumPy for simplicity.
    """

    def __init__(self, features, labels, transform=None):
        """
        Initialize the dataset.

        This method runs ONCE when you create the dataset object. It should
        store references to the data (or file paths) and any configuration,
        but it should NOT do heavy preprocessing here — that goes in
        __getitem__ so it can be parallelized by the DataLoader workers.

        Args:
            features: A NumPy array of shape [n_samples, n_features].
                      We store it as NumPy here to demonstrate the common
                      pattern of converting from NumPy to PyTorch tensors
                      inside __getitem__.
            labels:   A NumPy array of shape [n_samples] with integer class labels.
            transform: An optional callable that takes a feature tensor and
                       returns a transformed feature tensor. This is where
                       normalization or augmentation would be applied.
        """
        # Store the raw data. We keep it as NumPy arrays because that's
        # how you'd receive data from pandas (df.values is a NumPy array).
        self.features = features
        self.labels = labels
        self.transform = transform

        # Validation: ensure features and labels have the same number of samples
        assert len(features) == len(labels), \
            f"Features has {len(features)} samples but labels has {len(labels)}"

    def __len__(self):
        """
        Return the total number of samples in the dataset.

        The DataLoader calls this to know when an epoch is complete.
        For a CSV with 1000 rows, this returns 1000.
        """
        return len(self.features)

    def __getitem__(self, index):
        """
        Return the sample at the given index.

        This method is called by the DataLoader for each sample it needs.
        If you have 4 DataLoader workers, up to 4 calls to __getitem__
        run in PARALLEL on different CPU processes.

        The returned tuple will be combined with other samples by the
        DataLoader's collate function to form a batch.

        Args:
            index: An integer from 0 to len(self) - 1.

        Returns:
            A tuple of (feature_tensor, label_tensor).
        """
        # Extract the raw data for this sample.
        # self.features[index] is a 1D NumPy array of shape [n_features].
        # self.labels[index] is a single integer (the class label).
        feature = self.features[index]
        label = self.labels[index]

        # Convert from NumPy to PyTorch tensors.
        # Features must be float32 (for matrix multiplication with float32 weights).
        # Labels must be long (int64) because CrossEntropyLoss requires it.
        feature_tensor = torch.tensor(feature, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)

        # Apply the optional transform (normalization, augmentation, etc.)
        if self.transform is not None:
            feature_tensor = self.transform(feature_tensor)

        return feature_tensor, label_tensor


# === Create and test the dataset ===
np.random.seed(42)
n_samples = 500
n_features = 8

# Simulate CSV data: 500 rows, 8 feature columns, 1 label column
raw_features = np.random.randn(n_samples, n_features).astype(np.float32)
raw_labels = np.random.randint(0, 3, size=n_samples)

dataset = CSVDataset(raw_features, raw_labels)

# Verify the three required behaviors:
print(f"Dataset length: {len(dataset)}")          # 500
print(f"Sample 0 type:  {type(dataset[0])}")       # tuple
feat, lab = dataset[0]
print(f"Feature shape:  {feat.shape}")             # torch.Size([8])
print(f"Feature dtype:  {feat.dtype}")             # torch.float32
print(f"Label value:    {lab}")                     # An integer (0, 1, or 2)
print(f"Label dtype:    {lab.dtype}")              # torch.int64 (long)
```

### 5.2.3 A Custom Dataset for Image Classification

Image datasets are the most common type in deep learning. The standard pattern is: store image file paths and labels in a list during `__init__`, then load and preprocess each image on demand in `__getitem__`. This lazy loading approach means you can work with millions of images without loading them all into RAM.

```python
import torch
from torch.utils.data import Dataset
from pathlib import Path
# In a real project, you'd also import:
# from PIL import Image
# import torchvision.transforms as transforms

class ImageClassificationDataset(Dataset):
    """
    A custom Dataset for image classification.

    Expected directory structure:
        data_dir/
            class_0/
                image001.jpg
                image002.jpg
                ...
            class_1/
                image100.jpg
                ...
            class_2/
                ...

    Each subdirectory name is a class label. All images inside that
    subdirectory belong to that class.
    """

    def __init__(self, data_dir, transform=None):
        """
        Scan the directory to build a list of (file_path, label) pairs.

        IMPORTANT: We do NOT load any images here. We only store the
        file paths. Actual image loading happens in __getitem__,
        which allows the DataLoader to parallelize it across workers.
        """
        self.data_dir = Path(data_dir)
        self.transform = transform

        # Discover all classes (subdirectory names, sorted for consistency)
        self.classes = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])

        # Build a mapping from class name to integer index
        # For example: {"cat": 0, "dog": 1, "bird": 2}
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        # Scan all images and build a list of (path, label) tuples
        self.samples = []
        for cls_name in self.classes:
            cls_dir = self.data_dir / cls_name
            cls_idx = self.class_to_idx[cls_name]
            for img_path in sorted(cls_dir.glob("*.jpg")):
                self.samples.append((img_path, cls_idx))
            for img_path in sorted(cls_dir.glob("*.png")):
                self.samples.append((img_path, cls_idx))

        # Now self.samples is a list like:
        # [("/data/cat/img001.jpg", 0), ("/data/cat/img002.jpg", 0),
        #  ("/data/dog/img100.jpg", 1), ...]
        print(f"Found {len(self.samples)} images in {len(self.classes)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        """
        Load a single image from disk, apply transforms, and return
        the (image_tensor, label) pair.
        """
        img_path, label = self.samples[index]

        # Load the image from disk using PIL
        # image = Image.open(img_path).convert("RGB")
        # .convert("RGB") ensures all images are 3-channel, even if
        # the original was grayscale or RGBA.

        # Apply transforms (resize, normalize, augment, convert to tensor)
        # if self.transform is not None:
        #     image = self.transform(image)

        # For this demonstration, we'll create a fake image tensor
        image = torch.randn(3, 224, 224)   # [channels, height, width]
        label = torch.tensor(label, dtype=torch.long)

        return image, label

# NOTE: In practice, you'd use this with real image paths.
# PyTorch also provides torchvision.datasets.ImageFolder which does
# exactly what this class does, automatically. We build it manually
# here to show you what ImageFolder does under the hood.
```

### 5.2.4 A Custom Dataset for Text (NLP)

Text datasets require tokenization (converting words to integer IDs) and padding (making all sequences the same length). Here is the pattern.

```python
import torch
from torch.utils.data import Dataset

class TextClassificationDataset(Dataset):
    """
    A dataset for text classification.

    Each sample is a sentence (string) with a label (integer).
    The __getitem__ method tokenizes the sentence into integer IDs
    and pads/truncates it to a fixed length.
    """

    def __init__(self, texts, labels, vocab, max_length=50):
        """
        Args:
            texts:      List of strings (the sentences).
            labels:     List of integers (the class labels).
            vocab:      Dictionary mapping words to integer IDs.
                        Example: {"the": 1, "cat": 2, "sat": 3, ...}
                        The ID 0 is reserved for padding.
            max_length: All sequences will be padded or truncated
                        to this length.
        """
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = self.texts[index]
        label = self.labels[index]

        # Step 1: Tokenize — split the sentence into words and map to IDs.
        # Words not in the vocabulary get ID 1 (the <UNK> token).
        words = text.lower().split()
        token_ids = [self.vocab.get(word, 1) for word in words]
        # For example, "the cat sat" might become [2, 3, 4]

        # Step 2: Truncate — if the sentence is longer than max_length, cut it.
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]

        # Step 3: Pad — if the sentence is shorter than max_length,
        # add zeros (the padding ID) at the end.
        padding_length = self.max_length - len(token_ids)
        token_ids = token_ids + [0] * padding_length
        # Now token_ids has exactly max_length elements.

        # Step 4: Create the attention mask — 1 for real tokens, 0 for padding.
        # The model uses this to know which positions to attend to
        # and which to ignore.
        attention_mask = [1] * (self.max_length - padding_length) + [0] * padding_length

        # Step 5: Convert to tensors
        input_ids = torch.tensor(token_ids, dtype=torch.long)
        mask = torch.tensor(attention_mask, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return input_ids, mask, label_tensor


# === Example usage ===
texts = [
    "the movie was absolutely wonderful and beautiful",
    "terrible film I hated it",
    "not bad but not great either",
    "amazing cinematography and soundtrack",
    "boring and too long",
]
labels = [1, 0, 0, 1, 0]   # 1 = positive, 0 = negative

# Build a simple vocabulary from the data
all_words = set()
for t in texts:
    all_words.update(t.lower().split())
vocab = {"<PAD>": 0, "<UNK>": 1}
for i, word in enumerate(sorted(all_words), start=2):
    vocab[word] = i

print(f"Vocabulary size: {len(vocab)}")
print(f"Sample mapping: 'movie' -> {vocab.get('movie', 'NOT FOUND')}")

dataset = TextClassificationDataset(texts, labels, vocab, max_length=10)

# Examine a sample
ids, mask, label = dataset[0]
print(f"\nSample 0: '{texts[0]}'")
print(f"Token IDs:      {ids.tolist()}")
print(f"Attention mask:  {mask.tolist()}")
print(f"Label:           {label.item()}")
print(f"Shapes: ids={ids.shape}, mask={mask.shape}, label={label.shape}")
```

This pattern extends to any NLP task. In practice, you would use a pre-built tokenizer from the Hugging Face `tokenizers` library or the `transformers` library, which handles subword tokenization, special tokens, and padding automatically. But the underlying Dataset pattern is the same.

---

## 5.3 The DataLoader — Batching, Shuffling, and Parallel Loading

### 5.3.1 Basic DataLoader Usage

A `DataLoader` wraps a `Dataset` and turns it into an iterable that yields batches. Each time you iterate over the DataLoader, it calls `dataset.__getitem__()` for each sample in the batch, collects the results, and stacks them into batch tensors.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

# Create a simple dataset: 100 samples, 5 features, 3 classes
torch.manual_seed(42)
X = torch.randn(100, 5)
Y = torch.randint(0, 3, (100,))
dataset = TensorDataset(X, Y)

# Create a DataLoader with batch_size=16
loader = DataLoader(
    dataset,
    batch_size=16,      # Number of samples per batch
    shuffle=True,        # Randomize order each epoch (for training)
)

# Iterate over one epoch (the loader handles batching automatically)
print(f"Dataset size: {len(dataset)} samples")
print(f"Batch size:   16")
print(f"Batches per epoch: {len(loader)}")
# 100 samples / 16 per batch = 6 full batches + 1 partial batch = 7 batches
# The last batch has only 4 samples (100 - 6*16 = 4)

print("\nIterating through one epoch:")
for batch_idx, (batch_features, batch_labels) in enumerate(loader):
    print(f"  Batch {batch_idx}: features shape={batch_features.shape}, "
          f"labels shape={batch_labels.shape}")

# The DataLoader:
# 1. Determines which samples go in each batch (respecting shuffle)
# 2. Calls dataset[i] for each sample index i in the batch
# 3. Stacks the individual samples into batch tensors
# 4. Returns the batch as a tuple of tensors
```

Let us examine what happens with that last partial batch more carefully. When the dataset size is not perfectly divisible by the batch size, the final batch will be smaller. The `drop_last` parameter controls this behavior.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

dataset = TensorDataset(torch.randn(100, 5), torch.randint(0, 3, (100,)))

# Default: keep the last partial batch
loader_keep = DataLoader(dataset, batch_size=32, shuffle=False)
sizes_keep = [batch[0].shape[0] for batch in loader_keep]
print(f"Keep last:  {sizes_keep}")   # [32, 32, 32, 4] — last batch has 4 samples

# drop_last=True: discard the partial batch
loader_drop = DataLoader(dataset, batch_size=32, shuffle=False, drop_last=True)
sizes_drop = [batch[0].shape[0] for batch in loader_drop]
print(f"Drop last:  {sizes_drop}")   # [32, 32, 32] — uniform batch sizes

# When to use drop_last=True:
# - When your model requires a fixed batch size (rare)
# - When using BatchNorm with very small last batches (BatchNorm needs
#   at least 2 samples to compute statistics; a batch of 1 causes errors)
# For most cases, the default (drop_last=False) is fine.
```

### 5.3.2 DataLoader Parameters — The Full Picture

Let us create a properly configured DataLoader for training and understand what each parameter does.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

dataset = TensorDataset(torch.randn(10000, 20), torch.randint(0, 5, (10000,)))

# === Training DataLoader (with all important parameters) ===
train_loader = DataLoader(
    dataset=dataset,

    batch_size=64,
    # How many samples per batch. Larger = more stable gradients but more
    # GPU memory. Common values: 16, 32, 64, 128, 256. If you get a
    # CUDA out-of-memory error, reduce this first.

    shuffle=True,
    # Randomize sample order at the start of each epoch. ALWAYS True for
    # training data. This prevents the model from learning patterns based
    # on sample ordering rather than actual data features.

    num_workers=2,
    # Number of background processes for data loading. Each worker runs
    # __getitem__ independently. Values of 2-8 are typical. More workers
    # use more CPU RAM. Set to 0 for debugging (data loading in main process).
    # In Google Colab, num_workers=2 is usually safe.

    pin_memory=True,
    # Pre-stage tensors in page-locked (pinned) CPU memory for faster
    # transfer to GPU. Always True when training on GPU. Has no effect
    # when training on CPU.

    drop_last=False,
    # Whether to discard the last batch if it's smaller than batch_size.
    # Usually False. Set to True if using BatchNorm and the last batch
    # might have only 1 sample.
)

# === Validation/Test DataLoader (simpler configuration) ===
val_loader = DataLoader(
    dataset=dataset,
    batch_size=128,       # Can be larger than training (no gradient storage)
    shuffle=False,        # NEVER shuffle validation/test data
    num_workers=2,
    pin_memory=True,
    drop_last=False,
)

print(f"Training: {len(train_loader)} batches of size {train_loader.batch_size}")
print(f"Validation: {len(val_loader)} batches of size {val_loader.batch_size}")
```

The difference in batch size between training and validation is worth understanding. During training, the model stores intermediate activations for the backward pass, which consumes GPU memory proportional to batch size. During validation, `torch.no_grad()` disables this storage, so you can safely use a larger batch size (typically 2x to 4x the training batch size). Larger batches during validation mean fewer iterations, making evaluation faster.

### 5.3.3 How the DataLoader Assembles Batches — The Collate Function

When the DataLoader collects samples from the Dataset, it calls a **collate function** to combine them into a batch. The default collate function stacks tensors along a new first dimension (the batch dimension). Understanding this helps when you need to handle variable-length data.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

# === Default collation (works when all samples have the same shape) ===
dataset = TensorDataset(
    torch.randn(10, 5),         # 10 samples, each shape [5]
    torch.randint(0, 3, (10,))  # 10 labels, each shape []
)
loader = DataLoader(dataset, batch_size=4)
batch = next(iter(loader))
# The default collate function does:
# features = torch.stack([dataset[0][0], dataset[1][0], dataset[2][0], dataset[3][0]])
# labels = torch.stack([dataset[0][1], dataset[1][1], dataset[2][1], dataset[3][1]])
print(f"Batch features: {batch[0].shape}")   # [4, 5] — 4 samples stacked
print(f"Batch labels:   {batch[1].shape}")   # [4]
```

When samples have different shapes (like sentences of different lengths), the default collate function fails because you cannot stack tensors of different sizes. You solve this with a custom collate function that pads shorter samples.

```python
import torch
from torch.utils.data import DataLoader, Dataset

class VariableLengthDataset(Dataset):
    """Each sample is a sequence of different length."""
    def __init__(self):
        self.data = [
            torch.tensor([1, 2, 3]),
            torch.tensor([4, 5]),
            torch.tensor([6, 7, 8, 9]),
            torch.tensor([10]),
            torch.tensor([11, 12, 13, 14, 15]),
        ]
        self.labels = [0, 1, 0, 1, 0]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def custom_collate(batch):
    """
    Custom collate function that pads variable-length sequences.

    The DataLoader passes a list of samples to this function.
    Each sample is what __getitem__ returned — a tuple of (sequence, label).

    We need to:
    1. Find the maximum sequence length in this batch.
    2. Pad all sequences to that length with zeros.
    3. Stack the padded sequences and labels into batch tensors.
    4. Create attention masks so the model knows which positions are real.

    Args:
        batch: A list of (sequence_tensor, label) tuples. The list has
               length equal to batch_size.

    Returns:
        A tuple of (padded_sequences, attention_masks, labels).
    """
    # Separate the sequences and labels from the list of tuples.
    # zip(*batch) is a Python trick that "unzips" a list of tuples:
    # [(seq1, lab1), (seq2, lab2)] -> (seq1, seq2), (lab1, lab2)
    sequences, labels = zip(*batch)

    # Find the longest sequence in this batch
    max_len = max(seq.size(0) for seq in sequences)

    # Pad each sequence to max_len and build attention masks
    padded = []
    masks = []
    for seq in sequences:
        # Calculate how much padding is needed
        pad_length = max_len - seq.size(0)
        # Pad with zeros on the right side
        padded_seq = torch.cat([seq, torch.zeros(pad_length, dtype=seq.dtype)])
        # Create mask: 1 for real tokens, 0 for padding
        mask = torch.cat([torch.ones(seq.size(0)), torch.zeros(pad_length)])
        padded.append(padded_seq)
        masks.append(mask)

    # Stack into batch tensors
    padded_batch = torch.stack(padded)         # [batch_size, max_len]
    mask_batch = torch.stack(masks)            # [batch_size, max_len]
    label_batch = torch.tensor(labels)         # [batch_size]

    return padded_batch, mask_batch, label_batch


# === Use the custom collate function ===
dataset = VariableLengthDataset()
loader = DataLoader(dataset, batch_size=3, collate_fn=custom_collate)

for sequences, masks, labels in loader:
    print(f"Sequences: {sequences}")
    print(f"Masks:     {masks}")
    print(f"Labels:    {labels}")
    print(f"Shapes:    seq={sequences.shape}, mask={masks.shape}, lab={labels.shape}")
    print()
```

The custom collate function is one of the most practically important patterns in PyTorch NLP. Every time you work with text data of varying lengths, you will use this pattern (or a library like Hugging Face that handles it for you internally).

---

## 5.4 Data Transforms — Preprocessing and Augmentation

### 5.4.1 Why Transforms Matter

Raw data is rarely in the right format for a neural network. Images come in different sizes, pixel values range from 0 to 255 (but models expect 0 to 1 or normalized values), and models benefit from seeing augmented versions of the training data (flipped, rotated, cropped images) to learn more robust features.

Transforms are functions that convert raw data into the format the model expects. PyTorch's `torchvision.transforms` module provides a rich library of image transforms. For tabular and text data, you typically write custom transform functions.

### 5.4.2 Building Transform Pipelines for Images

```python
import torch
import torchvision.transforms as transforms

# === Training transforms (with augmentation) ===
# These are applied to training data ONLY. They introduce random variations
# that effectively multiply the size of your dataset, reducing overfitting.
train_transform = transforms.Compose([
    # Resize the image to 256x256 first (larger than the final size)
    transforms.Resize(256),

    # Randomly crop a 224x224 region from the 256x256 image.
    # Each time the same image is loaded, a DIFFERENT random crop is taken.
    # This teaches the model that objects can appear anywhere in the image.
    transforms.RandomCrop(224),

    # Randomly flip the image horizontally (50% chance).
    # This teaches the model that a cat facing left is the same as
    # a cat facing right. (Do NOT use for tasks where direction matters,
    # like reading text.)
    transforms.RandomHorizontalFlip(p=0.5),

    # Randomly adjust brightness, contrast, saturation, and hue.
    # This teaches the model to be robust to lighting variations.
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),

    # Convert the PIL Image to a PyTorch tensor.
    # This changes the format from (H, W, C) with values 0-255
    # to (C, H, W) with values 0.0-1.0.
    transforms.ToTensor(),

    # Normalize using ImageNet statistics.
    # These specific mean and std values were computed across the entire
    # ImageNet dataset (millions of images). Using them makes transfer
    # learning from ImageNet-pretrained models more effective.
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],    # Per-channel mean
        std=[0.229, 0.224, 0.225]       # Per-channel std
    ),
])

# === Validation/Test transforms (NO augmentation) ===
# These are applied to validation and test data. They include only the
# deterministic preprocessing steps — no random cropping, flipping, etc.
# Every evaluation of the same image must produce the same result.
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),         # Fixed center crop (not random)
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# === Using transforms in a Dataset ===
# dataset = ImageClassificationDataset(
#     data_dir="data/train",
#     transform=train_transform   # Pass the transform pipeline
# )
# Inside __getitem__, the dataset calls: image = self.transform(image)

# Let's see what a transform pipeline does to a tensor:
# Simulate a PIL-like image (just for demonstrating ToTensor + Normalize)
fake_tensor = torch.rand(3, 224, 224)  # Already a tensor, values in [0, 1]
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
normalized = normalize(fake_tensor)
print(f"Before normalize: min={fake_tensor.min():.3f}, max={fake_tensor.max():.3f}")
print(f"After normalize:  min={normalized.min():.3f}, max={normalized.max():.3f}")
print(f"After normalize:  mean per channel = {[normalized[c].mean().item():.3f for c in range(3)]}")
```

### 5.4.3 Transforms for Tabular Data

For tabular (CSV) data, you typically apply normalization (z-score or min-max) and possibly feature engineering. Since `torchvision.transforms` is designed for images, you write custom transforms for tabular data.

```python
import torch
import numpy as np

class StandardScaler:
    """
    Z-score normalization: subtract mean, divide by standard deviation.
    This makes each feature have approximately mean=0 and std=1.

    CRITICAL: You must fit (compute mean and std) on the TRAINING set only,
    then use those same statistics to transform validation and test data.
    Computing statistics on the full dataset before splitting causes data leakage.
    """

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, data):
        """
        Compute the mean and standard deviation from the training data.

        Args:
            data: NumPy array of shape [n_samples, n_features] — TRAINING data only.
        """
        self.mean = data.mean(axis=0)
        self.std = data.std(axis=0)
        # Replace any zero std with 1 to avoid division by zero.
        # A feature with zero std is constant (same value for all samples),
        # which means it carries no information. After "normalizing" with
        # std=1, it will just have value 0 (mean subtracted, divided by 1).
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, data):
        """
        Apply the normalization using the stored mean and std.
        The same transformation is applied to training, validation, and test data.
        """
        return (data - self.mean) / self.std

    def fit_transform(self, data):
        """Convenience: fit and transform in one call (for training data)."""
        return self.fit(data).transform(data)


# === Correct workflow: fit on train, transform train+val+test ===
np.random.seed(42)
all_data = np.random.randn(1000, 5).astype(np.float32) * np.array([10, 100, 1, 50, 0.1])

# Split first, THEN normalize
train_data = all_data[:700]
val_data = all_data[700:850]
test_data = all_data[850:]

scaler = StandardScaler()

# Fit on training data only (compute mean and std from train)
train_normalized = scaler.fit_transform(train_data)

# Transform val and test using the SAME statistics from training
val_normalized = scaler.transform(val_data)
test_normalized = scaler.transform(test_data)

print("Training set after normalization:")
print(f"  Mean: {train_normalized.mean(axis=0).round(4)}")   # Should be ~0 for each feature
print(f"  Std:  {train_normalized.std(axis=0).round(4)}")    # Should be ~1 for each feature

print("\nValidation set (using training statistics):")
print(f"  Mean: {val_normalized.mean(axis=0).round(4)}")     # Close to 0 but not exactly
print(f"  Std:  {val_normalized.std(axis=0).round(4)}")      # Close to 1 but not exactly
# The validation mean/std won't be exactly 0/1 because we used training
# statistics. This is correct! If they were exactly 0/1, it would mean
# we computed statistics on the validation set (data leakage).
```

---

## 5.5 Train/Validation/Test Splitting — The Right Way

### 5.5.1 Why Three Splits?

The training set is what the model learns from. The validation set monitors whether the model is generalizing or overfitting, and guides decisions like when to stop training and which hyperparameters to use. The test set provides a final, unbiased estimate of how the model will perform in production.

If you use the test set to make any training decisions (even indirectly, like "I tried 10 hyperparameter configurations and the one that worked best on the test set is my final model"), the test set is no longer an unbiased estimate of real-world performance. This is why the validation set exists — it absorbs the bias from hyperparameter selection, leaving the test set pristine.

### 5.5.2 Splitting with PyTorch

```python
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split

# Create a dataset
torch.manual_seed(42)
X = torch.randn(1000, 10)
Y = torch.randint(0, 3, (1000,))
full_dataset = TensorDataset(X, Y)

# Split: 70% train, 15% validation, 15% test
n_total = len(full_dataset)
n_train = int(0.7 * n_total)               # 700
n_val = int(0.15 * n_total)                 # 150
n_test = n_total - n_train - n_val          # 150 (use subtraction to handle rounding)

# random_split randomly assigns samples to each split.
# The generator ensures reproducibility (same split every time).
train_dataset, val_dataset, test_dataset = random_split(
    full_dataset,
    [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(42)
)

print(f"Total: {n_total}")
print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

# Create DataLoaders for each split
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True,
                           num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False,
                         num_workers=0, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False,
                          num_workers=0, pin_memory=True)

# Verify the splits are non-overlapping by checking a sample
train_sample = train_dataset[0]
print(f"\nTrain sample: features shape={train_sample[0].shape}, label={train_sample[1]}")
```

### 5.5.3 Stratified Splitting

Simple random splitting can produce imbalanced splits, especially with small datasets. If your dataset has 95% class A and 5% class B, a random split might put all class B samples in the training set and none in the validation set. **Stratified splitting** ensures each split has approximately the same class distribution as the original dataset.

```python
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader, Subset

# Create an imbalanced dataset: 90% class 0, 10% class 1
torch.manual_seed(42)
n_samples = 1000
X = torch.randn(n_samples, 5)
Y = torch.zeros(n_samples, dtype=torch.long)
Y[:100] = 1  # Only 100 samples of class 1

# === Stratified split using scikit-learn ===
from sklearn.model_selection import train_test_split

indices = list(range(n_samples))

# First split: separate test set (stratified)
train_val_idx, test_idx = train_test_split(
    indices,
    test_size=0.15,
    stratify=Y.numpy(),         # Ensure proportional classes in each split
    random_state=42
)

# Second split: separate validation set from training (stratified)
train_idx, val_idx = train_test_split(
    train_val_idx,
    test_size=0.176,            # 0.176 of 0.85 gives approximately 0.15 of total
    stratify=Y[train_val_idx].numpy(),
    random_state=42
)

# Create subsets using the stratified indices
full_dataset = TensorDataset(X, Y)
train_dataset = Subset(full_dataset, train_idx)
val_dataset = Subset(full_dataset, val_idx)
test_dataset = Subset(full_dataset, test_idx)

# Verify class distributions are similar in each split
def class_distribution(subset):
    """Count the number of samples per class in a Subset."""
    labels = [subset[i][1].item() for i in range(len(subset))]
    unique, counts = np.unique(labels, return_counts=True)
    return dict(zip(unique, counts))

print(f"Train distribution: {class_distribution(train_dataset)}")
print(f"Val distribution:   {class_distribution(val_dataset)}")
print(f"Test distribution:  {class_distribution(test_dataset)}")
# Each split should have approximately 90% class 0 and 10% class 1
```

---

## 5.6 Built-in Datasets — torchvision, torchaudio, torchtext

PyTorch provides pre-packaged datasets for common benchmarks. These are extremely useful for learning, prototyping, and benchmarking your models against published results. They handle downloading, caching, and loading automatically.

```python
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# === MNIST (handwritten digits, the "Hello World" of deep learning) ===
# 28x28 grayscale images of digits 0-9
# 60,000 training + 10,000 test images
transform = transforms.Compose([
    transforms.ToTensor(),                     # PIL Image -> tensor [1, 28, 28]
    transforms.Normalize((0.1307,), (0.3081,)) # MNIST-specific mean and std
])

train_dataset = torchvision.datasets.MNIST(
    root='./data',           # Where to store/cache the downloaded data
    train=True,              # Training split (60,000 images)
    download=True,           # Download if not already present
    transform=transform      # Apply the transform pipeline
)

test_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=False,             # Test split (10,000 images)
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# Examine a single sample
image, label = train_dataset[0]
print(f"MNIST image shape: {image.shape}")    # [1, 28, 28] — 1 channel (grayscale)
print(f"MNIST label: {label}")                 # An integer 0-9

# Examine a batch
batch_images, batch_labels = next(iter(train_loader))
print(f"Batch images: {batch_images.shape}")   # [64, 1, 28, 28]
print(f"Batch labels: {batch_labels.shape}")   # [64]
print(f"Label distribution in batch: {torch.bincount(batch_labels)}")

# === CIFAR-10 (small color images, 10 classes) ===
# 32x32 color images of airplanes, cars, birds, cats, deer, dogs, frogs,
# horses, ships, and trucks. 50,000 training + 10,000 test images.
cifar_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

cifar_train = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=cifar_transform
)
img, lab = cifar_train[0]
print(f"\nCIFAR-10 image shape: {img.shape}")  # [3, 32, 32] — 3 channels (RGB)
print(f"CIFAR-10 classes: {cifar_train.classes}")

# Other popular built-in datasets:
# torchvision.datasets.FashionMNIST  — clothing items (harder than MNIST)
# torchvision.datasets.CIFAR100      — 100 fine-grained classes
# torchvision.datasets.ImageNet      — 1000 classes, 1.2M images (requires manual download)
# torchvision.datasets.ImageFolder   — any directory of class-organized images
```

### 5.6.1 ImageFolder — The Most Practical Built-in

`torchvision.datasets.ImageFolder` automatically creates a dataset from a directory structure where each subdirectory name is a class label. This is the standard for any custom image classification task.

```python
import torchvision
import torchvision.transforms as transforms

# Directory structure:
# data/train/
#     cat/
#         cat001.jpg, cat002.jpg, ...
#     dog/
#         dog001.jpg, dog002.jpg, ...

# ImageFolder does everything automatically:
# train_dataset = torchvision.datasets.ImageFolder(
#     root="data/train",
#     transform=train_transform   # Your transform pipeline
# )
# print(f"Classes: {train_dataset.classes}")         # ['cat', 'dog']
# print(f"Class to index: {train_dataset.class_to_idx}")  # {'cat': 0, 'dog': 1}
# print(f"Number of images: {len(train_dataset)}")

# This is equivalent to the custom ImageClassificationDataset we built
# in Section 5.2.3, but handled automatically by PyTorch.
```

---

## 5.7 Hands-On Code — Google Colab Cells

### Cell 1: TensorDataset and DataLoader Basics

```python
# ============================================================================
# CELL 1: Basic Dataset and DataLoader workflow
# ============================================================================
import torch
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)

# Create a simple dataset
X = torch.randn(200, 10)
Y = torch.randint(0, 3, (200,))
dataset = TensorDataset(X, Y)

print(f"Dataset: {len(dataset)} samples")
print(f"Sample 0: features={dataset[0][0].shape}, label={dataset[0][1]}\n")

# Create DataLoaders
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(dataset, batch_size=64, shuffle=False)

print(f"Train: {len(train_loader)} batches of size {train_loader.batch_size}")
print(f"Val:   {len(val_loader)} batches of size {val_loader.batch_size}\n")

# Iterate through one epoch
for i, (features, labels) in enumerate(train_loader):
    if i < 3:
        print(f"Batch {i}: features={features.shape}, labels={labels.shape}")
print(f"... ({len(train_loader)} batches total)")
```

### Cell 2: Custom Dataset

```python
# ============================================================================
# CELL 2: Building a custom Dataset class
# ============================================================================
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SyntheticRegressionDataset(Dataset):
    """A dataset for a regression problem: predict y from x."""

    def __init__(self, n_samples=500, n_features=5, noise=0.3):
        np.random.seed(42)
        self.X = np.random.randn(n_samples, n_features).astype(np.float32)
        self.true_weights = np.random.randn(n_features, 1).astype(np.float32)
        self.Y = (self.X @ self.true_weights +
                  noise * np.random.randn(n_samples, 1).astype(np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx]),
                torch.tensor(self.Y[idx]))

dataset = SyntheticRegressionDataset(n_samples=500)
print(f"Dataset: {len(dataset)} samples")

x, y = dataset[0]
print(f"Sample: x shape={x.shape}, y shape={y.shape}")
print(f"x values: {x}")
print(f"y value:  {y.item():.4f}")

# Use with DataLoader
loader = DataLoader(dataset, batch_size=32, shuffle=True)
batch_x, batch_y = next(iter(loader))
print(f"\nBatch: x={batch_x.shape}, y={batch_y.shape}")
```

### Cell 3: Train/Val/Test Split

```python
# ============================================================================
# CELL 3: Proper train/val/test splitting
# ============================================================================
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split

torch.manual_seed(42)

# Full dataset
X = torch.randn(1000, 8)
Y = torch.randint(0, 4, (1000,))
full = TensorDataset(X, Y)

# Split
n = len(full)
n_train, n_val = int(0.7*n), int(0.15*n)
n_test = n - n_train - n_val
train_ds, val_ds, test_ds = random_split(
    full, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(42)
)

print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

# Create loaders
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=128, shuffle=False)
test_dl = DataLoader(test_ds, batch_size=128, shuffle=False)

# Verify
for name, dl in [("Train", train_dl), ("Val", val_dl), ("Test", test_dl)]:
    total = sum(batch[0].size(0) for batch in dl)
    print(f"{name}: {len(dl)} batches, {total} total samples")
```

### Cell 4: MNIST End-to-End

```python
# ============================================================================
# CELL 4: Complete MNIST training pipeline
# ============================================================================
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Data ---
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
test_data = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

print(f"Train: {len(train_data)} images, Test: {len(test_data)} images")

# --- Model ---
model = nn.Sequential(
    nn.Flatten(),                  # [B, 1, 28, 28] -> [B, 784]
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 10),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# --- Training ---
for epoch in range(5):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (output.argmax(1) == labels).sum().item()
        total += labels.size(0)

    # --- Evaluation ---
    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            test_correct += (output.argmax(1) == labels).sum().item()
            test_total += labels.size(0)

    print(f"Epoch {epoch+1}: train_loss={total_loss/total:.4f}, "
          f"train_acc={correct/total:.1%}, test_acc={test_correct/test_total:.1%}")
```

### Cell 5: Custom Collate for Variable Lengths

```python
# ============================================================================
# CELL 5: Custom collate function for variable-length sequences
# ============================================================================
import torch
from torch.utils.data import Dataset, DataLoader

class SentenceDataset(Dataset):
    def __init__(self):
        self.sentences = [
            [5, 12, 7, 3],
            [8, 2],
            [1, 4, 9, 6, 11, 3],
            [7],
            [10, 5, 3],
        ]
        self.labels = [1, 0, 1, 0, 1]

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        return torch.tensor(self.sentences[idx]), self.labels[idx]

def pad_collate(batch):
    sequences, labels = zip(*batch)
    lengths = [s.size(0) for s in sequences]
    max_len = max(lengths)

    padded = torch.zeros(len(sequences), max_len, dtype=torch.long)
    masks = torch.zeros(len(sequences), max_len)

    for i, (seq, length) in enumerate(zip(sequences, lengths)):
        padded[i, :length] = seq
        masks[i, :length] = 1.0

    return padded, masks, torch.tensor(labels)

loader = DataLoader(SentenceDataset(), batch_size=3, collate_fn=pad_collate)

for seqs, masks, labs in loader:
    print(f"Sequences:\n{seqs}")
    print(f"Masks:\n{masks}")
    print(f"Labels: {labs}")
    print(f"Shapes: seq={seqs.shape}, mask={masks.shape}\n")
```

### Cell 6: Data Normalization Pipeline

```python
# ============================================================================
# CELL 6: Correct normalization workflow (no data leakage)
# ============================================================================
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

np.random.seed(42)

# Simulate data with different scales per feature
raw = np.column_stack([
    np.random.normal(100, 15, 500),     # Feature 1: mean=100, std=15
    np.random.normal(0.5, 0.1, 500),    # Feature 2: mean=0.5, std=0.1
    np.random.normal(50000, 10000, 500), # Feature 3: mean=50000, std=10000
]).astype(np.float32)
labels = np.random.randint(0, 3, 500)

# Step 1: SPLIT FIRST
train_raw = raw[:350]
val_raw = raw[350:425]
test_raw = raw[425:]
train_labels = labels[:350]
val_labels = labels[350:425]
test_labels = labels[425:]

# Step 2: Compute statistics on TRAINING data only
mean = train_raw.mean(axis=0)
std = train_raw.std(axis=0)
print(f"Training mean: {mean}")
print(f"Training std:  {std}")

# Step 3: Normalize ALL splits using TRAINING statistics
train_norm = (train_raw - mean) / std
val_norm = (val_raw - mean) / std
test_norm = (test_raw - mean) / std

# Step 4: Convert to PyTorch
train_ds = TensorDataset(torch.tensor(train_norm), torch.tensor(train_labels, dtype=torch.long))
val_ds = TensorDataset(torch.tensor(val_norm), torch.tensor(val_labels, dtype=torch.long))
test_ds = TensorDataset(torch.tensor(test_norm), torch.tensor(test_labels, dtype=torch.long))

# Verify
print(f"\nTrain: mean={train_norm.mean(0).round(3)}, std={train_norm.std(0).round(3)}")
print(f"Val:   mean={val_norm.mean(0).round(3)}, std={val_norm.std(0).round(3)}")
print(f"(Val stats are close to 0/1 but not exact — this is correct, no leakage)")
```

---

## 5.8 Section 5 Summary — What You Learned and Why It Matters

**The Dataset class** is PyTorch's abstraction for any data source. It requires only two methods: `__len__()` (total samples) and `__getitem__(index)` (retrieve one sample). `TensorDataset` is the quick path for in-memory data. Custom `Dataset` classes handle any data source: CSV files, image folders, databases, APIs, or streaming data. The key design principle is that `__getitem__` loads and preprocesses a single sample on demand, enabling the DataLoader to parallelize loading.

**The DataLoader** wraps a Dataset and provides batching, shuffling, parallel loading, and memory pinning. The critical configuration for training is `shuffle=True`, and for evaluation it is `shuffle=False`. Setting `num_workers > 0` overlaps data loading with GPU computation, and `pin_memory=True` speeds up CPU-to-GPU transfers. The batch size affects both GPU memory usage and gradient quality. For variable-length data, a custom `collate_fn` handles padding.

**Transforms** convert raw data into the format the model expects. For images, `torchvision.transforms.Compose` chains resize, crop, flip, color jitter, tensor conversion, and normalization into a single pipeline. Training transforms include random augmentation (which reduces overfitting by increasing data diversity), while validation and test transforms include only deterministic preprocessing. For tabular data, z-score normalization (subtract mean, divide by std) is the standard approach.

**Train/validation/test splitting** divides data into three non-overlapping subsets with distinct roles. The training set is for learning, the validation set is for monitoring and hyperparameter tuning, and the test set is for final performance reporting. `random_split` provides a basic split, while stratified splitting (using scikit-learn) ensures each split has the same class distribution. The cardinal rule is: **split first, then normalize** using only training set statistics. Violating this causes data leakage.

**Built-in datasets** like MNIST, CIFAR-10, and ImageFolder provide pre-packaged data for learning and prototyping. `ImageFolder` is the most practical built-in, automatically creating a dataset from a directory of class-organized images.

In Section 6, we will put everything together to build a complete, end-to-end image classification project using a Convolutional Neural Network (CNN). That section will combine the data pipeline from Section 5, the model architecture from Section 3, and the training loop from Section 4 into a single cohesive project.

---

*End of Section 5. Proceed to Section 6: End-to-End Image Classification with a CNN when ready.*
