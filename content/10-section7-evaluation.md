# The Complete PyTorch Learning Guide
## Section 7: Model Evaluation, Metrics, and Debugging Strategies

---

# SECTION 7: Model Evaluation, Metrics, and Debugging Strategies

Section 6 taught you how to train a model and report its accuracy. But accuracy alone is a dangerously incomplete picture. A model that achieves 95% accuracy on a spam detection task sounds impressive until you learn that 95% of the emails are not spam. A model that always predicts "not spam" would achieve the same 95% accuracy while being completely useless at its actual job of catching spam.

Section 7 teaches you how to look beyond accuracy and truly understand what your model is doing. You will learn metrics that reveal different aspects of model performance (precision, recall, F1 score), visualization tools that show exactly which classes the model confuses (confusion matrices), techniques for diagnosing why a model is underperforming (training curve analysis, gradient inspection), and systematic debugging strategies for the most common failure modes.

The skills in this section are what separate a beginner who can train a model from a practitioner who can understand, debug, and improve one. In production settings, choosing the right evaluation metric is often more important than choosing the right model architecture.

---

## 7.1 Jargon Buster -- Evaluation Terminology

**Accuracy**: The fraction of predictions that are correct. `accuracy = correct / total`. Accuracy is intuitive and easy to compute, but it can be misleading when classes are imbalanced. If 99% of patients do not have a disease, a model that always predicts "healthy" achieves 99% accuracy but catches zero actual cases. Despite this limitation, accuracy is a useful starting metric when classes are roughly balanced.

**Confusion Matrix**: A table where row i, column j shows how many samples with true label i were predicted as label j. The diagonal elements are correct predictions. Off-diagonal elements are errors. The confusion matrix is the single most informative evaluation tool because it shows not just how many errors the model makes, but exactly what kind of errors -- which classes it confuses with each other. For example, you might discover that your model frequently confuses "cat" with "dog" but never confuses "cat" with "airplane," which makes intuitive sense.

**True Positive (TP)**: A sample that genuinely belongs to the positive class AND the model correctly predicted it as positive. In a disease screening test, a true positive is a sick patient correctly identified as sick.

**True Negative (TN)**: A sample that genuinely belongs to the negative class AND the model correctly predicted it as negative. A healthy patient correctly identified as healthy.

**False Positive (FP, Type I Error)**: A sample that genuinely belongs to the negative class BUT the model incorrectly predicted it as positive. A healthy patient incorrectly flagged as sick. Also called a "false alarm." In spam filtering, a false positive is a legitimate email sent to the spam folder.

**False Negative (FN, Type II Error)**: A sample that genuinely belongs to the positive class BUT the model incorrectly predicted it as negative. A sick patient incorrectly cleared as healthy. This is often the more dangerous error. In cancer screening, a false negative means a cancer case goes undetected.

**Precision**: Out of everything the model predicted as positive, what fraction actually is positive? `precision = TP / (TP + FP)`. High precision means the model rarely cries wolf -- when it says "positive," you can trust it. A spam filter with high precision rarely sends legitimate emails to spam. Precision answers the question: "When the model says yes, how often is it right?"

**Recall (Sensitivity, True Positive Rate)**: Out of everything that actually is positive, what fraction did the model catch? `recall = TP / (TP + FN)`. High recall means the model rarely misses positive cases. A cancer screening test with high recall catches nearly every cancer case. Recall answers the question: "Of all the actual positives, how many did the model find?"

**The Precision-Recall Trade-off**: You can almost always increase precision at the cost of recall, or vice versa, by adjusting the classification threshold. A spam filter with a very high threshold (only flag emails with 99% spam probability) will have high precision (very few false alarms) but low recall (many spam emails slip through). A filter with a low threshold (flag anything above 30% spam probability) will have high recall (catches almost all spam) but low precision (many legitimate emails get flagged). The right balance depends on the costs of each type of error in your specific application.

**F1 Score**: The harmonic mean of precision and recall: `F1 = 2 * precision * recall / (precision + recall)`. The F1 score balances both metrics into a single number. It is high only when BOTH precision and recall are high. An F1 of 0.9 means both precision and recall are good. An F1 of 0.5 means at least one of them is poor. The F1 score is the most commonly reported metric for imbalanced classification problems. A related family of metrics, F-beta scores, let you weight precision vs recall differently.

**Macro Average**: Compute a metric (precision, recall, or F1) independently for each class, then take the unweighted average. This treats every class as equally important regardless of how many samples it has. If you have 10 classes, macro-F1 is the average of the 10 per-class F1 scores.

**Weighted Average**: Compute a metric independently for each class, then take a weighted average where each class's weight is proportional to its number of samples. This accounts for class imbalance -- classes with more samples contribute more to the average.

**Micro Average**: Pool all true positives, false positives, and false negatives across all classes, then compute the metric from the pooled counts. For multi-class classification with single-label samples, micro-average precision, recall, and F1 are all equal to accuracy.

**Classification Report**: A table showing precision, recall, F1 score, and support (number of samples) for each class, plus macro and weighted averages. This is the standard comprehensive evaluation summary. Scikit-learn provides this via `sklearn.metrics.classification_report`.

**ROC Curve (Receiver Operating Characteristic)**: A plot of the True Positive Rate (recall) against the False Positive Rate (1 - specificity) at various classification thresholds. A perfect classifier has a curve that goes straight up to the top-left corner. A random classifier follows the diagonal line. The area under the ROC curve (AUC) summarizes overall performance in a single number from 0 to 1, where 1 is perfect and 0.5 is random.

**Overfitting Indicators**: Signs that the model has memorized the training data rather than learning generalizable patterns. The primary indicator is a growing gap between training performance and validation/test performance. If training accuracy is 98% but test accuracy is 72%, the model is overfitting badly.

**Underfitting Indicators**: Signs that the model is too simple or not trained enough. The primary indicator is that both training and test performance are poor. If training accuracy is only 55% on a task where 90% should be achievable, the model is underfitting.

---

## 7.2 Computing Metrics in PyTorch -- From Scratch

Understanding how metrics are computed from raw model outputs helps you debug cases where off-the-shelf metric libraries give unexpected results. Let us build each metric step by step using only PyTorch tensors.

### 7.2.1 Gathering Predictions Across the Entire Test Set

During evaluation, the model processes data in batches. To compute metrics over the entire test set, you need to collect all predictions and all true labels into single tensors first. This is a pattern you will use in every evaluation function.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Simulate a trained model and test data
torch.manual_seed(42)
num_classes = 5

# Fake test data: 500 samples, 20 features, 5 classes
X_test = torch.randn(500, 20)
Y_test = torch.randint(0, num_classes, (500,))
test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=64)

# A fake trained model (in practice, this would be your actual trained model)
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, num_classes))
model.eval()

# ================================================================
# Collect ALL predictions and labels across ALL batches
# ================================================================
# We cannot compute metrics on individual batches and average them --
# that would give wrong results for metrics like confusion matrices.
# Instead, we accumulate everything into lists and concatenate at the end.

all_predictions = []   # Will hold predicted class indices
all_labels = []        # Will hold true class indices
all_probabilities = [] # Will hold softmax probabilities (for ROC, etc.)

with torch.no_grad():
    for inputs, labels in test_loader:
        # Forward pass: get raw logits from the model
        logits = model(inputs)                         # [batch, 5]

        # Convert logits to probabilities (for metrics that need them)
        probs = torch.softmax(logits, dim=1)           # [batch, 5]

        # Get the predicted class (index of highest probability)
        preds = logits.argmax(dim=1)                   # [batch]

        # Accumulate into lists
        all_predictions.append(preds)
        all_labels.append(labels)
        all_probabilities.append(probs)

# Concatenate all batches into single tensors
all_predictions = torch.cat(all_predictions)       # [500]
all_labels = torch.cat(all_labels)                 # [500]
all_probabilities = torch.cat(all_probabilities)   # [500, 5]

print(f"Total samples evaluated: {len(all_predictions)}")
print(f"Predictions shape: {all_predictions.shape}")
print(f"Labels shape:      {all_labels.shape}")
print(f"Probabilities shape: {all_probabilities.shape}")
```

### 7.2.2 Accuracy -- The Starting Point

Accuracy is the simplest metric: what fraction of predictions match the true labels?

```python
import torch

# Using the all_predictions and all_labels from above

# Method 1: Direct comparison
correct = (all_predictions == all_labels).sum().item()
total = len(all_labels)
accuracy = correct / total
print(f"Accuracy: {correct}/{total} = {accuracy:.1%}")

# Method 2: As a one-liner (the pattern you will use most often)
accuracy_oneliner = (all_predictions == all_labels).float().mean().item()
print(f"Accuracy (one-liner): {accuracy_oneliner:.1%}")
# The .float() converts boolean True/False to 1.0/0.0.
# The .mean() gives the fraction of True values, which is the accuracy.
```

### 7.2.3 Confusion Matrix -- Understanding Every Error

The confusion matrix is a grid where each cell [i, j] counts the number of samples with true class i that were predicted as class j. The diagonal cells (i == j) are correct predictions. Every off-diagonal cell is a specific type of error.

```python
import torch

num_classes = 5
class_names = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]

# Build the confusion matrix from scratch
# confusion[true_class, predicted_class] = count
confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

for true_label, pred_label in zip(all_labels, all_predictions):
    confusion[true_label, pred_label] += 1

# Display it in a readable format
print("CONFUSION MATRIX")
print("(Rows = True class, Columns = Predicted class)")
print()

# Header row
header = f"{'':>10}"
for name in class_names:
    header += f"{name:>10}"
header += f"{'Total':>10}"
print(header)
print("-" * len(header))

# Data rows
for i in range(num_classes):
    row = f"{class_names[i]:>10}"
    for j in range(num_classes):
        count = confusion[i, j].item()
        # Highlight the diagonal (correct predictions) with asterisks
        if i == j:
            row += f"{'*' + str(count):>10}"
        else:
            row += f"{count:>10}"
    row_total = confusion[i].sum().item()
    row += f"{row_total:>10}"
    print(row)

print()

# What does each cell mean?
# confusion[0, 0] = samples truly class 0, correctly predicted as class 0 (TP for class 0)
# confusion[0, 2] = samples truly class 0, wrongly predicted as class 2 (an error)
# confusion[3, 1] = samples truly class 3, wrongly predicted as class 1 (an error)

# The diagonal values tell you per-class accuracy:
print("Per-class accuracy:")
for i in range(num_classes):
    class_total = confusion[i].sum().item()
    class_correct = confusion[i, i].item()
    if class_total > 0:
        print(f"  {class_names[i]}: {class_correct}/{class_total} = {class_correct/class_total:.1%}")
```

### 7.2.4 Precision, Recall, and F1 -- From the Confusion Matrix

Each of these metrics can be computed per-class directly from the confusion matrix. Precision for class i uses column i (all predictions of class i). Recall for class i uses row i (all actual samples of class i). F1 combines them.

```python
import torch

# Using the confusion matrix from above

print(f"{'Class':<10} {'Precision':>10} {'Recall':>10} {'F1 Score':>10} {'Support':>10}")
print("-" * 55)

precisions = []
recalls = []
f1_scores = []
supports = []

for i in range(num_classes):
    # True Positives: correctly predicted as class i
    tp = confusion[i, i].item()

    # False Positives: other classes incorrectly predicted as class i
    # Sum of column i, excluding the diagonal element
    fp = confusion[:, i].sum().item() - tp

    # False Negatives: class i samples incorrectly predicted as other classes
    # Sum of row i, excluding the diagonal element
    fn = confusion[i, :].sum().item() - tp

    # Support: total number of actual samples of class i
    support = confusion[i, :].sum().item()

    # Precision: of everything predicted as class i, how many actually are?
    # precision = TP / (TP + FP)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # Recall: of everything that actually is class i, how many did we catch?
    # recall = TP / (TP + FN)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # F1: harmonic mean of precision and recall
    # F1 = 2 * precision * recall / (precision + recall)
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)
    supports.append(support)

    print(f"{class_names[i]:<10} {precision:>10.3f} {recall:>10.3f} "
          f"{f1:>10.3f} {support:>10}")

# Macro average: simple average across all classes (treats each class equally)
macro_precision = sum(precisions) / num_classes
macro_recall = sum(recalls) / num_classes
macro_f1 = sum(f1_scores) / num_classes

# Weighted average: weighted by the number of samples in each class
total_support = sum(supports)
weighted_precision = sum(p * s for p, s in zip(precisions, supports)) / total_support
weighted_recall = sum(r * s for r, s in zip(recalls, supports)) / total_support
weighted_f1 = sum(f * s for f, s in zip(f1_scores, supports)) / total_support

print("-" * 55)
print(f"{'Macro avg':<10} {macro_precision:>10.3f} {macro_recall:>10.3f} "
      f"{macro_f1:>10.3f} {total_support:>10}")
print(f"{'Wtd avg':<10} {weighted_precision:>10.3f} {weighted_recall:>10.3f} "
      f"{weighted_f1:>10.3f} {total_support:>10}")
```

### 7.2.5 Using scikit-learn for Metrics (The Practical Approach)

In practice, you will use scikit-learn's metrics module rather than computing everything from scratch. The manual computation above was for understanding; scikit-learn is for production.

```python
import torch
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

# Convert PyTorch tensors to NumPy arrays (required by sklearn)
y_true = all_labels.numpy()
y_pred = all_predictions.numpy()

# Classification report: precision, recall, F1, support for every class
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(
    y_true, y_pred,
    target_names=class_names,
    digits=3       # Number of decimal places
))

# Individual metrics
print(f"Overall Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
print(f"Macro F1:          {f1_score(y_true, y_pred, average='macro'):.3f}")
print(f"Weighted F1:       {f1_score(y_true, y_pred, average='weighted'):.3f}")
print()

# Confusion matrix via sklearn
cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix (sklearn):")
print(cm)
```

The `classification_report` function provides everything you need in a single call: per-class precision, recall, F1, and support, plus macro and weighted averages. This is the standard output you would include in a model evaluation report for a client or a research paper.

---

## 7.3 Choosing the Right Metric for Your Problem

Different problems require different metrics. Using the wrong metric can lead you to optimize for the wrong thing, producing a model that looks good on paper but fails in practice. Here is a guide for choosing.

**Balanced classification** (roughly equal number of samples per class): Use accuracy as the primary metric. It is simple, intuitive, and meaningful when classes are balanced. Report per-class accuracy or a confusion matrix if you want to understand class-level performance.

**Imbalanced classification** (some classes have many more samples than others): Use macro F1 as the primary metric. Accuracy is misleading because a model can achieve high accuracy by always predicting the majority class. Macro F1 treats every class equally, so a model that ignores the minority class will have a low macro F1 even if its accuracy is high. Report the full classification report to show per-class performance.

**When false positives are costly** (spam filter flagging legitimate emails, fraud detection blocking legitimate transactions): Optimize for high precision. A false positive means a real user is inconvenienced. You want the model to only flag items when it is very confident.

**When false negatives are costly** (cancer screening missing actual cancer, security system failing to detect intruders): Optimize for high recall. A false negative means a real threat goes undetected. You want the model to catch as many positives as possible, even at the cost of some false alarms.

**When both matter equally**: Use F1 score, which balances precision and recall. This is the default choice when you do not have a strong preference for one type of error over the other.

**Regression tasks**: Use MSE (mean squared error), MAE (mean absolute error), or R-squared. MSE penalizes large errors heavily. MAE is more robust to outliers. R-squared tells you what fraction of the variance in the data is explained by your model (1.0 is perfect, 0.0 means the model is no better than predicting the mean).

```python
import torch

# Demonstrating why accuracy is misleading for imbalanced data

# Scenario: disease screening, 2% of population is positive
torch.manual_seed(42)
n_samples = 10000
true_labels = torch.zeros(n_samples, dtype=torch.long)
true_labels[:200] = 1   # Only 200 out of 10000 are positive (2%)

# Model A: always predicts negative (useless but "accurate")
model_a_preds = torch.zeros(n_samples, dtype=torch.long)

# Model B: catches 80% of positives but has some false alarms
model_b_preds = torch.zeros(n_samples, dtype=torch.long)
model_b_preds[:160] = 1   # Catches 160 of 200 positives (recall = 80%)
model_b_preds[200:400] = 1  # 200 false positives

# Compare metrics
acc_a = (model_a_preds == true_labels).float().mean().item()
acc_b = (model_b_preds == true_labels).float().mean().item()

print(f"Model A (always negative): accuracy = {acc_a:.1%}")
print(f"Model B (catches disease): accuracy = {acc_b:.1%}")
print()
# Model A: 98.0% accuracy (sounds great but catches ZERO disease cases!)
# Model B: 96.0% accuracy (lower accuracy but actually useful!)

# Now look at recall and F1
from sklearn.metrics import classification_report
print("Model A report:")
print(classification_report(true_labels, model_a_preds, target_names=["Healthy","Sick"], zero_division=0))
print("Model B report:")
print(classification_report(true_labels, model_b_preds, target_names=["Healthy","Sick"]))
# Model B has much better recall (0.80 vs 0.00) and F1 for the "Sick" class.
```

This example demonstrates vividly why accuracy alone is insufficient. Model A has higher accuracy (98% vs 96%) but is completely useless for the actual task of detecting disease. Model B has lower accuracy but actually catches 80% of the sick patients, which is what matters. The F1 score for the "Sick" class reveals this clearly: Model A has F1=0.00 while Model B has a meaningful F1 score.

---

## 7.4 Training Curve Analysis -- Diagnosing Problems

The training history (loss and accuracy over epochs) is your primary diagnostic tool. By comparing the training and validation curves, you can identify what is going wrong and what to fix.

### 7.4.1 The Diagnostic Framework

```python
import torch

def analyze_training_curves(train_losses, val_losses, train_accs, val_accs):
    """
    Analyze training history to diagnose potential problems.

    This function examines the relationship between training and validation
    metrics to identify overfitting, underfitting, and other issues.
    """
    n_epochs = len(train_losses)
    final_train_loss = train_losses[-1]
    final_val_loss = val_losses[-1]
    final_train_acc = train_accs[-1]
    final_val_acc = val_accs[-1]

    # The gap between training and validation performance
    acc_gap = final_train_acc - final_val_acc
    loss_gap = final_val_loss - final_train_loss

    print("=" * 60)
    print("TRAINING CURVE ANALYSIS")
    print("=" * 60)
    print(f"Epochs trained:       {n_epochs}")
    print(f"Final train loss:     {final_train_loss:.4f}")
    print(f"Final val loss:       {final_val_loss:.4f}")
    print(f"Final train accuracy: {final_train_acc:.1%}")
    print(f"Final val accuracy:   {final_val_acc:.1%}")
    print(f"Accuracy gap:         {acc_gap:.1%}")
    print()

    # Check if validation loss is still decreasing
    recent_val_losses = val_losses[-5:]
    val_still_decreasing = all(
        recent_val_losses[i] >= recent_val_losses[i+1]
        for i in range(len(recent_val_losses)-1)
    )

    # Diagnosis
    print("DIAGNOSIS:")

    if final_train_acc < 0.5:
        print("  [SEVERE UNDERFITTING] Training accuracy is very low.")
        print("  Possible causes:")
        print("    - Model is too small (not enough capacity)")
        print("    - Learning rate is too low")
        print("    - Bug in data pipeline (labels might be wrong)")
        print("    - Bug in model architecture (wrong layer sizes)")

    elif acc_gap > 0.15:
        print(f"  [OVERFITTING] Large gap ({acc_gap:.1%}) between train and val accuracy.")
        print("  The model has memorized training data but does not generalize.")
        print("  Possible fixes:")
        print("    - Add more dropout (increase dropout rate)")
        print("    - Add or increase weight decay")
        print("    - Add more data augmentation")
        print("    - Use a smaller model")
        print("    - Use early stopping (stop at the epoch with best val loss)")
        print("    - Get more training data")

    elif val_still_decreasing:
        print("  [UNDERTRAINED] Validation loss is still decreasing.")
        print("  The model would benefit from more training epochs.")
        print("  Consider increasing the number of epochs or patience.")

    else:
        print(f"  [HEALTHY] Training appears normal.")
        print(f"  Train-val gap of {acc_gap:.1%} is within acceptable range.")

    print()

    # Print the learning trajectory
    print("TRAJECTORY (every 5 epochs):")
    print(f"{'Epoch':>6} {'Train Loss':>11} {'Val Loss':>9} "
          f"{'Train Acc':>10} {'Val Acc':>8} {'Gap':>6}")
    print("-" * 55)
    for i in range(0, n_epochs, max(1, n_epochs // 10)):
        gap = train_accs[i] - val_accs[i]
        print(f"{i+1:6d} {train_losses[i]:11.4f} {val_losses[i]:9.4f} "
              f"{train_accs[i]:9.1%} {val_accs[i]:7.1%} {gap:5.1%}")


# Example usage with simulated training histories:

# Scenario 1: Healthy training
train_losses_healthy = [2.0 - i*0.035 for i in range(40)]
val_losses_healthy = [2.1 - i*0.030 for i in range(40)]
train_accs_healthy = [0.3 + i*0.015 for i in range(40)]
val_accs_healthy = [0.28 + i*0.013 for i in range(40)]

print("\n--- Scenario: Healthy Training ---")
analyze_training_curves(
    train_losses_healthy, val_losses_healthy,
    train_accs_healthy, val_accs_healthy
)

# Scenario 2: Overfitting
train_accs_overfit = [0.3 + i*0.017 for i in range(40)]
val_accs_overfit = [0.28 + min(i*0.012, 0.35) for i in range(40)]
train_losses_overfit = [2.0 - i*0.04 for i in range(40)]
val_losses_overfit = [2.1 - min(i*0.02, 0.5) + max(0, (i-25)*0.015) for i in range(40)]

print("\n--- Scenario: Overfitting ---")
analyze_training_curves(
    train_losses_overfit, val_losses_overfit,
    train_accs_overfit, val_accs_overfit
)
```

---

## 7.5 Common Failure Modes and How to Fix Them

This section is a troubleshooting guide for the most common problems you will encounter during training. For each problem, I describe the symptoms (what you see), the cause (what went wrong), and the fix (what to do about it).

### 7.5.1 Loss is NaN or Infinity

**Symptoms**: The loss suddenly becomes `nan` or `inf` during training. Once this happens, all subsequent losses are also `nan` because arithmetic with `nan` produces `nan`.

**Causes**: The most common cause is a learning rate that is too high, causing weight updates that are so large they push activations into extreme ranges where floating-point arithmetic overflows. Other causes include division by zero in a custom loss function, taking the log of zero or a negative number, or extremely large input values that were not normalized.

**Fixes and diagnostic code**:

```python
import torch
import torch.nn as nn

# Diagnostic: check for NaN in loss and gradients
def check_for_nan(model, loss, epoch, batch_idx):
    """Call this inside your training loop to catch NaN early."""
    if torch.isnan(loss):
        print(f"NaN loss detected at epoch {epoch}, batch {batch_idx}!")
        print("Checking gradients for NaN...")
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"  NaN gradient in: {name}")
                if torch.isinf(param.grad).any():
                    print(f"  Inf gradient in: {name}")
        return True
    return False

# Diagnostic: check your input data
def check_data_health(dataloader):
    """Verify that input data has no NaN or extreme values."""
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        if torch.isnan(inputs).any():
            print(f"NaN found in inputs at batch {batch_idx}!")
            return False
        if torch.isinf(inputs).any():
            print(f"Inf found in inputs at batch {batch_idx}!")
            return False
        if batch_idx == 0:
            print(f"Input stats: min={inputs.min():.3f}, max={inputs.max():.3f}, "
                  f"mean={inputs.mean():.3f}, std={inputs.std():.3f}")
    print("Data health check passed.")
    return True

# Fixes checklist:
# 1. Reduce learning rate (try 10x smaller)
# 2. Add gradient clipping: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
# 3. Check that inputs are normalized (mean ~0, std ~1)
# 4. Use nn.CrossEntropyLoss instead of manually computing log(softmax(x))
#    (the built-in version is numerically stable)
# 5. Check for log(0) in custom loss functions (add a small epsilon: log(x + 1e-8))
```

### 7.5.2 Loss is Not Decreasing

**Symptoms**: The loss stays approximately the same value for many epochs, or decreases extremely slowly. The model is not learning.

**Causes and fixes**:

```python
# Cause 1: Learning rate too small
# Fix: Increase lr by 10x. Try lr=0.01 or lr=0.1 for SGD, lr=0.001 for Adam.

# Cause 2: Forgetting optimizer.zero_grad()
# This causes gradient accumulation, making updates increasingly wrong.
# WRONG:
# for batch in loader:
#     output = model(batch)
#     loss = criterion(output, labels)
#     loss.backward()
#     optimizer.step()       # Gradients from ALL previous batches accumulate!
# CORRECT:
# for batch in loader:
#     optimizer.zero_grad()  # MUST be here
#     output = model(batch)
#     loss = criterion(output, labels)
#     loss.backward()
#     optimizer.step()

# Cause 3: Model is not in training mode
# If model.eval() was called and model.train() was not called before training,
# dropout is disabled and batchnorm uses running stats.
# Fix: Always call model.train() at the start of each epoch.

# Cause 4: Labels are wrong or shuffled incorrectly
# Verify by checking a few samples:
import torch
from torch.utils.data import DataLoader

def verify_labels(dataset, num_samples=5):
    """Spot-check that data and labels look correct."""
    print("Sample verification:")
    for i in range(min(num_samples, len(dataset))):
        data, label = dataset[i]
        print(f"  Sample {i}: data shape={data.shape}, "
              f"data range=[{data.min():.2f}, {data.max():.2f}], label={label}")
```

### 7.5.3 Training Loss Decreases but Validation Loss Increases

This is the classic overfitting pattern. The model is memorizing the training data rather than learning generalizable features.

```python
import torch
import torch.nn as nn

# Systematic approach to reducing overfitting:

# Step 1: Add or increase data augmentation (most impactful)
# More augmentation = more data diversity = harder to memorize
import torchvision.transforms as transforms
stronger_augmentation = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),          # Add rotation
    transforms.ColorJitter(0.2, 0.2, 0.2),  # Add color jitter
    transforms.RandomErasing(p=0.2),         # Randomly erase patches
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

# Step 2: Add or increase dropout
# Higher dropout = more regularization = less overfitting
# model.dropout = nn.Dropout(0.5)  # Increase from 0.3 to 0.5

# Step 3: Add or increase weight decay
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
# Try weight_decay values: 1e-4, 1e-3, 1e-2

# Step 4: Use a smaller model
# Reduce the number of layers or the number of neurons per layer.
# A model with fewer parameters has less capacity to memorize.

# Step 5: Use early stopping (Section 4.5.3)
# Stop training when validation loss starts increasing.

# Step 6: Get more training data (if possible)
# More data makes memorization harder and generalization easier.
```

### 7.5.4 Accuracy is Stuck at 1/num_classes (Random Chance)

**Symptoms**: For a 10-class problem, accuracy hovers around 10% (random guessing). The model is not learning anything useful.

```python
# This is often caused by a bug, not a hyperparameter issue.

# Bug 1: Labels are wrong
# Check that labels are integers in [0, num_classes - 1]
# labels = torch.tensor([0, 1, 2, ...])  # NOT [1, 2, 3, ...]

# Bug 2: Wrong loss function
# For multi-class: use nn.CrossEntropyLoss (expects long labels)
# For binary:      use nn.BCEWithLogitsLoss (expects float labels)
# Mixing these up produces meaningless gradients.

# Bug 3: Model output size does not match num_classes
# If you have 10 classes but the last layer outputs 5, the loss function
# will either crash or produce wrong gradients.

# Bug 4: Data is not being shuffled
# Without shuffling, the model might see all class-0 samples first,
# then all class-1, etc., which makes learning very difficult.
# Fix: DataLoader(dataset, shuffle=True)

# Bug 5: Input data has wrong shape or is not normalized
# Images should be [batch, channels, height, width], not [batch, height, width, channels]
# Features should be normalized to approximately mean=0, std=1

# Diagnostic function:
def sanity_check(model, criterion, loader, device, num_classes):
    """Run a sanity check to diagnose why the model is not learning."""
    model.eval()
    batch = next(iter(loader))
    inputs, labels = batch[0].to(device), batch[1].to(device)

    print(f"Input shape:  {inputs.shape}")
    print(f"Input dtype:  {inputs.dtype}")
    print(f"Input range:  [{inputs.min():.2f}, {inputs.max():.2f}]")
    print(f"Label shape:  {labels.shape}")
    print(f"Label dtype:  {labels.dtype}")
    print(f"Label range:  [{labels.min()}, {labels.max()}]")
    print(f"Label distribution: {torch.bincount(labels, minlength=num_classes).tolist()}")

    with torch.no_grad():
        output = model(inputs)
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    print(f"Output sample: {output[0].tolist()}")

    loss = criterion(output, labels)
    print(f"Loss: {loss.item():.4f}")
    print(f"Expected random loss: {-torch.log(torch.tensor(1.0/num_classes)):.4f}")
    # For CrossEntropyLoss, random guessing gives -log(1/C) = log(C)
    # For 10 classes: log(10) = 2.302
```

### 7.5.5 Vanishing or Exploding Gradients

**Symptoms**: The model trains but the loss barely moves (vanishing gradients) or the loss diverges to infinity (exploding gradients). Deeper networks are more susceptible to both problems.

```python
import torch
import torch.nn as nn

def monitor_gradients(model):
    """
    Print statistics about the gradients in each layer.
    Call this after loss.backward() but before optimizer.step().

    Healthy gradients have:
    - Mean close to 0 (can be positive or negative)
    - Std in a reasonable range (not extremely small or large)
    - No NaN or Inf values

    Warning signs:
    - All gradients near zero (vanishing) -> deeper layers are not learning
    - Gradients growing larger in earlier layers (exploding) -> training will diverge
    - Very different scales across layers -> some layers learn much faster than others
    """
    print(f"{'Layer':<30} {'Grad Mean':>12} {'Grad Std':>12} "
          f"{'Grad Min':>12} {'Grad Max':>12}")
    print("-" * 80)

    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad
            print(f"{name:<30} {grad.mean():>12.6f} {grad.std():>12.6f} "
                  f"{grad.min():>12.6f} {grad.max():>12.6f}")

# Usage in a training loop:
# optimizer.zero_grad()
# output = model(inputs)
# loss = criterion(output, labels)
# loss.backward()
# monitor_gradients(model)      # Call here, after backward, before step
# optimizer.step()

# Fixes for vanishing gradients:
# 1. Use ReLU or GELU instead of sigmoid/tanh
# 2. Add batch normalization (stabilizes activation distributions)
# 3. Use residual connections (gradients flow through skip connections)
# 4. Use proper weight initialization (Kaiming for ReLU)

# Fixes for exploding gradients:
# 1. Gradient clipping: torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
# 2. Reduce learning rate
# 3. Add batch normalization
```

---

## 7.6 Evaluation Utilities -- Reusable Code

### 7.6.1 A Complete Evaluation Toolkit

This class bundles all the evaluation functionality into a reusable module.

```python
import torch
import numpy as np
from collections import defaultdict

class ModelEvaluator:
    """
    A comprehensive evaluation toolkit for PyTorch classification models.

    Usage:
        evaluator = ModelEvaluator(model, test_loader, device, class_names)
        results = evaluator.evaluate()
        evaluator.print_report()
    """

    def __init__(self, model, dataloader, device, class_names=None):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.class_names = class_names
        self.results = None

    def evaluate(self):
        """Run evaluation and compute all metrics."""
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []
        total_loss = 0.0

        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for inputs, labels in self.dataloader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(inputs)
                loss = criterion(logits, labels)
                probs = torch.softmax(logits, dim=1)

                all_preds.append(logits.argmax(dim=1).cpu())
                all_labels.append(labels.cpu())
                all_probs.append(probs.cpu())
                total_loss += loss.item() * inputs.size(0)

        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)
        probs = torch.cat(all_probs)

        num_classes = probs.shape[1]
        num_samples = len(labels)

        # Build confusion matrix
        cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
        for t, p in zip(labels, preds):
            cm[t, p] += 1

        # Per-class metrics
        per_class = {}
        for i in range(num_classes):
            tp = cm[i, i].item()
            fp = cm[:, i].sum().item() - tp
            fn = cm[i, :].sum().item() - tp
            support = cm[i, :].sum().item()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)

            name = self.class_names[i] if self.class_names else f"Class {i}"
            per_class[name] = {
                "precision": precision, "recall": recall,
                "f1": f1, "support": support
            }

        self.results = {
            "accuracy": (preds == labels).float().mean().item(),
            "loss": total_loss / num_samples,
            "confusion_matrix": cm,
            "per_class": per_class,
            "predictions": preds,
            "labels": labels,
            "probabilities": probs,
        }
        return self.results

    def print_report(self):
        """Print a comprehensive evaluation report."""
        if self.results is None:
            self.evaluate()

        r = self.results
        num_classes = r["confusion_matrix"].shape[0]

        print("=" * 65)
        print("MODEL EVALUATION REPORT")
        print("=" * 65)
        print(f"Total Samples:  {len(r['labels'])}")
        print(f"Overall Loss:   {r['loss']:.4f}")
        print(f"Overall Accuracy: {r['accuracy']:.1%}")
        print()

        # Per-class metrics
        print(f"{'Class':<15} {'Precision':>10} {'Recall':>10} "
              f"{'F1':>10} {'Support':>10}")
        print("-" * 58)

        f1_values = []
        supports = []
        for name, metrics in r["per_class"].items():
            print(f"{name:<15} {metrics['precision']:>10.3f} "
                  f"{metrics['recall']:>10.3f} {metrics['f1']:>10.3f} "
                  f"{metrics['support']:>10}")
            f1_values.append(metrics['f1'])
            supports.append(metrics['support'])

        macro_f1 = np.mean(f1_values)
        total_support = sum(supports)
        weighted_f1 = sum(f * s for f, s in zip(f1_values, supports)) / total_support

        print("-" * 58)
        print(f"{'Macro avg':<15} {'':>10} {'':>10} {macro_f1:>10.3f} {total_support:>10}")
        print(f"{'Weighted avg':<15} {'':>10} {'':>10} {weighted_f1:>10.3f} {total_support:>10}")

        # Confusion matrix
        print(f"\nCONFUSION MATRIX:")
        cm = r["confusion_matrix"]
        names = list(r["per_class"].keys())
        header = f"{'True \\ Pred':<12}"
        for n in names:
            header += f"{n[:8]:>9}"
        print(header)
        for i, name in enumerate(names):
            row = f"{name:<12}"
            for j in range(num_classes):
                val = cm[i, j].item()
                row += f"{val:>9}"
            print(row)

        # Most confused pairs
        print(f"\nMOST CONFUSED PAIRS:")
        cm_no_diag = cm.clone().float()
        for i in range(num_classes):
            cm_no_diag[i, i] = 0   # Zero out diagonal
        top_errors = []
        for i in range(num_classes):
            for j in range(num_classes):
                if i != j and cm_no_diag[i, j] > 0:
                    top_errors.append((cm_no_diag[i, j].item(), names[i], names[j]))
        top_errors.sort(reverse=True)
        for count, true_name, pred_name in top_errors[:5]:
            print(f"  {true_name} mistaken as {pred_name}: {int(count)} times")
```

---

## 7.7 Hands-On Code -- Google Colab Cells

### Cell 1: Computing All Metrics from Scratch

```python
# ============================================================================
# CELL 1: Build and evaluate a model, compute all metrics
# ============================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create a simple classification problem
n, d, c = 2000, 15, 5
X = torch.randn(n, d)
W = torch.randn(d, c)
Y = (X @ W + 0.3 * torch.randn(n, c)).argmax(1)

# Split
train_ds = TensorDataset(X[:1600], Y[:1600])
test_ds = TensorDataset(X[1600:], Y[1600:])
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
test_dl = DataLoader(test_ds, batch_size=128)

# Train a simple model
model = nn.Sequential(
    nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, c)
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(30):
    model.train()
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        criterion(model(xb), yb).backward()
        optimizer.step()

# Collect predictions
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        xb = xb.to(device)
        all_preds.append(model(xb).argmax(1).cpu())
        all_labels.append(yb)

preds = torch.cat(all_preds)
labels = torch.cat(all_labels)

# Accuracy
acc = (preds == labels).float().mean()
print(f"Accuracy: {acc:.1%}\n")

# Confusion matrix
cm = torch.zeros(c, c, dtype=torch.long)
for t, p in zip(labels, preds):
    cm[t, p] += 1
print(f"Confusion Matrix:\n{cm}\n")

# Per-class metrics
print(f"{'Class':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'Support':>8}")
print("-" * 40)
for i in range(c):
    tp = cm[i,i].item()
    fp = cm[:,i].sum().item() - tp
    fn = cm[i,:].sum().item() - tp
    sup = cm[i,:].sum().item()
    p = tp/(tp+fp) if tp+fp > 0 else 0
    r = tp/(tp+fn) if tp+fn > 0 else 0
    f = 2*p*r/(p+r) if p+r > 0 else 0
    print(f"  {i:>5} {p:>7.3f} {r:>7.3f} {f:>7.3f} {sup:>8}")
```

### Cell 2: Using sklearn for a Full Classification Report

```python
# ============================================================================
# CELL 2: scikit-learn classification report
# ============================================================================
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Using preds and labels from Cell 1
y_true = labels.numpy()
y_pred = preds.numpy()

print("FULL CLASSIFICATION REPORT")
print("=" * 55)
print(classification_report(y_true, y_pred, digits=3))

print("CONFUSION MATRIX")
print(confusion_matrix(y_true, y_pred))
```

### Cell 3: Demonstrating the Accuracy Trap

```python
# ============================================================================
# CELL 3: Why accuracy is misleading for imbalanced data
# ============================================================================
import torch
from sklearn.metrics import classification_report

# Imbalanced dataset: 95% class 0, 5% class 1
n = 10000
labels = torch.zeros(n, dtype=torch.long)
labels[:500] = 1  # Only 500 positive samples

# Model A: always predicts majority class (useless)
preds_a = torch.zeros(n, dtype=torch.long)

# Model B: catches 80% of positives, 5% false positive rate
preds_b = torch.zeros(n, dtype=torch.long)
preds_b[:400] = 1    # 400 of 500 positives caught
preds_b[500:975] = 1 # 475 false positives

acc_a = (preds_a == labels).float().mean()
acc_b = (preds_b == labels).float().mean()

print(f"Model A accuracy: {acc_a:.1%}  (always predicts 'negative')")
print(f"Model B accuracy: {acc_b:.1%}  (actually detects positives)")
print()
print("Model A report:")
print(classification_report(labels, preds_a, target_names=["Neg", "Pos"], zero_division=0))
print("Model B report:")
print(classification_report(labels, preds_b, target_names=["Neg", "Pos"]))
print("Model A has HIGHER accuracy but ZERO recall for the positive class!")
print("Model B has lower accuracy but is actually useful.")
```

### Cell 4: Training Curve Diagnosis

```python
# ============================================================================
# CELL 4: Training a model and analyzing the curves
# ============================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
X = torch.randn(1000, 10)
Y = (X @ torch.randn(10, 4)).argmax(1)
train_ds = TensorDataset(X[:800], Y[:800])
val_ds = TensorDataset(X[800:], Y[800:])
train_dl = DataLoader(train_ds, 64, shuffle=True)
val_dl = DataLoader(val_ds, 128)

# Deliberately overfit-prone model (large, no regularization)
model = nn.Sequential(
    nn.Linear(10, 256), nn.ReLU(),
    nn.Linear(256, 256), nn.ReLU(),
    nn.Linear(256, 4)
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

history = {"t_loss": [], "v_loss": [], "t_acc": [], "v_acc": []}

for epoch in range(80):
    model.train()
    t_loss, t_ok, t_n = 0, 0, 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        t_loss += loss.item()*xb.size(0)
        t_ok += (out.argmax(1)==yb).sum().item()
        t_n += yb.size(0)

    model.eval()
    v_loss, v_ok, v_n = 0, 0, 0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            v_loss += criterion(out, yb).item()*xb.size(0)
            v_ok += (out.argmax(1)==yb).sum().item()
            v_n += yb.size(0)

    history["t_loss"].append(t_loss/t_n)
    history["v_loss"].append(v_loss/v_n)
    history["t_acc"].append(t_ok/t_n)
    history["v_acc"].append(v_ok/v_n)

# Print analysis
print(f"{'Epoch':>5} {'T.Loss':>8} {'V.Loss':>8} {'T.Acc':>7} {'V.Acc':>7} {'Gap':>6}")
print("-" * 45)
for i in range(0, 80, 10):
    gap = history["t_acc"][i] - history["v_acc"][i]
    print(f"{i+1:5d} {history['t_loss'][i]:8.4f} {history['v_loss'][i]:8.4f} "
          f"{history['t_acc'][i]:6.1%} {history['v_acc'][i]:6.1%} {gap:5.1%}")

# Diagnosis
final_gap = history["t_acc"][-1] - history["v_acc"][-1]
print(f"\nFinal gap: {final_gap:.1%}")
if final_gap > 0.15:
    print("OVERFITTING detected. Consider adding dropout and weight decay.")
```

### Cell 5: Gradient Health Monitoring

```python
# ============================================================================
# CELL 5: Checking gradient health during training
# ============================================================================
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(20, 128), nn.ReLU(),
    nn.Linear(128, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 5)
)

x = torch.randn(32, 20)
y = torch.randint(0, 5, (32,))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# One training step
optimizer.zero_grad()
loss = criterion(model(x), y)
loss.backward()

# Check gradient health
print(f"{'Layer':<15} {'Grad Mean':>12} {'Grad Std':>12} {'Grad Norm':>12}")
print("-" * 55)
for name, param in model.named_parameters():
    if param.grad is not None and 'weight' in name:
        g = param.grad
        print(f"{name:<15} {g.mean():>12.6f} {g.std():>12.6f} {g.norm():>12.6f}")

# Healthy: grad norms are similar across layers (within 10x)
# Vanishing: grad norms decrease dramatically in earlier layers
# Exploding: grad norms increase dramatically in earlier layers
```

---

## 7.8 Section 7 Summary -- What You Learned and Why It Matters

**Accuracy** is the simplest metric but can be dangerously misleading for imbalanced datasets. A model that always predicts the majority class can achieve high accuracy while being completely useless. Always look beyond accuracy for any real-world problem.

**The confusion matrix** is the most informative single evaluation tool. It shows not just how many errors the model makes, but exactly what kind of errors -- which classes are confused with which other classes. Reading a confusion matrix is a core skill for any machine learning practitioner.

**Precision, recall, and F1 score** capture different aspects of model performance. Precision measures "when the model says yes, how often is it right?" Recall measures "of all actual positives, how many did the model find?" F1 balances both. Choosing the right metric depends on the costs of false positives vs false negatives in your specific application. For imbalanced problems, macro F1 (which treats all classes equally) is a more informative summary than accuracy.

**Training curve analysis** is your primary diagnostic tool. Comparing training and validation loss/accuracy over epochs reveals whether the model is overfitting (train improves while val degrades), underfitting (both are poor), undertrained (both still improving), or healthy (both improve together with a small gap). Each diagnosis has specific, actionable fixes.

**Common failure modes** have systematic causes and fixes. NaN loss usually means the learning rate is too high or there is a numerical instability. Flat loss means the learning rate is too low, gradients are not flowing, or there is a bug in the data pipeline. Random-chance accuracy means there is a bug in labels, loss function choice, or data shape. Overfitting means the model needs more regularization or more data.

**Gradient monitoring** reveals vanishing and exploding gradient problems by showing the gradient statistics at each layer. Healthy training shows similar gradient norms across layers. Vanishing gradients (norms shrinking in earlier layers) are fixed with ReLU, batch normalization, and residual connections. Exploding gradients (norms growing) are fixed with gradient clipping and learning rate reduction.

In Section 8, we will cover saving, loading, and exporting models -- the skills you need to preserve your trained model and prepare it for deployment.

---

*End of Section 7. Proceed to Section 8: Saving, Loading, and Exporting Models when ready.*
