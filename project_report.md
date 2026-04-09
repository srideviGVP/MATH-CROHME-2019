What I got wrong: Comparing predicted relation sequence to ground truth relation sequence is NOT expression rate. That's still just a pair-level check done at expression scope.
Correct understanding:
The actual pipeline is:
1. Predicted relations → build 2D symbol layout tree (who is parent of whom, what relation)
2. Traverse that tree with LaTeX syntax rules → generate LaTeX string
o \frac + Above child a + Below child b → \frac{a}{b}
o x + Sup child 2 → x^{2}
o \sqrt + Inside child 3 → \sqrt{3}
3. Ground truth LaTeX exists inside the InkML file (<annotation type="truth"> tag)
4. Expression Rate = compare generated LaTeX string to ground truth LaTeX string — exact match
Current code does NONE of steps 2, 3, 4. The output file just stores sym rel sym rel ... — never builds the tree, never generates LaTeX, never reads ground truth LaTeX from InkML.
So the 58.60% I reported is meaningless as an expression rate — it was just pair accuracy measured per expression.
The real work needed:
• Build LaTeX tree traversal from predicted relations
• Extract ground truth LaTeX from InkML file
• Compare strings
Should I first check if the InkML files contain the ground truth LaTeX annotation, then build the LaTeX generator?




# Spatial Relation Classification in Online Handwritten Mathematical Expressions
### A Deep Learning Approach using BiLSTM and Edge-Gated Attention Networks (EGAT)
### CROHME 2019 Dataset

---

# CHAPTER 1 — INTRODUCTION

## 1.1 Background

Mathematics is a universal language, but communicating mathematical expressions digitally
has always been a challenge. When a person writes a mathematical formula by hand — on a
tablet, digital pen, or touchscreen — the device captures a sequence of pen strokes over
time. This is called **online handwriting**, because the temporal order and movement of
the pen are recorded, unlike **offline handwriting** which only captures a static image.

Recognizing handwritten mathematical expressions (HME) is far more difficult than
recognizing ordinary handwritten text. In regular text, symbols appear left-to-right in a
single line. In mathematics, symbols can appear:

- To the **right** of another symbol (normal reading order: `a + b`)
- As a **superscript** (exponent: `x²`)
- As a **subscript** (index: `x_i`)
- **Above** a symbol (numerator of fraction, top of summation limit: `∑ above`)
- **Below** a symbol (denominator, bottom of summation limit: `∑ below`)
- **Inside** a symbol (under a square root: `√x`)
- With **no structural relation** (`NoRel`) — spatially close but unrelated

This two-dimensional spatial structure is what makes mathematical expression recognition
(MER) a unique and difficult problem in the field of pattern recognition and artificial
intelligence.

## 1.2 Motivation

Modern mathematical recognition systems work in two stages:

1. **Symbol recognition** — identifying WHAT each symbol is (e.g., is this stroke a `2`,
   an `x`, or a `\sum`?)
2. **Relation classification** — identifying HOW symbols relate to each other spatially
   (right, above, sub, etc.)

This project focuses entirely on **Stage 2: Relation Classification**. Given that the
symbols are already identified (provided by the dataset ground truth), the task is to
build a model that correctly classifies the spatial/structural relationship between every
pair of symbols in an expression.

Getting this stage right is critical because:
- A wrong relation turns `x²` into `x 2` (superscript missed)
- A wrong relation turns `√(x+1)` into something with no inside relationship
- The final LaTeX or MathML output depends entirely on correct relation structure

## 1.3 Research Reference

This work is based on the architecture described in:

> **arxiv paper 2511.02288**
> "Stack of three BLSTM layers with 128 hidden units" combined with
> "EGAT with edge-weighted attention" for relation classification.

---

# CHAPTER 2 — PROBLEM STATEMENT

## 2.1 Formal Definition

**Given:**
- A set of N handwritten symbols S = {s₁, s₂, ..., sN} from one mathematical expression
- Each symbol sᵢ consists of one or more pen strokes (sequences of (x,y) coordinates over time)
- Each symbol has an associated label (e.g., `x`, `2`, `\sqrt`, `\sum`)

**Task:**
- For every ordered pair (sᵢ, sⱼ) where i ≠ j, predict the relation R(sᵢ → sⱼ)
- R ∈ {Right, NoRel, Sup, Sub, Above, Below, Inside}

**Output:**
- A structured expression string: `sym₀ rel₀₁ sym₁ rel₁₂ sym₂ ...`
- Example: `x Sup 2 Right + Right y` → represents `x² + y`

## 2.2 The 7 Relation Classes

| Relation | Meaning                        | Example         |
|----------|-------------------------------|-----------------|
| Right    | sⱼ is to the right of sᵢ      | `a → b` in `ab` |
| NoRel    | No structural relation         | Distant symbols |
| Sup      | sⱼ is superscript of sᵢ       | `x → 2` in `x²` |
| Sub      | sⱼ is subscript of sᵢ         | `x → i` in `xᵢ` |
| Above    | sⱼ is above sᵢ                | limit above `∑` |
| Below    | sⱼ is below sᵢ                | limit below `∑` |
| Inside   | sⱼ is inside sᵢ               | `x` inside `√`  |

## 2.3 Why This Is Hard

**Class imbalance:** In real mathematical expressions, most symbol pairs have no relation
(NoRel), and Right is very common. Rare relations like Above (only 78 test samples out of
11,336 pairs = 0.69%) are critical but underrepresented.

**Visual ambiguity:** The difference between `Sub` (subscript) and `Below` (under sum
symbol) is subtle — both involve a symbol appearing below another. Similarly `Above` and
`Sup` (superscript) both appear above. The model must learn the fine-grained geometric
and size-based distinctions.

**Structural complexity:** The number of pairs grows as N×(N-1) — for an expression with
10 symbols, that is 90 ordered pairs to classify. Most will be NoRel, but a few carry the
actual structure.

---

# CHAPTER 3 — DATASET: CROHME 2019

## 3.1 What is CROHME?

**CROHME** stands for **Competition on Recognition of Online Handwritten Mathematical
Expressions**. It is the standard benchmark dataset for this task, collected and
maintained over multiple international competitions (2011, 2012, 2013, 2014, 2016, 2019).

The 2019 edition (used in this project) contains:
- **Training set:** 8,900 mathematical expressions
- **Test set:** 1,198 mathematical expressions
- Written by multiple different writers
- Covering a wide range of mathematical complexity

## 3.2 Data Format: InkML

Each expression is stored as an **InkML file** — an XML-based format standardized by the
W3C specifically for ink (handwriting) data.

### InkML File Structure

```xml
<ink xmlns="http://www.w3.org/2003/InkML">

  <!-- RAW STROKES: each trace is one pen-down to pen-up movement -->
  <trace id="1">
    412 371, 413 371, 416 370, 421 368, ...
  </trace>
  <trace id="2">
    500 300, 501 299, 505 295, ...
  </trace>

  <!-- SYMBOL GROUPS: which traces belong to which symbol -->
  <traceGroup>
    <annotation>Segmentation</annotation>

    <traceGroup>
      <annotation>x</annotation>          <!-- symbol label -->
      <traceView traceDataRef="1"/>        <!-- uses trace id=1 -->
    </traceGroup>

    <traceGroup>
      <annotation>2</annotation>          <!-- symbol label -->
      <traceView traceDataRef="2"/>        <!-- uses trace id=2 -->
    </traceGroup>

  </traceGroup>
</ink>
```

### Key Points About InkML

- A **trace** = one continuous pen stroke (coordinates recorded while pen is touching surface)
- A **symbol** can have MULTIPLE traces (e.g., `i` has two traces: the vertical bar and the dot)
- Coordinates are raw pixel values — NOT normalized
- The temporal order within each trace is preserved (important for stroke direction features)
- The `traceGroup` hierarchy tells us which traces belong to which symbol

## 3.3 Label File Format

Alongside the InkML files, a separate text file provides the ground-truth relation
structure:

```
crohme2019/train/MfrDB2372.inkml    f Sup \prime NoRel ( Right x Right )
crohme2019/train/MfrDB3179.inkml    h Right ( Right x Right COMMA Right y Right )
```

Format: `filepath TAB sym₀ rel₀₁ sym₁ rel₁₂ sym₂ ...`

This interleaved symbol-relation string encodes the full structural tree of the expression
as a linear sequence.

## 3.4 Dataset Statistics (from our diagnostic run)

| Split    | Expressions | Labelled pairs | Skip (single) |
|----------|------------|----------------|---------------|
| Train    | 8,415      | 78,208         | 485           |
| Test     | 1,198      | 11,336         | 0             |

**Class distribution in training set:**

| Relation | Count  | % of total | Imbalance vs Right |
|----------|--------|------------|-------------------|
| Right    | 46,147 | 59.0%      | 1.0x (baseline)  |
| NoRel    | 17,531 | 22.4%      | 2.6x             |
| Sup      | 4,966  | 6.4%       | 9.3x             |
| Sub      | 3,671  | 4.7%       | 12.6x            |
| Above    | 763    | 1.0%       | **60.5x**        |
| Below    | 3,691  | 4.7%       | 12.5x            |
| Inside   | 1,439  | 1.8%       | **32.1x**        |

The extreme imbalance of `Above` (60.5x less frequent than `Right`) is a core challenge.

---

# CHAPTER 4 — PIPELINE ARCHITECTURE

The system is a 4-step pipeline where each step feeds into the next.

```
InkML File
    │
    ▼
[STEP 1] RDP Stroke Sampling + 4-Feature Extraction
    │  Output: (N_points × 4) feature array per symbol
    ▼
[STEP 2] BiLSTM Symbol Encoder
    │  Output: 128-dim stroke embedding + 120-dim one-hot = 248-dim node vector
    ▼
[STEP 3] Spatial Pair Feature Construction
    │  Output: 18-dim feature vector for every ordered symbol pair
    ▼
[STEP 4] EGAT Relation Classifier
    │  Output: 7-class probability distribution per pair
    ▼
Predicted: Right / NoRel / Sup / Sub / Above / Below / Inside
```

---

## STEP 1: Stroke Sampling and Feature Extraction

### The Problem with Raw Strokes

A person writing the letter `x` might produce 200 raw coordinate points per stroke (the
device samples at high frequency). Most of these points are redundant — they just describe
a smooth curve that could be approximated with far fewer points. Using all 200 points
would make the LSTM very slow and introduce noise.

### Solution: Ramer-Douglas-Peucker (RDP) Algorithm

RDP is a classic algorithm for reducing the number of points in a curve while preserving
its shape. The algorithm works recursively:

1. Draw a straight line between the first and last point of the stroke
2. Find the point farthest from this line
3. If this maximum distance > epsilon (threshold), split at that point and recurse
4. If distance ≤ epsilon, discard all intermediate points

**Parameter used: epsilon = 2.0 pixels**

This reduces a 200-point stroke to perhaps 10-20 key points while preserving corners,
curves, and directional changes — exactly the features that distinguish one symbol from
another.

### 4 Features Per Point

After RDP sampling, for each consecutive pair of points (pᵢ, pᵢ₊₁), we compute:

| Feature      | Formula                        | Why                                  |
|--------------|-------------------------------|--------------------------------------|
| sin(angle)   | sin(atan2(dy, dx))            | Direction of pen movement            |
| cos(angle)   | cos(atan2(dy, dx))            | Direction (sin+cos encodes full angle)|
| step_length  | hypot(dx,dy) / scale          | Normalised distance moved            |
| pen_up       | 1.0 if last point of stroke   | Marks stroke boundaries              |

**Why sin and cos instead of the angle directly?**
An angle of 0° and 360° are the same direction, but numerically very different. Using
sin+cos maps the angle to a continuous 2D representation — the neural network can learn
smooth transitions between directions.

**Why normalize step_length?**
Different writers write at different scales. A small writer and a large writer both produce
the same symbol shape, but with different absolute distances. Dividing by the bounding box
scale makes the features writer-independent.

---

## STEP 2: BiLSTM Symbol Encoder

### Why LSTM?

A stroke is a **sequence** — the order of points matters fundamentally. The first half of
writing `2` versus `5` might look similar; it is the temporal continuation that
distinguishes them. Standard fully-connected networks cannot handle variable-length
sequences. LSTMs (Long Short-Term Memory networks) are specifically designed for sequences
— they maintain a hidden state that accumulates information as they process each point.

### Why Bidirectional?

A standard LSTM reads the sequence left-to-right (start of stroke to end). But for
handwriting, information flows in both directions — the end of a stroke tells you about
the beginning (e.g., whether the stroke closed into a loop). A **Bidirectional LSTM**
runs two LSTMs: one forward (start→end) and one backward (end→start), then concatenates
their final hidden states.

### Architecture

```
Input: (1, N_points, 4)      — batch=1, sequence of 4-feature vectors
    ↓
BiLSTM Layer 1  (4 → 128, bidirectional)
    ↓
BiLSTM Layer 2  (128 → 128, bidirectional)
    ↓
BiLSTM Layer 3  (128 → 128, bidirectional)
    ↓
Final hidden states: forward[-1] + backward[-1]  → concat → 128-dim
```

**Why 3 layers?** Multiple layers allow the network to learn hierarchical features — lower
layers capture local stroke patterns (individual curves, corners), higher layers capture
global symbol structure (overall shape of `\sum` vs `\int`).

### Symbol Identity One-Hot Encoding

The BiLSTM output alone tells us about the STROKE SHAPE. But the model also needs to know
WHAT SYMBOL it is dealing with explicitly. For example:

- The symbol `\sum` almost always has `Above` and `Below` relations (for limits)
- The symbol `\sqrt` almost always has `Inside` (for the radicand)
- Regular letters and digits almost never have `Inside` relations

We encode this prior knowledge by appending a **one-hot vector** of size ~120 (the symbol
vocabulary) to the 128-dim stroke embedding. This gives the final node representation:

```
node_embedding = [stroke_embedding (128-dim)] + [symbol_one_hot (~120-dim)]
               = 248-dim vector
```

This explicit identity makes the model aware of the semantic meaning of each symbol, not
just its visual shape.

---

## STEP 3: Spatial Pair Feature Construction

For every ordered pair of symbols (sᵢ → sⱼ), we compute a geometric feature vector
that captures the spatial relationship between their bounding boxes.

### Original 14 Features (train5)

 | #  | Feature        | Formula                              | Captures                      |
|----|---------------|--------------------------------------|-------------------------------|
| 0  | dx            | (cx_j - cx_i) / global_width        | Normalized horizontal offset  |
| 1  | dy            | (cy_j - cy_i) / global_height       | Normalized vertical offset    |
| 2  | dist          | √(dx² + dy²)                        | Overall proximity             |
| 3  | sin(angle)    | sin(atan2(Δy, Δx))                  | Direction of j from i         |
| 4  | cos(angle)    | cos(atan2(Δy, Δx))                  | Direction (full encoding)     |
| 5  | w_ratio       | w_j / w_i                           | Width ratio                   |
| 6  | h_ratio       | h_j / h_i                           | Height ratio                  |
| 7  | area_ratio    | area_j / area_i                     | Size ratio                    |
| 8  | x_overlap     | x_overlap / min_width               | Horizontal bounding box overlap|
| 9  | y_overlap     | y_overlap / min_height              | Vertical bounding box overlap |
| 10 | area_oi       | overlap_area / area_i               | Overlap fraction (from i)     |
| 11 | area_oj       | overlap_area / area_j               | Overlap fraction (from j)     |
| 12 | dx/wi         | (cx_j - cx_i) / w_i                 | dx in units of i's width      |
| 13 | dy/hi         | (cy_j - cy_i) / h_i                 | dy in units of i's height     |

### Why These Features Are Not Enough (Evidence from Diagnostics)

Our diagnostic script measured the actual feature distributions per class:

```
Class       dy (mean ± std)
Sup         -0.490 ± 0.269    (j is above i → negative dy)
Sub         +0.392 ± 0.293    (j is below i → positive dy)
Above       -0.347 ± 0.301    (j is above i)
Below       +0.381 ± 0.307    (j is below i)
```

**The problem:** `Above` (mean dy = -0.347) and `Sup` (mean dy = -0.490) both have
negative dy. `Sub` (mean dy = +0.392) and `Below` (mean dy = +0.381) both have positive
dy. The distributions overlap significantly (std ≈ 0.30 for all).

The confusion matrix confirmed: **19.2% of Above samples were predicted as Below** — the
model was failing precisely because these features don't cleanly separate the vertical
relations.

### New 4 Features Added (train6, total = 18)

| #  | Feature        | Formula                              | Why Added                     |
|----|---------------|--------------------------------------|-------------------------------|
| 14 | sign_dy       | sign(cy_j - cy_i)                   | Explicit +1/-1 direction flag |
| 15 | bbox_below    | (ymin_j - ymax_i) / h_i             | Positive = j is FULLY below i |
| 16 | bbox_above    | (ymin_i - ymax_j) / h_i             | Positive = j is FULLY above i |
| 17 | log_size_r    | log(area_j / area_i)                | Log-scale size difference     |

**Why bbox_below and bbox_above?**

The original `dy` measures center-to-center distance. But `Above`/`Below` (as in limits
of `∑`) involve symbols that are fully outside the base symbol's bounding box. `Sub`/`Sup`
involve symbols that are partially overlapping in the vertical direction.

```
                    Case: Below (limit under ∑)
    ┌─────┐
    │  ∑  │  ← sᵢ bounding box (ymin_i to ymax_i)
    └─────┘
              gap
    ┌─────┐
    │  k=1│  ← sⱼ bounding box (ymin_j to ymax_j)
    └─────┘
    bbox_below = (ymin_j - ymax_i) / h_i  → POSITIVE

                    Case: Sub (subscript)
    ┌─────┐
    │  x  │  ← sᵢ
    └──┬──┘
       │ ← partial vertical overlap
    ┌──┴──┐
    │  i  │  ← sⱼ (subscript, partially overlaps)
    └─────┘
    bbox_below = (ymin_j - ymax_i) / h_i  → NEGATIVE (overlap)
```

This single new feature directly discriminates `Below` (positive) from `Sub` (negative).

**Why log_size_ratio instead of plain area_ratio?**

`Sub` and `Sup` symbols are always smaller than their base symbol. `Above` and `Below`
(limits of `∑`, `∫`) can be any size. The plain `area_ratio` has enormous variance
(std = 100+ for Right/NoRel pairs). Taking log compresses the scale and makes the size
difference a clean signal:
- `log(area_j / area_i) < 0` → j is smaller (typical for Sub/Sup)
- `log(area_j / area_i) ≈ 0` → similar size
- `log(area_j / area_i) > 0` → j is larger

---

## STEP 4: EGAT Relation Classifier

### Why Graph Attention Networks?

Mathematical expressions are naturally graphs: symbols are nodes, relations are edges.
A Graph Neural Network (GNN) can propagate information across the graph — when classifying
the relation between `x` and `2` in `x²`, it helps to know that `x` also has a `Right`
relation to `+`, providing context about the overall expression structure.

Standard GNNs treat all neighboring edges equally. In a mathematical expression, not all
connections are equally informative. The relation between `\sum` and its limits is very
different from the relation between two adjacent digits. **Edge-Gated Attention** (EGAT)
allows the model to learn how much attention to pay to each edge based on both the node
features and the edge features themselves.

### EGAT Layer (detailed)

```
For each edge (src → dst):

1. Project node features:
   Wh = Linear(node_features)                    → hidden-dim

2. Compute attention score:
   cat = concat(Wh[src], Wh[dst])               → 2×hidden-dim
   e   = LeakyReLU(W_attn(cat) + W_edge(edge_feats))
   
   Note: W_edge(edge_feats) adds the 18-dim spatial features
   directly into the attention score — this is what makes it
   EDGE-GATED (the edge features gate the attention)

3. Normalize attention (softmax over all incoming edges to dst):
   alpha = softmax(e)                            → per head

4. Aggregate:
   new_h[dst] = sum over all src: alpha × Wh[src]

5. Output with residual + LayerNorm:
   h_new = LayerNorm(ELU(Linear(aggregated)) + h)
```

**Multi-head attention (4 heads):** Each head learns a different aspect of the
relationship. One head might focus on proximity, another on size ratios, another on
vertical position. The outputs are concatenated and projected.

### Edge Classifier

After 2 EGAT layers of message passing, for each edge (sᵢ → sⱼ):

```
edge_input = concat(h[sᵢ], h[sⱼ], edge_feats_18dim)   → 128+128+18 = 274-dim
    ↓
Linear(274 → 128) + ELU + Dropout
    ↓
Linear(128 → 64) + ELU
    ↓
Linear(64 → 7)
    ↓
7 logits → predicted relation class
```

The edge features are injected again at the classification head — this double use (once
in attention, once in classification) ensures spatial geometry is always considered.

---

# CHAPTER 5 — TRAINING STRATEGY

## 5.1 Joint Training (BiLSTM + EGAT together)

A key design choice is training both models simultaneously. The BiLSTM and EGAT are
optimized together using a single loss signal.

**Why joint training?**
If we trained BiLSTM first (to produce embeddings) and then EGAT separately, the BiLSTM
embeddings would be optimized for symbol recognition, not for the relation classification
task. Joint training forces the BiLSTM to learn embeddings that are specifically useful
for distinguishing relations — for example, encoding bounding box information implicitly
through stroke features.

**Differential learning rates:**
- BiLSTM: `lr × 0.1` (slower — fine-tune, don't overwrite learned stroke patterns)
- EGAT: `lr × 1.0` (full rate — learn relation classification from scratch)

## 5.2 Class Imbalance Handling

### Problem (from diagnostic data):
- Right: 46,147 samples → weight 0.242
- Above: 763 samples → weight 14.643 (60.5x imbalance)
- Standard weighted CrossEntropy is not aggressive enough for 60x imbalance

### Solution in train6: Focal Loss

**Standard CrossEntropy:** `-log(p_correct)`
- Easy examples (p_correct = 0.99) still contribute loss: `-log(0.99) = 0.01`
- Model spends most gradient budget on easy majority examples

**Focal Loss:** `-(1-p_correct)^γ × log(p_correct)`
- Easy example (p = 0.99): `-(0.01)^2 × log(0.99) ≈ 0.0001` → nearly zero
- Hard example (p = 0.40): `-(0.60)^2 × log(0.40) ≈ 0.22` → significant

With `γ=2`, hard and rare examples dominate the gradient. Combined with class weights,
the model is forced to learn the `Above` and `Inside` relations properly.

### Label Smoothing (eps=0.05)

Instead of training the model to predict probability 1.0 for the correct class, we train
it toward `1 - eps` (0.95), distributing `eps` across all other classes. This prevents
the model from becoming overconfident on easy majority examples, leaving capacity for
rare classes.

## 5.3 Validation Split and Early Stopping (train6 fix)

### Problem with train5:
The model was saved based on **training accuracy** (92.41% at epoch 50). This means:
- We don't know if the model was overfitting after epoch 30
- The saved checkpoint might not be the best-generalizing model

### Solution in train6:
- **90/10 split**: 7,573 train expressions, 842 validation expressions (seed=42)
- **Verified**: 0 data leakage (no expression appears in both splits)
- **Verified**: Class distribution matches (max drift 1.1%)
- **Save criterion**: Best **validation accuracy**, not train accuracy
- **Early stopping**: If val accuracy doesn't improve for 10 consecutive epochs, stop

This ensures we save the model at the point it generalizes best to unseen data.

## 5.4 Optimizer and Scheduler

- **Adam optimizer**: Adaptive learning rate, standard for deep learning
- **Weight decay 1e-4**: L2 regularization to prevent large weights
- **StepLR scheduler**: Halve learning rate every 10 epochs
  - Epoch 1-10: lr = 1e-3 (full)
  - Epoch 11-20: lr = 5e-4
  - Epoch 21-30: lr = 2.5e-4
  - ...

The scheduler allows aggressive learning early and fine-grained refinement later.

---

# CHAPTER 6 — INFERENCE AND TREE DECODING

## 6.1 The Tree Conflict Problem

After training, the model predicts a relation for every ordered pair (sᵢ → sⱼ).
For N symbols, this is N×(N-1) predictions. However, mathematical expressions have tree
structure — a symbol can only be the "Right" successor of one other symbol. The raw model
output violates this constraint frequently.

**Evidence from diagnostic script (diagnose.py):**
- 95.7% of test expressions had at least one conflict
- 7,207 Right conflicts (same symbol predicted as Right-successor of multiple symbols)
- 1,310 Sup conflicts
- 482 Above conflicts

This means in almost every expression, the raw model output is structurally inconsistent.

## 6.2 Constrained Decoding (Fix 3, train6)

The solution is a post-processing step that resolves conflicts while preserving the
highest-confidence predictions:

```
Algorithm: Constrained Decoding

For each expression:
  1. Compute softmax probabilities for all edges         → (E × 7)
  2. Get raw predictions (argmax per edge)               → (E,)
  3. For each source node sᵢ:
       For each non-NoRel relation type r:
           Find all edges (sᵢ → any sⱼ) predicted as r
           If more than one such edge exists:
               Keep only the edge with highest probability for class r
               Set all others to NoRel
  4. Use resolved predictions for output reconstruction
```

**Why keep highest-probability and not just the first?**
The model's confidence (softmax probability) reflects how certain it is. The most
confident prediction is most likely correct. Ties in low-confidence regions get resolved
to NoRel, which is the safest default.

## 6.3 Sequential Chain Reconstruction

The final output format is: `sym₀ rel₀₁ sym₁ rel₁₂ sym₂ ...`

For each consecutive pair (k → k+1), we look up the resolved prediction for edge
(sₖ → sₖ₊₁) in the edge index. Since all N×(N-1) pairs are in the edge index (confirmed
by diagnostic — 100% coverage, 0 fallback), this lookup always succeeds.

---

# CHAPTER 7 — RESULTS AND ANALYSIS

## 7.1 train5 Results (Baseline)

```
Training:  50 epochs, best at epoch 50, train accuracy = 92.41%
Test accuracy: 90.88%
```

| Class  | Precision | Recall | F1     | Support |
|--------|-----------|--------|--------|---------|
| Right  | 0.9448    | 0.9337 | 0.9392 | 6,596   |
| NoRel  | 0.8498    | 0.8682 | 0.8589 | 2,573   |
| Sup    | 0.8911    | 0.9127 | 0.9018 | 825     |
| Sub    | 0.8827    | 0.7638 | 0.8190 | 542     |
| Above  | 0.5810    | 0.7821 | 0.6667 | 78      |
| Below  | 0.8541    | 0.9302 | 0.8905 | 516     |
| Inside | 0.9710    | 0.9757 | 0.9734 | 206     |

## 7.2 Detailed Analysis of Weak Points

### Above (F1 = 0.667) — worst class
- **Precision = 0.581**: Model predicts Above when it is actually Below (false positives)
- **Recall = 0.782**: Of real Above cases, 21.8% missed (predicted as Below or NoRel)
- **Root cause**: Model cannot distinguish Above (limit above ∑) from Below (limit below ∑)
  because the 14-dim features don't capture whether the bounding boxes are fully separated

### Sub (F1 = 0.819) — second weakest
- **Recall = 0.764**: 23.6% of subscripts missed
- **Worst confusion**: 12.7% of Sub predicted as Right
- **Root cause**: When a subscript is placed nearly horizontally (e.g., `x_1` where `1`
  is only slightly below `x`), the model defaults to Right
- **New feature fix**: `sign_dy` provides explicit vertical direction

## 7.3 What We Expect from train6

Based on the diagnostic evidence and the targeted fixes:

| Class  | Expected change       | Reason                                    |
|--------|-----------------------|-------------------------------------------|
| Above  | F1 ↑ significantly    | bbox_above/bbox_below directly separate   |
| Sub    | Recall ↑              | sign_dy + log_size_ratio discriminate     |
| Below  | F1 stable or slight ↑ | bbox_below feature confirms full-below    |
| Right  | Slight improvement    | Tree decoding removes false conflicts     |
| NoRel  | Improvement           | Conflict resolution reassigns to NoRel    |
| Inside | Stable (already 0.97) | Already very strong                       |

---

# CHAPTER 8 — WHY EACH DESIGN CHOICE

## 8.1 Why InkML instead of images?

Online handwriting (InkML) preserves **temporal information** — the order and direction
of pen strokes. This is information that a scanned image simply does not have. The
direction you draw a `2` (starting from the top curve) carries information a static image
cannot capture. Online HME recognition consistently outperforms image-based approaches
because of this richer input representation.

## 8.2 Why BiLSTM instead of CNN?

A CNN applied to pen strokes would require converting them to images first (losing
temporal information) or treating them as fixed-size vectors (requiring padding/truncation).
BiLSTM natively handles variable-length sequences and captures the sequential nature of
stroke generation — which is exactly how the human brain produces handwriting.

## 8.3 Why EGAT instead of plain MLP?

A plain MLP would classify each pair independently: `f(node_i, node_j, edge_ij) → class`.
This ignores the global expression context. EGAT propagates information across the graph:
when classifying the relation of `x → 2`, the model also sees that `2` has no other
outgoing relations (typical of a superscript), which reinforces the Sup prediction.

## 8.4 Why one-hot symbol identity?

The stroke BiLSTM learns visual patterns. But `\sum` and `S` can look similar as raw
strokes. Adding the known symbol label as one-hot tells the model "regardless of what the
stroke looks like, this IS a `\sum` symbol — treat it accordingly." It also allows the
model to learn symbol-specific relation priors (e.g., `\sqrt` almost always has Inside).

## 8.5 Why Focal Loss over weighted CrossEntropy?

Weighted CrossEntropy scales the loss of each class but still gives the model gradient
signal from easy examples. With `Right` at 46,147 samples and `Above` at 763, even with
weighting, the gradient is dominated by easy `Right` predictions. Focal Loss dynamically
reduces the contribution of easy examples at training time — making hard/rare examples
matter more per batch, regardless of their frequency.

---

# CHAPTER 9 — SUMMARY OF VERSIONS

| Version    | Key changes                        | Test Acc   |
|------------|-----------------------------------|------------|
| train5.py  | Baseline: BiLSTM+EGAT, 14-dim,    | 90.88%     |
|            | weighted CE, no val split          |            |
| train6.py  | +18-dim features (4 new vertical) | (running)  |
|            | +Focal Loss (γ=2) + smoothing     |            |
|            | +Val split + early stopping       |            |
|            | +Constrained tree decoding        |            |

---

# GLOSSARY

| Term         | Meaning                                                        |
|--------------|----------------------------------------------------------------|
| InkML        | XML format for storing pen stroke data (W3C standard)         |
| Online HWR   | Handwriting recognition using temporal stroke data            |
| Offline HWR  | Handwriting recognition from static images                    |
| CROHME       | Competition on Recognition of Online Handwritten Math Expr.   |
| BiLSTM       | Bidirectional Long Short-Term Memory (recurrent neural network)|
| EGAT         | Edge-Gated Attention Network (graph neural network variant)   |
| RDP          | Ramer-Douglas-Peucker stroke simplification algorithm         |
| Focal Loss   | Loss function that down-weights easy examples dynamically     |
| One-hot      | Binary vector with a single 1 at the class index             |
| Val split    | Held-out subset of training data for unbiased evaluation      |
| Early stop   | Stop training when validation performance stops improving     |
| Tree decoding| Post-processing to enforce structural consistency in output   |
| F1 score     | Harmonic mean of precision and recall (0 to 1)               |
| Macro avg    | Average F1 across classes (treats all classes equally)        |
| Weighted avg | Average F1 weighted by class support (frequency)             |

---

*Document generated for project:*
*E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\relationmodel*
*Model: crohme_egat_train6.py | Dataset: CROHME 2019*
