"""
diagnose.py
===========
Diagnostic script — runs BEFORE making any changes to crohme_egat_train5.py.

Checks:
  [A] Confusion matrix — what each class is predicted as
  [B] Spatial feature distribution per class — are 14 features separating rare classes?
  [C] Class weight values — is weighting aggressive enough for Above (78 samples)?
  [D] Validation split check — class balance if we split train 90/10
  [E] Tree conflict check — how many expressions have conflicting edges?
  [F] NoRel fallback count — how often does k->k+1 edge lookup silently fail?

Usage:
    python diagnose.py
"""

import os, sys, random, math
import numpy as np
from collections import defaultdict, Counter
from tqdm import tqdm

import torch
import torch.nn as nn

# ── import everything from train5 so we don't duplicate ──────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from crohme_egat_train5 import (
    StrokeBiLSTM, EGATRelationClassifier,
    build_dataset, compute_class_weights,
    spatial_pair_feature,
    ALL_RELATIONS, REL2IDX, IDX2REL, VOCAB_SIZE,
    TRAIN_INKML_DIR, TRAIN_LABEL, TEST_INKML_DIR, TEST_LABEL,
    MODEL_PATH,
)

# ─────────────────────────────────────────────────────────────────────────────
SEP = "─" * 70

def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

def load_models(device):
    ckpt = torch.load(MODEL_PATH, map_location=device)
    lstm = StrokeBiLSTM(4, 64, 3, 0.3).to(device)
    node_dim = 128 + VOCAB_SIZE
    egat = EGATRelationClassifier(node_dim, 14, 128, 4, 2, 7, 0.3).to(device)
    lstm.load_state_dict(ckpt["lstm_state"])
    egat.load_state_dict(ckpt["egat_state"])
    lstm.eval(); egat.eval()
    print(f"  Loaded checkpoint: epoch={ckpt['epoch']}  train_acc={ckpt['acc']:.2f}%")
    return lstm, egat


# ─────────────────────────────────────────────────────────────────────────────
# [A] CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────

def check_confusion_matrix(test_data, egat, device):
    section("[A] Confusion Matrix — what each class is predicted as")

    n = len(ALL_RELATIONS)
    mat = np.zeros((n, n), dtype=int)   # mat[true][pred]

    with torch.no_grad():
        for s in test_data:
            logits = egat(s["node_feats"], s["edge_index"], s["edge_feats"])
            preds  = logits.argmax(-1).cpu().tolist()
            trues  = s["labels"].cpu().tolist()
            for t, p in zip(trues, preds):
                if t >= 0:
                    mat[t][p] += 1

    # header
    col_w = 8
    header = f"{'True\\Pred':<10}" + "".join(f"{r:>{col_w}}" for r in ALL_RELATIONS)
    print(header)
    print("-" * len(header))
    for i, rel in enumerate(ALL_RELATIONS):
        row_total = mat[i].sum()
        row_str   = f"{rel:<10}" + "".join(f"{mat[i][j]:>{col_w}}" for j in range(n))
        recall    = mat[i][i] / (row_total + 1e-9) * 100
        print(f"{row_str}   | recall={recall:.1f}%  support={row_total}")

    # highlight worst confusions per class
    print("\n  Worst confusion pairs (true → predicted_as: count):")
    for i, rel in enumerate(ALL_RELATIONS):
        row = mat[i].copy(); row[i] = 0   # exclude correct
        worst_j = row.argmax()
        if row[worst_j] > 0:
            print(f"    {rel:8s} → {ALL_RELATIONS[worst_j]:8s} : {row[worst_j]:5d}"
                  f"  ({row[worst_j]/mat[i].sum()*100:.1f}% of {rel})")

    return mat


# ─────────────────────────────────────────────────────────────────────────────
# [B] SPATIAL FEATURE DISTRIBUTION PER CLASS
# ─────────────────────────────────────────────────────────────────────────────

FEAT_NAMES = [
    "dx", "dy", "dist", "sin_ang", "cos_ang",
    "w_ratio", "h_ratio", "area_ratio",
    "x_overlap", "y_overlap", "area_overlap_i", "area_overlap_j",
    "dx/wi", "dy/hi",
]

def check_spatial_features(test_data):
    section("[B] Spatial Feature Distribution per Class (mean ± std)")

    # collect edge features by true label
    feats_by_class = defaultdict(list)
    for s in test_data:
        ef     = s["edge_feats"].cpu().numpy()   # (E, 14)
        labels = s["labels"].cpu().tolist()
        for idx, lbl in enumerate(labels):
            if lbl >= 0:
                feats_by_class[lbl].append(ef[idx])

    # for vertical-relation diagnostics focus on: dy, h_ratio, area_ratio, dy/hi
    focus_feats = [1, 6, 7, 13]   # indices: dy, h_ratio, area_ratio, dy/hi
    focus_names = [FEAT_NAMES[i] for i in focus_feats]

    print(f"\n  Focus features (most relevant for Sub/Sup/Above/Below): {focus_names}")
    print(f"\n  {'Class':<10}" + "".join(f"  {n:>12}" for n in focus_names))
    print("  " + "-" * (10 + 14*len(focus_feats)))

    for cls_idx, rel in enumerate(ALL_RELATIONS):
        if cls_idx not in feats_by_class:
            print(f"  {rel:<10}  (no samples)")
            continue
        arr  = np.array(feats_by_class[cls_idx])   # (N, 14)
        vals = []
        for fi in focus_feats:
            m  = arr[:, fi].mean()
            sd = arr[:, fi].std()
            vals.append(f"{m:+.3f}±{sd:.3f}")
        print(f"  {rel:<10}" + "".join(f"  {v:>12}" for v in vals))

    # separability check: Above vs Below vs Sub vs Sup using dy
    print("\n  Separability check — dy (normalised vertical offset):")
    for cls_idx in [2, 3, 4, 5]:   # Sup, Sub, Above, Below
        rel = ALL_RELATIONS[cls_idx]
        if cls_idx not in feats_by_class:
            continue
        arr = np.array(feats_by_class[cls_idx])
        dy  = arr[:, 1]
        print(f"    {rel:<8}: dy  min={dy.min():+.3f}  mean={dy.mean():+.3f}"
              f"  max={dy.max():+.3f}  >0: {(dy>0).mean()*100:.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# [C] CLASS WEIGHT CHECK
# ─────────────────────────────────────────────────────────────────────────────

def check_class_weights(train_data, device):
    section("[C] Class Weight Check — current weighting vs focal loss expectation")

    counts = np.zeros(len(ALL_RELATIONS))
    for s in train_data:
        for lbl in s["labels"].cpu().numpy():
            if lbl >= 0:
                counts[lbl] += 1
    total   = counts.sum()
    weights = total / (len(ALL_RELATIONS) * (counts + 1e-6))

    print(f"\n  {'Class':<10} {'Count':>8} {'Weight':>10}  {'Imbalance ratio':>16}")
    max_count = counts.max()
    for i, rel in enumerate(ALL_RELATIONS):
        ratio = max_count / (counts[i] + 1e-6)
        flag  = "  ← heavily underweighted" if ratio > 20 else ""
        print(f"  {rel:<10} {int(counts[i]):>8} {weights[i]:>10.3f}  {ratio:>14.1f}x{flag}")

    print(f"\n  Total labelled pairs in train: {int(total):,}")
    print(f"\n  Focal loss (gamma=2) would down-weight easy majority examples")
    print(f"  and let gradient focus on hard rare classes like Above ({int(counts[4])} samples)")


# ─────────────────────────────────────────────────────────────────────────────
# [D] VALIDATION SPLIT CHECK
# ─────────────────────────────────────────────────────────────────────────────

def check_val_split(train_data):
    section("[D] Validation Split Check — 90/10 stratified by expression")

    random.seed(42)
    indices   = list(range(len(train_data)))
    random.shuffle(indices)
    split     = int(0.9 * len(indices))
    tr_idx    = set(indices[:split])
    val_idx   = set(indices[split:])

    # class distribution in each split
    tr_counts  = np.zeros(len(ALL_RELATIONS))
    val_counts = np.zeros(len(ALL_RELATIONS))

    for i in tr_idx:
        for lbl in train_data[i]["labels"].cpu().numpy():
            if lbl >= 0: tr_counts[lbl] += 1

    for i in val_idx:
        for lbl in train_data[i]["labels"].cpu().numpy():
            if lbl >= 0: val_counts[lbl] += 1

    print(f"\n  Train split : {len(tr_idx):,} expressions  |  Val split: {len(val_idx):,} expressions")

    # overlap check (should be 0)
    overlap = tr_idx & val_idx
    print(f"  Data leakage (overlap): {len(overlap)} expressions  {'✓ NONE' if not overlap else '✗ LEAK!'}")

    print(f"\n  {'Class':<10} {'Train':>8} {'Val':>8}  {'Val%':>8}  {'Expected%':>10}")
    for i, rel in enumerate(ALL_RELATIONS):
        tr_pct  = tr_counts[i] / (tr_counts.sum() + 1e-9) * 100
        val_pct = val_counts[i] / (val_counts.sum() + 1e-9) * 100
        diff    = abs(tr_pct - val_pct)
        flag    = "  ← skewed" if diff > 1.5 else ""
        print(f"  {rel:<10} {int(tr_counts[i]):>8} {int(val_counts[i]):>8}  "
              f"{val_pct:>7.2f}%  {tr_pct:>9.2f}%{flag}")


# ─────────────────────────────────────────────────────────────────────────────
# [E] TREE CONFLICT CHECK
# ─────────────────────────────────────────────────────────────────────────────

def check_tree_conflicts(test_data, egat, device):
    section("[E] Tree Conflict Check — expressions with contradictory edge predictions")

    conflict_counts  = Counter()   # relation → count of conflicts
    total_exprs      = 0
    exprs_with_conflict = 0

    with torch.no_grad():
        for s in test_data:
            logits    = egat(s["node_feats"], s["edge_index"], s["edge_feats"])
            preds     = logits.argmax(-1).cpu().tolist()
            ei        = s["edge_index"].cpu().tolist()   # [[src...],[dst...]]
            N         = s["node_feats"].shape[0]
            total_exprs += 1

            # for each source node, collect predicted outgoing relations
            outgoing  = defaultdict(list)   # src → [(rel, dst), ...]
            for edge_idx, (src, dst) in enumerate(zip(ei[0], ei[1])):
                rel = IDX2REL[preds[edge_idx]]
                outgoing[src].append((rel, dst))

            # conflict = same src has same non-NoRel relation to multiple dst
            has_conflict = False
            for src, edges in outgoing.items():
                rel_counter = Counter(r for r, _ in edges)
                for rel, cnt in rel_counter.items():
                    if rel != "NoRel" and cnt > 1:
                        conflict_counts[rel] += 1
                        has_conflict = True

            if has_conflict:
                exprs_with_conflict += 1

    print(f"\n  Total test expressions : {total_exprs}")
    print(f"  Expressions with ≥1 conflict: {exprs_with_conflict} "
          f"({exprs_with_conflict/total_exprs*100:.1f}%)")
    print(f"\n  Conflicts by relation type (same src → multiple dst with same rel):")
    for rel in ALL_RELATIONS:
        c = conflict_counts.get(rel, 0)
        if c > 0:
            print(f"    {rel:<10}: {c:5d} conflicts")

    if not conflict_counts:
        print("    ✓ No conflicts found")


# ─────────────────────────────────────────────────────────────────────────────
# [F] NoRel FALLBACK COUNT
# ─────────────────────────────────────────────────────────────────────────────

def check_norel_fallback(test_data, egat, device):
    section("[F] NoRel Fallback — how often does k→k+1 edge lookup fail?")

    total_pairs   = 0
    found_pairs   = 0
    fallback_used = 0

    with torch.no_grad():
        for s in test_data:
            logits    = egat(s["node_feats"], s["edge_index"], s["edge_feats"])
            preds     = logits.argmax(-1).cpu().tolist()
            ei        = s["edge_index"].cpu()
            N         = s["node_feats"].shape[0]

            for k in range(N - 1):
                total_pairs += 1
                matches = ((ei[0] == k) & (ei[1] == k+1)).nonzero(as_tuple=False)
                if len(matches) > 0:
                    found_pairs += 1
                else:
                    fallback_used += 1

    print(f"\n  Total sequential pairs (k→k+1) across all test expressions: {total_pairs:,}")
    print(f"  Edge found in edge_index : {found_pairs:,}  ({found_pairs/total_pairs*100:.1f}%)")
    print(f"  Fallback to NoRel used   : {fallback_used:,}  ({fallback_used/total_pairs*100:.1f}%)")

    if fallback_used > 0:
        print(f"\n  ✗ {fallback_used} predictions silently defaulted to NoRel")
        print(f"    These are real prediction errors hidden in output")
    else:
        print(f"\n  ✓ All k→k+1 edges present — no silent fallback")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # load model
    section("Loading model")
    lstm, egat = load_models(device)

    # build test dataset
    section("Building test dataset (for checks A, B, E, F)")
    test_data = build_dataset(TEST_INKML_DIR, TEST_LABEL, lstm, device, "Test")

    # build train dataset (for checks C, D)
    section("Building train dataset (for checks C, D)")
    train_data = build_dataset(TRAIN_INKML_DIR, TRAIN_LABEL, lstm, device, "Train")

    # run all checks
    check_confusion_matrix(test_data, egat, device)
    check_spatial_features(test_data)
    check_class_weights(train_data, device)
    check_val_split(train_data)
    check_tree_conflicts(test_data, egat, device)
    check_norel_fallback(test_data, egat, device)

    print(f"\n{SEP}")
    print("  Diagnostics complete.")
    print(SEP)


if __name__ == "__main__":
    main()
