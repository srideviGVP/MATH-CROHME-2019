"""
crohme_gnn.py
=============
Graph Attention Network (GAT) for spatial relation prediction
on CROHME 2019 dataset.

Relations (7 classes):
    Right, NoRel, Sup, Above, Below, Sub, Inside

Pipeline:
    1. Parse InkML → extract symbol bounding boxes + stroke features
    2. Build symbol-pair features for every pair in an expression
    3. Train GAT classifier on train split
    4. Predict relations on test split
    5. Save predictions to predictions.txt

Install:
    pip install torch torch-geometric scikit-learn numpy lxml tqdm

Usage:
    # Train + evaluate
    python crohme_gnn.py --mode train

    # Predict on test set
    python crohme_gnn.py --mode predict --test_inkml E:/path/to/test --test_label E:/path/to/test.txt

    # Train then predict
    python crohme_gnn.py --mode both
"""

import os
import argparse
import math
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  ← edit these
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
TRAIN_LABEL_FILE= r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_train.txt"
TEST_INKML_DIR  = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\test"
TEST_LABEL_FILE = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_test.txt"
MODEL_PATH      = "crohme_gat.pth"
PRED_OUTPUT     = "predictions.txt"

# ─────────────────────────────────────────────────────────────────────────────
# ALL 7 RELATIONS
# ─────────────────────────────────────────────────────────────────────────────
ALL_RELATIONS = ["Right", "NoRel", "Sup", "Sub", "Above", "Below", "Inside"]
REL2IDX = {r: i for i, r in enumerate(ALL_RELATIONS)}
IDX2REL = {i: r for r, i in REL2IDX.items()}

NS = {"ink": "http://www.w3.org/2003/InkML"}

# ─────────────────────────────────────────────────────────────────────────────
# INKML PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_inkml(filepath):
    """
    Robust multi-strategy parser handling two inkml structures:

    Structure A (MfrDB*, formulaire*, TrainData*, KME* files):
        root
          traceGroup [ann=Segmentation]
            traceGroup [ann=symbol_label]
              traceView

    Structure B (200923-*, 200924-*, 110_*, 98_* files):
        root
          traceGroup [ann=symbol_label]   <- direct children, NO Segmentation wrapper
            traceView

    Returns list of symbols:
        [{label, bbox:(xmin,ymin,xmax,ymax), cx, cy, w, h,
          n_strokes, avg_stroke_len, aspect}]
    """
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
    except Exception:
        return []

    # ── collect raw traces by id ──────────────────────────────────
    raw_traces = {}
    for trace in root.findall("ink:trace", NS):
        tid = trace.attrib.get("id", "")
        pts = []
        for tok in (trace.text or "").strip().split(","):
            p = tok.strip().split()
            if len(p) >= 2:
                try: pts.append((int(float(p[0])), int(float(p[1]))))
                except: pass
        if pts:
            raw_traces[tid] = pts

    if not raw_traces:
        return []

    # Wrapper annotation labels that mean "this group contains symbols"
    # All known wrapper annotation labels across CROHME datasets
    # These are container groups whose CHILDREN are the actual symbols
    WRAPPER_LABELS = {
        "Segmentation",    # MfrDB*, formulaire*, TrainData*, KME*, 200923-* files
        "Connected Strk",  # 18_em_*, 5_em_* and similar files (valid set)
        "From ITF",        # some train files
        "by hand",         # rare train files
        "By Hand",
        "segmentation", "connected strk", "from itf",  # lowercase variants
    }

    # ── Strategy A: known wrapper → children are symbols ──────────
    # Handles: MfrDB*(Segmentation), 200923-*(Segmentation),
    #          5_em_*(From ITF) and similar
    # Structure: root > traceGroup[wrapper] > traceGroup[symbol]
    sym_groups = []
    for tg in root.findall("ink:traceGroup", NS):
        ann   = tg.find("ink:annotation", NS)
        label = (ann.text or "").strip() if ann is not None else ""
        if label in WRAPPER_LABELS:
            children = tg.findall("ink:traceGroup", NS)
            if children:
                sym_groups = children
                break

    # ── Strategy B: direct root children with traceViews ──────────
    # Structure: root > traceGroup[symbol] (no wrapper at all)
    if not sym_groups:
        for tg in root.findall("ink:traceGroup", NS):
            ann   = tg.find("ink:annotation", NS)
            label = (ann.text or "").strip() if ann is not None else ""
            tvs   = tg.findall("ink:traceView", NS)
            if tvs and label not in WRAPPER_LABELS:
                sym_groups.append(tg)

    # ── Strategy C: deep search fallback ──────────────────────────
    if not sym_groups:
        for tg in root.findall(".//ink:traceGroup", NS):
            ann   = tg.find("ink:annotation", NS)
            label = (ann.text or "").strip() if ann is not None else ""
            tvs   = tg.findall("ink:traceView", NS)
            if tvs and label not in WRAPPER_LABELS:
                sym_groups.append(tg)

    if not sym_groups:
        return []

    # ── extract symbol features ───────────────────────────────────
    symbols = []
    for sg in sym_groups:
        ann   = sg.find("ink:annotation", NS)
        label = (ann.text or "?").strip() if ann is not None else "?"
        tids  = [tv.attrib.get("traceDataRef","")
                 for tv in sg.findall("ink:traceView", NS)]
        traces= [raw_traces[t] for t in tids if t in raw_traces]
        if not traces:
            continue

        xs = [p[0] for tr in traces for p in tr]
        ys = [p[1] for tr in traces for p in tr]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        w  = max(xmax - xmin, 1)
        h  = max(ymax - ymin, 1)
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2

        n_strokes = len(traces)
        lengths   = [
            sum(math.hypot(tr[i][0]-tr[i-1][0], tr[i][1]-tr[i-1][1])
                for i in range(1, len(tr)))
            for tr in traces
        ]
        avg_len = np.mean(lengths) if lengths else 0.0

        symbols.append({
            "label":          label,
            "bbox":           (xmin, ymin, xmax, ymax),
            "cx": cx, "cy":  cy,
            "w":  w,  "h":   h,
            "n_strokes":      n_strokes,
            "avg_stroke_len": avg_len,
            "aspect":         w / h,
        })

    # Sort symbols left-to-right by cx to match txt token reading order
    symbols.sort(key=lambda s: s["cx"])
    return symbols


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FILE PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_label_file(label_file):
    """Returns dict: stem -> relation_string"""
    mapping = {}
    with open(label_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if "\t" in line:
                path_part, rel_str = line.split("\t", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) < 2: continue
                path_part, rel_str = parts
            stem = os.path.splitext(os.path.basename(path_part.strip()))[0]
            mapping[stem] = rel_str.strip()
    return mapping


def parse_relation_string(rel_str):
    r"""
    Tokenise: sym0 rel01 sym1 rel12 sym2 ...
    Returns:
        syms : list of symbol label strings (N symbols)
        pairs: list of (src_idx, rel, tgt_idx)
    """
    tokens = rel_str.strip().split()
    syms   = tokens[0::2]   # symbol tokens
    rels   = tokens[1::2]   # relation tokens
    pairs  = [(k, rels[k], k+1) for k in range(len(rels))]
    return syms, pairs


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def symbol_feature(sym, global_w, global_h):
    """8-dim normalised node feature vector."""
    return np.array([
        sym["cx"]          / (global_w + 1e-6),
        sym["cy"]          / (global_h + 1e-6),
        sym["w"]           / (global_w + 1e-6),
        sym["h"]           / (global_h + 1e-6),
        sym["aspect"],
        sym["n_strokes"]   / 10.0,
        sym["avg_stroke_len"] / (global_w + 1e-6),
        sym["h"]           / (sym["w"] + 1e-6),   # h/w ratio
    ], dtype=np.float32)


def pair_edge_feature(s, t, global_w, global_h):
    """
    16-dim edge feature for pair (s → t).
    Captures relative position, size ratio, angle, distance.
    """
    dx    = (t["cx"] - s["cx"]) / (global_w + 1e-6)
    dy    = (t["cy"] - s["cy"]) / (global_h + 1e-6)
    dist  = math.hypot(dx, dy)
    angle = math.atan2(dy, dx) / math.pi   # normalised to [-1,1]
    w_rat = t["w"] / (s["w"] + 1e-6)
    h_rat = t["h"] / (s["h"] + 1e-6)

    # overlap / containment
    sx1,sy1,sx2,sy2 = s["bbox"]
    tx1,ty1,tx2,ty2 = t["bbox"]
    ox = max(0, min(sx2,tx2) - max(sx1,tx1))
    oy = max(0, min(sy2,ty2) - max(sy1,ty1))
    overlap_area = ox * oy
    s_area = max((sx2-sx1)*(sy2-sy1), 1)
    t_area = max((tx2-tx1)*(ty2-ty1), 1)
    overlap_s = overlap_area / s_area
    overlap_t = overlap_area / t_area

    return np.array([
        dx, dy, dist, angle,
        w_rat, h_rat,
        s["w"] / (global_w+1e-6), s["h"] / (global_h+1e-6),
        t["w"] / (global_w+1e-6), t["h"] / (global_h+1e-6),
        overlap_s, overlap_t,
        (t["cx"]-s["cx"]) / (s["w"]+1e-6),   # horizontal offset in src widths
        (t["cy"]-s["cy"]) / (s["h"]+1e-6),   # vertical offset in src heights
        t["cx"] / (s["cx"]+1e-6),             # absolute position ratio
        t["cy"] / (s["cy"]+1e-6),
    ], dtype=np.float32)


def build_sample(symbols, pairs):
    """
    Build (X_nodes, edge_index, edge_features, labels) for one expression.
    X_nodes  : [N, 8]
    edge_feat: [E, 16]
    labels   : [E]  int class indices
    """
    if not symbols:
        return None

    xs    = [s["cx"] for s in symbols]
    ys    = [s["cy"] for s in symbols]
    gw    = max(xs) - min(xs) + 1
    gh    = max(ys) - min(ys) + 1

    X     = np.stack([symbol_feature(s, gw, gh) for s in symbols])
    efeat = []
    eidx  = [[], []]
    ylabs = []

    for (si, rel, ti) in pairs:
        if si >= len(symbols) or ti >= len(symbols):
            continue
        rel_clean = rel.strip()
        # normalise capitalisation
        rel_key = rel_clean
        for r in ALL_RELATIONS:
            if r.lower() == rel_clean.lower():
                rel_key = r
                break
        if rel_key not in REL2IDX:
            continue
        efeat.append(pair_edge_feature(symbols[si], symbols[ti], gw, gh))
        eidx[0].append(si)
        eidx[1].append(ti)
        ylabs.append(REL2IDX[rel_key])

    if not efeat:
        return None

    return {
        "X":     torch.tensor(X,               dtype=torch.float32),
        "edge_index": torch.tensor(eidx,        dtype=torch.long),
        "edge_feat":  torch.tensor(np.stack(efeat), dtype=torch.float32),
        "y":     torch.tensor(ylabs,            dtype=torch.long),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DATASET BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(inkml_dir, label_file, max_samples=None):
    label_map = parse_label_file(label_file)
    stems     = list(label_map.keys())
    if max_samples:
        stems = stems[:max_samples]

    samples = []
    skipped_single = 0
    skipped_mismatch = 0
    skipped_noinkml  = 0
    skipped_noparse  = 0

    for stem in tqdm(stems, desc="Parsing"):
        path = os.path.join(inkml_dir, stem + ".inkml")
        if not os.path.isfile(path):
            skipped_noinkml += 1
            continue

        rel_str = label_map[stem]
        txt_syms, pairs = parse_relation_string(rel_str)

        # skip single-symbol expressions (no pairs)
        if len(pairs) == 0:
            skipped_single += 1
            continue

        inkml_syms = parse_inkml(path)
        if not inkml_syms:
            skipped_noparse += 1
            continue

        # ── ALIGNMENT STRATEGY ─────────────────────────────────────────────
        # The txt file has N_txt symbol tokens; inkml has N_ink symbol groups.
        # They should match but sometimes differ due to segmentation issues.
        # Strategy:
        #   1. If counts match exactly → use inkml order directly
        #   2. If counts differ → use min(N_txt, N_ink) symbols, truncate pairs
        #   3. Always use inkml bounding boxes (real data) for features

        n_txt = len(txt_syms)
        n_ink = len(inkml_syms)

        if n_ink == 0:
            skipped_noparse += 1
            continue

        if n_txt != n_ink:
            skipped_mismatch += 1
            # Truncate pairs to only include valid indices for both sides
            use_n = min(n_txt, n_ink)
            pairs = [(s,r,t) for s,r,t in pairs if s < use_n and t < use_n]
            symbols_to_use = inkml_syms[:use_n]
        else:
            symbols_to_use = inkml_syms

        if not pairs:
            skipped_single += 1
            continue

        sample = build_sample(symbols_to_use, pairs)
        if sample is not None:
            sample["stem"] = stem
            samples.append(sample)

    print(f"  Built        : {len(samples)} samples")
    print(f"  Skipped (no inkml)  : {skipped_noinkml}")
    print(f"  Skipped (single sym): {skipped_single}")
    print(f"  Skipped (no parse)  : {skipped_noparse}")
    print(f"  Recovered (mismatch): {skipped_mismatch} expressions had count mismatch but were partially used")

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# GAT MODEL
# ─────────────────────────────────────────────────────────────────────────────

class EdgeRelationGAT(nn.Module):
    """
    Graph Attention Network for edge (relation) classification.

    Architecture:
        Node encoder (MLP) → 2× GAT layers → Edge MLP classifier

    For each directed pair (i→j):
        features = [node_i_emb | node_j_emb | edge_feat]  →  MLP → relation class
    """
    def __init__(self, node_in=8, edge_in=16, hidden=64, n_heads=4, n_classes=7, dropout=0.3):
        super().__init__()
        self.dropout = dropout

        # node encoder
        self.node_enc = nn.Sequential(
            nn.Linear(node_in, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

        # GAT layer 1  (simple multi-head attention over neighbours)
        self.gat1 = GATLayer(hidden, hidden // n_heads, n_heads, dropout)
        self.gat2 = GATLayer(hidden, hidden // n_heads, n_heads, dropout)

        # edge classifier
        edge_dim = hidden * 2 + edge_in
        self.edge_clf = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, X, edge_index, edge_feat):
        h = self.node_enc(X)
        h = self.gat1(h, edge_index)
        h = F.relu(h)
        h = self.gat2(h, edge_index)

        src, dst = edge_index
        e = torch.cat([h[src], h[dst], edge_feat], dim=-1)
        return self.edge_clf(e)


class GATLayer(nn.Module):
    """Single GAT layer with multi-head attention."""
    def __init__(self, in_dim, head_dim, n_heads, dropout=0.3):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim= head_dim
        out_dim = head_dim * n_heads

        self.W    = nn.Linear(in_dim, out_dim, bias=False)
        self.a    = nn.Parameter(torch.empty(n_heads, 2 * head_dim))
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

    def forward(self, h, edge_index):
        N   = h.size(0)
        Wh  = self.W(h).view(N, self.n_heads, self.head_dim)  # [N, H, D]
        src, dst = edge_index
        if src.numel() == 0:
            return h

        # attention coefficient for each edge
        src_feat = Wh[src]   # [E, H, D]
        dst_feat = Wh[dst]
        cat      = torch.cat([src_feat, dst_feat], dim=-1)  # [E, H, 2D]
        e        = (cat * self.a.unsqueeze(0)).sum(-1)       # [E, H]
        e        = F.leaky_relu(e, 0.2)

        # softmax per dst node per head
        alpha = torch.zeros(N, self.n_heads, device=h.device)
        alpha = alpha.index_add(0, dst, e.exp())
        alpha_sum = alpha[dst] + 1e-9
        alpha_norm= e.exp() / alpha_sum  # [E, H]
        alpha_norm= self.drop(alpha_norm)

        # aggregate
        out = torch.zeros(N, self.n_heads, self.head_dim, device=h.device)
        weighted = (alpha_norm.unsqueeze(-1) * src_feat)   # [E,H,D]
        out.index_add_(0, dst, weighted)
        return out.view(N, self.n_heads * self.head_dim)




# ─────────────────────────────────────────────────────────────────────────────
# DEBUG / VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def verify_dataset(inkml_dir, label_file, n_samples=5):
    """
    Step-by-step verification of the full pipeline for n_samples files.
    Prints every stage so you can confirm data is correct before training.
    """
    import random
    label_map = parse_label_file(label_file)
    stems     = list(label_map.keys())
    random.seed(42)
    random.shuffle(stems)

    print("=" * 70)
    print("STEP-BY-STEP PIPELINE VERIFICATION")
    print("=" * 70)

    ok_count   = 0
    fail_count = 0
    fail_reasons = {}

    for stem in stems:
        path = os.path.join(inkml_dir, stem + ".inkml")
        if not os.path.isfile(path):
            fail_reasons["no_inkml_file"] = fail_reasons.get("no_inkml_file",0)+1
            fail_count+=1; continue

        rel_str          = label_map[stem]
        txt_syms, pairs  = parse_relation_string(rel_str)
        inkml_syms       = parse_inkml(path)

        if len(pairs) == 0:
            fail_reasons["single_symbol"] = fail_reasons.get("single_symbol",0)+1
            fail_count+=1; continue
        if not inkml_syms:
            fail_reasons["inkml_parse_fail"] = fail_reasons.get("inkml_parse_fail",0)+1
            fail_count+=1; continue

        n_txt = len(txt_syms)
        n_ink = len(inkml_syms)
        if n_txt != n_ink:
            fail_reasons["count_mismatch"] = fail_reasons.get("count_mismatch",0)+1
            fail_count+=1; continue

        sample = build_sample(inkml_syms, pairs)
        if sample is None:
            fail_reasons["build_sample_fail"] = fail_reasons.get("build_sample_fail",0)+1
            fail_count+=1; continue

        ok_count+=1

    print(f"\n{'─'*70}")
    print(f"SUMMARY OVER ALL {len(stems)} FILES")
    print(f"{'─'*70}")
    print(f"  ✓ Successfully built : {ok_count}")
    print(f"  ✗ Failed             : {fail_count}")
    print(f"\n  Failure breakdown:")
    for reason, cnt in sorted(fail_reasons.items(), key=lambda x:-x[1]):
        print(f"    {reason:<30}: {cnt}")

    # ── Now show detailed trace for n_samples random GOOD files ──
    print(f"\n{'─'*70}")
    print(f"DETAILED TRACE FOR {n_samples} SAMPLE FILES")
    print(f"{'─'*70}")

    shown = 0
    for stem in stems:
        if shown >= n_samples: break
        path = os.path.join(inkml_dir, stem + ".inkml")
        if not os.path.isfile(path): continue

        rel_str         = label_map[stem]
        txt_syms, pairs = parse_relation_string(rel_str)
        if len(pairs) == 0: continue
        inkml_syms      = parse_inkml(path)
        if not inkml_syms: continue
        if len(txt_syms) != len(inkml_syms): continue
        sample = build_sample(inkml_syms, pairs)
        if sample is None: continue

        print(f"\n[{shown+1}] {stem}")
        print(f"    Truth string : {rel_str[:80]}")
        print(f"    TXT symbols  : {txt_syms}")
        print(f"    InkML symbols: {[s['label'] for s in inkml_syms]}")
        print(f"    Match        : {txt_syms == [s['label'] for s in inkml_syms]}")
        print(f"    Pairs ({len(pairs)}):")
        for si, rel, ti in pairs:
            src = inkml_syms[si]['label'] if si < len(inkml_syms) else '?'
            dst = inkml_syms[ti]['label'] if ti < len(inkml_syms) else '?'
            print(f"      [{si}]{src} --{rel}--> [{ti}]{dst}")
        print(f"    Node features shape : {sample['X'].shape}")
        print(f"    Edge features shape : {sample['edge_feat'].shape}")
        print(f"    Labels              : {[ALL_RELATIONS[i] for i in sample['y'].tolist()]}")
        print(f"    Label indices       : {sample['y'].tolist()}")
        print(f"    Node feature sample (sym 0): {sample['X'][0].tolist()}")
        shown += 1

    # ── Show mismatched files detail ──────────────────────────────
    print(f"\n{'─'*70}")
    print(f"MISMATCH DETAIL (first 10 count-mismatch files)")
    print(f"{'─'*70}")
    shown_mm = 0
    for stem in stems:
        if shown_mm >= 10: break
        path = os.path.join(inkml_dir, stem + ".inkml")
        if not os.path.isfile(path): continue
        rel_str         = label_map[stem]
        txt_syms, pairs = parse_relation_string(rel_str)
        if len(pairs) == 0: continue
        inkml_syms      = parse_inkml(path)
        if not inkml_syms: continue
        if len(txt_syms) == len(inkml_syms): continue
        print(f"  {stem}")
        print(f"    TXT  ({len(txt_syms)}): {txt_syms}")
        print(f"    InkML({len(inkml_syms)}): {[s['label'] for s in inkml_syms]}")
        shown_mm += 1

    print(f"\n{'='*70}")
    print(f"VERIFICATION COMPLETE")
    print(f"{'='*70}")

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def compute_class_weights(dataset):
    counts = np.zeros(len(ALL_RELATIONS))
    for s in dataset:
        for lbl in s["y"].numpy():
            counts[lbl] += 1
    total = counts.sum()
    weights = total / (len(ALL_RELATIONS) * (counts + 1e-6))
    return torch.tensor(weights, dtype=torch.float32)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    print("[INFO] Building train dataset...")
    train_data = build_dataset(args.inkml_dir, args.label_file)

    # class-weighted loss to handle imbalance
    weights = compute_class_weights(train_data).to(device)
    print(f"[INFO] Class weights: { {ALL_RELATIONS[i]:f'{w:.2f}' for i,w in enumerate(weights.cpu().tolist())} }")

    model = EdgeRelationGAT(
        node_in=8, edge_in=16, hidden=128, n_heads=4,
        n_classes=len(ALL_RELATIONS), dropout=0.3
    ).to(device)

    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss(weight=weights)

    print(f"[INFO] Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[INFO] Training for {args.epochs} epochs...")

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = total = 0

        for s in train_data:
            X         = s["X"].to(device)
            ei        = s["edge_index"].to(device)
            ef        = s["edge_feat"].to(device)
            y         = s["y"].to(device)
            if y.numel() == 0: continue

            optimizer.zero_grad()
            logits = model(X, ei, ef)
            loss   = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds   = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total   += y.numel()

        scheduler.step()
        acc = correct / (total + 1e-9) * 100
        print(f"  Epoch {epoch:3d}/{args.epochs} | Loss: {total_loss/len(train_data):.4f} | Acc: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.model_path)
            print(f"    ✓ Saved best model (acc={acc:.2f}%)")

    print(f"[INFO] Training done. Best accuracy: {best_acc:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = EdgeRelationGAT(
        node_in=8, edge_in=16, hidden=128, n_heads=4,
        n_classes=len(ALL_RELATIONS), dropout=0.0
    ).to(device)

    if not os.path.isfile(args.model_path):
        print(f"[ERROR] Model not found at {args.model_path}. Run --mode train first.")
        return

    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print(f"[INFO] Loaded model from {args.model_path}")

    print("[INFO] Building test dataset...")
    test_data = build_dataset(args.test_inkml, args.test_label)

    all_preds, all_true = [], []
    results = []

    with torch.no_grad():
        for s in tqdm(test_data, desc="Predicting"):
            X  = s["X"].to(device)
            ei = s["edge_index"].to(device)
            ef = s["edge_feat"].to(device)
            y  = s["y"]

            logits = model(X, ei, ef)
            preds  = logits.argmax(dim=-1).cpu().tolist()
            trues  = y.tolist()

            all_preds.extend(preds)
            all_true.extend(trues)

            pred_rels = [IDX2REL[p] for p in preds]
            results.append(f"{s['stem']}\t{' '.join(pred_rels)}")

    # save predictions
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(results))
    print(f"[INFO] Predictions saved to {args.output}")

    # evaluation (if ground truth available)
    if all_true:
        print("\n[INFO] Classification Report:")
        print(classification_report(
            all_true, all_preds,
            target_names=ALL_RELATIONS,
            digits=4, zero_division=0
        ))
        acc = sum(p==t for p,t in zip(all_preds,all_true)) / len(all_true) * 100
        print(f"Overall Accuracy: {acc:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="GAT-based Spatial Relation Classifier for CROHME",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python crohme_gnn.py --mode train
  python crohme_gnn.py --mode predict
  python crohme_gnn.py --mode both --epochs 50
        """
    )
    parser.add_argument("--mode",        choices=["train","predict","both","verify"], default="both")
    parser.add_argument("--inkml_dir",   default=TRAIN_INKML_DIR)
    parser.add_argument("--label_file",  default=TRAIN_LABEL_FILE)
    parser.add_argument("--test_inkml",  default=TEST_INKML_DIR)
    parser.add_argument("--test_label",  default=TEST_LABEL_FILE)
    parser.add_argument("--model_path",  default=MODEL_PATH)
    parser.add_argument("--output",      default=PRED_OUTPUT)
    parser.add_argument("--epochs",      type=int, default=30)
    args = parser.parse_args()

    if args.mode == "verify":
        verify_dataset(args.inkml_dir, args.label_file, n_samples=5)
        return
    if args.mode in ("train","both"):
        train(args)
    if args.mode in ("predict","both"):
        predict(args)


if __name__ == "__main__":
    main()
