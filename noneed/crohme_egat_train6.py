"""
crohme_egat_train6.py
=====================
Builds on train5.py with 3 targeted fixes confirmed by diagnose.py:

FIX 1 — Above/Sub class performance
    a) 14-dim → 18-dim spatial features (4 new vertical-discriminating features)
    b) FocalLoss (gamma=2) replaces weighted CrossEntropy
    c) Label smoothing (eps=0.05) on rare classes

FIX 2 — Validation split
    - 90/10 random split of train expressions (seed=42, 0 leakage confirmed)
    - Best model saved on VAL accuracy, not train accuracy
    - Early stopping: patience=10 epochs on val accuracy

FIX 3 — Tree conflict decoding
    - diagnose.py found 95.7% expressions had conflicts (7207 Right conflicts alone)
    - For each source node: keep only highest-confidence prediction per relation type
    - Sequential chain rebuilt from these filtered predictions

New features added (14 → 18-dim edge_dim):
    [14] sign_dy          — explicit +1/-1 vertical direction
    [15] bbox_below       — (ymin_j - ymax_i)/hi  : positive = j fully below i
    [16] bbox_above       — (ymin_i - ymax_j)/hi  : positive = j fully above i
    [17] log_size_ratio   — log((area_j+1)/(area_i+1)) : log-scale size difference

New model saved to: crohme_egat6.pth  (train5 checkpoint unchanged)

Usage:
    python crohme_egat_train6.py --mode train --epochs 50
    python crohme_egat_train6.py --mode predict
    python crohme_egat_train6.py --mode both --epochs 50
"""

import os
import math
import argparse
import random
import numpy as np
from collections import Counter, defaultdict
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
import xml.etree.ElementTree as ET
from sklearn.metrics import classification_report

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
TRAIN_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
TRAIN_LABEL     = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_train.txt"
TEST_INKML_DIR  = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\test"
TEST_LABEL      = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_test.txt"
MODEL_PATH      = "crohme_egat6.pth"       # separate from train5 checkpoint
PRED_OUTPUT     = "egat_predictions6.txt"

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
NS             = {"ink": "http://www.w3.org/2003/InkML"}
WRAPPER_LABELS = {
    "Segmentation","Connected Strk","From ITF",
    "by hand","By Hand","Closest Strk",
    "segmentation","connected strk","from itf","closest strk"
}
ALL_RELATIONS = ["Right","NoRel","Sup","Sub","Above","Below","Inside"]
REL2IDX       = {r:i for i,r in enumerate(ALL_RELATIONS)}
IDX2REL       = {i:r for r,i in REL2IDX.items()}
LABEL_NORM    = {"COMMA": ","}

SYMBOL_VOCAB = [
    "<UNK>",
    "0","1","2","3","4","5","6","7","8","9",
    "a","b","c","d","e","f","g","h","i","j","k","l","m",
    "n","o","p","q","r","s","t","u","v","w","x","y","z",
    "A","B","C","D","E","F","G","H","I","J","K","L","M",
    "N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    "+","-","=","(",")","[","]","{","}","/",".",",","!","|",
    r"\alpha",r"\beta",r"\gamma",r"\delta",r"\theta",r"\pi",
    r"\sigma",r"\phi",r"\lambda",r"\mu",r"\omega",r"\Omega",
    r"\Delta",r"\Sigma",r"\Gamma",r"\Lambda",r"\Phi",
    r"\int",r"\sum",r"\prod",r"\oint",
    r"\sqrt",r"\frac",r"\log",r"\ln",
    r"\sin",r"\cos",r"\tan",r"\lim",r"\max",r"\min",r"\inf",r"\sup",
    r"\infty",r"\prime",r"\ldots",r"\cdot",r"\times",r"\div",r"\pm",
    r"\leq",r"\geq",r"\neq",r"\lt",r"\gt",r"\approx",r"\equiv",
    r"\rightarrow",r"\leftarrow",r"\Rightarrow",r"\Leftarrow",
    r"\forall",r"\exists",r"\in",r"\notin",r"\subset",r"\cup",r"\cap",
    r"\{",r"\}",r"\|",r"\hat",r"\bar",r"\vec",r"\dot",r"\ddot",
    r"\mathbb",r"\mathbf",r"\mathrm",
]
SYM2IDX    = {s:i for i,s in enumerate(SYMBOL_VOCAB)}
VOCAB_SIZE = len(SYMBOL_VOCAB)

EDGE_DIM = 18   # FIX 1: was 14, now 18 (4 new vertical features)

def sym_to_onehot(label):
    label = LABEL_NORM.get(label, label)
    return SYM2IDX.get(label, 0)

def norm_label(label):
    return LABEL_NORM.get(label, label)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: RDP + 4-feature extraction  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def rdp(points, epsilon=2.0):
    if len(points) < 3:
        return points
    start, end = np.array(points[0]), np.array(points[-1])
    line_vec   = end - start
    line_len   = np.linalg.norm(line_vec)
    max_dist = max_idx = 0
    for i in range(1, len(points)-1):
        pt   = np.array(points[i])
        dist = (np.linalg.norm(pt-start) if line_len == 0
                else abs(line_vec[0]*(start[1]-pt[1]) -
                         line_vec[1]*(start[0]-pt[0])) / line_len)
        if dist > max_dist:
            max_dist, max_idx = dist, i
    if max_dist > epsilon:
        return rdp(points[:max_idx+1], epsilon)[:-1] + rdp(points[max_idx:], epsilon)
    return [points[0], points[-1]]


def extract_stroke_features(strokes, epsilon=2.0):
    all_pts = []
    for s_idx, stroke in enumerate(strokes):
        sampled = rdp(stroke, epsilon)
        for p_idx, pt in enumerate(sampled):
            pen_up = 1.0 if (p_idx == len(sampled)-1 and
                             s_idx < len(strokes)-1) else 0.0
            all_pts.append((pt[0], pt[1], pen_up))

    if len(all_pts) < 2:
        return np.zeros((1, 4), dtype=np.float32)

    xs    = [p[0] for p in all_pts]
    ys    = [p[1] for p in all_pts]
    scale = math.hypot(max(max(xs)-min(xs), 1.), max(max(ys)-min(ys), 1.))

    feats = []
    for i in range(len(all_pts)-1):
        x0, y0, pu0 = all_pts[i]
        x1, y1, _   = all_pts[i+1]
        dx, dy       = x1-x0, y1-y0
        angle        = math.atan2(dy, dx)
        feats.append([math.sin(angle), math.cos(angle),
                      math.hypot(dx, dy)/(scale+1e-6), pu0])
    last = feats[-1].copy(); last[3] = 1.0
    feats.append(last)
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: BiLSTM stroke encoder  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

class StrokeBiLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.
        )
        self.out_dim = hidden_size * 2   # 128

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return torch.cat([h_n[-2, 0, :], h_n[-1, 0, :]], dim=0)

    def encode_with_identity(self, x, sym_idx, device):
        stroke_emb = self.forward(x)
        onehot     = torch.zeros(VOCAB_SIZE, device=device)
        onehot[sym_idx] = 1.0
        return torch.cat([stroke_emb, onehot], dim=0)   # (128+VOCAB_SIZE,)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Spatial pair features — FIX 1a: 14-dim → 18-dim
# ─────────────────────────────────────────────────────────────────────────────

def spatial_pair_feature(si, sj, gw, gh):
    """
    18-dim spatial feature for ordered pair (si -> sj).

    Original 14 features (unchanged):
      [0]  dx             normalised horizontal offset
      [1]  dy             normalised vertical offset
      [2]  dist           Euclidean distance
      [3]  sin(angle)
      [4]  cos(angle)
      [5]  w_ratio        sj.w / si.w
      [6]  h_ratio        sj.h / si.h
      [7]  area_ratio     sj.area / si.area
      [8]  x_overlap      horizontal overlap / min_width
      [9]  y_overlap      vertical overlap / min_height
      [10] area_oi        overlap_area / si.area
      [11] area_oj        overlap_area / sj.area
      [12] dx/wi          dx normalised by si.w
      [13] dy/hi          dy normalised by si.h

    NEW 4 features (FIX 1 — vertical discriminators):
      [14] sign_dy        sign(cy_j - cy_i)  → +1=below, -1=above, 0=same
      [15] bbox_below     (ymin_j - ymax_i) / (si.h+1e-6)
                          positive  → j bbox entirely below i
                          negative  → j overlaps or is above i
      [16] bbox_above     (ymin_i - ymax_j) / (si.h+1e-6)
                          positive  → j bbox entirely above i
                          negative  → j overlaps or is below i
      [17] log_size_ratio log((area_j+1) / (area_i+1))
                          negative  → j is smaller (Sub/Sup are small)
                          positive  → j is larger
    """
    dx   = (sj["cx"] - si["cx"]) / (gw + 1e-6)
    dy   = (sj["cy"] - si["cy"]) / (gh + 1e-6)
    dist = math.hypot(dx, dy)
    ang  = math.atan2(sj["cy"] - si["cy"], sj["cx"] - si["cx"])
    wr   = sj["w"] / (si["w"] + 1e-6)
    hr   = sj["h"] / (si["h"] + 1e-6)
    ai   = si["w"] * si["h"]
    aj   = sj["w"] * sj["h"]
    ar   = aj / (ai + 1e-6)

    xi1, yi1, xi2, yi2 = si["bbox"]
    xj1, yj1, xj2, yj2 = sj["bbox"]
    ox = max(0, min(xi2, xj2) - max(xi1, xj1))
    oy = max(0, min(yi2, yj2) - max(yi1, yj1))
    oa = ox * oy

    # original 14
    feat14 = [
        dx, dy, dist, math.sin(ang), math.cos(ang),
        wr, hr, ar,
        ox / (min(si["w"], sj["w"]) + 1e-6),
        oy / (min(si["h"], sj["h"]) + 1e-6),
        oa / (ai + 1e-6), oa / (aj + 1e-6),
        (sj["cx"] - si["cx"]) / (si["w"] + 1e-6),
        (sj["cy"] - si["cy"]) / (si["h"] + 1e-6),
    ]

    # new 4 (FIX 1a)
    sign_dy      = math.copysign(1.0, sj["cy"] - si["cy"]) if abs(sj["cy"] - si["cy"]) > 1e-6 else 0.0
    bbox_below   = (yj1 - yi2) / (si["h"] + 1e-6)   # positive if j fully below i
    bbox_above   = (yi1 - yj2) / (si["h"] + 1e-6)   # positive if j fully above i
    log_size_r   = math.log((aj + 1.0) / (ai + 1.0))

    return np.array(feat14 + [sign_dy, bbox_below, bbox_above, log_size_r],
                    dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# FIX 1b: Focal Loss
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss = -(1-pt)^gamma * log(pt)
    Combined with class weights for double protection on rare classes.
    Label smoothing (eps) reduces over-confidence on easy majority examples.
    """
    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.weight          = weight
        self.gamma           = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        # cross-entropy with optional label smoothing
        ce_each = F.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # focal modulating factor: down-weight easy (high prob) examples
        pt      = torch.exp(-ce_each)
        focal   = ((1.0 - pt) ** self.gamma) * ce_each
        return focal.mean()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: EGAT relation classifier  (edge_dim updated to 18)
# ─────────────────────────────────────────────────────────────────────────────

class EGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim, n_heads=4, dropout=0.3):
        super().__init__()
        assert out_dim % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = out_dim // n_heads
        self.out_dim  = out_dim
        self.W_node   = nn.Linear(in_dim,    out_dim, bias=False)
        self.W_edge   = nn.Linear(edge_dim,  n_heads, bias=False)
        self.W_attn   = nn.Linear(out_dim*2, n_heads, bias=False)
        self.W_out    = nn.Linear(out_dim,   out_dim)
        self.dropout  = nn.Dropout(dropout)
        self.norm     = nn.LayerNorm(out_dim)

    def forward(self, h, edge_index, edge_feats):
        N        = h.size(0)
        src, dst = edge_index[0], edge_index[1]
        Wh       = self.W_node(h)

        cat      = torch.cat([Wh[src], Wh[dst]], dim=-1)
        e        = F.leaky_relu(self.W_attn(cat) + self.W_edge(edge_feats), 0.2)
        e        = e - e.detach().max()
        e        = torch.clamp(e, -20., 20.)

        alpha     = torch.zeros(N, self.n_heads, device=h.device)
        alpha_exp = e.exp()
        alpha.index_add_(0, dst, alpha_exp)
        alpha_norm = alpha_exp / (alpha[dst] + 1e-9)
        alpha_norm = self.dropout(alpha_norm)

        Wh_src   = Wh[src].view(-1, self.n_heads, self.head_dim)
        weighted = alpha_norm.unsqueeze(-1) * Wh_src
        agg      = torch.zeros(N, self.n_heads, self.head_dim, device=h.device)
        agg.index_add_(0, dst, weighted)
        h_new    = agg.view(N, self.out_dim)
        return self.norm(F.elu(self.W_out(h_new)) + h)


class EGATRelationClassifier(nn.Module):
    def __init__(self, node_dim, edge_dim=EDGE_DIM, hidden=128,
                 n_heads=4, n_layers=2, n_classes=7, dropout=0.3):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ELU(),
        )
        self.egat_layers = nn.ModuleList([
            EGATLayer(hidden, hidden, edge_dim, n_heads, dropout)
            for _ in range(n_layers)
        ])
        edge_clf_in = hidden * 2 + edge_dim
        self.edge_clf = nn.Sequential(
            nn.Linear(edge_clf_in, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ELU(),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, node_feats, edge_index, edge_feats):
        h        = self.node_proj(node_feats)
        for layer in self.egat_layers:
            h    = layer(h, edge_index, edge_feats)
        src, dst = edge_index[0], edge_index[1]
        e_in     = torch.cat([h[src], h[dst], edge_feats], dim=-1)
        return self.edge_clf(e_in)


# ─────────────────────────────────────────────────────────────────────────────
# INKML PARSER  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def parse_inkml(filepath):
    try:
        tree = ET.parse(filepath); root = tree.getroot()
    except:
        return None

    raw_traces = {}
    for trace in root.findall("ink:trace", NS):
        tid = trace.attrib.get("id", "")
        pts = []
        for tok in (trace.text or "").strip().split(","):
            p = tok.strip().split()
            if len(p) >= 2:
                try: pts.append((int(float(p[0])), int(float(p[1]))))
                except: pass
        if pts: raw_traces[tid] = pts

    sym_groups = []
    for tg in root.findall("ink:traceGroup", NS):
        ann   = tg.find("ink:annotation", NS)
        label = (ann.text or "").strip() if ann is not None else ""
        if label in WRAPPER_LABELS:
            ch = tg.findall("ink:traceGroup", NS)
            if ch: sym_groups = ch; break
    if not sym_groups:
        for tg in root.findall("ink:traceGroup", NS):
            ann   = tg.find("ink:annotation", NS)
            label = (ann.text or "").strip() if ann is not None else ""
            tvs   = tg.findall("ink:traceView", NS)
            if tvs and label not in WRAPPER_LABELS:
                sym_groups.append(tg)

    symbols = []
    for sg in sym_groups:
        ann     = sg.find("ink:annotation", NS)
        label   = (ann.text or "?").strip() if ann is not None else "?"
        tids    = [tv.attrib.get("traceDataRef", "")
                   for tv in sg.findall("ink:traceView", NS)]
        strokes = [raw_traces[t] for t in tids if t in raw_traces]
        if not strokes: continue
        xs = [p[0] for st in strokes for p in st]
        ys = [p[1] for st in strokes for p in st]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        symbols.append({
            "label"  : label,
            "strokes": strokes,
            "bbox"   : (xmin, ymin, xmax, ymax),
            "cx": (xmin+xmax)/2, "cy": (ymin+ymax)/2,
            "w" : max(xmax-xmin, 1), "h": max(ymax-ymin, 1),
        })
    symbols.sort(key=lambda s: s["cx"])
    return symbols


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FILE PARSER  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def parse_label_file(label_file):
    mapping = {}
    with open(label_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if "\t" in line: p, r = line.split("\t", 1)
            else:
                parts = line.split(None, 1)
                if len(parts) < 2: continue
                p, r = parts
            stem = os.path.splitext(os.path.basename(p.strip()))[0]
            mapping[stem] = r.strip()
    return mapping


def parse_relation_string(rel_str):
    tokens = rel_str.strip().split()
    syms   = [norm_label(t) for t in tokens[0::2]]
    rels   = tokens[1::2]
    return syms, [(k, rels[k], k+1) for k in range(len(rels))]


def align_to_txt(symbols, txt_syms):
    n    = min(len(txt_syms), len(symbols))
    syms = symbols[:n]; txt = txt_syms[:n]
    used = [False]*len(syms); aligned = []
    for ts in txt:
        found = next((i for i, s in enumerate(syms)
                      if not used[i] and s["label"] == ts), None)
        if found is None:
            found = next((i for i in range(len(syms)) if not used[i]), None)
        if found is not None:
            aligned.append(syms[found]); used[found] = True
    return aligned


# ─────────────────────────────────────────────────────────────────────────────
# DATASET BUILDER  (edge features now 18-dim)
# ─────────────────────────────────────────────────────────────────────────────

def build_sample(symbols, pairs, lstm_model, device, training=False):
    N = len(symbols)
    if N < 2: return None

    embeddings = []
    for sym in symbols:
        feats   = extract_stroke_features(sym["strokes"])
        x       = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
        sym_idx = sym_to_onehot(sym["label"])
        if training:
            emb = lstm_model.encode_with_identity(x, sym_idx, device)
        else:
            with torch.no_grad():
                emb = lstm_model.encode_with_identity(x, sym_idx, device)
        embeddings.append(emb)
    node_feats = torch.stack(embeddings)

    cxs = [s["cx"] for s in symbols]
    cys = [s["cy"] for s in symbols]
    gw  = max(cxs) - min(cxs) + 1
    gh  = max(cys) - min(cys) + 1

    gt_lookup = {}
    for si, rel, ti in pairs:
        rk = rel.strip()
        for r in ALL_RELATIONS:
            if r.lower() == rk.lower(): rk = r; break
        if rk in REL2IDX and si < N and ti < N:
            gt_lookup[(si, ti)] = REL2IDX[rk]

    src_list = []; tgt_list = []; ef_list = []; lbl_list = []
    for i in range(N):
        for j in range(N):
            if i == j: continue
            src_list.append(i); tgt_list.append(j)
            ef_list.append(spatial_pair_feature(symbols[i], symbols[j], gw, gh))
            lbl_list.append(gt_lookup.get((i, j), -1))

    edge_index = torch.tensor([src_list, tgt_list], dtype=torch.long).to(device)
    edge_feats = torch.tensor(np.stack(ef_list), dtype=torch.float32).to(device)
    labels     = torch.tensor(lbl_list, dtype=torch.long).to(device)

    if int((labels >= 0).sum()) == 0: return None

    return {
        "node_feats" : node_feats,
        "edge_index" : edge_index,
        "edge_feats" : edge_feats,
        "labels"     : labels,
        "stem"       : "",
        "sym_labels" : [s["label"] for s in symbols],
        "symbols_raw": symbols,
    }


def build_dataset(inkml_dir, label_file, lstm_model, device, desc="Building"):
    label_map = parse_label_file(label_file)
    stems     = list(label_map.keys())
    samples   = []
    skip_single = skip_parse = skip_small = 0

    for stem in tqdm(stems, desc=desc):
        rel_str = label_map[stem]
        txt_syms, pairs = parse_relation_string(rel_str)
        if not pairs: skip_single += 1; continue

        path = os.path.join(inkml_dir, stem + ".inkml")
        if not os.path.isfile(path): skip_parse += 1; continue

        symbols = parse_inkml(path)
        if not symbols: skip_parse += 1; continue

        symbols = align_to_txt(symbols, txt_syms)
        if len(symbols) < 2: skip_small += 1; continue

        N     = len(symbols)
        pairs = [(s, r, t) for s, r, t in pairs if s < N and t < N]
        if not pairs: skip_small += 1; continue

        try:
            sample = build_sample(symbols, pairs, lstm_model, device)
        except Exception:
            skip_parse += 1; continue

        if sample is not None:
            sample["stem"] = stem
            samples.append(sample)

    print(f"  Built={len(samples)}  skip_single={skip_single}"
          f"  skip_parse={skip_parse}  skip_small={skip_small}")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# CLASS WEIGHTS
# ─────────────────────────────────────────────────────────────────────────────

def compute_class_weights(samples, device):
    counts = np.zeros(len(ALL_RELATIONS))
    for s in samples:
        for lbl in s["labels"].cpu().numpy():
            if lbl >= 0:
                counts[lbl] += 1
    total   = counts.sum()
    weights = total / (len(ALL_RELATIONS) * (counts + 1e-6))
    print(f"  Class weights:")
    for i, r in enumerate(ALL_RELATIONS):
        print(f"    {r:8s}: count={int(counts[i]):6d}  weight={weights[i]:.3f}")
    return torch.tensor(weights, dtype=torch.float32).to(device)


# ─────────────────────────────────────────────────────────────────────────────
# FIX 2 HELPER: evaluate on a data split (no grad)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(data_split, lstm_model, egat_model, device):
    """Returns accuracy over all labelled pairs in data_split."""
    lstm_model.eval(); egat_model.eval()
    correct = total = 0
    with torch.no_grad():
        for s in data_split:
            symbols_raw = s["symbols_raw"]
            ei          = s["edge_index"]
            ef          = s["edge_feats"]
            lbl         = s["labels"]
            mask        = lbl >= 0
            if mask.sum() == 0: continue

            embeddings = []
            for sym in symbols_raw:
                feats   = extract_stroke_features(sym["strokes"])
                x       = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
                sym_idx = sym_to_onehot(sym["label"])
                emb     = lstm_model.encode_with_identity(x, sym_idx, device)
                embeddings.append(emb)
            nf     = torch.stack(embeddings)
            logits = egat_model(nf, ei, ef)
            preds  = logits[mask].argmax(-1)
            correct += (preds == lbl[mask]).sum().item()
            total   += int(mask.sum())
    return correct / (total + 1e-9) * 100


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING — FIX 2: val split + early stopping + save on val acc
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    lstm_model = StrokeBiLSTM(4, 64, 3, 0.3).to(device)
    node_dim   = 128 + VOCAB_SIZE
    egat_model = EGATRelationClassifier(node_dim, EDGE_DIM, 128, 4, 2, 7, 0.3).to(device)
    lstm_model.train()

    print(f"[INFO] BiLSTM params : {sum(p.numel() for p in lstm_model.parameters()):,}")
    print(f"[INFO] EGAT params   : {sum(p.numel() for p in egat_model.parameters()):,}")
    total_params = (sum(p.numel() for p in lstm_model.parameters()) +
                    sum(p.numel() for p in egat_model.parameters()))
    print(f"[INFO] Total params  : {total_params:,}")
    print(f"[INFO] Edge feature dim: {EDGE_DIM}  (was 14 in train5)")

    print("[INFO] Building train dataset...")
    all_train = build_dataset(args.inkml_dir, args.label_file,
                              lstm_model, device, "Train")

    # ── FIX 2: 90/10 val split ───────────────────────────────────────────────
    random.seed(42)
    indices = list(range(len(all_train)))
    random.shuffle(indices)
    split_at   = int(0.9 * len(indices))
    train_data = [all_train[i] for i in indices[:split_at]]
    val_data   = [all_train[i] for i in indices[split_at:]]
    print(f"[INFO] Split: {len(train_data)} train  |  {len(val_data)} val  (seed=42)")

    weights   = compute_class_weights(train_data, device)

    # ── FIX 1b: Focal Loss with class weights + label smoothing ──────────────
    criterion = FocalLoss(weight=weights, gamma=2.0, label_smoothing=0.05)

    optimizer = Adam([
        {"params": lstm_model.parameters(), "lr": args.lr * 0.1},
        {"params": egat_model.parameters(), "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.5)

    best_val_acc  = 0.0
    best_epoch    = 0
    patience      = 10          # FIX 2: early stopping
    no_improve    = 0

    print(f"[INFO] Training {len(train_data)} expressions for up to {args.epochs} epochs...")
    print(f"[INFO] Early stopping patience = {patience} epochs on val accuracy\n")

    for epoch in range(1, args.epochs + 1):
        egat_model.train(); lstm_model.train()
        total_loss = 0.0
        correct = total = 0
        random.shuffle(train_data)

        for s in train_data:
            symbols_raw = s["symbols_raw"]
            ei          = s["edge_index"]
            ef          = s["edge_feats"]
            lbl         = s["labels"]
            mask        = lbl >= 0
            if mask.sum() == 0: continue

            optimizer.zero_grad()

            embeddings = []
            for sym in symbols_raw:
                feats   = extract_stroke_features(sym["strokes"])
                x       = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
                sym_idx = sym_to_onehot(sym["label"])
                emb     = lstm_model.encode_with_identity(x, sym_idx, device)
                embeddings.append(emb)
            nf     = torch.stack(embeddings)
            logits = egat_model(nf, ei, ef)
            loss   = criterion(logits[mask], lbl[mask])

            if not torch.isfinite(loss): continue

            loss.backward()
            nn.utils.clip_grad_norm_(list(lstm_model.parameters()) +
                                     list(egat_model.parameters()), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds       = logits[mask].argmax(-1)
            correct    += (preds == lbl[mask]).sum().item()
            total      += int(mask.sum())

        scheduler.step()
        train_acc = correct / (total + 1e-9) * 100

        # ── FIX 2: evaluate on val split ─────────────────────────────────────
        val_acc = evaluate(val_data, lstm_model, egat_model, device)
        lstm_model.train(); egat_model.train()

        print(f"  Epoch {epoch:3d}/{args.epochs}"
              f" | Loss: {total_loss/max(len(train_data),1):.4f}"
              f" | TrainAcc: {train_acc:.2f}%"
              f" | ValAcc: {val_acc:.2f}%", end="")

        # save on best VAL accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            no_improve   = 0
            torch.save({
                "lstm_state" : lstm_model.state_dict(),
                "egat_state" : egat_model.state_dict(),
                "epoch"      : epoch,
                "train_acc"  : train_acc,
                "val_acc"    : val_acc,
                "edge_dim"   : EDGE_DIM,
                "joint"      : True,
            }, args.model_path)
            print(f"  ✓ best val (acc={val_acc:.2f}%)")
        else:
            no_improve += 1
            print(f"  (no improve {no_improve}/{patience})")
            if no_improve >= patience:
                print(f"\n[INFO] Early stopping at epoch {epoch} "
                      f"(no val improvement for {patience} epochs)")
                break

    print(f"\n[INFO] Training complete. Best: epoch={best_epoch}  val_acc={best_val_acc:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION — FIX 3: constrained tree decoding
# ─────────────────────────────────────────────────────────────────────────────

def _constrained_decode(logits_all, edge_index_cpu):
    """
    FIX 3: For each source node, keep only the highest-confidence
    prediction per relation type. Returns filtered pred list (same length
    as number of edges, but conflicts resolved).

    Problem from diagnose.py:
      - 95.7% of expressions had conflicts
      - 7207 Right conflicts (same src predicted Right to multiple dst)

    Strategy:
      1. Compute softmax probabilities over all edges.
      2. For each (src, rel_type): find the single edge with max prob.
      3. All other edges from that src with same rel_type → reassign to NoRel.
      4. Sequential chain (k→k+1) uses these resolved predictions.
    """
    probs  = torch.softmax(logits_all, dim=-1).cpu()   # (E, 7)
    preds  = probs.argmax(-1).tolist()                 # initial predictions
    srcs   = edge_index_cpu[0].tolist()
    dsts   = edge_index_cpu[1].tolist()
    E      = len(preds)

    # group edges by (src, predicted_rel) → list of (edge_idx, prob)
    group = defaultdict(list)
    for eidx in range(E):
        rel = preds[eidx]
        if rel != REL2IDX["NoRel"]:   # NoRel is fine to have many
            group[(srcs[eidx], rel)].append((eidx, probs[eidx][rel].item()))

    # for each (src, rel) keep only the edge with highest prob
    resolved = list(preds)
    for (src, rel), edge_list in group.items():
        if len(edge_list) <= 1:
            continue
        # sort by prob descending
        edge_list.sort(key=lambda x: x[1], reverse=True)
        # demote all but the best to NoRel
        for eidx, _ in edge_list[1:]:
            resolved[eidx] = REL2IDX["NoRel"]

    return resolved


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(args.model_path):
        print(f"[ERROR] Model not found: {args.model_path}. Run --mode train first.")
        return

    checkpoint = torch.load(args.model_path, map_location=device)
    saved_edge_dim = checkpoint.get("edge_dim", EDGE_DIM)
    if saved_edge_dim != EDGE_DIM:
        print(f"[WARN] Checkpoint edge_dim={saved_edge_dim} != current EDGE_DIM={EDGE_DIM}")

    lstm_model = StrokeBiLSTM(4, 64, 3, 0.3).to(device)
    node_dim   = 128 + VOCAB_SIZE
    egat_model = EGATRelationClassifier(node_dim, EDGE_DIM, 128, 4, 2, 7, 0.3).to(device)
    lstm_model.load_state_dict(checkpoint["lstm_state"])
    egat_model.load_state_dict(checkpoint["egat_state"])
    lstm_model.eval(); egat_model.eval()

    print(f"[INFO] Loaded model from epoch {checkpoint['epoch']}"
          f"  train_acc={checkpoint.get('train_acc',0):.2f}%"
          f"  val_acc={checkpoint.get('val_acc',0):.2f}%")

    print("[INFO] Building test dataset...")
    test_data = build_dataset(args.test_inkml, args.test_label,
                              lstm_model, device, "Test")

    all_preds = []; all_true = []; results = []

    with torch.no_grad():
        for s in tqdm(test_data, desc="Predicting"):
            logits = egat_model(s["node_feats"], s["edge_index"], s["edge_feats"])
            trues  = s["labels"].cpu().tolist()
            ei_cpu = s["edge_index"].cpu()

            # ── FIX 3: constrained decoding ──────────────────────────────────
            preds = _constrained_decode(logits, ei_cpu)

            mask = [i for i, l in enumerate(trues) if l >= 0]
            all_preds.extend([preds[i] for i in mask])
            all_true.extend( [trues[i] for i in mask])

            # sequential chain reconstruction
            sym_labels    = s["sym_labels"]
            N             = len(sym_labels)
            output_tokens = [sym_labels[0]] if N > 0 else []

            for k in range(N - 1):
                matches = ((ei_cpu[0] == k) & (ei_cpu[1] == k+1)).nonzero(as_tuple=False)
                if len(matches) > 0:
                    rel = IDX2REL[preds[matches[0].item()]]
                else:
                    rel = "NoRel"
                output_tokens.append(rel)
                if k + 1 < N:
                    output_tokens.append(sym_labels[k+1])

            results.append(f"{s['stem']}\t{' '.join(output_tokens)}")

    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(results))
    print(f"[INFO] Predictions saved to {args.output}")

    if all_true:
        print("\n[INFO] Classification Report:")
        print(classification_report(all_true, all_preds,
              target_names=ALL_RELATIONS, digits=4, zero_division=0))
        acc = sum(p == t for p, t in zip(all_preds, all_true)) / len(all_true) * 100
        print(f"Overall Accuracy: {acc:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CROHME EGAT train6 — Focal Loss + Val Split + Tree Decoding"
    )
    parser.add_argument("--mode",       choices=["train", "predict", "both"], default="both")
    parser.add_argument("--inkml_dir",  default=TRAIN_INKML_DIR)
    parser.add_argument("--label_file", default=TRAIN_LABEL)
    parser.add_argument("--test_inkml", default=TEST_INKML_DIR)
    parser.add_argument("--test_label", default=TEST_LABEL)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--output",     default=PRED_OUTPUT)
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--lr",         type=float, default=1e-3)
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        train(args)
    if args.mode in ("predict", "both"):
        predict(args)


if __name__ == "__main__":
    main()