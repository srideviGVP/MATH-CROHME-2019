"""
crohme_excel_report2.py
=======================
Same as crohme_excel_report.py with one addition:
  Sheet 1 last column = rendered image of GT LaTeX (top) and Pred LaTeX (bottom)
  using matplotlib mathtext.

Sheet 1: FormulaName | GT_LaTeX | Pred_LaTeX | GT_Rel | Pred_Rel | Misclassified | RenderedImage
Sheet 2: LaTeX token-level confusion matrix (green diag / red off-diag)

Install extra dep:
    pip install matplotlib openpyxl

Usage:
    python crohme_excel_report2.py --model_path crohme_egat_v1.pth
    python crohme_excel_report2.py --model_path crohme_egat_v1.pth --xlsx_out report2.xlsx
"""

import os, re, math, argparse
import numpy as np
from collections import Counter, defaultdict
from io import BytesIO
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.formatting.rule import FormulaRule
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as XLImage

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
TEST_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\test"
TEST_LABEL     = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_test.txt"
MODEL_PATH     = "crohme_egat_v1.pth"
XLSX_OUT       = "crohme_report2.xlsx"
IMAGE_DIR      = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\prepared\images\test"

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

def sym_to_onehot(label):
    label = LABEL_NORM.get(label, label)
    return SYM2IDX.get(label, 0)

def norm_label(label):
    return LABEL_NORM.get(label, label)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: RDP + stroke features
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
            pen_up = 1.0 if (p_idx == len(sampled)-1 and s_idx < len(strokes)-1) else 0.0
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
        dx, dy = x1-x0, y1-y0
        angle  = math.atan2(dy, dx)
        feats.append([math.sin(angle), math.cos(angle),
                      math.hypot(dx, dy)/(scale+1e-6), pu0])
    last = feats[-1].copy(); last[3] = 1.0
    feats.append(last)
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: BiLSTM
# ─────────────────────────────────────────────────────────────────────────────

class StrokeBiLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.)
        self.out_dim = hidden_size * 2

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return torch.cat([h_n[-2, 0, :], h_n[-1, 0, :]], dim=0)

    def encode_with_identity(self, x, sym_idx, device):
        stroke_emb = self.forward(x)
        onehot = torch.zeros(VOCAB_SIZE, device=device)
        onehot[sym_idx] = 1.0
        return torch.cat([stroke_emb, onehot], dim=0)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Spatial pair features
# ─────────────────────────────────────────────────────────────────────────────

def spatial_pair_feature(si, sj, gw, gh):
    dx  = (sj["cx"]-si["cx"]) / (gw+1e-6)
    dy  = (sj["cy"]-si["cy"]) / (gh+1e-6)
    dist = math.hypot(dx, dy)
    ang  = math.atan2(sj["cy"]-si["cy"], sj["cx"]-si["cx"])
    wr   = sj["w"] / (si["w"]+1e-6)
    hr   = sj["h"] / (si["h"]+1e-6)
    ai   = si["w"]*si["h"]; aj = sj["w"]*sj["h"]
    ar   = aj / (ai+1e-6)
    xi1,yi1,xi2,yi2 = si["bbox"]
    xj1,yj1,xj2,yj2 = sj["bbox"]
    ox  = max(0, min(xi2,xj2)-max(xi1,xj1))
    oy  = max(0, min(yi2,yj2)-max(yi1,yj1))
    oa  = ox*oy
    return np.array([
        dx, dy, dist, math.sin(ang), math.cos(ang),
        wr, hr, ar,
        ox/(min(si["w"],sj["w"])+1e-6),
        oy/(min(si["h"],sj["h"])+1e-6),
        oa/(ai+1e-6), oa/(aj+1e-6),
        (sj["cx"]-si["cx"]) / (si["w"]+1e-6),
        (sj["cy"]-si["cy"]) / (si["h"]+1e-6),
    ], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: EGAT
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
        return self.norm(F.elu(self.W_out(agg.view(N, self.out_dim))) + h)


class EGATRelationClassifier(nn.Module):
    def __init__(self, node_dim=128, edge_dim=14, hidden=128,
                 n_heads=4, n_layers=2, n_classes=7, dropout=0.3):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden), nn.LayerNorm(hidden), nn.ELU())
        self.egat_layers = nn.ModuleList([
            EGATLayer(hidden, hidden, edge_dim, n_heads, dropout)
            for _ in range(n_layers)])
        self.edge_clf = nn.Sequential(
            nn.Linear(hidden*2+edge_dim, hidden), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2), nn.ELU(),
            nn.Linear(hidden//2, n_classes))

    def forward(self, node_feats, edge_index, edge_feats):
        h = self.node_proj(node_feats)
        for layer in self.egat_layers:
            h = layer(h, edge_index, edge_feats)
        src, dst = edge_index[0], edge_index[1]
        return self.edge_clf(torch.cat([h[src], h[dst], edge_feats], dim=-1))


# ─────────────────────────────────────────────────────────────────────────────
# INKML PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_inkml(filepath):
    try:
        tree = ET.parse(filepath); root = tree.getroot()
    except Exception:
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
            "label": label, "strokes": strokes,
            "bbox": (xmin, ymin, xmax, ymax),
            "cx": (xmin+xmax)/2, "cy": (ymin+ymax)/2,
            "w": max(xmax-xmin, 1), "h": max(ymax-ymin, 1),
        })
    symbols.sort(key=lambda s: s["cx"])
    return symbols


def extract_gt_latex(inkml_path):
    try:
        tree = ET.parse(inkml_path); root = tree.getroot()
        for ann in root.findall("ink:annotation", NS):
            if ann.attrib.get("type", "").lower() == "truth":
                return (ann.text or "").strip()
        for ann in root.iter():
            if ann.tag.endswith("annotation"):
                if ann.attrib.get("type", "").lower() == "truth":
                    return (ann.text or "").strip()
    except Exception:
        pass
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FILE PARSER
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
# LATEX GENERATION
# ─────────────────────────────────────────────────────────────────────────────

_SYM_SPECIAL = {
    "COMMA": ",", "comma": ",", "PERIOD": ".", "period": ".",
    "lt": "<", "gt": ">",
    "leq": r"\leq", "geq": r"\geq", "neq": r"\neq",
    "times": r"\times", "div": r"\div", "pm": r"\pm", "cdot": r"\cdot",
    "infty": r"\infty", "ldots": r"\ldots",
    "rightarrow": r"\rightarrow", "leftarrow": r"\leftarrow",
    "frac": r"\frac", "sqrt": r"\sqrt",
    "log": r"\log", "ln": r"\ln", "sin": r"\sin", "cos": r"\cos",
    "tan": r"\tan", "lim": r"\lim", "int": r"\int", "sum": r"\sum",
    "prod": r"\prod",
    "alpha": r"\alpha", "beta": r"\beta", "gamma": r"\gamma",
    "delta": r"\delta", "theta": r"\theta", "pi": r"\pi",
    "sigma": r"\sigma", "phi": r"\phi", "lambda": r"\lambda",
    "mu": r"\mu", "omega": r"\omega",
}

def _sym_to_latex(label):
    return _SYM_SPECIAL.get(label, label)


def _build_adj_confident(N, ei_np, logits_np):
    e_max  = logits_np.max(axis=1, keepdims=True)
    e_exp  = np.exp(logits_np - e_max)
    probs  = e_exp / (e_exp.sum(axis=1, keepdims=True) + 1e-9)
    pred_idx    = logits_np.argmax(axis=1)
    confidences = probs[np.arange(len(pred_idx)), pred_idx]
    candidates  = {}
    for k in range(ei_np.shape[1]):
        i   = int(ei_np[0, k]); j = int(ei_np[1, k])
        rel = IDX2REL[int(pred_idx[k])]
        if rel == "NoRel": continue
        conf = float(confidences[k])
        if j not in candidates or conf > candidates[j][2]:
            candidates[j] = (i, rel, conf)
    adj    = {i: {} for i in range(N)}
    in_deg = [0] * N
    for j, (i, rel, _) in candidates.items():
        adj[i].setdefault(rel, []).append(j)
        in_deg[j] += 1
    return adj, in_deg


def _gen_seq(nodes, adj, visited, sym_labels, sym_cx, depth):
    unvisited = sorted([n for n in nodes if n not in visited], key=lambda n: sym_cx[n])
    return " ".join(p for p in
                    [_gen_node(n, adj, visited, sym_labels, sym_cx, depth+1)
                     for n in unvisited if n not in visited] if p)


def _gen_node(node, adj, visited, sym_labels, sym_cx, depth=0):
    if depth > 60 or node in visited: return ""
    visited.add(node)
    label    = _sym_to_latex(sym_labels[node])
    node_adj = adj.get(node, {})
    sub_n  = node_adj.get("Sub",    [])
    sup_n  = node_adj.get("Sup",    [])
    abv_n  = node_adj.get("Above",  [])
    blw_n  = node_adj.get("Below",  [])
    ins_n  = node_adj.get("Inside", [])
    rgt_n  = node_adj.get("Right",  [])
    if label == r"\frac":
        num    = _gen_seq(abv_n, adj, visited, sym_labels, sym_cx, depth) if abv_n else ""
        den    = _gen_seq(blw_n, adj, visited, sym_labels, sym_cx, depth) if blw_n else ""
        result = rf"\frac{{{num}}}{{{den}}}"; abv_n = blw_n = []
    elif label == r"\sqrt":
        inner  = _gen_seq(ins_n, adj, visited, sym_labels, sym_cx, depth) if ins_n else ""
        result = rf"\sqrt{{{inner}}}"; ins_n = []
    elif ins_n:
        inner  = _gen_seq(ins_n, adj, visited, sym_labels, sym_cx, depth)
        result = rf"{label}{{{inner}}}"; ins_n = []
    else:
        result = label
    if sub_n: result += rf"_{{{_gen_seq(sub_n, adj, visited, sym_labels, sym_cx, depth)}}}"
    if sup_n: result += rf"^{{{_gen_seq(sup_n, adj, visited, sym_labels, sym_cx, depth)}}}"
    if blw_n: result += rf"_{{{_gen_seq(blw_n, adj, visited, sym_labels, sym_cx, depth)}}}"
    if abv_n: result += rf"^{{{_gen_seq(abv_n, adj, visited, sym_labels, sym_cx, depth)}}}"
    right_candidates = sorted([rn for rn in rgt_n if rn not in visited], key=lambda n: sym_cx[n])
    if right_candidates:
        result += " " + _gen_node(right_candidates[0], adj, visited, sym_labels, sym_cx, depth)
    return result


def predicted_to_latex(sym_labels, sym_cx, edge_index, logits):
    N = len(sym_labels)
    if N == 0: return ""
    if N == 1: return _sym_to_latex(sym_labels[0])
    ei_np     = edge_index.cpu().numpy()
    lgts_np   = logits.cpu().numpy()
    adj, in_d = _build_adj_confident(N, ei_np, lgts_np)
    roots     = sorted([i for i in range(N) if in_d[i] == 0], key=lambda i: sym_cx[i])
    root      = roots[0] if roots else min(range(N), key=lambda i: sym_cx[i])
    visited   = set()
    latex     = _gen_node(root, adj, visited, sym_labels, sym_cx)
    for i in sorted(range(N), key=lambda i: sym_cx[i]):
        if i not in visited:
            latex += " " + _gen_node(i, adj, visited, sym_labels, sym_cx)
    return latex.strip()


def normalize_latex(s):
    s = re.sub(r'^\$+|\$+$', '', (s or "").strip()).strip()
    s = re.sub(r'\s+', ' ', s)
    return s


# ─────────────────────────────────────────────────────────────────────────────
# LATEX RENDERER  — GT (green bg) + Pred (red bg) stacked into one PNG
# ─────────────────────────────────────────────────────────────────────────────

def _safe_tex(s):
    """Strip $ signs and return a safe string for matplotlib mathtext."""
    s = re.sub(r'^\$+|\$+$', '', (s or "").strip()).strip()
    return s if s else r"\mathrm{(empty)}"


def render_latex_pair(gt_latex, pred_latex, dpi=110, img_w=5.5, img_h=1.4):
    """
    Render GT (top, green) and Pred (bottom, red) LaTeX as a PNG BytesIO.
    Falls back to plain text if matplotlib cannot parse the LaTeX.
    Returns BytesIO object.
    """
    gt_str   = _safe_tex(gt_latex)
    pred_str = _safe_tex(pred_latex)

    fig, axes = plt.subplots(2, 1, figsize=(img_w, img_h), dpi=dpi)
    rows = [("GT",   gt_str,   "#d4edda", "#155724"),
            ("PRED", pred_str, "#f8d7da", "#721c24")]

    for ax, (tag, tex, bg, fg) in zip(axes, rows):
        ax.set_facecolor(bg)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axis("off")
        # tag label on left
        ax.text(0.01, 0.5, tag + ":", va="center", ha="left",
                fontsize=7, color=fg, fontweight="bold",
                transform=ax.transAxes)
        # rendered math — try math mode, fall back to plain text
        try:
            ax.text(0.10, 0.5, f"${tex}$",
                    va="center", ha="left", fontsize=9, color="#000000",
                    transform=ax.transAxes, clip_on=True)
        except Exception:
            ax.text(0.10, 0.5, tex,
                    va="center", ha="left", fontsize=8, color="#000000",
                    transform=ax.transAxes, clip_on=True)

    fig.subplots_adjust(hspace=0.05, left=0, right=1, top=1, bottom=0)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


# ─────────────────────────────────────────────────────────────────────────────
# LATEX TOKENIZER + LEVENSHTEIN
# ─────────────────────────────────────────────────────────────────────────────

_TOK_RE = re.compile(r'\\[a-zA-Z]+|[^\s]')

def tokenize_latex(s):
    return _TOK_RE.findall(normalize_latex(s))


def levenshtein_ops(a, b):
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    bt = [[None]*(m+1) for _ in range(n+1)]
    for i in range(1,n+1): dp[i][0]=i; bt[i][0]=("del", i-1, None)
    for j in range(1,m+1): dp[0][j]=j; bt[0][j]=("ins", None, j-1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            cost = 0 if a[i-1]==b[j-1] else 1
            choices = [
                (dp[i-1][j]+1,       ("del",  i-1, None)),
                (dp[i][j-1]+1,       ("ins",  None, j-1)),
                (dp[i-1][j-1]+cost,  ("equal" if cost==0 else "sub", i-1, j-1)),
            ]
            dp[i][j], bt[i][j] = min(choices, key=lambda x: x[0])
    ops = []; i, j = n, m
    while i > 0 or j > 0:
        op, ai, bj = bt[i][j]
        if op in ("equal","sub"): ops.append((op, a[ai], b[bj])); i-=1; j-=1
        elif op == "del": ops.append(("del", a[ai], None)); i-=1
        else: ops.append(("ins", None, b[bj])); j-=1
    ops.reverse()
    return ops


# ─────────────────────────────────────────────────────────────────────────────
# DATASET BUILD
# ─────────────────────────────────────────────────────────────────────────────

def build_test_samples(lstm_model, device, test_inkml_dir, test_label):
    label_map = parse_label_file(test_label)
    samples   = []
    for stem, rel_str in tqdm(label_map.items(), desc="Building test set"):
        txt_syms, pairs = parse_relation_string(rel_str)
        if not pairs: continue
        path = os.path.join(test_inkml_dir, stem+".inkml")
        if not os.path.isfile(path): continue
        symbols = parse_inkml(path)
        if not symbols: continue
        symbols = align_to_txt(symbols, txt_syms)
        N = len(symbols)
        if N < 2: continue
        pairs = [(s,r,t) for s,r,t in pairs if s<N and t<N]
        if not pairs: continue
        try:
            embeddings = []
            for sym in symbols:
                feats   = extract_stroke_features(sym["strokes"])
                x       = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
                sym_idx = sym_to_onehot(sym["label"])
                with torch.no_grad():
                    emb = lstm_model.encode_with_identity(x, sym_idx, device)
                embeddings.append(emb)
            node_feats = torch.stack(embeddings)
            cxs = [s["cx"] for s in symbols]; cys = [s["cy"] for s in symbols]
            gw  = max(cxs)-min(cxs)+1;        gh  = max(cys)-min(cys)+1
            gt_lookup = {}
            for si,rel,ti in pairs:
                rk = rel.strip()
                for r in ALL_RELATIONS:
                    if r.lower()==rk.lower(): rk=r; break
                if rk in REL2IDX and si<N and ti<N:
                    gt_lookup[(si,ti)] = REL2IDX[rk]
            src_l=[]; tgt_l=[]; ef_l=[]; lb_l=[]
            for i in range(N):
                for j in range(N):
                    if i==j: continue
                    src_l.append(i); tgt_l.append(j)
                    ef_l.append(spatial_pair_feature(symbols[i],symbols[j],gw,gh))
                    lb_l.append(gt_lookup.get((i,j),-1))
            edge_index = torch.tensor([src_l,tgt_l], dtype=torch.long).to(device)
            edge_feats = torch.tensor(np.stack(ef_l), dtype=torch.float32).to(device)
            labels     = torch.tensor(lb_l, dtype=torch.long).to(device)
            if int((labels>=0).sum()) == 0: continue
            samples.append({
                "stem":       stem,
                "node_feats": node_feats,
                "edge_index": edge_index,
                "edge_feats": edge_feats,
                "labels":     labels,
                "sym_labels": [s["label"] for s in symbols],
                "sym_cx":     [s["cx"]    for s in symbols],
                "symbols_raw": symbols,
            })
        except Exception:
            continue
    print(f"  Built {len(samples)} test samples")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# EXCEL WRITER
# ─────────────────────────────────────────────────────────────────────────────

# Row height in points for image rows (1 pt ~ 1.33 px at 96 dpi)
IMG_ROW_HEIGHT = 80   # points
IMG_COL_WIDTH  = 55   # characters

def _hdr(ws, row, col, value):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(bold=True)
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    return c


def write_excel(rows_sheet1, conf_matrix, conf_labels, xlsx_out):
    wb  = Workbook()
    ws1 = wb.active
    ws1.title = "Per-Formula"

    # ── Sheet 1 headers ───────────────────────────────────────────────────────
    headers    = ["FormulaName","GT_LaTeX","Pred_LaTeX",
                  "GT_Rel","Pred_Rel","Misclassified_Symbols","RenderedImage"]
    col_widths = [28, 45, 45, 55, 55, 55, IMG_COL_WIDTH]

    for c, (h, w) in enumerate(zip(headers, col_widths), start=1):
        _hdr(ws1, 1, c, h)
        ws1.column_dimensions[get_column_letter(c)].width = w

    ws1.freeze_panes = "A2"
    wrap_al  = Alignment(wrap_text=True, vertical="top")
    img_col  = 7   # column G

    for r, row in enumerate(rows_sheet1, start=2):
        text_vals = [
            row["stem"],
            row["gt_latex"],
            row["pred_latex"],
            row["gt_rel"],
            row["pred_rel"],
            row["misclassified"],
        ]
        for c, v in enumerate(text_vals, start=1):
            ws1.cell(row=r, column=c, value=str(v) if v else "").alignment = wrap_al

        # embed pre-rendered image from IMAGE_DIR (stem.png / stem.jpg)
        ws1.row_dimensions[r].height = IMG_ROW_HEIGHT
        stem = row["stem"]
        img_path = None
        for ext in (".png", ".jpg", ".jpeg"):
            candidate = os.path.join(IMAGE_DIR, stem + ext)
            if os.path.isfile(candidate):
                img_path = candidate
                break
        if img_path:
            try:
                img = XLImage(img_path)
                img.width  = int(IMG_COL_WIDTH * 7)
                img.height = int(IMG_ROW_HEIGHT * 1.33)
                cell_addr = f"{get_column_letter(img_col)}{r}"
                ws1.add_image(img, cell_addr)
            except Exception as e:
                ws1.cell(row=r, column=img_col, value=f"[img error: {e}]")
        else:
            ws1.cell(row=r, column=img_col, value="[image not found]")

    # ── Sheet 2: Token confusion matrix ───────────────────────────────────────
    ws2 = wb.create_sheet("Token Confusion")
    V   = len(conf_labels)
    tok2idx = {t: i for i, t in enumerate(conf_labels)}

    M = np.zeros((V, V), dtype=np.int64)
    for (gt, pred), cnt in conf_matrix.items():
        gi = tok2idx.get(gt); pi = tok2idx.get(pred)
        if gi is not None and pi is not None:
            M[gi, pi] += cnt

    ws2.cell(row=1, column=1, value="GT \\ Pred").font = Font(bold=True)
    ws2.cell(row=1, column=1).alignment = Alignment(horizontal="center", vertical="center")
    ws2.column_dimensions["A"].width = 14

    for j, tok in enumerate(conf_labels, start=2):
        _hdr(ws2, 1, j, tok)
        ws2.column_dimensions[get_column_letter(j)].width = 7

    total_col = 2 + V; fail_col = 3 + V
    _hdr(ws2, 1, total_col, "RowTotal")
    _hdr(ws2, 1, fail_col,  "RowFail")
    ws2.column_dimensions[get_column_letter(total_col)].width = 10
    ws2.column_dimensions[get_column_letter(fail_col)].width  = 10

    for i, tok in enumerate(conf_labels, start=2):
        _hdr(ws2, i, 1, tok)
        for j in range(V):
            ws2.cell(row=i, column=2+j,
                     value=int(M[i-2, j])).alignment = Alignment(horizontal="center")
        r_s = get_column_letter(2); r_e = get_column_letter(1+V)
        ws2.cell(row=i, column=total_col,
                 value=f"=SUM({r_s}{i}:{r_e}{i})").alignment = Alignment(horizontal="center")
        diag_c = get_column_letter(2+(i-2))
        ws2.cell(row=i, column=fail_col,
                 value=f"={get_column_letter(total_col)}{i}-{diag_c}{i}").alignment = \
            Alignment(horizontal="center")

    col_total_row = 2+V; col_fail_row = 3+V
    _hdr(ws2, col_total_row, 1, "ColTotal")
    _hdr(ws2, col_fail_row,  1, "ColFail")
    for j in range(V):
        cl = get_column_letter(2+j)
        ws2.cell(row=col_total_row, column=2+j,
                 value=f"=SUM({cl}2:{cl}{1+V})").alignment = Alignment(horizontal="center")
        ws2.cell(row=col_fail_row,  column=2+j,
                 value=f"={cl}{col_total_row}-{cl}{2+j}").alignment = Alignment(horizontal="center")

    ws2.freeze_panes = "B2"

    top_left  = "B2"
    btm_right = f"{get_column_letter(1+V)}{1+V}"
    mat_range = f"{top_left}:{btm_right}"
    green_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    red_fill   = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
    ws2.conditional_formatting.add(mat_range, FormulaRule(
        formula=[f"AND({top_left}>0,(COLUMN()-COLUMN($B$2))=(ROW()-ROW($B$2)))"],
        fill=green_fill))
    ws2.conditional_formatting.add(mat_range, FormulaRule(
        formula=[f"AND({top_left}>0,(COLUMN()-COLUMN($B$2))<>(ROW()-ROW($B$2)))"],
        fill=red_fill))

    wb.save(xlsx_out)
    print(f"[INFO] Saved: {xlsx_out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=MODEL_PATH)
    ap.add_argument("--test_inkml", default=TEST_INKML_DIR)
    ap.add_argument("--test_label", default=TEST_LABEL)
    ap.add_argument("--xlsx_out",   default=XLSX_OUT)
    ap.add_argument("--image_dir",  default=IMAGE_DIR,
                    help="Folder with pre-rendered formula images (stem.png)")
    args = ap.parse_args()
    global IMAGE_DIR
    IMAGE_DIR = args.image_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    ckpt       = torch.load(args.model_path, map_location=device)
    lstm_model = StrokeBiLSTM(4, 64, 3, 0.3).to(device)
    node_dim   = 128 + VOCAB_SIZE
    egat_model = EGATRelationClassifier(node_dim, 14, 128, 4, 2, 7, 0.3).to(device)
    lstm_model.load_state_dict(ckpt["lstm_state"])
    egat_model.load_state_dict(ckpt["egat_state"])
    lstm_model.eval(); egat_model.eval()
    print(f"[INFO] Loaded model epoch={ckpt['epoch']}  train_acc={ckpt['acc']:.2f}%")

    test_samples = build_test_samples(lstm_model, device,
                                      args.test_inkml, args.test_label)

    rows_sheet1 = []
    conf_matrix = defaultdict(int)
    tok_universe = set()

    with torch.no_grad():
        for s in tqdm(test_samples, desc="Predicting + rendering"):
            logits     = egat_model(s["node_feats"], s["edge_index"], s["edge_feats"])
            logits_cpu = logits.cpu()
            pred_idx   = logits_cpu.argmax(-1).tolist()
            trues      = s["labels"].cpu().tolist()

            ei         = s["edge_index"].cpu()
            sym_labels = s["sym_labels"]
            sym_cx     = s["sym_cx"]
            N          = len(sym_labels)

            gt_rel_tokens   = [sym_labels[0]] if N > 0 else []
            pred_rel_tokens = [sym_labels[0]] if N > 0 else []
            misclassified   = []

            for k in range(N - 1):
                matches = ((ei[0] == k) & (ei[1] == k+1)).nonzero(as_tuple=False)
                if len(matches) > 0:
                    idx      = matches[0].item()
                    pred_rel = IDX2REL[pred_idx[idx]]
                    true_rel = IDX2REL[trues[idx]] if trues[idx] >= 0 else "?"
                else:
                    pred_rel = "NoRel"; true_rel = "?"
                gt_rel_tokens.extend([true_rel,  sym_labels[k+1]])
                pred_rel_tokens.extend([pred_rel, sym_labels[k+1]])
                if pred_rel != true_rel:
                    misclassified.append(
                        f"{sym_labels[k]}->{sym_labels[k+1]}({true_rel}->{pred_rel})")

            gt_rel_seq   = " ".join(gt_rel_tokens)
            pred_rel_seq = " ".join(pred_rel_tokens)

            inkml_path = os.path.join(args.test_inkml, s["stem"] + ".inkml")
            gt_latex   = extract_gt_latex(inkml_path)
            pred_latex = predicted_to_latex(sym_labels, sym_cx, ei, logits_cpu)

            gt_toks   = tokenize_latex(gt_latex)
            pred_toks = tokenize_latex(pred_latex)
            tok_universe.update(gt_toks); tok_universe.update(pred_toks)

            for op, gt_t, pr_t in levenshtein_ops(gt_toks, pred_toks):
                if op == "equal":
                    conf_matrix[(gt_t, gt_t)] += 1
                elif op == "sub":
                    conf_matrix[(gt_t, pr_t)] += 1
                elif op == "del":
                    conf_matrix[(gt_t, "<DEL>")] += 1; tok_universe.add("<DEL>")
                elif op == "ins":
                    conf_matrix[("<INS>", pr_t)] += 1; tok_universe.add("<INS>")

            rows_sheet1.append({
                "stem"         : s["stem"],
                "gt_latex"     : gt_latex,
                "pred_latex"   : pred_latex,
                "gt_rel"       : gt_rel_seq,
                "pred_rel"     : pred_rel_seq,
                "misclassified": ", ".join(misclassified) if misclassified else "OK",
            })

    specials    = {"<DEL>", "<INS>"}
    conf_labels = (sorted(tok_universe - specials) + sorted(tok_universe & specials))

    print(f"[INFO] Sheet1 rows : {len(rows_sheet1)}")
    print(f"[INFO] Token vocab : {len(conf_labels)} unique tokens")
    print("[INFO] Writing Excel (image embedding may take a moment)...")
    write_excel(rows_sheet1, conf_matrix, conf_labels, args.xlsx_out)
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
