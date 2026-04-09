"""
crohme_egat_train.py
====================
Full training + prediction pipeline integrating all 4 verified steps:

    Step 1: RDP stroke sampling + 4-feature extraction
    Step 2: BiLSTM stroke encoder -> 128-dim symbol embedding
    Step 3: Spatial pair features -> 14-dim per pair
    Step 4: EGAT relation classifier -> 7 relation classes

Relations: Right, NoRel, Sup, Sub, Above, Below, Inside

Reference: arxiv 2511.02288
    "stack of three BLSTM layers with 128 hidden units"
    "EGAT with edge-weighted attention"

Install:
    pip install torch scikit-learn numpy lxml tqdm

Usage:
    python crohme_egat_train.py --mode train --epochs 50
    python crohme_egat_train.py --mode predict
    python crohme_egat_train.py --mode both --epochs 50
"""

import os
import math
import argparse
import random
import numpy as np
from collections import Counter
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
MODEL_PATH      = "crohme_egat.pth"
PRED_OUTPUT     = "egat_predictions.txt"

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

def norm_label(label):
    return LABEL_NORM.get(label, label)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: RDP + 4-feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def rdp(points, epsilon=2.0):
    if len(points) < 3:
        return points
    start, end   = np.array(points[0]), np.array(points[-1])
    line_vec     = end - start
    line_len     = np.linalg.norm(line_vec)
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
    """Returns (N_pts, 4) feature array."""
    all_pts = []
    for s_idx, stroke in enumerate(strokes):
        sampled = rdp(stroke, epsilon)
        for p_idx, pt in enumerate(sampled):
            pen_up = 1.0 if (p_idx == len(sampled)-1 and
                             s_idx < len(strokes)-1) else 0.0
            all_pts.append((pt[0], pt[1], pen_up))

    if len(all_pts) < 2:
        return np.zeros((1,4), dtype=np.float32)

    xs    = [p[0] for p in all_pts]
    ys    = [p[1] for p in all_pts]
    scale = math.hypot(max(max(xs)-min(xs),1.), max(max(ys)-min(ys),1.))

    feats = []
    for i in range(len(all_pts)-1):
        x0,y0,pu0 = all_pts[i]
        x1,y1,_   = all_pts[i+1]
        dx, dy    = x1-x0, y1-y0
        angle     = math.atan2(dy, dx)
        feats.append([math.sin(angle), math.cos(angle),
                      math.hypot(dx,dy)/(scale+1e-6), pu0])
    last = feats[-1].copy(); last[3] = 1.0
    feats.append(last)
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: BiLSTM stroke encoder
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
        """x: (1, seq_len, 4) -> (128,)"""
        _, (h_n, _) = self.lstm(x)
        return torch.cat([h_n[-2,0,:], h_n[-1,0,:]], dim=0)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Spatial pair features
# ─────────────────────────────────────────────────────────────────────────────

def spatial_pair_feature(si, sj, gw, gh):
    """14-dim spatial feature for ordered pair (si -> sj)."""
    dx   = (sj["cx"]-si["cx"]) / (gw+1e-6)
    dy   = (sj["cy"]-si["cy"]) / (gh+1e-6)
    dist = math.hypot(dx, dy)
    ang  = math.atan2(sj["cy"]-si["cy"], sj["cx"]-si["cx"])
    wr   = sj["w"] / (si["w"]+1e-6)
    hr   = sj["h"] / (si["h"]+1e-6)
    ai   = si["w"]*si["h"]; aj = sj["w"]*sj["h"]
    ar   = aj / (ai+1e-6)
    xi1,yi1,xi2,yi2 = si["bbox"]
    xj1,yj1,xj2,yj2 = sj["bbox"]
    ox   = max(0, min(xi2,xj2)-max(xi1,xj1))
    oy   = max(0, min(yi2,yj2)-max(yi1,yj1))
    oa   = ox*oy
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
# STEP 4: EGAT relation classifier
# ─────────────────────────────────────────────────────────────────────────────

class EGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim, n_heads=4, dropout=0.3):
        super().__init__()
        assert out_dim % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = out_dim // n_heads
        self.out_dim  = out_dim
        self.W_node   = nn.Linear(in_dim,       out_dim, bias=False)
        self.W_edge   = nn.Linear(edge_dim,     n_heads, bias=False)
        self.W_attn   = nn.Linear(out_dim*2,    n_heads, bias=False)
        self.W_out    = nn.Linear(out_dim,      out_dim)
        self.dropout  = nn.Dropout(dropout)
        self.norm     = nn.LayerNorm(out_dim)

    def forward(self, h, edge_index, edge_feats):
        N        = h.size(0)
        src, dst = edge_index[0], edge_index[1]
        Wh       = self.W_node(h)

        # attention with edge-feature bias + numerical stability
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
    def __init__(self, node_dim=128, edge_dim=14, hidden=128,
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
        edge_clf_in = hidden*2 + edge_dim
        self.edge_clf = nn.Sequential(
            nn.Linear(edge_clf_in, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2),
            nn.ELU(),
            nn.Linear(hidden//2, n_classes),
        )

    def forward(self, node_feats, edge_index, edge_feats):
        h        = self.node_proj(node_feats)
        for layer in self.egat_layers:
            h    = layer(h, edge_index, edge_feats)
        src, dst = edge_index[0], edge_index[1]
        e_in     = torch.cat([h[src], h[dst], edge_feats], dim=-1)
        return self.edge_clf(e_in)


# ─────────────────────────────────────────────────────────────────────────────
# INKML PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_inkml(filepath):
    try:
        tree = ET.parse(filepath); root = tree.getroot()
    except:
        return None

    raw_traces = {}
    for trace in root.findall("ink:trace", NS):
        tid = trace.attrib.get("id","")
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
        tids    = [tv.attrib.get("traceDataRef","")
                   for tv in sg.findall("ink:traceView", NS)]
        strokes = [raw_traces[t] for t in tids if t in raw_traces]
        if not strokes: continue
        xs = [p[0] for st in strokes for p in st]
        ys = [p[1] for st in strokes for p in st]
        xmin,xmax = min(xs),max(xs)
        ymin,ymax = min(ys),max(ys)
        symbols.append({
            "label"  : label,
            "strokes": strokes,
            "bbox"   : (xmin,ymin,xmax,ymax),
            "cx": (xmin+xmax)/2, "cy": (ymin+ymax)/2,
            "w" : max(xmax-xmin,1), "h": max(ymax-ymin,1),
        })
    symbols.sort(key=lambda s: s["cx"])
    return symbols


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FILE PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_label_file(label_file):
    mapping = {}
    with open(label_file,"r",encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if "\t" in line: p,r = line.split("\t",1)
            else:
                parts = line.split(None,1)
                if len(parts)<2: continue
                p,r = parts
            stem = os.path.splitext(os.path.basename(p.strip()))[0]
            mapping[stem] = r.strip()
    return mapping


def parse_relation_string(rel_str):
    tokens  = rel_str.strip().split()
    syms    = [norm_label(t) for t in tokens[0::2]]
    rels    = tokens[1::2]
    return syms, [(k, rels[k], k+1) for k in range(len(rels))]


def align_to_txt(symbols, txt_syms):
    n    = min(len(txt_syms), len(symbols))
    syms = symbols[:n]; txt = txt_syms[:n]
    used = [False]*len(syms); aligned = []
    for ts in txt:
        found = next((i for i,s in enumerate(syms)
                      if not used[i] and s["label"]==ts), None)
        if found is None:
            found = next((i for i in range(len(syms)) if not used[i]), None)
        if found is not None:
            aligned.append(syms[found]); used[found]=True
    return aligned


# ─────────────────────────────────────────────────────────────────────────────
# DATASET BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_sample(symbols, pairs, lstm_model, device, training=False):
    """Build tensors for one expression.
    training=True  -> BiLSTM gradients tracked (joint training)
    training=False -> no_grad (dataset pre-building / inference)
    """
    N = len(symbols)
    if N < 2: return None

    # Step 2: BiLSTM embeddings
    embeddings = []
    for sym in symbols:
        feats = extract_stroke_features(sym["strokes"])
        x     = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
        if training:
            emb = lstm_model(x)
        else:
            with torch.no_grad():
                emb = lstm_model(x)
        embeddings.append(emb)
    node_feats = torch.stack(embeddings)   # (N,128)

    # Step 3: spatial pair features + labels
    cxs = [s["cx"] for s in symbols]
    cys = [s["cy"] for s in symbols]
    gw  = max(cxs)-min(cxs)+1
    gh  = max(cys)-min(cys)+1

    gt_lookup = {}
    for si,rel,ti in pairs:
        rk = rel.strip()
        for r in ALL_RELATIONS:
            if r.lower()==rk.lower(): rk=r; break
        if rk in REL2IDX and si<N and ti<N:
            gt_lookup[(si,ti)] = REL2IDX[rk]

    src_list=[]; tgt_list=[]; ef_list=[]; lbl_list=[]
    for i in range(N):
        for j in range(N):
            if i==j: continue
            src_list.append(i); tgt_list.append(j)
            ef_list.append(spatial_pair_feature(symbols[i],symbols[j],gw,gh))
            lbl_list.append(gt_lookup.get((i,j),-1))

    edge_index  = torch.tensor([src_list,tgt_list], dtype=torch.long).to(device)
    edge_feats  = torch.tensor(np.stack(ef_list), dtype=torch.float32).to(device)
    labels      = torch.tensor(lbl_list, dtype=torch.long).to(device)

    # only keep if at least one labelled pair
    if int((labels>=0).sum()) == 0: return None

    return {"node_feats":node_feats, "edge_index":edge_index,
            "edge_feats":edge_feats, "labels":labels, "stem":"",
            "sym_labels" : [s["label"] for s in symbols],
            "symbols_raw": symbols}   # kept for joint training recomputation


def build_dataset(inkml_dir, label_file, lstm_model, device, desc="Building"):
    label_map = parse_label_file(label_file)
    stems     = list(label_map.keys())
    samples   = []
    skip_single = skip_parse = skip_small = 0

    for stem in tqdm(stems, desc=desc):
        rel_str = label_map[stem]
        txt_syms, pairs = parse_relation_string(rel_str)
        if not pairs: skip_single+=1; continue

        path    = os.path.join(inkml_dir, stem+".inkml")
        if not os.path.isfile(path): skip_parse+=1; continue

        symbols = parse_inkml(path)
        if not symbols: skip_parse+=1; continue

        symbols = align_to_txt(symbols, txt_syms)
        if len(symbols)<2: skip_small+=1; continue

        # truncate pairs to valid indices
        N     = len(symbols)
        pairs = [(s,r,t) for s,r,t in pairs if s<N and t<N]
        if not pairs: skip_small+=1; continue

        try:
            sample = build_sample(symbols, pairs, lstm_model, device)
        except Exception:
            skip_parse+=1; continue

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
    for i,r in enumerate(ALL_RELATIONS):
        print(f"    {r:8s}: count={int(counts[i]):6d}  weight={weights[i]:.3f}")
    return torch.tensor(weights, dtype=torch.float32).to(device)


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # models
    lstm_model = StrokeBiLSTM(4, 64, 3, 0.3).to(device)
    egat_model = EGATRelationClassifier(128,14,128,4,2,7,0.3).to(device)
    lstm_model.train()  # Joint training: BiLSTM learns symbol identity

    print(f"[INFO] BiLSTM params : {sum(p.numel() for p in lstm_model.parameters()):,}")
    print(f"[INFO] EGAT params   : {sum(p.numel() for p in egat_model.parameters()):,}")
    total_params = sum(p.numel() for p in lstm_model.parameters()) +                    sum(p.numel() for p in egat_model.parameters())
    print(f"[INFO] Total params  : {total_params:,}")

    # build dataset
    print("[INFO] Building train dataset (this may take several minutes)...")
    train_data = build_dataset(args.inkml_dir, args.label_file,
                               lstm_model, device, "Train")

    # class weights
    weights   = compute_class_weights(train_data, device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    # optimiser — jointly train BiLSTM + EGAT
    # BiLSTM uses lower lr (fine-tuning) — EGAT uses full lr
    optimizer = Adam([
        {"params": lstm_model.parameters(), "lr": args.lr * 0.1},
        {"params": egat_model.parameters(), "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.5)

    print(f"[INFO] Training {len(train_data)} expressions for {args.epochs} epochs...")

    best_acc  = 0.0
    best_epoch= 0

    for epoch in range(1, args.epochs+1):
        egat_model.train()
        total_loss = 0.0
        correct = total = 0
        random.shuffle(train_data)

        for s in train_data:
            # Recompute BiLSTM embeddings with gradients (joint training)
            symbols_raw = s["symbols_raw"]
            ei          = s["edge_index"]
            ef          = s["edge_feats"]
            lbl         = s["labels"]

            mask = lbl >= 0
            if mask.sum() == 0: continue

            optimizer.zero_grad()
            lstm_model.train()

            # recompute node features with gradient tracking
            embeddings = []
            for sym in symbols_raw:
                feats = extract_stroke_features(sym["strokes"])
                x     = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
                emb   = lstm_model(x)
                embeddings.append(emb)
            nf = torch.stack(embeddings)

            logits = egat_model(nf, ei, ef)

            loss = criterion(logits[mask], lbl[mask])

            # skip NaN loss
            if not torch.isfinite(loss): continue

            loss.backward()
            nn.utils.clip_grad_norm_(egat_model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds       = logits[mask].argmax(-1)
            correct    += (preds == lbl[mask]).sum().item()
            total      += int(mask.sum())

        scheduler.step()
        acc = correct / (total + 1e-9) * 100

        print(f"  Epoch {epoch:3d}/{args.epochs}"
              f" | Loss: {total_loss/max(len(train_data),1):.4f}"
              f" | Acc: {acc:.2f}%")

        if acc > best_acc:
            best_acc   = acc
            best_epoch = epoch
            torch.save({
                "lstm_state": lstm_model.state_dict(),
                "egat_state": egat_model.state_dict(),
                "epoch"     : epoch,
                "acc"       : acc,
                "joint"     : True,   # flag: both models trained jointly
            }, args.model_path)
            print(f"    ✓ Saved best model (acc={acc:.2f}%)")

    print(f"\n[INFO] Training complete. Best: epoch={best_epoch} acc={best_acc:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(args.model_path):
        print(f"[ERROR] Model not found: {args.model_path}. Run --mode train first.")
        return

    checkpoint = torch.load(args.model_path, map_location=device)

    lstm_model = StrokeBiLSTM(4,64,3,0.3).to(device)
    egat_model = EGATRelationClassifier(128,14,128,4,2,7,0.3).to(device)
    lstm_model.load_state_dict(checkpoint["lstm_state"])
    egat_model.load_state_dict(checkpoint["egat_state"])
    lstm_model.eval(); egat_model.eval()

    print(f"[INFO] Loaded model from epoch {checkpoint['epoch']}"
          f" (train acc={checkpoint['acc']:.2f}%)")

    print("[INFO] Building test dataset...")
    test_data = build_dataset(args.test_inkml, args.test_label,
                              lstm_model, device, "Test")

    all_preds=[]; all_true=[]; results=[]

    with torch.no_grad():
        for s in tqdm(test_data, desc="Predicting"):
            logits = egat_model(s["node_feats"], s["edge_index"], s["edge_feats"])
            preds  = logits.argmax(-1).cpu().tolist()
            trues  = s["labels"].cpu().tolist()
            mask   = [i for i,l in enumerate(trues) if l>=0]

            all_preds.extend([preds[i] for i in mask])
            all_true.extend( [trues[i] for i in mask])

            # rebuild symbol+relation interleaved string (same format as GT)
            # format: sym0 rel01 sym1 rel12 sym2 ...
            ei        = s["edge_index"].cpu()
            sym_labels= s["sym_labels"]   # list of symbol label strings
            N         = len(sym_labels)

            output_tokens = [sym_labels[0]] if N > 0 else []
            for k in range(N-1):
                # find edge k->k+1 in edge_index
                matches = ((ei[0]==k) & (ei[1]==k+1)).nonzero(as_tuple=False)
                if len(matches) > 0:
                    rel = IDX2REL[preds[matches[0].item()]]
                else:
                    rel = "NoRel"
                output_tokens.append(rel)
                if k+1 < N:
                    output_tokens.append(sym_labels[k+1])

            results.append(f"{s['stem']}\t{' '.join(output_tokens)}")

    # save predictions
    with open(args.output,"w",encoding="utf-8") as f:
        f.write("\n".join(results))
    print(f"[INFO] Predictions saved to {args.output}")

    # evaluation
    if all_true:
        print("\n[INFO] Classification Report:")
        print(classification_report(all_true, all_preds,
              target_names=ALL_RELATIONS, digits=4, zero_division=0))
        acc = sum(p==t for p,t in zip(all_preds,all_true))/len(all_true)*100
        print(f"Overall Accuracy: {acc:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CROHME EGAT Relation Classifier — Steps 1-4 integrated"
    )
    parser.add_argument("--mode",       choices=["train","predict","both"], default="both")
    parser.add_argument("--inkml_dir",  default=TRAIN_INKML_DIR)
    parser.add_argument("--label_file", default=TRAIN_LABEL)
    parser.add_argument("--test_inkml", default=TEST_INKML_DIR)
    parser.add_argument("--test_label", default=TEST_LABEL)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--output",     default=PRED_OUTPUT)
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--lr",         type=float, default=1e-3)
    args = parser.parse_args()

    if args.mode in ("train","both"):
        train(args)
    if args.mode in ("predict","both"):
        predict(args)


if __name__ == "__main__":
    main()
