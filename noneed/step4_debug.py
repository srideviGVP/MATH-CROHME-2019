"""
step4_debug.py
==============
STEP 4: EGAT Relation Classifier
Based on: arxiv 2511.02288

Full pipeline per expression:
    Step1: RDP sampling + 4 features per point
    Step2: BiLSTM encodes each symbol -> 128-dim embedding
    Step3: Spatial pair features -> 14-dim per pair
    Step4: EGAT classifies each pair -> 7 relation classes

Input per expression:
    node_feats  : (N, 128)   BiLSTM embeddings
    edge_index  : (2, E)     all N*(N-1) pairs
    edge_feats  : (E, 14)    spatial features
    labels      : (E,)       ground-truth relation indices (-1 = unknown)

Output:
    logits      : (E, 7)     one score per relation per pair
    predictions : (E,)       argmax of logits

Checks:
    - logits shape (E, 7)
    - no NaN/Inf
    - predictions are valid relation indices [0..6]
    - loss is computable on labelled pairs
    - forward pass runs without error

Run:
    python step4_debug.py
"""

import os
import math
import numpy as np
import xml.etree.ElementTree as ET
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── PATHS ───────────────────────────────────────────────────────────────────
INKML_FILE = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train\MfrDB2882.inkml"
LABEL_FILE = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_train.txt"
INKML_DIR  = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
# ────────────────────────────────────────────────────────────────────────────

NS             = {"ink": "http://www.w3.org/2003/InkML"}
WRAPPER_LABELS = {
    "Segmentation","Connected Strk","From ITF",
    "by hand","By Hand","segmentation","connected strk","from itf"
}
ALL_RELATIONS  = ["Right","NoRel","Sup","Sub","Above","Below","Inside"]
REL2IDX        = {r:i for i,r in enumerate(ALL_RELATIONS)}
LABEL_NORM     = {"COMMA": ","}

def norm_label(label):
    return LABEL_NORM.get(label, label)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: RDP + 4 features  (reused from step1_debug)
# ─────────────────────────────────────────────────────────────────────────────

def rdp(points, epsilon=2.0):
    if len(points) < 3:
        return points
    start, end = np.array(points[0]), np.array(points[-1])
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)
    max_dist = max_idx = 0
    for i in range(1, len(points)-1):
        pt = np.array(points[i])
        dist = (np.linalg.norm(pt-start) if line_len == 0
                else abs(line_vec[0]*(start[1]-pt[1]) - line_vec[1]*(start[0]-pt[0])) / line_len)
        if dist > max_dist:
            max_dist, max_idx = dist, i
    if max_dist > epsilon:
        return rdp(points[:max_idx+1], epsilon)[:-1] + rdp(points[max_idx:], epsilon)
    return [points[0], points[-1]]


def extract_stroke_features(strokes, epsilon=2.0):
    all_pts = []
    for s_idx, stroke in enumerate(strokes):
        for p_idx, pt in enumerate(rdp(stroke, epsilon)):
            pen_up = 1.0 if p_idx == len(rdp(stroke, epsilon))-1 and s_idx < len(strokes)-1 else 0.0
            all_pts.append((pt[0], pt[1], pen_up))
    if len(all_pts) < 2:
        return np.zeros((1,4), dtype=np.float32)
    xs    = [p[0] for p in all_pts]
    ys    = [p[1] for p in all_pts]
    scale = math.hypot(max(max(xs)-min(xs),1.), max(max(ys)-min(ys),1.))
    feats = []
    for i in range(len(all_pts)-1):
        x0,y0,pu0 = all_pts[i]; x1,y1,_ = all_pts[i+1]
        dx,dy  = x1-x0, y1-y0
        angle  = math.atan2(dy,dx)
        feats.append([math.sin(angle), math.cos(angle),
                      math.hypot(dx,dy)/(scale+1e-6), pu0])
    last = feats[-1].copy(); last[3] = 1.0; feats.append(last)
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: BiLSTM encoder  (reused from step2_debug)
# ─────────────────────────────────────────────────────────────────────────────

class StrokeBiLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, num_layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers>1 else 0.)
        self.out_dim = hidden_size * 2  # 128

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return torch.cat([h_n[-2,0,:], h_n[-1,0,:]], dim=0)  # (128,)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Spatial pair features  (reused from step3_debug)
# ─────────────────────────────────────────────────────────────────────────────

def spatial_pair_feature(si, sj, gw, gh):
    dx   = (sj["cx"]-si["cx"])/(gw+1e-6)
    dy   = (sj["cy"]-si["cy"])/(gh+1e-6)
    dist = math.hypot(dx, dy)
    ang  = math.atan2(sj["cy"]-si["cy"], sj["cx"]-si["cx"])
    wr   = sj["w"]/(si["w"]+1e-6)
    hr   = sj["h"]/(si["h"]+1e-6)
    ai   = si["w"]*si["h"]; aj = sj["w"]*sj["h"]
    ar   = aj/(ai+1e-6)
    xi1,yi1,xi2,yi2 = si["bbox"]; xj1,yj1,xj2,yj2 = sj["bbox"]
    ox   = max(0, min(xi2,xj2)-max(xi1,xj1))
    oy   = max(0, min(yi2,yj2)-max(yi1,yj1))
    oa   = ox*oy
    return np.array([
        dx, dy, dist, math.sin(ang), math.cos(ang),
        wr, hr, ar,
        ox/(min(si["w"],sj["w"])+1e-6),
        oy/(min(si["h"],sj["h"])+1e-6),
        oa/(ai+1e-6), oa/(aj+1e-6),
        (sj["cx"]-si["cx"])/(si["w"]+1e-6),
        (sj["cy"]-si["cy"])/(si["h"]+1e-6),
    ], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: EGAT RELATION CLASSIFIER
# Based on: arxiv 2511.02288 - Edge-weighted Graph Attention Network
#
# Architecture:
#   node_feats (N,128) + edge_feats (E,14)
#   -> 2x EGAT layers (node messages weighted by edge features)
#   -> edge MLP classifier
#   -> logits (E, 7)
# ─────────────────────────────────────────────────────────────────────────────

class EGATLayer(nn.Module):
    """
    Single Edge-weighted Graph Attention layer.
    Each node aggregates messages from neighbours,
    weighted by attention scores that incorporate EDGE features.

    Input:
        h          : (N, in_dim)   node features
        edge_index : (2, E)        [src, dst]
        edge_feats : (E, edge_dim) edge features
    Output:
        h_new      : (N, out_dim)  updated node features
    """
    def __init__(self, in_dim, out_dim, edge_dim, n_heads=4, dropout=0.3):
        super().__init__()
        assert out_dim % n_heads == 0
        self.n_heads  = n_heads
        self.head_dim = out_dim // n_heads
        self.out_dim  = out_dim

        self.W_node   = nn.Linear(in_dim,   out_dim, bias=False)
        self.W_edge   = nn.Linear(edge_dim, n_heads, bias=False)  # edge -> attention bias
        self.W_attn   = nn.Linear(out_dim * 2, n_heads, bias=False)
        self.W_out    = nn.Linear(out_dim, out_dim)
        self.dropout  = nn.Dropout(dropout)
        self.norm     = nn.LayerNorm(out_dim)

    def forward(self, h, edge_index, edge_feats):
        N = h.size(0)
        src, dst = edge_index[0], edge_index[1]

        Wh = self.W_node(h)                           # (N, out_dim)

        # attention logits: concat src+dst node features
        cat = torch.cat([Wh[src], Wh[dst]], dim=-1)   # (E, out_dim*2)
        e   = self.W_attn(cat)                         # (E, n_heads)

        # add edge-feature bias
        e   = e + self.W_edge(edge_feats)              # (E, n_heads)
        e   = F.leaky_relu(e, 0.2)

        # softmax per dst node — with numerical stability
        # clamp before exp to prevent overflow (large graphs / random weights)
        e = e - e.detach().max()                       # shift for stability
        e = torch.clamp(e, min=-20.0, max=20.0)        # hard clamp
        alpha     = torch.zeros(N, self.n_heads, device=h.device)
        alpha_exp = e.exp()
        alpha.index_add_(0, dst, alpha_exp)
        alpha_norm = alpha_exp / (alpha[dst] + 1e-9)   # (E, n_heads)
        alpha_norm = self.dropout(alpha_norm)           # (E, n_heads)

        # aggregate
        Wh_src   = Wh[src].view(-1, self.n_heads, self.head_dim)  # (E, H, D)
        weighted = alpha_norm.unsqueeze(-1) * Wh_src               # (E, H, D)
        agg      = torch.zeros(N, self.n_heads, self.head_dim, device=h.device)
        agg.index_add_(0, dst, weighted)
        h_new    = agg.view(N, self.out_dim)           # (N, out_dim)

        # residual + norm
        h_new = self.norm(F.elu(self.W_out(h_new)) + h)
        return h_new


class EGATRelationClassifier(nn.Module):
    """
    Full EGAT model for relation classification.

    Input:
        node_feats : (N, 128)  BiLSTM embeddings from Step 2
        edge_index : (2, E)
        edge_feats : (E, 14)   spatial features from Step 3

    Output:
        logits     : (E, 7)    one score per relation class
    """
    def __init__(self, node_dim=128, edge_dim=14, hidden=128,
                 n_heads=4, n_layers=2, n_classes=7, dropout=0.3):
        super().__init__()

        # node projection to hidden dim
        self.node_proj = nn.Sequential(
            nn.Linear(node_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ELU(),
        )

        # EGAT layers
        self.egat_layers = nn.ModuleList([
            EGATLayer(hidden, hidden, edge_dim, n_heads, dropout)
            for _ in range(n_layers)
        ])

        # edge MLP classifier
        # input: concat(src_node, dst_node, edge_feat) = hidden*2 + edge_dim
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
        h   = self.node_proj(node_feats)              # (N, hidden)

        for layer in self.egat_layers:
            h = layer(h, edge_index, edge_feats)      # (N, hidden)

        src, dst = edge_index[0], edge_index[1]
        e_in = torch.cat([h[src], h[dst], edge_feats], dim=-1)  # (E, hidden*2+14)
        return self.edge_clf(e_in)                    # (E, 7)


# ─────────────────────────────────────────────────────────────────────────────
# INKML + LABEL PARSERS (complete pipeline)
# ─────────────────────────────────────────────────────────────────────────────

def parse_label_file(label_file):
    mapping = {}
    with open(label_file,"r",encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if "\t" in line:
                p,r = line.split("\t",1)
            else:
                parts = line.split(None,1)
                if len(parts)<2: continue
                p,r = parts
            stem = os.path.splitext(os.path.basename(p.strip()))[0]
            mapping[stem] = r.strip()
    return mapping


def parse_relation_string(rel_str):
    tokens = rel_str.strip().split()
    syms   = [norm_label(t) for t in tokens[0::2]]
    rels   = tokens[1::2]
    return syms, [(k, rels[k], k+1) for k in range(len(rels))]


def parse_inkml_full(filepath):
    """Returns list of symbol dicts with strokes and bbox."""
    try:
        tree = ET.parse(filepath); root = tree.getroot()
    except:
        return None

    raw_traces = {}
    for trace in root.findall("ink:trace",NS):
        tid = trace.attrib.get("id","")
        pts = []
        for tok in (trace.text or "").strip().split(","):
            p = tok.strip().split()
            if len(p)>=2:
                try: pts.append((int(float(p[0])),int(float(p[1]))))
                except: pass
        if pts: raw_traces[tid] = pts

    sym_groups = []
    for tg in root.findall("ink:traceGroup",NS):
        ann   = tg.find("ink:annotation",NS)
        label = (ann.text or "").strip() if ann is not None else ""
        if label in WRAPPER_LABELS:
            ch = tg.findall("ink:traceGroup",NS)
            if ch: sym_groups = ch; break
    if not sym_groups:
        for tg in root.findall("ink:traceGroup",NS):
            ann   = tg.find("ink:annotation",NS)
            label = (ann.text or "").strip() if ann is not None else ""
            tvs   = tg.findall("ink:traceView",NS)
            if tvs and label not in WRAPPER_LABELS:
                sym_groups.append(tg)

    symbols = []
    for sg in sym_groups:
        ann     = sg.find("ink:annotation",NS)
        label   = (ann.text or "?").strip() if ann is not None else "?"
        tids    = [tv.attrib.get("traceDataRef","") for tv in sg.findall("ink:traceView",NS)]
        strokes = [raw_traces[t] for t in tids if t in raw_traces]
        if not strokes: continue
        xs = [p[0] for st in strokes for p in st]
        ys = [p[1] for st in strokes for p in st]
        xmin,xmax,ymin,ymax = min(xs),max(xs),min(ys),max(ys)
        symbols.append({
            "label"  : label,
            "strokes": strokes,
            "bbox"   : (xmin,ymin,xmax,ymax),
            "cx"     : (xmin+xmax)/2,
            "cy"     : (ymin+ymax)/2,
            "w"      : max(xmax-xmin,1),
            "h"      : max(ymax-ymin,1),
        })
    symbols.sort(key=lambda s: s["cx"])
    return symbols


def align_to_txt(symbols, txt_syms):
    n    = min(len(txt_syms), len(symbols))
    syms = symbols[:n]; txt = txt_syms[:n]
    used = [False]*len(syms); aligned = []
    for ts in txt:
        found = next((i for i,s in enumerate(syms) if not used[i] and s["label"]==ts), None)
        if found is None:
            found = next((i for i in range(len(syms)) if not used[i]), None)
        if found is not None:
            aligned.append(syms[found]); used[found]=True
    return aligned


def build_expression_tensors(symbols, pairs, lstm_model, device):
    """
    Run Steps 1-3 and return tensors ready for EGAT.
    Returns:
        node_feats : (N,128)
        edge_index : (2,E)
        edge_feats : (E,14)
        labels     : (E,)    -1 = unlabelled
    """
    N = len(symbols)

    # Step 2: BiLSTM embeddings
    embeddings = []
    for sym in symbols:
        feats = extract_stroke_features(sym["strokes"])
        x     = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = lstm_model(x)
        embeddings.append(emb)
    node_feats = torch.stack(embeddings)              # (N,128)

    # Step 3: spatial pair features
    cxs = [s["cx"] for s in symbols]
    cys = [s["cy"] for s in symbols]
    gw  = max(cxs)-min(cxs)+1
    gh  = max(cys)-min(cys)+1

    gt_lookup = {}
    for si,rel,ti in pairs:
        rk = rel.strip()
        for r in ALL_RELATIONS:
            if r.lower()==rk.lower(): rk=r; break
        if rk in REL2IDX:
            gt_lookup[(si,ti)] = REL2IDX[rk]

    src_list=[]; tgt_list=[]; ef_list=[]; lbl_list=[]
    for i in range(N):
        for j in range(N):
            if i==j: continue
            src_list.append(i); tgt_list.append(j)
            ef_list.append(spatial_pair_feature(symbols[i],symbols[j],gw,gh))
            lbl_list.append(gt_lookup.get((i,j),-1))

    edge_index = torch.tensor([src_list,tgt_list], dtype=torch.long).to(device)
    edge_feats = torch.tensor(np.stack(ef_list), dtype=torch.float32).to(device)
    labels     = torch.tensor(lbl_list, dtype=torch.long).to(device)

    return node_feats, edge_index, edge_feats, labels


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DEBUG
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("="*65)
    print("STEP 4 DEBUG: EGAT Relation Classifier")
    print("="*65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # init models
    lstm_model = StrokeBiLSTM(4,64,3,0.3).to(device).eval()
    egat_model = EGATRelationClassifier(128,14,128,4,2,7,0.3).to(device)

    print(f"BiLSTM params : {sum(p.numel() for p in lstm_model.parameters()):,}")
    print(f"EGAT params   : {sum(p.numel() for p in egat_model.parameters()):,}")
    print(f"Total params  : {sum(p.numel() for p in list(lstm_model.parameters())+list(egat_model.parameters())):,}\n")

    # load data
    label_map = parse_label_file(LABEL_FILE)
    stem      = os.path.splitext(os.path.basename(INKML_FILE))[0]
    rel_str   = label_map.get(stem,"")
    txt_syms, pairs = parse_relation_string(rel_str)

    symbols   = parse_inkml_full(INKML_FILE)
    symbols   = align_to_txt(symbols, txt_syms)

    print(f"File    : {stem}")
    print(f"Symbols : {[s['label'] for s in symbols]}")
    print(f"Pairs   : {len(pairs)} ground-truth")
    print(f"N       : {len(symbols)}  E = {len(symbols)*(len(symbols)-1)}\n")

    # build tensors
    node_feats, edge_index, edge_feats, labels = \
        build_expression_tensors(symbols, pairs, lstm_model, device)

    print(f"node_feats : {tuple(node_feats.shape)}  (expect ({len(symbols)},128))")
    print(f"edge_index : {tuple(edge_index.shape)}")
    print(f"edge_feats : {tuple(edge_feats.shape)}")
    print(f"labels     : {tuple(labels.shape)}  labelled={int((labels>=0).sum())}\n")

    # forward pass
    egat_model.train()
    logits = egat_model(node_feats, edge_index, edge_feats)
    preds  = logits.argmax(dim=-1)
    E      = edge_feats.shape[0]

    print(f"{'─'*65}")
    print("STEP 4 OUTPUT CHECKS:")
    all_ok = True

    def check(name, cond, detail=""):
        nonlocal all_ok
        icon = "✓" if cond else "✗"
        print(f"  {icon} {name}" + (f": {detail}" if detail else ""))
        if not cond: all_ok = False

    check("logits shape (E,7)",      logits.shape == (E,7),      str(tuple(logits.shape)))
    check("preds shape (E,)",        preds.shape  == (E,),       str(tuple(preds.shape)))
    check("no NaN in logits",        torch.all(torch.isfinite(logits)).item())
    check("preds in [0..6]",         int(preds.min())>=0 and int(preds.max())<=6,
          f"min={int(preds.min())} max={int(preds.max())}")

    # loss on labelled pairs
    labelled_mask = labels >= 0
    n_labelled    = int(labelled_mask.sum())
    if n_labelled > 0:
        loss = F.cross_entropy(logits[labelled_mask], labels[labelled_mask])
        check("loss is finite",      torch.isfinite(loss).item(), f"loss={loss.item():.4f}")
        check("loss > 0",            loss.item() > 0)
        print(f"\n  Initial loss (random weights): {loss.item():.4f}")
        print(f"  Expected ~log(7) = {math.log(7):.4f}  (random chance baseline)")
        diff = abs(loss.item() - math.log(7))
        check("loss near log(7)",    diff < 1.0,
              f"|loss - log7| = {diff:.4f}  (< 1.0 means random init is correct)")

    # show predictions vs ground truth
    print(f"\n{'─'*65}")
    print("Labelled pairs — prediction vs ground truth:")
    print(f"  {'Pair':<25} {'GT':>8} {'Pred':>8}")
    for idx in range(E):
        if labels[idx] >= 0:
            si = int(edge_index[0,idx])
            ti = int(edge_index[1,idx])
            gt = ALL_RELATIONS[int(labels[idx])]
            pr = ALL_RELATIONS[int(preds[idx])]
            match = "✓" if gt==pr else "✗"
            print(f"  [{si}]{symbols[si]['label']:6s}→[{ti}]{symbols[ti]['label']:6s}"
                  f"  GT={gt:8s}  Pred={pr:8s} {match}")

    # prediction distribution
    pred_counts = {}
    for p in preds.cpu().tolist():
        pred_counts[ALL_RELATIONS[p]] = pred_counts.get(ALL_RELATIONS[p],0)+1
    print(f"\n{'─'*65}")
    print("Prediction distribution (random weights — should be somewhat uniform):")
    for rel in ALL_RELATIONS:
        cnt = pred_counts.get(rel,0)
        bar = "█" * int(cnt/E*40)
        print(f"  {rel:8s}: {cnt:3d} ({100*cnt/E:.1f}%) {bar}")

    print(f"\n{'='*65}")
    if all_ok:
        print("ALL CHECKS PASSED - Step 4 forward pass is correct")
        print("Ready to build full training loop")
    else:
        print("SOME CHECKS FAILED")
    print("="*65)


# ─────────────────────────────────────────────────────────────────────────────
# BATCH VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def batch_verify_step4(inkml_dir, label_file, lstm_model, egat_model,
                        device, n_per_type=10):
    import random; random.seed(42)

    label_map = parse_label_file(label_file)
    files     = [f for f in os.listdir(inkml_dir) if f.endswith('.inkml')]

    categories = {}
    for fname in files:
        path = os.path.join(inkml_dir, fname)
        try:
            root = ET.parse(path).getroot()
            for tg in root.findall("ink:traceGroup",NS):
                ann   = tg.find("ink:annotation",NS)
                label = (ann.text or "NO_ANN").strip() if ann is not None else "NO_ANN"
                categories.setdefault(label,[]).append(fname)
                break
        except: pass

    print(f"\nTesting {n_per_type} files per category...")
    total = ok = fail = 0
    fail_details = []

    for cat, flist in sorted(categories.items()):
        sample   = random.sample(flist, min(n_per_type, len(flist)))
        cat_ok = cat_fail = 0

        for fname in sample:
            stem = fname.replace('.inkml','')
            if stem not in label_map: continue
            rel_str = label_map[stem]
            txt_syms, pairs = parse_relation_string(rel_str)
            if not pairs: continue

            path    = os.path.join(inkml_dir, fname)
            symbols = parse_inkml_full(path)
            if not symbols: continue
            symbols = align_to_txt(symbols, txt_syms)
            if len(symbols) < 2: continue

            total += 1
            try:
                nf, ei, ef, lbl = build_expression_tensors(
                    symbols, pairs, lstm_model, device)

                # check node_feats before EGAT
                nf_ok = torch.all(torch.isfinite(nf)).item()
                ef_ok = torch.all(torch.isfinite(ef)).item()
                if not nf_ok:
                    fail += 1; cat_fail += 1
                    fail_details.append((fname,"NAN_IN_NODE_FEATS",
                        f"NaN:{int(torch.isnan(nf).sum())} Inf:{int(torch.isinf(nf).sum())}"))
                    continue
                if not ef_ok:
                    fail += 1; cat_fail += 1
                    fail_details.append((fname,"NAN_IN_EDGE_FEATS",
                        f"NaN:{int(torch.isnan(ef).sum())} Inf:{int(torch.isinf(ef).sum())}"))
                    continue

                logits = egat_model(nf, ei, ef)
                preds  = logits.argmax(-1)
                E      = ef.shape[0]

                if logits.shape != (E,7):
                    fail += 1; cat_fail += 1
                    fail_details.append((fname,"SHAPE",str(tuple(logits.shape))))
                    continue
                if not torch.all(torch.isfinite(logits)).item():
                    fail += 1; cat_fail += 1
                    fail_details.append((fname,"NAN_IN_LOGITS",
                        f"NaN:{int(torch.isnan(logits).sum())}"))
                    continue
                if int(preds.min())<0 or int(preds.max())>6:
                    fail += 1; cat_fail += 1
                    fail_details.append((fname,"PRED_RANGE",
                        f"min={int(preds.min())} max={int(preds.max())}"))
                    continue

                ok += 1; cat_ok += 1

            except Exception as e:
                import traceback
                fail += 1; cat_fail += 1
                fail_details.append((fname,"EXCEPTION",
                    traceback.format_exc().strip().split("\n")[-1][:80]))

        print(f"  '{cat}': tested {len(sample)} files  OK={cat_ok}  FAIL={cat_fail}")

    print(f"\n{'='*65}")
    print(f"BATCH STEP 4 SUMMARY")
    print(f"  Total expressions: {total}")
    print(f"  OK               : {ok}")
    print(f"  FAIL             : {fail}")
    if fail_details:
        print(f"\n  FAILURES:")
        for f,r,d in fail_details[:10]:
            print(f"    {f} | {r} | {d}")
    else:
        print(f"\n  ALL PASSED - Step 4 verified across all file types")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm_model = StrokeBiLSTM(4,64,3,0.3).to(device).eval()
    egat_model = EGATRelationClassifier(128,14,128,4,2,7,0.3).to(device)

    print("\n" + "="*65)
    print("BATCH VERIFICATION - STEP 4 ACROSS ALL FILE TYPES")
    print("="*65)
    batch_verify_step4(INKML_DIR, LABEL_FILE, lstm_model, egat_model, device, n_per_type=10)
