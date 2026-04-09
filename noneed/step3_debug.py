"""
step3_debug.py
==============
STEP 3 ONLY: Spatial Pair Feature Extraction
Based on: arxiv 2511.02288 - spatial dependencies between symbols

For every ordered pair (i -> j) of symbols in an expression:
    Compute 14-dim spatial feature vector capturing:
    1.  delta_cx_norm     - normalised horizontal centre distance
    2.  delta_cy_norm     - normalised vertical centre distance
    3.  distance_norm     - euclidean distance between centres (normalised)
    4.  angle_sin         - sin of angle from i to j
    5.  angle_cos         - cos of angle from i to j
    6.  width_ratio       - j.w / i.w
    7.  height_ratio      - j.h / i.h
    8.  area_ratio        - j.area / i.area
    9.  overlap_x         - horizontal overlap ratio
    10. overlap_y         - vertical overlap ratio
    11. containment_i     - fraction of i's area overlapped by j
    12. containment_j     - fraction of j's area overlapped by i
    13. cx_in_iwidths     - delta_cx / i.w  (offset in units of i's width)
    14. cy_in_iheights    - delta_cy / i.h  (offset in units of i's height)

Output per expression:
    edge_index : (2, E)   where E = N*(N-1) ordered pairs
    edge_feats : (E, 14)
    pair_labels: (E,)     ground-truth relation index (from label file)

Run:
    python step3_debug.py

Expected:
    For 7 symbols: E = 7*6 = 42 pairs
    edge_feats shape: (42, 14)
    All features in expected ranges
    Pair labels correctly aligned with pairs
"""

import os
import math
import numpy as np
import xml.etree.ElementTree as ET

# ── CHANGE THESE ────────────────────────────────────────────────────────────
INKML_FILE   = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train\MfrDB2882.inkml"
LABEL_FILE   = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_train.txt"
INKML_DIR    = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
# ────────────────────────────────────────────────────────────────────────────

NS = {"ink": "http://www.w3.org/2003/InkML"}
WRAPPER_LABELS = {
    "Segmentation", "Connected Strk", "From ITF",
    "by hand", "By Hand", "segmentation", "connected strk", "from itf"
}

ALL_RELATIONS = ["Right", "NoRel", "Sup", "Sub", "Above", "Below", "Inside"]

LABEL_NORM = {"COMMA": ","}
def norm_label(label):
    return LABEL_NORM.get(label, label)

REL2IDX = {r: i for i, r in enumerate(ALL_RELATIONS)}

# ─────────────────────────────────────────────────────────────────────────────
# REUSE: inkml parser (from Step 1/2) - returns symbols with bbox
# ─────────────────────────────────────────────────────────────────────────────

def parse_inkml_symbols(filepath):
    """
    Returns list of symbols sorted left-to-right:
        [{label, bbox:(xmin,ymin,xmax,ymax), cx, cy, w, h, strokes}]
    """
    tree = ET.parse(filepath)
    root = tree.getroot()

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
            children = tg.findall("ink:traceGroup", NS)
            if children:
                sym_groups = children
                break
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
        tids    = [tv.attrib.get("traceDataRef","") for tv in sg.findall("ink:traceView", NS)]
        strokes = [raw_traces[t] for t in tids if t in raw_traces]
        if not strokes: continue

        xs = [p[0] for st in strokes for p in st]
        ys = [p[1] for st in strokes for p in st]
        xmin,xmax = min(xs),max(xs)
        ymin,ymax = min(ys),max(ys)
        w = max(xmax-xmin, 1)
        h = max(ymax-ymin, 1)
        symbols.append({
            "label"  : label,
            "bbox"   : (xmin, ymin, xmax, ymax),
            "cx"     : (xmin+xmax)/2,
            "cy"     : (ymin+ymax)/2,
            "w"      : w,
            "h"      : h,
            "strokes": strokes,
        })

    # sort left-to-right by cx (default)
    symbols.sort(key=lambda s: s["cx"])
    return symbols


def align_symbols_to_txt(symbols, txt_syms):
    """
    Reorder inkml symbols to match txt token order.

    The txt token order is the GROUND TRUTH ordering that the
    relation pair indices (0->1, 1->2 etc.) refer to.

    Strategy: greedy left-to-right matching by label.
    For each txt_sym[i], find the first unused inkml symbol
    with matching label and assign it to position i.

    If counts differ (mismatch), use min(N_txt, N_ink) symbols.

    Returns:
        aligned: list of symbol dicts in txt order
        success: True if all labels matched exactly
    """
    if len(txt_syms) != len(symbols):
        # truncate to min
        n = min(len(txt_syms), len(symbols))
        txt_syms = txt_syms[:n]
        symbols  = symbols[:n]

    used    = [False] * len(symbols)
    aligned = []
    success = True

    for ts in txt_syms:
        found = None
        # find first unused symbol with matching label
        ts_norm = norm_label(ts)
        for i, sym in enumerate(symbols):
            if not used[i] and sym["label"] == ts_norm:
                found = i
                break
        if found is not None:
            aligned.append(symbols[found])
            used[found] = True
        else:
            # label not found — use next unused symbol (best effort)
            for i, sym in enumerate(symbols):
                if not used[i]:
                    aligned.append(sym)
                    used[i] = True
                    success = False
                    break

    return aligned, success


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: SPATIAL PAIR FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def spatial_pair_feature(si, sj, global_w, global_h):
    """
    Compute 14-dim spatial feature vector for ordered pair (si -> sj).

    Args:
        si, sj     : symbol dicts with cx, cy, w, h, bbox
        global_w   : expression width  (for normalisation)
        global_h   : expression height (for normalisation)

    Returns:
        np.array shape (14,)
    """
    # centres
    cxi, cyi = si["cx"], si["cy"]
    cxj, cyj = sj["cx"], sj["cy"]

    # 1,2: normalised centre distance
    dx = (cxj - cxi) / (global_w + 1e-6)
    dy = (cyj - cyi) / (global_h + 1e-6)

    # 3: euclidean distance (normalised)
    dist = math.hypot(dx, dy)

    # 4,5: angle from i to j
    angle     = math.atan2(cyj - cyi, cxj - cxi)
    sin_angle = math.sin(angle)
    cos_angle = math.cos(angle)

    # 6,7,8: size ratios
    width_ratio  = sj["w"] / (si["w"]  + 1e-6)
    height_ratio = sj["h"] / (si["h"]  + 1e-6)
    area_i       = si["w"] * si["h"]
    area_j       = sj["w"] * sj["h"]
    area_ratio   = area_j / (area_i + 1e-6)

    # 9,10,11,12: overlap and containment
    xi1,yi1,xi2,yi2 = si["bbox"]
    xj1,yj1,xj2,yj2 = sj["bbox"]

    ox = max(0, min(xi2,xj2) - max(xi1,xj1))
    oy = max(0, min(yi2,yj2) - max(yi1,yj1))
    overlap_area = ox * oy

    overlap_x     = ox / (min(si["w"], sj["w"]) + 1e-6)
    overlap_y     = oy / (min(si["h"], sj["h"]) + 1e-6)
    containment_i = overlap_area / (area_i + 1e-6)   # how much of i is covered by j
    containment_j = overlap_area / (area_j + 1e-6)   # how much of j is covered by i

    # 13,14: offset in units of i's dimensions
    cx_in_iwidths  = (cxj - cxi) / (si["w"]  + 1e-6)
    cy_in_iheights = (cyj - cyi) / (si["h"]  + 1e-6)

    return np.array([
        dx, dy, dist,
        sin_angle, cos_angle,
        width_ratio, height_ratio, area_ratio,
        overlap_x, overlap_y,
        containment_i, containment_j,
        cx_in_iwidths, cy_in_iheights,
    ], dtype=np.float32)


def build_all_pairs(symbols, label_pairs=None):
    """
    Build all N*(N-1) ordered pairs for an expression.

    Args:
        symbols    : list of symbol dicts
        label_pairs: list of (src_idx, rel, tgt_idx) from label string
                     If None, labels are set to -1 (unknown)

    Returns:
        edge_index : np.array (2, E)   [src_indices, tgt_indices]
        edge_feats : np.array (E, 14)
        pair_labels: np.array (E,)     -1 if unknown
        pair_info  : list of (src_label, rel, tgt_label) for display
    """
    N = len(symbols)
    if N < 2:
        return None

    # expression bounding box for normalisation
    all_cx = [s["cx"] for s in symbols]
    all_cy = [s["cy"] for s in symbols]
    global_w = max(all_cx) - min(all_cx) + 1
    global_h = max(all_cy) - min(all_cy) + 1

    # build ground-truth label lookup: (src_idx, tgt_idx) -> rel_idx
    gt_lookup = {}
    if label_pairs:
        for src_idx, rel, tgt_idx in label_pairs:
            rel_key = rel.strip()
            # normalise capitalisation
            for r in ALL_RELATIONS:
                if r.lower() == rel_key.lower():
                    rel_key = r
                    break
            if rel_key in REL2IDX:
                gt_lookup[(src_idx, tgt_idx)] = REL2IDX[rel_key]

    src_list  = []
    tgt_list  = []
    feat_list = []
    lbl_list  = []
    info_list = []

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            feat = spatial_pair_feature(symbols[i], symbols[j], global_w, global_h)
            feat_list.append(feat)
            src_list.append(i)
            tgt_list.append(j)
            lbl_list.append(gt_lookup.get((i, j), -1))
            rel_name = ALL_RELATIONS[gt_lookup[(i,j)]] if (i,j) in gt_lookup else "?"
            info_list.append((symbols[i]["label"], rel_name, symbols[j]["label"]))

    edge_index  = np.array([src_list, tgt_list], dtype=np.int64)
    edge_feats  = np.stack(feat_list)
    pair_labels = np.array(lbl_list, dtype=np.int64)

    return edge_index, edge_feats, pair_labels, info_list


# ─────────────────────────────────────────────────────────────────────────────
# LABEL FILE PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_label_file(label_file):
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
    tokens = rel_str.strip().split()
    syms   = tokens[0::2]
    rels   = tokens[1::2]
    return syms, [(k, rels[k], k+1) for k in range(len(rels))]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DEBUG
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("STEP 3 DEBUG: Spatial Pair Feature Extraction")
    print("=" * 65)
    print(f"File: {INKML_FILE}\n")

    # load symbols
    symbols = parse_inkml_symbols(INKML_FILE)
    if not symbols:
        print("ERROR: No symbols found")
        return
    N = len(symbols)
    print(f"Symbols ({N}): {[s['label'] for s in symbols]}")

    # load ground-truth label pairs
    label_map = parse_label_file(LABEL_FILE)
    stem      = os.path.splitext(os.path.basename(INKML_FILE))[0]
    rel_str   = label_map.get(stem, "")
    if rel_str:
        txt_syms, pairs = parse_relation_string(rel_str)
        print(f"Label string : {rel_str}")
        print(f"TXT symbols  : {txt_syms}")
        print(f"InkML (cx-sort): {[s['label'] for s in symbols]}")

        # ALIGN inkml symbols to txt order
        symbols, align_ok = align_symbols_to_txt(symbols, txt_syms)
        print(f"InkML (aligned): {[s['label'] for s in symbols]}")
        match = [s['label'] for s in symbols] == list(txt_syms)
        print(f"Order match after align: {match}  align_ok={align_ok}")
    else:
        pairs = None
        print("No label string found for this file")

    # build all pairs
    result = build_all_pairs(symbols, pairs)
    if result is None:
        print("ERROR: Need at least 2 symbols")
        return

    edge_index, edge_feats, pair_labels, info_list = result
    E = edge_feats.shape[0]

    print(f"\nTotal pairs  : {E}  (expect: {N}*{N-1} = {N*(N-1)})")
    print(f"edge_index   : shape {edge_index.shape}  (expect: (2,{E}))")
    print(f"edge_feats   : shape {edge_feats.shape}  (expect: ({E},14))")
    print(f"pair_labels  : shape {pair_labels.shape}  (expect: ({E},))")

    # ── VERIFICATION CHECKS ──────────────────────────────────────────
    print(f"\n{'─'*65}")
    print("CHECKS:")
    all_ok = True

    def check(name, condition, detail=""):
        nonlocal all_ok
        icon = "✓" if condition else "✗"
        print(f"  {icon} {name}" + (f": {detail}" if detail else ""))
        if not condition:
            all_ok = False

    # shape checks
    check("edge_index shape (2,E)", edge_index.shape == (2, E))
    check("edge_feats shape (E,14)", edge_feats.shape == (E, 14))
    check("pair_labels shape (E,)", pair_labels.shape == (E,))
    check("correct pair count", E == N*(N-1), f"{E} == {N*(N-1)}")

    # feature range checks per column
    feat_names = [
        "dx","dy","dist",
        "sin","cos",
        "w_ratio","h_ratio","area_ratio",
        "overlap_x","overlap_y",
        "contain_i","contain_j",
        "cx_iw","cy_ih"
    ]
    # sin/cos must be in [-1,1]
    check("sin in [-1,1]",
          edge_feats[:,3].min()>=-1.01 and edge_feats[:,3].max()<=1.01,
          f"range:[{edge_feats[:,3].min():.3f},{edge_feats[:,3].max():.3f}]")
    check("cos in [-1,1]",
          edge_feats[:,4].min()>=-1.01 and edge_feats[:,4].max()<=1.01,
          f"range:[{edge_feats[:,4].min():.3f},{edge_feats[:,4].max():.3f}]")

    # overlaps/containment must be >= 0
    check("overlaps >= 0",
          edge_feats[:,8:12].min() >= -0.01,
          f"min={edge_feats[:,8:12].min():.3f}")

    # dist must be >= 0
    check("dist >= 0", edge_feats[:,2].min() >= -0.01,
          f"min={edge_feats[:,2].min():.3f}")

    # no NaN/Inf
    check("no NaN/Inf", np.all(np.isfinite(edge_feats)))

    # labelled pairs count
    labelled = int((pair_labels >= 0).sum())
    check("labelled pairs > 0", labelled > 0,
          f"{labelled}/{E} pairs have ground-truth labels")

    # ── Show feature stats per column ────────────────────────────────
    print(f"\n{'─'*65}")
    print("Feature column stats (across all {E} pairs):")
    print(f"  {'Col':<4} {'Name':<12} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}")
    for c, name in enumerate(feat_names):
        col = edge_feats[:, c]
        print(f"  {c:<4} {name:<12} {col.min():>8.3f} {col.max():>8.3f} "
              f"{col.mean():>8.3f} {col.std():>8.3f}")

    # ── Show ground-truth pairs ───────────────────────────────────────
    print(f"\n{'─'*65}")
    print("Ground-truth labelled pairs:")
    gt_count = 0
    for idx, (src, rel, tgt) in enumerate(info_list):
        lbl = pair_labels[idx]
        if lbl >= 0:
            rel_name = ALL_RELATIONS[lbl]
            src_idx  = edge_index[0, idx]
            tgt_idx  = edge_index[1, idx]
            print(f"  [{src_idx}]{src:8s} --{rel_name:7s}--> [{tgt_idx}]{tgt}")
            gt_count += 1
    print(f"  Total labelled: {gt_count}")

    # ── Show sample unlabelled pairs ─────────────────────────────────
    print(f"\n{'─'*65}")
    print("Sample unlabelled pairs (first 5, label=-1 means NoRel candidate):")
    shown = 0
    for idx, (src, rel, tgt) in enumerate(info_list):
        if pair_labels[idx] == -1 and shown < 5:
            src_idx = edge_index[0, idx]
            tgt_idx = edge_index[1, idx]
            f = edge_feats[idx]
            print(f"  [{src_idx}]{src:6s} --> [{tgt_idx}]{tgt:6s} "
                  f"dx={f[0]:+.2f} dy={f[1]:+.2f} dist={f[2]:.2f} "
                  f"sin={f[3]:+.2f} cos={f[4]:+.2f}")
            shown += 1

    print(f"\n{'='*65}")
    if all_ok:
        print("ALL CHECKS PASSED - Step 3 is correct")
        print("Confirm this output, then we move to Step 4")
    else:
        print("SOME CHECKS FAILED - Fix before Step 4")
    print("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
# BATCH VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def batch_verify_step3(inkml_dir, label_file, n_per_type=20):
    import random
    random.seed(42)

    label_map = parse_label_file(label_file)
    files     = [f for f in os.listdir(inkml_dir) if f.endswith('.inkml')]

    # categorise by wrapper label
    categories = {}
    for fname in files:
        path = os.path.join(inkml_dir, fname)
        try:
            root = ET.parse(path).getroot()
        except: continue
        for tg in root.findall("ink:traceGroup", NS):
            ann   = tg.find("ink:annotation", NS)
            label = (ann.text or "NO_ANN").strip() if ann is not None else "NO_ANN"
            categories.setdefault(label, []).append(fname)
            break

    print(f"\nFile categories: { {k:len(v) for k,v in categories.items()} }")
    print(f"Testing {n_per_type} files per category...\n")

    total_exprs = total_pass = total_fail = 0
    fail_details = []

    for cat, flist in sorted(categories.items()):
        sample   = random.sample(flist, min(n_per_type, len(flist)))
        cat_pass = cat_fail = 0

        for fname in sample:
            stem = fname.replace('.inkml','')
            path = os.path.join(inkml_dir, fname)
            if stem not in label_map: continue

            try:
                symbols = parse_inkml_symbols(path)
            except Exception as e:
                fail_details.append((fname,"PARSE",str(e))); cat_fail+=1; continue

            if len(symbols) < 2:
                continue

            rel_str = label_map[stem]
            _, pairs = parse_relation_string(rel_str)

            # align to txt order before building pairs
            _, pairs_r = parse_relation_string(rel_str)
            txt_syms_r = rel_str.strip().split()[0::2]
            symbols, _ = align_symbols_to_txt(symbols, txt_syms_r)
            pairs = pairs_r

            try:
                result = build_all_pairs(symbols, pairs)
            except Exception as e:
                fail_details.append((fname,"BUILD",str(e))); cat_fail+=1; continue

            if result is None:
                continue

            edge_index, edge_feats, pair_labels, _ = result
            N = len(symbols)
            E = N*(N-1)
            total_exprs += 1

            ok = True
            # shape
            if edge_feats.shape != (E, 14):
                fail_details.append((fname,"SHAPE",str(edge_feats.shape))); ok=False
            # NaN
            if not np.all(np.isfinite(edge_feats)):
                fail_details.append((fname,"NAN","")); ok=False
            # sin/cos
            if not (-1.01<=edge_feats[:,3].min() and edge_feats[:,3].max()<=1.01):
                fail_details.append((fname,"SIN",f"{edge_feats[:,3].min():.3f}")); ok=False
            if not (-1.01<=edge_feats[:,4].min() and edge_feats[:,4].max()<=1.01):
                fail_details.append((fname,"COS",f"{edge_feats[:,4].min():.3f}")); ok=False
            # overlaps >= 0
            if edge_feats[:,8:12].min() < -0.01:
                fail_details.append((fname,"OVERLAP",f"{edge_feats[:,8:12].min():.3f}")); ok=False

            if ok: cat_pass+=1; total_pass+=1
            else:  cat_fail+=1; total_fail+=1

        print(f"  '{cat}': tested {len(sample)} files  PASS={cat_pass}  FAIL={cat_fail}")

    print(f"\n{'='*65}")
    print(f"BATCH STEP 3 SUMMARY")
    print(f"  Total expressions tested : {total_exprs}")
    print(f"  PASS                     : {total_pass}")
    print(f"  FAIL                     : {total_fail}")
    if fail_details:
        print(f"\n  FAILURES:")
        for f,r,d in fail_details[:20]:
            print(f"    {f} | {r} | {d}")
    else:
        print(f"\n  ALL EXPRESSIONS PASSED - Step 3 verified across all file types")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()

    print("\n" + "="*65)
    print("BATCH VERIFICATION - STEP 3 ACROSS ALL FILE TYPES")
    print("="*65)
    batch_verify_step3(INKML_DIR, LABEL_FILE, n_per_type=20)
