"""
step2_debug.py
==============
STEP 2 ONLY: BiLSTM Stroke Encoder
Based on: arxiv 2511.02288 - "deep BLSTM model with stack of three BLSTM layers,
          each containing two LSTM layers (bidirectional) with 128 hidden units"

Input : 4-feature sequence per symbol  (N_points, 4)   from Step 1
Output: 128-dim embedding per symbol   (128,)

Run:
    python step2_debug.py

Expected output per symbol:
    - embedding shape : (128,)
    - values          : reasonable floats, not NaN, not all zeros
    - different symbols should have DIFFERENT embeddings
"""

import os
import math
import numpy as np
import xml.etree.ElementTree as ET
import torch
import torch.nn as nn

# ── CHANGE THIS to any inkml file on your machine ──────────────────────────
INKML_FILE = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train\MfrDB2882.inkml"
# ────────────────────────────────────────────────────────────────────────────

NS = {"ink": "http://www.w3.org/2003/InkML"}
WRAPPER_LABELS = {
    "Segmentation", "Connected Strk", "From ITF",
    "by hand", "By Hand", "segmentation", "connected strk", "from itf"
}

# ─────────────────────────────────────────────────────────────────────────────
# COPY Step 1 functions (RDP + feature extraction + inkml parser)
# ─────────────────────────────────────────────────────────────────────────────

def ramer_douglas_peucker(points, epsilon=2.0):
    if len(points) < 3:
        return points
    start, end = np.array(points[0]), np.array(points[-1])
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)
    max_dist, max_idx = 0.0, 0
    for i in range(1, len(points) - 1):
        pt = np.array(points[i])
        if line_len == 0:
            dist = np.linalg.norm(pt - start)
        else:
            diff = start - pt
            cross = line_vec[0]*diff[1] - line_vec[1]*diff[0]
            dist  = abs(cross) / line_len
        if dist > max_dist:
            max_dist, max_idx = dist, i
    if max_dist > epsilon:
        left  = ramer_douglas_peucker(points[:max_idx+1], epsilon)
        right = ramer_douglas_peucker(points[max_idx:],   epsilon)
        return left[:-1] + right
    return [points[0], points[-1]]


def extract_stroke_features(strokes, epsilon=2.0):
    all_points = []
    n_raw = 0
    for s_idx, stroke in enumerate(strokes):
        n_raw += len(stroke)
        sampled = ramer_douglas_peucker(stroke, epsilon)
        for p_idx, pt in enumerate(sampled):
            pen_up = 1.0 if p_idx == len(sampled)-1 and s_idx < len(strokes)-1 else 0.0
            all_points.append((pt[0], pt[1], pen_up))

    if len(all_points) < 2:
        return np.zeros((1, 4), dtype=np.float32), n_raw, len(all_points)

    xs    = [p[0] for p in all_points]
    ys    = [p[1] for p in all_points]
    scale = math.hypot(max(max(xs)-min(xs), 1.0), max(max(ys)-min(ys), 1.0))

    features = []
    for i in range(len(all_points)-1):
        x0, y0, pu0 = all_points[i]
        x1, y1, _   = all_points[i+1]
        dx, dy = x1-x0, y1-y0
        angle  = math.atan2(dy, dx)
        features.append([math.sin(angle), math.cos(angle),
                         math.hypot(dx, dy)/(scale+1e-6), pu0])
    last = features[-1].copy(); last[3] = 1.0
    features.append(last)
    return np.array(features, dtype=np.float32), n_raw, len(all_points)


def parse_inkml_strokes(filepath):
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
        ann    = sg.find("ink:annotation", NS)
        label  = (ann.text or "?").strip() if ann is not None else "?"
        tids   = [tv.attrib.get("traceDataRef","") for tv in sg.findall("ink:traceView", NS)]
        strokes= [raw_traces[t] for t in tids if t in raw_traces]
        if strokes:
            symbols.append({"label": label, "strokes": strokes})

    symbols.sort(key=lambda s: np.mean([p[0] for st in s["strokes"] for p in st]))
    return symbols


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: BiLSTM STROKE ENCODER
# Reference: arxiv 2511.02288
#   "stack of three BLSTM layers, each with 128 hidden units (bidirectional)"
#   Input : (seq_len, 4)
#   Output: (128,)  — last hidden state concatenated from both directions
# ─────────────────────────────────────────────────────────────────────────────

class StrokeBiLSTM(nn.Module):
    """
    3-layer Bidirectional LSTM that encodes a stroke sequence
    into a fixed 128-dim symbol embedding.

    Input : (batch=1, seq_len, input_size=4)
    Output: (128,)
    """
    def __init__(self, input_size=4, hidden_size=64, num_layers=3, dropout=0.3):
        super().__init__()
        # hidden_size=64 because bidirectional → 64*2 = 128 output
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            bidirectional = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.out_dim = hidden_size * 2   # = 128

    def forward(self, x):
        """
        x: (1, seq_len, 4)
        returns: (128,)
        """
        output, (h_n, _) = self.lstm(x)
        # h_n shape: (num_layers*2, batch, hidden_size)
        # take last layer: forward h_n[-2], backward h_n[-1]
        h_fwd = h_n[-2, 0, :]   # (64,)
        h_bwd = h_n[-1, 0, :]   # (64,)
        embedding = torch.cat([h_fwd, h_bwd], dim=0)  # (128,)
        return embedding


def encode_symbol(model, sym, epsilon=2.0):
    """
    Run Step1 + Step2 for one symbol.
    Returns embedding (128,) as numpy array.
    """
    feats, n_raw, n_sampled = extract_stroke_features(sym["strokes"], epsilon)
    x     = torch.tensor(feats, dtype=torch.float32).unsqueeze(0)  # (1, N, 4)
    with torch.no_grad():
        emb = model(x)   # (128,)
    return emb.numpy(), n_raw, n_sampled


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DEBUG
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("STEP 2 DEBUG: BiLSTM Stroke Encoder")
    print("=" * 65)
    print(f"File: {INKML_FILE}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # initialise model (random weights - just checking shapes and values)
    model = StrokeBiLSTM(input_size=4, hidden_size=64, num_layers=3, dropout=0.3)
    model.eval()
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Output dim  : {model.out_dim}  (expect: 128)\n")

    symbols = parse_inkml_strokes(INKML_FILE)
    if not symbols:
        print("ERROR: No symbols found")
        return

    print(f"Symbols: {[s['label'] for s in symbols]}\n")

    all_embeddings = []
    all_ok = True

    for i, sym in enumerate(symbols):
        emb, n_raw, n_sampled = encode_symbol(model, sym)
        all_embeddings.append(emb)

        print(f"{'─'*65}")
        print(f"Symbol [{i}]: '{sym['label']}'")
        print(f"  Step1 : {n_raw} raw pts → {n_sampled} after RDP → feats shape ({n_sampled},4)")
        print(f"  Step2 : embedding shape = {emb.shape}  (expect: (128,))")

        # ── VERIFICATION CHECKS ──────────────────────────────────────
        checks = []

        # Check 1: shape is (128,)
        if emb.shape == (128,):
            checks.append(("Shape (128,)", "PASS"))
        else:
            checks.append(("Shape (128,)", f"FAIL got {emb.shape}"))
            all_ok = False

        # Check 2: no NaN or Inf
        if np.all(np.isfinite(emb)):
            checks.append(("No NaN/Inf", "PASS"))
        else:
            checks.append(("No NaN/Inf", f"FAIL - NaN:{np.sum(np.isnan(emb))} Inf:{np.sum(np.isinf(emb))}"))
            all_ok = False

        # Check 3: not all zeros
        if np.any(emb != 0):
            checks.append(("Not all zeros", "PASS"))
        else:
            checks.append(("Not all zeros", "FAIL - all zeros"))
            all_ok = False

        # Check 4: reasonable value range (tanh output ~[-1,1])
        if emb.min() > -10.0 and emb.max() < 10.0:
            checks.append(("Value range reasonable", "PASS"))
        else:
            checks.append(("Value range reasonable", f"FAIL range:[{emb.min():.2f},{emb.max():.2f}]"))
            all_ok = False

        for name, result in checks:
            icon = "✓" if result == "PASS" else "✗"
            print(f"  {icon} {name}: {result}")

        print(f"  Embedding stats: min={emb.min():.4f}  max={emb.max():.4f}  mean={emb.mean():.4f}  std={emb.std():.4f}")
        print(f"  First 8 values : {np.round(emb[:8], 4).tolist()}")

    # ── Check embeddings are DIFFERENT for different symbols ─────────
    print(f"\n{'─'*65}")
    print("Embedding similarity check (different symbols should differ):")
    labels = [s['label'] for s in symbols]
    n = len(all_embeddings)
    max_sim = 0.0
    identical_pairs = []
    for i in range(n):
        for j in range(i+1, n):
            e1, e2 = all_embeddings[i], all_embeddings[j]
            cos_sim = np.dot(e1, e2) / (np.linalg.norm(e1)*np.linalg.norm(e2)+1e-9)
            if abs(cos_sim) > max_sim:
                max_sim = abs(cos_sim)
            # Only flag if DIFFERENT label symbols are identical
            # Same label (e.g. two 'x') being similar is EXPECTED and CORRECT
            if labels[i] != labels[j] and abs(cos_sim) > 0.9999:
                identical_pairs.append((labels[i], labels[j], cos_sim))
                all_ok = False

    print(f"  Max cosine similarity between any pair: {max_sim:.4f}")
    if not identical_pairs:
        print(f"  ✓ No DIFFERENT symbols have identical embeddings")
        print(f"  NOTE: Same symbols (e.g. two x) being similar is EXPECTED with random weights")
        print(f"        After training, context will differentiate them")
    else:
        for l1, l2, c in identical_pairs:
            print(f"  ✗ DIFFERENT symbols '{l1}' and '{l2}' are identical (cos={c:.4f})")

    # ── Full expression matrix ───────────────────────────────────────
    emb_matrix = np.stack(all_embeddings)
    print(f"\n{'─'*65}")
    print(f"Full expression embedding matrix:")
    print(f"  Shape: {emb_matrix.shape}  (expect: ({len(symbols)}, 128))")
    if emb_matrix.shape == (len(symbols), 128):
        print(f"  ✓ Correct shape for {len(symbols)} symbols")
    else:
        print(f"  ✗ Wrong shape")
        all_ok = False

    print(f"\n{'='*65}")
    if all_ok:
        print("ALL CHECKS PASSED - Step 2 is correct")
        print("Confirm this output, then we move to Step 3")
    else:
        print("SOME CHECKS FAILED - Fix before moving to Step 3")
    print("=" * 65)




# ─────────────────────────────────────────────────────────────────────────────
# BATCH VERIFICATION ACROSS MULTIPLE FILES AND FILE TYPES
# ─────────────────────────────────────────────────────────────────────────────

def batch_verify_step2(inkml_dir, model, n_per_type=20):
    import os, random
    random.seed(42)

    files = [f for f in os.listdir(inkml_dir) if f.endswith('.inkml')]
    print(f"Total files in folder: {len(files)}")

    # categorise by wrapper label
    categories = {}
    for fname in files:
        path = os.path.join(inkml_dir, fname)
        try:
            root = ET.parse(path).getroot()
        except:
            continue
        for tg in root.findall("ink:traceGroup", NS):
            ann   = tg.find("ink:annotation", NS)
            label = (ann.text or "NO_ANN").strip() if ann is not None else "NO_ANN"
            categories.setdefault(label, []).append(fname)
            break

    print(f"\nFile categories found:")
    for cat, flist in sorted(categories.items()):
        print(f"  '{cat}': {len(flist)} files")

    total_syms = total_pass = total_fail = 0
    fail_details = []

    print(f"\nTesting {n_per_type} files per category...")
    for cat, flist in sorted(categories.items()):
        sample   = random.sample(flist, min(n_per_type, len(flist)))
        cat_pass = cat_fail = 0

        for fname in sample:
            path = os.path.join(inkml_dir, fname)
            try:
                symbols = parse_inkml_strokes(path)
            except Exception as e:
                fail_details.append((fname, "PARSE_ERROR", str(e)))
                cat_fail += 1
                continue

            if not symbols:
                fail_details.append((fname, "NO_SYMBOLS", ""))
                cat_fail += 1
                continue

            for sym in symbols:
                total_syms += 1
                try:
                    emb, n_raw, n_sampled = encode_symbol(model, sym)
                except Exception as e:
                    fail_details.append((fname, f"ENCODE_ERROR sym={sym['label']}", str(e)))
                    cat_fail += 1; total_fail += 1
                    continue

                ok = True

                # shape
                if emb.shape != (128,):
                    fail_details.append((fname, f"SHAPE sym={sym['label']}", str(emb.shape)))
                    ok = False

                # NaN / Inf
                if not np.all(np.isfinite(emb)):
                    fail_details.append((fname, f"NAN/INF sym={sym['label']}",
                        f"NaN:{np.sum(np.isnan(emb))}"))
                    ok = False

                # all zeros
                if not np.any(emb != 0):
                    fail_details.append((fname, f"ALL_ZERO sym={sym['label']}", ""))
                    ok = False

                # value range
                if emb.min() < -10.0 or emb.max() > 10.0:
                    fail_details.append((fname, f"RANGE sym={sym['label']}",
                        f"[{emb.min():.2f},{emb.max():.2f}]"))
                    ok = False

                if ok:
                    cat_pass += 1; total_pass += 1
                else:
                    cat_fail += 1; total_fail += 1

        print(f"  '{cat}': tested {len(sample)} files  "
              f"PASS={cat_pass}  FAIL={cat_fail}")

    print(f"\n{'='*65}")
    print(f"BATCH STEP 2 SUMMARY")
    print(f"  Total symbols tested : {total_syms}")
    print(f"  PASS                 : {total_pass}")
    print(f"  FAIL                 : {total_fail}")
    if fail_details:
        print(f"\n  FAILURES (first 20):")
        for fname, reason, detail in fail_details[:20]:
            print(f"    {fname} | {reason} | {detail}")
    else:
        print(f"\n  ALL SYMBOLS PASSED - Step 2 verified across all file types")
    print(f"{'='*65}")

if __name__ == "__main__":
    main()

    INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
    model_batch = StrokeBiLSTM(input_size=4, hidden_size=64, num_layers=3, dropout=0.3)
    model_batch.eval()
    print("\n" + "="*65)
    print("BATCH VERIFICATION - STEP 2 ACROSS ALL FILE TYPES")
    print("="*65)
    batch_verify_step2(INKML_DIR, model_batch, n_per_type=20)
