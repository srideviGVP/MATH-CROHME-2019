"""
step1_debug.py
==============
STEP 1 ONLY: Stroke feature extraction
Based on: BLSTM + GNN paper (arxiv 2511.02288)

Per point features (4-dim):
    1. sin(writing direction)
    2. cos(writing direction)
    3. normalized distance between consecutive points
    4. pen_up/pen_down (0 = drawing, 1 = pen lifted between strokes)

Run:
    python step1_debug.py

Expected output:
    - For each symbol in the inkml file:
        - Number of strokes
        - Number of points after Ramer sampling
        - Feature array shape: (n_points, 4)
        - Sample feature values (should be in range [-1,1] for sin/cos, [0,1] for dist and pen_up)
"""

import os
import math
import numpy as np
import xml.etree.ElementTree as ET

# ── CHANGE THIS to any inkml file on your machine ──────────────────────────
INKML_FILE = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train\MfrDB2882.inkml"
# ────────────────────────────────────────────────────────────────────────────

NS = {"ink": "http://www.w3.org/2003/InkML"}
WRAPPER_LABELS = {
    "Segmentation", "Connected Strk", "From ITF",
    "by hand", "By Hand", "segmentation", "connected strk", "from itf"
}

# ─────────────────────────────────────────────────────────────────────────────
# RAMER-DOUGLAS-PEUCKER ALGORITHM
# Reduces number of points in a stroke while preserving shape
# ─────────────────────────────────────────────────────────────────────────────

def ramer_douglas_peucker(points, epsilon=2.0):
    """
    Simplify a stroke (list of (x,y) points) using RDP algorithm.
    epsilon: max distance threshold — smaller = more points kept
    Returns simplified list of (x,y) points.
    """
    if len(points) < 3:
        return points

    # Find point with max distance from line between first and last
    start, end = np.array(points[0]), np.array(points[-1])
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)

    max_dist = 0.0
    max_idx  = 0

    for i in range(1, len(points) - 1):
        pt = np.array(points[i])
        if line_len == 0:
            dist = np.linalg.norm(pt - start)
        else:
            # perpendicular distance from point to line
            dist = np.abs(np.cross(line_vec, start - pt)) / line_len
        if dist > max_dist:
            max_dist = dist
            max_idx  = i

    if max_dist > epsilon:
        # Recurse on both halves
        left  = ramer_douglas_peucker(points[:max_idx + 1], epsilon)
        right = ramer_douglas_peucker(points[max_idx:], epsilon)
        return left[:-1] + right
    else:
        return [points[0], points[-1]]


# ─────────────────────────────────────────────────────────────────────────────
# 4-FEATURE EXTRACTOR
# Based on: arxiv 2511.02288 Section 4.2
# ─────────────────────────────────────────────────────────────────────────────

def extract_stroke_features(strokes, epsilon=2.0):
    """
    Given a list of strokes (each stroke = list of (x,y) points),
    extract 4 features per consecutive point pair:
        [sin(angle), cos(angle), norm_dist, pen_up]

    pen_up = 1.0 at the transition point between strokes
    pen_up = 0.0 within a stroke

    Returns:
        features : np.array shape (N_points, 4)
        n_raw    : total raw points before sampling
        n_sampled: total points after RDP sampling
    """
    all_points  = []   # (x, y, pen_up)
    n_raw       = 0

    for s_idx, stroke in enumerate(strokes):
        n_raw += len(stroke)
        sampled = ramer_douglas_peucker(stroke, epsilon)

        for p_idx, pt in enumerate(sampled):
            # pen_up = 1 at LAST point of each stroke (pen lifts after)
            pen_up = 1.0 if p_idx == len(sampled) - 1 and s_idx < len(strokes) - 1 else 0.0
            all_points.append((pt[0], pt[1], pen_up))

    if len(all_points) < 2:
        # degenerate case - return zeros
        return np.zeros((1, 4), dtype=np.float32), n_raw, len(all_points)

    # compute bounding box diagonal for normalization
    # using diagonal avoids norm_dist > 1.0 for narrow/tall symbols like '1'
    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points]
    x_range = max(max(xs) - min(xs), 1.0)
    y_range = max(max(ys) - min(ys), 1.0)
    scale   = math.hypot(x_range, y_range)   # diagonal always >= any point-to-point dist

    features = []
    for i in range(len(all_points) - 1):
        x0, y0, pu0 = all_points[i]
        x1, y1, pu1 = all_points[i + 1]

        dx = x1 - x0
        dy = y1 - y0

        # feature 1 & 2: direction of stroke movement
        angle     = math.atan2(dy, dx)
        sin_angle = math.sin(angle)
        cos_angle = math.cos(angle)

        # feature 3: normalized distance between consecutive points
        dist      = math.hypot(dx, dy) / (scale + 1e-6)

        # feature 4: pen_up flag (1 = lifting pen, 0 = drawing)
        pen_up    = pu0

        features.append([sin_angle, cos_angle, dist, pen_up])

    # add last point (copy last feature, pen_up=1 at end)
    last = features[-1].copy()
    last[3] = 1.0
    features.append(last)

    return np.array(features, dtype=np.float32), n_raw, len(all_points)


# ─────────────────────────────────────────────────────────────────────────────
# INKML PARSER (minimal - just strokes per symbol)
# ─────────────────────────────────────────────────────────────────────────────

def parse_inkml_strokes(filepath):
    """
    Returns list of symbols:
        [{label, strokes: [[(x,y), ...], ...]}]
    """
    tree = ET.parse(filepath)
    root = tree.getroot()

    # collect raw traces
    raw_traces = {}
    for trace in root.findall("ink:trace", NS):
        tid = trace.attrib.get("id", "")
        pts = []
        for tok in (trace.text or "").strip().split(","):
            p = tok.strip().split()
            if len(p) >= 2:
                try:
                    pts.append((int(float(p[0])), int(float(p[1]))))
                except:
                    pass
        if pts:
            raw_traces[tid] = pts

    # find symbol groups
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
        tids   = [tv.attrib.get("traceDataRef", "")
                  for tv in sg.findall("ink:traceView", NS)]
        strokes = [raw_traces[t] for t in tids if t in raw_traces]
        if strokes:
            symbols.append({"label": label, "strokes": strokes})

    # sort left to right by mean x
    symbols.sort(key=lambda s: np.mean([p[0] for st in s["strokes"] for p in st]))
    return symbols


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DEBUG
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("STEP 1 DEBUG: Stroke Sampling + 4-Feature Extraction")
    print("=" * 65)
    print(f"File: {INKML_FILE}\n")

    if not os.path.isfile(INKML_FILE):
        print(f"ERROR: File not found: {INKML_FILE}")
        return

    symbols = parse_inkml_strokes(INKML_FILE)

    if not symbols:
        print("ERROR: No symbols parsed from file")
        return

    print(f"Total symbols found: {len(symbols)}")
    print(f"Symbols: {[s['label'] for s in symbols]}\n")

    # ── verify each symbol ──────────────────────────────────────────
    all_ok = True
    for i, sym in enumerate(symbols):
        print(f"{'─'*65}")
        print(f"Symbol [{i}]: '{sym['label']}'")
        print(f"  Strokes           : {len(sym['strokes'])}")
        print(f"  Raw points/stroke : {[len(st) for st in sym['strokes']]}")

        feats, n_raw, n_sampled = extract_stroke_features(sym["strokes"], epsilon=2.0)

        print(f"  Raw points total  : {n_raw}")
        print(f"  After RDP sample  : {n_sampled}")
        print(f"  Feature shape     : {feats.shape}  (expect: (N,4))")
        print(f"  Feature columns   : [sin_angle, cos_angle, norm_dist, pen_up]")

        # ── VERIFICATION CHECKS ──────────────────────────────────────
        checks = []

        # Check 1: shape is (N, 4)
        if feats.ndim == 2 and feats.shape[1] == 4:
            checks.append(("Shape (N,4)", "PASS"))
        else:
            checks.append(("Shape (N,4)", f"FAIL - got {feats.shape}"))
            all_ok = False

        # Check 2: sin and cos in [-1, 1]
        sin_ok = feats[:, 0].min() >= -1.01 and feats[:, 0].max() <= 1.01
        cos_ok = feats[:, 1].min() >= -1.01 and feats[:, 1].max() <= 1.01
        if sin_ok and cos_ok:
            checks.append(("sin/cos in [-1,1]", "PASS"))
        else:
            checks.append(("sin/cos in [-1,1]", f"FAIL - sin:[{feats[:,0].min():.3f},{feats[:,0].max():.3f}] cos:[{feats[:,1].min():.3f},{feats[:,1].max():.3f}]"))
            all_ok = False

        # Check 3: norm_dist in [0, 1]
        dist_ok = feats[:, 2].min() >= -0.01 and feats[:, 2].max() <= 1.01
        if dist_ok:
            checks.append(("norm_dist in [0,1]", "PASS"))
        else:
            checks.append(("norm_dist in [0,1]", f"FAIL - range:[{feats[:,2].min():.3f},{feats[:,2].max():.3f}]"))
            all_ok = False

        # Check 4: pen_up is binary {0, 1}
        pen_vals = set(np.round(feats[:, 3], 1).tolist())
        if pen_vals.issubset({0.0, 1.0}):
            checks.append(("pen_up binary {0,1}", "PASS"))
        else:
            checks.append(("pen_up binary {0,1}", f"FAIL - values:{pen_vals}"))
            all_ok = False

        # Check 5: n_sampled <= n_raw (RDP can only reduce)
        if n_sampled <= n_raw:
            checks.append(("RDP reduces points", "PASS"))
        else:
            checks.append(("RDP reduces points", f"FAIL - sampled({n_sampled}) > raw({n_raw})"))
            all_ok = False

        # Print checks
        for name, result in checks:
            icon = "✓" if result == "PASS" else "✗"
            print(f"  {icon} {name}: {result}")

        # Print first 3 feature rows as sample
        print(f"  Sample features (first 3 rows):")
        for row in feats[:3]:
            print(f"    sin={row[0]:+.4f}  cos={row[1]:+.4f}  dist={row[2]:.4f}  pen_up={row[3]:.0f}")

        # Print pen_up positions
        pen_up_indices = np.where(feats[:, 3] == 1.0)[0].tolist()
        print(f"  pen_up=1 at indices: {pen_up_indices}")
        print(f"  (should be at end of each stroke, total={len(sym['strokes'])} strokes)")

    print(f"\n{'='*65}")
    if all_ok:
        print("ALL CHECKS PASSED - Step 1 is correct")
        print("Confirm this output looks correct, then we move to Step 2")
    else:
        print("SOME CHECKS FAILED - Fix before moving to Step 2")
    print("=" * 65)




# ─────────────────────────────────────────────────────────────────────────────
# BATCH VERIFICATION ACROSS MULTIPLE FILES AND FILE TYPES
# ─────────────────────────────────────────────────────────────────────────────

def batch_verify(inkml_dir, n_per_type=5):
    """
    Test Step 1 on multiple files across all inkml structure types.
    Picks n_per_type files from each wrapper-label category.
    Reports pass/fail counts and any failures in detail.
    """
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

    # test n_per_type from each category
    total_syms  = 0
    total_pass  = 0
    total_fail  = 0
    fail_details= []

    print(f"\nTesting {n_per_type} files per category...")
    for cat, flist in sorted(categories.items()):
        sample = random.sample(flist, min(n_per_type, len(flist)))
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
                    feats, n_raw, n_sampled = extract_stroke_features(sym["strokes"], epsilon=2.0)
                except Exception as e:
                    fail_details.append((fname, f"FEAT_ERROR sym={sym['label']}", str(e)))
                    cat_fail += 1
                    total_fail += 1
                    continue

                # run all checks
                checks_ok = True

                # shape
                if not (feats.ndim == 2 and feats.shape[1] == 4):
                    fail_details.append((fname, f"SHAPE sym={sym['label']}", str(feats.shape)))
                    checks_ok = False

                # sin/cos range
                if not (feats[:,0].min()>=-1.01 and feats[:,0].max()<=1.01 and
                        feats[:,1].min()>=-1.01 and feats[:,1].max()<=1.01):
                    fail_details.append((fname, f"SINCOS sym={sym['label']}",
                        f"sin:[{feats[:,0].min():.3f},{feats[:,0].max():.3f}]"))
                    checks_ok = False

                # norm_dist
                if not (feats[:,2].min()>=-0.01 and feats[:,2].max()<=1.01):
                    fail_details.append((fname, f"DIST sym={sym['label']}",
                        f"range:[{feats[:,2].min():.4f},{feats[:,2].max():.4f}]"))
                    checks_ok = False

                # pen_up binary
                pen_vals = set(np.round(feats[:,3],1).tolist())
                if not pen_vals.issubset({0.0,1.0}):
                    fail_details.append((fname, f"PENUP sym={sym['label']}", str(pen_vals)))
                    checks_ok = False

                # rdp reduces
                if n_sampled > n_raw:
                    fail_details.append((fname, f"RDP sym={sym['label']}",
                        f"sampled {n_sampled} > raw {n_raw}"))
                    checks_ok = False

                if checks_ok:
                    cat_pass += 1
                    total_pass += 1
                else:
                    cat_fail += 1
                    total_fail += 1

        print(f"  '{cat}': tested {len(sample)} files  PASS={cat_pass} FAIL={cat_fail}")

    print(f"\n{'='*65}")
    print(f"BATCH SUMMARY")
    print(f"  Total symbols tested : {total_syms}")
    print(f"  PASS                 : {total_pass}")
    print(f"  FAIL                 : {total_fail}")
    if fail_details:
        print(f"\n  FAILURES:")
        for fname, reason, detail in fail_details[:20]:
            print(f"    {fname} | {reason} | {detail}")
    else:
        print(f"\n  ALL SYMBOLS PASSED - Step 1 verified across all file types")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()

    print()
    INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
    print("\n" + "="*65)
    print("BATCH VERIFICATION ACROSS ALL FILE TYPES")
    print("="*65)
    batch_verify(INKML_DIR, n_per_type=20)

