"""
debug_above_below.py
====================
Verifies the Above vs Below spatial feature issue.

Checks:
1. What is the actual dy (cy_j - cy_i) for Above vs Below pairs?
2. Is sign(dy) a perfect discriminator?
3. What features currently distinguish Above from Below?

Run:
    python debug_above_below.py
"""

import os, sys, math
import numpy as np
import xml.etree.ElementTree as ET
from collections import defaultdict

TEST_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\test"
TEST_LABEL     = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_test.txt"
TRAIN_INKML_DIR= r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
TRAIN_LABEL    = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_train.txt"

sys.path.insert(0,'.')
import crohme_egat_train as _train
_train.WRAPPER_LABELS = {
    "Segmentation","Connected Strk","From ITF","Closest Strk",
    "by hand","By Hand","segmentation","connected strk","from itf","closest strk"
}
from crohme_egat_train import (
    parse_label_file, parse_relation_string,
    align_to_txt
)

NS = {"ink":"http://www.w3.org/2003/InkML"}

def parse_inkml(filepath):
    return _train.parse_inkml(filepath)

LABEL_NORM = {"COMMA":","}
def norm_label(l): return LABEL_NORM.get(l,l)


def collect_pairs(inkml_dir, label_file, target_rels, max_files=None):
    """Collect spatial features for target relations."""
    label_map = parse_label_file(label_file)
    stems     = list(label_map.keys())
    if max_files:
        stems = stems[:max_files]

    records = defaultdict(list)  # rel -> list of {dy, dy_raw, dy_norm, src, dst, size_ratio}

    for stem in stems:
        rel_str  = label_map[stem]
        txt_syms, pairs = parse_relation_string(rel_str)
        if not pairs: continue

        # filter to target relations
        tgt_pairs = [(s,r,t) for s,r,t in pairs if r in target_rels]
        if not tgt_pairs: continue

        path    = os.path.join(inkml_dir, stem+".inkml")
        if not os.path.isfile(path): continue

        symbols = parse_inkml(path)
        if not symbols: continue
        symbols = align_to_txt(symbols, txt_syms)
        N = len(symbols)

        # expression bounding box
        cxs = [s["cx"] for s in symbols]
        cys = [s["cy"] for s in symbols]
        gw  = max(cxs)-min(cxs)+1
        gh  = max(cys)-min(cys)+1

        for si, rel, ti in tgt_pairs:
            if si>=N or ti>=N: continue
            src = symbols[si]; dst = symbols[ti]

            dy_raw  = dst["cy"] - src["cy"]   # raw pixel difference
            dy_norm = dy_raw / (gh + 1e-6)    # normalised (current feature)
            h_ratio = dst["h"] / (src["h"] + 1e-6)

            records[rel].append({
                "dy_raw"   : dy_raw,
                "dy_norm"  : dy_norm,
                "h_ratio"  : h_ratio,
                "src"      : src["label"],
                "dst"      : dst["label"],
                "src_h"    : src["h"],
                "dst_h"    : dst["h"],
            })

    return records


def main():
    print("="*65)
    print("ABOVE vs BELOW SPATIAL FEATURE ANALYSIS")
    print("="*65)

    # collect from BOTH train and test
    print("\nCollecting from train set...")
    train_recs = collect_pairs(TRAIN_INKML_DIR, TRAIN_LABEL,
                               {"Above","Below"}, max_files=None)
    print("Collecting from test set...")
    test_recs  = collect_pairs(TEST_INKML_DIR,  TEST_LABEL,
                               {"Above","Below"}, max_files=None)

    for split, recs in [("TRAIN", train_recs), ("TEST", test_recs)]:
        print(f"\n{'─'*65}")
        print(f"{split} SET:")

        for rel in ["Above","Below"]:
            data = recs[rel]
            if not data:
                print(f"  {rel}: NO DATA"); continue

            dys     = [d["dy_raw"]  for d in data]
            dyns    = [d["dy_norm"] for d in data]
            hrs     = [d["h_ratio"] for d in data]

            pos_dy  = sum(1 for d in dys if d > 0)
            neg_dy  = sum(1 for d in dys if d < 0)
            zero_dy = sum(1 for d in dys if d == 0)

            print(f"\n  {rel} ({len(data)} pairs):")
            print(f"    dy_raw  : min={min(dys):>8.1f}  max={max(dys):>8.1f}  "
                  f"mean={np.mean(dys):>8.1f}  std={np.std(dys):>8.1f}")
            print(f"    dy_norm : min={min(dyns):>8.3f}  max={max(dyns):>8.3f}  "
                  f"mean={np.mean(dyns):>8.3f}  std={np.std(dyns):>8.3f}")
            print(f"    sign(dy): pos(dst below src)={pos_dy}  "
                  f"neg(dst above src)={neg_dy}  zero={zero_dy}")
            print(f"    h_ratio : min={min(hrs):>6.3f}  max={max(hrs):>6.3f}  "
                  f"mean={np.mean(hrs):>6.3f}")

            # show examples
            print(f"    Examples (src → dst  |  dy_raw  |  dy_norm):")
            for d in data[:5]:
                sign = "↓" if d["dy_raw"]>0 else "↑"
                print(f"      {d['src']:>8} → {d['dst']:<8}  "
                      f"dy={d['dy_raw']:>8.1f} {sign}  "
                      f"dy_norm={d['dy_norm']:>7.3f}")

    # ── KEY CHECK: is sign(dy) a perfect separator? ──────────────────────────
    print(f"\n{'─'*65}")
    print("KEY CHECK: Can sign(dy_raw) perfectly separate Above from Below?")
    print("(inkml Y axis: larger Y = lower on screen)")
    print()

    for split, recs in [("TRAIN", train_recs), ("TEST", test_recs)]:
        above = recs["Above"]; below = recs["Below"]
        if not above or not below:
            print(f"  {split}: insufficient data"); continue

        # Above: dst is visually above src → dst.cy < src.cy → dy_raw < 0
        # Below: dst is visually below src → dst.cy > src.cy → dy_raw > 0
        above_neg = sum(1 for d in above if d["dy_raw"] < 0)
        above_pos = sum(1 for d in above if d["dy_raw"] > 0)
        below_neg = sum(1 for d in below if d["dy_raw"] < 0)
        below_pos = sum(1 for d in below if d["dy_raw"] > 0)

        print(f"  {split}:")
        print(f"    Above pairs: dy<0={above_neg}  dy>0={above_pos}  "
              f"(correct direction = dy<0 = {100*above_neg/max(len(above),1):.1f}%)")
        print(f"    Below pairs: dy>0={below_pos}  dy<0={below_neg}  "
              f"(correct direction = dy>0 = {100*below_pos/max(len(below),1):.1f}%)")

        # separation accuracy using sign(dy)
        correct = above_neg + below_pos
        total   = len(above) + len(below)
        print(f"    sign(dy) separation accuracy: {correct}/{total} = "
              f"{100*correct/max(total,1):.1f}%")

        if 100*correct/max(total,1) > 95:
            print(f"    ✓ sign(dy) IS a near-perfect separator for Above/Below")
            print(f"      → Adding explicit sign(dy) feature will fix Above/Below confusion")
        else:
            print(f"    ✗ sign(dy) is NOT reliable — need different approach")

    # ── WHAT FEATURE IS CURRENTLY USED ───────────────────────────────────────
    print(f"\n{'─'*65}")
    print("CURRENT FEATURE (dy_norm = dy / global_height):")
    print("  Problem: global_height varies per expression")
    print("  A small expression has small global_height → dy_norm is LARGE")
    print("  A large expression has large global_height → dy_norm is SMALL")
    print("  So same physical Above relationship has DIFFERENT dy_norm values")
    print()
    print("PROPOSED NEW FEATURE (sign_dy + normalized by src symbol height):")
    print("  sign_dy = sign(cy_j - cy_i)  ∈ {-1, 0, +1}")
    print("  dy_by_src_h = (cy_j - cy_i) / src.h  (expression-independent)")
    print("  These two features together are scale-invariant and expression-invariant")

    print(f"\n{'='*65}")
    print("RECOMMENDATION:")
    print("  Add 2 new features to spatial_pair_feature():")
    print("    feature[14] = sign(cy_j - cy_i)          # direction indicator")
    print("    feature[15] = (cy_j - cy_i) / src.h      # normalised by symbol height")
    print("  edge_dim changes from 14 → 16")
    print("="*65)


if __name__ == "__main__":
    main()
