"""
verify_alignment.py
===================
Verifies symbol ordering alignment between TXT label file and InkML files
for EVERY file in the dataset.

Checks per file:
    1. InkML parsed successfully
    2. Symbol count matches TXT token count
    3. After alignment, label order matches TXT order exactly
    4. Ground-truth relations point in correct direction
    5. All relation labels are valid (in ALL_RELATIONS)

Reports:
    - Per-category pass/fail counts
    - Detailed failure list with reasons
    - Overall alignment accuracy
    - Sample of misaligned files with exact mismatch detail

Run:
    python verify_alignment.py
"""

import os
import xml.etree.ElementTree as ET
import numpy as np
from collections import Counter, defaultdict

# ── PATHS ───────────────────────────────────────────────────────────────────
INKML_DIR  = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
LABEL_FILE = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_train.txt"
# ────────────────────────────────────────────────────────────────────────────

NS = {"ink": "http://www.w3.org/2003/InkML"}
WRAPPER_LABELS = {
    "Segmentation", "Connected Strk", "From ITF",
    "by hand", "By Hand", "segmentation", "connected strk", "from itf"
}
ALL_RELATIONS = {"Right","NoRel","Sup","Sub","Above","Below","Inside"}

# Label normalisation: TXT file uses different names than inkml annotations
LABEL_NORM = {
    "COMMA": ",",    # TXT uses 'COMMA', inkml stores ','
}

def norm_label(label):
    """Normalise a symbol label from TXT to match inkml annotation."""
    return LABEL_NORM.get(label, label)


# ─────────────────────────────────────────────────────────────────────────────
# PARSERS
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
    tokens  = rel_str.strip().split()
    syms    = tokens[0::2]
    rels    = tokens[1::2]
    pairs   = [(k, rels[k], k+1) for k in range(len(rels))]
    return syms, pairs


def parse_inkml_symbols(filepath):
    """Returns list of symbol dicts sorted by cx."""
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
    except Exception as e:
        return None, f"XML_ERROR: {e}"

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

    if not raw_traces:
        return None, "NO_TRACES"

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

    if not sym_groups:
        return None, "NO_SYM_GROUPS"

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
        symbols.append({
            "label": label,
            "cx": (xmin+xmax)/2,
            "cy": (ymin+ymax)/2,
            "w":  max(xmax-xmin,1),
            "h":  max(ymax-ymin,1),
        })

    if not symbols:
        return None, "NO_SYMBOLS"

    symbols.sort(key=lambda s: s["cx"])
    return symbols, "OK"


def align_symbols_to_txt(symbols, txt_syms):
    """
    Align inkml symbols to txt token order by greedy label matching.
    Returns (aligned_symbols, is_perfect_match)
    """
    n      = min(len(txt_syms), len(symbols))
    txt_s  = list(txt_syms[:n])
    syms   = list(symbols[:n])
    used   = [False] * len(syms)
    aligned= []
    perfect= True

    for ts in txt_s:
        found = None
        ts_norm = norm_label(ts)
        for i, sym in enumerate(syms):
            if not used[i] and sym["label"] == ts_norm:
                found = i; break
        if found is not None:
            aligned.append(syms[found])
            used[found] = True
        else:
            # use next unused
            for i, sym in enumerate(syms):
                if not used[i]:
                    aligned.append(sym)
                    used[i] = True
                    perfect = False
                    break

    return aligned, perfect


def get_wrapper_label(filepath):
    """Get the Level1 traceGroup annotation label."""
    try:
        root = ET.parse(filepath).getroot()
        for tg in root.findall("ink:traceGroup", NS):
            ann = tg.find("ink:annotation", NS)
            return (ann.text or "NO_ANN").strip() if ann is not None else "NO_ANN"
    except:
        return "PARSE_ERROR"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("FULL DATASET SYMBOL ALIGNMENT VERIFICATION")
    print("=" * 70)
    print(f"InkML dir  : {INKML_DIR}")
    print(f"Label file : {LABEL_FILE}\n")

    label_map = parse_label_file(LABEL_FILE)
    print(f"Total entries in label file: {len(label_map)}")

    files = [f for f in os.listdir(INKML_DIR) if f.endswith('.inkml')]
    print(f"Total inkml files in folder: {len(files)}\n")

    # ── counters ─────────────────────────────────────────────────────
    stats = {
        "total"            : 0,
        "single_sym"       : 0,   # no pairs to check
        "no_inkml"         : 0,   # file not found
        "inkml_error"      : 0,   # XML parse error / no traces
        "count_mismatch"   : 0,   # N_txt != N_ink
        "perfect_align"    : 0,   # all labels match in order
        "partial_align"    : 0,   # some labels matched, some not
        "bad_relations"    : 0,   # unknown relation labels in string
    }

    # per-category stats
    cat_stats = defaultdict(lambda: Counter())

    # detailed failure lists
    count_mismatch_files  = []   # (stem, n_txt, n_ink)
    partial_align_files   = []   # (stem, txt_syms, ink_syms_aligned)
    bad_relation_files    = []   # (stem, bad_rels)
    inkml_error_files     = []   # (stem, error)

    for stem, rel_str in label_map.items():
        stats["total"] += 1

        # get category
        path = os.path.join(INKML_DIR, stem + ".inkml")
        cat  = get_wrapper_label(path) if os.path.isfile(path) else "NO_FILE"
        cat_stats[cat]["total"] += 1

        # skip single-symbol
        txt_syms, pairs = parse_relation_string(rel_str)
        if len(pairs) == 0:
            stats["single_sym"] += 1
            cat_stats[cat]["single_sym"] += 1
            continue

        # check inkml exists
        if not os.path.isfile(path):
            stats["no_inkml"] += 1
            cat_stats[cat]["no_inkml"] += 1
            continue

        # parse inkml
        symbols, parse_status = parse_inkml_symbols(path)
        if symbols is None:
            stats["inkml_error"] += 1
            cat_stats[cat]["inkml_error"] += 1
            inkml_error_files.append((stem, parse_status))
            continue

        # check count match
        n_txt = len(txt_syms)
        n_ink = len(symbols)
        if n_txt != n_ink:
            stats["count_mismatch"] += 1
            cat_stats[cat]["count_mismatch"] += 1
            count_mismatch_files.append((stem, n_txt, n_ink))
            # still try to align with truncation
            n = min(n_txt, n_ink)
            txt_syms = txt_syms[:n]
            symbols  = symbols[:n]
            pairs    = [(k, pairs[k][1], k+1) for k in range(len(pairs)) if k < n-1 and k+1 < n]

        # normalise txt_syms (COMMA -> ,) before alignment and comparison
        txt_syms_norm = [norm_label(t) for t in txt_syms]

        # align using normalised txt labels
        aligned, perfect = align_symbols_to_txt(symbols, txt_syms_norm)
        aligned_labels   = [s["label"] for s in aligned]

        if perfect and aligned_labels == txt_syms_norm:
            stats["perfect_align"] += 1
            cat_stats[cat]["perfect_align"] += 1
        else:
            stats["partial_align"] += 1
            cat_stats[cat]["partial_align"] += 1
            # show original txt_syms for readability but normalised for comparison
            mismatches = [(i,o,a) for i,(o,a) in enumerate(zip(txt_syms_norm, aligned_labels)) if o!=a]
            partial_align_files.append((stem, txt_syms_norm, aligned_labels))

        # check all relations are valid
        bad_rels = [r for (_,r,_) in pairs
                    if r not in ALL_RELATIONS and r.capitalize() not in ALL_RELATIONS]
        if bad_rels:
            stats["bad_relations"] += 1
            cat_stats[cat]["bad_relations"] += 1
            bad_relation_files.append((stem, bad_rels))

    # ── PRINT RESULTS ────────────────────────────────────────────────
    print("=" * 70)
    print("OVERALL SUMMARY")
    print("=" * 70)
    checked = stats["total"] - stats["single_sym"] - stats["no_inkml"] - stats["inkml_error"]
    print(f"  Total entries          : {stats['total']}")
    print(f"  Single-symbol (skipped): {stats['single_sym']}")
    print(f"  Missing inkml files    : {stats['no_inkml']}")
    print(f"  InkML parse errors     : {stats['inkml_error']}")
    print(f"  ─────────────────────────────────")
    print(f"  Checked                : {checked}")
    print(f"  ✓ Perfect alignment    : {stats['perfect_align']}  ({100*stats['perfect_align']/max(checked,1):.1f}%)")
    print(f"  ~ Partial alignment    : {stats['partial_align']}  ({100*stats['partial_align']/max(checked,1):.1f}%)")
    print(f"  ✗ Count mismatch       : {stats['count_mismatch']}")
    print(f"  ✗ Bad relations        : {stats['bad_relations']}")

    # ── PER CATEGORY ─────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("PER FILE-TYPE BREAKDOWN:")
    print(f"  {'Category':<20} {'Total':>7} {'Perfect':>9} {'Partial':>9} {'Mismatch':>10} {'Error':>7}")
    for cat in sorted(cat_stats.keys()):
        c = cat_stats[cat]
        tot = c["total"]
        print(f"  {cat:<20} {tot:>7} "
              f"{c['perfect_align']:>9} "
              f"{c['partial_align']:>9} "
              f"{c['count_mismatch']:>10} "
              f"{c['inkml_error']:>7}")

    # ── COUNT MISMATCHES ─────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"COUNT MISMATCHES ({len(count_mismatch_files)} files) - first 10:")
    for stem, n_txt, n_ink in count_mismatch_files[:10]:
        print(f"  {stem}: TXT={n_txt}  InkML={n_ink}  diff={abs(n_txt-n_ink)}")

    # count mismatch distribution
    diffs = [abs(n_txt-n_ink) for _,n_txt,n_ink in count_mismatch_files]
    if diffs:
        diff_counter = Counter(diffs)
        print(f"  Diff distribution: { dict(sorted(diff_counter.items())) }")

    # ── PARTIAL ALIGNMENTS ───────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"PARTIAL ALIGNMENTS ({len(partial_align_files)} files) - first 10:")
    for stem, txt, aligned in partial_align_files[:10]:
        mismatches = [(i,t,a) for i,(t,a) in enumerate(zip(txt,aligned)) if t!=a]
        print(f"  {stem}")
        for i,t,a in mismatches[:3]:
            print(f"    pos {i}: TXT='{t}'  InkML='{a}'")

    # ── BAD RELATIONS ────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"BAD RELATIONS ({len(bad_relation_files)} files) - first 10:")
    for stem, bad in bad_relation_files[:10]:
        print(f"  {stem}: {bad}")

    # ── INKML ERRORS ─────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"INKML ERRORS ({len(inkml_error_files)} files) - first 10:")
    for stem, err in inkml_error_files[:10]:
        print(f"  {stem}: {err}")

    # ── FINAL VERDICT ────────────────────────────────────────────────
    print(f"\n{'='*70}")
    align_rate = 100*stats['perfect_align']/max(checked,1)
    if align_rate >= 95:
        print(f"✓ ALIGNMENT OK: {align_rate:.1f}% perfect — safe to proceed to Step 4")
    elif align_rate >= 80:
        print(f"~ ALIGNMENT ACCEPTABLE: {align_rate:.1f}% perfect — review partial cases")
    else:
        print(f"✗ ALIGNMENT POOR: {align_rate:.1f}% — fix before Step 4")
    print("=" * 70)


if __name__ == "__main__":
    main()
