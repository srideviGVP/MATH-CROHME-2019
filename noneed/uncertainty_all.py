"""
uncertainty_all.py
==================
Analyses inconsistency for ALL 7 relations.
For every test pair, computes:
1. Confidence (softmax probability of top prediction)
2. Margin (top prob - second prob)
3. Bracket depth features
4. Whether prediction was correct

Tells us PER RELATION:
- Is the model uncertain (low margin) or systematically wrong (high margin)?
- Which confusion pairs are most common?
- Does bracket depth correlate with errors?

Run:
    python uncertainty_all.py
"""

import os, math, sys
import numpy as np
import torch
import torch.nn.functional as F
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter

TEST_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\test"
TEST_LABEL     = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_test.txt"
MODEL_PATH     = "crohme_egat.pth"

sys.path.insert(0, '.')
from crohme_egat_train import (
    StrokeBiLSTM, EGATRelationClassifier,
    parse_label_file, parse_relation_string,
    align_to_txt, build_sample
)
import crohme_egat_train as _train

# Override WRAPPER_LABELS to include test-set specific labels
_train.WRAPPER_LABELS = {
    "Segmentation","Connected Strk","From ITF","Closest Strk",
    "by hand","By Hand","segmentation","connected strk","from itf","closest strk"
}

def parse_inkml(filepath):
    """Wrapper that uses updated WRAPPER_LABELS."""
    return _train.parse_inkml(filepath)

ALL_RELATIONS = ["Right","NoRel","Sup","Sub","Above","Below","Inside"]
REL2IDX       = {r:i for i,r in enumerate(ALL_RELATIONS)}
IDX2REL       = {i:r for r,i in REL2IDX.items()}
LABEL_NORM    = {"COMMA": ","}
def norm_label(l): return LABEL_NORM.get(l,l)


def compute_bracket_depth(sym_labels):
    depths = []; depth = 0
    for lbl in sym_labels:
        if lbl in ('(','[','{','\\{'):
            depth += 1; depths.append(depth)
        elif lbl in (')',']','}','\\}'):
            depths.append(depth); depth = max(0,depth-1)
        else:
            depths.append(depth)
    return depths


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    lstm_model = StrokeBiLSTM(4,64,3,0.3).to(device)
    egat_model = EGATRelationClassifier(128,14,128,4,2,7,0.3).to(device)
    lstm_model.load_state_dict(checkpoint["lstm_state"])
    egat_model.load_state_dict(checkpoint["egat_state"])
    lstm_model.eval(); egat_model.eval()
    print(f"Model loaded — epoch {checkpoint['epoch']}  acc={checkpoint['acc']:.2f}%\n")

    label_map = parse_label_file(TEST_LABEL)

    # per-relation storage
    # analyses[gt_rel] = list of dicts
    analyses = defaultdict(list)
    confusion = Counter()   # (gt, pred) counts

    n_expr = 0
    for stem, rel_str in label_map.items():
        txt_syms, pairs = parse_relation_string(rel_str)
        if not pairs: continue

        path = os.path.join(TEST_INKML_DIR, stem+".inkml")
        if not os.path.isfile(path): continue

        symbols = parse_inkml(path)
        if not symbols: continue
        symbols = align_to_txt(symbols, txt_syms)
        if len(symbols) < 2: continue

        N          = len(symbols)
        sym_labels = [s["label"] for s in symbols]
        depths     = compute_bracket_depth(sym_labels)

        try:
            sample = build_sample(symbols, pairs, lstm_model, device)
        except:
            continue
        if sample is None: continue

        with torch.no_grad():
            logits = egat_model(sample["node_feats"],
                                 sample["edge_index"],
                                 sample["edge_feats"])
            probs  = F.softmax(logits, dim=-1)

        ei  = sample["edge_index"].cpu()
        lbl = sample["labels"].cpu()

        for idx in range(lbl.shape[0]):
            gt_idx = int(lbl[idx])
            if gt_idx < 0: continue

            gt_rel   = IDX2REL[gt_idx]
            p_vec    = probs[idx].cpu().numpy()
            pred_idx = int(p_vec.argmax())
            pred_rel = IDX2REL[pred_idx]
            conf     = float(p_vec[pred_idx])
            top2     = sorted(p_vec, reverse=True)
            margin   = float(top2[0]-top2[1])
            correct  = gt_rel == pred_rel

            si = int(ei[0,idx])
            ti = int(ei[1,idx])
            dd = depths[ti]-depths[si] if ti<len(depths) and si<len(depths) else 0
            between = sym_labels[min(si,ti)+1:max(si,ti)]
            bcross  = any(s in ('(',')','{','}','[',']') for s in between)

            analyses[gt_rel].append({
                "src":sym_labels[si] if si<N else "?",
                "dst":sym_labels[ti] if ti<N else "?",
                "pred":pred_rel, "correct":correct,
                "conf":conf, "margin":margin,
                "delta_depth":dd, "bracket_crossed":bcross,
                "all_probs": p_vec,
            })
            confusion[(gt_rel, pred_rel)] += 1

        n_expr += 1

    print(f"Processed {n_expr} expressions\n")

    # ── PER-RELATION SUMMARY ─────────────────────────────────────────────────
    print("="*72)
    print("PER-RELATION ANALYSIS — ALL 7 RELATIONS")
    print("="*72)
    print(f"\n{'Relation':<10} {'Total':>6} {'Acc%':>6} {'Conf✓':>7} {'Conf✗':>7} {'Marg✓':>7} {'Marg✗':>7} {'Verdict'}")
    print("─"*72)

    for rel in ALL_RELATIONS:
        grp     = analyses[rel]
        if not grp: continue
        correct = [a for a in grp if a["correct"]]
        wrong   = [a for a in grp if not a["correct"]]
        acc     = 100*len(correct)/len(grp)

        conf_c  = np.mean([a["conf"]   for a in correct]) if correct else 0
        conf_w  = np.mean([a["conf"]   for a in wrong])   if wrong   else 0
        marg_c  = np.mean([a["margin"] for a in correct]) if correct else 0
        marg_w  = np.mean([a["margin"] for a in wrong])   if wrong   else 0

        # verdict
        if not wrong:
            verdict = "PERFECT"
        elif marg_w < 0.15:
            verdict = "UNCERTAIN → needs context"
        elif conf_w > 0.7:
            verdict = "SYSTEMATIC → needs new features"
        else:
            verdict = "MIXED"

        print(f"{rel:<10} {len(grp):>6} {acc:>6.1f} {conf_c:>7.3f} {conf_w:>7.3f} "
              f"{marg_c:>7.3f} {marg_w:>7.3f}  {verdict}")

    # ── CONFUSION MATRIX ─────────────────────────────────────────────────────
    print(f"\n{'─'*72}")
    print("CONFUSION MATRIX (rows=GT, cols=Pred)  — counts")
    print(f"{'':>10}", end="")
    for r in ALL_RELATIONS: print(f"{r:>8}", end="")
    print()
    for gt in ALL_RELATIONS:
        print(f"{gt:<10}", end="")
        for pred in ALL_RELATIONS:
            cnt = confusion.get((gt,pred),0)
            mark = f"[{cnt}]" if gt==pred else f" {cnt} "
            print(f"{mark:>8}", end="")
        print()

    # ── TOP ERRORS PER RELATION ───────────────────────────────────────────────
    print(f"\n{'─'*72}")
    print("TOP WRONG PREDICTIONS PER RELATION:")
    for rel in ALL_RELATIONS:
        wrong = [a for a in analyses[rel] if not a["correct"]]
        if not wrong: continue
        top_confused = Counter(a["pred"] for a in wrong).most_common(3)
        avg_margin   = np.mean([a["margin"] for a in wrong])
        avg_dd       = np.mean([abs(a["delta_depth"]) for a in wrong])
        pct_bracket  = 100*sum(a["bracket_crossed"] for a in wrong)/len(wrong)

        print(f"\n  {rel} → wrong {len(wrong)}x  avg_margin={avg_margin:.3f}  "
              f"avg|Δdepth|={avg_dd:.2f}  bracket_crossed={pct_bracket:.1f}%")
        print(f"    Most confused with: ", end="")
        for pred,cnt in top_confused:
            print(f"{pred}({cnt}x)  ", end="")
        print()

        # show 3 examples
        print(f"    Examples (src→dst | margin | Δdepth | bracket):")
        for a in wrong[:3]:
            print(f"      {a['src']:>8}→{a['dst']:<8}  "
                  f"margin={a['margin']:.3f}  Δd={a['delta_depth']:>2}  "
                  f"bracket={a['bracket_crossed']}")

    # ── BRACKET DEPTH EFFECTIVENESS ───────────────────────────────────────────
    print(f"\n{'─'*72}")
    print("BRACKET DEPTH FEATURE IMPACT ESTIMATE:")
    print("  (% of wrong predictions where bracket_crossed=True OR |Δdepth|>0)")
    print(f"  {'Relation':<10} {'Wrong':>6} {'bracket_helps':>14} {'Est. fixable':>13}")
    for rel in ALL_RELATIONS:
        wrong = [a for a in analyses[rel] if not a["correct"]]
        if not wrong: continue
        can_help = sum(1 for a in wrong
                      if a["bracket_crossed"] or abs(a["delta_depth"])>0)
        print(f"  {rel:<10} {len(wrong):>6} {can_help:>14} "
              f"{100*can_help/len(wrong):>12.1f}%")

    print(f"\n{'='*72}")
    print("OVERALL RECOMMENDATION:")
    total_wrong  = sum(len([a for a in analyses[r] if not a["correct"]])
                      for r in ALL_RELATIONS)
    total_bracket= sum(sum(1 for a in analyses[r]
                          if not a["correct"] and
                          (a["bracket_crossed"] or abs(a["delta_depth"])>0))
                      for r in ALL_RELATIONS)
    print(f"  Total wrong predictions : {total_wrong}")
    print(f"  Fixable by bracket depth: {total_bracket} "
          f"({100*total_bracket/max(total_wrong,1):.1f}%)")
    print("="*72)


if __name__ == "__main__":
    main()
