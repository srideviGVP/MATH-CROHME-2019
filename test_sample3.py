"""
test_sample.py
==============
Tests the full pipeline on N_SAMPLES expressions:

  1. Load crohme_egat.pth
  2. For each test InkML:
       a. Parse symbols
       b. Run EGAT -> get consecutive relation predictions
       c. Compare predicted relations vs GT relations (from label file)
       d. Build layout tree from predictions
       e. Generate LaTeX from tree
       f. Extract GT LaTeX from <annotation type="truth"> in InkML
       g. Compare strings -> Expression Rate

Output files (4 buckets):
  correct_rel_latex_match.txt    -- perfect relations  + LaTeX YES ✓
  correct_rel_latex_nomatch.txt  -- perfect relations  + LaTeX NO  ✗
  partial_rel_latex_match.txt    -- imperfect relations + LaTeX YES ✓
  partial_rel_latex_nomatch.txt  -- imperfect relations + LaTeX NO  ✗

Run:
    python test_sample.py
    python test_sample.py --n 100
    python test_sample.py --n 10 --start 20
"""

import os, sys, re, argparse
import xml.etree.ElementTree as ET
import numpy as np
import torch
import torch.nn.functional as F

# ── import from existing training file ───────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crohme_egat_train5 import (
    StrokeBiLSTM, EGATRelationClassifier,
    parse_inkml, parse_label_file, parse_relation_string,
    align_to_txt, extract_stroke_features, spatial_pair_feature,
    sym_to_onehot, VOCAB_SIZE, ALL_RELATIONS, IDX2REL,
    NS, TEST_INKML_DIR, TEST_LABEL,
)
from build_tree import get_consecutive_relations, build_tree, tree_to_latex

# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\relationmodel\crohme_egat.pth"
NS_INK     = {"ink": "http://www.w3.org/2003/InkML"}

# ── 4 output files ────────────────────────────────────────────────────────────
F_CORR_YES = "correct_rel_latex_match.txt"    # perfect rel  + LaTeX YES
F_CORR_NO  = "correct_rel_latex_nomatch.txt"  # perfect rel  + LaTeX NO
F_PART_YES = "partial_rel_latex_match.txt"    # imperfect rel + LaTeX YES
F_PART_NO  = "partial_rel_latex_nomatch.txt"  # imperfect rel + LaTeX NO


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def extract_gt_latex(filepath):
    """Read <annotation type='truth'> from InkML."""
    try:
        root = ET.parse(filepath).getroot()
        for elem in root.iter():
            if elem.tag.endswith("annotation"):
                if elem.attrib.get("type", "").lower() == "truth":
                    text = (elem.text or "").strip()
                    text = text.strip("$").strip()
                    return text
    except Exception:
        pass
    return None


def build_egat_input(symbols, lstm_model, device):
    """Encode symbols -> node_feats, edge_index, edge_feats."""
    N = len(symbols)
    embeddings = []
    with torch.no_grad():
        for sym in symbols:
            feats   = extract_stroke_features(sym["strokes"])
            x       = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)
            sym_idx = sym_to_onehot(sym["label"])
            emb     = lstm_model.encode_with_identity(x, sym_idx, device)
            embeddings.append(emb)
    node_feats = torch.stack(embeddings)

    cxs = [s["cx"] for s in symbols]
    cys = [s["cy"] for s in symbols]
    gw  = max(cxs) - min(cxs) + 1
    gh  = max(cys) - min(cys) + 1

    src_list, dst_list, ef_list = [], [], []
    for i in range(N):
        for j in range(N):
            if i == j: continue
            src_list.append(i)
            dst_list.append(j)
            ef_list.append(spatial_pair_feature(symbols[i], symbols[j], gw, gh))

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long).to(device)
    edge_feats = torch.tensor(np.stack(ef_list), dtype=torch.float32).to(device)
    return node_feats, edge_index, edge_feats


def normalize(s):
    if not s:
        return ""
    s = s.strip().strip("$").strip()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\\left", "", s)
    s = re.sub(r"\\right", "", s)
    s = s.replace(r"\lt", "<").replace(r"\gt", ">")
    s = re.sub(r'\^\{([^{}])\}', r'^\1', s)     # ^{x} -> ^x
    s = re.sub(r'_\{([^{}])\}', r'_\1', s)      # _{x} -> _x
    s = re.sub(r'(?<!\\)\{([^{}])\}', r'\1', s) # {x} -> x
    return s


def format_sample(serial, stem, rel_str, sym_labels, gt_rels, pred_rels,
                  sample_rel_correct, sample_rel_total,
                  gt_latex, pred_latex, match):
    """Return a formatted string block for one sample."""
    norm_gt  = normalize(gt_latex) if gt_latex else ""
    norm_prd = normalize(pred_latex)
    return (
        f"{'='*60}\n"
        f"[{serial}] {stem}\n"
        f"  GT  raw  : {rel_str}\n"
        f"  Symbols  : {' '.join(sym_labels)}\n"
        f"  GT  rels : {' '.join(gt_rels)}\n"
        f"  PRD rels : {' '.join(pred_rels)}\n"
        f"  Rel acc  : {sample_rel_correct}/{sample_rel_total}\n"
        f"  GT  LaTeX: {gt_latex}\n"
        f"  PRD LaTeX: {pred_latex}\n"
        f"  GT  norm : {norm_gt}\n"
        f"  PRD norm : {norm_prd}\n"
        f"  Match    : {'YES ✓' if match else 'NO  ✗'}\n"
    )


def write_header(f, title, description):
    f.write(f"{title}\n")
    f.write(f"{description}\n")
    f.write(f"{'='*60}\n\n")


def write_bucket_summary(f, done, rel_correct, rel_total,
                         bucket_label, bucket_count, latex_match_count):
    f.write(
        f"\n{'='*60}\n"
        f"OVERALL SUMMARY\n"
        f"  Samples tested     : {done}\n"
        f"  Relation accuracy  : {rel_correct}/{rel_total} = "
        f"{rel_correct/max(rel_total,1)*100:.1f}%\n"
        f"\n{bucket_label}\n"
        f"  Samples in bucket  : {bucket_count}\n"
        f"  LaTeX matches      : {latex_match_count}/{bucket_count} = "
        f"{latex_match_count/max(bucket_count,1)*100:.1f}%\n"
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",     type=int, default=5,  help="number of samples")
    parser.add_argument("--start", type=int, default=0,  help="skip first N stems")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # ── load model ────────────────────────────────────────────────────────────
    ckpt = torch.load(MODEL_PATH, map_location=device)
    lstm_model = StrokeBiLSTM(4, 64, 3, 0.3).to(device)
    node_dim   = 128 + VOCAB_SIZE
    egat_model = EGATRelationClassifier(node_dim, 14, 128, 4, 2, 7, 0.3).to(device)
    lstm_model.load_state_dict(ckpt["lstm_state"])
    egat_model.load_state_dict(ckpt["egat_state"])
    lstm_model.eval()
    egat_model.eval()
    print(f"Model  : epoch={ckpt['epoch']}  train_acc={ckpt['acc']:.2f}%\n")

    # ── load test label file ──────────────────────────────────────────────────
    label_map = parse_label_file(TEST_LABEL)
    stems     = list(label_map.keys())[args.start:]

    # global counters
    done         = 0
    expr_correct = 0
    rel_correct  = 0
    rel_total    = 0

    # per-bucket counters
    counts = {"corr_yes": 0, "corr_no": 0, "part_yes": 0, "part_no": 0}

    with open(F_CORR_YES, "w", encoding="utf-8") as f_corr_yes, \
         open(F_CORR_NO,  "w", encoding="utf-8") as f_corr_no,  \
         open(F_PART_YES, "w", encoding="utf-8") as f_part_yes, \
         open(F_PART_NO,  "w", encoding="utf-8") as f_part_no:

        # ── file headers ──────────────────────────────────────────────────────
        write_header(f_corr_yes,
            "BUCKET 1 : Perfect Relations  +  LaTeX Match YES ✓",
            "All consecutive relations correct AND LaTeX string matches GT.")
        write_header(f_corr_no,
            "BUCKET 2 : Perfect Relations  +  LaTeX Match NO ✗",
            "All consecutive relations correct BUT LaTeX string does NOT match GT.\n"
            ">>> These are pure build_tree / tree_to_latex bugs. <<<")
        write_header(f_part_yes,
            "BUCKET 3 : Imperfect Relations  +  LaTeX Match YES ✓",
            "At least one relation wrong BUT LaTeX string still matches GT.\n"
            ">>> Lucky cases — wrong relations that cancel out. <<<")
        write_header(f_part_no,
            "BUCKET 4 : Imperfect Relations  +  LaTeX Match NO ✗",
            "At least one relation wrong AND LaTeX string does NOT match GT.\n"
            ">>> Primary target: fix relation prediction first. <<<")

        # ── main loop ─────────────────────────────────────────────────────────
        for stem in stems:
            if done >= args.n:
                break

            inkml_path = os.path.join(TEST_INKML_DIR, stem + ".inkml")
            if not os.path.isfile(inkml_path):
                continue

            # parse
            rel_str         = label_map[stem]
            txt_syms, pairs = parse_relation_string(rel_str)
            symbols         = parse_inkml(inkml_path)
            if not symbols or len(symbols) < 2:
                continue
            symbols = align_to_txt(symbols, txt_syms)
            if len(symbols) < 2:
                continue

            N          = len(symbols)
            gt_rels    = [rel for (_, rel, __) in pairs]
            sym_labels = [s["label"] for s in symbols]
            gt_latex   = extract_gt_latex(inkml_path)

            # encode + predict
            try:
                node_feats, edge_index, edge_feats = build_egat_input(
                    symbols, lstm_model, device
                )
            except Exception as e:
                print(f"[{stem}] encode error: {e}\n")
                continue

            with torch.no_grad():
                logits = egat_model(node_feats, edge_index, edge_feats)

            consec    = get_consecutive_relations(logits, edge_index, N)
            pred_rels = [rel for (_, rel, _) in consec]

            # relation accuracy
            sample_rel_correct = sum(p == g for p, g in zip(pred_rels, gt_rels))
            sample_rel_total   = len(gt_rels)
            rel_correct       += sample_rel_correct
            rel_total         += sample_rel_total

            is_perfect_rel = (sample_rel_correct == sample_rel_total)

            # build tree + LaTeX
            root       = build_tree(sym_labels, consec)
            pred_latex = tree_to_latex(root)

            # compare
            match = (normalize(pred_latex) == normalize(gt_latex)) if gt_latex else False
            if match:
                expr_correct += 1

            # format block
            block = format_sample(
                done + 1, stem, rel_str, sym_labels,
                gt_rels, pred_rels,
                sample_rel_correct, sample_rel_total,
                gt_latex, pred_latex, match
            )

            # ── route to one of the 4 files ───────────────────────────────────
            if is_perfect_rel and match:
                f_corr_yes.write(block)
                counts["corr_yes"] += 1
                bucket_tag = "[BUCKET-1 | CORR-REL | LATEX-YES ✓]"
            elif is_perfect_rel and not match:
                f_corr_no.write(block)
                counts["corr_no"] += 1
                bucket_tag = "[BUCKET-2 | CORR-REL | LATEX-NO  ✗]"
            elif not is_perfect_rel and match:
                f_part_yes.write(block)
                counts["part_yes"] += 1
                bucket_tag = "[BUCKET-3 | PART-REL | LATEX-YES ✓]"
            else:
                f_part_no.write(block)
                counts["part_no"] += 1
                bucket_tag = "[BUCKET-4 | PART-REL | LATEX-NO  ✗]"

            # print to console
            print(bucket_tag)
            print(block, end="")
            done += 1

        # ── write summaries to each file ──────────────────────────────────────
        write_bucket_summary(
            f_corr_yes, done, rel_correct, rel_total,
            "BUCKET 1 : Perfect Relations + LaTeX YES",
            counts["corr_yes"], counts["corr_yes"])

        write_bucket_summary(
            f_corr_no, done, rel_correct, rel_total,
            "BUCKET 2 : Perfect Relations + LaTeX NO  (build_tree bugs)",
            counts["corr_no"], 0)

        write_bucket_summary(
            f_part_yes, done, rel_correct, rel_total,
            "BUCKET 3 : Imperfect Relations + LaTeX YES  (lucky)",
            counts["part_yes"], counts["part_yes"])

        write_bucket_summary(
            f_part_no, done, rel_correct, rel_total,
            "BUCKET 4 : Imperfect Relations + LaTeX NO  (primary target)",
            counts["part_no"], 0)

    # ── final console summary ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Samples tested      : {done}")
    print(f"Relation accuracy   : {rel_correct}/{rel_total} = "
          f"{rel_correct/max(rel_total,1)*100:.1f}%")
    print(f"Expression Rate     : {expr_correct}/{done} = "
          f"{expr_correct/max(done,1)*100:.1f}%")
    print(f"\n{'='*60}")
    print(f"FILES WRITTEN:")
    print(f"  {F_CORR_YES:<42} {counts['corr_yes']:>4} samples")
    print(f"  {F_CORR_NO:<42} {counts['corr_no']:>4} samples  <-- build_tree bugs")
    print(f"  {F_PART_YES:<42} {counts['part_yes']:>4} samples")
    print(f"  {F_PART_NO:<42} {counts['part_no']:>4} samples  <-- fix model first")


if __name__ == "__main__":
    main()
