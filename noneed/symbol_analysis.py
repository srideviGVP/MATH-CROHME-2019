"""
symbol_analysis.py - symbol-level cross matrix analysis
"""
import os, sys
import torch
from collections import defaultdict, Counter

TEST_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\test"
TEST_LABEL     = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_test.txt"
MODEL_PATH     = "crohme_egat.pth"

sys.path.insert(0,'.')
import crohme_egat_train as _train
_train.WRAPPER_LABELS = {
    "Segmentation","Connected Strk","From ITF","Closest Strk",
    "by hand","By Hand","segmentation","connected strk","from itf","closest strk"
}
from crohme_egat_train import (
    StrokeBiLSTM, EGATRelationClassifier,
    parse_label_file, parse_relation_string,
    align_to_txt, build_sample
)

ALL_RELATIONS = ["Right","NoRel","Sup","Sub","Above","Below","Inside"]
IDX2REL = {i:r for i,r in enumerate(ALL_RELATIONS)}
LABEL_NORM = {"COMMA":","}
def norm_label(l): return LABEL_NORM.get(l,l)
def parse_inkml(f): return _train.parse_inkml(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(MODEL_PATH, map_location=device)
try:
    from crohme_egat_train import VOCAB_SIZE
    node_dim = 128 + VOCAB_SIZE
except:
    node_dim = 128

lstm_model = StrokeBiLSTM(4,64,3,0.3).to(device)
egat_model = EGATRelationClassifier(node_dim,14,128,4,2,7,0.3).to(device)
try:
    lstm_model.load_state_dict(checkpoint["lstm_state"])
    egat_model.load_state_dict(checkpoint["egat_state"])
except:
    lstm_model.load_state_dict(checkpoint["lstm_state"], strict=False)
    egat_model.load_state_dict(checkpoint["egat_state"], strict=False)
lstm_model.eval(); egat_model.eval()
print(f"Model: epoch {checkpoint['epoch']}  train_acc={checkpoint['acc']:.2f}%\n")

label_map = parse_label_file(TEST_LABEL)
symbol_rel_stats = defaultdict(Counter)
symbol_counts    = Counter()
rel_given_sym    = defaultdict(Counter)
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
    N = len(symbols)
    sym_labels = [s["label"] for s in symbols]
    try:
        sample = build_sample(symbols, pairs, lstm_model, device)
    except: continue
    if sample is None: continue
    with torch.no_grad():
        logits = egat_model(sample["node_feats"], sample["edge_index"], sample["edge_feats"])
    preds = logits.argmax(-1).cpu().tolist()
    lbls  = sample["labels"].cpu().tolist()
    ei    = sample["edge_index"].cpu()
    for idx in range(len(lbls)):
        gt_idx = lbls[idx]
        if gt_idx < 0: continue
        si = int(ei[0,idx])
        if si >= N: continue
        src_sym  = norm_label(sym_labels[si])
        gt_rel   = IDX2REL[gt_idx]
        pred_rel = IDX2REL[preds[idx]]
        symbol_counts[src_sym] += 1
        symbol_rel_stats[src_sym][(gt_rel,pred_rel)] += 1
        rel_given_sym[src_sym][gt_rel] += 1
    n_expr += 1

print(f"Processed: {n_expr} expressions\n")

print("="*72)
print("SYMBOL FREQUENCY AS SOURCE (top 30)")
print("="*72)
print(f"  {'Symbol':<12} {'Count':>7} {'Correct':>9} {'Wrong':>7} {'Acc%':>7}")
print("-"*72)
for sym, total in symbol_counts.most_common(30):
    correct = sum(cnt for (gt,pred),cnt in symbol_rel_stats[sym].items() if gt==pred)
    wrong   = total - correct
    acc     = 100*correct/total if total>0 else 0
    print(f"  {sym:<12} {total:>7} {correct:>9} {wrong:>7} {acc:>7.1f}%")

print(f"\n{'='*72}")
print("PER-SYMBOL: RELATION ACCURACY")
print("="*72)
print(f"  {'Symbol':<10} {'Rel':<8} {'GT_cnt':>7} {'Correct':>8} {'Acc%':>7}  Top error")
print("-"*72)
for sym, total in symbol_counts.most_common(40):
    if total < 5: continue
    for gt_rel, gt_cnt in rel_given_sym[sym].most_common():
        if gt_cnt < 2: continue
        correct = symbol_rel_stats[sym][(gt_rel,gt_rel)]
        acc     = 100*correct/gt_cnt if gt_cnt>0 else 0
        errors  = {pred:cnt for (gt,pred),cnt in symbol_rel_stats[sym].items() if gt==gt_rel and pred!=gt_rel}
        top_err = max(errors.items(), key=lambda x:x[1]) if errors else ("none",0)
        err_str = f"{top_err[0]}({top_err[1]}x)" if top_err[1]>0 else "-"
        flag    = " <<<" if acc < 70 else ""
        print(f"  {sym:<10} {gt_rel:<8} {gt_cnt:>7} {correct:>8} {acc:>7.1f}%  {err_str}{flag}")

print(f"\n{'='*72}")
print("SYMBOL x GT_RELATION COUNT MATRIX (top 20 symbols)")
print("="*72)
top20 = [s for s,_ in symbol_counts.most_common(20)]
print(f"  {'Symbol':<10}", end="")
for r in ALL_RELATIONS: print(f"{r:>8}", end="")
print()
print("-"*72)
for sym in top20:
    print(f"  {sym:<10}", end="")
    for r in ALL_RELATIONS:
        print(f"{rel_given_sym[sym][r]:>8}", end="")
    print()

print(f"\n{'='*72}")
print("WORST PERFORMING SYMBOLS (acc < 75%, min 10 appearances)")
print("="*72)
print(f"  {'Symbol':<12} {'Total':>7} {'Acc%':>7}  Top errors")
print("-"*72)
worst = []
for sym, total in symbol_counts.items():
    if total < 10: continue
    correct = sum(cnt for (gt,pred),cnt in symbol_rel_stats[sym].items() if gt==pred)
    if 100*correct/total < 75:
        worst.append((sym, total, 100*correct/total))
for sym, total, acc in sorted(worst, key=lambda x:x[2]):
    errors = sorted([(g,p,c) for (g,p),c in symbol_rel_stats[sym].items() if g!=p and c>0], key=lambda x:-x[2])
    err_str = "  ".join(f"{g}→{p}({c}x)" for g,p,c in errors[:3])
    print(f"  {sym:<12} {total:>7} {acc:>7.1f}%  {err_str}")

print(f"\n{'='*72}")
print("TOP 20 MOST CONFUSED (src, GT → Pred)")
print("="*72)
all_errors = sorted([(s,g,p,c) for s in symbol_counts for (g,p),c in symbol_rel_stats[s].items() if g!=p and c>0], key=lambda x:-x[3])
print(f"  {'src_sym':<12} {'GT':>8} {'Pred':>8} {'Count':>7}")
print("-"*72)
for sym, gt, pred, cnt in all_errors[:20]:
    print(f"  {sym:<12} {gt:>8} {pred:>8} {cnt:>7}")

print(f"\n{'='*72}")
print("OVERALL CONFUSION SUMMARY")
print("="*72)
rel_errors = Counter()
for sym in symbol_counts:
    for (gt,pred),cnt in symbol_rel_stats[sym].items():
        if gt!=pred: rel_errors[(gt,pred)] += cnt
for (gt,pred),cnt in rel_errors.most_common(15):
    print(f"  {gt:>8} -> {pred:<8}: {cnt:>5}x")
