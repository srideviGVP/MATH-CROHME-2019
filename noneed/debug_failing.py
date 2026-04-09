import torch, os
from step4_debug import *

device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lstm_model = StrokeBiLSTM(4,64,3,0.3).to(device).eval()
egat_model = EGATRelationClassifier(128,14,128,4,2,7,0.3).to(device)
label_map  = parse_label_file(LABEL_FILE)

for fname in ["93_caue.inkml", "105_lucelia.inkml"]:
    stem = fname.replace(".inkml","")
    path = os.path.join(INKML_DIR, fname)
    print(f"\n=== {fname} ===")
    print(f"  exists : {os.path.isfile(path)}")

    rel_str = label_map.get(stem, "")
    print(f"  rel    : {rel_str[:80]}")

    txt_syms, pairs = parse_relation_string(rel_str)
    print(f"  txt_syms ({len(txt_syms)}) : {txt_syms}")

    symbols = parse_inkml_full(path)
    if symbols is None:
        print("  inkml  : PARSE FAILED")
        continue

    ink_labels = [s["label"] for s in symbols]
    print(f"  inkml ({len(ink_labels)}) : {ink_labels}")

    symbols = align_to_txt(symbols, txt_syms)
    print(f"  aligned ({len(symbols)}) : {[s['label'] for s in symbols]}")

    if len(symbols) < 2:
        print("  SKIP: less than 2 symbols")
        continue

    try:
        nf, ei, ef, lbl = build_expression_tensors(symbols, pairs, lstm_model, device)
        print(f"  nf shape : {tuple(nf.shape)}")
        print(f"  nf NaN   : {int(torch.isnan(nf).sum())}")
        print(f"  nf Inf   : {int(torch.isinf(nf).sum())}")
        print(f"  ef shape : {tuple(ef.shape)}")
        print(f"  ef NaN   : {int(torch.isnan(ef).sum())}")
        print(f"  ef Inf   : {int(torch.isinf(ef).sum())}")

        logits = egat_model(nf, ei, ef)
        print(f"  logits   : {tuple(logits.shape)}")
        print(f"  log NaN  : {int(torch.isnan(logits).sum())}")
        print(f"  log Inf  : {int(torch.isinf(logits).sum())}")
        preds = logits.argmax(-1)
        print(f"  preds range : {int(preds.min())} .. {int(preds.max())}")
        print(f"  RESULT   : OK")

    except Exception as e:
        import traceback
        print("  EXCEPTION:")
        traceback.print_exc()
