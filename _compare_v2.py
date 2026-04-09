"""Quick comparison: v1 (from excel) vs v2 algorithm on all 8900 rows."""
import openpyxl
from gt_rel_to_latex_v2 import gt_rel_to_latex
from gt_rel_excel_report import normalize   # reuse exact normalize

wb = openpyxl.load_workbook("gt_rel_comparison.xlsx", read_only=True, data_only=True)
ws = wb["GT vs Generated LaTeX"]

total = matches_v1 = matches_v2 = 0
regressions = improvements = 0
reg_samples = []
imp_samples = []

for row in ws.iter_rows(min_row=2, values_only=True):
    if row[0] is None:
        continue
    num, stem, gt_latex, gt_rel, gen_v1, match_v1 = row
    if not gt_latex:
        continue
    total += 1

    try:
        gen_v2 = gt_rel_to_latex(gt_rel)
        m2 = normalize(gen_v2) == normalize(gt_latex)
    except Exception as e:
        gen_v2 = f"ERR: {e}"
        m2 = False

    m1 = (match_v1 == "YES")
    if m1:
        matches_v1 += 1
    if m2:
        matches_v2 += 1

    if m1 and not m2:
        regressions += 1
        if len(reg_samples) < 8:
            reg_samples.append((gt_latex, gt_rel, gen_v1, gen_v2))
    if m2 and not m1:
        improvements += 1
        if len(imp_samples) < 8:
            imp_samples.append((gt_latex, gt_rel, gen_v1, gen_v2))

print(f"Total:       {total}")
print(f"V1 matches:  {matches_v1}")
print(f"V2 matches:  {matches_v2}")
print(f"Improvement: +{improvements} new correct")
print(f"Regressions: -{regressions} broke")
print(f"Net gain:    {matches_v2 - matches_v1:+d}")

if reg_samples:
    print("\n--- Sample regressions (v1 correct, v2 wrong) ---")
    for gt, rel, g1, g2 in reg_samples:
        print(f"  GT:  {gt}")
        print(f"  REL: {rel}")
        print(f"  V1:  {g1}")
        print(f"  V2:  {g2}")
        print()

if imp_samples:
    print("--- Sample improvements (v2 correct, v1 wrong) ---")
    for gt, rel, g1, g2 in imp_samples:
        print(f"  GT:  {gt}")
        print(f"  REL: {rel}")
        print(f"  V1:  {g1}")
        print(f"  V2:  {g2}")
        print()
