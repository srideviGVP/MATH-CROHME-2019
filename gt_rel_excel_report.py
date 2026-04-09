"""
gt_rel_excel_report.py
======================
For every test InkML file, generates an Excel report with 5 columns:

    Stem | GT_LaTeX | GT_Relation | Generated_LaTeX | Match

  - GT_LaTeX      : from <annotation type="truth"> in the inkml
  - GT_Relation   : raw relation string from the label file
  - Generated_LaTeX: output of gt_rel_to_latex(GT_Relation)
  - Match         : YES / NO  (normalized string comparison)

Purpose: verify how well the backtracking tree algorithm reconstructs
LaTeX from perfect (ground-truth) relation sequences, before running
the model.

Usage:
    python gt_rel_excel_report.py
    python gt_rel_excel_report.py --out my_output.xlsx
    python gt_rel_excel_report.py --n 100          # first 100 test files
"""

import os
import re
import argparse
import xml.etree.ElementTree as ET
from tqdm import tqdm

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from gt_rel_to_latex_chk import gt_rel_to_latex

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
TEST_INKML_DIR = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019\train"
TEST_LABEL     = r"E:\Backup-05-11-2025\rsd-gpusys\RSD-MATH2\2026-DATASETS\CROHME\crohme2019_train.txt"
XLSX_OUT       = "gt_rel_comparison.xlsx"

NS = {"ink": "http://www.w3.org/2003/InkML"}

# ─────────────────────────────────────────────────────────────────────────────
# COLOURS
# ─────────────────────────────────────────────────────────────────────────────
CLR_HEADER  = "1F4E79"   # dark blue
CLR_YES     = "C6EFCE"   # light green
CLR_NO      = "FFCCCC"   # light red
CLR_ALT     = "F2F2F2"   # light grey alternate row


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_label_file(path):
    """
    Returns {stem: relation_string} from the CROHME label file.
    Each line: <relative/path.inkml>  <relation string...>
    """
    mapping = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            inkml_path, rel_str = parts
            stem = os.path.splitext(os.path.basename(inkml_path.strip()))[0]
            mapping[stem] = rel_str.strip()
    return mapping


def extract_gt_latex(inkml_path):
    """Read <annotation type='truth'> from an InkML file."""
    try:
        root = ET.parse(inkml_path).getroot()
        for elem in root.iter():
            if elem.tag.endswith("annotation"):
                if elem.attrib.get("type", "").lower() == "truth":
                    text = (elem.text or "").strip().strip("$").strip()
                    return text
    except Exception:
        pass
    return ""


def normalize(s):
    """
    Loose normalisation for string comparison — strips spaces, braces,
    \\left/\\right delimiters, and brace-wrapped single chars.
    Matches the normalise used in build_tree.py.
    """
    if not s:
        return ""
    s = s.strip().strip("$").strip()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\\left(?=[(\[{|])", "", s)
    s = re.sub(r"\\right(?=[)\]}|])", "", s)
    s = s.replace(r"\lt", "<").replace(r"\gt", ">")
    s = re.sub(r"\\ldots|\\cdots", "...", s)
    s = re.sub(r'\^\{\\prime\}', r"^\\prime", s)
    s = re.sub(r'\^\{([^{}]+)\}', r'^\1', s)
    s = re.sub(r'_\{([^{}]+)\}',  r'_\1',  s)
    prev = ""
    while prev != s:
        prev = s
        s = re.sub(r'\{([^{}]*)\}', r'\1', s)
    return s


# ─────────────────────────────────────────────────────────────────────────────
# EXCEL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)


def _header_font():
    return Font(bold=True, color="FFFFFF")


def _set_col_widths(ws, widths):
    for col_idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = w


def _write_header(ws, headers):
    ws.append(headers)
    for col_idx, _ in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill    = _fill(CLR_HEADER)
        cell.font    = _header_font()
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
    ws.row_dimensions[1].height = 22


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def build_report(label_file, inkml_dir, xlsx_out, n_limit):
    label_map = load_label_file(label_file)
    stems     = sorted(label_map.keys())
    if n_limit:
        stems = stems[:n_limit]

    wb = Workbook()

    # ── Sheet 1: per-formula ──────────────────────────────────────────────────
    ws = wb.active
    ws.title = "GT vs Generated LaTeX"

    headers = ["#", "Stem", "GT LaTeX", "GT Relation", "Generated LaTeX", "Match"]
    _write_header(ws, headers)
    _set_col_widths(ws, [5, 28, 30, 60, 30, 8])

    total = 0
    matches = 0
    errors  = 0

    rows_data = []

    for stem in tqdm(stems, desc="Processing", unit="expr"):
        inkml_path = os.path.join(inkml_dir, stem + ".inkml")
        rel_str    = label_map[stem]

        gt_latex   = extract_gt_latex(inkml_path) if os.path.isfile(inkml_path) else ""

        try:
            gen_latex = gt_rel_to_latex(rel_str)
            err_flag  = False
        except Exception as e:
            gen_latex = f"ERROR: {e}"
            err_flag  = True

        if err_flag:
            match_str = "ERR"
            is_match  = False
            errors   += 1
        else:
            is_match  = normalize(gen_latex) == normalize(gt_latex) if gt_latex else False
            match_str = "YES" if is_match else "NO"

        if is_match:
            matches += 1
        total += 1

        rows_data.append((stem, gt_latex, rel_str, gen_latex, match_str, is_match, err_flag))

    for i, (stem, gt_l, rel_s, gen_l, match_str, is_match, err_flag) in enumerate(rows_data, start=1):
        row_num = i + 1   # row 1 = header
        ws.append([i, stem, gt_l, rel_s, gen_l, match_str])

        # colour Match cell
        match_cell = ws.cell(row=row_num, column=6)
        if err_flag:
            match_cell.fill = _fill("FFD700")   # gold for error
        elif is_match:
            match_cell.fill = _fill(CLR_YES)
        else:
            match_cell.fill = _fill(CLR_NO)
        match_cell.alignment = Alignment(horizontal="center")

        # alternate row shading for readability
        bg = CLR_ALT if i % 2 == 0 else "FFFFFF"
        for col in range(1, 6):
            cell = ws.cell(row=row_num, column=col)
            cell.fill      = _fill(bg)
            cell.alignment = Alignment(wrap_text=True, vertical="top")

        ws.row_dimensions[row_num].height = 40

    # freeze header
    ws.freeze_panes = "A2"

    # ── Sheet 2: summary ─────────────────────────────────────────────────────
    ws2 = wb.create_sheet("Summary")
    ws2.column_dimensions["A"].width = 32
    ws2.column_dimensions["B"].width = 16

    summary_rows = [
        ("Total expressions",           total),
        ("LaTeX matches (exact norm.)",  matches),
        ("LaTeX mismatches",             total - matches - errors),
        ("Errors (parse failure)",       errors),
        ("Match rate (%)",
         f"{matches / total * 100:.1f}%" if total else "N/A"),
    ]

    ws2.append(["Metric", "Value"])
    for cell in ws2[1]:
        cell.fill  = _fill(CLR_HEADER)
        cell.font  = _header_font()
        cell.alignment = Alignment(horizontal="center")

    for label, value in summary_rows:
        ws2.append([label, value])
    for row in ws2.iter_rows(min_row=2, max_row=ws2.max_row):
        for cell in row:
            cell.alignment = Alignment(horizontal="left")

    wb.save(xlsx_out)
    print(f"\nSaved  : {xlsx_out}")
    print(f"Total  : {total}")
    print(f"Match  : {matches} / {total}  ({matches/total*100:.1f}%)")
    if errors:
        print(f"Errors : {errors}")


def main():
    parser = argparse.ArgumentParser(
        description="Excel comparison: GT Relation → Generated LaTeX vs GT LaTeX"
    )
    parser.add_argument("--label",   default=TEST_LABEL,
                        help="path to CROHME test label file")
    parser.add_argument("--inkml",   default=TEST_INKML_DIR,
                        help="directory containing test inkml files")
    parser.add_argument("--out",     default=XLSX_OUT,
                        help="output xlsx filename")
    parser.add_argument("--n",       type=int, default=0,
                        help="limit to first N samples (0 = all)")
    args = parser.parse_args()

    build_report(
        label_file = args.label,
        inkml_dir  = args.inkml,
        xlsx_out   = args.out,
        n_limit    = args.n if args.n > 0 else None,
    )


if __name__ == "__main__":
    main()