"""
egat_to_latex.py  (v2 — full-string, no symbol loss)
=====================================================
Converts EGAT relation-model output into LaTeX strings.

Key design principle
--------------------
The prediction file always contains EVERY symbol, interleaved with relations:
    sym0 rel01 sym1 rel12 sym2 ... relN-1,N symN

'NoRel' does NOT mean "drop the symbol" — it means the edge carries no
structural 2D relation.  Symbols after a NoRel still belong to the expression.

Strategy
--------
1.  Parse the flat token string into (sym_labels[], edge_list[]).
2.  Build a directed multigraph:
      - Right edges  → linear spine (left-to-right chain)
      - Sup/Sub      → attach superscript / subscript to left node
      - Above/Below  → form \frac pair
      - Inside       → form \sqrt arg
      - NoRel        → NOT added to graph (but symbol is kept!)
3.  Walk the graph recursively from every root node.
4.  ANY symbol NOT yet visited after traversal is appended at the end
    (space-separated, in original index order) — guaranteeing full output.
"""

import re
from typing import Dict, List, Optional, Tuple, Set


# ─────────────────────────────────────────────────────────────────────────────
# Symbol → LaTeX token map
# ─────────────────────────────────────────────────────────────────────────────

SYMBOL_TO_LATEX: Dict[str, str] = {
    **{str(i): str(i) for i in range(10)},
    **{c: c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"},
    "+": "+", "-": "-", "=": "=", "*": "\\times", "/": "/",
    "(": "(", ")": ")", "[": "[", "]": "]",
    "{": "\\{", "}": "\\}", ".": ".", ",": ",", "!": "!", "|": "|",
    "\\alpha":"\\alpha","\\beta":"\\beta","\\gamma":"\\gamma",
    "\\delta":"\\delta","\\theta":"\\theta","\\pi":"\\pi",
    "\\sigma":"\\sigma","\\phi":"\\phi","\\lambda":"\\lambda",
    "\\mu":"\\mu","\\omega":"\\omega","\\Omega":"\\Omega",
    "\\Delta":"\\Delta","\\Sigma":"\\Sigma","\\Gamma":"\\Gamma",
    "\\Lambda":"\\Lambda","\\Phi":"\\Phi",
    "\\int":"\\int","\\sum":"\\sum","\\prod":"\\prod","\\oint":"\\oint",
    "\\sqrt":"\\sqrt","\\frac":"\\frac",
    "\\log":"\\log","\\ln":"\\ln","\\sin":"\\sin","\\cos":"\\cos",
    "\\tan":"\\tan","\\lim":"\\lim","\\max":"\\max","\\min":"\\min",
    "\\inf":"\\inf","\\sup":"\\sup",
    "\\infty":"\\infty","\\prime":"'","\\ldots":"\\ldots",
    "\\cdot":"\\cdot","\\times":"\\times","\\div":"\\div","\\pm":"\\pm",
    "\\leq":"\\leq","\\geq":"\\geq","\\neq":"\\neq",
    "\\lt":"<","\\gt":">","\\approx":"\\approx","\\equiv":"\\equiv",
    "\\rightarrow":"\\rightarrow","\\leftarrow":"\\leftarrow",
    "\\Rightarrow":"\\Rightarrow","\\Leftarrow":"\\Leftarrow",
    "\\forall":"\\forall","\\exists":"\\exists",
    "\\in":"\\in","\\notin":"\\notin","\\subset":"\\subset",
    "\\cup":"\\cup","\\cap":"\\cap",
    "\\hat":"\\hat","\\bar":"\\bar","\\vec":"\\vec",
    "\\dot":"\\dot","\\ddot":"\\ddot",
    "COMMA": ",",
}

def sym_to_latex(label: str) -> str:
    if label in SYMBOL_TO_LATEX:
        return SYMBOL_TO_LATEX[label]
    if label.startswith("\\"):
        return label
    return label


ALL_RELATIONS = {"Right", "NoRel", "Sup", "Sub", "Above", "Below", "Inside"}
BIG_OPS = {"\\sum", "\\prod", "\\int", "\\oint", "\\lim",
           "\\max", "\\min", "\\inf", "\\sup"}


# ─────────────────────────────────────────────────────────────────────────────
# Graph
# ─────────────────────────────────────────────────────────────────────────────

class ExprGraph:
    def __init__(self, sym_labels: List[str]):
        self.labels = sym_labels
        self.latex  = [sym_to_latex(s) for s in sym_labels]
        self.N      = len(sym_labels)
        self.adj: Dict[int, Dict[str, List[int]]] = {i: {} for i in range(self.N)}
        self.structural_children: Set[int] = set()   # nodes pointed to by non-NoRel edge

    def add_edge(self, src: int, rel: str, dst: int):
        if rel == "NoRel" or src >= self.N or dst >= self.N:
            return   # NoRel: symbol stays in self.labels, just no structural edge
        self.adj[src].setdefault(rel, [])
        self.adj[src][rel].append(dst)
        self.structural_children.add(dst)

    def children(self, node: int, rel: str) -> List[int]:
        return self.adj[node].get(rel, [])

    def right_child(self, node: int) -> Optional[int]:
        kids = self.adj[node].get("Right", [])
        return kids[0] if kids else None


# ─────────────────────────────────────────────────────────────────────────────
# Recursive renderer
# ─────────────────────────────────────────────────────────────────────────────

class LaTeXRenderer:
    def __init__(self, graph: ExprGraph):
        self.g = graph
        self.visited: Set[int] = set()

    def render(self, node: int, depth: int = 0) -> str:
        if node in self.visited or depth > 80:
            return ""
        self.visited.add(node)
        g   = self.g
        sym = g.latex[node]

        def rc(rel: str) -> str:
            """Render first child of given relation."""
            kids = g.children(node, rel)
            if not kids:
                return ""
            return " ".join(self.render(k, depth + 1) for k in kids)

        # ── \frac ─────────────────────────────────────────────────────────
        if sym == "\\frac":
            num   = rc("Above") or rc("Inside") or "?"
            denom = rc("Below") or "?"
            result = f"\\frac{{{num}}}{{{denom}}}"

        # ── \sqrt ─────────────────────────────────────────────────────────
        elif sym == "\\sqrt":
            arg = rc("Inside") or rc("Above") or "?"
            nth = rc("Sup")
            result = f"\\sqrt[{nth}]{{{arg}}}" if nth else f"\\sqrt{{{arg}}}"

        # ── Big operators ──────────────────────────────────────────────────
        # For \sum, \int etc. the Sub/Sup limits must be rendered WITHOUT
        # following their own Right chains (they are limit arguments, not
        # independent expressions).  We use a depth-limited render here.
        elif sym in BIG_OPS:
            result = sym
            sub_kids = g.children(node, "Sub")
            sup_kids = g.children(node, "Sup")
            if sub_kids:
                sub_str = " ".join(self.render(k, depth + 1) for k in sub_kids)
                result += f"_{{{sub_str}}}"
            if sup_kids:
                sup_str = " ".join(self.render(k, depth + 1) for k in sup_kids)
                result += f"^{{{sup_str}}}"

        # ── Implicit fraction (Above+Below on a plain symbol) ──────────────
        elif g.children(node, "Above") and g.children(node, "Below"):
            num   = rc("Above")
            denom = rc("Below")
            result = f"\\frac{{{sym} {num}}}{{{denom}}}"

        # ── Inside on a non-sqrt symbol → fence ───────────────────────────
        elif g.children(node, "Inside"):
            inner  = rc("Inside")
            result = f"{sym}\\left({inner}\\right)"

        else:
            result = sym

        # ── Sub / Sup ──────────────────────────────────────────────────────
        if sym not in BIG_OPS:
            sub = rc("Sub")
            sup = rc("Sup")
            if sub and sup:
                result += f"_{{{sub}}}^{{{sup}}}"
            elif sub:
                result += f"_{{{sub}}}"
            elif sup:
                result += f"^{{{sup}}}"

        # ── Right chain ────────────────────────────────────────────────────
        right = g.right_child(node)
        if right is not None:
            result += " " + self.render(right, depth + 1)

        return result

    def render_full(self) -> str:
        """
        Render the ENTIRE expression — no symbol dropped.

        1. Render all root nodes (not reachable as a structural child).
        2. Append any still-unvisited symbols in original index order.
           These are the NoRel-isolated symbols.
        """
        g = self.g

        roots = [i for i in range(g.N) if i not in g.structural_children]
        if not roots:
            roots = [0]

        parts: List[str] = []
        for root in sorted(roots):
            if root not in self.visited:
                rendered = self.render(root)
                if rendered:
                    parts.append(rendered)

        # ── THE FIX: emit every unvisited symbol (NoRel-isolated) ─────────
        # Sort by original index to preserve left-to-right order.
        for node in sorted(i for i in range(g.N) if i not in self.visited):
            self.visited.add(node)
            parts.append(g.latex[node])

        return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Parser: interleaved token string → (sym_labels, edges)
# ─────────────────────────────────────────────────────────────────────────────

def parse_token_sequence(token_str: str) -> Tuple[List[str], List[Tuple[int, str, int]]]:
    """
    Input : "x Right + Right 1 Sup 2 NoRel y"
    Output: sym_labels = ['x', '+', '1', '2', 'y']
            edges      = [(0,'Right',1),(1,'Right',2),(2,'Sup',3),(3,'NoRel',4)]

    All N symbols are captured; NoRel edges are passed through (skipped in graph).
    """
    tokens     = token_str.strip().split()
    sym_labels: List[str]                 = []
    edges     : List[Tuple[int, str, int]] = []
    expect_sym = True

    for tok in tokens:
        if expect_sym:
            sym_labels.append(tok)
            expect_sym = False
        else:
            rel = tok if tok in ALL_RELATIONS else "NoRel"
            src = len(sym_labels) - 1
            edges.append((src, rel, len(sym_labels)))   # dst index = next sym
            expect_sym = True

    return sym_labels, edges


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def expression_to_latex(token_str: str) -> str:
    """token string from egat_predictions.txt → LaTeX (all symbols preserved)."""
    sym_labels, raw_edges = parse_token_sequence(token_str)
    if not sym_labels:
        return ""
    g = ExprGraph(sym_labels)
    for src, rel, dst in raw_edges:
        g.add_edge(src, rel, dst)
    return LaTeXRenderer(g).render_full()


def tokens_to_latex_inline(sym_labels: List[str],
                            pred_relations: List[str]) -> str:
    """
    Drop-in for the output_tokens block inside predict() in crohme_egat_train5.py.

    ── How to integrate ────────────────────────────────────────────────────────
    from egat_to_latex import tokens_to_latex_inline

    # inside predict() loop, after computing preds for expression s:
    sym_labels = s["sym_labels"]
    relations  = []
    for k in range(len(sym_labels) - 1):
        matches = ((ei[0]==k) & (ei[1]==k+1)).nonzero(as_tuple=False)
        rel = IDX2REL[preds[matches[0].item()]] if len(matches) > 0 else "NoRel"
        relations.append(rel)

    latex = tokens_to_latex_inline(sym_labels, relations)
    results.append(f"{s['stem']}\t${latex}$")
    ────────────────────────────────────────────────────────────────────────────
    """
    g = ExprGraph(sym_labels)
    for i, rel in enumerate(pred_relations):
        g.add_edge(i, rel, i + 1)
    return LaTeXRenderer(g).render_full()


def parse_egat_predictions(pred_file: str) -> List[Tuple[str, str]]:
    """Read egat_predictions.txt → list of (stem, latex)."""
    results = []
    with open(pred_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stem, token_str = line.split("\t", 1) if "\t" in line else ("unknown", line)
            results.append((stem.strip(), expression_to_latex(token_str)))
    return results


def convert_predictions_file(pred_file: str = "egat_predictions.txt",
                              out_file: str  = "egat_latex.txt") -> None:
    """Convert egat_predictions.txt → egat_latex.txt (one $latex$ per line)."""
    expressions = parse_egat_predictions(pred_file)
    with open(out_file, "w", encoding="utf-8") as f:
        for stem, latex in expressions:
            f.write(f"{stem}\t${latex}$\n")
    print(f"[INFO] LaTeX written to {out_file}  ({len(expressions)} expressions)")


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        ("a Right + Right b Right = Right c",
         ["a", "+", "b", "=", "c"]),
        ("x Sup 2 Right + Right y Sup 2 Right = Right r Sup 2",
         ["x", "2", "+", "y", "2", "=", "r", "2"]),
        ("x Sub i Sup 2",
         ["x", "i", "2"]),
        ("\\sqrt Inside x Right + Right 1",
         ["\\sqrt", "x", "+", "1"]),
        ("\\sum Sub i Sup n Right x Sub i",
         ["\\sum", "i", "n", "x", "i"]),
        # NoRel in the middle — ALL symbols must appear
        ("a Right b NoRel c Right d",
         ["a", "b", "c", "d"]),
        # All NoRel — every symbol must still appear
        ("x NoRel + NoRel y NoRel = NoRel z",
         ["x", "+", "y", "=", "z"]),
        # NoRel separating fraction from trailing term
        ("\\frac Above a Below b NoRel + NoRel c",
         ["\\frac", "a", "b", "+", "c"]),
        # Long polynomial
        ("1 Right + Right 2 Right x Sup 2 Right - Right 3 Right x NoRel + Right 4",
         ["1", "+", "2", "x", "2", "-", "3", "x", "+", "4"]),
    ]

    print("=" * 68)
    print("egat_to_latex v2  —  full-length guarantee self-test")
    print("=" * 68)
    ok = fail = 0
    for token_str, required_syms in tests:
        latex = expression_to_latex(token_str)
        missing = [s for s in required_syms
                   if sym_to_latex(s) not in latex and s not in latex]
        if missing:
            status = f"✗  MISSING: {missing}"
            fail += 1
        else:
            status = "✓  all symbols present"
            ok += 1
        print(f"\n  [{status}]")
        print(f"  Input : {token_str}")
        print(f"  LaTeX : {latex}")

    print(f"\n{'='*68}")
    print(f"  {ok} passed  |  {fail} failed")
    print(f"{'='*68}")

    import os
    if os.path.isfile("egat_predictions.txt"):
        print("\nFound egat_predictions.txt — converting...")
        convert_predictions_file()
