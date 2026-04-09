"""
gt_rel_to_latex.py
==================
Converts a ground-truth CROHME relation sequence string directly to LaTeX
using a backtracking tree algorithm.  No model logits needed — relations
are taken as-is from the label file.

Input format (same as CROHME label files):
    "sym0 Rel0 sym1 Rel1 sym2 ..."
    e.g.  "x Right 2 NoRel + Right y Sub 3"

Relations:  Right | NoRel | Sup | Sub | Above | Below | Inside

Key rules
─────────────────────────────────────────────────────────────────────────────
Rule 1  Right       → extend the right chain at the current level
Rule 2  Sub/Sup     → branch off current node (push to stack), descend
Rule 3  Above/Below → branch off current node (push to stack), descend
Rule 4  Inside      → branch off current node (push to stack), descend
Rule 5  NoRel       → pop stack to return to ancestor; place next symbol as
                      Right at that level; reset group-start pointer
Rule 6  "-" symbol  → if it has Above OR Below children → \\frac{num}{den}
                      if it only has Right (no above/below) → plain minus "-"
Rule 7  When NoRel is followed by "-" or "\\sqrt":
                      the Right-chain since the previous group-start becomes
                      the numerator (above) or radicand (inside) of that node
─────────────────────────────────────────────────────────────────────────────
"""



# ─────────────────────────────────────────────────────────────────────────────
# SYMBOL SETS
# ─────────────────────────────────────────────────────────────────────────────
# "-" is a fraction bar only when it has Above/Below children (Rule 6)
# It is treated as FRAC_SYM during tree-building so the NoRel look-ahead
# (Rule 7) can wrap the preceding group as its numerator.
FRAC_SYMS     = {"-", r"\frac", "frac"}
WRAP_SYMS     = {r"\sqrt", "sqrt"}
OPERATOR_SYMS = {
    r"\sum", r"\int", r"\oint", r"\prod",
    r"\lim", r"\max", r"\min", r"\sup", r"\inf",
}
_LABEL_NORM = {"COMMA": ","}

def _norm(label):
    return _LABEL_NORM.get(label, label)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — parse the GT relation string
# ─────────────────────────────────────────────────────────────────────────────

def parse_gt_rel(rel_str):
    """
    Parse a GT relation string into (symbols, consecutive_rels).

    rel_str : "sym0 Rel0 sym1 Rel1 sym2 ..."

    Returns
    -------
    symbols : list[str]  — length N
    rels    : list[str]  — length N-1, rels[k] is the relation sym_k → sym_{k+1}
    """
    tokens  = rel_str.strip().split()
    symbols = [_norm(t) for t in tokens[0::2]]
    rels    = tokens[1::2]
    if len(rels) != len(symbols) - 1:
        raise ValueError(
            f"Malformed relation string: {len(symbols)} symbols but "
            f"{len(rels)} relations (expected {len(symbols)-1})"
        )
    return symbols, rels


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — tree node
# ─────────────────────────────────────────────────────────────────────────────

class Node:
    __slots__ = ("idx", "label", "right", "sup", "sub",
                 "above", "below", "inside", "parent", "rel_from_parent")

    def __init__(self, idx, label):
        self.idx             = idx
        self.label           = label
        self.right           = None
        self.sup             = None
        self.sub             = None
        self.above           = None
        self.below           = None
        self.inside          = None
        self.parent          = None
        self.rel_from_parent = None

    def set_child(self, rel, child):
        child.parent          = self
        child.rel_from_parent = rel
        if   rel == "Right":  self.right  = child
        elif rel == "Sup":    self.sup    = child
        elif rel == "Sub":    self.sub    = child
        elif rel == "Above":  self.above  = child
        elif rel == "Below":  self.below  = child
        elif rel == "Inside": self.inside = child

    def __repr__(self):
        return f"Node({self.idx}, {self.label!r})"


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — build the tree (backtracking)
# ─────────────────────────────────────────────────────────────────────────────

def _rightmost(node):
    while node.right is not None:
        node = node.right
    return node


def _pick_slot(node, rel):
    """Return rel if that slot is free, else fall back to Right."""
    if rel == "Sup"    and node.sup    is None: return "Sup"
    if rel == "Sub"    and node.sub    is None: return "Sub"
    if rel == "Above"  and node.above  is None: return "Above"
    if rel == "Below"  and node.below  is None: return "Below"
    if rel == "Inside" and node.inside is None: return "Inside"
    return "Right"


def _wrap_group_into(nxt, group_start, slot):
    """
    Rule 7 helper.
    Detach the group_start chain from its current Right parent and place it
    into nxt.<slot>.  Then reattach nxt where group_start used to be.
    Returns True on success, False if restructuring is not possible.
    """
    if group_start.parent is not None and group_start.rel_from_parent == "Right":
        attach_point = group_start.parent
        attach_point.right           = None
        group_start.parent           = None
        group_start.rel_from_parent  = None
        setattr(nxt, slot, group_start)
        group_start.parent           = nxt
        group_start.rel_from_parent  = slot
        attach_point.set_child("Right", nxt)
        return True
    elif group_start.parent is None:
        # group_start is the root → nxt becomes the new root
        setattr(nxt, slot, group_start)
        group_start.parent           = nxt
        group_start.rel_from_parent  = slot
        return True
    return False
def build_tree(symbols, rels):
    """
    Build a 2-D layout tree from GT symbols and consecutive relations.

    Core idea:
    - Branch relations (Sup/Sub/Above/Below/Inside) do NOT start a new
      baseline group.
    - NoRel with a non-empty stack means: close the branch and continue
      the SAME baseline group.
    - Only top-level NoRel starts a fresh group.
    - "-" after NoRel is treated as a fraction starter ONLY if the next
      relation out of "-" is Above/Below. Otherwise it stays plain minus.
    """
    N = len(symbols)
    if N == 0:
        return None

    nodes = [Node(i, symbols[i]) for i in range(N)]
    if N == 1:
        return nodes[0]

    stack = []
    cur = nodes[0]

    # Start of the current baseline group that may later be wrapped into
    # a fraction / sqrt when NoRel is encountered.
    baseline_group_start = nodes[0]

    for k, rel in enumerate(rels):
        nxt = nodes[k + 1]
        next_rel = rels[k + 1] if (k + 1) < len(rels) else None

        # ── Rule 1: Right ────────────────────────────────────────────────
        if rel == "Right":
            _rightmost(cur).set_child("Right", nxt)
            cur = nxt
            # baseline_group_start unchanged

        # ── Rule 5: NoRel ────────────────────────────────────────────────
        elif rel == "NoRel":
            popped = bool(stack)

            if popped:
                # We are returning from a branch (Sup/Sub/Above/Below/Inside)
                # back to its ancestor, so we CONTINUE the same baseline group.
                ancestor = stack.pop()
            else:
                # True top-level group boundary
                ancestor = _rightmost(cur)

            current_group_start = baseline_group_start

            # Treat "-" as fraction starter only when it is actually going to
            # receive Above/Below structure. This avoids converting normal "-"
            # into "\frac".
            should_wrap_frac = (
                nxt.label in FRAC_SYMS and
                (nxt.label != "-" or next_rel in {"Above", "Below"})
            )

            # For sqrt, only wrap previous group as degree when structure
            # suggests a real root construct.
            should_wrap_sqrt = (
                nxt.label in WRAP_SYMS and
                next_rel in {"Inside", "Above"}
            )

            if should_wrap_frac:
                if not _wrap_group_into(nxt, current_group_start, "above"):
                    _rightmost(ancestor).set_child("Right", nxt)

            elif should_wrap_sqrt:
                if not _wrap_group_into(nxt, current_group_start, "above"):
                    _rightmost(ancestor).set_child("Right", nxt)

            else:
                _rightmost(ancestor).set_child("Right", nxt)

            cur = nxt

            if popped:
                # Continuing same baseline expression
                baseline_group_start = current_group_start
            else:
                # New top-level group starts here
                baseline_group_start = nxt

        # ── Rules 2–4: branch relations ──────────────────────────────────
        else:
            slot = _pick_slot(cur, rel)
            cur.set_child(slot, nxt)
            stack.append(cur)
            cur = nxt

            # IMPORTANT:
            # Do NOT reset baseline_group_start here.
            # A superscript/subscript/above/below/inside child is still part
            # of the same baseline group.

    # Find root
    for node in nodes:
        if node.parent is None:
            return node
    return nodes[0]
 # ──────────────────────────────────────────────────────────────────
# STEP 4 — tree → LaTeX
# ─────────────────────────────────────────────────────────────────────────────

def _wrap(s):
    """Wrap in braces only if multi-character."""
    if len(s) <= 1:
        return s
    return "{" + s + "}"


def tree_to_latex(node):
    """
    Recursively convert a Node tree to a LaTeX string.

    Rule 6:  "-" with above/below  →  \\frac
             "-" with no above/below →  plain "-"
    """
    if node is None:
        return ""

    label  = node.label
    above  = node.above
    below  = node.below
    inside = node.inside
    sup    = node.sup
    sub    = node.sub
    right  = node.right

    # ── fraction bar / \\frac ─────────────────────────────────────────────────
    if label in FRAC_SYMS:
        if above is not None and below is not None:
            # Full fraction
            core = rf"\frac{{{tree_to_latex(above)}}}{{{tree_to_latex(below)}}}"

        elif above is not None and below is None and right is not None:
            # above = numerator, right-head = denominator (FIX-C style)
            right_head = right
            right_tail = right_head.right
            right_head.right = None                       # temporarily detach
            denom = tree_to_latex(right_head)
            right_head.right = right_tail                 # restore
            tail  = tree_to_latex(right_tail)
            return rf"\frac{{{tree_to_latex(above)}}}{{{denom}}}" + tail

        elif above is None and below is not None and right is not None:
            # right-head = numerator, below = denominator (FIX-D style)
            right_head = right
            right_tail = right_head.right
            right_head.right = None
            numer = tree_to_latex(right_head)
            right_head.right = right_tail
            tail  = tree_to_latex(right_tail)
            return rf"\frac{{{numer}}}{{{tree_to_latex(below)}}}" + tail

        elif above is not None and below is None:
            # numerator only — denominator unknown
            core = rf"\frac{{{tree_to_latex(above)}}}{{?}}"

        elif above is None and below is not None:
            # denominator only — numerator unknown
            core = rf"\frac{{?}}{{{tree_to_latex(below)}}}"

        else:
            # Rule 6: "-" with no above/below → plain minus sign
            core = label

    # ── \\sqrt ────────────────────────────────────────────────────────────────
    elif label in WRAP_SYMS:
        if above is not None:
            # n-th root: degree = above, content = inside or right chain
            degree  = tree_to_latex(above)
            content = tree_to_latex(inside) if inside else tree_to_latex(right)
            core    = rf"\sqrt[{degree}]{{{content}}}"
            if inside is None and right is not None:
                # right was consumed as radicand — skip right chain below
                if sup  is not None: core += f"^{_wrap(tree_to_latex(sup))}"
                if sub  is not None: core += f"_{_wrap(tree_to_latex(sub))}"
                return core
        elif inside is not None:
            core = rf"\sqrt{{{tree_to_latex(inside)}}}"
        elif right is not None:
            # no inside — right chain is the radicand
            return rf"\sqrt{{{tree_to_latex(right)}}}"
        else:
            core = r"\sqrt{}"

    # ── generic Inside (e.g. parentheses content) ────────────────────────────
    elif inside is not None:
        core = label + "{" + tree_to_latex(inside) + "}"

    # ── operator symbols (\sum, \int, …) ─────────────────────────────────────
    elif label in OPERATOR_SYMS:
        core = label
        if above is not None and below is not None:
            core += f"_{{{tree_to_latex(below)}}}^{{{tree_to_latex(above)}}}"
        elif below is not None:
            core += f"_{{{tree_to_latex(below)}}}"
        elif above is not None:
            core += f"^{{{tree_to_latex(above)}}}"

    # ── plain symbol ─────────────────────────────────────────────────────────
    else:
        core = label
        if above is not None and below is not None:
            # Generic symbol with above AND below → treat as fraction
            core = rf"\frac{{{tree_to_latex(above)}}}{{{tree_to_latex(below)}}}"
        elif above is not None:
            core = rf"\overset{{{tree_to_latex(above)}}}{{{core}}}"
        elif below is not None:
            core = rf"\underset{{{tree_to_latex(below)}}}{{{core}}}"

    # ── superscript / subscript ───────────────────────────────────────────────
    if sup is not None and sub is not None:
        core += f"^{{{tree_to_latex(sup)}}}_{{{tree_to_latex(sub)}}}"
    elif sup is not None:
        core += f"^{{{tree_to_latex(sup)}}}"
    elif sub is not None:
        core += f"_{{{tree_to_latex(sub)}}}"

    # ── right chain ──────────────────────────────────────────────────────────
    if right is not None:
        core += tree_to_latex(right)

    return core


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def gt_rel_to_latex(rel_str):
    """
    Convert a GT relation sequence string to a LaTeX string.

    Parameters
    ----------
    rel_str : str
        e.g. "x Right 2 NoRel + Right y Sub 3"

    Returns
    -------
    str  — LaTeX string
    """
    symbols, rels = parse_gt_rel(rel_str)
    if not symbols:
        return ""
    if len(symbols) == 1:
        return symbols[0]
    root = build_tree(symbols, rels)
    return tree_to_latex(root)


# ─────────────────────────────────────────────────────────────────────────────
# QUICK DEMO
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # All examples use actual CROHME GT label-file format.
    #
    # FRACTION patterns (Rule 6 + Rule 7):
    #   "a NoRel - Below b"   → group 'a' wraps into -.above, b→-.below  →  \frac{a}{b}
    #   "- Above a NoRel b"   → -.above=a, NoRel puts b as -.right (FIX-C) → \frac{a}{b}
    #   "a Right - Right b"   → '-' has no above/below  →  plain minus  →  a-b
    #
    # SQRT (CROHME uses Inside, not nth-root via Above in practice):
    #   "\sqrt Inside x"      → \sqrt{x}
    #   "\sqrt Inside b Sup 2 NoRel - Right 4 Right a Right c" → \sqrt{b^{2}-4ac}
    #
    # SUM limits (lower limit via Below, upper limit via Above or NoRel):
    #   "\sum Above N NoRel i Right = Right 1" → \sum^{N}i=1
    #   "\sum Below i Right = Right 1 NoRel N" → \sum_{i=1}N
    examples = [
        # description                 relation string (real CROHME format)
        ("right chain",               "a Right b Right c"),
        ("subscript",                 "x Sub 2"),
        ("superscript",               "x Sup 2"),
        ("sub, sup on subscript",     "x Sub i Sup 2"),
        ("minus = plain (Rule 6)",    "a Right - Right b"),
        ("frac group-NoRel-below",    "a NoRel - Below b"),
        ("frac -Above-num NoRel den", "- Above a NoRel b"),
        ("frac symbol Above NoRel",   "\\frac Above a NoRel b"),
        ("sqrt Inside",               "\\sqrt Inside x"),
        ("sqrt quadratic inside",     "\\sqrt Inside b Sup 2 NoRel - Right 4 Right a Right c"),
        ("sum Below only",            "\\sum Below i Right = Right 1 NoRel x"),
        ("sum Above + lower via NoRel","\\sum Above N NoRel i Right = Right 1"),
        ("norel backtrack",           "a Right b NoRel c Right d"),
        ("group before frac",         "a Right b NoRel - Below c"),
        ("x^4 minus frac",            "x Sup 4 NoRel - Below 2 Sup 3"),
    ]

    print(f"{'Description':<36}  {'LaTeX'}")
    print("-" * 75)
    for desc, rel_str in examples:
        try:
            latex = gt_rel_to_latex(rel_str)
        except Exception as e:
            latex = f"ERROR: {e}"
        print(f"{desc:<36}  {latex}")
