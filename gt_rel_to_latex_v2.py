"""
gt_rel_to_latex_v2.py
=====================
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

Improvements over v1
─────────────────────────────────────────────────────────────────────────────
Fix A  When NoRel and the ancestor has Sub-but-no-Sup (or Sup-but-no-Sub),
       the next symbol fills the missing slot instead of extending Right.
       e.g.  "x Sub 1 NoRel 2"  →  x_{1}^{2}

Fix B  Limit operators (\\sum, \\int, \\oint, \\prod) that already have one
       limit (above/below) treat the next NoRel symbol as the OTHER limit.
       e.g.  "\\sum Below i Right = Right 1 NoRel N"  →  \\sum_{i=1}^{N}

Fix C  Operator symbols (\\sum, \\int, …) may use Sub/Sup instead of
       Below/Above for their limits.  Merge: lo = below or sub,
       hi = above or sup, so both encodings produce the same LaTeX.

Promote-numerator  When a "-" or "\\frac" node is about to receive its
       Below child but has no Above yet, and it was placed via a failed
       NoRel wrap (placed_via_norel flag), the entire preceding Right-chain
       at the same nesting level is promoted as the numerator.
       e.g.  "b^2 ... d^2 NoRel - Below a^4"  →  \\frac{b^2…d^2}{a^4}
─────────────────────────────────────────────────────────────────────────────
"""


# ─────────────────────────────────────────────────────────────────────────────
# SYMBOL SETS
# ─────────────────────────────────────────────────────────────────────────────
FRAC_SYMS     = {"-", r"\frac", "frac"}
WRAP_SYMS     = {r"\sqrt", "sqrt"}
OPERATOR_SYMS = {
    r"\sum", r"\int", r"\oint", r"\prod",
    r"\lim", r"\max", r"\min", r"\sup", r"\inf",
}
# Operators that take BOTH an upper and a lower limit (Fix B).
# \lim / \max / \min / \sup / \inf are excluded — they only use one limit.
LIMIT_OPS = {r"\sum", r"\int", r"\oint", r"\prod"}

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
                 "above", "below", "inside", "parent", "rel_from_parent",
                 "placed_via_norel")

    def __init__(self, idx, label):
        self.idx              = idx
        self.label            = label
        self.right            = None
        self.sup              = None
        self.sub              = None
        self.above            = None
        self.below            = None
        self.inside           = None
        self.parent           = None
        self.rel_from_parent  = None
        self.placed_via_norel = False   # True when NoRel wrap failed → placed as Right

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


def _promote_left_as_numerator(frac_node):
    """
    Promote-numerator fix.

    Called just before a FRAC_SYM node receives its Below child when it has
    no Above yet and was placed via a failed NoRel wrap.

    Walk up the Right-parent chain to find 'start' — the leftmost node at
    this Right-chain nesting level.  Detach the chain [start … frac_parent]
    and make it frac_node.above (the numerator).  frac_node then replaces
    start in the tree.
    """
    if frac_node.above is not None:
        return                           # numerator already set
    if frac_node.rel_from_parent != "Right":
        return                           # not reachable via Right chain

    # Walk up through Right parents to find the chain start
    start = frac_node
    while start.parent is not None and start.rel_from_parent == "Right":
        start = start.parent

    if start is frac_node:
        return                           # frac_node is already the leftmost

    # Detach frac_node from its immediate Right parent
    frac_parent = frac_node.parent      # the node just left of frac_node
    frac_parent.right         = None
    frac_node.parent          = None
    frac_node.rel_from_parent = None

    # The chain [start … frac_parent] (frac_parent.right now None)
    # becomes the numerator of frac_node
    old_parent = start.parent
    old_slot   = start.rel_from_parent
    start.parent           = frac_node
    start.rel_from_parent  = "above"
    frac_node.above        = start

    # Reattach frac_node where start used to sit
    if old_parent is None:
        # start was the root; frac_node becomes the new root (no parent)
        pass
    else:
        old_parent.set_child(old_slot, frac_node)


def build_tree(symbols, rels):
    """
    Build a 2-D layout tree from GT symbols and consecutive relations.

    Parameters
    ----------
    symbols : list[str]  — N symbol labels
    rels    : list[str]  — N-1 relation strings

    Returns
    -------
    root Node
    """
    N = len(symbols)
    if N == 0:
        return None

    nodes = [Node(i, symbols[i]) for i in range(N)]
    if N == 1:
        return nodes[0]

    stack       = []
    cur         = nodes[0]
    group_start = nodes[0]

    for k, rel in enumerate(rels):
        nxt = nodes[k + 1]

        # ── Rule 1: Right ────────────────────────────────────────────────────
        if rel == "Right":
            _rightmost(cur).set_child("Right", nxt)
            cur = nxt

        # ── Rule 5: NoRel ────────────────────────────────────────────────────
        elif rel == "NoRel":
            if stack:
                ancestor = stack.pop()
            else:
                ancestor = _rightmost(cur)

            # Rule 7: "-" / "\frac" after NoRel → preceding group = numerator
            if nxt.label in FRAC_SYMS:
                if not _wrap_group_into(nxt, group_start, "above"):
                    # Wrap failed (group_start is a branch child, not a Right child).
                    # Place nxt as Right of ancestor and mark it so that
                    # _promote_left_as_numerator can lift the full chain later
                    # when the denominator (Below) is set.
                    _rightmost(ancestor).set_child("Right", nxt)
                    nxt.placed_via_norel = True

            # Rule 7: \sqrt after NoRel → preceding group = degree (above)
            elif nxt.label in WRAP_SYMS:
                if not _wrap_group_into(nxt, group_start, "above"):
                    _rightmost(ancestor).set_child("Right", nxt)

            # Fix B: limit operators (\sum, \int, \oint, \prod) —
            #   if the ancestor already has one limit (below/sub OR above/sup)
            #   but not both, the next NoRel symbol fills the missing slot.
            elif ancestor.label in LIMIT_OPS:
                has_lo = (ancestor.below is not None or ancestor.sub  is not None)
                has_hi = (ancestor.above is not None or ancestor.sup  is not None)
                if has_lo and not has_hi:
                    slot = _pick_slot(ancestor, "Above")
                    ancestor.set_child(slot, nxt)
                    stack.append(ancestor)
                elif has_hi and not has_lo:
                    slot = _pick_slot(ancestor, "Below")
                    ancestor.set_child(slot, nxt)
                    stack.append(ancestor)
                else:
                    _rightmost(ancestor).set_child("Right", nxt)

            else:
                _rightmost(ancestor).set_child("Right", nxt)

            cur         = nxt
            group_start = nxt

        # ── Rules 2–4: Sub / Sup / Above / Below / Inside ───────────────────
        else:
            # Promote-numerator: when a fraction bar receives its Below child
            # but has no numerator yet, lift the whole preceding Right-chain.
            if (rel == "Below"
                    and cur.label in FRAC_SYMS
                    and cur.above is None
                    and cur.placed_via_norel):
                _promote_left_as_numerator(cur)

            slot = _pick_slot(cur, rel)
            cur.set_child(slot, nxt)
            stack.append(cur)
            cur         = nxt
            group_start = nxt

    # Find the root (node with no parent)
    for node in nodes:
        if node.parent is None:
            return node
    return nodes[0]   # fallback


# ─────────────────────────────────────────────────────────────────────────────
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
            # Full fraction: both slots filled
            core = rf"\frac{{{tree_to_latex(above)}}}{{{tree_to_latex(below)}}}"

        elif above is not None and below is None and right is not None:
            # Numerator known; first right-child is the denominator.
            # Tail (right-child's right) continues after the fraction.
            right_head       = right
            right_tail       = right_head.right
            right_head.right = None                   # temporarily detach
            denom            = tree_to_latex(right_head)
            right_head.right = right_tail             # restore
            tail             = tree_to_latex(right_tail)
            return rf"\frac{{{tree_to_latex(above)}}}{{{denom}}}" + tail

        elif above is None and below is not None and right is not None:
            # Denominator known; entire right chain is the numerator.
            return rf"\frac{{{tree_to_latex(right)}}}{{{tree_to_latex(below)}}}"

        elif above is not None and below is None:
            core = rf"\frac{{{tree_to_latex(above)}}}{{?}}"

        elif above is None and below is not None:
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
        # Fix C: some sequences use Sub/Sup for limits instead of Below/Above.
        # Merge: lo = below or sub,  hi = above or sup.
        lo = below if below is not None else sub
        hi = above if above is not None else sup
        core = label
        if hi is not None and lo is not None:
            core += f"_{{{tree_to_latex(lo)}}}^{{{tree_to_latex(hi)}}}"
        elif lo is not None:
            core += f"_{{{tree_to_latex(lo)}}}"
        elif hi is not None:
            core += f"^{{{tree_to_latex(hi)}}}"
        # Clear sub/sup so the generic sup/sub block below doesn't double-render
        sub = None if lo is sub else sub
        sup = None if hi is sup else sup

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
    examples = [
        # description                        relation string
        ("right chain",                      "a Right b Right c"),
        ("subscript",                        "x Sub 2"),
        ("superscript",                      "x Sup 2"),
        ("Fix A: sub+norel→sup",             "x Sub 1 NoRel 2"),
        ("Fix A: sup+norel→sub",             "x Sup 2 NoRel 1"),
        ("sub+sup on node",                  "x Sub i Sup 2"),
        ("minus = plain (Rule 6)",           "a Right - Right b"),
        ("frac group-NoRel-below",           "a NoRel - Below b"),
        ("frac -Above-num NoRel den",        "- Above a NoRel b"),
        ("frac \\frac Above NoRel",          "\\frac Above a NoRel b"),
        ("sqrt Inside",                      "\\sqrt Inside x"),
        ("sqrt quadratic inside",            "\\sqrt Inside b Sup 2 NoRel - Right 4 Right a Right c"),
        ("Fix B: sum Below+NoRel→Above",     "\\sum Below i Right = Right 1 NoRel N"),
        ("Fix B: sum Above+NoRel→Below",     "\\sum Above N NoRel i Right = Right 1"),
        ("Fix B: int Sub+NoRel→Sup",         "\\int Sub 0 NoRel 1"),
        ("norel backtrack",                  "a Right b NoRel c Right d"),
        ("group before frac",                "a Right b NoRel - Below c"),
        ("promote: x^2 norel - Below a",     "x Sup 2 NoRel - Below a"),
        ("promote: long chain norel - Below","b Sup 2 NoRel c Sup 2 NoRel - Right 4 NoRel d Sup 2 NoRel - Below a Sup 4"),
        ("Fix A: bracket sub+norel→sup",     "[ Right x Right ] Sub 0 NoRel 1"),
        ("Fix C: sum Sub lo Sup hi",         "\\sum Sub 0 Sup N"),
    ]

    print(f"{'Description':<42}  {'LaTeX'}")
    print("-" * 85)
    for desc, rel_str in examples:
        try:
            latex = gt_rel_to_latex(rel_str)
        except Exception as e:
            latex = f"ERROR: {e}"
        print(f"{desc:<42}  {latex}")
