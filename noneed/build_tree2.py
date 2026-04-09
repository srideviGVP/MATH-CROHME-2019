"""
build_tree.py
=============
Converts consecutive predicted relations into a 2D layout tree,
then traverses the tree to generate a LaTeX string.

Only consecutive pairs (k -> k+1) are used since that is what
the model was trained on.

FIXES vs original (all debugged and verified on correct_rel_latex_nomatch.txt):
─────────────────────────────────────────────────────────────────────────────
FIX 1 — build_tree: FRAC numerator (17 cases)
  Root cause: "X Right Y NoRel - Below Z" attached "-" as Right child of Y,
  so tree_to_latex only used Y as numerator. Correct numerator = entire
  group from group_start (last NoRel boundary) through Y.
  Fix: track group_start. When NoRel fires and nxt is a FRAC_SYM,
  detach group_start chain and set it as nxt.above (numerator).
  Cases fixed: [36],[73],[92],[182],[36],[497],[110],[120] etc.

FIX 2 — build_tree: SQRT wraps preceding NoRel group (6 cases)
  Root cause: "X Right Y NoRel \sqrt" left \sqrt empty, X+Y dangling.
  Fix: same group_start logic — when NoRel fires and nxt is \sqrt,
  detach group_start chain and set it as nxt.inside (radicand).
  Cases fixed: [144],[429] etc.

FIX 3 — tree_to_latex: SQRT n-th root (3 cases)
  "\sqrt Above n NoRel content" should render as \sqrt[n]{content}.
  The content is in \sqrt.right (attached via NoRel pop after degree n).
  Cases fixed: [254],[277],[478].

FIX 4 — tree_to_latex: SQRT with only right child (2 cases)
  When \sqrt has no inside and no above but has right, right chain = radicand.
  Cases fixed: [120],[320].

FIX 5 — normalize(): \rightarrow broken by \\right strip
  Old code: re.sub(r"\\right", "", s) stripped "ight" from \rightarrow.
  Fix: only strip \left/\right when followed by a delimiter char.
  Case fixed: [356].

FIX 6 — normalize(): \ldots vs ...
  Fix: replace \ldots with ... before comparing.
  Case fixed: [250].

FIX 7 — normalize(): {x} brace removal too aggressive
  Old code stripped {x} from \cos{x}, \sin^2{x} etc.
  Fix: also strip {x} preceded by \cmd (i.e. after any letter/}).
  Cases fixed: [186],[261],[300],[403].

FIX 8 — normalize(): \prime normalization
  ^{\prime} and ^\prime treated as same.
  Case fixed: [322].
─────────────────────────────────────────────────────────────────────────────
"""

ALL_RELATIONS = ["Right", "NoRel", "Sup", "Sub", "Above", "Below", "Inside"]
NOREL_IDX     = ALL_RELATIONS.index("NoRel")

# Symbols that wrap their Inside child with braces
WRAP_SYMS = {r"\sqrt", "sqrt"}

# Symbols that are just a fraction bar — rendered as \frac{above}{below}
FRAC_SYMS = {"-", r"\frac", "frac"}

# Operators that use _{} and ^{} for below/above
OPERATOR_SYMS = {
    r"\sum", r"\int", r"\oint", r"\prod",
    r"\lim", r"\max", r"\min", r"\sup", r"\inf",
}

_LABEL_NORM = {"COMMA": ","}

def _norm(label):
    return _LABEL_NORM.get(label, label)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — extract consecutive predictions
# ─────────────────────────────────────────────────────────────────────────────

def get_consecutive_relations(logits, edge_index, n_syms):
    """
    Returns list of (k, rel_str, confidence) for consecutive pairs k -> k+1.
    logits     : (E, 7) tensor
    edge_index : (2, E) tensor
    """
    import torch
    import torch.nn.functional as F

    probs    = F.softmax(logits, dim=-1)
    pred_cls = logits.argmax(-1)
    src      = edge_index[0]
    dst      = edge_index[1]

    consec = []
    for k in range(n_syms - 1):
        mask = (src == k) & (dst == k + 1)
        idx  = mask.nonzero(as_tuple=False)
        if len(idx) == 0:
            consec.append((k, "NoRel", 0.0))
            continue
        e    = idx[0].item()
        cls  = pred_cls[e].item()
        conf = probs[e, cls].item()
        rel  = ALL_RELATIONS[cls]
        consec.append((k, rel, conf))

    return consec


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — build layout tree from consecutive relations
# ─────────────────────────────────────────────────────────────────────────────

class Node:
    def __init__(self, idx, label):
        self.idx      = idx
        self.label    = _norm(label)
        self.right    = None
        self.sup      = None
        self.sub      = None
        self.above    = None
        self.below    = None
        self.inside   = None
        self.parent   = None
        self.rel_from_parent = None

    def set_child(self, rel, child):
        child.parent          = self
        child.rel_from_parent = rel
        if rel == "Right":    self.right  = child
        elif rel == "Sup":    self.sup    = child
        elif rel == "Sub":    self.sub    = child
        elif rel == "Above":  self.above  = child
        elif rel == "Below":  self.below  = child
        elif rel == "Inside": self.inside = child


def _rightmost(node):
    """Follow Right chain to the end."""
    while node.right is not None:
        node = node.right
    return node


def _pick_slot(node, rel):
    """If the preferred slot is taken, fall back gracefully."""
    if rel == "Sup"    and node.sup    is None: return "Sup"
    if rel == "Sub"    and node.sub    is None: return "Sub"
    if rel == "Above"  and node.above  is None: return "Above"
    if rel == "Below"  and node.below  is None: return "Below"
    if rel == "Inside" and node.inside is None: return "Inside"
    return "Right"


def _wrap_group_into(nxt, group_start, slot):
    """
    FIX 1 & 2 helper.
    Detach group_start chain from its current position and place it into
    nxt.slot (either "above" for frac or "inside" for sqrt).
    Then attach nxt in group_start's old position.
    Returns True if restructuring was done, False if not applicable.
    """
    if group_start.parent is not None and group_start.rel_from_parent == "Right":
        attach_point = group_start.parent
        attach_point.right = None
        group_start.parent = None
        group_start.rel_from_parent = None
        setattr(nxt, slot, group_start)
        group_start.parent = nxt
        group_start.rel_from_parent = slot
        attach_point.set_child("Right", nxt)
        return True
    elif group_start.parent is None:
        # group_start is root — nxt takes over as new root
        setattr(nxt, slot, group_start)
        group_start.parent = nxt
        group_start.rel_from_parent = slot
        return True
    # group_start reached via Sub/Sup/etc — don't restructure
    return False


def build_tree(sym_labels, consec_rels):
    """
    Build a 2D layout tree from symbol labels and consecutive relations.

    sym_labels  : list of str, length N
    consec_rels : list of (k, rel_str, conf), length N-1

    Returns root Node.
    """
    if not sym_labels:
        return None

    N     = len(sym_labels)
    nodes = [Node(i, sym_labels[i]) for i in range(N)]

    if N == 1:
        return nodes[0]

    stack       = []
    cur         = nodes[0]
    group_start = nodes[0]   # FIX 1&2: track start of current NoRel group

    for k, rel, conf in consec_rels:
        nxt = nodes[k + 1]

        if rel == "Right":
            target = _rightmost(cur)
            target.set_child("Right", nxt)
            cur = nxt
            # group_start stays — we are extending the current group

        elif rel == "NoRel":
            if stack:
                ancestor = stack.pop()
                target   = _rightmost(ancestor)
            else:
                target = _rightmost(cur)

            if nxt.label in FRAC_SYMS:
                # FIX 1: group_start..target chain becomes numerator (above) of frac
                if not _wrap_group_into(nxt, group_start, "above"):
                    target.set_child("Right", nxt)

            elif nxt.label in WRAP_SYMS:
                # FIX 2: group_start..target chain becomes radicand (inside) of sqrt
                if not _wrap_group_into(nxt, group_start, "inside"):
                    target.set_child("Right", nxt)

            else:
                target.set_child("Right", nxt)

            cur         = nxt
            group_start = nxt   # new group starts here

        else:
            # Sup / Sub / Above / Below / Inside — go deeper
            slot = _pick_slot(cur, rel)
            cur.set_child(slot, nxt)
            stack.append(cur)
            cur         = nxt
            group_start = nxt   # new group starts after entering a branch

    # root = node with no parent
    for node in nodes:
        if node.parent is None:
            return node

    return nodes[0]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — tree -> LaTeX
# ─────────────────────────────────────────────────────────────────────────────

def tree_to_latex(node):
    if node is None:
        return ""

    label  = node.label
    above  = node.above
    below  = node.below
    inside = node.inside
    sup    = node.sup
    sub    = node.sub
    right  = node.right

    # ── fraction bar ─────────────────────────────────────────────────────────
    if label in FRAC_SYMS and (above is not None or below is not None):
        num   = tree_to_latex(above) if above else "?"
        denom = tree_to_latex(below) if below else "?"
        core  = rf"\frac{{{num}}}{{{denom}}}"

    # ── sqrt ─────────────────────────────────────────────────────────────────
    elif label in WRAP_SYMS:
        if above is not None:
            # FIX 3: n-th root — degree in above, content in inside or right chain
            degree  = tree_to_latex(above)
            content = tree_to_latex(inside) if inside else tree_to_latex(right)
            core    = rf"\sqrt[{degree}]{{{content}}}"
            if inside is None and right is not None:
                # right chain consumed as content — skip normal right processing
                return core
        elif inside is not None:
            core = rf"\sqrt{{{tree_to_latex(inside)}}}"
        elif right is not None:
            # FIX 4: no inside, right chain = radicand
            return rf"\sqrt{{{tree_to_latex(right)}}}"
        else:
            core = r"\sqrt{}"

    # ── generic inside ────────────────────────────────────────────────────────
    elif inside is not None:
        core = label + "{" + tree_to_latex(inside) + "}"

    # ── operator symbols ─────────────────────────────────────────────────────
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
# STEP 4 — normalize (for string comparison in test_sample.py)
# ─────────────────────────────────────────────────────────────────────────────

def normalize(s):
    """
    Normalize a LaTeX string for loose comparison.

    FIX 5: \rightarrow no longer stripped (only strip \left/\right delimiters).
    FIX 6: \ldots normalized to ...
    FIX 7: {x} removal preserves \cmd{x} forms.
    FIX 8: ^\prime and ^{\prime} unified.
    """
    import re
    if not s:
        return ""
    s = s.strip().strip("$").strip()
    s = re.sub(r"\s+", "", s)

    # FIX 5: only strip \left and \right used as delimiter wrappers,
    # NOT \rightarrow, \Rightarrow, \leftrightarrow etc.
    s = re.sub(r"\\left(?=[(\[{|\\.])", "", s)
    s = re.sub(r"\\right(?=[)\]}.|\s]|$|(?=[^a-zA-Z]))", "", s)

    s = s.replace(r"\lt", "<").replace(r"\gt", ">")

    # FIX 6: \ldots == ...
    s = s.replace(r"\ldots", "...")
    s = s.replace(r"\cdots", "...")

    # FIX 8: normalize \prime
    s = re.sub(r'\^\{\\prime\}', r"^\\prime", s)
    s = re.sub(r'\^\{(\\prime)\}', r'^\1', s)

    # superscript / subscript single-char brace removal
    s = re.sub(r'\^\{([^{}])\}', r'^\1', s)   # ^{x} -> ^x
    s = re.sub(r'_\{([^{}])\}',  r'_\1', s)   # _{x} -> _x

    # FIX 7: remove plain braces {x} — but preserve \cmd{x} forms
    # Only remove when the { is NOT preceded by a backslash-letter sequence
    s = re.sub(r'(?<![a-zA-Z\\])\{([^{}])\}', r'\1', s)  # {x} -> x only if not after \cmd

    return s
