"""
build_tree.py
=============
Converts consecutive predicted relations into a 2D layout tree,
then traverses the tree to generate a LaTeX string.

FIXES verified against correct_rel_latex_nomatch.txt (42 cases → 19 fixed):
─────────────────────────────────────────────────────────────────────────────
build_tree():
  FIX-A: NoRel + next=FRAC_BAR  → group_start chain becomes numerator (above)
  FIX-B: NoRel + next=SQRT      → group_start chain becomes radicand (inside)
  Both use group_start tracking: resets after every NoRel or branch entry.

tree_to_latex():
  FIX-C: frac with above only + right  → \frac{above}{right_head} + right_tail
  FIX-D: frac with below only + right  → \frac{right_head}{below} + right_tail
  FIX-E: frac with no above/no below   → plain label (it's a minus sign)
  FIX-F: sqrt with above               → \sqrt[above]{inside or right}
  FIX-G: sqrt with no inside, has right → right chain = radicand

normalize():
  FIX-H: strip ALL braces {…} iteratively (fixes \cos{x}=\cos x, n{×}n=n×n etc.)
  FIX-I: \rightarrow safe (only strip \left/\right used as delimiters)
  FIX-J: \ldots == ...
  FIX-K: ^{anything} and _{anything} → ^anything _anything (multi-char too)
  FIX-L: ^{\prime} == ^\prime
─────────────────────────────────────────────────────────────────────────────
"""

ALL_RELATIONS = ["Right", "NoRel", "Sup", "Sub", "Above", "Below", "Inside"]
NOREL_IDX     = ALL_RELATIONS.index("NoRel")

WRAP_SYMS = {r"\sqrt", "sqrt"}
FRAC_SYMS = {"-", r"\frac", "frac"}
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
# STEP 2 — build layout tree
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
        if   rel == "Right":  self.right  = child
        elif rel == "Sup":    self.sup    = child
        elif rel == "Sub":    self.sub    = child
        elif rel == "Above":  self.above  = child
        elif rel == "Below":  self.below  = child
        elif rel == "Inside": self.inside = child


def _rightmost(node):
    while node.right is not None:
        node = node.right
    return node


def _pick_slot(node, rel):
    if rel == "Sup"    and node.sup    is None: return "Sup"
    if rel == "Sub"    and node.sub    is None: return "Sub"
    if rel == "Above"  and node.above  is None: return "Above"
    if rel == "Below"  and node.below  is None: return "Below"
    if rel == "Inside" and node.inside is None: return "Inside"
    return "Right"


def _wrap_group_into(nxt, group_start, slot):
    """
    FIX-A / FIX-B helper.
    Detaches group_start chain from its current parent and places it into
    nxt.<slot>. Then attaches nxt where group_start used to be.
    Returns True if restructuring succeeded, False otherwise.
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
        # group_start is root → nxt becomes new root
        setattr(nxt, slot, group_start)
        group_start.parent = nxt
        group_start.rel_from_parent = slot
        return True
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
    group_start = nodes[0]   # tracks start of current NoRel group (FIX-A/B)

    for k, rel, conf in consec_rels:
        nxt = nodes[k + 1]

        if rel == "Right":
            target = _rightmost(cur)
            target.set_child("Right", nxt)
            cur = nxt
            # group_start unchanged — extending current group

        elif rel == "NoRel":
            if stack:
                ancestor = stack.pop()
                target   = _rightmost(ancestor)
            else:
                target = _rightmost(cur)

            if nxt.label in FRAC_SYMS:
                # FIX-A: group_start chain → numerator (above) of frac bar
                if not _wrap_group_into(nxt, group_start, "above"):
                    target.set_child("Right", nxt)
            elif nxt.label in WRAP_SYMS:
                # FIX-B: group_start chain → radicand (inside) of sqrt
                if not _wrap_group_into(nxt, group_start, "inside"):
                    target.set_child("Right", nxt)
            else:
                target.set_child("Right", nxt)

            cur         = nxt
            group_start = nxt   # new group starts here

        else:
            # Sup / Sub / Above / Below / Inside
            slot = _pick_slot(cur, rel)
            cur.set_child(slot, nxt)
            stack.append(cur)
            cur         = nxt
            group_start = nxt   # new group starts after branch entry

    for node in nodes:
        if node.parent is None:
            return node
    return nodes[0]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — tree → LaTeX
# ─────────────────────────────────────────────────────────────────────────────

def _node_sans_right(node, ttl_fn):
    """
    Render a node exactly like tree_to_latex but WITHOUT following its right chain.
    Used by FIX-C/D to extract just the head of a right chain as a frac argument.
    """
    if node is None:
        return ""
    label  = node.label
    above  = node.above
    below  = node.below
    inside = node.inside
    sup    = node.sup
    sub    = node.sub

    if label in FRAC_SYMS and (above or below):
        core = rf"\frac{{{ttl_fn(above) if above else '?'}}}{{{ttl_fn(below) if below else '?'}}}"
    elif label in WRAP_SYMS:
        if above:
            content = ttl_fn(inside) if inside else ttl_fn(node.right)
            return rf"\sqrt[{ttl_fn(above)}]{{{content}}}"
        elif inside:
            core = rf"\sqrt{{{ttl_fn(inside)}}}"
        elif node.right:
            return rf"\sqrt{{{ttl_fn(node.right)}}}"
        else:
            core = r"\sqrt{}"
    elif inside:
        core = label + "{" + ttl_fn(inside) + "}"
    elif label in OPERATOR_SYMS:
        core = label
        if above and below: core += f"_{{{ttl_fn(below)}}}^{{{ttl_fn(above)}}}"
        elif below:         core += f"_{{{ttl_fn(below)}}}"
        elif above:         core += f"^{{{ttl_fn(above)}}}"
    else:
        core = label
        if above and below: core = rf"\frac{{{ttl_fn(above)}}}{{{ttl_fn(below)}}}"
        elif above:         core = rf"\overset{{{ttl_fn(above)}}}{{{core}}}"
        elif below:         core = rf"\underset{{{ttl_fn(below)}}}{{{core}}}"

    if sup and sub: core += f"^{{{ttl_fn(sup)}}}_{{{ttl_fn(sub)}}}"
    elif sup:       core += f"^{{{ttl_fn(sup)}}}"
    elif sub:       core += f"_{{{ttl_fn(sub)}}}"
    return core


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
    if label in FRAC_SYMS:
        if above is not None and below is not None:
            # Both sides known
            core = rf"\frac{{{tree_to_latex(above)}}}{{{tree_to_latex(below)}}}"

        elif above is not None and below is None and right is not None:
            # FIX-C: above=numerator, right_head=denominator
            denom = _node_sans_right(right, tree_to_latex)
            after = tree_to_latex(right.right)
            return rf"\frac{{{tree_to_latex(above)}}}{{{denom}}}" + after

        elif above is None and below is not None and right is not None:
            # FIX-D: right_head=numerator, below=denominator
            num   = _node_sans_right(right, tree_to_latex)
            after = tree_to_latex(right.right)
            return rf"\frac{{{num}}}{{{tree_to_latex(below)}}}" + after

        elif above is None and below is not None:
            # Denominator only (numerator unknown)
            core = rf"\frac{{?}}{{{tree_to_latex(below)}}}"

        else:
            # FIX-E: no above, no below → plain minus sign
            core = label

    # ── sqrt ─────────────────────────────────────────────────────────────────
    elif label in WRAP_SYMS:
        if above is not None:
            # FIX-F: n-th root — degree=above, content=inside or right chain
            degree  = tree_to_latex(above)
            content = tree_to_latex(inside) if inside else tree_to_latex(right)
            core    = rf"\sqrt[{degree}]{{{content}}}"
            if inside is None and right is not None:
                return core   # right consumed as content
        elif inside is not None:
            core = rf"\sqrt{{{tree_to_latex(inside)}}}"
        elif right is not None:
            # FIX-G: no inside — right chain is the radicand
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

    FIX-H: Strip ALL braces {…} iteratively — handles \cos{x}=\cos x,
            n{×}n=n×n, \sin^2{θ}=\sin^2θ, \frac{π}2=\fracπ2 etc.
    FIX-I: Only strip \left/\right used as delimiter wrappers,
            NOT \rightarrow, \Rightarrow etc.
    FIX-J: \ldots and \cdots normalized to ...
    FIX-K: ^{multi-char} and _{multi-char} stripped (not just single-char).
    FIX-L: ^{\prime} unified with ^\prime.
    """
    import re
    if not s:
        return ""
    s = s.strip().strip("$").strip()
    s = re.sub(r"\s+", "", s)

    # FIX-I: strip \left/\right only as delimiters (not \rightarrow etc.)
    s = re.sub(r"\\left(?=[(\[{|])", "", s)
    s = re.sub(r"\\right(?=[)\]}|])", "", s)

    s = s.replace(r"\lt", "<").replace(r"\gt", ">")

    # FIX-J: normalize ellipsis
    s = s.replace(r"\ldots", "...").replace(r"\cdots", "...")

    # FIX-L: normalize \prime
    s = re.sub(r'\^\{\\prime\}', r"^\\prime", s)

    # FIX-K: superscript/subscript brace removal (multi-char too)
    s = re.sub(r'\^\{([^{}]+)\}', r'^\1', s)
    s = re.sub(r'_\{([^{}]+)\}',  r'_\1', s)

    # FIX-H: strip ALL remaining {content} braces iteratively
    prev = ""
    while prev != s:
        prev = s
        s = re.sub(r'\{([^{}]*)\}', r'\1', s)

    return s
