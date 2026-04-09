"""
build_tree.py
=============
Converts consecutive predicted relations into a 2D layout tree,
then traverses the tree to generate a LaTeX string.

Only consecutive pairs (k -> k+1) are used since that is what
the model was trained on.
"""

ALL_RELATIONS = ["Right", "NoRel", "Sup", "Sub", "Above", "Below", "Inside"]
NOREL_IDX     = ALL_RELATIONS.index("NoRel")

# Symbols that wrap their Inside child with braces
WRAP_SYMS = {r"\sqrt", "sqrt"}

# Symbols that are just a fraction bar — rendered as \frac{above}{below}
FRAC_SYMS = {"-", r"\frac", "frac"}

# Operators that use _{} and ^{} for below/above (not \underset/\overset)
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

    probs    = F.softmax(logits, dim=-1)   # (E, 7)
    pred_cls = logits.argmax(-1)            # (E,)
    src      = edge_index[0]
    dst      = edge_index[1]

    consec = []
    for k in range(n_syms - 1):
        # find edge k -> k+1
        mask = (src == k) & (dst == k + 1)
        idx  = mask.nonzero(as_tuple=False)
        if len(idx) == 0:
            consec.append((k, "NoRel", 0.0))
            continue
        e      = idx[0].item()
        cls    = pred_cls[e].item()
        conf   = probs[e, cls].item()
        rel    = ALL_RELATIONS[cls]
        consec.append((k, rel, conf))

    return consec   # length = n_syms - 1


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — build layout tree from consecutive relations
# ─────────────────────────────────────────────────────────────────────────────

class Node:
    def __init__(self, idx, label):
        self.idx      = idx
        self.label    = _norm(label)
        self.right    = None   # Node
        self.sup      = None   # Node
        self.sub      = None   # Node
        self.above    = None   # Node
        self.below    = None   # Node
        self.inside   = None   # Node
        self.parent   = None   # Node
        self.rel_from_parent = None  # which slot this node occupies

    def set_child(self, rel, child):
        child.parent          = self
        child.rel_from_parent = rel
        if rel == "Right":   self.right  = child
        elif rel == "Sup":   self.sup    = child
        elif rel == "Sub":   self.sub    = child
        elif rel == "Above": self.above  = child
        elif rel == "Below": self.below  = child
        elif rel == "Inside":self.inside = child


def build_tree(sym_labels, consec_rels):
    """
    Build a 2D layout tree from symbol labels and consecutive relations.

    sym_labels  : list of str, length N
    consec_rels : list of (k, rel_str, conf), length N-1
                  output of get_consecutive_relations()

    Returns root Node.

    Tree-building rule (standard CROHME approach):
    - Maintain a "current context" stack.
    - For each relation (k -> k+1):
        Right   -> attach k+1 as Right child of k,
                   new current = k+1 (stay same level)
        Sup/Sub/Above/Below/Inside
                -> attach k+1 as that child of k,
                   push k onto stack (we will pop back after the branch ends)
        NoRel   -> treat as Right (best fallback)

    "Popping" back: when we see a Right after a branch, we pop back to the
    nearest ancestor that still has no Right child yet — this is how
    x^{2} + y works: after 2 (Sup of x), + is Right of x not of 2.
    """
    if not sym_labels:
        return None

    N     = len(sym_labels)
    nodes = [Node(i, sym_labels[i]) for i in range(N)]

    if N == 1:
        return nodes[0]

    # stack holds ancestors waiting for a Right continuation
    # each entry = Node that "opened" a branch
    stack = []
    cur   = nodes[0]   # current attachment point

    for k, rel, conf in consec_rels:
        nxt = nodes[k + 1]

        if rel == "Right":
            # stay at same level — attach as Right of current rightmost
            target = _rightmost(cur)
            target.set_child("Right", nxt)
            cur = nxt

        elif rel == "NoRel":
            # end of a subtree — pop back to last ancestor waiting for Right
            if stack:
                ancestor = stack.pop()
                target   = _rightmost(ancestor)
            else:
                target = _rightmost(cur)
            target.set_child("Right", nxt)
            cur = nxt

        else:
            # Sup / Sub / Above / Below / Inside — go deeper
            slot = _pick_slot(cur, rel)
            cur.set_child(slot, nxt)
            stack.append(cur)   # push so NoRel/Right can pop back
            cur = nxt

    # root = node with no parent
    for node in nodes:
        if node.parent is None:
            return node

    return nodes[0]   # fallback


def _rightmost(node):
    """Follow Right chain to the end."""
    while node.right is not None:
        node = node.right
    return node


def _pick_slot(node, rel):
    """If the preferred slot is taken, fall back gracefully."""
    preferred = rel
    if preferred == "Sup"   and node.sup    is None: return "Sup"
    if preferred == "Sub"   and node.sub    is None: return "Sub"
    if preferred == "Above" and node.above  is None: return "Above"
    if preferred == "Below" and node.below  is None: return "Below"
    if preferred == "Inside"and node.inside is None: return "Inside"
    # slot taken — attach as Right of rightmost descendant
    return "Right"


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

    # ── fraction bar (has explicit above/below children) ──────────────────────
    if label in FRAC_SYMS and (above is not None or below is not None):
        num   = tree_to_latex(above) if above else "?"
        denom = tree_to_latex(below) if below else "?"
        core  = rf"\frac{{{num}}}{{{denom}}}"

    # ── sqrt ──────────────────────────────────────────────────────────────────
    elif label in WRAP_SYMS:
        content = tree_to_latex(inside) if inside else ""
        core    = rf"\sqrt{{{content}}}"

    # ── generic inside ────────────────────────────────────────────────────────
    elif inside is not None:
        core = label + "{" + tree_to_latex(inside) + "}"

    # ── operator symbols: \sum \int \lim etc. use _{} ^{} ────────────────────
    elif label in OPERATOR_SYMS:
        core = label
        if above is not None and below is not None:
            core += f"_{{{tree_to_latex(below)}}}^{{{tree_to_latex(above)}}}"
        elif below is not None:
            core += f"_{{{tree_to_latex(below)}}}"
        elif above is not None:
            core += f"^{{{tree_to_latex(above)}}}"

    # ── plain symbol ──────────────────────────────────────────────────────────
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

    # ── continue rightward, but check if right child is a fraction bar ────────
    if right is not None:
        if (right.label in FRAC_SYMS
                and right.above is None
                and right.below is not None):
            # numerator = current core, denominator = right.below
            denom = tree_to_latex(right.below)
            after = tree_to_latex(right.right)
            core  = rf"\frac{{{core}}}{{{denom}}}" + after
        else:
            core += tree_to_latex(right)

    return core