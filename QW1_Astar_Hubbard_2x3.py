"""
Quantum Wasserstein-1 (QW1) / A* diagnostics for the half-filled 2x3 Hubbard model
-- ground state (T = 0), U/t sweep, FULL Fock space 4^6 (12 JW qubits), A* in the normalised Pauli basis
==================================================================================================
(Same physics and definitions as QW1_Astar_Hubbard_2x2.py: ground states of adjacent sweep points -> consensus ADMM for QW1 and the
 witness A* -> Pauli-basis locality diagnostics -> the same figures.  k = number of lattice sites on which the fermionic operator acts.)
(The lattice is a parameter: --lattice 2x2 reproduces the 2x2 code; 2x3 is the target of this file.)

MODEL  (unchanged)
------------------
    H = -t sum_{<ij>,s} (c^+_{is} c_{js} + h.c.) + U sum_i (n_{i up} - 1/2)(n_{i dn} - 1/2),   t = 1, NN bonds, open boundaries, 2x3.
    The states rho_i are the ground states in the half-filled sector N_up = N_dn = 3 (400 states; a singlet for U > 0); degenerate
    ground states (gap < 1e-8) are detected and excluded, exactly as in the 2x2 script.

ENCODING (Jordan-Wigner, needed for the Pauli basis)  (unchanged)
-----------------------------------------------------------------
    Each lattice site is two qubits (spin up, spin down): qubit q = 2*site + spin, site s = 2*column + row, c_q = Z_0 ... Z_{q-1} (|0><1|)_q.
    The QW1 dual uses the 6 lattice sites as its local systems: E_s = (1_s/4) (x) Tr_s over the two qubits of site s, so
    W = sum_s (1 - E_s) is diagonal in the Pauli basis (eigenvalue k_JW = number of sites on which a string acts) and the H-update is a
    division by it.  The dual lives on the full 4^6 = 4096-dimensional space; the half-filled sector only fixes the two states rho_i, rho_i+1.
    Locality of the diagnostics: k = number of lattice sites on which the FERMIONIC operator acts (JW Z strings NOT counted, every hop is a
    k = 2 object); the Pauli-string weight (Z strings counted) is kept in the Excel sheet Locality_w_k_JWframe.

A* IN THE NORMALISED PAULI BASIS  (unchanged)
---------------------------------------------
    G_a = P_a / 2^(N/2) (N = 12 qubits), Tr[G_a G_b] = delta_ab,  A* = sum_a c_a G_a,  W1 = Tr[A* (rho_i+1 - rho_i)] = sum_a c_a dr_a.
    Locality weights w_k = sum_{strings on k sites} c_a^2 / sum_{a != 1} c_a^2, the Delta-rho share ||dr_k||^2/||dr||^2 and the
    W1 share W1_k / W1 (sum over k = 1).  FINE operator classes (k, generic fermionic pattern n_i, D_i, c^dag_i c_j, ...) as in the 2x2
    script stay in the Excel file; the FIGURES group them into physical sectors (next section).

PHYSICAL SECTORS (figures fig5b_locality_k<k>: at most six curves per k instead of one per fine class)
-----------------------------------------------------------------------------------------------------
    f = number of fermion operators (c, c^dag) in the class, "dressed" = at least one density factor n_i or D_i besides them:
      0  n            f = 0, only n_i factors             (density-density correlators)
      1  D            f = 0, at least one D_i             (double-occupancy correlators)
      2  c^dag c      f = 2, bare                         (single-particle hop / bilinear)
      3  c^dag c (n,D) f = 2, dressed                     (density-dressed hop, correlated hopping)
      4  c^dag c^dag c c  f >= 4, bare                    (two-body / pair hopping / multi-hop)
      5  c^dag c^dag c c (n,D)  f >= 4, dressed
    The sectors partition the fine classes: sum over sectors = w_k (checked).  Edit SECTOR_LABELS / the rule in _build_tables to regroup.

NUMERICS THAT DIFFER FROM THE 2x2 SCRIPT (same mathematics, same ADMM iteration, same stopping rule)
----------------------------------------------------------------------------------------------------
    Dense 4096x4096 ADMM variables (134 MB each, x6 sites x several copies, Pauli transform every step) are replaced by an exactly
    equivalent COMPRESSED form:
      * every ADMM variable commutes with N_up and N_dn, so it is stored only inside the 49 charge blocks (853,776 numbers instead of 16.7M);
      * the site-erase maps E_s are sparse matrices on that compressed space (4 non-zeros per column), built once;
      * W^-1 (division by the number of active sites in the Pauli basis) is the polynomial p(W) with p(0)=0, p(k)=1/k, k=1..6, in the
        commuting projectors E_s (Newton form, 6 sparse mat-vec sums) -- no Pauli transform inside the iteration;
      * the eigenvalue clip is a batched eigh per charge block (as before), optionally one thread per site (--g-threads);
      * the Pauli diagnostics are STREAMED: a Pauli string is (x, z) = (flip mask, phase mask); for every charge-allowed x only the
        diagonal v_x[j] = A[j, j^x] is read from the compressed A* and one fast Walsh-Hadamard transform gives c_(x,z) for all z.
        No 4^N array and no dense matrix is ever built; the fine class of a string is computed from (x, z) on the fly
        (key = multiset of site codes), the sectors from the key by a table.  Same numbers as the dense transform (--check).
    Cost: ~ms-scale sparse algebra + the block eigh (the only heavy step); the diagnostics take about a second (2x3) per finished pair.
    Run --check to verify the compressed operators and the streamed diagnostics against the dense ones (up to 12 qubits).

CONVERGENCE OF A*  (unchanged defaults)
---------------------------------------
    ADMM (rho = 0.01, alpha = 1.6) from zero for every pair; it stops only when W1 AND the dual operator H are stationary over 50
    iterations (--tol-q 2e-6, --tol-h 1e-4).  The iteration counts at which looser levels are reached are logged (run_log.txt).  In the 2x2
    log the (1e-3, 1e-2) level is reached after ~7x fewer iterations than the default; use --tol-q / --tol-h to trade accuracy for time.
    Every finished pair is checkpointed (_checkpoints_hubbard_2x3/) and skipped on restart; unfinished pairs are also checkpointed
    inside the iteration every --ckpt-minutes and resumed from there; --hours H stops all workers cleanly after H hours (state saved).

PLOTTING THRESHOLD (PLOT_MIN = 1e-6)  (unchanged)
-------------------------------------------------
    Curves whose maximum over the sweep never exceeds PLOT_MIN = 1e-6 are NOT drawn (no legend entry, no empty panel); all values stay in
    the Excel file.

OUTPUTS (hubbard_out_2x3/ next to this script)
----------------------------------------------
    fig1_qw1_chi, fig5_locality_all, fig5b_locality_k<k> (physical sectors), fig6_category_contributions,
    qw1_hubbard_2x3_results.xlsx (all numbers incl. fine classes and sectors; A* Pauli coefficients: the 200000 strings with the largest |c| over the sweep),
    run_log.txt (iterations, ms per iteration, tolerance ladder per pair)

HOW TO RUN
----------
   python QW1_Astar_Hubbard_2x3.py --check                    # verification of the compressed operators, then exit
   python QW1_Astar_Hubbard_2x3.py --bench 50                 # time 50 ADMM iterations of one pair (ms/it per stage), then exit
   python QW1_Astar_Hubbard_2x3.py --quick                    # smoke test, U = 1..4
   python QW1_Astar_Hubbard_2x3.py --hours 7.5                # full sweep; workers / threads chosen automatically (see below)
   # AUTOMATIC PARALLELISM: cores = allocated cores (SLURM), capped at --max-cores 56; workers = min(U pairs, cores, memory limit);
   # threads per pair = round(cores / workers) (<= one per lattice site).  19 pairs on 56 cores -> 19 workers x 3 threads.
   # --n-workers / --g-threads override.  Several nodes: each node a slice of the pairs, then one merge from the checkpoints
   srun -N5 -n5 bash -c 'python QW1_Astar_Hubbard_2x3.py --pairs $((SLURM_PROCID*4)):$((SLURM_PROCID*4+4)) --hours 7.5'
   python QW1_Astar_Hubbard_2x3.py --merge
   # after a time-out / crash: submit the same command again, unfinished pairs resume from their saved state
   # (all nodes must see the same output folder; --lattice 2x2 runs the same code on the 2x2 plaquette)
"""

import os
import sys


def _cli_value(name, default):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


LATTICE = tuple(int(x) for x in _cli_value("--lattice", os.environ.get("QW1_LATTICE", "2x3")).lower().split("x"))

_BLAS = str(_cli_value("--blas-threads", os.environ.get("QW1_THREADS", "1")))
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = _BLAS                 # parallelism: one process per U pair (+ optional threads over the sites, --g-threads)

import time
import argparse
import pickle
import hashlib
import contextlib
import multiprocessing as mp
from collections import deque
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scipy.sparse as sp
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, MaxNLocator

# =========================================================================
# >>> EDIT HERE <<<
# =========================================================================
# LATTICE = (rows, columns) is taken from --lattice (default 2x3, or the environment variable QW1_LATTICE)
U_MIN, U_MAX, DEL_U = 0.5, 10.0, 0.5
T_HOP = 1.0
# =========================================================================

ADMM_RHO_DEFAULT = 0.01
ADMM_ALPHA_DEFAULT = 1.6
TOL_Q_DEFAULT = 2e-6            # relative change of W1 over STOP_WINDOW_ITERS iterations ...
TOL_H_DEFAULT = 1e-4            # ... AND of the witness H
LADDER = [(1e-3, 1e-2), (1e-4, 1e-3), (2e-6, 1e-3), (2e-6, 1e-4)]     # iterations to reach each level are logged
MAX_ITER_DEFAULT = 60000
STOP_CHECK_EVERY = 10
STOP_WINDOW_ITERS = 50
STOP_MIN_ITERS = 60
DEG_TOL = 1e-8
CKPT_MINUTES_DEFAULT = 20.0     # in-iteration checkpoint of an unfinished pair (z, u, histories)
PAULI_COEF_KEEP = 1e-6          # A* strings below this are not stored per pair
EXCEL_MAX_STRINGS = 200000      # strings written to the Excel sheet Astar_Pauli_coeffs (largest |c| over the sweep)
PLOT_MIN = 1e-6                 # curves whose maximum never exceeds this are NOT drawn (they stay in the Excel file)
SPLIT_MAX_LEGEND = 4            # curve types per panel
MAX_COLS = 3                    # panels per row (more panels -> more rows)
PANEL_W = 3.5
SPLIT_SHARE_Y = False
PERK_SYMLOG_RATIO = 25.0
PERK_NMARK = 14

SERIES_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
                 "#000000", "#882255", "#44AA99", "#999933", "#117733", "#AA4499",
                 "#661100", "#6699CC", "#DDCC77", "#888888", "#332288", "#CC6677", "#AA7744", "#4477AA"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "*",
                  "d", "H", "8", "+", "x", "1", "2", "3"]
ISO_COLOR = "#B2182B"
COMPACT_W, COMPACT_H = 3.9, 3.3
PLOT_RC = {"font.size": 10, "axes.labelsize": 11.5, "axes.titlesize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
           "legend.fontsize": 10, "legend.frameon": False}


def configure_plot_style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
        "axes.labelsize": 11.5, "axes.titlesize": 10.5, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 8.5, "legend.frameon": False,
        "lines.linewidth": 1.3, "lines.markersize": 4, "axes.grid": False,
    })


configure_plot_style()


def _savefig(fig, stem):
    fig.savefig(f"{stem}.png")
    plt.close(fig)


# =========================================================================
# PART 1 -- LATTICE, JORDAN-WIGNER OPERATORS, CHARGE SECTORS, COMPRESSED OPERATORS
# =========================================================================
ROWS, COLS = LATTICE
N_SITES = ROWS * COLS
NQ = 2 * N_SITES                         # qubits (spin orbitals); qubit q = 2*site + spin (0 = up, 1 = dn)
DIM = 1 << NQ


def LATS():
    return rf"${ROWS}\times{COLS}$"


def lattice_bonds(rows, cols):
    coord = [(s % rows, s // rows) for s in range(rows * cols)]          # site s = 2*c + r (rung-major)
    site = {rc: s for s, rc in enumerate(coord)}
    return sorted((min(site[(r, c)], site[(r2, c2)]), max(site[(r, c)], site[(r2, c2)]))
                  for (r, c) in coord for (r2, c2) in ((r + 1, c), (r, c + 1)) if (r2, c2) in site)


BONDS = lattice_bonds(ROWS, COLS)
PX = np.array([[0, 1], [1, 0]], float)
PY = np.array([[0, -1j], [1j, 0]])
PZ = np.array([[1, 0], [0, -1]], float)
PI = np.eye(2)
PAULIS = [PI, PX, PY, PZ]
PLET = "IXYZ"


def _kron(ops):
    """Sparse Kronecker product of small matrices."""
    out = sp.csr_matrix(np.ones((1, 1)))
    for o in ops:
        out = sp.kron(out, sp.csr_matrix(o), format="csr")
    return out


def jw_annihilation(q):
    """c_q = Z_0 ... Z_{q-1} (|0><1|)_q  (|1> = occupied): Jordan-Wigner string on all qubits before q  (sparse)."""
    sm = np.array([[0.0, 1.0], [0.0, 0.0]])
    return _kron([PZ] * q + [sm] + [PI] * (NQ - q - 1))


def build_hamiltonian_parts():
    """H(U) = H_hop + U * H_int (sparse, real symmetric):  H_hop = -t sum_<ij>,s (c+_is c_js + h.c.),  H_int = sum_i (n_iup - 1/2)(n_idn - 1/2)."""
    c = [jw_annihilation(q) for q in range(NQ)]
    cd = [x.T.tocsr() for x in c]
    hop = sp.csr_matrix((DIM, DIM))
    for (i, j) in BONDS:
        for s in (0, 1):
            a, b = 2 * i + s, 2 * j + s
            hop = hop - T_HOP * (cd[a] @ c[b] + cd[b] @ c[a])
    n = [cd[q] @ c[q] for q in range(NQ)]
    ident = sp.identity(DIM, format="csr")
    hint = sp.csr_matrix((DIM, DIM))
    for i in range(N_SITES):
        hint = hint + (n[2 * i] - 0.5 * ident) @ (n[2 * i + 1] - 0.5 * ident)
    return hop.tocsr(), hint.tocsr()


def charge_sectors():
    """Basis states grouped by (N_up, N_dn).  H, rho and every ADMM variable are block diagonal in these sectors."""
    b = np.arange(DIM)
    bit = lambda q: (b >> (NQ - 1 - q)) & 1
    nup = sum(bit(2 * s) for s in range(N_SITES)); ndn = sum(bit(2 * s + 1) for s in range(N_SITES))
    key = nup * (N_SITES + 1) + ndn
    return {int(k): np.where(key == k)[0] for k in np.unique(key)}


# ---- dense erase map and the normalised Pauli basis (used for the one-off Pauli diagnostics and for --check) ----
def erase_qubit(X, q):
    """E_q X = (1_q/2) (x) Tr_q X  (partial trace over qubit q, replaced by the normalised identity)."""
    a, b = 1 << q, 1 << (NQ - q - 1)
    X6 = X.reshape(a, 2, b, a, 2, b)
    T = 0.5 * (X6[:, 0, :, :, 0, :] + X6[:, 1, :, :, 1, :])
    out = np.zeros_like(X6)
    out[:, 0, :, :, 0, :] = T
    out[:, 1, :, :, 1, :] = T
    return out.reshape(DIM, DIM)


_M = np.array([[PAULIS[al][b, a] / np.sqrt(2.0) for a in (0, 1) for b in (0, 1)] for al in range(4)])      # (alpha, 2a+b), unitary
_MH = _M.conj().T
_PERM = [x for s in range(NQ) for x in (s, NQ + s)]
_IPERM = list(np.argsort(_PERM))


def to_pauli(X):
    """Coefficients c_alpha = Tr[G_alpha X], G_alpha = P_alpha / 2^(NQ/2) (normalised Pauli strings): array (4,)*NQ, index 0123 = I X Y Z."""
    T = np.asarray(X, complex).reshape((2,) * (2 * NQ)).transpose(_PERM).reshape((4,) * NQ)
    for ax in range(NQ):
        T = np.moveaxis(np.tensordot(_M, T, axes=([1], [ax])), 0, ax)
    return T


def from_pauli(C):
    T = C
    for ax in range(NQ):
        T = np.moveaxis(np.tensordot(_MH, T, axes=([1], [ax])), 0, ax)
    return T.reshape((2, 2) * NQ).transpose(_IPERM).reshape(DIM, DIM)


_SITE = "ijklmnopqrstuvwx"


def op_label(letters):
    """GENERIC fermionic operator class of a Pauli string (letters 0..3 = I X Y Z per qubit); None for identity / odd fermion parity.
    Spin and the actual site positions are dropped, so all strings of the same operator structure are one class and their weights ADD
    (the classes partition the strings: sum over classes = w_k).  Site roles:  n_i (one density), D_i = n_i,up n_i,dn, c^dag_i / c_i.
    (Reference implementation, one string at a time; the sweep uses the vectorised equivalent build_categories, tested against this in --check.)"""
    flips = [q for q, l in enumerate(letters) if l in (1, 2)]
    if len(flips) % 2:
        return None
    ext, nf = [], 0
    for q, l in enumerate(letters):
        if l in (1, 2):
            nf += 1
        elif nf % 2 == 1 and l == 0:      # inside a flip pair the JW string supplies Z; an I letter means an extra Z_q ~ n_q
            ext.append(q)
        elif nf % 2 == 0 and l == 3:      # outside the pairs a Z letter is an extra Z_q ~ n_q
            ext.append(q)
    if not flips and not ext:
        return None
    role = {}                              # site -> (double occupancy D, single density n, number of flips)
    for st in {q // 2 for q in ext + flips}:
        ne = sum(q // 2 == st for q in ext)
        role[st] = (int(ne == 2), int(ne == 1), sum(q // 2 == st for q in flips))
    order = sorted(role, key=lambda st: role[st], reverse=True)      # canonical: sites of equal role are interchangeable
    return label_from_roles([role[st] for st in order])


def label_from_roles(roles):
    """Label of the operator class from the site roles (D, n, flips) of the active sites, sorted in descending order."""
    toks = [("D" if r[0] else "n", i) for i, r in enumerate(roles) if r[0] or r[1]]
    fl = [i for i, r in enumerate(roles) for _ in range(r[2])]
    m = len(fl) // 2
    toks += [("cd", i) for i in fl[:m]] + [("c", i) for i in fl[m:]]
    parts, a = [], 0
    while a < len(toks):
        kind, st = toks[a]
        mult = 1
        while a + mult < len(toks) and toks[a + mult] == toks[a]:
            mult += 1
        a += mult
        base = {"n": "n", "D": "D", "cd": r"c^\dagger", "c": "c"}[kind] + "_{" + _SITE[st] + "}"
        parts.append(base if mult == 1 else f"({base})^{mult}")
    return "$" + r"\," .join(parts) + "$", len(roles)


def _chunk_codes(n0, n1):
    """Vectorised op_label ingredients for the Pauli strings with flat index n0..n1-1 (letters of qubit q = base-4 digit q from the left)."""
    n = np.arange(n0, n1, dtype=np.int64)
    L = np.empty((len(n), NQ), np.uint8)
    for q in range(NQ):
        L[:, q] = (n >> (2 * (NQ - 1 - q))) & 3
    flip = (L == 1) | (L == 2)
    par = (np.cumsum(flip, axis=1) & 1).astype(bool)                       # parity of the flips up to (and including) qubit q
    ext = (~flip) & ((par & (L == 0)) | (~par & (L == 3)))
    ne = ext[:, 0::2].astype(np.int8) + ext[:, 1::2]
    nfl = flip[:, 0::2].astype(np.int8) + flip[:, 1::2]
    code = (ne == 2) * 6 + (ne == 1) * 3 + nfl                              # (D, n, flips) -> D*6 + n*3 + flips  (0 = inactive site)
    wt = ((L[:, 0::2] > 0) | (L[:, 1::2] > 0)).sum(axis=1).astype(np.int8)
    return code.astype(np.int8), nfl.sum(axis=1), wt


def build_categories():
    """Per Pauli string: category id (-1 = identity / odd fermion parity), fermionic locality kf (number of lattice sites the fermionic
    operator acts on, JW-string sites NOT counted; 0 = identity / odd parity), Pauli-string weight wt (JW frame), and the label list.
    Vectorised, in chunks; identical to calling op_label on every string."""
    N = 4 ** NQ
    kf = np.zeros(N, np.int8)
    wt = np.zeros(N, np.int8)
    keys = np.full(N, -1, np.int32)
    labels_of_key = {}
    CH = 1 << 21
    for s0 in range(0, N, CH):
        s1 = min(N, s0 + CH)
        code, nfl_tot, w = _chunk_codes(s0, s1)
        k = (code > 0).sum(axis=1).astype(np.int8)
        valid = (nfl_tot % 2 == 0) & (k > 0)
        cs = -np.sort(-code, axis=1).astype(np.int32)                       # roles of the sites in descending order
        key = (cs * (9 ** np.arange(N_SITES))).sum(axis=1).astype(np.int32)
        wt[s0:s1] = w
        kf[s0:s1] = np.where(valid, k, 0)
        keys[s0:s1] = np.where(valid, key, -1)
        for kv in np.unique(key[valid]):
            if int(kv) not in labels_of_key:
                roles, x = [], int(kv)
                for _ in range(N_SITES):
                    c = x % 9
                    x //= 9
                    if c > 0:
                        roles.append((c // 6, (c % 6) // 3, c % 3))
                labels_of_key[int(kv)] = label_from_roles(roles)
    uk = np.array(sorted(labels_of_key), dtype=np.int32)
    labels = [labels_of_key[int(x)][0] for x in uk]
    cat = np.full(N, -1, np.int16)
    ok = keys >= 0
    cat[ok] = np.searchsorted(uk, keys[ok]).astype(np.int16)
    return labels, cat, kf, wt


def newton_coeffs(G):
    """Newton divided differences of p on the nodes 0..G with p(0) = 0, p(k) = 1/k (exact rationals, returned as floats)."""
    fs = [Fraction(0)] + [Fraction(1, k) for k in range(1, G + 1)]
    c, tab = [fs[0]], fs[:]
    for n in range(1, G + 1):
        tab = [(tab[i + 1] - tab[i]) / n for i in range(len(tab) - 1)]
        c.append(tab[0])
    return [float(x) for x in c]


class Ctx:
    """Locality structure and the compressed charge-block representation.
    A matrix commuting with (N_up, N_dn) is stored as a vector of length d = sum of (block size)^2 (blocks of equal size contiguous so
    that one batched eigh handles them); the 6 site-erase maps E_s are sparse d x d matrices; W^-1 = p(W) is applied with them."""

    def __init__(self, cache_dir=None):
        self.G = N_SITES
        self.sec = charge_sectors()
        self._build_layout()
        self.E = [self._site_erase(g) for g in range(self.G)]
        S = self.E[0].copy()
        for g in range(1, self.G):
            S = S + self.E[g]
        self.S = S.tocsr()
        self.newton = newton_coeffs(self.G)
        self.tab = _build_tables()
        self.hop, self.hint = build_hamiltonian_parts()

    # ---- layout ----
    def _build_layout(self):
        by = {}
        for key, idx in sorted(self.sec.items()):
            by.setdefault(len(idx), []).append(idx)
        self.groups = []                                   # (block size m, offset in the vector, number of blocks)
        ri, ci, off, b = [], [], 0, 0
        self.sec_id = np.zeros(DIM, np.int64)
        self.loc = np.zeros(DIM, np.int64)
        boff, bm = [], []
        for m in sorted(by):
            self.groups.append((m, off, len(by[m])))
            for idx in by[m]:
                ri.append(np.repeat(idx, m)); ci.append(np.tile(idx, m))
                self.sec_id[idx] = b; self.loc[idx] = np.arange(m)
                boff.append(off); bm.append(m)
                off += m * m; b += 1
        self.ri, self.ci = np.concatenate(ri).astype(np.int64), np.concatenate(ci).astype(np.int64)
        self.d = off
        self.blk_off, self.blk_m = np.array(boff, np.int64), np.array(bm, np.int64)

    def comp(self, i, j):
        """Position in the compressed vector of the matrix element (i, j) (same charge sector)."""
        b = self.sec_id[i]
        assert np.all(b == self.sec_id[j])
        return self.blk_off[b] + self.loc[i] * self.blk_m[b] + self.loc[j]

    def _site_erase(self, g):
        """E_g X = (1_g/4) (x) Tr_g X as a sparse matrix on the compressed space: matrix unit |i><j| with equal states s of site g goes to
        (1/4) sum_t |t,r_i><t,r_j|."""
        sh = NQ - 2 - 2 * g
        sr, sc = (self.ri >> sh) & 3, (self.ci >> sh) & 3
        src = np.flatnonzero(sr == sc)
        mask = np.int64(~(3 << sh))
        rr, cc = self.ri[src] & mask, self.ci[src] & mask
        uk, inv = np.unique(rr * DIM + cc, return_inverse=True)
        ur, uc = uk // DIM, uk % DIM
        tgt = np.empty((len(uk), 4), np.int64)
        for t in range(4):
            tgt[:, t] = self.comp(ur | (t << sh), uc | (t << sh))
        rows = tgt[inv.ravel()].ravel()
        cols = np.repeat(src, 4)
        return sp.csr_matrix((np.full(len(rows), 0.25), (rows, cols)), shape=(self.d, self.d))

    # ---- operations on compressed vectors ----
    def erase(self, v, g):
        return self.E[g] @ v

    def winv(self, R):
        """W = sum_g (1 - E_g) = G - S has the eigenvalues 0..G (number of active sites); W^-1 on the complement of the identity is the
        polynomial p(W), p(0) = 0, p(k) = 1/k (Newton form, Horner)."""
        c, G = self.newton, self.G
        t = c[G] * R
        for n in range(G - 1, -1, -1):
            t = c[n] * R + (G - n) * t - self.S @ t
        return t

    def clip(self, v, radius=0.5):
        """Eigenvalue clip to [-radius, radius] block by block (charge sectors)."""
        out = np.empty_like(v)
        for m, off, nb in self.groups:
            B = v[off:off + nb * m * m].reshape(nb, m, m)
            B = 0.5 * (B + B.transpose(0, 2, 1))
            w, U = np.linalg.eigh(B)
            out[off:off + nb * m * m] = ((U * np.clip(w, -radius, radius)[:, None, :]) @ U.transpose(0, 2, 1)).reshape(-1)
        return out

    def opnorm(self, v):
        nrm = 0.0
        for m, off, nb in self.groups:
            B = v[off:off + nb * m * m].reshape(nb, m, m)
            nrm = max(nrm, float(np.abs(np.linalg.eigvalsh(0.5 * (B + B.transpose(0, 2, 1)))).max()))
        return nrm

    def compress(self, X):
        return np.asarray(X)[self.ri, self.ci]

    def dense(self, v):
        X = np.zeros((DIM, DIM))
        X[self.ri, self.ci] = v
        return X


def ground_states(ctx, us):
    """Lowest state of the half-filled sector N_up = N_dn = N_sites/2 and the gap to the next state of that sector."""
    half = N_SITES // 2
    idx = ctx.sec[half * (N_SITES + 1) + half]
    Hh = ctx.hop[idx][:, idx].toarray()
    Hi = ctx.hint[idx][:, idx].toarray()
    phis, energies, gaps = [], [], []
    for U in us:
        w, V = np.linalg.eigh(Hh + U * Hi)
        phi = np.zeros(DIM); phi[idx] = V[:, 0]
        phis.append(phi); energies.append(w[0]); gaps.append(w[1] - w[0])
    return np.array(phis), np.array(energies), np.array(gaps)


# =========================================================================
# PART 2 -- QW1 DUAL, CONSENSUS ADMM (compressed charge blocks, symmetry-blocked eigenvalue clips)
# =========================================================================
_STOP = {"deadline": None}          # set by the driver (--hours): wall-clock time after which workers save their state and stop


def _pool_map(ex, fn, items):
    return list(ex.map(fn, items)) if ex is not None else [fn(x) for x in items]


def solve_qw1_admm(ctx, Cb, c_scale, rho=ADMM_RHO_DEFAULT, alpha=ADMM_ALPHA_DEFAULT, max_iter=MAX_ITER_DEFAULT, tol_q=TOL_Q_DEFAULT,
                   tol_h=TOL_H_DEFAULT, ladder=LADDER, label="", progress_every=None, state_path=None, ckpt_minutes=CKPT_MINUTES_DEFAULT,
                   g_threads=1, timing=None):
    """max Tr[H Delta-rho] s.t. ||H||_L <= 1 by consensus ADMM:  z_g in {eig in [-1/2, 1/2]},  Lx_g = H - E_g H + E_g(z_g - u_g),
    H-update  W H = Cb/rho + sum_g (Y_g - E_g Y_g)  (W = Pauli weight).  H is returned rescaled to be exactly feasible.
    Identical iteration to the 2x2 script; all matrices are the compressed charge-block vectors (Cb, H: length ctx.d; z, u: (G, ctx.d))."""
    G = ctx.G
    win = max(1, int(round(STOP_WINDOW_ITERS / STOP_CHECK_EVERY)))
    ex = ThreadPoolExecutor(max_workers=min(g_threads, G)) if g_threads > 1 else None
    z = np.zeros((G, ctx.d)); u = np.zeros((G, ctx.d))
    q_hist, H_hist, reached = [], deque(maxlen=win + 1), {}
    q_rel = h_rel = np.nan
    converged = False
    start, elapsed0, it0 = 0, 0.0, 0
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path, "rb") as fh:
                st = pickle.load(fh)
            z, u, q_hist, reached = st["z"], st["u"], st["q_hist"], st["reached"]
            H_hist = deque(st["H_hist"], maxlen=win + 1)
            q_rel, h_rel, elapsed0, start = st["q_rel"], st["h_rel"], st["elapsed"], st["it"]
            print(f"    {label}resumed from iteration {start}", flush=True)
        except Exception as e:
            print(f"    {label}state file unreadable ({e}); starting from zero", flush=True)
    t0 = time.time()
    t_ck = time.time()
    tm = timing if timing is not None else {}
    it = start - 1
    Ez = None
    stopped = False
    for it in range(start, max_iter):
        ta = time.time()
        Y = z - u
        Ez = np.stack([ctx.erase(Y[g], g) for g in range(G)])
        R = Cb / rho + (Y - Ez).sum(axis=0)
        H = ctx.winv(R)
        Lx = np.empty_like(z)
        for g in range(G):
            Lx[g] = H - ctx.erase(H, g) + Ez[g]
        tb = time.time()
        check = (it + 1) % STOP_CHECK_EVERY == 0
        Mh = alpha * Lx + (1.0 - alpha) * z
        nrm = 0.0
        zn = np.empty_like(z)
        res = _pool_map(ex, lambda g: ctx.clip(Mh[g] + u[g]), range(G))
        for g in range(G):
            zn[g] = res[g]
        tc = time.time()
        if check:
            nrm = max(_pool_map(ex, lambda g: ctx.opnorm(Lx[g]), range(G)))
        u += Mh - zn
        z = zn
        if check:
            q_k = float(np.sum(Cb * H)) / max(1.0, 2.0 * nrm)
            if not np.isfinite(q_k):
                break
            q_hist.append(q_k); H_hist.append(H.copy())
            if len(q_hist) > win:
                q_rel = abs(q_k - q_hist[-1 - win]) / max(abs(q_k), 1e-30)
                h_rel = float(np.linalg.norm(H - H_hist[0]) / (np.linalg.norm(H) + 1e-30))
                if it + 1 >= STOP_MIN_ITERS:
                    for lv in ladder:
                        if lv not in reached and q_rel < lv[0] and h_rel < lv[1]:
                            reached[lv] = it + 1
                    converged = q_rel < tol_q and h_rel < tol_h
        td = time.time()
        tm["sparse"] = tm.get("sparse", 0.0) + (tb - ta); tm["clip"] = tm.get("clip", 0.0) + (tc - tb); tm["rest"] = tm.get("rest", 0.0) + (td - tc)
        if progress_every and (it + 1) % progress_every == 0:
            print(f"    {label}iter {it+1}  dq={q_rel:.1e}  dH={h_rel:.1e}  {elapsed0 + time.time()-t0:.0f}s", flush=True)
        if converged:
            break
        out_of_time = _STOP["deadline"] is not None and time.time() > _STOP["deadline"]
        if state_path and ((check and (time.time() - t_ck) >= 60.0 * ckpt_minutes) or out_of_time):
            _save_state(state_path, dict(z=z, u=u, q_hist=q_hist, reached=reached, H_hist=list(H_hist), q_rel=q_rel, h_rel=h_rel,
                                         elapsed=elapsed0 + time.time() - t0, it=it + 1))
            t_ck = time.time()
        if out_of_time:
            stopped = True
            break
    if ex is not None:
        ex.shutdown()
    if stopped:
        return dict(stopped=True, n_iter=it + 1)
    nit = it + 1
    nrm_f = max(ctx.opnorm(H - ctx.erase(H, g) + Ez[g]) for g in range(G))
    H_feas = H / max(1.0, 2.0 * nrm_f)
    wall = elapsed0 + time.time() - t0
    return dict(H_star=H_feas, qw1=c_scale * float(np.sum(Cb * H_feas)), n_iter=nit, converged=bool(converged), q_rel=q_rel, h_rel=h_rel,
                reached=reached, wall=wall, ms_per_iter=1e3 * wall / nit, feas_scale=2.0 * nrm_f, stopped=False)


def _save_state(path, obj):
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(obj, fh, protocol=4)
    os.replace(path + ".tmp", path)


# =========================================================================
# PART 3 -- PAULI-BASIS DIAGNOSTICS OF A*  (locality k, flip content f)
# =========================================================================
def pauli_label(flat_index):
    idx = np.unravel_index(flat_index, (4,) * NQ)
    return "".join(PLET[i] for i in idx)


# ---- physical sectors (figures) and the streamed diagnostics --------------------------------------------------------------------
SECTOR_LABELS = [r"$n$ (density)", r"$D$ (double occ.)", r"$c^\dagger c$ (hop)", r"$c^\dagger c\,(n,D)$ (dressed hop)",
                 r"$c^\dagger c^\dagger cc$ (2-body)", r"$c^\dagger c^\dagger cc\,(n,D)$ (dressed 2-body)"]
SECTOR_NAMES = ["density", "double_occupancy", "hop", "dressed_hop", "two_body", "dressed_two_body"]

# Site codes of a fine class: (flips on the site, density qubits on the site) -> digit of the class key (base 9, multiplicity <= 8 sites)
#   code 1: one flip, 2: two flips, 3: n, 4: one flip + n, 6: D   ->  digits 0..4
_ROLE_OF_DIGIT = [(0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (1, 0, 0)]        # (D, n, flips) of the digit's site code (as in op_label)
_KC = np.zeros((3, 3), np.int32)
for (_fl, _ne), _dg in {(0, 1): 2, (0, 2): 4, (1, 0): 0, (1, 1): 3, (2, 0): 1}.items():
    _KC[_fl, _ne] = 9 ** _dg
_POP2 = np.array([0, 1, 1, 2], np.int64)
_NKEY = 9 ** 5


def _build_tables():
    """Popcount / bit-spread / sign tables for the streamed Pauli diagnostics and the class-key -> (k, sector) tables."""
    assert N_SITES <= 8, "class keys use base-9 digits: at most 8 lattice sites"
    z = np.arange(DIM, dtype=np.int64)
    pc = np.zeros(DIM, np.int64)
    sp_ = np.zeros(DIM, np.int64)
    for p in range(NQ):
        bit = (z >> p) & 1
        pc += bit
        sp_ |= bit << (2 * p)
    sgn = np.array([0.0 if n % 2 else (1.0 if n % 4 == 0 else -1.0) for n in range(NQ + 1)])      # Re i^nY
    kk = np.arange(_NKEY)
    d = np.stack([(kk // 9 ** i) % 9 for i in range(5)], axis=1)                                   # site-code counts of the key
    ks = d.sum(1)
    f = d[:, 0] + 2 * d[:, 1] + d[:, 3]                                                              # number of fermion operators
    dens = (d[:, 2] + d[:, 3] + d[:, 4]) > 0
    has_d = d[:, 4] > 0
    good = (ks >= 1) & (ks <= N_SITES) & (f % 2 == 0)
    sv = np.where(f == 0, np.where(has_d, 1, 0), np.where(f == 2, np.where(dens, 3, 2), np.where(dens, 5, 4)))
    return dict(pc=pc, sp=sp_, sgn=sgn, k=np.where(good, ks, 0).astype(np.int64), sec=np.where(good, sv, -1).astype(np.int64))


def key_label(key):
    """Fine class label of a class key (same label as op_label / label_from_roles)."""
    roles = []
    for i, r in enumerate(_ROLE_OF_DIGIT):
        roles += [r] * ((int(key) // 9 ** i) % 9)
    return label_from_roles(sorted(roles, reverse=True))[0]


def class_counts():
    """Number of Pauli strings in every fine class {(k, label): n}, over all 4^NQ strings (identity and odd fermion parity excluded):
    DP over the sites; per site (flips, density qubits) options with their multiplicity (which qubit flips / is a density factor);
    the 2^f from X versus Y on the flipped qubits is added at the end."""
    opts = [(0, 1), (9 ** 2, 2), (9 ** 4, 1), (9 ** 0, 2), (9 ** 3, 2), (9 ** 1, 1)]
    dp = {0: 1}
    for _ in range(N_SITES):
        nd = {}
        for key, c in dp.items():
            for inc, w in opts:
                nd[key + inc] = nd.get(key + inc, 0) + c * w
        dp = nd
    out = {}
    for key, c in dp.items():
        dg = [(key // 9 ** i) % 9 for i in range(5)]
        f = dg[0] + 2 * dg[1] + dg[3]
        if key == 0 or f % 2:
            continue
        out[(sum(dg), key_label(key))] = c * 2 ** f
    return out


def _wht(V):
    """Fast Walsh-Hadamard transform along the last axis (length 2^NQ):  W[z] = sum_j (-1)^(z.j) V[j]."""
    n = V.shape[-1]
    lead = V.shape[:-1]
    h = 1
    while h < n:
        V = V.reshape(-1, n // (2 * h), 2, h)
        V = np.stack((V[:, :, 0, :] + V[:, :, 1, :], V[:, :, 0, :] - V[:, :, 1, :]), axis=2)
        h *= 2
    return V.reshape(lead + (n,))


def pauli_diagnostics(ctx, Av, phi_a, phi_b, qw1):
    """Streamed Pauli-basis diagnostics of A* (compressed vector Av) and Delta-rho = |phi_b><phi_b| - |phi_a><phi_a|.
    Pauli string (x, z): flips on the qubits of the bit mask x, phases on z;  P = i^nY X^x Z^z,  nY = |x & z|,
        c_(x,z) = Re[i^nY] * sum_j (-1)^(z.j) M[j, j^x] / 2^(NQ/2)           (M = A* or Delta-rho),
    i.e. one Walsh-Hadamard transform of the x-th diagonal.  Only x with an even number of up and of down flips can couple states of the
    same charge sector.  The fine class of the string follows from (x, z): per qubit a flip (x), otherwise an extra Z (density factor)
    iff z xor (parity of the flips before the qubit) is set; the class key is the multiset of site codes (flips, density qubits).
    Returns the same quantities as the former dense routine (w_k, JW-frame w, Delta-rho and W1 shares, fine classes) plus the sectors."""
    T = ctx.tab
    K = ctx.G
    scale = 2.0 ** (-NQ / 2.0)
    z = np.arange(DIM, dtype=np.int64)
    up_mask = sum(1 << (NQ - 1 - 2 * s) for s in range(N_SITES))
    dn_mask = sum(1 << (NQ - 2 - 2 * s) for s in range(N_SITES))
    xs_all = z[((T["pc"][z & up_mask] % 2) == 0) & ((T["pc"][z & dn_mask] % 2) == 0)]
    B = max(1, min(len(xs_all), (1 << 21) // DIM))
    sh = [NQ - 2 - 2 * s for s in range(N_SITES)]
    sec_id, loc = ctx.sec_id, ctx.loc
    base = ctx.blk_off[sec_id] + loc * ctx.blk_m[sec_id]
    sw, sd, sq = np.zeros(_NKEY), np.zeros(_NKEY), np.zeros(_NKEY)
    wjw = np.zeros(K + 1)
    ibuf, vbuf, nbuf = [], [], 0
    keep = EXCEL_MAX_STRINGS

    def _trim():
        nonlocal ibuf, vbuf, nbuf
        idx, val = np.concatenate(ibuf), np.concatenate(vbuf)
        if len(idx) > keep:
            sel = np.argpartition(-np.abs(val), keep)[:keep]
            idx, val = idx[sel], val[sel]
        ibuf, vbuf, nbuf = [idx], [val], len(idx)

    for b0 in range(0, len(xs_all), B):
        xs = xs_all[b0:b0 + B]
        zx = z[None, :] ^ xs[:, None]                                         # j ^ x
        ok = sec_id[zx] == sec_id[None, :]
        pos = np.where(ok, base[None, :] + loc[zx], 0)
        v = np.where(ok, Av[pos], 0.0)
        dv = phi_b[None, :] * phi_b[zx] - phi_a[None, :] * phi_a[zx]
        W = _wht(np.concatenate([v, dv])) * scale
        sg = T["sgn"][T["pc"][xs[:, None] & z[None, :]]]
        CA, CD = W[:len(xs)] * sg, W[len(xs):] * sg
        P = xs.copy()
        for k_ in (1, 2, 4, 8):
            P ^= P >> k_                                                       # parity of the flips on qubits up to and including this one
        ext = ((~xs) & (DIM - 1))[:, None] & (z[None, :] ^ P[:, None])        # extra-Z (density) qubits
        key = np.zeros((len(xs), DIM), np.int32)
        for s_ in range(N_SITES):
            key += _KC[_POP2[(xs >> sh[s_]) & 3][:, None], _POP2[(ext >> sh[s_]) & 3]]
        CA = np.where(key > 0, CA, 0.0)                                        # identity (key 0) is excluded from A*
        kf, a2, d2, ad = key.ravel(), (CA * CA).ravel(), (CD * CD).ravel(), (CA * CD).ravel()
        sw += np.bincount(kf, weights=a2, minlength=_NKEY)
        sd += np.bincount(kf, weights=d2, minlength=_NKEY)
        sq += np.bincount(kf, weights=ad, minlength=_NKEY)
        xz = xs[:, None] | z[None, :]
        act = np.zeros(xz.shape, np.int8)
        for s_ in range(N_SITES):
            act += ((xz >> sh[s_]) & 3) != 0
        wjw += np.bincount(act.ravel(), weights=a2, minlength=K + 1)
        m = np.flatnonzero(np.abs(CA).ravel() > PAULI_COEF_KEEP)
        if m.size:
            xb, zb = xs[m // DIM], z[m % DIM]
            ibuf.append((T["sp"][zb] << 1) | T["sp"][xb ^ zb])
            vbuf.append(CA.ravel()[m])
            nbuf += m.size
            if nbuf > 4 * keep:
                _trim()
    a_tot, d_tot = sw.sum(), sd.sum()
    kT, sT = T["k"], T["sec"]
    w_k = np.bincount(kT, weights=sw, minlength=K + 1)[1:K + 1] / a_tot
    rw_k = np.bincount(kT, weights=sd, minlength=K + 1)[1:K + 1] / d_tot
    q_k = np.bincount(kT, weights=sq, minlength=K + 1)[1:K + 1] / qw1
    w_jw = wjw[1:K + 1] / a_tot
    cats, sec = {}, {}
    for key in np.flatnonzero((sw / a_tot > 1e-12) | (np.abs(sq / qw1) > 1e-12)):
        k = int(kT[key])
        if k < 1:
            continue
        w, q = float(sw[key] / a_tot), float(sq[key] / qw1)
        cats[(k, key_label(key))] = (w, q)
        a, b = sec.get((k, int(sT[key])), (0.0, 0.0))
        sec[(k, int(sT[key]))] = (a + w, b + q)
    if ibuf:
        _trim()
        idx, val = ibuf[0], vbuf[0]
        o = np.argsort(idx)
        idx, val = idx[o], val[o]
    else:
        idx, val = np.zeros(0, np.int64), np.zeros(0)
    return dict(w_k=w_k, w_jw=w_jw, rw_k=rw_k, q_k=q_k, cats=cats, sec=sec, coef_idx=idx, coef_val=val,
                wsum=float(w_k.sum()), qsum=float(q_k.sum()), a_tot=float(a_tot))


def _dense_reference(ctx, A, Dr, qw1, tabs):
    """Former dense routine (4^NQ Pauli transform + class tables) -- used only by --check to verify pauli_diagnostics (NQ <= 12)."""
    labels, catid, kf, wt = tabs
    K = ctx.G
    cA = to_pauli(A)
    assert np.abs(cA.imag).max() < 1e-9 * max(np.abs(cA.real).max(), 1e-30), "A* has odd-Y components"
    cA = np.ascontiguousarray(cA.real).ravel()
    cD = np.ascontiguousarray(to_pauli(Dr).real).ravel()
    cA[0] = 0.0
    a2, d2, ad = cA ** 2, cD ** 2, cA * cD
    a_tot, d_tot = a2.sum(), d2.sum()
    kf = kf.astype(np.int64)
    w_jw = np.bincount(wt, weights=a2, minlength=K + 1)[1:K + 1] / a_tot
    w_k = np.bincount(kf, weights=a2, minlength=K + 1)[1:K + 1] / a_tot
    rw_k = np.bincount(kf, weights=d2, minlength=K + 1)[1:K + 1] / d_tot
    q_k = np.bincount(kf, weights=ad, minlength=K + 1)[1:K + 1] / qw1
    nc = len(labels)
    sel = catid >= 0
    comb = kf[sel] * nc + catid[sel].astype(np.int64)
    sw = np.bincount(comb, weights=a2[sel], minlength=(K + 1) * nc)
    sq = np.bincount(comb, weights=ad[sel], minlength=(K + 1) * nc)
    cnt = np.bincount(comb, minlength=(K + 1) * nc)
    cats = {}
    for key in np.flatnonzero(cnt):
        k, cid = divmod(int(key), nc)
        if k < 1:
            continue
        w, q = sw[key] / a_tot, sq[key] / qw1
        if w > 1e-12 or abs(q) > 1e-12:
            cats[(k, labels[cid])] = (float(w), float(q), int(cnt[key]))
    big = np.flatnonzero(np.abs(cA) > PAULI_COEF_KEEP)
    if len(big) > EXCEL_MAX_STRINGS:
        big = big[np.argpartition(-np.abs(cA[big]), EXCEL_MAX_STRINGS)[:EXCEL_MAX_STRINGS]]
        big.sort()
    return dict(w_k=w_k, w_jw=w_jw, rw_k=rw_k, q_k=q_k, cats=cats, coef_idx=big, coef_val=cA[big])


_CTX = {}


def _init_worker(lock=None, cache_dir=None):
    _CTX["ctx"] = Ctx(cache_dir)
    _CTX["lock"] = lock


def _get_ctx():
    return _CTX["ctx"]


def pair_cb(ctx, phi_a, phi_b):
    """Compressed Delta-rho / ||Delta-rho||_F and the norm (Delta-rho = |phi_b><phi_b| - |phi_a><phi_a|, supported in one charge block)."""
    dr = phi_b[ctx.ri] * phi_b[ctx.ci] - phi_a[ctx.ri] * phi_a[ctx.ci]
    c_scale = float(np.sqrt(np.sum(dr * dr)))
    return dr / c_scale, c_scale


def solve_pair(task):
    k, ua, ub, phi_a, phi_b, opts, ckpt = task
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            return pickle.load(fh)
    if _STOP["deadline"] is not None and time.time() > _STOP["deadline"]:
        return None                                  # out of time before this pair was started
    ctx = _get_ctx()
    Cb, c_scale = pair_cb(ctx, phi_a, phi_b)
    lab = f"[pair {k+1}  U={0.5*(ua+ub):.4g}] "
    res = solve_qw1_admm(ctx, Cb, c_scale, label=lab, state_path=ckpt + ".state", **opts)
    if res.get("stopped"):
        print(f"  {lab}time limit: state saved at iteration {res['n_iter']}", flush=True)
        return None
    t1 = time.time()
    dg = pauli_diagnostics(ctx, res["H_star"], phi_a, phi_b, res["qw1"])          # streamed: no dense matrix, no 4^N array
    print(f"  {lab}W1={res['qw1']:.6f}  {res['n_iter']} it  {res['wall']:.0f}s ({res['ms_per_iter']:.0f} ms/it)  "
          f"[{'converged' if res['converged'] else 'CAP HIT'}]", flush=True)
    dg["ex"] = exchange_exact(ctx, res["H_star"], phi_a, phi_b, res["qw1"], dg["a_tot"])        # spin exchange / pair hop of A* (exact)
    out = dict(k=k, ci=k, **{kk: v for kk, v in res.items() if kk not in ("H_star", "stopped")}, **dg, t_diag=time.time() - t1)
    with open(ckpt + ".tmp", "wb") as fh:
        pickle.dump(out, fh)
    os.replace(ckpt + ".tmp", ckpt)
    if os.path.exists(ckpt + ".state"):
        os.remove(ckpt + ".state")
    return out


# =========================================================================
# PART 4 -- PLOTS (mechanics of QW1_Astar_Heisenberg_2x6.py; single U/t sweep)
# =========================================================================
def draw(ax, x, y, series=0, label=None, ms=3.4, nmark=25):
    x = np.asarray(x)
    c = SERIES_COLORS[series % len(SERIES_COLORS)]
    step = max(1, len(x) // nmark)
    ax.plot(x, y, ls="-", lw=1.3, color=c, marker=SERIES_MARKERS[series % len(SERIES_MARKERS)], ms=ms, mfc=c, mec=c, mew=0.9,
            markevery=(0, step), label=label, zorder=3)


def _sci_y(ax, lim=(0, 0)):
    ax.ticklabel_format(axis="y", style="sci", scilimits=lim, useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(9.5)


def headroom(ax, rows):
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "linear":
        f = min(0.08 * rows + 0.03, 0.6)
        ax.set_ylim(lo, lo + (hi - lo) / (1.0 - f))
    else:
        ax.set_ylim(lo, hi * 10 ** (0.35 * rows + 0.15))


def legend_inside(ax, ncol=2, loc="upper left", rows=None, fs=None):
    h, l = ax.get_legend_handles_labels()
    if h:
        headroom(ax, rows if rows is not None else int(np.ceil(len(h) / ncol)))
        kw = dict(fontsize=fs) if fs else {}
        ax.add_artist(ax.legend(h, l, loc=loc, ncol=ncol, handlelength=1.4, columnspacing=0.7, labelspacing=0.15,
                                borderaxespad=0.3, handletextpad=0.4, **kw))


def shade_trimmed(ax, R):
    if R["trim_edge"]:
        ax.axvspan(R["us"][0] - 0.5, R["trim_edge"], color="0.5", alpha=0.07, lw=0, zorder=0)


def split_groups(mags, max_per=None):
    """Indices 0..n-1 ordered by descending magnitude and cut into balanced consecutive groups of at most max_per."""
    max_per = max_per or SPLIT_MAX_LEGEND
    n = len(mags)
    p = max(1, int(np.ceil(n / max_per)))
    order = [int(i) for i in np.argsort(-np.asarray(mags, float), kind="stable")]
    sizes = [n // p + (1 if i < n % p else 0) for i in range(p)]
    out, a = [], 0
    for z in sizes:
        out.append(sorted(order[a:a + z]))
        a += z
    return out


def _y_nonneg(axes, curves, allow_sym=True):
    cmax = np.array([np.nanmax(np.abs(y)) for y in curves])
    ymax = float(cmax.max())
    use_sym = allow_sym and ymax / max(float(cmax.min()), 1e-300) > PERK_SYMLOG_RATIO
    for ax in axes:
        if use_sym:
            lin = max(ymax * 1e-3, float(cmax.min()) * 0.5)
            ax.set_yscale("symlog", linthresh=lin, linscale=0.4)
            ax.set_ylim(0.0, ymax * 1.6)
        else:
            ax.set_ylim(0.0, ymax * 1.08)
            _sci_y(ax, (-1, 2))
    return use_sym


def _y_signed(axes, curves, rows):
    ys = [np.asarray(y, float) for y in curves]
    allg = np.concatenate([np.abs(y) for y in ys])
    gmax = float(allg.max())
    gnz = allg[allg > 1e-3 * gmax]
    if gmax <= 0 or not gmax / max(float(np.percentile(gnz, 20)), 1e-30) > 30.0:
        for ax in axes:
            _sci_y(ax)
            headroom(ax, rows)
        return False
    lt = max(gmax * 2e-3, 1e-12)
    gmin = float(min(y.min() for y in ys))
    lo = gmin * 2.0 if gmin < -3 * lt else -lt
    dec = [d for d in range(-12, 3) if 3 * lt <= 10.0 ** d <= gmax * 3]
    ticks = sorted([10.0 ** d for d in dec] + [0.0] + ([-10.0 ** d for d in dec if -10.0 ** d > lo] if gmin < -3 * lt else []))
    for ax in axes:
        ax.set_yscale("symlog", linthresh=lt, linscale=0.6)
        ax.set_ylim(lo, gmax * 10 ** (0.35 * rows + 0.15))
        ax.set_yticks(ticks)
        ax.set_yticklabels([("0" if t == 0 else rf"${'-' if t < 0 else ''}10^{{{int(round(np.log10(abs(t))))}}}$") for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
    return True


def plot_panels(R, items, stem, title, ylabel, ykind="w", symlog=True):
    """items: dict(label, series [colour/marker index], y).  More than SPLIT_MAX_LEGEND curve types -> adjacent panels grouped by
    magnitude (balanced); one common centred title and one y label; every panel with its own y scale."""
    configure_plot_style()
    mags = [float(np.nanmax(np.abs(it["y"]))) for it in items]
    groups = split_groups(mags)
    n = len(groups)
    with plt.rc_context(PLOT_RC):
        ncols = min(n, MAX_COLS); nrows = int(np.ceil(n / MAX_COLS))
        fig, axes = plt.subplots(nrows, ncols, figsize=(COMPACT_W if n == 1 else ncols * PANEL_W + 0.5, COMPACT_H * nrows),
                                 sharey=(SPLIT_SHARE_Y and n > 1), constrained_layout=True, squeeze=False)
        axes = list(axes.ravel())
        for ax in axes[n:]:
            ax.set_visible(False)
        axes = axes[:n]
        for ax, g in zip(axes, groups):
            for ii in g:
                it = items[ii]
                draw(ax, R["mid"], it["y"], series=it["series"], label=it["label"], nmark=PERK_NMARK, ms=3.2)
            shade_trimmed(ax, R)
            ax.set_xlim(R["us"][0] - 0.25, R["us"][-1] + 0.25)
            if ykind == "g":
                ax.axhline(0, color="0.5", lw=0.6, zorder=1)
            ax.set_xlabel(r"$U/t$")
        rows_of = lambda g: len(g) if max(len(items[i]["label"]) for i in g) > 30 else int(np.ceil(len(g) / 2))
        scopes = [(axes, list(range(len(items))))] if (SPLIT_SHARE_Y and n > 1) else [([ax], g) for ax, g in zip(axes, groups)]
        for axs, g in scopes:
            sets = [items[i]["y"] for i in g]
            if ykind == "w":
                _y_nonneg(axs, sets, symlog)
            else:
                _y_signed(axs, sets, max(rows_of(gg) for gg in groups) if len(axs) > 1 else rows_of(g))
        for i_ax, ax in enumerate(axes):
            if i_ax % ncols == 0:
                ax.set_ylabel(ylabel)
        if n == 1:
            axes[0].set_title(title, pad=3)
        else:
            fig.suptitle(title, fontsize=10.5)
        shared = SPLIT_SHARE_Y and n > 1
        lim0 = axes[0].get_ylim()
        for ax, g in zip(axes, groups):
            h, l = ax.get_legend_handles_labels()
            ncl = 1 if max(len(t) for t in l) > 30 else 2
            if ykind == "w":
                legend_inside(ax, ncol=ncl, fs=(8.8 if ncl == 1 else None))
                if shared:
                    axes[0].set_ylim(*lim0)
            elif h:
                ax.add_artist(ax.legend(h, l, loc="upper left", ncol=ncl, handlelength=1.4, columnspacing=0.7,
                                        labelspacing=0.15, borderaxespad=0.3, handletextpad=0.4, fontsize=(8.8 if ncl == 1 else 9.5)))
        if shared and ykind == "w":
            headroom(axes[0], max(rows_of(g) for g in groups))
        _savefig(fig, stem)
    return n




def cat_k(c):
    return c[0]


def cat_label(c):
    return c[1]


def plot_qw1_chi(R):
    configure_plot_style()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(2 * 3.5 + 0.5, COMPACT_H), constrained_layout=True)
    draw(a0, R["mid"], R["qw1"]); draw(a1, R["mid"], R["chi"])
    for ax, yl in ((a0, r"$W_1$"), (a1, r"$\chi$")):
        shade_trimmed(ax, R)
        ax.set_xlim(R["us"][0] - 0.25, R["us"][-1] + 0.25)
        ax.set_xlabel(r"$U/t$"); ax.set_ylabel(yl)
        _sci_y(ax, (-1, 2))
    fig.suptitle(rf"{LATS()} $W_1$ and $\chi$", fontsize=10.5)
    _savefig(fig, "fig1_qw1_chi")


def plot_all(R):
    """Figures.  Curves whose maximum never exceeds PLOT_MIN (1e-6) are not drawn (they stay in the Excel file)."""
    N = R["K"]
    plot_qw1_chi(R)
    # ---- fig5: locality k
    items, curves, labels, ks = [], {}, {}, []
    for k in range(1, N + 1):
        y = R["w_k"][:, k - 1]
        if not np.nanmax(np.abs(y)) > PLOT_MIN:
            continue
        ks.append(k); curves[k] = y; labels[k] = rf"$k={k}$"
        items.append(dict(label=labels[k], series=k - 1, y=y))
    plot_panels(R, items, "fig5_locality_all", rf"{LATS()} locality", r"$w_k$", "w", symlog=False)     # no zoom inset here
    # ---- fig5b: physical sectors at each k (fine classes stay in the Excel file)
    for k in range(1, N + 1):
        act = [c for c in R["sec_keys"] if c[0] == k and np.nanmax(np.abs(R["sec_w"][c])) > PLOT_MIN]
        if act:
            cur = {c: R["sec_w"][c] for c in act}
            sidx = {c: c[1] for c in act}
            its = [dict(label=SECTOR_LABELS[c[1]], series=c[1], y=R["sec_w"][c]) for c in act]
            plot_panels(R, its, f"fig5b_locality_k{k}", rf"{LATS()} $k={k}$", r"$w_k$", "w")
    tot = np.nansum(R["w_k"], axis=1)
    print(f"[locality] sum_k w_k in [{np.nanmin(tot):.8f}, {np.nanmax(tot):.8f}] (should be 1)")
    # ---- fig6: locality-resolved Delta-rho and W1 shares, side by side
    configure_plot_style()
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(2 * COMPACT_W + 0.4, COMPACT_H), constrained_layout=True)
    for k in range(1, N + 1):
        rws, qcs = R["rw_k"][:, k - 1], R["q_k"][:, k - 1]
        if np.nanmax(np.abs(rws)) > PLOT_MIN:
            draw(axl, R["mid"], rws, series=k - 1, label=rf"$k={k}$", ms=3.0)
        if np.nanmax(np.abs(qcs)) > PLOT_MIN:
            draw(axr, R["mid"], qcs, series=k - 1, ms=3.0)
    axr.axhline(0, color="0.5", lw=0.6, zorder=1)
    axl.set_ylabel(r"$\|\Delta r_{k}\|^2/\|\Delta r\|^2$"); axl.set_title(r"$\Delta\rho$ share by locality", pad=3)
    axr.set_ylabel(r"$W_{1,k}/W_1$"); axr.set_title(r"$W_1$ share by locality", pad=3)
    for ax in (axl, axr):
        shade_trimmed(ax, R); ax.set_xlabel(r"$U/t$")
        ax.set_xlim(R["us"][0] - 0.25, R["us"][-1] + 0.25)
    fig.suptitle(rf"{LATS()} locality-resolved $\Delta\rho$ and $W_1$", fontsize=10.5)
    h, l = axl.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    _savefig(fig, "fig6_category_contributions")





# =========================================================================
# PART 5 -- MERGE, EXCEL
# =========================================================================
def merge_pairs(sw, outs, K):
    outs = sorted(outs, key=lambda o: o["k"])
    us = sw["us"]
    mid = 0.5 * (us[:-1] + us[1:])
    qw1 = np.array([o["qw1"] for o in outs])
    keys = sorted({c for o in outs for c in o["cats"]})
    labs = sorted({c[1] for c in keys}, key=lambda t: (t.count("c"), t.count("n"), len(t), t))
    lab_index = {t: i for i, t in enumerate(labs)}
    cat_w = {c: np.array([o["cats"].get(c, (0.0, 0.0, 0))[0] for o in outs]) for c in keys}
    cat_q = {c: np.array([o["cats"].get(c, (0.0, 0.0, 0))[1] for o in outs]) for c in keys}
    sec_keys = sorted({c for o in outs for c in o["sec"]})
    sec_w = {c: np.array([o["sec"].get(c, (0.0, 0.0))[0] for o in outs]) for c in sec_keys}
    sec_q = {c: np.array([o["sec"].get(c, (0.0, 0.0))[1] for o in outs]) for c in sec_keys}
    return dict(us=us, mid=mid, K=K, qw1=qw1, chi=qw1 / np.diff(us), conv=np.array([o["converged"] for o in outs]),
                w_k=np.stack([o["w_k"] for o in outs]), w_jw=np.stack([o["w_jw"] for o in outs]), rw_k=np.stack([o["rw_k"] for o in outs]), q_k=np.stack([o["q_k"] for o in outs]),
                outs=outs, cat_keys=keys, lab_index=lab_index, cat_w=cat_w, cat_q=cat_q, sec_keys=sec_keys, sec_w=sec_w, sec_q=sec_q, n_iter=np.array([o["n_iter"] for o in outs]),
                wall=np.array([o["wall"] for o in outs]), ms=np.array([o["ms_per_iter"] for o in outs]),
                q_rel=np.array([o["q_rel"] for o in outs]), h_rel=np.array([o["h_rel"] for o in outs]), reached=[o["reached"] for o in outs],
                feas=np.array([o["feas_scale"] for o in outs]), coef=[(o["coef_idx"], o["coef_val"]) for o in outs],
                wsum=np.array([o["wsum"] for o in outs]), qsum=np.array([o["qsum"] for o in outs]),
                energies=sw["energies"], gaps=sw["gaps"], trim_edge=sw["trim_edge"])


def _sheet(writer, name, df, index=True):
    df.to_excel(writer, sheet_name=name, index=index)
    ws = writer.sheets[name]
    for j, col in enumerate(([df.index.name or ""] if index else []) + [str(c) for c in df.columns]):
        ws.column_dimensions[ws.cell(1, j + 1).column_letter].width = min(max(len(col) + 2, 11), 60)


def save_results_excel(path, args, R, wall):
    mid_i = pd.Index(R["mid"], name="U/t (midpoint)")
    K = R["K"]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary = {
            "Model": "H = -t sum_<ij>s (c+_is c_js + h.c.) + U sum_i (n_iup - 1/2)(n_idn - 1/2), t = 1, NN bonds, open boundaries",
            "Lattice": f"{ROWS}x{COLS}, {N_SITES} sites, {NQ} qubits (JW, qubit q = 2*site + spin), full Fock space 2^{NQ} = {DIM}",
            "Locality": "k = number of lattice sites on which the FERMIONIC operator acts (JW Z strings not counted); sheet Locality_w_k_JWframe has the Pauli-string k (Z strings counted); the QW1 dual itself uses site-erase maps",
            "States": f"ground states of the half-filled sector N_up = N_dn = {N_SITES // 2}",
            "Operator basis": "normalised Pauli strings G_a = P_a / 2^(NQ/2), A* = sum_a c_a G_a, W1 = sum_a c_a dr_a",
            "Category (k, operator)": "FINE classes (Cat_* sheets): k = locality; operator = fermionic pattern of the Pauli string (n_i, c^dag_i c_j, n_k c^dag_i c_j, ...), generic site labels",
            "Physical sectors": "Sector_* sheets and fig5b: n, D, c^dag c, dressed c^dag c, c^dag c^dag c c, dressed c^dag c^dag c c (dressed = with extra n_i / D_i); they partition the fine classes",
            "Symmetry used": "U(1)_Nup x U(1)_Ndn: every matrix is block diagonal in (Nup, Ndn); eigenvalue clips are done per charge block",
            "Pauli diagnostics": "streamed: Walsh-Hadamard transform of the x-th diagonal of A* for every charge-allowed flip mask x; no 4^N array, no dense matrix",
            "Numerics": "ADMM iteration identical to the dense 2x2 code; variables stored in the charge blocks (compressed), erase maps sparse, W^-1 as a polynomial in the erase projectors",
            "U/t sweep": f"{R['us'][0]:g} .. {R['us'][-1]:g}, step {args.del_u:g}",
            "ADMM": f"rho {args.admm_rho:g}, alpha {ADMM_ALPHA_DEFAULT:g}; stop when relative change over {STOP_WINDOW_ITERS} it: W1 < {args.tol_q:g} and H < {args.tol_h:g}",
            "Pairs converged": f"{int(R['conv'].sum())}/{len(R['conv'])}", "Mean / max iterations": f"{R['n_iter'].mean():.0f} / {R['n_iter'].max()}",
            "max |sum_k w_k - 1|": float(np.abs(R["wsum"] - 1).max()), "max |sum_k W1_k/W1 - 1|": float(np.abs(R["qsum"] - 1).max()),
            "Plot threshold": f"curves with max <= {PLOT_MIN:g} are not drawn (kept in this file)",
            "Degenerate-GS exclusion below U": R["trim_edge"] if R["trim_edge"] else "none", "Wall time (s)": round(wall, 1)}
        _sheet(writer, "Summary", pd.DataFrame({"Quantity": list(summary), "Value": list(summary.values())}), index=False)
        _sheet(writer, "W1", pd.DataFrame(dict(W1=R["qw1"], chi=R["chi"], converged=R["conv"], iterations=R["n_iter"], dq_last=R["q_rel"],
                                               dH_last=R["h_rel"], ms_per_iter=R["ms"], wall_s=R["wall"]), index=mid_i))
        _sheet(writer, "Ground_states", pd.DataFrame(dict(energy=R["energies"], gap=R["gaps"]), index=pd.Index(R["us"], name="U/t")))
        _sheet(writer, "Locality_w_k", pd.DataFrame({f"w_{k+1}": R["w_k"][:, k] for k in range(K)}, index=mid_i))
        _sheet(writer, "Locality_w_k_JWframe", pd.DataFrame({f"w_{k+1}": R["w_jw"][:, k] for k in range(K)}, index=mid_i))
        _sheet(writer, "DeltaRho_share_k", pd.DataFrame({f"k={k+1}": R["rw_k"][:, k] for k in range(K)}, index=mid_i))
        _sheet(writer, "W1_share_k", pd.DataFrame({f"k={k+1}": R["q_k"][:, k] for k in range(K)}, index=mid_i))
        keys = R["cat_keys"]
        _sheet(writer, "Category_legend", pd.DataFrame(dict(k=[c[0] for c in keys], legend=[c[1] for c in keys],
                                                            max_weight=[float(R["cat_w"][c].max()) for c in keys])), index=False)
        _sheet(writer, "Cat_weights", pd.DataFrame({f"k{c[0]} {c[1]}": R["cat_w"][c] for c in keys}, index=mid_i))
        cnt = {c: max(int(R["cat_cnt"].get(c, 1)), 1) for c in keys}
        _sheet(writer, "Cat_counts", pd.DataFrame(dict(k=[c[0] for c in keys], legend=[c[1] for c in keys], n_strings=[cnt[c] for c in keys])), index=False)
        _sheet(writer, "Cat_weight_per_string", pd.DataFrame({f"k{c[0]} {c[1]}": R["cat_w"][c] / cnt[c] for c in keys}, index=mid_i))
        _sheet(writer, "Cat_W1_share", pd.DataFrame({f"k{c[0]} {c[1]}": R["cat_q"][c] for c in keys}, index=mid_i))
        sk = R["sec_keys"]
        _sheet(writer, "Sector_legend", pd.DataFrame(dict(k=[c[0] for c in sk], sector=[SECTOR_NAMES[c[1]] for c in sk], legend=[SECTOR_LABELS[c[1]] for c in sk],
                                                          max_weight=[float(R["sec_w"][c].max()) for c in sk])), index=False)
        _sheet(writer, "Sector_weights", pd.DataFrame({f"k{c[0]} {SECTOR_NAMES[c[1]]}": R["sec_w"][c] for c in sk}, index=mid_i))
        _sheet(writer, "Sector_W1_share", pd.DataFrame({f"k{c[0]} {SECTOR_NAMES[c[1]]}": R["sec_q"][c] for c in sk}, index=mid_i))
        cat_i = np.concatenate([ci for ci, _ in R["coef"]]); cat_v = np.concatenate([np.abs(cv) for _, cv in R["coef"]])
        allidx, inv = np.unique(cat_i, return_inverse=True)
        mxv = np.zeros(len(allidx)); np.maximum.at(mxv, inv, cat_v)
        allidx = allidx[np.sort(np.argsort(-mxv)[:EXCEL_MAX_STRINGS])]          # the strings with the largest |c| over the sweep
        M = np.zeros((len(allidx), len(R["coef"])))
        for p, (ci, cv) in enumerate(R["coef"]):
            pos = np.minimum(np.searchsorted(allidx, ci), len(allidx) - 1)
            ok = allidx[pos] == ci
            M[pos[ok], p] = cv[ok]
        _sheet(writer, "Astar_Pauli_coeffs", pd.DataFrame(M, index=pd.Index([pauli_label(i) for i in allidx], name="Pauli string"),
                                                           columns=[f"U={m:g}" for m in R["mid"]]))
        lad = {f"it to dq<{lv[0]:g}, dH<{lv[1]:g}": [r.get(lv, np.nan) for r in R["reached"]] for lv in LADDER}
        _sheet(writer, "Tolerance_ladder", pd.DataFrame(lad, index=mid_i))



# =========================================================================
# PART 7 -- REVISION ADD-ONS: explicit spin-exchange probe, trace-norm (Helstrom) shares, admm_rho scan of q_k, operator-type figure
#   * nothing here changes the ADMM solver or the checkpoint signatures: finished pairs of the main sweep are reused unchanged
#   * spin exchange / pair hop: exact (inline) for pairs solved with this version, and post-hoc from the stored A* coefficients
#     (coef_idx / coef_val) of older checkpoints, with a completeness check (fraction of the operator's strings that were stored,
#     closure w_ex + w_ph = weight of the k=2 four-flip class).  Pairs that fail the check must be re-solved: delete their .pkl.
#   * trace norm: separate cheap task per pair (ground states only, no ADMM)
#   * a-scan: 3 extra penalties a on RHO_PAIR_FRACTION of the pairs, run on the cores that the main pairs do not use
# =========================================================================
RHO_VALUES = (0.001, 0.01, 0.1, 1.0)
RHO_PAIR_FRACTION = 0.5
RHO_QK_PANELS = ((1, 2), (3, 4), (5, 6))
TYPE_MIN = 1e-2                                   # operator types below this are not drawn in the types figure
FS_QK = dict(tick=11.5, label=13, leg=10.5, title=12, sup=14)
_EX = {}


def select_rho_pairs(npairs):
    """Indices of the U pairs used in the a-scan (same rule as the Heisenberg scripts: half of the pairs, ends included)."""
    m = max(2, int(round(RHO_PAIR_FRACTION * npairs)))
    return np.unique(np.round(np.linspace(0, npairs - 1, m)).astype(int))


# ---------------- spin exchange / pair hop ----------------
def exchange_operators(ctx):
    """Unit-normalised (Hilbert-Schmidt) Hermitian operators for every site pair i < j:
         K_ex = c+_iup c_idn c+_jdn c_jup + h.c.   (spin exchange, S+_i S-_j + h.c.)
         K_ph = c+_iup c+_idn c_jdn c_jup + h.c.   (pair hop)
    both flip the same four qubits (mask x), so each is stored as its x-diagonal  vec[j] = K[j, j ^ x] / ||K||_F."""
    if "ops" in _EX:
        return _EX["ops"]
    c = [jw_annihilation(q) for q in range(NQ)]
    cd = [m.T.tocsr() for m in c]
    ops = []
    for i in range(N_SITES):
        for j in range(i + 1, N_SITES):
            ui, di, uj, dj = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
            for kind, M in (("ex", cd[ui] @ c[di] @ cd[dj] @ c[uj]), ("ph", cd[ui] @ cd[di] @ c[dj] @ c[uj])):
                K = (M + M.T).tocsr().tocoo()
                x = np.unique(K.row ^ K.col)
                assert len(x) == 1, "operator does not have a single flip mask"
                nrm = float(np.sqrt(np.sum(K.data ** 2)))
                vec = np.zeros(DIM)
                vec[K.row] = K.data / nrm
                ops.append(dict(kind=kind, i=i, j=j, x=int(x[0]), vec=vec))
    for a in range(0, len(ops), 2):           # ex and ph of the same pair share x: they must be Hilbert-Schmidt orthogonal
        assert abs(float(ops[a]["vec"] @ ops[a + 1]["vec"])) < 1e-12, "K_ex and K_ph are not orthogonal"
    _EX["ops"] = ops
    return ops


def _ex_pack(ops, cA, cD, a_tot, qw1, frac=None):
    n = len(ops) // 2
    cA, cD = np.asarray(cA), np.asarray(cD)
    return dict(pairs=[(ops[2 * m]["i"], ops[2 * m]["j"]) for m in range(n)],
                w_ex=cA[0::2] ** 2 / a_tot, w_ph=cA[1::2] ** 2 / a_tot, q_ex=cA[0::2] * cD[0::2] / qw1, q_ph=cA[1::2] * cD[1::2] / qw1,
                frac=np.ones(n) if frac is None else np.minimum(np.asarray(frac)[0::2], np.asarray(frac)[1::2]))


def exchange_exact(ctx, Av, phi_a, phi_b, qw1, a_tot):
    """Exact projections of A* (compressed vector Av) and of Delta-rho on the unit operators: c_K = <K, A*>, dr_K = <K, Delta-rho>."""
    ops = exchange_operators(ctx)
    z = np.arange(DIM, dtype=np.int64)
    base = ctx.blk_off[ctx.sec_id] + ctx.loc * ctx.blk_m[ctx.sec_id]
    cA, cD = [], []
    for op in ops:
        zx = z ^ op["x"]
        ok = ctx.sec_id[zx] == ctx.sec_id
        v = np.where(ok, Av[np.where(ok, base + ctx.loc[zx], 0)], 0.0)
        cA.append(float(op["vec"] @ v))
        cD.append(float(op["vec"] @ (phi_b * phi_b[zx] - phi_a * phi_a[zx])))
    return _ex_pack(ops, cA, cD, a_tot, qw1)


def exchange_from_coef(ctx, coef_idx, coef_val, phi_a, phi_b, qw1):
    """Post-hoc projection from the STORED Pauli coefficients of A* (older checkpoints have no A*).  c_K = sum_s K_s c_s with K_s the
    Pauli coefficients of the unit operator (same transform and index code as pauli_diagnostics).  frac = share of the operator's own
    strings found in the stored list (1 = complete)."""
    ops = exchange_operators(ctx)
    T, scale = ctx.tab, 2.0 ** (-NQ / 2.0)
    z = np.arange(DIM, dtype=np.int64)
    a_tot = float(np.sum(np.asarray(coef_val) ** 2))
    cA, cD, fr = [], [], []
    for op in ops:
        x = op["x"]
        kz = _wht(op["vec"][None, :])[0] * scale * T["sgn"][T["pc"][x & z]]
        idx = (T["sp"][z] << 1) | T["sp"][x ^ z]
        nz = np.abs(kz) > 1e-13
        ii, kk = idx[nz], kz[nz]
        pos = np.minimum(np.searchsorted(coef_idx, ii), len(coef_idx) - 1)
        hit = coef_idx[pos] == ii
        cA.append(float(np.sum(kk[hit] * np.asarray(coef_val)[pos[hit]])))
        fr.append(float(np.sum(kk[hit] ** 2) / np.sum(kk ** 2)))
        zx = z ^ x
        cD.append(float(op["vec"] @ (phi_b * phi_b[zx] - phi_a * phi_a[zx])))
    return _ex_pack(ops, cA, cD, a_tot, qw1, fr)


def class_k2_four_flip_label():
    return key_label(2 * 9 ** 1)                           # two sites with two flips each, no density factor


def exchange_all(ctx, sw, outs):
    """Per pair: spin exchange / pair hop weights and W1 shares summed over the site pairs, plus the closure check."""
    lab = class_k2_four_flip_label()
    rows, by_sites = [], []
    for o in outs:
        if o.get("ex") is not None:
            ex, src = o["ex"], "exact"
        else:
            ex, src = exchange_from_coef(ctx, o["coef_idx"], o["coef_val"], sw["phis"][o["k"]], sw["phis"][o["k"] + 1], o["qw1"]), "stored coefficients"
        cw, cq = o["cats"].get((2, lab), (0.0, 0.0))[:2]
        rows.append(dict(w_spin_exchange=float(ex["w_ex"].sum()), w_pair_hop=float(ex["w_ph"].sum()), w_class_k2_4flip=cw,
                         closure_residual=float(ex["w_ex"].sum() + ex["w_ph"].sum() - cw),
                         q_spin_exchange=float(ex["q_ex"].sum()), q_pair_hop=float(ex["q_ph"].sum()), q_class_k2_4flip=cq,
                         q_closure_residual=float(ex["q_ex"].sum() + ex["q_ph"].sum() - cq),
                         min_fraction_of_strings_found=float(ex["frac"].min()), source=src))
        by_sites.append(ex)
    return pd.DataFrame(rows), by_sites


# ---------------- trace norm (Helstrom) ----------------
def trace_norm_diagnostics(ctx, phi_a, phi_b):
    """Helstrom observable A_tr = sign(Delta-rho) from the two non-zero eigenvectors of Delta-rho (found in span{phi_a, phi_b}),
    then the same streamed Walsh-Hadamard Pauli analysis as pauli_diagnostics:  q_k^tr = sum_{|a|=k} c_a^tr dr_a / ||Delta-rho||_1."""
    T, K = ctx.tab, ctx.G
    scale = 2.0 ** (-NQ / 2.0)
    z = np.arange(DIM, dtype=np.int64)
    ov = float(phi_a @ phi_b)
    e2 = phi_b - ov * phi_a
    s = float(np.linalg.norm(e2))
    e2 = e2 / s
    D = np.array([[ov * ov - 1.0, ov * s], [ov * s, s * s]])
    w, U = np.linalg.eigh(D)
    u = [phi_a * U[0, m] + e2 * U[1, m] for m in range(2)]
    sg_m = np.sign(w)
    t1 = float(np.abs(w).sum())
    up_mask = sum(1 << (NQ - 1 - 2 * q) for q in range(N_SITES))
    dn_mask = sum(1 << (NQ - 2 - 2 * q) for q in range(N_SITES))
    xs_all = z[((T["pc"][z & up_mask] % 2) == 0) & ((T["pc"][z & dn_mask] % 2) == 0)]
    B = max(1, min(len(xs_all), (1 << 21) // DIM))
    sh = [NQ - 2 - 2 * q for q in range(N_SITES)]
    sa, sd, sq = np.zeros(_NKEY), np.zeros(_NKEY), np.zeros(_NKEY)
    for b0 in range(0, len(xs_all), B):
        xs = xs_all[b0:b0 + B]
        zx = z[None, :] ^ xs[:, None]
        Ad = sum(sg_m[m] * u[m][None, :] * u[m][zx] for m in range(2))
        dv = phi_b[None, :] * phi_b[zx] - phi_a[None, :] * phi_a[zx]
        W = _wht(np.concatenate([Ad, dv])) * scale
        sg = T["sgn"][T["pc"][xs[:, None] & z[None, :]]]
        CA, CD = W[:len(xs)] * sg, W[len(xs):] * sg
        P = xs.copy()
        for k_ in (1, 2, 4, 8):
            P ^= P >> k_
        ext = ((~xs) & (DIM - 1))[:, None] & (z[None, :] ^ P[:, None])
        key = np.zeros((len(xs), DIM), np.int32)
        for s_ in range(N_SITES):
            key += _KC[_POP2[(xs >> sh[s_]) & 3][:, None], _POP2[(ext >> sh[s_]) & 3]]
        CA = np.where(key > 0, CA, 0.0)
        kf = key.ravel()
        sa += np.bincount(kf, weights=(CA * CA).ravel(), minlength=_NKEY)
        sd += np.bincount(kf, weights=(CD * CD).ravel(), minlength=_NKEY)
        sq += np.bincount(kf, weights=(CA * CD).ravel(), minlength=_NKEY)
    kT = T["k"]
    q_tr = np.bincount(kT, weights=sq, minlength=K + 1)[1:K + 1] / t1
    d_k = np.bincount(kT, weights=sd, minlength=K + 1)[1:K + 1] / sd.sum()
    return dict(q_tr=q_tr, d_k=d_k, trace_norm=t1, trace_norm_exact=2.0 * np.sqrt(max(1.0 - ov * ov, 0.0)), A_frobenius2=float(sa.sum()),
                qsum=float(q_tr.sum()))


def trace_task(t):
    _, k, ua, ub, phi_a, phi_b, ckpt = t
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            return pickle.load(fh)
    out = dict(k=k, **trace_norm_diagnostics(_get_ctx(), phi_a, phi_b))
    print(f"  [trace norm pair {k+1} U={0.5*(ua+ub):.4g}] sum_k q_k^tr = {out['qsum']:.10f}, ||Dr||_1 = {out['trace_norm']:.8f} "
          f"(exact {out['trace_norm_exact']:.8f}), max|q_k^tr - d_k| = {np.abs(out['q_tr'] - out['d_k']).max():.1e}", flush=True)
    with open(ckpt + ".tmp", "wb") as fh:
        pickle.dump(out, fh)
    os.replace(ckpt + ".tmp", ckpt)
    return out


def solve_any(t):
    """Pool entry point: ('tr', ...) trace-norm task, ('rho', a, ...) a-scan pair, otherwise a main pair."""
    if t[0] == "tr":
        return ("tr", trace_task(t))
    if t[0] == "rho":
        return ("rho", t[1], solve_pair(t[2:]))
    return ("main", solve_pair(t))


def _extra_tasks(args, sw, base, opts):
    ckdir = os.path.join(base, f"_checkpoints_hubbard_{ROWS}x{COLS}")
    npair = len(sw["us"]) - 1
    tr = [("tr", k, sw["us"][k], sw["us"][k + 1], sw["phis"][k], sw["phis"][k + 1],
           os.path.join(ckdir, f"htr_p{k:03d}_U{sw['us'][k]:g}_{sw['us'][k+1]:g}_v1.pkl")) for k in range(npair)]
    rho = []
    for a in RHO_VALUES:
        if abs(a - args.admm_rho) < 1e-15:
            continue
        sig = hashlib.md5(repr((ROWS, COLS, T_HOP, a, args.max_iter, args.tol_q, args.tol_h, LADDER, "v4")).encode()).hexdigest()[:8]
        for k in select_rho_pairs(npair):
            k = int(k)
            rho.append(("rho", a, k, sw["us"][k], sw["us"][k + 1], sw["phis"][k], sw["phis"][k + 1], dict(opts, rho=a),
                        os.path.join(ckdir, f"rho{a:g}_p{k:03d}_U{sw['us'][k]:g}_{sw['us'][k+1]:g}_{sig}.pkl")))
    return tr, rho


# ---------------- figures ----------------
def _hub_axes_style(ax, R, xlab=True):
    shade_trimmed(ax, R)
    ax.set_xlim(R["us"][0] - 0.25, R["us"][-1] + 0.25)
    if xlab:
        ax.set_xlabel(r"$U/t$")


def plot_hubbard_qk_admm_rho(R, sel, q_by_a, conv_by_a, outstem="fig2b_hubbard_qk_admm_rho"):
    """q_k = W_{1,k}/W_1 vs U/t for every admm_rho a, (1,3) panels k = 1,2 | 3,4 | 5,6.  Colour = a, marker = k (SERIES_MARKERS[k-1])."""
    configure_plot_style()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    x = R["mid"][sel]
    avals = sorted(q_by_a)
    with plt.rc_context({"font.size": FS_QK["tick"], "legend.fontsize": FS_QK["leg"], "legend.frameon": False}):
        fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.6), constrained_layout=True)
        for c, kk in enumerate(RHO_QK_PANELS):
            kk = tuple(k for k in kk if k <= N_SITES)
            ax = axs[c]
            if not kk:                                    # smaller test lattices have fewer k
                ax.set_visible(False)
                continue
            ymin, ymax = 1e9, -1e9
            for j, a in enumerate(avals):
                col = SERIES_COLORS[j % len(SERIES_COLORS)]
                for k in kk:
                    y = q_by_a[a][:, k - 1]
                    ax.plot(x, y, ls="-", lw=1.4, color=col, marker=SERIES_MARKERS[k - 1], ms=5.0, mfc=col, mec=col, mew=0.8, zorder=3)
                    bad = ~np.asarray(conv_by_a[a], bool)
                    if bad.any():
                        ax.plot(x[bad], y[bad], ls="", marker=SERIES_MARKERS[k - 1], ms=5.0, mfc="white", mec=col, mew=0.9, zorder=4)
                    ymin, ymax = min(ymin, float(np.nanmin(y))), max(ymax, float(np.nanmax(y)))
            span = ymax - min(ymin, 0.0)
            ax.set_ylim(min(ymin, 0.0) - 0.03 * span, ymax + 0.40 * span)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4)); ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.tick_params(labelsize=FS_QK["tick"], length=4)
            hs = [Line2D([], [], color=SERIES_COLORS[j % len(SERIES_COLORS)], lw=1.6, label=rf"$a={a:g}$") for j, a in enumerate(avals)]
            hs += [Line2D([], [], color="0.25", lw=0, marker=SERIES_MARKERS[k - 1], ms=5.5, label=rf"$k={k}$") for k in kk]
            ax.legend(handles=hs, loc="upper center", ncol=3, handlelength=1.3, columnspacing=0.9, labelspacing=0.25, handletextpad=0.4,
                      borderaxespad=0.25, fontsize=FS_QK["leg"])
            _hub_axes_style(ax, R, xlab=False)
            ax.set_xlabel(r"$U/t$", fontsize=FS_QK["label"])
            if c == 0:
                ax.set_ylabel(r"$q_k=W_{1,k}/W_1$", fontsize=FS_QK["label"])
        fig.suptitle(rf"{LATS()} Hubbard", fontsize=FS_QK["sup"])
        _savefig(fig, outstem)


def plot_trace_norm(R, TR):
    """Fig. 5 (trace-norm column): q_k^tr vs U/t, and the three columns d_k | q_k | q_k^tr side by side."""
    configure_plot_style()
    qtr = np.stack([o["q_tr"] for o in TR])
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(3 * 3.5 + 0.9, COMPACT_H), constrained_layout=True)
    for k in range(1, R["K"] + 1):
        for ax, y in ((a0, R["rw_k"][:, k - 1]), (a1, R["q_k"][:, k - 1]), (a2, qtr[:, k - 1])):
            if np.nanmax(np.abs(R["rw_k"][:, k - 1])) > PLOT_MIN or np.nanmax(np.abs(R["q_k"][:, k - 1])) > PLOT_MIN:
                draw(ax, R["mid"], y, series=k - 1, label=rf"$k={k}$" if ax is a0 else None, ms=3.0)
    for ax, t, yl in ((a0, r"$\Delta\rho$ share by locality", r"$\|\Delta r_{k}\|^2/\|\Delta r\|^2$"),
                      (a1, r"$W_1$ share by locality", r"$W_{1,k}/W_1$"), (a2, r"trace-norm share by locality", r"$q_k^{\rm tr}$")):
        ax.set_title(t, pad=3); ax.set_ylabel(yl); _hub_axes_style(ax, R)
    a1.axhline(0, color="0.5", lw=0.6, zorder=1)
    h, l = a0.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(rf"{LATS()} Hubbard", fontsize=10.5)
    _savefig(fig, "fig5_hubbard_dk_qk_qtr")
    fig, ax = plt.subplots(1, 1, figsize=(COMPACT_W + 1.0, COMPACT_H), constrained_layout=True)
    for k in range(1, R["K"] + 1):
        if np.nanmax(np.abs(qtr[:, k - 1])) > PLOT_MIN:
            draw(ax, R["mid"], qtr[:, k - 1], series=k - 1, label=rf"$k={k}$", ms=3.0)
    ax.set_title(r"trace-norm share by locality", pad=3); ax.set_ylabel(r"$q_k^{\rm tr}$"); _hub_axes_style(ax, R)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(rf"{LATS()} Hubbard", fontsize=10.5)
    _savefig(fig, "fig5c_trace_norm_qk")


def hubbard_type_curves(R, EXdf):
    """Operator types for Fig. 6: the six physical sectors summed over k, with the spin exchange taken OUT of the two-body sector."""
    w, q, lab = {}, {}, {}
    for s in range(6):
        ks = [c for c in R["sec_keys"] if c[1] == s]
        w[s] = sum((R["sec_w"][c] for c in ks), np.zeros(len(R["mid"])))
        q[s] = sum((R["sec_q"][c] for c in ks), np.zeros(len(R["mid"])))
        lab[s] = SECTOR_LABELS[s]
    w[4] = w[4] - EXdf["w_spin_exchange"].values; q[4] = q[4] - EXdf["q_spin_exchange"].values
    lab[4] = r"$c^\dagger c^\dagger cc$ (2-body, excl. spin exch.)"
    w[6], q[6], lab[6] = EXdf["w_spin_exchange"].values, EXdf["q_spin_exchange"].values, r"spin exchange $c^\dagger_{i\uparrow}c_{i\downarrow}c^\dagger_{j\downarrow}c_{j\uparrow}$"
    return w, q, lab


def plot_hubbard_types(R, EXdf):
    configure_plot_style()
    w, q, lab = hubbard_type_curves(R, EXdf)
    keep = [s for s in sorted(w) if max(np.nanmax(np.abs(w[s])), np.nanmax(np.abs(q[s]))) > TYPE_MIN]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(2 * 3.5 + 2.2, COMPACT_H), constrained_layout=True)
    for s in keep:
        draw(a0, R["mid"], w[s], series=s, label=lab[s], ms=3.0, nmark=14)
        draw(a1, R["mid"], q[s], series=s, ms=3.0, nmark=14)
    for ax, yl, t in ((a0, r"$w_{\rm type}$", r"QKP weight by operator type"), (a1, r"$W_{1,\rm type}/W_1$", r"$W_1$ share by operator type")):
        ax.set_ylabel(yl); ax.set_title(t, pad=3); _hub_axes_style(ax, R); ax.set_ylim(min(0.0, ax.get_ylim()[0]), None)
    h, l = a0.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right", ncol=1, fontsize=8.0, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(rf"{LATS()} Hubbard: operator types ($>10^{{-2}}$)", fontsize=10.5)
    _savefig(fig, "fig6_hubbard_types")


def plot_exchange_probe(R, EXdf):
    configure_plot_style()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(2 * 3.5 + 0.5, COMPACT_H), constrained_layout=True)
    for ax, cols, yl in ((a0, ("w_spin_exchange", "w_pair_hop", "w_class_k2_4flip"), r"weight $w$"),
                         (a1, ("q_spin_exchange", "q_pair_hop", "q_class_k2_4flip"), r"$W_1$ share")):
        for i, (cname, lb) in enumerate(zip(cols, ("spin exchange", "pair hop", r"$k{=}2$ four-flip class (sum)"))):
            draw(ax, R["mid"], EXdf[cname].values, series=[6, 4, 0][i], label=lb if ax is a0 else None, ms=3.0)
        ax.set_ylabel(yl); _hub_axes_style(ax, R); ax.axhline(0, color="0.5", lw=0.6, zorder=1)
    legend_inside(a0, ncol=1, fs=8.5)
    fig.suptitle(rf"{LATS()} Hubbard: spin-exchange probe", fontsize=10.5)
    _savefig(fig, "fig5d_spin_exchange_probe")


def revision_main_outputs(ctx, sw, R, outs, xlsx):
    """Exchange probe + operator-type figure + Excel sheets (appended to the results workbook)."""
    EXdf, by_sites = exchange_all(ctx, sw, outs)
    bad = EXdf[(EXdf["min_fraction_of_strings_found"] < 0.999) | (EXdf["closure_residual"].abs() > 1e-6)]
    print(f"[spin exchange] max closure residual |w_ex + w_ph - w_class| = {EXdf['closure_residual'].abs().max():.2e}; "
          f"min fraction of strings found = {EXdf['min_fraction_of_strings_found'].min():.6f}; "
          f"spin-exchange share of the A* weight: {EXdf['w_spin_exchange'].min():.3f} .. {EXdf['w_spin_exchange'].max():.3f}", flush=True)
    if len(bad):
        umid = ", ".join("%g" % R["mid"][i] for i in bad.index)
        print(f"[spin exchange] WARNING: {len(bad)} pair(s) are incomplete in the stored coefficients (U_mid = {umid}): "
              f"delete their checkpoint .pkl files and run again to recompute them exactly", flush=True)
    sec2 = R["sec_w"].get((2, 4), np.zeros(len(R["mid"])))
    EXdf["share_of_k2_two_body_sector"] = np.divide(EXdf["w_spin_exchange"].values, sec2, out=np.zeros_like(sec2), where=sec2 > 0)
    EXdf.index = pd.Index(R["mid"], name="U/t (midpoint)")
    sites = pd.DataFrame({**{f"w_ex_{i}-{j}": [b["w_ex"][m] for b in by_sites] for m, (i, j) in enumerate(by_sites[0]["pairs"])},
                          **{f"q_ex_{i}-{j}": [b["q_ex"][m] for b in by_sites] for m, (i, j) in enumerate(by_sites[0]["pairs"])},
                          **{f"w_ph_{i}-{j}": [b["w_ph"][m] for b in by_sites] for m, (i, j) in enumerate(by_sites[0]["pairs"])},
                          **{f"q_ph_{i}-{j}": [b["q_ph"][m] for b in by_sites] for m, (i, j) in enumerate(by_sites[0]["pairs"])}}, index=EXdf.index)
    w, q, lab = hubbard_type_curves(R, EXdf)
    types = pd.DataFrame({**{f"w {lab[s]}": w[s] for s in w}, **{f"q {lab[s]}": q[s] for s in q}}, index=EXdf.index)
    with pd.ExcelWriter(xlsx, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        _sheet(writer, "SpinExchange_probe", EXdf)
        _sheet(writer, "SpinExchange_by_sites", sites)
        _sheet(writer, "Operator_types_fig6", types)
    plot_exchange_probe(R, EXdf)
    plot_hubbard_types(R, EXdf)
    return EXdf


def finish_extras(args, R, tr_outs, rho_outs, xlsx_path):
    """Trace-norm figure/sheet (needs all pairs) and the a-scan figure/sheet (needs all a-scan pairs)."""
    npair = len(R["mid"])
    if len(tr_outs) == npair:
        TR = sorted(tr_outs, key=lambda o: o["k"])
        plot_trace_norm(R, TR)
        qtr = np.stack([o["q_tr"] for o in TR]); dk = np.stack([o["d_k"] for o in TR])
        print(f"[trace norm] max |sum_k q_k^tr - 1| = {max(abs(o['qsum'] - 1) for o in TR):.1e}; max |q_k^tr - d_k| = {np.abs(qtr - dk).max():.1e}; "
              f"max | ||Dr||_1 - 2 sqrt(1-|<a|b>|^2) | = {max(abs(o['trace_norm'] - o['trace_norm_exact']) for o in TR):.1e}", flush=True)
        with pd.ExcelWriter(xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
            idx = pd.Index(R["mid"], name="U/t (midpoint)")
            _sheet(writer, "TraceNorm_share_k", pd.DataFrame({f"k={k+1}": qtr[:, k] for k in range(R["K"])}, index=idx))
            _sheet(writer, "TraceNorm_checks", pd.DataFrame(dict(sum_q_tr=[o["qsum"] for o in TR], trace_norm=[o["trace_norm"] for o in TR],
                                                                 trace_norm_exact=[o["trace_norm_exact"] for o in TR],
                                                                 max_abs_q_tr_minus_dk=np.abs(qtr - dk).max(axis=1)), index=idx))
    else:
        print(f"[trace norm] {len(tr_outs)}/{npair} pairs finished: figure and sheet are written when all pairs are done (run again / --merge)", flush=True)
    sel = select_rho_pairs(npair)
    avals = [a for a in RHO_VALUES if abs(a - args.admm_rho) > 1e-15]
    if len(rho_outs) == len(avals) * len(sel):
        q_by_a = {args.admm_rho: R["q_k"][sel]}; conv = {args.admm_rho: R["conv"][sel].astype(bool)}
        for a in avals:
            ch = sorted((o for aa, o in rho_outs if aa == a), key=lambda o: o["k"])
            q_by_a[a] = np.stack([o["q_k"] for o in ch]); conv[a] = np.array([bool(o["converged"]) for o in ch])
            print(f"[rho a={a:g}] {int(conv[a].sum())}/{len(conv[a])} pairs converged", flush=True)
        worst = max(float(np.abs(q_by_a[a].sum(axis=1) - 1).max()) for a in q_by_a)
        print(f"[rho sweep] sum rule: max |sum_k q_k - 1| over a, pairs = {worst:.2e}", flush=True)
        assert worst < 1e-6, "sum_k q_k != 1 in the a-scan"
        plot_hubbard_qk_admm_rho(R, sel, q_by_a, conv)
        spread = [dict(k=k, max_spread_all_a=float(np.nanmax(np.max([q_by_a[a][:, k - 1] for a in q_by_a], 0) - np.min([q_by_a[a][:, k - 1] for a in q_by_a], 0))),
                       max_spread_a_ge_0p01=float(np.nanmax(np.max([q_by_a[a][:, k - 1] for a in q_by_a if a >= 0.01], 0) - np.min([q_by_a[a][:, k - 1] for a in q_by_a if a >= 0.01], 0))))
                  for k in range(1, R["K"] + 1) if max(np.nanmax(np.abs(q_by_a[a][:, k - 1])) for a in q_by_a) > 1e-12]
        df = pd.DataFrame({"U/t (midpoint)": R["mid"][sel]})
        for a in sorted(q_by_a):
            for k in range(1, R["K"] + 1):
                df[f"q_k{k}_a={a:g}"] = q_by_a[a][:, k - 1]
            df[f"converged_a={a:g}"] = conv[a].astype(int)
        with pd.ExcelWriter(xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
            _sheet(writer, "qk_vs_admm_rho", df, index=False)
            _sheet(writer, "spread_qk_vs_admm_rho", pd.DataFrame(spread), index=False)
        print(pd.DataFrame(spread).to_string(index=False), flush=True)
    else:
        print(f"[rho sweep] {len(rho_outs)}/{len(avals) * len(sel)} a-scan pairs finished: figure written when all are done (run again / --merge)", flush=True)


# =========================================================================
# PART 6 -- DRIVER, CHECK, BENCHMARK
# =========================================================================
def prepare_sweep(ctx, us):
    phis, energies, gaps = ground_states(ctx, us)
    i0, trim = 0, None
    deg = np.where(gaps < DEG_TOL)[0]
    if deg.size:
        i0 = int(deg.max()) + 1
        trim = float(0.5 * (us[i0 - 1] + us[i0]))
        print(f"[sweep] degenerate ground state for U <= {us[i0-1]:g}: excluded", flush=True)
    sl = slice(i0, None)
    return dict(us=us[sl], phis=phis[sl], energies=energies[sl], gaps=gaps[sl], trim_edge=trim)


MEM_PER_WORKER_GB = 1.3         # measured: ~1 GB per pair while iterating (compressed variables, sparse maps)
DIAG_EXTRA_GB = 1.5             # measured: the one-off Pauli diagnostics add ~1.1 GB (one at a time per process group, lock)


def _available_cores():
    try:
        return len(os.sched_getaffinity(0))           # respects the SLURM allocation / cpu binding
    except Exception:
        return os.cpu_count() or 1


def _available_mem_gb():
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    try:
        v = open("/sys/fs/cgroup/memory.max").read().strip()
        if v.isdigit():
            mem = min(mem, int(v) / 1e9)
    except Exception:
        pass
    if os.environ.get("SLURM_MEM_PER_NODE", "").isdigit():
        mem = min(mem, int(os.environ["SLURM_MEM_PER_NODE"]) / 1e3)
    return mem


def auto_parallel(args, n_pairs, n_sites=None, cores=None, mem_gb=None):
    """Workers = U pairs run in parallel, threads per pair (over the lattice sites in the eigenvalue clips).
    cores = allocated cores, capped at --max-cores (default 56); workers = min(pairs, cores, memory limit); threads per pair so that the
    workers x threads fill the cores, never more than one thread per lattice site.  --n-workers / --g-threads override."""
    n_sites = n_sites or N_SITES
    C = max(1, min(args.max_cores, cores or _available_cores()))
    mem = mem_gb if mem_gb is not None else _available_mem_gb()
    nw_mem = max(1, int((0.85 * mem - DIAG_EXTRA_GB) // MEM_PER_WORKER_GB))
    nw = args.n_workers if args.n_workers else min(max(n_pairs, 1), C, nw_mem)
    g = args.g_threads if args.g_threads else max(1, min(n_sites, int(round(C / nw))))
    return nw, g, C, mem


def _base_dir(args):
    return os.path.abspath(args.outdir) if args.outdir else os.path.dirname(os.path.abspath(__file__))


def _tasks(args, sw, base):
    opts = dict(rho=args.admm_rho, alpha=ADMM_ALPHA_DEFAULT, max_iter=args.max_iter, tol_q=args.tol_q, tol_h=args.tol_h,
                progress_every=args.progress or None, ckpt_minutes=args.ckpt_minutes, g_threads=args.g_threads)
    ckdir = os.path.join(base, f"_checkpoints_hubbard_{ROWS}x{COLS}")
    os.makedirs(ckdir, exist_ok=True)
    sig = hashlib.md5(repr((ROWS, COLS, T_HOP, args.admm_rho, args.max_iter, args.tol_q, args.tol_h, LADDER, "v4")).encode()).hexdigest()[:8]
    npair = len(sw["us"]) - 1
    return [(k, sw["us"][k], sw["us"][k + 1], sw["phis"][k], sw["phis"][k + 1], opts,
             os.path.join(ckdir, f"p{k:03d}_U{sw['us'][k]:g}_{sw['us'][k+1]:g}_{sig}.pkl")) for k in range(npair)]


def finish(args, ctx, sw, outs, base, t_start, nw):
    """Merge the finished pairs: log, figures, Excel."""
    R = merge_pairs(sw, outs, ctx.G)
    R["cat_cnt"] = class_counts()
    npair = len(outs)
    outdir = os.path.join(base, f"hubbard_out_{ROWS}x{COLS}")
    os.makedirs(outdir, exist_ok=True)
    os.chdir(outdir)
    wall = time.time() - t_start
    log = [f"Hubbard {ROWS}x{COLS}  workers={nw}  cpus={os.cpu_count()}  rho={args.admm_rho:g} alpha={ADMM_ALPHA_DEFAULT:g} "
           f"tol=({args.tol_q:g},{args.tol_h:g})",
           f"pairs {npair}: iterations mean {R['n_iter'].mean():.0f} max {R['n_iter'].max()}; ms/iter mean {R['ms'].mean():.1f}; "
           f"pair wall mean {R['wall'].mean():.0f}s max {R['wall'].max():.0f}s; total {wall:.0f}s",
           "pair  U_mid   iters  ms/it   wall_s  W1        " + "  ".join(f"it@({lv[0]:g},{lv[1]:g})" for lv in LADDER)]
    for k in range(npair):
        log.append(f"{k+1:4d} {R['mid'][k]:6.2f} {R['n_iter'][k]:7d} {R['ms'][k]:6.1f} {R['wall'][k]:8.1f}  {R['qw1'][k]:.6f}  "
                   + "  ".join(f"{R['reached'][k].get(lv, '-')!s:>14}" for lv in LADDER))
    print("\n".join(log), flush=True)
    open("run_log.txt", "w").write("\n".join(log) + "\n")
    plot_all(R)
    xlsx_path = f"qw1_hubbard_{ROWS}x{COLS}_results.xlsx"
    save_results_excel(xlsx_path, args, R, wall)
    try:
        revision_main_outputs(ctx, sw, R, outs, xlsx_path)
    except Exception as e:                                   # never lose the finished main run because of an add-on
        import traceback; traceback.print_exc()
        print(f"[revision add-ons] spin-exchange probe failed: {e!r}", flush=True)
    print(f"[done] outputs in {os.getcwd()}", flush=True)
    return R


def run(args):
    t_start = time.time()
    base = _base_dir(args)
    ctx = Ctx(base)                                   # compressed layout, sparse erase maps, class-key tables
    us = np.round(np.arange(args.u_min, args.u_max + 1e-9, args.del_u), 10)
    sw = prepare_sweep(ctx, us)
    npair = len(sw["us"]) - 1
    a, b = 0, npair
    if args.pairs:
        a, b = (args.pairs.split(":") + [""])[:2]
        a, b = int(a or 0), int(b or npair)
    nw, args.g_threads, ncores, mem = auto_parallel(args, len(range(npair)[a:b]))     # sets workers and threads per pair
    tasks = _tasks(args, sw, base)
    sub = tasks[a:b]
    if args.hours:
        _STOP["deadline"] = t_start + 3600.0 * args.hours
    opts0 = tasks[0][5] if tasks else {}
    extras_tr, extras_rho = ([], []) if (args.no_extras or args.pairs) else _extra_tasks(args, sw, base, opts0)
    extras = extras_tr + extras_rho
    leftover = max(0, ncores - nw * args.g_threads) // max(1, args.g_threads)          # whole workers that fit on the cores of the main pairs' complement
    nw_mem = max(1, int((0.85 * mem - DIAG_EXTRA_GB) // MEM_PER_WORKER_GB))
    nw = max(1, min(nw + (leftover if extras else 0), nw_mem, len(sub) + len(extras))) if (sub or extras) else 1
    nw = max(1, nw)
    if args.hours:
        _STOP["deadline"] = t_start + 3600.0 * args.hours
    print("=================================================================")
    print(f"  Hubbard {ROWS}x{COLS} ({N_SITES} sites, {NQ} JW qubits) -- QW1/A* U/t sweep {us[0]:g}..{us[-1]:g}, T=0, half-filled sector, full 4^{N_SITES} space")
    print(f"  {npair} adjacent U pairs ({len(sub)} in this run); {ncores} cores available (cap {args.max_cores}), {mem:.0f} GB memory")
    print(f"  -> {nw} worker processes x {args.g_threads} thread(s) per pair (clip stage up to {nw * args.g_threads} threads), "
          f"{os.environ.get('OMP_NUM_THREADS')} BLAS thread(s) each")
    print(f"  queue: {len(sub)} main pairs, then {len(extras_tr)} trace-norm tasks and {len(extras_rho)} a-scan pairs (a = {[a for a in RHO_VALUES if a != args.admm_rho]}) "
          f"on the cores that remain; main outputs are written as soon as the main pairs are done")
    print(f"  compressed charge-block storage: {ctx.d:,} numbers per matrix (dense: {DIM * DIM:,})")
    print("=================================================================", flush=True)

    def load_done(ts, tag):
        out = []
        for t in ts:
            ck = t[-1]
            if os.path.exists(ck):
                with open(ck, "rb") as fh:
                    o = pickle.load(fh)
                out.append(o if tag == "tr" else (t[1], o))
        return out

    if args.merge:
        outs = []
        for t in tasks:
            if not os.path.exists(t[-1]):
                raise SystemExit(f"[merge] pair {t[0]+1} is not finished ({t[-1]}); run the missing pairs first")
            with open(t[-1], "rb") as fh:
                outs.append(pickle.load(fh))
        R = finish(args, ctx, sw, outs, base, t_start, nw)
        finish_extras(args, R, load_done(extras_tr, "tr"), load_done(extras_rho, "rho"), f"qw1_hubbard_{ROWS}x{COLS}_results.xlsx")
        return
    main_outs, tr_outs, rho_outs, R, n_none = [], [], [], None, 0
    all_tasks = sub + extras
    if nw == 1:
        _init_worker(None, base)
        stream = map(solve_any, all_tasks)
    else:
        lock = mp.Lock()
        pool = mp.Pool(nw, initializer=_init_worker, initargs=(lock, base))
        stream = pool.imap_unordered(solve_any, all_tasks, chunksize=1)
    for res in stream:
        if res[0] == "main":
            if res[1] is None:
                n_none += 1
            else:
                main_outs.append(res[1])
        elif res[0] == "tr":
            tr_outs.append(res[1])
        elif res[0] == "rho":
            if res[2] is not None:
                rho_outs.append((res[1], res[2]))
            else:
                n_none += 1
        if R is None and len(main_outs) == len(sub) and len(sub) == npair:
            R = finish(args, ctx, sw, main_outs, base, t_start, nw)          # main figures + Excel as soon as the main pairs are done
    if nw > 1:
        pool.close(); pool.join()
    if n_none or len(main_outs) < len(sub):
        print(f"[stop] time limit reached: {max(n_none, len(sub) - len(main_outs))} pair(s)/task(s) unfinished, their state is saved -- "
              f"submit the same command again to resume", flush=True)
        if R is not None:
            finish_extras(args, R, tr_outs, rho_outs, f"qw1_hubbard_{ROWS}x{COLS}_results.xlsx")
        return
    if len(sub) < npair:
        print(f"[done] pairs {sub[0][0]+1}..{sub[-1][0]+1} finished; when all pairs are finished run again with --merge", flush=True)
        return
    finish_extras(args, R, tr_outs, rho_outs, f"qw1_hubbard_{ROWS}x{COLS}_results.xlsx")
    print(f"[done] all outputs in {os.getcwd()}", flush=True)


def _dense_erase_site(X, g):
    return erase_qubit(erase_qubit(X, 2 * g), 2 * g + 1)


def run_check(args):
    base = _base_dir(args)
    args.g_threads = args.g_threads or 1
    t0 = time.time()
    ctx = Ctx(base)
    print(f"[check] {ROWS}x{COLS}: {NQ} qubits, DIM {DIM}, {len(ctx.sec)} charge sectors, compressed size {ctx.d:,} (dense {DIM*DIM:,}), setup {time.time()-t0:.1f}s")
    rng = np.random.default_rng(1)
    # H block diagonal / hermitian
    Ht = (ctx.hop + 3.0 * ctx.hint).tocoo()
    print(f"[check] H(U=3): hermiticity {abs(Ht - Ht.T).max():.1e}; off-block max "
          f"{(np.abs(Ht.data) * (ctx.sec_id[Ht.row] != ctx.sec_id[Ht.col])).max():.1e}")
    small = NQ <= 12                                  # dense references (4^NQ arrays) only where they fit in memory
    v = rng.normal(size=ctx.d)
    if small:
        A = rng.normal(size=(DIM, DIM)); A = A + A.T
        c = to_pauli(A)
        print(f"[check] Pauli transform: round trip {np.abs(from_pauli(c) - A).max():.1e}, norm {abs((np.abs(c)**2).sum() - (A**2).sum()):.1e}")
        del A, c
        X = ctx.dense(v)
        err = max(np.abs(ctx.dense(ctx.erase(v, g)) - _dense_erase_site(X, g)).max() for g in range(ctx.G))
        print(f"[check] compressed site-erase maps vs dense erase_qubit: max difference {err:.1e}")
        tabs = build_categories()
        labels, catid, kfa, wta = tabs
        wt_dense = wta.astype(np.int64)
        inv_w = np.where(wt_dense > 0, 1.0 / np.maximum(wt_dense, 1), 0.0).reshape((4,) * NQ)
        ref = from_pauli(to_pauli(X) * inv_w).real
        print(f"[check] W^-1 (polynomial in the erase projectors) vs division in the Pauli basis: max difference {np.abs(ctx.dense(ctx.winv(v)) - ref).max():.1e} "
              f"(scale {np.abs(ref).max():.2f})")
        del X, ref
        idx = rng.choice(4 ** NQ, size=min(40000, 4 ** NQ), replace=False)
        bad = 0
        for n in idx:
            letters = np.unravel_index(int(n), (4,) * NQ)
            r = op_label(letters)
            if r is None:
                bad += int(catid[n] != -1 or kfa[n] != 0)
            else:
                bad += int(labels[catid[n]] != r[0] or kfa[n] != r[1])
            wd = sum(any(letters[q] > 0 for q in (2 * s, 2 * s + 1)) for s in range(N_SITES))
            bad += int(wta[n] != wd)
        print(f"[check] vectorised Pauli classification vs op_label on {len(idx)} random strings: {bad} mismatches; {len(labels)} fine operator classes")
        nc = len(labels)
        sel = catid >= 0
        cntd = np.bincount(kfa[sel].astype(np.int64) * nc + catid[sel], minlength=(ctx.G + 1) * nc)
        old = {}
        for key in np.flatnonzero(cntd):
            k, cid = divmod(int(key), nc)
            if k >= 1:
                old[(k, labels[cid])] = int(cntd[key])
        newc = class_counts()
        print(f"[check] class_counts (DP) vs counted strings: {sum(old.get(c) != newc.get(c) for c in set(old) | set(newc))} mismatches in {len(old)} classes")
    else:
        print("[check] dense references skipped for this size (4^NQ arrays); run the same code with --lattice 2x3 --check for them")
    # streamed Pauli diagnostics on a random symmetric A* and two ground states
    vs = 0.5 * (v + v[ctx.comp(ctx.ci, ctx.ri)])
    phis, E, g = ground_states(ctx, np.array([2.0, 3.0]))
    qtest = 0.37
    t1 = time.time()
    new = pauli_diagnostics(ctx, vs, phis[0], phis[1], qtest)
    print(f"[check] streamed diagnostics in {time.time()-t1:.1f}s: sum_k w_k = {new['wsum']:.12f}, sum_k W1_k/W1 = {new['qsum']/(1.0):.6f}")
    secw = np.zeros(ctx.G + 1)
    for (k, sid), (w, q) in new["sec"].items():
        secw[k] += w
    print(f"[check] sectors partition the classes: max |sum_sectors w - w_k| = {np.abs(secw[1:] - new['w_k']).max():.1e}")
    if small:
        Dr = np.outer(phis[1], phis[1]) - np.outer(phis[0], phis[0])
        ref = _dense_reference(ctx, ctx.dense(vs), Dr, qtest, tabs)
        dk = max(np.abs(ref[n] - new[n]).max() for n in ("w_k", "w_jw", "rw_k", "q_k"))
        ck = set(ref["cats"]) | set(new["cats"])
        dc = max(max(abs(ref["cats"].get(c, (0, 0))[0] - new["cats"].get(c, (0, 0))[0]),
                     abs(ref["cats"].get(c, (0, 0))[1] - new["cats"].get(c, (0, 0))[1])) for c in ck)
        same = np.array_equal(ref["coef_idx"], new["coef_idx"])
        dcoef = float(np.abs(ref["coef_val"] - new["coef_val"]).max()) if same else float("nan")
        print(f"[check] streamed vs dense diagnostics: w_k/w_jw/shares max diff {dk:.1e}; fine classes ({len(ck)}) max diff {dc:.1e}; "
              f"stored strings identical: {same}, max coefficient diff {dcoef:.1e}")
    # ADMM: short run, and resume from a saved state
    Cb, cs = pair_cb(ctx, phis[0], phis[1])
    sp_ = os.path.join(base, "_check_state.tmp")
    if os.path.exists(sp_):
        os.remove(sp_)
    tm = {}
    n1 = 40
    full = solve_qw1_admm(ctx, Cb, cs, max_iter=n1, timing=tm, g_threads=args.g_threads)
    solve_qw1_admm(ctx, Cb, cs, max_iter=20, state_path=sp_, ckpt_minutes=0.0, g_threads=args.g_threads)
    res = solve_qw1_admm(ctx, Cb, cs, max_iter=n1, state_path=sp_, g_threads=args.g_threads)
    os.remove(sp_)
    print(f"[check] resume from saved state: W1 {res['qw1']:.12f} vs uninterrupted {full['qw1']:.12f}")
    print(f"[check] {n1} iterations: {full['ms_per_iter']:.0f} ms/it  (sparse algebra {1e3*tm['sparse']/n1:.0f}, clips {1e3*tm['clip']/n1:.0f}, rest {1e3*tm['rest']/n1:.0f} ms)")
    n_long = 1500 if (ROWS, COLS) == (2, 2) else 200
    res = solve_qw1_admm(ctx, Cb, cs, max_iter=n_long, progress_every=n_long // 2, g_threads=args.g_threads)
    print(f"[check] pair U=2..3: W1 = {res['qw1']:.6f} after {res['n_iter']} it ({res['ms_per_iter']:.0f} ms/it); feasibility scale {res['feas_scale']:.4f}"
          + ("  (2x2 reference from the independent SU(2)xSU(2) block code: 0.225727)" if (ROWS, COLS) == (2, 2) else ""))
    print("CHECK DONE")


def run_bench(args):
    import resource
    base = _base_dir(args)
    args.g_threads = args.g_threads or 1
    t0 = time.time()
    ctx = Ctx(base)
    t_ctx = time.time() - t0
    phis, E, g = ground_states(ctx, np.array([float(args.u_min), float(args.u_min) + args.del_u]))
    Cb, cs = pair_cb(ctx, phis[0], phis[1])
    tm = {}
    res = solve_qw1_admm(ctx, Cb, cs, max_iter=args.bench, timing=tm, g_threads=args.g_threads)
    n = res["n_iter"]
    print(f"[bench] {ROWS}x{COLS}: setup {t_ctx:.1f}s;  {n} ADMM iterations in {res['wall']:.1f}s = {res['ms_per_iter']:.0f} ms/it "
          f"(sparse algebra {1e3*tm['sparse']/n:.0f}, eigenvalue clips {1e3*tm['clip']/n:.0f}, rest {1e3*tm['rest']/n:.0f} ms), g_threads={args.g_threads}, "
          f"BLAS threads={os.environ.get('OMP_NUM_THREADS')}")
    print(f"[bench] peak memory of this process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")
    for its in (400, 1500, 2400, 5500):
        print(f"[bench]   {its:5d} iterations -> {its * res['ms_per_iter'] / 3.6e6:.2f} h per pair")


def main():
    ap = argparse.ArgumentParser(description=f"QW1/A* of the half-filled {ROWS}x{COLS} Hubbard model, JW qubits, normalised Pauli basis.")
    ap.add_argument("--lattice", default=f"{ROWS}x{COLS}", help="ROWSxCOLS (default 2x3)")
    ap.add_argument("--u-min", type=float, default=U_MIN, dest="u_min")
    ap.add_argument("--u-max", type=float, default=U_MAX, dest="u_max")
    ap.add_argument("--del-u", type=float, default=DEL_U, dest="del_u")
    ap.add_argument("--admm-rho", type=float, default=ADMM_RHO_DEFAULT, dest="admm_rho")
    ap.add_argument("--tol-q", type=float, default=TOL_Q_DEFAULT, dest="tol_q")
    ap.add_argument("--tol-h", type=float, default=TOL_H_DEFAULT, dest="tol_h")
    ap.add_argument("--max-iter", type=int, default=MAX_ITER_DEFAULT, dest="max_iter")
    ap.add_argument("--n-workers", type=int, default=0, dest="n_workers", help="worker processes = U pairs in parallel (default 0 = automatic)")
    ap.add_argument("--g-threads", type=int, default=0, dest="g_threads", help="threads per pair over the lattice sites (default 0 = automatic)")
    ap.add_argument("--max-cores", type=int, default=56, dest="max_cores", help="never use more than this many cores (default 56)")
    ap.add_argument("--blas-threads", default=None, dest="blas_threads", help="BLAS threads per process (default 1)")
    ap.add_argument("--pairs", default=None, help="run only the pairs a:b of the sweep (0-based slice), e.g. 0:4 -- for several nodes")
    ap.add_argument("--merge", action="store_true", help="only merge the finished pair checkpoints (log, figures, Excel)")
    ap.add_argument("--hours", type=float, default=0.0, help="stop cleanly after this many hours (state of unfinished pairs is saved)")
    ap.add_argument("--ckpt-minutes", type=float, default=CKPT_MINUTES_DEFAULT, dest="ckpt_minutes")
    ap.add_argument("--progress", type=int, default=0, help="print a progress line every N iterations")
    ap.add_argument("--quick", action="store_true", help="smoke test: U = 1..4, step 1")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="time N ADMM iterations of the first pair, then exit")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--no-extras", action="store_true", dest="no_extras",
                    help="skip the revision add-on tasks (trace-norm shares, admm_rho scan of q_k); the spin-exchange probe is always done")
    args = ap.parse_args()
    if args.quick:
        args.u_min, args.u_max, args.del_u = 1.0, 4.0, 1.0
    if args.check:
        run_check(args)
    elif args.bench:
        run_bench(args)
    else:
        run(args)


if __name__ == "__main__":
    mp.freeze_support()
    main()
