"""
Quantum Wasserstein-1 (QW1) / A* diagnostics for the Heisenberg model on the 2x4 lattice
-- ground state (T = 0), spatial exchange-anisotropy sweep  lambda = Jy/Jx,  FULL 2^8 Hilbert space
==================================================================================================
(2x4 = 8 spins, rows x columns, Jx along the rows, Jy along the columns.  Sibling scripts: identical except for the LATTICE constant.)

MODEL
-----
    H = Jx * sum_{horizontal NN bonds} S_i.S_j  +  Jy * sum_{vertical NN bonds} S_i.S_j
        + J2 * sum_{diagonal NNN bonds} S_i.S_j,        S_i.S_j = SxSx + SySy + SzSz,  hbar = 1,  S = sigma/2.
    J1 = Jx = 1 (fixed),  Jy = lambda * J1,  J2 fixed per sweep.   lambda is swept LOGARITHMICALLY.

Lattice (open boundaries), site s = r*COLS + c, r = row, c = column, site 0 = most significant bit.
Pair classes used for operator categories:  NN-x (horizontal), NN-y (vertical), NNN (diagonal), far.
Spin-1/2 sites are qubits: Pauli matrices act directly (no JW).

TWO SWEEPS (always both, drawn together in every plot)
------------------------------------------------------
    sweep A : J2 = 0                       -> solid lines, filled markers
    sweep B : J2 = J2_NONZERO              -> dashed lines, open markers   (default 0.5)
Ground states that are degenerate (gap < 1e-8, e.g. a spin-S>0 multiplet) are detected and EXCLUDED automatically
(everything up to the last degenerate lambda), exactly as in the 2x2/2x3/2x4 script.

WHAT THE FILE DOES  (same maths as QW1_Astar_Heisenberg.py, SU(2)-block solver)
------------------------------------------------------------------------------
  1. Ground state rho(lambda) = |psi0><psi0| from the SU(2) block Hamiltonian (Schur-Weyl / Young orthogonal form):
     S_i.S_j = P_ij/2 - 1/4, P_ij = permutation of sites i,j; one m_S x m_S matrix per total spin S.  The singlet
     ground state is a vector phi of length m_0 (N=8: 14, N=12: 132, N=16: 1430) -- no 2^N x 2^N matrix is built.
  2. QW1(rho_i, rho_i+1) and the dual-optimal witness A*_{i,i+1} for ADJACENT lambda pairs, consensus ADMM
     (De Palma-Marvian-Trevisan-Lloyd, arXiv:2009.04469, Prop. 9), every pair solved from zero, every operator stored
     as its SU(2) blocks (iterates identical to the Pauli-basis solver; no symmetry is imposed on A* beyond the one the
     ADMM iteration preserves anyway).   A* = sum_alpha c_alpha G_alpha,  G_alpha = P_alpha / 2^(N/2)  (Pauli strings
     with an even number of Y).  A* is drawn at the geometric pair midpoint.
  3. Diagnostics per pair, computed immediately and then discarded (the 4^N coefficient vector is never stored):
     locality weights w_k (total and per category), per-category Delta-rho weight and QW1 contribution, and the
     k = 4, 4-flip strings (XXXX, XXYY, ... on every 4-subset of sites) with their coefficients and weights.

CONVERGENCE OF A*
-----------------
  W1 is flat along the optimal face of the dual, so A* is not unique and ADMM stopped on the W1 value alone returns different
  face points for different starts (zigzag of G_AB, w_k, w4 from pair to pair).  The ADMM therefore stops only when W1 AND the dual
  operator H are stationary over 50 iterations (--tol-q 2e-6, --tol-h 1e-4), which fixes the A* to the accuracy given by these tolerances.
  Work is split into one task per (sweep, adjacent lambda pair), each started from zero (a warm start saves only ~10% of the
  iterations and makes the result depend on the chain), over ONE process pool (--n-workers, default: the scheduler's CPU allocation
  (SLURM_* variables), else the CPUs this process may use; the number and its source are printed).  Every finished pair is
  checkpointed to _checkpoints_<RxC>/ next to the script and skipped on restart.

OUTPUTS (vector PDF in heisenberg_out_2x4/ next to this script)
-------------------------------------------------------------------
  fig1_qw1_chi (W1 | chi), fig5_locality_all, final_figures/all_ops_* (combined per-k), fig6_category_contributions,
  fig7_plaquette_correlations (G_AB of the k=4 4-flip plaquette operators Q_A), fig8_w4_flip_plaquette_vs_other,
  fig9_w4_plaq_admm_rho (J2=0: k=4 4-flip plaquette weight for admm_rho a = 0.001, 0.01, 0.1, 1; run after the primary sweep),
  qw1_2x4_results.xlsx   (incl. Plaq_* sheets, sheet w4plaq_vs_admm_rho)

HOW TO RUN
----------
   python QW1_Astar_Heisenberg_2x4.py                  # full run (both sweeps)
   python QW1_Astar_Heisenberg_2x4.py --quick          # smoke test (7 lambda points)
   python QW1_Astar_Heisenberg_2x4.py --check          # block algebra vs dense matrices, then exit
   python QW1_Astar_Heisenberg_2x4.py --n-workers 12   # fewer worker processes (less memory)
Measured here (1 thread): ~1.45 s per ADMM iteration at N = 12; a pair needs ~700-2500 iterations (slowest at large lambda).
Progress lines are printed every PROGRESS_EVERY iterations -- if they are far slower than ~1.5 s/iteration, check for BLAS
thread oversubscription (this script forces 1 BLAS thread per worker; QW1_BLAS_THREADS overrides).
Memory: every worker holds the dense SU(2) isometry (2^N x 2^N doubles) and, during the diagnostics, a 4^N tensor.

FINAL FIGURES (vector PDF only -- this script writes NO PNG files)
------------------------------------------------------------------
    All figures are PDF.  At the end of a run (and with --figures-only, which needs no computation) the manuscript figures are written to
    <outdir>/final_figures/ from the result workbooks of every lattice found there: bonds_gap, gab_combined (G*_AB), all_ops_<lat>_{heis,hub}
    (the former per-k figures fig5b_locality_k<k> combined: one row per k, panels split by magnitude, one common legend), fig7b/c/d (r_AB),
    fig5_3x4_dk_qk_qtr, fig6_heisenberg_types_3x4, fig6_hubbard_types, fig6_combined_types.  Fonts >= 7 pt at the printed size (7 in wide).

"""

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = os.environ.get("QW1_BLAS_THREADS", "1")   # forced: a cluster-exported OMP_NUM_THREADS=N would
                                                                 # oversubscribe N threads x every pool worker

import time
import pickle
import hashlib
from collections import deque
import argparse
import multiprocessing as mp
from functools import reduce, lru_cache
from math import comb
from itertools import product, combinations
import numpy as np
import pandas as pd
from scipy.linalg import eigh as scipy_eigh, null_space
import scipy.sparse as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.ticker import MaxNLocator

# =========================================================================
# >>> EDIT HERE: LATTICE, MODEL AND SWEEP <<<
# =========================================================================
LATTICE = (2, 4)             # (rows, columns)
LAM_MIN = 0.02                  # lambda = Jy/Jx, log-spaced from LAM_MIN to LAM_MAX (symmetric about lambda = 1)
LAM_MAX = 50.0
N_LAM = 51                      # number of lambda points (odd -> lambda = 1 is a grid node); 50 adjacent pairs per sweep
J1 = 1.0                        # Jx = J1; Jy = lambda*J1
J2_NONZERO = 0.5                # J2 of sweep B (sweep A is always J2 = 0)
LAM_ISO = 1.0                   # isotropic lattice (marked in plots)
ISO_COLOR = "#B2182B"
K_FLIP_SELECT = 4               # k of the selected "all-flip" category saved to Excel (k = f = 4)
# =========================================================================

ADMM_RHO_DEFAULT = 0.01
TOL_Q_DEFAULT = 2e-6            # stopping: relative change of the QW1 value over STOP_WINDOW_ITERS iterations ...
TOL_H_DEFAULT = 1e-4            # ... AND relative change of the witness H over the same window (fixed at 1e-4)
MAX_ITER_DEFAULT = 60000        # iteration cap per pair (raised from 10000: tol_h = 1e-4 can need > 10000 iterations at large lambda)
PROGRESS_EVERY = 500            # print a progress line every this many ADMM iterations (per worker)

# --- admm_rho sweep (diagnostic figure fig9_w4_plaq_admm_rho; J2 = 0 only; run AFTER the primary sweep) ---
RHO_VALUES = (0.001, 0.01, 0.1, 1.0)   # 0.01 = ADMM_RHO_DEFAULT: reused from the full sweep, not recomputed
RHO_PAIR_FRACTION = 0.5                # fraction of the full-sweep lambda pairs used for the other rho values (ends included)
RHO_MIN_CONV = 0.9                     # a=0.001 is dropped from the figure if fewer than this fraction of its pairs converged
RHO_MAX_WORKERS = 56                   # core limit of the sbatch (one node of nandaq)
STOP_CHECK_EVERY = 10
STOP_WINDOW_ITERS = 50
STOP_MIN_ITERS = 60
CG_TOL = 1e-9                   # relative residual of the H-update (conjugate gradient on the SU(2) blocks)
DEG_TOL = 1e-8                  # ground-state gap below this = degenerate
SU2_CYCLE_BYTES = 4e8           # dense cycle matrices (fast erase maps) are cached while they fit in this budget
ISOMETRY_MAX_N = 12             # the dense isometry / Pauli diagnostics need a 2^N x 2^N matrix: N <= 12

SWEEP_COLORS = ["#0072B2", "#D55E00"]          # single-series plots: J2 = 0 / J2 != 0
SWEEP_MARKERS = ["o", "s"]
SERIES_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
                 "#000000", "#882255", "#44AA99", "#999933", "#117733", "#AA4499",
                 "#661100", "#6699CC", "#DDCC77", "#888888", "#332288", "#CC6677", "#AA7744", "#4477AA"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "*",
                  "d", "H", "8", "+", "x", "1", "2", "3"]   # 20 entries: 12 classes (2x4), 16 (2x6, 3x4), 20 (4x4)
DASHED = (0, (4, 2))




def configure_plot_style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
        "axes.labelsize": 11.5, "axes.titlesize": 10.5, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "lines.linewidth": 1.3, "lines.markersize": 4,
        "axes.grid": False,
    })


configure_plot_style()


def _savefig(fig, stem):
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)


# =========================================================================
# PART 1 -- LATTICE, OPERATOR CLASSES
# =========================================================================
D_SITE = 2
ROWS = COLS = N_SITES = DIM = 0
BONDS_X = BONDS_Y = BONDS_D = []
PAIR_CLASS = {}
_CFG = None
_BASIS_CACHE = {}
_PERM_FWD = None


def configure_lattice(rows, cols):
    """Set all lattice-dependent module globals."""
    global ROWS, COLS, N_SITES, DIM, BONDS_X, BONDS_Y, BONDS_D, PAIR_CLASS, _CFG, _COORDS
    global _PERM_FWD
    if _CFG == (rows, cols):
        return
    ROWS, COLS = rows, cols
    N_SITES = ROWS * COLS
    assert N_SITES % 2 == 0, "the SU(2) block algebra needs an even number of spins"
    DIM = D_SITE ** N_SITES
    _COORDS = [(s // COLS, s % COLS) for s in range(N_SITES)]
    BONDS_X = [(s, s + 1) for s in range(N_SITES) if s % COLS < COLS - 1]
    BONDS_Y = [(s, s + COLS) for s in range(N_SITES) if s // COLS < ROWS - 1]
    BONDS_D = []
    for r in range(ROWS - 1):
        for c in range(COLS - 1):
            s = r * COLS + c
            BONDS_D += [(s, s + COLS + 1), (s + 1, s + COLS)]
    PAIR_CLASS = {}
    for i in range(N_SITES):
        for j in range(i + 1, N_SITES):
            dr, dc = abs(_COORDS[i][0] - _COORDS[j][0]), abs(_COORDS[i][1] - _COORDS[j][1])
            cl = {(0, 1): "NN-x", (1, 0): "NN-y", (1, 1): "NNN"}.get((dr, dc), "far")
            PAIR_CLASS[(i, j)] = PAIR_CLASS[(j, i)] = cl
    n = N_SITES
    _PERM_FWD = [i for pair in zip(range(n), range(n, 2 * n)) for i in pair]
    _CFG = (rows, cols)
    _BASIS_CACHE.clear()


def LATS():
    return rf"${ROWS}\times{COLS}$"


def pair_class(i, j):
    return PAIR_CLASS[(i, j)]


def build_locality_categories():
    """Coarse categories that PARTITION the traceless strings (used for locality, category contributions)."""
    def kl_ising(k):
        return {1: r"on-site $S^z_i$", 2: r"two-spin $S^z_iS^z_j$",
                3: r"three-spin $S^z_iS^z_jS^z_k$"}.get(k, rf"{k}-spin $S^z$ string")

    def kl_flip1(k):
        return {1: r"$S^x_i$", 2: r"$S^x_iS^z_j$"}.get(k, rf"$S^x_i$ dressed by {k-1} $S^z$")

    def kl_flip2(k):
        return r"$S^+_iS^-_j$ + h.c. (XX,YY)" if k == 2 else rf"exchange $\times\,(S^z)^{{{k-2}}}$"

    def kl_flipf(f):
        return lambda k: rf"{f}-spin flip" if k == f else rf"{f}-spin flip $\times\,(S^z)^{{{k-f}}}$"

    cats = [("ising", dict(title=r"Ising-type, $S^z$-diagonal ($f=0$)", slug="ising_Sz", tag=r"\mathrm{Ising}",
                           kl=kl_ising)),
            ("flip1", dict(title=r"Single flip: $S^x_i$ dressed by $S^z$ ($f=1$)", slug="single_flip_Sx",
                           tag=r"\mathrm{flip1}", kl=kl_flip1))]
    nice = {"NN-x": "NN-x bond", "NN-y": "NN-y bond", "NNN": "diagonal NNN bond",
            "far": r"far pair ($\geq2$ columns)"}
    for bt in ("NN-x", "NN-y", "NNN", "far"):
        if any(c == bt for c in PAIR_CLASS.values()):
            cats.append((f"flip2_{bt}", dict(title=rf"Two-spin exchange on a {nice[bt]} ($f=2$)",
                                             slug=f"exchange_{bt.replace('-', '')}",
                                             tag=r"\mathrm{exch,%s}" % bt.replace("-", ""), kl=kl_flip2)))
    for f in range(3, N_SITES + 1):
        cats.append((f"flip{f}", dict(title=rf"{f}-spin flip ($f={f}$)", slug=f"{f}_flip", tag=rf"\mathrm{{flip{f}}}",
                                      kl=kl_flipf(f))))
    return cats


def get_basis():
    """Per-string class tables over the (4,)*N Pauli tensor (letters I,X,Y,Z; site 0 = first axis), cached.
    bin_idx = k * n_cls + class index (uint16), valid = even number of Y and k >= 1, sign = (-1)^(#Y/2),
    counts[(key,k)] = number of strings (even # of Y) in that (category, k) cell -- the n shown in the legends."""
    if "b" in _BASIS_CACHE:
        return _BASIS_CACHE["b"]
    n = N_SITES
    loc_cats = build_locality_categories()
    keys = [k for k, _ in loc_cats]
    kidx = {k: i for i, k in enumerate(keys)}
    ncls = len(keys)
    pc = np.array([bin(i).count("1") for i in range(1 << n)], dtype=np.uint8)

    def code(tbl):
        c = np.zeros((), dtype=np.uint16)
        tbl = np.asarray(tbl, dtype=np.uint16)
        for _ in range(n):
            c = (c[..., None] << 1) | tbl
        return c

    nonid = code([0, 1, 1, 1]); flip = code([0, 1, 1, 0]); ycode = code([0, 0, 1, 0])
    kk = pc[nonid]; del nonid
    ny = pc[ycode]; del ycode
    classmap = np.zeros(1 << n, dtype=np.uint16)
    for cval in range(1 << n):
        f = int(pc[cval])
        if f == 0:
            key = "ising"
        elif f == 1:
            key = "flip1"
        elif f == 2:
            sites = [n - 1 - b for b in range(n) if (cval >> b) & 1]
            key = f"flip2_{pair_class(*sorted(sites))}"
        else:
            key = f"flip{f}"
        classmap[cval] = kidx[key]
    cls = classmap[flip]; del flip
    valid = ((ny & 1) == 0) & (kk > 0)
    sign = (1 - 2 * ((ny >> 1) & 1)).astype(np.int8)
    bin_idx = (kk.astype(np.uint16) * ncls + cls).astype(np.uint16)
    nb = (n + 1) * ncls
    cnt = np.bincount(bin_idx[valid], minlength=nb).reshape(n + 1, ncls)
    counts = {(key, k): int(cnt[k, kidx[key]]) for key in keys for k in range(1, n + 1)}
    count_k = {k: int(cnt[k].sum()) for k in range(1, n + 1)}
    B = dict(loc_cats=loc_cats, loc_keys=keys, kidx=kidx, ncls=ncls, bin_idx=bin_idx.reshape(-1),
             valid=valid.reshape(-1), sign=sign.reshape(-1), cls=cls.reshape(-1), kk=kk.reshape(-1),
             counts=counts, count_k=count_k, nbins=nb)
    _BASIS_CACHE["b"] = B
    return B


# ---- Pauli tensor of a dense real symmetric operator (real arithmetic; Y' = m01 - m10, sign (-1)^(#Y/2) added later)
_TR_REAL = np.array([[1.0, 0, 0, 1], [0, 1, 1, 0], [0, 1, -1, 0], [1, 0, 0, -1]])   # rows I, X, Y', Z of (m00,m01,m10,m11)


def _transform_sites(T, M):
    for ax in range(N_SITES):
        T = np.moveaxis(np.tensordot(M, T, axes=([1], [ax])), 0, ax)
    return T


def pauli_tensor(X):
    """c_a = Tr[G_a X] without the (-1)^(#Y/2) sign, as a (4,)*N tensor (flattened view returned).
    G_a = P_a / 2^(N/2).  Odd-Y entries vanish for real symmetric X and are masked by B['valid']."""
    n = N_SITES
    T = np.asarray(X).reshape((D_SITE,) * (2 * n)).transpose(_PERM_FWD).reshape((4,) * n)
    T = _transform_sites(T, _TR_REAL)
    T = np.ascontiguousarray(T).reshape(-1)
    T *= 1.0 / np.sqrt(DIM)
    return T


def signed_valid(T, B):
    """Coefficients with the Pauli sign applied and odd-Y / identity entries zeroed (in place)."""
    T *= B["sign"]
    T[~B["valid"]] = 0.0
    return T


# =========================================================================
# PART 2 -- SU(2) BLOCK ALGEBRA (Schur-Weyl, Young orthogonal form)
# =========================================================================
# (Tr S_N irreps (N-b, b) of two-row shape, Young's orthogonal form.)  See QW1_Astar_Heisenberg.py PART 4b for the theory.
# Operator space: sum_S m_S^2 = Catalan(N) numbers.  Inner product  <X,Y> = sum_S (2S+1) tr(X_S Y_S).
_SU2_FRAMES = {}


@lru_cache(None)
def _young_basis(a, b):
    """Standard Young tableaux of the two-row shape (a, b), as row labels (0/1) of the letters 1..a+b."""
    out = []

    def rec(seq, n0, n1):
        if n0 == a and n1 == b:
            out.append(tuple(seq))
            return
        if n0 < a:
            seq.append(0); rec(seq, n0 + 1, n1); seq.pop()
        if n1 < b and n1 < n0:
            seq.append(1); rec(seq, n0, n1 + 1); seq.pop()

    rec([], 0, 0)
    return out


@lru_cache(None)
def _young_index(a, b):
    return {s: i for i, s in enumerate(_young_basis(a, b))}


@lru_cache(None)
def _young_T(a, b, k):
    """Young orthogonal form of the adjacent transposition (k k+1) (0-indexed) on the irrep (a, b): sparse, symmetric."""
    B, idx = _young_basis(a, b), _young_index(a, b)
    rows, cols, vals = [], [], []
    for i, seq in enumerate(B):
        cnt, cont = [0, 0], []
        for r in seq:
            cont.append(cnt[r] - r)
            cnt[r] += 1
        rho = cont[k + 1] - cont[k]
        rows.append(i); cols.append(i); vals.append(1.0 / rho)
        if seq[k] != seq[k + 1]:
            s2 = list(seq); s2[k], s2[k + 1] = s2[k + 1], s2[k]
            j = idx.get(tuple(s2))
            if j is not None:
                rows.append(i); cols.append(j); vals.append(np.sqrt(1.0 - 1.0 / rho ** 2))
    m = len(B)
    return sps.csr_matrix((vals, (rows, cols)), shape=(m, m))


def _contents(seq):
    cnt, cont = [0, 0], []
    for r in seq:
        cont.append(cnt[r] - r)
        cnt[r] += 1
    return tuple(cont)


def _transposition_chain(i, j):
    """Adjacent transpositions whose product is the transposition (i j), i < j."""
    up = list(range(i, j - 1))
    return up + [j - 1] + up[::-1]


def _multiplicity(a, b):
    return comb(a + b, b) - (comb(a + b, b - 1) if b > 0 else 0)


def _safe_eigh(blk, vectors=True):
    """Batched symmetric eigendecomposition that survives LAPACK non-convergence.  Non-finite entries (diverged ADMM
    iterate) are zeroed so the solver can continue."""
    try:
        return np.linalg.eigh(blk) if vectors else (np.linalg.eigvalsh(blk), None)
    except np.linalg.LinAlgError:
        pass
    blk = np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)
    flat = blk.reshape(-1, blk.shape[-2], blk.shape[-1])
    W = np.empty(flat.shape[:2]); V = np.empty(flat.shape)
    for i, b in enumerate(flat):
        for drv in ("ev", "evr", "evd"):
            try:
                W[i], V[i] = scipy_eigh(b, driver=drv, check_finite=False)
                break
            except Exception:
                continue
        else:
            W[i], V[i] = scipy_eigh(b + 1e-12 * np.eye(b.shape[0]) * (1 + np.abs(b).max()), driver="ev",
                                    check_finite=False)
    return W.reshape(blk.shape[:-1]), V.reshape(blk.shape)


class SU2Blocks:
    """Block algebra of the SU(2)-invariant operators on N qubits (N even) and (optionally) the isometry to 2^N."""

    def __init__(self, N, dense=True):
        assert N % 2 == 0 and N >= 2
        self.N = N
        self.sh = [(N - b, b) for b in range(N // 2 + 1)]
        self.m = [_multiplicity(*s) for s in self.sh]
        self.w = np.array([a - b + 1 for a, b in self.sh], float)             # 2S+1
        self.off = np.concatenate([[0], np.cumsum([m * m for m in self.m])])
        self.D = int(self.off[-1])                                            # Catalan(N)
        self.wvec = np.concatenate([np.full(m * m, w) for m, w in zip(self.m, self.w)])
        self.shm = [(N - 1 - b, b) for b in range((N - 1) // 2 + 1)]
        self.mm = [_multiplicity(*s) for s in self.shm]
        self.offm = np.concatenate([[0], np.cumsum([m * m for m in self.mm])])
        self.Dm = int(self.offm[-1])
        self.groups = []                                                      # branching (N sites) -> (N-1 sites)
        for k, (a, b) in enumerate(self.sh):
            for r in (0, 1):
                mu = (a - 1, b) if r == 0 else (a, b - 1)
                if (r == 0 and a - 1 < b) or (r == 1 and b == 0):
                    continue
                pos = np.array([i for i, s in enumerate(_young_basis(a, b)) if s[-1] == r], dtype=np.int64)
                if pos.size:
                    self.groups.append((k, self.shm.index(mu), pos, (a - b + 1) / (mu[0] - mu[1] + 1)))
        self._I = None
        self._cyc = {}
        self._cyc_ok = sum(self.m[k] ** 2 for k in range(len(self.m))) * (N - 1) * 8 < SU2_CYCLE_BYTES
        self.k0 = N // 2                                                      # block index of the singlet (S = 0)
        self.Y = None
        self._H = None
        if dense:
            self._build_isometry()

    # ---------------- vectors <-> block views
    def views(self, v):
        return [v[self.off[k]:self.off[k + 1]].reshape(m, m) for k, m in enumerate(self.m)]

    def views_m(self, v):
        return [v[self.offm[k]:self.offm[k + 1]].reshape(m, m) for k, m in enumerate(self.mm)]

    def identity(self):
        if self._I is None:
            v = np.zeros(self.D)
            for V in self.views(v):
                np.fill_diagonal(V, 1.0)
            self._I = v
        return self._I

    def dot(self, x, y):
        return float(np.dot(self.wvec * x, y))

    # ---------------- erase maps
    def _trace_last(self, v):
        out = np.zeros(self.Dm)
        O, X = self.views_m(out), self.views(v)
        for k, j, pos, fac in self.groups:
            O[j] += fac * X[k][np.ix_(pos, pos)]
        return out

    def _embed_last(self, vm):
        out = np.zeros(self.D)
        O, K = self.views(out), self.views_m(vm)
        for k, j, pos, fac in self.groups:
            O[k][np.ix_(pos, pos)] = K[j]
        return out

    def _cycle_matrix(self, k, s):
        """Dense C = T_(N-2) ... T_s on block k (moves site s to the last position), cached."""
        key = (k, s)
        if key not in self._cyc:
            a, b = self.sh[k]
            C = np.eye(self.m[k])
            for t in range(s, self.N - 1):
                C = _young_T(a, b, t) @ C
            self._cyc[key] = C
        return self._cyc[key]

    def _cycle(self, v, s, forward):
        out = np.empty_like(v)
        for k, ((a, b), m) in enumerate(zip(self.sh, self.m)):
            X = v[self.off[k]:self.off[k + 1]].reshape(m, m)
            if self._cyc_ok:
                C = self._cycle_matrix(k, s)
                Z = C @ X @ C.T if forward else C.T @ X @ C
            else:
                order = list(range(s, self.N - 1))
                order = order if forward else order[::-1]
                Y = X
                for t in order:
                    Y = _young_T(a, b, t) @ Y
                Z = Y.T
                for t in order:
                    Z = _young_T(a, b, t) @ Z
                Z = Z.T
            out[self.off[k]:self.off[k + 1]] = Z.reshape(-1)
        return out

    def E(self, v, s):
        """E_s(X) = 1_s/2 (x) Tr_s X."""
        last = 0.5 * self._embed_last(self._trace_last(self._cycle(v, s, True) if s < self.N - 1 else v))
        return self._cycle(last, s, False) if s < self.N - 1 else last

    def W(self, v):
        out = np.zeros_like(v)
        for s in range(self.N):
            out += v - self.E(v, s)
        return out

    def Winv(self, R, x0=None, tol=CG_TOL):
        """Solve W h = R on the complement of the identity (CG: W has the integer spectrum {0,2,...,N})."""
        I = self.identity()
        nI = self.dot(I, I)
        R = R - (self.dot(R, I) / nI) * I
        if x0 is None:
            x, r = np.zeros_like(R), R.copy()
        else:
            x = x0 - (self.dot(x0, I) / nI) * I
            r = R - self.W(x)
        p = r.copy()
        rs = self.dot(r, r)
        r0 = np.sqrt(self.dot(R, R)) + 1e-300
        for _ in range(self.N + 2):
            if np.sqrt(rs) < tol * r0:
                break
            Wp = self.W(p)
            al = rs / self.dot(p, Wp)
            x += al * p
            r -= al * Wp
            rs_new = self.dot(r, r)
            p = r + (rs_new / rs) * p
            rs = rs_new
        return x

    # ---------------- batched eigenvalue operations on (N, D) stacks
    def clip(self, Z, radius):
        out = np.empty_like(Z)
        for k, m in enumerate(self.m):
            blk = Z[:, self.off[k]:self.off[k + 1]].reshape(Z.shape[0], m, m)
            blk = 0.5 * (blk + blk.transpose(0, 2, 1))
            w, U = _safe_eigh(blk)
            w = np.clip(w, -radius, radius)
            out[:, self.off[k]:self.off[k + 1]] = ((U * w[:, None, :]) @ U.transpose(0, 2, 1)).reshape(Z.shape[0], m * m)
        return out

    def opnorms(self, Z):
        mx = np.zeros(Z.shape[0])
        for k, m in enumerate(self.m):
            blk = Z[:, self.off[k]:self.off[k + 1]].reshape(Z.shape[0], m, m)
            w = _safe_eigh(0.5 * (blk + blk.transpose(0, 2, 1)), vectors=False)[0]
            mx = np.maximum(mx, np.abs(w).max(axis=1))
        return mx

    # ---------------- Heisenberg Hamiltonian in the blocks:  S_i.S_j = P_ij/2 - 1/4
    def perm_matrix(self, k, i, j):
        """Dense Young-orthogonal matrix of the site transposition (i j) on block k."""
        a, b = self.sh[k]
        R = np.eye(self.m[k])
        for t in _transposition_chain(i, j):
            R = _young_T(a, b, t) @ R
        return R

    def bond_sum(self, k, bonds):
        """sum over bonds of S_i.S_j on block k (m_k x m_k)."""
        m = self.m[k]
        out = np.zeros((m, m))
        for (i, j) in bonds:
            out += 0.5 * self.perm_matrix(k, i, j) - 0.25 * np.eye(m)
        return out

    def hamiltonian_pieces(self):
        """Per block: (H_x, H_y, H_d) = sums of S_i.S_j over horizontal / vertical / diagonal bonds."""
        if self._H is None:
            self._H = [(self.bond_sum(k, BONDS_X), self.bond_sum(k, BONDS_Y), self.bond_sum(k, BONDS_D))
                       for k in range(len(self.m))]
        return self._H

    # ---------------- dense isometry (N <= ISOMETRY_MAX_N)
    def _build_isometry(self):
        """Y_{S,M}: 2^N x m_S isometries with  1_{V_S} (x) X_S  ->  sum_M Y_{S,M} X_S Y_{S,M}^T.
        Highest-weight vectors (kernel of S^+ in the sector with b down spins) are rotated to Young's orthogonal
        basis through the joint eigenvectors of the Jucys-Murphy elements X_j = sum_{i<j} (i j); signs are fixed so that
        every adjacent transposition equals the Young matrix exactly; then lowered with S^-."""
        N = self.N
        dim = 1 << N
        ar = np.arange(dim)
        ones = np.array([bin(i).count("1") for i in range(dim)])               # number of 1-bits = down spins
        rows, cols = [], []
        for s in range(N):
            mask = 1 << (N - 1 - s)
            idx = ar[(ar & mask) != 0]
            rows.append(idx ^ mask); cols.append(idx)                          # S^+ : down -> up on site s
        Sp = sps.csr_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(dim, dim))
        Sm = Sp.T.tocsr()

        def swap_perm(i, j):
            bi, bj = 1 << (N - 1 - i), 1 << (N - 1 - j)
            sw = ar.copy()
            differ = ((ar & bi) != 0) != ((ar & bj) != 0)
            sw[differ] = ar[differ] ^ (bi | bj)
            return sw

        swaps = {}
        rng = np.random.default_rng(12345)
        self.Y = []
        for kb, ((a, b), m) in enumerate(zip(self.sh, self.m)):
            sec = np.nonzero(ones == b)[0]                                     # sector with b down spins
            if b == 0:
                Bk = np.eye(len(sec))
            else:
                low = np.nonzero(ones == b - 1)[0]
                Bk = null_space(Sp[low][:, sec].toarray())
            assert Bk.shape[1] == m, (Bk.shape, m)

            def Rk(i, j):
                if (i, j) not in swaps:
                    swaps[(i, j)] = np.searchsorted(sec, swap_perm(i, j)[sec])
                Bp = np.empty_like(Bk); Bp[swaps[(i, j)]] = Bk
                return Bk.T @ Bp

            if m == 1:
                E = np.ones((1, 1))
            else:
                swaps.clear()
                XJ = []
                for j in range(1, N):
                    Xj = np.zeros((m, m))
                    for i in range(j):
                        Xj += Rk(i, j)
                    XJ.append(0.5 * (Xj + Xj.T))
                tabs = _young_basis(a, b)
                content_index = {_contents(t)[1:]: n for n, t in enumerate(tabs)}
                assert len(content_index) == m
                for attempt in range(5):
                    lam = rng.uniform(1.0, 2.0, size=N - 1)
                    M = sum(l * X for l, X in zip(lam, XJ))
                    _, V = np.linalg.eigh(M)
                    E = np.zeros((m, m)); seen = set(); ok = True
                    for c in range(m):
                        v = V[:, c]
                        cont = tuple(int(round(float(v @ X @ v))) for X in XJ)
                        resid = max(float(np.linalg.norm(X @ v - cc * v)) for X, cc in zip(XJ, cont))
                        n_t = content_index.get(cont)
                        if resid > 1e-8 or n_t is None or n_t in seen:
                            ok = False
                            break
                        seen.add(n_t); E[:, n_t] = v
                    if ok:
                        break
                else:
                    raise RuntimeError("Jucys-Murphy diagonalisation failed")
                # sign gauge: all adjacent transpositions must equal the Young matrices
                Rraw = [E.T @ Rk(t, t + 1) @ E for t in range(N - 1)]
                Rref = [_young_T(a, b, t).toarray() for t in range(N - 1)]
                d = np.zeros(m); d[0] = 1.0; todo = [0]
                while todo:
                    i = todo.pop()
                    for t in range(N - 1):
                        for j in np.nonzero(np.abs(Rref[t][i]) > 1e-12)[0]:
                            if j != i and d[j] == 0:
                                d[j] = d[i] * np.sign(Rraw[t][i, j] / Rref[t][i, j])
                                todo.append(j)
                assert np.all(d != 0)
                E = E * d[None, :]
                for t in range(N - 1):
                    assert np.allclose(E.T @ Rk(t, t + 1) @ E, Rref[t], atol=1e-8), "Young basis construction failed"
            Wfull = np.zeros((dim, m))
            Wfull[sec] = Bk @ E                                                # highest-weight vectors, Young basis
            V = Wfull
            for n in range(a - b + 1):                                         # lower with S^-
                nrm = np.linalg.norm(V, axis=0)
                assert np.allclose(nrm, nrm[0]) and nrm[0] > 1e-12
                self.Y.append((kb, V / nrm[0]))
                V = Sm @ V
        chk = sum(Y @ Y.T for _, Y in self.Y)
        assert np.allclose(chk, np.eye(dim), atol=1e-9), "SU(2) isometry is not complete"

    def to_dense(self, v):
        """Dense 2^N x 2^N operator  sum_S sum_M Y_{S,M} X_S Y_{S,M}^T."""
        assert self.Y is not None
        X = np.zeros((1 << self.N,) * 2)
        V = self.views(v)
        for k, Y in self.Y:
            X += (Y @ V[k]) @ Y.T
        return X

    def to_blocks(self, Xd):
        """Projection of a dense operator onto the SU(2)-invariant subspace; returns (blocks, relative residual)."""
        assert self.Y is not None
        v = np.zeros(self.D)
        V = self.views(v)
        for k, Y in self.Y:
            V[k] += Y.T @ Xd @ Y / self.w[k]
        for Vk in V:
            Vk[:] = 0.5 * (Vk + Vk.T)
        den = np.linalg.norm(Xd)
        return v, (float(np.linalg.norm(Xd - self.to_dense(v)) / den) if den > 0 else 0.0)

    def singlet_state(self, phi):
        """Dense 2^N vector of the singlet whose multiplicity-space vector (Young basis) is phi."""
        for k, Y in self.Y:
            if k == self.k0:
                return Y @ phi
        raise RuntimeError("no singlet block")


def get_blocks():
    N = N_SITES
    if N not in _SU2_FRAMES:
        _SU2_FRAMES[N] = SU2Blocks(N, dense=(N <= ISOMETRY_MAX_N))
    return _SU2_FRAMES[N]


# =========================================================================
# PART 3 -- GROUND STATES FROM THE BLOCK HAMILTONIAN
# =========================================================================
def ground_states(lams, J2):
    """Pure ground states rho = |psi0><psi0| for every lambda, in the SU(2) blocks: rho = 1_{V_0} (x) phi phi^T.
    Returns phis (list of singlet vectors, None where the ground state is not a non-degenerate singlet), energies,
    gaps (full-spectrum E1 - E0 counting multiplicities: 0 for a spin-S>0 ground state), GS spin and
    <S_i.S_j> per bond for the three bond classes."""
    F = get_blocks()
    Hp = F.hamiltonian_pieces()
    k0 = F.k0
    phis, energies, gaps, spins, ssx, ssy, ssd = [], [], [], [], [], [], []
    for lam in lams:
        Hs = [J1 * (hx + lam * hy) + J2 * hd for hx, hy, hd in Hp]
        w0, V0 = np.linalg.eigh(Hs[k0])
        others = [np.linalg.eigvalsh(h)[0] for k, h in enumerate(Hs) if k != k0]
        e_other = min(others) if others else np.inf
        E0 = min(w0[0], e_other)
        if w0[0] <= e_other + 1e-13:                                             # singlet ground state
            gap = min(w0[1] if len(w0) > 1 else np.inf, e_other) - w0[0]
            phi = V0[:, 0]
            phis.append(phi); spins.append(0.0)
            ssx.append(float(phi @ Hp[k0][0] @ phi) / len(BONDS_X))
            ssy.append(float(phi @ Hp[k0][1] @ phi) / len(BONDS_Y))
            ssd.append(float(phi @ Hp[k0][2] @ phi) / max(len(BONDS_D), 1))
        else:                                                                    # spin-S > 0 multiplet: degenerate
            gap = 0.0
            kmin = int(np.argmin([np.linalg.eigvalsh(h)[0] for h in Hs]))
            phis.append(None); spins.append(F.w[kmin] / 2.0 - 0.5)
            ssx.append(np.nan); ssy.append(np.nan); ssd.append(np.nan)
        energies.append(float(E0)); gaps.append(float(gap))
    return phis, np.array(energies), np.array(gaps), np.array(spins), (np.array(ssx), np.array(ssy), np.array(ssd))


# =========================================================================
# PART 4 -- QW1 DUAL (Prop. 9 of arXiv:2009.04469) ON N QUBITS, consensus ADMM IN THE SU(2) BLOCKS
# =========================================================================
# W1(rho,sigma) = max_H Tr[H(rho-sigma)]  s.t. for every qubit i there EXISTS an operator H^(i) on the other
# N-1 qubits with ||H - I_i (x) H^(i)||_inf <= 1/2.   Consensus ADMM:
#   * H-update   (sum_s (1 - E_s)) H = R  (conjugate gradient on the blocks),
#   * z-update   clip the eigenvalues of every block to [-1/2, 1/2],
#   * final feasibility scaling H <- H/max(1, 2 max_s ||H - I (x) K_s||): Tr[Delta-rho H] is a rigorous LOWER bound.
def solve_qw1_admm_blocks(F, Cb, c_scale, admm_rho=ADMM_RHO_DEFAULT, alpha=1.6, max_iter=MAX_ITER_DEFAULT,
                          progress_every=None, progress_label="",
                          tol_q=TOL_Q_DEFAULT, tol_h=TOL_H_DEFAULT,
                          check_every=STOP_CHECK_EVERY, window_iters=STOP_WINDOW_ITERS, min_iters=STOP_MIN_ITERS):
    """QW1 dual of the pair with objective Cb (blocks of Delta-rho / ||Delta-rho||_F), c_scale = ||Delta-rho||_F.
    Stops when BOTH the value q and the dual operator H are stationary over the window (tol_q on q, tol_h on ||dH||/||H||):
    W1 is flat along the optimal face, so H (hence A*) converges more slowly than W1 and must be checked separately."""
    n = N_SITES
    H = np.zeros(F.D); z = np.zeros((n, F.D)); u = np.zeros((n, F.D))
    t_start = time.time()
    Lx = np.empty((n, F.D))
    q_hist = []
    win_checks = max(1, int(round(window_iters / check_every)))
    H_hist = deque(maxlen=win_checks + 1)
    q_rel = h_rel = np.nan
    converged = False
    for it in range(max_iter):
        Ez = []
        R = Cb / admm_rho
        for s in range(n):
            Y = z[s] - u[s]
            E = F.E(Y, s)
            Ez.append(E)
            R = R + (Y - E)
        H = F.Winv(R, x0=(H if it > 0 else None))
        for s in range(n):
            Lx[s] = (H - F.E(H, s)) + Ez[s]
        M_hat = alpha * Lx + (1.0 - alpha) * z
        z_new = F.clip(M_hat + u, 0.5)
        u = u + M_hat - z_new
        z = z_new
        if (it + 1) % check_every == 0:
            N_k = 2.0 * float(F.opnorms(Lx).max())
            q_k = F.dot(Cb, H) / max(1.0, N_k)
            if not np.isfinite(q_k):
                break
            q_hist.append(q_k)
            H_hist.append(H.copy())
            if len(q_hist) > win_checks:
                q_rel = abs(q_k - q_hist[-1 - win_checks]) / max(abs(q_k), 1e-30)
                dH = H - H_hist[0]
                h_rel = float(np.sqrt(F.dot(dH, dH)) / (np.sqrt(F.dot(H, H)) + 1e-30))
                converged = (it + 1) >= min_iters and q_rel < tol_q and h_rel < tol_h
        if progress_every and (it + 1) % progress_every == 0:
            print(f"    {progress_label}iter {it+1}/{max_iter}  dq={q_rel:.1e}  dH={h_rel:.1e}  elapsed={time.time()-t_start:.1f}s "
                  f"({(time.time()-t_start)/(it+1):.2f} s/it)",
                  flush=True)
        if converged:
            break
    N_final = 2.0 * float(F.opnorms(Lx).max())
    H_feas = H / max(1.0, N_final)
    return dict(H_star=H_feas, qw1_value=c_scale * F.dot(Cb, H_feas), n_iter=it + 1, N_a=N_final,
                converged=converged, q_rel_change=q_rel, h_rel_change=h_rel)


def singlet_delta_blocks(F, phi_a, phi_b):
    """Blocks of Delta-rho = rho_b - rho_a (rho = 1_{V_0} (x) phi phi^T) and c_scale = ||Delta-rho||_F."""
    v = np.zeros(F.D)
    V0 = F.views(v)[F.k0]
    V0[:] = np.outer(phi_b, phi_b) - np.outer(phi_a, phi_a)
    c_scale = float(np.sqrt(F.dot(v, v)))
    return v / c_scale if c_scale > 1e-300 else v, c_scale


# =========================================================================
# PART 5 -- PER-PAIR A* DIAGNOSTICS (dense Pauli tensor, computed per pair and discarded)
# =========================================================================
def k_flip_strings(k_sel):
    """All Pauli strings with k_sel non-identity letters, every one an X or Y (k = f = k_sel), even # of Y, on every
    k_sel-subset of sites.  Returns labels, flat tensor indices, signs (-1)^(#Y/2) and site tuples."""
    n = N_SITES
    pats = [p for p in product("XY", repeat=k_sel) if p.count("Y") % 2 == 0]
    labels, idx, sgn, sites_l, pat_l = [], [], [], [], []
    for T in combinations(range(n), k_sel):
        for p in pats:
            flat = 0
            letters = ["I"] * n
            for s, ch in zip(T, p):
                letters[s] = ch
            for s in range(n):
                flat = flat * 4 + "IXYZ".index(letters[s])
            labels.append("".join(letters)); idx.append(flat)
            sgn.append(1 - 2 * ((p.count("Y") // 2) & 1)); sites_l.append(T); pat_l.append("".join(p))
    return labels, np.array(idx, dtype=np.int64), np.array(sgn, dtype=float), sites_l, pat_l


def pair_diagnostics(F, B, H_feas, T_prev, T_next, qw1, flip_idx):
    """T_prev/T_next: Pauli tensors (signed, masked) of rho_i / rho_i+1.  H_feas: block A*.
    Returns the per-pair diagnostics dict (all weights are fractions of the traceless weight)."""
    n = N_SITES
    ncls, nb = B["ncls"], B["nbins"]
    A = signed_valid(pauli_tensor(F.to_dense(H_feas)), B)
    bi = B["bin_idx"]
    w2 = np.bincount(bi, weights=A * A, minlength=nb).reshape(n + 1, ncls)
    w2[0] = 0.0                                                      # identity (k = 0) excluded
    a_den = float(w2.sum())
    Dc = T_next - T_prev
    d2 = np.bincount(B["cls"], weights=Dc * Dc, minlength=ncls)      # all k at once (identity part of Dc is 0)
    # identity strings are masked (valid requires k >= 1), so this is the traceless weight
    c_den = float(d2.sum())
    qc = np.bincount(B["cls"], weights=Dc * A, minlength=ncls)
    kd = np.bincount(bi, weights=Dc * Dc, minlength=nb).reshape(n + 1, ncls)
    # locality-resolved (k = 1..N) shares:  Parseval  W1 = Tr[A* Dr] = sum_alpha c_alpha Dr_alpha = sum_k W1_k
    qk = np.bincount(bi, weights=Dc * A, minlength=nb).reshape(n + 1, ncls).sum(axis=1)[1:]
    rw_k = kd.sum(axis=1)[1:] / c_den if c_den > 1e-30 else np.full(n, np.nan)      # ||Dr_k||^2 / ||Dr||^2
    q_k = qk / qw1 if abs(qw1) > 1e-30 else np.full(n, np.nan)                       # sum_{|alpha|=k} c Dr / W1
    w_tot = w2.sum(axis=1)[1:] / a_den if a_den > 1e-30 else np.full(n, np.nan)
    w_cat = (w2[1:] / a_den) if a_den > 1e-30 else np.full((n, ncls), np.nan)     # [k-1, class]
    rw = d2 / c_den if c_den > 1e-30 else np.full(ncls, np.nan)
    qshare = qc / qw1 if abs(qw1) > 1e-30 else np.full(ncls, np.nan)
    odd_rho = float(kd[1::2].sum() / c_den) if c_den > 1e-30 else np.nan
    flip_c = A[flip_idx].copy() if flip_idx is not None else None      # sign (-1)^(#Y/2) already applied
    return dict(w=w_tot, w_cat=w_cat, rw=rw, q=qshare, rw_k=rw_k, q_k=q_k, odd_rho=odd_rho, a_den=a_den, flip_c=flip_c)


# =========================================================================
# PART 6 -- ONE CHUNK OF ONE SWEEP (runs in a worker process)
# =========================================================================
_PAIR_KEYS = ("qw1", "conv", "n_iter", "q_rel", "h_rel", "w", "w_cat", "rw", "q", "rw_k", "q_k", "odd_rho", "odd_A", "flip_c", "a_den", "qexp", "qq")


def solve_pair(task):
    """ONE adjacent lambda pair, always started from zero with the same tolerances: the result depends only on the pair, not on
    which worker ran it or on its neighbours (no warm-start chains, no seams).  Checkpointed per pair."""
    (rows, cols, tag, k, phi_a, phi_b, solver_opts, ckpt, lam_pair, si) = task
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            return pickle.load(fh)
    configure_lattice(rows, cols)
    F = get_blocks(); B = get_basis()
    flip_idx = k_flip_strings(K_FLIP_SELECT)[1]
    t0 = time.time()
    Cb, c_scale = singlet_delta_blocks(F, phi_a, phi_b)
    res = solve_qw1_admm_blocks(F, Cb, c_scale, progress_every=PROGRESS_EVERY, progress_label=f"[{tag} p{k+1}] ", **solver_opts)
    psi_a, psi_b = F.singlet_state(phi_a), F.singlet_state(phi_b)
    T_a = signed_valid(pauli_tensor(np.outer(psi_a, psi_a)), B)
    T_b = signed_valid(pauli_tensor(np.outer(psi_b, psi_b)), B)
    d = pair_diagnostics(F, B, res["H_star"], T_a, T_b, res["qw1_value"], flip_idx)
    m0 = plaquette_moments(psi_a, d["flip_c"]); m1 = plaquette_moments(psi_b, d["flip_c"])
    rec = dict(qw1=res["qw1_value"], conv=bool(res["converged"]), n_iter=res["n_iter"], q_rel=res["q_rel_change"],
               h_rel=res["h_rel_change"], odd_A=float(np.nansum(d["w"][0::2])),
               qexp=np.stack([m0[0], m1[0]]), qq=np.stack([m0[1], m1[1]]),
               **{key: d[key] for key in ("w", "w_cat", "rw", "q", "rw_k", "q_k", "odd_rho", "flip_c", "a_den")})
    out = {key: np.array([rec[key]]) for key in _PAIR_KEYS}
    out.update(ci=k, si=si, wall=time.time() - t0)
    with open(ckpt + ".tmp", "wb") as fh:
        pickle.dump(out, fh)
    os.replace(ckpt + ".tmp", ckpt)
    print(f"  [{tag}] pair {k+1} lambda~{np.sqrt(lam_pair[0]*lam_pair[1]):.4g} W1={rec['qw1']:.6f} iters={rec['n_iter']} "
          f"[{'OK' if rec['conv'] else 'CAP-HIT'}] {out['wall']:.0f}s", flush=True)
    return out


# =========================================================================
# PART 7 -- PLOTS (both sweeps in every figure; unchanged from QW1_Astar_Heisenberg.py)
# =========================================================================
# =========================================================================
# PART 9 -- PLOTS (both sweeps in every figure)
# =========================================================================
def sweep_label(r):
    return rf"$J_2={r['J2']:g}$"


def draw(ax, x, y, si, series=None, label=None, ms=3.4, nmark=25):
    """Sweep si=0 (J2=0): solid line, filled markers.  si=1 (J2!=0): dashed line, open markers.
    series=None -> one colour per sweep; series=k -> colour/marker of series k (same in both sweeps)."""
    x = np.asarray(x); n = len(x)
    color = SWEEP_COLORS[si] if series is None else SERIES_COLORS[series % len(SERIES_COLORS)]
    marker = SWEEP_MARKERS[si] if series is None else SERIES_MARKERS[series % len(SERIES_MARKERS)]
    step = max(1, n // nmark)
    me = (si * (step // 2), step)
    ax.plot(x, y, ls="-" if si == 0 else DASHED, lw=1.3 if si == 0 else 1.2, color=color, marker=marker, ms=ms,
            mfc=color if si == 0 else "white", mec=color, mew=0.9, markevery=me, label=label, zorder=3 + si)


def sweep_proxies(results):
    hs = []
    for si, r in enumerate(results):
        c = "0.25"
        hs.append(Line2D([0], [0], color=c, ls="-" if si == 0 else DASHED, marker=SWEEP_MARKERS[si], ms=3.4,
                         mfc=c if si == 0 else "white", mec=c, label=sweep_label(r)))
    return hs


def log_axis(ax, results):
    ax.set_xscale("log")
    ax.set_xlim(LAM_MIN_PLOT, LAM_MAX_PLOT)


LAM_MIN_PLOT, LAM_MAX_PLOT = 10 ** -1.55, 10 ** 1.55


def _sci_y(ax, lim=(0, 0)):
    """Scientific y tick labels with the power of ten written once on top (no 0.00... tick labels)."""
    ax.ticklabel_format(axis="y", style="sci", scilimits=lim, useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(9.5)


def headroom(ax, rows):
    """Free strip at the top of the axes for an inside legend of `rows` rows (linear or symlog y)."""
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "linear":
        f = min(0.08 * rows + 0.03, 0.6)
        ax.set_ylim(lo, lo + (hi - lo) / (1.0 - f))
    else:
        ax.set_ylim(lo, hi * 10 ** (0.35 * rows + 0.15))


def legend_inside(ax, results, ncol=2, sweep=True, loc="upper left", rows=None, sweep_loc="lower right", fs=None):
    """Minimal legends inside the axes: curves (upper left, in a strip made free by headroom) and J2 styles (lower right)."""
    h, l = ax.get_legend_handles_labels()
    if h:
        headroom(ax, rows if rows is not None else int(np.ceil(len(h) / ncol)))
        kw = dict(fontsize=fs) if fs else {}
        ax.add_artist(ax.legend(h, l, loc=loc, ncol=ncol, handlelength=1.4, columnspacing=0.7, labelspacing=0.15,
                                borderaxespad=0.3, handletextpad=0.4, **kw))
    if sweep and sweep_loc == "above":          # J2 styles on the title line (right), clear of the data
        t = ax.get_title()
        ax.set_title(""); ax.set_title(t, loc="left", pad=3)
        ax.add_artist(ax.legend(handles=sweep_proxies(results), loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
                                fontsize=8.5, handlelength=1.5, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1,
                                borderpad=0.1))
    elif sweep:
        ax.add_artist(ax.legend(handles=sweep_proxies(results), loc=sweep_loc, handlelength=1.8, labelspacing=0.25,
                                borderaxespad=0.3))


COMPACT_W, COMPACT_H = 3.9, 3.3


def shade_trimmed(ax, results):
    for si, r in enumerate(results):
        if r["trim_edge"]:
            ax.axvspan(LAM_MIN_PLOT, r["trim_edge"], color=SWEEP_COLORS[si], alpha=0.07, lw=0, zorder=0)


def plot_qw1_chi(results, outstem="fig1_qw1_chi"):
    """W1 (left) and chi = W1 / d(ln lambda) (right), adjacent, one common title."""
    configure_plot_style()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(2 * 3.5 + 0.5, COMPACT_H), constrained_layout=True)
    for si, r in enumerate(results):
        draw(a0, r["mid"], r["qw1"], si, label=sweep_label(r))
        draw(a1, r["chi"]["x1"], r["chi"]["chi1"], si)
    for ax, yl in ((a0, r"$W_1$"), (a1, r"$\chi$")):
        shade_trimmed(ax, results); log_axis(ax, results)
        ax.axvline(LAM_ISO, color=ISO_COLOR, ls=":", lw=1.2, zorder=1)
        ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(yl)
        _sci_y(ax, (-1, 2))
    h, l = a0.get_legend_handles_labels()
    a0.legend(h, l, loc="upper left", handlelength=1.8, labelspacing=0.25, borderaxespad=0.3)
    fig.suptitle(rf"{LATS()} $W_1$ and $\chi$", fontsize=10.5)
    _savefig(fig, outstem)


# ---- multi-panel machinery ----------------------------------------------------------------------------------------
SPLIT_MAX_LEGEND = 4            # a panel holds at most this many curve types (x2 lines counting both J2 sweeps)
SPLIT_SHARE_Y = False           # False: every panel autoscales its own y range (curves are grouped by magnitude, so the
                                #        small weights get a panel of their own scale);  True: one common y axis
G_EQ_TOL = 5e-3                 # G_AB = G_CD if max|G_AB - G_CD| <= G_EQ_TOL * max|G| over both sweeps
PANEL_W = 3.5                   # width of one panel (in)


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


def _y_nonneg(axes, curve_sets, allow_sym=True):
    """Common y scale of `axes` for non-negative weights: linear (power of ten on top) or symlog if the curves differ by
    more than PERK_SYMLOG_RATIO in size.  curve_sets: list of [y_sweep0, y_sweep1]."""
    cmax = np.array([max(np.nanmax(np.abs(y)) for y in ys) for ys in curve_sets])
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


def _y_signed(axes, curve_sets, rows):
    """Common y scale for signed curves (G_AB): symmetric-log with decade ticks if they span > ~1.5 decades, else linear
    with the power of ten on top.  Leaves free headroom for `rows` legend rows."""
    ys = [np.asarray(y, float) for ys_ in curve_sets for y in ys_]
    allg = np.concatenate([np.abs(y) for y in ys])
    gmax = float(allg.max())
    gnz = allg[allg > 1e-3 * gmax]
    if not gmax / max(float(np.percentile(gnz, 20)), 1e-30) > 30.0:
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


def plot_panels(results, items, stem, title, ylabel, ykind="w", symlog=True):
    """Curves of `items` (dict: label, series [colour/marker index], curves [y_sweep0, y_sweep1]) in adjacent panels with at most SPLIT_MAX_LEGEND curve types each (more -> split, grouped by
    magnitude, balanced).  One common centred title and one y label; every panel has its own lambda axis.
    A single panel keeps the compact layout (title on the left)."""
    configure_plot_style()
    mags = [max(np.nanmax(np.abs(y)) for y in it["curves"]) for it in items]
    groups = split_groups(mags)
    n = len(groups)
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, n, figsize=(COMPACT_W if n == 1 else n * PANEL_W + 0.5, COMPACT_H),
                                 sharey=(SPLIT_SHARE_Y and n > 1), constrained_layout=True)
        axes = list(np.atleast_1d(axes))
        for ax, g in zip(axes, groups):
            for ii in g:
                it = items[ii]
                for si, r in enumerate(results):
                    y = it["curves"][si]
                    draw(ax, r["mid"], y, si, series=it["series"], label=it["label"] if si == 0 else None,
                         nmark=PERK_NMARK, ms=3.2)
            shade_trimmed(ax, results); log_axis(ax, results)
            ax.axvline(LAM_ISO, color=ISO_COLOR, ls=":", lw=1.2, zorder=1)
            if ykind == "g":
                ax.axhline(0, color="0.5", lw=0.6, zorder=1)
            ax.set_xlabel(r"$\lambda$")
        rows_of = lambda g: int(np.ceil(len(g) / 2))
        scopes = [(axes, list(range(len(items))))] if (SPLIT_SHARE_Y and n > 1) else [([ax], g) for ax, g in zip(axes, groups)]
        for axs, g in scopes:
            sets = [items[i]["curves"] for i in g]
            if ykind == "w":
                _y_nonneg(axs, sets, symlog)
            else:
                _y_signed(axs, sets, max(rows_of(gg) for gg in groups) if len(axs) > 1 else rows_of(g))
        axes[0].set_ylabel(ylabel)
        if n == 1:
            axes[0].set_title(title, pad=3)
        else:
            fig.suptitle(title, fontsize=10.5)
        shared = SPLIT_SHARE_Y and n > 1
        lim0 = axes[0].get_ylim()
        for k_, (ax, g) in enumerate(zip(axes, groups)):
            last = (k_ == n - 1)
            h, l = ax.get_legend_handles_labels()
            if ykind == "w":
                legend_inside(ax, results, ncol=2, sweep=last, sweep_loc="above")
                if shared:
                    axes[0].set_ylim(*lim0)          # headroom is applied once, below, for the common axis
            else:
                if h:
                    ax.add_artist(ax.legend(h, l, loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.7,
                                            labelspacing=0.15, borderaxespad=0.3, handletextpad=0.4, fontsize=8.0))
                if last and n == 1:
                    ax.add_artist(ax.legend(handles=sweep_proxies(results), loc="lower right", handlelength=1.8,
                                            labelspacing=0.25, borderaxespad=0.3))
                elif last:
                    ax.add_artist(ax.legend(handles=sweep_proxies(results), loc="lower right", bbox_to_anchor=(1.0, 1.0),
                                            ncol=2, fontsize=8.5, handlelength=1.5, columnspacing=0.8, handletextpad=0.4,
                                            borderaxespad=0.1, borderpad=0.1))
        if shared and ykind == "w":
            headroom(axes[0], max(rows_of(g) for g in groups))
        _savefig(fig, stem)
    return n


def plot_astar_locality(results, B):
    configure_plot_style()
    items, curves, labels, ks = [], {}, {}, []
    for k in range(1, N_SITES + 1):
        if not max(np.nanmax(np.abs(r["diag"]["w"][:, k - 1])) for r in results) > 1e-12:
            continue                      # identically zero (odd k for an SU(2)-singlet ground state): no legend entry
        ks.append(k)
        curves[k] = [r["diag"]["w"][:, k - 1] for r in results]
        labels[k] = rf"$k={k}$"
        items.append(dict(label=labels[k], series=k - 1, curves=curves[k]))
    plot_panels(results, items, "fig5_locality_all", rf"{LATS()} locality", r"$w_k$", "w", symlog=False)
    loc_keys = B["loc_keys"]
    cat_index = {key: i for i, key in enumerate(loc_keys)}
    for k in range(1, N_SITES + 1):
        active = []
        for key in loc_keys:
            if int(B["counts"][(key, k)]) == 0:
                continue
            ws = [np.array(r["diag"]["w_cat"][key][:, k - 1], float) for r in results]
            if max(np.nanmax(np.abs(w)) for w in ws) > 1e-12:
                active.append((key, ws))
        if not active:
            print(f"[locality] k={k}: identically zero A* weight, no figure")
            continue
        for si, r in enumerate(results):         # closure: the categories at k add up to w_k
            s_cat = np.nansum([ws[si] for _, ws in active], axis=0)
            err = float(np.nanmax(np.abs(s_cat - r["diag"]["w"][:, k - 1])))
            if err > 1e-8:
                print(f"[WARNING] k={k} sweep J2={r['J2']:g}: sum of categories differs from w_k by {err:.1e}")
        cur = {key: ws for key, ws in active}
        items_k = [dict(label=loc_name(key), series=cat_index[key], curves=ws) for key, ws in active]
        pass                                    # per-k panels: combined all_ops_* figure (final_figures/)
    for si, r in enumerate(results):
        tot = np.nansum(r["diag"]["w"], axis=1)
        print(f"[locality] J2={r['J2']:g}: sum_k w_k in [{np.nanmin(tot):.8f}, {np.nanmax(tot):.8f}] (should be 1)")


def loc_name(key):
    """Category name used in the per-k legends."""
    if key == "ising":
        return r"diag $S^z$ (Ising)"
    if key == "flip1":
        return "1-flip"
    if key.startswith("flip2_"):
        return {"NN-x": "2-flip NN-x", "NN-y": "2-flip NN-y", "NNN": "2-flip NNN diagonal",
                "far": "2-flip far"}[key[6:]]
    return f"{key[4:]}-flip"


PERK_NMARK = 14                 # markers per curve in per-k plots
PERK_SYMLOG_RATIO = 25.0        # symlog y-axis if largest/smallest category maximum exceeds this


def short_cat(key):
    """Short legend label of a locality category."""
    if key == "ising":
        return r"Ising $S^zS^z$ ($f{=}0$)"
    if key == "flip1":
        return r"single flip ($f{=}1$)"
    if key.startswith("flip2_"):
        return {"NN-x": "exchange, horizontal", "NN-y": "exchange, vertical", "NNN": "exchange, diagonal",
                "far": "exchange, far"}[key[6:]]
    return rf"{key[4:]}-spin flip"


def plot_astar_diagnostics_suite(results, B):
    configure_plot_style()
    # (b) locality
    plot_astar_locality(results, B)
    # (e) category contributions
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(2 * COMPACT_W + 0.4, COMPACT_H), constrained_layout=True)
    # locality-resolved:  Delta-r_k = k-body part of Delta-rho (Pauli coefficients Dr_alpha = Tr[G_alpha Delta-rho]),
    #   left : ||Dr_k||^2 / ||Dr||^2 = sum_{|alpha|=k} Dr_alpha^2 / sum Dr_alpha^2
    #   right: W1_k / W1 = sum_{|alpha|=k} c_alpha Dr_alpha / W1      (sum over k = 1)
    for k in range(1, N_SITES + 1):
        rws = [r["diag"]["rw_k"][:, k - 1] for r in results]; qcs = [r["diag"]["q_k"][:, k - 1] for r in results]
        for si, r in enumerate(results):
            if max(np.nanmax(np.abs(x)) for x in rws) > 1e-12:
                draw(axl, r["mid"], rws[si], si, series=k - 1, label=rf"$k={k}$" if si == 0 else None, ms=3.0)
            if max(np.nanmax(np.abs(x)) for x in qcs) > 1e-12:
                draw(axr, r["mid"], qcs[si], si, series=k - 1, ms=3.0)
    axr.axhline(0, color="0.5", lw=0.6, zorder=1)
    axl.set_ylabel(r"$\|\Delta r_{k}\|^2/\|\Delta r\|^2$"); axl.set_title(r"$\Delta\rho$ share by locality", pad=3)
    axr.set_ylabel(r"$W_{1,k}/W_1$"); axr.set_title(r"$W_1$ share by locality", pad=3)
    for ax in (axl, axr):
        shade_trimmed(ax, results); log_axis(ax, results); ax.set_xlabel(r"$\lambda$")
        ax.axvline(LAM_ISO, color=ISO_COLOR, ls=":", lw=1.2, zorder=1)
    h, l = axl.get_legend_handles_labels()
    px = sweep_proxies(results)
    fig.legend(h + px, l + [p.get_label() for p in px], loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6,
               labelspacing=0.2)
    _savefig(fig, "fig6_category_contributions")




# =========================================================================
# PART 7b -- PLAQUETTE 4-FLIP OPERATORS Q_A AND PLAQUETTE-PLAQUETTE CORRELATIONS
# =========================================================================
# CONVENTIONS (one set, used from the QW1 definition to G_AB):
#   Pauli strings P_alpha (even # of Y), orthonormal operators G_alpha = P_alpha / 2^(N/2)   (Tr[G_a G_b] = delta_ab).
#   Coefficients of ANY real symmetric operator X:  c_alpha(X) = Tr[G_alpha X],   X = sum_alpha c_alpha(X) G_alpha.
#   QW1:   A* = sum_alpha c_alpha G_alpha  (c = c(A*)),   W1 = Tr[A* (rho_{i+1} - rho_i)] = sum_alpha c_alpha(A*) c_alpha(Delta rho).
#   Q_A  = sum_{alpha in 4-flip strings of plaquette A} c_alpha G_alpha      (the literal part of A* living on plaquette A:
#          the 8 strings XXXX, XXYY, XYXY, XYYX, YXXY, YXYX, YYXX, YYYY on its 4 sites; same c as in the Excel coefficient sheet)
#   <Q_A>_rho = Tr[rho Q_A] = sum_alpha c_alpha(A*) c_alpha(rho)              (c_alpha(rho) = <G_alpha>)
#   G_AB = 1/2 <Q_A Q_B + Q_B Q_A> - <Q_A><Q_B>   in rho(lambda_i) and in rho(lambda_i+1) (same Q: A* of the pair),
#          drawn as the mean of the two at the pair midpoint.  Q_A is 4-local, G_AB is up to 6-local.
#   Pairs: ALL unique pairs A <= B (variance A = B, neighbours, distant plaquettes); pairs with identical curves are drawn once.
# Q is applied matrix-free to the dense singlet vector psi (real): 1/2<Q_A Q_B + Q_B Q_A> = (Q_A psi) . (Q_B psi).
_PLAQ_CACHE = {}


def plaquette_list():
    return [(r, c) for r in range(ROWS - 1) for c in range(COLS - 1)]


def plaquette_sites(rc):
    r, c = rc
    return tuple(sorted((r * COLS + c, r * COLS + c + 1, (r + 1) * COLS + c, (r + 1) * COLS + c + 1)))


def plaquette_pairs():
    """ALL unique plaquette pairs (a, b), a <= b (variances a = b, orthogonal neighbours, distant pairs)."""
    P = len(plaquette_list())
    return [(a, b) for a in range(P) for b in range(a, P)]


def pair_kind(a, b):
    P = plaquette_list()
    if a == b:
        return "same"
    dr, dc = abs(P[a][0] - P[b][0]), abs(P[a][1] - P[b][1])
    if dr + dc == 1:
        return "horizontal neighbours" if dr == 0 else "vertical neighbours"
    return f"distant (dr={dr}, dc={dc})"


def plaquette_ops():
    """Per plaquette: indices of its 8 strings in the k=4 4-flip list and the matrix-free action of each string."""
    if "o" in _PLAQ_CACHE:
        return _PLAQ_CACHE["o"]
    n = N_SITES
    assert K_FLIP_SELECT == 4
    labels, idx, sgn, sites_l, pat_l = k_flip_strings(4)
    lookup = {(T, p): i for i, (T, p) in enumerate(zip(sites_l, pat_l))}
    x = np.arange(DIM)
    pc = np.array([bin(i).count("1") for i in range(DIM)], dtype=np.int64)
    pats = [p for p in product("XY", repeat=4) if p.count("Y") % 2 == 0]
    plaqs = plaquette_list()
    sidx, phase, fm = [], [], []
    for rc in plaqs:
        T = plaquette_sites(rc)
        ids, ph, fms = [], [], []
        for p in pats:
            ids.append(lookup[(T, "".join(p))])
            fms.append(sum(1 << (n - 1 - s) for s in T))
            zmask = sum(1 << (n - 1 - s) for s, ch in zip(T, p) if ch == "Y")
            s_ = 1 - 2 * ((p.count("Y") // 2) & 1)                  # i^(#Y) = (-1)^(#Y/2)
            ph.append(s_ * (1 - 2 * (pc[x & zmask] & 1)).astype(float))
        sidx.append(np.array(ids)); phase.append(ph); fm.append(fms)
    _PLAQ_CACHE["o"] = dict(plaqs=plaqs, sidx=sidx, phase=phase, fm=fm, x=x)
    return _PLAQ_CACHE["o"]


def apply_pauli_string(psi, phase, fm, x):
    """P psi for a string with flip mask fm and phase array (sign (-1)^(#Y/2) times (-1)^(parity on Y sites))."""
    return (phase * psi)[x ^ fm]


def plaquette_moments(psi, flip_c):
    """<Q_A> (n_plaq,) and 1/2<Q_A Q_B + Q_B Q_A> (n_plaq, n_plaq) in the real state psi, for the A* coefficients flip_c
    (coefficients of the k=4 4-flip list, sign (-1)^(#Y/2) included).  Q_A = sum c_i P_i / 2^(N/2)."""
    o = plaquette_ops()
    scale = 1.0 / np.sqrt(DIM)
    Qpsi = []
    for ids, ph, fms in zip(o["sidx"], o["phase"], o["fm"]):
        v = np.zeros_like(psi)
        for i, p_, f_ in zip(ids, ph, fms):
            v += flip_c[i] * apply_pauli_string(psi, p_, f_, o["x"])
        Qpsi.append(v * scale)
    Qpsi = np.array(Qpsi)
    return Qpsi @ psi, Qpsi @ Qpsi.T


def plaquette_w4(flip_c, a_den):
    """Weights w_4^(4-flip) (fractions of the traceless ||A*||^2): on enclosed 2x2 plaquettes (per plaquette and total),
    and on all other 4-flip strings."""
    o = plaquette_ops()
    c2 = np.asarray(flip_c) ** 2
    per = np.stack([c2[..., ids].sum(axis=-1) for ids in o["sidx"]], axis=-1) / np.asarray(a_den)[..., None]
    tot = c2.sum(axis=-1) / np.asarray(a_den)
    return per, per.sum(axis=-1), tot - per.sum(axis=-1)


def plaquette_correlations(qexp, qq):
    """qexp (n_pairs, 2, P), qq (n_pairs, 2, P, P)  ->  G (n_pairs, 2, P, P) and its mean over the two states."""
    G = qq - qexp[..., :, None] * qexp[..., None, :]
    return G, G.mean(axis=1)


def plaquette_label(a):
    return f"({plaquette_list()[a][0]},{plaquette_list()[a][1]})"


PLOT_RC = {"font.size": 10, "axes.labelsize": 11.5, "axes.titlesize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
           "legend.fontsize": 8.5, "legend.frameon": False}


def plaquette_G_classes(results, tol=None):
    """All unique pairs (A, B), A <= B, grouped into classes of numerically identical curves: G_AB = G_CD if
    max|G_AB - G_CD| <= tol * max|G| over the lambda grids of both sweeps (open-boundary mirror symmetry makes e.g.
    G_11 = G_33).  Returns a list of lists of (a, b); the first member is the representative that is drawn."""
    tol = G_EQ_TOL if tol is None else tol
    P = len(plaquette_list())
    pairs = [(a, b) for a in range(P) for b in range(a, P)]
    vec = {ab: np.concatenate([r["plaq"]["Gmean"][:, ab[0], ab[1]] for r in results]) for ab in pairs}
    classes = []
    for ab in pairs:
        for cl in classes:
            x, y = vec[cl[0]], vec[ab]
            sc = max(float(np.abs(x).max()), float(np.abs(y).max()))
            if sc <= 1e-30 or float(np.abs(x - y).max()) <= tol * sc:
                cl.append(ab)
                break
        else:
            classes.append([ab])
    return classes


def class_label(cl):
    return "$" + "=".join(rf"G_{{{a + 1}{b + 1}}}" for a, b in cl) + "$"


def plot_plaquette_correlations(results, outstem="fig7_plaquette_correlations"):
    """G*_AB vs lambda for ALL unique plaquette pairs (A <= B; plaquettes numbered 1, 2, ... row by row, left to right).
    Pairs with identical curves (G_AB = G_CD) share one colour/marker and one legend entry.  More than SPLIT_MAX_LEGEND
    entries -> adjacent panels (same mechanics as the locality plots)."""
    classes = plaquette_G_classes(results)
    items = []
    for j, cl in enumerate(classes):
        a, b = cl[0]
        items.append(dict(label=class_label(cl), series=j,
                          curves=[r["plaq"]["Gmean"][:, a, b] for r in results]))
    n = plot_panels(results, items, outstem, "", r"$G^\star_{AB}$", "g")
    print(f"[plaquettes] {sum(len(c) for c in classes)} pairs -> {len(classes)} distinct curves, {n} panel(s): "
          + "; ".join("=".join(f"G{a+1}{b+1}" for a, b in c) for c in classes), flush=True)


def plot_w4_plaquette_split(results, outstem="fig8_w4_flip_plaquette_vs_other"):
    configure_plot_style()
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(3.9, 3.3), constrained_layout=True)
        for si, r in enumerate(results):
            draw(ax, r["mid"], r["plaq"]["w4_plaq"], si, series=0, label="plaquette" if si == 0 else None, ms=3.2)
            draw(ax, r["mid"], r["plaq"]["w4_other"], si, series=1, label="other" if si == 0 else None, ms=3.2)
        shade_trimmed(ax, results); log_axis(ax, results)
        ax.axvline(LAM_ISO, color=ISO_COLOR, ls=":", lw=1.2, zorder=1)
        ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$w_4$ (4-flip)")
        ax.set_ylim(bottom=0.0); _sci_y(ax)
        ax.set_title(f"{LATS()} 4-flip weight", pad=3)
        legend_inside(ax, results, ncol=2)
        _savefig(fig, outstem)


def select_rho_pairs(npairs):
    """Indices of the lambda pairs of the full sweep that are used in the admm_rho figure (RHO_PAIR_FRACTION of them, ends included)."""
    m = max(2, int(round(RHO_PAIR_FRACTION * npairs)))
    return np.unique(np.round(np.linspace(0, npairs - 1, m)).astype(int))


def plot_w4_plaq_admm_rho(r0, rho_data, outstem="fig9_w4_plaq_admm_rho"):
    """k = 4, 4-flip weight on the 2x2 plaquette strings (sum over the strings of all plaquettes, as in Q_A) vs lambda, J2 = 0,
    for several admm_rho = a.  rho_data: {a: (lam_mid, w4_plaq, conv)}.  Same marker, one colour per a, legend inside."""
    configure_plot_style()
    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(3.9, 3.3), constrained_layout=True)
        allv = []
        for j, a in enumerate(sorted(rho_data)):
            x, y, cv = rho_data[a]
            col = SERIES_COLORS[j % len(SERIES_COLORS)]
            ax.plot(x, y, ls="-", lw=1.2, color=col, marker="o", ms=3.6, mfc=col, mec=col, label=rf"$a={a:g}$", zorder=3 + j)
            if not np.all(cv):                                   # pairs that hit the iteration cap: open markers
                bad = ~np.asarray(cv, bool)
                ax.plot(np.asarray(x)[bad], np.asarray(y)[bad], ls="", marker="o", ms=3.6, mfc="white", mec=col, mew=0.9, zorder=4 + j)
            allv.append(np.asarray(y, float))
        v = np.concatenate(allv)
        vpos = v[v > 0]
        shade_trimmed(ax, [r0]); log_axis(ax, [r0])
        ax.axvline(LAM_ISO, color=ISO_COLOR, ls=":", lw=1.2, zorder=1)
        ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$w_4$ (plaquette 4-flip)")
        if vpos.size and vpos.max() / vpos.min() > 30:           # curves spread over decades: log y keeps all of them visible
            ax.set_yscale("log")
            ax.set_ylim(vpos.min() / 1.6, vpos.max() * 10 ** 0.45)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.set_ylim(0.0, float(v.max()))
            _sci_y(ax)
            headroom(ax, 2)
        ax.legend(loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.8, labelspacing=0.2, borderaxespad=0.3,
                  handletextpad=0.4)
        _savefig(fig, outstem)


# =========================================================================
# PART 8 -- EXCEL (rebuilt from scratch: W1, chi, ALL k locality weights, Delta-rho weights, W1 shares, k=4 4-flip strings)
# =========================================================================
def _autosize(ws, df, index=True):
    from openpyxl.utils import get_column_letter
    start = 2 if index else 1
    if index:
        w = max([len(str(df.index.name or "")), *[len(str(v)) for v in df.index[:200]]] or [8])
        ws.column_dimensions[get_column_letter(1)].width = min(max(w + 2, 10), 40)
    for j, col in enumerate(df.columns[:400]):
        w = max([len(str(col)), *[len(str(v)) for v in df[col].values[:100]]] or [8])
        ws.column_dimensions[get_column_letter(start + j)].width = min(max(w + 2, 10), 40)


def _sheet(writer, name, df, index=True):
    df.to_excel(writer, sheet_name=name[:31], index=index)
    _autosize(writer.sheets[name[:31]], df, index=index)


def save_results_excel(filepath, args, results, B, wall):
    sfx = ["J2zero", "J2nonzero"]
    idx = lambda v, name: pd.Index(v, name=name)
    flip_labels, _, flip_sgn, flip_sites, flip_pat = k_flip_strings(K_FLIP_SELECT)
    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        summary = {
            "Model": "H = Jx sum_horiz S.S + Jy sum_vert S.S + J2 sum_diag S.S ; S = sigma/2",
            "Lattice": f"{ROWS}x{COLS} (rows x columns), open boundaries, N = {N_SITES}",
            "Jx = J1": J1, "lambda = Jy/Jx": f"{args.lam_min:g} .. {args.lam_max:g}, {args.n_lam} log-spaced nodes",
            "ADMM solver": "SU(2)-block consensus ADMM (Schur-Weyl blocks; iterates identical to the Pauli-basis solver)",
            "Temperature": f"T = 0 (strict): pure ground states, full {DIM}-dim space",
            "Operator basis": "real symmetric Pauli strings (even # of Y); A* = sum c G, G = P/2^(N/2)",
            "Locality weights": "w_k = sum_{k-body strings} c^2 / sum_{all non-identity strings} c^2 (all k = 1..N saved)",
            "Selected category": f"k = {K_FLIP_SELECT}, {K_FLIP_SELECT}-flip strings (every letter X or Y, even # of Y): "
                                 f"{len(flip_labels)} strings, coefficients and weights in the k{K_FLIP_SELECT}flip{K_FLIP_SELECT}_* sheets",
            "Plaquette correlations": "Q_A = sum_{4-flip strings of plaquette A} c G (G = P/2^(N/2), c = Tr[G A*]); "
                                      "G_AB = 1/2<QAQB+QBQA> - <QA><QB>, mean of rho(lambda_i) and rho(lambda_i+1); pairs: common bond + A=B",
            "ADMM stopping rule": f"relative change over {STOP_WINDOW_ITERS} iterations: W1 < {args.tol_q:g} and H < {args.tol_h:g}", "Total wall-clock time (s)": round(wall, 1),
        }
        for r, s in zip(results, sfx):
            summary[f"[{s}] J2"] = r["J2"]
            summary[f"[{s}] lambda range used"] = f"{r['lam'][0]:.4g} .. {r['lam'][-1]:.4g}"
            summary[f"[{s}] degenerate-GS crossing excluded below"] = r["trim_edge"] if r["trim_edge"] else "none"
            summary[f"[{s}] pairs converged"] = f"{r['checks']['n_conv']}/{r['checks']['n_pairs']}"
            summary[f"[{s}] max odd-k weight of Delta-rho"] = r["checks"]["max_w_odd_rho"]
            summary[f"[{s}] max odd-k weight of A*"] = r["checks"]["max_w_odd_A"]
        _sheet(writer, "Summary", pd.DataFrame({"Quantity": list(summary), "Value": list(summary.values())}), index=False)
        # ---- W1 of both sweeps side by side
        w1 = {"lambda (midpoint)": results[0]["mid"]}
        for r, s in zip(results, sfx):
            w1[f"W1 [J2={r['J2']:g}]"] = r["qw1"]
            w1[f"chi [J2={r['J2']:g}]"] = r["chi"]["chi1"]
        if len(results[0]["mid"]) == len(results[1]["mid"]):
            _sheet(writer, "W1_values", pd.DataFrame(w1), index=False)
        # ---- locality counts
        cnt = pd.DataFrame({key: [B["counts"][(key, k)] for k in range(1, N_SITES + 1)] for key in B["loc_keys"]},
                           index=idx(range(1, N_SITES + 1), "k"))
        cnt.insert(0, "all categories", [B["count_k"][k] for k in range(1, N_SITES + 1)])
        _sheet(writer, "Locality_counts", cnt)
        # ---- the selected k = 4 / 4-flip strings
        _sheet(writer, f"k{K_FLIP_SELECT}flip{K_FLIP_SELECT}_strings", pd.DataFrame({
            "index": np.arange(len(flip_labels)), "pauli_string": flip_labels,
            "sites": [str(t) for t in flip_sites], "letters": flip_pat,
            "n_Y": [p.count("Y") for p in flip_pat], "sign_(-1)^(nY/2)": flip_sgn.astype(int)}), index=False)
        plist = plaquette_list()
        _sheet(writer, "Plaq_list", pd.DataFrame({"plaquette": [plaquette_label(a) for a in range(len(plist))],
                                                  "sites": [str(plaquette_sites(rc)) for rc in plist]}), index=False)
        _sheet(writer, "Plaq_pairs", pd.DataFrame({"A": [plaquette_label(a) for a, b in plaquette_pairs()],
                                                   "B": [plaquette_label(b) for a, b in plaquette_pairs()],
                                                   "relation": [pair_kind(a, b) for a, b in plaquette_pairs()]}), index=False)
        cls = plaquette_G_classes(results)
        _sheet(writer, "Plaq_G_classes", pd.DataFrame({
            "class": range(1, len(cls) + 1), "drawn_as": [f"G_{plaquette_label(c[0][0])}_{plaquette_label(c[0][1])}" for c in cls],
            "identical_pairs": [" = ".join(f"G_{plaquette_label(a)}_{plaquette_label(b)}" for a, b in c) for c in cls]}), index=False)
        for r, s in zip(results, sfx):
            _sheet(writer, f"Sweep_{s}", pd.DataFrame(dict(
                ground_state_energy=r["energies"], gap=r["gaps"], **r["extra"]), index=idx(r["lam"], "lambda")))
            _sheet(writer, f"QW1_{s}", pd.DataFrame(
                dict(W1=r["qw1"], converged=r["conv"], iterations=r["info"]["n_iter"],
                     dq_last_window=r["info"]["q_rel_change"]), index=idx(r["mid"], "lambda (midpoint)")))
            _sheet(writer, f"chi_{s}", pd.DataFrame({"chi": r["chi"]["chi1"]}, index=idx(r["chi"]["x1"], "lambda (drawn at)")))
            d = r["diag"]
            wd = {f"w_{k+1}": d["w"][:, k] for k in range(N_SITES)}
            wd["sum_w"] = np.nansum(d["w"], axis=1)
            for k in range(N_SITES):
                wd[f"DeltaRho_weight_k{k+1}"] = d["rw_k"][:, k]
                wd[f"W1_share_k{k+1}"] = d["q_k"][:, k]
            _sheet(writer, f"Astar_diag_{s}", pd.DataFrame(wd, index=idx(r["mid"], "lambda (midpoint)")))
            cols = {}
            for key in B["loc_keys"]:
                for k in range(N_SITES):
                    cols[f"{key}_w{k+1}"] = d["w_cat"][key][:, k]
                cols[f"{key}_DeltaRho_weight"] = d["rw_cat"][key]
                cols[f"{key}_QW1_contribution"] = d["q_cat"][key]
            _sheet(writer, f"Astar_by_cat_{s}", pd.DataFrame(cols, index=idx(r["mid"], "lambda (midpoint)")))
            cols_c = [f"{i:04d}: {lab}" for i, lab in enumerate(flip_labels)]
            _sheet(writer, f"k{K_FLIP_SELECT}flip{K_FLIP_SELECT}_coeff_{s}", pd.DataFrame(
                r["flip_c"], index=idx(r["mid"], "lambda (midpoint)"), columns=cols_c))
            pq = r["plaq"]; mid_i = idx(r["mid"], "lambda (midpoint)")
            plabs = [plaquette_label(a) for a in range(len(plaquette_list()))]
            cq = {}
            for a, lab in enumerate(plabs):
                cq[f"<Q_{lab}> in rho(lambda_i)"] = pq["qexp"][:, 0, a]
                cq[f"<Q_{lab}> in rho(lambda_i+1)"] = pq["qexp"][:, 1, a]
            _sheet(writer, f"Plaq_Qexp_{s}", pd.DataFrame(cq, index=mid_i))
            cg = {}
            for a, b in plaquette_pairs():
                nm = f"G_{plabs[a]}_{plabs[b]}"
                cg[f"{nm} mean"] = pq["Gmean"][:, a, b]
                cg[f"{nm} in rho(lambda_i)"] = pq["G"][:, 0, a, b]
                cg[f"{nm} in rho(lambda_i+1)"] = pq["G"][:, 1, a, b]
            _sheet(writer, f"Plaq_G_{s}", pd.DataFrame(cg, index=mid_i))
            cw = {"w4_4flip_all_plaquettes": pq["w4_plaq"], "w4_4flip_other": pq["w4_other"],
                  "w4_4flip_total": pq["w4_plaq"] + pq["w4_other"]}
            for a, lab in enumerate(plabs):
                cw[f"w4_4flip_plaquette_{lab}"] = pq["w4_per_plaq"][:, a]
            _sheet(writer, f"w4_flip_split_{s}", pd.DataFrame(cw, index=mid_i))
            wt = r["flip_c"] ** 2 / r["a_den"][:, None]
            _sheet(writer, f"k{K_FLIP_SELECT}flip{K_FLIP_SELECT}_weight_{s}", pd.DataFrame(
                wt, index=idx(r["mid"], "lambda (midpoint)"), columns=cols_c))


# =========================================================================
# PART 9 -- DRIVER
# =========================================================================
def compute_qw1_susceptibilities(lam, mid, qw1):
    """chi = QW1(lambda_i, lambda_i+1) / Delta(ln lambda_i), drawn at the pair midpoint."""
    lam = np.asarray(lam, float); mid = np.asarray(mid, float); qw1 = np.asarray(qw1, float)
    return dict(x1=mid, chi1=qw1 / np.diff(np.log(lam)))


def _avail_threads():
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


def _cgroup_cpus():
    """CPU quota of the job's cgroup (cgroup v2 cpu.max or v1 cfs quota), or None.  sched_getaffinity does not see it: a job
    limited to a few CPUs by its quota but running 56 workers would be ~10-50x slower than expected."""
    try:
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            return max(1, int(float(q) / float(per)))
    except Exception:
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // per)
    except Exception:
        pass
    return None


def _job_cpus():
    """CPUs this job may really use: the smallest of the scheduler's allocation, the cgroup quota and the affinity mask."""
    cands = []
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE", "PBS_NUM_PPN", "NSLOTS"):
        val = os.environ.get(var, "").split("(")[0].split(",")[0]
        if val.isdigit():
            cands.append((int(val), var))
    cq = _cgroup_cpus()
    if cq:
        cands.append((cq, "cgroup cpu quota"))
    cands.append((_avail_threads(), "sched_getaffinity"))
    return min(cands)


def _avail_mem_bytes():
    """Memory the job may use: the smaller of MemAvailable and a cgroup limit (best effort)."""
    mem = None
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem = int(line.split()[1]) * 1024
    except Exception:
        pass
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            if v.isdigit() and int(v) < (1 << 50):
                mem = int(v) if mem is None else min(mem, int(v))
        except Exception:
            pass
    return mem


def worker_memory_estimate():
    """Peak resident memory of one worker (dense isometry + a few 2^N x 2^N / 4^N arrays during the diagnostics)."""
    return 9 * DIM * DIM * 8 + 0.3e9 if N_SITES <= ISOMETRY_MAX_N else 40e9


def prepare_sweep(lam_all, J2, tag):
    """Ground states of one sweep, with the degenerate part excluded (everything up to the last degenerate lambda)."""
    phis, energies, gaps, spins, (sx, sy, sd) = ground_states(lam_all, J2)
    trim_edge, i0 = None, 0
    deg = np.where(gaps < DEG_TOL)[0]
    if deg.size:
        i0 = int(deg.max()) + 1
        if i0 >= len(lam_all) - 2:
            raise RuntimeError(f"{tag}: ground state degenerate over (almost) the whole sweep")
        trim_edge = float(np.sqrt(lam_all[i0 - 1] * lam_all[i0]))
        print(f"[{tag}] degenerate ground state (gap < {DEG_TOL:g}) for lambda <= {lam_all[i0-1]:.4g}: "
              f"excluded; sweep starts at lambda = {lam_all[i0]:.4g} (crossing near {trim_edge:.4g})", flush=True)
    sl = slice(i0, None)
    return dict(J2=J2, tag=tag, lam=lam_all[sl], phis=phis[sl], energies=energies[sl], gaps=gaps[sl],
                spins=spins[sl], extra={"<S.S> horizontal (per bond)": sx[sl], "<S.S> vertical (per bond)": sy[sl],
                                        "<S.S> diagonal (per bond)": sd[sl], "GS total spin S": spins[sl]},
                trim_edge=trim_edge)


def merge_pairs(sw, chunks):
    chunks = sorted(chunks, key=lambda c: c["ci"])
    cat = lambda key: np.concatenate([c[key] for c in chunks], axis=0)
    B = get_basis()
    keys = B["loc_keys"]; kidx = B["kidx"]
    mid = np.sqrt(sw["lam"][:-1] * sw["lam"][1:])
    w, w_cat_all, rw, q = cat("w"), cat("w_cat"), cat("rw"), cat("q")
    qw1 = cat("qw1")
    rw_k, q_k = cat("rw_k"), cat("q_k")
    diag = dict(mid=mid, w=w, rw_k=rw_k, q_k=q_k, w_cat={k: w_cat_all[:, :, kidx[k]] for k in keys},
                rw_cat={k: rw[:, kidx[k]] for k in keys}, q_cat={k: q[:, kidx[k]] for k in keys})
    closure = max(float(np.nanmax(np.abs(w.sum(axis=1) - 1.0))), float(np.nanmax(np.abs(w_cat_all.sum(axis=2) - w))),
                  float(np.nanmax(np.abs(q.sum(axis=1) - 1.0))), float(np.nanmax(np.abs(rw.sum(axis=1) - 1.0))),
                  float(np.nanmax(np.abs(q_k.sum(axis=1) - 1.0))), float(np.nanmax(np.abs(rw_k.sum(axis=1) - 1.0))))
    if closure > 1e-6:
        print(f"[WARNING] {sw['tag']}: weight closure violated: {closure:.1e}")
    conv = cat("conv").astype(bool)
    info = dict(n_iter=cat("n_iter").astype(float), q_rel_change=cat("q_rel"), h_rel_change=cat("h_rel"))
    checks = dict(max_w_odd_rho=float(np.nanmax(cat("odd_rho"))), max_w_odd_A=float(np.nanmax(cat("odd_A"))),
                  n_conv=int(conv.sum()), n_pairs=len(conv), mean_iter=float(np.mean(info["n_iter"])),
                  min_gap=float(sw["gaps"].min()), closure=closure)
    print(f"[{sw['tag']}] {checks['n_conv']}/{checks['n_pairs']} pairs converged, mean iterations "
          f"{checks['mean_iter']:.0f}; closure {closure:.1e}", flush=True)
    if max(checks["max_w_odd_rho"], checks["max_w_odd_A"]) > 1e-8:       # odd-k weight is exactly 0 for singlets: report only a real violation
        print(f"[WARNING] {sw['tag']}: non-zero odd-k weight (Delta-rho {checks['max_w_odd_rho']:.1e}, A* {checks['max_w_odd_A']:.1e})", flush=True)
    G, Gmean = plaquette_correlations(cat("qexp"), cat("qq"))
    wp, w_plaq, w_other = plaquette_w4(cat("flip_c"), cat("a_den"))
    ki = B["kidx"]["flip4"]
    clo = float(np.nanmax(np.abs(w_plaq + w_other - w_cat_all[:, 3, ki])))
    if clo > 1e-8:
        print(f"[WARNING] {sw['tag']}: plaquette + other 4-flip weight differs from the k=4 4-flip weight by {clo:.1e}")
    plaq = dict(qexp=cat("qexp"), G=G, Gmean=Gmean, w4_per_plaq=wp, w4_plaq=w_plaq, w4_other=w_other, closure=clo)
    return dict(J2=sw["J2"], lam=sw["lam"], mid=mid, qw1=qw1, plaq=plaq, conv=conv, info=info, diag=diag,
                chi=compute_qw1_susceptibilities(sw["lam"], mid, qw1), energies=sw["energies"], gaps=sw["gaps"],
                extra=sw["extra"], checks=checks, trim_edge=sw["trim_edge"], flip_c=cat("flip_c"), a_den=cat("a_den"),
                wall=float(sum(c["wall"] for c in chunks)))


def run(args):
    global LAM_MIN_PLOT, LAM_MAX_PLOT
    rows, cols = args.lattice
    configure_lattice(rows, cols)
    base_dir = os.path.abspath(args.outdir) if args.outdir else os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(base_dir, f"heisenberg_out_{ROWS}x{COLS}")
    os.makedirs(outdir, exist_ok=True)
    lam_all = np.round(np.logspace(np.log10(args.lam_min), np.log10(args.lam_max), args.n_lam), 12)
    LAM_MIN_PLOT, LAM_MAX_PLOT = float(lam_all[0]) / 1.1, float(lam_all[-1]) * 1.1
    J2_nz = float(args.J2 if args.J2 is not None else J2_NONZERO)
    print("=================================================================")
    print(f"  Heisenberg {ROWS}x{COLS} ({N_SITES} spins) -- QW1/A* lambda=Jy/Jx sweeps, T=0, full 2^{N_SITES} space")
    print(f"  lambda {lam_all[0]:g}..{lam_all[-1]:g} ({args.n_lam} log-spaced), J1={J1}, J2 in (0, {J2_nz:g}), SU(2) blocks")
    print("=================================================================", flush=True)
    t_start = time.time()
    sweeps = [prepare_sweep(lam_all, 0.0, f"{ROWS}x{COLS} J2=0"), prepare_sweep(lam_all, J2_nz, f"{ROWS}x{COLS} J2={J2_nz:g}")]
    n_workers, src = args.n_workers, "--n-workers"
    if n_workers is None:
        n_workers, src = _job_cpus()
    mem = _avail_mem_bytes()
    if args.n_workers is None and mem:
        cap = max(1, int(0.85 * mem / worker_memory_estimate()))
        if cap < n_workers:
            print(f"[pool] memory ({mem/1e9:.0f} GB available, ~{worker_memory_estimate()/1e9:.1f} GB per worker): "
                  f"workers limited {n_workers} -> {cap}", flush=True)
            n_workers = cap
    solver_opts = dict(admm_rho=args.admm_rho, max_iter=args.max_iter, tol_q=args.tol_q, tol_h=args.tol_h)
    ckdir = os.path.join(base_dir, f"_checkpoints_{ROWS}x{COLS}")   # restart checkpoints live NEXT TO the script, not in the output folder
    os.makedirs(ckdir, exist_ok=True)
    tasks = []
    for si, sw in enumerate(sweeps):
        for k in range(len(sw["lam"]) - 1):
            sig = hashlib.md5(repr((ROWS, COLS, sw["J2"], sw["lam"][k:k + 2].tolist(), sorted(solver_opts.items()),
                                    K_FLIP_SELECT, "v6")).encode()).hexdigest()[:12]
            tasks.append((ROWS, COLS, sw["tag"], k, sw["phis"][k], sw["phis"][k + 1], solver_opts,
                          os.path.join(ckdir, f"s{si}_p{k}_{sig}.pkl"), sw["lam"][k:k + 2], si))
    tasks.sort(key=lambda t: -t[3])        # large lambda (the slowest pairs) first: better load balance
    n_workers = max(1, min(n_workers, len(tasks)))
    n_done = sum(os.path.exists(t[7]) for t in tasks)
    print(f"[pool] {len(tasks)} tasks (one per adjacent lambda pair, both sweeps; {n_done} already checkpointed) on "
          f"{n_workers} worker process(es) (from {src}); tol_q={args.tol_q:g}, tol_h={args.tol_h:g}", flush=True)
    get_blocks(); get_basis()                                    # built once, shared with the workers by fork
    if n_workers > 1:
        with mp.Pool(processes=n_workers) as pool:
            outs = list(pool.imap_unordered(solve_pair, tasks, chunksize=1))
    else:
        outs = [solve_pair(t) for t in tasks]
    by_sweep = [[] for _ in sweeps]
    for o in outs:
        by_sweep[o["si"]].append(o)
    results = [merge_pairs(sw, by_sweep[si]) for si, sw in enumerate(sweeps)]
    wall = time.time() - t_start
    os.chdir(outdir)
    B = get_basis()
    plot_qw1_chi(results)
    plot_astar_diagnostics_suite(results, B)
    plot_plaquette_correlations(results)
    plot_w4_plaquette_split(results)
    xlsx = f"qw1_{ROWS}x{COLS}_results.xlsx"
    save_results_excel(xlsx, args, results, B, wall)
    run_revision_figures(xlsx)
    print(f"\n[primary sweep done] {ROWS}x{COLS}: outputs in {os.getcwd()}  ({wall:.0f}s wall)", flush=True)
    if not args.no_rho_sweep:
        run_rho_sweep(args, sweeps, results, solver_opts, ckdir, n_workers, xlsx)
    print(f"\n[done] {ROWS}x{COLS}: outputs in {os.getcwd()}  ({time.time() - t_start:.0f}s wall in total)", flush=True)


RHO_QK_KS = ((2, 4), (6, 8))          # k pairs of the q_k-vs-a figure: rows (2,2) layout; columns = J2 = 0 | J2 != 0
FS_QK = dict(tick=11.5, label=13, leg=10.5, title=12, sup=14)   # large fonts: legible at small figure sizes


def plot_qk_admm_rho(lat_title, sweeps_data, outstem="fig9b_qk_admm_rho"):
    """q_k = W_{1,k}/W_1 vs lambda for every admm_rho a on the reduced pair set.  (2,2) panels:
         (1,1) k=2,4  J2=0 | (1,2) k=2,4  J2!=0 | (2,1) k=6,8  J2=0 | (2,2) k=6,8  J2!=0.
    Colour = a, marker = k (marker of k = SERIES_MARKERS[k-1], as everywhere else).  Open markers: pair not converged.
    sweeps_data: [ {J2, mid, q: {a: (n_pairs, N) array of q_k}, conv: {a: bool array}} ] for J2 = 0 and J2 != 0."""
    configure_plot_style()
    from matplotlib.ticker import MaxNLocator
    with plt.rc_context({"font.size": FS_QK["tick"], "legend.fontsize": FS_QK["leg"], "legend.frameon": False}):
        fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.0), constrained_layout=True)
        for r, kk in enumerate(tuple(tuple(k for k in kp if k <= N_SITES) for kp in RHO_QK_KS)):
            for c, sd in enumerate(sweeps_data):
                ax = axs[r, c]; ymin, ymax = 1e9, -1e9
                for j, a in enumerate(sorted(sd["q"])):
                    col = SERIES_COLORS[j % len(SERIES_COLORS)]
                    for k in kk:
                        y = sd["q"][a][:, k - 1]; x = sd["mid"]
                        ax.plot(x, y, ls="-", lw=1.4, color=col, marker=SERIES_MARKERS[k - 1], ms=5.0, mfc=col, mec=col, mew=0.8, zorder=3)
                        bad = ~np.asarray(sd["conv"][a], bool)
                        if bad.any():
                            ax.plot(x[bad], y[bad], ls="", marker=SERIES_MARKERS[k - 1], ms=5.0, mfc="white", mec=col, mew=0.9, zorder=4)
                        ymin, ymax = min(ymin, float(np.nanmin(y))), max(ymax, float(np.nanmax(y)))
                ax.set_xscale("log"); ax.set_xlim(LAM_MIN_PLOT, LAM_MAX_PLOT)
                ax.axvline(LAM_ISO, color=ISO_COLOR, ls=":", lw=1.2, zorder=1)
                span = ymax - min(ymin, 0.0)
                ax.set_ylim(min(ymin, 0.0) - 0.03 * span, ymax + 0.40 * span)          # headroom: the legend never covers data
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4)); ax.tick_params(labelsize=FS_QK["tick"], length=4)
                hs = [Line2D([], [], color=SERIES_COLORS[j % len(SERIES_COLORS)], lw=1.6, label=rf"$a={a:g}$") for j, a in enumerate(sorted(sd["q"]))]
                hs += [Line2D([], [], color="0.25", lw=0, marker=SERIES_MARKERS[k - 1], ms=5.5, label=rf"$k={k}$") for k in kk]
                ax.legend(handles=hs, loc="upper center", ncol=3, handlelength=1.3, columnspacing=0.9, labelspacing=0.25,
                          handletextpad=0.4, borderaxespad=0.25, fontsize=FS_QK["leg"])
                if r == 0:
                    ax.set_title(rf"$J_2={sd['J2']:g}$", fontsize=FS_QK["title"], pad=4)
                if c == 0:
                    ax.set_ylabel(r"$q_k=W_{1,k}/W_1$", fontsize=FS_QK["label"])
                if r == 1:
                    ax.set_xlabel(r"$\lambda$", fontsize=FS_QK["label"])
        fig.suptitle(lat_title, fontsize=FS_QK["sup"])
        _savefig(fig, outstem)


def _rho_tasks(sw, solver_opts, ckdir, a, k, si_tag, si_id, tagname):
    opts = dict(solver_opts, admm_rho=a)
    sig = hashlib.md5(repr((ROWS, COLS, sw["J2"], sw["lam"][k:k + 2].tolist(), sorted(opts.items()),
                            K_FLIP_SELECT, "v6")).encode()).hexdigest()[:12]          # signature UNCHANGED -> old checkpoints are reused
    return (ROWS, COLS, f"{ROWS}x{COLS} J2={sw['J2']:g} a={a:g}", int(k), sw["phis"][k], sw["phis"][k + 1], opts,
            os.path.join(ckdir, f"{tagname}{a:g}_p{k}_{sig}.pkl"), sw["lam"][k:k + 2], si_id)


def run_rho_sweep(args, sweeps, results, solver_opts, ckdir, n_workers, xlsx):
    """admm_rho sweep for BOTH sweeps (J2 = 0 and J2 != 0), started only after the primary sweep is finished.
    Other rho values: RHO_PAIR_FRACTION of the lambda pairs (same pairs for every rho).  The default rho is NOT recomputed:
    its curves are cut out of the full sweeps.  Checkpoints of the earlier J2 = 0 a-scan (rho<a>_p<k>_<sig>.pkl) are found
    again (same signature), so only the J2 != 0 pairs (rhoB<a>_p<k>_<sig>.pkl) are new work.
    Outputs: fig9_w4_plaq_admm_rho (J2 = 0, as before), fig9b_qk_admm_rho (q_k, (2,2) panels), Excel sheets
    w4plaq_vs_admm_rho, qk_vs_admm_rho_J2zero/_J2nonzero, spread_qk_vs_admm_rho."""
    t0 = time.time()
    sels = [select_rho_pairs(len(sw["lam"]) - 1) for sw in sweeps]       # per sweep (a trimmed degenerate edge shortens a sweep)
    sel, npairs = sels[0], len(sweeps[0]["lam"]) - 1
    rho_default = float(solver_opts["admm_rho"])
    others = [a for a in RHO_VALUES if abs(a - rho_default) > 1e-15]
    tasks = []
    for si, sw in enumerate(sweeps):
        for j, a in enumerate(others):
            for k in sels[si]:
                tasks.append(_rho_tasks(sw, solver_opts, ckdir, a, k, si, (100 if si == 0 else 200) + j, "rho" if si == 0 else "rhoB"))
    tasks.sort(key=lambda t: -t[3])
    nw = max(1, min(n_workers, RHO_MAX_WORKERS, len(tasks)))
    n_done = sum(os.path.exists(t[7]) for t in tasks)
    print(f"\n[rho sweep] admm_rho {others} + default {rho_default:g} (reused), both J2: {len(sel)} of {npairs} lambda pairs, "
          f"{len(tasks)} tasks ({n_done} already checkpointed -> {len(tasks) - n_done} to solve) on {nw} worker process(es)", flush=True)
    if nw > 1:
        with mp.Pool(processes=nw) as pool:
            outs = list(pool.imap_unordered(solve_pair, tasks, chunksize=1))
    else:
        outs = [solve_pair(t) for t in tasks]
    rho_data, qk_data, worst = None, [], 0.0
    for si, (sw, r) in enumerate(zip(sweeps, results)):
        sel_s = sels[si]
        mid = r["mid"][sel_s]
        q = {rho_default: np.asarray(r["diag"]["q_k"])[sel_s]}
        cvd = {rho_default: np.asarray(r["conv"])[sel_s].astype(bool)}
        w4 = {rho_default: (mid, r["plaq"]["w4_plaq"][sel_s], r["conv"][sel_s])}
        for j, a in enumerate(others):
            ch = sorted((o for o in outs if o["si"] == (100 if si == 0 else 200) + j), key=lambda o: o["ci"])
            q[a] = np.array([np.asarray(o["q_k"])[0] for o in ch])
            cvd[a] = np.array([bool(o["conv"][0]) for o in ch])
            nit = np.array([float(o["n_iter"][0]) for o in ch])
            print(f"[rho J2={sw['J2']:g} a={a:g}] {int(cvd[a].sum())}/{len(cvd[a])} pairs converged, mean iterations {nit.mean():.0f}", flush=True)
            if si == 0:
                w4[a] = (mid, np.array([float(plaquette_w4(o["flip_c"], o["a_den"])[1][0]) for o in ch]), cvd[a])
        for a in q:                                        # sum rule: sum_k q_k = 1 for every a, every pair
            worst = max(worst, float(np.abs(np.nansum(q[a], axis=1) - 1.0).max()))
        qk_data.append(dict(J2=sw["J2"], mid=mid, q=q, conv=cvd))
        if si == 0:
            rho_data = w4
    print(f"[rho sweep] sum rule: max |sum_k q_k - 1| over a, pairs, both J2 = {worst:.2e}", flush=True)
    assert worst < 1e-6, "sum_k q_k != 1 in the a-scan"
    # the a = 0.001 curve of the w4 figure keeps the old rule (dropped if mostly not converged); the q_k figure shows all a, open markers = not converged
    amin = min(RHO_VALUES)
    if amin in rho_data and np.mean(rho_data[amin][2]) < RHO_MIN_CONV:
        print(f"[rho a={amin:g}] only {np.mean(rho_data[amin][2]):.0%} of the pairs converged: a={amin:g} not shown in fig9 (shown with open markers in fig9b)", flush=True)
        rho_data.pop(amin)
    plot_w4_plaq_admm_rho(results[0], rho_data)
    plot_qk_admm_rho(rf"{LATS()} Heisenberg", qk_data)
    dfw = pd.DataFrame({"lambda_mid": results[0]["mid"][sel]})
    for a in sorted(rho_data):
        dfw[f"w4_plaq_a={a:g}"] = rho_data[a][1]
        dfw[f"converged_a={a:g}"] = rho_data[a][2].astype(int)
    spread = []
    with pd.ExcelWriter(xlsx, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        _sheet(writer, "w4plaq_vs_admm_rho", dfw, index=False)
        for sd, tg in zip(qk_data, ("J2zero", "J2nonzero")):
            df = pd.DataFrame({"lambda_mid": sd["mid"]})
            for a in sorted(sd["q"]):
                for k in range(1, N_SITES + 1):
                    if np.nanmax(np.abs(sd["q"][a][:, k - 1])) > 1e-12:
                        df[f"q_k{k}_a={a:g}"] = sd["q"][a][:, k - 1]
                df[f"converged_a={a:g}"] = sd["conv"][a].astype(int)
            _sheet(writer, f"qk_vs_admm_rho_{tg}", df, index=False)
            for k in range(1, N_SITES + 1):
                st = np.array([sd["q"][a][:, k - 1] for a in sorted(sd["q"])])
                if np.nanmax(np.abs(st)) < 1e-12:
                    continue
                st2 = np.array([sd["q"][a][:, k - 1] for a in sorted(sd["q"]) if a >= 0.01])
                spread.append(dict(J2=sd["J2"], k=k, max_spread_all_a=float(np.nanmax(st.max(0) - st.min(0))),
                                   max_spread_a_ge_0p01=float(np.nanmax(st2.max(0) - st2.min(0)))))
        _sheet(writer, "spread_qk_vs_admm_rho", pd.DataFrame(spread), index=False)
    print(pd.DataFrame(spread).to_string(index=False), flush=True)
    print(f"[rho sweep] done ({time.time() - t0:.0f}s): fig9_w4_plaq_admm_rho.pdf, fig9b_qk_admm_rho.pdf, sheets w4plaq_vs_admm_rho, "
          f"qk_vs_admm_rho_*, spread_qk_vs_admm_rho", flush=True)


def run_revision_figures(xlsx):
    """Final manuscript figures (vector PDF) of every lattice whose result workbook is in the sibling output folders."""
    try:
        ff_run_final_figures(os.path.dirname(os.path.dirname(os.path.abspath(xlsx))))
    except Exception as e:                              # never lose a finished run because of an extra figure
        print(f"[final figures] skipped: {e!r}", flush=True)


# =========================================================================
# PART 10 -- SELF-CHECK (small lattices): block algebra vs dense matrices
# =========================================================================
def _dense_heisenberg(lam, J2):
    n = N_SITES
    P = {"I": np.eye(2), "X": np.array([[0, 1.0], [1.0, 0]]), "Z": np.diag([1.0, -1.0])}
    Y = np.array([[0, -1j], [1j, 0]])

    def sdot(i, j):
        out = np.zeros((DIM, DIM), dtype=complex)
        for A in (P["X"], Y, P["Z"]):
            ops = [np.eye(2)] * n
            ops = list(ops); ops[i] = A; ops[j] = A
            out += 0.25 * reduce(np.kron, ops)
        return out.real
    H = np.zeros((DIM, DIM))
    for (i, j) in BONDS_X:
        H += J1 * sdot(i, j)
    for (i, j) in BONDS_Y:
        H += J1 * lam * sdot(i, j)
    for (i, j) in BONDS_D:
        H += J2 * sdot(i, j)
    return H


def run_check(args):
    rows, cols = args.lattice
    configure_lattice(rows, cols)
    assert N_SITES <= 10, "--check builds dense matrices: use a lattice with N <= 10"
    F = get_blocks()
    rng = np.random.default_rng(5)
    X = rng.standard_normal(F.D)
    for V in F.views(X):
        V[:] = 0.5 * (V + V.T)
    Xd = F.to_dense(X)
    Xb, res = F.to_blocks(Xd)
    ok = np.allclose(Xb, X) and res < 1e-12
    n = N_SITES

    def erase_dense(Xd, s):
        T = Xd.reshape((2,) * (2 * n))
        tr = np.trace(T, axis1=s, axis2=n + s)
        T2 = np.einsum(tr, [i for i in range(2 * n) if i not in (s, n + s)], np.eye(2) / 2, [s, n + s], list(range(2 * n)))
        return T2.reshape(DIM, DIM)

    for s in range(n):
        ok &= np.allclose(F.to_dense(F.E(X, s)), erase_dense(Xd, s), atol=1e-10)
    print(f"[check] {ROWS}x{COLS}: operator space {F.D}, largest block {max(F.m)}: round trip + erase maps "
          f"{'OK' if ok else 'FAIL'}", flush=True)
    good = ok
    for J2 in (0.0, 0.5):
        lams = np.array([0.3, 1.0, 3.0])
        phis, E, g, spin, (sx, sy, sd) = ground_states(lams, J2)
        for i, lam in enumerate(lams):
            w, V = np.linalg.eigh(_dense_heisenberg(lam, J2))
            e_ok = abs(w[0] - E[i]) < 1e-9 and abs((w[1] - w[0]) - g[i]) < 1e-9 if spin[i] == 0 else abs(w[0] - E[i]) < 1e-9
            if phis[i] is not None:
                psi = F.singlet_state(phis[i])
                e_ok &= abs(psi @ _dense_heisenberg(lam, J2) @ psi - w[0]) < 1e-9
            good &= bool(e_ok)
        print(f"[check] {ROWS}x{COLS} J2={J2:g}: block ground state vs dense ED {'OK' if good else 'FAIL'}", flush=True)
    print("CHECK", "PASSED" if good else "FAILED", flush=True)



# =========================================================================
# FINAL MANUSCRIPT FIGURES (vector PDF)  -- merged from qw1_revision_figures.py, regen_combined.py and regen_bonds_gap.py
#   rv_* : plaquette r_AB, operator types, d_k | q_k | q_k^tr        ff_* : combined per-k figures, G*_AB, bond correlators + gap
# Reads the result workbooks written by the QW1 run scripts anywhere under <root> (heisenberg_out_<lat>/, hubbard_out_<lat>/) and writes
# <root>/final_figures/*.pdf.  Called at the end of every run (the last lattice to finish therefore yields the complete set) and by
#   python <this script> --figures-only [--outdir <root>]
# =========================================================================
import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MaxNLocator, FixedLocator

# ===== A. revision figures (names prefixed rv_) =====
rv_SWEEP_COLORS = ["#0072B2", "#D55E00"]
rv_SWEEP_MARKERS = ["o", "s"]
rv_SERIES_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#882255", "#44AA99", "#999933",
                 "#117733", "#AA4499", "#661100", "#6699CC", "#DDCC77", "#888888", "#332288", "#CC6677", "#AA7744", "#4477AA"]
rv_SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "*", "d", "H", "8", "+", "x", "1", "2", "3"]
rv_DASHED = (0, (4, 2))
rv_ISO_COLOR = "#B2182B"
rv_LAM_ISO = 1.0
rv_LAM_MIN_PLOT, rv_LAM_MAX_PLOT = 10 ** -1.55, 10 ** 1.55
rv_TYPE_MIN = 1e-2                                   # Fig. 6: only operator types above this

rv_PLOT_RC = {"font.size": 10, "axes.labelsize": 11.5, "axes.titlesize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
           "legend.fontsize": 8.5, "legend.frameon": False}


def rv_configure_plot_style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
        "axes.labelsize": 11.5, "axes.titlesize": 10.5, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 8.5, "legend.frameon": False,
        "lines.linewidth": 1.3, "lines.markersize": 4, "axes.grid": False})


rv_J2_LABELS = [r"$J_2=0$", r"$J_2=0.5$"]
rv_TAGS = ["J2zero", "J2nonzero"]


def rv_draw(ax, x, y, si, series=None, label=None, ms=3.4, nmark=25, color=None):
    x = np.asarray(x); n = len(x)
    c = color or (rv_SWEEP_COLORS[si] if series is None else rv_SERIES_COLORS[series % len(rv_SERIES_COLORS)])
    m = rv_SWEEP_MARKERS[si] if series is None else rv_SERIES_MARKERS[series % len(rv_SERIES_MARKERS)]
    step = max(1, n // nmark)
    ax.plot(x, y, ls="-" if si == 0 else rv_DASHED, lw=1.3 if si == 0 else 1.2, color=c, marker=m, ms=ms,
            mfc=c if si == 0 else "white", mec=c, mew=0.9, markevery=(si * (step // 2), step), label=label, zorder=3 + si)


def rv_sweep_proxies():
    return [Line2D([0], [0], color="0.25", ls="-" if si == 0 else rv_DASHED, marker=rv_SWEEP_MARKERS[si], ms=3.4,
                   mfc="0.25" if si == 0 else "white", mec="0.25", label=rv_J2_LABELS[si]) for si in range(2)]


def rv_log_axis(ax):
    ax.set_xscale("log"); ax.set_xlim(rv_LAM_MIN_PLOT, rv_LAM_MAX_PLOT)
    ax.axvline(rv_LAM_ISO, color=rv_ISO_COLOR, ls=":", lw=1.2, zorder=1)
    ax.set_xlabel(r"$\lambda$")


def rv_sci_y(ax, lim=(-1, 2)):
    ax.ticklabel_format(axis="y", style="sci", scilimits=lim, useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(9.5)


def rv_headroom(ax, rows):
    lo, hi = ax.get_ylim()
    f = min(0.08 * rows + 0.03, 0.6)
    ax.set_ylim(lo, lo + (hi - lo) / (1.0 - f))


def rv_save(fig, out, stem):
    os.makedirs(out, exist_ok=True); p = os.path.join(out, stem + ".pdf"); fig.savefig(p); plt.close(fig); print("[fig]", p); return p


def rv_load(xdir, name):
    return pd.read_excel(os.path.join(xdir, name), sheet_name=None)


def rv_lat_title(lat, model="Heisenberg"):
    r, c = lat.split("x"); return rf"${r}\times{c}$ {model}"


def rv_rAB_tables(X):
    pl = X["Plaq_list"].iloc[:, 0].astype(str).tolist() if "Plaq_list" in X else None
    out = []
    for t in rv_TAGS:
        g = X["Plaq_G_" + t]
        lam = g["lambda (midpoint)"].astype(float).values
        cols = [c for c in g.columns if c.endswith(" mean")]
        G = {}
        for c in cols:
            a, b = c[2:-5].split(")_(")
            G[("(" + a + ")", "(" + b + ")")] = g[c].astype(float).values.copy() if False else g[c].astype(float).values
        # keys came as "(0,0)_(0,1) mean" -> rebuild robustly
        G = {}
        for c in cols:
            body = c[2:-5]
            i = body.index(")_(")
            A, B = body[:i + 1], body[i + 2:]
            G[(A, B)] = g[c].astype(float).values
        r = {}
        for (A, B), v in G.items():
            if A == B:
                continue
            den = np.sqrt(np.maximum(G[(A, A)], 0) * np.maximum(G[(B, B)], 0))
            r[(A, B)] = np.divide(v, den, out=np.full_like(v, np.nan), where=den > 0)
        out.append(dict(lam=lam, G=G, r=r))
    return out


def rv_group_equal(curves, tol=5e-3):
    """Group curves that agree within tol * max|r| over both sweeps (mirror-symmetric plaquette pairs)."""
    scale = max(np.nanmax(np.abs(v)) for cs in curves.values() for v in cs)
    groups = []
    for key, cs in curves.items():
        for g in groups:
            if all(np.nanmax(np.abs(a - b)) <= tol * scale for a, b in zip(cs, curves[g[0]])):
                g.append(key); break
        else:
            groups.append([key])
    return groups


def rv_fig7b_rAB(xdir, out, lat="2x4"):
    X = rv_load(xdir, f"qw1_{lat}_results.xlsx")
    T = rv_rAB_tables(X)
    keys = list(T[0]["r"].keys())
    curves = {k: [T[0]["r"][k], T[1]["r"][k]] for k in keys}
    groups = rv_group_equal(curves)
    rmax = max(np.nanmax(np.abs(v)) for cs in curves.values() for v in cs)
    assert rmax <= 1 + 1e-9, f"|r_AB| > 1 ({rmax})"
    fig, ax = plt.subplots(1, 1, figsize=(3.9 * 1.15, 3.3), constrained_layout=True)
    for gi, g in enumerate(groups):
        A, B = g[0]
        lab = r"$r_{%s,%s}$" % (A.replace("(", "").replace(")", "").replace(",", ""), B.replace("(", "").replace(")", "").replace(",", ""))
        if len(g) > 1:
            lab += " (=" + ", ".join(r"$r_{%s,%s}$" % (a.strip("()").replace(",", ""), b.strip("()").replace(",", "")) for a, b in g[1:]) + ")"
        for si in range(2):
            rv_draw(ax, T[si]["lam"], curves[g[0]][si], si, series=gi, label=lab if si == 0 else None, ms=3.2, nmark=14)
    rv_log_axis(ax); ax.axhline(0, color="0.5", lw=0.6, zorder=1)
    ax.set_ylabel(r"$r_{AB}=G_{AB}/\sqrt{G_{AA}G_{BB}}$")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.35 * (hi - lo))
    h, l = ax.get_legend_handles_labels()
    ax.add_artist(ax.legend(h, l, loc="upper left", ncol=1, handlelength=1.4, labelspacing=0.15, borderaxespad=0.3, fontsize=8.0))
    ax.legend(handles=rv_sweep_proxies(), loc="lower right", handlelength=1.8, labelspacing=0.25, borderaxespad=0.3)
    fig.suptitle(rv_lat_title(lat) + r": normalised plaquette correlations", fontsize=10.5)
    rv_save(fig, out, f"{ {'2x4': 'fig7b', '2x6': 'fig7c', '3x4': 'fig7d'}.get(lat, 'fig7x') }_plaquette_rAB_{lat}")
    return {str(k): [(float(np.nanmin(v)), float(np.nanmax(v))) for v in cs] for k, cs in curves.items()}, rmax


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 5: d_k | q_k | q_k^tr
# ---------------------------------------------------------------------------------------------------------------------
def rv_fig5_three(xdir, out, lat="3x4", qtr_npz=None):
    X = rv_load(xdir, f"qw1_{lat}_results.xlsx")
    N = int(lat.split("x")[0]) * int(lat.split("x")[1])
    D = [X["Astar_diag_" + t] for t in rv_TAGS]
    LAMS = [d["lambda (midpoint)"].astype(float).values for d in D]      # a trimmed J2 != 0 sweep can be shorter
    ks = [k for k in range(1, N + 1) if max(np.nanmax(np.abs(d[f"DeltaRho_weight_k{k}"].values)) for d in D) > 1e-5]
    qtr = None
    if qtr_npz and os.path.exists(qtr_npz):
        z = np.load(qtr_npz); qtr = [z["J2zero_qtr"], z["J2nonzero_qtr"]]
    fig, axs = plt.subplots(1, 3, figsize=(3 * 3.5 + 0.9, 3.4), constrained_layout=True)
    maxdiff = 0.0
    for k in ks:
        for si, d in enumerate(D):
            dk = d[f"DeltaRho_weight_k{k}"].astype(float).values; qk = d[f"W1_share_k{k}"].astype(float).values
            qt = dk if qtr is None else qtr[si][:, k - 1]
            maxdiff = max(maxdiff, float(np.abs(qt - dk).max()))
            rv_draw(axs[0], LAMS[si], dk, si, series=k - 1, label=rf"$k={k}$" if si == 0 else None, ms=3.0)
            rv_draw(axs[1], LAMS[si], qk, si, series=k - 1, ms=3.0)
            rv_draw(axs[2], LAMS[si], qt, si, series=k - 1, ms=3.0)
    titles = [r"$\Delta\rho$ share by locality", r"$W_1$ share by locality", r"trace-norm share by locality"]
    ylabs = [r"$\|\Delta r_{k}\|^2/\|\Delta r\|^2$", r"$W_{1,k}/W_1$", r"$q_k^{\rm tr}$"]
    for ax, t, y in zip(axs, titles, ylabs):
        rv_log_axis(ax); ax.set_title(t, pad=3); ax.set_ylabel(y)
    axs[1].axhline(0, color="0.5", lw=0.6, zorder=1)
    h, l = axs[0].get_legend_handles_labels(); px = rv_sweep_proxies()
    fig.legend(h + px, l + [p.get_label() for p in px], loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(rv_lat_title(lat), fontsize=10.5)
    rv_save(fig, out, f"fig5_{lat}_dk_qk_qtr")
    # trace-norm panel alone, same format as the other Fig. 5 panels
    fig, ax = plt.subplots(1, 1, figsize=(3.5 + 1.0, 3.4), constrained_layout=True)
    for k in ks:
        for si, d in enumerate(D):
            dk = d[f"DeltaRho_weight_k{k}"].astype(float).values
            qt = dk if qtr is None else qtr[si][:, k - 1]
            rv_draw(ax, LAMS[si], qt, si, series=k - 1, label=rf"$k={k}$" if si == 0 else None, ms=3.0)
    rv_log_axis(ax); ax.set_title(r"trace-norm share by locality", pad=3); ax.set_ylabel(r"$q_k^{\rm tr}$")
    h, l = ax.get_legend_handles_labels(); px = rv_sweep_proxies()
    fig.legend(h + px, l + [p.get_label() for p in px], loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(rv_lat_title(lat), fontsize=10.5)
    rv_save(fig, out, f"fig5c_trace_norm_qk_{lat}")
    return maxdiff


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 6, Heisenberg half: operator types (3x4)
# ---------------------------------------------------------------------------------------------------------------------
rv_TYPE_ORDER = [("ising", r"Ising $S^zS^z$"), ("flip2_NN-x", r"exchange NN-$x$"), ("flip2_NN-y", r"exchange NN-$y$"),
              ("flip2_NNN", r"exchange diagonal"), ("flip2_far", r"exchange far"), ("multi", r"multi-flip ($f\geq4$)")]


def rv_type_curves(X, split_multi=False):
    """w_type = sum_k w_k of the type (share of the QKP norm);  q_type = W1 share of the type.  Both sum to 1 over all types."""
    A = [X["Astar_by_cat_" + t] for t in rv_TAGS]
    N = max(int(c.split("_w")[-1]) for c in A[0].columns if "_w" in c and c.split("_w")[-1].isdigit())
    allc = sorted({c.rsplit("_w", 1)[0] for c in A[0].columns if "_w" in c and c.split("_w")[-1].isdigit()},
                  key=lambda s: s)
    out = {}
    for si, a in enumerate(A):
        lam = a["lambda (midpoint)"].astype(float).values
        w = {c: sum(a[f"{c}_w{k}"].astype(float).values for k in range(1, N + 1) if f"{c}_w{k}" in a) for c in allc}
        q = {c: a[f"{c}_QW1_contribution"].astype(float).values for c in allc}
        single = ["ising", "flip1", "flip2_NN-x", "flip2_NN-y", "flip2_NNN", "flip2_far", "flip3"]
        multi = [c for c in allc if c not in single and c.startswith("flip")]
        types = {"ising": ["ising"], "flip1": ["flip1"], "flip2_NN-x": ["flip2_NN-x"], "flip2_NN-y": ["flip2_NN-y"],
                 "flip2_NNN": ["flip2_NNN"], "flip2_far": ["flip2_far"], "flip3": ["flip3"]}
        if split_multi:
            types["flip4"] = ["flip4"]; types["flip6+"] = [c for c in multi if c != "flip4"]
        else:
            types["multi"] = multi
        for t, cs in types.items():
            out.setdefault(t, [None, None])[si] = (lam, sum(w[c] for c in cs), sum(q[c] for c in cs))
    return out


def rv_fig6_heis(xdir, out, lat="3x4", split_multi=False):
    X = rv_load(xdir, f"qw1_{lat}_results.xlsx")
    T = rv_type_curves(X, split_multi)
    labels = dict(rv_TYPE_ORDER); labels.update({"flip1": r"single flip", "flip3": r"3-flip", "flip4": r"4-flip ($f=4$)", "flip6+": r"$f\geq6$"})
    order = [t for t, _ in rv_TYPE_ORDER if t in T] + [t for t in ("flip4", "flip6+") if t in T]
    keep = [t for t in order if max(np.nanmax(np.abs(T[t][si][1])) for si in range(2)) > rv_TYPE_MIN
            or max(np.nanmax(np.abs(T[t][si][2])) for si in range(2)) > rv_TYPE_MIN]
    sw = sum(np.nansum([T[t][0][1] for t in T], axis=0)); sq = sum(np.nansum([T[t][0][2] for t in T], axis=0))
    fig, axs = plt.subplots(1, 2, figsize=(2 * 3.5 + 1.2, 3.4), constrained_layout=True)
    for ci, t in enumerate(keep):
        for si in range(2):
            lam, w, q = T[t][si]
            rv_draw(axs[0], lam, w, si, series=order.index(t), label=labels[t] if si == 0 else None, ms=3.0, nmark=14)
            rv_draw(axs[1], lam, q, si, series=order.index(t), ms=3.0, nmark=14)
    for ax, y, t in zip(axs, (r"$w_{\rm type}$", r"$W_{1,\rm type}/W_1$"), (r"QKP weight by operator type", r"$W_1$ share by operator type")):
        rv_log_axis(ax); ax.set_ylabel(y); ax.set_title(t, pad=3); ax.set_ylim(0, None)
    h, l = axs[0].get_legend_handles_labels(); px = rv_sweep_proxies()
    fig.legend(h + px, l + [p.get_label() for p in px], loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(rv_lat_title(lat) + r": operator types ($>10^{-2}$)", fontsize=10.5)
    rv_save(fig, out, f"fig6_heisenberg_types_{lat}" + ("_split" if split_multi else ""))
    return {t: [(float(np.nanmin(T[t][si][1])), float(np.nanmax(T[t][si][1])), float(np.nanmin(T[t][si][2])), float(np.nanmax(T[t][si][2])))
                for si in range(2)] for t in order}, sw, sq


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 6, Hubbard half and the combined figure.  Hubbard Excel must contain Sector_weights, Sector_W1_share, SpinExchange_probe
# ---------------------------------------------------------------------------------------------------------------------
rv_SECTORS = ["density", "double_occupancy", "hop", "dressed_hop", "two_body", "dressed_two_body"]
rv_SECTOR_LAB = [r"$n$ (density)", r"$D$ (double occ.)", r"$c^\dagger c$ (hop)", r"$c^\dagger c\,(n,D)$ (dressed hop)",
              r"$c^\dagger c^\dagger cc$ (2-body, excl. spin exch.)", r"$c^\dagger c^\dagger cc\,(n,D)$ (dressed 2-body)"]
rv_SPIN_EX_LAB = r"spin exchange $c^\dagger_{i\uparrow}c_{i\downarrow}c^\dagger_{j\downarrow}c_{j\uparrow}$"


def rv_hubbard_types(H):
    SW, SQ, EX = H["Sector_weights"], H["Sector_W1_share"], H["SpinExchange_probe"]
    mid = SW.iloc[:, 0].astype(float).values
    w, q = {}, {}
    for s, name in enumerate(rv_SECTORS):
        cols = [c for c in SW.columns if str(c).endswith(" " + name)]
        w[s] = SW[cols].sum(axis=1).values if cols else np.zeros(len(mid))
        q[s] = SQ[[c for c in SQ.columns if str(c).endswith(" " + name)]].sum(axis=1).values if cols else np.zeros(len(mid))
    w[4] = w[4] - EX["w_spin_exchange"].values; q[4] = q[4] - EX["q_spin_exchange"].values
    w[6], q[6] = EX["w_spin_exchange"].values, EX["q_spin_exchange"].values
    return mid, w, q


def rv__types_axes(axw, axq, mid, w, q, labels, order, xlabel, nm=14):
    keep = [s for s in order if max(np.nanmax(np.abs(w[s])), np.nanmax(np.abs(q[s]))) > rv_TYPE_MIN]
    for s in keep:
        rv_draw(axw, mid, w[s], 0, series=s, label=labels[s], ms=3.0, nmark=nm, color=None)
        rv_draw(axq, mid, q[s], 0, series=s, ms=3.0, nmark=nm)
    for ax, yl, t in ((axw, r"$w_{\rm type}$", r"QKP weight by operator type"), (axq, r"$W_{1,\rm type}/W_1$", r"$W_1$ share by operator type")):
        ax.set_ylabel(yl); ax.set_title(t, pad=3); ax.set_xlabel(xlabel); ax.set_ylim(min(0.0, ax.get_ylim()[0]), None)
    return keep


def rv_fig6_hubbard(xdir_or_file, out, title=r"$2\times3$ Hubbard", stem="fig6_hubbard_types"):
    H = pd.read_excel(xdir_or_file, sheet_name=None)
    mid, w, q = rv_hubbard_types(H)
    labels = {s: rv_SECTOR_LAB[s] for s in range(6)}; labels[6] = rv_SPIN_EX_LAB
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(2 * 3.5 + 2.2, 3.4), constrained_layout=True)
    rv__types_axes(a0, a1, mid, w, q, labels, range(7), r"$U/t$")
    h, l = a0.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right", ncol=1, fontsize=8.0, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(title + r": operator types ($>10^{-2}$)", fontsize=10.5)
    rv_save(fig, out, stem)
    return H, mid, w, q


def rv_fig6_combined(heis_xlsx, hub_xlsx, out, hub_title=r"$2\times3$ Hubbard", lat="3x4"):
    """Fig. 6: Heisenberg operator types (top) and Hubbard sectors with the spin exchange separate (bottom); columns: w | q."""
    X = rv_load(os.path.dirname(heis_xlsx) or ".", os.path.basename(heis_xlsx))
    T = rv_type_curves(X, False)
    labels = dict(rv_TYPE_ORDER)
    order = [t for t, _ in rv_TYPE_ORDER if t in T]
    H = pd.read_excel(hub_xlsx, sheet_name=None)
    mid, w, q = rv_hubbard_types(H)
    hl = {s: rv_SECTOR_LAB[s] for s in range(6)}; hl[6] = rv_SPIN_EX_LAB
    fig, axg = plt.subplots(2, 3, figsize=(2 * 3.5 + 2.7, 2 * 3.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 0.62]))
    axs = axg[:, :2]
    keep = [t for t in order if max(np.nanmax(np.abs(T[t][si][1])) for si in range(2)) > rv_TYPE_MIN or max(np.nanmax(np.abs(T[t][si][2])) for si in range(2)) > rv_TYPE_MIN]
    for t in keep:
        for si in range(2):
            lam, ww, qq = T[t][si]
            rv_draw(axs[0, 0], lam, ww, si, series=order.index(t), label=labels[t] if si == 0 else None, ms=3.0, nmark=14)
            rv_draw(axs[0, 1], lam, qq, si, series=order.index(t), ms=3.0, nmark=14)
    for ax in axs[0]:
        rv_log_axis(ax); ax.set_ylim(0, None)
    axs[0, 0].set_ylabel(r"$w_{\rm type}$"); axs[0, 1].set_ylabel(r"$W_{1,\rm type}/W_1$")
    axs[0, 0].set_title(rv_lat_title(lat) + r": QKP weight", pad=3); axs[0, 1].set_title(rv_lat_title(lat) + r": $W_1$ share", pad=3)
    rv__types_axes(axs[1, 0], axs[1, 1], mid, w, q, hl, range(7), r"$U/t$")
    axs[1, 0].set_title(hub_title + r": QKP weight", pad=3); axs[1, 1].set_title(hub_title + r": $W_1$ share", pad=3)
    h0, l0 = axs[0, 0].get_legend_handles_labels(); px = rv_sweep_proxies(); h1, l1 = axs[1, 0].get_legend_handles_labels()
    for r, (hh, ll) in enumerate(((h0 + px, l0 + [p.get_label() for p in px]), (h1, l1))):
        axg[r, 2].axis("off")
        axg[r, 2].legend(hh, ll, loc="center left", ncol=1, fontsize=8.0, handlelength=1.6, labelspacing=0.25, borderaxespad=0.0)
    rv_save(fig, out, "fig6_combined_types")



def rv_run_lattice(xdir, out, lat, qtr_npz=None):
    """All Excel-derived revision figures for ONE Heisenberg lattice (called at the end of the run scripts)."""
    os.makedirs(out, exist_ok=True)
    fig3_bottom(xdir, out, (lat,))
    try:
        rv_fig7b_rAB(xdir, out, lat)
    except Exception as e:
        print("[rAB] skipped:", repr(e))
    rv_fig5_three(xdir, out, lat, qtr_npz)
    rv_fig6_heis(xdir, out, lat, False)



# ===== B/C. combined per-k figures, G_AB, bonds + gap (names prefixed ff_) =====
ff_D = {}                    # lattice -> {sheet name: DataFrame}, filled by run_final_figures
ff_OUT = "."
ff_COL = ["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#000000","#882255","#44AA99","#999933",
       "#117733","#AA4499","#661100","#6699CC","#DDCC77","#888888","#332288","#CC6677","#AA7744","#4477AA"]
ff_MK = ["o","s","^","D","v","P","X","<",">","h","p","*","d","H","8","+","x","1","2","3"]
ff_DASH = (0, (4, 2)); ff_ISO = "#B2182B"
ff_FT, ff_FL, ff_FG = 8.0, 9.0, 8.0     # tick, axis-label, legend / panel-title sizes (pt, native = placed size)
ff_RC_COMB = ({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
    "font.size": ff_FT, "axes.labelsize": ff_FL, "xtick.labelsize": ff_FT, "ytick.labelsize": ff_FT, "axes.titlesize": ff_FG,
    "legend.fontsize": ff_FG, "legend.frameon": False, "axes.linewidth": 0.7, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.1,
    "xtick.major.size": 3, "ytick.major.size": 3, "savefig.bbox": "standard", "savefig.dpi": 300})
ff_NM = 10; ff_MS = 3.2

def ff_draw(ax, x, y, si, idx, nm=ff_NM):
    x = np.asarray(x); n = len(x); step = max(1, n // nm); c = ff_COL[idx % 20]
    ax.plot(x, y, ls="-" if si == 0 else ff_DASH, lw=1.15, color=c, marker=ff_MK[idx % 20], ms=ff_MS,
            mfc=c if si == 0 else "white", mec=c, mew=0.8, markevery=(si * (step // 2), step), zorder=3 + si)

def ff_proxies(two):
    if not two: return []
    return [Line2D([0], [0], color="0.25", ls="-", marker="o", ms=ff_MS, mfc="0.25", label=r"$J_2=0$"),
            Line2D([0], [0], color="0.25", ls=ff_DASH, marker="o", ms=ff_MS, mfc="white", label=r"$J_2=0.5$")]

def ff_logx(ax, lam):
    ax.set_xscale("log"); ax.set_xlim(0.02 / 1.1, 50 * 1.1)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10])); ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(1.0, color=ff_ISO, ls=":", lw=1.0, zorder=1)

def ff_yscale_pos(ax, curves):
    cmax = np.array([np.nanmax(np.abs(c)) for c in curves]); ymax = cmax.max()
    if ymax / max(cmax.min(), 1e-300) > 25:
        lt = max(ymax * 1e-3, cmax.min() * 0.5)
        ax.set_yscale("symlog", linthresh=lt, linscale=0.4); ax.set_ylim(0, ymax * 1.6)
        dec = [d for d in range(-12, 1) if lt <= 10.0 ** d <= ymax * 1.5]
        if len(dec) > 3: dec = dec[::2] if len(dec) <= 6 else dec[::3]
        t = [0.0] + [10.0 ** d for d in dec]
        ax.set_yticks(t); ax.set_yticklabels(["0"] + [rf"$10^{{{d}}}$" for d in dec]); ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_ylim(0, ymax * 1.08); ax.yaxis.set_major_locator(MaxNLocator(3, prune=None))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-1, 2), useMathText=True)
        ax.yaxis.get_offset_text().set_fontsize(ff_FT)

def ff_loc_name(k):
    if k == "ising": return r"diag $S^z$ (Ising)"
    if k == "flip1": return "1-flip"
    if k.startswith("flip2_"): return {"NN-x": "2-flip NN-x", "NN-y": "2-flip NN-y", "NNN": "2-flip NNN diagonal", "far": "2-flip far"}[k[6:]]
    return f"{k[4:]}-flip"

ff_SECT = ["density", "double_occupancy", "hop", "dressed_hop", "two_body", "dressed_two_body"]
ff_SLAB = [r"$n$ (density)", r"$D$ (double occ.)", r"$c^\dagger c$ (hop)", r"$c^\dagger c\,(n,D)$ (dressed hop)",
        r"$c^\dagger c^\dagger cc$ (2-body)", r"$c^\dagger c^\dagger cc\,(n,D)$ (dressed 2-body)"]

def ff_split_groups(mags, mp=4):
    n = len(mags); p = max(1, int(np.ceil(n / mp))); o = list(np.argsort(-np.array(mags), kind="stable"))
    sz = [n // p + (1 if i < n % p else 0) for i in range(p)]; out = []; a = 0
    for z_ in sz: out.append(sorted(o[a:a + z_])); a += z_
    return out

def ff_rows_figure(rows, xdraw, xlabel, size, legend_handles, legcols, nlegrows, logx_=True):
    """rows: list of (ylabel, [group = list of (idx, [(x, y, si), ...])]).  One panel per magnitude group (original format),
    every row has its own y scales, one common legend below."""
    nr = len(rows); G = max(len(r[1]) for r in rows)
    leg_in = nlegrows * 0.17 + 0.12
    fig = plt.figure(figsize=size)
    top, bot = 0.975, (leg_in + 0.42) / size[1]
    outer = fig.add_gridspec(nr, 1, left=0.085, right=0.992, top=top, bottom=bot, hspace=0.55)
    axs_all = []
    for ri, (yl, groups) in enumerate(rows):
        p = len(groups)
        wr = [1.0] * p + ([0.0] if False else [])
        sub = outer[ri].subgridspec(1, G, wspace=0.30)
        cols = [sub[0, c] for c in range(G)]
        if p < G:                       # fewer panels in this row: they share the full width (a single panel gets 1/2)
            frac = min(1.0, p / 2.0) if G == 2 else 1.0
            sub = outer[ri].subgridspec(1, p, wspace=0.30); cols = [sub[0, c] for c in range(p)]
        for ci, grp in enumerate(groups):
            ax = fig.add_subplot(cols[ci]); axs_all.append(ax); curves = []
            for idx, ser in grp:
                for x, y, si in ser: ff_draw(ax, x, y, si, idx); curves.append(y)
            yield_ax = ax
            xdraw(ax)
            ff_ypos(ax, curves)
            if ri == nr - 1 or True: ax.set_xlabel(xlabel) if ri == nr - 1 else ax.tick_params(labelbottom=True)
            if ci == 0: ax.set_ylabel(yl)
    fig.legend(handles=legend_handles, loc="lower center", ncol=legcols, handlelength=1.6, columnspacing=1.0,
               labelspacing=0.3, handletextpad=0.4, bbox_to_anchor=(0.5, 0.0))
    return fig

def ff_ypos(ax, curves):
    ff_yscale_pos(ax, curves)

def ff_heis(lat, legcols):
    z, nz = ff_D[lat]["Astar_by_cat_J2zero"], ff_D[lat]["Astar_by_cat_J2nonzero"]
    keys = [re.fullmatch(r"(.+)_w1", c).group(1) for c in z.columns if re.fullmatch(r"(.+)_w1", c)]
    N = max(int(re.search(r"_w(\d+)$", c).group(1)) for c in z.columns if re.search(r"_w\d+$", c))
    lamz, lamn = z.iloc[:, 0].values, nz.iloc[:, 0].values
    W = lambda df, key, k: df[f"{key}_w{k}"].values.astype(float)
    rows, used = [], set()
    for k in range(1, N + 1):
        act = [key for key in keys if max(np.nanmax(np.abs(W(df, key, k))) for df in (z, nz)) > 1e-12]
        if not act: continue
        mags = [max(np.nanmax(np.abs(W(df, key, k))) for df in (z, nz)) for key in act]
        groups = []
        for g in ff_split_groups(mags):
            grp = []
            for ii in g:
                key = act[ii]; used.add(key)
                grp.append((keys.index(key), [(lamz, W(z, key, k), 0), (lamn, W(nz, key, k), 1)]))
            groups.append(grp)
        rows.append((rf"$w_{{{k}}}$", groups))
    hs = [Line2D([0], [0], color=ff_COL[keys.index(k) % 20], marker=ff_MK[keys.index(k) % 20], ms=ff_MS, lw=1.15, label=ff_loc_name(k))
          for k in keys if k in used] + ff_proxies(True)
    return rows, hs

def ff_hub(key):
    df = ff_D[key]["Sector_weights"]; U = df.iloc[:, 0].values.astype(float)
    rows, used = [], set()
    for k in range(1, 7):
        act = [(i, df[f"k{k} {s}"].values.astype(float)) for i, s in enumerate(ff_SECT)
               if f"k{k} {s}" in df.columns and df[f"k{k} {s}"].astype(float).max() > 1e-6]
        if not act: continue
        groups = []
        for g in ff_split_groups([y.max() for _, y in act]):
            groups.append([(act[ii][0], [(U, act[ii][1], 0)]) for ii in g]); used.update(act[ii][0] for ii in g)
        rows.append((rf"$w_{{{k}}}$", groups))
    hs = [Line2D([0], [0], color=ff_COL[i], marker=ff_MK[i], ms=ff_MS, lw=1.15, label=ff_SLAB[i]) for i in sorted(used)]
    return rows, hs

def ff_xlam(ax):
    ff_logx(ax, None)

def ff_xU(ax):
    ax.set_xlim(0, 10.5); ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))

def ff_save(fig, stem):
    fig.savefig(os.path.join(ff_OUT, stem + ".pdf")); plt.close(fig); print(stem)

def ff_pl_idx(s, ncols):
    r, c = map(int, re.search(r"\((\d+),(\d+)\)", s).groups()); return r * (ncols - 1) + c + 1

def ff_gab():
    cfg = [("2x4", 4, 4), ("3x4", 4, 3), ("2x6", 6, 5)]
    PH = 1.6; LH = lambda n, c: int(np.ceil(n / c)) * 0.175 + 0.1
    rows = []
    for lat, ncol, lc in cfg:
        L = ff_D[lat]; cl = L["Plaq_G_classes"]; z, nz = L["Plaq_G_J2zero"], L["Plaq_G_J2nonzero"]
        lz, ln = z.iloc[:, 0].values, nz.iloc[:, 0].values; items = []
        for j, row in cl.iterrows():
            nm = []
            for m in [m.strip() for m in row["identical_pairs"].split("=")]:
                pa, pb = re.findall(r"\(\d+,\d+\)", m)[:2]; nm.append(f"G_{{{ff_pl_idx(pa, ncol)}{ff_pl_idx(pb, ncol)}}}")
            col = row["drawn_as"] + " mean"
            items.append(dict(label="$" + "=".join(nm) + "$", y=[z[col].values.astype(float), nz[col].values.astype(float)], idx=j))
        mags = [max(np.abs(i["y"][0]).max(), np.abs(i["y"][1]).max()) for i in items]
        rows.append((lat, lc, items, ff_split_groups(mags), lz, ln, LH(len(items), lc)))
    legtot = sum(r[6] for r in rows)
    H = 3 * PH + legtot + 3 * 0.42 + 0.45 + 0.30
    fig = plt.figure(figsize=(7.0, H))
    hr = [r[6] + PH + 0.42 for r in rows]
    outer = fig.add_gridspec(3, 1, height_ratios=hr, hspace=0.0, left=0.085, right=0.992, top=0.995, bottom=0.75 / H)
    for ri, (lat, lc, items, groups, lz, ln, lh) in enumerate(rows):
        row = outer[ri].subgridspec(3, 1, height_ratios=[lh, PH, 0.42], hspace=0.0)
        lax = fig.add_subplot(row[0]); lax.axis("off")
        hs = [Line2D([0], [0], color=ff_COL[i["idx"] % 20], marker=ff_MK[i["idx"] % 20], ms=ff_MS, lw=1.15, label=i["label"]) for i in items]
        lax.legend(handles=hs, loc="center", ncol=lc, title=None, handlelength=1.5, columnspacing=1.2, labelspacing=0.25,
                   handletextpad=0.4, borderaxespad=0)
        lax.text(0.0, 1.0, rf"${lat[0]}\times{lat[2:]}$", transform=lax.transAxes, ha="left", va="top", fontsize=ff_FG)
        sub = row[1].subgridspec(1, len(groups), wspace=0.32)
        for ci, g in enumerate(groups):
            ax = fig.add_subplot(sub[0, ci]); allc = []
            for ii in g:
                for si, (lam, y) in enumerate(((lz, items[ii]["y"][0]), (ln, items[ii]["y"][1]))):
                    ff_draw(ax, lam, y, si, items[ii]["idx"]); allc.append(y)
            ff_logx(ax, lz); ax.axhline(0, color="0.5", lw=0.5, zorder=1)
            ally = np.concatenate([np.abs(c) for c in allc]); gmax = ally.max(); gnz = ally[ally > 1e-3 * gmax]
            if gmax / max(np.percentile(gnz, 20), 1e-30) > 30:
                lt = max(gmax * 2e-3, 1e-12); gmin = min(c.min() for c in allc)
                lo = gmin * 2.0 if gmin < -3 * lt else -lt
                ax.set_yscale("symlog", linthresh=lt, linscale=0.6); ax.set_ylim(lo, gmax * 3)
                dec = [d for d in range(-12, 3) if 3 * lt <= 10.0 ** d <= gmax * 3]
                t = sorted([10.0 ** d for d in dec] + [0.0] + ([-10.0 ** d for d in dec if -10.0 ** d > lo] if gmin < -3 * lt else []))
                ax.set_yticks(t); ax.set_yticklabels(["0" if v == 0 else rf"${'-' if v < 0 else ''}10^{{{int(round(np.log10(abs(v))))}}}$" for v in t])
                ax.yaxis.set_minor_locator(NullLocator())
            else:
                ax.yaxis.set_major_locator(MaxNLocator(4)); ax.ticklabel_format(axis="y", style="sci", scilimits=(-1, 2), useMathText=True)
                ax.yaxis.get_offset_text().set_fontsize(ff_FT)
            if ri == 2: ax.set_xlabel(r"$\lambda$")
            if ci == 0: ax.set_ylabel(r"$G^\star_{AB}$")
    fig.legend(handles=ff_proxies(True), loc="lower center", ncol=2, handlelength=1.8, columnspacing=1.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(ff_OUT, "gab_combined.pdf")); plt.close(fig); print("gab", H)


ff_HEIS_CFG = {"16": ("2x4", "all_ops_2x4_heis", (7.0, 6.9), 3), "17": ("2x6", "all_ops_2x6_heis", (7.0, 8.25), 4),
            "18": ("3x4", "all_ops_3x4_heis", (7.0, 8.25), 4)}
ff_HUB_CFG = {"19": ("hub2x2", "all_ops_2x2_hub", (7.0, 6.4)), "20": ("hub2x3", "all_ops_2x3_hub", (7.0, 8.5))}


def ff_build_combined():
    """All combined (rows = k, panels = magnitude groups, one common legend) vector figures that the data in D allow."""
    for lat, stem, size, lc in ff_HEIS_CFG.values():
        if lat in ff_D and "Astar_by_cat_J2zero" in ff_D[lat]:
            rows, hs = ff_heis(lat, lc)
            ff_save(ff_rows_figure(rows, ff_xlam, r"$\lambda$", size, hs, lc, int(np.ceil(len(hs) / lc))), stem)
    for key, stem, size in ff_HUB_CFG.values():
        if key in ff_D and "Sector_weights" in ff_D[key]:
            rows, hs = ff_hub(key)
            ff_save(ff_rows_figure(rows, ff_xU, r"$U/t$", size, hs, 3, int(np.ceil(len(hs) / 3))), stem)
    if all(l in ff_D and "Plaq_G_classes" in ff_D[l] for l in ("2x4", "3x4", "2x6")):
        ff_gab()


# ---- bond correlators and singlet / any-S gap (ED recomputation of the gaps in the singlet sector, validated against the xlsx gap) ----
def ff_bond_lists(R,C):
    ix=lambda r,c:r*C+c; X=[];Y=[];ff_D=[]
    for r in range(R):
        for c in range(C):
            if c+1<C:X.append((ix(r,c),ix(r,c+1)))
            if r+1<R:Y.append((ix(r,c),ix(r+1,c)))
            if r+1<R and c+1<C:ff_D+= [(ix(r,c),ix(r+1,c+1)),(ix(r,c+1),ix(r+1,c))]
    return X,Y,ff_D
def ff_ed(R,C,lams,J2):
    N=R*C; X,Y,Dg=ff_bond_lists(R,C)
    states=[s for s in range(1<<N) if bin(s).count('1')==N//2]; idx={s:i for i,s in enumerate(states)}; n=len(states)
    def Psum(bl):
        M=np.zeros((n,n))
        for (i,j) in bl:
            for s in states:
                bi,bj=(s>>i)&1,(s>>j)&1
                t=s if bi==bj else s^((1<<i)|(1<<j))
                M[idx[t],idx[s]]+=1
        return M
    Hx,Hy,Hd=[0.5*Psum(b)-0.25*len(b)*np.eye(n) for b in (X,Y,Dg)]
    allp=[(i,j) for i in range(N) for j in range(i+1,N)]
    S2=Psum(allp)+(0.75*N-N*(N-1)/4)*np.eye(n)
    out=[]
    for lam in lams:
        Hm=Hx+lam*Hy+J2*Hd
        w=np.linalg.eigvalsh(Hm+3000*S2)   # S>0 pushed up by >= 6000; singlets exact
        wa=np.linalg.eigvalsh(Hm)
        E0=wa[0]; anyS=wa[wa>E0+1e-8][0]-E0
        sing=w[w<1000]; ns=sing[sing>E0+1e-8][0]-E0
        out.append((ns,anyS))
    return np.array(out)


def ff_bonds_gap_data(cache=None):
    """Per lattice and J2: lambda, <S.S> per bond (horizontal, vertical, diagonal) from the Sweep_* sheets and the gaps recomputed by dense ED
    in the S_z = 0 sector (gap to the next SINGLET and to the lowest excited state of any S)."""
    import pickle
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    res = {}
    for lat, (R, Cc) in (("2x4", (2, 4)), ("2x6", (2, 6)), ("3x4", (3, 4))):
        if lat not in ff_D or "Sweep_J2zero" not in ff_D[lat]:
            continue
        res[lat] = []
        for J2, sh in ((0.0, "Sweep_J2zero"), (0.5, "Sweep_J2nonzero")):
            s = ff_D[lat][sh]; lam = s["lambda"].astype(float).values
            g = ff_ed(R, Cc, lam, J2)
            print(f"[bonds_gap] {lat} J2={J2:g}: max|any-S gap - xlsx gap| = {np.abs(g[:, 1] - s['gap'].values).max():.1e}", flush=True)
            res[lat].append(dict(lam=lam, h=s.iloc[:, 3].values, v=s.iloc[:, 4].values, d=s.iloc[:, 5].values, ns=g[:, 0], ay=g[:, 1]))
    if cache and res:
        pickle.dump(res, open(cache, "wb"))
    return res


def ff_plot_bonds_gap(res, stem="bonds_gap"):
    from matplotlib.ticker import FuncFormatter
    lats = [l for l in ("2x4", "2x6", "3x4") if l in res]
    if not lats:
        print("[bonds_gap] no Heisenberg result workbook yet: skipped", flush=True); return
    rc = {"pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5, "axes.linewidth": 0.8, "xtick.direction": "in",
          "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 8,
          "axes.titlesize": 8.5, "savefig.bbox": "standard"}
    with plt.rc_context(rc):
        fig, axs = plt.subplots(2, len(lats), figsize=(7.0 * len(lats) / 3, 4.6), sharex=True, squeeze=False)
        for j, lat in enumerate(lats):
            nh, nv = ("leg", "rung") if lat[0] == "2" else ("horizontal", "vertical")
            a, b = axs[0, j], axs[1, j]
            for si, Sd in enumerate(res[lat]):
                ls = "-" if si == 0 else "--"
                for key, col, lab in (("h", "#0072B2", nh), ("v", "#D55E00", nv), ("d", "#009E73", "diagonal")):
                    a.plot(Sd["lam"], Sd[key], ls, color=col, lw=1.1)
                b.plot(Sd["lam"], Sd["ns"], ls, color="k", lw=1.4)
                b.plot(Sd["lam"], Sd["ay"], ls, color="0.5", lw=1.0)
            a.set_title(rf"${lat[0]}\times{lat[2:]}$")
            for ax in (a, b):
                ax.axvline(1, color="crimson", ls=":", lw=0.9); ax.set_xscale("log")
            b.set_yscale("log"); b.set_xlabel(r"$\lambda$")
            if lat == "3x4":
                b.set_ylim(0.3, 5); b.yaxis.set_major_locator(FixedLocator([0.4, 0.6, 1, 2, 4])); b.yaxis.set_minor_locator(NullLocator())
                b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axs[0, 0].set_ylabel(r"$\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$ per bond"); axs[1, 0].set_ylabel("gap")
        Lh = lambda c, ls="-", lw=1.2: Line2D([0], [0], color=c, ls=ls, lw=lw)
        hs = [Lh("#0072B2"), Lh("#D55E00"), Lh("#009E73"), Lh("k", lw=1.6), Lh("0.5"), Lh("0.25"), Lh("0.25", "--")]
        lb = ["leg / horizontal", "rung / vertical", "diagonal", "gap to next singlet", "gap to lowest excited state (any $S$)", "$J_2=0$", "$J_2=0.5$"]
        fig.tight_layout(rect=(0, 0.115, 1, 1))
        fig.legend(hs, lb, loc="lower center", ncol=4, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.2, labelspacing=0.3)
        fig.savefig(os.path.join(ff_OUT, stem + ".pdf")); plt.close(fig); print("[fig]", stem)


# ---- loader and driver ----
def ff__find(root, name):
    import glob
    hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
    return hits[0] if hits else None


def ff_load_results(root):
    """Collect the result workbooks written by the QW1 run scripts (heisenberg_out_<lat>/qw1_<lat>_results.xlsx,
    hubbard_out_<lat>/qw1_hubbard_<lat>_results.xlsx; an .xlsb copy of a Hubbard file is accepted as well) into D."""
    ff_D.clear()
    want_h = ("Astar_by_cat_J2zero", "Astar_by_cat_J2nonzero", "Plaq_G_J2zero", "Plaq_G_J2nonzero", "Plaq_G_classes", "Plaq_list",
              "Summary", "Sweep_J2zero", "Sweep_J2nonzero")
    for lat in ("2x4", "2x6", "3x4"):
        p = ff__find(root, f"qw1_{lat}_results.xlsx")
        if p:
            xf = pd.ExcelFile(p)
            ff_D[lat] = pd.read_excel(p, sheet_name=[s for s in want_h if s in xf.sheet_names])
            print(f"[final figures] {lat}: {p}", flush=True)
    for lat in ("2x2", "2x3"):
        p = ff__find(root, f"qw1_hubbard_{lat}_results.xlsx") or ff__find(root, f"qw1_hubbard_{lat}_results.xlsb")
        if p:
            eng = "pyxlsb" if p.endswith(".xlsb") else None
            xf = pd.ExcelFile(p, engine=eng)
            ff_D["hub" + lat] = pd.read_excel(p, sheet_name=[s for s in ("Sector_weights", "Summary", "W1") if s in xf.sheet_names], engine=eng)
            print(f"[final figures] Hubbard {lat}: {p}", flush=True)
    return ff_D


def ff_run_final_figures(root, out=None):
    """Final manuscript figures (vector PDF, all text >= 7 pt at the printed size) from the result workbooks found under `root`:
    bonds_gap, gab_combined, all_ops_<lat>_{heis,hub} (combined per-k figures), plus the revision figures (plaquette r_AB, operator types,
    d_k | q_k | q_k^tr).  Whatever lattices have finished are drawn; the last finished run therefore produces the full set."""
    global ff_OUT
    ff_OUT = out or os.path.join(root, "final_figures")
    os.makedirs(ff_OUT, exist_ok=True)
    ff_load_results(root)
    if not ff_D:
        print("[final figures] no result workbooks found under", root, flush=True); return
    steps = [("combined per-k / G_AB figures", lambda: plt.rc_context(ff_RC_COMB), ff_build_combined),
             ("bonds_gap", lambda: plt.rc_context(), lambda: ff_plot_bonds_gap(ff_bonds_gap_data(os.path.join(ff_OUT, "bonds_gap_data.pkl")))) ]
    for name, ctx, fn in steps:
        try:
            with ctx():
                fn()
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"[final figures] {name} skipped: {e!r}", flush=True)
    for lat in ("2x4", "2x6", "3x4"):                       # revision figures straight from the workbooks
        p = ff__find(root, f"qw1_{lat}_results.xlsx")
        if not p:
            continue
        xd = os.path.dirname(p)
        for fn in (lambda: rv_fig7b_rAB(xd, ff_OUT, lat), (lambda: rv_fig5_three(xd, ff_OUT, lat)) if lat == "3x4" else None,
                   (lambda: rv_fig6_heis(xd, ff_OUT, lat, False)) if lat == "3x4" else None):
            if fn is None:
                continue
            try:
                with plt.rc_context():
                    rv_configure_plot_style(); fn()
            except Exception as e:
                print(f"[final figures] revision figure for {lat} skipped: {e!r}", flush=True)
    hp = ff__find(root, "qw1_hubbard_2x3_results.xlsx")
    if hp:
        try:
            with plt.rc_context():
                rv_configure_plot_style(); rv_fig6_hubbard(hp, ff_OUT, r"$2\times3$ Hubbard")
                p3 = ff__find(root, "qw1_3x4_results.xlsx")
                if p3:
                    rv_fig6_combined(p3, hp, ff_OUT, r"$2\times3$ Hubbard")
        except Exception as e:
            print(f"[final figures] Hubbard revision figures skipped: {e!r}", flush=True)
    print(f"[final figures] written to {ff_OUT}", flush=True)



def main():
    ap = argparse.ArgumentParser(description=f"QW1/A* diagnostics, Heisenberg {LATTICE[0]}x{LATTICE[1]}, T=0, "
                                             f"lambda=Jy/Jx sweep (J2=0 and J2!=0 together).")
    ap.add_argument("--lattice", default=f"{LATTICE[0]}x{LATTICE[1]}", help="RxC (default: the LATTICE constant); for tests")
    ap.add_argument("--J2", type=float, default=None, help="non-zero J2 of sweep B (default: J2_NONZERO)")
    ap.add_argument("--lam-min", type=float, default=LAM_MIN, dest="lam_min")
    ap.add_argument("--lam-max", type=float, default=LAM_MAX, dest="lam_max")
    ap.add_argument("--n-lam", type=int, default=N_LAM, dest="n_lam")
    ap.add_argument("--outdir", default=None, help="base folder for the output folder (default: folder of this script)")
    ap.add_argument("--quick", action="store_true", help="smoke test: lambda = 0.1..10, 7 points")
    ap.add_argument("--check", action="store_true", help="block algebra / ground state vs dense matrices (N <= 10), then exit")
    ap.add_argument("--n-workers", type=int, default=None, dest="n_workers",
                    help="worker processes (default: the scheduler's CPU allocation, limited by available memory)")
    ap.add_argument("--admm-rho", type=float, default=ADMM_RHO_DEFAULT, dest="admm_rho")
    ap.add_argument("--max-iter", type=int, default=MAX_ITER_DEFAULT, dest="max_iter")
    ap.add_argument("--tol-q", type=float, default=TOL_Q_DEFAULT, dest="tol_q")
    ap.add_argument("--tol-h", type=float, default=TOL_H_DEFAULT, dest="tol_h")
    ap.add_argument("--no-rho-sweep", action="store_true", dest="no_rho_sweep", help="skip the admm_rho sweep (fig9)")
    ap.add_argument("--figures-only", action="store_true", dest="figures_only",
                    help="no computation: (re)draw the final manuscript figures (final_figures/*.pdf) from the result workbooks under --outdir / the script folder")
    args = ap.parse_args()
    if args.figures_only:
        ff_run_final_figures(os.path.abspath(args.outdir) if args.outdir else os.path.dirname(os.path.abspath(__file__)))
        return
    args.lattice = tuple(int(x) for x in args.lattice.lower().split("x"))
    if args.quick:
        args.lam_min, args.lam_max, args.n_lam = 0.1, 10.0, 7
    if args.check:
        run_check(args)
        return
    run(args)


if __name__ == '__main__':
    mp.freeze_support()
    main()
