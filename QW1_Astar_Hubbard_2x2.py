"""
Quantum Wasserstein-1 (QW1) / A* diagnostics for the half-filled 2x2 Hubbard model
-- ground state (T = 0), U/t sweep, FULL Fock space 4^4 (8 JW qubits), A* in the normalised Pauli basis
==================================================================================================
(Same structure as QW1_Astar_Heisenberg_2x6.py: ground states of adjacent sweep points -> consensus ADMM for QW1 and the witness A* ->
 Pauli-basis locality diagnostics -> the same figures.  k = number of lattice sites on which the fermionic operator acts.)

MODEL
-----
    H = -t sum_{<ij>,s} (c^+_{is} c_{js} + h.c.) + U sum_i (n_{i up} - 1/2)(n_{i dn} - 1/2),   t = 1, NN bonds, open boundaries, 2x2 plaquette.
    The states rho_i are the ground states in the half-filled sector N_up = N_dn = 2 (36 states; a singlet for U > 0); degenerate
    ground states (gap < 1e-8) are detected and excluded, exactly as in the Heisenberg scripts.

ENCODING (Jordan-Wigner, needed for the Pauli basis)
----------------------------------------------------
    Each lattice site is two qubits (spin up, spin down): qubit q = 2*site + spin, site s = 2*column + row, c_q = Z_0 ... Z_{q-1} (|0><1|)_q.
    H becomes a sum of Pauli strings.  The QW1 dual uses the 4 lattice sites as its local systems: E_s = (1_s/4) (x) Tr_s over the two
    qubits of site s, so W = sum_s (1 - E_s) is diagonal in the Pauli basis (eigenvalue k = number of sites on which a string acts) and the
    H-update is a division by k.  The dual lives on the full 4^4 = 256-dimensional space (the site-erase map does not preserve a fixed
    particle-number sector); the half-filled sector only fixes the two states rho_i, rho_i+1.
    Locality of the diagnostics: k = number of lattice sites on which the FERMIONIC operator acts (the Z strings that Jordan-Wigner attaches
    to a hop across a skipped site are NOT counted), so every hop is a k = 2 object.  The Pauli-string weight (Z strings counted, a leg-bond
    hop = 3) that the QW1 dual / erase maps use internally is kept in the Excel sheet Locality_w_k_JWframe.

A* IN THE NORMALISED PAULI BASIS
--------------------------------
    G_a = P_a / 2^(N/2) (N = 8 qubits), Tr[G_a G_b] = delta_ab,  A* = sum_a c_a G_a,  W1 = Tr[A* (rho_i+1 - rho_i)] = sum_a c_a dr_a.
    Only strings with an even number of Y (real symmetric) and an even number of X/Y letters (fermion parity) occur.
    Locality weights w_k = sum_{strings on k sites} c_a^2 / sum_{a != 1} c_a^2, the Delta-rho share ||dr_k||^2/||dr||^2 and the
    W1 share W1_k / W1 = sum_{k} c_a dr_a / W1 (sum over k = 1).

OPERATOR CATEGORIES (k, generic operator class)
-----------------------------------------------
    Every Pauli string is translated back to fermions (JW): its X/Y letters are the flips (c^dag ... c), a Z letter outside a flip pair or
    an I letter inside one (where the JW string supplies the Z) is a density factor.  Strings are then grouped into GENERIC classes:
    spin and the actual sites are dropped, sites get generic labels i, j, k in order of appearance, and
        n_i = one density,  D_i = n_i,up n_i,dn (double occupancy),  c^dag_i c_j = hop,  c^dag_i c_i = on-site spin flip / pair,
        n_i c^dag_j c_k, D_i c^dag_j c_k, (c^dag_i)^2 c_j^2 (pair hop), ...
    The weight of a class is the SUM of the weights of all its strings (the classes partition the strings, so the weights of all classes at
    a given k add up to w_k, and over k to 1; the number of strings per class is in the Excel sheet Cat_counts).  k = number of lattice
    sites the FERMIONIC operator acts on (JW Z strings are not counted, so a leg-bond hop is a 2-site, k = 2 object).  Classes with zero contribution are not kept / not drawn.

PHYSICAL SECTORS (combined per-k figures all_ops_*: at most six curves per k instead of one per fine class)
-----------------------------------------------------------------------------------------------------
    f = number of fermion operators (c, c^dag) in the class, "dressed" = at least one density factor n_i or D_i besides them:
      0  n            f = 0, only n_i factors             (density-density correlators)
      1  D            f = 0, at least one D_i             (double-occupancy correlators)
      2  c^dag c      f = 2, bare                         (single-particle hop / bilinear)
      3  c^dag c (n,D) f = 2, dressed                     (density-dressed hop, correlated hopping)
      4  c^dag c^dag c c  f >= 4, bare                    (two-body / pair hopping / multi-hop)
      5  c^dag c^dag c c (n,D)  f >= 4, dressed
    The sectors partition the fine classes (sum over sectors = w_k).  The FINE classes stay in the Excel file (Cat_* sheets).
    Same grouping as QW1_Astar_Hubbard_2x3.py.

SYMMETRY USED IN THE SOLVER
---------------------------
    H, rho, A* and every ADMM variable commute with N_up and N_dn: all matrices are block diagonal in the 25 charge sectors (sizes 1..36
    of 256); the eigenvalue clip of the ADMM, its only expensive step, is done per charge block (batched eigh).

CONVERGENCE OF A*  (as in the Heisenberg scripts)
-------------------------------------------------
    ADMM (rho = 0.01, alpha = 1.6) from zero for every pair; it stops only when W1 AND the dual operator H are stationary over 50
    iterations (--tol-q 2e-6, --tol-h 1e-3).  The iteration counts at which looser levels are reached are logged (run_log.txt).
    Every finished pair is checkpointed to _checkpoints_hubbard_2x2/ and skipped on restart.

PLOTTING THRESHOLD (PLOT_MIN = 1e-6)
------------------------------------
    All plotting mechanics are those of QW1_Astar_Heisenberg_2x6.py.  Curves whose maximum over the sweep never exceeds PLOT_MIN = 1e-6 are NOT
    drawn (no legend entry, no empty panel); all values stay in the Excel file.

OUTPUTS (hubbard_out_2x2/ next to this script)
----------------------------------------------
    fig1_qw1_chi, fig5_locality_all, final_figures/all_ops_* (combined per-k), fig6_category_contributions,
    qw1_hubbard_2x2_results.xlsx (all numbers, A* Pauli coefficients), run_log.txt (iterations, ms per iteration, tolerance ladder per pair)

HOW TO RUN
----------
   python QW1_Astar_Hubbard_2x2.py                 # full sweep, one worker process per U pair (--n-workers)
   python QW1_Astar_Hubbard_2x2.py --quick         # smoke test, U = 1..4
   python QW1_Astar_Hubbard_2x2.py --check         # Pauli transform / Hamiltonian / block structure / one short ADMM, then exit

FINAL FIGURES (vector PDF only -- this script writes NO PNG files)
------------------------------------------------------------------
    All figures are PDF.  At the end of a run (and with --figures-only, which needs no computation) the manuscript figures are written to
    <outdir>/final_figures/ from the result workbooks of every lattice found there: bonds_gap, gab_combined (G*_AB), all_ops_<lat>_{heis,hub}
    (the former per-k figures fig5b_locality_k<k> combined: one row per k, panels split by magnitude, one common legend), fig7b/c/d (r_AB),
    fig5_3x4_dk_qk_qtr, fig6_heisenberg_types_3x4, fig6_hubbard_types, fig6_combined_types.  Fonts >= 7 pt at the printed size (7 in wide).

"""

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"                   # parallelism: one process per U pair

import sys
import time
import argparse
import pickle
import hashlib
import multiprocessing as mp
from collections import deque
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, MaxNLocator

# =========================================================================
# >>> EDIT HERE <<<
# =========================================================================
LATTICE = (2, 2)             # (rows, columns); only 2x2 is meant for this dense version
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
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)



# =========================================================================
# PART 1 -- LATTICE, JORDAN-WIGNER OPERATORS, CHARGE SECTORS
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
    out = np.ones((1, 1))
    for o in ops:
        out = np.kron(out, o)
    return out


def jw_annihilation(q):
    """c_q = Z_0 ... Z_{q-1} (|0><1|)_q  (|1> = occupied): Jordan-Wigner string on all qubits before q."""
    sm = np.array([[0.0, 1.0], [0.0, 0.0]])
    return _kron([PZ] * q + [sm] + [PI] * (NQ - q - 1))


def build_hamiltonian_parts():
    """H(U) = H_hop + U * H_int (dense, real symmetric):  H_hop = -t sum_<ij>,s (c+_is c_js + h.c.),  H_int = sum_i (n_iup - 1/2)(n_idn - 1/2)."""
    c = [jw_annihilation(q) for q in range(NQ)]
    cd = [x.T for x in c]
    hop = np.zeros((DIM, DIM))
    for (i, j) in BONDS:
        for s in (0, 1):
            a, b = 2 * i + s, 2 * j + s
            hop -= T_HOP * (cd[a] @ c[b] + cd[b] @ c[a])
    n = [cd[q] @ c[q] for q in range(NQ)]
    ident = np.eye(DIM)
    hint = sum((n[2 * i] - 0.5 * ident) @ (n[2 * i + 1] - 0.5 * ident) for i in range(N_SITES))
    return hop, hint, c


def charge_sectors():
    """Basis states grouped by (N_up, N_dn).  H, rho and every ADMM variable are block diagonal in these sectors."""
    b = np.arange(DIM)
    bit = lambda q: (b >> (NQ - 1 - q)) & 1
    nup = sum(bit(2 * s) for s in range(N_SITES)); ndn = sum(bit(2 * s + 1) for s in range(N_SITES))
    key = nup * (N_SITES + 1) + ndn
    return {int(k): np.where(key == k)[0] for k in np.unique(key)}


def sector_groups(sectors):
    """Sectors of equal size are stacked so that one batched eigh handles them all: {m: array (n_blocks, m)}."""
    by = {}
    for idx in sectors.values():
        by.setdefault(len(idx), []).append(idx)
    return {m: np.array(v) for m, v in by.items()}


# ---- erase maps and the normalised Pauli basis ----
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


_SITE = "ijkl"

SECTOR_LABELS = [r"$n$ (density)", r"$D$ (double occ.)", r"$c^\dagger c$ (hop)", r"$c^\dagger c\,(n,D)$ (dressed hop)",
                 r"$c^\dagger c^\dagger cc$ (2-body)", r"$c^\dagger c^\dagger cc\,(n,D)$ (dressed 2-body)"]
SECTOR_NAMES = ["density", "double_occupancy", "hop", "dressed_hop", "two_body", "dressed_two_body"]


def sector_of(role_list):
    """Physical sector (0..5) from the site roles (D, n, flips): f = number of fermion operators, dressed = any n or D present."""
    f = sum(r[2] for r in role_list)
    dens = any(r[0] or r[1] for r in role_list)
    has_d = any(r[0] for r in role_list)
    if f == 0:
        return 1 if has_d else 0
    if f == 2:
        return 3 if dens else 2
    return 5 if dens else 4


def op_label(letters):
    """GENERIC fermionic operator class of a Pauli string (letters 0..3 = I X Y Z per qubit); None for identity / odd fermion parity.
    Spin and the actual site positions are dropped, so all strings of the same operator structure are one class and their weights ADD
    (the classes partition the strings: sum over classes = w_k).  Site roles:  n_i (one density), D_i = n_i,up n_i,dn, c^dag_i / c_i."""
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
    sector = sector_of([role[st] for st in order])
    letter = {st: _SITE[n] for n, st in enumerate(order)}
    toks = [("D" if role[st][0] else "n", st) for st in order if role[st][0] or role[st][1]]
    fl = [st for st in order for _ in range(role[st][2])]
    m = len(fl) // 2
    toks += [("cd", st) for st in fl[:m]] + [("c", st) for st in fl[m:]]
    parts, a = [], 0
    while a < len(toks):
        kind, st = toks[a]
        mult = 1
        while a + mult < len(toks) and toks[a + mult] == toks[a]:
            mult += 1
        a += mult
        base = {"n": "n", "D": "D", "cd": r"c^\dagger", "c": "c"}[kind] + "_{" + letter[st] + "}"
        parts.append(base if mult == 1 else f"({base})^{mult}")
    return "$" + r"\," .join(parts) + "$", len(role), sector


def build_categories():
    """Per Pauli string: category id (-1 = identity / odd fermion parity), fermionic locality kf (number of lattice sites the fermionic
    operator acts on, JW-string sites NOT counted; 0 = identity / odd parity), and the list of category labels."""
    ids, labels, lab_sec = {}, [], []
    cat = np.full((4,) * NQ, -1, dtype=np.int32)
    kf = np.zeros((4,) * NQ, dtype=np.int16)
    fc, fk = cat.reshape(-1), kf.reshape(-1)
    for n, letters in enumerate(np.ndindex(*(4,) * NQ)):
        r = op_label(letters)
        if r is None:
            continue
        lab, kk, sc = r
        if lab not in ids:
            ids[lab] = len(labels); labels.append(lab); lab_sec.append(sc)
        fc[n] = ids[lab]; fk[n] = kk
    return labels, cat, kf, np.array(lab_sec, dtype=np.int16)


class Ctx:
    """Locality structure: erase groups = lattice sites (2 qubits each), Pauli weights / flip counts, charge sectors."""

    def __init__(self):
        self.groups = [[2 * s, 2 * s + 1] for s in range(N_SITES)]          # the two qubits of each lattice site
        self.G = len(self.groups)
        idx = np.indices((4,) * NQ)
        nonid = idx > 0
        self.wt = sum(np.any(nonid[g], axis=0).astype(np.int16) if len(g) > 1 else nonid[g[0]].astype(np.int16) for g in self.groups)
        self.cat_labels, self.catid, self.kf, self.cat_sector = build_categories()
        self.secid = np.where(self.catid >= 0, self.cat_sector[np.maximum(self.catid, 0)], -1).astype(np.int16)
        self.inv_w = np.where(self.wt > 0, 1.0 / np.maximum(self.wt, 1), 0.0)
        self.sec = charge_sectors()
        self.sg = sector_groups(self.sec)
        self.hop, self.hint, _ = build_hamiltonian_parts()

    def erase(self, X, g):
        for q in self.groups[g]:
            X = erase_qubit(X, q)
        return X

    def winv(self, R):
        """W = sum_g (1 - E_g) is diagonal in the Pauli basis (eigenvalue = number of units on which the string acts): W^-1 = division by it
        on the complement of the identity."""
        return from_pauli(to_pauli(R) * self.inv_w).real

    def clip(self, M, radius=0.5, want_norm=False):
        """Eigenvalue clip to [-radius, radius] block by block (charge sectors); optionally the operator norm."""
        out = np.zeros_like(M)
        nrm = 0.0
        for m, idx in self.sg.items():
            B = M[idx[:, :, None], idx[:, None, :]]
            B = 0.5 * (B + B.transpose(0, 2, 1))
            w, U = np.linalg.eigh(B)
            if want_norm:
                nrm = max(nrm, float(np.abs(w).max()))
            out[idx[:, :, None], idx[:, None, :]] = (U * np.clip(w, -radius, radius)[:, None, :]) @ U.transpose(0, 2, 1)
        return out, nrm

    def opnorm(self, M):
        return self.clip(M, 0.5, True)[1]


def ground_states(ctx, us):
    """Lowest state of the half-filled sector N_up = N_dn = N_sites/2 and the gap to the next state of that sector."""
    half = N_SITES // 2
    idx = ctx.sec[half * (N_SITES + 1) + half]
    phis, energies, gaps = [], [], []
    for U in us:
        H = ctx.hop + U * ctx.hint
        w, V = np.linalg.eigh(H[np.ix_(idx, idx)])
        phi = np.zeros(DIM); phi[idx] = V[:, 0]
        phis.append(phi); energies.append(w[0]); gaps.append(w[1] - w[0])
    return np.array(phis), np.array(energies), np.array(gaps)


# =========================================================================
# PART 2 -- QW1 DUAL, CONSENSUS ADMM (symmetry-blocked eigenvalue clips)
# =========================================================================
def solve_qw1_admm(ctx, Cb, c_scale, rho=ADMM_RHO_DEFAULT, alpha=ADMM_ALPHA_DEFAULT, max_iter=MAX_ITER_DEFAULT, tol_q=TOL_Q_DEFAULT,
                   tol_h=TOL_H_DEFAULT, ladder=LADDER, label="", progress_every=None):
    """max Tr[H Delta-rho] s.t. ||H||_L <= 1 by consensus ADMM:  z_g in {eig in [-1/2, 1/2]},  Lx_g = H - E_g H + E_g(z_g - u_g),
    H-update  W H = Cb/rho + sum_g (Y_g - E_g Y_g)  (W = Pauli weight).  H is returned rescaled to be exactly feasible."""
    G = ctx.G
    win = max(1, int(round(STOP_WINDOW_ITERS / STOP_CHECK_EVERY)))
    z = np.zeros((G, DIM, DIM)); u = np.zeros((G, DIM, DIM))
    q_hist, H_hist, reached = [], deque(maxlen=win + 1), {}
    q_rel = h_rel = np.nan
    converged = False
    t0 = time.time()
    for it in range(max_iter):
        Y = z - u
        Ez = np.stack([ctx.erase(Y[g], g) for g in range(G)])
        R = Cb / rho + (Y - Ez).sum(axis=0)
        H = ctx.winv(R)
        Lx = np.empty_like(z)
        for g in range(G):
            Lx[g] = H - ctx.erase(H, g) + Ez[g]
        check = (it + 1) % STOP_CHECK_EVERY == 0
        Mh = alpha * Lx + (1.0 - alpha) * z
        nrm = 0.0
        zn = np.empty_like(z)
        for g in range(G):
            zn[g] = ctx.clip(Mh[g] + u[g])[0]
        if check:
            nrm = max(ctx.opnorm(Lx[g]) for g in range(G))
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
        if progress_every and (it + 1) % progress_every == 0:
            print(f"    {label}iter {it+1}  dq={q_rel:.1e}  dH={h_rel:.1e}  {time.time()-t0:.0f}s", flush=True)
        if converged:
            break
    nit = it + 1
    nrm_f = max(ctx.opnorm(H - ctx.erase(H, g) + Ez[g]) for g in range(G))
    H_feas = H / max(1.0, 2.0 * nrm_f)
    wall = time.time() - t0
    return dict(H_star=H_feas, qw1=c_scale * float(np.sum(Cb * H_feas)), n_iter=nit, converged=bool(converged), q_rel=q_rel, h_rel=h_rel,
                reached=reached, wall=wall, ms_per_iter=1e3 * wall / nit, feas_scale=2.0 * nrm_f)


# =========================================================================
# PART 3 -- PAULI-BASIS DIAGNOSTICS OF A*  (locality k, flip content f)
# =========================================================================
def pauli_label(flat_index):
    idx = np.unravel_index(flat_index, (4,) * NQ)
    return "".join(PLET[i] for i in idx)


def pauli_diagnostics(ctx, A, Dr, qw1):
    cA = to_pauli(A); cD = to_pauli(Dr)
    assert np.abs(cA.imag).max() < 1e-9 * max(np.abs(cA.real).max(), 1e-30), "A* has odd-Y components"
    cA = cA.real; cD = cD.real
    cA.flat[0] = 0.0
    a2, d2, ad = cA ** 2, cD ** 2, cA * cD
    a_tot, d_tot = a2.sum(), d2.sum()
    K = ctx.G
    w_jw = np.array([a2[ctx.wt == k].sum() for k in range(1, K + 1)]) / a_tot          # JW-frame Pauli locality (Z strings counted)
    w_k = np.array([a2[ctx.kf == k].sum() for k in range(1, K + 1)]) / a_tot           # FERMIONIC locality (Z strings not counted)
    rw_k = np.array([d2[ctx.kf == k].sum() for k in range(1, K + 1)]) / d_tot
    q_k = np.array([ad[ctx.kf == k].sum() for k in range(1, K + 1)]) / qw1
    cats = {}
    for k in range(1, K + 1):
        for cid, lab in enumerate(ctx.cat_labels):
            m = (ctx.kf == k) & (ctx.catid == cid)
            if m.any():
                w, q = a2[m].sum() / a_tot, ad[m].sum() / qw1
                if w > 1e-12 or abs(q) > 1e-12:          # zero-contribution classes are not kept
                    cats[(k, lab)] = (float(w), float(q), int(m.sum()))
    sec = {}
    for k in range(1, K + 1):
        for sid in range(len(SECTOR_NAMES)):
            m = (ctx.kf == k) & (ctx.secid == sid)
            if m.any():
                w, q = a2[m].sum() / a_tot, ad[m].sum() / qw1
                if w > 1e-12 or abs(q) > 1e-12:
                    sec[(k, sid)] = (float(w), float(q))
    big = np.flatnonzero(np.abs(cA.ravel()) > 1e-6)
    return dict(w_k=w_k, w_jw=w_jw, rw_k=rw_k, q_k=q_k, cats=cats, sec=sec, coef_idx=big, coef_val=cA.ravel()[big], wsum=float(w_k.sum()), qsum=float(q_k.sum()))


def solve_pair(task):
    k, ua, ub, phi_a, phi_b, opts, ckpt = task
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            return pickle.load(fh)
    ctx = _get_ctx()
    Dr = np.outer(phi_b, phi_b) - np.outer(phi_a, phi_a)
    c_scale = float(np.linalg.norm(Dr))
    Cb = Dr / c_scale
    lab = f"[pair {k+1}  U={0.5*(ua+ub):.4g}] "
    res = solve_qw1_admm(ctx, Cb, c_scale, label=lab, **opts)
    t1 = time.time()
    dg = pauli_diagnostics(ctx, res["H_star"], Dr, res["qw1"])
    print(f"  {lab}W1={res['qw1']:.6f}  {res['n_iter']} it  {res['wall']:.0f}s ({res['ms_per_iter']:.0f} ms/it)  "
          f"[{'converged' if res['converged'] else 'CAP HIT'}]", flush=True)
    out = dict(k=k, ci=k, **{kk: v for kk, v in res.items() if kk != "H_star"}, **dg, t_diag=time.time() - t1)
    with open(ckpt + ".tmp", "wb") as fh:
        pickle.dump(out, fh)
    os.replace(ckpt + ".tmp", ckpt)
    return out


_CTX = {}


def _init_worker():
    _CTX["ctx"] = Ctx()


def _get_ctx():
    return _CTX["ctx"]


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
    magnitude (balanced); one common centred title and one y label; every panel with its own y scale.  A single panel keeps the
    compact layout (title on top)."""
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
    plot_panels(R, items, "fig5_locality_all", rf"{LATS()} locality", r"$w_k$", "w", symlog=False)
    # ---- fig5b: physical sectors at each k (fine classes stay in the Excel file)
    for k in range(1, N + 1):
        act = [c for c in R["sec_keys"] if c[0] == k and np.nanmax(np.abs(R["sec_w"][c])) > PLOT_MIN]
        if act:
            its = [dict(label=SECTOR_LABELS[c[1]], series=c[1], y=R["sec_w"][c]) for c in act]
            pass                                    # per-k panels: combined all_ops_* figure (final_figures/)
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
    return dict(sec_keys=sec_keys, sec_w=sec_w, sec_q=sec_q, us=us, mid=mid, K=K, qw1=qw1, chi=qw1 / np.diff(us), conv=np.array([o["converged"] for o in outs]),
                w_k=np.stack([o["w_k"] for o in outs]), w_jw=np.stack([o["w_jw"] for o in outs]), rw_k=np.stack([o["rw_k"] for o in outs]), q_k=np.stack([o["q_k"] for o in outs]),
                outs=outs, cat_keys=keys, lab_index=lab_index, cat_w=cat_w, cat_q=cat_q, n_iter=np.array([o["n_iter"] for o in outs]),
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
            "States": "ground states of the half-filled sector N_up = N_dn = 2",
            "Operator basis": "normalised Pauli strings G_a = P_a / 2^(NQ/2), A* = sum_a c_a G_a, W1 = sum_a c_a dr_a",
            "Category (k, operator)": "FINE classes (Cat_* sheets): k = locality; operator = fermionic pattern of the Pauli string (n_i, c^dag_i c_j, n_k c^dag_i c_j, ...), generic site labels",
            "Physical sectors": "Sector_* sheets and fig5b: n, D, c^dag c, dressed c^dag c, c^dag c^dag c c, dressed c^dag c^dag c c (dressed = with extra n_i / D_i); they partition the fine classes",
            "Symmetry used": "U(1)_Nup x U(1)_Ndn: every matrix is block diagonal in (Nup, Ndn); eigenvalue clips are done per charge block",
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
        cnt = {c: max(int(max(o["cats"].get(c, (0, 0, 0))[2] for o in R["outs"])), 1) for c in keys}
        _sheet(writer, "Cat_counts", pd.DataFrame(dict(k=[c[0] for c in keys], legend=[c[1] for c in keys], n_strings=[cnt[c] for c in keys])), index=False)
        _sheet(writer, "Cat_weight_per_string", pd.DataFrame({f"k{c[0]} {c[1]}": R["cat_w"][c] / cnt[c] for c in keys}, index=mid_i))
        _sheet(writer, "Cat_W1_share", pd.DataFrame({f"k{c[0]} {c[1]}": R["cat_q"][c] for c in keys}, index=mid_i))
        sk = R["sec_keys"]
        _sheet(writer, "Sector_legend", pd.DataFrame(dict(k=[c[0] for c in sk], sector=[SECTOR_NAMES[c[1]] for c in sk], legend=[SECTOR_LABELS[c[1]] for c in sk],
                                                          max_weight=[float(R["sec_w"][c].max()) for c in sk])), index=False)
        _sheet(writer, "Sector_weights", pd.DataFrame({f"k{c[0]} {SECTOR_NAMES[c[1]]}": R["sec_w"][c] for c in sk}, index=mid_i))
        _sheet(writer, "Sector_W1_share", pd.DataFrame({f"k{c[0]} {SECTOR_NAMES[c[1]]}": R["sec_q"][c] for c in sk}, index=mid_i))
        allidx = sorted({int(i) for ci, _ in R["coef"] for i in ci})[:200000]
        pos = {i: j for j, i in enumerate(allidx)}
        M = np.zeros((len(allidx), len(R["coef"])))
        for p, (ci, cv) in enumerate(R["coef"]):
            for i, v in zip(ci, cv):
                if int(i) in pos:
                    M[pos[int(i)], p] = v
        _sheet(writer, "Astar_Pauli_coeffs", pd.DataFrame(M, index=pd.Index([pauli_label(i) for i in allidx], name="Pauli string"),
                                                           columns=[f"U={m:g}" for m in R["mid"]]))
        lad = {f"it to dq<{lv[0]:g}, dH<{lv[1]:g}": [r.get(lv, np.nan) for r in R["reached"]] for lv in LADDER}
        _sheet(writer, "Tolerance_ladder", pd.DataFrame(lad, index=mid_i))


# =========================================================================
# PART 6 -- DRIVER, CHECK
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


def run(args):
    t_start = time.time()
    ctx = Ctx()
    us = np.round(np.arange(args.u_min, args.u_max + 1e-9, args.del_u), 10)
    sw = prepare_sweep(ctx, us)
    npair = len(sw["us"]) - 1
    opts = dict(rho=args.admm_rho, alpha=ADMM_ALPHA_DEFAULT, max_iter=args.max_iter, tol_q=args.tol_q, tol_h=args.tol_h,
                progress_every=args.progress or None)
    base = os.path.abspath(args.outdir) if args.outdir else os.path.dirname(os.path.abspath(__file__))
    ckdir = os.path.join(base, f"_checkpoints_hubbard_{ROWS}x{COLS}")
    os.makedirs(ckdir, exist_ok=True)
    sig = hashlib.md5(repr((ROWS, COLS, T_HOP, args.admm_rho, args.max_iter, args.tol_q, args.tol_h, LADDER, "v3")).encode()).hexdigest()[:8]
    tasks = [(k, sw["us"][k], sw["us"][k + 1], sw["phis"][k], sw["phis"][k + 1], opts,
              os.path.join(ckdir, f"p{k:03d}_U{sw['us'][k]:g}_{sw['us'][k+1]:g}_{sig}.pkl")) for k in range(npair)]
    nw = max(1, min(args.n_workers or os.cpu_count() or 1, npair))
    print("=================================================================")
    print(f"  Hubbard {ROWS}x{COLS} ({N_SITES} sites, {NQ} JW qubits) -- QW1/A* U/t sweep {us[0]:g}..{us[-1]:g}, T=0, half-filled sector, full 4^{N_SITES} space")
    print(f"  {npair} adjacent U pairs, {nw} worker processes")
    print("=================================================================", flush=True)
    if nw == 1:
        _init_worker()
        outs = [solve_pair(t) for t in tasks]
    else:
        with mp.Pool(nw, initializer=_init_worker) as pool:
            outs = pool.map(solve_pair, tasks, chunksize=1)
    R = merge_pairs(sw, outs, ctx.G)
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
    save_results_excel(f"qw1_hubbard_{ROWS}x{COLS}_results.xlsx", args, R, wall)
    try:
        ff_run_final_figures(os.path.dirname(os.getcwd()))
    except Exception as e:
        print(f"[final figures] skipped: {e!r}", flush=True)
    print(f"[done] outputs in {os.getcwd()}", flush=True)


def run_check(args):
    ctx = Ctx()
    rng = np.random.default_rng(1)
    A = rng.normal(size=(DIM, DIM)); A = A + A.T
    c = to_pauli(A)
    print(f"[check] Pauli transform: round trip {np.abs(from_pauli(c) - A).max():.1e}, norm {abs((np.abs(c)**2).sum() - (A**2).sum()):.1e}")
    c0 = to_pauli(ctx.hop + 3.0 * ctx.hint)
    nz = int((np.abs(c0) > 1e-12).sum())
    print(f"[check] H(U=3) Pauli expansion: {nz} strings, imaginary part {np.abs(c0.imag).max():.1e}, identity coefficient {c0.flat[0].real:.4f}")
    off = 0.0
    mask = np.ones((DIM, DIM), bool)
    for idx in ctx.sec.values():
        mask[np.ix_(idx, idx)] = False
    print(f"[check] H block diagonal in (Nup,Ndn): off-block max {np.abs((ctx.hop + ctx.hint)[mask]).max():.1e}; {len(ctx.sec)} sectors, sizes {sorted(ctx.sg)}")
    X = rng.normal(size=(DIM, DIM)); X = X + X.T
    E_all = sum(ctx.erase(X, g) for g in range(ctx.G))
    c = to_pauli(X)
    pred = from_pauli(c * (ctx.G - ctx.wt)).real            # sum_g E_g keeps strings that are identity on g
    print(f"[check] sum_g E_g in the Pauli basis: {np.abs(E_all - pred).max():.1e}")
    phis, E, g = ground_states(ctx, np.array([2.0, 3.0]))
    Dr = np.outer(phis[1], phis[1]) - np.outer(phis[0], phis[0])
    cs = np.linalg.norm(Dr)
    res = solve_qw1_admm(ctx, Dr / cs, cs, max_iter=1500, progress_every=500)
    print(f"[check] pair U=2..3: W1 = {res['qw1']:.6f} after {res['n_iter']} it ({res['ms_per_iter']:.0f} ms/it); "
          f"feasibility scale {res['feas_scale']:.4f}  (reference from the independent SU(2)xSU(2) block code: 0.225727)")
    print("CHECK DONE")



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
    ap = argparse.ArgumentParser(description="QW1/A* of the half-filled 2x2 Hubbard model, JW qubits, normalised Pauli basis.")
    ap.add_argument("--u-min", type=float, default=U_MIN, dest="u_min")
    ap.add_argument("--u-max", type=float, default=U_MAX, dest="u_max")
    ap.add_argument("--del-u", type=float, default=DEL_U, dest="del_u")
    ap.add_argument("--admm-rho", type=float, default=ADMM_RHO_DEFAULT, dest="admm_rho")
    ap.add_argument("--tol-q", type=float, default=TOL_Q_DEFAULT, dest="tol_q")
    ap.add_argument("--tol-h", type=float, default=TOL_H_DEFAULT, dest="tol_h")
    ap.add_argument("--max-iter", type=int, default=MAX_ITER_DEFAULT, dest="max_iter")
    ap.add_argument("--n-workers", type=int, default=0, dest="n_workers", help="worker processes (default: all CPUs)")
    ap.add_argument("--progress", type=int, default=0, help="print a progress line every N iterations")
    ap.add_argument("--quick", action="store_true", help="smoke test: U = 1..4, step 1")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--figures-only", action="store_true", dest="figures_only",
                    help="no computation: (re)draw the final manuscript figures (final_figures/*.pdf) from the result workbooks under --outdir / the script folder")
    args = ap.parse_args()
    if args.figures_only:
        ff_run_final_figures(os.path.abspath(args.outdir) if args.outdir else os.path.dirname(os.path.abspath(__file__)))
        return
    if args.quick:
        args.u_min, args.u_max, args.del_u = 1.0, 4.0, 1.0
    if args.check:
        run_check(args)
    else:
        run(args)


if __name__ == "__main__":
    mp.freeze_support()
    main()
