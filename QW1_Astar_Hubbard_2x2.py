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

PHYSICAL SECTORS (figures fig5b_locality_k<k>: at most six curves per k instead of one per fine class)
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
    fig1_qw1_chi, fig5_locality_all, fig5b_locality_k<k>, fig6_category_contributions,
    qw1_hubbard_2x2_results.xlsx (all numbers, A* Pauli coefficients), run_log.txt (iterations, ms per iteration, tolerance ladder per pair)

HOW TO RUN
----------
   python QW1_Astar_Hubbard_2x2.py                 # full sweep, one worker process per U pair (--n-workers)
   python QW1_Astar_Hubbard_2x2.py --quick         # smoke test, U = 1..4
   python QW1_Astar_Hubbard_2x2.py --check         # Pauli transform / Hamiltonian / block structure / one short ADMM, then exit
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
    fig.savefig(f"{stem}.png")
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
    args = ap.parse_args()
    if args.quick:
        args.u_min, args.u_max, args.del_u = 1.0, 4.0, 1.0
    if args.check:
        run_check(args)
    else:
        run(args)


if __name__ == "__main__":
    mp.freeze_support()
    main()
