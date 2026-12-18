"""QKP paper -- independent verification code in ONE file (merged from qkp_lib, w1_direct, w1_sdp,
run_cheap, run_w1, run_null, make_figs and the test_* scripts; logic unchanged).

Sub-commands
  python qkp_verify.py cheap  heis R C J2 out.json          energies, gaps, bond correlators, fidelity, d_k, trace-norm shares (no SDP)
  python qkp_verify.py cheap  hub  R C -  out.json
  python qkp_verify.py w1     heis R C J2 out.jsonl i1 i2 ...   W1 + QKP (Clarabel interior point), one JSON line per pair
  python qkp_verify.py w1     hub  R C -  out.jsonl i1 i2 ...
  python qkp_verify.py null   R C J2 out.jsonl seed i1 i2 ...   null models (random / local generator) at equal fidelity,
                                                              any Heisenberg R x C lattice (was hard-wired to 2x4)
  python qkp_verify.py figs                                   figures into figs/ (uses cheap/*.json and res/*.jsonl if present on disk,
                                                              otherwise the result data embedded at the end of this file)
  python qkp_verify.py data   [dir]                           write the embedded result files (cheap/*.json, res/*.jsonl) to dir (default .)
  python qkp_verify.py check                                  recompute W1-derived sums / consistency checks on the embedded data
  python qkp_verify.py selftest                               unit tests (Pauli transform, Hubbard/Heisenberg vs dense, W1 on product states)

Requires numpy, scipy, matplotlib, clarabel (cvxpy only for the reference solver / selftest).
Note: the interior-point solver does not fit N=12 in memory on a laptop; use it for N<=8 (Heisenberg) / 2x2 Hubbard.

FIGURES: vector PDF only (no PNG).  fig_null / fig_null2 use the 2x2 panel layout (7.0 x 4.9 in, fonts >= 7 pt).  The final bond/gap figure
of the manuscript is produced by the QW1 scripts (final_figures/bonds_gap.pdf, ED-recomputed gaps).
"""
import sys, os, json, time, glob, itertools, functools
import numpy as np
import scipy.sparse as sp
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:      # only needed for the 'figs' sub-command
    matplotlib = plt = None

LAM = np.logspace(np.log10(0.02), np.log10(50), 51)   # Heisenberg lambda grid
UGRID = np.arange(0.5, 10.0 + 1e-9, 0.5)              # Hubbard U grid



# ===================== qkp_lib: models, Pauli transform, locality =====================


# ---------------------------------------------------------------- bits ----
POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int8)


def popcount(a):
    a = np.asarray(a, dtype=np.int64)
    return POP16[a & 0xFFFF] + POP16[(a >> 16) & 0xFFFF]


# ---------------------------------------------------------- Heisenberg ----
def heisenberg_bonds(R, C):
    """Return dict bond-class -> list of (i,j)."""
    s = lambda r, c: r * C + c
    bonds = {"x": [], "y": [], "d": []}
    for r in range(R):
        for c in range(C):
            if c + 1 < C:
                bonds["x"].append((s(r, c), s(r, c + 1)))
            if r + 1 < R:
                bonds["y"].append((s(r, c), s(r + 1, c)))
            if r + 1 < R and c + 1 < C:
                bonds["d"].append((s(r, c), s(r + 1, c + 1)))
                bonds["d"].append((s(r, c + 1), s(r + 1, c)))
    return bonds


def sector_states(N, n_up):
    """Basis states (ints) of N qubits with popcount n_up, sorted."""
    st = np.arange(1 << N)
    return st[popcount(st) == n_up]


def heis_sector_matrix(N, pairs_with_J, states):
    """Dense H = sum J S_i.S_j in the given fixed-popcount basis."""
    index = {int(v): k for k, v in enumerate(states)}
    D = len(states)
    H = np.zeros((D, D))
    for (i, j), J in pairs_with_J:
        if J == 0:
            continue
        bi = (states >> i) & 1
        bj = (states >> j) & 1
        H[np.arange(D), np.arange(D)] += J * 0.25 * np.where(bi == bj, 1, -1)
        diff = np.nonzero(bi != bj)[0]
        for k in diff:
            v = int(states[k]) ^ ((1 << i) | (1 << j))
            H[index[v], k] += 0.5 * J
    return H


def spin_sq_sector(N, states):
    """S_tot^2 in a fixed-popcount basis (all-to-all S_i.S_j)."""
    pairs = [((i, j), 2.0) for i in range(N) for j in range(i + 1, N)]
    return heis_sector_matrix(N, pairs, states) + 0.75 * N * np.eye(len(states))


class Heisenberg:
    def __init__(self, R, C):
        self.R, self.C, self.N = R, C, R * C
        self.bonds = heisenberg_bonds(R, C)
        self.states = sector_states(self.N, self.N // 2)
        self.S2 = spin_sq_sector(self.N, self.states)
        self.Hparts = {
            k: heis_sector_matrix(self.N, [(b, 1.0) for b in v], self.states)
            for k, v in self.bonds.items()
        }
        # single-bond operators for correlators
        self._bondops = {
            k: [heis_sector_matrix(self.N, [(b, 1.0)], self.states) for b in v]
            for k, v in self.bonds.items()
        }

    def ground_state(self, lam, J2, Jx=1.0):
        H = Jx * self.Hparts["x"] + lam * Jx * self.Hparts["y"] + J2 * self.Hparts["d"]
        E, V = np.linalg.eigh(H)
        S2 = np.einsum("ik,ij,jk->k", V, self.S2, V)
        singlet = np.nonzero(np.abs(S2) < 1e-6)[0]
        g = singlet[0]
        assert g == 0, "ground state is not a singlet"
        gap_singlet = E[singlet[1]] - E[g]
        gap_all = E[1] - E[0]
        psi_sec = V[:, g]
        psi = np.zeros(1 << self.N)
        psi[self.states] = psi_sec
        corr = {k: float(np.mean([psi_sec @ op @ psi_sec for op in ops]))
                for k, ops in self._bondops.items() if ops}
        return dict(psi=psi, E=E[g], gap_singlet=gap_singlet, gap=gap_all,
                    S2_first_excited=S2[1], corr=corr)


# ------------------------------------------------------------ Hubbard ----
class Hubbard:
    """Half-filled Fermi-Hubbard on an R x C lattice (R = 2 ordering of the paper)."""

    def __init__(self, R, C, t=1.0):
        self.R, self.C, self.N = R, C, R * C
        self.Nq = 2 * self.N
        self.t = t
        site = lambda r, c: R * c + r  # = 2*column + row for R = 2
        self.site = site
        self.bonds = []
        for r in range(R):
            for c in range(C):
                if c + 1 < C:
                    self.bonds.append((site(r, c), site(r, c + 1)))
                if r + 1 < R:
                    self.bonds.append((site(r, c), site(r + 1, c)))
        st = np.arange(1 << self.Nq)
        up = st & int(sum(1 << (2 * i) for i in range(self.N)))
        dn = st & int(sum(1 << (2 * i + 1) for i in range(self.N)))
        mask = (popcount(up) == self.N // 2) & (popcount(dn) == self.N // 2)
        self.states = st[mask]
        idx = {int(v): k for k, v in enumerate(self.states)}
        D = len(self.states)
        T = np.zeros((D, D))
        for (i, j) in self.bonds:
            for sp in (0, 1):
                a, b = 2 * i + sp, 2 * j + sp
                for (p, q) in ((a, b), (b, a)):  # c_p^dag c_q
                    for k, v in enumerate(self.states):
                        v = int(v)
                        if (v >> q) & 1 and not (v >> p) & 1:
                            lo, hi = min(p, q), max(p, q)
                            between = (v >> (lo + 1)) & ((1 << (hi - lo - 1)) - 1)
                            sgn = (-1) ** bin(between).count("1")
                            w = v ^ (1 << p) ^ (1 << q)
                            T[idx[w], k] += -t * sgn
        self.T = T
        nu = np.array([[(int(v) >> (2 * i)) & 1 for i in range(self.N)] for v in self.states])
        nd = np.array([[(int(v) >> (2 * i + 1)) & 1 for i in range(self.N)] for v in self.states])
        self.Udiag = np.sum((nu - 0.5) * (nd - 0.5), axis=1)

    def ground_state(self, U):
        H = self.T + np.diag(U * self.Udiag)
        E, V = np.linalg.eigh(H)
        psi = np.zeros(1 << self.Nq)
        psi[self.states] = V[:, 0]
        return dict(psi=psi, E=E[0], gap=E[1] - E[0])


# --------------------------------------------------- Pauli transform ----
def _wht_rows(a):
    """Unnormalised Walsh-Hadamard transform along axis 1 (in place-ish)."""
    rows, n = a.shape
    h = 1
    while h < n:
        a = a.reshape(rows, n // (2 * h), 2, h)
        a0 = a[:, :, 0, :].copy()
        a[:, :, 0, :] += a[:, :, 1, :]
        a[:, :, 1, :] = a0 - a[:, :, 1, :]
        a = a.reshape(rows, n)
        h *= 2
    return a


def pauli_coeffs_from_F(F, nq):
    """F[x,k] = M[k, k^x].  Returns real array T[x,z] = Tr[P_{x,z} M]
    (only even-|x&z| strings kept; odd-Y entries are returned as 0)."""
    S = _wht_rows(F.astype(np.float64))  # sum_k (-1)^{z.k} M[k,k^x]
    x = np.arange(1 << nq)[:, None]
    z = np.arange(1 << nq)[None, :]
    ny = popcount(x & z)
    phase = np.where(ny % 4 == 0, 1.0, np.where(ny % 4 == 2, -1.0, 0.0))
    return S * phase


def pauli_coeffs_dense(M):
    nq = int(np.log2(M.shape[0]))
    n = 1 << nq
    k = np.arange(n)
    F = M[k[None, :], k[None, :] ^ k[:, None]]
    return pauli_coeffs_from_F(F, nq)


def pauli_coeffs_vectors(vecs, weights):
    """M = sum_a w_a v_a v_a^T  (real vectors)."""
    n = len(vecs[0])
    nq = int(np.log2(n))
    k = np.arange(n)
    F = np.zeros((n, n))
    for v, w in zip(vecs, weights):
        F += w * v[None, :] * v[k[None, :] ^ k[:, None]]
    return pauli_coeffs_from_F(F, nq)


# -------------------------------------------------------- locality ----
def locality_spin(nq):
    x = np.arange(1 << nq)[:, None]
    z = np.arange(1 << nq)[None, :]
    return popcount(x | z).astype(np.int8)


def _jw_inside_mask(x, nq):
    """Qubits strictly inside the JW strings of the flip set x (consecutive pairing)."""
    flips = [q for q in range(nq) if (x >> q) & 1]
    m = 0
    for a, b in zip(flips[0::2], flips[1::2]):
        for q in range(a + 1, b):
            m |= 1 << q
    return m


def locality_fermion(nsites):
    """Number of lattice sites carrying a flip or a density factor.
    Strings with an odd number of flips (parity-odd) get k = -1."""
    nq = 2 * nsites
    n = 1 << nq
    z = np.arange(n)
    even = int(sum(1 << (2 * i) for i in range(nsites)))
    K = np.empty((n, n), dtype=np.int8)
    for x in range(n):
        if bin(x).count("1") % 2:
            K[x] = -1
            continue
        J = _jw_inside_mask(x, nq)
        D = (z ^ J) & ~x & (n - 1)
        m = x | D
        K[x] = popcount((m | (m >> 1)) & even)
    return K


def shares(T1, T2, K, kmax, signed=False):
    """Locality shares.  signed=False: sum T1^2 per k / total (T2 ignored).
    signed=True: sum T1*T2 per k / total."""
    vals = T1 * T2 if signed else T1 * T1
    out = np.zeros(kmax + 1)
    for k in range(kmax + 1):
        out[k] = vals[K == k].sum()
    tot = vals[K >= 1].sum()
    return out / tot, tot


# ===================== w1_direct: interior-point W1 (Clarabel) =====================


SQ2 = np.sqrt(2.0)


class _Vars:
    def __init__(self):
        self.n = 0
        self.blocks = {}

    def add(self, key, m):
        iu, ju = np.triu_indices(m)
        idx = np.full((m, m), -1, dtype=np.int64)
        ids = self.n + np.arange(len(iu))
        idx[iu, ju] = ids
        idx[ju, iu] = ids
        self.blocks[key] = idx
        self.n += len(iu)
        return idx


def _triu_colmajor(m):
    # Clarabel svec ordering: upper triangle, column by column
    rows, cols = [], []
    for j in range(m):
        for i in range(j + 1):
            rows.append(i)
            cols.append(j)
    return np.array(rows), np.array(cols)


def solve_w1_direct(drho, n_sites, bits_per_site, charge, site_perms=None, onsite_map=None,
             tol=1e-9, verbose=False, max_iter=500, near_opt=None):
    """near_opt (optional): dict(M=symmetric matrix, sense=+1|-1, w1_ref=float, eps=float).  Adds the linear
    constraint Tr[A drho] >= (1-eps)*w1_ref and replaces the objective by sense*Tr[A M]  (sense=+1: minimise,
    -1: maximise) -> extreme value of Tr[A M] over the near-optimal face {||A||_L<=1, Tr[A drho]>=(1-eps) W1}.
    onsite_map: optional involution on basis-state ints that is a product of identical
    on-site permutations (e.g. global spin flip) and leaves drho invariant.  A and B_s are
    constrained to be invariant and the cones of image sectors are dropped (exact)."""
    import clarabel  # lazy import
    nq = n_sites * bits_per_site
    n = 1 << nq
    states = np.arange(n)
    ch = charge(states)
    sectors = {int(q): states[ch == q] for q in np.unique(ch)}
    lmask = (1 << bits_per_site) - 1

    V = _Vars()
    for q, ix in sectors.items():
        V.add(("A", q), len(ix))

    # which sites to constrain
    if site_perms:
        orbit_rep, seen = [], set()
        for s in range(n_sites):
            if s in seen:
                continue
            orbit_rep.append(s)
            seen |= {p[s] for p in site_perms}
        sites = orbit_rep
    else:
        sites = list(range(n_sites))

    rowsG, colsG, valsG, b, cones = [], [], [], [], []
    eq_rows, eq_cols, eq_vals = [], [], []
    eq_count = [0]

    def tie(idx1, idx2, kmap):
        iu, ju = np.triu_indices(idx1.shape[0])
        a1 = idx1[iu, ju]; a2 = idx2[kmap[iu], kmap[ju]]
        sel = a1 != a2
        k = np.count_nonzero(sel)
        er = eq_count[0] + np.arange(k)
        eq_rows.extend([er, er]); eq_cols.extend([a1[sel], a2[sel]])
        eq_vals.extend([np.ones(k), -np.ones(k)])
        eq_count[0] += k

    keep_sector = {q: True for q in sectors}
    if onsite_map is not None:
        for q, ix in sectors.items():
            img = onsite_map(ix)
            q2 = int(charge(img[:1])[0])
            pos2 = {int(v): k for k, v in enumerate(sectors[q2])}
            kmap = np.array([pos2[int(v)] for v in img])
            if q2 >= q:
                tie(V.blocks[("A", q)], V.blocks[("A", q2)], kmap)
            if q2 < q:
                keep_sector[q] = False
    r0 = 0
    for s in sites:
        sh = s * bits_per_site
        rest_states = states[((states >> sh) & lmask) == 0]
        rch = charge(rest_states)
        rsec = {int(q): rest_states[rch == q] for q in np.unique(rch)}
        pos = {}
        for q, ix in rsec.items():
            V.add(("B", s, q), len(ix))
            for k, v in enumerate(ix):
                pos[int(v)] = (q, k)
        if onsite_map is not None:
            for q, ix in rsec.items():
                img = onsite_map(ix) & ~(lmask << sh)
                q2 = int(charge(img[:1])[0])
                if q2 >= q:
                    kmap = np.array([pos[int(v)][1] for v in img])
                    tie(V.blocks[("B", s, q)], V.blocks[("B", s, q2)], kmap)
        for q, ix in sectors.items():
            if not keep_sector[q]:
                continue
            m = len(ix)
            Aidx = V.blocks[("A", q)]
            loc = (ix >> sh) & lmask
            rest = ix & ~(lmask << sh)
            rq = np.empty(m, dtype=np.int64)
            rk = np.empty(m, dtype=np.int64)
            for k in range(m):
                rq[k], rk[k] = pos[int(rest[k])]
            ti, tj = _triu_colmajor(m)
            scale = np.where(ti == tj, 1.0, SQ2)
            nrow = len(ti)
            same = loc[ti] == loc[tj]
            aid = Aidx[ti, tj]
            bid = np.full(nrow, -1, dtype=np.int64)
            for k in np.nonzero(same)[0]:
                bid[k] = V.blocks[("B", s, int(rq[ti[k]]))][rk[ti[k]], rk[tj[k]]]
            bhalf = np.where(ti == tj, 0.5, 0.0)
            for sign in (+1.0, -1.0):  # cone: 1/2 I - sign*M  >= 0  ->  s = b - G x
                rr = r0 + np.arange(nrow)
                rowsG.append(rr); colsG.append(aid); valsG.append(sign * scale)
                sel = bid >= 0
                rowsG.append(rr[sel]); colsG.append(bid[sel]); valsG.append(-sign * scale[sel])
                b.append(bhalf)
                cones.append(clarabel.PSDTriangleConeT(m))
                r0 += nrow

    # lattice-symmetry equalities on A
    e0 = eq_count[0]
    if site_perms:
        for p in site_perms:
            # permute qubits: site s -> p[s]
            img = np.zeros(n, dtype=np.int64)
            for s in range(n_sites):
                img |= ((states >> (s * bits_per_site)) & lmask) << (p[s] * bits_per_site)
            for q, ix in sectors.items():
                pi = {int(v): k for k, v in enumerate(ix)}
                kk = np.array([pi[int(v)] for v in img[ix]])
                Aidx = V.blocks[("A", q)]
                iu, ju = np.triu_indices(len(ix))
                a1 = Aidx[iu, ju]
                a2 = Aidx[kk[iu], kk[ju]]
                sel = a1 != a2
                k = np.count_nonzero(sel)
                er = e0 + np.arange(k)
                eq_rows += [er, er]; eq_cols += [a1[sel], a2[sel]]
                eq_vals += [np.ones(k), -np.ones(k)]
                e0 += k
    neq = e0

    nv = V.n
    # objective: minimise -Tr[A drho]
    c = np.zeros(nv)
    for q, ix in sectors.items():
        blk = drho[np.ix_(ix, ix)]
        if not np.any(blk):
            continue
        iu, ju = np.triu_indices(len(ix))
        w = np.where(iu == ju, 1.0, 2.0) * blk[iu, ju]
        np.add.at(c, V.blocks[("A", q)][iu, ju], -w)

    if near_opt is not None:
        c0 = c.copy()                      # c0 . x = -Tr[A drho]
        c = np.zeros(nv)
        for q, ix in sectors.items():
            blk = near_opt["M"][np.ix_(ix, ix)]
            if not np.any(blk):
                continue
            iu, ju = np.triu_indices(len(ix))
            w = np.where(iu == ju, 1.0, 2.0) * blk[iu, ju]
            np.add.at(c, V.blocks[("A", q)][iu, ju], near_opt["sense"] * w)
        # slack s = b - G x = Tr[A drho] - (1-eps) W1 >= 0   with row G = c0, b = -(1-eps) W1
        rowsG.append(np.full(nv, r0)); colsG.append(np.arange(nv)); valsG.append(c0)
        b.append(np.array([-(1.0 - near_opt["eps"]) * near_opt["w1_ref"]]))
        cones.append(clarabel.NonnegativeConeT(1))
        r0 += 1
    Gpsd = sp.csc_matrix((np.concatenate(valsG), (np.concatenate(rowsG), np.concatenate(colsG))),
                         shape=(r0, nv))
    bvec = np.concatenate(b)
    if neq:
        Geq = sp.csc_matrix((np.concatenate(eq_vals), (np.concatenate(eq_rows), np.concatenate(eq_cols))),
                            shape=(neq, nv))
        G = sp.vstack([Geq, Gpsd]).tocsc()
        bvec = np.concatenate([np.zeros(neq), bvec])
        cones = [clarabel.ZeroConeT(neq)] + cones
    else:
        G = Gpsd
    P = sp.csc_matrix((nv, nv))
    st = clarabel.DefaultSettings()
    st.verbose = verbose
    st.tol_gap_abs = tol; st.tol_gap_rel = tol; st.tol_feas = tol
    st.max_iter = max_iter
    sol = clarabel.DefaultSolver(P, c, G, bvec, cones, st).solve()
    x = np.array(sol.x)
    Afull = np.zeros((n, n))
    for q, ix in sectors.items():
        Afull[np.ix_(ix, ix)] = x[V.blocks[("A", q)]]
    info = dict(status=str(sol.status), primal=-sol.obj_val, dual=-sol.obj_val_dual,
                iters=sol.iterations, time=sol.solve_time, nvar=nv, ncone=len(cones), obj=float(sol.obj_val))
    if near_opt is not None:
        info["n2"] = float(np.sum(Afull * near_opt["M"]))
    return float(np.sum(Afull * drho)), Afull, info


# ===================== w1_sdp: reference cvxpy formulation + Lipschitz checker =====================


def solve_w1_cvxpy(drho, n_sites, bits_per_site, charge, solver="CLARABEL", verbose=False):
    """drho: dense real symmetric matrix on 2^(n_sites*bits_per_site) states.
    charge: function int-array -> hashable-able integer code (vectorised)."""
    import cvxpy as cp
    nq = n_sites * bits_per_site
    n = 1 << nq
    states = np.arange(n)
    ch = charge(states)
    sectors = {}
    for q in np.unique(ch):
        sectors[int(q)] = states[ch == q]

    A = {q: cp.Variable((len(ix), len(ix)), symmetric=True) for q, ix in sectors.items()}
    obj = 0
    for q, ix in sectors.items():
        blk = drho[np.ix_(ix, ix)]
        if np.abs(blk).max() > 0:
            obj = obj + cp.sum(cp.multiply(blk, A[q]))

    cons = []
    lmask = (1 << bits_per_site) - 1
    for s in range(n_sites):
        sh = s * bits_per_site
        rest_states = states[((states >> sh) & lmask) == 0]
        rch = charge(rest_states)
        rsec = {int(q): rest_states[rch == q] for q in np.unique(rch)}
        B = {q: cp.Variable((len(ix), len(ix)), symmetric=True) for q, ix in rsec.items()}
        for q, ix in sectors.items():
            m = len(ix)
            loc = (ix >> sh) & lmask
            rest = ix & ~(lmask << sh)
            expr = A[q]
            for l in np.unique(loc):
                rows = np.nonzero(loc == l)[0]
                rq = int(charge(np.array([rest[rows[0]]]))[0])
                rix = rsec[rq]
                pos = {int(v): k for k, v in enumerate(rix)}
                cols = np.array([pos[int(v)] for v in rest[rows]])
                S = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, len(rix)))
                expr = expr - S @ B[rq] @ S.T
            half = 0.5 * np.eye(m)
            cons += [half - expr >> 0, half + expr >> 0]

    prob = cp.Problem(cp.Maximize(obj), cons)
    prob.solve(solver=solver, verbose=verbose)
    Afull = np.zeros((n, n))
    for q, ix in sectors.items():
        Afull[np.ix_(ix, ix)] = A[q].value
    return prob.value, Afull, prob


def lipschitz_const(A, n_sites, bits_per_site, solver="CLARABEL"):
    """||A||_L = 2 max_s min_B ||A - I_s (x) B||_inf, each site solved as a small SDP
    (dense, no symmetry reduction).  Used only to certify returned operators."""
    import cvxpy as cp
    nq = n_sites * bits_per_site
    n = 1 << nq
    d = 1 << bits_per_site
    worst = 0.0
    for s in range(n_sites):
        # permute so that site s is the leading factor
        perm_bits = list(range(s * bits_per_site, (s + 1) * bits_per_site)) + \
            [q for q in range(nq) if not (s * bits_per_site <= q < (s + 1) * bits_per_site)]
        idx = np.zeros(n, dtype=np.int64)
        for new in range(n):
            old = 0
            for pos, q in enumerate(perm_bits):
                if (new >> (nq - 1 - pos)) & 1:
                    old |= 1 << q
            idx[new] = old
        Ap = A[np.ix_(idx, idx)]
        B = cp.Variable((n // d, n // d), symmetric=True)
        t = cp.Variable()
        M = Ap - cp.kron(np.eye(d), B)
        prob = cp.Problem(cp.Minimize(t), [t * np.eye(n) - M >> 0, t * np.eye(n) + M >> 0])
        prob.solve(solver=solver)
        worst = max(worst, prob.value)
    return 2 * worst


# ===================== run_cheap =====================





def helstrom_vectors(p1, p2):
    """Eigenvectors of drho = p2 p2^T - p1 p1^T (rank 2)."""
    ov = p1 @ p2
    e1 = p1
    r = p2 - ov * p1
    e2 = r / np.linalg.norm(r)
    a = np.array([ov, np.linalg.norm(r)])  # p2 in basis (e1, e2)
    M = np.outer(a, a) - np.diag([1.0, 0.0])
    ev, U = np.linalg.eigh(M)
    vecs = [U[0, k] * e1 + U[1, k] * e2 for k in range(2)]
    return ev, vecs  # ev[0] < 0 < ev[1]


def cmd_cheap(argv):
    model, R, C, J2, out = argv[0], int(argv[1]), int(argv[2]), argv[3], argv[4]
    t0 = time.time()
    if model == "heis":
        J2 = float(J2)
        m = Heisenberg(R, C); nq = m.N
        grid = LAM
        pts = [m.ground_state(l, J2) for l in grid]
        mids = np.sqrt(grid[:-1] * grid[1:])
        K = locality_spin(nq)
        kmax = m.N
    else:
        m = Hubbard(R, C); nq = m.Nq
        grid = UGRID
        pts = [m.ground_state(u) for u in grid]
        mids = 0.5 * (grid[:-1] + grid[1:])
        K = locality_fermion(m.N)
        kmax = m.N
    res = dict(model=model, R=R, C=C, J2=J2 if model == "heis" else None,
               grid=grid.tolist(), mids=mids.tolist(),
               E=[p["E"] for p in pts], gap=[p["gap"] for p in pts])
    if model == "heis":
        res["gap_singlet"] = [p["gap_singlet"] for p in pts]
        res["corr"] = {k: [p["corr"][k] for p in pts] for k in pts[0]["corr"]}
    fid, nF, n1, dks, qtr = [], [], [], [], []
    for i in range(len(grid) - 1):
        p1, p2 = pts[i]["psi"], pts[i + 1]["psi"]
        if p1 @ p2 < 0:
            p2 = -p2
        f = abs(p1 @ p2)
        fid.append(f)
        Tr = pauli_coeffs_vectors([p2, p1], [1.0, -1.0])
        dk, tot = shares(Tr, None, K, kmax)
        ev, (vm, vp) = helstrom_vectors(p1, p2)
        TA = pauli_coeffs_vectors([vp, vm], [1.0, -1.0])
        qk, tot_tr = shares(TA, Tr, K, kmax, signed=True)
        nF.append(float(np.sqrt(tot / 2 ** nq)))
        n1.append(float(tot_tr / 2 ** nq))
        dks.append(dk.tolist()); qtr.append(qk.tolist())
        del Tr, TA
        print(i, f"{time.time()-t0:.0f}s", flush=True)
    res.update(fidelity=fid, normF=nF, norm1=n1, dk=dks, qk_tr=qtr,
               normF_exact=[float(np.sqrt(2 * (1 - f * f))) for f in fid],
               norm1_exact=[float(2 * np.sqrt(1 - f * f)) for f in fid])
    json.dump(res, open(out, "w"))



# ===================== run_w1 =====================





def lattice_perms(R, C):
    return [[(R - 1 - r if fr else r) * C + (C - 1 - c if fc else c)
             for r in range(R) for c in range(C)] for fr in (0, 1) for fc in (0, 1)]


def invariant_perms(drho, perms, n_sites, bits):
    """Keep only site permutations that leave drho invariant (as plain qubit permutations)."""
    n = drho.shape[0]
    st = np.arange(n)
    lm = (1 << bits) - 1
    good = []
    for p in perms:
        img = np.zeros(n, dtype=np.int64)
        for s in range(n_sites):
            img |= ((st >> (s * bits)) & lm) << (p[s] * bits)
        if np.allclose(drho[np.ix_(img, img)], drho, atol=1e-12):
            good.append(p)
    return good


def cmd_w1(argv):
    model, R, C, J2, out = argv[0], int(argv[1]), int(argv[2]), argv[3], argv[4]
    idxs = [int(a) for a in argv[5:]]
    if model == "heis":
        J2 = float(J2)
        m = Heisenberg(R, C); N = m.N; bits = 1; nq = N
        charge = popcount
        full = (1 << N) - 1
        flip = lambda s: s ^ full
        K = locality_spin(nq)
        gs = lambda i: m.ground_state(LAM[i], J2)["psi"]
        mid = lambda i: float(np.sqrt(LAM[i] * LAM[i + 1]))
        perms0 = lattice_perms(R, C)
    else:
        m = Hubbard(R, C); N = m.N; bits = 2; nq = 2 * N
        upm = int(sum(1 << (2 * i) for i in range(N)))
        charge = lambda s: popcount(s & upm) * 64 + popcount(s & (upm << 1))
        flip = None
        K = locality_fermion(N)
        gs = lambda i: m.ground_state(UGRID[i])["psi"]
        mid = lambda i: float(0.5 * (UGRID[i] + UGRID[i + 1]))
        site = m.site
        perms0 = []
        for fr in (0, 1):
            for fc in (0, 1):
                p = [0] * N
                for r in range(R):
                    for c in range(C):
                        p[site(r, c)] = site(R - 1 - r if fr else r, C - 1 - c if fc else c)
                perms0.append(p)
    kmax = N
    for i in idxs:
        p1, p2 = gs(i), gs(i + 1)
        drho = np.outer(p2, p2) - np.outer(p1, p1)
        perms = invariant_perms(drho, perms0, N, bits)
        fl = flip
        if fl is not None:
            img = fl(np.arange(drho.shape[0]))
            if not np.allclose(drho[np.ix_(img, img)], drho, atol=1e-12):
                fl = None
        t = time.time()
        w, A, info = solve_w1_direct(drho, N, bits, charge, site_perms=perms, onsite_map=fl)
        Tr = pauli_coeffs_vectors([p2, p1], [1.0, -1.0])
        TA = pauli_coeffs_dense(A)
        qk, wsum = shares(TA, Tr, K, kmax, signed=True)
        wk, _ = shares(TA, None, K, kmax)
        dk, _ = shares(Tr, None, K, kmax)
        rec = dict(model=model, R=R, C=C, J2=J2 if model == "heis" else None, i=i, mid=mid(i),
                   W1=w, primal=info["primal"], dual=info["dual"], status=info["status"],
                   time=time.time() - t, nperms=len(perms), flip=fl is not None,
                   qk=qk.tolist(), wk=wk.tolist(), dk=dk.tolist(),
                   parseval_check=float(wsum / 2 ** nq))
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        np.save(out.replace(".jsonl", f"_A_{i}.npy"), A.astype(np.float32))
        print(json.dumps({k: rec[k] for k in ("i", "mid", "W1", "dual", "status", "time", "nperms", "flip")}), flush=True)



# ===================== run_null =====================





def perm_matrix_on_states(states, p):
    """Map basis state (Sz=0 sector) under site permutation p -> index array."""
    img = np.zeros_like(states)
    for s in range(len(p)):
        img |= ((states >> s) & 1) << p[s]
    pos = {int(v): k for k, v in enumerate(states)}
    return np.array([pos[int(v)] for v in img])


def symmetrise(vec, psi, perms_idx):
    """Project vec onto the 1D-character sector of psi under the lattice group."""
    out = np.zeros_like(vec)
    for ix in perms_idx:
        g_psi = np.empty_like(psi); g_psi[ix] = psi
        chi = np.sign(g_psi @ psi)
        g_vec = np.empty_like(vec); g_vec[ix] = vec
        out += chi * g_vec
    return out / len(perms_idx)


def cmd_null(argv):
    R, C = int(argv[0]), int(argv[1])
    J2, out, seed = float(argv[2]), argv[3], int(argv[4])
    idxs = [int(a) for a in argv[5:]]
    rng = np.random.default_rng(seed)
    m = Heisenberg(R, C); N = m.N; full = (1 << N) - 1
    st = m.states
    perms = lattice_perms(R, C)
    pidx = [perm_matrix_on_states(st, p) for p in perms]
    # singlet projector in the Sz=0 sector
    ev, U = np.linalg.eigh(m.S2)
    Us = U[:, np.abs(ev) < 1e-8]
    K = locality_spin(N)
    allbonds = [b for v in m.bonds.values() for b in v]
    for i in idxs:
        g1, g2 = m.ground_state(LAM[i], J2), m.ground_state(LAM[i + 1], J2)
        a, b = g1["psi"][st], g2["psi"][st]
        F = abs(a @ b)
        fakes = {}
        # random
        v = Us @ rng.normal(size=Us.shape[1])
        fakes["random"] = symmetrise(v, a, pidx)
        # local
        V = sum(rng.normal() * heis_sector_matrix(N, [(bb, 1.0)], st) for bb in allbonds)
        fakes["local"] = symmetrise(V @ a, a, pidx)
        for kind, eta in fakes.items():
            eta = eta - (eta @ a) * a
            eta /= np.linalg.norm(eta)
            b2 = F * a + np.sqrt(1 - F * F) * eta
            p1 = np.zeros(1 << N); p1[st] = a
            p2 = np.zeros(1 << N); p2[st] = b2
            drho = np.outer(p2, p2) - np.outer(p1, p1)
            pr = invariant_perms(drho, perms, N, 1)
            img = np.arange(1 << N) ^ full
            fl = (lambda s: s ^ full) if np.allclose(drho[np.ix_(img, img)], drho) else None
            t = time.time()
            w, A, info = solve_w1_direct(drho, N, 1, popcount, site_perms=pr, onsite_map=fl)
            Tr = pauli_coeffs_vectors([p2, p1], [1.0, -1.0])
            TA = pauli_coeffs_dense(A)
            qk, _ = shares(TA, Tr, K, N, signed=True)
            dk, _ = shares(Tr, None, K, N)
            rec = dict(kind=kind, J2=J2, i=i, mid=float(np.sqrt(LAM[i] * LAM[i + 1])), F=float(F),
                       W1=w, dual=info["dual"], status=info["status"], nperms=len(pr),
                       time=time.time() - t, qk=qk.tolist(), dk=dk.tolist())
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec[k] for k in ("kind", "i", "mid", "W1", "status", "nperms", "time")}), flush=True)



# ===================== make_figs =====================



(plt.rcParams.update if plt else (lambda d: None))({"font.size": 9, "font.family": "serif", "axes.linewidth": 0.8,
                     "xtick.direction": "in", "ytick.direction": "in"})
KCOL = {1: "#0072B2", 2: "#D55E00", 3: "#009E73", 4: "#CC79A7", 5: "#E69F00",
        6: "#56B4E9", 8: "#882255", 10: "#999933", 12: "#AA4499"}


# ===================== embedded result data (single-file unity) =====================
# All stored outputs of the runs (cheap/*.json: energies, gaps, bond correlators, fidelities, d_k, trace-norm shares;
# res/*.jsonl: interior-point W1 + QKP shares and null-model runs) live in _DATA_B64 at the end of this file.
# Files on disk (same relative names) take precedence, so fresh cluster output is used when present.
_EMB = None


def embedded():
    global _EMB
    if _EMB is None:
        import zlib, base64
        _EMB = json.loads(zlib.decompress(base64.b64decode("".join(_DATA_B64))).decode())
    return _EMB


def read_text(path):
    """Text of `path` from disk if it exists, else from the embedded data (None if neither)."""
    if os.path.exists(path):
        return open(path).read()
    return embedded().get(path.replace("\\", "/"))


def read_lines(path):
    t = read_text(path)
    return [l for l in t.splitlines() if l.strip()] if t else []


def load_jsonl(p):
    rows = [json.loads(l) for l in read_lines(p)]
    rows = {r["i"]: r for r in rows}  # de-duplicate
    return [rows[k] for k in sorted(rows)]


def cheap(name):
    t = read_text(f"cheap/{name}.json")
    return json.loads(t) if t else None


# ---------- 1. W1 check (SDP) + state-determined norms --------------------
def fig_w1():
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    ax = axs[0]
    for J, mk, ls in (("0", "o", "-"), ("05", "s", "--")):
        rows = load_jsonl(f"res/heis24_J{J}.jsonl")
        if rows:
            ax.plot([r["mid"] for r in rows], [r["W1"] for r in rows], mk + ls, ms=3.5,
                    mfc="none" if J == "05" else None, label=f"$J_2={0.5 if J=='05' else 0}$")
    ax.set_xscale("log"); ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$W_1$")
    ax.axvline(1, color="crimson", ls=":", lw=0.8); ax.legend(frameon=False)
    ax.set_title(r"$2\times4$ Heisenberg (independent SDP)")
    ax = axs[1]
    rows = load_jsonl("res/hub22.jsonl")
    if rows:
        ax.plot([r["mid"] for r in rows], [r["W1"] for r in rows], "o-", ms=3.5)
    ax.set_xlabel(r"$U/t$"); ax.set_ylabel(r"$W_1$"); ax.set_title(r"$2\times2$ Hubbard (independent SDP)")
    fig.tight_layout(); fig.savefig("figs/check_W1.pdf"); plt.close(fig)


# ---------- 2. d_k for all lattices (state-determined) ----------------------
def fig_dk():
    names = [("heis24", r"$2\times4$ Heis."), ("heis26", r"$2\times6$ Heis."), ("heis34", r"$3\times4$ Heis."),
             ("hub22", r"$2\times2$ Hubbard"), ("hub23", r"$2\times3$ Hubbard")]
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.6))
    for ax, (nm, title) in zip(axs, names):
        if nm.startswith("heis"):
            sets = [(cheap(f"{nm}_J0.0") or cheap(f"{nm}_J0"), "-", None),
                    (cheap(f"{nm}_J0.5") or cheap(f"{nm}_J05"), "--", "none")]
        else:
            sets = [(cheap(nm), "-", None)]
        for r, ls, mfc in sets:
            if r is None:
                continue
            dk = np.array(r["dk"]); x = r["mids"]
            for k in range(1, dk.shape[1]):
                if dk[:, k].max() < 1e-3:
                    continue
                ax.plot(x, dk[:, k], ls, color=KCOL.get(k, "k"), lw=1,
                        label=f"$k={k}$" if ls == "-" else None)
        if nm.startswith("heis"):
            ax.set_xscale("log"); ax.set_xlabel(r"$\lambda$")
        else:
            ax.set_xlabel(r"$U/t$")
        ax.set_title(title); ax.legend(frameon=False, fontsize=6)
    axs[0].set_ylabel(r"$d_k$")
    fig.tight_layout(); fig.savefig("figs/check_dk_all.pdf"); plt.close(fig)


# ---------- 3. NEW: bond correlators + singlet gap -------------------------
def fig_bonds():
    names = [("heis24", r"$2\times4$"), ("heis26", r"$2\times6$"), ("heis34", r"$3\times4$")]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True)
    for j, (nm, title) in enumerate(names):
        for J, ls, mk in (("0.0", "-", "o"), ("0.5", "--", "s")):
            r = cheap(f"{nm}_J{J}")
            if r is None:
                continue
            g = r["grid"]
            for key, col, lab in (("x", "#0072B2", "leg/horizontal"), ("y", "#D55E00", "rung/vertical"),
                                  ("d", "#009E73", "diagonal")):
                if key in r["corr"]:
                    axs[0, j].plot(g, r["corr"][key], ls, color=col, lw=1,
                                   label=f"{lab}" if J == "0.0" else None)
            axs[1, j].plot(g, np.array(r["gap_singlet"]) / (1 + np.array(g)), ls, color="k", lw=1, label=f"$J_2={float(J):g}$")
        axs[0, j].set_title(title); axs[1, j].set_xscale("log"); axs[1, j].set_xlabel(r"$\lambda$")
        for a in axs[:, j]:
            a.axvline(1, color="crimson", ls=":", lw=0.8)
    axs[0, 0].set_ylabel(r"$\langle S_i\cdot S_j\rangle$ (bond avg.)")
    axs[1, 0].set_ylabel(r"singlet gap $/(J_x+J_y)$")
    axs[0, 0].legend(frameon=False, fontsize=7, title="solid $J_2=0$, dashed $J_2=0.5$", title_fontsize=6); axs[1, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("figs/new_bonds_gap.pdf"); plt.close(fig)


# ---------- 4. q_k from the independent QKP vs d_k ------------------------
def fig_qk():
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.8))
    for ax, (f, title, logx) in zip(axs, (("res/heis24_J0.jsonl", r"$2\times4$, $J_2=0$", True),
                                          ("res/heis24_J05.jsonl", r"$2\times4$, $J_2=0.5$", True),
                                          ("res/hub22.jsonl", r"$2\times2$ Hubbard", False))):
        rows = load_jsonl(f)
        if not rows:
            continue
        x = [r["mid"] for r in rows]
        q = np.array([r["qk"] for r in rows]); d = np.array([r["dk"] for r in rows])
        for k in range(1, q.shape[1]):
            if np.abs(q[:, k]).max() < 1e-3 and d[:, k].max() < 1e-3:
                continue
            ax.plot(x, q[:, k], "o-", ms=3, color=KCOL.get(k, "k"), lw=1, label=f"$q_{k}$")
            ax.plot(x, d[:, k], ":", color=KCOL.get(k, "k"), lw=1)
        if logx:
            ax.set_xscale("log"); ax.set_xlabel(r"$\lambda$")
        else:
            ax.set_xlabel(r"$U/t$")
        ax.axhline(0, color="gray", lw=0.5); ax.set_title(title + "\n(solid: $q_k$, dotted: $d_k$)", fontsize=8)
        ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig("figs/check_qk_vs_dk.pdf"); plt.close(fig)




# ---------- 5. NEW: null models ------------------------------------------
def fig_null():
    real = {r["i"]: r for r in load_jsonl("res/heis24_J0.jsonl")}
    real.update({("05", r["i"]): r for r in load_jsonl("res/heis24_J05.jsonl")})
    rows = []
    for f, tag in (("res/null24_J0.jsonl", "0"), ("res/null24_J05.jsonl", "05")):
        rows += [(tag, json.loads(l)) for l in read_lines(f)]
    _rc_old = plt.rcParams.copy()                                   # 7 pt minimum at the printed 7 in width, vector fonts
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in"})
    groups = {}
    for tag, r in rows:
        groups.setdefault((tag, r["i"]), {})[r["kind"]] = r
    keys = sorted(groups)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.9), squeeze=False)
    ks = [2, 4, 6, 8]
    for ax, key in zip(axs.flat, keys):
        tag, i = key
        R = real[i] if tag == "0" else real[("05", i)]
        sets = [("ground-state pair", R), ("local generator", groups[key].get("local")),
                ("random direction", groups[key].get("random"))]
        w = 0.26
        for j, (lab, r) in enumerate(sets):
            if r is None:
                continue
            ax.bar(np.arange(len(ks)) + (j - 1) * w, [r["qk"][k] for k in ks], w,
                   label=f"{lab} ($W_1$={r['W1']:.3f})",
                   color=["#0072B2", "#009E73", "#D55E00"][j])
            ax.plot(np.arange(len(ks)) + (j - 1) * w, [r["dk"][k] for k in ks], "k_", ms=7, mew=1.2)
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"$k={k}$" for k in ks])
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(rf"$2\times4$, $J_2={0.5 if tag=='05' else 0}$, $\lambda={R['mid']:.2f}$", fontsize=7.5)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * 1.55)
        ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    for a_ in axs[:, 0]:
        a_.set_ylabel(r"$q_k$ (bars), $d_k$ (ticks)")
    fig.tight_layout(); fig.savefig("figs/new_null_model.pdf"); plt.close(fig)
    plt.rcParams.update(_rc_old)


# ===================== selftest / CLI =====================



def cmd_selftest(argv=()):
    """Merged test_lib.py / test_w1.py / test_direct.py."""
    rng = np.random.default_rng(0)
    I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1])
    def P(x, z, nq):
        ops = []
        for q in range(nq):
            b = ((x >> q) & 1, (z >> q) & 1)
            ops.append({(0, 0): I, (1, 0): X, (0, 1): Z, (1, 1): Y}[b])
        return functools.reduce(np.kron, ops[::-1])
    nq = 3; M = rng.normal(size=(8, 8)); M = M + M.T
    T = pauli_coeffs_dense(M)
    print("pauli transform max err", max(abs(np.trace(P(x, z, nq) @ M).real - T[x, z]) for x in range(8) for z in range(8)))
    v1, v2 = rng.normal(size=8), rng.normal(size=8)
    print("vector form err", abs(pauli_coeffs_vectors([v1, v2], [1, -0.5]) - pauli_coeffs_dense(np.outer(v1, v1) - 0.5 * np.outer(v2, v2))).max())
    h = Hubbard(2, 2)
    print("Hubbard 2x2 dim", len(h.states), "E(U=0)", h.ground_state(0.0)["E"], "E(U=4)", h.ground_state(4.0)["E"])
    def cop(q, nq):
        ops = [Z] * q + [np.array([[0, 1], [0, 0]])] + [I] * (nq - q - 1)
        return functools.reduce(np.kron, ops[::-1])
    nq = 8; c = [cop(q, nq) for q in range(nq)]; Hf = np.zeros((256, 256))
    for (i, j) in h.bonds:
        for s_ in (0, 1):
            a, b = 2 * i + s_, 2 * j + s_
            Hf += -1 * (c[a].T @ c[b] + c[b].T @ c[a])
    U = 4.0
    for i in range(4):
        nu = c[2 * i].T @ c[2 * i]; nd = c[2 * i + 1].T @ c[2 * i + 1]
        Hf += U * (nu - 0.5 * np.eye(256)) @ (nd - 0.5 * np.eye(256))
    st = h.states
    print("Hubbard sector H mismatch", abs(Hf[np.ix_(st, st)] - (h.T + np.diag(U * h.Udiag))).max())
    m = Heisenberg(2, 3); g = m.ground_state(0.7, 0.5)
    def S(i, a, n):
        ops = [I] * n; ops[i] = a / 2; return functools.reduce(np.kron, ops[::-1])
    n = 6; Hd = np.zeros((64, 64), complex)
    for k, lam in (("x", 1), ("y", 0.7), ("d", 0.5)):
        for (i, j) in m.bonds[k]:
            Hd += lam * sum(S(i, a, n) @ S(j, a, n) for a in (X, Y, Z))
    E = np.linalg.eigvalsh(Hd)
    print("Heis 2x3: sector E", g["E"], "dense E0", E[0], "gap_singlet", g["gap_singlet"])
    K = locality_fermion(4)
    print("hop k (expect 2):", K[(1 << 0) | (1 << 4), 0b1110], " n0 (1):", K[0, 1], " n0 n3 (2):", K[0, 1 | (1 << 6)], " identity (0):", K[0, 0])
    pc = lambda s: popcount(s)
    def basis(n, v): e = np.zeros(1 << n); e[v] = 1; return e
    for a, b, exp in [(0, 1, 1), (0, 0b1111, 4), (0b0101, 0b0110, 2), (0b0011, 0b1100, 4)]:
        pa, pb = basis(4, a), basis(4, b)
        w, A, info = solve_w1_direct(np.outer(pb, pb) - np.outer(pa, pa), 4, 1, pc)
        print(f"Hamming {a:04b}/{b:04b}: W1={w:.6f} (expected {exp})", info["status"])
    m = Heisenberg(2, 2); g1, g2 = m.ground_state(0.5, 0), m.ground_state(2.0, 0)
    d = np.outer(g2["psi"], g2["psi"]) - np.outer(g1["psi"], g1["psi"])
    w, A, info = solve_w1_direct(d, 4, 1, pc); print("2x2 direct", w, "(cvxpy reference 1.1123724357)")
    try:
        w0, A0, _ = solve_w1_cvxpy(d, 4, 1, pc); print("2x2 cvxpy", w0, "Lipschitz const of A:", lipschitz_const(A0, 4, 1))
    except ImportError:
        print("cvxpy not installed: skipped reference solver")
    perms = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    w2, A2, _ = solve_w1_direct(d, 4, 1, pc, site_perms=perms); print("2x2 with lattice symmetry", w2)

def cmd_figs(argv=()):
    os.makedirs("figs", exist_ok=True)
    for f in (fig_w1, fig_dk, fig_bonds, fig_qk, fig_null):
        try:
            f()
        except Exception as e:
            print(f.__name__, "failed:", e)
    print(sorted(glob.glob("figs/*")))

def cmd_data(argv=()):
    """Write the embedded result files out (cheap/*.json, res/*.jsonl) so the figs / external tools can use them."""
    root = argv[0] if argv else "."
    for k, t in sorted(embedded().items()):
        p = os.path.join(root, k)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(t)
        print("wrote", p, len(t), "bytes")


def cmd_check(argv=()):
    """Consistency checks on the embedded data (no SDP): normalisations, Parseval, fidelity relation, duality gaps."""
    E = embedded()
    for k in sorted(E):
        if k.startswith("cheap/"):
            r = json.loads(E[k]); dk = np.array(r["dk"])
            f = np.array(r["fidelity"])
            print(f"{k:24s} pts={len(f):2d}  sum d_k-1 max={abs(dk.sum(1) - 1).max():.1e}  "
                  f"|normF-exact| max={np.abs(np.array(r['normF']) - np.array(r['normF_exact'])).max():.1e}  "
                  f"|q_k(tr)-sum-1| max={abs(np.array(r['qk_tr']).sum(1) - 1).max():.1e}")
    for k in sorted(E):
        if k.startswith("res/"):
            rows = [json.loads(l) for l in E[k].splitlines() if l.strip()]
            gap = max(abs(r["W1"] - r["dual"]) for r in rows)
            qs = max(abs(sum(r["qk"]) - 1) for r in rows)
            print(f"{k:24s} rows={len(rows):2d}  max|primal-dual|={gap:.1e}  max|sum q_k - 1|={qs:.1e}")


# ===================== null2: seeded null draws, near-optimal bounds, Excel + vector figures =====================
# Points of the matched 2x4 comparison: (J2, pair index i, label)  [pair i = (lambda_i, lambda_{i+1})]
NULL_POINTS = [(0.0, 4), (0.0, 12), (0.0, 25), (0.5, 23)]
KIND_CODE = {"random": 1, "local": 2}


def project_k(T_drho, K, nq, kk=2):
    """Matrix M = Pi_k Drho  (projection of Drho onto Pauli strings of support exactly kk), from the Pauli coefficients."""
    n = 1 << nq
    x = np.arange(n)[:, None]; z = np.arange(n)[None, :]
    ny = popcount(x & z)
    phase = np.where(ny % 4 == 0, 1.0, np.where(ny % 4 == 2, -1.0, 0.0))
    Tm = np.where(K == kk, T_drho, 0.0) * phase
    Fm = _wht_rows(Tm.astype(np.float64)) / n          # Fm[x,k] = M[k,k^x]
    M = np.zeros((n, n)); k = np.arange(n)
    for xx in range(n):
        M[k, k ^ xx] = Fm[xx]
    return M


def make_null_state(a, F, kind, rng, Us, pidx, bondops, st):
    if kind == "random":
        eta = symmetrise(Us @ rng.normal(size=Us.shape[1]), a, pidx)
    else:
        V = sum(rng.normal() * op for op in bondops)
        eta = symmetrise(V @ a, a, pidx)
    eta = eta - (eta @ a) * a
    eta /= np.linalg.norm(eta)
    return F * a + np.sqrt(1 - F * F) * eta


class _Lat:
    """Heisenberg R x C lattice + everything needed to analyse a pair of Sz=0 states."""
    def __init__(self, R, C):
        self.R, self.C = R, C
        self.m = Heisenberg(R, C); self.N = self.m.N; self.st = self.m.states
        self.perms = lattice_perms(R, C)
        self.pidx = [perm_matrix_on_states(self.st, p) for p in self.perms]
        ev, U = np.linalg.eigh(self.m.S2)
        self.Us = U[:, np.abs(ev) < 1e-8]
        self.K = locality_spin(self.N)
        self.bondops = [heis_sector_matrix(self.N, [(bb, 1.0)], self.st)
                        for v in self.m.bonds.values() for bb in v]
        self.full = (1 << self.N) - 1

    def embed(self, v):
        o = np.zeros(1 << self.N); o[self.st] = v; return o

    def setup(self, p1, p2):
        N = self.N
        drho = np.outer(p2, p2) - np.outer(p1, p1)
        pr = invariant_perms(drho, self.perms, N, 1)
        img = np.arange(1 << N) ^ self.full
        fl = (lambda s: s ^ self.full) if np.allclose(drho[np.ix_(img, img)], drho) else None
        return drho, pr, fl

    def analyse(self, p1, p2, tol=1e-9):
        """W1 + QKP shares q_k, d_k for the pair (full-space vectors)."""
        N = self.N
        drho, pr, fl = self.setup(p1, p2)
        t = time.time()
        w, A, info = solve_w1_direct(drho, N, 1, popcount, site_perms=pr, onsite_map=fl, tol=tol)
        Tr = pauli_coeffs_vectors([p2, p1], [1.0, -1.0])
        TA = pauli_coeffs_dense(A)
        qk, _ = shares(TA, Tr, self.K, N, signed=True)
        dk, _ = shares(Tr, None, self.K, N)
        return dict(W1=w, primal=info["primal"], dual=info["dual"], status=info["status"], nperms=len(pr),
                    flip=fl is not None, time=time.time() - t, qk=qk.tolist(), dk=dk.tolist()), (drho, pr, fl, Tr)

    def q2_bound(self, p1, p2, w1_ref, eps, sense, ctx=None, tol=1e-9):
        """Extreme two-body share over near-optimal observables.  sense=+1: lowest q2, -1: highest q2."""
        N = self.N
        drho, pr, fl, Tr = ctx if ctx is not None else (*self.setup(p1, p2), pauli_coeffs_vectors([p2, p1], [1.0, -1.0]))
        M = project_k(Tr, self.K, N, 2)                     # = Pi_2 drho,  Tr[A M] = 2^-N sum_{k=2} T_A T_drho = N_2(A)
        t = time.time()
        w, A, info = solve_w1_direct(drho, N, 1, popcount, site_perms=pr, onsite_map=fl, tol=tol,
                                     near_opt=dict(M=M, sense=sense, w1_ref=w1_ref, eps=eps))
        n2 = info["n2"]
        # independent re-evaluation of N_2 from the Pauli expansion of the returned A
        TA = pauli_coeffs_dense(A)
        n2_pauli = float(np.sum((TA * Tr)[self.K == 2]) / (1 << N))
        return dict(q2=n2 / w1_ref, n2=n2, n2_pauli=n2_pauli, W1_of_A=w, status=info["status"],
                    obj=info["obj"], time=time.time() - t, iters=info["iters"])


def cmd_null2(argv):
    """null2 out_dir nrep base_seed [J2:i ...]   (default points: the four of the paper)
    For each point: ground-state pair + nrep seeded realisations of each null type ("random", "local") at equal fidelity.
    Writes out_dir/null2_draws.jsonl and out_dir/states/*.npz (the vectors of every draw)."""
    out, nrep, seed0 = argv[0], int(argv[1]), int(argv[2])
    pts = [(float(a.split(":")[0]), int(a.split(":")[1])) for a in argv[3:]] or NULL_POINTS
    os.makedirs(os.path.join(out, "states"), exist_ok=True)
    L = _Lat(2, 4)
    fn = os.path.join(out, "null2_draws.jsonl")
    done = set()
    if os.path.exists(fn):
        for l in open(fn):
            r = json.loads(l); done.add((r["J2"], r["i"], r["kind"], r["rep"]))
    for (J2, i) in pts:
        g1, g2 = L.m.ground_state(LAM[i], J2), L.m.ground_state(LAM[i + 1], J2)
        a, b = g1["psi"][L.st], g2["psi"][L.st]
        if a @ b < 0:
            b = -b
        F = abs(a @ b)
        jobs = [("gs", 0)] + [(k, r) for r in range(nrep) for k in ("random", "local")]
        for kind, rep in jobs:
            if (J2, i, kind, rep) in done:
                continue
            if kind == "gs":
                sd = None; b2 = b
            else:
                sd = [seed0, int(round(J2 * 10)), i, KIND_CODE[kind], rep]
                b2 = make_null_state(a, F, kind, np.random.default_rng(sd), L.Us, L.pidx, L.bondops, L.st)
            p1, p2 = L.embed(a), L.embed(b2)
            rec, _ = L.analyse(p1, p2)
            rec.update(kind=kind, rep=rep, J2=J2, i=i, mid=float(np.sqrt(LAM[i] * LAM[i + 1])),
                       F=float(abs(a @ b2)), F_target=float(F), seed=sd)
            np.savez_compressed(os.path.join(out, "states", f"J{J2}_i{i}_{kind}_{rep}.npz"), a=a, b=b2)
            with open(fn, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec[k] for k in ("J2", "i", "kind", "rep", "F", "W1", "status", "time")}), flush=True)


def cmd_nearopt(argv):
    """nearopt out_dir J2 i eps1 [eps2 ...]  -- near-optimal two-body-share bounds at one pair index (default 0.5 23).
    GS pair: lowest q2; every saved null draw (states from null2): highest q2.  q2 = N_2(A) / W1(pair)."""
    out, J2, i = argv[0], float(argv[1]), int(argv[2])
    epss = [float(e) for e in argv[3:]] or [1e-6, 1e-3]
    L = _Lat(2, 4)
    rows = [json.loads(l) for l in open(os.path.join(out, "null2_draws.jsonl"))]
    rows = [r for r in rows if r["J2"] == J2 and r["i"] == i]
    fn = os.path.join(out, "nearopt.jsonl")
    have = set()
    if os.path.exists(fn):
        for l in open(fn):
            q = json.loads(l); have.add((q["J2"], q["i"], q["kind"], q["rep"], q["eps"]))
    for r in sorted(rows, key=lambda r: (r["kind"] != "gs", r["kind"], r["rep"])):
        z = np.load(os.path.join(out, "states", f"J{J2}_i{i}_{r['kind']}_{r['rep']}.npz"))
        p1, p2 = L.embed(z["a"]), L.embed(z["b"])
        drho, pr, fl = L.setup(p1, p2)
        Tr = pauli_coeffs_vectors([p2, p1], [1.0, -1.0]); ctx = (drho, pr, fl, Tr)
        for eps in epss:
            if (J2, i, r["kind"], r["rep"], eps) in have:
                continue
            sense = +1 if r["kind"] == "gs" else -1            # GS: minimise q2 ; controls: maximise q2
            res = L.q2_bound(p1, p2, r["W1"], eps, sense, ctx=ctx)
            rec = dict(J2=J2, i=i, kind=r["kind"], rep=r["rep"], eps=eps, bound="lower" if sense > 0 else "upper",
                       W1_ref=r["W1"], W1_primal=r["primal"], W1_dual=r["dual"], q2_solver=r["qk"][2], **res)
            with open(fn, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec[k] for k in ("kind", "rep", "eps", "bound", "q2", "q2_solver", "status", "time")}), flush=True)


def _load_null2(out):
    return [json.loads(l) for l in open(os.path.join(out, "null2_draws.jsonl"))]


def fig_null2(out, figdir):
    """Fig. 6: bars = mean q_k over the realisations of each null type, whiskers = min..max; GS pair single value."""
    _rc_old = plt.rcParams.copy()                                   # 7 pt minimum at the printed 7 in width, vector fonts
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in"})
    rows = _load_null2(out)
    pts = sorted({(r["J2"], r["i"]) for r in rows}, key=lambda t: (t[0], t[1]))
    ks = [2, 4, 6, 8]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.9), squeeze=False)
    cols = ["#0072B2", "#009E73", "#D55E00"]
    labs = [("gs", "ground-state pair"), ("local", "local generator"), ("random", "random direction")]
    w = 0.26
    for ax, (J2, i) in zip(axs.flat, pts):
        sub = [r for r in rows if r["J2"] == J2 and r["i"] == i]
        for j, (kind, lab) in enumerate(labs):
            rr = [r for r in sub if r["kind"] == kind]
            if not rr:
                continue
            q = np.array([[r["qk"][k] for k in ks] for r in rr]); d = np.array([[r["dk"][k] for k in ks] for r in rr])
            x = np.arange(len(ks)) + (j - 1) * w
            mean = q.mean(0)
            ax.bar(x, mean, w, color=cols[j], label=f"{lab} (n={len(rr)})")
            if len(rr) > 1:
                ax.errorbar(x, mean, yerr=[mean - q.min(0), q.max(0) - mean], fmt="none", ecolor="k", elinewidth=0.8, capsize=1.5)
            ax.plot(x, d.mean(0), "k_", ms=7, mew=1.2)
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"$k={k}$" for k in ks])
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(rf"$2\times4$, $J_2={J2:g}$, $\lambda={sub[0]['mid']:.2f}$", fontsize=7.5)
        lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, 0), hi * 1.55)
        ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    for a_ in axs[:, 0]:
        a_.set_ylabel(r"$q_k$ (bars), $d_k$ (ticks)")
    fig.tight_layout(); os.makedirs(figdir, exist_ok=True)
    fig.savefig(os.path.join(figdir, "new_null_model.pdf")); plt.close(fig)
    plt.rcParams.update(_rc_old)


def fig_nearopt(out, figdir):
    """Interval plot: q2 range compatible with a near-optimal observable (GS: lower bound .. solver q2; controls: solver q2 .. upper bound)."""
    rows = _load_null2(out); no = [json.loads(l) for l in open(os.path.join(out, "nearopt.jsonl"))]
    epss = sorted({r["eps"] for r in no})
    fig, axs = plt.subplots(1, len(epss), figsize=(3.4 * len(epss), 2.6), squeeze=False, sharey=True)
    for ax, eps in zip(axs[0], epss):
        sub = [r for r in no if r["eps"] == eps]
        for yi, r in enumerate(sorted(sub, key=lambda r: (r["kind"] != "gs", r["kind"], r["rep"]))):
            c = {"gs": "#0072B2", "local": "#009E73", "random": "#D55E00"}[r["kind"]]
            lo, hi = sorted([r["q2_solver"], r["q2"]])
            ax.plot([lo, hi], [yi, yi], "-", color=c, lw=3, solid_capstyle="butt")
            ax.plot([r["q2_solver"]], [yi], "k|", ms=6)
            ax.text(1.0, yi, f"{r['kind']}{'' if r['kind']=='gs' else r['rep']}", fontsize=5, va="center", ha="left")
        ax.set_xlabel(r"two-body share $q_2$"); ax.set_title(rf"near-optimal, $\epsilon={eps:g}$", fontsize=8)
        ax.set_yticks([]); ax.set_xlim(0, 1.15)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "new_nearopt_q2.pdf")); plt.close(fig)


def cmd_xlsx(argv):
    """xlsx out_dir xlsx_path -- collect null2_draws.jsonl + nearopt.jsonl into one Excel workbook."""
    import pandas as pd
    out, path = argv[0], argv[1]
    rows = _load_null2(out)
    tab = pd.DataFrame([dict(J2=r["J2"], pair_i=r["i"], lam_mid=r["mid"], type=r["kind"], realisation=r["rep"],
                             seed=str(r["seed"]), fidelity=r["F"], W1_primal=r["primal"], W1_dual=r["dual"],
                             gap=abs(r["primal"] - r["dual"]), status=r["status"],
                             **{f"q{k}": r["qk"][k] for k in (1, 2, 3, 4, 5, 6, 7, 8)},
                             **{f"d{k}": r["dk"][k] for k in (1, 2, 3, 4, 5, 6, 7, 8)}) for r in rows])
    summ = []
    for (J2, i), g in tab.groupby(["J2", "pair_i"]):
        gs = g[g.type == "gs"].iloc[0]
        for kind in ("local", "random"):
            h = g[g.type == kind]
            summ.append(dict(J2=J2, pair_i=i, lam_mid=gs.lam_mid, type=kind, n=len(h), q2_GS=gs.q2,
                             q2_min=h.q2.min(), q2_mean=h.q2.mean(), q2_max=h.q2.max(),
                             q4_GS=gs.q4, q4_mean=h.q4.mean(), q2q4_GS=gs.q2 + gs.q4, q2q4_max=(h.q2 + h.q4).max(),
                             margin_pp=100 * (gs.q2 - h.q2.max())))
    summ = pd.DataFrame(summ)
    sheets = {"null_draws": tab, "null_summary": summ}
    nf = os.path.join(out, "nearopt.jsonl")
    if os.path.exists(nf):
        no = pd.DataFrame([json.loads(l) for l in open(nf)])
        sheets["nearopt_all"] = no
    with pd.ExcelWriter(path) as xw:
        for k, v in sheets.items():
            v.to_excel(xw, sheet_name=k, index=False)




def cmd_report(argv):
    """report out_dir [J2 i] -- near-optimal table: CSV + LaTeX + printed verdict (default point 0.5 23)."""
    import pandas as pd
    out = argv[0]
    J2, i = (float(argv[1]), int(argv[2])) if len(argv) > 2 else (0.5, 23)
    no = pd.DataFrame([json.loads(l) for l in open(os.path.join(out, "nearopt.jsonl"))])
    no = no[(no.J2 == J2) & (no.i == i)].drop_duplicates(["kind", "rep", "eps"], keep="last")
    no["gap_W1"] = (no.W1_primal - no.W1_dual).abs()
    no["acc_n2"] = (no.n2 - no.n2_pauli).abs() / no.W1_ref          # LP objective vs Pauli re-evaluation of returned A
    no["feas"] = 1 - no.W1_of_A / no.W1_ref                          # how much of W1 the extremal A gives up (<= eps + solver error)
    no["label"] = [("GS pair" if k == "gs" else f"{k} {r + 1}") for k, r in zip(no.kind, no.rep)]
    res = []
    for eps, g in no.groupby("eps"):
        gs = g[g.kind == "gs"].iloc[0]
        ctr = g[g.kind != "gs"]
        rnd = ctr[ctr.kind == "random"]; loc = ctr[ctr.kind == "local"]
        unc = float(max(g.acc_n2.max(), g.gap_W1.max() / g.W1_ref.min(), 0.0) + g.feas.abs().max() * 0 )
        res.append(dict(eps=eps, GS_lower=gs.q2, GS_solver=gs.q2_solver, max_upper_random=rnd.q2.max(), max_upper_local=loc.q2.max(),
                        max_upper_all=ctr.q2.max(), margin_random_pp=100 * (gs.q2 - rnd.q2.max()), margin_local_pp=100 * (gs.q2 - loc.q2.max()),
                        margin_all_pp=100 * (gs.q2 - ctr.q2.max()), numerical_uncertainty_pp=100 * unc))
    res = pd.DataFrame(res)
    no.to_csv(os.path.join(out, "nearopt_table_full.csv"), index=False); res.to_csv(os.path.join(out, "nearopt_margin.csv"), index=False)
    print(no[["label", "eps", "bound", "q2_solver", "q2", "W1_ref", "gap_W1", "acc_n2", "feas", "status"]].to_string(index=False))
    print(res.to_string(index=False))
    # LaTeX table: rows = pairs, columns = solver q2 and extreme q2 for each eps
    epss = sorted(no.eps.unique())
    L = [r"\begin{tabular}{l l c " + "c " * len(epss) + "c}", r"\hline",
         r"pair & bound & $q_2$ (solver) & " + " & ".join(rf"$q_2^{{\mathrm{{ext}}}}$ ($\epsilon={e:g}$)".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + ("}" if "times10^{-" in f"{e:g}".replace("e-", "times10^{-") else "") for e in epss) + r" & $|W_1^{\rm pr}-W_1^{\rm du}|$ \\", r"\hline"]
    for lab, g in no.groupby("label", sort=False):
        g = g.set_index("eps")
        L.append(f"{lab} & {g.bound.iloc[0]} & {g.q2_solver.iloc[0]:.4f} & " + " & ".join(f"{g.q2[e]:.4f}" for e in epss) + f" & {g.gap_W1.iloc[0]:.1e} \\\\")
    L += [r"\hline", r"\end{tabular}"]
    open(os.path.join(out, "nearopt_table.tex"), "w").write("\n".join(L) + "\n")

CMDS = {"cheap": cmd_cheap, "w1": cmd_w1, "null": cmd_null, "figs": cmd_figs, "selftest": cmd_selftest,
        "data": cmd_data, "check": cmd_check, "null2": cmd_null2, "nearopt": cmd_nearopt, "xlsx": cmd_xlsx, "report": cmd_report}


# ===================== embedded data (zlib+base64 of a {relative path: file text} dict) =====================
_DATA_B64 = (
    "eNrsvUuvLdlynfdfbvvc8nw/1DXshprukgRBizRFiw+ZpAAJgv67xzdirpW5HrtMuGUY90qsU5Vn77Uyc84ZjxEjRvz3P/yH//g3"
    "f/Wf/6f/+F/+91J++z//5Z/+8Q//7g///c//8A//9Nd/8/d//od/9+d/0N/8+R9+/fkf/jf9V9Gf//P5898X/cs//pe//3v9+9/+"
    "89/9tf7rz9Jv/Vf+Len/+q+iP4v+rPqz6s+mP5v+7Pqz68+hP4f+nPpz6s+lP5f+3Ppz8znpt/QX+ux/+Lu//pf47MmHF/4x+fjC"
    "PyZfUPjH5CsK/5h8SeEfk68p/GPyRYV/TL6q8I/JlxX+MTvf9L/wNX9sv+W29hqz5DnmnuOXLtWWVpsjz9JWbZ1Lfew0ek0lj9Lb"
    "8rVVViszlzbbyGv++mP/LeemC2vNVGvPmUuttFbWTklfk3rj0uxtlFT7ymnXtX79cfyWU5lt8XX6m1m51MYYWde3Pr/mxqXFR605"
    "U9GXdt2EnrK2nMboeay8V+HS0Iekqu/a+qStX9TLbq2nOvtubayVuaQvGnvtXapuYfqn1lqlFN1826MOvYr9Wy1J37D70oPukrk0"
    "+0qprpzXqv5FrV3h8UrTtaxX0n1t+OXVsUfq+jxd02bZW7c/px52695Yh7/9q/8cC55ynTV3PU7KaS69Kl1rc+1R6uhdb16vkmu7"
    "lp3y7jvpmVbPuqZv1V3pUt55Nf0017YWQeuSZ8pjTn9e0a+2UbdWTJ/iXy1Dr70UvbuuL9W3cU33W/RzeVRdaHya/n2uVNLqVe+h"
    "+sdqTWPpNfbV9IL09b62s56kZj1f0Y9zScuXUqtlzlVyyXFpjJK1w/LQT6fqa5m1nyVprXTT8Q1Tn16XnlOvfbbma0U305t2qX50"
    "+lLRpwweZLXUR/H97rSyVnyzW9L0Jf23tu8uc2wtlb8gtaKXogfni3NjRf6Pv5M1+Lt//W+xLPqArRvq2lKTr/3FJVZeu7Npd4zV"
    "49JMO0/dqs5HPpd22yX1rM3Xzy/urEdvWx9U88xxqSwdGR5IZ3DGpaYd1oZ2u15jOZd0fLaecfdUVlzSgnG5N+3q81lDW3/qHGvj"
    "tRGXtPw6u/qaWR+fpaNWdYqWzsy5+z11//oCrWi8P13SgWJNmv65zmctTo1Wmn+eX9SHTO1wvdZ1bl7HSa+9Ylh2jUvaii3tpmXa"
    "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"
    "Ax3nQz18UgeGCucWvtik5ku82aS66+pzrjap47nXXyapB+jS9GaSKvbZ9zeTVE9ex+TVJVVH+N0kdV3PRXN1Se3Bxfhmk3rAnv/k"
    "k1pb74tRahm9f/VJzTH61Sc1FtpffFLnvOsvPqmtbV9tUtnbTW82qWHW/+STWlakX4xSl7OOevFJTcvnzSd1Oj2kL0apTsv2ZpQ6"
    "05R9M0pF7RnfjFLpo7wbpTL7/ckoNYTUr0apjp7aARejVAf+u1GqG7gWwcUoNVT4n4xSA6L+6pOqYXtaDz99UtUfhtP99OWTynx9"
    "XN58Uqc9pIWvPqlbDtg3n9ReaBzOXfbwSe2LA+Jymn7/n7/8+OXv/uFPf/tv/+Uf/vTnv7T5D3/Tf+63//2Xf/2XX/7rL//vd7/8"
    "87/+8U//1E+J3/3iv//dL/34+B/9/239n/+t/3Pu//ybqf9L/63+r3//73/+43mkmN/rf8rVuqXHQ9g3ls+n1XXDqV9TFDujD/l7"
    "eBPuvtONVtSBHNYo0JatbpygiCr1lla/QbJaFnkbtHW/MLFJMqaMji535HTMn1sF17rWmEtTbXtS3OmCt/Q/W63SVSE18CzPkFva"
    "fbSlhcEUYKpGPocWHWj2S+UOnLevJgw2PJ2u40oJmxRuKkt7B0gfkITuU/kxKw1DI7VQ//Nsk+dEMAEwW+ow5rsZyLeG6JQ128Tn"
    "NO3dmVuClFn9FitAtWRKYAC81Jcp8P5artL9rIv1GGAXj/s+1GcUK3pUPZzrelbicw9BfgGgy+IVU7CZdtVs7OWAuyOnhKZH564Y"
    "fkc6p8QQBv3ceOJho3OmUOA81W8MzCJR95GWAZGlI+ubAUTkWw+AQXUGBm1NpdW2k/9B4KwVf+8h08xjdH/WBM/imUiqAmvQo1Zu"
    "39ShmUjG0tYOQaIH45pUtiVmijNsWvtq6pBSnfGyD9EW+zGaYllgcnYr4McI700MmmCVokUfmlG2d0sIzDB6A52urZOuCyH/xEQ8"
    "FOwUSabIjfKKYBYR780DVbsPrPKjFpkgUYjvL3HeghOktNDPubYSR9vDatXq0nubJPduM7KFU8TxDiyWy3+EB//85z/+5bGJVeXr"
    "RpEc1UmZXsoUoxU97DpT+w5EQd3wq9fKn3owDspr4UcUIDusH5CzWA/+QA0yYzaN2BVtaK9An5ke1NyOjn/G0N4K9ixwPzOdui+I"
    "/ebYHFXNsot3kDOlPXWMWNWP4gds8G0oHkLuJMx9fjv9HZx3SH9Xs+6CTLUfxkt2O6qWzhq5CD2vCsqlqGJVgIXcx+n9B+rVZ2HO"
    "eT9FH3DIpQ1fEkwpFt6siNKDlXE/FRJCEJrTEvAcNCX67TbMOXNiGx8HCvqE8cKJ4/kSv7+8EQJE2cdWeEuCyN7eT225fkZq0Rat"
    "Zw14biKnAc+SbbwnBFg4Yk/HKVnVDyFrCLg1ctiqujwJvWHwpLBl9NLtDDfkGs3VKTqABLjkYwHBgUkBjGx1w0nxeauGE7TSbUpr"
    "XU2CjJI0tP+PMrcyihYcfYs1TBT9lNVZTMuG6gQ1AWUB+C7NTo1/cN3gRHhdPyGqQS+tDA5Z3cQvGMvClahOr5fejxCi2rGUH7Hk"
    "SOVuIBil94TaPsnwcUz1bH6MARnOHN80oaLDQdBc/iQ8M30/JiQwchfI76pgPybmATq7EeqAtf0x9bNlVLQN3wFK/0frMNiR1iRs"
    "vR7aj9ZPCGeNwg4JjE5hWLFEuROO8e0+4n7+323hX9kj70CZUGsDdnyG+u9Fxl0uu5xDc+ika8QkziGB77DE0DwjPNlc5dGnqRFB"
    "Kt+759/Guh9ZJyuLnUOIlmrvLtG1huxDgFQkgCNDzFV6rMrCvZ8pGSmU9Qo5OdWfii0SiZioqGUIjD6h06oflaEjzD7NBgAHQwfy"
    "HKKs3lSffUMBULcwiHtsnCEUisgs9OurvxCUTPFllXQHVGtD/XE4VS1V6TSkoctPVQ9uMhG8N5UFtxBbKPAbm+XPjgzpSnfE+DVO"
    "3WAohD0nbMs+FK8pOPKUynylNQV8wHIsFzbzv4JccLEFF8+L/PHrZgONUf7R3vKwG+U8IY56z5x53WNYvUfbEIioT2Jf+Z4gFnB8"
    "T/ov9jstVi3MPvqnmB53Gn46QvDitfixXn5bglxqhL860PHXvh2cWxXEY/b1t9v3gzK12zFYyX4A/Dr1U2iLjmd/LsvRGCQz6aO+"
    "njbI6T5EFRiwXYN/our1o8OofpMXThRCJbX9E1pvdGlljWRybHHLjD7fzKNyjoZCn9t+PvJ8guhg79y/+9KxgnvMqrkZoD73ud0j"
    "LAqnpPnpaTcSktgdsalUv/j1IIwDXIhtJQbsk7brjIG7cejeDU2546GfW/pvxua8FjibKoaYyI1qhdjACSgB7xMEAEMaa8Tm7EmT"
    "bf33f/tvdTfDkACis25UWnL266oGSCQvTiBtsRTrUAmjRqIIMauiqkFkCF2Tz3Y/DaokhxIdMTWt+2GutHGsvq3Oa0uitwbd0i+x"
    "OSoZ+UUq4zOlGG7XuWfXqCLr55EvzmOBv6HBu55l94ZS4uybedK4nOt60xroa5Oe6JL4AQ9b6zYNoi3Jl+Jvz3XHtAin5N9CWbTi"
    "BadzSDq7aIn1ZyThRu7LEE5JKldwBrn++S3DixM46f8ns0OjBok7/cu16mq4CpOmk2A4WZhCxoTbi+dFeydjq24dvsuW0lI+wWKP"
    "zSPjsSPPoXdlF4Sb2OppeaenLDnXm+yB6ahN0mNK/nyZn/7V+2kCw6ynk7+Va44UzpKkPxPb9x1cCWzAnpe0BHoZ+7457nlepRV5"
    "RKIGlS1DVHz6fRaD6zz9mm/CKkTcmbKjyCWw+14VQiPKkE4dRRwMl8RkFs6gVTnjs9VPzdFUWveIBpxDGvORyMTGyCdWbV5/81C3"
    "NWSiwlcKZa+GpgjmIScC52YI9pW6QMs2zhCEne+TxsxcQ4e4NWS6fgVmiOMLmPUWf9sMQavCFfTHGKb6xVUjIRcUklgNkVhqscVr"
    "9QyyMg2m9Th/JKhFt4SC/2NH/+Evf/6Xv/+nP6UaR3Eh/BLHpOwxuF1uIZGQDiU0JhLoarQFVo9SvhK8Y/Q+dRujUzAhX+yh2xyJ"
    "eitPgBOFh5enpkF3RER5CIntbBgPEYYmY7bGy5GCiYbOAnK5ljNyuo5RG1oUPgz1P6kTQkhCVGuIB/QWdIbSogclkjHi5QkTturH"
    "b2zf1Nyg88KfgbHDPoyS0Rj88pgU2W2wprcZbn16uuDufIPXGnIqCTkFgvk9gYWpc4aV4ov6stpgD5umc0obahkPl0UbPN9HgC3k"
    "2ALuCgR4jmWf1z7nYgffOcpxIHISk78FRXNgLNt4e14iSMOuOZ0eWpANaDz6ewF0jmF2a6SR1DpCuJc4CoR0YGJE3zdlZc6j/jgU"
    "6rCUHixaftk+JUItzD/BBVVZAjiZ1B2GVqdOfX4oZgD+sZAKWrN08KKsMKQaulL4CF9krQWuHjrG85RIUj+xN2YJ4oQMiWaXOPOq"
    "W8eNuAVlkexjnEsmAh+O7YMK4V5DeqCRSdn4+ASUhRgyxXHtpOYvIqg5dDwo1QyNYVfK81UA0qn1zRTXzGQmFaDVy9LHO7YaSVPE"
    "klMGzUhfzzBGGslHfZtIpi4QfcLGdPiDe+UOqmNSrXWyGkow/lCPmWzqv/vXf6f/2Ato/5E4POc3XzHngeJDD6hqbK28zInzGBLN"
    "g/uJE88xLwbCHRL18auNjZFsZnP+1BhqBL+NvnMef84K99diuVVjMVZT8CZjup1j0hXblw/kY6xnkHFIhe0/P0IqgmGHgridj7fE"
    "eQtXSEJaY3CN89m16Ol7xlg1LZFBJ15VYxo1OCzQ6Ev9rooXmpsIknRaxuaoPKCCUwHMmN6clJsNoCpWxpIrjfFJk2gaI//T9+YR"
    "lk3Lz0nydtCNfu+m3WDMEZSw05W51isCOtrMnduLaUsGZxZ7AgllA/G+jD3qPwRqKWzlmyiyI2rMtGiVzjJIy0+NKhJIU/5gi8+d"
    "Fsocu8+MtdgaqmI5hjMEsrRQ/AtLJH+O1kBg2iOD161+EJ12jNDs4AA6anCNyGnAz2YyX1ptJgqN6fLVV5lAsOKPLbgeWg2GlwXj"
    "PkUrK2PkEHoR1L07yn0yaOehrIEZLoJzY/Q8ICSiCzLX8wzAyWG+qs3U7NBNnJcUPQU8tYrJ7Wm5UJgSI001mLhVM1+2vtUYUQnV"
    "/lF2udbYGGksW0p5t34wmdoQ10JAm/qLPCLJb0gSrKkapEY6hnDueDh/fQ2zYKwL8thr0KFGGA7seH38ui8ehWbQssrN/+95Jjjh"
    "C1qYWrei7q9pHCyR8dSzhJPba9Rkg96bSyu/RmGnvOON0+C0LDW6OSE1a/rPLXkQBfkgLMQesOc1GFPq5H4KUOfgBmoSy6gFxz1v"
    "a+BfQUlI0J/CXo2CC2Lz6sTU3KIhjLKCkLWGpR5UnSDS3SE11ckBBaxIJdLe9NczqC0q2Q7NZjuf3vsiDARSTnYqczu4R4TX0W+o"
    "NQmJgIkrdN2WcwlATOUQjbXRXu9wi8VpoEMsSWvxUg/T6VUQlIjW0g+MJuo5hC732k2HhMk9NECr1j6mUE+hAnGdkHP2MWrTHmVX"
    "IWQdAuIX5L0AzJlxGtxjlZLGvp54jpW4kVI67TvtGLKb4C5FXKqm6dHVmQRYAMylZIHQWqfX0SLCOCbsq590M3qJLe7HNQQQ7Gjd"
    "ow+QMRJK0CeK9vWLcVHo1WXPMqxjHaSkaYVCsqi1NrF2zgAoGOG+vfbMjAau/MaDtb+kGlsTHcQJK1SWDG7hfIgNaFSdg3ARQXsO"
    "z8sSx8+1Id3BuqgxZy4dCafN43kg3PROxHXjeQMcS4Ha9qBG1nMQFqZwoWvbHr/NpqekWVmTnIOEIspWZj2PPoOG6IJhUzz+5hGB"
    "mXBql/ExJvuPs5vA7jE4J3ZvaePPjopHOw0hEcSKrYpj8Gx7Y1foQjgV97malipjMJECuPhH5fCYubAFA6rJVcAXmzGC2ns8Rwr4"
    "oix/DNE84I324+zlzaLEsLH3AkHAJx8xwFg80DkIAiXN0i3jBVNNWFYvsGtCjnr0hk2dBaODWx+DkECSgysW+a612nmHnukRJArw"
    "QHWED/+b3hEP4HQCxhRh1wgSLYVMKqU+CLs5ENz081ZaSqEVOtELdRNo81h+GFvqJIpNKbgD5dvr6Q5gc6B40MBcTv5smiBzDD3b"
    "UaI6Kk4DS7AgSdNsAGhD6XSELKnLj8GKYmPNRB8z/2jpiee2vTzF0x7scR088Bbk1tkyXFKDhthvew1FgIYTyeg2rrFCJ7kZ1LDz"
    "oXAJ0s9YP6cBORILcwdpjxZMyHeCjcGNhaeprzXbK14YSkD1UFbwyDFiAM68mhGVJS0iLNzk52PEDVBUXaRTXvcYY8jAj1VX57Rp"
    "HGJTDkQ5bYHfk2WNVYteCnXhCmmCuW2KlECG6G+ybZJJVPtfFbXvGFmeJkU1YOXnaa4sEXNt1buVy61DQJtPyD3g0CFwHMbSyIDw"
    "wabSua/niBGiGnb4GFuN6V1NcGiIJhkJp3WOdBLZ8oyB0MEIR/llrZ9rWK34qbKz5ff/2Q+A//Xn3oD/81//b50DadKxfFioFgeq"
    "lSGQ08OaDMzOCICLUtZUXzFDJIZ7oL0VIsWQbjK2rN7mOaRuo9BLp+gcouMB+yQzP4fcHUGRTOPjp8QCCVqGxxCRQ8wWsknnyKig"
    "B5Wx7OeTRp1GKSA5RobWUDk1AJfx/IpzGGjsJ9b1fIZ+HrAD6pX0LVuMmnVaWMQR5qH+ln5z85KAk5YaCu4yQJ55r1/k9oxmTvR+"
    "q4cP9KAEoI/zzys3afH6n3Nki9uRrlw1/AgysOzQLep3ajt/CmqzQfo//rr8WElUdXB/fKBMU4NiqD7mUQ7sWEFAgedPBcobKrSS"
    "SL6PAtScGtnjE3dVu7USvMfQEVbEGg/zmkDsorQp6IPUkJAnhonLfL6x6O6C5wzVcfV6JLpjDtnHQkJ91exg+jI/XrW6IW32eVwe"
    "6wEu/4ho4PxcNVsAUNNjTkP5gaamhfRYlFRkGJAv1R7OOp3Eck0r9TFkyWDRze1YHmte+5QoxDg/h5CaBOXHY3FBBAAHcDR97KiJ"
    "trsifq6hDDlMykLjsX3k2quQdJwfD6//LhZVUX6icB+XuGAa4g8lmSdlAX2Cj0uthWJ5DW6V0c0CIeDBDNJwT3JTX/4EKI644uo+"
    "QOcnkpFmcpSWtrH4lLnv3ehw+Ycttz6wb3vktOHhpqpbhwrowGrutrE2CawB/MZBJjkSqXXfLzH9C+lN+Fr3fSSX+GaD7xbIDsCn"
    "MWfI1TgXFnCOg97DnqIQYLLOolr1OLE/dMFHWwy7gaTH8+oZgshHmaSAXohSqSAYmP23bSfI7KBf7vpwqS2FsHOh7FRa1q3gQGAa"
    "pEeVS5TscuBHYhgeTj11DqxwjN2bQ8gld4YF0qcI+UUbJyOgWkD2qi6FDxrU5BWpxBlboV0TgyJM2hT4P8bifLgRg0NSXSqOOWIB"
    "DP2DgVDIB+oWQcxbDIVpwpheS+xYRyfzqUgXIXx3ay6kAZhBdyairg9sdzxDecgltBoKUqcSBpcppmztxGYtvnk4FCq0hak7qrWK"
    "+qN9WSsGaGSpEiSHvHNtpS53tFToClPH+AFEl0/nvBZSZAwUWPw0xGejcLv91iFCkexJ6lZbAKLN9ixl79pB2noHKVIAmLGwK4GL"
    "HNGt1usb2wOjuy6pvhB8HE+gHbEbXI8s2Np/tJ2C+9MuXNoJZ/XXSSwkOjh3qiYsAVLxklc5P3G3z3geCYGUVN8t/d46QX97bjgn"
    "UYQM2vn19Fz7+1pxCU5w4STv6tEchbCp8JmmzCW5pk6ADFCTqz0XodzIAdZLSGtqEG/A8S5nQA+V2L90XO1OmLXGsKYNjlpd/wAa"
    "8W7cwwU6X0Lb0y5NM/oEKpOdPoIiIYc6bOf25gcABzFjL60F7NnXEE3WwC3z2GkqJakc0kS2M0Ku3kCq2bucYNnIC8wJr5dcpWAS"
    "e6kT6GlsFR2qr2zRcLV2EldqixOy8P3WiucWQlrLEeXM8QzwHXwwbxPl9AIEUWhe4syFLlFRbxDhhVQfjwpwl9zm0bU6Q8hU2XTA"
    "ztB2SCDtKoYhqdB28DgaR8qkdebsLh2oeOleQRDh2Tdtm1DrareGGIG2QC/gqMP4RIVr7oytWsBcWxDH5Cf4V4+UKj1Os+TFFWlh"
    "Chl4TnW2Fa5aDrRFT2SOo1y9fHFY7Poi5ljnBEhhBGWmyMKd6wkLsJV29Dif5wTtRNeoltC5Tqa0i5p0HrTnXPXWDraCO8TdX6t+"
    "3aMEo5fbd+i5P5Q36PVEwrFW+IiT45pTS24no+QwLXOB5JZ2Qvm3FCYiSQcnWsfEGsL2VnfWeUys0SyZUxQpUFZMjEAPXYPoDkvy"
    "+H+MHVQJ3ezQSnqD41Y6LayP8JljXyAJfqnOkppckHxVqvv1R2wDn+hIi7i9JAgZDvVsiLi87HBOi6aazAJgJ9GTOQtlhdiTOt4p"
    "bI9XuYJ8AOZNT+bnkOTASl+ikgS6hbfnaMd7nJ4+U9Iq1Qya+mtsTxURRJhhh7SX3cTm/LVO012MnDVMI1Ej6Gk6kg8De7xpiGxH"
    "3TBcPJVFyjFcowflDiPgZhH3Dd/DZsLel4kBu8Ux9Ql7q85oP3Qo6i6pU15mBoRGuXFTB87MSIRHyjxtn16+I8Dz+ndHuJ7RA17T"
    "m4Y4XcIFuMyMIFEXQCqeB6DLB4mvKdle/NktlI6qDUrvSzOHoJsTVp9/eNhNV8JK5KI/wkv0xdSQ+UzJcVe5DDs+IHr6uO0lVZ2p"
    "GdLo3UV1gclG941qi3h73C4zw45OPKPfukeoDF1Dvcq6nS4TM5Hece3I7SJ8Rb0N6D7yDpd56dsb10JTrdSRxJT6wFpJ62VWOMnk"
    "egFVLjEHwIYt2mPUlksMlD0HCFtgNLTKrntJ7UGFDWdwjYfrFHVhXamTmvpYMYNmMNj+uh6nBF5qYHhy43rR+pY9cjOAGWkR/qna"
    "TQoS/ep7eSvM0bsmG6gbQHt4w1VwUjg01pd+s6hFF4GAJH0S8rSYhUR+VKifmiP+/6ax5qHadppaJh6JZBJ57HaqoUSNdQrzhkHX"
    "elkvGoesioXI4bACPGObb1bxywJVqkQ5CZZVYyxeO9HRFT+xbHrp5QMtrTxyXctp8Q8hU9pvhJavy2VZAg0YpW4A3mZvDCIdzW3c"
    "X+tFFwYWCAYrjeNGLFxnifDfPL720SzRjyQE8HppT0WBAt1TBHKcehYH7eNdKEXrLDrHD6Ey0EOoa25HVP4pxmXTkjFlFveSuZAM"
    "YoHocyix9nM6agx8H1q0By9LZqexaSe4Osh89QtXKDLixozXFeNsIVe2qVR2GB3ctyPOZpou60UXzHV7KKn9CHpzZQQnXRifNsxm"
    "Zd3jGTxHfvlU5NLEC1Nmn07tqQZaSgReH/GqmL+GcrFlL+8tuhHRxoyOkprXlxkJbI+AEezkkmZl3L4Wedm6fJkSGHsiMHFKco4z"
    "5WRwIoO4TsmRA18Mc6xxTcM3SidoW47rJooxc5kXh5g9AtE411MMvMwJDoXORllO4PHnuyzJCdtJwl/YCKNgI1dE++11rmyZEGAl"
    "MUFkoleM6qbxXobTj/O2lwbx/tXhIWu2XBoQieRJihX9nBOnoTapHV7+6iuNWc1/1e/LpPQ9BjvMLYbG0066klKvBOG4nivAkXbg"
    "Htk9UKeGcjTHLuwyJccct3mr/PTK7eccsRAFXyCuh3TOGFH2oLiizfFaKNrhsOEAQqvXD+HLEcFuuGj8Rf4fvDtag9HxoHUC3kXe"
    "4Sl92CLbi8TTo4R+FEZtFOdc+CYaeLrv5gpCfVqnnCgd9Kpmgdq5ac88Je8WuDn0LsSRPQJliltie1Fme4oqOGl1q2ByyJJWzKKV"
    "xb8aOmiO23mClgMKSjKslB13zeekyFoj0kwUeI85OJYK8hiqwnqZE7JVc4q6fdNQKNMo5pcA7Dwsl1mZY6De95jg1A3uRsSnRBoc"
    "LpPCP8G5p6eIeO5xdGLMzDytr1npr6gH6vQve0GVug75M0LcR6mtLq9pyR45IkCwnTL5x3a6dSL45OSrWG6LiIh6IBbDdVYUY+Ek"
    "BrB9eH0wu7Sy1tgpXaYljB717z5njclTkqsWBPN0vKQqKem72VO4nuJM2MoCZBmiEv/ysZlDctE56jFWK3QYZqvexxQ93dcOgt1E"
    "zgFoc/rEK0a1L9LHl+Wit3fgWquElq9yLDQ0BreYIzw08iGelOp5APQD5nKuLJFjj53DEp1F5jqx+d3CwnrFK245rDfasPNezkNj"
    "DrHJVng+F4GpHYBgTWfMAS6y3dUQHPXD9pqVMZqRof+MtPQj4duSTW5Pn7uAgfFy9ug2RTcu1FssP8275TInoI9SCZW4mCpPv0V8"
    "Jk6eCORzZJt3V5L6Bo1w6gmXpSJNhooYorR/6sSlmG1WxuWSDk3VHFodhKdtinxUISB86KO9ZkXhTgAzw7oLzJRuWlLC4SIJSp0z"
    "SnH+C1jdQwlCogfRDPj4mpbI4i6pgMPng//360kmFCfVyxbag8fr+1uOMMdOAZ6qr98hNOvIkcsvtihmbQGdt5f0Ocii74QKCvqY"
    "9MKBqOjpi+yv/dOiMDUBD9CwS8iNtmeR0Zt4mhGPUZLay5gwRqpAoIqwZnlJyvCaFmV+l6BVOMXmYIbMERY7TfeXn0KKQlq9JzZP"
    "ByR45DVuHS9Dhf5hR2pFSqR1rhxxcpqCNskGzgZST2fq4dReLpLmLFhT8aby74VHSaZZ/qYhzq+XS8jlS6WIxMoYXViQNi88sq7r"
    "5cRd9ESxnnR/l2A7BcX8Rdk4PG1vGu0C5owUKNwRiUL0tcA2w+ibXzNDdIo+jd6N2T5Ud8irKaxsz0vLZeqdEp4mIZFcKIxSNihQ"
    "bdM8n7lQCiYxKmYMNFyXjJuFCEYLMyRnPAs8eTYp0vVlv5Fdq9kchY6yG1EP0JnijnGZGDljRHRlinuEScmOYhEmwr6smEKQg/cj"
    "/UVtNJoeHFLdfa+dNMQLW65vP9d0c4oDRCSu+bKjMs1ppugU1yWtCrGhttERschLuBmzRxuYaOYU/ufLXCHNWvpoa0ymfR5rjDHG"
    "87p017kRb/edxkQ5a+agE8u6JkCNtl/MOBpTtYiOOU+n30JcRwRwqT9nMY5M3iTaSL8Z6eWF8+hBcdOeeuDAWYFSutRGU0h6Mjc0"
    "UuQzOQE01MhwH7lkasUMupBpEZHOPDIrB7SSauN8xB35MifqMnto1TwcUicomLdKfC8CXOdkDJYgdzW4DL18/Y2JdAHk3GtOKD7A"
    "CxNtD+EvhaWhBBn2/eVj06Ktunlc/Ay3EeRnINsoc+NrUqCDKPWPe0qWPaJDCAsaNYYUr1kJENddrmeRtTJHNUw7TDZ6uu1tfXgu"
    "R6sBj+bLCUPdua/3w4/MqexQ1hlAbN0m80vvT9Gbv2epN/aHi55QCFcKr9c4lwW0wgRX3FOeVGZB97SnnssroqOgTx6xUITx99yL"
    "iaKmCv1/MbKJeTBzyNMsi7RFfJZzIg7760I69hRaQ3las1rERdFm0Co5ykeBwjWvH3UeMoCXxBnWGAoSNFAJNpTwJSLQk9t+W19i"
    "oqDpsZeE5F3JVCERg62O+q9PhU19CImw5mgxcSbLxfeii6E49wpelvBd5TESxQinMkvddDL0TF/HbtKUESN7B6V0Rawxik4N6iKQ"
    "TMl+S6tPVFIeJWYQ8BEmvZYLX2barEuZeSJpvJSbcQbY39H2GkqMW5eAXACZWpbqL785SI0pfejgGNffIjzRWsLEtj6dqtSp98Lg"
    "ROyzIP17pUBzVFSe06KmlDezjq3UWOFKgWuRly+zEnrrEmNrbXYnebI2oGypxjNZ6EH9pl14OPCm0srvL1sCumTHcAeqWJ9koSIN"
    "KaJVbfFiOUeKU72G2G6MfhQyAE2hmmzf57xscQSZSVoS4MgqoHDmW0Rb/xVZUTsAJD6rHjNmMOEw2KI1AcdzYo5EMGIFN7ktvwu9"
    "t1BQx1e0u6LCR2lUZLbKyhWzonYQT8vn5lS8hfxVmEG2Kb9pOjlkXHYkmqcDEhsaXsPlDHW1tNF9jZJCYI5qEBqiwUsMpYM3PjRN"
    "QN8cDrvWhbOFhOVaFp+xCDwPXbdV75a0/DCV4uhYOO6YY2wv/wDCukPAiOAxUdSHZ5MqlJzVc1IiP+ZwhEeLrYILByU/JJOne8AE"
    "zhp0ZjDeSYrYJUkfo9oSfdUUC4U8rQW/Dq/2EvzbolPjkIJCLZ7GpOZOtqX//WO86BRDNyyJX9WDc8FRwhzmQj2uT5l8Chk9Lclu"
    "gWyyqmiMI7Xi3yzPyGWMmykGpXrjHstDYuSUo8coiD2nJa5+ZefX5zcqlpTLtiOGI/tF6ZuW8ULhZldXzEqJJgYJmDzaelrwoU/E"
    "uBXh8erXvo5xpJ614IicpU+Ekg6SzCb6pTtLVCCNf7ydvmajiCt/AZtq7t2LKDyqNeAoyQ4217RSpsghCPZes6InN6YdoaQS/hbl"
    "84WUCuj+swi1gROCmR1RlFUo1UqOU4l8f7q4Knh1e7Wf1tNCbNfnF+36wTY/7GzWiJOuW1x5XqXt+Khwy1jiXrpFdNG23KSAoBMv"
    "ub850WwcOnqMcUQkdkhSRBSa38ZL6Zv2kLLTqKYSP2J2qdwLEJoqYTwNBCJus3NsKUmDeCRghai4tVcRb3MzUJrpM0loKaboQs4g"
    "iX21l9q30tBKOUQDv8S+iQEo6m1xHqlolo7jGP3CoNWHi1Z+BLVC7gjN1M4YynxLRECv4imWn4L/khJfUAiqy4tD1dMlx3+J5W/4"
    "7zv5q/T2OSWXyzoxmba+LCQAzMj0wH72qzY1/52JvIRTF/KZQpE1mUSPAXOFxObkkwHgraCiP9eLxVWu6Ionp7dCajEzw7S1DpI4"
    "g00B2oEf7xCXlxWDbbwHq6wgHNcyGoZjxP0Vk18rJoV5yuMk/ovaJg8DPWmBqL5WjJ9RyIcV3uh2xof0iM7plrr7Y8FEXV3Tll+T"
    "I59WvqI/YlO/lp7FKH3OlQtWMqjEQ7YWkBXCHzXN54pp8YXXl4LQrLq/Jg8Vz1i/x3ggW2k+wpdKu3X6MjM9/trjZsngPg1Pt5Ad"
    "M9Bonl6ConOLJRnJMTW9HAfq7ArKNInnlz94k9wMAWcMuILR9yHZN5D+PJOAc2rCSZ9BhQQLieo0u+bUDve2X/aSBgEcHEnO2DqZ"
    "+gHP6YjX62MnISlVExd2uoK6SMRAY8b7LVuJ8ccWQSay8cPLApdXV3BpRxyupxTAtnS0ovMfe+nLGbMyWmgxNJvS2ZvLsQX7LF3H"
    "17yMJC0mMTsRTQEgr+h0IOyz15LRKYjGOr37VOqw2Ag9Cq2P19Hb9OSWWMJAzFiFlCAm73mJW+FrYqijk9/RsDn7rWh/vDhg2qfz"
    "Stopd3gnLIHG6WUirSHp+O7ng6RqP60TIjkiqqziS+E60hER6InkQ6pdf4tU7kjKAkT15VirMk7rxR6Hexkx3GXLcn443KfQqoq9"
    "R4YsXsIWpc6iJ9j0Xdf12cqnvxHN7YVZUulaQZT0V9hXIbDVS2lV9xEDjudP/45ndgQTvtGKiDrCWX3homyJkfZZl8utRIwBoU0i"
    "QAK28WhWHU4JyrX0WjHgYwQnKdjtgVUkm90jCuuCfZ0x1EQjeBOvdDUOMJNYHI+nHPXjjIkAryt8wuxfNaHozLiu8KFelzUppSNp"
    "Z48hE+zIo0kYhir6XC8xc0+Quj5l4neUn/g8QYmt56yQstrjy+T+f+kzx7idCZLS/8TK1K5bEupTi2JOM79WDCq0RuxgVw2lcc1n"
    "o4yFYkNZbwy5P/kkzZ41Tnsx4IpJnwPttWCo4pAFkj6lj+bSiUQHQPBTwncLriD0A4XiNfpj/fKMYTakw0v4u58YQ2wCXSmVGomB"
    "e5a+R3luPR5uWVM0mRCqBWD7ZVZm9fItLsT9ZohsNSSa8iVac3ueBCn+p4KCxiAhtjucrGRiiFus42tWKKgESayVWG4lDghErDFA"
    "jde8HNHCjo1mX8cauVpNkeYVpo6viVGGViZBGYqJ6LpH8poc5/KaQux/ITz799mjliOfegxViFht5KZmgQWj66FcH5fjhY7u7IBA"
    "x+k3Yx5LsW8N52MeL/rWAZRH0LcvkHTosF7H2BecGuEPDxeC6T2jLxaRljvoErEM9tZXS4FW3iLzg5OPH1OMLjiA7XW4CDHQSYgB"
    "pJ4XgOVky8Q/47mHqDc6tW3gqTzExCywLPbpsp8GSDSydBdEI69g3ZQc0FLRQNZOtoTnVNeFOcqC23OlxKlh919iaEd/K7hm+FGB"
    "+PFcKJHnkvRMaaQwtLAvtPKWcNJfytYW2BEQ8pYuuHpfI7JS3TGLeimzTwQx31WVP9m2Y5pcFp7BZZWsMQrvn94nYS8zAWhguh4B"
    "+45P30ZJVaQUD/nKZVJIP/biilcY8WLwFnXJkRR2Sk3rZVaqAjHEcjStQO4MmtP6O+vyEiOHAZ2Ii2gETvEbg3Mc46OchtNzXnRX"
    "TQX84Epk34SQCxwkeMfzAMIq0slNmMknY6E2Ierjo4Nyc9k+HFDHohFhFZsYggpaTtVMPScmHBXQYKCR5Xic2CYmxOj+akVTfeLg"
    "oWSK/C95Gg6PNZB6njiOtjLZwbQW7J4YxIIWpxhQvLmdMqQj7JCklF1qLnfmSmsSwaWmhTQynlgUPNXN3GoyLRWqeXutFm1Hnwzc"
    "f1TUwnxgy5bKmbA8DhWqN25hNMpcQkM0DeKLM1T8H2gizBgpMWfH9mzwmpXUUjCCw4sbI63hkJ0hYVkKXGaFTv8I9ai/ktREK2qm"
    "0C8eTQn+nBX6OriJLTogidXblLxujEToa1rEACLPcOAS5IbhqRInmLrOiwAlVmob8nXfBRGspn24Bcz+mhlZXFM8k8S1VBgmvZty"
    "BytblcS5oisLfkrsOG2XmemzPaWKi0DgxshBJsghp1V+Nc+ZAdHt5xBxnaTdTA+JpNoiY9zsz5nRmpBOJ1QaBSPU/Clv2LtV+quZ"
    "0dGWuavAxp8qiqWIJ+F6H9eJwfqIutNaRp+kKdjMEneYLisG0B5COj5NSYuiG7cf6Wy5Yk6QWLCG8ZFGiJsu50sLfyPyM+VnKj5T"
    "bBa2btty3UXQ8GW81Fp1MZTDdP76K3y6SozaN0t09YPomXReHQE0v9V/l9ecUMmHXt44l6svzMxfsJciwbBcJoVn2YDz20qRZgud"
    "k8w/rbaxvWZlAglRTLE2yzorUg+KZNSEhuOE/wQkQVArGcPTMMa0zGSoFIuxd1ZHRvTCejRBcL/QRsvj1I1JHvAxcFeqzdTWN+oQ"
    "APF+dq6JCaBhDAm1h6LCFvDTONyrY6f6O9fUoOKhqoFED1ZBWd5NOqTOkuePRqInNu3ccauNgixDrhUl7nh8PPI6g89wD/dYREWz"
    "TghzOnhuZ5gbIdsVjYBY4HadGGYlEatWk4nK5RRiUMy291SlnxNDxeMI24tDwBTGA0OuwEUCkD3nBfV6iYVpT1sK8gtawRbVWhgu"
    "87KHjQoMwTUBtGilHTOH/F8ByTktuqDMrifmwFR1Z8QMgh1qcsOxvibGyUl+w/m5lMOy4G+PcN8YFPuJdT+qUrelBvxEbJoZmF1/"
    "ekgvXERHxzHHW+z5lsvMxMhhUmmhYRJ03BRsPhu4NNPOiRljZURTqR/L6lyrZECcvNfxVrPi1gCYIvlUTTftk1bePq08Tds5K8V/"
    "lvP23+D06A4OySV333NSvLlAcKmRnQXM6LIRJ6FFURWxIyhAGIPoMq8FI3lOCjVBGACiJZGzcrix6wDMkc6en5egrgzRnLvE/XpM"
    "wrqSu8kW85vXtEg4CXToQuevbhpG5ECOaP8tj+87un+sV2SBIwWauBZW/kmEfb9Mjd4XHj355ESAvLsBk6DKpvMHVXatYOAmAN4l"
    "By+21hwyJq7CfjqtjUEbietSBvyyXBRNvGxJZkwDtfOpxoCrrc+b0sS00NitGjltIM5hEEsKtVKeE4MaQv9LNg1KdQT1M4bHdqIw"
    "zgUjXA01LppwxGJduQhcCdfW56wA2ArMRqJLzYJpURbo+5KNwNFeCyY2mNVA3uITRQAbWkszYN9OI9kjdSNZHbUJuLX2OLwzL9kz"
    "ACGQfvEKI+MNJDQLd64LJnJ1siFlpcDnsW3Qe5t61vx4Y9NaxbgtdIy1JayjYqeljcM0vtbLvMdXFdo2vAxlOKlF+iDHZVrIPAW2"
    "MkbIllQkBThQRjK4r9XCn2wJlpbkR+XRxBN0dXsmvZ5zEpXXJWkEzMx1SlQfkbpdbvE2Hpb4kWwSoy3VieecTDF4bTEAK5WxCHFi"
    "TuyxjX1NCip5DIhIsQbjCmyB5IVWuIzra1bouJCpc1BmDQxseHZoC6zCy7Sgc5DZG6oVOk3pRFrB2revWREOOjS1lY5qpgXyRaiG"
    "Y+h+pgAaqW7WWM21dgldlrg3cKOgOpB7d4tVnQDLg11iF9iVuNorYZYcNHE0im9lWP+M6ITPeDsLucApprPwfaBMpNL29Rm9AKQ4"
    "yGYuZmEMCRe4CZNjfd5DY2YaADdKhj8ilBzyKfHOcp87nSeYL/YJ2OOYs6Wey+kQIATNfR3PFjvVPp001LpBvWO6HizEgSEXgOKP"
    "VGcArCXCihH79WDp16hsv0RVU+iOsXbgjMAR4+tkCdtfIce3dmP1DxpiVKX1uF7uIgGtw8Y3T8GKbovUGM3uuMyLzZeaDWk0UccU"
    "lhrL4xixvE6W+LXzCkLli0HU//nHP/z1309aWsGDwvz1fx+HDGMOlCmyRnAXH3lpLSbQEi++HAEDfuCl7UVLYx09pcfxiZaWjvOw"
    "hLS6MYTYyuPuIy2NhOISEBnt4m9YaUGnkZbUBd0/sNKq5q2iazGSbFun43R0HBALGCjloJnbB1baVGiW5Heuj35KT9s9K23PDeKa"
    "4AA0EYM+vnCvXqy05SjUcPrFKrMBuN6y0o5aE2vcj5bwMcdpu2WlleznTl4phXDglw+ktBNAtufY5t2Clrq9SGm4+hx7wFo/kNLO"
    "ADVemcnap2X5wEmbtuKkEV9uYcG+rC6/ctKmQPXQqW34LWz8/Z6Udjw4ae4zt+6X9XLhpEUg84AsJ1nCCWS/56RZLrTHXd50uEk9"
    "BiVTnDQtD3TjIPrH/QMnTeYR5SwkYUfQuH5DSYsnbQS/23LO9Q0nbc7nY80zoJXQHc8JfOOkbbGYY9XqjmzpaN1z0mQicKW9QABI"
    "g2S6fsNJ69aocz5fy0Ax9UFJ414AXKs4+nAdvqGkDRWwbSlM6dKM9Xk3rDSGypIvSC1Cai0Kx/e0tOmEKZACgSTVJF3vaWlzOtRE"
    "ptZIMGzbPSktMW+/B/h5UH48qoN6Q0k74e/xM/fVxM3Tg5Dm1y0tUMhh+0RIE/GC6YishbyV7d/x0aY57UMq5zuBy2PeP/HRdDOI"
    "6KSToIn94iXe8NFiZgJfHcX2e0LaET6a1hAkQnC3t3y0gnj8yi7W4blHfjKp3ElJm+P/FHnJ1j5Q0ljaIaVJpVvMH+eX/eMXThq8"
    "7oKHO4fvjYExt3tGWjLvkoTxbgdqX+2ekhaXyAPgiHHEdEV4fGWkBQuui4TznIbL+oGSVlDDUQQJCTJG9P3JSbMeCNY69OZ9/sBK"
    "G8OuJaUQKxvny358YKXF9YaFGE2TqP7ec9LSn0NjivXfuA5fmIsvRlpfACJAleVJjajvk3ZPSUsXYiECLyIcApm956Rtax0rOPCD"
    "ZUa5bBgeXNc1fHzuQ2vsVT/Q0oqUtqd6ouI6HB9IaXOAGKWqCdkRMvY9L22RXAB9RcYLM3U/PvDSphDTBmXpwcMf2y0v7UjPJ4ol"
    "yxa0wXDc09Lmootzp5vUcakAHPPDhhpCzJfFvtrnD6Q0jXKstD3tnTloteOeldbLi6kdCa61SUml7ve0tFa0tGhtO5GmZbtnpR1Y"
    "af2mx+2UhM7bcctK6ydAWGnCL0lsyAy3pLR+YhXLddsjDUCWAmv8QUpbQ6hl581qpn3LSkNdpXWIWxms7jestBiywpI7qMcPrLQt"
    "rDRuo3quWGTtnpVWCBrJFg8ZJJp9/EBKSwW9Vz9c/+rIbboQJL7S0tI2ihpoY9e5bcW1Oo+KHhWtLS5p0759YqWNEQIY4WhsxJ0/"
    "9/yBl1YRvaQaPUKV6XiyE9+Yaauob1xLZGhxul/JnVdmWtYrBTm6bG0sr6VvyGnsGpGL4oy3fkdOw/sAVtaUIt26nYAXqf0WbN62"
    "TB+oaXMB+HQ3bI0tBfkP1LTo8pOjIfgca+dxXG+paQxWRWgaE6Jkyu7zPTdNnzaaaVzCoGLX6Z6aFuZP8DPNXj3yne6YaTlxocYo"
    "HcVWyNw8IlzIDVNM3WQaP1HTEqIrRPX0T1kXSWG5J6fRHe6xd/hUCo/E/T9w04IsMjl7eurwc/fMNFFcmDrUA8l8vUigX4lpAbBG"
    "4MSVHe3Ard1T085eWnQiI/QrV3ww06ABkDnoSO7HJ2LakpIqrLjrZjyW9vJ9/8pLo/6OlxYqM1lQbeIPvLSpiFIjAjoNomP6QEsb"
    "E4mo+jUOiM7J5TtWGogSsDRa/zHds9KqARDLlLwBKonLAxdFfmqOJinx8HP4hpW2O+OXRFx6dHiqy/KBl9a24qXNUaYHedqnb3lp"
    "VGagtXEa9vmelxYLMh3bwJVTEl3vaWmBt60xwO1TbWWNxwda2lFVKS/b2hZT7KFehJY2hk5iffCjHT+w0pbQMSnZ0krRNOkfO36g"
    "pSV4RRgl57epuszbPS0tbIo1JFjZi2xv+cBLW0J+VsGM6K4gqd0T0yI0MEVgCjWBFsS83lPTRlPza3872EAUTieuEycyNTodFKIc"
    "M2NAO7fstDSmg4ic5lgsrccHbtqRKjaZVmQtCorbPTUtzLR4dsWrVcK63VPTNsVJ+XRLDY6J2n5PTUvvknTyHFJUmtP31LSjNhPI"
    "KM9cRcR9OZlpmsRkqhoUxQkQuiGmpadKxw4IKzS0df3AS2treGl9iY0xGUf++MBMy3GgLtsjEjyRNi3fMtOAmrdULI/LProlpjHd"
    "4+8Fqrd+IKYVHAgSkfWnjDjxZzHT8GTgGACU5+kTMy3RCwe2mQD6VP/7gZk2IaY3Ab1CeHh2+wdqWphp/ZYWr/nJ64X0MzNNpQTW"
    "gonJ8mLVvDHTQkw7HNyjA2cIWf6OmdaWar6m9ba6+u3m/cFNE/nJN2eFkPkTNW0salrfAfFZg5wbP1DTFrXfxldgIDcTIYFvuWmw"
    "xtEhspine27aWvxYQraYUmP7QE2b07PIHmiaC/O07x+YaUEDRYR6ZhLVI8DzYIF8W8p0b6sv94mYthYxbU1rp6E5rJ94aVkDoy7M"
    "tkfJ78khe6eljaGlJTxR3gMbv6elzS0pSIg3aj4X9sobL20pWlrcSh3reDTf0NJ6Hh1Dv+gGCx/2HK3YDFMALwqUSC+fmGlzizrO"
    "RBgGD7+fkOsHalpWyxxhJ97FBDE+MNPUcYRDkkB6UcOTM/pOTUtHAVoHzGxRIltuqWmNXWijvcCoOXYJ99S0VsX//ntMMYOprB5x"
    "ZkXTS8eLPVttrFtq2umPGjz3oe7H3/ITNW0NNW2J+0KEfpcPzLToEqy5tHm2DYnA75hpWzHTUskGykTx+o6ZtgZepXg7tZe+2Vdq"
    "2kmol+SNZYcb2nBAqRwh4AQI06elfc9MS6NI3rPGAExj9gMxLby0Xf4RpwS2xe2elxY+uAYtXX7OL+NlUm6IaaToaHIOcVbdvmOm"
    "pRudLIb15j0xjcLj/+zGmiB/pG8ictYeeyhfUmGNEOI07Z+4aWth4+HzcJvY4k7rB3LaVrIXyoiJktYrgvmGm6Z7Qu1gjQ/EN9w0"
    "dQ6xt2ZNe5XzvnDTAiqnfaZXFoPQ8Z6YNpboGjxwmtTwJ0txpFe2PAxWILuPkuG4Y6YRjz4igDrGSW/ap1dq9MZMczgTHJJH83Y9"
    "Sj/wjpmWWwN+GuxBge4jMS11/5maEqC7q2n4wEwr1a8tkY8LgJ37PTFtrgRgDAc7HnUqRfOp8TJHtY/Lhhx5XD8w04IM5dCRJt6e"
    "w3j5wEybimNM9MZJjN86bB+oaVF2YPKEyELRcFq+pabFDEKUMaU9esdM25egXfHAZfI0ydoHYlpV6vDcd30tnYVlffLSELLi9gzi"
    "tXwkpi0hpqGUBmsL+bB+z0zbCocziUGX6QMzbY1MK6QLlWLNhX35jpqGNzEra8clbP3ATQtqVyzNQ015dZq+Y6d1s94t2Mil6oPz"
    "idpVL6E2KAxg0vSBntbyfsE4oZHdzW3e79lpydTn9MbsCNfUes9Nm/c0l0gDOTrX7UVKeuOmVXZEPVyJg5rYcs9Nq2WYjbTSUO/l"
    "/eu0XLlpoXmqADJUW4Pfb8f04KbZbUowZMzaR25aNHyi4qu3suS0HT+Q0+bKj/A+5tDI4QDuyWk5KUX58sY1QNLtnp2Wyiia2xxX"
    "FLjnl+rlV3ZakdP8Hs+kRZvouCentUqmm7enCbiptz6lgfrKjq99hPXHbf/ATtvTkxH/DyIeDIr5npy2VT7IozbYJIYCL6blV3ba"
    "uoSdxjT+EGPbo/fstCPxAmNk5SkI/A/ktBLSjIJnpD7ak+/2lZxWrSPCheAXgs2FsMr44JE4kSjdcV/YP3DTAt7hkAnFwhJmv+el"
    "tdQ7VTmDVbPn17bfE9PWI0AfFA7Ah0NH9JaZNhYxTfMdRmSf7mhpc6p6c8r82kscrLZbVlp/o1XYTT0ZdnaLHvf0gC6wg1MDtAlL"
    "t+WOmMYuDzEtm0KLAMhpvSemTdGyi9UNMyALez7uiWmhpR0toZOm0JOT8sZKOyyoKWtmgVOZqz/yMyutz0YQcY50eQ2e+njPSktu"
    "tLmnhTmbFtUxPQ5cpi5N3UsJc1g+0NKWLPTYlARQeFzUe95oaRUA8u1w2fAXsELviWmR4wtLm8+DHvxLovALM20KDQuSwJ7TCe5F"
    "hfWWmbYk4G0IaUPsYpQ0bqlpY6XSJDfVYOGP9nk50wB10hm1EnZ8Gu+5adSxw03jRThEiO0zN60SdB9WOIulbsg7clq4aWzrtJ/n"
    "1p74xTduWmrFSisuCxjuYbmnpo3FTQNNyL5uy3jPTdvC1nN/xf5gW4sOnyNFuT1Apb5ce+7RPlDTgEea2EtcekB5VB52w0xb4/gL"
    "NxCGRDTbpltimnRLp6kO2Vho3dPSllBcuOPukitQi1taWnR8VcEUr9XpKqH4mZU2phndywLweyLGIcqqT1ZaTPIaq3edj0+stBaR"
    "7oGHB1nleP1+YKW1k5UGHsJieZ/2af7ASpsDXwZUjzgJVM89LW1ew0uLMw81GqHad7w07tJpju3Tk+DyxksrOEcTPyr9tzlkgBO4"
    "MKH9HHYggZV2T0sTroeWhhAejJXDfL7npW1hpTUwrxh1MkO/Z6WdcTqtC3E0wtm23tPSipVmJ1oo9KBuSWnjg5Q2cp9wTWzrestJ"
    "O9oJ6Oj3K5hSjxwaMaH5rNANcywoLJp9fobo76S06o/2IwPdPKZY63pPSuvfJ5w0+1TPl2DbOt9z0iKmI8NQJDu7qfectKKkuZWY"
    "EzNluqWkRW0ROgcwSyl2PI5bRlr/q9VHc4PgVfCYqKptUdJ0VKeSE5o/MNLiYTBjtfQvWt2p/Z6RNgTS5Xzs8WMwKft43DLStmh8"
    "cuxWcdHe3dd7SloEksZsaAS1FkLULSXtCIm6H/gBQsRN8MKf/EJJm7c6WkTxel9ymyGFpAcnzV/wp3vgN08fOGkBda0kteWIQVhv"
    "95S0MRb1/dYSmwbLPBWH8IaSNq1FSYtK7hTKwHHPSJuLkKaZBq/fb/bjlo92TCcfbQlbT6Y4zbeEtC3SUVCo8EMu+3CXrmcuLnNP"
    "JkzOPSNNBTuUNAEIa7DhKHuMnxhpkdAP6UIvW3mHvVJrt5Q0BkwQv/gS4hJFk+2WkdZPvWKkTXIG9miXn7wy0kqKKIS0KeBYLIc7"
    "Pho+3KkvoAi0zoFhzcN+4aPBvFNiHL8slwsfDYfs5KMNgXote4DfN3y0MW0djc8JPSq5yXpPSAPvDyMtiQn5pfZiJX6hpC3byUjj"
    "C8bsdy+gxk+UNP1ejDS40CHKlyVZ9BMjbSq1e1q92rJEwvrDn0X2yNInF4274XTPR9uHAKR1WfTM072owOFnPlrPrkNHWzV99K2H"
    "8cnV/EpHSykNYoYyDWGtaTjuyGg9oSjkBJtXS0sH8pjvyGjY7UVGw8Eh69RzkHbHRusX7NmEbiyIWXQf8PTDg4/mas6NEzfAdktH"
    "Ez2soaMpE81IL0dxDX+mo7FQKjZaLKLbA6rzExsNpShsNO0r+ThD8f2Gjgb+3YqPRrR2kSaspcP9Ex9Nqf7kox1J/SK4csNH86UK"
    "saxIrG7a/w7XpicdbTeFYBNz6WndsdH6TxUb7RTaQWHdl3s62jw/6Ghw3MsalMB+z0crkdkeN1gIYfiuH+horfho4deENzNu94S0"
    "/eSjQcCldfFkgL7x0dY6XI54eEwMKHH1Xow0V5fYcbucF18ZacAHYaTxm6LGFU/H6ZaRNm5F3Xb1BQFF7G/d7hlpxUejwAdN0C/4"
    "6ZaOliAX4oaZNNOSZWi3dLRpLzoaCDlcmUxpveWjzWdRQVMNbDkqhjFPChZVJ2ZOVdVf+8BI26ZTeFSlMITWoWw7fmakEfUuRpqW"
    "GIH9aJvdMtLmk5G2BICjC1yA9J8ZaSlTAKr1sEWBeWJSeUtK46gbUpo/gGQ+LeNyQ0qjI91qG+GIHtFIb9vZMMdJAzdQb+yXSHt9"
    "2a+ctJispjKjLrCEV7F8IUe/SGm9aFKtfAIVeH167HeUtP4wSzhp2uNTcIAnUv9nTho7kpOVlg1OtW+9ZaXNR5HSxriR0ljYPpDS"
    "hu33T7/UP/zpP/727/5645oac7o319QWlsOba6qKyIkOermm9n859uXdNXXQiP7JNXU/Hedepqnz8u6Yygjt6Wr5cEyFgNjfDFMB"
    "yI7tJ8PU0wX0i19qWZRe7FLLM+PNLXWFlH23S0W5Ht/dUufTlPXqlsos890u9TiNJb/4pZZJ81e/1NZ+8ksdjnl990ulrPLmlwq4"
    "tb/7pfre746pfObfLFP7NJS15tUylUrfu2XqPP1smboePzmm9pLV8eaYOqh9vDumQri9O6ZqNa1vjqm83NqbY6qW2PKTZaom9Ztl"
    "ag/yzrGrY+pwLvWLY2o8v+d3y9R4Yb1bpnLOmd8tU9vysP19WqZq94778maZqi43zl8tUx2px/jmmDrHe+HdMrW/m/HdMjX2xuub"
    "ZapZH08j1ZdnKiJXr50/PVO/Hgcv59RG72l9c07NMjvn4+WcqsJeJpkX51SA2ePNOHUoGOS7cWr5Tl+NU1NHmN6MU6fg+r4ap6pP"
    "1966GKeGJf6Tb6pO27tzqozx3Th1e7zHq3NqPeHVN1Ur6N049Thd6i/GqYoH07txKurAT8apseb8apw6lJ391TiV+tVPzqk5/q7O"
    "qRgTPzmnsm1+t07tR+j85p0KYrK9G6ju5+9eDVR79rX95KC6nNaxFwfVCAO+OagKO98dVHsRan9zUGUK2N4dVPuz1J66WKguYHjv"
    "DqrMLtZ3C9WgW94sVNV4t3cL1b5Ey2r3aqFKtvLdQpW+wviThSqs1ZuDqpdQJrEXB1UI8v2rgWoc6E8T1JeDaguo+ScL1fncZhcL"
    "1T3kj+WriSo4+Vp33dVElZXW8vv//OXHL3/3D3/623/7L//wpz//pc1/+Jvht+W3//2Xf/2XX/7rL//vd7/887/+8U//1M+I3/3i"
    "v//dL/3w+B/9/239n/+t/3Pu//ybqf9L/63+r3//73/+43mgKB5c/1Mxt+feeBjhZ05nIJ7zW7NJDvg42hEFWV+prtQl3yfN2boH"
    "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"
    "klEbwuprMir7d0a9nqNR8RC9R6OCAOeHaNQ08/XO2ahoLh6yUduWMX7KRtUvdI1Gda48RKOWRTRqf4xGtWDGazhqjfWejhotf/ga"
    "j5oVlXyNR7UY6Us8Kk3nPR81e4sdv+WjTubukY+a4YDc81GLRa+f41HRZNzSURNdf76no0JcuYejwlKvt3TUit9ousWjMl+a6/OI"
    "R4VkEm/pqCQWtFs4KqHwthBP4ahsEtdu2ag8pRTv2ajwQ3O9ZaNCTwz5IRyVx5AewlHj3LCnbFQ2Yt+jUa8Hwx6Q2nTCzCvkSEhN"
    "4Er+GpAqx7SYrwGp+HBtCa57QCodG5PqW0KqIlHzNSG1qfIot4RUaLMx3CJS/Vwap4BUceD7PSEVXWW6JaQCIMdbQip3ti/3hFTh"
    "9/eEVA67a0Aqzk0W/XkOSAUgeghITdZDnANSkx2w14BURV1fA1ItqPsakKoA8Ws+qgJhr/moCsq85KPGFB7iUS2R95KPWr3dvpeA"
    "1NGVPgSkhvqQkFqLrddzQirziHtCapmB1ueE1Gxp5peM1C1y+BSSKopcuqWk4ppj++8UkzrOjZLuMakV2tc9J5Xm6xaUKtr6NScV"
    "aN7fUlLH0VZuGanmTHqNSMXubUtU3iNSAyqUW0Jqmxn154BUAqK3SPIjIJWoqvAQkMoQ8RaQimOGa3/+x1dff/Xz51/+079+/v6X"
    "kP7yT+7T//rlpx+/fPWfv/o/f/rqh5+++/xlnA0vf/qK1//01dfjn/47/yLwT/+Vf0r80z8F/nH8BfyP7/XP/NMP3383/z18DM5s"
    "L/R5HL3j1f/p54sA+ZSmTh6DUI7Hq3//+fsfvv2yegeHPe/47reH11nD4rHw+i+/fvvrb7/Yx/8fP33598/f2Rf49fsfPuuTJyJE"
    "SLTgeGCzjBd//Pvnn3/4Zf9i//Ll+7/zP379+bfP/O9/I0v2BbOZ8byZP2EHO+r68UO8fCP7ZqoHkPBSN5n2+IByoqUSiKgux736"
    "EhjBUT+g24YRbRPT8V5GsVThVHvyQB/vRd45vmBT5eSNsPoiviT9JI0Epee4VV7kgEwmjqljXC77m0FxFew2ng8+an/mC/2HfaEx"
    "uiCJilkMQ6ZEY8XvMMB4mS8RCTluGDdHD+OPayRoidiZJLH4+mXMsDVeAT4WpWv79toYHetAIpHgSb1Q7gZhOZyFPh5fn0sGxUNR"
    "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"
    "WkqegN2Ejs9//F/8GCi5"
)

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
        print(__doc__); sys.exit(1)
    CMDS[sys.argv[1]](sys.argv[2:])
