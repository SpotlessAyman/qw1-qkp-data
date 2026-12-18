"""
QKP null model on the 2x6 Heisenberg lattice (12 spins): ground-state pair vs fidelity-matched random / local-generator pairs
=========================================================================================================================
Companion of qkp_verify.py (2x4, interior point).  Same construction, same seeds convention, but every W1 / QKP is obtained with the
SU(2)-block consensus ADMM of QW1_Astar_Heisenberg_2x6.py (imported from that file, which must sit NEXT TO this script), because the
interior-point solver does not fit N = 12.

WHAT IT DOES
------------
For each point (J2, pair index i) of POINTS (default: the four points of the 2x4 comparison  J2=0: i=4,12,25 ; J2=0.5: i=23 ;
the pair is (lambda_i, lambda_i+1) on the grid  lambda = logspace(log10 0.02, log10 50, 51)):
  * the ground-state pair  |psi0(lambda_i)>, |psi0(lambda_i+1)>   (singlet vectors phi in the 132-dim multiplicity space);
  * NREP independent seeded realisations of each null type with the SAME fidelity F = |<psi0_i|psi0_i+1>|:
        |psi~> = F |psi0_i> + sqrt(1-F^2) |eta>,   |eta> orthogonal to |psi0_i>, singlet, with the SAME lattice-reflection characters
        "random": eta = random direction in that sector
        "local" : eta ~ (1-P0) V |psi0_i>,  V = sum_bonds r_ij S_i.S_j  (r_ij ~ N(0,1), all bonds), symmetrised
    seeds: numpy default_rng([SEED, round(10*J2), i, kind(1=random,2=local), rep])  -> every draw is reproducible; the vectors are saved.
  * for every pair: W1 (ADMM, lower bound after feasibility scaling), the QKP A*, the locality shares  q_k = (1/W1) sum_{|alpha|=k} c_alpha Dr_alpha
    and d_k = ||Dr_k||^2/||Dr||^2  for k = 1..12  (pair_diagnostics of the 2x6 script).
  * margin_pp = 100*(q2[GS] - max over draws q2) for each null type.
Everything runs as one task per pair over one process pool (checkpointed per task, safe to restart).

OUTPUTS  (in  <outdir>/null_2x6/ )
----------------------------------
  null_2x6_results.xlsx     sheets: draws (every pair, all q_k, d_k, W1, iterations, convergence flags, seeds), summary (per point and type:
                            min/mean/max q2, q2+q4, margin in percentage points), settings
  null_model_2x6.pdf        Fig.-6-style bar plot (VECTOR PDF): bars = mean q_k over the realisations of each null type, whiskers = min..max,
                            black ticks = d_k;   one panel per point
  null_q2_2x6.pdf           VECTOR PDF: q2 of the ground-state pair (line) and of every individual draw (markers) per point
  states/                   the saved vectors (npz) of every pair

HOW TO RUN
----------
  sbatch run_null_2x6.sbatch                       # production run, one node, all cores (see the file)
  python QKP_null_2x6.py --check                   # validation on 2x4: ADMM W1 / q2 vs the interior-point values (a few minutes)
  python QKP_null_2x6.py --merge-only              # only merge existing checkpoints -> xlsx + PDFs
  python QKP_null_2x6.py --nrep 3 --seed 2026 --points 0:4 0:12 0:25 0.5:23
Options: --lattice RxC (default 2x6), --n-workers, --tol-q / --tol-h (defaults = the 12-site values of the 2x6 script: 2e-6 / 5e-4),
--node-id / --num-nodes (or a Slurm array) to split the tasks over nodes; run --merge-only afterwards.
"""
import os, sys, json, time, pickle, hashlib, argparse
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import QW1_Astar_Heisenberg_2x6 as base          # block algebra, ground states, ADMM solver, diagnostics (from the 2x6 script)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "font.family": "serif",
                            "mathtext.fontset": "cm", "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in"})

POINTS = [(0.0, 4), (0.0, 12), (0.0, 25), (0.5, 23)]
KIND_CODE = {"random": 1, "local": 2}
LAM_ALL = np.round(np.logspace(np.log10(0.02), np.log10(50.0), 51), 12)
TOL_Q, TOL_H, RHO, MAXIT = 2e-6, 5e-4, 0.01, 60000


# ------------------------------------------------------------------ lattice reflections on the singlet multiplicity space
def reflection_perms(R, C):
    return [[(R - 1 - r if fr else r) * C + (C - 1 - c if fc else c) for r in range(R) for c in range(C)]
            for fr in (0, 1) for fc in (0, 1)]


def perm_matrix_block(F, k, p):
    """Matrix of the site permutation p (an involution) on block k (Young orthogonal form): product of its disjoint 2-cycles."""
    M = np.eye(F.m[k])
    seen = set()
    for s in range(len(p)):
        if s in seen or p[s] == s:
            continue
        assert p[p[s]] == s, "only involutions (reflections) are supported"
        M = F.perm_matrix(k, min(s, p[s]), max(s, p[s])) @ M
        seen |= {s, p[s]}
    return M


class NullFactory:
    def __init__(self, R, C):
        self.F = base.get_blocks(); self.k0 = self.F.k0; self.m0 = self.F.m[self.k0]
        self.Rs = [perm_matrix_block(self.F, self.k0, p) for p in reflection_perms(R, C)]
        bonds = base.BONDS_X + base.BONDS_Y + base.BONDS_D
        self.bondmats = [0.5 * self.F.perm_matrix(self.k0, i, j) - 0.25 * np.eye(self.m0) for (i, j) in bonds]

    def symmetrise(self, v, phi):
        out = np.zeros_like(v)
        for Rg in self.Rs:
            chi = np.sign(phi @ (Rg @ phi))
            out += chi * (Rg @ v)
        return out / len(self.Rs)

    def make(self, phi_a, Fid, kind, seed):
        rng = np.random.default_rng(seed)
        if kind == "random":
            v = rng.normal(size=self.m0)
        else:
            V = sum(rng.normal() * M for M in self.bondmats)
            v = V @ phi_a
        eta = self.symmetrise(v, phi_a)
        eta = eta - (eta @ phi_a) * phi_a
        eta /= np.linalg.norm(eta)
        return Fid * phi_a + np.sqrt(1.0 - Fid ** 2) * eta


# ------------------------------------------------------------------ one pair (runs in a worker)
def solve_task(task):
    (key, phi_a, phi_b, opts, ckpt) = task
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            return pickle.load(fh)
    base.unmask_cpu_affinity()
    F = base.get_blocks(); B = base.get_basis()
    t0 = time.time()
    Cb, c_scale = base.singlet_delta_blocks(F, phi_a, phi_b)
    res = base.solve_qw1_admm_blocks(F, Cb, c_scale, progress_every=base.PROGRESS_EVERY,
                                     progress_label=f"[{key}] ", **opts)
    psi_a, psi_b = F.singlet_state(phi_a), F.singlet_state(phi_b)
    Ta = base.signed_valid(base.pauli_tensor(np.outer(psi_a, psi_a)), B)
    Tb = base.signed_valid(base.pauli_tensor(np.outer(psi_b, psi_b)), B)
    d = base.pair_diagnostics(F, B, res["H_star"], Ta, Tb, res["qw1_value"], None)
    out = dict(key=key, W1=float(res["qw1_value"]), conv=bool(res["converged"]), n_iter=int(res["n_iter"]),
               q_rel=float(res["q_rel_change"]), h_rel=float(res["h_rel_change"]),
               fid=float(abs(phi_a @ phi_b)), qk=np.asarray(d["q_k"], float), dk=np.asarray(d["rw_k"], float),
               wk=np.asarray(d["w"], float), wall=time.time() - t0)
    with open(ckpt + ".tmp", "wb") as fh:
        pickle.dump(out, fh)
    os.replace(ckpt + ".tmp", ckpt)
    print(f"  [{key}] W1={out['W1']:.6f} q2={out['qk'][1]:.4f} iters={out['n_iter']} "
          f"[{'OK' if out['conv'] else 'CAP-HIT'}] {out['wall']:.0f}s", flush=True)
    return out


# ------------------------------------------------------------------ build tasks
def build_tasks(args, ckdir, statedir):
    R, C = args.lattice
    base.configure_lattice(R, C)
    F = base.get_blocks(); base.get_basis()
    fac = NullFactory(R, C)
    tasks, meta = [], {}
    for (J2, i) in args.points:
        phis, *_ = base.ground_states(LAM_ALL[i:i + 2], J2)
        pa, pb = phis[0], phis[1]
        assert pa is not None and pb is not None, "degenerate (non-singlet) ground state at this point"
        if pa @ pb < 0:
            pb = -pb
        Fid = float(abs(pa @ pb))
        mid = float(np.sqrt(LAM_ALL[i] * LAM_ALL[i + 1]))
        jobs = [("gs", 0, None, pb)]
        for rep in range(args.nrep):
            for kind in ("random", "local"):
                sd = [args.seed, int(round(J2 * 10)), i, KIND_CODE[kind], rep]
                jobs.append((kind, rep, sd, fac.make(pa, Fid, kind, sd)))
        for kind, rep, sd, pbb in jobs:
            key = f"J{J2:g}_i{i}_{kind}_{rep}"
            sig = hashlib.md5(repr((R, C, J2, i, kind, rep, sd, args.tol_q, args.tol_h, args.admm_rho, "v1")).encode()).hexdigest()[:10]
            ck = os.path.join(ckdir, f"{key}_{sig}.pkl")
            np.savez_compressed(os.path.join(statedir, key + ".npz"), phi_a=pa, phi_b=pbb)
            opts = dict(admm_rho=args.admm_rho, max_iter=args.max_iter, tol_q=args.tol_q, tol_h=args.tol_h)
            tasks.append((key, pa, pbb, opts, ck))
            meta[key] = dict(J2=J2, i=i, mid=mid, kind=kind, rep=rep, seed=str(sd), F_target=Fid)
    return tasks, meta


# ------------------------------------------------------------------ merge, Excel, figures
def collect(tasks, meta):
    rows = []
    for (key, _, _, _, ck) in tasks:
        if not os.path.exists(ck):
            continue
        o = pickle.load(open(ck, "rb")); m = meta[key]
        r = dict(J2=m["J2"], pair_i=m["i"], lam_mid=m["mid"], type=m["kind"], realisation=m["rep"], seed=m["seed"],
                 F_target=m["F_target"], fidelity=o["fid"], W1=o["W1"], converged=o["conv"], iterations=o["n_iter"],
                 dq_last_window=o["q_rel"], dH_last_window=o["h_rel"], sum_q=float(o["qk"].sum()), sum_d=float(o["dk"].sum()),
                 wall_s=o["wall"])
        for k in range(1, len(o["qk"]) + 1):
            r[f"q{k}"] = o["qk"][k - 1]
        for k in range(1, len(o["dk"]) + 1):
            r[f"d{k}"] = o["dk"][k - 1]
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(df):
    out = []
    for (J2, i), g in df.groupby(["J2", "pair_i"]):
        gs = g[g.type == "gs"]
        if gs.empty:
            continue
        gs = gs.iloc[0]
        for kind in ("local", "random"):
            h = g[g.type == kind]
            if h.empty:
                continue
            out.append(dict(J2=J2, pair_i=i, lam_mid=gs.lam_mid, type=kind, n=len(h), W1_GS=gs.W1, q2_GS=gs.q2, q2_min=h.q2.min(),
                            q2_mean=h.q2.mean(), q2_max=h.q2.max(), q4_GS=gs.q4, q4_mean=h.q4.mean(),
                            q2q4_GS=gs.q2 + gs.q4, q2q4_max=(h.q2 + h.q4).max(), margin_pp=100 * (gs.q2 - h.q2.max()),
                            all_converged=bool(g.converged.all())))
    return pd.DataFrame(out)


def fig_bars(df, path, ks):
    _rc_old = plt.rcParams.copy()                                   # 7 pt minimum at the printed 7 in width, vector fonts
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in"})
    pts = sorted({(r.J2, r.pair_i) for r in df.itertuples()})
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.9), squeeze=False)
    cols = ["#0072B2", "#009E73", "#D55E00"]
    labs = [("gs", "ground-state pair"), ("local", "local generator"), ("random", "random direction")]
    w = 0.26
    for ax, (J2, i) in zip(axs.flat, pts):
        sub = df[(df.J2 == J2) & (df.pair_i == i)]
        ymin, ymax = 0.0, 0.0                       # data extent of this panel (bars, whiskers, d_k ticks)
        for j, (kind, lab) in enumerate(labs):
            h = sub[sub.type == kind]
            if h.empty:
                continue
            q = h[[f"q{k}" for k in ks]].values; d = h[[f"d{k}" for k in ks]].values
            x = np.arange(len(ks)) + (j - 1) * w
            ax.bar(x, q.mean(0), w, color=cols[j], label=f"{lab} (n={len(h)})")
            if len(h) > 1:
                ax.errorbar(x, q.mean(0), yerr=[q.mean(0) - q.min(0), q.max(0) - q.mean(0)], fmt="none", ecolor="k",
                            elinewidth=0.8, capsize=1.5)
            ax.plot(x, d.mean(0), "k_", ms=6, mew=1.1)
            ymin = min(ymin, q.min(), d.mean(0).min()); ymax = max(ymax, q.max(), d.mean(0).max())
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{k}" for k in ks])
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(rf"$2\times6$, $J_2={J2:g}$, $\lambda={sub.lam_mid.iloc[0]:.2f}$", fontsize=7.5)
        span = ymax - ymin                          # fit the axis to the data, with head-room for the legend
        ax.set_ylim(ymin - 0.06 * span if ymin < 0 else 0.0, ymax + 0.06 * span + 0.55 * (ymax - min(ymin, 0)))
        ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    for a_ in axs[:, 0]:
        a_.set_ylabel(r"$q_k$ (bars), $d_k$ (ticks)")
    for a_ in axs[1]:
        a_.set_xlabel("$k$")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    plt.rcParams.update(_rc_old)


def fig_q2(df, path):
    pts = sorted({(r.J2, r.pair_i) for r in df.itertuples()})
    fig, axs = plt.subplots(1, len(pts), figsize=(2.6 * len(pts), 2.6), squeeze=False, sharey=True)
    for ax, (J2, i) in zip(axs[0], pts):
        sub = df[(df.J2 == J2) & (df.pair_i == i)]
        gs = sub[sub.type == "gs"]
        if not gs.empty:
            ax.axhline(gs.q2.iloc[0], color="#0072B2", lw=1.4, label="ground-state pair")
        for kind, c, mk in (("local", "#009E73", "o"), ("random", "#D55E00", "s")):
            h = sub[sub.type == kind]
            ax.plot(h.realisation, h.q2, mk, color=c, ms=4.5, label=f"{kind} draws")
        ax.set_xticks(sorted(sub[sub.type != "gs"].realisation.unique())); ax.set_xlabel("realisation")
        ax.set_title(rf"$J_2={J2:g}$, $\lambda={sub.lam_mid.iloc[0]:.2f}$", fontsize=8); ax.set_ylim(0, 1)
    axs[0, 0].set_ylabel(r"two-body share $q_2$"); axs[0, 0].legend(frameon=False, fontsize=6, loc="upper right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def finish(args, tasks, meta, outdir):
    df = collect(tasks, meta)
    if df.empty:
        print("[merge] no finished task"); return
    summ = summarise(df)
    ks = [k for k in range(2, args.lattice[0] * args.lattice[1] + 1, 2)]
    fig_bars(df, os.path.join(outdir, "null_model_2x6.pdf"), ks)
    fig_q2(df, os.path.join(outdir, "null_q2_2x6.pdf"))
    sett = pd.DataFrame({"setting": ["lattice", "grid", "points (J2, pair i)", "realisations per type", "base seed", "ADMM rho", "tol_q (dW1 over 50 it.)",
                                     "tol_h (dH over 50 it.)", "max iterations", "W1 value", "null state", "draw seeds"],
                         "value": [f"{args.lattice[0]}x{args.lattice[1]} open", "lambda = logspace(log10 0.02, log10 50, 51); pair (lambda_i, lambda_i+1)",
                                   str(args.points), args.nrep, args.seed, args.admm_rho, args.tol_q, args.tol_h, args.max_iter,
                                   "ADMM value after feasibility scaling (rigorous lower bound on W1)",
                                   "F|psi0> + sqrt(1-F^2)|eta>, eta in singlet sector with the reflection characters of psi0",
                                   "default_rng([seed, round(10*J2), i, kind(1=random,2=local), rep])"]})
    xl = os.path.join(outdir, "null_2x6_results.xlsx")
    with pd.ExcelWriter(xl) as xw:
        df.to_excel(xw, sheet_name="draws", index=False); summ.to_excel(xw, sheet_name="summary", index=False); sett.to_excel(xw, sheet_name="settings", index=False)
    print(summ.to_string(index=False)); print(f"[done] {len(df)}/{len(tasks)} pairs -> {xl}", flush=True)


# ------------------------------------------------------------------ check on 2x4 against the interior-point values
def run_check(args):
    """2x4, J2=0.5, i=23: ADMM W1 and q2 of the ground-state pair vs interior point (W1 = 0.94415386, q2 = 0.78406350)."""
    args.lattice = (2, 4); args.points = [(0.5, 23)]; args.nrep = 0
    ck = os.path.join(HERE, "_null_check"); os.makedirs(ck, exist_ok=True)
    tasks, meta = build_tasks(args, ck, ck)
    o = solve_task(tasks[0])
    print(f"[check 2x4 J2=0.5 i=23]  ADMM W1={o['W1']:.6f}  q2={o['qk'][1]:.4f}  (interior point: W1=0.944154, q2~0.784 -- the QKP is not unique, so q2 "
          f"may differ by the stopping accuracy; W1 must agree to ~1e-5)")


def main():
    ap = argparse.ArgumentParser(description="QKP null model (random / local generator) on the 2x6 Heisenberg lattice")
    ap.add_argument("--lattice", default="2x6")
    ap.add_argument("--points", nargs="*", default=None, help="J2:i pairs, default the four points of the paper")
    ap.add_argument("--nrep", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--n-workers", type=int, default=None, dest="n_workers")
    ap.add_argument("--node-id", type=int, default=None); ap.add_argument("--num-nodes", type=int, default=None)
    ap.add_argument("--admm-rho", type=float, default=RHO, dest="admm_rho")
    ap.add_argument("--max-iter", type=int, default=MAXIT, dest="max_iter")
    ap.add_argument("--tol-q", type=float, default=TOL_Q, dest="tol_q")
    ap.add_argument("--tol-h", type=float, default=TOL_H, dest="tol_h")
    ap.add_argument("--merge-only", action="store_true"); ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    args.lattice = tuple(int(x) for x in args.lattice.lower().split("x"))
    args.points = POINTS if not args.points else [(float(p.split(":")[0]), int(p.split(":")[1])) for p in args.points]
    if args.check:
        run_check(args); return
    outdir = os.path.join(os.path.abspath(args.outdir) if args.outdir else HERE, f"null_{args.lattice[0]}x{args.lattice[1]}")
    ckdir = os.path.join(outdir, "_checkpoints"); statedir = os.path.join(outdir, "states")
    os.makedirs(ckdir, exist_ok=True); os.makedirs(statedir, exist_ok=True)
    tasks, meta = build_tasks(args, ckdir, statedir)
    if not args.merge_only:
        nn, nid = args.num_nodes, args.node_id
        if nn is None:
            if "SLURM_ARRAY_TASK_COUNT" in os.environ:
                nn, nid = int(os.environ["SLURM_ARRAY_TASK_COUNT"]), int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
            else:
                nn, nid = 1, 0
        todo = [t for j, t in enumerate(tasks) if j % nn == nid]
        nw, src = args.n_workers, "--n-workers"
        if nw is None:
            nw, src = base._job_cpus()
        mem = base._avail_mem_bytes()
        if args.n_workers is None and mem:
            nw = max(1, min(nw, int(0.85 * mem / base.worker_memory_estimate())))
        nw = max(1, min(nw, len(todo)))
        print(f"[pool] {len(todo)}/{len(tasks)} tasks on this node, {nw} worker(s) (from {src}); "
              f"{sum(os.path.exists(t[4]) for t in todo)} already checkpointed", flush=True)
        if nw > 1:
            with mp.Pool(processes=nw) as pool:
                list(pool.imap_unordered(solve_task, todo, chunksize=1))
        else:
            for t in todo:
                solve_task(t)
    if all(os.path.exists(t[4]) for t in tasks):
        finish(args, tasks, meta, outdir)
    else:
        print("[info] not all tasks finished (other nodes still running?): rerun with --merge-only afterwards", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
