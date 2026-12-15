"""
qw1_revision_figures.py -- manuscript revision figures built from the EXISTING result Excel files (no re-computation).

  python qw1_revision_figures.py --xlsx-dir <folder with qw1_2x4_results.xlsx, qw1_2x6_..., qw1_3x4_..., qw1_hubbard_2x2_...> --out <folder>

Figures (same plotting mechanics as the run scripts: colours/markers of SERIES_COLORS / SERIES_MARKERS, J2 = 0 solid + filled,
J2 = 0.5 dashed + open, log lambda axis, dotted line at lambda = 1, legends inside the axes in a free strip):
  fig3_bottom_<lat>          bond correlators <S_i.S_j> (leg/rung or horizontal/vertical, diagonal) | singlet-sector gap, both J2
  fig3_bottom_composite      the three lattices stacked, one row each (same format as the three rows of Fig. 3)
  fig7b_plaquette_rAB_2x4    normalised plaquette correlation r_AB = G_AB / sqrt(G_AA G_BB), both J2
  fig5_3x4_dk_qk_qtr         d_k | q_k | q_k^tr (trace norm) for 3x4 Heisenberg  (q_k^tr = d_k, see note below)
  fig6_heisenberg_types_3x4  operator-type summary w | q for Ising, NN-x, NN-y, diagonal, far, multi-flip (types above 1e-2)

NOTE on q_k^tr.  For a pair of PURE states Delta-rho = |b><b| - |a><a| has eigenvalues +s, -s, so the Helstrom observable is
sign(Delta-rho) = Delta-rho / s and its normalised-Pauli coefficients are Dr_alpha / s.  Then
q_k^tr = sum_{|alpha|=k} c_alpha Dr_alpha / ||Delta-rho||_1 = sum Dr_alpha^2 / (2 s^2) = ||Dr_k||^2 / ||Delta-rho||_F^2 = d_k.
This is an identity; it was verified numerically with an independent eigenvector construction (verify/helstrom_check.py).
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MaxNLocator

SWEEP_COLORS = ["#0072B2", "#D55E00"]
SWEEP_MARKERS = ["o", "s"]
SERIES_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#882255", "#44AA99", "#999933",
                 "#117733", "#AA4499", "#661100", "#6699CC", "#DDCC77", "#888888", "#332288", "#CC6677", "#AA7744", "#4477AA"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "*", "d", "H", "8", "+", "x", "1", "2", "3"]
DASHED = (0, (4, 2))
ISO_COLOR = "#B2182B"
LAM_ISO = 1.0
LAM_MIN_PLOT, LAM_MAX_PLOT = 10 ** -1.55, 10 ** 1.55
TYPE_MIN = 1e-2                                   # Fig. 6: only operator types above this

PLOT_RC = {"font.size": 10, "axes.labelsize": 11.5, "axes.titlesize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
           "legend.fontsize": 8.5, "legend.frameon": False}


def configure_plot_style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
        "axes.labelsize": 11.5, "axes.titlesize": 10.5, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 8.5, "legend.frameon": False,
        "lines.linewidth": 1.3, "lines.markersize": 4, "axes.grid": False})


configure_plot_style()
J2_LABELS = [r"$J_2=0$", r"$J_2=0.5$"]
TAGS = ["J2zero", "J2nonzero"]


def draw(ax, x, y, si, series=None, label=None, ms=3.4, nmark=25, color=None):
    x = np.asarray(x); n = len(x)
    c = color or (SWEEP_COLORS[si] if series is None else SERIES_COLORS[series % len(SERIES_COLORS)])
    m = SWEEP_MARKERS[si] if series is None else SERIES_MARKERS[series % len(SERIES_MARKERS)]
    step = max(1, n // nmark)
    ax.plot(x, y, ls="-" if si == 0 else DASHED, lw=1.3 if si == 0 else 1.2, color=c, marker=m, ms=ms,
            mfc=c if si == 0 else "white", mec=c, mew=0.9, markevery=(si * (step // 2), step), label=label, zorder=3 + si)


def sweep_proxies():
    return [Line2D([0], [0], color="0.25", ls="-" if si == 0 else DASHED, marker=SWEEP_MARKERS[si], ms=3.4,
                   mfc="0.25" if si == 0 else "white", mec="0.25", label=J2_LABELS[si]) for si in range(2)]


def log_axis(ax):
    ax.set_xscale("log"); ax.set_xlim(LAM_MIN_PLOT, LAM_MAX_PLOT)
    ax.axvline(LAM_ISO, color=ISO_COLOR, ls=":", lw=1.2, zorder=1)
    ax.set_xlabel(r"$\lambda$")


def sci_y(ax, lim=(-1, 2)):
    ax.ticklabel_format(axis="y", style="sci", scilimits=lim, useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(9.5)


def headroom(ax, rows):
    lo, hi = ax.get_ylim()
    f = min(0.08 * rows + 0.03, 0.6)
    ax.set_ylim(lo, lo + (hi - lo) / (1.0 - f))


def save(fig, out, stem):
    p = os.path.join(out, stem + ".png"); fig.savefig(p); plt.close(fig); print("[fig]", p); return p


def load(xdir, name):
    return pd.read_excel(os.path.join(xdir, name), sheet_name=None)


def lat_title(lat, model="Heisenberg"):
    r, c = lat.split("x"); return rf"${r}\times{c}$ {model}"


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 3 bottom: bond correlators and singlet-sector gap
# ---------------------------------------------------------------------------------------------------------------------
def sweep_data(X):
    S = [X["Sweep_" + t] for t in TAGS]
    return [dict(lam=s["lambda"].astype(float).values, gap=s["gap"].astype(float).values,
                 h=s.iloc[:, 3].astype(float).values, v=s.iloc[:, 4].astype(float).values, d=s.iloc[:, 5].astype(float).values)
            for s in S]


def crossover(lam, f):
    """First sign change of f(lambda) on the log grid (linear interpolation of f against ln lambda); nan if none."""
    i = np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
    if not i.size:
        return np.nan
    i = i[0]
    t = f[i] / (f[i] - f[i + 1])
    return float(np.exp(np.log(lam[i]) + t * (np.log(lam[i + 1]) - np.log(lam[i]))))


def bond_names(lat):
    return ("leg", "rung") if lat.startswith("2x") else ("horizontal", "vertical")


def fig3_bottom_axes(axc, axg, S, lat):
    nh, nv = bond_names(lat)
    for si, s in enumerate(S):
        draw(axc, s["lam"], s["h"], si, series=0, label=rf"{nh} $\langle\mathbf{{S}}_i\cdot\mathbf{{S}}_j\rangle$" if si == 0 else None, ms=3.0, nmark=14)
        draw(axc, s["lam"], s["v"], si, series=1, label=rf"{nv}" if si == 0 else None, ms=3.0, nmark=14)
        draw(axc, s["lam"], s["d"], si, series=2, label=r"diagonal" if si == 0 else None, ms=3.0, nmark=14)
        draw(axg, s["lam"], s["gap"], si, ms=3.2, nmark=14)
    log_axis(axc); log_axis(axg)
    axc.axhline(0, color="0.5", lw=0.6, zorder=1)
    axc.set_ylabel(r"$\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$ per bond")
    axg.set_ylabel(r"singlet-sector gap $\Delta E$")
    gmax = max(s["gap"].max() for s in S); gmin = min(s["gap"].min() for s in S)
    if gmax / gmin > 8:
        axg.set_yscale("log")
    else:
        axg.set_ylim(0, gmax * 1.12)
    ylo, yhi = axc.get_ylim()
    axc.set_ylim(ylo, yhi + 0.30 * (yhi - ylo))
    h, l = axc.get_legend_handles_labels()
    axc.legend(h, [x.replace(r" $\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$", "") for x in l], loc="upper left", ncol=3, handlelength=1.4,
               columnspacing=0.8, labelspacing=0.15, borderaxespad=0.3, handletextpad=0.4, fontsize=8.0)
    axg.legend(handles=sweep_proxies(), loc="upper left" if axg.get_yscale() == "log" else "lower right", handlelength=1.8,
               labelspacing=0.25, borderaxespad=0.3)


def fig3_bottom(xdir, out, lats=("2x4", "2x6", "3x4")):
    info = {}
    allS = {}
    for lat in lats:
        X = load(xdir, f"qw1_{lat}_results.xlsx"); S = sweep_data(X); allS[lat] = S
        info[lat] = dict(cross=[crossover(s["lam"], np.abs(s["h"]) - np.abs(s["v"])) for s in S],
                         gmin=[(float(s["gap"].min()), float(s["lam"][s["gap"].argmin()])) for s in S],
                         loc_min=[[(float(s["lam"][i]), float(s["gap"][i])) for i in range(1, len(s["gap"]) - 1)
                                   if s["gap"][i] < s["gap"][i - 1] and s["gap"][i] < s["gap"][i + 1]] for s in S],
                         gap_lo=[float(s["gap"].min()) for s in S])
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(2 * 3.5 + 0.5, 3.3), constrained_layout=True)
        fig3_bottom_axes(a0, a1, S, lat)
        fig.suptitle(lat_title(lat) + r": bond correlators and gap", fontsize=10.5)
        save(fig, out, f"fig3_bottom_{lat}")
    fig, axs = plt.subplots(len(lats), 2, figsize=(2 * 3.5 + 0.5, 3.0 * len(lats)), constrained_layout=True, squeeze=False)
    for r, lat in enumerate(lats):
        fig3_bottom_axes(axs[r, 0], axs[r, 1], allS[lat], lat)
        axs[r, 0].set_title(lat_title(lat), pad=3, loc="left")
    save(fig, out, "fig3_bottom_composite")
    return info


# ---------------------------------------------------------------------------------------------------------------------
# r_AB = G_AB / sqrt(G_AA G_BB)   (G_AB = pair-averaged plaquette correlation of the existing run)
# ---------------------------------------------------------------------------------------------------------------------
def rAB_tables(X):
    pl = X["Plaq_list"].iloc[:, 0].astype(str).tolist() if "Plaq_list" in X else None
    out = []
    for t in TAGS:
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


def group_equal(curves, tol=5e-3):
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


def fig7b_rAB(xdir, out, lat="2x4"):
    X = load(xdir, f"qw1_{lat}_results.xlsx")
    T = rAB_tables(X)
    keys = list(T[0]["r"].keys())
    curves = {k: [T[0]["r"][k], T[1]["r"][k]] for k in keys}
    groups = group_equal(curves)
    rmax = max(np.nanmax(np.abs(v)) for cs in curves.values() for v in cs)
    assert rmax <= 1 + 1e-9, f"|r_AB| > 1 ({rmax})"
    fig, ax = plt.subplots(1, 1, figsize=(3.9 * 1.15, 3.3), constrained_layout=True)
    for gi, g in enumerate(groups):
        A, B = g[0]
        lab = r"$r_{%s,%s}$" % (A.replace("(", "").replace(")", "").replace(",", ""), B.replace("(", "").replace(")", "").replace(",", ""))
        if len(g) > 1:
            lab += " (=" + ", ".join(r"$r_{%s,%s}$" % (a.strip("()").replace(",", ""), b.strip("()").replace(",", "")) for a, b in g[1:]) + ")"
        for si in range(2):
            draw(ax, T[si]["lam"], curves[g[0]][si], si, series=gi, label=lab if si == 0 else None, ms=3.2, nmark=14)
    log_axis(ax); ax.axhline(0, color="0.5", lw=0.6, zorder=1)
    ax.set_ylabel(r"$r_{AB}=G_{AB}/\sqrt{G_{AA}G_{BB}}$")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.35 * (hi - lo))
    h, l = ax.get_legend_handles_labels()
    ax.add_artist(ax.legend(h, l, loc="upper left", ncol=1, handlelength=1.4, labelspacing=0.15, borderaxespad=0.3, fontsize=8.0))
    ax.legend(handles=sweep_proxies(), loc="lower right", handlelength=1.8, labelspacing=0.25, borderaxespad=0.3)
    fig.suptitle(lat_title(lat) + r": normalised plaquette correlations", fontsize=10.5)
    save(fig, out, f"fig7b_plaquette_rAB_{lat}")
    return {str(k): [(float(np.nanmin(v)), float(np.nanmax(v))) for v in cs] for k, cs in curves.items()}, rmax


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 5: d_k | q_k | q_k^tr
# ---------------------------------------------------------------------------------------------------------------------
def fig5_three(xdir, out, lat="3x4", qtr_npz=None):
    X = load(xdir, f"qw1_{lat}_results.xlsx")
    N = int(lat.split("x")[0]) * int(lat.split("x")[1])
    D = [X["Astar_diag_" + t] for t in TAGS]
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
            draw(axs[0], LAMS[si], dk, si, series=k - 1, label=rf"$k={k}$" if si == 0 else None, ms=3.0)
            draw(axs[1], LAMS[si], qk, si, series=k - 1, ms=3.0)
            draw(axs[2], LAMS[si], qt, si, series=k - 1, ms=3.0)
    titles = [r"$\Delta\rho$ share by locality", r"$W_1$ share by locality", r"trace-norm share by locality"]
    ylabs = [r"$\|\Delta r_{k}\|^2/\|\Delta r\|^2$", r"$W_{1,k}/W_1$", r"$q_k^{\rm tr}$"]
    for ax, t, y in zip(axs, titles, ylabs):
        log_axis(ax); ax.set_title(t, pad=3); ax.set_ylabel(y)
    axs[1].axhline(0, color="0.5", lw=0.6, zorder=1)
    h, l = axs[0].get_legend_handles_labels(); px = sweep_proxies()
    fig.legend(h + px, l + [p.get_label() for p in px], loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(lat_title(lat), fontsize=10.5)
    save(fig, out, f"fig5_{lat}_dk_qk_qtr")
    # trace-norm panel alone, same format as the other Fig. 5 panels
    fig, ax = plt.subplots(1, 1, figsize=(3.5 + 1.0, 3.4), constrained_layout=True)
    for k in ks:
        for si, d in enumerate(D):
            dk = d[f"DeltaRho_weight_k{k}"].astype(float).values
            qt = dk if qtr is None else qtr[si][:, k - 1]
            draw(ax, LAMS[si], qt, si, series=k - 1, label=rf"$k={k}$" if si == 0 else None, ms=3.0)
    log_axis(ax); ax.set_title(r"trace-norm share by locality", pad=3); ax.set_ylabel(r"$q_k^{\rm tr}$")
    h, l = ax.get_legend_handles_labels(); px = sweep_proxies()
    fig.legend(h + px, l + [p.get_label() for p in px], loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(lat_title(lat), fontsize=10.5)
    save(fig, out, f"fig5c_trace_norm_qk_{lat}")
    return maxdiff


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 6, Heisenberg half: operator types (3x4)
# ---------------------------------------------------------------------------------------------------------------------
TYPE_ORDER = [("ising", r"Ising $S^zS^z$"), ("flip2_NN-x", r"exchange NN-$x$"), ("flip2_NN-y", r"exchange NN-$y$"),
              ("flip2_NNN", r"exchange diagonal"), ("flip2_far", r"exchange far"), ("multi", r"multi-flip ($f\geq4$)")]


def type_curves(X, split_multi=False):
    """w_type = sum_k w_k of the type (share of the QKP norm);  q_type = W1 share of the type.  Both sum to 1 over all types."""
    A = [X["Astar_by_cat_" + t] for t in TAGS]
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


def fig6_heis(xdir, out, lat="3x4", split_multi=False):
    X = load(xdir, f"qw1_{lat}_results.xlsx")
    T = type_curves(X, split_multi)
    labels = dict(TYPE_ORDER); labels.update({"flip1": r"single flip", "flip3": r"3-flip", "flip4": r"4-flip ($f=4$)", "flip6+": r"$f\geq6$"})
    order = [t for t, _ in TYPE_ORDER if t in T] + [t for t in ("flip4", "flip6+") if t in T]
    keep = [t for t in order if max(np.nanmax(np.abs(T[t][si][1])) for si in range(2)) > TYPE_MIN
            or max(np.nanmax(np.abs(T[t][si][2])) for si in range(2)) > TYPE_MIN]
    sw = sum(np.nansum([T[t][0][1] for t in T], axis=0)); sq = sum(np.nansum([T[t][0][2] for t in T], axis=0))
    fig, axs = plt.subplots(1, 2, figsize=(2 * 3.5 + 1.2, 3.4), constrained_layout=True)
    for ci, t in enumerate(keep):
        for si in range(2):
            lam, w, q = T[t][si]
            draw(axs[0], lam, w, si, series=order.index(t), label=labels[t] if si == 0 else None, ms=3.0, nmark=14)
            draw(axs[1], lam, q, si, series=order.index(t), ms=3.0, nmark=14)
    for ax, y, t in zip(axs, (r"$w_{\rm type}$", r"$W_{1,\rm type}/W_1$"), (r"QKP weight by operator type", r"$W_1$ share by operator type")):
        log_axis(ax); ax.set_ylabel(y); ax.set_title(t, pad=3); ax.set_ylim(0, None)
    h, l = axs[0].get_legend_handles_labels(); px = sweep_proxies()
    fig.legend(h + px, l + [p.get_label() for p in px], loc="outside right", ncol=1, fontsize=8.5, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(lat_title(lat) + r": operator types ($>10^{-2}$)", fontsize=10.5)
    save(fig, out, f"fig6_heisenberg_types_{lat}" + ("_split" if split_multi else ""))
    return {t: [(float(np.nanmin(T[t][si][1])), float(np.nanmax(T[t][si][1])), float(np.nanmin(T[t][si][2])), float(np.nanmax(T[t][si][2])))
                for si in range(2)] for t in order}, sw, sq


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 6, Hubbard half and the combined figure.  Hubbard Excel must contain Sector_weights, Sector_W1_share, SpinExchange_probe
# ---------------------------------------------------------------------------------------------------------------------
SECTORS = ["density", "double_occupancy", "hop", "dressed_hop", "two_body", "dressed_two_body"]
SECTOR_LAB = [r"$n$ (density)", r"$D$ (double occ.)", r"$c^\dagger c$ (hop)", r"$c^\dagger c\,(n,D)$ (dressed hop)",
              r"$c^\dagger c^\dagger cc$ (2-body, excl. spin exch.)", r"$c^\dagger c^\dagger cc\,(n,D)$ (dressed 2-body)"]
SPIN_EX_LAB = r"spin exchange $c^\dagger_{i\uparrow}c_{i\downarrow}c^\dagger_{j\downarrow}c_{j\uparrow}$"


def hubbard_types(H):
    SW, SQ, EX = H["Sector_weights"], H["Sector_W1_share"], H["SpinExchange_probe"]
    mid = SW.iloc[:, 0].astype(float).values
    w, q = {}, {}
    for s, name in enumerate(SECTORS):
        cols = [c for c in SW.columns if str(c).endswith(" " + name)]
        w[s] = SW[cols].sum(axis=1).values if cols else np.zeros(len(mid))
        q[s] = SQ[[c for c in SQ.columns if str(c).endswith(" " + name)]].sum(axis=1).values if cols else np.zeros(len(mid))
    w[4] = w[4] - EX["w_spin_exchange"].values; q[4] = q[4] - EX["q_spin_exchange"].values
    w[6], q[6] = EX["w_spin_exchange"].values, EX["q_spin_exchange"].values
    return mid, w, q


def _types_axes(axw, axq, mid, w, q, labels, order, xlabel, nm=14):
    keep = [s for s in order if max(np.nanmax(np.abs(w[s])), np.nanmax(np.abs(q[s]))) > TYPE_MIN]
    for s in keep:
        draw(axw, mid, w[s], 0, series=s, label=labels[s], ms=3.0, nmark=nm, color=None)
        draw(axq, mid, q[s], 0, series=s, ms=3.0, nmark=nm)
    for ax, yl, t in ((axw, r"$w_{\rm type}$", r"QKP weight by operator type"), (axq, r"$W_{1,\rm type}/W_1$", r"$W_1$ share by operator type")):
        ax.set_ylabel(yl); ax.set_title(t, pad=3); ax.set_xlabel(xlabel); ax.set_ylim(min(0.0, ax.get_ylim()[0]), None)
    return keep


def fig6_hubbard(xdir_or_file, out, title=r"$2\times3$ Hubbard", stem="fig6_hubbard_types"):
    H = pd.read_excel(xdir_or_file, sheet_name=None)
    mid, w, q = hubbard_types(H)
    labels = {s: SECTOR_LAB[s] for s in range(6)}; labels[6] = SPIN_EX_LAB
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(2 * 3.5 + 2.2, 3.4), constrained_layout=True)
    _types_axes(a0, a1, mid, w, q, labels, range(7), r"$U/t$")
    h, l = a0.get_legend_handles_labels()
    fig.legend(h, l, loc="outside right", ncol=1, fontsize=8.0, handlelength=1.6, labelspacing=0.2)
    fig.suptitle(title + r": operator types ($>10^{-2}$)", fontsize=10.5)
    save(fig, out, stem)
    return H, mid, w, q


def fig6_combined(heis_xlsx, hub_xlsx, out, hub_title=r"$2\times3$ Hubbard", lat="3x4"):
    """Fig. 6: Heisenberg operator types (top) and Hubbard sectors with the spin exchange separate (bottom); columns: w | q."""
    X = load(os.path.dirname(heis_xlsx) or ".", os.path.basename(heis_xlsx))
    T = type_curves(X, False)
    labels = dict(TYPE_ORDER)
    order = [t for t, _ in TYPE_ORDER if t in T]
    H = pd.read_excel(hub_xlsx, sheet_name=None)
    mid, w, q = hubbard_types(H)
    hl = {s: SECTOR_LAB[s] for s in range(6)}; hl[6] = SPIN_EX_LAB
    fig, axg = plt.subplots(2, 3, figsize=(2 * 3.5 + 2.7, 2 * 3.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 0.62]))
    axs = axg[:, :2]
    keep = [t for t in order if max(np.nanmax(np.abs(T[t][si][1])) for si in range(2)) > TYPE_MIN or max(np.nanmax(np.abs(T[t][si][2])) for si in range(2)) > TYPE_MIN]
    for t in keep:
        for si in range(2):
            lam, ww, qq = T[t][si]
            draw(axs[0, 0], lam, ww, si, series=order.index(t), label=labels[t] if si == 0 else None, ms=3.0, nmark=14)
            draw(axs[0, 1], lam, qq, si, series=order.index(t), ms=3.0, nmark=14)
    for ax in axs[0]:
        log_axis(ax); ax.set_ylim(0, None)
    axs[0, 0].set_ylabel(r"$w_{\rm type}$"); axs[0, 1].set_ylabel(r"$W_{1,\rm type}/W_1$")
    axs[0, 0].set_title(lat_title(lat) + r": QKP weight", pad=3); axs[0, 1].set_title(lat_title(lat) + r": $W_1$ share", pad=3)
    _types_axes(axs[1, 0], axs[1, 1], mid, w, q, hl, range(7), r"$U/t$")
    axs[1, 0].set_title(hub_title + r": QKP weight", pad=3); axs[1, 1].set_title(hub_title + r": $W_1$ share", pad=3)
    h0, l0 = axs[0, 0].get_legend_handles_labels(); px = sweep_proxies(); h1, l1 = axs[1, 0].get_legend_handles_labels()
    for r, (hh, ll) in enumerate(((h0 + px, l0 + [p.get_label() for p in px]), (h1, l1))):
        axg[r, 2].axis("off")
        axg[r, 2].legend(hh, ll, loc="center left", ncol=1, fontsize=8.0, handlelength=1.6, labelspacing=0.25, borderaxespad=0.0)
    save(fig, out, "fig6_combined_types")



def run_lattice(xdir, out, lat, qtr_npz=None):
    """All Excel-derived revision figures for ONE Heisenberg lattice (called at the end of the run scripts)."""
    os.makedirs(out, exist_ok=True)
    fig3_bottom(xdir, out, (lat,))
    try:
        fig7b_rAB(xdir, out, lat)
    except Exception as e:
        print("[rAB] skipped:", repr(e))
    fig5_three(xdir, out, lat, qtr_npz)
    fig6_heis(xdir, out, lat, False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx-dir", default=".")
    ap.add_argument("--out", default="figures_from_excel")
    ap.add_argument("--hubbard-xlsx", default=None, help="Hubbard results workbook with SpinExchange_probe (Fig. 6 Hubbard half + combined)")
    ap.add_argument("--hubbard-title", default=r"$2\times3$ Hubbard")
    ap.add_argument("--qtr-npz", default=None, help="optional helstrom_sweep_<lat>.npz (independent eigenvector Helstrom calculation)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = fig3_bottom(a.xlsx_dir, a.out)
    for lat, v in info.items():
        print(lat, "leg/rung (horizontal/vertical) crossover lambda:", np.round(v["cross"], 3), " gap minimum (value, lambda):", v["gmin"], " interior minima:", v["loc_min"])
    rng, rmax = fig7b_rAB(a.xlsx_dir, a.out)
    print("r_AB ranges (min, max) per sweep:", rng, " max|r| =", rmax)
    print("max |q_tr - d_k| in fig5:", fig5_three(a.xlsx_dir, a.out, "3x4", a.qtr_npz))
    if a.hubbard_xlsx:
        fig6_hubbard(a.hubbard_xlsx, a.out, a.hubbard_title)
        fig6_combined(os.path.join(a.xlsx_dir, 'qw1_3x4_results.xlsx'), a.hubbard_xlsx, a.out, a.hubbard_title)
    for sp in (False, True):
        t, sw, sq = fig6_heis(a.xlsx_dir, a.out, "3x4", sp)
        print("fig6 types (w min,max, q min,max per sweep):", {k: np.round(v, 3).tolist() for k, v in t.items()}, " sums:", sw.min(), sq.min())


if __name__ == "__main__":
    main()
