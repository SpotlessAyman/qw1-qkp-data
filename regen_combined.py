"""Combined vector figures (common outside legend, enlarged text) from the project result files.
 Heisenberg per-k A* locality (Figs 16-18), Hubbard per-k sector weights (Figs 19-20), G*_AB of Fig 10."""
import pickle, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FixedLocator, NullLocator
D = pickle.load(open("data.pkl", "rb"))
OUT = "../newfig/"
COL = ["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00","#56B4E9","#000000","#882255","#44AA99","#999933",
       "#117733","#AA4499","#661100","#6699CC","#DDCC77","#888888","#332288","#CC6677","#AA7744","#4477AA"]
MK = ["o","s","^","D","v","P","X","<",">","h","p","*","d","H","8","+","x","1","2","3"]
DASH = (0, (4, 2)); ISO = "#B2182B"
FT, FL, FG = 8.0, 9.0, 8.0     # tick, axis-label, legend / panel-title sizes (pt, native = placed size)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
    "font.size": FT, "axes.labelsize": FL, "xtick.labelsize": FT, "ytick.labelsize": FT, "axes.titlesize": FG,
    "legend.fontsize": FG, "legend.frameon": False, "axes.linewidth": 0.7, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.1,
    "xtick.major.size": 3, "ytick.major.size": 3})
NM = 10; MS = 3.2

def draw(ax, x, y, si, idx, nm=NM):
    x = np.asarray(x); n = len(x); step = max(1, n // nm); c = COL[idx % 20]
    ax.plot(x, y, ls="-" if si == 0 else DASH, lw=1.15, color=c, marker=MK[idx % 20], ms=MS,
            mfc=c if si == 0 else "white", mec=c, mew=0.8, markevery=(si * (step // 2), step), zorder=3 + si)

def proxies(two):
    if not two: return []
    return [Line2D([0], [0], color="0.25", ls="-", marker="o", ms=MS, mfc="0.25", label=r"$J_2=0$"),
            Line2D([0], [0], color="0.25", ls=DASH, marker="o", ms=MS, mfc="white", label=r"$J_2=0.5$")]

def logx(ax, lam):
    ax.set_xscale("log"); ax.set_xlim(0.02 / 1.1, 50 * 1.1)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10])); ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(1.0, color=ISO, ls=":", lw=1.0, zorder=1)

def yscale_pos(ax, curves):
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
        ax.yaxis.get_offset_text().set_fontsize(FT)

def loc_name(k):
    if k == "ising": return r"diag $S^z$ (Ising)"
    if k == "flip1": return "1-flip"
    if k.startswith("flip2_"): return {"NN-x": "2-flip NN-x", "NN-y": "2-flip NN-y", "NNN": "2-flip NNN diagonal", "far": "2-flip far"}[k[6:]]
    return f"{k[4:]}-flip"

SECT = ["density", "double_occupancy", "hop", "dressed_hop", "two_body", "dressed_two_body"]
SLAB = [r"$n$ (density)", r"$D$ (double occ.)", r"$c^\dagger c$ (hop)", r"$c^\dagger c\,(n,D)$ (dressed hop)",
        r"$c^\dagger c^\dagger cc$ (2-body)", r"$c^\dagger c^\dagger cc\,(n,D)$ (dressed 2-body)"]

def split_groups(mags, mp=4):
    n = len(mags); p = max(1, int(np.ceil(n / mp))); o = list(np.argsort(-np.array(mags), kind="stable"))
    sz = [n // p + (1 if i < n % p else 0) for i in range(p)]; out = []; a = 0
    for z_ in sz: out.append(sorted(o[a:a + z_])); a += z_
    return out

def rows_figure(rows, xdraw, xlabel, size, legend_handles, legcols, nlegrows, logx_=True):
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
                for x, y, si in ser: draw(ax, x, y, si, idx); curves.append(y)
            yield_ax = ax
            xdraw(ax)
            ypos(ax, curves)
            if ri == nr - 1 or True: ax.set_xlabel(xlabel) if ri == nr - 1 else ax.tick_params(labelbottom=True)
            if ci == 0: ax.set_ylabel(yl)
    fig.legend(handles=legend_handles, loc="lower center", ncol=legcols, handlelength=1.6, columnspacing=1.0,
               labelspacing=0.3, handletextpad=0.4, bbox_to_anchor=(0.5, 0.0))
    return fig

def ypos(ax, curves):
    yscale_pos(ax, curves)

def heis(lat, legcols):
    z, nz = D[lat]["Astar_by_cat_J2zero"], D[lat]["Astar_by_cat_J2nonzero"]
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
        for g in split_groups(mags):
            grp = []
            for ii in g:
                key = act[ii]; used.add(key)
                grp.append((keys.index(key), [(lamz, W(z, key, k), 0), (lamn, W(nz, key, k), 1)]))
            groups.append(grp)
        rows.append((rf"$w_{{{k}}}$", groups))
    hs = [Line2D([0], [0], color=COL[keys.index(k) % 20], marker=MK[keys.index(k) % 20], ms=MS, lw=1.15, label=loc_name(k))
          for k in keys if k in used] + proxies(True)
    return rows, hs

def hub(key):
    df = D[key]["Sector_weights"]; U = df.iloc[:, 0].values.astype(float)
    rows, used = [], set()
    for k in range(1, 7):
        act = [(i, df[f"k{k} {s}"].values.astype(float)) for i, s in enumerate(SECT)
               if f"k{k} {s}" in df.columns and df[f"k{k} {s}"].astype(float).max() > 1e-6]
        if not act: continue
        groups = []
        for g in split_groups([y.max() for _, y in act]):
            groups.append([(act[ii][0], [(U, act[ii][1], 0)]) for ii in g]); used.update(act[ii][0] for ii in g)
        rows.append((rf"$w_{{{k}}}$", groups))
    hs = [Line2D([0], [0], color=COL[i], marker=MK[i], ms=MS, lw=1.15, label=SLAB[i]) for i in sorted(used)]
    return rows, hs

def xlam(ax):
    logx(ax, None)

def xU(ax):
    ax.set_xlim(0, 10.5); ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))

def save(fig, stem):
    fig.savefig(OUT + stem + ".pdf"); plt.close(fig); print(stem)

def pl_idx(s, ncols):
    r, c = map(int, re.search(r"\((\d+),(\d+)\)", s).groups()); return r * (ncols - 1) + c + 1

def gab():
    cfg = [("2x4", 4, 4), ("3x4", 4, 3), ("2x6", 6, 5)]
    PH = 1.6; LH = lambda n, c: int(np.ceil(n / c)) * 0.175 + 0.1
    rows = []
    for lat, ncol, lc in cfg:
        L = D[lat]; cl = L["Plaq_G_classes"]; z, nz = L["Plaq_G_J2zero"], L["Plaq_G_J2nonzero"]
        lz, ln = z.iloc[:, 0].values, nz.iloc[:, 0].values; items = []
        for j, row in cl.iterrows():
            nm = []
            for m in [m.strip() for m in row["identical_pairs"].split("=")]:
                pa, pb = re.findall(r"\(\d+,\d+\)", m)[:2]; nm.append(f"G_{{{pl_idx(pa, ncol)}{pl_idx(pb, ncol)}}}")
            col = row["drawn_as"] + " mean"
            items.append(dict(label="$" + "=".join(nm) + "$", y=[z[col].values.astype(float), nz[col].values.astype(float)], idx=j))
        mags = [max(np.abs(i["y"][0]).max(), np.abs(i["y"][1]).max()) for i in items]
        rows.append((lat, lc, items, split_groups(mags), lz, ln, LH(len(items), lc)))
    legtot = sum(r[6] for r in rows)
    H = 3 * PH + legtot + 3 * 0.42 + 0.45 + 0.30
    fig = plt.figure(figsize=(7.0, H))
    hr = [r[6] + PH + 0.42 for r in rows]
    outer = fig.add_gridspec(3, 1, height_ratios=hr, hspace=0.0, left=0.085, right=0.992, top=0.995, bottom=0.75 / H)
    for ri, (lat, lc, items, groups, lz, ln, lh) in enumerate(rows):
        row = outer[ri].subgridspec(3, 1, height_ratios=[lh, PH, 0.42], hspace=0.0)
        lax = fig.add_subplot(row[0]); lax.axis("off")
        hs = [Line2D([0], [0], color=COL[i["idx"] % 20], marker=MK[i["idx"] % 20], ms=MS, lw=1.15, label=i["label"]) for i in items]
        lax.legend(handles=hs, loc="center", ncol=lc, title=None, handlelength=1.5, columnspacing=1.2, labelspacing=0.25,
                   handletextpad=0.4, borderaxespad=0)
        lax.text(0.0, 1.0, rf"${lat[0]}\times{lat[2:]}$", transform=lax.transAxes, ha="left", va="top", fontsize=FG)
        sub = row[1].subgridspec(1, len(groups), wspace=0.32)
        for ci, g in enumerate(groups):
            ax = fig.add_subplot(sub[0, ci]); allc = []
            for ii in g:
                for si, (lam, y) in enumerate(((lz, items[ii]["y"][0]), (ln, items[ii]["y"][1]))):
                    draw(ax, lam, y, si, items[ii]["idx"]); allc.append(y)
            logx(ax, lz); ax.axhline(0, color="0.5", lw=0.5, zorder=1)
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
                ax.yaxis.get_offset_text().set_fontsize(FT)
            if ri == 2: ax.set_xlabel(r"$\lambda$")
            if ci == 0: ax.set_ylabel(r"$G^\star_{AB}$")
    fig.legend(handles=proxies(True), loc="lower center", ncol=2, handlelength=1.8, columnspacing=1.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT + "gab_combined.pdf"); plt.close(fig); print("gab", H)

if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["16", "17", "18", "19", "20", "10"]
    heis_cfg = {"16": ("2x4", "all_ops_2x4_heis", (7.0, 6.9), 3), "17": ("2x6", "all_ops_2x6_heis", (7.0, 8.25), 4),
                "18": ("3x4", "all_ops_3x4_heis", (7.0, 8.25), 4)}
    hub_cfg = {"19": ("hub2x2", "all_ops_2x2_hub", (7.0, 6.4)), "20": ("hub2x3", "all_ops_2x3_hub", (7.0, 8.5))}
    for w in which:
        if w in heis_cfg:
            lat, stem, size, lc = heis_cfg[w]; rows, hs = heis(lat, lc)
            save(rows_figure(rows, xlam, r"$\lambda$", size, hs, lc, int(np.ceil(len(hs) / lc))), stem)
        elif w in hub_cfg:
            key, stem, size = hub_cfg[w]; rows, hs = hub(key)
            save(rows_figure(rows, xU, r"$U/t$", size, hs, 3, int(np.ceil(len(hs) / 3))), stem)
        elif w == "10": gab()
