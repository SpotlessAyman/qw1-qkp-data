import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.size":7.5,"font.family":"serif","mathtext.fontset":"cm",
  "axes.linewidth":0.8,"xtick.direction":"in","ytick.direction":"in","xtick.labelsize":7,"ytick.labelsize":7,"axes.labelsize":7.5})
P=lambda f:glob.glob('/mnt/user-data/project-docs/*/*'+f)[0]
cols=["#0072B2","#009E73","#D55E00"]
labs=[("gs","ground-state pair"),("local","local generator"),("random","random direction")]
def make(df,lat,ks,out,kfmt):
    pts=sorted({(r.J2,r.pair_i) for r in df.itertuples()})
    fig,axs=plt.subplots(2,2,figsize=(7.0,4.9))
    w=0.26
    for ax,(J2,i) in zip(axs.flat,pts):
        sub=df[(df.J2==J2)&(df.pair_i==i)]; ymax=0;ymin=0
        for j,(kind,lab) in enumerate(labs):
            h=sub[sub.type==kind]
            if h.empty: continue
            q=h[[f"q{k}" for k in ks]].values; d=h[[f"d{k}" for k in ks]].values
            x=np.arange(len(ks))+(j-1)*w; m=q.mean(0)
            ax.bar(x,m,w,color=cols[j],label=f"{lab} (n={len(h)})")
            if len(h)>1: ax.errorbar(x,m,yerr=[m-q.min(0),q.max(0)-m],fmt="none",ecolor="k",elinewidth=0.8,capsize=1.5)
            ax.plot(x,d.mean(0),"k_",ms=6,mew=1.2)
            ymax=max(ymax,q.max(),d.mean(0).max()); ymin=min(ymin,q.min(),d.mean(0).min())
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([kfmt(k) for k in ks]); ax.axhline(0,color="gray",lw=0.5)
        ax.set_title(rf"${lat}$, $J_2={J2:g}$, $\lambda={sub.lam_mid.iloc[0]:.2f}$",fontsize=7.5)
        ax.set_ylim(min(ymin*1.1,0),ymax*1.55 if ymax>0 else 1)
        ax.legend(frameon=False,fontsize=6.5,loc="upper right")
    for ax in axs[:,0]: ax.set_ylabel(r"$q_k$ (bars), $d_k$ (ticks)")
    for ax in axs[1]: ax.set_xlabel("$k$")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
d4=pd.read_excel(P('qkp_null_2x4_results.xlsx'),sheet_name='null_draws')
d6=pd.read_excel(P('null_2x6_results.xlsx'),sheet_name='draws')
print(d4.type.unique(),d6.type.unique(),sorted({(a,b) for a,b in zip(d4.J2,d4.pair_i)}))
make(d4,r"2\times4",[2,4,6,8],"newfig/new_null_model.pdf",lambda k:f"$k={k}$")
make(d6,r"2\times6",[2,4,6,8,10,12],"newfig/null_model_2x6.pdf",lambda k:f"{k}")
