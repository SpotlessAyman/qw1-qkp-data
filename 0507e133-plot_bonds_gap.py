import pickle,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,FixedLocator,NullLocator
exec(open('regen_bonds_gap.py').read().split("H={")[0])  # rcParams
res=pickle.load(open('bonds_gap_data.pkl','rb'))
fig,axs=plt.subplots(2,3,figsize=(7.0,4.6),sharex=True)
for j,lat in enumerate(['2x4','2x6','3x4']):
    nh,nv=("leg","rung") if lat[0]=='2' else ("horizontal","vertical")
    a,b=axs[0,j],axs[1,j]
    for si,S in enumerate(res[lat]):
        ls='-' if si==0 else '--'
        for key,col,lab in (('h','#0072B2',nh),('v','#D55E00',nv),('d','#009E73','diagonal')):
            a.plot(S['lam'],S[key],ls,color=col,lw=1.1,label=lab if si==0 else None)
        b.plot(S['lam'],S['ns'],ls,color='k',lw=1.4 if si==0 else 1.4,label=rf"singlet–singlet, $J_2={0.5*si:g}$")
        b.plot(S['lam'],S['ay'],ls,color='0.5',lw=1.0,label=rf"lowest (any $S$), $J_2={0.5*si:g}$")
    a.set_title(rf"${lat[0]}\times{lat[2]}$")
    for ax in (a,b):
        ax.axvline(1,color='crimson',ls=':',lw=0.9); ax.set_xscale('log')
    b.set_yscale('log'); b.set_xlabel(r"$\lambda$")
    if lat=="3x4":
        b.set_ylim(0.3,5)
        b.yaxis.set_major_locator(FixedLocator([0.4,0.6,1,2,4])); b.yaxis.set_minor_locator(NullLocator())
        b.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
axs[0,0].set_ylabel(r"$\langle\mathbf{S}_i\cdot\mathbf{S}_j\rangle$ per bond"); axs[1,0].set_ylabel("gap")
from matplotlib.lines import Line2D
L=lambda c,ls='-',lw=1.2:Line2D([0],[0],color=c,ls=ls,lw=lw)
hs=[L('#0072B2'),L('#D55E00'),L('#009E73'),L('k',lw=1.6),L('0.5'),L('0.25'),L('0.25','--')]
ls=["leg / horizontal","rung / vertical","diagonal","gap to next singlet","gap to lowest excited state (any $S$)","$J_2=0$","$J_2=0.5$"]
fig.tight_layout(rect=(0,0.115,1,1))
fig.legend(hs,ls,loc='lower center',ncol=4,frameon=False,fontsize=7,handlelength=1.8,columnspacing=1.2,labelspacing=0.3)
fig.savefig('newfig/bonds_gap.pdf')
