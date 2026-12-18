import glob, numpy as np, pandas as pd, itertools, matplotlib, time, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator
matplotlib.rcParams.update({"pdf.fonttype":42,"font.family":"serif","mathtext.fontset":"cm","font.size":7.5,"axes.linewidth":0.8,
  "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,"xtick.labelsize":7,"ytick.labelsize":7,"axes.labelsize":8,"axes.titlesize":8.5})
H={'2x4':('af30e0d9',2,4),'2x6':('0b89d9e9',2,6),'3x4':('74bed196',3,4)}
def bonds(R,C):
    ix=lambda r,c:r*C+c; X=[];Y=[];D=[]
    for r in range(R):
        for c in range(C):
            if c+1<C:X.append((ix(r,c),ix(r,c+1)))
            if r+1<R:Y.append((ix(r,c),ix(r+1,c)))
            if r+1<R and c+1<C:D+= [(ix(r,c),ix(r+1,c+1)),(ix(r,c+1),ix(r+1,c))]
    return X,Y,D
def ed(R,C,lams,J2):
    N=R*C; X,Y,D=bonds(R,C)
    states=[s for s in range(1<<N) if bin(s).count('1')==N//2]; idx={s:i for i,s in enumerate(states)}; n=len(states)
    def Psum(bl):
        M=np.zeros((n,n))
        for (i,j) in bl:
            for s in states:
                bi,bj=(s>>i)&1,(s>>j)&1
                t=s if bi==bj else s^((1<<i)|(1<<j))
                M[idx[t],idx[s]]+=1
        return M
    Hx,Hy,Hd=[0.5*Psum(b)-0.25*len(b)*np.eye(n) for b in (X,Y,D)]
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
res={};t0=time.time()
for lat,(h,R,C) in H.items():
    x=pd.read_excel(glob.glob(f'/mnt/user-data/project-docs/*/*{h}*')[0],sheet_name=None)
    res[lat]=[]
    for J2,sh in ((0.0,'Sweep_J2zero'),(0.5,'Sweep_J2nonzero')):
        s=x[sh]; lam=s['lambda'].astype(float).values
        g=ed(R,C,lam,J2)
        print(lat,J2,'max|anyS-xlsx gap|=',np.abs(g[:,1]-s['gap'].values).max(),f'{time.time()-t0:.0f}s',flush=True)
        res[lat].append(dict(lam=lam,h=s.iloc[:,3].values,v=s.iloc[:,4].values,d=s.iloc[:,5].values,ns=g[:,0],ay=g[:,1]))
import pickle;pickle.dump(res,open('bonds_gap_data.pkl','wb'))
