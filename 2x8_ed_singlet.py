"""Singlet-sector ED for the anisotropic J1-J2 Heisenberg ladder/lattice (R rows x C cols, open BC).
H = Jx sum_horiz S.S + Jy sum_vert S.S + J2 sum_diag S.S (both diagonals of every plaquette), Jx=1, Jy=lambda.
Singlets are isolated by adding MU*S^2 (MU>0) in the Sz=0 sector; singlet-singlet gap = E1-E0 of the singlet spectrum.
usage: python ed_singlet.py R C J2 [nlam]   (site index = row*C + col)"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from itertools import combinations
R,C,J2=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); nlam=int(sys.argv[4]) if len(sys.argv)>4 else 51
N=R*C; idx=lambda r,c:r*C+c
hor=[(idx(r,c),idx(r,c+1)) for r in range(R) for c in range(C-1)]
ver=[(idx(r,c),idx(r+1,c)) for r in range(R-1) for c in range(C)]
dia=[p for r in range(R-1) for c in range(C-1) for p in ((idx(r,c),idx(r+1,c+1)),(idx(r,c+1),idx(r+1,c)))]
states=np.array([sum(1<<i for i in comb) for comb in combinations(range(N),N//2)],dtype=np.int64); states.sort()
D=len(states); look=np.full(1<<N,-1,dtype=np.int64); look[states]=np.arange(D)
def bond(i,j):
    bi=(states>>i)&1; bj=(states>>j)&1; diag=np.where(bi==bj,0.25,-0.25)
    rows=np.arange(D); m=bi!=bj; flip=states[m]^((1<<i)|(1<<j))
    off=sp.csr_matrix((np.full(m.sum(),0.5),(rows[m],look[flip])),shape=(D,D))
    return sp.diags(diag)+off
B={}
def Hbond(bs): 
    M=sp.csr_matrix((D,D))
    for b in bs: M=M+bond(*b)
    return M
Hx,Hy,Hd=Hbond(hor),Hbond(ver),Hbond(dia)
S2=sp.csr_matrix((D,D))
for i in range(N):
    for j in range(i+1,N): S2=S2+2*bond(i,j)
S2=S2+sp.identity(D)*(0.75*N)
MU=10.0
out=[]
for lam in np.logspace(np.log10(0.02),np.log10(50),nlam):
    H=Hx+lam*Hy+J2*Hd
    MUl=MU*(1+lam+J2); w,v=sla.eigsh(H+MUl*S2,k=3,which='SA',tol=1e-10)
    w=np.sort(w)
    # check singlet
    E=[ (v[:,k]@(H@v[:,k])) for k in range(3)]; s2=[v[:,k]@(S2@v[:,k]) for k in range(3)]
    order=np.argsort(E); E=np.array(E)[order]; s2=np.array(s2)[order]
    assert max(abs(s2))<1e-6,s2
    out.append((lam,E[0],E[1]-E[0],E[2]-E[0]))
    print("%.5f  E0=%.8f  gap_singlet=%.6f  gap2=%.6f"%out[-1],flush=True)
np.savetxt(f"singlet_{R}x{C}_J2_{J2}.csv",np.array(out),header="lambda E0 gap_singlet_singlet gap_second",delimiter=",")
a=np.array(out); i=a[:,2].argmin(); print("MIN singlet-singlet gap %.4f at lambda=%.4f; value at lambda=0.02: %.4f"%(a[i,2],a[i,0],a[0,2]))
