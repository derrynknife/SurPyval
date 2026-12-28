# each fit of the branch beside my own search of the life with q further out, and beside dev
import warnings, pickle, collections, sys; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp; from scipy.optimize import minimize
S=""; src=open(S+"rp1.py").read(); body=src[src.index("    r=np.random"):src.index("    for nm in L:")]
def data(s):
    g={"np":np,"s":s}; exec("if 1:\n"+body,g); return np.array(g["x"],float),np.array(g["i"]),np.array(g["c"])
A,B={}, {}
for p in "01": A.update(pickle.load(open(S+f"rp_rp{p}.pkl","rb"))); B.update(pickle.load(open(S+f"rp_rpd{p}.pkl","rb")))
K=[k for k in A if k in B]; print(len(K),"time",round(sum(A[k][1] for k in K)),round(sum(B[k][1] for k in K)))
lab=lambda v:v[:60] if isinstance(v,str) else v[1]
print("labels moved:",*collections.Counter((k[1],k[2],lab(A[k][0]),"was",lab(B[k][0])) for k in K if lab(A[k][0])!=lab(B[k][0])).most_common(),sep="\n  ")
print("estimates moved",[(k,A[k][0][:3],B[k][0][:3]) for k in K if not isinstance(A[k][0],str) and not isinstance(B[k][0],str) and A[k][0][2]!=B[k][0][2]][:5])
def ll(x,i,c,D,mod,q,th):
    tot=0
    with np.errstate(all="ignore"):
        for j in np.unique(i):
            a=x[i==j]; f=c[i==j]==0; g=np.diff(np.r_[0,a]); v=0.; 
            for m in range(len(a)):
                if m: v=q*a[m-1] if mod=="K1" else q*(v+g[m-1])
                u_=v+g[m]; tot+=(D.log_df(u_,*th)-D.log_sf(u_,*th) if f[m] else 0)-(-D.log_sf(u_,*th)+D.log_sf(v,*th))
    return float(tot) if np.isfinite(tot) else -1e300
wrong=[];missed=[];n=0
for k in K:
    v=A[k][0]
    if k[0]%1000>=int(sys.argv[2]) or k[0]//1000!=int(sys.argv[1]): continue
    if isinstance(v,str) or k[2]=="ARA" or k[1]=="Exponential": continue
    q,*th=v[2]
    if not q>1: continue
    x,i,c=data(k[0]); D=getattr(sp,k[1]); th=np.array(th); lg=np.array([True,True]) if k[1] in("Weibull","Gamma","LogLogistic") else np.array([False,True])
    to=lambda t:np.where(lg,np.log(np.abs(t)),t); bk=lambda z:np.where(lg,np.exp(z),z); n+=1
    here=ll(x,i,c,D,k[2],q,th); best=-1e300; z=to(th)
    for f in(3,300):
        for _ in range(2): r=minimize(lambda z:-ll(x,i,c,D,k[2],q*f,bk(z)),z,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=300)); z=r.x
        best=max(best,-r.fun)
    if v[1]=="no finite maximum" and best<here-1e-6: wrong.append((k,round(q,3),here,best))
    if v[1] in("not proven","verified") and best>here+1e-6: missed.append((k,round(q,3),here,best,lab(B[k][0])))
print(n,"with q above 1; called a run-off though lower further out:",len(wrong),*wrong[:10],sep="\n  "); print("called fine though higher further out:",len(missed),*missed[:12],sep="\n  ")
