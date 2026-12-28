import pickle,numpy as np,collections; from scipy.optimize import minimize
S=""; A={}
for p in "01": A.update(pickle.load(open(S+f"tr1_tr{p}.pkl","rb")))
src=open(S+"tr1.py").read(); body=src[src.index("    r=np.random"):src.index("    for nm in(")]
R=[k for k in A if isinstance(A[k][0],str)]; print(collections.Counter((k[1],k[2],A[k][0][:40]) for k in R))
bad=[]
for k in R:
    if k[1]!="Weibull": continue
    g={"np":np,"s":k[0]}; exec("if 1:\n"+body,g); x,i,c=g["x"]/g["u"],np.array(g["i"]),np.array(g["c"])
    def V(q):
        v=[];e=[]
        for j in np.unique(i):
            a=x[i==j]; gp=np.diff(np.r_[0,a]); w=0.
            for m in range(len(a)):
                if m: w=q*a[m-1] if k[2]=="K1" else q*(w+gp[m-1])
                v.append(w); e.append(w+gp[m])
        return np.array(v),np.array(e)
    f=c==0; N=f.sum()
    def prof(q):
        v,e=V(q)
        def P(lb):
            b=np.exp(lb); T=e.max(); return -((b-1)*np.log(e[f]).sum()+N*np.log(b)-N*np.log(((e/T)**b-(v/T)**b).sum())-N*b*np.log(T))
        z=np.linspace(-4,4,161); w=[P(t) for t in z]; j=int(np.argmin(w)); return -min(w[j],minimize(P,z[j],method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-13)).fun)
    Q=np.r_[np.geomspace(1e-6,20,400)]; p=np.array([prof(q) for q in Q]); m=[(round(Q[t],4),round(p[t],5)) for t in range(1,399) if p[t]>p[t-1]+1e-9 and p[t]>p[t+1]+1e-9]
    if m: bad.append((k,m))
print("refused with a peak along q:",len(bad),*bad[:8],sep="\n")
