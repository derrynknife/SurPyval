# where the branch says "no finite maximum" or "local maximum", or differs from the base: a hard look for a better member, and the law by integrals of my own
import sys,glob,pickle,collections,warnings,numpy as np; warnings.simplefilter("ignore"); sys.argv=sys.argv[:1]+sys.argv[1:]
import importlib.util; sp_=importlib.util.spec_from_file_location("gg1","../gg1.py"); G=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(G)
import surpyval as sp; from scipy.optimize import minimize; from surpyval.univariate.parametric.fitters import windowed_generalized_gamma as W
D=sp.GeneralizedGamma; A,B={},{}
for f in glob.glob("../gg1n_gg_*.pkl"): A.update(pickle.load(open(f,"rb")))
for f in glob.glob("../gg1n_ggb_*.pkl"): B.update(pickle.load(open(f,"rb")))
C=collections.Counter(); print(len(A),len(B))
for s in sorted(set(A)&set(B)): C[B[s][0][0]+" -> "+A[s][0][0]]+=1
for k,v in C.most_common(): print("  ",k,v)
K=sorted(set(A)&set(B)); print("seconds base %.0f new %.0f"%(sum(B[s][1] for s in K),sum(A[s][1] for s in K)),"slower by most",sorted([(round(A[s][1]-B[s][1],1),round(B[s][1],1),s) for s in K],reverse=True)[:6]); print("ratio >3 and >1 s:",[(s,round(B[s][1],2),round(A[s][1],2)) for s in K if A[s][1]>3*B[s][1]+1])
low=[(s,A[s][0][2]-B[s][0][2]) for s in K if A[s][0][2]<B[s][0][2]-1e-6]; print("lower than the base",len(low),low[:8],"higher",sum(A[s][0][2]>B[s][0][2]+1e-6 for s in K))
def hard(s,n=36):
    x,kw,w=G.data(s); d=sp.SurpyvalData(x if (kw["c"]==2).any() else x[:,0],**kw); r=np.random.default_rng([151,s]); v=np.log(np.asarray(d.x_o)); wide=np.ptp(v); f=lambda z:(lambda q: q if np.isfinite(q) else 1e300)(float(D._neg_ll_func(d,z[0],np.exp(min(z[1],40)),z[2],0.,0.,1.)))
    best=(np.inf,None); c=[]
    with np.errstate(all="ignore"):
        for i in range(400): z=[r.uniform(v.min()-wide,v.max()+wide),np.log(wide)+r.uniform(-4,2.5),r.choice([-1,1])*10**r.uniform(-2,1.7)]; c.append((f(z),z))
        c.sort(key=lambda q:q[0])
        for q,z in c[:n]:
            m=minimize(f,z,method="Nelder-Mead",options=dict(maxfev=900,xatol=1e-7,fatol=1e-10)); best=min(best,(m.fun,tuple(m.x)),key=lambda q:q[0])
    return d,-best[0],best[1]
bad=0; H=collections.Counter()
import time; end=time.time()+float(sys.argv[1])
for s in K[int(sys.argv[2])::4]:
    a,b=A[s][0],B[s][0]
    if time.time()>end: print("stopped at",s); break
    if not(a[0] in("no finite maximum","local maximum") or a[0]!=b[0]): continue
    if not np.isfinite(a[2]): H["no value",a[0]]+=1; continue
    d,top,at=hard(s); law=W.best_law(D,d); L=law.log_likelihood if law else -np.inf; H[a[0],"law known" if law else "no law"]+=1
    if a[0]=="no finite maximum" and top>max(a[2],L)+1e-5: bad+=1; print("BETTER MEMBER",s,"base",b[0],b[2],"new",a[0],a[2],"law",L,"hard look",top,at)
    if a[0]=="local maximum" and law and not L>a[2]+1e-6: print("LOCAL WITHOUT A HIGHER LAW",s,a[2],L)
    if a[0]=="local maximum" and top>a[2]+1e-5 and top>L+1e-5: print("local, and a member above both",s,"base",b[0],b[2],"new",a[2],"law",L,"hard",top)
    if b[0]=="verified" and a[0]!="verified": print("  lost verified",s,"->",a[0],"value",a[2],"base",b[2],"law %.9g"%L,law and law.kind,"hard %.9g"%top)
print("bad",bad,dict(H))
