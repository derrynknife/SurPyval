"""Two real peaks of an ExpoWeibull made level but for some 1e-6 to 1e-5 by the counts: is the higher one the fit? (The counts are tuned by each row's own log-likelihood at the two peaks.)"""
import pickle,sys,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); sys.path.insert(0,"mp"); from shp import exact; from surpyval.univariate.parametric import _solved_shapes as Z; from surpyval import SurpyvalData
D=sp.ExpoWeibull; kind=Z._family(D); done=0
def tops(lo,hi,n):
    sc=Z.rows_of(D,SurpyvalData(xl=lo,xr=hi,n=n))
    with np.errstate(all="ignore"): t=[u for u in Z._humps(kind,sc) if u[2]>0 and -7<u[1][0]<14]
    return [np.array(kind.params(sc,u[1]),float) for u in sorted(t,key=lambda u:u[1][0])]
for nm,lo,hi,n0,diff,a,b in pickle.load(open("mp/lvl3.pkl","rb")):
    n=(np.asarray(n0)*3000).astype(int); each=lambda p:np.array([exact(nm,p,lo[i:i+1],hi[i:i+1],[1]) for i in range(len(lo))])
    for it in range(25):
        t=tops(lo,hi,n)
        if len(t)<2: break
        L,H=each(t[0]),each(t[-1]); P=H-L; v=float(P@n)
        if abs(v)<3: break
        i=int(np.argmax(abs(P)*n)); s=int(np.clip(round(-v/P[i]),-n[i]//6,n[i]//6)); n[i]+=s if s else -int(np.sign(v*P[i]))
    if len(t)<2: print("lost a peak",len(lo)); continue
    top=abs(H@n); lowest=-.8e-9*top; print("rows",len(lo),"difference",v,"value",top,"looked for",(lowest,-3e-6),flush=True)
    r=np.random.default_rng(1); m=None; A=np.arange(-3000,3001)
    for _ in range(40000):
        i,j=r.choice(len(lo),2,replace=False); k=r.integers(-300,300,len(lo))*(r.uniform(size=len(lo))<.3); w=v+k@P+A*P[i]; B=np.round((lowest/2-w)/P[j]); z=w+B*P[j]; q=np.flatnonzero((z>lowest)&(z<-3e-6)&(abs(B)<3000))
        for x in q[:2]:
            c=n+k; c[i]+=A[x]; c[j]+=int(B[x])
            if (c<1).any(): continue
            t2=tops(lo,hi,c)
            if len(t2)<2: continue
            u=float((each(t2[-1])-each(t2[0]))@c)
            if lowest<u<-2e-6: m=c; break
            v0=u
        if m is not None: break
        if _>60 and len(q)==0 and _%2000==0: print("  .",_)
    if m is None: print("  not tuned"); continue
    M=D.fit(xl=lo,xr=hi,n=m,solve=True); S=D.fit(xl=lo,xr=hi,n=m); e=lambda p:repr(exact(nm,p,lo,hi,m)); print("LEVEL: the larger shape is lower by",-u,"| fit",M.maximum,M.maximum_gap,M.params.tolist(),e(M.params),"| all",[(o.params.tolist(),o.below_best,e(o.params)) for o in M.solution.optima],"| plain",S.maximum,S.params.tolist(),e(S.params)); print("  rows",lo.tolist(),hi.tolist(),m.tolist(),flush=True); done+=1
    if done>1: break
