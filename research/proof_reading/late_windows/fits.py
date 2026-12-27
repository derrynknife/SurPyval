"""Fits with windows and late entries; every third data set with a unit that entered long after the others."""
import sys,json,time,warnings,numpy as np,surpyval as sp; from surpyval.univariate.competing_risks import ParametricCompetingRisks as P1,ParametricCompetingRisksRegression as P2
out=[]; L=["Weibull","Gumbel","LogNormal","LogLogistic","Normal"]
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20461510,i]); law=L[i%5]; reg=(i//5)%2; n=int(r.integers(10,30)); k=r.choice([1.5,4.]); T=np.c_[8*r.weibull(k,4*n),9*r.weibull(k,4*n)]; t=T.min(1); en=np.where(r.random(4*n)<.4,r.uniform(0,6,4*n),0.); ok=t>en; T,t,en=T[ok][:n],t[ok][:n],en[ok][:n]; m=len(t); e=np.where(T[:,0]<T[:,1],"A","B").astype(object); x=np.c_[t,t].round(2)+.01; c=np.zeros(m,int); u=r.random(m)
    w=u<.35; x[w,0]=np.maximum(np.floor(t[w]),en[w]); x[w,1]=np.floor(t[w])+1; c[w]=2; q=(u>.35)&(u<.5); c[q]=-1; q=u>.8; c[q]=1; e[q]=None; en=np.minimum(en,x[:,0]*.99); z=r.integers(0,2,m).astype(float)
    if i%3==0:
        far=float(r.choice([30,60,200])); kind=int(r.integers(3)); x=np.r_[x,[[far+.5]*2 if kind!=1 else [far+.1,far+.5]]]; c=np.r_[c,[[-1,2,-1][kind]]]; e=np.append(e,["A","B",None][kind] if kind<2 else None); en=np.r_[en,far]; z=np.r_[z,1.]
    if len(set(e)-{None})<2: continue
    t0=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: f=P2.fit(x,z[:,None],e,c=c,tl=en,model=sp.PH(getattr(sp,law))) if reg else P1.fit(x,e,c=c,tl=en,dist=getattr(sp,law)); rec=[f.maximum,float(f.neg_ll()),{a:np.asarray(b.params,float).tolist() for a,b in f.models.items()}]
        except Exception as z1: rec=[type(z1).__name__,None,str(z1)[:140]]
    out.append([i,law+(" PH" if reg else "")+(" late" if i%3==0 else ""),*rec,[str(v.message)[:120] for v in W if "fewer than" not in str(v.message)],time.time()-t0]); json.dump(out,open(sys.argv[1],"w"))
