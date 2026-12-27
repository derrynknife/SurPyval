import sys,numpy as np; sys.argv=["x"]; exec(open("../wt/exall.py").read().split('if __name__=="__main__"')[0])
def go(t,F,k,**o):
    t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=F.fit(**k,**o)
        except Exception as e: print(t,type(e).__name__,str(e)[:140]); return
    c=" ".join(str(m.maximum_check()).split()) if m.maximum=="verified" and "chk" in t else ""
    print(t,m.maximum,round(-float(m.neg_ll()),7),np.round(m.params,4).tolist(),None if m.maximum_gap is None else "%.1e"%m.maximum_gap,"other",[round(float(v.below),4) for v in getattr(m,"other_peaks",[])],"warn",[str(q.message)[:70] for q in w],"%.2fs"%(time.time()-t0),c[60:330])
part=0
for s in (2,6,10,30,46,50):
    k=data(s); name=list(E_)[(0,0,1,2,3)[(s//4)%5]]; go(f"chk {s} {name}",E_[name][0],k)
for s in (361,852,1245):
    k=data(s); name=list(E_)[(0,0,1,2,3)[(s//4)%5]]; F=E_[name][0]; z=k["Z"].shape[1]
    go(f"{s} center",F,k,center=True); go(f"{s} fixed coef",F,k,fixed={"coef_0":.3}); go(f"{s} fixed rate",F,k,fixed={"failure_rate":.5}); go(f"{s} init",F,k,init=[.3]+[.1]*z)
AL=sp.AcceleratedLife(sp.Exponential,sp.life_models.Power)
for s in range(0,80,4):
    r=np.random.default_rng([s,2422]); n=int(r.integers(4,12)); z=r.choice([1.,2.,3.,5.],n); x=np.round(r.exponential(4*z**r.normal()),3)+.01; tr=np.where(r.random(n)<.7,np.round(x*(1+10**r.uniform(-1,2,n)),3)+.01,np.inf); go(f"AL {s}",AL,dict(x=x,Z=z[:,None],tr=tr))
for n in (300,3000,30000):
    r=np.random.default_rng([n,3]); Z=r.normal(size=(n*3,2)); x=r.exponential(np.exp(-Z@[.5,-.3])); tr=r.uniform(.2,4,n*3); q=x<tr; go(f"big {q.sum()}",sp.ExponentialPH,dict(x=x[q],Z=Z[q],tr=tr[q])); go(f"big 1 cov",sp.ExponentialPH,dict(x=x[q],Z=Z[q,:1],tr=tr[q]))
