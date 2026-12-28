import re,sys,numpy as np,mpmath as mp,warnings,time,collections as C,surpyval as sp; from surpyval.univariate.parametric.fitters import direct_gamma as d; np.seterr(all="ignore"); mp.mp.dps=50
src=open("rest/many.py").read(); head=src.split("for i in range(4000):")[0]; gen=src.split("for i in range(4000):")[1].split("    a=x[f]")[0]
exec(head.split("def ll")[0]); 
def why(x,f,n):
    u,o=d._units_of(x,f,n)
    if not len(u.running): return "all failed",u.spread
    at=d._start(u)
    if d._look(u,at) is None: return "no look at the start",k
    e=d._climb(u,at,d._NEAR)
    if e is None: return "climb gave up",None
    a,s,l=e; g=d._short_by(u,a,s); 
    if g is None:
        K=np.exp(a[0]); sc=np.sqrt(s.one); mu=np.linalg.eigvalsh(s.H/np.outer(sc,sc))[0]; sl=np.linalg.norm(s.slope/sc); return "no gap",(float(K),float(mu),float(sl),float(5*sl/mu*500*max(1,K**-.5)))
    return "ok",g
def true(kk,b,x,f,n):
    kk,b=mp.mpf(kk),mp.mpf(b); return sum(mp.mpf(q)*((kk*mp.log(b)-mp.loggamma(kk)+(kk-1)*mp.log(v)-b*v) if g else mp.log(mp.gammainc(kk,b*mp.mpf(v),regularized=True))) for v,g,q in zip(x,f,n))
cnt=C.Counter(); w=0; lab=C.Counter(); shown=0; slow=0
for i in range(4000):
    exec("if 1:\n"+gen)
    a=x[f]; ok=a.min()<a.max() or x.max()>a.max()
    if i%4==0: r.normal(size=0)
    B=d.best_gamma(x,f,n)
    if B is None and ok:
        y=why(x,f,n); cnt[y[0],"k<.1" if k<.1 else "k>=.1"]+=1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); t=time.time()
            try: q=sp.Gamma.fit(x,c=1-f*1,n=n if n.max()%1==0 and all(n%1==0) else None,w=None if all(n%1==0) else n); L=q.maximum,q.optimizer
            except Exception as e: L=type(e).__name__,""
            t=time.time()-t; slow=max(slow,t)
        lab[y[0],"k<.1" if k<.1 else "k>=.1",L[0]]+=1
        if k>=.1 and shown<14: shown+=1; print(i,m,round(k,3),y,L,"x",x.tolist()[:5],"f",f.astype(int).tolist()[:5],"n",n.tolist()[:5])
    if B is not None and i%8==0 and B.params[0]<1e6 and m<=15:
        v=true(*B.params,x,f,n); e=float(abs(v-mp.mpf(B.log_likelihood))/max(1,abs(v),n.sum()))
        if e>w: w=e; print("level off by",e,i,B.params,float(v))
print(cnt); print(lab); print("level, at most",w,"slowest fallback",slow)
