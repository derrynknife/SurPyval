"""Data with a real peak that is long and thin: two covariates that nearly agree,
a link and limits of the user's own.  python tail.py FIRST LAST"""
import sys,time,warnings,json,numpy as np,autograd.numpy as anp,surpyval as sp; from collections import Counter
def ratio(Z,*params): return anp.exp(anp.dot(Z,anp.array(params)))
def fit(D,lim,x,Z,c,n=None,phi=ratio):
    p=Z.shape[1]; f=sp.ProportionalHazardsFitter("limited",D,phi,"mine",phi_bounds=((-lim,lim),)*p,phi_param_map={f"beta_{j}":j for j in range(p)},phi_init=lambda Z:np.zeros(p))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(x,Z=Z,c=c,n=n); return m.maximum,float(m.neg_ll()),m.params[m.k_dist:],[str(v.message)[:80] for v in w]
        except Exception as e: return type(e).__name__,np.nan,None,[str(e)[:80]]
if __name__=="__main__":
    C=Counter(); shown=0
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        r=np.random.default_rng([seed,120]); n=int(r.choice([20,60,200])); D=("Exponential","Weibull","LogNormal")[seed%3]; h=10.**-r.uniform(1,5)
        z=np.round(r.normal(size=n),2); Z=np.c_[z,z+h*r.normal(size=n)]; x=np.round(10*r.weibull(1.5,n)*np.exp(-.4*z),2)+.1; c=(r.random(n)<.2)*1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: g=sp.PH(getattr(sp,D)).fit(x,Z=Z,c=c)
            except Exception as e: C["free refused"]+=1; continue
        lim=10.**r.integers(2,5)*max(1,3*np.max(np.abs(g.params[g.k_dist:])))
        a=fit(getattr(sp,D),lim,x,Z,c); C[(g.maximum,a[0],"%.0e"%10.**np.round(np.log10(h)))]+=1
        if g.maximum=="verified" and a[0]=="no finite maximum" and shown<4: shown+=1; print(seed,D,n,"apart %.1e"%h,"limit %.3g"%lim,"free",g.maximum,round(float(g.neg_ll()),8),g.params[g.k_dist:],"limits",a)
    for k,v in sorted(C.items(),key=str): print(v,k)
