import warnings,collections; import numpy as np, surpyval as sp
from surpyval.univariate.parametric.fitters import _truncated_maximum as tm
from scipy.special import log_expit
def go(tag,D,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=D.fit(**k); print(tag,m.maximum,m.params,m.maximum_exists,[str(v.message)[:90] for v in w])
        except Exception as e: print(tag,type(e).__name__,str(e)[:420])
go("at entry",sp.Logistic,x=[2,3,4,9],tl=2)
go("at entry all but one",sp.Logistic,x=[2,2,2,9],tl=2)
go("early",sp.Logistic,x=[2.5,3,4,9],tl=2)
go("early LL",sp.LogLogistic,x=np.exp([2.5,3,4,9]),tl=np.exp(2.))
go("one age",sp.Logistic,x=[5,5,5],tl=2)
go("one age + running before",sp.Logistic,x=[5,5,4],c=[0,0,1],tl=2)
go("offset",sp.LogLogistic,x=np.exp([2.5,3,4,9]),tl=np.exp(2.),offset=True)
go("fixed mu",sp.Logistic,x=[2.5,3,4,9],tl=2,fixed={"mu":1.})
go("lfp",sp.LogLogistic,x=[2.5,3,4,9,9],c=[0,0,0,0,1],tl=2,lfp=True)
go("w",sp.Logistic,x=[2.5,3,4,9],tl=2,w=[.5,.5,.5,.5])
go("MPS",sp.Logistic,x=[2.5,3,4,9],tl=2,how="MPS")
go("huge offset",sp.Logistic,x=np.array([2.5,3,4,9])+1e9,tl=2+1e9)
print(sp.fit_best([2.5,3,4,9],tl=2).dist.name if hasattr(sp,"fit_best") else "")
# seed 70431: own best over the place at each slope, against the word; both laws
rng=np.random.default_rng(70431); C=collections.Counter()
for k in range(1500):
    m=int(rng.integers(2,12)); l=float(rng.choice([.5,3,-7])); t=rng.weibull(rng.choice([.4,1,2.5]),m)*rng.choice([.01,1,30])+1e-3; ran=rng.random(m)<rng.choice([0,.5]); ran[0]=False; n=rng.integers(1,5,m)
    x=l+t; tt=x-l
    rows=tm.truncated_rows(sp.Logistic,sp.SurpyvalData(x,ran.astype(int),n=n,tl=l)); w,a0=tm.one_entry_came(rows,False)
    one=np.all(tt[~ran]==tt.max())
    H=n[~ran].sum()/(n@tt); W=lambda a:(n*np.where(ran,1,2)*np.exp(-a*tt)).sum()
    if w=="": C["none said"]+=1; continue
    # curve G(a) with v=log Q any number: slope along the path at a0 and far out
    def along(a):
        lo,hi=-700.,50.
        for _ in range(200):
            v=(lo+hi)/2; z=np.exp(v)*np.expm1(np.minimum(a*tt,600)); g=n[~ran].sum()-(n*np.where(ran,1,2)*z/(1+z)).sum()
            lo,hi=(v,hi) if g>0 else (lo,v)
        z=np.exp(v)*np.expm1(np.minimum(a*tt,600)); return n[~ran].sum()/a+(n*~ran*tt).sum()-(n*np.where(ran,1,2)*tt*(z+np.exp(v))/(1+z)).sum()
    g0=along(a0); truth="late" if g0>0 else "early"
    C[(w,truth,bool(one))]+=1
    if w!=truth: print("!!",k,w,truth,H/a0-1)
    if abs(W(a0)/n.sum()-1)>1e-9: print("a0",k)
print(C)
