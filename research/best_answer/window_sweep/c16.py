import sys; sys.path.insert(0,".")
from sweep import *
import surpyval as sp, inspect
from surpyval import recurrent as rc
from surpyval.univariate.parametric import _bootstrap as bs
import types
def go(name,f,A,B,kind):
    r=[]
    for d in(A,B):
        try: r.append(f(d))
        except Exception as e: r.append(type(e).__name__+": "+str(e)[:170])
    if isinstance(r[0],str) or isinstance(r[1],str): print("refuses",name,kind,[q if isinstance(q,str) else "FITS" for q in r],flush=True)
    else: print("holds  " if np.allclose(r[0],r[1],rtol=1e-6,atol=1e-6,equal_nan=True) else "DIFFERS",name,kind,np.abs(np.asarray(r[0])-r[1]).max(),flush=True)
# bootstrap refits of the same resample: rows matched by their interval
for kind in("L","R"):
    A,B,Z=rows(kind,n=40)
    a,b=[sp.Weibull.fit(**d) for d in(A,B)]
    ra,rb=bs.resampling(a),bs.resampling(b)
    def key(m):
        d=bs._rows(m); x=np.asarray(d["x"],float); x=np.column_stack([x,x]) if x.ndim==1 else x; c=d["c"]; t=d["t"]
        lo=np.where(c==-1,t[:,0],x[:,0]); hi=np.where(c==1,t[:,1],x[:,1]); return np.lexsort((d["n"],t[:,1],t[:,0],hi,lo))
    ka,kb=key(a),key(b); g=np.random.default_rng(8); worst=0
    for _ in range(12):
        w=g.multinomial(len(ka),np.ones(len(ka))/len(ka)); ca=np.zeros(len(ka),int);cb=ca.copy(); ca[ka]=w; cb[kb]=w
        try: fa,fb=[r.refit(types.SimpleNamespace(counts=c)).model for r,c in((ra,ca),(rb,cb))]
        except AttributeError as e: print(e); break
        worst=max(worst,np.abs(np.asarray(fa.params)-fb.params).max())
    print("bootstrap refits of the same 12 resamples",kind,"worst parameter difference",worst,flush=True)
# growth models and splines: a count by x since the item's entry (left), after x up to the cut-off (right)
g=np.random.default_rng(3); st=np.round(g.uniform(1,3,8),1); rec=[];recB=[]
for k in range(8):
    t=np.sort(np.round(st[k]+g.uniform(.5,20,5),1))
    rec+=[(t[1],k,-1,3)]+[(q,k,0,1) for q in t[2:]]+[(24.,k,1,1)]
    recB+=[((st[k],t[1]),k,2,3)]+[((q,q),k,0,1) for q in t[2:]]+[((24.,24.),k,1,1)]
def mk(r): return dict(x=np.array([q[0] for q in r],float),i=np.array([q[1] for q in r]),c=np.array([q[2] for q in r]),n=np.array([q[3] for q in r]),tl=np.array([st[q[1]] for q in r]))
def find(nm):
    for M in(sp,rc):
        if hasattr(M,nm): return getattr(M,nm)
for nm in("InflectionS","RayleighDefects","YamadaDelayedS","SplineNHPP","TerminalMCF","HPP"):
    def f(d,nm=nm):
        m=find(nm).fit(**d); v=m.neg_ll() if hasattr(m,"neg_ll") and callable(m.neg_ll) else 0.
        return np.r_[v,np.ravel(m.cif([5.,10.,20.]) if hasattr(m,"cif") else m.mcf([5.,10.,20.]))]
    go(nm+" (count since entry)",f,mk(rec),mk(recB),"L")
A,B,Z=rows("L",n=40); G=Z[:,0]>np.median(Z[:,0]); A1=dict(A); B1=dict(B)
for nm in("gray_test","maxcombo_logrank","maxstat_logrank","pairwise_logrank","permutation_logrank","trend_logrank","pseudo_regression","pseudo_rmst","logrank","pseudo_cif"):
    f=getattr(sp,nm); ps=list(inspect.signature(f).parameters)
    def call(d,f=f,ps=ps):
        kw={k:v for k,v in d.items() if k in ps and k!="x"}
        for g_ in("Z","group","groups","gr"):
            if g_ in ps: kw[g_]=(Z[:,:1] if g_=="Z" and "pseudo" in nm else G.astype(int))
        if "e" in ps: kw["e"]=np.where(np.asarray(d["c"])==1,None,"a")
        for q,v in(("tau",6.),("tmax",6.),("horizon",6.),("times",[3.,6.]),("t",[3.,6.])):
            if q in ps and inspect.signature(f).parameters[q].default is inspect._empty: kw[q]=v
        m=f(d["x"],**kw); return np.ravel(getattr(m,"statistic",0.))
    go(nm,call,A,B,"L")
for d in("ExactEventTime","Binomial","FixedEventProbability"):
    go(d,lambda q,d=d:np.ravel(getattr(sp,d).fit(**q).params) if d=="ExactEventTime" else np.ravel(getattr(sp,d).fit_bayes(**q).params),A,B,"L")
