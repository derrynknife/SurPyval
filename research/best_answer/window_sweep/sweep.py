"""The same rows said twice: a censored life with the end of its own window (c = -1 with tl, c = 1 with tr), and the interval it is.
Both must give one log-likelihood at the same parameters, and one fit."""
import time,warnings,numpy as np
np.seterr(all="ignore"); inf=np.inf
def rows(kind,n=36,seed=5,disc=False,unit=1.0,plain=True):
    """kind: L (c=-1 with tl), R (c=1 with tr), LR. -> coded, as intervals, keep"""
    g=np.random.default_rng(seed); x=np.round(8*g.weibull(1.8,n)+1.5,1); c=np.zeros(n,int); tl=np.full(n,-inf); tr=np.full(n,inf)
    m=np.arange(n)
    if "L" in kind: k=m%4==0; c[k]=-1; tl[k]=np.round(x[k]*g.uniform(.2,.8,k.sum()),1); x[k]=x[k]+2
    if "R" in kind: k=m%4==1; c[k]=1; tr[k]=np.round(x[k]*g.uniform(1.3,2.5,k.sum()),1)
    k=m%6==2; tl[k]=np.round(x[k]*.4,1); k=m%12==3; c[k]=1; k=(m%12==7)&("L" in kind)&plain; c[k]=-1
    if disc: x,tl,tr=np.ceil(x),np.where(np.isfinite(tl),np.floor(tl),tl),np.where(np.isfinite(tr),np.ceil(tr)+1,tr)
    x,tl,tr=x*unit,tl*unit,tr*unit
    X=np.column_stack([x,x]); C=c.copy(); a=(c==-1)&np.isfinite(tl); X[a,0]=tl[a]; C[a]=2; b=(c==1)&np.isfinite(tr); X[b,1]=tr[b]; C[b]=2
    Z=np.column_stack([g.integers(0,2,n)*1.,g.normal(size=n).round(2)])
    A=dict(x=x,c=c); B=dict(x=X,c=C); w={}
    if np.isfinite(tl).any(): w["tl"]=tl
    if np.isfinite(tr).any(): w["tr"]=tr
    return {**A,**w},{**B,**w},Z
R=[]
def num(v):
    try: return np.atleast_1d(np.asarray(v,float)).ravel()
    except Exception: return np.array([np.nan])
def say(name,kind,verdict,note=""):
    R.append((name,kind,verdict,note)); print(f"{verdict:8s} | {name} | {kind} | {note}",flush=True)
def both(name,kind,f,A,B,tol=1e-4):
    """f(data) -> (model, [numbers of the fit], ll(params) or None, params or None)"""
    out=[]
    for d in(A,B):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: out.append(f(d))
            except Exception as e: out.append(e)
    a,b=out
    if isinstance(a,Exception):
        return say(name,kind,"refuses",f"{type(a).__name__}: {str(a)[:230]}"+("" if isinstance(b,Exception) else "  [as intervals: fits]"))
    if isinstance(b,Exception): return say(name,kind,"HALF",f"coded fits {np.round(num(a[1])[:4],5)}; as intervals refused: {type(b).__name__}: {str(b)[:160]}")
    na,nb=num(a[1]),num(b[1]); d=np.nan if na.shape!=nb.shape else np.nanmax(np.abs(na-nb)/np.maximum(1e-3+np.abs(nb),1e-12)) if na.size else 0
    s="";l=None
    if a[2] is not None and a[3] is not None:
        try:
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); l=[float(np.ravel(q[2](a[3]))[0]) for q in(a,b)]
            s=f"ll at the same parameters {l[0]:.8g} / {l[1]:.8g}; "
        except Exception as e: s=f"(ll at: {e!r:.90}) "
    same=(l is None or abs(l[0]-l[1])<=1e-7*max(1,abs(l[1])) or l[0]==l[1] or (np.isnan(l[0]) and np.isnan(l[1])))
    if np.isnan(d) and na.shape==nb.shape and np.all(np.isnan(na)==np.isnan(nb)): d=0
    if same and d<=tol: return say(name,kind,"holds",s+f"fit differs by {d:.1e}")
    say(name,kind,"DIFFERS",s+f"fit {np.round(na[:5],5)} / {np.round(nb[:5],5)}")
