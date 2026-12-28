"""For each nested bound end that moved: the profile deviance there, by my own many-start minimiser (z = sqrt)."""
import sys,pickle,warnings,numpy as np
from scipy.optimize import minimize
src=open('nf/fits.py').read(); sys.argv=['x','/dev/null','nested','0']; exec(src[:src.index("for rep in range(N)")])
warnings.simplefilter('ignore'); np.seterr(all='ignore')
a,b=[pickle.load(open(f'nf/nested.{q}.pkl','rb')) for q in ('nf','rb')]
from surpyval.recurrent.nested_frailty import _NestedGradient
short={'nf':[],'rb':[]}
for rep in range(42):
    f=nested(rep); x,y=a[rep],b[rep]
    if isinstance(x['fit'],str): continue
    todo=[]
    for k,p in x['b'].items():
        q=y['b'][k]
        if isinstance(q,str): continue
        for s in (0,1):
            if isinstance(p,str) or abs(p[s]-q[s])/max(abs(q[s]),1e-9)>1e-7: todo.append((k,s,None if isinstance(p,str) else p[s],q[s]))
    if not todo: continue
    m=f(); L=m._lik; names=list(m.param_names if hasattr(m,'param_names') else m.parameter_names); P=np.asarray(m._p(),float); K=L.k; best=float(L(P))
    pos=[j for j in range(P.size) if (j<K and type(L.dist).__name__.lower().find('lewis')<0)]; var=[K,K+1]; r2=np.random.default_rng(1)
    def prof(j,v):
        o=[q for q in range(P.size) if q!=j]; out=np.inf
        up=lambda u:np.array([np.exp(t) if q in pos else t*t if q in var else t for t,q in zip(u,o)])
        dn=np.array([np.log(P[q]) if q in pos else np.sqrt(P[q]) if q in var else P[q] for q in o])
        def g(u):
            t=np.empty(P.size); t[j]=v; t[o]=up(u)
            try: z=float(L(t))
            except Exception: return 1e10
            return z if np.isfinite(z) else 1e10
        for q in range(7):
            u0=dn if q==0 else dn+r2.normal(size=dn.size)*.4+(.3 if q%2 else 0)*np.array([w in var for w in o])
            s=minimize(g,u0,method='Nelder-Mead',options=dict(maxiter=4000,maxfev=4000,xatol=1e-9,fatol=1e-11,adaptive=True)); s=minimize(g,s.x,method='Nelder-Mead',options=dict(maxiter=4000,maxfev=4000,xatol=1e-9,fatol=1e-12)); out=min(out,s.fun)
        return np.sqrt(max(2*(out-best),0))
    for k,s,p,q in todo:
        j=names.index(k); zc=1.959963984540054
        z1=prof(j,p) if p is not None else np.nan; z2=prof(j,q) if np.isfinite(q) else np.nan
        print(rep,k,'lo hi'.split()[s],'branch',p,'short by %.1e z'%(zc-z1),'| before',q,'short by %.1e z'%(zc-z2),'nll diff',flush=True)
