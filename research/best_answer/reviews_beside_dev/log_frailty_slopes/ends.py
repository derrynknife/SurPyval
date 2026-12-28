"""The profile's deviance at each moved end, by climbs of my own on the likelihood (its values are the same on both heads): z short of the critical one"""
import sys; sys.argv=['x','/dev/null','joint','0','1','0']; exec(open('lf/fits.py').read().split('if __name__')[0]); warnings.simplefilter('ignore'); np.seterr(all='ignore')
from scipy.optimize import minimize; from autograd import grad
for w,make in (('logn',logn),('joint',joint)):
    a,b=[{r['j']:r for r in pickle.load(open(f'lf/{w}.{q}.pkl','rb'))} for q in ('nf','rb')]
    for k in a:
        if k not in b or 'b' not in a[k]: continue
        todo=[(q,s,a[k]['b'][q][s],b[k]['b'][q][s]) for q in a[k]['b'] if not isinstance(a[k]['b'][q],str) and not isinstance(b[k]['b'][q],str) for s in(0,1) if np.isfinite(a[k]['b'][q][s]) and np.isfinite(b[k]['b'][q][s]) and abs(a[k]['b'][q][s]-b[k]['b'][q][s])>1e-8*max(abs(b[k]['b'][q][s]),1e-12)]
        if not todo: continue
        m=make(k)[0](); L=m._lik; P=np.asarray(a[k]['fit'][0],float); names=list(m.parameter_names); best=float(L(P))
        G=m._region() if hasattr(m,'_region') else None; c,_=G._lr_coords(); pos=[q for q in range(P.size) if c[q].kind=='log']; ith=[q for q in range(P.size) if 'theta' in names[q]]
        for q,s,u,v in todo:
            j=names.index(q); o=[h for h in range(P.size) if h!=j]; g=grad(L); out=[]
            for val in (u,v):
                def full(z):
                    t=np.empty(P.size); t[j]=val; t[o]=[y*y if h in ith else np.exp(y) if h in pos else y for y,h in zip(z,o)]; return t
                f=lambda z:(lambda r:r if np.isfinite(r) else 1e10)(float(L(full(z))))
                z0=np.array([np.sqrt(P[h]) if h in ith else np.log(P[h]) if h in pos else P[h] for h in o]); lo=1e99; r=np.random.default_rng(1)
                for q0 in range(4):
                    z=z0 if q0==0 else z0+.25*r.normal(size=z0.size)*np.maximum(abs(z0)*.3,.2)
                    for _ in range(5): y=minimize(f,z,method='Nelder-Mead',options=dict(maxiter=2500,maxfev=2500,xatol=1e-9,fatol=1e-11,adaptive=True)); z=y.x; 
                    lo=min(lo,y.fun)
                out.append(1.959963984540054-np.sqrt(max(2*(lo-best),0)))
            print(w,k,a[k]['d'],q,'lo hi'.split()[s],'new %.10g short %.1e | old %.10g short %.1e'%(u,out[0],v,out[1]),'move %.1e'%(abs(u-v)/abs(v)),flush=True)
