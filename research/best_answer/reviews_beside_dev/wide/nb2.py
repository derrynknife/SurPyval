from ind import *; from scipy import stats
import inspect
x,c,tl,tr,Z=data("NegativeBinomial",0,"running+found","both some"); print(x.tolist(),c.tolist(),tl[:5],tr[:5])
def f(q,cl):  # PH: S(x)=S0(x)^e ; -1: failed by x; 1: after x; tl: x>tl ; tr: x<=tr
    r,p,e=np.exp(q[0]),special.expit(q[1]),np.exp(q[2]*Z); S=lambda t:np.where(t<0,1.,stats.nbinom.sf(np.maximum(t,0),r,p))**e
    F=lambda t:1-S(t); a=np.where(tl>-INF,F(np.where(tl>-INF,tl-1,0)),0.); b=np.where(tr<INF,F(np.where(tr<INF,tr,0)),1.)
    with np.errstate(all="ignore"): v=np.where(c==1,b-F(x),F(x)-a)/(b-a); return -np.sum(np.log(v)) if np.all(v>0) else 1e9
for nm,P in (("dev",[0.08127,5.551e-17,0.0]),("now",[1.102,.2649,.8278])): print(nm,[round(-f([np.log(P[0]),np.log(P[1]/(1-P[1])),s*P[2]],0),4) for s in (1,-1)])
r=np.random.default_rng(7); o=[]
for _ in range(80):
    m=minimize(f,[r.normal(0,2),r.normal(-3,4),r.normal()],args=(0,),method="Nelder-Mead",options=dict(maxiter=4000,maxfev=4000)); o.append((round(-m.fun,4),*np.round(m.x,3).tolist()))
o.sort(reverse=True); print(o[:3],sorted({q[0] for q in o})[-8:])
