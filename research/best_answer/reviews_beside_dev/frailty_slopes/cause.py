"""CauseSpecificFrailty.gradient beside a 50-digit likelihood written from the model, and autograd."""
import sys, warnings, numpy as np, mpmath as mp
from autograd import grad
warnings.simplefilter("ignore")
from surpyval.recurrent import HPP, CoxLewis, CrowAMSAA, Duane
from surpyval.recurrent.competing_risks import CauseSpecificFrailty
from surpyval.recurrent.competing_risks.regression import _cause_frailty_engine as eng
mp.mp.dps=50
M=mp.mpf
def cif(d,p,x):
    if x==0: return M(0)
    if d is CrowAMSAA: return (x/p[0])**p[1]
    if d is Duane: return p[1]*x**p[0]
    if d is HPP: return p[0]*x
    return mp.e**p[0]*(x if p[1]==0 else mp.expm1(p[1]*x)/p[1])
def lii(d,p,x):
    if d is CrowAMSAA: return mp.log(p[1]/p[0])+(p[1]-1)*mp.log(x/p[0])
    if d is Duane: return mp.log(p[0]*p[1])+(p[0]-1)*mp.log(x)
    if d is HPP: return mp.log(p[0])
    return p[0]+p[1]*x
def nll(lik,at):
    h=lik.h; th=at[-1]; A=[M(0)]*len(h.items); ll=M(0)
    for d,(b,c),t,Z in zip(lik.dists,lik.parts,h.times,h.event_Z):
        p=at[b]; g=at[c]
        for x,z in zip(t,Z): ll+=lii(d,p,M(float(x)))+sum(M(float(a))*q for a,q in zip(z,g))
        for k in range(len(A)):
            s=float(h.start[k]); s=0. if not np.isfinite(s) else s
            A[k]+=(cif(d,p,M(float(h.end[k])))-cif(d,p,M(s)))*mp.exp(sum(M(float(a))*q for a,q in zip(h.Z[k],g)))
    for N,a in zip(h.N,A):
        if th==0: ll-=a
        else: ll+=sum(mp.log1p(j*th) for j in range(int(N)))-(int(N)+1/th)*mp.log1p(th*a)
    return -ll
def slope(lik,at):
    at=[M(float(v)) for v in at]; out=[]
    for j in range(len(at)):
        h=max(abs(at[j]),M(10)**-3)*M(10)**-14
        if at[j]==0 and j==len(at)-1:
            h=M(10)**-14; a=list(at); 
            f=[]
            for m in (0,1,2):
                a[j]=m*h; f.append(nll(lik,a))
            out.append((-3*f[0]+4*f[1]-f[2])/(2*h)); continue
        a=list(at);b=list(at);a[j]+=h;b[j]-=h
        out.append((nll(lik,a)-nll(lik,b))/(2*h))
    return np.array([float(v) for v in out])
P={CrowAMSAA:lambda r:[r.uniform(3,40),r.uniform(.4,3)],Duane:lambda r:[r.uniform(.4,2.5),r.uniform(.01,.3)],
   CoxLewis:lambda r:[r.uniform(-4,-1),r.choice([-.05,0.,1e-9,.03,r.normal()*.05])],HPP:lambda r:[r.uniform(.02,.4)]}
def data(r,kind):
    x=[];i=[];c=[];e=[];Z=[];tl=[]
    n=int(r.integers(3,9)); z=r.normal(size=(n,2)).round(1)
    for k in range(n):
        s={'plain':None,'zero':0.,'late':float(r.uniform(0,8))}[kind.split('+')[0]]
        end=(s or 0)+r.uniform(5,40); m=int(r.integers(0,6)) if k else 0
        t=np.sort(r.uniform((s or 0)+.01,end,m))
        if 'ties' in kind: t=np.ceil(t).clip(max=end)
        for v in t: x.append(v);i.append(k);c.append(0);e.append(['a','b'][int(r.integers(2))]);Z.append(z[k]);tl.append(s or 0)
        x.append(end);i.append(k);c.append(1);e.append(None);Z.append(z[k]);tl.append(s or 0)
    return dict(x=np.array(x),i=i,c=c,e=np.array(e,object),Z=np.array(Z),**({} if kind.startswith('plain') else dict(tl=np.array(tl))))
from surpyval.utils.recurrent_utils import handle_xicn
worst={}
r=np.random.default_rng(9100); bad=0
TH=[0,1e-13,1e-12,1e-11,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,.1,1,10,1e3,1e6]
for rep in range(int(sys.argv[1])):
    kind=['plain','zero','late','plain+ties','late+ties'][rep%5]
    d=data(r,kind)
    if len(set(v for v in d['e'] if v))<2: continue
    try: H=eng.CauseHistories(handle_xicn(**{k:v for k,v in d.items()},as_recurrent_data=True))
    except TypeError as q: print(q); raise
    ds=[list(P)[int(r.integers(4))] for _ in 'ab']
    lik=eng.CauseFrailtyLikelihood(H,ds)
    base=np.concatenate([np.r_[P[q](r),r.normal(size=2)*.5] for q in ds])
    for th in TH:
        at=np.r_[base,th]; g=lik.gradient(at); t=slope(lik,at); a=np.asarray(grad(lik)(at))
        den=np.maximum(abs(t),1e-3)
        w=worst.setdefault(th,[0,0,0,0])
        w[0]=max(w[0],np.max((abs(g-t)/den)[:-1])); w[1]=max(w[1],(abs(g-t)/den)[-1])
        w[2]=max(w[2],np.nanmax((abs(a-t)/den)[:-1])); w[3]=max(w[3],(abs(a-t)/den)[-1])
for th,w in worst.items(): print(f"theta {th:<8g} by hand: rest {w[0]:.1e} theta {w[1]:.1e} | autograd: rest {w[2]:.1e} theta {w[3]:.1e}")
