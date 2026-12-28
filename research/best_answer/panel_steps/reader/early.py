"""Three states, 0 -> 1 or 0 -> 2 and nothing after: the chance of each by the grid, against the integral in log t (40 digits)."""
import sys,warnings,numpy as np,mpmath as mp,surpyval as sp; warnings.simplefilter("ignore"); mp.mp.dps=30
from surpyval.multistate import parametric_panel as M, ParametricPanelMultiState as PP; from surpyval.multistate._panel_likelihood import ForwardPanelLikelihood as FL
keep=[]; o=FL.__init__
def init(self,*a,**k): o(self,*a,**k); keep.append(self)
FL.__init__=init
def lik(st):      # two units seen at 0 and 5
    keep.clear(); t=[0,5.,0,5.]; PP._likelihood
    from surpyval.multistate import _panel_likelihood as pl
    return t
import scipy.integrate as si
t=[0.,5.,0.,5.]; s=[0,1,0,2]; i=[0,0,1,1]
try:
    from surpyval.utils.no_maximum import estimates_only
    with estimates_only(): PP.fit(t,s,i=i,transitions=[(0,1),(0,2)],dist=sp.Weibull)
except Exception as e: print(type(e).__name__,e)
L=keep[-1]; print(type(L).__name__,len(keep))
def exact(a1,b1,a2,b2):      # P(0->1 by 5): integral over y=log t of h1 S
    H=lambda y:mp.exp(b1*(y-mp.log(a1)))+mp.exp(b2*(y-mp.log(a2))); Y=mp.log(5); f=lambda y:b1*mp.exp(b1*(y-mp.log(a1)))*mp.exp(-H(y))
    pts=[mp.log(a1)-60/b1,mp.log(a1)-6/b1,mp.log(a1),mp.log(a1)+4/b1,mp.log(a2)-6/b2,mp.log(a2),mp.log(a2)+4/b2,Y]; pts=sorted({min(p,Y) for p in pts}); return mp.quad(f,pts,maxdegree=8),mp.exp(-H(Y))
r=np.random.default_rng(5); res=[]
for k in range(int(sys.argv[1])):
    z=10.**r.uniform(-250,.4) if r.random()<.6 else 10.**r.uniform(-24,-14); a1=z; a2=z*10.**r.choice([r.uniform(-1,1),r.uniform(-4,4),r.uniform(-.1,.1)]); b1,b2=10.**r.uniform(-1.3,1.7,2)
    p1,p0=exact(a1,b1,a2,b2); want=[p1,1-p1-p0,p0]
    if min(want[0],want[1])<1e-12: continue
    m=[sp.Weibull.from_params([a1,b1]),sp.Weibull.from_params([a2,b2])]
    try: L.plan(m); g=float(L.neg_ll(m))
    except Exception as e: res.append((99.,type(e).__name__,a1,b1,a2,b2)); continue
    # three units: one each
    w=-(mp.log(want[0])+mp.log(want[1]))
    res.append((float(abs(g-w)),g,float(w),a1,b1,a2,b2))
x=[q for q in res if q[0] is not None]; x.sort(key=lambda q:-q[0]); print(len(res),len(x)); [print(*q) for q in x[:12]]
