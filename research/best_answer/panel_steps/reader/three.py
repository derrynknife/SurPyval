"""0 -> 1 -> 2 with two laws all but the same and very fast: units seen in 2 later have the chance 1, so -log L is 0."""
import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.multistate import ParametricPanelMultiState as PP; from surpyval.multistate._panel_likelihood import ForwardPanelLikelihood as FL
from surpyval.utils.no_maximum import estimates_only
keep=[]; o=FL.__init__
def init(self,*a,**k): o(self,*a,**k); keep.append(self)
FL.__init__=init
with estimates_only(): PP.fit([0,5.,0,5.,0,3.,5.],[0,2,0,2,0,1,2],i=[0,0,1,1,2,2,2],transitions=[(0,1),(1,2)],dist=sp.Weibull)
keep.clear()
with estimates_only(): 
    try: PP.fit([0,5.,0,5.],[0,2,0,2],i=[0,0,1,1],transitions=[(0,1),(1,2)],dist=sp.Weibull)
    except Exception as e: print(type(e).__name__,e)
L=keep[-1]; r=np.random.default_rng(1); bad=[];n=0
for k in range(1500):
    al=10.**r.uniform(-16,-1); e=10.**r.uniform(-16,-8)*r.choice([-1,1]); b=1. if r.random()<.5 else r.uniform(.3,2); m=[sp.Weibull.from_params([al,b]),sp.Weibull.from_params([al*(1+e),b])]
    L.plan(m); v=float(L.neg_ll(m)); n+=1
    if abs(v)>1e-6: bad.append((v,al,e,b))
bad.sort(); print(n,"far from 0:",len(bad),bad[:4],bad[-3:])
