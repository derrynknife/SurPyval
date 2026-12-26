# InverseGaussian and Gamma with an offset: ages whose skewness is a hair on each side of 0
import warnings, surpyval as sp
from fractions import Fraction as F
warnings.simplefilter("ignore")
def third(x):
    x=[F(v) for v in x]; m=sum(x)/len(x); return float(sum((v-m)**3 for v in x))
for d in (1e-3,1e-6,1e-9,1e-12,2e-15,0,-2e-15,-1e-12,-1e-9,-1e-6):
    x=[1.,2.,3.,4.,5.,6.,7.+d]; line=f"{d:g} third moment {third(x):.2g}"
    for D in (sp.InverseGaussian,sp.Gamma):
        try: m=D.fit(x,offset=True); line+=f" | {D.name}: {m.maximum} {m.maximum_exists} gamma {m.gamma:.3g}"
        except Exception as e: line+=f" | {D.name}: {type(e).__name__}"
    print(line,flush=True)
# failures at the first age: 1 in 3 is the edge
for n in ((99999,200001),(100000,200000),(100001,200000)):
    x=[1.,2.,5.]; k=[n[0],n[1]//2,n[1]-n[1]//2]
    try: m=sp.InverseGaussian.fit(x,n=k,offset=True); print(k,m.maximum,m.maximum_exists)
    except Exception as e: print(k,type(e).__name__,str(e)[:120])
