import numpy as np, warnings
from fractions import Fraction as F
from surpyval.recurrent import JelinskiMoranda, GoelOkumoto, MusaOkumoto, LittlewoodVerrall
warnings.simplefilter("ignore")
def exact(x,T):
    x=[F(float(v)) for v in x]; T=F(float(T)); n=len(x); p=F(0);K=F(0)
    for i,v in enumerate(x): K+=i*(v-p); p=v
    K+=n*(T-p); return K-F(n-1,2)*T
def said(M,x,T):
    try: m=M.fit(list(x)+[T],c=[0]*len(x)+[1]); return "fit"
    except Exception as e: return "refused "+type(e).__name__
rng=np.random.default_rng(20261226)
bad=0;tot=0;first=None
for k in range(3000):
    n=int(rng.integers(2,7)); x=np.sort(rng.uniform(1,10,n))+float(rng.choice([0,100,1e6]))
    # T with sum(T-x) - (n-1)/2 T... K = nT - sum x ; tie at (n+1)/2 T = sum x
    T=2*x.sum()/(n+1)
    if T<=x[-1]: continue
    for j in (-2,-1,0,1,2):
        t=T
        for _ in range(abs(j)): t=np.nextafter(t,np.inf if j>0 else 0)
        s=exact(x,t); tot+=1
        from surpyval.recurrent.software import jelinski_moranda as jm
        st=jm._campaign(list(x)+[t],[0]*n+[1],False,least=1)[0]
        if s>0 and not st.finite:
            bad+=1
            if first is None or n<len(first[0]): first=(x,t,float(s))
print("JM refused with sign>0:",bad,"of",tot,first)
if first: print(said(JelinskiMoranda,first[0],first[1]))
