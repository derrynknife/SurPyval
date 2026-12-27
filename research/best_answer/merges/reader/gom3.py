"""Gompertz: what each of the three warnings would say by itself, where any speaks; and the height each names.  FIRST LAST"""
import sys,re,warnings,json,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from three import data
from collections import Counter
G=type(sp.Gompertz); o=G._warn_if_below_a_limit; parts=("_warn_if_below_the_limit_at_0","_warn_if_below_a_window_limit","_warn_of_steeper"); S=[]
def spy(self,d,res):
    said=[]
    for p in parts:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); r=getattr(self,p)(d,res)
        t=" ".join(str(q.message) for q in w); v=[float(x) for x in re.findall(r"log-likelihood (-?[\d.]+(?:e-?\d+)?)",t)]; said.append((bool(r),v[0] if v else None,t))
    S.append(said); return o(self,d,res)
G._warn_if_below_a_limit=spy; C=Counter()
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    if s%10 not in(0,8): continue
    k=data(s); S.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.Gompertz.fit(**k)
        except Exception as e: C["refused"]+=1; continue
    if not S or not any(q[0] for q in S[-1]): C["none speaks",m.maximum]+=1; continue
    q=S[-1]; h=[x[1] for x in q]; said=next(i for i,x in enumerate(q) if x[0]); top=max(v for v in h if v is not None); C["speaks",tuple(x[0] for x in q),"said",said,"is highest",h[said]>=top-1e-6,m.maximum,"exists",m.maximum_exists,"warnings",len(w)]+=1
    if h[said]<top-1e-6 or len(w)!=1: print(s,-m.neg_ll(),h,[x[2][:330] for x in q])
print(*sorted(map(str,C.items())),sep="\n")
