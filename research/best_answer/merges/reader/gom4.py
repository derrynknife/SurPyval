"""The one warning of a Gompertz beside every limit that could be named.  FIRST LAST"""
import sys,re,warnings,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from three import data
from collections import Counter
from surpyval.univariate.parametric.fitters.windowed_gompertz import gompertz_has_maximum
G=type(sp.Gompertz); o=G._warn_if_below_a_limit; S=[]; C=Counter(); num=lambda t:[float(x) for x in re.findall(r"log-likelihood (-?[\d.]+(?:e-?\d+)?)",t)]
def spy(self,d,res):
    h=[]; f=self._window_limit_above(d,res); h.append(None if f is None else (f[0].log_likelihood,f[1]))
    for p in (self._warn_if_below_the_limit_at_0,self._warn_of_steeper):
        with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); p(d,res)
        h.append(num(str(w[0].message))[0] if w else None)
    S.append(h); return o(self,d,res)
G._warn_if_below_a_limit=spy
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    if s%10 not in(0,8): continue
    k=data(s); S.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.Gompertz.fit(**k)
        except Exception: C["refused"]+=1; continue
    if not S or not any(v is not None for v in S[-1]): C["none due",m.maximum,len(w)]+=1; continue
    h=S[-1]; top=max(v for v in (h[0] and h[0][0],h[1],h[2]) if v is not None); t=str(w[0].message); none=bool(h[0] and h[0][1]); ok=(len(w)==1,abs(num(t)[0]-top)<1e-5*max(1,abs(top)),("no maximum on this data" in t)==none); C["due",ok]+=1
    if not all(ok): print(s,h,t[:300])
print(*sorted(map(str,C.items())),sep="\n")
