import warnings, numpy as np, mpmath as mp, surpyval as sp, time
from fractions import Fraction as Fr
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.univariate.parametric import _edge_laws as el
warnings.simplefilter("ignore"); mp.mp.dps=60
def said(d,x,c,n,**o):
    a=read_data(getattr(sp,d),sp.SurpyvalData(x,c,n),**o)
    return "refused" if a.refusal else "to beat" if a.limit else "a maximum"
print("A. one step with units running before it")
def exact_excess(groups):
    # groups: age -> (found failed by it, running at it); first with failures is m
    m=min(a for a,(f,r) in groups.items() if f)
    tot=sum(f+r for f,r in groups.values()); a,d=groups[m]
    c=sum(f for g,(f,r) in groups.items() if g>m); e=sum(r for g,(f,r) in groups.items() if g>m)
    v=Fr(a,a+d); w=Fr(c,c+e)
    if v>w: v=w=Fr(a+c,a+c+d+e)
    # slope of mass in (g_k,g_k+1]: rows failed by >= g_{k+1}; running at <= g_k
    ages=sorted(groups); out=[]
    for k in range(len(ages)+1):
        s=Fr(0)
        for j,g in enumerate(ages):
            f,r=groups[g]
            if j>=k: s+= f/(v if g==m else w) if f else 0
            else: s+= Fr(r) if g<m else r/(1-v) if g==m else r/(1-w)
        out.append(s-tot)
    return max(out)
for n in (10**7,10**8,10**9,10**10):
  for R in (0,1,7):
    for name,sh in (("rising",[(n,n+1),(n+1,n+2),(n+2,n+3)]),("falling",[(n+2,n+3),(n+1,n+2),(n,n+1)])):
        g={2.:sh[0],3.:sh[1],5.:sh[2]}
        if R: g[1.]=(0,R)
        x,c,k=[],[],[]
        for a,(f,r) in sorted(g.items()):
            if f: x+=[a];c+=[-1];k+=[f]
            if r: x+=[a];c+=[1];k+=[r]
        ex=exact_excess(g)
        print(n,"running before:",R,name,"best slope above total: %.3g"%float(ex),"->",said("Weibull",x,c,k,lfp=True), "" if (ex<=0)or said("Weibull",x,c,k,lfp=True)!="refused" else "  <== FALSE REFUSAL")
