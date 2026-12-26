# places_do_not_matter against the definition: may a failure of another cause lie in (xl, xr]?
import itertools,numpy as np
from surpyval.univariate.regression.proportional_hazards._concave_baseline import places_do_not_matter as f
inf=np.inf; ages=range(0,4); rows=[(l,r,k) for l in ages for r in ages if r>l for k in(0,1,-1)]+[(l,l,k) for l in range(1,4) for k in(0,1,-1)]+[(2,inf,-1)]+[(-inf,2,0),(-inf,1,1),(-inf,3,-1)]
grid=np.arange(-1,8)/2   # halves stand for the open gaps
def cells(l,r): return {float(t) for t in grid if (t==l if l==r else l<t<=r)}
bad=tot=0; ex=[]
for a in itertools.combinations_with_replacement(rows,3):
    xl,xr,k=(np.array(v,float) for v in zip(*a)); tot+=1
    d=[i for i in range(3) if xr[i]<inf]
    truth=not any(xl[i]!=xr[i] and (k[i]<0 or any(k[j]!=k[i] and cells(xl[j],xr[j])&cells(xl[i],xr[i]) for j in d if j!=i)) for i in d)
    if bool(f(xl,xr,k.astype(int)))!=truth: bad+=1; ex.append((a,truth))
print("places",tot,"differ",bad,ex[:4])
