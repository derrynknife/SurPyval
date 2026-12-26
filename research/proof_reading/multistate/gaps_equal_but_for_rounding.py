"""Exact ties and equal gaps in floating point: Theorems 9, 10."""
import warnings, numpy as np
from fractions import Fraction
warnings.simplefilter("ignore")
bad=[(a,n,b,m) for n in range(1,60) for m in range(1,60) for a in range(0,n+1) for b in range(0,m+1) if Fraction(a,n)+Fraction(b,m)==1 and a/n+b/m!=1.0]
print("exact sum 1, float not 1:",len(bad),bad[:6], [x[0]/x[1]+x[2]/x[3] for x in bad[:3]])
from surpyval.multistate import PanelMultiState
from surpyval.multistate import _constant_rates as C, _two_way_proof as T
def visits(gaps):
    # gaps: (start time, end time, from, to, count), a unit for each
    x,i,s=[],[],[]; u=0
    for t0,t1,a,b,n in gaps:
        for _ in range(n): x+=[t0,t1]; i+=[u,u]; s+=[a,b]; u+=1
    return x,i,s
def fit(name,g):
    x,i,s=visits(g)
    try:
        m=PanelMultiState.fit(x=x,i=i,s=s,transitions=[("A","B"),("B","A")]) if True else None
        print(name,"|",m.maximum,m.maximum_exists,np.round(np.ravel(m.params),4),"LL",round(-m.neg_ll(),6),"|",m.maximum_check().why[:110])
    except Exception as e: print(name,"|",type(e).__name__,str(e)[:230])
if bad:
    b=[z for z in bad if z[0]/z[1]+z[2]/z[3]<1]; print(len(b),"below 1:",b[:3])
    if b:
        a,n,c,m=b[0]; fit("sum exactly 1",[(0,1,"A","B",a),(0,1,"A","A",n-a),(0,1,"B","A",c),(0,1,"B","B",m-c)])
# gaps of 0.1 to 0.2 and 0.2 to 0.3, and long ones
def two(k):
    return [(2*k,3*k,"A","A",2),(2*k,3*k,"B","B",2),(k,2*k,"A","B",9),(k,2*k,"B","A",9),(k,2*k,"A","A",3),(k,2*k,"B","B",3),(0,10*k,"A","A",2),(0,10*k,"A","B",2),(0,10*k,"B","B",2),(0,10*k,"B","A",2)]
fit("tenths",[(round(a,1) if 0 else a,b,p,q,n) for a,b,p,q,n in [(0.2,0.3,"A","A",2),(0.2,0.3,"B","B",2),(0.1,0.2,"A","B",9),(0.1,0.2,"B","A",9),(0.1,0.2,"A","A",3),(0.1,0.2,"B","B",3),(0,1.0,"A","A",2),(0,1.0,"A","B",2),(0,1.0,"B","B",2),(0,1.0,"B","A",2)]])
fit("ones",two(1))
