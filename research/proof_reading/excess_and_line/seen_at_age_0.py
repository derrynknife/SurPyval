"""Units seen at age 0, with a baseline that starts below 0, and covariates of many digits."""
import warnings, sys, numpy as np, surpyval as sp
from surpyval import NormalAH, GumbelAH, LogisticAH
def show(tag,F,x,c,Z,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=F.fit(x=x,c=c,Z=np.array(Z,float),**k)
        except Exception as e: print(tag,"|",type(e).__name__,str(e)[:300]); return None
    print(tag,"|",m.maximum,"| exists:",m.maximum_exists,"| LL",round(-m.neg_ll(),4),"|",np.round(m.params,3))
    try: print("     check:",m.maximum_check().why[:200], m.maximum_check().theorem if hasattr(m.maximum_check(),"theorem") else "")
    except Exception as e: print("    ",type(e).__name__)
    for q in w:
        if "highest" in str(q.message): print("     warns:",str(q.message)[:330])
    return m
O=[0,1]
# u = (-1, 0) is forced by the unit alive at 8; at the failure at 0, Z = (1, 1), it takes the hazard below 0
x=[0,1,2,3,5,5,4,8]; c=[0,0,0,0,0,0,1,1]
Z=[[1,1],O,O,O,O,[0,2],O,[1,0]]
for n,F in (("Normal",NormalAH),("Gumbel",GumbelAH),("Logistic",LogisticAH)): show("failure at 0, "+n,F,x,c,Z)
# found failed at 0: its chance is the baseline's before 0, whatever the coefficients
x=[0,1,2,3,5,5,4]; c=[-1,0,0,0,0,0,1]; Z=[[1.],[1],[2],[1],[1],[2],[1]]
for n,F in (("Normal",NormalAH),("Gumbel",GumbelAH),("Logistic",LogisticAH)): show("found failed at 0, "+n,F,x,c,Z)
x=[0,1,2,3,5,5,4,8]; c=[1,0,0,0,0,0,1,1]; Z=[[1,1],O,O,O,O,[0,2],O,[1,0]]
for n,F in (("Normal",NormalAH),("Gumbel",GumbelAH),("Logistic",LogisticAH)): show("running at 0, "+n,F,x,c,Z)
