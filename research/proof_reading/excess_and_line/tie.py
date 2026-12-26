import warnings,numpy as np,surpyval as sp
t=sp.RateTable([.125,.125],ages=[0,10])
def go(l,**a):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:m=sp.ExcessHazard.fit(rate_table=t,age=0.,**a);print(l,"|",m.maximum,m.maximum_gap if hasattr(m,"maximum_gap") else "",m.params,-m._neg_ll,getattr(m,"maximum_exists",None),[str(x.message)[:80] for x in w])
        except Exception as e:print(l,"|",type(e).__name__,str(e)[:120])
# group 0: one event, 8 units of time watched, 1/p = 8: its slope at a rate of 0 is exactly 0
go("tie, other above",x=[4.,4.,1.,1.,2.],Z=[0.,0,1,1,1],c=[0,1,0,0,0])
go("just below",x=[4.,4.01,1.,1.,2.],Z=[0.,0,1,1,1],c=[0,1,0,0,0])
go("just above",x=[4.,3.99,1.,1.,2.],Z=[0.,0,1,1,1],c=[0,1,0,0,0])
go("tie alone, no covariates",x=[4.,4.],Z=np.zeros((2,0)),c=[0,1])
