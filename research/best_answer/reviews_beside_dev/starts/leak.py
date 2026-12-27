import threading,numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import direct_shape as d
from surpyval.univariate.regression._no_maximum import baseline_start
f=lambda:sp.Weibull.fit([3,5,8.]).optimizer
try:
    with d.by_a_search(): raise ValueError
except ValueError: pass
print("after an error",f())
@d.by_a_search()
def rec(k): return f() if k==0 else rec(k-1)
print("nested",rec(3),"after",f())
got=[]
with d.by_a_search():
    t=threading.Thread(target=lambda:got.append(f())); t.start(); t.join(); print("a thread started inside",got,"here",f())
for g in (lambda:sp.WeibullPH.fit([1,2,3,4.],Z=[0,0,1,1],c=[0,0,1,1]),lambda:sp.WeibullPH.fit([1,2,3,4.,6],Z=[0,1,0,1,1]),lambda:sp.WeibullPH.fit([1,2,3,4.,6],Z=[0,1,0,1,1]).cb([2.],[0],method="bootstrap",n_boot=5)):
    try: g()
    except Exception as e: print(type(e).__name__)
    print("after a regression",f())
