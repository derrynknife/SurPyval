import sys
import numpy as np, resource, time, warnings
import surpyval.univariate.regression._fit_skeleton as sk
from sets import sample,M
which,k,rows=sys.argv[1:4]
a=sample(1,rows,100000,20,k!="LPO")
if which=="s": sk._without_a_search=lambda*_:None
r0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e3
t=time.perf_counter(); m=M[k].fit(a[0],a[1],c=a[2],n=a[3]); t1=time.perf_counter()-t; se=m.standard_errors()
print(which,k,rows,m.optimizer,m.maximum,"%.12g gap %.1e"%(m.neg_ll(),m.maximum_gap or -1),"s %.2f"%t1,"MB %.0f -> %.0f"%(r0,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e3),se[:3])
