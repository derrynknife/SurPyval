import warnings,numpy as np,surpyval as sp
warnings.simplefilter("ignore")
exec(open(__file__.replace("boot.py","spike.py")).read().split("for a,q,s in")[0])
from surpyval.utils.no_maximum import estimates_only
for a,q,s in (("Weibull",1,68),("Normal",2,77),("Gumbel",2,79)):
    x,Z,c=data(q,s); F=Fs[a]; m=F.fit(x,Z,c=c)
    with estimates_only(): e=F.fit(x,Z,c=c)
    print(a,q,s,"fit",np.round(m.params,3),round(m.neg_ll(),3),"| the same data as a refit",np.round(e.params,3),round(e.neg_ll(),3))
