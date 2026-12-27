import numpy as np,copy,warnings,surpyval as sp
from surpyval.univariate.parametric import _bootstrap as B
warnings.simplefilter("ignore"); real=B._solved_together
for nm,x,c in (("4 ages",[3.1,5.7,8.2,11.9],[0,0,0,1]),("5 ages",[2.3,4.4,6.1,9.7,12.2],[0]*5),("6 ages",[2.3,4.4,6.1,9.7,12.2,3.3],[0,0,1,0,0,0]),("10, half tied",[3,3,3,5,5,5,8,8,8,8],[0]*10)):
    m=sp.Weibull.fit(x,c=c); 
    for way,nw in ((real,"together"),(lambda *_:None,"one by one")):
        B._solved_together=way; mm=copy.deepcopy(m); b=mm.bootstrap(2000,random_state=1); d=b.params-m.params; near=np.abs(d)<1e-9*np.abs(m.params)
        print(nm,nw,"refits equal to the fit",near.sum(0),"below by rounding",((d<0)&near).sum(0),"above",((d>0)&near).sum(0),"exact",(d==0).sum(0),"| bca sf(5)",mm.cb([5.],method="bca",n_boot=2000,random_state=1).round(5).tolist(),"beta",np.round(mm.param_cb("beta",method="bca",n_boot=2000,random_state=1),5).tolist(),"percentile",np.round(mm.param_cb("beta",method="bootstrap",n_boot=2000,random_state=1),5).tolist())
