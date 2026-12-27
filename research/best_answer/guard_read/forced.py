import surpyval as sp,warnings,numpy as np
warnings.simplefilter("ignore")
import surpyval.univariate.parametric.optimised_fit as o
def yes(self): self.answer=True; return True
def run(f,k):
    try: m=f.fit(**k); return m.maximum,getattr(m,"_stopped_short","")
    except Exception as e: return type(e).__name__,str(e)[:110]
ages={"x":[3,3,4,20],"c":[1,-1,-1,-1],"tl":[0,0,0,18],"n":[11,33,13,11]}
flip={"x":[-3,-3,-4,-20],"c":[-1,1,1,1],"tr":[0,0,0,-18],"n":[11,33,13,11]}
one={"x":[5,6,9,2],"c":[1,1,1,-1],"tl":[4,4,8,0]}
K=dict(ages=ages,flip=flip,one=one,
 lev=dict(x=[2,4,6,9],c=[-1,-1,1,1]),lev2=dict(x=[6,9,2,4],c=[-1,-1,1,1]))
plain=o._BestExists.__call__
for n in ("Weibull","Logistic","LogLogistic","GumbelLEV","Gumbel","Normal","LogNormal","InverseGaussian"):
    for k,d in K.items():
        f=getattr(sp,n); o._BestExists.__call__=plain; a=run(f,d); o._BestExists.__call__=yes; b=run(f,d)
        print(n,k,a,"| forced:",b)
