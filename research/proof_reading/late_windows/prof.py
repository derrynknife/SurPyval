import sys,time,numpy as np
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
NN=[0,0]; TT=[0.]
if hasattr(J,"far_rows"):
    fr,wo=J.far_rows,J.without
    def f(*a):
        t=time.time(); v=fr(*a); NN[0]+=1; NN[1]+=bool(v.any()); TT[0]+=time.time()-t; return v
    J.far_rows=f
s=J._search
def ss(data,init,*a):
    t=time.time(); c=list(NN); r=s(data,init,*a); print("search",round(time.time()-t,1),"s, likelihoods",NN[0]-c[0],"with far rows",NN[1]-c[1],"start",np.round(init,3),"end",None if r is None else (r.maximum,r.neg_ll,np.round(r.theta,3).tolist()),flush=True); return r
J._search=ss
rd=round
sys.argv=["fits","/dev/null",sys.argv[1],str(int(sys.argv[1])+1)]; exec(open("fits.py").read()); print(rec[:3]); print("far_rows itself",float(TT[0]),"s")
