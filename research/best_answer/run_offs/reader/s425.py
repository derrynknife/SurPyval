import sys,warnings; sys.argv=["x"]; exec(open("../wt/backpeak.py").read().split('if __name__=="__main__"')[0])
k,_=data(425); print({x:np.asarray(v).tolist() for x,v in k.items()}); f,d=model(k,"GumPH"); q=b[(425,"GumPH")]; u=coords("GumPH",q[4]); print("own at answer",-f(u),"dev",a[(425,"GumPH")][2:5])
r=np.random.default_rng([425,11]); R=sorted((minimize(f,u*r.uniform(-.2,1.3,4)+r.normal(size=4)*3,method="Nelder-Mead",options=dict(maxiter=6000,maxfev=6000,xatol=1e-9,fatol=1e-12,adaptive=True)) for _ in range(80)),key=lambda z:z.fun)
for z in R[:4]+R[20:22]+R[50:51]: print(-z.fun,z.x)
v=R[0].x
for _ in range(5): z=climb(f,v+r.normal(size=4)*.2); v=z.x; print(" on",-z.fun,v)
from surpyval.univariate.regression import _rare_groups as G
import surpyval as sp
from surpyval.univariate.parametric.fitters._truncated_maximum import best_limit
D=sp.SurpyvalData(x=k["x"],c=k["c"],n=k["n"],tl=k.get("tl"),tr=k.get("tr")); D.add_covariates(k["Z"])
for t in (False,True):
    w=G.rare_groups("Proportional Hazard",sp.Gumbel,D,q[4],thorough=t); print("limit of some groups, thorough",t,w)
w=G.rare_groups("Proportional Hazard",sp.Gumbel,D,a[(425,"GumPH")][4],thorough=True); print("from dev's answer",w); print("own law",best_limit(sp.Gumbel,D))
