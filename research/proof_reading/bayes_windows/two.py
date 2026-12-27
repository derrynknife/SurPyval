import sys; import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); from win import Law,truth
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
def ml(D,th,x,c,e,en): d=J.prepare(list("ABC"[:len(D)]),[getattr(sp,k) for k in D],np.array([x]),np.array([c]),np.ones(1),np.array([e],dtype=object),np.array([[en,np.inf]])); d.adapt(np.array(th)); return -float(J.neg_ll(np.array(th),d))
th=[2.3546,.2738,6.1956,.3699]; L=[Law("Gumbel",th[:2]),Law("Normal",th[2:])]; b=8.053632465378024; en=3.628; print("the row: other",ml(["Gumbel","Normal"],th,[b,b],-1,"B",en),"mine",truth(1,en,b,L)+float(sum(l.H(en) for l in L)),"cumulative hazard at entry",float(sum(l.H(en) for l in L)))
r=np.random.default_rng(3); n=bad=inf=0; ex=[]
for _ in range(3000):
    k=[str(v) for v in r.choice(["Weibull","Gumbel","Normal","LogNormal"],2)]; en=float(10**r.uniform(.2,1)); P=[]
    for q in k: s=10**r.uniform(.2,1.4); a=en*10**r.uniform(-.3,.4); P.append([a,s] if q=="Weibull" else [np.log(a),1.3/s] if q=="LogNormal" else [a,a/s])
    L=[Law(q,p) for q,p in zip(k,P)]; h=float(sum(l.H(en) for l in L)); 
    if not h<300: continue
    b=en*(1+10**r.uniform(-2,.5)); t=truth(1,en,b,L)+h; 
    if not t>-100: continue
    g=ml(k,sum(P,[]),[b,b],-1,"B",en); n+=1; w=not abs(g-t)<1e-4; bad+=w; inf+=not np.isfinite(g)
    if w: ex.append((round(t,3),round(g,3),round(h,1),k,np.round(sum(P,[]),3).tolist(),round(en,3),round(b,3)))
print(n,"late windows with a hazard under 300 at entry: off by over 1e-4",bad,"infinite",inf); [print("  true, other, hazard at entry",*v) for v in sorted(ex,key=lambda v:-v[0])[:6]]
# from which shape on are the Bayesian rows off
from surpyval.univariate.competing_risks.parametric._joint_bayes import JointCompetingRisksTarget as T
for s in (.003,.01,.02,.03,.05,.1): th=np.array([5.,s,8.,s]); a=(["A","B"],[sp.Weibull]*2,np.array([[3.,3.]]),np.array([-1]),np.ones(1),np.array(["A"],dtype=object),np.array([[0,np.inf]])); print("shape",s,"bayes",T(*a).log_lik(th[None])[0],"other",ml(["Weibull"]*2,th,[3.,3.],-1,"A",-np.inf))
