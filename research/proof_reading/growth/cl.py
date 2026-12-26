import warnings,numpy as np; warnings.simplefilter("ignore")
from surpyval.recurrent import ChangePoint,CoxLewis
from surpyval.recurrent.parametric import _change_point_proof as P
from surpyval.recurrent.parametric.clocks import ChangeTimes
from surpyval.utils.recurrent_utils import handle_xicn
for x,end in (([16.98,20.39,20.63,23.57,28.45,28.96,29.06,30.56,30.87,36.28,39.04,39.78,39.89,46.71],50.),([9.15128,10.75417,12.88776,18.79493,21.91058,34.73572,36.98288,38.18086,48.56213],None)):
    c=[0]*len(x)+([1] if end else []); xx=x+([end] if end else []); T=end or x[-1]
    m=ChangePoint(CoxLewis).fit(xx,c=c); tau=m.change_point["tau"]; al,be,ra=m.params
    print("fit tau",tau,"alpha,beta,ratio",m.params,m.maximum,m.maximum_gap,"ll",-m.neg_ll())
    # my own log-likelihood: rate exp(alpha+beta W(t)) W'(t), W = t up to tau, tau+ratio (t-tau) after
    X=np.array(x); Wt=np.where(X<=tau,X,tau+ra*(X-tau)); WT=tau+ra*(T-tau)
    mine=np.sum(al+be*Wt+np.where(X<=tau,0,np.log(ra)))-(np.exp(al)*np.expm1(be*WT)/be if be else np.exp(al)*WT); print("mine",mine)
    d=handle_xicn(xx,c=c,as_recurrent_data=True); S=ChangeTimes(CoxLewis,d,m.params[:-1],m.params)
    print("stretches",S.stretches.tolist())
    at,limit,s,e,k=P._problem(CoxLewis,d,S.stretches,None)
    with np.errstate(all="ignore"):
        for sh in (0,1e-5): print("cover margin",P.cover(at,-m.neg_ll()-sh,1e-6,limit))
        i=np.flatnonzero(at.tau==tau); print("rows at tau",i, "a1,a2,n1,n2,rises",[(at.a1[j],at.a2[j],at.n1[j],at.n2[j],at.rises[j]) for j in i])
        v=abs(be)*(tau+ra*(T-tau)); print("v at the fit",v,"value there",P.value_at(P.Times(*(q[i] for q in at)),np.full(len(i),v)), "last",(at.n1+at.n2)[i]/np.minimum(at.a1,at.a2)[i])
# how much lower a log-likelihood is still "proven", and with the times as given
from surpyval.recurrent import GoelOkumoto
from surpyval.recurrent.parametric import _shape_cover as SC
for B,x,end in ((CoxLewis,[16.98,20.39,20.63,23.57,28.45,28.96,29.06,30.56,30.87,36.28,39.04,39.78,39.89,46.71],50.),):
    c=[0]*len(x)+[1]; d=handle_xicn(x+[end],c=c,as_recurrent_data=True); m=ChangePoint(B).fit(x+[end],c=c); S=ChangeTimes(B,d,m.params[:-1],m.params)
    for sh in (1e-3,.1,.5,.7): print("ll lowered by",sh,"->",P.prove_change(B,d,-m.neg_ll()-sh,S.stretches))
    old=P.times_of
    P.times_of=lambda X,s,e,ends,r: old(np.array(x),s,e,ends,r)
    print("with the times as given: at the fit",P.prove_change(B,d,-m.neg_ll(),S.stretches)," lowered 1e-5",P.prove_change(B,d,-m.neg_ll()-1e-5,S.stretches)); P.times_of=old
bad=tot=0
rng=np.random.default_rng(777)
for _ in range(4000):
    T=float(rng.choice([50.,100.,365.,1000.])); x=np.round(rng.uniform(0,T,10),2); tot+=10; bad+=int(np.sum(x/T*T!=x))
print("times that do not come back:",bad,"of",tot)
