exec(open("dd4.py").read().split("J=lambda v")[0])
from scipy.optimize import minimize
Z=z[:,0]; f=.03; NM=dict(method="Nelder-Mead",options=dict(maxiter=20000,maxfev=20000,xatol=1e-9,fatol=1e-12))
H=lambda x,a,b:(x/a)**b+f*x; h=lambda x,a,b:b/a*(x/a)**(b-1)+f
def ph(q): a,b,e=np.exp(q[0]),np.exp(q[1]),np.exp(q[2]*Z); return -np.sum((c==0)*np.log(h(x,a,b)*e)-H(x,a,b)*e)
def aft(q): a,b,e=np.exp(q[0]),np.exp(q[1]),np.exp(q[2]*Z); return -np.sum((c==0)*np.log(h(x*e,a,b)*e)-H(x*e,a,b))
R={k:minimize(g_,[2.5,.6,0],**NM) for k,g_ in (("PH",ph),("AFT",aft))}
print({k:(round(v.fun,5),np.exp(v.x[:2]).round(4),v.x[2].round(4)) for k,v in R.items()})
def mk2(way,fns):
    L=mk("later"); full=dict(log_sf=lambda x,*p:-L.Hf(x,*p),log_ff=lambda x,*p:anp.log(-anp.expm1(-L.Hf(x,*p))),log_hf=lambda x,*p:anp.log(L.hf(x,*p)),log_df=lambda x,*p:anp.log(L.hf(x,*p))-L.Hf(x,*p))
    if way=="later":
        for k in fns: setattr(L,k,full[k])
        return L
    M=mk("class"); T=type(M); return type("M",(T,),{k:(lambda v:lambda s,x,*p:v(x,*p))(full[k]) for k in fns})("Mine")
for L,nm in ((sp.Weibull,"plain"),(mk2("later",()),"later, five functions"),(mk2("class",()),"class, five functions"),(mk2("later",("log_sf","log_ff","log_hf","log_df")),"later, nine"),(mk2("class",("log_sf","log_ff","log_hf","log_df")),"class, nine")):
    for n in ("PH","AFT"):
        m=getattr(sp,n)(L).fit(x,Z=z,c=c); print(nm,n,round(float(m.neg_ll()),5),np.round(m.params,4),m.maximum)
    m=L.fit(x,c=c); print("   one sample",round(float(m.neg_ll()),5),"mean",m.mean(),"qf(.5)",m.qf(.5),"sf(qf)",m.sf(m.qf(.5)),"cb lr",m.cb([5.],method="lr"))
