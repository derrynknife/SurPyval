exec(open("dd4.py").read().split("J=lambda v")[0])
from scipy.optimize import minimize
Z=z[:,0]; f=.03; NM=dict(method="Nelder-Mead",options=dict(maxiter=20000,maxfev=20000,xatol=1e-9,fatol=1e-12))
H=lambda x,a,b:(x/a)**b+f*x; h=lambda x,a,b:b/a*(x/a)**(b-1)+f
def ph(q): a,b,e=np.exp(q[0]),np.exp(q[1]),np.exp(q[2]*Z); return -np.sum((c==0)*np.log(h(x,a,b)*e)-H(x,a,b)*e)
def aft(q): a,b,e=np.exp(q[0]),np.exp(q[1]),np.exp(q[2]*Z); return -np.sum((c==0)*np.log(h(x*e,a,b)*e)-H(x*e,a,b))
def mk2(way,fns):
    L=mk("later"); full=dict(log_sf=lambda x,*p:-L.Hf(x,*p),log_ff=lambda x,*p:anp.log(-anp.expm1(-L.Hf(x,*p))),log_hf=lambda x,*p:anp.log(L.hf(x,*p)),log_df=lambda x,*p:anp.log(L.hf(x,*p))-L.Hf(x,*p))
    if way=="later":
        for k in fns: setattr(L,k,full[k])
        return L
    M=mk("class"); T=type(M); return type("M",(T,),{k:(lambda v:lambda s,x,*p:v(x,*p))(full[k]) for k in fns})("Mine")
def dn(q): a,b=np.exp(q[0]+q[1]*Z),np.exp(q[2]+q[3]*Z); return -np.sum((c==0)*np.log(h(x,a,b))-H(x,a,b))
v=min((minimize(dn,[2.5,0,s,0],**NM) for s in (.3,.6,1)),key=lambda t:t.fun); print("written out",round(v.fun,4),v.x)
def pt(q): t,a,b=np.exp(q); F=-np.expm1(-H(x,a,b)); return -np.sum((c==0)*(np.log(t)+np.log(h(x,a,b))-H(x,a,b))-t*F)
for L,nm in ((sp.Weibull,"plain"),(mk2("class",()),"class, five functions"),(mk2("class",("log_sf","log_ff","log_hf","log_df")),"class, nine")):
    for n,f_ in (("Distributional",lambda:sp.Distributional(L).fit(x,z,c=c)),("PromotionTime",lambda:sp.PromotionTime(L).fit(x,c=c))):
        try: m=f_(); print(nm,n,round(float(m.neg_ll()),5),np.round(m.params,4),m.maximum, "" if n[0]=="D" else ("written out there",round(float(pt(np.log([dict(zip(m.dist.parameter_names,m.params))[k] for k in (m.dist.parameter_names[2],"alpha","beta")]))),4),m.dist.parameter_names))
        except Exception as e: print(nm,n,type(e).__name__,str(e)[:100])
