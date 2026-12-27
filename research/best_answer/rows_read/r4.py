import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
g=np.random.default_rng(3); n=25; x=np.round(8*g.weibull(1.6,n)+1,1); c=(g.random(n)<.3).astype(int); tl=np.where(g.random(n)<.4,np.round(.4*x,1),-np.inf); w=g.integers(1,4,n)
A=sp.SurpyvalData(x,c=c,n=w,tl=tl); 
# cut each life at a place of its own
s=np.round(np.where(np.isfinite(tl),tl,0)+.5*(x-np.where(np.isfinite(tl),tl,0)),2); B=sp.SurpyvalData(np.r_[s,x],c=np.r_[np.ones(n,int),c],n=np.r_[w,w],tl=np.r_[tl,s])
L=lambda d,p=(6.,1.4):-sp.Weibull._neg_ll_func(d,*p,0,0,1.)
print("stays: likelihood",L(A)-L(B)); a,b=[getattr(sp,"KaplanMeier").fit(*[q for q in()],x=d.x,c=d.c,n=d.n,t=d.t) for d in(A,B)]; q=np.sort(x)[3:]; print("KM",np.abs(a.sf(q)-b.sf(q)).max(),"ages",len(a.x),len(b.x))
for h in("Kaplan-Meier","Nelson-Aalen","Blom"):
    try: print("MPP stays",h,[sp.Weibull.fit(x=d.x,c=d.c,n=d.n,t=d.t,how="MPP",heuristic=h).params for d in(A,B)])
    except Exception as e: print("MPP",h,repr(e)[:150])
# joined, with weights
u=g.uniform(.5,2,n); P=sp.SurpyvalData(x[:12],c=c[:12],n=w[:12],tl=tl[:12],w=u[:12]); Q=sp.SurpyvalData(x[12:],c=c[12:],n=w[12:],tl=tl[12:],w=u[12:]); J=P+Q
k=lambda d:d.n.sum()/np.sum(d.n*d.w); print("joined l/k",L(J)/k(J)-L(P)/k(P)-L(Q)/k(Q),"k",k(P),k(Q),k(J))
R=J.rescale_time(24.); m=(J._likelihood_counts()[J.c==0]).sum(); print("clock",L(R,(6/24.,1.4))-L(J)-m*np.log(24))
# numbers at risk of joined data
pa,pb=A,sp.SurpyvalData(x+.35,c=c,n=w,tl=tl+.35)
r=lambda d,t:sum(m for X,l,m in zip(d.x,d.tl,d.n) if l<t<=X); X,rr,dd=(pa+pb).to_xrd(); print("at risk of joined",max(abs(rr[i]-r(pa,t)-r(pb,t)) for i,t in enumerate(X)))
for how in("MPS","MSE","MOM"):
    d1=sp.SurpyvalData(x,n=w); 
    try: print(how,"clock",sp.Weibull.fit(x=d1.x,n=d1.n,how=how).params*np.array([1/24.,1]),sp.Weibull.fit(x=d1.x/24.,n=d1.n,how=how).params)
    except Exception as e: print(how,repr(e)[:100])
