import sys,numpy as np,mpmath as mp,surpyval as sp,warnings,time; from autograd import grad; warnings.simplefilter("ignore"); sys.path.insert(0,"rest"); from gu3 import lf; r=np.random.default_rng([281228,24]); f=sp.AFT(sp.Gamma); W={}; side=0; print(sp.__file__[:22])
for i in range(1500):
    a=10**r.uniform(-4,1); e=r.uniform(-650,650); lb=r.uniform(-250,250)*np.log(10); T=r.uniform(-400,-250)*np.log(10) if i%2 else r.uniform(-300,1)*np.log(10); lx=T-e-lb
    if not -740<lx<700 or not abs(lb)<690: continue
    b,x=np.exp(lb),np.exp(lx); 
    if x==0: continue
    X=np.array([x,1.]); Z=np.array([[e],[0.]]); A,B=mp.mpf(a),mp.mpf(b)*mp.exp(mp.mpf(e)); F=lf(A,B,x); y=B*mp.mpf(x); out=not 2.3e-308<float(B)<1.7e308; under=float(mp.exp(mp.mpf(e))*mp.mpf(x))<2.3e-308
    w=dict(Hf=-mp.log1p(-F),hf=mp.exp(A*mp.log(B)-mp.loggamma(A)+(A-1)*mp.log(mp.mpf(x))-y)/(1-F),_log_ff_far=mp.log(F)); 
    for k,v in w.items():
        if not 1e-290<abs(v)<1e290: continue
        g=getattr(f,k)(X,Z,a,b,1.); q=float(abs(mp.mpf(float(g[0]))-v)/abs(v)) if np.isfinite(g[0]) else np.inf; K=(k,"rate out" if out else "","phi x under" if under else ""); W.setdefault(K,[0,0,None]); W[K][0]+=1
        if q>W[K][1]: W[K][1:]=[q,(a,b,x,e,float(g[0]),float(v))]
        g2=f.Hf(X[1:],Z[1:],a,b,1.) if k=="Hf" else None
        if k=="Hf" and g2[0]!=g[1]: side=max(side,abs(g2[0]/g[1]-1))
    if i%4==0 and not out and 1e-250<w["Hf"]<1e10:
        G=grad(lambda p:f.Hf(X[:1],Z[:1],p[0],np.e**0*p[1],p[2])[0])(np.array([a,b,1.])); d=mp.mpf(10)**-15; H=lambda u,v:-mp.log1p(-lf(A*(1+u),B*mp.exp(v),x)); t=[(H(d,0)-H(-d,0))/(2*d),(H(0,d)-H(0,-d))/(2*d)]; s=max(map(abs,t)); q=float(max(abs(G[0]*a-t[0]),abs(G[1]*b-t[1]),abs(G[2]-t[1]*e)/max(1,abs(e)))/s) if np.isfinite(G).all() else np.inf; K=("slope","","phi x under" if under else ""); W.setdefault(K,[0,0,None]); W[K][0]+=1
        if q>W[K][1]: W[K][1:]=[q,(a,b,x,e,G.tolist(),[float(z) for z in t])]
for k in sorted(W): print(k,W[k])
print("an ordinary row beside an extreme one moves by",side)
r=np.random.default_rng(1); x=r.gamma(2,1,100); c=(r.uniform(size=100)<.3)*1; Z=r.normal(size=(100,2))
for l,g in(("sf 1e6",lambda v=r.gamma(2,1,10**6):sp.Gamma.sf(v,2.,1.)),("sf 10",lambda:sp.Gamma.sf(x[:10],2.,1.)),("fit",lambda:sp.Gamma.fit(x,c=c)),("AFT",lambda:sp.GammaAFT.fit(x,Z=Z,c=c))):
    t=[]; 
    for _ in range(9): a=time.perf_counter(); g(); t.append(time.perf_counter()-a)
    print(l,round(1000*np.median(t),3),"ms",end="; ")
print()
