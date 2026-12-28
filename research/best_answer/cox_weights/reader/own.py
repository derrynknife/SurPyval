"""The weighted curve's variance worked out one unit, one time, one Efron step at a time from the page; and Theorem 1 by refits.  SEED N"""
import sys,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
r=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2]); W=0; T1=0; cnt=dict(times=0,aside=0,partial=0,tied=0,clusters=0,skipped=0); bad=[]
def own(x,Z,c,n,w,tl,meth,b,cl=None):
    M=len(x); eta=np.exp(Z@b); e=w*eta; p=Z.shape[1]; ts=np.unique(x[c==0]); K=len(ts); U=np.zeros((M,p)); I=np.zeros((p,p)); a=np.zeros((M,K)); L=0; H=np.zeros(K); B=np.zeros((K,p)); cv=np.zeros(K); cur=np.zeros(M); bs=np.zeros(p); cc=0.; full=np.zeros(M); F=np.zeros((M,K))
    for k,t in enumerate(ts):
        R=(tl<t)&(x>=t); d=R&(x==t)&(c==0); m=n[d].sum(); S0=(n*e)[R].sum(); D0=(n*e)[d].sum(); S1=(n*e)[R]@Z[R]; D1=(n*e)[d]@Z[d]; S2=(Z[R]*(n*e)[R][:,None]).T@Z[R]; D2=(Z[d]*(n*e)[d][:,None]).T@Z[d]
        wbar=(n*w)[d].sum()/m; steps=np.arange(m)/m if meth=="efron" else np.zeros(1); mult=wbar if meth=="efron" else wbar*m
        own_=e/S0>.5+1e-9; al=d&(own_|(S0-D0<=1e-9*S0)); st=d&~al; cnt["times"]+=1; cnt["aside"]+=al.any(); cnt["partial"]+=al.any() and st.any(); cnt["tied"]+=m>1
        frac=(n*w)[st].sum()/(n*w)[d].sum()
        g=0.; 
        for f in steps:
            Sk=S0-f*D0; E=(S1-f*D1)/Sk; h=mult/Sk; H[k:]+=h; B[k:]+=h*E; V2=(S2-f*D2)/Sk-np.outer(E,E); I+=mult*V2
            share=R*1.-f*d
            U+=(d/len(steps))[:,None]*(Z-E)-(share*eta*h)[:,None]*(Z-E)
            cur+=st*w/len(steps)/Sk-share*e*h*frac/Sk; full+=d*w/len(steps)/Sk-share*e*h/Sk
            g=g+w/len(steps)/Sk
        cc+=np.sum(n[al]*g[al]**2); a[:,k]=cur; F[:,k]=full; cv[k]=cc
    D=w[:,None]*np.linalg.solve(I,U.T).T
    return ts,H,B,a,F,D,cv,I,U
for s in range(N):
    M=int(r.integers(6,16)); p=int(r.integers(1,3)); Z=r.integers(0,2,(M,p)).astype(float) if r.random()<.4 else np.round(r.normal(size=(M,p)),2); x=(r.integers(1,7,M) if r.random()<.6 else r.permutation(M)+1).astype(float); c=(r.random(M)<.25).astype(int); n=r.choice([1,1,2,4],M) if r.random()<.4 else np.ones(M,int); w=np.round(np.exp(r.normal(size=M)*r.choice([0,.7,2])),3)+.01; tl=np.where(r.random(M)<.4,x-r.integers(1,5,M),0.) if r.random()<.4 else np.zeros(M); tl=np.maximum(tl,0.)
    meth=str(r.choice(["efron","breslow"]))
    try: m=sp.CoxPH.fit(x,Z,c=c,n=n,w=w,tl=tl,tie_method=meth); b=np.asarray(m.beta if hasattr(m,"beta") else m.params,float); q=m._curve_parts(None)
    except Exception as ex: cnt["skipped"]+=1; continue
    if not np.isfinite(b).all() or np.abs(b).max()>8 or getattr(m,"maximum","") in("no finite maximum",): cnt["skipped"]+=1; continue
    ts,H,B,a,F,D,cv,I,U=own(x,Z,c,n.astype(float),w,tl,meth,b)
    if np.linalg.cond(I)>1e6 or np.abs((n*w)@U).max()>1e-6: cnt["skipped"]+=1; continue
    z0=r.normal(size=p); qv=z0*H[:,None]-B; V=np.exp(2*z0@b)*(((a+D@qv.T)**2*n[:,None]).sum(0)+cv)
    from surpyval.univariate.regression.proportional_hazards._curve_variance import cumulative_hazard_se as CS
    ce=np.asarray(m._center()); se=CS(q,ts,np.tile(z0,(len(ts),1)),np.full(len(ts),(z0-ce)@b),ce,np.asarray(m.covariance() if callable(getattr(m,'covariance',None)) else m.robust_covariance()))
    cbS=np.asarray(m.cb(ts,Z=z0,bound_type='log')); SS=np.exp(-np.exp(z0@b)*H); want=SS*np.exp(-1.959963984540054*np.sqrt(V)); T1=max(T1,np.max(np.abs(cbS[:,0]-want)))
    e=np.max(np.abs(se**2-V)/np.maximum(V,1e-12)); W=max(W,e)
    if e>1e-6: bad.append((s,meth,e,x.tolist(),c.tolist(),n.tolist(),w.tolist(),tl.tolist(),b.tolist(),(se**2).tolist(),V.tolist()))
    if s%5==0 and (n==1).all():      # the whole influence (nothing set aside) by refits
        j=int(r.integers(M)); h=1e-4; O=[]
        for sg in(1,-1):
            ww=w.copy(); ww[j]*=np.exp(sg*h); mm=sp.CoxPH.fit(x,Z,c=c,w=ww,tl=tl,tie_method=meth); O.append(mm.Hf(ts,Z=z0))
        dd=(np.ravel(O[0])-np.ravel(O[1]))/(2*h); T1=max(T1,np.max(np.abs(dd-np.exp(z0@b)*(F[j]+qv@D[j])))/(1+np.abs(dd).max()))
print("variance: worst relative",W,cnt,"Theorem 1 by refits: worst",T1,"bad",len(bad)); [print(*b) for b in bad[:2]]
