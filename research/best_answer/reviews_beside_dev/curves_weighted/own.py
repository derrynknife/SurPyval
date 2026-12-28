"""Weighted curves and incidences beside my own sums: variance by numerical influence (each weight moved) with the failures set aside held, and their counts by the page."""
import numpy as np,surpyval as sp,warnings; from fractions import Fraction as Q; warnings.simplefilter("ignore"); print(sp.__file__[:22])
def rows(j,ties,late,cts):
    r=np.random.default_rng([281228,40,j]); n=int(r.integers(2,14)); x=r.exponential(1,n); x=np.ceil(3*x) if ties else x; c=(r.uniform(size=n)<r.choice([0,.3]))*1; w=[np.exp(r.normal(0,1.2,n)),r.choice([1.,10.],n),np.ones(n),10.**r.uniform(-4,4,n)][j%4]; tl=np.where(r.uniform(size=n)<.4,x*r.uniform(size=n),0.) if late else np.zeros(n); m=r.integers(1,4,n) if cts else np.ones(n,int); e=r.integers(0,2,n)
    if not (c==0).any(): c[0]=0
    return x,c,w,tl,m,e
def curve(how,x,c,w,tl,e,A,scale):   # log S and F_k with failures set aside at fixed amounts: scale moves the weight of a unit in all but its own set-aside failure
    T=np.unique(x); L=0.; S=1.; F=np.zeros(2); o=[];f=[]
    for s in T:
        R=(tl<s)&(x>=s); D=R&(x==s)&(c==0); r=np.sum((w*scale)[R]); 
        o.append(None)
    return T
def byhand(how,x,c,w,tl,e):
    n=len(x); T=np.unique(x); V=np.zeros(n); cnt=0.; out=[]; S=1.; Fk=np.zeros(2); U=np.zeros((2,n)); LV=np.zeros(n); kept=[]; As=[]; FF=[]; SS=[]
    for s in T:
        R=(tl<s)&(x>=s); D=R&(x==s)&(c==0); m=D.sum(); r=w[R].sum(); d=w[D].sum(); Sp=S; hk=np.array([w[D&(e==k)].sum()/r if m else 0. for k in(0,1)]); add=np.zeros((2,n))
        if m:
            nob=m==R.sum(); a=D&((w>.5*(1+3e-9)*r)|nob); K=D&~a; dk=w[K].sum()
            # AJ influences (V before this time)
            for k in(0,1): add[k]=Sp*(((K&(e==k))*1.-R*w[K&(e==k)].sum()/r)/r+hk[k]*LV)
            if how=="KM":
                g=0 if nob else 1/(r*(r-d)); cnt+=np.inf if nob else 0; step=np.zeros(n) if nob else -(K*1.)/(r-d)+R*dk*g
            elif how=="NA": g=1/r**2; step=-(K*1.)/r+R*dk/r**2
            else:
                den=r-np.arange(m)*d/m; g=np.mean(den**-2.); step=-(K*1.)*r*g+R*dk*g
            cnt+=np.sum(w[a]**2)*g if g else 0; V=V+step; km=np.zeros(n) if nob else -(K*1.)/(r-d)+R*dk/(r*(r-d)); LV=LV+km
            S=0. if nob else S*(1-d/r)
            for i in np.flatnonzero(a): As.append((len(SS),i,Sp*w[i]/r,e[i]))
        if Sp>0: U=U+add; Fk=Fk+Sp*hk
        out.append(np.sum((w*V)**2)+cnt); kept.append(np.sum((w*U)**2,axis=1)); FF.append(Fk.copy()); SS.append(S)
    kept=np.array(kept).T; FF=np.array(FF).T
    for t,i,q,k0 in As:
        if t and SS[t-1]<=0: continue
        for t2 in range(t,len(T)):
            for k in(0,1): kept[k,t2]+=(q*((k==k0)-((FF[k,t2]-FF[k,t])/SS[t] if SS[t]>0 else 0)))**2
    return T,np.array(out),kept,FF
bad=0;N=0;na=0
for j in range(1200):
    x,c,w,tl,m,e=rows(j,j%3==1,j%5<2,j%7<2); q=np.repeat(np.arange(len(x)),m); 
    for how,f in(("KM",sp.KaplanMeier),("NA",sp.NelsonAalen),("FH",sp.FlemingHarrington)):
        T,v,_,_=byhand(how,x[q],c[q],w[q],tl[q],e[q]); M=f.fit(x,c=c,n=m,w=w,tl=tl); g=M.greenwood; N+=1; ok=np.allclose(g,v,rtol=1e-6,atol=1e-12,equal_nan=False); 
        if not ok: bad+=1; print("DIFF",how,j,len(x),g[:6],v[:6]) if bad<6 else 0
    ce=np.where(c==0,np.array(["a","b"])[e],None).astype(object)
    if len(set(ce[c==0]))==2:
        T,_,k,F=byhand("KM",x[q],c[q],w[q],tl[q],e[q]); C=sp.CompetingRisks.fit(x,ce,c=c,n=m,w=w,tl=tl); na+=1
        if not(np.allclose(C.cif_var,k,rtol=1e-6,atol=1e-11) and np.allclose(C.CIF,F,atol=1e-11)): bad+=1; print("DIFF AJ",j,C.cif_var[:,-3:],k[:,-3:]) if bad<9 else 0
print("fits",N,"incidences",na,"differ",bad)
