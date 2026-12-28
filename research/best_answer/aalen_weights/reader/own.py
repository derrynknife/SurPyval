"""The weighted variance worked out by me in fractions, from the page (ties by the code's stated rule: X_i outside the span of the survivors), beside the fit."""
import sys,warnings,numpy as np,surpyval as sp; from sympy import Matrix,Rational as Q,zeros; warnings.simplefilter("ignore")
r=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2]); worst=[0,0]; seen=dict(alone=0,together=0,both=0,times=0); bad=0
for s in range(N):
    n=int(r.integers(4,10)); q=int(r.integers(1,3)); Z=r.integers(0,3,(n,q)) if r.random()<.6 else np.round(r.normal(size=(n,q))*4)/4
    x=r.integers(1,5,n) if r.random()<.5 else r.permutation(n)+1; w=np.round(np.exp(r.normal(size=n)*r.choice([0,1,2.5]))*16+1)/16; c=(r.random(n)<.25).astype(int); m=r.choice([1,1,2,3],n) if r.random()<.4 else np.ones(n,int)
    tl=np.where(r.random(n)<.3,np.maximum(x-r.integers(1,4,n),0),0) if r.random()<.4 else np.zeros(n)
    if (c==0).sum()==0: continue
    try: M=sp.AalenAdditive.fit(x,Z,c=c,n=m,w=w,tl=tl)
    except Exception as e: continue
    if np.isnan(M.B).any(): continue        # an aliased column
    X=[Matrix([1]+[Q(str(float(v))) for v in z]) for z in Z]; W=[Q(str(float(v))) for v in w]; psi=[zeros(q+1,1) for _ in X]; C=zeros(q+1,q+1); B=zeros(q+1,1); k=0
    for t in sorted(set(x[c==0])):
        R=[i for i in range(n) if tl[i]<t<=x[i]]; A=sum((int(m[i])*W[i]*X[i]*X[i].T for i in R),zeros(q+1,q+1))
        if A.det()==0: break
        I=A.inv(); g={i:W[i]*I*X[i] for i in R}; f=[i for i in R if x[i]==t and c[i]==0]; sv=[i for i in R if i not in f]
        dB=sum((int(m[i])*g[i] for i in f),zeros(q+1,1)); B+=dB; al=[i for i in f if (X[i].T*g[i])[0]>Q(1,2)]
        def out(i): 
            if not sv: return True
            G=Matrix.hstack(*[X[j] for j in sv]); return Matrix.hstack(G,X[i]).rank()>G.rank()
        tg=[i for i in f if i not in al and (X[i].T*dB)[0]>Q(1,2) and out(i)]; aside=al+tg; left=[i for i in f if i not in aside]
        d=sum((int(m[i])*g[i] for i in left),zeros(q+1,1))
        for i in R: psi[i]+=g[i]*((1 if i in left else 0)-(X[i].T*d)[0])
        for i in aside: C+=int(m[i])*g[i]*g[i].T
        V=C+sum((int(m[i])*psi[i]*psi[i].T for i in range(n)),zeros(q+1,q+1)); V=np.array(V,float); b=np.array(B,float).ravel()
        seen["times"]+=1; seen["alone"]+=bool(al); seen["together"]+=bool(tg); seen["both"]+=bool(aside and left)
        sc=max(1,np.abs(V).max()); e=np.abs(M._B_cov[k]-V).max()/sc; worst=[max(worst[0],np.abs(M.B[k]-b).max()/max(1,np.abs(b).max())),max(worst[1],e)]
        if e>1e-8: bad+=1; print("DIFFERS",s,t,e,x.tolist(),Z.tolist(),w.tolist(),c.tolist(),m.tolist(),tl.tolist()) if bad<4 else 0
        k+=1
    if k!=len(M.x): print("times",s,k,len(M.x))
print("worst B, V",worst,seen,"differ",bad)
