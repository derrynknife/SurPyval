import sys,time,warnings; warnings.simplefilter("ignore"); import numpy as np; np.seterr(all="ignore")
from gen import *; r=np.random.default_rng(8101); t0=time.time(); W={}; n=0; T={}; bad=[]
while time.time()-t0<70:
    law=list(LAWS)[n%3]; n+=1; D=data(r,law,p=int(r.integers(0,3))); 
    if not len(D[5]): continue
    L=LAWS[law](D[0],*D[1:]); C=30; N=len(L.n)
    c0=r.normal(size=(C,N))*r.choice([1,5,20]); w=np.exp(r.normal(size=(C,N))*2); lo,hi=c0-w*r.random((C,N)),c0+w*r.random((C,N))
    b0=np.exp(r.normal(size=C)*1.5); b1=b0*np.exp(r.exponential(size=C)); z=r.random(C); b0=np.where(z<.15,0,b0); b1=np.where((z>.15)&(z<.25),np.inf,b1)
    inf=r.random((C,N)); lo2=np.where(inf<.08,-np.inf,lo); hi2=np.where(inf>.92,np.inf,hi)
    A=L.slope_ranges(lo2,hi2,b0,b1)
    for _ in range(25):
        u=r.random((C,N)); u=np.where(r.random((C,N))<.3,np.round(u),u); m=lo+u*(hi-lo); m=np.where(np.isinf(lo2),m-r.exponential(size=(C,N))*20,m); m=np.where(np.isinf(hi2),m+r.exponential(size=(C,N))*20,m)
        v=r.random(C); v=np.where(r.random(C)<.3,np.round(v),v); bb=np.where(np.isinf(b1),b0+r.exponential(size=C)*30,b0+v*(b1-b0)); bb=np.maximum(bb,1e-9)
        sm,sb=L.slopes(m,bb[:,None])
        for nm,x,a,z2 in (("mu",sm,A[0],A[1]),("b",sb,A[2],A[3])):
            ok=np.isfinite(x)&~np.isnan(a)&~np.isnan(z2); ex=np.maximum(a-x,x-z2)/(1+np.abs(x)); ex=np.where(ok,ex,-1); W[law,nm]=max(W.get((law,nm),-9),float(np.nanmax(ex)))
            if np.nanmax(ex)>1e-8 and len(bad)<6:
                i,j=np.unravel_index(np.nanargmax(ex),ex.shape); bad.append((law,nm,float(ex[i,j]),[float(q[j]) for q in (L.l,L.s,L.e,L.r)],float(m[i,j]),float(bb[i]),float(x[i,j]),float(a[i,j]),float(z2[i,j])))
    # tails: by group, along a direction
    if law!="probit":
        G=len(L.G); side=r.integers(-1,2,(C,G)).astype(float); least=np.exp(r.normal(size=(C,G))*1.2); b1f=np.where(np.isinf(b1),b0+1,b1)
        lowt,topt=L.tails(side,-least,b0,b1f)
        for _ in range(12):
            mg=side*(least+r.exponential(size=(C,G))*r.choice([.3,5])); bb=np.maximum(b0+r.random(C)*(b1f-b0),1e-9); 
            sm,_=L.slopes(mg[:,L.g],bb[:,None]); sg=np.stack([(sm*L.n)[:,L.g==g].sum(1) for g in range(G)],1)*side*np.exp(np.abs(mg))
            ok=np.isfinite(lowt)&np.isfinite(topt)&(side!=0)&(np.abs(mg)<16); ex=np.where(ok,np.maximum(lowt-sg,sg-topt)/(1e-3+np.abs(sg)),-1); T[law]=max(T.get(law,-9),float(np.nanmax(ex))); T[law+" n"]=T.get(law+" n",0)+int(ok.sum())
print("laws",n,"largest breach of the ranges (relative)",W,"tails",T); [print(" ",b) for b in bad]
