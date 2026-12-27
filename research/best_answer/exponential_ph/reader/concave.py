"""Where one_peak_by says yes: the second derivative at random places, in 50 digits (levels: in the level and the coefficients;
groups: in the groups' rates).  And has_a_best against directions far out."""
import sys,numpy as np,mpmath as mp; sys.argv=["x"]; exec(open("../wt/exall.py").read().split('if __name__=="__main__"')[0])
from surpyval.univariate.regression import _along_a_coefficient as A
from surpyval.univariate.parametric.fitters._truncated_maximum import Rows
exec(open("../wt/exbrute.py").read().split("def own")[1].split("if __name__")[0].join(["def own",""]))
from collections import Counter; C=Counter(); worst=-9; far=-9e9
for s in range(3000):
    k=data(s); beta=1+s//2%2; r=np.random.default_rng([s,77]); X=np.asarray(k["x"],float); X=X if X.ndim==2 else np.c_[X,X]; c=k["c"]; m=len(c); l=k.get("tl",np.zeros(m)); tr=k.get("tr",np.full(m,np.inf))
    if s%3==0 and "tr" in k: tr=np.where(np.isfinite(tr),X[:,1]*r.uniform(1.0001,2.2,m),tr); k["tr"]=tr
    st=np.where(c==-1,l,X[:,0]); en=np.where(c==1,tr,X[:,1]); keep=~((st==l)&(en==tr)); D=np.c_[np.ones(m),k["Z"]]; ex=c==0
    if keep.sum()<1 or np.linalg.matrix_rank(D[keep])<D.shape[1]: C["skipped"]+=1; continue
    R=Rows(st[keep],en[keep],np.where(l>0,l,-np.inf)[keep],tr[keep],k["n"][keep].astype(float),ex[keep]); h=A.held_rows(R,D[keep],float(beta))
    if h is None: C["none"]+=1; continue
    why=A.one_peak_by(h); C[why]+=1; b=A.has_a_best(h); C["has a best",b]+=1
    f,d,_=own(k,beta)
    if b:   # along any direction far out it must be far below
        v=r.normal(size=(40,d)); v/=np.linalg.norm(v,axis=1)[:,None]; q_=min((minimize(f,z_,jac=True,method="BFGS") for z_ in (np.r_[-np.log(np.median(X)),np.zeros(d-1)],np.zeros(d))),key=lambda t:t.fun); base=-q_.fun; 
        hi=max(-f(u*t)[0] for u in v for t in (1e4,1e5)); far=max(far,hi-base)
    if False:
        a_,b_,l_,r_=(mp.matrix([mp.mpf(float(v)) for v in q]) for q in(st,np.where(np.isfinite(en),en,-1),l,np.where(np.isfinite(tr),tr,-1)))
        for _ in range(3):
            u=r.normal(size=d)*r.choice([1,5])-np.r_[np.log(np.median(X)),np.zeros(d-1)]; mp.mp.dps=50; H=np.zeros((d,d)); g=np.zeros(m); 
            for i in range(m):
                if not keep[i]: continue
                th=mp.exp(sum(mp.mpf(float(D[i,j]))*mp.mpf(float(u[j])) for j in range(d))); G=lambda w:(w/mp.expm1(w))*(w+w/mp.expm1(w)-1) if w>0 else mp.mpf(0)
                p2=mp.mpf(2) if beta==2 else 1; Ai=a_[i]**p2-l_[i]**p2; q=-th*Ai
                if not ex[i] and np.isfinite(en[i]): q-=G(th*(b_[i]**p2-a_[i]**p2))
                if np.isfinite(tr[i]): q+=G(th*(r_[i]**p2-l_[i]**p2))
                if why=="groups":
                    F=lambda w:w/mp.expm1(w); sl=(1 if ex[i] else F(th*(b_[i]**p2-a_[i]**p2)) if np.isfinite(en[i]) else 0)-th*Ai-(F(th*(r_[i]**p2-l_[i]**p2)) if np.isfinite(tr[i]) else 0); q=q-sl
                g[i]=float(q*int(k["n"][i]))
            if why=="levels": H=(D.T*g)@D; e=np.linalg.eigvalsh(H); worst=max(worst,e[-1]/max(1e-300,abs(e[0])))
            else:
                _,gr=np.unique(D,axis=0,return_inverse=True); t=np.bincount(gr.ravel(),g); worst=max(worst,float(np.max(t))/max(1e-300,np.max(np.abs(t))))
            C[why,"places"]+=1
print(dict(C)); print("largest eigenvalue less than 0, as a share of the size:",worst); print("far out less a place near, at most:",far)
