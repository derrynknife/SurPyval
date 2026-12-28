# every kind of row, Exponential and Rayleigh: (1) does the code name A13 only where its words hold (own check, exact in the data's units);
# (2) is any point of S better than a "verified" fit by more than its gap; (3) Lemma A2 on S. Seeds first.
import warnings; warnings.simplefilter("ignore")
import sys,numpy as np,surpyval as sp,collections
from scipy.optimize import linprog
C=collections.Counter(); bad=[]
def words(kind,x1,c,e,Z,x2):
    a=np.where(c==-1,e,np.maximum(np.where(c==2,x1,x1),e)); says=(a>e)|(c!=1)
    if not np.all((a>e)[says]): return False,"unwatched"
    s=np.abs(Z).max(0); s[s==0]=1; U=(Z/s)[says]; t=a[says]/a.max()
    if kind=="Rayleigh" and not np.any(e[says]>0):
        g=np.linalg.lstsq(U,t,rcond=1e-12)[0]
        if np.abs(U@g-t).max()<1e-9: return False,"cancels the age"
    f=(c!=1)[says].astype(float)
    r=linprog(-f,A_eq=U.T,b_eq=np.zeros(U.shape[1]),bounds=(0,1),method="highs")
    return (-r.fun>1e-6),"balance"
for s in range(int(sys.argv[2]),int(sys.argv[1]),2):
    r=np.random.default_rng([114,s]); n=int(r.integers(2,9)); q=int(r.integers(1,4)); kx,kz=10.**r.choice([-9,-4,0,0,0,4,9]),10.**r.choice([-9,-4,0,0,0,4,9])
    Z=(r.integers(0,2,(n,q)).astype(float) if s%3 else np.round(r.uniform(.1,2,(n,q)),1)); 
    if s%5==0: Z-=1
    x=np.round(r.uniform(1,10,n),1); 
    if s%7==0: Z[:,0]=x/5
    c=r.choice([0,0,0,1,1,-1,2],n); c[0]=0; e=np.where(r.random(n)<(s%2)*.6,np.round(x*r.uniform(0,.9,n),1),0.); x2=x*1.5
    if s%11==0 and n>2: c[1]=1; e[1]=x[1]
    d=dict(Z=Z*kz,c=c); d["x"]=(x*kx if not (c==2).any() else [[u*kx,v*kx] if k==2 else u*kx for u,v,k in zip(x,x2,c)]); 
    if e.any(): d["tl"]=e*kx
    for kind in("Exponential","Rayleigh"):
        try: m=sp.AH(getattr(sp,kind)).fit(**d)
        except Exception as ex: C[kind,type(ex).__name__,str(ex)[:50]]+=1; continue
        C[kind,m.maximum]+=1
        if m.maximum!="verified": continue
        k=m.maximum_check(); A="A13" in (k.exists_theorem or ""); fr=[j for j in range(q) if np.isfinite(m.params[1+j]) and f"coef_{j}" not in (getattr(m,"fixed",None) or {})]; ok,why=words(kind,x,c,e,Z[:,fr],x2) if fr else (True,"none"); C[kind,"named" if A else "not","holds" if ok else "no: "+why]+=1
        if A and not ok: bad.append((s,kind,why,"kx %g kz %g"%(kx,kz)))
        if not ok and why=="balance" and False: pass
        # own likelihood in the data's own units, lam>=0 scaled
        free=[j for j in range(q) if np.isfinite(m.params[1+j])]; p=np.asarray(m.params,float); lam=(p[0]*kx if kind=="Exponential" else (kx/p[0])**2); b=np.nan_to_num(p[1:])*kz*kx
        a=np.where(c==-1,e,np.maximum(x,e)); bb=np.where(c==-1,x,x2); G=(lambda t:t) if kind=="Exponential" else (lambda t:t*t/2); g=(lambda t:np.ones_like(t)) if kind=="Exponential" else (lambda t:t)
        def ll(L,B):
            z=Z@B; H=lambda t:L*G(t)+t*z; h=lambda t:L*g(t)+z
            if L<0 or (H(a)<-1e-12).any() or (H(e)<-1e-12).any(): return -np.inf,True
            pts=[(c==0,a),(c==1,a),(np.isin(c,[-1,2]),bb),((c==2)&(a>e),a)]
            if any((h(t)[k]<-1e-12).any() or (H(t)[k]<-1e-12).any() for k,t in pts): return -np.inf,True
            la=H(a)-H(e); u=(H(bb)-H(a))[np.isin(c,[-1,2])]; good=la.min()>-1e-9 and (u.size==0 or u.min()>-1e-9)
            with np.errstate(all="ignore"): v=np.log(h(a)[c==0]).sum()+np.log(-np.expm1(-u)).sum()-la.sum()
            return (v if v==v else -np.inf),good
        top,_=ll(lam,b); 
        if not np.isfinite(top): C["fit outside own S"]+=1; continue
        sz=np.abs(np.r_[lam,b]).max()+.1; best=-np.inf
        for i in range(400):
            w=sz*10**r.uniform(-6,1); L,B=(lam+w*r.normal() if i%2 else max(lam,0)*r.uniform(0,3)),b+w*r.normal(size=q)
            v,g0=ll(L,B); best=max(best,v)
            if not g0: C["LEMMA A2 fails"]+=1
        if best>top+2e-6: bad.append((s,kind,"BETTER by %.3g"%(best-top),"kx %g kz %g"%(kx,kz)))
for k,v in sorted(C.items(),key=str): print(v,k)
print(len(bad),bad[:15])
