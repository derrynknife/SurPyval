"""The same through the package: y = log age, 'LogNormal'; the truth from the
likelihood itself, 60 digits, on the very numbers given."""
import warnings,numpy as np,mpmath as mp
from runs2 import *
import surpyval as sp
from surpyval.utils.no_maximum_proof import Model,prove,rows_of
from surpyval.utils.windowed_maximum_proof import windowed_proof
def LL(x,c,tl,z,log):
    """(profile over a, g) at slope b"""
    Y=[mp.log(M(float(v))) if log else M(float(v)) for v in x]; T=[mp.log(M(float(v))) if log else M(float(v)) for v in tl]; Zz=[M(float(v)) for v in z]
    lo,sp_=min(Y+T),max(Y+T)-min(Y+T); Y=[(v-lo)/sp_ for v in Y]; T=[(v-lo)/sp_ for v in T]
    lphi=lambda u:-u*u/2-mp.log(2*mp.pi)/2; lS=lambda u: mp.log(mp.erfc(u/mp.sqrt(2))/2)
    def at(b,k0):
        # hazard k at y=0 for b->0: z=b*y+a+g*z ; a+gz ~ k/b
        def g(A,G):
            hz=lambda u: mp.exp(lphi(u)-lS(u)); r1=r2=M(0); v=M(0); H=mp.zeros(2,2)
            for y,t,cc,zz in zip(Y,T,c,Zz):
                m=A+G*zz; u=m+b*y; w=m+b*t; hu,hw=hz(u),hz(w)
                v+= (mp.log(b)+lphi(u) if cc==0 else lS(u))-lS(w)
                d=(-u if cc==0 else -hu)+hw; dd=(-1 if cc==0 else -hu*(hu-u))+hw*(hw-w)
                r1+=d; r2+=d*zz; H[0,0]+=dd; H[0,1]+=dd*zz; H[1,1]+=dd*zz*zz
            H[1,0]=H[0,1]; return v,mp.matrix([r1,r2]),H
        q=mp.matrix([k0[0]/b,k0[1]/b])
        for _ in range(60):
            v,r,H=g(q[0],q[1]); d=mp.lu_solve(H,r); q-=d
            if mp.norm(d)<M(10)**-25*mp.norm(q): break
        return g(q[0],q[1])[0]
    return at
def ask(x,c,tl,z,log):
    x,c,tl=map(np.asarray,(x,c,tl)); e=np.where(c==0,x,INF)
    rows=rows_of(x.astype(float),e.astype(float),np.asarray(z,float)[:,None],None,tl.astype(float),INF,0. if log else -INF); m=Model(link="probit",concave=True,log=log)
    return windowed_proof(m,rows),prove(rows,m),W._seen(m,rows)
if __name__=="__main__":
    r=np.random.default_rng([0,74]); h=10.**-r.uniform(5.8,6.4); m=int(r.integers(1,4)); a=(r.integers(0,5)/10,r.integers(1,5)/10,r.integers(0,4)/10,r.integers(1,3)/10)
    for c in np.linspace(.87307519,.87317,8):
        S,f,(s,l,z)=make(h,m,*a,c); cc=np.where(f,0,1)
        p,q,S2=ask(s,cc,l,z,False); w=look(S2,f)
        if w is None: print("c",c,p,"look none"); continue
        # truth on the data as given
        k=W._flat_probit(S2)[1]; sd=z.std(); kk=(M(k[0]-k[1]*z.mean()/sd),M(k[1]/sd)); at=LL(s,cc,l,z,False)
        v=[at(M(b),kk) for b in ("0.001","0.003","0.01","0.03","0.1","0.3")]
        print("c %.8f slope true %.3g got %.3g exists=%s prove=%s"%(c,*w,p.exists,q and q.exists),"rise over b=.001:",[mp.nstr(t-v[0],4) for t in v[1:]])
