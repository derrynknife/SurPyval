import sys, numpy as np, time
import surpyval.utils.covering_proof as cp
from surpyval.utils.covering_laws import LAWS
np.seterr(all="ignore"); seed=int(sys.argv[1]); most=int(sys.argv[2]); sys.argv=["x","logit","0","0"]
src=open(__file__.replace("peak_in_a_zone", "near_equal")).read().split("got=0")[0]; exec(src)
rng=np.random.default_rng([seed,41]); b=8.
A=data(rng,8,-4,b,0,1); g=data(rng,12,-5.5,b,0,1); h=data(rng,12,-2.5,b,0,1)
rng.integers(3,7); la,ra=A[0][:3],A[2][:3]; ya=la+(ra-la)*rng.uniform(.02,.06,3)
l=np.r_[la,g[0],h[0]]; y=np.r_[ya,g[1],h[1]]; r=np.r_[ra,g[2],h[2]]
x3=np.repeat([0,1,2],[3,12,12]); I=LAWS["logit"](np.eye(3)[x3],l,y,y,r,np.ones(27))
at=np.array([200.,-4,-4,8.])
for _ in range(200):
    s=I.gradient(at)[1:]; H=I.bend(at)[1:,1:]; st=-np.linalg.solve(H-1e-9*np.eye(3),s) if np.linalg.eigvalsh(H).max()<0 else .02*s
    st*=min(1,1/np.abs(st).max()); at[1:]+=st
print("peak in the predictors (group 0 far out)",at,"slopes",np.abs(I.gradient(at)[1:]).max(),"value",I.value(at)[0])
for d in (-2.**-31,-2.**-36,-2.**-45):
    x=np.r_[np.zeros(3),np.ones(12),np.full(12,1+d)]; L=LAWS["logit"](np.c_[np.ones(27),x],l,y,y,r,np.ones(27))
    mu0=at[1]-(at[2]-at[1])/d
    Z=cp._zones(L,np.array([40.,-44.,at[-1]]),None)
    order=[0,1,2] if L.G[1,1]==1 else [0,2,1]; mu=np.array([mu0,at[1],at[2]])[order]
    n=sum(bool(np.all((mu*z.side)[z.side!=0]>=z.far) and z.b0<=at[-1]<=z.b1) for z in Z)
    t=time.time(); c=cp.cover(L,[-4.,0.,6.],most=most)
    print("d %.1e"%d,"peak at mu0 %.2g"%mu0,"inside",n,"zones | answer:","none" if c.none else "proven" if c.proven else "not known","value %.5f"%c.value,"cells",c.cells,"%.0fs"%(time.time()-t))
x=np.r_[np.zeros(3),np.ones(24)]; L=LAWS["logit"](np.c_[np.ones(27),x],l,y,y,r,np.ones(27)); c=cp.cover(L,[-4.,0.,6.],most=most); print("base",c.none,c.cells,c.value)
