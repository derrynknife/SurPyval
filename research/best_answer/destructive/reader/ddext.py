"""Fits whose path is all but 0 at the first or last time: the likelihood of the model as its own sf reads it (a path at 0 or below: the response is 0, surely below any level)"""
import sys,json,warnings; sys.path.insert(0,"../wt"); from dd import *; warnings.simplefilter("ignore")
for k in (0,1):
    for l in open(f"../wt/dd1/new_{k}"):
        q=json.loads(l)
        if len(q[5])!=5 or q[1] not in list(DS)[:4]: continue
        x,y,c,th,tr,d,u=data(q[0]); phi=TR[tr](x); b0,b1,sg=q[5][2]; loc=b0+b1*phi; 
        if not loc.min()<1e-3*loc.max(): continue
        g=np.exp(np.mean(np.log(y))); Y=y/g; add=np.sum(c==0)*np.log(g); far=phi[np.argmin(loc)]; at=phi==far
        def f(v):
            s_=np.exp(np.clip(v[2],-60,60)); lo=v[0]+v[1]*(phi-phi.mean())/np.ptp(phi)
            if d=="Gamma": lo=lo*s_
            e=lo<=0
            if np.any(e&(c!=-1)): return 1e10
            r=-ownll(d,lo[~e],s_,Y[~e],c[~e]); return r if np.isfinite(r) else 1e10
        r=np.random.default_rng([q[0],8]); sc=g if d!="Gamma" else sg; i0=np.array([(b0+b1*phi.mean()),b1*np.ptp(phi),0])/(g if d!="Gamma" else 1/g*g*sg*g); i0[2]=np.log(sg if d in("Weibull","LogLogistic") else sg/g if d=="InverseGaussian" else sg*g)
        B=min((minimize(f,i0*(1+.4*r.normal(size=3)*(j>0)),method="Nelder-Mead",options=dict(maxiter=6000,maxfev=6000,xatol=1e-10,fatol=1e-12)) for j in range(25)),key=lambda z:z.fun)
        print(q[0],d,tr,"at that time c =",c[at].tolist(),q[5][0],"fit",round(q[5][1],4),"mine",q[8] and q[8][0],"with paths below 0:",round(-B.fun-add,4),"gain %.4f"%(-B.fun-add-q[5][1]),"start ok",round(-f(i0)-add,4),flush=True)
