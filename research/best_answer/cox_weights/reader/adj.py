import sys; sys.argv=["x","1","0"]; exec(open("../wt/cw/own.py").read().split("for s in range(N):")[0])
from surpyval.univariate.adjusted import direct_adjustment as DA
r=np.random.default_rng(12); W=[0,0]; k=0
for s in range(200):
    M=int(r.integers(8,20)); Z=np.c_[r.integers(0,2,M),np.round(r.normal(size=M),2)].astype(float); x=(r.integers(1,8,M) if r.random()<.5 else r.permutation(M)+1).astype(float); c=(r.random(M)<.25).astype(int); w=np.round(np.exp(r.normal(size=M)),3)+.01; tl=np.maximum(np.where(r.random(M)<.3,x-r.integers(1,5,M),0.),0)
    try: m=sp.CoxPH.fit(x,Z,c=c,w=w,tl=tl); b=np.asarray(m.params,float); A=DA(m,0,levels=[0,1])
    except Exception as ex: print(type(ex).__name__,str(ex)[:200]) if s<3 else 0; continue
    ts,H,B,a,F,D,cv,I,U=own(x,Z,c,np.ones(M),w,tl,"efron",b)
    if np.abs(b).max()>6 or np.linalg.cond(I)>1e6 or np.abs(w@U).max()>1e-6: continue
    e=A._engine; om=A._omega; L=np.array([-1.,1.]) ; tau=ts[-1]*.8+.1
    # the difference of the two levels' means: its derivative in Lambda(t_j) and beta (through Lambda too, B), by hand
    def g(lam,bb): return sum(l*(om@np.exp(-np.exp(rw@bb)[:,None]*lam[None])) for l,rw in zip(L,e.rows))
    dl=sum(l*(om@(-np.exp(rw@b)[:,None]*np.exp(-np.exp(rw@b)[:,None]*H[None]))) for l,rw in zip(L,e.rows))
    db=np.array([sum(l*(om@(-(rw[:,p]*np.exp(rw@b))[:,None]*H[None]*np.exp(-np.exp(rw@b)[:,None]*H[None]))) for l,rw in zip(L,e.rows)) for p in range(2)]).T - dl[:,None]*B
    inf=a*dl+D@db.T; gs=np.diff(np.r_[0,cv]); V=(inf**2).sum(0)+dl**2*cv
    got=e.sf_var(ts,L,om); W[0]=max(W[0],np.max(np.abs(got-V)/(1e-9+V)))
    j=np.flatnonzero(ts<tau); wd=np.diff(np.append(ts[j],tau)); q=wd*dl[j]; tail=np.cumsum(q[::-1])[::-1]; R=((inf[:,j]@wd)**2).sum()+np.sum(gs[j]*tail**2)
    W[1]=max(W[1],abs(e.rmst_var(tau,L,om)-R)/(1e-9+R)); k+=1
print("adjusted difference, rmst difference: worst",W,k)
