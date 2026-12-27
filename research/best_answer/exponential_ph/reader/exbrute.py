"""The best of many climbs, in a likelihood of my own that keeps the logs far out.  PART OF"""
import sys; A_=sys.argv[:]; sys.argv=["x"]; exec(open("../wt/exall.py").read().split('if __name__=="__main__"')[0])
def own(k,beta):
    X=np.asarray(k["x"],float); X=X if X.ndim==2 else np.c_[X,X]; n=k["n"].astype(float); c=k["c"]; m=len(n); l=k.get("tl",np.zeros(m))**beta; r=k.get("tr",np.full(m,np.inf))**beta
    a=np.where(c==-1,l,X[:,0]**beta); b=np.where(c==1,r,X[:,1]**beta); A,B,C=a-l,b-a,r-l; ex=c==0; D=np.c_[np.ones(m),k["Z"]]; d0=float(np.sum(n[ex]*np.log(beta*X[ex,0]**(beta-1)))); fB,fC=np.isfinite(B)&~ex,np.isfinite(C); lB,lC,lA=(np.log(np.where(v>0,np.where(np.isfinite(v),v,1),1)) for v in(B,C,A)); An=A>0
    def g(lw): w=np.exp(np.minimum(lw,700)); return np.where(lw<-18,lw-w/2,np.log(-np.expm1(-w)))
    def f1(lw): w=np.exp(np.minimum(lw,6.4)); return np.where(lw<-18,1-w/2,np.where(lw>6.3,0,w/np.expm1(w)))
    def nll(u):
        s=D@u; tA=np.where(An,np.exp(np.minimum(s+lA,700)),0); v=np.where(ex,s,np.where(fB,g(s+lB),0))-tA-np.where(fC,g(s+lC),0); q=np.where(ex,1,np.where(fB,f1(s+lB),0))-tA-np.where(fC,f1(s+lC),0)
        o=-float(n@v)-d0; return (o,-(n*q)@D) if np.isfinite(o) else (1e10,np.zeros(len(u)))
    return nll,D.shape[1],D
if __name__=="__main__":
    part,of=int(A_[1]),int(A_[2]); out=open(f"../wt/br_{part}","w")
    for i in(0,1):
        for l in open(f"../wt/ex_sw_{i}"):
            try: q=json.loads(l)
            except Exception: continue
            if q["s"]%of!=part or "ll" not in q: continue
            k=data(q["s"]); f,d,D=own(k,E_[q["m"]][1]); r=np.random.default_rng([q["s"],5]); st=[r.normal(size=d)*r.choice([1,4,12])+np.r_[-np.log(np.median(k["x"])),np.zeros(d-1)] for _ in range(60)]; rec=dict(s=q["s"])
            if np.all(np.isfinite(q["p"])) and q["p"][0]>0: u=coords(q["m"],q["p"]); rec["own"]=-f(u)[0]; st+=[u,u*2,u*.5]
            R=[]
            for v in st: z=minimize(f,v,jac=True,method="BFGS",options=dict(gtol=1e-9,maxiter=600)); R.append((z.fun,z.x))
            R.sort(key=lambda z:z[0]); rec.update(best=-float(R[0][0]),bestat=R[0][1].tolist(),far=float(np.max(np.abs(D@R[0][1])))); out.write(json.dumps(rec)+"\n")
