"""The negative log-likelihood of an illness-death panel on the forward clock at given laws, by an integral of its own over the time of a -> b, in pieces cut where each law's hazard rises."""
import sys,json,numpy as np; from scipy.special import log_ndtr,ndtri_exp
X,Wt=np.polynomial.legendre.leggauss(20); lev=np.r_[0,np.geomspace(1e-14,80,260)]
class Law:
    def __init__(s,k,p): s.k,(s.a,s.b)=k,p
    def H(s,t):
        t=np.asarray(t,float)
        with np.errstate(all="ignore"):
            if s.k=="LogNormal": return np.where(t>0,-log_ndtr(-(np.log(t)-s.a)/s.b),0.)
            z=np.where(t>0,s.b*(np.log(t)-np.log(s.a)),-np.inf); return np.exp(np.minimum(z,700)) if s.k=="Weibull" else np.logaddexp(0,z)
    def lh(s,t):
        L=np.log(t)
        with np.errstate(all="ignore"):
            if s.k=="LogNormal": z=(L-s.a)/s.b; return -z*z/2-.5*np.log(2*np.pi)-np.log(s.b)-L-log_ndtr(-z)
            z=s.b*(L-np.log(s.a)); return np.log(s.b)-L+z if s.k=="Weibull" else np.log(s.b)-L+z-np.logaddexp(0,z)
    def inv(s,h):
        with np.errstate(all="ignore"):
            if s.k=="LogNormal": return np.exp(s.a-s.b*ndtri_exp(-h))
            return np.exp(np.log(s.a)+(np.log(h) if s.k=="Weibull" else np.log(np.expm1(h)))/s.b)
def nll(kind,ps,paths,parts=False):
    A,B,C=[Law(kind,p) for p in ps]; memo={}
    def ab(s,t):
        if (s,t) in memo: return memo[s,t]
        cut=[np.linspace(s,t,41),s+(t-s)*np.geomspace(1e-300 if s==0 else 1e-15,1,400 if s==0 else 120)]
        for q in (A,B,C):
            for base in (q.H(s),q.H(t)):
                for g in (1,-1): u=q.inv(base+g*lev[base+g*lev>0]); cut.append(u[np.isfinite(u)])
        u=np.unique(np.concatenate(cut)); u=u[(u>=s)&(u<=t)]; h=np.diff(u)[:,None]/2; x=u[:-1,None]+h*(1+X); 
        with np.errstate(all="ignore"): f=np.exp(A.lh(x)-(A.H(x)-A.H(s))-(B.H(x)-B.H(s))-(C.H(t)-C.H(x)))
        f=np.where(np.isfinite(f),f,0); early=0.
        if s==0:   # those that leave before 1e-300: each cause's share of them, by its hazard there (one that is flat has all of it)
            e=1e-300; f[u[:-1]<e]=0; hA,hB,hC=(float(q.H(e)) for q in (A,B,C)); early=-np.expm1(-hA-hB)*hA/max(hA+hB,1e-300)*np.exp(-(C.H(t)-hC))
        memo[s,t]=float((h*f*Wt).sum())+early; return memo[s,t]
    T=0
    for p in paths:
        for s,(i,j) in enumerate(zip(p,p[1:])):
            t=s+1.; stay=np.exp(-(A.H(t)-A.H(s))-(B.H(t)-B.H(s))); w=np.exp(-(C.H(t)-C.H(s)))
            c={"aa":stay,"ab":ab(s,t) if i+j in("ab","ad") else 0,"bb":w,"bd":-np.expm1(-(C.H(t)-C.H(s))),"ad":0}; c["ad"]=1-stay-c["ab"]; 
            with np.errstate(all="ignore"): T-=np.log(c[i+j])
    return float(T)
if __name__=="__main__":
    S=[(f,{r[0]:r for r in json.load(open(f))}) for f in sys.argv[1:]]; bad={f:[] for f,_ in S}; n=0
    for i in S[0][1]:
        if not S[0][1][i][1].startswith("forward"): continue
        n+=1; row=[]
        for f,R in S:
            r=R[i]
            if r[3] is None: row.append((r[2],None,None)); continue
            v=nll(r[1].split()[1],r[4],r[7]); row.append((r[2],r[3],v)); 
            if not abs(v-r[3])<1e-5: bad[f].append((i,r[3],round(v,6),"warned" if r[5] else "SILENT"))
        a,b=row[0],row[1]
        if a[2] is not None and b[2] is not None and not abs(a[2]-b[2])<1e-5: print(i,S[0][1][i][1],"true: first %.6f second %.6f"%(a[2],b[2]),"SECOND WORSE" if b[2]>a[2] else "second better","said %.6f %.6f"%(a[1],b[1]),a[0],b[0])
    print(n,"sets; said is off by over 1e-5:"); [print(" ",f,v) for f,v in bad.items()]
