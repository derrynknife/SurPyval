"""The moved fits, and those below 0.36, by a likelihood written out here in
1,000 digits: a rate of 1e-320 is lost in 60 ("--far": 20,000, for seed 243); and whether 400 points about a moved fit are all lower."""
import sys,json,glob; LIB,DIR=sys.argv[1:3]; sys.path.append(LIB); sys.argv=["x","0","1"]
import numpy as np,mpmath as mp; mp.mp.dps=1000
exec(open(__file__.replace("exact.py","sweep.py")).read().split('if __name__=="__main__":')[0])
L=lambda t:{r[0]:r for f in glob.glob(f"{DIR}/{t}.[0-7]") for l in open(f) if l.endswith("]\n") for r in [json.loads(l)]}
A,B,O=L("gg"),L("gd"),L("wf0")
def nll(kind,s,params):
    X,Z,c,kw,_=case(s); n=len(X); tl=kw.get("tl",np.zeros(n)); tr=kw.get("tr",np.full(n,np.inf)); a,b=map(mp.mpf,params[:2]); g=[mp.mpf(0 if v is None or v!=v else v) for v in params[2:]]; out=mp.mpf(0)
    H0=lambda t: b/a*mp.expm1(a*t); h0=lambda t:b*mp.exp(a*t)
    for (lo,hi),z,k,l,u in zip(X,Z,c,tl,tr):
        e=sum(gi*mp.mpf(float(v)) for gi,v in zip(g,z)); E=mp.exp(e)
        if kind=="PH": S=lambda t: mp.exp(-H0(t)*E); f=lambda t:h0(t)*E*S(t)
        elif kind=="AFT": S=lambda t: mp.exp(-H0(t*E)); f=lambda t:h0(t*E)*E*S(t)
        elif kind=="PO":
            S=lambda t:(lambda s0: E*s0/(1-s0+E*s0))(mp.exp(-H0(t))); f=lambda t:(lambda s0: E*h0(t)*s0/(1-s0+E*s0)**2)(mp.exp(-H0(t)))
        else: S=lambda t: mp.exp(-H0(t)-e*t); f=lambda t:(h0(t)+e)*S(t)
        T=lambda t: mp.mpf(0) if t==np.inf else (mp.mpf(1) if t<=0 else S(mp.mpf(float(t))))
        w=T(l)-T(u); lo,hi=mp.mpf(float(lo)),mp.mpf(float(hi))
        p={0:lambda:f(lo),1:lambda:T(float(lo))-T(u),-1:lambda:T(l)-T(float(hi)),2:lambda:T(float(lo))-T(float(hi))}[int(k)]()
        if not p>0 or not w>0: return mp.inf
        out-=mp.log(p/w)
    return out
want=[k for k in A if k in B and A[k][2] is not None and B[k][2] is not None and A[k][2]<B[k][2]-1e-6*(1+abs(B[k][2])) and A[k][1] in("verified","not proven")]
for k in want:
    s,kind=int(k.split()[0]),k.split()[1]; p=A[k][3]; v=nll(kind,s,p); held=case(s)[3].get("fixed",{}); r=np.random.default_rng(1); worst=0; q=[0 if x is None or x!=x else x for x in p]
    fix={"shape":0,"beta_0":2}; j0=[fix[h] for h in held]
    for _ in range(400):
        d=r.normal(size=len(q))*10.**r.uniform(-6,-2); d[j0]=0; worst=max(worst,float(v-nll(kind,s,[a*(1+e) for a,e in zip(q,d)])))
    print("moved",k,"said %.6f mine %s best nearby higher by %.1e"%(A[k][2],mp.nstr(v,10),worst),"dev's by mine",mp.nstr(nll(kind,s,B[k][3]),9))
mp.mp.dps=20000 if "--far" in sys.orig_argv else 1000
for k in ("243 PH","243 PO","150 PO","198 PO","29 AH"):
    k=next(t for t in A if t.startswith(k+" ")); s,kind=int(k.split()[0]),k.split()[1]
    print("0.36?",k,"dev said %.5f mine %s | 0.36 said %.5f mine %s"%(A[k][2],mp.nstr(nll(kind,s,A[k][3]),10),O[k][2],mp.nstr(nll(kind,s,O[k][3]),10)),A[k][3],O[k][3])
