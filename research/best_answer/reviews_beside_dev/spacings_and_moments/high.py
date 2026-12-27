"""The product of spacings in 80 digits, for the lines where the new fit seems lower. high.py HOW OLD NEW"""
import sys,json,mpmath as mp,numpy as np,io,contextlib
mp.mp.dps=80
def F(law,z): # chance failed, chance left, log density in z
    z=mp.mpf(z)
    if law in("Weibull","Gumbel"): P=mp.exp(z); return -mp.expm1(-P),mp.exp(-P),z-P
    if law=="GumbelLEV": P=mp.exp(-z); return mp.exp(-P),-mp.expm1(-P),-z-P
    if law in("LogLogistic","Logistic"): return 1/(1+mp.exp(-z)),1/(1+mp.exp(z)),-z-2*mp.log1p(mp.exp(-z))
    return mp.ncdf(z),mp.ncdf(-z),-z*z/2-mp.log(2*mp.pi)/2
def zof(law,x,p):
    x=mp.mpf(float(x)); a,b=mp.mpf(float(p[0])),mp.mpf(float(p[1]))
    if law in("Weibull","LogLogistic"): return b*mp.log(x/a),b/x
    if law=="LogNormal": return (mp.log(x)-a)/b,1/(b*x)
    return (x-a)/b,1/b
def measure(law,x,c,n,p):
    x,c,n=map(np.asarray,(x,c,n)); f=c==0; u=np.unique(x[f]); t=mp.mpf(0); pr=None
    for v in u:
        z,j=zof(law,v,p); Fz,Sz,ld=F(law,z); k=int(n[f&(x==v)].sum())
        t+=mp.log(Fz) if pr is None else mp.log(Fz-pr[0] if Fz<0.5 else pr[1]-Sz); t+=(k-1)*(ld+mp.log(j)); pr=(Fz,Sz)
    t+=mp.log(pr[1])
    for v,cc,k in zip(x,c,n):
        if cc: Fz,Sz,_=F(law,zof(law,v,p)[0]); t+=int(k)*mp.log(Sz if cc==1 else Fz)
    return t
if __name__=="__main__":
    exec(open("doorc.py").read().split("for k in A.keys()&B.keys():")[0].replace("sys.argv[1]","sys.argv[2]").replace("sys.argv[2]","sys.argv[3]",0).replace("L(sys.argv[2]),L(sys.argv[2])","L(sys.argv[2]),L(sys.argv[3])"))
    K=[k for k in A if k in B and isinstance(A[k][0],dict) and isinstance(B[k][0],dict) and B[k][0]["opt"]=="direct" and not (B[k][0]["neg_ll"]<=A[k][0]["neg_ll"]+1e-6)]
    import warnings; warnings.simplefilter('ignore'); src=open("doorm.py").read().replace("def rec(key,f,deep=False):","GOT={}\ndef rec(key,f,deep=False):\n    if tuple(key) in WANT:\n        try: GOT[tuple(key)]=[f().data[q].tolist() for q in 'xcn']\n        except Exception as e: print(key,e)\n    return\ndef rec0(key,f,deep=False):")
    ns=dict(WANT=set(K)); sys.argv=["","/dev/null","0","1",sys.argv[1]]
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,"d","exec"),ns)
    lo=0
    for k,(x,c,n) in ns["GOT"].items():
        a,b=(measure(k[0],x,c,n,T[k][0]["params"]) for T in (A,B)); lo+=a>b+1e-6; print("LOWER" if a>b+mp.mpf("1e-6") else "ok",k,"gain in 80 digits",mp.nstr(b-a,8),"warned before" if A[k][1] else "")
    print("really lower",lo,"of",len(ns["GOT"]))
