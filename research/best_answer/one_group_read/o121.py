import pickle,numpy as np,mpmath as mp
from oneg_true import truth,curve
N=pickle.load(open("on_og_A.pkl","rb")); mp.mp.dps=80
r=N[121,"WeibullPH"]; d=r["d"]; print({k:(v.tolist() if hasattr(v,"tolist") else v) for k,v in d.items()}); print(repr(r["p"]),r["v"])
def grp(b,g):
    def f(s):
        k=mp.exp(s);t=mp.mpf(0)
        for X,z,c,n,tl,tr in zip(d["X"],d["Z"][:,0],d["c"],d["n"],d["tl"],d["tr"]):
            if z!=g: continue
            H=lambda v:k*(mp.mpf(float(v))/U)**b
            tl=max(tl,0)
            S=lambda v:mp.exp(-H(v)) if np.isfinite(v) else mp.mpf(0)
            a,e=X
            num=mp.log(k*b/mp.mpf(float(a)))+b*mp.log(mp.mpf(float(a))/U)-H(a) if c==0 else mp.log(S(a)-S(tr)) if c==1 else mp.log(S(tl)-S(e if c==2 else a))
            t+=int(n)*(num-mp.log(S(tl)-S(tr)))
        return t
    return f
def top(b):
    out=[];tot=0
    for g in(0,1):
        f=grp(b,g); G=[mp.mpf(i) for i in range(-60,120,2)]; v=[f(s) for s in G]; i=max(range(len(v)),key=lambda j:v[j])
        a,c=G[max(i-1,0)],G[min(i+1,len(G)-1)]
        for _ in range(120):
            m1,m2=a+(c-a)/3,c-(c-a)/3
            if f(m1)<f(m2): a=m1
            else: c=m2
        out.append(float((a+c)/2)); tot+=f((a+c)/2)
    return tot,out
U=mp.mpf(float(max(d["X"].max(),d["tr"][np.isfinite(d["tr"])].max())))
for b in (120.,122.57764,123.0,123.3,124.,126.): t,o=top(mp.mpf(b)); print(b,mp.nstr(t,14),o,curve(d,b)[0])
