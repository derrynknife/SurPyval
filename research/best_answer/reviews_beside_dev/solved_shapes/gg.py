import sys; sys.path.insert(0,"mp"); import json; from shp import *; warnings.simplefilter("ignore"); mp.mp.dps=80
D={(d:=json.loads(s))["i"]:d for f in ("mp/shr_0.jl","mp/shr_1.jl") for s in open(f)}
def ex2(p,lo,hi,n):          # with the log of the small incomplete gamma by its series
    m,sg,Q=[mp.mpf(float(v)) for v in p]; k=1/Q**2; s=mp.mpf(0)
    def P(t):
        if t==0: return mp.mpf(0) if Q>0 else mp.mpf(1)
        if np.isinf(t): return mp.mpf(1) if Q>0 else mp.mpf(0)
        g=k*mp.exp(Q*(mp.log(mp.mpf(float(t)))-m)/sg)
        if g>400: return mp.mpf(1)
        if g>5: return 1-mp.gammainc(k,g,mp.inf)/mp.gamma(k)
        u=mp.mpf(1)/k; tot=u; T=mp.mpf(1); j=0
        while abs(u)>mp.mpf(10)**-85*abs(tot): j+=1; T*=-g/j; u=T/(k+j); tot+=u
        return tot*mp.exp(k*mp.log(g))/mp.gamma(k)
    for a,b,c in zip(lo,hi,n):
        if a==b: y=mp.log(mp.mpf(float(a))); v=mp.log(abs(Q))+k*mp.log(k)-mp.loggamma(k)-mp.log(sg)-y+k*Q*(y-m)/sg-k*mp.exp(Q*(y-m)/sg)
        else: d=(P(b)-P(a))*(1 if Q>0 else -1); v=mp.log(d) if d>0 else mp.mpf(-10)**9
        s+=int(c)*v
    return float(s)
for i in(883,891,903):
    nm,lo,hi,n,w,R=case(i); d=D[i]; print(i,"w",w,"mine says",d["top"],"80 digits",ex2(d["at"],lo,hi,n)*(w or 1),"| fit",d["m"]["mx"],d["m"]["ll"],ex2(d["m"]["p"],lo,hi,n)*(w or 1))
    print("    ",[q[-330:-60] for q in d["warn"] if "solve=True shows" in q])
