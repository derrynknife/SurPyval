import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, mpmath as mp
mp.mp.dps=60; M=mp.mpf
def ncdf(z): return mp.erfc(-z/mp.sqrt(2))/2
def base(n,x,a,b):
    x,a,b=M(x),M(a),M(b)
    if n=="Weibull": H=(x/a)**b; return -mp.expm1(-H),mp.exp(-H),b/x*H,H
    if n=="LogNormal": z=(mp.log(x)-a)/b; S=ncdf(-z); return ncdf(z),S,mp.exp(-z*z/2)/(mp.sqrt(2*mp.pi)*b*x)/S,-mp.log(S)
    if n=="LogLogistic": o=(x/a)**b; return o/(1+o),1/(1+o),b/x*o/(1+o),mp.log1p(o)
    if n=="Gumbel": H=mp.exp((x-a)/b); return -mp.expm1(-H),mp.exp(-H),H/b,H
P=dict(Weibull=[(2,1.5),(3,40),(1000,.1)],LogNormal=[(2,.05),(1,1)],LogLogistic=[(10,1.5),(5,60)],Gumbel=[(5,1),(5,.01)])
L=[-3000,-1000,-800,-746,-745,-744,-735,-720,-709,-708,-700,-600,-300,-50,0,5]
X=[1e-200,1e-20,.01,.5,1,2,5,8,20,300]
bad={};n=0
for name,ps in P.items():
  for a,b in ps:
    for x in X:
      F,Sv,h,H=base(name,x,a,b)
      for l in L:
        p=mp.exp(l); D=F+p*Sv
        want={"PH df":mp.log(p*h)-p*H,"PO df":(mp.log(p*h*Sv/D**2) if Sv else None),"PO ff":mp.log(F/D),"PO sf":(mp.log(p*Sv/D) if Sv else None)}
        for k,w in want.items():
            if w is None: continue
            f=getattr(sp,k[:2])(getattr(sp,name)); g=float(getattr(f,"log_"+k[3:])(np.array([float(x)]),np.array([[1.]]),float(a),float(b),float(l))[0]); w=float(w); n+=1
            if not abs(g-w)<=1e-9*max(1,abs(w)): bad.setdefault((k,name,a,b),[]).append((x,l,g,w))
print(n,sum(map(len,bad.values())))
for k,v in bad.items(): print(k,len(v),v[:3])
