"""Every fit by moments in many units: a "proven" one must have the sample's moments, worked out in 60 digits."""
import surpyval as sp,numpy as np,warnings,mpmath as mp,collections; warnings.simplefilter("ignore"); mp.mp.dps=60; g=mp.gamma; C=collections.Counter()
def mv(f,p):
    p=[mp.mpf(float(v)) for v in p]
    if f=="Weibull": a,b=p; m=a*g(1+1/b); return m,a*a*g(1+2/b)-m*m
    if f=="LogLogistic": a,b=p; t=mp.pi/b; m=a*t/mp.sin(t); return m,a*a*2*t/mp.sin(2*t)-m*m
    if f=="Gamma": return p[0]/p[1],p[0]/p[1]**2
    if f=="Normal": return p[0],p[1]**2
    if f=="Logistic": return p[0],p[1]**2*mp.pi**2/3
    if f in("Gumbel","GumbelLEV"): s=-1 if f=="Gumbel" else 1; return p[0]+s*p[1]*mp.euler,p[1]**2*mp.pi**2/6
    if f=="Uniform": return (p[0]+p[1])/2,(p[1]-p[0])**2/12
    if f=="InverseGaussian": return p[0],p[0]**3/p[1]
    if f=="Exponential": return 1/p[0],1/p[0]**2
    if f=="Rayleigh": return p[0]*mp.sqrt(mp.pi/2),(2-mp.pi/2)*p[0]**2
    if f=="BirnbaumSaunders":
        q=dict(zip(sp.BirnbaumSaunders.parameter_names,p)); a,b=q["alpha"],q["beta"]; return b*(1+a*a/2),(a*b)**2*(1+5*a*a/4)
R=np.random.default_rng([271226,77])
for i in range(1100):
    f=("Weibull","LogLogistic","Gamma","Normal","Logistic","Gumbel","GumbelLEV","Uniform","InverseGaussian","BirnbaumSaunders","Rayleigh")[i%11]; e=float(R.choice([0,0,3,-3,50,-50,99,-99,120,-120,148,-148,150.4,-150.4,152,-152,153.4,-153.4,155,-155,160,-160,250,-250])); x=np.sort(R.weibull(R.choice([1.2,3]),int(R.choice([3,8]))))+.2; off=bool(R.uniform()<.3); x=x*10.**e
    try: m=getattr(sp,f).fit(x,how="MOM",offset=off); k=m.maximum_check()
    except Exception as z: C[f,"raises",type(z).__name__,"off" if off else "", "ordinary unit" if abs(e)<90 else "far"]+=1; continue
    C[k.status,"off" if off else "", "ordinary unit" if abs(e)<90 else "far"]+=1
    X=[mp.mpf(float(v)) for v in x]; M=sum(X)/len(X); V=sum((v-M)**2 for v in X)/len(X); a,b=mv(f,m.params); a+=mp.mpf(float(getattr(m,"gamma",0) or 0)); d=float(max(abs(a/M-1),abs(b/V-1) if f!="Rayleigh" or off else 0)) 
    if k.status=="proven" and d>1e-3: C["PROVEN AND OFF"]+=1; print("OFF",f,off,e,"by",d,k.gap,m.params,x[:3])
    if k.status=="none" and not off and f!="BirnbaumSaunders": print("NONE",f,e)
[print(*a) for a in sorted(C.items(),key=str)]
