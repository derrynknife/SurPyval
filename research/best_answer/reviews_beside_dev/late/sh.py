import numpy as np,mpmath as mp
src=open("off.py").read(); exec(src[src.index("T0="):src.index("for si,")].replace("sp.",""),{"np":np},g:={}) if 0 else None
import surpyval as sp
exec(src[src.index("T0="):src.index("for si,")]); S={a[0]:a[1:] for a in sets}
mp.mp.dps=40
for nm in ("sim4","sim0","issue"):
    x,g,tl=S[nm]
    out=[]
    for b in ("1e-8","1e-4","0.005","0.01","0.0164","0.02","0.05","0.2","1"):
        b=mp.mpf(b); s=sum(mp.mpf(float(v))**b-mp.mpf(float(t))**b for v,t in zip(x,tl)); lam=len(x)/s; out.append("%s:%.7f"%(mp.nstr(b,3),float(len(x)*mp.log(lam*b)+(b-1)*sum(mp.log(mp.mpf(float(v))) for v in x)-len(x))))
    print(nm,*out)
