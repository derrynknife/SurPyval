import sys; sys.path.insert(0,"../wt"); from dd import *; import surpyval.degradation.destructive as Q
o=Q.verify_or_polish
def v(f,r,*a,**k): z=o(f,r,*a,**k); print("   check",r.fun,"->",z[0].fun,z[1],"moved",np.max(np.abs(np.asarray(z[0].x)-r.x)/(np.abs(r.x)+1e-300))); return z
Q.verify_or_polish=v; m0=Q.minimize
def mm(f,x,**k): z=m0(f,x,**k); print("   minimize",k["method"],z.fun,z.message[:50]); return z
Q.minimize=mm
for s in (3208,3168): x,y,c,th,tr,d,u=data(s); y=np.maximum(y/u,1e-3)*1e8; print(s); DD.fit(x,y,30e8,c=c,distribution=DS[d],transform=tr)
