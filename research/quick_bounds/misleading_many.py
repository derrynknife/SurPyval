import sys, numpy as np
from scipy import ndimage
import surpyval.tests.univariate.parametric.test_quick_bounds as T
axis=np.linspace(-9,9,901); grid=np.meshgrid(axis,axis,indexing="ij"); a=b=0; W=[]
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
  for kind in ("banana","waves","bulge","lobes"):
    rng=np.random.default_rng(seed)
    for i in range(25):
        F=T.misleading(kind,rng); d=rng.normal(size=2); d=d/np.linalg.norm(d); e=rng.uniform(-.4,.4)
        psi=lambda t:d[0]*t[0]+d[1]*t[1]+e*(d[1]*t[0]-d[0]*t[1])**2
        p=ndimage.label(F(grid)<=T.CRIT/2)[0]; there=psi(grid)[p==p[450,450]]
        h=1e-4;E=np.eye(2)*h; H=[[(F(x+y)-F(x-y)-F(y-x)+F(-x-y))/(4*h*h) for y in E] for x in E]
        s=T.region(F,cov=np.linalg.inv(H))
        for way in(-1.,1.):
            a+=1
            try: v=T.quickly(s,psi,way)
            except T.NotQuick: continue
            b+=1; short=np.max(way*there)-way*v
            if short>.05: W.append((round(float(short),3),kind,seed,i,way))
print("asked",a,"answered",b,"short",len(W),sorted(W,reverse=True)[:6])
