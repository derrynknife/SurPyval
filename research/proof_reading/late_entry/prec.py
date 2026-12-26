"""One of the cases above, in 60 digits."""
import sys; sys.path.insert(0,sys.argv[1])
import mpmath as mp,numpy as np; from mine import *; mp.mp.dps=60
D=x,e,c,n,Z=data(20461223,0,"near exit"); s=1e-9; r=np.random.default_rng(1)
for _ in range(3):
    lam,b=point("W",D,r,s,False); v=mp.mpf(0)
    for i in range(x.size):
        X,E=mp.mpf(x[i]),mp.mpf(e[i]); g=sum(mp.mpf(Z[i,j])*mp.mpf(b[j]) for j in range(Z.shape[1])); H=mp.mpf(lam)*(X**s-E**s)+(X-E)*g
        v-=n[i]*H
        if c[i]==0: v+=n[i]*mp.log(mp.mpf(s)*mp.mpf(lam)*X**(mp.mpf(s)-1)+g)
    print(float(v),ll("W",s,lam,b,D))
