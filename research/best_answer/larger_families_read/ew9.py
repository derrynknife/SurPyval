# Theorem 9's computation: which (v0, D) the author's rectangles leave out, and the same with D from u1/p(high) to u2/p(low)
import numpy as np
r=lambda v:v/np.expm1(v)
P=lambda v0:.5+.25*np.log1p((v0-1)*np.expm1(v0)/v0)
def least(low,high,u1,u2,mend):
    D1=u1/P(high if mend else low); D2=u2/P(low); v1,v2=low*np.exp(D1),high*np.exp(D2)
    ratio=np.exp(D2-high*np.expm1(D2))*(np.expm1(-high)/np.expm1(-v2)); m=(low-1)*ratio*(1-1e-12)
    g2=np.maximum(v2-1-m,0); c1,c2=v1-1+r(v1),v2-1+r(v2); return v1-c2*r(v1)+g2*np.minimum(u1*(c1*m+v1)-c2,0)
for mend in (0,1):
    e,s=np.geomspace(1,162,200),np.linspace(0,1,21); a,b=(np.repeat(v,20) for v in (e[:-1],e[1:])); c,d=(np.tile(v,199) for v in (s[:-1],s[1:])); n=0; keep=[]
    while len(a) and n<6e6:
        n+=len(a); L=least(a,b,c,d,mend)<=1e-3; keep.append(np.c_[a,b,c,d][~L]); a,b,c,d=(v[L] for v in (a,b,c,d)); m,q=.5*(a+b),.5*(c+d)
        a,b,c,d=np.r_[a,a,m,m],np.r_[m,m,b,b],np.r_[c,q,c,q],np.r_[q,d,q,d]
    K=np.concatenate(keep); print('mended' if mend else 'as in the test','rectangles',n,'left',len(a))
    if not mend:
        rng=np.random.default_rng(1); v0=np.exp(rng.uniform(0,np.log(162),20000)); D=rng.uniform(0,1,20000)/P(v0); u=0
        ex=None
        for x,y in zip(v0,D):
            i=(K[:,0]<=x)&(x<=K[:,1]); pl=P(K[i,0]); 
            if not np.any((K[i,2]/pl<=y*(1+1e-14))&(y<=K[i,3]/pl*(1+1e-14))): u+=1; ex=(x,y)
        print('points (v0,D) in no rectangle',u,'of 20000, e.g.',ex)
v0=np.geomspace(1.0001,162,4000)[:,None]; U=np.linspace(0,1,1001)[None]; p=P(v0); D=U/p; v=v0*np.exp(D); mr=(v0-1)*np.exp(D-v0*np.expm1(D))*np.expm1(-v0)/np.expm1(-v); g=v-1-mr; c=v-1+r(v); V=mr*c+v
f=v-c*r(v)+g*(U*V-c); print('least on a grid',f.min(), 'V falls with v somewhere:',np.any(np.diff(V,axis=1)<0))
