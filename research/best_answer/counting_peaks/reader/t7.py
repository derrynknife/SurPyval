import mpmath as mp
mp.mp.dps=30
R=[(0,5,0,600,2),(0,10,0,30,20),(0,10,0,600,4),(0,150,0,600,60),(5,250,0,600,12),(5,250,2,None,7),(5,None,2,None,65),(10,None,2,None,30)]
S=lambda t,b,r: mp.mpf(0) if t is None else mp.e**(-r*(mp.mpf(t)/20)**b) if t else mp.mpf(1)
f=lambda b,lr: sum(n*(mp.log(S(a,b,mp.e**lr)-S(e,b,mp.e**lr))-mp.log(S(l,b,mp.e**lr)-S(r,b,mp.e**lr))) for a,e,l,r,n in R)
def top(b):
    lo,hi=mp.mpf(-15),mp.mpf(12); g=(mp.sqrt(5)-1)/2
    for _ in range(90):
        p,q=hi-g*(hi-lo),lo+g*(hi-lo)
        if f(b,p)<f(b,q): lo=p
        else: hi=q
    return f(b,(lo+hi)/2)
print("lines",[(b,mp.nstr(top(mp.mpf(b)),8)) for b in ("0.02","0.385","2","15")]); print("points",[mp.nstr(f(mp.mpf(b),mp.mpf(c)),8) for b,c in (("0.1289","-0.4543"),("0.9037","-0.5367"),("4.572","2.635"))])
# the ridge between the lines: how many humps, by a scan (not a proof)
import numpy as np
B=np.geomspace(.02,15,140); v=[float(top(mp.mpf(float(b)))) for b in B]; print("humps",[round(float(B[i]),3) for i in range(1,139) if v[i-1]<v[i]>v[i+1]])
# Theorem 2's exception: GumbelLEV, units found failed only, no other end: linear in exp(place / spread)
L=lambda th: sum(-th*mp.e**(-y) for y in (1,2,3)); print("LEV second difference",mp.nstr(L(1)-2*L(2)+L(3),5))
