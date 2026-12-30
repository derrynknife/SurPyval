"""Peaks by two counts that must meet: the turning of bG on a line just above the axis (at most) and its changes of sign on the axis (at least)."""
from core3 import *
class Count:
    def __init__(s,d,lo,hi,start=13):
        s.d=d; s.x=np.linspace(lo,hi,start); s.g,s.dg,s.f=d.GG(s.x); s.used=start
    def grow(s,m):
        g,dg,f=s.d.GG(m); s.used+=len(m); x=np.r_[s.x,m]; o=np.argsort(x); s.x=x[o]; s.g=np.r_[s.g,g][o]; s.dg=np.r_[s.dg,dg][o]; s.f=np.r_[s.f,f][o]
    def up(s,x,f,h):
        """bG and its slope at x + i h, followed up from the axis; and whether that went well"""
        k=max(1,int(np.ceil(h/.15))); f=f.astype(complex); f0=f; ok=np.ones(len(x),bool); b0=shape(x)
        for j in range(1,k+1):
            v=x+1j*h*j/k; b=shape(v)
            if j==1:
                q=s.d.all(f,b0+0j); f1=f-q[4]/q[3]*(b-b0)
            else: f1=2*f-f0
            f0=f; f=s.d.newton(f1,b,4); ok&=s.d.last<1e-7
        g,dg=s.d.G(f,b); j=dshape(v); s.used+=k*len(x); return b*g,(b*dg+g)*j,ok
    def at_least(s): return int((np.diff(np.sign(s.g))!=0).sum())
    def at_most(s,h,most=400):
        """turning on the line at height h, points added until each step turns little and as its ends say"""
        c,dc,ok=s.up(s.x,s.f,h)
        while True:
            t=-np.angle(c[1:]/c[:-1]); r=-(dc/c).imag; w=np.diff(s.x); say=.5*(r[1:]+r[:-1])*w
            far=(np.abs(t)>1.)|(np.abs(say-t)>.35)|(np.abs(r[1:]*w)>1.5)|(np.abs(r[:-1]*w)>1.5); far&=w>1e-12
            if not ok.all(): return None
            if not far.any() or len(s.x)>most: break
            m=.5*(s.x[1:]+s.x[:-1])[far]; g,dg,f=s.d.GG(m); s.used+=len(m); cm,dm,okm=s.up(m,f,h); x=np.r_[s.x,m]; o=np.argsort(x)
            s.x=x[o]; s.g=np.r_[s.g,g][o]; s.dg=np.r_[s.dg,dg][o]; s.f=np.r_[s.f,f][o]; c=np.r_[c,cm][o]; dc=np.r_[dc,dm][o]; ok=np.r_[ok,okm][o]
        s.turn=t; s0,s1=np.sign(s.g[0]),np.sign(s.g[-1]); return (t.sum()-np.angle(s0*c[0])+np.angle(s1*c[-1]))/np.pi+0.
    def run(s,h=.4):
        s.tried=[]
        while h>1e-7:
            T=s.at_most(h); R=s.at_least(); s.tried.append((h,None if T is None else round(float(T),6),R,len(s.x)))
            if T is not None and abs(T-R)<1e-6: return R,"agree"
            h/=4 if T is not None else 2
        return s.at_least(),"open"
