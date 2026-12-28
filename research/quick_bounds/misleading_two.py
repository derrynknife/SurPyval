"""Regions made to mislead: ends by the quick way, and by a fine grid."""
import numpy as np, warnings
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval._likelihood_ratio.quick import extreme, own_state, NotQuick
from scipy import ndimage
c=3.841458820694124
def hess(f,k):
    h=1e-4;E=np.eye(k)*h
    return np.array([[ (f(a+b)-f(a-b)-f(b-a)+f(-a-b))/(4*h*h) for b in E] for a in E])
rng=np.random.default_rng(0); tot=quick=wrong=0; worst=[]
g=np.linspace(-1,1,1201)
for trial in range(400):
    a,b,w1,w2,ph=rng.uniform([.0,.0,.0,.5,0],[1.2,.6,.45,4,6.3])
    kind=trial%4
    def F(t,kind=kind,a=a,b=b,w1=w1,w2=w2,ph=ph):
        x,y=t[0],t[1]
        if kind==0: return .5*x*x+.5*(y-a*x*x)**2            # a banana
        if kind==1: return .5*(x*x+y*y)*(1+w1*np.sin(w2*x+ph)*np.sin(w2*y))   # a wavy edge
        if kind==2: return .5*(x*x+y*y)-b*np.exp(-((x-1.8*np.cos(ph))**2+(y-1.8*np.sin(ph))**2)/.3)*(x*x+y*y) # a bulge
        r2=x*x+y*y; return .5*r2*(1+w1*np.cos(3*np.arctan2(y,x)+ph))  # three lobes
    d=rng.normal(size=2); d/=np.linalg.norm(d); e=rng.uniform(-.4,.4)
    psi=lambda t:d[0]*t[0]+d[1]*t[1]+e*(d[1]*t[0]-d[0]*t[1])**2
    G=np.linspace(-9,9,1801); X,Y=np.meshgrid(G,G,indexing="ij"); V=F((X,Y)); lab,_=ndimage.label(V<=c/2); me=lab==lab[900,900]
    pv=psi((X,Y))[me]; truth=(pv.min(),pv.max())
    R=LikelihoodRegion(lambda t:F(np.asarray(t)),[0.,0.],["a","b"],[(None,None)]*2,set(),np.linalg.inv(hess(F,2)))
    for i,way in enumerate((-1.,1.)):
        tot+=1
        try:
            with own_state(R): v,_=extreme(R,psi,[0,1],c,way)
        except NotQuick: continue
        quick+=1; short=(truth[i]-v)*way
        if short>.03: wrong+=1; worst.append((round(short,3),trial,kind,way,round(v,3),round(truth[i],3)))
print("sides",tot,"answered",quick,"short",wrong); print(sorted(worst,reverse=True)[:12])
