"""Seams, rounded grids, nan, and boxes counted by an empty range."""
import numpy as np, small_shapes as s, deep as d, large_shapes as L
from ball import I
for a,b,n in ((.004,1.2,61),(1.2,8,81),(.6,3,170),(3,10,80),(10,300,110)):
    g=np.geomspace(a,b,n); print("geomspace ends exact",g[0]==a,g[-1]==b,(np.diff(g)>0).all())
g=np.linspace(0,.0083,3); print("E_MAX^2>=1/2",L.E_MAX**2>.5, "0.1>=1/10", (0.1).as_integer_ratio()[0]*10>=(0.1).as_integer_ratio()[1])
print("edges",len(L.EDGES),L.EDGES[250],L.EDGES[400],L.EDGES[500],L.EDGES[-1],[(L.PIECES[i][1]==L.PIECES[i+1][0]) for i in range(11)].count(True))
from fractions import Fraction as F
for h,z1 in ((.02,3.0),(.02,2.76),(.01,2.62)):
    n=int(round(11/h)); z=-11.0+h*np.arange(n+1); k=int(round((-4.2+11)/h)); k3=k+int(np.argmin(abs(z[k:]+3)))
    w=max(abs(F(float(z[i+1]))-F(float(z[i]))-F(h)) for i in range(n)); y=7.0-h*np.arange(int(round(7/h))+1); kk=int(round((7-z1)/h))
    print(h,"start",z[k]+4.2,z[k3]+3.0,"end",z[-1],"high",y[kk]-z1,y[-1],"step off by",float(w))
# the steps of the bound in small_shapes: total variation of its log on a step
worst=0
for k in np.linspace(0,2,21):
    for q in np.geomspace(.004,8,30):
        v=np.linspace(0,np.log1p(60/q),20001); X=q*np.exp(v); lg=k*v-q*np.expm1(v); r=(k-X)**2+X
        for j,b in enumerate((r,v*r+2*(k+X),v*v*r+4*v*(k+X)+2)):
            worst=max(worst,np.abs(np.gradient(np.log(b)+lg,v)[1:-1]).max()*.01)
print("log of the bound moves on a step by at most",worst)
# empty ranges in deep
inf=[0,0]
f0=d.psi
def f(*b):
    v,o=f0(*b); inf[0]+=int((np.isinf(v)&(v>0)&~o).sum()); inf[1]+=int((np.isnan(v)&~o).sum()); return v,o
print(d.cover(f,[(0,18),(0,10),(0,.83)],(36,40,16)),"inf, nan:",inf)
f0=d.psi_far; inf=[0,0]; print(d.cover(f,[(0,12),(0,.1),(0,.83)],(24,4,16)),inf)
x=np.linspace(1e-3,2.5,100000); print("max u",np.minimum(x/3/(-np.expm1(-x)),.70711/(-np.expm1(-x))).max())
from ball import Q1,phi1,phi2
p=np.linspace(0,180,200001); q=Q1(I(p)); m=q.lo/phi1(p).lo; print("1-m0 falls",(np.diff(m)<=1e-15).all(),"least P2/q^2",(phi2(p).lo/q.hi**2).min())
