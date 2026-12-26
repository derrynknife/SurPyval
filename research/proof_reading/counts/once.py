"""Units all looked at once in one window: what is said, against the theorem in fractions."""
import sys,warnings,collections,json,numpy as np,surpyval as sp
from fractions import Fraction as Q
from math import floor,log
out=[]
def one(tag,law,x,c,n,tl,tr,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=getattr(sp,law).fit(x,c=c,n=n,tl=tl,tr=tr,**k); r=[m.maximum,-float(m.neg_ll()),[float(v) for v in m.params],None]
        except Exception as e: r=[type(e).__name__,None,None,str(e)[:230]]
    out.append([law,*tag,*r])
def run(law,m,e,d,a,b,shift=0.,tag="",**k):
    x=[m+shift]*2 if a and b else [m+shift]; c=([-1] if a else [])+([1] if b else []); n=[v for v in (a,b) if v]
    one((tag,m,e,d,a,b),law,x,c,n,e if e>0 else None,d,**k)
for law in ("BetaGeometric","NegativeBinomial"):
    for (e,m,d) in ((0,5,9),(2,5,9),(0,1,2),(0,1,30),(0,8,9),(4,5,6),(1,20,40),(0,2,4),(100,130,160)):
        N=d-e; v=m-e
        # exactly the even share, one unit more, one fewer; all; none; a large and a small share
        for a,b in ((v,N-v),(v+1,N-v),(max(v-1,1),N-v+1),(1000*v+1,1000*(N-v)-1),(1000*v-1,1000*(N-v)+1),(7,0),(0,7),(9,1),(1,9)): run(law,m,e,d,a,b,tag="whole")
for s,t,tag in ((0,.5,"tr+.5"),(.5,0,"x+.5"),(0,-.5,"tr-.5"),(.5,.5,"both")):
    for a,b in ((1,1),(11,9),(27,23),(5,4),(4,1),(2,3)): run("BetaGeometric",5,0,9+t,a,b,shift=s,tag=tag)
for a,b in ((4,1),(2,3),(5,4)):
    for k in (dict(fixed={"a":3.}),dict(fixed={"b":2.}),dict(lfp=True),dict(zi=True)): run("BetaGeometric",5,0,9,a,b,tag=str(k),**k)
one(("two windows",),"BetaGeometric",[5]*4,[-1,-1,-1,1],None,[0,0,0,1],9); one(("weights",),"BetaGeometric",[5]*5,[-1]*4+[1],None,None,9,w=[.1,.1,.1,.1,3.]); one(("weights 2",),"BetaGeometric",[5]*5,[-1]*2+[1]*3,None,None,9,w=[3.,3,1,1,1])
one(("one whole row too",),"BetaGeometric",[5,5,5,9],[-1,-1,1,-1],None,None,9)
json.dump(out,open(sys.argv[1],"w"))
