"""Rows of every kind in windows of every kind: case(i) -> law, rows, tags."""
import numpy as np
INF=np.inf; LAWS=["Weibull","Weibull","Weibull","Gumbel","GumbelLEV"]
THREE=[(0,5,0,600,2),(0,10,0,30,20),(0,10,0,600,4),(0,150,0,600,60),(5,250,0,600,12),(5,250,2,INF,7),(5,INF,2,INF,65),(10,INF,2,INF,30)]
def case(i):
    r=np.random.default_rng([281228,50,i]); law=LAWS[i%5]; m=int(r.choice([1,2,3,5,10,30])); k=10**r.uniform(-.5,1.2); a=10.; unit=float(10.**r.choice([0,0,0,-6,6])); rows=[]; kinds="xiler"; use=[str(v) for v in r.choice(list("xiler"),int(r.integers(1,6)))]; win=str(r.choice(["none","late","shut","both","mix","zero","verylate"])); 
    if i%9==4: rows=[(*v[:4],max(1,int(round(v[4]*np.exp(r.normal(0,.35)))))) for v in THREE]; win="three"; use=["groups"]; m=0
    while len(rows)<m:
        x=a*r.weibull(k); w=win if win!="mix" else str(r.choice(["none","late","shut","both"])); l=0. if w in("none","shut","zero") else a*r.uniform(0,1.1); R=INF if w in("none","late") else 1e4*a if w=="verylate" else l+a*r.uniform(.3,3)
        if not l<x<R: continue
        t=use[len(rows)%len(use)]; n=int(r.choice([1,1,2,5,1000 if i%7==0 else 3])); look=l+(min(R,3*a+l)-l)*r.uniform(.05,.95)
        rows.append({"x":(x,x),"i":(max(l,.8*x),min(R,1.25*x)),"l":(l,look),"e":(l,look) if x<look else (look,R),"r":(look,R)}[t]+(l,R,n))
    s=1. if law=="Weibull" else 1.
    rows=[tuple(v*unit if np.isfinite(v) else v for v in q[:4])+(q[4],) for q in rows]
    if law!="Weibull":                             # onto the whole line; a start at 0 is none
        rows=[tuple(-INF if (j in(0,2) and q[2]==0 and v==0) else v for j,v in enumerate(q[:4]))+(q[4],) for q in rows]
        if law=="GumbelLEV": rows=[(-q[1],-q[0],-q[3],-q[2],q[4]) for q in rows]
        if i%2: rows=[tuple(v-5*unit if np.isfinite(v) else v for v in q[:4])+(q[4],) for q in rows]
    return law,rows,dict(i=i,law=law,m=len(rows),win=win,use="".join(sorted(set(use))) if use!=["groups"] else "groups",unit=unit)
