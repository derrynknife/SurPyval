import sys; sys.path.insert(0,".")
import numpy as np, surpyval as sp
from surpyval import ml
inf=np.inf
# A: one leaf; lives of about 10, seen running at x and known to have failed by tr
g=np.random.default_rng(2); n=30
life=10*g.weibull(2.5,n)+.5; x=np.round(life*g.uniform(.4,.95,n),1); tr=np.round(life+g.uniform(3,9,n),1)
for k in(0,1,2):   # so many exact failures
    c=np.ones(n,int); c[:k]=0; xx=x.copy(); xx[:k]=np.round(life[:k],1); t=tr.copy(); t[:k]=inf
    A=dict(x=xx,c=c,tr=t); B=dict(x=np.column_stack([xx,np.where(c==1,t,xx)]),c=np.where(c==1,2,0),tr=t)
    for kind in("exponential","weibull"):
        out=[]
        for d in(A,B):
            f=(sp.Weibull if kind=="weibull" else sp.Exponential)
            try: r=np.round(f.fit(**d).sf([4.,8.]),4)
            except Exception as e: r=repr(e)[:70]
            try: l=np.round(np.ravel(ml.SurvivalTree.fit(Z=np.zeros((n,1)),max_depth=0,random_state=1,kind=kind,**d).sf([4.,8.],np.array([[0.]]))),4)
            except Exception as e: l=repr(e)[:200]
            out.append((l,r))
        print(k,"exact |",kind,"| leaf coded",out[0][0],"interval",out[1][0],"| plain fit",out[0][1],out[1][1],flush=True)
# B: a split: two groups of such rows with quite different lives
z=np.repeat([0.,1.],40); n=80; life=np.where(z==0,4,14)*g.weibull(2.5,n)+.5
c=np.zeros(n,int); c[::2]=1; x=np.round(np.where(c==1,life*g.uniform(.4,.95,n),life),1); t=np.where(c==1,np.round(life+g.uniform(1,3,n),1),inf)
for md in(6,15,20,25,):
    r=[]
    for d in(dict(x=x,c=c,tr=t),dict(x=np.column_stack([x,np.where(c==1,t,x)]),c=np.where(c==1,2,0),tr=t)):
        try: r.append(np.round(np.asarray(ml.SurvivalTree.fit(Z=z[:,None],random_state=1,min_leaf_failures=md,min_leaf_samples=40,**d).sf([4.,8.],np.array([[0.],[1.]]),grid=True)),4).ravel())
        except Exception as e: r.append(repr(e)[:200])
    print("min_leaf_failures",md,*r)
