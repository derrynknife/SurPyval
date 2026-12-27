import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.univariate.joint import joint_ph as J
mk=lambda n,g:[{0.:2+.3*g.normal(),1.:2+.3*g.normal()} for _ in range(n)]
g=np.random.default_rng(1); n=12
def tryit(t,x,c,tr,**k):
    try: m=sp.WeibullJointPH.fit(np.array(x),c=np.array(c),tr=np.array(tr),markers=mk(len(c),np.random.default_rng(1)),how="two-stage",**k); print(t,"FITS U",m._fit_data.arrays.U,"T",m._fit_data.arrays.T,np.round(m.params[-3:],3))
    except Exception as e: print(t,type(e).__name__,str(e)[:330])
inf=np.inf; x0=np.round(8*g.weibull(2.,n)+1,1); c0=np.zeros(n,int); t0=np.full(n,inf)
def one(x1,tr1,c1=1):
    x=x0.copy();c=c0.copy();t=t0.copy(); x[0]=x1;c[0]=c1;t[0]=tr1; return x,c,t
tryit("running at 0, tr 5",*one(0.,5.)); tryit("running exactly at tr",*one(5.,5.)); tryit("one place below tr",*one(np.nextafter(5.,0),5.)); tryit("beyond tr",*one(6.,5.))
X=np.column_stack([x0,x0]); c=c0.copy(); c[0]=2; t=t0.copy(); t[0]=5.; X[0]=[0.,5.]; tryit("interval [0,5]",X,c,t)
# every item running with tr: no failure at a known age
tryit("all running, tr",x0,np.ones(n,int),np.round(x0*1.7,1)); tryit("all as intervals",np.column_stack([x0,np.round(x0*1.7,1)]),np.full(n,2),np.round(x0*1.7,1))
# one mode asked for
d=sp.SurpyvalData(x0,c=[1]+[0]*(n-1),tr=[50.]+[inf]*(n-1),e=[None]+["a","b"]*5+["a"],group_and_sort=False)
D=sp.SurpyvalData(np.column_stack([x0,np.r_[50.,x0[1:]]]),c=[2]+[0]*(n-1),tr=[50.]+[inf]*(n-1),e=[None]+["a","b"]*5+["a"],group_and_sort=False)
for q in(d,D):
    for mm in("censor","count"):
        try: r=q.for_event_type("a",masked=mm); print(mm,np.ravel(r.x)[:3],np.ravel(r.c)[:3],np.asarray(r.t)[:1])
        except Exception as e: print(mm,repr(e)[:250])
