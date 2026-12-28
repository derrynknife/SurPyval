# value or none: the formulas beside the general way at edge and huge parameters, offsets past rows, hr 0 / inf / tiny, shares, narrow windows. seeds first
import sys,warnings,collections,time,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _far_windows as F
print(F.__file__); f=F.ll_far_out; mode=[1]; used=[0]
def spy(*a):
    if not mode[0]: return None
    v=f(*a); used[0]+=v is not None; return v
F.ll_far_out=spy; C=collections.Counter(); bad={}; end=time.time()+float(sys.argv[1]); worst=0
L=("Weibull","Gumbel","GumbelLEV","Normal","LogNormal","Logistic","LogLogistic")
kind=lambda v:"finite" if np.isfinite(v) else "nan" if np.isnan(v) else "+inf" if v>0 else "-inf"
for s in range(10**7):
    if time.time()>end: break
    r=np.random.default_rng([131,s]); nm=L[s%7]; D=getattr(sp,nm); n=int(r.integers(1,5)); a=r.uniform(1,3,n); b=a+10**r.choice([-6.,-4,-2,-1,0.3,1],n); u=np.sort(r.choice([0.,1.,.5,1e-9,1-1e-9,.2,.9],(2,n)),axis=0); c=r.choice([0,1,-1,2],n)
    tl=np.where(r.random(n)<.8,a,-np.inf); tr=np.where(r.random(n)<.8,b,np.inf); lo,hi=a+(b-a)*u[0],a+(b-a)*u[1]; X=np.c_[lo,np.where(c==2,hi,lo)]
    try: d=sp.SurpyvalData(X if (c==2).any() else X[:,0],c=c,t=np.c_[tl,tr])
    except Exception as e: C["data refused"]+=1; continue
    ed=[0.,-0.,-1.,np.nan,np.inf,-np.inf,5e-324,1e-310,1e-300,1e-150,1e-20,1e-5,1e5,1e20,1e150,1e300,1.7e308]; ok=[.3,1.,2.,5.,30.]
    p=[float(r.choice(ed if r.random()<.35 else ok)),float(r.choice(ed if r.random()<.5 else (ok if nm in("Weibull","LogLogistic") else [1e-2,1e-3,.05]) + [1e-4,1e3,300.,1e4]))]
    if nm=="LogNormal" and r.random()<.3: p[0]=-p[0]
    g=float(r.choice([0.,0.,0.,.5,float(a[0]),float(lo[0]),float(b[0]),1.5,-3.])); hr=float(r.choice([1.,1.,1.,1.7,.2,1.])); f0,P=[(0.,1.)]*3+[(0.,.6),(.1,1.),(.1,.7)][0:3] and [(0.,1.),(0.,1.),(0.,1.),(0.,.6),(.1,1.),(.1,.7)][int(r.integers(6))]
    R=[]
    used[0]=0
    for md in(1,0):
        mode[0]=md
        try: v=float(D._neg_ll_func(d,*p,g,f0,P,hr=hr))
        except Exception as e: v=type(e).__name__
        R.append(v)
    if not used[0]: C["not through the formulas"]+=1; continue
    v,w=R
    if f0 or P!=1: C["SHARES THROUGH THE FORMULAS"]+=1
    if isinstance(v,str) or isinstance(w,str): k=("raise",str(v)[:12] if isinstance(v,str) else "value",str(w)[:12] if isinstance(w,str) else "value")
    else: k=("new "+kind(v),"old "+kind(w))
    hu=not(p[0]==0 or 1e-20<=abs(p[0])<=1e20) or not 1e-20<=p[1]<=1e20; shut=np.where(c==0,lo,np.where(c==-1,lo,np.where(c==2,hi,tr))); gz=nm in('Weibull','LogNormal','LogLogistic') and g>=shut.min(); wz=bool(np.any((c==2)&(hi-lo<1e-9))); C[('offset at or past what is known' if gz else 'offset allowed','huge' if hu else 'plain','row of no width' if wz else '',k if k[0][4:]!=k[1][4:] else 'alike')]+=1
    if gz or hu or wz: continue
    if False:
        e=abs(v-w)/max(1,abs(w)); 
        if e>1e-9: C["numbers apart by >1e-9"]+=1; bad.setdefault("apart",[]).append((s,nm,p,g,hr,v,w,c.tolist(),lo.tolist(),hi.tolist(),tl.tolist(),tr.tolist()))
    elif len(set(k))>1 and k[0][4:]!=k[1][4:]: bad.setdefault(k,[]).append((s,nm,p,g,hr,v,w,c.tolist(),lo.tolist(),hi.tolist(),tl.tolist(),tr.tolist()))
for k,v in sorted(C.items(),key=str): print(k,v)
import random
for k in bad:
    print("==",k,collections.Counter((q[1],"gamma in or past the rows" if q[3]>=min(q[8]) else "gamma below", "huge" if not (1e-20<abs(q[2][0])<1e20 or q[2][0]==0) or not 1e-20<q[2][1]<1e20 else "plain") for q in bad[k]).most_common(12))
    for q in bad[k][:7]: print("  ",q)
