"""Each bound by itself, members inside its region."""
import sys,time,warnings,collections,numpy as np
sys.argv=['x',sys.argv[1],'0',sys.argv[2],sys.argv[3]]
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'offset_profile_scan.py')).read().split("while time.time()")[0])
import surpyval as sp
_b=best
def best(*a):
    try: return _b(*a)
    except np.linalg.LinAlgError: return None
from surpyval.univariate.parametric.fitters import offset_profile as op, offset_formula as of
T=float(sys.argv[3]); what=sys.argv[4]; t0=time.time(); C=collections.Counter()
def nasty():
    n=int(rng.choice([4,6,10,25])); x=rng.weibull(rng.choice([.7,1.5,3.5]),n)*10; x-=x.min(); q=rng.random()
    if q<.5: j=int(rng.integers(1,3)); x[rng.permutation(np.flatnonzero(x>0))[:j]]=10.**rng.uniform(-12,-1,j)
    c=np.zeros(n,int); u=rng.random(n); kd=rng.integers(0,4); 
    if kd: c[(u<.4)&(x>0)]=1
    if kd==2: c[(u>.8)&(x>0)]=-1
    w=rng.integers(1,60,n); w[x==0]=rng.integers(1,4)
    if kd==3:
        k=int(rng.integers(1,4)); x=np.r_[x,-10.**rng.uniform(-6,1,k)]; c=np.r_[c,np.ones(k,int)]; w=np.r_[w,rng.integers(1,30,k)]
    return x,c,w
def slopeP(f,X,v,z,d0):
    y=np.log(d0+v); m,sd=np.mean(y),max(np.std(y),1e-12); o=None
    for a in (z,[0.,1.],[-1.,.5],[-.5,1.3]):
        o=best(f,X,v,np.array([a[0]-a[1]*m/sd,a[1]/sd]),1.)
        if o is not None: return o[2],np.array([o[1][0]+o[1][1]*m,o[1][1]*sd]),o[0]
    return None
while time.time()-t0<T:
    f=str(rng.choice(['Weibull','LogNormal','LogLogistic'])); x,c,w=nasty()
    try: data=sp.SurpyvalData(x,c=c,n=w); R=op._read(getattr(sp,f),data,1.)
    except Exception: C['skip']+=1; continue
    if R is None or not (np.ptp(x[c==0])>0): continue
    rows,U=R.rows,R.unit; X=[(k,x[c==k],w[c==k].astype(float)) for k in(0,1,-1) if (c==k).any()]; d0=x[c==0]
    if what=='cells':
        for chart in (op._Far,op._Near):
            top=1. if chart is op._Far else 25.
            lo=rng.random(8)*top; hi=np.minimum(lo+10.**rng.uniform(-4,-.3,8)*(1 if chart is op._Far else 2),top+1); mid=(lo+hi)/2
            sd=d0.std()/U; m=d0.mean()/U
            z0=[]
            for s in mid:
                v=U/s if chart is op._Far else U*np.exp(-s); o=slopeP(f,X,v,[0.,1.],d0)
                if o is None: z0.append([np.nan,np.nan]); continue
                y=np.log(d0+v); b=o[1][1]/max(np.std(y),1e-12); a=o[1][0]-b*np.mean(y); a+=b*np.log(U)
                z0.append([a-b*np.log(s),b*s] if chart is op._Far else [a,b])
            t=np.array(z0); g=np.isfinite(t[:,0])
            if not g.any(): continue
            with np.errstate(all='ignore'):
                try: F=op._cells(rows,chart,lo[g],hi[g],op._solved(rows,chart,t[g],mid[g]))
                except np.linalg.LinAlgError: C['linalg']+=1; continue
            for i,(a,b) in enumerate(zip(lo[g],hi[g])):
                if not F.ok[i]: C['not ok']+=1; continue
                ss=np.sort(np.r_[a,b,a+(b-a)*rng.random(4)]); val=[]
                for s in ss:
                    v=U/s if chart is op._Far else U*np.exp(-s); o=slopeP(f,X,v,[0.,1.],d0)
                    val.append(np.nan if o is None else (o[0]*U/s**2 if chart is op._Far else o[0]*v))
                val=np.array(val); C[chart.__name__,f,'cell']+=1; N=w.sum()
                tol=1e-6*N*(1 if chart is op._Near else max(1,1/ a if a>0 else 1)); 
                if np.any(val<F.slope[0][i]-tol) or np.any(val>F.slope[1][i]+tol): print('SLOPE',f,chart.__name__,a,b,val,F.slope[0][i],F.slope[1][i],x.tolist(),c.tolist(),w.tolist())
                if F.bend[0][i]>-1e200 and b-a>1e-3:
                    r=(val[-1]-val[0])/(b-a); t2=2*tol/(b-a)
                    if r<F.bend[0][i]-t2 or r>F.bend[1][i]+t2: print('BEND',f,chart.__name__,a,b,r,F.bend[0][i],F.bend[1][i],x.tolist(),c.tolist(),w.tolist())
    if what=='corner':
        n1=float(w[(c==0)&(x==0)].sum())
        for q in rng.uniform(4,40,3):
            with np.errstate(all='ignore'):
                try: ok=op._corner_rises(rows,rows.failed,n1,q)
                except np.linalg.LinAlgError: continue
            C['corner',ok]+=1
            if ok:
                for r in q+np.r_[0,rng.exponential(5,4)]:
                    v=U*np.exp(-r); o=slopeP(f,X,v,[0.,1.],d0)
                    if o is None: C['own none']+=1; continue
                    C['point']+=1
                    if o[0]*v<=-1e-7: print('CORNER',f,q,r,o[0]*v,x.tolist(),c.tolist(),w.tolist())
    if what=='count':
        try: fo=op.highest_peak(getattr(sp,f),data)
        except Exception as e: print('ERR',e); continue
        if fo is None: C['None']+=1; continue
        qs=np.linspace(-7,150,900); z=[0.,1.]; s=[]
        for q in qs:
            v=U*np.exp(-q); o=slopeP(f,X,v,z,d0)
            if o is None: s.append(np.nan); continue
            z=o[1]; s.append(o[0]*v)
        s=np.array(s); g=np.isfinite(s)&(abs(s)>1e-7*w.sum()); s=s[g]; qq=qs[g]
        if len(s)<300: C['own few']+=1; continue
        pk=int(np.sum((s[:-1]>0)&(s[1:]<0))); C['count',fo.peaks,pk]+=1
        if fo.peaks!=pk: print('COUNT',f,fo.peaks,pk,qq[:-1][(s[:-1]>0)&(s[1:]<0)],fo.gamma,x.tolist(),c.tolist(),w.tolist())
print(what,sorted(C.items(),key=str))
