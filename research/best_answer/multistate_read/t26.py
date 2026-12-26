"""Two causes: the refusal of the last window beside my own reading of Theorem 26, and dev"""
import numpy as np,surpyval as sp,warnings,sys,time,json
from surpyval.univariate.competing_risks import ParametricCompetingRisks as P
warnings.simplefilter('ignore'); np.seterr(all='ignore'); T=time.time(); LS=['Weibull','LogNormal','LogLogistic','Normal','Logistic','Gumbel','GumbelLEV']; O=LS+['Gamma','Exponential','Gompertz','InverseGaussian']
out=open(sys.argv[1],'w')
for s in range(100000):
    if time.time()-T>float(sys.argv[2]): break
    r=np.random.default_rng([2626,s]); L=float(r.integers(2,8)); R=L+float(r.integers(1,5)); d=dict(a=str(r.choice(LS)),b=str(r.choice(O))); x=[];c=[];e=[]
    def add(lo,hi,cc,k): x.append([lo,hi]);c.append(cc);e.append(k)
    for _ in range(int(r.integers(1,4))): add(L,R,2,'a')
    for _ in range(int(r.integers(1,7))):
        q=int(r.integers(6)); y=float(np.round(r.uniform(.3,L),1))
        if q==0: add(L,R,2,'b')
        elif q==1: add(y,y,0,'b')
        elif q==2: add(y/2,y,2,'b')
        elif q==3: add(y,y,1,None)
        elif q==4: add(L,R,2,None)
        else: add(L,L,1,None)
    if 'b' not in e: add(1.,1.,0,'b')
    ok=True; w=r.random()
    if w<.12: add(L+.3,L+.3,1,None); ok=False
    elif w<.2: add(y/2,y,2,None); ok=False
    elif w<.26: add(L-1,R,2,'a'); ok=False
    elif w<.32: add(R-.2,R-.2,0,'b'); ok=False
    n=r.integers(1,4,len(c)); kw={}
    if r.random()<.06: kw['tl']=np.minimum(np.array(x)[:,0]*.5,.4); ok=False
    try: m=P.fit(x,e,c=c,n=n,dist={k:getattr(sp,v) for k,v in d.items()},**kw); q=(str(m.maximum),float(m.neg_ll()),np.ravel(m.params).tolist())
    except Exception as z: q=(type(z).__name__,str(z)[:230])
    out.write(json.dumps(dict(s=s,d=d,x=x,c=c,e=e,mine=ok,r=q))+'\n'); out.flush()
