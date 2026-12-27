import surpyval as sp,numpy as np,collections,warnings;warnings.simplefilter("ignore"); print(sp.__file__)
r=np.random.default_rng([271226,33]); C=collections.Counter(); print(sp.Gompertz.parameter_names,sp.Gompertz.bounds)
def f(x,c,**k):
    try: m=sp.Gompertz.fit(x,c=c,**k); q=m.maximum_check(); return m.maximum,q.status,m.maximum_exists,q.theorem,q.exists_theorem,m.log_likelihood
    except Exception as e: return type(e).__name__,str(e)[:60]
for x,c in(([4,5],[0,0]),([4,5],[0,1]),([4,5,50],[0,0,0]),([4,5,6,300],[0,0,0,0]),([4,4,5],[0,1,0]),([4,5,90],[0,0,1])): print(x,c,f(x,c,offset=True))
for i in range(400):
    m=int(r.choice([2,3,5,12])); x=r.weibull(r.choice([.4,1,3]),m)*10+r.choice([0,20]); x=np.round(x,1)+.1 if r.uniform()<.3 else x; c=(r.uniform(size=m)<.3)*1; c[int(r.integers(m))]=0
    a=f(x,c,offset=True); y=x-x[c==0].min(); k=(y>0)|(c==0); 
    two=len(set(x[c==0]))>1; C[two,a[:4]]+=1
[print(*a) for a in sorted(C.items(),key=str)]
