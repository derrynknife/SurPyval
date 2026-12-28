# discrete-time models: bounds from refits, with and without keeping them: values, warnings, errors, in the same order of calls. seeds first
import warnings,sys,pickle,numpy as np,surpyval as sp,time,inspect
from surpyval.multistate import DiscreteTimeMultiState as MS
O={}; end=time.time()+float(sys.argv[2])
def put(k,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=np.asarray(f(),float).tolist()
        except Exception as e: v=type(e).__name__+str(e)[:200]
    O[k]=(repr(v),[(i.category.__name__,str(i.message)) for i in w])
s=-1
while time.time()<end:
    s+=1
    if s>=int(sys.argv[3]): break
    r=np.random.default_rng([120,s]); n=int(r.choice([2,3,6,12,30])); X=r.integers(1,8,n); q=int(r.integers(1,3)); Z=r.integers(0,2,(n,q)).astype(float) if s%3 else np.round(r.normal(size=(n,q)),1); c=(r.random(n)<.35).astype(int); c[0]=0; N=r.integers(1,4,n) if s%4==0 else np.ones(n,int); base=["constant","free","linear","log"][s%4]; seed=[1,np.int64(7),0,2**40][s%4]
    M={}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for nm,f in(("one",lambda:sp.DiscreteTimeRegression.fit(X,Z,c,n=N,baseline=base)),("causes",lambda:sp.DiscreteTimeCompetingRisks.fit(X,Z,[None if a else "ab"[int(b)] for a,b in zip(c,r.integers(0,2,n))],n=N,baseline=base)),("states",lambda:MS.fit(x=X,Z=Z,e=[None if a else ["ill","dead"][int(b)] for a,b in zip(c,r.integers(0,2,n))],state=["healthy"]*n,baseline=base))):
            try: M[nm]=f()
            except Exception as e: O[s,nm]=type(e).__name__+str(e)[:80]
    for rep in(0,1):
        for nm,m in M.items():
            for meth in("bootstrap","bca"):
                a=dict(method=meth,n_boot=[12,25][s%2],random_state=seed)
                p=m.parameter_names; put((s,nm,meth,rep,"p0"),lambda:m.param_cb(p[0],**a)); put((s,nm,meth,rep,"p1"),lambda:m.param_cb(p[-1],alpha_ci=.2,**a))
                for on in("sf","hf"):
                    if nm=="one": put((s,nm,meth,rep,on),lambda:m.cb([1,4,9],Z[:3],on=on,**a) if n>2 else m.cb([1,9],Z[:2],on=on,**a))
                if nm=="causes": put((s,nm,meth,rep,"cif"),lambda:m.cb([4],Z[:1],event="a",on="cif",**a))
                if nm=="states": put((s,nm,meth,rep,"cb"),lambda:m.cb([4],Z[:1],"dead",**a))
pickle.dump(O,open(sys.argv[1],"wb")); print(s,len(O))
