import surpyval as sp,numpy as np,warnings,json,sys
O=[]
for s in range(400):
    q=np.random.default_rng([28,2,s]); n=int(q.choice([6,10,30])); k=int(q.choice([1,2])); ZZ=q.normal(size=(n,k)); t=np.exp(q.normal(size=n)); 
    if s%3==0: t=np.round(t,1)+.1
    cc=(q.uniform(size=n)<q.choice([0,.3,.6]))*1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.BuckleyJames.fit(t,ZZ,c=cc); O.append([bool(m.converged),m.maximum_check().status,[float(v) for v in np.ravel(m.params if hasattr(m,"params") else m.coefficients)],[str(v.message)[:200] for v in w]])
        except Exception as e: O.append([type(e).__name__,str(e)[:80],None,[]])
json.dump(O,open(sys.argv[1],"w"))
