exec(open("../wt/surv.py").read().split('Z=np.repeat')[0].split("for nm,k")[0]); 
def go(f,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(**k); return m.maximum,[str(q.message)[:260] for q in w]
        except Exception as e: return type(e).__name__,str(e)[:260]
g=np.array([1,1,1,0,0,0.])[:,None]
for f in (sp.WeibullPH,sp.LogNormalAFT,sp.PH(sp.Gamma)): print(f.dist.name,go(f,x=[1,2,3,4,6,7],c=[-1,-1,-1,0,0,0],Z=g))
