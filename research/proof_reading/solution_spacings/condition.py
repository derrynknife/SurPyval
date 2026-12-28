"""Fits by spacings on small data of every kind without a window: where one
answer is said to be proven by Theorem 5, does its condition on the ages hold?
Every data set of 1 to 4 rows on ages 2, 3, 5 with flags and counts drawn;
seeds 0..1499 fixed. Also windows that say nothing, weights, units."""
import warnings,collections,json,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
n=collections.Counter(); T="proofs/direct_moments_and_spacings: Theorem 5"
def cond(x,c,k):
    f=x[c==0]
    if len(set(f))>1: return True
    if k[c==0].sum()<2: return False
    return bool(np.any(x[c==-1]<f[0]) or np.any(x[c==1]>f[0]))
for s in range(1500):
    r=np.random.default_rng([77,s]); m=int(r.integers(1,5)); x=r.choice([2.,3.,5.],m); c=r.choice([0,0,1,-1],m); k=r.integers(1,3,m)
    nm=["Weibull","Gumbel","GumbelLEV","Logistic","LogLogistic","Normal","LogNormal"][s%7]; kw=[{},{},{"tl":0.} if nm in("Weibull","LogLogistic","LogNormal") else {"tl":-np.inf},{"tl":1.},{"tr":9.}][s%5]
    try: M=getattr(sp,nm).fit(x,c=c,n=k,how="MPS",**kw)
    except Exception as e: n["no fit "+type(e).__name__]+=1; continue
    q=M.solution.count_optima(); w=("tr" in kw) or kw.get("tl")==1.
    ok=cond(x,c,k); n[q.how,q.theorem==T,"condition",ok,"window",w,M.maximum]+=1
    if q.theorem==T and (not ok or w): print("WRONG",s,nm,x,c,k,kw,M.maximum,M.params)
    if ok and not w and q.how!="exactly" and n["shown"]<6: n["shown"]+=1; print("silent",s,nm,x,c,k,M.maximum)
    for tag,o in (("saved",sp.from_dict(json.loads(json.dumps(M.to_dict())))),("with data",sp.from_dict(json.loads(json.dumps(M.to_dict(with_data=True)))))):
        a=o.solution.count_optima(); 
        if (a.number,a.how)!=(q.number,q.how): n["changed by saving",tag,q.how,a.how]+=1
    str(M.solution); 
for a,b in sorted(n.items(),key=str): print(b,a)
