import numpy as np,surpyval as sp,warnings,itertools,collections
from fractions import Fraction as Fr
from surpyval.univariate.parametric import _maximum_exists as me
warnings.simplefilter("ignore"); np.seterr(all="ignore")
for k in (10,10**5,10**7,10**9):
    # 1 of 2 failed by the first age, k+1 of 2k+1 in all: Theorem 4, part 2: there is a highest point
    x=[1.,1.,2.,2.]; c=[-1,1,-1,1]; n=[1,1,k,k-1]
    for d in (sp.Exponential,sp.Rayleigh):
        try: m=d.fit(x,c=c,n=n,lfp=True); print(k,d.name,"fitted",m.maximum,m.maximum_exists)
        except Exception as e: print(k,d.name,"REFUSED",type(e).__name__,str(e)[:120])
# small samples, all three: read_data against the page, exactly
def theorem4(rows):  # (age,failed,n)
    ages=sorted({a for a,_,_ in rows}); F=sum(n for _,f,n in rows if f); N=sum(n for *_,n in rows); 
    if F==0: return False
    if F==N: return False
    f1=sum(n for a,f,n in rows if a==ages[0] and f); n1=sum(n for a,_,n in rows if a==ages[0])
    if Fr(f1,n1)<Fr(F,N): return True
    flat=all(Fr(sum(n for a,f,n in rows if a<=t and f),sum(n for a,_,n in rows if a<=t))>=Fr(F,N) for t in ages)
    return ("level" if len(ages)==1 else False) if flat else None
C=collections.Counter()
kinds=[(a,f) for a in(1.,2.,3.) for f in(True,False)]
for size in range(1,8):
    for rs in itertools.combinations_with_replacement(kinds,size):
        want=theorem4([(a,f,1) for a,f in rs]); data=sp.SurpyvalData([a for a,_ in rs],c=[-1 if f else 1 for _,f in rs])
        an=me.read_data(sp.Exponential,data,False,True,False,{},1.); got="level" if an.level else False if an.refusal else True if an.limit is None else None
        C[str(want),str(got)]+=1
print("Exponential, up to 7 units at 3 ages: page against code",dict(C))
