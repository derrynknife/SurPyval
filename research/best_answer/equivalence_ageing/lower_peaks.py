import sys,time,warnings,collections,numpy as np,surpyval as sp
warnings.simplefilter("ignore"); np.seterr(all="ignore")
from surpyval.utils.no_maximum import estimates_only,NoFiniteMaximumError
from surpyval.tests.univariate.test_profile_proof import _clocks,_serviced,FAMILIES
rng=np.random.default_rng(int(sys.argv[1])); C=collections.Counter(); t0=time.time(); i=0; big=[]
while time.time()-t0<75:
    i+=1; name=FAMILIES[i%5]; kw={}
    if i%2:
        x,x2,k,n=_clocks(rng,name); f=getattr(sp,name+"Equivalence"); a=(x,x2); w="clocks"
    else:
        x,q,k,n=_serviced(rng,name); f=getattr(sp,name+"ServiceAgeing"); a=(x,q); w="exp"
        if i%4==0: kw=dict(rate="power",fixed={"p":1.}); w="power"
    try:
        with estimates_only(): old=f.fit(*a,c=k,n=n,**kw)
        new=f.fit(*a,c=k,n=n,**kw)
    except (ValueError,NoFiniteMaximumError): continue
    d=old.neg_ll()-new.neg_ll(); C[w,"fits"]+=1
    if d>1e-6: C[w,"higher now"]+=1; big.append((round(d,4),w,name,old.maximum,new.maximum,old.params.round(3).tolist(),new.params.round(3).tolist(),i))
    if d<-1e-7: C[w,"LOWER now"]+=1; print("lower",d,w,name,i)
print(sorted(C.items())); [print(b) for b in sorted(big,reverse=True)[:6]]
