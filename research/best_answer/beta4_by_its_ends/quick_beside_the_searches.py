"""The package with and without the quick bounds: ends, warnings and times."""
import sys,time,warnings,json
import numpy as np, surpyval as sp
from surpyval.univariate.parametric.distributions.beta4 import Beta4
D=type(sp.Beta4); own=D._lr_extremes; taken=[0,0]
def count(self,*a):
    r=own(self,*a);w=a[4];k=np.isfinite(r).any(1);taken[0]+=int(k.sum());taken[1]+=k.size;return r
off=lambda self,model,kind,at,crit,want:np.full((np.size(at),2),np.nan)
def ask(x,kw,q,which):
    D._lr_extremes=count if which else off
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always");m=sp.Beta4.fit(x,**kw);n0=len(w);t=time.perf_counter();taken[:]=[0,0]
        try:r=np.ravel(q(m)).tolist()
        except Exception as e:r=[type(e).__name__+str(e)[:80]]
        return r,time.perf_counter()-t,[str(v.message) for v in w[n0:]],tuple(taken),m.maximum
Q={"sf":lambda x:(lambda m:m.cb(np.quantile(x,[.1,.5,.9]),on="sf",method="lr")),"Hf up":lambda x:(lambda m:m.cb([np.quantile(x,.4)],on="Hf",method="lr",bound="upper")),
"qf":lambda x:(lambda m:m.quantile_cb([.05,.5],method="lr")),"alpha":lambda x:(lambda m:m.param_cb("alpha",method="lr")),"b":lambda x:(lambda m:m.param_cb("b",method="lr"))}
if __name__=="__main__":
    i,k=int(sys.argv[1]),int(sys.argv[2])
    jobs=[(s,q) for s in range(48) for q in Q]
    for s,q in jobs[i::k]:
        n=(40,60,100,200)[s%4];x=2+8*np.random.default_rng([2521,s]).beta(*((3,4),(2,2),(5,3))[s%3],n);kw=({},{},{"fixed":{"b":10.}},{})[(s//4)%4]
        new=ask(x,kw,Q[q](x),1)
        if new[4]=="no finite maximum" or not new[3][0]: print(json.dumps([s,n,q,"not taken",new[4],round(new[1],2)]),flush=True);continue
        old=ask(x,kw,Q[q](x),0)
        try: d=max(abs(a-b)/max(abs(b),1e-9) if a!=b else 0 for a,b in zip(new[0],old[0]))
        except TypeError: d=99
        print(json.dumps([s,n,q,new[3],"%.1e"%d,"same words" if new[2]==old[2] else ["WORDS",new[2],old[2]],round(new[1],2),round(old[1],1)]+([new[0],old[0]] if d>1e-6 else [])),flush=True)
