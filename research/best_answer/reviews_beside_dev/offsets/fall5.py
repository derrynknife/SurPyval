exec(open("parts/fallc.py").read().split("for k in K:")[0])
import time; C=collections.Counter(); ch=0; ta=tb=0
def at(i,r):
    nm,how,x,c,n,fx,s=data(i); f0=x[c==0].min(); w=np.ptp(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: return float(getattr(sp,nm).fit(x,c=c,n=n,how=how,offset=True,fixed={**fx,"gamma":float(f0-r*w)}).res.fun)
        except Exception: return np.nan
for k in K:
    r=A[k].get("r")
    if r is None or r<3 or A[k]["w"]: continue
    nm,how,x,c,n,fx,s=data(k); t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=getattr(sp,nm).fit(x,c=c,n=n,how=how,offset=True,fixed=fx or None)
    tb+=time.time()-t; ta+=A[k]["t"]; told=any(issubclass(v.category,UserWarning) for v in w); ch+=[float(v) for v in m.params]!=A[k]["p"] or float(m.gamma)!=A[k]["g"]
    f=A[k]["f"]; a,b=at(k,10*r),at(k,1000*max(r,10)); near=min([at(k,q) for q in(.1,1,2.5)]); falls=a<f-1e-8 and b<f-1e-8 or r>100
    C[how,nm if nm in("ExpoWeibull","Gompertz") else "other","3-10" if r<10 else "10-100" if r<100 else ">100","falls" if falls else "best there","told" if told else "silent"]+=1
    if told and near<min(a,b)-1e-9: print("told, but better near",k,nm,how,"r %.3g"%r,"f",f,"near",near-f,"far",a-f,b-f)
    if told!=falls and r>=10: print("MISMATCH",k,nm,how,r,a-f,b-f)
print("answers changed",ch,"seconds",round(ta),round(tb)); [print(*k,v) for k,v in sorted(C.items())]
