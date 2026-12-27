import io,contextlib,sys
with contextlib.redirect_stdout(io.StringIO()):
    from ind import *
    exec(open("widec.py").read().split("m=int(")[0].replace("sys.argv[1]","'d9'").replace("sys.argv[2]","'reh'"))
import warnings; warnings.simplefilter("ignore"); C=co.Counter()
W=np.r_[np.geomspace(1e-9,.02,40),np.linspace(.02,1,197)]
for k in sorted((k for k in S["now fitted"] if k[5]=="lfp"),key=str):
    x,c,tl,tr,Z=data(*k[:4]); T=np.unique(np.r_[x,tl[np.isfinite(tl)],tr[np.isfinite(tr)]]); A_=np.r_[T,(T[:-1]+T[1:])/2,T.min()/2]
    s=max((-nll(lambda t:np.where(t>=a,w,0.),x,c,tl,tr),a,w) for a in A_ for w in W); b=B[k]
    g="above the step" if b[0]>s[0]+1e-4 else "at it" if b[0]>s[0]-1e-3 else "BELOW it by %.3f"%(s[0]-b[0]); kind=(g.split(" by")[0],"warns" if b[4] else "SILENT"); C[kind]+=1
    print(k[:4],"now",round(b[0],4),b[1],"step",round(float(s[0]),4),"share %.3g"%s[2],g,kind[1])
print(C)
