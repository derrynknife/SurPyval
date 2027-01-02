"""Which peak each rule keeps, on the sets of the trial."""
import sys; sys.path.insert(0,"../search")
import numpy as np, breakA as K, runhp as H
from full import close
truth={"6":[(30,3,.5),(100,5,.5)],"10":[(30,3,.5),(100,5,.5)],"20":[(30,3,.5),(100,5,.5)],"40 one":[(50,2,1)],"40 early":[(20,.8,.2),(100,4,.8)],"50 close":[(30,2,.5),(60,3,.5)],"80":[(30,3,.5),(100,5,.5)]}
g=np.geomspace(.01,1000,4000); cdf=lambda P:sum(w*-np.expm1(-(g/a)**b) for a,b,w in P)
def allpeaks(y):
    Q=dict(H.peaks(y,150,5)); Q.update(close(y)); 
    lim=3.7/np.diff(y).min(); return sorted([(v,p) for v,p in Q.items() if np.exp(max(p[2],p[4]))<lim],key=lambda t:-t[0])
def desc(p):
    w=1/(1+np.exp(-p[0])); P=[(np.exp(p[1]),np.exp(p[2]),w),(np.exp(p[3]),np.exp(p[4]),1-w)]; return sorted(P)
if __name__=="__main__":
    S=H.sets()
    for nm in S:
        y=np.unique(np.log(np.round(S[nm],2))); N=len(y); A=allpeaks(y); T=cdf(truth[nm]); print("##",nm,"N",N,"peaks",len(A),"truth",truth[nm])
        rules={"none":lambda P:True,"Nw>=2":lambda P:min(q[2] for q in P)*N>=2,"Nw>=3":lambda P:min(q[2] for q in P)*N>=3,"Nw>=5":lambda P:min(q[2] for q in P)*N>=5,"w>=.05":lambda P:min(q[2] for q in P)>=.05,"w>=.1":lambda P:min(q[2] for q in P)>=.1,"b<=10":lambda P:max(q[1] for q in P)<=10,"b<=20":lambda P:max(q[1] for q in P)<=20}
        best=min(A,key=lambda t:np.abs(cdf(desc(t[1]))-T).max())
        for k,f in rules.items():
            B=[t for t in A if f(desc(t[1]))]
            if not B: print("  %-7s none"%k); continue
            v,p=B[0]; P=desc(p); print("  %-7s %.3f"%(k,v)," + ".join("%.2f of W(%.0f, %.1f)"%(w,a,b) for a,b,w in P),"units %.1f"%(N*min(q[2] for q in P)),"dist %.3f"%np.abs(cdf(P)-T).max())
        print("  nearest the truth",round(best[0],3)," + ".join("%.2f of W(%.0f, %.1f)"%(w,a,b) for a,b,w in desc(best[1])),"dist %.3f"%np.abs(cdf(desc(best[1]))-T).max())
