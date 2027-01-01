# how many samples settle, how fast, and does the list hold every peak that the climbs know within `delta` of the best
import sys,time,numpy as np; sys.path.insert(0,"."); np.seterr(all="ignore")
import ceilings2 as M; from mixcert import sample; from mixrule import em
def known(x):
    n=len(x); y=np.log(x); r=[np.stack([np.arange(n)<c,np.arange(n)>=c],1) for c in range(2,n-1,max(1,n//40))]
    for m in (2,3,4,6):
        for i in np.argsort(y[m-1:]-y[:n-m+1])[:5]: q=np.zeros(n); q[i:i+m]=1; r.append(np.stack([q,1-q],1))
    w,a,b,ll,tot,ok=em(x,np.stack(r).astype(float)*.998+.001,5000); ok&=(b.max(1)<M.BMAX)&(b.min(1)>M.BMIN)&(w.min(1)>M.WLO); K=[]
    for i in np.where(ok)[0]:
        k=int(w[i,0]>w[i,1]); o=1-k; c=np.array([np.log(b[i,k]),np.log(a[i,k])-y.mean(),np.log(b[i,o]),np.log(a[i,o])-y.mean(),w[i,k]]); v=M.find(c,y-y.mean())
        if v is None or not v[1] or v[0][4]>.5+1e-9: continue
        if not any(np.abs(v[0]-q[0]).max()<1e-3 for q in K): K.append((v[0],ll[i]))
    return sorted(K,key=lambda q:-q[1])
if __name__=="__main__":
    rng=np.random.default_rng(int(sys.argv[1])); end=time.time()+float(sys.argv[2]); delta=float(sys.argv[3]); ns=list(map(int,sys.argv[4].split(','))); LIM=float(sys.argv[5]); j=0
    while time.time()<end-5:
        n=ns[j%len(ns)]; j+=1; x=sample(rng,n); ly=np.log(x); M.BMAX=3.7/np.diff(ly).min(); M.BMIN=2.087/(ly[-1]-ly[0]); M.PLO,M.PHI=np.log(M.BMIN),np.log(M.BMAX); M.WLO=0.; K=known(x)
        if not K: print(n,"no sensible peak"); continue
        y=np.log(x); b=1.; 
        for _ in range(200): q=np.exp(b*(y-y.max())); s=(q*y).sum()/q.sum(); b=max(b-(1/b+y.mean()-s)/(-1/b**2-((q*y*y).sum()/q.sum()-s*s)),b/2)
        a=np.exp(y.max())*np.exp(b*(y-y.max())).mean()**(1/b); one=(np.log(b/a)+(b-1)*np.log(x/a)-(x/a)**b).sum()
        r=M.prove(x,K[0][1],min(LIM,end-time.time()),eps=-delta-.001); near=[k for k in K if k[1]>K[0][1]-delta-.0005]; got=[p[0] for p in M.prove.points if p[1]]
        hit=sum(any(np.abs(k[0]-g).max()<1e-3 for g in got) for k in near)
        h=lambda u:(lambda p1,a1,p2,a2,w:np.log(w*np.exp(p1+np.exp(p1)*(y-y.mean()-a1)-np.exp(np.exp(p1)*(y-y.mean()-a1)))+(1-w)*np.exp(p2+np.exp(p2)*(y-y.mean()-a2)-np.exp(np.exp(p2)*(y-y.mean()-a2)))).sum()-y.sum())(*u)
        print(n,"gain over one Weibull",round(K[0][1]-one,1),"steepest allowed",round(M.BMAX),"shapes of the highest",np.exp(K[0][0][[0,2]]).round(1),"share",K[0][0][4].round(2),"| settled",r[0],"time",round(r[4],1),"| known within delta",len(near),"listed",hit,"| heights listed",sorted([round(h(g)-K[0][1],2) for g in got],reverse=True)[:6],"left",r[5],flush=True)
