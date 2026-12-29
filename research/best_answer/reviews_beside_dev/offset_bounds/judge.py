"""Each finite end beside ref.py: the deviance at it less the critical value, and that it is the furthest: judge.py FILE FROM TO"""
import sys; F,A,B=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); sys.argv=['x']; sys.path.insert(0,'ob'); import json; from ref import *; from run import case; from scipy.optimize import minimize; from scipy.stats import chi2,norm; import collections; np.seterr(all='ignore')
C=collections.Counter(); bad=[]
ST={"Weibull":lambda p:np.log(-np.log1p(-p)),"LogNormal":norm.ppf,"LogLogistic":lambda p:np.log(p/(1-p))}; TO={"Weibull":lambda s:np.log(-np.log(s)),"LogNormal":lambda s:norm.isf(s),"LogLogistic":lambda s:np.log(1/s-1)}
for s in open(F):
    d=json.loads(s); j=d["j"]
    if not A<=j<B or "v" not in d: continue
    nm,_,kw,_,u=case(j); lo,hi=kw['xl']/u,kw['xr']/u; c=np.where(lo==hi,0,np.where(np.isinf(hi),1,np.where(np.isinf(lo),-1,2))); x=np.where(c==-1,hi,lo); D=(x,np.where(c==2,hi,x),c,np.asarray(kw.get('n',np.ones(len(x))),float)); g=d["p"][0]/u; q=d["p"][1:]; loc,b=(np.log(q[0]/u),q[1]) if nm!="LogNormal" else (q[0]-np.log(u),1/q[1])
    f1=min(x[c==0]); level=float(nll(nm,D,g,-loc*b,b))+chi2.ppf(1-d["al"],1)/2
    def slice_(gap,z):
        G=f1-np.exp(gap); mid=np.log(np.median(x[x>G])-G)
        fun=lambda w:float(nll(nm,D,G,w[0]-np.exp(w[1])*mid,np.exp(w[1]))); y=minimize(lambda w:min(fun(w),1e10),z,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-10,maxiter=250)); return y.fun,y.x
    h=np.log(f1-g); mid=np.log(np.median(x[x>g])-g); z0=np.array([b*(mid-loc),np.log(b)]); E=[]
    rng=np.ptp(x)
    for way in(1,-1):
        a,z=h,z0
        while True:
            n_=a+way*.35
            if way>0 and n_>np.log(1e6*rng): E.append(np.log(1e6*rng)); break
            if way<0 and n_<np.log(rng)-50: E.append(n_); break
            v,z1=slice_(n_,z)
            if v>level:
                l,r_=a,n_
                for _ in range(45):
                    m=(l+r_)/2; v,z2=slice_(m,z)
                    if v>level: r_=m
                    else: l=m; z=z2
                E.append(l); break
            a,z=n_,z1
    top,bot=E
    def P(kind,val,t=None,zp=None):
        lo_,hi_=bot,top
        if kind in('z','q'):
            T=t if kind=='z' else val
            if T<=f1: lo_=max(lo_,np.log(f1-T)+1e-9) if T<f1 else lo_
            if lo_>hi_: return np.inf
        w=np.linspace(lo_,hi_,70) 
        if T_near(kind,t,val,lo_): w=np.sort(np.r_[w,lo_+(hi_-lo_)*np.logspace(-9,-1,30)])
        for _ in range(5):
            v,_x=profile(nm,D,f1-np.exp(w),kind,val,t,zp); m=int(np.argmin(v)); w=np.linspace(w[max(m-1,0)],w[min(m+1,len(w)-1)],13)
        return float(v.min())
    def T_near(kind,t,val,lo_): return kind in('z','q') and lo_>bot
    for k,ends in d["v"].items():
        if isinstance(ends,str): C["error"]+=1; continue
        name,a=k.split(":")
        for side,v in enumerate(ends):
            if not np.isfinite(v): C[name if name!='param' else a,'nan' if np.isnan(v) else 'inf']+=1; continue
            if a=="gamma":
                want=f1-np.exp(top if side==0 else bot); e=abs(v/u-want)/abs(want-g); C['gamma','ok' if e<1e-5 else 'OFF']+=1
                if e>=1e-5: bad.append((j,nm,k,side,v/u,want))
                continue
            if name=="sf":
                if v in(0.,1.): C['sf','0 or 1']+=1; continue
                kind,val,hat,ex=("z",float(TO[nm](v)),b*(np.log(max(float(a)/u-g,1e-300))-loc),dict(t=float(a)/u))
            elif name=="quantile": zp=float(ST[nm](float(a))); kind,val,hat,ex=("q",v/u,g+np.exp(loc+zp/b),dict(zp=zp))
            elif a in("alpha","mu"):
                if v==0: C[a,'0']+=1; continue
                kind,val,hat,ex=("loc",np.log(v/u) if a=="alpha" else v-np.log(u),loc,{})
            else:
                if v==0: C[a,'0']+=1; continue
                kind,val,hat,ex=("shape",v if a=="beta" else 1/v,b,{})
            at=2*(P(kind,val,**ex)-level); far=[P(kind,val+m*(val-hat),**ex)-level for m in(1e-4,.03,.5,3) if not(kind=="shape" and val+m*(val-hat)<=0)]; ok=abs(at)<2e-4 and min(far)>-1e-6; C[name if name!='param' else a,'ok' if ok else 'OFF']+=1
            if not ok: bad.append((j,nm,k,side,v,'deviance less critical %.3g'%at,'further out',['%.3g'%(2*q) for q in far],d['mx'],d['al']))
print(sorted(C.items(),key=str)); [print(q) for q in bad]
