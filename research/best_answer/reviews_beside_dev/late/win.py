"""Gompertz regressions and frailties in windows (right, left, both; one end or each its own), units 0.001 to 1000, beside dev."""
import numpy as np,warnings,surpyval as sp,sys,json,time; warnings.simplefilter("ignore"); Gz=sp.Gompertz
part,of=int(sys.argv[1]),int(sys.argv[2]); out=open(sys.argv[3],"w")
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
for s in range(48):
    if s%of!=part: continue
    r=np.random.default_rng([9180,s]); n=[20,60][s%2]; a=[.1,.03,-.02,.5][(s//2)%4]; own=s%3==1; kind=["right","left","both"][(s//3)%3]; X=[];T=[];L=[];ZZ=[]
    while len(X)<n:
        z=r.normal(size=2); e=r.exponential(); arg=1+a*e/(.05*np.exp(.5*z[0])); y=np.log(arg)/a if arg>0 else 1e6; tr=(r.uniform(5,40) if own else 25.) if kind!="left" else np.inf; tl=(r.uniform(0,8) if own else 3.) if kind!="right" else 0.
        if tl<y<tr and y<1e4: X.append(y);T.append(tr);L.append(tl);ZZ.append(z)
    x,tr,tl,Z=map(np.array,(X,T,L,ZZ)); g=np.arange(n)%(n//4); W=dict() 
    for k in (1.,1e-3,7.,1e3):
        w={}
        if kind!="left": w["tr"]=tr*k
        if kind!="right": w["tl"]=tl*k
        F={"PH":lambda:sp.PH(Gz).fit(x*k,Z=Z,**w),"AFT":lambda:sp.AFT(Gz).fit(x*k,Z=Z,**w),"PO":lambda:sp.PO(Gz).fit(x*k,Z=Z,**w),"AFT one":lambda:sp.AFT(Gz).fit(x*k,Z=Z[:,:1],**w),"plain":lambda:Gz.fit(x*k,**w),"lfp":lambda:Gz.fit(x*k,lfp=True,**w)}
        if kind=="left": F["frailty units"]=lambda:sp.Frailty(Gz).fit(x*k,groups=g,tl=tl*k,entry_selects="units")
        for nm,f in F.items():
            t=time.time()
            try: m=f(); out.write(json.dumps([s,kind+("/own" if own else "/one")+" "+nm,k,ll(m)+n*np.log(k),str(m.maximum),np.ravel(np.asarray(m.params,float)).tolist(),time.time()-t])+"\n")
            except Exception as e: out.write(json.dumps([s,kind+("/own" if own else "/one")+" "+nm,k,None,"REF "+str(e)[:60],None,0])+"\n")
            out.flush()
