"""CompetingRisks on random data, everything said.  OUT HOW"""
import sys,json,warnings,numpy as np,surpyval as sp; np.seterr(all="ignore")
def data(s):
    r=np.random.default_rng([s,2512]); n=int(r.choice([2,3,5,9,25,80])); x=r.integers(1,8,n).astype(float) if r.random()<.6 else np.round(r.exponential(5,n),3)+.01; K=int(r.choice([1,2,3])); e=np.array([None if v<.25 else "abc"[int(q)%K] for v,q in zip(r.random(n),r.integers(0,9,n))],dtype=object); k=dict(x=x,e=e)
    if s%5==1: k["n"]=r.integers(1,5,n)
    if s%5==2: k["w"]=np.round(r.uniform(.2,3,n),3)
    if s%5==3: k["tl"]=np.maximum(x-r.integers(1,5,n),0)*(r.random(n)<.6)
    if s%5==4 and s%2: k["n"]=r.integers(1,3,n); k["tl"]=x*.4
    if s%25==4: k["c"]=np.where(np.array([v is None for v in e]),1,np.where(r.random(n)<.3,-1,0))
    if s%25==9: k["xl"]=x; k["xr"]=np.where(r.random(n)<.5,x+1.5,x); del k["x"]
    if s%7==0 and e[0] is not None: x[0]=x.max()+1 if "xl" not in k else x[0]; e[0]="a"
    return k,(0,1000.) if s%6==5 else None
def j(v): return json.loads(json.dumps(np.asarray(v,dtype=float).tolist() if not isinstance(v,(str,dict)) else v,default=lambda o:np.asarray(o).tolist()))
def ev(k,sup,how):
    o={}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.CompetingRisks.fit(**k,**({} if how=="default" else {"how":how}))
        except Exception as e: return {"ERR":type(e).__name__+str(e)[:200]},None
        if sup: m.set_support(*sup)
        X=np.asarray(k.get("x",k.get("xl")),float); q=np.unique(np.r_[0,X,X+.3,X.max()+3]); ks=[None]+list(m.event_idx_map); wn=len(w); 
        def t(nm,f):
            try: o[nm]=j(f())
            except Exception as e: o[nm]="ERR "+type(e).__name__+": "+str(e)[:150]
        for ek in ks:
            for f in("sf","ff","Hf","hf","df"): t(f"{f}|{ek}",lambda:getattr(m,f)(q,event=ek))
            for on in("sf","ff","Hf"):
                for bt in("log-log","plain","log"):
                    if bt=="log-log" or s%3==0: t(f"cb {on} {bt}|{ek}",lambda:m.cb(q,event=ek,on=on,bound_type=bt))
            if ek is not None:
                t(f"cif|{ek}",lambda:m.cif(q,ek)); t(f"iif|{ek}",lambda:m.iif(q,ek)); t(f"cb cif|{ek}",lambda:m.cb(q,ek)); t(f"rmtl|{ek}",lambda:m.rmtl(float(np.median(X)),ek)); 
                if s%20==0: t(f"cb cif boot|{ek}",lambda:m.cb(q,ek,method="bootstrap",n_boot=15,random_state=1))
        o["max"]=[str(m.maximum),str(m.maximum_gap)]; o["q"]=q.tolist(); o["repr"]=repr(m); o["warn fit"]=[str(v.message)[:200] for v in w[:wn]]; o["warn rest"]=sorted({str(v.message)[:120] for v in w[wn:]})
        try: d=json.loads(json.dumps(m.to_dict()))
        except Exception as e: d="ERR "+str(e)[:100]
    return o,d
if __name__=="__main__":
    out=[]
    for s in range(400): k,sup=data(s); out.append(ev(k,sup,sys.argv[2]))
    json.dump(out,open(sys.argv[1],"w")); print(sys.argv[2],len(out),sum("ERR" in o for o,_ in out))
