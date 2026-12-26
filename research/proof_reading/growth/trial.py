import sys,time,json;
from ref import *
from surpyval.recurrent import *
try: from surpyval.recurrent.parametric._growth_proof import prove_shape,best_answer
except ImportError: pass
from surpyval.utils.no_maximum import NoFiniteMaximumError
F=dict(GO=GoelOkumoto,YA=YamadaDelayedS,RA=RayleighDefects,MO=MusaOkumoto,PL=CrowAMSAA,DU=Duane,CL=CoxLewis)
import os
OFF=tuple(float(v) for v in os.environ.get("OFF","0,9").split(","))
SC=["exact","count","mixed","big","shift","cluster","ends","one","few","scale"]
def make(r,sc):
    rows=[];J=int(r.integers(1,5)); L=10.0; off=0.0
    if sc=="one": J=1
    if sc=="shift": off=10.0**r.uniform(*OFF)
    late=r.random()<.35
    for i in range(J):
        nwin=1+int(r.random()<.25); t=off+(3*r.random() if late or sc=="shift" else 0.0)
        for w in range(nwin):
            ln=float(r.exponential(L))+.5
            typ=r.random()
            cnt= sc in("count","big") or (sc in("mixed","shift","few","scale","one") and typ<.5)
            if cnt:
                e=np.sort(np.r_[r.random(int(r.integers(0,4))),1.0])*ln+t
                a=t
                for k,b in enumerate(e):
                    lam={"big":10**r.uniform(0,6),"few":.4}.get(sc,6/(k+1))
                    rows.append((i,a,float(b),int(r.poisson(lam))));a=float(b)
            else:
                m=int(r.integers(0,8)); 
                if sc=="few": m=int(r.integers(0,2))
                if sc=="cluster":
                    z=r.random()+10.0**-r.integers(2,12)*r.random(m); z=np.clip(z,1e-3,.999)
                elif sc=="ends":
                    q=10.0**-r.uniform(1,9,m); z=np.where(r.random(m)<(.0 if r.random()<.5 else .9),q,1-q)
                else: z=r.random(m)**r.choice([.4,1,2,3])
                z=np.sort(z)
                if m>1 and r.random()<.15: z[1]=z[0]
                a=t
                for v in t+ln*z: rows.append((i,a,float(v),None));a=float(v)
                rows.append((i,a,float(t+ln),0))
            t=rows[-1][2]+float(r.exponential(3))+.1
    if sc=="scale":
        k=10.0**r.uniform(-9,9); rows=[(i,a*k,b*k,n) for i,a,b,n in rows]
    return rows
def P_params(nm,s,rows):
    q="PL" if nm=="DU" else nm
    tot=sum(inc(q,s,a,b) for _,a,b,_ in rows); N=sum(1 if n is None else n for *_,n in rows)
    A=N/tot
    v={"GO":(A,s),"YA":(A,s),"RA":(A,1/mp.sqrt(abs(s))),"MO":(s*A,1/A),"PL":(A**(-1/s) ,s),"DU":(s,A),"CL":(mp.log(A) if A>0 else mp.nan,s)}[nm]
    return [float(x) for x in v]
def main(seed,count,names):
    r=np.random.default_rng(seed); C={}
    for k in range(count):
        sc=SC[k%len(SC)]; rows=make(r,sc); q=r.random(8)
        if not any(n is None or n>0 for *_,n in rows): continue
        try: d=data(rows)
        except Exception as e: C["data "+type(e).__name__]=C.get("data "+type(e).__name__,0)+1; continue
        nm=names[(k//len(SC))%len(names)]; f=F[nm]; pn="PL" if nm=="DU" else nm
        key=(nm,sc); tag=None; t=time.time(); m=None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: m=f.fit(d); tag=m.maximum
            except NoFiniteMaximumError as e: tag="refused"; msg=str(e)
            except Exception as e: tag="ERR "+type(e).__name__; print("ERR",nm,sc,seed,k,str(e)[:150])
        dt=time.time()-t
        C[(tag,)]=C.get((tag,),0)+1; C[nm,tag]=C.get((nm,tag),0)+1;C[sc,tag]=C.get((sc,tag),0)+1
        ev=sorted({b for *_,b,_n in [(0,b,0) for _,a,b,n in rows]}) 
        gaps=[y-x for x,y in zip(ev,ev[1:]) if y>x]; span=max(ev)-min(x[1] for x in rows)
        hi=5+ (float(mp.log10(span/min(gaps))) if gaps else 0)
        ex=[shape(nm,m.params)] if m is not None else []
        b=search(pn,rows,-7,min(hi,16),70,extra=[abs(e) for e in ex if np.isfinite(e)])
        lims=list(limit0(pn,rows).values())
        if m is not None:
            v=ll(nm,m.params,rows); short=b[0]-v
            if tag=="verified":
                over=float(short-M(m.maximum_gap))
                if over>1e-9: print("FALSE-VERIFIED",nm,sc,seed,k,mp.nstr(short,6),m.maximum_gap,m.params,rows if len(rows)<12 else len(rows))
                if abs(-m.neg_ll()-v)>1e-6: print("LLROUND",nm,sc,seed,k,mp.nstr(-m.neg_ll()-v,5))
                if lims and v<=max(lims): print("VERIFIED-BELOW-LIMIT",nm,sc,seed,k,mp.nstr(v-max(lims),5))
            elif tag!="verified": print("NP",tag,nm,sc,seed,k,"short",mp.nstr(short,4),"over limit",mp.nstr(v-max(lims),4) if lims else None, len(rows))
        elif tag=="refused":
            span_=[P(pn,s,rows) for s in ([b[1]*M(10)**12] if b[1] else [])]
            top=max(lims+span_+[mp.ninf])
            # interior maximum above every limit?
            edge=[P(pn,b[1]*M(10)**-4,rows),P(pn,b[1]*M(10)**4,rows)]
            if b[0]>max([top]+edge)+M(10)**-9: print("GOOD-REFUSED?",nm,sc,seed,k,"best-lim",mp.nstr(b[0]-top,5),mp.nstr(b[0]-max(edge),5),mp.nstr(b[1],5),msg[:90],rows if len(rows)<9 else len(rows))
        if dt>5: print("SLOW",nm,sc,seed,k,dt)
        # moved off
        if b[1] is not None and tag in("verified","not proven"):
            for t_,delta in enumerate((1e-5,1e-3,1e-1,1.0)):
                # shape at which P is lower by about delta
                sg=1 if q[t_]<.5 else -1; lo,hi_=M(0),M(8)
                for _ in range(30):
                    md=(lo+hi_)/2
                    if b[0]-P(pn,b[1]*mp.exp(sg*md),rows)>delta: hi_=md
                    else: lo=md
                s=b[1]*mp.exp(sg*hi_)
                p=P_params(nm,s,rows)
                if not all(np.isfinite(p)) or 0 in p[:1] and nm in("PL",): continue
                if q[4+t_%4]<.4:  # off by scale instead
                    p=P_params(nm,b[1],rows); N=sum(1 if n is None else n for *_,n in rows); z=1+np.sqrt(2*delta/N)
                    if nm in("GO","YA","RA"): p[0]*=z
                    elif nm=="DU": p[1]*=z
                    elif nm=="CL": p[0]+=np.log(z)
                    elif nm=="PL": p[0]*=z**(-1/p[1])
                    else: p[0]*=z;p[1]/=z
                    if not all(np.isfinite(p)): continue
                try: true=float(b[0]-ll(nm,p,rows))
                except Exception: continue
                out=prove_shape(f,d,p); C["moved"]=C.get("moved",0)+1
                if out is None: continue
                if out[0] is not None and out[0]<true-1e-9: print("MOVED-PROVEN",nm,sc,seed,k,delta,true,out[0],p)
                if out[1] is not None:
                    C["better"]=C.get("better",0)+1
                    if ll(nm,out[1],rows)<=ll(nm,p,rows): print("BETTER-WORSE",nm,sc,seed,k,delta,mp.nstr(ll(nm,out[1],rows)-ll(nm,p,rows),5))
    print(json.dumps({str(a):b for a,b in C.items()},indent=None))
if __name__=="__main__": main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3].split(","))
