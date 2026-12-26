"""python run.py kinds.py part nparts seconds out.jsonl : fits each case of kinds.cases(), writes what a user gets"""
import sys,json,time,warnings,importlib.util,numpy as np
np.seterr(all='ignore'); spec=importlib.util.spec_from_file_location('k',sys.argv[1]); K=importlib.util.module_from_spec(spec); spec.loader.exec_module(K)
part,n,secs=int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); out=open(sys.argv[5],'w'); T0=time.time()
def par(m):
    for a in ('params','theta','beta','coefficients'):
        v=getattr(m,a,None)
        if v is not None and not callable(v):
            try: return [float(q) for q in np.ravel(np.asarray(v,float))][:40]
            except Exception: pass
def ll(m):
    for a in ('neg_ll','_neg_ll','log_likelihood','loglik','log_lik'):
        v=getattr(m,a,None)
        if v is None: continue
        try: v=float(v() if callable(v) else v); return -v if 'neg' in a else v
        except Exception: pass
def more(m,g):
    if not g: return None
    out=[]
    for q in g[0]:
        try: out.append([float(v) for v in np.ravel(np.asarray(q(m),float))])
        except Exception as e: out.append(type(e).__name__+': '+str(e)[:120])
    return out
for j,(name,f,*g) in enumerate(K.cases()):
    if j%n!=part: continue
    if time.time()-T0>secs: break
    r=dict(name=name); t=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f(); r.update(params=par(m),ll=ll(m),label=getattr(m,'maximum',None),more=more(m,g))
        except Exception as e: r.update(error=type(e).__name__,text=str(e)[:700])
    r['time']=time.perf_counter()-t; r['warn']=sorted({type(q.message).__name__+': '+str(q.message)[:900] for q in w}); out.write(json.dumps(r)+'\n'); out.flush()
