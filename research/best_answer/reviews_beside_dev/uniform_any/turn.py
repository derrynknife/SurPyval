"""Each sample of run.py beside itself shifted, scaled, turned, reordered and with far ends for none: turn.py FROM TO"""
import sys; A,B=int(sys.argv[1]),int(sys.argv[2]); sys.argv=['x']; exec(open('ua/run.py').read().split('if __name__')[0]); warnings.simplefilter('ignore')
def fit(kw,back):
    try: M=sp.Uniform.fit(**kw); a,b=sorted(back(np.asarray(M.params,float))); return M.maximum,a,b
    except Exception as e: s=str(e); return ('level' if 'whole stretch' in s else 'toward' if 'highest towards' in s else type(e).__name__+s[:40],)
def turned(k): 
    o=dict(xl=-np.asarray(k['xr'],float),xr=-np.asarray(k['xl'],float)); 
    if 'tl' in k: o.update(tl=-np.asarray(k['tr'],float),tr=-np.asarray(k['tl'],float))
    if 'n' in k: o['n']=k['n']
    return o
import collections; C=collections.Counter()
for j in range(A,B):
    kw,d=case(j); u=d['unit']; kw={k:(np.asarray(v)/u if k!='n' else v) for k,v in kw.items()}; base=fit(kw,lambda p:p)
    if base[0] not in('verified','not proven','level','toward'): continue
    ages=[k for k in kw if k!='n']; f=np.concatenate([kw[k] for k in ages]); f=f[np.isfinite(f)]; w=max(f.max()-f.min(),1.); r=np.random.default_rng(j); p=r.permutation(d['m'])
    V={'turned':(turned(kw),lambda q:-q),'order':({k:np.asarray(v)[p] for k,v in kw.items()},lambda q:q)}
    for s in (1e4*w,1e9*w): V['shift %g'%(s/w)]=({k:(v+s if k in ages else v) for k,v in kw.items()},lambda q,s=s:q-s)
    V['scale']=({k:(v*3.7e-5 if k in ages else v) for k,v in kw.items()},lambda q:q/3.7e-5)
    k={q:(np.clip(v,-1e15*w,1e15*w) if q in ('tl','tr') else np.clip(v,-1e14*w,1e14*w) if q in ages else v) for q,v in kw.items()}
    if 'tl' in k: k['xl']=np.maximum(k['xl'],np.where(k['tl']>-1e13*w,k['tl'],-np.inf)); k['xr']=np.minimum(k['xr'],np.where(k['tr']<1e13*w,k['tr'],np.inf))
    V['far']=(k,lambda q:q)
    for n,(k,back) in V.items():
        g=fit(k,back); same=g[0]==base[0] and (len(g)<3 or max(abs(g[1]-base[1]),abs(g[2]-base[2]))<=2e-5*(base[2]-base[1])+(1e-6*w if '1e+09' in n else 0)); C[n,'same' if same else 'other']+=1
        if not same: print(j,n,base,g,d['kind'],d['win'],flush=True)
print(C)
