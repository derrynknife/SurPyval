import json,importlib.util,numpy as np,surpyval as sp,warnings
warnings.simplefilter('ignore')
R=lambda t:{r['name']:r for r in map(json.loads,open(f'new/pt_{t}.jsonl'))}
A,B=R('dv'),R('c1'); I=[k for k in A if k in B and A[k].get('label')=='not proven' and 'error' in B[k]]
s=importlib.util.spec_from_file_location('k','ptk.py'); K=importlib.util.module_from_spec(s); s.loader.exec_module(K); C={n:f for n,f,g in __import__('itertools').islice(K.cases(),700)}
for k in I+[k for k in A if k.split()[0]=='283']:
    a=A[k]; D,kw=C[k].__defaults__; print('\n##',k,'dev',a['ll'],a['params'],a['warn'][:1] and a['warn'][0][:90]); print('  ',B[k].get('text','')[:330])
    if 'IG' or 1:
        x=kw['x'];c=kw['c'];n=kw.get('n',np.ones(len(x)));tl=kw.get('tl')
        base=a['params']
        if 'InverseGaussian' in k:
            for m in (1,3,30,1e3,1e6):   # mu raised, theta and lam by a search
                from scipy.optimize import minimize
                g=lambda v:float(D._neg_ll_func(sp.SurpyvalData(x,c,n),base[0]*m,np.exp(v[0]),np.exp(v[1]),0.,0.,1.))
                z=min((minimize(g,[np.log(base[1])+u,np.log(base[2])],method='Nelder-Mead',options=dict(maxiter=2000,fatol=1e-12,xatol=1e-10)) for u in(0,.5)),key=lambda q:q.fun); print('   mu x',m,'%.8f'%-z.fun,np.exp(z.x))
        else:
            W=sp.Weibull.fit(x,c=c,n=n) if tl is None else None; print('   Weibull',None if W is None else (-W.neg_ll(),W.params))
