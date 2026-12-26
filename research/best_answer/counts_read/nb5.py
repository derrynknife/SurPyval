import numpy as np,surpyval as sp,warnings,pickle
from gen import make,rows_to_data
from surpyval.univariate.parametric import _negative_binomial_maximum as M
warnings.simplefilter('ignore'); np.seterr(all='ignore')
for s in (18,186,192,211,112):
    d=make('NB',s); m=sp.NegativeBinomial.fit(rows_to_data(sp,d),**d['opt']); k=np.asarray(d['xr'])>0
    for q in ('xl','xr','c','n','w'):
        if d.get(q) is not None: d[q]=np.asarray(d[q])[k]
    R=M._rows(rows_to_data(sp,d)); r,p=m.params; t=np.array([1/r]); S=np.log(r*(1-p)/p); v,_,_,o=R.at(R._table(t),t,np.array([S])); fit=v[0]-o[0]; R.found[t[0]]=S; l=R.least_r(fit)
    g=np.geomspace(l,1,25); P=R.profile(1/g)-fit; bad=g[~np.isfinite(P)]; print(s,'r',r,'least',l,'no value at r',bad.round(8).tolist()[:4],'..',bad.max() if len(bad) else None,'highest elsewhere',np.max(P[np.isfinite(P)]))
    if s in(186,): print('   ',list(zip(d['xl'].astype(int).tolist(),d['xr'].astype(int).tolist(),d['c'].tolist(),d['n'].tolist())))
B={r['seed']:r for a in (0,60,120,180,240) for r in pickle.load(open(f'out/base_H_{a}.pkl','rb'))}; T={'low':0,'n':0}
for s in [36,237,255,116,40,141]+list(range(0,60)):
    b=B[s]
    if 'params' not in b: continue
    d=make('H',s)
    try: m=sp.Hypoexponential.fit(rows_to_data(sp,d),stages=2)
    except Exception as e: continue
    T['n']+=1; low=-m.neg_ll()-b['ll']; bad=low< -1e-9*max(1,abs(b['ll'])); T['low']+=bad
    if bad: print('H lower',s,low,m.maximum,b['label'])
print('Hypoexponential against dev',T)
