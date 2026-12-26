import pickle,glob,sys,collections,numpy as np
from gen import make
which=sys.argv[1] if len(sys.argv)>1 else '*'
C=collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(f'out/chk_{which}.pkl')):
    fam=f.split('_')[1]
    for r in pickle.load(open(f,'rb')):
        d=make(fam,r['seed']); b=r['base']; sc=r['scale']; o=d['opt']; tag=f"{fam}{d.get('fam','')} {r['seed']} opt={o} n={np.sum(d['n']):g} c={sorted(set(d['c'].tolist()))} tl={d.get('tl') is not None} tr={d.get('tr') is not None}"
        st=lambda q: q.get('label') or ('REFUSED' if 'refused' in q else 'ERROR' if 'error' in q else '?')
        C[fam][(st(b),st(r))]+=1
        N=np.sum(d['n']); tol=1e-6+1e-9*max(1,abs(r['best']))+1e-10*N
        if 'params' in r:
            mine=r['at']; 
            if mine is not None and np.isfinite(mine) and abs(r['ll']/sc-mine)>1e-7+1e-9*abs(mine): print('LLDIFF',tag,r['ll']/sc,mine)
            if r['label']=='verified' and r['best']-r['ll']/sc>tol: print('*** FALSE VERIFIED',tag,r['params'],r['ll']/sc,r['nat'],r['best'])
            elif r['label']!='verified' and r['best']-r['ll']/sc>1e-3: print('  short, not verified',r['label'],tag,r['params'],r['ll']/sc,r['nat'],r['best'])
            if 'params' in b:
                if r['ll']<b['ll']-sc*(1e-9*max(1,abs(b['ll']/sc))): print('*** LOWER than base',tag,r['ll'],b['ll'],b['params'],r['params'])
                if not np.allclose(r['params'],b['params'],rtol=1e-4): print('  moved',tag,b['params'],r['params'],(r['ll']-b['ll'])/sc,st(b),st(r))
        if 'refused' in r:
            big=max(abs(np.log(np.abs(np.array(r['nat'],float))+1e-300)))
            print('  refused' + ('' if 'refused' in b else ' NEW'),tag,'best',np.round(r['best'],6),np.array(r['nat'],float), r['refused'][:0 if 'refused' in b else 170])
        if 'error' in r and 'error' not in b: print('*** NEW ERROR',tag,r['error'])
        if st(b)=='verified' and st(r)!='verified': print('*** LOST',tag,st(r))
        if st(r)=='not proven': print('  not proven',tag,r['params'],r['nat'],r['best'])
for k,v in C.items(): print(k,dict(v))
