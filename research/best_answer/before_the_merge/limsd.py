import json,collections
R=lambda *f:{r['name']:r for q in f for r in map(json.loads,open(q))}
A,B=R('lims_dv.jsonl'),R('lims_reg.jsonl')
for n,X in(('dev',A),('branch',B)):
    C=collections.Counter((r.get('mode'),r.get('label') or r['error'][:40], 'short' if r.get('short',0)>1e-5 else 'best' if 'short' in r else '-') for r in X.values()); print(n,len(X)); [print('  ',v,k) for k,v in C.most_common()]
for r in B.values():
    if r.get('short',0)>1e-5 or 'error' in r: print(r['name'],r['mode'],r.get('label') or r['error'][:160],'short %.3g'%r.get('short',0),'b',r.get('b'),'best',r.get('best'),'lim',r.get('lim'),r['warn'][:1])
