import json,sys,numpy as np,collections
A,B=({r['name']:r for r in map(json.loads,open(f))} for f in sys.argv[1:3]); n=lab=0; out=[]; oc=collections.Counter(); PASS=('verified','not proven')
for k in A:
    if k not in B: continue
    n+=1; a,b=A[k],B[k]; oc[(a.get('error') or a['label']),(b.get('error') or b['label'])]+=1
    if 'error' in a or 'error' in b or a['ll'] is None: continue
    p,q=np.array(a['params'],float),np.array(b['params'],float); d=b['ll']-a['ll']
    if p.shape==q.shape and np.nanmax(np.abs(p-q)/(1e-6+np.abs(p)))>.01: out.append((k,a['label'],b['label'],'%.3g'%d,['%.3g'%v for v in p],['%.3g'%v for v in q]))
print(sys.argv[2],'compared',n,'moved by over 1%:',len(out)); [print('   ',o) for o in out[:22]]; print('   outcomes that differ',{k:v for k,v in oc.items() if k[0]!=k[1]})
