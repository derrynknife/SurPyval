import json,collections,numpy as np
R=lambda t:{r['name']:r for p in '01' for r in map(json.loads,open(f'far_{t}_{p}.jsonl'))}
A,B=R('dv'),R('reg'); K=[k for k in A if k in B]; C=collections.Counter(); ex=collections.defaultdict(list)
o=lambda r:r.get('label') or 'error '+r['error']
for k in K:
    a,b=A[k],B[k]; C[o(a),o(b)]+=1; ex[o(a),o(b)].append(k)
print(len(K),'time %.0f %.0f median ratio %.2f'%(sum(A[k]['time'] for k in K),sum(B[k]['time'] for k in K),np.median([B[k]['time']/A[k]['time'] for k in K])))
for q,v in C.most_common(): print(v,q,ex[q][:3] if q[0]!=q[1] else '')
for k in K:
    a,b=A[k],B[k]
    if 'll' in a and 'll' in b:
        d=b['ll']-a['ll']
        if d<-1e-6*max(1,abs(a['ll'])): print('LOWER',k,d,o(a),o(b),a['width'],b['width'])
        if d>1e-6*max(1,abs(a['ll'])): print('higher',k,'%.4g'%d,o(a),'->',o(b),'width %.3g -> %.3g'%(a['width'],b['width']),np.round(a['params'],4).tolist(),np.round(b['params'],4).tolist())
n=0
for k in K:
    b=B[k]
    if b.get('label')=='local maximum' and A[k].get('label')!='local maximum':
        n+=1; print('LOCAL',k,b.get('check',[None])[0:2],b['check'][-1] if 'check' in b else None,'| centred',b.get('cen'),'own ll',round(b['ll'],4),'width',round(b['width'],3))
print([w for k in K for w in B[k]['warn'] if 'closes on' in w][:1],n)
