import json,collections
R=lambda t:{r['s']:r for r in map(json.loads,open(f't26_{t}.jsonl'))}
A,B=R('dv'),R('mst'); C=collections.Counter(); ex={}
for s in B:
    if s in A: k=(B[s]['mine'],'dev '+A[s]['r'][0],'br '+B[s]['r'][0]); C[k]+=1; ex.setdefault(k,[]).append(s)
for k,v in C.most_common(): print(v,k,ex[k][:3])
for k in ex:
    if (k[0] and k[2]!='br NoFiniteMaximumError') or (not k[0] and 'not proven' in k[1] and 'br not' not in k[2] and 'verified' not in k[2]):
        for s in ex[k][:3]: print(k,B[s]['d'],B[s]['x'],B[s]['c'],B[s]['e'],'\n   dev',A[s]['r'],'\n   br',B[s]['r'])
print('dev fits of refused data:',[(A[s]['d'],A[s]['r'][0],[float('%.3g'%v) for v in A[s]['r'][2]]) for s in B if s in A and B[s]['mine'] and len(A[s]['r'])==3][:8])
print({B[s]['r'][1][:230] for s in B if B[s]['mine'] and len(B[s]['r'])==2})
