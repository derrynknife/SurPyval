import json,collections
R=lambda t:{r['s']:r for p in '01' for r in map(json.loads,open(f't25_{t}_{p}.jsonl'))}
A,B=R('dv'),R('mst'); C=collections.Counter(); ex={}
for s in B:
    if s in A: k=(B[s]['mine'],'dev '+A[s]['out'],'branch '+B[s]['out']); C[k]+=1; ex.setdefault(k,[]).append(s)
for k,v in C.most_common(): print(v,k,ex[k][:4])
low=[(s,A[s]['ll'],B[s]['ll']) for s in B if s in A and A[s]['out'][:3]==B[s]['out'][:3]=='fit' and B[s]['ll']>A[s]['ll']+1e-6]; print('lower on the branch',low[:5])
seen=set()
for s,r in B.items():
    if r['mine'] and r['out']=='none':
        k=(r['mine'],r['ll'][:70])
        if k not in seen and len(seen)<9: seen.add(k); print(r['mine'],r['d'],r['x'],r['c'],r['e'],'\n    ',r['ll'][:420])
for k in ex:
    if k[0] and k[2]!='branch none': print('NOT REFUSED',k,[ (B[s]['d'],B[s]['x'],B[s]['c'],B[s]['e'],B[s]['ll']) for s in ex[k][:2]])
