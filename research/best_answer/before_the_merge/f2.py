import json
A={};B={}
for t,D in(('dv',A),('reg',B)):
    for p in '01':
        for r in map(json.loads,open(f'far_{t}_{p}.jsonl')): D[r['name']]=r
for k in B:
    if k.split()[0] in('80','252','280','290','310','148'):
        a,b=A[k],B[k]; print('\n##',k); print(' dev',a['label'],a['ll'],a['params'],[w[:170] for w in a['warn']]); print(' reg',b['label'],b['ll'],b['params'],[w[:250] for w in b['warn']],'sf',b['more'],b['cen'])
