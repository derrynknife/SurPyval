import json,collections
R=lambda t:{k:v for p in '01' for k,v in json.load(open(f'rec_{t}_{p}.json')).items()}
A,B=R('rb'),R('rl'); print(len(A),len(B),A.get('STOP'),B.get('STOP'))
ok=[n for n in A if n in B and isinstance(A[n],list) and isinstance(B[n],list)]
print(len(ok),'errors',[ (n,B[n]) for n in B if isinstance(B[n],str)][:6])
print('saved differs:',[(n,A[n][:2],B[n][:2]) for n in ok if A[n][1]!=B[n][1]][:12])
print('own label != saved:',[(n,B[n][:2]) for n in ok if 'maximum' in B[n][1] and B[n][0]!=B[n][1]['maximum']][:8])
print('time',sum(A[n][2] for n in ok),sum(B[n][2] for n in ok),sorted(((B[n][2]-A[n][2],n) for n in ok))[-3:])
print(collections.Counter(str(B[n][1].get('maximum')) for n in ok))
