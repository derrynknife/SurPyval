import json,collections,numpy as np
A,B=[{(d:=json.loads(s))['j']:d for s in open(f)} for f in('ob.jl','rsb.jl')]
print(len(A),len(B)); err=collections.Counter(); C=collections.Counter(); T=collections.defaultdict(lambda:[[],[]])
for j in A:
    a,b=A[j],B[j]
    if 'v' not in a or 'v' not in b: C['nofit',a.get('fit'),b.get('fit')]+=1; continue
    if a['p']!=b['p']: print('FIT',j,a['p'],b['p'])
    if a['w']!=b['w']: C['warn differ']+=1; print('W',j,a['nm'],len(a['w']),len(b['w']),[w[:150] for w in a['w'] if w not in b['w']][:3],'| was',[w[:150] for w in b['w'] if w not in a['w']][:3])
    for k in a['v']:
        x,y=a['v'][k],b['v'][k]; kk=k.split(':')[0] if 'param' not in k else k; T[kk][0].append(a['t'][k]); T[kk][1].append(b['t'][k])
        if isinstance(x,str): err['ob',x]+=1
        if isinstance(y,str): err['rsb',y]+=1
        if isinstance(x,str) or isinstance(y,str):
            if x!=y: print('E',j,k,x,y)
            continue
        for s,(p,q) in enumerate(zip(x,y)):
            if p==q or (p!=p and q!=q): C['same']+=1; continue
            r=abs(p-q)/max(abs(p),abs(q)) if np.isfinite(p) and np.isfinite(q) else np.inf
            C['<1e-6' if r<1e-6 else 'more']+=1
            if not r<1e-6: print('D',j,a['nm'],k,s,p,q,r)
print(C); print(err)
for k,(p,q) in T.items(): print(k,'ob mean/max',np.mean(p),max(p),'was',np.mean(q),max(q))
