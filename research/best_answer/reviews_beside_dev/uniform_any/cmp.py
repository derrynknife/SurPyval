import json,glob,sys,collections as C,numpy as np
D=[json.loads(s) for f in sorted(glob.glob(sys.argv[1] if len(sys.argv)>1 else 'ua/r.*.jl')) for s in open(f)]; T=C.Counter(); bad=[]
for d in D:
    if 'ref' in d: T['noref '+d['ref'][:60]+' | '+d.get('err','fit')[:60]]+=1; continue
    B=d['best']; top=B[0] if B else [-9e99,0,0]; al,be,f,l=d['edge']; sp_=max(l-f,1e-9)
    far=lambda q: q[1]<f-1e4*sp_ or q[2]>l+1e4*sp_
    if 'p' in d:
        T[d['mx'],d['opt'],'gap' if d['gap'] else str(d['gap'])]+=1; e=1e-9*(1+abs(d['mine']))
        if abs(d['mine']-d['nll']*-1-0) >1e-6*(1+abs(d['mine'])) and abs(d['mine']-(-d['nll']+d['s']))>1e-6*(1+abs(d['mine'])): bad.append(('VALUE',d['j'],d['mine'],-d['nll']+d['s']))
        if d['mx']=='verified' and top[0]>d['mine']+1e-6+e: bad.append(('VERIFIED LOWER',d['j'],top[0]-d['mine'],top,d['p']))
        elif top[0]>d['mine']+1e-6+e: bad.append(('higher found',d['j'],d['mx'],top[0]-d['mine'],top,d['p'],d['gap']))
        # another as good?
        a,b=np.array(d['p'])/d['unit']
        alt=[q for q in B if q[0]>d['mine']-1e-11*(1+abs(d['mine'])) and abs(q[1]-a)+abs(q[2]-b)>1e-3*(b-a)]
        if alt and len(d['o'])<2: bad.append(('AS GOOD ELSEWHERE',d['j'],d['p'],alt[0],d['mine']))
    else:
        k=d['err'][:12]+(' level' if 'whole stretch' in d['err'] else ' toward' if 'highest towards' in d['err'] else ' '+d['err'][12:80]); T[k]+=1
        if 'LinAlg' in d['err'] or 'Arith' in d['err'] or 'Index' in d['err']: bad.append(('CRASH',d['j'],d['err']))
        if 'no Uniform is as' in d['err'] or 'was found' in d['err']:
            near=[q for q in B if not far(q)]
            lim=max([q[0] for q in B if far(q)] or [-9e99])
            if 'an ever' in d['err'] and 'narrower' not in d['err'] and near and near[0][0]>lim+1e-9: bad.append(('REFUSED, A LAW IS HIGHER',d['j'],near[0],lim,d['err'][60:200]))
            if 'was found' in d['err']: T['  toward, not shown']+=1
        if 'whole stretch' in d['err']:
            alt=[q for q in B if q[0]>=top[0]-1e-10*(1+abs(top[0])) and abs(q[1]-top[1])+abs(q[2]-top[2])>1e-6*sp_ or abs(q[1]-top[1])+abs(q[2]-top[2])>.2*(top[2]-top[1]) and q[0]>=top[0]-1e-10*(1+abs(top[0]))]
            if not alt: bad.append(('LEVEL?',d['j'],B[:3]))
    if d['t']>5: bad.append(('SLOW',d['j'],d['t'],d['m']))
print(len(D)); [print(v,k) for k,v in T.most_common()]; c=C.Counter(b[0] for b in bad); print(c); [print(b) for n in c for b in [q for q in bad if q[0]==n][:7]]
