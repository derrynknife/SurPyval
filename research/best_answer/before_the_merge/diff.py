"""python diff.py A* -- B* : A dev, B branch"""
import sys,json,numpy as np,collections
NN=3
import re
W=lambda z:re.sub(r'[-+0-9.e]*[0-9][-+0-9.e]*','#',z.replace('maximum found:','maximum:'))[:90]
i=sys.argv.index('--'); rd=lambda fs:{r['name']:r for f in fs for r in map(json.loads,open(f))}
A,B=rd(sys.argv[1:i]),rd(sys.argv[i+1:]); C=[k for k in A if k in B]; cnt=collections.Counter(); ex=collections.defaultdict(list)
def add(k,n,d): cnt[k]+=1; ex[k].append((n,d))
for k in C:
    a,b=A[k],B[k]
    oa='error '+a['error'] if 'error' in a else 'fit '+str(a['label']); ob='error '+b['error'] if 'error' in b else 'fit '+str(b['label'])
    add('outcome: %s -> %s'%(oa,ob),k,(b.get('text') or '')[:260] if oa!=ob else '')
    if 'error' not in a and 'error' not in b:
        if a['ll'] is not None and b['ll'] is not None:
            d=b['ll']-a['ll']
            if d<-1e-6*max(1,abs(a['ll'])*1e-3) : add('LOWER likelihood',k,d)
            elif d>1e-6: add('higher likelihood',k,d)
        if a['params'] and b['params'] and len(a['params'])==len(b['params']):
            p,q=map(np.array,(a['params'],b['params'])); r=np.nanmax(np.abs(p-q)/(1e-9+np.abs(p)))
            if r>1e-3: add('parameters moved by more than 0.1%',k,(float(r),a['ll'],b['ll'],p[:5].tolist(),q[:5].tolist()))
        for q,(u,v) in enumerate(zip(a.get('more') or [],b.get('more') or [])):
            if isinstance(u,str)!=isinstance(v,str): add('bound %d: refused on one side'%q,k,(str(u)[:150],str(v)[:150]))
            elif not isinstance(u,str):
                u,v=map(np.array,(u,v))
                if u.shape!=v.shape or np.any(np.isnan(u)!=np.isnan(v)): add('bound %d: nan or shape differs'%q,k,(u.tolist(),v.tolist()))
                elif u.size and np.nanmax(np.abs(u-v)/(1e-9+np.abs(u)))>1e-3: add('bound %d: moved by more than 0.1%%'%q,k,(u.tolist()[:6],v.tolist()[:6],a['ll'],b['ll']))
        for x in set(W(z) for z in a['warn'])-set(W(z) for z in b['warn']): add('warning lost: '+x[:90],k,'')
        for x in set(W(z) for z in b['warn'])-set(W(z) for z in a['warn']): add('warning new: '+x[:90],k,[z for z in b['warn'] if W(z)==x][0])
    elif 'error' in a and 'error' in b and a['text']!=b['text']: add('error text differs',k,(a['text'][:200],b['text'][:300]))
ta,tb=(np.array([X[k]['time'] for k in C]) for X in (A,B)); print('compared',len(C),'| time dev %.1f branch %.1f s; median ratio %.2f; slowest'%(ta.sum(),tb.sum(),np.median(tb/ta)),[(C[j],round(ta[j],2),round(tb[j],2)) for j in np.argsort(-(tb-ta))[:4]])
for k,v in sorted(cnt.items(),key=lambda t:-t[1]):
    print('%5d %s'%(v,k)); 
    if not (k.startswith('outcome') and k.split(' -> ')[0][9:]==k.split(' -> ')[1]):
        for e in ex[k][:NN]: print('        ',str(e)[:420])
