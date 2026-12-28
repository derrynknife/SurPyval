import pickle,re,numpy as np,sys
num=lambda s:re.sub(r"\d[\d.e+-]*","#",s)
for w in ('logn','joint'):
    try: a,b=[{r['j']:r for r in pickle.load(open(f'lf/{w}.{q}.pkl','rb'))} for q in ('nf','rb')]
    except FileNotFoundError: continue
    K=[k for k in a if k in b]; ta=tb=0; mv=[]; n=0; slow=[]
    for k in K:
        x,y=a[k],b[k]
        if x['fit']!=y['fit']: print(' FIT',k,x['d'],x['fit'],y['fit'])
        if 'b' not in x: continue
        sa,sb=sum(x['t'].values()),sum(y['t'].values()); ta+=sa; tb+=sb; slow.append((round(sa/sb,2),k,x['d'],round(sb,1)))
        if [num(s) for s in x['w']]!=[num(s) for s in y['w']]: print(' WARN',k,x['d'],'only new',[s[:230] for s in x['w'] if num(s) not in map(num,y['w'])],'only old',[s[:230] for s in y['w'] if num(s) not in map(num,x['w'])])
        for q in x['b']:
            p,s=x['b'][q],y['b'][q]
            if isinstance(p,str) or isinstance(s,str):
                if p!=s: print(' ERR',k,q,p,s)
                continue
            for side,(u,v) in enumerate(zip(p,s)):
                n+=1
                if u==v or (np.isnan(u) and np.isnan(v)): continue
                e=(u-v)*(1 if side else -1)/max(abs(v),1e-12); mv.append((e if np.isfinite(e) else 9,k,q,side,u,v,x['d']))
    mv.sort(key=lambda t:-abs(t[0])); print(w,len(K),'fits',n,'ends; time',round(ta),'before',round(tb),'worst ratios',sorted(slow)[-3:]); print(' moved more than 1e-8:',sum(abs(m[0])>1e-8 for m in mv),'(+ is outward)'); [print('  %.2e'%m[0],*m[1:]) for m in mv[:12]]
