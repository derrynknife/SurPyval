import pickle,sys,numpy as np
for w in ('cause','nested'):
    a,b=[pickle.load(open(f'nf/{w}.{q}.pkl','rb')) for q in ('nf','rb')]; n=min(len(a),len(b)); mv=[];ends=0;st={}
    print(w,n,'fits; bounds time',sum(r.get('tb',0) for r in a[:n]),'before',sum(r.get('tb',0) for r in b[:n]),'fit time',sum(r.get('tf',0) for r in a[:n]),sum(r.get('tf',0) for r in b[:n]))
    print(' slowest ratio bounds',max(((x.get('tb',0)/y['tb'],x['rep']) for x,y in zip(a,b) if y.get('tb')),default=0))
    df=dp=0
    for x,y in zip(a,b):
        if isinstance(x['fit'],str) or isinstance(y['fit'],str):
            if x['fit']!=y['fit']: print(' FIT',x['rep'],x['fit'],y['fit'])
            continue
        st[x['fit'][2]]=st.get(x['fit'][2],0)+1
        dp=max(dp,np.max(abs(x['fit'][0]-y['fit'][0])/(1e-6+abs(y['fit'][0])))); df=max(df,x['fit'][1]-y['fit'][1])
        if x['fit'][2]!=y['fit'][2]: print(' LABEL',x['rep'],x['fit'],y['fit'])
        if x['w']!=y['w']: print(' WARN',x['rep'],set(x['w'])^set(y['w']))
        for k in x['b']:
            p,q=x['b'][k],y['b'][k]
            if isinstance(p,str) or isinstance(q,str):
                if str(p)!=str(q): print(' ERR',x['rep'],k,p,q)
                continue
            ends+=2
            for u,v in zip(p,q):
                if not(u==v or (np.isnan(u) and np.isnan(v))):
                    e=abs(u-v)/max(abs(v),1e-9); mv.append(e if np.isfinite(e) else 9)
                    if not e<1e-7: print(' MOVE',x['rep'],k,p,q,x['fit'][2])
    print(' ends',ends,'moved',len(mv),'most',max(mv,default=0),'| params most',dp,'nll higher by',df,st)
