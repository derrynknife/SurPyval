import pickle,numpy as np,collections
a,b=[pickle.load(open(f'lg/{q}.pkl','rb')) for q in ('lg','lgb')]; C=collections.Counter(); ex={}
for (j,k,u,p,q),(_,_,v,_,_) in zip(a,b):
    u=u+0.;v=v+0.
    d=~((u==v)|(np.isnan(u)&np.isnan(v)))
    e=np.array([x.tobytes()!=y.tobytes() for x,y in zip(np.ravel(u),np.ravel(v))]).any()
    if d.any() or e:
        w='nan bits' if not d.any() else 'finite' if (np.isfinite(u[d])&np.isfinite(v[d])).all() else 'nan/inf'; C[k,w]+=1; ex.setdefault((k,w),(j,p,q,u,v))
print(len(a),C); [print(k,e) for k,e in list(ex.items())[:6]]
