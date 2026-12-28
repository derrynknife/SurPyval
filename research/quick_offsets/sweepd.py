import json,sys,glob,numpy as np,collections
C=collections.Counter(); ta=tb=0
for f in sys.argv[1:]:
    for l in open(f):
        q=json.loads(l); a,b=q[-1]; ta+=a[1]; tb+=b[1]; C['asked']+=1; back=bool(a[3]); C['why '+str(a[3])]+=1
        h=q[:9]+[[round(v,4) for v in q[9]]]
        if isinstance(a[0],str) or isinstance(b[0],str):
            if a[0]!=b[0]: print('WORDS',h,a[0],b[0])
            continue
        if a[2]!=b[2]: C['warnings differ']+=1; print('WARN',h,a[0],b[0],a[2],b[2])
        x,y=np.array(a[0],float),np.array(b[0],float)
        if x.shape!=y.shape: print('SHAPE',h); continue
        w=np.nanmax(np.abs(y[np.isfinite(y)]),initial=0); L=abs(y[-1]-y[0]) if len(y)==2 and np.isfinite(y).all() else w
        same=(x==y)|(np.isnan(x)&np.isnan(y))|(np.abs(x-y)<=2e-6*max(L,1e-300))
        if not same.all(): C['moved']+=1; print('MOVED',h,a[0],b[0],[ 'out' if (i==0 and p<q_) or (i==1 and p>q_) else 'in' for i,(p,q_) in enumerate(zip(x,y))],a[3])
print(*C.items(),sep='\n'); print('s quick',round(ta,1),'today',round(tb,1))
