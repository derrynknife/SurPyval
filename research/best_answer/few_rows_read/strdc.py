import pickle,sys,numpy as np,collections
a,b=(pickle.load(open(f,"rb")) for f in sys.argv[1:3]); print(len(a),len(b))
names=["log_sf","log_ff","log_df","cf","bd0","sum","h","Gam"]; lay=["::2","::-1","2n.T","F","f32","bcast"]
C=collections.Counter(); w=collections.defaultdict(float); i=0; ex={}
for t in range(300):
    for l in lay:
        for nm in names:
            p,q=a[i],b[i]; i+=1
            if p!=q:
                C[nm,l]+=1; ex.setdefault((nm,l),(t,len(p),len(q)))
                for dt in (np.float64,np.float32):
                    if len(p)==len(q):
                        P,Q=np.frombuffer(p,dt),np.frombuffer(q,dt)
                        with np.errstate(all="ignore"): w[nm,l,dt.__name__]=max(w[nm,l,dt.__name__],float(np.nanmax(abs(P/Q-1))))
    if t<40:
        if a[i]!=b[i]: C["nll"]+=1
        i+=1
print(dict(C)); print(dict(w)); print(ex)
