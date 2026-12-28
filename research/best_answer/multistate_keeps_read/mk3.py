exec(open("../mk1.py").read().split("k,Z=spells(200,1)")[0]); import time,pickle
O={}; end=time.time()+float(sys.argv[2])
def put(k,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=repr(np.asarray(f(),float).tolist())
        except Exception as e: v=type(e).__name__+str(e)[:200]
    O[k]=(v,[str(i.message) for i in w])
for s in range(int(sys.argv[3])):
    if time.time()>end: break
    k,Z=spells([12,25,60][s%3],[122,s])
    try: M={"cox":C.fit(Z=Z,**k),"plain":P.fit(**k,clock=["forward","reset"][s%2]),"reg":R.fit(Z=Z,**k,clock=["forward","reset"][s%2])}
    except Exception as e: O[s]=repr(e)[:80]; continue
    r=np.random.default_rng([123,s])
    for q in range(8):
        x=np.round(r.uniform(.5,15,int(r.integers(1,4))),1); st=["well","ill","dead"][int(r.integers(3))]; fr=[None,"well","ill"][int(r.integers(3))]; z=[float(r.integers(2))]; al=[.05,.2][int(r.integers(2))]; a=dict(from_state=fr,alpha_ci=al)
        put((s,q,"cox"),lambda:M["cox"].cb(x,z,st,method="bootstrap",n_boot=15,random_state=int(q%3),**a))
        put((s,q,"plain"),lambda:M["plain"].cb(x,st,**a)); put((s,q,"plain los"),lambda:M["plain"].length_of_stay_cb(x,st,**a))
        put((s,q,"reg"),lambda:M["reg"].cb(x,z,st,**a))
pickle.dump(O,open(sys.argv[1],"wb")); print(len(O))
