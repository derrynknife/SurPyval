import time; exec(open("fz3.py").read().split("for s in range(480)")[0].replace("int(sys.argv[1]),int(sys.argv[2])","0,1"))
import textwrap; body=textwrap.dedent(open("fz3.py").read().split("if s%of!=part: continue\n")[1].split("    m,_=heard")[0])
for s in range(3,480,4):
    t=time.time(); exec(body); m,_=heard(lambda:getattr(sp,law).fit(x,c=c,n=cnt,**kw))
    if isinstance(m,str): continue
    r1=[]
    for way in (real,lambda *_:None):
        B._solved_together=way; mm=copy.deepcopy(m); r1.append(heard(lambda:mm.bootstrap(6,random_state=4)))
    (A,wa),(b,wb)=r1; same=(A==b) if isinstance(A,str) or isinstance(b,str) else (A.params.shape==b.params.shape and np.allclose(A.params,b.params,rtol=1e-6,atol=1e-12) and (A.failed,A.unverified,A.no_maximum)==(b.failed,b.unverified,b.no_maximum) and wa==wb)
    C["same" if same else "DIFF"]+=1; C[str(m.optimizer)]+=1
    if not same: print(s,n,kind,tl is not None,m.params,m.optimizer,"" if isinstance(A,str) or isinstance(b,str) else (len(A),len(b),A.unverified,b.unverified,A.no_maximum,b.no_maximum,[q[1][:150] for q in wa],[q[1][:150] for q in wb], A.params[:3].tolist(),b.params[:3].tolist()),flush=True)
print(dict(C))
