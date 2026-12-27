exec(open("fz.py").read().split("for s in range(300)")[0].replace("int(sys.argv[1]),int(sys.argv[2])","0,1"))
src=open("fz.py").read().split("if s%of!=part: continue\n")[1].split("    m,_=heard")[0]
import textwrap; src=textwrap.dedent(src)
for s in (5,73,81,95,99,131,151,167):
    exec(src); m,_=heard(lambda:getattr(sp,law).fit(x,c=c,n=cnt)); t=float(np.median(x))
    for way,nw in ((real,"together"),(lambda *_:None,"one by one")):
        B._solved_together=way; mm=copy.deepcopy(m); b=mm.bootstrap(1000,random_state=3); v=np.array([float(np.ravel(q.sf(t))[0]) for q in (b.models if nw!="together" else [m.with_params(p) for p in b.params])]); e=float(np.ravel(m.sf(t))[0]); nr=np.abs(v-e)<1e-9
        print(s,law,n,nw,"near ties",nr.sum(),"below",(v[nr]<e).sum(),"above",(v[nr]>e).sum(),"bca",np.round(mm.cb([t],method="bca",n_boot=1000,random_state=3),5).tolist(),"percentile",np.round(mm.cb([t],method="bootstrap",n_boot=1000,random_state=3),5).tolist(),flush=True)
