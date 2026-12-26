import importlib.util,time,warnings; warnings.simplefilter('ignore')
s=importlib.util.spec_from_file_location('k','frk.py'); K=importlib.util.module_from_spec(s); s.loader.exec_module(K); T=time.time()
for i,(n,f,*_) in enumerate(K.cases()):
    if time.time()-T>100: break
    if i%3 or 'failures and' in n: continue
    X,c,Z,inv,fam=f.__defaults__[1:]
    try: m=f()
    except Exception: continue
    t=time.time(); ch=m.maximum_check(); t=time.time()-t
    if t>5: print(round(t,1),i,n,m.dist.name,fam,'theta',m.theta,ch.status,'X',X.tolist(),'c',c.tolist(),'Z',None if Z is None else Z.tolist(),'groups',inv.tolist(),flush=True)
