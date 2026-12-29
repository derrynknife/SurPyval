"""One bound on a fresh fit: seconds of the fit, of one bound by itself: one.py J KEY..."""
import sys,time,json,warnings; warnings.simplefilter('ignore'); sys.path.insert(0,'ob'); from run import case
j=int(sys.argv[1]); d=[json.loads(s) for s in open('ob/ob.jl')][j]; assert d['j']==j
for k in sys.argv[2:]:
    nm,D,kw,r,u=case(j); t=time.perf_counter(); M=D.fit(offset=True,**kw); f=time.perf_counter()-t; a,b=k.split(':'); t=time.perf_counter()
    o=M.param_cb(b,alpha_ci=d['al'],method='lr') if a=='param' else M.cb([float(b)],on='sf',alpha_ci=d['al'],method='lr') if a=='sf' else M.quantile_cb(float(b),alpha_ci=d['al'],method='lr')
    print(j,nm,d['m'],k,'fit %.2f bound %.2f'%(f,time.perf_counter()-t),o,flush=True)
