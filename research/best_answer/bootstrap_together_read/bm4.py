import threading,copy,pickle,time,warnings,dataclasses,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _bootstrap as B; real=B._solved_together; print(sp.__file__)
r=np.random.default_rng([144,0]); x=10*r.weibull(1.5,40); c=(r.random(40)<.3).astype(int); m=sp.Weibull.fit(x,c=c)
E=[]; ids=set(); L=[]
for k in range(5):
    b=m.bootstrap(60,random_state=k); gate=threading.Barrier(6)
    def go():
        gate.wait()
        for _ in range(3):
            try: ids.add((k,id(b.models)))
            except AttributeError as e: E.append(str(e))
            time.sleep(.005)
    T=[threading.Thread(target=go) for _ in range(6)]; [t.start() for t in T]; [t.join() for t in T]; L.append(len(b.models))
print("six threads at one result, 5 times: errors",len(E),set(E),"lists",len(ids),L)
b=m.bootstrap(60,random_state=9); f=type(m.dist).fit; n=[0]
def stop(self,*a,**k):
    n[0]+=1
    if n[0]==5: raise KeyboardInterrupt
    return f(self,*a,**k)
type(m.dist).fit=stop
try: b.models
except KeyboardInterrupt: pass
type(m.dist).fit=f
try: print("after a first look that was interrupted:",len(b.models))
except AttributeError as e: print("after a first look that was interrupted:",e)
b=m.bootstrap(60,random_state=3)
for nm,q in (("copy",copy.copy(b)),("deepcopy",copy.deepcopy(b)),("pickle",pickle.loads(pickle.dumps(b))),("replace",dataclasses.replace(b))): print(nm,len(q.models),np.array_equal([z.params for z in q.models],b.params),type(q.models).__name__)
B._solved_together=lambda *a:None; o=copy.deepcopy(m).bootstrap(60,random_state=3); B._solved_together=real
print("models one by one beside together:",max(np.max(np.abs(p.params/q.params-1)) for p,q in zip(o.models,b.models)),max(np.max(np.abs(p.standard_errors()/q.standard_errors()-1)) for p,q in zip(o.models,b.models)),"neg_ll",max(abs(p.neg_ll()-q.neg_ll()) for p,q in zip(o.models,b.models)))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); z=sp.Weibull.fit([3.,5,9]).bootstrap(40,random_state=1); a=len(w); z.models; print("warnings of bootstrap()",a,"of the first look at models",len(w)-a)
for late,N in((0,(1000,30000,99999)),(1,(300,1000,2500,4999))):
    for n in N:
        r=np.random.default_rng([141,n]); x=10*r.weibull(1.5,n); kw=dict(c=(x>15).astype(int)); kw.update(tl=x*r.random(n)*(r.random(n)<.5)) if late else 0; mm=sp.Weibull.fit(x,**kw); w=[]
        for h in(real,lambda *a:None):
            best=9e9
            for _ in range(3): B._solved_together=h; q=copy.deepcopy(mm); t=time.perf_counter(); q.bootstrap(60,random_state=1); best=min(best,time.perf_counter()-t)
            w.append(best)
        print("late" if late else "    ",n,"together %.3f one by one %.3f"%tuple(w),flush=True)
