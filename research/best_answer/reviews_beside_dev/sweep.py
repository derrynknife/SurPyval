"""Many small samples: Kijima I and II refused by the branch; is q = 0 (Weibull shape above 1, so a true end peak) a peak all the same? And fits kept whose q = 1 is likelier."""
import sys; src=open("prof.py").read().split("def sample")[0]; exec(src)
exec("def ll"+open("prof.py").read().split("def ll")[1].split("def profile")[0])
import collections; C=collections.Counter(); part=int(sys.argv[1]); import time; t0=time.time()
def best(q,D,kind): return max((minimize(lambda p:-ll(q,p[0],p[1],D,kind),[a,b],method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-10,maxiter=1500)) for a,b in ((2.3,0.),(2.5,.6),(2,-.3))),key=lambda r:-r.fun)
for s in range(part,4000,2):
    if time.time()-t0>150: break
    r=np.random.default_rng([9911,s]); items=int(r.integers(1,5)); x,i,c=[],[],[]
    for k in range(items):
        n=int(r.integers(2,8)); x+=np.round(np.cumsum(10*r.exponential(size=n)**(1/r.choice([.9,1.4,2.]))),1).tolist(); i+=[k]*n; c+=[0]*(n-1)+[int(r.random()<.5)]
    x,i,c=np.array(x),np.array(i),np.array(c); D=(x,i,c,np.zeros(x.size)); kind=("i","ii")[s//2%2]
    try: m=GeneralizedRenewal.fit(x,i,c,kijima=kind); st=m.maximum
    except Exception as e: m=None; st="refused" if "has no maximum" in str(e) else "other"
    C[st]+=1
    if st not in("refused","local maximum"): continue
    a=[best(q,D,kind) for q in (0,1e-3,.03,1.)]; v=[-z.fun for z in a]; b0=np.exp(a[0].x[1])
    if st=="refused" and b0>1.001 and v[0]>v[1]+1e-9 and v[0]>v[2]: C["refused with a peak at q=0"]+=1; print("REFUSED but peak at q=0",s,kind,"beta %.3f"%b0,"ll",np.round(v,4).tolist(),"x",x.tolist(),"i",i.tolist(),"c",c.tolist(),"why",str(e_)[:0] if False else "")
    if st=="local maximum" and v[3]>m.log_likelihood+1e-6: C["kept, but q=1 is likelier"]+=1
print(dict(C))
