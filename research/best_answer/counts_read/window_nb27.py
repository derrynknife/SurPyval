import numpy as np,surpyval as sp,warnings,mpmath as mp
warnings.simplefilter('always'); mp.mp.dps=40
D=[(dict(x=[1,2,1,1,1,1],c=[0,-1,0,1,0,0],n=[4,4,2,1,4,1],tr=[7.,5.,12.,6.,2.,11.]),(np.exp(-2.6781084452479194)/0.39327195321544484,1-0.39327195321544484)),
(dict(x=[2,3,2,1,2,6,3,6,1,6,2,1,3,1,4],c=[0,0,0,1,0,0,-1,0,0,0,0,1,1,1,0],n=[3,5,5,1,2,5,3,2,4,2,2,2,4,4,5],tl=[0,0,0,0,0,0,2,5,0,5,0,0,2,0,0]),(np.exp(0.6987327871494513)/0.005302069390118474,1-0.005302069390118474))]
def ll(d,f): # f(y) mass, 40 digits
    M=[f(y) for y in range(0,400)]; t=mp.mpf(0); n=len(d['x'])
    for x,c,k,l,r in zip(d['x'],d['c'],d['n'],d.get('tl',[0]*n),d.get('tr',[np.inf]*n)):
        hi=int(r) if np.isfinite(r) else 400; win=M[int(l):hi]; A=M[x-1:x] if c==0 else M[x:hi] if c==1 else M[int(l):x]
        t+=k*mp.log(sum(A)/sum(win))
    return t
nb=lambda r,p:(lambda y:mp.exp(mp.loggamma(y+r)-mp.loggamma(r)-mp.loggamma(y+1)+r*mp.log(p)+y*mp.log(1-p)))
po=lambda a:(lambda y:mp.exp(-a+y*mp.log(a)-mp.loggamma(y+1)))
for d,(r,p) in D:
    with warnings.catch_warnings(record=True) as w:
        m=sp.NegativeBinomial.fit(**d)
    a=max((float(ll(d,po(mp.mpf(a)))),float(a)) for a in np.exp(np.linspace(-5,3,161)))
    print('fit',m.params,m.maximum,getattr(m,"maximum_exists","-"),'ll',mp.nstr(ll(d,nb(*map(mp.mpf,map(float,m.params)))),12),'| member',r,p,mp.nstr(ll(d,nb(mp.mpf(float(r)),mp.mpf(float(p)))),12),'| best Poisson on a grid',a); print('   ',[str(q.message)[:230] for q in w])
