"""What rounding really is of a sum, as a share of what is allowed: the package's
likelihood and the bound of a box of no width beside 40 digits; up to 5,000 ages."""
import sys; sys.argv=["x","0","0"]; exec(open("../wt/lceil2.py").read().split("low=Counter()")[0]); w={}
for seed in range(400):
    r=np.random.default_rng([seed,142]); n=int([5,10,40,10,300,3000 if seed%60==5 else 100][seed%6]); x=np.exp(r.uniform(0,r.choice([.01,1,8]),n)); c=r.choice([-1,0,0,1,2],n); D=dict(x=np.c_[x,np.where(c==2,x*(1+10**r.uniform(-6,0,n)),x)],c=c,n=np.round(10**r.uniform(0,r.choice([.1,6]),n)),tl=np.where(r.random(n)<.7,x*(1-10**r.uniform(-4,0,n)),0.),tr=np.full(n,inf)); D["tr"]=np.where(r.random(n)<.3,D["x"][:,1]*1.7,inf)
    A=P.ages_of(sp.LogLogistic,sp.SurpyvalData(**D)); f=own(D,A); s=C._sum_of(A,.1); b=np.exp(r.uniform(-1,7,2)); a=r.uniform(-1,1,2)*(b*.6+3); z=np.full(2,1e-14)
    top,mid=C._over_boxes(s,b,z*b,a,z); al=C._allowed(s,b,np.abs(a))
    for i in range(2):
        v=f(b[i],M(float(a[i]))+M(float(b[i]))*M(.1)); q=abs(float(M(float(mid[i]))+M(float(al[i]))-v))/al[i]; g=int(np.log10(len(A.y)));w[g]=max(w.get(g,0),q)
print("rounding / allowance at most, by thousands of ages:",{k:round(v,4) for k,v in sorted(w.items())})
