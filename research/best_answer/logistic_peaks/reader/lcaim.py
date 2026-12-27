"""With an aim the second bound is worked out only where the first leaves a box
open: the same boxes settled as with both, and no bound lower than both give."""
import sys; sys.argv=["x","0","0"]; exec(open("../wt/lceil2.py").read().split("low=Counter()")[0]); bad=n_=0
for seed in range(400):
    r=np.random.default_rng([seed,143]); D=data(r,"any"); A=P.ages_of(sp.LogLogistic,sp.SurpyvalData(**D))
    if A is None or not len(A.y): continue
    s=C._sum_of(A,.1); m=300; b=np.exp(r.uniform(-4,8,m)); h=b*r.uniform(.01,.97,m)*10.**-r.integers(0,4,m); a=r.uniform(-1,1,m)*(b+8); k=10.**r.uniform(-4,1.5,m); both=C._over_boxes(s,b,h,a,k)[0]; aim=float(np.nanquantile(both,r.random())); one=C._over_boxes(s,b,h,a,k,aim)[0]
    n_+=m; bad+=int(np.sum((both<aim)!=(one<aim))+np.sum(one<both-1e-13*abs(both)))
print("boxes",n_,"otherwise",bad)
