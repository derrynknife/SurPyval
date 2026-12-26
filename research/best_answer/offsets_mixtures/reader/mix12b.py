# verified mixtures: Lindsay's D by my own likelihoods on a fine grid, and at both ends; how near 0 an end comes
import sys,time,warnings,numpy as np,surpyval as sp,collections
src=open(sys.argv[2]).read().split("while time.time()")[0]; exec(src); worst=-9; ends=-9; n=0
while time.time()-t0<50:
    d=[sp.Exponential,sp.Rayleigh,sp.Geometric][rng.integers(3)]; N=int(rng.integers(6,40)); s=np.where(rng.random(N)<.5,1.,rng.choice([5.,30.,200.]))
    x=rng.geometric(1/(1+s)).astype(float) if d is sp.Geometric else np.round(rng.exponential(s)+.05,2); c=np.where(rng.random(N)<.35,rng.choice([1,-1],N),0)
    try: m=sp.MixtureModel.fit(x,c=c,dist=d,m=2)
    except Exception: continue
    if m.maximum!="verified": continue
    n+=1; p=np.ravel(m.params); r={"Exponential":p,"Rayleigh":1/(2*p**2),"Geometric":-np.log1p(-p)}[d.name]; M=lik(d,x,c,r)@np.asarray(m.w)
    y=x**2 if d is sp.Rayleigh else x; g=np.geomspace(1e-6/y.max(),1e3/y.min(),40001); D=lik(d,x,c,g).T@(1/M)-N; worst=max(worst,np.nanmax(D))
    e0=np.sum((c==1)/M)-N; e1=np.sum(((c==-1)|((d is sp.Geometric)&(c==0)&(x==1)))/M)-N; ends=max(ends,e0,e1); C[d.name]+=1
print(sys.argv[1],dict(C),"highest D",worst,"highest at an end",ends)
