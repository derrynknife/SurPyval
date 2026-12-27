import sys,json,time,warnings,numpy as np,surpyval as sp; out=[]; warnings.simplefilter("ignore")
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20461810,i]); D={k:[sp.Weibull,sp.LogNormal,sp.LogLogistic][int(r.integers(3))] for k in "AB"}; far=i%3==0; n=int(r.integers(12,40)); T=np.c_[(3 if far else 8)*r.weibull(6 if far else 1.6,n),9*r.weibull(6 if far else 2,n)]; t=T.min(1); e=np.where(T[:,0]<T[:,1],"A","B").astype(object); e[0]="A"; e[1]="B"; x=np.c_[t,t]+.01; c=np.zeros(n,int); u=r.random(n); w=u<.4; x[w,0]=np.floor(t[w]); x[w,1]=np.floor(t[w])+1; c[w]=2; q=(u>.4)&(u<.6); x[q]=np.ceil(t[q])[:,None]; c[q]=-1; q=(u>.85)&(np.arange(n)>1); c[q]=1; e[q]=None
    if far: x=np.r_[x,[[10.,10.]]]; c=np.r_[c,-1]; e=np.append(e,"B")
    P={k:({"mu":sp.Normal.from_params([1.5,1.]),"sigma":sp.Gamma.from_params([2,3.])} if d is sp.LogNormal else {"alpha":sp.Gamma.from_params([3,.4]),"beta":sp.Gamma.from_params([3,1.])}) for k,d in D.items()}; t0=time.time()
    try: m=sp.ParametricCompetingRisks.fit_bayes(x,e,c=c,dist=D,priors=P); v=[np.ravel(m.sf([2.,5.])).tolist(),np.ravel(m.cif([2.,5.],"A")).tolist()]
    except Exception as z: v=[type(z).__name__,str(z)[:160]]
    out.append([i,far,[d.name for d in D.values()],v,time.time()-t0]); json.dump(out,open(sys.argv[1],"w"))
