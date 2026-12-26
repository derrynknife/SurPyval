import surpyval as sp,numpy as np,warnings
warnings.simplefilter('ignore'); hits=tot=0
for s in range(60):
    x=np.random.default_rng([808,s]).weibull(2.2,6).round(3)*4+.01
    a=sp.Hypoexponential.fit(x,stages=3)
    if a.maximum!='no finite maximum': continue
    tot+=1; b=sp.Hypoexponential.fit(np.append([0,0],x),stages=3,zi=True); two=sp.Hypoexponential.fit(np.append([0,0],x),stages=2,zi=True)
    if b.maximum_exists: hits+=1; ex=(x.tolist(),b.maximum,-b.neg_ll(),two.maximum,-two.neg_ll())
    if tot>=8: break
print('three stages below two: ',tot,'; with two zeros said to exist:',hits,ex)
c=sp.CustomDistribution('G',lambda x,a,b:a*(sp.np.exp(b*x)-1),['a','b'],((0,None),(0,None)),(0,np.inf))
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter('always'); m=c.fit([4,9],[0,1]); print('custom few',m.params,m.maximum,m.maximum_exists,[str(w.message)[:200] for w in W])
