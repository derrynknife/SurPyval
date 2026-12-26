"""Two told fits, by the matrix exponential written out: the fit, the higher rates, and all rates 1,000 times the fit's."""
import re,ast,warnings,numpy as np,surpyval as sp; from scipy.linalg import expm; from scipy.optimize import minimize; warnings.simplefilter("ignore")
def ll(q,tr,V,k):
    Q=np.zeros((k,k))
    for (u,v),z in zip(tr,q): Q[u,v]=z
    Q-=np.diag(Q.sum(1)); return sum(np.log(max(expm(Q*(b[0]-a[0]))[a[1],b[1]],1e-300)) for p in V for a,b in zip(p,p[1:]))
for line in open("z.txt"):
    i,rest=line.split(" ",1); tr,V=(ast.literal_eval(v) for v in rest.split(" visits ")); k=max(map(max,tr))+1
    m=sp.PanelMultiState.fit([p[0] for v in V for p in v],[p[1] for v in V for p in v],[j for j,v in enumerate(V) for _ in v],transitions=tr); q=np.ravel(m.params)
    s={"61":[1.808,7.2238],"231":[8.1475,4.1076,5.473,1e-9]}[i]; o=minimize(lambda t:-ll(np.exp(t),tr,V,k),np.log(s),method="Nelder-Mead",options=dict(maxiter=3000,xatol=1e-9,fatol=1e-12))
    print(i,m.maximum,"fit",q,ll(q,tr,V,k),"package",-float(m.neg_ll()),"| x1000",ll(q*300,tr,V,k),"| finite",np.exp(o.x),-o.fun,"| twice as slow, fast",ll(np.exp(o.x)/1.5,tr,V,k),ll(np.exp(o.x)*1.5,tr,V,k))
    if len(tr)==2: print("X=",[p[0] for v in V for p in v],"S=",[p[1] for v in V for p in v],"I=",[j for j,v in enumerate(V) for _ in v])
