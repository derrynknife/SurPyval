import json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); from autograd import grad; from scipy.optimize import approx_fprime
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
B=json.load(open("v_ss.json")); n=0
for q in B:
    if q[2] not in("unverified","not proven") or q[1]=="Gamma": continue
    x,e,c=q[7:]; ks=sorted(q[4]); D=getattr(sp,q[1]); T=np.array([[-np.inf,np.inf]]*len(c)); th=np.concatenate([q[4][k] for k in ks])
    if (q[1]!="LogNormal" and min(th[0],th[2])<1e-300): continue
    d=J.prepare(ks,[D]*2,np.array(x),np.array(c),np.ones(len(c)),np.array(e,dtype=object),T); d.adapt(th); g=np.asarray(grad(lambda t:J.neg_ll(t,d))(th)); bad=not np.all(np.isfinite(g))
    if bad or q[2]=="unverified":
        n+=1
        if n<=12:
            U=[r.U_at[i].safe for i,r in enumerate(d.rows) if r.U_at]; early=[r.early.size for r in d.rows]; 
            v=float(J.neg_ll(th,d)); down=[]
            for j in range(4):
                for s in (.999,1.001): t=th.copy(); t[j]*=s; d.adapt(t); down.append(float(J.neg_ll(t,d))-v)
            print(q[0],q[1],q[2],np.array2string(th,precision=4),"slope",np.array2string(g,precision=3),"early",early,"least node",[float(u.min()) for u in U],"moves of 0.1%% change by at best %.2e"%min(down),"exact/zero rows",sum(1 for a in x if a==[0.,0.]))
print(n)
