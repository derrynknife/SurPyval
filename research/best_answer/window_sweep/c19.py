import sys; sys.path.insert(0,".")
src=open("c16.py").read(); exec(src[:src.index("# bootstrap refits")]); exec(src[src.index("# growth models"):src.index("for nm in(\"InflectionS\"")])
import inspect
A,B,Z=rows("R",n=40)
go("Equivalence with tr",lambda d:sp.WeibullEquivalence.fit(d["x"],sp.SecondaryClock((d["x"].T*np.linspace(.5,2,40)).T),c=d["c"],tl=d.get("tl"),tr=d["tr"]).params,A,B,"R")
for kind in("L","R"):
    A,B,Z=rows(kind,n=40)
    for nm in("WeibullPH","LogNormalAFT","CoxPH"):
        F=getattr(sp,nm)
        go("penalty_path "+nm,lambda d:np.ravel(sp.penalty_path(F.fit,d["x"],Z=Z,n_penalties=5,l1_ratio=0.,**{k:v for k,v in d.items() if k!="x"}).coefficients),A,B,kind)
    e=np.array([None if q==1 else "ab"[j%2] for j,q in enumerate(A["c"])],object)
    for how in("MLE","MPP","MSE","MPS"):
        go("ParametricCompetingRisks "+how,lambda d:np.ravel(sp.ParametricCompetingRisks.fit(**d,e=e,how=how).cif([3.,6.],"a")),A,B,kind)
    for nm in("CoxPH","ParametricCompetingRisksRegression"):
        go("competing risks by "+nm,lambda d:(lambda m:np.r_[np.ravel(m.cif([3.,6.],np.array([[1.]]),"a"))])((sp.CoxPH.fit(d["x"],Z=Z[:,:1],e=e,**{k:v for k,v in d.items() if k!="x"}) if nm=="CoxPH" else getattr(sp,nm)(sp.WeibullPH).fit(d["x"],Z=Z[:,:1],e=e,**{k:v for k,v in d.items() if k!="x"}))),A,B,kind)
