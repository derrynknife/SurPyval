exec(open("../wt/ns3.py").read().split("g=np.repeat")[0])
Z=np.repeat([0.,1.],[6,4])[:,None]
for D,p in ((sp.Normal,"sigma"),(sp.LogNormal,"sigma"),(sp.Weibull,"beta"),(sp.LogLogistic,"beta"),(sp.Logistic,"sigma"),(sp.Weibull,"alpha"),(sp.Normal,"mu")):
    for t,xx in (("above",[14.,15,16,18]),("below",[2.,3,2.5,4])):
        say(f"{D.name} {p} group found failed {t} the others",sp.Distributional(D,covariates={p:[0]}).fit if 0 else (lambda **k:sp.Distributional(D).fit(**k,covariates={p:[0]})),x=[7,8,9,10,11,12]+xx,c=[0]*6+[-1]*4,Z=Z)
