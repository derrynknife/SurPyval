from sweep import *
from s5h import *
P=sys.argv[1]
if P=="after2":
    for kind in("L","R"):
        A,B,Z=rows(kind,n=40); z=Z[:,:1]
        for d_ in("Weibull","LogNormal","Exponential","Gumbel","Gamma"):
            f=getattr(sp,d_); both(f"{d_}.fit_bayes",kind,lambda d:(lambda m:(m,np.r_[np.ravel(m.sf(T)),flat(m.param_cri(f.parameter_names[0]))],None,None))(f.fit_bayes(**d)),A,B)
        for nm in("Weibull","WeibullPH","WeibullAFT","LogNormalAFT"):
            fit=(lambda d:getattr(sp,nm).fit(**d)) if nm=="Weibull" else (lambda d:getattr(sp,nm).fit(d["x"],Z=z,**X_(d)))
            both(nm+" bound_check",kind,lambda d:(lambda m:(m,flat(vars(m.bound_check(m.parameter_names[-1]))),None,None))(fit(d)),A,B,tol=2e-3)
            both(nm+" profile lr of sf",kind,lambda d:(lambda m:(m,flat(m.cb(T[:3],*(() if nm=="Weibull" else (np.array([[1.]]),)),method="lr")),None,None))(fit(d)),A,B,tol=2e-3)
        both("Weibull likelihood_contour",kind,lambda d:(lambda m:(m,flat(vars(m.likelihood_contour()))[:50],None,None))(sp.Weibull.fit(**d)),A,B,tol=5e-3)
        both("Weibull diagnose (statistics)",kind,lambda d:(lambda m:(m,flat([m.diagnose(n_boot=2,random_state=1).table["statistic"]]),None,None))(sp.Weibull.fit(**d)),A,B,tol=5e-3)
        both("LogNormalAFT diagnose (statistics)",kind,lambda d:(lambda m:(m,flat([m.diagnose(n_boot=2,random_state=1).table["statistic"]]),None,None))(sp.LogNormalAFT.fit(d["x"],Z=z,**X_(d))),A,B,tol=5e-3)
        both("pit_values",kind,lambda d:(None,flat(sp.pit_values(sp.Weibull.fit(**d),T)),None,None),A,B)
        both("CoxPH bounds",kind,lambda d:(lambda m:(m,flat(m.standard_errors()),None,None))(sp.CoxPH.fit(d["x"],Z=z,**X_(d))),A,B)
        both("weibayes / tail: Weibull.fit(fixed beta) cb",kind,lambda d:(lambda m:(m,flat(m.cb(T,method="lr")),None,None))(sp.Weibull.fit(**d,fixed={"beta":2.})),A,B)
        for h in("Turnbull",): both("get_plot_data / MPP plot",kind,lambda d:(lambda m:(m,flat(m.get_plot_data(heuristic=h)),None,None))(sp.Weibull.fit(**d)),A,B)
        for q in("deviance","martingale","cox-snell","residuals"):
            pass
        both("penalty_path",kind,lambda d:(lambda m:(m,flat(vars(m)),None,None))(sp.penalty_path(sp.WeibullPH,d["x"],Z=Z,**X_(d))),A,B)
        both("ParametricCompetingRisks bounds",kind,lambda d:(lambda m:(m,flat(m.standard_errors()),None,None))(sp.ParametricCompetingRisks.fit(**d,e=[None if q==1 else "ab"[i%2] for i,q in enumerate(d["c"])])),A,B)
    from surpyval.diagnostics import ph_aft
if P=="rec":
    # recurrent: a count seen by x from the item's entry
    g=np.random.default_rng(3); n=24; i=np.repeat(np.arange(8),3)
    for nm in("HPP","CrowAMSAA","Duane","CoxLewis","GoelOkumoto","MusaOkumoto","GeneralizedRenewal","GeneralizedOneRenewal","ARA","ARI","NonParametricCounting","ChangePoint","GhoshLin"):
        f=getattr(sp,nm)
        items=np.arange(8); st=np.round(g.uniform(1,3,8),1); 
        rec=[];recB=[]
        for k in items:
            t=np.sort(np.round(st[k]+g.uniform(.5,20,4),1)); end=24.
            # first: 3 events by t[1] since the entry; then exact ones, then the end
            rec+= [(t[1],k,-1,3)]+[(q,k,0,1) for q in t[2:]]+[(end,k,1,1)]
            recB+=[((st[k],t[1]),k,2,3)]+[((q,q),k,0,1) for q in t[2:]]+[((end,end),k,1,1)]
        def mk(r): return dict(x=np.array([q[0] for q in r],float),i=np.array([q[1] for q in r]),c=np.array([q[2] for q in r]),n=np.array([q[3] for q in r]),tl=np.array([st[q[1]] for q in r]))
        both(nm+" (count by x since entry)","L",N(lambda d:f.fit(**d)),mk(rec),mk(recB))
