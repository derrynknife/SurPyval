import sys, warnings, signal
import numpy as np, surpyval as sp
sys.path.insert(0, sys.path[0])
from laws import mine, my_process
warnings.simplefilter("ignore"); np.seterr(all="ignore")
only=sys.argv[1] if len(sys.argv)>1 else ""
class Slow(Exception): pass
def alarm(*a): raise Slow()
signal.signal(signal.SIGALRM, alarm)
r=np.random.default_rng(2026); n=40
x=np.round(r.weibull(1.8,n)*10+1,2); c=(np.arange(n)%4==0).astype(int); Z=np.where((np.arange(n)//4)%2,1.,-1.)[:,None]; g=np.arange(n)%10
e=np.where(c==1,None,np.where(np.arange(n)%2,"a","b")).astype(object); st=np.where(np.arange(n)%3==1,2.,3.)
rec_x=np.concatenate([np.cumsum(np.round(r.weibull(1.5,6)*6+.5,2)) for _ in range(6)]); rec_i=np.repeat(np.arange(6),6); rec_c=np.tile([0,0,0,0,0,1],6); rec_Z=np.where(rec_i%2,1.,-1.)[:,None]
def say(k,f):
    signal.alarm(25)
    try:
        m=f(); signal.alarm(25)
        ex=getattr(m,"maximum_exists","-")
        try: q=m.maximum_check() if hasattr(m,"maximum_check") else None; q=(q.status, getattr(q,"theorem","")[:40]) if q is not None else ""
        except Slow: q="check slow"
        except Exception as ex2: q=type(ex2).__name__
        out=f"{getattr(m,'maximum','?')} | exists {ex} | {q}"
    except Slow: out="SLOW"
    except Exception as ex: out=f"RAISES {type(ex).__name__}: {" ".join(str(ex).split())[:150]}"
    signal.alarm(0); print(f"{k:46s} | {out}",flush=True)
def one(D,t):
    X=x if D.name!="Beta" else x/(x.max()+1)
    C=dict(c=c)
    say(t+"plain",lambda:D.fit(X,**C)); say(t+"exact",lambda:D.fit(X))
    say(t+"window",lambda:D.fit(X,tl=X*.5,c=c)); say(t+"window both",lambda:D.fit(X,tl=X.min()*.9,tr=X.max()*1.05))
    say(t+"ranges",lambda:D.fit(np.c_[np.floor(X*2)/2,np.floor(X*2)/2+.5] if D.name!="Beta" else np.c_[X*.9,X],c=np.full(n,2)))
    say(t+"one time",lambda:D.fit([5,8,9,20] if D.name!="Beta" else [.2,.4,.5,.8],c=[0,-1,-1,-1])); say(t+"share",lambda:D.fit(X,c=c,lfp=True)); say(t+"offset",lambda:D.fit(X,c=c,offset=True))
    if only in("","one"):
        for h in ("MPS","MSE","MPP","MOM"): say(t+h,lambda:D.fit(X,how=h))
names=["Weibull","LogNormal","Exponential","Normal","Gamma","LogLogistic"]
big=["Gompertz","InverseGaussian","BirnbaumSaunders","Beta","Rayleigh","Gumbel","GumbelLEV","Logistic","ExpoWeibull","GeneralizedGamma","GeneralizedF"]
def rest(D,t):
    say(t+"PH",lambda:sp.PH(D).fit(x,Z=Z,c=c)); say(t+"AFT",lambda:sp.AFT(D).fit(x,Z=Z,c=c)); say(t+"PO",lambda:sp.PO(D).fit(x,Z=Z,c=c)); say(t+"AH",lambda:sp.AH(D).fit(x,Z=Z,c=c))
    say(t+"AL",lambda:sp.AcceleratedLife(D,sp.life_models.Power).fit(x,Z=st,c=c)); say(t+"Distributional",lambda:sp.Distributional(D).fit(x,Z=Z,c=c))
    for fam in ("gamma","inverse_gaussian","lognormal"): say(t+"Frailty "+fam,lambda:sp.Frailty(D,fam).fit(x,Z=Z,c=c,groups=g))
    say(t+"CompetingRisksFrailty",lambda:sp.CompetingRisksFrailty.fit(x,Z,e,c=c,groups=g,distribution=D))
    say(t+"ParametricCompetingRisks",lambda:sp.ParametricCompetingRisks.fit(x,e,c=c,dist=D)); xe=e.copy(); xe[c==1]=None
    say(t+"PCR ranges",lambda:sp.ParametricCompetingRisks.fit(np.c_[np.floor(x),np.floor(x)+(c==0)],e,c=np.where(c==1,1,2),dist=D))
    say(t+"PCR regression",lambda:sp.ParametricCompetingRisksRegression.fit(x,Z,e,c=c,model=sp.PH(D)))
    say(t+"ParametricMultiState",lambda:sp.ParametricMultiState.fit(x,np.where(c==1,None,"dead").astype(object),np.full(n,"well",object),dist=D))
    for F in ("GeneralizedRenewal","GeneralizedOneRenewal","ARA"): say(t+F,lambda:getattr(sp,F).fit(rec_x,i=rec_i,c=rec_c,dist=D))
    say(t+"PIRenewal",lambda:sp.ProportionalIntensityRenewal.fit(rec_x,rec_Z,i=rec_i,c=rec_c,dist=D))
    say(t+"Equivalence",lambda:sp.Equivalence(D).fit(x,x2=np.round(x*(1+.5*np.sin(np.arange(n)))+1,2),c=c))
    say(t+"ServiceAgeing",lambda:sp.ServiceAgeing(D).fit(x,services=[[v*.4] if j%2 else [v*.3,v*.7] for j,v in enumerate(x)],c=c))
    y=np.concatenate([(1+.2*(j%4))*np.arange(1,7)+.3*r.normal(size=6) for j in range(10)]); t6=np.tile(np.arange(1,7.),10); ii=np.repeat(np.arange(10),6)
    say(t+"Degradation",lambda:sp.DegradationAnalysis.fit(t6,y,ii,threshold=20.,distribution=D))
    for pm in ("reml",): say(t+"Degradation "+pm,lambda:sp.DegradationAnalysis.fit(t6,y,ii,threshold=20.,distribution=D,population_method=pm))
    say(t+"Destructive",lambda:sp.DestructiveDegradation.fit(t6,np.abs(y)+1,threshold=20.,distribution=D))
    say(t+"MixtureModel",lambda:sp.MixtureModel.fit(x,c=c,dist=D,m=2)); say(t+"Discretize",lambda:sp.Discretize(D).fit(np.ceil(x),c=c))
    say(t+"PromotionTime",lambda:sp.PromotionTime(D).fit(x,c=c))
    import surpyval.multivariate as mv
    for k in ("Clayton","Frank","Gaussian","Gumbel"):
        say(t+"copula "+k,lambda:getattr(mv,k).fit(np.c_[x,np.round(x*.5+5*r.random(n),2)],margins=[D,D]))
if only in ("","one"):
    for q in names+big: one(mine(q),q+" ")
if only in ("","rest"):
    for q in ("Weibull","LogNormal","Exponential","Normal"): rest(mine(q),q+" ")
if only in ("","rec"):
    for q in ("CrowAMSAA","Duane","CoxLewis","HPP","GoelOkumoto","MusaOkumoto"):
        D=my_process(q); t="process "+q+" "
        xx=np.concatenate([np.sort(np.round(r.random(7)**.7*30,2)) for _ in range(6)]); i=np.repeat(np.arange(6),7); cc=np.tile([0]*6+[1],6); xx[6::7]=31; zz=np.where(i%2,1.,-1.)[:,None]
        say(t+"fit",lambda:D.fit(xx,i=i,c=cc)); say(t+"PI",lambda:sp.ProportionalIntensityNHPP.fit(xx,zz,i=i,c=cc,baseline=D)); say(t+"PI frailty",lambda:sp.ProportionalIntensityNHPP.fit(xx,zz,i=i,c=cc,baseline=D,frailty="gamma"))
        say(t+"fit frailty",lambda:D.fit(xx,i=i,c=cc,frailty="gamma")); say(t+"ARI",lambda:sp.ARI.fit(xx,i=i,c=cc,baseline=D))
        ee=np.where(cc==1,None,np.where(np.arange(xx.size)%2,"a","b")).astype(object)
        say(t+"CauseSpecificFrailty",lambda:sp.CauseSpecificFrailty.fit(xx,i=i,c=cc,e=ee,baseline=D)); say(t+"CauseSpecificNHPP",lambda:sp.CauseSpecificNHPP.fit(xx,i=i,c=cc,e=ee,dist=D))
        say(t+"ChangePoint",lambda:sp.ChangePoint(D).fit(np.r_[np.sort(np.round(r.random(24)*30,2)),31],c=[0]*24+[1]))
