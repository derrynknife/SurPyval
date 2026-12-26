import surpyval as sp,warnings,numpy as np
def go(t,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r=type(e).__name__+' '+str(e)[:110]
    print(t,'->',r,'|',[str(w.message)[:110] for w in W][:2])
sh=lambda m:(m.params.round(6).tolist(),-m.neg_ll(),m.maximum,m.maximum_exists)
for l in (8,30,62,600,2900): go('NB last %d'%l,lambda:sh(sp.NegativeBinomial.fit([1,1,l],[1,0,0],[3,3,1])))
for F in (sp.Exponential,sp.Rayleigh): go('zi lfp '+F.name,lambda:(sh(sp.Discretize(F).fit([0]*4+[7,7],lfp=True,zi=True)),sh(F.fit([0]*4+[7,7],lfp=True,zi=True))))
for D,x,p in ((sp.Geometric,1,'p'),(sp.Poisson,0,'mu')): go('bootstrap '+D.name,lambda:D.fit([x]*5).param_cb(p,method='bootstrap').tolist()); go('hr',lambda:sh(D.fit([x]*4,hr=2.)))
y=[3.132,3.491,1.394,4.695,1.547,3.488,.139]
go('three',lambda:sh(sp.Hypoexponential.fit(y,stages=3))); go('three, zeros',lambda:sh(sp.Hypoexponential.fit([0,0]+y,stages=3,zi=True))); go('two, zeros',lambda:sh(sp.Hypoexponential.fit([0,0]+y,stages=2,zi=True)))
go('alpha held at the age',lambda:sp.Discretize(sp.Weibull).fit([1,1,1],fixed={'alpha':1.}))
# the seven earlier samples left unproven
import nbw7
