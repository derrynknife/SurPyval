exec(open("sol_one.py").read().split('show("KM"')[0])
show("MPP offset",lambda:sp.Weibull.fit([14,17,19,22,25,40],how="MPP",offset=True))
show("MPP lnorm offset",lambda:sp.LogNormal.fit([14,17,19,22,25,40],how="MPP",offset=True))
show("MSE offset",lambda:sp.Weibull.fit([14,17,19,22,25,40],how="MSE",offset=True))
show("MPS none",lambda:sp.Weibull.fit([5,5],how="MPS"))
show("Exponential MOM",lambda:sp.Exponential.fit(X,how="MOM"))
show("zero weights",lambda:sp.LogNormal.fit([5,6,7],w=[1,0,0]))
show("Normal weird",lambda:sp.Weibull.fit(X,init=[1.,1.]))
Z=[[0.],[1.],[0.],[1.],[1.]]
m=show("PH",lambda:sp.WeibullPH.fit(X,Z)); 
m=show("Cox",lambda:sp.CoxPH.fit(X,Z))
m.beta=np.array([5.]) if hasattr(m,"beta") else None; 
show("Cox beta changed",lambda:m)
m=show("three scaled",lambda:sp.Weibull.fit(**THREE).rescale_time(24.))
import copy,pickle
show("deepcopy",lambda:copy.deepcopy(m)); 
m2=pickle.loads(pickle.dumps(m)); show("pickle",lambda:m2)
show("with_params?",lambda:m.with_params([30.,1.]))
