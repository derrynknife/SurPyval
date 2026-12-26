import warnings,numpy as np
from surpyval.recurrent import *
def show(l,f,**a):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:m=f.fit(**a);print(" ",l,m.maximum,m.params.round(5).tolist(),"neg_ll",round(float(m.neg_ll()),5),"WARNS" if w else "")
        except Exception as e:print(" ",l,type(e).__name__,str(e)[:60])
x=[123.28,123.74,124.41,124.68,125.25,125.53,126.01]
X=[[v,v] for v in x]+[[126.01,126.24]]
show("CoxLewis, last row an inspection with none",CoxLewis,x=X,c=[0]*7+[2],n=[1]*7+[0],tl=123.21)
show("CoxLewis, last row c=1",CoxLewis,x=x+[126.24],c=[0]*7+[1],tl=123.21)
y=[1.428002236,1.428003112,1.428003566,1.42834777,1.42891158,1.66179213]
Y=[[v,v] for v in y]+[[y[-1],9.2054]]
show("GO inspection",GoelOkumoto,x=Y,c=[0]*6+[2],n=[1]*6+[0],tl=1.4280021889)
show("GO c=1",GoelOkumoto,x=y+[9.2054],c=[0]*6+[1],tl=1.4280021889)
