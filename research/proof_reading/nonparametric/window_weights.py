"""The gap and 'by' of maximum_check in the units of the weights, as model.maximum_gap and neg_ll are."""
import warnings, numpy as np, surpyval as sp
warnings.simplefilter("ignore"); inf=np.inf; KM={"turnbull_estimator":"Kaplan-Meier"}
xl=[3]*6+[2]*7+[1]*4+[0]*2; xr=[4]*13+[3]*4+[2]*2; tl=[1]*13+[-inf]*6; tr=[4]*13+[inf]*4+[3]*2
for w in (None,1.,1000.):
    k={} if w is None else {"w":np.full(19,w)}
    m=sp.Turnbull.fit(xl=xl,xr=xr,c=[2]*19,tl=tl,tr=tr,**k,**KM); q=m.maximum_check(); print("weights",w,"nll",float(m.neg_ll()) if hasattr(m,"neg_ll") else None,q.status,"by",q.by,"gap",m.maximum_gap)
for w in (None,1000.):
    k={} if w is None else {"w":np.full(4,w)}
    m=sp.Turnbull.fit(xl=[0,1,0,3],xr=[1,3,1,4],tl=[0,0,0,2],tr=[4,4,2,4],c=[2]*4,n=[1,1,30,4],**k,**KM); q=m.maximum_check(); print("Theorem 13, weights",w,q.status,q.gap,q.maximum_exists)
x=[1,2,3,4,5.]; 
for w in (None,1000.): 
    m=sp.Turnbull.fit(x,c=[0,1,0,0,0],**({} if w is None else {"w":np.full(5,w)}),**KM); print("one-sample fit's own gap",w,m.maximum,m.maximum_gap)
