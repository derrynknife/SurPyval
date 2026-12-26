import numpy as np, surpyval as sp, warnings, time, json; warnings.simplefilter("ignore")
inf=np.inf; KM=dict(turnbull_estimator="Kaplan-Meier")
d=dict(xl=[3,2,1,0],xr=[4,4,3,2],c=[2]*4,n=[6,7,4,2],tl=[1,1,-inf,-inf],tr=[4,4,inf,3])
m=sp.Turnbull.fit(**d,**KM); print(m.maximum_check()); print(repr(m.maximum_check())[:300])
def show(t,f):
    s=time.time()
    try: c=f(); print("##",t,c.status,c.by,c.gap,c.maximum_exists,"|",c.why,round(time.time()-s,1))
    except Exception as e: print("##",t,"ERR",repr(e)[:300])
C=type(m)
show("restored with data",lambda: C.from_dict(json.loads(json.dumps(m.to_dict(with_data=True)))).maximum_check())
show("restored without",lambda: C.from_dict(json.loads(json.dumps(m.to_dict()))).maximum_check())
import pickle; show("pickled",lambda: pickle.loads(pickle.dumps(m)).maximum_check())
show("zero weight",lambda: sp.Turnbull.fit(**d,w=[1,1,1,0],**KM).maximum_check())
show("weights",lambda: sp.Turnbull.fit(**d,w=[1,2.5,.3,1],**KM).maximum_check())
show("times 1e6",lambda: sp.Turnbull.fit(**{k:(np.array(v)*1e6 if k not in"cn" else v) for k,v in d.items()},**KM).maximum_check())
k=np.arange(8.); show("many windows",lambda: sp.Turnbull.fit(xl=k+1,xr=k+2,c=[2]*8,tl=k,tr=k+3,**KM).maximum_check())
# 7 windows but in two separate groups of data
D={a:np.r_[np.array(v,float),np.array(v,float)+(0 if a in"cn" else 100)] for a,v in d.items()}
D["tl"][D["tl"]==-inf]=0; D["tr"][:4]=[4,4,4,3]; D["tr"][4:]=[104,104,104,103]; D["tl"][4:]=[101,101,100,100]
show("two groups",lambda: sp.Turnbull.fit(**D,**KM).maximum_check())
# running units closed windows
show("running past the last failure",lambda: sp.Turnbull.fit(xl=[1,2,0,3,2],xr=[1,2,2,3,2],c=[0,0,2,1,1],n=[3,2,2,2,1],tl=[0,1,0,0,1],tr=[4,5,4,4,5],**KM).maximum_check())
# params used as said
c=m.maximum_check(); print(c.params, m.x, m.maximum, m.R)
