exec(open("start.py").read().split('go("page",x')[0])
go("scale held",x,Z,c=c,tl=tl,fixed={"alpha":1e-3}); go("shape held high",x,Z,c=c,tl=tl,fixed={"beta":400.}); go("shape and scale held",x,Z,c=c,tl=tl,fixed={"alpha":.5,"beta":900.})
go("shape held, coefficient held",x,Z,c=c,tl=tl,fixed={"beta":2.,"coef_0":-3.})
class Mine(type(sp.WeibullAH)): pass
import copy; f=copy.copy(sp.WeibullAH); f.__class__=Mine; go("a user's class",x,Z,c=c,tl=tl,f=f)
import pandas as pd; d=pd.DataFrame(dict(x=x,z=Z[:,0],c=c,tl=tl)); 
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try: print(sp.WeibullAH.fit_from_df(d,x_col="x",Z_cols=["z"],c_col="c",tl_col="tl"))
    except Exception as e: print("df |",type(e).__name__,str(e)[-140:])
