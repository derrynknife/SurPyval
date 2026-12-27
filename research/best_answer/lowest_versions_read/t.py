import warnings; warnings.simplefilter("ignore")
import numpy as np, pandas as pd, json, sys
import surpyval as sp
from surpyval.univariate.regression.regression_data import design_matrix_from_df, prepare_Z
n=24
def frame():
    df=pd.DataFrame({"t":np.linspace(1,20,n)+np.tile([0,.3,.1],8),"load":np.tile([1.,2.,3.,2.5],6)})
    df["dose"]=pd.Series(["1","2","4"]*8,dtype="string"); df["gap"]=pd.Series(["1",None,"4"]*8,dtype="string")
    df["site"]=pd.Series(["a","b","c"]*8,dtype="string"); df["own"]=pd.Series(["1","2","4"]*8,dtype=object); df["osite"]=pd.Series(["a","b","c"]*8,dtype=object)
    df["cat"]=pd.Series(["1","2","4"]*8,dtype="category"); df["num"]=np.tile([1,2,4],8); df["dflt"]=["1","2","4"]*8; df["Int"]=pd.array([1,None,4]*8,dtype="Int64"); df["b"]=np.tile([True,False],12)
    df["day"]=pd.date_range("2024-01-01",periods=n); 
    return df
D=["dose","gap","own","dflt","cat","site","osite"]
T=[]
for v in D:
    T+=[v,f"C({v})",f"I({v}.astype(float)*2)" if v not in("site","osite") else f"I({v}=='a')",f"{v}.where({v}!='4','3')",f"{v}.mask({v}=='4','3')",f"{v}.case_when([({v}=='4','3')])",f"{v}.case_when([({v}=='4',3)])",f"{v}.replace('4','3')",f"{v}.replace({{'4':'3'}})",f"{v}.replace({{'4':3}})",
     f"{v}.map(lambda q:'3' if q=='4' else q)",f"{v}.map({{'1':'1','2':'2','4':'3'}})",f"{v}.map({{'1':1,'2':2,'4':3}})",f"{v}.map(lambda q:q,na_action='ignore')",f"{v}.apply(lambda q:q)",f"{v}.apply(str)",f"{v}.transform(lambda q:q)",f"{v}.agg(lambda q:q)",f"{v}.fillna('2')",f"{v}.shift(1).fillna('1')",f"{v}.combine_first({v})",f"{v}.combine({v},lambda a,b:a)",f"{v}.str.strip()",f"{v}.str.replace('4','3')",f"{v}.str[0]",f"{v}.str.get(0)",f"{v}.str.cat({v})",f"{v}.str.len()",f"{v}.str.contains('4')",f"{v}+{v}",f"I({v}+'0')",f"np.where({v}=='4','3',{v})",f"{v}.groupby({v}).transform('first')",f"{v}.isin(['4'])",f"I({v}=='4')",f"{v}:load",f"{v}*load",f"{v}.case_when([({v}=='4','3')]).str.strip()",f"I({v}.case_when([({v}=='4','3')]).astype(float)+1)",f"C({v}.map(lambda q:q))",f"{v}.to_frame().iloc[:,0].map(lambda q:q)",f"{v}.rename('z').map(lambda q:q)",f"{v}.copy().apply(lambda q:q)",f"{v}.loc[:].map(lambda q:q)",f"pd.concat([{v}]).map(lambda q:q)",f"{v}.astype('string').map(lambda q:q)",f"{v}.convert_dtypes().map(lambda q:q)",f"{v}.pipe(lambda s:s.map(lambda q:q))",f"{v}.map(lambda q:q).where({v}!='4','3')",f"{v}.map(len)",f"{v}.map(lambda q: q=='4')",f"{v}.map(lambda q:None if q=='4' else q).fillna('9')",f"{v}.explode()",f"{v}.unstack() if False else {v}",f"{v}.infer_objects()",f"{v}.sort_values().sort_index()",f"{v}.update({v}) or {v}",f"{v}.set_axis({v}.index).map(lambda q:q)"]
T+=["num","C(num)","Int","b","num.case_when([(num==4,3)])","load.map(lambda q:q*2)","load.apply(np.sqrt)","num.map(str)","C(num.map(str))","num.astype('string')","num.astype('string').map(lambda q:q)","num.astype(str)","I(day.dt.day)","day.map(lambda d:d.day)","load+num+site.case_when([(site=='c','b')])","load + C(site.case_when([(site=='c','b')]))","load.case_when([(dose=='4',9.)])","num.map({1:'a',2:'b',4:'c'})","load.map(lambda q:'x' if q>2 else 'y')","Int.map(lambda q:q)","dose.map(float)","dose.map(int)","dose.map(lambda q:float(q))","np.log(dose.map(float))","poly(dose.map(float),2)","scale(dose.map(float))","bs(load,df=4)","dose.where(load>1.5,'9')","cat.cat.codes","site.where(site!='c','b')","own.case_when([(own=='4',dose)])","dose.case_when([(dose=='4',own)])","dose.case_when([(load>1.5,dose+'0')])"]
out={}
for f in T:
    df=frame()
    try:
        Z,names,spec=design_matrix_from_df(df,None,f); Z=np.asarray(Z,float); r=["ok",list(Z.shape),np.round(np.nan_to_num(Z[:3],nan=-99),6).tolist()]
        try: P=np.asarray(prepare_Z(df.head(6),names,spec),float); r.append("predicts" if np.allclose(P,Z[:6],equal_nan=True) else "PREDICTS OTHERWISE "+str(P[:3].tolist()))
        except Exception as e: r.append("prediction refused "+type(e).__name__+" "+str(e)[:90])
    except Exception as e: r=["refused",type(e).__name__,str(e)[:140]]
    out[f]=r
json.dump(out,open(sys.argv[1],"w")); print(pd.__version__,len(out),sum(v[0]=="ok" for v in out.values()))
