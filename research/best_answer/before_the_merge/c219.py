import importlib.util,sys,numpy as np,surpyval as sp,warnings
s=importlib.util.spec_from_file_location('k','cn2.py'); K=importlib.util.module_from_spec(s); s.loader.exec_module(K)
for n,f,g in K.cases():
    i=int(n.split()[0])
    if i>489: break
    if i in(199,219,287,489,69):
        kw=f.__defaults__[1]; print('\n',n,{k:(np.asarray(v).tolist() if not isinstance(v,(bool,dict)) else v) for k,v in kw.items()})
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try: m=f(); print('  ',m.maximum,m.params,-m.neg_ll(),[str(q.message)[:420] for q in w])
            except Exception as e: print('  ',str(e)[:200])
def t(n,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f(); print(n,m.maximum,m.params,-m.neg_ll(),[str(q.message)[:200] for q in w])
        except Exception as e: print(n,type(e).__name__,str(e)[:420])
print()
t('all at the first value of their windows BG',lambda:sp.BetaGeometric.fit([1,3,2],tl=[0,2,1])); t('NB',lambda:sp.NegativeBinomial.fit([1,3,2],tl=[0,2,1]))
t('BG all 1',lambda:sp.BetaGeometric.fit([1,1,1],tr=[4,5,9])); 
