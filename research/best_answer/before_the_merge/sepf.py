import surpyval as sp,warnings,time
def t(n,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f(); print(n,'->',m.maximum,getattr(m,'maximum_exists','-'),m.dist_params,m.beta,m.theta,[str(q.message)[:120] for q in w])
        except Exception as e: print(n,'->',type(e).__name__,str(e)[:420])
Z=[[1],[1],[0],[0]]; g=[0,1,0,1]
t('failures, separates',lambda:sp.WeibullFrailty.fit([1,1,3,3],Z=Z,groups=g))
t('all with Z=1 fail, none with 0',lambda:sp.WeibullFrailty.fit([1,2,3,3.5],Z=Z,c=[0,0,1,1],groups=g))
t('inspected, separates',lambda:sp.WeibullFrailty.fit([[1,2],[1,2],[3,4],[3,4]],Z=Z,groups=g))
t('inspected, none with Z=0 failed',lambda:sp.WeibullFrailty.fit([[1,2],[2,3],[3,3],[4,4]],Z=Z,c=[2,2,1,1],groups=g))
t('no frailty, inspected, separates',lambda:sp.WeibullPH.fit([[1,2],[1,2],[3,4],[3,4]],Z=Z))
t('all in one interval',lambda:sp.WeibullFrailty.fit([[2,3]]*6,groups=[0,0,1,1,2,2]))
