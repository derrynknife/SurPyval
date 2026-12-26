import warnings,numpy as np,surpyval.recurrent as R,json
def say(t,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=f(); print('\n#',t,'->',getattr(m,'maximum',None),getattr(m,'maximum_exists','-'),getattr(m,'params',None)); [print('   *',str(q.message)[:700]) for q in w]
        except Exception as e: print('\n#',t,'->',type(e).__name__,str(e)[:300])
import importlib.util
for file,ks in (('gro2.py',('20071','20119','20473')),('gro.py',('81','148','977','581'))):
    s=importlib.util.spec_from_file_location('k',file); K=importlib.util.module_from_spec(s); s.loader.exec_module(K)
    for n,f,*g in K.cases():
        if n.split()[0] in ks: say(n,f)
        if int(n.split()[0])>(20473 if file=='gro2.py' else 977): break
x=[5.,5,5,8,11,15,19]; say('CoxLewis change, early failures all at tau',lambda:R.ChangePoint(R.CoxLewis,tau=5.).fit(x+[20],c=[0]*7+[1]))
say('JM one failure, time after',lambda:R.JelinskiMoranda.fit([3.,9.],c=[0,1],gaps=True)); say('JM one failure at the end',lambda:R.JelinskiMoranda.fit([3.],gaps=True))
say('Crow counts, late rate c/t',lambda:R.CrowAMSAA.fit(np.array([[1.,2],[2,4],[4,8],[8,16]]),i=[1,2,3,4],c=[2]*4,n=[7,7,7,7]))
