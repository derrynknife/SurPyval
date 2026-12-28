import sys,time,warnings; sys.argv=['x','/dev/null','joint','0','1','0']; src=open('lf/fits.py').read().split('if __name__')[0].replace('r.choice([12,25,40])','BIG').replace('r.choice([6,15,30])','BIG'); exec(src); warnings.simplefilter('ignore')
for BIG in (300,3000):
    for nm,f,j in (('logn',logn,1),('joint',joint,4),('joint gap',joint,2)):
        m=f(j)[0](); t=time.time(); k=m.parameter_names[1]; v=m.param_cb(k,method='lr'); print(BIG,nm,k,v,'%.1f s'%(time.time()-t),flush=True)
import threading
ms=[joint(j)[0]() for j in (1,3,1,3)]; ref=[joint(j)[0]().param_cb('kappa' if False else ms[0].parameter_names[1],method='lr').tolist() for j in (1,3)]; got=[None]*4
def go(q): got[q]=ms[q].param_cb(ms[0].parameter_names[1],method='lr').tolist()
T=[threading.Thread(target=go,args=(q,)) for q in range(4)]; [t.start() for t in T]; [t.join() for t in T]; print('threads',np.max(abs(np.array(got)-np.array(ref*2))))
