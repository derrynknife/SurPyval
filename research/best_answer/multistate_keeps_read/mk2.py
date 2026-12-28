exec(open("../mk1.py").read().split("k,Z=spells(200,1)")[0]); import time
sys.setswitchinterval(1e-6); E=[]; T0=P.fit(**spells(40,3)[0]); T0._matrices=lambda *a:np.zeros((a[3].size,3,3)) if 0 else type(T0)._matrices(T0,*a)
# the eviction alone, as eight threads would do it
def go(t):
    for q in range(20000):
        try: T0._kept_moved((q*t)%13,1)
        except BaseException as e: E.append(repr(e)[:60])
T=[threading.Thread(target=go,args=(t,)) for t in range(1,9)]; [t.start() for t in T]; [t.join() for t in T]; print("threads, 160,000 looks: errors",len(E),set(E.copy()).__len__(),E[:2])
import inspect; print("default n_boot",inspect.signature(C.cb).parameters["n_boot"].default)
