import numpy as np,surpyval as sp
exec(open('window_nb27.py').read().split("def ll")[0].split("mp.mp.dps=40\n")[1].join(["inf=np.inf\n",""]))
from surpyval.univariate.parametric import _negative_binomial_windows as W
for d,at in D:
    n=len(d['x']); S=sp.SurpyvalData(np.array(d['x'],float),d['c'],d['n'],tl=np.array(d.get('tl',[0]*n),float),tr=np.array(d.get('tr',[np.inf]*n)))
    print('shortfall of the member',at,W.shortfall(S,at))
