import inspect,numpy as np
import surpyval.recurrent._baseline_slopes as B
from surpyval.recurrent.competing_risks.regression import _cause_frailty_engine as e
s=inspect.getsource(B.baseline_slopes); assert 'float(v) for v' in s
exec(s.replace('[float(v) for v','[np.float64(v) for v'),B.__dict__); e.baseline_slopes=B.baseline_slopes
import sys; sys.argv=['x','cause','37','b: beta']; exec(open('nf/tb.py').read())
