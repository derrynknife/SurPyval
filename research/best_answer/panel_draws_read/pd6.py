# the planted fault: neg_ll_of without its line of -inf; where a hazard is infinite, or a sum overflows
import re,inspect,textwrap,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.tests.bayes import test_panel_draws_together as T; from surpyval.multistate import _panel_likelihood as L
src=textwrap.dedent(inspect.getsource(L.ForwardPanelLikelihood.neg_ll_of)); cut=re.sub(r"\n\s+total\[~np.all\(\(sc > 0\).*?-np.inf","",src); assert cut!=src; ns=dict(vars(L)); exec(cut,ns); keep=L.ForwardPanelLikelihood.neg_ll_of
g=T.target_of(T.ONE_WAY,[sp.Exponential,sp.Weibull,sp.Exponential],timed=True); pdx=g.lik.pdata
R=np.random.default_rng([149,0]); th=np.vstack([T.spread(g,150,z,seed=5) for z in(1.,20.,95.)]); th[::7,int(R.integers(th.shape[1]))]=0.
a=g.log_lik_of_draws(th); w=g.log_lik(th); L.ForwardPanelLikelihood.neg_ll_of=ns["neg_ll_of"]; b=g.log_lik_of_draws(th)
print("with the line differs from one by one in",int((np.isfinite(a)!=np.isfinite(w)).sum()),"without it",int((np.isfinite(b)!=np.isfinite(w)).sum()),"+inf without:",int(np.isposinf(b).sum()),"rows",len(th),"finite",int(np.isfinite(w).sum()))
