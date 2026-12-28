import sys; sys.argv=['x','/dev/null','joint','0','1','0']; exec(open('lf/fits.py').read().split('if __name__')[0]); np.seterr(all='ignore')
import surpyval._likelihood_ratio.engine as E, surpyval._likelihood_ratio.precision as pr
for nm in ('is_far',):
    for mod in (E,pr):
        if hasattr(mod,nm):
            o=getattr(mod,nm)
            def w(*a,o=o,**k): r=o(*a,**k); print('   is_far',[np.asarray(v,float).tolist() if not isinstance(v,(str,type(None))) else v for v in a[:1]],r); return r
            setattr(mod,nm,w)
m=joint(1)[0]()
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter('always'); print(m.param_cb('terminal_shape',method='lr',bound='lower',alpha_ci=.025)); print([str(q.message)[:200] for q in W])
