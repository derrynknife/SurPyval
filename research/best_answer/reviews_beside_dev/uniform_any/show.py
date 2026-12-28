import sys; js=[int(v) for v in sys.argv[1:]]; sys.argv=['x']; exec(open('ua/run.py').read().split('if __name__')[0]); import traceback; warnings.simplefilter('ignore')
for j in js:
    kw,d=case(j); print(j,d,{k:(np.asarray(v)/(d['unit'] if k!='n' else 1)).tolist() for k,v in kw.items()})
    try: M=sp.Uniform.fit(**kw); print(M.params,M.maximum,M.maximum_gap,M.neg_ll(),[(q.params,q.below_best) for q in M.solution.optima],M.maximum_check()); R=rows(**kw); print('mine',L(R,*M.params))
    except Exception: print('\n'.join(traceback.format_exc().splitlines()[-14:]))
