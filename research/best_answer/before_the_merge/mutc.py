import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; U='surpyval/univariate/parametric/'
M=[('as_ranges 1 as interval',U+'fitters/count_rows.py',"first = count & (high <= 1.0)","first = count & (high <= 0.0)",'discretize'),
('exact kept for Discretize',U+'fitters/concave.py','kinds = kinds - {"exact"} | {"interval"}','kinds = kinds',  'discretize verdicts'),
('settled False',U+'_maximum_exists.py',"settled = edge.slope <= -ROUNDING","settled = False",'promotion_time verdicts'),
('no weibull_has_none',U+'_maximum_exists.py',"settled = weibull_has_none(ages, failed, rows.weight)","settled = True",'promotion_time verdicts'),
('bootstrap at an end silent',U+'_bootstrap.py','    end = getattr(model, "_at_an_end", "")\n    if end:','    end = getattr(model, "_at_an_end", "")\n    if False:','geometric verdicts'),
('early mass off',U+'distributions/discretize.py',"early = _value(ff) < 0.5","early = _value(ff) < 0.0",'discretize verdicts'),
('at an end never',U+'_fit_inputs.py',None,None,'geometric verdicts'),
('log_first off',U+'distributions/discretize.py',"first = early & (_value(mass) < _FEW_DIGITS) & (k > start)","first = early & (_value(mass) < 0) & (k > start)",'discretize')]
for k,(n,f,a,b,T) in enumerate(M):
    if k%4!=int(sys.argv[1]): continue
    d=S+f'mutc/{k}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'c1/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'c1/'+q,d) for q in('conftest.py','pyproject.toml')]
    s=open(d+'/'+f).read()
    if a is None:
        f=U+'optimised_fit.py'; s=open(d+'/'+f).read(); a="end = self._mle_at_an_end(surv_data)"; b="end = None"
    if s.count(a)!=1: print(n,'NOT ONE',s.count(a)); continue
    open(d+'/'+f,'w').write(s.replace(a,b))
    try: r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider',*[f'surpyval/tests/univariate/parametric/test_counts_maximum_{t}.py' for t in T.split()]],cwd=d,capture_output=True,text=True,timeout=230,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines()
    except subprocess.TimeoutExpired: print(n,'TIME'); continue
    print(n,'|',r[-1],'|',[x[:150] for x in r if x.startswith('FAILED')],flush=True)
