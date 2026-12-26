import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; U='surpyval/univariate/parametric/'
M=[('few not refused after',U+'_fit_inputs.py',"        if asked and how == \"MLE\" and maximum == \"no finite maximum\":","        if False:"),
('settled True',U+'_maximum_exists.py',"settled = weibull_has_none(ages, failed, rows.weight)","settled = True"),
('no member above',U+'distributions/promotion_time.py',"        return member_above(self, surv_data, edge)","        return None"),
('denied',U+'distributions/promotion_time.py',"        return self._edge_below(surv_data) is not None","        return False")]
for k,(n,f,a,b) in enumerate(M):
    if k%2!=int(sys.argv[1]): continue
    d=S+f'mutc2_{k}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'c1/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'c1/'+q,d) for q in('conftest.py','pyproject.toml')]
    s=open(d+'/'+f).read(); assert s.count(a)==1,n; open(d+'/'+f,'w').write(s.replace(a,b))
    r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider']+['surpyval/tests/univariate/parametric/test_counts_maximum_%s.py'%t for t in ('verdicts','promotion_time')],cwd=d,capture_output=True,text=True,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines(); print(n,'|',r[-1],[x[:140] for x in r if x.startswith('FAILED')],flush=True); shutil.rmtree(d)
