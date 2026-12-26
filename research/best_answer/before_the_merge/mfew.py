import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; U='surpyval/univariate/parametric/'
for n,a,b in(('few never refused',"            if not at_a_peak:\n                distinct","            if False:\n                distinct"),('few always refused',"            if not at_a_peak:\n                distinct","            if True:\n                distinct")):
    d=S+'mfew'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'lf4/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'lf4/'+q,d) for q in('conftest.py','pyproject.toml')]
    f=d+'/'+U+'_fit_inputs.py'; s=open(f).read(); assert s.count(a)==1; open(f,'w').write(s.replace(a,b))
    r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider','surpyval/tests/univariate/parametric/test_few_failures.py'],cwd=d,capture_output=True,text=True,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines(); print(n,'|',r[-1],[x[:140] for x in r if x.startswith('FAILED')])
shutil.rmtree(d)
