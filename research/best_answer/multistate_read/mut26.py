import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; f='surpyval/univariate/competing_risks/_alone.py'
M=[('three causes',"    if len(causes) != 2 or not all(name in _MOVED","    if not all(name in _MOVED"),('unknown before',"        before = ~rows.unknown & (\n","        before = (\n"),('late entry',"            or np.any(rows.entry > start)\n        ):\n            continue","        ):\n            continue"),('running after L',"            np.where(rows.failed, rows.high, rows.low) <= low\n","            np.where(rows.failed, rows.high, -np.inf) <= low\n"),('gathered never',"            if within > 1.0 - _OUTSIDE:","            if False:"),('an own failure elsewhere',"        if np.all(same[own]) and np.all(same | before):","        if np.all(same | before):")]
for i,(n,a,b) in enumerate(M):
    if i%2!=int(sys.argv[1]): continue
    d=S+f'mut26_{i}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'mst/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'mst/'+q,d) for q in('conftest.py','pyproject.toml')]
    s=open(d+'/'+f).read()
    if s.count(a)!=1: print(n,'COUNT',s.count(a)); continue
    open(d+'/'+f,'w').write(s.replace(a,b))
    r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider','surpyval/tests/univariate/competing_risks/test_alone.py'],cwd=d,capture_output=True,text=True,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines(); print(n,'|',r[-1],[x[:130] for x in r if x.startswith('FAILED')],flush=True); shutil.rmtree(d)
