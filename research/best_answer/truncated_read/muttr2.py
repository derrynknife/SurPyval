import subprocess,sys,shutil,os
S='/tmp/claude-0/s/057592816658/scratchpad/'; f='surpyval/utils/windowed_maximum_proof.py'
M=[('law not asked, flat',"        above = above and law_above(seen, link, at.k, at.ceiling(value))","        above = above"),('law not asked, windows',"        above = above and law_above(seen, \"probit\", top.k, top.ceiling(value))","        above = above"),('1/40 not asked',"        if away > 1.0 / 40.0:  # (what the bound asks)","        if False:")]
for i,(n,a,b) in enumerate(M):
    if i%3!=int(sys.argv[1]): continue
    d=S+f'muttr_{i}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'tru/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'tru/'+q,d) for q in('conftest.py','pyproject.toml')]
    s=open(d+'/'+f).read()
    if s.count(a)!=1: print(n,'COUNT',s.count(a)); continue
    open(d+'/'+f,'w').write(s.replace(a,b))
    try: r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider','surpyval/tests/univariate/regression/test_windowed_maximum.py','surpyval/tests/utils/test_law_above_the_limit.py'],cwd=d,capture_output=True,text=True,timeout=230,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines(); print(n,'|',r[-1],[x[:130] for x in r if x.startswith('FAILED')],flush=True)
    except subprocess.TimeoutExpired: print(n,'TIME')
    shutil.rmtree(d)
