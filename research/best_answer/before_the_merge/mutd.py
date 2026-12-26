import subprocess,sys,shutil,os,re
S='/tmp/claude-0/s/057592816658/scratchpad/'; U='surpyval/univariate/parametric/'
M=[('BG no better start',U+'distributions/beta_geometric.py',"        return member_above(surv_data, -float(results[\"_neg_ll\"]))","        return None",'beta_geometric_windows'),
('NB no better start',U+'distributions/negative_binomial.py',"        return member_above(surv_data, -float(results[\"_neg_ll\"]))","        return None",'negative_binomial_windows'),
('ran off never unsaid',U+'optimised_fit.py',"        if gap is None:\n            return said\n        results[","        if True:\n            return said\n        results[",'beta_geometric_windows negative_binomial_windows'),
('BG gathers 0',U+'_beta_geometric_windows.py',None,None,'beta_geometric_windows'),
('NB gathers 0',U+'_negative_binomial_windows.py',None,None,'negative_binomial_windows'),
('zeros of edges',U+'_beta_geometric_windows.py','EDGES',None,'beta_geometric_windows'),
('NB edges none',U+'_negative_binomial_windows.py','EDGES',None,'negative_binomial_windows')]
for k,(n,f,a,b,T) in enumerate(M):
    if k%2!=int(sys.argv[1]): continue
    d=S+f'mutd/{k}'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(S+'c3/surpyval',d+'/surpyval',ignore=shutil.ignore_patterns('__pycache__')); [shutil.copy(S+'c3/'+q,d) for q in('conftest.py','pyproject.toml')]
    s=open(d+'/'+f).read()
    if a is None: s=s+"\n\ndef gathers(surv_data):  # broken\n    return 0\n"
    elif a=='EDGES': s=s+"\n\ndef edges(rows):  # broken\n    return []\n"
    else:
        if s.count(a)!=1: print(n,'NOT ONE',s.count(a)); continue
        s=s.replace(a,b)
    open(d+'/'+f,'w').write(s)
    try: r=subprocess.run([sys.executable,'-m','pytest','-q','-x','-p','no:cacheprovider',*[f'surpyval/tests/univariate/parametric/test_counts_maximum_{t}.py' for t in T.split()]],cwd=d,capture_output=True,text=True,timeout=140,env={**os.environ,'PYTHONPATH':d}).stdout.splitlines()
    except subprocess.TimeoutExpired: print(n,'TIME'); continue
    print(n,'|',r[-1],'|',[x[:150] for x in r if x.startswith('FAILED')],flush=True)
