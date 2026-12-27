import subprocess,os
R="surpyval/univariate/regression/_rare_groups.py"; F="surpyval/univariate/regression/_fit_skeleton.py"
M=[("PO sign",R,"return -1.0 if kind == PROPORTIONAL_ODDS else 1.0","return 1.0"),
("AFT scale",R,"        return 1.0 / spread\n    return -1.0","        return 1.0\n    return -1.0"),
("not back among data",R,"    ways = [back_among_the_data(kind, dist, data, params)]","    ways = [None]"),
("no way short of a limit",R,"        ways.append(some.short_of_it)","        pass"),
("not thorough",R,"params, thorough=True)","params, thorough=False)"),
("not from a lower peak",F,'if verdict.no_maximum or verdict.maximum == "local maximum":\n        for params',"if verdict.no_maximum:\n        for params"),
("fixed not left alone",F,"                and not fixed\n                and _no_bounds(bounds[fitter.k_dist :])\n            ):\n                there, higher","                and _no_bounds(bounds[fitter.k_dist :])\n            ):\n                there, higher"),
("bounds not left alone",F,"                and not fixed\n                and _no_bounds(bounds[fitter.k_dist :])\n            ):\n                there, higher","                and not fixed\n            ):\n                there, higher"),
("early units forgotten",R,'    early = np.isfinite(first) & (first > _NEARLY) & (law == "logistic")\n    if not','    early = np.zeros(len(rare), bool)\n    if not'),
]
for t,f,a,b in M:
    s=open(f).read(); assert s.count(a)==1,(t,s.count(a)); open(f,"w").write(s.replace(a,b))
    o=subprocess.run("timeout 200 python -m pytest -q -n 2 surpyval/tests/univariate/regression/test_truncation.py -k 2400 -p no:cacheprovider",shell=True,capture_output=True,text=True,env={**os.environ,"PYTHONPATH":os.getcwd(),"OMP_NUM_THREADS":"1"}).stdout.strip().splitlines()[-1]
    print(t,"|",o,flush=True); open(f,"w").write(s)
