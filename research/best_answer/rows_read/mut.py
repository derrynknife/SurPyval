import subprocess,os
D="surpyval/utils/surpyval_data.py"; F="surpyval/utils/data_formats.py"
M=[("none",D,"",""),("right with tr not recast",D,"recast_r = (self.c == 1) & has_tr","recast_r = (self.c == 1) & has_tr & False"),
("x == tr running taken",F,"(has_tr & point & (c == 1) & (lo >= t[:, 1]))","(has_tr & point & (c == 1) & (lo > t[:, 1]))"),
("interval from its entry refused",F,"(has_tl & ~point & (t[:, 0] > lo))","(has_tl & ~point & (t[:, 0] >= lo))"),
("entered at the age counted",F,'x, side="left")]','x, side="right")]'),
("rows equal but for tr put together",F,"+ [c, t[:, 0], t[:, 1]]","+ [c, t[:, 0], t[:, 0]]"),
("covariates of the windows",D,"self.Z_t = Z_arr[self.truncated_mask]","self.Z_t = Z_arr[self.truncated_mask][::-1]"),
("arithmetic on an age",D,"        lo = np.where(recast_l, t[:, 0], lead)" if False else "            lo = np.where(recast_l, t[:, 0], lead)","            lo = np.where(recast_l, t[:, 0] + 1e-9 * abs(t[:, 0]), lead)"),
("the scale of the weights",D,"return w * (n.sum() / np.sum(n * w))","return w * (n.size / np.sum(n * w))"),
]
for t,f,a,b in M:
    s=open(f).read()
    if a: assert s.count(a)==1,(t,s.count(a)); open(f,"w").write(s.replace(a,b))
    o=subprocess.run("python -m pytest -q -n 3 surpyval/tests/test_rows_mean_what_the_proofs_say.py -p no:cacheprovider",shell=True,capture_output=True,text=True,env={**os.environ,"PYTHONPATH":".","OMP_NUM_THREADS":"1"}).stdout.strip().splitlines()[-1]
    print(t,"|",o,flush=True); open(f,"w").write(s)
