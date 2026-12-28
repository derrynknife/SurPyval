# The numbers of a version beside those of 0.36

`run.py` (2,798 samples) and `run_more.py` (162) fit by maximum likelihood,
product spacings and moments; `run_solved.py` (1,455) has the families whose
fits are solved in 0.37, ten regressions, plotted fits and competing risks,
with the defaults that changed (`heuristic`, `how`) given as they were in 0.36.
The seeds are fixed. Each takes `SHARD OF FILE [EVERY]`, with the version on
the path:

    PYTHONPATH=$VERSION:$HERE python run_solved.py 0 4 results/new_v036_0

The files are `full_`, `ext_` and `new_`, then `msays` for the newer version
or `v036`, then the shard. `F=new RESULTS=results python compare.py [words of
a heading] [how many]` lists what differs. Four processes of one thread: about
three quarters of an hour a version for the first two, a quarter for the third.

`CompetingRisks.df` differs on purpose and is not asked for.

`results/` has the answers of 0.36, on Python 3.13 and one thread a process:
unpack each to `full_v036_0`, `ext_v036_0` and `new_v036_0` to compare with.

`./compare_all.sh VERSION RESULTS` does all of it, about 45 minutes, and writes
what differs to `RESULTS/summary.txt`.
