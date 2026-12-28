# Clustered standard errors with few clusters

Read at 4499097ad. `sim.py PART REPS`: a WeibullPH on 6 or 10 clinics whose
treatment effects differ, with 3 parameters, with more parameters than clinics,
and with a column for each clinic: the spread of the estimate beside its
clustered and its plain standard error. Results of 964602043, 2 times 400:

| | sd of the estimate | clustered | plain |
|---|---|---|---|
| 6 clinics, 3 parameters | 0.23 | 0.18 | 0.11 |
| 6 clinics, 9 parameters | 0.22 | 0.18 | 0.11 |
| 6 clinics, a column for each (8) | 0.22 | 0.21 | 0.11 |
| 10 clinics, 3 parameters | 0.17 | 0.15 | 0.08 |
| 10 clinics, 13 parameters | 0.18 | 0.15 | 0.08 |
| 10 clinics, a column for each (12) | 0.18 | 0.17 | 0.09 |

`some.py FILE`: 12 clinics with a column for some or all of them, clustered by
clinic, on six families; read at 01574afc3.
