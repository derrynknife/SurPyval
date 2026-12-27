# Turnbull's default bounds with inspections and withdrawals (#2452)

`coverage.py`: 60 lives from a Weibull (10, 2), inspected at every multiple of
a step, a share of them given a withdrawal age uniform in (0, 4). How often the
95% bounds of the survival hold it, in 1,000 samples (standard error 0.007 at
0.95), with the variance

- **before**: Greenwood's sum over the expected counts of the estimate, in
  which a withdrawn unit is shared out as failures at later ages;
- **now**: over the counts observed, in which it leaves the risk set at the age
  it was last seen at.

The estimate is the same. "Width" is the mean width now over that before. The
seeds were fixed before the first run.

| Step | Withdrawn | Estimator | Age | Before | Now | Width |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0% | Fleming-Harrington | 4 | 0.963 | 0.963 | 1.00 |
| 1 | 0% | Fleming-Harrington | 8 | 0.960 | 0.960 | 1.00 |
| 1 | 0% | Kaplan-Meier | 4 | 0.963 | 0.963 | 1.00 |
| 1 | 0% | Kaplan-Meier | 8 | 0.960 | 0.960 | 1.00 |
| 1 | 30% | Fleming-Harrington | 4 | 0.911 | 0.959 | 1.16 |
| 1 | 30% | Fleming-Harrington | 8 | 0.907 | 0.955 | 1.18 |
| 1 | 30% | Kaplan-Meier | 4 | 0.909 | 0.959 | 1.17 |
| 1 | 30% | Kaplan-Meier | 8 | 0.906 | 0.959 | 1.18 |
| 1 | 60% | Fleming-Harrington | 4 | 0.825 | 0.938 | 1.45 |
| 1 | 60% | Fleming-Harrington | 8 | 0.793 | 0.955 | 1.51 |
| 1 | 60% | Kaplan-Meier | 4 | 0.822 | 0.938 | 1.47 |
| 1 | 60% | Kaplan-Meier | 8 | 0.794 | 0.959 | 1.54 |
| 3 | 0% | Fleming-Harrington | 3 | 0.967 | 0.967 | 1.00 |
| 3 | 0% | Fleming-Harrington | 9 | 0.940 | 0.940 | 1.00 |
| 3 | 0% | Kaplan-Meier | 3 | 0.967 | 0.967 | 1.00 |
| 3 | 0% | Kaplan-Meier | 9 | 0.940 | 0.940 | 1.00 |
| 3 | 30% | Fleming-Harrington | 3 | 0.950 | 0.961 | 1.17 |
| 3 | 30% | Fleming-Harrington | 9 | 0.893 | 0.947 | 1.18 |
| 3 | 30% | Kaplan-Meier | 3 | 0.946 | 0.961 | 1.17 |
| 3 | 30% | Kaplan-Meier | 9 | 0.895 | 0.945 | 1.18 |
| 3 | 60% | Fleming-Harrington | 3 | 0.856 | 0.904 | 1.44 |
| 3 | 60% | Fleming-Harrington | 9 | 0.806 | 0.943 | 1.51 |
| 3 | 60% | Kaplan-Meier | 3 | 0.856 | 0.899 | 1.46 |
| 3 | 60% | Kaplan-Meier | 9 | 0.802 | 0.943 | 1.54 |

With nobody withdrawn the two are the same to rounding. The one low figure now,
0.90 at age 3 with 60% withdrawn and inspections every 3, is of few failures: in
63 of the 1,000 samples none was found by age 3, where the estimate is 1 and its
bounds are 1 and 1, as the Kaplan-Meier's are.
