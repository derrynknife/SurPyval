# Window ends written for "no end" (#2515)

- Known left: `Gompertz.fit` on ranges that meet at two ages a millionth apart (2.4 and 2.4000024, in units of 3.6e12), with their other ends at 1e8 times that unit: "unverified", where an end up to 1e7 or none says "verified". The estimate is the same to 1e-14 in log-likelihood. Before #2515 the label was lost from 1e9 on.
