# The three regressions with linear log odds, beside the search (#2513)

`PO(LogLogistic)`, `LogisticPO`, `AFT(LogLogistic)`: solved against searched
(the same fit with `_fit_skeleton._without_a_search` answering `None`), one
thread, random sets with two covariates.

- `sets.py`: failures, running units, looks, mixed and inspections alone, 12,
  30 and 200 rows, 540 sets. Log-likelihood never lower beyond rounding, up to
  3.7e-9 above; standard errors within 1e-5 of each other. 4 to 10 ms a fit,
  20 to 140 ms searched.
- `hard.py 0 6`: 3,240 fits: a group with nobody failed, covariates that are
  constant, nearly constant, said by the others, of sizes 1e6 and 1e-6, far out;
  ages over many decades; counts to 100,000; rounded ages; as many covariates
  as six. Every verdict, refusal and warning is the same (three refusals differ
  in the fourth digit of a number they name). With large counts the solved
  fit is up to 3.4e-7 above. Where the scale is 1e-102 the search had lost the
  standard errors (one off by 2 %); the solved ones are those of the plain
  logistic regression to every digit compared.
- `big.py d|s PO run`: 100,000 rows, 20 covariates: 0.8 s, searched 2.2 to
  3.4 s, the same memory (0.4 GB).
- `tm.py`: a whole fit, median of 15, two covariates, failures and running
  units, ms:

| | 200 rows before | now | 20,000 rows before | now |
|---|---|---|---|---|
| PO(LogLogistic) | 54.4 | 4.3 | 139.8 | 25.0 |
| AFT(LogLogistic) | 46.2 | 4.3 | 106.1 | 23.5 |
| LogisticPO | 39.1 | 3.9 | 97.9 | 23.4 |

`fit_bayes` starts from the solved fit, as that of a WeibullPH does; its
intervals move by at most 8e-7 of themselves.
