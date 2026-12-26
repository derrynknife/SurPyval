# Theorem 7a in the package: a wish, not done

For the Logistic, and the LogLogistic on the log of the age: failures at known
ages and running units only, no upper limits, every unit entered at the same
age `c` (above 0 for the LogLogistic). The answer "not known" can then be:

- no best answer, if one time explains every row or `D <= 0`;
- a best answer, and one peak at most, if not.

`H` = weight of the failures / total time watched from `c`, and

    D = sum n (1 - exp(-H (p - c))) - sum over failures n exp(-H (y - c)).

(This is `D` of the page times `exp(H c)`; the sign is the same.) A sign within
rounding of 0 should stay "not known". `B = d log H - d`.

Cases for a Logistic, worked out by a program:

| entry | failures (weight) | running (weight) | D | B | highest value found |
|---|---|---|---|---|---|
| 2 | 3, 4, 5, 6 | | 0.754521 | -7.665163 | -6.199502 (rate 1.33845, mode 4.41341) |
| 2 | 4 (2), 5 (3) | 6 (4) | 0.582657 | -13.789290 | -11.731531 (rate 1.14297, mode 5.55616) |
| 0 | 1, 2, 3 | | 0.604919 | -5.079442 | -3.748645 (rate 1.85941, mode 1.95726) |
| 2 | 2.5, 3, 4, 9 | | -0.092072 | -7.860324 | none: runs off to B |
| 2 | 2.5 (3), 4 (2) | 12 (4) | -1.222950 | -16.041372 | none: runs off to B |
| 2 | 2.2, 3, 8 | | -0.322740 | -5.626406 | none: runs off to B |

For a LogLogistic take the exponentials of these ages.
