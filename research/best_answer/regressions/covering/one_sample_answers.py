"""One-sample data in windows of every sort and what the cover says of each, to
compare with another method.

    python one_sample_answers.py > one_sample_answers.json

Each entry: the law of z = k + b v; the rows [l, s, e, r] (null for no end; a
failure has s = e), one unit each; whether it is shown that a best answer
exists (true, false, or null for not known); and the best point found, its
log-likelihood (with the density of v, no constant left out) and by how much
it can be beaten.
"""

import json

import numpy as np
from samples import sample

from surpyval.utils.covering_laws import LAWS, natural, standard
from surpyval.utils.covering_proof import cover

np.seterr(all="ignore")
out = []
for law in ("cloglog", "probit", "logit"):
    for seed in range(200, 214):
        for kind in ("late", "end", "both"):
            rng = np.random.default_rng([seed, 13])
            rows = sample(rng, 7, 0, kind, law)
            M = LAWS[law](*rows)
            at = np.array([0.0, 1.0])
            found = cover(
                M, natural(at) if law == "probit" else at, True, 30_000
            )
            at = standard(found.at) if law == "probit" else found.at
            at = [float(x) for x in at]
            value = found.value
            if law == "cloglog":
                # (log b goes with the constant there)
                at[0] -= float(np.log(at[1]))
            ages = np.column_stack(rows[1:5]).tolist()
            exists = True if found.proven else False if found.none else None
            out.append(
                {
                    "law": {
                        "cloglog": "smallest value",
                        "probit": "normal",
                    }.get(law, "logistic"),
                    "rows": [
                        [x if np.isfinite(x) else None for x in row]
                        for row in ages
                    ],
                    "exists": exists,
                    "k": at[0],
                    "b": at[1],
                    "log_likelihood": float(value),
                    "gap": found.gap,
                }
            )
print(json.dumps(out, indent=0))
