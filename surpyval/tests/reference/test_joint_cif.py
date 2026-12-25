"""The chance of each failure mode of a running item under a joint model
(``predict(...).cif(x, mode)``) against R's ``JM`` on the Mayo PBC trial.

R 4.3.3, ``JM`` 1.5.2, ``nlme`` 3.1.164 and ``survival`` 3.5.8, printed
by ``scripts/reference/reference_r_jm_cif.R``. The marker is log serum
bilirubin, a line in years with a level and a rate of each patient's own;
the two failure modes are death and transplant. ``JM`` fits competing
risks only with a B-spline baseline hazard for each mode
(``method = "spline-PH-GH"``, ``CompRisk = TRUE``), SurPyval's
``WeibullJointPH`` a Weibull for each: the models differ in the baseline
by definition. ``JM``'s control was tightened before comparing (its
pseudo-adaptive rule in place of the method's default, which moves the
noise sd from 0.347 to 0.383; tolerances 1e-9 and 1e-12).

``survfitJM`` refuses competing-risks fits, so the script works out each
mode's cumulative incidence from the definition, ``E[int_u^x h_k(s | b)
S(s | b) / S(u | b) ds]`` over the line's parameters given the readings
to ``u`` and survival to it, with rules far finer than either program's.
The same code gives ``JM``'s log-likelihood at its estimates to 0.03
(-2031.452 against ``JM``'s -2031.481, the difference ``JM``'s 15-point
rule's), so it reads ``JM``'s model as ``JM`` does. Three checks:

- **The definition (the matching specification).** The same code with
  SurPyval's Weibull baselines at SurPyval's estimates gives SurPyval's
  incidences: to 1e-6 (set from the two quadratures; found 2e-8).
- **The fit.** The line, the spreads, the noise and each mode's
  association within 0.15 of their standard errors and the shared
  standard errors within 6%, the tolerances of the links' comparison
  (``test_joint_links.py``). Found: within 0.14 (the transplant's
  association) and 4.2%.
- **The incidences of the two models.** Expected beforehand to agree to
  0.03 where the two models answer the same question despite their
  baselines: the chance of failing by either mode, for every patient
  (found: by at most 0.026), and each mode's chance for patients 2 and 25
  (found: by at most 0.023). Patient 93's split between the modes is not
  compared. It depends on the shape of each mode's baseline hazard, which
  is where the models differ by definition: ``JM``'s spline baseline of
  transplant rises to a peak at 6 to 7 years and then falls (about 0.0145
  at 6 years at a marker of 0.60, against the Weibull's 0.0074), which no
  Weibull can, and patient 93's high bilirubin multiplies that difference
  over the 4 to 8 years asked (death 0.784 in SurPyval, 0.684 in ``JM``
  at 8 years; transplant 0.187 and 0.289), while the chance of failing by
  either mode, which the data pin down whatever the baselines, agrees.
  No tolerance can be set beforehand for a difference of definition, so
  that split is checked only on SurPyval's own model, by the first check
  (to 1e-6).
"""

import warnings

import numpy as np
import pytest

from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
from surpyval.datasets import load_pbc2

# fmt: off
#: SurPyval's estimates on these data, typed into the R script
SURPYVAL_PARAMS = [
    0.48984151157018657, 0.18992631056176268, 1.0003647649829397,
    0.1832865465123581, 0.43837930011615606, 0.3470188632255005,
    34.93125094358623, 1.0269398477692466, 1.2338502319544762,
    65.44708386682149, 1.4604210575441516, 1.2105691465784787,
]
#: The patients still alive at ``given``, with their readings to it, and
#: the ages ``given + 1, 2, 4``
CASES = [(2, 5.0), (25, 3.0), (93, 4.0)]
#: The incidences of SurPyval's model at its estimates, worked out in R
R_SURPYVAL = {
    2: {"dead": [0.05161935261, 0.1140235002, 0.2671417637],
        "transplanted": [0.01299998453, 0.02979749523, 0.0745476601]},
    25: {"dead": [0.007796357717, 0.01629007196, 0.03624750108],
         "transplanted": [0.001670715821, 0.003694704994, 0.00905545413]},
    93: {"dead": [0.2951952386, 0.5627250171, 0.7840597894],
         "transplanted": [0.0656941193, 0.1298961143, 0.1873967265]},
}
#: The incidences of JM's model at its estimates
R_JM = {
    2: {"dead": [0.04362818458, 0.09909257313, 0.2820502929],
        "transplanted": [0.02130872561, 0.05293667649, 0.08130078712]},
    25: {"dead": [0.007509216916, 0.01460643558, 0.03186492338],
         "transplanted": [0.002162079818, 0.004385546932, 0.01360002102]},
    93: {"dead": [0.2551250631, 0.4937132962, 0.683858039],
         "transplanted": [0.07937876013, 0.1929163849, 0.2891525424]},
}
JM_PARAMS = {
    "a": 0.4898456732, "b": 0.1899330117, "sd_a": 1.000057431,
    "sd_b": 0.1832471519, "corr_a_b": 0.4398416323,
    "sd_noise": 0.3470272883, "dead: marker_effect": 1.239490528,
    "transplanted: marker_effect": 1.237015873,
}
JM_SE = {
    "a": 0.0581566, "b": 0.013465, "dead: marker_effect": 0.0940147,
    "transplanted: marker_effect": 0.202409,
}
# fmt: on


@pytest.fixture(scope="module")
def pbc():
    data = load_pbc2()
    data["y"] = np.log(data["serBilir"])
    return data


@pytest.fixture(scope="module")
def model(pbc):
    items = []
    for pid, rows in pbc.groupby("id"):
        status = rows["status"].iloc[0]
        years = float(rows["years"].iloc[0])
        outcome = (
            {"right_censored": years}
            if status == "alive"
            else {"observed": years}
        )
        items.append(
            ItemLifetime(
                int(pid),
                **outcome,
                event_type=None if status == "alive" else status,
                markers=dict(zip(rows["year"], rows["y"])),
            )
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WeibullJointPH.fit(SurpyvalData.from_items(items))


def _cifs(model, pbc):
    out = {}
    for pid, given in CASES:
        rows = pbc[(pbc["id"] == pid) & (pbc["year"] <= given)]
        p = model.predict(
            markers=dict(zip(rows["year"], rows["y"])), given=given
        )
        x = given + np.array([1.0, 2.0, 4.0])
        out[pid] = {mode: p.cif(x, mode) for mode in model.causes}
    return out


def test_the_incidence_is_its_definition(model, pbc):
    assert model.maximum == "not proven"
    assert model.params == pytest.approx(SURPYVAL_PARAMS, rel=1e-6)
    for pid, by_mode in _cifs(model, pbc).items():
        for mode, values in by_mode.items():
            assert values == pytest.approx(R_SURPYVAL[pid][mode], abs=1e-6)


def test_the_fit_agrees_with_jm(model):
    estimates = dict(zip(model.parameter_names, model.params))
    se = dict(zip(model.parameter_names, model.standard_errors()))
    for name, value in JM_PARAMS.items():
        gap = (estimates[name] - value) / se[name]
        assert abs(gap) < 0.15, (name, gap)
    for name, r_se in JM_SE.items():
        assert se[name] == pytest.approx(r_se, rel=0.06), name


def test_the_incidences_against_jm(model, pbc):
    ours = _cifs(model, pbc)
    for pid, by_mode in ours.items():
        total = sum(by_mode.values())
        assert total == pytest.approx(
            sum(map(np.array, R_JM[pid].values())), abs=0.03
        )
        if pid == 93:
            # this patient's split between the modes follows the shape of
            # each mode's baseline, where the models differ by definition
            # (see the module's docstring); only the total is compared
            continue
        for mode, values in by_mode.items():
            gap = np.max(np.abs(values - np.array(R_JM[pid][mode])))
            assert gap < 0.03, (pid, mode, gap)
