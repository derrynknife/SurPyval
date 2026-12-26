Multivariate Modelling with SurPyval
====================================

The ``surpyval.multivariate`` module models several *correlated* event-time
series jointly. The dependence between the series is specified with a
**copula** while the marginal behaviour of each series is any existing SurPyval
distribution — so the margins and the dependence are chosen independently. For
the concepts (Sklar's theorem, the copula families and their tail behaviour,
and the estimation strategies) see the :doc:`Multivariate Analysis` page; this
page is the how-to. The full API is on the :doc:`surpyval.multivariate`
reference page.

SurPyval provides the ``Independence``, ``Clayton``, ``Gumbel``, ``Frank``,
``Gaussian``, ``Joe``, ``AMH`` (Ali-Mikhail-Haq) and ``StudentT`` copulas. Each
is a ready-made object (like ``surpyval.Weibull``)
with two ways to create a model: ``fit`` to data, or ``from_params`` for a
known parameter. Both return a
:class:`~surpyval.multivariate.parametric.copula.copula_model.CopulaModel`.
Most of this page is about two series; ``More than two lifetimes`` below is
about three or more.

.. note::

    ``surpyval.multivariate.Gumbel`` is the Gumbel *copula*; the univariate
    Gumbel distribution is ``surpyval.Gumbel``. Import the copulas from
    ``surpyval.multivariate`` to keep the two apart.

Fitting a copula
----------------

The copulas live in their own package (like ``surpyval.recurrent``) and are
not imported into the top-level namespace. Here we simulate correlated
lifetimes from a known Clayton copula (see the last section) and check the fit
recovers it:

.. jupyter-execute::

    import numpy as np
    import surpyval as surv
    from matplotlib import pyplot as plt
    from surpyval.multivariate import Clayton

    truth = Clayton.from_params(
        2.0,
        margins=[surv.Weibull.from_params([10.0, 2.0]),
                 surv.LogNormal.from_params([2.5, 0.5])],
    )
    data = truth.random(3000, random_state=1)
    x1, x2 = data[:, 0], data[:, 1]

    # margins are SurPyval distributions, fitted along with the copula
    model = Clayton.fit(
        [x1, x2],
        margins=[surv.Weibull, surv.LogNormal],
        how="IFM",
    )
    print("theta       :", model.params)
    print("Kendall's tau:", round(model.kendall_tau(), 3))
    model.margins         # the two fitted univariate models

The true parameter is :math:`\theta = 2` (Kendall's :math:`\tau = 0.5`), and
the margins come back close to Weibull(10, 2) and LogNormal(2.5, 0.5). The
model's ``repr`` summarises it:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _truth = [2.0, 10.0, 2.0, 2.5, 0.5]

    def _rel_err(m):
        est = np.r_[m.params, m.margins[0].params, m.margins[1].params]
        return np.abs(est / _truth - 1)


    assert np.all(_rel_err(model) < 0.05), _rel_err(model)

.. jupyter-execute::

    print(model)

Laying out the data
~~~~~~~~~~~~~~~~~~~

A joint observation is a *row*: the two lifetimes of one shaft's bearings, one
patient's two complications. ``x`` can be given in either of two layouts:

- a **list (or tuple) of columns**, one array per series: ``[x1, x2]``, as
  above;
- a **2-D numpy array** of shape ``(N, 2)``, one row per joint observation.

``c`` (censoring) and ``xl``/``xr`` (interval bounds) follow the same two
layouts, ``n`` is one count per row (shape ``(N,)``), and ``t`` holds a
truncation window per row *and* series (shape ``(N, 2, 2)``). Internally the
inputs are normalised by
:class:`~surpyval.multivariate.parametric.data.MultivariateSurpyvalData`,
which you can also build directly to check your shapes:

.. jupyter-execute::

    from surpyval.multivariate import MultivariateSurpyvalData

    md = MultivariateSurpyvalData([x1, x2])        # list of columns
    print(md.N, "rows x", md.D, "series; x:", md.x.shape, "c:", md.c.shape,
          "t:", md.t.shape)
    same = MultivariateSurpyvalData(data)          # (N, 2) array
    print(np.array_equal(md.x, same.x))

.. warning::

    A *list* is always read as a list of columns. A list of rows such as
    ``[[3.1, 5.0], [4.2, 6.3], [2.2, 7.7]]`` would be read as three series of
    two observations each, one series per inner list. Convert rows to a numpy
    array first: ``np.asarray(rows)``.

Two shortcuts save typing. A single row of two codes, such as ``c=[0, 1]``,
applies to every row (here: series 1 always observed, series 2 always right
censored). And rows that repeat can be given once with a count in ``n``. The
fit is the same as with the rows written out, because each row's
log-likelihood is simply multiplied by its count. ``dimension(d)`` returns one
series' arrays ``(x, c, xl, xr, tl, tr)``:

.. jupyter-execute::

    shared = MultivariateSurpyvalData(data[:4], c=[0, 1])
    print(shared.c)
    print(shared.dimension(1)[:2])          # series 2: values and codes

    rows = np.ceil(data[:200])              # rounding up creates repeats
    uniq, counts = np.unique(rows, axis=0, return_counts=True)
    by_count = Clayton.fit(uniq, n=counts, margins=[surv.Weibull, surv.LogNormal])
    by_row = Clayton.fit(rows, margins=[surv.Weibull, surv.LogNormal])
    print("%d distinct rows; theta %.3f (counts) vs %.3f (rows)" % (
        len(uniq), by_count.params[0], by_row.params[0]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    # the same fit, to the optimiser's tolerance
    assert abs(by_count.params[0] - by_row.params[0]) < 1e-3
    assert np.isclose(by_count.log_likelihood, by_row.log_likelihood)

Two or more axes, and what they mean
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``MultivariateSurpyvalData`` is the data of any model with more than one
value per row. It is the ``x``, ``c``, ``n``, ``t`` of a
:class:`~surpyval.utils.surpyval_data.SurpyvalData` with an extra axis of
``D`` columns, for any ``D`` of 2 or more: ``x``, ``xl``, ``xr`` and ``c``
are ``N`` by ``D``, ``t`` is ``N`` by ``D`` by 2 and ``n`` is one count per
row. Data with one value per row is a ``SurpyvalData``, and is refused here.

The data does not say what its columns are; the **model** does. A copula
reads them as correlated series (the two bearings of a shaft). Each
fitter says how many axes it takes in ``n_axes`` and refuses data with any
other number: the AMH copula takes two series and refuses three plainly,
rather than fit two of them. The Gaussian and Student-t copulas take two or
more, and the Clayton, Frank, Gumbel and Joe two to ten (see "More than two
lifetimes" below).

One life read on two clocks is not multivariate data. A part that wears
on a main clock (hours) and a subordinate one (starts, landings) has one
event, on the main clock, with the second clock read at the same moments:
univariate data, with the second clock as ``x2`` or a ``SecondaryClock``
(:doc:`Equivalent Time Scales`).

The axes can be named. The names are used only in messages (a value that
is not valid names its axis) and in the results of a model fitted to the
data; nothing is computed from them. ``dimension`` takes a position or a
name, and the data saves and loads with ``to_json`` / ``from_json`` (or
``to_dict`` / ``from_dict``, and ``surpyval.from_json``), names included:

.. jupyter-execute::

    three = MultivariateSurpyvalData(
        [[1200.0, 800.0, 2300.0], [40.0, 12.0, 95.0], [310.0, 150.0, 640.0]],
        c=[0, 1, 0],
        names=("hours", "landings", "cycles"),
    )
    print(three)
    print(three.dimension("landings")[0])
    again = MultivariateSurpyvalData.from_json(three.to_json())
    print(again.names, np.array_equal(again.x, three.x))

    try:
        Clayton.fit(three, margins=[surv.Weibull] * 3)
    except ValueError as error:
        print(error)

Interval-censored entries need their bounds: a ``c`` of ``2`` without ``xl``
and ``xr`` raises a ``ValueError``, as does any array of the wrong shape.

IFM and MLE
~~~~~~~~~~~

Two estimation strategies are available via ``how``:

* ``"IFM"`` (*Inference Functions for Margins*, the default) fits each margin
  independently and then fits the single copula parameter holding the margins
  fixed. Fast, and correct unless the truncation or censoring of one series
  depends on the other.
* ``"MLE"`` jointly optimises the copula parameter together with all margin
  parameters, starting from the IFM solution.

(The ``Independence`` copula has no parameter, so its ``fit`` only fits the
margins, whichever ``how`` is given.)

On well-behaved data the two agree closely; MLE takes longer because it
searches over every parameter at once:

.. jupyter-execute::

    import time

    small = data[:800]
    for how in ["IFM", "MLE"]:
        start = time.perf_counter()
        fit = Clayton.fit(small, margins=[surv.Weibull, surv.LogNormal], how=how)
        print("%s: theta = %.3f, Weibull = %s, LogNormal = %s  (%.2f s)" % (
            how, fit.params[0], np.round(fit.margins[0].params, 3),
            np.round(fit.margins[1].params, 3), time.perf_counter() - start))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    # IFM and MLE "agree closely" (`fit` is the MLE fit from the loop)
    _ifm = Clayton.fit(small, margins=[surv.Weibull, surv.LogNormal])
    assert abs(_ifm.params[0] - fit.params[0]) < 0.02
    for _a, _b in zip(_ifm.margins, fit.margins):
        assert np.allclose(_a.params, _b.params, atol=0.01)

The IFM first stage fits each margin with everything that belongs to it: its
values and censoring codes, the row counts ``n`` and that series' own
truncation window. What it cannot see is how truncation or censoring of *one*
series changes what is seen of the *other*; for that, use ``"MLE"`` (see
`Truncated observation`_ and `Censoring that depends on the other series`_
below). The fitted model records how it was obtained in ``method``
(``"IFM"``, ``"MLE"``, or ``"given"`` for ``from_params``) and keeps the
normalised data in ``data`` (``None`` for ``from_params``); ``params`` holds the copula parameter and
``margins`` the two margin models.

Margins can also be passed **already fitted**. With ``how="IFM"`` they are
used as they are and only the copula parameter is estimated. This is useful
when a margin has been fitted with options the copula fit does not pass on,
or reused from an earlier analysis. (With ``how="MLE"`` a fitted margin
supplies the starting values and is re-estimated jointly with the copula
with the same configuration: an offset, limited-failure or zero-inflated
option is kept, and so are its ``fixed`` parameters. A non-parametric
margin, which has no parameters to re-estimate, needs IFM.)

A margin can also be **non-parametric**: pass ``surpyval.KaplanMeier`` (or a
fitted non-parametric model) to estimate the dependence without assuming any
margin's shape. This is the semi-parametric estimator described in
:doc:`Multivariate Analysis`; its likelihood compares copula families that
share the same margins, not margin choices:

.. jupyter-execute::

    semi = Clayton.fit(data, margins=[surv.KaplanMeier, surv.KaplanMeier])
    print("theta, Kaplan-Meier margins:", semi.params.round(3))

.. jupyter-execute::

    m1 = surv.Weibull.fit(x1)
    m2 = surv.LogNormal.fit(x2)
    prefit = Clayton.fit([x1, x2], margins=[m1, m2])
    print(prefit.params, prefit.margins[0] is m1)

Choosing a copula family
~~~~~~~~~~~~~~~~~~~~~~~~

A fitted model reports the maximised joint log-likelihood of its data as
``log_likelihood`` (``neg_ll()`` is its negative), and the information
criteria ``aic()`` and ``bic()``. The likelihood is the full joint one the fit
maximised, with every row's censoring, truncation and count, so it serves for
censored data too (with complete data it is the sum of the log joint density
``pdf`` over the rows). ``k``, the number of estimated parameters, counts the
copula parameter and the margin parameters the fit estimated, so every model
below has ``k = 5`` except the Independence copula (``k = 4``); AIC charges the
extra parameter:

.. jupyter-execute::

    from surpyval.multivariate import Independence, Gumbel, Frank, Gaussian

    fits = {}
    for fam in [Independence, Clayton, Gumbel, Frank, Gaussian]:
        fits[fam.name] = fam.fit(data, margins=[surv.Weibull, surv.LogNormal])

    for name, m in fits.items():
        print("%-12s params=%-22s tau=%.3f  tails=%s  loglik=%.1f  AIC=%.1f" % (
            name, np.round(m.params, 3), m.kendall_tau(),
            np.round(m.tail_dependence(), 3), m.log_likelihood, m.aic()))

The Clayton copula, which generated the data, has the highest likelihood (and
lowest AIC) by a wide margin, even though Gaussian and Frank reach a similar Kendall's tau: the
data carry strong *lower-tail* dependence (joint early failures) that only
Clayton can express. A picture tells the same story. Transforming each series
to ranks in :math:`(0, 1)` (pseudo-observations) removes the margins and shows
the copula itself; compare the data with samples from two fitted families:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert [m.k for m in fits.values()] == [4, 5, 5, 5, 5]
    _ll = {k: m.log_likelihood for k, m in fits.items()}
    _runner_up = max(v for k, v in _ll.items() if k != "Clayton")
    assert _ll["Clayton"] - _runner_up > 100, _ll
    _tau = fits["Clayton"].kendall_tau()
    for _k in ["Gaussian", "Frank"]:
        assert abs(fits[_k].kendall_tau() - _tau) < 0.03

.. jupyter-execute::

    from scipy.stats import rankdata

    def pseudo_obs(xy):
        return np.column_stack([rankdata(col) / (len(col) + 1) for col in xy.T])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    panels = [("data", data),
              ("Clayton fit", fits["Clayton"].random(3000, random_state=2)),
              ("Gaussian fit", fits["Gaussian"].random(3000, random_state=2))]
    for ax, (title, xy) in zip(axes, panels):
        u = pseudo_obs(xy)
        ax.scatter(u[:, 0], u[:, 1], s=2, alpha=0.4)
        ax.set_title(title)
        ax.set_xlabel("rank of series 1")
    axes[0].set_ylabel("rank of series 2")

The tight cluster in the bottom-left corner of the data (both series failing
early) is reproduced by Clayton and missing from the Gaussian copula.

.. warning::

    Clayton (:math:`\theta > 0`) and Gumbel (:math:`\theta \geq 1`) can only
    express positive dependence. If the empirical Kendall's tau of your data is
    negative, use Frank or Gaussian: a Clayton or Gumbel fit is pushed to its
    independence boundary (:math:`\theta \to 0` or :math:`1`), where it *is*
    the independence copula, with the same likelihood.

Here is that failure on purpose, with data simulated from a Frank copula with
:math:`\theta = -5` (Kendall's :math:`\tau \approx -0.46`):

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(Frank.kendall_tau(-5.0), 2) == -0.46

.. jupyter-execute::
    :stderr:

    from scipy.stats import kendalltau

    neg = Frank.from_params(-5.0, margins=truth.margins).random(1000, random_state=4)
    print("empirical tau: %.3f" % kendalltau(neg[:, 0], neg[:, 1]).statistic)
    for fam in [Independence, Clayton, Gumbel, Frank, Gaussian]:
        m = fam.fit(neg, margins=[surv.Weibull, surv.LogNormal])
        print("%-12s params=%-24s loglik=%.1f" % (
            fam.name, np.round(m.params, 3), m.log_likelihood))

Clayton and Gumbel collapse onto independence, with exactly its
log-likelihood, and each fit warns that it ended on the family's
independence bound, naming the families that can take the data's
dependence; Frank recovers :math:`\theta` and fits far better, with the
Gaussian copula second.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    import warnings
    with warnings.catch_warnings(record=True) as _w:
        warnings.simplefilter("always")
        _neg = {fam.name: fam.fit(neg, margins=[surv.Weibull, surv.LogNormal])
                for fam in [Independence, Clayton, Gumbel, Frank, Gaussian]}
    _bound = [str(w.message) for w in _w if "independence copula" in str(w.message)]
    assert len(_bound) == 2, [str(w.message)[:60] for w in _w]
    assert _bound[0].startswith("The Clayton copula fit ended")
    assert _bound[1].startswith("The Gumbel copula fit ended")
    _ll = {k: m.log_likelihood for k, m in _neg.items()}
    assert np.isclose(_ll["Clayton"], _ll["Independence"])
    assert np.isclose(_ll["Gumbel"], _ll["Independence"])
    assert sorted(_ll, key=_ll.get)[-2:] == ["Gaussian", "Frank"], _ll
    assert abs(_neg["Frank"].params[0] + 5) < 0.25

The other limit is perfect dependence. Where every row observed in both series
has the same probability in each (one lifetime is an increasing function of
the other, and the margins map one onto the other: the comonotone copula), no
Clayton, Gumbel, Frank or Gaussian copula with a finite parameter matches
them; the families reach that copula only as their parameter runs off to its
limit. The likelihood then keeps increasing, and the parameter the search
returns means nothing. The fit says so with a ``UserWarning``, or refuses the
data where the probabilities are equal to the last digit, as with
``KaplanMeier`` margins (and Frank and
Gaussian do the same for perfectly discordant data):

.. jupyter-execute::

    import warnings

    same = np.column_stack([data[:, 0], data[:, 0] / 2])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = Clayton.fit(same, margins=[surv.Weibull, surv.Weibull])
    print(caught[0].message)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert len(caught) == 1
    assert str(caught[0].message).startswith("No finite maximum")

Rows in one order are not enough for that: any two are, in that order or in the
other, and a few of them among censored rows say little. The likelihood then
has a maximum like any other. Where *all* the data could lie on one curve and
the margins were fitted to them, the fit has a maximum too, but one that may
say only how nearly those margins follow the curve, and a warning says that.

Joint extremes in both tails: the Student-t copula
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Gaussian copula has no tail dependence: however strong its correlation,
the very earliest failures (and the very longest lives) of the two series
become independent. The Student-t copula keeps the Gaussian's elliptical
shape and its Kendall's tau, :math:`2 \arcsin(\rho) / \pi`, but adds a
second parameter, the degrees of freedom :math:`\nu`, and with it the same
tail dependence in both tails, the stronger the smaller :math:`\nu`. Here the
data come from a t copula with :math:`\rho = 0.7` and :math:`\nu = 3`, with
a third of each series right censored:

.. jupyter-execute::

    from surpyval.multivariate import StudentT

    t_truth = StudentT.from_params([0.7, 3.0], margins=truth.margins)
    t_data = t_truth.random(1500, random_state=5)
    stop = np.column_stack([np.full(1500, 13.0), np.full(1500, 16.0)])
    t_c = (t_data > stop).astype(int)
    t_x = np.minimum(t_data, stop)

    t_fit = StudentT.fit(t_x, c=t_c, margins=[surv.Weibull, surv.LogNormal])
    g_fit = Gaussian.fit(t_x, c=t_c, margins=[surv.Weibull, surv.LogNormal])
    for m in (t_fit, g_fit):
        print("%-9s params=%-18s tails=%s  AIC=%.1f" % (
            m.copula.name, np.round(m.params, 3),
            np.round(m.tail_dependence(), 3), m.aic()))

Both find the same correlation, but only the t copula sees the joint
extremes, and its AIC is lower despite the extra parameter. Rows censored in
both series need the t copula's CDF, the bivariate t distribution function,
which SurPyval evaluates by numerical integration to about
:math:`10^{-11}` (scipy's ``multivariate_t.cdf`` is a randomised Monte Carlo
integration, too noisy for an optimiser).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(t_fit.params[0] - 0.7) < 0.05, t_fit.params
    assert 2 < t_fit.params[1] < 5, t_fit.params
    assert abs(g_fit.params[0] - t_fit.params[0]) < 0.05
    assert t_fit.aic() < g_fit.aic() - 10

Fitted to data with *no* tail dependence, the t copula's likelihood keeps
rising as :math:`\nu` grows towards the Gaussian copula, its limit, and has
no maximum; the fit says so and recommends the Gaussian copula:

.. jupyter-execute::

    gauss_data = Gaussian.from_params(0.6, margins=truth.margins).random(
        300, random_state=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        StudentT.fit(gauss_data, margins=[surv.Weibull, surv.LogNormal])
    print(caught[0].message)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert len(caught) == 1
    assert "fit the Gaussian copula instead" in str(caught[0].message)

Two more one-parameter families complete the set. The **Joe** copula links
the long lives, as the Gumbel does, but more strongly for the same Kendall's
tau. The **AMH** (Ali-Mikhail-Haq) copula is a cheap closed form for *weak*
dependence of either sign: its Kendall's tau lies between -0.18 and 1/3, and
fitted to data more dependent than that it stops at its bound
:math:`\theta = \pm 1`:

.. jupyter-execute::

    from surpyval.multivariate import AMH, Joe

    joe = Joe.fit(data, margins=[surv.Weibull, surv.LogNormal])
    amh = AMH.fit(data, margins=[surv.Weibull, surv.LogNormal])
    print("Joe: theta=%.3f, tau=%.3f, AIC=%.1f" % (
        joe.params[0], joe.kendall_tau(), joe.aic()))
    print("AMH: theta=%.3f, tau=%.3f, AIC=%.1f" % (
        amh.params[0], amh.kendall_tau(), amh.aic()))

On the Clayton data, whose dependence is in the lower tail, the Joe copula
(all upper tail) settles on a weak dependence, and the AMH copula stops at
its bound, :math:`\tau = 1/3` for data with :math:`\tau = 0.5`; both are far
behind the Clayton copula's AIC of 34160 (the AMH by 490, the Joe by 1930).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert amh.params[0] == 1.0, amh.params
    assert min(joe.aic(), amh.aic()) > fits["Clayton"].aic() + 400

More than two lifetimes
~~~~~~~~~~~~~~~~~~~~~~~

A system of three or more components whose lives depend on each other
needs a copula of that many series. ``Gaussian.fit`` and ``StudentT.fit``
take data with any number of axes ``D`` of two or more. With more than two,
the copula is that of a multivariate normal (or t) vector with a
**correlation matrix**: one correlation per pair of series, named
``rho_i_j`` for series ``i < j``.

.. jupyter-execute::

    pump = surv.Weibull.from_params([900.0, 1.8])
    motor = surv.Weibull.from_params([1500.0, 2.5])
    seal = surv.LogNormal.from_params([6.5, 0.6])
    truth3 = Gaussian.from_params([0.6, 0.3, 0.5], margins=[pump, motor, seal])
    lives = truth3.random(400, random_state=7)

    # The test ends at 1200 hours: whatever still runs is right censored.
    c3 = (lives > 1200.0).astype(int)
    x3 = np.minimum(lives, 1200.0)
    three = [surv.Weibull, surv.Weibull, surv.LogNormal]
    fit3 = Gaussian.fit(x3, c=c3, margins=three)
    print(fit3.parameter_names)
    print(np.round(fit3.correlation, 3))
    print("standard errors:", np.round(fit3.standard_errors(), 3))
    print("95% bound on rho_0_1:", np.round(fit3.param_cb("rho_0_1"), 3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert fit3.parameter_names == ["rho_0_1", "rho_0_2", "rho_1_2"]
    assert np.all(np.abs(fit3.params - [0.6, 0.3, 0.5]) < 3 * fit3.standard_errors())
    assert int((c3.sum(axis=1) == 3).sum()) == 15

Each series of a row has its own censoring code, as for two series: here 15
units outlasted the test in all three components, and others in one or two.
The model's points have a value per series. The chance that all three
components survive a 500 hour mission, with its confidence bound, against
what independent components would give:

.. jupyter-execute::

    mission = [500.0, 500.0, 500.0]
    print("all three survive: %.4f" % fit3.sf(mission))
    print("95%% bound: %s" % np.round(fit3.cb(mission), 4))
    print("if independent: %.4f" % np.prod([m.sf(500.0) for m in fit3.margins]))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(float(fit3.sf(mission)) - 0.4866) < 5e-4
    assert abs(np.prod([m.sf(500.0) for m in fit3.margins]) - 0.4129) < 5e-4

``conditional_cdf(x, of, given)`` is the distribution of one series given
the values of others (all the others, unless ``given`` names some): the
chance that the pump has failed by 400 hours when the motor and the seal
both failed at 800, and when only the motor is known to have:

.. jupyter-execute::

    print("%.4f" % fit3.conditional_cdf([400.0, 800.0, 800.0], of=0))
    print("%.4f" % fit3.conditional_cdf([400.0, 800.0, 800.0], of=0, given=[1]))

``kendall_tau()``, ``spearman_rho()`` and ``tail_dependence()`` are matrices
with an entry per pair. ``structure="exchangeable"`` fits one ``rho`` shared
by every pair (identical components in one environment), which the AIC
compares with the unstructured matrix:

.. jupyter-execute::

    same = Gaussian.fit(x3, c=c3, margins=three, structure="exchangeable")
    print("rho = %.3f; AIC %.1f against %.1f" % (
        same.params[0], same.aic(), fit3.aic()))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert same.aic() > fit3.aic() + 10

What a fit of more than two series takes:

- **Censoring.** Right, left and interval censoring per series, in any
  number of the series of a row (up to 15 for the Gaussian copula, 14 for
  the Student-t). A row's likelihood is the density of its observed values
  times the probability, given them, that the censored ones lie in their
  ranges: a closed form for one or two censored series, a deterministic
  numerical integral for three (within :math:`10^{-9}` of R's
  ``mvtnorm``, or of the reference's own error where that is larger, also
  for nearly singular correlation matrices), and
  for four or more Genz's method of conditioning one series at a time,
  integrated on a fixed lattice of 65,521 points. That rule is the same
  on every call, so the likelihood is a smooth function of the
  correlations that a search and its Hessian can use, and it is accurate
  to about :math:`3 \times 10^{-6}` (checked against R's ``mvtnorm`` and
  exact one-factor integrals).
- **Truncation.** Each series of a row may have its own truncation window
  (``t``; late entry is left truncation). A truncated row's likelihood is
  divided by the copula's mass over its window: the probability, under
  the copula, that the series truncated in that row lie in their windows
  (the others are free, so the mass is that of the truncated series
  alone), from the same rules as the censored series (closed forms for
  one or two, the lattice rule for four or more).
- **Bounds.** Standard errors, ``param_cb`` (Wald, on Fisher's z scale for a
  correlation) and ``cb`` on the joint survival and CDF, as for two series.
- **Joint probabilities** of four or more series (up to 15, 14 for the
  Student-t) use the same lattice rule, to about :math:`3 \times
  10^{-6}`.

One parameter for every pair: Clayton, Gumbel, Frank and Joe
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Components that share an environment, or the members of a matched set, often
have the same dependence between any two of them, and it is often stronger
among early failures or among late ones, which a Gaussian copula cannot say.
Given three to ten series the ``Clayton``, ``Gumbel``, ``Frank`` and ``Joe``
fitters fit their exchangeable copula,

.. math::
    C(u_1, \dots, u_D) = \psi\left(\psi^{-1}(u_1) + \dots +
    \psi^{-1}(u_D)\right), \qquad u_j = F_j(x_j),

with :math:`\psi` the bivariate family's generator and one ``theta``. Any two
of the series have the bivariate copula with that ``theta``, so
``kendall_tau()`` has the same value for every pair, and
``kendall_tau_cb`` bounds it. The three components above, fitted with each:

.. jupyter-execute::

    from surpyval.multivariate import Clayton, Frank, Gumbel, Joe

    shared = Clayton.from_params([1.5], [pump, motor, seal])
    lives = shared.random(400, random_state=7)
    c4 = (lives > 1200.0).astype(int)
    x4 = np.minimum(lives, 1200.0)
    for family in (Clayton, Frank, Gumbel, Joe):
        fit4 = family.fit(x4, c=c4, margins=three)
        print("%-8s theta = %.2f, tau = %.2f, AIC %.1f" % (
            family.name, fit4.params[0], fit4.kendall_tau()[0, 1], fit4.aic()))
    clayton3 = Clayton.fit(x4, c=c4, margins=three)
    print("95% bound on tau:", np.round(clayton3.kendall_tau_cb(), 3))
    print("all three survive 500 h: %.4f" % clayton3.sf(mission))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(clayton3.params[0] - 1.5) < 3 * clayton3.standard_errors()[0]
    assert clayton3.aic() < Frank.fit(x4, c=c4, margins=three).aic()

- **Censoring and truncation** of any kind, in any number of the series, are
  closed forms: a generator's derivatives (one for each observed series) at
  sums of :math:`\psi^{-1}(u_j)`, summed over the subsets of the right- and
  interval-censored series. The derivatives come from recurrences of positive
  terms and the sums, where they would cancel, from a series of positive
  terms, so a log-likelihood is within about :math:`10^{-6}` (and usually
  :math:`10^{-12}`) of high-precision arithmetic from near independence to a
  Kendall's tau of 0.98, up to ten series.
- **Range.** ``theta`` is above 0 for the Clayton and the Frank and at least 1
  for the Gumbel and Joe: positive dependence only. For negatively dependent
  series use the Gaussian copula.
- The tails are the bivariate families': lower for the Clayton, upper for the
  Gumbel and Joe, neither for the Frank. A rotation is of two series only, and
  is refused for more; a vine joins rotated pairs. The AMH takes two series.
- The dependence cannot differ between pairs: compare the AIC with the
  unstructured Gaussian's, or with a vine's.

Vines: a family per pair
~~~~~~~~~~~~~~~~~~~~~~~~

A Gaussian or Student-t copula gives every pair of series the same kind of
dependence. A **vine** (a pair-copula construction) builds the copula of
``D`` series from ``D (D - 1) / 2`` bivariate copulas arranged in trees:
the first tree joins pairs of series, and each later tree joins two series
given the ones between them. So one pair can fail together early (a
Clayton copula's lower tail) and another late (a Gumbel's upper tail).
``Vine.fit`` chooses the order of the series (by default the path with the
strongest Kendall's taus between neighbours, ``structure="d"``; or a C-vine
of root series, ``structure="c"``) and each pair-copula's family by AIC
among the built-in families and rotations, then fits all the parameters by
maximum likelihood:

.. jupyter-execute::

    from surpyval.multivariate import Vine

    drawn = Vine.from_params(
        [3.0, 2.0, 2.0],
        [pump, motor, seal],
        families=[[Clayton, Gumbel], [Frank]],
    )
    complete = drawn.random(1000, random_state=11)
    vine = Vine.fit(complete, margins=three)
    print(vine.copula)
    for edge in vine.edges:
        print(edge["pair"], "given", edge["given"], edge["family"],
              edge["rotation"], np.round(edge["params"], 2))
    gauss = Gaussian.fit(complete, margins=three)
    print("AIC: vine %.1f, Gaussian %.1f" % (vine.aic(), gauss.aic()))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert vine.copula.order in ([0, 1, 2], [2, 1, 0])
    assert vine.edges[1]["family"] == "Gumbel"
    assert vine.aic() < gauss.aic() - 100

The first pair's Clayton draws are best fitted by the survival (180 degree)
Joe copula, which has the same lower-tail dependence; ``families=`` fixes
the pair-copulas instead (one family for every pair, or a list per tree),
``candidates=`` narrows the choice, and ``truncate=k`` keeps the first
``k`` trees and makes the rest independence copulas.

A vine's density, draws (``random``), ``aic``, standard errors and
``param_cb`` are as for any copula model. Rows may be censored (right,
left or interval) in any of the series:

.. jupyter-execute::

    limit = np.array([pump.qf(0.7), np.inf, seal.qf(0.7)])
    c_vine = (complete > limit).astype(int)   # pump and seal censored
    censored_vine = Vine.fit(
        np.minimum(complete, limit), c=c_vine, margins=three
    )
    print(censored_vine.copula, "ends", censored_vine.copula.ends)
    print(np.round(censored_vine.params, 2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert set(censored_vine.copula.ends) == {0, 2}
    assert censored_vine.edges[1]["family"] == "Gumbel"

A censored row's likelihood is the vine's density integrated over the
row's censored series, each over its range. The integral is in closed
form when the censored series are the *ends* of the vine: a D-vine's
first and last series, a C-vine's last two. Given the series between
them, those two are joined by the last tree's pair-copula alone, so a
censored end's earlier pair-copulas integrate out and the last one gives
the chance that the end lies in its range (through the h-functions, as
for a bivariate copula). So the fit puts the censored series at the ends
of its order where it chooses the order, as above.

A censored series anywhere else in the order is integrated numerically,
one dimension of quadrature for each such series in the row. Here the
motor, the middle of the order, is censored as well:

.. jupyter-execute::

    limit = np.array([pump.qf(0.7), motor.qf(0.8), seal.qf(0.7)])
    c_all = (complete > limit).astype(int)
    all_censored = Vine.fit(
        np.minimum(complete, limit),
        c=c_all,
        margins=three,
        order=[0, 1, 2],
        families=[[Clayton, Gumbel], [Frank]],
    )
    print(c_all.sum(axis=0), "censored values of", len(c_all), "rows")
    print(np.round(all_censored.params, 2))
    print(np.round(all_censored.standard_errors(), 2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert c_all[:, 1].sum() > 20
    assert np.all(np.isfinite(all_censored.standard_errors()))

The quadrature is on the series' normal score: Gauss-Kronrod rules on
panels placed at quantiles of the series' conditional distributions
given the series the row does observe (so that they are narrow where the
density's mass is), each panel halved until its two embedded rules
agree, over the whole censoring range (to 0 or 1 where a value is left-
or right-censored). Every value the likelihood carries through the
pair-copulas is a normal score too, and each built-in family is
evaluated on that scale, so a value or a conditional probability far in
a tail keeps its accuracy (on the probability scale ``1 - 1e-20`` is
1). Measured in a row's log-likelihood: Gaussian vines against the exact
Gaussian copula, censored at an end, away from the ends or both, with
the chance of the censored range from ``1e-3`` down to ``1e-12`` and
correlations to 0.95, within ``1.1e-12``; vines of the other families
against ``scipy.integrate``, within ``3.4e-13`` (three-series vines of
every built-in family and rotation, Kendall's tau to 0.95). The accuracy
stated is the quadrature's tolerance, ``1e-8`` of a row's integral.
Where a row's peak is narrower than the panels, or lies outside them (two
censored series next to a nearly degenerate pair-copula make a ridge
``sqrt(1 - rho^2)`` wide; a row far in a tail has its mass far out, or
in a thin layer at the end of its range), the first pass of the
quadrature shows it, and the row is integrated again with panels about
its peak: Gaussian vines with a partial correlation within ``1e-3`` to
``1e-9`` of 1 (Kendall's tau 0.97 to 0.99997) next to two censored
series are within ``2e-8`` of the exact on ordinary rows, and within
``1e-6`` on rows whose log-likelihood is below -100; with two or three
partial correlations that near 1 at once no accuracy is claimed (a row's
log-likelihood was seen off by about 1). Clayton vines that
are a multivariate Clayton copula are within ``1e-9`` of it to a
Kendall's tau of 0.9999. For any other vine next to a
nearly degenerate pair-copula there is no exact reference, only the
agreement of the two orders of nesting, which bounds neither: within
``4e-8`` to a Kendall's tau of 0.995, up to 0.2 apart at 0.999. Beyond
0.995, rows with two censored series away from the ends may be off by
more than the stated accuracy, and ``Vine.fit`` warns where the fitted vine has such a pair-copula and the
data such rows; putting those series at the ends of ``order`` puts
their integral in closed form.

What it costs: a row with one censored series away from the ends takes
a few hundred evaluations of the density where a row censored only at
the ends takes one, and a row with two takes tens of thousands (rows
with the same values, as under one censoring time, are computed once).
So keep the series that are censored most, or censored together, at the
ends: the default order does, and with more than two censored series it
takes as ends the pair that leaves the least to integrate.

The default order therefore depends on the censoring. For a vine of
Gaussian pair-copulas that does not matter (in any order it is the
Gaussian copula), but for other families a different order is a
different model: the same data censored differently, or not at all, can
be fitted to a different vine by default, and their fits are comparable
only with ``order`` given. Where more than two series are censored, some
pair-copula is not a Gaussian and the order chosen is not the one the
strength of dependence alone gives, ``Vine.fit`` warns, naming both
orders; pass ``order`` to fix it.

What a vine does not have:

- **More than two censored series away from the ends in one row, and
  truncation.** A row may be censored in both ends and two other series
  (four censored series). A row with three censored series away from the
  ends would be a quadrature of three dimensions, millions of evaluations
  of the density, and is refused: the message says to put two of the
  series censored together at the ends of ``order``, or to fit a Gaussian
  or Student-t copula, which takes rows with up to 15 (14) censored
  series. Truncation is refused.
- **The joint sf and CDF**, and so ``cb``: the vine has them only as
  integrals of its density. They refuse, saying to estimate them from
  draws (the proportion of ``model.random(n)`` in the region).
- **Conditional distributions** other than that of the last series of the
  order given all the others (``conditional_cdf``).
- **The dependence matrices** (``kendall_tau()`` and the others) have the
  pairs joined in the first tree; the other pairs are ``nan``, their
  dependence spread over several pair-copulas (``edges`` gives each
  pair-copula's own Kendall's tau).

Rotated copulas
~~~~~~~~~~~~~~~

The Clayton, Gumbel and Joe copulas each put their tail dependence in one
tail. The ``rotation`` option of ``fit`` and ``from_params`` turns them
round, in the convention of R's ``VineCopula``: ``rotation=180`` is the
*survival* copula, with the tail dependence moved to the other tail (a
Clayton that links the long lives, a Gumbel or Joe that links the early
failures), and ``rotation=90`` or ``270`` gives *negative* dependence with
the family's shape. The parameter keeps its usual range. Here a survival
Clayton copula is told apart from a Gumbel, which also has its tail
dependence in the upper tail:

.. jupyter-execute::

    upper = Clayton.from_params(2.0, margins=truth.margins, rotation=180)
    up_data = upper.random(2000, random_state=6)
    for fam, rotation in [(Clayton, 0), (Clayton, 180), (Gumbel, 0)]:
        m = fam.fit(up_data, margins=[surv.Weibull, surv.LogNormal],
                    rotation=rotation)
        print("%-34s theta=%.3f tails=%s AIC=%.1f" % (
            m.copula, m.params[0], np.round(m.tail_dependence(), 3), m.aic()))

The unrotated Clayton copula, all lower tail, fits these data worst; the
rotated one recovers :math:`\theta = 2` and beats the Gumbel. A rotated
model's ``repr`` and dictionary record the rotation, so ``from_dict``
rebuilds it. The Frank, Gaussian, Student-t and AMH copulas are not rotated:
the first three are their own 180-degree rotations (and a 90-degree one is
the same family with the opposite dependence), and the AMH's would be a
copula with the same weak range.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _up = {
        (f.name, r): f.fit(up_data, margins=[surv.Weibull, surv.LogNormal],
                           rotation=r)
        for f, r in [(Clayton, 0), (Clayton, 180), (Gumbel, 0)]
    }
    _aic = {k: m.aic() for k, m in _up.items()}
    assert min(_aic, key=_aic.get) == ("Clayton", 180), _aic
    assert max(_aic, key=_aic.get) == ("Clayton", 0), _aic
    assert abs(_up[("Clayton", 180)].params[0] - 2) < 0.2

Censoring and truncation
------------------------

The differentiator of the SurPyval copula implementation is that the joint
likelihood supports the **full** censoring and truncation matrix, per
dimension, using the same convention as the univariate models
(``c`` of ``0`` observed, ``1`` right, ``-1`` left, ``2`` interval; ``t`` for
a truncation window). Each series of a joint observation carries its own
censoring code — pass one censoring column per series. Here each series is
right-censored at its own fixed threshold (censoring that is unrelated to the
lifetimes, so the default IFM fit is appropriate), and the fit still recovers
the copula parameter:

.. jupyter-execute::

    thresholds = np.array([14.0, 16.0])
    c = (data > thresholds).astype(int)          # per-series right-censoring
    x_obs = np.minimum(data, thresholds)

    model_c = Clayton.fit(
        [x_obs[:, 0], x_obs[:, 1]],
        c=[c[:, 0], c[:, 1]],                    # one column per series
        margins=[surv.Weibull, surv.LogNormal],
        how="IFM",
    )
    print("censored fraction:", round(c.mean(), 2))
    print("theta (censored) :", model_c.params)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert abs(model_c.params[0] - 2) < 0.1, model_c.params

What does a censored row contribute to the likelihood? The
:doc:`Multivariate Analysis` page derives the rule: each row is the
probability of a rectangle, built from the copula CDF ``C``, its partial
derivatives (the h-functions) and its density, evaluated at the
margin-transformed values :math:`u_j = F_j(x_j)`. The copula objects expose
these building blocks directly, as functions of ``(u, v, theta)``: ``cdf``,
``du`` (:math:`\partial C/\partial u`), ``dv`` and ``pdf`` (the copula
density). Here is one row, :math:`(x_1, x_2) = (10, 18)`, under four
censoring patterns, each checked against the joint distribution of the fitted
model:

.. jupyter-execute::

    th = model.params[0]
    F1, F2 = model.margins
    u, v = F1.ff(10.0), F2.ff(18.0)

    def show(label, by_hand, from_joint):
        print("%-24s %.6f   %.6f" % (label, np.ravel(by_hand)[0],
                                     np.ravel(from_joint)[0]))

    print("%-24s %-11s  %s" % ("row pattern", "by hand", "from the joint"))
    # both observed: copula density times the two marginal densities
    show("both observed", Clayton.pdf(u, v, th) * F1.df(10.0) * F2.df(18.0),
         model.pdf([[10, 18]]))

    # 1 observed, 2 right censored: f1 * (1 - dC/du). Check: the derivative
    # in x1 of P(X1 <= x1, X2 > 18) = F1(x1) - H(x1, 18), by differencing
    h = 1e-4
    joint = lambda a: F1.ff(a) - model.cdf([[a, 18.0]])
    show("1 observed, 2 right", F1.df(10.0) * (1 - Clayton.du(u, v, th)),
         (joint(10 + h) - joint(10 - h)) / (2 * h))

    # both right censored: the joint survival function
    show("both right", 1 - u - v + Clayton.cdf(u, v, th), model.sf([[10, 18]]))

    # 1 left censored, 2 interval censored in (15, 20]
    show("1 left, 2 in (15, 20]",
         Clayton.cdf(u, F2.ff(20.0), th) - Clayton.cdf(u, F2.ff(15.0), th),
         model.cdf([[10, 20]]) - model.cdf([[10, 15]]))

Each pair agrees. The fit applies exactly these expressions, row by row, and
the same four building blocks cover all sixteen combinations of codes. (Where
a right-censored row's probability is small, the fit evaluates it without the
subtraction written above, which would lose its digits; see the joint
survival function in :doc:`Multivariate Analysis`.)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _pairs = [
        (Clayton.pdf(u, v, th) * F1.df(10.0) * F2.df(18.0),
         model.pdf([[10, 18]])),
        (F1.df(10.0) * (1 - Clayton.du(u, v, th)),
         (joint(10 + h) - joint(10 - h)) / (2 * h)),
        (1 - u - v + Clayton.cdf(u, v, th), model.sf([[10, 18]])),
        (Clayton.cdf(u, F2.ff(20.0), th) - Clayton.cdf(u, F2.ff(15.0), th),
         model.cdf([[10, 20]]) - model.cdf([[10, 15]])),
    ]
    for _a, _b in _pairs:
        assert np.isclose(np.ravel(_a)[0], np.ravel(_b)[0], rtol=1e-5)

Interval and left censoring
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose series 2 is only checked at inspections every 5 time units, so each
of its failures is known to lie in an interval, while series 1 cannot be
resolved below 4 units (a left-censored "failed before 4"). Interval-censored
entries have ``c == 2`` and take their bounds from ``xl`` and ``xr`` (same
layout as ``x``; the value in ``x`` is ignored for those entries);
left-censored entries have ``c == -1`` with the bound in ``x``:

.. jupyter-execute::

    x_mix = data.copy()
    c_mix = np.zeros_like(data, dtype=int)

    # series 1: left censored below 4
    early = data[:, 0] < 4.0
    c_mix[early, 0] = -1
    x_mix[early, 0] = 4.0

    # series 2: interval censored between inspections every 5 units
    xl = data.copy()
    xr = data.copy()
    xl[:, 1] = np.floor(data[:, 1] / 5.0) * 5.0
    xr[:, 1] = xl[:, 1] + 5.0
    c_mix[:, 1] = 2

    model_mix = Clayton.fit(x_mix, c=c_mix, xl=xl, xr=xr,
                            margins=[surv.Weibull, surv.LogNormal])
    print("left-censored fraction of series 1:", round(early.mean(), 3))
    print("theta:", model_mix.params)
    print("margins:", [np.round(m.params, 3) for m in model_mix.margins])

Even with every series-2 time reduced to a 5-unit interval, the copula
parameter and both margins are recovered.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.all(_rel_err(model_mix) < 0.05), _rel_err(model_mix)

Truncated observation
~~~~~~~~~~~~~~~~~~~~~

Truncation means some joint observations could never have been seen. Suppose
only shafts whose first bearing survived a 3-unit burn-in reach the field, so
the field data contain no rows with :math:`X_1 \leq 3`. The truncation window
is given per row and per series as ``t[i, j] = [lower, upper]``, with
``-np.inf``/``np.inf`` for "no limit":

.. jupyter-execute::

    field = data[data[:, 0] > 3.0]
    t = np.empty((len(field), 2, 2))
    t[..., 0], t[..., 1] = -np.inf, np.inf       # no truncation by default
    t[:, 0, 0] = 3.0                             # series 1 left-truncated at 3

    print("truth: theta = 2, Weibull = [10, 2], LogNormal = [2.5, 0.5]")
    for how in ["IFM", "MLE"]:
        fit = Clayton.fit(field, t=t, margins=[surv.Weibull, surv.LogNormal],
                          how=how)
        print("%s:   theta = %.3f, Weibull = %s, LogNormal = %s" % (
            how, fit.params[0], np.round(fit.margins[0].params, 3),
            np.round(fit.margins[1].params, 3)))

Read the IFM line margin by margin. The Weibull margin of series 1 was fitted
with its left truncation at 3, which is exactly the selection series 1 went
through, and it comes back close to the truth. The LogNormal margin of series
2 does not: :math:`\mu` is too large and :math:`\sigma` too small. Series 2 was
never truncated itself, but the burn-in selected its rows too. With positive
dependence a unit whose bearing 1 lasted past 3 tends to have a long-lived
bearing 2, so the field sample under-represents short series-2 lives, and the
IFM margin, fitted to that sample as if it were the population, is shifted to
longer and less variable lives. The copula stage then has to explain the data
with that distorted margin, and it settles on far too little dependence.

The ``how="MLE"`` fit gets all three right. Its correction does *not* come
from the truncation divisor, which for a burn-in on series 1 alone is just
:math:`P(X_1 > 3)`, free of the copula. It comes from fitting margin 2 jointly
with the copula: each :math:`x_2` enters the likelihood through the copula
density, paired with its :math:`x_1`, so the model knows which series-2 values
the burn-in favours. The :doc:`Multivariate Analysis` page gives the formula
for this selection. Use ``how="MLE"`` whenever truncation of one series
selects the rows of another; with every series truncated, all the margins are
affected.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _ifm = Clayton.fit(field, t=t, margins=[surv.Weibull, surv.LogNormal])
    _e = _rel_err(_ifm)
    assert np.all(_e[1:3] < 0.03), _e                  # Weibull close
    _mu, _sigma = _ifm.margins[1].params
    assert _mu > 2.55 and _sigma < 0.47, (_mu, _sigma)  # shifted
    assert _ifm.params[0] < 1.5, _ifm.params            # far too little
    assert np.all(_rel_err(fit) < 0.03), _rel_err(fit)  # MLE: all right

Censoring that depends on the other series
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same issue arises without any truncation when the *censoring* of one
series is set by the other. Suppose a shaft is retired 3 time units after its
first bearing fails, so bearing 2 is right censored at :math:`x_1 + 3` unless
it has already failed. Each row is still in the sample, and the joint
likelihood is valid (the censoring time depends only on the observed
:math:`x_1`). But series 2 on its own is now informatively censored: the
bearings that are censored early are the partners of early bearing-1
failures. Through the dependence, these are not a typical sample of the
bearings still running at that age, and a univariate fit assumes they are.

.. jupyter-execute::

    retire = data[:, 0] + 3.0
    c_dep = np.column_stack([np.zeros(len(data), dtype=int),
                             (data[:, 1] > retire).astype(int)])
    x_dep = np.column_stack([data[:, 0], np.minimum(data[:, 1], retire)])
    print("series 2 censored fraction: %.2f" % c_dep[:, 1].mean())

    for how in ["IFM", "MLE"]:
        fit = Clayton.fit(x_dep, c=c_dep, margins=[surv.Weibull, surv.LogNormal],
                          how=how)
        print("%s:   theta = %.3f, LogNormal = %s" % (
            how, fit.params[0], np.round(fit.margins[1].params, 3)))

The IFM LogNormal margin is fitted as if the censoring were independent of
bearing 2's life, which it is not, and comes out too long and too variable
(:math:`\mu` of 2.70 against 2.5). The copula stage, handed that margin, finds much too little
dependence (:math:`\theta` of 1.13 against 2). The joint fit recovers both. When IFM and MLE
disagree like this, look for truncation or censoring of one series that is
driven by the other; when they agree, the faster IFM fit is fine.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _ifm = Clayton.fit(x_dep, c=c_dep, margins=[surv.Weibull, surv.LogNormal])
    _mu, _sigma = _ifm.margins[1].params
    assert round(_mu, 2) == 2.70 and _sigma > 0.5, (_mu, _sigma)
    assert round(_ifm.params[0], 2) == 1.13, _ifm.params
    assert np.all(_rel_err(fit) < 0.03), _rel_err(fit)

Working with a fitted model
---------------------------

The fitted model exposes the joint distribution functions, the dependence
measures, and a correlated sampler. Points are given as rows ``[x1, x2]``:

.. jupyter-execute::

    print("joint cdf  :", model.cdf([[10, 18], [5, 25]]))  # P(X1<=x1, X2<=x2)
    print("joint sf   :", model.sf([[10, 18]]))            # P(X1>x1, X2>x2)
    print("joint pdf  :", model.pdf([[10, 18]]))
    print("cond. cdf  :", model.conditional_cdf(np.array([[10, 18]]),
                                                 given_dim=0))  # h-function
    print("Kendall tau:", round(model.kendall_tau(), 3))
    print("Spearman   :", round(model.spearman_rho(), 3))
    lower, upper = model.tail_dependence()
    print("tail dep.  : lower %.3f, upper %.3f" % (lower, upper))

    model.random(3, random_state=0)     # correlated (N, 2) samples

``ff`` is an alias of ``cdf``. For Clayton the lower tail-dependence
coefficient is :math:`2^{-1/\theta} \approx 0.71` and the upper one is zero.
Spearman's rho is worked out by numerical integration for the Clayton and
Gumbel copulas (closed forms are used for Frank, Gaussian and Independence).

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert round(lower, 2) == 0.71 and upper == 0, (lower, upper)

Conditional probabilities
~~~~~~~~~~~~~~~~~~~~~~~~~

``conditional_cdf(x, given_dim=0)`` is :math:`P(X_2 \leq x_2 \mid X_1 =
x_1)` — the probability that the second series has failed by :math:`x_2`
*given that the first failed at exactly* :math:`x_1`; ``given_dim=1`` swaps
the roles. It shows how knowledge of one failure updates the other:

.. jupyter-execute::

    x2_query = 12.0
    print("P(X2 <= 12) unconditionally: %.3f" % model.margins[1].ff(x2_query))
    for x1_seen in [2.0, 10.0, 20.0]:
        p = model.conditional_cdf([[x1_seen, x2_query]], given_dim=0)[0]
        print("P(X2 <= 12 | X1 = %4.1f)    : %.3f" % (x1_seen, p))

An early failure of the first bearing makes an early failure of the second
much more likely; a late one makes it less likely. Conditioning on *survival*
rather than on an exact failure time uses the joint survival function: by the
definition of conditional probability,
:math:`P(X_2 > x_2 \mid X_1 > x_1) = S(x_1, x_2) / S_1(x_1)`:

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _p0 = model.margins[1].ff(x2_query)
    _p = [model.conditional_cdf([[a, x2_query]], given_dim=0)[0]
          for a in [2.0, 10.0, 20.0]]
    assert _p[0] > 1.5 * _p0 and _p[-1] < _p0, (_p0, _p)

.. jupyter-execute::

    def p_survive_given_survived(m, x1, x2):
        return m.sf([[x1, x2]])[0] / m.margins[0].sf(x1)

    print("P(X2 > 12)            : %.3f" % model.margins[1].sf(x2_query))
    print("P(X2 > 12 | X1 > 5)   : %.3f" % p_survive_given_survived(model, 5.0, 12.0))

System reliability
~~~~~~~~~~~~~~~~~~

The joint functions answer system-level questions directly. A **series**
system (it needs both parts) survives to :math:`t` with probability
:math:`S(t, t)` = ``sf([[t, t]])``; a **parallel** (redundant) system fails by
:math:`t` only if both parts have, with probability :math:`H(t, t)` =
``cdf([[t, t]])``. Comparing with the same margins joined by the
``Independence`` copula shows what ignoring the dependence would cost:

.. jupyter-execute::

    indep = Independence.from_params([], margins=model.margins)

    t_grid = np.array([[3.0, 3.0], [5.0, 5.0], [8.0, 8.0]])
    print("P(parallel pair failed by t): dependent vs independent")
    for row, dep_p, ind_p in zip(t_grid, model.cdf(t_grid), indep.cdf(t_grid)):
        print("  t = %.0f: %.5f vs %.5f  (ratio %.1f)" % (row[0], dep_p, ind_p,
                                                       dep_p / ind_p))

At short times the redundant pair is many times more likely to have failed
than the independence assumption suggests, because of Clayton's lower-tail
dependence: redundancy buys much less protection against common-cause early
failure than the margins alone would imply.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _ratio = model.cdf(t_grid) / indep.cdf(t_grid)
    assert _ratio[0] > 5 and np.all(np.diff(_ratio) < 0), _ratio

Standard errors and confidence bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fitted model gives the uncertainty of its estimates as the other models
do: ``standard_errors()`` and ``covariance()`` for the copula's parameters
(``margins=True`` adds every margin's parameters, after the copula's, each
margin's in the order of its own ``covariance()``), ``param_cb(name)`` for
a Wald interval on one of them, and ``cb(x, on="sf")`` (or ``on="ff"``) for
one on the joint survival or joint CDF at the points ``x``:

.. jupyter-execute::

    print("theta      : %.3f, standard error %.3f" % (
        model.params[0], model.standard_errors()[0]))
    print("95%% bounds : %s" % model.param_cb("theta").round(3))
    print("series pair survives to t:")
    for row, s, (lo, hi) in zip(t_grid, model.sf(t_grid), model.cb(t_grid)):
        print("  t = %.0f: %.4f  [%.4f, %.4f]" % (row[0], s, lo, hi))

How the covariance is found depends on how the model was fitted. Under
``how="MLE"`` it is the inverse of the Hessian of the joint likelihood in
every parameter at once. Under ``how="IFM"`` the copula parameter was
estimated with the margins held at their own estimates, and treating those
as known would understate its uncertainty; the covariance is the Godambe
(sandwich) information of the two stages, which carries the margins'
uncertainty into the copula's (see :doc:`Multivariate Analysis`). Passing
the same margins already fitted shows what ignoring it would give: those
margins are then known, and only the copula's own curvature is left:

.. jupyter-execute::

    held = Clayton.fit([x1, x2], margins=model.margins)
    print("IFM (Godambe)         : %.4f" % model.standard_errors()[0])
    print("margins taken as known: %.4f" % held.standard_errors()[0])
    print("joint MLE (800 rows)  : %.4f" % fit.standard_errors()[0])

The bound on ``theta`` is formed on the log scale, which keeps it positive,
as the univariate models' bounds on a positive parameter are; a correlation
``rho`` (Gaussian, Student-t) is bounded on Fisher's :math:`z`,
:math:`\operatorname{artanh}\rho`, which keeps it inside :math:`(-1, 1)`.
The bounds on ``sf`` and ``ff`` are delta-method bounds on the logit of the
probability with the covariance of every parameter, the margins' included.
Over 200 simulated samples of 200 rows from each family, with either fit,
these 95% intervals covered the true parameter and the true joint survival
between 91.5% and 99% of the time, each within the Monte Carlo error of
95% (``calibration/test_coverage_copula.py``).
A model built with ``from_params`` has no covariance (its methods raise a
``ValueError``). A parameter on a bound of its space (an AMH ``theta`` of
1) has no Wald interval: ``nan``, with a warning.

``kendall_tau_cb()`` and ``spearman_rho_cb()`` bound the two rank
correlations the fitted copula implies. For a family with one parameter
the measure is monotone in it, so the bound is the parameter's carried
through the measure; for the Student-t it is a delta-method bound on
Fisher's :math:`z`.

.. jupyter-execute::

    print("Kendall's tau :", round(float(model.kendall_tau()), 3),
          model.kendall_tau_cb().round(3))
    print("Spearman's rho:", round(float(model.spearman_rho()), 3),
          model.spearman_rho_cb().round(3))

**With non-parametric margins.** A fit with both margins
``KaplanMeier`` on complete data with no tied values is the maximum
pseudo-likelihood estimate from the ranks, and its covariance is that of
[GenestGhoudiRivest1995mv]_ (their proposition 2.1), which adds to the
copula's score the change in it from each margin's ranks being estimated.
``covariance()``, ``standard_errors()``, ``param_cb()`` and the
dependence measures' bounds use it. Over 500 simulated samples of 100 and
of 400 rows from a Clayton, a Gumbel and a Frank copula, its 90% intervals
covered the true parameter between 88.6% and 92.8% of the time and
its 95% intervals between 93.2% and 96.2%
(``calibration/test_coverage_copula.py``), each within the Monte Carlo
error of its level.

.. jupyter-execute::

    print("se, Kaplan-Meier margins: %.4f" % semi.standard_errors()[0])
    print("theta 95%:", semi.param_cb("theta").round(3))

Every fitted copula model also has the **case bootstrap**,
``method="bootstrap"`` on ``covariance``, ``standard_errors``,
``param_cb``, ``cb`` and the dependence measures' bounds, with ``n_boot``
(1,000) and ``random_state``: the units are resampled with replacement and
the whole fit, margins and copula, is done again on each resample; the
bounds are the percentile intervals of the refits. It is the bound where
the rank-based covariance does not apply, which the default call then
refuses, saying why and naming the bootstrap: censored, truncated or tied
data, a non-parametric margin that is not ``KaplanMeier``, or one
parametric margin with one non-parametric. It is also the only bound of a
joint probability (``cb``) with a non-parametric margin: a step function
has no parameter covariance for the delta method to carry. Over 200
simulated samples of 100 rows from a Clayton copula with 27% and 30% of
the series censored and ``KaplanMeier`` margins, its 90% and 95%
intervals covered the true parameter 92.0% and 96.5% of the time and the
true joint survival at a point 85.5% and 96.5% (the 85.5% is 4.5 points
short of its level, inside the Monte Carlo error of 200 samples, 7.4).

.. jupyter-execute::

    kw = dict(method="bootstrap", n_boot=200, random_state=7)
    print("theta 95%, bootstrap:", semi.param_cb("theta", **kw).round(3))
    print("joint sf 95%, bootstrap:", semi.cb([8.0, 12.0], **kw).round(3))

``method="bca"`` on ``param_cb``, ``cb`` and the dependence measures'
bounds gives Efron's bias-corrected and accelerated (BCa) interval of the
same refits instead of the percentile one: its bias correction from the
share of refits below the estimate, its acceleration from the jackknife
over the same units (the model refitted with each unit left out once; a
row of count ``n`` is ``n`` units, whose removals are the same refit).

Refits that fail are left out and counted in a warning, on every call
that reads them. A restored model keeps the covariance of its fit and how
it was worked out (``"covariance_method"`` in its dictionary), but no
data, so it has no bootstrap: ``method="bootstrap"`` and ``method="bca"``
refuse, naming ``method="wald"`` where the saved covariance gives it.

**Profile-likelihood bounds.** ``method="lr"`` on ``param_cb``, ``cb``,
``kendall_tau_cb`` and ``spearman_rho_cb`` gives the likelihood-ratio
interval: the values of the quantity whose profile deviance, with every
other parameter of the joint likelihood maximised out -- the copula's and
the margins' together (Joe 2014, ch. 5) -- stays below the chi-squared
critical value. A bound on a parameter walks its profile out to that
value; a bound on a joint probability or a rank correlation is the
quantity's extreme over the likelihood region (Meeker and Escobar 1998,
§8.3). A parameter whose deviance stays below it up to the edge of its
space (an AMH ``theta`` of 1) has that edge as its bound. The bound needs
a fit that maximised the joint likelihood: ``how="MLE"``, an ``IFM`` fit
whose margins were all given already fitted (they are then known) or the
independence copula. An ``IFM`` fit that estimated a margin refuses it,
saying why (the two-stage estimate is not the joint maximum, so the
statistic about it is not chi-squared, Joe 2005) and to use its Wald
bound or refit with ``how="MLE"``; so does a fit with a non-parametric
margin (a pseudo-likelihood of the ranks, [GenestGhoudiRivest1995mv]_),
naming the bootstrap.

.. jupyter-execute::

    joint = Clayton.fit([x1[:300], x2[:300]],
                        margins=[surv.Weibull, surv.LogNormal], how="MLE")
    print("theta 95%, Wald:", joint.param_cb("theta").round(3))
    print("theta 95%, LR  :", joint.param_cb("theta", method="lr").round(3))
    print("joint sf 95%, LR:", joint.cb([5.0, 12.0], method="lr").round(4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _lo, _hi = model.param_cb("theta")
    assert _lo < model.params[0] < _hi
    _b = model.cb(t_grid)
    assert np.all((_b[:, 0] < model.sf(t_grid)) & (model.sf(t_grid) < _b[:, 1]))
    assert held.standard_errors()[0] < model.standard_errors()[0]
    assert held.covariance(margins=True)[1:, 1:].sum() == 0

Plotting and simulation
~~~~~~~~~~~~~~~~~~~~~~~

``random(size, random_state=None)`` returns an ``(size, 2)`` array of
correlated lifetimes: it samples the copula (by inverting the h-function, or
directly for the Gaussian copula) and maps the uniforms through each margin's
quantile function. There is no built-in plot method, but simulated samples and
the joint functions plot directly with matplotlib; here a sample is drawn over
contours of the joint survival function:

.. jupyter-execute::

    sample = model.random(1000, random_state=3)
    g1, g2 = np.meshgrid(np.linspace(0.5, 25, 60), np.linspace(2, 40, 60))
    joint_sf = model.sf(np.column_stack([g1.ravel(), g2.ravel()])).reshape(g1.shape)

    plt.scatter(sample[:, 0], sample[:, 1], s=4, alpha=0.4)
    cs = plt.contour(g1, g2, joint_sf, levels=[0.1, 0.25, 0.5, 0.75],
                     colors="k")
    plt.clabel(cs, fmt="S=%.2f")
    plt.xlabel("series 1 (Weibull margin)")
    plt.ylabel("series 2 (LogNormal margin)")

Saving and loading a copula model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``CopulaModel`` serialises to a plain dictionary (``to_dict``) or JSON file
(``to_json``) holding the family, its parameter, how it was fitted and each
margin's own serialisation, with, for a fitted model, its likelihood and
its parameter covariance (so the restored model keeps its standard errors
and bounds). Restore it with ``CopulaModel.from_dict`` /
``CopulaModel.from_json`` or with the package-level ``surpyval.from_dict`` /
``surpyval.from_json``. The fitting data are not stored, and every margin must
itself be serialisable (the built-in distributions are):

.. jupyter-execute::

    import json
    from surpyval.multivariate import CopulaModel

    d = model.to_dict()
    print(json.dumps(d)[:120], "...")
    restored = surv.from_dict(json.loads(json.dumps(d)))
    print(type(restored).__name__, restored.copula.name, restored.params)
    print(np.allclose(restored.cdf([[10, 18]]), model.cdf([[10, 18]])))
    print(CopulaModel.from_dict(d).margins[1].params)   # class-level reader

Building a model from known parameters
--------------------------------------

As with the univariate distributions, a model can be created directly from
parameters and pre-built margins -- useful for Monte-Carlo simulation (the
data at the top of this page were generated this way):

.. jupyter-execute::

    sim = Clayton.from_params(
        2.0,
        margins=[surv.Weibull.from_params([10, 2]),
                 surv.LogNormal.from_params([3, 0.4])],
    )
    sim.random(5, random_state=0)

The margins must be models (they need ``ff``, ``df`` and ``qf``), such as
those returned by ``from_params`` or ``fit``; the Independence copula takes an
empty parameter list.

Same correlation, different tails
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A common way to set up a simulation is to choose the strength of dependence
as a Kendall's tau and convert it to each family's parameter with the
relations on the :doc:`Multivariate Analysis` page. Holding :math:`\tau = 0.5`
fixed and the margins fixed, the families still disagree sharply about joint
extremes:

.. jupyter-execute::

    from scipy.optimize import brentq

    tau = 0.5
    params = {
        "Clayton": 2 * tau / (1 - tau),
        "Gumbel": 1 / (1 - tau),
        "Gaussian": np.sin(np.pi * tau / 2),
        "Frank": brentq(lambda th: Frank.kendall_tau(th) - tau, 0.1, 50),
        "Joe": brentq(lambda th: Joe.kendall_tau(th) - tau, 1.01, 50),
        "StudentT": [np.sin(np.pi * tau / 2), 4.0],
    }
    margins = [surv.Weibull.from_params([10.0, 2.0]),
               surv.Weibull.from_params([10.0, 2.0])]
    q_lo = margins[0].qf(0.05)                   # 5% quantile of each margin
    q_hi = margins[0].qf(0.95)                   # 95% quantile
    families = {"Clayton": Clayton, "Gumbel": Gumbel, "Joe": Joe,
                "Gaussian": Gaussian, "Frank": Frank, "StudentT": StudentT}

    print("family     tau    P(both < 5% q)  P(both > 95% q)")
    for name, fam in families.items():
        m = fam.from_params(params[name], margins=margins)
        both_early = m.cdf([[q_lo, q_lo]])[0]
        both_late = m.sf([[q_hi, q_hi]])[0]
        print("%-9s  %.3f   %.4f          %.4f" % (
            name, m.kendall_tau(), both_early, both_late))
    print("independent       %.4f          %.4f" % (0.05**2, 0.05**2))

All six have the same Kendall's tau, but Clayton makes a joint failure below
the 5% quantile far more likely than the others, and Joe, then Gumbel, a
joint survival beyond the 95% quantile. Frank, Gaussian and Student-t treat
the two tails alike (their two probabilities are equal), with Frank, whose
dependence is weakest in the tails, below Gaussian in both and the t copula
(:math:`\nu = 4`) above it. Clayton, for its part, gives the lowest
probability of joint survival beyond the 95% quantile. When the quantity you care about is a joint extreme — both
redundant units failing early, both components outliving a warranty — the
choice of family matters as much as the strength of dependence.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _early, _late = {}, {}
    for _name, _fam in families.items():
        _m = _fam.from_params(params[_name], margins=margins)
        _early[_name] = _m.cdf([[q_lo, q_lo]])[0]
        _late[_name] = _m.sf([[q_hi, q_hi]])[0]
    assert max(_early, key=_early.get) == "Clayton", _early
    assert sorted(_late, key=_late.get)[-2:] == ["Gumbel", "Joe"], _late
    assert min(_late, key=_late.get) == "Clayton", _late
    for _name in ["Frank", "Gaussian", "StudentT"]:
        assert np.isclose(_early[_name], _late[_name], rtol=1e-3)
    assert _early["Frank"] < _early["Gaussian"] < _early["StudentT"]

Defining your own copula family
-------------------------------

The built-in families are instances of classes derived from
:class:`~surpyval.multivariate.parametric.copula.copula.Copula`, and a new
family can be added the same way. The one thing a subclass must supply is the
copula CDF ``cdf(u, v, theta)``, plus a ``name``, the parameter ``bounds``
(in the same ``(low, high)`` form as the univariate fitters, ``None`` for
unbounded) and ``parameter_names``. Everything else is derived from the CDF:
``du``, ``dv`` and ``pdf`` by automatic differentiation (so write the CDF with
arithmetic operators and the functions of ``surpyval.np``, autograd's numpy),
sampling by inverting ``du``, and Kendall's tau and Spearman's rho by
numerical integration. As an example, the Plackett copula,

.. math::

    C(u, v) = \frac{1 + (\theta - 1)(u + v) - \sqrt{\{1 + (\theta - 1)(u +
    v)\}^2 - 4 u v \theta (\theta - 1)}}{2(\theta - 1)}, \qquad \theta > 0,

for which :math:`\theta = 1` is independence (a limit of the formula, so
the example keeps away from it):

.. jupyter-execute::

    from surpyval.multivariate import Copula

    class Plackett(Copula):
        name = "Plackett"
        bounds = ((0, None),)
        parameter_names = ["theta"]

        def cdf(self, u, v, theta):
            s = 1 + (theta - 1) * (u + v)
            root = surv.np.sqrt(s**2 - 4 * u * v * theta * (theta - 1))
            return (s - root) / (2 * (theta - 1))

    plackett = Plackett()
    pl_truth = plackett.from_params(6.0, margins=truth.margins)
    pl_data = pl_truth.random(1000, random_state=0)
    # init (optional) starts the search at a value strictly inside the bounds
    pl_fit = plackett.fit(pl_data, margins=[surv.Weibull, surv.LogNormal],
                          init=4.0)
    print(pl_fit)
    print("Spearman's rho (integrated): %.6f" % pl_fit.spearman_rho())

The estimate, 5.2 against a true 6, and the integrated Spearman's rho agrees
with the family's closed form,
:math:`\frac{\theta + 1}{\theta - 1} - \frac{2\theta\ln\theta}{(\theta -
1)^2}`, at the fitted :math:`\theta`, to eight decimal places.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _th = pl_fit.params[0]
    assert abs(_th - 6) < 1, _th
    _rho = (_th + 1) / (_th - 1) - 2 * _th * np.log(_th) / (_th - 1) ** 2
    assert abs(pl_fit.spearman_rho() - _rho) < 1e-8, (pl_fit.spearman_rho(), _rho)

Two notes. Without ``init`` the search starts from a point strictly inside
the ``bounds``: :math:`\theta = 1` when that is inside them, otherwise the
midpoint of a finite range (0 here) or one unit inside a one-sided bound. The
built-in families start from the value matching the data's Kendall's tau; pass
``init`` (one value per parameter, strictly inside the bounds, or a
``ValueError`` explains the problem) when you have a better guess, as above.
And a model of a custom family cannot be restored with ``from_dict``, which
rebuilds a copula from its name and so only knows the built-in families.


Copulas with covariates
-----------------------

Two lives of one unit often share what drives them: a load, a treatment, a
supplier. Fitted without it, that shared cause looks like dependence between
the two parts. ``CopulaRegression`` gives each series its own univariate
regression, proportional hazards, accelerated failure time or proportional
odds, and joins the two by a copula for the dependence the covariates leave:

.. jupyter-execute::

    import numpy as np
    from surpyval import WeibullPH, WeibullAFT
    from surpyval.multivariate import Clayton, CopulaRegression, Frank

    rng = np.random.default_rng(3)
    N = 400
    load = rng.normal(size=N)
    size = rng.binomial(1, 0.5, N)
    # a pair (u, v) from a Clayton copula with theta = 2
    e = rng.exponential(size=(N, 2)) / rng.gamma(0.5, 1.0, (N, 1))
    H = -np.log1p(-((1 + e) ** -0.5))
    lives = np.column_stack([
        10 * (H[:, 0] * np.exp(-0.7 * load)) ** (1 / 2.0),
        15 * (H[:, 1] * np.exp(-0.7 * load - 0.5 * size)) ** (1 / 1.5),
    ])
    stop = rng.uniform(5, 40, (N, 1))
    c_pairs = (lives > stop).astype(int)
    pairs = np.minimum(lives, stop)

    both = CopulaRegression.fit(
        pairs,
        Z=[load[:, None], np.column_stack([load, size])],
        c=c_pairs,
        copula=Clayton,
        margins=[WeibullPH, WeibullPH],
    )
    print(both)
    print(both.parameter_names)
    print("load on the first:", both.param_cb("margin 0: coef_0"))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert both.maximum == "not proven"
    _lo, _hi = both.param_cb("margin 0: coef_0")
    assert _lo < 0.7 < _hi

``Z=[Z1, Z2]`` says which covariates act on which series. A covariate the two
share is given in both, and has a coefficient in each; a series with none has
``None``, and a distribution (``Weibull``) as its margin. Every coefficient
means what it means in its univariate regression: here log hazard ratios for
the part itself, not for parts with the same frailty, as they would be in
``SharedFrailty``. The regressions and the copula are fitted together by
maximum likelihood; ``how="IFM"`` fits each regression alone and then the
dependence, with standard errors that account for the first stage. Any pair of
censoring codes and truncation windows is taken, as in a copula with no
covariates. A series that was not observed for a unit is right censored at 0,
which says nothing of it.

Without the load, the same data look more dependent than they are:

.. jupyter-execute::

    from surpyval import Weibull

    ignored = Clayton.fit(
        pairs, c=c_pairs, margins=[Weibull, Weibull], how="MLE"
    )
    print("Kendall's tau, load in the margins:", round(both.kendall_tau(), 3))
    print("Kendall's tau, load left out:", round(ignored.kendall_tau(), 3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert ignored.kendall_tau() > both.kendall_tau()

Predictions say what they are of. ``sf``, ``cdf`` and ``pdf`` are of the
**pair**, given the covariates; ``margins[d]`` is the regression of one
series, whatever the other does; ``sf_given_failure`` and
``sf_given_survival`` are of one series **given** the other:

.. jupyter-execute::

    at = [[1.0], [1.0, 0.0]]          # the load is 1, the size 0
    print("both survive:", both.sf([5, 8], Z=at))
    print("the first survives:", both.margins[0].sf(5, [1.0]))
    print("the first survives 5, the second having failed at 8:",
          both.sf_given_failure([5, 8], given_dim=1, Z=at))
    print("the first survives 5, the second alive at 8:",
          both.sf_given_survival([5, 8], given_dim=1, Z=at))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _s = float(np.ravel(both.sf([5, 8], Z=at))[0])
    _m = float(np.ravel(both.margins[1].sf(8, [1.0, 0.0]))[0])
    _c = float(np.ravel(both.sf_given_survival([5, 8], given_dim=1, Z=at))[0])
    assert abs(_s / _m - _c) < 1e-10

The dependence can follow covariates as well (``Z_dependence``). The linear
predictor gives the family's own parameter through a link that keeps it in
its range (see :class:`~surpyval.multivariate.parametric.copula.copula_regression.CopulaRegression`):
the logarithm for the Clayton's ``theta``, none for the Frank's, the inverse
hyperbolic tangent for the Gaussian's ``rho``:

.. jupyter-execute::

    follows = CopulaRegression.fit(
        pairs,
        Z=[load[:, None], np.column_stack([load, size])],
        c=c_pairs,
        copula=Clayton,
        margins=[WeibullPH, WeibullPH],
        Z_dependence=size[:, None],
    )
    print(follows.parameter_names[:2], np.round(follows.params[:2], 3))
    print("95% bound on the size's effect:", follows.param_cb("dependence: coef_0"))
    print("Kendall's tau for each size:",
          follows.kendall_tau(Z_dependence=[[0], [1]]))
    print("AIC: one dependence %.1f, one for each size %.1f"
          % (both.aic(), follows.aic()))

Bounds are as for a copula: ``param_cb``, ``cb`` (on the joint ``sf`` and
``ff``), ``kendall_tau_cb`` and ``spearman_rho_cb`` (at each row of
``Z_dependence``, where the dependence follows covariates) by the Wald method,
or with ``method="lr"``, ``"bootstrap"`` or ``"bca"``. The likelihood-ratio
bounds need the ``"MLE"`` fit. The survival of one series given the other's
life has an estimate and no bound. A copula
regression takes two series and a family with one parameter: the Student-t, a
vine and more than two series are refused.

.. note::

    A Clayton, Gumbel, Joe or AMH dependence near independence is near an end
    of the family's range, and its Wald bound is then not to be trusted: use
    ``method="lr"``. The Frank and the Gaussian have independence inside
    their range.

Joint survival without a copula: Dabrowska's estimator
------------------------------------------------------

A copula answers "how likely are both lifetimes to last past their times?" by
choosing a family for the dependence. When you do not want to choose one, or
want to check the one you chose, :class:`~surpyval.multivariate.Dabrowska`
estimates the joint survival :math:`S(s, t) = P(T_1 > s, T_2 > t)` directly
from right-censored pairs, as Kaplan-Meier does for one lifetime.

In plain words: it starts from the two Kaplan-Meier curves, whose product is
the answer if the two lifetimes were unrelated, and corrects it at every pair
of failure times by how much more (or less) often the two series failed
together there than they would have by chance. With no censoring it is
exactly the fraction of units that outlived both times, and at
:math:`t = 0` (or :math:`s = 0`) it is exactly the other series' Kaplan-Meier
curve.

The formula: of the :math:`Y` units at risk in both series at a pair of
failure times :math:`(u, v)`, :math:`a` fail in the first at :math:`u`,
:math:`b` in the second at :math:`v`, :math:`c` in both and :math:`m = Y - a -
b + c` in neither, and

.. math::
    \hat S(s, t) = \hat S_1(s)\, \hat S_2(t) \prod_{u \le s,\ v \le t}
    \frac{Y m}{(Y - a)(Y - b)}

(Dabrowska, 1988). Here two series are drawn from a Clayton copula (so the
truth is known), each censored by its own random time:

.. jupyter-execute::

    from surpyval.multivariate import Clayton, Dabrowska

    truth = Clayton.from_params(
        [2.0], [surv.Weibull.from_params([10, 2]),
                surv.Weibull.from_params([5, 1.5])]
    )
    T = truth.random(1000, random_state=11)
    C = np.random.default_rng(12).exponential([30.0, 14.0], (1000, 2))
    x, c = np.minimum(T, C), (T > C).astype(int)
    print("censored in each series:", c.mean(axis=0).round(2))

    joint = Dabrowska.fit(x, c=c)
    print(joint)
    pts = np.array([[4.0, 2.0], [8.0, 4.0], [12.0, 7.0]])
    print("estimate:", joint.sf(pts).round(3))
    print("truth   :", truth.sf(pts).round(3))
    print("95% bound:\n", joint.cb(pts).round(3))

The bound uses the estimator's influence function (the infinitesimal
jackknife: how much each unit moves the estimate), on the logit scale so it
stays between 0 and 1; ``cb(pts, method="bootstrap")`` resamples the pairs
instead. Both cover as they say: in a simulation study (pairs from a
Clayton copula with Weibull margins, each series about 30% censored, 100
and 400 pairs), the 95% bounds on the joint survival covered the truth in
94% to 96% of data sets and the 90% bounds in 88% to 92.5%
(``surpyval/tests/calibration/test_coverage_dabrowska.py``). ``sf_grid(t1, t2)`` gives the estimate on a grid, and ``plot()`` a
contour map of it:

.. jupyter-execute::

    ax = joint.plot(levels=[0.1, 0.25, 0.5, 0.75, 0.9])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _err = joint.sf(pts) - truth.sf(pts)
    assert np.all(np.abs(_err) < 3.5 * joint.standard_errors(pts)), _err
    _km = [m.sf(pts[:, d]) for d, m in enumerate(joint.margins)]
    assert np.all(joint.sf(pts) > _km[0] * _km[1])

Like every non-parametric estimate of a joint survival function, it can put a
little negative probability on some rectangles in small or heavily censored
samples; that is a known property of the estimator and fades as the sample
grows. Where no unit is at risk in both series (past the data in both
directions) the estimate is 0, as in R's ``mhazard``, with which it agrees to
1e-15 (``scripts/reference/reference_r_mhazard_dabrowska.R``). It takes right
censoring only, and two series: for left or interval censoring use
``BivariateTurnbull`` (below) or a copula with parametric margins, for
truncation the copula, and for three or more series one of
the copulas of "More than two lifetimes" or a vine.

Two other estimators: Prentice-Cai and Lin-Ying
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Dabrowska.fit(..., estimator=...)`` offers two more estimates of the same
joint survival. All three are the fraction of units that outlived both times
when nothing is censored, and all three agree closely in large samples; they
differ in how they fill in what censoring hides.

``estimator="prentice-cai"`` (Prentice and Cai, 1992; R's ``mhazard`` calls
it "prentice-cai" too, and agrees to 2e-15; the alias ``estimator="volterra"``
was removed in v0.32, as ``mhazard``'s "volterra" is a different
estimate). In plain
words: it also starts from the two Kaplan-Meier
curves, but corrects their product by how the two series' failures *co-vary*
over time, step by step from the origin, each step using the estimate built
so far. It takes the same data as Dabrowska's (each lifetime its own
censoring time). The formula: with :math:`\Lambda_1, \Lambda_2` the margins'
cumulative hazards and :math:`\Lambda_{10}(du, v^-)`,
:math:`\Lambda_{01}(u^-, dv)`, :math:`\Lambda_{11}(du, dv)` the hazards of a
failure in the first series, the second, and both, among the units at risk in
both,

.. math::
    S(s, t) = S_1(s) S_2(t) \Big[1 + \int_0^s\!\!\int_0^t
    \frac{S(u^-, v^-)}{S_1(u) S_2(v)} \big(\Lambda_{11}(du, dv)
    - \Lambda_{10}(du, v^-) \Lambda_2(dv) - \Lambda_1(du) \Lambda_{01}(u^-, dv)
    + \Lambda_1(du) \Lambda_2(dv)\big)\Big],

a Volterra integral equation (the unknown :math:`S` is inside the integral),
solved on the grid of failure times with each hazard replaced by its count
ratio. Its margins are the Kaplan-Meier curves. Where nobody is at risk in
both series (past the data in both) it is 0, as Dabrowska's.

``estimator="lin-ying"`` (Lin and Ying, 1993) is for **common censoring**:
both lifetimes of a unit followed until the same time (both eyes until the
patient's last visit, both parts of a machine until it is retired), so one
censoring time stops both. In plain words: the fraction of units *seen* past
both times is the fraction that lasted past them, times the chance the
follow-up lasted past the later one; divide that chance back out. The
formula:

.. math::
    \hat S(s, t) = \frac{\hat H(s, t)}{\hat G(\max(s, t))},

with :math:`\hat H(s, t)` the fraction of units whose two observed times (failed
or censored) are past :math:`s` and :math:`t`, and :math:`\hat G` the
Kaplan-Meier curve of the follow-up time (each unit's later time, an end of
follow-up when either lifetime is censored). It is simple and fast, but wrong
when each lifetime has its own censoring time, and the data cannot show which
kind of censoring they had (two failures say nothing about the follow-up). So
it must be declared, ``common_censoring=True``; without it Lin-Ying's
estimator is refused, and data that contradict it (a pair censored at two
different times, or one lifetime censored before the other's failure) are
refused, pointing to Dabrowska's. Its margins are not quite the Kaplan-Meier
curves: the first is :math:`\#\{X_1 > s\} / (N \hat G(s))`, which is
Kaplan-Meier's up to the first censoring and close to it after.

.. jupyter-execute::

    rng = np.random.default_rng(13)
    T = truth.random(1000, random_state=14)
    follow_up = rng.uniform(0, 45, 1000)  # one per unit
    x = np.minimum(T, follow_up[:, None])
    c = (T > follow_up[:, None]).astype(int)
    pts = np.array([[4.0, 2.0], [8.0, 4.0], [12.0, 7.0]])
    for estimator in ["dabrowska", "prentice-cai", "lin-ying"]:
        est = Dabrowska.fit(
            x, c=c, estimator=estimator, common_censoring=True
        )
        print(f"{estimator:13s}", est.sf(pts).round(3))
    print("truth        ", truth.sf(pts).round(3))

The bounds of the two are the case bootstrap by default; ``cb(pts,
method="wald")`` gives the influence-function (Wald) bound of each, as for
Dabrowska's: Prentice and Cai's (1992) influence by differentiating its
recursion, Lin and Ying's (1993) from its ratio form. In a seeded study (the
Clayton design below, 400 data sets) their 95% bounds covered 93% to 96% of
the time at 100 and 400 pairs. Prentice and Cai's costs time that grows
with the cube of the sample (about a second at 400 pairs, 17 at 1000), so
the bootstrap is the quicker of the two there. Where Prentice and Cai's
estimate is negative the Wald bound is ``nan``, with a warning. Like
Dabrowska's, both
can put a little negative probability on some rectangles in small or heavily
censored samples;
it is a known property of the estimators, left as it is, and fades as the
sample grows. In a seeded simulation (pairs from a Clayton copula with
Kendall's tau 0.5 and Weibull(10, 2) and Weibull(20, 3) margins, 200 pairs,
100 data sets) every estimator's mean error at two points was
within Monte Carlo error of 0 under its assumptions (at most 0.0056, against
standard errors of 0.003 to 0.004), while Lin-Ying's formula forced on data
with each lifetime censored separately was off by 0.05 and 0.13
(``surpyval/tests/multivariate/test_bivariate_estimators.py``).

How dependent? Kendall's tau from the estimate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``kendall_tau()`` on any of the three estimates summarises the dependence in
one number with no family assumed: the chance two units fail in the same
order in both series, less the chance they fail in opposite orders (0 when
the lifetimes are unrelated, towards 1 when they rise and fall together).

Censoring hides the joint distribution past the last failures, so the
estimate is the tau of the lifetimes *given both fail by* a corner, by default
each series' last failure time (``kendall_tau(t1_max, t2_max)`` sets it): the
estimate's probability on the grid points in that rectangle, normalised, and

.. math::
    \hat\tau = \frac{\hat n}{\hat n - 1} \sum_{a} \sum_{b} q_a q_b\,
    \operatorname{sign}(u_a - u_b)\, \operatorname{sign}(v_a - v_b),

with :math:`q_a` the normalised mass at grid point :math:`(u_a, v_a)` and
:math:`\hat n` the estimated number of units in the rectangle. With no
censoring this is exactly the sample's Kendall's tau-a (pairs tied in either
series count as neither concordant nor discordant), and so scipy's
``kendalltau`` when there are no ties. It is not the whole population's tau,
which the data do not reach; a copula's ``kendall_tau()`` gives that by
assuming a family. ``kendall_tau_cb()`` gives the case-bootstrap bound.

.. jupyter-execute::

    est = Dabrowska.fit(x, c=c)
    print("tau given both fail by (12, 8):", round(est.kendall_tau(12, 8), 3))
    print("95% bound:", est.kendall_tau_cb(t1_max=12, t2_max=8,
                                          n_boot=100, random_state=1).round(3))
    print("the copula's tau (whole population):", truth.kendall_tau())

In that simulation, the mean of each estimator's tau given both fail by
(12, 25) was 0.493 to 0.500 against a true 0.500. The cross-ratio surface
(another local measure of dependence, which needs smoothing) is not offered.

When the lifetimes are only seen at inspections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Often neither lifetime is seen to end: an inspection finds a part failed that
was working at the one before. Each pair then lies somewhere in a rectangle,
between two inspections in each series.
:class:`~surpyval.multivariate.BivariateTurnbull` estimates the joint survival
from such pairs, and from any mixture of exact, left, right and interval
censored lifetimes, with no family chosen: it is to two lifetimes what
``Turnbull`` is to one.

In plain words: probability is put only where as many of the units'
rectangles as possible overlap, since moving it there from anywhere else can
only make the data more likely; and the amounts are those that make the data
most likely. The formula: with :math:`B_i` the rectangle of row :math:`i`
and :math:`n_i` its count, the estimate maximises

.. math::
    \sum_i n_i \log P(B_i)

over every distribution :math:`P`. The places are the *maximal
intersections* of the rectangles (Betensky and Finkelstein, 1999; Gentleman
and Vandal, 2002), and the amounts solve a concave problem.

.. jupyter-execute::

    from surpyval.multivariate import BivariateTurnbull

    rng = np.random.default_rng(21)
    T = truth.random(200, random_state=22)
    # Four inspections of each unit, at its own times, and none after
    visits = np.sort(rng.uniform(0, 20, (200, 4)), axis=1)
    visits = np.column_stack([np.zeros(200), visits, np.full(200, np.inf)])
    k = (visits[:, None, :] < T[:, :, None]).sum(axis=2)
    xl = np.take_along_axis(visits, k - 1, axis=1)
    xr = np.take_along_axis(visits, k, axis=1)
    c = np.where(np.isinf(xr), 1, 2)

    seen = BivariateTurnbull.fit(xl, c=c, xl=xl, xr=xr)
    print(seen)
    pts = np.array([[4.0, 2.0], [8.0, 4.0], [12.0, 7.0]])
    print("estimate:", seen.sf(pts).round(3))
    print("truth   :", truth.sf(pts).round(3))
    print("first lifetime past 8:", seen.margins[0].sf(8.0).round(3))

``maximum`` says how the answer was checked. For any probabilities the
derivatives of the likelihood give a limit on how much higher it could be
anywhere. The fit works it out for the ones it reports, for all the units
together and with the rounding of the calculation in it, and calls them
``"verified"`` when it is at most 0.000001: it is then ``maximum_gap``.

**What the data leave open.** The estimate is not one curve, in two ways:

- *where in its rectangle a probability lies* is never known, as for
  ``Turnbull``. ``sf`` counts it at the upper end, as ``Turnbull`` does,
  which is the highest of the curves the probabilities allow;
- *the probabilities themselves* can be free, which cannot happen with one
  lifetime. Take two units whose rectangles are horizontal bars and two whose
  rectangles are vertical ones: the four crossings can share the probability
  in many ways that give each bar its half. ``unique`` is then ``False``, the
  fit warns, and the ones reported (``mass``) are the centre of the set, which
  does not depend on the order of the data or on a starting point.

``sf_range`` gives the least and the greatest joint survival over all of it,
and ``mass_range`` each rectangle's least and greatest probability. Read them
beside ``sf``; neither is a confidence bound. The four bars:

.. jupyter-execute::

    import warnings

    bar_l = np.array([[0.0, 0.0], [0.0, 2.0], [0.0, 0.0], [2.0, 0.0]])
    bar_r = np.array([[3.0, 1.0], [3.0, 3.0], [1.0, 3.0], [3.0, 3.0]])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        bars = BivariateTurnbull.fit(bar_l, c=2, xl=bar_l, xr=bar_r)
    print("Warning:", said[0].message)
    print("mass      :", bars.mass.round(3))
    print("mass range:", bars.mass_range().round(3).tolist())
    print("sf(1, 1)  :", bars.sf([1.0, 1.0]).round(3),
          "of", bars.sf_range([1.0, 1.0]).round(3))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert seen.maximum == bars.maximum == "verified"
    assert seen.unique and not bars.unique
    assert np.allclose(bars.sf_range([1.0, 1.0]), [0, 0.5])
    assert np.allclose(bars.mass, 0.25)

``cb(pts)`` gives bootstrap bounds: the units are resampled, each with both
its lifetimes, and the lower end is read from the refits' lowest curves and
the upper from their highest, so that they allow for where the probability
lies too. Treat them as a guide. The bootstrap of this kind of estimate is
known to be inconsistent for one lifetime seen at a single inspection (Sen
and Xu, 2015), and nothing is known for two; there is no Wald or
likelihood-ratio bound, for the same want of theory.

**Exact times and right censoring.** With nothing censored it is the fraction
of units that outlived both times, as Dabrowska's. With right censoring alone
use ``Dabrowska``: a unit seen to fail in one series and censored in the other
is a line, not a rectangle; in continuous data no other unit shares that
line, so nothing says where along it the probability lies, and the estimate
does not approach the truth however many units there are (van der Laan, 1996).
The fit warns and names ``Dabrowska``. Where the same happens beside interval
censoring, give the exact times as short intervals. Truncation is refused (a
copula takes it), and no Kendall's tau is offered: the order of two units
whose rectangles overlap is not known.

The fit takes a few hundred units in under a second and 600 in a few seconds;
the number of rectangles, and so the time, grows faster than the number of
units.
