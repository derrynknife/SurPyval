"""The fitted distributional regression model."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval._likelihood_ratio.check import (
    found_so_far,
    reports,
    warn_unsettled,
)
from surpyval.serialisation import stamp_schema
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.errors import NotAvailable
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    fit_anyway,
    maximum_entry,
    restored_gap,
    restored_maximum,
    state_of_checks,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.untold import (
    carried,
    known_part,
    untold_of,
    with_untold,
)
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from .._covariate_link import CovariateLink
from ..kinds import DISTRIBUTIONAL
from ..parametric_regression_model import ParametricRegressionModel
from ..regression_data import (
    check_covariate_width,
    restore_covariate_meta,
    serialise_covariate_meta,
)

if TYPE_CHECKING:
    import pandas as pd


class DistributionalRegressionModel(ParametricRegressionModel):
    """
    A fitted distributional regression (:func:`Distributional`): every
    parameter of the distribution has its own linear predictor and link,

    .. math::
        g_k\\bigl(\\theta_k(z)\\bigr) = g_k(\\theta_k) + s_k\\, x_k(z)' b_k,

    so each row of covariates has its own distribution, here the
    distribution's functions at that row's parameters.

    ``params`` are the distribution's parameters at ``Z = 0`` (at
    ``center`` for a fit with ``center=True``), then each parameter's
    coefficients on its link scale, named ``<parameter>_<column>``, with
    SurPyval's sign ``s_k`` (``coefficient_signs``), that of the AFT
    models: a positive coefficient means a shorter life.

    * A scale (a Weibull's ``alpha``): ``alpha(z) = alpha e^{-b'z}``, the
      AFT model's coefficient; ``alpha_load = 0.5`` divides the scale by
      ``e^0.5`` per unit of load.
    * A rate (an Exponential's ``failure_rate``, a Gamma's ``beta``):
      ``lambda(z) = lambda e^{b'z}``, again the AFT model's.
    * A location (``mu`` of a LogNormal, Normal, Gumbel or Logistic):
      ``mu(z) = mu - b'z`` (``mu e^{-b'z}`` with a log link).
    * A shape that orders lives (a Gamma's ``alpha``, an ExpoWeibull's
      ``mu``, a Beta's ``alpha``): ``e^{-b'z}``, a positive coefficient
      lowering it and so shortening lives (a Beta's ``beta``, which
      shortens lives as it rises, takes ``e^{b'z}``).
    * A shape or spread that moves some quantiles earlier and others later
      (a Weibull's ``beta``, ``sigma``): the link's own sign,
      ``beta(z) = beta e^{b'z}``; ``beta_load = 0.2`` multiplies the shape
      by ``e^0.2`` per unit of load.

    ``covariate_positions`` holds each parameter's columns of ``Z`` and
    ``links`` its link.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullDistributional
    >>> rng = np.random.default_rng(3)
    >>> load = rng.uniform(0, 1, 300)
    >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
    >>> model = WeibullDistributional.fit(x, load)
    >>> model.parameters_at([[0.0], [1.0]]).round(2)
    array([[9.39, 1.39],
           [5.94, 2.83]])
    """

    #: Each parameter's link (``"log"`` or ``"identity"``), in the
    #: distribution's parameter order.
    links: tuple[str, ...]
    #: Each parameter's columns of ``Z``, one integer array per
    #: parameter.
    covariate_positions: tuple
    #: The sign of each parameter's coefficients (``-1`` or ``+1``, in
    #: the distribution's parameter order), as the model was fitted:
    #: ``g_k(theta_k(z)) = g_k(theta_k) + s_k x_k' b_k``. A model saved by
    #: v0.26, which had no sign (every ``s_k`` +1), is converted to these
    #: on loading.
    _coefficient_signs: tuple[float, ...] = ()
    #: The numbers of the coefficients the data could not determine.
    _aliased_coefficients: npt.NDArray
    #: The number of columns of ``Z``.
    _width: int

    #: The ``model`` entry of the model's dict.
    _dict_model = "DistributionalRegressionModel"
    #: The title of its printout.
    _repr_title = "Distributional Regression SurPyval Model"

    @classmethod
    def _fitter_from_dict(cls, model_dict: dict, links: tuple) -> Any:
        """The (unbound) fitter of a model's dict."""
        import surpyval
        from surpyval.univariate.parametric.parametric_fitter import (
            ParametricFitter,
        )

        from .fitter import DistributionalFitter

        dist = getattr(surpyval, str(model_dict["distribution"]), None)
        if not isinstance(dist, ParametricFitter):
            raise ValueError(
                "Unknown distribution {!r}".format(model_dict["distribution"])
            )
        return DistributionalFitter(
            dist, links=dict(zip(dist.parameter_names, links))
        )

    def __repr__(self) -> str:
        out = super().__repr__()
        if not hasattr(self, "params"):
            return out
        lines = out.split("\n")
        title = self._repr_title
        lines[0], lines[1] = title, "=" * len(title)
        names = self.feature_names
        terms = []
        signs = self._coefficient_signs or (1.0,) * len(self.links)
        for name, link, cols, sign in zip(
            self.distribution.parameter_names,
            self.links,
            self.covariate_positions,
            signs,
        ):
            shown = [
                names[j] if names is not None and j < len(names) else f"Z{j}"
                for j in np.asarray(cols, dtype=int).tolist()
            ]
            g = name if link == "identity" else f"{link}({name})"
            # SurPyval's sign: a scale's coefficients enter negated
            op = " - " if sign < 0 else " + "
            terms.append("{} ~ {}".format(g, op.join(["1", *shown])))
        at = next(
            (i for i, line in enumerate(lines) if line.startswith("Fitted")),
            len(lines) - 1,
        )
        lines.insert(at, "Parameters          : " + "; ".join(terms))
        return "\n".join(
            line for line in lines if not line.startswith("Regression Model")
        )

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if "_coefficient_signs" not in state:
            # Pickled by v0.26, before the sign convention: every
            # coefficient had the link's sign.
            self._convert_signs((1.0,) * int(self.k_dist))

    # -- the coefficients ------------------------------------------------

    @property
    def coefficient_signs(self) -> dict[str, float]:
        """The sign ``s_k`` of each parameter's coefficients, by
        parameter: ``g_k(theta_k(z)) = g_k(theta_k) + s_k x_k' b_k``. It is
        -1 for a parameter whose increase makes lives longer (a scale, a
        location), so that a positive coefficient means a shorter life,
        as in SurPyval's AFT models, and +1 otherwise.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> WeibullDistributional.fit(x, load).coefficient_signs
        {'alpha': -1.0, 'beta': 1.0}
        """
        names = list(self.distribution.parameter_names)
        return {
            name: float(s) for name, s in zip(names, self._coefficient_signs)
        }

    def _convert_signs(self, old: Any) -> None:
        """Rewrite a model whose coefficients were saved with the signs
        ``old`` (one per parameter; v0.26 saved every one +1) in the
        current convention, ``self.model.signs``: each coefficient,
        its fixed value, and the rows and columns of every stored
        covariance and Hessian are multiplied by ``old_k * new_k``. The
        predictions are unchanged."""
        new = tuple(float(v) for v in self.model.signs)
        old = tuple(float(v) for v in old)
        K = int(self.k_dist)
        if len(old) != K or any(v not in (-1.0, 1.0) for v in old):
            raise ValueError(
                "The model dict's 'coefficient_signs' must hold -1 or 1 for "
                "each of the distribution's {} parameters; got {}.".format(
                    K, list(old)
                )
            )
        self._coefficient_signs = new
        m = np.ones(len(self.params))
        j = K
        for k, cols in enumerate(self.covariate_positions):
            size = np.asarray(cols).size
            m[j : j + size] = old[k] * new[k]
            j += size
        if np.all(m == 1.0):
            return
        D = np.outer(m, m)
        self.params = np.asarray(self.params, dtype=float) * m
        self.dist_params = np.array(self.params[:K])
        self.phi_params = np.array(self.params[K:])
        names = self.parameter_names
        self.fixed = {
            key: float(v) * m[names.index(key)]
            for key, v in self.fixed.items()
        }
        if self._restored_covariance is not None:
            self._restored_covariance = self._restored_covariance * D
        if self._restored_inference is not None:
            p, at, cov = self._restored_inference
            self._restored_inference = (p * m, at, cov * D)
        if self._fit_centring is not None:
            p, at, J = self._fit_centring
            self._fit_centring = (np.asarray(p) * m, at, np.asarray(J) * D)
        held = self._held()
        free = np.array(
            [i for i, nm in enumerate(names) if nm not in held], dtype=int
        )
        if self._information is not None:
            point, H = self._information
            point = (np.asarray(point[0]) * m, *point[1:])
            mf = m[free]
            self._information = (point, np.asarray(H) * np.outer(mf, mf))
        if self._covariance_cache is not None:
            point, cov = self._covariance_cache
            point = (np.asarray(point[0]) * m, *point[1:])
            self._covariance_cache = (point, np.asarray(cov) * D)

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` with a coefficient the data cannot
        determine, on some parameter (constant, or a linear combination of
        that parameter's other columns): the coefficient is ``nan`` in
        ``params``, and is taken as 0 in predictions."""
        coefs = self._aliased_coefficients
        if coefs.size == 0:
            return np.array([], dtype=int)
        columns = np.concatenate(
            [np.asarray(c, dtype=int) for c in self.covariate_positions]
        )
        return np.unique(columns[coefs])

    def _eval_params(self) -> npt.NDArray:
        if not self._aliased_coefficients.size:
            return self.params
        params = np.array(self.params, dtype=float)
        params[self.k_dist + self._aliased_coefficients] = 0.0
        return params

    def _held(self) -> set:
        names = self.parameter_names
        return set(self.fixed) | {
            names[self.k_dist + j] for j in self._aliased_coefficients.tolist()
        }

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of the fitted parameters, in the order of
        :attr:`parameter_names`: the inverse of the observed information
        (the exact Hessian the fit computed), with zero rows for fixed
        parameters and ``nan`` for aliased coefficients.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> model.covariance().shape
        (4, 4)
        """
        return known_part(self._whole_covariance())

    def _whole_covariance(self) -> npt.NDArray:
        restored = self._restored_covariance
        if restored is not None:
            return self._saved_with_untold(restored, 0)
        self._check_inference()
        _, _, cov = self._inference_state()
        if self._fit_centring is not None:
            cov = carried(cov, self._fit_centring[2])
        if self._aliased_coefficients.size:
            cov = with_untold(np.array(cov, dtype=float), untold_of(cov))
            at = self.k_dist + self._aliased_coefficients
            cov[at, :] = np.nan
            cov[:, at] = np.nan
        return cov

    def _n_covariates(self) -> int:
        return int(self._width)

    def _check_covariate_width(self, Z: Any) -> None:
        names = self.feature_names
        n = self._n_covariates()
        if names is None or len(names) != n:
            names = [f"Z[:, {j}]" for j in range(n)]
        check_covariate_width(Z, names, "covariate")

    def _is_linear_predictor(self) -> bool:
        return True

    def _coefficient_names(self) -> list[str]:
        return list(self.parameter_names[self.k_dist :])

    def _coefficient_columns(self) -> dict[str, int]:
        """``{coefficient name: its column of Z}``."""
        names = self.parameter_names[self.k_dist :]
        columns = np.concatenate(
            [np.asarray(c, dtype=int) for c in self.covariate_positions]
        )
        return {name: int(j) for name, j in zip(names, columns)}

    def _exp_meaning(self) -> str | None:
        return None

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """None but a parameter held at the fit (``utils.wald_maximum``):
        with a coefficient on more than one parameter a covariate can run off
        in several at once, and the fit's record does not always name them
        all."""
        at_rows = given.get("Z") is not None
        return (
            name == "param_cb"
            and not at_rows
            and given["name"] in self._held()
        )

    def _wald_tested(self) -> list[int]:
        return list(range(self.k_dist, len(self.params)))

    # -- the likelihood-ratio tests ----------------------------------------

    def likelihood_ratio_test(self, parameter: str | None = None) -> dict:
        """
        The likelihood-ratio test of the covariates' effect: twice the gain
        in log-likelihood over a null model, chi-squared on the number of
        coefficients the null model holds at 0.

        With no ``parameter``, the global test: do the covariates, on all
        the parameters together, explain anything? The null model is the
        distribution fitted alone to the same data (every coefficient on
        every parameter 0), on one degree of freedom per estimated
        coefficient.

        With ``parameter`` (one of the distribution's parameter names,
        ``"beta"`` for a Weibull's shape), the test of that parameter's
        covariates alone: does the shape depend on the load? The null model
        holds that parameter's coefficients at 0 and refits everything else
        as in the fitted model (the other parameters keep their
        covariates), on one degree of freedom per estimated coefficient of
        that parameter.

        Aliased coefficients (:attr:`aliased`) and coefficients held at 0
        with ``fixed`` are not counted.

        Parameters
        ----------
        parameter : str, optional
            The parameter whose covariates to test; ``None`` (the default)
            tests every parameter's together.

        Returns
        -------
        dict
            ``{"statistic", "df", "p_value", "log_likelihood",
            "log_likelihood_null"}``.

        Raises
        ------
        ValueError
            For an unknown ``parameter`` or one with no estimated
            coefficient; a tested coefficient held at a value other than 0
            with ``fixed`` (the null model is then not inside the fitted
            one); or a model restored with ``from_dict`` (it does not carry
            the data). For a fit with weights ``w`` or a penalised fit, as
            for every regression.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> res = model.likelihood_ratio_test()
        >>> res["df"], bool(res["p_value"] < 0.001)
        (2, True)
        >>> model.likelihood_ratio_test(parameter="beta")["df"]
        1
        """
        from .._global_test import lr_test_result, refuse_weighted_test
        from .._penalised import refuse_lr_test

        refuse_lr_test(self)
        refuse_weighted_test(self)
        names = list(self.distribution.parameter_names)
        if parameter is not None and parameter not in names:
            raise ValueError(
                "Unknown parameter {!r}; the {} distribution's parameters "
                "are {}. Give one of them, or parameter=None for the test "
                "of every parameter's covariates together.".format(
                    parameter, self.distribution.name, names
                )
            )
        self._require_data("likelihood_ratio_test")
        coef_names = self._coefficient_names()
        # Each coefficient's parameter, in the order of coef_names
        owner = [
            name
            for name, cols in zip(names, self.covariate_positions)
            for _ in range(np.asarray(cols).size)
        ]
        tested = [
            j
            for j in range(len(coef_names))
            if parameter is None or owner[j] == parameter
        ]
        nonzero = sorted(
            coef_names[j]
            for j in tested
            if coef_names[j] in self.fixed and self.fixed[coef_names[j]] != 0
        )
        if nonzero:
            raise ValueError(
                "likelihood_ratio_test: the coefficient(s) {} are held at a "
                "value other than 0 (fixed=), so the null model, with them "
                "at 0, is not inside the fitted model and the test does not "
                "hold. Refit with them free (or held at 0), or compare "
                "log_likelihood with a fit of your own null model: twice "
                "the difference is chi-squared on the difference in the "
                "number of parameters.".format(nonzero)
            )
        aliased = set(self._aliased_coefficients.tolist())
        free = [
            j
            for j in tested
            if j not in aliased and coef_names[j] not in self.fixed
        ]
        if parameter is not None and not free:
            raise ValueError(
                "likelihood_ratio_test: the parameter {!r} has no estimated "
                "covariate coefficient (none, or each fixed or aliased), so "
                "there is nothing to test. Name a parameter with covariates "
                "(the model's coefficients are {}), or parameter=None for "
                "the global test.".format(parameter, coef_names)
            )
        ll = -float(self.neg_ll())
        data = self.data
        if parameter is None:
            fixed = {k: v for k, v in self.fixed.items() if k in names}
            kwargs: dict[str, Any] = {} if not fixed else {"fixed": fixed}
            # (a null fit at its limit still has its highest likelihood)
            with fit_anyway(), ignoring_warnings():
                null = self.distribution.fit(  # type: ignore[attr-defined]
                    x=data.x, c=data.c, n=data.n, t=data.t, **kwargs
                )
            return lr_test_result(ll, -float(null.neg_ll()), len(free))
        return lr_test_result(ll, self._null_ll(parameter, tested), len(free))

    def _null_ll(self, parameter: str, tested: list[int]) -> float:
        """The log-likelihood of the fit to the same data with the
        coefficients ``tested`` (those of ``parameter``) held at 0 and
        the rest as the model has them, started from the model's own
        estimates."""
        # The refit is of the bare matrix, whose coefficients are named by
        # column, where a fit from a frame names them after its columns.
        columns = np.concatenate(
            [np.asarray(cols, dtype=int) for cols in self.covariate_positions]
        )
        plain = [
            f"{name}_coef_{j}"
            for name, cols in zip(
                self.distribution.parameter_names, self.covariate_positions
            )
            for j in np.asarray(cols, dtype=int)
        ]
        assert len(plain) == len(columns)
        renamed = dict(zip(self._coefficient_names(), plain))
        fixed = {renamed.get(k, k): v for k, v in self.fixed.items()}
        fixed.update({plain[j]: 0.0 for j in tested})
        init = np.array(self._eval_params(), dtype=float)
        init[[self.k_dist + j for j in tested]] = 0.0
        names = list(self.distribution.parameter_names)
        covariates = {
            name: np.asarray(cols, dtype=int).tolist()
            for name, cols in zip(names, self.covariate_positions)
        }
        data = self.data
        with fit_anyway(), ignoring_warnings():
            # The fit's own warnings (aliased columns, say) were given
            # when the model was fitted.
            null = self.model.fit(
                data.x,
                np.asarray(data.Z, dtype=float),
                c=data.c,
                n=data.n,
                t=data.t,
                init=init,
                fixed=fixed,
                center=self._has_center(),
                covariates=covariates,
                links=dict(zip(names, self.links)),
            )
        if state_of_checks(null) not in (*PASSED_CHECKS, "unknown"):
            raise ValueError(
                "likelihood_ratio_test: the fit without the covariates on "
                "{!r} did not reach a verified maximum ({}), so the test "
                "would not hold. Compare log_likelihood with a fit of that "
                "model of your own, checking its convergence.".format(
                    parameter, null.maximum
                )
            )
        return -float(null.neg_ll())

    def phi(self, Z: Any) -> npt.NDArray:
        """Not defined: a distributional regression has no single
        covariate multiplier. :meth:`parameters_at` gives each row's
        parameters."""
        raise NotAvailable(
            "phi() is not defined for a distributional regression: the "
            "covariates move each parameter on its own, not through one "
            "multiplier. Use parameters_at(Z) for each row's parameters."
        )

    # -- each row's distribution -----------------------------------------

    def _rows(self, Z: Any) -> npt.NDArray:
        rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
        return np.asarray(self._centred(rows), dtype=float)

    def parameters_at(self, Z: npt.ArrayLike | pd.DataFrame) -> Any:
        """
        The distribution's parameters at each covariate row of ``Z``:
        an array with a row per row of ``Z`` and a column per parameter
        (a DataFrame, with the parameters' names, when ``Z`` is one).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> model.parameters_at([[0.5]]).round(2)
        array([[7.47, 1.98]])
        """
        rows = self._rows(Z)
        with np.errstate(all="ignore"):
            values = self.model._dist_params_at(rows, self._eval_params())
        out = np.column_stack(
            [
                np.asarray(v, dtype=float) * np.ones(rows.shape[0])
                for v in values
            ]
        )
        if type(Z).__name__ == "DataFrame":
            import pandas as pd

            return pd.DataFrame(
                out,
                columns=list(self.distribution.parameter_names),
                index=getattr(Z, "index", None),
            )
        return out

    def distribution_at(self, Z: Any) -> Any:
        """
        The distribution of a unit with the covariate row ``Z``, as a
        univariate model (``Weibull.from_params(...)``), with every
        univariate function: ``qf``, ``mean``, ``plot`` and the rest.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> model.distribution_at([1.0]).params.round(2)
        array([5.94, 2.83])
        """
        values = self.parameters_at(np.atleast_2d(np.asarray(Z, float)))
        if values.shape[0] != 1:
            raise ValueError(
                "distribution_at takes one covariate row; got {} rows. Use "
                "parameters_at for several.".format(values.shape[0])
            )
        return self.distribution.from_params(list(values[0]))

    def _parameter_at_draws(
        self, name: str, draws: npt.NDArray, Z: Any
    ) -> npt.NDArray:
        """The distribution's parameter ``name`` at the one covariate row
        ``Z`` for each row of ``draws`` (the parameters of a posterior's
        draws), as ``with_params(draw)`` has it, all at once."""
        from . import _links

        rows = self._rows(Z)
        if rows.shape[0] != 1:
            raise ValueError(
                f"Give one covariate row; got {rows.shape[0]}. Call it once "
                "for each row."
            )
        draws = np.array(draws, dtype=float)
        names = list(self.parameter_names)
        held = [names.index(name) for name in self._held()]
        draws[:, held] = np.asarray(self._eval_params(), dtype=float)[held]
        i = list(self.distribution.parameter_names).index(name)
        positions = self.covariate_positions
        start = self.k_dist + sum(len(cols) for cols in positions[:i])
        cols = np.asarray(positions[i], dtype=int)
        shift = np.zeros(draws.shape[0])
        for j, col in enumerate(cols):
            shift = shift + rows[0, col] * draws[:, start + j]
        if not cols.size:
            return draws[:, i]
        return np.asarray(
            _links.move(
                self.links[i], draws[:, i], self.model.signs[i] * shift
            ),
            dtype=float,
        )

    def _link_value(self, name: str, rows: npt.NDArray, params: Any) -> Any:
        """Parameter ``name`` at each row, on its link's scale."""
        from . import _links

        k = list(self.distribution.parameter_names).index(name)
        value = self.model._dist_params_at(rows, params)[k]
        return _links.link(self.links[k], value)

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
        Z: npt.ArrayLike | pd.DataFrame | None = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on one fitted parameter, or, with ``Z``, on the
        distribution's parameter ``name`` at each covariate row of ``Z``.

        Without ``Z``, ``name`` is a fitted parameter (a coefficient such
        as ``"beta_0"``), bounded as every regression's ``param_cb``
        bounds it (see
        :meth:`~surpyval.univariate.regression.ParametricRegressionModel.param_cb`).

        With ``Z``, ``name`` is one of the distribution's parameters
        (``"alpha"``, ``"beta"``, ...), and the result has a row per row of
        ``Z``, ``[lower, upper]`` for a two-sided bound. The bounds are
        computed on the parameter's link scale, so they stay inside its
        range (a shape's above 0). ``method="wald"`` (the default) is the
        delta method from the observed information; ``"lr"`` the extremes
        of the parameter over the likelihood-ratio region,
        ``2 [l_hat - l] <= chi2_1``, as :meth:`cb` with ``method="lr"``
        takes them; ``"bootstrap"`` the percentile interval from
        ``n_boot`` case bootstrap refits (the units resampled with
        replacement, each with its covariates, censoring, truncation and
        weight; ``random_state`` seeds them), and ``"bca"`` the BCa
        interval of the same refits, its acceleration from the
        jackknife. For a fit with weights ``w`` the Wald bound uses the
        robust covariance and ``"lr"`` is refused; ``robust`` and
        ``cluster`` are not taken. (This was ``parameter_cb(name, Z, ...)``
        until v0.30.)

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> model.param_cb("beta", Z=[[0.0], [1.0]]).round(2)
        array([[1.15, 1.67],
               [2.36, 3.39]])
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        if name in (
            self.parameter_names
            if Z is None
            else self.distribution.parameter_names
        ):  # (any other is refused below)
            warn_past_tested(alpha_ci, method)
        if Z is None:
            return super().param_cb(
                name,
                alpha_ci=alpha_ci,
                bound=bound,
                method=method,
                n_boot=n_boot,
                random_state=random_state,
                robust=robust,
                cluster=cluster,
            )
        if robust or cluster is not None:
            raise ValueError(
                "param_cb with Z bounds the distribution's parameter at "
                "covariate rows, which takes no robust or cluster "
                "covariance: a weighted fit's bound already uses the "
                "robust one. Leave robust and cluster out."
            )
        return self._parameter_at_rows_cb(
            name, Z, alpha_ci, bound, method, n_boot, random_state
        )

    #: Removed in v0.31 (deprecated in v0.30).
    parameter_cb = RemovedName(
        "call param_cb(name, Z=Z, ...), which gives the same bounds", "0.31"
    )

    def _parameter_at_rows_cb(
        self,
        name: str,
        Z: Any,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
        unsettled: list | None = None,
        *,
        linked: bool = False,
        caller: str = "param_cb",
    ) -> npt.NDArray:
        """The bounds on the distribution's parameter ``name`` at the rows
        of ``Z`` (see :meth:`param_cb`). With ``unsettled`` (a list), the
        likelihood-ratio sides not confirmed are kept there for a caller
        that reads its own bound from these (``_parameter_lr``), not
        warned of. ``linked`` leaves them on the parameter's link scale,
        where a share next to 1 keeps its digits; ``caller`` is the method
        a refusal names."""
        from surpyval.utils.validation import (
            check_alpha_ci,
            check_bound_method,
        )

        from . import _links

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = check_bound_method(
            self, caller, method, ("wald", "lr", "bootstrap", "bca")
        )
        names = list(self.distribution.parameter_names)
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; the {} distribution's parameters "
                "are {}.".format(name, self.distribution.name, names)
            )
        link = self.links[names.index(name)]
        self._refuse_if_penalised()
        self._refuse_weighted_method(method)
        if method == "wald":
            eta = self._parameter_wald(name, Z, alpha_ci, bound)
        elif method == "lr":
            eta = self._parameter_lr(name, Z, alpha_ci, bound, unsettled)
        else:
            eta = self._parameter_bootstrap(
                name, Z, alpha_ci, bound, n_boot, random_state, method
            )
        if linked:
            out = np.asarray(eta, dtype=float)
        else:
            with np.errstate(over="ignore"):
                out = np.asarray(_links.inverse(link, eta), dtype=float)
        return out if bound == "two-sided" else out.reshape(-1)

    def _cured_quantile_lr(
        self,
        sup: Any,
        param: str,
        endless_at: Any,
        rule: str,
        probs: npt.NDArray,
        rows: npt.NDArray,
        alpha_ci: float,
        bound: str,
        *args: Any,
        **kwargs: Any,
    ) -> npt.NDArray:
        """A cure model's likelihood-ratio ``quantile_cb``: ``sup``'s
        bounds, with the upper bound ``inf`` wherever ``endless_at`` the
        profile lower bound on ``param`` at the row and ``p`` (units that
        may never fail, so the quantile is infinite; ``rule`` says when,
        in words). A warning names the
        level and the bound asked for (beyond one half the searches' are
        the other side's, and a two-sided lower end where the upper is
        infinite is the one-sided bound at ``alpha_ci / 2``); a side of
        the bound on ``param`` not confirmed warns on the quantile, read
        from it."""
        from surpyval._likelihood_ratio.check import (
            bound_as_asked,
            warn_read_from,
        )
        from surpyval._likelihood_ratio.search import signed_side
        from surpyval.univariate.parametric._bound_check import function_advice

        asked, asked_alpha = bound, alpha_ci
        # (beyond one half, the other side's bound: its infinite end is
        # the upper's)
        alpha_ci, bound = signed_side(alpha_ci, bound)
        instead = function_advice(
            self, "quantile", probs, asked_alpha, asked, rows
        )
        with bound_as_asked(asked, instead, asked_alpha):
            if bound == "lower":
                return sup(probs, rows, alpha_ci, bound, "lr", *args, **kwargs)
            side = "two-sided" if bound == "two-sided" else "lower"
            lost: list = []
            ends = np.asarray(
                self._parameter_at_rows_cb(
                    param, rows, alpha_ci, side, "lr", 200, None, lost
                ),
                dtype=float,
            )
            lowest = ends[:, 0] if side == "two-sided" else ends.reshape(-1)
            endless = endless_at(lowest, probs)
            two = bound == "two-sided"
            out = np.full((probs.size, 2) if two else probs.size, np.nan)
            if (~endless).any():
                out[~endless] = sup(
                    probs[~endless],
                    rows[~endless],
                    alpha_ci,
                    bound,
                    "lr",
                    *args,
                    **kwargs,
                )
            if endless.any():
                if two:
                    # the lower end of a two-sided interval at alpha is the
                    # one-sided bound at alpha / 2
                    out[endless, 0] = sup(
                        probs[endless],
                        rows[endless],
                        alpha_ci / 2,
                        "lower",
                        "lr",
                        *args,
                        **kwargs,
                    )
                    out[endless, 1] = np.inf
                else:
                    out[endless] = np.inf
            if lost:
                at, found = lost[0]
                ps = sorted({float(probs[i]) for i in at})
                warn_read_from(
                    f"on qf at p = {ps}",
                    f"the likelihood-ratio bound on {param} at the same "
                    "covariate rows (the quantile's upper bound is "
                    f"infinite where {rule})",
                    found,
                    asked_alpha,
                    asked,
                )
        return out

    def _parameter_wald(
        self, name: str, Z: Any, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        from autograd import jacobian
        from scipy.stats import norm

        self._check_inference()
        rows = self._rows(Z)
        p = np.asarray(self._eval_params(), dtype=float)
        eta = np.asarray(self._link_value(name, rows, p), dtype=float)
        eta = eta * np.ones(rows.shape[0])
        with np.errstate(all="ignore"):
            J = np.asarray(
                jacobian(lambda v: self._link_value(name, rows, v))(p),
                dtype=float,
            ).reshape(rows.shape[0], -1)
        cov = self._whole_covariance()
        untold, cov = untold_of(cov), np.asarray(cov, dtype=float)
        if not np.all(np.isnan(cov)):
            # (an aliased coefficient's; a fit with no covariance has no bound)
            cov = np.nan_to_num(cov)
        se = np.sqrt(np.einsum("ij,jk,ik->i", J, cov, J))
        if untold is not None:
            se = np.where(untold.touched(J), np.nan, se)
        if bound == "two-sided":
            z = norm.ppf(1 - alpha_ci / 2)
            return np.column_stack([eta - z * se, eta + z * se])
        z = norm.ppf(1 - alpha_ci)
        return eta - z * se if bound == "lower" else eta + z * se

    @reports
    def _parameter_lr(
        self,
        name: str,
        Z: Any,
        alpha_ci: float,
        bound: str,
        unsettled: list | None = None,
    ) -> npt.NDArray:
        """The likelihood-ratio bounds on parameter ``name`` at the rows
        of ``Z``, on its link's scale. A side the search did not settle,
        or the check after it did not confirm, warns (as ``cb_tvc_lr``),
        naming the rows; with ``unsettled`` (a list), it is kept there
        instead, as ``(rows, what was found)`` (``FOUND``'s keys)."""
        from surpyval._likelihood_ratio.search import (
            critical_value,
            signed_side,
        )

        from .._likelihood_ratio import lr_search

        asked, asked_alpha = bound, alpha_ci
        alpha_ci, bound = signed_side(alpha_ci, bound)
        search = lr_search(self, reported=False)
        rows = np.asarray(
            self._centred(
                covariate_rows(self._prepare_Z(Z), self._n_covariates()),
                search.center,
            ),
            dtype=float,
        )
        want = (
            bound in ("two-sided", "lower"),
            bound in ("two-sided", "upper"),
        )

        def psi_of(i: int, theta: npt.NDArray) -> float:
            value = self._link_value(name, rows[i : i + 1], theta)
            return float(np.ravel(np.asarray(value, dtype=float))[0])

        big = float(np.finfo(float).max)
        lower, upper, failed, unsure = search._side_by_side(
            psi_of,
            np.arange(rows.shape[0], dtype=float),
            lambda i: (name, rows[i].tobytes()),
            "parameter " + name,
            critical_value(alpha_ci, bound),
            (-big, big),
            lambda v: v,
            want,
            falling=False,
        )
        if unsure and unsettled is not None:
            unsettled.append((sorted(set(unsure)), found_so_far()))
        elif unsure:
            warn_unsettled(
                f"on {name} at rows {sorted(set(unsure))}",
                asked_alpha,
                asked,
            )
        if failed:
            warnings.warn(
                "The likelihood-ratio bound on {} could not be found at {} "
                "of the {} rows (nan there); method='wald' gives a bound in "
                "its place.".format(name, len(failed), rows.shape[0]),
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        if bound == "two-sided":
            return np.column_stack([lower, upper])
        return np.asarray(lower if bound == "lower" else upper)

    def _parameter_bootstrap(
        self,
        name: str,
        Z: Any,
        alpha_ci: float,
        bound: str,
        n_boot: int,
        random_state: Any,
        kind: str = "bootstrap",
    ) -> npt.NDArray:
        from .._bootstrap import function_bounds, refits

        fits = refits(self, n_boot, random_state)
        given = covariate_rows(self._prepare_Z(Z), self._n_covariates())

        def value(params: Any, center: Any = None) -> Any:
            rows = self._centred(given, center)
            out = self._link_value(name, np.asarray(rows, float), params)
            return out * np.ones(given.shape[0])

        return function_bounds(self, fits, value, None, alpha_ci, bound, kind)

    def plot_parameter(
        self,
        name: str,
        covariate: str | int,
        ax: Any = None,
        plot_bounds: bool = True,
        alpha_ci: float = 0.05,
        values: npt.ArrayLike | None = None,
    ) -> Any:
        """
        Plot the distribution's parameter ``name`` against one covariate
        (a column name, or its number), the other covariates at their
        means, with its Wald confidence band (:meth:`param_cb` with ``Z``).
        ``values`` are the covariate's values to draw at, by default its
        fitted range. It needs the fitted data unless ``values`` is given.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> ax = model.plot_parameter("beta", 0)
        """
        from surpyval import plotting
        from surpyval.utils.validation import check_alpha_ci

        check_alpha_ci(alpha_ci)
        names = self.feature_names
        if isinstance(covariate, str):
            if names is None or covariate not in names:
                raise ValueError(
                    "No covariate {!r}: the model's covariates are {}. Give "
                    "a column number for a model fitted to an "
                    "array.".format(
                        covariate,
                        names if names is not None else "unnamed",
                    )
                )
            j = names.index(covariate)
            label = covariate
        else:
            j = int(covariate)
            if not 0 <= j < self._n_covariates():
                raise ValueError(
                    "covariate {} is out of range: the model has {} "
                    "covariate(s).".format(j, self._n_covariates())
                )
            label = names[j] if names is not None else f"Z[:, {j}]"
        data = getattr(self, "data", None)
        if data is not None:
            Zd = np.asarray(data.Z, dtype=float)
            n = np.asarray(data.n, dtype=float)
            mean = n @ Zd / n.sum()
        elif values is None:
            raise ValueError(
                "plot_parameter needs the fitted data for the covariates' "
                "range and means, which a restored model does not keep: "
                "pass values=."
            )
        else:
            mean = np.zeros(self._n_covariates())
        if values is None:
            grid = np.linspace(Zd[:, j].min(), Zd[:, j].max(), 101)
        else:
            grid = np.asarray(values, dtype=float).reshape(-1)
        rows = np.tile(mean, (grid.size, 1))
        rows[:, j] = grid
        k = list(self.distribution.parameter_names).index(name)
        est = self.parameters_at(rows)[:, k]
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gca()
        if plot_bounds:
            band = self._parameter_at_rows_cb(
                name, rows, alpha_ci, "two-sided", "wald", 200, None
            )
            ax.fill_between(
                grid,
                band[:, 0],
                band[:, 1],
                alpha=0.2,
                label=f"{(1 - alpha_ci) * 100:g}% confidence band",
            )
        ax.plot(grid, est, label=f"{name}, other covariates at their means")
        ax.set_xlabel(label)
        ax.set_ylabel(name)
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax

    @keeps_query_shape
    def qf(
        self,
        p: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        The quantile at probability ``p`` for covariates ``Z``: the
        distribution's quantile function at each row's parameters, in
        closed form. ``grid=True`` gives every ``p`` for every row.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> b10 = model.qf(0.1, [[0.0], [1.0]])
        >>> model.ff(b10, [[0.0], [1.0]]).round(12)
        array([0.1, 0.1])
        """
        u = np.asarray(p, dtype=float)
        rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
        shape = None
        if grid:
            shape = (rows.shape[0], u.size)
            u = np.tile(u.reshape(-1), shape[0])
            rows = np.repeat(rows, shape[1], axis=0)
        else:
            check_paired_rows(u.size, rows.shape[0], at="probability")
            size = max(u.size, rows.shape[0])
            u = np.broadcast_to(u.reshape(-1), (size,))
            rows = np.broadcast_to(rows, (size, rows.shape[1]))
        rows = np.asarray(self._centred(rows), dtype=float)
        outside = warn_outside_unit_interval(u)
        u = np.where(outside, np.nan, u)
        with np.errstate(all="ignore"):
            values = self.model._dist_params_at(rows, self._eval_params())
            out = np.asarray(self.distribution.qf(u, *values), dtype=float)
        out = out * np.ones(u.shape)
        if shape is not None:
            out = out.reshape(shape)
        return out

    def mean(self, Z: npt.ArrayLike | pd.DataFrame) -> Any:
        """
        The mean life of a unit with covariates ``Z``: the distribution's
        mean at each row's parameters, in closed form. An infinite mean
        (a log-logistic shape at or below 1) is returned as ``inf``, with
        a warning; a missing covariate gives ``nan``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> model.mean([[0.0], [1.0]]).round(2)
        array([8.57, 5.29])
        """
        rows = self._rows(Z)
        out = np.full(rows.shape[0], np.nan)
        known = np.all(np.isfinite(rows), axis=1)
        dist: Any = self.distribution
        with np.errstate(all="ignore"), ignoring_warnings():
            values = self.model._dist_params_at(rows, self._eval_params())
            values = [
                np.asarray(v, float) * np.ones(rows.shape[0]) for v in values
            ]
            for j in np.flatnonzero(known):
                out[j] = float(dist.mean(*(float(v[j]) for v in values)))
        out = np.where(np.isnan(out) & known, np.inf, out)
        infinite = int(np.sum(np.isposinf(out)))
        if infinite:
            warnings.warn(
                "The mean life is infinite at {} of the {} covariate rows: "
                "the distribution there has no finite mean (for example a "
                "log-logistic shape at or below 1). Use a quantile (qf) "
                "instead.".format(infinite, rows.shape[0]),
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return out[0] if out.size == 1 else out

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise the fitted model to a plain, JSON-ready ``dict``: the
        distribution, each parameter's link and columns, the parameters
        and, where it can be computed, their covariance (so the restored
        model gives the same confidence bounds).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> model = WeibullDistributional.fit(x, load)
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool(np.allclose(restored.sf(5, [0.5]), model.sf(5, [0.5])))
        True
        """
        out: dict[str, Any] = {
            "model": self._dict_model,
            "kind": self.kind,
            "distribution": self.distribution.name,
            "links": list(self.links),
            "coefficient_signs": [float(v) for v in self._coefficient_signs],
            "covariate_positions": [
                np.asarray(c, dtype=int).tolist()
                for c in self.covariate_positions
            ],
            "width": int(self._width),
            "phi_param_map": {
                str(k): int(v) for k, v in self.phi_param_map.items()
            },
            "params": np.asarray(self.params, dtype=float).tolist(),
            "aliased_coefficients": np.asarray(
                self._aliased_coefficients, dtype=int
            ).tolist(),
            "k": int(self.k),
            "k_dist": int(self.k_dist),
            "fixed": {str(k): float(v) for k, v in self.fixed.items()},
        }
        if self._has_center():
            out["center"] = np.asarray(self.center, dtype=float).tolist()
        serialise_covariate_meta(self, out)
        if self.penalty is not None:
            # A penalised fit has no covariance.
            cov = None
        elif hasattr(self, "data") and getattr(self, "res", None) is not None:
            try:
                with ignoring_warnings():
                    cov = self._whole_covariance()
            except Exception:
                cov = None
        else:
            with ignoring_warnings():
                cov = self._restored_covariance
                if cov is not None:
                    cov = self._whole_covariance()
        if cov is not None:
            free = ~np.isnan(np.diag(cov))
            if np.all(np.isfinite(np.asarray(cov)[np.ix_(free, free)])):
                out["covariance"] = np.asarray(cov, dtype=float).tolist()
                out.update(self._untold_entry(cov))
                state = self._serialised_inference()
                if state is not None:
                    out["inference_centring"] = state
        if hasattr(self, "_neg_ll"):
            out["_neg_ll"] = float(self._neg_ll)
        out.update(maximum_entry(self.maximum, self.maximum_gap))
        if self._no_highest_point:
            out["no_highest_point"] = True
        out.update(self._penalty_entry())
        ic_n = self._ic_sample_size_or_none()
        if ic_n is not None:
            out["ic_n"] = ic_n
        if self._data_repr():
            out["data_summary"] = self._data_repr()
        if self.weighted:
            # A reader without weights would offer the likelihood-ratio
            # bounds and the information criteria.
            out["weighted"] = True
            out["effective_n"] = self.effective_n
        out.update(self._subclass_dict_entries())
        return stamp_schema(out)

    def _subclass_dict_entries(self) -> dict:
        """Entries a subclass adds to :meth:`to_dict`, before the
        document is finished (made strict JSON and stamped with its
        schema), so that they are encoded with the rest."""
        return {}

    @classmethod
    def from_dict(cls, model_dict: dict) -> DistributionalRegressionModel:
        """
        Rebuild a model from its :meth:`to_dict` dictionary; it predicts
        as the original did, and gives the same bounds where the
        dictionary has a covariance.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.univariate.regression import (
        ...     DistributionalRegressionModel,
        ... )
        >>> from surpyval import WeibullDistributional
        >>> rng = np.random.default_rng(3)
        >>> load = rng.uniform(0, 1, 300)
        >>> x = 10 * np.exp(-0.5 * load) * rng.weibull(1.2 * np.exp(load))
        >>> d = WeibullDistributional.fit(x, load).to_dict()
        >>> DistributionalRegressionModel.from_dict(d).links
        ('log', 'log')
        """
        from .fitter import _link_name

        if model_dict.get("model") != cls._dict_model:
            raise ValueError(
                "Not a {}'s dict (its 'model' is {!r}).".format(
                    cls._dict_model, model_dict.get("model")
                )
            )
        links = tuple(str(v) for v in model_dict["links"])
        positions = tuple(
            np.asarray(c, dtype=int) for c in model_dict["covariate_positions"]
        )
        width = int(model_dict["width"])
        fitter = cls._fitter_from_dict(model_dict, links)._bound(
            positions, width, links
        )
        dist = fitter.dist
        params = np.array(model_dict["params"], dtype=float)
        k_dist = int(model_dict["k_dist"])
        pmap = {str(k): int(v) for k, v in model_dict["phi_param_map"].items()}
        if len(params) != k_dist + len(pmap) or len(positions) != k_dist:
            raise ValueError(
                "The model dict's parameters do not match its "
                "distribution's {} parameters and {} coefficient(s).".format(
                    k_dist, len(pmap)
                )
            )
        out = cls()
        out.model = fitter
        out.distribution = dist
        out.dist = dist
        out.distribution_param_map = dict(fitter.param_map)
        out.phi_param_map = pmap
        out.reg_model = CovariateLink(_link_name(fitter), pmap)
        out.kind = DISTRIBUTIONAL
        out.params = params
        out.dist_params = params[:k_dist]
        out.phi_params = params[k_dist:]
        out.k_dist = k_dist
        out.fixed = {
            str(k): float(v) for k, v in model_dict.get("fixed", {}).items()
        }
        out.links = links
        out.covariate_positions = fitter._require_positions()
        out._aliased_coefficients = np.array(
            model_dict.get("aliased_coefficients", []), dtype=int
        )
        out._width = width
        out.k = len(params) - len(out.fixed) - out._aliased_coefficients.size
        out._restored = True
        out._data_summary = model_dict.get("data_summary")
        out.center = np.array(
            model_dict.get("center", np.zeros(width)), dtype=float
        )
        if out.center.shape != (width,):
            raise ValueError(
                "The model dict's 'center' has {} value(s) for {} "
                "covariate column(s).".format(out.center.size, width)
            )
        restore_covariate_meta(out, model_dict)
        if "covariance" in model_dict:
            out._restored_covariance = np.array(
                model_dict["covariance"], dtype=float
            )
            out._restore_untold(model_dict)
        state = model_dict.get("inference_centring")
        if isinstance(state, dict) and "covariance" in model_dict:
            restored = (
                np.array(state.get("params", ()), dtype=float),
                np.array(state.get("at", ()), dtype=float),
                np.array(state.get("covariance", ()), dtype=float),
            )
            n_par = len(params)
            if (
                restored[0].shape != (n_par,)
                or restored[1].shape != (width,)
                or restored[2].shape != (n_par, n_par)
            ):
                raise ValueError(
                    "The model dict's 'inference_centring' does not match "
                    "its {} parameter(s).".format(n_par)
                )
            out._restored_inference = restored
        if "_neg_ll" in model_dict:
            out._neg_ll = float(model_dict["_neg_ll"])
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out._no_highest_point = bool(model_dict.get("no_highest_point"))
        out._restore_penalty(model_dict)
        out._ic_n = cls._restored_ic_n(model_dict)
        if model_dict.get("weighted") is True:
            out.weighted = True
            out.effective_n = model_dict.get("effective_n")
        # A dict without signs was written by v0.26, whose coefficients
        # all had the link's sign: converted, it predicts as it did.
        out._convert_signs(
            model_dict.get("coefficient_signs", (1.0,) * k_dist)
        )
        return out
