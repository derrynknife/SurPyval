Spline NHPP
===========

A non-homogeneous Poisson process whose intensity follows the data: the log
of the cumulative intensity is a restricted cubic spline in the log of time.
Unlike a power law it can fall and then rise again. ``SplineNHPP(knots=2)``
makes a fitter, whose ``fit`` returns a
:doc:`ParametricRecurrenceModel <parametric_recurrence_model>`, and which
``ProportionalIntensityNHPP`` takes as its ``baseline``; the methods below
that take the coefficients are the process's functions at given parameters.
With no interior knots it is :doc:`Crow-AMSAA <crow_amsaa>`.

.. autoclass:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP
   :no-members:

   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.fit
   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.fit_from_df
   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.compare
   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.from_params
   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.cif
   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.iif
   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.log_iif
   .. automethod:: surpyval.recurrent.parametric.spline_nhpp.SplineNHPP.inv_cif
