Comparing Two MCFs
==================

The difference between two groups' mean cumulative functions, with
pointwise confidence bounds (by default the jackknife variance with
Student's t on Satterthwaite's degrees of freedom; ``variance="robust"``
the Lawless-Nadeau robust variance with z), and the pseudo-score tests of
Cook, Lawless and Nadeau (1996) of whether the groups' event rates differ
(constant and linear weights; robust or Poisson variance; by default a
permutation test). Fit a :doc:`NonParametricCounting <nonparametric_mcf>`
to each group and pass both, or a :doc:`TerminalMCF <terminal_mcf>` to each
where a terminal event ends some histories (its bounds are the robust ones
and its tests chi-squared). A worked example is in
:doc:`../Recurrent Event Modelling with SurPyval`.

.. autofunction:: surpyval.recurrent.mcf_diff

.. autoclass:: surpyval.recurrent.MCFDiffResult
   :members:
