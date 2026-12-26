MCF with a Terminal Event
=========================

The non-parametric mean cumulative function of recurrent events whose
histories a terminal event (scrapping, death) can end: Ghosh and Lin's
estimate of the mean number of events per unit, with none after the
terminal event. :doc:`NonParametricCounting <nonparametric_mcf>` treats the
terminal event as the end of observation instead, and
:doc:`JointFrailty <joint_frailty>` is the parametric model of the same
data. :doc:`mcf_diff <mcf_diff>` compares two groups' curves, and
:doc:`GhoshLin <ghosh_lin>` is the regression on this mean. The theory is in :doc:`/Recurrent Event Analysis`, and a worked
example in :doc:`/Recurrent Event Modelling with SurPyval`.

.. autoclass:: surpyval.recurrent.nonparametric.terminal_mcf.TerminalMCF
   :members:
   :inherited-members:
