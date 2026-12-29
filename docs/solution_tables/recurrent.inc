.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table:: By maximum likelihood
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 40 26

   * - Model
     - What the data need
     - In the package
   * - ``HPP``, ``ProportionalIntensityHPP``
     - An event; with covariates, none that separate the events. *Exact, argued.*
     - Condition checked, fit argued: all but right truncated data
   * - ``CrowAMSAA``, ``Duane``, ``CoxLewis``, and ``ProportionalIntensityNHPP`` with one of them, on events at known times
     - Not all events at the latest age that any system was watched to (for ``CoxLewis``, nor all at the earliest). With no system watched from 0, the events of the first two must not come too early. With covariates, none that separate the events. *Exact, argued.*
     - Condition checked, fit argued. Counts over intervals: open
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``, on failures at known times
     - The failures come early enough. For one system watched to :math:`T`: their mean time is below :math:`T / 2` (``GoelOkumoto``) or :math:`2T / 3` (``YamadaDelayedS``), or the mean of its square below :math:`T^2 / 2` (``RayleighDefects``). *Exact, argued.*
     - Condition checked. Counts over intervals: open, though data whose events were all counted in the first interval are refused (argued)
   * - ``JelinskiMoranda``
     - The :math:`n` failures' mean time is below :math:`(n + 1) T / (2 n)`. *Exact, argued.*
     - Condition checked, fit argued. One failure alone is refused by a count
   * - ``SplineNHPP`` without covariates, every system watched from 0
     - Not known in advance
     - Fit argued
   * - ``InflectionS``, ``MusaOkumoto``, ``EffortClock``, ``LittlewoodVerrall``, ``ChangePoint``
     - Not known
     - Open
   * - ``GhoshLin``
     - Not known in advance
     - Fit argued, with its weights held as estimated
   * - Renewal and imperfect repair
     - With a Weibull life, or a power law or CoxLewis baseline: failures that no one repair, or law, explains exactly. For ``GeneralizedRenewal`` also that constant rates before and after a repair do not fit better. Any other life: not known. *Exact*, worked out, not checked by Lean: :doc:`Theorem 1 </proofs/repair>`, :doc:`Theorem 3 </proofs/repair>`, :doc:`Theorem 4 </proofs/repair>`, :doc:`Theorem 5 </proofs/repair>`, :doc:`Theorem 12 </proofs/repair>`
     - Condition checked with a Weibull or Rayleigh life, and for ``ARI``; open for the others
   * - Panel counts
     - Nothing without covariates (proven: :doc:`Theorem 18 </proofs/nonparametric>`). With them, enough for a bounded set of best answers: no combination of the covariates puts every unit that has counted an event at or above all the units inspected with it or after it. With such a combination there is *none*, or no single best answer (worked out, not checked by Lean: :doc:`Theorem 22 </proofs/nonparametric>`)
     - Condition checked; fit shown to be the best (proven: :doc:`Theorem 19 </proofs/nonparametric>`; with covariates: worked out, not checked by Lean: :doc:`Theorem 25 </proofs/nonparametric>`), unless there are so many events that rounding hides the slopes
