.. This table is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it.

.. list-table:: By the other fitting methods
   :header-rows: 1
   :class: wrap-cells
   :widths: 24 38 38

   * - Method
     - What is known
     - In the package
   * - ``MPS``, ``MSE``, ``MOM``
     - Nothing is in the package yet
     - Open. The data need as many different ages of failure as there are free parameters: a count, not a proof
   * - ``MPP``
     - Without an offset the best line is a formula, and needs failures at two ages. *Exact* (proven: :doc:`Theorem 1 </proofs/other_measures>`).
     - Condition checked, and a formula
