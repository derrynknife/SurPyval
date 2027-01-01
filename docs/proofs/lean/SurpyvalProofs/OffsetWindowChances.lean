import SurpyvalProofs.OffsetWindowRows

/-!
# The best Weibull with an offset in windows: a chance in its window

**Theorem 11e (a)** of `docs/proofs/offsets_mixtures.rst`. `L ≤ P < Q ≤ R` are the values of a cumulative hazard at the start of a window, the start of a range, its end and the
end of the window; `Q` and `R` can be infinite, and then `fade Q = e^(-Q)` is `0`. `chance_le_found`, `chance_le_alive`, `chance_mono_start` and `chance_mono_end` are the
inequalities and how the chance moves, `exact_mono_start` and `exact_le_without` are for the term of an exact row; `rangeTerm_le_found` and those after it say the same of the logs.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-- The chance to fail between `P` and `Q` in the window from `L` to `R`, in the values of the cumulative hazard. -/
noncomputable def windowChance (L P : ℝ) (Q R : WithTop ℝ) : ℝ := (exp (-P) - fade Q) / (exp (-L) - fade R)

/-- The chance of a range is above `0`, and its log is what the range adds. -/
lemma windowChance_pos {L P : ℝ} {Q R : WithTop ℝ} (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) : 0 < windowChance L P Q R :=
  div_pos (sub_pos.mpr (fade_lt hPQ)) (sub_pos.mpr (fade_lt (((WithTop.coe_le_coe.mpr hLP).trans_lt hPQ).trans_le hQR)))

lemma rangeTerm_log {L P : ℝ} {Q R : WithTop ℝ} (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) : rangeTerm L P Q R = log (windowChance L P Q R) :=
  rangeTerm_eq hLP hPQ hQR

/-- **Theorem 11e (a)**: the chance rises with the start of the window, up to the start of the range. -/
theorem chance_mono_start {L L' P : ℝ} {Q R : WithTop ℝ} (hL : L ≤ L') (hLP : L' ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) :
    windowChance L P Q R ≤ windowChance L' P Q R := by
  have h1 := fade_lt hPQ
  have h2 : fade R < exp (-L') := fade_lt (((WithTop.coe_le_coe.mpr hLP).trans_lt hPQ).trans_le hQR)
  have h3 : exp (-L') ≤ exp (-L) := exp_le_exp.mpr (by linarith)
  exact div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith)

/-- **Theorem 11e (a)**: and with the end of the range, up to the end of the window. -/
theorem chance_mono_end {L P : ℝ} {Q Q' R : WithTop ℝ} (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQ : Q ≤ Q') (hQR : Q' ≤ R) :
    windowChance L P Q R ≤ windowChance L P Q' R := by
  have h2 : fade R < exp (-L) := fade_lt ((((WithTop.coe_le_coe.mpr hLP).trans_lt hPQ).trans_le hQ).trans_le hQR)
  have h3 := fade_le hQ
  exact div_le_div_of_nonneg_right (by linarith) (by linarith)

/-- **Theorem 11e (a)**: the chance is at most that of a unit found failed by `Q` and watched from the start, which is at most `1`. -/
theorem chance_le_found {L P : ℝ} {Q R : WithTop ℝ} (h0 : 0 ≤ L) (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) :
    windowChance L P Q R ≤ (1 - fade Q) / (1 - fade R) ∧ (1 - fade Q) / (1 - fade R) ≤ 1 := by
  have h1 := fade_lt hPQ
  have h3 := fade_le hQR
  have h4 : exp (-P) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  have h5 : 0 < 1 - fade R := by linarith
  refine ⟨?_, (div_le_one h5).mpr (by linarith)⟩
  refine (chance_mono_start hLP le_rfl hPQ hQR).trans ?_
  rw [windowChance, div_le_div_iff₀ (by linarith) h5]
  nlinarith [fade_nonneg R]

/-- **Theorem 11e (a)**: and at most the chance to be alive at the start of the range for one that was at the start of the window. -/
theorem chance_le_alive {L P : ℝ} {Q R : WithTop ℝ} (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) : windowChance L P Q R ≤ exp (-(P - L)) := by
  have h1 := fade_lt hPQ
  have h3 := fade_le hQR
  have h4 : exp (-P) ≤ exp (-L) := exp_le_exp.mpr (by linarith)
  have e : exp (-P) = exp (-(P - L)) * exp (-L) := by rw [← exp_add]; congr 1; ring
  have h5 : exp (-(P - L)) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  rw [windowChance, div_le_iff₀ (by linarith), mul_sub, ← e]
  nlinarith [fade_nonneg R]

/-- **Theorem 11e (a)**: the term of an exact row rises with the start `L` of its window, up to the value `X` at its age. At `L = X = R` it is infinite, so `L' < R` is asked. -/
theorem exact_mono_start {g X L L' : ℝ} {R : WithTop ℝ} (hL : L ≤ L') (hR : (L' : WithTop ℝ) < R) : exactTerm g X L R ≤ exactTerm g X L' R := by
  have h1 := fade_lt hR
  have h2 : logWithin L' R ≤ logWithin L R := by
    rw [logWithin_eq, logWithin_eq]
    have e1 : exp L' * fade R < 1 := by
      have := mul_lt_mul_of_pos_left h1 (exp_pos L')
      rwa [← exp_add, add_neg_cancel, exp_zero] at this
    have e2 : exp L * fade R ≤ exp L' * fade R := mul_le_mul_of_nonneg_right (exp_le_exp.mpr hL) (fade_nonneg R)
    exact log_le_log (by linarith) (by linarith)
  unfold exactTerm
  linarith

/-- **Theorem 11e (a)**: and it is at most itself without `-(H(x) - L)`. -/
theorem exact_le_without {g X L : ℝ} (R : WithTop ℝ) (hX : L ≤ X) : exactTerm g X L R ≤ g - logWithin L R := by
  unfold exactTerm
  linarith

/-! ## The same of the logs -/

lemma logWithin_zero (Q : WithTop ℝ) : logWithin 0 Q = log (1 - fade Q) := by rw [logWithin_eq, exp_zero, one_mul]

lemma logWithin_anti {L L' : ℝ} {R : WithTop ℝ} (hL : L ≤ L') (hR : (L' : WithTop ℝ) < R) : logWithin L' R ≤ logWithin L R := by
  have := exact_mono_start (g := 0) (X := 0) hL hR
  have h1 := fade_lt hR
  rw [logWithin_eq, logWithin_eq]
  have e1 : exp L' * fade R < 1 := by
    have := mul_lt_mul_of_pos_left h1 (exp_pos L')
    rwa [← exp_add, add_neg_cancel, exp_zero] at this
  have e2 : exp L * fade R ≤ exp L' * fade R := mul_le_mul_of_nonneg_right (exp_le_exp.mpr hL) (fade_nonneg R)
  exact log_le_log (by linarith) (by linarith)

lemma logWithin_mono {L : ℝ} {Q Q' : WithTop ℝ} (hL : (L : WithTop ℝ) < Q) (hQ : Q ≤ Q') : logWithin L Q ≤ logWithin L Q' := by
  have h1 := fade_lt hL
  rw [logWithin_eq, logWithin_eq]
  have e1 : exp L * fade Q < 1 := by
    have := mul_lt_mul_of_pos_left h1 (exp_pos L)
    rwa [← exp_add, add_neg_cancel, exp_zero] at this
  have e2 : exp L * fade Q' ≤ exp L * fade Q := mul_le_mul_of_nonneg_left (fade_le hQ) (exp_nonneg _)
  exact log_le_log (by linarith) (by linarith)

/-- A range is at most a unit found failed by its end that was watched from the start. -/
lemma rangeTerm_le_found {L P : ℝ} {Q R : WithTop ℝ} (h0 : 0 ≤ L) (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) :
    rangeTerm L P Q R ≤ logWithin 0 Q - logWithin 0 R := by
  have h1 := fade_lt hPQ
  have h3 := fade_le hQR
  have h4 : exp (-P) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  rw [rangeTerm_log hLP hPQ hQR, logWithin_zero, logWithin_zero, ← log_div (by linarith) (by linarith)]
  exact log_le_log (windowChance_pos hLP hPQ hQR) (chance_le_found h0 hLP hPQ hQR).1

lemma rangeTerm_le_alive {L P : ℝ} {Q R : WithTop ℝ} (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) : rangeTerm L P Q R ≤ -(P - L) := by
  rw [rangeTerm_log hLP hPQ hQR, ← log_exp (-(P - L))]
  exact log_le_log (windowChance_pos hLP hPQ hQR) (chance_le_alive hLP hPQ hQR)

lemma rangeTerm_mono {L L' P : ℝ} {Q Q' R : WithTop ℝ} (hL : L ≤ L') (hLP : L' ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQ : Q ≤ Q') (hQR : Q' ≤ R) :
    rangeTerm L P Q R ≤ rangeTerm L' P Q' R := by
  rw [rangeTerm_log (hL.trans hLP) hPQ (hQ.trans hQR), rangeTerm_log hLP (hPQ.trans_le hQ) hQR]
  exact log_le_log (windowChance_pos (hL.trans hLP) hPQ (hQ.trans hQR))
    ((chance_mono_start hL hLP hPQ (hQ.trans hQR)).trans (chance_mono_end hLP hPQ hQ hQR))

/-- `v e^(-v) ≤ 1 - e^(-v) ≤ v`. -/
lemma one_sub_exp_bounds (v : ℝ) : v * exp (-v) ≤ 1 - exp (-v) ∧ 1 - exp (-v) ≤ v := by
  constructor
  · have h := add_one_le_exp v
    have e : exp (-v) * exp v = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-v)]
  · linarith [add_one_le_exp (-v)]

end Surpyval.OffsetWindow
