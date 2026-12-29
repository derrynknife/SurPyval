import SurpyvalProofs.LargerFamiliesExpoLimits

/-!
For Theorem 10 of larger_families.rst: an ExpoWeibull with `μ ≥ e^L`, `L ≥ 15`, on the scale `w` of the Frechet law. Its density and its two
chances are below three functions of `L` alone, and far out a row costs a known amount.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesExpoLimits Surpyval.GeneralLogConcave

namespace Surpyval.LargerFamiliesExpoLarge

/-! ## The member's own law -/

/-- `s = λ (e^{w / λ} - 1)`. -/
noncomputable def ess (l w : ℝ) : ℝ := l * (exp (w / l) - 1)

/-- The density of `w`, `:eq: eww` of the page. -/
noncomputable def largeD (m w : ℝ) : ℝ :=
  placed (efamily.dens m) (m / log m) (m * (log m - log (log m))) w

lemma largeD_mem {m : ℝ} (hm : 1 < m) : largeD m ∈ EW := mem_ew (by linarith) (div_pos (by linarith) (log_pos hm)) _

lemma largeD_eq {m : ℝ} (hm : 1 < m) (w : ℝ) :
    largeD m w = exp ((m - 1) * log (1 - exp (-ess (log m) w) / m) - ess (log m) w + w / log m) := large_dens hm w

/-- The chance up to `w`. -/
noncomputable def largeF (m w : ℝ) : ℝ := (1 - exp (-ess (log m) w) / m) ^ m

/-- `e^{-s} < μ`. -/
lemma exp_ess_lt {m : ℝ} (hm : 1 < m) (w : ℝ) : exp (-ess (log m) w) < m := by
  have hl := log_pos hm
  rw [← lt_log_iff_exp_lt (by linarith), ess]
  have := mul_pos hl (exp_pos (w / log m))
  linarith

lemma base_pos {m : ℝ} (hm : 1 < m) (w : ℝ) : 0 < 1 - exp (-ess (log m) w) / m := by
  have : exp (-ess (log m) w) / m < 1 := (div_lt_one (by linarith)).2 (exp_ess_lt hm w)
  linarith

lemma hasDeriv_ess {l : ℝ} (hl : 0 < l) (w : ℝ) : HasDerivAt (ess l) (exp (w / l)) w := by
  refine (((((hasDerivAt_id w).div_const l).exp).sub_const 1).const_mul l).congr_deriv ?_
  simp only [id]; field_simp

lemma hasDeriv_largeF {m : ℝ} (hm : 1 < m) (w : ℝ) : HasDerivAt (largeF m) (largeD m w) w := by
  have hl := log_pos hm
  have hm0 : 0 < m := by linarith
  have hb := base_pos hm w
  have h := ((((hasDeriv_ess hl w).neg.exp).div_const m).const_sub 1).rpow_const (p := m) (Or.inl hb.ne')
  refine h.congr_deriv ?_
  rw [largeD_eq hm, exp_add, sub_eq_add_neg _ (ess (log m) w), exp_add, mul_comm (m - 1), ← rpow_def_of_pos hb]
  show -(exp (-ess (log m) w) * -exp (w / log m) / m) * m * (1 - exp (-ess (log m) w) / m) ^ (m - 1) = _
  field_simp

lemma largeF_eq {m : ℝ} (hm : 1 < m) (w : ℝ) : ∫ z in Iic w, largeD m z = largeF m w := by
  have hl := log_pos hm
  have hm0 : 0 < m := by linarith
  have lim : Tendsto (largeF m) atBot (𝓝 0) := by
    have h1 : Tendsto (fun w => w / log m) atBot atBot := tendsto_id.atBot_div_const hl
    have h2 : Tendsto (fun w => 1 - exp (-ess (log m) w) / m) atBot (𝓝 (1 - exp (-(log m * (0 - 1))) / m)) :=
      (((continuous_exp.tendsto _).comp (((tendsto_exp_atBot.comp h1).sub_const 1).const_mul (log m)).neg).div_const m).const_sub 1
    have e : 1 - exp (-(log m * (0 - 1))) / m = 0 := by
      rw [show -(log m * (0 - 1)) = log m by ring, exp_log hm0, div_self hm0.ne', sub_self]
    rw [e] at h2
    have := h2.rpow_const (p := m) (Or.inr hm0.le)
    rwa [zero_rpow hm0.ne'] at this
  have hi := ew_laws.integrable _ (largeD_mem hm)
  have := integral_Iic_of_hasDerivAt_of_tendsto' (fun z _ => hasDeriv_largeF hm z) hi.integrableOn lim (a := w)
  rw [this, sub_zero]

/-! ## `s` between `w` and its value at `L` -/

lemma ess_ge {l : ℝ} (hl : 0 < l) (w : ℝ) : w ≤ ess l w := by
  have := mul_le_mul_of_nonneg_left (add_one_le_exp (w / l)) hl.le
  rw [ess]
  have e : l * (w / l + 1) = w + l := by field_simp
  linarith

lemma ess_le {l L : ℝ} (hL : 0 < L) (hl : L ≤ l) (w : ℝ) : ess l w ≤ ess L w := by
  have hl0 : 0 < l := by linarith
  have h := convexOn_exp.2 (mem_univ (w / L)) (mem_univ 0) (show 0 ≤ L / l by positivity)
    (show 0 ≤ 1 - L / l by rw [sub_nonneg, div_le_one hl0]; exact hl) (by ring)
  simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at h
  have e : L / l * (w / L) = w / l := by field_simp
  rw [e] at h
  have := mul_le_mul_of_nonneg_left h hl0.le
  rw [ess, ess]
  have e2 : l * (L / l * exp (w / L) + (1 - L / l)) = L * exp (w / L) + (l - L) := by field_simp
  linarith

lemma ess_nonpos {L w : ℝ} (hL : 0 < L) (hw : w ≤ 0) : ess L w ≤ 0 := by
  rw [ess]
  exact mul_nonpos_of_nonneg_of_nonpos hL.le (by linarith [exp_le_one_iff.2 (div_nonpos_of_nonpos_of_nonneg hw hL.le)])

/-- `(1 - x / μ)^{μ - 1} x` is highest at `x = 1`: it falls as `x` moves away from there. -/
lemma chi_le {m x x1 : ℝ} (hx : 0 < x) (hxm : x < m) (hx1 : 0 < x1) (hx1m : x1 < m) (hm : 1 < m) (h : 0 ≤ (x - x1) * (x1 - 1)) :
    (m - 1) * log (1 - x / m) + log x ≤ (m - 1) * log (1 - x1 / m) + log x1 := by
  have hm0 : 0 < m := by linarith
  have a : 0 < 1 - x / m := by have := (div_lt_one hm0).2 hxm; linarith
  have b : 0 < 1 - x1 / m := by have := (div_lt_one hm0).2 hx1m; linarith
  have h1 := log_le_sub_one_of_pos (div_pos a b)
  have h2 := log_le_sub_one_of_pos (div_pos hx hx1)
  rw [log_div a.ne' b.ne'] at h1
  rw [log_div hx.ne' hx1.ne'] at h2
  have h3 := mul_le_mul_of_nonneg_left h1 (show 0 ≤ m - 1 by linarith)
  have hd : 0 < m - x1 := by linarith
  have e : (m - 1) * ((1 - x / m) / (1 - x1 / m) - 1) + (x / x1 - 1) = -((x - x1) * (x1 - 1)) * m / (x1 * (m - x1)) := by
    have : 1 - x1 / m ≠ 0 := b.ne'
    have hh : m - x1 ≠ 0 := hd.ne'
    have e1 : (1 - x / m) / (1 - x1 / m) = (m - x) / (m - x1) := by field_simp
    rw [e1]; field_simp; ring
  have h4 : -((x - x1) * (x1 - 1)) * m / (x1 * (m - x1)) ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (by linarith) hm0.le) (by positivity)
  linarith

/-! ## The three functions -/

/-- `s` of the page's bounds. -/
noncomputable def sig (L w : ℝ) : ℝ := if 0 ≤ w then w else ess L w

/-- `log ḡ`. -/
noncomputable def lgBar (L w : ℝ) : ℝ := -(1 - exp (-L)) * exp (-sig L w) - sig L w + 1 / L * log (1 + exp w)

/-- `log F̄`. -/
noncomputable def lFBar (L w : ℝ) : ℝ := -exp (-ess L w)

/-- `S̄`. -/
noncomputable def SBar (L w : ℝ) : ℝ := if w ≤ -L then 1 else 1 - (1 - exp (-w - L)) ^ exp L

variable {L m : ℝ}

/-- What the hypotheses on `μ` give. -/
lemma m_facts (hL : 15 ≤ L) (hm : exp L ≤ m) : 1 < m ∧ L ≤ log m := by
  have h1 : 1 < exp L := one_lt_exp_iff.2 (by linarith)
  exact ⟨by linarith, (le_log_iff_exp_le (by linarith)).2 hm⟩

lemma log_largeD (hm : 1 < m) (w : ℝ) : log (largeD m w) =
    (m - 1) * log (1 - exp (-ess (log m) w) / m) - ess (log m) w + w / log m := by rw [largeD_eq hm, log_exp]

/-- `(1 - x / μ)` to a power is below an exponential. -/
lemma power_le (hL : 15 ≤ L) (hm : exp L ≤ m) {x : ℝ} (hx : 0 ≤ x) (hxm : x < m) :
    (m - 1) * log (1 - x / m) ≤ -(1 - exp (-L)) * x := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  have hm0 : 0 < m := by linarith
  have a : 0 < 1 - x / m := by have := (div_lt_one hm0).2 hxm; linarith
  have h2 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos a) (show 0 ≤ m - 1 by linarith)
  have h3 : 1 - exp (-L) ≤ (m - 1) / m := by
    have : 1 / m ≤ exp (-L) := by rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (exp_pos L) hm
    have e : (m - 1) / m = 1 - 1 / m := by field_simp
    rw [e]; linarith
  have h4 := mul_le_mul_of_nonneg_right h3 hx
  have e : (m - 1) * (1 - x / m - 1) = -((m - 1) / m * x) := by field_simp; ring
  rw [e] at h2; linarith

/-- `g ≤ ḡ`. -/
theorem dens_le_bar (hL : 15 ≤ L) (hm : exp L ≤ m) (w : ℝ) : log (largeD m w) ≤ lgBar L w := by
  obtain ⟨h1, h2⟩ := m_facts hL hm
  have hL0 : 0 < L := by linarith
  have hl0 : 0 < log m := by linarith
  set s := ess (log m) w with hs
  have hs1 := ess_ge hl0 w
  have hs2 := ess_le hL0 h2 w
  -- both on one side of 0
  have hside : 0 ≤ (exp (-s) - exp (-sig L w)) * (exp (-sig L w) - 1) ∧ exp (-sig L w) < m := by
    unfold sig
    split_ifs with hw
    · have a : exp (-s) ≤ exp (-w) := exp_le_exp.2 (by linarith)
      have b : exp (-w) ≤ 1 := exp_le_one_iff.2 (by linarith)
      exact ⟨mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith), by linarith⟩
    · have hw := (not_le.1 hw).le
      have a : exp (-ess L w) ≤ exp (-s) := exp_le_exp.2 (by linarith)
      have b : 1 ≤ exp (-ess L w) := one_le_exp (by linarith [ess_nonpos hL0 hw])
      exact ⟨mul_nonneg (by linarith) (by linarith), a.trans_lt (exp_ess_lt h1 w)⟩
  have c := chi_le (exp_pos _) (exp_ess_lt h1 w) (exp_pos _) hside.2 h1 hside.1
  rw [log_exp, log_exp] at c
  have d := power_le hL hm (exp_pos (-sig L w)).le hside.2
  have e : w / log m ≤ 1 / L * log (1 + exp w) := by
    have hlog : 0 ≤ log (1 + exp w) := log_nonneg (by linarith [exp_pos w])
    rcases le_total 0 w with hw | hw
    · have h3 : w ≤ log (1 + exp w) := by
        have := log_le_log (exp_pos w) (show exp w ≤ 1 + exp w by linarith)
        rwa [log_exp] at this
      calc w / log m ≤ w / L := div_le_div_of_nonneg_left hw hL0 h2
        _ = 1 / L * w := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left h3 (by positivity)
    · exact (div_nonpos_of_nonpos_of_nonneg hw hl0.le).trans (by positivity)
  rw [log_largeD h1, lgBar]; linarith

/-- `F ≤ F̄`. -/
theorem below_le_bar (hL : 15 ≤ L) (hm : exp L ≤ m) (w : ℝ) : log (largeF m w) ≤ lFBar L w := by
  obtain ⟨h1, h2⟩ := m_facts hL hm
  have hm0 : 0 < m := by linarith
  have hb := base_pos h1 w
  rw [largeF, log_rpow hb, lFBar]
  have a := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos hb) hm0.le
  have e : m * (1 - exp (-ess (log m) w) / m - 1) = -exp (-ess (log m) w) := by field_simp; ring
  have b : exp (-ess L w) ≤ exp (-ess (log m) w) := exp_le_exp.2 (by linarith [ess_le (by linarith) h2 w])
  linarith

/-- `1 - F ≤ S̄`. -/
theorem above_le_bar (hL : 15 ≤ L) (hm : exp L ≤ m) (w : ℝ) : 1 - largeF m w ≤ SBar L w := by
  obtain ⟨h1, h2⟩ := m_facts hL hm
  have hm0 : 0 < m := by linarith
  have hb := base_pos h1 w
  have hE := exp_pos L
  unfold SBar
  split_ifs with hw
  · have : 0 ≤ largeF m w := rpow_nonneg hb.le _
    linarith
  · have hw := not_le.1 hw
    -- with `c = e^{-w}`: `(1 - c / e^L)^{e^L} ≤ (1 - c / μ)^μ`
    have hc : exp (-w - L) = exp (-w) / exp L := by rw [exp_sub]
    have c1 : exp (-w) < exp L := exp_lt_exp.2 (by linarith)
    have c2 : 0 < 1 - exp (-w) / m := by
      have : exp (-w) / m < 1 := (div_lt_one hm0).2 (by linarith)
      linarith
    have c0 : 0 ≤ 1 - exp (-w) / exp L := by
      have := (div_lt_one hE).2 c1; linarith
    have bern := one_add_mul_self_le_rpow_one_add (s := -(exp (-w) / m)) (by linarith) (p := m / exp L) ((one_le_div hE).2 hm)
    have e1 : 1 + m / exp L * -(exp (-w) / m) = 1 - exp (-w) / exp L := by field_simp; ring
    rw [e1, ← sub_eq_add_neg] at bern
    have p1 : (1 - exp (-w) / exp L) ^ exp L ≤ (1 - exp (-w) / m) ^ m := by
      calc (1 - exp (-w) / exp L) ^ exp L ≤ ((1 - exp (-w) / m) ^ (m / exp L)) ^ exp L := rpow_le_rpow c0 bern hE.le
        _ = _ := by rw [← rpow_mul c2.le, div_mul_cancel₀ _ hE.ne']
    have p2 : (1 - exp (-w) / m) ^ m ≤ largeF m w := by
      refine rpow_le_rpow c2.le ?_ hm0.le
      have : exp (-ess (log m) w) ≤ exp (-w) := exp_le_exp.2 (by linarith [ess_ge (show 0 < log m by linarith) w])
      have := div_le_div_of_nonneg_right this hm0.le
      linarith
    rw [hc]; linarith

/-! ## Two bounds from the member's own concavity -/

/-- For `w ≥ 0` the log density is at most `-14 w / 15`, and the chance past `w` at most `e^{-w}`. -/
lemma right_cost (hL : 15 ≤ L) (hm : exp L ≤ m) {w : ℝ} (hw : 0 ≤ w) :
    log (largeD m w) ≤ -(14 / 15) * w ∧ 1 - largeF m w ≤ exp (-w) := by
  obtain ⟨h1, h2⟩ := m_facts hL hm
  have hm0 : 0 < m := by linarith
  have hl : 15 ≤ log m := by linarith
  have hs := ess_ge (show 0 < log m by linarith) w
  have hb := base_pos h1 w
  have hx := exp_pos (-ess (log m) w)
  constructor
  · rw [log_largeD h1]
    have a : log (1 - exp (-ess (log m) w) / m) ≤ 0 := log_nonpos hb.le (by have := div_pos hx hm0; linarith)
    have b := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ m - 1 by linarith) a
    have c : w / log m ≤ w / 15 := div_le_div_of_nonneg_left hw (by norm_num) hl
    linarith
  · have bern := one_add_mul_self_le_rpow_one_add (s := -(exp (-ess (log m) w) / m)) (by linarith) h1.le
    have e : 1 + m * -(exp (-ess (log m) w) / m) = 1 - exp (-ess (log m) w) := by field_simp; ring
    rw [e, ← sub_eq_add_neg] at bern
    have : exp (-ess (log m) w) ≤ exp (-w) := exp_le_exp.2 (by linarith)
    show 1 - (1 - exp (-ess (log m) w) / m) ^ m ≤ _
    linarith

/-- The log density is nowhere above 0. -/
lemma log_largeD_nonpos (hL : 15 ≤ L) (hm : exp L ≤ m) (w : ℝ) : log (largeD m w) ≤ 0 := by
  obtain ⟨h1, h2⟩ := m_facts hL hm
  rcases le_total 0 w with hw | hw
  · have := (right_cost hL hm hw).1; linarith
  · have hm0 : 0 < m := by linarith
    have c := chi_le (exp_pos _) (exp_ess_lt h1 w) one_pos h1 h1 (by simp)
    rw [log_exp, log_one, add_zero] at c
    have a : log (1 - 1 / m) ≤ 0 := by
      have : 1 / m < 1 := (div_lt_one hm0).2 h1
      have h0 : 0 < 1 / m := by positivity
      exact log_nonpos (by linarith) (by linarith)
    have b := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ m - 1 by linarith) a
    have d : w / log m ≤ 0 := div_nonpos_of_nonpos_of_nonneg hw (by linarith)
    rw [log_largeD h1]; linarith

/-- For `w ≤ 0` the log density is at most `w + 2`, and the log of the chance up to `w` at most `w - 1`. -/
lemma left_cost (hL : 15 ≤ L) (hm : exp L ≤ m) {w : ℝ} (hw : w ≤ 0) :
    log (largeD m w) ≤ w + 2 ∧ log (largeF m w) ≤ w - 1 := by
  obtain ⟨h1, h2⟩ := m_facts hL hm
  have hm0 : 0 < m := by linarith
  have hl : 15 ≤ log m := by linarith
  have hl0 : 0 < log m := by linarith
  obtain ⟨ψ, law, hψ⟩ := ew_logConcave _ (largeD_mem h1)
  have hF : (fun z => ∫ y in Iic z, largeD m y) = largeF m := funext fun z => largeF_eq h1 z
  rw [hF] at law
  constructor
  · rcases le_or_gt (-2) w with h | h
    · linarith [log_largeD_nonpos hL hm w]
    -- the slope at -2
    have hd : HasDerivAt (fun w => log (largeD m w)) (((m - 1) * exp (-ess (log m) (-2)) / (m - exp (-ess (log m) (-2))) - 1) *
        exp (-2 / log m) + 1 / log m) (-2) := by
      have hb := base_pos h1 (-2)
      have he := hasDeriv_ess hl0 (-2)
      have h3 := ((((he.neg.exp).div_const m).const_sub 1).log hb.ne').const_mul (m - 1)
      have h4 := (h3.sub he).add ((hasDerivAt_id (-2 : ℝ)).div_const (log m))
      have e : (fun w => log (largeD m w)) = fun w => (m - 1) * log (1 - exp (-ess (log m) w) / m) - ess (log m) w + id w / log m :=
        funext fun w => log_largeD h1 w
      rw [e]
      refine h4.congr_deriv ?_
      have hmx : m - exp (-ess (log m) (-2)) ≠ 0 := by have := exp_ess_lt h1 (-2); linarith
      have e2 : 1 - exp (-ess (log m) (-2)) / m = (m - exp (-ess (log m) (-2))) / m := by field_simp
      show (m - 1) * (-(exp (-ess (log m) (-2)) * -exp (-2 / log m) / m) / (1 - exp (-ess (log m) (-2)) / m)) - exp (-2 / log m) + 1 / log m = _
      rw [e2]; field_simp
    set x := exp (-ess (log m) (-2)) with hx
    have hxm : x < m := exp_ess_lt h1 (-2)
    -- `x ≥ 3`
    have hs : ess (log m) (-2) ≤ -3 / 2 := by
      have a := ess_le (show (0 : ℝ) < 15 by norm_num) hl (-2)
      refine a.trans ?_
      have q := abs_exp_sub_one_sub_id_le (x := -2 / 15) (by rw [abs_le]; constructor <;> norm_num)
      rw [abs_le] at q
      rw [ess]; nlinarith [q.2]
    have hx3 : 5 / 2 ≤ x := by
      have := add_one_le_exp (3 / 2 : ℝ)
      calc (5 / 2 : ℝ) ≤ exp (3 / 2) := by linarith
        _ ≤ x := exp_le_exp.2 (by linarith)
    have hslope : 1 ≤ ((m - 1) * x / (m - x) - 1) * exp (-2 / log m) + 1 / log m := by
      have a : x ≤ (m - 1) * x / (m - x) := by
        rw [le_div_iff₀ (by linarith)]; nlinarith
      have b : (1 : ℝ) - 2 / 15 ≤ exp (-2 / log m) := by
        have := add_one_le_exp (-2 / log m)
        have c : 2 / log m ≤ 2 / 15 := div_le_div_of_nonneg_left (by norm_num) (by norm_num) hl
        have : -2 / log m = -(2 / log m) := by ring
        linarith
      have d : 0 < 1 / log m := by positivity
      nlinarith
    have t := (below_tangent (law.log_density_strictConcave hψ) hd w).1
    have z := log_largeD_nonpos hL hm (-2)
    nlinarith
  · have hc := law.log_below_strictConcave hψ
    have hd := (law.hasDeriv_log_below 0).1
    have t := (below_tangent hc hd w).1
    have s0 : ess (log m) 0 = 0 := by simp [ess]
    have b : 0 < 1 - 1 / m := by have := (div_lt_one hm0).2 h1; linarith
    have F0 : largeF m 0 = (1 - 1 / m) ^ m := by rw [largeF, s0, neg_zero, exp_zero]
    have g0 : largeD m 0 = (1 - 1 / m) ^ (m - 1) := by
      rw [largeD_eq h1, s0, neg_zero, exp_zero, zero_div, sub_zero, add_zero, mul_comm, ← rpow_def_of_pos b]
    have q : 1 ≤ largeD m 0 / largeF m 0 := by
      rw [F0, g0, one_le_div (rpow_pos_of_pos b _)]
      exact rpow_le_rpow_of_exponent_ge b (by have : 0 < 1 / m := by positivity
                                              linarith) (by linarith)
    have v : log (largeF m 0) ≤ -1 := by
      rw [F0, log_rpow b]
      have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos b) hm0.le
      have e : m * (1 - 1 / m - 1) = -1 := by field_simp; ring
      linarith
    nlinarith

/-! ## Below `-L log L` -/

/-- `K = e^{L - 1} / 2`. -/
noncomputable def cost (L : ℝ) : ℝ := exp (L - 1) / 2

lemma cost_ge (hL : 15 ≤ L) : 2 * L ≤ cost L ∧ 1 ≤ cost L := by
  have h1 : (L - 1) ^ 2 / 2 + (L - 1) + 1 ≤ exp (L - 1) := by
    have := quadratic_le_exp_of_nonneg (show 0 ≤ L - 1 by linarith); linarith
  constructor <;> rw [cost] <;> nlinarith

lemma ess_far {w : ℝ} (hL : 15 ≤ L) (hw : w ≤ -(L * log L)) : 2 * cost L ≤ exp (-ess L w) := by
  have hL0 : 0 < L := by linarith
  rw [cost, mul_div_cancel₀ _ two_ne_zero, exp_le_exp, ess]
  have h1 : w / L ≤ -log L := by rw [div_le_iff₀ hL0]; linarith
  have h2 : exp (w / L) ≤ 1 / L := by
    refine (exp_le_exp.2 h1).trans (le_of_eq ?_)
    rw [exp_neg, exp_log hL0, one_div]
  have h3 := mul_le_mul_of_nonneg_left h2 hL0.le
  have e : L * (1 / L) = 1 := by field_simp
  linarith

/-- A density or a chance up to `w` there is next to nothing. -/
lemma far_cost (hL : 15 ≤ L) (hm : exp L ≤ m) {w : ℝ} (hw : w ≤ -(L * log L)) :
    log (largeD m w) ≤ -cost L ∧ log (largeF m w) ≤ -(2 * cost L) := by
  obtain ⟨h1, h2⟩ := m_facts hL hm
  have hL0 : 0 < L := by linarith
  have hm0 : 0 < m := by linarith
  obtain ⟨c1, c2⟩ := cost_ge hL
  have hf := ess_far hL hw
  have hw0 : w ≤ 0 := hw.trans (by have := mul_nonneg hL0.le (log_nonneg (show 1 ≤ L by linarith)); linarith)
  constructor
  · have hs : exp (-ess L w) ≤ exp (-ess (log m) w) := exp_le_exp.2 (by linarith [ess_le hL0 h2 w])
    have hKm : 2 * cost L < m := hf.trans_lt (hs.trans_lt (exp_ess_lt h1 w))
    have c := chi_le (x1 := 2 * cost L) (exp_pos _) (exp_ess_lt h1 w) (by linarith) hKm h1
      (mul_nonneg (by linarith) (by linarith))
    rw [log_exp] at c
    have d := power_le hL hm (show 0 ≤ 2 * cost L by linarith) hKm
    have e : log (2 * cost L) = L - 1 := by rw [cost, mul_div_cancel₀ _ two_ne_zero, log_exp]
    have q : exp (-L) ≤ 1 / 16 := by
      have := add_one_le_exp L
      rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by norm_num) (by linarith)
    have z : w / log m ≤ 0 := div_nonpos_of_nonpos_of_nonneg hw0 (by linarith)
    rw [log_largeD h1]; nlinarith
  · refine (below_le_bar hL hm w).trans ?_
    rw [lFBar]; linarith

end Surpyval.LargerFamiliesExpoLarge

#print axioms Surpyval.LargerFamiliesExpoLarge.dens_le_bar
#print axioms Surpyval.LargerFamiliesExpoLarge.below_le_bar
#print axioms Surpyval.LargerFamiliesExpoLarge.above_le_bar
#print axioms Surpyval.LargerFamiliesExpoLarge.left_cost
#print axioms Surpyval.LargerFamiliesExpoLarge.far_cost
