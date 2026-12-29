import SurpyvalProofs.PromotionWeibull

/-!
# PromotionTime with a Weibull F₀: over all shapes

Theorem 23 (b) of `docs/proofs/counts.rst`: what no shape can be above, and that the log-likelihood goes to minus infinity at a small and at a large shape.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionWeibullEnds

open PromotionRows PromotionExists PromotionWeibull

variable {rows : List PRow}

/-! ## The integral -/

lemma expInt_int (q w : ℝ) : IntegrableOn (fun u : ℝ => exp (-(q * u))) (Ioc 0 w) := (by fun_prop : Continuous fun u : ℝ => exp (-(q * u))).integrableOn_Ioc

lemma const_int {w : ℝ} (hw : 0 ≤ w) (c : ℝ) : ∫ _ in Ioc 0 w, c = w * c := by
  rw [← intervalIntegral.integral_of_le hw, intervalIntegral.integral_const, sub_zero, smul_eq_mul]

lemma expInt_low {q w : ℝ} (hq : 0 ≤ q) (hw : 0 < w) : w * exp (-(q * w)) ≤ expInt q w := by
  rw [← const_int hw.le]
  exact setIntegral_mono_on (integrableOn_const measure_Ioc_lt_top.ne) (expInt_int q w) measurableSet_Ioc fun u hu => exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_left hu.2 hq])

lemma expInt_high {q w : ℝ} (hq : 0 ≤ q) (hw : 0 < w) : expInt q w ≤ w := by
  have := setIntegral_mono_on (expInt_int q w) (integrableOn_const (C := (1 : ℝ)) measure_Ioc_lt_top.ne) measurableSet_Ioc fun u hu => exp_le_one_iff.mpr (by nlinarith [mul_nonneg hq hu.1.le] : -(q * u) ≤ 0)
  rwa [const_int hw.le, mul_one] at this

lemma expInt_pos {q w : ℝ} (hq : 0 ≤ q) (hw : 0 < w) : 0 < expInt q w := (mul_pos hw (exp_pos _)).trans_le (expInt_low hq hw)

lemma expInt_mono {q w w' : ℝ} (h : w ≤ w') : expInt q w ≤ expInt q w' :=
  setIntegral_mono_set (expInt_int q w') (ae_of_all _ fun _ => (exp_pos _).le) (ae_of_all _ (Ioc_subset_Ioc_right h))

/-- `(1 + Z) e^(-Z) ≤ 1`: the integral is at least `w / (1 + q w)`. -/
lemma expInt_low' {q w : ℝ} (hq : 0 ≤ q) (hw : 0 < w) : w ≤ (1 + q * w) * expInt q w := by
  rcases hq.eq_or_lt with rfl | hq
  · unfold expInt; simp [hw.le]
  · rw [expInt_eq hq.ne' hw.le]
    have h := add_one_le_exp (q * w)
    have h2 : exp (-(q * w)) * exp (q * w) = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
    have h3 : exp (-(q * w)) * (q * w + 1) ≤ 1 := (mul_le_mul_of_nonneg_left h (exp_pos _).le).trans h2.le
    rw [mul_div_assoc', le_div_iff₀ hq]; nlinarith

/-- `∫ e^(q (w - u)) du` is at least `w (1 + q w / 2)`. -/
lemma expInt_grow {q w : ℝ} (hw : 0 < w) : w * (1 + q * w / 2) ≤ expInt q w * exp (q * w) := by
  have e : expInt q w * exp (q * w) = ∫ u in Ioc 0 w, exp (q * (w - u)) := by
    unfold expInt; rw [← integral_mul_const]; congr 1; funext u; rw [← exp_add]; congr 1; ring
  have e2 : w * (1 + q * w / 2) = ∫ u in Ioc 0 w, (1 + q * (w - u)) := by
    rw [← intervalIntegral.integral_of_le hw.le, intervalIntegral.integral_add (by simp) (by apply Continuous.intervalIntegrable; fun_prop), intervalIntegral.integral_const_mul, intervalIntegral.integral_sub (by simp) (by simp), integral_id, intervalIntegral.integral_const, intervalIntegral.integral_const]
    simp only [smul_eq_mul]; ring
  rw [e, e2]
  exact setIntegral_mono_on (by fun_prop : Continuous fun u : ℝ => 1 + q * (w - u)).integrableOn_Ioc (by fun_prop : Continuous fun u : ℝ => exp (q * (w - u))).integrableOn_Ioc measurableSet_Ioc fun u _ => by linarith [add_one_le_exp (q * (w - u))]

lemma log_le_sub {x : ℝ} (hx : 0 < x) : log x - x ≤ -1 := by linarith [log_le_sub_one_of_pos hx]

/-! ## The first bound -/

/-- What one row adds, but for its weight. -/
noncomputable def adds (b κ q : ℝ) (r : PRow) : ℝ := (if r.failed then log b + (b - 1) * log r.x + (κ - q * r.x ^ b) else 0) - exp κ * expInt q (r.x ^ b)

lemma WLik_adds (b κ q : ℝ) : WLik rows b κ q = (rows.map fun r => r.n * adds b κ q r).sum := rfl

/-- A failure: with `J` its integral, `log J - J`, and what is lost to `q`. -/
lemma adds_failed {b κ q : ℝ} (hq : 0 ≤ q) {r : PRow} (hx : 0 < r.x) (hf : r.failed = true) :
    adds b κ q r = log b - log r.x + (log (exp κ * expInt q (r.x ^ b)) - exp κ * expInt q (r.x ^ b)) + (log (r.x ^ b * exp (-(q * r.x ^ b))) - log (expInt q (r.x ^ b))) := by
  have w0 : 0 < r.x ^ b := rpow_pos_of_pos hx _
  have E := expInt_pos hq w0
  unfold adds; simp only [hf, ite_true]
  rw [log_mul (exp_pos _).ne' E.ne', log_exp, log_mul w0.ne' (exp_pos _).ne', log_exp, log_rpow hx]; ring

lemma adds_failed_le {b κ q : ℝ} (hq : 0 ≤ q) {r : PRow} (hx : 0 < r.x) (hf : r.failed = true) : adds b κ q r ≤ log b - 1 - log r.x := by
  have w0 : 0 < r.x ^ b := rpow_pos_of_pos hx _
  have E := expInt_pos hq w0
  rw [adds_failed hq hx hf]
  have h1 := log_le_sub (mul_pos (exp_pos κ) E)
  have h2 := log_le_log (mul_pos w0 (exp_pos _)) (expInt_low hq w0)
  linarith

lemma adds_running_le {b κ q : ℝ} (hq : 0 ≤ q) {r : PRow} (hx : 0 < r.x) (hf : r.failed = false) : adds b κ q r ≤ 0 := by
  unfold adds; simp only [hf, Bool.false_eq_true, ite_false, zero_sub]
  have := expInt_pos hq (rpow_pos_of_pos hx b)
  have := exp_pos κ
  linarith [mul_pos (exp_pos κ) (expInt_pos hq (rpow_pos_of_pos hx b))]

lemma row_pos (h : FromNew rows) {r : PRow} (hr : r ∈ rows) : 0 < r.x ∧ 0 < r.n := by
  have := h.1 r hr; exact ⟨this.1.trans_lt this.2.1, this.2.2⟩

/-- `Σ d y`. -/
noncomputable def sumDY (rows : List PRow) : ℝ := (rows.map fun r => if r.failed then r.n * log r.x else 0).sum

/-- **Theorem 23 (b)** of counts.rst, the first bound: `P(b) ≤ C + R (log b - 1)`, `C = -Σ d y`. -/
theorem promotion_weibull_bound_one (h : FromNew rows) (b κ : ℝ) {q : ℝ} (hq : 0 ≤ q) : WLik rows b κ q ≤ -sumDY rows + failWeight rows * (log b - 1) := by
  rw [WLik_adds]
  have e : -sumDY rows + failWeight rows * (log b - 1) = (rows.map fun r => if r.failed then r.n * (log b - 1 - log r.x) else 0).sum := by
    unfold sumDY failWeight
    clear h
    induction rows with
    | nil => simp
    | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; split_ifs <;> ring
  rw [e]
  refine List.sum_le_sum fun r hr => ?_
  obtain ⟨x0, n0⟩ := row_pos h hr
  by_cases hf : r.failed = true
  · simp only [hf, ite_true]; exact mul_le_mul_of_nonneg_left (adds_failed_le hq x0 hf) n0.le
  · simp only [Bool.not_eq_true] at hf
    simp only [hf, Bool.false_eq_true, ite_false]; exact mul_nonpos_of_nonneg_of_nonpos n0.le (adds_running_le hq x0 hf)

/-! ## The second bound -/

open Classical in
/-- `r`: the weight of the early failures, those with `y ≤ Y`. -/
noncomputable def earlyW (rows : List PRow) (Y : ℝ) : ℝ := (rows.map fun r => if r.failed = true ∧ log r.x ≤ Y then r.n else 0).sum
open Classical in
/-- `r_Y`: that of the failures at `Y`. -/
noncomputable def atW (rows : List PRow) (Y : ℝ) : ℝ := (rows.map fun r => if r.failed = true ∧ log r.x = Y then r.n else 0).sum
open Classical in
/-- `N`: that of the units with `y ≥ Y` that are not late failures. -/
noncomputable def stayW (rows : List PRow) (Y : ℝ) : ℝ := (rows.map fun r => if Y ≤ log r.x ∧ ¬(r.failed = true ∧ Y < log r.x) then r.n else 0).sum
open Classical in
/-- `D = Σ d (Y - y)` over the early failures. -/
noncomputable def lag (rows : List PRow) (Y : ℝ) : ℝ := (rows.map fun r => if r.failed = true ∧ log r.x ≤ Y then r.n * (Y - log r.x) else 0).sum

open Classical in
/-- **Theorem 23 (b)** of counts.rst, the second bound. `Y` is the log of a failure age. (That it is not the first makes `D > 0`.) -/
theorem promotion_weibull_bound_two (h : FromNew rows) {b : ℝ} (κ : ℝ) {q Y : ℝ} (hb : 0 < b) (hq : 0 ≤ q) (hY : ∃ r ∈ rows, r.failed = true ∧ log r.x = Y) :
    WLik rows b κ q ≤ -sumDY rows + failWeight rows * log b - b * lag rows Y + earlyW rows Y * log (earlyW rows Y / stayW rows Y) - earlyW rows Y + earlyW rows Y * log (earlyW rows Y / atW rows Y) - earlyW rows Y + atW rows Y - (failWeight rows - earlyW rows Y) := by
  set W := exp (b * Y) with hW
  have W0 : 0 < W := exp_pos _
  set K := exp κ * expInt q W with hK
  have E0 := expInt_pos hq W0
  have K0 : 0 < K := mul_pos (exp_pos _) E0
  have Z0 : 0 ≤ q * W := mul_nonneg hq W0.le
  have pw : ∀ r ∈ rows, r.x ^ b = exp (b * log r.x) := fun r hr => by rw [rpow_def_of_pos (row_pos h hr).1, mul_comm]
  -- `κ` by `K`
  have hκ : κ ≤ log K + log (1 + q * W) - b * Y := by
    have h1 := expInt_low' hq W0
    have h2 := log_le_log W0 h1
    rw [log_mul (by linarith) E0.ne', hW, log_exp] at h2
    rw [hK, log_mul (exp_pos _).ne' E0.ne', log_exp, hW]; linarith
  -- what each row adds at most
  set g : PRow → ℝ := fun r => (if r.failed = true ∧ Y < log r.x then r.n * (log b - 1 - log r.x) else 0) + (if r.failed = true ∧ log r.x ≤ Y then r.n * (log b - log r.x - b * (Y - log r.x) + log K + log (1 + q * W)) else 0) -
    (if r.failed = true ∧ log r.x = Y then r.n * (q * W) else 0) - (if Y ≤ log r.x ∧ ¬(r.failed = true ∧ Y < log r.x) then r.n * K else 0) with hg
  have each : ∀ r ∈ rows, r.n * adds b κ q r ≤ g r := fun r hr => by
    obtain ⟨x0, n0⟩ := row_pos h hr
    have w0 : 0 < r.x ^ b := rpow_pos_of_pos x0 _
    have J0 : 0 < exp κ * expInt q (r.x ^ b) := mul_pos (exp_pos _) (expInt_pos hq w0)
    have above : Y ≤ log r.x → K ≤ exp κ * expInt q (r.x ^ b) := fun hy => by
      refine mul_le_mul_of_nonneg_left (expInt_mono ?_) (exp_pos _).le
      rw [pw r hr]; exact exp_le_exp.mpr (mul_le_mul_of_nonneg_left hy hb.le)
    simp only [hg]
    by_cases hf : r.failed = true
    · rcases lt_trichotomy (log r.x) Y with hy | hy | hy
      · have e1 : ¬(Y < log r.x) := not_lt.mpr hy.le
        have e2 : ¬(Y ≤ log r.x) := not_le.mpr hy
        simp only [hf, e1, e2, hy.le, hy.ne, and_false, and_true, true_and, false_and, ite_true, ite_false, zero_add, sub_zero]
        refine mul_le_mul_of_nonneg_left ?_ n0.le
        unfold adds; simp only [hf, ite_true]
        nlinarith [mul_nonneg hq w0.le]
      · have ew : r.x ^ b = W := by rw [pw r hr, hy]
        simp only [hf, hy, lt_irrefl, le_refl, and_false, and_true, true_and, not_false_eq_true, ite_true, ite_false, zero_add]
        rw [← mul_sub, ← mul_sub]
        refine mul_le_mul_of_nonneg_left ?_ n0.le
        unfold adds; simp only [hf, ite_true]
        rw [ew, hy]; linarith
      · have e1 : ¬(log r.x ≤ Y) := not_le.mpr hy
        simp only [hf, hy, e1, hy.ne', hy.le, and_false, and_true, true_and, not_true_eq_false, ite_true, ite_false, add_zero, sub_zero]
        exact mul_le_mul_of_nonneg_left (adds_failed_le hq x0 hf) n0.le
    · simp only [Bool.not_eq_true] at hf
      simp only [hf, Bool.false_eq_true, false_and, not_false_eq_true, and_true, ite_false, zero_add, sub_zero, zero_sub]
      split_ifs with hy
      · rw [← mul_neg]
        refine mul_le_mul_of_nonneg_left ?_ n0.le
        unfold adds; simp only [hf, Bool.false_eq_true, ite_false, zero_sub]
        linarith [above hy]
      · rw [neg_zero]; exact mul_nonpos_of_nonneg_of_nonpos n0.le (adds_running_le hq x0 hf)
  have total : (rows.map g).sum = -sumDY rows + failWeight rows * log b - b * lag rows Y + earlyW rows Y * log K + earlyW rows Y * log (1 + q * W) - atW rows Y * (q * W) - stayW rows Y * K - (failWeight rows - earlyW rows Y) := by
    unfold sumDY failWeight lag earlyW atW stayW
    clear each hY pw h
    induction rows with
    | nil => simp
    | cons r rows ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih]
      simp only [hg]
      by_cases hf : r.failed = true
      · rcases le_or_gt (log r.x) Y with hy | hy
        · have e1 : ¬(Y < log r.x) := not_lt.mpr hy
          simp only [hf, e1, hy, and_false, and_true, true_and, not_false_eq_true, ite_true, ite_false]
          split_ifs <;> ring
        · have e1 : ¬(log r.x ≤ Y) := not_le.mpr hy
          simp only [hf, hy, e1, hy.ne', hy.le, and_false, and_true, true_and, not_true_eq_false, ite_true, ite_false]; ring
      · simp only [Bool.not_eq_true] at hf
        simp only [hf, Bool.false_eq_true, false_and, not_false_eq_true, and_true, ite_false]
        split_ifs <;> ring
  rw [WLik_adds]
  refine (List.sum_le_sum each).trans ?_
  rw [total]
  -- the weights
  obtain ⟨r0, hr0, hf0, hy0⟩ := hY
  have n0 := (row_pos h hr0).2
  have part : ∀ (P : PRow → Prop) [DecidablePred P], P r0 → 0 < (rows.map fun r => if P r then r.n else 0).sum := fun P _ hP => by
    have nn : ∀ y ∈ rows.map fun r => if P r then r.n else 0, 0 ≤ y := fun y hy => by
      obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy
      split_ifs <;> [exact (row_pos h hs).2.le; exact le_rfl]
    have := List.single_le_sum nn _ (List.mem_map_of_mem (f := fun r : PRow => if P r then r.n else 0) hr0)
    simp only [hP, ite_true] at this
    exact n0.trans_le this
  have rE : 0 < earlyW rows Y := part (fun r => r.failed = true ∧ log r.x ≤ Y) ⟨hf0, hy0.le⟩
  have rA : 0 < atW rows Y := part (fun r => r.failed = true ∧ log r.x = Y) ⟨hf0, hy0⟩
  have rN : 0 < stayW rows Y := part (fun r => Y ≤ log r.x ∧ ¬(r.failed = true ∧ Y < log r.x)) ⟨hy0.ge, fun h => absurd h.2 (by rw [hy0]; exact lt_irrefl _)⟩
  -- two sums that are highest in the middle
  have peak : ∀ r N K : ℝ, 0 < r → 0 < N → 0 < K → r * log K - N * K ≤ r * log (r / N) - r := fun r N K hr hN hK => by
    have h1 := log_le_sub_one_of_pos (div_pos hK (div_pos hr hN))
    rw [log_div hK.ne' (div_pos hr hN).ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hr.le
    have e : r * (K / (r / N) - 1) = N * K - r := by field_simp
    rw [e] at h2; linarith
  have p1 := peak _ _ K rE rN K0
  have p2 := peak _ _ (1 + q * W) rE rA (by linarith)
  linarith

open Classical in
/-- The page's `D` is above 0 if some failure is before `Y`. -/
lemma lag_pos (h : FromNew rows) {Y : ℝ} (hY : ∃ r ∈ rows, r.failed = true ∧ log r.x < Y) : 0 < lag rows Y := by
  obtain ⟨r0, hr0, hf0, hy0⟩ := hY
  have nn : ∀ y ∈ rows.map fun r => if r.failed = true ∧ log r.x ≤ Y then r.n * (Y - log r.x) else 0, 0 ≤ y := fun y hy => by
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy
    split_ifs with h1 <;> [exact mul_nonneg (row_pos h hs).2.le (sub_nonneg.mpr h1.2); exact le_rfl]
  have := List.single_le_sum nn _ (List.mem_map_of_mem (f := fun r : PRow => if r.failed = true ∧ log r.x ≤ Y then r.n * (Y - log r.x) else 0) hr0)
  simp only [hf0, hy0.le, and_self, ite_true] at this
  exact (mul_pos (row_pos h hr0).2 (sub_pos.mpr hy0)).trans_le this

/-- **Theorem 23 (b)** of counts.rst: at a small shape and at a large one the log-likelihood is below any number, whatever the other parameters. -/
theorem promotion_weibull_ends (h : FromNew rows) (h2 : ∃ r ∈ rows, ∃ r' ∈ rows, r.failed = true ∧ r'.failed = true ∧ r.x < r'.x) (c : ℝ) :
    ∃ b0 b1 : ℝ, 0 < b0 ∧ ∀ b κ q, 0 < b → 0 ≤ q → (b < b0 ∨ b1 < b) → WLik rows b κ q < c := by
  obtain ⟨r, hr, r', hr', hf, hf', hx⟩ := h2
  have R := failWeight_pos h ⟨r, hr, hf⟩
  have D := lag_pos h (Y := log r'.x) ⟨r, hr, hf, log_lt_log (row_pos h hr).1 hx⟩
  -- a small shape
  have t0 : Tendsto (fun b : ℝ => -sumDY rows + failWeight rows * (log b - 1)) (𝓝[>] 0) atBot :=
    tendsto_atBot_add_const_left _ _ ((tendsto_atBot_add_const_right _ (-1) tendsto_log_nhdsGT_zero).const_mul_atBot R)
  obtain ⟨b0, hb0, hlow⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (t0.eventually_lt_atBot c)
  -- a large one
  set A := -sumDY rows + earlyW rows (log r'.x) * log (earlyW rows (log r'.x) / stayW rows (log r'.x)) - earlyW rows (log r'.x) + earlyW rows (log r'.x) * log (earlyW rows (log r'.x) / atW rows (log r'.x)) - earlyW rows (log r'.x) + atW rows (log r'.x) - (failWeight rows - earlyW rows (log r'.x)) with hA
  have t1 : Tendsto (fun b : ℝ => A + b * (failWeight rows * (log b / b) - lag rows (log r'.x))) atTop atBot := by
    have h1 : Tendsto (fun b : ℝ => failWeight rows * (log b / b) - lag rows (log r'.x)) atTop (𝓝 (failWeight rows * 0 - lag rows (log r'.x))) := by
      have := (Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero)
      exact (this.const_mul _).sub_const _
    rw [mul_zero, zero_sub] at h1
    exact tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_neg (neg_lt_zero.mpr D) h1)
  obtain ⟨b1, hhigh⟩ := eventually_atTop.mp ((t1.eventually_lt_atBot c).and (eventually_gt_atTop 0))
  refine ⟨b0, b1, hb0, fun b κ q hb hq hside => ?_⟩
  rcases hside with hs | hs
  · exact (promotion_weibull_bound_one h b κ hq).trans_lt (hlow ⟨hb, hs⟩)
  · refine (promotion_weibull_bound_two h κ hb hq ⟨r', hr', hf', rfl⟩).trans_lt ?_
    have := (hhigh b hs.le).1
    have e : b * (failWeight rows * (log b / b) - lag rows (log r'.x)) = failWeight rows * log b - b * lag rows (log r'.x) := by field_simp
    rw [e, hA] at this; linarith

end Surpyval.PromotionWeibullEnds

#print axioms Surpyval.PromotionWeibullEnds.promotion_weibull_bound_one
#print axioms Surpyval.PromotionWeibullEnds.promotion_weibull_bound_two
#print axioms Surpyval.PromotionWeibullEnds.promotion_weibull_ends
