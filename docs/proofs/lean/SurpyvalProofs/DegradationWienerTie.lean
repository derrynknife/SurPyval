import SurpyvalProofs.DegradationWienerPeaks

/-!
# A Wiener process with one covariate: two best answers

The last sentence of Theorem 9 of `degradation_joint.rst`: two peaks can be equally good, and the best. The data are the page's,
with a number `u` for the last increment. For `u = 12` the lowest `S` is before the clock `5 log (5 / 4)` and for `u = 60` past it,
so for some `u` between them it is as low on both sides.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationWienerTie

open Surpyval.DegradationWiener Surpyval.DegradationWienerPeaks Surpyval.DegradationDirections

/-- The increments. -/
def tieY (u : ℝ) : Fin 5 → ℝ := ![0.4, 0.2, 0.3, 0.6, u]

/-- `S` at the clock `g = 5 log r`. -/
noncomputable def tieS (u r : ℝ) : ℝ := 0.08 / r ^ 17 + 0.049 * r ^ 8 + 0.18 * r ^ 3 + u ^ 2 / 10 / r ^ 2
  - (u + 1.5) ^ 2 / (2 * r ^ 17 + 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2)

lemma tie_left (u : ℝ) {r : ℝ} (hr : 0 < r) : left (tieY u) exampleT (centred exampleZ) (one (5 * log r)) = tieS u r := by
  have hp : ∀ n : ℕ, exp (n * log r) = r ^ n := fun n => by rw [mul_comm, exp_mul, exp_log hr, rpow_natCast]
  have hc : ∀ j, one (5 * log r) ⬝ᵥ centred exampleZ j = (5 * exampleZ j 0 - 8) * log r := by
    intro j
    have h : ∑ i, exampleZ i 0 = 8 := by
      simp [Fin.sum_univ_five, exampleZ, one]; norm_num
    rw [one_dot, centred, Pi.sub_apply, Pi.smul_apply, Finset.sum_apply, h, Fintype.card_fin, smul_eq_mul]
    push_cast; ring
  have h17 : exp (17 * log r) = r ^ 17 := by simpa using hp 17
  have h8 : exp (8 * log r) = r ^ 8 := by simpa using hp 8
  have h3 : exp (3 * log r) = r ^ 3 := by simpa using hp 3
  have h2 : exp (2 * log r) = r ^ 2 := by simpa using hp 2
  simp only [left, squares, expSum, allTime, onClock, hc, Fin.sum_univ_five, total, tieS]
  simp only [tieY, exampleT, exampleZ, one, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  have n1 : (5 * (5:ℝ) - 8) = 17 := by norm_num
  have n2 : (5 * (0:ℝ) - 8) = -8 := by norm_num
  have n3 : (5 * (1:ℝ) - 8) = -3 := by norm_num
  have n4 : (5 * (2:ℝ) - 8) = 2 := by norm_num
  simp only [n1, n2, n3, n4, neg_mul, neg_neg, Real.exp_neg, h17, h8, h3, h2]
  congr 1
  · field_simp; ring
  · congr 1
    · ring
    · field_simp; ring

/-- `S` over a stretch is at least a number from its two ends. -/
lemma tie_ge (u : ℝ) {p q r : ℝ} (hp : 0 < p) (h1 : p ≤ r) (h2 : r ≤ q) :
    0.08 / q ^ 17 + 0.049 * p ^ 8 + 0.18 * p ^ 3 + u ^ 2 / 10 / q ^ 2
      - (u + 1.5) ^ 2 / (2 * p ^ 17 + 11 / q ^ 8 + 2 / q ^ 3 + 10 * p ^ 2) ≤ tieS u r := by
  have hr : 0 < r := hp.trans_le h1
  have hq : 0 < q := hr.trans_le h2
  unfold tieS
  gcongr

/-- With `u = 12` nothing past `5 / 4` is as low as `S` at `13 / 12`. -/
lemma tie_low {r : ℝ} (h1 : 5 / 4 ≤ r) (h2 : r ≤ 3) : tieS 12 (13 / 12) < tieS 12 r := by
  rcases le_total r (57 / 40) with h | h
  · refine lt_of_lt_of_le ?_ (tie_ge 12 (by norm_num) h1 h); unfold tieS; norm_num
  rcases le_total r (347 / 200) with h' | h'
  · refine lt_of_lt_of_le ?_ (tie_ge 12 (by norm_num) h h'); unfold tieS; norm_num
  · refine lt_of_lt_of_le ?_ (tie_ge 12 (by norm_num) h' h2); unfold tieS; norm_num

/-- With `u = 60` nothing between 1 and `5 / 4` is as low as `S` at 2. -/
lemma tie_high {r : ℝ} (h1 : 1 ≤ r) (h2 : r ≤ 5 / 4) : tieS 60 2 < tieS 60 r := by
  rcases le_total r (217 / 200) with h | h
  · refine lt_of_lt_of_le ?_ (tie_ge 60 (by norm_num) h1 h); unfold tieS; norm_num
  rcases le_total r (233 / 200) with h' | h'
  · refine lt_of_lt_of_le ?_ (tie_ge 60 (by norm_num) h h'); unfold tieS; norm_num
  · refine lt_of_lt_of_le ?_ (tie_ge 60 (by norm_num) h' h2); unfold tieS; norm_num

/-- For every `u` between, `S` at `13 / 12` is lower than anywhere before 1 or past 3, and than at `5 / 4`. -/
lemma tie_outside {u r : ℝ} (hu1 : 12 ≤ u) (hu2 : u ≤ 60) (hr : 0 < r) (h : r ≤ 1 ∨ 3 ≤ r ∨ r = 5 / 4) :
    tieS u (13 / 12) < tieS u r := by
  have h0 : tieS u (13 / 12) ≤ 0.35 + u ^ 2 * (0.08521) - (u + 1.5) ^ 2 * 0.0371 := by
    unfold tieS
    have e1 : (0.0371 : ℝ) ≤ 1 / (2 * (13 / 12 : ℝ) ^ 17 + 11 / (13 / 12) ^ 8 + 2 / (13 / 12) ^ 3 + 10 * (13 / 12) ^ 2) := by
      norm_num
    have e2 := mul_le_mul_of_nonneg_left e1 (sq_nonneg (u + 1.5))
    rw [mul_one_div] at e2
    have e3 : u ^ 2 / 10 / (13 / 12 : ℝ) ^ 2 ≤ u ^ 2 * 0.08521 := by
      rw [div_div, div_le_iff₀ (by norm_num)]; nlinarith [sq_nonneg u]
    have e4 : (0.08 : ℝ) / (13 / 12) ^ 17 + 0.049 * (13 / 12) ^ 8 + 0.18 * (13 / 12) ^ 3 ≤ 0.35 := by norm_num
    linarith
  refine h0.trans_lt ?_
  -- the parts of `S` that are left out are above 0
  have hrest : ∀ c : ℝ, 0 < c → c ≤ 2 * r ^ 17 + 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2 →
      u ^ 2 / 10 / r ^ 2 + 0.049 * r ^ 8 - (u + 1.5) ^ 2 / c ≤ tieS u r := by
    intro c hc hle
    unfold tieS
    have e1 : (u + 1.5) ^ 2 / (2 * r ^ 17 + 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2) ≤ (u + 1.5) ^ 2 / c := by gcongr
    have e2 : 0 ≤ 0.08 / r ^ 17 := by positivity
    have e3 : 0 ≤ 0.18 * r ^ 3 := by positivity
    linarith
  rcases h with h | h | rfl
  · rcases le_total r (9 / 10) with h' | h'
    · have e1 : (25 : ℝ) ≤ 2 * r ^ 17 + 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2 := by
        have e2 : (25 : ℝ) ≤ 11 / r ^ 8 := by
          calc (25 : ℝ) ≤ 11 / (9 / 10) ^ 8 := by norm_num
            _ ≤ _ := by gcongr
        have : 0 ≤ 2 * r ^ 17 + 2 / r ^ 3 + 10 * r ^ 2 := by positivity
        linarith
      refine lt_of_lt_of_le ?_ (hrest 25 (by norm_num) e1)
      have e2 : u ^ 2 * 0.12 ≤ u ^ 2 / 10 / r ^ 2 := by
        rw [div_div, le_div_iff₀ (by positivity)]
        have : r ^ 2 ≤ 81 / 100 := by nlinarith
        nlinarith [mul_le_mul_of_nonneg_left this (sq_nonneg u)]
      have e3 : 0 ≤ 0.049 * r ^ 8 := by positivity
      nlinarith
    · have e1 : (21.4 : ℝ) ≤ 2 * r ^ 17 + 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2 := by
        calc (21.4 : ℝ) ≤ 2 * (9 / 10 : ℝ) ^ 17 + 11 / 1 ^ 8 + 2 / 1 ^ 3 + 10 * (9 / 10) ^ 2 := by norm_num
          _ ≤ _ := by gcongr
      refine lt_of_lt_of_le ?_ (hrest 21.4 (by norm_num) e1)
      have e2 : u ^ 2 / 10 ≤ u ^ 2 / 10 / r ^ 2 := by
        rw [le_div_iff₀ (by positivity)]
        have : r ^ 2 ≤ 1 := by nlinarith
        nlinarith [mul_le_mul_of_nonneg_left this (sq_nonneg u)]
      have e3 : 0 ≤ 0.049 * r ^ 8 := by positivity
      have e4 : (u + 1.5) ^ 2 / 21.4 ≤ (u + 1.5) ^ 2 * 0.04673 := by
        rw [div_le_iff₀ (by norm_num)]; nlinarith [sq_nonneg (u + 1.5)]
      nlinarith
  · have e1 : (10000 : ℝ) ≤ 2 * r ^ 17 + 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2 := by
      have e2 : (10000 : ℝ) ≤ 2 * r ^ 17 := by
        calc (10000 : ℝ) ≤ 2 * 3 ^ 17 := by norm_num
          _ ≤ _ := by gcongr
      have : 0 ≤ 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2 := by positivity
      linarith
    refine lt_of_lt_of_le ?_ (hrest 10000 (by norm_num) e1)
    have e2 : (321 : ℝ) ≤ 0.049 * r ^ 8 := by
      calc (321 : ℝ) ≤ 0.049 * 3 ^ 8 := by norm_num
        _ ≤ _ := by gcongr
    have e3 : 0 ≤ u ^ 2 / 10 / r ^ 2 := by positivity
    nlinarith
  · refine lt_of_lt_of_le ?_ (hrest 100 (by norm_num) (by norm_num))
    norm_num
    nlinarith

lemma tie_continuous : Continuous fun q : ℝ × ℝ => tieS q.1 (exp q.2) := by
  unfold tieS
  have h : ∀ n : ℕ, Continuous fun q : ℝ × ℝ => exp q.2 ^ n := fun n => by fun_prop
  have h0 : ∀ (n : ℕ) (q : ℝ × ℝ), exp q.2 ^ n ≠ 0 := fun n q => (pow_pos (exp_pos _) n).ne'
  have hd : Continuous fun q : ℝ × ℝ => 2 * exp q.2 ^ 17 + 11 / exp q.2 ^ 8 + 2 / exp q.2 ^ 3 + 10 * exp q.2 ^ 2 :=
    (((continuous_const.mul (h 17)).add (continuous_const.div (h 8) (h0 8))).add
      (continuous_const.div (h 3) (h0 3))).add (continuous_const.mul (h 2))
  have h1 : Continuous fun q : ℝ × ℝ => q.1 ^ 2 / 10 := by fun_prop
  have h2 : Continuous fun q : ℝ × ℝ => (q.1 + 1.5) ^ 2 := by fun_prop
  exact ((((continuous_const.div (h 17) (h0 17)).add (continuous_const.mul (h 8))).add (continuous_const.mul (h 3))).add
    (h1.div (h 2) (h0 2))).sub (h2.div hd fun q => by positivity)

/-- **Theorem 9, two that are equally good** of degradation_joint.rst. With one covariate two different answers can both be the
best ones. -/
theorem wiener_two_best : ∃ u : ℝ, ∃ p p' : ℝ × ℝ × (Fin 1 → ℝ), p ≠ p' ∧
    IsWienerBest (tieY u) exampleT exampleZ p.1 p.2.1 p.2.2 ∧ IsWienerBest (tieY u) exampleT exampleZ p'.1 p'.2.1 p'.2.2 := by
  have ht : ∀ j, 0 < exampleT j := by intro j; fin_cases j <;> simp [exampleT]
  let f : ℝ → ℝ → ℝ := fun u x => tieS u (exp x)
  have hf : Continuous ↿f := tie_continuous
  let K₁ := Icc (0 : ℝ) (log (5 / 4))
  let K₂ := Icc (log (5 / 4)) (log 3)
  have hl1 : (0 : ℝ) < log (5 / 4) := log_pos (by norm_num)
  have hl2 : log (5 / 4) < log 3 := log_lt_log (by norm_num) (by norm_num)
  have m1 := (isCompact_Icc (a := (0 : ℝ)) (b := log (5 / 4))).continuous_sInf hf
  have m2 := (isCompact_Icc (a := log (5 / 4)) (b := log 3)).continuous_sInf hf
  have low : ∀ (K : Set ℝ), IsCompact K → K.Nonempty → ∀ u, ∃ x ∈ K, f u x = sInf (f u '' K) ∧ ∀ x' ∈ K, f u x ≤ f u x' := by
    intro K hK hne u
    have hc : ContinuousOn (f u) K := (hf.comp (continuous_const.prodMk continuous_id)).continuousOn
    obtain ⟨x, hx, hmin⟩ := hK.exists_isMinOn hne hc
    refine ⟨x, hx, ?_, fun x' hx' => hmin hx'⟩
    refine le_antisymm (le_csInf (hne.image _) ?_) (csInf_le ⟨f u x, ?_⟩ ⟨x, hx, rfl⟩)
    · rintro _ ⟨x', hx', rfl⟩; exact hmin hx'
    · rintro _ ⟨x', hx', rfl⟩; exact hmin hx'
  have low1 := low K₁ isCompact_Icc ⟨0, le_rfl, hl1.le⟩
  have low2 := low K₂ isCompact_Icc ⟨log 3, hl2.le, le_rfl⟩
  have e13 : log (13 / 12) ∈ K₁ := ⟨(log_pos (by norm_num)).le, (log_lt_log (by norm_num) (by norm_num)).le⟩
  have at13 : ∀ u, f u (log (13 / 12)) = tieS u (13 / 12) := fun u => by simp only [f]; rw [exp_log (by norm_num)]
  have in1 : ∀ x ∈ K₁, 1 ≤ exp x ∧ exp x ≤ 5 / 4 := fun x hx =>
    ⟨one_le_exp hx.1, by rw [← exp_log (show (0 : ℝ) < 5 / 4 by norm_num)]; exact exp_le_exp.2 hx.2⟩
  have in2 : ∀ x ∈ K₂, 5 / 4 ≤ exp x ∧ exp x ≤ 3 := fun x hx =>
    ⟨by rw [← exp_log (show (0 : ℝ) < 5 / 4 by norm_num)]; exact exp_le_exp.2 hx.1,
      by rw [← exp_log (show (0 : ℝ) < 3 by norm_num)]; exact exp_le_exp.2 hx.2⟩
  -- as low on both sides
  obtain ⟨u, hu, hD⟩ : ∃ u ∈ Icc (12 : ℝ) 60, sInf (f u '' K₂) - sInf (f u '' K₁) = 0 := by
    have hc : ContinuousOn (fun u => sInf (f u '' K₂) - sInf (f u '' K₁)) (Icc 12 60) := (m2.sub m1).continuousOn
    have h1 : 0 ≤ sInf (f 12 '' K₂) - sInf (f 12 '' K₁) := by
      obtain ⟨x, hx, e, -⟩ := low2 12
      obtain ⟨x', -, e', h'⟩ := low1 12
      rw [← e, ← e']
      have h2 := h' _ e13
      have h3 := tie_low (in2 x hx).1 (in2 x hx).2
      rw [at13] at h2
      have h4 : f 12 x = tieS 12 (exp x) := rfl
      linarith
    have h2 : sInf (f 60 '' K₂) - sInf (f 60 '' K₁) ≤ 0 := by
      obtain ⟨x, -, e, h'⟩ := low2 60
      obtain ⟨x', hx', e', -⟩ := low1 60
      rw [← e, ← e']
      have h2 := h' (log 2) ⟨(log_lt_log (by norm_num) (by norm_num)).le, (log_lt_log (by norm_num) (by norm_num)).le⟩
      have h3 := tie_high (in1 x' hx').1 (in1 x' hx').2
      have h4 : f 60 (log 2) = tieS 60 2 := by simp only [f]; rw [exp_log (by norm_num)]
      have h5 : f 60 x' = tieS 60 (exp x') := rfl
      linarith
    obtain ⟨u, hu, h⟩ := intermediate_value_Icc' (by norm_num : (12 : ℝ) ≤ 60) hc ⟨h2, h1⟩
    exact ⟨u, hu, h⟩
  obtain ⟨x₁, hx₁, e₁, h₁⟩ := low1 u
  obtain ⟨x₂, hx₂, e₂, h₂⟩ := low2 u
  have heq : f u x₁ = f u x₂ := by rw [e₁, e₂]; linarith
  have h13 : f u x₁ ≤ tieS u (13 / 12) := by rw [← at13]; exact h₁ _ e13
  -- lowest of all
  have hall : ∀ x, f u x₁ ≤ f u x := by
    intro x
    rcases le_total x 0 with hx | hx
    · exact h13.trans (tie_outside hu.1 hu.2 (exp_pos x) (Or.inl (exp_le_one_iff.2 hx))).le
    rcases le_total x (log (5 / 4)) with hx' | hx'
    · exact h₁ x ⟨hx, hx'⟩
    rcases le_total x (log 3) with hx'' | hx''
    · rw [heq]; exact h₂ x ⟨hx', hx''⟩
    · refine h13.trans (tie_outside hu.1 hu.2 (exp_pos x) (Or.inr (Or.inl ?_))).le
      rw [← exp_log (show (0 : ℝ) < 3 by norm_num)]; exact exp_le_exp.2 hx''
  have hne : x₁ ≠ x₂ := by
    intro h
    have e : x₁ = log (5 / 4) := le_antisymm hx₁.2 (by rw [h]; exact hx₂.1)
    have h3 := tie_outside hu.1 hu.2 (show (0 : ℝ) < 5 / 4 by norm_num) (Or.inr (Or.inr rfl))
    have h4 : f u x₁ = tieS u (5 / 4) := by rw [e]; simp only [f]; rw [exp_log (by norm_num)]
    linarith
  have hleft : ∀ g : Fin 1 → ℝ, left (tieY u) exampleT (centred exampleZ) g = f u (g 0 / 5) := by
    intro g
    have := tie_left u (exp_pos (g 0 / 5))
    rw [log_exp, mul_div_cancel₀ _ (by norm_num : (5 : ℝ) ≠ 0), one_eta] at this
    exact this
  -- `S` is never 0
  have hS : ∀ g, 0 < left (tieY u) exampleT (centred exampleZ) g := by
    intro g
    refine lt_of_le_of_ne (left_nonneg ht g) fun h => ?_
    rw [left_eq ht] at h
    have h5 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => div_nonneg (sq_nonneg _) (onClock_pos ht g j).le).mp h.symm
    have h6 : ∀ j, tieY u j = total (tieY u) / allTime exampleT (centred exampleZ) g * onClock exampleT (centred exampleZ) g j := by
      intro j
      have := (div_eq_zero_iff.mp (h5 j (Finset.mem_univ j))).resolve_right (onClock_pos ht g j).ne'
      exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
    have e1 := h6 1
    have e2 := h6 2
    have e3 : onClock exampleT (centred exampleZ) g 2 = 10 * onClock exampleT (centred exampleZ) g 1 := by
      simp [onClock, exampleT, centred, exampleZ]
    rw [e3] at e2
    simp only [tieY, Matrix.cons_val_one, Matrix.cons_val] at e1 e2
    norm_num at e1 e2
    linarith
  have hn : (0 : ℝ) < Fintype.card (Fin 5) := by simp
  have hbest : ∀ x, f u x = f u x₁ → IsWienerBest (tieY u) exampleT exampleZ (onCurve (tieY u) exampleT exampleZ (one (5 * x))).1
      (onCurve (tieY u) exampleT exampleZ (one (5 * x))).2.1 (onCurve (tieY u) exampleT exampleZ (one (5 * x))).2.2 := by
    intro x hx
    refine ⟨div_pos (div_pos (hS _) hn) (shift_pos _), fun mu v g hv => ?_⟩
    have h1 : wienerLogLik (tieY u) exampleT exampleZ mu v g ≤ wienerLogLik (tieY u) exampleT exampleZ
        (onCurve (tieY u) exampleT exampleZ g).1 (onCurve (tieY u) exampleT exampleZ g).2.1 g := by
      by_cases h : (mu, v, g) = onCurve (tieY u) exampleT exampleZ g
      · have a := congrArg Prod.fst h
        have b := congrArg (fun p => p.2.1) h
        simp only at a b
        rw [← a, ← b]
      · exact (below_curve ht (hS g) hv h).le
    refine h1.trans (not_lt.1 fun h => ?_)
    have h2 := (curve_lt ht (hS _) (hS _)).1 h
    rw [hleft, hleft] at h2
    have e : (one (5 * x)) 0 / 5 = x := by simp [one]
    rw [e, hx] at h2
    exact absurd (hall _) (not_le.2 h2)
  refine ⟨u, _, _, fun h => hne ?_, hbest x₁ rfl, hbest x₂ heq.symm⟩
  have := congrFun (congrArg (fun p => p.2.2) h) 0
  simp only [onCurve, one] at this
  linarith

end Surpyval.DegradationWienerTie

#print axioms Surpyval.DegradationWienerTie.wiener_two_best
