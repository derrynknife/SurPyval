import SurpyvalProofs.AdditiveWeibullShapes

/-!
# When there is a highest point

**Theorems 5, 10, 14 (a), 15 (a), 15 (b) and 16** of `docs/proofs/additive_weibull.rst`.

`WeibullBest D` and `GompertzBest D`: some member has the highest log-likelihood of all, over every shape, scale and coefficient. The number `xb` at which `t` is counted is any
above 0; the page takes the last of all ages.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWeibullHighest

open Surpyval.AdditiveDefinitions Surpyval.AdditiveWeibullData Surpyval.AdditiveWeibullFar Surpyval.AdditiveWeibullShapes

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ} {D : WatchData ι p}

/-- Some member with a shape in `Sh` has the highest log-likelihood of all of them. -/
def BestOver (D : WatchData ι p) (fam : ℝ → ℝ → Base) (Sh : Set ℝ) : Prop :=
  ∃ s ∈ Sh, ∃ t, 0 < t ∧ ∃ β, D.Finite (fam s t) β ∧ ∀ s' ∈ Sh, ∀ t', 0 < t' → ∀ β', D.Finite (fam s' t') β' → D.logLik (fam s' t') β' ≤ D.logLik (fam s t) β

/-- A Weibull baseline has a highest point. -/
def WeibullBest (D : WatchData ι p) (xb : ℝ) : Prop := BestOver D (weib xb) (Ioi 0)

/-- A Gompertz baseline has a highest point. -/
def GompertzBest (D : WatchData ι p) (xb : ℝ) : Prop := BestOver D (gomp xb) univ

/-- The log-likelihood has no upper limit. -/
def NoLimit (D : WatchData ι p) (fam : ℝ → ℝ → Base) (Sh : Set ℝ) : Prop :=
  ∀ M : ℝ, ∃ s ∈ Sh, ∃ t, 0 < t ∧ ∃ β, D.Finite (fam s t) β ∧ M < D.logLik (fam s t) β

/-- Without coefficients every member has a log-likelihood. -/
lemma finite_zero (hD : D.Legal) {B : Base} (g : Good B) : D.Finite B 0 := by
  refine ⟨fun i => ⟨?_, ?_, ?_⟩, fun i _ => ?_⟩
  · simpa [WatchData.haz] using (g.haz_pos _ (hD.x_pos i)).le
  · simpa [WatchData.cumAt] using g.cum_nonneg (hD.x_pos i).le
  · simpa [WatchData.cumAt] using g.cum_nonneg (hD.e_nonneg i)
  · simpa [WatchData.haz] using g.haz_pos _ (hD.x_pos i)

/-! ### The two families over a closed range -/

lemma weib_range {xb lo hi : ℝ} (hxb : 0 < xb) (hlo : 0 < lo) : Range (weib xb) (fun s x => s * (x / xb) ^ s / x) (fun s x => (x / xb) ^ s) lo hi where
  good s hs t ht := weib_good hxb (hlo.trans_le hs.1) ht
  mono s hs t ht := by
    rcases le_total 1 s with h | h
    · exact Or.inl (weib_rises hxb h ht)
    · exact Or.inr (weib_falls hxb (hlo.trans_le hs.1) h ht)
  haz _ _ _ _ _ := rfl
  cum _ _ _ _ _ := rfl
  contA x hx := by
    have : ContinuousOn (fun s : ℝ => (x / xb) ^ s) (Icc lo hi) := (Real.continuous_const_rpow (div_pos hx hxb).ne').continuousOn
    exact (continuousOn_id.mul this).div_const x
  contC x hx := by
    rcases hx.eq_or_lt with h | h
    · refine (continuousOn_const (c := (0 : ℝ))).congr fun s hs => ?_
      rw [← h, zero_div, zero_rpow (hlo.trans_le hs.1).ne']
    · exact (Real.continuous_const_rpow (div_pos h hxb).ne').continuousOn

/-- `(e ^ (a x) - 1) / a`, and `x` at `a = 0`. -/
noncomputable def grow (a x : ℝ) : ℝ := if a = 0 then x else (exp (a * x) - 1) / a

lemma grow_cont (x : ℝ) : Continuous fun a => grow a x := by
  have e : (fun a => grow a x) = dslope (fun a => exp (a * x)) 0 := by
    funext a
    by_cases h : a = 0
    · subst h
      rw [dslope_same, grow, if_pos rfl]
      have : HasDerivAt (fun a : ℝ => exp (a * x)) (exp (0 * x) * (1 * x)) 0 := ((hasDerivAt_id (0 : ℝ)).mul_const x).exp
      rw [this.deriv]; simp
    · rw [dslope_of_ne _ h, slope_def_field, grow, if_neg h]; simp
  rw [e]
  have d : Differentiable ℝ fun a : ℝ => exp (a * x) := by fun_prop
  refine continuous_iff_continuousAt.2 fun a => ?_
  by_cases h : a = 0
  · subst h; exact continuousAt_dslope_same.2 d.differentiableAt
  · exact (continuousAt_dslope_of_ne h).2 d.continuous.continuousAt

lemma grow_pos {a x : ℝ} (hx : 0 < x) : 0 < grow a x := by
  rw [grow]; split_ifs with h
  · exact hx
  · have := gomp_denom hx h
    rw [← inv_pos, inv_div]; exact this

lemma gomp_haz_eq {xb a t : ℝ} (x : ℝ) : (gomp xb a t).haz x = t * (exp (a * x) / grow a xb) := by
  by_cases h : a = 0
  · simp [gomp, grow, h, div_eq_mul_inv]
  · simp only [gomp, grow, if_neg h]; rw [div_div_eq_mul_div]; ring

lemma gomp_cum_eq {xb a t : ℝ} (x : ℝ) : (gomp xb a t).cum x = t * (grow a x / grow a xb) := by
  by_cases h : a = 0
  · simp [gomp, grow, h, mul_div_assoc]
  · simp only [gomp, grow, if_neg h]; rw [div_div_div_cancel_right₀ h]

lemma gomp_range {xb lo hi : ℝ} (hxb : 0 < xb) : Range (gomp xb) (fun a x => exp (a * x) / grow a xb) (fun a x => grow a x / grow a xb) lo hi where
  good a _ t ht := gomp_good hxb ht
  mono a _ t ht := by
    rcases le_total 0 a with h | h
    · exact Or.inl (gomp_rises hxb h ht)
    · exact Or.inr (gomp_falls hxb h ht)
  haz _ _ _ x _ := gomp_haz_eq x
  cum _ _ _ x _ := gomp_cum_eq x
  contA x _ := by
    have h : Continuous fun a : ℝ => exp (a * x) := by fun_prop
    exact (h.div (grow_cont xb) fun a => (grow_pos hxb).ne').continuousOn
  contC x _ := ((grow_cont x).div (grow_cont xb) fun a => (grow_pos hxb).ne').continuousOn

/-! ### The ceilings go to minus infinity -/

/-- A line that falls is below a log in the end. -/
lemma line_beats_log {R N c : ℝ} (C M : ℝ) (hR : 0 < R) (hN : 0 ≤ N) (hc : 0 < c) : ∃ S, 1 ≤ S ∧ ∀ s, S ≤ s → C - R * s + max 0 (N * log (s * c) - N) < M := by
  set K := N * |log (c * (2 * (N + 1)) / R)| with hK
  have K0 : 0 ≤ K := by positivity
  refine ⟨max 1 (2 * (|C| + |M| + K + 1) / R), le_max_left _ _, fun s hs => ?_⟩
  have s1 : 1 ≤ s := (le_max_left _ _).trans hs
  have s2 : 2 * (|C| + |M| + K + 1) ≤ R * s := by rw [mul_comm R]; exact (div_le_iff₀ hR).1 ((le_max_right _ _).trans hs)
  have a := log_le_sub_one_of_pos (show 0 < R / (2 * (N + 1)) * s by positivity)
  have e : log (s * c) = log (R / (2 * (N + 1)) * s) + log (c * (2 * (N + 1)) / R) := by
    rw [← log_mul (by positivity) (by positivity)]; congr 1; field_simp
  have b := le_abs_self (log (c * (2 * (N + 1)) / R))
  have g : N * (R / (2 * (N + 1)) * s) ≤ R * s / 2 := by
    have : N * (R / (2 * (N + 1)) * s) = N / (N + 1) * (R * s / 2) := by field_simp
    rw [this]; exact mul_le_of_le_one_left (by positivity) ((div_le_one (by linarith)).2 (by linarith))
  have m : max 0 (N * log (s * c) - N) ≤ R * s / 2 + K := by
    refine max_le (by positivity) ?_
    rw [e, hK]
    nlinarith [mul_le_mul_of_nonneg_left a hN, mul_le_mul_of_nonneg_left b hN]
  have := le_abs_self C
  have := neg_abs_le M
  linarith

section late

variable {B : Finset ι} {w : ι → ℝ} {k : ι} {J : Finset ι} {Bf : ι → Finset ι} {v : ι → ι → ℝ}

lemma late_sum_pos (h : Late D B w k J Bf v) (hD : D.Legal) {g : ι → ℝ} (hg : ∀ f ∈ J, 0 < g f) : 0 < ∑ f ∈ J, D.n f * g f :=
  Finset.sum_pos (fun f hf => mul_pos (hD.n_pos f) (hg f hf)) h.some

lemma weightF_pos (hD : D.Legal) : 0 < weightF D := Finset.sum_pos (fun i _ => hD.n_pos i) hD.some_failed

lemma kappa_mono (h : Late D B w k J Bf v) (hD : D.Legal) {φ ψ : ℝ} (hφ : φ ≤ ψ) : kappa D B J w k ⟨k, h.mem⟩ φ ≤ kappa D B J w k ⟨k, h.mem⟩ ψ :=
  mul_le_mul_of_nonneg_left hφ (mul_pos (div_pos (h.bal.pos k h.mem) (hD.time_pos k)) (least_pos hD h.bal _)).le

/-- The ceilings with a larger `κ` are no higher. -/
lemma ceiling_le {N s c q κ κ' : ℝ} (hN : 0 < N) (hs : 0 < s) (hq : 0 < q) (hqc : q ≤ c) (hκ' : 0 < κ') (hκ : κ' ≤ κ) :
    max 0 (N * log (s * q * N / κ) - N) ≤ max 0 (N * log (s * (c * N / κ')) - N) := by
  have κ0 := hκ'.trans_le hκ
  have c0 := hq.trans_le hqc
  refine max_le_max le_rfl (sub_le_sub_right (mul_le_mul_of_nonneg_left (log_le_log (by positivity) ?_) hN.le) N)
  calc s * q * N / κ ≤ s * c * N / κ' := by gcongr
    _ = _ := by ring

/-- For a Weibull with `k` seen last and `J` early the log-likelihood is below any level for all shapes from some shape on. -/
lemma weibull_up_low (h : Late D B w k J Bf v) (hD : D.Legal) {xb : ℝ} (hxb : 0 < xb) (M : ℝ) :
    ∃ S, 1 ≤ S ∧ ∀ s, S ≤ s → ∀ t, 0 < t → ∀ β, D.Finite (weib xb s t) β → D.logLik (weib xb s t) β < M := by
  have xk := hD.x_pos k
  have q0 : 0 ≤ D.e k / D.x k := div_nonneg (hD.e_nonneg k) xk.le
  have q1 : D.e k / D.x k < 1 := (div_lt_one xk).2 (hD.e_lt k)
  have R0 := late_sum_pos h hD (g := fun f => log (D.x k / lastAge D Bf f)) fun f hf => by
    obtain ⟨a, b, -⟩ := lastAge_spec h hD hf; exact log_pos ((one_lt_div a).2 b)
  have N0 := weightF_pos hD
  set R := ∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f) with hR
  have κ0 := kappa_pos h hD (sub_pos.2 q1)
  obtain ⟨S, S1, hS⟩ := line_beats_log (∑ f ∈ J, D.n f * log (sumA D Bf v f) - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i)) M R0 N0.le
    (c := 1 * weightF D / kappa D B J w k ⟨k, h.mem⟩ (1 - D.e k / D.x k)) (by positivity)
  refine ⟨max S (weightF D / R), S1.trans (le_max_left _ _), fun s hs t ht β hβ => ?_⟩
  have s1 : 1 ≤ s := S1.trans ((le_max_left _ _).trans hs)
  have := weibull_far_up h hD hxb ht s1 le_rfl ((div_le_iff₀ R0).1 ((le_max_right _ _).trans hs)) hβ
  have low := hS s ((le_max_left _ _).trans hs)
  have pw : (D.e k / D.x k) ^ s ≤ D.e k / D.x k := by
    rcases q0.eq_or_lt with h0 | h0
    · rw [← h0, zero_rpow (by linarith)]
    · simpa using rpow_le_rpow_of_exponent_ge h0 q1.le s1
  have mx := ceiling_le (N := weightF D) (s := s) (q := 1) (c := 1) N0 (by linarith) one_pos le_rfl κ0 (kappa_mono h hD (sub_le_sub_left pw 1))
  rw [mul_one] at mx
  rw [← hR] at this
  linarith

/-- The same for a Gompertz that rises. -/
lemma gompertz_up_low (h : Late D B w k J Bf v) (hD : D.Legal) {xb : ℝ} (hxb : 0 < xb) (M : ℝ) :
    ∃ S, 1 ≤ S ∧ ∀ s, S ≤ s → ∀ t, 0 < t → ∀ β, D.Finite (gomp xb s t) β → D.logLik (gomp xb s t) β < M := by
  have xk := hD.x_pos k
  have tk := hD.time_pos k
  have R0 := late_sum_pos h hD (g := fun f => D.x k - lastAge D Bf f) fun f hf => sub_pos.2 (lastAge_spec h hD hf).2.1
  have N0 := weightF_pos hD
  set R := ∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f) with hR
  have φ0 : 0 < 1 - exp (-(1 * D.time k)) := sub_pos.2 (exp_lt_one_iff.2 (by linarith))
  have κ0 := kappa_pos h hD φ0
  have U0 := upFactor_pos xk one_pos
  obtain ⟨S, S1, hS⟩ := line_beats_log (∑ f ∈ J, D.n f * log (sumV Bf v f / D.x k) - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i)) M R0 N0.le
    (c := upFactor (D.x k) 1 * weightF D / kappa D B J w k ⟨k, h.mem⟩ (1 - exp (-(1 * D.time k)))) (by positivity)
  refine ⟨max S (weightF D / R), S1.trans (le_max_left _ _), fun s hs t ht β hβ => ?_⟩
  have s1 : 1 ≤ s := S1.trans ((le_max_left _ _).trans hs)
  have s0 : 0 < s := by linarith
  have := gompertz_far_up h hD hxb ht s0 le_rfl ((div_le_iff₀ R0).1 ((le_max_right _ _).trans hs)) hβ
  have low := hS s ((le_max_left _ _).trans hs)
  have uf : upFactor (D.x k) s ≤ upFactor (D.x k) 1 :=
    div_le_div_of_nonneg_left xk.le (sub_pos.2 (exp_lt_one_iff.2 (by linarith))) (sub_le_sub_left (exp_le_exp.2 (by nlinarith)) 1)
  have mx := ceiling_le (N := weightF D) (s := s) N0 s0 (upFactor_pos xk s0) uf κ0
    (kappa_mono h hD (sub_le_sub_left (exp_le_exp.2 (show -(s * D.time k) ≤ -(1 * D.time k) by nlinarith)) 1))
  rw [← hR] at this
  linarith

end late

/-- The same for a Gompertz that falls, as soon as some failure is in a balance. -/
lemma gompertz_down_low (hD : D.Legal) {f : ι} (hf : f ∈ D.failed) {Bf : Finset ι} {v : ι → ℝ} (hb : Balance D Bf v) (hm : f ∈ Bf) {xb : ℝ} (hxb : 0 < xb) (M : ℝ) :
    ∃ S, 1 ≤ S ∧ ∀ s, S ≤ s → ∀ t, 0 < t → ∀ β, D.Finite (gomp xb (-s) t) β → D.logLik (gomp xb (-s) t) β < M := by
  obtain ⟨j, hj, R0⟩ := gompertz_far_down_exists hD hf hb hm
  have tj := hD.time_pos j
  have nf := hD.n_pos f
  set R := ∑ i ∈ ({f} : Finset ι), D.n i * (firstAge D (fun _ => Bf) i - D.e j) with hR
  have φ0 : 0 < 1 - exp (-(1 * D.time j)) := sub_pos.2 (exp_lt_one_iff.2 (by linarith))
  have l := least_pos (J := {f}) hD hb ⟨j, hj⟩
  have wj := hb.pos j hj
  obtain ⟨S, S1, hS⟩ := line_beats_log (∑ i ∈ ({f} : Finset ι), D.n i * log (sumV (fun _ => Bf) (fun _ => v) i) - ∑ i ∈ D.failed \ {f}, D.n i * log (theta Bf i * D.time i)) M R0 nf.le
    (c := 1 * D.n f / (v j / D.time j * (1 - exp (-(1 * D.time j))) * least D Bf {f} v ⟨j, hj⟩)) (by positivity)
  refine ⟨max S (D.n f / R), S1.trans (le_max_left _ _), fun s hs t ht β hβ => ?_⟩
  have s1 : 1 ≤ s := S1.trans ((le_max_left _ _).trans hs)
  have s0 : 0 < s := by linarith
  have := gompertz_far_down (J := {f}) (Bf := fun _ => Bf) (v := fun _ => v) hD (Finset.singleton_subset_iff.2 hf) (Finset.singleton_nonempty f)
    (fun g hg => hb) (fun g hg => by rw [Finset.mem_singleton.1 hg]; exact hm) hb hj hxb ht s0 le_rfl
    (by rw [Finset.sum_singleton]; exact (div_le_iff₀ R0).1 ((le_max_right _ _).trans hs)) hβ
  have low := hS s ((le_max_left _ _).trans hs)
  have mx := ceiling_le (N := D.n f) (s := s) (q := 1) (c := 1) nf s0 one_pos le_rfl
    (κ' := v j / D.time j * (1 - exp (-(1 * D.time j))) * least D Bf {f} v ⟨j, hj⟩) (κ := v j / D.time j * (1 - exp (-(s * D.time j))) * least D Bf {f} v ⟨j, hj⟩)
    (by positivity) (by
      have : 1 - exp (-(1 * D.time j)) ≤ 1 - exp (-(s * D.time j)) := sub_le_sub_left (exp_le_exp.2 (by nlinarith)) 1
      gcongr)
  rw [mul_one] at mx
  rw [← hR, Finset.sum_singleton (f := fun f => D.n f)] at this
  have := le_max_right 0 (D.n f * log (s * D.n f / (v j / D.time j * (1 - exp (-(s * D.time j))) * least D Bf {f} v ⟨j, hj⟩)) - D.n f)
  linarith

/-- **Theorem 14 (a)** of additive_weibull.rst. Let some failure be in a balance, and some unit `i` be watched from 0. Then the log-likelihood of a Weibull goes to minus infinity
as the shape goes to 0, evenly in the scale and the coefficients. -/
theorem weibull_near_zero_low (hD : D.Legal) {f : ι} (hf : f ∈ D.failed) {Bf : Finset ι} {v : ι → ℝ} (hb : Balance D Bf v) (hm : f ∈ Bf) {i₀ : ι} (h0 : D.e i₀ = 0)
    {xb : ℝ} (hxb : 0 < xb) (M : ℝ) :
    ∃ ε, 0 < ε ∧ ∀ s, 0 < s → s ≤ ε → ∀ t, 0 < t → ∀ β, D.Finite (weib xb s t) β → D.logLik (weib xb s t) β < M := by
  have nf := hD.n_pos f
  have vf := hb.pos f hm
  have xi := hD.x_pos i₀
  set V := ∑ i ∈ Bf, v i / v f * max 1 (D.x i)⁻¹ with hV
  have V0 : 0 < V := Finset.sum_pos (fun i hi => mul_pos (div_pos (hb.pos i hi) vf) (lt_max_of_lt_left one_pos)) ⟨f, hm⟩
  have h2 := half_pos hD {i₀} {f} i₀
  set q := half D {i₀} {f} i₀ * min 1 (D.x i₀) / 2 with hq
  have q0 : 0 < q := by have : 0 < min 1 (D.x i₀) := lt_min one_pos xi; positivity
  set C := D.n f * log V - ∑ i ∈ D.failed \ {f}, D.n i * log (theta {i₀} i * D.time i) + D.n f * log (D.n f / q) with hC
  refine ⟨min (1 / 2) (exp ((M - C) / D.n f - 1)), lt_min (by norm_num) (exp_pos _), fun s s0 hs t ht β hβ => ?_⟩
  have s2 : s ≤ 1 / 2 := hs.trans (min_le_left _ _)
  have s3 : log s ≤ (M - C) / D.n f - 1 := (log_le_iff_le_exp s0).2 (hs.trans (min_le_right _ _))
  have hB := weib_good hxb s0 ht
  have hfall := weib_falls hxb s0 (by linarith) ht
  have hG : ∀ i, 0 ≤ D.loss (weib xb s t) β i := fun i => ((WatchData.additive_loss_nonneg hD hB hβ.1 i).2.2 hfall).1
  -- the hazard is `u x ^ (s - 1)` and the cumulative hazard `u x ^ s / s`
  set u := t * s / xb ^ s with hu
  have xs : 0 < xb ^ s := rpow_pos_of_pos hxb s
  have u0 : 0 < u := by positivity
  have hz : ∀ x, 0 < x → (weib xb s t).haz x = u * x ^ s / x := fun x hx => by
    simp only [weib, hu]; rw [div_rpow hx.le hxb.le]; field_simp
  have hc : (weib xb s t).cum (D.x i₀) = u * D.x i₀ ^ s / s := by
    simp only [weib, hu]; rw [div_rpow xi.le hxb.le]; field_simp
  have pw : ∀ x : ℝ, 0 < x → x ^ s / x ≤ max 1 x⁻¹ := fun x hx => by
    rcases le_total 1 x with h | h
    · refine le_max_of_le_left ((div_le_one hx).2 ?_)
      calc x ^ s ≤ x ^ (1 : ℝ) := rpow_le_rpow_of_exponent_le h (by linarith)
        _ = x := rpow_one x
    · refine le_max_of_le_right ?_
      rw [div_eq_mul_inv]
      exact mul_le_of_le_one_left (inv_pos.2 hx).le (rpow_le_one hx.le h s0.le)
  have pl : min 1 (D.x i₀) ≤ D.x i₀ ^ s := by
    rcases le_total 1 (D.x i₀) with h | h
    · exact (min_le_left _ _).trans (one_le_rpow h s0.le)
    · refine (min_le_right _ _).trans ?_
      calc D.x i₀ = D.x i₀ ^ (1 : ℝ) := (rpow_one _).symm
        _ ≤ _ := rpow_le_rpow_of_exponent_ge xi h (by linarith)
  have lossI : u * min 1 (D.x i₀) / (2 * s) ≤ D.loss (weib xb s t) β i₀ := by
    have e : D.loss (weib xb s t) β i₀ = (weib xb s t).cum (D.x i₀) - D.x i₀ * (weib xb s t).haz (D.x i₀) + D.x i₀ * D.haz (weib xb s t) β i₀ := by
      rw [WatchData.loss, WatchData.haz, WatchData.time, h0, hB.cum_zero]; ring
    have a := mul_nonneg xi.le (hβ.1 i₀).1
    have b : (weib xb s t).cum (D.x i₀) - D.x i₀ * (weib xb s t).haz (D.x i₀) = u * D.x i₀ ^ s * (1 / s - 1) := by
      rw [hc, hz _ xi]; field_simp
    have c : 1 / (2 * s) ≤ 1 / s - 1 := by
      rw [div_le_iff₀ (by positivity)]; field_simp; linarith
    rw [e, b]
    calc u * min 1 (D.x i₀) / (2 * s) = u * min 1 (D.x i₀) * (1 / (2 * s)) := by ring
      _ ≤ u * D.x i₀ ^ s * (1 / s - 1) := by gcongr
      _ ≤ _ := by linarith
  have P := parts hD hβ hG (B := {i₀}) (J := {f}) (Finset.singleton_subset_iff.2 hf) (a := fun _ => V) (u := u) (U := 1) (K := q * u / s) u0 one_pos (fun g hg => by
      rw [Finset.mem_singleton.1 hg]
      refine ⟨V0, (haz_le hb hβ.1 hm).trans ?_⟩
      rw [hV, Finset.sum_mul]
      refine Finset.sum_le_sum fun i hi => ?_
      have := hb.pos i hi
      rw [hz _ (hD.x_pos i)]
      calc v i / v f * (u * D.x i ^ s / D.x i) = v i / v f * (D.x i ^ s / D.x i) * u := by ring
        _ ≤ _ := by have := pw _ (hD.x_pos i); gcongr)
    (fun i _ => (mul_nonpos_of_nonneg_of_nonpos (theta_time_le hD {i₀} i).1.le (WatchData.shift_fall hD hB hfall i)).trans zero_le_one)
    (by
      rw [Finset.sum_singleton]
      calc q * u / s = half D {i₀} {f} i₀ * (u * min 1 (D.x i₀) / (2 * s)) := by rw [hq]; ring
        _ ≤ _ := mul_le_mul_of_nonneg_left lossI h2.le)
  simp only [Finset.sum_singleton, log_one, max_self, mul_zero, add_zero] at P
  -- `n log u - q u / s` is at most `n log (n s / q) - n`
  have a := log_le_sub_one_of_pos (show 0 < q * u / (s * D.n f) by positivity)
  have e : log u = log (q * u / (s * D.n f)) + log (D.n f / q) + log s := by
    rw [← log_mul (by positivity) (by positivity), ← log_mul (by positivity) s0.ne']; congr 1; field_simp
  have e2 : D.n f * (q * u / (s * D.n f)) = q * u / s := by field_simp
  have b := mul_le_mul_of_nonneg_left a nf.le
  have c := mul_le_mul_of_nonneg_left s3 nf.le
  have e3 : D.n f * ((M - C) / D.n f - 1) = M - C - D.n f := by field_simp
  rw [e] at P
  nlinarith

/-! ### Theorem 15 (a) and (b) -/

section best

variable {B : Finset ι} {w : ι → ℝ} {k : ι} {J : Finset ι} {Bf : ι → Finset ι} {v : ι → ι → ℝ}

/-- From a closed range outside of which all is low to all shapes. -/
lemma best_of_low (hD : D.Legal) (hI : D.Independent) {fam : ℝ → ℝ → Base} {A C : ℝ → ℝ → ℝ} {Sh : Set ℝ} {f : ι} (hf : f ∈ D.failed) {Bf : Finset ι} {v : ι → ℝ}
    (hb : Balance D Bf v) (hm : f ∈ Bf) (h : ∀ M, ∃ lo hi, Icc lo hi ⊆ Sh ∧ 1 ∈ Icc lo hi ∧ Range fam A C lo hi ∧
      ∀ s ∈ Sh, s ∉ Icc lo hi → ∀ t, 0 < t → ∀ β, D.Finite (fam s t) β → D.logLik (fam s t) β < M) (g : Good (fam 1 1)) : BestOver D fam Sh := by
  obtain ⟨lo, hi, sub, one, hR, low⟩ := h (D.logLik (fam 1 1) 0)
  obtain ⟨s, hs, t, ht, β, hβ, best⟩ := best_on_range hR hD hI hf hb hm ⟨1, one⟩
  refine ⟨s, sub hs, t, ht, β, hβ, fun s' hs' t' ht' β' hβ' => ?_⟩
  by_cases hi' : s' ∈ Icc lo hi
  · exact best s' hi' t' ht' β' hβ'
  · exact (low s' hs' hi' t' ht' β' hβ').le.trans (best 1 one 1 one_pos 0 (finite_zero hD g))

/-- **Theorem 15 (a)** of additive_weibull.rst. Let no combination of the covariates be 0 for every unit, let `k` be seen last and `J` early. Then a Gompertz baseline has a highest
point, whatever the entries are. -/
theorem gompertz_highest (h : Late D B w k J Bf v) (hD : D.Legal) (hI : D.Independent) {xb : ℝ} (hxb : 0 < xb) : GompertzBest D xb := by
  obtain ⟨f, hf⟩ := h.some
  refine best_of_low (A := fun a x => exp (a * x) / grow a xb) (C := fun a x => grow a x / grow a xb) hD hI (h.sub hf) (h.balf f hf) (h.memf f hf) (fun M => ?_) (gomp_good hxb one_pos)
  obtain ⟨S, S1, hS⟩ := gompertz_up_low h hD hxb M
  obtain ⟨T, T1, hT⟩ := gompertz_down_low hD (h.sub hf) (h.balf f hf) (h.memf f hf) hxb M
  refine ⟨-T, S, subset_univ _, ⟨by linarith, S1⟩, gomp_range hxb, fun s _ hs t ht β hβ => ?_⟩
  rcases lt_or_ge s (-T) with h1 | h1
  · have := hT (-s) (by linarith) t ht β
    rw [neg_neg] at this; exact this hβ
  · exact hS s (not_lt.1 fun h2 => hs ⟨h1, h2.le⟩) t ht β hβ

/-- **Theorem 15 (b)** of additive_weibull.rst. A Weibull baseline has a highest point under the same conditions, if some unit was watched from 0. -/
theorem weibull_highest (h : Late D B w k J Bf v) (hD : D.Legal) (hI : D.Independent) {i₀ : ι} (h0 : D.e i₀ = 0) {xb : ℝ} (hxb : 0 < xb) : WeibullBest D xb := by
  obtain ⟨f, hf⟩ := h.some
  refine best_of_low (A := fun s x => s * (x / xb) ^ s / x) (C := fun s x => (x / xb) ^ s) hD hI (h.sub hf) (h.balf f hf) (h.memf f hf) (fun M => ?_) (weib_good hxb one_pos one_pos)
  obtain ⟨S, S1, hS⟩ := weibull_up_low h hD hxb M
  obtain ⟨ε, ε0, hε⟩ := weibull_near_zero_low hD (h.sub hf) (h.balf f hf) (h.memf f hf) h0 hxb M
  have m0 : 0 < min ε 1 := lt_min ε0 one_pos
  refine ⟨min ε 1, S, fun s hs => m0.trans_le hs.1, ⟨min_le_right _ _, S1⟩, weib_range hxb m0, fun s hs0 hs t ht β hβ => ?_⟩
  rcases lt_or_ge s (min ε 1) with h1 | h1
  · exact hε s hs0 (h1.le.trans (min_le_left _ _)) t ht β hβ
  · exact hS s (not_lt.1 fun h2 => hs ⟨h1, h2.le⟩) t ht β hβ

end best

/-! ### Theorems 5 and 10 -/

/-- The conditions of Theorem 5: some unit `k`, seen no earlier than the last failure, is in a balance, and some failure `f` is in a balance whose units were all seen before. -/
structure Balanced (D : WatchData ι p) : Prop where
  holds : ∃ k f, f ∈ D.failed ∧ (∀ g ∈ D.failed, D.x g ≤ D.x k) ∧ (∃ B w, Balance D B w ∧ k ∈ B) ∧ ∃ B v, Balance D B v ∧ f ∈ B ∧ ∀ i ∈ B, D.x i < D.x k

lemma Balanced.late (h : Balanced D) : ∃ B w k J Bf v, Late D B w k J Bf v := by
  obtain ⟨k, f, hf, hk, ⟨B, w, hB, hkB⟩, Bf, v, hBf, hfB, he⟩ := h.holds
  exact ⟨B, w, k, {f}, fun _ => Bf, fun _ => v, hB, hkB, hk, Finset.singleton_subset_iff.2 hf, Finset.singleton_nonempty f, fun _ _ => hBf,
    fun g hg => by rw [Finset.mem_singleton.1 hg]; exact hfB, fun _ _ => he⟩

/-- A member of the Weibulls in the words of `AdditiveDefinitions.lean`. -/
lemma weibull_member (D : AddData ι p) (hD : D.Legal) {m s : ℝ} (hs : 0 < s) (β : Fin p → ℝ) :
    D.logLik (Law.weibull.base m s) β = (WatchData.ofAdd D).logLik (weib 1 s (exp (s * (log 1 - m)))) β ∧
      (D.Finite (Law.weibull.base m s) β ↔ (WatchData.ofAdd D).Finite (weib 1 s (exp (s * (log 1 - m)))) β) := by
  obtain ⟨a, b⟩ := WatchData.ofAdd_same D (B := weib 1 s (exp (s * (log 1 - m)))) (weib_good one_pos hs (exp_pos _)).cum_zero β
  have hh : ∀ i, D.haz (Law.weibull.base m s) β i = D.haz (weib 1 s (exp (s * (log 1 - m)))) β i := fun i => by
    rw [AddData.haz, AddData.haz, (weib_eq one_pos hs (hD.x_pos i)).1]
  have hc : ∀ i, D.cum (Law.weibull.base m s) β i = D.cum (weib 1 s (exp (s * (log 1 - m)))) β i := fun i => by
    rw [AddData.cum, AddData.cum, (weib_eq one_pos hs (hD.x_pos i)).2]
  rw [a, b]
  constructor
  · simp only [AddData.logLik, hh, hc]
  · simp only [AddData.Finite, AddData.InSupport, hh, hc]

/-- **Theorem 5** of additive_weibull.rst. Let no combination of the covariates be 0 for every unit. If a unit seen no earlier than the last failure is in a balance, and some
failure is in a balance whose units were all seen before it, some Weibull baseline and coefficients have the highest log-likelihood of all. -/
theorem weibull_highest_from_zero (D : AddData ι p) (hD : D.Legal) (hI : D.Independent) (h : Balanced (WatchData.ofAdd D)) : ∃ m s β, IsAddBest D .weibull m s β := by
  obtain ⟨B, w, k, J, Bf, v, hl⟩ := h.late
  obtain ⟨s, hs, t, ht, β, hβ, best⟩ := weibull_highest (i₀ := k) hl (WatchData.ofAdd_legal hD) hI rfl one_pos
  have s0 : 0 < s := hs
  have et : t = exp (s * (log 1 - -(log t / s))) := by rw [log_one, zero_sub, neg_neg, mul_div_cancel₀ _ s0.ne', exp_log ht]
  refine ⟨-(log t / s), s, β, s0, ?_, fun m' s' β' hs' hβ' => ?_⟩
  · rw [(weibull_member D hD s0 β).2, ← et]; exact hβ
  · rw [(weibull_member D hD s0 β).1, (weibull_member D hD hs' β').1, ← et]
    exact best s' hs' _ (exp_pos _) β' ((weibull_member D hD hs' β').2.1 hβ')

/-- **Theorem 10** of additive_weibull.rst, of Theorem 5: the same for a Gompertz. -/
theorem gompertz_highest_from_zero (D : AddData ι p) (hD : D.Legal) (hI : D.Independent) (h : Balanced (WatchData.ofAdd D)) {xb : ℝ} (hxb : 0 < xb) :
    ∃ a t β, 0 < t ∧ D.Finite (gomp xb a t) β ∧ ∀ a' t' β', 0 < t' → D.Finite (gomp xb a' t') β' → D.logLik (gomp xb a' t') β' ≤ D.logLik (gomp xb a t) β := by
  obtain ⟨B, w, k, J, Bf, v, hl⟩ := h.late
  obtain ⟨a, -, t, ht, β, hβ, best⟩ := gompertz_highest hl (WatchData.ofAdd_legal hD) hI hxb
  have same := fun a t (ht : 0 < t) β => WatchData.ofAdd_same D (B := gomp xb a t) (gomp_good hxb ht).cum_zero β
  refine ⟨a, t, β, ht, (same a t ht β).2.1 hβ, fun a' t' β' ht' hβ' => ?_⟩
  rw [← (same a t ht β).1, ← (same a' t' ht' β').1]
  exact best a' (mem_univ _) t' ht' β' ((same a' t' ht' β').2.2 hβ')

/-! ### Theorem 16: every failure at one age -/

/-- A baseline that has gathered 1 at the last age, with a hazard above any number there, has a log-likelihood above any number. -/
lemma no_limit_of (hD : D.Legal) {A : ℝ} (hA : ∀ i ∈ D.failed, D.x i = A) (hlast : ∀ i, D.x i ≤ A) {fam : ℝ → ℝ → Base} {Sh : Set ℝ}
    (hg : ∀ s ∈ Sh, Good (fam s 1)) (h1 : ∀ s ∈ Sh, (fam s 1).cum A = 1) (hh : ∀ M, ∃ s ∈ Sh, M ≤ (fam s 1).haz A) : NoLimit D fam Sh := by
  intro M
  have N0 := weightF_pos hD
  obtain ⟨s, hs, hz⟩ := hh (exp ((|M| + ∑ i, D.n i + 1) / weightF D))
  have g := hg s hs
  refine ⟨s, hs, 1, one_pos, 0, finite_zero hD g, ?_⟩
  have l : ∀ i, D.loss (fam s 1) 0 i ≤ 1 := fun i => by
    have a : (fam s 1).cum (D.x i) ≤ 1 := by
      rcases (hlast i).eq_or_lt with h | h
      · rw [h, h1 s hs]
      · have := (g.cum_lt (hD.x_pos i).le h).le
        rwa [h1 s hs] at this
    have b := g.cum_nonneg (hD.e_nonneg i)
    simp only [WatchData.loss, zero_dotProduct, mul_zero, add_zero]; linarith
  have s1 : ∑ i, D.n i * D.loss (fam s 1) 0 i ≤ ∑ i, D.n i := Finset.sum_le_sum fun i _ => mul_le_of_le_one_right (hD.n_pos i).le (l i)
  have s2 : |M| + ∑ i, D.n i + 1 ≤ ∑ i ∈ D.failed, D.n i * log (D.haz (fam s 1) 0 i) := by
    have : ∀ i ∈ D.failed, D.n i * ((|M| + ∑ i, D.n i + 1) / weightF D) ≤ D.n i * log (D.haz (fam s 1) 0 i) := fun i hi => by
      refine mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le
      rw [WatchData.haz, zero_dotProduct, add_zero, hA i hi]
      exact (le_log_iff_exp_le (lt_of_lt_of_le (exp_pos _) hz)).2 hz
    refine le_trans (le_of_eq ?_) (Finset.sum_le_sum this)
    rw [← Finset.sum_mul, ← weightF]; field_simp
  rw [WatchData.logLik]
  linarith [le_abs_self M]

/-- **Theorem 16 (a)** of additive_weibull.rst. If all failures are at the age `A` and no unit was seen after it, the log-likelihood has no upper limit, for a Weibull and for a
Gompertz, whatever the entries are. (`A` is then the last of all ages.) -/
theorem one_age_no_limit (hD : D.Legal) {A : ℝ} (hA : ∀ i ∈ D.failed, D.x i = A) (hlast : ∀ i, D.x i ≤ A) :
    NoLimit D (weib A) (Ioi 0) ∧ NoLimit D (gomp A) univ := by
  obtain ⟨i, hi⟩ := hD.some_failed
  have A0 : 0 < A := hA i hi ▸ hD.x_pos i
  constructor
  · refine no_limit_of hD hA hlast (fun s hs => weib_good A0 hs one_pos) (fun s _ => by simp [weib, A0.ne']) fun M => ⟨(|M| + 1) * A, mem_Ioi.2 (by positivity), ?_⟩
    simp only [weib, div_self A0.ne', one_rpow, mul_one, one_mul]
    rw [mul_div_cancel_right₀ _ A0.ne']; linarith [le_abs_self M]
  · refine no_limit_of hD hA hlast (fun a _ => gomp_good A0 one_pos) (fun a _ => gomp_last A0) fun M => ⟨|M| + 1, mem_univ _, ?_⟩
    have a0 : 0 < |M| + 1 := by positivity
    have e1 : 0 < exp ((|M| + 1) * A) - 1 := sub_pos.2 (one_lt_exp_iff.2 (by positivity))
    simp only [gomp, if_neg a0.ne', one_mul]
    rw [le_div_iff₀ e1]
    nlinarith [le_abs_self M, exp_pos ((|M| + 1) * A)]

/-- **Theorem 16 (b)** of additive_weibull.rst. If all failures are at the age `A`, a unit `k` seen after `A` is in a balance, and the covariates of some failure are 0 or balanced by
units seen last before `x k`, a Gompertz has a highest point, and so has a Weibull if some unit was watched from 0. Of the entries the conditions name only whether one is 0: with other
entries, 0 at the same units, the same holds. -/
theorem one_age_highest (hD : D.Legal) (hI : D.Independent) {A : ℝ} (hA : ∀ i ∈ D.failed, D.x i = A) {k : ι} (hk : A < D.x k) {B : Finset ι} {w : ι → ℝ} (hB : Balance D B w)
    (hkB : k ∈ B) {f : ι} (hf : f ∈ D.failed) (hb : D.z f = 0 ∨ ∃ Bf v, Balance D Bf v ∧ f ∈ Bf ∧ ∀ i ∈ Bf, D.x i < D.x k) (e' : ι → ℝ)
    (he : ∀ i, 0 ≤ e' i ∧ e' i < D.x i) (hz : ∀ i, e' i = 0 ↔ D.e i = 0) {xb : ℝ} (hxb : 0 < xb) :
    GompertzBest { D with e := e' } xb ∧ ((∃ i, D.e i = 0) → WeibullBest { D with e := e' } xb) := by
  have hbal : Balanced { D with e := e' } := by
    refine ⟨⟨k, f, hf, fun g hg => (hA g hg).le.trans hk.le, ⟨B, w, ⟨hB.pos, hB.zero⟩, hkB⟩, ?_⟩⟩
    rcases hb with h0 | ⟨Bf, v, h1, h2, h3⟩
    · exact ⟨{f}, fun _ => 1, ⟨fun _ _ => one_pos, by simp [h0]⟩, Finset.mem_singleton_self f, fun i hi => by rw [Finset.mem_singleton.1 hi]; exact (hA f hf).trans_lt hk⟩
    · exact ⟨Bf, v, ⟨h1.pos, h1.zero⟩, h2, h3⟩
  obtain ⟨B', w', k', J, Bf, v, hl⟩ := hbal.late
  have hD' : WatchData.Legal { D with e := e' } := ⟨fun i => (he i).1, fun i => (he i).2, hD.n_pos, hD.some_failed⟩
  exact ⟨gompertz_highest hl hD' hI hxb, fun ⟨i, hi⟩ => weibull_highest hl hD' hI (i₀ := i) ((hz i).2 hi) hxb⟩

end Surpyval.AdditiveWeibullHighest

#print axioms Surpyval.AdditiveWeibullHighest.weibull_near_zero_low
#print axioms Surpyval.AdditiveWeibullHighest.gompertz_highest
#print axioms Surpyval.AdditiveWeibullHighest.weibull_highest
#print axioms Surpyval.AdditiveWeibullHighest.weibull_highest_from_zero
#print axioms Surpyval.AdditiveWeibullHighest.gompertz_highest_from_zero
#print axioms Surpyval.AdditiveWeibullHighest.one_age_no_limit
#print axioms Surpyval.AdditiveWeibullHighest.one_age_highest
