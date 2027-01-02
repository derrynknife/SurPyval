import Mathlib

/-!
# Two laws with the same moments

Theorem 1 of `docs/proofs/moments_offset_windows.rst`. A function *takes turns* at `k` points if it is not 0 at any of them and its sign at each is the other one than at the last
(`TakesTurns`). `TurnsFrom 1 k` says that it does so and is above 0 at the first of them, `TurnsFrom (-1) k` that it is below 0 there.

The laws are any two on the real line (`μ`, `ν`) with continuous distribution functions, and `distGap μ ν` is the first distribution function less the second.

* `same_mean_turns` (part 1): if the means are the same, `distGap` takes turns at two points; and if it does not at three, and is above 0 first, the mean square of the first law is the higher.
* `same_square_turns` (part 2): if the mean squares are the same too it takes turns at three; and if it does not at four, and is above 0 first, the mean cube of the first law is the lower.
* `same_cube_turns` (part 3): if the mean cubes are the same too it takes turns at four.

These are cases of `same_moments_turns` and `next_moment`, which say it for any number of moments. The step between is `moment_difference`: the difference of two moments of the order
`k + 1` is `-(k + 1)` times the integral of `x ^ k * distGap`; and `cuts`, that a function that does not take turns at `k + 2` points from a given sign has the sign of a polynomial of the degree
`k + 1` or less.

The last section has what the other files use about a slope: between two points with other signs the slope has a sign that is known (`slope_turns`), and so it has before the first
if the function goes to 0 there, and after the last (`slope_turns_left`, `slope_turns_right`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsTurns

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Taking turns -/

/-- `f` takes turns at `k` points of `S`: it is not 0 at any of them, and its sign at each is the other one than at the last. -/
def TakesTurns (k : ℕ) (f : ℝ → ℝ) (S : Set ℝ) : Prop :=
  ∃ z : ℕ → ℝ, (∀ i j, i < j → j < k → z i < z j) ∧ (∀ i < k, z i ∈ S ∧ f (z i) ≠ 0) ∧ ∀ i, i + 1 < k → f (z i) * f (z (i + 1)) < 0

/-- The same, and the sign at the first point is that of `σ`: `1` for above 0, `-1` for below. -/
def TurnsFrom (σ : ℝ) (k : ℕ) (f : ℝ → ℝ) (S : Set ℝ) : Prop :=
  ∃ z : ℕ → ℝ, (∀ i j, i < j → j < k → z i < z j) ∧ ∀ i < k, z i ∈ S ∧ 0 < σ * (-1) ^ i * f (z i)

section Turns

variable {σ : ℝ} {k : ℕ} {f g : ℝ → ℝ} {S T : Set ℝ}

lemma sign_sq (i : ℕ) : ((-1 : ℝ) ^ i) * (-1) ^ i = 1 := by rw [← mul_pow]; simp

/-- To take turns is to do so from above 0 or from below. -/
theorem takesTurns_iff : TakesTurns k f S ↔ TurnsFrom 1 k f S ∨ TurnsFrom (-1) k f S := by
  constructor
  · rintro ⟨z, hz, h0, h1⟩
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · exact Or.inl ⟨z, hz, fun i hi => absurd hi (Nat.not_lt_zero i)⟩
    have key : ∀ i < k, 0 < f (z 0) * ((-1) ^ i * f (z i)) := by
      intro i
      induction i with
      | zero => intro _; have := (h0 0 hk).2; simp only [pow_zero, one_mul]; exact mul_self_pos.mpr this
      | succ i ih =>
        intro hi
        have a := ih (by omega)
        have b := h1 i hi
        have c : 0 < (f (z 0) * ((-1) ^ i * f (z i))) * (-(f (z i) * f (z (i + 1)))) := mul_pos a (by linarith)
        have d : 0 < f (z i) ^ 2 := by have := (h0 i (by omega)).2; positivity
        refine pos_of_mul_pos_left (b := f (z i) ^ 2) ?_ d.le
        calc (0 : ℝ) < _ := c
          _ = _ := by rw [pow_succ]; ring
    rcases lt_or_gt_of_ne (h0 0 hk).2 with h | h
    · refine Or.inr ⟨z, hz, fun i hi => ⟨(h0 i hi).1, ?_⟩⟩
      by_contra q
      have := key i hi
      have := mul_nonpos_of_nonpos_of_nonneg h.le (show 0 ≤ (-1) ^ i * f (z i) by linarith)
      linarith
    · refine Or.inl ⟨z, hz, fun i hi => ⟨(h0 i hi).1, ?_⟩⟩
      have := pos_of_mul_pos_right (key i hi) h.le
      linarith
  · have : ∀ σ : ℝ, TurnsFrom σ k f S → TakesTurns k f S := by
      rintro σ ⟨z, hz, h⟩
      refine ⟨z, hz, fun i hi => ⟨(h i hi).1, fun e => ?_⟩, fun i hi => ?_⟩
      · have := (h i hi).2; rw [e, mul_zero] at this; exact lt_irrefl _ this
      · have a := mul_pos (h i (by omega)).2 (h (i + 1) hi).2
        have e : σ * (-1) ^ i * f (z i) * (σ * (-1) ^ (i + 1) * f (z (i + 1))) = -(σ ^ 2 * (f (z i) * f (z (i + 1)))) := by
          have := sign_sq i
          rw [pow_succ]; linear_combination (-(σ ^ 2 * (f (z i) * f (z (i + 1))))) * this
        rw [e] at a
        have s : 0 < σ ^ 2 := by
          have : σ ≠ 0 := fun q => by have := (h i (by omega)).2; rw [q] at this; simp at this
          positivity
        by_contra q
        have := mul_nonneg s.le (not_lt.mp q)
        linarith
    rintro (h | h)
    exacts [this _ h, this _ h]

lemma TurnsFrom.mono (h : TurnsFrom σ k f S) (hS : S ⊆ T) : TurnsFrom σ k f T := by
  obtain ⟨z, hz, h⟩ := h
  exact ⟨z, hz, fun i hi => ⟨hS (h i hi).1, (h i hi).2⟩⟩

/-- Fewer points, from the left. -/
lemma TurnsFrom.take {m : ℕ} (h : TurnsFrom σ k f S) (hm : m ≤ k) : TurnsFrom σ m f S := by
  obtain ⟨z, hz, h⟩ := h
  exact ⟨z, fun i j hij hj => hz i j hij (by omega), fun i hi => h i (by omega)⟩

/-- Without the first point. -/
lemma TurnsFrom.drop (h : TurnsFrom σ (k + 1) f S) : TurnsFrom (-σ) k f S := by
  obtain ⟨z, hz, h⟩ := h
  refine ⟨fun i => z (i + 1), fun i j hij hj => hz _ _ (by omega) (by omega), fun i hi => ⟨(h (i + 1) (by omega)).1, ?_⟩⟩
  have := (h (i + 1) (by omega)).2
  rw [pow_succ] at this; linarith

/-- Two functions with the same sign everywhere on `S`. -/
lemma TurnsFrom.congr_sign (h : TurnsFrom σ k f S) (hs : ∀ x ∈ S, ∀ τ : ℝ, 0 < τ * f x → 0 < τ * g x) : TurnsFrom σ k g S := by
  obtain ⟨z, hz, h⟩ := h
  exact ⟨z, hz, fun i hi => ⟨(h i hi).1, hs _ (h i hi).1 _ (h i hi).2⟩⟩

/-- A point put before the others. -/
lemma turns_cons {z : ℕ → ℝ} {x : ℝ} (hz : ∀ i j, i < j → j < k → z i < z j) (h : ∀ i < k, z i ∈ S ∧ 0 < -σ * (-1) ^ i * f (z i)) (hx : x ∈ S) (hs : 0 < σ * f x)
    (h0 : 0 < k → x < z 0) : TurnsFrom σ (k + 1) f S := by
  refine ⟨fun i => Nat.casesOn i x z, fun i j hij hj => ?_, fun i hi => ?_⟩
  · rcases j with _ | j
    · omega
    · rcases i with _ | i
      · rcases Nat.eq_zero_or_pos j with rfl | hj0
        · exact h0 (by omega)
        · exact (h0 (by omega)).trans (hz 0 j hj0 (by omega))
      · exact hz i j (by omega) (by omega)
  · rcases i with _ | i
    · exact ⟨hx, by simpa using hs⟩
    · refine ⟨(h i (by omega)).1, ?_⟩
      have := (h i (by omega)).2
      simp only [pow_succ]; linarith

/-- What only rises, or only falls, does not take turns at three points. -/
lemma one_way_turns (h : MonotoneOn f S ∨ AntitoneOn f S) : ¬TurnsFrom σ 3 f S := by
  rintro ⟨z, hz, h'⟩
  have a := h' 0 (by omega)
  have b := h' 1 (by omega)
  have c := h' 2 (by omega)
  have ab := hz 0 1 (by omega) (by omega)
  have bc := hz 1 2 (by omega) (by omega)
  norm_num at a b c
  rcases h with h | h
  · have k1 := h a.1 b.1 ab.le
    have k2 := h b.1 c.1 bc.le
    rcases le_total 0 σ with s | s
    · have := mul_le_mul_of_nonneg_left k1 s; linarith
    · have := mul_le_mul_of_nonpos_left k2 s; linarith
  · have k1 := h a.1 b.1 ab.le
    have k2 := h b.1 c.1 bc.le
    rcases le_total 0 σ with s | s
    · have := mul_le_mul_of_nonneg_left k2 s; linarith
    · have := mul_le_mul_of_nonpos_left k1 s; linarith

/-- It is enough that each point is before the next. -/
lemma steps_lt {z : ℕ → ℝ} (h : ∀ i, i + 1 < k → z i < z (i + 1)) : ∀ i j, i < j → j < k → z i < z j := by
  intro i j hij
  induction j with
  | zero => omega
  | succ j ih =>
    intro hj
    rcases Nat.eq_or_lt_of_le (Nat.lt_succ_iff.mp hij) with rfl | q
    · exact h i hj
    · exact (ih q (by omega)).trans (h j hj)

/-- If a function takes turns at `k + 1` points from above 0, and at as many from below, then it does at one more. -/
lemma turns_merge {m : ℕ} (h1 : TurnsFrom 1 (m + 1) f S) (h2 : TurnsFrom (-1) (m + 1) f S) : TakesTurns (m + 2) f S := by
  obtain ⟨z, hz, h⟩ := h1
  obtain ⟨y, hy, h'⟩ := h2
  have a := h 0 (by omega)
  have b := h' 0 (by omega)
  simp only [pow_zero, mul_one, one_mul] at a b
  rw [takesTurns_iff]
  rcases lt_trichotomy (z 0) (y 0) with q | q | q
  · exact Or.inl (turns_cons hy h' a.1 (by simpa using a.2) fun _ => q)
  · rw [q] at a; linarith
  · exact Or.inr (turns_cons hz (by simpa using h) b.1 (by simpa using b.2) fun _ => q)

/-- **A polynomial with the same sign**: if `f` does not take turns at `k + 1` points from the sign of `σ`, there is a polynomial of the degree `k` or less that is nowhere on `S` of the sign
of `σ f`, and its coefficient of `x ^ k` has the sign of `(-1) ^ k`, or is 0. -/
lemma cuts (k : ℕ) : ∀ (σ : ℝ) (f : ℝ → ℝ) (S : Set ℝ), ¬TurnsFrom σ (k + 1) f S → ∃ q : Polynomial ℝ, q ≠ 0 ∧ q.natDegree ≤ k ∧ 0 ≤ (-1) ^ k * q.coeff k ∧
    (∀ x ∈ S, σ * f x * q.eval x ≤ 0) ∧ ∀ l, S ⊆ Ici l → ∀ x < l, 0 ≤ q.eval x := by
  induction k with
  | zero =>
    intro σ f S h
    refine ⟨1, one_ne_zero, by simp, by simp, fun x hx => ?_, fun l _ x _ => by simp⟩
    rw [Polynomial.eval_one, mul_one]
    by_contra q
    exact h (turns_cons (z := fun _ => 0) (fun i j _ hj => absurd hj (Nat.not_lt_zero j)) (fun i hi => absurd hi (Nat.not_lt_zero i)) hx (not_le.mp q) (by simp))
  | succ k ih =>
    intro σ f S h
    set T := {x | x ∈ S ∧ 0 < σ * f x} with hT
    by_cases hne : T.Nonempty
    swap
    · refine ⟨1, one_ne_zero, by simp, by rw [Polynomial.coeff_one]; simp, fun x hx => ?_, fun l _ x _ => by simp⟩
      rw [Polynomial.eval_one, mul_one]
      by_contra q
      exact hne ⟨x, hx, not_le.mp q⟩
    by_cases hb : BddBelow T
    · set u := sInf T
      have h' : ¬TurnsFrom (-σ) (k + 1) f (S ∩ Ioi u) := by
        rintro ⟨z, hz, hs⟩
        obtain ⟨x, hx, hxz⟩ := exists_lt_of_csInf_lt hne (show u < z 0 from (hs 0 (by omega)).1.2)
        exact h (turns_cons hz (fun i hi => ⟨(hs i hi).1.1, (hs i hi).2⟩) hx.1 hx.2 fun _ => hxz)
      obtain ⟨q, q0, qd, qc, qs, ql⟩ := ih (-σ) f _ h'
      have left := ql u fun x hx => mem_Ici.mpr (le_of_lt hx.2)
      refine ⟨(Polynomial.C u - Polynomial.X) * q, mul_ne_zero (fun e => ?_) q0, ?_, ?_, fun x hx => ?_, fun l hl x hx => ?_⟩
      · have := congrArg (Polynomial.eval (u - 1)) e
        simp at this
      · refine Polynomial.natDegree_mul_le.trans ?_
        have : (Polynomial.C u - Polynomial.X : Polynomial ℝ).natDegree ≤ 1 := by
          refine (Polynomial.natDegree_sub_le _ _).trans ?_
          simp
        omega
      · have e : ((Polynomial.C u - Polynomial.X) * q).coeff (k + 1) = -q.coeff k := by
          rw [sub_mul, Polynomial.coeff_sub, Polynomial.coeff_C_mul, Polynomial.coeff_X_mul, Polynomial.coeff_eq_zero_of_natDegree_lt (by omega : q.natDegree < k + 1)]; ring
        rw [e, pow_succ]; linarith
      · rw [Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_C, Polynomial.eval_X]
        rcases lt_trichotomy x u with c | c | c
        · have a : σ * f x ≤ 0 := by
            by_contra r
            exact absurd (csInf_le hb (show x ∈ T from ⟨hx, not_le.mp r⟩)) (not_le.mpr c)
          exact mul_nonpos_of_nonpos_of_nonneg a (mul_nonneg (by linarith) (left x c))
        · rw [c]; simp
        · have a := qs x ⟨hx, c⟩
          have : σ * f x * ((u - x) * q.eval x) = (x - u) * (-σ * f x * q.eval x) := by ring
          rw [this]; exact mul_nonpos_of_nonneg_of_nonpos (by linarith) a
      · rw [Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_C, Polynomial.eval_X]
        have : x < u := hx.trans_le (le_csInf hne fun y hy => hl hy.1)
        exact mul_nonneg (by linarith) (left x this)
    · have h' : ¬TurnsFrom (-σ) (k + 1) f S := by
        rintro ⟨z, hz, hs⟩
        obtain ⟨x, hx, hxz⟩ := not_bddBelow_iff.mp hb (z 0)
        exact h (turns_cons hz hs hx.1 hx.2 fun _ => hxz)
      obtain ⟨q, q0, qd, qc, qs, ql⟩ := ih (-σ) f _ h'
      refine ⟨-q, neg_ne_zero.mpr q0, by rw [Polynomial.natDegree_neg]; omega, ?_, fun x hx => ?_, fun l hl => ?_⟩
      · rw [Polynomial.coeff_neg, Polynomial.coeff_eq_zero_of_natDegree_lt (by omega : q.natDegree < k + 1)]; simp
      · have := qs x hx
        rw [Polynomial.eval_neg]; linarith
      · exact absurd ⟨l, fun x hx => hl hx.1⟩ hb

end Turns

/-! ## Moments by the chances -/

/-- The first distribution function less the second. -/
noncomputable def distGap (μ ν : Measure ℝ) (x : ℝ) : ℝ := cdf μ x - cdf ν x

section Moments

variable {μ ν : Measure ℝ} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]

/-- What is integrated over `x` and `u`: `∫ (k + 1) u ^ k (1 if u < x, less 1 if u < 0) du = x ^ (k + 1)`. -/
noncomputable def layer (k : ℕ) (x u : ℝ) : ℝ := (k + 1) * u ^ k * ((if u < x then 1 else 0) - if u < 0 then 1 else 0)

lemma layer_meas (k : ℕ) : Measurable (Function.uncurry (layer k)) := by
  unfold layer Function.uncurry
  refine Measurable.mul (measurable_const.mul (measurable_snd.pow_const k)) (Measurable.sub ?_ ?_)
  · exact Measurable.ite (measurableSet_lt measurable_snd measurable_fst) measurable_const measurable_const
  · exact Measurable.ite (measurableSet_lt measurable_snd measurable_const) measurable_const measurable_const

lemma layer_integral (k : ℕ) (x : ℝ) : Integrable (layer k x) ∧ ∫ u, layer k x u = x ^ (k + 1) ∧ ∫ u, ‖layer k x u‖ = ‖x ^ (k + 1)‖ := by
  have k0 : ((k : ℝ) + 1) ≠ 0 := by positivity
  have c : Continuous fun u : ℝ => ((k : ℝ) + 1) * u ^ k := by fun_prop
  rcases le_or_gt 0 x with hx | hx
  · have e : layer k x = (Ico 0 x).indicator fun u => ((k : ℝ) + 1) * u ^ k := by
      funext u
      by_cases h1 : u < x <;> by_cases h2 : u < 0
      · simp [layer, h1, h2]
      · simp [layer, h1, h2, not_lt.mp h2]
      · exact absurd (h2.trans_le hx) h1
      · simp [layer, h1, h2]
    have v : ∫ u in Ico 0 x, ((k : ℝ) + 1) * u ^ k = x ^ (k + 1) := by
      rw [integral_Ico_eq_integral_Ioc, ← intervalIntegral.integral_of_le hx, intervalIntegral.integral_const_mul, integral_pow]
      simp; field_simp
    refine ⟨?_, ?_, ?_⟩
    · rw [e, integrable_indicator_iff measurableSet_Ico]
      exact c.integrableOn_Icc.mono_set Ico_subset_Icc_self
    · rw [e, integral_indicator measurableSet_Ico, v]
    · rw [e]
      simp only [norm_indicator_eq_indicator_norm]
      rw [integral_indicator measurableSet_Ico, ← v, Real.norm_of_nonneg (setIntegral_nonneg measurableSet_Ico fun u hu => mul_nonneg (by positivity) (pow_nonneg hu.1 k))]
      exact setIntegral_congr_fun measurableSet_Ico fun u hu => Real.norm_of_nonneg (mul_nonneg (by positivity) (pow_nonneg hu.1 k))
  · have e : layer k x = (Ico x 0).indicator fun u => -(((k : ℝ) + 1) * u ^ k) := by
      funext u
      by_cases h1 : u < x <;> by_cases h2 : u < 0
      · simp [layer, h1, h2]
      · exact absurd (h1.trans hx) h2
      · simp [layer, h1, h2, not_lt.mp h1]
      · simp [layer, h1, h2]
    have v : ∫ u in Ico x 0, -(((k : ℝ) + 1) * u ^ k) = x ^ (k + 1) := by
      rw [integral_Ico_eq_integral_Ioc, ← intervalIntegral.integral_of_le hx.le, intervalIntegral.integral_neg, intervalIntegral.integral_const_mul, integral_pow]
      simp; field_simp
    refine ⟨?_, ?_, ?_⟩
    · rw [e, integrable_indicator_iff measurableSet_Ico]
      exact c.neg.integrableOn_Icc.mono_set Ico_subset_Icc_self
    · rw [e, integral_indicator measurableSet_Ico, v]
    · rw [e]
      simp only [norm_indicator_eq_indicator_norm]
      have s : (∀ u ∈ Ico x 0, 0 ≤ u ^ k) ∨ ∀ u ∈ Ico x 0, u ^ k ≤ 0 := by
        rcases Nat.even_or_odd k with h | h
        · exact Or.inl fun u _ => h.pow_nonneg u
        · exact Or.inr fun u hu => h.pow_nonpos hu.2.le
      rw [integral_indicator measurableSet_Ico, ← v]
      rcases s with s | s
      · have n : ∀ u ∈ Ico x 0, -(((k : ℝ) + 1) * u ^ k) ≤ 0 := fun u hu => neg_nonpos.mpr (mul_nonneg (by positivity) (s u hu))
        rw [Real.norm_of_nonpos (setIntegral_nonpos measurableSet_Ico n), ← integral_neg]
        exact setIntegral_congr_fun measurableSet_Ico fun u hu => Real.norm_of_nonpos (n u hu)
      · have n : ∀ u ∈ Ico x 0, 0 ≤ -(((k : ℝ) + 1) * u ^ k) := fun u hu => neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (by positivity) (s u hu))
        rw [Real.norm_of_nonneg (setIntegral_nonneg measurableSet_Ico n)]
        exact setIntegral_congr_fun measurableSet_Ico fun u hu => Real.norm_of_nonneg (n u hu)

/-- A moment is an integral over the chances to be above `u`. -/
lemma moment_by_chances {k : ℕ} (hi : Integrable (fun x : ℝ => x ^ (k + 1)) μ) :
    Integrable (fun u => (k + 1) * u ^ k * (1 - cdf μ u - if u < 0 then 1 else 0)) ∧
      ∫ x, x ^ (k + 1) ∂μ = ∫ u, (k + 1) * u ^ k * (1 - cdf μ u - if u < 0 then 1 else 0) := by
  have I : Integrable (Function.uncurry (layer k)) (μ.prod volume) := by
    rw [integrable_prod_iff (layer_meas k).aestronglyMeasurable]
    refine ⟨Eventually.of_forall fun x => (layer_integral k x).1, ?_⟩
    exact hi.norm.congr (Eventually.of_forall fun x => (layer_integral k x).2.2.symm)
  have inner : ∀ u, ∫ x, layer k x u ∂μ = (k + 1) * u ^ k * (1 - cdf μ u - if u < 0 then 1 else 0) := fun u => by
    have a : ∫ x, (if u < x then (1 : ℝ) else 0) ∂μ = 1 - cdf μ u := by
      have : (fun x => if u < x then (1 : ℝ) else 0) = (Ioi u).indicator fun _ => 1 := by
        funext x; simp [indicator, mem_Ioi]
      rw [this, integral_indicator measurableSet_Ioi, setIntegral_const, smul_eq_mul, mul_one, cdf_eq_real, ← compl_Iic, probReal_compl_eq_one_sub measurableSet_Iic]
    have b : Integrable (fun x => if u < x then (1 : ℝ) else 0) μ := by
      refine Integrable.of_bound (C := 1) (Measurable.ite measurableSet_Ioi measurable_const measurable_const).aestronglyMeasurable (Eventually.of_forall fun x => ?_)
      split_ifs <;> simp
    simp only [layer]
    rw [integral_const_mul, integral_sub b (integrable_const _), a, integral_const]; simp
  refine ⟨I.integral_prod_right.congr (Eventually.of_forall inner), ?_⟩
  calc ∫ x, x ^ (k + 1) ∂μ = ∫ x, (∫ u, layer k x u) ∂μ := integral_congr_ae (Eventually.of_forall fun x => (layer_integral k x).2.1.symm)
    _ = ∫ u, (∫ x, layer k x u ∂μ) := integral_integral_swap I
    _ = _ := integral_congr_ae (Eventually.of_forall inner)

/-- **The difference of two moments** by the difference of the distribution functions. -/
theorem moment_difference {k : ℕ} (hμ : Integrable (fun x : ℝ => x ^ (k + 1)) μ) (hν : Integrable (fun x : ℝ => x ^ (k + 1)) ν) :
    Integrable (fun u => u ^ k * distGap μ ν u) ∧ ∫ x, x ^ (k + 1) ∂μ - ∫ x, x ^ (k + 1) ∂ν = -((k + 1) * ∫ u, u ^ k * distGap μ ν u) := by
  obtain ⟨i1, e1⟩ := moment_by_chances hμ
  obtain ⟨i2, e2⟩ := moment_by_chances hν
  have k0 : ((k : ℝ) + 1) ≠ 0 := by positivity
  have e : ∀ u, (k + 1) * u ^ k * (1 - cdf μ u - if u < 0 then 1 else 0) - (k + 1) * u ^ k * (1 - cdf ν u - if u < 0 then 1 else 0) = -((k + 1) * (u ^ k * distGap μ ν u)) :=
    fun u => by unfold distGap; ring
  refine ⟨((((i1.sub i2).congr (Eventually.of_forall e)).neg).const_mul ((k : ℝ) + 1)⁻¹).congr (Eventually.of_forall fun u => ?_), ?_⟩
  · simp only [Pi.neg_apply]; field_simp
  · rw [e1, e2, ← integral_sub i1 i2, integral_congr_ae (Eventually.of_forall e), integral_neg, integral_const_mul]

lemma lower_moment {j k : ℕ} (hjk : j ≤ k) (h : Integrable (fun x : ℝ => x ^ k) μ) : Integrable (fun x : ℝ => x ^ j) μ := by
  refine ((integrable_const (1 : ℝ)).add h.norm).mono' (by fun_prop) (Eventually.of_forall fun x => ?_)
  simp only [Pi.add_apply, norm_pow, Real.norm_eq_abs]
  rcases le_total |x| 1 with h1 | h1
  · exact (pow_le_one₀ (abs_nonneg x) h1).trans (by linarith [pow_nonneg (abs_nonneg x) k])
  · exact (pow_le_pow_right₀ h1 hjk).trans (by linarith)

lemma distGap_cont (h1 : Continuous (cdf μ)) (h2 : Continuous (cdf ν)) : Continuous (distGap μ ν) := h1.sub h2

/-- The integral of `q * distGap` for a polynomial `q`. -/
lemma poly_distGap {m : ℕ} (hμ : Integrable (fun x : ℝ => x ^ (m + 1)) μ) (hν : Integrable (fun x : ℝ => x ^ (m + 1)) ν) {q : Polynomial ℝ} (hq : q.natDegree ≤ m) :
    Integrable (fun x => distGap μ ν x * q.eval x) ∧ ∫ x, distGap μ ν x * q.eval x = ∑ i ∈ Finset.range (m + 1), q.coeff i * ∫ x, x ^ i * distGap μ ν x := by
  have I : ∀ i ∈ Finset.range (m + 1), Integrable (fun x => q.coeff i * (x ^ i * distGap μ ν x)) := fun i hi =>
    (moment_difference (lower_moment (by have := Finset.mem_range.mp hi; omega) hμ) (lower_moment (by have := Finset.mem_range.mp hi; omega) hν)).1.const_mul _
  have e : ∀ x, distGap μ ν x * q.eval x = ∑ i ∈ Finset.range (m + 1), q.coeff i * (x ^ i * distGap μ ν x) := fun x => by
    rw [Polynomial.eval_eq_sum_range' (by omega : q.natDegree < m + 1), Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [e]
  refine ⟨integrable_finsetSum _ I, ?_⟩
  rw [integral_finsetSum _ I]
  exact Finset.sum_congr rfl fun i _ => integral_const_mul _ _

/-- A function with one sign and the integral 0 is 0; so if that is `distGap` times a polynomial, the laws are the same. -/
lemma same_law_by_sign (h1 : Continuous (cdf μ)) (h2 : Continuous (cdf ν)) {q : Polynomial ℝ} (q0 : q ≠ 0) {s : ℝ} (s0 : s ≠ 0) (hs : ∀ x, 0 ≤ s * (distGap μ ν x * q.eval x))
    (hi : Integrable (fun x => distGap μ ν x * q.eval x)) (h0 : ∫ x, distGap μ ν x * q.eval x = 0) : ∀ x, distGap μ ν x = 0 := by
  have c : Continuous fun x => s * (distGap μ ν x * q.eval x) := continuous_const.mul ((distGap_cont h1 h2).mul q.continuous)
  have a := (integral_eq_zero_iff_of_nonneg hs (hi.const_mul s)).mp (by rw [integral_const_mul, h0, mul_zero])
  have b := (Continuous.ae_eq_iff_eq volume c continuous_zero).mp a
  have d : Dense {x : ℝ | ¬q.IsRoot x} := by
    have : {x : ℝ | ¬q.IsRoot x} = ((q.roots.toFinset : Finset ℝ) : Set ℝ)ᶜ := by ext x; simp [q0]
    rw [this]; exact (Finset.finite_toSet _).countable.dense_compl ℝ
  have := Continuous.ext_on d (distGap_cont h1 h2) continuous_zero fun x hx => by
    have := congrFun b x
    simp only [Pi.zero_apply, mul_eq_zero, s0, false_or] at this
    exact this.resolve_right hx
  exact fun x => congrFun this x

/-- **Theorem 1** for any number of moments: if two laws have the first `m` moments in common and are not the same, the difference of their distribution functions takes turns at `m + 1` points. -/
theorem same_moments_turns {m : ℕ} (h1 : Continuous (cdf μ)) (h2 : Continuous (cdf ν)) (hne : cdf μ ≠ cdf ν) (hμ : Integrable (fun x : ℝ => x ^ m) μ)
    (hν : Integrable (fun x : ℝ => x ^ m) ν) (he : ∀ k ≤ m, ∫ x, x ^ k ∂μ = ∫ x, x ^ k ∂ν) : TakesTurns (m + 1) (distGap μ ν) univ := by
  have hz : ¬∀ x, distGap μ ν x = 0 := fun h => hne (StieltjesFunction.ext fun x => sub_eq_zero.mp (h x))
  rcases m with _ | m
  · obtain ⟨x, hx⟩ := not_forall.mp hz
    exact ⟨fun _ => x, fun i j _ _ => by omega, fun i _ => ⟨mem_univ _, hx⟩, fun i hi => by omega⟩
  have zero : ∀ i ∈ Finset.range (m + 1), ∫ x, x ^ i * distGap μ ν x = 0 := fun i hi => by
    have hi := Finset.mem_range.mp hi
    have := (moment_difference (lower_moment (by omega : i + 1 ≤ m + 1) hμ) (lower_moment (by omega : i + 1 ≤ m + 1) hν)).2
    rw [he (i + 1) (by omega), sub_self] at this
    have k0 : ((i : ℝ) + 1) ≠ 0 := by positivity
    have := neg_eq_zero.mp this.symm
    exact (mul_eq_zero.mp this).resolve_left k0
  have key : ∀ σ : ℝ, σ ≠ 0 → TurnsFrom σ (m + 1) (distGap μ ν) univ := fun σ s0 => by
    by_contra h
    obtain ⟨q, q0, qd, -, qs, -⟩ := cuts m σ _ _ h
    obtain ⟨i, e⟩ := poly_distGap hμ hν qd
    rw [Finset.sum_eq_zero fun i hi => by rw [zero i hi, mul_zero]] at e
    exact hz (same_law_by_sign h1 h2 q0 (neg_ne_zero.mpr s0) (fun x => by have := qs x (mem_univ x); linarith) i e)
  exact turns_merge (key 1 one_ne_zero) (key (-1) (by norm_num))

/-- **Theorem 1**, the next moment: with the first `m` moments in common, and a difference that takes turns at `m + 1` points and not at `m + 2`, and is above 0 first, the next moment of the
first law is the higher if `m` is odd, and the lower if `m` is even. -/
theorem next_moment {m : ℕ} (h1 : Continuous (cdf μ)) (h2 : Continuous (cdf ν)) (hμ : Integrable (fun x : ℝ => x ^ (m + 1)) μ)
    (hν : Integrable (fun x : ℝ => x ^ (m + 1)) ν) (he : ∀ k ≤ m, ∫ x, x ^ k ∂μ = ∫ x, x ^ k ∂ν) (hn : ¬TakesTurns (m + 2) (distGap μ ν) univ)
    (hs : TurnsFrom 1 (m + 1) (distGap μ ν) univ) : 0 < (-1) ^ (m + 1) * (∫ x, x ^ (m + 1) ∂μ - ∫ x, x ^ (m + 1) ∂ν) := by
  have h : ¬TurnsFrom (-1) (m + 1) (distGap μ ν) univ := fun h => hn (turns_merge hs h)
  obtain ⟨q, q0, qd, qc, qs, -⟩ := cuts m (-1) _ _ h
  obtain ⟨i, e⟩ := poly_distGap hμ hν qd
  have hp : ∀ x, 0 ≤ 1 * (distGap μ ν x * q.eval x) := fun x => by have := qs x (mem_univ x); linarith
  have zero : ∀ i ∈ Finset.range m, q.coeff i * ∫ x, x ^ i * distGap μ ν x = 0 := fun i hi => by
    have hi := Finset.mem_range.mp hi
    have := (moment_difference (lower_moment (by omega : i + 1 ≤ m + 1) hμ) (lower_moment (by omega : i + 1 ≤ m + 1) hν)).2
    rw [he (i + 1) (by omega), sub_self] at this
    have k0 : ((i : ℝ) + 1) ≠ 0 := by positivity
    have := neg_eq_zero.mp this.symm
    rw [(mul_eq_zero.mp this).resolve_left k0, mul_zero]
  rw [Finset.sum_range_succ, Finset.sum_eq_zero zero, zero_add] at e
  have pos : 0 < ∫ x, distGap μ ν x * q.eval x := by
    refine lt_of_le_of_ne (integral_nonneg fun x => by have := hp x; simp only [Pi.zero_apply]; linarith) fun e0 => ?_
    have := same_law_by_sign h1 h2 q0 one_ne_zero hp i e0.symm
    obtain ⟨z, -, hz⟩ := hs
    have := (hz 0 (by omega)).2
    rw [‹∀ x, distGap μ ν x = 0›, mul_zero] at this
    exact lt_irrefl _ this
  rw [e] at pos
  rw [(moment_difference hμ hν).2]
  set I := ∫ x, x ^ m * distGap μ ν x
  have s := sign_sq m
  have a : 0 < ((-1) ^ m * q.coeff m) * ((-1) ^ m * I) := by
    have : ((-1) ^ m * q.coeff m) * ((-1) ^ m * I) = q.coeff m * I := by linear_combination (q.coeff m * I) * s
    rw [this]; exact pos
  have b := pos_of_mul_pos_right a qc
  rw [pow_succ]
  have : 0 < ((m : ℝ) + 1) * ((-1) ^ m * I) := mul_pos (by positivity) b
  linarith

/-! ## Theorem 1, part by part -/

/-- **Theorem 1, part 1**. For two laws with continuous distribution functions, a finite third moment and the same mean, that are not the same: the difference of the distribution functions takes
turns at two points. If it does not at three, and is first above 0 and then below, the mean square of the first law is above that of the second. -/
theorem same_mean_turns (h1 : Continuous (cdf μ)) (h2 : Continuous (cdf ν)) (hne : cdf μ ≠ cdf ν) (hμ : Integrable (fun x : ℝ => x ^ 3) μ)
    (hν : Integrable (fun x : ℝ => x ^ 3) ν) (e1 : ∫ x, x ∂μ = ∫ x, x ∂ν) :
    TakesTurns 2 (distGap μ ν) univ ∧ (¬TakesTurns 3 (distGap μ ν) univ → TurnsFrom 1 2 (distGap μ ν) univ → ∫ x, x ^ 2 ∂ν < ∫ x, x ^ 2 ∂μ) := by
  have he : ∀ k ≤ 1, ∫ x, x ^ k ∂μ = ∫ x, x ^ k ∂ν := fun k hk => by
    interval_cases k <;> simp [e1]
  refine ⟨same_moments_turns h1 h2 hne (lower_moment (by norm_num) hμ) (lower_moment (by norm_num) hν) he, fun hn hs => ?_⟩
  have := next_moment h1 h2 (lower_moment (by norm_num) hμ) (lower_moment (by norm_num) hν) he hn hs
  norm_num at this; exact this

/-- **Theorem 1, part 2**. If the mean squares are the same too it takes turns at three points. If it does not at four, and is first above 0, then below and then above 0 again, the mean cube of the
first law is below that of the second. -/
theorem same_square_turns (h1 : Continuous (cdf μ)) (h2 : Continuous (cdf ν)) (hne : cdf μ ≠ cdf ν) (hμ : Integrable (fun x : ℝ => x ^ 3) μ)
    (hν : Integrable (fun x : ℝ => x ^ 3) ν) (e1 : ∫ x, x ∂μ = ∫ x, x ∂ν) (e2 : ∫ x, x ^ 2 ∂μ = ∫ x, x ^ 2 ∂ν) :
    TakesTurns 3 (distGap μ ν) univ ∧ (¬TakesTurns 4 (distGap μ ν) univ → TurnsFrom 1 3 (distGap μ ν) univ → ∫ x, x ^ 3 ∂μ < ∫ x, x ^ 3 ∂ν) := by
  have he : ∀ k ≤ 2, ∫ x, x ^ k ∂μ = ∫ x, x ^ k ∂ν := fun k hk => by
    interval_cases k <;> simp [e1, e2]
  refine ⟨same_moments_turns h1 h2 hne (lower_moment (by norm_num) hμ) (lower_moment (by norm_num) hν) he, fun hn hs => ?_⟩
  have := next_moment h1 h2 hμ hν he hn hs
  norm_num at this; linarith

/-- **Theorem 1, part 3**. If the mean cubes are the same too it takes turns at four points. -/
theorem same_cube_turns (h1 : Continuous (cdf μ)) (h2 : Continuous (cdf ν)) (hne : cdf μ ≠ cdf ν) (hμ : Integrable (fun x : ℝ => x ^ 3) μ)
    (hν : Integrable (fun x : ℝ => x ^ 3) ν) (e1 : ∫ x, x ∂μ = ∫ x, x ∂ν) (e2 : ∫ x, x ^ 2 ∂μ = ∫ x, x ^ 2 ∂ν) (e3 : ∫ x, x ^ 3 ∂μ = ∫ x, x ^ 3 ∂ν) :
    TakesTurns 4 (distGap μ ν) univ :=
  same_moments_turns h1 h2 hne hμ hν fun k hk => by interval_cases k <;> simp [e1, e2, e3]

end Moments

/-! ## The slope of a function that takes turns -/

section Slope

variable {σ : ℝ} {k : ℕ} {f f' : ℝ → ℝ} {I : Set ℝ}

/-- Between two points at which a function has other signs its slope has the sign of the second. -/
lemma slope_in_between (hI : I.OrdConnected) (hd : ∀ x ∈ I, HasDerivAt f (f' x) x) {u v : ℝ} (hu : u ∈ I) (hv : v ∈ I) (huv : u < v) {s : ℝ} (h1 : s * f u < s * f v) :
    ∃ w ∈ I, u < w ∧ w < v ∧ 0 < s * f' w := by
  have sub := hI.out hu hv
  obtain ⟨w, hw, e⟩ := exists_hasDerivAt_eq_slope f f' huv (fun x hx => (hd x (sub hx)).continuousAt.continuousWithinAt) fun x hx => hd x (sub ⟨hx.1.le, hx.2.le⟩)
  refine ⟨w, sub ⟨hw.1.le, hw.2.le⟩, hw.1, hw.2, ?_⟩
  rw [e, ← mul_div_assoc]
  exact div_pos (by linarith) (by linarith)

/-- **The mean value theorem**: if `f` takes turns at `k + 1` points, its slope does at `k`, one between each two. -/
theorem slope_turns (hI : I.OrdConnected) (hd : ∀ x ∈ I, HasDerivAt f (f' x) x) (h : TurnsFrom σ (k + 1) f I) : TurnsFrom (-σ) k f' I := by
  obtain ⟨z, hz, h⟩ := h
  have step : ∀ i, ∃ w, i < k → w ∈ I ∧ z i < w ∧ w < z (i + 1) ∧ 0 < -σ * (-1) ^ i * f' w := fun i => by
    by_cases hi : i < k
    · have a := h i (by omega)
      have b := h (i + 1) (by omega)
      obtain ⟨w, h1, h2, h3, h4⟩ := slope_in_between hI hd a.1 b.1 (hz i (i + 1) (by omega) (by omega)) (s := -σ * (-1) ^ i) (by
        have := b.2; rw [pow_succ] at this; linarith [a.2])
      exact ⟨w, fun _ => ⟨h1, h2, h3, h4⟩⟩
    · exact ⟨0, fun q => absurd q hi⟩
  choose w hw using step
  refine ⟨w, fun i j hij hj => ?_, fun i hi => ⟨(hw i hi).1, (hw i hi).2.2.2⟩⟩
  have a := (hw i (by omega)).2.2.1
  have b := (hw j hj).2.1
  rcases Nat.lt_or_ge (i + 1) j with q | q
  · exact (a.trans (hz (i + 1) j q (by omega))).trans b
  · have : j = i + 1 := by omega
    rw [this] at b ⊢; exact a.trans b

/-- If `f` goes to 0 at the left end, the slope takes turns at as many points, from the same sign: one is before the first. -/
theorem slope_turns_left (hI : I.OrdConnected) (hd : ∀ x ∈ I, HasDerivAt f (f' x) x) {l : Filter ℝ} [l.NeBot] (hl : ∀ z ∈ I, ∀ᶠ x in l, x ∈ I ∧ x < z)
    (h0 : Tendsto f l (𝓝 0)) (h : TurnsFrom σ (k + 1) f I) : TurnsFrom σ (k + 1) f' I := by
  obtain ⟨z, hz, h'⟩ := h
  have a := h' 0 (by omega)
  simp only [pow_zero, mul_one] at a
  have t : Tendsto (fun x => σ * f x) l (𝓝 0) := by simpa using h0.const_mul σ
  obtain ⟨x, ⟨hx, hxz⟩, hx0⟩ := ((hl _ a.1).and (t.eventually (gt_mem_nhds a.2))).exists
  obtain ⟨w, h1, h2, h3, h4⟩ := slope_in_between hI hd hx a.1 hxz (s := σ) hx0
  obtain ⟨y, hy, hy'⟩ := slope_turns (I := I ∩ Ici (z 0)) (hI.inter ordConnected_Ici) (fun x hx => hd x hx.1) (⟨z, hz, fun i hi => ⟨⟨(h' i hi).1, by
    rcases Nat.eq_zero_or_pos i with rfl | q
    · exact mem_Ici.mpr le_rfl
    · exact mem_Ici.mpr (hz 0 i q hi).le⟩, (h' i hi).2⟩⟩ : TurnsFrom σ (k + 1) f (I ∩ Ici (z 0)))
  exact turns_cons (σ := σ) (x := w) hy (fun i hi => ⟨(hy' i hi).1.1, (hy' i hi).2⟩) h1 h4 fun hk => h3.trans_le (hy' 0 hk).1.2

/-- A point put after the others. -/
lemma turns_snoc {z : ℕ → ℝ} {x : ℝ} {S : Set ℝ} (hz : ∀ i j, i < j → j < k → z i < z j) (h : ∀ i < k, z i ∈ S ∧ 0 < σ * (-1) ^ i * f (z i)) (hx : x ∈ S)
    (hs : 0 < σ * (-1) ^ k * f x) (h0 : ∀ i < k, z i < x) : TurnsFrom σ (k + 1) f S := by
  refine ⟨fun i => if i < k then z i else x, fun i j hij hj => ?_, fun i hi => ?_⟩
  · have hi : i < k := by omega
    simp only [ite_eq_left hi]
    split_ifs with q
    · exact hz i j hij q
    · exact h0 i hi
  · simp only
    split_ifs with q
    · exact h i q
    · have : i = k := by omega
      rw [this]; exact ⟨hx, hs⟩

/-- If `f` goes to 0 at the right end, the slope takes turns at as many points, from the other sign: one is after the last. -/
theorem slope_turns_right (hI : I.OrdConnected) (hd : ∀ x ∈ I, HasDerivAt f (f' x) x) {l : Filter ℝ} [l.NeBot] (hl : ∀ z ∈ I, ∀ᶠ x in l, x ∈ I ∧ z < x)
    (h0 : Tendsto f l (𝓝 0)) (h : TurnsFrom σ (k + 1) f I) : TurnsFrom (-σ) (k + 1) f' I := by
  obtain ⟨z, hz, h'⟩ := h
  have a := h' k (by omega)
  have t : Tendsto (fun x => σ * (-1) ^ k * f x) l (𝓝 0) := by simpa using h0.const_mul (σ * (-1) ^ k)
  obtain ⟨x, ⟨hx, hxz⟩, hx0⟩ := ((hl _ a.1).and (t.eventually (gt_mem_nhds a.2))).exists
  obtain ⟨w, h1, h2, h3, h4⟩ := slope_in_between hI hd a.1 hx hxz (s := -σ * (-1) ^ k) (by linarith)
  obtain ⟨y, hy, hy'⟩ := slope_turns (I := I ∩ Iic (z k)) (hI.inter ordConnected_Iic) (fun x hx => hd x hx.1) (⟨z, hz, fun i hi => ⟨⟨(h' i hi).1, by
    rcases Nat.eq_or_lt_of_le (Nat.lt_succ_iff.mp hi) with rfl | q
    · exact mem_Iic.mpr le_rfl
    · exact mem_Iic.mpr (hz i k q (by omega)).le⟩, (h' i hi).2⟩⟩ : TurnsFrom σ (k + 1) f (I ∩ Iic (z k)))
  exact turns_snoc hy (fun i hi => ⟨(hy' i hi).1.1, (hy' i hi).2⟩) h1 h4 fun i hi => (hy' i hi).1.2.trans_lt h2

/-- Both ends. -/
theorem slope_turns_both (hI : I.OrdConnected) (hd : ∀ x ∈ I, HasDerivAt f (f' x) x) {l r : Filter ℝ} [l.NeBot] [r.NeBot] (hl : ∀ z ∈ I, ∀ᶠ x in l, x ∈ I ∧ x < z)
    (hr : ∀ z ∈ I, ∀ᶠ x in r, x ∈ I ∧ z < x) (h0 : Tendsto f l (𝓝 0)) (h1 : Tendsto f r (𝓝 0)) (h : TurnsFrom σ (k + 1) f I) : TurnsFrom σ (k + 2) f' I := by
  obtain ⟨z, hz, h'⟩ := h
  have a := h' 0 (by omega)
  simp only [pow_zero, mul_one] at a
  have t : Tendsto (fun x => σ * f x) l (𝓝 0) := by simpa using h0.const_mul σ
  obtain ⟨x, ⟨hx, hxz⟩, hx0⟩ := ((hl _ a.1).and (t.eventually (gt_mem_nhds a.2))).exists
  obtain ⟨w, b1, b2, b3, b4⟩ := slope_in_between hI hd hx a.1 hxz (s := σ) hx0
  obtain ⟨y, hy, hy'⟩ := slope_turns_right (I := I ∩ Ici (z 0)) (hI.inter ordConnected_Ici) (fun x hx => hd x hx.1)
    (fun u hu => by filter_upwards [hr u hu.1] with x hx using ⟨⟨hx.1, le_of_lt (lt_of_le_of_lt hu.2 hx.2)⟩, hx.2⟩) h1 (⟨z, hz, fun i hi => ⟨⟨(h' i hi).1, by
    rcases Nat.eq_zero_or_pos i with rfl | q
    · exact mem_Ici.mpr le_rfl
    · exact mem_Ici.mpr (hz 0 i q hi).le⟩, (h' i hi).2⟩⟩ : TurnsFrom σ (k + 1) f (I ∩ Ici (z 0)))
  exact turns_cons (σ := σ) (x := w) hy (fun i hi => ⟨(hy' i hi).1.1, (hy' i hi).2⟩) b1 b4 fun hk => b3.trans_le (hy' 0 hk).1.2

end Slope

end Surpyval.MeasureOffsetMomentsTurns

#print axioms Surpyval.MeasureOffsetMomentsTurns.same_mean_turns
#print axioms Surpyval.MeasureOffsetMomentsTurns.same_square_turns
#print axioms Surpyval.MeasureOffsetMomentsTurns.same_cube_turns
#print axioms Surpyval.MeasureOffsetMomentsTurns.same_moments_turns
#print axioms Surpyval.MeasureOffsetMomentsTurns.next_moment
