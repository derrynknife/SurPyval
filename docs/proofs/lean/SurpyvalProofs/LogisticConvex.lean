import SurpyvalProofs.Row

/-!
# The solved Logistic: sums of convex functions of one number each

Lemma 1 and Theorem 1 of `docs/proofs/logistic_solved.rst`, for the sum that minus the log-likelihood comes to. What the sum has to do with the likelihood of rows is in `LogisticSolved.lean`.

`Looks.G` is a sum of `n log(1 + e^(-r'θ))` over the *looks* `(n, r)`, and of what the *ends* add: `-log b` for a failure at a known age, and `-log(1 - e^(-τ b))` for one between two ages, where `b = v'θ`.
-/

open Real Set Filter Topology

namespace Surpyval.LS

/-! ## Lemma 1: the functions of one number -/

/-- `ψ` of the page, its slope and its second slope `F S`. -/
noncomputable def lookVal (z : ℝ) : ℝ := log (1 + exp (-z))
noncomputable def lookSlope (z : ℝ) : ℝ := -(1 / (1 + exp z))
noncomputable def lookBend (z : ℝ) : ℝ := 1 / (1 + exp z) * (1 / (1 + exp (-z)))

lemma lookVal_nonneg (z : ℝ) : 0 ≤ lookVal z := log_nonneg (by linarith [exp_pos (-z)])

lemma lookVal_ge (z : ℝ) : -z ≤ lookVal z := by
  rw [lookVal, ← log_exp (-z), log_exp]
  exact (le_log_iff_exp_le (by positivity)).2 (by linarith)

lemma lookVal_anti : StrictAnti lookVal := fun x y h =>
  log_lt_log (by positivity) (by linarith [exp_lt_exp.2 (neg_lt_neg h)])

lemma share_eq (z : ℝ) : 1 / (1 + exp (-z)) = 1 - 1 / (1 + exp z) := by
  have : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have a := exp_pos z; have b := exp_pos (-z)
  field_simp; linarith

lemma hasDeriv_lookVal (z : ℝ) : HasDerivAt lookVal (lookSlope z) z := by
  have h1 : HasDerivAt (fun z : ℝ => 1 + exp (-z)) (-exp (-z)) z := by simpa using ((hasDerivAt_id z).neg.exp).const_add 1
  refine (h1.log (by positivity)).congr_deriv ?_
  have : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have a := exp_pos z; have b := exp_pos (-z)
  rw [lookSlope]; field_simp; linarith

lemma hasDeriv_lookSlope (z : ℝ) : HasDerivAt lookSlope (lookBend z) z := by
  have h1 : HasDerivAt (fun z : ℝ => 1 + exp z) (exp z) z := (hasDerivAt_exp z).const_add 1
  have h2 := (h1.inv (by positivity)).neg
  have e : lookSlope = -fun z : ℝ => (1 + exp z)⁻¹ := by funext z; simp [lookSlope]
  rw [e]
  refine h2.congr_deriv ?_
  have : exp (-z) * exp z = 1 := by rw [← exp_add]; simp
  have a := exp_pos z; have b := exp_pos (-z)
  rw [lookBend]; field_simp; linear_combination this

lemma lookBend_pos (z : ℝ) : 0 < lookBend z := by unfold lookBend; positivity

lemma lookBend_neg (z : ℝ) : lookBend (-z) = lookBend z := by rw [lookBend, lookBend, neg_neg, mul_comm]

/-- The log of `F S` changes by less than `z` does. -/
lemma lookBend_slow (z d : ℝ) : exp (-|d|) * lookBend z ≤ lookBend (z + d) := by
  -- each of the two factors, for a step up and for a step down
  have up : ∀ z d : ℝ, 0 ≤ d → exp (-d) * lookBend z ≤ lookBend (z + d) := fun z d hd => by
    have a : exp (-d) * (1 / (1 + exp z)) ≤ 1 / (1 + exp (z + d)) := by
      rw [mul_one_div, div_le_div_iff₀ (by positivity) (by positivity), exp_add]
      have e : exp (-d) * exp d = 1 := by rw [← exp_add]; simp
      have h1 : exp (-d) ≤ 1 := exp_le_one_iff.2 (by linarith)
      nlinarith [exp_pos z]
    have b : 1 / (1 + exp (-z)) ≤ 1 / (1 + exp (-(z + d))) :=
      one_div_le_one_div_of_le (by positivity) (by linarith [exp_le_exp.2 (show -(z + d) ≤ -z by linarith)])
    calc _ = exp (-d) * (1 / (1 + exp z)) * (1 / (1 + exp (-z))) := by rw [lookBend]; ring
      _ ≤ _ := mul_le_mul a b (by positivity) (by positivity)
  rcases le_total 0 d with h | h
  · rw [abs_of_nonneg h]; exact up z d h
  · have := up (-z) (-d) (by linarith)
    rw [show -z + -d = -(z + d) by ring, lookBend_neg, lookBend_neg] at this
    rwa [abs_of_nonpos h]

/-- What a row adds besides its looks: nothing, or for a failure at a known age, or for one between two ages that are `τ` apart. -/
inductive End where
  | free
  | spread
  | gap (τ : ℝ)

/-- The ages of a gap differ. -/
def End.Legal : End → Prop
  | .gap τ => 0 < τ
  | _ => True

noncomputable def End.val : End → ℝ → ℝ
  | .free, _ => 0
  | .spread, b => -log b
  | .gap τ, b => -log (1 - exp (-(τ * b)))

noncomputable def End.slope : End → ℝ → ℝ
  | .free, _ => 0
  | .spread, b => -b⁻¹
  | .gap τ, b => -rateSlope τ b

noncomputable def End.bend : End → ℝ → ℝ
  | .free, _ => 0
  | .spread, b => (b⁻¹) ^ 2
  | .gap τ, b => (τ / (2 * sinh (τ * b / 2))) ^ 2

lemma End.hasDeriv_val {e : End} (he : e.Legal) {b : ℝ} (hb : e ≠ .free → 0 < b) : HasDerivAt e.val (e.slope b) b := by
  cases e with
  | free => exact hasDerivAt_const b 0
  | spread => exact (hasDerivAt_log (hb (by simp)).ne').neg
  | gap τ => exact (hasDeriv_logMass he (hb (by simp))).neg

lemma End.hasDeriv_slope {e : End} (he : e.Legal) {b : ℝ} (hb : e ≠ .free → 0 < b) : HasDerivAt e.slope (e.bend b) b := by
  cases e with
  | free => exact hasDerivAt_const b 0
  | spread =>
    have h := (hb (by simp)).ne'
    refine ((hasDerivAt_inv h).neg).congr_deriv ?_
    simp [End.bend]
  | gap τ => exact ((hasDeriv_rateSlope he (hb (by simp))).neg).congr_deriv (by simp [End.bend])

lemma End.bend_nonneg (e : End) (b : ℝ) : 0 ≤ e.bend b := by cases e <;> simp only [End.bend] <;> positivity

lemma End.bend_pos {e : End} (he : e.Legal) (h : e ≠ .free) {b : ℝ} (hb : 0 < b) : 0 < e.bend b := by
  cases e with
  | free => exact absurd rfl h
  | spread => exact pow_pos (inv_pos.2 hb) 2
  | gap τ =>
    have : 0 < τ := he
    have : 0 < sinh (τ * b / 2) := sinh_pos_iff.2 (by positivity)
    simp only [End.bend]; positivity

lemma End.val_anti {e : End} (he : e.Legal) {b c : ℝ} (hb : e ≠ .free → 0 < b) (hbc : b ≤ c) : e.val c ≤ e.val b := by
  cases e with
  | free => exact le_rfl
  | spread => exact neg_le_neg (log_le_log (hb (by simp)) hbc)
  | gap τ =>
    have h0 : 0 < τ := he
    have hb := hb (by simp)
    have h1 : exp (-(τ * b)) < 1 := exp_lt_one_iff.2 (by nlinarith)
    have h2 : exp (-(τ * c)) ≤ exp (-(τ * b)) := exp_le_exp.2 (by nlinarith)
    exact neg_le_neg (log_le_log (by linarith) (by linarith))

/-! ## The sum -/

/-- The looks and the ends, with the counts or weights, and the vector `v` that gives `b`. -/
structure Looks (m J K : Type*) where
  n : J → ℝ
  r : J → m → ℝ
  w : K → ℝ
  e : K → End
  v : m → ℝ

variable {m J K : Type*} [Fintype m] [Fintype J] [Fintype K]

structure Looks.Legal (S : Looks m J K) : Prop where
  n_pos : ∀ j, 0 < S.n j
  w_pos : ∀ k, 0 < S.w k
  legal : ∀ k, (S.e k).Legal

/-- Some unit failed at a known age or between two. -/
def Looks.HasEnd (S : Looks m J K) : Prop := ∃ k, S.e k ≠ .free

/-- Where the sum makes sense: `b > 0`, if some unit failed at a known age or between two, and everywhere otherwise. -/
def Looks.Dom (S : Looks m J K) : Set (m → ℝ) := {θ | S.HasEnd → 0 < S.v ⬝ᵥ θ}

noncomputable def Looks.G (S : Looks m J K) (θ : m → ℝ) : ℝ :=
  ∑ j, S.n j * lookVal (S.r j ⬝ᵥ θ) + ∑ k, S.w k * (S.e k).val (S.v ⬝ᵥ θ)

/-- The slope of `G` at `θ` along `h`. -/
noncomputable def Looks.slope (S : Looks m J K) (θ h : m → ℝ) : ℝ :=
  ∑ j, S.n j * (lookSlope (S.r j ⬝ᵥ θ) * (S.r j ⬝ᵥ h)) + ∑ k, S.w k * ((S.e k).slope (S.v ⬝ᵥ θ) * (S.v ⬝ᵥ h))

/-- The second slope of `G` at `θ` along `h`: `h'Hh`. -/
noncomputable def Looks.bend (S : Looks m J K) (θ h : m → ℝ) : ℝ :=
  ∑ j, S.n j * (lookBend (S.r j ⬝ᵥ θ) * (S.r j ⬝ᵥ h) ^ 2) + ∑ k, S.w k * ((S.e k).bend (S.v ⬝ᵥ θ) * (S.v ⬝ᵥ h) ^ 2)

/-- The rows determine the unknowns. -/
def Looks.Determined (S : Looks m J K) : Prop := ∀ h : m → ℝ, (∀ j, S.r j ⬝ᵥ h = 0) → (S.HasEnd → S.v ⬝ᵥ h = 0) → h = 0

variable {S : Looks m J K} {θ θ' h : m → ℝ}

lemma dot_line (r θ h : m → ℝ) (t : ℝ) : r ⬝ᵥ (θ + t • h) = r ⬝ᵥ θ + t * (r ⬝ᵥ h) := by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]

lemma hasDeriv_dot (r θ h : m → ℝ) (t : ℝ) : HasDerivAt (fun t : ℝ => r ⬝ᵥ (θ + t • h)) (r ⬝ᵥ h) t := by
  simp only [dot_line]
  simpa using ((hasDerivAt_id t).mul_const (r ⬝ᵥ h)).const_add (r ⬝ᵥ θ)

/-- `slope` is the slope along a line. -/
lemma Looks.hasDeriv_G (hS : S.Legal) {t : ℝ} (ht : θ + t • h ∈ S.Dom) : HasDerivAt (fun t : ℝ => S.G (θ + t • h)) (S.slope (θ + t • h) h) t := by
  refine (HasDerivAt.fun_sum fun j _ => ?_).add (HasDerivAt.fun_sum fun k _ => ?_)
  · exact ((hasDeriv_lookVal _).comp t (hasDeriv_dot (S.r j) θ h t)).const_mul (S.n j)
  · exact ((End.hasDeriv_val (hS.legal k) fun hk => ht ⟨k, hk⟩).comp t (hasDeriv_dot S.v θ h t)).const_mul (S.w k)

/-- `bend` is the second slope along a line. -/
lemma Looks.hasDeriv_slope (hS : S.Legal) {t : ℝ} (ht : θ + t • h ∈ S.Dom) : HasDerivAt (fun t : ℝ => S.slope (θ + t • h) h) (S.bend (θ + t • h) h) t := by
  refine (HasDerivAt.fun_sum fun j _ => ?_).add (HasDerivAt.fun_sum fun k _ => ?_)
  · refine ((((hasDeriv_lookSlope _).comp t (hasDeriv_dot (S.r j) θ h t)).mul_const (S.r j ⬝ᵥ h)).const_mul (S.n j)).congr_deriv ?_
    ring
  · refine ((((End.hasDeriv_slope (hS.legal k) fun hk => ht ⟨k, hk⟩).comp t (hasDeriv_dot S.v θ h t)).mul_const (S.v ⬝ᵥ h)).const_mul (S.w k)).congr_deriv ?_
    ring

lemma Looks.bend_nonneg (hS : S.Legal) (θ h : m → ℝ) : 0 ≤ S.bend θ h :=
  add_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (hS.n_pos j).le (mul_nonneg (lookBend_pos _).le (sq_nonneg _)))
    (Finset.sum_nonneg fun k _ => mul_nonneg (hS.w_pos k).le (mul_nonneg (End.bend_nonneg _ _) (sq_nonneg _)))

/-- **Theorem 1**, the second slopes: positive in every direction, everywhere, if the rows determine the unknowns. -/
theorem Looks.bend_pos (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) (hh : h ≠ 0) : 0 < S.bend θ h := by
  refine lt_of_le_of_ne (S.bend_nonneg hS θ h) fun e => hh (hd h (fun j => ?_) fun hE => ?_)
  all_goals
    have a := Finset.sum_nonneg fun j (_ : j ∈ Finset.univ) => mul_nonneg (hS.n_pos j).le (mul_nonneg (lookBend_pos (S.r j ⬝ᵥ θ)).le (sq_nonneg (S.r j ⬝ᵥ h)))
    have b := Finset.sum_nonneg fun k (_ : k ∈ Finset.univ) => mul_nonneg (hS.w_pos k).le (mul_nonneg (End.bend_nonneg (S.e k) (S.v ⬝ᵥ θ)) (sq_nonneg (S.v ⬝ᵥ h)))
    rw [Looks.bend] at e
  · have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => mul_nonneg (hS.n_pos j).le (mul_nonneg (lookBend_pos (S.r j ⬝ᵥ θ)).le (sq_nonneg (S.r j ⬝ᵥ h)))).1 (by linarith) j (Finset.mem_univ j)
    simpa [(hS.n_pos j).ne', (lookBend_pos _).ne'] using this
  · obtain ⟨k, hk⟩ := hE
    have := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => mul_nonneg (hS.w_pos k).le (mul_nonneg (End.bend_nonneg (S.e k) (S.v ⬝ᵥ θ)) (sq_nonneg (S.v ⬝ᵥ h)))).1 (by linarith) k (Finset.mem_univ k)
    simpa [(hS.w_pos k).ne', (End.bend_pos (hS.legal k) hk (hθ ⟨k, hk⟩)).ne'] using this

omit [Fintype J] [Fintype K] in
lemma Looks.convex_dom : Convex ℝ S.Dom := fun x hx y hy a b ha hb hab hE => by
  have h1 := hx hE; have h2 := hy hE
  rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  rcases ha.eq_or_lt with rfl | ha
  · rw [zero_add] at hab; rw [hab]; linarith
  · have := mul_pos ha h1; have := mul_nonneg hb h2.le; linarith

omit [Fintype J] [Fintype K] in
lemma Looks.line_mem {t : ℝ} (hθ : θ ∈ S.Dom) (hθ' : θ' ∈ S.Dom) (h0 : 0 ≤ t) (h1 : t ≤ 1) : θ + t • (θ' - θ) ∈ S.Dom := by
  have := S.convex_dom hθ hθ' (sub_nonneg.2 h1) h0 (by ring)
  convert this using 1
  module

/-- A place where no direction goes down is the lowest: `G` is above its tangent plane. -/
lemma Looks.above_tangent (hS : S.Legal) (hθ : θ ∈ S.Dom) (hθ' : θ' ∈ S.Dom) : S.G θ + S.slope θ (θ' - θ) ≤ S.G θ' := by
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, θ + t • (θ' - θ) ∈ S.Dom := fun t ht => S.line_mem hθ hθ' ht.1 ht.2
  have mono : MonotoneOn (fun t : ℝ => S.slope (θ + t • (θ' - θ)) (θ' - θ)) (Icc 0 1) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun t ht => (S.hasDeriv_slope hS (mem t ht)).continuousAt.continuousWithinAt)
      (fun t ht => (S.hasDeriv_slope hS (mem t (interior_subset ht))).differentiableAt.differentiableWithinAt)
      fun t ht => by rw [(S.hasDeriv_slope hS (mem t (interior_subset ht))).deriv]; exact S.bend_nonneg hS _ _
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => S.G (θ + t • (θ' - θ))) _ one_pos
    (fun t ht => (S.hasDeriv_G hS (mem t ht)).continuousAt.continuousWithinAt) fun t ht => S.hasDeriv_G hS (mem t ⟨ht.1.le, ht.2.le⟩)
  have := mono (left_mem_Icc.2 zero_le_one) ⟨hc.1.le, hc.2.le⟩ hc.1.le
  simp only [zero_smul, add_zero, one_smul, sub_zero, div_one, add_sub_cancel] at this e
  linarith

/-- And strictly above it elsewhere, if the rows determine the unknowns. -/
lemma Looks.above_tangent_strict (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) (hθ' : θ' ∈ S.Dom) (hne : θ' ≠ θ) : S.G θ + S.slope θ (θ' - θ) < S.G θ' := by
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, θ + t • (θ' - θ) ∈ S.Dom := fun t ht => S.line_mem hθ hθ' ht.1 ht.2
  have mono : StrictMonoOn (fun t : ℝ => S.slope (θ + t • (θ' - θ)) (θ' - θ)) (Icc 0 1) :=
    strictMonoOn_of_deriv_pos (convex_Icc 0 1) (fun t ht => (S.hasDeriv_slope hS (mem t ht)).continuousAt.continuousWithinAt)
      fun t ht => by rw [(S.hasDeriv_slope hS (mem t (interior_subset ht))).deriv]; exact S.bend_pos hS hd (mem t (interior_subset ht)) (sub_ne_zero.2 hne)
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => S.G (θ + t • (θ' - θ))) _ one_pos
    (fun t ht => (S.hasDeriv_G hS (mem t ht)).continuousAt.continuousWithinAt) fun t ht => S.hasDeriv_G hS (mem t ⟨ht.1.le, ht.2.le⟩)
  have := mono (left_mem_Icc.2 zero_le_one) ⟨hc.1.le, hc.2.le⟩ hc.1
  simp only [zero_smul, add_zero, one_smul, sub_zero, div_one, add_sub_cancel] at this e
  linarith

lemma Looks.slope_smul (θ h : m → ℝ) (a : ℝ) : S.slope θ (a • h) = a * S.slope θ h := by
  simp only [Looks.slope, dotProduct_smul, smul_eq_mul, mul_add, Finset.mul_sum]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => by ring

lemma Looks.slope_add (θ h h' : m → ℝ) : S.slope θ (h + h') = S.slope θ h + S.slope θ h' := by
  simp only [Looks.slope, dotProduct_add, mul_add, Finset.sum_add_distrib]; ring

lemma Looks.bend_smul (θ h : m → ℝ) (a : ℝ) : S.bend θ (a • h) = a ^ 2 * S.bend θ h := by
  simp only [Looks.bend, dotProduct_smul, smul_eq_mul, mul_add, Finset.mul_sum]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => by ring

/-- **Theorem 1.** `G` is convex. -/
theorem Looks.convexOn_G (hS : S.Legal) : ConvexOn ℝ S.Dom S.G := by
  refine ⟨S.convex_dom, fun x hx y hy a b ha hb hab => ?_⟩
  have hz := S.convex_dom hx hy ha hb hab
  obtain rfl : b = 1 - a := by linarith
  have h1 := S.above_tangent hS hz hx
  have h2 := S.above_tangent hS hz hy
  have e : a * S.slope (a • x + (1 - a) • y) (x - (a • x + (1 - a) • y)) + (1 - a) * S.slope (a • x + (1 - a) • y) (y - (a • x + (1 - a) • y)) = 0 := by
    rw [← S.slope_smul, ← S.slope_smul, ← S.slope_add]
    have : a • (x - (a • x + (1 - a) • y)) + (1 - a) • (y - (a • x + (1 - a) • y)) = 0 := by
      module
    rw [this]; simp [Looks.slope]
  simp only [smul_eq_mul]
  nlinarith [mul_le_mul_of_nonneg_left h1 ha, mul_le_mul_of_nonneg_left h2 hb]

/-- **Theorem 1.** And strictly, if the rows determine the unknowns. -/
theorem Looks.strictConvexOn_G (hS : S.Legal) (hd : S.Determined) : StrictConvexOn ℝ S.Dom S.G := by
  refine ⟨S.convex_dom, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have hz := S.convex_dom hx hy ha.le hb.le hab
  obtain rfl : b = 1 - a := by linarith
  have h1 := S.above_tangent_strict hS hd hz hx fun e => hxy (by
    have : (1 - a) • (x - y) = 0 := by
      have : x - (a • x + (1 - a) • y) = 0 := sub_eq_zero.2 e
      rw [← this]; module
    exact sub_eq_zero.1 ((smul_eq_zero.1 this).resolve_left hb.ne'))
  have h2 := S.above_tangent hS hz hy
  have e : a * S.slope (a • x + (1 - a) • y) (x - (a • x + (1 - a) • y)) + (1 - a) * S.slope (a • x + (1 - a) • y) (y - (a • x + (1 - a) • y)) = 0 := by
    rw [← S.slope_smul, ← S.slope_smul, ← S.slope_add]
    have : a • (x - (a • x + (1 - a) • y)) + (1 - a) • (y - (a • x + (1 - a) • y)) = 0 := by module
    rw [this]; simp [Looks.slope]
  simp only [smul_eq_mul]
  nlinarith [mul_lt_mul_of_pos_left h1 ha, mul_le_mul_of_nonneg_left h2 hb.le]

/-- **Theorem 1.** Where the slope is 0 in every direction `G` is the lowest, and lower than anywhere else if the rows determine the unknowns. -/
theorem Looks.flat_lowest (hS : S.Legal) (hd : S.Determined) (hθ : θ ∈ S.Dom) (h0 : ∀ h, S.slope θ h = 0) (hθ' : θ' ∈ S.Dom) (hne : θ' ≠ θ) : S.G θ < S.G θ' := by
  have := S.above_tangent_strict hS hd hθ hθ' hne
  rwa [h0, add_zero] at this

end Surpyval.LS
