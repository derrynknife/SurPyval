import SurpyvalProofs.FrailtyCoxFit
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.Matrix.Spectrum

/-!
# Shared frailty: the Laplace criterion of one random intercept

The function `ℓ_I(s)` of `docs/proofs/frailty.rst`, "One random intercept, by Laplace's approximation": its parts,
the slopes of the partial likelihood in the effects, and that the bracket has one best point at each `s`.
-/

open Real Set Filter Topology Matrix
open Surpyval.FrailtyCox Surpyval.FrailtyCoxFit

namespace Surpyval.FrailtyLaplace

set_option linter.unusedSectionVars false

variable {υ τ γ χ : Type*} [DecidableEq υ] [Fintype τ] [Fintype γ] [DecidableEq γ] [Fintype χ] (d : Cox υ τ γ χ)

/-! ## The slopes of `PL` in the effects -/

/-- The part of the group `g` in a denominator. -/
noncomputable def num (x : υ → ℝ) (t : τ) (j : ℕ) (g : γ) : ℝ :=
  ∑ i ∈ d.risk t with d.group i = g, d.weight t j i * exp (x i)

/-- The share `p_g` of the group `g` in the `j`-th denominator at the time `t`. -/
noncomputable def part (x : υ → ℝ) (t : τ) (j : ℕ) (g : γ) : ℝ := num d x t j g / d.denom x t j

/-- The slope of `PL` in the effect of the group `g`: its failures less its shares. -/
noncomputable def slope (β : χ → ℝ) (b : γ → ℝ) (g : γ) : ℝ :=
  ∑ t, ((((d.failed t).filter fun i => d.group i = g).card : ℝ) -
    ∑ j ∈ Finset.range (d.failed t).card, part d (d.pred β b) t j g)

/-- `𝓘`: minus the second derivative of `PL` in the effects. -/
noncomputable def info (β : χ → ℝ) (b : γ → ℝ) : Matrix γ γ ℝ := Matrix.of fun g h =>
  ∑ t, ∑ j ∈ Finset.range (d.failed t).card,
    ((if g = h then part d (d.pred β b) t j g else 0) - part d (d.pred β b) t j g * part d (d.pred β b) t j h)

lemma denom_eq (x : υ → ℝ) (t : τ) (j : ℕ) : d.denom x t j = ∑ g, num d x t j g :=
  (Finset.sum_fiberwise (d.risk t) d.group fun i => d.weight t j i * exp (x i)).symm

variable {d} in
lemma num_nonneg {x : υ → ℝ} {t : τ} {j : ℕ} (hj : j < (d.failed t).card) (g : γ) : 0 ≤ num d x t j g :=
  Finset.sum_nonneg fun i _ => mul_nonneg (weight_pos d t hj i).le (exp_pos _).le

variable {d} in
lemma part_nonneg {x : υ → ℝ} {t : τ} {j : ℕ} (hj : j < (d.failed t).card) (g : γ) : 0 ≤ part d x t j g :=
  div_nonneg (num_nonneg hj g) (denom_pos d x t hj).le

variable {d} in
lemma part_sum {x : υ → ℝ} {t : τ} {j : ℕ} (hj : j < (d.failed t).card) : ∑ g, part d x t j g = 1 := by
  unfold part
  rw [← Finset.sum_div, ← denom_eq, div_self (denom_pos d x t hj).ne']

lemma num_along (β : χ → ℝ) (b v : γ → ℝ) (t : τ) (j : ℕ) (g : γ) (s : ℝ) :
    HasDerivAt (fun s : ℝ => num d (d.pred β (b + s • v)) t j g) (num d (d.pred β (b + s • v)) t j g * v g) s := by
  unfold num
  rw [Finset.sum_mul]
  refine HasDerivAt.fun_sum fun i hi => ?_
  have hg : d.group i = g := (Finset.mem_filter.mp hi).2
  have h1 : HasDerivAt (fun s : ℝ => d.pred β (b + s • v) i) (v g) s := by
    unfold Cox.pred
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, hg]
    exact ((((hasDerivAt_id' s).mul_const (v g)).const_add _).const_add _).congr_deriv (one_mul _)
  exact (h1.exp.const_mul (d.weight t j i)).congr_deriv (by ring)

lemma denom_along (β : χ → ℝ) (b v : γ → ℝ) (t : τ) (j : ℕ) (s : ℝ) :
    HasDerivAt (fun s : ℝ => d.denom (d.pred β (b + s • v)) t j)
      (∑ g, num d (d.pred β (b + s • v)) t j g * v g) s := by
  simp only [denom_eq]
  exact HasDerivAt.fun_sum fun g _ => num_along d β b v t j g s

/-- `slope` is the slope of `PL` in the effects, in every direction. -/
theorem PL_along (β : χ → ℝ) (b v : γ → ℝ) (s : ℝ) :
    HasDerivAt (fun s : ℝ => d.PL β (b + s • v)) (∑ g, slope d β (b + s • v) g * v g) s := by
  have e : ∑ g, slope d β (b + s • v) g * v g = ∑ t, (∑ i ∈ d.failed t, v (d.group i) -
      ∑ j ∈ Finset.range (d.failed t).card, ∑ g, part d (d.pred β (b + s • v)) t j g * v g) := by
    unfold slope
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => ?_
    simp only [sub_mul, Finset.sum_sub_distrib, Finset.sum_mul]
    congr 1
    · rw [← Finset.sum_fiberwise (d.failed t) d.group fun i => v (d.group i)]
      refine Finset.sum_congr rfl fun g _ => ?_
      rw [Finset.sum_congr rfl (g := fun _ => v g) fun i hi => by rw [(Finset.mem_filter.1 hi).2]]
      simp
    · rw [Finset.sum_comm]
  rw [e]
  unfold Cox.PL Cox.partialLik Cox.term
  refine HasDerivAt.fun_sum fun t _ => HasDerivAt.fun_sub (HasDerivAt.fun_sum fun i _ => ?_)
    (HasDerivAt.fun_sum fun j hj => ?_)
  · unfold Cox.pred
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    exact ((((hasDerivAt_id' s).mul_const _).const_add _).const_add _).congr_deriv (one_mul _)
  · refine ((denom_along d β b v t j s).log (denom_pos d _ t (by simpa using hj)).ne').congr_deriv ?_
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun g _ => by unfold part; ring

/-- `info` is minus the second derivative of `PL` in the effects: in every direction `v` it is `v ⬝ᵥ 𝓘 v`. -/
theorem slope_along (β : χ → ℝ) (b v : γ → ℝ) :
    HasDerivAt (fun s : ℝ => ∑ g, slope d β (b + s • v) g * v g) (-(v ⬝ᵥ (info d β b *ᵥ v))) 0 := by
  have p (t : τ) (j : ℕ) (hj : j < (d.failed t).card) (g : γ) :
      HasDerivAt (fun s : ℝ => part d (d.pred β (b + s • v)) t j g)
        (part d (d.pred β b) t j g * v g - part d (d.pred β b) t j g * ∑ h, part d (d.pred β b) t j h * v h) 0 := by
    have h1 := (num_along d β b v t j g 0).fun_div (denom_along d β b v t j 0) (denom_pos d _ t hj).ne'
    simp only [zero_smul, add_zero] at h1
    refine h1.congr_deriv ?_
    have h0 := (denom_pos d (d.pred β b) t hj).ne'
    have e : ∑ h, part d (d.pred β b) t j h * v h = (∑ h, num d (d.pred β b) t j h * v h) / d.denom (d.pred β b) t j := by
      rw [Finset.sum_div]; exact Finset.sum_congr rfl fun h _ => by unfold part; ring
    rw [e]; unfold part; field_simp
  have h2 : HasDerivAt (fun s : ℝ => ∑ g, slope d β (b + s • v) g * v g)
      (∑ g, (∑ t, (0 - ∑ j ∈ Finset.range (d.failed t).card, (part d (d.pred β b) t j g * v g -
        part d (d.pred β b) t j g * ∑ h, part d (d.pred β b) t j h * v h))) * v g) 0 := by
    unfold slope
    refine HasDerivAt.fun_sum fun g _ => HasDerivAt.mul_const (HasDerivAt.fun_sum fun t _ => ?_) _
    exact (hasDerivAt_const _ _).fun_sub (HasDerivAt.fun_sum fun j hj => p t j (by simpa using hj) g)
  refine h2.congr_deriv ?_
  unfold info Matrix.mulVec dotProduct
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun g _ => ?_
  simp only [Matrix.of_apply, Finset.sum_mul, zero_sub, Finset.mul_sum]
  rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Finset.sum_comm, neg_mul, Finset.sum_mul, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [sub_mul, mul_sub, Finset.sum_sub_distrib, ite_mul, zero_mul, mul_ite, mul_zero, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true, Finset.mul_sum, Finset.sum_mul]
  rw [neg_inj]
  congr 1
  · ring
  · exact Finset.sum_congr rfl fun h _ => by ring

/-! ## The bracket and the criterion -/

/-- What is in the brackets of `ℓ_I(s)`. -/
noncomputable def bracket (s : ℝ) (β : χ → ℝ) (b : γ → ℝ) : ℝ := d.PL β b - b ⬝ᵥ b / (2 * s ^ 2)

/-- `(β, b)` is the best point of the bracket at `s`; at `s = 0` the effects are 0. -/
def IsBest (s : ℝ) (q : (χ → ℝ) × (γ → ℝ)) : Prop :=
  (s = 0 → q.2 = 0) ∧ ∀ q' : (χ → ℝ) × (γ → ℝ), (s = 0 → q'.2 = 0) → bracket d s q'.1 q'.2 ≤ bracket d s q.1 q.2

open Classical in
/-- `ℓ_I(s)`: the highest value of the bracket, less half the log of `det (I + s² 𝓘)`, with `𝓘` at the best point.
(That there is one best point is `best_exists_unique`.) -/
noncomputable def lap (s : ℝ) : ℝ :=
  if h : ∃ q, IsBest d s q then
    bracket d s h.choose.1 h.choose.2 - 1 / 2 * log (det (1 + s ^ 2 • info d h.choose.1 h.choose.2)) else 0

/-- The bracket with `b = s c`. -/
noncomputable def scaled (s : ℝ) (β : χ → ℝ) (c : γ → ℝ) : ℝ := d.PL β (s • c) - c ⬝ᵥ c / 2

lemma bracket_eq (s : ℝ) (β : χ → ℝ) {b : γ → ℝ} (h : s = 0 → b = 0) :
    bracket d s β b = scaled d s β (s⁻¹ • b) := by
  unfold bracket scaled
  rcases eq_or_ne s 0 with rfl | hs
  · simp [h rfl]
  · rw [smul_smul, mul_inv_cancel₀ hs, one_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    field_simp

lemma sq_nonneg' (c : γ → ℝ) : 0 ≤ c ⬝ᵥ c := Finset.sum_nonneg fun g _ => mul_self_nonneg _

lemma scaled_le (s : ℝ) (β : χ → ℝ) (c : γ → ℝ) : scaled d s β c ≤ bracket d s β (s • c) := by
  rcases eq_or_ne s 0 with rfl | hs
  · unfold scaled bracket; simp; linarith [sq_nonneg' c]
  · rw [bracket_eq d s β fun h => absurd h hs, smul_smul, inv_mul_cancel₀ hs, one_smul]

lemma IsBest.scaled {s : ℝ} {q : (χ → ℝ) × (γ → ℝ)} (h : IsBest d s q) (β : χ → ℝ) (c : γ → ℝ) :
    scaled d s β c ≤ scaled d s q.1 (s⁻¹ • q.2) := by
  rw [← bracket_eq d s q.1 h.1]
  exact (scaled_le d s β c).trans (h.2 (β, s • c) fun h => by simp [h])

lemma isBest_of_scaled {s : ℝ} {β : χ → ℝ} {c : γ → ℝ} (h : ∀ β' c', FrailtyLaplace.scaled d s β' c' ≤ FrailtyLaplace.scaled d s β c) :
    IsBest d s (β, s • c) :=
  ⟨fun h => by simp [h], fun q' h' => by
    rw [bracket_eq d s q'.1 h']; exact (h _ _).trans (scaled_le d s β c)⟩

lemma scaled_continuous : Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => scaled d q.1 q.2.1 q.2.2 := by
  unfold scaled
  have h1 : Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => (q.2.1, q.1 • q.2.2) := by fun_prop
  have h2 : Continuous fun q : ℝ × (χ → ℝ) × (γ → ℝ) => q.2.2 ⬝ᵥ q.2.2 := by unfold dotProduct; fun_prop
  exact ((PL_continuous d).comp h1).sub (h2.div_const 2)

/-- Where the scaled bracket is at least `-M` the effects are bounded, and at a bounded `s` the coefficients too. -/
lemma scaled_bounded (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) (M S : ℝ) :
    ∃ R, ∀ s ∈ Icc 0 S, ∀ β c, -M ≤ scaled d s β c → ‖β‖ ≤ R ∧ ‖c‖ ≤ 1 + 2 * |M| := by
  obtain ⟨R, hR⟩ := coef_bounded d hn ha M (S * (1 + 2 * |M|))
  refine ⟨R, fun s hs β c h => ?_⟩
  unfold scaled at h
  have h1 := PL_nonpos d β (s • c)
  have h2 := sq_nonneg' c
  have hc (g : γ) : |c g| ≤ 1 + 2 * |M| := by
    have h3 : c g * c g ≤ c ⬝ᵥ c :=
      Finset.single_le_sum (f := fun g => c g * c g) (fun g _ => mul_self_nonneg _) (Finset.mem_univ g)
    have h4 := le_abs_self M
    have h5 := abs_mul_abs_self (c g)
    nlinarith [sq_nonneg (|c g| - 1), abs_nonneg M]
  refine ⟨hR β _ (fun g => ?_) (by linarith), (pi_norm_le_iff_of_nonneg (by positivity)).mpr hc⟩
  rw [Pi.smul_apply, smul_eq_mul, abs_mul, abs_of_nonneg hs.1]
  exact mul_le_mul hs.2 (hc g) (abs_nonneg _) (hs.1.trans hs.2)

/-- A continuous function that is above a value of its own on a bounded set alone has a highest point. -/
lemma exists_best {f : (χ → ℝ) × (γ → ℝ) → ℝ} (cont : Continuous f) {β₀ : χ → ℝ} {c₀ : γ → ℝ} {R W : ℝ}
    (h : ∀ β c, f (β₀, c₀) ≤ f (β, c) → ‖β‖ ≤ R ∧ ‖c‖ ≤ W) : ∃ β c, ∀ β' c', f (β', c') ≤ f (β, c) := by
  have hK : IsCompact (Metric.closedBall (0 : χ → ℝ) R ×ˢ Metric.closedBall (0 : γ → ℝ) W) :=
    (isCompact_closedBall _ _).prod (isCompact_closedBall _ _)
  have mem (β c) (h' : f (β₀, c₀) ≤ f (β, c)) :
      (β, c) ∈ Metric.closedBall (0 : χ → ℝ) R ×ˢ Metric.closedBall (0 : γ → ℝ) W :=
    ⟨mem_closedBall_zero_iff.mpr (h β c h').1, mem_closedBall_zero_iff.mpr (h β c h').2⟩
  obtain ⟨⟨β, c⟩, -, hq⟩ := hK.exists_isMaxOn ⟨_, mem β₀ c₀ le_rfl⟩ cont.continuousOn
  refine ⟨β, c, fun β' c' => ?_⟩
  by_cases h' : f (β₀, c₀) ≤ f (β', c')
  · exact hq (mem β' c' h')
  · exact (not_le.mp h').le.trans (hq (mem β₀ c₀ le_rfl))

/-- There is a best point at each `s`. -/
lemma scaled_best (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) {s : ℝ} (hs : 0 ≤ s) :
    ∃ β c, ∀ β' c', scaled d s β' c' ≤ scaled d s β c := by
  obtain ⟨M, hM⟩ : ∃ M, -M = scaled d s 0 0 := ⟨_, neg_neg _⟩
  obtain ⟨R, hR⟩ := scaled_bounded d hn ha M s
  have in1 : Continuous fun q : (χ → ℝ) × (γ → ℝ) => ((s, q.1, q.2) : ℝ × (χ → ℝ) × (γ → ℝ)) := by fun_prop
  have cont := (scaled_continuous d).comp in1
  refine exists_best cont (β₀ := 0) (c₀ := 0) fun β c h => hR s ⟨hs, le_rfl⟩ β c ?_
  rw [hM]; exact h

/-! ## One best point -/

/-- The log of a sum of exponentials is strictly convex but for a shift. -/
lemma log_sum_half {ι : Type*} (r : Finset ι) (hr : r.Nonempty) {w x y : ι → ℝ} (hw : ∀ i ∈ r, 0 < w i) {i k : ι}
    (hi : i ∈ r) (hk : k ∈ r) (hne : x i - y i ≠ x k - y k) :
    log (∑ i ∈ r, w i * exp ((x i + y i) / 2)) <
      (log (∑ i ∈ r, w i * exp (x i)) + log (∑ i ∈ r, w i * exp (y i))) / 2 := by
  obtain ⟨X, hX⟩ : ∃ X, X = ∑ i ∈ r, w i * exp (x i) := ⟨_, rfl⟩
  obtain ⟨Y, hY⟩ : ∃ Y, Y = ∑ i ∈ r, w i * exp (y i) := ⟨_, rfl⟩
  have X0 : 0 < X := by rw [hX]; exact Finset.sum_pos (fun i h => mul_pos (hw i h) (exp_pos _)) hr
  have Y0 : 0 < Y := by rw [hY]; exact Finset.sum_pos (fun i h => mul_pos (hw i h) (exp_pos _)) hr
  rw [← hX, ← hY]
  have le (a b : ℝ) : exp ((a + b) / 2) ≤ (exp a + exp b) / 2 := by
    have := sq_nonneg (exp (a / 2) - exp (b / 2))
    have e1 : exp a = exp (a / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have e2 : exp b = exp (b / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have e3 : exp ((a + b) / 2) = exp (a / 2) * exp (b / 2) := by rw [← exp_add]; congr 1; ring
    rw [e1, e2, e3]; nlinarith
  have lt (a b : ℝ) (h : a ≠ b) : exp ((a + b) / 2) < (exp a + exp b) / 2 := by
    have : 0 < (exp (a / 2) - exp (b / 2)) ^ 2 := by
      have : exp (a / 2) - exp (b / 2) ≠ 0 := sub_ne_zero.mpr fun h' => h (by have := exp_injective h'; linarith)
      positivity
    have e1 : exp a = exp (a / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have e2 : exp b = exp (b / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have e3 : exp ((a + b) / 2) = exp (a / 2) * exp (b / 2) := by rw [← exp_add]; congr 1; ring
    rw [e1, e2, e3]; nlinarith
  -- the shares at `x` and at `y`
  have key : ∑ m ∈ r, w m * exp ((x m - log X + (y m - log Y)) / 2) < 1 := by
    have e1 : ∑ m ∈ r, w m * ((exp (x m - log X) + exp (y m - log Y)) / 2) = 1 := by
      have : ∀ m, w m * ((exp (x m - log X) + exp (y m - log Y)) / 2) =
          (w m * exp (x m)) / (2 * X) + (w m * exp (y m)) / (2 * Y) := by
        intro m; rw [exp_sub, exp_sub, exp_log X0, exp_log Y0]; field_simp
      rw [Finset.sum_congr rfl fun m _ => this m, Finset.sum_add_distrib, ← Finset.sum_div, ← Finset.sum_div, ← hX, ← hY]
      field_simp; norm_num
    rw [← e1]
    have some : x i - log X ≠ y i - log Y ∨ x k - log X ≠ y k - log Y := by
      by_contra hcon; push Not at hcon; exact hne (by linarith [hcon.1, hcon.2])
    refine Finset.sum_lt_sum (fun m hm => mul_le_mul_of_nonneg_left (le _ _) (hw m hm).le) ?_
    rcases some with h | h
    · exact ⟨i, hi, mul_lt_mul_of_pos_left (lt _ _ h) (hw i hi)⟩
    · exact ⟨k, hk, mul_lt_mul_of_pos_left (lt _ _ h) (hw k hk)⟩
  have e : ∑ m ∈ r, w m * exp ((x m + y m) / 2) =
      exp ((log X + log Y) / 2) * ∑ m ∈ r, w m * exp ((x m - log X + (y m - log Y)) / 2) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [mul_left_comm, ← exp_add]; congr 2; ring
  have p0 : 0 < ∑ m ∈ r, w m * exp ((x m - log X + (y m - log Y)) / 2) :=
    Finset.sum_pos (fun i h => mul_pos (hw i h) (exp_pos _)) hr
  rw [e, log_mul (exp_pos _).ne' p0.ne', log_exp]
  linarith [log_neg p0 key]

/-- `PL` is strictly concave in the coefficients at any effects, if none is aliased. -/
lemma PL_strict (ha : d.NoAlias) {β β' : χ → ℝ} (h : β ≠ β') (b : γ → ℝ) :
    (d.PL β b + d.PL β' b) / 2 < d.PL ((1 / 2 : ℝ) • β + (1 / 2 : ℝ) • β') b := by
  have h1 : ∃ t, ∃ f ∈ d.failed t, ∃ i ∈ d.risk t, d.z i ⬝ᵥ (β - β') ≠ d.z f ⬝ᵥ (β - β') := by
    by_contra hcon
    push Not at hcon
    exact h (sub_eq_zero.mp (ha _ hcon))
  obtain ⟨t₀, f, hf, i, hi, hne⟩ := h1
  have px (m : υ) : d.pred ((1 / 2 : ℝ) • β + (1 / 2 : ℝ) • β') b m = (d.pred β b m + d.pred β' b m) / 2 := by
    unfold Cox.pred; rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring
  unfold Cox.PL Cox.partialLik
  rw [← Finset.sum_add_distrib, Finset.sum_div]
  have fail (t : τ) : ∑ m ∈ d.failed t, d.pred ((1 / 2 : ℝ) • β + (1 / 2 : ℝ) • β') b m =
      (∑ m ∈ d.failed t, d.pred β b m + ∑ m ∈ d.failed t, d.pred β' b m) / 2 := by
    rw [← Finset.sum_add_distrib, Finset.sum_div]; exact Finset.sum_congr rfl fun m _ => px m
  refine Finset.sum_lt_sum (fun t _ => ?_) ⟨t₀, Finset.mem_univ _, ?_⟩
  · unfold Cox.term
    rw [fail]
    have : ∑ j ∈ Finset.range (d.failed t).card, log (d.denom (d.pred ((1 / 2 : ℝ) • β + (1 / 2 : ℝ) • β') b) t j) ≤
        (∑ j ∈ Finset.range (d.failed t).card, log (d.denom (d.pred β b) t j) +
          ∑ j ∈ Finset.range (d.failed t).card, log (d.denom (d.pred β' b) t j)) / 2 := by
      rw [← Finset.sum_add_distrib, Finset.sum_div]
      refine Finset.sum_le_sum fun j hj => ?_
      have := log_sum_exp_mean (d.risk t) (risk_nonempty d t) (x := d.pred β b) (y := d.pred β' b)
        (fun m _ => weight_pos d t (Finset.mem_range.mp hj) m) (a := 1 / 2) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
      unfold Cox.denom
      simp only [px]
      calc _ = log (∑ m ∈ d.risk t, d.weight t j m * exp (1 / 2 * d.pred β b m + 1 / 2 * d.pred β' b m)) := by
            congr 1; exact Finset.sum_congr rfl fun m _ => by congr 2; ring
        _ ≤ _ := by linarith
    linarith
  · unfold Cox.term
    rw [fail]
    have : ∑ j ∈ Finset.range (d.failed t₀).card, log (d.denom (d.pred ((1 / 2 : ℝ) • β + (1 / 2 : ℝ) • β') b) t₀ j) <
        (∑ j ∈ Finset.range (d.failed t₀).card, log (d.denom (d.pred β b) t₀ j) +
          ∑ j ∈ Finset.range (d.failed t₀).card, log (d.denom (d.pred β' b) t₀ j)) / 2 := by
      rw [← Finset.sum_add_distrib, Finset.sum_div]
      refine Finset.sum_lt_sum_of_nonempty (Finset.nonempty_range_iff.mpr (card_pos d t₀).ne') fun j hj => ?_
      unfold Cox.denom
      simp only [px]
      refine log_sum_half (d.risk t₀) (risk_nonempty d t₀) (fun m _ => weight_pos d t₀ (Finset.mem_range.mp hj) m) hi
        (d.sub t₀ hf) fun h' => hne ?_
      unfold Cox.pred at h'
      rw [dotProduct_sub, dotProduct_sub]; linarith
    linarith

/-- The bracket has one best point: with the penalty it is strictly concave. -/
lemma scaled_unique (ha : d.NoAlias) {s : ℝ} {β₁ β₂ : χ → ℝ} {c₁ c₂ : γ → ℝ}
    (h₁ : ∀ β' c', scaled d s β' c' ≤ scaled d s β₁ c₁) (h₂ : ∀ β' c', scaled d s β' c' ≤ scaled d s β₂ c₂) :
    β₁ = β₂ ∧ c₁ = c₂ := by
  have e := le_antisymm (h₂ β₁ c₁) (h₁ β₂ c₂)
  have hc : c₁ = c₂ := by
    have m := h₁ ((1 / 2 : ℝ) • β₁ + (1 / 2 : ℝ) • β₂) ((1 / 2 : ℝ) • c₁ + (1 / 2 : ℝ) • c₂)
    have p := PL_mean d β₁ β₂ (s • c₁) (s • c₂) (a := 1 / 2) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
    have e1 : s • ((1 / 2 : ℝ) • c₁ + (1 / 2 : ℝ) • c₂) = (1 / 2 : ℝ) • s • c₁ + (1 / 2 : ℝ) • s • c₂ := by
      rw [smul_add, smul_comm s, smul_comm s]
    have q : ((1 / 2 : ℝ) • c₁ + (1 / 2 : ℝ) • c₂) ⬝ᵥ ((1 / 2 : ℝ) • c₁ + (1 / 2 : ℝ) • c₂) =
        (c₁ ⬝ᵥ c₁ + c₂ ⬝ᵥ c₂) / 2 - (c₁ - c₂) ⬝ᵥ (c₁ - c₂) / 4 := by
      simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, sub_dotProduct, dotProduct_sub]
      rw [dotProduct_comm c₂ c₁]; ring
    unfold scaled at m e
    rw [e1, q] at m
    have : (c₁ - c₂) ⬝ᵥ (c₁ - c₂) = 0 := le_antisymm (by linarith) (sq_nonneg' _)
    exact sub_eq_zero.mp (dotProduct_self_eq_zero.mp this)
  refine ⟨by_contra fun hne => ?_, hc⟩
  subst hc
  have m := h₁ ((1 / 2 : ℝ) • β₁ + (1 / 2 : ℝ) • β₂) c₁
  have p := PL_strict d ha hne (s • c₁)
  unfold scaled at m e
  linarith

/-- At each `s ≥ 0` the bracket has one best point: the first claim of the proof of **Theorem 13** of
`frailty.rst`. -/
theorem best_exists_unique (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) {s : ℝ} (hs : 0 ≤ s) :
    ∃! q : (χ → ℝ) × (γ → ℝ), IsBest d s q := by
  obtain ⟨β, c, h⟩ := scaled_best d hn ha hs
  refine ⟨(β, s • c), isBest_of_scaled d h, fun q hq => ?_⟩
  obtain ⟨h1, h2⟩ := scaled_unique d ha (hq.scaled d) h
  refine Prod.ext h1 ?_
  rw [← h2]
  rcases eq_or_ne s 0 with rfl | h0
  · simp [hq.1 rfl]
  · rw [smul_smul, mul_inv_cancel₀ h0, one_smul]

#print axioms PL_along
#print axioms slope_along
#print axioms best_exists_unique

end Surpyval.FrailtyLaplace
