import SurpyvalProofs.GeneralBest

/-!
# The end of a climb

**Lemma E1** of `docs/proofs/truncated.rst`: `climb_end`. A concave `f k = ∑ n i * φ i (x i ⬝ᵥ k)` is climbed and the climb ends at `k₀`. From the slope and the second slope there it is said how far the top is, and how much higher.
Each `φ i` has a range of its own, an open interval, so that a flat LogNormal, whose rate has to be above 0, is among them.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.TruncatedClimbEnd

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- One row: its weight, its covariates, and a concave function with two slopes on an open interval. -/
structure Term (p : ℕ) where
  n : ℝ
  x : Fin p → ℝ
  φ : ℝ → ℝ
  φ' : ℝ → ℝ
  φ'' : ℝ → ℝ
  on : Set ℝ

/-- What the page takes for granted of a row. -/
structure Term.Fair (T : Term p) : Prop where
  weight : 0 < T.n
  opened : IsOpen T.on
  whole : Convex ℝ T.on
  slope : ∀ η ∈ T.on, HasDerivAt T.φ (T.φ' η) η
  bend : ∀ η ∈ T.on, HasDerivAt T.φ' (T.φ'' η) η
  concave : ∀ η ∈ T.on, T.φ'' η ≤ 0

variable (T : ι → Term p)

/-- Where all of them are defined. -/
def Range : Set (Fin p → ℝ) := {k | ∀ i, (T i).x ⬝ᵥ k ∈ (T i).on}

/-- The function that is climbed. -/
noncomputable def height (k : Fin p → ℝ) : ℝ := ∑ i, (T i).n * (T i).φ ((T i).x ⬝ᵥ k)

/-- Its slope `s`. -/
noncomputable def slopeAt (k : Fin p → ℝ) : Fin p → ℝ := ∑ i, ((T i).n * (T i).φ' ((T i).x ⬝ᵥ k)) • (T i).x

/-- Minus its second slope, `B`. -/
noncomputable def bendAt (k : Fin p → ℝ) : Matrix (Fin p) (Fin p) ℝ := ∑ i, ((T i).n * |(T i).φ'' ((T i).x ⬝ᵥ k)|) • vecMulVec (T i).x (T i).x

/-- `d' B e`. -/
lemma bend_form (k d e : Fin p → ℝ) : d ⬝ᵥ (bendAt T k *ᵥ e) = ∑ i, (T i).n * |(T i).φ'' ((T i).x ⬝ᵥ k)| * (((T i).x ⬝ᵥ d) * ((T i).x ⬝ᵥ e)) := by
  unfold bendAt
  rw [Matrix.sum_mulVec, dotProduct_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.smul_mulVec, vecMulVec_mulVec, dotProduct_smul, smul_eq_mul]
  have : d ⬝ᵥ (MulOpposite.op ((T i).x ⬝ᵥ e) • (T i).x) = ((T i).x ⬝ᵥ d) * ((T i).x ⬝ᵥ e) := by
    rw [dotProduct_smul, dotProduct_comm d]; simp [mul_comm]
  rw [this]

lemma slope_form (k d : Fin p → ℝ) : slopeAt T k ⬝ᵥ d = ∑ i, (T i).n * (T i).φ' ((T i).x ⬝ᵥ k) * ((T i).x ⬝ᵥ d) := by
  unfold slopeAt; rw [sum_dotProduct]
  exact Finset.sum_congr rfl fun i _ => by rw [smul_dotProduct, smul_eq_mul]

variable {T} (hT : ∀ i, (T i).Fair)
include hT

lemma form_nonneg (k d : Fin p → ℝ) : 0 ≤ d ⬝ᵥ (bendAt T k *ᵥ d) := by
  rw [bend_form]; exact Finset.sum_nonneg fun i _ => mul_nonneg (mul_nonneg (hT i).weight.le (abs_nonneg _)) (mul_self_nonneg _)

lemma form_cauchy (k d e : Fin p → ℝ) : (d ⬝ᵥ (bendAt T k *ᵥ e)) ^ 2 ≤ (d ⬝ᵥ (bendAt T k *ᵥ d)) * (e ⬝ᵥ (bendAt T k *ᵥ e)) := by
  rw [bend_form, bend_form, bend_form]
  have w : ∀ i, 0 ≤ (T i).n * |(T i).φ'' ((T i).x ⬝ᵥ k)| := fun i => mul_nonneg (hT i).weight.le (abs_nonneg _)
  have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => √((T i).n * |(T i).φ'' ((T i).x ⬝ᵥ k)|) * ((T i).x ⬝ᵥ d)) (fun i => √((T i).n * |(T i).φ'' ((T i).x ⬝ᵥ k)|) * ((T i).x ⬝ᵥ e))
  convert this using 3 with i _ i _ i _
  · have := mul_self_sqrt (w i); linear_combination -(((T i).x ⬝ᵥ d) * ((T i).x ⬝ᵥ e)) * this
  · have := mul_self_sqrt (w i); linear_combination -(((T i).x ⬝ᵥ d) ^ 2) * this
  · have := mul_self_sqrt (w i); linear_combination -(((T i).x ⬝ᵥ e) ^ 2) * this

/-- With `B` regular, `(w' d)² ≤ (w' B⁻¹ w) (d' B d)`. -/
lemma dual_cauchy {k : Fin p → ℝ} (hB : IsUnit (bendAt T k).det) (w d : Fin p → ℝ) : 0 ≤ w ⬝ᵥ ((bendAt T k)⁻¹ *ᵥ w) ∧ (w ⬝ᵥ d) ^ 2 ≤ (w ⬝ᵥ ((bendAt T k)⁻¹ *ᵥ w)) * (d ⬝ᵥ (bendAt T k *ᵥ d)) := by
  set z := (bendAt T k)⁻¹ *ᵥ w with hz
  have e : bendAt T k *ᵥ z = w := by rw [hz, mulVec_mulVec, mul_nonsing_inv _ hB, one_mulVec]
  have a : w ⬝ᵥ z = z ⬝ᵥ (bendAt T k *ᵥ z) := by rw [e, dotProduct_comm]
  have b : w ⬝ᵥ d = d ⬝ᵥ (bendAt T k *ᵥ z) := by rw [e, dotProduct_comm]
  refine ⟨a ▸ form_nonneg hT k z, ?_⟩
  rw [a, b, mul_comm]; exact form_cauchy hT k d z

lemma form_pos {k : Fin p → ℝ} (hB : IsUnit (bendAt T k).det) {d : Fin p → ℝ} (hd : d ≠ 0) : 0 < d ⬝ᵥ (bendAt T k *ᵥ d) := by
  refine lt_of_le_of_ne (form_nonneg hT k d) fun h => hd ?_
  have := (dual_cauchy hT hB d d).2
  rw [← h, mul_zero] at this
  have : d ⬝ᵥ d = 0 := by have := sq_nonneg (d ⬝ᵥ d); exact pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm ‹_› this)
  exact dotProduct_self_eq_zero.mp this

/-! ## Along a line -/

omit hT in
lemma range_line {k d : Fin p → ℝ} (t : ℝ) (i : ι) : (T i).x ⬝ᵥ (k + t • d) = (T i).x ⬝ᵥ k + t * ((T i).x ⬝ᵥ d) := by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]

lemma range_convex : Convex ℝ (Range T) := fun a ha b hb s t hs ht hst i => by
  rw [dotProduct_add, dotProduct_smul, dotProduct_smul]; exact (hT i).whole (ha i) (hb i) hs ht hst

omit hT in
/-- The slope along the line `k + t d`. -/
noncomputable def lineSlope (T : ι → Term p) (k d : Fin p → ℝ) (t : ℝ) : ℝ := ∑ i, (T i).n * (T i).φ' ((T i).x ⬝ᵥ k + t * ((T i).x ⬝ᵥ d)) * ((T i).x ⬝ᵥ d)

omit hT in
/-- And the second one. -/
noncomputable def lineBend (T : ι → Term p) (k d : Fin p → ℝ) (t : ℝ) : ℝ := ∑ i, (T i).n * (T i).φ'' ((T i).x ⬝ᵥ k + t * ((T i).x ⬝ᵥ d)) * ((T i).x ⬝ᵥ d) ^ 2

omit hT [Fintype ι] in
lemma along (a δ t : ℝ) : HasDerivAt (fun t : ℝ => a + t * δ) δ t := by simpa using ((hasDerivAt_id t).mul_const δ).const_add a

lemma line_slope_at {k d : Fin p → ℝ} {t : ℝ} (h : k + t • d ∈ Range T) : HasDerivAt (fun t : ℝ => height T (k + t • d)) (lineSlope T k d t) t := by
  have m : ∀ i, (T i).x ⬝ᵥ k + t * ((T i).x ⬝ᵥ d) ∈ (T i).on := fun i => by rw [← range_line]; exact h i
  have e : (fun t : ℝ => height T (k + t • d)) = fun t => ∑ i, (T i).n * (T i).φ ((T i).x ⬝ᵥ k + t * ((T i).x ⬝ᵥ d)) := funext fun t => by unfold height; simp only [range_line]
  rw [e]
  unfold lineSlope
  refine HasDerivAt.fun_sum fun i _ => ?_
  have := (HasDerivAt.comp t ((hT i).slope _ (m i)) (along _ _ t)).const_mul (T i).n
  exact this.congr_deriv (by ring)

lemma line_bend_at {k d : Fin p → ℝ} {t : ℝ} (h : k + t • d ∈ Range T) : HasDerivAt (lineSlope T k d) (lineBend T k d t) t := by
  have m : ∀ i, (T i).x ⬝ᵥ k + t * ((T i).x ⬝ᵥ d) ∈ (T i).on := fun i => by rw [← range_line]; exact h i
  unfold lineSlope lineBend
  refine HasDerivAt.fun_sum fun i _ => ?_
  have := ((HasDerivAt.comp t ((hT i).bend _ (m i)) (along _ _ t)).const_mul (T i).n).mul_const ((T i).x ⬝ᵥ d)
  exact this.congr_deriv (by ring)

lemma line_bend_le {k d : Fin p → ℝ} {t : ℝ} (h : k + t • d ∈ Range T) : lineBend T k d t ≤ 0 := Finset.sum_nonpos fun i _ => by
  have m : (T i).x ⬝ᵥ k + t * ((T i).x ⬝ᵥ d) ∈ (T i).on := by rw [← range_line]; exact h i
  exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (hT i).weight.le ((hT i).concave _ m)) (sq_nonneg _)

lemma height_concave : ConcaveOn ℝ (Range T) (height T) := by
  refine GeneralBest.concaveOn_of_lines (range_convex hT) fun a ha b hb => ⟨lineSlope T a (b - a), lineBend T a (b - a), fun t ht => ?_⟩
  have h : a + t • (b - a) ∈ Range T := by
    have := range_convex hT ha hb (sub_nonneg.mpr ht.2) ht.1 (by ring : 1 - t + t = 1)
    rw [show a + t • (b - a) = (1 - t) • a + t • b by module]; exact this
  exact ⟨line_slope_at hT h, line_bend_at hT h, line_bend_le hT h⟩

/-- Where the slope along a line is 0 at most, and the function bends, it is strictly lower from there on. -/
lemma beyond_lower {k d : Fin p → ℝ} {t₀ t₁ : ℝ} (h01 : t₀ < t₁) (h0 : k + t₀ • d ∈ Range T) (h1 : k + t₁ • d ∈ Range T) (hs : lineSlope T k d t₀ ≤ 0) (hb : lineBend T k d t₀ < 0) :
    height T (k + t₁ • d) < height T (k + t₀ • d) := by
  have mem : ∀ t ∈ Icc t₀ t₁, k + t • d ∈ Range T := fun t ht => by
    have hp : 0 < t₁ - t₀ := sub_pos.mpr h01
    have := range_convex hT h0 h1 (show 0 ≤ (t₁ - t) / (t₁ - t₀) from div_nonneg (by linarith [ht.2]) hp.le) (show 0 ≤ (t - t₀) / (t₁ - t₀) from div_nonneg (by linarith [ht.1]) hp.le) (by field_simp; ring)
    have e : ((t₁ - t) / (t₁ - t₀)) • (k + t₀ • d) + ((t - t₀) / (t₁ - t₀)) • (k + t₁ • d) = k + t • d := by
      have a : (t₁ - t) / (t₁ - t₀) + (t - t₀) / (t₁ - t₀) = 1 := by field_simp; ring
      have b : (t₁ - t) / (t₁ - t₀) * t₀ + (t - t₀) / (t₁ - t₀) * t₁ = t := by field_simp; ring
      calc _ = ((t₁ - t) / (t₁ - t₀) + (t - t₀) / (t₁ - t₀)) • k + ((t₁ - t) / (t₁ - t₀) * t₀ + (t - t₀) / (t₁ - t₀) * t₁) • d := by module
        _ = _ := by rw [a, b, one_smul]
    rwa [e] at this
  -- the slope falls, and is below 0 after `t₀`
  have fall : AntitoneOn (lineSlope T k d) (Icc t₀ t₁) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc _ _) (fun t ht => (line_bend_at hT (mem t ht)).continuousAt.continuousWithinAt) (fun t ht => (line_bend_at hT (mem t (interior_subset ht))).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(line_bend_at hT (mem t (interior_subset ht))).deriv]; exact line_bend_le hT (mem t (interior_subset ht))
  have neg : ∀ t ∈ Ioc t₀ t₁, lineSlope T k d t < 0 := fun t ht => by
    have hd := (line_bend_at hT h0)
    have := (hasDerivAt_iff_tendsto_slope.mp hd).mono_left (nhdsGT_le_nhdsNE t₀)
    obtain ⟨y, y1, y2⟩ := ((this.eventually (gt_mem_nhds hb)).and (Ioo_mem_nhdsGT ht.1)).exists
    rw [slope_def_field, div_neg_iff] at y1
    have y3 : lineSlope T k d y < 0 := by rcases y1 with h | h <;> linarith [h.1, h.2, y2.1]
    exact (fall ⟨y2.1.le, y2.2.le.trans ht.2⟩ ⟨ht.1.le, ht.2⟩ y2.2.le).trans_lt y3
  have := strictAntiOn_of_deriv_neg (convex_Icc t₀ t₁) (f := fun t : ℝ => height T (k + t • d)) (fun t ht => (line_slope_at hT (mem t ht)).continuousAt.continuousWithinAt) fun t ht => by
    rw [interior_Icc] at ht
    rw [(line_slope_at hT (mem t ⟨ht.1.le, ht.2.le⟩)).deriv]; exact neg t ⟨ht.1, ht.2.le⟩
  exact this ⟨le_rfl, h01.le⟩ ⟨h01.le, le_rfl⟩ h01

/-! ## Lemma E1 -/

omit [Fintype ι] hT in
/-- What Lemma E1 asks of the numbers `c i` at `k₀`: where `c |δ| ≤ log 2` the row's function is defined, and its second slope is at least `exp (-c |δ|)` times what it is at `k₀`. -/
def Holds (T : ι → Term p) (k₀ : Fin p → ℝ) (c : ι → ℝ) : Prop :=
  ∀ i, 0 ≤ c i ∧ ∀ δ : ℝ, c i * |δ| ≤ log 2 → (T i).x ⬝ᵥ k₀ + δ ∈ (T i).on ∧ exp (-(c i * |δ|)) * |(T i).φ'' ((T i).x ⬝ᵥ k₀)| ≤ |(T i).φ'' ((T i).x ⬝ᵥ k₀ + δ)|

/-- `λ`, the size of the slope at `k₀`. -/
noncomputable def pull (T : ι → Term p) (k₀ : Fin p → ℝ) : ℝ := √(slopeAt T k₀ ⬝ᵥ ((bendAt T k₀)⁻¹ *ᵥ slopeAt T k₀))

/-- `(x' B⁻¹ x) ^ (1 / 2)`. -/
noncomputable def lever (T : ι → Term p) (k₀ : Fin p → ℝ) (i : ι) : ℝ := √((T i).x ⬝ᵥ ((bendAt T k₀)⁻¹ *ᵥ (T i).x))

/-- `(d' B d) ^ (1 / 2)`. -/
noncomputable def away (T : ι → Term p) (k₀ d : Fin p → ℝ) : ℝ := √(d ⬝ᵥ (bendAt T k₀ *ᵥ d))

section
variable {k₀ : Fin p → ℝ} (hB : IsUnit (bendAt T k₀).det)
include hB

lemma lever_bound (i : ι) (d : Fin p → ℝ) : |(T i).x ⬝ᵥ d| ≤ lever T k₀ i * away T k₀ d := by
  obtain ⟨h1, h2⟩ := dual_cauchy hT hB (T i).x d
  rw [lever, away, ← sqrt_mul h1]; exact abs_le_sqrt h2

lemma pull_bound (d : Fin p → ℝ) : slopeAt T k₀ ⬝ᵥ d ≤ pull T k₀ * away T k₀ d := by
  obtain ⟨h1, h2⟩ := dual_cauchy hT hB (slopeAt T k₀) d
  rw [pull, away, ← sqrt_mul h1]; exact (le_abs_self _).trans (abs_le_sqrt h2)

lemma away_pos {d : Fin p → ℝ} (hd : d ≠ 0) : 0 < away T k₀ d := sqrt_pos.mpr (form_pos hT hB hd)

variable {c : ι → ℝ} (hc : Holds T k₀ c) (hA : ∀ i, pull T k₀ * (c i * lever T k₀ i) ≤ 1 / 2)
include hc hA

/-- Up to `2 λ log 2` away every row is where its bound holds. -/
lemma small_steps (hl : 0 < pull T k₀) {d : Fin p → ℝ} (i : ι) : c i * |(T i).x ⬝ᵥ d| ≤ away T k₀ d / (2 * pull T k₀) := by
  have h1 := mul_le_mul_of_nonneg_left (lever_bound hT hB i d) (hc i).1
  have h2 := hA i
  have h3 : 0 ≤ away T k₀ d := sqrt_nonneg _
  rw [le_div_iff₀ (by positivity)]
  nlinarith

/-- The ray at the distance `2 λ log 2`: no more rise there, and a bend. -/
lemma ray_end (hl : 0 < pull T k₀) {d : Fin p → ℝ} (hd : away T k₀ d = 2 * pull T k₀ * log 2) : lineSlope T k₀ d 1 ≤ 0 ∧ lineBend T k₀ d 1 < 0 := by
  have l2 := log_pos one_lt_two
  set D := away T k₀ d with hD
  have D0 : 0 < D := by rw [hd]; positivity
  have u : d ⬝ᵥ (bendAt T k₀ *ᵥ d) = D ^ 2 := by rw [hD, away, sq_sqrt (form_nonneg hT k₀ d)]
  have M : ∀ i, c i * |(T i).x ⬝ᵥ d| ≤ log 2 := fun i => (small_steps hT hB hc hA hl i).trans (le_of_eq (by rw [← hD, hd]; field_simp))
  have M' : ∀ i, ∀ t ∈ Icc (0 : ℝ) 1, c i * |t * ((T i).x ⬝ᵥ d)| ≤ t * log 2 := fun i t ht => by
    rw [abs_mul, abs_of_nonneg ht.1]; have := mul_le_mul_of_nonneg_left (M i) ht.1; linarith
  have M1 : ∀ i, ∀ t ∈ Icc (0 : ℝ) 1, c i * |t * ((T i).x ⬝ᵥ d)| ≤ log 2 := fun i t ht => (M' i t ht).trans (by have := ht.2; nlinarith)
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, k₀ + t • d ∈ Range T := fun t ht i => by rw [range_line]; exact ((hc i).2 _ (M1 i t ht)).1
  have bend : ∀ t ∈ Icc (0 : ℝ) 1, lineBend T k₀ d t ≤ -(exp (-(log 2 * t)) * D ^ 2) := fun t ht => by
    rw [← u, bend_form, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    obtain ⟨h1, h2⟩ := (hc i).2 _ (M1 i t ht)
    have h3 := (hT i).concave _ h1
    rw [abs_of_nonpos h3] at h2
    have h4 : exp (-(log 2 * t)) ≤ exp (-(c i * |t * ((T i).x ⬝ᵥ d)|)) := exp_le_exp.mpr (by have := M' i t ht; linarith)
    have h5 := (mul_le_mul_of_nonneg_right h4 (abs_nonneg ((T i).φ'' ((T i).x ⬝ᵥ k₀)))).trans h2
    have h6 := mul_le_mul_of_nonneg_left h5 (mul_nonneg (hT i).weight.le (sq_nonneg ((T i).x ⬝ᵥ d)))
    linarith
  refine ⟨?_, (bend 1 ⟨zero_le_one, le_rfl⟩).trans_lt (neg_neg_of_pos (by positivity))⟩
  -- the slope and what it has lost at least
  have anti : AntitoneOn (fun t => lineSlope T k₀ d t + D ^ 2 * ((1 - exp (-(log 2 * t))) / log 2)) (Icc 0 1) := by
    have der : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => lineSlope T k₀ d t + D ^ 2 * ((1 - exp (-(log 2 * t))) / log 2)) (lineBend T k₀ d t + D ^ 2 * exp (-(log 2 * t))) t := fun t ht => by
      have h1 : HasDerivAt (fun t : ℝ => -(log 2 * t)) (-log 2) t := ((hasDerivAt_id t).const_mul (log 2)).neg.congr_deriv (by ring)
      have h2 := ((h1.exp.const_sub 1).div_const (log 2)).const_mul (D ^ 2)
      refine ((line_bend_at hT (mem t ht)).add h2).congr_deriv ?_
      field_simp
    refine antitoneOn_of_deriv_nonpos (convex_Icc _ _) (fun t ht => (der t ht).continuousAt.continuousWithinAt) (fun t ht => (der t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(der t (interior_subset ht)).deriv]; have := bend t (interior_subset ht); linarith
  have key := anti ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ zero_le_one
  have e0 : lineSlope T k₀ d 0 = slopeAt T k₀ ⬝ᵥ d := by rw [slope_form]; unfold lineSlope; simp only [zero_mul, add_zero]
  simp only [mul_zero, neg_zero, exp_zero, sub_self, zero_div, add_zero, mul_one, Real.exp_neg, exp_log two_pos, e0] at key
  have pb := pull_bound hT hB d
  rw [← hD] at pb
  have : pull T k₀ * D = D ^ 2 * ((1 - 2⁻¹) / log 2) := by
    have : pull T k₀ = D / (2 * log 2) := by rw [hd]; field_simp
    rw [this]; field_simp; norm_num
  linarith

omit hc hA in
lemma ball_compact (R : ℝ) : IsCompact {d : Fin p → ℝ | away T k₀ d ≤ R} := by
  let C : Fin p → ℝ := fun j => √(Pi.single j (1 : ℝ) ⬝ᵥ ((bendAt T k₀)⁻¹ *ᵥ Pi.single j 1)) * R
  refine IsCompact.of_isClosed_subset (isCompact_Icc (a := fun j => -C j) (b := C)) ?_ fun d hd => ?_
  · refine isClosed_le ?_ continuous_const
    unfold away
    refine continuous_sqrt.comp ?_
    simp only [dotProduct, mulVec]; fun_prop
  · have : ∀ j, |d j| ≤ C j := fun j => by
      obtain ⟨h1, h2⟩ := dual_cauchy hT hB (Pi.single j 1) d
      have e : Pi.single j (1 : ℝ) ⬝ᵥ d = d j := by simp
      rw [e] at h2
      refine (abs_le_sqrt h2).trans ?_
      rw [sqrt_mul h1]; exact mul_le_mul_of_nonneg_left hd (sqrt_nonneg _)
    exact ⟨fun j => (abs_le.mp (this j)).1, fun j => (abs_le.mp (this j)).2⟩

/-- **Lemma E1** of truncated.rst. `k₀` is where a climb ended, `B` (`bendAt`) is regular, and `λ` (`pull`) times the greatest `c i (x i' B⁻¹ x i) ^ (1 / 2)` is 1/2 at most. Then `f` has a highest point. For a highest point `k`, with `d = k - k₀`, `c i |δ i| ≤ log 2`
for every row, `(d' B d) ^ (1 / 2) ≤ 1.39 λ`, and `f ≤ f k₀ + 1.39 λ ^ 2` everywhere. -/
theorem climb_end (h0 : k₀ ∈ Range T) :
    (∃ k ∈ Range T, ∀ y ∈ Range T, height T y ≤ height T k) ∧
      (∀ k ∈ Range T, (∀ y ∈ Range T, height T y ≤ height T k) → (∀ i, c i * |(T i).x ⬝ᵥ (k - k₀)| ≤ log 2) ∧ away T k₀ (k - k₀) ≤ 1.39 * pull T k₀) ∧
      ∀ y ∈ Range T, height T y ≤ height T k₀ + 1.39 * pull T k₀ ^ 2 := by
  have l2 := log_pos one_lt_two
  have l2' : 2 * log 2 ≤ 1.39 := by have := log_two_lt_d9; linarith
  have l0 : 0 ≤ pull T k₀ := sqrt_nonneg _
  set R := 2 * pull T k₀ * log 2 with hR
  have R0 : 0 ≤ R := by positivity
  have e1 : ∀ y : Fin p → ℝ, k₀ + (1 : ℝ) • (y - k₀) = y := fun y => by module
  -- inside, a step stays where the bounds hold
  have inside : ∀ d, away T k₀ d ≤ R → ∀ i, c i * |(T i).x ⬝ᵥ d| ≤ log 2 := fun d hd i => by
    rcases l0.eq_or_lt with e | hl
    · have : d = 0 := by_contra fun h => by have := away_pos hT hB h; rw [hR, ← e] at hd; simp at hd; linarith
      rw [this]; simpa using l2.le
    · refine (small_steps hT hB hc hA hl i).trans ?_
      rw [div_le_iff₀ (by positivity)]; rw [hR] at hd; linarith
  -- outside, a point is strictly lower than one at the distance `R`
  have outside : ∀ y ∈ Range T, R < away T k₀ (y - k₀) → ∃ z ∈ Range T, away T k₀ (z - k₀) ≤ R ∧ height T y < height T z := fun y hy hRy => by
    set d := y - k₀ with hd
    have D0 : 0 < away T k₀ d := R0.trans_lt hRy
    have dne : d ≠ 0 := fun h => by rw [h] at D0; simp [away] at D0
    rcases l0.eq_or_lt with e | hl
    · refine ⟨k₀, h0, by rw [sub_self]; simp only [away, zero_dotProduct, sqrt_zero]; exact R0, ?_⟩
      have := beyond_lower hT (k := k₀) (d := d) (t₀ := 0) (t₁ := 1) one_pos (by rwa [zero_smul, add_zero]) (by rw [hd, e1]; exact hy) ?_ ?_
      · rwa [zero_smul, add_zero, hd, e1] at this
      · have := pull_bound hT hB d; rw [← e, zero_mul, slope_form] at this; unfold lineSlope; simpa only [zero_mul, add_zero] using this
      · have h := form_pos hT hB dne
        rw [bend_form] at h
        have e2 : lineBend T k₀ d 0 = -∑ i, (T i).n * |(T i).φ'' ((T i).x ⬝ᵥ k₀)| * (((T i).x ⬝ᵥ d) * ((T i).x ⬝ᵥ d)) := by
          unfold lineBend; rw [← Finset.sum_neg_distrib]
          exact Finset.sum_congr rfl fun i _ => by rw [zero_mul, add_zero, abs_of_nonpos ((hT i).concave _ (h0 i))]; ring
        rw [e2]; linarith
    · set τ := R / away T k₀ d with hτ
      have R1 : 0 < R := by positivity
      have τ0 : 0 < τ := div_pos R1 D0
      have τ1 : τ < 1 := (div_lt_one D0).mpr hRy
      have at' : away T k₀ (τ • d) = R := by
        have : away T k₀ (τ • d) = τ * away T k₀ d := by
          unfold away
          rw [Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← mul_assoc, sqrt_mul (mul_self_nonneg τ), sqrt_mul_self τ0.le]
        rw [this, hτ]; field_simp
      obtain ⟨r1, r2⟩ := ray_end hT hB hc hA hl (d := τ • d) at'
      have s1 : lineSlope T k₀ (τ • d) 1 = τ * lineSlope T k₀ d τ := by
        unfold lineSlope; rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by rw [dotProduct_smul, smul_eq_mul, one_mul]; ring
      have s2 : lineBend T k₀ (τ • d) 1 = τ ^ 2 * lineBend T k₀ d τ := by
        unfold lineBend; rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by rw [dotProduct_smul, smul_eq_mul, one_mul]; ring
      have m : k₀ + τ • d ∈ Range T := fun i => by
        rw [dotProduct_add]; exact ((hc i).2 _ (inside _ at'.le i)).1
      refine ⟨k₀ + τ • d, m, by rw [add_sub_cancel_left]; exact at'.le, ?_⟩
      have := beyond_lower hT τ1 m (by rw [hd, e1]; exact hy) (nonpos_of_mul_nonpos_right (s1 ▸ r1) τ0) (by rw [s2] at r2; exact neg_of_mul_neg_right r2 (sq_nonneg τ))
      rwa [hd, e1] at this
  have cont : ContinuousOn (fun d => height T (k₀ + d)) {d | away T k₀ d ≤ R} := by
    unfold height
    refine continuousOn_finsetSum _ fun i _ => ContinuousOn.mul continuousOn_const fun d hd => ?_
    have a := ((hT i).slope _ ((hc i).2 _ (inside d hd i)).1).continuousAt
    rw [← dotProduct_add] at a
    exact (ContinuousAt.comp (f := fun d : Fin p → ℝ => (T i).x ⬝ᵥ (k₀ + d)) a (by simp only [dotProduct]; fun_prop)).continuousWithinAt
  obtain ⟨d, hd, hmax⟩ := (ball_compact hT hB R).exists_isMaxOn ⟨0, by simp only [mem_ofPred_eq, away, zero_dotProduct, sqrt_zero]; exact R0⟩ cont
  have top : ∀ y ∈ Range T, height T y ≤ height T (k₀ + d) := fun y hy => by
    have in' : ∀ z, away T k₀ (z - k₀) ≤ R → height T z ≤ height T (k₀ + d) := fun z hz => by
      have := isMaxOn_iff.mp hmax (z - k₀) hz; simpa using this
    rcases le_or_gt (away T k₀ (y - k₀)) R with h | h
    · exact in' y h
    · obtain ⟨z, -, h1, h2⟩ := outside y hy h; exact h2.le.trans (in' z h1)
  have mem : k₀ + d ∈ Range T := fun i => by rw [dotProduct_add]; exact ((hc i).2 _ (inside d hd i)).1
  refine ⟨⟨_, mem, top⟩, fun k hk hb => ?_, fun y hy => ?_⟩
  · have h : away T k₀ (k - k₀) ≤ R := by
      by_contra h
      obtain ⟨z, h1, -, h2⟩ := outside k hk (not_le.mp h)
      exact absurd (hb z h1) (not_le.mpr h2)
    exact ⟨inside _ h, h.trans (by rw [hR]; nlinarith)⟩
  · have m0 : k₀ + (0 : ℝ) • (k₀ + d - k₀) ∈ Range T := by rwa [zero_smul, add_zero]
    have t := GeneralBest.le_tangent (height_concave hT) h0 mem (line_slope_at hT m0)
    have e : lineSlope T k₀ (k₀ + d - k₀) 0 = slopeAt T k₀ ⬝ᵥ d := by rw [slope_form, add_sub_cancel_left]; unfold lineSlope; simp only [zero_mul, add_zero]
    rw [e] at t
    have := pull_bound hT hB d
    have h : away T k₀ d ≤ 1.39 * pull T k₀ := (show away T k₀ d ≤ R from hd).trans (by rw [hR]; nlinarith)
    have := mul_le_mul_of_nonneg_left h l0
    have := top y hy
    linarith

end

end Surpyval.TruncatedClimbEnd

#print axioms Surpyval.TruncatedClimbEnd.climb_end
