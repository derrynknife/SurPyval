import SurpyvalProofs.MultistateRatioBounds
import SurpyvalProofs.MultistateLawsOther

/-!
# Causes with a law each, and windows: next to the fit

For Theorem 23 of `docs/proofs/multistate.rst`: the second derivative of the log of an integral `∫ e ^ g`, and what it is at least from bounds on `g`. Then the second
derivative of the log of a window's chance along a line of parameters.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateRatio

open FirstPageLaw FirstPageFamilies FirstPageLooked MultistateLaws

/-! ## The inequality -/

section
variable {α : Type*} [MeasurableSpace α] {μ : Measure α}

/-- What the second derivative of `log ∫ e ^ g` is: the mean of `g''` and the variance of `g'`, for the density in proportion to `e ^ g`. -/
noncomputable def bend (μ : Measure α) (G D₁ D₂ : α → ℝ) : ℝ :=
  (∫ y, (D₂ y + D₁ y ^ 2) * exp (G y) ∂μ) / (∫ y, exp (G y) ∂μ) - ((∫ y, D₁ y * exp (G y) ∂μ) / ∫ y, exp (G y) ∂μ) ^ 2

/-- The number of Theorem 23: `G₀` and `D₀` are `g` and its slope at the middle, `M` the most that `g` changes, `e` the most that its slope does, `c` the least of
minus its second derivative. -/
noncomputable def nearBound (μ : Measure α) (G₀ D₀ M c e : α → ℝ) (κ m : ℝ) : ℝ :=
  (∫ y, c y * exp (G₀ y - M y) ∂μ) / (∫ y, exp (G₀ y + M y) ∂μ)
    - (∫ y, ((1 + κ) * (D₀ y - m) ^ 2 + (1 + 1 / κ) * e y ^ 2) * exp (G₀ y + M y) ∂μ) / ∫ y, exp (G₀ y - M y) ∂μ

/-- **Theorem 23** of multistate.rst, the inequality: minus the second derivative of the log of the integral is at least `nearBound`. -/
theorem near_fit_inequality (hμ : μ ≠ 0) {G D₁ D₂ G₀ D₀ M c e : α → ℝ} {κ m : ℝ} (hκ : 0 < κ) (hM : ∀ᵐ y ∂μ, |G y - G₀ y| ≤ M y)
    (hc : ∀ᵐ y ∂μ, 0 ≤ c y ∧ c y ≤ -D₂ y) (he : ∀ᵐ y ∂μ, |D₁ y - D₀ y| ≤ e y)
    (iG : Integrable (fun y => exp (G y)) μ) (i1 : Integrable (fun y => D₁ y * exp (G y)) μ) (i11 : Integrable (fun y => D₁ y ^ 2 * exp (G y)) μ)
    (i2 : Integrable (fun y => D₂ y * exp (G y)) μ) (iu : Integrable (fun y => exp (G₀ y + M y)) μ) (il : Integrable (fun y => exp (G₀ y - M y)) μ)
    (ic : Integrable (fun y => c y * exp (G₀ y - M y)) μ)
    (iv : Integrable (fun y => ((1 + κ) * (D₀ y - m) ^ 2 + (1 + 1 / κ) * e y ^ 2) * exp (G₀ y + M y)) μ) :
    nearBound μ G₀ D₀ M c e κ m ≤ -bend μ G D₁ D₂ := by
  have : NeZero μ := ⟨hμ⟩
  have pos : ∀ f : α → ℝ, Integrable (fun y => exp (f y)) μ → 0 < ∫ y, exp (f y) ∂μ := fun f hf => integral_exp_pos hf
  have hI := pos G iG
  have hU := pos _ iu
  have hL := pos _ il
  set I := ∫ y, exp (G y) ∂μ
  -- the integral lies between
  have hIU : I ≤ ∫ y, exp (G₀ y + M y) ∂μ := integral_mono_ae iG iu (by
    filter_upwards [hM] with y hy; exact exp_le_exp.mpr (by linarith [(abs_le.mp hy).2]))
  have hLI : ∫ y, exp (G₀ y - M y) ∂μ ≤ I := integral_mono_ae il iG (by
    filter_upwards [hM] with y hy; exact exp_le_exp.mpr (by linarith [(abs_le.mp hy).1]))
  -- the mean of minus the second derivative
  have h1 : (∫ y, c y * exp (G₀ y - M y) ∂μ) / (∫ y, exp (G₀ y + M y) ∂μ) ≤ (∫ y, -D₂ y * exp (G y) ∂μ) / I := by
    have h0 : 0 ≤ ∫ y, c y * exp (G₀ y - M y) ∂μ := integral_nonneg_of_ae (by filter_upwards [hc] with y hy using mul_nonneg hy.1 (exp_pos _).le)
    refine div_le_div₀ (h0.trans ?_) ?_ hI hIU <;>
    · refine integral_mono_ae ic (by simpa using i2.neg) ?_
      filter_upwards [hc, hM] with y hy hy'
      exact mul_le_mul hy.2 (exp_le_exp.mpr (by linarith [(abs_le.mp hy').1])) (exp_pos _).le (hy.1.trans hy.2)
  -- the variance
  set A := (∫ y, D₁ y * exp (G y) ∂μ) / I
  have hvar : (∫ y, D₁ y ^ 2 * exp (G y) ∂μ) / I - A ^ 2 ≤ (∫ y, (D₁ y - m) ^ 2 * exp (G y) ∂μ) / I := by
    have e1 : ∫ y, (D₁ y - m) ^ 2 * exp (G y) ∂μ = (∫ y, D₁ y ^ 2 * exp (G y) ∂μ) - 2 * m * (∫ y, D₁ y * exp (G y) ∂μ) + m ^ 2 * I := by
      have j1 := integral_sub i11 (i1.const_mul (2 * m))
      have j2 := integral_add (f := fun y => D₁ y ^ 2 * exp (G y) - 2 * m * (D₁ y * exp (G y))) (i11.sub (i1.const_mul (2 * m))) (iG.const_mul (m ^ 2))
      rw [← integral_const_mul, ← integral_const_mul, ← j1, ← j2]
      exact integral_congr_ae (ae_of_all _ fun y => by ring)
    have e2 : (∫ y, D₁ y * exp (G y) ∂μ) = A * I := by simp only [A]; field_simp
    rw [e1, e2, add_div, sub_div, mul_div_assoc (m ^ 2), div_self hI.ne', ← mul_assoc, mul_div_assoc, div_self hI.ne']
    nlinarith [sq_nonneg (A - m)]
  have hv2 : (∫ y, (D₁ y - m) ^ 2 * exp (G y) ∂μ) / I
      ≤ (∫ y, ((1 + κ) * (D₀ y - m) ^ 2 + (1 + 1 / κ) * e y ^ 2) * exp (G₀ y + M y) ∂μ) / ∫ y, exp (G₀ y - M y) ∂μ := by
    have hpt : ∀ᵐ y ∂μ, (D₁ y - m) ^ 2 * exp (G y) ≤ ((1 + κ) * (D₀ y - m) ^ 2 + (1 + 1 / κ) * e y ^ 2) * exp (G₀ y + M y) := by
      filter_upwards [he, hM] with y hy hy'
      have h3 : (D₁ y - m) ^ 2 ≤ (1 + κ) * (D₀ y - m) ^ 2 + (1 + 1 / κ) * e y ^ 2 := by
        have h4 : (D₁ y - D₀ y) ^ 2 ≤ e y ^ 2 := sq_le_sq' (by linarith [(abs_le.mp hy).1]) (abs_le.mp hy).2
        have h5 : (D₁ y - m) ^ 2 ≤ (1 + κ) * (D₀ y - m) ^ 2 + (1 + 1 / κ) * (D₁ y - D₀ y) ^ 2 := by
          have h6 : (1 + κ) * (D₀ y - m) ^ 2 + (1 + 1 / κ) * (D₁ y - D₀ y) ^ 2 - (D₁ y - m) ^ 2 = (κ * (D₀ y - m) - (D₁ y - D₀ y)) ^ 2 / κ := by
            field_simp; ring
          have : 0 ≤ (κ * (D₀ y - m) - (D₁ y - D₀ y)) ^ 2 / κ := by positivity
          linarith
        have : 0 ≤ 1 + 1 / κ := by positivity
        nlinarith [mul_le_mul_of_nonneg_left h4 this]
      exact mul_le_mul h3 (exp_le_exp.mpr (by linarith [(abs_le.mp hy').2])) (exp_pos _).le ((sq_nonneg _).trans h3)
    refine div_le_div₀ (integral_nonneg_of_ae ?_) (integral_mono_ae ?_ iv hpt) hL hLI
    · filter_upwards [hpt] with y hy; exact (mul_nonneg (sq_nonneg _) (exp_pos _).le).trans hy
    · have := (i11.sub (i1.const_mul (2 * m))).add (iG.const_mul (m ^ 2))
      exact this.congr (ae_of_all _ fun y => by simp only [Pi.sub_apply, Pi.add_apply]; ring)
  have e3 : bend μ G D₁ D₂ = (∫ y, D₂ y * exp (G y) ∂μ) / I + ((∫ y, D₁ y ^ 2 * exp (G y) ∂μ) / I - A ^ 2) := by
    unfold bend
    simp only [add_mul]
    rw [integral_add i2 i11, add_div]; ring
  have e4 : (∫ y, -D₂ y * exp (G y) ∂μ) / I = -((∫ y, D₂ y * exp (G y) ∂μ) / I) := by
    simp only [neg_mul]; rw [integral_neg, neg_div]
  rw [e3]; unfold nearBound
  rw [e4] at h1
  linarith

end

/-! ## A window's chance along a line of parameters -/

/-- The log of a density or of a survival, with its first two slopes, which grow no faster than the place where that is below some number. -/
structure Piece (q q₁ q₂ : ℝ → ℝ) : Prop where
  d1 : ∀ w, HasDerivAt q (q₁ w) w
  d2 : ∀ w, HasDerivAt q₁ (q₂ w) w
  cont : Continuous q₂
  grow : ∀ Z, ∃ C, 0 ≤ C ∧ ∀ w ≤ Z, |q₁ w| ≤ C * (1 + |w|) ∧ |q₂ w| ≤ C * (1 + |w|)

/-- A law whose log density has a second derivative, continuous and with that growth. -/
structure Tame (L : Law) (h₂ : ℝ → ℝ) : Prop where
  piece : Piece L.h L.h' h₂

/-- The slope of the log survival, and its second derivative. -/
noncomputable def s₁ (L : Law) (w : ℝ) : ℝ := -(L.φ w / (1 - L.F w))
noncomputable def s₂ (L : Law) (w : ℝ) : ℝ := -((L.φ w * L.h' w * (1 - L.F w) + L.φ w ^ 2) / (1 - L.F w) ^ 2)

lemma survival_piece {L : Law} {h₂ : ℝ → ℝ} (hL : Tame L h₂) : Piece (fun w => log (1 - L.F w)) (s₁ L) (s₂ L) := by
  have hS : ∀ w, 0 < 1 - L.F w := fun w => sub_pos.mpr (L.F_lt_one w)
  have cS : Continuous fun w => 1 - L.F w := continuous_const.sub L.continuous_F
  have ch : Continuous L.h' := continuous_iff_continuousAt.mpr fun w => (hL.piece.d2 w).continuousAt
  refine ⟨fun w => hasDeriv_logS L w, fun w => ?_, ?_, fun Z => ?_⟩
  · refine ((L.hasDeriv_φ w).div ((L.hasDeriv_F w).const_sub 1) (hS w).ne').neg.congr_deriv ?_
    unfold s₂; ring
  · exact ((((L.continuous_φ.mul ch).mul cS).add (L.continuous_φ.pow 2)).div (cS.pow 2) fun w => (pow_pos (hS w) 2).ne').neg
  · obtain ⟨A, B, hA, hB, htail⟩ := L.density_tails
    have hφ : ∀ w, L.φ w ≤ A := fun w => (htail w).trans (mul_le_of_le_one_right hA.le (exp_le_one_iff.mpr (by
      have := mul_nonneg hB.le (abs_nonneg w); linarith)))
    obtain ⟨C, hC, hgrow⟩ := hL.piece.grow Z
    set σ := 1 - L.F Z
    have hσ : 0 < σ := hS Z
    have hσ1 : σ ≤ 1 := by simp only [σ]; linarith [L.F_pos Z]
    refine ⟨(A * C + A ^ 2) / σ ^ 2 + A / σ, by positivity, fun w hw => ?_⟩
    have h1 : σ ≤ 1 - L.F w := sub_le_sub_left (L.F_mono.monotone hw) 1
    have h2 : 1 - L.F w ≤ 1 := by linarith [L.F_pos w]
    have hφ0 := (L.φ_pos w).le
    have hw0 := abs_nonneg w
    have hp1 : 0 ≤ (A * C + A ^ 2) / σ ^ 2 := by positivity
    have hp2 : 0 ≤ A / σ := by positivity
    constructor
    · unfold s₁
      rw [abs_neg, abs_of_nonneg (div_nonneg hφ0 (hS w).le)]
      have h3 : L.φ w / (1 - L.F w) ≤ A / σ := div_le_div₀ hA.le (hφ w) hσ h1
      nlinarith [mul_nonneg hp1 (by linarith : 0 ≤ 1 + |w|), mul_nonneg hp2 hw0]
    · unfold s₂
      rw [abs_neg, abs_div, abs_of_pos (pow_pos (hS w) 2)]
      have h3 : |L.φ w * L.h' w * (1 - L.F w) + L.φ w ^ 2| ≤ (A * C + A ^ 2) * (1 + |w|) := by
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_nonneg hφ0, abs_of_pos (hS w), abs_of_nonneg (sq_nonneg (L.φ w))]
        have h4 : L.φ w * |L.h' w| * (1 - L.F w) ≤ A * (C * (1 + |w|)) * 1 :=
          mul_le_mul (mul_le_mul (hφ w) (hgrow w hw).1 (abs_nonneg _) hA.le) h2 (hS w).le (by positivity)
        have h5 : L.φ w ^ 2 ≤ A ^ 2 := pow_le_pow_left₀ hφ0 (hφ w) 2
        nlinarith [mul_nonneg (sq_nonneg A) hw0]
      have h6 : |L.φ w * L.h' w * (1 - L.F w) + L.φ w ^ 2| / (1 - L.F w) ^ 2 ≤ (A * C + A ^ 2) * (1 + |w|) / σ ^ 2 :=
        div_le_div₀ (by positivity) h3 (pow_pos hσ 2) (pow_le_pow_left₀ hσ.le h1 2)
      refine h6.trans ?_
      rw [mul_div_right_comm]
      nlinarith [mul_nonneg hp2 (by linarith : 0 ≤ 1 + |w|)]

section
variable {K : Type*} [Fintype K]

/-- `g` along a line of parameters: a sum of pieces, each at a place that is linear in `y` and changes linearly with `t`. -/
noncomputable def gAt (q : K → ℝ → ℝ) (a b α β : K → ℝ) (t u : ℝ) : ℝ := ∑ i, q i ((b i + t * β i) * u + (a i + t * α i))

noncomputable def g₁At (q₁ : K → ℝ → ℝ) (a b α β : K → ℝ) (t u : ℝ) : ℝ := ∑ i, q₁ i ((b i + t * β i) * u + (a i + t * α i)) * (β i * u + α i)

noncomputable def g₂At (q₂ : K → ℝ → ℝ) (a b α β : K → ℝ) (t u : ℝ) : ℝ := ∑ i, q₂ i ((b i + t * β i) * u + (a i + t * α i)) * (β i * u + α i) ^ 2

lemma poly_exp_integrable (n : ℕ) {κ : ℝ} (hκ : 0 < κ) (C : ℝ) : Integrable fun u : ℝ => C * (1 + |u|) ^ n * exp (-(κ * |u|)) := by
  -- a power is below an exponential
  obtain ⟨M, hM⟩ : ∃ M, ∀ x : ℝ, 0 ≤ x → (1 + x) ^ n * exp (-(κ / 2 * x)) ≤ M := by
    have h1 : Tendsto (fun x : ℝ => (1 + x) ^ n * exp (-(κ / 2 * (1 + x)))) atTop (𝓝 0) := by
      have := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (n : ℝ) (κ / 2) (by positivity)).comp (tendsto_atTop_add_const_left atTop 1 tendsto_id)
      refine this.congr fun x => ?_
      simp only [Function.comp_apply, id, rpow_natCast]; rw [neg_mul]
    have h2 : Continuous fun x : ℝ => (1 + x) ^ n * exp (-(κ / 2 * (1 + x))) := by fun_prop
    obtain ⟨x₀, hx₀⟩ := eventually_atTop.mp (h1.eventually (gt_mem_nhds one_pos))
    obtain ⟨M, hM⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := x₀)).bddAbove_image h2.continuousOn
    refine ⟨max M 1 * exp (κ / 2), fun x hx => ?_⟩
    have e : (1 + x) ^ n * exp (-(κ / 2 * x)) = (1 + x) ^ n * exp (-(κ / 2 * (1 + x))) * exp (κ / 2) := by
      rw [mul_assoc, ← exp_add]; congr 2; ring
    rw [e]
    refine mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
    rcases le_total x x₀ with h | h
    · exact (hM (mem_image_of_mem _ ⟨hx, h⟩)).trans (le_max_left _ _)
    · exact (hx₀ x h).le.trans (le_max_right _ _)
  have hM0 : 0 ≤ M := le_trans (by positivity) (hM 0 le_rfl)
  refine ((exp_neg_abs_integrable (half_pos hκ)).const_mul (|C| * M)).mono' (by fun_prop : Continuous fun u : ℝ =>
    C * (1 + |u|) ^ n * exp (-(κ * |u|))).aestronglyMeasurable (ae_of_all _ fun u => ?_)
  rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos (exp_pos _), abs_of_nonneg (by positivity : 0 ≤ (1 + |u|) ^ n)]
  have h3 := hM |u| (abs_nonneg u)
  have e : exp (-(κ * |u|)) = exp (-(κ / 2 * |u|)) * exp (-(κ / 2 * |u|)) := by rw [← exp_add]; congr 1; ring
  rw [e]
  have h4 := mul_le_mul_of_nonneg_right h3 (exp_pos (-(κ / 2 * |u|))).le
  have h5 := mul_le_mul_of_nonneg_left h4 (abs_nonneg C)
  linarith

/-- What is needed of the pieces: that of `k` is the log of a density with tails that are exponential at least, the others are not above 0, and every slope is above 0 at
`t = 0`. The window ends at a place `Y`. -/
structure Good (q q₁ q₂ : K → ℝ → ℝ) (b : K → ℝ) (k : K) (U : Set ℝ) (Y : ℝ) : Prop where
  piece : ∀ i, Piece (q i) (q₁ i) (q₂ i)
  tail : ∃ A B, 0 < B ∧ ∀ w, q k w ≤ A - B * |w|
  le : ∀ i, i ≠ k → ∀ w, q i w ≤ 0
  slope : ∀ i, 0 < b i
  meas : MeasurableSet U
  ends : ∀ u ∈ U, u ≤ Y

variable {q q₁ q₂ : K → ℝ → ℝ} {a b α β : K → ℝ} {k : K} {U : Set ℝ} {Y : ℝ}

lemma gAt_hasDerivAt (h : ∀ i, Piece (q i) (q₁ i) (q₂ i)) (t u : ℝ) :
    HasDerivAt (fun t => gAt q a b α β t u) (g₁At q₁ a b α β t u) t ∧ HasDerivAt (fun t => g₁At q₁ a b α β t u) (g₂At q₂ a b α β t u) t := by
  have hz : ∀ i, HasDerivAt (fun t : ℝ => (b i + t * β i) * u + (a i + t * α i)) (β i * u + α i) t := fun i => by
    have h1 : HasDerivAt (fun t : ℝ => t * β i) (β i) t := by simpa using (hasDerivAt_id t).mul_const (β i)
    have h2 : HasDerivAt (fun t : ℝ => t * α i) (α i) t := by simpa using (hasDerivAt_id t).mul_const (α i)
    exact ((h1.const_add (b i)).mul_const u).add (h2.const_add (a i))
  constructor
  · exact HasDerivAt.fun_sum fun i _ => ((h i).d1 _).comp t (hz i)
  · refine (HasDerivAt.fun_sum fun i _ => (((h i).d2 _).comp t (hz i)).mul_const (β i * u + α i)).congr_deriv ?_
    exact Finset.sum_congr rfl fun i _ => by ring

lemma gAt_continuous (h : ∀ i, Piece (q i) (q₁ i) (q₂ i)) (t : ℝ) :
    Continuous (gAt q a b α β t) ∧ Continuous (g₁At q₁ a b α β t) ∧ Continuous (g₂At q₂ a b α β t) := by
  have c0 : ∀ i, Continuous (q i) := fun i => continuous_iff_continuousAt.mpr fun w => ((h i).d1 w).continuousAt
  have c1 : ∀ i, Continuous (q₁ i) := fun i => continuous_iff_continuousAt.mpr fun w => ((h i).d2 w).continuousAt
  refine ⟨continuous_finsetSum _ fun i _ => (c0 i).comp (by fun_prop), continuous_finsetSum _ fun i _ => ((c1 i).comp (by fun_prop)).mul (by fun_prop),
    continuous_finsetSum _ fun i _ => ((h i).cont.comp (by fun_prop)).mul (by fun_prop)⟩

/-- Near `t = 0` the function and its slopes lie under one function with a finite integral. -/
lemma window_dominated (h : Good q q₁ q₂ b k U Y) : ∃ t₀ > 0, ∃ bd : ℝ → ℝ, Integrable bd ∧ ∀ t, |t| < t₀ → ∀ u ∈ U,
    exp (gAt q a b α β t u) ≤ bd u ∧ |g₁At q₁ a b α β t u * exp (gAt q a b α β t u)| ≤ bd u ∧
      |(g₂At q₂ a b α β t u + g₁At q₁ a b α β t u ^ 2) * exp (gAt q a b α β t u)| ≤ bd u := by
  classical
  -- a neighbourhood in which the slopes stay above half of what they are
  obtain ⟨t₀, ht₀, ht1, hb⟩ : ∃ t₀ > 0, t₀ ≤ 1 ∧ ∀ i, t₀ * |β i| ≤ b i / 2 := by
    have : ∀ᶠ t : ℝ in 𝓝 0, ∀ i, t * |β i| < b i / 2 := eventually_all.mpr fun i => by
      have : Tendsto (fun t : ℝ => t * |β i|) (𝓝 0) (𝓝 (0 * |β i|)) := tendsto_id.mul_const _
      rw [zero_mul] at this
      exact this.eventually (gt_mem_nhds (half_pos (h.slope i)))
    obtain ⟨t, ⟨h1, h2⟩, h3⟩ := ((this.and (gt_mem_nhds one_pos)).filter_mono nhdsWithin_le_nhds |>.and (self_mem_nhdsWithin : Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
    exact ⟨t, h3, h2.le, fun i => (h1 i).le⟩
  -- the places and their changes
  set R : K → ℝ := fun i => b i + |β i| + |a i| + |α i|
  have hR : ∀ i, 0 ≤ R i := fun i => by have := (h.slope i).le; positivity
  set z : K → ℝ → ℝ → ℝ := fun i t u => (b i + t * β i) * u + (a i + t * α i)
  have ht : ∀ {t}, |t| < t₀ → |t| ≤ 1 := fun h => h.le.trans ht1
  have hzR : ∀ i t u, |t| < t₀ → |z i t u| ≤ R i * (1 + |u|) := fun i t u h' => by
    have h1 : |b i + t * β i| ≤ b i + |β i| := (abs_add_le _ _).trans (by
      rw [abs_of_pos (h.slope i), abs_mul]; have := mul_le_mul_of_nonneg_right (ht h') (abs_nonneg (β i)); linarith)
    have h2 : |a i + t * α i| ≤ |a i| + |α i| := (abs_add_le _ _).trans (by
      rw [abs_mul]; have := mul_le_mul_of_nonneg_right (ht h') (abs_nonneg (α i)); linarith)
    calc |z i t u| ≤ |b i + t * β i| * |u| + |a i + t * α i| := by rw [← abs_mul]; exact abs_add_le _ _
      _ ≤ (b i + |β i|) * |u| + (|a i| + |α i|) := add_le_add (mul_le_mul_of_nonneg_right h1 (abs_nonneg u)) h2
      _ ≤ R i * (1 + |u|) := by
          simp only [R]
          nlinarith [abs_nonneg u, abs_nonneg (a i), abs_nonneg (α i), abs_nonneg (β i), (h.slope i), mul_nonneg (abs_nonneg (a i)) (abs_nonneg u),
            mul_nonneg (abs_nonneg (α i)) (abs_nonneg u)]
  have hδ : ∀ i u, |β i * u + α i| ≤ R i * (1 + |u|) := fun i u => by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]; simp only [R]
    nlinarith [abs_nonneg u, abs_nonneg (a i), abs_nonneg (α i), abs_nonneg (β i), (h.slope i), mul_nonneg (abs_nonneg (a i)) (abs_nonneg u),
      mul_nonneg (abs_nonneg (α i)) (abs_nonneg u), mul_nonneg (h.slope i).le (abs_nonneg u)]
  have hsl : ∀ i t, |t| < t₀ → b i / 2 ≤ b i + t * β i := fun i t h' => by
    have h1 : |t * β i| ≤ b i / 2 := by rw [abs_mul]; exact (mul_le_mul_of_nonneg_right h'.le (abs_nonneg _)).trans (hb i)
    linarith [(abs_le.mp h1).1]
  -- the places stay below a number in the window
  set Z : K → ℝ := fun i => R i * (1 + |Y|)
  have hzZ : ∀ i t, |t| < t₀ → ∀ u ∈ U, z i t u ≤ Z i := fun i t h' u hu => by
    have h1 : z i t u ≤ z i t Y := by
      have : 0 ≤ b i + t * β i := (half_pos (h.slope i)).le.trans (hsl i t h')
      have := mul_le_mul_of_nonneg_left (h.ends u hu) this
      simp only [z]; linarith
    exact h1.trans ((le_abs_self _).trans (hzR i t Y h'))
  choose C hC hgrow using fun i => (h.piece i).grow (Z i)
  obtain ⟨A, B, hB, htail⟩ := h.tail
  -- the sizes of the slopes
  set C₁ := ∑ i, C i * (1 + R i) * R i
  have hC₁ : 0 ≤ C₁ := Finset.sum_nonneg fun i _ => mul_nonneg (mul_nonneg (hC i) (by linarith [hR i])) (hR i)
  set C₂ := ∑ i, C i * (1 + R i) * R i ^ 2
  have hC₂ : 0 ≤ C₂ := Finset.sum_nonneg fun i _ => mul_nonneg (mul_nonneg (hC i) (by linarith [hR i])) (sq_nonneg _)
  have one : ∀ i t u, |t| < t₀ → 1 + |z i t u| ≤ (1 + R i) * (1 + |u|) := fun i t u h' => by
    have := hzR i t u h'; nlinarith [abs_nonneg u]
  have b1 : ∀ t, |t| < t₀ → ∀ u ∈ U, |g₁At q₁ a b α β t u| ≤ C₁ * (1 + |u|) ^ 2 := fun t h' u hu => by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [abs_mul]
    calc |q₁ i (z i t u)| * |β i * u + α i| ≤ C i * ((1 + R i) * (1 + |u|)) * (R i * (1 + |u|)) :=
          mul_le_mul ((hgrow i _ (hzZ i t h' u hu)).1.trans (mul_le_mul_of_nonneg_left (one i t u h') (hC i))) (hδ i u) (abs_nonneg _)
            (mul_nonneg (hC i) (mul_nonneg (by linarith [hR i]) (by positivity)))
      _ = _ := by ring
  have b2 : ∀ t, |t| < t₀ → ∀ u ∈ U, |g₂At q₂ a b α β t u| ≤ C₂ * (1 + |u|) ^ 3 := fun t h' u hu => by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [abs_mul, abs_pow]
    calc |q₂ i (z i t u)| * |β i * u + α i| ^ 2 ≤ C i * ((1 + R i) * (1 + |u|)) * (R i * (1 + |u|)) ^ 2 :=
          mul_le_mul ((hgrow i _ (hzZ i t h' u hu)).2.trans (mul_le_mul_of_nonneg_left (one i t u h') (hC i))) (pow_le_pow_left₀ (abs_nonneg _) (hδ i u) 2)
            (by positivity) (mul_nonneg (hC i) (mul_nonneg (by linarith [hR i]) (by positivity)))
      _ = _ := by ring
  -- the size of the function itself
  set κ := B * (b k / 2)
  have hκ : 0 < κ := mul_pos hB (half_pos (h.slope k))
  set A' := exp (A + B * (|a k| + |α k|))
  have b0 : ∀ t, |t| < t₀ → ∀ u, exp (gAt q a b α β t u) ≤ A' * exp (-(κ * |u|)) := fun t h' u => by
    rw [← exp_add]
    refine exp_le_exp.mpr ?_
    have h1 : gAt q a b α β t u ≤ q k (z k t u) := by
      unfold gAt
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
      have : ∑ i ∈ Finset.univ.erase k, q i ((b i + t * β i) * u + (a i + t * α i)) ≤ 0 := Finset.sum_nonpos fun i hi => h.le i (Finset.ne_of_mem_erase hi) _
      linarith
    have h2 : b k / 2 * |u| - (|a k| + |α k|) ≤ |z k t u| := by
      have h3 : |a k + t * α k| ≤ |a k| + |α k| := (abs_add_le _ _).trans (by
        rw [abs_mul]; have := mul_le_mul_of_nonneg_right (ht h') (abs_nonneg (α k)); linarith)
      have h4 : |(b k + t * β k) * u| = (b k + t * β k) * |u| := by
        rw [abs_mul, abs_of_nonneg ((half_pos (h.slope k)).le.trans (hsl k t h'))]
      have h5 := abs_sub_abs_le_abs_sub ((b k + t * β k) * u) (-(a k + t * α k))
      rw [abs_neg, sub_neg_eq_add, h4] at h5
      have h6 := mul_le_mul_of_nonneg_right (hsl k t h') (abs_nonneg u)
      simp only [z]; linarith
    have h7 := htail (z k t u)
    have h8 := mul_le_mul_of_nonneg_left h2 hB.le
    simp only [κ]; linarith
  refine ⟨t₀, ht₀, fun u => A' * (1 + C₁ + C₂ + C₁ ^ 2) * (1 + |u|) ^ 4 * exp (-(κ * |u|)), poly_exp_integrable 4 hκ _, fun t h' u hu => ?_⟩
  have hv : 1 ≤ 1 + |u| := by linarith [abs_nonneg u]
  have p0 : (1 : ℝ) ≤ (1 + |u|) ^ 4 := one_le_pow₀ hv
  have p2 : (1 + |u|) ^ 2 ≤ (1 + |u|) ^ 4 := pow_le_pow_right₀ hv (by norm_num)
  have p3 : (1 + |u|) ^ 3 ≤ (1 + |u|) ^ 4 := pow_le_pow_right₀ hv (by norm_num)
  have hE : 0 < A' * exp (-(κ * |u|)) := mul_pos (exp_pos _) (exp_pos _)
  have fin : ∀ {x y : ℝ}, 0 ≤ x → x ≤ y → 0 ≤ y → ∀ {w : ℝ}, 0 ≤ w → w ≤ A' * exp (-(κ * |u|)) → x * w ≤ y * (A' * exp (-(κ * |u|))) :=
    fun hx hxy hy _ hw hw' => mul_le_mul hxy hw' hw hy
  have e0 := (exp_pos (gAt q a b α β t u)).le
  have key : ∀ {x y : ℝ}, 0 ≤ x → x ≤ y * (1 + |u|) ^ 4 → 0 ≤ y → y ≤ 1 + C₁ + C₂ + C₁ ^ 2 →
      x * exp (gAt q a b α β t u) ≤ A' * (1 + C₁ + C₂ + C₁ ^ 2) * (1 + |u|) ^ 4 * exp (-(κ * |u|)) := fun {x y} hx hxy hy hyC => by
    have h9 : x ≤ (1 + C₁ + C₂ + C₁ ^ 2) * (1 + |u|) ^ 4 := hxy.trans (mul_le_mul_of_nonneg_right hyC (by positivity))
    refine (fin hx h9 (hx.trans h9) e0 (b0 t h' u)).trans (le_of_eq (by ring))
  refine ⟨?_, ?_, ?_⟩
  · have := key (x := 1) (y := 1) zero_le_one (by linarith) zero_le_one (by nlinarith [sq_nonneg C₁])
    simpa using this
  · rw [abs_mul, abs_of_pos (exp_pos _)]
    exact key (abs_nonneg _) ((b1 t h' u hu).trans (mul_le_mul_of_nonneg_left p2 hC₁)) hC₁ (by nlinarith [sq_nonneg C₁])
  · rw [abs_mul, abs_of_pos (exp_pos _)]
    refine key (y := C₂ + C₁ ^ 2) (abs_nonneg _) ?_ (by positivity) (by linarith)
    refine (abs_add_le _ _).trans ?_
    rw [abs_pow]
    have h9 := pow_le_pow_left₀ (abs_nonneg _) (b1 t h' u hu) 2
    have h10 : (C₁ * (1 + |u|) ^ 2) ^ 2 = C₁ ^ 2 * (1 + |u|) ^ 4 := by ring
    rw [h10] at h9
    have h11 := (b2 t h' u hu).trans (mul_le_mul_of_nonneg_left p3 hC₂)
    linarith

set_option maxHeartbeats 1600000 in
/-- **The second derivative of the log of a window's integral** along a line of parameters: the mean of `g''` and the variance of `g'`. -/
theorem window_bend (h : Good q q₁ q₂ b k U Y) (hU : 0 < volume U) :
    ∃ D : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t => log (∫ u in U, exp (gAt q a b α β t u))) (D t) t) ∧
      HasDerivAt D (bend (volume.restrict U) (gAt q a b α β 0) (g₁At q₁ a b α β 0) (g₂At q₂ a b α β 0)) 0 := by
  obtain ⟨t₀, ht₀, bd, hbd, hdom⟩ := window_dominated (a := a) (α := α) (β := β) h
  set μ := volume.restrict U
  have hμ : NeZero μ := ⟨by rw [Ne, Measure.restrict_eq_zero]; exact hU.ne'⟩
  have cont := gAt_continuous (a := a) (b := b) (α := α) (β := β) h.piece
  have der := gAt_hasDerivAt (a := a) (b := b) (α := α) (β := β) h.piece
  have hbd' : Integrable bd μ := hbd.integrableOn
  have mem : ∀ᵐ u ∂μ, u ∈ U := ae_restrict_mem h.meas
  have ball : ∀ {t}, |t| < t₀ → Metric.ball t (t₀ - |t|) ∈ 𝓝 t := fun h' => Metric.ball_mem_nhds _ (by linarith)
  have inb : ∀ {t s}, |t| < t₀ → s ∈ Metric.ball t (t₀ - |t|) → |s| < t₀ := fun {t s} h' hs => by
    rw [Metric.mem_ball, Real.dist_eq] at hs
    have := abs_sub_abs_le_abs_sub s t
    linarith
  have m0 : ∀ t, AEStronglyMeasurable (fun u => exp (gAt q a b α β t u)) μ := fun t => (cont t).1.rexp.aestronglyMeasurable
  have m1 : ∀ t, AEStronglyMeasurable (fun u => g₁At q₁ a b α β t u * exp (gAt q a b α β t u)) μ := fun t => ((cont t).2.1.mul (cont t).1.rexp).aestronglyMeasurable
  have m2 : ∀ t, AEStronglyMeasurable (fun u => (g₂At q₂ a b α β t u + g₁At q₁ a b α β t u ^ 2) * exp (gAt q a b α β t u)) μ := fun t =>
    (((cont t).2.2.add ((cont t).2.1.pow 2)).mul (cont t).1.rexp).aestronglyMeasurable
  have i0 : ∀ {t}, |t| < t₀ → Integrable (fun u => exp (gAt q a b α β t u)) μ := fun {t} h' => hbd'.mono' (m0 t) (by
    filter_upwards [mem] with u hu; rw [Real.norm_eq_abs, abs_of_pos (exp_pos _)]; exact (hdom t h' u hu).1)
  have i1 : ∀ {t}, |t| < t₀ → Integrable (fun u => g₁At q₁ a b α β t u * exp (gAt q a b α β t u)) μ := fun {t} h' => hbd'.mono' (m1 t) (by
    filter_upwards [mem] with u hu; exact (hdom t h' u hu).2.1)
  have h00 : |(0 : ℝ)| < t₀ := by simpa using ht₀
  -- the first derivative of the integral, and the second
  have d1 : ∀ {t}, |t| < t₀ → HasDerivAt (fun t => ∫ u in U, exp (gAt q a b α β t u)) (∫ u in U, g₁At q₁ a b α β t u * exp (gAt q a b α β t u)) t := fun {t} h' =>
    (hasDerivAt_integral_of_dominated_loc_of_deriv_le (ball h') (Eventually.of_forall m0) (i0 h') (m1 t)
      (by filter_upwards [mem] with u hu s hs using (hdom s (inb h' hs) u hu).2.1) hbd'
      (ae_of_all _ fun u s _ => ((der s u).1.exp).congr_deriv (by ring))).2
  have d2 : HasDerivAt (fun t => ∫ u in U, g₁At q₁ a b α β t u * exp (gAt q a b α β t u))
      (∫ u in U, (g₂At q₂ a b α β 0 u + g₁At q₁ a b α β 0 u ^ 2) * exp (gAt q a b α β 0 u)) 0 :=
    (hasDerivAt_integral_of_dominated_loc_of_deriv_le (ball h00) (Eventually.of_forall m1) (i1 h00) (m2 0)
      (by filter_upwards [mem] with u hu s hs using (hdom s (inb h00 hs) u hu).2.2) hbd'
      (ae_of_all _ fun u s _ => ((der s u).2.mul (der s u).1.exp).congr_deriv (by ring))).2
  have pos : ∀ {t}, |t| < t₀ → 0 < ∫ u in U, exp (gAt q a b α β t u) := fun h' => integral_exp_pos (i0 h')
  refine ⟨fun t => (∫ u in U, g₁At q₁ a b α β t u * exp (gAt q a b α β t u)) / ∫ u in U, exp (gAt q a b α β t u), ?_, ?_⟩
  · have : ∀ᶠ t : ℝ in 𝓝 0, |t| < t₀ := by
      filter_upwards [Metric.ball_mem_nhds (0 : ℝ) ht₀] with t ht
      rwa [Metric.mem_ball, Real.dist_eq, sub_zero] at ht
    filter_upwards [this] with t ht using (d1 ht).log (pos ht).ne'
  · refine (d2.div (d1 h00) (pos h00).ne').congr_deriv ?_
    have alg : ∀ X Y I : ℝ, I ≠ 0 → (X * I - Y * Y) / I ^ 2 = X / I - (Y / I) ^ 2 := fun X Y I hI => by field_simp
    exact alg _ _ _ (pos h00).ne'

end

end Surpyval.MultistateRatio

#print axioms Surpyval.MultistateRatio.near_fit_inequality
#print axioms Surpyval.MultistateRatio.window_bend
