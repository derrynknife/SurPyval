import SurpyvalProofs.TruncatedNormalTail
import SurpyvalProofs.TruncatedCharts

/-!
# The slope over a box

For **Theorem 12 (b)** of `docs/proofs/truncated.rst`, (4): what the slope of a row in one coordinate, `E[g₁ | E] - E[g₁ | F]`, can change by along a step. `mean_moves` is its derivative, the mean of `g₁'` and the covariance of `g₁` with the step's `f`;
`covariance_quarter` bounds a covariance by a quarter of the product of the two ranges of values, `slope_moves` puts them together for stretches with two ends, which is what the page's charts have but for the normal's units still running.
For those, `covariance_sign` says that the covariance of `y` and `y² / 2` is not below 0, so that of two of them the larger bounds the difference, and `covariance_spreads` bounds it by the product of the two spreads.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedBoxSlope

open TruncatedBox

/-! ## Covariances -/

/-- The covariance on `S` where `p` is the density but for a constant. -/
noncomputable def cov (S : Set ℝ) (p g f : ℝ → ℝ) : ℝ := mean S p (fun y => g y * f y) - mean S p g * mean S p f

section cov
variable {S : Set ℝ} {p g f : ℝ → ℝ} (h0 : ∀ y, 0 ≤ p y) (hP : 0 < ∫ y in S, p y) (ip : IntegrableOn p S)
include h0 hP ip

/-- The mean of a square about any two numbers. -/
lemma mean_about (i1 : IntegrableOn (fun y => p y * g y) S) (i2 : IntegrableOn (fun y => p y * f y) S) (i3 : IntegrableOn (fun y => p y * (g y * f y)) S) (a b : ℝ) :
    IntegrableOn (fun y => p y * ((g y - a) * (f y - b))) S ∧ (∫ y in S, p y * ((g y - a) * (f y - b))) / ∫ y in S, p y = cov S p g f + (mean S p g - a) * (mean S p f - b) := by
  have e : (fun y => p y * ((g y - a) * (f y - b))) = fun y => (p y * (g y * f y) - b * (p y * g y)) - (a * (p y * f y) - a * b * p y) := by funext y; ring
  have j1 := i3.sub (i1.const_mul b)
  have j2 := (i2.const_mul a).sub (ip.const_mul (a * b))
  refine ⟨by rw [e]; exact j1.sub j2, ?_⟩
  have s1 := integral_sub j1 j2
  have s2 := integral_sub i3 (i1.const_mul b)
  have s3 := integral_sub (i2.const_mul a) (ip.const_mul (a * b))
  simp only [Pi.sub_apply] at s1 s2 s3
  rw [e, s1, s2, s3, integral_const_mul, integral_const_mul, integral_const_mul]
  unfold cov mean; field_simp; ring

/-- The variance is not below 0, and at most a quarter of the square of the range of the values. -/
lemma variance_quarter {α β : ℝ} (hS : MeasurableSet S) (i1 : IntegrableOn (fun y => p y * g y) S) (i3 : IntegrableOn (fun y => p y * (g y * g y)) S) (hb : ∀ y ∈ S, g y ∈ Icc α β) : cov S p g g ≤ (β - α) ^ 2 / 4 := by
  obtain ⟨-, e⟩ := mean_about h0 hP ip i1 i1 i3 α β
  have : (∫ y in S, p y * ((g y - α) * (g y - β))) / ∫ y in S, p y ≤ 0 := div_nonpos_of_nonpos_of_nonneg (setIntegral_nonpos hS fun y hy => mul_nonpos_of_nonneg_of_nonpos (h0 y) (mul_nonpos_of_nonneg_of_nonpos (by linarith [(hb y hy).1]) (by linarith [(hb y hy).2]))) hP.le
  rw [e] at this
  nlinarith [sq_nonneg (mean S p g - (α + β) / 2)]

lemma variance_nonneg (i1 : IntegrableOn (fun y => p y * g y) S) (i3 : IntegrableOn (fun y => p y * (g y * g y)) S) : 0 ≤ cov S p g g := by
  obtain ⟨-, e⟩ := mean_about h0 hP ip i1 i1 i3 (mean S p g) (mean S p g)
  have : 0 ≤ (∫ y in S, p y * ((g y - mean S p g) * (g y - mean S p g))) / ∫ y in S, p y := div_nonneg (integral_nonneg fun y => mul_nonneg (h0 y) (mul_self_nonneg _)) hP.le
  rw [e] at this; linarith

/-- Cauchy and Schwarz: a covariance is at most the product of the two spreads. -/
theorem covariance_spreads (ig : IntegrableOn (fun y => p y * g y) S) (iF : IntegrableOn (fun y => p y * f y) S) (igg : IntegrableOn (fun y => p y * (g y * g y)) S) (iff' : IntegrableOn (fun y => p y * (f y * f y)) S) (igf : IntegrableOn (fun y => p y * (g y * f y)) S) :
    |cov S p g f| ≤ √(cov S p g g) * √(cov S p f f) := by
  have vg := variance_nonneg h0 hP ip ig igg
  have vf := variance_nonneg h0 hP ip iF iff'
  -- the variance of `g + t f` is not below 0 for any `t`
  have q : ∀ t : ℝ, 0 ≤ cov S p g g + 2 * t * cov S p g f + t ^ 2 * cov S p f f := fun t => by
    have i1 : IntegrableOn (fun y => p y * (g y + t * f y)) S := (ig.add (iF.const_mul t)).congr (Eventually.of_forall fun y => by simp only [Pi.add_apply]; ring)
    have i2 : IntegrableOn (fun y => p y * ((g y + t * f y) * (g y + t * f y))) S := ((igg.add (igf.const_mul (2 * t))).add (iff'.const_mul (t ^ 2))).congr (Eventually.of_forall fun y => by simp only [Pi.add_apply]; ring)
    have v := variance_nonneg h0 hP ip i1 i2
    have e1 : ∫ y in S, p y * (g y + t * f y) = (∫ y in S, p y * g y) + t * ∫ y in S, p y * f y := by
      rw [← integral_const_mul, ← integral_add ig (iF.const_mul t)]; congr 1; funext y; ring
    have e2 : ∫ y in S, p y * ((g y + t * f y) * (g y + t * f y)) = (∫ y in S, p y * (g y * g y)) + 2 * t * (∫ y in S, p y * (g y * f y)) + t ^ 2 * ∫ y in S, p y * (f y * f y) := by
      have := integral_add (igg.add (igf.const_mul (2 * t))) (iff'.const_mul (t ^ 2))
      have k := integral_add igg (igf.const_mul (2 * t))
      simp only [Pi.add_apply] at this k
      rw [← integral_const_mul, ← integral_const_mul, ← k, ← this]; congr 1; funext y; ring
    have : cov S p (fun y => g y + t * f y) (fun y => g y + t * f y) = cov S p g g + 2 * t * cov S p g f + t ^ 2 * cov S p f f := by unfold cov mean; rw [e1, e2]; field_simp; ring
    rwa [this] at v
  rw [← sqrt_mul vg]
  refine abs_le_sqrt ?_
  rcases vf.eq_or_lt with e | e
  · -- then the covariance is 0
    rw [← e] at q ⊢
    by_contra hc
    have hne : cov S p g f ≠ 0 := fun h => hc (by rw [h]; simp)
    have := q (-(cov S p g g + 1) / (2 * cov S p g f))
    have e2 : cov S p g g + 2 * (-(cov S p g g + 1) / (2 * cov S p g f)) * cov S p g f + (-(cov S p g g + 1) / (2 * cov S p g f)) ^ 2 * 0 = -1 := by field_simp; ring
    rw [e2] at this; linarith
  · have := q (-cov S p g f / cov S p f f)
    have e2 : cov S p g g + 2 * (-cov S p g f / cov S p f f) * cov S p g f + (-cov S p g f / cov S p f f) ^ 2 * cov S p f f = (cov S p g g * cov S p f f - cov S p g f ^ 2) / cov S p f f := by field_simp; ring
    rw [e2] at this
    have := (div_nonneg_iff.mp this).resolve_right fun h => absurd h.2 (not_le.mpr e)
    linarith [this.1]

/-- **At most a quarter of the product of the two ranges of values.** -/
theorem covariance_quarter {α β γ δ : ℝ} (hS : MeasurableSet S) (ig : IntegrableOn (fun y => p y * g y) S) (iF : IntegrableOn (fun y => p y * f y) S) (igg : IntegrableOn (fun y => p y * (g y * g y)) S) (iff' : IntegrableOn (fun y => p y * (f y * f y)) S)
    (igf : IntegrableOn (fun y => p y * (g y * f y)) S) (hαβ : α ≤ β) (hγδ : γ ≤ δ) (hb : ∀ y ∈ S, g y ∈ Icc α β) (hc : ∀ y ∈ S, f y ∈ Icc γ δ) : |cov S p g f| ≤ (β - α) * (δ - γ) / 4 := by
  refine (covariance_spreads h0 hP ip ig iF igg iff' igf).trans ?_
  have a : √(cov S p g g) ≤ (β - α) / 2 := sqrt_le_iff.mpr ⟨by linarith, (variance_quarter h0 hP ip hS ig igg hb).trans (le_of_eq (by ring))⟩
  have b : √(cov S p f f) ≤ (δ - γ) / 2 := sqrt_le_iff.mpr ⟨by linarith, (variance_quarter h0 hP ip hS iF iff' hc).trans (le_of_eq (by ring))⟩
  calc _ ≤ (β - α) / 2 * ((δ - γ) / 2) := mul_le_mul a b (sqrt_nonneg _) (by linarith)
    _ = _ := by ring

/-- Two functions that both rise have a covariance that is not below 0. (Chebyshev.) -/
theorem covariance_sign (hS : MeasurableSet S) (hg : MonotoneOn g S) (hf : MonotoneOn f S) (ig : IntegrableOn (fun y => p y * g y) S) (iF : IntegrableOn (fun y => p y * f y) S) (igf : IntegrableOn (fun y => p y * (g y * f y)) S) :
    0 ≤ cov S p g f := by
  set m := mean S p f with hm
  have about := fun a => mean_about h0 hP ip ig iF igf a m
  have e : ∀ a, (∫ y in S, p y * ((g y - a) * (f y - m))) / ∫ y in S, p y = cov S p g f := fun a => by rw [(about a).2]; ring
  have zero : ∫ y in S, p y * (f y - m) = 0 := by
    have k := integral_sub iF (ip.mul_const m)
    have : (fun y => p y * (f y - m)) = fun y => p y * f y - p y * m := by funext y; ring
    rw [this, k, integral_mul_const, hm]; unfold mean; field_simp; ring
  have i1 : IntegrableOn (fun y => p y * (f y - m)) S := (iF.sub (ip.mul_const m)).congr (Eventually.of_forall fun y => by simp only [Pi.sub_apply]; ring)
  -- if `f - m` has one sign it is 0 where the density is not
  have flat : (fun y => p y * (f y - m)) =ᵐ[volume.restrict S] 0 → 0 ≤ cov S p g f := fun h => by
    rw [← e 0]
    have : ∫ y in S, p y * ((g y - 0) * (f y - m)) = 0 := by
      refine integral_eq_zero_of_ae (h.mono fun y hy => ?_)
      have hy : p y * (f y - m) = 0 := hy
      simp only [Pi.zero_apply]; linear_combination (g y) * hy
    rw [this]; simp
  by_cases low : ∃ y ∈ S, f y < m
  · by_cases high : ∃ y ∈ S, m ≤ f y
    · obtain ⟨y0, s0, l0⟩ := low
      obtain ⟨y1, s1, l1⟩ := high
      have order : ∀ y ∈ S, ∀ y' ∈ S, f y < m → m ≤ f y' → g y ≤ g y' := fun y hy y' hy' h h' => hg hy hy' (not_lt.mp fun hc => absurd (hf hy' hy hc.le) (not_le.mpr (h.trans_le h')))
      have bdd : BddAbove (g '' {y | y ∈ S ∧ f y < m}) := ⟨g y1, by rintro _ ⟨y, ⟨hy, h⟩, rfl⟩; exact order y hy y1 s1 h l1⟩
      set a := sSup (g '' {y | y ∈ S ∧ f y < m}) with ha
      rw [← e a]
      refine div_nonneg (setIntegral_nonneg hS fun y hy => mul_nonneg (h0 y) ?_) hP.le
      rcases lt_or_ge (f y) m with h | h
      · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (le_csSup bdd ⟨y, ⟨hy, h⟩, rfl⟩)) (by linarith)
      · refine mul_nonneg (sub_nonneg.mpr (csSup_le ⟨_, y0, ⟨s0, l0⟩, rfl⟩ ?_)) (by linarith)
        rintro _ ⟨z, ⟨hz, hz'⟩, rfl⟩; exact order z hz y hy hz' h
    · push Not at high
      refine flat ?_
      have nn : 0 ≤ᵐ[volume.restrict S] fun y => -(p y * (f y - m)) := (ae_restrict_iff' hS).mpr (Eventually.of_forall fun y hy => by have := mul_nonneg (h0 y) (sub_nonneg.mpr (high y hy).le); simp only [Pi.zero_apply]; linarith)
      have := (integral_eq_zero_iff_of_nonneg_ae nn i1.neg).mp (by rw [integral_neg, zero, neg_zero])
      exact this.mono fun y hy => by simpa using hy
  · push Not at low
    refine flat ?_
    exact (integral_eq_zero_iff_of_nonneg_ae ((ae_restrict_iff' hS).mpr (Eventually.of_forall fun y hy => mul_nonneg (h0 y) (sub_nonneg.mpr (low y hy)))) i1).mp zero
end cov

/-! ## The derivative of a mean -/

/-- A family of exponents `ψ s` with the slope `f s` along the step, and `g s` the slope in one coordinate, with `g' s` its own: all continuous in both. -/
structure Moves (ψ f g g' : ℝ → ℝ → ℝ) : Prop where
  one : ∀ s y, HasDerivAt (fun s => ψ s y) (f s y) s
  two : ∀ s y, HasDerivAt (fun s => g s y) (g' s y) s
  cψ : Continuous fun q : ℝ × ℝ => ψ q.1 q.2
  cf : Continuous fun q : ℝ × ℝ => f q.1 q.2
  cg : Continuous fun q : ℝ × ℝ => g q.1 q.2
  cg' : Continuous fun q : ℝ × ℝ => g' q.1 q.2

/-- An integral over a stretch with two ends, of what is continuous in both. -/
lemma under_integral {K K' : ℝ → ℝ → ℝ} (d : ∀ s y, HasDerivAt (fun s => K s y) (K' s y) s) (c : Continuous fun q : ℝ × ℝ => K q.1 q.2) (c' : Continuous fun q : ℝ × ℝ => K' q.1 q.2) (l r s : ℝ) :
    HasDerivAt (fun s => ∫ y in Ioo l r, K s y) (∫ y in Ioo l r, K' s y) s := by
  obtain ⟨B, hB⟩ := ((isCompact_Icc (a := s - 1) (b := s + 1)).prod (isCompact_Icc (a := l) (b := r))).exists_bound_of_continuousOn c'.continuousOn
  have co : ∀ s, Continuous (K s) := fun s => c.comp (Continuous.prodMk_right s)
  have co' : ∀ s, Continuous (K' s) := fun s => c'.comp (Continuous.prodMk_right s)
  have int : IntegrableOn (K s) (Ioo l r) := ((co s).continuousOn.integrableOn_compact isCompact_Icc).mono_set Ioo_subset_Icc_self
  exact (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict (Ioo l r)) (bound := fun _ => B) (Icc_mem_nhds (show s - 1 < s by linarith) (show s < s + 1 by linarith)) (Eventually.of_forall fun s => (co s).aestronglyMeasurable) int (co' s).aestronglyMeasurable
    ((ae_restrict_iff' measurableSet_Ioo).mpr (Eventually.of_forall fun y hy s hs => hB (s, y) ⟨hs, Ioo_subset_Icc_self hy⟩)) (integrable_const B) (Eventually.of_forall fun y s _ => d s y)).2

variable {ψ f g g' : ℝ → ℝ → ℝ}

/-- **(4)**, one of its halves: along the step the mean of `g` moves by the mean of `g'` and the covariance of `g` and `f`. -/
theorem mean_moves (h : Moves ψ f g g') {l r : ℝ} (hlr : l < r) (s : ℝ) :
    HasDerivAt (fun s => mean (Ioo l r) (fun y => exp (ψ s y)) (g s)) (mean (Ioo l r) (fun y => exp (ψ s y)) (g' s) + cov (Ioo l r) (fun y => exp (ψ s y)) (g s) (f s)) s := by
  have cψ := h.cψ; have cf := h.cf; have cg := h.cg; have cg' := h.cg'
  have co : ∀ {K : ℝ → ℝ → ℝ}, (Continuous fun q : ℝ × ℝ => K q.1 q.2) → Continuous (K s) := fun c => c.comp (Continuous.prodMk_right s)
  have int : ∀ {K : ℝ → ℝ}, Continuous K → IntegrableOn K (Ioo l r) := fun c => (c.continuousOn.integrableOn_compact isCompact_Icc).mono_set Ioo_subset_Icc_self
  have a1 := co cψ; have a2 := co cf; have a3 := co cg; have a4 := co cg'
  have dD := under_integral (K := fun s y => exp (ψ s y)) (K' := fun s y => exp (ψ s y) * f s y) (fun s y => (h.one s y).exp) (by fun_prop) (by fun_prop) l r s
  have dN := under_integral (K := fun s y => exp (ψ s y) * g s y) (K' := fun s y => exp (ψ s y) * (g' s y) + exp (ψ s y) * (g s y * f s y)) (fun s y => ((h.one s y).exp.mul (h.two s y)).congr_deriv (by ring)) (by fun_prop) (by fun_prop) l r s
  have pos : 0 < ∫ y in Ioo l r, exp (ψ s y) := by
    rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hlr.le]
    exact intervalIntegral.intervalIntegral_pos_of_pos ((continuous_exp.comp a1).intervalIntegrable _ _) (fun y => exp_pos _) hlr
  refine (dN.div dD pos.ne').congr_deriv ?_
  rw [integral_add (int (by fun_prop)) (int (by fun_prop))]
  unfold cov mean; field_simp; ring

/-- How fast the mean moves, on a stretch where `g'` is between `a` and `b`. -/
lemma mean_rate (h : Moves ψ f g g') {x z s a b α β γ δ : ℝ} (hxz : x < z) (h1 : ∀ y ∈ Ioo x z, g' s y ∈ Icc a b) (h2 : ∀ y ∈ Ioo x z, g s y ∈ Icc α β) (h3 : ∀ y ∈ Ioo x z, f s y ∈ Icc γ δ) :
    ∃ m, HasDerivAt (fun s => mean (Ioo x z) (fun y => exp (ψ s y)) (g s)) m s ∧ a - (β - α) * (δ - γ) / 4 ≤ m ∧ m ≤ b + (β - α) * (δ - γ) / 4 := by
  refine ⟨_, mean_moves h hxz s, ?_⟩
  have co : ∀ {K : ℝ → ℝ → ℝ}, (Continuous fun q : ℝ × ℝ => K q.1 q.2) → Continuous (K s) := fun c => c.comp (Continuous.prodMk_right s)
  have a1 := co h.cψ; have a2 := co h.cf; have a3 := co h.cg; have a4 := co h.cg'
  have int : ∀ {K : ℝ → ℝ}, Continuous K → IntegrableOn K (Ioo x z) := fun c => (c.continuousOn.integrableOn_compact isCompact_Icc).mono_set Ioo_subset_Icc_self
  have P : 0 < ∫ y in Ioo x z, exp (ψ s y) := by
    rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hxz.le]
    exact intervalIntegral.intervalIntegral_pos_of_pos ((continuous_exp.comp a1).intervalIntegrable _ _) (fun y => exp_pos _) hxz
  have between : mean (Ioo x z) (fun y => exp (ψ s y)) (g' s) ∈ Icc a b := by
    unfold mean
    constructor
    · rw [le_div_iff₀ P, ← integral_const_mul]
      exact setIntegral_mono_on (int (by fun_prop)) (int (by fun_prop)) measurableSet_Ioo fun y hy => by have := mul_le_mul_of_nonneg_left (h1 y hy).1 (exp_pos (ψ s y)).le; linarith
    · rw [div_le_iff₀ P, ← integral_const_mul]
      exact setIntegral_mono_on (int (by fun_prop)) (int (by fun_prop)) measurableSet_Ioo fun y hy => by have := mul_le_mul_of_nonneg_left (h1 y hy).2 (exp_pos (ψ s y)).le; linarith
  have mid : (x + z) / 2 ∈ Ioo x z := ⟨by linarith, by linarith⟩
  have q := abs_le.mp (covariance_quarter (fun y => (exp_pos _).le) P (int (by fun_prop)) measurableSet_Ioo (int (by fun_prop)) (int (by fun_prop)) (int (by fun_prop)) (int (by fun_prop)) (int (by fun_prop))
    ((h2 _ mid).1.trans (h2 _ mid).2) ((h3 _ mid).1.trans (h3 _ mid).2) h2 h3)
  constructor <;> linarith [between.1, between.2, q.1, q.2]

/-- **What the slope of a row can change by**: along a step the slope of a range in a shut window moves at most at the rate of the range of values of `g'` in the window and a quarter of the products of those of `g` and `f`, on the range and in the window. -/
theorem slope_moves (h : Moves ψ f g g') {p q l r : ℝ} (hpq : p < q) (hlp : l ≤ p) (hqr : q ≤ r) {s a b α β γ δ α' β' γ' δ' : ℝ} (h1 : ∀ y ∈ Ioo l r, g' s y ∈ Icc a b) (h2 : ∀ y ∈ Ioo p q, g s y ∈ Icc α β) (h3 : ∀ y ∈ Ioo p q, f s y ∈ Icc γ δ)
    (h4 : ∀ y ∈ Ioo l r, g s y ∈ Icc α' β') (h5 : ∀ y ∈ Ioo l r, f s y ∈ Icc γ' δ') :
    ∃ m, HasDerivAt (fun s => mean (Ioo p q) (fun y => exp (ψ s y)) (g s) - mean (Ioo l r) (fun y => exp (ψ s y)) (g s)) m s ∧ |m| ≤ (b - a) + (β - α) * (δ - γ) / 4 + (β' - α') * (δ' - γ') / 4 := by
  obtain ⟨m, d, k1, k2⟩ := mean_rate h hpq (fun y hy => h1 y ⟨hlp.trans_lt hy.1, hy.2.trans_le hqr⟩) h2 h3
  obtain ⟨m', d', k1', k2'⟩ := mean_rate h (hlp.trans_lt (hpq.trans_le hqr)) h1 h4 h5
  exact ⟨_, d.sub d', by rw [abs_le]; constructor <;> linarith⟩

/-- An exact failure at `y`: without the middle term. -/
theorem known_slope_moves (h : Moves ψ f g g') {y l r : ℝ} (hly : l < y) (hyr : y < r) {s a b α β γ δ : ℝ} (h1 : ∀ y ∈ Ioo l r, g' s y ∈ Icc a b) (h2 : ∀ y ∈ Ioo l r, g s y ∈ Icc α β) (h3 : ∀ y ∈ Ioo l r, f s y ∈ Icc γ δ) :
    ∃ m, HasDerivAt (fun s => g s y - mean (Ioo l r) (fun y => exp (ψ s y)) (g s)) m s ∧ |m| ≤ (b - a) + (β - α) * (δ - γ) / 4 := by
  obtain ⟨m', d', k1', k2'⟩ := mean_rate h (hly.trans hyr) h1 h2 h3
  have := h1 y ⟨hly, hyr⟩
  exact ⟨_, (h.two s y).sub d', by rw [abs_le]; constructor <;> linarith [this.1, this.2]⟩

/-! ## The normal's windows without an end -/

section normal
open TruncatedRegressions TruncatedTopProves TruncatedNormalTail

/-- `(1 + y²)² exp (-c y²)` is below a bell curve. -/
lemma square_dies {c : ℝ} (hc : 0 < c) (y : ℝ) : (1 + y ^ 2) ^ 2 * exp (-c * y ^ 2) ≤ (1 + 4 / c) ^ 2 * exp (-(c / 2) * y ^ 2) := by
  have a : 1 + y ^ 2 ≤ (1 + 4 / c) * exp (c * y ^ 2 / 4) := by
    have := add_one_le_exp (c * y ^ 2 / 4)
    calc 1 + y ^ 2 ≤ (1 + 4 / c) * (c * y ^ 2 / 4 + 1) := by
          have e : (1 + 4 / c) * (c * y ^ 2 / 4 + 1) = 1 + y ^ 2 + (c * y ^ 2 / 4 + 4 / c) := by field_simp; ring
          rw [e]; have : 0 ≤ c * y ^ 2 / 4 + 4 / c := by positivity
          linarith
      _ ≤ _ := by gcongr
  calc (1 + y ^ 2) ^ 2 * exp (-c * y ^ 2) ≤ ((1 + 4 / c) * exp (c * y ^ 2 / 4)) ^ 2 * exp (-c * y ^ 2) := by gcongr
    _ = (1 + 4 / c) ^ 2 * exp (-(c / 2) * y ^ 2) := by rw [mul_pow, ← exp_nat_mul, mul_assoc, ← exp_add]; congr 2; push_cast; ring

/-- The integral of a square at most, times the density, along a step. -/
lemma under_normal {Y : ℝ → ℝ} (cY : Continuous Y) (hY : ∀ y, |Y y| ≤ 1 + y ^ 2) {θ : ℝ × ℝ} (hk : 0 < θ.2) (d : ℝ × ℝ) {S : Set ℝ} :
    IntegrableOn (fun y => exp (expo θ y) * (Y y * expo d y)) S ∧ HasDerivAt (fun s : ℝ => ∫ y in S, exp (expo (θ + s • d) y) * Y y) (∫ y in S, exp (expo θ y) * (Y y * expo d y)) 0 := by
  set c := θ.2 / 8 with hc
  have c0 : 0 < c := by positivity
  set K := exp (2 * (|θ.1| + 1) ^ 2 / θ.2) with hK
  set M := |d.1| + |d.2| with hM
  have M0 : 0 ≤ M := by positivity
  have dy : ∀ y, |expo d y| ≤ M * (1 + y ^ 2) := fun y => by
    unfold expo; rw [abs_neg]
    refine (abs_add_le _ _).trans ?_
    rw [abs_div, abs_mul, abs_mul, abs_two, abs_of_nonneg (sq_nonneg y)]
    have : |y| ≤ 1 + y ^ 2 := by rw [← sq_abs]; nlinarith [sq_nonneg (|y| - 1), abs_nonneg y]
    have h1 := mul_le_mul_of_nonneg_left this (abs_nonneg d.1)
    have h2 : |d.2| * y ^ 2 / 2 ≤ |d.2| * (1 + y ^ 2) := by have := abs_nonneg d.2; nlinarith [sq_nonneg y, mul_nonneg this (sq_nonneg y)]
    rw [hM]; linarith
  -- a neighbourhood in which the density is below one bell curve
  have near : ∀ᶠ s : ℝ in 𝓝 0, θ + s • d ∈ Metric.ball θ (min 1 (θ.2 / 2)) := by
    have ct : Continuous fun s : ℝ => θ + s • d := by fun_prop
    have := ct.continuousAt (x := (0 : ℝ))
    refine this.eventually_mem ?_
    simpa using Metric.ball_mem_nhds θ (lt_min one_pos (by positivity : 0 < θ.2 / 2))
  have bell := (integrable_exp_neg_mul_sq (show 0 < c / 2 by positivity)).const_mul (K * M * (1 + 4 / c) ^ 2)
  have ce := fun θ => expo_continuous θ
  have bound : ∀ y, ∀ s ∈ {s : ℝ | θ + s • d ∈ Metric.ball θ (min 1 (θ.2 / 2))}, ‖exp (expo (θ + s • d) y) * (Y y * expo d y)‖ ≤ K * M * (1 + 4 / c) ^ 2 * exp (-(c / 2) * y ^ 2) := fun y s hs => by
    rw [norm_mul, norm_mul, Real.norm_of_nonneg (exp_pos _).le, Real.norm_eq_abs, Real.norm_eq_abs]
    have b1 := expo_bound hk (by simpa only [mem_ofPred_eq] using hs) y
    calc _ ≤ K * exp (-c * y ^ 2) * ((1 + y ^ 2) * (M * (1 + y ^ 2))) := mul_le_mul b1 (mul_le_mul (hY y) (dy y) (abs_nonneg _) (by positivity)) (by positivity) (by positivity)
      _ = K * M * ((1 + y ^ 2) ^ 2 * exp (-c * y ^ 2)) := by ring
      _ ≤ K * M * ((1 + 4 / c) ^ 2 * exp (-(c / 2) * y ^ 2)) := mul_le_mul_of_nonneg_left (square_dies c0 y) (by positivity)
      _ = _ := by ring
  have i0 : Integrable (fun y => exp (expo (θ + (0 : ℝ) • d) y) * Y y) (volume.restrict S) := by
    refine Integrable.mono' (((sq_gauss_integrable c0).const_mul K).integrableOn (s := S)) (((ce _).rexp.mul cY).aestronglyMeasurable) (Eventually.of_forall fun y => ?_)
    rw [zero_smul, add_zero, norm_mul, Real.norm_of_nonneg (exp_pos _).le, Real.norm_eq_abs]
    have b1 := expo_bound hk (Metric.mem_ball_self (lt_min one_pos (by positivity : 0 < θ.2 / 2))) y
    calc _ ≤ K * exp (-c * y ^ 2) * (1 + y ^ 2) := mul_le_mul b1 (hY y) (abs_nonneg _) (by positivity)
      _ = _ := by ring
  have := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict S) (F := fun (s : ℝ) y => exp (expo (θ + s • d) y) * Y y) (F' := fun (s : ℝ) y => exp (expo (θ + s • d) y) * (Y y * expo d y)) near
    (Eventually.of_forall fun s => ((ce _).rexp.mul cY).aestronglyMeasurable) i0 ((ce _).rexp.mul (cY.mul (ce d))).aestronglyMeasurable (Eventually.of_forall bound) (bell.integrableOn (s := S)) (Eventually.of_forall fun y s _ => by
      have e : (fun s : ℝ => exp (expo (θ + s • d) y) * Y y) = fun s : ℝ => exp (expo θ y + s * expo d y) * Y y := by funext s; rw [expo_line]
      rw [e, expo_line]
      have k : HasDerivAt (fun s : ℝ => expo θ y + s * expo d y) (expo d y) s := by simpa using ((hasDerivAt_id s).mul_const (expo d y)).const_add (expo θ y)
      exact (k.exp.mul_const (Y y)).congr_deriv (by ring))
  simp only [zero_smul, add_zero] at this
  exact ⟨this.1, this.2⟩

/-- **(4) for the normal law**, where a window or a range has no end: the slope in `h` or `k` moves by the covariance alone, as `ψ` is linear in both. -/
theorem normal_mean_moves {Y : ℝ → ℝ} (cY : Continuous Y) (hY : ∀ y, |Y y| ≤ 1 + y ^ 2) {θ : ℝ × ℝ} (hk : 0 < θ.2) (d : ℝ × ℝ) (l : ℝ) :
    HasDerivAt (fun s : ℝ => mean (Ioi l) (fun y => exp (expo (θ + s • d) y)) Y) (cov (Ioi l) (fun y => exp (expo θ y)) Y (expo d)) 0 := by
  have dN := (under_normal cY hY hk d (S := Ioi l)).2
  have dD := (under_normal (Y := fun _ => 1) continuous_const (fun y => by rw [abs_one]; nlinarith [sq_nonneg y]) hk d (S := Ioi l)).2
  have pos : 0 < ∫ y in Ioi l, exp (expo θ y) := by
    have := whole_there (EReal.coe_lt_top l) (there_of_pos (A := l) (B := ⊤) hk)
    unfold whole at this; rwa [ages_right] at this
  simp only [mul_one, one_mul] at dD
  refine (dN.div dD (by simpa using pos.ne')).congr_deriv ?_
  simp only [zero_smul, add_zero]
  unfold cov mean; field_simp

/-- **The covariances of the normal's tail have one sign**: that of `y` and `y² / 2`, for ages from 0 on. So the change of `E[g₁ | E] - E[g₁ | F]` is a difference of two of one sign, and the larger bounds it. -/
theorem normal_one_sign {θ : ℝ × ℝ} (hk : 0 < θ.2) {l : ℝ} (hl : 0 ≤ l) : 0 ≤ cov (Ioi l) (fun y => exp (expo θ y)) (fun y => y) (fun y => y ^ 2 / 2) := by
  have h1 := (under_normal (Y := fun _ => 1) continuous_const (fun y => by rw [abs_one]; nlinarith [sq_nonneg y]) hk (-1, 0) (S := Ioi l)).1
  have h2 := (under_normal (Y := fun _ => 1) continuous_const (fun y => by rw [abs_one]; nlinarith [sq_nonneg y]) hk (0, -1) (S := Ioi l)).1
  have h3 := (under_normal (Y := fun y => y) continuous_id (fun y => by rw [← sq_abs]; nlinarith [sq_nonneg (|y| - 1), abs_nonneg y]) hk (0, -1) (S := Ioi l)).1
  have pos : 0 < ∫ y in Ioi l, exp (expo θ y) := by
    have := whole_there (EReal.coe_lt_top l) (there_of_pos (A := l) (B := ⊤) hk)
    unfold whole at this; rwa [ages_right] at this
  have ip : IntegrableOn (fun y => exp (expo θ y)) (Ioi l) := by have : IntegrableOn _ (ages l ⊤) := there_of_pos (A := l) (B := ⊤) hk; rwa [ages_right] at this
  refine covariance_sign (fun y => (exp_pos _).le) pos ip measurableSet_Ioi (fun x _ y _ h => h) (fun x hx y _ h => ?_) (h1.congr (Eventually.of_forall fun y => ?_)) (h2.congr (Eventually.of_forall fun y => ?_)) (h3.congr (Eventually.of_forall fun y => ?_))
  · have : 0 ≤ x := hl.trans (le_of_lt hx); gcongr
  all_goals simp only [expo]; ring_nf

end normal

/-- The larger of two of one sign bounds their difference. -/
lemma one_sign {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) : |x - y| ≤ max x y := abs_le.mpr ⟨by linarith [le_max_right x y], by linarith [le_max_left x y]⟩

/-- A slope that is `m₀` at the centre and moves at most at the rate `C` along the step is at most `m₀ + C` at its end: below 0 all over the box where that is. -/
theorem slope_over_box {S S' : ℝ → ℝ} {C : ℝ} (h1 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt S (S' s) s) (h2 : ∀ s ∈ Icc (0 : ℝ) 1, |S' s| ≤ C) : S 1 ≤ S 0 + C := by
  have := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (fun s hs => (h1 s hs).hasDerivWithinAt) (fun s hs => h2 s hs) (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one)
  rw [sub_zero, norm_one, mul_one, Real.norm_eq_abs] at this
  linarith [le_abs_self (S 1 - S 0)]

end Surpyval.TruncatedBoxSlope

#print axioms Surpyval.TruncatedBoxSlope.covariance_spreads
#print axioms Surpyval.TruncatedBoxSlope.covariance_quarter
#print axioms Surpyval.TruncatedBoxSlope.covariance_sign
#print axioms Surpyval.TruncatedBoxSlope.mean_moves
#print axioms Surpyval.TruncatedBoxSlope.slope_moves
#print axioms Surpyval.TruncatedBoxSlope.known_slope_moves
#print axioms Surpyval.TruncatedBoxSlope.normal_mean_moves
#print axioms Surpyval.TruncatedBoxSlope.normal_one_sign
#print axioms Surpyval.TruncatedBoxSlope.slope_over_box
