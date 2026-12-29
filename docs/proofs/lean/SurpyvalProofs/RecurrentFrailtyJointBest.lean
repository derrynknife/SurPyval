import SurpyvalProofs.RecurrentFrailtyJointLimit
import SurpyvalProofs.RecurrentFrailtySkew

/-!
# The joint frailty: counts that spread more than Poisson counts

Theorem 24 of `recurrent_frailty.rst`, with what is said below it on the partial sums of the counts, which is
what the package asks for.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyGumbel Surpyval.RecurrentFrailtyMix Surpyval.RecurrentFrailtyJoint
open Surpyval.RecurrentFrailtyJointLimit Surpyval.RecurrentFrailtySkew

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyJointBest

/-! ## Next to the limit `B` -/

lemma exp_cubic_le (v : ℝ) : exp v ≤ 1 + v + v ^ 2 / 2 + |v| ^ 3 * exp |v| := by
  have h := Complex.norm_exp_sub_sum_le_norm_mul_exp (v : ℂ) 3
  have e : Complex.exp (v : ℂ) - ∑ m ∈ Finset.range 3, (v : ℂ) ^ m / (m.factorial : ℂ) =
      ((exp v - (1 + v + v ^ 2 / 2) : ℝ) : ℂ) := by
    simp [Finset.sum_range_succ, Nat.factorial]
  rw [e, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs] at h
  linarith [le_abs_self (exp v - (1 + v + v ^ 2 / 2))]

/-- The change of a unit's density from the point where its frailty is known, from below. -/
lemma ratio_ge (l μ σ : ℝ) (hμ : 0 ≤ μ) : ∃ K, 0 ≤ K ∧ ∀ u : ℝ,
    1 + l * u + (l ^ 2 - 1 - μ * σ ^ 2) * u ^ 2 / 2 - K * |u| ^ 3 ≤
      exp (l * u - u ^ 2 / 2 - μ * (exp (σ * u) - 1 - σ * u)) := by
  obtain ⟨β, hβ⟩ : ∃ β, β = 1 + μ * σ ^ 2 := ⟨_, rfl⟩
  obtain ⟨c, hc⟩ : ∃ c, c = μ * (|σ| ^ 3 * exp |σ|) := ⟨_, rfl⟩
  obtain ⟨W, hW⟩ : ∃ W, W = |l| + β / 2 + c := ⟨_, rfl⟩
  have hβ0 : 0 ≤ β := by rw [hβ]; positivity
  have hc0 : 0 ≤ c := by rw [hc]; positivity
  have hW0 : 0 ≤ W := by rw [hW]; positivity
  refine ⟨(c + |l| * (β / 2 + c) + W ^ 3 / 6) + (1 + |l| + |l ^ 2 - β| / 2), by positivity, fun u => ?_⟩
  have e0 : l ^ 2 - 1 - μ * σ ^ 2 = l ^ 2 - β := by rw [hβ]; ring
  rw [e0]
  obtain ⟨s, hs⟩ : ∃ s, s = |u| := ⟨_, rfl⟩
  have hs0 : 0 ≤ s := hs ▸ abs_nonneg u
  have hu2 : u ^ 2 = s ^ 2 := by rw [hs, sq_abs]
  have hlu : |l * u| = |l| * s := by rw [abs_mul, hs]
  rw [← hs]
  rcases le_total s 1 with h1 | h1
  · -- a small change
    have k1 : μ * (exp (σ * u) - 1 - σ * u) ≤ μ * σ ^ 2 * s ^ 2 / 2 + c * s ^ 3 := by
      have h2 := exp_cubic_le (σ * u)
      have h3 : |σ * u| ^ 3 * exp |σ * u| ≤ |σ| ^ 3 * exp |σ| * s ^ 3 := by
        rw [abs_mul, ← hs, mul_pow]
        have : exp (|σ| * s) ≤ exp |σ| := exp_le_exp.2 (mul_le_of_le_one_right (abs_nonneg σ) h1)
        calc _ ≤ |σ| ^ 3 * s ^ 3 * exp |σ| := by gcongr
          _ = _ := by ring
      have h4 : exp (σ * u) - 1 - σ * u ≤ σ ^ 2 * s ^ 2 / 2 + |σ| ^ 3 * exp |σ| * s ^ 3 := by
        rw [mul_pow, hu2] at h2; linarith
      calc _ ≤ μ * (σ ^ 2 * s ^ 2 / 2 + |σ| ^ 3 * exp |σ| * s ^ 3) := by gcongr
        _ = _ := by rw [hc]; ring
    obtain ⟨X, hX⟩ : ∃ X, X = β * s ^ 2 / 2 + c * s ^ 3 := ⟨_, rfl⟩
    obtain ⟨w, hw⟩ : ∃ w, w = l * u - X := ⟨_, rfl⟩
    have hX0 : 0 ≤ X := by rw [hX]; positivity
    have hs3 : s ^ 3 ≤ s ^ 2 := pow_le_pow_of_le_one hs0 h1 (by norm_num)
    have hs21 : s ^ 2 ≤ s := by nlinarith
    have hX1 : X ≤ (β / 2 + c) * s ^ 2 := by
      rw [hX]; have := mul_le_mul_of_nonneg_left hs3 hc0; linarith
    have k2 : exp w ≤ exp (l * u - u ^ 2 / 2 - μ * (exp (σ * u) - 1 - σ * u)) := by
      refine exp_le_exp.2 ?_
      have : X = s ^ 2 / 2 + (μ * σ ^ 2 * s ^ 2 / 2 + c * s ^ 3) := by rw [hX, hβ]; ring
      rw [hu2, hw, this]; linarith
    have k3 := cubic_le_exp w
    have hlu1 := abs_le.1 (le_of_eq hlu)
    have k4 : l ^ 2 * s ^ 2 - 2 * (|l| * (β / 2 + c)) * s ^ 3 ≤ w ^ 2 := by
      have h5 : (l * u) * X ≤ |l| * s * ((β / 2 + c) * s ^ 2) :=
        (mul_le_mul_of_nonneg_right hlu1.2 hX0).trans (mul_le_mul_of_nonneg_left hX1 (by positivity))
      have h6 : w ^ 2 = l ^ 2 * s ^ 2 - 2 * ((l * u) * X) + X ^ 2 := by rw [hw, ← hu2]; ring
      have h7 : 0 ≤ X ^ 2 := sq_nonneg X
      have h8 : |l| * s * ((β / 2 + c) * s ^ 2) = |l| * (β / 2 + c) * s ^ 3 := by ring
      linarith
    have k5 : -(W ^ 3 * s ^ 3) ≤ w ^ 3 := by
      have h5 : -(W * s) ≤ w := by
        have h6 : (β / 2 + c) * s ^ 2 ≤ (β / 2 + c) * s := by gcongr
        have h7 : W * s = |l| * s + (β / 2 + c) * s := by rw [hW]; ring
        rw [hw]; linarith [hlu1.1]
      have h6 : (-(W * s)) ^ 3 ≤ w ^ 3 := (Odd.strictMono_pow (by decide : Odd 3)).monotone h5
      calc _ = (-(W * s)) ^ 3 := by ring
        _ ≤ _ := h6
    have hp : 0 ≤ (1 + |l| + |l ^ 2 - β| / 2) * s ^ 3 := by positivity
    refine le_trans ?_ (k3.trans k2)
    rw [hu2]
    have e1 : w = l * u - β * s ^ 2 / 2 - c * s ^ 3 := by rw [hw, hX]; ring
    linarith
  · -- a large one, for which the bound is below 0
    refine le_trans ?_ (exp_pos _).le
    have h2 : s ≤ s ^ 3 := by nlinarith [mul_nonneg hs0 (show 0 ≤ s - 1 by linarith), sq_nonneg s]
    have h3 : s ^ 2 ≤ s ^ 3 := by nlinarith [sq_nonneg s]
    have h4 : (1 : ℝ) ≤ s ^ 3 := h1.trans h2
    have h5 : l * u ≤ |l| * s ^ 3 := ((le_abs_self _).trans hlu.le).trans (by gcongr)
    have h6 : (l ^ 2 - β) * s ^ 2 ≤ |l ^ 2 - β| * s ^ 3 :=
      (mul_le_mul_of_nonneg_right (le_abs_self _) (sq_nonneg s)).trans (by gcongr)
    have h7 : 0 ≤ (c + |l| * (β / 2 + c) + W ^ 3 / 6) * s ^ 3 := by positivity
    rw [hu2]; linarith

lemma central_two : 0 < central 2 := by
  refine (integral_pos_iff_support_of_nonneg (fun x => mul_nonneg (gum_pos x).le (sq_nonneg _))
    (moment_integrable centre 2)).2 ?_
  refine lt_of_lt_of_le (b := volume (Ioi centre)) (by simp) (measure_mono fun x hx => ?_)
  have : 0 < x - centre := sub_pos.2 hx
  exact (mul_pos (gum_pos x) (by positivity)).ne'

variable {γ F : Type*} [Fintype γ] [Fintype F] [DecidableEq γ] (D : Joint γ F)

/-- A unit's part next to `q = 0`, with the mean of the terminal law kept. -/
lemma unit_near (a b σ c : ℝ) {ρ : ℝ} (hρ : 0 < ρ) (g : γ) : ∃ K, 0 ≤ K ∧ ∀ r, 0 ≤ r →
    body D a b σ g ((c - D.y g) / ρ) / ρ * (1 + r ^ 2 * (((-((c - D.y g) / ρ) +
      σ * (D.num g - exp (D.logA a b g + σ * ((c - D.y g) / ρ)))) ^ 2 - 1 -
        exp (D.logA a b g + σ * ((c - D.y g) / ρ)) * σ ^ 2) * central 2 / 2 - r * K)) ≤
      mix (body D a b σ g) (r * ρ) ρ (D.y g - (c - r * ρ * centre)) := by
  obtain ⟨z₀, hz⟩ : ∃ z₀, z₀ = (c - D.y g) / ρ := ⟨_, rfl⟩
  obtain ⟨μ, hμ⟩ : ∃ μ, μ = exp (D.logA a b g + σ * z₀) := ⟨_, rfl⟩
  obtain ⟨l, hl⟩ : ∃ l, l = -z₀ + σ * (D.num g - μ) := ⟨_, rfl⟩
  rw [← hz, ← hμ, ← hl]
  obtain ⟨K, hK, hr⟩ := ratio_ge l μ σ (by rw [hμ]; exact (exp_pos _).le)
  have i := moment_integrable centre
  have i3 : Integrable fun x => gum x * |x - centre| ^ 3 := (i 3).abs.congr (ae_of_all _ fun x => by
    show |gum x * (x - centre) ^ 3| = _
    rw [abs_mul, abs_of_pos (gum_pos x), abs_pow])
  have hM : 0 ≤ ∫ x, gum x * |x - centre| ^ 3 := integral_nonneg fun x => mul_nonneg (gum_pos x).le (by positivity)
  refine ⟨K * ∫ x, gum x * |x - centre| ^ 3, by positivity, fun r hr0 => ?_⟩
  have hb0 : 0 < body D a b σ g z₀ := body_pos D a b σ g z₀
  have e1 : ∀ u, body D a b σ g (z₀ + u) =
      body D a b σ g z₀ * exp (l * u - u ^ 2 / 2 - μ * (exp (σ * u) - 1 - σ * u)) := fun u => by
    have h1 : exp (D.logA a b g + σ * (z₀ + u)) = μ * exp (σ * u) := by rw [hμ, ← exp_add]; ring_nf
    unfold body Joint.own nor
    rw [h1, ← hμ, mul_assoc, mul_assoc, mul_assoc, ← exp_add, ← exp_add, ← exp_add, hl]
    congr 2; ring
  rw [mix_right hρ.ne', abs_of_pos hρ]
  have e2 : ∀ x, (r * ρ * x - (D.y g - (c - r * ρ * centre))) / ρ = z₀ + r * (x - centre) := fun x => by
    rw [hz]; field_simp; ring
  simp only [e2, e1]
  set κ := l ^ 2 - 1 - μ * σ ^ 2 with hκ
  have j1 : Integrable fun x => gum x * (x - centre) ^ 0 + l * r * (gum x * (x - centre) ^ 1) :=
    (i 0).add ((i 1).const_mul _)
  have j2 : Integrable fun x => gum x * (x - centre) ^ 0 + l * r * (gum x * (x - centre) ^ 1) +
    κ * r ^ 2 / 2 * (gum x * (x - centre) ^ 2) := j1.add ((i 2).const_mul _)
  have j3 : Integrable fun x => gum x * (x - centre) ^ 0 + l * r * (gum x * (x - centre) ^ 1) +
    κ * r ^ 2 / 2 * (gum x * (x - centre) ^ 2) - K * r ^ 3 * (gum x * |x - centre| ^ 3) := j2.sub (i3.const_mul _)
  have hsum : ∫ x, (gum x * (x - centre) ^ 0 + l * r * (gum x * (x - centre) ^ 1) +
      κ * r ^ 2 / 2 * (gum x * (x - centre) ^ 2) - K * r ^ 3 * (gum x * |x - centre| ^ 3)) =
      1 + r ^ 2 * (κ * central 2 / 2 - r * (K * ∫ x, gum x * |x - centre| ^ 3)) := by
    rw [integral_sub j2 (i3.const_mul _), integral_add j1 ((i 2).const_mul _), integral_add (i 0) ((i 1).const_mul _)]
    simp only [integral_const_mul]
    show central 0 + l * r * central 1 + _ * central 2 - _ = _
    rw [central_zero, central_one]; ring
  rw [← hsum]
  have i4 : Integrable fun x => gum x * (body D a b σ g z₀ * exp (l * (r * (x - centre)) - (r * (x - centre)) ^ 2 / 2 -
      μ * (exp (σ * (r * (x - centre))) - 1 - σ * (r * (x - centre))))) := by
    have := right_integrable (q := r * ρ) (ρ := ρ) (t := D.y g - (c - r * ρ * centre)) (body_continuous D a b σ g)
      (fun z => (body_pos D a b σ g z).le) (body_bound D a b σ g)
    simpa only [e2, e1] using this
  have key : body D a b σ g z₀ * ∫ x, (gum x * (x - centre) ^ 0 + l * r * (gum x * (x - centre) ^ 1) +
      κ * r ^ 2 / 2 * (gum x * (x - centre) ^ 2) - K * r ^ 3 * (gum x * |x - centre| ^ 3)) ≤
      ∫ x, gum x * (body D a b σ g z₀ * exp (l * (r * (x - centre)) - (r * (x - centre)) ^ 2 / 2 -
        μ * (exp (σ * (r * (x - centre))) - 1 - σ * (r * (x - centre))))) := by
    rw [← integral_const_mul]
    refine integral_mono (j3.const_mul _) i4 fun x => ?_
    have h1 := hr (r * (x - centre))
    rw [abs_mul, abs_of_nonneg hr0] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (mul_pos hb0 (gum_pos x)).le
    refine le_trans (le_of_eq ?_) (h2.trans (le_of_eq ?_)) <;> ring
  calc _ = 1 / ρ * (body D a b σ g z₀ * ∫ x, (gum x * (x - centre) ^ 0 + l * r * (gum x * (x - centre) ^ 1) +
      κ * r ^ 2 / 2 * (gum x * (x - centre) ^ 2) - K * r ^ 3 * (gum x * |x - centre| ^ 3))) := by ring
    _ ≤ _ := by gcongr

/-- Where a sum of this form is highest at 0 its slope there is 0. -/
lemma score {s n μ w : γ → ℝ} (h : ∀ t, ∑ g, (s g + t * (n g * w g) - μ g * exp (t * w g)) ≤ ∑ g, (s g - μ g)) :
    ∑ g, w g * (n g - μ g) = 0 := by
  have hd : HasDerivAt (fun t => ∑ g, (s g + t * (n g * w g) - μ g * exp (t * w g)))
      (∑ g, (1 * (n g * w g) - μ g * (exp (0 * w g) * (1 * w g)))) 0 := by
    refine HasDerivAt.fun_sum fun g _ => ?_
    exact (((hasDerivAt_id (0 : ℝ)).mul_const (n g * w g)).const_add (s g)).sub
      ((((hasDerivAt_id (0 : ℝ)).mul_const (w g)).exp).const_mul (μ g))
  have hm : IsLocalMax (fun t => ∑ g, (s g + t * (n g * w g) - μ g * exp (t * w g))) 0 :=
    Filter.Eventually.of_forall fun t => by
      have := h t
      simpa using this
  have := hm.hasDerivAt_eq_zero hd
  rw [← this]
  exact Finset.sum_congr rfl fun g _ => by simp; ring

/-- `(a₁, b₁, τ)` is the best fit of the recurrent events with the covariate `y g`. -/
def BestWithEnd (a₁ b₁ τ : ℝ) : Prop := 0 < b₁ ∧ ∀ a b t, 0 < b →
  D.withEnd.logLik (a, b, fun _ => t) (Measure.dirac 1) ≤ D.withEnd.logLik (a₁, b₁, fun _ => τ) (Measure.dirac 1)

/-- Their expected counts, `μ_g` of the page. -/
noncomputable def expected (a b τ : ℝ) (g : γ) : ℝ := exp (D.logA a b g + D.y g * τ)

lemma withEnd_value (a τ : ℝ) {b : ℝ} (hb : 0 < b) : D.withEnd.logLik (a, b, fun _ => τ) (Measure.dirac 1) =
    ∑ g, (D.start a b g + D.num g * (D.y g * τ) - expected D a b τ g) := by
  rw [Joint.withEnd, alone_value D _ _ hb]
  simp [dotProduct, expected]

lemma start_shift (a b t : ℝ) (g : γ) : D.start (a + t) b g = D.start a b g + D.num g * t := by
  simp only [Joint.start, Joint.num, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]; ring

lemma scores {a₁ b₁ τ : ℝ} (h : BestWithEnd D a₁ b₁ τ) :
    ∑ g, (D.num g - expected D a₁ b₁ τ g) = 0 ∧ ∑ g, D.y g * (D.num g - expected D a₁ b₁ τ g) = 0 := by
  obtain ⟨hb, hbest⟩ := h
  constructor
  · have := score (s := fun g => D.start a₁ b₁ g + D.num g * (D.y g * τ)) (n := fun g => (D.num g : ℝ))
      (μ := expected D a₁ b₁ τ) (w := fun _ => 1) fun t => by
        have h1 := hbest (a₁ + t) b₁ τ hb
        rw [withEnd_value D _ _ hb, withEnd_value D _ _ hb] at h1
        refine le_trans (le_of_eq (Finset.sum_congr rfl fun g _ => ?_)) h1
        have e : expected D (a₁ + t) b₁ τ g = expected D a₁ b₁ τ g * exp (t * 1) := by
          unfold expected Joint.logA; rw [← exp_add]; ring_nf
        rw [e, start_shift]; ring
    simpa using this
  · exact score (s := fun g => D.start a₁ b₁ g + D.num g * (D.y g * τ)) (n := fun g => (D.num g : ℝ))
      (μ := expected D a₁ b₁ τ) (w := D.y) fun t => by
        have h1 := hbest a₁ b₁ (τ + t) hb
        rw [withEnd_value D _ _ hb, withEnd_value D _ _ hb] at h1
        refine le_trans (le_of_eq (Finset.sum_congr rfl fun g _ => ?_)) h1
        have e : expected D a₁ b₁ (τ + t) g = expected D a₁ b₁ τ g * exp (t * D.y g) := by
          unfold expected; rw [← exp_add]; ring_nf
        rw [e]; ring

/-- The limit `B` of the page, as it is reached: `P₁ + N`. -/
noncomputable def limitB (a₁ b₁ τ : ℝ) : ℝ :=
  D.withEnd.logLik (a₁, b₁, fun _ => τ) (Measure.dirac 1) + normalEnds D (mean D.y) (dev D.y)

lemma limitB_highest [Nonempty γ] (hy : ∃ g g', D.y g ≠ D.y g') {a₁ b₁ τ : ℝ} (h : BestWithEnd D a₁ b₁ τ)
    {a b t c ρ : ℝ} (hb : 0 < b) (hρ : 0 < ρ) :
    D.withEnd.logLik (a, b, fun _ => t) (Measure.dirac 1) + normalEnds D c ρ ≤ limitB D a₁ b₁ τ := by
  refine add_le_add (h.2 a b t hb) ?_
  have := normal_best hy (-c) hρ
  simpa [normalEnds, sub_eq_add_neg] using this

/-- **Theorem 24, next to `B`,** of recurrent_frailty.rst. Let `μ_g` be the expected counts of the best fit of
the recurrent events with the covariate `y g`, whose coefficient `τ` is not 0. If
`∑ (n_g - μ_g) ^ 2 > ∑ μ_g`, some point of the model is above `B`. -/
theorem recurrent_joint_above (hy : ∃ g g', D.y g ≠ D.y g') {a₁ b₁ τ : ℝ} (h : BestWithEnd D a₁ b₁ τ) (hτ : τ ≠ 0)
    (hs : ∑ g, expected D a₁ b₁ τ g < ∑ g, (D.num g - expected D a₁ b₁ τ g) ^ 2) :
    ∃ a b θ α k c, 0 < b ∧ 0 ≤ θ ∧ 0 < k ∧ limitB D a₁ b₁ τ < D.lik a b θ α k c := by
  suffices h0 : ∃ p ∈ Wide, limitB D a₁ b₁ τ < value D p by
    obtain ⟨p, hp, hlt⟩ := h0
    obtain ⟨a, b, θ, α, k, c, j1, j2, j3, j4⟩ := value_near D hp (sub_pos.2 hlt)
    exact ⟨a, b, θ, α, k, c, j1, j2, j3, by linarith⟩
  have : Nonempty γ := ⟨hy.choose⟩
  obtain ⟨hs0, hS⟩ := dev_pos hy
  obtain ⟨s1, s2⟩ := scores D h
  have hb := h.1
  obtain ⟨ρ, hρe⟩ : ∃ ρ, ρ = dev D.y := ⟨_, rfl⟩
  obtain ⟨c, hce⟩ : ∃ c, c = mean D.y := ⟨_, rfl⟩
  have hρ : 0 < ρ := hρe ▸ hs0
  rw [← hρe, ← hce] at hS
  obtain ⟨σ, hσ⟩ : ∃ σ, σ = -(τ * ρ) := ⟨_, rfl⟩
  obtain ⟨a, ha⟩ : ∃ a, a = a₁ + τ * c := ⟨_, rfl⟩
  have hσ0 : σ ≠ 0 := by rw [hσ]; exact neg_ne_zero.2 (mul_ne_zero hτ hρ.ne')
  have hB : limitB D a₁ b₁ τ = D.ext a b₁ σ ρ 0 c := by
    rw [ext_at_end D _ _ _ hb hρ.ne', limitB, abs_of_pos hρ, ← hρe, ← hce]
    congr 4
    · rw [ha, hσ]; field_simp; ring
    · rw [hσ]; ext; field_simp
  set z : γ → ℝ := fun g => (c - D.y g) / ρ with hz
  have hμ : ∀ g, exp (D.logA a b₁ g + σ * ((c - D.y g) / ρ)) = expected D a₁ b₁ τ g := fun g => by
    unfold expected Joint.logA; congr 1; rw [ha, hσ]; field_simp; ring
  choose K hK hnear using fun g => unit_near D a b₁ σ c hρ g
  simp only [hμ] at hnear
  set μ := expected D a₁ b₁ τ with hμd
  set κ : γ → ℝ := fun g => (-(z g) + σ * (D.num g - μ g)) ^ 2 - 1 - μ g * σ ^ 2 with hκ
  have hκs : 0 < ∑ g, κ g := by
    have z2 : ∑ g, z g ^ 2 = Fintype.card γ := by
      have e : ∀ g, z g ^ 2 = (D.y g - c) ^ 2 / ρ ^ 2 := fun g => by simp only [hz]; rw [div_pow]; ring
      simp only [e, ← Finset.sum_div, hS]; field_simp
    have z1 : ∑ g, z g * (D.num g - μ g) = 0 := by
      have e : ∀ g, z g * (D.num g - μ g) = c / ρ * (D.num g - μ g) - 1 / ρ * (D.y g * (D.num g - μ g)) := fun g => by
        simp only [hz]; ring
      simp only [e, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [← Finset.sum_sub_distrib, s1, s2]; ring
    have e : ∀ g, κ g = z g ^ 2 - 2 * σ * (z g * (D.num g - μ g)) + σ ^ 2 * (D.num g - μ g) ^ 2 - 1 - σ ^ 2 * μ g :=
      fun g => by simp only [hκ]; ring
    simp only [e, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, z1, z2, Finset.sum_const,
      Finset.card_univ, nsmul_eq_mul]
    have : 0 < σ ^ 2 * (∑ g, (D.num g - μ g) ^ 2 - ∑ g, μ g) := mul_pos (by positivity) (sub_pos.2 hs)
    linarith
  set w : ℝ → γ → ℝ := fun r g => r ^ 2 * (κ g * central 2 / 2 - r * K g) with hw
  set W : ℝ → ℝ := fun r => ∑ g, ((κ g * central 2 / 2 - r * K g) - 2 * r ^ 2 * (κ g * central 2 / 2 - r * K g) ^ 2) with hW
  have hWc : Continuous W := by simp only [hW]; fun_prop
  have hW0 : 0 < W 0 := by
    have : W 0 = (∑ g, κ g) * central 2 / 2 := by
      simp only [hW, zero_mul, sub_zero]; simp [Finset.sum_mul, Finset.sum_div]
    rw [this]; have := central_two; positivity
  have ev1 : ∀ᶠ r in 𝓝[>] (0 : ℝ), 0 < W r := ((hWc.tendsto 0).eventually (lt_mem_nhds hW0)).filter_mono nhdsWithin_le_nhds
  have ev2 : ∀ᶠ r in 𝓝[>] (0 : ℝ), ∀ g, -(1 / 2) ≤ w r g := eventually_all.2 fun g => by
    have hc : Continuous fun r => w r g := by simp only [hw]; fun_prop
    have h0 : w 0 g = 0 := by simp [hw]
    exact ((hc.tendsto 0).eventually (le_mem_nhds (by rw [h0]; norm_num))).filter_mono nhdsWithin_le_nhds
  obtain ⟨r, ⟨hr1, hr2⟩, hr0⟩ := ((ev1.and ev2).and self_mem_nhdsWithin).exists
  have hr0 : 0 < r := hr0
  refine ⟨(a, b₁, σ, ρ, r * ρ, c - r * ρ * centre), ⟨hb, (mul_pos hr0 hρ).le, Or.inr hρ.ne'⟩, ?_⟩
  rw [hB]
  show D.ext a b₁ σ ρ 0 c < D.ext a b₁ σ ρ (r * ρ) (c - r * ρ * centre)
  rw [ext_eq, ext_eq]
  have e0 : ∀ g, mix (body D a b₁ σ g) 0 ρ (D.y g - c) = body D a b₁ σ g (z g) / ρ := fun g => by
    rw [mix_right hρ.ne', abs_of_pos hρ]
    simp only [zero_mul, zero_sub, neg_sub]
    rw [integral_mul_const, gum_mass]; ring
  have k3 : ∀ g, log (mix (body D a b₁ σ g) 0 ρ (D.y g - c)) + (w r g - 2 * w r g ^ 2) ≤
      log (mix (body D a b₁ σ g) (r * ρ) ρ (D.y g - (c - r * ρ * centre))) := fun g => by
    have a2 : 0 < 1 + w r g := by have := hr2 g; linarith
    have p : 0 < body D a b₁ σ g (z g) / ρ := div_pos (body_pos D _ _ _ g _) hρ
    have a4 := log_le_log (mul_pos p a2) (hnear g r hr0.le)
    rw [log_mul p.ne' a2.ne'] at a4
    rw [e0]
    linarith [log_quadratic (hr2 g)]
  have k4 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => k3 g
  have eW : ∑ g, (w r g - 2 * w r g ^ 2) = r ^ 2 * W r := by
    simp only [hW, Finset.mul_sum]
    exact Finset.sum_congr rfl fun g _ => by simp only [hw]; ring
  rw [Finset.sum_add_distrib, eW] at k4
  have : 0 < r ^ 2 * W r := by positivity
  linarith

end Surpyval.RecurrentFrailtyJointBest

#print axioms Surpyval.RecurrentFrailtyJointBest.recurrent_joint_above
