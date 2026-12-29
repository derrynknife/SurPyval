import SurpyvalProofs.FrailtyTaylorNumbers
import SurpyvalProofs.FrailtyEnds

/-!
# No variance next to 0 is better, units inspected

"How it is used" and "The numbers at `θ₁` serve for every smaller variance", after Theorem 19a of
`docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyInspected Surpyval.FrailtyTaylor Surpyval.FrailtyEnds

namespace Surpyval.FrailtyTaylorUsed

/-! ## The numbers at `θ₁` serve for every smaller variance -/

/-- `exp (-c / θ) / θ` rises as long as `θ ≤ c`. -/
lemma chance_rises {c θ θ₁ : ℝ} (hθ : 0 < θ) (h₁ : θ ≤ θ₁) (hc : θ₁ ≤ c) :
    exp (-(c / θ)) / θ ≤ exp (-(c / θ₁)) / θ₁ := by
  have t1 : 0 < θ₁ := hθ.trans_le h₁
  rw [div_le_div_iff₀ hθ t1]
  have h2 : θ₁ / θ ≤ exp (c / θ - c / θ₁) := by
    refine le_trans ?_ (add_one_le_exp _)
    have e : c / θ - c / θ₁ + 1 - θ₁ / θ = (c - θ₁) * (θ₁ - θ) / (θ * θ₁) := by field_simp; ring
    have : 0 ≤ (c - θ₁) * (θ₁ - θ) / (θ * θ₁) :=
      div_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
    linarith
  rw [div_le_iff₀ hθ] at h2
  calc exp (-(c / θ)) * θ₁ ≤ exp (-(c / θ)) * (exp (c / θ - c / θ₁) * θ) := by gcongr
    _ = _ := by rw [← mul_assoc, ← exp_add]; ring_nf

lemma chance_mono {c θ θ₁ : ℝ} (hθ : 0 < θ) (h₁ : θ ≤ θ₁) (hc : 0 ≤ c) : exp (-(c / θ)) ≤ exp (-(c / θ₁)) := by
  gcongr

/-- What Theorem 19a leaves beside the terms of the second and the third order, for the gamma: `M` bounds the
fourth derivative, `B` the likelihood and `S` the numbers beside the root. -/
noncomputable def gammaRest (r M B S θ : ℝ) : ℝ := (3 * θ ^ 2 + 6 * θ ^ 3) / 24 * M +
  2 * exp (-(r ^ 2 / (2 * θ * (1 + r)))) * B + √(θ ^ 4 * (105 + 2380 * θ + 7308 * θ ^ 2 + 5040 * θ ^ 3) *
    (2 * exp (-(r ^ 2 / (2 * θ * (1 + r)))))) * S

/-- The same for the lognormal. -/
noncomputable def lognormalRest (r M B S θ : ℝ) : ℝ := 3 * θ ^ 2 / 24 * M +
  2 * exp (-(r ^ 2 / (2 * θ))) * B + √(105 * θ ^ 4 * (2 * exp (-(r ^ 2 / (2 * θ))))) * S

lemma root_share {a P θ : ℝ} (hθ : 0 < θ) : √(θ ^ 4 * a * P) = θ * √(θ ^ 2 * a * P) := by
  rw [show θ ^ 4 * a * P = θ ^ 2 * (θ ^ 2 * a * P) by ring, sqrt_mul (by positivity), sqrt_sq hθ.le]

/-- **The numbers at `θ₁` serve for every smaller variance**, the gamma: with `r` held and
`θ₁ ≤ r² / (2 (1 + r))`, the rest as a share of the variance is highest at `θ₁`. -/
theorem gammaRest_rises {r M B S θ θ₁ : ℝ} (hr : 0 < r) (hM : 0 ≤ M) (hB : 0 ≤ B) (hS : 0 ≤ S) (hθ : 0 < θ)
    (h₁ : θ ≤ θ₁) (hc : θ₁ ≤ r ^ 2 / (2 * (1 + r))) :
    gammaRest r M B S θ ≤ θ * (gammaRest r M B S θ₁ / θ₁) := by
  have t1 : 0 < θ₁ := hθ.trans_le h₁
  have e (θ : ℝ) (hθ : 0 < θ) : r ^ 2 / (2 * θ * (1 + r)) = r ^ 2 / (2 * (1 + r)) / θ := by field_simp
  have c0 : 0 ≤ r ^ 2 / (2 * (1 + r)) := by positivity
  have k1 := chance_rises hθ h₁ hc
  have k2 := chance_mono hθ h₁ c0
  unfold gammaRest
  rw [e θ hθ, e θ₁ t1, root_share hθ, root_share t1]
  set P := exp (-(r ^ 2 / (2 * (1 + r)) / θ))
  set P₁ := exp (-(r ^ 2 / (2 * (1 + r)) / θ₁))
  have a1 : (3 * θ ^ 2 + 6 * θ ^ 3) / 24 * M ≤ θ * ((3 * θ₁ + 6 * θ₁ ^ 2) / 24 * M) := by
    calc _ = θ * ((3 * θ + 6 * θ ^ 2) / 24 * M) := by ring
      _ ≤ _ := by gcongr
  have a2 : 2 * P * B ≤ θ * (2 * (P₁ / θ₁) * B) := by
    calc 2 * P * B = θ * (2 * (P / θ) * B) := by field_simp
      _ ≤ _ := by gcongr
  have a3 : √(θ ^ 2 * (105 + 2380 * θ + 7308 * θ ^ 2 + 5040 * θ ^ 3) * (2 * P)) ≤
      √(θ₁ ^ 2 * (105 + 2380 * θ₁ + 7308 * θ₁ ^ 2 + 5040 * θ₁ ^ 3) * (2 * P₁)) := by gcongr
  calc _ ≤ θ * ((3 * θ₁ + 6 * θ₁ ^ 2) / 24 * M) + θ * (2 * (P₁ / θ₁) * B) +
        θ * √(θ₁ ^ 2 * (105 + 2380 * θ₁ + 7308 * θ₁ ^ 2 + 5040 * θ₁ ^ 3) * (2 * P₁)) * S := by gcongr
    _ = _ := by field_simp; try ring

/-- The same for the lognormal, with `θ₁ ≤ r² / 2`. -/
theorem lognormalRest_rises {r M B S θ θ₁ : ℝ} (hM : 0 ≤ M) (hB : 0 ≤ B) (hS : 0 ≤ S) (hθ : 0 < θ)
    (h₁ : θ ≤ θ₁) (hc : θ₁ ≤ r ^ 2 / 2) :
    lognormalRest r M B S θ ≤ θ * (lognormalRest r M B S θ₁ / θ₁) := by
  have t1 : 0 < θ₁ := hθ.trans_le h₁
  have e (θ : ℝ) (hθ : 0 < θ) : r ^ 2 / (2 * θ) = r ^ 2 / 2 / θ := by field_simp
  have k1 := chance_rises hθ h₁ hc
  have k2 := chance_mono hθ h₁ (show 0 ≤ r ^ 2 / 2 by positivity)
  unfold lognormalRest
  rw [e θ hθ, e θ₁ t1, mul_comm (105 : ℝ) (θ ^ 4), mul_comm (105 : ℝ) (θ₁ ^ 4), root_share hθ, root_share t1]
  set P := exp (-(r ^ 2 / 2 / θ))
  set P₁ := exp (-(r ^ 2 / 2 / θ₁))
  have a1 : 3 * θ ^ 2 / 24 * M ≤ θ * (3 * θ₁ / 24 * M) := by
    calc _ = θ * (3 * θ / 24 * M) := by ring
      _ ≤ _ := by gcongr
  have a2 : 2 * P * B ≤ θ * (2 * (P₁ / θ₁) * B) := by
    calc 2 * P * B = θ * (2 * (P / θ) * B) := by field_simp
      _ ≤ _ := by gcongr
  have a3 : √(θ ^ 2 * 105 * (2 * P)) ≤ √(θ₁ ^ 2 * 105 * (2 * P₁)) := by gcongr
  calc _ ≤ θ * (3 * θ₁ / 24 * M) + θ * (2 * (P₁ / θ₁) * B) + θ * √(θ₁ ^ 2 * 105 * (2 * P₁)) * S := by gcongr
    _ = _ := by field_simp; try ring

/-- What the code takes, `θ₁ ≤ 0.1` and `r = min 0.9 √(120 θ₁)`, is within the condition of the two. -/
lemma code_radius {θ₁ : ℝ} (h0 : 0 < θ₁) (h1 : θ₁ ≤ 0.1) :
    let r := min 0.9 √(120 * θ₁)
    0 < r ∧ r < 1 ∧ θ₁ ≤ r ^ 2 / (2 * (1 + r)) ∧ θ₁ ≤ r ^ 2 / 2 := by
  intro r
  have s0 : 0 < √(120 * θ₁) := by positivity
  have r0 : 0 < r := lt_min (by norm_num) s0
  have r9 : r ≤ 0.9 := min_le_left _ _
  have key : θ₁ ≤ r ^ 2 / (2 * (1 + r)) := by
    rw [le_div_iff₀ (by positivity)]
    rcases min_choice 0.9 √(120 * θ₁) with h | h
    · rw [show r = 0.9 from h]; norm_num; linarith
    · have : r ^ 2 = 120 * θ₁ := by rw [show r = √(120 * θ₁) from h, sq_sqrt (by positivity)]
      rw [this]; nlinarith
  refine ⟨r0, by linarith, key, key.trans ?_⟩
  gcongr; linarith

/-! ## How it is used -/

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

lemma log_share {θ θ₁ y : ℝ} (hθ : 0 < θ) (h₁ : θ ≤ θ₁) (hy : 0 < 1 + θ₁ * y) :
    -(θ * max 0 (-(log (1 + θ₁ * y) / θ₁))) ≤ log (1 + θ * y) := by
  have t1 : 0 < θ₁ := hθ.trans_le h₁
  rcases le_total 0 y with h | h
  · have h2 : 0 ≤ log (1 + θ * y) := log_nonneg (by have : 0 ≤ θ * y := by positivity
                                                    linarith)
    have : 0 ≤ θ * max 0 (-(log (1 + θ₁ * y) / θ₁)) := by positivity
    linarith
  · have c := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr hy) (mem_Ioi.mpr one_pos)
      (show 0 ≤ θ / θ₁ by positivity) (show 0 ≤ 1 - θ / θ₁ by rw [sub_nonneg, div_le_one t1]; exact h₁) (by ring)
    simp only [smul_eq_mul, log_one, mul_zero, add_zero] at c
    rw [show θ / θ₁ * (1 + θ₁ * y) + (1 - θ / θ₁) * 1 = 1 + θ * y by field_simp; ring] at c
    have h3 := mul_le_mul_of_nonneg_left (le_max_right 0 (-(log (1 + θ₁ * y) / θ₁))) hθ.le
    have e : θ * -(log (1 + θ₁ * y) / θ₁) = -(θ / θ₁ * log (1 + θ₁ * y)) := by ring
    linarith

/-- **How it is used**, after Theorem 19a of `frailty.rst`, for any law that is the point 1 at a variance of 0 and
whose log-likelihood is concave at each variance. In `B` a group's part at the variance `θ ≤ θ₁` is within
`θ R` of `L(1) + θ s`, `L(1)` its likelihood at a frailty of 1. `B` is what `r` planes that lie above the
log-likelihood without a frailty leave at `δ` below its value at `φ₀`. With `F` at least the sum of
`(s + R) / L(1)` in `B`, `q` that of the losses at `φ₀`, and `θ₁ max (F + q) 0 < δ`, no parameters and no variance up
to `θ₁` give more than the highest value without a frailty plus `θ₁ max F 0`. -/
theorem inspected_near_none {d : Inspected κ ι γ} (hd : d.Legal) {law : ℝ → Measure ℝ} (h0 : law 0 = Measure.dirac 1)
    {θ₁ : ℝ} (hθ₁ : 0 < θ₁) (hF : ∀ θ, 0 ≤ θ → IsFrailty (law θ))
    (hc : ∀ θ ∈ Icc 0 θ₁, ConcaveOn ℝ d.range fun φ => d.logLik φ (law θ))
    {m : ℕ} {plane : Fin m → (κ → ℝ) → ℝ} (cont : ∀ j, Continuous (plane j)) {φ₀ : κ → ℝ} {δ : ℝ} (hδ : 0 < δ)
    (above : ∀ j, ∀ φ ∈ d.range, d.logLik φ (law 0) ≤ plane j φ) (h₀ : φ₀ ∈ d.range)
    {B : Set (κ → ℝ)} (hB : B = {φ | ∀ j, d.logLik φ₀ (law 0) - δ ≤ plane j φ}) (hBS : B ⊆ d.range)
    {s R : (κ → ℝ) → γ → ℝ}
    (near : ∀ φ ∈ B, ∀ g, ∀ θ, 0 < θ → θ ≤ θ₁ →
      |∫ u, d.lik φ g u ∂(law θ) - (d.lik φ g 1 + θ * s φ g)| ≤ θ * R φ g)
    {F q M : ℝ} (hF' : ∀ φ ∈ B, ∑ g, (s φ g + R φ g) / d.lik φ g 1 ≤ F)
    (hy : ∀ g, 0 < 1 + θ₁ * ((s φ₀ g - R φ₀ g) / d.lik φ₀ g 1))
    (hq : q = ∑ g, max 0 (-(log (1 + θ₁ * ((s φ₀ g - R φ₀ g) / d.lik φ₀ g 1)) / θ₁)))
    (edge : θ₁ * max (F + q) 0 < δ) (hM : ∀ φ ∈ d.range, d.logLik φ (law 0) ≤ M) :
    ∀ φ ∈ d.range, ∀ θ ∈ Icc 0 θ₁, d.logLik φ (law θ) ≤ M + θ₁ * max F 0 := by
  have base (φ) : d.logLik φ (law 0) = d.shapes φ + ∑ g, log (d.lik φ g 1) := by
    unfold Inspected.logLik; rw [h0]; simp
  have pos (φ) (hφ : φ ∈ d.range) (g) : 0 < d.lik φ g 1 := (d.likely hd hφ g).pos 1 one_pos
  have ipos (φ) (hφ : φ ∈ d.range) (g) (θ : ℝ) (hθ : 0 ≤ θ) : 0 < ∫ u, d.lik φ g u ∂(law θ) :=
    (hF θ hθ).integral_pos ((d.likely hd hφ g).integrable (hF θ hθ)) (d.likely hd hφ g).pos
  have φB : φ₀ ∈ interior B := by
    have o : IsOpen {φ : κ → ℝ | ∀ j, d.logLik φ₀ (law 0) - δ < plane j φ} := by
      simp only [ofPred_forall]
      exact isOpen_iInter_of_finite fun j => isOpen_lt continuous_const (cont j)
    refine mem_interior.mpr ⟨_, fun φ hφ => ?_, o, fun j => ?_⟩
    · rw [hB]; exact fun j => (hφ j).le
    · have := above j φ₀ h₀; linarith
  have closed : IsClosed B := by
    rw [hB]; simp only [ofPred_forall]
    exact isClosed_iInter fun j => isClosed_le continuous_const (cont j)
  refine frailty_near_zero (F := F) (q := q) hc closed φB hBS (fun φ hφ θ hθ => ?_) (fun θ hθ => ?_) (fun φ hφ => ?_) hM
  · rcases hθ.1.eq_or_lt with rfl | h
    · simp
    rw [base]
    unfold Inspected.logLik
    have each (g : γ) : log (∫ u, d.lik φ g u ∂(law θ)) ≤ log (d.lik φ g 1) + θ * ((s φ g + R φ g) / d.lik φ g 1) := by
      have p := pos φ (hBS hφ) g
      have p2 := ipos φ (hBS hφ) g θ hθ.1
      have h1 := (abs_le.mp (near φ hφ g θ h hθ.2)).2
      have h2 : ∫ u, d.lik φ g u ∂(law θ) ≤ d.lik φ g 1 * (1 + θ * ((s φ g + R φ g) / d.lik φ g 1)) := by
        have : d.lik φ g 1 * (1 + θ * ((s φ g + R φ g) / d.lik φ g 1)) = d.lik φ g 1 + θ * (s φ g + R φ g) := by
          field_simp
        rw [this]; linarith
      have h3 : 0 < 1 + θ * ((s φ g + R φ g) / d.lik φ g 1) := pos_of_mul_pos_right (p2.trans_le h2) p.le
      have h4 := log_le_log p2 h2
      rw [log_mul p.ne' h3.ne'] at h4
      have := log_le_sub_one_of_pos h3
      linarith
    have := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => each g
    rw [Finset.sum_add_distrib, ← Finset.mul_sum] at this
    have h5 := mul_le_mul_of_nonneg_left (hF' φ hφ) h.le
    linarith
  · rcases hθ.1.eq_or_lt with rfl | h
    · simp
    rw [base]
    unfold Inspected.logLik
    have each (g : γ) : log (d.lik φ₀ g 1) - θ * max 0 (-(log (1 + θ₁ * ((s φ₀ g - R φ₀ g) / d.lik φ₀ g 1)) / θ₁)) ≤
        log (∫ u, d.lik φ₀ g u ∂(law θ)) := by
      have p := pos φ₀ h₀ g
      have h1 := (abs_le.mp (near φ₀ (interior_subset φB) g θ h hθ.2)).1
      have h2 : d.lik φ₀ g 1 * (1 + θ * ((s φ₀ g - R φ₀ g) / d.lik φ₀ g 1)) ≤ ∫ u, d.lik φ₀ g u ∂(law θ) := by
        have : d.lik φ₀ g 1 * (1 + θ * ((s φ₀ g - R φ₀ g) / d.lik φ₀ g 1)) = d.lik φ₀ g 1 + θ * (s φ₀ g - R φ₀ g) := by
          field_simp
        rw [this]; linarith
      have h3 : 0 < 1 + θ * ((s φ₀ g - R φ₀ g) / d.lik φ₀ g 1) := by
        have := hy g
        rcases le_total 0 ((s φ₀ g - R φ₀ g) / d.lik φ₀ g 1) with h' | h'
        · positivity
        · nlinarith [mul_nonneg (sub_nonneg.mpr hθ.2) (neg_nonneg.mpr h')]
      have h4 := log_le_log (by positivity) h2
      rw [log_mul p.ne' h3.ne'] at h4
      have := log_share h hθ.2 (hy g)
      linarith
    have := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => each g
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← hq] at this
    linarith
  · -- on the edge one plane is at its lowest
    have hφB : φ ∈ B := closed.frontier_subset hφ
    obtain ⟨j, hj⟩ : ∃ j, plane j φ ≤ d.logLik φ₀ (law 0) - δ := by
      by_contra hn
      push Not at hn
      refine hφ.2 (mem_interior.mpr ⟨{φ | ∀ j, d.logLik φ₀ (law 0) - δ < plane j φ}, fun ψ hψ => ?_, ?_, hn⟩)
      · rw [hB]; exact fun j => (hψ j).le
      · simp only [ofPred_forall]
        exact isOpen_iInter_of_finite fun j => isOpen_lt continuous_const (cont j)
    have := above j φ (hBS hφB)
    linarith

/-- The numbers of `inspected_near_none` for the gamma, from Theorem 19a: `s` is half the second derivative at 1,
and `R` has the third at `θ₁` and the rest at `θ₁`. -/
theorem gamma_share {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {θ₁ r M θ : ℝ}
    (hr : 0 < r) (hr1 : r < 1) (hc : θ₁ ≤ r ^ 2 / (2 * (1 + r)))
    (hM : ∀ u, |u - 1| ≤ r → |iteratedDeriv 4 (d.lik φ g) u| ≤ M) (hθ : 0 < θ) (h₁ : θ ≤ θ₁) :
    |∫ u, d.lik φ g u ∂(gammaLaw θ) - (d.lik φ g 1 + θ * (iteratedDeriv 2 (d.lik φ g) 1 / 2))| ≤
      θ * (θ₁ / 3 * |iteratedDeriv 3 (d.lik φ g) 1| +
        gammaRest r M (exp (-(deaths d g : ℝ))) (sizes (d.lik φ g) 1 r) θ₁ / θ₁) := by
  have M0 : 0 ≤ M := (abs_nonneg _).trans (hM 1 (by simpa using hr.le))
  have S0 : 0 ≤ sizes (d.lik φ g) 1 r := by unfold sizes; positivity
  have t := gamma_taylor_near hd hφ g hθ hr hr1 hM
  have rise := gammaRest_rises hr M0 (exp_pos (-(deaths d g : ℝ))).le S0 hθ h₁ hc
  have p := (d.likely hd hφ g).pos 1 one_pos
  have t' : |∫ u, d.lik φ g u ∂(gammaLaw θ) - (d.lik φ g 1 + θ / 2 * iteratedDeriv 2 (d.lik φ g) 1 +
      2 * θ ^ 2 / 6 * iteratedDeriv 3 (d.lik φ g) 1)| ≤
      gammaRest r M (exp (-(deaths d g : ℝ))) (sizes (d.lik φ g) 1 r) θ := by
    unfold gammaRest sizes; rw [abs_of_pos p]; exact t
  have third : |2 * θ ^ 2 / 6 * iteratedDeriv 3 (d.lik φ g) 1| ≤ θ * (θ₁ / 3 * |iteratedDeriv 3 (d.lik φ g) 1|) := by
    rw [abs_mul, abs_of_pos (by positivity : 0 < 2 * θ ^ 2 / 6)]
    calc _ = θ * (θ / 3 * |iteratedDeriv 3 (d.lik φ g) 1|) := by ring
      _ ≤ _ := by gcongr
  have a := abs_le.mp t'
  have b := abs_le.mp third
  rw [abs_le]
  constructor <;> linarith

/-- The same for the lognormal, with the derivatives in the log of the frailty. -/
theorem lognormal_share {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {θ₁ r M θ : ℝ}
    (hr : 0 < r) (hc : θ₁ ≤ r ^ 2 / 2)
    (hM : ∀ w, |w| ≤ r → |iteratedDeriv 4 (fun w => d.lik φ g (exp w)) w| ≤ M) (hθ : 0 < θ) (h₁ : θ ≤ θ₁) :
    |∫ u, d.lik φ g u ∂(lognormalLaw θ) - (d.lik φ g 1 + θ * (iteratedDeriv 2 (fun w => d.lik φ g (exp w)) 0 / 2))| ≤
      θ * (lognormalRest r M (exp (-(deaths d g : ℝ))) (sizes (fun w => d.lik φ g (exp w)) 0 r) θ₁ / θ₁) := by
  have M0 : 0 ≤ M := (abs_nonneg _).trans (hM 0 (by simpa using hr.le))
  have S0 : 0 ≤ sizes (fun w => d.lik φ g (exp w)) 0 r := by unfold sizes; positivity
  have t := lognormal_taylor_near hd hφ g hθ hr hM
  have rise := lognormalRest_rises M0 (exp_pos (-(deaths d g : ℝ))).le S0 hθ h₁ hc
  have p := (d.likely hd hφ g).pos _ (exp_pos 0)
  refine le_trans ?_ rise
  unfold lognormalRest sizes
  rw [abs_of_pos p]
  refine le_of_eq_of_le ?_ t
  congr 2
  simp only [exp_zero]; ring

#print axioms gammaRest_rises
#print axioms lognormalRest_rises
#print axioms inspected_near_none
#print axioms gamma_share
#print axioms lognormal_share

end Surpyval.FrailtyTaylorUsed
