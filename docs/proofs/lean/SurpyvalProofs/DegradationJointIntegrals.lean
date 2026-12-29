/-
The integral of one item of a joint model from above, for Theorem 20 of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointItems

set_option linter.unusedSectionVars false

namespace Surpyval.DegradationJointIntegrals

open MeasureTheory ProbabilityTheory Set Matrix WithLp
open scoped ENNReal NNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife
open Surpyval.DegradationJointDensity Surpyval.DegradationJointMarginal
open Surpyval.DegradationJointItems

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ] [Fintype ο] [Fintype μ] [DecidableEq μ] {own : ι → μ} {ofs : κ → μ}

/-- The integral over the paths of a function of one parameter alone. -/
theorem lintegral_one {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid)
    (i : JointItem ι κ μ ρ Λ ζ ο) (j : ι) {f : ℝ → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ θ, f (θ j) ∂(jointPaths p i)
      = ∫⁻ x, f x ∂(gaussianReal ((p.mean *ᵥ i.who) j) (p.cov j j).toNNReal) := by
  have h := measurePreserving_eval_multivariateGaussian (μ := toLp 2 (p.mean *ᵥ i.who)) hp.cov
    (i := j)
  exact h.lintegral_comp hf

/-- The mean of `e ^ (- k (θ_j - c) ^ 2 / σ ^ 2)`. -/
theorem one_square {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid)
    (i : JointItem ι κ μ ρ Λ ζ ο) (j : ι) {k : ℝ} (hk : 0 ≤ k) (c : ℝ) :
    ∫⁻ θ, ENNReal.ofReal (Real.exp (-(k * ((θ j - c) / p.noise (own j)) ^ 2))) ∂(jointPaths p i)
      = ENNReal.ofReal ((Real.sqrt (1 + 2 * k * (p.cov j j / p.noise (own j) ^ 2)))⁻¹
        * Real.exp (-(k * (((p.mean *ᵥ i.who) j - c) / p.noise (own j)) ^ 2
          / (1 + 2 * k * (p.cov j j / p.noise (own j) ^ 2))))) := by
  have hs := hp.noise (own j)
  have h1 := gauss_square (k := k / p.noise (own j) ^ 2) (by positivity) ((p.mean *ᵥ i.who) j) c
    (p.cov j j).toNNReal
  rw [Real.coe_toNNReal _ (cov_nonneg hp j)] at h1
  have e1 : ∀ x : ℝ, k / p.noise (own j) ^ 2 * (x - c) ^ 2
      = k * ((x - c) / p.noise (own j)) ^ 2 := fun x => by rw [div_pow]; ring
  have e2 : 2 * (k / p.noise (own j) ^ 2) * p.cov j j
      = 2 * k * (p.cov j j / p.noise (own j) ^ 2) := by ring
  simp only [e1, e2] at h1
  rw [← h1]
  exact lintegral_one hp i j (f := fun x => ENNReal.ofReal
    (Real.exp (-(k * ((x - c) / p.noise (own j)) ^ 2)))) (by fun_prop)

/-- The least of these over the parameters `j`: it falls with the spread as `W ^ (-1/2)`, all but a
part as small as one likes, and with the distance of the mean from the centre. -/
theorem least_square (own : ι → μ) {k δ : ℝ} (hk : 0 < k) (hδ : 0 < δ) (hδ1 : δ < 1) :
    ∃ A b : ℝ, 0 < A ∧ 0 < b ∧ ∀ (p : JointParameters ι κ μ ρ Λ ζ ο), p.Valid →
      ∀ (i : JointItem ι κ μ ρ Λ ζ ο) (c : ι → ℝ) (X : ℝ≥0∞),
        X ≤ 1 → (∀ j, X ≤ ENNReal.ofReal
          ((Real.sqrt (1 + 2 * k * (p.cov j j / p.noise (own j) ^ 2)))⁻¹
          * Real.exp (-(k * (((p.mean *ᵥ i.who) j - c j) / p.noise (own j)) ^ 2
            / (1 + 2 * k * (p.cov j j / p.noise (own j) ^ 2)))))) →
        X ≤ ENNReal.ofReal (A * (spread own p ^ (-(1 - δ) / 2)
          * Real.exp (-(b * offCentre own p i c ^ 2)))) := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · refine ⟨1, 1, one_pos, one_pos, fun p hp i c X h1 _ => h1.trans ?_⟩
    simp [spread, offCentre]
  let q : ℝ := Fintype.card ι
  have hq : 1 ≤ q := Nat.one_le_cast.2 Fintype.card_pos
  have hq0 : 0 < q := by linarith
  let K := 1 + 2 * k
  have hK : 0 < K := by positivity
  let A₀ := Real.sqrt (1 + q / (2 * k))
  have hA₀ : 0 < A₀ := by positivity
  have hA₁ : 1 ≤ A₀ := Real.one_le_sqrt.2 (le_add_of_nonneg_right (by positivity))
  refine ⟨A₀, δ * (k / (K * q ^ 2)), hA₀, by positivity, fun p hp i c X _ hX => ?_⟩
  set W := spread own p with hWdef
  have hW : 1 ≤ W := one_le_spread hp
  have hW0 : 0 < W := by linarith
  set g : ι → ℝ := fun j => p.cov j j / p.noise (own j) ^ 2 with hg
  have hg0 : ∀ j, 0 ≤ g j := fun j => div_nonneg (cov_nonneg hp j) (sq_nonneg _)
  set u : ι → ℝ := fun j => ((p.mean *ᵥ i.who) j - c j) / p.noise (own j) with hu
  let v : ι → ℝ := fun j => (Real.sqrt (1 + 2 * k * g j))⁻¹
    * Real.exp (-(k * u j ^ 2 / (1 + 2 * k * g j)))
  -- the parameter that varies most
  obtain ⟨j₁, hj₁⟩ : ∃ j, ∀ j', g j' ≤ g j := Finite.exists_max g
  obtain ⟨j₂, hj₂⟩ : ∃ j, ∀ j', |u j'| ≤ |u j| := Finite.exists_max fun j => |u j|
  have h1 : v j₁ ≤ A₀ * W ^ (-(1 : ℝ) / 2) := by
    have e1 : W ≤ 1 + q * g j₁ := by
      have : ∑ j, g j ≤ q * g j₁ := by
        calc ∑ j, g j ≤ ∑ _j : ι, g j₁ := Finset.sum_le_sum fun j _ => hj₁ j
          _ = _ := by simp [q]
      simp only [W, spread]; linarith
    have e2 : W ≤ (1 + q / (2 * k)) * (1 + 2 * k * g j₁) := by
      have e3 : (1 + q / (2 * k)) * (1 + 2 * k * g j₁)
          = 1 + q * g j₁ + (2 * k * g j₁ + q / (2 * k)) := by field_simp; ring
      have : 0 ≤ 2 * k * g j₁ + q / (2 * k) := by have := hg0 j₁; positivity
      linarith
    have e3 : 0 < 1 + 2 * k * g j₁ := by have := hg0 j₁; positivity
    have e4 : (Real.sqrt (1 + 2 * k * g j₁))⁻¹ ≤ A₀ * W ^ (-(1 : ℝ) / 2) := by
      have e5 : W ^ (-(1 : ℝ) / 2) = (Real.sqrt W)⁻¹ := by
        rw [Real.sqrt_eq_rpow, ← Real.rpow_neg hW0.le]; congr 1; ring
      rw [e5, ← div_eq_mul_inv, le_div_iff₀ (Real.sqrt_pos.2 hW0), inv_mul_le_iff₀ (by positivity),
        mul_comm, ← Real.sqrt_mul (by positivity)]
      exact Real.sqrt_le_sqrt e2
    have e6 : Real.exp (-(k * u j₁ ^ 2 / (1 + 2 * k * g j₁))) ≤ 1 :=
      Real.exp_le_one_iff.2 (neg_nonpos.2 (by positivity))
    calc v j₁ ≤ (Real.sqrt (1 + 2 * k * g j₁))⁻¹ * 1 := by simp only [v]; gcongr
      _ ≤ _ := by rw [mul_one]; exact e4
  have h2 : v j₂ ≤ A₀ * Real.exp (-(k / (K * q ^ 2) * offCentre own p i c ^ 2)) := by
    have e1 : 1 + 2 * k * g j₂ ≤ K * W := by
      have := cov_le_spread (own := own) hp j₂
      have e : g j₂ ≤ W := this
      simp only [K]; nlinarith [hg0 j₂]
    have e2 : offCentre own p i c ^ 2 ≤ q ^ 2 * u j₂ ^ 2 / W := by
      have e3 : ∑ j, |u j| ≤ q * |u j₂| := by
        calc ∑ j, |u j| ≤ ∑ _j : ι, |u j₂| := Finset.sum_le_sum fun j _ => hj₂ j
          _ = _ := by simp [q]
      have e4 : offCentre own p i c = (∑ j, |u j|) / Real.sqrt W := rfl
      rw [e4, div_pow, Real.sq_sqrt hW0.le]
      gcongr
      calc (∑ j, |u j|) ^ 2 ≤ (q * |u j₂|) ^ 2 :=
            pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => abs_nonneg _) e3 2
        _ = _ := by rw [mul_pow, sq_abs]
    have e3 : 0 < 1 + 2 * k * g j₂ := by have := hg0 j₂; positivity
    have e4 : k / (K * q ^ 2) * offCentre own p i c ^ 2 ≤ k * u j₂ ^ 2 / (1 + 2 * k * g j₂) := by
      calc k / (K * q ^ 2) * offCentre own p i c ^ 2
          ≤ k / (K * q ^ 2) * (q ^ 2 * u j₂ ^ 2 / W) := by gcongr
        _ = k * u j₂ ^ 2 / (K * W) := by field_simp
        _ ≤ _ := by gcongr
    have e5 : (Real.sqrt (1 + 2 * k * g j₂))⁻¹ ≤ 1 :=
      inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 (le_add_of_nonneg_right
        (by have := hg0 j₂; positivity)))
    calc v j₂ ≤ 1 * Real.exp (-(k / (K * q ^ 2) * offCentre own p i c ^ 2)) := by
          simp only [v]; gcongr
      _ ≤ _ := by gcongr
  have hv : ∀ j, 0 ≤ v j := fun j => by simp only [v]; positivity
  set Y := Real.exp (-(k / (K * q ^ 2) * offCentre own p i c ^ 2)) with hY
  have hY0 : 0 < Y := Real.exp_pos _
  have hm0 : 0 ≤ min (v j₁) (v j₂) := le_min (hv _) (hv _)
  have hmin : X ≤ ENNReal.ofReal (min (v j₁) (v j₂)) := by
    rcases min_choice (v j₁) (v j₂) with h | h <;> rw [h]
    · exact hX j₁
    · exact hX j₂
  refine hmin.trans (ENNReal.ofReal_le_ofReal ?_)
  have hW2 : 0 < W ^ (-(1 : ℝ) / 2) := by positivity
  calc min (v j₁) (v j₂)
      = min (v j₁) (v j₂) ^ (1 - δ) * min (v j₁) (v j₂) ^ δ := by
        rw [← Real.rpow_add_of_nonneg hm0 (by linarith) hδ.le, sub_add_cancel, Real.rpow_one]
    _ ≤ (A₀ * W ^ (-(1 : ℝ) / 2)) ^ (1 - δ) * (A₀ * Y) ^ δ := by
        refine mul_le_mul ?_ ?_ (Real.rpow_nonneg hm0 _) (by positivity)
        · exact Real.rpow_le_rpow hm0 ((min_le_left _ _).trans h1) (by linarith)
        · exact Real.rpow_le_rpow hm0 ((min_le_right _ _).trans h2) hδ.le
    _ = A₀ * (W ^ (-(1 - δ) / 2) * Real.exp (-(δ * (k / (K * q ^ 2))
          * offCentre own p i c ^ 2))) := by
        rw [Real.mul_rpow hA₀.le hW2.le, Real.mul_rpow hA₀.le hY0.le, ← Real.rpow_mul hW0.le,
          hY, ← Real.exp_mul]
        have e1 : A₀ ^ (1 - δ) * A₀ ^ δ = A₀ := by
          rw [← Real.rpow_add hA₀, sub_add_cancel, Real.rpow_one]
        have e2 : -(1 : ℝ) / 2 * (1 - δ) = -(1 - δ) / 2 := by ring
        have e3 : -(k / (K * q ^ 2) * offCentre own p i c ^ 2) * δ
            = -(δ * (k / (K * q ^ 2)) * offCentre own p i c ^ 2) := by ring
        rw [e2, e3]
        linear_combination (W ^ (-(1 - δ) / 2)
          * Real.exp (-(δ * (k / (K * q ^ 2)) * offCentre own p i c ^ 2))) * e1

/-- The item failed at a known age. -/
def KnownAge (i : JointItem ι κ μ ρ Λ ζ ο) : Prop := ∃ T m, i.life = .failed T m

/-- The factor that a failure at a known age brings. -/
noncomputable def failFactor (ofs : κ → μ) (p : JointParameters ι κ μ ρ Λ ζ ο) : ℝ :=
  (1 + noises p) * (1 + sharedSize ofs p)

theorem one_le_failFactor {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid) :
    1 ≤ failFactor ofs p := by
  have h1 := noises_nonneg hp
  have h2 := sharedSize_nonneg (ofs := ofs) hp
  simp only [failFactor]; nlinarith

open Classical in
/-- An item whose readings determine its path. -/
theorem determined_le (w : JointWay) (ofs : κ → μ) {i : JointItem ι κ μ ρ Λ ζ ο} (hi : i.Sound)
    (hst : JointItem.Steady i) (hset : ∀ T m, i.life = .failed T m → Settles i T) (B : ℝ)
    {G c₀ : ℝ} {c : (κ → ℝ) → ι → ℝ} (hG : 0 < G) (hc₀ : 0 ≤ c₀)
    (hc : ∀ C, ‖c C‖ ≤ c₀ * (1 + ‖C‖))
    (hsq : ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → ∀ θ j,
      ((θ j - c p.shared j) / p.noise (own j)) ^ 2 ≤ G * squares p i θ)
    {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ < 1) :
    ∃ A b : ℝ, 0 < A ∧ 0 < b ∧ ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → Boxed B p →
      jointSeen w p i ≤ ENNReal.ofReal (A * (inverses p i * Real.exp (-(least p i / 4)))
        * (if KnownAge i then failFactor ofs p else 1)
        * (spread own p ^ (-(1 - δ) / 2)
          * Real.exp (-(b * offCentre own p i (c p.shared) ^ 2)))) := by
  let k := 1 / (8 * G)
  have hk : 0 < k := by positivity
  obtain ⟨A, b, hA, hb, hleast⟩ := least_square (κ := κ) (ρ := ρ) (Λ := Λ) (ζ := ζ) (ο := ο) own hk
    hδ hδ1
  -- the life against the distance from the centre
  obtain ⟨L, hL, hlife⟩ : ∃ L : ℝ, 0 < L ∧ ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid →
      Boxed B p → ∀ θ : ι → ℝ,
        jointLifeTerm w p.scale p.shape (jointExponent p i θ) i.life
            * Real.exp (-(squares p i θ / 8))
          ≤ L * (if KnownAge i then failFactor ofs p else 1) := by
    by_cases hkn : KnownAge i
    · obtain ⟨T, m, hl⟩ := hkn
      obtain ⟨c₁, hc₁, h1⟩ := (joint_life_le w hst hi B).1 T m hl (hset T m hl)
      obtain ⟨C₂, hC₂, h2⟩ := poly_exp 1 hk
      refine ⟨c₁ * ((2 + c₀) * C₂), by positivity, fun p hp hB θ => ?_⟩
      rw [ite_eq_left ⟨T, m, hl⟩]
      let u : ι → ℝ := fun j => (θ j - c p.shared j) / p.noise (own j)
      have hu : k * ‖u‖ ^ 2 ≤ squares p i θ / 8 := by
        have e1 : ‖u‖ ^ 2 ≤ G * squares p i θ := by
          have e2 : ‖u‖ ≤ Real.sqrt (G * squares p i θ) :=
            (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun j =>
              Real.abs_le_sqrt (hsq p hp θ j)
          calc ‖u‖ ^ 2 ≤ Real.sqrt (G * squares p i θ) ^ 2 := by gcongr
            _ = _ := Real.sq_sqrt (mul_nonneg hG.le (squares_nonneg p i θ))
        calc k * ‖u‖ ^ 2 ≤ k * (G * squares p i θ) := by gcongr
          _ = _ := by simp only [k]; field_simp
      have hs := noises_nonneg hp
      have hχ := sharedSize_nonneg (ofs := ofs) hp
      have hun := norm_nonneg u
      have hθ : ‖θ‖ ≤ c₀ * (1 + ‖p.shared‖) + noises p * ‖u‖ := by
        refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
        have hσ := hp.noise (own j)
        have e1 : θ j = c p.shared j + p.noise (own j) * u j := by simp only [u]; field_simp; ring
        rw [e1]
        refine (norm_add_le _ _).trans (add_le_add ((norm_le_pi_norm _ j).trans (hc _)) ?_)
        rw [norm_mul, Real.norm_eq_abs (p.noise (own j)), abs_of_pos hσ]
        exact mul_le_mul (noise_le hp _) (norm_le_pi_norm u j) (norm_nonneg _) hs
      have hC := shared_le (ofs := ofs) hp
      have hsize : 1 + ‖θ‖ + ‖p.shared‖ ≤ (2 + c₀) * (failFactor ofs p * (1 + ‖u‖)) := by
        have e1 : 1 + ‖p.shared‖ ≤ failFactor ofs p := by
          simp only [failFactor]; nlinarith
        have e2 : noises p * ‖u‖ ≤ failFactor ofs p * ‖u‖ := by
          gcongr; simp only [failFactor]; nlinarith
        have e3 : 0 ≤ failFactor ofs p := by simp only [failFactor]; positivity
        have e4 : c₀ * (1 + ‖p.shared‖) ≤ c₀ * failFactor ofs p := by gcongr
        have e5 : 0 ≤ failFactor ofs p * ‖u‖ := by positivity
        have e6 : 0 ≤ c₀ * (failFactor ofs p * ‖u‖) := by positivity
        nlinarith
      have h3 := h2 ‖u‖ hun
      rw [pow_one] at h3
      have e3 : 0 ≤ failFactor ofs p := by simp only [failFactor]; positivity
      calc _ ≤ c₁ * (1 + ‖θ‖ + ‖p.shared‖) * Real.exp (-(k * ‖u‖ ^ 2)) := by
            refine mul_le_mul (h1 p hp hB θ) (Real.exp_le_exp.2 (neg_le_neg hu))
              (Real.exp_pos _).le (by positivity)
        _ ≤ c₁ * ((2 + c₀) * (failFactor ofs p * (1 + ‖u‖))) * Real.exp (-(k * ‖u‖ ^ 2)) := by
            gcongr
        _ = c₁ * ((2 + c₀) * ((1 + ‖u‖) * Real.exp (-(k * ‖u‖ ^ 2)))) * failFactor ofs p := by ring
        _ ≤ _ := by gcongr
    · refine ⟨1, one_pos, fun p hp hB θ => ?_⟩
      rw [ite_eq_right hkn, one_mul]
      have h1 := (joint_life_le w hst hi B).2 (fun T m hl => hkn ⟨T, m, hl⟩) p hp θ
      have h2 : Real.exp (-(squares p i θ / 8)) ≤ 1 := Real.exp_le_one_iff.2 (by
        have := squares_nonneg p i θ; linarith)
      calc _ ≤ 1 * 1 := mul_le_mul h1 h2 (Real.exp_pos _).le zero_le_one
        _ = 1 := one_mul 1
  refine ⟨L * A, b, by positivity, hb, fun p hp hB => ?_⟩
  set Z := if KnownAge i then failFactor ofs p else 1 with hZ
  have hZ0 : 0 ≤ Z := by
    simp only [Z]; split_ifs
    · linarith [one_le_failFactor (ofs := ofs) hp]
    · exact zero_le_one
  let D := inverses p i * Real.exp (-(least p i / 4))
  have hD : 0 < D := mul_pos (inverses_pos hp i) (Real.exp_pos _)
  let X := ∫⁻ θ : EuclideanSpace ℝ ι, ENNReal.ofReal (Real.exp (-(squares p i θ / 8)))
    ∂(jointPaths p i)
  have h1 : jointSeen w p i ≤ ENNReal.ofReal (D * (L * Z)) * X := by
    rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_mono fun θ => ?_
    rw [← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have e1 := readings_le' hp i θ.ofLp
    have e2 := hlife p hp hB θ.ofLp
    have e3 := squares_nonneg p i θ.ofLp
    have e4 : Real.exp (-(squares p i θ.ofLp / 4))
        = Real.exp (-(squares p i θ.ofLp / 8)) * Real.exp (-(squares p i θ.ofLp / 8)) := by
      rw [← Real.exp_add]; congr 1; ring
    have e5 := (jointReadings_pos hp.noise i θ.ofLp).le
    by_cases h0 : 0 ≤ jointLifeTerm w p.scale p.shape (jointExponent p i θ.ofLp) i.life
    · calc _ ≤ D * (Real.exp (-(squares p i θ.ofLp / 8)) * Real.exp (-(squares p i θ.ofLp / 8)))
            * jointLifeTerm w p.scale p.shape (jointExponent p i θ.ofLp) i.life := by
            rw [← e4]; gcongr
        _ = D * (jointLifeTerm w p.scale p.shape (jointExponent p i θ.ofLp) i.life
              * Real.exp (-(squares p i θ.ofLp / 8))) * Real.exp (-(squares p i θ.ofLp / 8)) := by
            ring
        _ ≤ _ := by gcongr
    · exact (mul_nonpos_of_nonneg_of_nonpos e5 (not_le.1 h0).le).trans (by positivity)
  have hX : X ≤ ENNReal.ofReal (A * (spread own p ^ (-(1 - δ) / 2)
      * Real.exp (-(b * offCentre own p i (c p.shared) ^ 2)))) := by
    refine hleast p hp i (c p.shared) X ?_ fun j => ?_
    · calc X ≤ ∫⁻ _, 1 ∂(jointPaths p i) := by
            refine lintegral_mono fun θ => ENNReal.ofReal_le_one.2 (Real.exp_le_one_iff.2 ?_)
            have := squares_nonneg p i θ.ofLp
            linarith
        _ = 1 := by simp
    · rw [← one_square (own := own) hp i j hk.le]
      refine lintegral_mono fun θ => ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (neg_le_neg ?_))
      calc k * ((θ.ofLp j - c p.shared j) / p.noise (own j)) ^ 2
          ≤ k * (G * squares p i θ.ofLp) := by gcongr; exact hsq p hp θ.ofLp j
        _ = _ := by simp only [k]; field_simp
  refine (h1.trans (mul_le_mul_right hX _)).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_mul (by positivity)]
  congr 1
  simp only [D]; ring

/-- An item that did not fail at a known age. -/
theorem other_le (w : JointWay) {i : JointItem ι κ μ ρ Λ ζ ο} (hi : i.Sound)
    (hst : JointItem.Steady i) (hkn : ¬ KnownAge i) (B : ℝ) {p : JointParameters ι κ μ ρ Λ ζ ο}
    (hp : p.Valid) :
    jointSeen w p i ≤ ENNReal.ofReal (inverses p i * Real.exp (-(least p i / 4))) := by
  calc jointSeen w p i ≤ ∫⁻ _, ENNReal.ofReal (inverses p i * Real.exp (-(least p i / 4)))
        ∂(jointPaths p i) := by
        refine lintegral_mono fun θ => ENNReal.ofReal_le_ofReal ?_
        have e1 := readings_le' hp i θ.ofLp
        have e2 := (joint_life_le w hst hi B).2 (fun T m hl => hkn ⟨T, m, hl⟩) p hp θ.ofLp
        have e3 := (jointReadings_pos hp.noise i θ.ofLp).le
        have e4 := squares_nonneg p i θ.ofLp
        have e5 : Real.exp (-(squares p i θ.ofLp / 4)) ≤ 1 :=
          Real.exp_le_one_iff.2 (by linarith)
        have e6 : 0 ≤ inverses p i * Real.exp (-(least p i / 4)) :=
          mul_nonneg (inverses_pos hp i).le (Real.exp_pos _).le
        calc _ ≤ jointReadings p i θ.ofLp * 1 := mul_le_mul_of_nonneg_left e2 e3
          _ ≤ inverses p i * Real.exp (-(least p i / 4)) * 1 := by
              rw [mul_one]
              exact e1.trans (mul_le_mul_of_nonneg_left e5 e6)
          _ = _ := mul_one _
    _ = _ := by simp

/-- An item that failed at a known age and whose readings do not determine its path. `Ω` is any bound
of the other items' distances by which its own mean is bounded. -/
theorem failed_le (w : JointWay) (ofs : κ → μ) {i : JointItem ι κ μ ρ Λ ζ ο} (hi : i.Sound)
    (hst : JointItem.Steady i) (hset : ∀ T m, i.life = .failed T m → Settles i T)
    (hkn : KnownAge i) (B : ℝ) {c₁ : ℝ} (hc₁ : 0 ≤ c₁) :
    ∃ A : ℝ, 0 < A ∧ ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → Boxed B p → ∀ Ω : ℝ, 0 ≤ Ω →
      (∀ j, |(p.mean *ᵥ i.who) j|
        ≤ c₁ * (failFactor ofs p * ((1 + Ω) * Real.sqrt (spread own p)))) →
      jointSeen w p i ≤ ENNReal.ofReal (A * (inverses p i * Real.exp (-(least p i / 4)))
        * failFactor ofs p * ((1 + Ω) * Real.sqrt (spread own p))) := by
  obtain ⟨T, m, hl⟩ := hkn
  obtain ⟨c₂, hc₂, h1⟩ := (joint_life_le w hst hi B).1 T m hl (hset T m hl)
  have hma := meanAbs_nonneg
  refine ⟨c₂ * (1 + Fintype.card ι * (c₁ + meanAbs)), by positivity,
    fun p hp hB Ω hΩ hmean => ?_⟩
  let D := inverses p i * Real.exp (-(least p i / 4))
  have hD : 0 < D := mul_pos (inverses_pos hp i) (Real.exp_pos _)
  set Z := failFactor ofs p with hZ
  set V := (1 + Ω) * Real.sqrt (spread own p) with hV
  have hs := noises_nonneg hp
  have hχ := sharedSize_nonneg (ofs := ofs) hp
  have hZ1 : 1 ≤ Z := one_le_failFactor hp
  have hW : 1 ≤ Real.sqrt (spread own p) := Real.one_le_sqrt.2 (one_le_spread hp)
  have hV1 : 1 ≤ V := by simp only [V]; nlinarith
  have hC : 1 + ‖p.shared‖ ≤ Z := by
    have := shared_le (ofs := ofs) hp
    simp only [Z, failFactor]; nlinarith
  have hsd : ∀ j, Real.sqrt (p.cov j j) ≤ Z * V := fun j => by
    have hσ := hp.noise (own j)
    have e1 : Real.sqrt (p.cov j j)
        = p.noise (own j) * Real.sqrt (p.cov j j / p.noise (own j) ^ 2) := by
      rw [Real.sqrt_div (cov_nonneg hp j), Real.sqrt_sq hσ.le]; field_simp
    rw [e1]
    refine mul_le_mul ?_ ?_ (Real.sqrt_nonneg _) (by linarith)
    · refine (noise_le hp _).trans ?_
      simp only [Z, failFactor]; nlinarith
    · refine (Real.sqrt_le_sqrt (cov_le_spread hp j)).trans ?_
      simp only [V]; nlinarith
  calc jointSeen w p i
      ≤ ∫⁻ θ : EuclideanSpace ℝ ι, (ENNReal.ofReal (D * c₂) * (ENNReal.ofReal (1 + ‖p.shared‖)
          + ∑ j, ENNReal.ofReal |θ j|)) ∂(jointPaths p i) := by
        refine lintegral_mono fun θ => ?_
        rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => abs_nonneg _,
          ← ENNReal.ofReal_add (by positivity) (Finset.sum_nonneg fun _ _ => abs_nonneg _),
          ← ENNReal.ofReal_mul (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        have e1 := readings_le' hp i θ.ofLp
        have e3 := (jointReadings_pos hp.noise i θ.ofLp).le
        have e4 := squares_nonneg p i θ.ofLp
        have e5 : Real.exp (-(squares p i θ.ofLp / 4)) ≤ 1 :=
          Real.exp_le_one_iff.2 (by linarith)
        have e6 : jointReadings p i θ.ofLp ≤ D :=
          e1.trans (mul_le_of_le_one_right hD.le e5)
        have e7 : ‖θ.ofLp‖ ≤ ∑ j, |θ.ofLp j| :=
          (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)).2 fun j =>
            Finset.single_le_sum (f := fun j => |θ.ofLp j|) (fun _ _ => abs_nonneg _)
              (Finset.mem_univ j)
        calc _ ≤ jointReadings p i θ.ofLp * (c₂ * (1 + ‖θ.ofLp‖ + ‖p.shared‖)) :=
              mul_le_mul_of_nonneg_left (h1 p hp hB θ.ofLp) e3
          _ ≤ D * (c₂ * (1 + ‖p.shared‖ + ∑ j, |θ.ofLp j|)) := by
              refine mul_le_mul e6 (mul_le_mul_of_nonneg_left (by linarith) hc₂.le) (by positivity)
                hD.le
          _ = _ := by ring
    _ = ENNReal.ofReal (D * c₂) * (ENNReal.ofReal (1 + ‖p.shared‖)
          + ∑ j, ∫⁻ θ : EuclideanSpace ℝ ι, ENNReal.ofReal |θ j| ∂(jointPaths p i)) := by
        rw [lintegral_const_mul _ (by fun_prop), lintegral_add_left (by fun_prop),
          lintegral_finsetSum _ fun j _ => by fun_prop]
        simp
    _ ≤ ENNReal.ofReal (D * c₂) * (ENNReal.ofReal (Z * V)
          + ∑ _j : ι, ENNReal.ofReal ((c₁ + meanAbs) * (Z * V))) := by
        gcongr with j _
        · exact hC.trans (le_mul_of_one_le_right (by linarith) hV1)
        · rw [lintegral_one hp i j (f := fun x => ENNReal.ofReal |x|) (by fun_prop)]
          refine (gauss_abs _ _).trans (ENNReal.ofReal_le_ofReal ?_)
          rw [Real.coe_toNNReal _ (cov_nonneg hp j)]
          have e1 := hmean j
          have e2 := mul_le_mul_of_nonneg_right (hsd j) hma
          linarith
    _ = _ := by
        have h0 : 0 ≤ Z * V := by positivity
        rw [Finset.sum_const, Finset.card_univ, ← ENNReal.ofReal_nsmul,
          ← ENNReal.ofReal_add h0 (by positivity), ← ENNReal.ofReal_mul (by positivity)]
        congr 1
        rw [nsmul_eq_mul]
        simp only [D]; ring

end Surpyval.DegradationJointIntegrals
