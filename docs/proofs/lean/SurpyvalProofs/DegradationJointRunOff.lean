/-
Only the lifetime's parameters of a joint model can run off: the bound of Theorem 20 of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointIntegrals
import SurpyvalProofs.DegradationJointSeparation

set_option linter.unusedSectionVars false

namespace Surpyval.DegradationJointRunOff

open MeasureTheory Set Matrix
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife
open Surpyval.DegradationJointDensity Surpyval.DegradationJointMarginal
open Surpyval.DegradationJointItems Surpyval.DegradationJointIntegrals

variable {ι κ μ ρ Λ ζ ο I : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ] [Fintype ο] [Fintype μ] [DecidableEq μ] [Fintype I] {own : ι → μ} {ofs : κ → μ}

/-! ### Small steps -/

theorem one_add_sum_le {S : Finset μ} {f : μ → ℝ} (h : ∀ l, 0 ≤ f l) :
    1 + ∑ l ∈ S, f l ≤ ∏ l ∈ S, (1 + f l) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | insert a S ha ih =>
    rw [Finset.sum_insert ha, Finset.prod_insert ha]
    have h1 := h a
    have h2 : 0 ≤ ∑ l ∈ S, f l := Finset.sum_nonneg fun l _ => h l
    nlinarith [mul_nonneg h1 h2, mul_le_mul_of_nonneg_left ih h1]

theorem least_positive {J : Type*} (S : Finset J) {b : J → ℝ} (h : ∀ j ∈ S, 0 < b j) :
    ∃ b₀ : ℝ, 0 < b₀ ∧ ∀ j ∈ S, b₀ ≤ b j := by
  classical
  induction S using Finset.induction_on with
  | empty => exact ⟨1, one_pos, by simp⟩
  | insert a S ha ih =>
    obtain ⟨b₀, h0, h1⟩ := ih fun j hj => h j (Finset.mem_insert_of_mem hj)
    refine ⟨min (b a) b₀, lt_min (h a (Finset.mem_insert_self _ _)) h0, fun j hj => ?_⟩
    rcases Finset.mem_insert.1 hj with rfl | hj
    · exact min_le_left _ _
    · exact (min_le_right _ _).trans (h1 j hj)

/-- An entry of a covariance is at most the mean of the two variances. -/
theorem cov_entry_le {D : Matrix ι ι ℝ} (hD : D.PosSemidef) (j k : ι) :
    |D j k| ≤ (D j j + D k k) / 2 := by
  have hsym : D k j = D j k := by simpa using hD.1.apply j k
  have h : ∀ s : ℝ, 0 ≤ D j j + s * D j k + s * D k j + s * s * D k k := by
    intro s
    have := hD.dotProduct_mulVec_nonneg (Pi.single j 1 + s • Pi.single k 1)
    simp only [star_trivial, mulVec_add, mulVec_smul, mulVec_single_one, dotProduct_add,
      add_dotProduct, smul_dotProduct, dotProduct_smul, single_one_dotProduct, col_apply,
      smul_eq_mul] at this
    linarith
  have h1 := h 1
  have h2 := h (-1)
  rw [hsym] at h1 h2
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- Where the means of some items are held, so are the coefficients. -/
theorem mean_le (d : I → JointItem ι κ μ ρ Λ ζ ο) (𝓜 : Finset I)
    (hspan : ∀ v : ρ → ℝ, (∀ i ∈ 𝓜, (d i).who ⬝ᵥ v = 0) → v = 0) (c : I → (κ → ℝ) → ι → ℝ)
    (c₀ : I → ℝ) (hc₀ : ∀ i, 0 ≤ c₀ i) (hc : ∀ i C, ‖c i C‖ ≤ c₀ i * (1 + ‖C‖)) :
    ∃ c₁ : ℝ, 0 ≤ c₁ ∧ ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → ∀ j r,
      |p.mean j r| ≤ c₁ * (failFactor ofs p
        * ((1 + ∑ i ∈ 𝓜, offCentre own p (d i) (c i p.shared)) * Real.sqrt (spread own p))) := by
  classical
  let T : (ρ → ℝ) →ₗ[ℝ] (𝓜 → ℝ) :=
    { toFun := fun v i => (d i).who ⬝ᵥ v
      map_add' := fun a b => by funext i; simp only [dotProduct_add, Pi.add_apply]
      map_smul' := fun s a => by
        funext i; simp only [dotProduct_smul, Pi.smul_apply, RingHom.id_apply] }
  have hr : ∀ r, ∃ g : 𝓜 → ℝ, ∀ v : ρ → ℝ, v r = ∑ i, g i * ((d i).who ⬝ᵥ v) := fun r =>
    combination T (LinearMap.proj r) fun v hv => by
      have := hspan v fun i hi => congrFun hv ⟨i, hi⟩
      rw [this]; rfl
  choose g hg using hr
  refine ⟨∑ r, ∑ i : 𝓜, |g r i| * (c₀ i + 1), Finset.sum_nonneg fun _ _ =>
    Finset.sum_nonneg fun i _ => mul_nonneg (abs_nonneg _) (by linarith [hc₀ i]),
    fun p hp j r => ?_⟩
  set Ω := ∑ i ∈ 𝓜, offCentre own p (d i) (c i p.shared) with hΩ
  set W := Real.sqrt (spread own p) with hW
  set Z := failFactor ofs p with hZ
  have hs := noises_nonneg hp
  have hχ := sharedSize_nonneg (ofs := ofs) hp
  have hZ1 : 1 ≤ Z := one_le_failFactor hp
  have hW1 : 1 ≤ W := Real.one_le_sqrt.2 (one_le_spread hp)
  have hΩ0 : 0 ≤ Ω := Finset.sum_nonneg fun i _ => offCentre_nonneg p (d i) _
  have hV1 : 1 ≤ (1 + Ω) * W := by nlinarith
  have hC : 1 + ‖p.shared‖ ≤ Z := by
    have := shared_le (ofs := ofs) hp
    simp only [Z, failFactor]; nlinarith
  have hsZ : noises p ≤ Z := by simp only [Z, failFactor]; nlinarith
  have hone : ∀ i : 𝓜, |(d i).who ⬝ᵥ p.mean j| ≤ (c₀ i + 1) * (Z * ((1 + Ω) * W)) := by
    intro i
    have hσ := hp.noise (own j)
    let u := ((p.mean *ᵥ (d i).who) j - c i p.shared j) / p.noise (own j)
    have e1 : (d i).who ⬝ᵥ p.mean j = c i p.shared j + p.noise (own j) * u := by
      have : (d i).who ⬝ᵥ p.mean j = (p.mean *ᵥ (d i).who) j := by
        rw [dotProduct_comm]; rfl
      rw [this]; simp only [u]; field_simp; ring
    have e2 : |u| ≤ Ω * W := by
      have h1 : offCentre own p (d i) (c i p.shared) ≤ Ω :=
        Finset.single_le_sum (f := fun i => offCentre own p (d i) (c i p.shared))
          (fun i _ => offCentre_nonneg p (d i) _) i.2
      have h2 : |u| ≤ offCentre own p (d i) (c i p.shared) * W := by
        have h3 : |u| ≤ ∑ j, |((p.mean *ᵥ (d i).who) j - c i p.shared j) / p.noise (own j)| :=
          Finset.single_le_sum (f := fun j => |((p.mean *ᵥ (d i).who) j - c i p.shared j)
            / p.noise (own j)|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j)
        refine h3.trans (le_of_eq ?_)
        rw [offCentre, ← hW]; field_simp
      exact h2.trans (mul_le_mul_of_nonneg_right h1 (by linarith))
    have e3 : |c i p.shared j| ≤ c₀ i * Z :=
      ((norm_le_pi_norm _ j).trans (hc i _)).trans (mul_le_mul_of_nonneg_left hC (hc₀ i))
    rw [e1]
    calc _ ≤ c₀ i * Z + p.noise (own j) * |u| := by
          refine (abs_add_le _ _).trans (add_le_add e3 (le_of_eq ?_))
          rw [abs_mul, abs_of_pos hσ]
      _ ≤ c₀ i * (Z * ((1 + Ω) * W)) + Z * ((1 + Ω) * W) := by
          refine add_le_add ?_ ?_
          · refine mul_le_mul_of_nonneg_left ?_ (hc₀ i)
            exact le_mul_of_one_le_right (by linarith) hV1
          · refine mul_le_mul ((noise_le hp _).trans hsZ) (e2.trans ?_) (abs_nonneg _) (by linarith)
            nlinarith
      _ = _ := by ring
  have hbig : 0 ≤ Z * ((1 + Ω) * W) := by positivity
  rw [hg r (p.mean j)]
  calc |∑ i, g r i * ((d i).who ⬝ᵥ p.mean j)|
      ≤ ∑ i : 𝓜, |g r i| * (c₀ i + 1) * (Z * ((1 + Ω) * W)) := by
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
        rw [abs_mul, mul_assoc]
        exact mul_le_mul_of_nonneg_left (hone i) (abs_nonneg _)
    _ = (∑ i : 𝓜, |g r i| * (c₀ i + 1)) * (Z * ((1 + Ω) * W)) := by rw [Finset.sum_mul]
    _ ≤ _ := by
        gcongr
        exact Finset.single_le_sum (f := fun r => ∑ i : 𝓜, |g r i| * (c₀ i + 1))
          (fun r _ => Finset.sum_nonneg fun i _ => mul_nonneg (abs_nonneg _)
            (by linarith [hc₀ i])) (Finset.mem_univ r)

/-! ### All items together -/

open Classical in
/-- **Theorem 20** of degradation_joint.rst, the bound: with the lifetime's parameters in a bounded
set `L` goes to 0 as the marker's leave every bounded set or a noise goes to 0. Here `𝓜` is any set
of items whose readings of every marker determine their varying parameters (`own j` is the marker of
the varying parameter `j`, `ofs j` that of the common one). There is no late entry and no truncation;
`𝓜` has more items than there are others that failed at a known age, and every marker more readings
than there are failures at a known age; the `z_i` of `𝓜` span; the readings of every marker determine
its common parameters, and do not all lie on paths of the model. Then wherever `L` is at least `ε`,
every noise is between `1 / R` and `R`, and the common parameters, the covariance and the means are at
most `R`. -/
theorem joint_marker_held (w : JointWay) (d : I → JointItem ι κ μ ρ Λ ζ ο) (own : ι → μ)
    (ofs : κ → μ) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (hset : ∀ i T m, (d i).life = .failed T m → Settles (d i) T) (he : ∀ i, (d i).entry = 0)
    (hu : ∀ i, (d i).untl = none) (𝓜 : Finset I) (hM : ∀ i ∈ 𝓜, Determined own (d i))
    (hMk : (Finset.univ.filter fun i => KnownAge (d i) ∧ i ∉ 𝓜).card < 𝓜.card)
    (hN : ∀ l, (Finset.univ.filter fun i => KnownAge (d i)).card
      < ∑ i, Fintype.card {r // ((d i).reading r).marker = l})
    (hspan : ∀ v : ρ → ℝ, (∀ i ∈ 𝓜, (d i).who ⬝ᵥ v = 0) → v = 0)
    (hfix : ∀ l, FixesShared d ofs l) (hnoise : ∀ l, Noisy d l) (B : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ R : ℝ, 0 < R ∧ ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → Boxed B p →
      ENNReal.ofReal ε ≤ jointLikelihood w d p →
      (∀ l, R⁻¹ ≤ p.noise l ∧ p.noise l ≤ R) ∧ (∀ j, |p.shared j| ≤ R) ∧
        (∀ j k, |p.cov j k| ≤ R) ∧ ∀ j r, |p.mean j r| ≤ R := by
  set k := (Finset.univ.filter fun i => KnownAge (d i) ∧ i ∉ 𝓜).card with hk
  set F := (Finset.univ.filter fun i => KnownAge (d i)).card with hF
  have hM1 : (k : ℝ) + 1 ≤ 𝓜.card := by exact_mod_cast hMk
  have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg _
  have hMpos : (0 : ℝ) < 𝓜.card := by linarith
  let δ : ℝ := 1 / (2 * 𝓜.card)
  have hδ : 0 < δ := by positivity
  have hδ1 : δ < 1 := by simp only [δ]; rw [div_lt_one (by positivity)]; linarith
  -- the centres
  have hcent : ∀ i, ∃ (G c₀ : ℝ) (c : (κ → ℝ) → ι → ℝ), 0 < G ∧ 0 ≤ c₀ ∧
      (∀ C, ‖c C‖ ≤ c₀ * (1 + ‖C‖)) ∧ (i ∈ 𝓜 → ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid →
        ∀ θ j, ((θ j - c p.shared j) / p.noise (own j)) ^ 2 ≤ G * squares p (d i) θ) := by
    intro i
    by_cases hi : i ∈ 𝓜
    · obtain ⟨G, c₀, c, h1, h2, h3, h4⟩ := centre_exists own (hM i hi)
      exact ⟨G, c₀, c, h1, h2, h3, fun _ => h4⟩
    · exact ⟨1, 0, fun _ => 0, one_pos, le_rfl, fun C => by simp, fun h => absurd h hi⟩
  choose G c₀ c hG hc₀ hc hsq using hcent
  obtain ⟨c₁, hc₁, hmean⟩ := mean_le (own := own) (ofs := ofs) d 𝓜 hspan c c₀ hc₀ hc
  let Ω : JointParameters ι κ μ ρ Λ ζ ο → ℝ := fun p =>
    ∑ i ∈ 𝓜, offCentre own p (d i) (c i p.shared)
  have hΩ0 : ∀ p, 0 ≤ Ω p := fun p => Finset.sum_nonneg fun i _ => offCentre_nonneg p (d i) _
  -- each item
  let Y : JointParameters ι κ μ ρ Λ ζ ο → ℝ → I → ℝ := fun p b i =>
    if i ∈ 𝓜 then spread own p ^ (-(1 - δ) / 2)
      * Real.exp (-(b * offCentre own p (d i) (c i p.shared) ^ 2))
    else if KnownAge (d i) then (1 + Ω p) * Real.sqrt (spread own p) else 1
  have hitem : ∀ i, ∃ A b : ℝ, 0 < A ∧ 0 < b ∧ ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid →
      Boxed B p → jointSeen w p (d i) ≤ ENNReal.ofReal
        (A * (inverses p (d i) * Real.exp (-(least p (d i) / 4)))
          * (if KnownAge (d i) then failFactor ofs p else 1) * Y p b i) := by
    intro i
    by_cases hi : i ∈ 𝓜
    · obtain ⟨A, b, hA, hb, h⟩ := determined_le w ofs (hd i) (hst i) (hset i) B (hG i) (hc₀ i)
        (hc i) (hsq i hi) hδ hδ1
      refine ⟨A, b, hA, hb, fun p hp hB => ?_⟩
      simp only [Y, hi, ite_true]
      exact h p hp hB
    · by_cases hkn : KnownAge (d i)
      · let q := ∑ r, |(d i).who r|
        have hq : 0 ≤ q := Finset.sum_nonneg fun _ _ => abs_nonneg _
        obtain ⟨A, hA, h⟩ := failed_le (own := own) w ofs (hd i) (hst i) (hset i) hkn B
          (c₁ := c₁ * q) (by positivity)
        refine ⟨A, 1, hA, one_pos, fun p hp hB => ?_⟩
        simp only [Y, hi, hkn, ite_true, ite_false]
        refine h p hp hB (Ω p) (hΩ0 p) fun j => ?_
        have h1 : |p.mean j ⬝ᵥ (d i).who| ≤ c₁ * (failFactor ofs p
            * ((1 + Ω p) * Real.sqrt (spread own p))) * q := dot_le fun r => hmean p hp j r
        refine h1.trans (le_of_eq ?_)
        ring
      · refine ⟨1, 1, one_pos, one_pos, fun p hp hB => ?_⟩
        simp only [Y, hi, hkn, ite_false, mul_one, one_mul]
        exact other_le w (hd i) (hst i) hkn B hp
  choose A b hA hb hle using hitem
  obtain ⟨b₀, hb₀, hb₀'⟩ := least_positive 𝓜 fun i _ => hb i
  obtain ⟨a, ha, hleast⟩ := least_ge d ofs hfix hnoise
  let N : μ → ℕ := fun l => ∑ i, Fintype.card {r // ((d i).reading r).marker = l}
  choose C hC hends using fun l => noise_ends F (N l) (hN l) (a := a / 4) (by positivity)
  obtain ⟨C₁, hC₁, hχ⟩ := poly_exp_inv F (b := a / 4) (by positivity)
  obtain ⟨C₂, hC₂, hω⟩ := poly_exp_inv k (b := b₀ / 𝓜.card) (by positivity)
  let H := (∏ i, A i) * (∏ l, C l) * C₁ * C₂
  have hH : 0 < H := by
    have h1 := Finset.prod_pos fun i (_ : i ∈ Finset.univ) => hA i
    have h2 := Finset.prod_pos fun l (_ : l ∈ Finset.univ) => hC l
    positivity
  -- the product
  have hmain : ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → Boxed B p →
      jointLikelihood w d p ≤ ENNReal.ofReal (H * ((∏ l, min (p.noise l) (p.noise l)⁻¹)
        * (1 + sharedSize ofs p)⁻¹ * (1 + Ω p)⁻¹ * spread own p ^ (-(1 : ℝ) / 4))) := by
    intro p hp hB
    have hW1 := one_le_spread (own := own) hp
    set W := spread own p with hWdef
    have hW0 : 0 < W := by linarith
    have hs := noises_nonneg hp
    have hχ0 := sharedSize_nonneg (ofs := ofs) hp
    have hZ1 := one_le_failFactor (ofs := ofs) hp
    have hΩp := hΩ0 p
    have hone : jointLikelihood w d p = ∏ i, jointSeen w p (d i) := by
      refine Finset.prod_congr rfl fun i _ => ?_
      have : jointChance w p (d i) = 1 := by
        simp [jointChance, DegradationJointSeparation.chance_whole hp (he i) (hu i)]
      rw [this, div_one]
    have hY0 : ∀ i, 0 ≤ Y p (b i) i := fun i => by
      simp only [Y]; split_ifs <;> positivity
    have hfac : ∀ i, 0 ≤ (if KnownAge (d i) then failFactor ofs p else 1) := fun i => by
      split_ifs <;> linarith
    rw [hone]
    refine (Finset.prod_le_prod fun i _ => hle i p hp hB).trans ?_
    rw [← ENNReal.ofReal_prod_of_nonneg fun i _ => mul_nonneg (mul_nonneg (mul_nonneg (hA i).le
      (mul_nonneg (inverses_pos hp _).le (Real.exp_pos _).le)) (hfac i)) (hY0 i)]
    refine ENNReal.ofReal_le_ofReal ?_
    simp only [Finset.prod_mul_distrib]
    -- the noises
    have p1 : ∏ i, inverses p (d i) = ∏ l, (p.noise l)⁻¹ ^ N l := by
      simp only [N, ← Finset.prod_pow_eq_pow_sum]
      rw [Finset.prod_comm]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [inverses, ← Finset.prod_fiberwise Finset.univ fun r => ((d i).reading r).marker]
      refine Finset.prod_congr rfl fun l _ => ?_
      rw [Fintype.card_subtype, ← Finset.prod_const]
      refine Finset.prod_congr rfl fun r hr => ?_
      rw [(Finset.mem_filter.1 hr).2]
    have p2 : ∏ i, Real.exp (-(least p (d i) / 4))
        ≤ (∏ l, Real.exp (-(a / 4 * (p.noise l)⁻¹ ^ 2)))
          * Real.exp (-(a / 4 * sharedSize ofs p ^ 2)) := by
      rw [← Real.exp_sum, ← Real.exp_sum, ← Real.exp_add]
      refine Real.exp_le_exp.2 ?_
      have := hleast p hp
      rw [Finset.sum_neg_distrib, Finset.sum_neg_distrib, ← Finset.sum_div, ← Finset.mul_sum]
      linarith
    have p3 : ∏ i, (if KnownAge (d i) then failFactor ofs p else 1)
        ≤ (∏ l, (1 + p.noise l) ^ F) * (1 + sharedSize ofs p) ^ F := by
      rw [← Finset.prod_filter, Finset.prod_const, ← hF, failFactor, mul_pow, Finset.prod_pow]
      gcongr
      exact one_add_sum_le fun l => (hp.noise l).le
    have p4 : ∏ i, Y p (b i) i ≤ W ^ (-(1 : ℝ) / 4)
        * ((1 + Ω p) ^ k * Real.exp (-(b₀ / 𝓜.card * Ω p ^ 2))) := by
      have q1 : ∏ i, Y p (b i) i
          = (∏ i ∈ 𝓜, (W ^ (-(1 - δ) / 2)
              * Real.exp (-(b i * offCentre own p (d i) (c i p.shared) ^ 2))))
            * ((1 + Ω p) * Real.sqrt W) ^ k := by
        have q2 : ∀ i, Y p (b i) i = (if i ∈ 𝓜 then W ^ (-(1 - δ) / 2)
              * Real.exp (-(b i * offCentre own p (d i) (c i p.shared) ^ 2)) else 1)
            * (if KnownAge (d i) ∧ i ∉ 𝓜 then (1 + Ω p) * Real.sqrt W else 1) := by
          intro i
          simp only [Y]
          by_cases h1 : i ∈ 𝓜 <;> by_cases h2 : KnownAge (d i) <;> simp [h1, h2, W]
        simp only [q2, Finset.prod_mul_distrib]
        rw [← Finset.prod_filter, ← Finset.prod_filter, Finset.filter_mem_eq_inter,
          Finset.univ_inter, Finset.prod_const, ← hk]
        congr 1
        rw [← Finset.prod_mul_distrib]
      rw [q1, Finset.prod_mul_distrib, Finset.prod_const, ← Real.exp_sum, mul_pow]
      have q3 : (W ^ (-(1 - δ) / 2)) ^ 𝓜.card * Real.sqrt W ^ k ≤ W ^ (-(1 : ℝ) / 4) := by
        rw [Real.sqrt_eq_rpow, ← Real.rpow_mul_natCast hW0.le, ← Real.rpow_mul_natCast hW0.le,
          ← Real.rpow_add hW0]
        refine Real.rpow_le_rpow_of_exponent_le hW1 ?_
        have : δ * 𝓜.card = 1 / 2 := by simp only [δ]; field_simp
        nlinarith
      have q4 : ∑ i ∈ 𝓜, -(b i * offCentre own p (d i) (c i p.shared) ^ 2)
          ≤ -(b₀ / 𝓜.card * Ω p ^ 2) := by
        have q5 : Ω p ^ 2 ≤ 𝓜.card * ∑ i ∈ 𝓜, offCentre own p (d i) (c i p.shared) ^ 2 := by
          have := Finset.sum_mul_sq_le_sq_mul_sq 𝓜 (fun _ => (1 : ℝ))
            (fun i => offCentre own p (d i) (c i p.shared))
          simpa [Ω] using this
        have q6 : b₀ * ∑ i ∈ 𝓜, offCentre own p (d i) (c i p.shared) ^ 2
            ≤ ∑ i ∈ 𝓜, b i * offCentre own p (d i) (c i p.shared) ^ 2 := by
          rw [Finset.mul_sum]
          exact Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_right (hb₀' i hi) (sq_nonneg _)
        rw [Finset.sum_neg_distrib, neg_le_neg_iff]
        refine le_trans ?_ q6
        calc b₀ / 𝓜.card * Ω p ^ 2 ≤ b₀ / 𝓜.card
              * (𝓜.card * ∑ i ∈ 𝓜, offCentre own p (d i) (c i p.shared) ^ 2) := by gcongr
          _ = _ := by field_simp
      calc _ = ((W ^ (-(1 - δ) / 2)) ^ 𝓜.card * Real.sqrt W ^ k)
            * ((1 + Ω p) ^ k
              * Real.exp (∑ i ∈ 𝓜, -(b i * offCentre own p (d i) (c i p.shared) ^ 2))) := by ring
        _ ≤ _ := by gcongr
    have hAp : 0 < ∏ i, A i := Finset.prod_pos fun i _ => hA i
    have n1 : 0 ≤ ∏ l, (p.noise l)⁻¹ ^ N l := Finset.prod_nonneg fun l _ => by
      have := hp.noise l; positivity
    have n2 : 0 ≤ ∏ i, Real.exp (-(least p (d i) / 4)) :=
      Finset.prod_nonneg fun _ _ => (Real.exp_pos _).le
    have n3 : 0 ≤ ∏ i, (if KnownAge (d i) then failFactor ofs p else 1) :=
      Finset.prod_nonneg fun i _ => hfac i
    have n4 : 0 ≤ ∏ i, Y p (b i) i := Finset.prod_nonneg fun i _ => hY0 i
    have n5 : 0 ≤ ∏ l, (1 + p.noise l) ^ F := Finset.prod_nonneg fun l _ => by
      have := hp.noise l; positivity
    have r1 : ∏ l, ((1 + p.noise l) ^ F * (p.noise l)⁻¹ ^ N l
        * Real.exp (-(a / 4 * (p.noise l)⁻¹ ^ 2)))
        ≤ ∏ l, (C l * min (p.noise l) (p.noise l)⁻¹) :=
      Finset.prod_le_prod₀ (fun l _ => by have := hp.noise l; positivity)
        fun l _ => hends l _ (hp.noise l)
    have r2 := hχ _ hχ0
    have r3 := hω _ hΩp
    have n6 : 0 ≤ ∏ l, (C l * min (p.noise l) (p.noise l)⁻¹) := Finset.prod_nonneg fun l _ =>
      mul_nonneg (hC l).le (le_min (hp.noise l).le (inv_nonneg.2 (hp.noise l).le))
    rw [p1]
    calc _ ≤ (∏ i, A i) * ((∏ l, (p.noise l)⁻¹ ^ N l)
            * ((∏ l, Real.exp (-(a / 4 * (p.noise l)⁻¹ ^ 2)))
              * Real.exp (-(a / 4 * sharedSize ofs p ^ 2))))
            * ((∏ l, (1 + p.noise l) ^ F) * (1 + sharedSize ofs p) ^ F)
            * (W ^ (-(1 : ℝ) / 4) * ((1 + Ω p) ^ k * Real.exp (-(b₀ / 𝓜.card * Ω p ^ 2)))) := by
          gcongr
      _ = (∏ i, A i) * (∏ l, ((1 + p.noise l) ^ F * (p.noise l)⁻¹ ^ N l
              * Real.exp (-(a / 4 * (p.noise l)⁻¹ ^ 2))))
            * ((1 + sharedSize ofs p) ^ F * Real.exp (-(a / 4 * sharedSize ofs p ^ 2)))
            * ((1 + Ω p) ^ k * Real.exp (-(b₀ / 𝓜.card * Ω p ^ 2))) * W ^ (-(1 : ℝ) / 4) := by
          simp only [Finset.prod_mul_distrib]; ring
      _ ≤ (∏ i, A i) * (∏ l, (C l * min (p.noise l) (p.noise l)⁻¹))
            * (C₁ / (1 + sharedSize ofs p)) * (C₂ / (1 + Ω p)) * W ^ (-(1 : ℝ) / 4) := by
          gcongr
      _ = _ := by
          simp only [Finset.prod_mul_distrib, H, div_eq_mul_inv]; ring
  -- what a likelihood of at least `ε` asks for
  let e := min 1 (ε / H)
  have he0 : 0 < e := lt_min one_pos (by positivity)
  have he1 : e ≤ 1 := min_le_left _ _
  let S := e⁻¹
  have hS1 : 1 ≤ S := (one_le_inv₀ he0).2 he1
  have hS0 : 0 < S := by linarith
  let m : ℝ := Fintype.card μ
  have hm0 : 0 ≤ m := Nat.cast_nonneg _
  let R := S + m * S * S + S ^ 2 * S ^ 4 + c₁ * ((1 + m * S) * S * (S * S ^ 2))
  have hR0 : S ≤ R := by
    have : 0 ≤ m * S * S := by positivity
    have : 0 ≤ S ^ 2 * S ^ 4 := by positivity
    have : 0 ≤ c₁ * ((1 + m * S) * S * (S * S ^ 2)) := by positivity
    simp only [R]; linarith
  refine ⟨R, hS0.trans_le hR0, fun p hp hB hεL => ?_⟩
  have hW1 := one_le_spread (own := own) hp
  have hW0 : 0 < spread own p := by linarith
  have hχ0 := sharedSize_nonneg (ofs := ofs) hp
  have hΩp := hΩ0 p
  have h1 := hεL.trans (hmain p hp hB)
  have hmin0 : ∀ l, 0 ≤ min (p.noise l) (p.noise l)⁻¹ := fun l =>
    le_min (hp.noise l).le (inv_nonneg.2 (hp.noise l).le)
  have hmin1 : ∀ l, min (p.noise l) (p.noise l)⁻¹ ≤ 1 := fun l => by
    rcases le_total (p.noise l) 1 with h | h
    · exact (min_le_left _ _).trans h
    · exact (min_le_right _ _).trans (inv_le_one_of_one_le₀ h)
  set x₁ := ∏ l, min (p.noise l) (p.noise l)⁻¹ with hx₁
  set x₂ := (1 + sharedSize ofs p)⁻¹ with hx₂
  set x₃ := (1 + Ω p)⁻¹ with hx₃
  set x₄ := spread own p ^ (-(1 : ℝ) / 4) with hx₄
  have a1 : 0 ≤ x₁ := Finset.prod_nonneg fun l _ => hmin0 l
  have a1' : x₁ ≤ 1 := Finset.prod_le_one₀ (fun l _ => hmin0 l) fun l _ => hmin1 l
  have a2 : 0 < x₂ := by positivity
  have a2' : x₂ ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
  have a3 : 0 < x₃ := by positivity
  have a3' : x₃ ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
  have a4 : 0 < x₄ := by positivity
  have a4' : x₄ ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hW1 (by norm_num)
  have h2 : e ≤ x₁ * x₂ * x₃ * x₄ := by
    rw [ENNReal.ofReal_le_ofReal_iff (by positivity)] at h1
    refine (min_le_right _ _).trans ?_
    rw [div_le_iff₀ hH]; linarith
  have b1 : e ≤ x₁ := h2.trans (by
    calc x₁ * x₂ * x₃ * x₄ ≤ x₁ * 1 * 1 * 1 := by gcongr
      _ = x₁ := by ring)
  have b2 : e ≤ x₂ := h2.trans (by
    calc x₁ * x₂ * x₃ * x₄ ≤ 1 * x₂ * 1 * 1 := by gcongr
      _ = x₂ := by ring)
  have b3 : e ≤ x₃ := h2.trans (by
    calc x₁ * x₂ * x₃ * x₄ ≤ 1 * 1 * x₃ * 1 := by gcongr
      _ = x₃ := by ring)
  have b4 : e ≤ x₄ := h2.trans (by
    calc x₁ * x₂ * x₃ * x₄ ≤ 1 * 1 * 1 * x₄ := by gcongr
      _ = x₄ := by ring)
  have c1 : ∀ l, e ≤ min (p.noise l) (p.noise l)⁻¹ := fun l => b1.trans (by
    rw [hx₁, ← Finset.mul_prod_erase _ _ (Finset.mem_univ l)]
    exact mul_le_of_le_one_right (hmin0 l)
      (Finset.prod_le_one₀ (fun l _ => hmin0 l) fun l _ => hmin1 l))
  have c2 : ∀ l, S⁻¹ ≤ p.noise l ∧ p.noise l ≤ S := fun l => by
    refine ⟨by simp only [S, inv_inv]; exact (c1 l).trans (min_le_left _ _), ?_⟩
    exact (le_inv_comm₀ he0 (hp.noise l)).1 ((c1 l).trans (min_le_right _ _))
  have c3 : 1 + sharedSize ofs p ≤ S := (le_inv_comm₀ he0 (by linarith)).1 b2
  have c4 : 1 + Ω p ≤ S := (le_inv_comm₀ he0 (by linarith)).1 b3
  have c5 : spread own p ≤ S ^ 4 := by
    have h3 : spread own p ^ ((1 : ℝ) / 4) ≤ S := by
      refine (le_inv_comm₀ he0 (by positivity)).1 (b4.trans (le_of_eq ?_))
      rw [hx₄, ← Real.rpow_neg hW0.le]; congr 1; ring
    calc spread own p = (spread own p ^ ((1 : ℝ) / 4)) ^ 4 := by
          rw [← Real.rpow_mul_natCast hW0.le]; norm_num
      _ ≤ _ := by gcongr
  have c6 : noises p ≤ m * S := by
    calc noises p ≤ ∑ _l : μ, S := Finset.sum_le_sum fun l _ => (c2 l).2
      _ = _ := by simp [m]
  have hs := noises_nonneg hp
  have z1 : 0 ≤ m * S * S := by positivity
  have z2 : 0 ≤ S ^ 2 * S ^ 4 := by positivity
  have z3 : 0 ≤ c₁ * ((1 + m * S) * S * (S * S ^ 2)) := by positivity
  refine ⟨fun l => ⟨?_, (c2 l).2.trans hR0⟩, fun j => ?_, fun j j' => ?_, fun j r => ?_⟩
  · exact (inv_anti₀ hS0 hR0).trans (c2 l).1
  · calc |p.shared j| ≤ ‖p.shared‖ := norm_le_pi_norm p.shared j
      _ ≤ noises p * sharedSize ofs p := shared_le hp
      _ ≤ m * S * S := by gcongr; linarith
      _ ≤ R := by simp only [R]; linarith
  · have hdiag : ∀ j, p.cov j j ≤ S ^ 2 * S ^ 4 := fun j => by
      have hσ := hp.noise (own j)
      calc p.cov j j = p.noise (own j) ^ 2 * (p.cov j j / p.noise (own j) ^ 2) := by field_simp
        _ ≤ S ^ 2 * S ^ 4 := by
            have h3 := (cov_le_spread (own := own) hp j).trans c5
            have h4 := (c2 (own j)).2
            have h5 : 0 ≤ p.cov j j / p.noise (own j) ^ 2 :=
              div_nonneg (cov_nonneg hp j) (sq_nonneg _)
            gcongr
    refine (cov_entry_le hp.cov j j').trans ?_
    have := hdiag j
    have := hdiag j'
    simp only [R]; linarith
  · refine (hmean p hp j r).trans ?_
    have h3 : Real.sqrt (spread own p) ≤ S ^ 2 := by
      rw [show S ^ 2 = Real.sqrt (S ^ 4) by
        rw [show S ^ 4 = (S ^ 2) ^ 2 by ring, Real.sqrt_sq (by positivity)]]
      exact Real.sqrt_le_sqrt c5
    calc _ ≤ c₁ * ((1 + m * S) * S * (S * S ^ 2)) := by
          simp only [failFactor]
          gcongr
      _ ≤ R := by simp only [R]; linarith

#print axioms joint_marker_held

end Surpyval.DegradationJointRunOff
