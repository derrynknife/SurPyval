/-
A joint model has no best answer where the hazard's covariates separate the items: Theorem 19 (a)
of docs/proofs/degradation_joint.rst, and what is said there of a fit in two stages.
-/
import SurpyvalProofs.DegradationJointLife

namespace Surpyval.DegradationJointSeparation

open MeasureTheory Set
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife

variable {ο : Type*} [Fintype ο] [DecidableEq ο]

/-- The item failed (at a known age, in an interval or by an age) by mode `o`, or by a mode that is
not known, so that it may have been `o`. -/
def MayBe (o : ο) : JointLife ο → Prop
  | .failed _ m => m = none ∨ m = some o
  | .between _ _ m => m = none ∨ m = some o
  | .running _ => False

/-- The likelihood of the lives, each given one path: what stage two of a fit in two stages
maximises, `θ i` being the path that stage one predicts for item `i`. -/
noncomputable def jointTwoStage {ι κ μ ρ Λ ζ I : Type*} [Fintype ι] [Fintype κ] [Fintype Λ]
    [Fintype ζ] [Fintype I] (w : JointWay) (d : I → JointItem ι κ μ ρ Λ ζ ο) (θ : I → ι → ℝ)
    (p : JointParameters ι κ μ ρ Λ ζ ο) : ℝ≥0∞ :=
  ∏ i, ENNReal.ofReal (jointLifeTerm w p.scale p.shape (jointExponent p (d i) (θ i)) (d i).life)
    / ENNReal.ofReal
      (jointInData w p.scale p.shape (jointExponent p (d i) (θ i)) (d i).entry (d i).untl)

/-! ### One mode's hazard falls -/

section Falls

variable {A B A' B' : ο → ℝ} {E E' : ο → ℝ → ℝ} {o : ο} {r : ℝ} {w : JointWay}

theorem surv_falls
    (hc : ∀ q t, 0 ≤ t → jointCum w (A' q) (B' q) (E' q) t
      = (if q = o then r else 1) * jointCum w (A q) (B q) (E q) t) {t : ℝ} (ht : 0 ≤ t) :
    jointSurv w A' B' E' t
      = jointSurv w A B E t * Real.exp ((1 - r) * jointCum w (A o) (B o) (E o) t) := by
  rw [jointSurv, jointSurv, ← Real.exp_add]
  congr 1
  have h : ∑ q, jointCum w (A' q) (B' q) (E' q) t = ∑ q, jointCum w (A q) (B q) (E q) t
      + (r - 1) * jointCum w (A o) (B o) (E o) t := by
    have h1 : ∀ q, jointCum w (A' q) (B' q) (E' q) t = jointCum w (A q) (B q) (E q) t
        + if q = o then (r - 1) * jointCum w (A q) (B q) (E q) t else 0 := by
      intro q
      rw [hc q t ht]
      split_ifs <;> ring
    simp only [h1, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  rw [h]; ring

omit [DecidableEq ο] in
/-- Where the hazard stays, so does what a life adds. -/
theorem life_stays
    (hc : ∀ q t, 0 ≤ t → jointCum w (A' q) (B' q) (E' q) t = jointCum w (A q) (B q) (E q) t)
    (hh : ∀ q t, 0 ≤ t → jointHaz w (A' q) (B' q) (E' q) t = jointHaz w (A q) (B q) (E q) t)
    {life : JointLife ο} (hl : LifeSound life) :
    jointLifeTerm w A' B' E' life = jointLifeTerm w A B E life := by
  have hs : ∀ t, 0 ≤ t → jointSurv w A' B' E' t = jointSurv w A B E t := fun t ht => by
    simp only [jointSurv, hc _ t ht]
  cases life with
  | running s => exact hs s hl
  | failed t m =>
    have ht : 0 ≤ t := (show 0 < t from hl).le
    cases m <;> simp only [jointLifeTerm, hh _ t ht, hs t ht]
  | between l u m =>
    have h0 : 0 ≤ l := hl.1
    have hlu : l < u := hl.2
    cases m with
    | none => simp only [jointLifeTerm, hs l h0, hs u (h0.trans hlu.le)]
    | some m =>
      refine intervalIntegral.integral_congr fun x hx => ?_
      rw [uIcc_of_le hlu.le] at hx
      have hx0 := h0.trans hx.1
      simp only [hh m x hx0, hs x hx0]

/-- Where one mode's hazard falls, what a life adds that did not end by it rises. -/
theorem life_rises (hA : ∀ q, 0 < A q) (hB : ∀ q, 0 < B q) (hE : ∀ q, Tame (E q))
    (hA' : ∀ q, 0 < A' q) (hB' : ∀ q, 0 < B' q) (hE' : ∀ q, Tame (E' q)) (hr : r < 1)
    (hc : ∀ q t, 0 ≤ t → jointCum w (A' q) (B' q) (E' q) t
      = (if q = o then r else 1) * jointCum w (A q) (B q) (E q) t)
    (hh : ∀ q t, 0 ≤ t → jointHaz w (A' q) (B' q) (E' q) t
      = (if q = o then r else 1) * jointHaz w (A q) (B q) (E q) t)
    {life : JointLife ο} (hl : LifeSound life) (hm : ¬ MayBe o life) :
    jointLifeTerm w A B E life ≤ jointLifeTerm w A' B' E' life ∧
      (life ≠ .running 0 → jointLifeTerm w A B E life < jointLifeTerm w A' B' E' life) := by
  have hle : ∀ t, 0 ≤ t → jointSurv w A B E t ≤ jointSurv w A' B' E' t := fun t ht => by
    rw [surv_falls hc ht]
    refine le_mul_of_one_le_right (jointSurv_pos _ _ _ _ _).le (Real.one_le_exp ?_)
    exact mul_nonneg (by linarith) (jointCum_nonneg w (hA o) (hB o) _ ht)
  have hlt : ∀ t, 0 < t → jointSurv w A B E t < jointSurv w A' B' E' t := fun t ht => by
    rw [surv_falls hc ht.le]
    refine lt_mul_of_one_lt_right (jointSurv_pos _ _ _ _ _) (Real.one_lt_exp_iff.2 ?_)
    exact mul_pos (by linarith) (jointCum_pos w (hA o) (hB o) (hE o) ht)
  cases life with
  | running s =>
    refine ⟨hle s hl, fun h => hlt s (lt_of_le_of_ne hl ?_)⟩
    rintro rfl; exact h rfl
  | failed t m =>
    have ht : 0 < t := hl
    cases m with
    | none => exact absurd (Or.inl rfl) hm
    | some q =>
      have hq : q ≠ o := fun h => hm (Or.inr (by rw [h]))
      have h1 : jointLifeTerm w A B E (.failed t (some q))
          < jointLifeTerm w A' B' E' (.failed t (some q)) := by
        simp only [jointLifeTerm, hh q t ht.le, hq, ite_false, one_mul]
        exact mul_lt_mul_of_pos_left (hlt t ht) (jointHaz_pos w (hA q) (hB q) (hE q) ht)
      exact ⟨h1.le, fun _ => h1⟩
  | between l u m =>
    have h0 : 0 ≤ l := hl.1
    have hlu : l < u := hl.2
    cases m with
    | none => exact absurd (Or.inl rfl) hm
    | some q =>
      have hq : q ≠ o := fun h => hm (Or.inr (by rw [h]))
      have h1 : jointLifeTerm w A B E (.between l u (some q))
          < jointLifeTerm w A' B' E' (.between l u (some q)) := by
        have i1 := part_ii w hA hB hE q h0 hlu.le
        have i2 := part_ii w hA' hB' hE' q h0 hlu.le
        rw [← sub_pos]
        simp only [jointLifeTerm]
        rw [← intervalIntegral.integral_sub i2 i1]
        refine intervalIntegral.intervalIntegral_pos_of_pos_on (i2.sub i1) (fun x hx => ?_) hlu
        have hx0 : 0 < x := h0.trans_lt hx.1
        simp only [hh q x hx0.le, hq, ite_false, one_mul]
        exact sub_pos.2
          (mul_lt_mul_of_pos_left (hlt x hx0) (jointHaz_pos w (hA q) (hB q) (hE q) hx0))
      exact ⟨h1.le, fun _ => h1⟩

end Falls

/-! ### A product of integrals rises with one factor -/

theorem prod_lt_of_le {I : Type*} [Fintype I] [DecidableEq I] {a b : I → ℝ≥0∞}
    (h0 : ∀ i, a i ≠ 0) (hf : ∏ i, a i < ⊤) (hle : ∀ i, a i ≤ b i) (hlt : ∃ i, a i ≠ ⊤ → a i < b i) :
    ∏ i, a i < ∏ i, b i := by
  obtain ⟨i, hi⟩ := hlt
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i)] at hf ⊢
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
  have h1 : ∏ j ∈ Finset.univ.erase i, a j ≠ 0 := Finset.prod_ne_zero_iff.2 fun j _ => h0 j
  have h2 : ∏ j ∈ Finset.univ.erase i, a j ≠ ⊤ := fun h => by
    rw [h, ENNReal.mul_top (h0 i)] at hf; exact lt_irrefl _ hf
  have h3 : a i ≠ ⊤ := fun h => by rw [h, ENNReal.top_mul h1] at hf; exact lt_irrefl _ hf
  calc a i * ∏ j ∈ Finset.univ.erase i, a j < b i * ∏ j ∈ Finset.univ.erase i, a j :=
        ENNReal.mul_lt_mul_left h1 h2 (hi h3)
    _ ≤ _ := by gcongr with j _; exact hle j

theorem integral_rises {Θ : Type*} [MeasurableSpace Θ] {P : Measure Θ} [NeZero P] {f g : Θ → ℝ}
    (hf : Measurable f) (hg : Measurable g) (h0 : ∀ θ, 0 < f θ) :
    ((∫⁻ θ, ENNReal.ofReal (f θ) ∂P) ≠ 0) ∧
    ((∀ θ, f θ < g θ) → (∫⁻ θ, ENNReal.ofReal (f θ) ∂P) ≠ ⊤ →
      ∫⁻ θ, ENNReal.ofReal (f θ) ∂P < ∫⁻ θ, ENNReal.ofReal (g θ) ∂P) := by
  constructor
  · rw [Ne, lintegral_eq_zero_iff hf.ennreal_ofReal]
    intro h
    have : ∀ᵐ θ ∂P, False := h.mono fun θ hθ => by
      simp only [Pi.zero_apply, ENNReal.ofReal_eq_zero] at hθ
      exact absurd (h0 θ) (not_lt.2 hθ)
    exact NeZero.ne P (by simpa using this)
  · intro hlt hfin
    exact lintegral_strict_mono (NeZero.ne P) hg.ennreal_ofReal.aemeasurable hfin
      (Filter.Eventually.of_forall fun θ =>
        (ENNReal.ofReal_lt_ofReal_iff ((h0 θ).trans (hlt θ))).2 (hlt θ))

/-! ### The way -/

variable {ι κ μ ρ Λ ζ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ]

/-- How far the exponent moves the log of the hazard: once, or `β` times on a clock; so what it is
to be moved by for the same change. -/
def pace : JointWay → ℝ → ℝ
  | .hazard, β => β
  | .clock, _ => 1

/-- The parameters with the log of mode `o`'s hazard moved by a multiple of `d₀ + δ ⬝ z`. -/
noncomputable def turned (w : JointWay) (p : JointParameters ι κ μ ρ Λ ζ ο) (o : ο) (d₀ : ℝ)
    (δ : ζ → ℝ) : JointParameters ι κ μ ρ Λ ζ ο :=
  { p with
    scale := Function.update p.scale o (p.scale o * Real.exp (-d₀))
    effect := Function.update p.effect o (p.effect o + pace w (p.shape o) • δ) }

variable {w : JointWay} {p : JointParameters ι κ μ ρ Λ ζ ο} {o : ο} {d₀ : ℝ} {δ : ζ → ℝ}

omit [Fintype ο] [DecidableEq ι] [Fintype ρ] in
theorem turned_exponent (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) (t : ℝ) :
    jointExponent (turned w p o d₀ δ) i θ o t = jointExponent p i θ o t + pace w (p.shape o) * dotProduct δ i.covariate := by
  simp only [jointExponent, turned, Function.update_self, add_dotProduct, smul_dotProduct,
    smul_eq_mul]
  ring

omit [Fintype ο] [DecidableEq ι] [Fintype ρ] in
theorem turned_other {q : ο} (hq : q ≠ o) (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) :
    jointExponent (turned w p o d₀ δ) i θ q = jointExponent p i θ q := by
  funext t
  simp only [jointExponent, turned, Function.update_of_ne hq]

omit [Fintype ο] [DecidableEq ι] [Fintype ρ] [Fintype ι] [Fintype κ] [Fintype Λ] [Fintype ζ] in
theorem turned_scale (hp : ∀ q, 0 < p.scale q) (q : ο) :
    0 < (turned w p o d₀ δ).scale q := by
  by_cases h : q = o
  · subst h; simp only [turned, Function.update_self]; exact mul_pos (hp _) (Real.exp_pos _)
  · simp only [turned, Function.update_of_ne h]; exact hp q

omit [Fintype ο] [DecidableEq ι] [Fintype ρ] in
theorem turned_cum_haz (hp : ∀ q, 0 < p.scale q) (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) (q : ο)
    (t : ℝ) (ht : 0 ≤ t) :
    jointCum w ((turned w p o d₀ δ).scale q) ((turned w p o d₀ δ).shape q)
        (jointExponent (turned w p o d₀ δ) i θ q) t
      = (if q = o then Real.exp (p.shape o * (d₀ + dotProduct δ i.covariate)) else 1)
        * jointCum w (p.scale q) (p.shape q) (jointExponent p i θ q) t ∧
    jointHaz w ((turned w p o d₀ δ).scale q) ((turned w p o d₀ δ).shape q)
        (jointExponent (turned w p o d₀ δ) i θ q) t
      = (if q = o then Real.exp (p.shape o * (d₀ + dotProduct δ i.covariate)) else 1)
        * jointHaz w (p.scale q) (p.shape q) (jointExponent p i θ q) t := by
  by_cases h : q = o
  swap
  · rw [turned_other h]
    simp [turned, h]
  subst h
  have hα := hp q
  set β := p.shape q
  set α := p.scale q
  set x := dotProduct δ i.covariate
  have hs : (turned w p q d₀ δ).scale q = α * Real.exp (-d₀) := by
    simp [turned, α]
  have hsh : (turned w p q d₀ δ).shape q = β := rfl
  rw [hs, hsh, ite_eq_left rfl]
  have hpow : (α * Real.exp (-d₀)) ^ (-β) = α ^ (-β) * Real.exp (β * d₀) := by
    rw [Real.mul_rpow hα.le (Real.exp_pos _).le, ← Real.exp_mul]
    congr 2; ring
  cases w
  · have he : ∀ y, Real.exp (jointExponent (turned .hazard p q d₀ δ) i θ q y)
        = Real.exp (jointExponent p i θ q y) * Real.exp (β * x) := fun y => by
      rw [turned_exponent, Real.exp_add, pace]
    have hx : Real.exp (β * (d₀ + x)) = Real.exp (β * d₀) * Real.exp (β * x) := by
      rw [← Real.exp_add]; congr 1; ring
    simp only [jointCum, jointHaz, he, hpow, hx]
    refine ⟨?_, by ring⟩
    rw [← intervalIntegral.integral_const_mul]
    congr 1
    funext y
    ring
  · have he : ∀ y, Real.exp (jointExponent (turned .clock p q d₀ δ) i θ q y)
        = Real.exp x * Real.exp (jointExponent p i θ q y) := fun y => by
      rw [turned_exponent, pace, one_mul, Real.exp_add, mul_comm]
    have hU : 0 ≤ ∫ y in (0 : ℝ)..t, Real.exp (jointExponent p i θ q y) := used_nonneg ht
    simp only [jointCum, jointHaz, he, hpow, intervalIntegral.integral_const_mul]
    set U := ∫ y in (0 : ℝ)..t, Real.exp (jointExponent p i θ q y)
    constructor
    · have h1 : Real.exp x * U / (α * Real.exp (-d₀)) = Real.exp (d₀ + x) * (U / α) := by
        rw [Real.exp_neg, Real.exp_add]; field_simp
      rw [h1, Real.mul_rpow (Real.exp_pos _).le (by positivity), ← Real.exp_mul]
      congr 2; ring
    · rw [Real.mul_rpow (Real.exp_pos _).le hU, ← Real.exp_mul]
      have h2 : Real.exp (β * (d₀ + x))
          = Real.exp (β * d₀) * (Real.exp (x * (β - 1)) * Real.exp x) := by
        rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
      rw [h2]; ring

omit [DecidableEq ι] [Fintype ρ] in
/-- On every path what the item's life adds does not fall, and rises where the item counts for it. -/
theorem turned_life [Nonempty ο] (hp : p.Valid) {i : JointItem ι κ μ ρ Λ ζ ο} (hi : i.Sound)
    (hst : JointItem.Steady i) (hf : MayBe o i.life → d₀ + dotProduct δ i.covariate = 0)
    (hr : ¬ MayBe o i.life → d₀ + dotProduct δ i.covariate ≤ 0) (θ : ι → ℝ) :
    jointLifeTerm w p.scale p.shape (jointExponent p i θ) i.life
        ≤ jointLifeTerm w (turned w p o d₀ δ).scale (turned w p o d₀ δ).shape
          (jointExponent (turned w p o d₀ δ) i θ) i.life ∧
      (d₀ + dotProduct δ i.covariate < 0 → i.life ≠ .running 0 →
        jointLifeTerm w p.scale p.shape (jointExponent p i θ) i.life
          < jointLifeTerm w (turned w p o d₀ δ).scale (turned w p o d₀ δ).shape
            (jointExponent (turned w p o d₀ δ) i θ) i.life) := by
  have hle : d₀ + dotProduct δ i.covariate ≤ 0 := by
    by_cases h : MayBe o i.life
    · exact (hf h).le
    · exact hr h
  have hk := fun q t ht => turned_cum_haz (w := w) (o := o) (d₀ := d₀) (δ := δ) hp.scale i θ q t ht
  rcases hle.eq_or_lt with h | h
  · refine ⟨le_of_eq (life_stays (fun q t ht => ?_) (fun q t ht => ?_) hi.life).symm,
      fun h' => absurd h' (by rw [h]; exact lt_irrefl _)⟩
    · rw [(hk q t ht).1, h]; simp
    · rw [(hk q t ht).2, h]; simp
  · have hm : ¬ MayBe o i.life := fun hm => h.ne (hf hm)
    have h1 := life_rises (o := o) hp.scale hp.shape (Steady.tame hst p θ)
      (turned_scale (w := w) (d₀ := d₀) (δ := δ) hp.scale) (hp.shape)
      (Steady.tame hst (turned w p o d₀ δ) θ)
      (Real.exp_lt_one_iff.2 (mul_neg_of_pos_of_neg (hp.shape o) h))
      (fun q t ht => (hk q t ht).1) (fun q t ht => (hk q t ht).2) hi.life hm
    exact ⟨h1.1, fun _ h2 => h1.2 h2⟩

omit [DecidableEq ο] [DecidableEq ι] [Fintype ρ] in
theorem chance_whole (hp : p.Valid) {i : JointItem ι κ μ ρ Λ ζ ο} (he : i.entry = 0)
    (hu : i.untl = none) (θ : ι → ℝ) :
    jointInData w p.scale p.shape (jointExponent p i θ) i.entry i.untl = 1 := by
  rw [he, hu]
  simp [jointInData, jointSurv, jointCum_zero w (hp.shape _)]

/-- **Theorem 19 (a)** of degradation_joint.rst. (None: separation.) Without late entry or truncation:
if some `d₀ + δ ⬝ z` is 0 for every item that failed by mode `o` or by a mode not known, at a known
age, in an interval or by an age, at most 0 for all others and below 0 for one (which was seen past
the age 0), no parameters are the best ones: wherever `L` is finite some others have a higher `L`.
The others differ in mode `o`'s level and coefficients only. -/
theorem joint_none_separated {I : Type*} [Fintype I] [Nonempty ο] (w : JointWay)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (he : ∀ i, (d i).entry = 0) (hu : ∀ i, (d i).untl = none) (o : ο) (d₀ : ℝ) (δ : ζ → ℝ)
    (hf : ∀ i, MayBe o (d i).life → d₀ + dotProduct δ (d i).covariate = 0)
    (hr : ∀ i, ¬ MayBe o (d i).life → d₀ + dotProduct δ (d i).covariate ≤ 0)
    (hs : ∃ i, d₀ + dotProduct δ (d i).covariate < 0 ∧ (d i).life ≠ .running 0)
    {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid) (hfin : jointLikelihood w d p < ⊤) :
    (turned w p o d₀ δ).Valid ∧
      jointLikelihood w d p < jointLikelihood w d (turned w p o d₀ δ) := by
  classical
  have hq : (turned w p o d₀ δ).Valid :=
    ⟨hp.cov, hp.noise, turned_scale hp.scale, hp.shape⟩
  refine ⟨hq, ?_⟩
  have hone : ∀ {p' : JointParameters ι κ μ ρ Λ ζ ο}, p'.Valid →
      jointLikelihood w d p' = ∏ i, jointSeen w p' (d i) := fun {p'} hp' => by
    refine Finset.prod_congr rfl fun i _ => ?_
    have : jointChance w p' (d i) = 1 := by
      simp [jointChance, chance_whole hp' (he i) (hu i)]
    rw [this, div_one]
  rw [hone hp] at hfin ⊢
  rw [hone hq]
  have hread : ∀ i, jointReadings (turned w p o d₀ δ) (d i) = jointReadings p (d i) := fun _ => rfl
  have hmeas : ∀ (p' : JointParameters ι κ μ ρ Λ ζ ο) i, Measurable fun θ : EuclideanSpace ℝ ι =>
      jointReadings p' (d i) θ
        * jointLifeTerm w p'.scale p'.shape (jointExponent p' (d i) θ) (d i).life := fun p' i =>
    ((jointReadings_meas p' (d i)).comp (by fun_prop)).mul
      ((jointLifeTerm_meas w (fun o => Steady.exponent_meas₂ (hst i) p' o) _).comp (by fun_prop))
  have hpos : ∀ i (θ : EuclideanSpace ℝ ι), 0 < jointReadings p (d i) θ
      * jointLifeTerm w p.scale p.shape (jointExponent p (d i) θ) (d i).life := fun i θ =>
    mul_pos (jointReadings_pos hp.noise _ _)
      (jointLifeTerm_pos w hp.scale hp.shape (Steady.tame (hst i) p θ) (hd i).life)
  have hpaths : ∀ i, jointPaths (turned w p o d₀ δ) (d i) = jointPaths p (d i) := fun _ => rfl
  refine prod_lt_of_le (fun i => (integral_rises (hmeas p i) (hmeas p i) (hpos i)).1) hfin
    (fun i => ?_) ?_
  · unfold jointSeen
    rw [hpaths, hread]
    refine lintegral_mono fun θ => ENNReal.ofReal_le_ofReal ?_
    exact mul_le_mul_of_nonneg_left (turned_life hp (hd i) (hst i) (hf i) (hr i) _).1
      (jointReadings_pos hp.noise _ _).le
  · obtain ⟨i, h1, h2⟩ := hs
    refine ⟨i, ?_⟩
    refine (integral_rises (hmeas p i) (hmeas (turned w p o d₀ δ) i) (hpos i)).2 fun θ => ?_
    rw [hread]
    exact mul_lt_mul_of_pos_left ((turned_life hp (hd i) (hst i) (hf i) (hr i) _).2 h1 h2)
      (jointReadings_pos hp.noise _ _)

/-- **Under Theorem 19 (two stages)** of degradation_joint.rst. (a) holds for the likelihood of the
lives, each given the path that stage one predicts. -/
theorem joint_two_stage_none_separated {I : Type*} [Fintype I] [Nonempty ο] (w : JointWay)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (he : ∀ i, (d i).entry = 0) (hu : ∀ i, (d i).untl = none) (o : ο) (d₀ : ℝ) (δ : ζ → ℝ)
    (hf : ∀ i, MayBe o (d i).life → d₀ + dotProduct δ (d i).covariate = 0)
    (hr : ∀ i, ¬ MayBe o (d i).life → d₀ + dotProduct δ (d i).covariate ≤ 0)
    (hs : ∃ i, d₀ + dotProduct δ (d i).covariate < 0 ∧ (d i).life ≠ .running 0)
    (θ : I → ι → ℝ) {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid) :
    (turned w p o d₀ δ).Valid ∧
      jointTwoStage w d θ p < jointTwoStage w d θ (turned w p o d₀ δ) := by
  classical
  have hq : (turned w p o d₀ δ).Valid :=
    ⟨hp.cov, hp.noise, turned_scale hp.scale, hp.shape⟩
  refine ⟨hq, ?_⟩
  simp only [jointTwoStage, chance_whole hp (he _) (hu _), chance_whole hq (he _) (hu _),
    ENNReal.ofReal_one, div_one]
  have hpos : ∀ i, 0 < jointLifeTerm w p.scale p.shape (jointExponent p (d i) (θ i)) (d i).life :=
    fun i => jointLifeTerm_pos w hp.scale hp.shape (Steady.tame (hst i) p _) (hd i).life
  refine prod_lt_of_le (fun i => (ENNReal.ofReal_pos.2 (hpos i)).ne')
    (ENNReal.prod_lt_top fun i _ => ENNReal.ofReal_lt_top) (fun i => ENNReal.ofReal_le_ofReal
      (turned_life hp (hd i) (hst i) (hf i) (hr i) _).1) ?_
  obtain ⟨i, h1, h2⟩ := hs
  have h3 := (turned_life (w := w) hp (hd i) (hst i) (hf i) (hr i) (θ i)).2 h1 h2
  exact ⟨i, fun _ => (ENNReal.ofReal_lt_ofReal_iff ((hpos i).trans h3)).2 h3⟩

#print axioms joint_none_separated
#print axioms joint_two_stage_none_separated

end Surpyval.DegradationJointSeparation
