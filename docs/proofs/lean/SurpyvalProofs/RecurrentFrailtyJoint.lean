import SurpyvalProofs.RecurrentFrailtyMix
import SurpyvalProofs.RecurrentFrailtyNestedLarge

/-!
# The joint frailty of recurrent events and a terminal event

The model of `JointFrailty` in `recurrent_frailty.rst`, where every unit is watched from age 0 to its
terminal event: its likelihood (`Joint.lik`), the same in the parameters of the proof of Theorem 23, which has
values at the limits too (`Joint.ext`), and that the points as good as a given height are bounded.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyBest
open Surpyval.RecurrentFrailtyGumbel Surpyval.RecurrentFrailtyMix Surpyval.RecurrentFrailtyNestedLarge

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyJoint

/-- The data: the log `y g` of the age of the terminal event of the unit `g`, and the recurrent event `f`, of
the unit `at f`, at the log age `v f`. -/
structure Joint (γ F : Type*) where
  y : γ → ℝ
  «at» : F → γ
  v : F → ℝ
  inside : ∀ f, v f ≤ y («at» f)

variable {γ F : Type*} [Fintype γ] [Fintype F] [DecidableEq γ]

namespace Joint
variable (D : Joint γ F)

/-- The number of recurrent events of a unit. -/
def num (g : γ) : ℕ := (Finset.univ.filter fun f : F => D.at f = g).card

/-- The sum over a unit's events of the log of the intensity `exp (a + b v)`. -/
noncomputable def start (a b : ℝ) (g : γ) : ℝ := ∑ f with D.at f = g, (a + b * D.v f)

/-- The log of a unit's integrated intensity, at a frailty of 1. -/
noncomputable def logA (a b : ℝ) (g : γ) : ℝ := a + b * D.y g - log b

/-- The likelihood of a unit's recurrent events at the log `w` of its frailty: `R_g(w)` of the page. -/
noncomputable def own (a b : ℝ) (g : γ) (w : ℝ) : ℝ := exp (D.start a b g + D.num g * w - exp (D.logA a b g + w))

/-- The log-likelihood per unit of log age. The recurrent events have the intensity `exp (a + b v + w)` per
unit of log age, and the terminal event the hazard `k exp (k (v - c) + α w)`; `w` is Normal with mean 0 and
variance `θ`. (`gum x = exp (x - exp x)`, `nor` is the Normal density.) -/
noncomputable def lik (a b θ α k c : ℝ) : ℝ :=
  ∑ g, log (∫ z, nor z * D.own a b g (√θ * z) * (k * gum (k * (D.y g - c) + α * (√θ * z))))

/-- The same in the parameters of the proof, with `σ` and `ρ` of either sign, and values at `q = 0`. -/
noncomputable def ext (a b σ ρ q c : ℝ) : ℝ :=
  ∑ g, log (mix (fun z => nor z * D.own a b g (σ * z)) q ρ (D.y g - c))

/-- The recurrent events alone, as a power law with covariates `z`. -/
def alone {κ : Type*} [Fintype κ] (z : γ → κ → ℝ) : Watch (ℝ × ℝ × (κ → ℝ)) γ γ F :=
  shared True z (fun _ => none) D.y id D.at D.v (fun h => absurd trivial h) (fun _ _ h => by simp at h)
    fun f => ⟨D.inside f, fun _ h => by simp at h⟩

/-- With the covariate `y g`. -/
def withEnd : Watch (ℝ × ℝ × (Unit → ℝ)) γ γ F := D.alone fun g _ => D.y g

/-- With no covariate. -/
def bare : Watch (ℝ × ℝ × (Empty → ℝ)) γ γ F := D.alone fun _ => Empty.elim

end Joint

variable (D : Joint γ F)

/-! ## The recurrent events alone -/

section alone
variable {κ : Type*} [Fintype κ] {z : γ → κ → ℝ}

lemma alone_range (φ : ℝ × ℝ × (κ → ℝ)) (hb : 0 < φ.2.1) : φ ∈ (D.alone z).range := fun i _ => by
  simpa [Joint.alone, shared] using hb

lemma range_alone [Nonempty γ] {φ : ℝ × ℝ × (κ → ℝ)} (h : φ ∈ (D.alone z).range) : 0 < φ.2.1 := by
  obtain ⟨g⟩ := ‹Nonempty γ›
  simpa [Joint.alone, shared] using h g trivial

lemma alone_area (φ : ℝ × ℝ × (κ → ℝ)) (hb : 0 < φ.2.1) (g : γ) :
    (D.alone z).area φ g = exp (D.logA φ.1 φ.2.1 g + z g ⬝ᵥ φ.2.2) := by
  have e1 : (Finset.univ.filter fun i => (D.alone z).group i = g) = {g} := by
    ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]; rfl
  have h := (piece_none (D.alone z) (alone_range D φ hb) (i := g) rfl).2
  unfold Watch.area
  rw [e1, Finset.sum_singleton, h]
  have e2 : (D.alone z).slope g φ = φ.2.1 := by simp [Joint.alone, shared]
  have e3 : (D.alone z).lin φ g ((D.alone z).hi g) = φ.1 + φ.2.1 * D.y g + z g ⬝ᵥ φ.2.2 := by
    simp [Watch.lin, Joint.alone, shared]; ring
  rw [e2, e3, Joint.logA, show φ.1 + φ.2.1 * D.y g - log φ.2.1 + z g ⬝ᵥ φ.2.2 =
    φ.1 + φ.2.1 * D.y g + z g ⬝ᵥ φ.2.2 - log φ.2.1 by ring, exp_sub, exp_log hb]

lemma alone_count (g : γ) : (D.alone z).count g = D.num g := rfl

lemma num_sum (u : γ → ℝ) : ∑ f, u (D.at f) = ∑ g, D.num g * u g :=
  RecurrentFrailtyUnbounded.sum_count (D.alone (κ := Empty) fun _ => Empty.elim) u

lemma alone_events (φ : ℝ × ℝ × (κ → ℝ)) :
    (D.alone z).events φ = ∑ g, (D.start φ.1 φ.2.1 g + D.num g * (z g ⬝ᵥ φ.2.2)) := by
  have h1 : ∀ f, (D.alone z).lin φ ((D.alone z).at f) ((D.alone z).v f) =
      (φ.1 + φ.2.1 * D.v f) + z (D.at f) ⬝ᵥ φ.2.2 := fun f => by
    simp [Watch.lin, Joint.alone, shared]; ring
  unfold Watch.events
  simp only [h1, Finset.sum_add_distrib]
  rw [num_sum D fun g => z g ⬝ᵥ φ.2.2]
  simp only [Joint.start]
  rw [Finset.sum_fiberwise]
  simp only [Finset.sum_add_distrib]

lemma alone_fresh : Fresh (D.alone z) := fun i _ => ⟨i, rfl, rfl⟩

lemma alone_early (he : ∃ f, D.v f < D.y (D.at f)) : Early (D.alone z) := by
  obtain ⟨f, hf⟩ := he
  exact fun _ => Or.inr ⟨f, rfl, before_own _ hf⟩

end alone

/-- With no direction for the covariate `y` there is none without it. -/
lemma bare_direction (hn : ∀ x, ¬ D.withEnd.Direction x) : ∀ x, ¬ D.bare.Direction x := by
  rintro x ⟨h0, h1, h2⟩
  have e : ∀ g v, D.withEnd.lin (x.1, x.2.1, 0) g v = D.bare.lin x g v := fun g v => by
    simp [Watch.lin, Joint.withEnd, Joint.bare, Joint.alone, shared, dotProduct]
  refine hn (x.1, x.2.1, 0) ⟨fun h => h0 ?_, fun f => (e _ _).trans (h1 f), fun i v hv => (e i v).trans_le (h2 i v hv)⟩
  have a := congrArg (fun p => p.1) h
  have b := congrArg (fun p => p.2.1) h
  exact Prod.ext a (Prod.ext b (Subsingleton.elim _ _))

/-! ## A unit's events, given its frailty -/

lemma own_pos (a b : ℝ) (g : γ) (w : ℝ) : 0 < D.own a b g w := exp_pos _

lemma own_continuous (a b : ℝ) (g : γ) : Continuous (D.own a b g) := by unfold Joint.own; fun_prop

lemma own_le (a b : ℝ) (g : γ) (w : ℝ) :
    D.own a b g w ≤ exp (D.start a b g - D.num g * D.logA a b g + RecurrentFrailtyNestedLarge.alone (D.num g)) := by
  have h := pow_exp_le_alone (D.num g) (exp_pos (D.logA a b g + w))
  rw [← exp_natCast_mul, ← exp_add, exp_le_exp] at h
  exact exp_le_exp.2 (by linarith)

/-- A number for `x ^ m exp (-x)`, `m ≤ n + 1`. -/
noncomputable def big (N : ℕ) : ℝ := 1 + (N + 1).factorial

lemma big_pos (N : ℕ) : 1 ≤ big N := by unfold big; have : (0 : ℝ) ≤ (N + 1).factorial := by positivity
                                        linarith

lemma own_shift (a b : ℝ) (g : γ) {m : ℝ} (hm : 0 ≤ m) (hm1 : m ≤ D.num g + 1) (w : ℝ) :
    D.own a b g w ≤ big (Fintype.card F) * exp (D.start a b g - m * D.logA a b g) * exp ((D.num g - m) * w) := by
  set x := exp (D.logA a b g + w) with hx
  have hx0 : 0 < x := exp_pos _
  have h1 : exp (m * (D.logA a b g + w)) * exp (-x) ≤ big (Fintype.card F) := by
    have hN : D.num g ≤ Fintype.card F := Finset.card_le_univ _
    have h2 : exp (m * (D.logA a b g + w)) ≤ 1 + x ^ (Fintype.card F + 1) := by
      rcases le_total 0 (D.logA a b g + w) with h | h
      · have h3 : m * (D.logA a b g + w) ≤ ((Fintype.card F + 1 : ℕ) : ℝ) * (D.logA a b g + w) := by
          refine mul_le_mul_of_nonneg_right (hm1.trans ?_) h
          push_cast; have : (D.num g : ℝ) ≤ Fintype.card F := by exact_mod_cast hN
          linarith
        have h4 := exp_le_exp.2 h3
        rw [exp_natCast_mul] at h4; linarith
      · have := exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos hm h)
        have : 0 < x ^ (Fintype.card F + 1) := by positivity
        linarith
    have h5 := FrailtyDefinitions.pow_mul_exp_le (Fintype.card F + 1) hx0.le one_pos
    simp only [mul_one, one_pow, div_one] at h5
    calc _ ≤ (1 + x ^ (Fintype.card F + 1)) * exp (-x) := by gcongr
      _ = exp (-x) + x ^ (Fintype.card F + 1) * exp (-x) := by ring
      _ ≤ _ := add_le_add (exp_le_one_iff.2 (by linarith)) h5
  have e : D.own a b g w = exp (D.start a b g - m * D.logA a b g) * exp ((D.num g - m) * w) *
      (exp (m * (D.logA a b g + w)) * exp (-x)) := by
    rw [Joint.own, ← hx, ← exp_add, ← exp_add, ← exp_add]; ring_nf
  rw [e]
  calc _ ≤ exp (D.start a b g - m * D.logA a b g) * exp ((D.num g - m) * w) * big (Fintype.card F) := by gcongr
    _ = _ := by ring

/-- What is integrated over `z`. -/
noncomputable def body (a b σ : ℝ) (g : γ) (z : ℝ) : ℝ := nor z * D.own a b g (σ * z)

lemma body_pos (a b σ : ℝ) (g : γ) (z : ℝ) : 0 < body D a b σ g z := mul_pos (nor_pos _) (own_pos D _ _ _ _)

lemma body_continuous (a b σ : ℝ) (g : γ) : Continuous (body D a b σ g) := by
  have := nor_continuous; have := own_continuous D a b g
  unfold body; fun_prop

/-- The bound of a unit's events. -/
noncomputable def height (a b : ℝ) (g : γ) : ℝ :=
  exp (D.start a b g - D.num g * D.logA a b g + RecurrentFrailtyNestedLarge.alone (D.num g))

lemma body_le (a b σ : ℝ) (g : γ) (z : ℝ) : body D a b σ g z ≤ height D a b g * exp (-|z|) := by
  unfold body
  rw [mul_comm]
  exact mul_le_mul (own_le D a b g _) (nor_le z) (nor_pos z).le (exp_pos _).le

lemma body_bound (a b σ : ℝ) (g : γ) (z : ℝ) : body D a b σ g z ≤ height D a b g :=
  (body_le D a b σ g z).trans (mul_le_of_le_one_right (exp_pos _).le (exp_le_one_iff.2 (by simp)))

lemma body_integrable (a b σ : ℝ) (g : γ) : Integrable (body D a b σ g) :=
  ((exp_abs_integrable one_pos).const_mul (height D a b g)).mono' (body_continuous D a b σ g).aestronglyMeasurable
    (ae_of_all _ fun z => by rw [Real.norm_of_nonneg (body_pos D a b σ g z).le]; simpa using body_le D a b σ g z)

lemma ext_eq (a b σ ρ q c : ℝ) : D.ext a b σ ρ q c = ∑ g, log (mix (body D a b σ g) q ρ (D.y g - c)) := rfl

lemma unit_pos (a b σ : ℝ) {ρ q : ℝ} (c : ℝ) (hq : 0 ≤ q) (hqρ : q ≠ 0 ∨ ρ ≠ 0) (g : γ) :
    0 < mix (body D a b σ g) q ρ (D.y g - c) :=
  mix_pos (body_continuous D a b σ g) (body_pos D a b σ g) (body_bound D a b σ g) (body_integrable D a b σ g) hq hqρ

/-! ## The two sets of parameters -/

lemma lik_eq_ext (a b θ α c : ℝ) {k : ℝ} (hk : 0 < k) :
    D.lik a b θ α k c = D.ext a b (√θ) (α * √θ / k) (1 / k) c := by
  unfold Joint.lik Joint.ext
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [mix_left (by positivity)]
  congr 2; ext z
  have e : (D.y g - c + α * √θ / k * z) / (1 / k) = k * (D.y g - c) + α * (√θ * z) := by field_simp
  rw [e]; field_simp

lemma body_neg (a b σ : ℝ) (g : γ) : body D a b (-σ) g = fun z => body D a b σ g (-z) := by
  ext z
  unfold body
  rw [show nor (-z) = nor z by simp [nor], show -σ * z = σ * -z by ring]

lemma ext_neg (a b σ ρ q c : ℝ) : D.ext a b (-σ) (-ρ) q c = D.ext a b σ ρ q c := by
  rw [ext_eq, ext_eq]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [body_neg, mix_neg (body D a b σ g) q ρ (D.y g - c)]

/-- Off the limits it is a point of the model. -/
lemma ext_eq_lik (a b σ ρ c : ℝ) {q : ℝ} (hq : 0 < q) (h : σ ≠ 0 ∨ ρ = 0) :
    ∃ θ α, 0 ≤ θ ∧ D.ext a b σ ρ q c = D.lik a b θ α (1 / q) c := by
  have key : ∀ σ ρ : ℝ, 0 ≤ σ → (σ ≠ 0 ∨ ρ = 0) → ∃ θ α, 0 ≤ θ ∧ D.ext a b σ ρ q c = D.lik a b θ α (1 / q) c := by
    intro σ ρ hσ h
    refine ⟨σ ^ 2, ρ / (q * σ), by positivity, ?_⟩
    rw [lik_eq_ext D _ _ _ _ _ (by positivity), sqrt_sq hσ, one_div_one_div]
    congr 1
    rcases h with h | h
    · field_simp
    · rw [h]; simp
  rcases le_total 0 σ with hσ | hσ
  · exact key σ ρ hσ h
  · obtain ⟨θ, α, h1, h2⟩ := key (-σ) (-ρ) (by linarith) (h.imp neg_ne_zero.2 fun h => by rw [h, neg_zero])
    exact ⟨θ, α, h1, by rw [← h2, ext_neg]⟩

/-! ## The points as good as a height are bounded -/

/-- The scale and the distance are bounded where a likelihood of this form is not low. -/
lemma scale_bounded {G Δ : ℝ} (hG : 0 < G) (hΔ : 0 < Δ) (C : ℝ) : ∃ ε₁ ε₂ T, 0 < ε₁ ∧ 0 < ε₂ ∧
    ∀ ε S, 0 < ε → Δ ≤ S → 0 ≤ C - G * log ε - S / (2 * ε) → ε₁ ≤ ε ∧ ε ≤ ε₂ ∧ S ≤ T := by
  set X := (Δ / 4 + G * |log (G / (Δ / 4))| + |C|) / (Δ / 4) + 1 with hX
  have hX0 : 0 < X := by positivity
  have hX1 : 1 ≤ X := by
    have : 0 ≤ (Δ / 4 + G * |log (G / (Δ / 4))| + |C|) / (Δ / 4) := by positivity
    linarith
  set U := exp (C / G) with hU
  refine ⟨1 / X, U, 2 * U * (|C| + G * log X), by positivity, exp_pos _, fun ε S hε hS h => ?_⟩
  have hS0 : 0 ≤ S / (2 * ε) := div_nonneg (hΔ.le.trans hS) (by positivity)
  have h2 : 1 / ε ≤ X := by
    have h3 := log_line hG (show 0 < Δ / 4 by positivity) (show 0 ≤ 1 / ε by positivity)
    have h4 : log (1 / ε) ≤ log (1 + 1 / ε) := log_le_log (by positivity) (by linarith)
    rw [one_div, log_inv, ← one_div] at h4
    have h5 := mul_le_mul_of_nonneg_left h4 hG.le
    have h6 : Δ / (2 * ε) ≤ S / (2 * ε) := by gcongr
    have h7 : Δ / (2 * ε) = Δ / 4 * (1 / ε) + Δ / 4 * (1 / ε) := by field_simp; norm_num
    have h9 : 1 / ε ≤ (Δ / 4 + G * |log (G / (Δ / 4))| + |C|) / (Δ / 4) := by
      rw [le_div_iff₀ (by positivity)]; have := le_abs_self C; linarith
    linarith
  have h3 : 1 / X ≤ ε := by
    rw [div_le_iff₀ hX0]; rw [div_le_iff₀ hε] at h2; linarith
  have h4 : ε ≤ U := by rw [hU, ← log_le_iff_le_exp hε, le_div_iff₀ hG]; linarith
  refine ⟨h3, h4, ?_⟩
  have h5 : -log ε ≤ log X := by
    have := log_le_log (by positivity) h3
    rw [one_div, log_inv] at this; linarith
  have h6 : S / (2 * ε) ≤ |C| + G * log X := by
    have := mul_le_mul_of_nonneg_left h5 hG.le
    have := le_abs_self C; linarith
  rw [div_le_iff₀ (by positivity)] at h6
  have h8 : 0 ≤ |C| + G * log X := by have := log_nonneg hX1; positivity
  calc S ≤ (|C| + G * log X) * (2 * ε) := h6
    _ ≤ (|C| + G * log X) * (2 * U) := by gcongr
    _ = _ := by ring

/-- A bound for each power `m` next to `n` is a bound with the `cap` of Lemma 4. -/
lemma le_cap {x s C c l : ℝ} {n : ℕ} (hc : 0 ≤ c) (hc1 : c ≤ 1)
    (h : ∀ m : ℝ, 0 ≤ m → |m - n| ≤ c → x ≤ C + (s - m * l)) : x ≤ s + cap C c n (exp l) := by
  by_cases hn : n = 0
  · simp only [cap, hn, ite_true, log_exp]
    rcases le_total 0 l with hl | hl
    · rw [max_eq_left hl]
      have := h c hc (by simp [hn, abs_of_nonneg hc]); linarith
    · rw [max_eq_right hl]
      have := h 0 le_rfl (by simp [hn, hc]); linarith
  · have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast Nat.one_le_iff_ne_zero.2 hn
    simp only [cap, hn, ite_false, log_exp]
    rcases le_total 0 l with hl | hl
    · rw [abs_of_nonneg hl]
      have := h (n + c) (by linarith) (by simp [abs_of_nonneg hc]); linarith
    · rw [abs_of_nonpos hl]
      have := h (n - c) (by linarith) (by simp [abs_of_nonneg hc]); linarith

theorem joint_bounded (he : ∃ f, D.v f < D.y (D.at f)) (hn : ∀ x, ¬ D.withEnd.Direction x)
    (hy : ∃ g g', D.y g ≠ D.y g') (M : ℝ) : ∃ R b₀ ε₁, 0 < b₀ ∧ 0 < ε₁ ∧ ∀ a b σ ρ q c : ℝ, 0 < b → 0 ≤ q →
      (q ≠ 0 ∨ ρ ≠ 0) → M ≤ D.ext a b σ ρ q c →
        |a| ≤ R ∧ b₀ ≤ b ∧ b ≤ R ∧ |σ| ≤ R ∧ |ρ| ≤ R ∧ q ≤ R ∧ |c| ≤ R ∧ ε₁ ≤ max q |ρ| := by
  obtain ⟨g₁, g₂, hg⟩ := hy
  obtain ⟨f₀, hf₀⟩ := he
  have hne : Nonempty γ := ⟨g₁⟩
  have hG : (0 : ℝ) < Fintype.card γ := by exact_mod_cast Fintype.card_pos
  set G : ℝ := (Fintype.card γ : ℝ) with hGd
  -- the recurrent events alone
  obtain ⟨C₁, -, hC₁⟩ := recurrent_rates_bounded D.bare (alone_early D ⟨f₀, hf₀⟩)
  have rates : ∀ a b, 0 < b → ∑ g, (D.start a b g - D.num g * D.logA a b g) ≤ C₁ := fun a b hb => by
    have h := hC₁ (a, b, 0) (alone_range D _ hb)
    have e1 : D.bare.events (a, b, 0) = ∑ g, D.start a b g := by
      rw [Joint.bare, alone_events]; simp
    have e2 : ∀ g, log (D.bare.area (a, b, 0) g) = D.logA a b g := fun g => by
      rw [Joint.bare, alone_area D _ hb]; simp
    simp only [e1, e2] at h
    rw [Finset.sum_sub_distrib]; exact h
  set K := ∑ g, |RecurrentFrailtyNestedLarge.alone (D.num g)| with hK
  have hK0 : 0 ≤ K := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have heights : ∀ a b, 0 < b → ∑ g, log (height D a b g) ≤ C₁ + K := fun a b hb => by
    simp only [height, log_exp]
    rw [Finset.sum_add_distrib]
    exact add_le_add (rates a b hb) (Finset.sum_le_sum fun g _ => le_abs_self _)
  -- first the terminal events
  set Δ := |D.y g₁ - D.y g₂| with hΔd
  have hΔ : 0 < Δ := abs_pos.2 (sub_ne_zero.2 hg)
  obtain ⟨ε₁, ε₂, T, hε₁, hε₂, hscale⟩ := scale_bounded hG hΔ (C₁ + K + G * log 4 - M)
  have unit : ∀ a b σ ρ q c, 0 ≤ q → (q ≠ 0 ∨ ρ ≠ 0) → ∀ g, log (mix (body D a b σ g) q ρ (D.y g - c)) ≤
      log (height D a b g) + log 4 - log (max q |ρ|) - |D.y g - c| / (2 * max q |ρ|) := fun a b σ ρ q c hq hqρ g => by
    have hε : 0 < max q |ρ| := by
      rcases hqρ with h | h
      · exact (lt_of_le_of_ne hq h.symm).trans_le (le_max_left _ _)
      · exact (abs_pos.2 h).trans_le (le_max_right _ _)
    have h1 := log_le_log (unit_pos D a b σ c hq hqρ g) (mix_le (body_continuous D a b σ g) (fun z => (body_pos D a b σ g z).le)
      (body_le D a b σ g) (exp_pos _).le hq rfl hε (D.y g - c))
    rw [log_mul (show 0 < height D a b g from exp_pos _).ne' (by positivity), log_mul (by positivity) (exp_pos _).ne',
      log_div (by norm_num) hε.ne',
      log_exp] at h1
    linarith
  have first : ∀ a b σ ρ q c, 0 < b → 0 ≤ q → (q ≠ 0 ∨ ρ ≠ 0) → M ≤ D.ext a b σ ρ q c →
      ε₁ ≤ max q |ρ| ∧ max q |ρ| ≤ ε₂ ∧ |c| ≤ T + |D.y g₁| := fun a b σ ρ q c hb hq hqρ hM => by
    have hε : 0 < max q |ρ| := by
      rcases hqρ with h | h
      · exact (lt_of_le_of_ne hq h.symm).trans_le (le_max_left _ _)
      · exact (abs_pos.2 h).trans_le (le_max_right _ _)
    have h1 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => unit a b σ ρ q c hq hqρ g
    simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      ← Finset.sum_div] at h1
    have h2 := heights a b hb
    have h3 : Δ ≤ ∑ g, |D.y g - c| := by
      have h4 : |D.y g₁ - c| + |D.y g₂ - c| ≤ ∑ g, |D.y g - c| := by
        have hne : g₁ ≠ g₂ := fun h => hg (by rw [h])
        rw [← Finset.sum_pair (f := fun g => |D.y g - c|) hne]
        exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => abs_nonneg _
      have h5 := abs_sub_le (D.y g₁) c (D.y g₂)
      rw [abs_sub_comm c] at h5; linarith
    rw [ext_eq] at hM
    obtain ⟨k1, k2, k3⟩ := hscale _ _ hε h3 (by linarith)
    refine ⟨k1, k2, ?_⟩
    have h6 : |D.y g₁ - c| ≤ ∑ g, |D.y g - c| :=
      Finset.single_le_sum (f := fun g => |D.y g - c|) (fun _ _ => abs_nonneg _) (Finset.mem_univ g₁)
    have h7 := abs_sub_abs_le_abs_sub c (D.y g₁)
    rw [abs_sub_comm] at h7; linarith
  -- then `|σ| q`
  set g₀ := D.at f₀ with hg₀
  have hn₀ : 0 < D.num g₀ := Finset.card_pos.2 ⟨f₀, by simp [g₀]⟩
  set L₁ := |log 4 - log ε₁| with hL₁
  set Q := exp (C₁ + 2 * K + G * L₁ + log (4 * big (Fintype.card F)) - M) with hQ
  have hQ0 : 0 < Q := exp_pos _
  have second : ∀ a b σ ρ q c, 0 < b → 0 ≤ q → (q ≠ 0 ∨ ρ ≠ 0) → M ≤ D.ext a b σ ρ q c → |σ| * q ≤ Q := by
    intro a b σ ρ q c hb hq hqρ hM
    rcases hq.eq_or_lt with h0 | hq0
    · rw [← h0, mul_zero]; exact hQ0.le
    by_cases hσ : σ = 0
    · rw [hσ, abs_zero, zero_mul]; exact hQ0.le
    have hσ0 : 0 < |σ| := abs_pos.2 hσ
    obtain ⟨k1, -, -⟩ := first a b σ ρ q c hb hq hqρ hM
    have hbig := big_pos (Fintype.card F)
    -- the unit with an event
    have u0 : log (mix (body D a b σ g₀) q ρ (D.y g₀ - c)) ≤
        (D.start a b g₀ - D.num g₀ * D.logA a b g₀) + log (4 * big (Fintype.card F)) - log (|σ| * q) := by
      have psi_le : ∀ u : ℝ, exp (D.num g₀ * u - exp u) ≤ big (Fintype.card F) * exp (-|u|) := fun u => by
        have h1n : (1 : ℝ) ≤ D.num g₀ := by exact_mod_cast hn₀
        rcases le_total 0 u with hu | hu
        · have h1 := FrailtyDefinitions.pow_mul_exp_le (Fintype.card F + 1) (exp_pos u).le one_pos
          simp only [mul_one, one_pow, div_one] at h1
          rw [← exp_natCast_mul, ← exp_add] at h1
          have hN : (D.num g₀ : ℝ) ≤ Fintype.card F := by exact_mod_cast Finset.card_le_univ _
          rw [abs_of_nonneg hu]
          calc _ ≤ exp (((Fintype.card F + 1 : ℕ) : ℝ) * u + -exp u) * exp (-u) := by
                rw [← exp_add, exp_le_exp]; push_cast; nlinarith
            _ ≤ _ := by
                refine mul_le_mul_of_nonneg_right (h1.trans ?_) (exp_pos _).le
                unfold big; linarith
        · rw [abs_of_nonpos hu, neg_neg]
          calc _ ≤ exp u := exp_le_exp.2 (by nlinarith [exp_pos u])
            _ ≤ _ := le_mul_of_one_le_left (exp_pos _).le hbig
      have h1 := mix_le_mass (ρ := ρ) (t := D.y g₀ - c) hq0 (body_integrable D a b σ g₀) fun z => (body_pos D a b σ g₀ z).le
      set s := D.start a b g₀ - D.num g₀ * D.logA a b g₀ with hs
      set l := D.logA a b g₀ with hl
      have e1 : ∀ z, body D a b σ g₀ z ≤ exp s * big (Fintype.card F) * exp (-|σ * z + l|) := fun z => by
        have e2 : D.own a b g₀ (σ * z) = exp s * exp (D.num g₀ * (σ * z + l) - exp (σ * z + l)) := by
          rw [Joint.own, ← exp_add, ← hl, add_comm l]; congr 1; rw [hs]; ring
        calc _ ≤ 1 * D.own a b g₀ (σ * z) := mul_le_mul_of_nonneg_right (nor_le_one z) (own_pos D _ _ _ _).le
          _ ≤ _ := by rw [one_mul, e2, mul_assoc]; exact mul_le_mul_of_nonneg_left (psi_le _) (exp_pos _).le
      have i1 : Integrable fun u : ℝ => exp (-|u|) := by simpa using exp_abs_integrable one_pos
      have i2 : Integrable fun z : ℝ => exp (-|σ * z + l|) := (i1.comp_add_right l).comp_mul_left' hσ
      have v1 : ∫ z, exp (-|σ * z + l|) ≤ 4 / |σ| := by
        rw [Measure.integral_comp_mul_left (fun z => exp (-|z + l|)) σ, integral_add_right_eq_self fun z => exp (-|z|),
          smul_eq_mul, abs_inv, inv_mul_eq_div]
        gcongr
        rw [← exp_abs_half]
        exact integral_mono i1 (exp_abs_integrable (by norm_num)) fun z => exp_le_exp.2 (by
          have := abs_nonneg z; linarith)
      have h2 : ∫ z, body D a b σ g₀ z ≤ exp s * big (Fintype.card F) * (4 / |σ|) := by
        refine (integral_mono (body_integrable D a b σ g₀) (i2.const_mul _) e1).trans ?_
        rw [integral_const_mul]
        exact mul_le_mul_of_nonneg_left v1 (by positivity)
      have h3 : mix (body D a b σ g₀) q ρ (D.y g₀ - c) ≤ exp s * (4 * big (Fintype.card F)) / (|σ| * q) := by
        refine h1.trans ((mul_le_mul_of_nonneg_left h2 (by positivity)).trans (le_of_eq ?_))
        field_simp
      have h4 := log_le_log (unit_pos D a b σ c hq hqρ g₀) h3
      rwa [log_div (by positivity) (by positivity), log_mul (exp_pos _).ne' (by positivity), log_exp] at h4
    -- the others
    have ug : ∀ g, log (mix (body D a b σ g) q ρ (D.y g - c)) ≤
        (D.start a b g - D.num g * D.logA a b g) + |RecurrentFrailtyNestedLarge.alone (D.num g)| + L₁ := fun g => by
      have h1 := unit a b σ ρ q c hq hqρ g
      have h2 : 0 ≤ |D.y g - c| / (2 * max q |ρ|) :=
        div_nonneg (abs_nonneg _) (by have := hε₁.trans_le k1; positivity)
      have h3 := log_le_log hε₁ k1
      have h4 := le_abs_self (log 4 - log ε₁)
      have h5 := le_abs_self (RecurrentFrailtyNestedLarge.alone (D.num g))
      rw [height, log_exp] at h1
      linarith
    have h1 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ.erase g₀) => ug g
    have h2 := Finset.add_sum_erase Finset.univ (fun g => log (mix (body D a b σ g) q ρ (D.y g - c))) (Finset.mem_univ g₀)
    have h3 := Finset.add_sum_erase Finset.univ (fun g => D.start a b g - D.num g * D.logA a b g) (Finset.mem_univ g₀)
    have h4 : ∑ g ∈ Finset.univ.erase g₀, |RecurrentFrailtyNestedLarge.alone (D.num g)| ≤ K :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun _ _ _ => abs_nonneg _
    have h5 : ((Finset.univ.erase g₀).card : ℝ) * L₁ ≤ G * L₁ := by
      gcongr; rw [hGd]; exact_mod_cast Finset.card_le_univ _
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul] at h1
    have h6 := rates a b hb
    rw [ext_eq] at hM
    rw [hQ, ← log_le_iff_le_exp (by positivity)]
    linarith
  -- and the recurrent part, by Lemma 4
  set W₀ := 2 * Q / ε₁ + 1 with hW
  have hW0 : 0 < W₀ := by positivity
  set c' := min 1 (ε₁ / (2 * Q)) with hc'
  have hc'0 : 0 < c' := by positivity
  have hc'1 : c' ≤ 1 := min_le_left _ _
  have hbig := big_pos (Fintype.card F)
  set CA := log (big (Fintype.card F) * exp ((W₀ + 1) ^ 2 / 2) * (4 / ε₁)) with hCA
  set CB := log (4 * big (Fintype.card F) / ε₁) with hCB
  obtain ⟨R₀, hR₀, hgood₀⟩ := good_bounded_capped D.bare (bare_direction D hn) (C := CA) hc'0 (-M)
  obtain ⟨R₁, hR₁, hgood₁⟩ := good_bounded_capped D.withEnd hn (C := CB) hc'0 (-M)
  rw [neg_neg] at hgood₀ hgood₁
  set T' := T + |D.y g₁| with hT'
  refine ⟨max (max R₀ W₀) (max (max (R₁ + R₁ * |T'|) (R₁ * ε₂)) (max ε₂ T')), min (exp (-R₀)) (exp (-R₁)), ε₁,
    by positivity, hε₁, fun a b σ ρ q c hb hq hqρ hM => ?_⟩
  obtain ⟨k1, k2, k3⟩ := first a b σ ρ q c hb hq hqρ hM
  have k4 := second a b σ ρ q c hb hq hqρ hM
  have hρ2 : |ρ| ≤ ε₂ := (le_max_right _ _).trans k2
  have hq2 : q ≤ ε₂ := (le_max_left _ _).trans k2
  -- it is enough to bound the recurrent part
  have fin : ∀ R', |a| ≤ R' → b ≤ R' → |σ| ≤ R' → min (exp (-R₀)) (exp (-R₁)) ≤ b →
      R' ≤ max (max R₀ W₀) (max (R₁ + R₁ * |T'|) (R₁ * ε₂)) → _ := fun R' h1 h2 h3 h4 h5 => by
    have h6 : R' ≤ max (max R₀ W₀) (max (max (R₁ + R₁ * |T'|) (R₁ * ε₂)) (max ε₂ T')) :=
      h5.trans (max_le_max le_rfl (le_max_left _ _))
    have h7 : ε₂ ≤ max (max R₀ W₀) (max (max (R₁ + R₁ * |T'|) (R₁ * ε₂)) (max ε₂ T')) :=
      (le_max_left _ _).trans ((le_max_right _ _).trans (le_max_right _ _))
    have h8 : T' ≤ max (max R₀ W₀) (max (max (R₁ + R₁ * |T'|) (R₁ * ε₂)) (max ε₂ T')) :=
      (le_max_right _ _).trans ((le_max_right _ _).trans (le_max_right _ _))
    exact (⟨h1.trans h6, h4, h2.trans h6, h3.trans h6, hρ2.trans h7, hq2.trans h7, k3.trans h8, k1⟩ :
      |a| ≤ _ ∧ _ ≤ b ∧ b ≤ _ ∧ |σ| ≤ _ ∧ |ρ| ≤ _ ∧ q ≤ _ ∧ |c| ≤ _ ∧ ε₁ ≤ max q |ρ|)
  have hm1 : ∀ g (m : ℝ), |m - D.num g| ≤ c' → m ≤ D.num g + 1 := fun g m h => by
    have := (abs_le.1 h).2; linarith
  by_cases hσ : |σ| ≤ W₀
  · -- the frailty's spread is bounded
    have hcap : ∀ g, log (mix (body D a b σ g) q ρ (D.y g - c)) ≤
        D.start a b g + cap CA c' (D.num g) (exp (D.logA a b g)) := fun g => by
      refine le_cap hc'0.le hc'1 fun m hm hmn => ?_
      set E := big (Fintype.card F) * exp (D.start a b g - m * D.logA a b g) with hE
      have hE0 : 0 < E := by positivity
      have h1 : ∀ z, body D a b σ g z ≤ E * exp ((W₀ + 1) ^ 2 / 2) * exp (-|z|) := fun z => by
        have h2 := own_shift D a b g hm (hm1 g m hmn) (σ * z)
        have h3 : nor z ≤ exp (-(z ^ 2 / 2)) := by
          unfold nor
          refine mul_le_of_le_one_left (exp_pos _).le (inv_le_one_of_one_le₀ ?_)
          have := sqrt_two_pi; linarith
        have h4 : (D.num g - m) * (σ * z) ≤ W₀ * |z| := by
          calc _ ≤ |(D.num g - m) * (σ * z)| := le_abs_self _
            _ = |m - D.num g| * (|σ| * |z|) := by rw [abs_mul, abs_mul, abs_sub_comm]
            _ ≤ 1 * (W₀ * |z|) := by gcongr; exact hmn.trans hc'1
            _ = _ := one_mul _
        calc _ ≤ exp (-(z ^ 2 / 2)) * (E * exp ((D.num g - m) * (σ * z))) :=
              mul_le_mul h3 h2 (own_pos D _ _ _ _).le (exp_pos _).le
          _ ≤ exp (-(z ^ 2 / 2)) * (E * exp (W₀ * |z|)) := by gcongr
          _ = E * exp (-(z ^ 2 / 2) + W₀ * |z|) := by rw [exp_add]; ring
          _ ≤ E * exp ((W₀ + 1) ^ 2 / 2 + -|z|) := by
              refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) hE0.le
              rw [← sq_abs z]; nlinarith [sq_nonneg (|z| - (W₀ + 1))]
          _ = _ := by rw [exp_add]; ring
      have h5 := mix_le (body_continuous D a b σ g) (fun z => (body_pos D a b σ g z).le) h1 (by positivity) hq rfl
        (hε₁.trans_le k1) (D.y g - c)
      have hεp := hε₁.trans_le k1
      have h6 : 4 / max q |ρ| * exp (-(|D.y g - c| / (2 * max q |ρ|))) ≤ 4 / ε₁ := by
        calc _ ≤ 4 / max q |ρ| * 1 := by
              gcongr; exact exp_le_one_iff.2 (neg_nonpos.2 (div_nonneg (abs_nonneg _) (by positivity)))
          _ ≤ _ := by rw [mul_one]; gcongr
      have h7 := log_le_log (unit_pos D a b σ c hq hqρ g) (h5.trans (mul_le_mul_of_nonneg_left h6 (by positivity)))
      have e : E * exp ((W₀ + 1) ^ 2 / 2) * (4 / ε₁) = big (Fintype.card F) * exp ((W₀ + 1) ^ 2 / 2) * (4 / ε₁) *
          exp (D.start a b g - m * D.logA a b g) := by rw [hE]; ring
      rwa [e, log_mul (by positivity) (exp_pos _).ne', log_exp] at h7
    have hs := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => hcap g
    rw [Finset.sum_add_distrib] at hs
    have e1 : D.bare.events (a, b, 0) = ∑ g, D.start a b g := by rw [Joint.bare, alone_events]; simp
    have e2 : ∀ g, D.bare.area (a, b, 0) g = exp (D.logA a b g) := fun g => by rw [Joint.bare, alone_area D _ hb]; simp
    obtain ⟨n1, n2⟩ := hgood₀ (a, b, 0) (alone_range D _ hb) (by
      rw [ext_eq] at hM; rw [e1]; simp only [e2]; exact hM.trans hs)
    have hb1 : exp (-R₀) ≤ b := by simpa [Joint.bare, Joint.alone, shared] using n2 g₁ rfl
    have n3 : |a| ≤ R₀ := (norm_fst_le (a, b, (0 : Empty → ℝ))).trans n1
    have n4 : |b| ≤ R₀ := (norm_fst_le (b, (0 : Empty → ℝ))).trans ((norm_snd_le (a, b, (0 : Empty → ℝ))).trans n1)
    exact fin (max R₀ W₀) (n3.trans (le_max_left _ _)) (((le_abs_self b).trans n4).trans (le_max_left _ _))
      (hσ.trans (le_max_right _ _)) ((min_le_left _ _).trans hb1) (le_max_left _ _)
  · -- it is large: the terminal age tells the frailty
    push Not at hσ
    have hσ0 : 0 < |σ| := hW0.trans hσ
    have hqs : q < ε₁ := by
      have h1 : W₀ * q ≤ |σ| * q := by gcongr
      have h2 : W₀ * q ≤ Q := h1.trans k4
      have h3 : W₀ * ε₁ = 2 * Q + ε₁ := by rw [hW]; field_simp
      by_contra hcon
      push Not at hcon
      have h4 : W₀ * ε₁ ≤ W₀ * q := by gcongr
      linarith
    have hρ1 : ε₁ ≤ |ρ| := (le_max_iff.1 k1).resolve_left (not_le.2 hqs)
    have hρ0 : 0 < |ρ| := hε₁.trans_le hρ1
    have hρ : ρ ≠ 0 := abs_pos.1 hρ0
    set τ := -σ / ρ with hτ
    set a' := a + σ * c / ρ with ha'
    have hsz : ∀ g, σ * (-(D.y g - c) / ρ) = a' - a + τ * D.y g := fun g => by rw [hτ, ha']; ring
    have hcap : ∀ g, log (mix (body D a b σ g) q ρ (D.y g - c)) ≤
        (D.start a' b g + D.num g * (τ * D.y g)) + cap CB c' (D.num g) (exp (D.logA a' b g + τ * D.y g)) := fun g => by
      refine le_cap hc'0.le hc'1 fun m hm hmn => ?_
      have h1 : ∀ z, body D a b σ g z ≤ big (Fintype.card F) * exp (D.start a b g - m * D.logA a b g) *
          exp ((D.num g - m) * σ * z) := fun z => by
        have h2 := own_shift D a b g hm (hm1 g m hmn) (σ * z)
        rw [← mul_assoc] at h2
        calc _ ≤ 1 * D.own a b g (σ * z) := mul_le_mul_of_nonneg_right (nor_le_one z) (own_pos D _ _ _ _).le
          _ ≤ _ := by rw [one_mul]; exact h2
      have h3 : |(D.num g - m) * σ * q / ρ| ≤ 1 / 2 := by
        rw [abs_div, abs_mul, abs_mul, abs_of_nonneg hq, div_le_iff₀ hρ0, abs_sub_comm]
        calc _ ≤ c' * |σ| * q := by gcongr
          _ = c' * (|σ| * q) := by ring
          _ ≤ ε₁ / (2 * Q) * Q := by gcongr; exact min_le_right _ _
          _ = 1 / 2 * ε₁ := by field_simp
          _ ≤ _ := by gcongr
      have h4 := mix_le_exp (t := D.y g - c) hρ (body_continuous D a b σ g) (fun z => (body_pos D a b σ g z).le)
        (body_bound D a b σ g) (by positivity) h1 h3
      have h5 : 4 * (big (Fintype.card F) * exp (D.start a b g - m * D.logA a b g)) / |ρ| *
          exp ((D.num g - m) * σ * (-(D.y g - c) / ρ)) ≤ 4 * big (Fintype.card F) / ε₁ *
            exp (D.start a b g - m * D.logA a b g + (D.num g - m) * (a' - a + τ * D.y g)) := by
        have e : exp (D.start a b g - m * D.logA a b g + (D.num g - m) * (a' - a + τ * D.y g)) =
            exp (D.start a b g - m * D.logA a b g) * exp ((D.num g - m) * σ * (-(D.y g - c) / ρ)) := by
          rw [← hsz, ← exp_add]; congr 1; ring
        rw [e]
        calc _ ≤ 4 * (big (Fintype.card F) * exp (D.start a b g - m * D.logA a b g)) / ε₁ *
              exp ((D.num g - m) * σ * (-(D.y g - c) / ρ)) :=
              mul_le_mul_of_nonneg_right (by gcongr) (exp_pos _).le
          _ = _ := by ring
      have h6 := log_le_log (unit_pos D a b σ c hq hqρ g) (h4.trans h5)
      rw [log_mul (by positivity) (exp_pos _).ne', log_exp] at h6
      have e3 : D.start a' b g = D.start a b g + D.num g * (a' - a) := by
        simp only [Joint.start, Joint.num, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]; ring
      have e4 : D.logA a' b g = D.logA a b g + (a' - a) := by simp only [Joint.logA]; ring
      rw [e3, e4]; linarith
    have hs := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => hcap g
    rw [Finset.sum_add_distrib] at hs
    have e1 : D.withEnd.events (a', b, fun _ => τ) = ∑ g, (D.start a' b g + D.num g * (τ * D.y g)) := by
      rw [Joint.withEnd, alone_events]
      refine Finset.sum_congr rfl fun g _ => ?_
      simp [dotProduct, mul_comm]
    have e2 : ∀ g, D.withEnd.area (a', b, fun _ => τ) g = exp (D.logA a' b g + τ * D.y g) := fun g => by
      rw [Joint.withEnd, alone_area D _ hb]; simp [dotProduct, mul_comm]
    obtain ⟨n1, n2⟩ := hgood₁ (a', b, fun _ => τ) (alone_range D _ hb) (by
      rw [ext_eq] at hM; rw [e1]; simp only [e2]; exact hM.trans hs)
    have hb1 : exp (-R₁) ≤ b := by simpa [Joint.withEnd, Joint.alone, shared] using n2 g₁ rfl
    have n3 : |a'| ≤ R₁ := (norm_fst_le (a', b, (fun _ => τ : Unit → ℝ))).trans n1
    have n5 := (norm_snd_le (a', b, (fun _ => τ : Unit → ℝ))).trans n1
    have n4 : |b| ≤ R₁ := (norm_fst_le (b, (fun _ => τ : Unit → ℝ))).trans n5
    have n6 : |τ| ≤ R₁ := (norm_le_pi_norm (fun _ : Unit => τ) ()).trans ((norm_snd_le (b, (fun _ => τ : Unit → ℝ))).trans n5)
    have h1 : |σ| ≤ R₁ * ε₂ := by
      have : σ = -(τ * ρ) := by rw [hτ]; field_simp
      rw [this, abs_neg, abs_mul]; gcongr
    have h2 : |a| ≤ R₁ + R₁ * |T'| := by
      have : a = a' + τ * c := by rw [ha', hτ]; field_simp; ring
      rw [this]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul]
      exact add_le_add n3 (mul_le_mul n6 (k3.trans (le_abs_self _)) (abs_nonneg _) hR₁)
    have h3 : b ≤ R₁ + R₁ * |T'| := by
      have := mul_nonneg hR₁ (abs_nonneg T'); linarith [le_abs_self b]
    exact fin (max (R₁ + R₁ * |T'|) (R₁ * ε₂)) (h2.trans (le_max_left _ _)) (h3.trans (le_max_left _ _))
      (h1.trans (le_max_right _ _)) ((min_le_right _ _).trans hb1) (le_max_right _ _)

end Surpyval.RecurrentFrailtyJoint

#print axioms Surpyval.RecurrentFrailtyJoint.joint_bounded
