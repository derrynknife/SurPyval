import SurpyvalProofs.RecurrentFrailtyJoint

/-!
# The joint frailty: when there is a best answer

Theorem 23 of `recurrent_frailty.rst`. The likelihood goes on to the limits of the parameters, its supremum is
reached there or at a point of the model, and the values at the limits are those of the page's `B` and `B'`.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyGumbel Surpyval.RecurrentFrailtyMix Surpyval.RecurrentFrailtyJoint

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyJointLimit

variable {γ F : Type*} [Fintype γ] [Fintype F] [DecidableEq γ] (D : Joint γ F)

/-! ## The likelihoods of the limits -/

/-- The log-likelihood of the terminal ages as log-normal ones, per unit of log age. -/
noncomputable def normalEnds (c ρ : ℝ) : ℝ := ∑ g, log (nor ((D.y g - c) / ρ) / ρ)

/-- That of the terminal ages with the hazard `k exp (k (v - c) + β z)` and a Normal `z` of their own. -/
noncomputable def ownEnds (k c β : ℝ) : ℝ := ∑ g, log (∫ z, nor z * (k * gum (k * (D.y g - c) + β * z)))

lemma alone_value {κ : Type*} [Fintype κ] (z : γ → κ → ℝ) (φ : ℝ × ℝ × (κ → ℝ)) (hb : 0 < φ.2.1) :
    (D.alone z).logLik φ (Measure.dirac 1) = ∑ g, (D.start φ.1 φ.2.1 g + D.num g * (z g ⬝ᵥ φ.2.2) -
      exp (D.logA φ.1 φ.2.1 g + z g ⬝ᵥ φ.2.2)) := by
  unfold Watch.logLik
  simp only [psi, mass_dirac, log_exp, alone_area D φ hb, alone_events]
  rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib]; ring

/-- Where `q = 0` the terminal age tells the frailty: a log-normal law of the ages, and the recurrent events
with the covariate `y`. -/
lemma ext_at_end (a σ c : ℝ) {b ρ : ℝ} (hb : 0 < b) (hρ : ρ ≠ 0) : D.ext a b σ ρ 0 c =
    D.withEnd.logLik (a + σ * c / ρ, b, fun _ => -σ / ρ) (Measure.dirac 1) + normalEnds D c |ρ| := by
  have hρ0 : 0 < |ρ| := abs_pos.2 hρ
  rw [Joint.withEnd, alone_value D _ _ hb, normalEnds, ← Finset.sum_add_distrib, ext_eq]
  refine Finset.sum_congr rfl fun g _ => ?_
  have e1 : mix (body D a b σ g) 0 ρ (D.y g - c) = nor ((D.y g - c) / |ρ|) / |ρ| * D.own a b g (σ * (-(D.y g - c) / ρ)) := by
    rw [mix_right hρ]
    simp only [zero_mul, zero_sub]
    rw [integral_mul_const, gum_mass, one_mul, body]
    have : nor (-(D.y g - c) / ρ) = nor ((D.y g - c) / |ρ|) := by
      unfold nor; rw [div_pow, div_pow, sq_abs, neg_sq]
    rw [this]; ring
  rw [e1, log_mul (div_pos (nor_pos _) hρ0).ne' (own_pos D _ _ _ _).ne', Joint.own, log_exp]
  have e2 : σ * (-(D.y g - c) / ρ) = σ * c / ρ + D.y g * (-σ / ρ) := by ring
  have e3 : D.start (a + σ * c / ρ) b g = D.start a b g + D.num g * (σ * c / ρ) := by
    simp only [Joint.start, Joint.num, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]; ring
  have e4 : D.logA (a + σ * c / ρ) b g = D.logA a b g + σ * c / ρ := by simp only [Joint.logA]; ring
  have e5 : ((fun _ : Unit => D.y g) ⬝ᵥ fun _ : Unit => -σ / ρ) = D.y g * (-σ / ρ) := by simp [dotProduct]
  simp only [e5, e3, e4, e2]
  rw [add_assoc (D.logA a b g)]; ring

/-- Where `σ = 0` the frailty is one of the terminal events alone. -/
lemma ext_at_zero (a ρ c : ℝ) {b q : ℝ} (hb : 0 < b) (hq : 0 < q) : D.ext a b 0 ρ q c =
    D.bare.logLik (a, b, 0) (Measure.dirac 1) + ownEnds D (1 / q) c (ρ / q) := by
  rw [Joint.bare, alone_value D _ _ hb, ownEnds, ← Finset.sum_add_distrib, ext_eq]
  refine Finset.sum_congr rfl fun g _ => ?_
  have e0 : D.own a b g 0 = exp (D.start a b g - exp (D.logA a b g)) := by simp [Joint.own]
  have e1 : mix (body D a b 0 g) q ρ (D.y g - c) = exp (D.start a b g - exp (D.logA a b g)) *
      ∫ z, nor z * (1 / q * gum (1 / q * (D.y g - c) + ρ / q * z)) := by
    rw [mix_left hq, ← integral_const_mul]
    congr 1; ext z
    rw [body, zero_mul, e0, show (D.y g - c + ρ * z) / q = 1 / q * (D.y g - c) + ρ / q * z by ring]; ring
  have hk : (0 : ℝ) < 1 / q := by positivity
  have p1 : 0 < ∫ z, nor z * (1 / q * gum (1 / q * (D.y g - c) + ρ / q * z)) := by
    have := unit_pos D a b 0 (ρ := ρ) c hq.le (Or.inl hq.ne') g
    rw [e1] at this
    exact (mul_pos_iff_of_pos_left (exp_pos _)).1 this
  rw [e1, log_mul (exp_pos _).ne' p1.ne', log_exp]
  simp [dotProduct]

/-! ## Over all points, those at the limits among them -/

/-- `(a, b, σ, ρ, q, c)`. -/
abbrev Pt := ℝ × ℝ × ℝ × ℝ × ℝ × ℝ

/-- The points of the model and those at the limits. -/
def Wide : Set Pt := {p | 0 < p.2.1 ∧ 0 ≤ p.2.2.2.2.1 ∧ (p.2.2.2.2.1 ≠ 0 ∨ p.2.2.2.1 ≠ 0)}

/-- The log-likelihood there. -/
noncomputable def value (p : Pt) : ℝ := D.ext p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2

lemma value_continuousOn : ContinuousOn (value D) Wide := by
  unfold value
  simp only [ext_eq]
  refine continuousOn_finsetSum _ fun g _ => ContinuousOn.log ?_ fun p hp => (unit_pos D _ _ _ _ hp.2.1 hp.2.2 g).ne'
  have cl : ContinuousOn (fun p : Pt => D.logA p.1 p.2.1 g) Wide := by
    unfold Joint.logA
    have : ContinuousOn (fun p : Pt => log p.2.1) Wide := ContinuousOn.log (by fun_prop) fun p hp => hp.1.ne'
    exact (by fun_prop : ContinuousOn (fun p : Pt => p.1 + p.2.1 * D.y g) Wide).sub this
  have cs : Continuous fun p : Pt => D.start p.1 p.2.1 g := by unfold Joint.start; fun_prop
  refine mix_continuousOn (S := Wide) (h := fun p => body D p.1 p.2.1 p.2.2.1 g) (q := fun p => p.2.2.2.2.1)
    (ρ := fun p => p.2.2.2.1) (t := fun p => D.y g - p.2.2.2.2.2) (C := fun p => height D p.1 p.2.1 g)
    (by fun_prop) (by fun_prop) (by fun_prop) ?_ (fun p hp => hp.2.1) (fun p hp => hp.2.2) ?_
    (fun p _ z => (body_pos D _ _ _ g z).le) fun p _ z => body_le D _ _ _ g z
  · unfold height
    exact ((cs.continuousOn.sub (continuousOn_const.mul cl)).add continuousOn_const).rexp
  · unfold body Joint.own
    have c1 : ContinuousOn (fun x : Pt × ℝ => D.logA x.1.1 x.1.2.1 g) (Wide ×ˢ univ) :=
      cl.comp continuousOn_fst fun x hx => hx.1
    have c2 : Continuous fun x : Pt × ℝ => D.start x.1.1 x.1.2.1 g := cs.comp continuous_fst
    have c3 : Continuous fun x : Pt × ℝ => nor x.2 := nor_continuous.comp continuous_snd
    have c4 : Continuous fun x : Pt × ℝ => x.1.2.2.1 * x.2 := by fun_prop
    exact c3.continuousOn.mul (((c2.add (continuous_const.mul c4)).continuousOn.sub (c1.add c4.continuousOn).rexp).rexp)

/-- The likelihood has a highest value over all of them. -/
lemma value_highest (he : ∃ f, D.v f < D.y (D.at f)) (hn : ∀ x, ¬ D.withEnd.Direction x)
    (hy : ∃ g g', D.y g ≠ D.y g') : ∃ p ∈ Wide, ∀ p' ∈ Wide, value D p' ≤ value D p := by
  set p₀ : Pt := (0, 1, 0, 0, 1, 0) with hp₀
  have h0 : p₀ ∈ Wide := ⟨one_pos, zero_le_one, Or.inl one_ne_zero⟩
  obtain ⟨R, b₀, ε₁, hb₀, hε₁, hb⟩ := joint_bounded D he hn hy (value D p₀)
  set Q : Set Pt := Metric.closedBall 0 R ∩ ({p | b₀ ≤ p.2.1} ∩ ({p | 0 ≤ p.2.2.2.2.1} ∩
    {p | ε₁ ≤ max p.2.2.2.2.1 |p.2.2.2.1|})) with hQ
  have hQc : IsCompact Q := (isCompact_closedBall _ _).inter_right ((isClosed_le continuous_const (by fun_prop)).inter
    ((isClosed_le continuous_const (by fun_prop)).inter (isClosed_le continuous_const (by fun_prop))))
  have hQW : Q ⊆ Wide := by
    rintro p ⟨-, h1, h2, h3⟩
    refine ⟨hb₀.trans_le h1, h2, ?_⟩
    by_contra hcon
    push Not at hcon
    have h3 : ε₁ ≤ max p.2.2.2.2.1 |p.2.2.2.1| := h3
    rw [hcon.1, hcon.2, abs_zero, max_self] at h3
    linarith
  have hin : ∀ p ∈ Wide, value D p₀ ≤ value D p → p ∈ Q := by
    rintro ⟨a, b, σ, ρ, q, c⟩ ⟨h1, h2, h3⟩ hM
    have h1 : 0 < b := h1
    have h2 : 0 ≤ q := h2
    obtain ⟨k1, k2, k3, k4, k5, k6, k7, k8⟩ := hb a b σ ρ q c h1 h2 h3 hM
    refine ⟨?_, k2, h2, k8⟩
    rw [mem_closedBall_zero_iff]
    simp only [Prod.norm_def, Real.norm_eq_abs]
    rw [abs_of_pos h1, abs_of_nonneg h2]
    exact max_le k1 (max_le k3 (max_le k4 (max_le k5 (max_le k6 k7))))
  obtain ⟨p, hp, hmax⟩ := hQc.exists_isMaxOn ⟨p₀, hin p₀ h0 le_rfl⟩ ((value_continuousOn D).mono hQW)
  refine ⟨p, hQW hp, fun p' hp' => ?_⟩
  rcases le_total (value D p₀) (value D p') with h | h
  · exact isMaxOn_iff.1 hmax p' (hin p' hp' h)
  · exact h.trans (isMaxOn_iff.1 hmax p₀ (hin p₀ h0 le_rfl))

/-- A point of the model is one of them. -/
lemma lik_eq_value (a b θ α c : ℝ) {k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    ∃ p ∈ Wide, D.lik a b θ α k c = value D p :=
  ⟨(a, b, √θ, α * √θ / k, 1 / k, c), ⟨hb, (one_div_pos.2 hk).le, Or.inl (one_div_pos.2 hk).ne'⟩, lik_eq_ext D a b θ α c hk⟩

/-- Each value at a limit is a limit of values of the model. -/
lemma value_near {p : Pt} (hp : p ∈ Wide) {ε : ℝ} (hε : 0 < ε) :
    ∃ a b θ α k c, 0 < b ∧ 0 ≤ θ ∧ 0 < k ∧ value D p - ε < D.lik a b θ α k c := by
  obtain ⟨a, b, σ, ρ, q, c⟩ := p
  obtain ⟨hb, hq, hqρ⟩ := hp
  have hb : 0 < b := hb
  have hq : 0 ≤ q := hq
  classical
  set u : ℝ := if σ = 0 then 1 else 0 with hu
  set path : ℝ → Pt := fun s => (a, b, σ + u * s, ρ, q + s, c) with hpath
  have h0 : path 0 = (a, b, σ, ρ, q, c) := by simp [hpath]
  have hin : ∀ s ∈ Ici (0 : ℝ), path s ∈ Wide := fun s hs => by
    have hs : 0 ≤ s := hs
    refine ⟨hb, add_nonneg hq hs, ?_⟩
    rcases hqρ with h | h
    · exact Or.inl (add_pos_of_pos_of_nonneg (lt_of_le_of_ne hq (Ne.symm h)) hs).ne'
    · exact Or.inr h
  have hc : ContinuousWithinAt (fun s => value D (path s)) (Ici 0) 0 :=
    ((value_continuousOn D).comp (f := path) (by simp only [hpath]; fun_prop) hin) 0 self_mem_Ici
  have h1 := hc.tendsto.eventually (lt_mem_nhds (show value D (path 0) - ε < value D (path 0) by linarith))
  obtain ⟨s, hs, hs0⟩ := ((h1.filter_mono (nhdsWithin_mono _ Ioi_subset_Ici_self)).and self_mem_nhdsWithin).exists
  have hs0 : 0 < s := hs0
  have hqs : 0 < q + s := by linarith
  have hσ : σ + u * s ≠ 0 := by
    by_cases h : σ = 0
    · simp only [hu, h, ite_true]; simp [hs0.ne']
    · simp only [hu, h, ite_false]; simpa using h
  obtain ⟨θ, α, h2, h3⟩ := ext_eq_lik D a b (σ + u * s) ρ c hqs (Or.inl hσ)
  refine ⟨a, b, θ, α, 1 / (q + s), c, hb, h2, by positivity, ?_⟩
  rw [← h3, ← h0]; exact hs

/-! ## Theorem 23 -/

/-- `a`, `b`, `θ`, `α`, `k` and `c` are a best answer of the joint model. -/
def JointBest (a b θ α k c : ℝ) : Prop := 0 < b ∧ 0 ≤ θ ∧ 0 < k ∧
  ∀ a' b' θ' α' k' c' : ℝ, 0 < b' → 0 ≤ θ' → 0 < k' → D.lik a' b' θ' α' k' c' ≤ D.lik a b θ α k c

/-- **Theorem 23** of recurrent_frailty.rst (`JointFrailty`, exact). Let some recurrent event be before the end
of its unit, let the recurrent events with the covariate `y g` have no direction, and let the `y g` not be all
the same. Then the four likelihoods of the page have suprema: `P₀` of the recurrent events alone, `P₁` with the
covariate `y g`, `N` of the terminal ages as log-normal ones, and `Λ` of these with a log-normal frailty of
their own. And there is a best answer if and only if some point reaches the larger of `P₁ + N` and `P₀ + Λ`. -/
theorem recurrent_joint_iff (he : ∃ f, D.v f < D.y (D.at f)) (hn : ∀ x, ¬ D.withEnd.Direction x)
    (hy : ∃ g g', D.y g ≠ D.y g') : ∃ P₀ P₁ N Λ,
      IsLUB {r | ∃ a b, 0 < b ∧ r = D.bare.logLik (a, b, 0) (Measure.dirac 1)} P₀ ∧
      IsLUB {r | ∃ a b τ, 0 < b ∧ r = D.withEnd.logLik (a, b, fun _ => τ) (Measure.dirac 1)} P₁ ∧
      IsLUB {r | ∃ c ρ, 0 < ρ ∧ r = normalEnds D c ρ} N ∧
      IsLUB {r | ∃ k c β, 0 < k ∧ r = ownEnds D k c β} Λ ∧
      ((∃ a b θ α k c, JointBest D a b θ α k c) ↔ ∃ a b θ α k c, 0 < b ∧ 0 ≤ θ ∧ 0 < k ∧
        max (P₁ + N) (P₀ + Λ) ≤ D.lik a b θ α k c) := by
  obtain ⟨p, hp, hmax⟩ := value_highest D he hn hy
  set S := value D p with hS
  -- what is at the limits
  have end1 : ∀ a b τ c ρ, 0 < b → 0 < ρ →
      D.withEnd.logLik (a, b, fun _ => τ) (Measure.dirac 1) + normalEnds D c ρ ≤ S := fun a b τ c ρ hb hρ => by
    have h1 := ext_at_end D (a + τ * c) (-(τ * ρ)) c hb hρ.ne'
    have e1 : a + τ * c + -(τ * ρ) * c / ρ = a := by field_simp; ring
    have e2 : -(-(τ * ρ)) / ρ = τ := by field_simp
    rw [e1, e2, abs_of_pos hρ] at h1
    rw [← h1]
    exact hmax (a + τ * c, b, -(τ * ρ), ρ, 0, c) ⟨hb, le_rfl, Or.inr hρ.ne'⟩
  have end2 : ∀ a b k c β, 0 < b → 0 < k →
      D.bare.logLik (a, b, 0) (Measure.dirac 1) + ownEnds D k c β ≤ S := fun a b k c β hb hk => by
    have h1 := ext_at_zero D a (β / k) c hb (q := 1 / k) (by positivity)
    rw [one_div_one_div, show β / k / (1 / k) = β by field_simp] at h1
    rw [← h1]
    exact hmax (a, b, 0, β / k, 1 / k, c) ⟨hb, (one_div_pos.2 hk).le, Or.inl (one_div_pos.2 hk).ne'⟩
  obtain ⟨P₀, hP₀⟩ := Real.exists_isLUB (s := {r | ∃ a b, 0 < b ∧ r = D.bare.logLik (a, b, 0) (Measure.dirac 1)})
    ⟨_, 0, 1, one_pos, rfl⟩ ⟨S - ownEnds D 1 0 0, by
      rintro _ ⟨a, b, hb, rfl⟩; linarith [end2 a b 1 0 0 hb one_pos]⟩
  obtain ⟨P₁, hP₁⟩ := Real.exists_isLUB
    (s := {r | ∃ a b τ, 0 < b ∧ r = D.withEnd.logLik (a, b, fun _ => τ) (Measure.dirac 1)})
    ⟨_, 0, 1, 0, one_pos, rfl⟩ ⟨S - normalEnds D 0 1, by
      rintro _ ⟨a, b, τ, hb, rfl⟩; linarith [end1 a b τ 0 1 hb one_pos]⟩
  obtain ⟨N, hN⟩ := Real.exists_isLUB (s := {r | ∃ c ρ, 0 < ρ ∧ r = normalEnds D c ρ})
    ⟨_, 0, 1, one_pos, rfl⟩ ⟨S - D.withEnd.logLik (0, 1, fun _ => 0) (Measure.dirac 1), by
      rintro _ ⟨c, ρ, hρ, rfl⟩; linarith [end1 0 1 0 c ρ one_pos hρ]⟩
  obtain ⟨Λ, hΛ⟩ := Real.exists_isLUB (s := {r | ∃ k c β, 0 < k ∧ r = ownEnds D k c β})
    ⟨_, 1, 0, 0, one_pos, rfl⟩ ⟨S - D.bare.logLik (0, 1, 0) (Measure.dirac 1), by
      rintro _ ⟨k, c, β, hk, rfl⟩; linarith [end2 0 1 k c β one_pos hk]⟩
  refine ⟨P₀, P₁, N, Λ, hP₀, hP₁, hN, hΛ, ?_, ?_⟩
  · rintro ⟨a, b, θ, α, k, c, hb, hθ, hk, hbest⟩
    refine ⟨a, b, θ, α, k, c, hb, hθ, hk, ?_⟩
    have h1 : S ≤ D.lik a b θ α k c := le_of_forall_pos_lt_add fun ε hε => by
      obtain ⟨a', b', θ', α', k', c', h1, h2, h3, h4⟩ := value_near D hp hε
      linarith [hbest a' b' θ' α' k' c' h1 h2 h3]
    refine le_trans (max_le ?_ ?_) h1
    · have h2 : N ≤ S - P₁ := hN.2 (by
        rintro _ ⟨c, ρ, hρ, rfl⟩
        have : P₁ ≤ S - normalEnds D c ρ := hP₁.2 (by
          rintro _ ⟨a, b, τ, hb, rfl⟩; linarith [end1 a b τ c ρ hb hρ])
        linarith)
      linarith
    · have h2 : Λ ≤ S - P₀ := hΛ.2 (by
        rintro _ ⟨k, c, β, hk, rfl⟩
        have : P₀ ≤ S - ownEnds D k c β := hP₀.2 (by
          rintro _ ⟨a, b, hb, rfl⟩; linarith [end2 a b k c β hb hk])
        linarith)
      linarith
  · rintro ⟨a, b, θ, α, k, c, hb, hθ, hk, hle⟩
    have all : ∀ a' b' θ' α' k' c' : ℝ, 0 < b' → 0 ≤ θ' → 0 < k' → D.lik a' b' θ' α' k' c' ≤ S :=
      fun a' b' θ' α' k' c' hb' _ hk' => by
        obtain ⟨p', hp', e⟩ := lik_eq_value D a' b' θ' α' c' hb' hk'
        rw [e]; exact hmax p' hp'
    -- if the supremum is at a limit, the point in hand reaches it
    have reach : S ≤ max (P₁ + N) (P₀ + Λ) → JointBest D a b θ α k c := fun h =>
      ⟨hb, hθ, hk, fun a' b' θ' α' k' c' h1 h2 h3 => (all a' b' θ' α' k' c' h1 h2 h3).trans (h.trans hle)⟩
    obtain ⟨a₀, b₀, σ₀, ρ₀, q₀, c₀⟩ := p
    obtain ⟨hb₀, hq₀, hqρ₀⟩ := hp
    have hb₀ : 0 < b₀ := hb₀
    have hq₀ : 0 ≤ q₀ := hq₀
    have hqρ₀ : q₀ ≠ 0 ∨ ρ₀ ≠ 0 := hqρ₀
    have hS' : S = D.ext a₀ b₀ σ₀ ρ₀ q₀ c₀ := rfl
    rcases hq₀.eq_or_lt with h0 | h0
    · subst h0
      have hρ : ρ₀ ≠ 0 := hqρ₀.resolve_left (fun h => h rfl)
      refine ⟨a, b, θ, α, k, c, reach (le_trans ?_ (le_max_left _ _))⟩
      rw [hS', ext_at_end D _ _ _ hb₀ hρ]
      exact add_le_add (hP₁.1 ⟨_, _, _, hb₀, rfl⟩) (hN.1 ⟨_, _, abs_pos.2 hρ, rfl⟩)
    · by_cases hσ : σ₀ ≠ 0 ∨ ρ₀ = 0
      · obtain ⟨θ', α', h1, h2⟩ := ext_eq_lik D a₀ b₀ σ₀ ρ₀ c₀ h0 hσ
        exact ⟨a₀, b₀, θ', α', 1 / q₀, c₀, hb₀, h1, by positivity, fun a' b' θ' α' k' c' k1 k2 k3 => by
          rw [← h2, ← hS']; exact all _ _ _ _ _ _ k1 k2 k3⟩
      · push Not at hσ
        refine ⟨a, b, θ, α, k, c, reach (le_trans ?_ (le_max_right _ _))⟩
        rw [hS', hσ.1, ext_at_zero D _ _ _ hb₀ h0]
        exact add_le_add (hP₀.1 ⟨_, _, hb₀, rfl⟩) (hΛ.1 ⟨_, _, _, by positivity, rfl⟩)

end Surpyval.RecurrentFrailtyJointLimit

#print axioms Surpyval.RecurrentFrailtyJointLimit.recurrent_joint_iff
