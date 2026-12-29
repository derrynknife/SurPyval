import SurpyvalProofs.FrailtyLateEdge
import SurpyvalProofs.FrailtyCone

/-!
# Shared frailty: hazards of some groups alone

Theorem 23 (a) of `docs/proofs/frailty.rst`: what the log-likelihood of a gamma frailty with several causes and
entry by groups tends to where the hazards of some groups grow without end.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions

namespace Surpyval.FrailtyWays

set_option linter.unusedSectionVars false

/-! ## One group -/

/-- What a group with `D` failures, the hazard `H` and the hazard `A` at its entries adds for the gamma, but for its
failures' hazards. -/
noncomputable def part (D : ℕ) (θ H A : ℝ) : ℝ :=
  ∑ j ∈ Finset.range D, log (1 + j * θ) - (D + 1 / θ) * log (1 + θ * H) + 1 / θ * log (1 + θ * A)

lemma part_eq {θ : ℝ} (hθ : 0 < θ) (D : ℕ) {A H : ℝ} (hA : 0 ≤ A) (hH : 0 ≤ H) :
    part D θ H A = psi (gammaLaw θ) D H - psi (gammaLaw θ) 0 A := by
  have q (x : ℝ) (hx : 0 ≤ x) : log (1 / θ + x) = log (1 / θ) + log (1 + θ * x) := by
    rw [← log_mul (by positivity) (by positivity)]; congr 1; field_simp
  rw [FrailtyLateEdge.gamma_part hθ D hA hH, q A hA, q H hH, log_prod fun j _ => by positivity, part]
  ring

variable {ι : Type*}

/-- `∑ c i exp (s r i)`. -/
noncomputable def grow (I : Finset ι) (c r : ι → ℝ) (s : ℝ) : ℝ := ∑ i ∈ I, c i * exp (s * r i)

lemma grow_limit (I : Finset ι) (c : ι → ℝ) {r : ι → ℝ} {G : ℝ} (hG : ∀ i ∈ I, r i ≤ G) :
    Tendsto (fun s => exp (-(s * G)) * grow I c r s) atTop (𝓝 (∑ i ∈ I with r i = G, c i)) := by
  rw [Finset.sum_filter]
  have e (s : ℝ) : exp (-(s * G)) * grow I c r s = ∑ i ∈ I, c i * exp (s * (r i - G)) := by
    unfold grow; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_left_comm, ← exp_add]; ring_nf
  simp only [e]
  refine tendsto_finsetSum _ fun i hi => ?_
  split_ifs with h
  · simp [h]
  · have : r i - G < 0 := sub_neg.mpr (lt_of_le_of_ne (hG i hi) h)
    have h1 : Tendsto (fun s : ℝ => s * (r i - G)) atTop atBot := tendsto_id.atTop_mul_const_of_neg this
    simpa using (tendsto_exp_atBot.comp h1).const_mul (c i)

/-- The log with the growth taken out. -/
lemma log_growth {θ x s G : ℝ} (h : 0 < exp (-(s * G)) + θ * (exp (-(s * G)) * x)) :
    log (1 + θ * x) = s * G + log (exp (-(s * G)) + θ * (exp (-(s * G)) * x)) := by
  have : 1 + θ * x = exp (s * G) * (exp (-(s * G)) + θ * (exp (-(s * G)) * x)) := by
    rw [mul_add, ← exp_add]
    have : exp (s * G) * (θ * (exp (-(s * G)) * x)) = exp (s * G) * exp (-(s * G)) * (θ * x) := by ring
    rw [this, ← exp_add]; simp
  rw [this, log_mul (exp_pos _).ne' h.ne', log_exp]

variable {I : Finset ι} {c e r : ι → ℝ} {G θ : ℝ} {D : ℕ}

lemma grow_nonneg (hc : ∀ i ∈ I, 0 ≤ c i) (s : ℝ) : 0 ≤ grow I c r s :=
  Finset.sum_nonneg fun i hi => mul_nonneg (hc i hi) (exp_pos _).le

/-- A group's part along a way, with the growth taken out. -/
lemma part_growth (hθ : 0 < θ) (hc : ∀ i ∈ I, 0 ≤ c i) (he : ∀ i ∈ I, 0 ≤ e i) (s G : ℝ) :
    part D θ (grow I c r s) (grow I e r s) = ∑ j ∈ Finset.range D, log (1 + j * θ) - s * (D * G) -
      (D + 1 / θ) * log (exp (-(s * G)) + θ * (exp (-(s * G)) * grow I c r s)) +
      1 / θ * log (exp (-(s * G)) + θ * (exp (-(s * G)) * grow I e r s)) := by
  have p (x : ℝ) (hx : 0 ≤ x) : 0 < exp (-(s * G)) + θ * (exp (-(s * G)) * x) := by positivity
  rw [part, log_growth (p _ (grow_nonneg hc s)), log_growth (p _ (grow_nonneg he s))]; ring

/-- What a group tends to: `H'` and `A'` are the sums over the atoms with the largest rate `G`. -/
noncomputable def tail (D : ℕ) (θ G H' A' : ℝ) : ℝ :=
  if 0 < G then ∑ j ∈ Finset.range D, log (1 + j * θ) - D * log (θ * H') - 1 / θ * log (H' / A')
  else if G = 0 then part D θ H' A' else 0

lemma shrink {G : ℝ} (hG : 0 < G) : Tendsto (fun s : ℝ => exp (-(s * G))) atTop (𝓝 0) :=
  tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const hG))

lemma inner_limit {x : ℝ → ℝ} {X : ℝ} (hG : 0 < G) (h : Tendsto (fun s => exp (-(s * G)) * x s) atTop (𝓝 X)) :
    Tendsto (fun s => exp (-(s * G)) + θ * (exp (-(s * G)) * x s)) atTop (𝓝 (θ * X)) := by
  simpa using (shrink hG).add (h.const_mul θ)

/-- **A group that tends to a number.** Its failures have the rate `G`, the largest; where `G > 0` it has a late
entry with that rate. -/
lemma group_tends (hθ : 0 < θ) (hc : ∀ i ∈ I, 0 ≤ c i) (he : ∀ i ∈ I, 0 ≤ e i) (hr : ∀ i ∈ I, r i ≤ G)
    (hG : 0 ≤ G ∨ D = 0) (hH : 0 < G → 0 < ∑ i ∈ I with r i = G, c i) (hA : 0 < G → 0 < ∑ i ∈ I with r i = G, e i) :
    Tendsto (fun s => s * (D * G) + part D θ (grow I c r s) (grow I e r s)) atTop
      (𝓝 (tail D θ G (∑ i ∈ I with r i = G, c i) (∑ i ∈ I with r i = G, e i))) := by
  have lc := grow_limit I c hr
  have le := grow_limit I e hr
  unfold tail
  split_ifs with h1 h2
  · have H0 := hH h1
    have A0 := hA h1
    simp only [part_growth hθ hc he _ G]
    have t1 := (inner_limit (θ := θ) h1 lc).log (by positivity)
    have t2 := (inner_limit (θ := θ) h1 le).log (by positivity)
    have := ((tendsto_const_nhds (x := ∑ j ∈ Finset.range D, log (1 + j * θ))).sub
      (t1.const_mul (D + 1 / θ))).add (t2.const_mul (1 / θ))
    refine (this.congr fun s => ?_).trans (le_of_eq ?_)
    · ring
    · congr 1
      rw [log_div H0.ne' A0.ne', log_mul hθ.ne' H0.ne', log_mul hθ.ne' A0.ne']; ring
  · subst h2
    simp only [mul_zero, neg_zero, exp_zero, one_mul, zero_add] at lc le ⊢
    have pc : 0 ≤ ∑ i ∈ I with r i = 0, c i := Finset.sum_nonneg fun i hi => hc i (Finset.mem_filter.mp hi).1
    have pe : 0 ≤ ∑ i ∈ I with r i = 0, e i := Finset.sum_nonneg fun i hi => he i (Finset.mem_filter.mp hi).1
    unfold part
    exact ((tendsto_const_nhds).sub ((((lc.const_mul θ).const_add 1).log (by positivity)).const_mul _)).add
      ((((le.const_mul θ).const_add 1).log (by positivity)).const_mul _)
  · have hn : G < 0 := lt_of_le_of_ne (not_lt.mp h1) h2
    have hD : D = 0 := hG.resolve_left (not_le.mpr hn)
    subst hD
    have z (c : ι → ℝ) : Tendsto (grow I c r) atTop (𝓝 0) := by
      have : Tendsto (grow I c r) atTop (𝓝 (∑ i ∈ I, c i * 0)) := by
        refine tendsto_finsetSum _ fun i hi => ?_
        have hi : r i < 0 := (hr i hi).trans_lt hn
        exact (tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg hi)).const_mul (c i)
      simpa using this
    have := ((((z c).const_mul θ).const_add 1).log (by simp)).const_mul (((0 : ℕ) : ℝ) + 1 / θ)
    have t2 := ((((z e).const_mul θ).const_add 1).log (by simp)).const_mul (1 / θ)
    have := (this.neg).add t2
    simp only [mul_zero, add_zero, log_one, neg_zero] at this
    refine this.congr fun s => ?_
    simp [part]

/-- **A group that falls without end**: a failure has a rate below `G`, or `G < 0` with a failure, or `G > 0`
without a late entry that has it. `R` is the sum of the failures' rates. -/
lemma group_falls (hθ : 0 < θ) (hc : ∀ i ∈ I, 0 ≤ c i) (he : ∀ i ∈ I, 0 ≤ e i) (hr : ∀ i ∈ I, r i ≤ G)
    (hH : 0 < ∑ i ∈ I with r i = G, c i) {R : ℝ} (hR : R ≤ D * G)
    (h : R < D * G ∧ 0 ≤ G ∨ G < 0 ∧ 1 ≤ D ∨ 0 < G ∧ ∑ i ∈ I with r i = G, e i = 0) :
    Tendsto (fun s => s * R + part D θ (grow I c r s) (grow I e r s)) atTop atBot := by
  have lc := grow_limit I c hr
  have le := grow_limit I e hr
  have pe : 0 ≤ ∑ i ∈ I with r i = G, e i := Finset.sum_nonneg fun i hi => he i (Finset.mem_filter.mp hi).1
  by_cases hG : G < 0
  · -- the hazards go to 0 and the failures fall
    have hD : 1 ≤ D := by
      rcases h with h | h | h
      · linarith [h.2]
      · exact h.2
      · linarith [h.1]
    have hR0 : R < 0 := hR.trans_lt (mul_neg_of_pos_of_neg (by exact_mod_cast hD) hG)
    have z (c : ι → ℝ) : Tendsto (grow I c r) atTop (𝓝 0) := by
      have : Tendsto (grow I c r) atTop (𝓝 (∑ i ∈ I, c i * 0)) := by
        refine tendsto_finsetSum _ fun i hi => ?_
        have hi : r i < 0 := (hr i hi).trans_lt hG
        exact (tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg hi)).const_mul (c i)
      simpa using this
    have t : Tendsto (fun s => part D θ (grow I c r s) (grow I e r s)) atTop
        (𝓝 (∑ j ∈ Finset.range D, log (1 + j * θ) - (D + 1 / θ) * log (1 + θ * 0) + 1 / θ * log (1 + θ * 0))) :=
      ((tendsto_const_nhds).sub (((((z c).const_mul θ).const_add 1).log (by simp)).const_mul _)).add
        ((((z e).const_mul θ).const_add 1).log (by simp) |>.const_mul _)
    exact (tendsto_id.atTop_mul_const_of_neg hR0).atBot_add t
  push Not at hG
  have e1 (s : ℝ) : s * R + part D θ (grow I c r s) (grow I e r s) = s * (R - D * G) +
      ((∑ j ∈ Finset.range D, log (1 + j * θ) -
        (D + 1 / θ) * log (exp (-(s * G)) + θ * (exp (-(s * G)) * grow I c r s))) +
      1 / θ * log (exp (-(s * G)) + θ * (exp (-(s * G)) * grow I e r s))) := by
    rw [part_growth hθ hc he s G]; ring
  simp only [e1]
  -- what is taken off for the hazards tends to a number
  have t1 : ∃ x, Tendsto (fun s => ∑ j ∈ Finset.range D, log (1 + j * θ) -
      (D + 1 / θ) * log (exp (-(s * G)) + θ * (exp (-(s * G)) * grow I c r s))) atTop (𝓝 x) := by
    rcases hG.eq_or_lt with h0 | h0
    · subst h0
      simp only [mul_zero, neg_zero, exp_zero, one_mul] at lc ⊢
      exact ⟨_, tendsto_const_nhds.sub ((((lc.const_mul θ).const_add 1).log (by positivity)).const_mul _)⟩
    · exact ⟨_, tendsto_const_nhds.sub (((inner_limit (θ := θ) h0 lc).log (by positivity)).const_mul _)⟩
  obtain ⟨x, t1⟩ := t1
  by_cases hA : 0 < G ∧ ∑ i ∈ I with r i = G, e i = 0
  · -- the entries fall behind
    have t2 : Tendsto (fun s => 1 / θ * log (exp (-(s * G)) + θ * (exp (-(s * G)) * grow I e r s))) atTop atBot := by
      refine Tendsto.const_mul_atBot (by positivity) (tendsto_log_nhdsNE_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩))
      · have := inner_limit (θ := θ) hA.1 le
        rwa [hA.2, mul_zero] at this
      · refine Eventually.of_forall fun s => ?_
        have := grow_nonneg (r := r) he s
        exact ne_of_gt (by positivity)
    have t3 := t1.add_atBot t2
    refine tendsto_atBot_mono' _ ?_ t3
    filter_upwards [eventually_ge_atTop 0] with s hs
    have : s * (R - D * G) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hs (by linarith)
    linarith
  · have hlt : R < D * G := by
      rcases h with h | h | h
      · exact h.1
      · linarith [h.1]
      · exact absurd h hA
    have t2 : ∃ x, Tendsto (fun s => 1 / θ * log (exp (-(s * G)) + θ * (exp (-(s * G)) * grow I e r s))) atTop (𝓝 x) := by
      rcases hG.eq_or_lt with h0 | h0
      · subst h0
        simp only [mul_zero, neg_zero, exp_zero, one_mul] at le ⊢
        exact ⟨_, (((le.const_mul θ).const_add 1).log (by positivity)).const_mul _⟩
      · have : 0 < ∑ i ∈ I with r i = G, e i := lt_of_le_of_ne pe fun h => hA ⟨h0, h.symm⟩
        exact ⟨_, ((inner_limit (θ := θ) h0 le).log (by positivity)).const_mul _⟩
    obtain ⟨y, t2⟩ := t2
    exact (tendsto_id.atTop_mul_const_of_neg (by linarith : R - D * G < 0)).atBot_add (t1.add t2)

/-- A sum of functions that each tend to a number or fall without end, one of the second kind among them. -/
lemma sum_falls {γ : Type*} [Fintype γ] {f : γ → ℝ → ℝ}
    (h : ∀ g, (∃ x, Tendsto (f g) atTop (𝓝 x)) ∨ Tendsto (f g) atTop atBot) (h1 : ∃ g, Tendsto (f g) atTop atBot) :
    Tendsto (fun s => ∑ g, f g s) atTop atBot := by
  classical
  obtain ⟨g₀, h₀⟩ := h1
  have rest : ∀ T : Finset γ, ∃ x : ℝ, ∀ᶠ s in atTop, ∑ g ∈ T, f g s ≤ x := by
    intro T
    induction T using Finset.induction_on with
    | empty => exact ⟨0, by simp⟩
    | insert g T hg ih =>
      obtain ⟨x, hx⟩ := ih
      obtain ⟨y, hy⟩ : ∃ y, ∀ᶠ s in atTop, f g s ≤ y := by
        rcases h g with ⟨y, hy⟩ | hy
        · exact ⟨y + 1, hy.eventually_le_const (by linarith)⟩
        · exact ⟨0, hy.eventually_le_atBot 0⟩
      refine ⟨y + x, ?_⟩
      filter_upwards [hx, hy] with s h1 h2
      rw [Finset.sum_insert hg]; linarith
  obtain ⟨x, hx⟩ := rest (Finset.univ.erase g₀)
  refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right _ x h₀)
  filter_upwards [hx] with s hs
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ g₀)]; linarith

/-! ## The data -/

/-- The data of Theorem 23. `κ` are the parameters: for each cause its level, its coefficients and its shapes. An
atom is a cause and a unit at the age it left: `cum i φ` is `Λ_k` there, `ent i φ` at the unit's entry, and `haz f φ`
the log of its derivative at a failure, all of the shapes alone. `y i ⬝ᵥ φ` is `a_k + z ⬝ β_k`. -/
structure Growing (κ ι γ F : Type*) where
  y : ι → κ → ℝ
  group : ι → γ
  «at» : F → ι
  isShape : κ → Prop
  late : ι → Prop
  cum : ι → (κ → ℝ) → ℝ
  ent : ι → (κ → ℝ) → ℝ
  haz : F → (κ → ℝ) → ℝ
  cum_pos : ∀ i φ, 0 < cum i φ
  ent_pos : ∀ i φ, late i → 0 < ent i φ
  ent_zero : ∀ i φ, ¬ late i → ent i φ = 0
  ent_le : ∀ i φ, ent i φ ≤ cum i φ
  cum_shape : ∀ i φ φ', (∀ k, isShape k → φ k = φ' k) → cum i φ = cum i φ'
  ent_shape : ∀ i φ φ', (∀ k, isShape k → φ k = φ' k) → ent i φ = ent i φ'
  haz_shape : ∀ f φ φ', (∀ k, isShape k → φ k = φ' k) → haz f φ = haz f φ'

variable {κ γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]

namespace Growing

variable (d : Growing κ ι γ F)

/-- The atoms of a group. -/
def atoms (g : γ) : Finset ι := Finset.univ.filter fun i => d.group i = g

/-- The failures of a group. -/
def deaths (g : γ) : Finset F := Finset.univ.filter fun f => d.group (d.at f) = g

/-- The cumulative hazard of an atom, and that at the entry. -/
noncomputable def hazard (φ : κ → ℝ) (i : ι) : ℝ := exp (d.y i ⬝ᵥ φ) * d.cum i φ

/-- See `hazard`. -/
noncomputable def entry (φ : κ → ℝ) (i : ι) : ℝ := exp (d.y i ⬝ᵥ φ) * d.ent i φ

/-- The log-likelihood for the gamma. -/
noncomputable def lik (φ : κ → ℝ) (θ : ℝ) : ℝ := ∑ g, (∑ f ∈ d.deaths g, (d.y (d.at f) ⬝ᵥ φ + d.haz f φ) +
  part (d.deaths g).card θ (∑ i ∈ d.atoms g, d.hazard φ i) (∑ i ∈ d.atoms g, d.entry φ i))

/-- A way moves no shape. -/
def IsWay (w : κ → ℝ) : Prop := ∀ k, d.isShape k → w k = 0

open Classical in
/-- `G_g`: the largest rate of a cause and a unit of the group (0 for a group without a unit). -/
noncomputable def top (w : κ → ℝ) (g : γ) : ℝ :=
  if h : (d.atoms g).Nonempty then (d.atoms g).sup' h fun i => d.y i ⬝ᵥ w else 0

open Classical in
/-- `H'_g`: the hazards of the group over the causes and units with the rate `G_g`. -/
noncomputable def mainHazard (φ w : κ → ℝ) (g : γ) : ℝ := ∑ i ∈ d.atoms g with d.y i ⬝ᵥ w = d.top w g, d.hazard φ i

open Classical in
/-- `A'_g`: the same at the entries. -/
noncomputable def mainEntry (φ w : κ → ℝ) (g : γ) : ℝ := ∑ i ∈ d.atoms g with d.y i ⬝ᵥ w = d.top w g, d.entry φ i

/-- What a group adds to `ℓ_w`. -/
noncomputable def term (w φ : κ → ℝ) (θ : ℝ) (g : γ) : ℝ := ∑ f ∈ d.deaths g, (d.y (d.at f) ⬝ᵥ φ + d.haz f φ) +
  tail (d.deaths g).card θ (d.top w g) (d.mainHazard φ w g) (d.mainEntry φ w g)

/-- The conditions of (a): the failures of each group have the rate `G_g`, which is not below 0 in a group with a
failure; and where it is above 0 a late entry has it (`A'_g > 0`). -/
structure Meets (w : κ → ℝ) : Prop where
  fail : ∀ f, d.y (d.at f) ⬝ᵥ w = d.top w (d.group (d.at f))
  nonneg : ∀ f, 0 ≤ d.top w (d.group (d.at f))
  late : ∀ g, 0 < d.top w g → ∃ i, d.group i = g ∧ d.late i ∧ d.y i ⬝ᵥ w = d.top w g

end Growing

variable (d : Growing κ ι γ F)

lemma hazard_pos (φ : κ → ℝ) (i : ι) : 0 < d.hazard φ i := mul_pos (exp_pos _) (d.cum_pos i φ)

lemma entry_nonneg (φ : κ → ℝ) (i : ι) : 0 ≤ d.entry φ i := by
  unfold Growing.entry
  by_cases h : d.late i
  · have := d.ent_pos i φ h; positivity
  · rw [d.ent_zero i φ h, mul_zero]

lemma entry_pos (φ : κ → ℝ) {i : ι} (h : d.late i) : 0 < d.entry φ i := mul_pos (exp_pos _) (d.ent_pos i φ h)

lemma entry_le (φ : κ → ℝ) (i : ι) : d.entry φ i ≤ d.hazard φ i :=
  mul_le_mul_of_nonneg_left (d.ent_le i φ) (exp_pos _).le

lemma mem_atoms {g : γ} {i : ι} : i ∈ d.atoms g ↔ d.group i = g := by simp [Growing.atoms]

lemma mem_deaths {g : γ} {f : F} : f ∈ d.deaths g ↔ d.group (d.at f) = g := by simp [Growing.deaths]

lemma rate_le_top (w : κ → ℝ) (i : ι) : d.y i ⬝ᵥ w ≤ d.top w (d.group i) := by
  have h : (d.atoms (d.group i)).Nonempty := ⟨i, (mem_atoms d).mpr rfl⟩
  rw [Growing.top, dite_eq_left h]
  exact Finset.le_sup' (fun i => d.y i ⬝ᵥ w) ((mem_atoms d).mpr rfl)

lemma top_attained (w : κ → ℝ) (i₀ : ι) : ∃ i, d.group i = d.group i₀ ∧ d.y i ⬝ᵥ w = d.top w (d.group i₀) := by
  have h : (d.atoms (d.group i₀)).Nonempty := ⟨i₀, (mem_atoms d).mpr rfl⟩
  obtain ⟨i, hi, e⟩ := Finset.exists_mem_eq_sup' h fun i => d.y i ⬝ᵥ w
  exact ⟨i, (mem_atoms d).mp hi, by rw [Growing.top, dite_eq_left h, e]⟩

lemma top_unique {w : κ → ℝ} {i₀ : ι} {G : ℝ} (h1 : ∀ i, d.group i = d.group i₀ → d.y i ⬝ᵥ w ≤ G)
    (h2 : ∃ i, d.group i = d.group i₀ ∧ d.y i ⬝ᵥ w = G) : d.top w (d.group i₀) = G := by
  obtain ⟨i, hi, e⟩ := top_attained d w i₀
  obtain ⟨j, hj, e'⟩ := h2
  refine le_antisymm (by rw [← e]; exact h1 i hi) ?_
  rw [← e', ← hj]; exact rate_le_top d w j

lemma mainHazard_pos (φ w : κ → ℝ) (i₀ : ι) : 0 < d.mainHazard φ w (d.group i₀) := by
  classical
  obtain ⟨i, hi, e⟩ := top_attained d w i₀
  exact Finset.sum_pos (fun i _ => hazard_pos d φ i) ⟨i, by simp [mem_atoms, hi, e]⟩

lemma mainEntry_nonneg (φ w : κ → ℝ) (g : γ) : 0 ≤ d.mainEntry φ w g := Finset.sum_nonneg fun i _ => entry_nonneg d φ i

lemma mainEntry_pos (φ : κ → ℝ) {w : κ → ℝ} {g : γ} (h : ∃ i, d.group i = g ∧ d.late i ∧ d.y i ⬝ᵥ w = d.top w g) :
    0 < d.mainEntry φ w g := by
  classical
  obtain ⟨i, hi, hl, e⟩ := h
  exact Finset.sum_pos' (fun i _ => entry_nonneg d φ i) ⟨i, by simp [mem_atoms, hi, e], entry_pos d φ hl⟩

lemma top_empty {g : γ} (h : ¬ ∃ i, d.group i = g) (w : κ → ℝ) : d.atoms g = ∅ ∧ d.deaths g = ∅ ∧ d.top w g = 0 := by
  have h1 : d.atoms g = ∅ := by
    rw [Finset.eq_empty_iff_forall_notMem]; exact fun i hi => h ⟨i, (mem_atoms d).mp hi⟩
  refine ⟨h1, ?_, ?_⟩
  · rw [Finset.eq_empty_iff_forall_notMem]; exact fun f hf => h ⟨_, (mem_deaths d).mp hf⟩
  · rw [Growing.top, dite_eq_right (by rw [h1]; simp)]

/-- Along a way the hazards grow with their rates. -/
lemma along {w : κ → ℝ} (hw : d.IsWay w) (φ : κ → ℝ) (s : ℝ) :
    (∀ i, d.hazard (φ + s • w) i = d.hazard φ i * exp (s * (d.y i ⬝ᵥ w))) ∧
    (∀ i, d.entry (φ + s • w) i = d.entry φ i * exp (s * (d.y i ⬝ᵥ w))) ∧
    ∀ f, d.y (d.at f) ⬝ᵥ (φ + s • w) + d.haz f (φ + s • w) =
      d.y (d.at f) ⬝ᵥ φ + d.haz f φ + s * (d.y (d.at f) ⬝ᵥ w) := by
  have h : ∀ k, d.isShape k → (φ + s • w) k = φ k := fun k hk => by simp [hw k hk]
  have e (i : ι) : exp (d.y i ⬝ᵥ (φ + s • w)) = exp (d.y i ⬝ᵥ φ) * exp (s * (d.y i ⬝ᵥ w)) := by
    rw [← exp_add, dotProduct_add, dotProduct_smul, smul_eq_mul]
  refine ⟨fun i => ?_, fun i => ?_, fun f => ?_⟩
  · unfold Growing.hazard; rw [e, d.cum_shape i _ φ h]; ring
  · unfold Growing.entry; rw [e, d.ent_shape i _ φ h]; ring
  · rw [d.haz_shape f _ φ h, dotProduct_add, dotProduct_smul, smul_eq_mul]; ring

/-- A group's share of the log-likelihood along a way. -/
lemma group_along {w : κ → ℝ} (hw : d.IsWay w) (φ : κ → ℝ) (θ s : ℝ) (g : γ) :
    ∑ f ∈ d.deaths g, (d.y (d.at f) ⬝ᵥ (φ + s • w) + d.haz f (φ + s • w)) +
      part (d.deaths g).card θ (∑ i ∈ d.atoms g, d.hazard (φ + s • w) i) (∑ i ∈ d.atoms g, d.entry (φ + s • w) i) =
    ∑ f ∈ d.deaths g, (d.y (d.at f) ⬝ᵥ φ + d.haz f φ) + (s * ∑ f ∈ d.deaths g, d.y (d.at f) ⬝ᵥ w +
      part (d.deaths g).card θ (grow (d.atoms g) (d.hazard φ) (fun i => d.y i ⬝ᵥ w) s)
        (grow (d.atoms g) (d.entry φ) (fun i => d.y i ⬝ᵥ w) s)) := by
  obtain ⟨h1, h2, h3⟩ := along d hw φ s
  simp only [h1, h2, h3, grow]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]; ring

/-- **Theorem 23 (a)** of `frailty.rst`. *(Hazards of some groups alone.)* Along a way that meets the conditions the
log-likelihood of a gamma frailty with several causes and entry by groups tends to `ℓ_w(φ, θ)`, the sum of the
groups' terms; along every other it tends to `-∞`. -/
theorem ways_limit {w : κ → ℝ} (hw : d.IsWay w) (φ : κ → ℝ) {θ : ℝ} (hθ : 0 < θ) :
    (d.Meets w → Tendsto (fun s : ℝ => d.lik (φ + s • w) θ) atTop (𝓝 (∑ g, d.term w φ θ g))) ∧
    (¬ d.Meets w → Tendsto (fun s : ℝ => d.lik (φ + s • w) θ) atTop atBot) := by
  classical
  have hc (g : γ) : ∀ i ∈ d.atoms g, 0 ≤ d.hazard φ i := fun i _ => (hazard_pos d φ i).le
  have he (g : γ) : ∀ i ∈ d.atoms g, 0 ≤ d.entry φ i := fun i _ => entry_nonneg d φ i
  have hr (g : γ) : ∀ i ∈ d.atoms g, d.y i ⬝ᵥ w ≤ d.top w g := fun i hi => by
    rw [← (mem_atoms d).mp hi]; exact rate_le_top d w i
  have inhab (g : γ) (h : 0 < d.top w g) : ∃ i, d.group i = g := by
    by_contra hn; rw [(top_empty d hn w).2.2] at h; exact lt_irrefl _ h
  -- one group, where the conditions hold in it
  have good (g : γ) (h1 : ∀ f ∈ d.deaths g, d.y (d.at f) ⬝ᵥ w = d.top w g) (h2 : (d.deaths g).Nonempty → 0 ≤ d.top w g)
      (h3 : 0 < d.top w g → ∃ i, d.group i = g ∧ d.late i ∧ d.y i ⬝ᵥ w = d.top w g) :
      Tendsto (fun s : ℝ => ∑ f ∈ d.deaths g, (d.y (d.at f) ⬝ᵥ (φ + s • w) + d.haz f (φ + s • w)) +
        part (d.deaths g).card θ (∑ i ∈ d.atoms g, d.hazard (φ + s • w) i) (∑ i ∈ d.atoms g, d.entry (φ + s • w) i))
        atTop (𝓝 (d.term w φ θ g)) := by
    simp only [group_along d hw]
    rw [Finset.sum_congr rfl h1, Finset.sum_const, nsmul_eq_mul]
    refine (group_tends hθ (hc g) (he g) (hr g) ?_ (fun h => ?_) (fun h => ?_)).const_add _
    · rcases (d.deaths g).eq_empty_or_nonempty with h | h
      · right; rw [h, Finset.card_empty]
      · left; exact h2 h
    · obtain ⟨i, rfl⟩ := inhab g h; exact mainHazard_pos d φ w i
    · exact mainEntry_pos d φ (h3 h)
  constructor
  · intro hm
    unfold Growing.lik
    refine tendsto_finsetSum _ fun g _ => good g (fun f hf => ?_) (fun ⟨f, hf⟩ => ?_) (hm.late g)
    · have := hm.fail f; rwa [(mem_deaths d).mp hf] at this
    · have := hm.nonneg f; rwa [(mem_deaths d).mp hf] at this
  · intro hm
    unfold Growing.lik
    -- a group where they fail
    have bad (g : γ) (h : ¬ ((∀ f ∈ d.deaths g, d.y (d.at f) ⬝ᵥ w = d.top w g) ∧ ((d.deaths g).Nonempty → 0 ≤ d.top w g) ∧
        (0 < d.top w g → ∃ i, d.group i = g ∧ d.late i ∧ d.y i ⬝ᵥ w = d.top w g))) :
        Tendsto (fun s : ℝ => ∑ f ∈ d.deaths g, (d.y (d.at f) ⬝ᵥ (φ + s • w) + d.haz f (φ + s • w)) +
          part (d.deaths g).card θ (∑ i ∈ d.atoms g, d.hazard (φ + s • w) i) (∑ i ∈ d.atoms g, d.entry (φ + s • w) i))
          atTop atBot := by
      have hi : ∃ i, d.group i = g := by
        by_contra hn
        obtain ⟨-, e2, e3⟩ := top_empty d hn w
        exact h ⟨by simp [e2], by simp [e2], fun h => by rw [e3] at h; exact absurd h (lt_irrefl _)⟩
      obtain ⟨i₀, rfl⟩ := hi
      set g := d.group i₀
      simp only [group_along d hw]
      have R1 : ∑ f ∈ d.deaths g, d.y (d.at f) ⬝ᵥ w ≤ (d.deaths g).card * d.top w g := by
        rw [← nsmul_eq_mul]
        exact Finset.sum_le_card_nsmul _ _ _ fun f hf => by
          rw [← (mem_deaths d).mp hf]; exact rate_le_top d w _
      refine tendsto_const_nhds.add_atBot
        (group_falls hθ (hc g) (he g) (hr g) (mainHazard_pos d φ w i₀) R1 ?_)
      by_cases c0 : (d.deaths g).Nonempty → 0 ≤ d.top w g
      · by_cases c1 : ∀ f ∈ d.deaths g, d.y (d.at f) ⬝ᵥ w = d.top w g
        · have c2 : ¬ (0 < d.top w g → ∃ i, d.group i = g ∧ d.late i ∧ d.y i ⬝ᵥ w = d.top w g) := fun c2 => h ⟨c1, c0, c2⟩
          push Not at c2
          right; right
          refine ⟨c2.1, Finset.sum_eq_zero fun i hi => ?_⟩
          have hi := Finset.mem_filter.mp hi
          have : ¬ d.late i := fun hl => c2.2 i ((mem_atoms d).mp hi.1) hl hi.2
          unfold Growing.entry; rw [d.ent_zero i φ this, mul_zero]
        · push Not at c1
          obtain ⟨f, hf, hne⟩ := c1
          left
          refine ⟨?_, c0 ⟨f, hf⟩⟩
          rw [← nsmul_eq_mul, ← Finset.sum_const]
          have le : ∀ f ∈ d.deaths g, d.y (d.at f) ⬝ᵥ w ≤ d.top w g := fun f hf => by
            rw [← (mem_deaths d).mp hf]; exact rate_le_top d w _
          exact Finset.sum_lt_sum le ⟨f, hf, lt_of_le_of_ne (le f hf) hne⟩
      · push Not at c0
        right; left; exact ⟨c0.2, Finset.card_pos.mpr c0.1⟩
    refine sum_falls (fun g => ?_) ?_
    · by_cases h : (∀ f ∈ d.deaths g, d.y (d.at f) ⬝ᵥ w = d.top w g) ∧ ((d.deaths g).Nonempty → 0 ≤ d.top w g) ∧
        (0 < d.top w g → ∃ i, d.group i = g ∧ d.late i ∧ d.y i ⬝ᵥ w = d.top w g)
      · exact Or.inl ⟨_, good g h.1 h.2.1 h.2.2⟩
      · exact Or.inr (bad g h)
    · by_contra hn
      push Not at hn
      refine hm ⟨fun f => ?_, fun f => ?_, fun g => ?_⟩
      · by_contra hf
        exact hn _ (bad _ fun h => hf (h.1 f ((mem_deaths d).mpr rfl)))
      · by_contra hf
        exact hn _ (bad _ fun h => hf (h.2.1 ⟨f, (mem_deaths d).mpr rfl⟩))
      · by_contra hf
        exact hn _ (bad g fun h => hf h.2.2)

#print axioms ways_limit

end Surpyval.FrailtyWays
