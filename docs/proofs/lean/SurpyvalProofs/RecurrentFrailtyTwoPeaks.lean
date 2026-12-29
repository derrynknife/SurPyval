import SurpyvalProofs.RecurrentFrailtyBest
import SurpyvalProofs.RecurrentFrailtyFinite

/-!
# Recurrent events with a gamma frailty: two peaks

Theorem 7 of `recurrent_frailty.rst`: data for which the likelihood has a peak at a variance of 0 and a higher
one above 0, for the power law (`CrowAMSAA`, `Duane`), the log-linear intensity (`CoxLewis`), a baseline of jumps
(`RecurrentCoxFrailty`) and `pooled_rate` for rates.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyBest Surpyval.RecurrentFrailtyFinite

set_option linter.unusedSectionVars false
set_option maxRecDepth 8000

namespace Surpyval.RecurrentFrailtyTwoPeaks

/-! ## Next to a variance of 0 -/

lemma log_ge (x : ℝ) (hx : 0 ≤ x) : x - x ^ 2 / 2 ≤ log (1 + x) := by
  refine le_trans ?_ (le_log_one_add_of_nonneg hx)
  rw [le_div_iff₀ (by linarith)]
  nlinarith [mul_nonneg hx (sq_nonneg x)]

/-- What a cluster adds next to a variance of 0, from above. -/
lemma adds_le {θ A : ℝ} (hθ : 0 ≤ θ) (hA : 0 ≤ A) (n : ℕ) :
    psi (gammaLaw θ) n A ≤ -A + θ * (((n - A) ^ 2 - n) / 2 + θ * (n * A ^ 2 / 2)) := by
  rcases hθ.eq_or_lt with rfl | hθ
  · rw [gammaLaw_zero, psi, mass_dirac, log_exp]; simp
  rw [RecurrentFrailtyUnbounded.recurrent_gamma_adds hθ n hA]
  have h1 : ∑ k ∈ Finset.range n, log (1 + (k : ℝ) * θ) ≤ θ * (n * (n - 1) / 2) := by
    calc _ ≤ ∑ k ∈ Finset.range n, (k : ℝ) * θ := Finset.sum_le_sum fun k _ => by
          have := log_le_sub_one_of_pos (show 0 < 1 + (k : ℝ) * θ by positivity); linarith
      _ = _ := by
          rw [← Finset.sum_mul, mul_comm]
          congr 1
          induction n with
          | zero => simp
          | succ n ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  have h2 := log_ge (θ * A) (by positivity)
  have h3 := mul_le_mul_of_nonneg_left h2 (show 0 ≤ (n : ℝ) + 1 / θ by positivity)
  have h4 : ((n : ℝ) + 1 / θ) * (θ * A - (θ * A) ^ 2 / 2) = A - θ * A ^ 2 / 2 + n * θ * A - n * θ ^ 2 * A ^ 2 / 2 := by
    field_simp; ring
  linarith

section general
variable {X γ : Type*} [TopologicalSpace X] [Fintype γ]

/-- A log-likelihood of clusters with `n g` events and the integrated intensities `A x g`. -/
noncomputable def total (ev : X → ℝ) (A : X → γ → ℝ) (n : γ → ℕ) (x : X) (θ : ℝ) : ℝ :=
  ev x + ∑ g, psi (gammaLaw θ) (n g) (A x g)

/-- Where the counts spread less than Poisson counts about the best fit without a frailty, that fit is a peak
at a variance of 0, and a strict one. -/
lemma peak_at_zero {ev : X → ℝ} {A : X → γ → ℝ} {n : γ → ℕ} {S : Set X} {x₀ : X} (hS : S ∈ 𝓝 x₀)
    (hA : ∀ g, ContinuousAt (fun x => A x g) x₀) (hA0 : ∀ x ∈ S, ∀ g, 0 ≤ A x g)
    (hbest : ∀ x ∈ S, x ≠ x₀ → total ev A n x 0 < total ev A n x₀ 0)
    (hneg : ∑ g, ((n g - A x₀ g) ^ 2 - n g) < 0) :
    ∀ᶠ p : X × ℝ in 𝓝 (x₀, 0), 0 ≤ p.2 → p ≠ (x₀, 0) → total ev A n p.1 p.2 < total ev A n x₀ 0 := by
  set s : X × ℝ → ℝ := fun p => ∑ g, (((n g - A p.1 g) ^ 2 - n g) / 2 + p.2 * (n g * A p.1 g ^ 2 / 2)) with hs
  have hc : ContinuousAt s (x₀, 0) := by
    refine tendsto_finsetSum _ fun g _ => ?_
    have h1 : ContinuousAt (fun p : X × ℝ => A p.1 g) (x₀, 0) := 
      ContinuousAt.comp (g := fun x => A x g) (f := Prod.fst) (x := (x₀, (0 : ℝ))) (hA g) continuousAt_fst
    have h2 : ContinuousAt (fun p : X × ℝ => p.2) (x₀, 0) := continuousAt_snd
    exact ((((continuousAt_const.sub h1).pow 2).sub continuousAt_const).div_const 2).add
      (h2.mul ((continuousAt_const.mul (h1.pow 2)).div_const 2))
  have h0 : s (x₀, 0) < 0 := by
    simp only [hs, zero_mul, add_zero, ← Finset.sum_div]; linarith
  have hS' : ∀ᶠ p : X × ℝ in 𝓝 (x₀, 0), p.1 ∈ S := continuousAt_fst.eventually hS
  filter_upwards [hc.eventually (gt_mem_nhds h0), hS'] with p h1 h2 hθ hne
  have h3 : total ev A n p.1 p.2 ≤ total ev A n p.1 0 + p.2 * s p := by
    have h4 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => adds_le hθ (hA0 p.1 h2 g) (n g)
    have h5 : ∀ g, psi (gammaLaw 0) (n g) (A p.1 g) = -A p.1 g := fun g => by
      rw [gammaLaw_zero, psi, mass_dirac, log_exp]
    simp only [total, h5, hs, Finset.mul_sum]
    rw [Finset.sum_add_distrib] at h4
    linarith
  rcases hθ.eq_or_lt with h4 | h4
  · have h5 : p.1 ≠ x₀ := fun h => hne (Prod.ext h h4.symm)
    rw [← h4] at h3 ⊢
    exact hbest p.1 h2 h5
  · have h5 := mul_neg_of_pos_of_neg h4 h1
    by_cases h6 : p.1 = x₀
    · rw [h6] at h3 ⊢; linarith
    · linarith [hbest p.1 h2 h6]

end general

/-! ## The counts of the example -/

/-- The clusters: one large one, five with two events, and ninety-five with none. -/
abbrev Cl := Unit ⊕ Fin 5 ⊕ Fin 95

/-- Their events. -/
def cnt : Cl → ℕ := Sum.elim (fun _ => 100) (Sum.elim (fun _ => 2) fun _ => 0)

/-- What is expected of them. -/
noncomputable def expd : Cl → ℝ := Sum.elim (fun _ => 100) (Sum.elim (fun _ => 1 / 10) fun _ => 1 / 10)

lemma cnt_spread : ∑ g, ((cnt g - expd g) ^ 2 - (cnt g : ℝ)) < 0 := by
  simp [cnt, expd, Fintype.sum_sum_type]; norm_num

lemma cnt_expd : ∑ g, (cnt g : ℝ) = ∑ g, expd g := by
  simp [cnt, expd, Fintype.sum_sum_type]; norm_num

lemma adds_at_one (n : ℕ) {A : ℝ} (hA : 0 ≤ A) : psi (gammaLaw 1) n A = log n.factorial - (n + 1) * log (1 + A) := by
  rw [RecurrentFrailtyUnbounded.recurrent_gamma_adds one_pos n hA]
  have : ∑ k ∈ Finset.range n, log (1 + (k : ℝ) * 1) = log n.factorial := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ih, Nat.factorial_succ, Nat.cast_mul, log_mul (by positivity) (by positivity)]
      push_cast; rw [mul_one, add_comm (1 : ℝ)]; ring
  rw [this, one_mul]; norm_num

/-- With the same exposures a variance of 1 is more likely than one of 0. -/
lemma cnt_higher : ∑ g, psi (gammaLaw 0) (cnt g) (expd g) < ∑ g, psi (gammaLaw 1) (cnt g) (expd g) := by
  have h5 : ∀ g, psi (gammaLaw 0) (cnt g) (expd g) = -expd g := fun g => by
    rw [gammaLaw_zero, psi, mass_dirac, log_exp]
  simp only [h5, Fintype.sum_sum_type]
  simp only [cnt, expd, Sum.elim_inl, Sum.elim_inr, Finset.sum_const, Finset.card_univ, Fintype.card_unit, Fintype.card_fin]
  rw [adds_at_one 100 (by norm_num), adds_at_one 2 (by norm_num), adds_at_one 0 (by norm_num)]
  have key : log (101 ^ 101 * (11 / 10) ^ 110) < 110 + log ((Nat.factorial 100 : ℝ) * 2 ^ 5) := by
    rw [← log_exp 110, ← log_mul (exp_pos _).ne' (by positivity)]
    refine log_lt_log (by positivity) ?_
    have h1 : (2.7182818283 : ℝ) ^ 110 < exp 110 := by
      rw [show (110 : ℝ) = ((110 : ℕ) : ℝ) * 1 by norm_num, exp_natCast_mul]
      exact pow_lt_pow_left₀ exp_one_gt_d9 (by norm_num) (by norm_num)
    refine lt_trans ?_ (mul_lt_mul_of_pos_right h1 (by positivity))
    norm_num [Nat.factorial]
  rw [log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_pow, log_pow, log_pow] at key
  simp only [nsmul_eq_mul, Nat.factorial]
  norm_num [Nat.factorial] at key ⊢
  linarith

/-! ## The four models -/

/-- What Theorem 7 says of a log-likelihood `L` on the parameters `S`: `x₀` is a strict peak at a variance of 0,
and `(x₁, θ₁)`, with `θ₁ > 0`, is higher and a best answer. -/
def TwoPeaks {X : Type*} [TopologicalSpace X] (S : Set X) (L : X → ℝ → ℝ) : Prop :=
  ∃ x₀ ∈ S, (∀ᶠ p : X × ℝ in 𝓝 (x₀, 0), 0 ≤ p.2 → p ≠ (x₀, 0) → L p.1 p.2 < L x₀ 0) ∧
    ∃ x₁ ∈ S, ∃ θ₁, 0 < θ₁ ∧ L x₀ 0 < L x₁ θ₁ ∧ ∀ x ∈ S, ∀ θ, 0 ≤ θ → L x θ ≤ L x₁ θ₁

lemma two_peaks {X : Type*} [TopologicalSpace X] {S : Set X} (hS : IsOpen S) {ev : X → ℝ} {A : X → Cl → ℝ}
    {x₀ : X} (hx₀ : x₀ ∈ S) (hA : ∀ g, ContinuousAt (fun x => A x g) x₀) (hA0 : ∀ x ∈ S, ∀ g, 0 ≤ A x g)
    (he : ∀ g, A x₀ g = expd g) (hbest : ∀ x ∈ S, x ≠ x₀ → total ev A cnt x 0 < total ev A cnt x₀ 0)
    (hex : ∃ x₁ ∈ S, ∃ θ₁, 0 ≤ θ₁ ∧ ∀ x ∈ S, ∀ θ, 0 ≤ θ → total ev A cnt x θ ≤ total ev A cnt x₁ θ₁) :
    TwoPeaks S (total ev A cnt) := by
  obtain ⟨x₁, hx₁, θ₁, hθ₁, h1⟩ := hex
  have h2 : total ev A cnt x₀ 0 < total ev A cnt x₁ θ₁ := by
    refine lt_of_lt_of_le ?_ (h1 x₀ hx₀ 1 zero_le_one)
    unfold total
    simp only [he]
    linarith [cnt_higher]
  refine ⟨x₀, hx₀, peak_at_zero (hS.mem_nhds hx₀) hA hA0 hbest (by simp only [he]; exact cnt_spread),
    x₁, hx₁, θ₁, lt_of_le_of_ne hθ₁ fun h => ?_, h2, h1⟩
  rw [← h] at h2
  by_cases h3 : x₁ = x₀
  · rw [h3] at h2; exact lt_irrefl _ h2
  · exact absurd (hbest x₁ hx₁ h3) (not_lt.2 h2.le)

/-- **Theorem 7, `pooled_rate`** for rates, of recurrent_frailty.rst: with the exposures `expd` and the counts
`cnt` there are two peaks. -/
theorem recurrent_two_peaks_rates : TwoPeaks (Ioi 0) (rateLik cnt expd) := by
  have hT : ∀ g, 0 < expd g := by rintro (g | g | g) <;> simp [expd]
  have e : rateLik cnt expd = total (fun m => ∑ g, cnt g * log m) (fun m g => m * expd g) cnt := by
    ext m θ; unfold rateLik total; rw [Finset.sum_add_distrib]
  rw [e]
  refine two_peaks isOpen_Ioi (x₀ := 1) (mem_Ioi.2 one_pos) (fun g => by fun_prop)
    (fun m hm g => (mul_pos hm (hT g)).le) (fun g => one_mul _) (fun m hm hne => ?_) ?_
  · have hm : 0 < m := hm
    have h1 := log_lt_sub_one_of_pos hm hne
    have h5 : ∀ m : ℝ, ∀ g, psi (gammaLaw 0) (cnt g) (m * expd g) = -(m * expd g) := fun m g => by
      rw [gammaLaw_zero, psi, mass_dirac, log_exp]
    have h6 : ∀ g, psi (gammaLaw 0) (cnt g) (expd g) = -expd g := fun g => by simpa using h5 1 g
    simp only [total, h5, h6, log_one, mul_zero, Finset.sum_const_zero, one_mul, zero_add, Finset.sum_neg_distrib,
      ← Finset.sum_mul, ← Finset.mul_sum, ← cnt_expd]
    have h2 : (0 : ℝ) < ∑ g, (cnt g : ℝ) := by rw [cnt_expd]; exact Finset.sum_pos (fun g _ => hT g) ⟨.inl (), by simp⟩
    nlinarith
  · obtain ⟨m, θ, hm, hθ, h⟩ := (recurrent_rates_iff (x := cnt) hT).2 ⟨.inl (), by simp [cnt]⟩
    rw [e] at h
    exact ⟨m, hm, θ, hθ, h⟩

/-- The items: a thousand in the large cluster, and one in each of the others. -/
abbrev It := Fin 1000 ⊕ Fin 5 ⊕ Fin 95

/-- The cluster of an item. -/
def clus : It → Cl := Sum.elim (fun _ => .inl ()) .inr

/-- The events: a hundred in the large cluster, and two in each of five. -/
abbrev Ev := Fin 100 ⊕ Fin 5 × Fin 2

/-- The item of an event. -/
def item : Ev → It := Sum.elim (fun _ => .inl 0) fun p => .inr (.inl p.1)

lemma ev_count (g : Cl) : (Finset.univ.filter fun f : Ev => clus (item f) = g).card = cnt g := by
  rw [Finset.card_filter, Fintype.sum_sum_type, Fintype.sum_prod_type]
  rcases g with g | g | g
  · simp [clus, item, cnt]
  · simp [clus, item, cnt, Finset.sum_ite_eq']
  · simp [clus, item, cnt]

lemma it_count (P : ℝ) (g : Cl) : ∑ i with clus i = g, P = (if g = .inl () then 1000 else 1) * P := by
  rw [Finset.sum_const, nsmul_eq_mul, Finset.card_filter, Fintype.sum_sum_type]
  rcases g with g | g | g
  · simp [clus]
  · simp [clus]
  · simp [clus]

/-- Every item is watched over the same window, and the events are at one place in it, before its end: a power
law from age 0 (`v ≤ 0`, events at `-1`), or a log-linear intensity from 0 to 1 (events at a half). -/
noncomputable def process (power : Prop) [Decidable power] : Watch (ℝ × ℝ × (Empty → ℝ)) It Cl Ev :=
  shared power (fun _ => Empty.elim) (fun _ => if power then none else some 0) (fun _ => if power then 0 else 1)
    clus item (fun _ => if power then -1 else 1 / 2) (fun h _ => by simp [h])
    (fun _ p hp => by by_cases h : power <;> simp [h] at hp ⊢; linarith)
    fun _ => by by_cases h : power <;> simp [h]; norm_num

/-- **Theorem 7, the processes**, of recurrent_frailty.rst: `CrowAMSAA` and `Duane` (a power law) and
`CoxLewis` (a log-linear intensity). -/
theorem recurrent_two_peaks_process (power : Prop) [Decidable power] :
    TwoPeaks (process power).range (fun φ θ => (process power).logLik φ (gammaLaw θ)) := by
  set d := process power with hd
  have hlin : ∀ φ i v, d.lin φ i v = φ.1 + φ.2.1 * v := fun φ i v => by
    simp [Watch.lin, hd, process, shared, dotProduct]
  have hcount : ∀ g, d.count g = cnt g := fun g => ev_count g
  have hst : ∀ i i', d.stretch i = d.stretch i' := fun i i' => rfl
  have harea : ∀ φ g, d.area φ g = (if g = .inl () then 1000 else 1) * d.piece φ (.inl 0) := fun φ g => by
    rw [← it_count]
    exact Finset.sum_congr rfl fun i _ => by unfold Watch.piece; simp only [hlin, hst i (.inl 0)]
  -- three places in each window
  have hin : ∃ v₁ v₂, v₁ ∈ d.stretch (.inl 0) ∧ v₂ ∈ d.stretch (.inl 0) ∧ v₁ < d.v (.inl 0) ∧ d.v (.inl 0) < v₂ := by
    by_cases h : power
    · refine ⟨-2, 0, ?_, ?_, ?_, ?_⟩ <;> simp [hd, process, shared, Watch.stretch, h]
    · refine ⟨1 / 4, 1, ?_, ?_, ?_, ?_⟩ <;> simp [hd, process, shared, Watch.stretch, h] <;> norm_num
  have hn : ∀ x, ¬ d.Direction x := by
    rintro x ⟨h0, h1, h2⟩
    obtain ⟨v₁, v₂, a1, a2, a3, a4⟩ := hin
    have b0 := h1 (.inl 0)
    have b1 := h2 _ _ a1
    have b2 := h2 _ _ a2
    rw [hlin] at b0 b1 b2
    have c1 : x.2.1 * (d.v (.inl 0) - v₁) = x.2.1 * d.v (.inl 0) - x.2.1 * v₁ := by ring
    have c2 : x.2.1 * (v₂ - d.v (.inl 0)) = x.2.1 * v₂ - x.2.1 * d.v (.inl 0) := by ring
    have c3 : 0 ≤ x.2.1 := by
      by_contra hc
      have := mul_neg_of_neg_of_pos (not_le.1 hc) (sub_pos.2 a3); linarith
    have c4 : x.2.1 ≤ 0 := by
      by_contra hc
      have := mul_pos (not_le.1 hc) (sub_pos.2 a4); linarith
    have c5 : x.2.1 = 0 := le_antisymm c4 c3
    rw [c5, zero_mul, add_zero] at b0
    exact h0 (Prod.ext b0 (Prod.ext c5 (Subsingleton.elim _ _)))
  have hsp : d.Spans := fun x hx => by
    obtain ⟨v₁, v₂, a1, a2, a3, a4⟩ := hin
    have b1 := hx _ _ a1
    have b2 := hx _ _ a2
    rw [hlin] at b1 b2
    have c1 : x.2.1 * (v₂ - v₁) = 0 := by linarith
    have c5 : x.2.1 = 0 := (mul_eq_zero.1 c1).resolve_right (by linarith)
    rw [c5, zero_mul, add_zero] at b1
    exact Prod.ext b1 (Prod.ext c5 (Subsingleton.elim _ _))
  have hf : Fresh d := fun i hi => by
    have hp : power := hi
    exact ⟨i, by simp [hd, process, shared, hp], rfl⟩
  have hr : d.range.Nonempty := shared_range
  have hearly : Early d := fun f => Or.inr ⟨f, rfl, before_own d (by
    by_cases h : power <;> simp [hd, process, shared, h]; norm_num)⟩
  -- the best without a frailty
  obtain ⟨C, c, hc, hT⟩ := FrailtyGamma.gamma_tails 0 (Fintype.card Ev)
  obtain ⟨φ₀, hφ₀, θ₀, hθ₀, hb⟩ := recurrent_best_bounded d (law := gammaLaw) (K := Icc 0 0) hn hf isClosed_univ
    (by simpa using hr) isCompact_Icc ⟨0, by simp⟩ (fun θ h => gammaLaw_isFrailty h.1) hc hT
    fun D H hH => (FrailtyGamma.gamma_continuousOn D hH).mono fun _ h => h.1
  have hθ₀ : θ₀ = 0 := le_antisymm hθ₀.2 hθ₀.1
  subst hθ₀
  have hφ₀ : φ₀ ∈ d.range := hφ₀.2
  have hb : ∀ φ ∈ d.range, d.logLik φ (gammaLaw 0) ≤ d.logLik φ₀ (gammaLaw 0) := fun φ hφ =>
    hb φ ⟨trivial, hφ⟩ 0 (by simp)
  -- its expected counts
  have hP : ∀ g, d.area φ₀ g = expd g := by
    have h1 : ∀ t : ℝ, 110 * t - 1100 * d.piece φ₀ (.inl 0) * (exp t - 1) ≤ 0 := fun t => by
      set φ : ℝ × ℝ × (Empty → ℝ) := (φ₀.1 + t, φ₀.2) with hφd
      have h2 : φ ∈ d.range := fun i hi => hφ₀ i hi
      have h3 := hb φ h2
      have e1 : ∀ g, d.area φ g = exp t * d.area φ₀ g := fun g => by
        rw [harea, harea]
        have : d.piece φ (.inl 0) = exp t * d.piece φ₀ (.inl 0) := by
          unfold Watch.piece
          rw [← integral_const_mul]
          congr 1; ext v; rw [hlin, hlin, ← exp_add]; congr 1; simp only [hφd]; ring
        rw [this]; ring
      have e2 : d.events φ = d.events φ₀ + 110 * t := by
        unfold Watch.events
        have : ∀ f, d.lin φ (d.at f) (d.v f) = d.lin φ₀ (d.at f) (d.v f) + t := fun f => by
          rw [hlin, hlin]; simp only [hφd]; ring
        simp only [this, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ]
        norm_num [Fintype.card_sum]
      have e3 : ∑ g, d.area φ₀ g = 1100 * d.piece φ₀ (.inl 0) := by
        simp only [harea, ← Finset.sum_mul, Fintype.sum_sum_type]; norm_num
      unfold Watch.logLik at h3
      simp only [gammaLaw_zero, psi, mass_dirac, log_exp, e1, e2, Finset.sum_neg_distrib, ← Finset.mul_sum, e3] at h3
      linarith
    have h4 : 1100 * d.piece φ₀ (.inl 0) = 110 := by
      have hd1 : HasDerivAt (fun t => 110 * t - 1100 * d.piece φ₀ (.inl 0) * (exp t - 1))
          (110 * 1 - 1100 * d.piece φ₀ (.inl 0) * exp 0) 0 :=
        ((hasDerivAt_id (0 : ℝ)).const_mul 110).sub (((hasDerivAt_exp 0).sub_const 1).const_mul _)
      have hm : IsLocalMax (fun t => 110 * t - 1100 * d.piece φ₀ (.inl 0) * (exp t - 1)) 0 :=
        Filter.Eventually.of_forall fun t => by simpa using h1 t
      have := hm.hasDerivAt_eq_zero hd1
      rw [exp_zero] at this; linarith
    intro g
    rw [harea, show d.piece φ₀ (.inl 0) = 1 / 10 by linarith]
    rcases g with g | g | g <;> simp [expd]
    norm_num
  have e : (fun φ θ => d.logLik φ (gammaLaw θ)) = total d.events d.area cnt := by
    ext φ θ; unfold Watch.logLik total; simp only [hcount]
  rw [e]
  refine two_peaks (range_isOpen d) hφ₀ (fun g => ?_) (fun φ hφ g => area_nonneg d hφ g) hP (fun φ hφ hne => ?_) ?_
  · have hp : ∀ φ ∈ d.range, 0 < d.area φ g := fun φ hφ => by
      rw [harea]; have := piece_pos d hφ (.inl 0)
      split_ifs <;> positivity
    exact (((log_area_continuousOn d g).rexp).congr fun φ hφ => (exp_log (hp φ hφ)).symm).continuousAt
      ((range_isOpen d).mem_nhds hφ₀)
  · rw [← e]
    exact recurrent_one_peak d recurrent_gamma_bent hsp le_rfl hφ₀ (Or.inr (by
      filter_upwards [(range_isOpen d).mem_nhds hφ₀] with φ hφ using hb φ hφ)) hφ hne
  · obtain ⟨φ₁, θ₁, h1, h2, h3⟩ := gamma_best d hn hf hearly hr
    rw [← e]
    exact ⟨φ₁, h1, θ₁, h2, fun φ hφ θ hθ => h3 φ hφ θ hθ⟩

/-- The same items and events with a baseline of jumps, one at each event, and every item at risk of all. -/
def jumps : CoxData Empty It Ev Cl Ev where
  z _ := Empty.elim
  cluster := clus
  w _ _ := 1
  row := item
  jump := id
  w_nonneg _ _ := zero_le_one
  risk _ := one_pos

/-- **Theorem 7, `RecurrentCoxFrailty`**, of recurrent_frailty.rst. -/
theorem recurrent_two_peaks_cox : TwoPeaks univ (fun φ θ => jumps.logLik φ (gammaLaw θ)) := by
  have hlin : ∀ (φ : Ev ⊕ Empty → ℝ) r k, jumps.lin φ r k = φ (.inl k) := fun φ r k => by
    simp [CoxData.lin, jumps, dotProduct]
  have hcount : ∀ g, jumps.count g = cnt g := fun g => ev_count g
  have harea : ∀ φ g, jumps.area φ g = (if g = .inl () then 1000 else 1) * ∑ k, exp (φ (.inl k)) := fun φ g => by
    rw [← it_count]
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun k _ => ?_
    rw [hlin]; simp [jumps]
  have hzero : ∀ x : Ev ⊕ Empty → ℝ, (∀ k, x (.inl k) = 0) → x = 0 := fun x h => by
    ext k; rcases k with k | k
    · exact h k
    · exact k.elim
  have hn : ∀ x, ¬ jumps.Direction x := by
    rintro x ⟨h0, h1, -⟩
    exact h0 (hzero x fun k => by have := h1 k; rwa [hlin] at this)
  have hsp : jumps.Spans := fun x hx => hzero x fun k => by
    have := hx (.inl 0) k one_pos; rwa [hlin] at this
  set φ₀ : Ev ⊕ Empty → ℝ := fun _ => log (1 / 1100) with hφ₀
  have hcard : (Fintype.card Ev : ℝ) = 110 := by norm_num [Fintype.card_sum]
  have e : (fun φ θ => jumps.logLik φ (gammaLaw θ)) =
      total (fun φ => ∑ f, jumps.lin φ (jumps.row f) (jumps.jump f)) jumps.area cnt := by
    ext φ θ; unfold CoxData.logLik total; simp only [hcount]
  rw [e]
  refine two_peaks isOpen_univ (x₀ := φ₀) trivial (fun g => ?_) (fun φ _ g => ?_) (fun g => ?_) (fun φ _ hne => ?_) ?_
  · simp only [harea]
    exact (continuous_const.mul (continuous_finsetSum _ fun k _ => (continuous_apply _).rexp)).continuousAt
  · rw [harea]
    exact mul_nonneg (by split_ifs <;> norm_num) (Finset.sum_nonneg fun k _ => (exp_pos _).le)
  · rw [harea]
    simp only [hφ₀, exp_log (show (0 : ℝ) < 1 / 1100 by norm_num), Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      hcard]
    rcases g with g | g | g <;> simp [expd] <;> norm_num
  · have h5 : ∀ φ, total (fun φ => ∑ f, jumps.lin φ (jumps.row f) (jumps.jump f)) jumps.area cnt φ 0 =
        ∑ k, (φ (.inl k) - 1100 * exp (φ (.inl k))) := fun φ => by
      have a1 : ∀ g, psi (gammaLaw 0) (cnt g) (jumps.area φ g) = -jumps.area φ g := fun g => by
        rw [gammaLaw_zero, psi, mass_dirac, log_exp]
      have a2 : ∑ g, jumps.area φ g = 1100 * ∑ k, exp (φ (.inl k)) := by
        simp only [harea, ← Finset.sum_mul, Fintype.sum_sum_type]; norm_num
      have a3 : ∀ f, jumps.lin φ (jumps.row f) (jumps.jump f) = φ (.inl f) := fun f => hlin _ _ _
      simp only [total, a1, Finset.sum_neg_distrib, a2, a3, Finset.sum_sub_distrib, ← Finset.mul_sum]; ring
    rw [h5, h5]
    have h6 : ∀ y : ℝ, y - 1100 * exp y ≤ log (1 / 1100) - 1100 * exp (log (1 / 1100)) ∧
        (y ≠ log (1 / 1100) → y - 1100 * exp y < log (1 / 1100) - 1100 * exp (log (1 / 1100))) := fun y => by
      have hy : exp (y - log (1 / 1100)) = 1100 * exp y := by
        rw [exp_sub, exp_log (by norm_num)]; ring
      rw [exp_log (show (0 : ℝ) < 1 / 1100 by norm_num)]
      have a1 := add_one_le_exp (y - log (1 / 1100))
      rw [hy] at a1
      refine ⟨by linarith, fun hne => ?_⟩
      have a2 := add_one_lt_exp (sub_ne_zero.2 hne)
      rw [hy] at a2; linarith
    obtain ⟨k, hk⟩ : ∃ k, φ (.inl k) ≠ log (1 / 1100) := by
      by_contra hcon
      push Not at hcon
      refine hne (funext fun k => ?_)
      rcases k with k | k
      · exact hcon k
      · exact k.elim
    exact Finset.sum_lt_sum (fun k _ => (h6 _).1) ⟨k, Finset.mem_univ k, (h6 _).2 hk⟩
  · obtain ⟨φ₁, θ₁, -, h2, h3⟩ := (recurrent_cox_gamma_iff jumps hsp).2 hn
    rw [← e]
    exact ⟨φ₁, trivial, θ₁, h2, h3⟩

end Surpyval.RecurrentFrailtyTwoPeaks

#print axioms Surpyval.RecurrentFrailtyTwoPeaks.recurrent_two_peaks_rates
#print axioms Surpyval.RecurrentFrailtyTwoPeaks.recurrent_two_peaks_process
#print axioms Surpyval.RecurrentFrailtyTwoPeaks.recurrent_two_peaks_cox
