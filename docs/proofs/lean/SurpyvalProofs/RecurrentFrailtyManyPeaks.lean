import SurpyvalProofs.RecurrentFrailtyMany
import SurpyvalProofs.RecurrentFrailtyFinite
import SurpyvalProofs.FrailtyLognormal
import SurpyvalProofs.FrailtyInvGaussBest

/-!
# Recurrent events with a frailty: no limit to the peaks

Theorem 26 of `recurrent_frailty.rst`, for the processes (`CrowAMSAA`, `Duane`, `CoxLewis`) with each of the
three laws, a baseline of jumps (`RecurrentCoxFrailty`) and `pooled_rate` for rates. (For probabilities:
`RecurrentFrailtyManyTrials`.)
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.FrailtyTails
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyFinite Surpyval.RecurrentFrailtyManyLimit Surpyval.RecurrentFrailtyMany

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyManyPeaks

/-- `K` peaks or more at variances above 0: `K` ranges of the variance, one after the other, each with a point inside
that nothing in its range is above, whatever the other parameters in `S`, while everything at both ends of the range
is lower. -/
def ManyPeaks {X : Type*} (K : ℕ) (S : Set X) (L : X → ℝ → ℝ) : Prop :=
  ∃ (p : Fin K → X × ℝ) (α β : Fin K → ℝ), (∀ i j, i < j → β i < α j) ∧ ∀ i, (p i).1 ∈ S ∧ 0 < α i ∧
    (p i).2 ∈ Ioo (α i) (β i) ∧ (∀ x ∈ S, ∀ θ ∈ Icc (α i) (β i), L x θ ≤ L (p i).1 (p i).2) ∧
    ∀ x ∈ S, L x (α i) < L (p i).1 (p i).2 ∧ L x (β i) < L (p i).1 (p i).2

/-- So they are `K` different local maxima. -/
lemma ManyPeaks.local {X : Type*} [TopologicalSpace X] {K : ℕ} {S : Set X} (hS : IsOpen S) {L : X → ℝ → ℝ} (h : ManyPeaks K S L) :
    ∃ p : Fin K → X × ℝ, Function.Injective p ∧ ∀ i, (p i).1 ∈ S ∧ 0 < (p i).2 ∧ IsLocalMax (fun x : X × ℝ => L x.1 x.2) (p i) := by
  obtain ⟨p, α, β, h1, h2⟩ := h
  have mono : ∀ i j, i < j → (p i).2 < (p j).2 := fun i j hij => ((h2 i).2.2.1.2.trans (h1 i j hij)).trans (h2 j).2.2.1.1
  refine ⟨p, fun i j hij => ?_, fun i => ⟨(h2 i).1, (h2 i).2.1.trans (h2 i).2.2.1.1, ?_⟩⟩
  · have h : (p i).2 = (p j).2 := congrArg Prod.snd hij
    rcases lt_trichotomy i j with h' | h' | h'
    · exact absurd h (mono i j h').ne
    · exact h'
    · exact absurd h (mono j i h').ne'
  · filter_upwards [prod_mem_nhds (hS.mem_nhds (h2 i).1) (Ioo_mem_nhds (h2 i).2.2.1.1 (h2 i).2.2.1.2)] with x hx
    exact (h2 i).2.2.2.1 _ hx.1 _ ⟨hx.2.1.le, hx.2.2.le⟩

/-! ## The peaks of the counts -/

/-- What is used of a law beside the data of `many_counts`. -/
structure Kind (law : ℝ → Measure ℝ) : Prop where
  bent : Bent law
  tails : ∀ (Θ : ℝ) (N : ℕ), ∃ C c, 0 < c ∧ ∀ θ ∈ Icc 0 Θ, Tails (law θ) N C c
  cont : ∀ (D : ℕ) (H : ℝ), 0 < H → ContinuousOn (fun θ => mass (law θ) D H) (Ici 0)

lemma three_kinds : ∀ law ∈ ({gammaLaw, lognormalLaw, invGaussLaw} : Set (ℝ → Measure ℝ)), Kind law := by
  rintro law (rfl | rfl | rfl)
  · exact ⟨recurrent_gamma_bent, FrailtyGamma.gamma_tails, fun D _ hH => FrailtyGamma.gamma_continuousOn D hH⟩
  · exact ⟨recurrent_lognormal_bent, FrailtyLognormal.lognormal_tails, fun D _ hH => FrailtyLognormal.lognormal_continuousOn D hH⟩
  · exact ⟨recurrent_invGauss_bent, FrailtyInvGaussBest.invGauss_tails, fun D _ hH => FrailtyInvGaussBest.invGauss_continuousOn D hH⟩

section counts
variable {γ : Type*} [Fintype γ] {law : ℝ → Measure ℝ} {T D : γ → ℕ}

lemma counts_continuousOn (hk : Kind law) (hT : ∀ g, 0 < T g) :
    ContinuousOn (fun p : ℝ × ℝ => counts law T D p.1 p.2) (univ ×ˢ Ici 0) := by
  unfold counts adds
  refine continuousOn_finsetSum _ fun g _ => (by fun_prop : ContinuousOn (fun p : ℝ × ℝ => (D g : ℝ) * p.1) _).add ?_
  have hT' : (0 : ℝ) < T g := by exact_mod_cast hT g
  have c1 : ContinuousOn (fun p : ℝ × ℝ => (p.2, (T g : ℝ) * exp p.1)) (univ ×ˢ Ici (0 : ℝ)) := by fun_prop
  have m1 : MapsTo (fun p : ℝ × ℝ => (p.2, (T g : ℝ) * exp p.1)) (univ ×ˢ Ici (0 : ℝ)) (Ici 0 ×ˢ Ioi 0) :=
    fun p h => ⟨h.2, mem_Ioi.2 (by positivity)⟩
  have c2 := (FrailtyExists.mass_continuousOn (law := law) (K := Ici 0) (fun θ hθ => hk.bent.frailty θ hθ) (D g)
    fun H hH => hk.cont (D g) H hH).comp c1 m1
  exact c2.log fun p h => ((hk.bent.frailty _ h.2).mass_pos _ (by positivity)).ne'

/-- Far out in the level the counts are as unlikely as we like, evenly over bounded variances. -/
lemma counts_far [Nonempty γ] (hk : Kind law) (hT : ∀ g, 0 < T g) (hD : ∀ g, 0 < D g) (Θ M : ℝ) :
    ∃ H, 0 < H ∧ ∀ l, H ≤ |l| → ∀ θ ∈ Icc 0 Θ, counts law T D l θ ≤ M := by
  obtain ⟨C, c, hc, hC⟩ := hk.tails Θ (∑ g, D g)
  set B := ∑ g, (C + c * |log (T g)| + |(D g : ℝ) * log (T g)|) with hB
  have hG : (0 : ℝ) < Fintype.card γ := by exact_mod_cast Fintype.card_pos
  refine ⟨|B - M| / (Fintype.card γ * c) + 1, by positivity, fun l hl θ hθ => ?_⟩
  have h1 : ∀ g, adds law (T g) (D g) l θ ≤ (C + c * |log (T g)| + |(D g : ℝ) * log (T g)|) - c * |l| := fun g => by
    have hT' : (0 : ℝ) < T g := by exact_mod_cast hT g
    have hH : 0 < (T g : ℝ) * exp l := by positivity
    have h2 := (hC θ hθ).1 (D g) (hD g) (Finset.single_le_sum (fun g _ => Nat.zero_le (D g)) (Finset.mem_univ g)) _ hH
    have h3 : log ((T g : ℝ) * exp l) = log (T g) + l := by rw [log_mul hT'.ne' (exp_pos _).ne', log_exp]
    rw [chi, h3] at h2
    have h4 : |l| - |log (T g)| ≤ |log (T g) + l| := by
      have := abs_sub_abs_le_abs_sub l (-log (T g))
      rwa [abs_neg, sub_neg_eq_add, add_comm l] at this
    have h5 := mul_le_mul_of_nonneg_left h4 hc.le
    have h6 := neg_abs_le ((D g : ℝ) * log (T g))
    unfold adds; linarith
  have h2 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => h1 g
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h2
  have h3 : |B - M| ≤ Fintype.card γ * (c * |l|) := by
    have h4 : |B - M| / (Fintype.card γ * c) ≤ |l| := by linarith
    rw [div_le_iff₀ (by positivity)] at h4; linarith
  have := le_abs_self (B - M)
  unfold counts; linarith

/-- In each of the ranges of `many_counts` the counts are highest at a place inside. -/
lemma counts_inside [Nonempty γ] (hk : Kind law) (hT : ∀ g, 0 < T g) (hD : ∀ g, 0 < D g) {α β c : ℝ}
    (h0 : 0 < α) (h1 : α < c) (h2 : c < β) (hα : ∀ l, counts law T D l α < counts law T D 0 c)
    (hβ : ∀ l, counts law T D l β < counts law T D 0 c) :
    ∃ l₁ θ₁, α < θ₁ ∧ θ₁ < β ∧ (∀ l, ∀ θ ∈ Icc α β, counts law T D l θ ≤ counts law T D l₁ θ₁) ∧
      counts law T D 0 c ≤ counts law T D l₁ θ₁ := by
  obtain ⟨H, hH, hfar⟩ := counts_far (D := D) hk hT hD β (counts law T D 0 c)
  have hcin : (0, c) ∈ Icc (-H) H ×ˢ Icc α β := ⟨⟨by linarith, hH.le⟩, h1.le, h2.le⟩
  obtain ⟨p, hp, hmax⟩ := (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc (-H) H ×ˢ Icc α β)).exists_isMaxOn ⟨_, hcin⟩
    ((counts_continuousOn (D := D) hk hT).mono fun p hp => ⟨trivial, h0.le.trans hp.2.1⟩)
  have h3 : counts law T D 0 c ≤ counts law T D p.1 p.2 := isMaxOn_iff.1 hmax (0, c) hcin
  refine ⟨p.1, p.2, lt_of_le_of_ne hp.2.1 fun h => ?_, lt_of_le_of_ne hp.2.2 fun h => ?_, fun l θ hθ => ?_, h3⟩
  · rw [← h] at h3; exact absurd (hα _) (not_lt.2 h3)
  · rw [h] at h3; exact absurd (hβ _) (not_lt.2 h3)
  · by_cases hl : |l| ≤ H
    · exact isMaxOn_iff.1 hmax (l, θ) ⟨abs_le.1 hl, hθ⟩
    · exact (hfar l (not_le.1 hl).le θ ⟨h0.le.trans hθ.1, hθ.2⟩).trans h3

end counts

lemma no_peaks {X : Type*} {S : Set X} {L : X → ℝ → ℝ} : ManyPeaks 0 S L :=
  ⟨fun i => i.elim0, fun i => i.elim0, fun i => i.elim0, fun i => i.elim0, fun i => i.elim0⟩

/-- A likelihood that is one of the ages, which any level goes with at its highest, times one of the counts, has
the peaks of the counts. -/
lemma peaks_of_split {X : Type*} {S : Set X} {law : ℝ → Measure ℝ} (hk : Kind law)
    {K : ℕ} {T D : Pairs K → ℕ} {α β c : Fin K → ℝ} (hT : ∀ g, 0 < T g) (hD : ∀ g, 0 < D g)
    (h1 : ∀ i, 0 < α i ∧ α i < c i ∧ c i < β i) (h2 : ∀ i j, i < j → β i < α j)
    (h3 : ∀ i l, counts law T D l (α i) < counts law T D 0 (c i) ∧ counts law T D l (β i) < counts law T D 0 (c i))
    {L : X → ℝ → ℝ} {ages lev : X → ℝ} (hL : ∀ x ∈ S, ∀ θ, 0 < θ → L x θ = ages x + counts law T D (lev x) θ)
    (hlev : ∀ l, ∃ x ∈ S, lev x = l ∧ ∀ x' ∈ S, ages x' ≤ ages x) : ManyPeaks K S L := by
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · exact no_peaks
  have : Nonempty (Pairs K) := ⟨(⟨0, hK⟩, true)⟩
  choose l θ t1 t2 t3 t4 using fun i => counts_inside hk hT hD (h1 i).1 (h1 i).2.1 (h1 i).2.2 (fun l => (h3 i l).1) fun l => (h3 i l).2
  choose x hx hxl hxa using hlev
  have at_peak : ∀ i, L (x (l i)) (θ i) = ages (x (l i)) + counts law T D (l i) (θ i) := fun i => by
    rw [hL _ (hx _) _ ((h1 i).1.trans (t1 i)), hxl]
  refine ⟨fun i => (x (l i), θ i), α, β, h2, fun i => ⟨hx _, (h1 i).1, ⟨t1 i, t2 i⟩, fun x' hx' θ' hθ' => ?_, fun x' hx' => ⟨?_, ?_⟩⟩⟩
  · show L x' θ' ≤ L (x (l i)) (θ i)
    rw [at_peak, hL _ hx' _ ((h1 i).1.trans_le hθ'.1)]
    exact add_le_add (hxa _ _ hx') (t3 i _ _ hθ')
  · show L x' (α i) < L (x (l i)) (θ i)
    rw [at_peak, hL _ hx' _ (h1 i).1]
    exact add_lt_add_of_le_of_lt (hxa _ _ hx') ((h3 i _).1.trans_le (t4 i))
  · show L x' (β i) < L (x (l i)) (θ i)
    rw [at_peak, hL _ hx' _ (((h1 i).1.trans (h1 i).2.1).trans (h1 i).2.2)]
    exact add_lt_add_of_le_of_lt (hxa _ _ hx') ((h3 i _).2.trans_le (t4 i))

/-! ## The processes -/

section process
variable {K : ℕ} (T D : Pairs K → ℕ)

/-- The items: `T g` in the cluster `g`. -/
abbrev Items := Σ g : Pairs K, Fin (T g)

/-- The events: `D g` in the cluster `g`. -/
abbrev Events := Σ g : Pairs K, Fin (D g)

/-- Every item is watched over the same window, and all events are of the first item of their cluster and at one
place in it: a power law from age 0 to 1 (`v ≤ 0`, events at `v = -1`), or a log-linear intensity from 0 to 1
(events at a half). -/
noncomputable def alike (power : Prop) [Decidable power] (hT : ∀ g, 0 < T g) :
    Watch (ℝ × ℝ × (Empty → ℝ)) (Items T) (Pairs K) (Events D) :=
  shared power (fun _ => Empty.elim) (fun _ => if power then none else some 0) (fun _ => if power then 0 else 1)
    Sigma.fst (fun f => ⟨f.1, ⟨0, hT f.1⟩⟩) (fun _ => if power then -1 else 1 / 2) (fun h _ => by simp [h])
    (fun _ p hp => by by_cases h : power <;> simp [h] at hp ⊢; linarith)
    fun _ => by by_cases h : power <;> simp [h]; norm_num

variable {T D} {power : Prop} [Decidable power] {hT : ∀ g, 0 < T g}

lemma sigma_card {n : Pairs K → ℕ} (g : Pairs K) :
    (Finset.univ.filter fun f : Σ g : Pairs K, Fin (n g) => f.1 = g).card = n g := by
  rw [Finset.card_filter, Fintype.sum_sigma]
  simp

/-- The integral of the intensity over the common window. -/
noncomputable def common (power : Prop) [Decidable power] (φ : ℝ × ℝ × (Empty → ℝ)) : ℝ :=
  ∫ v in (if power then Iic 0 else Ioc 0 1), exp (φ.1 + φ.2.1 * v)

lemma alike_piece (φ : ℝ × ℝ × (Empty → ℝ)) (i : Items T) : (alike T D power hT).piece φ i = common power φ := by
  have h1 : (alike T D power hT).stretch i = if power then Iic 0 else Ioc 0 1 := by
    by_cases h : power <;> simp [alike, shared, Watch.stretch, h]
  unfold Watch.piece common
  rw [h1]
  refine setIntegral_congr_fun (by split_ifs <;> measurability) fun v _ => ?_
  simp [Watch.lin, alike, shared, dotProduct]

/-- The place of the events. -/
noncomputable def spot (power : Prop) [Decidable power] : ℝ := if power then -1 else 1 / 2

lemma alike_logLik {law : ℝ → Measure ℝ} {φ : ℝ × ℝ × (Empty → ℝ)} (hp : 0 < common power φ) (θ : ℝ) :
    (alike T D power hT).logLik φ (law θ) =
      (∑ g, (D g : ℝ)) * (φ.1 + φ.2.1 * spot power - log (common power φ)) + counts law T D (log (common power φ)) θ := by
  have h1 : ∀ g, (alike T D power hT).area φ g = T g * exp (log (common power φ)) := fun g => by
    unfold Watch.area
    simp only [alike_piece, Finset.sum_const, nsmul_eq_mul, exp_log hp]
    congr 2; exact sigma_card g
  have h2 : ∀ g, (alike T D power hT).count g = D g := fun g => sigma_card g
  have h3 : (alike T D power hT).events φ = (∑ g, (D g : ℝ)) * (φ.1 + φ.2.1 * spot power) := by
    unfold Watch.events
    have : ∀ f, (alike T D power hT).lin φ ((alike T D power hT).at f) ((alike T D power hT).v f) =
        φ.1 + φ.2.1 * spot power := fun f => by
      simp [Watch.lin, alike, shared, dotProduct, spot]
    simp only [this, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    congr 1
    rw [Fintype.card_sigma]; push_cast; simp
  unfold Watch.logLik
  rw [h3]
  simp only [h1, h2, counts, adds, Finset.sum_add_distrib, ← Finset.sum_mul]
  ring

lemma alike_range : (alike T D power hT).range = {φ | (∃ g : Pairs K, True) → power → 0 < φ.2.1} := by
  ext φ
  simp only [Watch.range, alike, shared, mem_ofPred_eq]
  constructor
  · rintro h ⟨g, -⟩ hp
    simpa using h ⟨g, ⟨0, hT g⟩⟩ hp
  · intro h i hp
    simpa using h ⟨i.1, trivial⟩ hp

/-- **Theorem 26, the processes**, of recurrent_frailty.rst. For every `K` there are data without covariates for
which the log-likelihood has `K` peaks or more at variances above 0: a power law (`CrowAMSAA`, `Duane`) and a
log-linear intensity (`CoxLewis`), with a gamma, a log-normal or an inverse Gaussian frailty. -/
theorem recurrent_many_peaks_process (K : ℕ) (power : Prop) [Decidable power] :
    ∀ law ∈ ({gammaLaw, lognormalLaw, invGaussLaw} : Set (ℝ → Measure ℝ)), ∃ (T D : Pairs K → ℕ) (hT : ∀ g, 0 < T g),
      ManyPeaks K (alike T D power hT).range fun φ θ => (alike T D power hT).logLik φ (law θ) := by
  intro law hlaw
  obtain ⟨T, D, α, β, c, hT, hD, h1, h2, h3⟩ := many_counts_three K law hlaw
  refine ⟨T, D, hT, ?_⟩
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · exact no_peaks
  have hne : ∃ g : Pairs K, True := ⟨(⟨0, hK⟩, true), trivial⟩
  have hN : 0 ≤ ∑ g, (D g : ℝ) := Finset.sum_nonneg fun _ _ => Nat.cast_nonneg _
  -- the integral, and the highest likelihood of the ages
  have key : ∃ A : ℝ, (∀ φ ∈ (alike T D power hT).range, 0 < common power φ ∧
      φ.1 + φ.2.1 * spot power - log (common power φ) ≤ A) ∧
      ∀ l, ∃ φ ∈ (alike T D power hT).range, log (common power φ) = l ∧
        φ.1 + φ.2.1 * spot power - log (common power φ) = A := by
    rw [alike_range]
    by_cases hp : power
    · have val : ∀ φ : ℝ × ℝ × (Empty → ℝ), 0 < φ.2.1 → common power φ = exp φ.1 / φ.2.1 := fun φ hφ => by
        unfold common
        simp only [hp, ite_true, exp_add]
        rw [integral_const_mul, integral_exp_mul_Iic hφ, mul_zero, exp_zero]; ring
      refine ⟨-1, fun φ hφ => ?_, fun l => ⟨(l, 1, 0), fun _ _ => one_pos, ?_, ?_⟩⟩
      · have hb : 0 < φ.2.1 := hφ hne hp
        rw [val φ hb]
        refine ⟨by positivity, ?_⟩
        rw [log_div (exp_pos _).ne' hb.ne', log_exp]
        simp only [spot, hp, ite_true]
        linarith [log_le_sub_one_of_pos hb]
      · rw [val _ one_pos]; simp
      · rw [val _ one_pos]; simp [spot, hp]
    · have low : ∀ φ : ℝ × ℝ × (Empty → ℝ), exp (φ.1 + φ.2.1 / 2) ≤ common power φ := fun φ => by
        unfold common
        simp only [hp, ite_false]
        rw [← intervalIntegral.integral_of_le zero_le_one]
        have e : ∫ v in (0 : ℝ)..1, exp (φ.1 + φ.2.1 / 2) * (1 + φ.2.1 * (v - 1 / 2)) = exp (φ.1 + φ.2.1 / 2) := by
          have hd : ∀ v ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun v => exp (φ.1 + φ.2.1 / 2) * (v + φ.2.1 * ((v ^ 2 - v) / 2)))
              (exp (φ.1 + φ.2.1 / 2) * (1 + φ.2.1 * (v - 1 / 2))) v := fun v _ => by
            have := ((hasDerivAt_id v).add ((((hasDerivAt_pow 2 v).sub (hasDerivAt_id v)).div_const 2).const_mul φ.2.1)).const_mul
              (exp (φ.1 + φ.2.1 / 2))
            exact this.congr_deriv (by push_cast; ring)
          rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (by apply Continuous.intervalIntegrable; fun_prop)]
          ring
        rw [← e]
        refine intervalIntegral.integral_mono_on zero_le_one (by apply Continuous.intervalIntegrable; fun_prop)
          (by apply Continuous.intervalIntegrable; fun_prop) fun v _ => ?_
        have h7 := add_one_le_exp (φ.2.1 * (v - 1 / 2))
        calc _ ≤ exp (φ.1 + φ.2.1 / 2) * exp (φ.2.1 * (v - 1 / 2)) :=
              mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
          _ = exp (φ.1 + φ.2.1 * v) := by rw [← exp_add]; ring_nf
      have val : ∀ l : ℝ, common power (l, 0, 0) = exp l := fun l => by
        unfold common; simp [hp]
      refine ⟨0, fun φ _ => ?_, fun l => ⟨(l, 0, 0), fun _ h => absurd h hp, ?_, ?_⟩⟩
      · have h4 := low φ
        have h5 := (exp_pos _).trans_le h4
        refine ⟨h5, ?_⟩
        have h6 := log_le_log (exp_pos _) h4
        rw [log_exp] at h6
        have e3 : spot power = 1 / 2 := by simp [spot, hp]
        rw [e3]; linarith
      · rw [val, log_exp]
      · rw [val, log_exp]; simp
  obtain ⟨A, hA1, hA2⟩ := key
  refine peaks_of_split (three_kinds law hlaw) hT hD h1 h2 h3
    (ages := fun φ => (∑ g, (D g : ℝ)) * (φ.1 + φ.2.1 * spot power - log (common power φ)))
    (lev := fun φ => log (common power φ)) (fun φ hφ θ _ => alike_logLik (hA1 φ hφ).1 θ) fun l => ?_
  obtain ⟨φ, hφ, e1, e2⟩ := hA2 l
  exact ⟨φ, hφ, e1, fun φ' hφ' => mul_le_mul_of_nonneg_left ((hA1 φ' hφ').2.trans e2.ge) hN⟩

end process

/-! ## A baseline of jumps -/

section jumps
variable {K : ℕ} (T D : Pairs K → ℕ)

/-- The same items and events with a baseline of jumps, one at each event, all at different times, and every item
at risk of all. -/
def atJumps (hT : ∀ g, 0 < T g) : CoxData Empty (Items T) (Events D) (Pairs K) (Events D) where
  z _ := Empty.elim
  cluster := Sigma.fst
  w _ _ := 1
  row f := ⟨f.1, ⟨0, hT f.1⟩⟩
  jump := id
  w_nonneg _ _ := zero_le_one
  risk _ := one_pos

/-- **Theorem 26, `RecurrentCoxFrailty`**, of recurrent_frailty.rst: with a gamma or a log-normal frailty (and the
inverse Gaussian, which the package does not offer there). -/
theorem recurrent_many_peaks_cox (K : ℕ) : ∀ law ∈ ({gammaLaw, lognormalLaw, invGaussLaw} : Set (ℝ → Measure ℝ)),
    ∃ (T D : Pairs K → ℕ) (hT : ∀ g, 0 < T g),
      ManyPeaks K univ fun φ θ => (atJumps T D hT).logLik φ (law θ) := by
  intro law hlaw
  obtain ⟨T, D, α, β, c, hT, hD, h1, h2, h3⟩ := many_counts_three K law hlaw
  refine ⟨T, D, hT, ?_⟩
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · exact no_peaks
  have hev : Nonempty (Events D) := ⟨⟨(⟨0, hK⟩, true), ⟨0, hD _⟩⟩⟩
  obtain ⟨N, hN⟩ : ∃ N : ℝ, N = Fintype.card (Events D) := ⟨_, rfl⟩
  have hN0 : 0 < N := by rw [hN]; exact_mod_cast Fintype.card_pos
  set d := atJumps T D hT with hd
  have hlin : ∀ (φ : Events D ⊕ Empty → ℝ) r k, d.lin φ r k = φ (.inl k) := fun φ r k => by
    simp [CoxData.lin, hd, atJumps, dotProduct]
  set tot : (Events D ⊕ Empty → ℝ) → ℝ := fun φ => ∑ k, exp (φ (.inl k)) with htot
  have htp : ∀ φ, 0 < tot φ := fun φ => Finset.sum_pos (fun k _ => exp_pos _) Finset.univ_nonempty
  have harea : ∀ φ g, d.area φ g = T g * exp (log (tot φ)) := fun φ g => by
    unfold CoxData.area
    have : ∀ r : Items T, ∑ k, d.w r k * exp (d.lin φ r k) = tot φ := fun r => by
      simp only [hlin]; simp [hd, atJumps, htot]
    simp only [this, Finset.sum_const, nsmul_eq_mul, exp_log (htp φ)]
    congr 2; exact sigma_card g
  have hcount : ∀ g, d.count g = D g := fun g => sigma_card g
  have hNs : ∑ g, (D g : ℝ) = N := by rw [hN, Fintype.card_sigma]; push_cast; simp
  refine peaks_of_split (three_kinds law hlaw) hT hD h1 h2 h3
    (ages := fun φ => ∑ k, (φ (.inl k) - log (tot φ))) (lev := fun φ => log (tot φ)) (fun φ _ θ _ => ?_) fun l => ?_
  · have e : ∑ f, d.lin φ (d.row f) (d.jump f) = ∑ k, φ (.inl k) := by simp only [hlin]; rfl
    unfold CoxData.logLik
    rw [e]
    simp only [harea, hcount, counts, adds, Finset.sum_add_distrib, ← Finset.sum_mul, hNs, Finset.sum_sub_distrib,
      Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← hN]
    ring
  · have e : tot (fun _ => l - log N) = exp l := by
      simp only [htot, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← hN, exp_sub, exp_log hN0]; field_simp
    refine ⟨fun _ => l - log N, trivial, by rw [e, log_exp], fun φ _ => ?_⟩
    rw [e, log_exp]
    have h4 : ∀ k, φ (.inl k) - log (tot φ) ≤ N * (exp (φ (.inl k)) / tot φ) - 1 - log N := fun k => by
      have h5 := log_le_sub_one_of_pos (show 0 < N * (exp (φ (.inl k)) / tot φ) by have := htp φ; positivity)
      rw [log_mul hN0.ne' (div_pos (exp_pos _) (htp φ)).ne', log_div (exp_pos _).ne' (htp φ).ne', log_exp] at h5
      linarith
    refine (Finset.sum_le_sum fun k _ => h4 k).trans (le_of_eq ?_)
    have h6 : ∑ k, N * (exp (φ (.inl k)) / tot φ) = N := by
      rw [← Finset.mul_sum, ← Finset.sum_div, div_self (htp φ).ne', mul_one]
    simp only [Finset.sum_sub_distrib, h6, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← hN]
    ring

end jumps

/-- **Theorem 26, `pooled_rate`** for rates, of recurrent_frailty.rst. -/
theorem recurrent_many_peaks_rates (K : ℕ) : ∃ T D : Pairs K → ℕ, (∀ g, 0 < T g) ∧
    ManyPeaks K (Ioi 0) (rateLik D fun g => (T g : ℝ)) := by
  obtain ⟨T, D, α, β, c, hT, hD, h1, h2, h3⟩ := many_counts_three K gammaLaw (by simp)
  refine ⟨T, D, hT, peaks_of_split (three_kinds _ (by simp)) hT hD h1 h2 h3 (ages := fun _ => 0) (lev := log)
    (fun m hm θ _ => ?_) fun l => ⟨exp l, exp_pos l, log_exp l, fun _ _ => le_rfl⟩⟩
  have hm : 0 < m := hm
  rw [zero_add]
  unfold rateLik counts adds
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [exp_log hm, mul_comm (T g : ℝ)]

end Surpyval.RecurrentFrailtyManyPeaks

#print axioms Surpyval.RecurrentFrailtyManyPeaks.recurrent_many_peaks_process
#print axioms Surpyval.RecurrentFrailtyManyPeaks.recurrent_many_peaks_cox
#print axioms Surpyval.RecurrentFrailtyManyPeaks.recurrent_many_peaks_rates
