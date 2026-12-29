import SurpyvalProofs.RecurrentFrailtyFinite
import SurpyvalProofs.RecurrentFrailtyUnbounded
import SurpyvalProofs.RecurrentFrailtyChain

/-!
# Recurrent events with a gamma frailty: a ceiling on the number of peaks

Theorem 27 of `recurrent_frailty.rst`, given Khovanskii's theorem with its number (`KhovanskiiNumber`, quoted and not
proven). That each peak at a variance above 0 is a strict one is proven here without the implicit function of the page:
with `u = m θ` the best level at a variance is `1 / θ = ratio u`, a formula in `u`, so the likelihood along the best
levels is an analytic function of `u`, `along u`, and it falls without end.
-/

open Finset Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyFinite Surpyval.RecurrentFrailtyChain
open Surpyval.RepairPfaff Surpyval.RepairPfaffAges Surpyval.RepairSard

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyPeakCount

variable {γ : Type*} [Fintype γ] {n : γ → ℕ} {T : γ → ℝ}

/-- The likelihood over the logs is that of `pooled_rate` for rates. -/
lemma plane_eq (hT : ∀ g, 0 < T g) (z : ℝ × ℝ) : plane n T z = rateLik n T (exp z.1) (exp z.2) := by
  refine sum_congr rfl fun g _ => ?_
  rw [log_exp, RecurrentFrailtyUnbounded.recurrent_gamma_adds (exp_pos _) _ (mul_pos (exp_pos _) (hT g)).le, fE, qE, bE,
    show T g * (exp z.1 * exp z.2) = exp z.2 * (exp z.1 * T g) by ring, one_div]
  ring

/-! ## Along the best levels -/

/-- What `1 / θ` is at a best level, of `u = m θ`. -/
noncomputable def ratio (n : γ → ℕ) (T : γ → ℝ) (u : ℝ) : ℝ := (∑ g, n g / (u * (1 + T g * u))) / ∑ g, T g / (1 + T g * u)

/-- The log-likelihood in `u = m θ` and `τ = 1 / θ`: a cluster, ... -/
noncomputable def part (k : ℕ) (t u τ : ℝ) : ℝ := k * log (u * τ) + (∑ j ∈ range k, log (1 + j / τ) + -((k + τ) * log (1 + t * u)))

/-- ... and at the best levels. -/
noncomputable def along (n : γ → ℕ) (T : γ → ℝ) (u : ℝ) : ℝ := ∑ g, part (n g) (T g) u (ratio n T u)

lemma plane_part (z : ℝ × ℝ) : plane n T z = ∑ g, part (n g) (T g) (qE z * bE z) (bE z)⁻¹ := by
  refine sum_congr rfl fun g _ => ?_
  have hb : bE z ≠ 0 := (exp_pos _).ne'
  rw [part, mul_assoc, mul_inv_cancel₀ hb, mul_one, qE, log_exp, fE, qE]
  simp only [div_inv_eq_mul]
  ring

/-- At a peak `1 / θ` is `ratio (m θ)`. -/
lemma ratio_of_peak [Nonempty γ] (hT : ∀ g, 0 < T g) {z : ℝ × ℝ} (h : IsLocalMax (plane n T) z) : (bE z)⁻¹ = ratio n T (qE z * bE z) := by
  have hq : 0 < qE z := exp_pos _
  have hb : 0 < bE z := exp_pos _
  have h1 : slopeX n T z = 0 := (lin_eq_zero (h.hasFDerivAt_eq_zero (slopes_plane hT z))).1
  have hden : 0 < ∑ g, T g / (1 + T g * (qE z * bE z)) := sum_pos (fun g _ => by have := hT g; positivity) univ_nonempty
  rw [ratio, eq_div_iff hden.ne', mul_sum, ← sub_eq_zero, ← sum_sub_distrib]
  have h2 : ∀ g, (bE z)⁻¹ * (T g / (1 + T g * (qE z * bE z))) - n g / (qE z * bE z * (1 + T g * (qE z * bE z))) =
      -(qE z * bE z)⁻¹ * (n g + -1 * ((1 + n g * bE z) * (T g * (qE z * rE (T g) z)))) := fun g => by
    have h3 := (base_pos (hT g) z).ne'
    rw [rE]
    obtain ⟨D, hD⟩ : ∃ D, D = 1 + T g * (qE z * bE z) := ⟨_, rfl⟩
    rw [← hD] at h3 ⊢
    field_simp
    rw [hD]
    ring
  simp only [h2]
  rw [← mul_sum]
  change -(qE z * bE z)⁻¹ * slopeX n T z = 0
  rw [h1, mul_zero]

lemma along_of_peak [Nonempty γ] (hT : ∀ g, 0 < T g) {z : ℝ × ℝ} (h : IsLocalMax (plane n T) z) : plane n T z = along n T (qE z * bE z) := by
  rw [plane_part, ratio_of_peak hT h]; rfl

section events
variable (hT : ∀ g, 0 < T g) (hn : ∃ g, 0 < n g)
include hT hn

lemma ratio_pos {u : ℝ} (hu : 0 < u) : 0 < ratio n T u := by
  obtain ⟨g₀, hg₀⟩ := hn
  have h0 : ∀ g, 0 < T g := hT
  refine div_pos (sum_pos' (fun g _ => by have := h0 g; positivity) ⟨g₀, mem_univ _, ?_⟩)
    (sum_pos (fun g _ => by have := h0 g; positivity) ⟨g₀, mem_univ _⟩)
  have := h0 g₀
  have : (0 : ℝ) < n g₀ := by exact_mod_cast hg₀
  positivity

lemma ratio_le {u : ℝ} (hu : 0 < u) : ratio n T u ≤ (∑ g, n g / T g) / u := by
  have h0 : ∀ g, 0 < T g := hT
  have hden : 0 < ∑ g, T g / (1 + T g * u) := sum_pos (fun g _ => by have := h0 g; positivity) ⟨hn.choose, mem_univ _⟩
  rw [ratio, div_le_iff₀ hden, div_mul_eq_mul_div, le_div_iff₀ hu, sum_mul, sum_mul]
  refine sum_le_sum fun g _ => ?_
  have h1 : T g / (1 + T g * u) ≤ ∑ g, T g / (1 + T g * u) :=
    single_le_sum (f := fun g => T g / (1 + T g * u)) (fun g _ => by have := h0 g; positivity) (mem_univ g)
  have h2 := h0 g
  calc (n g : ℝ) / (u * (1 + T g * u)) * u = n g / T g * (T g / (1 + T g * u)) := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)

lemma along_analytic : AnalyticOnNhd ℝ (along n T) (Ioi 0) := by
  intro u hu
  have hu : 0 < u := hu
  have h0 : ∀ g, 0 < T g := hT
  have hb : ∀ g, AnalyticAt ℝ (fun u => 1 + T g * u) u := fun g => analyticAt_const.add (analyticAt_const.mul analyticAt_id)
  have hb0 : ∀ g, 0 < 1 + T g * u := fun g => by have := h0 g; positivity
  have hden : 0 < ∑ g, T g / (1 + T g * u) := sum_pos (fun g _ => by have := h0 g; positivity) ⟨hn.choose, mem_univ _⟩
  have hr : AnalyticAt ℝ (ratio n T) u := by
    refine AnalyticAt.fun_div (Finset.analyticAt_fun_sum _ fun g _ => ?_) (Finset.analyticAt_fun_sum _ fun g _ => ?_) hden.ne'
    · exact analyticAt_const.fun_div (analyticAt_id.fun_mul (hb g)) (mul_pos hu (hb0 g)).ne'
    · exact analyticAt_const.fun_div (hb g) (hb0 g).ne'
  have hr0 := ratio_pos hT hn hu
  refine Finset.analyticAt_fun_sum _ fun g _ => ?_
  refine (analyticAt_const.fun_mul ((analyticAt_id.fun_mul hr).log (mul_pos hu hr0))).fun_add
    ((Finset.analyticAt_fun_sum _ fun j _ => ?_).fun_add ((analyticAt_const.fun_add hr).fun_mul ((hb g).log (hb0 g))).fun_neg)
  exact (analyticAt_const.fun_add (analyticAt_const.fun_div hr hr0.ne')).log (by positivity)

omit hT hn in
/-- A cluster falls without end as `τ = 1 / θ` falls to 0, if it has events, and it never rises above 0 if it has none. -/
lemma part_le (k : ℕ) {t : ℝ} (ht : 0 < t) : ∃ C, ∀ u τ, 0 < u → 0 < τ → τ ≤ 1 → part k t u τ ≤ (if k = 0 then 0 else log τ) + C := by
  rcases k with _ | p
  · refine ⟨0, fun u τ hu hτ _ => ?_⟩
    have : 0 ≤ τ * log (1 + t * u) := mul_nonneg hτ.le (log_nonneg (by have := mul_pos ht hu; linarith))
    simp [part]; linarith
  refine ⟨∑ j ∈ range p, log (j + 2) - (p + 1) * log t, fun u τ hu hτ h1 => ?_⟩
  have h2 : log t + log u ≤ log (1 + t * u) := by
    rw [← log_mul ht.ne' hu.ne']; exact log_le_log (by positivity) (by linarith)
  have h3 : 0 ≤ τ * log (1 + t * u) := mul_nonneg hτ.le (log_nonneg (by have := mul_pos ht hu; linarith))
  have h4 : ∑ j ∈ range (p + 1), log (1 + (j : ℝ) / τ) ≤ ∑ j ∈ range p, log ((j : ℝ) + 2) - p * log τ := by
    rw [sum_range_succ', show ∑ j ∈ range p, log ((j : ℝ) + 2) - p * log τ = ∑ j ∈ range p, (log ((j : ℝ) + 2) - log τ) by simp]
    simp only [Nat.cast_zero, zero_div, add_zero, log_one]
    refine sum_le_sum fun j _ => ?_
    rw [← log_div (by positivity) hτ.ne']
    refine log_le_log (by positivity) ?_
    rw [le_div_iff₀ hτ, add_mul, div_mul_cancel₀ _ hτ.ne']
    push_cast; linarith
  have h5 := mul_le_mul_of_nonneg_left h2 (show (0 : ℝ) ≤ p + 1 by positivity)
  rw [part, log_mul hu.ne' hτ.ne', ite_eq_right (Nat.succ_ne_zero p)]
  push_cast
  linarith

/-- "`P` is not constant" of the page: it falls without end. -/
lemma along_not_const (c : ℝ) : ∃ u, 0 < u ∧ along n T u < c := by
  classical
  choose C hC using fun g => part_le (n g) (hT g)
  have hK : 0 < ∑ g, n g / T g := by
    obtain ⟨g₀, hg₀⟩ := hn
    refine sum_pos' (fun g _ => by have := hT g; positivity) ⟨g₀, mem_univ _, ?_⟩
    have := hT g₀
    have : (0 : ℝ) < n g₀ := by exact_mod_cast hg₀
    positivity
  obtain ⟨K, hKd⟩ : ∃ K, K = ∑ g, n g / T g := ⟨_, rfl⟩
  rw [← hKd] at hK
  obtain ⟨b, hb⟩ : ∃ b, b = 1 + |∑ g, C g - c| := ⟨_, rfl⟩
  have hu : 0 < K * exp b := by positivity
  have h1 := ratio_pos hT hn hu
  have h2 := ratio_le hT hn hu
  rw [← hKd, show K / (K * exp b) = exp (-b) by rw [exp_neg]; field_simp] at h2
  have h3 : log (ratio n T (K * exp b)) ≤ -b := by rw [← log_exp (-b)]; exact log_le_log h1 h2
  have h4 : ratio n T (K * exp b) ≤ 1 := h2.trans (exp_le_one_iff.2 (by rw [hb]; have := abs_nonneg (∑ g, C g - c); linarith))
  have h5 : log (ratio n T (K * exp b)) ≤ 0 := log_nonpos h1.le h4
  refine ⟨K * exp b, hu, ?_⟩
  obtain ⟨g₀, hg₀⟩ := hn
  have h6 : along n T (K * exp b) ≤ ∑ g, ((if g = g₀ then log (ratio n T (K * exp b)) else 0) + C g) := by
    refine sum_le_sum fun g _ => (hC g _ _ hu h1 h4).trans (add_le_add_left ?_ _)
    split_ifs with e1 e2 e2
    · subst e2; omega
    · exact le_rfl
    · exact le_rfl
    · exact h5
  rw [sum_add_distrib, sum_ite_eq' univ g₀, ite_eq_left (Finset.mem_univ _)] at h6
  have := le_abs_self (∑ g, C g - c)
  linarith

/-- "Each peak is strict" of the page. -/
lemma strict_of_peak {z : ℝ × ℝ} (h : IsLocalMax (plane n T) z) : StrictPeak (plane n T) z := by
  have : Nonempty γ := ⟨hn.choose⟩
  have hu : ∀ w, 0 < qE w * bE w := fun w => mul_pos (exp_pos _) (exp_pos _)
  have hA := along_analytic hT hn
  have apart : ∀ᶠ u in 𝓝[≠] (qE z * bE z), along n T u ≠ along n T (qE z * bE z) := by
    refine ((hA _ (hu z)).eventually_eq_or_eventually_ne analyticAt_const).resolve_left fun h1 => ?_
    have h2 := hA.eqOn_of_preconnected_of_eventuallyEq (g := fun _ => along n T (qE z * bE z)) (fun _ _ => analyticAt_const)
      isPreconnected_Ioi (hu z) h1
    obtain ⟨u, hu0, hlt⟩ := along_not_const hT hn (along n T (qE z * bE z))
    exact hlt.ne (h2 hu0)
  have hc : ContinuousAt (fun w : ℝ × ℝ => qE w * bE w) z := by unfold qE bE; fun_prop
  have h3 := hc.eventually (eventually_nhdsWithin_iff.1 apart)
  refine eventually_nhdsWithin_iff.2 ?_
  filter_upwards [h3, eventually_eventually_nhds.2 h] with w hw1 hw2 hne
  refine lt_of_le_of_ne hw2.self_of_nhds fun e => hne ?_
  have hw : IsLocalMax (plane n T) w := by
    filter_upwards [hw2] with v hv; rw [e]; exact hv
  have e1 : qE w * bE w = qE z * bE z := by
    by_contra h4
    refine hw1 h4 ?_
    rw [← along_of_peak hT hw, ← along_of_peak hT h, e]
  have e2 : bE w = bE z := inv_injective (by rw [ratio_of_peak hT hw, ratio_of_peak hT h, e1])
  have e3 : qE w = qE z := by rw [e2] at e1; exact mul_right_cancel₀ (exp_pos _).ne' e1
  exact Prod.ext (exp_injective e3) (exp_injective e2)

end events

/-! ## The theorem -/

/-- A peak of the likelihood: no answer near it is higher. -/
def Peak (n : γ → ℕ) (T : γ → ℝ) (p : ℝ × ℝ) : Prop :=
  p ∈ Set.Ioi (0 : ℝ) ×ˢ Set.Ici (0 : ℝ) ∧ IsLocalMaxOn (fun p : ℝ × ℝ => rateLik n T p.1 p.2) (Set.Ioi 0 ×ˢ Set.Ici 0) p

/-- A peak at a variance above 0 is one in the plane. -/
lemma peak_to_plane (hT : ∀ g, 0 < T g) {p : ℝ × ℝ} (hp : Peak n T p) (h0 : p.2 ≠ 0) : IsLocalMax (plane n T) (log p.1, log p.2) := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := hp
  have h1 : 0 < p.1 := h1
  have h2 : 0 < p.2 := lt_of_le_of_ne h2 (Ne.symm h0)
  have hS : Set.Ioi (0 : ℝ) ×ˢ Set.Ici (0 : ℝ) ∈ 𝓝 p := prod_mem_nhds (Ioi_mem_nhds h1) (Ici_mem_nhds h2)
  have h4 : IsLocalMax (fun p : ℝ × ℝ => rateLik n T p.1 p.2) p := h3.isLocalMax hS
  have hc : ContinuousAt (fun z : ℝ × ℝ => (exp z.1, exp z.2)) (log p.1, log p.2) := by fun_prop
  have e : (fun z : ℝ × ℝ => (exp z.1, exp z.2)) (log p.1, log p.2) = p := Prod.ext (exp_log h1) (exp_log h2)
  have h5 := hc.eventually (show ∀ᶠ q in 𝓝 ((fun z : ℝ × ℝ => (exp z.1, exp z.2)) (log p.1, log p.2)), rateLik n T q.1 q.2 ≤ rateLik n T p.1 p.2 by
    rw [e]; exact h4)
  filter_upwards [h5] with z hz
  rw [plane_eq hT, plane_eq hT]
  simp only [exp_log h1, exp_log h2]
  exact hz

/-- At a variance of 0 there is at most one peak. -/
lemma peak_at_zero [Nonempty γ] (hT : ∀ g, 0 < T g) {p : ℝ × ℝ} (hp : Peak n T p) (h0 : p.2 = 0) : p.1 = (∑ g, (n g : ℝ)) / ∑ g, T g := by
  obtain ⟨m, θ⟩ := p
  simp only at h0
  subst h0
  obtain ⟨⟨h1, h2⟩, h3⟩ := hp
  have h1 : 0 < m := h1
  have h4 : IsLocalMax (fun m => rateLik n T m 0) m := by
    have hc : Tendsto (fun m : ℝ => (m, (0 : ℝ))) (𝓝 m) (𝓝[Set.Ioi (0 : ℝ) ×ˢ Set.Ici (0 : ℝ)] (m, 0)) := by
      refine tendsto_nhdsWithin_iff.2 ⟨(by fun_prop : Continuous fun m : ℝ => (m, (0 : ℝ))).tendsto m, ?_⟩
      filter_upwards [Ioi_mem_nhds h1] with s hs using ⟨hs, le_refl (0 : ℝ)⟩
    exact hc.eventually h3
  have e : (fun m => rateLik n T m 0) = fun m => ∑ g, ((n g : ℝ) * log m - m * T g) := by
    funext m
    refine sum_congr rfl fun g _ => ?_
    rw [gammaLaw_zero, psi, mass_dirac, log_exp]; ring
  rw [e] at h4
  have h5 : HasDerivAt (fun m => ∑ g, ((n g : ℝ) * log m - m * T g)) (∑ g, ((n g : ℝ) * m⁻¹ - 1 * T g)) m :=
    HasDerivAt.fun_sum fun g _ => ((hasDerivAt_log h1.ne').const_mul _).fun_sub ((hasDerivAt_id m).mul_const _)
  have h6 := h4.hasDerivAt_eq_zero h5
  simp only [one_mul] at h6
  rw [sum_sub_distrib, ← sum_mul] at h6
  have hS : 0 < ∑ g, T g := sum_pos (fun g _ => hT g) univ_nonempty
  show m = _
  rw [eq_div_iff hS.ne', ← sub_eq_zero.1 h6]
  field_simp

/-- Without an event there is no peak at a variance above 0. -/
lemma event_of_peak [Nonempty γ] (hT : ∀ g, 0 < T g) {p : ℝ × ℝ} (hp : Peak n T p) (h0 : p.2 ≠ 0) : ∃ g, 0 < n g := by
  by_contra h
  push Not at h
  have h1 := ratio_of_peak hT (peak_to_plane hT hp h0)
  have h2 : ∀ g, n g = 0 := fun g => Nat.le_zero.1 (h g)
  simp only [ratio, h2, Nat.cast_zero, zero_div, sum_const_zero] at h1
  exact (inv_pos.2 (exp_pos _)).ne' h1

/-- **Theorem 27** of recurrent_frailty.rst. Given Khovanskii's theorem with its number: the likelihood of the counts `x g`
in the exposures `T g`, with a gamma frailty, has at most the page's number of peaks over the levels above 0 and the
variances of 0 or more, where `n` is the most events of a cluster and `#(univ.image T)` is the number of different exposures. -/
theorem recurrent_peaks_ceiling (hK : KhovanskiiNumber) [Nonempty γ] (x : γ → ℕ) (T : γ → ℝ) (hT : ∀ g, 0 < T g) {n G : ℕ}
    (hn : ∀ g, x g ≤ n) (hG : G = #(univ.image T)) :
    {p | Peak x T p}.Finite ∧ {p | Peak x T p}.ncard ≤ 1 + 3 * (n + 3) * (n + 13) ^ (2 * G + 2) * 2 ^ ((G + 1) * (2 * G + 1)) := by
  classical
  have key : ∀ Z : Finset (ℝ × ℝ), (∀ p ∈ Z, Peak x T p) → #Z ≤ 1 + ceiling G n := fun Z hZ => by
    rw [← card_filter_add_card_filter_not (s := Z) fun p => p.2 = 0]
    refine add_le_add ?_ ?_
    · refine card_le_one.2 fun p hp q hq => ?_
      obtain ⟨p1, p2⟩ := mem_filter.1 hp
      obtain ⟨q1, q2⟩ := mem_filter.1 hq
      exact Prod.ext ((peak_at_zero hT (hZ p p1) p2).trans (peak_at_zero hT (hZ q q1) q2).symm) (p2.trans q2.symm)
    · obtain ⟨W, hW⟩ : ∃ W, W = Z.filter fun p => ¬p.2 = 0 := ⟨_, rfl⟩
      rw [← hW]
      rcases W.eq_empty_or_nonempty with rfl | ⟨p₀, hp₀⟩
      · simp
      have hW1 : ∀ p ∈ W, Peak x T p ∧ p.2 ≠ 0 := fun p hp => by
        rw [hW] at hp; exact ⟨hZ p (mem_filter.1 hp).1, (mem_filter.1 hp).2⟩
      have hx := event_of_peak hT (hW1 p₀ hp₀).1 (hW1 p₀ hp₀).2
      obtain ⟨N, rfl⟩ : ∃ N, n = N + 1 := by
        obtain ⟨g, hg⟩ := hx
        exact ⟨n - 1, by have := hn g; omega⟩
      have inj : Set.InjOn (fun p : ℝ × ℝ => (log p.1, log p.2)) W := fun p hp q hq e => by
        have pos : ∀ p ∈ W, 0 < p.1 ∧ 0 < p.2 := fun p hp => ⟨(hW1 p hp).1.1.1, lt_of_le_of_ne (hW1 p hp).1.1.2 (Ne.symm (hW1 p hp).2)⟩
        exact Prod.ext (log_injOn_pos (pos p hp).1 (pos q hq).1 (congrArg Prod.fst e)) (log_injOn_pos (pos p hp).2 (pos q hq).2 (congrArg Prod.snd e))
      rw [← card_image_of_injOn inj, hG]
      refine strict_peaks_in_the_plane hK hT hn _ fun z hz => ?_
      obtain ⟨p, hp, rfl⟩ := mem_image.1 hz
      exact strict_of_peak hT hx (peak_to_plane hT (hW1 p hp).1 (hW1 p hp).2)
  have fin : {p | Peak x T p}.Finite := by
    by_contra h
    obtain ⟨Z, h1, h2⟩ := Set.Infinite.exists_subset_card_eq h (1 + ceiling G n + 1)
    have := key Z fun p hp => h1 hp
    omega
  refine ⟨fin, ?_⟩
  rw [ncard_eq_toFinset_card _ fin]
  exact key _ fun p hp => by simpa using hp

end Surpyval.RecurrentFrailtyPeakCount

#print axioms Surpyval.RecurrentFrailtyPeakCount.recurrent_peaks_ceiling
