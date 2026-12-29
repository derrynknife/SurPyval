import SurpyvalProofs.GrowthCounted
import SurpyvalProofs.GrowthCovariatesAlike

/-!
# Growth models with covariates: items watched alike, with counts

What `docs/proofs/growth_covariates.rst` says after Theorem 2, and what the code refuses by (`growth_alike_refused`) and calls a proof that there is a best fit (`growth_alike_best_iff`). The events and the time watched are a `History` of growth.rst with one stretch for all items; `who` says whose
each event is, and `z` are the covariates of the items.
-/

open Real Set Filter Topology Matrix MeasureTheory
open Surpyval.GrowthRates Surpyval.GrowthOne Surpyval.GrowthPeak Surpyval.GrowthEnds Surpyval.GrowthCounted Surpyval.GrowthCovariatesAlike

namespace Surpyval.GrowthCovariatesCounted

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ} {p : ℕ}

/-- The events of a `History` with the items they are of, and the covariates of the items, all watched from `a` to `e`. -/
def alikeOf (D : History ι κ σ) (a e : ℝ) (z : σ → Fin p → ℝ) (who : ι ⊕ κ → σ) : AlikeData σ (ι ⊕ κ) p where
  a := a
  b := e
  z := z
  n := Sum.elim D.w D.n
  seen := Sum.elim (fun i => .at (D.x i)) fun k => .between (D.l k) (D.r k)
  item := who

section

variable (h : D.Legal) (ht : Timed K D) {a e : ℝ} (ha : ∀ j, D.a j = a) (he : ∀ j, D.e j = e) (z : σ → Fin p → ℝ) (who : ι ⊕ κ → σ)

include h ht

lemma mass_pos {s : ℝ} (hs : s ∈ K.shapes) (j : ι ⊕ κ) : 0 < ((alikeOf D a e z who).seen j).mass (K.rate s) := by
  have f := (profile_eq h ht (Or.inl hs)).2
  rcases j with i | k
  · exact f.at_x i
  · exact f.over_k k

include ha he

/-- Without covariates the log-likelihood is that of growth.rst. -/
lemma pooled_eq {s : ℝ} (hs : s ∈ K.shapes) (α : ℝ) : pooledLik K.rate (alikeOf D a e z who) α s = curveLik K D (exp α) s := by
  have f := (profile_eq h ht (Or.inl hs)).2
  have e1 : ∀ i, log (exp α * K.rate s (D.x i)) = α + log (K.rate s (D.x i)) := fun i => by rw [log_mul (exp_pos _).ne' (f.at_x i).ne', log_exp]
  have e2 : ∀ k, log (∫ t in (D.l k)..(D.r k), exp α * K.rate s t) = α + log (∫ t in (D.l k)..(D.r k), K.rate s t) := fun k => by
    rw [intervalIntegral.integral_const_mul, log_mul (exp_pos _).ne' (f.over_k k).ne', log_exp]
  have e3 : D.G (K.rate s) = Fintype.card σ * ∫ t in a..e, K.rate s t := by
    unfold History.G; simp only [ha, he]; rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ]
  unfold pooledLik curveLik growthLik
  rw [Fintype.sum_sum_type]
  simp only [e1, e2, e3]
  show ∑ i, D.w i * (α + log (K.rate s (D.x i))) + ∑ k, D.n k * (α + log (∫ t in (D.l k)..(D.r k), K.rate s t)) - Fintype.card σ * (exp α * ∫ t in a..e, K.rate s t) = _
  ring

lemma pooled_best_iff : (∃ α s, IsPooledBest (fun s => s ∈ K.shapes) K.rate (alikeOf D a e z who) α s) ↔ ∃ A s, BestCurve K D A s := by
  constructor
  · rintro ⟨α, s, ⟨hs, -⟩, hb⟩
    refine ⟨exp α, s, exp_pos _, hs, fun A' s' hA hs' => ?_⟩
    have := hb (log A') s' ⟨hs', mass_pos h ht z who hs'⟩
    rwa [pooled_eq h ht ha he z who hs, pooled_eq h ht ha he z who hs', exp_log hA] at this
  · rintro ⟨A, s, hA, hs, hb⟩
    refine ⟨log A, s, ⟨hs, mass_pos h ht z who hs⟩, fun α' s' hs' => ?_⟩
    rw [pooled_eq h ht ha he z who hs, pooled_eq h ht ha he z who hs'.1, exp_log hA]
    exact hb _ _ (exp_pos _) hs'.1

/-- What growth_covariates.rst says after **Theorem 2**: every item is watched from `a` to `e`, with covariates that do not change, and the events have known times or were counted, not all over the whole stretch. If the events' mean of `z`, a counted event at the mean that the limiting process gives it, is not above that of
the limiting process, or every event was counted in the first interval watched (for `GoelOkumoto`, `YamadaDelayedS` and `RayleighDefects`), the model with covariates has no best fit. -/
theorem growth_alike_refused (hn : Nonempty ι ∨ ∃ k, D.l k ≠ a ∨ D.r k ≠ e) (h0 : K = .power → a = 0 → NotFrom0 D) (hc : ¬(FirstCond K D ∧ SecondCond K D)) :
    ¬∃ α s β, IsAlikeBest (fun s => s ∈ K.shapes) K.rate (alikeOf D a e z who) α s β := by
  have := h.someW
  refine growth_alike_none ?_
  rw [pooled_best_iff h ht ha he, (growth_counted_same h ht ha he hn h0).2.1]
  exact hc

/-- The other way, what the code calls a proof that there is a best fit: if besides the limiting process has a best fit with the covariates, the model has one exactly under the two conditions of **Theorem 3** of growth.rst. -/
theorem growth_alike_best_iff (hn : Nonempty ι ∨ ∃ k, D.l k ≠ a ∨ D.r k ≠ e) (h0 : K = .power → a = 0 → NotFrom0 D)
    (lim : ∃ α β, ∀ α' β', alikeLik (fun _ : Unit => K.h) (alikeOf D a e z who) α' () β' ≤ alikeLik (fun _ : Unit => K.h) (alikeOf D a e z who) α () β) :
    (∃ α s β, IsAlikeBest (fun s => s ∈ K.shapes) K.rate (alikeOf D a e z who) α s β) ↔ FirstCond K D ∧ SecondCond K D := by
  have := h.someW
  refine ⟨fun b => by_contra fun hc => growth_alike_refused h ht ha he z who hn h0 hc b, fun hc => ?_⟩
  obtain ⟨α1, s1, ⟨hs1, hm⟩, hb⟩ := (pooled_best_iff h ht ha he z who).2 ((growth_counted_same h ht ha he hn h0).2.1.2 hc)
  -- one split for every rate
  choose c C hC using fun β => alike_split (fun g : ℝ → ℝ => g) (alikeOf D a e z who) β
  obtain ⟨α0, β0, h0'⟩ := lim
  have top : ∀ β, C β ≤ C β0 := fun β => by
    have h1 := h0' (α0 - c β0 + c β) β
    have h2 := hC β (α0 - c β0) K.h
    have h3 := hC β0 (α0 - c β0) K.h
    rw [sub_add_cancel] at h3
    change alikeLik (fun g : ℝ → ℝ => g) _ _ K.h _ ≤ alikeLik (fun g : ℝ → ℝ => g) _ _ K.h _ at h1
    linarith
  refine ⟨α1 + c β0, s1, β0, ⟨hs1, hm⟩, fun α' s' β' hs' => ?_⟩
  have h2 := hC β' (α' - c β') (K.rate s')
  have h3 := hC β0 α1 (K.rate s1)
  rw [sub_add_cancel] at h2
  have h4 := hb (α' - c β') s' hs'
  change alikeLik (fun g : ℝ → ℝ => g) _ _ (K.rate s') _ ≤ alikeLik (fun g : ℝ → ℝ => g) _ _ (K.rate s1) _
  change pooledLik (fun g : ℝ → ℝ => g) _ _ (K.rate s') ≤ pooledLik (fun g : ℝ → ℝ => g) _ _ (K.rate s1) at h4
  linarith [top β']

end

#print axioms growth_alike_refused
#print axioms growth_alike_best_iff

end Surpyval.GrowthCovariatesCounted
