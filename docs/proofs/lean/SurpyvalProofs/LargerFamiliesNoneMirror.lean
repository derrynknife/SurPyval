import SurpyvalProofs.LargerFamiliesNoneRate
import SurpyvalProofs.LargerFamiliesGammaCeiling

/-!
Theorem 7 of larger_families.rst on the reversed ages: the GeneralizedGammas with `Q < 0` and the Pareto law that begins at the first failure.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesGammaLimits
open Surpyval.LargerFamiliesGammaCeiling Surpyval.LargerFamiliesNoneOf

namespace Surpyval.LargerFamiliesNoneMirror

variable {rows : List Row} {m r lam C k : ℝ}

lemma ggLaw_mirror (mu s Q : ℝ) : (fun y => ggLaw mu s Q (-y)) = ggLaw (-mu) s (-Q) := by
  ext y
  rcases eq_or_ne Q 0 with rfl | hQ
  · simp only [ggLaw, neg_zero, ite_true]; congr 3; ring
  · rw [ggLaw, ggLaw, ite_eq_right (neg_ne_zero.2 hQ), ite_eq_right hQ, ggamma_reversed, neg_neg]

lemma pareto_mirror : (fun y => paretoLaw m r (-y)) = powerLaw (-m) r := by ext y; rw [paretoLaw_reversed, neg_neg]

/-- **Theorem 7** of larger_families.rst for `Q < 0`. The conditions are those of `ggamma_small_below` on the reversed ages (`flipRow`), where the first failure `m`
is the last one, `-m`. Every GeneralizedGamma with `Q < 0` and `k = 1 / Q²` below `k₀` is less likely than the Pareto law that begins at `m`. -/
theorem ggamma_small_below_pareto (L : LastLaw (rows.map flipRow) (-m) r lam)
    (hs : Small (rows.map flipRow) (-m) r lam eulerMascheroniConstant 1 (exp (-1)) C k) {ρ : ℝ} (hρ : 0 < ρ) (a : ℝ) :
    logLik rows (ggamma (a / ρ) (√k / ρ) (-(1 / √k))) < logLik rows (paretoLaw m r) := by
  have h := ggamma_small_below L hs hρ (-a)
  rw [← flip_logLik (rows := rows) (paretoLaw m r), pareto_mirror, ← flip_logLik (rows := rows)]
  have e : (fun y => ggamma (a / ρ) (√k / ρ) (-(1 / √k)) (-y)) = ggamma (-a / ρ) (√k / ρ) (1 / √k) := by
    ext y; rw [ggamma_reversed, neg_neg, neg_div]
  rw [e]; exact h

/-- **Theorem 7**, the rest, for `Q < 0`: if every other member is less likely than the Pareto law too, there is no best answer. -/
theorem ggamma_none_pareto (L : LastLaw (rows.map flipRow) (-m) r lam) {k₁ : ℝ}
    (hk : ∀ k, 0 < k → k < k₁ → Small (rows.map flipRow) (-m) r lam eulerMascheroniConstant 1 (exp (-1)) C k)
    (others : ∀ mu s Q, 0 < s → (0 ≤ Q ∨ k₁ ≤ 1 / Q ^ 2) → logLik rows (ggLaw mu s Q) < logLik rows (paretoLaw m r)) : ¬∃ g, IsBest GG rows g := by
  rintro ⟨g, ⟨mu, s, Q, hs, rfl⟩, hb⟩
  refine ggamma_none L hk (fun mu s Q hs hQ => ?_) ⟨_, ⟨-mu, s, -Q, hs, rfl⟩, ?_⟩
  · have := others (-mu) s (-Q) hs (hQ.imp (fun h => by linarith) fun h => by rwa [neg_sq])
    rw [← flip_logLik (rows := rows), ← flip_logLik (rows := rows) (paretoLaw m r), pareto_mirror, ggLaw_mirror, neg_neg, neg_neg] at this
    exact this
  · rintro f ⟨mu', s', Q', hs', rfl⟩
    have := hb _ ⟨-mu', s', -Q', hs', rfl⟩
    rw [← flip_logLik (rows := rows), ← flip_logLik (rows := rows) (ggLaw mu s Q), ggLaw_mirror, ggLaw_mirror, neg_neg, neg_neg] at this
    exact this

end Surpyval.LargerFamiliesNoneMirror

#print axioms Surpyval.LargerFamiliesNoneMirror.ggamma_small_below_pareto
#print axioms Surpyval.LargerFamiliesNoneMirror.ggamma_none_pareto
