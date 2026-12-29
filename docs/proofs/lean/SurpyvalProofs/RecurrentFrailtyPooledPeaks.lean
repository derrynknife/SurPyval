import SurpyvalProofs.RecurrentFrailtyTwoPeaks
import SurpyvalProofs.RecurrentFrailtyPooled

/-!
# Pooled probabilities: two peaks

The second half of Theorem 12 of `recurrent_frailty.rst`: over the mean and `θ` together the likelihood of
`pooled_rate` for probabilities can have two peaks. The page takes a limit of the data of Theorem 7; here it is
five sources, of 10, 2, 2, 2 and 2 trials with 5, 2, 2, 0 and 0 events.
-/

open Real Set Filter Topology
open Surpyval.RecurrentFrailtyPooled Surpyval.RecurrentFrailtyTwoPeaks

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyPooledPeaks

/-- The events of the sources. -/
def won : Fin 5 → ℕ := ![5, 2, 2, 0, 0]

/-- Their trials. -/
def tried : Fin 5 → ℕ := ![10, 2, 2, 2, 2]

lemma lik_eq (μ θ : ℝ) : lik won tried μ θ = source 5 10 μ θ + 2 * source 2 2 μ θ + 2 * source 0 2 μ θ := by
  simp only [lik, Fin.sum_univ_five, won, tried]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  ring

/-- Without a spread. -/
lemma lik_zero (μ : ℝ) : lik won tried μ 0 = 9 * log μ + 9 * log (1 - μ) := by
  rw [lik_eq]
  simp [source]
  ring

/-- Next to it, from above. -/
lemma lik_le {μ θ : ℝ} (hμ : μ ∈ Ioo (0 : ℝ) 1) (hθ : 0 ≤ θ) :
    lik won tried μ θ ≤ lik won tried μ 0 + θ * (12 / μ + 12 / (1 - μ) - 49 + θ * 149) := by
  have h0 : 0 < μ := hμ.1
  have h1 : 0 < 1 - μ := by have := hμ.2; linarith
  have up : ∀ (a : ℝ) (k : ℕ), 0 < a → log (a + k * θ) ≤ log a + k * (θ / a) := fun a k ha => by
    have h2 : a + k * θ = a * (1 + k * (θ / a)) := by field_simp
    have h3 : 0 < 1 + (k : ℝ) * (θ / a) := by positivity
    rw [h2, log_mul ha.ne' h3.ne']
    linarith [log_le_sub_one_of_pos h3]
  have dn : ∀ k : ℕ, k * θ - (k * θ) ^ 2 / 2 ≤ log (1 + k * θ) := fun k => log_ge _ (by positivity)
  rw [lik_zero, lik_eq]
  have a := fun k : ℕ => up μ k h0
  have b := fun k : ℕ => up (1 - μ) k h1
  have a0 := a 0; have a1 := a 1; have a2 := a 2; have a3 := a 3; have a4 := a 4
  have b0 := b 0; have b1 := b 1; have b2 := b 2; have b3 := b 3; have b4 := b 4
  have c1 := dn 1; have c2 := dn 2; have c3 := dn 3; have c4 := dn 4; have c5 := dn 5
  have c6 := dn 6; have c7 := dn 7; have c8 := dn 8; have c9 := dn 9
  simp only [source, Finset.sum_range_succ, Finset.sum_range_zero]
  norm_num [Finset.sum_range_succ] at *
  have e1 : θ * (12 / μ + 12 / (1 - μ) - 49 + θ * 149) =
      12 * (θ / μ) + 12 * (θ / (1 - μ)) - 49 * θ + 149 * θ ^ 2 := by ring
  rw [e1]
  nlinarith

/-- **Theorem 12, second half**, of recurrent_frailty.rst: there are data for which the likelihood of
`pooled_rate` for probabilities has a strict peak at the mean 1/2 and `θ = 0`, and a higher one, its best answer,
at a `θ` above 0. -/
theorem recurrent_two_peaks_probabilities : TwoPeaks (Ioo (0 : ℝ) 1) (lik won tried) := by
  have hhalf : (1 / 2 : ℝ) ∈ Ioo (0 : ℝ) 1 := by constructor <;> norm_num
  have strict : ∀ μ ∈ Ioo (0 : ℝ) 1, μ ≠ 1 / 2 → lik won tried μ 0 < lik won tried (1 / 2) 0 := fun μ hμ hne => by
    have h0 : 0 < μ := hμ.1
    have h1 : 0 < 1 - μ := by have := hμ.2; linarith
    have h2 : log (μ * (1 - μ)) < log (1 / 2 * (1 / 2)) := by
      refine log_lt_log (by positivity) ?_
      have : 0 < (μ - 1 / 2) ^ 2 := by have := sub_ne_zero.2 hne; positivity
      nlinarith
    rw [log_mul h0.ne' h1.ne', log_mul (by norm_num) (by norm_num)] at h2
    rw [lik_zero, lik_zero, show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num]
    linarith
  have higher : lik won tried (1 / 2) 0 < lik won tried (1 / 2) 1 := by
    have e : lik won tried (1 / 2) 1 = 2 * log (945 / 32) - log 3628800 + 4 * log (3 / 8) := by
      have p5 : log (945 / 32) = log (1 / 2) + log (3 / 2) + log (5 / 2) + log (7 / 2) + log (9 / 2) := by
        rw [← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num),
          ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num)]
        norm_num
      have p10 : log 3628800 = log 2 + log 3 + log 4 + log 5 + log 6 + log 7 + log 8 + log 9 + log 10 := by
        rw [← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num),
          ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num),
          ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num),
          ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num)]
        norm_num
      have p2 : log (3 / 8) = log (1 / 2) + log (3 / 2) - log 2 := by
        rw [← log_mul (by norm_num) (by norm_num), ← log_div (by norm_num) (by norm_num)]; norm_num
      rw [lik_eq, p5, p10, p2]
      simp only [source, Finset.sum_range_succ, Finset.sum_range_zero]
      norm_num [Finset.sum_range_succ]
      ring
    rw [lik_zero, e, show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num]
    have h : log ((1 / 2 : ℝ) ^ 18 * 3628800) < log ((945 / 32 : ℝ) ^ 2 * (3 / 8) ^ 4) := log_lt_log (by norm_num) (by norm_num)
    rw [log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num), log_pow, log_pow, log_pow] at h
    push_cast at h
    linarith
  obtain ⟨m, hm, t, ht, hb⟩ := (recurrent_probabilities_iff (x := won) (N := tried)
    (fun g => by fin_cases g <;> simp [won, tried]) (fun g => by fin_cases g <;> simp [tried])
    ⟨0, by simp [won]⟩ ⟨0, by simp [won, tried]⟩).2 (Or.inl ⟨0, by simp [won, tried]⟩)
  have h2 : lik won tried (1 / 2) 0 < lik won tried m t := higher.trans_le (hb _ hhalf 1 zero_le_one)
  refine ⟨1 / 2, hhalf, ?_, m, hm, t, lt_of_le_of_ne ht fun h => ?_, h2, hb⟩
  · -- the peak at 0
    have hc : ContinuousAt (fun p : ℝ × ℝ => 12 / p.1 + 12 / (1 - p.1) - 49 + p.2 * 149) (1 / 2, 0) := by
      have h3 : ContinuousAt (fun p : ℝ × ℝ => 12 / p.1) (1 / 2, 0) := continuousAt_const.div continuousAt_fst (by norm_num)
      have h4 : ContinuousAt (fun p : ℝ × ℝ => 12 / (1 - p.1)) (1 / 2, 0) :=
        continuousAt_const.div (continuousAt_const.sub continuousAt_fst) (show (1 : ℝ) - 1 / 2 ≠ 0 by norm_num)
      exact ((h3.add h4).sub continuousAt_const).add (continuousAt_snd.mul continuousAt_const)
    have h5 : ∀ᶠ p : ℝ × ℝ in 𝓝 (1 / 2, 0), p.1 ∈ Ioo (0 : ℝ) 1 :=
      continuousAt_fst.eventually (isOpen_Ioo.mem_nhds hhalf)
    filter_upwards [hc.eventually (gt_mem_nhds (show _ < (0 : ℝ) by norm_num)), h5] with p h6 h7 hθ hne
    have h8 := lik_le h7 hθ
    rcases hθ.eq_or_lt with h9 | h9
    · rw [← h9]
      exact strict p.1 h7 fun h => hne (Prod.ext h h9.symm)
    · have h10 := mul_neg_of_pos_of_neg h9 h6
      by_cases h11 : p.1 = 1 / 2
      · rw [h11] at h8 h10 ⊢; linarith
      · linarith [strict p.1 h7 h11]
  · rw [← h] at h2
    by_cases h3 : m = 1 / 2
    · rw [h3] at h2; exact lt_irrefl _ h2
    · exact absurd (strict m hm h3) (not_lt.2 h2.le)

end Surpyval.RecurrentFrailtyPooledPeaks

#print axioms Surpyval.RecurrentFrailtyPooledPeaks.recurrent_two_peaks_probabilities
