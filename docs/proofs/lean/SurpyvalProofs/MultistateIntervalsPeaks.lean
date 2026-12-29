import SurpyvalProofs.MultistateIntervalsBest
import SurpyvalProofs.MultistateIllnessTwo

/-!
# Moves known only to lie between two times: one peak, or two best answers

Theorem 17 (c) of `docs/proofs/multistate.rst`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory
open Surpyval.MultistateWindows

namespace Surpyval.MultistateIntervals

variable {S H ρ : Type*} [Fintype S] [DecidableEq S] [Fintype H] [DecidableEq H] [Fintype ρ]

/-- `q` is a top: near it no rates are more likely. A peak is a top. -/
def IsTop (u : ρ → Hist S H) (src : H → S) (q : H → ℝ) : Prop :=
  (∀ h, 0 ≤ q h) ∧ ∀ᶠ q' in 𝓝 q, (∀ h, 0 ≤ q' h) → lik u src q' ≤ lik u src q

/-- Every interval ends in a final state. -/
def EndsFinal (u : ρ → Hist S H) (src : H → S) : Prop :=
  ∀ i (j : {j // 0 < (u i).w j}) h, src h ≠ (u i).st j.1.succ

/-- What a move adds that depends on the total out of its state: `log Λ` at a known time, `log (1 - e^{-Λ w})` in a window. -/
noncomputable def moveLog (w x : ℝ) : ℝ := if 0 < w then log (1 - exp (-(x * w))) else log x

lemma moveLog_strict (w : ℝ) : StrictConcaveOn ℝ (Ioi 0) (moveLog w) := by
  by_cases h : 0 < w
  · have e : moveLog w = fun x => log (1 - exp (-(x * w))) := by ext x; simp [moveLog, h]
    rw [e]; exact MultistateCauses.concave_log_window h
  · have e : moveLog w = log := by ext x; simp [moveLog, h]
    rw [e]; exact strictConcaveOn_log_Ioi

/-- With every interval ending in a final state the log-likelihood is a sum over the moves of a function of the share and one of the total. -/
lemma logLik_final {u : ρ → Hist S H} {src dst : H → S} (hu : ∀ i, (u i).Legal src dst) (hF : EndsFinal u src) {q : H → ℝ}
    (hq : ∀ h, 0 ≤ q h) (hpos : ∀ i j, 0 < q ((u i).way j)) :
    logLik u src q = ∑ i, (u i).n * (∑ j, (log (q ((u i).way j) / leave src q (src ((u i).way j)))
      + moveLog ((u i).w j) (leave src q (src ((u i).way j)))) - (u i).spent (leave src q) 0) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  set L := leave src q
  have hL : ∀ j, 0 < L (src ((u i).way j)) := fun j => lt_of_lt_of_le (hpos i j) (le_leave hq _)
  have h0 : ∀ j : {j // 0 < (u i).w j}, L ((u i).st j.1.succ) = 0 := fun j =>
    Finset.sum_eq_zero fun h _ => ite_eq_right (hF i j h)
  have a1 : (∏ j, q ((u i).way j)) ≠ 0 := (Finset.prod_pos fun j _ => hpos i j).ne'
  have a2 : ∏ j : {j // 0 < (u i).w j}, total ((u i).w j) (L ((u i).st j.1.castSucc) - L ((u i).st j.1.succ)) ≠ 0 :=
    (Finset.prod_pos fun j _ => total_pos j.2 _).ne'
  rw [chance_eq, log_mul a1 (mul_ne_zero (exp_pos _).ne' a2), log_mul (exp_pos _).ne' a2, log_exp,
    log_prod fun j _ => (hpos i j).ne', log_prod fun j _ => (total_pos j.2 _).ne']
  have key : ∑ j, (log (q ((u i).way j) / L (src ((u i).way j))) + moveLog ((u i).w j) (L (src ((u i).way j))))
      = ∑ j, log (q ((u i).way j)) + ∑ j : {j // 0 < (u i).w j},
        log (total ((u i).w j) (L ((u i).st j.1.castSucc) - L ((u i).st j.1.succ))) := by
    rw [← Fintype.sum_subtype_add_sum_subtype (fun j => 0 < (u i).w j) fun j =>
      log (q ((u i).way j) / L (src ((u i).way j))) + moveLog ((u i).w j) (L (src ((u i).way j))),
      ← Fintype.sum_subtype_add_sum_subtype (fun j => 0 < (u i).w j) fun j => log (q ((u i).way j))]
    have k1 : ∀ j : {j // 0 < (u i).w j}, log (q ((u i).way j) / L (src ((u i).way j))) + moveLog ((u i).w j) (L (src ((u i).way j)))
        = log (q ((u i).way j)) + log (total ((u i).w j) (L ((u i).st j.1.castSucc) - L ((u i).st j.1.succ))) := fun j => by
      have hl := hL j.1
      rw [h0 j, sub_zero, ← ((hu i).2.1 j.1).1, total_eq hl.ne', moveLog, ite_eq_left j.2, log_div (hpos i j.1).ne' hl.ne',
        log_div (MultistateCauses.one_sub_exp_pos hl j.2).ne' hl.ne']
      ring
    have k2 : ∀ j : {j // ¬ 0 < (u i).w j}, log (q ((u i).way j) / L (src ((u i).way j))) + moveLog ((u i).w j) (L (src ((u i).way j)))
        = log (q ((u i).way j)) := fun j => by
      rw [moveLog, ite_eq_right j.2, log_div (hpos i j.1).ne' (hL j.1).ne']; ring
    rw [Finset.sum_congr rfl fun j _ => k1 j, Finset.sum_congr rfl fun j _ => k2 j, Finset.sum_add_distrib]
    ring
  rw [key]; ring

/-- In the best rates a way that no unit went has the rate 0. -/
lemma unseen_zero {u : ρ → Hist S H} {src dst : H → S} (hu : ∀ i, (u i).Legal src dst) (hE : Enough u src)
    (hF : EndsFinal u src) {q : H → ℝ} (hb : IsBest u src q) (hp : ∀ i j, 0 < q ((u i).way j)) {h₀ : H} (h0 : moved u h₀ = 0) :
    q h₀ = 0 := by
  have hn : ∀ i, 0 < (u i).n := fun i => (hu i).1
  by_contra hne
  have hq0 : 0 < q h₀ := lt_of_le_of_ne (hb.1 h₀) (Ne.symm hne)
  set q' := Function.update q h₀ 0
  have hq' : ∀ h, 0 ≤ q' h := fun h => by
    by_cases hh : h = h₀
    · subst hh; simp [q']
    · simpa [q', hh] using hb.1 h
  have same : ∀ i j, q' ((u i).way j) = q ((u i).way j) := fun i j => by
    have : (u i).way j ≠ h₀ := fun h => (moved_pos hn i j).ne' (h ▸ h0)
    simp [q', this]
  have hp' : ∀ i j, 0 < q' ((u i).way j) := fun i j => by rw [same]; exact hp i j
  have hle : ∀ r, leave src q' r ≤ leave src q r := fun r => Finset.sum_le_sum fun h _ => by
    split_ifs
    · by_cases hh : h = h₀
      · subst hh; simp [q', hq0.le]
      · simp [q', hh]
    · exact le_rfl
  have hlt : leave src q' (src h₀) < leave src q (src h₀) := by
    refine Finset.sum_lt_sum (fun h _ => ?_) ⟨h₀, Finset.mem_univ _, by simp [q', hq0]⟩
    split_ifs
    · by_cases hh : h = h₀
      · subst hh; simp [q', hq0.le]
      · simp [q', hh]
    · exact le_rfl
  -- the time in each state is not below 0, and that in this one above it
  have hB : ∀ r, least u r ≤ timeB u r ∧ 0 ≤ timeB u r := fun r => by
    have k0 : ∀ i (k : Fin ((u i).m + 1)), (u i).times 0 k.castSucc ≤ (u i).times (u i).w k.castSucc := fun i k => by
      refine Fin.cases ?_ (fun j => ?_) k
      · simp [Hist.times]
      · rw [← Fin.succ_castSucc]; simp [Hist.times, (hu i).2.2.1 j]
    refine ⟨Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => ?_) (hn i).le,
      Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (Finset.sum_nonneg fun k _ => ?_)⟩
    · split_ifs
      · linarith [k0 i k]
      · exact le_rfl
    · split_ifs
      · linarith [k0 i k, (hu i).2.2.2 k]
      · exact le_rfl
  have hform : ∀ q : H → ℝ, (∀ i j, 0 < q ((u i).way j)) → logLik u src q = ∑ i, (u i).n * ∑ j, log (q ((u i).way j))
      - ∑ r, timeB u r * leave src q r
      + ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, logTotal ((u i).w j) (leave src q ((u i).st j.1.castSucc)) := fun q hp => by
    rw [← spent_total, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have a1 : (∏ j, q ((u i).way j)) ≠ 0 := (Finset.prod_pos fun j _ => hp i j).ne'
    have a2 : ∏ j : {j // 0 < (u i).w j}, total ((u i).w j) (leave src q ((u i).st j.1.castSucc) - leave src q ((u i).st j.1.succ)) ≠ 0 :=
      (Finset.prod_pos fun j _ => total_pos j.2 _).ne'
    rw [chance_eq, log_mul a1 (mul_ne_zero (exp_pos _).ne' a2), log_mul (exp_pos _).ne' a2, log_exp,
      log_prod fun j _ => (hp i j).ne', log_prod fun j _ => (total_pos j.2 _).ne']
    have : ∀ j : {j // 0 < (u i).w j}, log (total ((u i).w j) (leave src q ((u i).st j.1.castSucc) - leave src q ((u i).st j.1.succ)))
        = logTotal ((u i).w j) (leave src q ((u i).st j.1.castSucc)) := fun j => by
      have h0 : leave src q ((u i).st j.1.succ) = 0 := Finset.sum_eq_zero fun h _ => ite_eq_right (hF i j h)
      rw [h0, sub_zero]; rfl
    rw [Finset.sum_congr rfl fun j _ => this j]; ring
  have k1 : ∑ r, timeB u r * leave src q' r < ∑ r, timeB u r * leave src q r :=
    Finset.sum_lt_sum (fun r _ => mul_le_mul_of_nonneg_left (hle r) (hB r).2)
      ⟨src h₀, Finset.mem_univ _, mul_lt_mul_of_pos_left hlt (lt_of_lt_of_le (hE h₀).2 (hB _).1)⟩
  have k2 : ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, logTotal ((u i).w j) (leave src q ((u i).st j.1.castSucc))
      ≤ ∑ i, (u i).n * ∑ j : {j // 0 < (u i).w j}, logTotal ((u i).w j) (leave src q' ((u i).st j.1.castSucc)) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ =>
      (strictAnti_of_hasDerivAt_neg (fun k => hasDerivAt_logTotal j.2 k) fun k => by
        linarith [meanIn_pos j.2 k]).antitone (hle _)) (hn i).le
  have k3 := log_le_log ((lik_pos_iff hn src hq').mpr hp') (hb.2 q' hq')
  rw [log_lik hq' hp', log_lik hb.1 hp, hform q hp, hform q' hp'] at k3
  simp only [same] at k3
  linarith

/-- The rates between two sets of rates, with the shares and the totals on a line. -/
noncomputable def between (src : H → S) (q q' : H → ℝ) (t : ℝ) (h : H) : ℝ :=
  ((1 - t) * leave src q (src h) + t * leave src q' (src h))
    * ((1 - t) * (q h / leave src q (src h)) + t * (q' h / leave src q' (src h)))

lemma leave_between {src : H → S} {q q' : H → ℝ} (hq : ∀ h, 0 < leave src q (src h)) (hq' : ∀ h, 0 < leave src q' (src h))
    (t : ℝ) (r : S) : leave src (between src q q' t) r = (1 - t) * leave src q r + t * leave src q' r := by
  by_cases hr : ∃ h, src h = r
  · obtain ⟨h, rfl⟩ := hr
    have shares : ∀ q : H → ℝ, 0 < leave src q (src h) →
        ∑ k, (if src k = src h then q k / leave src q (src h) else 0) = 1 := fun q hq => by
      have : ∀ k, (if src k = src h then q k / leave src q (src h) else 0)
          = (if src k = src h then q k else 0) / leave src q (src h) := fun k => by split_ifs <;> simp
      simp_rw [this]
      rw [← Finset.sum_div]; exact div_self hq.ne'
    have e : ∀ k, (if src k = src h then between src q q' t k else 0)
        = ((1 - t) * leave src q (src h) + t * leave src q' (src h))
          * ((1 - t) * (if src k = src h then q k / leave src q (src h) else 0)
            + t * (if src k = src h then q' k / leave src q' (src h) else 0)) := fun k => by
      split_ifs with hk
      · rw [between, hk]
      · ring
    conv_lhs => unfold leave
    simp_rw [e]
    rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, shares q (hq h), shares q' (hq' h)]
    ring
  · have z : ∀ q : H → ℝ, leave src q r = 0 := fun q => Finset.sum_eq_zero fun k _ => ite_eq_right fun hk => hr ⟨k, hk⟩
    rw [z, z, z]; ring

/-- **Theorem 17 (c)** of multistate.rst, one peak: if every interval ends in a final state (and every `D_r > 0` and `T_r > 0`, so that there are
best rates) the best rates are the only top. -/
theorem intervals_one_peak {u : ρ → Hist S H} {src dst : H → S} (hu : ∀ i, (u i).Legal src dst) (hE : Enough u src)
    (hF : EndsFinal u src) : ∃ best, IsBest u src best ∧ ∀ q, IsTop u src q → q = best := by
  have hn : ∀ i, 0 < (u i).n := fun i => (hu i).1
  obtain ⟨q₁, hq₁, hb₁⟩ := intervals_best_exists hu hE
  have h1 : 0 < lik u src fun _ => 1 := (lik_pos_iff hn src fun _ => zero_le_one).mpr fun _ _ => one_pos
  -- every state that is left was left
  have hleft : ∀ h, ∃ i j, src ((u i).way j) = src h := fun h => by
    obtain ⟨h', h2, h3⟩ : ∃ h', src h' = src h ∧ moved u h' ≠ 0 := by
      by_contra hall
      push Not at hall
      refine (hE h).1.ne' (Finset.sum_eq_zero fun k _ => ?_)
      split_ifs with hk
      · exact hall k hk
      · rfl
    obtain ⟨i, j, h4⟩ := seen_of_moved h3
    exact ⟨i, j, by rw [h4, h2]⟩
  have hLpos : ∀ q : H → ℝ, (∀ h, 0 ≤ q h) → (∀ i j, 0 < q ((u i).way j)) → ∀ h, 0 < leave src q (src h) := fun q hq hp h => by
    obtain ⟨i, j, hij⟩ := hleft h
    rw [← hij]; exact lt_of_lt_of_le (hp i j) (le_leave hq _)
  -- a top is above 0, or a small step would raise it
  have toppos : ∀ q, IsTop u src q → 0 < lik u src q := fun q hq => by
    by_contra h0
    have h0 := le_antisymm (not_lt.mp h0) (lik_nonneg u src hq.1)
    have hc : Tendsto (fun e : ℝ => fun h => q h + e) (𝓝[>] 0) (𝓝 q) := by
      have : Continuous fun e : ℝ => fun h => q h + e := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    obtain ⟨e, he, h2⟩ := (eventually_mem_nhdsWithin.and (hc.eventually hq.2)).exists
    have he : 0 < e := he
    have h3 := h2 fun h => add_nonneg (hq.1 h) he.le
    rw [h0] at h3
    exact absurd h3 (not_le.mpr ((lik_pos_iff hn src fun h => add_nonneg (hq.1 h) he.le).mpr fun i j =>
      add_pos_of_nonneg_of_pos (hq.1 _) he))
  -- on the way between two sets of rates the log-likelihood is above the chord, strictly unless they agree in what was seen
  have chord : ∀ q q' : H → ℝ, (∀ h, 0 ≤ q h) → (∀ h, 0 ≤ q' h) → (∀ i j, 0 < q ((u i).way j)) → (∀ i j, 0 < q' ((u i).way j)) →
      ∀ t ∈ Ioo (0 : ℝ) 1, (∀ h, 0 ≤ between src q q' t h) ∧ (∀ i j, 0 < between src q q' t ((u i).way j)) ∧
        (1 - t) * logLik u src q + t * logLik u src q' ≤ logLik u src (between src q q' t) ∧
        ((∃ i j, q ((u i).way j) ≠ q' ((u i).way j)) →
          (1 - t) * logLik u src q + t * logLik u src q' < logLik u src (between src q q' t)) := by
    intro q q' hq hq' hp hp' t ht
    have L0 := hLpos q hq hp
    have L0' := hLpos q' hq' hp'
    have t0 : 0 < 1 - t := by linarith [ht.2]
    have mid : ∀ h, 0 < (1 - t) * leave src q (src h) + t * leave src q' (src h) := fun h =>
      add_pos (mul_pos t0 (L0 h)) (mul_pos ht.1 (L0' h))
    have b0 : ∀ h, 0 ≤ between src q q' t h := fun h => mul_nonneg (mid h).le
      (add_nonneg (mul_nonneg t0.le (div_nonneg (hq h) (L0 h).le)) (mul_nonneg ht.1.le (div_nonneg (hq' h) (L0' h).le)))
    have bp : ∀ i j, 0 < between src q q' t ((u i).way j) := fun i j => mul_pos (mid _)
      (add_pos (mul_pos t0 (div_pos (hp i j) (L0 _))) (mul_pos ht.1 (div_pos (hp' i j) (L0' _))))
    refine ⟨b0, bp, ?_⟩
    have eS : ∀ i, (u i).spent (leave src (between src q q' t)) 0
        = (1 - t) * (u i).spent (leave src q) 0 + t * (u i).spent (leave src q') 0 := fun i => by
      unfold Hist.spent
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun k _ => by rw [leave_between L0 L0']; ring
    set A : ∀ i, Fin (u i).m → ℝ := fun i j => log (q ((u i).way j) / leave src q (src ((u i).way j)))
    set A' : ∀ i, Fin (u i).m → ℝ := fun i j => log (q' ((u i).way j) / leave src q' (src ((u i).way j)))
    have eB : ∀ i j, log (between src q q' t ((u i).way j) / leave src (between src q q' t) (src ((u i).way j)))
        = log ((1 - t) * (q ((u i).way j) / leave src q (src ((u i).way j))) + t * (q' ((u i).way j) / leave src q' (src ((u i).way j)))) :=
      fun i j => by rw [leave_between L0 L0', between, mul_div_cancel_left₀ _ (mid _).ne']
    have c1 : ∀ i j, (1 - t) * A i j + t * A' i j
        ≤ log (between src q q' t ((u i).way j) / leave src (between src q q' t) (src ((u i).way j))) := fun i j => by
      rw [eB]
      exact strictConcaveOn_log_Ioi.concaveOn.2 (div_pos (hp i j) (L0 _)) (div_pos (hp' i j) (L0' _)) t0.le ht.1.le (by ring)
    have c2 : ∀ i j, (1 - t) * moveLog ((u i).w j) (leave src q (src ((u i).way j)))
          + t * moveLog ((u i).w j) (leave src q' (src ((u i).way j)))
        ≤ moveLog ((u i).w j) (leave src (between src q q' t) (src ((u i).way j))) := fun i j => by
      rw [leave_between L0 L0']
      exact (moveLog_strict _).concaveOn.2 (mem_Ioi.mpr (L0 _)) (mem_Ioi.mpr (L0' _)) t0.le ht.1.le (by ring)
    have c3 : ∀ i, (1 - t) * (∑ j, (A i j + moveLog ((u i).w j) (leave src q (src ((u i).way j)))) - (u i).spent (leave src q) 0)
          + t * (∑ j, (A' i j + moveLog ((u i).w j) (leave src q' (src ((u i).way j)))) - (u i).spent (leave src q') 0)
        = ∑ j, (((1 - t) * A i j + t * A' i j) + ((1 - t) * moveLog ((u i).w j) (leave src q (src ((u i).way j)))
          + t * moveLog ((u i).w j) (leave src q' (src ((u i).way j))))) - (u i).spent (leave src (between src q q' t)) 0 := fun i => by
      rw [eS, mul_sub, mul_sub, Finset.mul_sum, Finset.mul_sum]
      have : ∀ a b c d : ℝ, a - b + (c - d) = a + c - (b + d) := fun a b c d => by ring
      rw [this, ← Finset.sum_add_distrib]
      congr 1
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [logLik_final hu hF hq hp, logLik_final hu hF hq' hp', logLik_final hu hF b0 bp, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_add_distrib]
    have eq : ∀ i, (1 - t) * ((u i).n * (∑ j, (A i j + moveLog ((u i).w j) (leave src q (src ((u i).way j)))) - (u i).spent (leave src q) 0))
          + t * ((u i).n * (∑ j, (A' i j + moveLog ((u i).w j) (leave src q' (src ((u i).way j)))) - (u i).spent (leave src q') 0))
        = (u i).n * (∑ j, (((1 - t) * A i j + t * A' i j) + ((1 - t) * moveLog ((u i).w j) (leave src q (src ((u i).way j)))
          + t * moveLog ((u i).w j) (leave src q' (src ((u i).way j))))) - (u i).spent (leave src (between src q q' t)) 0) := fun i => by
      rw [← c3]; ring
    rw [Finset.sum_congr rfl fun i _ => eq i]
    refine ⟨Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
      (sub_le_sub_right (Finset.sum_le_sum fun j _ => add_le_add (c1 i j) (c2 i j)) _) (hn i).le, ?_⟩
    rintro ⟨i₀, j₀, hne⟩
    refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left
      (sub_le_sub_right (Finset.sum_le_sum fun j _ => add_le_add (c1 i j) (c2 i j)) _) (hn i).le) ⟨i₀, Finset.mem_univ _, ?_⟩
    refine mul_lt_mul_of_pos_left (sub_lt_sub_right (Finset.sum_lt_sum (fun j _ => add_le_add (c1 i₀ j) (c2 i₀ j))
      ⟨j₀, Finset.mem_univ _, ?_⟩) _) (hn i₀)
    by_cases hLL : leave src q (src ((u i₀).way j₀)) = leave src q' (src ((u i₀).way j₀))
    · refine add_lt_add_of_lt_of_le ?_ (c2 i₀ j₀)
      rw [eB]
      refine strictConcaveOn_log_Ioi.2 (div_pos (hp i₀ j₀) (L0 _)) (div_pos (hp' i₀ j₀) (L0' _)) (fun h => hne ?_) t0 ht.1 (by ring)
      rw [hLL] at h
      exact (div_left_inj₀ (L0' _).ne').mp h
    · refine add_lt_add_of_le_of_lt (c1 i₀ j₀) ?_
      rw [leave_between L0 L0']
      exact (moveLog_strict _).2 (mem_Ioi.mpr (L0 _)) (mem_Ioi.mpr (L0' _)) hLL t0 ht.1 (by ring)
  -- a top is a best answer, as good as `q₁`, and agrees with every other best answer in what was seen
  have hp₁ : ∀ i j, 0 < q₁ ((u i).way j) := (lik_pos_iff hn src hq₁).mp (lt_of_lt_of_le h1 (hb₁ _ fun _ => zero_le_one))
  have near : ∀ q q' : H → ℝ, (∀ h, 0 < leave src q (src h)) → Tendsto (between src q q') (𝓝[>] 0) (𝓝 q) := fun q q' hL => by
    refine tendsto_pi_nhds.mpr fun h => ?_
    have hc : Continuous fun t => between src q q' t h := by unfold between; fun_prop
    have e : between src q q' 0 h = q h := by
      have := (hL h).ne'
      simp only [between]; field_simp; ring
    rw [← e]
    exact (hc.tendsto 0).mono_left nhdsWithin_le_nhds
  have topbest : ∀ q, IsTop u src q → lik u src q = lik u src q₁ := fun q hq => by
    have hpos := toppos q hq
    have hp := (lik_pos_iff hn src hq.1).mp hpos
    refine le_antisymm (hb₁ q hq.1) ?_
    by_contra hlt
    push Not at hlt
    obtain ⟨t, ⟨ht0, ht1⟩, h2⟩ := ((eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iio_mem_nhds one_pos))).and
      ((near q q₁ (hLpos q hq.1 hp)).eventually hq.2)).exists
    have ht0 : 0 < t := ht0
    obtain ⟨b0, bp, bl, -⟩ := chord q q₁ hq.1 hq₁ hp hp₁ t ⟨ht0, ht1⟩
    have h3 := log_le_log ((lik_pos_iff hn src b0).mpr bp) (h2 b0)
    have h4 := log_lt_log hpos hlt
    rw [log_lik b0 bp, log_lik hq.1 hp] at h3
    rw [log_lik hq.1 hp, log_lik hq₁ hp₁] at h4
    nlinarith
  refine ⟨q₁, ⟨hq₁, hb₁⟩, fun q hq => ?_⟩
  have hp := (lik_pos_iff hn src hq.1).mp (toppos q hq)
  have hbq : IsBest u src q := ⟨hq.1, fun q' hq' => (hb₁ q' hq').trans (topbest q hq).ge⟩
  have hseen : ∀ i j, q ((u i).way j) = q₁ ((u i).way j) := by
    by_contra hne
    push Not at hne
    obtain ⟨b0, bp, -, bs⟩ := chord q q₁ hq.1 hq₁ hp hp₁ (1 / 2) ⟨by norm_num, by norm_num⟩
    have h2 := bs hne
    have h3 := log_le_log ((lik_pos_iff hn src b0).mpr bp) (hb₁ _ b0)
    have h4 := congrArg log (topbest q hq)
    rw [log_lik b0 bp, log_lik hq₁ hp₁] at h3
    rw [log_lik hq.1 hp, log_lik hq₁ hp₁] at h4
    linarith
  ext h
  by_cases hm : moved u h = 0
  · rw [unseen_zero hu hE hF hbq hp hm, unseen_zero hu hE hF ⟨hq₁, hb₁⟩ hp₁ hm]
  · obtain ⟨i, j, rfl⟩ := seen_of_moved hm
    exact hseen i j

/-! ## Two best answers -/

/-- Units that are known to be in the state 0 until `ε`, to have moved to 1 between `ε` and `t - ε`, and to have left 1 for the final state
2 at `t`. -/
noncomputable def passing (ε t : ℝ) : Hist (Fin 3) (Fin 2) where
  m := 2
  st := ![0, 1, 2]
  way := ![0, 1]
  b := 0
  e := t
  a := ![ε, t]
  w := ![t - 2 * ε, 0]
  n := 1

/-- The two ways: from 0 to 1, and from 1 to 2. -/
def from2 : Fin 2 → Fin 3 := ![0, 1]
def to2 : Fin 2 → Fin 3 := ![1, 2]

/-- Its times and widths, with plain numbers for the indices. -/
noncomputable def pt (ε t : ℝ) (v : Fin 2 → ℝ) : Fin 4 → ℝ := (passing ε t).times v
noncomputable def pw (ε t : ℝ) : Fin 2 → ℝ := ![t - 2 * ε, 0]

lemma passing_times (ε t : ℝ) (v : Fin 2 → ℝ) : pt ε t v 0 = 0 ∧ pt ε t v 1 = ε + v 0 ∧ pt ε t v 2 = t + v 1 ∧ pt ε t v 3 = t := by
  have e : pt ε t v = Fin.cons 0 (Fin.snoc (α := fun _ => ℝ) (fun j => ![ε, t] j + v j) t : Fin 3 → ℝ) := rfl
  rw [e]
  refine ⟨rfl, ?_, ?_, ?_⟩
  · change (Fin.snoc (α := fun _ => ℝ) (fun j => ![ε, t] j + v j) t : Fin 3 → ℝ) 0 = _
    simp [Fin.snoc]
  · change (Fin.snoc (α := fun _ => ℝ) (fun j => ![ε, t] j + v j) t : Fin 3 → ℝ) 1 = _
    simp [Fin.snoc]
  · change (Fin.snoc (α := fun _ => ℝ) (fun j => ![ε, t] j + v j) t : Fin 3 → ℝ) 2 = _
    simp [Fin.snoc]

lemma passing_legal {ε t : ℝ} (h0 : 0 < ε) (ht : 2 * ε < t) : (passing ε t).Legal from2 to2 := by
  refine ⟨one_pos, fun j => ?_, fun j => ?_, fun i => ?_⟩
  · change Fin 2 at j
    fin_cases j <;> simp [passing, from2, to2]
  · change Fin 2 at j
    fin_cases j <;> simp [passing]; linarith
  · obtain ⟨a0, a1, a2, a3⟩ := passing_times ε t (pw ε t)
    obtain ⟨b0, b1, b2, b3⟩ := passing_times ε t 0
    have e0 : pw ε t 0 = t - 2 * ε := rfl
    have e1 : pw ε t 1 = 0 := rfl
    have z : ∀ j : Fin 2, (0 : Fin 2 → ℝ) j = 0 := fun _ => rfl
    change Fin 3 at i
    fin_cases i
    · change pt ε t (pw ε t) 0 ≤ pt ε t 0 1
      rw [a0, b1, z]; linarith
    · change pt ε t (pw ε t) 1 ≤ pt ε t 0 2
      rw [a1, b2, e0, z]; linarith
    · change pt ε t (pw ε t) 2 ≤ pt ε t 0 3
      rw [a2, b3, e1]; linarith

lemma leave_from2 (q : Fin 2 → ℝ) : leave from2 q 0 = q 0 ∧ leave from2 q 1 = q 1 ∧ leave from2 q 2 = 0 := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [leave, from2, Fin.sum_univ_two]

/-- Its chance: `e^{-ε (Λ₁ + Λ₂)}` times the density of the sum of the two times at `t - 2 ε`. -/
lemma passing_chance {ε t : ℝ} (ht : 2 * ε < t) (q : Fin 2 → ℝ) :
    (passing ε t).chance from2 q = exp (-(ε * (q 0 + q 1))) * MultistateIllness.both (q 0) (q 1) (t - 2 * ε) := by
  obtain ⟨l0, l1, l2⟩ := leave_from2 q
  obtain ⟨b0, b1, b2, b3⟩ := passing_times ε t 0
  have hw : 0 < t - 2 * ε := by linarith
  have hs : (passing ε t).spent (leave from2 q) 0 = q 0 * ε + q 1 * (t - ε) := by
    change ∑ i : Fin 3, leave from2 q ((passing ε t).st i) * ((passing ε t).times 0 i.succ - (passing ε t).times 0 i.castSucc) = _
    rw [Fin.sum_univ_three]
    change leave from2 q 0 * (pt ε t 0 1 - pt ε t 0 0)
      + leave from2 q 1 * (pt ε t 0 2 - pt ε t 0 1)
      + leave from2 q 2 * (pt ε t 0 3 - pt ε t 0 2) = _
    rw [l0, l1, l2, b0, b1, b2, b3]
    simp
  have hp : ∏ j, q ((passing ε t).way j) = q 0 * q 1 := by
    change ∏ j : Fin 2, q ((passing ε t).way j) = _
    rw [Fin.prod_univ_two]; rfl
  have ht' : ∏ j : {j // 0 < (passing ε t).w j}, total ((passing ε t).w j)
      (leave from2 q ((passing ε t).st j.1.castSucc) - leave from2 q ((passing ε t).st j.1.succ)) = total (t - 2 * ε) (q 0 - q 1) := by
    have huniq : ∀ j : {j // 0 < (passing ε t).w j}, j = ⟨(0 : Fin 2), hw⟩ := fun j => by
      obtain ⟨j, hj⟩ := j
      change Fin 2 at j
      refine Subtype.ext ?_
      fin_cases j
      · rfl
      · exact absurd hj (lt_irrefl (0 : ℝ))
    rw [Fintype.prod_eq_single (⟨(0 : Fin 2), hw⟩ : {j // 0 < (passing ε t).w j}) fun j hj => absurd (huniq j) hj]
    change total (t - 2 * ε) (leave from2 q 0 - leave from2 q 1) = _
    rw [l0, l1]
  rw [chance_eq, hs, hp, ht', MultistateIllness.both, MultistateIllness.g_eq_total]
  have e : exp (-(q 0 * ε + q 1 * (t - ε))) = exp (-(ε * (q 0 + q 1))) * exp (-(q 1 * (t - 2 * ε))) := by
    rw [← exp_add]; congr 1; ring
  rw [e]; ring

/-- The two units of the page: `ε = 0.01`, and the times 1 and 7. -/
noncomputable def pair : Fin 2 → Hist (Fin 3) (Fin 2) := ![passing 0.01 1, passing 0.01 7]

lemma pair_legal (i : Fin 2) : (pair i).Legal from2 to2 := by
  fin_cases i
  · exact passing_legal (by norm_num) (by norm_num)
  · exact passing_legal (by norm_num) (by norm_num)

lemma pair_lik (q : Fin 2 → ℝ) : lik pair from2 q = exp (-(0.02 * (q 0 + q 1)))
    * (MultistateIllness.both (q 0) (q 1) 0.98 * MultistateIllness.both (q 0) (q 1) 6.98) := by
  have h1 := passing_chance (ε := 0.01) (t := 1) (by norm_num) q
  have h2 := passing_chance (ε := 0.01) (t := 7) (by norm_num) q
  have e1 : (1 : ℝ) - 2 * 0.01 = 0.98 := by norm_num
  have e2 : (7 : ℝ) - 2 * 0.01 = 6.98 := by norm_num
  rw [e1] at h1; rw [e2] at h2
  rw [lik, Fin.prod_univ_two]
  change (passing 0.01 1).chance from2 q ^ (1 : ℝ) * (passing 0.01 7).chance from2 q ^ (1 : ℝ) = _
  rw [rpow_one, rpow_one, h1, h2]
  have e : exp (-(0.02 * (q 0 + q 1))) = exp (-(0.01 * (q 0 + q 1))) * exp (-(0.01 * (q 0 + q 1))) := by
    rw [← exp_add]; congr 1; ring
  rw [e]; ring

lemma pair_enough : Enough pair from2 := by
  have hn : ∀ i, 0 < (pair i).n := fun i => (pair_legal i).1
  have hm : ∀ h : Fin 2, 0 < moved pair h := fun h => by
    have := moved_pos hn 0 (by change Fin 2; exact h)
    have e : (pair 0).way (by change Fin 2; exact h) = h := by fin_cases h <;> rfl
    rwa [e] at this
  intro h
  constructor
  · refine Finset.sum_pos' (fun k _ => ?_) ⟨h, Finset.mem_univ _, by simp [hm h]⟩
    split_ifs
    · exact (hm k).le
    · exact le_rfl
  · have one : ∀ ε t : ℝ, 0 < ε → 2 * ε < t → ∀ h : Fin 2, 0 < (passing ε t).n * ∑ k, if (passing ε t).st k = from2 h then
        (passing ε t).times 0 k.succ - (passing ε t).times (passing ε t).w k.castSucc else 0 := fun ε t h0 ht h => by
      obtain ⟨a0, a1, a2, a3⟩ := passing_times ε t (pw ε t)
      obtain ⟨b0, b1, b2, b3⟩ := passing_times ε t 0
      have e0 : pw ε t 0 = t - 2 * ε := rfl
      have z : ∀ j : Fin 2, (0 : Fin 2 → ℝ) j = 0 := fun _ => rfl
      change 0 < (1 : ℝ) * ∑ k : Fin 3, if (![0, 1, 2] : Fin 3 → Fin 3) k = from2 h then
        (passing ε t).times 0 k.succ - (passing ε t).times (passing ε t).w k.castSucc else 0
      rw [one_mul, Fin.sum_univ_three]
      change 0 < ((if (0 : Fin 3) = from2 h then pt ε t 0 1 - pt ε t (pw ε t) 0 else 0)
        + if (1 : Fin 3) = from2 h then pt ε t 0 2 - pt ε t (pw ε t) 1 else 0)
        + if (2 : Fin 3) = from2 h then pt ε t 0 3 - pt ε t (pw ε t) 2 else 0
      rw [a0, a1, b1, b2, e0, z, z]
      fin_cases h
      · simp [from2]; exact h0
      · simp [from2]; linarith
    rw [least, Fin.sum_univ_two]
    exact add_pos (one 0.01 1 (by norm_num) (by norm_num) h) (one 0.01 7 (by norm_num) (by norm_num) h)

/-- **Theorem 17 (c)** of multistate.rst, more than one peak: with an interval that does not end in a final state there can be two best answers, though
every state that is left was left, and some time was spent in it for certain. -/
theorem intervals_two_best : (∀ i, (pair i).Legal from2 to2) ∧ Enough pair from2 ∧
    ∃ q q', IsBest pair from2 q ∧ IsBest pair from2 q' ∧ q ≠ q' := by
  refine ⟨pair_legal, pair_enough, ?_⟩
  have hn : ∀ i, 0 < (pair i).n := fun i => (pair_legal i).1
  obtain ⟨q, hq, hb⟩ := intervals_best_exists pair_legal pair_enough
  -- the rates exchanged are as good
  refine ⟨q, ![q 1, q 0], ⟨hq, hb⟩, ⟨fun h => ?_, fun q' hq' => ?_⟩, fun he => ?_⟩
  · fin_cases h
    · exact hq 1
    · exact hq 0
  · refine (hb q' hq').trans (le_of_eq ?_)
    rw [pair_lik, pair_lik]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    rw [MultistateIllness.both_comm (q 0), MultistateIllness.both_comm (q 0), add_comm (q 0)]
  · -- two equal rates are not best
    have h01 : q 0 = q 1 := congrFun he 0
    have hpos : 0 < lik pair from2 q := lt_of_lt_of_le ((lik_pos_iff hn from2 fun _ => zero_le_one).mpr fun _ _ => one_pos)
      (hb (fun _ => 1) fun _ => zero_le_one)
    have hσ : 0 < q 0 := (lik_pos_iff hn from2 hq).mp hpos 0 (0 : Fin 2)
    have hσ0 : ∃ σ, σ = q 0 := ⟨_, rfl⟩
    obtain ⟨σ, hσe⟩ := hσ0
    rw [← hσe] at hσ h01
    have eq : ∀ s : ℝ, 0 < s → lik pair from2 (fun _ => s) = 0.98 * 6.98 * exp (4 * log s - 8 * s) := fun s hs => by
      have e : ∀ t : ℝ, MultistateIllness.g s s t = t * exp (-(s * t)) := fun t => by
        have : (fun u : ℝ => exp (-(s * u) - s * (t - u))) = fun _ => exp (-(s * t)) := by ext u; congr 1; ring
        rw [MultistateIllness.g, this]; simp
      have e2 : exp (4 * log s - 8 * s) = s * s * (s * s) * (exp (-(0.02 * (s + s))) * (exp (-(s * 0.98)) * exp (-(s * 6.98)))) := by
        rw [← exp_add, ← exp_add]
        conv_rhs => rw [← exp_log hs]
        simp only [← exp_add, log_exp]
        congr 1
        rw [exp_log hs]; ring
      rw [pair_lik, MultistateIllness.both, MultistateIllness.both, e, e, e2]; ring
    have hqσ : q = fun _ => σ := by ext h; fin_cases h; exacts [hσe.symm, h01.symm]
    -- the best of these is at one half
    have hhalf : σ = 1 / 2 := by
      have h1 := hb (fun _ => 1 / 2) fun _ => by norm_num
      rw [hqσ, eq _ (by norm_num), eq σ hσ] at h1
      have h2 := exp_le_exp.mp (le_of_mul_le_mul_left h1 (by norm_num))
      by_contra hne
      have h3 := log_lt_sub_one_of_pos (by linarith : 0 < 2 * σ) (fun h => hne (by linarith))
      rw [log_mul two_ne_zero hσ.ne'] at h3
      rw [one_div, log_inv] at h2
      linarith
    -- and there a small difference of the two is better
    have h1 := hb ![σ + 0.03, σ - 0.03] fun h => by fin_cases h <;> simp [hhalf] <;> norm_num
    have k1 := MultistateIllness.both_split (σ := σ) (h := 0.03) (t := 0.98) hσ (by norm_num) (by norm_num) (by rw [hhalf]; norm_num)
    have k2 := MultistateIllness.both_split (σ := σ) (h := 0.03) (t := 6.98) hσ (by norm_num) (by norm_num) (by rw [hhalf]; norm_num)
    have p1 := MultistateIllness.both_pos hσ hσ (by norm_num : (0 : ℝ) < 0.98)
    have p2 := MultistateIllness.both_pos hσ hσ (by norm_num : (0 : ℝ) < 6.98)
    rw [pair_lik, pair_lik] at h1
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at h1
    rw [← h01, ← hσe, show σ + 0.03 + (σ - 0.03) = σ + σ by ring] at h1
    have h2 := le_of_mul_le_mul_left h1 (exp_pos _)
    rw [hhalf] at k1 k2 p1 p2 h2
    have f1 : (0 : ℝ) < (1 - 0.03 ^ 2 / (1 / 2) ^ 2) * (1 + 0.03 ^ 2 * 0.98 ^ 2 / 6) := by norm_num
    have f2 : (0 : ℝ) < (1 - 0.03 ^ 2 / (1 / 2) ^ 2) * (1 + 0.03 ^ 2 * 6.98 ^ 2 / 6) := by norm_num
    have k3 := mul_le_mul k1 k2 (mul_pos p2 f2).le ((mul_pos p1 f1).le.trans k1)
    have k4 := k3.trans h2
    have k5 : MultistateIllness.both (1 / 2) (1 / 2) 0.98 * MultistateIllness.both (1 / 2) (1 / 2) 6.98
        * (((1 - 0.03 ^ 2 / (1 / 2) ^ 2) * (1 + 0.03 ^ 2 * 0.98 ^ 2 / 6)) * ((1 - 0.03 ^ 2 / (1 / 2) ^ 2) * (1 + 0.03 ^ 2 * 6.98 ^ 2 / 6)))
        ≤ MultistateIllness.both (1 / 2) (1 / 2) 0.98 * MultistateIllness.both (1 / 2) (1 / 2) 6.98 * 1 := by
      rw [mul_one]; refine le_trans (le_of_eq ?_) k4; ring
    have k6 := le_of_mul_le_mul_left k5 (mul_pos p1 p2)
    norm_num at k6

end Surpyval.MultistateIntervals

#print axioms Surpyval.MultistateIntervals.intervals_one_peak
#print axioms Surpyval.MultistateIntervals.intervals_two_best
