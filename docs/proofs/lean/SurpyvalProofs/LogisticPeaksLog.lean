import SurpyvalProofs.LogisticPeaksWhole
import SurpyvalProofs.LogisticEntry

/-!
# The LogLogistic is the Logistic of the logs of the ages

So all of `docs/proofs/logistic_peaks.rst` is for a LogLogistic too, with `b = β` and `a = β log α`. Its log-likelihood is that of the Logistic for the logs of the ages, less the sum of the logs of the ages at failure, which no member changes. The rows are those of `Definitions.lean`, with
`LogLogistic.sf` and `LogLogistic.df` (`llSurv`, `llDens`); a start of a window at 0, or of a range, is minus infinity in the logs.

A unit still running at the age 0 is left out: it says nothing and adds 0.
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksLog

open LogisticPeaksRows LogisticPeaksOneShape

/-- The log of an age at which a stretch starts, `⊥` for 0. -/
noncomputable def logStart (x : ℝ) : WithBot ℝ := if x = 0 then ⊥ else (log x : ℝ)

/-- The log of an age at which a stretch ends. -/
noncomputable def logEnd (r : WithTop ℝ) : WithTop ℝ := r.map log

/-- The row in the logs of its ages. A range from the age 0 is a unit found failed by its end. -/
noncomputable def logRow (row : Row) : AgeRow where
  seen := match row.seen with
    | .failedAt x => .failedAt (log x)
    | .running x => .running (log x)
    | .failedBy x => .failedBy (log x)
    | .failedBetween x y => if x = 0 then .failedBy (log y) else .failedBetween (log x) (log y)
  l := logStart row.l
  r := logEnd row.r
  n := row.n

/-- The chance of a failure after the age `p` and by `q`, `⊤` for no end. -/
noncomputable def llBetween (alpha beta p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => llSurv alpha beta p
  | (q : ℝ) => llSurv alpha beta p - llSurv alpha beta q

/-- The chance of what is known, the density for a failure at a known age. -/
noncomputable def llChance (alpha beta : ℝ) (row : Row) : ℝ := match row.seen with
  | .failedAt x => llDens alpha beta x
  | .running x => llBetween alpha beta x row.r
  | .failedBy x => llBetween alpha beta row.l x
  | .failedBetween x y => llBetween alpha beta x y

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of the LogLogistic for rows of every kind. -/
noncomputable def llAll (D : ι → Row) (alpha beta : ℝ) : ℝ := ∑ i, (D i).n * (log (llChance alpha beta (D i)) - log (llBetween alpha beta (D i).l (D i).r))

/-- A legal row, and not a unit still running at the age 0. -/
def Later (row : Row) : Prop := row.Legal ∧ ∀ x, row.seen = .running x → 0 < x

/-- The log of an age at failure, 0 for the other rows. -/
noncomputable def logAtFailure (row : Row) : ℝ := match row.seen with
  | .failedAt x => log x
  | _ => 0

lemma share_log {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) : share beta (beta * log alpha) (log x) = 1 - llSurv alpha beta x := by
  unfold share llSurv
  have e : (x / alpha) ^ beta = exp (beta * log x - beta * log alpha) := by rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne']; ring_nf
  rw [e, exp_neg]; have := exp_pos (beta * log x - beta * log alpha); field_simp; ring

lemma shareStart_log {alpha beta x : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hx : 0 ≤ x) : shareStart beta (beta * log alpha) (logStart x) = 1 - llSurv alpha beta x := by
  unfold logStart
  split_ifs with h
  · subst h; simp [shareStart, llSurv, zero_rpow hb.ne']
  · exact share_log ha (lt_of_le_of_ne hx (Ne.symm h))

lemma inStretch_log {alpha beta p : ℝ} {q : WithTop ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hp : 0 ≤ p) (hq : (p : WithTop ℝ) < q) :
    inStretch beta (beta * log alpha) (logStart p) (logEnd q) = llBetween alpha beta p q := by
  unfold inStretch
  rw [shareStart_log ha hb hp]
  induction q using WithTop.recTopCoe with
  | top => simp [logEnd, shareEnd, llBetween]
  | coe y =>
    have hy : 0 < y := hp.trans_lt (WithTop.coe_lt_coe.mp hq)
    change share beta (beta * log alpha) (log y) - _ = llSurv alpha beta p - llSurv alpha beta y
    rw [share_log ha hy]; ring

lemma logStart_le {x y : ℝ} (hx : 0 ≤ x) (h : x ≤ y) : logStart x ≤ logStart y := by
  unfold logStart
  split_ifs with h1 h2
  · exact le_rfl
  · exact bot_le
  · exact absurd (le_antisymm (by linarith) hx) h1
  · exact WithBot.coe_le_coe.mpr (log_le_log (lt_of_le_of_ne hx (Ne.symm h1)) h)

lemma before_log {p : ℝ} {q : WithTop ℝ} (hp : 0 ≤ p) (hq : (p : WithTop ℝ) < q) : Before (logStart p) (logEnd q) := by
  unfold logStart
  split_ifs with h
  · trivial
  · induction q using WithTop.recTopCoe with
    | top => trivial
    | coe y => exact log_lt_log (lt_of_le_of_ne hp (Ne.symm h)) (WithTop.coe_lt_coe.mp hq)

lemma logEnd_le {q r : WithTop ℝ} {p : ℝ} (hp : 0 ≤ p) (hq : (p : WithTop ℝ) < q) (h : q ≤ r) : logEnd q ≤ logEnd r := by
  induction r using WithTop.recTopCoe with
  | top => exact le_top
  | coe y =>
    induction q using WithTop.recTopCoe with
    | top => simp at h
    | coe x => exact WithTop.coe_le_coe.mpr (log_le_log (hp.trans_lt (WithTop.coe_lt_coe.mp hq)) (WithTop.coe_le_coe.mp h))

lemma logStart_pos {x : ℝ} (hx : 0 < x) : logStart x = ((log x : ℝ) : WithBot ℝ) := by unfold logStart; rw [ite_eq_right hx.ne']

/-- The row in the logs is legal, and its chances are the same, but for the `1 / x` of the density. -/
lemma logRow_spec {row : Row} (h : Later row) {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    (logRow row).Legal ∧ inStretch beta (beta * log alpha) (logRow row).l (logRow row).r = llBetween alpha beta row.l row.r ∧
      log ((logRow row).chance beta (beta * log alpha)) = log (llChance alpha beta row) + logAtFailure row := by
  obtain ⟨⟨hn, hl, h⟩, hrun⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hn hl h hrun
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hl.trans_lt h.1
    have hlr : (l : WithTop ℝ) < r := (WithTop.coe_lt_coe.mpr h.1).trans_le h.2
    refine ⟨⟨hn, ?_, ?_, before_log hl hlr, fun e => absurd trivial e⟩, inStretch_log ha hb hl hlr, ?_⟩
    · change logStart l ≤ ((log x : ℝ) : WithBot ℝ); rw [← logStart_pos hx]; exact logStart_le hl h.1.le
    · exact logEnd_le (q := x) hl (WithTop.coe_lt_coe.mpr h.1) h.2
    · change log (shareDens beta (beta * log alpha) (log x)) = log (llDens alpha beta x) + log x
      have e : shareDens beta (beta * log alpha) (log x) = llDens alpha beta x * x := by
        unfold shareDens; rw [share_log ha hx]; unfold llDens llSurv
        rw [rpow_sub_one (div_pos hx ha).ne']
        have : 0 < (x / alpha) ^ beta := rpow_pos_of_pos (div_pos hx ha) _
        field_simp; ring
      have hd : 0 < llDens alpha beta x := by
        unfold llDens
        have := rpow_pos_of_pos (div_pos hx ha) beta
        have := rpow_pos_of_pos (div_pos hx ha) (beta - 1)
        positivity
      rw [e, log_mul hd.ne' hx.ne']
  | running x =>
    have hx : 0 < x := hrun x rfl
    have hlr : (l : WithTop ℝ) < r := (WithTop.coe_le_coe.mpr h.1).trans_lt h.2
    have hp : (logRow ⟨.running x, l, r, n⟩).p = logStart x := (logStart_pos hx).symm
    refine ⟨⟨hn, ?_, le_rfl, before_log hl hlr, fun _ => ?_⟩, inStretch_log ha hb hl hlr, ?_⟩
    · rw [hp]; exact logStart_le hl h.1
    · rw [hp]; exact before_log hx.le h.2
    · change log (inStretch beta (beta * log alpha) ((log x : ℝ) : WithBot ℝ) (logEnd r)) = log (llBetween alpha beta x r) + 0
      rw [← logStart_pos hx, inStretch_log ha hb hx.le h.2, add_zero]
  | failedBy x =>
    have hx : 0 < x := hl.trans_lt h.1
    have hlx : (l : WithTop ℝ) < x := WithTop.coe_lt_coe.mpr h.1
    have hlr : (l : WithTop ℝ) < r := hlx.trans_le h.2
    refine ⟨⟨hn, le_rfl, logEnd_le (q := x) hl hlx h.2, before_log hl hlr, fun _ => before_log (q := x) hl hlx⟩, inStretch_log ha hb hl hlr, ?_⟩
    change log (inStretch beta (beta * log alpha) (logStart l) (logEnd x)) = log (llBetween alpha beta l x) + 0
    rw [inStretch_log ha hb hl hlx, add_zero]
  | failedBetween x y =>
    obtain ⟨h1, h2, h3⟩ := h
    have hx : 0 ≤ x := hl.trans h1
    have hxy : (x : WithTop ℝ) < y := WithTop.coe_lt_coe.mpr h2
    have hly : (l : WithTop ℝ) < y := WithTop.coe_lt_coe.mpr (h1.trans_lt h2)
    have hlr : (l : WithTop ℝ) < r := hly.trans_le h3
    have main : (logRow ⟨.failedBetween x y, l, r, n⟩).p = logStart x ∧ (logRow ⟨.failedBetween x y, l, r, n⟩).q = logEnd y ∧
        (logRow ⟨.failedBetween x y, l, r, n⟩).chance beta (beta * log alpha) = inStretch beta (beta * log alpha) (logStart x) (logEnd y) := by
      by_cases h0 : x = 0
      · have hl0 : l = 0 := le_antisymm (h0 ▸ h1) hl
        subst h0; subst hl0
        have e : logRow ⟨.failedBetween 0 y, 0, r, n⟩ = ⟨.failedBy (log y), logStart 0, logEnd r, n⟩ := by simp [logRow]
        rw [e]; exact ⟨rfl, rfl, rfl⟩
      · have e : logRow ⟨.failedBetween x y, l, r, n⟩ = ⟨.failedBetween (log x) (log y), logStart l, logEnd r, n⟩ := by simp [logRow, h0]
        have e2 : logStart x = ((log x : ℝ) : WithBot ℝ) := logStart_pos (lt_of_le_of_ne hx (Ne.symm h0))
        rw [e, e2]; exact ⟨rfl, rfl, rfl⟩
    refine ⟨⟨hn, ?_, ?_, before_log hl hlr, fun _ => ?_⟩, inStretch_log ha hb hl hlr, ?_⟩
    · rw [main.1]; exact logStart_le hl h1
    · rw [main.2.1]; exact logEnd_le (q := y) hl hly h3
    · rw [main.1, main.2.1]; exact before_log (q := y) hx hxy
    · rw [main.2.2, inStretch_log ha hb hx hxy]
      change _ = log (llBetween alpha beta x y) + 0
      rw [add_zero]

/-- **The LogLogistic** of logistic_peaks.rst: the log-likelihood is that of the Logistic for the logs of the ages, `b = β` and `a = β log α`, less a number that no member changes. -/
theorem logisticPeaks_loglogistic {D : ι → Row} (hD : ∀ i, Later (D i)) {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    (∀ i, (logRow (D i)).Legal) ∧ llAll D alpha beta = ageLik (fun i => logRow (D i)) beta (beta * log alpha) - ∑ i, (D i).n * logAtFailure (D i) := by
  refine ⟨fun i => (logRow_spec (hD i) ha hb).1, ?_⟩
  unfold llAll ageLik
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨-, h2, h3⟩ := logRow_spec (hD i) ha hb
  rw [h2, h3]
  change _ = (D i).n * _ - _
  ring

/-- `(α, β)` is a peak of the log-likelihood of the LogLogistic if and only if `(β, β log α)` is one of that in `b` and `a`. -/
theorem logisticPeaks_loglogistic_peak {D : ι → Row} (hD : ∀ i, Later (D i)) {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    IsPeakOf (fun q : ℝ × ℝ => llAll D q.1 q.2) (Ioi 0 ×ˢ Ioi 0) (alpha, beta) ↔ IsPeakOf (fun q : ℝ × ℝ => ageLik (fun i => logRow (D i)) q.1 q.2) (Ioi 0 ×ˢ univ) (beta, beta * log alpha) := by
  have eL : ∀ x y, 0 < x → 0 < y → llAll D x y = ageLik (fun i => logRow (D i)) y (y * log x) - ∑ i, (D i).n * logAtFailure (D i) := fun x y hx hy => (logisticPeaks_loglogistic hD hx hy).2
  constructor
  · rintro ⟨-, h⟩
    refine ⟨⟨hb, trivial⟩, ?_⟩
    have ht : Tendsto (fun q : ℝ × ℝ => (exp (q.2 / q.1), q.1)) (𝓝 (beta, beta * log alpha)) (𝓝 (alpha, beta)) := by
      have hc : ContinuousAt (fun q : ℝ × ℝ => (exp (q.2 / q.1), q.1)) (beta, beta * log alpha) :=
        (continuous_exp.continuousAt.comp (continuousAt_snd.div continuousAt_fst hb.ne')).prodMk continuousAt_fst
      have e : exp (beta * log alpha / beta) = alpha := by rw [mul_div_cancel_left₀ _ hb.ne', exp_log ha]
      have := hc.tendsto
      simp only [e] at this
      exact this
    filter_upwards [ht.eventually h] with q hq hqS hne
    have hq1 : 0 < q.1 := hqS.1
    have e1 : q.1 * log (exp (q.2 / q.1)) = q.2 := by rw [log_exp]; field_simp
    have h1 := hq ⟨exp_pos _, hq1⟩ fun e => hne (by
      have c1 : q.1 = beta := congrArg Prod.snd e
      have c2 : exp (q.2 / q.1) = alpha := congrArg Prod.fst e
      refine Prod.ext c1 ?_
      rw [← e1, c2, c1])
    change llAll D (exp (q.2 / q.1)) q.1 < llAll D alpha beta at h1
    rw [eL _ _ (exp_pos _) hq1, eL _ _ ha hb, e1] at h1
    linarith
  · rintro ⟨-, h⟩
    refine ⟨⟨ha, hb⟩, ?_⟩
    have ht : Tendsto (fun q : ℝ × ℝ => (q.2, q.2 * log q.1)) (𝓝 (alpha, beta)) (𝓝 (beta, beta * log alpha)) :=
      (continuousAt_snd.prodMk (continuousAt_snd.mul (continuousAt_fst.log ha.ne')) : ContinuousAt (fun q : ℝ × ℝ => (q.2, q.2 * log q.1)) (alpha, beta)).tendsto
    filter_upwards [ht.eventually h] with q hq hqS hne
    have h1 := hq ⟨hqS.2, trivial⟩ fun e => hne (by
      have c1 : q.2 = beta := congrArg Prod.fst e
      have c2 : q.2 * log q.1 = beta * log alpha := congrArg Prod.snd e
      rw [c1] at c2
      have c3 := mul_left_cancel₀ hb.ne' c2
      exact Prod.ext (log_injOn_pos hqS.1 ha c3) c1)
    change llAll D q.1 q.2 < llAll D alpha beta
    rw [eL _ _ hqS.1 hqS.2, eL _ _ ha hb]
    linarith

end Surpyval.LogisticPeaksLog

#print axioms Surpyval.LogisticPeaksLog.logisticPeaks_loglogistic
#print axioms Surpyval.LogisticPeaksLog.logisticPeaks_loglogistic_peak
