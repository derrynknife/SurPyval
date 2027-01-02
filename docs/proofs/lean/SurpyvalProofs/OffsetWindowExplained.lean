import SurpyvalProofs.OffsetWindowChances

/-!
# The best Weibull with an offset in windows: rows that one age explains

**Theorem 11c** of `docs/proofs/offsets_mixtures.rst`, for the Weibulls with an offset before the first known age and a shape of 1 or more (`heights`).

* (a) `explained_no_limit`: if one age explains every row and some row is exact, their log-likelihood has no upper limit.
* (b) `explained_limit_zero`: if an age that is none of the ages `l, p, q, r` explains every row and no row is exact, the upper limit is `0`. `top_reached_by` says which of them have the
  log-likelihood `0`, and `top_reached_iff` when there is one. `explained_any_shape` and `top_not_reached_any_shape` say it of every shape; for an offset at the first known age or after it:
  `likelihood_late_any_shape` in `OffsetWindowBest.lean`.
* (c) `ends_no_limit`: if the exact rows with `x = r = e0` outweigh the ranges with `q = e0 < r`, `e0` the first known age, there is no upper limit.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-- The age `T` explains the row, in the three ways of the page. -/
def WindowRow.ExplainedAt (row : WindowRow) (T : ℝ) : Prop :=
  match row.seen with
  | .range p q => ((T : WithBot ℝ) ≤ row.l ∧ p = row.l) ∨ (row.l < (T : WithBot ℝ) ∧ (T : WithTop ℝ) ≤ row.r ∧ p ≤ (T : WithBot ℝ) ∧ (T : WithTop ℝ) ≤ q) ∨ (row.r < (T : WithTop ℝ) ∧ q = row.r)
  | .exact x => T = x ∨ (row.r < (T : WithTop ℝ) ∧ (x : WithTop ℝ) = row.r)

/-- `T` is none of the ages `l, p, q, r` of the row (nor `x`). -/
def WindowRow.NotAnAge (row : WindowRow) (T : ℝ) : Prop :=
  row.l ≠ (T : WithBot ℝ) ∧ row.r ≠ (T : WithTop ℝ) ∧
    match row.seen with
    | .range p q => p ≠ (T : WithBot ℝ) ∧ q ≠ (T : WithTop ℝ)
    | .exact x => x ≠ T

/-- `gamma` is before all the ages of the row. -/
def WindowRow.AgesAfter (row : WindowRow) (gamma : ℝ) : Prop :=
  (∀ t : ℝ, row.l = t → gamma < t) ∧ (∀ t : ℝ, row.r = t → gamma < t) ∧
    match row.seen with
    | .range p q => (∀ t : ℝ, p = t → gamma < t) ∧ (∀ t : ℝ, q = t → gamma < t)
    | .exact x => gamma < x

lemma exists_before (row : WindowRow) : ∃ c : ℝ, ∀ gamma < c, row.AgesAfter gamma := by
  obtain ⟨l, seen, r, n⟩ := row
  have hb : ∀ p : WithBot ℝ, ∃ c : ℝ, ∀ t : ℝ, p = t → c ≤ t := fun p => by
    induction p with
    | bot => exact ⟨0, by simp⟩
    | coe p => exact ⟨p, fun t ht => (WithBot.coe_injective ht).le⟩
  have ht : ∀ p : WithTop ℝ, ∃ c : ℝ, ∀ t : ℝ, p = t → c ≤ t := fun p => by
    induction p with
    | top => exact ⟨0, by simp⟩
    | coe p => exact ⟨p, fun t ht => (WithTop.coe_injective ht).le⟩
  obtain ⟨c1, h1⟩ := hb l
  obtain ⟨c2, h2⟩ := ht r
  cases seen with
  | exact x =>
    refine ⟨min (min c1 c2) x, fun g hg => ?_⟩
    simp only [lt_min_iff] at hg
    exact ⟨fun t e => hg.1.1.trans_le (h1 t e), fun t e => hg.1.2.trans_le (h2 t e), hg.2⟩
  | range p q =>
    obtain ⟨c3, h3⟩ := hb p
    obtain ⟨c4, h4⟩ := ht q
    refine ⟨min (min c1 c2) (min c3 c4), fun g hg => ?_⟩
    simp only [lt_min_iff] at hg
    exact ⟨fun t e => hg.1.1.trans_le (h1 t e), fun t e => hg.1.2.trans_le (h2 t e), fun t e => hg.2.1.trans_le (h3 t e), fun t e => hg.2.2.trans_le (h4 t e)⟩

/-- Some offset is before `T` and before all the ages. -/
lemma exists_early {ι : Type*} [Fintype ι] (rows : ι → WindowRow) (T : ℝ) : ∃ gamma < T, ∀ i, (rows i).AgesAfter gamma := by
  choose c hc using fun i => exists_before (rows i)
  obtain ⟨M, hM⟩ := (Set.finite_range c).bddBelow
  refine ⟨min M T - 1, by linarith [min_le_right M T], fun i => hc i _ ?_⟩
  have := hM ⟨i, rfl⟩
  linarith [min_le_left M T]

lemma WindowRow.AgesAfter.known {row : WindowRow} {gamma : ℝ} (h : row.AgesAfter gamma) : (gamma : WithTop ℝ) < row.known := by
  obtain ⟨-, -, h3⟩ := h
  unfold WindowRow.known
  cases e : row.seen with
  | exact x => rw [e] at h3; exact WithTop.coe_lt_coe.mpr h3
  | range p q =>
    rw [e] at h3
    change (gamma : WithTop ℝ) < q
    induction q with
    | top => exact WithTop.coe_lt_top _
    | coe q => exact WithTop.coe_lt_coe.mpr (h3.2 q rfl)

/-! ## The hazards as the shape grows, with `H(T) = 1` -/

section Limits

variable {gamma T : ℝ} (hT : gamma < T)
include hT

lemma cum_at_place (beta : ℝ) : offsetCum gamma (T - gamma) beta T = 1 := by
  have h : 0 < T - gamma := by linarith
  rw [offsetCum, max_eq_left h.le, div_self h.ne', one_rpow]

lemma cum_before_place {t : ℝ} (ht : t < T) : Tendsto (fun beta => offsetCum gamma (T - gamma) beta t) atTop (𝓝 0) := by
  have h : 0 < T - gamma := by linarith
  have h0 : 0 ≤ max (t - gamma) 0 / (T - gamma) := div_nonneg (le_max_right _ _) h.le
  have h1 : max (t - gamma) 0 / (T - gamma) < 1 := by rw [div_lt_one h]; exact max_lt (by linarith) h
  exact tendsto_rpow_atTop_of_base_lt_one _ (by linarith) h1

lemma cum_after_place {t : ℝ} (ht : T < t) : Tendsto (fun beta => offsetCum gamma (T - gamma) beta t) atTop atTop := by
  have h : 0 < T - gamma := by linarith
  have h1 : 1 < max (t - gamma) 0 / (T - gamma) := by rw [one_lt_div h]; exact lt_max_of_lt_left (by linarith)
  exact tendsto_rpow_atTop_of_base_gt_one _ h1

/-- `e^(-H)` at a start, which is at `T` or before. -/
lemma start_fades {p : WithBot ℝ} (hp : p ≤ (T : WithBot ℝ)) :
    Tendsto (fun beta => exp (-atStart (offsetCum gamma (T - gamma) beta) p)) atTop (𝓝 (if p = (T : WithBot ℝ) then exp (-1) else 1)) := by
  induction p with
  | bot => simp
  | coe p =>
    simp only [atStart_coe, WithBot.coe_inj]
    split_ifs with h
    · subst h; simp only [cum_at_place hT]; exact tendsto_const_nhds
    · have hlt : p < T := lt_of_le_of_ne (WithBot.coe_le_coe.mp hp) h
      have := (cum_before_place hT hlt).neg.rexp
      simpa using this

lemma end_fades {q : WithTop ℝ} (hq : (T : WithTop ℝ) ≤ q) :
    Tendsto (fun beta => fade (q.map (offsetCum gamma (T - gamma) beta))) atTop (𝓝 (if q = (T : WithTop ℝ) then exp (-1) else 0)) := by
  induction q with
  | top => simp
  | coe q =>
    simp only [WithTop.map_coe, fade_coe, WithTop.coe_inj]
    split_ifs with h
    · subst h; simp only [cum_at_place hT]; exact tendsto_const_nhds
    · have hlt : T < q := lt_of_le_of_ne (WithTop.coe_le_coe.mp hq) (Ne.symm h)
      exact tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (cum_after_place hT hlt))

/-- The way from an age at `T` or after to a later one grows without limit. -/
lemma stretch_grows {s t : ℝ} (hs : T ≤ s) (hst : s < t) :
    Tendsto (fun beta => offsetCum gamma (T - gamma) beta t - offsetCum gamma (T - gamma) beta s) atTop atTop := by
  have h : 0 < T - gamma := by linarith
  have hs' : 0 < s - gamma := by linarith
  have ht' : 0 < t - gamma := by linarith
  have hr : 1 < (t - gamma) / (s - gamma) := by rw [one_lt_div hs']; linarith
  have h1 : Tendsto (fun beta : ℝ => ((t - gamma) / (s - gamma)) ^ beta - 1) atTop atTop := tendsto_atTop_add_const_right _ _ (tendsto_rpow_atTop_of_base_gt_one _ hr)
  refine tendsto_atTop_mono' _ ?_ h1
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with beta hb
  have e1 : offsetCum gamma (T - gamma) beta t = ((t - gamma) / (s - gamma)) ^ beta * offsetCum gamma (T - gamma) beta s := by
    rw [offsetCum, offsetCum, max_eq_left ht'.le, max_eq_left hs'.le, ← mul_rpow (by positivity) (by positivity)]
    congr 1; field_simp
  have e2 : 1 ≤ offsetCum gamma (T - gamma) beta s := by
    rw [offsetCum, max_eq_left hs'.le]
    exact one_le_rpow ((one_le_div h).mpr (by linarith)) hb
  have e3 : 1 ≤ ((t - gamma) / (s - gamma)) ^ beta := one_le_rpow hr.le hb
  rw [e1]
  nlinarith

/-- The hazard at an earlier age over that at a later one goes to `0`. -/
lemma ratio_falls {s t : ℝ} (hs : gamma < s) (hst : s < t) : Tendsto (fun beta => offsetCum gamma (T - gamma) beta s / offsetCum gamma (T - gamma) beta t) atTop (𝓝 0) := by
  have h : 0 < T - gamma := by linarith
  have hs' : 0 < s - gamma := by linarith
  have ht' : 0 < t - gamma := by linarith
  have e : (fun beta => offsetCum gamma (T - gamma) beta s / offsetCum gamma (T - gamma) beta t) = fun beta : ℝ => ((s - gamma) / (t - gamma)) ^ beta := by
    funext beta
    rw [offsetCum, offsetCum, max_eq_left ht'.le, max_eq_left hs'.le, ← div_rpow (by positivity) (by positivity)]
    congr 1; field_simp
  rw [e]
  exact tendsto_rpow_atTop_of_base_lt_one _ (by linarith [div_pos hs' ht']) ((div_lt_one ht').mpr (by linarith))

/-- From `T` or after on, the chance to fail by a later age, or ever, goes to `1`. -/
lemma within_fades {l : ℝ} (hl : T ≤ l) {q : WithTop ℝ} (hq : (l : WithTop ℝ) < q) :
    Tendsto (fun beta => logWithin (offsetCum gamma (T - gamma) beta l) (q.map (offsetCum gamma (T - gamma) beta))) atTop (𝓝 0) := by
  induction q with
  | top => simp
  | coe q =>
    have h1 := stretch_grows hT hl (WithTop.coe_lt_coe.mp hq)
    have h2 : Tendsto (fun beta => exp (-(offsetCum gamma (T - gamma) beta q - offsetCum gamma (T - gamma) beta l))) atTop (𝓝 0) :=
      tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp h1)
    have h3 := (tendsto_const_nhds (x := (1:ℝ))).sub h2
    have h4 := h3.log (by norm_num)
    simpa using h4

/-- **A range that `T` explains**: what it adds tends to a number, which is `0` if `T` is none of its ages. -/
lemma range_settles {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q) (hg : row.AgesAfter gamma) (hx : row.ExplainedAt T)
    (g : ℝ → ℝ → ℝ) : ∃ y, Tendsto (fun beta => row.term (g beta) (offsetCum gamma (T - gamma) beta)) atTop (𝓝 y) ∧ (row.NotAnAge T → y = 0) := by
  have ha : 0 < T - gamma := by linarith
  have hk := hg.known
  have hr2 := hr.2
  have hx2 := hx
  have hg3 := hg.2.2
  simp only [e] at hr2 hg3
  simp only [WindowRow.ExplainedAt, e] at hx2
  rcases hx2 with ⟨hTl, hpl⟩ | ⟨hlT, hTr, hpT, hTq⟩ | ⟨hrT, hqr⟩
  · -- (1)
    refine ⟨0, ?_, fun _ => rfl⟩
    have e1 : ∀ beta, row.term (g beta) (offsetCum gamma (T - gamma) beta) =
        logWithin (atStart (offsetCum gamma (T - gamma) beta) row.l) (q.map (offsetCum gamma (T - gamma) beta)) -
          logWithin (atStart (offsetCum gamma (T - gamma) beta) row.l) (row.r.map (offsetCum gamma (T - gamma) beta)) := fun beta => by
      simp only [WindowRow.term, e, rangeTerm, hpl]; ring
    simp only [e1]
    generalize row.l = l at *
    induction l with
    | bot => simp at hTl
    | coe l =>
      have hl : T ≤ l := WithBot.coe_le_coe.mp hTl
      have hlq : (l : WithTop ℝ) < q := by
        induction q with
        | top => exact WithTop.coe_lt_top _
        | coe q => exact WithTop.coe_lt_coe.mpr (hr2.2.1 l q hpl rfl)
      have := (within_fades hT hl hlq).sub (within_fades hT hl (hlq.trans_le hr2.2.2))
      simpa using this
  · -- (2)
    have h1 := (start_fades hT hpT).sub (end_fades hT hTq)
    have h2 := (start_fades hT hlT.le).sub (end_fades hT hTr)
    have hne : ¬ (p = (T : WithBot ℝ) ∧ q = (T : WithTop ℝ)) := fun ⟨a, b⟩ => lt_irrefl T (hr2.2.1 T T a b)
    have hexp : exp (-1) < 1 := by rw [exp_lt_one_iff]; norm_num
    have hexp0 := exp_pos (-1)
    have hw : (if row.l = (T : WithBot ℝ) then exp (-1) else 1) - (if row.r = (T : WithTop ℝ) then exp (-1) else 0) ≠ 0 := by
      rw [ite_eq_right hlT.ne]
      split_ifs <;> linarith
    have hc : 0 < ((if p = (T : WithBot ℝ) then exp (-1) else 1) - (if q = (T : WithTop ℝ) then exp (-1) else 0)) /
        ((if row.l = (T : WithBot ℝ) then exp (-1) else 1) - (if row.r = (T : WithTop ℝ) then exp (-1) else 0)) := by
      rw [ite_eq_right hlT.ne] at hw ⊢
      refine div_pos ?_ ?_
      · by_cases c1 : p = (T : WithBot ℝ)
        · rw [ite_eq_left c1, ite_eq_right fun c2 => hne ⟨c1, c2⟩]; linarith
        · rw [ite_eq_right c1]; split_ifs <;> linarith
      · split_ifs <;> linarith
    refine ⟨log (((if p = (T : WithBot ℝ) then exp (-1) else 1) - (if q = (T : WithTop ℝ) then exp (-1) else 0)) /
        ((if row.l = (T : WithBot ℝ) then exp (-1) else 1) - (if row.r = (T : WithTop ℝ) then exp (-1) else 0))), ?_, ?_⟩
    · refine ((h1.div h2 hw).log hc.ne').congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℝ)] with beta hb
      exact (range_is_chance (weibull_rises ha hb) hr e hk (g beta)).2.2.symm
    · intro hn
      simp only [WindowRow.NotAnAge, e] at hn
      rw [ite_eq_right hn.2.2.1, ite_eq_right hn.2.2.2, ite_eq_right hn.1, ite_eq_right hn.2.1]
      simp
  · -- (3)
    refine ⟨0, ?_, fun _ => rfl⟩
    subst hqr
    generalize hrr : row.r = r at *
    induction r with
    | top => simp at hrT
    | coe r =>
      have hrT' : r < T := WithTop.coe_lt_coe.mp hrT
      have hgr : gamma < r := hg.2.1 r hrr
      have hR := cum_before_place hT hrT'
      have hpr : p < (r : WithBot ℝ) := by
        induction p with
        | bot => exact WithBot.bot_lt_coe _
        | coe p => exact WithBot.coe_lt_coe.mpr (hr2.2.1 p r rfl rfl)
      have hP : Tendsto (fun beta => atStart (offsetCum gamma (T - gamma) beta) p) atTop (𝓝 0) := by
        induction p with
        | bot => simp
        | coe p => exact cum_before_place hT ((WithBot.coe_lt_coe.mp hpr).trans hrT')
      have hPR : Tendsto (fun beta => atStart (offsetCum gamma (T - gamma) beta) p / offsetCum gamma (T - gamma) beta r) atTop (𝓝 0) := by
        induction p with
        | bot => simp
        | coe p => exact ratio_falls hT (hg3.1 p rfl) (WithBot.coe_lt_coe.mp hpr)
      have low : Tendsto (fun beta => -atStart (offsetCum gamma (T - gamma) beta) p - offsetCum gamma (T - gamma) beta r +
          log (1 - atStart (offsetCum gamma (T - gamma) beta) p / offsetCum gamma (T - gamma) beta r)) atTop (𝓝 0) := by
        have h3 := ((tendsto_const_nhds (x := (1:ℝ))).sub hPR).log (by norm_num)
        have := (hP.neg.sub hR).add h3
        simpa using this
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_
      · filter_upwards [eventually_gt_atTop (0 : ℝ)] with beta hb
        have W := weibull_rises (gamma := gamma) ha hb
        have hk' : (gamma : WithTop ℝ) < row.known := hk
        obtain ⟨k1, k2, -⟩ := W.range_order hr e hk'
        rw [WithTop.map_coe] at k2
        have k2 := WithTop.coe_lt_coe.mp k2
        have k0 := W.start_nonneg row.l
        have kR : 0 < offsetCum gamma (T - gamma) beta r := W.pos hgr
        simp only [WindowRow.term, e, hrr, rangeTerm, WithTop.map_coe, logWithin_coe]
        set L := atStart (offsetCum gamma (T - gamma) beta) row.l
        set P := atStart (offsetCum gamma (T - gamma) beta) p
        set R := offsetCum gamma (T - gamma) beta r
        have b1 := (one_sub_exp_bounds (R - P)).1
        have b2 := (one_sub_exp_bounds (R - L)).2
        have b3 : 0 < (R - P) * exp (-(R - P)) := mul_pos (by linarith) (exp_pos _)
        have b4 : 0 < 1 - exp (-(R - L)) := by
          have : exp (-(R - L)) < 1 := by rw [exp_lt_one_iff]; linarith
          linarith
        have c1 : log (R - P) - (R - P) ≤ log (1 - exp (-(R - P))) := by
          have := log_le_log b3 b1
          rwa [log_mul (by linarith) (exp_ne_zero _), log_exp, ← sub_eq_add_neg] at this
        have c2 : log (1 - exp (-(R - L))) ≤ log R := log_le_log b4 (by linarith)
        have c3 : log (1 - P / R) = log (R - P) - log R := by rw [one_sub_div kR.ne', log_div (by linarith) kR.ne']
        rw [c3]
        linarith
      · filter_upwards [eventually_gt_atTop (0 : ℝ)] with beta hb
        exact range_le_zero (weibull_rises ha hb) hr e hk (g beta)

/-- **An exact row that `T` explains**: what it adds grows without limit. -/
lemma exact_climbs {row : WindowRow} (hr : row.Legal) {x : ℝ} (e : row.seen = .exact x) (hg : row.AgesAfter gamma) (hx : row.ExplainedAt T) :
    Tendsto (fun beta => row.term (fun t => hazAt t gamma (T - gamma) beta) (offsetCum gamma (T - gamma) beta)) atTop atTop := by
  have ha : 0 < T - gamma := by linarith
  have hk := hg.known
  have hx2 := hx
  have hgx := hg.2.2
  simp only [e] at hgx
  have hwx : 0 < x - gamma := by linarith
  simp only [WindowRow.ExplainedAt, e] at hx2
  have climb : ∀ c k : ℝ, 0 < c → Tendsto (fun beta : ℝ => log (beta / c) - k) atTop atTop := fun c k hc =>
    tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.comp (tendsto_id.atTop_div_const hc))
  rcases hx2 with rfl | ⟨hrT, hxr⟩
  · refine tendsto_atTop_mono' _ ?_ (climb (T - gamma) 1 ha)
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with beta hb
    have W := weibull_rises (gamma := gamma) ha hb
    obtain ⟨-, k2, k3⟩ := W.exact_order hr e hk
    have k4 := logWithin_le_zero ((WithTop.coe_lt_coe.mpr k2).trans_le k3)
    have k0 := W.start_nonneg row.l
    have k5 : hazAt T gamma (T - gamma) beta = log (beta / (T - gamma)) := by rw [hazAt, div_self ha.ne', one_rpow, mul_one]
    simp only [WindowRow.term, e, exactTerm, k5, cum_at_place hT]
    linarith
  · generalize hrr : row.r = r at *
    obtain rfl : (x : WithTop ℝ) = r := hxr
    have hxT : x < T := WithTop.coe_lt_coe.mp hrT
    refine tendsto_atTop_mono' _ ?_ (climb (x - gamma) 1 hwx)
    filter_upwards [eventually_gt_atTop (0 : ℝ), (cum_before_place hT hxT).eventually (eventually_le_nhds (zero_lt_one))] with beta hb hle
    have W := weibull_rises (gamma := gamma) ha hb
    obtain ⟨-, k2, -⟩ := W.exact_order hr e hk
    have k0 := W.start_nonneg row.l
    have kR : 0 < offsetCum gamma (T - gamma) beta x := W.pos hgx
    have hq : 0 < (x - gamma) / (T - gamma) := by positivity
    have k5 : hazAt x gamma (T - gamma) beta = log (beta / (x - gamma)) + log (offsetCum gamma (T - gamma) beta x) := by
      rw [hazAt, offsetCum, max_eq_left hwx.le, ← log_mul (by positivity) (by positivity), rpow_sub_one hq.ne']
      congr 1; field_simp
    simp only [WindowRow.term, e, exactTerm, hrr, WithTop.map_coe, logWithin_coe, k5]
    set L := atStart (offsetCum gamma (T - gamma) beta) row.l
    set R := offsetCum gamma (T - gamma) beta x
    have b2 := (one_sub_exp_bounds (R - L)).2
    have b4 : 0 < 1 - exp (-(R - L)) := by
      have : exp (-(R - L)) < 1 := by rw [exp_lt_one_iff]; linarith
      linarith
    have c2 : log (1 - exp (-(R - L))) ≤ log R := log_le_log b4 (by linarith)
    linarith

end Limits

/-! ## Theorem 11c (a) and (b) -/

variable {ι : Type*} [Fintype ι] {rows : ι → WindowRow}

/-- If all parts stay above a number in the end and one grows without limit, so does the sum. -/
lemma sum_climbs {X : Type*} {F : Filter X} {f : ι → X → ℝ} (low : ∀ i, ∃ C, ∀ᶠ x in F, C ≤ f i x) {i0 : ι} (h : Tendsto (f i0) F atTop) : Tendsto (fun x => ∑ i, f i x) F atTop := by
  classical
  choose C hC using low
  have e : (fun x => ∑ i, f i x) = fun x => f i0 x + ∑ i ∈ Finset.univ.erase i0, f i x := funext fun x => (Finset.add_sum_erase _ (fun i => f i x) (Finset.mem_univ i0)).symm
  rw [e]
  refine tendsto_atTop_add_right_of_le' _ (∑ i ∈ Finset.univ.erase i0, C i) h ?_
  filter_upwards [eventually_all.mpr hC] with x hx
  exact Finset.sum_le_sum fun i _ => hx i

/-- **Theorem 11c (a)**, with the laws that do it: with any offset before all the ages and before `T`, the scale that puts `H(T) = 1`, and a shape that grows. -/
theorem explained_climbs (hr : ∀ i, (rows i).Legal) {T : ℝ} (hx : ∀ i, (rows i).ExplainedAt T) (he : ∃ i x, (rows i).seen = .exact x) {gamma : ℝ} (hT : gamma < T)
    (hg : ∀ i, (rows i).AgesAfter gamma) : Tendsto (fun beta => weibullWindow rows gamma (T - gamma) beta) atTop atTop := by
  obtain ⟨i0, x0, e0⟩ := he
  unfold weibullWindow windowLogLik
  refine sum_climbs (fun i => ?_) ((exact_climbs hT (hr i0) e0 (hg i0) (hx i0)).const_mul_atTop (hr i0).1)
  cases e : (rows i).seen with
  | exact x => exact ⟨0, ((exact_climbs hT (hr i) e (hg i) (hx i)).const_mul_atTop (hr i).1).eventually_ge_atTop 0⟩
  | range p q =>
    obtain ⟨y, hy, -⟩ := range_settles hT (hr i) e (hg i) (hx i) fun beta t => hazAt t gamma (T - gamma) beta
    exact ⟨(rows i).n * y - 1, (hy.const_mul (rows i).n).eventually (eventually_ge_nhds (by linarith))⟩

/-- **Theorem 11c (a).** If one age explains every row and some row is exact, the likelihood over the Weibulls with an offset and a shape of 1 or more has no upper limit. -/
theorem explained_no_limit (hr : ∀ i, (rows i).Legal) {T : ℝ} (hx : ∀ i, (rows i).ExplainedAt T) (he : ∃ i x, (rows i).seen = .exact x) : ¬ BddAbove (heights rows) := by
  rintro ⟨M, hM⟩
  obtain ⟨gamma, hT, hg⟩ := exists_early rows T
  obtain ⟨beta, h1, h2⟩ := (((explained_climbs hr hx he hT hg).eventually_gt_atTop M).and (eventually_ge_atTop 1)).exists
  exact absurd (hM ⟨gamma, T - gamma, beta, fun i => (hg i).known, by linarith, h2, rfl⟩) (not_le.mpr h1)

omit [Fintype ι] in
lemma no_exact_le_zero (hr : ∀ i, (rows i).Legal) (hn : ∀ i x, (rows i).seen ≠ .exact x) {gamma alpha beta : ℝ} (hg : Before rows gamma) (ha : 0 < alpha) (hb : 0 < beta) :
    ∀ i, (rows i).n * (rows i).term (fun t => hazAt t gamma alpha beta) (offsetCum gamma alpha beta) ≤ 0 := fun i => by
  cases e : (rows i).seen with
  | exact x => exact absurd e (hn i x)
  | range p q => exact mul_nonpos_of_nonneg_of_nonpos (hr i).1.le (range_le_zero (weibull_rises ha hb) (hr i) e (hg i) _)

/-- **Theorem 11c (b).** If an age that is none of the `l, p, q, r` explains every row and no row is exact, the upper limit of the log-likelihood over them is `0`. -/
theorem explained_limit_zero (hr : ∀ i, (rows i).Legal) {T : ℝ} (hx : ∀ i, (rows i).ExplainedAt T) (hT0 : ∀ i, (rows i).NotAnAge T) (hn : ∀ i x, (rows i).seen ≠ .exact x) :
    IsLUB (heights rows) 0 := by
  constructor
  · rintro y ⟨gamma, alpha, beta, hg, ha, hb, rfl⟩
    exact Finset.sum_nonpos fun i _ => no_exact_le_zero hr hn hg ha (by linarith) i
  · intro M hM
    obtain ⟨gamma, hT, hg⟩ := exists_early rows T
    have lim : Tendsto (fun beta => weibullWindow rows gamma (T - gamma) beta) atTop (𝓝 0) := by
      have : Tendsto (fun beta => ∑ i, (rows i).n * (rows i).term (fun t => hazAt t gamma (T - gamma) beta) (offsetCum gamma (T - gamma) beta)) atTop (𝓝 (∑ _i : ι, (0:ℝ))) := by
        refine tendsto_finsetSum _ fun i _ => ?_
        cases e : (rows i).seen with
        | exact x => exact absurd e (hn i x)
        | range p q =>
          obtain ⟨y, hy, hy0⟩ := range_settles hT (hr i) e (hg i) (hx i) fun beta t => hazAt t gamma (T - gamma) beta
          rw [hy0 (hT0 i)] at hy
          simpa using hy.const_mul (rows i).n
      simpa [weibullWindow, windowLogLik] using this
    refine le_of_tendsto lim ?_
    filter_upwards [eventually_ge_atTop (1 : ℝ)] with beta hb
    exact hM ⟨gamma, T - gamma, beta, fun i => (hg i).known, by linarith, hb, rfl⟩

/-- **Theorem 11c (b)**, which laws reach `0`: on ranges that say something, those that have `q = r` on every row and an offset at `p` or after it, for every `p`. -/
theorem top_reached_by (hr : ∀ i, (rows i).Legal) (hs : ∀ i, (rows i).Says) (hn : ∀ i x, (rows i).seen ≠ .exact x) {gamma alpha beta : ℝ} (hg : Before rows gamma) (ha : 0 < alpha)
    (hb : 0 < beta) : weibullWindow rows gamma alpha beta = 0 ↔ ∀ i p q, (rows i).seen = .range p q → q = (rows i).r ∧ p ≤ (gamma : WithBot ℝ) := by
  have W := weibull_rises (gamma := gamma) ha hb
  have one : ∀ i, (rows i).n * (rows i).term (fun t => hazAt t gamma alpha beta) (offsetCum gamma alpha beta) = 0 ↔
      ∀ p q, (rows i).seen = .range p q → q = (rows i).r ∧ p ≤ (gamma : WithBot ℝ) := fun i => by
    cases e : (rows i).seen with
    | exact x => exact absurd e (hn i x)
    | range p q =>
      obtain ⟨c1, c2, c3⟩ := range_is_chance W (hr i) e (hg i) fun t => hazAt t gamma alpha beta
      obtain ⟨o1, o2, o3⟩ := W.range_order (hr i) e (hg i)
      have hl := (hr i).2
      have hsay := hs i
      have hk := hg i
      simp only [e] at hl
      simp only [WindowRow.Says, e] at hsay
      simp only [WindowRow.known, e] at hk
      have f1 := fade_lt (((WithTop.coe_le_coe.mpr o1).trans_lt o2).trans_le o3)
      have f2 := fade_le o3
      have f3 : exp (-atStart (offsetCum gamma alpha beta) p) ≤ exp (-atStart (offsetCum gamma alpha beta) (rows i).l) := exp_le_exp.mpr (by linarith)
      rw [mul_eq_zero, or_iff_right (hr i).1.ne', c3, log_eq_zero]
      constructor
      · intro h p' q' e'
        obtain ⟨rfl, rfl⟩ : p = p' ∧ q = q' := by simpa using e'
        have h1 := h.resolve_left c1.ne' |>.resolve_right (by linarith)
        rw [div_eq_one_iff_eq (by linarith)] at h1
        have g1 : fade (q.map (offsetCum gamma alpha beta)) = fade ((rows i).r.map (offsetCum gamma alpha beta)) := by linarith
        have g2 : atStart (offsetCum gamma alpha beta) p = atStart (offsetCum gamma alpha beta) (rows i).l := by
          have : exp (-atStart (offsetCum gamma alpha beta) p) = exp (-atStart (offsetCum gamma alpha beta) (rows i).l) := by linarith
          linarith [exp_injective this]
        have hqr : q = (rows i).r := by
          by_contra hne
          have hlt : q < (rows i).r := lt_of_le_of_ne hl.2.2 hne
          generalize (rows i).r = r at *
          induction q with
          | top => simp at hlt
          | coe q =>
            induction r with
            | top => simp only [WithTop.map_coe, fade_coe, WithTop.map_top, fade_top] at g1; exact (exp_pos _).ne' g1
            | coe r =>
              simp only [WithTop.map_coe, fade_coe] at g1
              have := W.strict q r (WithTop.coe_lt_coe.mp hlt) ((WithTop.coe_lt_coe.mp hk).trans (WithTop.coe_lt_coe.mp hlt))
              linarith [exp_injective g1]
        refine ⟨hqr, ?_⟩
        have hlp : (rows i).l < p := lt_of_le_of_ne hl.1 fun hh => hsay ⟨hh.symm, hqr⟩
        induction p with
        | bot => exact bot_le
        | coe p =>
          by_contra hlt
          have hlt : gamma < p := by
            rw [not_le] at hlt
            exact WithBot.coe_lt_coe.mp hlt
          have := W.start_lt hlp hlt
          rw [atStart_coe] at g2
          linarith
      · intro h
        obtain ⟨rfl, hp⟩ := h p q rfl
        refine Or.inr (Or.inl ?_)
        rw [div_eq_one_iff_eq (by linarith)]
        have : atStart (offsetCum gamma alpha beta) p = 0 := by
          induction p with
          | bot => rfl
          | coe p => exact offsetCum_before hb (WithBot.coe_le_coe.mp hp)
        have h0 := W.start_nonneg (rows i).l
        rw [show atStart (offsetCum gamma alpha beta) (rows i).l = atStart (offsetCum gamma alpha beta) p by linarith]
  have hsum := Finset.sum_eq_zero_iff_of_nonpos (s := Finset.univ) fun i _ => no_exact_le_zero hr hn hg ha hb i
  unfold weibullWindow windowLogLik
  rw [hsum]
  exact ⟨fun h i => (one i).mp (h i (Finset.mem_univ i)), fun h i _ => (one i).mpr (h i)⟩

/-- **Theorem 11c (b)**, when `0` is reached: where `q = r` on every row and every `p`, so the greatest, is before the first known age `e0`. -/
theorem top_reached_iff (hr : ∀ i, (rows i).Legal) (hs : ∀ i, (rows i).Says) (hn : ∀ i x, (rows i).seen ≠ .exact x) {e0 : ℝ} (h0 : FirstKnown rows e0) :
    0 ∈ heights rows ↔ ∀ i p q, (rows i).seen = .range p q → q = (rows i).r ∧ p < (e0 : WithBot ℝ) := by
  constructor
  · rintro ⟨gamma, alpha, beta, hg, ha, hb, h⟩ i p q e
    obtain ⟨h1, h2⟩ := (top_reached_by hr hs hn hg ha (by linarith)).mp h.symm i p q e
    exact ⟨h1, h2.trans_lt (WithBot.coe_lt_coe.mpr ((before_iff h0 gamma).mp hg))⟩
  · intro h
    have ex : ∀ i, ∃ c < e0, ∀ gamma : ℝ, c ≤ gamma → ∀ p q, (rows i).seen = .range p q → p ≤ (gamma : WithBot ℝ) := fun i => by
      cases e : (rows i).seen with
      | exact x => exact absurd e (hn i x)
      | range p q =>
        have hp := (h i p q e).2
        induction p with
        | bot =>
          refine ⟨e0 - 1, by linarith, fun gamma _ p' q' e' => ?_⟩
          obtain ⟨rfl, -⟩ : (⊥ : WithBot ℝ) = p' ∧ q = q' := by simpa using e'
          exact bot_le
        | coe p =>
          refine ⟨p, WithBot.coe_lt_coe.mp hp, fun gamma hc p' q' e' => ?_⟩
          obtain ⟨rfl, -⟩ : (p : WithBot ℝ) = p' ∧ q = q' := by simpa using e'
          exact WithBot.coe_le_coe.mpr hc
    choose c hc1 hc2 using ex
    obtain ⟨gamma, hg1, hg2⟩ : ∃ gamma < e0, ∀ i, c i ≤ gamma := by
      obtain ⟨i0, -⟩ := h0.2
      have hne : (Finset.univ : Finset ι).Nonempty := ⟨i0, Finset.mem_univ i0⟩
      exact ⟨Finset.univ.sup' hne c, (Finset.sup'_lt_iff hne).mpr fun i _ => hc1 i, fun i => Finset.le_sup' c (Finset.mem_univ i)⟩
    have hB := (before_iff h0 gamma).mpr hg1
    exact ⟨gamma, 1, 1, hB, one_pos, le_rfl, ((top_reached_by hr hs hn hB one_pos one_pos).mpr fun i p q e => ⟨(h i p q e).1, hc2 i gamma (hg2 i) p q e⟩).symm⟩

/-- **Theorem 11c (b), for every shape**, also one below 1: on ranges no Weibull with an offset before the first known age is above `0`, and those that reach it are the same as with a shape of 1 or more. -/
theorem explained_any_shape (hr : ∀ i, (rows i).Legal) (hs : ∀ i, (rows i).Says) (hn : ∀ i x, (rows i).seen ≠ .exact x) {gamma alpha beta : ℝ} (hg : Before rows gamma) (ha : 0 < alpha) (hb : 0 < beta) :
    weibullWindow rows gamma alpha beta ≤ 0 ∧ (weibullWindow rows gamma alpha beta = 0 ↔ ∀ i p q, (rows i).seen = .range p q → q = (rows i).r ∧ p ≤ (gamma : WithBot ℝ)) :=
  ⟨Finset.sum_nonpos fun i _ => no_exact_le_zero hr hn hg ha hb i, top_reached_by hr hs hn hg ha hb⟩

/-- So where `0` is not reached with a shape of 1 or more, as some range ends before its window does or begins at the first known age or after it, it is not with any shape. -/
theorem top_not_reached_any_shape (hr : ∀ i, (rows i).Legal) (hs : ∀ i, (rows i).Says) (hn : ∀ i x, (rows i).seen ≠ .exact x) {e0 : ℝ} (h0 : FirstKnown rows e0) (hnot : 0 ∉ heights rows)
    {gamma alpha beta : ℝ} (hg : Before rows gamma) (ha : 0 < alpha) (hb : 0 < beta) : weibullWindow rows gamma alpha beta < 0 := by
  obtain ⟨h1, h2⟩ := explained_any_shape hr hs hn hg ha hb
  refine lt_of_le_of_ne h1 fun h => hnot ((top_reached_iff hr hs hn h0).mpr fun i p q e => ?_)
  obtain ⟨k1, k2⟩ := h2.mp h i p q e
  exact ⟨k1, k2.trans_lt (WithBot.coe_lt_coe.mpr ((before_iff h0 gamma).mp hg))⟩

/-! ## Theorem 11c (c) -/

open Classical in
/-- The weight of an exact row with `x = r = e0`, and `0` for any other. Their sum is `n_e`. -/
noncomputable def WindowRow.exactAtEnd (row : WindowRow) (e0 : ℝ) : ℝ :=
  match row.seen with
  | .exact x => if x = e0 ∧ row.r = (e0 : WithTop ℝ) then row.n else 0
  | .range _ _ => 0

open Classical in
/-- The weight of a range with `q = e0 < r`, and `0` for any other. Their sum is `n_h`. -/
noncomputable def WindowRow.foundAtFirst (row : WindowRow) (e0 : ℝ) : ℝ :=
  match row.seen with
  | .exact _ => 0
  | .range _ q => if q = (e0 : WithTop ℝ) ∧ (e0 : WithTop ℝ) < row.r then row.n else 0

section Ends

variable {e0 : ℝ}

/-- The Exponential of the rate 1 from `e0 - v` on, `H(t) = (t - gamma)_+`. -/
lemma unit_cum (gamma t : ℝ) : offsetCum gamma 1 1 t = max (t - gamma) 0 := by rw [offsetCum, div_one, rpow_one]

lemma unit_haz (gamma t : ℝ) : hazAt t gamma 1 1 = 0 := by simp [hazAt]

/-- An age before `e0` has `H = 0` in the end. -/
lemma unit_start {p : WithBot ℝ} (hp : p < (e0 : WithBot ℝ)) : ∀ᶠ v : ℝ in 𝓝[>] 0, atStart (offsetCum (e0 - v) 1 1) p = 0 := by
  induction p with
  | bot => simp
  | coe p =>
    have hp : 0 < e0 - p := by linarith [WithBot.coe_lt_coe.mp hp]
    filter_upwards [Ioo_mem_nhdsGT hp] with v hv
    rw [atStart_coe, unit_cum, max_eq_right (by linarith [hv.2])]

/-- What a row adds as the offset comes to the first known age: `log (1 / v)` for an exact row at the end of its window there, `-log (1 / v)` for a range that ends there before its
window does, and a bounded number for any other, each up to a number. -/
lemma row_at_end {row : WindowRow} (hr : row.Legal) (h0 : (e0 : WithTop ℝ) ≤ row.known) :
    ∃ C, ∀ᶠ v : ℝ in 𝓝[>] 0, (row.exactAtEnd e0 - row.foundAtFirst e0) * log (1 / v) - C ≤ row.n * row.term (fun t => hazAt t (e0 - v) 1 1) (offsetCum (e0 - v) 1 1) := by
  have small : ∀ᶠ v : ℝ in 𝓝[>] 0, v ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT one_pos
  have hn := hr.1
  -- it is enough to bound the term
  have up : ∀ w C : ℝ, row.exactAtEnd e0 - row.foundAtFirst e0 = row.n * w →
      (∀ᶠ v : ℝ in 𝓝[>] 0, w * log (1 / v) - C ≤ row.term (fun t => hazAt t (e0 - v) 1 1) (offsetCum (e0 - v) 1 1)) →
      ∃ C, ∀ᶠ v : ℝ in 𝓝[>] 0, (row.exactAtEnd e0 - row.foundAtFirst e0) * log (1 / v) - C ≤ row.n * row.term (fun t => hazAt t (e0 - v) 1 1) (offsetCum (e0 - v) 1 1) := by
    intro w C hw h
    refine ⟨row.n * C, ?_⟩
    filter_upwards [h] with v hv
    rw [hw]
    nlinarith [mul_le_mul_of_nonneg_left hv hn.le]
  have hl := hr.2
  have h0' := h0
  cases e : row.seen with
  | exact x =>
    simp only [e] at hl
    simp only [WindowRow.known, e] at h0'
    have hx : e0 ≤ x := WithTop.coe_le_coe.mp h0'
    by_cases hend : x = e0 ∧ row.r = (e0 : WithTop ℝ)
    · obtain ⟨rfl, hre⟩ := hend
      refine up 1 1 (by simp [WindowRow.exactAtEnd, WindowRow.foundAtFirst, e, hre]) ?_
      filter_upwards [small, unit_start hl.1] with v hv hs
      have hv0 : 0 < v := hv.1
      have hX : offsetCum (x - v) 1 1 x = v := by rw [unit_cum, show x - (x - v) = v by ring, max_eq_left hv0.le]
      simp only [WindowRow.term, e, exactTerm, hs, hre, WithTop.map_coe, hX, unit_haz, logWithin_coe, sub_zero]
      have b := (one_sub_exp_bounds v).2
      have b4 : 0 < 1 - exp (-v) := by
        have : exp (-v) < 1 := by rw [exp_lt_one_iff]; linarith
        linarith
      have := log_le_log b4 b
      rw [one_div, log_inv]
      linarith [hv.2]
    · refine up 0 (x - e0 + 1) ?_ ?_
      · have : ¬ (x = e0 ∧ row.r = (e0 : WithTop ℝ)) := hend
        simp [WindowRow.exactAtEnd, WindowRow.foundAtFirst, e, this]
      filter_upwards [small] with v hv
      have hk : ((e0 - v : ℝ) : WithTop ℝ) < row.known := (WithTop.coe_lt_coe.mpr (by linarith [hv.1])).trans_le h0
      have W := weibull_rises (gamma := e0 - v) (alpha := 1) (beta := 1) one_pos one_pos
      obtain ⟨-, k2, k3⟩ := W.exact_order hr e hk
      have k4 := logWithin_le_zero ((WithTop.coe_lt_coe.mpr k2).trans_le k3)
      have k0 := W.start_nonneg row.l
      have hX : offsetCum (e0 - v) 1 1 x = x - (e0 - v) := by rw [unit_cum, max_eq_left (by linarith [hv.1])]
      simp only [WindowRow.term, e, exactTerm, unit_haz]
      linarith [hv.2]
  | range p q =>
    simp only [e] at hl
    simp only [WindowRow.known, e] at h0'
    have h0q : (e0 : WithTop ℝ) ≤ q := h0'
    rcases h0q.lt_or_eq with hq | hq
    · -- a range that ends later
      have hnot : ¬ (q = (e0 : WithTop ℝ) ∧ (e0 : WithTop ℝ) < row.r) := fun h => hq.ne' h.1
      obtain ⟨K, hK⟩ : ∃ K, ∀ v ∈ Ioo (0:ℝ) 1, K ≤ logWithin (atStart (offsetCum (e0 - v) 1 1) p) (q.map (offsetCum (e0 - v) 1 1)) := by
        induction q with
        | top => exact ⟨0, fun v _ => by simp⟩
        | coe q =>
          have hq' : e0 < q := WithTop.coe_lt_coe.mp hq
          have key : ∃ g > 0, ∀ v ∈ Ioo (0:ℝ) 1, g ≤ offsetCum (e0 - v) 1 1 q - atStart (offsetCum (e0 - v) 1 1) p := by
            induction p with
            | bot =>
              refine ⟨q - e0, by linarith, fun v hv => ?_⟩
              rw [atStart_bot, unit_cum, max_eq_left (by linarith [hv.1])]
              linarith [hv.1]
            | coe p =>
              have hpq := hl.2.1 p q rfl rfl
              refine ⟨q - max p e0, by linarith [max_lt hpq hq'], fun v hv => ?_⟩
              rw [atStart_coe, unit_cum, unit_cum, max_eq_left (a := q - (e0 - v)) (by linarith [hv.1])]
              rcases max_cases (p - (e0 - v)) 0 with ⟨h1, -⟩ | ⟨h1, -⟩ <;> rw [h1] <;> linarith [hv.1, le_max_left p e0, le_max_right p e0]
          obtain ⟨g, hg0, hg⟩ := key
          refine ⟨log (1 - exp (-g)), fun v hv => ?_⟩
          have b4 : 0 < 1 - exp (-g) := by
            have : exp (-g) < 1 := by rw [exp_lt_one_iff]; linarith
            linarith
          rw [WithTop.map_coe, logWithin_coe]
          refine log_le_log b4 ?_
          have := exp_le_exp.mpr (neg_le_neg (hg v hv))
          linarith
      obtain ⟨B, hB⟩ : ∃ B, ∀ v ∈ Ioo (0:ℝ) 1, atStart (offsetCum (e0 - v) 1 1) p ≤ B := by
        induction p with
        | bot => exact ⟨0, fun v _ => by simp⟩
        | coe p =>
          refine ⟨max (p - e0 + 1) 0, fun v hv => ?_⟩
          rw [atStart_coe, unit_cum]
          exact max_le_max (by linarith [hv.2]) le_rfl
      refine up 0 (B - K) ?_ ?_
      · simp [WindowRow.exactAtEnd, WindowRow.foundAtFirst, e, hnot]
      filter_upwards [small] with v hv
      have hk : ((e0 - v : ℝ) : WithTop ℝ) < row.known := (WithTop.coe_lt_coe.mpr (by linarith [hv.1])).trans_le h0
      have W := weibull_rises (gamma := e0 - v) (alpha := 1) (beta := 1) one_pos one_pos
      obtain ⟨k1, k2, k3⟩ := W.range_order hr e hk
      have k4 := logWithin_le_zero (((WithTop.coe_le_coe.mpr k1).trans_lt k2).trans_le k3)
      have k0 := W.start_nonneg row.l
      simp only [WindowRow.term, e, rangeTerm]
      linarith [hK v hv, hB v hv]
    · -- a range that ends at the first known age
      subst hq
      have hp : p < (e0 : WithBot ℝ) := by
        induction p with
        | bot => exact WithBot.bot_lt_coe _
        | coe p => exact WithBot.coe_lt_coe.mpr (hl.2.1 p e0 rfl rfl)
      have hlp := hl.1.trans_lt hp
      have hQ : ∀ v : ℝ, 0 < v → offsetCum (e0 - v) 1 1 e0 = v := fun v hv => by rw [unit_cum, show e0 - (e0 - v) = v by ring, max_eq_left hv.le]
      rcases hl.2.2.lt_or_eq with hlt | heq
      · refine up (-1) 1 (by simp [WindowRow.exactAtEnd, WindowRow.foundAtFirst, e, hlt]) ?_
        filter_upwards [small, unit_start hp, unit_start hlp] with v hv s1 s2
        have hk : ((e0 - v : ℝ) : WithTop ℝ) < row.known := (WithTop.coe_lt_coe.mpr (by linarith [hv.1])).trans_le h0
        have W := weibull_rises (gamma := e0 - v) (alpha := 1) (beta := 1) one_pos one_pos
        obtain ⟨k1, k2, k3⟩ := W.range_order hr e hk
        have k4 := logWithin_le_zero (((WithTop.coe_le_coe.mpr k1).trans_lt k2).trans_le k3)
        rw [s2] at k4
        simp only [WindowRow.term, e, rangeTerm, s1, s2, WithTop.map_coe, hQ v hv.1, logWithin_coe, sub_zero]
        have b := (one_sub_exp_bounds v).1
        have := log_le_log (mul_pos hv.1 (exp_pos _)) b
        rw [log_mul hv.1.ne' (exp_ne_zero _), log_exp] at this
        rw [one_div, log_inv]
        linarith [hv.2]
      · refine up 0 0 ?_ ?_
        · have : ¬ ((e0 : WithTop ℝ) < row.r) := by rw [← heq]; exact lt_irrefl _
          simp [WindowRow.exactAtEnd, WindowRow.foundAtFirst, e, this]
        filter_upwards [unit_start hp, unit_start hlp] with v s1 s2
        simp only [WindowRow.term, e, rangeTerm, s1, s2, ← heq]
        linarith

/-- **Theorem 11c (c)**, with the laws that do it: the Exponentials of the rate 1 whose offset comes to the first known age. -/
theorem ends_climb (hr : ∀ i, (rows i).Legal) (h0 : FirstKnown rows e0) (hc : ∑ i, (rows i).foundAtFirst e0 < ∑ i, (rows i).exactAtEnd e0) :
    Tendsto (fun v => weibullWindow rows (e0 - v) 1 1) (𝓝[>] 0) atTop := by
  choose C hC using fun i => row_at_end (hr i) (h0.1 i)
  have h1 : Tendsto (fun v : ℝ => (∑ i, (rows i).exactAtEnd e0 - ∑ i, (rows i).foundAtFirst e0) * log (1 / v) - ∑ i, C i) (𝓝[>] 0) atTop := by
    refine tendsto_atTop_add_const_right _ _ (Tendsto.const_mul_atTop (by linarith) ?_)
    simp only [one_div]
    exact tendsto_log_atTop.comp tendsto_inv_nhdsGT_zero
  refine tendsto_atTop_mono' _ ?_ h1
  filter_upwards [eventually_all.mpr hC] with v hv
  rw [← Finset.sum_sub_distrib, Finset.sum_mul, ← Finset.sum_sub_distrib]
  exact Finset.sum_le_sum fun i _ => hv i

/-- **Theorem 11c (c).** If `n_e > n_h`, the likelihood over them has no upper limit. -/
theorem ends_no_limit (hr : ∀ i, (rows i).Legal) (h0 : FirstKnown rows e0) (hc : ∑ i, (rows i).foundAtFirst e0 < ∑ i, (rows i).exactAtEnd e0) : ¬ BddAbove (heights rows) := by
  rintro ⟨M, hM⟩
  obtain ⟨v, h1, h2⟩ := (((ends_climb hr h0 hc).eventually_gt_atTop M).and self_mem_nhdsWithin).exists
  have h2 : 0 < v := h2
  exact absurd (hM ⟨e0 - v, 1, 1, (before_iff h0 _).mpr (by linarith), one_pos, le_rfl, rfl⟩) (not_le.mpr h1)

end Ends

end Surpyval.OffsetWindow
