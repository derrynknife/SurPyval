import SurpyvalProofs.LateShare
import SurpyvalProofs.LateEntry

/-!
# A Weibull with a limited share, with all running units at one age

Theorem 9 (a) of `docs/proofs/weibull_direct_late.rst`. The share is 1 at a peak only if the Weibull is the plain fit, the best with the share 1. That one is a peak if its chance `F(T)` to have failed by `T` is below `r / N`, and is none if it is above.
(Where the two are equal it need not be one: the page has an example.)
-/

open Real Set Filter Topology

namespace Surpyval.LateShareWeibull

open LateZeros LateShare

/-- The Weibull as a law. -/
noncomputable def weibull (alpha beta : ℝ) (ha : 0 < alpha) (hb : 0 < beta) : Law where
  S x := surv alpha beta x
  f x := if 0 ≤ x then dens alpha beta x else 0
  S_nonneg x := (exp_pos _).le
  f_nonneg x := by
    split_ifs with h
    · unfold dens; have := rpow_nonneg (div_nonneg h ha.le) (beta - 1); positivity
    · exact le_rfl
  start := by unfold surv; rw [zero_div, zero_rpow hb.ne', neg_zero, exp_zero]

/-- The likelihood of a Weibull and a share. -/
noncomputable def likelihood (alpha beta p : ℝ) (D : Failures) (T m : ℝ) : ℝ :=
  (D.map fun d => (p * dens alpha beta d.1) ^ d.2).prod * (1 - p * (1 - surv alpha beta T)) ^ m

/-- The data for the plain fit. -/
def plainRows (D : Failures) (T m : ℝ) : List Row := D.map (fun d => ⟨.failedAt d.1, 0, ⊤, d.2⟩) ++ [⟨.running T, 0, ⊤, m⟩]

/-- A top of the likelihood of the Weibull and its share, which is at most 1. -/
def IsShareTop (alpha beta p : ℝ) (D : Failures) (T m : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ 0 < p ∧ p ≤ 1 ∧ ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (alpha, beta, p), q.2.2 ≤ 1 → likelihood q.1 q.2.1 q.2.2 D T m ≤ likelihood alpha beta p D T m

variable {D : Failures} {T m : ℝ} (hx : ∀ d ∈ D, 0 < d.1 ∧ d.1 ≤ T) (hw : ∀ d ∈ D, 0 < d.2) (hm : 0 < m) (hT : 0 < T)

include hx in
lemma likelihood_eq {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (p : ℝ) : likelihood a b p D T m = shareChance (weibull a b ha hb) p D T m := by
  unfold likelihood shareChance LateShare.Law.by weibull
  congr 2
  refine List.map_congr_left fun d hd => ?_
  simp only [(hx d hd).1.le, ite_true]

lemma dens_pos {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (h : 0 < x) : 0 < dens a b x := by
  unfold dens; have := rpow_pos_of_pos (div_pos h ha) (b - 1); have := exp_pos (-(x / a) ^ b); positivity

include hx in
/-- With the share 1 it is that of the plain Weibull. -/
theorem plain_likelihood {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : likelihood a b 1 D T m = exp (logLik (plainRows D T m) a b) := by
  have s0 : between a b 0 ⊤ = 1 := by unfold between surv; simp [zero_rpow hb.ne']
  have key : (D.map fun d => (1 * dens a b d.1) ^ d.2).prod = exp ((D.map fun d => d.2 * log (dens a b d.1)).sum) := by
    induction D with
    | nil => simp
    | cons d D ih =>
      rw [List.map_cons, List.prod_cons, ih fun d hd => hx d (List.mem_cons_of_mem _ hd), List.map_cons, List.sum_cons, exp_add, one_mul, rpow_def_of_pos (dens_pos ha hb (hx d List.mem_cons_self).1), mul_comm (log _)]
  unfold likelihood
  rw [key, one_mul, sub_sub_cancel]
  unfold logLik plainRows
  rw [List.map_append, List.sum_append, exp_add, List.map_map]
  congr 1
  · congr 2
    refine List.map_congr_left fun d _ => ?_
    simp only [Function.comp, Row.logLik, Row.seenChance, Row.windowChance]
    rw [s0, log_one, sub_zero]
  · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, Row.logLik, Row.seenChance, Row.windowChance]
    rw [s0, log_one, sub_zero, rpow_def_of_pos (show 0 < surv a b T from exp_pos _), mul_comm]
    rfl

lemma chance_pos {a b : ℝ} (ha : 0 < a) (hT : 0 < T) : 0 < 1 - surv a b T := by
  have := exp_lt_exp.mpr (show -(T / a) ^ b < 0 from neg_neg_of_pos (rpow_pos_of_pos (div_pos hT ha) b))
  rw [exp_zero] at this
  unfold surv; linarith

lemma chance_continuous {a b : ℝ} (ha : 0 < a) (hT : 0 < T) : ContinuousAt (fun q : ℝ × ℝ × ℝ => 1 - surv q.1 q.2.1 T) (a, b, 1) := by
  unfold surv
  have c1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => T / q.1) (a, b, 1) := continuousAt_const.div continuousAt_fst ha.ne'
  have c2 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) (a, b, 1) := continuousAt_fst.comp continuousAt_snd
  exact continuousAt_const.sub ((c1.rpow c2 (Or.inl (div_pos hT ha).ne')).neg.rexp)

lemma counts_mirror (r m q : ℝ) : counts r m q = counts m r (1 - q) := by unfold counts; rw [sub_sub_cancel, mul_comm]

include hx hw hm hT

omit hw hm in
lemma failed_pos {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : 0 < failedChance (weibull a b ha hb) D T := by
  refine List.prod_pos fun c hc => ?_
  obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hc
  refine rpow_pos_of_pos (div_pos ?_ (chance_pos ha hT)) _
  simp only [weibull, (hx d hd).1.le, ite_true]
  exact dens_pos ha hb (hx d hd).1

lemma plain_legal : (∀ row ∈ plainRows D T m, row.Legal) ∧ ∀ row ∈ plainRows D T m, row.Followed := by
  constructor <;> intro row hr <;> rcases List.mem_append.mp hr with hr | hr
  · obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hr
    exact ⟨hw d hd, le_rfl, (hx d hd).1, le_top⟩
  · rw [List.mem_singleton.mp hr]
    exact ⟨hm, le_rfl, hT.le, WithTop.coe_lt_top _⟩
  · obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hr
    exact ⟨rfl, _, Or.inl rfl⟩
  · rw [List.mem_singleton.mp hr]; exact ⟨rfl, _, Or.inr rfl⟩

/-- **Theorem 9, the plain fit's chance to have failed by** `T`: `1 - exp (-c)` with `c = r / (sum of (x / T) ^ b over the failures + m)`. -/
theorem plain_chance {a b : ℝ} (best : IsBest (plainRows D T m) a b) (some : D ≠ []) :
    1 - surv a b T = 1 - exp (-(number D / ((D.map fun d => d.2 * (d.1 / T) ^ b).sum + m))) := by
  obtain ⟨legal, followed⟩ := plain_legal hx hw hm hT
  obtain ⟨d0, hd0⟩ := List.exists_mem_of_ne_nil D some
  have dead : ∃ row ∈ plainRows D T m, ∃ x, row.seen = .failedAt x := ⟨_, List.mem_append_left _ (List.mem_map_of_mem hd0), d0.1, rfl⟩
  have ha := best.1
  have hb := best.2.1
  have hD := failedWeight_pos legal followed dead
  have hS := total_pos legal followed dead hb
  have q0 : 0 < failedWeight (plainRows D T m) / total (plainRows D T m) b := div_pos hD hS
  set s := scaleOf (b, log (failedWeight (plainRows D T m) / total (plainRows D T m) b)) with hs
  have s0 : 0 < s := scaleOf_pos hb
  -- the best scale is that one
  have e : a = s := by
    by_contra hne
    have k := top_is_best_followed legal followed dead best.isTop s b s0 hb fun h => hne (Prod.mk.inj h).1.symm
    rw [hs, eq_ridge legal followed dead hb] at k
    have := le_ridge legal followed dead hb (log (b * a ^ (-b)))
    rw [scaleOf_chart a b ha hb] at this
    linarith
  have f : failedWeight (plainRows D T m) = number D := by
    unfold failedWeight plainRows number
    rw [List.map_append, List.sum_append, List.map_map]; simp [Row.failed, Function.comp_def]
  have t : total (plainRows D T m) b = T ^ b / b * ((D.map fun d => d.2 * (d.1 / T) ^ b).sum + m) := by
    unfold total plainRows
    rw [List.map_append, List.sum_append, List.map_map, mul_add, ← List.sum_map_mul_left]
    congr 1
    · congr 1
      refine List.map_congr_left fun d hd => ?_
      simp only [Function.comp, Row.watch, Row.last]
      rw [zero_rpow hb.ne', div_rpow (hx d hd).1.le hT.le]
      have := (rpow_pos_of_pos hT b).ne'
      field_simp; ring
    · simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.watch, Row.last]
      rw [zero_rpow hb.ne']; ring
  have ab : a ^ (-b) = failedWeight (plainRows D T m) / total (plainRows D T m) b / b := by
    rw [e, hs]; unfold scaleOf scaleAt; simp only
    rw [exp_log q0, ← rpow_mul (by positivity), show -1 / b * -b = 1 by field_simp, rpow_one]
  congr 1
  unfold surv
  congr 2
  rw [div_rpow hT.le ha.le, div_eq_mul_inv, ← rpow_neg ha.le]
  rw [ab, f, t]
  have := (rpow_pos_of_pos hT b).ne'
  have k0 : (D.map fun d => d.2 * (d.1 / T) ^ b).sum + m ≠ 0 := by
    have : 0 ≤ (D.map fun d => d.2 * (d.1 / T) ^ b).sum := List.sum_nonneg fun c hc => by
      obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hc
      exact mul_nonneg (hw d hd).le (rpow_nonneg (div_nonneg (hx d hd).1.le hT.le) _)
    linarith
  field_simp

/-- **Theorem 9 (a), which Weibull it is.** At a top with the share 1 the Weibull is the plain fit. -/
theorem share_one_is_plain {a b : ℝ} (h : IsShareTop a b 1 D T m) (some : D ≠ []) : IsBest (plainRows D T m) a b := by
  obtain ⟨ha, hb, -, -, top⟩ := h
  have legal : ∀ row ∈ plainRows D T m, row.Legal := fun row hr => by
    rcases List.mem_append.mp hr with hr | hr
    · obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hr
      exact ⟨hw d hd, le_rfl, (hx d hd).1, le_top⟩
    · rw [List.mem_singleton.mp hr]
      exact ⟨hm, le_rfl, hT.le, WithTop.coe_lt_top _⟩
  have followed : ∀ row ∈ plainRows D T m, row.Followed := fun row hr => by
    rcases List.mem_append.mp hr with hr | hr
    · obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hr
      exact ⟨rfl, _, Or.inl rfl⟩
    · rw [List.mem_singleton.mp hr]; exact ⟨rfl, _, Or.inr rfl⟩
  obtain ⟨d0, hd0⟩ := List.exists_mem_of_ne_nil D some
  have dead : ∃ row ∈ plainRows D T m, ∃ x, row.seen = .failedAt x := ⟨_, List.mem_append_left _ (List.mem_map_of_mem hd0), d0.1, rfl⟩
  have isTop : IsTop (plainRows D T m) a b := by
    refine ⟨ha, hb, ?_⟩
    have lim : Tendsto (fun q : ℝ × ℝ => (q.1, q.2, (1:ℝ))) (𝓝 (a, b)) (𝓝 (a, b, 1)) := by
      have : Continuous fun q : ℝ × ℝ => (q.1, q.2, (1:ℝ)) := by fun_prop
      exact this.tendsto (a, b)
    filter_upwards [lim.eventually top, (continuous_fst.tendsto (a, b)).eventually (lt_mem_nhds ha), (continuous_snd.tendsto (a, b)).eventually (lt_mem_nhds hb)] with q h1 h2 h3
    have := h1 le_rfl
    rwa [plain_likelihood hx h2 h3, plain_likelihood hx ha hb, exp_le_exp] at this
  refine ⟨ha, hb, fun a' b' ha' hb' => ?_⟩
  by_cases e : (a', b') = (a, b)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj e; exact le_rfl
  · exact (top_is_best_followed legal followed dead isTop a' b' ha' hb' e).le

/-- **Theorem 9 (a), below.** If the plain fit expects less than the share `r / N` to have failed by `T`, it is a peak with the share 1. -/
theorem plain_is_top {a b : ℝ} (best : IsBest (plainRows D T m) a b) (hr : 0 < number D) (h : 1 - surv a b T < number D / (number D + m)) : IsShareTop a b 1 D T m := by
  obtain ⟨ha, hb, best⟩ := best
  refine ⟨ha, hb, one_pos, le_rfl, ?_⟩
  have pp : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.2) (a, b, 1) := continuousAt_snd.comp continuousAt_snd
  filter_upwards [(chance_continuous ha hT).eventually (gt_mem_nhds h), continuousAt_fst.eventually (lt_mem_nhds ha), (show ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) (a, b, 1) from continuousAt_fst.comp continuousAt_snd).eventually (lt_mem_nhds hb),
    pp.eventually (lt_mem_nhds one_pos)] with q h1 h2 h3 h4 h5
  refine le_trans ?_ (show likelihood q.1 q.2.1 1 D T m ≤ _ by
    rw [plain_likelihood hx h2 h3, plain_likelihood hx ha hb]; exact exp_le_exp.mpr (best _ _ h2 h3))
  have F0 : 0 < LateShare.Law.by (weibull q.1 q.2.1 h2 h3) T := chance_pos h2 hT
  rw [likelihood_eq hx h2 h3, likelihood_eq hx h2 h3, share_split hw _ F0 h4.le, share_split hw _ F0 zero_le_one]
  refine mul_le_mul_of_nonneg_right ?_ (failed_pos hx hT h2 h3).le
  rcases h5.eq_or_lt with e | e
  · rw [e]
  · exact (counts_rise hr hm (mul_pos h4 F0).le (mul_lt_mul_of_pos_right e F0) (by rw [one_mul]; exact h1.le)).le

/-- **Theorem 9 (a), above.** If a Weibull expects more than that, it is no peak with the share 1: with the same Weibull every share a little below 1 is more likely. -/
theorem plain_is_no_top {a b : ℝ} (hr : 0 < number D) (h : number D / (number D + m) < 1 - surv a b T) : ¬IsShareTop a b 1 D T m := by
  rintro ⟨ha, hb, -, -, top⟩
  set F := 1 - surv a b T with hF
  have F0 : 0 < F := chance_pos ha hT
  have F1 : F ≤ 1 := by have := exp_pos (-(T / a) ^ b); rw [hF]; unfold surv; linarith
  have lim : Tendsto (fun p : ℝ => (a, b, p)) (𝓝[<] 1) (𝓝 (a, b, 1)) := by
    have : Continuous fun p : ℝ => (a, b, p) := by fun_prop
    exact (this.tendsto 1).mono_left nhdsWithin_le_nhds
  have cont : Tendsto (fun p : ℝ => p * F) (𝓝[<] 1) (𝓝 F) := by
    have : Continuous fun p : ℝ => p * F := by fun_prop
    have := (this.tendsto 1).mono_left (nhdsWithin_le_nhds (s := Iio 1)); rwa [one_mul] at this
  have left : ∀ᶠ p in 𝓝[<] (1:ℝ), p < 1 := self_mem_nhdsWithin
  obtain ⟨p, ⟨h1, h2⟩, h3⟩ := (((lim.eventually top).and (cont.eventually (lt_mem_nhds h))).and left).exists
  have p0 : 0 < p := by
    by_contra hn
    have : p * F ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hn) F0.le
    have : 0 < number D / (number D + m) := by positivity
    linarith
  have := h1 h3.le
  have F0' : 0 < LateShare.Law.by (weibull a b ha hb) T := F0
  rw [likelihood_eq hx ha hb, likelihood_eq hx ha hb, share_split hw _ F0' p0.le, share_split hw _ F0' zero_le_one, one_mul] at this
  refine absurd (mul_lt_mul_of_pos_right ?_ (failed_pos hx hT ha hb)) (not_lt.mpr this)
  show counts (number D) m F < counts (number D) m (p * F)
  rw [counts_mirror, counts_mirror _ _ (p * F)]
  have hN : 0 < number D + m := by linarith
  refine counts_rise hm hr (by linarith) (by nlinarith) ?_
  have : m / (m + number D) = 1 - number D / (number D + m) := by field_simp; ring
  rw [this]; linarith

end Surpyval.LateShareWeibull

#print axioms Surpyval.LateShareWeibull.plain_likelihood
#print axioms Surpyval.LateShareWeibull.share_one_is_plain
#print axioms Surpyval.LateShareWeibull.plain_chance
#print axioms Surpyval.LateShareWeibull.plain_is_top
#print axioms Surpyval.LateShareWeibull.plain_is_no_top
