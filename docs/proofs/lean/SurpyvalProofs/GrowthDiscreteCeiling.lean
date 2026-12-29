import SurpyvalProofs.GrowthDiscretePower
import SurpyvalProofs.GrowthInflectionCeiling

/-!
# CrowAMSAADiscrete: the ceiling

Theorem 22 of `docs/proofs/growth.rst`. The place of a model is `x`, the log of the first chance, and the shape. `growth_discrete_logs`: the log of each chance, a concave function plus a convex one. `growth_discrete_ceiling`: a ceiling of the log-likelihood over a triangle. `growth_discrete_nowhere`: a triangle without a model.
`growth_discrete_small`, `growth_discrete_steep`, `growth_discrete_low`: ceilings of what is beyond a rectangle.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthDiscreteCeiling

open GrowthStageBinomial GrowthDiscretePower GrowthMeans GrowthRates GrowthSpans GrowthOne GrowthInflectionCeiling

variable {K : ℕ} {F S : Fin (K + 2) → ℝ} {T : ℕ → ℝ}

/-- The log of `∫ u ^ (b - 1)` over configuration `i`, the trials over those of the first. -/
noncomputable def spanLog (T : ℕ → ℝ) (i : Fin (K + 2)) (b : ℝ) : ℝ := lg (fun z => z) (Tm .power (T i / T 1) (T (i + 1) / T 1)) b

/-- Its slope. -/
noncomputable def spanMean (T : ℕ → ℝ) (i : Fin (K + 2)) (b : ℝ) : ℝ := mn (fun z => z) (Tm .power (T i / T 1) (T (i + 1) / T 1)) b

/-- The log of the trials of the first configuration over those of `i`. -/
noncomputable def trialLog (T : ℕ → ℝ) (i : Fin (K + 2)) : ℝ := log (T 1 / (T (i + 1) - T i))

/-- The log of the chance in configuration `i`. -/
noncomputable def chanceLog (T : ℕ → ℝ) (i : Fin (K + 2)) (x b : ℝ) : ℝ := if i = 0 then x else x + log b + spanLog T i b + trialLog T i

section

variable (h : Trials F S T)

include h

lemma T1_pos : 0 < T 1 := by have := T_pos h 0; simpa using this

/-- After the first configuration the trials are some. -/
lemma low_one {i : Fin (K + 2)} (hi : i ≠ 0) : T 1 ≤ T i := T_mono h (Nat.pos_of_ne_zero fun e => hi (Fin.ext e)) (by omega)

lemma times_of (i : Fin (K + 2)) : Times (T i / T 1) (T (i + 1) / T 1) := ⟨div_nonneg (T_nonneg h (by omega)) (T1_pos h).le, div_lt_div_of_pos_right (h.up i) (T1_pos h)⟩

lemma in_dm {b : ℝ} (hb : 0 < b) (i : Fin (K + 2)) : b ∈ Dm (fun z => z) (Tm .power (T i / T 1) (T (i + 1) / T 1)) := dm_of (K := .power) (times_of h i) (Or.inl hb)

lemma spanLog_eq {b : ℝ} (hb : 0 < b) (i : Fin (K + 2)) : spanLog T i b = log (((T (i + 1) / T 1) ^ b - (T i / T 1) ^ b) / b) ∧ spanLog T i b = log (∫ u in (T i / T 1)..(T (i + 1) / T 1), u ^ (b - 1)) := by
  have t := times_of h i
  have e := rate_span (K := .power) (s := b) t (Or.inl hb)
  have e2 : ∫ u in (T i / T 1)..(T (i + 1) / T 1), Kind.power.rate b u = ∫ u in (T i / T 1)..(T (i + 1) / T 1), u ^ (b - 1) := by
    refine intervalIntegral.integral_congr_ae (Eventually.of_forall fun u hu => ?_)
    rw [uIoc_of_le t.2.le] at hu
    have u0 : 0 < u := t.1.trans_lt hu.1
    show 1 / u * exp (b * log u) = _
    rw [rpow_sub_one u0.ne', rpow_def_of_pos u0]; ring_nf
  have e3 : spanLog T i b = log (∫ u in (T i / T 1)..(T (i + 1) / T 1), u ^ (b - 1)) := by unfold spanLog lg; rw [← e, e2]
  refine ⟨?_, e3⟩
  rw [e3, integral_rpow (Or.inl (by linarith)), sub_add_cancel]

/-- **Theorem 22** of growth.rst, the logs: with `x` that of the first chance, the log of the chance in a later configuration is `x + log b + log ∫ u ^ (b - 1) + log (N₁ / N_i)`. -/
theorem growth_discrete_logs {lam b : ℝ} (hl : 0 < lam) (hb : 0 < b) (i : Fin (K + 2)) : log (powerQ T lam b i) = chanceLog T i (log (powerQ (K := K) T lam b 0)) b := by
  unfold chanceLog
  split_ifs with hi
  · rw [hi]
  have T1 := T1_pos h
  have w0 := wt_pos h hb 0
  have wi := wt_pos h hb i
  have up := sub_pos.2 (h.up i)
  rw [(spanLog_eq h hb i).1, trialLog, show powerQ (K := K) T lam b 0 = lam * wt (K := K) T b 0 from rfl]
  have p : 0 < (T (i + 1) / T 1) ^ b - (T i / T 1) ^ b := sub_pos.2 (rpow_lt_rpow (times_of h i).1 (times_of h i).2 hb)
  rw [← log_mul (mul_pos hl w0).ne' hb.ne', ← log_mul (mul_pos (mul_pos hl w0) hb).ne' (div_pos p hb).ne', ← log_mul (mul_pos (mul_pos (mul_pos hl w0) hb) (div_pos p hb)).ne' (div_pos T1 up).ne']
  congr 1
  have e0 : wt (K := K) T b 0 = T 1 ^ b / T 1 := by simp [wt, h.zero, zero_rpow hb.ne']
  have x1 := rpow_pos_of_pos T1 b
  rw [powerQ, e0, div_rpow (T_nonneg h (by omega)) T1.le, div_rpow (T_nonneg h (by omega)) T1.le, wt]
  field_simp

/-! ## The planes -/

/-- The plane above the log of the chance, at the corner `k`: the tangent of `log b` at the middle, and the plane through the corners of the other part. -/
noncomputable def upAt (T : ℕ → ℝ) (c : Tri) (i : Fin (K + 2)) (k : Fin 3) : ℝ :=
  if i = 0 then (c k).1 else (c k).1 + (log (mid c).2 + ((c k).2 - (mid c).2) / (mid c).2) + spanLog T i (c k).2 + trialLog T i

/-- The plane below it: the other way round. -/
noncomputable def loAt (T : ℕ → ℝ) (c : Tri) (i : Fin (K + 2)) (k : Fin 3) : ℝ :=
  if i = 0 then (c k).1 else (c k).1 + log (c k).2 + (spanLog T i (mid c).2 + spanMean T i (mid c).2 * ((c k).2 - (mid c).2)) + trialLog T i

/-- The tangent plane of `log (1 - e ^ l)` at `l = at' i < 0`, taken at the lower plane. -/
noncomputable def aliveAt (T : ℕ → ℝ) (c : Tri) (at' : Fin (K + 2) → ℝ) (i : Fin (K + 2)) (k : Fin 3) : ℝ :=
  log (1 - exp (at' i)) - exp (at' i) / (1 - exp (at' i)) * (loAt T c i k - at' i)

/-- The number of the page at the corner `k`, with the multiples `m i` of the lower planes taken off. -/
noncomputable def discreteTop (F S : Fin (K + 2) → ℝ) (T : ℕ → ℝ) (c : Tri) (at' m : Fin (K + 2) → ℝ) (k : Fin 3) : ℝ := ∑ i, (F i * upAt T c i k + S i * aliveAt T c at' i k - m i * loAt T c i k)

/-- The planes are above and below. -/
lemma between {c : Tri} (hc : ∀ k, 0 < (c k).2) {w : Fin 3 → ℝ} (w0 : ∀ k, 0 ≤ w k) (w1 : ∑ k, w k = 1) (i : Fin (K + 2)) :
    ∑ k, w k * loAt T c i k ≤ chanceLog T i (∑ k, w k • c k).1 (∑ k, w k • c k).2 ∧ chanceLog T i (∑ k, w k • c k).1 (∑ k, w k • c k).2 ≤ ∑ k, w k * upAt T c i k := by
  have e1 : (∑ k, w k • c k).1 = ∑ k, w k * (c k).1 := by rw [Prod.fst_sum]; rfl
  have e2 : (∑ k, w k • c k).2 = ∑ k, w k * (c k).2 := by rw [Prod.snd_sum]; rfl
  rw [e1, e2]
  unfold chanceLog upAt loAt
  split_ifs with hi
  · exact ⟨le_rfl, le_rfl⟩
  set M := (mid c).2 with hM
  have M0 : 0 < M := by
    have := Finset.sum_pos (fun k (_ : k ∈ Finset.univ) => hc k) Finset.univ_nonempty
    show 0 < (∑ k, (c k).2) / 3; positivity
  set B := ∑ k, w k * (c k).2 with hB
  have B0 : 0 < B := by
    have := (convex_Ioi (0:ℝ)).sum_mem (t := Finset.univ) (fun k _ => w0 k) w1 (fun k _ => mem_Ioi.2 (hc k))
    simp only [smul_eq_mul] at this
    exact this
  -- the concave part
  have a1 : ∑ k, w k * log (c k).2 ≤ log B := by
    have := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := Finset.univ) (fun k _ => w0 k) w1 (fun k _ => mem_Ioi.2 (hc k))
    simpa only [smul_eq_mul] using this
  have a2 : log B ≤ log M + (B - M) / M := by
    have := log_le_sub_one_of_pos (div_pos B0 M0)
    rw [log_div B0.ne' M0.ne'] at this
    have : B / M - 1 = (B - M) / M := by field_simp
    linarith
  -- the convex part
  have cv := (growth_log_convex (z := fun z : ℝ => z) (μ := Tm .power (T i / T 1) (T (i + 1) / T 1))).1
  have b1 : spanLog T i B ≤ ∑ k, w k * spanLog T i (c k).2 := by
    have := cv.map_sum_le (t := Finset.univ) (fun k _ => w0 k) w1 (fun k _ => in_dm h (hc k) i)
    simp only [smul_eq_mul] at this
    exact this
  have b2 : spanLog T i M + spanMean T i M * (B - M) ≤ spanLog T i B := by
    have hd := (growth_log_slopes (in_dm h M0 i)).1
    rcases lt_trichotomy B M with l | l | l
    · have := cv.slope_le_of_hasDerivAt (in_dm h B0 i) (in_dm h M0 i) l hd
      rw [slope_def_field, div_le_iff₀ (sub_pos.2 l)] at this
      unfold spanLog spanMean; linarith
    · rw [l]; simp
    · have := cv.le_slope_of_hasDerivAt (in_dm h M0 i) (in_dm h B0 i) l hd
      rw [slope_def_field, le_div_iff₀ (sub_pos.2 l)] at this
      unfold spanLog spanMean; linarith
  have lin : ∀ p q : ℝ, ∑ k, w k * (p + q * ((c k).2 - M)) = p + q * (B - M) := fun p q => by
    have : ∀ k, w k * (p + q * ((c k).2 - M)) = w k * (p - q * M) + q * (w k * (c k).2) := fun k => by ring
    simp only [this]
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, w1, ← hB]; ring
  constructor
  · have e : ∀ k, w k * ((c k).1 + log (c k).2 + (spanLog T i M + spanMean T i M * ((c k).2 - M)) + trialLog T i) = w k * (c k).1 + w k * log (c k).2 + w k * (spanLog T i M + spanMean T i M * ((c k).2 - M)) + w k * trialLog T i := fun k => by ring
    simp only [e]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, lin, ← Finset.sum_mul, w1]
    linarith
  · have e : ∀ k, w k * ((c k).1 + (log M + ((c k).2 - M) / M) + spanLog T i (c k).2 + trialLog T i) = w k * (c k).1 + w k * (log M + 1 / M * ((c k).2 - M)) + w k * spanLog T i (c k).2 + w k * trialLog T i := fun k => by ring
    simp only [e]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, lin, ← Finset.sum_mul, w1]
    have : 1 / M * (B - M) = (B - M) / M := by ring
    linarith

omit h in
/-- `log (1 - e ^ L)` is below its tangent at `l`, and that below its value at anything lower than `L`. -/
lemma alive_le {L l lo : ℝ} (hL : L < 0) (hl : l < 0) (hlo : lo ≤ L) : log (1 - exp L) ≤ log (1 - exp l) - exp l / (1 - exp l) * (lo - l) := by
  have a : 0 < 1 - exp L := sub_pos.2 (exp_lt_one_iff.2 hL)
  have b : 0 < 1 - exp l := sub_pos.2 (exp_lt_one_iff.2 hl)
  have t := log_le_sub_one_of_pos (div_pos a b)
  rw [log_div a.ne' b.ne'] at t
  have g : exp l * (1 + (L - l)) ≤ exp L := by
    have := mul_le_mul_of_nonneg_left (add_one_le_exp (L - l)) (exp_pos l).le
    rw [← exp_add] at this
    rw [show l + (L - l) = L by ring] at this; linarith
  have : (1 - exp L) / (1 - exp l) - 1 ≤ -(exp l / (1 - exp l) * (lo - l)) := by
    rw [div_mul_eq_mul_div, ← neg_div, div_sub_one b.ne', div_le_div_iff_of_pos_right b]
    nlinarith [mul_le_mul_of_nonneg_left hlo (exp_pos l).le]
  linarith

/-- **Theorem 22** of growth.rst: on a triangle the log-likelihood of any model is at most the greatest of three numbers, whatever the `at' i < 0` and the multiples `m i ≥ 0`. (The page takes a multiple where there are no successes; it holds for every configuration.) -/
theorem growth_discrete_ceiling {c : Tri} (hc : ∀ k, 0 < (c k).2) {at' m : Fin (K + 2) → ℝ} (ha : ∀ i, at' i < 0) (hm0 : ∀ i, 0 ≤ m i) {lam b : ℝ} (hm : IsPower K T lam b) (hf : Fit F S (powerQ T lam b)) (hz : (log (powerQ (K := K) T lam b 0), b) ∈ convexHull ℝ (range c)) :
    ∃ k, stageLik F S (powerQ T lam b) ≤ discreteTop F S T c at' m k := by
  obtain ⟨w, w0, w1, e⟩ := weights hz
  obtain ⟨k, hk⟩ := le_corner (v := discreteTop F S T c at' m) w0 w1
  refine ⟨k, le_trans ?_ hk⟩
  have e' : ∑ k, w k * discreteTop F S T c at' m k = ∑ i, (F i * ∑ k, w k * upAt T c i k + S i * (log (1 - exp (at' i)) - exp (at' i) / (1 - exp (at' i)) * (∑ k, w k * loAt T c i k - at' i)) - m i * ∑ k, w k * loAt T c i k) := by
    simp only [discreteTop, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    have g : ∀ k, w k * (F i * upAt T c i k + S i * aliveAt T c at' i k - m i * loAt T c i k) = F i * (w k * upAt T c i k) + w k * (S i * (log (1 - exp (at' i)) + exp (at' i) / (1 - exp (at' i)) * at' i)) - S i * (exp (at' i) / (1 - exp (at' i))) * (w k * loAt T c i k) - m i * (w k * loAt T c i k) := fun k => by unfold aliveAt; ring
    simp only [g]
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, w1, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
    ring
  rw [e']
  unfold stageLik
  refine Finset.sum_le_sum fun i _ => ?_
  obtain ⟨lo, up⟩ := between h hc w0 w1 i
  rw [e] at lo up
  rw [← growth_discrete_logs h hm.1 hm.2.1] at lo up
  have q0 : 0 < powerQ T lam b i := mul_pos hm.1 (wt_pos h hm.2.1 i)
  have neg : log (powerQ T lam b i) ≤ 0 := log_nonpos q0.le (hm.2.2 i)
  have t1 := mul_le_mul_of_nonneg_left up (h.f i)
  have t3 := mul_nonneg (hm0 i) (neg_nonneg.2 (lo.trans neg))
  have t2 : S i * log (1 - powerQ T lam b i) ≤ S i * (log (1 - exp (at' i)) - exp (at' i) / (1 - exp (at' i)) * (∑ k, w k * loAt T c i k - at' i)) := by
    rcases (h.s i).eq_or_lt with z | l
    · rw [← z]; simp
    · refine mul_le_mul_of_nonneg_left ?_ l.le
      have := alive_le (log_neg q0 ((hf i).2.2.2 l)) (ha i) lo
      rwa [exp_log q0] at this
  linarith

/-- **Theorem 22** of growth.rst: where the lower plane of some configuration is above 0 at all three corners, no model is in the triangle. -/
theorem growth_discrete_nowhere {c : Tri} (hc : ∀ k, 0 < (c k).2) {i : Fin (K + 2)} (hi : ∀ k, 0 < loAt T c i k) {lam b : ℝ} (hm : IsPower K T lam b) : (log (powerQ (K := K) T lam b 0), b) ∉ convexHull ℝ (range c) := by
  intro hz
  obtain ⟨w, w0, w1, e⟩ := weights hz
  have lo := (between h hc w0 w1 i).1
  rw [e] at lo
  rw [← growth_discrete_logs h hm.1 hm.2.1] at lo
  have neg : log (powerQ T lam b i) ≤ 0 := log_nonpos (mul_pos hm.1 (wt_pos h hm.2.1 i)).le (hm.2.2 i)
  have p := (convex_Ioi (0:ℝ)).sum_mem (t := Finset.univ) (fun k _ => w0 k) w1 (fun k _ => mem_Ioi.2 (hi k))
  simp only [smul_eq_mul] at p
  have p : 0 < ∑ k, w k * loAt T c i k := p
  linarith

/-! ## Beyond a rectangle -/

/-- The log-likelihood is at most the part of the failures, with any ceilings of the logs. -/
lemma lik_le_logs {lam b : ℝ} (hm : IsPower K T lam b) {top : Fin (K + 2) → ℝ} (ht : ∀ i, log (powerQ T lam b i) ≤ top i) : stageLik F S (powerQ T lam b) ≤ ∑ i, F i * min 0 (top i) := by
  refine Finset.sum_le_sum fun i _ => ?_
  have q0 : 0 < powerQ T lam b i := mul_pos hm.1 (wt_pos h hm.2.1 i)
  have a := mul_le_mul_of_nonneg_left (le_min (log_nonpos q0.le (hm.2.2 i)) (ht i)) (h.f i)
  have b' := mul_nonpos_of_nonneg_of_nonpos (h.s i) (log_nonpos (show 0 ≤ 1 - powerQ T lam b i by linarith [hm.2.2 i]) (by linarith))
  linarith

/-- At a given first chance the others rise with the shape. -/
lemma logs_mono {b b' : ℝ} (hb : 0 < b) (hbb : b ≤ b') (x : ℝ) (i : Fin (K + 2)) : chanceLog T i x b ≤ chanceLog T i x b' := by
  have hb' := hb.trans_le hbb
  unfold chanceLog
  split_ifs with hi
  · exact le_rfl
  have T1 := T1_pos h
  set v := T i / T 1 with hv
  set u := T (i + 1) / T 1 with hu
  have v1 : 1 ≤ v := (one_le_div T1).2 (low_one h hi)
  have vu : v < u := (times_of h i).2
  have v0 : 0 < v := one_pos.trans_le v1
  have P : ∀ {b : ℝ}, 0 < b → 0 < u ^ b - v ^ b := fun hb => sub_pos.2 (rpow_lt_rpow v0.le vu hb)
  have e : ∀ {b : ℝ}, 0 < b → log b + spanLog T i b = log (u ^ b - v ^ b) := fun {b} hb => by
    rw [(spanLog_eq h hb i).1, ← hv, ← hu, log_div (P hb).ne' hb.ne']; ring
  have s : ∀ b : ℝ, u ^ b - v ^ b = v ^ b * ((u / v) ^ b - 1) := fun b => by
    rw [mul_sub, ← mul_rpow v0.le (div_nonneg (v0.trans vu).le v0.le), mul_div_cancel₀ _ v0.ne', mul_one]
  have r1 : 1 ≤ u / v := (one_le_div v0).2 vu.le
  have := log_le_log (P hb) (show u ^ b - v ^ b ≤ u ^ b' - v ^ b' by
    rw [s, s]
    exact mul_le_mul (rpow_le_rpow_of_exponent_le v1 hbb) (sub_le_sub_right (rpow_le_rpow_of_exponent_le r1 hbb) 1) (sub_nonneg.2 (one_le_rpow r1 hb.le)) (rpow_nonneg v0.le _))
  rw [← e hb, ← e hb'] at this
  linarith

/-- What the page says below **Theorem 22** of growth.rst, for small shapes: no model with a shape of `b₀` at most is more likely than this. -/
theorem growth_discrete_small {lam b b0 : ℝ} (hm : IsPower K T lam b) (hb : b ≤ b0) : stageLik F S (powerQ T lam b) ≤ ∑ i, F i * min 0 (chanceLog T i 0 b0) := by
  refine lik_le_logs h hm fun i => ?_
  rw [growth_discrete_logs h hm.1 hm.2.1]
  refine le_trans ?_ (logs_mono h hm.2.1 hb 0 i)
  have : log (powerQ (K := K) T lam b 0) ≤ 0 := log_nonpos (mul_pos hm.1 (wt_pos h hm.2.1 0)).le (hm.2.2 0)
  unfold chanceLog; split_ifs <;> linarith

/-- The same for small chances: with the log of the first of `x₀` at most, and a shape of `b₁` at most. -/
theorem growth_discrete_low {lam b b1 x0 : ℝ} (hm : IsPower K T lam b) (hb : b ≤ b1) (hx : log (powerQ (K := K) T lam b 0) ≤ x0) : stageLik F S (powerQ T lam b) ≤ ∑ i, F i * min 0 (x0 + chanceLog T i 0 b1) := by
  refine lik_le_logs h hm fun i => ?_
  rw [growth_discrete_logs h hm.1 hm.2.1]
  refine le_trans (logs_mono h hm.2.1 hb _ i) ?_
  unfold chanceLog; split_ifs <;> linarith

omit h in
/-- An interval's share of a later one's falls as the shape grows. -/
lemma share_falls {a c d e b b' : ℝ} (a0 : 0 ≤ a) (ac : a < c) (cd : c ≤ d) (de : d < e) (hb : 0 < b) (hbb : b ≤ b') : (c ^ b' - a ^ b') * (e ^ b - d ^ b) ≤ (c ^ b - a ^ b) * (e ^ b' - d ^ b') := by
  have hb' := hb.trans_le hbb
  have c0 : 0 < c := a0.trans_lt ac
  have d0 : 0 < d := c0.trans_le cd
  have I : ∀ {b x y : ℝ}, 0 < b → ∫ t in x..y, t ^ (b - 1) = (y ^ b - x ^ b) / b := fun {b x y} hb => by rw [integral_rpow (Or.inl (by linarith)), sub_add_cancel]
  have J : ∀ {b x y : ℝ}, 0 < b → IntervalIntegrable (fun t : ℝ => t ^ (b - 1)) volume x y := fun hb => intervalIntegral.intervalIntegrable_rpow' (by linarith)
  have sp : ∀ {t : ℝ}, 0 < t → t ^ (b' - 1) = t ^ (b' - b) * t ^ (b - 1) := fun ht => by rw [← rpow_add ht]; ring_nf
  have i1 : ∫ t in a..c, t ^ (b' - 1) ≤ ∫ t in a..c, c ^ (b' - b) * t ^ (b - 1) := by
    refine intervalIntegral.integral_mono_on_of_le_Ioo ac.le (J hb') ((J hb).const_mul _) fun t ht => ?_
    have t0 : 0 < t := a0.trans_lt ht.1
    rw [sp t0]
    exact mul_le_mul_of_nonneg_right (rpow_le_rpow t0.le ht.2.le (by linarith)) (rpow_nonneg t0.le _)
  have i2 : ∫ t in d..e, c ^ (b' - b) * t ^ (b - 1) ≤ ∫ t in d..e, t ^ (b' - 1) := by
    refine intervalIntegral.integral_mono_on_of_le_Ioo de.le ((J hb).const_mul _) (J hb') fun t ht => ?_
    have t0 : 0 < t := d0.trans ht.1
    rw [sp t0]
    exact mul_le_mul_of_nonneg_right (rpow_le_rpow c0.le (cd.trans ht.1.le) (by linarith)) (rpow_nonneg t0.le _)
  rw [intervalIntegral.integral_const_mul, I hb, I hb'] at i1 i2
  have p1 : 0 ≤ (c ^ b - a ^ b) / b := div_nonneg (sub_nonneg.2 (rpow_le_rpow a0 ac.le hb.le)) hb.le
  have p2 : 0 ≤ (e ^ b - d ^ b) / b := div_nonneg (sub_nonneg.2 (rpow_le_rpow d0.le de.le hb.le)) hb.le
  have m := mul_le_mul_of_nonneg_right i1 p2
  have n := mul_le_mul_of_nonneg_left i2 p1
  have k : (c ^ b' - a ^ b') / b' * ((e ^ b - d ^ b) / b) ≤ (c ^ b - a ^ b) / b * ((e ^ b' - d ^ b') / b') := by linarith
  rw [div_mul_div_comm, div_mul_div_comm, mul_comm b' b, div_le_div_iff_of_pos_right (mul_pos hb hb')] at k
  exact k

/-- The same for great shapes: from `b₁` on a chance over the last one, which is at most 1, is at most what it is at `b₁`. -/
theorem growth_discrete_steep {lam b b1 : ℝ} (hm : IsPower K T lam b) (h1 : 0 < b1) (hb : b1 ≤ b) : stageLik F S (powerQ T lam b) ≤ ∑ i, F i * min 0 (chanceLog T i 0 b1 - chanceLog T (Fin.last (K + 1)) 0 b1) := by
  refine lik_le_logs h hm fun i => ?_
  -- the logs at `b₁` as those of a curve
  have w := fun {b : ℝ} (hb : 0 < b) (i : Fin (K + 2)) => wt_pos h hb i
  have e : chanceLog T i 0 b1 - chanceLog T (Fin.last (K + 1)) 0 b1 = log (wt T b1 i / wt (K := K) T b1 (Fin.last (K + 1))) := by
    have g : ∀ j : Fin (K + 2), log (powerQ T 1 b1 j) = log (powerQ (K := K) T 1 b1 0) + chanceLog T j 0 b1 := fun j => by
      rw [growth_discrete_logs h one_pos h1]; unfold chanceLog; split_ifs <;> ring
    have g1 := g i; have g2 := g (Fin.last (K + 1))
    unfold powerQ at g1 g2
    rw [one_mul] at g1 g2
    rw [log_div (w h1 i).ne' (w h1 _).ne']; linarith
  rw [e]
  refine log_le_log (mul_pos hm.1 (w hm.2.1 i)) ?_
  have top := hm.2.2 (Fin.last (K + 1))
  have s1 : powerQ T lam b i ≤ wt T b i / wt (K := K) T b (Fin.last (K + 1)) := by
    rw [le_div_iff₀ (w hm.2.1 _)]
    have := mul_le_mul_of_nonneg_left top (w hm.2.1 i).le
    unfold powerQ at this ⊢; linarith
  refine s1.trans ?_
  rcases eq_or_ne i (Fin.last (K + 1)) with hi | hi
  · subst hi; rw [div_self (w hm.2.1 _).ne', div_self (w h1 _).ne']
  have hi' : (i : ℕ) + 1 ≤ K + 1 := lt_of_le_of_ne (Nat.lt_succ_iff.1 i.2) fun e => hi (Fin.ext e)
  have f := share_falls (T_nonneg h (by omega)) (h.up i) (T_mono h hi' (by omega)) (h.up (Fin.last (K + 1))) h1 hb
  rw [div_le_div_iff₀ (w hm.2.1 _) (w h1 _)]
  unfold wt
  rw [div_mul_div_comm, div_mul_div_comm]
  exact div_le_div_of_nonneg_right f (mul_pos (sub_pos.2 (h.up i)) (sub_pos.2 (h.up _))).le

end

#print axioms growth_discrete_logs
#print axioms growth_discrete_ceiling
#print axioms growth_discrete_nowhere
#print axioms growth_discrete_small
#print axioms growth_discrete_low
#print axioms growth_discrete_steep

end Surpyval.GrowthDiscreteCeiling
