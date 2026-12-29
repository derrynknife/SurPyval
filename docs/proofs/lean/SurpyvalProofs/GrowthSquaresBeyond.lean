import SurpyvalProofs.GrowthSquaresExist
import SurpyvalProofs.GrowthMusaEnd

/-!
# Least squares: beyond the shapes that are covered

Not on the page `docs/proofs/growth.rst`, but what the proof of a least-squares fit rests on beside Theorem 23: ceilings of `Q` for all shapes beyond one. `growth_squares_far_level`: `GoelOkumoto`, `YamadaDelayedS`, `RayleighDefects` (and a `CoxLewis` that falls). `growth_squares_far_last`: the power law and a `CoxLewis` that
rises. `growth_squares_near_level`: `MusaOkumoto` in `1 / s`. (`_shape_cover.Closeness.beyond` and `before`.) `growth_squares_steps`, `growth_squares_late_tail`, `growth_squares_early_tail`: the steep curves of an `InflectionS`, the late ones and the early ones (`_inflection_cover.steep_steps`, `_closest_cover`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthSquaresBeyond

open GrowthRates GrowthSpans GrowthOne GrowthMusa GrowthMusaSteep GrowthInflectionModel GrowthSquares GrowthSquaresExist

variable {ι : Type*} [Fintype ι] {y t : ι → ℝ}

/-- `Q` in the curve itself. -/
lemma sqQ_curve (_ : Some y) {F : ι → ℝ} (hF : ∀ i, 0 < F i) : sqQ y (fun i => log (F i)) = log (∑ i, y i * F i) - 1 / 2 * log (∑ i, F i ^ 2) := by
  unfold sqQ sqC sqD
  have e1 : ∑ i, y i * exp (log (F i)) = ∑ i, y i * F i := Finset.sum_congr rfl fun i _ => by rw [exp_log (hF i)]
  have e2 : ∑ i, exp (2 * log (F i)) = ∑ i, F i ^ 2 := Finset.sum_congr rfl fun i _ => by rw [two_mul, exp_add, exp_log (hF i), sq]
  rw [e1, e2]

lemma curve_sum (hy : Some y) {F : ι → ℝ} (hF : ∀ i, 0 < F i) : 0 < ∑ i, y i * F i ∧ 0 < ∑ i, F i ^ 2 := by
  obtain ⟨i, hi⟩ := hy.2
  exact ⟨Finset.sum_pos' (fun i _ => mul_nonneg (hy.1 i) (hF i).le) ⟨i, Finset.mem_univ i, mul_pos hi (hF i)⟩, Finset.sum_pos (fun i _ => pow_pos (hF i) 2) ⟨i, Finset.mem_univ i⟩⟩

/-- A number before the curve does not change `Q`. -/
lemma sqQ_scale (hy : Some y) {F : ι → ℝ} (hF : ∀ i, 0 < F i) {w : ℝ} (hw : 0 < w) : sqQ y (fun i => log (w * F i)) = sqQ y fun i => log (F i) := by
  obtain ⟨a, b⟩ := curve_sum hy hF
  rw [sqQ_curve hy hF, sqQ_curve hy fun i => mul_pos hw (hF i)]
  have e1 : ∑ i, y i * (w * F i) = w * ∑ i, y i * F i := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : ∑ i, (w * F i) ^ 2 = w ^ 2 * ∑ i, F i ^ 2 := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e1, e2, log_mul hw.ne' a.ne', log_mul (by positivity) b.ne', log_pow]; push_cast; ring

/-- Where the shares are at least `q` and at most 1. -/
lemma level_top (hy : Some y) {F q : ι → ℝ} (hq : ∀ i, 0 < q i) (h1 : ∀ i, q i ≤ F i) (h2 : ∀ i, F i ≤ 1) : sqQ y (fun i => log (F i)) ≤ log (∑ i, y i) - 1 / 2 * log (∑ i, q i ^ 2) := by
  have hF := fun i => (hq i).trans_le (h1 i)
  rw [sqQ_curve hy hF]
  have a := log_le_log (curve_sum hy hF).1 (Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => mul_le_of_le_one_right (hy.1 i) (h2 i))
  have b := log_le_log (curve_sum hy hq).2 (Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => pow_le_pow_left₀ (hq i).le (h1 i) 2)
  linarith

/-- The share of a curve that levels off: what it is at the time `t` over what it rises to. -/
noncomputable def levelShare : Kind → ℝ → ℝ → ℝ
  | .yamada, s, t => 1 - (1 + s * t) * exp (-(s * t))
  | .rayleigh, s, t => 1 - exp (-(s * (t ^ 2 / 2)))
  | _, s, t => 1 - exp (-(s * t))

/-- The curve is that times a number that does not depend on the time. -/
lemma curve_share {K : Kind} (hK : K = .goel ∨ K = .yamada ∨ K = .rayleigh) {s : ℝ} (hs : 0 < s) : ∃ w, 0 < w ∧ ∀ i, GrowthSquaresExist.curve K t s i = w * levelShare K s (t i) := by
  have go : ∀ {f F : ℝ → ℝ} {T : ℝ}, (∀ u, HasDerivAt F (f u) u) → Continuous f → ∫ u in (0:ℝ)..T, f u = F T - F 0 := fun {f F T} d c => intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => d u) (c.intervalIntegrable _ _)
  have s0 := hs.ne'
  rcases hK with e | e | e <;> subst e
  · refine ⟨1 / s, by positivity, fun i => ?_⟩
    have := go (f := Kind.goel.rate s) (F := fun u => -(exp (-(s * u)) / s)) (T := t i) (fun u => by
      have : HasDerivAt (fun u => exp (-(s * u))) (exp (-(s * u)) * -s) u := by simpa using ((hasDerivAt_id u).const_mul s).neg.exp
      refine (this.div_const s).neg.congr_deriv ?_
      simp only [Kind.rate, Kind.h, Kind.z]; rw [show s * -u = -(s * u) by ring]; field_simp) (by unfold Kind.rate Kind.h Kind.z; fun_prop)
    unfold GrowthSquaresExist.curve; rw [this]; simp only [levelShare, mul_zero, neg_zero, exp_zero]; field_simp; ring
  · refine ⟨1 / s ^ 2, by positivity, fun i => ?_⟩
    have := go (f := Kind.yamada.rate s) (F := fun u => -((1 + s * u) * exp (-(s * u)) / s ^ 2)) (T := t i) (fun u => by
      have d1 : HasDerivAt (fun u => exp (-(s * u))) (exp (-(s * u)) * -s) u := by simpa using ((hasDerivAt_id u).const_mul s).neg.exp
      have d2 : HasDerivAt (fun u => 1 + s * u) s u := by simpa using ((hasDerivAt_id u).const_mul s).const_add 1
      refine ((d2.mul d1).div_const (s ^ 2)).neg.congr_deriv ?_
      simp only [Kind.rate, Kind.h, Kind.z]; rw [show s * -u = -(s * u) by ring]; field_simp; ring) (by unfold Kind.rate Kind.h Kind.z; fun_prop)
    unfold GrowthSquaresExist.curve; rw [this]; simp only [levelShare, mul_zero, neg_zero, exp_zero]; field_simp; ring
  · refine ⟨1 / s, by positivity, fun i => ?_⟩
    have := go (f := Kind.rayleigh.rate s) (F := fun u => -(exp (-(s * (u ^ 2 / 2))) / s)) (T := t i) (fun u => by
      have : HasDerivAt (fun u => exp (-(s * (u ^ 2 / 2)))) (exp (-(s * (u ^ 2 / 2))) * -(s * u)) u := by
        refine ((((hasDerivAt_id u).pow 2).div_const 2).const_mul s).neg.exp.congr_deriv ?_
        simp
      refine (this.div_const s).neg.congr_deriv ?_
      simp only [Kind.rate, Kind.h, Kind.z]; rw [show s * (-u ^ 2 / 2) = -(s * (u ^ 2 / 2)) by ring]; field_simp) (by unfold Kind.rate Kind.h Kind.z; fun_prop)
    unfold GrowthSquaresExist.curve; rw [this]; simp only [levelShare]; field_simp; simp; ring

/-- `(1 + x) e ^ (-x)` falls. -/
lemma gamma_falls {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) : (1 + b) * exp (-b) ≤ (1 + a) * exp (-a) := by
  have h : 1 + b ≤ (1 + a) * exp (b - a) := by nlinarith [add_one_le_exp (b - a), mul_nonneg ha (sub_nonneg.2 hab)]
  have := mul_le_mul_of_nonneg_right h (exp_pos (-b)).le
  rwa [mul_assoc, ← exp_add, show b - a + -b = -a by ring] at this

/-- The share is between 0 and 1 and rises with the shape. -/
lemma share_rises (K : Kind) {S s u : ℝ} (hS : 0 < S) (hs : S ≤ s) (hu : 0 < u) : 0 < levelShare K S u ∧ levelShare K S u ≤ levelShare K s u ∧ levelShare K s u ≤ 1 := by
  have p := mul_pos hS hu
  have q := mul_le_mul_of_nonneg_right hs hu.le
  have simple : 0 < 1 - exp (-(S * u)) ∧ 1 - exp (-(S * u)) ≤ 1 - exp (-(s * u)) ∧ 1 - exp (-(s * u)) ≤ 1 :=
    ⟨sub_pos.2 (exp_lt_one_iff.2 (by linarith)), sub_le_sub_left (exp_le_exp.2 (by linarith)) 1, by linarith [exp_pos (-(s * u))]⟩
  cases K with
  | yamada =>
    refine ⟨?_, sub_le_sub_left (gamma_falls p.le q) 1, ?_⟩
    · have := add_one_lt_exp p.ne'
      have h : (1 + S * u) * exp (-(S * u)) < exp (S * u) * exp (-(S * u)) := mul_lt_mul_of_pos_right (by linarith) (exp_pos _)
      rw [← exp_add, add_neg_cancel, exp_zero] at h
      show 0 < 1 - (1 + S * u) * exp (-(S * u)); linarith
    · show 1 - (1 + s * u) * exp (-(s * u)) ≤ 1
      have := mul_nonneg (show 0 ≤ 1 + s * u by linarith) (exp_pos (-(s * u))).le; linarith
  | rayleigh =>
    have r : 0 < u ^ 2 / 2 := by positivity
    refine ⟨sub_pos.2 (exp_lt_one_iff.2 (by linarith [mul_pos hS r])), sub_le_sub_left (exp_le_exp.2 (by linarith [mul_le_mul_of_nonneg_right hs r.le])) 1, ?_⟩
    show 1 - exp (-(s * (u ^ 2 / 2))) ≤ 1
    linarith [exp_pos (-(s * (u ^ 2 / 2)))]
  | goel => exact simple
  | power => exact simple
  | cox => exact simple

/-- **Beside growth.rst**, for a curve that levels off: from the shape `S` on `Q` is at most this, with the shares at `S`. (A `CoxLewis` that falls is a `GoelOkumoto` here: `cox_is_goel`.) -/
theorem growth_squares_far_level {K : Kind} (hK : K = .goel ∨ K = .yamada ∨ K = .rayleigh) (hy : Some y) (ht : ∀ i, 0 < t i) {S s : ℝ} (hS : 0 < S) (hs : S ≤ s) :
    sqQ y (fun i => log (GrowthSquaresExist.curve K t s i)) ≤ log (∑ i, y i) - 1 / 2 * log (∑ i, levelShare K S (t i) ^ 2) := by
  obtain ⟨w, w0, e⟩ := curve_share (t := t) hK (hS.trans_le hs)
  have r := fun i => share_rises K hS hs (ht i)
  simp only [e]
  rw [sqQ_scale hy (fun i => (r i).1.trans_le (r i).2.1) w0]
  exact level_top hy (fun i => (r i).1) (fun i => (r i).2.1) fun i => (r i).2.2

lemma cox_is_goel (s : ℝ) : GrowthSquaresExist.curve .cox t (-s) = GrowthSquaresExist.curve .goel t s := by
  funext i; unfold GrowthSquaresExist.curve Kind.rate Kind.h Kind.z; simp

/-- Where the rate's `z` rises with the time the share of the time up to `t i` in that up to `t j` falls as the shape grows. -/
lemma share_of_last {K : Kind} (hK : K = .power ∨ K = .cox) (ht : ∀ i, 0 < t i) {S s : ℝ} (hS : S ∈ K.shapes) (hs' : s ∈ K.shapes) (hs : S ≤ s) {i j : ι} (hij : t i ≤ t j) : GrowthSquaresExist.curve K t s i / GrowthSquaresExist.curve K t s j ≤ GrowthSquaresExist.curve K t S i / GrowthSquaresExist.curve K t S j := by
  have up : ∀ u v : ℝ, 0 < u → u ≤ v → K.z u ≤ K.z v := fun u v hu huv => by
    rcases hK with e | e <;> subst e
    · exact log_le_log hu huv
    · exact huv
  have pos : ∀ u : ℝ, 0 < u → 0 ≤ K.h u := fun u hu => by
    rcases hK with e | e <;> subst e
    · show 0 ≤ 1 / u; positivity
    · exact zero_le_one
  have ij := rate_ii (K := K) hS (ht i).le hij
  have ij' := rate_ii (K := K) hs' (ht i).le hij
  have i0 := rate_ii (K := K) hS le_rfl (ht i).le
  have i0' := rate_ii (K := K) hs' le_rfl (ht i).le
  set c := exp ((s - S) * K.z (t i)) with hc
  have c0 : 0 < c := exp_pos _
  -- pointwise
  have a : ∫ u in (0:ℝ)..(t i), K.rate s u ≤ ∫ u in (0:ℝ)..(t i), c * K.rate S u := by
    refine intervalIntegral.integral_mono_on_of_le_Ioo (ht i).le i0' (i0.const_mul _) fun u hu => ?_
    have : exp (s * K.z u) ≤ c * exp (S * K.z u) := by
      rw [hc, ← exp_add, exp_le_exp]; nlinarith [mul_le_mul_of_nonneg_left (up u _ hu.1 hu.2.le) (sub_nonneg.2 hs)]
    calc K.h u * exp (s * K.z u) ≤ K.h u * (c * exp (S * K.z u)) := mul_le_mul_of_nonneg_left this (pos u hu.1)
      _ = _ := by unfold Kind.rate; ring
  have b : ∫ u in (t i)..(t j), c * K.rate S u ≤ ∫ u in (t i)..(t j), K.rate s u := by
    refine intervalIntegral.integral_mono_on_of_le_Ioo hij (ij.const_mul _) ij' fun u hu => ?_
    have : c * exp (S * K.z u) ≤ exp (s * K.z u) := by
      rw [hc, ← exp_add, exp_le_exp]; nlinarith [mul_le_mul_of_nonneg_left (up _ u (ht i) hu.1.le) (sub_nonneg.2 hs)]
    calc c * K.rate S u = K.h u * (c * exp (S * K.z u)) := by unfold Kind.rate; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left this (pos u ((ht i).trans hu.1))
  rw [intervalIntegral.integral_const_mul] at a b
  have e := intervalIntegral.integral_add_adjacent_intervals i0 ij
  have e' := intervalIntegral.integral_add_adjacent_intervals i0' ij'
  have p := curve_pos ht hS i
  have r0 : 0 ≤ ∫ u in (t i)..(t j), K.rate S u := intervalIntegral.integral_nonneg hij fun u hu => mul_nonneg (pos u ((ht i).trans_le hu.1)) (exp_pos _).le
  rw [div_le_div_iff₀ (curve_pos ht hs' j) (curve_pos ht hS j)]
  unfold GrowthSquaresExist.curve at p ⊢
  rw [← e, ← e']
  nlinarith [mul_le_mul_of_nonneg_right a r0, mul_le_mul_of_nonneg_left b p.le]

open Classical in
/-- **Beside growth.rst**, for a curve that bends up: from the shape `S` on `Q` is at most this, with the shares by the last time `t j` at `S`; the times that are the last count one each. -/
theorem growth_squares_far_last {K : Kind} (hK : K = .power ∨ K = .cox) (hy : Some y) (ht : ∀ i, 0 < t i) {j : ι} (hj : ∀ i, t i ≤ t j) {S s : ℝ} (hS : S ∈ K.shapes) (hs' : s ∈ K.shapes) (hs : S ≤ s) :
    sqQ y (fun i => log (GrowthSquaresExist.curve K t s i)) ≤ log (∑ i, y i * (GrowthSquaresExist.curve K t S i / GrowthSquaresExist.curve K t S j)) - 1 / 2 * log ((Finset.univ.filter fun i => t i = t j).card) := by
  have pj := curve_pos ht hs' j
  have q0 : ∀ i, 0 < GrowthSquaresExist.curve K t s i / GrowthSquaresExist.curve K t s j := fun i => div_pos (curve_pos ht hs' i) pj
  have e : (fun i => log (GrowthSquaresExist.curve K t s i)) = fun i => log (GrowthSquaresExist.curve K t s j * (GrowthSquaresExist.curve K t s i / GrowthSquaresExist.curve K t s j)) := by funext i; rw [mul_div_cancel₀ _ pj.ne']
  rw [e, sqQ_scale hy q0 pj, sqQ_curve hy q0]
  have a := log_le_log (curve_sum hy q0).1 (Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => mul_le_mul_of_nonneg_left (share_of_last hK ht hS hs' hs (hj i)) (hy.1 i))
  have c : (((Finset.univ.filter fun i => t i = t j).card : ℕ) : ℝ) ≤ ∑ i, (GrowthSquaresExist.curve K t s i / GrowthSquaresExist.curve K t s j) ^ 2 := by
    have : ∑ i ∈ Finset.univ.filter (fun i => t i = t j), (GrowthSquaresExist.curve K t s i / GrowthSquaresExist.curve K t s j) ^ 2 = ((Finset.univ.filter fun i => t i = t j).card : ℝ) := by
      rw [Finset.sum_congr rfl fun i hi => (show (GrowthSquaresExist.curve K t s i / GrowthSquaresExist.curve K t s j) ^ 2 = 1 by
        have : GrowthSquaresExist.curve K t s i = GrowthSquaresExist.curve K t s j := by unfold GrowthSquaresExist.curve; rw [(Finset.mem_filter.1 hi).2]
        rw [this, div_self pj.ne', one_pow])]
      simp
    rw [← this]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun _ _ _ => sq_nonneg _
  have m0 : (0:ℝ) < (Finset.univ.filter fun i => t i = t j).card := by exact_mod_cast Finset.card_pos.2 ⟨j, by simp⟩
  have b := log_le_log m0 c
  linarith

/-- **Beside growth.rst**, for `MusaOkumoto`: for every `σ = 1 / s` up to `S` `Q` is at most this, with the shares by the last time `t j` at `S`. -/
theorem growth_squares_near_level (hy : Some y) (ht : ∀ i, 0 < t i) {j : ι} (hj : ∀ i, t i ≤ t j) {S c : ℝ} (hc : 0 < c) (hcS : c ≤ S) :
    sqQ y (fun i => log (lam 0 (t i) c)) ≤ log (∑ i, y i) - 1 / 2 * log (∑ i, (lam 0 (t i) S / lam 0 (t j) S) ^ 2) := by
  have hS := hc.trans_le hcS
  have L : ∀ {c : ℝ}, 0 < c → ∀ i, 0 < lam 0 (t i) c := fun hc i => lam_pos (by linarith) (ht i)
  have eL : ∀ {c : ℝ}, 0 < c → ∀ i, lam 0 (t i) c = log (1 + t i / c) := fun hc i => by unfold lam; congr 1; field_simp; ring
  have pj := L hc j
  have q0 : ∀ i, 0 < lam 0 (t i) c / lam 0 (t j) c := fun i => div_pos (L hc i) pj
  have e : (fun i => log (lam 0 (t i) c)) = fun i => log (lam 0 (t j) c * (lam 0 (t i) c / lam 0 (t j) c)) := by funext i; rw [mul_div_cancel₀ _ pj.ne']
  rw [e, sqQ_scale hy q0 pj]
  refine level_top hy (fun i => div_pos (L hS i) (L hS j)) (fun i => ?_) fun i => ?_
  · have r := GrowthMusaEnd.ratio_falls (r := t i / t j) (div_pos (ht i) (ht j)) ((div_le_one (ht j)).2 (hj i)) (show t j / S ∈ Ioi (0:ℝ) from div_pos (ht j) hS) (show t j / c ∈ Ioi (0:ℝ) from div_pos (ht j) hc) (div_le_div_of_nonneg_left (ht j).le hc hcS)
    simp only at r
    have k : ∀ c : ℝ, t i / t j * (t j / c) = t i / c := fun c => by have := (ht j).ne'; field_simp
    rw [k, k, ← eL hc, ← eL hS, ← eL hc, ← eL hS] at r
    have := inv_anti₀ (div_pos (L hc j) (L hc i)) r
    rwa [inv_div, inv_div] at this
  · rw [div_le_one pj, eL hc, eL hc]
    refine log_le_log (by have := div_pos (ht i) hc; linarith) ?_
    have := div_le_div_of_nonneg_right (hj i) hc.le; linarith

/-! ## Steep curves of an InflectionS -/

/-- The part at each time after the nearest one: at least this share. -/
noncomputable def later (b d u : ℝ) : ℝ := (1 - exp (-(b * u))) / (1 + exp (-(b * d / 2)))

open Classical in
/-- The number for the time `k`, with the share `x` there: `some` of it is before (`t i < t k`), and some after. -/
noncomputable def stepAt (y t : ι → ℝ) (b : ℝ) (k : ι) (x : ℝ) : ℝ :=
  log (∑ i, if t i < t k then y i * exp (-(b * (t k - t i) / 2)) else if t k < t i then y i else y i * x) - 1 / 2 * log (∑ i, if t i < t k then 0 else if t k < t i then later b (t i - t k) (t i) ^ 2 else x ^ 2)

open Classical in
/-- The number for the last time. -/
noncomputable def stepLast (y t : ι → ℝ) (b : ℝ) (k : ι) : ℝ :=
  log (∑ i, if t i < t k then y i * min 1 (2 * exp (-(b * (t k - t i) / 2)) / (1 - exp (-(b * t k)))) else y i)

/-- With `ψ = e ^ (B μ)`, `ψ > 0`: the curve is below a half before `μ`, and more so further away. -/
lemma infl_step {B ψ u : ℝ} (hB : 0 < B) (hψ : 0 < ψ) : 1 + ψ * exp (-(B * u)) = 1 + exp (B * (log ψ / B - u)) := by
  rw [mul_sub, mul_div_cancel₀ _ hB.ne', exp_sub, exp_log hψ, exp_neg, div_eq_mul_inv]

/-- **Beside growth.rst**: a ceiling of `Q` for every curve of an `InflectionS` with `b` at least: such a curve is nearly a step, and the time `k` is the one nearest to it. At a `k` that is not the last the share there is some `x` from 0 to 1. -/
theorem growth_squares_steps (hy : Some y) (ht : ∀ i, 0 < t i) {b : ℝ} (hb : 0 < b) {p : ℝ × ℝ} (hp : p ∈ Shapes) (hbp : b ≤ p.1) :
    ∃ k, (∃ x, 0 ≤ x ∧ x ≤ 1 ∧ (∃ i, t k < t i) ∧ sqQ y (fun i => log (inflCurve t p i)) ≤ stepAt y t b k x) ∨ ((∀ i, t i ≤ t k) ∧ sqQ y (fun i => log (inflCurve t p i)) ≤ stepLast y t b k) := by
  classical
  obtain ⟨B, ψ⟩ := p
  have hB : 0 < B := hp.1
  have hψ : -1 < ψ := hp.2
  have hbB : b ≤ B := hbp
  have := ne_of hy
  have F0 : ∀ i, 0 < inflCurve t (B, ψ) i := inflCurve_pos ht hp
  -- the levels at `b` and at `B`
  have lev : ∀ u : ℝ, 0 < u → 0 < 1 - exp (-(b * u)) ∧ 1 - exp (-(b * u)) ≤ 1 - exp (-(B * u)) := fun u hu =>
    ⟨sub_pos.2 (exp_lt_one_iff.2 (by linarith [mul_pos hb hu])), sub_le_sub_left (exp_le_exp.2 (by linarith [mul_le_mul_of_nonneg_right hbB hu.le])) 1⟩
  have F1 : ∀ i, inflCurve t (B, ψ) i ≤ 1 := fun i => by
    have q := denom_pos hB hψ (ht i).le
    unfold inflCurve; rw [div_le_one q]
    have := mul_pos (show 0 < 1 + ψ by linarith) (exp_pos (-(B * t i)))
    simp only; linarith
  -- the place of the step
  obtain ⟨μ, near⟩ : ∃ μ : ℝ, (∀ i, μ < t i → ∀ d, 0 ≤ d → d / 2 ≤ t i - μ → later b d (t i) ≤ inflCurve t (B, ψ) i) ∧ (∀ i, t i < μ → 0 < ψ) ∧ (0 < ψ → μ = log ψ / B) := by
    have late : ∀ i, ∀ d, 0 ≤ d → ψ * exp (-(B * t i)) ≤ exp (-(b * d / 2)) → later b d (t i) ≤ inflCurve t (B, ψ) i := fun i d hd g => by
      have q := denom_pos hB hψ (ht i).le
      obtain ⟨l1, l2⟩ := lev _ (ht i)
      exact div_le_div₀ (l1.le.trans l2) l2 q (by linarith)
    by_cases h0 : 0 < ψ
    · refine ⟨log ψ / B, fun i hi d hd g => late i d hd ?_, fun _ _ => h0, fun _ => rfl⟩
      have := infl_step (u := t i) hB h0
      have e : ψ * exp (-(B * t i)) = exp (B * (log ψ / B - t i)) := by linarith
      rw [e, exp_le_exp]
      have a := mul_le_mul_of_nonneg_left g hB.le
      have c := mul_le_mul_of_nonneg_right hbB (show 0 ≤ d / 2 by positivity)
      linarith
    · refine ⟨0, fun i _ d hd g => late i d hd ?_, fun i hi => absurd hi (not_lt.2 (ht i).le), fun h => absurd h h0⟩
      have := mul_nonpos_of_nonpos_of_nonneg (not_lt.1 h0) (exp_pos (-(B * t i))).le
      exact this.trans (exp_pos _).le
  obtain ⟨later_ge, before_pos, place⟩ := near
  -- the nearest time
  obtain ⟨k, -, hk⟩ := Finset.exists_min_image Finset.univ (fun i => |t i - μ|) Finset.univ_nonempty
  have hk : ∀ i, |t k - μ| ≤ |t i - μ| := fun i => hk i (Finset.mem_univ i)
  -- the times before: at most this share
  have early : ∀ i, t i < t k → t i < μ ∧ (t k - t i) / 2 ≤ μ - t i := fun i hi => by
    have := hk i
    by_contra hn
    have : ¬(t i < μ ∧ (t k - t i) / 2 ≤ μ - t i) := hn
    rcases le_or_gt μ (t i) with g | g
    · rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)] at *; linarith
    · have g2 : μ - t i < (t k - t i) / 2 := by by_contra hh; exact this ⟨g, not_lt.1 hh⟩
      have a := hk i
      rw [abs_of_nonpos (by linarith : t i - μ ≤ 0)] at a
      have := le_abs_self (t k - μ); linarith
  have after : ∀ i, t k < t i → μ < t i ∧ (t i - t k) / 2 ≤ t i - μ := fun i hi => by
    have a := hk i
    have : (t i - t k) / 2 ≤ t i - μ := by
      by_contra hn
      have hn := not_le.1 hn
      rcases le_or_gt (t i) μ with g | g
      · rw [abs_of_nonpos (by linarith : t i - μ ≤ 0)] at a
        have := neg_abs_le (t k - μ); linarith
      · rw [abs_of_pos (by linarith : 0 < t i - μ)] at a
        have := neg_abs_le (t k - μ); linarith
    exact ⟨by linarith, this⟩
  have low : ∀ i, t i < t k → inflCurve t (B, ψ) i ≤ exp (-(b * (t k - t i) / 2)) := fun i hi => by
    obtain ⟨g1, g2⟩ := early i hi
    have h0 := before_pos i g1
    unfold inflCurve
    simp only
    rw [infl_step hB h0, ← place h0]
    have E := exp_pos (B * (μ - t i))
    have s1 : (1 - exp (-(B * t i))) / (1 + exp (B * (μ - t i))) ≤ 1 / exp (B * (μ - t i)) := by
      refine div_le_div₀ zero_le_one ?_ E (by linarith)
      linarith [exp_pos (-(B * t i))]
    refine s1.trans ?_
    rw [one_div, ← exp_neg, exp_le_exp]
    have a := mul_le_mul_of_nonneg_left g2 hB.le
    have c := mul_le_mul_of_nonneg_right hbB (show 0 ≤ (t k - t i) / 2 by linarith)
    linarith
  have trich : ∀ i, ¬t i < t k → ¬t k < t i → t i = t k := fun i a b => le_antisymm (not_lt.1 b) (not_lt.1 a)
  have same : ∀ i, t i = t k → inflCurve t (B, ψ) i = inflCurve t (B, ψ) k := fun i e => by unfold inflCurve; rw [e]
  refine ⟨k, ?_⟩
  by_cases hlast : ∃ i, t k < t i
  · -- not the last
    refine Or.inl ⟨inflCurve t (B, ψ) k, (F0 k).le, F1 k, hlast, ?_⟩
    rw [sqQ_curve hy F0]
    have a : ∑ i, y i * inflCurve t (B, ψ) i ≤ ∑ i, if t i < t k then y i * exp (-(b * (t k - t i) / 2)) else if t k < t i then y i else y i * inflCurve t (B, ψ) k := Finset.sum_le_sum fun i _ => by
      split_ifs with h1 h2
      · exact mul_le_mul_of_nonneg_left (low i h1) (hy.1 i)
      · exact mul_le_of_le_one_right (hy.1 i) (F1 i)
      · rw [same i (trich i h1 h2)]
    have c : (∑ i, if t i < t k then 0 else if t k < t i then later b (t i - t k) (t i) ^ 2 else inflCurve t (B, ψ) k ^ 2) ≤ ∑ i, inflCurve t (B, ψ) i ^ 2 := Finset.sum_le_sum fun i _ => by
      split_ifs with h1 h2
      · exact sq_nonneg _
      · obtain ⟨g1, g2⟩ := after i h2
        refine pow_le_pow_left₀ (div_nonneg (lev _ (ht i)).1.le (by positivity)) (later_ge i g1 _ (by linarith) g2) 2
      · rw [same i (trich i h1 h2)]
    have c0 : 0 < ∑ i, if t i < t k then 0 else if t k < t i then later b (t i - t k) (t i) ^ 2 else inflCurve t (B, ψ) k ^ 2 := by
      refine Finset.sum_pos' (fun i _ => by split_ifs <;> positivity) ⟨k, Finset.mem_univ k, ?_⟩
      simp only [lt_irrefl, ite_false]; exact pow_pos (F0 k) 2
    have := log_le_log (curve_sum hy F0).1 a
    have := log_le_log c0 c
    unfold stepAt; linarith
  · -- the last
    push Not at hlast
    refine Or.inr ⟨hlast, ?_⟩
    have pk := F0 k
    have q0 : ∀ i, 0 < inflCurve t (B, ψ) i / inflCurve t (B, ψ) k := fun i => div_pos (F0 i) pk
    have e : (fun i => log (inflCurve t (B, ψ) i)) = fun i => log (inflCurve t (B, ψ) k * (inflCurve t (B, ψ) i / inflCurve t (B, ψ) k)) := by funext i; rw [mul_div_cancel₀ _ pk.ne']
    rw [e, sqQ_scale hy q0 pk, sqQ_curve hy q0]
    have a : ∑ i, y i * (inflCurve t (B, ψ) i / inflCurve t (B, ψ) k) ≤ ∑ i, if t i < t k then y i * min 1 (2 * exp (-(b * (t k - t i) / 2)) / (1 - exp (-(b * t k)))) else y i := Finset.sum_le_sum fun i _ => by
      split_ifs with h1
      · refine mul_le_mul_of_nonneg_left (le_min ?_ ?_) (hy.1 i)
        · -- the curve rises
          rw [div_le_one pk]
          have q1 := denom_pos hB hψ (ht i).le
          have q2 := denom_pos hB hψ (ht k).le
          unfold inflCurve; simp only
          rw [div_le_div_iff₀ q1 q2]
          have e := exp_lt_exp.2 (show -(B * t k) < -(B * t i) by linarith [mul_lt_mul_of_pos_left h1 hB])
          nlinarith [mul_pos (sub_pos.2 e) (show 0 < 1 + ψ by linarith)]
        · obtain ⟨g1, g2⟩ := early i h1
          have h0 := before_pos i g1
          obtain ⟨l1, l2⟩ := lev _ (ht k)
          have L := l1.trans_le l2
          have E1 := exp_pos (B * (μ - t i))
          have E2 := exp_pos (B * (μ - t k))
          have n1 : 0 < 1 - exp (-(B * t i)) := (lev _ (ht i)).1.trans_le (lev _ (ht i)).2
          have ex : inflCurve t (B, ψ) i / inflCurve t (B, ψ) k = (1 - exp (-(B * t i))) * (1 + exp (B * (μ - t k))) / ((1 + exp (B * (μ - t i))) * (1 - exp (-(B * t k)))) := by
            unfold inflCurve; simp only
            rw [infl_step hB h0, infl_step hB h0, ← place h0]; field_simp
          rw [ex]
          -- `(1 + e^(B (μ - T))) / (1 + e^(B (μ - t))) ≤ 2 near`
          have main : 1 + exp (B * (μ - t k)) ≤ 2 * exp (-(b * (t k - t i) / 2)) * (1 + exp (B * (μ - t i))) := by
            have n0 := exp_pos (-(b * (t k - t i) / 2))
            have s1 : 1 ≤ exp (-(b * (t k - t i) / 2)) * exp (B * (μ - t i)) := by
              rw [← exp_add]; refine one_le_exp ?_
              have a := mul_le_mul_of_nonneg_left g2 hB.le
              have c := mul_le_mul_of_nonneg_right hbB (show 0 ≤ (t k - t i) / 2 by linarith)
              linarith
            have s2 : exp (B * (μ - t k)) ≤ exp (-(b * (t k - t i) / 2)) * exp (B * (μ - t i)) := by
              rw [← exp_add, exp_le_exp]
              have d : 0 ≤ (t k - t i) / 2 := by linarith
              have c := mul_le_mul_of_nonneg_right hbB d
              have c' := mul_nonneg hB.le d
              linarith
            nlinarith
          rw [div_le_div_iff₀ (by positivity) l1]
          have m1 : (1 - exp (-(B * t i))) * (1 + exp (B * (μ - t k))) ≤ 2 * exp (-(b * (t k - t i) / 2)) * (1 + exp (B * (μ - t i))) := by
            refine le_trans ?_ main
            exact mul_le_of_le_one_left (by positivity) (by linarith [exp_pos (-(B * t i))])
          calc _ ≤ 2 * exp (-(b * (t k - t i) / 2)) * (1 + exp (B * (μ - t i))) * (1 - exp (-(b * t k))) := mul_le_mul_of_nonneg_right m1 l1.le
            _ ≤ 2 * exp (-(b * (t k - t i) / 2)) * (1 + exp (B * (μ - t i))) * (1 - exp (-(B * t k))) := mul_le_mul_of_nonneg_left l2 (by positivity)
            _ = _ := by ring
      · rw [same i (le_antisymm (hlast i) (not_lt.1 h1)), div_self pk.ne', mul_one]
    have c : 1 ≤ ∑ i, (inflCurve t (B, ψ) i / inflCurve t (B, ψ) k) ^ 2 := by
      have := Finset.single_le_sum (f := fun i => (inflCurve t (B, ψ) i / inflCurve t (B, ψ) k) ^ 2) (fun i _ => sq_nonneg _) (Finset.mem_univ k)
      rwa [div_self pk.ne', one_pow] at this
    have a' := log_le_log (curve_sum hy q0).1 a
    have := log_nonneg c
    unfold stepLast; linarith

/-- The best share in `stepAt` for the times that are all different, as the code has it: with `R` the parts of the other times and `W` their squares, `log (R + v x) - log (W + x ²) / 2` is highest over `x ≥ 0` at `v W / R`, and rises up to there. -/
theorem growth_squares_best_share {R W v x : ℝ} (hR : 0 < R) (hW : 0 < W) (hv : 0 ≤ v) (h0 : 0 ≤ x) (h1 : x ≤ 1) : log (R + v * x) - 1 / 2 * log (W + x ^ 2) ≤ log (R + v * min 1 (v * W / R)) - 1 / 2 * log (W + min 1 (v * W / R) ^ 2) := by
  set m := min 1 (v * W / R) with hm
  have m0 : 0 ≤ m := le_min zero_le_one (by positivity)
  have p1 : 0 < R + v * x := by positivity
  have p2 : 0 < R + v * m := by positivity
  have q1 : 0 < W + x ^ 2 := by positivity
  have q2 : 0 < W + m ^ 2 := by positivity
  -- squared
  have key : (R + v * x) ^ 2 * (W + m ^ 2) ≤ (R + v * m) ^ 2 * (W + x ^ 2) := by
    have id : (R + v * m) ^ 2 * (W + x ^ 2) - (R + v * x) ^ 2 * (W + m ^ 2) = (x - m) * ((R ^ 2 - v ^ 2 * W) * (x + m) + 2 * R * v * (x * m - W)) := by ring
    rcases le_total 1 (v * W / R) with g | g
    · have e : m = 1 := min_eq_left g
      have g' : R ≤ v * W := by rwa [le_div_iff₀ hR, one_mul] at g
      have : 0 ≤ (x - m) * ((R ^ 2 - v ^ 2 * W) * (x + m) + 2 * R * v * (x * m - W)) := by
        rw [e]
        refine mul_nonneg_of_nonpos_of_nonpos (by linarith) ?_
        have v0 : 0 < v := by
          rcases hv.eq_or_lt with z | l
          · rw [← z] at g'; linarith
          · exact l
        -- in `x` it is linear; at 0 and at 1 it is not above 0
        have a0 : R ^ 2 - v ^ 2 * W - 2 * R * v * W ≤ 0 := by nlinarith [mul_le_mul_of_nonneg_left g' hR.le, mul_pos hR (mul_pos v0 hW), mul_nonneg (mul_nonneg hv hv) hW.le]
        have a1 : 2 * (R ^ 2 - v ^ 2 * W) + 2 * R * v * (1 - W) ≤ 0 := by nlinarith [mul_le_mul_of_nonneg_left g' hR.le, mul_le_mul_of_nonneg_left g' hv]
        have : (R ^ 2 - v ^ 2 * W) * (x + 1) + 2 * R * v * (x * 1 - W) = (1 - x) * (R ^ 2 - v ^ 2 * W - 2 * R * v * W) + x * (2 * (R ^ 2 - v ^ 2 * W) + 2 * R * v * (1 - W)) := by ring
        rw [this]
        have := mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.2 h1) a0
        have := mul_nonpos_of_nonneg_of_nonpos h0 a1
        linarith
      linarith
    · have e : m * R = v * W := by rw [hm, min_eq_right g, div_mul_cancel₀ _ hR.ne']
      have : (x - m) * ((R ^ 2 - v ^ 2 * W) * (x + m) + 2 * R * v * (x * m - W)) = (x - m) ^ 2 * (R ^ 2 + v ^ 2 * W) := by
        have : v * W = m * R := e.symm
        have k : (R ^ 2 - v ^ 2 * W) * (x + m) + 2 * R * v * (x * m - W) - (x - m) * (R ^ 2 + v ^ 2 * W) = 2 * (R * (m * R - v * W) + v * x * (m * R - v * W)) := by ring
        rw [this, sub_self, mul_zero, mul_zero, add_zero, mul_zero] at k
        have k : (R ^ 2 - v ^ 2 * W) * (x + m) + 2 * R * v * (x * m - W) = (x - m) * (R ^ 2 + v ^ 2 * W) := by linarith
        rw [k]; ring
      have : 0 ≤ (x - m) ^ 2 * (R ^ 2 + v ^ 2 * W) := by positivity
      linarith
  have l := log_le_log (by positivity) key
  rw [log_mul (by positivity) q2.ne', log_mul (by positivity) q1.ne', log_pow, log_pow] at l
  push_cast at l; linarith

/-- **Beside growth.rst**, for an `InflectionS` in the late chart: with the times over the last one and `m ≥ b + M`, `Q` is at most that of the exponentially rising rate plus `log (1 + e ^ (-M))`. -/
theorem growth_squares_late_tail (hy : Some y) (ht : ∀ i, 0 < t i) (h1 : ∀ i, t i ≤ 1) {b m M : ℝ} (hb : 0 ≤ b) (hm : b + M ≤ m) :
    sqQ y (fun i => log (ee b (t i)) - LL b m 0 - LL b m (t i)) ≤ sqQ y (fun i => log (ee b (t i))) + log (1 + exp (-M)) := by
  set q : ι → ℝ := fun i => (1 + exp (b * t i - m))⁻¹ with hq
  set w := (exp m * (1 + exp m))⁻¹ with hw
  have w0 : 0 < w := by positivity
  have q0 : ∀ i, 0 < q i := fun i => by positivity
  have E := fun i => ee_pos b (ht i)
  have g0 := fun i => mul_pos (E i) (q0 i)
  have e : (fun i => log (ee b (t i)) - LL b m 0 - LL b m (t i)) = fun i => log (w * (ee b (t i) * q i)) := by
    funext i
    have a : exp (b * t i) + exp m = exp m * (1 + exp (b * t i - m)) := by rw [mul_add, ← exp_add]; ring_nf
    have p : 0 < 1 + exp (b * t i - m) := by positivity
    have p' : 0 < 1 + exp m := by positivity
    unfold LL
    rw [mul_zero, exp_zero, a, hw, hq, log_mul w0.ne' (mul_pos (E i) (q0 i)).ne', log_mul (E i).ne' (q0 i).ne', log_inv, log_inv, log_mul (exp_pos m).ne' p.ne', log_mul (exp_pos m).ne' p'.ne']
    ring
  rw [e, sqQ_scale hy g0 w0, sqQ_curve hy g0, sqQ_curve hy E]
  have F := exp_pos (-M)
  have q1 : ∀ i, q i ≤ 1 := fun i => inv_le_one_of_one_le₀ (by linarith [exp_pos (b * t i - m)])
  have q2 : ∀ i, (1 + exp (-M))⁻¹ ≤ q i := fun i => inv_anti₀ (by positivity) (by
    have := exp_le_exp.2 (show b * t i - m ≤ -M by nlinarith [mul_le_mul_of_nonneg_left (h1 i) hb]); linarith)
  have a := log_le_log (curve_sum hy g0).1 (Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => mul_le_mul_of_nonneg_left (mul_le_of_le_one_right (E i).le (q1 i)) (hy.1 i))
  have s0 := (curve_sum hy E).2
  have r0 : 0 < (1 + exp (-M))⁻¹ := by positivity
  have b' : (1 + exp (-M))⁻¹ ^ 2 * ∑ i, ee b (t i) ^ 2 ≤ ∑ i, (ee b (t i) * q i) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_pow, mul_comm]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ r0.le (q2 i) 2) (sq_nonneg _)
  have c := log_le_log (by positivity) b'
  rw [log_mul (by positivity) s0.ne', log_pow, log_inv] at c
  push_cast at c; linarith

/-- **Beside growth.rst**, for an `InflectionS` in the early chart: where `σ ≥ S` and `β ≤ β₁`, `Q` is at most this, with the shares at `β₁` and `S`. (`cc β₁ u / ss β₁ u` is `√β₁ coth(√β₁ u)`.) -/
theorem growth_squares_early_tail (hy : Some y) (ht : ∀ i, 0 < t i) {β β₁ τ S : ℝ} (hβ : 0 ≤ β) (hβ₁ : β ≤ β₁) (hS : 0 < S) (hτ : S ≤ τ) :
    sqQ y (fun i => log (GrowthInflectionCurve.ss β (t i)) - log (GrowthInflectionCurve.yy β τ (t i))) ≤ log (∑ i, y i) - 1 / 2 * log (∑ i, (1 / (1 + GrowthInflectionCurve.cc β₁ (t i) / GrowthInflectionCurve.ss β₁ (t i) / S)) ^ 2) := by
  have τ0 := hS.trans_le hτ
  set c := fun i => GrowthInflectionCurve.cc β (t i) / GrowthInflectionCurve.ss β (t i) with hc
  set c₁ := fun i => GrowthInflectionCurve.cc β₁ (t i) / GrowthInflectionCurve.ss β₁ (t i) with hc₁
  have s0 := fun i => GrowthInflectionCurve.ss_pos β (ht i)
  have c0 : ∀ i, 0 < c i := fun i => div_pos (one_pos.trans_le (GrowthInflectionCurve.one_le_cc β (t i))) (s0 i)
  have cc1 : ∀ i, c i ≤ c₁ i := fun i => GrowthInflectionBeyond.coth_mono hβ hβ₁ (ht i)
  have q0 : ∀ i, 0 < 1 / (1 + c i / τ) := fun i => by have := div_pos (c0 i) τ0; positivity
  have e : (fun i => log (GrowthInflectionCurve.ss β (t i)) - log (GrowthInflectionCurve.yy β τ (t i))) = fun i => log (1 / τ * (1 / (1 + c i / τ))) := by
    funext i
    have y0 := GrowthInflectionCurve.yy_pos (β := β) τ0.le (ht i).le
    rw [← log_div (s0 i).ne' y0.ne']
    congr 1
    have := (s0 i).ne'
    simp only [hc]
    have d : 1 + GrowthInflectionCurve.cc β (t i) / GrowthInflectionCurve.ss β (t i) / τ = GrowthInflectionCurve.yy β τ (t i) / (τ * GrowthInflectionCurve.ss β (t i)) := by
      unfold GrowthInflectionCurve.yy; field_simp; ring
    rw [d]
    have := y0.ne'; have := τ0.ne'
    field_simp
  rw [e, sqQ_scale hy q0 (by positivity)]
  refine level_top hy (fun i => ?_) (fun i => ?_) fun i => ?_
  · have := div_pos ((c0 i).trans_le (cc1 i)) hS
    show 0 < 1 / (1 + c₁ i / S); positivity
  · refine one_div_le_one_div_of_le (by have := div_pos (c0 i) τ0; linarith) ?_
    have := div_le_div₀ ((c0 i).trans_le (cc1 i)).le (cc1 i) hS hτ
    show 1 + c i / τ ≤ 1 + c₁ i / S; linarith
  · rw [div_le_one (by have := div_pos (c0 i) τ0; linarith)]; have := div_pos (c0 i) τ0; linarith

#print axioms growth_squares_late_tail
#print axioms growth_squares_early_tail
#print axioms growth_squares_far_level
#print axioms growth_squares_far_last
#print axioms growth_squares_near_level
#print axioms growth_squares_steps
#print axioms growth_squares_best_share

end Surpyval.GrowthSquaresBeyond
