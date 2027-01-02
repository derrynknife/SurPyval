import SurpyvalProofs.OffsetChartRows
import SurpyvalProofs.OffsetNoLimit
import SurpyvalProofs.OffsetBest
import SurpyvalProofs.FirstPageMembers

/-!
# When there is a best Weibull with an offset, for rows whose density cannot run off

The step behind Theorem 12 of `docs/proofs/other_measures.rst` (a Weibull with an offset, fitted by `how="MPS"`), said of the log-likelihood of any rows of its kind. `MeasureOffsetSpacings.lean`
has the product of spacings, which is the log-likelihood of such rows.

The rows: failures at known ages, units still running, units found failed by an age and units that failed between two, each watched from the start and in a window without an end. `t0` is the
first age by which some unit is known to have failed. The rows that this file is about have (`Held`)

* a unit known to have failed by `t0`, though not at the known age `t0`: each failure at a known age is later;
* a unit known to have lived to the last of the known ages of failure, or longer;
* a unit known to have failed between two ages `p < q` that are both later than `t0`.

`held_inside`: the Weibulls with a log-likelihood above a number, with their offsets, and the Gumbels, are in a closed and bounded part of the far chart. `held_best_iff`: so there is a best
Weibull with an offset below `t0` exactly if some such Weibull is no worse than every Gumbel, which is what the family tends to as the offset falls without bound.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffset

open FirstPageMembers

/-- A unit known to have lived to the age `T`: it was still running then, or failed between `T` and a later age. -/
def LivedTo (T : ℝ) (row : OffsetRow) : Prop := row.seen = .running T ∨ ∃ b, row.seen = .failedBetween T b

/-- The rows of this file. -/
structure Held (rows : List OffsetRow) (t0 : ℝ) : Prop where
  data : OffsetData rows t0
  start : ∀ row ∈ rows, row.l = ⊥
  later : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → t0 < x
  known : ∃ row ∈ rows, row.knownBy = t0
  last : (∃ row ∈ rows, ∃ x, row.seen = .failedAt x) → ∃ row ∈ rows, ∃ T, LivedTo T row ∧ ∀ row' ∈ rows, ∀ x, row'.seen = .failedAt x → x ≤ T
  between : ∃ row ∈ rows, ∃ p q, row.seen = .failedBetween p q ∧ t0 < p

variable {rows : List OffsetRow} {t0 : ℝ}

/-! ## The place of an age in the far chart -/

lemma farAge_zero (s : ℝ) : farAge s 0 = 0 := by unfold farAge; split_ifs <;> simp

lemma farAge_ge {s d : ℝ} (hs : 0 ≤ s) (hd : 0 ≤ d) : d / (1 + s * d) ≤ farAge s d := by
  unfold farAge
  rcases hs.eq_or_lt with rfl | hs
  · simp
  · rw [ite_eq_right hs.ne', le_div_iff₀ hs]
    have h1 : 0 < 1 + s * d := by positivity
    have := one_sub_inv_le_log_of_pos h1
    have e : d / (1 + s * d) * s = 1 - (1 + s * d)⁻¹ := by field_simp; ring
    linarith

lemma farAge_le {s d : ℝ} (hs : 0 ≤ s) (hd : 0 ≤ d) : farAge s d ≤ d := by
  unfold farAge
  rcases hs.eq_or_lt with rfl | hs
  · simp
  · rw [ite_eq_right hs.ne', div_le_iff₀ hs]
    have := log_le_sub_one_of_pos (show 0 < 1 + s * d by positivity)
    linarith

lemma farCum_later {s a b t : ℝ} (hs : 0 ≤ s) (ht : t0 ≤ t) : farCum t0 s a b t = exp (a + b * farAge s (t - t0)) := by
  unfold farCum
  rw [ite_eq_left (by have := mul_nonneg hs (sub_nonneg.mpr ht); linarith)]

lemma farCum_nonneg (s a b t : ℝ) : 0 ≤ farCum t0 s a b t := by unfold farCum; split_ifs <;> positivity

/-! ## How much each row can add -/

variable {s a b : ℝ}

/-- What a row adds at most, where `W` is the way from `t0` to the last known age of failure. -/
noncomputable def most (t0 W : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * (log W - log (x - t0) - 1)
  | _ => 0

/-- The weight of the failures at known ages. -/
def tieWeight (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt _ => row.n
  | _ => 0

lemma log_chance_nonpos {u v : ℝ} (hu : 0 ≤ u) (huv : u ≤ v) : log (exp (-u) - exp (-v)) ≤ 0 := by
  have h1 : exp (-u) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  have h2 := exp_pos (-v)
  have h3 : exp (-v) ≤ exp (-u) := exp_le_exp.mpr (by linarith)
  exact log_nonpos (by linarith) (by linarith)

lemma farCum_mono (hs : 0 ≤ s) (hb : 0 < b) {t t' : ℝ} (h : t ≤ t') : farCum t0 s a b t ≤ farCum t0 s a b t' := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  by_cases k : 0 < 1 + s * (t - t0)
  · have k' : 0 < 1 + s * (t' - t0) := by have := mul_le_mul_of_nonneg_left (sub_le_sub_right h.le t0) hs; linarith
    unfold farCum
    rw [ite_eq_left k, ite_eq_left k']
    have := mul_lt_mul_of_pos_left (farAge_lt hs k (sub_lt_sub_right h t0)) hb
    exact exp_le_exp.mpr (by linarith)
  · have : farCum t0 s a b t = 0 := by unfold farCum; rw [ite_eq_right k]
    rw [this]; exact farCum_nonneg _ _ _ _


lemma farCum_lt (hs : 0 ≤ s) (hb : 0 < b) {t t' : ℝ} (h : t < t') (ht : t0 ≤ t') : farCum t0 s a b t < farCum t0 s a b t' := by
  have k' : 0 < 1 + s * (t' - t0) := by have := mul_nonneg hs (sub_nonneg.mpr ht); linarith
  unfold farCum
  rw [ite_eq_left k']
  split_ifs with k
  · have := mul_lt_mul_of_pos_left (farAge_lt hs k (sub_lt_sub_right h t0)) hb
    exact exp_lt_exp.mpr (by linarith)
  · exact exp_pos _

/-- What a row adds in the far chart. -/
noncomputable def adds (t0 s a b : ℝ) (row : OffsetRow) : ℝ := row.value (farHaz t0 s a b) (since (farCum t0 s a b) row.l)

lemma adds_most {row : OffsetRow} (hn : 0 < row.n) (hlegal : row.Legal) (hl : row.l = ⊥) (hs : 0 ≤ s) (hb : 0 < b) {W : ℝ}
    (hW : ∀ x, row.seen = .failedAt x → t0 < x ∧ b * farAge s (x - t0) ≤ W) : adds t0 s a b row ≤ most t0 W row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  have hn : 0 < n := hn
  have hl2 := hlegal.2
  unfold adds OffsetRow.value most
  cases seen with
  | failedAt x =>
    obtain ⟨hx, hW⟩ := hW x rfl
    have d0 : 0 < x - t0 := sub_pos.mpr hx
    have k0 : 0 < 1 + s * (x - t0) := by positivity
    simp only [since, entryHaz, sub_zero]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    rw [farCum_later hs hx.le, farHaz]
    set z := a + b * farAge s (x - t0) with hz
    have e1 := add_one_le_exp z
    have k1 := mul_le_mul_of_nonneg_left (farAge_ge hs d0.le) hb.le
    have k2 : b / (1 + s * (x - t0)) ≤ W / (x - t0) := by
      rw [le_div_iff₀ d0]
      calc b / (1 + s * (x - t0)) * (x - t0) = b * ((x - t0) / (1 + s * (x - t0))) := by ring
        _ ≤ W := k1.trans hW
    have W0 : 0 < W := by
      have := (div_pos hb k0).trans_le k2
      exact (div_pos_iff_of_pos_right d0).mp this
    have k3 := log_le_log (div_pos hb k0) k2
    rw [log_div hb.ne' k0.ne', log_div W0.ne' d0.ne'] at k3
    linarith
  | running x =>
    simp only [since, entryHaz, sub_zero]
    have := farCum_nonneg (t0 := t0) s a b x
    nlinarith
  | failedBy x =>
    simp only [since, entryHaz, sub_zero]
    have := log_chance_nonpos le_rfl (farCum_nonneg (t0 := t0) s a b x)
    rw [neg_zero, exp_zero] at this
    exact mul_nonpos_of_nonneg_of_nonpos hn.le this
  | failedBetween x y =>
    simp only [since, entryHaz, sub_zero]
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_chance_nonpos (farCum_nonneg _ _ _ _) (farCum_mono hs hb hl2.2.1.le))

/-- A unit known to have failed by `t0`, but not at the known age `t0`. -/
lemma adds_known {row : OffsetRow} (hlegal : row.Legal) (hl : row.l = ⊥) (hr : row.r = ⊤) (hs : 0 ≤ s) (hb : 0 < b) (hk : row.knownBy = t0) (hx : row.seen ≠ .failedAt t0) (W : ℝ) :
    adds t0 s a b row ≤ most t0 W row - row.n * max (-a) 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  obtain rfl : r = ⊤ := hr
  have hn : 0 < n := hlegal.1
  have hl2 := hlegal.2
  have c0 : farCum t0 s a b t0 = exp a := by rw [farCum_later hs le_rfl, sub_self, farAge_zero, mul_zero, add_zero]
  have key : ∀ u, 0 ≤ u → u < exp a → log (exp (-u) - exp (-exp a)) ≤ -max (-a) 0 := by
    intro u hu hua
    have h1 : exp (-u) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have h2 : exp (-exp a) < exp (-u) := exp_lt_exp.mpr (by linarith)
    have h3 := add_one_le_exp (-exp a)
    have h4 : log (exp (-u) - exp (-exp a)) ≤ log (exp a) := log_le_log (by linarith) (by linarith)
    rw [log_exp] at h4
    have h5 := log_chance_nonpos hu hua.le
    rcases max_cases (-a) 0 with ⟨k, -⟩ | ⟨k, -⟩ <;> rw [k] <;> linarith
  unfold adds OffsetRow.value most
  cases seen with
  | failedAt x => exact absurd (by rw [WithTop.coe_injective hk]) hx
  | running x => exact absurd hk (by simp [OffsetRow.knownBy])
  | failedBy x =>
    obtain rfl : x = t0 := WithTop.coe_injective hk
    simp only [since, entryHaz, sub_zero, c0]
    have := mul_le_mul_of_nonneg_left (key 0 le_rfl (exp_pos a)) hn.le
    rw [neg_zero, exp_zero] at this
    linarith
  | failedBetween u x =>
    obtain rfl : x = t0 := WithTop.coe_injective hk
    simp only [since, entryHaz, sub_zero, c0]
    have := mul_le_mul_of_nonneg_left (key _ (farCum_nonneg _ _ _ _) (c0 ▸ farCum_lt hs hb hl2.2.1 le_rfl)) hn.le
    linarith

/-- A unit known to have lived to `T`. -/
lemma adds_lived {row : OffsetRow} (hlegal : row.Legal) (hl : row.l = ⊥) (hs : 0 ≤ s) (hb : 0 < b) {T : ℝ} (hT : t0 ≤ T) (h : LivedTo T row) (W : ℝ) :
    adds t0 s a b row ≤ most t0 W row - row.n * exp (a + b * farAge s (T - t0)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  have hn : 0 < n := hlegal.1
  have hl2 := hlegal.2
  unfold adds OffsetRow.value most
  rcases h with h | ⟨q, h⟩
  · obtain rfl : seen = .running T := h
    simp only [since, entryHaz, sub_zero]
    rw [farCum_later hs hT]; linarith
  · obtain rfl : seen = .failedBetween T q := h
    simp only [since, entryHaz, sub_zero]
    have k := farCum_lt (a := a) hs hb hl2.2.1 (hT.trans hl2.2.1.le)
    rw [farCum_later hs hT] at k ⊢
    have h2 : exp (-farCum t0 s a b q) < exp (-exp (a + b * farAge s (T - t0))) := exp_lt_exp.mpr (by linarith)
    have h3 := log_le_log (sub_pos.mpr h2) (sub_le_self _ (exp_pos (-farCum t0 s a b q)).le)
    rw [log_exp] at h3
    have := mul_le_mul_of_nonneg_left h3 hn.le
    linarith

lemma most_split (W : ℝ) (rows : List OffsetRow) : (rows.map (most t0 W)).sum = (rows.map tieWeight).sum * log W + (rows.map (most t0 1)).sum := by
  rw [← List.sum_map_mul_right, ← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  unfold most tieWeight
  split
  · rw [log_one]; ring
  · ring

/-- The chance between two places is at most the way between them. -/
lemma chance_le_way {u v : ℝ} (h : u ≤ v) : exp (-exp u) - exp (-exp v) ≤ v - u := by
  have b : ∀ z ∈ Icc u v, ‖smallest.φ z‖ ≤ 1 := fun z _ => by
    rw [norm_eq_abs, abs_of_pos (smallest.φ_pos z)]
    have := add_one_le_exp z
    exact exp_le_one_iff.mpr (show z - exp z ≤ 0 by linarith)
  have k := (convex_Icc u v).norm_image_sub_le_of_norm_hasDerivWithin_le (fun z _ => (smallest.hasDeriv_F z).hasDerivWithinAt) b (left_mem_Icc.mpr h) (right_mem_Icc.mpr h)
  rw [norm_eq_abs, norm_eq_abs, one_mul, abs_of_nonneg (sub_nonneg.mpr h)] at k
  have k2 := (le_abs_self _).trans k
  have e : smallest.F v - smallest.F u = exp (-exp u) - exp (-exp v) := by show (1 - exp (-exp v)) - (1 - exp (-exp u)) = _; ring
  linarith

/-- What holds the shape and the offset: the place `z` of the age `p` is at most `C`, that of `t0` at least `-M`, and those of `p` and `q` are `κ` apart. -/
lemma chart_bounds {p q κ C M : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (dp : 0 < p - t0) (hpq : p < q) (κ0 : 0 < κ) (aM : -M ≤ a) (zp' : a + b * farAge s (p - t0) ≤ C)
    (way : κ ≤ exp (-exp (a + b * farAge s (p - t0))) - exp (-exp (a + b * farAge s (q - t0)))) :
    s ≤ exp ((C + M) * log ((q - t0) / (p - t0)) / κ) / (p - t0) ∧ |a| ≤ max M C ∧ κ / (q - t0) ≤ b ∧
      b ≤ (C + M) * (1 + exp ((C + M) * log ((q - t0) / (p - t0)) / κ) / (p - t0) * (p - t0)) / (p - t0) := by
  set Yp := farAge s (p - t0) with hYp
  set Yq := farAge s (q - t0) with hYq
  set R := log ((q - t0) / (p - t0)) with hR
  set S := exp ((C + M) * R / κ) / (p - t0) with hS
  have dq : 0 < q - t0 := by linarith
  have w1 : 0 < 1 + s * (p - t0) := by positivity
  have w2 : 0 < 1 + s * (q - t0) := by positivity
  have Yp0 : 0 < Yp := lt_of_lt_of_le (div_pos dp w1) (farAge_ge hs dp.le)
  have Ypq : Yp < Yq := farAge_lt hs w1 (by linarith)
  have step : κ ≤ b * (Yq - Yp) := by
    have h1 := chance_le_way (show a + b * Yp ≤ a + b * Yq by have := mul_lt_mul_of_pos_left Ypq hb; linarith)
    linarith
  have bY : b * Yp ≤ C + M := by linarith
  have bY0 : 0 < b * Yp := mul_pos hb Yp0
  have sS : s ≤ S := by
    rcases hs.eq_or_lt with h0 | hs
    · rw [← h0]; exact (div_pos (exp_pos _) dp).le
    have e1 : s * Yp = log (1 + s * (p - t0)) := by rw [hYp, farAge, ite_eq_right hs.ne']; field_simp
    have e2 : s * Yq = log (1 + s * (q - t0)) := by rw [hYq, farAge, ite_eq_right hs.ne']; field_simp
    have e3 : s * Yq - s * Yp ≤ R := by
      rw [e1, e2, ← log_div w2.ne' w1.ne']
      refine log_le_log (div_pos w2 w1) ?_
      rw [div_le_div_iff₀ w1 dp]
      have : (1 + s * (q - t0)) * (p - t0) = (p - t0) + s * (q - t0) * (p - t0) := by ring
      rw [this]
      have : (q - t0) * (1 + s * (p - t0)) = (q - t0) + s * (q - t0) * (p - t0) := by ring
      rw [this]; linarith
    have e4 : κ * (s * Yp) ≤ (C + M) * R := by
      have h1 : κ * (s * Yp) ≤ b * (Yq - Yp) * (s * Yp) := mul_le_mul_of_nonneg_right step (mul_pos hs Yp0).le
      have h2 : b * (Yq - Yp) * (s * Yp) = b * Yp * (s * Yq - s * Yp) := by ring
      rw [h2] at h1
      exact h1.trans (mul_le_mul bY e3 (by have := mul_lt_mul_of_pos_left Ypq hs; linarith) (by linarith))
    have e5 : log (1 + s * (p - t0)) ≤ (C + M) * R / κ := by rw [← e1, le_div_iff₀ κ0]; linarith
    have e6 := (log_le_iff_le_exp w1).mp e5
    rw [hS, le_div_iff₀ dp]; linarith
  refine ⟨sS, abs_le.mpr ⟨by linarith [le_max_left M C], by linarith [le_max_right M C]⟩, ?_, ?_⟩
  · rw [div_le_iff₀ dq]
    have h1 := mul_le_mul_of_nonneg_left (farAge_le hs dq.le) hb.le
    have h2 : b * (Yq - Yp) = b * Yq - b * Yp := by ring
    rw [h2] at step
    linarith
  · rw [le_div_iff₀ dp]
    have h1 := (mul_le_mul_of_nonneg_left (farAge_ge hs dp.le) hb.le).trans bY
    rw [← mul_div_assoc, div_le_iff₀ w1] at h1
    refine h1.trans (mul_le_mul_of_nonneg_left ?_ (by linarith))
    have := mul_le_mul_of_nonneg_right sS dp.le
    linarith

/-- **The Weibulls with an offset, and the Gumbels, above a number are in a closed and bounded part of the far chart.** The offset is `t0 - 1 / s`, so it stays away from `t0`. -/
theorem held_inside (H : Held rows t0) (c : ℝ) : ∃ S A B0 B1 : ℝ, 0 < B0 ∧
    ∀ s a b, 0 ≤ s → 0 < b → c ≤ farLogLik rows t0 s a b → s ≤ S ∧ |a| ≤ A ∧ B0 ≤ b ∧ b ≤ B1 := by
  have hn : ∀ row ∈ rows, 0 < row.n := fun row hr => (H.data.legal row hr).1
  obtain ⟨rp, hrp, p, q, ep, hp⟩ := H.between
  obtain ⟨r0, hr0, e0⟩ := H.known
  have hpq : p < q := by have := (H.data.legal rp hrp).2; rw [ep] at this; exact this.2.1
  -- a unit that lived to an age after `t0` at which, or before which, each known age of failure is
  obtain ⟨rT, hrT, T, eT, hT, ties⟩ : ∃ rT ∈ rows, ∃ T, LivedTo T rT ∧ t0 < T ∧ ∀ row' ∈ rows, ∀ x, row'.seen = .failedAt x → x ≤ T := by
    by_cases k : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x
    · obtain ⟨rT, hrT, T, eT, ties⟩ := H.last k
      obtain ⟨row, hr, x, e⟩ := k
      exact ⟨rT, hrT, T, eT, (H.later row hr x e).trans_le (ties row hr x e), ties⟩
    · push Not at k
      exact ⟨rp, hrp, p, Or.inr ⟨q, ep⟩, hp, fun row hr x e => absurd e (k row hr x)⟩
  set N := (rows.map tieWeight).sum with hN
  set K := (rows.map (most t0 1)).sum with hK
  have N0 : 0 ≤ N := List.sum_nonneg fun y hy => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    unfold tieWeight
    split
    · exact (hn row hr).le
    · exact le_rfl
  set m := min r0.n rT.n with hm
  have m0 : 0 < m := lt_min (hn _ hr0) (hn _ hrT)
  set k := 4 * (N + 1) / m with hk
  have k0 : 0 < k := by positivity
  set M := 4 * (N * log k + K - c) / m with hM
  set P := c - (N * log M + K) with hP
  set κ := exp (P / rp.n) with hκ
  have κ0 : 0 < κ := exp_pos _
  set C := -(P / rp.n) with hC
  have dp : 0 < p - t0 := sub_pos.mpr hp
  have dq : 0 < q - t0 := by linarith
  refine ⟨exp ((C + M) * log ((q - t0) / (p - t0)) / κ) / (p - t0), max M C, κ / (q - t0),
    (C + M) * (1 + exp ((C + M) * log ((q - t0) / (p - t0)) / κ) / (p - t0) * (p - t0)) / (p - t0), by positivity, fun s a b hs hb hc => ?_⟩
  -- how high the sum can be
  set W := b * farAge s (T - t0) with hW
  have dT : 0 < T - t0 := sub_pos.mpr hT
  have W0 : 0 < W := mul_pos hb (lt_of_lt_of_le (by positivity) (farAge_ge hs dT.le))
  have each : ∀ row ∈ rows, adds t0 s a b row ≤ most t0 W row := fun row hr =>
    adds_most (hn row hr) (H.data.legal row hr) (H.start row hr) hs hb fun x e => by
      have hx := H.later row hr x e
      refine ⟨hx, mul_le_mul_of_nonneg_left ?_ hb.le⟩
      rcases (ties row hr x e).eq_or_lt with rfl | h
      · exact le_rfl
      · exact (farAge_lt hs (by have := mul_nonneg hs (sub_nonneg.mpr hx.le); linarith) (sub_lt_sub_right h t0)).le
  have total : farLogLik rows t0 s a b = (rows.map (adds t0 s a b)).sum := rfl
  rw [total] at hc
  set Am := max (-a) 0 with hAm
  set E := exp (a + W) with hE
  have b1 := hc.trans (sum_le_less each hr0 (adds_known (H.data.legal r0 hr0) (H.start r0 hr0) (H.data.noEnd r0 hr0) hs hb e0 (fun e => (H.later r0 hr0 t0 e).false) W))
  have b2 := hc.trans (sum_le_less each hrT (adds_lived (H.data.legal rT hrT) (H.start rT hrT) hs hb hT.le eT W))
  rw [most_split, ← hN, ← hK] at b1 b2
  have Am0 : 0 ≤ Am := le_max_right _ _
  have E0 : 0 < E := exp_pos _
  have b3 : m * Am ≤ r0.n * Am := mul_le_mul_of_nonneg_right (min_le_left _ _) Am0
  have b4 : m * E ≤ rT.n * E := mul_le_mul_of_nonneg_right (min_le_right _ _) E0.le
  have WE : W ≤ Am + E := by
    have h1 := add_one_le_exp (a + W)
    have h2 := le_max_left (-a) 0
    linarith
  have lW : N * log W ≤ m / 4 * (Am + E) + N * log k := by
    have h1 := log_le_sub_one_of_pos (div_pos W0 k0)
    rw [log_div W0.ne' k0.ne'] at h1
    have h2 : N * (W / k) ≤ m / 4 * W := by
      rw [hk]
      have : N * (W / (4 * (N + 1) / m)) = m / 4 * W * (N / (N + 1)) := by field_simp
      rw [this]
      exact mul_le_of_le_one_right (by positivity) ((div_le_one (by linarith)).mpr (by linarith))
    have h3 := mul_le_mul_of_nonneg_left h1 N0
    have h4 := mul_le_mul_of_nonneg_left WE (show 0 ≤ m / 4 by positivity)
    nlinarith
  have small : Am + E ≤ M := by
    rw [hM, le_div_iff₀ m0]; nlinarith
  -- so the row between `p` and `q` is not far down
  have lM : N * log W ≤ N * log M := mul_le_mul_of_nonneg_left (log_le_log W0 (WE.trans small)) N0
  have b5 : P ≤ adds t0 s a b rp := by
    have h1 := sum_le_less each hrp (e := most t0 W rp - adds t0 s a b rp) (by linarith)
    rw [most_split, ← hN, ← hK] at h1
    have h2 : most t0 W rp = 0 := by unfold most; rw [ep]
    rw [h2] at h1
    linarith
  have way : κ ≤ exp (-exp (a + b * farAge s (p - t0))) - exp (-exp (a + b * farAge s (q - t0))) := by
    have lt := farCum_lt (t0 := t0) (a := a) hs hb hpq (by linarith)
    have e : adds t0 s a b rp = rp.n * log (exp (-farCum t0 s a b p) - exp (-farCum t0 s a b q)) := by
      unfold adds OffsetRow.value
      rw [ep, H.start rp hrp]; simp [since, entryHaz]
    rw [e, ← div_le_iff₀' (hn _ hrp), le_log_iff_exp_le (sub_pos.mpr (exp_lt_exp.mpr (by linarith)))] at b5
    rwa [farCum_later hs hp.le, farCum_later hs (by linarith)] at b5
  have zp : exp (a + b * farAge s (p - t0)) ≤ C := by
    have h1 : κ ≤ exp (-exp (a + b * farAge s (p - t0))) := by linarith [exp_pos (-exp (a + b * farAge s (q - t0)))]
    have := exp_le_exp.mp h1
    linarith
  have aM : -M ≤ a := by have := le_max_left (-a) 0; linarith
  have zp' : a + b * farAge s (p - t0) ≤ C := by have := add_one_le_exp (a + b * farAge s (p - t0)); linarith
  exact chart_bounds hs hb dp hpq κ0 aM zp' way

lemma highest_in (H : Held rows t0) {Z : Set (ℝ × ℝ × ℝ)} (cZ : IsCompact Z) (inside : ∀ p ∈ Z, 0 ≤ p.1 ∧ 0 < p.2.2) (hZ : Z.Nonempty) :
    ∃ p ∈ Z, ∀ s a b, (s, a, b) ∈ Z → farLogLik rows t0 s a b ≤ farLogLik rows t0 p.1 p.2.1 p.2.2 := by
  obtain ⟨p, hp, h⟩ := cZ.exists_isMaxOn hZ (f := fun p : ℝ × ℝ × ℝ => farLogLik rows t0 p.1 p.2.1 p.2.2)
    fun p hp => (far_continuous H.data (inside p hp).1 (inside p hp).2).continuousWithinAt
  exact ⟨p, hp, fun s a b k => isMaxOn_iff.mp h (s, a, b) k⟩

/-- `(gamma, alpha, beta)` is a best Weibull with an offset below `t0`. -/
def IsBestOffset (rows : List OffsetRow) (t0 gamma alpha beta : ℝ) : Prop :=
  (gamma < t0 ∧ 0 < alpha ∧ 0 < beta) ∧ ∀ g a b, g < t0 → 0 < a → 0 < b → offsetLogLik rows g a b ≤ offsetLogLik rows gamma alpha beta

/-- **When there is a best Weibull with an offset**, for the rows of this file: exactly if some Weibull with an offset below `t0` is no worse than every Gumbel. -/
theorem held_best_iff (H : Held rows t0) : (∃ gamma alpha beta, IsBestOffset rows t0 gamma alpha beta) ↔
    ∃ g a b, (g < t0 ∧ 0 < a ∧ 0 < b) ∧ ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ offsetLogLik rows g a b := by
  -- each offset is an `s` above 0
  have member : ∀ g a b, g < t0 → 0 < a → 0 < b → ∃ s a' b', 0 < s ∧ 0 < b' ∧ offsetLogLik rows g a b = farLogLik rows t0 s a' b' := fun g a b hg ha hb => by
    have hs : 0 < 1 / (t0 - g) := one_div_pos.mpr (sub_pos.mpr hg)
    refine ⟨1 / (t0 - g), -(b * log (1 / (t0 - g) * a)), b * (1 / (t0 - g)), hs, mul_pos hb hs, ?_⟩
    rw [← offset_is_far H.data hs ha hb, one_div_one_div, sub_sub_cancel]
  constructor
  · -- the Gumbels are limits of members
    rintro ⟨g, a, b, h, best⟩
    refine ⟨g, a, b, h, fun mu sigma hσ => ?_⟩
    rw [gumbel_is_far H.data hσ]
    have hb : 0 < 1 / sigma := one_div_pos.mpr hσ
    have c := (far_continuous H.data (p := (0, (t0 - mu) / sigma, 1 / sigma)) le_rfl hb).tendsto
    have path : Tendsto (fun s : ℝ => (s, (t0 - mu) / sigma, 1 / sigma)) (𝓝[>] 0) (𝓝 (0, (t0 - mu) / sigma, 1 / sigma)) :=
      ((continuous_id.prodMk continuous_const).tendsto 0).mono_left nhdsWithin_le_nhds
    refine le_of_tendsto (c.comp path) ?_
    filter_upwards [self_mem_nhdsWithin] with s hs
    have hs : 0 < s := hs
    simp only [Function.comp_apply]
    rw [far_is_offset H.data hs hb]
    exact best _ _ _ (by have := one_div_pos.mpr hs; linarith) (farScale_pos hs _ _) (by positivity)
  · rintro ⟨g, a, b, ⟨hg, ha, hb⟩, above⟩
    obtain ⟨s1, a1, b1, hs1, hb1, e1⟩ := member g a b hg ha hb
    set c := farLogLik rows t0 s1 a1 b1 with hc
    obtain ⟨S, A, B0, B1, hB0, inside⟩ := held_inside H c
    set Z : Set (ℝ × ℝ × ℝ) := Icc 0 S ×ˢ Icc (-A) A ×ˢ Icc B0 B1 with hZ
    have cZ : IsCompact Z := isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)
    have inZ : ∀ s a b, 0 ≤ s → 0 < b → c ≤ farLogLik rows t0 s a b → (s, a, b) ∈ Z := fun s a b hs hb h => by
      obtain ⟨h1, h2, h3, h4⟩ := inside s a b hs hb h
      exact ⟨⟨hs, h1⟩, abs_le.mp h2, h3, h4⟩
    have in1 := inZ s1 a1 b1 hs1.le hb1 le_rfl
    clear_value c
    obtain ⟨s, a', b', hs, hb', hmax⟩ : ∃ s a' b', 0 ≤ s ∧ 0 < b' ∧ ∀ s2 a2 b2, (s2, a2, b2) ∈ Z → farLogLik rows t0 s2 a2 b2 ≤ farLogLik rows t0 s a' b' := by
      obtain ⟨p, hp, hmax⟩ := highest_in H cZ (fun p hp => ⟨hp.1.1, hB0.trans_le hp.2.2.1⟩) ⟨_, in1⟩
      exact ⟨p.1, p.2.1, p.2.2, hp.1.1, hB0.trans_le hp.2.2.1, hmax⟩
    clear_value Z
    have top : ∀ g a b, g < t0 → 0 < a → 0 < b → offsetLogLik rows g a b ≤ farLogLik rows t0 s a' b' := fun g a b hg ha hb => by
      obtain ⟨s2, a2, b2, hs2, hb2, e2⟩ := member g a b hg ha hb
      rw [e2]
      rcases le_total c (farLogLik rows t0 s2 a2 b2) with k | k
      · exact hmax _ _ _ (inZ s2 a2 b2 hs2.le hb2 k)
      · exact k.trans ((le_of_eq hc).trans (hmax _ _ _ in1))
    rcases hs.eq_or_lt with h0 | hs
    · -- the highest is a Gumbel, and the given member is as high
      have e0 : farLogLik rows t0 s a' b' = lawLogLik rows (gumbel (t0 - a' / b') (1 / b')) := by rw [← h0]; exact far_is_gumbel H.data hb'
      have k := above (t0 - a' / b') (1 / b') (one_div_pos.mpr hb')
      rw [← e0] at k
      exact ⟨g, a, b, ⟨hg, ha, hb⟩, fun g' a'' b'' hg' ha' hb'' => le_trans (top g' a'' b'' hg' ha' hb'') k⟩
    · have e0 := far_is_offset H.data (a := a') hs hb'
      rw [e0] at top
      exact ⟨t0 - 1 / s, farScale s a' b', b' / s, ⟨by have := one_div_pos.mpr hs; linarith, farScale_pos hs _ _, by positivity⟩, top⟩

/-- **There always is a best Gumbel** for the rows of this file: the page's best limit law. -/
theorem held_best_gumbel (H : Held rows t0) : ∃ mu sigma, 0 < sigma ∧ ∀ m σ, 0 < σ → lawLogLik rows (gumbel m σ) ≤ lawLogLik rows (gumbel mu sigma) := by
  obtain ⟨S, A, B0, B1, hB0, inside⟩ := held_inside H (farLogLik rows t0 0 0 1)
  set c := farLogLik rows t0 0 0 1 with hc
  set Z : Set (ℝ × ℝ × ℝ) := {0} ×ˢ Icc (-A) A ×ˢ Icc B0 B1 with hZ
  have cZ : IsCompact Z := isCompact_singleton.prod (isCompact_Icc.prod isCompact_Icc)
  have inZ : ∀ a b, 0 < b → c ≤ farLogLik rows t0 0 a b → (0, a, b) ∈ Z := fun a b hb h => by
    obtain ⟨-, h2, h3, h4⟩ := inside 0 a b le_rfl hb h
    exact ⟨rfl, abs_le.mp h2, h3, h4⟩
  have in1 := inZ 0 1 one_pos le_rfl
  obtain ⟨p, hp, hmax⟩ := highest_in H cZ (fun p hp => ⟨(show p.1 = 0 from hp.1).ge, hB0.trans_le hp.2.2.1⟩) ⟨_, in1⟩
  have p0 : p.1 = 0 := hp.1
  have hb : 0 < p.2.2 := hB0.trans_le hp.2.2.1
  rw [p0] at hmax
  refine ⟨t0 - p.2.1 / p.2.2, 1 / p.2.2, one_div_pos.mpr hb, fun m σ hσ => ?_⟩
  rw [← far_is_gumbel H.data hb, gumbel_is_far H.data hσ]
  rcases le_total c (farLogLik rows t0 0 ((t0 - m) / σ) (1 / σ)) with k | k
  · exact hmax _ _ _ (inZ _ _ (one_div_pos.mpr hσ) k)
  · exact k.trans (hmax _ _ _ in1)

end Surpyval.MeasureOffset

#print axioms Surpyval.MeasureOffset.held_inside
#print axioms Surpyval.MeasureOffset.held_best_iff
#print axioms Surpyval.MeasureOffset.held_best_gumbel
