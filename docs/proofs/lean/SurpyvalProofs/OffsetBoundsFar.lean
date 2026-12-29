import SurpyvalProofs.OffsetBoundsFamily

/-!
# Far offsets, and offsets next to a time

Lemmas 1 and 2 of `docs/proofs/offset_bounds.rst`, with the numbers that the code has for them, and "A time that an offset can be past".
-/

open Set Filter Topology Real

namespace Surpyval.OffsetBoundsFar

open FirstPageRows OffsetsMixturesNoBest OffsetsMixturesHeld OffsetsMixturesOffsetRows OffsetBoundsFamily

variable {L : FirstPageLaw.Law} {rows : List OffRow}

/-- A sum over the failures at a known time, weighted by their counts. -/
noncomputable def failSum (rows : List OffRow) (A : ℝ → ℝ) : ℝ :=
  (rows.map fun r => match r.seen with | .failedAt x => r.n * A x | _ => 0).sum

/-- `N`: the number of failures at a known time. -/
noncomputable def failCount (rows : List OffRow) : ℝ := failSum rows fun _ => 1

lemma failSum_const (c : ℝ) : failSum rows (fun _ => c) = failCount rows * c := by
  unfold failCount failSum
  induction rows with
  | nil => simp
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons, ih, add_mul]
    congr 1
    split <;> ring

/-- "The units that did not fail at a known time add 0 or more." -/
lemma nll_ge {γ m b : ℝ} (hb : 0 < b) (hn : ∀ r ∈ rows, 0 < r.n) (hr : ∀ r ∈ rows, Before γ r) {A : ℝ → ℝ}
    (hA : ∀ r ∈ rows, ∀ x, r.seen = .failedAt x → A x ≤ log (x - γ) - log b - log (L.φ (stdAt γ m b x))) : failSum rows A ≤ nll L rows γ (b * m, b) := by
  rw [nll_is hr]
  unfold failSum
  refine List.sum_le_sum fun r h => ?_
  have hn := (hn r h).le
  have hb' := hr r h
  have hA := hA r h
  obtain ⟨seen, n⟩ := r
  have neg {c : ℝ} (h0 : 0 < c) (h1 : c ≤ 1) : 0 ≤ -log c := neg_nonneg.mpr (log_nonpos h0.le h1)
  cases seen with
  | failedAt x => exact mul_le_mul_of_nonneg_left (hA x rfl) hn
  | running x =>
    refine mul_nonneg hn ?_
    simp only [adds]
    split_ifs
    · exact le_rfl
    · exact neg (sub_pos.mpr (L.F_lt_one _)) (by linarith [L.F_pos (stdAt γ m b x)])
  | failedBy x => exact mul_nonneg hn (neg (L.F_pos _) (L.F_lt_one _).le)
  | failedBetween x x' =>
    have h : γ < x ∧ x < x' := hb'
    refine mul_nonneg hn (neg (sub_pos.mpr (L.F_mono ?_)) (by linarith [L.F_pos (stdAt γ m b x), L.F_lt_one (stdAt γ m b x + b * (log (x' - γ) - log (x - γ)))]))
    have := mul_pos hb (sub_pos.mpr (log_lt_log (sub_pos.mpr h.1) (show x - γ < x' - γ by linarith)))
    linarith

/-- The first failure at a known time is `x₁`. -/
def FirstIs (rows : List OffRow) (x₁ : ℝ) : Prop := ∀ r ∈ rows, ∀ x, r.seen = .failedAt x → x₁ ≤ x

/-- **Lemma 1** of offset_bounds.rst, the shape held at `b`: `K` is the highest of `f₀`, or any number above it. -/
theorem far_shape {γ m b x₁ K : ℝ} (hb : 0 < b) (hn : ∀ r ∈ rows, 0 < r.n) (hr : ∀ r ∈ rows, Before γ r) (h1 : FirstIs rows x₁) (hγ : γ < x₁)
    (hK : ∀ z, L.φ z ≤ K) : failCount rows * (log (x₁ - γ) - log b - log K) ≤ nll L rows γ (b * m, b) := by
  rw [← failSum_const]
  refine nll_ge hb hn hr fun r h x hx => ?_
  have := log_le_log (sub_pos.mpr hγ) (sub_le_sub_right (h1 r h x hx) γ)
  have := log_le_log (L.φ_pos _) (hK (stdAt γ m b x))
  linarith

/-- **Lemma 1** of offset_bounds.rst, the location held at `m < v`, `v = log (x₁ - γ)`: `K` is the highest of `w f₀ w` over `w > 0`, or any number above it; `f₀` falls
from 0 on. -/
theorem far_location {γ m b x₁ K : ℝ} (hb : 0 < b) (hn : ∀ r ∈ rows, 0 < r.n) (hr : ∀ r ∈ rows, Before γ r) (h1 : FirstIs rows x₁) (hγ : γ < x₁)
    (hf : AntitoneOn L.φ (Ici 0)) (hK : ∀ w, 0 < w → w * L.φ w ≤ K) (hm : m < log (x₁ - γ)) :
    failCount rows * (log (x₁ - γ) + log (log (x₁ - γ) - m) - log K) ≤ nll L rows γ (b * m, b) := by
  rw [← failSum_const]
  refine nll_ge hb hn hr fun r h x hx => ?_
  have h2 := log_le_log (sub_pos.mpr hγ) (sub_le_sub_right (h1 r h x hx) γ)
  set v := log (x₁ - γ)
  have hv : 0 < v - m := sub_pos.mpr hm
  have hw : 0 < b * (v - m) := mul_pos hb hv
  have h3 : b * (v - m) ≤ stdAt γ m b x := mul_le_mul_of_nonneg_left (by linarith) hb.le
  have h4 := log_le_log (L.φ_pos _) (hf (mem_Ici.mpr hw.le) (mem_Ici.mpr (hw.le.trans h3)) h3)
  have h5 := log_le_log (mul_pos hw (L.φ_pos _)) (hK _ hw)
  rw [log_mul hw.ne' (L.φ_pos _).ne', log_mul hb.ne' hv.ne'] at h5
  linarith

/-- "Both rise with `v`." -/
theorem far_floors_rise {N : ℝ} (hN : 0 < N) (b K m : ℝ) : StrictMono (fun v => N * (v - log b - log K)) ∧
    StrictMonoOn (fun v => N * (v + log (v - m) - log K)) (Ioi m) := by
  refine ⟨fun u v h => mul_lt_mul_of_pos_left (by linarith) hN, fun u hu v hv h => mul_lt_mul_of_pos_left ?_ hN⟩
  have := log_lt_log (sub_pos.mpr hu) (show u - m < v - m by linarith)
  linarith

/-! ## The numbers of the code -/

/-- A law whose log density is flat at 0 is highest there, rises before it and falls after it. -/
lemma highest_at_zero (h0 : L.h' 0 = 0) : (∀ z, L.φ z ≤ L.φ 0) ∧ MonotoneOn L.φ (Iic 0) ∧ AntitoneOn L.φ (Ici 0) := by
  have m1 : MonotoneOn L.φ (Iic 0) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Iic 0) L.continuous_φ.continuousOn (fun z _ => (L.hasDeriv_φ z).hasDerivWithinAt) fun z hz => ?_
    exact mul_nonneg (L.φ_pos z).le (h0 ▸ L.falls.antitone (interior_subset hz))
  have m2 : AntitoneOn L.φ (Ici 0) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0) L.continuous_φ.continuousOn (fun z _ => (L.hasDeriv_φ z).hasDerivWithinAt) fun z hz => ?_
    exact mul_nonpos_of_nonneg_of_nonpos (L.φ_pos z).le (h0 ▸ L.falls.antitone (interior_subset hz))
  refine ⟨fun z => ?_, m1, m2⟩
  rcases le_total z 0 with h | h
  · exact m1 h (mem_Iic.mpr le_rfl) h
  · exact m2 (mem_Ici.mpr le_rfl) h h

/-- "Each is above 0 and highest at 0." -/
theorem three_highest : (stdLaw .normal).h' 0 = 0 ∧ (stdLaw .smallest).h' 0 = 0 ∧ (stdLaw .logistic).h' 0 = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · change -(0 : ℝ) = 0; simp
  · change 1 - exp 0 = 0; simp
  · change 1 - 2 * (1 + exp (-0))⁻¹ = 0; norm_num

lemma root_two_pi : exp (9 / 10) ≤ allArea := by
  have h1 : exp (9 / 10) ^ 2 ≤ 2 * π := by
    have h2 : exp (9 / 10) ^ 10 ≤ (2 * π) ^ 5 := by
      have e : exp (9 / 10) ^ 10 = exp 1 ^ 9 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
      rw [e]
      calc exp 1 ^ 9 ≤ 2.7182818286 ^ 9 := pow_le_pow_left₀ (exp_pos 1).le exp_one_lt_d9.le 9
        _ ≤ (2 * 3.14) ^ 5 := by norm_num
        _ ≤ (2 * π) ^ 5 := pow_le_pow_left₀ (by norm_num) (by linarith [pi_gt_d2]) 5
    have e : exp (9 / 10) ^ 10 = (exp (9 / 10) ^ 2) ^ 5 := by ring
    rw [e] at h2
    exact le_of_pow_le_pow_left₀ (by norm_num) (by positivity) h2
  rw [allArea_eq]
  exact le_sqrt_of_sq_le h1

/-- "The code has `e^(-0.9)` for the first supremum." -/
theorem first_number (z : ℝ) : (stdLaw .normal).φ z ≤ exp (-(9 / 10)) ∧ (stdLaw .smallest).φ z ≤ exp (-(9 / 10)) ∧ (stdLaw .logistic).φ z ≤ exp (-(9 / 10)) := by
  obtain ⟨h1, h2, h3⟩ := three_highest
  have hA := root_two_pi
  refine ⟨((highest_at_zero h1).1 z).trans ?_, ((highest_at_zero h2).1 z).trans ?_, ((highest_at_zero h3).1 z).trans ?_⟩
  · rw [stdLaw_φ]
    change exp (-0 ^ 2 / 2) / allArea ≤ _
    rw [show (-0 ^ 2 / 2 : ℝ) = 0 by norm_num, exp_zero, exp_neg, one_div]
    exact inv_anti₀ (exp_pos _) hA
  · rw [stdLaw_φ]
    change exp (0 - exp 0) ≤ _
    rw [exp_zero]; exact exp_le_exp.mpr (by norm_num)
  · rw [stdLaw_φ]
    change (1 + exp (-0))⁻¹ * (1 - (1 + exp (-0))⁻¹) ≤ _
    rw [neg_zero, exp_zero]
    have := add_one_le_exp (-(9 / 10) : ℝ)
    have h4 : exp (9 / 10) ≤ 4 := by
      have e : exp (9 / 10) ≤ exp 1 := exp_le_exp.mpr (by norm_num)
      linarith [exp_one_lt_d9]
    rw [exp_neg]
    refine le_trans (by norm_num) (inv_anti₀ (exp_pos _) h4)

/-- "And `e^(-1.38)` for the second." -/
theorem second_number {w : ℝ} (hw : 0 < w) : w * (stdLaw .normal).φ w ≤ exp (-(138 / 100)) ∧ w * (stdLaw .smallest).φ w ≤ exp (-(138 / 100)) ∧
    w * (stdLaw .logistic).φ w ≤ exp (-(138 / 100)) := by
  have hl := log_le_sub_one_of_pos hw
  refine ⟨?_, ?_, ?_⟩
  · have hA := root_two_pi
    have hA0 : 0 < allArea := (exp_pos _).trans_le hA
    rw [stdLaw_φ]
    change w * (exp (-w ^ 2 / 2) / allArea) ≤ _
    rw [← mul_div_assoc, div_le_iff₀ hA0]
    have h1 : w * exp (-w ^ 2 / 2) ≤ exp (-(1 / 2)) := by
      nth_rewrite 1 [← exp_log hw]
      rw [← exp_add]
      refine exp_le_exp.mpr ?_
      nlinarith [sq_nonneg (w - 1)]
    refine h1.trans (le_trans ?_ (mul_le_mul_of_nonneg_left hA (exp_pos _).le))
    rw [← exp_add]; exact exp_le_exp.mpr (by norm_num)
  · rw [stdLaw_φ]
    change w * exp (w - exp w) ≤ _
    nth_rewrite 1 [← exp_log hw]
    rw [← exp_add]
    refine exp_le_exp.mpr ?_
    have h1 := add_one_le_exp (w - log 2)
    rw [exp_sub, exp_log two_pos, le_div_iff₀ two_pos] at h1
    linarith [log_two_lt_d9]
  · rw [stdLaw_φ]
    change w * ((1 + exp (-w))⁻¹ * (1 - (1 + exp (-w))⁻¹)) ≤ _
    have h1 : 0 < exp (-w) := exp_pos _
    have h2 : 0 < exp w := exp_pos _
    have e0 : exp w * exp (-w) = 1 := by rw [← exp_add]; simp
    have e : (1 + exp (-w))⁻¹ * (1 - (1 + exp (-w))⁻¹) = 1 / (2 + exp w + exp (-w)) := by
      field_simp; linear_combination e0
    rw [e]
    have h6 : 4 * w ≤ 2 + exp w + exp (-w) := by
      have e1 : exp (w / 2) ^ 2 = exp w := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
      have e2 : exp (-(w / 2)) ^ 2 = exp (-w) := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
      have e3 : exp (w / 2) * exp (-(w / 2)) = 1 := by rw [← exp_add]; simp
      have s1 := self_le_sinh_iff.mpr (show 0 ≤ w / 2 by linarith)
      rw [sinh_eq] at s1
      have s2 := pow_le_pow_left₀ hw.le (show w ≤ exp (w / 2) - exp (-(w / 2)) by linarith) 2
      nlinarith [sq_nonneg (w - 2)]
    have h7 : w * (1 / (2 + exp w + exp (-w))) ≤ 1 / 4 := by
      rw [mul_one_div, div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
    refine h7.trans ?_
    have : (1 / 4 : ℝ) = exp (-(2 * log 2)) := by
      rw [exp_neg, two_mul, exp_add, exp_log two_pos]; norm_num
    rw [this]; exact exp_le_exp.mpr (by linarith [log_two_gt_d9])

/-! ## Next to a time -/

/-- **Lemma 2** of offset_bounds.rst, its last sentence: a number that is below `-log c - log f₀ (z + c)` for every `c > 0`. -/
theorem kappa_floor {z c₀ σ : ℝ} (hσ : σ = -L.h' (z + c₀)) (h0 : 0 < σ) {c : ℝ} (hc : 0 < c) :
    1 + log σ - σ * c₀ - log (L.φ (z + c₀)) ≤ -log c - log (L.φ (z + c)) := by
  have h1 := L.h_le (z + c₀) (z + c)
  have h2 := log_le_sub_one_of_pos (mul_pos h0 hc)
  rw [log_mul h0.ne' hc.ne'] at h2
  have e : L.h' (z + c₀) = -σ := by rw [hσ]; ring
  rw [e] at h1
  simp only [FirstPageLaw.Law.φ, log_exp]
  linarith

/-- The least of `-log c - log f₀ (z + c)` over `c > 0` is reached. -/
theorem kappa_exists (hL : Continuous L.h') (z : ℝ) : ∃ c > 0, IsMinOn (fun c => -log c - log (L.φ (z + c))) (Ioi 0) c := by
  obtain ⟨a, ha⟩ := L.falls_somewhere
  -- where `1 / c = -(log f₀)'(z + c)` the tangent's bound is the value
  have hc : ContinuousOn (fun c => 1 / c + L.h' (z + c)) (Ioi 0) :=
    (continuousOn_const.div continuousOn_id fun c hc => ne_of_gt hc).add (hL.comp (continuous_const.add continuous_id)).continuousOn
  set p := min 1 (1 / (|L.h' (z + 1)| + 1)) with hp
  have p0 : 0 < p := lt_min one_pos (by positivity)
  have up : 0 < 1 / p + L.h' (z + p) := by
    have h1 : L.h' (z + 1) ≤ L.h' (z + p) := L.falls.antitone (by linarith [min_le_left 1 (1 / (|L.h' (z + 1)| + 1))])
    have h2 : |L.h' (z + 1)| + 1 ≤ 1 / p := by
      rw [le_div_iff₀ p0]
      have := mul_le_mul_of_nonneg_left (min_le_right 1 (1 / (|L.h' (z + 1)| + 1))) (show 0 ≤ |L.h' (z + 1)| + 1 by positivity)
      rwa [mul_one_div_cancel (by positivity)] at this
    linarith [neg_abs_le (L.h' (z + 1))]
  set q := max (max 1 (a - z)) (2 / -L.h' a) with hq
  have hna : 0 < -L.h' a := by linarith
  have q1 : 1 ≤ q := (le_max_left _ _).trans (le_max_left _ _)
  have q0 : 0 < q := by linarith
  have low : 1 / q + L.h' (z + q) < 0 := by
    have h1 : L.h' (z + q) ≤ L.h' a := L.falls.antitone (by have := (le_max_right 1 (a - z)).trans (le_max_left _ (2 / -L.h' a)); linarith)
    have h2 : 1 / q ≤ -L.h' a / 2 := by
      rw [div_le_iff₀ q0]
      have := mul_le_mul_of_nonneg_left (le_max_right (max 1 (a - z)) (2 / -L.h' a)) (show 0 ≤ -L.h' a / 2 by linarith)
      have e : -L.h' a / 2 * (2 / -L.h' a) = 1 := by rw [div_mul_div_comm, mul_comm, div_self (by positivity)]
      rwa [e] at this
    linarith
  have pq : p ≤ q := (min_le_left _ _).trans q1
  obtain ⟨c, hcm, e⟩ := intermediate_value_Icc' pq (hc.mono fun c h => p0.trans_le h.1) ⟨low.le, up.le⟩
  have c0 : 0 < c := p0.trans_le hcm.1
  refine ⟨c, c0, fun d hd => ?_⟩
  have := kappa_floor (L := L) (z := z) (c₀ := c) (σ := 1 / c) (by simp only at e; linarith) (by positivity) hd
  rw [one_div_mul_cancel c0.ne', one_div, log_inv] at this
  change -log c - log (L.φ (z + c)) ≤ -log d - log (L.φ (z + d))
  linarith

/-- **Lemma 2** of offset_bounds.rst: the standard value at `t < x₁` held at `z`, at an offset within `ε` before `t`. `κ` is the least of
`-log c - log f₀ (z + c)`, or any number below it. -/
theorem next_to_a_time {γ m b t z x₁ ε κ : ℝ} (hb : 0 < b) (hn : ∀ r ∈ rows, 0 < r.n) (hr : ∀ r ∈ rows, Before γ r) (h1 : FirstIs rows x₁)
    (ht : γ < t) (hε : t - γ ≤ ε) (hε1 : ε < x₁ - t) (hz : stdAt γ m b t = z) (hκ : ∀ c, 0 < c → κ ≤ -log c - log (L.φ (z + c))) :
    failSum rows (fun x => log (x - t) + log (log ((x - t) / ε)) + κ) ≤ nll L rows γ (b * m, b) := by
  refine nll_ge hb hn hr fun r h x hx => ?_
  have hx1 := h1 r h x hx
  have g0 : 0 < t - γ := sub_pos.mpr ht
  have ε0 : 0 < ε := g0.trans_le hε
  have x0 : 0 < x - t := by linarith
  have w0 : 0 < x - γ := by linarith
  have r1 : 1 < (x - t) / ε := by rw [one_lt_div ε0]; linarith
  set G := log ((x - γ) / (t - γ)) with hG
  have G1 : log ((x - t) / ε) ≤ G := by
    refine log_le_log (by positivity) ?_
    rw [div_le_div_iff₀ ε0 g0]
    have := mul_le_mul_of_nonneg_left hε x0.le
    nlinarith
  have G2 : 0 < log ((x - t) / ε) := log_pos r1
  have G0 : 0 < G := G2.trans_le G1
  have e : stdAt γ m b x = z + b * G := by rw [(one_number m b hb).1 t x ht (by linarith), hz]; ring
  have k := hκ (b * G) (mul_pos hb G0)
  rw [log_mul hb.ne' G0.ne'] at k
  have l1 := log_le_log x0 (show x - t ≤ x - γ by linarith)
  have l2 := log_le_log G2 G1
  rw [e]; linarith

/-- "It goes to infinity as `ε` goes to 0": from some `ε` on it passes any level. -/
theorem next_to_a_time_passes {t x₁ κ l : ℝ} (ht : t < x₁) (hn : ∀ r ∈ rows, 0 < r.n) (h1 : FirstIs rows x₁) (hf : ∃ r ∈ rows, r.seen = .failedAt x₁) :
    Tendsto (fun ε => failSum rows fun x => log (x - t) + log (log ((x - t) / ε)) + κ) (𝓝[>] 0) atTop ∧
      ∃ ε > 0, ε < x₁ - t ∧ l < failSum rows fun x => log (x - t) + log (log ((x - t) / ε)) + κ := by
  have one {x : ℝ} (hx : x₁ ≤ x) : Tendsto (fun ε => log (x - t) + log (log ((x - t) / ε)) + κ) (𝓝[>] 0) atTop := by
    have a : Tendsto (fun ε => (x - t) / ε) (𝓝[>] 0) atTop := by
      simpa [div_eq_mul_inv] using (tendsto_inv_nhdsGT_zero (𝕜 := ℝ)).const_mul_atTop (show 0 < x - t by linarith)
    exact tendsto_atTop_add_const_right _ _ (tendsto_atTop_add_const_left _ _ (tendsto_log_atTop.comp (tendsto_log_atTop.comp a)))
  have key : Tendsto (fun ε => failSum rows fun x => log (x - t) + log (log ((x - t) / ε)) + κ) (𝓝[>] 0) atTop := by
    unfold failSum
    clear l
    induction rows with
    | nil => simp at hf
    | cons r rs ih =>
      have bit (r' : OffRow) (hr' : r' ∈ r :: rs) : (Tendsto (fun ε => match r'.seen with
          | .failedAt x => r'.n * (log (x - t) + log (log ((x - t) / ε)) + κ) | _ => 0) (𝓝[>] 0) atTop) ∨
          ((¬∃ x, r'.seen = .failedAt x) ∧ ∀ ε, (match r'.seen with | .failedAt x => r'.n * (log (x - t) + log (log ((x - t) / ε)) + κ) | _ => 0) = 0) := by
        have hn' := hn r' hr'
        have h1' := h1 r' hr'
        obtain ⟨seen, n⟩ := r'
        cases seen with
        | failedAt x => exact Or.inl ((one (h1' x rfl)).const_mul_atTop hn')
        | running x => exact Or.inr ⟨by simp, fun _ => rfl⟩
        | failedBy x => exact Or.inr ⟨by simp, fun _ => rfl⟩
        | failedBetween x y => exact Or.inr ⟨by simp, fun _ => rfl⟩
      simp only [List.map_cons, List.sum_cons]
      by_cases hrs : ∃ r' ∈ rs, r'.seen = .failedAt x₁
      · have t2 := ih (fun r' h => hn r' (by simp [h])) (fun r' h => h1 r' (by simp [h])) hrs
        rcases bit r (by simp) with h | ⟨-, h⟩
        · exact h.atTop_add_atTop t2
        · simp only [h, zero_add]; exact t2
      · obtain ⟨r', hm, hs⟩ := hf
        have er : r' = r := (List.mem_cons.mp hm).resolve_right fun h => hrs ⟨r', h, hs⟩
        subst er
        have h := (bit r' (by simp)).resolve_right fun h => h.1 ⟨x₁, hs⟩
        -- the others are from some place on not below 0
        have rest : ∀ r'' ∈ rs, ∀ᶠ ε in 𝓝[>] (0 : ℝ), 0 ≤ match r''.seen with
            | .failedAt x => r''.n * (log (x - t) + log (log ((x - t) / ε)) + κ) | _ => 0 := fun r'' hm' => by
          rcases bit r'' (by simp [hm']) with h | ⟨-, h⟩
          · exact h.eventually_ge_atTop 0
          · exact Eventually.of_forall fun ε => (h ε).ge
        have all := (eventually_all_finite (List.finite_toSet rs)).mpr rest
        refine tendsto_atTop_mono' _ ?_ h
        filter_upwards [all] with ε hε
        refine le_add_of_nonneg_right ?_
        exact List.sum_nonneg fun y hy => by obtain ⟨r'', hm', rfl⟩ := List.mem_map.mp hy; exact hε r'' hm'
  refine ⟨key, ?_⟩
  obtain ⟨ε, h, h'⟩ := ((key.eventually_gt_atTop l).and (Ioo_mem_nhdsGT (sub_pos.mpr ht))).exists
  exact ⟨ε, h'.1, h'.2, h⟩

/-! ## A time that an offset can be past -/

open Classical in
/-- The standard value at `t`, minus infinity at a member whose offset is not before `t`. -/
noncomputable def stdPast (t : ℝ) (q : ℝ × (ℝ × ℝ)) : EReal := if q.1 < t then ((q.2.2 * log (t - q.1) - q.2.1 : ℝ) : EReal) else ⊥

/-- "With that it is continuous": so Proposition 1 (`bound_between`, for values in any ordered line) holds for its upper bound. -/
theorem stdPast_continuous (t : ℝ) : ContinuousOn (stdPast t) (univ ×ˢ half) := by
  rintro ⟨γ, p⟩ ⟨-, hp⟩
  have hp : 0 < p.2 := hp
  refine ContinuousAt.continuousWithinAt ?_
  rcases lt_trichotomy γ t with h | rfl | h
  · have c : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => q.2.2 * log (t - q.1) - q.2.1) (γ, p) := by
      have : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => log (t - q.1)) (γ, p) := ContinuousAt.log (by fun_prop) (by simp; linarith)
      exact ((by fun_prop : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => q.2.2) (γ, p)).mul this).sub (by fun_prop)
    refine (continuous_coe_real_ereal.continuousAt.comp c).congr ?_
    filter_upwards [(continuous_fst.tendsto (γ, p)).eventually (gt_mem_nhds h)] with q hq
    simp only [stdPast, Function.comp]; rw [ite_eq_left hq]
  · have e : stdPast γ (γ, p) = ⊥ := by simp [stdPast]
    rw [ContinuousAt, e, EReal.tendsto_nhds_bot_iff_real]
    intro M
    have near := far_down (p₀ := p) hp (M - 1)
    have tq : Tendsto (fun q : ℝ × (ℝ × ℝ) => (γ - q.1, q.2)) (𝓝 (γ, p)) (𝓝 (0, p)) := by
      have : Continuous fun q : ℝ × (ℝ × ℝ) => (γ - q.1, q.2) := by fun_prop
      simpa using this.tendsto (γ, p)
    filter_upwards [tq.eventually near] with q hq
    unfold stdPast
    split_ifs with h
    · exact EReal.coe_lt_coe_iff.mpr (by have := hq (sub_pos.mpr h); linarith)
    · exact EReal.bot_lt_coe M
  · refine (continuousAt_const (y := (⊥ : EReal))).congr ?_
    filter_upwards [(continuous_fst.tendsto (γ, p)).eventually (lt_mem_nhds h)] with q hq
    simp only [stdPast]; rw [ite_eq_right (not_lt.mpr (le_of_lt hq))]

/-- "Its lower bound is minus infinity, a survival of 1, if the path goes to an offset past `t`." -/
theorem stdPast_lower {t : ℝ} {q : ℝ × (ℝ × ℝ)} (h : t ≤ q.1) {S : Set (ℝ × (ℝ × ℝ))} (hq : q ∈ S) : IsLeast (stdPast t '' S) ⊥ ∧
    byAge L (t - q.1) q.2 = 0 := by
  refine ⟨⟨⟨q, hq, ?_⟩, fun _ _ => bot_le⟩, ?_⟩
  · unfold stdPast; rw [ite_eq_right (not_lt.mpr h)]
  · unfold byAge; rw [ite_eq_left (sub_nonpos.mpr h)]

end Surpyval.OffsetBoundsFar

#print axioms Surpyval.OffsetBoundsFar.far_shape
#print axioms Surpyval.OffsetBoundsFar.far_location
#print axioms Surpyval.OffsetBoundsFar.far_floors_rise
#print axioms Surpyval.OffsetBoundsFar.three_highest
#print axioms Surpyval.OffsetBoundsFar.first_number
#print axioms Surpyval.OffsetBoundsFar.second_number
#print axioms Surpyval.OffsetBoundsFar.kappa_floor
#print axioms Surpyval.OffsetBoundsFar.kappa_exists
#print axioms Surpyval.OffsetBoundsFar.next_to_a_time
#print axioms Surpyval.OffsetBoundsFar.next_to_a_time_passes
#print axioms Surpyval.OffsetBoundsFar.stdPast_continuous
#print axioms Surpyval.OffsetBoundsFar.stdPast_lower
