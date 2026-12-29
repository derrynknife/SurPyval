import SurpyvalProofs.PhOneCurveLate

/-!
# A search along the one curve

Theorems 8 (`one_step`) and 8a (`far_bound`, `small_bound`, `least_miss`, `best_answer_of_ends`, `best_answer_of_groups`) of `docs/proofs/ph_one_curve.rst`.

Theorem 8 is for any function `ℓ b k` with two continuous slopes that is concave in `k`. `slopeK` and `bendKK` are its slopes in `k` (`PhOneCurveSlopes.lean`), and the length `‖·‖` can be any.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveSearch

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveSlopes Surpyval.PhOneCurveSmooth Surpyval.PhOneCurveEnds Surpyval.PhOneCurveGroups

/-! ## Theorem 8 -/

/-- Along a ray: a concave function with the slope at most `τ` at 0 and the second slope at most `-c` up to `ρ`. -/
lemma along_ray {φ φ1 φ2 : ℝ → ℝ} {c ρ τ : ℝ} (hc : 0 < c) (hρ : 0 < ρ) (d1 : ∀ t, HasDerivAt φ (φ1 t) t) (d2 : ∀ t, HasDerivAt φ1 (φ2 t) t) (conc : ConcaveOn ℝ univ φ) (h0 : φ1 0 ≤ τ) (bend : ∀ t ∈ Icc (0 : ℝ) ρ, φ2 t ≤ -c) (hτ : τ < c * ρ) :
    (∀ t, ρ < t → φ t ≤ φ ρ + (τ - c * ρ) * (t - ρ)) ∧ ∀ t, 0 ≤ t → φ1 t = 0 → t ≤ τ / c ∧ φ t ≤ φ 0 + τ ^ 2 / (2 * c) := by
  have sl : ∀ t ∈ Icc (0 : ℝ) ρ, φ1 t ≤ τ - c * t := fun t ht => by
    have d : ∀ t, HasDerivAt (fun t => φ1 t + c * t) (φ2 t + c) t := fun t => (d2 t).add (by simpa using (hasDerivAt_id t).const_mul c)
    have anti := antitoneOn_of_deriv_nonpos (convex_Icc 0 ρ) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) fun t ht => by
      rw [(d t).deriv]; linarith [bend t (interior_subset ht)]
    have := anti (left_mem_Icc.2 hρ.le) ht ht.1
    simp only [mul_zero, add_zero] at this; linarith
  have sρ := sl ρ (right_mem_Icc.2 hρ.le)
  have up : ∀ t, ρ < t → slope φ ρ t ≤ τ - c * ρ := fun t ht => (conc.slope_le_of_hasDerivAt (mem_univ ρ) (mem_univ t) ht (d1 ρ)).trans sρ
  refine ⟨fun t ht => ?_, fun t t0 hz => ?_⟩
  · have := up t ht
    rw [slope_def_field, div_le_iff₀ (by linarith)] at this; linarith
  · have tρ : t ≤ ρ := by
      by_contra hno
      push Not at hno
      have := (conc.le_slope_of_hasDerivAt (mem_univ ρ) (mem_univ t) hno (d1 t)).trans (up t hno)
      rw [hz] at this; linarith
    have a := sl t ⟨t0, tρ⟩
    rw [hz] at a
    refine ⟨by rw [le_div_iff₀ hc]; linarith, ?_⟩
    have d : ∀ t, HasDerivAt (fun t => φ t - (τ * t - c * t ^ 2 / 2)) (φ1 t - (τ - c * t)) t := fun t => by
      refine (d1 t).sub ((((hasDerivAt_id t).const_mul τ).sub (((hasDerivAt_pow 2 t).const_mul c).div_const 2)).congr_deriv ?_)
      push_cast; ring
    have anti := antitoneOn_of_deriv_nonpos (convex_Icc 0 ρ) (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).differentiableAt.differentiableWithinAt) fun t ht => by
      rw [(d t).deriv]; linarith [sl t (interior_subset ht)]
    have m := anti (left_mem_Icc.2 hρ.le) ⟨t0, tρ⟩ t0
    norm_num at m
    have sq : τ * t - c * t ^ 2 / 2 ≤ τ ^ 2 / (2 * c) := by
      rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg (τ - c * t)]
    linarith

section
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The slopes along a line in `k`. -/
lemma line_slopes {ℓ : ℝ → E → ℝ} {b : ℝ} (hL : ∀ k, ContDiffAt ℝ 2 (fun q : ℝ × E => ℓ q.1 q.2) (b, k)) (k0 w : E) :
    (∀ t : ℝ, HasDerivAt (fun t : ℝ => ℓ b (k0 + t • w)) (slopeK ℓ (b, k0 + t • w) w) t) ∧ ∀ t : ℝ, HasDerivAt (fun t : ℝ => slopeK ℓ (b, k0 + t • w) w) (bendKK ℓ (b, k0 + t • w) w w) t := by
  have line : ∀ t : ℝ, HasDerivAt (fun t : ℝ => ((b, k0 + t • w) : ℝ × E)) (0, w) t := fun t => (hasDerivAt_const t b).prodMk (by simpa using ((hasDerivAt_id t).smul_const w).const_add k0)
  refine ⟨fun t => ?_, fun t => ?_⟩
  · have := ((hL (k0 + t • w)).differentiableAt two_ne_zero).hasFDerivAt.comp_hasDerivAt t (line t); exact this
  · have cK : ContDiffAt ℝ 1 (slopeK ℓ) (b, k0 + t • w) := ((hL _).fderiv_right (m := 1) (by norm_num)).clm_comp contDiffAt_const
    have e : HasDerivAt (fun t : ℝ => slopeK ℓ (b, k0 + t • w)) (fderiv ℝ (slopeK ℓ) (b, k0 + t • w) (0, w)) t := by
      have := (cK.differentiableAt one_ne_zero).hasFDerivAt.comp_hasDerivAt t (line t); exact this
    have := (ContinuousLinearMap.apply ℝ ℝ w).hasFDerivAt.comp_hasDerivAt t e; exact this

lemma line_concave {f : E → ℝ} (conc : ConcaveOn ℝ univ f) (k0 w : E) : ConcaveOn ℝ univ fun t : ℝ => f (k0 + t • w) := by
  refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
  have := conc.2 (mem_univ (k0 + x • w)) (mem_univ (k0 + y • w)) hs ht hst
  have e : s • (k0 + x • w) + t • (k0 + y • w) = k0 + (s • x + t • y) • w := by
    have : k0 = (s + t) • k0 := by rw [hst, one_smul]
    nth_rw 3 [this]; simp only [smul_eq_mul]; module
  rwa [e] at this

lemma ball_concave {f : E → ℝ} (conc : ConcaveOn ℝ univ f) (k0 : E) (S : E ≃L[ℝ] E) : ConcaveOn ℝ univ fun u => f (k0 + S u) := by
  refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
  have := conc.2 (mem_univ (k0 + S x)) (mem_univ (k0 + S y)) hs ht hst
  have e : s • (k0 + S x) + t • (k0 + S y) = k0 + S (s • x + t • y) := by
    have : k0 = (s + t) • k0 := by rw [hst, one_smul]
    nth_rw 3 [this]; rw [map_add, map_smul, map_smul]; module
  rwa [e] at this

variable [FiniteDimensional ℝ E]

/-- **Theorem 8** of ph_one_curve.rst (one step), at one shape `b`; a step is all its shapes, and `k0` and `S` may be different at each. `S'ℓ_kk S + c` has no eigenvalue above 0 on the ball `|S⁻¹(k - k0)| ≤ ρ`, and `|S'ℓ_k(b, k0)| ≤ τ < c ρ`. Then there is a highest point, it is in the ball, within `τ / c` of the middle, and its value is between that at `k0` and `τ² / (2c)` more. -/
theorem one_step {ℓ : ℝ → E → ℝ} {b : ℝ} {k0 : E} (S : E ≃L[ℝ] E) {c ρ τ : ℝ} (hc : 0 < c) (hρ : 0 < ρ) (hL : ∀ k, ContDiffAt ℝ 2 (fun q : ℝ × E => ℓ q.1 q.2) (b, k)) (conc : ConcaveOn ℝ univ (ℓ b))
    (bend : ∀ u, ‖u‖ ≤ ρ → ∀ v, bendKK ℓ (b, k0 + S u) (S v) (S v) + c * ‖v‖ ^ 2 ≤ 0) (h0 : 0 ≤ τ) (slope : ∀ v, |slopeK ℓ (b, k0) (S v)| ≤ τ * ‖v‖) (hτ : τ < c * ρ) :
    (∃ k, Highest (ℓ b) univ k) ∧ ∀ k, Highest (ℓ b) univ k → ‖S.symm (k - k0)‖ ≤ τ / c ∧ ℓ b k0 ≤ ℓ b k ∧ ℓ b k ≤ ℓ b k0 + τ ^ 2 / (2 * c) := by
  have ray := fun (v : E) (hv : ‖v‖ = 1) => along_ray hc hρ (line_slopes hL k0 (S v)).1 (line_slopes hL k0 (S v)).2 (line_concave conc k0 (S v)) (τ := τ)
    (by have := (le_abs_self _).trans (slope v); rw [hv, mul_one] at this; simpa only [zero_smul, add_zero] using this)
    (fun t ht => by
      have := bend (t • v) (by rw [norm_smul, hv, mul_one, norm_eq_abs, abs_of_nonneg ht.1]; exact ht.2) v
      rw [map_smul, hv, one_pow, mul_one] at this; linarith) hτ
  have unit : ∀ d : E, d ≠ 0 → ‖‖d‖⁻¹ • d‖ = 1 := fun d hd => by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_pos_iff.2 hd).ne']
  have cont : Continuous (ℓ b) := continuous_iff_continuousAt.2 fun k => by
    have g : ContinuousAt (fun k : E => (b, k)) k := (continuous_const.prodMk continuous_id).continuousAt
    exact ContinuousAt.comp (g := fun q : ℝ × E => ℓ q.1 q.2) (f := fun k : E => (b, k)) (x := k) (hL k).continuousAt g
  constructor
  · obtain ⟨u, -, hu⟩ := exists_highest_of_lines (f := fun u : E => ℓ b (k0 + S u)) (ball_concave conc k0 S) (cont.comp (continuous_const.add S.continuous)) fun d hd => by
      set v := ‖d‖⁻¹ • d with hv
      set q := |ℓ b (k0 + ρ • S v) - ℓ b k0| / (c * ρ - τ) with hq
      have pos : 0 < c * ρ - τ := by linarith
      have q0 : 0 ≤ q := div_nonneg (abs_nonneg _) pos.le
      refine ⟨(ρ + 1 + q) * ‖d‖⁻¹, mul_pos (by linarith) (inv_pos.2 (norm_pos_iff.2 hd)), ?_⟩
      have e : S (((ρ + 1 + q) * ‖d‖⁻¹) • d) = (ρ + 1 + q) • S v := by rw [hv, map_smul, map_smul, smul_smul]
      show ℓ b (k0 + S _) < ℓ b (k0 + S 0)
      rw [e, map_zero, add_zero]
      have b1 := (ray v (unit d hd)).1 (ρ + 1 + q) (by linarith)
      have b2 : q * (c * ρ - τ) = |ℓ b (k0 + ρ • S v) - ℓ b k0| := div_mul_cancel₀ _ pos.ne'
      have b3 := le_abs_self (ℓ b (k0 + ρ • S v) - ℓ b k0)
      nlinarith
    refine ⟨k0 + S u, trivial, fun k _ => ?_⟩
    have := hu (S.symm (k - k0)) trivial
    simp only [S.apply_symm_apply, add_sub_cancel] at this; exact this
  · rintro k ⟨-, hk⟩
    set u := S.symm (k - k0) with hu
    have ku : k = k0 + S u := by rw [hu, S.apply_symm_apply, add_sub_cancel]
    rcases eq_or_ne u 0 with hz | hz
    · have : k = k0 := by rw [ku, hz, map_zero, add_zero]
      rw [hz, norm_zero, this]
      exact ⟨div_nonneg h0 hc.le, le_rfl, by linarith [show 0 ≤ τ ^ 2 / (2 * c) by positivity]⟩
    · set v := ‖u‖⁻¹ • u with hv
      have e : ‖u‖ • S v = S u := by rw [hv, map_smul, smul_smul, mul_inv_cancel₀ (norm_pos_iff.2 hz).ne', one_smul]
      have flat : slopeK ℓ (b, k0 + ‖u‖ • S v) (S v) = 0 := by
        rw [e, ← ku, slopeK_highest isOpen_univ ((hL k).differentiableAt two_ne_zero) ⟨trivial, hk⟩]; rfl
      have := (ray v (unit u hz)).2 ‖u‖ (norm_nonneg _) flat
      rw [e, ← ku, zero_smul, add_zero] at this
      exact ⟨this.1, hk k0 trivial, this.2⟩
end

/-! ## Theorem 8a (a) and (b) -/

variable {p : ℕ} {rows : List (PHRow p)}

/-- The sum of the bounds `e_i(β)`. -/
noncomputable def firstSum (rows : List (PHRow p)) (b : ℝ) : ℝ := (rows.map fun r => firstBound r.row b).sum
/-- The page's `n_i M_i(β)`, with the miss `m`: the larger of the two numbers of Lemma 2, the first only for a row that ends inside, the second only for one that starts inside. It is said by what is at least it. -/
def MissBound (row : Row) (m b M : ℝ) : Prop := (row.EndsInside → row.n * (log b - b * m) ≤ M) ∧ (row.StartsInside → row.n * (log b + b * m - exp (b * m) * left row b) ≤ M)

/-- `log β - 1 - log (1 - e^(-β d))` rises, by no more than `log β`. -/
lemma first_rises {row : Row} (h : row.Legal) {b c : ℝ} (hb : 0 < b) (hbc : b ≤ c) : firstBound row b ≤ firstBound row c ∧ firstBound row c - firstBound row b ≤ row.failed * (log c - log b) := by
  have hn : 0 < row.n := h.1
  have hl := h.2.1
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x =>
    have hin : Row.StartsInside ⟨.failedAt x, l, r, n⟩ := h.2.2.1
    have hx : 0 < x := lt_of_le_of_lt hl h.2.2.1
    set q := l / x with hq
    have q0 : 0 ≤ q := div_nonneg hl hx.le
    have q1 : q < 1 := (div_lt_one hx).2 h.2.2.1
    have L : ∀ {b : ℝ}, 0 < b → 0 < 1 - q ^ b := fun {b} hb => (left_pos h hin hb).1
    have lb : ∀ b, left ⟨.failedAt x, l, r, n⟩ b = 1 - q ^ b := fun b => rfl
    have hc := hb.trans_le hbc
    have lm : q ^ c ≤ q ^ b := by
      rcases q0.eq_or_lt with h0 | h0
      · rw [← h0, zero_rpow hb.ne', zero_rpow hc.ne']
      · exact rpow_le_rpow_of_exponent_ge h0 q1.le hbc
    have up : log (1 - q ^ b) ≤ log (1 - q ^ c) := log_le_log (L hb) (by linarith)
    -- `(1 - q^b) / b` does not rise
    have share : b * (1 - q ^ c) ≤ c * (1 - q ^ b) := by
      -- weighted means: `q^b ≤ 1 - b/c + (b/c) q^c`
      have w := geom_mean_le_arith_mean2_weighted (show 0 ≤ b / c by positivity) (show 0 ≤ 1 - b / c by rw [sub_nonneg, div_le_one hc]; exact hbc) (rpow_nonneg q0 c) zero_le_one (by ring)
      rw [one_rpow, mul_one, ← rpow_mul q0, mul_div_cancel₀ _ hc.ne'] at w
      have := mul_le_mul_of_nonneg_left w hc.le
      have e : c * (b / c * q ^ c + (1 - b / c) * 1) = b * q ^ c + c - b := by field_simp; ring
      rw [e] at this; linarith
    have up2 : log b + log (1 - q ^ c) ≤ log c + log (1 - q ^ b) := by
      rw [← log_mul hb.ne' (L hc).ne', ← log_mul hc.ne' (L hb).ne']; exact log_le_log (mul_pos hb (L hc)) share
    simp only [firstBound, Row.failed, lb]
    constructor
    · exact mul_le_mul_of_nonneg_left (by linarith) hn.le
    · rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (by linarith) hn.le
  | running x => simp [firstBound, Row.failed]
  | failedBy x => simp [firstBound, Row.failed]
  | failedBetween a x => simp [firstBound, Row.failed]

/-- The curve with the density of the exact failures taken in the log of the age. -/
noncomputable def ageCurve (rows : List (PHRow p)) (b : ℝ) : ℝ := bestPHLik rows b + (rows.map fun r => r.row.logAge).sum

lemma ageCurve_le {b B : ℝ} (hb : 0 < b) (hB : ∀ k : ℝ × (Fin p → ℝ), (rows.map fun r => r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) + r.row.logAge).sum ≤ B) : ageCurve rows b ≤ B := by
  have := curve_le (rows := rows) (b := b) (B := B - (rows.map fun r => r.row.logAge).sum) fun a g ha => by
    have := hB (logRate a b, g)
    rw [List.sum_map_add] at this
    rw [phLogLik_eq rows ha hb g, linLik]; linarith
  unfold ageCurve; linarith

/-- **Theorem 8a (b)** of ph_one_curve.rst (small shapes): up to the shape `v` the curve is at most the sum of the `e_i(v)`. -/
theorem small_bound (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) {b v : ℝ} (hb : 0 < b) (hv : b ≤ v) : ageCurve rows b ≤ firstSum rows v :=
  ageCurve_le hb fun _ => List.sum_le_sum fun r hr => (no_more_than (h r hr) (ht r hr) hb _).trans (first_rises (h r hr) hb hv).1

/-- What a missed row adds, less `log`s: both numbers fall from `B` on, by at least `m` times the step. -/
lemma miss_falls {row : Row} (h : row.Legal) (hs : row.StartsInside) {m B b : ℝ} (hm : 0 < m) (hB : 0 < B) (hBb : B ≤ b) (h2 : 2 ≤ exp (B * m) * left row B) :
    2 ≤ exp (b * m) * left row b ∧ b * m - exp (b * m) * left row b ≤ B * m - exp (B * m) * left row B - m * (b - B) := by
  have hb := hB.trans_le hBb
  have L0 := (left_pos h hs hB).1
  obtain ⟨p0, p1⟩ := start_pos h hs
  have L : left row B ≤ left row b := by
    unfold left
    have q0 : 0 ≤ row.l / row.start := div_nonneg h.2.1 p0.le
    have : (row.l / row.start) ^ b ≤ (row.l / row.start) ^ B := by
      rcases q0.eq_or_lt with h0 | h0
      · rw [← h0, zero_rpow hb.ne', zero_rpow hB.ne']
      · exact rpow_le_rpow_of_exponent_ge h0 ((div_le_one p0).2 p1.le) hBb
    linarith
  have e : exp (b * m) = exp (B * m) * exp ((b - B) * m) := by rw [← exp_add]; congr 1; ring
  have a := add_one_le_exp ((b - B) * m)
  have s0 : 0 ≤ (b - B) * m := mul_nonneg (by linarith) hm.le
  have k : exp (B * m) * left row B * (1 + (b - B) * m) ≤ exp (b * m) * left row b := by
    rw [e]
    calc _ ≤ exp (B * m) * left row B * exp ((b - B) * m) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ = exp (B * m) * exp ((b - B) * m) * left row B := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left L (by positivity)
  constructor <;> nlinarith

/-- **Theorem 8a (a)** of ph_one_curve.rst (far out). Each rule misses some row by `m` or more, `B ≥ 1`, `e^(B m) (1 - e^(-B d_i)) ≥ 2` for the rows that start inside, and `B m > 1 + N / n_i` for each row, `N` the weight of the exact failures. Let `M i` be `n_i M_i(B)` of the page. Then at every shape from `B` on the curve is at most, for one of the rows, the sum of the `e_j(B)` with `n_i M_i(B)` in the place of `e_i(B)`; so at most the largest of these. -/
theorem far_bound (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) {m B : ℝ} (hm : 0 < m) (hmiss : ∀ (c : ℝ) (κ : Fin p → ℝ), ∃ r ∈ rows, Misses (c + κ ⬝ᵥ r.z) m r.row) (hB : 1 ≤ B)
    (h2 : ∀ r ∈ rows, r.row.StartsInside → 2 ≤ exp (B * m) * left r.row B) (hN : ∀ r ∈ rows, 1 + (rows.map fun r => r.row.failed).sum / r.row.n < B * m) {M : Row → ℝ} (hM : ∀ r ∈ rows, MissBound r.row m B (M r.row)) {U : ℝ}
    (hU : ∀ r ∈ rows, firstSum rows B + (M r.row - firstBound r.row B) ≤ U) {b : ℝ} (hb : B ≤ b) : ageCurve rows b ≤ U := by
  have B0 : 0 < B := by linarith
  have b0 := B0.trans_le hb
  have lbB : 0 ≤ log b - log B := by linarith [log_le_log B0 hb]
  have lg : log b - log B ≤ (b - B) / B := by
    have := log_le_sub_one_of_pos (div_pos b0 B0)
    rw [log_div b0.ne' B0.ne'] at this
    rwa [sub_div, div_self B0.ne']
  refine ageCurve_le b0 fun k => ?_
  obtain ⟨r, hr, hmr⟩ := hmiss (-k.1 / b) (-(b⁻¹ • k.2))
  have rule : -k.1 / b + -(b⁻¹ • k.2) ⬝ᵥ r.z = -(k.1 + k.2 ⬝ᵥ r.z) / b := by rw [neg_dotProduct, smul_dotProduct, smul_eq_mul]; field_simp; ring
  rw [rule] at hmr
  have hn : 0 < r.row.n := (h r hr).1
  -- the missed row
  have one : r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) + r.row.logAge ≤ M r.row + r.row.n * (log b - log B) - r.row.n * (m * (b - B)) := by
    have lb : max (log b) 0 = log b := max_eq_left (log_nonneg (hB.trans hb))
    rcases missed_no_more_than (h r hr) (ht r hr) b0 hm _ hmr (fun hs => by linarith [(miss_falls (h r hr) hs hm B0 hb (h2 r hr hs)).1]) with ⟨hs, f⟩ | ⟨hs, f⟩
    · rw [lb] at f
      refine f.trans ?_
      have := (hM r hr).1 hs; nlinarith
    · rw [lb] at f
      refine f.trans ?_
      have a := (hM r hr).2 hs
      have c := mul_le_mul_of_nonneg_left (miss_falls (h r hr) hs hm B0 hb (h2 r hr hs)).2 hn.le
      nlinarith
  have F0 : ∀ r ∈ rows, 0 ≤ r.row.failed := fun r hr => by
    have := (h r hr).1; unfold Row.failed; split <;> simp [le_of_lt, this]
  -- the others by `e_j(b)`, and these by `e_j(B)`
  have others := list_one (l := rows) (F := fun r => r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) + r.row.logAge) (G := fun r => firstBound r.row B + r.row.failed * (log b - log B))
    (fun r hr => (no_more_than (h r hr) (ht r hr) b0 _).trans (by linarith [(first_rises (h r hr) B0 hb).2])) hr
    (A := M r.row - firstBound r.row B + r.row.n * (log b - log B) - r.row.n * (m * (b - B)))
    (by have := mul_nonneg (F0 r hr) lbB; linarith)
  refine others.trans ?_
  rw [List.sum_map_add, List.sum_map_mul_right]
  have u := hU r hr
  unfold firstSum at u
  set N := (rows.map fun r => r.row.failed).sum
  have N0 : 0 ≤ N := List.sum_nonneg fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx; exact F0 r hr
  have key : (N + r.row.n) * (log b - log B) ≤ r.row.n * (m * (b - B)) := by
    refine (mul_le_mul_of_nonneg_left lg (by linarith)).trans ?_
    have a := hN r hr
    have a' : r.row.n + N ≤ r.row.n * (B * m) := by
      have := mul_le_mul_of_nonneg_left a.le hn.le
      rwa [mul_add, mul_one, mul_div_cancel₀ _ hn.ne'] at this
    rw [← mul_div_assoc, div_le_iff₀ B0]
    have := mul_le_mul_of_nonneg_right a' (show 0 ≤ b - B by linarith)
    linarith
  linarith

/-! ## Theorem 8a (c), (d) and (e) -/

/-- What a row says by its start (`true`) or its end: `w` is the log of the age, or less it, and `z` the 1 and the covariates, or less them. -/
def Reads (rows : List (PHRow p)) (start : Bool) (w s : ℝ) (z : Fin p → ℝ) (r : PHRow p) : Prop := r ∈ rows ∧
  if start then r.row.StartsInside ∧ w = log r.row.start ∧ s = 1 ∧ z = r.z else r.row.EndsInside ∧ (∃ e : ℝ, r.row.stop = e ∧ w = -log e) ∧ s = -1 ∧ z = -r.z

/-- **Theorem 8a (c)** of ph_one_curve.rst (the least miss): some rows that start inside, with `w_j = log a_j` and `z_j = x_j`, and some that end inside, with `w_j = -log b_j` and `z_j = -x_j`, where `x` is `(1, z)`. If numbers `q_j > 0` have `Σ q_j z_j = 0`, each rule misses one of the rows by `Σ q_j w_j / Σ q_j` or more. -/
theorem least_miss {ι : Type*} [Fintype ι] [Nonempty ι] {start : ι → Bool} {w s : ι → ℝ} {z : ι → Fin p → ℝ} {r : ι → PHRow p} (hr : ∀ j, Reads rows (start j) (w j) (s j) (z j) (r j)) {q : ι → ℝ} (hq : ∀ j, 0 < q j)
    (h1 : ∑ j, q j * s j = 0) (hz : ∑ j, q j • z j = 0) (c : ℝ) (κ : Fin p → ℝ) : ∃ r ∈ rows, Misses (c + κ ⬝ᵥ r.z) ((∑ j, q j * w j) / ∑ j, q j) r.row := by
  have Q : 0 < ∑ j, q j := Finset.sum_pos (fun j _ => hq j) Finset.univ_nonempty
  set D := (∑ j, q j * w j) / ∑ j, q j with hD
  -- one is no less than their mean
  have total : ∑ j, q j * (w j - (c * s j + κ ⬝ᵥ z j)) = ∑ j, q j * D := by
    have e : ∑ j, q j * (κ ⬝ᵥ z j) = 0 := by
      have := congrArg (fun u => κ ⬝ᵥ u) hz
      simpa only [dotProduct_sum, dotProduct_smul, smul_eq_mul, dotProduct_zero] using this
    have e1 : ∑ j, q j * (c * s j) = 0 := by
      have : ∑ j, q j * (c * s j) = c * ∑ j, q j * s j := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
      rw [this, h1, mul_zero]
    simp only [mul_sub, mul_add, Finset.sum_sub_distrib, Finset.sum_add_distrib, e, e1]
    rw [← Finset.sum_mul, hD, mul_div_cancel₀ _ Q.ne']; ring
  obtain ⟨j, -, hj⟩ := Finset.exists_le_of_sum_le Finset.univ_nonempty total.ge
  have hj := le_of_mul_le_mul_left hj (hq j)
  obtain ⟨mem, hk⟩ := hr j
  refine ⟨r j, mem, ?_⟩
  cases hst : start j with
  | true =>
    rw [hst] at hk; simp only [ite_true] at hk
    obtain ⟨a, b, d, e⟩ := hk
    rw [b, d, e, mul_one] at hj; exact Or.inl ⟨a, by linarith⟩
  | false =>
    rw [hst] at hk; simp only [Bool.false_eq_true, ite_false] at hk
    obtain ⟨a, ⟨x, b1, b2⟩, d, e⟩ := hk
    rw [b2, d, e, dotProduct_neg] at hj; exact Or.inr ⟨a, x, b1, by linarith⟩

/-- A continuous curve, reached at every shape, and at both ends no higher than a number below that of some member. -/
lemma best_between (hR : ∀ b, 0 < b → b ∈ bestPHShapes rows) (hc : ContinuousOn (bestPHLik rows) (Ioi 0)) {v B M : ℝ} (hv : 0 < v) (lo : ∀ b, 0 < b → b ≤ v → bestPHLik rows b ≤ M) (hi : ∀ b, B ≤ b → bestPHLik rows b ≤ M)
    {a b : ℝ} {g : Fin p → ℝ} (ha : 0 < a) (hb : 0 < b) (hM : M < phLogLik rows a b g) : ∃ a b g, IsPHBest rows a b g := by
  have top : ∀ {b}, 0 < b → ∃ a g, 0 < a ∧ (∀ a' g', 0 < a' → phLogLik rows a' b g' ≤ phLogLik rows a b g) ∧ bestPHLik rows b = phLogLik rows a b g := fun {b} hb => by
    obtain ⟨-, a, g, ha, hag⟩ := hR b hb; exact ⟨a, g, ha, hag, bestPHLik_eq ha hag⟩
  have at_b : M < bestPHLik rows b := by obtain ⟨a', g', -, h1, e⟩ := top hb; rw [e]; exact hM.trans_le (h1 a g ha)
  have hvb : v ≤ b := by by_contra hno; push Not at hno; linarith [lo b hb hno.le]
  have hbB : b ≤ B := by by_contra hno; push Not at hno; linarith [hi b hno.le]
  obtain ⟨c, hcm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨b, hvb, hbB⟩ (hc.mono fun x hx => hv.trans_le hx.1)
  have c0 : 0 < c := hv.trans_le hcm.1
  have hbc : bestPHLik rows b ≤ bestPHLik rows c := hmax ⟨hvb, hbB⟩
  obtain ⟨a1, g1, ha1, -, e1⟩ := top c0
  refine ⟨a1, c, g1, ha1, c0, fun a' b' g' ha' hb' => ?_⟩
  obtain ⟨a2, g2, -, h2, e2⟩ := top hb'
  refine (h2 a' g' ha').trans ?_
  rw [← e2, ← e1]
  rcases le_or_gt b' v with h | h
  · linarith [lo b' hb' h]
  · rcases le_or_gt B b' with h' | h'
    · linarith [hi b' h']
    · exact hmax ⟨h.le, h'.le⟩

/-- **Theorem 8a (d)** of ph_one_curve.rst (a best answer), without windows that end. Theorem 8 gives a highest point at the shapes of its steps, so at some shape. If the curve is, up to `v` and from `B` on, at most a number below the log-likelihood of some member, there is a best answer. -/
theorem best_answer_of_ends (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) (step : ∃ b, 0 < b ∧ ∃ k, Highest (linLik rows b) univ k) {v B M : ℝ} (hv : 0 < v)
    (lo : ∀ b, 0 < b → b ≤ v → bestPHLik rows b ≤ M) (hi : ∀ b, B ≤ b → bestPHLik rows b ≤ M) {a b : ℝ} {g : Fin p → ℝ} (ha : 0 < a) (hb : 0 < b) (hM : M < phLogLik rows a b g) : ∃ a b g, IsPHBest rows a b g := by
  obtain ⟨b1, hb1, hk⟩ := step
  have hs := ((one_curve_without_ends h ht hf).2.1 b1 hb1).1 hk
  exact best_between (fun b hb => by rw [best_at_every_shape h ht hs]; exact hb) (curve_continuous h ht hs) hv lo hi ha hb hM

/-- **Theorem 8a (e)** of ph_one_curve.rst (groups), in any windows. The covariates name as many groups as there are coefficients, and in each group some row in a window without an end is an exact failure or ends inside, and some row starts inside. If the sum of the groups' highest values is, up to `v` and from `B` on, at most a number below the log-likelihood of some member, there is a best answer. (That the log-likelihood is at most that sum is `groups_ceiling`.) -/
theorem best_answer_of_groups (h : ∀ r ∈ rows, r.row.Legal) (hs : ∀ r ∈ rows, r.row.Says) (hf : FullRank rows) (hcard : (values rows).card = p + 1) (hA : ∀ z ∈ values rows, ∃ row ∈ groupRows rows z, row.StartsInside) (hO : ∀ z ∈ values rows, ∃ row ∈ groupRows rows z, row.EndsOpen)
    {v B M : ℝ} (hv : 0 < v) (hB : 0 < B) (lo : ∀ b, 0 < b → b ≤ v → ∑ z ∈ values rows, (⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ) ≤ M) (hi : ∀ b, B ≤ b → ∑ z ∈ values rows, (⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ) ≤ M)
    {a b : ℝ} {g : Fin p → ℝ} (ha : 0 < a) (hb : 0 < b) (hM : M < phLogLik rows a b g) : ∃ a b g, IsPHBest rows a b g := by
  have all : ∀ b, 0 < b → b ∈ bestPHShapes rows := fun b hb => by
    rw [(groups_shapes h hs hf hcard).1]
    refine ⟨hb, fun z hz => ⟨hb, ?_⟩⟩
    obtain ⟨m, hm, hmax⟩ := (rate_attained (rows := groupRows rows z) (fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr) (hA z hz) hb).1 (Or.inl (hO z hz))
    exact ⟨m, hm, hmax⟩
  have ceil : ∀ {b}, 0 < b → bestPHLik rows b ≤ ∑ z ∈ values rows, (⨆ θ : {θ : ℝ // 0 < θ}, rateLik (groupRows rows z) b θ) := fun {b} hb =>
    curve_le fun a g ha => by rw [phLogLik_eq rows ha hb g]; exact groups_ceiling h hb _
  exact best_between all (fun b hb => (groups_slope h hs hf hcard (all b hb)).continuousAt.continuousWithinAt) hv (fun b hb hbv => (ceil hb).trans (lo b hb hbv)) (fun b hb => (ceil (hB.trans_le hb)).trans (hi b hb)) ha hb hM

end Surpyval.PhOneCurveSearch

#print axioms Surpyval.PhOneCurveSearch.one_step
#print axioms Surpyval.PhOneCurveSearch.small_bound
#print axioms Surpyval.PhOneCurveSearch.far_bound
#print axioms Surpyval.PhOneCurveSearch.least_miss
#print axioms Surpyval.PhOneCurveSearch.best_answer_of_ends
#print axioms Surpyval.PhOneCurveSearch.best_answer_of_groups
