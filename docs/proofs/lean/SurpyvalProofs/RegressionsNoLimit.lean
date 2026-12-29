import SurpyvalProofs.RegressionsHazards

/-!
# Proportional hazards of the other baselines: no upper limit

Theorem 11 of `docs/proofs/regressions.rst` (`haz_no_limit`): if `κ F(θ) < n_1 min(1, 1 - θ)` for some `θ < 1`, the likelihood has no upper limit. As on the page `b = e^τ`, the coefficients are `κ τ γ`, and the law is put at `y1` (`Path`), with `τ` going to infinity.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsNoLimit

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsHazards Surpyval.RegressionsModels

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p} {y1 yK : ℝ} {C : Curve} {κ k : ℝ}

/-! ## The path -/

/-- Far below 0 the curve is below `-(|v| - k)`. -/
lemma far_below (hC : Haz C κ k) {v : ℝ} (hv : v ≤ 0) (h : k + |C.ψ 0| < |v|) : C.ψ v ≤ -(|v| - k) := by
  have a := hC.a v hv
  have b := C.rises.monotone hv
  rcases abs_cases (C.ψ v) with ⟨e, _⟩ | ⟨e, _⟩
  · rw [e] at a; linarith [le_abs_self (C.ψ 0)]
  · rw [e] at a; linarith

/-- Where the law is at `y1`: `v` runs along `V τ` such that the curve there is `κ θ τ` but for a bounded number, `V τ` is small beside `e^τ`, and `τ + λ` is at least `min(1, 1 - θ) τ` but for a bounded number. -/
structure Path (C : Curve) (κ θ : ℝ) (V : ℝ → ℝ) (c : ℝ) : Prop where
  near : ∀ᶠ τ in atTop, |C.ψ (V τ) - κ * τ * θ| ≤ c
  small : Tendsto (fun τ => V τ / exp τ) atTop (𝓝 0)
  rise : ∀ᶠ τ in atTop, min 1 (1 - θ) * τ - c ≤ τ + log (C.ψ' (V τ))

lemma path_exists (hC : Haz C κ k) {θ : ℝ} (hθ : θ < 1) : ∃ V c, Path C κ θ V c := by
  have κ0 := hC.κpos
  rcases lt_or_ge 0 θ with h | h
  · -- `v = e^(θ τ)`
    refine ⟨fun τ => exp (θ * τ), k, ?_, ?_, ?_⟩
    · filter_upwards [eventually_ge_atTop 0] with τ hτ
      have := hC.c1 (exp (θ * τ)) (one_le_exp (by positivity))
      rw [log_exp] at this
      rwa [show κ * τ * θ = κ * (θ * τ) by ring]
    · have e : (fun τ => exp (θ * τ) / exp τ) = fun τ => exp (-((1 - θ) * τ)) := by funext τ; rw [← exp_sub]; congr 1; ring
      rw [e]; exact tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop (sub_pos.2 hθ))
    · filter_upwards [eventually_ge_atTop 0] with τ hτ
      have := (abs_le.1 (hC.c2 (exp (θ * τ)) (one_le_exp (by positivity)))).1
      rw [log_exp] at this
      rw [min_eq_right (by linarith)]; linarith
  · -- the curve takes the value `κ θ τ + ψ(0)` below 0
    have ex : ∀ τ : ℝ, 0 ≤ τ → ∃ v ≤ 0, C.ψ v = κ * τ * θ + C.ψ 0 := fun τ hτ => by
      have t0 : κ * τ * θ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) h
      set w := |k| + |C.ψ 0| + |κ * τ * θ| + 1 with hw
      have w0 : 0 < w := by positivity
      have a := far_below hC (v := -w) (by linarith) (by rw [abs_neg, abs_of_pos w0]; linarith [le_abs_self k, abs_nonneg (κ * τ * θ)])
      rw [abs_neg, abs_of_pos w0] at a
      have lo : C.ψ (-w) ≤ κ * τ * θ + C.ψ 0 := by linarith [le_abs_self k, neg_abs_le (κ * τ * θ), neg_abs_le (C.ψ 0)]
      obtain ⟨v, hv, e⟩ := intermediate_value_Icc (show -w ≤ 0 by linarith) C.continuous.continuousOn ⟨lo, by linarith⟩
      exact ⟨v, hv.2, e⟩
    choose! V V0 hV using ex
    refine ⟨V, max |C.ψ 0| |k|, ?_, ?_, ?_⟩
    · filter_upwards [eventually_ge_atTop 0] with τ hτ
      rw [hV τ hτ, add_sub_cancel_left]; exact le_max_left _ _
    · -- `|v| ≤ k + κ |θ| τ + |ψ(0)|`
      have b : ∀ᶠ τ : ℝ in atTop, |V τ / exp τ| ≤ (|k| + |C.ψ 0|) / exp τ + κ * |θ| * (τ / exp τ) := by
        filter_upwards [eventually_ge_atTop 0] with τ hτ
        have a := hC.a (V τ) (V0 τ hτ)
        rw [hV τ hτ] at a
        have c := abs_add_le (κ * τ * θ) (C.ψ 0)
        rw [abs_mul, abs_mul, abs_of_pos κ0, abs_of_nonneg hτ] at c
        have e := exp_pos τ
        rw [abs_div, abs_of_pos e, mul_div_assoc', ← add_div]
        exact div_le_div_of_nonneg_right (by linarith [le_abs_self k]) e.le
      have t1 : Tendsto (fun τ : ℝ => (|k| + |C.ψ 0|) / exp τ) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_exp_atTop
      have t2 : Tendsto (fun τ : ℝ => τ / exp τ) atTop (𝓝 0) := by simpa using tendsto_pow_mul_exp_neg_atTop_nhds_zero 1 |>.congr fun τ => by rw [exp_neg, pow_one]; rfl
      have t3 := t1.add (t2.const_mul (κ * |θ|))
      rw [mul_zero, add_zero] at t3
      exact squeeze_zero_norm' b t3
    · filter_upwards [eventually_ge_atTop 0] with τ hτ
      have := hC.d (V τ) (by linarith [V0 τ hτ])
      rw [min_eq_left (by linarith)]
      linarith [le_max_right |C.ψ 0| |k|, le_abs_self k]

/-- The parameters at `τ`. -/
noncomputable def par (V : ℝ → ℝ) (y1 κ : ℝ) (γ : Fin p → ℝ) (τ : ℝ) : Fin (p + 2) → ℝ := parts (exp τ) (V τ - exp τ * y1) ((κ * τ) • γ)

lemma par_v (V : ℝ → ℝ) (y1 κ : ℝ) (γ : Fin p → ℝ) (τ x : ℝ) : vOf (par V y1 κ γ τ) x = V τ + exp τ * (x - y1) := by
  show exp τ * x + (V τ - exp τ * y1) = _; ring

lemma par_z (V : ℝ → ℝ) (y1 κ : ℝ) (γ z : Fin p → ℝ) (τ : ℝ) : gam (par V y1 κ γ τ) ⬝ᵥ z = κ * τ * (γ ⬝ᵥ z) := by
  show ((κ * τ) • γ) ⬝ᵥ z = _; rw [smul_dotProduct, smul_eq_mul]

section Ages

variable (hC : Haz C κ k) {θ c : ℝ} {V : ℝ → ℝ} (hP : Path C κ θ V c)
include hC hP

omit hC in
/-- At a later age `v` is between two multiples of `e^τ`. -/
lemma later_v {x : ℝ} (hx : y1 < x) : ∀ᶠ τ in atTop, (x - y1) / 2 * exp τ ≤ V τ + exp τ * (x - y1) ∧ V τ + exp τ * (x - y1) ≤ (x - y1 + 1) * exp τ ∧ 1 ≤ V τ + exp τ * (x - y1) := by
  have d : 0 < x - y1 := sub_pos.2 hx
  have h1 := hP.small.eventually (Ioo_mem_nhds (show -(min ((x - y1) / 2) 1) < 0 by have : 0 < min ((x - y1) / 2) 1 := lt_min (by positivity) one_pos; linarith) one_pos)
  have h2 := (tendsto_exp_atTop.const_mul_atTop (show 0 < (x - y1) / 2 by positivity)).eventually (eventually_ge_atTop 1)
  filter_upwards [h1, h2] with τ ⟨a, b⟩ e
  have p := exp_pos τ
  rw [lt_div_iff₀ p] at a; rw [div_lt_iff₀ p] at b
  have m := mul_le_mul_of_nonneg_right (min_le_left ((x - y1) / 2) 1) p.le
  refine ⟨by linarith, by linarith, by linarith⟩

/-- There the curve is `κ τ`, and `τ + λ` is bounded from below. -/
lemma later_curve {x : ℝ} (hx : y1 < x) : ∃ c', ∀ᶠ τ in atTop, |C.ψ (V τ + exp τ * (x - y1)) - κ * τ| ≤ c' ∧ -c' ≤ τ + log (C.ψ' (V τ + exp τ * (x - y1))) := by
  have κ0 := hC.κpos
  have d : 0 < x - y1 := sub_pos.2 hx
  set l1 := |log ((x - y1) / 2)|; set l2 := |log (x - y1 + 1)|
  refine ⟨|k| + κ * (l1 + l2) + (l1 + l2), ?_⟩
  filter_upwards [later_v hP hx] with τ ⟨a, b, e⟩
  set v := V τ + exp τ * (x - y1)
  have v0 : 0 < v := by linarith
  have la := log_le_log (by positivity) a
  have lb := log_le_log v0 b
  rw [log_mul (by positivity) (exp_ne_zero _), log_exp] at la lb
  have c1 := abs_le.1 (hC.c1 v e); have c2 := abs_le.1 (hC.c2 v e)
  have t1 := neg_abs_le (log ((x - y1) / 2)); have t2 := le_abs_self (log (x - y1 + 1)); have t3 := le_abs_self k
  have p1 : 0 ≤ l1 := abs_nonneg _; have p2 : 0 ≤ l2 := abs_nonneg _
  have q1 : κ * (τ - (l1 + l2)) ≤ κ * log v := mul_le_mul_of_nonneg_left (by linarith) κ0.le
  have q2 : κ * log v ≤ κ * (τ + (l1 + l2)) := mul_le_mul_of_nonneg_left (by linarith) κ0.le
  have q3 : 0 ≤ κ * (l1 + l2) := by positivity
  exact ⟨abs_le.2 ⟨by linarith [c1.1], by linarith [c1.2]⟩, by linarith [c2.1]⟩

/-- Before `y1` the curve falls faster than any line in `τ`. -/
lemma before_curve {x : ℝ} (hx : x < y1) (A B : ℝ) : ∀ᶠ τ in atTop, C.ψ (V τ + exp τ * (x - y1)) ≤ -(A * τ + B) := by
  have d : 0 < y1 - x := sub_pos.2 hx
  have h1 := hP.small.eventually (gt_mem_nhds (show 0 < (y1 - x) / 2 by positivity))
  have t2 : Tendsto (fun τ : ℝ => A * τ + (B + k + |C.ψ 0|) - (y1 - x) / 2 * exp (1 * τ)) atTop atBot := by
    have := tendsto_pow_mul_exp_neg_atTop_nhds_zero 1
    -- an exponential beats a line
    have e1 : Tendsto (fun τ : ℝ => (A * τ + (B + k + |C.ψ 0|)) / exp τ) atTop (𝓝 0) := by
      have a1 : Tendsto (fun τ : ℝ => τ / exp τ) atTop (𝓝 0) := by simpa using this.congr fun τ => by rw [exp_neg, pow_one]; rfl
      have a2 : Tendsto (fun τ : ℝ => (B + k + |C.ψ 0|) / exp τ) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_exp_atTop
      have := (a1.const_mul A).add a2
      rw [mul_zero, add_zero] at this
      exact this.congr fun τ => by ring
    have e2 : Tendsto (fun τ : ℝ => ((A * τ + (B + k + |C.ψ 0|)) / exp τ - (y1 - x) / 2) * exp τ) atTop atBot := by
      have := (e1.sub_const ((y1 - x) / 2)).neg_mul_atTop (by linarith) tendsto_exp_atTop
      exact this
    refine e2.congr fun τ => ?_
    have := exp_pos τ; rw [one_mul]; field_simp
  filter_upwards [h1, t2.eventually (eventually_lt_atBot 0), t2.eventually (eventually_lt_atBot (A * 0)), (tendsto_exp_atTop.const_mul_atTop (show 0 < (y1 - x) / 2 by positivity)).eventually (eventually_gt_atTop (|k| + |C.ψ 0|))] with τ a b _ e
  have p := exp_pos τ
  rw [div_lt_iff₀ p] at a
  rw [one_mul] at b
  set v := V τ + exp τ * (x - y1) with hv
  have vle : v ≤ -((y1 - x) / 2 * exp τ) := by rw [hv]; linarith
  have v0 : v ≤ 0 := by have : 0 < (y1 - x) / 2 * exp τ := by positivity
                        linarith
  have av : (y1 - x) / 2 * exp τ ≤ |v| := by rw [abs_of_nonpos v0]; linarith
  have := far_below hC v0 (by linarith [le_abs_self k])
  linarith [abs_nonneg (C.ψ 0)]

/-- The curve at an age that is not before `y1`. -/
lemma num_curve {x : ℝ} (hx : y1 ≤ x) : ∃ c', 0 ≤ c' ∧ ∀ᶠ τ in atTop, |C.ψ (V τ + exp τ * (x - y1)) - κ * τ * num y1 θ 1 x| ≤ c' := by
  rcases hx.eq_or_lt with rfl | h
  · refine ⟨|c|, abs_nonneg _, ?_⟩
    filter_upwards [hP.near] with τ a
    rw [sub_self, mul_zero, add_zero, num, ite_eq_left rfl]; exact a.trans (le_abs_self c)
  · obtain ⟨c', hc⟩ := later_curve hC hP h
    refine ⟨|c'|, abs_nonneg _, ?_⟩
    filter_upwards [hc] with τ a
    rw [num, ite_eq_right h.ne', mul_one]; exact a.1.trans (le_abs_self c')

/-- Between two ages of which the second is not before `y1` the curve rises by at least some positive number. -/
lemma rise_between (hθ : θ < 1) {l r : ℝ} (hlr : l < r) (hr : y1 ≤ r) : ∃ η, 0 < η ∧ ∀ᶠ τ in atTop, η ≤ C.ψ (V τ + exp τ * (r - y1)) - C.ψ (V τ + exp τ * (l - y1)) := by
  have κ0 := hC.κpos
  obtain ⟨cr, cr0, hcr⟩ := num_curve hC hP hr
  rcases lt_trichotomy l y1 with h | h | h
  · refine ⟨1, one_pos, ?_⟩
    filter_upwards [hcr, before_curve hC hP h (κ * |num y1 θ 1 r|) (cr + 1), eventually_ge_atTop 0] with τ a b ht
    have := (abs_le.1 a).1
    have e : -(κ * |num y1 θ 1 r| * τ) ≤ κ * τ * num y1 θ 1 r := by
      have := mul_le_mul_of_nonneg_left (neg_abs_le (num y1 θ 1 r)) (mul_nonneg κ0.le ht); linarith
    linarith
  · subst h
    refine ⟨1, one_pos, ?_⟩
    have big : Tendsto (fun τ : ℝ => κ * (1 - θ) * τ) atTop atTop := tendsto_id.const_mul_atTop (mul_pos κ0 (sub_pos.2 hθ))
    filter_upwards [hcr, hP.near, big.eventually (eventually_ge_atTop (cr + c + 1))] with τ a b e
    rw [sub_self, mul_zero, add_zero]
    rw [num, ite_eq_right hlr.ne', mul_one] at a
    have := (abs_le.1 a).1; have := (abs_le.1 b).2
    linarith
  · have ry : y1 < r := h.trans hlr
    refine ⟨exp (-k) * ((r - l) / (r - y1 + 1)), by have : 0 < r - l := sub_pos.2 hlr; have : 0 < r - y1 + 1 := by linarith
                                                    positivity, ?_⟩
    filter_upwards [later_v hP h, later_v hP ry] with τ ⟨_, _, a⟩ ⟨_, b, _⟩
    have p := exp_pos τ
    set vl := V τ + exp τ * (l - y1) with hvl
    set vr := V τ + exp τ * (r - y1) with hvr
    have gap : vr - vl = exp τ * (r - l) := by rw [hvl, hvr]; ring
    have lt : vl < vr := by have := mul_pos p (sub_pos.2 hlr); linarith
    obtain ⟨w, hw, e⟩ := exists_hasDerivAt_eq_slope C.ψ C.ψ' lt C.continuous.continuousOn fun x _ => C.slope x
    have w1 : 1 ≤ w := a.trans hw.1.le
    have w0 : 0 < w := by linarith
    have sl : exp (-k) / w ≤ C.ψ' w := by
      have := (abs_le.1 (hC.c2 w w1)).1
      rw [← log_le_log_iff (by positivity) (C.pos w), log_div (exp_ne_zero _) w0.ne', log_exp]; linarith
    rw [eq_div_iff (sub_pos.2 lt).ne'] at e
    rw [← e, gap]
    have r1 : 0 < r - y1 + 1 := by linarith
    have s2 : exp (-k) / ((r - y1 + 1) * exp τ) ≤ C.ψ' w := (div_le_div_of_nonneg_left (exp_pos _).le w0 (hw.2.le.trans b)).trans sl
    have := mul_le_mul_of_nonneg_right s2 (mul_pos p (sub_pos.2 hlr)).le
    refine le_trans (le_of_eq ?_) this
    field_simp

end Ages

/-! ## What the rows add, from below -/

/-- `g_2 ≥ -z⁻ - 1`. -/
lemma found_low (z : ℝ) : -max (-z) 0 - 1 ≤ log (minLaw.F z) := by
  show _ ≤ log (1 - exp (-exp z))
  have q := one_sub_pos z
  rcases le_total 0 z with hz | hz
  · rw [max_eq_right (show -z ≤ 0 by linarith)]
    have := log_le_log (by norm_num) (show 1 / 2 ≤ 1 - exp (-exp z) by linarith [exp_neg_half (one_le_exp hz)])
    rw [log_div one_ne_zero two_ne_zero, log_one] at this
    linarith [log_two_le]
  · rw [max_eq_left (show 0 ≤ -z by linarith)]
    have p := exp_pos z; have p1 := exp_le_one_iff.2 hz
    have h : exp z / 2 ≤ 1 - exp (-exp z) := by
      have e : exp (-exp z) * exp (exp z) = 1 := by rw [← exp_add]; simp
      have := mul_le_mul_of_nonneg_left (add_one_le_exp (exp z)) (exp_pos (-exp z)).le
      rw [e] at this
      have q' := exp_pos (-exp z)
      nlinarith
    have := log_le_log (by positivity) h
    rw [log_div (exp_ne_zero _) two_ne_zero, log_exp] at this
    linarith [log_two_le]

/-- A range whose two numbers differ by at least `η`, the first being at most `c`. -/
lemma range_low {zl zr η c : ℝ} (hη : 0 < η) (h : η ≤ zr - zl) (hc : zl ≤ c) : -max (-zr) 0 - (1 + |log (1 - exp (-η))| + exp c) ≤ log (minLaw.F zr - minLaw.F zl) := by
  have q : 0 < 1 - exp (-η) := by have : exp (-η) < 1 := exp_lt_one_iff.2 (by linarith); linarith
  set g := log (1 - exp (-η)) with hg
  have eg : exp g = 1 - exp (-η) := exp_log q
  -- `e^zr - e^zl ≥ e^(zr + g)`
  have a : exp (zr + g) ≤ exp zr - exp zl := by
    rw [exp_add, eg]
    have : exp zl ≤ exp zr * exp (-η) := by rw [← exp_add]; exact exp_le_exp.2 (by linarith)
    linarith
  have e : minLaw.F zr - minLaw.F zl = exp (-exp zl) * (1 - exp (-(exp zr - exp zl))) := by
    show 1 - exp (-exp zr) - (1 - exp (-exp zl)) = _
    rw [mul_sub, mul_one, ← exp_add]; ring_nf
  have b : minLaw.F (zr + g) ≤ 1 - exp (-(exp zr - exp zl)) := by
    show 1 - exp (-exp (zr + g)) ≤ _
    linarith [exp_le_exp.2 (neg_le_neg a)]
  have pos : 0 < 1 - exp (-(exp zr - exp zl)) := (minLaw.F_pos _).trans_le b
  rw [e, log_mul (exp_ne_zero _) pos.ne', log_exp]
  have c1 := log_le_log (minLaw.F_pos _) b
  have c2 := found_low (zr + g)
  have c3 : max (-(zr + g)) 0 ≤ max (-zr) 0 + |g| := max_le (by linarith [le_max_left (-zr) 0, neg_abs_le g]) (by positivity)
  linarith [exp_le_exp.2 hc]

/-- What the row can gain or loses, for each `τ`: `min(1, 1 - θ)` at an exact failure at `y1`, less `κ` times its cost. -/
noncomputable def slopeOf (y1 κ θ : ℝ) (γ : Fin p → ℝ) (row : SeenRow p) : ℝ :=
  (match row.seen with | .failedAt x => if x = y1 then min 1 (1 - θ) else 0 | _ => 0) - κ * match row.seen with
    | .failedAt x => max (-(num y1 θ 1 x + γ ⬝ᵥ row.z)) 0
    | .running _ => 0
    | .failedBy x => max (-(num y1 θ 1 x + γ ⬝ᵥ row.z)) 0
    | .failedBetween _ r => max (-(num y1 θ 1 r + γ ⬝ᵥ row.z)) 0

omit [Fintype ι] in
/-- Each row adds at least that, but for a constant. -/
lemma row_low (hC : Haz C κ k) (hD : ∀ i, (D i).Legal) (hy : IsLeast {x | FoundAt D x} y1) {θ c : ℝ} (hθ : θ < 1) {V : ℝ → ℝ} (hP : Path C κ θ V c) {γ : Fin p → ℝ} (hf : Feasible D y1 θ 1 γ) (i : ι) :
    ∃ B, ∀ᶠ τ in atTop, slopeOf y1 κ θ γ (D i) * τ - B ≤ bentVal minLaw C (D i) (par V y1 κ γ τ) := by
  have κ0 := hC.κpos
  have f := hf i
  have hr := (hD i).2
  have fnd : ∀ x, ((D i).seen = .failedAt x ∨ (D i).seen = .failedBy x ∨ ∃ l, (D i).seen = .failedBetween l x) → y1 ≤ x := fun x h => hy.2 ⟨i, h⟩
  -- `z` at an age not before `y1`
  have zz : ∀ x, y1 ≤ x → ∃ c', 0 ≤ c' ∧ ∀ᶠ τ in atTop, κ * τ * (num y1 θ 1 x + γ ⬝ᵥ (D i).z) - c' ≤ C.ψ (V τ + exp τ * (x - y1)) + κ * τ * (γ ⬝ᵥ (D i).z) ∧
      C.ψ (V τ + exp τ * (x - y1)) + κ * τ * (γ ⬝ᵥ (D i).z) ≤ κ * τ * (num y1 θ 1 x + γ ⬝ᵥ (D i).z) + c' := fun x hx => by
    obtain ⟨c', c0, h⟩ := num_curve hC hP hx
    refine ⟨c', c0, ?_⟩
    filter_upwards [h] with τ a
    have := abs_le.1 a
    constructor <;> linarith [this.1, this.2]
  -- `z⁻` from below
  have mn : ∀ τ m w c' : ℝ, 0 ≤ τ → 0 ≤ c' → κ * τ * m - c' ≤ w → -max (-w) 0 ≥ -(κ * max (-m) 0 * τ) - c' := fun τ m w c' ht hc' h => by
    have a := mul_le_mul_of_nonneg_left (le_max_left (-m) 0) (mul_nonneg κ0.le ht)
    have b := mul_nonneg (mul_nonneg κ0.le ht) (le_max_right (-m) 0)
    have : max (-w) 0 ≤ κ * max (-m) 0 * τ + c' := max_le (by linarith) (by linarith)
    linarith
  -- and `z` from above where it is feasible
  have up : ∀ τ m w c' : ℝ, 0 ≤ τ → m ≤ 0 → w ≤ κ * τ * m + c' → w ≤ c' := fun τ m w c' ht hm h => by
    have := mul_nonpos_of_nonneg_of_nonpos (mul_nonneg κ0.le ht) hm; linarith
  unfold bentVal slopeOf
  simp only [par_v, par_z]
  cases hs : (D i).seen <;> simp only [hs] at f hr ⊢
  · rename_i x
    have hx := fnd x (.inl hs)
    obtain ⟨c', c0, hz⟩ := zz x hx
    -- `log b + λ`
    obtain ⟨c2, hl⟩ : ∃ c2, ∀ᶠ τ in atTop, (if x = y1 then min 1 (1 - θ) else 0) * τ - c2 ≤ τ + log (C.ψ' (V τ + exp τ * (x - y1))) := by
      split
      · rename_i e; subst e
        refine ⟨c, ?_⟩
        filter_upwards [hP.rise] with τ a
        rwa [sub_self, mul_zero, add_zero]
      · rename_i e
        obtain ⟨c2, h⟩ := later_curve hC hP (lt_of_le_of_ne hx (Ne.symm e))
        refine ⟨c2, ?_⟩
        filter_upwards [h] with τ a
        linarith [a.2]
    refine ⟨c2 + c' + exp c', ?_⟩
    filter_upwards [hz, hl, eventually_ge_atTop 0] with τ ⟨a1, a2⟩ b ht
    have b1 := mn τ _ _ c' ht c0 a1
    have b2 := up τ _ _ c' ht f a2
    set w := C.ψ (V τ + exp τ * (x - y1)) + κ * τ * (γ ⬝ᵥ (D i).z)
    have e0 : log (par V y1 κ γ τ 0) = τ := log_exp τ
    have hh : minLaw.h w = w - exp w := rfl
    have w1 : -max (-w) 0 ≤ w := by linarith [le_max_left (-w) 0]
    rw [e0, hh]
    linarith [exp_le_exp.2 b2]
  · rename_i x
    have e1 : ∀ w : ℝ, log (1 - minLaw.F w) = -exp w := fun w => by show log (1 - (1 - exp (-exp w))) = _; rw [sub_sub_cancel, log_exp]
    rcases le_or_gt y1 x with hx | hx
    · obtain ⟨c', c0, hz⟩ := zz x hx
      refine ⟨exp c', ?_⟩
      filter_upwards [hz, eventually_ge_atTop 0] with τ ⟨_, a2⟩ ht
      rw [e1]; linarith [exp_le_exp.2 (up τ _ _ c' ht (f hx) a2)]
    · refine ⟨1, ?_⟩
      filter_upwards [before_curve hC hP hx (κ * (γ ⬝ᵥ (D i).z)) 0] with τ a
      rw [e1]; linarith [exp_le_one_iff.2 (show C.ψ (V τ + exp τ * (x - y1)) + κ * τ * (γ ⬝ᵥ (D i).z) ≤ 0 by linarith)]
  · rename_i x
    obtain ⟨c', c0, hz⟩ := zz x (fnd x (.inr (.inl hs)))
    refine ⟨c' + 1, ?_⟩
    filter_upwards [hz, eventually_ge_atTop 0] with τ ⟨a1, _⟩ ht
    have b1 := mn τ _ _ c' ht c0 a1
    linarith [found_low (C.ψ (V τ + exp τ * (x - y1)) + κ * τ * (γ ⬝ᵥ (D i).z))]
  · rename_i l r
    have hr1 := fnd r (.inr (.inr ⟨l, hs⟩))
    obtain ⟨c', c0, hz⟩ := zz r hr1
    obtain ⟨η, η0, hη⟩ := rise_between hC hP hθ hr hr1
    -- the first number is bounded from above
    obtain ⟨cl, hl⟩ : ∃ cl, ∀ᶠ τ in atTop, C.ψ (V τ + exp τ * (l - y1)) + κ * τ * (γ ⬝ᵥ (D i).z) ≤ cl := by
      rcases le_or_gt y1 l with hx | hx
      · obtain ⟨c'', _, hz'⟩ := zz l hx
        refine ⟨c'', ?_⟩
        filter_upwards [hz', eventually_ge_atTop 0] with τ ⟨_, a2⟩ ht using up τ _ _ c'' ht (f hx) a2
      · refine ⟨0, ?_⟩
        filter_upwards [before_curve hC hP hx (κ * (γ ⬝ᵥ (D i).z)) 0] with τ a
        linarith
    refine ⟨c' + (1 + |log (1 - exp (-η))| + exp cl), ?_⟩
    filter_upwards [hz, hη, hl, eventually_ge_atTop 0] with τ ⟨a1, _⟩ a3 a4 ht
    have b1 := mn τ _ _ c' ht c0 a1
    have b2 := range_low η0 (zl := C.ψ (V τ + exp τ * (l - y1)) + κ * τ * (γ ⬝ᵥ (D i).z)) (zr := C.ψ (V τ + exp τ * (r - y1)) + κ * τ * (γ ⬝ᵥ (D i).z)) (by linarith) a4
    linarith

/-- **Theorem 11** of regressions.rst (the hazards: no upper limit). Let `y1` be the earliest age at which some unit failed or was found failed. If `κ F(θ) < n_1 min(1, 1 - θ)` for some `θ < 1` (written with `κ` on the other side), the likelihood is above any number somewhere. -/
theorem haz_no_limit (hC : Haz C κ k) (hD : ∀ i, (D i).Legal) (hy : IsLeast {x | FoundAt D x} y1) {θ : ℝ} (hθ : θ < 1) (hF : leastCost D y1 θ < ((firstWeight D y1 * min 1 (1 - θ) / κ : ℝ) : EReal)) (B : ℝ) :
    ∃ q : Fin (p + 2) → ℝ, 0 < q 0 ∧ B < bentLik minLaw C D q := by
  have κ0 := hC.κpos
  obtain ⟨γ, hγ⟩ := iInf_lt_iff.1 hF
  obtain ⟨hf, hc⟩ := iInf_lt_iff.1 hγ
  rw [EReal.coe_lt_coe_iff, lt_div_iff₀ κ0] at hc
  obtain ⟨V, c, hP⟩ := path_exists hC hθ
  choose b hb using row_low hC hD hy hθ hP hf
  set δ := ∑ i, (D i).n * slopeOf y1 κ θ γ (D i) with hδ
  have dpos : 0 < δ := by
    have e : δ = firstWeight D y1 * min 1 (1 - θ) - κ * cost D y1 θ 1 γ := by
      rw [hδ, firstWeight, cost, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      unfold slopeOf
      cases (D i).seen <;> simp only
      · split <;> ring
      all_goals ring
    rw [e]; linarith
  have all := (eventually_all (l := atTop)).2 hb
  have big : Tendsto (fun τ => δ * τ) atTop atTop := tendsto_id.const_mul_atTop dpos
  obtain ⟨τ, h1, h2⟩ := (all.and (big.eventually (eventually_gt_atTop (B + ∑ i, (D i).n * b i)))).exists
  refine ⟨par V y1 κ γ τ, exp_pos τ, ?_⟩
  have h3 : ∑ i, (D i).n * (slopeOf y1 κ θ γ (D i) * τ - b i) ≤ bentLik minLaw C D (par V y1 κ γ τ) := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h1 i) (hD i).1.le
  have e : ∑ i, (D i).n * (slopeOf y1 κ θ γ (D i) * τ - b i) = δ * τ - ∑ i, (D i).n * b i := by
    rw [hδ, Finset.sum_mul, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  linarith

end Surpyval.RegressionsNoLimit

#print axioms Surpyval.RegressionsNoLimit.haz_no_limit
