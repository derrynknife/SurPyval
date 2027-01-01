import SurpyvalProofs.OffsetWindowCorner

/-!
# The best Weibull with an offset in windows: large shapes

**Theorem 11f** of `docs/proofs/offsets_mixtures.rst`, in the page's coordinates: a ceiling for every `b ≥ b₀`, by the place `T` at which the cumulative hazard is `1`.

* A `PlaceCell` has the strip `s₁ ≤ s ≤ s₂`, the number `b₀`, the first known age `e₀`, `T₀`, and the stretch `(T₁, T₂]` of places; `T₁ = -∞` is the page's `J₀`, the places from the offset to
  `T₂ = T₀`, and `T₂ = ∞` its last stretch. `PlaceCell.Good` is what the page asks of them. `one_hazard_place` says that every law has one place.
* `cellAge` is the page's `g`, `share` its `π`, and `fall`, `push` and `ceil` are `φ`, `ψ` and `τ`, by the page's list of rows, the first that a row meets. In `ceil` the greatest
  `-log (1 + s d)` over the strip, or the other `λ` of the page, is a number `lam` of the row, and `LamOk` says what it has to be. (Over a strip that ends at `s∞` there is no such number for some
  rows at `e₀`, and then no ceiling of this kind: on the page it is infinite.)
* `row_below_line` is what one row adds, for any `b ≥ b₀`; **`sharp_ceiling`** the theorem. **`sharp_strip`** puts the stretches of places together. `sharp_can_hold` is an example.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-! ## The coordinate `y` in the age -/

/-- `y(d; s)` has the slope `1 / (1 + s d)` in the age. -/
lemma farAge_deriv_age {s d : ℝ} (h : 0 < 1 + s * d) : HasDerivAt (fun d => farAge s d) (1 / (1 + s * d)) d := by
  rcases eq_or_ne s 0 with rfl | hs
  · have e : (fun d => farAge 0 d) = fun d => d := funext fun d => by simp [farAge]
    rw [e]; simpa using hasDerivAt_id' d
  · have h1 : HasDerivAt (fun d => 1 + s * d) s d := by simpa using ((hasDerivAt_id d).const_mul s).const_add 1
    have h2 := (h1.log h.ne').div_const s
    have e : (fun d => farAge s d) = fun d => log (1 + s * d) / s := funext fun d => by rw [farAge, ite_eq_right hs]
    rw [e]
    refine h2.congr_deriv ?_
    field_simp

lemma farAge_zero (s : ℝ) : farAge s 0 = 0 := by unfold farAge; split_ifs <;> simp

/-- `s y(d; s) = log (1 + s d)`. -/
lemma mul_farAge (s d : ℝ) : s * farAge s d = log (1 + s * d) := by
  unfold farAge
  split_ifs with h
  · simp [h]
  · field_simp

/-- The page's `g(d)`: `y(d; s₁)` for `d ≤ 0` and `y(d; s₂)` for `d > 0`. -/
noncomputable def cellAge (s₁ s₂ d : ℝ) : ℝ := if d ≤ 0 then farAge s₁ d else farAge s₂ d

section Gap

variable {s s₁ s₂ d d' : ℝ}

/-- A gap in `y` is least at the end of the strip that `g` takes: on one side of `0`. -/
lemma gap_side {σ : ℝ} (hdd : d' ≤ d) (h : ∀ v ∈ Icc d' d, 0 < 1 + s * v ∧ 0 < 1 + σ * v ∧ s * v ≤ σ * v) : farAge σ d - farAge σ d' ≤ farAge s d - farAge s d' := by
  have h1 : MonotoneOn (fun v => farAge s v - farAge σ v) (Icc d' d) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun v hv => ((farAge_deriv_age (h v hv).1).sub (farAge_deriv_age (h v hv).2.1)).continuousAt.continuousWithinAt) ?_ ?_
    · intro v hv
      have hv := interior_subset hv
      exact ((farAge_deriv_age (h v hv).1).sub (farAge_deriv_age (h v hv).2.1)).differentiableAt.differentiableWithinAt
    · intro v hv
      obtain ⟨k1, k2, k3⟩ := h v (interior_subset hv)
      have e : deriv (fun v => farAge s v - farAge σ v) v = 1 / (1 + s * v) - 1 / (1 + σ * v) := ((farAge_deriv_age k1).sub (farAge_deriv_age k2)).deriv
      rw [e, sub_nonneg]
      exact one_div_le_one_div_of_le k1 (by linarith)
  have h2 := h1 (left_mem_Icc.mpr hdd) (right_mem_Icc.mpr hdd) hdd
  simp only at h2; linarith

/-- **The gap in `g` is the least over the strip.** -/
lemma cellAge_gap (h0 : 0 ≤ s₁) (h1 : s₁ ≤ s) (h2 : s ≤ s₂) (hdd : d' ≤ d) (hd : 0 < 1 + s * d') : cellAge s₁ s₂ d - cellAge s₁ s₂ d' ≤ farAge s d - farAge s d' := by
  have hs : 0 ≤ s := h0.trans h1
  have neg : ∀ v, d' ≤ v → v ≤ 0 → 0 < 1 + s * v ∧ 0 < 1 + s₁ * v ∧ s * v ≤ s₁ * v := fun v k1 k2 => by
    have k3 := mul_le_mul_of_nonneg_left k1 hs
    have k4 := mul_le_mul_of_nonpos_right h1 k2
    exact ⟨by linarith, by linarith, k4⟩
  have pos : ∀ v, 0 ≤ v → 0 < 1 + s * v ∧ 0 < 1 + s₂ * v ∧ s * v ≤ s₂ * v := fun v k1 => by
    have k3 := mul_nonneg hs k1
    have k4 := mul_le_mul_of_nonneg_right h2 k1
    exact ⟨by linarith, by linarith, k4⟩
  unfold cellAge
  split_ifs with k1 k2 k2
  · exact gap_side hdd fun v hv => neg v hv.1 (hv.2.trans k1)
  · linarith
  · have a1 := gap_side (s := s) (σ := s₁) (d := 0) (d' := d') k2 fun v hv => neg v hv.1 hv.2
    have a2 := gap_side (s := s) (σ := s₂) (d := d) (d' := 0) (not_le.mp k1).le fun v hv => pos v hv.1
    rw [farAge_zero, farAge_zero] at a1 a2
    linarith
  · exact gap_side hdd fun v hv => pos v ((not_le.mp k2).le.trans hv.1)

/-- `g` rises. -/
lemma cellAge_lt (h0 : 0 ≤ s₁) (h2 : s₁ ≤ s₂) (hdd : d' < d) (hd : 0 < 1 + s₁ * d') : cellAge s₁ s₂ d' < cellAge s₁ s₂ d := by
  have hs : 0 ≤ s₂ := h0.trans h2
  unfold cellAge
  split_ifs with k2 k1 k1
  · exact farAge_lt h0 hd hdd
  · have a1 : farAge s₁ d' ≤ 0 := by
      rcases k2.eq_or_lt with rfl | k2
      · rw [farAge_zero]
      · have := farAge_lt h0 hd k2; rw [farAge_zero] at this; exact this.le
    have a2 := farAge_lt (s := s₂) (d := 0) (e := d) hs (by simp) (not_le.mp k1)
    rw [farAge_zero] at a2; linarith
  · linarith
  · exact farAge_lt hs (by have := mul_nonneg hs (not_le.mp k2).le; linarith) hdd

lemma cellAge_le (h0 : 0 ≤ s₁) (h2 : s₁ ≤ s₂) (hdd : d' ≤ d) (hd : 0 < 1 + s₁ * d') : cellAge s₁ s₂ d' ≤ cellAge s₁ s₂ d := by
  rcases hdd.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (cellAge_lt h0 h2 h hd).le

end Gap

/-! ## Three functions against the log of their argument -/

/-- `ψ(z) = z - 1 + η(z)`, how fast `log η` falls in `log z`. -/
noncomputable def pushOf (z : ℝ) : ℝ := z - 1 + etaOf z

lemma pushOf_pos {z : ℝ} (hz : 0 < z) : 0 < pushOf z := by have := restOf_neg hz; unfold pushOf; linarith

/-- `log η(z e^u) ≤ log η(z) - u ψ(z)` for `u ≥ 0`. -/
lemma log_eta_falls {z u : ℝ} (hz : 0 < z) (hu : 0 ≤ u) : log (etaOf (z * exp u)) ≤ log (etaOf z) - u * pushOf z := by
  have hd : ∀ v : ℝ, HasDerivAt (fun v => log (etaOf (z * exp v)) + v * pushOf z) (-pushOf (z * exp v) + pushOf z) v := fun v => by
    have e : (fun v => log (etaOf (z * exp v))) = fun v => (log z + v) - exp (log z + v) - log (1 - exp (-exp (log z + v))) := funext fun v => by
      rw [log_etaOf (mul_pos hz (exp_pos v)), log_mul hz.ne' (exp_ne_zero v), log_exp, exp_add, exp_log hz]
    have h1 : HasDerivAt (fun v => log z + v) 1 v := (hasDerivAt_id v).const_add _
    have h2 : HasDerivAt (fun v => log (1 - exp (-exp (log z + v)))) (etaOf (exp (log z + v))) v := by
      exact ((logFail_in_log (log z + v)).comp v h1).congr_deriv (mul_one _)
    have h3 := ((h1.sub h1.exp).sub h2).add ((hasDerivAt_id v).mul_const (pushOf z))
    have e2 : (fun v => log (etaOf (z * exp v)) + v * pushOf z) = fun v => ((log z + v) - exp (log z + v) - log (1 - exp (-exp (log z + v)))) + v * pushOf z :=
      funext fun v => by rw [congrFun e v]
    rw [e2]
    refine HasDerivAt.congr_deriv (f := fun v => ((log z + v) - exp (log z + v) - log (1 - exp (-exp (log z + v)))) + v * pushOf z) h3 ?_
    have e3 : exp (log z + v) = z * exp v := by rw [exp_add, exp_log hz]
    simp only [e3, pushOf]; ring
  have hm : AntitoneOn (fun v => log (etaOf (z * exp v)) + v * pushOf z) (Ici 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun v _ => (hd v).continuousAt.continuousWithinAt) (fun v _ => (hd v).differentiableAt.differentiableWithinAt) fun v hv => ?_
    have hv : 0 ≤ v := interior_subset hv
    rw [(hd v).deriv]
    have h1 : z ≤ z * exp v := le_mul_of_one_le_right hz.le (one_le_exp hv)
    have h2 := restOf_anti hz h1
    unfold pushOf; linarith
  have := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr hu) hu
  simp only [exp_zero, mul_one, zero_mul, add_zero] at this
  linarith

/-- `log (1 - e^(-z e^(-u))) ≤ log (1 - e^(-z)) - u η(z)` for `u ≥ 0`. -/
lemma log_fail_falls {z u : ℝ} (hz : 0 < z) (hu : 0 ≤ u) : log (1 - exp (-(z * exp (-u)))) ≤ log (1 - exp (-z)) - u * etaOf z := by
  have hd : ∀ v : ℝ, HasDerivAt (fun v => log (1 - exp (-(z * exp (-v)))) + v * etaOf z) (-etaOf (z * exp (-v)) + etaOf z) v := fun v => by
    have h1 : HasDerivAt (fun v => log z + -v) (-1) v := (hasDerivAt_id v).neg.const_add _
    have h2 := ((logFail_in_log (log z + -v)).comp v h1).add ((hasDerivAt_id v).mul_const (etaOf z))
    have e : ∀ v, exp (log z + -v) = z * exp (-v) := fun v => by rw [exp_add, exp_log hz]
    have e2 : (fun v => log (1 - exp (-(z * exp (-v)))) + v * etaOf z) = fun v => log (1 - exp (-exp (log z + -v))) + v * etaOf z := funext fun v => by rw [e]
    rw [e2]
    refine HasDerivAt.congr_deriv (f := fun v => log (1 - exp (-exp (log z + -v))) + v * etaOf z) h2 ?_
    rw [e]; ring
  have hm : AntitoneOn (fun v => log (1 - exp (-(z * exp (-v)))) + v * etaOf z) (Ici 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun v _ => (hd v).continuousAt.continuousWithinAt) (fun v _ => (hd v).differentiableAt.differentiableWithinAt) fun v hv => ?_
    have hv : 0 ≤ v := interior_subset hv
    rw [(hd v).deriv]
    have h1 : z * exp (-v) ≤ z := mul_le_of_le_one_right hz.le (exp_le_one_iff.mpr (by linarith))
    have h2 := etaOf_anti (mul_pos hz (exp_pos (-v))) h1
    linarith
  have := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr hu) hu
  simp only [neg_zero, exp_zero, mul_one, zero_mul, add_zero] at this
  linarith

/-- `k = -log (1 - 1 / e)`. -/
noncomputable def windowGain : ℝ := -log (1 - exp (-1))

lemma one_sub_inv_pos : 0 < 1 - exp (-1 : ℝ) := by rw [sub_pos, exp_lt_one_iff]; norm_num

lemma windowGain_nonneg : 0 ≤ windowGain := by
  have := log_nonpos one_sub_inv_pos.le (by linarith [exp_pos (-1 : ℝ)])
  unfold windowGain; linarith

/-- `-log (1 - e^(-v)) ≤ k - log v` for `0 < v ≤ 1`. -/
lemma window_small {v : ℝ} (hv : 0 < v) (h1 : v ≤ 1) : -log (1 - exp (-v)) ≤ windowGain - log v := by
  have h2 : (1 - exp (-1)) * v ≤ 1 - exp (-v) := by
    have := convexOn_exp.2 (mem_univ (0:ℝ)) (mem_univ (-1:ℝ)) (by linarith : 0 ≤ 1 - v) hv.le (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one, mul_neg] at this
    nlinarith
  have h3 := log_le_log (mul_pos one_sub_inv_pos hv) h2
  rw [log_mul one_sub_inv_pos.ne' hv.ne'] at h3
  unfold windowGain; linarith

/-- The chance of a unit found failed by a share `ρ` of `R` rises with `R`; at `R = 1` it is `(1 - e^(-ρ)) / (1 - 1 / e)`. -/
lemma found_share {ρ R : ℝ} (hρ : 0 < ρ) (hρ1 : ρ ≤ 1) (hR : 0 < R) (hR1 : R ≤ 1) : log (1 - exp (-(ρ * R))) - log (1 - exp (-R)) ≤ log (1 - exp (-ρ)) + windowGain := by
  have hd : ∀ v : ℝ, HasDerivAt (fun v => log (1 - exp (-exp (log ρ + v))) - log (1 - exp (-exp v))) (etaOf (ρ * exp v) - etaOf (exp v)) v := fun v => by
    have h1 : HasDerivAt (fun v => log ρ + v) 1 v := (hasDerivAt_id v).const_add _
    refine (((logFail_in_log (log ρ + v)).comp v h1).sub (logFail_in_log v)).congr_deriv ?_
    rw [exp_add, exp_log hρ, mul_one]
  have hm : Monotone fun v => log (1 - exp (-exp (log ρ + v))) - log (1 - exp (-exp v)) := by
    refine monotone_of_deriv_nonneg (fun v => (hd v).differentiableAt) fun v => ?_
    rw [(hd v).deriv, sub_nonneg]
    exact etaOf_anti (mul_pos hρ (exp_pos v)) (mul_le_of_le_one_left (exp_pos v).le hρ1)
  have h := hm (log_nonpos hR.le hR1)
  simp only [exp_add, exp_log hρ, exp_log hR, exp_zero, mul_one] at h
  unfold windowGain; linarith

/-! ## The stretch of places, and the numbers of the rows -/

/-- The strip `s₁ ≤ s ≤ s₂`, the number `b₀`, and a stretch `(T₁, T₂]` of places. `T₁ = -∞` is the page's `J₀`, from the offset on. Ages are `d = (t - m) / u`. -/
structure PlaceCell where
  /-- the middle of the ages -/
  m : ℝ
  /-- the unit of age -/
  u : ℝ
  /-- the least `s` -/
  s₁ : ℝ
  /-- the greatest `s` -/
  s₂ : ℝ
  /-- the least `b` -/
  b₀ : ℝ
  /-- the first known age -/
  e₀ : ℝ
  /-- an age between that and every later one -/
  T₀ : ℝ
  /-- the start of the stretch of places -/
  T₁ : WithBot ℝ
  /-- its end -/
  T₂ : WithTop ℝ

/-- An age of a row: its `l`, `p`, `q`, `r` or `x`. -/
def WindowRow.HasAge (row : WindowRow) (t : ℝ) : Prop := row.l = t ∨ row.known = t ∨ row.r = t ∨ ∃ q, row.seen = .range t q

/-- The earlier of an age and the end of a window. -/
noncomputable def cutEnd (t : ℝ) : WithTop ℝ → ℝ
  | ⊤ => t
  | (r : ℝ) => min t r

namespace PlaceCell

variable (c : PlaceCell)

/-- The same strip, `b₀`, `e₀` and `T₀`, with another stretch of places. -/
def on (T₁ : WithBot ℝ) (T₂ : WithTop ℝ) : PlaceCell := { c with T₁ := T₁, T₂ := T₂ }

/-- The age `t` in the chart. -/
noncomputable def age (t : ℝ) : ℝ := (t - c.m) / c.u

/-- `g` at the age `t`. -/
noncomputable def g (t : ℝ) : ℝ := cellAge c.s₁ c.s₂ (c.age t)

/-- **What the page asks**: `0 ≤ s₁ ≤ s₂ ≤ s∞`, `b₀ > 0`, `e₀` the first known age, `T₀` beyond it and before every other age after it; and either `T₀ ≤ T₁`, or `J₀`, the places from the offset to
`T₂ = T₀`. -/
structure Good {ι : Type*} (rows : ι → WindowRow) : Prop where
  unit : 0 < c.u
  start : 0 ≤ c.s₁
  strip : c.s₁ ≤ c.s₂
  last : 0 ≤ 1 + c.s₂ * c.age c.e₀
  shape : 0 < c.b₀
  first : FirstKnown rows c.e₀
  beyond : c.e₀ < c.T₀
  next : ∀ i t, (rows i).HasAge t → c.e₀ < t → c.T₀ < t
  places : (∃ t : ℝ, c.T₁ = t ∧ c.T₀ ≤ t ∧ (t : WithTop ℝ) < c.T₂) ∨ (c.T₁ = ⊥ ∧ c.T₂ = c.T₀)

open Classical in
/-- The page's `π`: `1 - e^(-b₀ (g(t) - g(l)))`, and `1` where `l = -∞` or the offset is past `l` for all `s ≥ s₁`. -/
noncomputable def share : WithBot ℝ → ℝ → ℝ
  | ⊥, _ => 1
  | (l : ℝ), t => if 1 + c.s₁ * c.age l ≤ 0 then 1 else 1 - exp (-(c.b₀ * (c.g t - c.g l)))

@[simp] lemma share_bot (t : ℝ) : c.share ⊥ t = 1 := rfl

open Classical in
lemma share_coe (l t : ℝ) : c.share (l : WithBot ℝ) t = if 1 + c.s₁ * c.age l ≤ 0 then 1 else 1 - exp (-(c.b₀ * (c.g t - c.g l))) := rfl

/-- `z` of an age `t` after `T₂`: `π e^(b₀ (g(t) - g(T₂)))`. -/
noncomputable def beyondZ (l : WithBot ℝ) (t t₂ : ℝ) : ℝ := c.share l t * exp (c.b₀ * (c.g t - c.g t₂))

/-- The rows of the page's list, in its order. -/
inductive Kind where
  /-- exact, `x < T₁`, with that `T₁` -/
  | exactBefore (x t₁ : ℝ)
  /-- exact, `x > T₂`, with that `T₂` -/
  | exactAfter (x t₂ : ℝ)
  /-- on `J₀`, exact, `x = e₀ < r` -/
  | exactFirst (x : ℝ)
  /-- exact otherwise -/
  | exactElse (x : ℝ)
  /-- a range with `q < T₁`, `q < r` -/
  | rangeBefore (q t₁ : ℝ)
  /-- a range with `p > T₂`, `p > l` -/
  | rangeAfter (p t₂ : ℝ)
  /-- any other -/
  | other

/-- The row is of this kind: the first of the page's list that it meets. -/
def IsKind (row : WindowRow) : Kind → Prop
  | .exactBefore x t₁ => row.seen = .exact x ∧ c.T₁ = t₁ ∧ x < t₁
  | .exactAfter x t₂ => row.seen = .exact x ∧ (x : WithBot ℝ) ≥ c.T₁ ∧ c.T₂ = t₂ ∧ t₂ < x
  | .exactFirst x => row.seen = .exact x ∧ c.T₁ = ⊥ ∧ x = c.e₀ ∧ (x : WithTop ℝ) < row.r
  | .exactElse x => row.seen = .exact x ∧ (x : WithBot ℝ) ≥ c.T₁ ∧ (x : WithTop ℝ) ≤ c.T₂ ∧ ¬(c.T₁ = ⊥ ∧ x = c.e₀ ∧ (x : WithTop ℝ) < row.r)
  | .rangeBefore q t₁ => (∃ p, row.seen = .range p q) ∧ c.T₁ = t₁ ∧ q < t₁ ∧ (q : WithTop ℝ) < row.r
  | .rangeAfter p t₂ => (∃ q, row.seen = .range p q) ∧ c.T₂ = t₂ ∧ t₂ < p ∧ row.l < p
  | .other => ∃ p q, row.seen = .range p q ∧ ¬(∃ t t₁ : ℝ, q = t ∧ c.T₁ = t₁ ∧ t < t₁ ∧ q < row.r) ∧ ¬∃ t t₂ : ℝ, p = t ∧ c.T₂ = t₂ ∧ t₂ < t ∧ row.l < p

/-- The fall `φ`. -/
noncomputable def fall (row : WindowRow) : Kind → ℝ
  | .exactBefore x t₁ => c.g (cutEnd t₁ row.r) - c.g x
  | .exactAfter x t₂ => pushOf (c.beyondZ row.l x t₂) * (c.g x - c.g t₂)
  | .exactFirst _ => 0
  | .exactElse _ => 0
  | .rangeBefore q t₁ => etaOf (exp (-(c.b₀ * (c.g (cutEnd t₁ row.r) - c.g q)))) * (c.g (cutEnd t₁ row.r) - c.g q)
  | .rangeAfter p t₂ => c.beyondZ row.l p t₂ * (c.g p - c.g t₂)
  | .other => 0

/-- The push `ψ`. -/
noncomputable def push (row : WindowRow) : Kind → ℝ
  | .exactAfter x t₂ => pushOf (c.beyondZ row.l x t₂)
  | .rangeAfter p t₂ => c.beyondZ row.l p t₂
  | _ => 0

/-- The number `τ`, with `lam` for the greatest `-log (1 + s d)` or the other `λ` of the page. -/
noncomputable def ceil (row : WindowRow) (lam : ℝ) : Kind → ℝ
  | .exactBefore x t₁ => log c.b₀ - log (c.share row.l x) + lam - c.b₀ * (c.g (cutEnd t₁ row.r) - c.g x) + (if row.r = ⊤ then 0 else windowGain)
  | .exactAfter x t₂ => log c.b₀ - log (c.share row.l x) + lam + log (etaOf (c.beyondZ row.l x t₂))
  | .exactFirst x => log c.b₀ - log (c.share row.l x) + windowGain + lam
  | .exactElse x => log c.b₀ - log (c.share row.l x) + lam
  | .rangeBefore q t₁ => log (1 - exp (-exp (-(c.b₀ * (c.g (cutEnd t₁ row.r) - c.g q))))) + windowGain
  | .rangeAfter p t₂ => -c.beyondZ row.l p t₂
  | .other => 0

/-- `lam` is at least `-log (1 + s d)` at the age `t` for every offset of the strip that is before `e₀`. (The page has the greatest of them, which is the least such number.) -/
def Most (t lam : ℝ) : Prop := ∀ s ∈ Icc c.s₁ c.s₂, 0 < 1 + s * c.age c.e₀ → -log (1 + s * c.age t) ≤ lam

/-- **What `lam` is**: the greatest `-log (1 + s d)` at `x`, or at `T₀` for a row at `e₀` on `J₀`. For an exact row with `x < T₁` and `d_x < 0` it can also be
`s₂ (y(r₁; s₁) - y(r₁; s₂) - g(x))`, the difference raised to `0` if it is less, for an `r₁` that the offset at `s₂` is before. -/
def LamOk (row : WindowRow) (lam : ℝ) : Kind → Prop
  | .exactBefore x t₁ => c.Most x lam ∨
      (c.age x < 0 ∧ 0 < 1 + c.s₂ * c.age (cutEnd t₁ row.r) ∧
        lam = c.s₂ * (max (farAge c.s₁ (c.age (cutEnd t₁ row.r)) - farAge c.s₂ (c.age (cutEnd t₁ row.r))) 0 - c.g x))
  | .exactAfter x _ => c.Most x lam
  | .exactFirst _ => c.Most c.T₀ lam
  | .exactElse x => c.Most x lam
  | _ => True

/-- The weight of a row in the count `N₀`. -/
def firstWeight (row : WindowRow) : Kind → ℝ
  | .exactFirst _ => row.n
  | _ => 0

variable {c}

/-- Every row is of one kind of the list. -/
lemma some_kind (row : WindowRow) : ∃ k, c.IsKind row k := by
  classical
  cases e : row.seen with
  | exact x =>
    by_cases h1 : ∃ t₁ : ℝ, c.T₁ = t₁ ∧ x < t₁
    · obtain ⟨t₁, h1, h2⟩ := h1; exact ⟨.exactBefore x t₁, e, h1, h2⟩
    have h1' : (x : WithBot ℝ) ≥ c.T₁ := by
      cases h : c.T₁ with
      | bot => exact bot_le
      | coe t => exact WithBot.coe_le_coe.mpr (not_lt.mp fun h2 => h1 ⟨t, h, h2⟩)
    by_cases h2 : ∃ t₂ : ℝ, c.T₂ = t₂ ∧ t₂ < x
    · obtain ⟨t₂, h2, h3⟩ := h2; exact ⟨.exactAfter x t₂, e, h1', h2, h3⟩
    have h2' : (x : WithTop ℝ) ≤ c.T₂ := by
      cases h : c.T₂ with
      | top => exact le_top
      | coe t => exact WithTop.coe_le_coe.mpr (not_lt.mp fun h3 => h2 ⟨t, h, h3⟩)
    by_cases h3 : c.T₁ = ⊥ ∧ x = c.e₀ ∧ (x : WithTop ℝ) < row.r
    · exact ⟨.exactFirst x, e, h3⟩
    · exact ⟨.exactElse x, e, h1', h2', h3⟩
  | range p q =>
    by_cases h1 : ∃ t t₁ : ℝ, q = t ∧ c.T₁ = t₁ ∧ t < t₁ ∧ q < row.r
    · obtain ⟨t, t₁, rfl, h2, h3, h4⟩ := h1; exact ⟨.rangeBefore t t₁, ⟨p, e⟩, h2, h3, h4⟩
    by_cases h2 : ∃ t t₂ : ℝ, p = t ∧ c.T₂ = t₂ ∧ t₂ < t ∧ row.l < p
    · obtain ⟨t, t₂, rfl, h2, h3, h4⟩ := h2; exact ⟨.rangeAfter t t₂, ⟨q, e⟩, h2, h3, h4⟩
    · exact ⟨.other, p, q, e, h1, h2⟩

end PlaceCell

/-! ## The place of a law -/

/-- **Every law has one place `T` with `H(T) = 1`, beyond its offset.** -/
theorem one_hazard_place {s b : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (a : ℝ) : ∃! d, 0 < 1 + s * d ∧ chartCum s a b d = 1 := by
  have key : ∀ d, 0 < 1 + s * d → (chartCum s a b d = 1 ↔ farAge s d = -a / b) := fun d h => by
    rw [chartCum_ahead h, exp_eq_one_iff, eq_div_iff hb.ne']; constructor <;> intro h <;> linarith
  have hex : ∃ d, 0 < 1 + s * d ∧ farAge s d = -a / b := by
    rcases hs.eq_or_lt with rfl | hs
    · exact ⟨-a / b, by simp, by simp [farAge]⟩
    · refine ⟨(exp (s * (-a / b)) - 1) / s, ?_, ?_⟩
      · rw [mul_div_cancel₀ _ hs.ne']; linarith [exp_pos (s * (-a / b))]
      · rw [farAge, ite_eq_right hs.ne', mul_div_cancel₀ _ hs.ne', add_sub_cancel, log_exp]; field_simp
  obtain ⟨d, h1, h2⟩ := hex
  refine ⟨d, ⟨h1, (key d h1).mpr h2⟩, fun d' ⟨h3, h4⟩ => ?_⟩
  have h5 := (key d' h3).mp h4
  rcases lt_trichotomy d' d with h | h | h
  · have := farAge_lt hs h3 h; linarith
  · exact h
  · have := farAge_lt hs h1 h; linarith

/-! ## What a row adds, for every `b ≥ b₀` -/

namespace PlaceCell

variable {ι : Type*} {rows : ι → WindowRow} {c : PlaceCell}

/-- The laws that the theorem is about: an offset of the strip before `e₀`, `b ≥ b₀`, `b ≥ s`, and the place `T` in the stretch. -/
structure Law (c : PlaceCell) (s a b T : ℝ) : Prop where
  strip : s ∈ Icc c.s₁ c.s₂
  before : 0 < 1 + s * c.age c.e₀
  large : c.b₀ ≤ b
  shape : s ≤ b
  ahead : 0 < 1 + s * c.age T
  place : chartCum s a b (c.age T) = 1
  after : c.T₁ < (T : WithBot ℝ)
  upto : (T : WithTop ℝ) ≤ c.T₂

/-- What is known of a row is known at `e₀` or later. -/
lemma Good.known_ge (hg : c.Good rows) {i : ι} {t : ℝ} (h : (rows i).known = t) : c.e₀ ≤ t := by
  have := hg.first.1 i; rw [h] at this; exact WithTop.coe_le_coe.mp this

section One

variable {s a b T : ℝ} (hg : c.Good rows) (hL : c.Law s a b T)

include hg

lemma Good.age_le {t t' : ℝ} (h : t ≤ t') : c.age t ≤ c.age t' := (div_le_div_iff_of_pos_right hg.unit).mpr (by linarith)

lemma Good.age_lt {t t' : ℝ} (h : t < t') : c.age t < c.age t' := (div_lt_div_iff_of_pos_right hg.unit).mpr (by linarith)

include hL

lemma Law.s_nonneg : 0 ≤ s := hg.start.trans hL.strip.1

lemma Law.b_pos : 0 < b := hg.shape.trans_le hL.large

/-- Once the offset is before an age it is before every later one. -/
lemma Law.ahead_up {t t' : ℝ} (h : t ≤ t') (ht : 0 < 1 + s * c.age t) : 0 < 1 + s * c.age t' := by
  have := mul_le_mul_of_nonneg_left (hg.age_le h) (hL.s_nonneg hg); linarith

lemma Law.ahead_known {t : ℝ} (h : c.e₀ ≤ t) : 0 < 1 + s * c.age t := hL.ahead_up hg h hL.before

lemma Law.first_ahead {t : ℝ} (h : 0 < 1 + s * c.age t) : 0 < 1 + c.s₁ * c.age t := by
  rcases le_or_gt 0 (c.age t) with h1 | h1
  · have := mul_nonneg hg.start h1; linarith
  · have := mul_le_mul_of_nonpos_right hL.strip.1 h1.le; linarith

omit hg in
lemma Law.cum {t : ℝ} (h : 0 < 1 + s * c.age t) : chartCum s a b (c.age t) = exp (b * (farAge s (c.age t) - farAge s (c.age T))) := by
  have h1 := hL.place
  rw [chartCum_ahead hL.ahead, exp_eq_one_iff] at h1
  rw [chartCum_ahead h]; congr 1; linarith

lemma Law.gap {t t' : ℝ} (h : t' ≤ t) (ht : 0 < 1 + s * c.age t') : c.g t - c.g t' ≤ farAge s (c.age t) - farAge s (c.age t') :=
  cellAge_gap hg.start hL.strip.1 hL.strip.2 (hg.age_le h) ht

lemma Law.age_up {t t' : ℝ} (h : t' ≤ t) (ht : 0 < 1 + s * c.age t') : farAge s (c.age t') ≤ farAge s (c.age t) := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (farAge_lt (hL.s_nonneg hg) ht (hg.age_lt h)).le

lemma Law.g_up {t t' : ℝ} (h : t' ≤ t) (ht : 0 < 1 + s * c.age t') : c.g t' ≤ c.g t := cellAge_le hg.start hg.strip (hg.age_le h) (hL.first_ahead hg ht)

/-- At least the share `π` of `H(t)` is after the start of the window. -/
lemma Law.share_le {l : WithBot ℝ} {t : ℝ} (hlt : l < t) (ht : 0 < 1 + s * c.age t) :
    0 < c.share l t ∧ c.share l t ≤ 1 ∧ atStart (fun t => chartCum s a b (c.age t)) l ≤ (1 - c.share l t) * chartCum s a b (c.age t) := by
  have hH : 0 < chartCum s a b (c.age t) := by rw [chartCum_ahead ht]; exact exp_pos _
  cases l with
  | bot => simp
  | coe l =>
    have hlt : l < t := WithBot.coe_lt_coe.mp hlt
    rw [atStart_coe]
    rw [share_coe]
    split_ifs with h1
    · have h2 : 1 + s * c.age l ≤ 0 := not_lt.mp fun h => absurd (hL.first_ahead hg h) (not_lt.mpr h1)
      rw [chartCum_past h2]; simp
    · have h3 : c.g l < c.g t := cellAge_lt hg.start hg.strip (hg.age_lt hlt) (not_le.mp h1)
      have h4 : 0 < c.b₀ * (c.g t - c.g l) := mul_pos hg.shape (by linarith)
      have h5 : exp (-(c.b₀ * (c.g t - c.g l))) < 1 := by rw [exp_lt_one_iff]; linarith
      refine ⟨by linarith, by linarith [exp_pos (-(c.b₀ * (c.g t - c.g l)))], ?_⟩
      rw [sub_sub_cancel]
      rcases lt_or_ge 0 (1 + s * c.age l) with h6 | h6
      · rw [hL.cum h6, hL.cum ht, ← exp_add, exp_le_exp]
        have h7 := hL.gap hg hlt.le h6
        have h8 := mul_le_mul hL.large h7 (by linarith) (hL.b_pos hg).le
        linarith
      · rw [chartCum_past h6]; positivity

end One

section Rows

variable {s a b T : ℝ} (hg : c.Good rows) (hL : c.Law s a b T) {row : WindowRow} (hr : row.Legal)

include hg hL hr

/-- **Any exact row**: `log b - log (1 + s d_x) - log π + log η(ξ)`, where `ξ = H(x) - L` is at least `π H(x)`. -/
lemma Law.exact_any {x : ℝ} (e : row.seen = .exact x) (hx : 0 < 1 + s * c.age x) :
    ∃ ξ, 0 < ξ ∧ c.share row.l x * chartCum s a b (c.age x) ≤ ξ ∧
      chartTerm row c.m c.u s a b ≤ log b - log (1 + s * c.age x) - log (c.share row.l x) + log (etaOf ξ) := by
  have hlx : row.l < x := by have := hr.2; rw [e] at this; exact this.1
  obtain ⟨-, h1, h2⟩ := chart_exact_order (a := a) hg.unit (hL.s_nonneg hg) (hL.b_pos hg) hr e hx
  obtain ⟨p1, p2, p3⟩ := hL.share_le hg hlx hx
  have hH : 0 < chartCum s a b (c.age x) := by rw [chartCum_ahead hx]; exact exp_pos _
  refine ⟨chartCum s a b (c.age x) - atStart (fun t => chartCum s a b (c.age t)) row.l, sub_pos.mpr h1, by linarith, ?_⟩
  rw [exact_term_eq e hx]
  have h3 := exact_gap_le h1 h2
  have h4 : log (c.share row.l x) + log (chartCum s a b (c.age x)) ≤ log (chartCum s a b (c.age x) - atStart (fun t => chartCum s a b (c.age t)) row.l) := by
    rw [← log_mul p1.ne' hH.ne']
    exact log_le_log (mul_pos p1 hH) (by linarith)
  unfold PlaceCell.age at *
  linarith

/-- **An exact row at or before the place**: with `w` the earlier of `T` and `r`, at most `log b - log (1 + s d_x) - log π - b (y(w) - y(x))`, and `k` more if `r < ∞`. -/
lemma Law.exact_before {x : ℝ} (e : row.seen = .exact x) (hx : 0 < 1 + s * c.age x) (hxT : x ≤ T) :
    x ≤ cutEnd T row.r ∧ chartTerm row c.m c.u s a b ≤
      log b - log (1 + s * c.age x) - log (c.share row.l x) - b * (farAge s (c.age (cutEnd T row.r)) - farAge s (c.age x)) + (if row.r = ⊤ then 0 else windowGain) := by
  have hlx : row.l < x := by have := hr.2; rw [e] at this; exact this.1
  have hxr : (x : WithTop ℝ) ≤ row.r := by have := hr.2; rw [e] at this; exact this.2
  obtain ⟨-, h1, h2⟩ := chart_exact_order (a := a) hg.unit (hL.s_nonneg hg) (hL.b_pos hg) hr e hx
  obtain ⟨p1, p2, p3⟩ := hL.share_le hg hlx hx
  have hH : 0 < chartCum s a b (c.age x) := by rw [chartCum_ahead hx]; exact exp_pos _
  have hlog : log (chartCum s a b (c.age x)) = b * (farAge s (c.age x) - farAge s (c.age T)) := by rw [hL.cum hx, log_exp]
  have hsh := log_nonpos p1.le p2
  rw [exact_term_eq e hx]
  cases hrr : row.r with
  | top =>
    refine ⟨hxT, ?_⟩
    simp only [cutEnd, ite_true, WithTop.map_top, logWithin_top]
    unfold PlaceCell.age at *
    linarith
  | coe r =>
    rw [hrr] at hxr
    have hxr : x ≤ r := WithTop.coe_le_coe.mp hxr
    have hxw : x ≤ min T r := le_min hxT hxr
    refine ⟨hxw, ?_⟩
    simp only [cutEnd, WithTop.coe_ne_top, ite_false, WithTop.map_coe]
    set w := min T r with hw
    have haw := hL.ahead_up hg hxw hx
    have hHw : chartCum s a b (c.age w) = exp (b * (farAge s (c.age w) - farAge s (c.age T))) := hL.cum haw
    have hw0 : 0 < chartCum s a b (c.age w) := by rw [hHw]; exact exp_pos _
    have hw1 : chartCum s a b (c.age w) ≤ 1 := by
      rw [← hL.place]; exact chartCum_le (hL.s_nonneg hg) (hL.b_pos hg) (hg.age_le (min_le_left _ _))
    have hwr : chartCum s a b (c.age w) ≤ chartCum s a b (c.age r) := chartCum_le (hL.s_nonneg hg) (hL.b_pos hg) (hg.age_le (min_le_right _ _))
    have hxw' : chartCum s a b (c.age x) ≤ chartCum s a b (c.age w) := chartCum_le (hL.s_nonneg hg) (hL.b_pos hg) (hg.age_le hxw)
    -- the window has at least the share of `H(w)`
    have h4 : c.share row.l x * chartCum s a b (c.age w) ≤ chartCum s a b (c.age r) - atStart (fun t => chartCum s a b (c.age t)) row.l := by
      have := mul_le_mul_of_nonneg_left hxw' (by linarith : 0 ≤ 1 - c.share row.l x)
      linarith
    have hv := mul_pos p1 hw0
    have h5 : -log (1 - exp (-(chartCum s a b (c.age r) - atStart (fun t => chartCum s a b (c.age t)) row.l))) ≤ windowGain - log (c.share row.l x) - log (chartCum s a b (c.age w)) := by
      have h6 := window_small hv ((mul_le_mul p2 hw1 hw0.le zero_le_one).trans (mul_one 1).le)
      rw [log_mul p1.ne' hw0.ne'] at h6
      have h7 : log (1 - exp (-(c.share row.l x * chartCum s a b (c.age w)))) ≤ log (1 - exp (-(chartCum s a b (c.age r) - atStart (fun t => chartCum s a b (c.age t)) row.l))) := by
        refine log_le_log ?_ ?_
        · rw [sub_pos, exp_lt_one_iff]; linarith
        · have := exp_le_exp.mpr (neg_le_neg h4); linarith
      linarith
    have h8 : log (chartCum s a b (c.age w)) = b * (farAge s (c.age w) - farAge s (c.age T)) := by rw [hHw, log_exp]
    rw [h8] at h5
    change atStart (fun t => chartCum s a b (c.age t)) row.l < chartCum s a b (c.age x) at h1
    change log b - log (1 + s * c.age x) + log (chartCum s a b (c.age x)) - (chartCum s a b (c.age x) - atStart (fun t => chartCum s a b (c.age t)) row.l) -
      log (1 - exp (-(chartCum s a b (c.age r) - atStart (fun t => chartCum s a b (c.age t)) row.l))) ≤ _
    linarith

end Rows

/-- What the place has over `T₂`, as the page's `j`: `0` on a stretch after `T₀`, and `y(T₀) - y(T)` on `J₀`. -/
structure Extra (c : PlaceCell) (s T j : ℝ) : Prop where
  nonneg : 0 ≤ j
  upto : ∀ t₂ : ℝ, c.T₂ = t₂ → j ≤ farAge s (c.age t₂) - farAge s (c.age T)
  first : c.T₁ = ⊥ → j = farAge s (c.age c.T₀) - farAge s (c.age T)

section Each

variable {s a b T j : ℝ} (hg : c.Good rows) (hL : c.Law s a b T)

include hg hL

lemma Law.extra : ∃ j, c.Extra s T j := by
  rcases hg.places with ⟨t, h1, -, -⟩ | ⟨h1, h2⟩
  · refine ⟨0, le_rfl, fun t₂ h => ?_, fun h => by rw [h1] at h; exact absurd h WithBot.coe_ne_bot⟩
    have h3 := hL.upto; rw [h] at h3
    linarith [hL.age_up hg (WithTop.coe_le_coe.mp h3) hL.ahead]
  · have h3 := hL.upto; rw [h2] at h3
    have h4 := hL.age_up hg (WithTop.coe_le_coe.mp h3) hL.ahead
    refine ⟨farAge s (c.age c.T₀) - farAge s (c.age T), by linarith, fun t₂ h => ?_, fun _ => rfl⟩
    rw [h2] at h; rw [WithTop.coe_injective h]

omit hL in
/-- `T₂` is beyond `e₀`. -/
lemma Good.end_beyond {t₂ : ℝ} (h : c.T₂ = t₂) : c.e₀ < t₂ := by
  rcases hg.places with ⟨t, -, h2, h3⟩ | ⟨-, h2⟩
  · rw [h] at h3; linarith [hg.beyond, WithTop.coe_lt_coe.mp h3]
  · rw [h] at h2; rw [WithTop.coe_injective h2]; exact hg.beyond

/-- An age after `T₂`: its cumulative hazard has the share `π e^(b₀ (g(t) - g(T₂)))` and more, by the growth from `b₀` to `b` and by `j`. -/
lemma Law.beyond_ge (hj : c.Extra s T j) {l : WithBot ℝ} {t t₂ : ℝ} (h2 : c.T₂ = t₂) (ht : t₂ < t) (hlt : l < t) :
    0 < c.beyondZ l t t₂ ∧ 0 ≤ (b - c.b₀) * (c.g t - c.g t₂) + b * j ∧
      c.beyondZ l t t₂ * exp ((b - c.b₀) * (c.g t - c.g t₂) + b * j) ≤ c.share l t * chartCum s a b (c.age t) := by
  have h3 := hL.ahead_known hg (Good.end_beyond hg h2).le
  have h4 := hL.ahead_up hg ht.le h3
  obtain ⟨p1, -, -⟩ := hL.share_le hg hlt h4
  have hb := hL.b_pos hg
  have g1 := hL.gap hg ht.le h3
  have g2 := hL.g_up hg ht.le h3
  have g3 := hj.upto t₂ h2
  refine ⟨mul_pos p1 (exp_pos _), add_nonneg (mul_nonneg (by linarith [hL.large]) (by linarith)) (mul_nonneg hb.le hj.nonneg), ?_⟩
  rw [beyondZ, mul_assoc, ← exp_add, hL.cum h4]
  refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) p1.le
  have := mul_le_mul_of_nonneg_left (add_le_add g1 g3) hb.le
  linarith

omit hg in
/-- The end `r₁` that the page takes before `T₁` is no later than the end `w` taken before the place, and no sooner than the age. -/
lemma Law.cut_le {x t₁ : ℝ} {r : WithTop ℝ} (h1 : c.T₁ = t₁) (hx : x ≤ t₁) (hxr : (x : WithTop ℝ) ≤ r) : t₁ ≤ T ∧ x ≤ cutEnd t₁ r ∧ cutEnd t₁ r ≤ cutEnd T r := by
  have h2 := hL.after; rw [h1] at h2
  have h3 : t₁ < T := WithBot.coe_lt_coe.mp h2
  refine ⟨h3.le, ?_⟩
  cases r with
  | top => exact ⟨hx, h3.le⟩
  | coe r => exact ⟨le_min hx (WithTop.coe_le_coe.mp hxr), min_le_min_right _ h3.le⟩

/-- **What one row adds, for any `b ≥ b₀`**: its number `τ`, `log b - log b₀` more for an exact one, `(b - b₀) φ` less, `b₀ j ψ` less, and `s j` more for a row at `e₀` on `J₀`. -/
theorem row_below_line (hj : c.Extra s T j) {i : ι} (hr : (rows i).Legal) {k : Kind} (hk : c.IsKind (rows i) k) {lam : ℝ} (hlam : c.LamOk (rows i) lam k) :
    (rows i).n * chartTerm (rows i) c.m c.u s a b ≤ (rows i).n * c.ceil (rows i) lam k + (rows i).exactWeight * (log b - log c.b₀) - (b - c.b₀) * ((rows i).n * c.fall (rows i) k) -
      c.b₀ * j * ((rows i).n * c.push (rows i) k) + firstWeight (rows i) k * (s * j) := by
  have hn := hr.1
  have hb := hL.b_pos hg
  have hs := hL.s_nonneg hg
  have hbb := hL.large
  have hlog : log c.b₀ ≤ log b := log_le_log hg.shape hbb
  have most : ∀ t, c.Most t lam → -log (1 + s * c.age t) ≤ lam := fun t h => h s hL.strip hL.before
  -- it is enough to have it for one unit
  have unit : ∀ {X E F P W : ℝ}, chartTerm (rows i) c.m c.u s a b ≤ X + E * (log b - log c.b₀) - (b - c.b₀) * F - c.b₀ * j * P + W * (s * j) →
      (rows i).n * chartTerm (rows i) c.m c.u s a b ≤ (rows i).n * X + (rows i).n * E * (log b - log c.b₀) - (b - c.b₀) * ((rows i).n * F) - c.b₀ * j * ((rows i).n * P) + (rows i).n * W * (s * j) :=
    fun h => (mul_le_mul_of_nonneg_left h hn.le).trans (le_of_eq (by ring))
  have exactW : ∀ x, (rows i).seen = .exact x → (rows i).exactWeight = (rows i).n * 1 := fun x e => by rw [WindowRow.exactWeight, e, mul_one]
  have rangeW : ∀ p q, (rows i).seen = .range p q → (rows i).exactWeight = (rows i).n * 0 := fun p q e => by rw [WindowRow.exactWeight, e, mul_zero]
  have zeroW : (0:ℝ) = (rows i).n * 0 := (mul_zero _).symm
  have exactAhead : ∀ x, (rows i).seen = .exact x → 0 < 1 + s * c.age x := fun x e => hL.ahead_known hg (hg.known_ge (i := i) (by rw [WindowRow.known, e]))
  cases k with
  | exactBefore x t₁ =>
    obtain ⟨e, h1, h2⟩ := hk
    have hx := exactAhead x e
    have hxr : (x : WithTop ℝ) ≤ (rows i).r := by have := hr.2; rw [e] at this; exact this.2
    obtain ⟨c1, c2, c3⟩ := hL.cut_le h1 h2.le hxr
    obtain ⟨d1, d2⟩ := hL.exact_before hg hr e hx (h2.le.trans c1)
    have hr1 := hL.ahead_up hg c2 hx
    have g1 := hL.gap hg c2 hx
    have g2 := hL.age_up hg c3 hr1
    have g3 := hL.g_up hg c2 hx
    simp only [ceil, fall, push, firstWeight]
    rw [exactW x e]
    refine (unit (X := log c.b₀ - log (c.share (rows i).l x) + lam - c.b₀ * (c.g (cutEnd t₁ (rows i).r) - c.g x) + (if (rows i).r = ⊤ then 0 else windowGain)) (E := 1)
      (F := c.g (cutEnd t₁ (rows i).r) - c.g x) (P := 0) (W := 0) ?_).trans (le_of_eq (by ring))
    suffices h : -log (1 + s * c.age x) - b * (farAge s (c.age (cutEnd T (rows i).r)) - farAge s (c.age x)) ≤ lam - b * (c.g (cutEnd t₁ (rows i).r) - c.g x) by linarith
    rcases hlam with h | ⟨h3, h4, rfl⟩
    · have := most x h
      have := mul_le_mul_of_nonneg_left (show c.g (cutEnd t₁ (rows i).r) - c.g x ≤ farAge s (c.age (cutEnd T (rows i).r)) - farAge s (c.age x) by linarith) hb.le
      linarith
    · -- the page's other `λ`
      set r₁ := cutEnd t₁ (rows i).r with hr₁
      set y₁ := farAge s (c.age r₁) with hy₁
      have k1 : -log (1 + s * c.age x) = -(s * farAge s (c.age x)) := by rw [mul_farAge]
      have k2 : c.g r₁ - y₁ ≤ max (farAge c.s₁ (c.age r₁) - farAge c.s₂ (c.age r₁)) 0 := by
        unfold g cellAge
        split_ifs with h5
        · refine le_max_of_le_left ?_
          linarith [age_anti hr1 h4 hL.strip.2]
        · refine le_max_of_le_right ?_
          linarith [age_anti hr1 h4 hL.strip.2]
      have k3 : 0 ≤ -c.g x := by
        have h5 := exactAhead x e
        have h6 := farAge_lt hg.start (hL.first_ahead hg h5) h3
        rw [farAge_zero] at h6
        unfold g cellAge; rw [ite_eq_left h3.le]; linarith
      have k4 : s * (c.g r₁ - y₁ - c.g x) ≤ c.s₂ * (max (farAge c.s₁ (c.age r₁) - farAge c.s₂ (c.age r₁)) 0 - c.g x) :=
        (mul_le_mul_of_nonneg_left (sub_le_sub_right k2 (c.g x)) hs).trans
          (mul_le_mul_of_nonneg_right hL.strip.2 (by linarith [le_max_right (farAge c.s₁ (c.age r₁) - farAge c.s₂ (c.age r₁)) 0]))
      have k5 := mul_le_mul_of_nonneg_left (show c.g r₁ - c.g x ≤ farAge s (c.age (cutEnd T (rows i).r)) - farAge s (c.age x) by linarith) (sub_nonneg.mpr hL.shape)
      have k6 := mul_le_mul_of_nonneg_left g2 hs
      rw [k1]
      linarith
  | exactAfter x t₂ =>
    obtain ⟨e, -, h1, h2⟩ := hk
    have hx := exactAhead x e
    have hlx : (rows i).l < x := by have := hr.2; rw [e] at this; exact this.1
    obtain ⟨ξ, x1, x2, x3⟩ := hL.exact_any hg hr e hx
    obtain ⟨z1, z2, z3⟩ := hL.beyond_ge hg hj h1 h2 hlx
    have z4 := etaOf_anti (mul_pos z1 (exp_pos _)) (z3.trans x2)
    have z5 := log_le_log (etaOf_pos x1) z4
    have z6 := log_eta_falls z1 z2
    have z7 := most x hlam
    have z8 := mul_nonneg (mul_nonneg (sub_nonneg.mpr hbb) hj.nonneg) (pushOf_pos z1).le
    simp only [ceil, fall, push, firstWeight]
    rw [exactW x e]
    refine (unit (X := log c.b₀ - log (c.share (rows i).l x) + lam + log (etaOf (c.beyondZ (rows i).l x t₂))) (E := 1)
      (F := pushOf (c.beyondZ (rows i).l x t₂) * (c.g x - c.g t₂)) (P := pushOf (c.beyondZ (rows i).l x t₂)) (W := 0) ?_).trans (le_of_eq (by ring))
    linarith
  | exactFirst x =>
    obtain ⟨e, h1, h2, h3⟩ := hk
    have hx := exactAhead x e
    have k0 := windowGain_nonneg
    have k1 := most c.T₀ hlam
    have hjf := hj.first h1
    have hsT : s * farAge s (c.age T) = s * farAge s (c.age c.T₀) - s * j := by rw [hjf]; ring
    rw [mul_farAge s (c.age c.T₀)] at hsT
    simp only [ceil, fall, push, firstWeight]
    rw [exactW x e]
    refine (unit (X := log c.b₀ - log (c.share (rows i).l x) + windowGain + lam) (E := 1) (F := 0) (P := 0) (W := 1) ?_).trans (le_of_eq (by ring))
    rcases le_or_gt x T with hxT | hxT
    · obtain ⟨-, d2⟩ := hL.exact_before hg hr e hx hxT
      -- the window goes on beyond `T₀`, so beyond the place
      have hw : cutEnd T (rows i).r = T := by
        cases hrr : (rows i).r with
        | top => rfl
        | coe r =>
          rw [hrr] at h3
          have h4 := hg.next i r (.inr (.inr (.inl hrr))) (by rw [← h2]; exact WithTop.coe_lt_coe.mp h3)
          have h5 := hL.upto
          rcases hg.places with ⟨t, h6, -⟩ | ⟨-, h6⟩
          · rw [h1] at h6; exact absurd h6 WithBot.bot_ne_coe
          · rw [h6] at h5; exact min_eq_left ((WithTop.coe_le_coe.mp h5).trans h4.le)
      rw [hw] at d2
      have k2 : (if (rows i).r = ⊤ then 0 else windowGain) ≤ windowGain := by split_ifs <;> linarith
      have k3 := mul_le_mul_of_nonneg_right hL.shape (sub_nonneg.mpr (hL.age_up hg hxT hx))
      have k4 := mul_farAge s (c.age x)
      linarith
    · obtain ⟨ξ, x1, x2, x3⟩ := hL.exact_any hg hr e hx
      have k2 := log_etaOf_neg x1
      have k3 := mul_le_mul_of_nonneg_left (hL.age_up hg hxT.le hL.ahead) hs
      have k4 := mul_farAge s (c.age x)
      linarith
  | exactElse x =>
    obtain ⟨e, -, -, -⟩ := hk
    have hx := exactAhead x e
    obtain ⟨ξ, x1, x2, x3⟩ := hL.exact_any hg hr e hx
    have k2 := log_etaOf_neg x1
    have k3 := most x hlam
    simp only [ceil, fall, push, firstWeight]
    rw [exactW x e]
    refine (unit (X := log c.b₀ - log (c.share (rows i).l x) + lam) (E := 1) (F := 0) (P := 0) (W := 0) ?_).trans (le_of_eq (by ring))
    linarith
  | rangeBefore q t₁ =>
    obtain ⟨⟨p, e⟩, h1, h2, h3⟩ := hk
    have hq : 0 < 1 + s * c.age q := hL.ahead_known hg (hg.known_ge (i := i) (by rw [WindowRow.known, e]))
    obtain ⟨c1, c2, c3⟩ := hL.cut_le h1 h2.le h3.le
    have hr1 := hL.ahead_up hg c2 hq
    have g1 := hL.gap hg c2 hq
    have g2 := hL.age_up hg c3 hr1
    have g3 := hL.g_up hg c2 hq
    obtain ⟨o0, o1, o2, o3⟩ := chart_range_order (a := a) (m := c.m) hg.unit hs hb hr e (fun t h => by rw [← WithTop.coe_injective h]; exact hq)
    have f1 := rangeTerm_le_found o0 o1 o2 o3
    have hqw := c2.trans c3
    have haw := hL.ahead_up hg hqw hq
    have hw0 : 0 < chartCum s a b (c.age (cutEnd T (rows i).r)) := by rw [chartCum_ahead haw]; exact exp_pos _
    have hwT : cutEnd T (rows i).r ≤ T := by cases (rows i).r with | top => exact le_rfl | coe r => exact min_le_left _ _
    have hw1 : chartCum s a b (c.age (cutEnd T (rows i).r)) ≤ 1 := by rw [← hL.place]; exact chartCum_le hs hb (hg.age_le hwT)
    have hwR : (chartCum s a b (c.age (cutEnd T (rows i).r)) : WithTop ℝ) ≤ (rows i).r.map fun t => chartCum s a b (c.age t) := by
      cases (rows i).r with
      | top => exact le_top
      | coe r => exact WithTop.coe_le_coe.mpr (chartCum_le hs hb (hg.age_le (min_le_right _ _)))
    have f2 := logWithin_mono (L := 0) (WithTop.coe_lt_coe.mpr hw0) hwR
    rw [logWithin_coe, sub_zero] at f2
    -- `Q` as a share of the hazard at the end
    set w := cutEnd T (rows i).r with hwdef
    set r₁ := cutEnd t₁ (rows i).r with hr₁
    have hρ : chartCum s a b (c.age q) = exp (-(b * (farAge s (c.age w) - farAge s (c.age q)))) * chartCum s a b (c.age w) := by
      rw [hL.cum hq, hL.cum haw, ← exp_add]; congr 1; ring
    have hρ1 : exp (-(b * (farAge s (c.age w) - farAge s (c.age q)))) ≤ 1 := by
      rw [exp_le_one_iff]; have := mul_nonneg hb.le (sub_nonneg.mpr (hL.age_up hg hqw hq)); linarith
    have f3 := found_share (exp_pos _) hρ1 hw0 hw1
    rw [← hρ] at f3
    have f4 : log (1 - exp (-exp (-(b * (farAge s (c.age w) - farAge s (c.age q)))))) ≤ log (1 - exp (-(exp (-(c.b₀ * (c.g r₁ - c.g q))) * exp (-((b - c.b₀) * (c.g r₁ - c.g q)))))) := by
      refine log_le_log ?_ ?_
      · rw [sub_pos, exp_lt_one_iff]; linarith [exp_pos (-(b * (farAge s (c.age w) - farAge s (c.age q))))]
      · rw [← exp_add]
        have : exp (-(b * (farAge s (c.age w) - farAge s (c.age q)))) ≤ exp (-(c.b₀ * (c.g r₁ - c.g q)) + -((b - c.b₀) * (c.g r₁ - c.g q))) := by
          rw [exp_le_exp]
          have := mul_le_mul_of_nonneg_left (show c.g r₁ - c.g q ≤ farAge s (c.age w) - farAge s (c.age q) by linarith) hb.le
          linarith
        have := exp_le_exp.mpr (neg_le_neg this)
        linarith
    have f5 := log_fail_falls (exp_pos (-(c.b₀ * (c.g r₁ - c.g q)))) (mul_nonneg (sub_nonneg.mpr hbb) (sub_nonneg.mpr g3))
    simp only [ceil, fall, push, firstWeight]
    rw [rangeW _ _ e]
    refine (unit (X := log (1 - exp (-exp (-(c.b₀ * (c.g r₁ - c.g q))))) + windowGain) (E := 0) (F := etaOf (exp (-(c.b₀ * (c.g r₁ - c.g q)))) * (c.g r₁ - c.g q)) (P := 0) (W := 0) ?_).trans
      (le_of_eq (by ring))
    have f0 : chartTerm (rows i) c.m c.u s a b ≤ log (1 - exp (-chartCum s a b (c.age q))) - logWithin 0 ((rows i).r.map fun t => chartCum s a b (c.age t)) := by
      simp only [chartTerm, WindowRow.term, e]
      refine f1.trans (le_of_eq ?_)
      rw [WithTop.map_coe, logWithin_coe, sub_zero]; rfl
    linarith
  | rangeAfter p t₂ =>
    obtain ⟨⟨q, e⟩, h1, h2, h3⟩ := hk
    obtain ⟨z1, z2, z3⟩ := hL.beyond_ge hg hj h1 h2 h3
    have hp := hL.ahead_up hg h2.le (hL.ahead_known hg (Good.end_beyond hg h1).le)
    have hq : ∀ t : ℝ, q = t → 0 < 1 + s * c.age t := fun t h => hL.ahead_known hg (hg.known_ge (i := i) (by rw [WindowRow.known, e, h]))
    obtain ⟨o0, o1, o2, o3⟩ := chart_range_order (a := a) (m := c.m) hg.unit hs hb hr e hq
    have f1 := rangeTerm_le_alive o1 o2 o3
    obtain ⟨p1, p2, p3⟩ := hL.share_le hg h3 hp
    have f2 : chartTerm (rows i) c.m c.u s a b ≤ -(chartCum s a b (c.age p) - atStart (fun t => chartCum s a b (c.age t)) (rows i).l) := by
      simp only [chartTerm, WindowRow.term, e]; exact f1
    have f3 := add_one_le_exp ((b - c.b₀) * (c.g p - c.g t₂) + b * j)
    have f4 := mul_le_mul_of_nonneg_left f3 z1.le
    have f5 := mul_nonneg (mul_nonneg (sub_nonneg.mpr hbb) hj.nonneg) z1.le
    simp only [ceil, fall, push, firstWeight]
    rw [rangeW _ _ e]
    refine (unit (X := -c.beyondZ (rows i).l p t₂) (E := 0) (F := c.beyondZ (rows i).l p t₂ * (c.g p - c.g t₂)) (P := c.beyondZ (rows i).l p t₂) (W := 0) ?_).trans (le_of_eq (by ring))
    linarith
  | other =>
    obtain ⟨p, q, e, -, -⟩ := hk
    have hq : ∀ t : ℝ, q = t → 0 < 1 + s * c.age t := fun t h => hL.ahead_known hg (hg.known_ge (i := i) (by rw [WindowRow.known, e, h]))
    have h := corner_range_le_zero (a := a) (m := c.m) hg.unit hs hb hr e hq
    simp only [ceil, fall, push, firstWeight]
    rw [rangeW _ _ e]
    refine (unit (X := 0) (E := 0) (F := 0) (P := 0) (W := 0) ?_).trans (le_of_eq (by ring))
    linarith

/-- The falls and the pushes are at least `0`, as the page says. -/
lemma fall_push_nonneg (i : ι) {k : Kind} (hr : (rows i).Legal) (hk : c.IsKind (rows i) k) : 0 ≤ c.fall (rows i) k ∧ 0 ≤ c.push (rows i) k := by
  have known : ∀ t : ℝ, (rows i).known = t → 0 < 1 + s * c.age t := fun t h => hL.ahead_known hg (hg.known_ge h)
  have bz : ∀ {l : WithBot ℝ} {t t₂ : ℝ}, l < t → 0 < 1 + s * c.age t → 0 < c.beyondZ l t t₂ := fun h h' => mul_pos (hL.share_le hg h h').1 (exp_pos _)
  cases k with
  | exactBefore x t₁ =>
    obtain ⟨e, h1, h2⟩ := hk
    have hxr : (x : WithTop ℝ) ≤ (rows i).r := by have := hr.2; rw [e] at this; exact this.2
    exact ⟨sub_nonneg.mpr (hL.g_up hg (hL.cut_le h1 h2.le hxr).2.1 (known x (by rw [WindowRow.known, e]))), le_rfl⟩
  | exactAfter x t₂ =>
    obtain ⟨e, -, h1, h2⟩ := hk
    have hlx : (rows i).l < x := by have := hr.2; rw [e] at this; exact this.1
    have h3 := pushOf_pos (bz (t₂ := t₂) hlx (known x (by rw [WindowRow.known, e])))
    exact ⟨mul_nonneg h3.le (sub_nonneg.mpr (hL.g_up hg h2.le (hL.ahead_known hg (Good.end_beyond hg h1).le))), h3.le⟩
  | exactFirst x => exact ⟨le_rfl, le_rfl⟩
  | exactElse x => exact ⟨le_rfl, le_rfl⟩
  | rangeBefore q t₁ =>
    obtain ⟨⟨p, e⟩, h1, h2, h3⟩ := hk
    exact ⟨mul_nonneg (etaOf_pos (exp_pos _)).le (sub_nonneg.mpr (hL.g_up hg (hL.cut_le h1 h2.le h3.le).2.1 (known q (by rw [WindowRow.known, e])))), le_rfl⟩
  | rangeAfter p t₂ =>
    obtain ⟨-, h1, h2, h3⟩ := hk
    have h4 := hL.ahead_known hg (Good.end_beyond hg h1).le
    have h5 := bz (t₂ := t₂) h3 (hL.ahead_up hg h2.le h4)
    exact ⟨mul_nonneg h5.le (sub_nonneg.mpr (hL.g_up hg h2.le h4)), h5.le⟩
  | other => exact ⟨le_rfl, le_rfl⟩

end Each

variable [Fintype ι]

/-- The sum of the page for a stretch of places, `∑ n τ`, and its two conditions: `b₀ ∑ n φ ≥ N_x`, and on `J₀` also `b₀ ∑ n ψ ≥ s₂ N₀`. `k i` is the kind of each row and `lam i` its `λ`. -/
structure Sums (c : PlaceCell) (rows : ι → WindowRow) (k : ι → Kind) (lam : ι → ℝ) : Prop where
  kind : ∀ i, c.IsKind (rows i) (k i)
  lam : ∀ i, c.LamOk (rows i) (lam i) (k i)
  falls : exactCount rows ≤ c.b₀ * ∑ i, (rows i).n * c.fall (rows i) (k i)
  pushes : c.T₁ = ⊥ → c.s₂ * ∑ i, firstWeight (rows i) (k i) ≤ c.b₀ * ∑ i, (rows i).n * c.push (rows i) (k i)

/-- **Theorem 11f.** If `b₀ ∑ n φ ≥ N_x`, and for `J₀` also `b₀ ∑ n ψ ≥ s₂ N₀`, then the log-likelihood is at most `∑ n τ` for every law with such an `s`, `b ≥ b₀`, `b ≥ s` and its place in the
stretch, for a density in the unit `u`. -/
theorem sharp_ceiling (hg : c.Good rows) (hr : ∀ i, (rows i).Legal) {k : ι → Kind} {lam : ι → ℝ} (hS : c.Sums rows k lam) {s a b T : ℝ} (hL : c.Law s a b T) :
    chartWindow rows c.m c.u s a b ≤ ∑ i, (rows i).n * c.ceil (rows i) (lam i) (k i) := by
  obtain ⟨j, hj⟩ := hL.extra hg
  have h1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => row_below_line hg hL hj (hr i) (hS.kind i) (hS.lam i)
  rw [chartWindow_sum]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul] at h1
  refine h1.trans ?_
  have hb0 := hg.shape
  have h2 : (∑ i, (rows i).exactWeight) * (log b - log c.b₀) ≤ (b - c.b₀) * ∑ i, (rows i).n * c.fall (rows i) (k i) := by
    have hN : 0 ≤ ∑ i, (rows i).exactWeight := Finset.sum_nonneg fun i _ => by
      unfold WindowRow.exactWeight
      cases (rows i).seen with
      | exact x => exact (hr i).1.le
      | range p q => exact le_rfl
    have h3 : log b - log c.b₀ ≤ (b - c.b₀) / c.b₀ := by
      rw [← log_div (hL.b_pos hg).ne' hb0.ne', sub_div, div_self hb0.ne']
      exact log_le_sub_one_of_pos (div_pos (hL.b_pos hg) hb0)
    calc _ ≤ (∑ i, (rows i).exactWeight) * ((b - c.b₀) / c.b₀) := mul_le_mul_of_nonneg_left h3 hN
      _ ≤ (c.b₀ * ∑ i, (rows i).n * c.fall (rows i) (k i)) * ((b - c.b₀) / c.b₀) := mul_le_mul_of_nonneg_right hS.falls (div_nonneg (by linarith [hL.large]) hb0.le)
      _ = _ := by field_simp
  have h4 : (∑ i, firstWeight (rows i) (k i)) * (s * j) ≤ c.b₀ * j * ∑ i, (rows i).n * c.push (rows i) (k i) := by
    have hP : 0 ≤ ∑ i, (rows i).n * c.push (rows i) (k i) := Finset.sum_nonneg fun i _ => mul_nonneg (hr i).1.le (fall_push_nonneg hg hL i (hr i) (hS.kind i)).2
    have hF : ∀ i, 0 ≤ firstWeight (rows i) (k i) := fun i => by
      unfold firstWeight; split
      exacts [(hr i).1.le, le_rfl]
    rcases hg.places with ⟨t, h5, -⟩ | ⟨h5, -⟩
    · have h6 : ∑ i, firstWeight (rows i) (k i) = 0 := Finset.sum_eq_zero fun i _ => by
        have h7 := hS.kind i
        cases hk : k i with
        | exactFirst x => rw [hk] at h7; rw [h7.2.1] at h5; exact absurd h5 WithBot.bot_ne_coe
        | _ => rfl
      rw [h6, zero_mul]
      exact mul_nonneg (mul_nonneg hb0.le hj.nonneg) hP
    · have h6 := mul_le_mul_of_nonneg_right (hS.pushes h5) hj.nonneg
      have h7 := mul_le_mul_of_nonneg_right hL.strip.2 (mul_nonneg hj.nonneg (Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => hF i))
      linarith
  linarith

/-- The stretches `J₀`, `(t 0, t 1]`, …, `(t (n - 1), t n]` and `(t n, ∞)` are all the places. -/
lemma all_places (t : ℕ → ℝ) (n : ℕ) (T : ℝ) : T ≤ t 0 ∨ (∃ i < n, t i < T ∧ T ≤ t (i + 1)) ∨ t n < T := by
  induction n with
  | zero => rcases le_or_gt T (t 0) with h | h
            exacts [.inl h, .inr (.inr h)]
  | succ n ih =>
    rcases ih with h | ⟨i, hi, h⟩ | h
    · exact .inl h
    · exact .inr (.inl ⟨i, by omega, h⟩)
    · rcases le_or_gt T (t (n + 1)) with h1 | h1
      exacts [.inr (.inl ⟨n, by omega, h, h1⟩), .inr (.inr h1)]

/-- **The ceiling of a strip for every `b ≥ b₀`.** `c` has the strip, `b₀`, `e₀` and `T₀`. The places are cut at `T₀ = t 0 < t 1 < … < t n`; if the sums of `J₀`, of every stretch between two of
them and of the last stretch, with `T₂ = ∞`, are at most `M`, so is the log-likelihood of every law of the strip with `b ≥ b₀` and `b ≥ s`. -/
theorem sharp_strip (hr : ∀ i, (rows i).Legal) {t : ℕ → ℝ} {n : ℕ} (ht0 : t 0 = c.T₀) (ht : ∀ i < n, t i < t (i + 1)) (hg : (c.on ⊥ c.T₀).Good rows) {M : ℝ}
    (hM : ∀ (T₁ : WithBot ℝ) (T₂ : WithTop ℝ), (T₁ = ⊥ ∧ T₂ = c.T₀ ∨ (∃ i < n, T₁ = t i ∧ T₂ = t (i + 1)) ∨ T₁ = t n ∧ T₂ = ⊤) → ∃ k lam, (c.on T₁ T₂).Sums rows k lam ∧
      ∑ i, (rows i).n * (c.on T₁ T₂).ceil (rows i) (lam i) (k i) ≤ M)
    {s a b : ℝ} (hs : s ∈ Icc c.s₁ c.s₂) (h0 : 0 < 1 + s * c.age c.e₀) (hb : c.b₀ ≤ b) (hbs : s ≤ b) : chartWindow rows c.m c.u s a b ≤ M := by
  have hup : ∀ i ≤ n, c.T₀ ≤ t i := by
    intro i hi
    induction i with
    | zero => exact ht0.ge
    | succ i ih => exact (ih (by omega)).trans (ht i (by omega)).le
  -- the place of the law, as an age
  obtain ⟨d, ⟨h1, h2⟩, -⟩ := one_hazard_place (hg.start.trans hs.1) (hg.shape.trans_le hb) a
  have hu : 0 < c.u := hg.unit
  have hT : c.age (c.m + c.u * d) = d := by unfold PlaceCell.age; field_simp; ring
  rw [← hT] at h1 h2
  have go : ∀ (T₁ : WithBot ℝ) (T₂ : WithTop ℝ), (T₁ = ⊥ ∧ T₂ = c.T₀ ∨ (∃ i < n, T₁ = t i ∧ T₂ = t (i + 1)) ∨ T₁ = t n ∧ T₂ = ⊤) → T₁ < ((c.m + c.u * d : ℝ) : WithBot ℝ) → ((c.m + c.u * d : ℝ) : WithTop ℝ) ≤ T₂ →
      chartWindow rows c.m c.u s a b ≤ M := by
    intro T₁ T₂ h3 h4 h5
    obtain ⟨k, lam, h6, h7⟩ := hM T₁ T₂ h3
    have hg' : (c.on T₁ T₂).Good rows := by
      refine ⟨hg.unit, hg.start, hg.strip, hg.last, hg.shape, hg.first, hg.beyond, hg.next, ?_⟩
      rcases h3 with ⟨h3, h3'⟩ | ⟨i, hi, h3, h3'⟩ | ⟨h3, h3'⟩
      · exact .inr ⟨h3, h3'⟩
      · exact .inl ⟨t i, h3, hup i hi.le, by rw [h3']; exact WithTop.coe_lt_coe.mpr (ht i hi)⟩
      · exact .inl ⟨t n, h3, hup n le_rfl, by rw [h3']; exact WithTop.coe_lt_top _⟩
    exact (sharp_ceiling hg' hr h6 ⟨hs, h0, hb, hbs, h1, h2, h4, h5⟩).trans h7
  rcases all_places t n (c.m + c.u * d) with h | ⟨i, hi, h, h'⟩ | h
  · rw [ht0] at h; exact go ⊥ c.T₀ (.inl ⟨rfl, rfl⟩) (WithBot.bot_lt_coe _) (WithTop.coe_le_coe.mpr h)
  · exact go (t i) (t (i + 1)) (.inr (.inl ⟨i, hi, rfl, rfl⟩)) (WithBot.coe_lt_coe.mpr h) (WithTop.coe_le_coe.mpr h')
  · exact go (t n) ⊤ (.inr (.inr ⟨rfl, rfl⟩)) (WithBot.coe_lt_coe.mpr h) le_top

/-- **The conditions can hold**, on a strip that ends at `s∞`: for two units that failed at `0` and at `3`, `b₀ = 1`, offsets before `0`, both on `J₀` and on the places from `1` to `2`, and there are
such laws. -/
theorem sharp_can_hold : ∃ (c : PlaceCell) (rows : Fin 2 → WindowRow), (∀ i, (rows i).Legal) ∧ 1 + c.s₂ * c.age c.e₀ = 0 ∧ c.s₁ < c.s₂ ∧
    (∃ T₁ T₂, T₁ = ⊥ ∧ (c.on T₁ T₂).Good rows ∧ (∃ k lam, (c.on T₁ T₂).Sums rows k lam) ∧
      ∃ s a b T, (c.on T₁ T₂).Law s a b T) ∧
    ∃ T₁ T₂, T₁ ≠ ⊥ ∧ (c.on T₁ T₂).Good rows ∧ (∃ k lam, (c.on T₁ T₂).Sums rows k lam) ∧
      ∃ s a b T, (c.on T₁ T₂).Law s a b T := by
  let c : PlaceCell := ⟨4, 1, 0, 1 / 4, 1, 0, 1, ⊥, ⊤⟩
  let rows : Fin 2 → WindowRow := ![⟨⊥, .exact 0, ⊤, 1⟩, ⟨⊥, .exact 3, ⊤, 1⟩]
  have age : ∀ T₁ T₂ t, (c.on T₁ T₂).age t = t - 4 := fun T₁ T₂ t => by simp [PlaceCell.age, on, c]
  have g : ∀ T₁ T₂ t, t ≤ 4 → (c.on T₁ T₂).g t = t - 4 := fun T₁ T₂ t h => by
    rw [PlaceCell.g, age, cellAge, ite_eq_left (by linarith)]; simp [farAge, on, c]
  have legal : ∀ i, (rows i).Legal := by intro i; fin_cases i <;> exact ⟨one_pos, WithBot.bot_lt_coe _, le_top⟩
  have good : ∀ (T₁ : WithBot ℝ) (T₂ : WithTop ℝ), ((∃ t : ℝ, T₁ = t ∧ (1:ℝ) ≤ t ∧ (t : WithTop ℝ) < T₂) ∨ (T₁ = ⊥ ∧ T₂ = (1:ℝ))) → (c.on T₁ T₂).Good rows := fun T₁ T₂ h => by
    refine ⟨one_pos, le_rfl, by norm_num [on, c], ?_, one_pos, ⟨fun i => ?_, 0, rfl⟩, one_pos, fun i t ht h1 => ?_, h⟩
    · rw [age]; norm_num [on, c]
    · fin_cases i
      · exact le_rfl
      · exact WithTop.coe_le_coe.mpr (by norm_num [on, c])
    · change (0:ℝ) < t at h1
      change (1:ℝ) < t
      fin_cases i <;> rcases ht with h | h | h | ⟨q, h⟩
      · exact absurd h WithBot.bot_ne_coe
      · rw [← WithTop.coe_injective h] at h1; exact absurd h1 (lt_irrefl _)
      · exact absurd h WithTop.top_ne_coe
      · cases h
      · exact absurd h WithBot.bot_ne_coe
      · rw [← WithTop.coe_injective h]; norm_num
      · exact absurd h WithTop.top_ne_coe
      · cases h
  have law : ∀ T₁ T₂ (T : ℝ), T₁ < (T : WithBot ℝ) → (T : WithTop ℝ) ≤ T₂ → (c.on T₁ T₂).Law 0 (4 - T) 1 T := fun T₁ T₂ T h1 h2 => by
    refine ⟨⟨le_rfl, by norm_num [on, c]⟩, by simp, le_rfl, zero_le_one, by simp, ?_, h1, h2⟩
    rw [chartCum_ahead (by simp), age]; simp [farAge]
  have most : ∀ T₁ T₂ t, 1 ≤ t → t ≤ 3 → (c.on T₁ T₂).Most t (log 4) := fun T₁ T₂ t h1 h2 s hs _ => by
    obtain ⟨h3, h4⟩ := hs
    change 0 ≤ s at h3; change s ≤ 1 / 4 at h4
    rw [age, ← log_inv]
    have h5 : 1 / 4 ≤ 1 + s * (t - 4) := by nlinarith
    exact log_le_log (inv_pos.mpr (by linarith)) (by rw [inv_le_comm₀ (by linarith) (by norm_num)]; linarith)
  have push : ∀ v : ℝ, v ≤ pushOf (1 * exp v) := fun v => by
    have := etaOf_pos (show 0 < 1 * exp v by rw [one_mul]; exact exp_pos v)
    unfold pushOf; linarith [add_one_le_exp v, one_mul (exp v)]
  have count : exactCount rows = 2 := by unfold exactCount; rw [Fin.sum_univ_two]; change (1:ℝ) + 1 = 2; norm_num
  refine ⟨c, rows, legal, ?_, by norm_num [on, c], ⟨⊥, (1:ℝ), rfl, good _ _ (.inr ⟨rfl, rfl⟩), ⟨![.exactFirst 0, .exactAfter 3 1], fun _ => log 4, ?_⟩, 0, 4 - 1, 1, 1, law _ _ 1 (WithBot.bot_lt_coe _) le_rfl⟩,
    ((1:ℝ) : WithBot ℝ), (2:ℝ), WithBot.coe_ne_bot, good _ _ (.inl ⟨1, rfl, le_rfl, WithTop.coe_lt_coe.mpr (by norm_num)⟩), ⟨![.exactBefore 0 1, .exactAfter 3 2], ?_⟩, 0, 4 - 2, 1, 2,
      law _ _ 2 (WithBot.coe_lt_coe.mpr (by norm_num)) le_rfl⟩
  · have := age ⊥ ⊤ 0; change c.age 0 = 0 - 4 at this; change 1 + 1 / 4 * c.age 0 = 0; rw [this]; norm_num
  · have h3 := push 2
    have z : (c.on ⊥ ((1:ℝ) : WithTop ℝ)).beyondZ ⊥ 3 1 = 1 * exp 2 := by
      rw [beyondZ, share_bot, g _ _ _ (by norm_num), g _ _ _ (by norm_num)]; norm_num [on, c]
    refine ⟨fun i => ?_, fun i => ?_, ?_, fun _ => ?_⟩
    · fin_cases i
      · exact ⟨rfl, rfl, rfl, WithTop.coe_lt_top _⟩
      · exact ⟨rfl, bot_le, rfl, by norm_num⟩
    · fin_cases i
      · exact most _ _ 1 le_rfl (by norm_num)
      · exact most _ _ 3 (by norm_num) le_rfl
    · rw [count, Fin.sum_univ_two]
      change 2 ≤ 1 * (1 * 0 + 1 * (pushOf ((c.on ⊥ ((1:ℝ) : WithTop ℝ)).beyondZ ⊥ 3 1) * ((c.on ⊥ ((1:ℝ) : WithTop ℝ)).g 3 - (c.on ⊥ ((1:ℝ) : WithTop ℝ)).g 1)))
      rw [z, g _ _ _ (by norm_num), g _ _ _ (by norm_num)]; linarith
    · rw [Fin.sum_univ_two, Fin.sum_univ_two]
      change 1 / 4 * (1 + 0) ≤ 1 * (1 * 0 + 1 * pushOf ((c.on ⊥ ((1:ℝ) : WithTop ℝ)).beyondZ ⊥ 3 1))
      rw [z]; linarith
  · have h3 := push 1
    have z : (c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ)).beyondZ ⊥ 3 2 = 1 * exp 1 := by
      rw [beyondZ, share_bot, g _ _ _ (by norm_num), g _ _ _ (by norm_num)]; norm_num [on, c]
    set c' := c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ) with hc'
    refine ⟨![c'.s₂ * (max (farAge c'.s₁ (c'.age (cutEnd 1 ⊤)) - farAge c'.s₂ (c'.age (cutEnd 1 ⊤))) 0 - c'.g 0), log 4], fun i => ?_, fun i => ?_, ?_, fun h => absurd h WithBot.coe_ne_bot⟩
    · fin_cases i
      · exact ⟨rfl, rfl, one_pos⟩
      · exact ⟨rfl, WithBot.coe_le_coe.mpr (by norm_num), rfl, by norm_num⟩
    · fin_cases i
      · refine .inr ⟨?_, ?_, rfl⟩
        · rw [age]; norm_num
        · change 0 < 1 + 1 / 4 * (c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ)).age 1
          rw [age]; norm_num
      · exact most _ _ 3 (by norm_num) le_rfl
    · rw [count, Fin.sum_univ_two]
      change 2 ≤ 1 * (1 * ((c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ)).g 1 - (c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ)).g 0) +
        1 * (pushOf ((c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ)).beyondZ ⊥ 3 2) *
          ((c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ)).g 3 - (c.on ((1:ℝ) : WithBot ℝ) ((2:ℝ) : WithTop ℝ)).g 2)))
      rw [z, g _ _ _ (by norm_num), g _ _ _ (by norm_num), g _ _ _ (by norm_num), g _ _ _ (by norm_num)]; linarith

end PlaceCell

end Surpyval.OffsetWindow
