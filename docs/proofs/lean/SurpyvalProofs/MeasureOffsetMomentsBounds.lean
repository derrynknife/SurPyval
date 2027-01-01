import SurpyvalProofs.MeasureOffsetMomentsFromStart

/-!
# One window with an end: how skew a Weibull can be for its mean and variance

Theorem 9, parts 1 and 2, of `docs/proofs/moments_offset_windows.rst`. The window is `(a, b]` with `-∞ ≤ a < b < ∞`, and a Weibull with the offset `γ` has the mean `m` and the variance `V` given it.

* `one_widest` and `skew_below_rising` (part 1): for `V < V_a` there is one `h > a` with `V_h = V`, `h = m - k d` with `k = 2 V / (d ^ 2 - V)`; and if `γ ≥ a` or `β ≥ 1` then `γ < h` and the
  skewness is below that of `P_h`.
* `skew_below_power` (part 2): if `γ ≤ a` the skewness is below that of a law on `(a, b]` with a density that goes as `(x - h) ^ (-q)`, `q ≠ 0`, that has the same mean and variance. Here `h < a`,
  or `h = a` and `q < 1`, where the page has only the first.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsBounds

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsWindow MeasureOffsetMomentsDensity
  MeasureOffsetMomentsOthers MeasureOffsetMomentsSpreads MeasureOffsetMomentsCubes MeasureOffsetMomentsFromStart

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Part 1 -/

/-- **Theorem 9, part 1, the one `h`**: for `0 < V < V_a` it is `m - k (b - m)` with `k = 2 V / ((b - m) ^ 2 - V)`. -/
theorem one_widest {b m V : ℝ} {a : WithBot ℝ} (ha : a < (m : WithBot ℝ)) (hb : m < b) (hV : 0 < V) (h : V < widest b m a) :
    ((a < ((m - 2 * V / ((b - m) ^ 2 - V) * (b - m) : ℝ) : WithBot ℝ) ∧ m - 2 * V / ((b - m) ^ 2 - V) * (b - m) < m) ∧ widest b m ((m - 2 * V / ((b - m) ^ 2 - V) * (b - m) : ℝ) : WithBot ℝ) = V) ∧
      ∀ h : ℝ, h < m → widest b m h = V → h = m - 2 * V / ((b - m) ^ 2 - V) * (b - m) := by
  have d := sub_pos.mpr hb
  obtain ⟨f1, f2⟩ := widest_falls hb
  have top : V < (b - m) ^ 2 := h.trans_le (by
    induction a using WithBot.recBotCoe with
    | bot => exact le_rfl
    | coe a => exact (f2 a (WithBot.coe_lt_coe.mp ha)).2.le)
  have q := sub_pos.mpr top
  have lt : m - 2 * V / ((b - m) ^ 2 - V) * (b - m) < m := by
    have : 0 < 2 * V / ((b - m) ^ 2 - V) * (b - m) := by positivity
    linarith
  have e : widest b m ((m - 2 * V / ((b - m) ^ 2 - V) * (b - m) : ℝ) : WithBot ℝ) = V := by
    change (b - m) ^ 2 * _ = V
    rw [sub_sub_cancel]
    have : 2 * V / ((b - m) ^ 2 - V) * (b - m) + 2 * (b - m) = 2 * (b - m) ^ 2 * (b - m) / ((b - m) ^ 2 - V) := by field_simp; ring
    rw [this]; field_simp
  have one : ∀ h h' : ℝ, h < m → h' < m → widest b m h = widest b m h' → h = h' := fun h h' k k' s => by
    rcases lt_trichotomy h h' with r | r | r
    · exact absurd s (f1 h h' r k').ne'
    · exact r
    · exact absurd s (f1 h' h r k).ne
  refine ⟨⟨⟨?_, lt⟩, e⟩, fun h k s => one h _ k lt (s.trans e.symm)⟩
  induction a using WithBot.recBotCoe with
  | bot => exact WithBot.bot_lt_coe _
  | coe a =>
    refine WithBot.coe_lt_coe.mpr ?_
    by_contra r
    rcases (not_lt.mp r).eq_or_lt with r | r
    · rw [r] at e; exact absurd e h.ne'
    · have := f1 _ a r (WithBot.coe_lt_coe.mp ha); linarith

section Weib

variable {γ α β b m : ℝ} {a : WithBot ℝ}

/-- For an offset in the window and the mean `m` the shape is above `(m - γ) / (b - m)`: the density falls faster than that of the power law on `(γ, b]` with the same shape, whose mean is
`(γ + β b) / (1 + β)`. -/
lemma shape_above (hα : 0 < α) (hβ : 0 < β) (ha : a ≤ (γ : WithBot ℝ)) (hb : γ < b) (hm : meanOf (lawGiven γ α β a b) = m) : (m - γ) / (b - m) < β := by
  have F := weibull_late hα hβ ha (WithTop.coe_lt_coe.mpr hb)
  have c := rpow_pos_of_pos hα (-β)
  have m2 : m < b := hm ▸ WithTop.coe_lt_coe.mp F.mean_inside.2
  have s : (0 : ℝ) < 1 + β := by linarith
  have h1 : γ < (γ + β * b) / (1 + β) := by rw [lt_div_iff₀ s]; nlinarith
  have h2 : (γ + β * b) / (1 + β) < b := by rw [div_lt_iff₀ s]; nlinarith
  have d : b - (γ + β * b) / (1 + β) = (b - γ) / (1 + β) := by field_simp; ring
  have e : ((γ + β * b) / (1 + β) - γ) / (b - (γ + β * b) / (1 + β)) = β := by
    rw [d, show (γ + β * b) / (1 + β) - γ = β * (b - γ) / (1 + β) by field_simp; ring]
    have := sub_pos.mpr hb
    field_simp
  have G := power_begins hb (Or.inr ⟨rfl, rising_exponent h1 h2⟩)
  have g1 := (rising_numbers h1 h2).1
  have lt : ∀ x ∈ openWindow (γ : WithBot ℝ) (b : WithTop ℝ), logSlope γ (α ^ (-β)) β x < (((γ + β * b) / (1 + β) - γ) / (b - (γ + β * b) / (1 + β)) - 1) / (x - γ) := fun x hx => by
    have := mul_pos (mul_pos c hβ) (rpow_pos_of_pos (sub_pos.mpr (WithBot.coe_lt_coe.mp hx.1)) (β - 1))
    rw [e, logSlope]; linarith
  have k := mean_order F G le_rfl (not_same F G le_rfl (by obtain ⟨x, hx⟩ := F.some; exact ⟨x, hx, (lt x hx).ne⟩)) fun x hx => (lt x hx).le
  have k : m < (γ + β * b) / (1 + β) := by rw [← hm, ← g1]; exact k
  rw [lt_div_iff₀ s] at k
  rw [div_lt_iff₀ (by linarith)]; linarith

/-- The part of the proof of part 1 on `N`, here with `l₂ = 0`. -/
lemma rising_turns_three {c h k : ℝ} (hβ : 0 < β) (hh : γ < h) (hk : 1 ≤ β ∨ k < β) : ¬TurnsFrom 1 3 (N γ c β h 0 k) (Ioi h) := fun t => by
  obtain ⟨x, hx, y, hy, hxy, h1, h2⟩ := two_points (Q_turns hh t)
  have t1 := share_in hh hx
  have t2 := share_in hh hy
  have tt := share_mounts hh hx hxy
  have e : ∀ x, QAt γ β h 0 k x = (k - 1) * (1 + (β - 1) * share γ h x) - (β - 1) * β * share γ h x ^ 2 := fun x => by unfold QAt Q; ring
  rw [e] at h1 h2
  generalize share γ h x = s at *
  generalize share γ h y = s' at *
  rcases le_or_gt 1 β with q | q
  · have p0 : 0 ≤ β - 1 := by linarith
    have a1 : 0 < 1 + (β - 1) * s := by nlinarith [t1.1]
    have a2 : 0 < 1 + (β - 1) * s' := by nlinarith [t2.1]
    have b1 := mul_lt_mul_of_pos_right (show (k - 1) * (1 + (β - 1) * s) < (β - 1) * β * s ^ 2 by linarith) a2
    have b2 := mul_lt_mul_of_pos_right (show (β - 1) * β * s' ^ 2 < (k - 1) * (1 + (β - 1) * s') by linarith) a1
    have b3 : 0 ≤ (s' - s) * (s' + s + (β - 1) * s * s') := mul_nonneg (by linarith) (by have := mul_nonneg (mul_nonneg p0 t1.1.le) t2.1.le; linarith [t1.1, t2.1])
    have b4 := mul_nonneg (mul_nonneg p0 hβ.le) b3
    nlinarith
  · have hk := hk.resolve_left (not_le.mpr q)
    have a2 : 0 < 1 + (β - 1) * s' := by nlinarith [t2.1, t2.2]
    have b1 := mul_lt_mul_of_pos_right (show k - 1 < β - 1 by linarith) a2
    have b2 : 0 < (1 - β) * ((1 - s') * (1 + β * s')) := mul_pos (by linarith) (mul_pos (by linarith [t2.2]) (by nlinarith [t2.1]))
    nlinarith

/-- **Theorem 9, part 1**. Let a Weibull have the mean `m` and a variance below `V_a` given the window, and let `V_h` be that variance. If `γ ≥ a`, or `β ≥ 1`, then `γ < h`, and the skewness is
below that of `P_h`, which has this mean and this variance. -/
theorem skew_below_rising {h : ℝ} (hα : 0 < α) (hβ : 0 < β) (hs : Sees γ a b) (hm : meanOf (lawGiven γ α β a b) = m) (hh : h < m) (hV : varOf (lawGiven γ α β a b) = widest b m h)
    (hw : widest b m h < widest b m a) (hg : a ≤ (γ : WithBot ℝ) ∨ 1 ≤ β) : γ < h ∧ skewOf (lawGiven γ α β a b) < skewOf (risingTo h b m) := by
  have F := weibull_begins hα hβ hs
  have hb := WithTop.coe_lt_coe.mp hs.1
  have m1 : max a (γ : WithBot ℝ) < m := hm ▸ F.mean_inside.1
  have m2 : m < b := hm ▸ WithTop.coe_lt_coe.mp F.mean_inside.2
  obtain ⟨f1, f2⟩ := widest_falls m2
  have order : ∀ {u : ℝ}, u < m → widest b m h < widest b m u → u < h := fun {u} hu q => by
    by_contra r
    rcases (not_lt.mp r).eq_or_lt with r | r
    · rw [r] at q; exact lt_irrefl _ q
    · exact absurd q (f1 h u r hu).not_gt
  have start : max a (γ : WithBot ℝ) < (h : WithBot ℝ) := by
    rcases le_or_gt a (γ : WithBot ℝ) with q | q
    · rw [max_eq_right q] at m1 ⊢
      have := (spread_from_start hα hβ q hb).1
      rw [hm, hV] at this
      exact WithBot.coe_lt_coe.mpr (order (WithBot.coe_lt_coe.mp m1) this)
    · rw [max_eq_left q.le] at m1 ⊢
      induction a using WithBot.recBotCoe with
      | bot => exact WithBot.bot_lt_coe h
      | coe a => exact WithBot.coe_lt_coe.mpr (order (WithBot.coe_lt_coe.mp m1) hw)
  have gh : γ < h := WithBot.coe_lt_coe.mp ((le_max_right _ _).trans_lt start)
  have hk : 1 ≤ β ∨ (m - h) / (b - m) < β := by
    rcases hg with q | q
    · refine Or.inr ((div_lt_div_of_pos_right (show m - h < m - γ by linarith) (sub_pos.mpr m2)).trans (shape_above hα hβ q hb hm))
    · exact Or.inl q
  have G := power_begins (hh.trans m2) (Or.inr ⟨rfl, rising_exponent hh m2⟩)
  obtain ⟨g1, ⟨-, g2⟩, -⟩ := rising_numbers hh m2
  refine ⟨gh, skew_order F G start.le (not_same_start F G start) (hm.trans g1.symm) (hV.trans g2.symm) F.var_pos fun t => rising_turns_three (c := α ^ (-β)) hβ gh hk
    ((t.congr_sign fun x _ τ k => ?_).mono (after_late le_rfl))⟩
  have e : N γ (α ^ (-β)) β h 0 ((m - h) / (b - m)) x = logSlope γ (α ^ (-β)) β x - ((m - h) / (b - m) - 1) / (x - h) := by simp [N, logSlope]
  rw [e]; exact k

end Weib

/-! ## Part 2 -/

section Power

variable {γ c β h q a b : ℝ}

/-- The slope of the log of the ratio of the densities, times `x - γ`: the page's `φ`. -/
noncomputable def powerGap (γ c β h q x : ℝ) : ℝ := (β - 1) - c * β * (x - γ) ^ β + q * (x - γ) / (x - h)

lemma powerGap_eq {x : ℝ} (hx : γ < x) : powerGap γ c β h q x = (x - γ) * (logSlope γ c β x - -q / (x - h)) := by
  rw [mul_sub, logSlope_mul hx, powerGap]; ring

lemma powerGap_slope {x : ℝ} (hx : γ < x) (hh : h < x) : HasDerivAt (powerGap γ c β h q) (q * (γ - h) / (x - h) ^ 2 - c * β * β * (x - γ) ^ (β - 1)) x := by
  have x0 := sub_pos.mpr hx
  have x1 := sub_pos.mpr hh
  have d := (hasDerivAt_id x).sub_const γ
  have d1 := (d.rpow_const (p := β) (Or.inl x0.ne')).const_mul (c * β)
  have d2 := (d.const_mul q).div ((hasDerivAt_id x).sub_const h) x1.ne'
  refine ((d1.const_sub (β - 1)).add d2).congr_deriv ?_
  simp only [id]
  generalize (x - γ) ^ (β - 1) = P
  field_simp
  ring

/-- Where it falls throughout. -/
lemma powerGap_falls (hc : 0 < c) (hβ : 0 < β) (hγ : γ ≤ a) (hh : h ≤ a) (hq : q * (γ - h) ≤ 0) {x y : ℝ} (hx : a < x) (hxy : x < y) : powerGap γ c β h q y < powerGap γ c β h q x := by
  have x0 : 0 < x - h := by linarith
  have y0 : 0 < y - h := by linarith
  have e : ∀ z, 0 < z - h → q * (z - γ) / (z - h) = q + -(q * (γ - h)) / (z - h) := fun z hz => by field_simp; ring
  have p := mul_lt_mul_of_pos_left (rpow_lt_rpow (show 0 ≤ x - γ by linarith) (show x - γ < y - γ by linarith) hβ) (mul_pos hc hβ)
  have r := div_le_div_of_nonneg_left (show 0 ≤ -(q * (γ - h)) by linarith) x0 (show x - h ≤ y - h by linarith)
  unfold powerGap
  rw [e x x0, e y y0]; linarith

/-- The sign of the slope of the slope, for `q > 0`, `h < γ` and `β < 1`. -/
noncomputable def powerChi (γ c β h q x : ℝ) : ℝ := q * (γ - h) * ((x - γ) ^ (1 - β) / (x - h) ^ 2) - c * β * β

lemma powerChi_slope {x : ℝ} (hx : γ < x) (hh : h < x) :
    HasDerivAt (powerChi γ c β h q) (q * (γ - h) * ((x - γ) ^ (-β) / (x - h) ^ 3) * ((1 - β) * (x - h) - 2 * (x - γ))) x := by
  have x0 := sub_pos.mpr hx
  have x1 := sub_pos.mpr hh
  have d := (((hasDerivAt_id x).sub_const γ).rpow_const (p := 1 - β) (Or.inl x0.ne')).div (((hasDerivAt_id x).sub_const h).pow 2) (pow_pos x1 2).ne'
  refine ((d.const_mul (q * (γ - h))).sub_const (c * β * β)).congr_deriv ?_
  have e1 : (x - γ) ^ (1 - β) = (x - γ) ^ (-β) * (x - γ) := by rw [show 1 - β = -β + 1 by ring, rpow_add_one x0.ne']
  simp only [id, Pi.pow_apply]
  rw [show 1 - β - 1 = -β by ring, e1]
  generalize (x - γ) ^ (-β) = P
  field_simp
  push_cast
  ring

lemma powerChi_sign {x : ℝ} (hx : γ < x) : q * (γ - h) / (x - h) ^ 2 - c * β * β * (x - γ) ^ (β - 1) = (x - γ) ^ (β - 1) * powerChi γ c β h q x := by
  have x0 := sub_pos.mpr hx
  have e : (x - γ) ^ (β - 1) * (x - γ) ^ (1 - β) = 1 := by rw [← rpow_add x0]; simp
  unfold powerChi
  linear_combination (-(q * (γ - h) / (x - h) ^ 2)) * e

/-- **The signs of `φ`**: for `q > 0` and a shape below 1, or `q < 0` and a shape above 1, it does not take turns at three points from above 0, and it is not 0 throughout. -/
lemma powerGap_turns (hc : 0 < c) (hβ : 0 < β) (hγ : γ ≤ a) (hh : h ≤ a) (hab : a < b) (hq : (0 < q ∧ β < 1) ∨ (q < 0 ∧ 1 < β)) :
    ¬TurnsFrom 1 3 (powerGap γ c β h q) (openWindow (a : WithBot ℝ) (b : WithTop ℝ)) ∧ ∃ x ∈ openWindow (a : WithBot ℝ) (b : WithTop ℝ), powerGap γ c β h q x ≠ 0 := by
  have cb : 0 < c * β * β := by positivity
  have ne : (openWindow (a : WithBot ℝ) (b : WithTop ℝ)).Nonempty := by rw [after_real]; exact nonempty_Ioo.mpr hab
  have sub : ∀ {x}, x ∈ openWindow (a : WithBot ℝ) (b : WithTop ℝ) → a < x := fun hx => WithBot.coe_lt_coe.mp hx.1
  rcases le_or_gt (q * (γ - h)) 0 with s | s
  · constructor
    · intro t
      obtain ⟨x, hx, y, hy, hxy, h1, h2⟩ := two_points t.drop
      have := powerGap_falls hc hβ hγ hh s (sub hx) hxy; linarith
    · obtain ⟨x, hx, y, hy, hxy⟩ := two_inside ne
      by_contra k
      push Not at k
      have := powerGap_falls hc hβ hγ hh s (sub hx) hxy
      rw [k x hx, k y hy] at this; exact lt_irrefl _ this
  · rcases hq with ⟨q0, hβ1⟩ | ⟨q0, hβ1⟩
    · have gh : h < γ := by by_contra r; have := mul_nonpos_of_nonneg_of_nonpos q0.le (show γ - h ≤ 0 by linarith); linarith
      have brk : ∀ {x y}, x < y → (1 - β) * (y - h) - 2 * (y - γ) < (1 - β) * (x - h) - 2 * (x - γ) := fun {x y} hxy => by nlinarith
      constructor
      · intro t
        have t := t.mono (T := Ioi γ) fun x hx => hγ.trans_lt (sub hx)
        obtain ⟨z, hz, k⟩ := t
        have lim : Tendsto (powerGap γ c β h q) (𝓝[>] γ) (𝓝 (β - 1)) := by
          have c0 : ContinuousAt (fun x => (β - 1) - c * β * (x - γ) ^ β + q * (x - γ) / (x - h)) γ := by
            have e : ContinuousAt (fun x : ℝ => x - γ) γ := by fun_prop
            exact ((continuousAt_const).sub ((e.rpow_const (Or.inr hβ.le)).const_mul (c * β))).add ((e.const_mul q).div (by fun_prop) (sub_pos.mpr gh).ne')
          have := c0.tendsto
          simp only [sub_self, zero_rpow hβ.ne', mul_zero, zero_div, sub_zero, add_zero] at this
          exact this.mono_left nhdsWithin_le_nhds
        obtain ⟨w, w1, w2⟩ := ((lim.eventually (gt_mem_nhds (show β - 1 < 0 by linarith))).and (Ioo_mem_nhdsGT (k 0 (by norm_num)).1)).exists
        have t4 : TurnsFrom (-1) 4 (powerGap γ c β h q) (Ioi γ) := turns_cons (σ := -1) (x := w) hz (fun i hi => ⟨(k i hi).1, by rw [neg_neg]; exact (k i hi).2⟩) w2.1 (by linarith) fun _ => w2.2
        have t3 := slope_turns ordConnected_Ioi (fun x hx => powerGap_slope hx (gh.trans hx)) t4
        have t3' : TurnsFrom (- -1) 3 (powerChi γ c β h q) (Ioi γ) := t3.congr_sign fun x hx τ k => by
          have p := rpow_pos_of_pos (sub_pos.mpr (show γ < x from hx)) (β - 1)
          rw [powerChi_sign hx, show ∀ u v : ℝ, τ * (u * v) = τ * v * u from fun u v => by ring] at k
          exact pos_of_mul_pos_left k p.le
        have t2 := slope_turns ordConnected_Ioi (fun x hx => powerChi_slope hx (gh.trans hx)) t3'
        obtain ⟨x, hx, y, hy, hxy, h1, h2⟩ := two_points t2
        have pos : ∀ x, γ < x → 0 < q * (γ - h) * ((x - γ) ^ (-β) / (x - h) ^ 3) := fun x hx =>
          mul_pos s (div_pos (rpow_pos_of_pos (sub_pos.mpr hx) _) (pow_pos (by linarith) 3))
        have a1 : (1 - β) * (x - h) - 2 * (x - γ) < 0 := by
          by_contra r; have := mul_nonneg (pos x hx).le (not_lt.mp r); linarith
        have a2 : 0 < (1 - β) * (y - h) - 2 * (y - γ) := by
          by_contra r; have := mul_nonpos_of_nonneg_of_nonpos (pos y hy).le (not_lt.mp r); linarith
        linarith [brk hxy]
      · have hx' : ∀ {x}, x ∈ openWindow (a : WithBot ℝ) (b : WithTop ℝ) → γ < x := fun hx => hγ.trans_lt (sub hx)
        obtain ⟨-, n⟩ := Ups.integral (f := fun x => -powerChi γ c β h q x) (u := (a : WithBot ℝ)) (b := (b : WithTop ℝ)) (fun x hx => (powerChi_slope (hx' hx) (gh.trans (hx' hx))).neg)
          (q := fun x => q * (γ - h) * ((x - γ) ^ (-β) / (x - h) ^ 3)) (g := fun x => -((1 - β) * (x - h) - 2 * (x - γ)))
          (fun x hx => ⟨mul_pos s (div_pos (rpow_pos_of_pos (sub_pos.mpr (hx' hx)) _) (pow_pos (by linarith [hx' hx]) 3)), by ring⟩)
          fun x _ y _ hxy k => by have := brk hxy; simp only at k ⊢; linarith
        obtain ⟨x, hx, k⟩ := n ne
        by_contra r
        push Not at r
        have e := (powerGap_slope (c := c) (β := β) (q := q) (hx' hx) (gh.trans (hx' hx))).unique
          ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq (by filter_upwards [after_open.mem_nhds hx] with y hy using r y hy))
        rw [powerChi_sign (hx' hx)] at e
        exact k (by rw [(mul_eq_zero.mp e).resolve_left (rpow_pos_of_pos (sub_pos.mpr (hx' hx)) _).ne', neg_zero])
    · have gh : γ < h := by by_contra r; have := mul_nonpos_of_nonpos_of_nonneg q0.le (show 0 ≤ γ - h by linarith); linarith
      obtain ⟨n1, n2⟩ := Ups.integral (f := fun x => -powerGap γ c β h q x) (u := (a : WithBot ℝ)) (b := (b : WithTop ℝ))
        (fun x hx => (powerGap_slope (hγ.trans_lt (sub hx)) (hh.trans_lt (sub hx))).neg) (q := fun _ => 1) (g := fun x => -(q * (γ - h) / (x - h) ^ 2 - c * β * β * (x - γ) ^ (β - 1)))
        (fun x _ => ⟨one_pos, (one_mul _).symm⟩) fun x hx y _ hxy k => by
          have hx := sub hx
          have a1 := div_lt_div_of_pos_left s (pow_pos (show 0 < x - h by linarith) 2) (pow_lt_pow_left₀ (show x - h < y - h by linarith) (by linarith) two_ne_zero)
          have a2 := mul_lt_mul_of_pos_left (rpow_lt_rpow (show 0 ≤ x - γ by linarith) (show x - γ < y - γ by linarith) (show 0 < β - 1 by linarith)) cb
          simp only at k ⊢; linarith
      refine ⟨fun t => n1 ?_, ?_⟩
      · obtain ⟨z, hz, k⟩ := t
        exact ⟨z, hz, fun i hi => ⟨(k i hi).1, by have := (k i hi).2; linarith⟩⟩
      · obtain ⟨x, hx, k⟩ := n2 ne
        exact ⟨x, hx, fun r => k (by rw [r, neg_zero])⟩

/-- **Theorem 9, part 2**. Let a Weibull start no later than the window, and let a law on the window with a density that goes as `(x - h) ^ (-q)`, `q ≠ 0`, have its mean and variance given the
window. The skewness of the Weibull is the lower. Here `h < a`, or `h = a` and `q < 1`, when that law is `P_a`. -/
theorem skew_below_power {α : ℝ} (hα : 0 < α) (hβ : 0 < β) (hγ : γ ≤ a) (hab : a < b) (hh : h < a ∨ h = a ∧ q < 1) (hq : q ≠ 0)
    (e1 : meanOf (lawGiven γ α β a b) = meanOf (distancePower h (-q) a b)) (e2 : varOf (lawGiven γ α β a b) = varOf (distancePower h (-q) a b)) :
    skewOf (lawGiven γ α β a b) < skewOf (distancePower h (-q) a b) := by
  have F := weibull_early hα hβ hγ (WithTop.coe_lt_coe.mpr hab)
  have G := power_begins (e := -q) hab (hh.imp_right fun ⟨r, s⟩ => ⟨r, by linarith⟩)
  have c := rpow_pos_of_pos hα (-β)
  have ha : h ≤ a := hh.elim le_of_lt fun r => r.1.le
  have sub : ∀ {x}, x ∈ openWindow (a : WithBot ℝ) (b : WithTop ℝ) → a < x := fun hx => WithBot.coe_lt_coe.mp hx.1
  have side : (0 < q ∧ β < 1) ∨ (q < 0 ∧ 1 < β) := by
    rcases lt_or_gt_of_ne hq with r | r
    · refine Or.inr ⟨r, ?_⟩
      by_contra s
      refine absurd e2 (wider (q := fun _ => 1) F G le_rfl e1 (fun _ _ => one_pos) fun x hx y hy hxy => ?_).ne'
      have k := div_lt_div_of_pos_left (neg_pos.mpr r) (show 0 < x - h by linarith [sub hx]) (show x - h < y - h by linarith)
      have l : logSlope γ (α ^ (-β)) β x ≤ logSlope γ (α ^ (-β)) β y := by
        rcases (not_lt.mp s).eq_or_lt with u | u
        · rw [u, logSlope, logSlope]; simp
        · exact ((logSlope_ways c hβ (hγ.trans_lt (sub hx)) hxy).2 u).le
      simp only; linarith
    · refine Or.inl ⟨r, ?_⟩
      by_contra s
      refine absurd e2 (wider (q := fun _ => 1) G F le_rfl e1.symm (fun _ _ => one_pos) fun x hx y hy hxy => ?_).ne
      have k := div_lt_div_of_pos_left r (show 0 < x - h by linarith [sub hx]) (show x - h < y - h by linarith)
      have l : logSlope γ (α ^ (-β)) β y ≤ logSlope γ (α ^ (-β)) β x := by
        rcases (not_lt.mp s).eq_or_lt with u | u
        · rw [← u, logSlope, logSlope]; simp
        · exact ((logSlope_ways c hβ (hγ.trans_lt (sub hx)) hxy).1 u).le
      simp only [neg_div]; linarith
  obtain ⟨t1, x, hx, t2⟩ := powerGap_turns c hβ hγ ha hab side
  refine skew_order F G le_rfl (not_same F G le_rfl ⟨x, hx, fun r => t2 ?_⟩) e1 e2 F.var_pos fun t => t1 (t.congr_sign fun x hx τ k => ?_)
  · rw [powerGap_eq (hγ.trans_lt (sub hx)), r, sub_self, mul_zero]
  · have x0 := sub_pos.mpr (hγ.trans_lt (sub hx))
    rw [powerGap_eq (hγ.trans_lt (sub hx)), show ∀ u v : ℝ, τ * (u * v) = τ * v * u from fun u v => by ring]; exact mul_pos k x0

end Power

end Surpyval.MeasureOffsetMomentsBounds

#print axioms Surpyval.MeasureOffsetMomentsBounds.one_widest
#print axioms Surpyval.MeasureOffsetMomentsBounds.skew_below_rising
#print axioms Surpyval.MeasureOffsetMomentsBounds.skew_below_power
