import SurpyvalProofs.UnitsStrip
import SurpyvalProofs.CeilingParts

/-!
# How many peaks the 200 units have: what is to be checked

For the 200 units of `ThreePeaks.lean`, on a line of rates as in `UnitsStrip.lean`. A peak of the likelihood is a *flat* point (`Flat`): both slopes are 0. The shapes are cut into strips.

* `no_flat`: a strip without a flat point. At each shape the best rate lies within `t` of the line, by the sign of the slope in the rate on either side, and there the slope along the line is not 0.
* `no_top`: a strip without a peak. There the likelihood bends up along the line, so a flat point is no peak.
* `one_flat`: a strip with one flat point at most. The likelihood is strictly concave in the shape and the log of the rate on all of the band about the line.

This is Theorem 18 of `docs/proofs/counting_peaks.rst` for these rows, with the peaks counted by the band in the place of the curve. `CountOf200.lean` checks the strips, and the two ends.
-/

open Real Set Filter Topology

namespace Surpyval

/-- How `rateSlopeOn` moves with the log of the rate. -/
noncomputable def rateBends (p c b : ℝ) : ℝ :=
  units2 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)

/-- Both slopes are 0, at the shape `b` and the log `T` of the rate. -/
def Flat (b T : ℝ) : Prop := lineSlope 0 T b = 0 ∧ rateSlopeOn 0 T b = 0

lemma onStrip_turn (p c y b : ℝ) : onStrip p c y b = onStrip 0 (p * b + c) y b := by unfold onStrip; congr 1; ring

lemma slopes_turn (p c b : ℝ) : rateSlopeOn p c b = rateSlopeOn 0 (p * b + c) b ∧
    lineSlope p c b = lineSlope 0 (p * b + c) b + p * rateSlopeOn 0 (p * b + c) b := by
  unfold rateSlopeOn lineSlope
  simp only [onStrip_turn p c]
  exact ⟨trivial, by unfold units1; ring⟩

lemma flat_on {p c t b : ℝ} : Flat b (p * b + (c + t)) ↔ lineSlope p (c + t) b = 0 ∧ rateSlopeOn p (c + t) b = 0 := by
  obtain ⟨h1, h2⟩ := slopes_turn p (c + t) b
  rw [h1, h2]
  constructor
  · rintro ⟨e1, e2⟩; exact ⟨by rw [e1, e2]; ring, e2⟩
  · rintro ⟨e1, e2⟩; rw [e2] at e1; exact ⟨by linarith, e2⟩

/-! ## Along any path -/

section Path

variable {p c : ℝ} {B T : ℝ → ℝ} {β θ s : ℝ}

lemma strip_path (y : ℝ) (hB : HasDerivAt B β s) (hT : HasDerivAt T θ s) :
    HasDerivAt (fun s => onStrip p (c + T s) y (B s)) (onStrip p (c + T s) y (B s) * ((p + y) * β + θ)) s := by
  have h := ((hB.const_mul (p + y)).add (hT.const_add c)).exp
  exact h

lemma gap_on {b : ℝ} (hb : 0 < b) (c : ℝ) : 0 < onStrip p c (log 250) b - onStrip p c (log 5) b :=
  sub_pos.mpr (onStrip_lt hb (log_lt_log (by norm_num) (by norm_num)))

variable (hB : HasDerivAt B β s) (hT : HasDerivAt T θ s) (hb : 0 < B s)
include hB hT hb

lemma value_path : HasDerivAt (fun s => lineValue p (c + T s) (B s)) (β * lineSlope p (c + T s) (B s) + θ * rateSlopeOn p (c + T s) (B s)) s := by
  have pos : ∀ y, 0 < onStrip p (c + T s) y (B s) := fun y => onStrip_pos _ _ _ _
  refine (hasDeriv_units0 (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT)
    (strip_path _ hB hT) (pos _) (pos _) (pos _) (pos _) (pos _) (gap_on hb _)).congr_deriv ?_
  unfold lineSlope rateSlopeOn units1; ring

lemma rate_path : HasDerivAt (fun s => rateSlopeOn p (c + T s) (B s)) (β * rateSlopeMoves p (c + T s) (B s) + θ * rateBends p (c + T s) (B s)) s := by
  have pos : ∀ y, 0 < onStrip p (c + T s) y (B s) := fun y => onStrip_pos _ _ _ _
  refine (hasDeriv_units1 (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT)
    (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT)
    (strip_path _ hB hT) (pos _) (pos _) (pos _) (pos _) (pos _) (gap_on hb _)).congr_deriv ?_
  unfold rateSlopeMoves rateBends units2; ring

lemma slope_path : HasDerivAt (fun s => lineSlope p (c + T s) (B s)) (β * lineBend p (c + T s) (B s) + θ * rateSlopeMoves p (c + T s) (B s)) s := by
  have pos : ∀ y, 0 < onStrip p (c + T s) y (B s) := fun y => onStrip_pos _ _ _ _
  have k := fun y => (strip_path (p := p) (c := c) y hB hT).const_mul (p + y)
  refine (hasDeriv_units1 (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT) (strip_path _ hB hT)
    (strip_path _ hB hT) (k _) (k _) (k _) (k _) (k _) (k _) (k _) (pos _) (pos _) (pos _) (pos _) (pos _) (gap_on hb _)).congr_deriv ?_
  unfold lineBend rateSlopeMoves units2; ring

end Path

/-! ## The best rate lies in a band -/

lemma rateLik_on {b : ℝ} (hb : 0 < b) (p c : ℝ) : rateLik units200 b (exp (p * b + c)) = lineValue p c b := by
  rw [rateLik_units0 hb (exp_pos _)]
  simp only [power_onStrip (show (0:ℝ) < 2 by norm_num), power_onStrip (show (0:ℝ) < 5 by norm_num),
    power_onStrip (show (0:ℝ) < 10 by norm_num), power_onStrip (show (0:ℝ) < 30 by norm_num),
    power_onStrip (show (0:ℝ) < 150 by norm_num), power_onStrip (show (0:ℝ) < 250 by norm_num),
    power_onStrip (show (0:ℝ) < 600 by norm_num), lineValue]

/-- The slope in the rate itself. -/
lemma deriv_rate {b : ℝ} (hb : 0 < b) {x : ℝ} (hx : 0 < x) : HasDerivAt (rateLik units200 b) (rateSlopeOn 0 (log x) b / x) x := by
  have h := value_path (p := 0) (c := 0) (B := fun _ => b) (T := log) (hasDerivAt_const x b) (hasDerivAt_log hx.ne') hb
  refine (h.congr_of_eventuallyEq ?_).congr_deriv (by rw [zero_mul, zero_add, zero_add]; ring)
  filter_upwards [Ioi_mem_nhds hx] with y hy
  rw [← rateLik_on hb, zero_mul, zero_add, zero_add, exp_log hy]

/-- Its sign changes once. -/
lemma rate_sign {b T T' : ℝ} (hb : 0 < b) (h : T ≤ T') : (0 < rateSlopeOn 0 T' b → 0 < rateSlopeOn 0 T b) ∧ (rateSlopeOn 0 T b < 0 → rateSlopeOn 0 T' b < 0) := by
  have c := (sample_concave_rate units200_legal hb).antitoneOn_deriv (fun x hx => (deriv_rate hb hx).differentiableAt) (mem_Ioi.mpr (exp_pos T))
    (mem_Ioi.mpr (exp_pos T')) (exp_le_exp.mpr h)
  rw [show deriv (fun lam => logLik units200 (scaleAt b lam) b) (exp T) = _ from (deriv_rate hb (exp_pos T)).deriv,
    show deriv (fun lam => logLik units200 (scaleAt b lam) b) (exp T') = _ from (deriv_rate hb (exp_pos T')).deriv, log_exp, log_exp] at c
  have p := exp_pos T
  have p' := exp_pos T'
  constructor
  · intro k
    have := div_pos k p'
    exact (div_pos_iff_of_pos_right p).mp (this.trans_le c)
  · intro k
    have := div_neg_of_neg_of_pos k p
    by_contra hc
    exact absurd (c.trans_lt this) (not_lt.mpr (div_nonneg (not_lt.mp hc) p'.le))

/-- A point at which the slope in the rate is 0 lies within `t` of the line, if that has the right sign at both edges. -/
lemma in_band {p c t b T : ℝ} (hb : 0 < b) (h1 : 0 < rateSlopeOn p (c - t) b) (h2 : rateSlopeOn p (c + t) b < 0) (h0 : rateSlopeOn 0 T b = 0) :
    T - (p * b + c) ∈ Ioo (-t) t := by
  rw [(slopes_turn p _ b).1] at h1 h2
  constructor
  · by_contra hc
    have := (rate_sign hb (show T ≤ p * b + (c - t) by linarith)).1 h1; linarith
  · by_contra hc
    have := (rate_sign hb (show p * b + (c + t) ≤ T by linarith)).2 h2; linarith

/-- From the middle of a strip. -/
lemma near_middle {f f' : ℝ → ℝ} {m h K : ℝ} (hd : ∀ b ∈ Icc (m - h) (m + h), HasDerivAt f (f' b) b) (hK : ∀ b ∈ Icc (m - h) (m + h), f' b ∈ Icc (-K) K)
    {b : ℝ} (hb : b ∈ Icc (m - h) (m + h)) : |f b - f m| ≤ K * h := by
  have hh : 0 ≤ h := by linarith [hb.1, hb.2]
  have hm : m ∈ Icc (m - h) (m + h) := ⟨by linarith, by linarith⟩
  have h4 := (convex_Icc (m - h) (m + h)).norm_image_sub_le_of_norm_hasDerivWithin_le (fun x hx => (hd x hx).hasDerivWithinAt) (fun x hx => abs_le.mpr (hK x hx)) hm hb
  rw [norm_eq_abs, norm_eq_abs] at h4
  have hK0 : 0 ≤ K := (abs_nonneg _).trans (abs_le.mpr (hK m hm))
  exact h4.trans (mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩) hK0)

/-- The right sign at both edges, from the middle. -/
lemma edges {p c m h t s₁ s₂ k₁ k₂ : ℝ} (hm : 0 < m - h) (e1 : s₁ ≤ rateSlopeOn p (c - t) m) (e2 : rateSlopeOn p (c + t) m ≤ -s₂)
    (k1 : ∀ b ∈ Icc (m - h) (m + h), rateSlopeMoves p (c - t) b ∈ Icc (-k₁) k₁) (k2 : ∀ b ∈ Icc (m - h) (m + h), rateSlopeMoves p (c + t) b ∈ Icc (-k₂) k₂)
    (l1 : k₁ * h < s₁) (l2 : k₂ * h < s₂) {b : ℝ} (hb : b ∈ Icc (m - h) (m + h)) : 0 < rateSlopeOn p (c - t) b ∧ rateSlopeOn p (c + t) b < 0 := by
  have d : ∀ c b, 0 < b → HasDerivAt (rateSlopeOn p c) (rateSlopeMoves p c b) b := fun c b hb => by
    have := rate_path (p := p) (c := c) (B := id) (T := fun _ => 0) (hasDerivAt_id b) (hasDerivAt_const b 0) hb
    simpa using this
  have a1 := abs_le.mp (near_middle (fun x hx => d (c - t) x (hm.trans_le hx.1)) k1 hb)
  have a2 := abs_le.mp (near_middle (fun x hx => d (c + t) x (hm.trans_le hx.1)) k2 hb)
  exact ⟨by linarith [a1.1], by linarith [a2.2]⟩

/-! ## The three kinds of strips -/

/-- **A strip without a flat point.** -/
theorem no_flat {p c m h t s₁ s₂ k₁ k₂ K C d : ℝ} (hm : 0 < m - h) (e1 : s₁ ≤ rateSlopeOn p (c - t) m) (e2 : rateSlopeOn p (c + t) m ≤ -s₂)
    (k1 : ∀ b ∈ Icc (m - h) (m + h), rateSlopeMoves p (c - t) b ∈ Icc (-k₁) k₁) (k2 : ∀ b ∈ Icc (m - h) (m + h), rateSlopeMoves p (c + t) b ∈ Icc (-k₂) k₂)
    (l1 : k₁ * h < s₁) (l2 : k₂ * h < s₂) (hd : d ≤ lineSlope p c m ∨ lineSlope p c m ≤ -d)
    (hK : ∀ b ∈ Icc (m - h) (m + h), lineBend p c b ∈ Icc (-K) K)
    (hC : ∀ b ∈ Icc (m - h) (m + h), ∀ u ∈ Icc (-t) t, rateSlopeMoves p (c + u) b ∈ Icc (-C) C) (l3 : K * h + C * t < d) :
    ∀ b ∈ Icc (m - h) (m + h), ∀ T, ¬Flat b T := by
  intro b hb T hF
  have hb0 := hm.trans_le hb.1
  obtain ⟨g1, g2⟩ := edges hm e1 e2 k1 k2 l1 l2 hb
  have ht := in_band hb0 g1 g2 hF.2
  set u := T - (p * b + c) with hu
  have eT : T = p * b + (c + u) := by rw [hu]; ring
  rw [eT, flat_on] at hF
  have a1 := near_middle (f := lineSlope p c) (f' := lineBend p c) (fun x hx => by
    have := slope_path (p := p) (c := c) (B := id) (T := fun _ => 0) (hasDerivAt_id x) (hasDerivAt_const x 0) (hm.trans_le hx.1)
    simpa using this) hK hb
  have t0 : 0 < t := by linarith [ht.1, ht.2]
  have a2 := near_middle (m := 0) (h := t) (f := fun u => lineSlope p (c + u) b) (f' := fun u => rateSlopeMoves p (c + u) b) (fun x _ => by
    have := slope_path (p := p) (c := c) (B := fun _ => b) (T := id) (hasDerivAt_const x b) (hasDerivAt_id x) hb0
    simpa using this) (by simpa using hC b hb) (by simpa using Ioo_subset_Icc_self ht)
  simp only [add_zero, hF.1] at a2
  obtain ⟨b1, b2⟩ := abs_le.mp a1
  obtain ⟨b3, b4⟩ := abs_le.mp a2
  rcases hd with hd | hd <;> linarith

/-- The likelihood at `(b, T)` is no top: some point as near as one likes is higher. -/
def NoTop (b T : ℝ) : Prop := ¬∀ᶠ q : ℝ × ℝ in 𝓝 (b, T), lineValue 0 q.2 q.1 ≤ lineValue 0 T b

/-- **A strip without a peak.** -/
theorem no_top {p c m h t s₁ s₂ k₁ k₂ : ℝ} (hm : 0 < m - h) (e1 : s₁ ≤ rateSlopeOn p (c - t) m) (e2 : rateSlopeOn p (c + t) m ≤ -s₂)
    (k1 : ∀ b ∈ Icc (m - h) (m + h), rateSlopeMoves p (c - t) b ∈ Icc (-k₁) k₁) (k2 : ∀ b ∈ Icc (m - h) (m + h), rateSlopeMoves p (c + t) b ∈ Icc (-k₂) k₂)
    (l1 : k₁ * h < s₁) (l2 : k₂ * h < s₂) (hQ : ∀ b ∈ Icc (m - h) (m + h), ∀ u ∈ Icc (-t) t, 0 < lineBend p (c + u) b) :
    ∀ b ∈ Icc (m - h) (m + h), ∀ T, Flat b T → NoTop b T := by
  intro b hb T hF ht
  have hb0 := hm.trans_le hb.1
  obtain ⟨g1, g2⟩ := edges hm e1 e2 k1 k2 l1 l2 hb
  have hu := in_band hb0 g1 g2 hF.2
  set u := T - (p * b + c) with hudef
  have eT : T = p * b + (c + u) := by rw [hudef]; ring
  have hF' := hF
  rw [eT, flat_on] at hF'
  -- along the line through the point
  have d1 : ∀ x, 0 < x → HasDerivAt (lineValue p (c + u)) (lineSlope p (c + u) x) x := fun x hx => by
    have := value_path (p := p) (c := c + u) (B := id) (T := fun _ => 0) (hasDerivAt_id x) (hasDerivAt_const x 0) hx
    simpa using this
  have d2 : ∀ x, 0 < x → HasDerivAt (lineSlope p (c + u)) (lineBend p (c + u) x) x := fun x hx => by
    have := slope_path (p := p) (c := c + u) (B := id) (T := fun _ => 0) (hasDerivAt_id x) (hasDerivAt_const x 0) hx
    simpa using this
  have loc : ∀ᶠ x in 𝓝 b, lineValue p (c + u) x ≤ lineValue p (c + u) b := by
    have cont : Tendsto (fun x : ℝ => (x, p * x + (c + u))) (𝓝 b) (𝓝 (b, T)) := by
      rw [eT]; exact (by fun_prop : Continuous fun x : ℝ => (x, p * x + (c + u))).tendsto b
    filter_upwards [cont.eventually ht, Ioi_mem_nhds hb0] with x hx hx0
    have e : ∀ x, 0 < x → lineValue p (c + u) x = lineValue 0 (p * x + (c + u)) x := fun x hx => by
      rw [← rateLik_on hx, ← rateLik_on hx]; congr 2; ring
    rw [e x hx0, e b hb0, ← eT]; exact hx
  -- to the right the slope is above 0
  have up : ∀ᶠ x in 𝓝[>] b, 0 < lineSlope p (c + u) x := by
    have k := hQ b hb u (Ioo_subset_Icc_self hu)
    have := (hasDerivAt_iff_tendsto_slope.mp (d2 b hb0)).eventually (lt_mem_nhds k)
    have r : 𝓝[>] b ≤ 𝓝[≠] b := nhdsWithin_mono b fun x (hx : b < x) => ne_of_gt hx
    filter_upwards [r this, self_mem_nhdsWithin] with x hx hxb
    have hxb : b < x := hxb
    rw [slope_def_field, hF'.1, sub_zero] at hx
    exact (div_pos_iff_of_pos_right (by linarith)).mp hx
  obtain ⟨e, he, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp up
  have he : b < e := he
  have ioo : ∀ᶠ x in 𝓝[>] b, x ∈ Ioo b e := Ioo_mem_nhdsGT he
  obtain ⟨x, hx, hle⟩ := (ioo.and (loc.filter_mono nhdsWithin_le_nhds)).exists
  obtain ⟨y, hy, k⟩ := exists_hasDerivAt_eq_slope (lineValue p (c + u)) (lineSlope p (c + u)) hx.1 (fun y hy => (d1 y (hb0.trans_le hy.1)).continuousAt.continuousWithinAt)
    fun y hy => d1 y (hb0.trans hy.1)
  have pos : 0 < lineSlope p (c + u) y := hsub ⟨hy.1, hy.2.trans hx.2⟩
  rw [k, div_pos_iff_of_pos_right (by linarith [hx.1])] at pos
  linarith

/-- **A strip with one flat point at most.** On the whole band about one line the likelihood is strictly concave. -/
theorem one_flat {p c t : ℝ} {I : Set ℝ} (hI : Convex ℝ I) (h0 : ∀ b ∈ I, 0 < b) (hs : ∀ b ∈ I, 0 < rateSlopeOn p (c - t) b ∧ rateSlopeOn p (c + t) b < 0)
    (hH : ∀ b ∈ I, ∀ u ∈ Icc (-t) t, lineBend p (c + u) b < 0 ∧ rateSlopeMoves p (c + u) b ^ 2 < lineBend p (c + u) b * rateBends p (c + u) b)
    {b b' T T' : ℝ} (hb : b ∈ I) (hb' : b' ∈ I) (hF : Flat b T) (hF' : Flat b' T') : b = b' ∧ T = T' := by
  have hu := in_band (h0 b hb) (hs b hb).1 (hs b hb).2 hF.2
  have hu' := in_band (h0 b' hb') (hs b' hb').1 (hs b' hb').2 hF'.2
  set u := T - (p * b + c) with hudef
  set u' := T' - (p * b' + c) with hudef'
  have eT : T = p * b + (c + u) := by rw [hudef]; ring
  have eT' : T' = p * b' + (c + u') := by rw [hudef']; ring
  rw [eT, flat_on] at hF
  rw [eT', flat_on] at hF'
  by_contra hne
  have ne : b' - b ≠ 0 ∨ u' - u ≠ 0 := by
    by_contra hc
    push Not at hc
    have e1 : b = b' := by linarith [hc.1]
    have e2 : u = u' := by linarith [hc.2]
    exact hne ⟨e1, by rw [eT, eT', e1, e2]⟩
  -- the slope along the segment between the two points
  have dB : ∀ s : ℝ, HasDerivAt (fun s : ℝ => b + s * (b' - b)) (b' - b) s := fun s => by simpa using ((hasDerivAt_id s).mul_const (b' - b)).const_add b
  have dU : ∀ s : ℝ, HasDerivAt (fun s : ℝ => u + s * (u' - u)) (u' - u) s := fun s => by simpa using ((hasDerivAt_id s).mul_const (u' - u)).const_add u
  have inI : ∀ s ∈ Icc (0:ℝ) 1, b + s * (b' - b) ∈ I := fun s hs => by
    have := hI hb hb' (sub_nonneg.mpr hs.2) hs.1 (by ring)
    simpa [smul_eq_mul, show (1 - s) * b + s * b' = b + s * (b' - b) by ring] using this
  have inU : ∀ s ∈ Icc (0:ℝ) 1, u + s * (u' - u) ∈ Icc (-t) t := fun s hs => by
    have := (convex_Icc (-t) t) (Ioo_subset_Icc_self hu) (Ioo_subset_Icc_self hu') (sub_nonneg.mpr hs.2) hs.1 (by ring)
    rwa [smul_eq_mul, smul_eq_mul, show (1 - s) * u + s * u' = u + s * (u' - u) by ring] at this
  set G : ℝ → ℝ := fun s => (b' - b) * lineSlope p (c + (u + s * (u' - u))) (b + s * (b' - b)) + (u' - u) * rateSlopeOn p (c + (u + s * (u' - u))) (b + s * (b' - b)) with hG
  have der : ∀ s ∈ Icc (0:ℝ) 1, HasDerivAt G ((b' - b) * ((b' - b) * lineBend p (c + (u + s * (u' - u))) (b + s * (b' - b)) +
      (u' - u) * rateSlopeMoves p (c + (u + s * (u' - u))) (b + s * (b' - b))) + (u' - u) * ((b' - b) * rateSlopeMoves p (c + (u + s * (u' - u))) (b + s * (b' - b)) +
      (u' - u) * rateBends p (c + (u + s * (u' - u))) (b + s * (b' - b)))) s := fun s hs =>
    ((slope_path (dB s) (dU s) (h0 _ (inI s hs))).const_mul (b' - b)).add ((rate_path (dB s) (dU s) (h0 _ (inI s hs))).const_mul (u' - u))
  obtain ⟨s, hs, k⟩ := exists_hasDerivAt_eq_slope G _ one_pos (fun s hs => (der s hs).continuousAt.continuousWithinAt) fun s hs => der s (Ioo_subset_Icc_self hs)
  have g0 : G 0 = 0 := by simp only [hG, zero_mul, add_zero]; rw [hF.1, hF.2]; ring
  have g1 : G 1 = 0 := by
    simp only [hG, one_mul, add_sub_cancel]; rw [hF'.1, hF'.2]; ring
  rw [g0, g1, sub_self, zero_div] at k
  obtain ⟨q1, q2⟩ := hH _ (inI s (Ioo_subset_Icc_self hs)) _ (inU s (Ioo_subset_Icc_self hs))
  generalize lineBend p (c + (u + s * (u' - u))) (b + s * (b' - b)) = A at *
  generalize rateSlopeMoves p (c + (u + s * (u' - u))) (b + s * (b' - b)) = M at *
  generalize rateBends p (c + (u + s * (u' - u))) (b + s * (b' - b)) = E at *
  generalize b' - b = β at *
  generalize u' - u = γ at *
  have id : A * (β * (β * A + γ * M) + γ * (β * M + γ * E)) = (β * A + γ * M) ^ 2 + γ ^ 2 * (A * E - M ^ 2) := by ring
  rw [k, mul_zero] at id
  have w1 : 0 ≤ (β * A + γ * M) ^ 2 := sq_nonneg _
  have w2 : 0 ≤ γ ^ 2 * (A * E - M ^ 2) := mul_nonneg (sq_nonneg _) (by linarith)
  have z2 : γ ^ 2 * (A * E - M ^ 2) = 0 := by linarith
  have gz : γ = 0 := by
    rcases mul_eq_zero.mp z2 with h | h
    · exact pow_eq_zero_iff (two_ne_zero) |>.mp h
    · linarith
  rw [gz] at id ne
  have z1 : (β * A) ^ 2 = 0 := by linarith [show (β * A + 0 * M) ^ 2 = (β * A) ^ 2 by ring]
  have : β = 0 := (mul_eq_zero.mp (pow_eq_zero_iff (two_ne_zero) |>.mp z1)).resolve_right q1.ne
  exact ne.elim (fun h => h this) fun h => h rfl

/-! ## Peaks are flat points -/

lemma peak_flat {alpha beta : ℝ} (h : IsPeak units200 alpha beta) : 0 < beta ∧ Flat beta (log (alpha ^ (-beta))) ∧ ¬NoTop beta (log (alpha ^ (-beta))) := by
  obtain ⟨ha, hb, hev⟩ := h
  have hr : 0 < alpha ^ (-beta) := rpow_pos_of_pos ha _
  set T := log (alpha ^ (-beta)) with hT
  have eT : exp T = alpha ^ (-beta) := exp_log hr
  have val : ∀ x y, 0 < x → lineValue 0 y x = logLik units200 (scaleAt x (exp y)) x := fun x y hx => by
    rw [← rateLik_on hx, zero_mul, zero_add]; rfl
  have top : ∀ᶠ q : ℝ × ℝ in 𝓝 (beta, T), lineValue 0 q.2 q.1 ≤ lineValue 0 T beta := by
    have c : ContinuousAt (fun q : ℝ × ℝ => (scaleAt q.1 (exp q.2), q.1)) (beta, T) :=
      ((continuous_exp.comp continuous_snd).continuousAt.rpow (continuousAt_const.div continuousAt_fst hb.ne') (Or.inl (exp_pos _).ne')).prodMk continuousAt_fst
    have t := c.tendsto
    simp only [eT, scaleAt_rate ha hb] at t
    filter_upwards [t.eventually hev, (continuous_fst.tendsto (beta, T)).eventually (Ioi_mem_nhds hb)] with q hq hq0
    rw [val _ _ hq0, val _ _ hb, eT, scaleAt_rate ha hb]
    by_cases e : (scaleAt q.1 (exp q.2), q.1) = (alpha, beta)
    · rw [Prod.mk.injEq] at e; rw [e.1, e.2]
    · exact (hq e).le
  refine ⟨hb, ⟨?_, ?_⟩, fun h => h top⟩
  · have d := value_path (p := 0) (c := T) (B := id) (T := fun _ => 0) (hasDerivAt_id beta) (hasDerivAt_const beta 0) hb
    have m : IsLocalMax (fun s => lineValue 0 (T + (0:ℝ)) (id s)) beta := by
      have c : Tendsto (fun x : ℝ => (x, T)) (𝓝 beta) (𝓝 (beta, T)) := (by fun_prop : Continuous fun x : ℝ => (x, T)).tendsto beta
      filter_upwards [c.eventually top] with x hx
      simpa using hx
    have := m.hasDerivAt_eq_zero d
    simpa using this
  · have d := value_path (p := 0) (c := 0) (B := fun _ => beta) (T := id) (hasDerivAt_const T beta) (hasDerivAt_id T) hb
    have m : IsLocalMax (fun s => lineValue 0 ((0:ℝ) + id s) beta) T := by
      have c : Tendsto (fun x : ℝ => (beta, x)) (𝓝 T) (𝓝 (beta, T)) := (by fun_prop : Continuous fun x : ℝ => (beta, x)).tendsto T
      filter_upwards [c.eventually top] with x hx
      simpa using hx
    have := m.hasDerivAt_eq_zero d
    simpa using this

end Surpyval

#print axioms Surpyval.no_flat
#print axioms Surpyval.no_top
#print axioms Surpyval.one_flat
#print axioms Surpyval.peak_flat
