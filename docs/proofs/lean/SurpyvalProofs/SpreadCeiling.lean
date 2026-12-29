import SurpyvalProofs.SpreadBest

/-!
# `Distributional`: ceilings over all places and spreads, for a box of the spread's coefficients

Theorems D4 (`spread_ceiling`) and D5 (`spread_ceiling_box`) of `docs/proofs/additive_distributional.rst`. The page's `ψ_i(s)` is the highest value of `l_i(z) - s z`. It can be infinite; here a ceiling for it is a number `P` with
`l_i(z) - s z ≤ P` for all `z`, and `ψ_i(s)` is the least such number where there is one.

The step of D5 is `conj_convex`: in `t`, `ψ(s e ^ (-t))` is convex for a failure, and `ψ(s e ^ (-t)) + t ^ 2 / 2` for a unit still running or found failed.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.SpreadCeiling

open SpreadLaws SpreadModel SpreadBest GeneralLogConcave

/-- `P` is a ceiling for `l(z) - s z` over all `z`: `ψ(s) ≤ P`. -/
def Caps (l : ℝ → ℝ) (s P : ℝ) : Prop := ∀ z, l z - s * z ≤ P

section Conjugate

variable {l l' : ℝ → ℝ} {κ : ℝ}

/-- What is used of `l_i`: its slope `l'` falls strictly and is continuous, and `z l'(z) - κ log |l'(z)|` moves one way where `l'` keeps its sign. -/
structure Turns (l l' : ℝ → ℝ) (κ : ℝ) : Prop where
  hd : ∀ z, HasDerivAt l (l' z) z
  anti : StrictAnti l'
  cont : Continuous l'
  up : ∀ z z', z < z' → 0 < l' z' → z * l' z - κ * log (l' z) ≤ z' * l' z' - κ * log (l' z')
  down : ∀ z z', z < z' → l' z < 0 → z' * l' z' - κ * log (-l' z') ≤ z * l' z - κ * log (-l' z)

/-- Between two slopes at which there is a ceiling the highest value is reached. -/
lemma reached (h : Turns l l' κ) {s1 s2 s P1 P2 : ℝ} (h1 : Caps l s1 P1) (h2 : Caps l s2 P2) (hs1 : s1 < s) (hs2 : s < s2) : ∃ z, l' z = s ∧ ∀ y, l y - s * y ≤ l z - s * z := by
  have hc : Continuous l := continuous_iff_continuousAt.2 fun z => (h.hd z).continuousAt
  have ht : Tendsto (fun z => l z - s * z) atTop atBot := by
    refine tendsto_atBot_mono (fun z => ?_) (tendsto_atBot_add_const_left _ P1 (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop (sub_pos.2 hs1))))
    have := h1 z; simp only [Function.comp, id]; linarith
  have hb : Tendsto (fun z => l z - s * z) atBot atBot := by
    refine tendsto_atBot_mono (fun z => ?_) (tendsto_atBot_add_const_left _ P2 (tendsto_id.const_mul_atBot (sub_pos.2 hs2)))
    have := h2 z; simp only [id]; linarith
  obtain ⟨z, hz⟩ := (show Continuous fun z => l z - s * z by fun_prop).exists_forall_ge (by rw [cocompact_eq_atBot_atTop]; exact hb.sup ht)
  refine ⟨z, ?_, hz⟩
  have h3 : IsLocalMax (fun z => l z - s * z) z := Eventually.of_forall hz
  have h4 := h3.hasDerivAt_eq_zero ((h.hd z).sub ((hasDerivAt_id z).const_mul s))
  rw [mul_one] at h4; linarith

/-- **The step of Theorem D5** of additive_distributional.rst. In `t`, `ψ(s e ^ (-t)) + κ t ^ 2 / 2` is convex. -/
lemma conj_convex (h : Turns l l' κ) (hκ : 0 ≤ κ) {s t1 t2 P1 P2 : ℝ} (h1 : Caps l (s * exp (-t1)) P1) (h2 : Caps l (s * exp (-t2)) P2) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hab : a + b = 1) : Caps l (s * exp (-(a * t1 + b * t2))) (a * (P1 + κ * t1 ^ 2 / 2) + b * (P2 + κ * t2 ^ 2 / 2) - κ * (a * t1 + b * t2) ^ 2 / 2) := by
  -- the square is convex
  have hsq : κ * (a * t1 + b * t2) ^ 2 / 2 ≤ a * (κ * t1 ^ 2 / 2) + b * (κ * t2 ^ 2 / 2) := by
    have e : a * t1 ^ 2 + b * t2 ^ 2 - (a * t1 + b * t2) ^ 2 = a * b * (t1 - t2) ^ 2 := by
      have hb' : b = 1 - a := by linarith
      subst hb'; ring
    nlinarith [mul_nonneg hκ (mul_nonneg (mul_nonneg ha hb) (sq_nonneg (t1 - t2)))]
  -- the easy cases
  rcases eq_or_ne s 0 with rfl | hs0
  · intro z
    have a1 := h1 z
    have a2 := h2 z
    simp only [zero_mul, sub_zero] at a1 a2 ⊢
    have : l z = a * l z + b * l z := by rw [← add_mul, hab, one_mul]
    nlinarith [mul_le_mul_of_nonneg_left a1 ha, mul_le_mul_of_nonneg_left a2 hb]
  wlog h12 : t1 ≤ t2 generalizing t1 t2 P1 P2 a b
  · have := this h2 h1 hb ha (by linarith) (by rw [add_comm (b * t2)]; linarith) (not_le.1 h12).le
    rw [add_comm (b * t2), add_comm (b * (P2 + κ * t2 ^ 2 / 2))] at this
    exact this
  rcases h12.eq_or_lt with rfl | h12
  · have e : a * t1 + b * t1 = t1 := by rw [← add_mul, hab, one_mul]
    rw [e]
    intro z
    have a1 := h1 z
    have a2 := h2 z
    have : l z - s * exp (-t1) * z = a * (l z - s * exp (-t1) * z) + b * (l z - s * exp (-t1) * z) := by rw [← add_mul, hab, one_mul]
    have e2 : κ * t1 ^ 2 / 2 = a * (κ * t1 ^ 2 / 2) + b * (κ * t1 ^ 2 / 2) := by rw [← add_mul, hab, one_mul]
    nlinarith [mul_le_mul_of_nonneg_left a1 ha, mul_le_mul_of_nonneg_left a2 hb]
  rcases ha.eq_or_lt with rfl | ha
  · have hb1 : b = 1 := by linarith
    subst hb1
    intro z; have := h2 z; simp only [zero_mul, zero_add, one_mul]; linarith
  rcases hb.eq_or_lt with rfl | hb
  · have ha1 : a = 1 := by linarith
    subst ha1
    intro z; have := h1 z; simp only [zero_mul, add_zero, one_mul]; linarith
  -- between the ends the highest value is reached
  set σ : ℝ → ℝ := fun t => s * exp (-t) with hσ
  have hbetween : ∀ t ∈ Ioo t1 t2, ∃ z, l' z = σ t ∧ ∀ y, l y - σ t * y ≤ l z - σ t * z := by
    intro t ht
    have e1 : exp (-t) < exp (-t1) := exp_lt_exp.2 (neg_lt_neg ht.1)
    have e2 : exp (-t2) < exp (-t) := exp_lt_exp.2 (neg_lt_neg ht.2)
    rcases lt_or_gt_of_ne hs0 with hs | hs
    · exact reached h h1 h2 (mul_lt_mul_of_neg_left e1 hs) (mul_lt_mul_of_neg_left e2 hs)
    · exact reached h h2 h1 (mul_lt_mul_of_pos_left e2 hs) (mul_lt_mul_of_pos_left e1 hs)
  choose! Z hZ hZm using hbetween
  set f : ℝ → ℝ := fun t => l (Z t) - σ t * Z t with hf
  have hσd : ∀ t, HasDerivAt σ (-σ t) t := fun t => ((hasDerivAt_neg t).exp.const_mul s).congr_deriv (by simp only [hσ]; ring)
  -- the place of the highest value is continuous
  have hZc : ∀ t ∈ Ioo t1 t2, Tendsto Z (𝓝 t) (𝓝 (Z t)) := by
    intro t ht
    rw [Metric.tendsto_nhds]
    intro ε he
    have e1 : l' (Z t + ε) < σ t := by rw [← hZ t ht]; exact h.anti (by linarith)
    have e2 : σ t < l' (Z t - ε) := by rw [← hZ t ht]; exact h.anti (by linarith)
    have hc := (hσd t).continuousAt.tendsto
    filter_upwards [hc.eventually_const_lt e1, hc.eventually_lt_const e2, Ioo_mem_nhds ht.1 ht.2] with u u1 u2 u3
    rw [← hZ u u3] at u1 u2
    have k1 := h.anti.lt_iff_gt.1 u1
    have k2 := h.anti.lt_iff_gt.1 u2
    rw [Real.dist_eq, abs_lt]; constructor <;> linarith
  -- its value has the slope `σ Z`
  have hfd : ∀ t ∈ Ioo t1 t2, HasDerivAt f (σ t * Z t) t := by
    intro t ht
    rw [hasDerivAt_iff_tendsto_slope]
    have hslope : Tendsto (fun u => -((σ u - σ t) / (u - t))) (𝓝[≠] t) (𝓝 (σ t)) := by
      have := (hasDerivAt_iff_tendsto_slope.1 (hσd t)).neg
      rw [neg_neg] at this
      refine this.congr fun u => ?_
      rw [slope_def_field]
    have lim1 := hslope.mul_const (Z t)
    have lim2 := hslope.mul ((hZc t ht).mono_left nhdsWithin_le_nhds)
    have hsq0 : Tendsto (fun u => |(-((σ u - σ t) / (u - t))) * Z u - (-((σ u - σ t) / (u - t))) * Z t|) (𝓝[≠] t) (𝓝 0) := by
      have := (lim2.sub lim1).abs; rwa [sub_self, abs_zero] at this
    have hdiff : Tendsto (fun u => slope f t u - (-((σ u - σ t) / (u - t))) * Z t) (𝓝[≠] t) (𝓝 0) := by
      refine squeeze_zero_norm' ?_ hsq0
      filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Ioo_mem_nhds ht.1 ht.2)] with u hu hu2
      have hne : u - t ≠ 0 := sub_ne_zero.2 hu
      have b1 := hZm u hu2 (Z t)
      have b2 := hZm t ht (Z u)
      have b3 : 0 ≤ (f u - f t) - (σ t - σ u) * Z t := by simp only [hf]; linarith
      have b4 : (f u - f t) - (σ t - σ u) * Z t ≤ (σ t - σ u) * Z u - (σ t - σ u) * Z t := by simp only [hf]; linarith
      have e1 : slope f t u - (-((σ u - σ t) / (u - t))) * Z t = ((f u - f t) - (σ t - σ u) * Z t) / (u - t) := by rw [slope_def_field]; field_simp; ring
      have e2 : (-((σ u - σ t) / (u - t))) * Z u - (-((σ u - σ t) / (u - t))) * Z t = ((σ t - σ u) * Z u - (σ t - σ u) * Z t) / (u - t) := by field_simp; ring
      rw [e1, e2, Real.norm_eq_abs, abs_div, abs_div, abs_of_nonneg b3, abs_of_nonneg (b3.trans b4)]
      exact div_le_div_of_nonneg_right b4 (abs_nonneg _)
    have := hdiff.add lim1
    rw [zero_add] at this
    exact this.congr fun u => by ring
  -- with the square its slope rises
  have hmono : ∀ t ∈ Ioo t1 t2, ∀ u ∈ Ioo t1 t2, t < u → σ t * Z t + κ * t ≤ σ u * Z u + κ * u := by
    intro t ht u hu htu
    have e : exp (-u) < exp (-t) := exp_lt_exp.2 (neg_lt_neg htu)
    rcases lt_or_gt_of_ne hs0 with hs | hs
    · have s1 : σ t < σ u := mul_lt_mul_of_neg_left e hs
      have s2 : σ u < 0 := mul_neg_of_neg_of_pos hs (exp_pos _)
      have s0 : σ t < 0 := s1.trans s2
      rw [← hZ t ht, ← hZ u hu] at s1
      have k := h.down (Z u) (Z t) (h.anti.lt_iff_gt.1 s1) (by rw [hZ u hu]; exact s2)
      rw [hZ t ht, hZ u hu] at k
      have l1 : ∀ v, log (-σ v) = log (-s) - v := fun v => by
        rw [show -σ v = -s * exp (-v) by simp only [hσ]; ring, log_mul (by linarith) (exp_ne_zero _), log_exp]; ring
      rw [l1, l1] at k; linarith
    · have s1 : σ u < σ t := mul_lt_mul_of_pos_left e hs
      have s2 : 0 < σ u := mul_pos hs (exp_pos _)
      rw [← hZ t ht, ← hZ u hu] at s1
      have k := h.up (Z t) (Z u) (h.anti.lt_iff_gt.1 s1) (by rw [hZ u hu]; exact s2)
      rw [hZ t ht, hZ u hu] at k
      have l1 : ∀ v, log (σ v) = log s - v := fun v => by
        rw [hσ]; simp only; rw [log_mul hs.ne' (exp_ne_zero _), log_exp]; ring
      rw [l1, l1] at k; linarith
  have hconv : ConvexOn ℝ (Ioo t1 t2) fun t => f t + κ * t ^ 2 / 2 := by
    have hd : ∀ t ∈ Ioo t1 t2, HasDerivAt (fun t => f t + κ * t ^ 2 / 2) (σ t * Z t + κ * t) t := fun t ht =>
      ((hfd t ht).add (((hasDerivAt_pow 2 t).const_mul κ).div_const 2)).congr_deriv (by push_cast; ring)
    refine MonotoneOn.convexOn_of_deriv (convex_Ioo _ _) (fun t ht => (hd t ht).continuousAt.continuousWithinAt) ?_ ?_
    · rw [interior_Ioo]; exact fun t ht => (hd t ht).differentiableAt.differentiableWithinAt
    · rw [interior_Ioo]
      intro t ht u hu htu
      rw [(hd t ht).deriv, (hd u hu).deriv]
      rcases htu.eq_or_lt with rfl | htu
      · exact le_rfl
      · exact hmono t ht u hu htu
  -- the ends, as limits from inside
  set T := a * t1 + b * t2 with hT
  have hTin : T ∈ Ioo t1 t2 := by
    have ha' : a = 1 - b := by linarith
    have e1 : T = t1 + b * (t2 - t1) := by rw [hT, ha']; ring
    have e2 : T = t2 - a * (t2 - t1) := by rw [hT, show b = 1 - a by linarith]; ring
    exact ⟨by rw [e1]; linarith [mul_pos hb (sub_pos.2 h12)], by rw [e2]; linarith [mul_pos ha (sub_pos.2 h12)]⟩
  -- near an end the highest value is at most a little more than the ceiling there
  have hcap : ∀ t ∈ Ioo t1 t2, f t ≤ P1 + (σ t1 - σ t) / (σ t1 - σ t2) * (P2 - P1) := by
    intro t ht
    have hne : σ t1 - σ t2 ≠ 0 := by
      have e : exp (-t2) < exp (-t1) := exp_lt_exp.2 (neg_lt_neg h12)
      rw [hσ]; simp only; rw [← mul_sub]; exact mul_ne_zero hs0 (by linarith)
    set η := (σ t1 - σ t) / (σ t1 - σ t2) with hη
    have e1 : exp (-t) < exp (-t1) := exp_lt_exp.2 (neg_lt_neg ht.1)
    have e2 : exp (-t2) < exp (-t) := exp_lt_exp.2 (neg_lt_neg ht.2)
    have hη1 : η = (exp (-t1) - exp (-t)) / (exp (-t1) - exp (-t2)) := by
      rw [hη, hσ]; simp only; rw [← mul_sub, ← mul_sub, mul_div_mul_left _ _ hs0]
    have hη0 : 0 ≤ η := by rw [hη1]; exact div_nonneg (by linarith) (by linarith)
    have hηl : η ≤ 1 := by rw [hη1, div_le_one (by linarith)]; linarith
    have hσt : σ t = (1 - η) * σ t1 + η * σ t2 := by rw [hη]; field_simp; ring
    have a1 := h1 (Z t)
    have a2 := h2 (Z t)
    have a1' : l (Z t) - σ t1 * Z t ≤ P1 := a1
    have a2' : l (Z t) - σ t2 * Z t ≤ P2 := a2
    have : f t = (1 - η) * (l (Z t) - σ t1 * Z t) + η * (l (Z t) - σ t2 * Z t) := by simp only [hf]; rw [hσt]; ring
    rw [this]
    nlinarith [mul_le_mul_of_nonneg_left a1' (sub_nonneg.2 hηl), mul_le_mul_of_nonneg_left a2' hη0]
  have hmain : f T + κ * T ^ 2 / 2 ≤ a * (P1 + κ * t1 ^ 2 / 2) + b * (P2 + κ * t2 ^ 2 / 2) := by
    -- the points `e` of the way to `T` from each end
    let u1 : ℝ → ℝ := fun e => t1 + e * (T - t1)
    let u2 : ℝ → ℝ := fun e => t2 + e * (T - t2)
    have hineq : ∀ e ∈ Ioo (0 : ℝ) 1, f T + κ * T ^ 2 / 2 ≤ a * (P1 + (σ t1 - σ (u1 e)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u1 e) ^ 2 / 2) +
        b * (P1 + (σ t1 - σ (u2 e)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u2 e) ^ 2 / 2) := by
      intro e he
      have m1 : u1 e ∈ Ioo t1 t2 := ⟨by simp only [u1]; nlinarith [mul_pos he.1 (sub_pos.2 hTin.1)], by simp only [u1]; nlinarith [mul_pos (sub_pos.2 he.2) (sub_pos.2 hTin.1), hTin.2]⟩
      have m2 : u2 e ∈ Ioo t1 t2 := ⟨by simp only [u2]; nlinarith [mul_pos (sub_pos.2 he.2) (sub_pos.2 hTin.2), hTin.1], by simp only [u2]; nlinarith [mul_pos he.1 (sub_pos.2 hTin.2)]⟩
      have k := hconv.2 m1 m2 ha.le hb.le hab
      have eT : a • u1 e + b • u2 e = T := by
        simp only [u1, u2, smul_eq_mul]
        have : a * (t1 + e * (T - t1)) + b * (t2 + e * (T - t2)) = (a * t1 + b * t2) + e * ((a + b) * T - (a * t1 + b * t2)) := by ring
        rw [this, hab, ← hT]; ring
      rw [eT] at k
      simp only [smul_eq_mul] at k
      have c1 := mul_le_mul_of_nonneg_left (hcap _ m1) ha.le
      have c2 := mul_le_mul_of_nonneg_left (hcap _ m2) hb.le
      linarith
    have hne : σ t1 - σ t2 ≠ 0 := by
      have e : exp (-t2) < exp (-t1) := exp_lt_exp.2 (neg_lt_neg h12)
      rw [hσ]; simp only; rw [← mul_sub]; exact mul_ne_zero hs0 (by linarith)
    have hσc : Continuous σ := continuous_iff_continuousAt.2 fun t => (hσd t).continuousAt
    have hlim : Tendsto (fun e : ℝ => a * (P1 + (σ t1 - σ (u1 e)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u1 e) ^ 2 / 2) +
        b * (P1 + (σ t1 - σ (u2 e)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u2 e) ^ 2 / 2)) (𝓝[>] 0) (𝓝 (a * (P1 + κ * t1 ^ 2 / 2) + b * (P2 + κ * t2 ^ 2 / 2))) := by
      have hc : Continuous fun e : ℝ => a * (P1 + (σ t1 - σ (u1 e)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u1 e) ^ 2 / 2) +
          b * (P1 + (σ t1 - σ (u2 e)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u2 e) ^ 2 / 2) := by
        have c1 : Continuous u1 := by fun_prop
        have c2 : Continuous u2 := by fun_prop
        have d1 := hσc.comp c1
        have d2 := hσc.comp c2
        simp only [Function.comp_def] at d1 d2
        fun_prop
      have k := (hc.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      have e0 : a * (P1 + (σ t1 - σ (u1 0)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u1 0) ^ 2 / 2) + b * (P1 + (σ t1 - σ (u2 0)) / (σ t1 - σ t2) * (P2 - P1) + κ * (u2 0) ^ 2 / 2) =
          a * (P1 + κ * t1 ^ 2 / 2) + b * (P2 + κ * t2 ^ 2 / 2) := by
        simp only [u1, u2, zero_mul, add_zero, sub_self, zero_div, div_self hne]; ring
      rw [e0] at k; exact k
    exact ge_of_tendsto hlim (by filter_upwards [Ioo_mem_nhdsGT zero_lt_one] with e he using hineq e he)
  intro y
  have := hZm T hTin y
  simp only [hf] at hmain
  linarith

end Conjugate

/-! ## The kinds of rows -/

/-- 0 for a failure at a known age, and 1 for the other rows. -/
def bent : Known → ℝ
  | .failed => 0
  | _ => 1

/-- `z g ≤ F`, if the density is highest at 0: the mean of `1 + v h'(v)` below `z` is at most 1. -/
lemma le_below {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) (h0 : ψ 0 = 0) (z : ℝ) : z * g z ≤ F z := by
  rcases le_total z 0 with hz | hz
  · exact (mul_nonpos_of_nonpos_of_nonneg hz (h.pos z).le).trans (h.F_pos z).le
  · have hd : ∀ x, HasDerivAt (fun x => F x - x * g x) (-(x * ψ x) * g x) x := fun x =>
      ((h.density x).sub ((hasDerivAt_id x).mul (h.slope x))).congr_deriv (by simp only [id]; ring)
    have hm : MonotoneOn (fun x => F x - x * g x) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (hd x).continuousAt.continuousWithinAt) (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
      rw [interior_Ici] at hx
      rw [(hd x).deriv]
      have := h.falls (le_of_lt (mem_Ioi.1 hx))
      rw [h0] at this
      exact mul_nonneg (neg_nonneg.2 (mul_nonpos_of_nonneg_of_nonpos (le_of_lt (mem_Ioi.1 hx)) this)) (h.pos x).le
    have := hm (mem_Ici.2 le_rfl) (mem_Ici.2 hz) hz
    simp only [zero_mul, sub_zero] at this
    linarith [h.F_pos 0]

/-- The log of the chance to be below `z`, for any law whose density is highest at 0. -/
lemma turns_below {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (h0 : ψ 0 = 0) : Turns (fun z => log (F z)) (fun z => g z / F z) 1 := by
  have hd := fun z => (h.hasDeriv_log_below z)
  have hpos : ∀ z, 0 < g z / F z := fun z => div_pos (h.pos z) (h.F_pos z)
  have hneg : ∀ z, g z * (ψ z * F z - g z) / F z ^ 2 < 0 := fun z =>
    div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (h.pos z) (by linarith [(h.below z).2 hs])) (pow_pos (h.F_pos z) 2)
  have hanti : StrictAnti fun z => g z / F z := strictAnti_of_deriv_neg fun z => by rw [(hd z).2.deriv]; exact hneg z
  refine ⟨fun z => (hd z).1, hanti, continuous_iff_continuousAt.2 fun z => (hd z).2.continuousAt, fun z z' hz _ => ?_, fun z z' _ hz => absurd (hpos z) (not_lt.2 hz.le)⟩
  have hm : Monotone fun z => z * (g z / F z) - 1 * log (g z / F z) := by
    have hd' : ∀ z, HasDerivAt (fun z => z * (g z / F z) - 1 * log (g z / F z))
        (g z / F z + g z * (ψ z * F z - g z) / F z ^ 2 * ((z * (g z / F z) - 1) / (g z / F z))) z := fun z => by
      have h1 := (hpos z).ne'
      refine (((hasDerivAt_id z).mul (hd z).2).sub (((hd z).2.log h1).const_mul 1)).congr_deriv ?_
      simp only [id]
      have hF := (h.F_pos z).ne'
      have hg := (h.pos z).ne'
      field_simp
      ring
    refine monotone_of_deriv_nonneg (fun z => (hd' z).differentiableAt) fun z => ?_
    rw [(hd' z).deriv]
    have h1 : z * (g z / F z) - 1 ≤ 0 := by
      have := le_below h h0 z
      rw [mul_div_assoc', sub_nonpos, div_le_one (h.F_pos z)]; exact this
    have h2 := mul_nonneg_of_nonpos_of_nonpos (hneg z).le (div_nonpos_of_nonpos_of_nonneg h1 (hpos z).le)
    linarith [hpos z]
  exact hm hz.le

/-- Every kind of row is as `conj_convex` asks. -/
lemma turns (L : SpreadLaw) (k : Known) : Turns (L.add k) (L.slope k) (bent k) := by
  cases k with
  | failed =>
    have hl : Continuous fun z : ℝ => 1 - 2 * (1 + exp (-z))⁻¹ :=
      continuous_const.sub (continuous_const.mul ((by fun_prop : Continuous fun z : ℝ => 1 + exp (-z)).inv₀ fun z => by positivity))
    have he : Continuous fun z : ℝ => 1 - exp z := by fun_prop
    have hg : Continuous fun z : ℝ => -(1 - exp (-z)) := by fun_prop
    have hn : Continuous fun z : ℝ => -z := by fun_prop
    have hc : Continuous L.ψ := by
      cases L
      exacts [he, he, hg, hl, hl, hn, hn]
    refine ⟨L.hasDeriv_add .failed, L.psi_anti, hc, fun z z' hz h => ?_, fun z z' hz h => ?_⟩
    · have h1 : L.ψ z' < L.ψ z := L.psi_anti hz
      have h : 0 < L.ψ z' := h
      have h2 : z' < 0 := by rw [← L.psi_zero] at h; exact L.psi_anti.lt_iff_gt.1 h
      simp only [bent, zero_mul, sub_zero, SpreadLaw.slope]
      nlinarith
    · have h1 : L.ψ z' < L.ψ z := L.psi_anti hz
      have h : L.ψ z < 0 := h
      have h2 : 0 < z := by rw [← L.psi_zero] at h; exact L.psi_anti.lt_iff_gt.1 h
      simp only [bent, zero_mul, sub_zero, SpreadLaw.slope]
      nlinarith
  | found => exact turns_below L.lc L.psi_anti L.psi_zero
  | running =>
    have t := turns_below L.lc.flip (fun x y hxy => neg_lt_neg (L.psi_anti (neg_lt_neg hxy))) (by simp only [neg_zero, L.psi_zero])
    have e1 : ∀ z, L.add .running z = log (1 - L.F (-(-z))) := fun z => by rw [neg_neg]; rfl
    have e2 : ∀ z, L.slope .running z = -(L.g (-(-z)) / (1 - L.F (-(-z)))) := fun z => by rw [neg_neg]; rfl
    refine ⟨L.hasDeriv_add .running, fun x y hxy => ?_, ?_, fun z z' _ h => ?_, fun z z' hz _ => ?_⟩
    · rw [e2, e2]; exact neg_lt_neg (t.anti (neg_lt_neg hxy))
    · have : L.slope .running = fun z => -(L.g (-(-z)) / (1 - L.F (-(-z)))) := funext e2
      rw [this]; exact (t.cont.comp continuous_neg).neg
    · have h1 := div_pos (L.lc.pos z') (sub_pos.2 (L.lc.F_lt_one z'))
      simp only [SpreadLaw.slope] at h; linarith
    · have h1 : 0 < L.g (-(-z)) / (1 - L.F (-(-z))) := div_pos (L.lc.pos _) (sub_pos.2 (L.lc.F_lt_one _))
      have := t.up (-z') (-z) (neg_lt_neg hz) h1
      rw [e2, e2, neg_neg (L.g (-(-z')) / _), neg_neg (L.g (-(-z)) / _)]
      simp only [bent]; linarith

/-! ## Theorem D4 -/

variable {ι : Type*} [Fintype ι] {p q : ℕ}

/-- **Theorem D4** of additive_distributional.rst. Take numbers `s` and coefficients `g0` of the spread such that `sum n s e ^ (w ⬝ᵥ g0) x = 0` and `K = -sum n s e ^ (w ⬝ᵥ g0) y > 0`. Then at every other coefficients `g0 + d` the log-likelihood is, for all `b0` and
places at once, at most `R log (R / K) - R` and the sum of the `n ψ_i(s e ^ (-w ⬝ᵥ d))`. -/
theorem spread_ceiling (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) {s : ι → ℝ} {g0 : Fin q → ℝ} (hbal : ∑ i, (D.n i * s i * exp (g0 ⬝ᵥ D.w i)) • D.x i = 0) {K : ℝ}
    (hK : K = -∑ i, D.n i * s i * exp (g0 ⬝ᵥ D.w i) * D.y i) (hK0 : 0 < K) {d : Fin q → ℝ} {P : ι → ℝ} (hP : ∀ i, Caps (L.add (D.known i)) (s i * exp (-(d ⬝ᵥ D.w i))) (P i))
    {b0 : ℝ} (hb : 0 < b0) (c : Fin p → ℝ) : lineLik L D b0 c (g0 + d) ≤ D.R * log (D.R / K) - D.R + ∑ i, D.n i * P i := by
  have h1 : ∑ i, D.n i * s i * exp (g0 ⬝ᵥ D.w i) * (c ⬝ᵥ D.x i) = 0 := by
    have := congrArg (fun v => c ⬝ᵥ v) hbal
    simpa [dotProduct_sum, dotProduct_smul] using this
  have h2 : ∀ i, D.n i * L.add (D.known i) (exp ((g0 + d) ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i)) ≤
      D.n i * P i + D.n i * s i * exp (g0 ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i) := fun i => by
    have := mul_le_mul_of_nonneg_left (hP i (exp ((g0 + d) ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i))) (hD.n_pos i).le
    have e : s i * exp (-(d ⬝ᵥ D.w i)) * (exp ((g0 + d) ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i)) = s i * exp (g0 ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i) := by
      have : exp (-(d ⬝ᵥ D.w i)) * exp ((g0 + d) ⬝ᵥ D.w i) = exp (g0 ⬝ᵥ D.w i) := by rw [← exp_add, add_dotProduct]; congr 1; ring
      linear_combination s i * (b0 * D.y i - c ⬝ᵥ D.x i) * this
    rw [e] at this; linarith
  have h3 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h2 i
  have e : ∑ i, D.n i * s i * exp (g0 ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i) = -(K * b0) := by
    have : ∑ i, D.n i * s i * exp (g0 ⬝ᵥ D.w i) * (b0 * D.y i - c ⬝ᵥ D.x i) =
        b0 * ∑ i, D.n i * s i * exp (g0 ⬝ᵥ D.w i) * D.y i - ∑ i, D.n i * s i * exp (g0 ⬝ᵥ D.w i) * (c ⬝ᵥ D.x i) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [this, h1, hK]; ring
  rw [Finset.sum_add_distrib, e] at h3
  have h4 := log_line_le (R_pos hD) hK0 hb
  unfold lineLik; linarith

/-! ## Theorem D5 -/

/-- **Theorem D5** of additive_distributional.rst. Over a box of `d`, `|d a| ≤ ρ a`, the ceiling of Theorem D4 is at most its largest value over the corners, each with half the sum of `n (w ⬝ᵥ d) ^ 2` over the units running and found failed added: if none of these
is above `M`, the log-likelihood is nowhere in the box above `M`, at any `b0` and place. -/
theorem spread_ceiling_box (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) {s : ι → ℝ} {g0 : Fin q → ℝ} (hbal : ∑ i, (D.n i * s i * exp (g0 ⬝ᵥ D.w i)) • D.x i = 0) {K : ℝ}
    (hK : K = -∑ i, D.n i * s i * exp (g0 ⬝ᵥ D.w i) * D.y i) (hK0 : 0 < K) {ρ : Fin q → ℝ} {M : ℝ}
    (hcorner : ∀ v : Fin q → ℝ, (∀ a, v a = -ρ a ∨ v a = ρ a) → ∃ P : ι → ℝ, (∀ i, Caps (L.add (D.known i)) (s i * exp (-(v ⬝ᵥ D.w i))) (P i)) ∧
      D.R * log (D.R / K) - D.R + ∑ i, D.n i * (P i + bent (D.known i) * (v ⬝ᵥ D.w i) ^ 2 / 2) ≤ M)
    {d : Fin q → ℝ} (hd : ∀ a, |d a| ≤ ρ a) {b0 : ℝ} (hb : 0 < b0) (c : Fin p → ℝ) : lineLik L D b0 c (g0 + d) ≤ M := by
  have hbent : ∀ k, 0 ≤ bent k := fun k => by cases k <;> simp [bent]
  let E : Set (Fin q → ℝ) := {v | ∃ P : ι → ℝ, (∀ i, Caps (L.add (D.known i)) (s i * exp (-(v ⬝ᵥ D.w i))) (P i)) ∧
      D.R * log (D.R / K) - D.R + ∑ i, D.n i * (P i + bent (D.known i) * (v ⬝ᵥ D.w i) ^ 2 / 2) ≤ M}
  have hE : Convex ℝ E := by
    rintro v ⟨P, hP, hPM⟩ v' ⟨P', hP', hPM'⟩ a b ha hb hab
    have e : ∀ i, (a • v + b • v') ⬝ᵥ D.w i = a * (v ⬝ᵥ D.w i) + b * (v' ⬝ᵥ D.w i) := fun i => by simp [add_dotProduct, smul_dotProduct]
    refine ⟨_, fun i => by rw [e]; exact conj_convex (turns L (D.known i)) (hbent _) (hP i) (hP' i) ha hb hab, ?_⟩
    simp only [e, sub_add_cancel]
    have h1 : ∑ i, D.n i * (a * (P i + bent (D.known i) * (v ⬝ᵥ D.w i) ^ 2 / 2) + b * (P' i + bent (D.known i) * (v' ⬝ᵥ D.w i) ^ 2 / 2)) =
        a * ∑ i, D.n i * (P i + bent (D.known i) * (v ⬝ᵥ D.w i) ^ 2 / 2) + b * ∑ i, D.n i * (P' i + bent (D.known i) * (v' ⬝ᵥ D.w i) ^ 2 / 2) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [h1]
    have h2 := add_le_add (mul_le_mul_of_nonneg_left hPM ha) (mul_le_mul_of_nonneg_left hPM' hb)
    have e2 : a * M + b * M = M := by rw [← add_mul, hab, one_mul]
    have e3 : D.R * log (D.R / K) - D.R = a * (D.R * log (D.R / K) - D.R) + b * (D.R * log (D.R / K) - D.R) := by rw [← add_mul, hab, one_mul]
    linarith
  have hbox : d ∈ E := by
    have h1 : (univ.pi fun a => ({-ρ a, ρ a} : Set ℝ)) ⊆ E := fun v hv => hcorner v fun a => hv a (mem_univ a)
    have h2 := convexHull_min h1 hE
    rw [convexHull_pi] at h2
    refine h2 fun a _ => ?_
    have h0 : -ρ a ≤ ρ a := by linarith [(abs_nonneg (d a)).trans (hd a)]
    show d a ∈ convexHull ℝ ({-ρ a, ρ a} : Set ℝ)
    rw [convexHull_pair, segment_eq_Icc h0]
    exact abs_le.1 (hd a)
  obtain ⟨P, hP, hPM⟩ := hbox
  refine (spread_ceiling L hD hbal hK hK0 hP hb c).trans (le_trans ?_ hPM)
  refine add_le_add le_rfl (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le)
  have := mul_nonneg (hbent (D.known i)) (sq_nonneg (d ⬝ᵥ D.w i))
  linarith

end Surpyval.SpreadCeiling

#print axioms Surpyval.SpreadCeiling.conj_convex
#print axioms Surpyval.SpreadCeiling.spread_ceiling
#print axioms Surpyval.SpreadCeiling.spread_ceiling_box
