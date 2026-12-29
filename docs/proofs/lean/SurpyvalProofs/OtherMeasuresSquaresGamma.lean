import SurpyvalProofs.OtherMeasuresSquares
import SurpyvalProofs.OtherMeasuresGammaLaw

/-!
# Least squares for the Gamma

`docs/proofs/other_measures.rst`, Theorem 17. A Gamma of the shape `a` and the rate `r` has the chance `share a (r x)` to have failed by the age `x`. Its members are such as `Spans` asks.
-/

open Real Set Filter Topology

namespace Surpyval.OtherMeasuresSquaresGamma

open Surpyval.OtherMeasuresSquares Surpyval.OtherMeasuresGammaLaw

variable {n : ℕ} {x : Fin n → ℝ}

/-- The chances of failure at the ages `x` of every Gamma. -/
def gammas (x : Fin n → ℝ) : Set (Fin n → ℝ) := {v | ∃ a r, 0 < a ∧ 0 < r ∧ v = fun i => share a (r * x i)}

lemma gammas_up (hx : StrictMono x) (h0 : ∀ i, 0 < x i) : ∀ v ∈ gammas x, StrictMono v := by
  rintro v ⟨a, r, ha, hr, rfl⟩ i j hij
  exact share_mono ha (mul_pos hr (h0 i)).le (mul_lt_mul_of_pos_left (hx hij) hr)

lemma gammas_inside (h0 : ∀ i, 0 < x i) : ∀ v ∈ gammas x, ∀ i, v i ∈ Ioo (0:ℝ) 1 := by
  rintro v ⟨a, r, ha, hr, rfl⟩ i
  exact ⟨share_pos ha (mul_pos hr (h0 i)), share_lt_one ha (mul_pos hr (h0 i)).le⟩

/-- For a small shape two chances are near each other. -/
lemma flat_shapes {s t : ℝ} (hs : 0 < s) (hst : s < t) {η : ℝ} (hη : 0 < η) : ∃ a₀ > 0, ∀ a r, 0 < a → a < a₀ → 0 < r → share a (r * t) - share a (r * s) < η := by
  have c : Tendsto (fun a : ℝ => log (t / s) * (a / Gamma (1 + a))) (𝓝 0) (𝓝 0) := by
    have g : ContinuousAt Gamma (1 + 0) := (differentiableAt_Gamma fun m => by have : (0:ℝ) ≤ m := m.cast_nonneg; linarith).continuousAt
    have g' : Tendsto (fun a : ℝ => Gamma (1 + a)) (𝓝 0) (𝓝 (Gamma (1 + 0))) := g.tendsto.comp ((continuous_const.add continuous_id).tendsto 0)
    have := ((tendsto_id (x := 𝓝 (0:ℝ))).div g' (by simp)).const_mul (log (t / s))
    simpa using this
  obtain ⟨ε, e0, he⟩ := Metric.eventually_nhds_iff.1 (c.eventually_lt_const hη)
  refine ⟨min ε 1, lt_min e0 one_pos, fun a r ha h hr => ?_⟩
  have k := share_gap ha (h.trans_le (min_le_right _ _)).le (mul_pos hr hs) (mul_le_mul_of_nonneg_left hst.le hr.le)
  rw [mul_div_mul_left _ _ hr.ne'] at k
  exact k.trans_lt (he (by rw [dist_zero_right, norm_of_nonneg ha.le]; exact h.trans_le (min_le_left _ _)))

/-- With two chances that are neither near 0 nor near 1 the shape is not large. -/
lemma shape_bound {s t δ a r : ℝ} (hs : 0 < s) (hst : s < t) (hδ : 0 < δ) (ha : 0 < a) (h1 : δ ≤ share a (r * s)) (h2 : share a (r * s) ≤ 1 - δ) (h3 : δ ≤ share a (r * t)) (h4 : share a (r * t) ≤ 1 - δ) :
    a ≤ ((t + s) / (t - s)) ^ 2 / δ := by
  have n1 := abs_le.1 (near_shape ha hδ h1 h2)
  have n2 := abs_le.1 (near_shape ha hδ h3 h4)
  set q := √(a / δ) with hq
  have q0 : 0 < q := sqrt_pos.2 (by positivity)
  have qq : q ^ 2 = a / δ := sq_sqrt (by positivity)
  have d : 0 < t - s := sub_pos.2 hst
  -- `(t - s) a ≤ (t + s) q`
  have k : (t - s) * a ≤ (t + s) * q := by nlinarith [mul_le_mul_of_nonneg_left n1.1 (hs.trans hst).le, mul_le_mul_of_nonneg_left n2.2 hs.le]
  have k2 : a ≤ (t + s) / (t - s) * q := by rw [div_mul_eq_mul_div, le_div_iff₀ d]; linarith
  have aq : a = q ^ 2 * δ := by rw [qq]; field_simp
  have m : 0 < (t + s) / (t - s) := div_pos (by linarith) d
  have l : q * δ ≤ (t + s) / (t - s) := by
    have : q * (q * δ) ≤ q * ((t + s) / (t - s)) := by rw [aq] at k2; nlinarith
    exact le_of_mul_le_mul_left this q0
  rw [le_div_iff₀ hδ, aq]
  calc q ^ 2 * δ * δ = (q * δ) ^ 2 := by ring
    _ ≤ _ := pow_le_pow_left₀ (by positivity) l 2

lemma gammas_ends (hx : StrictMono x) (h0 : ∀ i, 0 < x i) : ∀ v ∈ closure (gammas x), v ∈ gammas x ∨ (∃ c ∈ Icc (0:ℝ) 1, v = fun _ => c) ∨ ∃ j, ∃ q ∈ Icc (0:ℝ) 1, v = step j q := by
  intro v hv
  obtain ⟨u, hu, lim⟩ := mem_closure_iff_seq_limit.1 hv
  have lims := tendsto_pi_nhds.1 lim
  have in01 : ∀ i, v i ∈ Icc (0:ℝ) 1 := fun i => isClosed_Icc.mem_of_tendsto (lims i) (.of_forall fun m => Ioo_subset_Icc_self (gammas_inside h0 _ (hu m) i))
  have mono : Monotone v := fun i j hij => le_of_tendsto_of_tendsto' (lims i) (lims j) fun m => (gammas_up hx h0 (u m) (hu m)).monotone hij
  by_cases two : ∃ i j, i < j ∧ v i ∈ Ioo (0:ℝ) 1 ∧ v j ∈ Ioo (0:ℝ) 1
  swap
  · exact Or.inr (flat_or_step in01 mono two)
  by_cases flat : ∀ k l, v k = v l
  · obtain ⟨i, -⟩ := two
    exact Or.inr (Or.inl ⟨v i, in01 i, funext fun k => flat k i⟩)
  push Not at flat
  left
  obtain ⟨i, j, hij, hi, hj⟩ := two
  choose a r ha hr e using hu
  have lims' : ∀ k, Tendsto (fun m => share (a m) (r m * x k)) atTop (𝓝 (v k)) := fun k => (lims k).congr fun m => by rw [e m]
  -- the shapes are not near 0
  obtain ⟨a₀, a0, low⟩ : ∃ a₀ > 0, ∀ᶠ m in atTop, a₀ ≤ a m := by
    obtain ⟨k, l, hkl, lt⟩ : ∃ k l, k < l ∧ v k < v l := by
      obtain ⟨k, l, h⟩ := flat
      rcases lt_trichotomy k l with c | c | c
      · exact ⟨k, l, c, (mono c.le).lt_of_ne h⟩
      · exact absurd (by rw [c]) h
      · exact ⟨l, k, c, (mono c.le).lt_of_ne' h⟩
    obtain ⟨a₀, a0, h⟩ := flat_shapes (h0 k) (hx hkl) (half_pos (sub_pos.2 lt))
    refine ⟨a₀, a0, (((lims' l).sub (lims' k)).eventually_const_lt (half_lt_self (sub_pos.2 lt))).mono fun m hm => ?_⟩
    by_contra c
    exact absurd (h (a m) (r m) (ha m) (not_le.1 c) (hr m)) hm.not_gt
  -- nor large
  obtain ⟨δ, d0, d1, d2, d3, d4⟩ : ∃ δ > 0, δ < v i ∧ v i < 1 - δ ∧ δ < v j ∧ v j < 1 - δ := by
    have m0 : 0 < min (min (v i) (1 - v i)) (min (v j) (1 - v j)) := lt_min (lt_min hi.1 (sub_pos.2 hi.2)) (lt_min hj.1 (sub_pos.2 hj.2))
    refine ⟨_, half_pos m0, ?_⟩
    have a1 := (min_le_left (min (v i) (1 - v i)) (min (v j) (1 - v j)))
    have a2 := (min_le_right (min (v i) (1 - v i)) (min (v j) (1 - v j)))
    have b1 := min_le_left (v i) (1 - v i)
    have b2 := min_le_right (v i) (1 - v i)
    have b3 := min_le_left (v j) (1 - v j)
    have b4 := min_le_right (v j) (1 - v j)
    refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith
  have mid : ∀ᶠ m in atTop, δ ≤ share (a m) (r m * x i) ∧ share (a m) (r m * x i) ≤ 1 - δ ∧ δ ≤ share (a m) (r m * x j) ∧ share (a m) (r m * x j) ≤ 1 - δ := by
    filter_upwards [(lims' i).eventually_const_lt d1, (lims' i).eventually_lt_const d2, (lims' j).eventually_const_lt d3, (lims' j).eventually_lt_const d4] with m m1 m2 m3 m4 using ⟨m1.le, m2.le, m3.le, m4.le⟩
  set A := ((x j + x i) / (x j - x i)) ^ 2 / δ
  have box : ∀ᶠ m in atTop, (a m, r m * x i) ∈ Icc a₀ A ×ˢ Icc 0 (A + √(A / δ)) := by
    filter_upwards [low, mid] with m h1 ⟨m1, m2, m3, m4⟩
    have hA := shape_bound (h0 i) (hx hij) d0 (ha m) m1 m2 m3 m4
    refine ⟨⟨h1, hA⟩, (mul_pos (hr m) (h0 i)).le, ?_⟩
    have := (abs_le.1 (near_shape (ha m) d0 m1 m2)).2
    have s : √(a m / δ) ≤ √(A / δ) := sqrt_le_sqrt (div_le_div_of_nonneg_right hA d0.le)
    linarith
  -- a part of the sequence on which both have a limit
  obtain ⟨⟨a', z'⟩, hb, φ, hφ, L⟩ := (isCompact_Icc.prod isCompact_Icc).tendsto_subseq' box.frequently
  have La : Tendsto (fun m => a (φ m)) atTop (𝓝 a') := (continuous_fst.tendsto _).comp L
  have Lz : Tendsto (fun m => r (φ m) * x i) atTop (𝓝 z') := (continuous_snd.tendsto _).comp L
  have a'0 : 0 < a' := a0.trans_le hb.1.1
  have g' : ContinuousAt Gamma (1 + a') := (differentiableAt_Gamma fun m => by have : (0:ℝ) ≤ m := m.cast_nonneg; linarith).continuousAt
  have z'0 : 0 < z' := by
    refine lt_of_le_of_ne hb.2.1 fun c => ?_
    have pw : Tendsto (fun m => (r (φ m) * x i) ^ a (φ m) / Gamma (1 + a (φ m))) atTop (𝓝 (z' ^ a' / Gamma (1 + a'))) :=
      (Lz.rpow La (Or.inr a'0)).div (g'.tendsto.comp (La.const_add 1)) (Gamma_pos_of_pos (by linarith)).ne'
    have : v i ≤ z' ^ a' / Gamma (1 + a') := le_of_tendsto_of_tendsto' ((lims' i).comp hφ.tendsto_atTop) pw fun m => (share_small (ha _) (mul_pos (hr _) (h0 i))).1
    have c' : z' = 0 := c.symm
    rw [c', zero_rpow a'0.ne', zero_div] at this
    exact absurd hi.1 this.not_gt
  refine ⟨a', z' / x i, a'0, div_pos z'0 (h0 i), funext fun k => ?_⟩
  have Lk : Tendsto (fun m => r (φ m) * x k) atTop (𝓝 (z' / x i * x k)) := ((Lz.div_const (x i)).mul_const (x k)).congr fun m => by
    have := (h0 i).ne'; field_simp
  exact tendsto_nhds_unique ((lims' k).comp hφ.tendsto_atTop) (share_lim La Lk a'0 (mul_pos (div_pos z'0 (h0 i)) (h0 k)))

/-- As the shape grows, with the chance `q` at `t`, the chance at an age `s` before it goes to 0 and at one after it to 1. -/
lemma gathers {s t q ε : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s ≠ t) (hq : q ∈ Ioo (0:ℝ) 1) (hε : 0 < ε) :
    ∀ᶠ a in atTop, ∀ r, 0 < r → share a (r * t) = q → |share a (r * s) - if s < t then 0 else 1| < ε := by
  obtain ⟨δ, d0, d1, d2⟩ : ∃ δ > 0, δ ≤ q ∧ q ≤ 1 - δ := ⟨min q (1 - q), lt_min hq.1 (sub_pos.2 hq.2), min_le_left _ _, by linarith [min_le_right q (1 - q)]⟩
  set g := |t - s| / t with hg
  have g0 : 0 < g := div_pos (abs_pos.2 (sub_ne_zero.2 hst.symm)) ht
  -- how far the age `s` is from the shape
  have big : Tendsto (fun a : ℝ => g * √a - s / t * √(1 / δ)) atTop atTop := tendsto_atTop_add_const_right _ _ (tendsto_sqrt_atTop.const_mul_atTop g0)
  filter_upwards [eventually_gt_atTop 0, big.eventually_gt_atTop (√(1 / ε))] with a ha hb r hr e
  have near := abs_le.1 (near_shape (z := r * t) ha d0 (by rw [e]; exact d1) (by rw [e]; exact d2))
  have sa : √a ^ 2 = a := sq_sqrt ha.le
  have s0 : 0 < √a := sqrt_pos.2 ha
  have se : √(a / δ) = √a * √(1 / δ) := by rw [← sqrt_mul ha.le]; ring_nf
  rw [se] at near
  have eε : √(1 / ε) ^ 2 = 1 / ε := sq_sqrt (by positivity)
  have ε0 : 0 < √(1 / ε) := sqrt_pos.2 (by positivity)
  have rs : r * s = r * t * (s / t) := by field_simp
  have st : 0 < s / t := div_pos hs ht
  -- `√a` times something large
  have fin : ∀ D c : ℝ, √a * (g * √a - s / t * √(1 / δ)) ≤ D → D ^ 2 * c ≤ a → c < ε := fun D c h1 h2 => by
    have h3 : √a * √(1 / ε) < D := (mul_lt_mul_of_pos_left hb s0).trans_le h1
    have h4 : a * (1 / ε) < D ^ 2 := by
      have := pow_lt_pow_left₀ h3 (by positivity) two_ne_zero
      rwa [mul_pow, sa, eε] at this
    by_contra c1
    rw [not_lt] at c1
    have h5 : a * (1 / ε) * ε = a := by field_simp
    have := mul_lt_mul_of_pos_right h4 hε
    have := mul_le_mul_of_nonneg_left c1 (sq_nonneg D)
    linarith
  rcases lt_or_gt_of_ne hst with h | h
  · rw [ite_eq_left h, sub_zero, abs_of_pos (share_pos ha (mul_pos hr hs))]
    have ge : g = 1 - s / t := by rw [hg, abs_of_pos (sub_pos.2 h)]; field_simp
    have D : √a * (g * √a - s / t * √(1 / δ)) ≤ a - r * s := by
      rw [rs, ge]
      have := mul_le_mul_of_nonneg_right near.2 st.le
      nlinarith
    have nn : 0 ≤ a - r * s := le_trans (mul_nonneg s0.le (ε0.trans hb).le) D
    exact fin _ _ D (low_share ha (by linarith))
  · rw [ite_eq_right h.not_gt, abs_sub_comm, abs_of_pos (sub_pos.2 (share_lt_one ha (mul_pos hr hs).le))]
    have ge : g = s / t - 1 := by rw [hg, abs_of_neg (sub_neg.2 h)]; field_simp; ring
    have D : √a * (g * √a - s / t * √(1 / δ)) ≤ r * s - a := by
      rw [rs, ge]
      have := mul_le_mul_of_nonneg_right near.1 st.le
      nlinarith
    have nn : 0 ≤ r * s - a := le_trans (mul_nonneg s0.le (ε0.trans hb).le) D
    exact fin _ _ D (high_share ha (by linarith))

/-- The rate that keeps the power part of the chance at `c x ^ b`. -/
noncomputable def slowRate (c b : ℝ) : ℝ := exp (log (c * Gamma (1 + b)) / b)

/-- Leaving a flat law: for the shape `b` and that rate the chances are `c x ^ b`, but for less than any share of `b`. -/
lemma leaves_flat {c s : ℝ} (hc : c ∈ Ioo (0:ℝ) 1) (hs : 0 < s) : HasDerivWithinAt (fun b => if b = 0 then c else share b (slowRate c b * s)) (c * log s) (Ioi 0) 0 := by
  have g : ContinuousAt Gamma (1 + 0) := (differentiableAt_Gamma fun m => by have : (0:ℝ) ≤ m := m.cast_nonneg; linarith).continuousAt
  have g' : Tendsto (fun b : ℝ => Gamma (1 + b)) (𝓝[>] 0) (𝓝 1) := by
    have : Tendsto (fun b : ℝ => Gamma (1 + b)) (𝓝 0) (𝓝 (Gamma (1 + 0))) := g.tendsto.comp ((continuous_const.add continuous_id).tendsto 0)
    rw [add_zero, Gamma_one] at this; exact this.mono_left nhdsWithin_le_nhds
  -- the rate goes to 0
  have rate : Tendsto (slowRate c) (𝓝[>] 0) (𝓝 0) := by
    refine tendsto_exp_atBot.comp ?_
    have l : Tendsto (fun b : ℝ => log (c * Gamma (1 + b))) (𝓝[>] 0) (𝓝 (log (c * 1))) := (continuousAt_log (by have := hc.1; positivity)).tendsto.comp (g'.const_mul c)
    have := l.neg_mul_atTop (by rw [mul_one]; exact log_neg hc.1 hc.2) tendsto_inv_nhdsGT_zero
    exact this.congr fun b => (div_eq_mul_inv _ _).symm
  -- the power
  have pw : HasDerivWithinAt (fun b : ℝ => c * s ^ b) (c * log s) (Ioi 0) 0 := by
    have := ((hasDerivAt_id (0:ℝ)).const_rpow hs).const_mul c
    exact (this.congr_deriv (by simp)).hasDerivWithinAt
  have eq : ∀ b : ℝ, 0 < b → (slowRate c b * s) ^ b / Gamma (1 + b) = c * s ^ b := fun b hb => by
    have G := Gamma_pos_of_pos (by linarith : 0 < 1 + b)
    rw [slowRate, mul_rpow (exp_pos _).le hs.le, ← exp_mul, div_mul_cancel₀ _ hb.ne', exp_log (mul_pos hc.1 G)]; field_simp
  rw [hasDerivWithinAt_iff_tendsto_slope' (by simp)] at pw ⊢
  -- what is left over
  have rest : Tendsto (fun b : ℝ => slope (fun b : ℝ => c * s ^ b) 0 b - c * s ^ b * (slowRate c b * s)) (𝓝[>] 0) (𝓝 (c * log s)) := by
    have p : Tendsto (fun b : ℝ => c * s ^ b) (𝓝[>] 0) (𝓝 (c * s ^ (0:ℝ))) := (((continuousAt_const_rpow hs.ne').tendsto).const_mul c).mono_left nhdsWithin_le_nhds
    have := pw.sub (p.mul (rate.mul_const s))
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' rest pw ?_ ?_ <;> filter_upwards [self_mem_nhdsWithin] with b (hb : 0 < b)
  · have k := (share_small hb (mul_pos (exp_pos _) hs : 0 < slowRate c b * s)).2
    rw [eq b hb] at k
    simp only [slope_def_field, sub_zero, ite_true, rpow_zero, mul_one]
    rw [ite_eq_right hb.ne', sub_le_iff_le_add, div_add' _ _ _ hb.ne']
    refine div_le_div_of_nonneg_right ?_ hb.le
    nlinarith
  · have k := (share_small hb (mul_pos (exp_pos _) hs : 0 < slowRate c b * s)).1
    rw [eq b hb] at k
    simp only [slope_def_field, sub_zero, ite_true, rpow_zero, mul_one]
    rw [ite_eq_right hb.ne']
    exact div_le_div_of_nonneg_right (by linarith) hb.le

/-- The Gammas are such a family of laws. -/
theorem gammas_span (hx : StrictMono x) (h0 : ∀ i, 0 < x i) : Spans (gammas x) where
  up := gammas_up hx h0
  inside := gammas_inside h0
  ends := gammas_ends hx h0
  near_step j q hq ε hε := by
    have ev : ∀ᶠ a in atTop, ∀ i, i ≠ j → ∀ r, 0 < r → share a (r * x j) = q → |share a (r * x i) - if x i < x j then 0 else 1| < ε := eventually_all.2 fun i => by
      by_cases h : i = j
      · exact .of_forall fun a c => absurd h c
      · exact (gathers (h0 i) (h0 j) (hx.injective.ne h) hq hε).mono fun a k _ => k
    obtain ⟨a, h, a0⟩ := (ev.and (eventually_gt_atTop 0)).exists
    obtain ⟨z, z0, hz⟩ := share_reach a0 hq
    have e : z / x j * x j = z := div_mul_cancel₀ _ (h0 j).ne'
    refine ⟨_, ⟨a, z / x j, a0, div_pos z0 (h0 j), rfl⟩, by rw [e, hz], fun i hi => ?_⟩
    have k := h i hi (z / x j) (div_pos z0 (h0 j)) (by rw [e, hz])
    rcases lt_or_gt_of_ne hi with c | c
    · rw [step_before c]; rwa [ite_eq_left (hx c)] at k
    · rw [step_after c]; rwa [ite_eq_right (hx c).not_gt] at k
  near_flat c hc := by
    refine ⟨fun b i => if b = 0 then c else share b (slowRate c b * x i), fun i => c * log (x i), fun i j h => mul_lt_mul_of_pos_left (log_lt_log (h0 i) (hx h)) hc.1, ?_, by simp, fun i => leaves_flat hc (h0 i)⟩
    filter_upwards [self_mem_nhdsWithin] with b (hb : 0 < b)
    exact ⟨b, slowRate c b, hb, exp_pos _, funext fun i => ite_eq_right hb.ne'⟩

/-! ## Theorem 17 -/

variable {w p : Fin n → ℝ}

/-- A best answer: a Gamma whose sum of squares no Gamma is below. -/
def BestGamma (x w p : Fin n → ℝ) : Prop :=
  ∃ a r, 0 < a ∧ 0 < r ∧ ∀ a' r', 0 < a' → 0 < r' → ∑ i, w i * (share a (r * x i) - p i) ^ 2 ≤ ∑ i, w i * (share a' (r' * x i) - p i) ^ 2

lemma bestGamma_iff : BestGamma x w p ↔ HasBest (gammas x) w p := by
  constructor
  · rintro ⟨a, r, ha, hr, h⟩
    refine ⟨_, ⟨a, r, ha, hr, rfl⟩, ?_⟩
    rintro v ⟨a', r', ha', hr', rfl⟩
    exact h a' r' ha' hr'
  · rintro ⟨v, ⟨a, r, ha, hr, rfl⟩, h⟩
    exact ⟨a, r, ha, hr, fun a' r' ha' hr' => h _ ⟨a', r', ha', hr', rfl⟩⟩

/-- **Theorem 17** of other_measures.rst, case 1: for a Gamma too there is no best answer if all the plotted chances are the same. -/
theorem gamma_all_same (hx : StrictMono x) (h0 : ∀ i, 0 < x i) (hP : Plotted w p) {i j : Fin n} (hij : i < j) (same : ∀ k, p k = p i) : ¬BestGamma x w p := by
  rw [bestGamma_iff]; exact squares_all_same (gammas_span hx h0) hP hij same

/-- **Theorem 17** of other_measures.rst, case 2: there is one if they are not all the same and the first is above 0. -/
theorem gamma_first_above (hx : StrictMono x) (h0 : ∀ i, 0 < x i) (hP : Plotted w p) {i j : Fin n} (hij : p i ≠ p j) {f : Fin n} (first : ∀ k, f ≤ k) (pf : 0 < p f) : BestGamma x w p := by
  rw [bestGamma_iff]; exact squares_first_above (gammas_span hx h0) hP hij fun k => pf.trans_le (hP.rises (first k))

/-- **Theorem 17** of other_measures.rst, case 3: there is none if at most the last is above 0. -/
theorem gamma_last_only (hx : StrictMono x) (h0 : ∀ i, 0 < x i) (hP : Plotted w p) {i l : Fin n} (hil : i < l) (last : ∀ k, k ≤ l) (zero : ∀ k < l, p k = 0) : ¬BestGamma x w p := by
  rw [bestGamma_iff]; exact squares_last_only (gammas_span hx h0) hP hil last zero

/-- **Theorem 17** of other_measures.rst, case 4: with chances of 0 before the age `j` and not at it, and ages before it and after it, there is one if and only if some Gamma has a sum of squares of at most `S_j`. -/
theorem gamma_after_zeros (hx : StrictMono x) (h0 : ∀ i, 0 < x i) (hP : Plotted w p) {i j k : Fin n} (hij : i < j) (hjk : j < k) (zero : ∀ k < j, p k = 0) (pj : 0 < p j) :
    BestGamma x w p ↔ ∃ a r, 0 < a ∧ 0 < r ∧ ∑ i, w i * (share a (r * x i) - p i) ^ 2 ≤ stepSquares w p j := by
  rw [bestGamma_iff, squares_after_zeros (gammas_span hx h0) hP hij hjk zero pj]
  constructor
  · rintro ⟨v, ⟨a, r, ha, hr, rfl⟩, h⟩; exact ⟨a, r, ha, hr, h⟩
  · rintro ⟨a, r, ha, hr, h⟩; exact ⟨_, ⟨a, r, ha, hr, rfl⟩, h⟩

end Surpyval.OtherMeasuresSquaresGamma

#print axioms Surpyval.OtherMeasuresSquaresGamma.gamma_all_same
#print axioms Surpyval.OtherMeasuresSquaresGamma.gamma_first_above
#print axioms Surpyval.OtherMeasuresSquaresGamma.gamma_last_only
#print axioms Surpyval.OtherMeasuresSquaresGamma.gamma_after_zeros
