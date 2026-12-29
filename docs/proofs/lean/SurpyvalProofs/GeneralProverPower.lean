import SurpyvalProofs.GeneralProverFunctions

/-!
# A power, with both the base and the exponent hanging on the parameters

`docs/proofs/general_prover.rst`, Lemma 3 for `t ^ p`: `power_known`. The base is 0 or more on the range (below 0 the code says nothing: `known₂_nothing`), and where it reaches 0 the exponent is above 0 (else the power can jump, and the code says nothing). Nor does it say anything where one of the two ranges has not two ends.

At a base of 0 with an exponent of at least 1 the power has a derivative on both sides, with the convention of the page that `t ^ p = - |t| ^ p` for `t < 0` (`powR`): `powR_at_zero`. With an exponent of at least 2 the slope has one, from the side of the bases above 0 (`slope_at_zero_base`).
-/

open Set Filter Topology Real

namespace Surpyval.GeneralProver

/-- The power, with the page's convention below 0. -/
noncomputable def powR (t p : ℝ) : ℝ := if p = 0 then 1 else if 0 ≤ t then t ^ p else -(|t| ^ p)

lemma powR_nonneg {t : ℝ} (ht : 0 ≤ t) (p : ℝ) : powR t p = t ^ p := by
  unfold powR; split_ifs with h
  · rw [h, rpow_zero]
  · rfl

/-- For an exponent above 0 it is `t |t| ^ (p - 1)`. -/
lemma powR_split (t : ℝ) {p : ℝ} (hp : 0 < p) : powR t p = t * |t| ^ (p - 1) := by
  unfold powR
  rw [ite_eq_right hp.ne']
  rcases eq_or_ne t 0 with rfl | t0
  · simp [zero_rpow hp.ne']
  have a := abs_pos.mpr t0
  have e : |t| ^ p = |t| * |t| ^ (p - 1) := by rw [rpow_sub_one a.ne']; field_simp
  split_ifs with h
  · rw [abs_of_nonneg h] at e ⊢; exact e
  · rw [e, abs_of_neg (not_le.mp h)]; ring

/-! ## Numbers next to 0 -/

/-- `|t| ^ δ log |t|` goes to 0 with `t`. -/
lemma small_log {δ : ℝ} (hδ : 0 < δ) : Tendsto (fun t : ℝ => |t| ^ δ * log |t|) (𝓝 0) (𝓝 0) := by
  have c : Continuous fun t : ℝ => |t| ^ δ := continuous_abs.rpow_const fun _ => Or.inr hδ.le
  have k := ((continuous_mul_log.comp c).tendsto 0).const_mul δ⁻¹
  simp only [Function.comp, abs_zero, zero_rpow hδ.ne', zero_mul, mul_zero] at k
  refine k.congr fun t => ?_
  rcases eq_or_ne t 0 with rfl | h
  · simp [zero_rpow hδ.ne']
  · rw [log_rpow (abs_pos.mpr h)]; field_simp

lemma exp_near (x : ℝ) : |exp x - 1| ≤ |x| * exp |x| := by
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h, abs_of_nonneg (by linarith [one_le_exp h])]
    have := add_one_le_exp (-x)
    have e : exp x * exp (-x) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos x]
  · rw [abs_of_nonpos h, abs_of_nonpos (by linarith [exp_le_one_iff.mpr h])]
    have a := add_one_le_exp x
    have b := one_le_exp (show 0 ≤ -x by linarith)
    nlinarith

/-- What is left of a power with an exponent next to 1 beside `t` itself, over the way of the exponent. -/
noncomputable def offOne (z : ℝ × ℝ) : ℝ := if z.2 = 0 then 0 else z.1 * (|z.1| ^ z.2 - 1) / z.2

lemma offOne_is (z : ℝ × ℝ) : z.1 * |z.1| ^ z.2 = z.1 + z.2 * offOne z := by
  unfold offOne; split_ifs with h
  · rw [h]; simp
  · field_simp; ring

lemma offOne_small : Tendsto offOne (𝓝 (0, 0)) (𝓝 0) := by
  have k := (small_log (δ := 1 / 2) (by norm_num)).norm.comp (continuous_fst.tendsto ((0:ℝ), (0:ℝ)))
  simp only [norm_zero] at k
  refine squeeze_zero_norm' ?_ k
  have n1 : ∀ᶠ z : ℝ × ℝ in 𝓝 (0, 0), |z.1| < 1 := (continuous_abs.comp continuous_fst).continuousAt.eventually (gt_mem_nhds (by simp))
  have n2 : ∀ᶠ z : ℝ × ℝ in 𝓝 (0, 0), |z.2| < 1 / 2 := (continuous_abs.comp continuous_snd).continuousAt.eventually (gt_mem_nhds (by simp))
  filter_upwards [n1, n2] with z h1 h2
  simp only [Function.comp, norm_eq_abs]
  unfold offOne
  split_ifs with h
  · rw [abs_zero]; exact abs_nonneg _
  rcases eq_or_ne z.1 0 with h0 | h0
  · simp [h0]
  have a := abs_pos.mpr h0
  have l : log |z.1| ≤ 0 := log_nonpos a.le h1.le
  have e : |z.1| ^ z.2 = exp (log |z.1| * z.2) := rpow_def_of_pos a _
  have b := exp_near (log |z.1| * z.2)
  rw [abs_div, abs_mul, e]
  have hz := abs_pos.mpr h
  rw [div_le_iff₀ hz]
  -- `|t| |log t| |ε| e ^ (|log t| |ε|)`, and that power is at most `|t| ^ (- 1/2)`
  have c : exp |log |z.1| * z.2| ≤ |z.1| ^ (-(1 / 2) : ℝ) := by
    rw [rpow_def_of_pos a]; refine exp_le_exp.mpr ?_
    rw [abs_mul, abs_of_nonpos l]; nlinarith
  have d : |z.1| * |z.1| ^ (-(1 / 2) : ℝ) = |z.1| ^ (1 / 2 : ℝ) := by
    nth_rewrite 1 [← rpow_one |z.1|]; rw [← rpow_add a]; norm_num
  have p : 0 ≤ |z.1| ^ (1 / 2 : ℝ) := by positivity
  calc |z.1| * |exp (log |z.1| * z.2) - 1| ≤ |z.1| * (|log |z.1| * z.2| * |z.1| ^ (-(1 / 2) : ℝ)) := by gcongr; exact b.trans (by gcongr)
    _ = (|z.1| * |z.1| ^ (-(1 / 2) : ℝ)) * abs (log |z.1|) * |z.2| := by rw [abs_mul]; ring
    _ = _ := by rw [d, abs_mul, abs_of_nonneg p]

/-- A function that is `a t` and small beside the way. -/
lemma deriv_small {F g k : ℝ × ℝ → ℝ} {S : Set (ℝ × ℝ)} {p₀ a : ℝ} (h : ∀ᶠ z in 𝓝[S] ((0:ℝ), p₀), F z = a * z.1 + (z.1 * g z + (z.2 - p₀) * k z)) (h0 : F (0, p₀) = 0) (hg : Tendsto g (𝓝[S] (0, p₀)) (𝓝 0)) (hk : Tendsto k (𝓝[S] (0, p₀)) (𝓝 0)) :
    HasFDerivWithinAt F (a • ContinuousLinearMap.fst ℝ ℝ ℝ + (0:ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) S (0, p₀) := by
  rw [hasFDerivWithinAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro c hc
  have c2 : (0:ℝ) < c / 2 := half_pos hc
  filter_upwards [h, hg.norm.eventually (gt_mem_nhds (show ‖(0:ℝ)‖ < c / 2 by simpa using hc)), hk.norm.eventually (gt_mem_nhds (show ‖(0:ℝ)‖ < c / 2 by simpa using hc))] with z e e1 e2
  have L : (a • ContinuousLinearMap.fst ℝ ℝ ℝ + (0:ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) (z - (0, p₀)) = a * (z.1 - 0) + 0 * (z.2 - p₀) := rfl
  rw [L, h0, e]
  have n1 : ‖z.1‖ ≤ ‖z - (0, p₀)‖ := by have := norm_fst_le (z - ((0:ℝ), p₀)); simpa using this
  have n2 : ‖z.2 - p₀‖ ≤ ‖z - (0, p₀)‖ := norm_snd_le (z - ((0:ℝ), p₀))
  have r : a * z.1 + (z.1 * g z + (z.2 - p₀) * k z) - 0 - (a * (z.1 - 0) + 0 * (z.2 - p₀)) = z.1 * g z + (z.2 - p₀) * k z := by ring
  rw [r]
  calc ‖z.1 * g z + (z.2 - p₀) * k z‖ ≤ ‖z.1‖ * ‖g z‖ + ‖z.2 - p₀‖ * ‖k z‖ := (norm_add_le _ _).trans (by rw [norm_mul, norm_mul])
    _ ≤ ‖z - (0, p₀)‖ * (c / 2) + ‖z - (0, p₀)‖ * (c / 2) := by gcongr
    _ = c * ‖z - (0, p₀)‖ := by ring

/-! ## The derivatives -/

/-- `p t ^ (p - 1)` -/
noncomputable def pow1 (z : ℝ × ℝ) : ℝ := z.2 * z.1 ^ (z.2 - 1)
/-- `t ^ p log t` -/
noncomputable def pow2 (z : ℝ × ℝ) : ℝ := z.1 ^ z.2 * log z.1

/-- A power of `|t|` goes to 0 where the exponent tends to a number above 0. -/
lemma power_small {q : ℝ} (hq : 0 < q) : Tendsto (fun z : ℝ × ℝ => |z.1| ^ z.2) (𝓝 (0, q)) (𝓝 0) := by
  have c : ContinuousAt (fun z : ℝ × ℝ => |z.1| ^ z.2) (0, q) := ContinuousAt.rpow (by fun_prop) (by fun_prop) (Or.inr hq)
  simpa [ContinuousAt, zero_rpow hq.ne'] using c

lemma to_shift (p₀ c : ℝ) : Tendsto (fun z : ℝ × ℝ => (z.1, z.2 - c)) (𝓝 (0, p₀)) (𝓝 (0, p₀ - c)) := by
  have : Continuous fun z : ℝ × ℝ => (z.1, z.2 - c) := by fun_prop
  exact this.tendsto _

/-- **The power has a derivative where its base is 0**, on both sides, if the exponent is at least 1. -/
theorem powR_at_zero {p₀ : ℝ} (hp : 1 ≤ p₀) : HasFDerivAt (fun z : ℝ × ℝ => powR z.1 z.2) (pow1 (0, p₀) • ContinuousLinearMap.fst ℝ ℝ ℝ + pow2 (0, p₀) • ContinuousLinearMap.snd ℝ ℝ ℝ) (0, p₀) := by
  have pos : ∀ᶠ z : ℝ × ℝ in 𝓝 (0, p₀), 0 < z.2 := continuous_snd.continuousAt.eventually (lt_mem_nhds (show (0:ℝ) < p₀ by linarith))
  have p2 : pow2 (0, p₀) = 0 := by simp [pow2]
  have h0 : powR 0 p₀ = 0 := by rw [powR_split 0 (by linarith)]; ring
  rw [p2, ← hasFDerivWithinAt_univ]
  rcases hp.eq_or_lt with rfl | hp
  · refine deriv_small (g := fun _ => 0) (k := fun z => offOne (z.1, z.2 - 1)) ?_ h0 tendsto_const_nhds ?_
    · rw [nhdsWithin_univ]
      filter_upwards [pos] with z hz
      have := offOne_is (z.1, z.2 - 1)
      simp only at this
      rw [powR_split _ hz, this]; simp [pow1]
    · rw [nhdsWithin_univ]
      have := to_shift 1 1
      rw [sub_self] at this
      exact offOne_small.comp this
  · have p1 : pow1 (0, p₀) = 0 := by simp only [pow1]; rw [zero_rpow (by linarith), mul_zero]
    rw [p1]
    refine deriv_small (g := fun z => |z.1| ^ (z.2 - 1)) (k := fun _ => 0) ?_ h0 ?_ tendsto_const_nhds
    · rw [nhdsWithin_univ]
      filter_upwards [pos] with z hz
      rw [powR_split _ hz]; ring
    · rw [nhdsWithin_univ]
      have := (power_small (q := p₀ - 1) (by linarith)).comp (to_shift p₀ 1)
      simp only [Function.comp_def] at this; exact this

/-- Where the base is above 0. -/
theorem powR_above {z : ℝ × ℝ} (hz : 0 < z.1) : HasFDerivAt (fun z : ℝ × ℝ => powR z.1 z.2) (pow1 z • ContinuousLinearMap.fst ℝ ℝ ℝ + pow2 z • ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  refine (hasStrictFDerivAt_rpow_of_pos z hz).hasFDerivAt.congr_of_eventuallyEq ?_
  filter_upwards [continuous_fst.continuousAt.eventually (lt_mem_nhds hz)] with y hy using powR_nonneg hy.le _

/-- The second derivatives: `p (p - 1) t ^ (p - 2)`, `t ^ (p - 1) + p t ^ (p - 1) log t` and `t ^ p log t ^ 2`. -/
noncomputable def pow11 (z : ℝ × ℝ) : ℝ := z.2 * ((z.2 - 1) * z.1 ^ (z.2 - 2))
noncomputable def pow12 (z : ℝ × ℝ) : ℝ := z.1 ^ (z.2 - 1) + z.2 * (z.1 ^ (z.2 - 1) * log z.1)
noncomputable def pow22 (z : ℝ × ℝ) : ℝ := z.1 ^ z.2 * log z.1 * log z.1

lemma pow1_above {z : ℝ × ℝ} (hz : 0 < z.1) : HasFDerivAt pow1 (pow11 z • ContinuousLinearMap.fst ℝ ℝ ℝ + pow12 z • ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  have s : HasFDerivAt (fun y : ℝ × ℝ => (y.1, y.2 - 1)) (ContinuousLinearMap.fst ℝ ℝ ℝ |>.prod (ContinuousLinearMap.snd ℝ ℝ ℝ)) z := hasFDerivAt_fst.prodMk (hasFDerivAt_snd.sub_const 1)
  have r := (hasStrictFDerivAt_rpow_of_pos (z.1, z.2 - 1) hz).hasFDerivAt.comp z s
  have k := (hasFDerivAt_snd (𝕜 := ℝ) (p := z)).mul r
  refine k.congr_fderiv (ContinuousLinearMap.ext fun v => ?_)
  change z.2 * ((z.2 - 1) * z.1 ^ (z.2 - 1 - 1) * v.1 + z.1 ^ (z.2 - 1) * log z.1 * v.2) + z.1 ^ (z.2 - 1) * v.2 = pow11 z * v.1 + pow12 z * v.2
  have e : z.2 - 1 - 1 = z.2 - 2 := by ring
  rw [e]; unfold pow11 pow12; ring

lemma pow2_above {z : ℝ × ℝ} (hz : 0 < z.1) : HasFDerivAt pow2 (pow12 z • ContinuousLinearMap.fst ℝ ℝ ℝ + pow22 z • ContinuousLinearMap.snd ℝ ℝ ℝ) z := by
  have r := (hasStrictFDerivAt_rpow_of_pos z hz).hasFDerivAt
  have l : HasFDerivAt (fun y : ℝ × ℝ => log y.1) (z.1⁻¹ • ContinuousLinearMap.fst ℝ ℝ ℝ) z := (hasFDerivAt_fst (𝕜 := ℝ) (p := z)).log hz.ne'
  refine (r.mul l).congr_fderiv ?_
  have e : z.1 ^ z.2 * z.1⁻¹ = z.1 ^ (z.2 - 1) := by rw [rpow_sub_one hz.ne']; ring
  refine ContinuousLinearMap.ext fun v => ?_
  change z.1 ^ z.2 * (z.1⁻¹ * v.1) + log z.1 * (z.2 * z.1 ^ (z.2 - 1) * v.1 + z.1 ^ z.2 * log z.1 * v.2) = pow12 z * v.1 + pow22 z * v.2
  unfold pow12 pow22; rw [← e]; ring

/-- **The slopes have slopes where the base is 0**, from the side of the bases above 0, if the exponent is at least 2. -/
theorem slope_at_zero_base {S : Set (ℝ × ℝ)} (hS : ∀ z ∈ S, 0 ≤ z.1) {p₀ : ℝ} (hp : 2 ≤ p₀) : HasFDerivWithinAt pow1 (pow11 (0, p₀) • ContinuousLinearMap.fst ℝ ℝ ℝ + pow12 (0, p₀) • ContinuousLinearMap.snd ℝ ℝ ℝ) S (0, p₀) ∧
    HasFDerivWithinAt pow2 (pow12 (0, p₀) • ContinuousLinearMap.fst ℝ ℝ ℝ + pow22 (0, p₀) • ContinuousLinearMap.snd ℝ ℝ ℝ) S (0, p₀) := by
  have big : ∀ᶠ z : ℝ × ℝ in 𝓝[S] (0, p₀), 1 < z.2 := (continuous_snd.continuousAt.eventually (lt_mem_nhds (show (1:ℝ) < p₀ by linarith))).filter_mono nhdsWithin_le_nhds
  have inS : ∀ᶠ z : ℝ × ℝ in 𝓝[S] (0, p₀), 0 ≤ z.1 := eventually_mem_nhdsWithin.mono hS
  have p12 : pow12 (0, p₀) = 0 := by simp only [pow12, log_zero, mul_zero, add_zero]; exact zero_rpow (by linarith)
  have p22 : pow22 (0, p₀) = 0 := by simp [pow22]
  have z1 : pow1 (0, p₀) = 0 := by simp only [pow1]; rw [zero_rpow (by linarith), mul_zero]
  have z2 : pow2 (0, p₀) = 0 := by simp [pow2]
  -- one power of the base taken out
  have out : ∀ {t p : ℝ}, 0 ≤ t → 1 < p → t ^ (p - 1) = t * |t| ^ (p - 2) := fun {t p} ht hp => by
    rcases ht.eq_or_lt with rfl | ht
    · rw [zero_rpow (by linarith), zero_mul]
    · have : p - 1 = 1 + (p - 2) := by ring
      rw [this, rpow_add ht, rpow_one, abs_of_pos ht]
  rw [p12, p22]
  constructor
  · rcases hp.eq_or_lt with rfl | hp
    · have p11 : pow11 (0, 2) = 2 := by simp [pow11]; norm_num
      rw [p11]
      have s0 := to_shift 2 2
      rw [sub_self] at s0
      refine deriv_small (g := fun _ => 0) (k := fun z => (z.1 + (z.2 - 2) * offOne (z.1, z.2 - 2)) + 2 * offOne (z.1, z.2 - 2)) ?_ z1 tendsto_const_nhds ?_
      · filter_upwards [big, inS] with z h1 h2
        have := offOne_is (z.1, z.2 - 2)
        simp only at this
        simp only [pow1]; rw [out h2 h1, this]; ring
      · have o := (offOne_small.comp s0)
        have a : Tendsto (fun z : ℝ × ℝ => z.1) (𝓝 (0, 2)) (𝓝 0) := continuous_fst.tendsto _
        have b : Tendsto (fun z : ℝ × ℝ => z.2 - 2) (𝓝 (0, 2)) (𝓝 0) := by
          have c : Continuous fun z : ℝ × ℝ => z.2 - 2 := by fun_prop
          have := c.tendsto ((0:ℝ), (2:ℝ))
          simp only [sub_self] at this; exact this
        have := (a.add (b.mul o)).add (o.const_mul 2)
        simp only [mul_zero, add_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
    · have p11 : pow11 (0, p₀) = 0 := by simp only [pow11]; rw [zero_rpow (by linarith)]; ring
      rw [p11]
      refine deriv_small (g := fun z => z.2 * |z.1| ^ (z.2 - 2)) (k := fun _ => 0) ?_ z1 ?_ tendsto_const_nhds
      · filter_upwards [big, inS] with z h1 h2
        simp only [pow1]; rw [out h2 h1]; ring
      · have a := (power_small (q := p₀ - 2) (by linarith)).comp (to_shift p₀ 2)
        have b : Tendsto (fun z : ℝ × ℝ => z.2) (𝓝 (0, p₀)) (𝓝 p₀) := continuous_snd.tendsto _
        have := b.mul a
        rw [mul_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
  · refine deriv_small (g := fun z => |z.1| ^ (z.2 - 1) * log |z.1|) (k := fun _ => 0) ?_ z2 ?_ tendsto_const_nhds
    · filter_upwards [big, inS] with z h1 h2
      simp only [pow2]
      rcases h2.eq_or_lt with h | h
      · rw [← h]; simp
      · have : z.2 = 1 + (z.2 - 1) := by ring
        rw [this, rpow_add h, rpow_one, abs_of_pos h]; ring_nf
    · refine Tendsto.mono_left ?_ nhdsWithin_le_nhds
      have k := (small_log (δ := 1 / 2) (by norm_num)).norm.comp (continuous_fst.tendsto ((0:ℝ), p₀))
      simp only [norm_zero] at k
      refine squeeze_zero_norm' ?_ k
      have n1 : ∀ᶠ z : ℝ × ℝ in 𝓝 (0, p₀), |z.1| < 1 := (continuous_abs.comp continuous_fst).continuousAt.eventually (gt_mem_nhds (by simp))
      have n2 : ∀ᶠ z : ℝ × ℝ in 𝓝 (0, p₀), 3 / 2 < z.2 := continuous_snd.continuousAt.eventually (lt_mem_nhds (show (3 / 2 : ℝ) < p₀ by linarith))
      filter_upwards [n1, n2] with z h1 h2
      simp only [Function.comp, norm_mul]
      refine mul_le_mul_of_nonneg_right ?_ (norm_nonneg _)
      rw [norm_of_nonneg (by positivity), norm_of_nonneg (by positivity)]
      rcases eq_or_ne z.1 0 with h | h
      · rw [h, abs_zero, zero_rpow (by linarith), zero_rpow (by norm_num)]
      · exact rpow_le_rpow_of_exponent_ge (abs_pos.mpr h) h1.le (by linarith)

/-! ## It is known -/

lemma pair_apply' (a b u v : ℝ) : (a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ) (u, v) = a * u + b * v := rfl

/-- `t ^ p` as `e ^ (p log t)`, 0 times infinity being 0, with the page's convention below 0. -/
noncomputable def powX (a p : EReal) : EReal := if p = 0 then 1 else if 0 ≤ a then expX (p * logX a) else -expX (p * logX (-a))

/-- On numbers it is `powR`, but at 0 with an exponent below 0, where it is infinity. -/
lemma powX_real {t p : ℝ} (h : t ≠ 0 ∨ 0 < p) : powX t p = (powR t p : ℝ) := by
  have pos : ∀ {s : ℝ}, 0 < s → expX ((p : EReal) * logX s) = ((s ^ p : ℝ) : EReal) := fun {s} hs => by
    rw [logX_real hs, ← EReal.coe_mul, expX_real, rpow_def_of_pos hs, mul_comm]
  unfold powX powR
  by_cases p0 : p = 0
  · subst p0; simp
  rw [ite_eq_right (by exact_mod_cast p0), ite_eq_right p0]
  rcases lt_trichotomy t 0 with k | k | k
  · rw [ite_eq_right (by simpa using k), ite_eq_right (not_le.mpr k), ← EReal.coe_neg, pos (neg_pos.mpr k), abs_of_neg k, EReal.coe_neg]
  · subst k
    have hp : 0 < p := h.resolve_left fun n => n rfl
    rw [ite_eq_left (by simp), ite_eq_left le_rfl, zero_rpow p0, logX_below (by simp), EReal.coe_mul_bot_of_pos hp, expX_bot]; simp
  · rw [ite_eq_left (by exact_mod_cast k.le), ite_eq_left k.le, pos k]

lemma powX_near {t p : ℝ} (h : 0 < t ∨ t = 0 ∧ 0 < p) : ∀ᶠ y : ℝ × ℝ in 𝓝 (t, p), powX y.1 y.2 = (powR y.1 y.2 : ℝ) := by
  rcases h with h | ⟨-, h⟩
  · filter_upwards [continuous_fst.continuousAt.eventually (lt_mem_nhds h)] with y hy using powX_real (Or.inl (ne_of_gt hy))
  · filter_upwards [continuous_snd.continuousAt.eventually (lt_mem_nhds h)] with y hy using powX_real (Or.inr hy)

lemma powX_on {t p : ℝ} (h : 0 < t ∨ t = 0 ∧ 0 < p) : powX t p = (powR t p : ℝ) := (powX_near h).self_of_nhds

variable {V U P Q A B C : Span} {turn : Prop}

/-- **`t ^ p` is known**: on ranges `V` of the base and `U` of the exponent with two ends, the base not below 0, and the exponent above 0 where the base reaches 0. The ranges `P`, `Q` hold the slopes `p t ^ (p - 1)` and `t ^ p log t`, and `A`, `B`, `C` the second derivatives, wherever they exist; where they run off, at a base of 0 with an exponent below
1 (`P`), below 2 and not 1 (`A`) or at most 1 (`B`), the ranges have not two ends. -/
theorem power_known (Vb : V.Bounded) (Ub : U.Bounded) (V0 : 0 ≤ V.lo) (jump : V.lo ≤ 0 → 0 < U.lo) (hP : ∀ t p : ℝ, V.has t → U.has p → 0 < t ∨ 1 ≤ p → P.has (pow1 (t, p) : ℝ)) (hQ : ∀ t p : ℝ, V.has t → U.has p → Q.has (pow2 (t, p) : ℝ))
    (hA : ∀ t p : ℝ, V.has t → U.has p → 0 < t ∨ p = 1 ∨ 2 ≤ p → A.has (pow11 (t, p) : ℝ)) (hB : ∀ t p : ℝ, V.has t → U.has p → 0 < t ∨ 1 < p → B.has (pow12 (t, p) : ℝ)) (hC : ∀ t p : ℝ, V.has t → U.has p → C.has (pow22 (t, p) : ℝ))
    (offP : V.lo ≤ 0 → ∀ p : ℝ, U.has p → p < 1 → ¬P.Bounded) (offA : V.lo ≤ 0 → ∀ p : ℝ, U.has p → p < 2 → p ≠ 1 → ¬A.Bounded) (offB : V.lo ≤ 0 → ∀ p : ℝ, U.has p → p ≤ 1 → ¬B.Bounded) (lP : Live P) (lQ : Live Q) (lA : Live A) (lB : Live B) (lC : Live C) (ht : turn → 0 < V.lo) :
    Known₂ turn powX V U P Q A B C := by
  have finV : ∀ c, V.has c → c ≠ ⊤ ∧ c ≠ ⊥ := fun c hc => ⟨(hc.2.trans_lt Vb.2).ne, (Vb.1.trans_le hc.1).ne'⟩
  have finU : ∀ c, U.has c → c ≠ ⊤ ∧ c ≠ ⊥ := fun c hc => ⟨(hc.2.trans_lt Ub.2).ne, (Ub.1.trans_le hc.1).ne'⟩
  have t0 : ∀ t : ℝ, V.has t → 0 ≤ t := fun t h => by exact_mod_cast V0.trans h.1
  have reach : ∀ t : ℝ, V.has t → ¬0 < t → t = 0 ∧ V.lo ≤ 0 := fun t h k => by
    have e : t = 0 := le_antisymm (not_lt.mp k) (t0 t h)
    exact ⟨e, by have := h.1; rw [e] at this; exact this⟩
  have up : ∀ t p : ℝ, V.has t → U.has p → 0 < t ∨ (t = 0 ∧ 0 < p) := fun t p h1 h2 => by
    by_cases k : 0 < t
    · exact Or.inl k
    · obtain ⟨e, l⟩ := reach t h1 k
      exact Or.inr ⟨e, by exact_mod_cast (jump l).trans_le h2.1⟩
  -- the derivatives of both together
  have joint : P.Bounded → ∀ z : ℝ × ℝ, V.has z.1 → U.has z.2 → HasFDerivAt (fun z : ℝ × ℝ => powR z.1 z.2) (pow1 z • ContinuousLinearMap.fst ℝ ℝ ℝ + pow2 z • ContinuousLinearMap.snd ℝ ℝ ℝ) z ∧ P.has (pow1 z : ℝ) ∧ Q.has (pow2 z : ℝ) := fun bP z h1 h2 => by
    obtain ⟨t, p⟩ := z
    by_cases k : 0 < t
    · exact ⟨powR_above k, hP t p h1 h2 (Or.inl k), hQ t p h1 h2⟩
    · obtain ⟨rfl, l⟩ := reach t h1 k
      have p1 : 1 ≤ p := not_lt.mp fun c => offP l p h2 c bP
      exact ⟨powR_at_zero p1, hP 0 p h1 h2 (Or.inr p1), hQ 0 p h1 h2⟩
  refine ⟨fun c hc => ?_, fun a ha => ?_, lB, fun _ _ => ⟨Vb, Ub⟩, fun bP _ => ⟨fun z => powR z.1 z.2, pow1, pow2, fun z h1 h2 => ⟨powX_near (up z.1 z.2 h1 h2), joint bP z h1 h2⟩, fun bA bB _ => ⟨pow11, pow12, pow22, fun tt k hk => ?_, fun z h1 h2 => ?_⟩⟩⟩
  · -- the exponent held
    lift c to ℝ using finU c hc
    have line : ∀ t : ℝ, HasDerivAt (fun t : ℝ => (t, c)) ((1:ℝ), (0:ℝ)) t := fun t => (hasDerivAt_id t).prodMk (hasDerivAt_const t c)
    have pos : ∀ t : ℝ, 0 < t → HasDerivAt (fun t => powR t c) (pow1 (t, c)) t := fun t h => by
      have := (powR_above (z := (t, c)) h).comp_hasDerivAt t (line t)
      rw [pair_apply', mul_one, mul_zero, add_zero] at this; exact this
    have ct : ∀ t : ℝ, V.has t → ContinuousWithinAt (fun t => powR t c) {s : ℝ | V.has s} t := fun t h => by
      have r : ContinuousAt (fun t : ℝ => t ^ c) t := continuousAt_id.rpow_const (by rcases up t c h hc with k | ⟨-, k⟩; exacts [Or.inl k.ne', Or.inr k.le])
      exact r.continuousWithinAt.congr (fun s hs => powR_nonneg (t0 s hs) c) (powR_nonneg (t0 t h) c)
    refine ⟨lP, lA, Or.inr ⟨?_, fun s t hst hs ht' => ?_, fun d hd hi _ _ => ?_⟩, fun _ d hd hi _ _ => ?_, fun bP => ⟨fun t => powR t c, fun t => pow1 (t, c), fun t h => ⟨((by fun_prop : Continuous fun t : ℝ => (t, c)).tendsto t).eventually (powX_near (up t c h hc)), ?_, (joint bP (t, c) h hc).2.1⟩, fun bA => ⟨fun t => pow11 (t, c), fun tt t h => ?_, fun t h => ⟨?_, ?_⟩⟩⟩⟩
    · intro d hd
      have fd := finV d hd
      have k1 : ContinuousWithinAt EReal.toReal {t | V.has t} d := (EReal.continuousOn_toReal d (by simp [fd.1, fd.2])).mono fun s hs => by have := finV s hs; simp [this.1, this.2]
      have k2 : ContinuousWithinAt (fun t => powR t c) {s : ℝ | V.has s} d.toReal := ct _ (by rw [EReal.coe_toReal fd.1 fd.2]; exact hd)
      have k3 := k2.comp k1 fun s hs => by have := finV s hs; change V.has _; rw [EReal.coe_toReal this.1 this.2]; exact hs
      have := continuous_coe_real_ereal.continuousAt.comp_continuousWithinAt k3
      refine this.congr (fun s hs => ?_) ?_
      · lift s to ℝ using finV s hs; exact powX_on (up s c hs hc)
      · lift d to ℝ using fd; exact powX_on (up d c hd hc)
    · rw [powX_on (up s c hs hc), powX_on (up t c ht' hc)]
      have inside : ∀ x ∈ Icc s t, V.has x := fun x hx => Span.has_between hs ht' (EReal.coe_le_coe_iff.mpr hx.1) (EReal.coe_le_coe_iff.mpr hx.2)
      obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope (fun t => powR t c) (fun t => pow1 (t, c)) hst (fun x hx => (ct x (inside x hx)).mono inside) fun x hx => pos x ((t0 s hs).trans_lt hx.1)
      rw [rises_real (sub_pos.mpr hst), ← e]; exact hP x c (inside x ⟨hx.1.le, hx.2.le⟩) hc (Or.inl ((t0 s hs).trans_lt hx.1))
    · rcases hi with rfl | rfl
      · exact absurd rfl (finV _ hd).1
      · exact absurd rfl (finV _ hd).2
    · rcases hi with rfl | rfl
      · exact absurd rfl (finV _ hd).1
      · exact absurd rfl (finV _ hd).2
    · have := (joint bP (t, c) h hc).1.comp_hasDerivAt t (line t)
      rw [pair_apply', mul_one, mul_zero, add_zero] at this; exact this
    · have k : 0 < t := by exact_mod_cast (ht tt).trans_le h.1
      have r : ContinuousAt (fun t : ℝ => t ^ (c - 2)) t := continuousAt_id.rpow_const (Or.inl k.ne')
      exact (continuousAt_const.mul (continuousAt_const.mul r)).continuousWithinAt
    · by_cases k : 0 < t
      · have := (pow1_above (z := (t, c)) k).comp_hasDerivAt t (line t)
        rw [pair_apply', mul_one, mul_zero, add_zero] at this; exact this.hasDerivWithinAt
      · obtain ⟨rfl, l⟩ := reach t h k
        by_cases c1 : c = 1
        · subst c1
          have e : (fun t : ℝ => pow1 (t, 1)) = fun _ => 1 := by funext t; simp [pow1]
          have z : pow11 (0, 1) = 0 := by simp [pow11]
          rw [e]; beta_reduce; rw [z]; exact hasDerivWithinAt_const _ _ _
        · have c2 : 2 ≤ c := not_lt.mp fun d => offA l c hc d c1 bA
          have := (slope_at_zero_base (S := {z | 0 ≤ z.1}) (fun z hz => hz) c2).1.comp_hasDerivWithinAt (s := {s : ℝ | V.has s}) (0:ℝ) (line 0).hasDerivWithinAt fun s hs => t0 s hs
          rw [pair_apply', mul_one, mul_zero, add_zero] at this; exact this
    · refine hA t c h hc ?_
      by_cases k : 0 < t
      · exact Or.inl k
      · obtain ⟨rfl, l⟩ := reach t h k
        by_cases c1 : c = 1
        · exact Or.inr (Or.inl c1)
        · exact Or.inr (Or.inr (not_lt.mp fun d => offA l c hc d c1 bA))
  · -- the base held
    lift a to ℝ using finV a ha
    have line : ∀ p : ℝ, HasDerivAt (fun p : ℝ => (a, p)) ((0:ℝ), (1:ℝ)) p := fun p => (hasDerivAt_const p a).prodMk (hasDerivAt_id p)
    have d1 : ∀ p : ℝ, U.has p → HasDerivAt (fun p => powR a p) (pow2 (a, p)) p ∧ HasDerivAt (fun p => pow2 (a, p)) (pow22 (a, p)) p := fun p hp => by
      rcases up a p ha hp with k | ⟨rfl, k⟩
      · have r1 := (powR_above (z := (a, p)) k).comp_hasDerivAt p (line p)
        have r2 := (pow2_above (z := (a, p)) k).comp_hasDerivAt p (line p)
        rw [pair_apply', mul_one, mul_zero, zero_add] at r1 r2; exact ⟨r1, r2⟩
      · have z1 : pow2 (0, p) = 0 := by simp [pow2]
        have z2 : pow22 (0, p) = 0 := by simp [pow22]
        have z3 : (fun p : ℝ => pow2 (0, p)) = fun _ => 0 := by funext p; simp [pow2]
        rw [z1, z2, z3]
        refine ⟨(hasDerivAt_const p (0:ℝ)).congr_of_eventuallyEq ?_, hasDerivAt_const _ _⟩
        filter_upwards [lt_mem_nhds k] with q hq
        rw [powR_split 0 hq]; ring
    refine known_inside (h := fun p => powR a p) (d := fun p => pow2 (a, p)) (e := fun p => pow22 (a, p)) (fun d hd => ?_) (fun p hp => ((by fun_prop : Continuous fun p : ℝ => (a, p)).tendsto p).eventually (powX_near (up a p ha hp))) (fun p hp => ⟨(d1 p hp).1, hQ a p ha hp⟩) (fun p hp => ⟨(d1 p hp).2, hC a p ha hp⟩) (fun p hp => ?_) lQ lC fun d hd hi _ _ => ?_
    · have fd := finU d hd
      have k1 : ContinuousWithinAt EReal.toReal {t | U.has t} d := (EReal.continuousOn_toReal d (by simp [fd.1, fd.2])).mono fun s hs => by have := finU s hs; simp [this.1, this.2]
      have k2 : ContinuousAt (fun p => powR a p) d.toReal := (d1 _ (by rw [EReal.coe_toReal fd.1 fd.2]; exact hd)).1.continuousAt
      have := continuous_coe_real_ereal.continuousAt.comp_continuousWithinAt (k2.comp_continuousWithinAt k1)
      refine this.congr (fun s hs => ?_) ?_
      · lift s to ℝ using finU s hs; exact powX_on (up a s ha hs)
      · lift d to ℝ using fd; exact powX_on (up a d ha hd)
    · rcases up a p ha hp with k | ⟨rfl, -⟩
      · have r : ContinuousAt (fun p : ℝ => a ^ p) p := continuousAt_const.rpow continuousAt_id (Or.inl k.ne')
        exact ((r.mul continuousAt_const).mul continuousAt_const).continuousWithinAt
      · have z3 : (fun p : ℝ => pow22 (0, p)) = fun _ => 0 := by funext p; simp [pow22]
        rw [z3]; exact continuousWithinAt_const
    · rcases hi with rfl | rfl
      · exact absurd rfl (finU _ hd).1
      · exact absurd rfl (finU _ hd).2
  · -- the second derivatives are continuous where the base is above 0
    intro z hz
    have k0 : 0 < z.1 := by exact_mod_cast (ht tt).trans_le hz.1.1
    have r : ∀ c : ℝ, ContinuousAt (fun z : ℝ × ℝ => z.1 ^ (z.2 - c)) z := fun c => ContinuousAt.rpow continuousAt_fst (continuousAt_snd.sub continuousAt_const) (Or.inl k0.ne')
    have r0 : ContinuousAt (fun z : ℝ × ℝ => z.1 ^ z.2) z := ContinuousAt.rpow continuousAt_fst continuousAt_snd (Or.inl k0.ne')
    have l : ContinuousAt (fun z : ℝ × ℝ => log z.1) z := continuousAt_fst.log k0.ne'
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hk
    rcases hk with rfl | rfl | rfl
    · exact (continuousAt_snd.mul ((continuousAt_snd.sub continuousAt_const).mul (r 2))).continuousWithinAt
    · exact ((r 1).add (continuousAt_snd.mul ((r 1).mul l))).continuousWithinAt
    · exact ((r0.mul l).mul l).continuousWithinAt
  · obtain ⟨t, p⟩ := z
    by_cases k : 0 < t
    · exact ⟨(pow1_above k).hasFDerivWithinAt, (pow2_above k).hasFDerivWithinAt, hA t p h1 h2 (Or.inl k), hB t p h1 h2 (Or.inl k), hC t p h1 h2⟩
    · obtain ⟨rfl, l⟩ := reach t h1 k
      have p1 : 1 < p := not_le.mp fun d => offB l p h2 d bB
      have p2 : 2 ≤ p := not_lt.mp fun d => offA l p h2 d p1.ne' bA
      obtain ⟨s1, s2⟩ := slope_at_zero_base (S := {z : ℝ × ℝ | V.has z.1 ∧ U.has z.2}) (fun z hz => t0 z.1 hz.1) p2
      exact ⟨s1, s2, hA 0 p h1 h2 (Or.inr (Or.inr p2)), hB 0 p h1 h2 (Or.inr p1), hC 0 p h1 h2⟩

/-- Where the base can be below 0, or the power can jump, or the range of the base or of the exponent has no end on a side, the code says nothing of its slopes. -/
theorem known₂_nothing (ψ : EReal → EReal → EReal) (lA : Live A) (lB : Live B) (lC : Live C) : Known₂ turn ψ V U Span.all Span.all A B C where
  first := fun _ _ => known_nothing _ V lA
  second := fun _ _ => known_nothing _ U lC
  aliveB := lB
  ends := fun b => absurd b.1 (lt_irrefl _)
  smooth := fun b => absurd b.1 (lt_irrefl _)

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.powR_at_zero
#print axioms Surpyval.GeneralProver.slope_at_zero_base
#print axioms Surpyval.GeneralProver.power_known
#print axioms Surpyval.GeneralProver.known₂_nothing
