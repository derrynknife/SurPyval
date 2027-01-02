import SurpyvalProofs.CeilingRows
import SurpyvalProofs.OneCurve

/-!
# One parameter: the Exponential and the Rayleigh

**Theorem 19** of `docs/proofs/counting_peaks.rst`, for a Weibull with any shape `b` that is held: the Exponential has the shape 1 (`expo_is_weibull`) and the Rayleigh 2 (`rayleigh_is_weibull`). With `u = x ^ b` the cumulative hazard is `theta u`. On any rows in any windows that say something
the likelihood has one peak at most (`one_scale_top`), and it has one exactly under the page's condition (`one_scale_iff`).
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The two laws -/

/-- `Exponential.sf` and `Exponential.df`. -/
lemma expo_is_weibull {theta : ℝ} (h : 0 < theta) (x : ℝ) : surv (1 / theta) 1 x = exp (-theta * x) ∧ dens (1 / theta) 1 x = theta * exp (-theta * x) := by
  have e : x / (1 / theta) = theta * x := by field_simp
  constructor
  · unfold surv; rw [e, rpow_one]; congr 1; ring
  · unfold dens; rw [e, rpow_one, sub_self, rpow_zero, show -(theta * x) = -theta * x by ring]; field_simp

/-- `Rayleigh.sf` and `Rayleigh.df`. -/
lemma rayleigh_is_weibull {sigma : ℝ} (h : 0 < sigma) (x : ℝ) : surv (√2 * sigma) 2 x = exp (-(1 / 2) * (x / sigma) ^ 2) ∧
    dens (√2 * sigma) 2 x = x / sigma / sigma * exp (-(1 / 2) * (x / sigma) ^ 2) := by
  have s2 : √2 ^ 2 = 2 := sq_sqrt (by norm_num)
  have s0 : 0 < √2 := by positivity
  have e : (x / (√2 * sigma)) ^ (2:ℝ) = 1 / 2 * (x / sigma) ^ 2 := by
    rw [rpow_two, div_pow, mul_pow, s2]; field_simp
  constructor
  · unfold surv; rw [e]; congr 1; ring
  · unfold dens; rw [e, show (2:ℝ) - 1 = 1 by norm_num, rpow_one, show -(1 / 2 * (x / sigma) ^ 2) = -(1 / 2) * (x / sigma) ^ 2 by ring]
    have : 2 / (√2 * sigma) * (x / (√2 * sigma)) = x / sigma / sigma := by
      rw [div_mul_div_comm, show √2 * sigma * (√2 * sigma) = √2 ^ 2 * (sigma * sigma) by ring, s2]; field_simp
    rw [this]

/-! ## `η` next to 0 and far out -/

lemma eta_far : Tendsto etaOf atTop (𝓝 0) := by
  have h := (tendsto_pow_mul_exp_neg_atTop_nhds_zero 1)
  have h2 : Tendsto (fun z : ℝ => 2 * (z ^ 1 * exp (-z))) atTop (𝓝 0) := by simpa using h.const_mul 2
  refine squeeze_zero' ((eventually_gt_atTop 0).mono fun z hz => (etaOf_pos hz).le) ((eventually_ge_atTop 1).mono fun z hz => ?_) h2
  have z0 : (0:ℝ) < z := by linarith
  unfold etaOf
  have : exp z ≤ 2 * (exp z - 1) := by linarith [add_one_le_exp z]
  rw [div_le_iff₀ (expm1_pos z0), exp_neg]
  have p := exp_pos z
  field_simp; linarith

lemma eta_near : Tendsto (fun z => (1 - etaOf z) / z) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have h1 : Tendsto (fun z : ℝ => (exp z - 1) / z) (𝓝[>] 0) (𝓝 1) := by
    have := (hasDerivAt_iff_tendsto_slope.mp (hasDerivAt_exp 0)).mono_left (nhdsWithin_mono (0:ℝ) (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => ne_of_gt hx))
    rw [slope_fun_def_field, exp_zero] at this
    simpa using this
  have h2 : Tendsto (fun z : ℝ => (exp z - 1 - z) / z ^ 2) (𝓝[>] 0) (𝓝 (1 / 2)) := by
    have id0 : Tendsto (fun z : ℝ => z) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
    have lo : Tendsto (fun z : ℝ => 1 / 2 - z) (𝓝[>] 0) (𝓝 (1 / 2)) := by
      have := id0.const_sub (1 / 2); rwa [sub_zero] at this
    have hi : Tendsto (fun z : ℝ => 1 / 2 + z) (𝓝[>] 0) (𝓝 (1 / 2)) := by
      have := id0.const_add (1 / 2); rwa [add_zero] at this
    have near : ∀ᶠ z : ℝ in 𝓝[>] 0, 1 / 2 - z ≤ (exp z - 1 - z) / z ^ 2 ∧ (exp z - 1 - z) / z ^ 2 ≤ 1 / 2 + z := by
      filter_upwards [Ioo_mem_nhdsGT one_pos] with z hz
      have k := exp_bound (x := z) (by rw [abs_of_pos hz.1]; exact hz.2.le) (n := 3) (by norm_num)
      norm_num [Finset.sum_range_succ, Nat.factorial] at k
      rw [abs_of_pos hz.1] at k
      obtain ⟨k1, k2⟩ := abs_le.mp k
      have z3 := pow_pos hz.1 3
      constructor
      · rw [le_div_iff₀ (pow_pos hz.1 2)]; nlinarith
      · rw [div_le_iff₀ (pow_pos hz.1 2)]; nlinarith
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' lo hi (near.mono fun z hz => hz.1) (near.mono fun z hz => hz.2)
  have h3 := h2.div h1 one_ne_zero
  rw [div_one] at h3
  refine h3.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with z hz
  have hz : 0 < z := hz
  have := expm1_pos hz
  simp only [Pi.div_apply]
  unfold etaOf; field_simp

lemma eta_one : Tendsto etaOf (𝓝[>] 0) (𝓝 1) := by
  have id0 : Tendsto (fun z : ℝ => z) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have := (tendsto_const_nhds (x := (1:ℝ))).sub (eta_near.mul id0)
  rw [mul_zero, sub_zero] at this
  refine this.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with z hz
  have hz : z ≠ 0 := ne_of_gt hz
  field_simp; ring

/-! ## The slope in the rate, and its limits -/

/-- `u = x ^ b`. The unit is known to have failed, in a window without an end. -/
def Row.FailedOpen (row : Row) : Prop := row.r = ⊤ ∧ (row.exact = 1 ∨ row.goneBy ≠ ⊤)

/-- What a row adds to the page's sum: `n ((l + r) / 2 - (p + q) / 2)` if its window ends, with `q = p` for a failure at a known age, and else `- n (p - l)`; all ends as `u = x ^ b`. -/
noncomputable def Row.balance (b : ℝ) (row : Row) : ℝ := match row.r with
  | ⊤ => -(row.n * (row.aliveAt ^ b - row.l ^ b))
  | (r : ℝ) => row.n * ((row.l ^ b + r ^ b) / 2 - (row.aliveAt ^ b + (row.exact * row.aliveAt ^ b + onEnd (fun q => q ^ b) row.goneBy)) / 2)

lemma tendsto_sumRows {X : Type*} {U : Filter X} {rows : List Row} {F : Row → X → ℝ} {c : Row → ℝ} (h : ∀ row ∈ rows, Tendsto (F row) U (𝓝 (c row))) :
    Tendsto (fun x => sumRows rows fun row => F row x) U (𝓝 (sumRows rows c)) := by
  induction rows with
  | nil => simpa [sumRows] using tendsto_const_nhds
  | cons row rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons]
    exact (h row List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

section Slope

variable {b : ℝ}

/-- The hazard over a stretch, at the rate `x`. -/
lemma haz_rate (hb : 0 < b) (p q x : ℝ) : x * b * hazSize p q b = x * (q ^ b - p ^ b) := by unfold hazSize; field_simp

lemma row_far {row : Row} (h : row.Legal) (hb : 0 < b) : Tendsto (fun x => row.inRate b (x * b) / x) atTop (𝓝 (-(row.n * (row.aliveAt ^ b - row.l ^ b)))) := by
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts h
  have part : ∀ {p : ℝ} {q : WithTop ℝ}, 0 ≤ p → (p : WithTop ℝ) < q → Tendsto (fun x => onEnd (fun q => etaOf (x * b * hazSize p q b)) q / x) atTop (𝓝 0) := fun {p q} hp hpq => by
    induction q with
    | top => simp [onEnd]
    | coe q =>
      have d := power_gap hp (WithTop.coe_lt_coe.mp hpq) hb
      have k := (eta_far.comp (tendsto_id.atTop_mul_const d)).mul tendsto_inv_atTop_zero
      rw [mul_zero] at k
      refine k.congr fun x => ?_
      show etaOf (x * (q ^ b - p ^ b)) * x⁻¹ = etaOf (x * b * hazSize p q b) / x
      rw [haz_rate hb]; rfl
  have k1 : Tendsto (fun x : ℝ => row.exact * x⁻¹) atTop (𝓝 (row.exact * 0)) := tendsto_inv_atTop_zero.const_mul _
  have k := ((((k1.sub_const (row.aliveAt ^ b - row.l ^ b)).add (part (hl.trans hls) hstop)).sub (part hl hlr)).const_mul row.n)
  simp only [mul_zero, zero_sub, add_zero, sub_zero, mul_neg] at k
  refine k.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with x hx
  unfold Row.inRate
  rw [haz_rate hb]
  field_simp

/-- As the rate goes to 0, times the rate: 1 for a unit that failed in a window without an end. -/
lemma row_near_weight {row : Row} (h : row.Legal) (hb : 0 < b) :
    0 ≤ row.n * (row.exact - 0 + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r) ∧
      (row.FailedOpen → 0 < row.n * (row.exact - 0 + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r)) ∧
      Tendsto (fun x => row.inRate b (x * b)) (𝓝[>] 0) (𝓝 (row.n * (row.exact - 0 + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r))) := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have id0 : Tendsto (fun z : ℝ => z) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have part : ∀ {p : ℝ} {q : WithTop ℝ}, 0 ≤ p → (p : WithTop ℝ) < q →
      Tendsto (fun x => onEnd (fun q => etaOf (x * b * hazSize p q b)) q) (𝓝[>] 0) (𝓝 (onEnd (fun _ => 1) q)) := fun {p q} hp hpq => by
    induction q with
    | top => simp [onEnd]
    | coe q =>
      have d := power_gap hp (WithTop.coe_lt_coe.mp hpq) hb
      have k : Tendsto (fun x : ℝ => x * (q ^ b - p ^ b)) (𝓝[>] 0) (𝓝[>] 0) :=
        tendsto_nhdsWithin_iff.mpr ⟨by simpa using id0.mul_const (q ^ b - p ^ b), eventually_mem_nhdsWithin.mono fun x hx => mul_pos hx d⟩
      refine (eta_one.comp k).congr fun x => ?_
      show etaOf (x * (q ^ b - p ^ b)) = etaOf (x * b * hazSize p q b)
      rw [haz_rate hb]
  have k0 : Tendsto (fun x : ℝ => x * (row.aliveAt ^ b - row.l ^ b)) (𝓝[>] 0) (𝓝 0) := by simpa using id0.mul_const (row.aliveAt ^ b - row.l ^ b)
  refine ⟨?_, ?_, ?_⟩
  · rw [sub_zero]; exact mul_nonneg hn.le (Row.alone_nonneg h)
  · rintro ⟨h1, h2⟩
    refine mul_pos hn ?_
    rw [h1, sub_zero]
    rcases hkind with ⟨e1, e2, -⟩ | ⟨e1, -⟩
    · rw [e1, e2]; simp [onEnd]
    · rw [e1]
      have hq := h2.resolve_left (by rw [e1]; exact zero_ne_one)
      generalize row.goneBy = q at *
      induction q with
      | top => exact absurd rfl hq
      | coe q => simp [onEnd]
  · refine ((((tendsto_const_nhds (x := row.exact)).sub k0).add (part (hl.trans hls) hstop)).sub (part hl hlr)).const_mul row.n |>.congr fun x => ?_
    unfold Row.inRate; rw [haz_rate hb]

/-- And the slope itself, for a row of another kind. -/
lemma row_near {row : Row} (h : row.Legal) (hb : 0 < b) (ho : ¬row.FailedOpen) : Tendsto (fun x => row.inRate b (x * b) / x) (𝓝[>] 0) (𝓝 (row.balance b)) := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have id0 : Tendsto (fun z : ℝ => z) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  -- the part of a stretch, less `1 / x`
  have part : ∀ {p q : ℝ}, 0 ≤ p → p < q → Tendsto (fun x => (1 - etaOf (x * b * hazSize p q b)) / x) (𝓝[>] 0) (𝓝 ((q ^ b - p ^ b) / 2)) := fun {p q} hp hpq => by
    have d := power_gap hp hpq hb
    have k : Tendsto (fun x : ℝ => x * (q ^ b - p ^ b)) (𝓝[>] 0) (𝓝[>] 0) :=
      tendsto_nhdsWithin_iff.mpr ⟨by simpa using id0.mul_const (q ^ b - p ^ b), eventually_mem_nhdsWithin.mono fun x hx => mul_pos hx d⟩
    have k2 := (eta_near.comp k).mul_const (q ^ b - p ^ b)
    rw [show 1 / 2 * (q ^ b - p ^ b) = (q ^ b - p ^ b) / 2 by ring] at k2
    refine k2.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with x hx
    have hx : 0 < x := hx
    simp only [Function.comp]
    rw [haz_rate hb]; field_simp
  unfold Row.balance
  have ho' := ho
  unfold Row.FailedOpen at ho'
  have slope : ∀ x, 0 < x → row.inRate b (x * b) / x = row.n * (row.exact / x - (row.aliveAt ^ b - row.l ^ b) +
      onEnd (fun q => etaOf (x * b * hazSize row.aliveAt q b)) row.goneBy / x - onEnd (fun r => etaOf (x * b * hazSize row.l r b)) row.r / x) := fun x hx => by
    unfold Row.inRate; rw [haz_rate hb]; field_simp
  generalize hr : row.r = r at *
  induction r with
  | top =>
    push Not at ho'
    obtain ⟨e1, e2⟩ := ho' rfl
    have e0 : row.exact = 0 := by
      rcases hkind with ⟨h1, -, -⟩ | ⟨h1, -⟩
      · exact absurd h1 e1
      · exact h1
    refine Tendsto.congr' ?_ tendsto_const_nhds
    filter_upwards [self_mem_nhdsWithin] with x hx
    rw [slope x hx, e0, e2]; simp only [onEnd]; ring
  | coe r =>
    have pr := part hl (WithTop.coe_lt_coe.mp hlr)
    rcases hkind with ⟨e1, e2, -⟩ | ⟨e1, e2⟩
    · rw [e1, e2]
      have k := ((tendsto_const_nhds (x := row.aliveAt ^ b - row.l ^ b)).neg.add pr).const_mul row.n
      have e : row.n * (-(row.aliveAt ^ b - row.l ^ b) + (r ^ b - row.l ^ b) / 2) =
          row.n * ((row.l ^ b + r ^ b) / 2 - (row.aliveAt ^ b + (1 * row.aliveAt ^ b + onEnd (fun q => q ^ b) ⊤)) / 2) := by simp only [onEnd]; ring
      rw [e] at k
      refine k.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with x hx
      rw [slope x hx, e1, e2]; simp only [onEnd]; ring
    · generalize row.goneBy = q at *
      induction q with
      | top => exact absurd e2 (not_le.mpr (WithTop.coe_lt_top r))
      | coe q =>
        have pq := part (hl.trans hls) (WithTop.coe_lt_coe.mp hstop)
        rw [e1]
        have k := (((tendsto_const_nhds (x := row.aliveAt ^ b - row.l ^ b)).neg.add pr).sub pq).const_mul row.n
        have e : row.n * (-(row.aliveAt ^ b - row.l ^ b) + (r ^ b - row.l ^ b) / 2 - (q ^ b - row.aliveAt ^ b) / 2) =
            row.n * ((row.l ^ b + r ^ b) / 2 - (row.aliveAt ^ b + (0 * row.aliveAt ^ b + onEnd (fun q => q ^ b) (q : WithTop ℝ))) / 2) := by simp only [onEnd]; ring
        rw [e] at k
        refine k.congr' ?_
        filter_upwards [self_mem_nhdsWithin] with x hx
        rw [slope x hx, e1]; simp only [onEnd]; ring

end Slope

/-! ## A function that rises and then falls -/

section Shape

variable {f s : ℝ → ℝ} (der : ∀ x, 0 < x → HasDerivAt f (s x) x) (anti : ∀ x y, 0 < x → x ≤ y → s y ≤ s x) (hf : RisesThenFalls f)
include der

lemma step_of_slope {x y : ℝ} (hx : 0 < x) (hxy : x < y) : ∃ z, x < z ∧ z < y ∧ f y - f x = s z * (y - x) := by
  obtain ⟨z, hz, e⟩ := exists_hasDerivAt_eq_slope f s hxy (fun z hz => (der z (hx.trans_le hz.1)).continuousAt.continuousWithinAt) fun z hz => der z (hx.trans hz.1)
  have : y - x ≠ 0 := by linarith
  exact ⟨z, hz.1, hz.2, by rw [e]; field_simp⟩

include anti hf

lemma flat_is_top {m0 : ℝ} (h0 : 0 < m0) (e : s m0 = 0) {x : ℝ} (hx : 0 < x) (hne : x ≠ m0) : f x < f m0 := by
  have after : ∀ y, m0 < y → f y ≤ f m0 := fun y hy => by
    obtain ⟨z, z1, z2, k⟩ := step_of_slope der h0 hy
    have := anti m0 z h0 z1.le; nlinarith
  have before : ∀ y, 0 < y → y < m0 → f y ≤ f m0 := fun y hy hym => by
    obtain ⟨z, z1, z2, k⟩ := step_of_slope der hy hym
    have := anti z m0 (hy.trans z1) z2.le; nlinarith
  rcases hf with ⟨m, hm, up, dn⟩ | up | dn
  · have em : m = m0 := by
      rcases lt_trichotomy m m0 with k | k | k
      · have := dn (mem_Ici.mpr le_rfl) (mem_Ici.mpr k.le) k; linarith [before m hm k]
      · exact k
      · have := up ⟨h0, k.le⟩ ⟨hm, le_rfl⟩ k; linarith [after m k]
    subst em
    rcases lt_or_gt_of_ne hne with k | k
    · exact up ⟨hx, k.le⟩ ⟨hm, le_rfl⟩ k
    · exact dn (mem_Ici.mpr le_rfl) (mem_Ici.mpr k.le) k
  · have := up (mem_Ioi.mpr h0) (mem_Ioi.mpr (by linarith : 0 < 2 * m0)) (by linarith); linarith [after (2 * m0) (by linarith)]
  · have := dn (mem_Ioi.mpr (by linarith : 0 < m0 / 2)) (mem_Ioi.mpr h0) (by linarith); linarith [before (m0 / 2) (by linarith) (by linarith)]

lemma top_there_iff : (∃ m, 0 < m ∧ ∀ x, 0 < x → f x ≤ f m) ↔ (∃ x, 0 < x ∧ s x < 0) ∧ ∃ x, 0 < x ∧ 0 < s x := by
  constructor
  · rintro ⟨m0, h0, top⟩
    rcases hf with ⟨m, hm, up, dn⟩ | up | dn
    · constructor
      · obtain ⟨z, z1, z2, k⟩ := step_of_slope der hm (by linarith : m < 2 * m)
        have := dn (mem_Ici.mpr le_rfl) (mem_Ici.mpr (by linarith)) (by linarith : m < 2 * m)
        refine ⟨z, hm.trans z1, ?_⟩
        by_contra hc; nlinarith
      · obtain ⟨z, z1, z2, k⟩ := step_of_slope der (by linarith : 0 < m / 2) (by linarith : m / 2 < m)
        have := up ⟨by linarith, by linarith⟩ ⟨hm, le_rfl⟩ (by linarith : m / 2 < m)
        refine ⟨z, by linarith, ?_⟩
        by_contra hc; nlinarith
    · have := up (mem_Ioi.mpr h0) (mem_Ioi.mpr (by linarith : 0 < 2 * m0)) (by linarith); linarith [top (2 * m0) (by linarith)]
    · have := dn (mem_Ioi.mpr (by linarith : 0 < m0 / 2)) (mem_Ioi.mpr h0) (by linarith); linarith [top (m0 / 2) (by linarith)]
  · rintro ⟨⟨x, hx, sx⟩, y, hy, sy⟩
    rcases hf with ⟨m, hm, up, dn⟩ | up | dn
    · refine ⟨m, hm, fun x hx => ?_⟩
      rcases lt_trichotomy x m with k | k | k
      · exact (up ⟨hx, k.le⟩ ⟨hm, le_rfl⟩ k).le
      · rw [k]
      · exact (dn (mem_Ici.mpr le_rfl) (mem_Ici.mpr k.le) k).le
    · obtain ⟨z, z1, z2, k⟩ := step_of_slope der hx (by linarith : x < 2 * x)
      have := up (mem_Ioi.mpr hx) (mem_Ioi.mpr (by linarith : 0 < 2 * x)) (by linarith)
      have := anti x z hx z1.le; nlinarith
    · obtain ⟨z, z1, z2, k⟩ := step_of_slope der (by linarith : 0 < y / 2) (by linarith : y / 2 < y)
      have := dn (mem_Ioi.mpr (by linarith : 0 < y / 2)) (mem_Ioi.mpr hy) (by linarith)
      have := anti z y (by linarith) z2.le; nlinarith

end Shape

lemma sumRows_pos {rows : List Row} {F : Row → ℝ} (h0 : ∀ row ∈ rows, 0 ≤ F row) (h1 : ∃ row ∈ rows, 0 < F row) : 0 < sumRows rows F := by
  induction rows with
  | nil => obtain ⟨row, hr, -⟩ := h1; exact absurd hr List.not_mem_nil
  | cons row rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    have rest : 0 ≤ (rows.map F).sum := List.sum_nonneg fun y hy => by
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hy; exact h0 w (List.mem_cons_of_mem _ hw)
    obtain ⟨w, hw, k⟩ := h1
    rcases List.mem_cons.mp hw with rfl | hw
    · linarith
    · linarith [ih (fun r hr => h0 r (List.mem_cons_of_mem _ hr)) ⟨w, hw, k⟩, h0 row List.mem_cons_self]

/-! ## The theorem -/

section Theorem19

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b : ℝ} (hb : 0 < b)
include h hb

lemma hasDeriv_rateSum {x : ℝ} (hx : 0 < x) : HasDerivAt (rateLik rows b) (sumRows rows fun row => row.inRate b (x * b) / x) x := by
  refine (hasDeriv_sumRows (F := fun row x => row.valueAt b (x * b)) (F' := fun row x => row.inRate b (x * b) / x) fun row hr =>
    (Row.hasDeriv_rate (h row hr) hb hb hx).1).congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hx] with y hy
  have := logLik_sumRows h hb (mul_pos hy hb)
  rwa [mul_div_cancel_right₀ _ hb.ne'] at this

lemma slope_anti {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) : (sumRows rows fun row => row.inRate b (y * b) / y) ≤ sumRows rows fun row => row.inRate b (x * b) / x := by
  have c := sample_concave_rate h hb
  have k := c.antitoneOn_deriv (fun z hz => (hasDeriv_rateSum h hb hz).differentiableAt) (mem_Ioi.mpr hx) (mem_Ioi.mpr (hx.trans_le hxy)) hxy
  rw [show deriv (fun lam => logLik rows (scaleAt b lam) b) x = _ from (hasDeriv_rateSum h hb hx).deriv,
    show deriv (fun lam => logLik rows (scaleAt b lam) b) y = _ from (hasDeriv_rateSum h hb (hx.trans_le hxy)).deriv] at k
  exact k

/-- Far out in the rate the slope is below 0 exactly if some row starts after its window does. -/
lemma slope_down_iff : (∃ x, 0 < x ∧ (sumRows rows fun row => row.inRate b (x * b) / x) < 0) ↔ ∃ row ∈ rows, row.l < row.aliveAt := by
  have far : Tendsto (fun x => sumRows rows fun row => row.inRate b (x * b) / x) atTop (𝓝 (sumRows rows fun row => -(row.n * (row.aliveAt ^ b - row.l ^ b)))) :=
    tendsto_sumRows (F := fun row x => row.inRate b (x * b) / x) fun row hr => row_far (h row hr) hb
  constructor
  · rintro ⟨x, hx, hs⟩
    by_contra hc
    push Not at hc
    have e : (sumRows rows fun row => -(row.n * (row.aliveAt ^ b - row.l ^ b))) = sumRows rows fun _ => 0 := sumRows_congr fun row hr => by
      rw [le_antisymm (hc row hr) (Row.parts (h row hr)).2.2.1]; ring
    have z : (sumRows rows fun _ => (0:ℝ)) = 0 := by unfold sumRows; simp
    rw [e, z] at far
    have := le_of_tendsto far ((eventually_ge_atTop x).mono fun y hy => slope_anti h hb hx hy)
    linarith
  · rintro ⟨row, hr, k⟩
    have neg : (sumRows rows fun row => -(row.n * (row.aliveAt ^ b - row.l ^ b))) < 0 := by
      rw [sumRows_neg]
      refine neg_neg_of_pos (sumRows_pos (fun row hr => ?_) ⟨row, hr, ?_⟩)
      · obtain ⟨hn, hl, hls, -⟩ := Row.parts (h row hr)
        exact mul_nonneg hn.le (sub_nonneg.mpr (rpow_le_rpow hl hls hb.le))
      · obtain ⟨hn, hl, hls, -⟩ := Row.parts (h row hr)
        exact mul_pos hn (power_gap hl k hb)
    exact ((eventually_gt_atTop 0).and (far.eventually (gt_mem_nhds neg))).exists

/-- Next to 0 it is above 0 exactly if a unit failed in a window without an end, or the sum of `Row.balance` is above 0. -/
lemma slope_up_iff : (∃ x, 0 < x ∧ 0 < sumRows rows fun row => row.inRate b (x * b) / x) ↔ (∃ row ∈ rows, row.FailedOpen) ∨ 0 < sumRows rows (Row.balance b) := by
  by_cases ho : ∃ row ∈ rows, row.FailedOpen
  · refine ⟨fun _ => Or.inl ho, fun _ => ?_⟩
    have near := tendsto_sumRows (U := 𝓝[>] (0:ℝ)) (F := fun row x => row.inRate b (x * b)) fun row hr => (row_near_weight (h row hr) hb).2.2
    obtain ⟨row, hr, k⟩ := ho
    have pos := sumRows_pos (fun row hr => (row_near_weight (h row hr) hb).1) ⟨row, hr, (row_near_weight (h row hr) hb).2.1 k⟩
    obtain ⟨x, hx, hs⟩ := (eventually_mem_nhdsWithin.and (near.eventually (lt_mem_nhds pos))).exists
    have hx : 0 < x := hx
    refine ⟨x, hx, ?_⟩
    have e : (sumRows rows fun row => row.inRate b (x * b) / x) = (sumRows rows fun row => row.inRate b (x * b)) / x := by
      unfold sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
    rw [e]; exact div_pos hs hx
  · have ho' : ∀ row ∈ rows, ¬row.FailedOpen := fun row hr k => ho ⟨row, hr, k⟩
    have near := tendsto_sumRows (U := 𝓝[>] (0:ℝ)) (F := fun row x => row.inRate b (x * b) / x) fun row hr => row_near (h row hr) hb (ho' row hr)
    constructor
    · rintro ⟨x, hx, k⟩
      refine Or.inr (k.trans_le (ge_of_tendsto near ?_))
      filter_upwards [Ioo_mem_nhdsGT hx] with y hy
      exact slope_anti h hb hy.1 hy.2.le
    · rintro (k | k)
      · exact absurd k ho
      · exact (eventually_mem_nhdsWithin.and (near.eventually (lt_mem_nhds k))).exists

omit h in
/-- The scale and the rate `alpha ^ (-b)`. -/
lemma logLik_rate {alpha : ℝ} (ha : 0 < alpha) : logLik rows alpha b = rateLik rows b (alpha ^ (-b)) := by
  unfold rateLik; rw [scaleAt_rate ha hb]

/-- **Theorem 19, one peak at most**: a peak over the scale is above every other scale. -/
theorem one_scale_top (hs : ∃ row ∈ rows, row.Says) {alpha : ℝ} (ha : 0 < alpha) (ht : ∀ᶠ a in 𝓝 alpha, logLik rows a b ≤ logLik rows alpha b) {a : ℝ} (ha' : 0 < a) (hne : a ≠ alpha) :
    logLik rows a b < logLik rows alpha b := by
  have r0 : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
  have flat : (sumRows rows fun row => row.inRate b (alpha ^ (-b) * b) / alpha ^ (-b)) = 0 := by
    have d1 : HasDerivAt (fun a : ℝ => a ^ (-b)) (-b * alpha ^ (-b - 1)) alpha := hasDerivAt_rpow_const (Or.inl ha.ne')
    have d2 := ((hasDeriv_rateSum h hb r0).comp alpha d1).congr_of_eventuallyEq (Filter.eventually_of_mem (Ioi_mem_nhds ha) fun a ha => logLik_rate hb ha)
    have k := IsLocalMax.hasDerivAt_eq_zero (f := fun a => logLik rows a b) ht d2
    exact (mul_eq_zero.mp k).resolve_right (mul_ne_zero (neg_ne_zero.mpr hb.ne') (rpow_pos_of_pos ha _).ne')
  rw [logLik_rate hb ha, logLik_rate hb ha']
  refine flat_is_top (fun x hx => hasDeriv_rateSum h hb hx) (fun x y hx hxy => slope_anti h hb hx hxy) (rate_shape h hs hb) r0 flat (rpow_pos_of_pos ha' _) fun e => hne ?_
  have := congrArg (scaleAt b) e
  rwa [scaleAt_rate ha hb, scaleAt_rate ha' hb] at this

/-- **Theorem 19, when there is one.** For any rows in any windows that say something there is a best scale at the shape `b` (a best Exponential for `b = 1`, a best Rayleigh for `b = 2`) exactly if some row starts after its window does, and either some unit is known to have failed in a window
without an end, or the sum of `Row.balance` is above 0. -/
theorem one_scale_iff (hs : ∃ row ∈ rows, row.Says) : (∃ alpha, 0 < alpha ∧ ∀ a, 0 < a → logLik rows a b ≤ logLik rows alpha b) ↔
    (∃ row ∈ rows, row.l < row.aliveAt) ∧ ((∃ row ∈ rows, row.FailedOpen) ∨ 0 < sumRows rows (Row.balance b)) := by
  rw [← slope_down_iff h hb, ← slope_up_iff h hb,
    ← top_there_iff (fun x hx => hasDeriv_rateSum h hb hx) (fun x y hx hxy => slope_anti h hb hx hxy) (rate_shape h hs hb)]
  constructor
  · rintro ⟨alpha, ha, best⟩
    refine ⟨alpha ^ (-b), rpow_pos_of_pos ha _, fun x hx => ?_⟩
    rw [← logLik_rate hb ha]; exact best _ (scaleAt_pos hx)
  · rintro ⟨m, hm, best⟩
    refine ⟨scaleAt b m, scaleAt_pos hm, fun a ha => ?_⟩
    rw [logLik_rate hb ha]; exact best _ (rpow_pos_of_pos ha _)

end Theorem19

/-- **The Exponential.** `theta` is the failure rate (`Exponential.sf`, `Exponential.df` by `expo_is_weibull`). -/
theorem exponential_best_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) :
    (∃ theta, 0 < theta ∧ ∀ t, 0 < t → logLik rows (1 / t) 1 ≤ logLik rows (1 / theta) 1) ↔
      (∃ row ∈ rows, row.l < row.aliveAt) ∧ ((∃ row ∈ rows, row.FailedOpen) ∨ 0 < sumRows rows (Row.balance 1)) := by
  rw [← one_scale_iff h one_pos hs]
  constructor
  · rintro ⟨theta, ht, best⟩
    refine ⟨1 / theta, by positivity, fun a ha => ?_⟩
    have := best (1 / a) (by positivity); rwa [one_div_one_div] at this
  · rintro ⟨alpha, ha, best⟩
    refine ⟨1 / alpha, by positivity, fun t ht => ?_⟩
    rw [one_div_one_div]; exact best _ (by positivity)

/-- **The Rayleigh.** `sigma` is its scale (`Rayleigh.sf`, `Rayleigh.df` by `rayleigh_is_weibull`). -/
theorem rayleigh_best_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) :
    (∃ sigma, 0 < sigma ∧ ∀ s, 0 < s → logLik rows (√2 * s) 2 ≤ logLik rows (√2 * sigma) 2) ↔
      (∃ row ∈ rows, row.l < row.aliveAt) ∧ ((∃ row ∈ rows, row.FailedOpen) ∨ 0 < sumRows rows (Row.balance 2)) := by
  rw [← one_scale_iff h two_pos hs]
  have s0 : 0 < √2 := by positivity
  constructor
  · rintro ⟨sigma, hs, best⟩
    refine ⟨√2 * sigma, by positivity, fun a ha => ?_⟩
    have := best (a / √2) (by positivity); rwa [mul_div_cancel₀ _ s0.ne'] at this
  · rintro ⟨alpha, ha, best⟩
    refine ⟨alpha / √2, by positivity, fun s hs => ?_⟩
    rw [mul_div_cancel₀ _ s0.ne']; exact best _ (by positivity)

end Surpyval

#print axioms Surpyval.one_scale_iff
#print axioms Surpyval.one_scale_top
#print axioms Surpyval.exponential_best_iff
#print axioms Surpyval.rayleigh_best_iff
