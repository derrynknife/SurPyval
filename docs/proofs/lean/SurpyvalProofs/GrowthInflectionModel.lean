import SurpyvalProofs.GrowthInflectionCurve
import SurpyvalProofs.GrowthCeiling

/-!
# `InflectionS`: the rate, the two charts, and the log-likelihood in each

`docs/proofs/growth.rst`, "Two shapes: InflectionS": the model, Lemma 5 and the first sentence of Theorem 9.

`infl b ψ` is the rate of the package for `a = 1`; it is the slope of the package's cumulative intensity (`inflection_count`). The early chart has the rate `1 / y ^ 2` with `y = yy β σ (t - s)`, `s` the first instant watched; the late one `e^(b t) / (e^(b t) + e^m) ^ 2`. Up to a factor without `t` each is a curve of the model where `β > 0`, `σ ≥ 0`, `σ S(s) < C(s)`, or `b > 0`; and every curve of the model is in one of them (`growth_two_charts`).

`early_profile` and `late_profile` write `P` in each chart with the functions that Lemmas 4 and 5 are about.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionModel

open GrowthRates GrowthInflectionCurve GrowthCeiling

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-- The rate of `InflectionS` with `a = 1`. -/
noncomputable def infl (b ψ t : ℝ) : ℝ := b * (1 + ψ) * exp (-(b * t)) / (1 + ψ * exp (-(b * t))) ^ 2

/-- The shapes of the model. -/
def Shapes : Set (ℝ × ℝ) := {p | 0 < p.1 ∧ -1 < p.2}

/-- The early chart's rate, `s` the first instant watched. -/
noncomputable def early (s β τ t : ℝ) : ℝ := 1 / yy β τ (t - s) ^ 2

/-- The late chart's rate. -/
noncomputable def late (b m t : ℝ) : ℝ := exp (b * t) / (exp (b * t) + exp m) ^ 2

lemma denom_pos {b ψ t : ℝ} (hb : 0 < b) (hψ : -1 < ψ) (ht : 0 ≤ t) : 0 < 1 + ψ * exp (-(b * t)) := by
  have a := exp_pos (-(b * t))
  have c : exp (-(b * t)) ≤ 1 := exp_le_one_iff.2 (by have := mul_nonneg hb.le ht; linarith)
  nlinarith

/-- The rate is the slope of the package's `cif`. -/
lemma inflection_count {a b ψ t : ℝ} (hb : 0 < b) (hψ : -1 < ψ) (ht : 0 ≤ t) :
    HasDerivAt (fun t => a * (1 - exp (-b * t)) / (1 + ψ * exp (-b * t))) (a * infl b ψ t) t := by
  have h := (denom_pos hb hψ ht).ne'
  rw [← neg_mul] at h
  have d : HasDerivAt (fun t => exp (-b * t)) (exp (-b * t) * -b) t := by simpa using ((hasDerivAt_id t).const_mul (-b)).exp
  refine (((d.const_sub 1).const_mul a).div ((d.const_mul ψ).const_add 1) h).congr_deriv ?_
  unfold infl; rw [← neg_mul]; field_simp; ring

/-! ## The charts -/

lemma exp_half (b t : ℝ) (hb : 0 < b) : exp (b / 2 * t) = cc (b ^ 2 / 4) t + b / 2 * ss (b ^ 2 / 4) t ∧ exp (-(b / 2 * t)) = cc (b ^ 2 / 4) t - b / 2 * ss (b ^ 2 / 4) t := by
  have r : √(b ^ 2 / 4) = b / 2 := by rw [show b ^ 2 / 4 = (b / 2) ^ 2 by ring]; exact sqrt_sq (by positivity)
  have e := root_ss (b ^ 2 / 4) t
  rw [r] at e
  rw [e]; unfold cc; rw [r, cosh_eq, sinh_eq]; constructor <;> ring

/-- The curve of the model as `1 / y ^ 2`, `y` in terms of `C` and `S` from any instant `s`. -/
lemma infl_eq {b ψ s t : ℝ} (hb : 0 < b) (hψ : -1 < ψ) (hs : 0 ≤ s) (ht : s ≤ t) :
    let β := b ^ 2 / 4
    let p := (1 + ψ) * cc β s + b / 2 * (1 - ψ) * ss β s
    let q := (1 + ψ) * (β * ss β s) + b / 2 * (1 - ψ) * cc β s
    0 < p ∧ infl b ψ t = b * (1 + ψ) / (p * cc β (t - s) + q * ss β (t - s)) ^ 2 := by
  intro β p q
  have hβ : 0 ≤ β := by positivity
  have key : ∀ t, exp (b / 2 * t) * (1 + ψ * exp (-(b * t))) = (1 + ψ) * cc β t + b / 2 * (1 - ψ) * ss β t := fun t => by
    have : exp (b / 2 * t) * (1 + ψ * exp (-(b * t))) = exp (b / 2 * t) + ψ * exp (-(b / 2 * t)) := by
      rw [mul_add, mul_one, mul_left_comm, ← exp_add]; ring_nf
    rw [this, (exp_half b t hb).1, (exp_half b t hb).2]; ring
  have hp : p = exp (b / 2 * s) * (1 + ψ * exp (-(b * s))) := (key s).symm
  refine ⟨by rw [hp]; exact mul_pos (exp_pos _) (denom_pos hb hψ hs), ?_⟩
  have e : p * cc β (t - s) + q * ss β (t - s) = exp (b / 2 * t) * (1 + ψ * exp (-(b * t))) := by
    have c := cc_add hβ s (t - s)
    have d := ss_add hβ s (t - s)
    rw [add_sub_cancel] at c d
    rw [key, c, d]; ring
  rw [e]
  have h := (denom_pos hb hψ (hs.trans ht)).ne'
  have x : exp (-(b * t)) = (exp (b / 2 * t) ^ 2)⁻¹ := by rw [exp_neg, ← exp_natCast_mul]; congr 2; push_cast; ring
  unfold infl
  rw [mul_pow]; nth_rw 1 [x]; field_simp

/-- **Theorem 9** of growth.rst, the early chart: every curve with `ψ ≤ 1` is in it. -/
theorem growth_early_chart {b ψ s : ℝ} (hb : 0 < b) (hψ : -1 < ψ) (h1 : ψ ≤ 1) (hs : 0 ≤ s) :
    ∃ τ, 0 ≤ τ ∧ τ * ss (b ^ 2 / 4) s < cc (b ^ 2 / 4) s ∧ ∃ c, 0 < c ∧ ∀ t, s ≤ t → infl b ψ t = c * early s (b ^ 2 / 4) τ t := by
  set β := b ^ 2 / 4 with eβ
  have hβ : 0 ≤ β := by positivity
  have hp := (infl_eq hb hψ hs le_rfl).1
  simp only [← eβ] at hp
  set p := (1 + ψ) * cc β s + b / 2 * (1 - ψ) * ss β s with ep
  set q := (1 + ψ) * (β * ss β s) + b / 2 * (1 - ψ) * cc β s with eq
  have hS := ss_nonneg β hs
  have hC := one_le_cc β s
  have hq : 0 ≤ q := by
    have : 0 ≤ 1 + ψ := by linarith
    have : 0 ≤ 1 - ψ := by linarith
    positivity
  refine ⟨q / p, div_nonneg hq hp.le, ?_, b * (1 + ψ) / p ^ 2, by have h0 : 0 < 1 + ψ := (by linarith); exact div_pos (mul_pos hb h0) (pow_pos hp 2), fun t ht => ?_⟩
  · rw [div_mul_eq_mul_div, div_lt_iff₀ hp]
    have := square hβ s
    have e : cc β s * p - q * ss β s = 1 + ψ := by rw [ep, eq]; linear_combination (1 + ψ) * this
    linarith
  · have e := (infl_eq hb hψ hs ht).2
    simp only [← eβ, ← ep, ← eq] at e
    rw [e]; unfold early yy
    have hu : 0 ≤ t - s := sub_nonneg.2 ht
    have := yy_pos (β := β) (div_nonneg hq hp.le) hu
    unfold yy at this
    have h2 : p * cc β (t - s) + q * ss β (t - s) = p * (cc β (t - s) + q / p * ss β (t - s)) := by field_simp
    rw [h2]; field_simp

/-- Every place of the early chart with `β > 0` before the edge is a curve of the model. -/
theorem growth_early_curve {β τ s : ℝ} (hβ : 0 < β) (hτ : 0 ≤ τ) (hs : 0 ≤ s) (he : τ * ss β s < cc β s) :
    ∃ ψ, -1 < ψ ∧ ∃ c, 0 < c ∧ ∀ t, s ≤ t → early s β τ t = c * infl (2 * √β) ψ t := by
  set k := √β with ek
  have hk : 0 < k := sqrt_pos.2 hβ
  have hb : 0 < 2 * k := by positivity
  have e4 : (2 * k) ^ 2 / 4 = β := by rw [ek, mul_pow, sq_sqrt hβ.le]; ring
  have kk : k ^ 2 = β := sq_sqrt hβ.le
  set P := cc β s - τ * ss β s with eP
  set Q := τ * cc β s - β * ss β s with eQ
  have hP : 0 < P := sub_pos.2 he
  have sq := square hβ.le s
  have fac : (cc β s - k * ss β s) * (cc β s + k * ss β s) = 1 := by linear_combination sq - ss β s ^ 2 * kk
  have hS := ss_nonneg β hs
  have hC := one_le_cc β s
  have hf : 0 < cc β s - k * ss β s := by
    by_contra hn
    have := mul_nonpos_of_nonpos_of_nonneg (not_lt.1 hn) (by positivity : 0 ≤ cc β s + k * ss β s)
    linarith
  have hd : 0 < k * P + Q := by
    have : k * P + Q = (k + τ) * (cc β s - k * ss β s) := by rw [eP, eQ]; linear_combination (ss β s) * kk
    rw [this]; positivity
  have e1 : 1 + (k * P - Q) / (k * P + Q) = 2 * k * P / (k * P + Q) := by field_simp; ring
  have hψ : -1 < (k * P - Q) / (k * P + Q) := by have : 0 < 2 * k * P / (k * P + Q) := by positivity
                                                 linarith
  refine ⟨_, hψ, (k * P + Q) / (2 * k * P) / (2 * k) * (2 * k / (k * P + Q)) ^ 2, by positivity, fun t ht => ?_⟩
  have e := (infl_eq hb hψ hs ht).2
  simp only [e4] at e
  rw [e, e1]
  have h2 : 1 - (k * P - Q) / (k * P + Q) = 2 * Q / (k * P + Q) := by field_simp; ring
  rw [h2]
  have a1 : (2 * k * P / (k * P + Q) * cc β s + 2 * k / 2 * (2 * Q / (k * P + Q)) * ss β s) = 2 * k / (k * P + Q) := by
    have : P * cc β s + Q * ss β s = 1 := by rw [eP, eQ]; linear_combination sq
    field_simp; linear_combination this
  have a2 : (2 * k * P / (k * P + Q) * (β * ss β s) + 2 * k / 2 * (2 * Q / (k * P + Q)) * cc β s) = 2 * k / (k * P + Q) * τ := by
    have : P * (β * ss β s) + Q * cc β s = τ := by rw [eP, eQ]; linear_combination τ * sq
    field_simp; linear_combination this
  rw [a1, a2]
  have hy := yy_pos (β := β) hτ (sub_nonneg.2 ht)
  have : 2 * k / (k * P + Q) * cc β (t - s) + 2 * k / (k * P + Q) * τ * ss β (t - s) = 2 * k / (k * P + Q) * yy β τ (t - s) := by unfold yy; ring
  rw [this]; unfold early
  field_simp

/-- **Theorem 9** of growth.rst, the late chart: a curve with `ψ > 0` is the one with `m = log ψ`. -/
theorem growth_late_chart {b ψ : ℝ} (_ : 0 < b) (hψ : 0 < ψ) (t : ℝ) : infl b ψ t = b * (1 + ψ) * late b (log ψ) t := by
  unfold infl late
  rw [exp_log hψ, exp_neg]
  have := exp_pos (b * t)
  field_simp

/-! ## Lemma 5 -/

/-- `L` of the page. -/
noncomputable def LL (b m t : ℝ) : ℝ := log (exp (b * t) + exp m)

/-- `(e^(b w) - 1) / b`, which is `w` at `b = 0`. -/
noncomputable def ee (b w : ℝ) : ℝ := ∫ y in (0:ℝ)..w, exp (b * y)

lemma ee_mul (b w : ℝ) : b * ee b w = exp (b * w) - 1 := by
  have e := intervalIntegral.mul_integral_comp_mul_left (a := 0) (b := w) (f := exp) b
  unfold ee; rw [e, integral_exp]; simp

lemma ee_eq {b : ℝ} (hb : b ≠ 0) (w : ℝ) : ee b w = (exp (b * w) - 1) / b := by rw [← ee_mul, mul_div_cancel_left₀ _ hb]

lemma ee_pos (b : ℝ) {w : ℝ} (hw : 0 < w) : 0 < ee b w := by
  have c : Continuous fun y => exp (b * y) := by fun_prop
  exact intervalIntegral.intervalIntegral_pos_of_pos (c.intervalIntegrable _ _) (fun y => exp_pos _) hw

lemma ee_slope (b w : ℝ) : HasDerivAt (ee b) (exp (b * w)) w := by
  have c : Continuous fun y => exp (b * y) := by fun_prop
  exact intervalIntegral.integral_hasDerivAt_right (c.intervalIntegrable _ _) (c.stronglyMeasurableAtFilter _ _) c.continuousAt

/-- The log of a sum of exponentials of numbers is convex in them. -/
lemma sum_exp_convex {J : Type*} [Fintype J] [Nonempty J] (x y : J → ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (h : p + q = 1) :
    log (∑ j, exp (p * x j + q * y j)) ≤ p * log (∑ j, exp (x j)) + q * log (∑ j, exp (y j)) := by
  have X : 0 < ∑ j, exp (x j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  have Y : 0 < ∑ j, exp (y j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  have Z : 0 < ∑ j, exp (p * x j + q * y j) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  set A := ∑ j, exp (x j)
  set B := ∑ j, exp (y j)
  rw [log_le_iff_le_exp Z]
  have pt : ∀ j, exp (p * x j + q * y j) ≤ exp (p * log A + q * log B) * (p * (exp (x j) / A) + q * (exp (y j) / B)) := fun j => by
    have c := convexOn_exp.2 (mem_univ (x j - log A)) (mem_univ (y j - log B)) hp hq h
    simp only [smul_eq_mul] at c
    rw [exp_sub, exp_sub, exp_log X, exp_log Y] at c
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left c (exp_pos _).le)
    rw [← exp_add]; ring_nf
  refine (Finset.sum_le_sum fun j _ => pt j).trans (le_of_eq ?_)
  rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_div, ← Finset.sum_div, div_self X.ne', div_self Y.ne', mul_one, mul_one, h, mul_one]

/-- **Lemma 5** of growth.rst: `L` is convex in `(b, m)`. -/
theorem growth_late_convex (t : ℝ) : ConvexOn ℝ univ fun z : ℝ × ℝ => LL z.1 z.2 t := by
  refine ⟨convex_univ, ?_⟩
  rintro ⟨b₁, m₁⟩ - ⟨b₂, m₂⟩ - p q hp hq hpq
  have := sum_exp_convex (J := Bool) (fun j => if j then b₁ * t else m₁) (fun j => if j then b₂ * t else m₂) hp hq hpq
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false] at this
  simp only [LL, smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk]
  rwa [show (p * b₁ + q * b₂) * t = p * (b₁ * t) + q * (b₂ * t) by ring]

/-- **Lemma 5** of growth.rst: the log of `(e^(b w) - 1) / b` is convex in `b`. -/
theorem growth_late_span_convex {w : ℝ} (hw : 0 < w) : ConvexOn ℝ univ fun b => log (ee b w) := by
  have := growth_integral_log_convex (μ := volume.restrict (Ioc 0 w)) (S := univ) (φ := fun b y => b * y) convex_univ (Eventually.of_forall fun y => ?_) (fun b _ => ?_) ?_
  · refine this.congr fun b _ => ?_
    simp only [ee, intervalIntegral.integral_of_le hw.le]
  · exact ((LinearMap.mul ℝ ℝ).flip y).convexOn convex_univ
  · have c : Continuous fun y => exp (b * y) := by fun_prop
    exact (c.integrableOn_Icc (a := 0) (b := w)).mono_set Ioc_subset_Icc_self
  · intro e
    have : volume (Ioc 0 w) = 0 := by rw [← Measure.restrict_apply_univ, e]; rfl
    simp at this; linarith

/-- **Lemma 5** of growth.rst: the rate is `e^(b t - 2 L(t))`. -/
theorem growth_late_rate (b m t : ℝ) : late b m t = exp (b * t - 2 * LL b m t) := by
  have := add_pos (exp_pos (b * t)) (exp_pos m)
  unfold late LL
  rw [exp_sub, show 2 * log (exp (b * t) + exp m) = log ((exp (b * t) + exp m) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity)]

/-- **Lemma 5** of growth.rst, the integral of the rate. -/
theorem growth_late_integral (b m l r : ℝ) : ∫ t in l..r, late b m t = exp (b * l - LL b m l - LL b m r) * ee b (r - l) := by
  have hp : ∀ t, 0 < exp (b * t) + exp m := fun t => add_pos (exp_pos _) (exp_pos _)
  have d : ∀ t ∈ uIcc l r, HasDerivAt (fun t => exp (b * l) * ee b (t - l) / (exp (b * t) + exp m) / (exp (b * l) + exp m)) (late b m t) t := fun t _ => by
    have d1 : HasDerivAt (fun t => ee b (t - l)) (exp (b * (t - l))) t := by simpa using (ee_slope b (t - l)).comp_sub_const t l
    have d2 : HasDerivAt (fun t => exp (b * t) + exp m) (exp (b * t) * b) t := by simpa using (((hasDerivAt_id t).const_mul b).exp).add_const (exp m)
    refine (((d1.const_mul (exp (b * l))).div d2 (hp t).ne').div_const _).congr_deriv ?_
    have e1 : exp (b * l) * exp (b * (t - l)) = exp (b * t) := by rw [← exp_add]; ring_nf
    have e2 : exp (b * l) * (b * ee b (t - l)) = exp (b * t) - exp (b * l) := by rw [ee_mul, mul_sub, e1, mul_one]
    unfold late
    have h1 := (hp t).ne'
    have h2 := (hp l).ne'
    field_simp
    linear_combination (exp (b * t) + exp m) * e1 - exp (b * t) * e2
  have c : Continuous (late b m) := by
    unfold late; exact Continuous.div (g := fun t => (exp (b * t) + exp m) ^ 2) (by fun_prop) (by fun_prop) fun t => (pow_pos (hp t) 2).ne'
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (c.intervalIntegrable _ _)]
  have e0 : ee b (l - l) = 0 := by simp [ee]
  rw [e0]; unfold LL
  rw [exp_sub, exp_sub, exp_log (hp l), exp_log (hp r)]
  have h1 := (hp r).ne'
  have h2 := (hp l).ne'
  field_simp; ring

/-! ## `P` in the charts -/

/-- `P` in terms of a chart's functions: `ln` the linear part, `kn` the function at the times (`log y` or `L`), `sp` that of the lengths (`log S`, or the log of `(e^(b w) - 1) / b`). -/
noncomputable def chartP (D : History ι κ σ) (ln kn sp : ℝ → ℝ) : ℝ :=
  ∑ i, D.w i * (ln (D.x i) - 2 * kn (D.x i)) + ∑ k, D.n k * (ln (D.l k) + sp (D.r k - D.l k) - kn (D.l k) - kn (D.r k)) - D.N * log (∑ j, exp (ln (D.a j) + sp (D.e j - D.a j) - kn (D.a j) - kn (D.e j)))

lemma chart_profile {g ln kn sp : ℝ → ℝ} (hx : ∀ i, g (D.x i) = exp (ln (D.x i) - 2 * kn (D.x i))) (hk : ∀ k, ∫ t in (D.l k)..(D.r k), g t = exp (ln (D.l k) + sp (D.r k - D.l k) - kn (D.l k) - kn (D.r k)))
    (hj : ∀ j, ∫ t in (D.a j)..(D.e j), g t = exp (ln (D.a j) + sp (D.e j - D.a j) - kn (D.a j) - kn (D.e j))) [Nonempty σ] : D.Finite g ∧ profile D g = chartP D ln kn sp := by
  refine ⟨⟨fun i => by rw [hx]; exact exp_pos _, fun k => by rw [hk]; exact exp_pos _, ?_⟩, ?_⟩
  · unfold History.G; exact Finset.sum_pos (fun j _ => by rw [hj]; exact exp_pos _) Finset.univ_nonempty
  · unfold profile chartP History.G; simp only [hx, hk, hj, log_exp]

lemma some_stretch (h : D.Legal) : Nonempty σ := by
  obtain ⟨i | k⟩ := h.some_event
  · exact ⟨(h.x_in i).choose⟩
  · exact ⟨(h.k_in k).choose⟩

/-- The first instant watched, or an earlier one. -/
def From (D : History ι κ σ) (s : ℝ) : Prop := 0 ≤ s ∧ ∀ j, s ≤ D.a j

lemma from_x (h : D.Legal) {s : ℝ} (hs : From D s) (i : ι) : s ≤ D.x i := by obtain ⟨j, h1, -⟩ := h.x_in i; exact (hs.2 j).trans h1
lemma from_l (h : D.Legal) {s : ℝ} (hs : From D s) (k : κ) : s ≤ D.l k := by obtain ⟨j, h1, -⟩ := h.k_in k; exact (hs.2 j).trans h1

/-- The functions of the early chart. -/
noncomputable def earlyP (D : History ι κ σ) (s β τ : ℝ) : ℝ := chartP D (fun _ => 0) (fun t => log (yy β τ (t - s))) fun w => log (ss β w)
/-- The functions of the late chart. -/
noncomputable def lateP (D : History ι κ σ) (b m : ℝ) : ℝ := chartP D (fun t => b * t) (LL b m) fun w => log (ee b w)

/-- `P` in the early chart. -/
theorem early_profile (h : D.Legal) {s β τ : ℝ} (hs : From D s) (hβ : 0 ≤ β) (hτ : 0 ≤ τ) : D.Finite (early s β τ) ∧ profile D (early s β τ) = earlyP D s β τ := by
  have := some_stretch h
  have cell : ∀ l r, s ≤ l → l < r → ∫ t in l..r, early s β τ t = exp (0 + log (ss β (r - l)) - log (yy β τ (l - s)) - log (yy β τ (r - s))) := fun l r h1 h2 => by
    unfold early
    rw [intervalIntegral.integral_comp_sub_right (fun u => 1 / yy β τ u ^ 2) s, growth_curve_integral hβ hτ (sub_nonneg.2 h1) (by linarith)]
    rw [zero_add, exp_sub, exp_sub, exp_log (ss_pos β (by linarith)), exp_log (yy_pos hτ (by linarith)), exp_log (yy_pos hτ (by linarith)), div_div]; ring_nf
  refine chart_profile (fun i => ?_) (fun k => cell _ _ (from_l h hs k) (h.l_lt k)) fun j => cell _ _ (hs.2 j) (h.a_lt j)
  have y := yy_pos (β := β) hτ (sub_nonneg.2 (from_x h hs i))
  unfold early
  rw [zero_sub, exp_neg, show 2 * log (yy β τ (D.x i - s)) = log (yy β τ (D.x i - s) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity), one_div]

/-- `P` in the late chart. -/
theorem late_profile (h : D.Legal) (b m : ℝ) : D.Finite (late b m) ∧ profile D (late b m) = lateP D b m := by
  have := some_stretch h
  have cell : ∀ l r, l < r → ∫ t in l..r, late b m t = exp (b * l + log (ee b (r - l)) - LL b m l - LL b m r) := fun l r h2 => by
    rw [growth_late_integral, show b * l + log (ee b (r - l)) - LL b m l - LL b m r = (b * l - LL b m l - LL b m r) + log (ee b (r - l)) by ring, exp_add _ (log _), exp_log (ee_pos b (by linarith))]
  exact chart_profile (fun i => growth_late_rate _ _ _) (fun k => cell _ _ (h.l_lt k)) fun j => cell _ _ (h.a_lt j)

/-- `P` depends on the rate only over the times from `s` on, and not on a factor. -/
lemma profile_of (h : D.Legal) {s c : ℝ} (hs : From D s) (hc : 0 < c) {f g : ℝ → ℝ} (e : ∀ t, s ≤ t → f t = c * g t) (hg : D.Finite g) : D.Finite f ∧ profile D f = profile D g := by
  have ik : ∀ k, ∫ t in (D.l k)..(D.r k), f t = ∫ t in (D.l k)..(D.r k), c * g t := fun k => intervalIntegral.integral_congr fun t ht => by
    rw [uIcc_of_le (h.l_lt k).le] at ht; exact e t ((from_l h hs k).trans ht.1)
  have ij : ∀ j, ∫ t in (D.a j)..(D.e j), f t = ∫ t in (D.a j)..(D.e j), c * g t := fun j => intervalIntegral.integral_congr fun t ht => by
    rw [uIcc_of_le (h.a_lt j).le] at ht; exact e t ((hs.2 j).trans ht.1)
  have G : D.G f = D.G fun t => c * g t := by unfold History.G; exact Finset.sum_congr rfl fun j _ => ij j
  have G' : D.G f = c * D.G g := by rw [G]; unfold History.G; rw [Finset.mul_sum]; simp only [intervalIntegral.integral_const_mul]
  refine ⟨⟨fun i => by rw [e _ (from_x h hs i)]; exact mul_pos hc (hg.at_x i), fun k => by rw [ik, intervalIntegral.integral_const_mul]; exact mul_pos hc (hg.over_k k), by rw [G']; exact mul_pos hc hg.over_all⟩, ?_⟩
  rw [← growth_profile_scale hg hc]
  unfold profile
  simp only [ik, G, fun i => e _ (from_x h hs i)]

end Surpyval.GrowthInflectionModel

#print axioms Surpyval.GrowthInflectionModel.growth_early_chart
#print axioms Surpyval.GrowthInflectionModel.growth_early_curve
#print axioms Surpyval.GrowthInflectionModel.growth_late_chart
#print axioms Surpyval.GrowthInflectionModel.growth_late_convex
#print axioms Surpyval.GrowthInflectionModel.growth_late_span_convex
#print axioms Surpyval.GrowthInflectionModel.growth_late_rate
#print axioms Surpyval.GrowthInflectionModel.growth_late_integral
