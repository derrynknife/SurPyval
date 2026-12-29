import SurpyvalProofs.MixtureHighestPeakTurn

/-!
# One Weibull as a mixture of two equal parts

Theorem 3 of `docs/proofs/mixture_highest_peak.rst`. `θ = (b, c)`, `z = b y - c`. A row is `c` failures at `y` (`fd = true`) or `c` units last seen running at it.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakEqual

open MixtureHighestPeakTurn

/-- The log density, or the log chance to be running, of one Weibull at `y`. -/
noncomputable def hh (fd : Bool) (y : ℝ) (θ : ℝ × ℝ) : ℝ := if fd then log θ.1 + (θ.1 * y - θ.2) - exp (θ.1 * y - θ.2) else -exp (θ.1 * y - θ.2)

/-- Its first slope in the direction `d`, and the second. -/
noncomputable def h1 (fd : Bool) (y : ℝ) (θ d : ℝ × ℝ) : ℝ :=
  if fd then d.1 / θ.1 + (d.1 * y - d.2) * (1 - exp (θ.1 * y - θ.2)) else -((d.1 * y - d.2) * exp (θ.1 * y - θ.2))
noncomputable def h2 (fd : Bool) (y : ℝ) (θ d : ℝ × ℝ) : ℝ :=
  if fd then -(d.1 ^ 2 / θ.1 ^ 2) - (d.1 * y - d.2) ^ 2 * exp (θ.1 * y - θ.2) else -((d.1 * y - d.2) ^ 2 * exp (θ.1 * y - θ.2))

/-- With a second slope of at least `β` between 0 and `δ` a function is above its tangent at 0 by `β δ² / 2` or more. -/
lemma above_tangent {F F' F'' : ℝ → ℝ} {δ β : ℝ} (h1 : ∀ t ∈ uIcc 0 δ, HasDerivAt F (F' t) t) (h2 : ∀ t ∈ uIcc 0 δ, HasDerivAt F' (F'' t) t)
    (hβ : ∀ t ∈ uIcc 0 δ, β ≤ F'' t) : F 0 + F' 0 * δ + β * δ ^ 2 / 2 ≤ F δ := by
  -- along `u` from 0 to 1
  have hm {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : u * δ ∈ uIcc 0 δ := by
    rcases le_total 0 δ with h | h
    · rw [uIcc_of_le h]; exact ⟨mul_nonneg hu.1 h, mul_le_of_le_one_left h hu.2⟩
    · rw [uIcc_of_ge h]; exact ⟨by nlinarith [hu.2], mul_nonpos_of_nonneg_of_nonpos hu.1 h⟩
  have d (u : ℝ) : HasDerivAt (fun u => u * δ) δ u := by simpa using (hasDerivAt_id' u).mul_const δ
  have g1 {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : HasDerivAt (fun u => F (u * δ)) (F' (u * δ) * δ) u := (h1 _ (hm hu)).comp u (d u)
  have g2 {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : HasDerivAt (fun u => F' (u * δ) * δ) (F'' (u * δ) * δ * δ) u := ((h2 _ (hm hu)).comp u (d u)).mul_const δ
  have m1 : MonotoneOn (fun u => F' (u * δ) * δ - β * δ ^ 2 * u) (Icc 0 1) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) (f' := fun u => F'' (u * δ) * δ * δ - β * δ ^ 2 * 1)
      (fun u hu => ((g2 hu).sub ((hasDerivAt_id' u).const_mul _)).continuousAt.continuousWithinAt)
      (fun u hu => ((g2 (interior_subset hu)).sub ((hasDerivAt_id' u).const_mul _)).hasDerivWithinAt) fun u hu => ?_
    have := mul_le_mul_of_nonneg_right (hβ _ (hm (interior_subset hu))) (sq_nonneg δ)
    linarith
  have m2 : MonotoneOn (fun u => F (u * δ) - F' 0 * δ * u - β * δ ^ 2 * (u ^ 2 / 2)) (Icc 0 1) := by
    have g3 {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : HasDerivAt (fun u => F (u * δ) - F' 0 * δ * u - β * δ ^ 2 * (u ^ 2 / 2)) (F' (u * δ) * δ - F' 0 * δ - β * δ ^ 2 * u) u := by
      have h3 : HasDerivAt (fun u : ℝ => u ^ 2 / 2) u u := ((hasDerivAt_pow 2 u).div_const 2).congr_deriv (by push_cast; ring)
      exact (((g1 hu).sub ((hasDerivAt_id' u).const_mul (F' 0 * δ))).sub (h3.const_mul _)).congr_deriv (by ring)
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) (fun u hu => (g3 hu).continuousAt.continuousWithinAt)
      (fun u hu => (g3 (interior_subset hu)).hasDerivWithinAt) fun u hu => ?_
    have hu' := interior_subset hu
    have := m1 (left_mem_Icc.mpr zero_le_one) hu' hu'.1
    simp only [zero_mul, mul_zero, sub_zero] at this
    linarith
  have := m2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only [zero_mul, mul_zero, sub_zero, one_mul, mul_one, one_pow, zero_pow two_ne_zero, zero_div] at this
  linarith

/-- They are those of the parts elsewhere on the page, `c = a b`. -/
lemma hh_is {a b : ℝ} (hb : 0 < b) (y : ℝ) : exp (hh true y (b, a * b)) = dens a b y ∧ exp (hh false y (b, a * b)) = surv a b y := by
  have e : b * y - a * b = zz a b y := by unfold zz; ring
  constructor
  · simp only [hh, ite_true, e, dens]; rw [add_sub_assoc, exp_add, exp_log hb]
  · simp only [hh, Bool.false_eq_true, ite_false, e, surv]

lemma line_slopes (fd : Bool) (y : ℝ) (θ d : ℝ × ℝ) {s : ℝ} (hb : 0 < (θ + s • d).1) :
    HasDerivAt (fun s : ℝ => hh fd y (θ + s • d)) (h1 fd y (θ + s • d) d) s ∧ HasDerivAt (fun s : ℝ => h1 fd y (θ + s • d) d) (h2 fd y (θ + s • d) d) s := by
  have db : HasDerivAt (fun s : ℝ => (θ + s • d).1) d.1 s := by simpa using ((hasDerivAt_id' s).mul_const d.1).const_add θ.1
  have dc : HasDerivAt (fun s : ℝ => (θ + s • d).2) d.2 s := by simpa using ((hasDerivAt_id' s).mul_const d.2).const_add θ.2
  have dz : HasDerivAt (fun s : ℝ => (θ + s • d).1 * y - (θ + s • d).2) (d.1 * y - d.2) s := (db.mul_const y).sub dc
  cases fd with
  | true =>
    simp only [hh, h1, h2, ite_true]
    refine ⟨(((db.log hb.ne').add dz).sub dz.exp).congr_deriv (by ring), ?_⟩
    exact (((hasDerivAt_const s d.1).div db hb.ne').add ((dz.exp.const_sub 1).const_mul (d.1 * y - d.2))).congr_deriv (by ring)
  | false =>
    simp only [hh, h1, h2, Bool.false_eq_true, ite_false]
    exact ⟨dz.exp.neg.congr_deriv (by ring), ((dz.exp.const_mul (d.1 * y - d.2)).neg).congr_deriv (by ring)⟩

variable {ι : Type*} [Fintype ι] {fd : ι → Bool} {y c : ι → ℝ}

/-- The log-likelihood of one Weibull, and of two with the weights `w` and `1 - w`. -/
noncomputable def lik1 (fd : ι → Bool) (y c : ι → ℝ) (θ : ℝ × ℝ) : ℝ := ∑ i, c i * hh (fd i) (y i) θ
noncomputable def lik2 (fd : ι → Bool) (y c : ι → ℝ) (q : ℝ × (ℝ × ℝ) × (ℝ × ℝ)) : ℝ :=
  ∑ i, c i * log (q.1 * exp (hh (fd i) (y i) q.2.1) + (1 - q.1) * exp (hh (fd i) (y i) q.2.2))

/-- `Q` of the page as a matrix, `∑ (∇h ∇h' + ∇²h)`, and its form `δ' Q δ`. -/
noncomputable def form (fd : ι → Bool) (y c : ι → ℝ) (θ d : ℝ × ℝ) : ℝ := ∑ i, c i * (h1 (fd i) (y i) θ d ^ 2 + h2 (fd i) (y i) θ d)
noncomputable def mixed (fd : ι → Bool) (y c : ι → ℝ) (θ : ℝ × ℝ) : ℝ :=
  ∑ i, c i * (h1 (fd i) (y i) θ (1, 0) * h1 (fd i) (y i) θ (0, 1) + y i * exp (θ.1 * y i - θ.2))
noncomputable def Qm (fd : ι → Bool) (y c : ι → ℝ) (θ : ℝ × ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![form fd y c θ (1, 0), mixed fd y c θ; mixed fd y c θ, form fd y c θ (0, 1)]

lemma row_form (fd : Bool) (y : ℝ) (θ d : ℝ × ℝ) : h1 fd y θ d ^ 2 + h2 fd y θ d = d.1 ^ 2 * (h1 fd y θ (1, 0) ^ 2 + h2 fd y θ (1, 0)) +
    2 * (d.1 * d.2) * (h1 fd y θ (1, 0) * h1 fd y θ (0, 1) + y * exp (θ.1 * y - θ.2)) + d.2 ^ 2 * (h1 fd y θ (0, 1) ^ 2 + h2 fd y θ (0, 1)) := by
  cases fd <;> simp only [h1, h2, ite_true, ite_false, Bool.false_eq_true] <;> ring

/-- `form` is the quadratic form of `Q`. -/
lemma form_is (θ d : ℝ × ℝ) : form fd y c θ d = d.1 ^ 2 * form fd y c θ (1, 0) + 2 * (d.1 * d.2) * mixed fd y c θ + d.2 ^ 2 * form fd y c θ (0, 1) := by
  unfold form mixed
  simp only [Finset.mul_sum]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [row_form]; ring

/-- An eigenvalue above 0 gives a direction in which the form is above 0; if every eigenvalue is below 0 the form is below 0 in every direction. -/
lemma eigen_form (θ : ℝ × ℝ) : ((∃ (lam : ℝ) (v : Fin 2 → ℝ), v ≠ 0 ∧ (Qm fd y c θ).mulVec v = lam • v ∧ 0 < lam) → ∃ d, 0 < form fd y c θ d) ∧
    ((∀ (lam : ℝ) (v : Fin 2 → ℝ), v ≠ 0 → (Qm fd y c θ).mulVec v = lam • v → lam < 0) → ∀ d, d ≠ 0 → form fd y c θ d < 0) := by
  set p := form fd y c θ (1, 0) with hp
  set q := mixed fd y c θ with hq
  set r := form fd y c θ (0, 1) with hr
  have mv (v : Fin 2 → ℝ) : (Qm fd y c θ).mulVec v = ![p * v 0 + q * v 1, q * v 0 + r * v 1] := by
    ext i; fin_cases i <;> simp [Qm, Matrix.mulVec, dotProduct, Fin.sum_univ_two, ← hp, ← hq, ← hr]
  constructor
  · rintro ⟨lam, v, hv, e, hl⟩
    refine ⟨(v 0, v 1), ?_⟩
    rw [mv] at e
    have e0 := congrFun e 0
    have e1 := congrFun e 1
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Pi.smul_apply, smul_eq_mul] at e0 e1
    rw [form_is, ← hp, ← hq, ← hr]
    have h : 0 < v 0 ^ 2 + v 1 ^ 2 := by
      by_contra hc
      push Not at hc
      have a := sq_nonneg (v 0); have b := sq_nonneg (v 1)
      have a0 : v 0 = 0 := pow_eq_zero_iff two_ne_zero |>.mp (by linarith)
      have b0 : v 1 = 0 := pow_eq_zero_iff two_ne_zero |>.mp (by linarith)
      exact hv (by ext i; fin_cases i <;> simp [a0, b0])
    have : v 0 ^ 2 * p + 2 * (v 0 * v 1) * q + v 1 ^ 2 * r = lam * (v 0 ^ 2 + v 1 ^ 2) := by linear_combination v 0 * e0 + v 1 * e1
    simp only; rw [this]; exact mul_pos hl h
  · intro H d hd
    -- the larger eigenvalue
    set R := √((p - r) ^ 2 + 4 * q ^ 2) with hR
    have R0 : 0 ≤ R := sqrt_nonneg _
    have R2 : R ^ 2 = (p - r) ^ 2 + 4 * q ^ 2 := sq_sqrt (by positivity)
    set lam := (p + r + R) / 2 with hlam
    have root : (lam - p) * (lam - r) = q ^ 2 := by simp only [hlam]; nlinarith
    have lp : 0 ≤ lam - p := by
      have : |p - r| ≤ R := abs_le_of_sq_le_sq (by rw [R2]; nlinarith [sq_nonneg q]) R0
      have := (abs_le.mp this).2; simp only [hlam]; linarith
    have lr : 0 ≤ lam - r := by
      have : |p - r| ≤ R := abs_le_of_sq_le_sq (by rw [R2]; nlinarith [sq_nonneg q]) R0
      have := (abs_le.mp this).1; simp only [hlam]; linarith
    have neg : lam < 0 := by
      by_cases hc : lam - p = 0 ∧ q = 0
      · refine H lam ![1, 0] (fun h => by have := congrFun h 0; simp at this) ?_
        rw [mv]; ext i; fin_cases i
        · simp; linarith [hc.1]
        · simp [hc.2]
      · refine H lam ![q, lam - p] (fun h => hc ⟨by have := congrFun h 1; simpa using this, by have := congrFun h 0; simpa using this⟩) ?_
        rw [mv]; ext i; fin_cases i
        · simp; ring
        · simp; nlinarith
    rw [form_is, ← hp, ← hq, ← hr]
    have hd2 : 0 < d.1 ^ 2 + d.2 ^ 2 := by
      by_contra hc
      push Not at hc
      have a := sq_nonneg d.1; have b := sq_nonneg d.2
      exact hd (Prod.ext (pow_eq_zero_iff two_ne_zero |>.mp (by linarith)) (pow_eq_zero_iff two_ne_zero |>.mp (by linarith)))
    have le : d.1 ^ 2 * p + 2 * (d.1 * d.2) * q + d.2 ^ 2 * r ≤ lam * (d.1 ^ 2 + d.2 ^ 2) := by
      -- `(lam - p) d₁² - 2 q d₁ d₂ + (lam - r) d₂² ≥ 0`
      have s1 := mul_self_sqrt lp
      have s2 := mul_self_sqrt lr
      have s3 : √(lam - p) * √(lam - r) = |q| := by rw [← sqrt_mul lp, root, sqrt_sq_eq_abs]
      have g := sq_nonneg (√(lam - p) * |d.1| - √(lam - r) * |d.2|)
      have e : (√(lam - p) * |d.1| - √(lam - r) * |d.2|) ^ 2 = (lam - p) * d.1 ^ 2 - 2 * (|q| * (|d.1| * |d.2|)) + (lam - r) * d.2 ^ 2 := by
        rw [← s3]
        have a1 := sq_abs d.1; have a2 := sq_abs d.2
        calc _ = (√(lam - p) * √(lam - p)) * |d.1| ^ 2 - 2 * (√(lam - p) * √(lam - r) * (|d.1| * |d.2|)) + (√(lam - r) * √(lam - r)) * |d.2| ^ 2 := by ring
          _ = _ := by rw [s1, s2, a1, a2]
      rw [e] at g
      have ab : q * (d.1 * d.2) ≤ |q| * (|d.1| * |d.2|) := by rw [← abs_mul, ← abs_mul]; exact le_abs_self _
      nlinarith
    exact le.trans_lt (mul_neg_of_neg_of_pos neg hd2)

/-- Two equal parts are one Weibull, at every weight. -/
lemma lik2_equal (w : ℝ) (θ : ℝ × ℝ) : lik2 fd y c (w, θ, θ) = lik1 fd y c θ := by
  unfold lik2 lik1
  refine Finset.sum_congr rfl fun i _ => ?_
  have : w * exp (hh (fd i) (y i) θ) + (1 - w) * exp (hh (fd i) (y i) θ) = exp (hh (fd i) (y i) θ) := by ring
  simp only; rw [this, log_exp]

/-- A slope of 0 and a second slope above 0: higher places next to it. -/
lemma rises_second {G G1 : ℝ → ℝ} {k : ℝ} (d : ∀ᶠ s in 𝓝 0, HasDerivAt G (G1 s) s) (z : G1 0 = 0) (d2 : HasDerivAt G1 k 0) (hk : 0 < k) : ∀ᶠ s in 𝓝[>] (0 : ℝ), G 0 < G s := by
  have t := ((hasDerivAt_iff_tendsto_slope.mp d2).eventually (lt_mem_nhds hk)).filter_mono (nhdsGT_le_nhdsNE 0)
  obtain ⟨e, he, hs⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (t.and (d.filter_mono nhdsWithin_le_nhds))
  have he : (0 : ℝ) < e := he
  filter_upwards [Ioo_mem_nhdsGT he] with s hs'
  have up : StrictMonoOn G (Icc 0 s) := by
    have dd (u : ℝ) (hu : u ∈ Icc 0 s) : HasDerivAt G (G1 u) u := by
      rcases hu.1.eq_or_lt with h | h
      · rw [← h]; exact d.self_of_nhds
      · exact (hs ⟨h, hu.2.trans_lt hs'.2⟩).2
    refine strictMonoOn_of_hasDerivWithinAt_pos (convex_Icc _ _) (fun u hu => (dd u hu).continuousAt.continuousWithinAt) (fun u hu => (dd u (interior_subset hu)).hasDerivWithinAt) fun u hu => ?_
    rw [interior_Icc] at hu
    have := (hs ⟨hu.1, hu.2.trans hs'.2⟩).1
    simp only [slope_def_field, z, sub_zero] at this
    exact (div_pos_iff_of_pos_right hu.1).mp this
  exact up (left_mem_Icc.mpr hs'.1.le) (right_mem_Icc.mpr hs'.1.le) hs'.1

/-- Two logs that move: the slope and the second slope of the log of their mixture. -/
lemma two_slopes {w s A1 B1 A2 B2 : ℝ} {A B A' B' : ℝ → ℝ} (hw0 : 0 < w) (hw1 : w < 1) (a : HasDerivAt A A1 s) (b : HasDerivAt B B1 s) :
    HasDerivAt (fun s => log (w * exp (A s) + (1 - w) * exp (B s))) ((w * exp (A s) * A1 + (1 - w) * exp (B s) * B1) / (w * exp (A s) + (1 - w) * exp (B s))) s ∧
      (A' s = A1 → B' s = B1 → HasDerivAt A' A2 s → HasDerivAt B' B2 s → A s = B s → w * A1 + (1 - w) * B1 = 0 →
        HasDerivAt (fun s => (w * exp (A s) * A' s + (1 - w) * exp (B s) * B' s) / (w * exp (A s) + (1 - w) * exp (B s))) (w * (A1 ^ 2 + A2) + (1 - w) * (B1 ^ 2 + B2)) s) := by
  have hw1' : 0 < 1 - w := by linarith
  have p : 0 < w * exp (A s) + (1 - w) * exp (B s) := by positivity
  have d : HasDerivAt (fun s => w * exp (A s) + (1 - w) * exp (B s)) (w * exp (A s) * A1 + (1 - w) * exp (B s) * B1) s :=
    ((a.exp.const_mul w).add (b.exp.const_mul (1 - w))).congr_deriv (by ring)
  refine ⟨d.log p.ne', fun eA eB a2 b2 hAB h0 => ?_⟩
  have num : HasDerivAt (fun s => w * exp (A s) * A' s + (1 - w) * exp (B s) * B' s) (w * exp (A s) * (A1 ^ 2 + A2) + (1 - w) * exp (B s) * (B1 ^ 2 + B2)) s :=
    (((a.exp.const_mul w).mul a2).add ((b.exp.const_mul (1 - w)).mul b2)).congr_deriv (by rw [eA, eB]; ring)
  refine (num.div d p.ne').congr_deriv ?_
  rw [eA, eB, ← hAB]
  have e0 : w * exp (A s) * A1 + (1 - w) * exp (A s) * B1 = 0 := by linear_combination exp (A s) * h0
  have e1 : w * exp (A s) + (1 - w) * exp (A s) = exp (A s) := by ring
  rw [e0, e1, mul_zero, sub_zero]
  have := exp_pos (A s)
  field_simp

/-- **Theorem 3** of mixture_highest_peak.rst, the first half: where `Q` has an eigenvalue above 0 there are mixtures of two parts, as near to the point `(w, θ̂, θ̂)` as one likes, that are better; so it
is no local maximum. -/
theorem better_mixtures (θ : ℝ × ℝ) (hb : 0 < θ.1) {w : ℝ} (hw0 : 0 < w) (hw1 : w < 1)
    (hQ : ∃ (lam : ℝ) (v : Fin 2 → ℝ), v ≠ 0 ∧ (Qm fd y c θ).mulVec v = lam • v ∧ 0 < lam) :
    (∃ᶠ q in 𝓝 ((w, θ, θ) : ℝ × (ℝ × ℝ) × (ℝ × ℝ)), q.1 = w ∧ lik2 fd y c (w, θ, θ) < lik2 fd y c q) ∧ ¬IsLocalMax (lik2 fd y c) (w, θ, θ) := by
  obtain ⟨d, hd⟩ := (eigen_form θ).1 hQ
  set u := (1 - w) • d with hu
  set v := (-w) • d with hv
  have small (e : ℝ × ℝ) : ∀ᶠ s : ℝ in 𝓝 0, 0 < (θ + s • e).1 := by
    have : Continuous fun s : ℝ => (θ + s • e).1 := by fun_prop
    exact (this.tendsto 0).eventually (lt_mem_nhds (by simpa using hb))
  have z0 (e : ℝ × ℝ) : θ + (0 : ℝ) • e = θ := by simp
  have lin1 (fd : Bool) (y : ℝ) (a : ℝ) : h1 fd y θ (a • d) = a * h1 fd y θ d := by cases fd <;> simp only [h1, ite_true, ite_false, Bool.false_eq_true, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] <;> ring
  have lin2 (fd : Bool) (y : ℝ) (a : ℝ) : h2 fd y θ (a • d) = a ^ 2 * h2 fd y θ d := by cases fd <;> simp only [h2, ite_true, ite_false, Bool.false_eq_true, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] <;> ring
  have key : ∀ᶠ s in 𝓝[>] (0 : ℝ), lik2 fd y c (w, θ + (0 : ℝ) • u, θ + (0 : ℝ) • v) < lik2 fd y c (w, θ + s • u, θ + s • v) := by
    refine rises_second (G := fun s => lik2 fd y c (w, θ + s • u, θ + s • v))
      (G1 := fun s => ∑ i, c i * ((w * exp (hh (fd i) (y i) (θ + s • u)) * h1 (fd i) (y i) (θ + s • u) u + (1 - w) * exp (hh (fd i) (y i) (θ + s • v)) * h1 (fd i) (y i) (θ + s • v) v) /
        (w * exp (hh (fd i) (y i) (θ + s • u)) + (1 - w) * exp (hh (fd i) (y i) (θ + s • v)))))
      (k := w * (1 - w) * form fd y c θ d) ?_ ?_ ?_ (mul_pos (mul_pos hw0 (by linarith)) hd)
    · filter_upwards [small u, small v] with s hs1 hs2
      exact HasDerivAt.fun_sum fun i _ => ((two_slopes (A2 := 0) (B2 := 0) (A' := fun _ => 0) (B' := fun _ => 0) hw0 hw1 (line_slopes (fd i) (y i) θ u hs1).1 (line_slopes (fd i) (y i) θ v hs2).1).1).const_mul (c i)
    · refine Finset.sum_eq_zero fun i _ => ?_
      rw [z0, z0, hu, hv, lin1, lin1]
      have : w * exp (hh (fd i) (y i) θ) * ((1 - w) * h1 (fd i) (y i) θ d) + (1 - w) * exp (hh (fd i) (y i) θ) * (-w * h1 (fd i) (y i) θ d) = 0 := by ring
      rw [this, zero_div, mul_zero]
    · have row (i : ι) := ((two_slopes (A' := fun s => h1 (fd i) (y i) (θ + s • u) u) (B' := fun s => h1 (fd i) (y i) (θ + s • v) v) hw0 hw1
        (line_slopes (fd i) (y i) θ u (s := 0) (by simpa using hb)).1 (line_slopes (fd i) (y i) θ v (s := 0) (by simpa using hb)).1).2 rfl rfl
        (line_slopes (fd i) (y i) θ u (s := 0) (by simpa using hb)).2 (line_slopes (fd i) (y i) θ v (s := 0) (by simpa using hb)).2 (by rw [z0, z0])
        (by rw [z0, z0, hu, hv, lin1, lin1]; ring)).const_mul (c i)
      refine (HasDerivAt.fun_sum fun i _ => row i).congr_deriv ?_
      unfold form
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [z0, z0, hu, hv, lin1, lin1, lin2, lin2]; ring
  rw [z0, z0] at key
  have t : Tendsto (fun s : ℝ => ((w, θ + s • u, θ + s • v) : ℝ × (ℝ × ℝ) × (ℝ × ℝ))) (𝓝[>] 0) (𝓝 (w, θ, θ)) := by
    have : Continuous fun s : ℝ => ((w, θ + s • u, θ + s • v) : ℝ × (ℝ × ℝ) × (ℝ × ℝ)) := by fun_prop
    have := this.tendsto 0
    rw [z0, z0] at this
    exact this.mono_left nhdsWithin_le_nhds
  have fr : ∃ᶠ q in 𝓝 ((w, θ, θ) : ℝ × (ℝ × ℝ) × (ℝ × ℝ)), q.1 = w ∧ lik2 fd y c (w, θ, θ) < lik2 fd y c q := t.frequently ((key.mono fun s hs => ⟨rfl, hs⟩).frequently)
  refine ⟨fr, fun hm => ?_⟩
  obtain ⟨q, h, h'⟩ := (fr.and_eventually hm).exists
  exact absurd h.2 (not_lt.mpr h')

/-- The log-likelihood of one Weibull is concave. -/
lemma lik1_concave (hc : ∀ i, 0 ≤ c i) : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1} (lik1 fd y c) := by
  have hD : Convex ℝ {θ : ℝ × ℝ | 0 < θ.1} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)
  have row (fd : Bool) (y : ℝ) : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1} (hh fd y) := by
    let z : ℝ × ℝ →ₗ[ℝ] ℝ := y • LinearMap.fst ℝ ℝ ℝ - LinearMap.snd ℝ ℝ ℝ
    have hz (θ : ℝ × ℝ) : z θ = θ.1 * y - θ.2 := by simp [z]; ring
    have e : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1} fun θ => -exp (z θ) := (convexOn_exp.comp_linearMap z).neg.subset (subset_univ _) hD
    cases fd with
    | false => exact e.congr fun θ _ => by simp [hh, hz]
    | true =>
      have l : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1} fun θ => log θ.1 := (strictConcaveOn_log_Ioi.concaveOn.comp_linearMap (LinearMap.fst ℝ ℝ ℝ)).subset (fun θ hθ => hθ) hD
      exact ((l.add (z.concaveOn hD)).add e).congr fun θ _ => by simp [hh, hz]; ring
  refine ⟨hD, fun a ha b hb s t hs ht hst => ?_⟩
  unfold lik1
  simp only [smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have := mul_le_mul_of_nonneg_left ((row (fd i) (y i)).2 ha hb hs ht hst) (hc i)
  simp only [smul_eq_mul] at this
  linarith

/-- **Theorem 3** of mixture_highest_peak.rst, its first sentence: `θ̂` is the best fit of one Weibull. If `Q` there has an eigenvalue above 0, no point of the line of two equal parts with `0 < w < 1` is a local maximum. -/
theorem equal_parts_no_peak (hc : ∀ i, 0 ≤ c i) {best : ℝ × ℝ} (h0 : 0 < best.1) (hbest : ∀ θ : ℝ × ℝ, 0 < θ.1 → θ ≠ best → lik1 fd y c θ < lik1 fd y c best)
    (hQ : ∃ (lam : ℝ) (v : Fin 2 → ℝ), v ≠ 0 ∧ (Qm fd y c best).mulVec v = lam • v ∧ 0 < lam) {w : ℝ} (hw0 : 0 < w) (hw1 : w < 1) (θ : ℝ × ℝ) (hθ : 0 < θ.1) :
    ¬IsLocalMax (lik2 fd y c) (w, θ, θ) := by
  intro hm
  -- moving both parts together, `θ` is the best single Weibull
  have t : Tendsto (fun θ' : ℝ × ℝ => ((w, θ', θ') : ℝ × (ℝ × ℝ) × (ℝ × ℝ))) (𝓝 θ) (𝓝 (w, θ, θ)) := (by fun_prop : Continuous fun θ' : ℝ × ℝ => ((w, θ', θ') : ℝ × (ℝ × ℝ) × (ℝ × ℝ))).tendsto θ
  have h1 : IsLocalMax (lik1 fd y c) θ := by
    filter_upwards [t.eventually hm] with θ' h
    rwa [lik2_equal, lik2_equal] at h
  have h2 := IsMaxOn.of_isLocalMaxOn_of_concaveOn (s := {θ : ℝ × ℝ | 0 < θ.1}) hθ (h1.filter_mono nhdsWithin_le_nhds) (lik1_concave hc) h0
  have h2 : lik1 fd y c best ≤ lik1 fd y c θ := h2
  have e : θ = best := by by_contra hne; exact absurd (hbest θ hθ hne) (not_lt.mpr h2)
  subst e
  exact (better_mixtures θ hθ hw0 hw1 hQ).2 hm

/-! ## The second half -/

/-- What bounds the second slope of `∑ w_k e^(h(θ_k) - h(θ))` on the way out from the middle. -/
noncomputable def ker (fd : ι → Bool) (y c : ι → ℝ) (θ θ' d : ℝ × ℝ) : ℝ := ∑ i, c i * (exp (hh (fd i) (y i) θ' - hh (fd i) (y i) θ) * (h1 (fd i) (y i) θ' d ^ 2 + h2 (fd i) (y i) θ' d))

lemma row_cont (fd : Bool) (y : ℝ) (d : ℝ × ℝ) {θ : ℝ × ℝ} (hθ : 0 < θ.1) : ContinuousAt (hh fd y) θ ∧ ContinuousAt (fun θ => h1 fd y θ d) θ ∧ ContinuousAt (fun θ => h2 fd y θ d) θ := by
  have z : ContinuousAt (fun θ : ℝ × ℝ => exp (θ.1 * y - θ.2)) θ := by fun_prop
  have f : ContinuousAt (fun θ : ℝ × ℝ => θ.1) θ := continuousAt_fst
  cases fd with
  | true =>
    simp only [h1, h2, ite_true]
    exact ⟨((f.log hθ.ne').add (by fun_prop)).sub z, (continuousAt_const.div f hθ.ne').add (continuousAt_const.mul (continuousAt_const.sub z)),
      ((continuousAt_const.div (f.pow 2) (pow_ne_zero 2 hθ.ne')).neg).sub (continuousAt_const.mul z)⟩
  | false =>
    simp only [h1, h2, Bool.false_eq_true, ite_false]
    exact ⟨z.neg, (continuousAt_const.mul z).neg, (continuousAt_const.mul z).neg⟩

lemma ker_cont (d : ℝ × ℝ) {θ : ℝ × ℝ} (hθ : 0 < θ.1) : ContinuousAt (fun p : (ℝ × ℝ) × (ℝ × ℝ) => ker fd y c p.1 p.2 d) (θ, θ) := by
  refine tendsto_finsetSum _ fun i _ => ?_
  obtain ⟨a, b, e⟩ := row_cont (fd i) (y i) d hθ
  have f1 : ContinuousAt (Prod.fst : (ℝ × ℝ) × (ℝ × ℝ) → ℝ × ℝ) (θ, θ) := continuousAt_fst
  have f2 : ContinuousAt (Prod.snd : (ℝ × ℝ) × (ℝ × ℝ) → ℝ × ℝ) (θ, θ) := continuousAt_snd
  have a1 := ContinuousAt.comp (g := hh (fd i) (y i)) (f := Prod.fst) (x := ((θ, θ) : (ℝ × ℝ) × (ℝ × ℝ))) a f1
  have a2 := ContinuousAt.comp (g := hh (fd i) (y i)) (f := Prod.snd) (x := ((θ, θ) : (ℝ × ℝ) × (ℝ × ℝ))) a f2
  have b2 := ContinuousAt.comp (g := fun θ => h1 (fd i) (y i) θ d) (f := Prod.snd) (x := ((θ, θ) : (ℝ × ℝ) × (ℝ × ℝ))) b f2
  have e2 := ContinuousAt.comp (g := fun θ => h2 (fd i) (y i) θ d) (f := Prod.snd) (x := ((θ, θ) : (ℝ × ℝ) × (ℝ × ℝ))) e f2
  exact (continuousAt_const.mul ((a2.sub a1).rexp.mul ((b2.pow 2).add e2))).tendsto

/-- Near `(θ̂, θ̂)` it is not above 0 in any direction, if the form of `Q` is below 0 in every one. -/
lemma ker_nonpos {best : ℝ × ℝ} (h0 : 0 < best.1) (hneg : ∀ d, d ≠ 0 → form fd y c best d < 0) : ∀ᶠ p : (ℝ × ℝ) × (ℝ × ℝ) in 𝓝 (best, best), ∀ d, ker fd y c p.1 p.2 d ≤ 0 := by
  have at0 (d : ℝ × ℝ) : ker fd y c best best d = form fd y c best d := by simp [ker, form]
  -- as a form in `d`: three numbers do
  set P := fun p : (ℝ × ℝ) × (ℝ × ℝ) => ker fd y c p.1 p.2 (1, 0)
  set R := fun p : (ℝ × ℝ) × (ℝ × ℝ) => ker fd y c p.1 p.2 (0, 1)
  set S := fun p : (ℝ × ℝ) × (ℝ × ℝ) => (ker fd y c p.1 p.2 (1, 1) - P p - R p) / 2
  have quad (p : (ℝ × ℝ) × (ℝ × ℝ)) (d : ℝ × ℝ) : ker fd y c p.1 p.2 d = d.1 ^ 2 * P p + 2 * (d.1 * d.2) * S p + d.2 ^ 2 * R p := by
    simp only [P, R, S, ker]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.sum_div, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [row_form _ _ p.2 d, row_form _ _ p.2 (1, 1)]; ring
  have cP : ContinuousAt P (best, best) := ker_cont _ h0
  have cR : ContinuousAt R (best, best) := ker_cont _ h0
  have cS : ContinuousAt S (best, best) := (((ker_cont _ h0).sub cP).sub cR).div_const 2
  have P0 : P (best, best) < 0 := by simp only [P]; rw [at0]; exact hneg _ (by simp)
  have disc : 0 < P (best, best) * R (best, best) - S (best, best) ^ 2 := by
    have h := hneg (-S (best, best), P (best, best)) (fun h => P0.ne (congrArg Prod.snd h))
    rw [← at0, quad (best, best)] at h
    simp only at h
    have e : (-S (best, best)) ^ 2 * P (best, best) + 2 * (-S (best, best) * P (best, best)) * S (best, best) + P (best, best) ^ 2 * R (best, best) =
      P (best, best) * (P (best, best) * R (best, best) - S (best, best) ^ 2) := by ring
    rw [e] at h
    by_contra hc
    have := mul_nonneg_of_nonpos_of_nonpos P0.le (not_lt.mp hc)
    linarith
  filter_upwards [cP.eventually (gt_mem_nhds P0), ((cP.mul cR).sub (cS.pow 2)).eventually (lt_mem_nhds disc)] with p h1 h2 d
  rw [quad]
  -- `P (P d₁² + 2 S d₁ d₂ + R d₂²) = (P d₁ + S d₂)² + (P R - S²) d₂² ≥ 0`
  have h2 : 0 < P p * R p - S p ^ 2 := h2
  have e : P p * (d.1 ^ 2 * P p + 2 * (d.1 * d.2) * S p + d.2 ^ 2 * R p) = (P p * d.1 + S p * d.2) ^ 2 + (P p * R p - S p ^ 2) * d.2 ^ 2 := by ring
  by_contra hc
  push Not at hc
  have := mul_neg_of_neg_of_pos h1 hc
  rw [e] at this
  have := add_nonneg (sq_nonneg (P p * d.1 + S p * d.2)) (mul_nonneg h2.le (sq_nonneg d.2))
  linarith

/-- **Theorem 3** of mixture_highest_peak.rst, its last sentence: if both eigenvalues of `Q` at the best single Weibull are below 0, every point of the line of two equal parts there with `0 < w < 1` is a local maximum. -/
theorem equal_parts_peak (hc : ∀ i, 0 ≤ c i) {best : ℝ × ℝ} (h0 : 0 < best.1) (hbest : ∀ θ : ℝ × ℝ, 0 < θ.1 → lik1 fd y c θ ≤ lik1 fd y c best)
    (hQ : ∀ (lam : ℝ) (v : Fin 2 → ℝ), v ≠ 0 → (Qm fd y c best).mulVec v = lam • v → lam < 0) {w : ℝ} (hw0 : 0 < w) (hw1 : w < 1) : IsLocalMax (lik2 fd y c) (w, best, best) := by
  have near := (ker_nonpos h0 ((eigen_form best).2 hQ)).and ((continuous_snd.fst.tendsto (best, best)).eventually (lt_mem_nhds h0))
  obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.mp near
  -- both parts within `r` of the best
  have o : ∀ᶠ q : ℝ × (ℝ × ℝ) × (ℝ × ℝ) in 𝓝 (w, best, best), 0 < q.1 ∧ q.1 < 1 ∧ q.2.1 ∈ Metric.ball best r ∧ q.2.2 ∈ Metric.ball best r := by
    have a1 : Tendsto (fun q : ℝ × (ℝ × ℝ) × (ℝ × ℝ) => q.1) (𝓝 (w, best, best)) (𝓝 w) := continuous_fst.tendsto _
    have a2 : Tendsto (fun q : ℝ × (ℝ × ℝ) × (ℝ × ℝ) => q.2.1) (𝓝 (w, best, best)) (𝓝 best) := continuous_snd.fst.tendsto _
    have a3 : Tendsto (fun q : ℝ × (ℝ × ℝ) × (ℝ × ℝ) => q.2.2) (𝓝 (w, best, best)) (𝓝 best) := continuous_snd.snd.tendsto _
    filter_upwards [a1.eventually (lt_mem_nhds hw0), a1.eventually (gt_mem_nhds hw1), a2.eventually (Metric.ball_mem_nhds best hr), a3.eventually (Metric.ball_mem_nhds best hr)] with q h1 h2 h3 h4
    exact ⟨h1, h2, h3, h4⟩
  filter_upwards [o] with q hq
  obtain ⟨w', θ₁, θ₂⟩ := q
  obtain ⟨g0, g1, b1, b2⟩ := hq
  have g0 : 0 < w' := g0
  have g1 : w' < 1 := g1
  have g1' : 0 < 1 - w' := by linarith
  have b1 : θ₁ ∈ Metric.ball best r := b1
  have b2 : θ₂ ∈ Metric.ball best r := b2
  rw [lik2_equal]
  have cb := convex_ball best r
  set θ := w' • θ₁ + (1 - w') • θ₂ with hθ
  have bθ : θ ∈ Metric.ball best r := cb b1 b2 g0.le g1'.le (by ring)
  have use {a b : ℝ × ℝ} (ha : a ∈ Metric.ball best r) (hb : b ∈ Metric.ball best r) : (∀ d, ker fd y c a b d ≤ 0) ∧ 0 < b.1 := by
    have := hball (show dist ((a, b) : (ℝ × ℝ) × (ℝ × ℝ)) (best, best) < r by rw [Prod.dist_eq]; exact max_lt ha hb)
    exact this
  have θ0 : 0 < θ.1 := (use bθ bθ).2
  refine le_trans ?_ (hbest θ θ0)
  -- the two ways out from the middle
  set d₁ := θ₁ - θ with hd₁
  set d₂ := θ₂ - θ with hd₂
  have way {p : ℝ × ℝ} (hp : p ∈ Metric.ball best r) {s : ℝ} (hs : s ∈ uIcc (0 : ℝ) 1) : θ + s • (p - θ) ∈ Metric.ball best r := by
    rw [uIcc_of_le zero_le_one] at hs
    have := cb bθ hp (sub_nonneg.mpr hs.2) hs.1 (by ring)
    have e : (1 - s) • θ + s • p = θ + s • (p - θ) := by rw [smul_sub, sub_smul, one_smul]; abel
    rwa [e] at this
  have mid : w' • d₁ + (1 - w') • d₂ = 0 := by
    simp only [hd₁, hd₂, smul_sub]
    have : w' • θ + (1 - w') • θ = θ := by rw [← add_smul]; simp
    calc _ = (w' • θ₁ + (1 - w') • θ₂) - (w' • θ + (1 - w') • θ) := by abel
      _ = 0 := by rw [this, ← hθ, sub_self]
  -- `K s = ∑ c ∑ w e^(h(θ + s d) - h(θ))` bends down, with the slope 0 at 0
  set K := fun s : ℝ => ∑ i, c i * (w' * exp (hh (fd i) (y i) (θ + s • d₁) - hh (fd i) (y i) θ) + (1 - w') * exp (hh (fd i) (y i) (θ + s • d₂) - hh (fd i) (y i) θ)) with hK
  set K1 := fun s : ℝ => ∑ i, c i * (w' * (exp (hh (fd i) (y i) (θ + s • d₁) - hh (fd i) (y i) θ) * h1 (fd i) (y i) (θ + s • d₁) d₁) +
    (1 - w') * (exp (hh (fd i) (y i) (θ + s • d₂) - hh (fd i) (y i) θ) * h1 (fd i) (y i) (θ + s • d₂) d₂)) with hK1
  set K2 := fun s : ℝ => w' * ker fd y c θ (θ + s • d₁) d₁ + (1 - w') * ker fd y c θ (θ + s • d₂) d₂ with hK2
  have e1 (i : ι) (d : ℝ × ℝ) {s : ℝ} (hs : 0 < (θ + s • d).1) : HasDerivAt (fun s : ℝ => exp (hh (fd i) (y i) (θ + s • d) - hh (fd i) (y i) θ))
      (exp (hh (fd i) (y i) (θ + s • d) - hh (fd i) (y i) θ) * h1 (fd i) (y i) (θ + s • d) d) s := ((line_slopes (fd i) (y i) θ d hs).1.sub_const _).exp
  have e2 (i : ι) (d : ℝ × ℝ) {s : ℝ} (hs : 0 < (θ + s • d).1) : HasDerivAt (fun s : ℝ => exp (hh (fd i) (y i) (θ + s • d) - hh (fd i) (y i) θ) * h1 (fd i) (y i) (θ + s • d) d)
      (exp (hh (fd i) (y i) (θ + s • d) - hh (fd i) (y i) θ) * (h1 (fd i) (y i) (θ + s • d) d ^ 2 + h2 (fd i) (y i) (θ + s • d) d)) s :=
    ((e1 i d hs).mul (line_slopes (fd i) (y i) θ d hs).2).congr_deriv (by ring)
  have D1 (s : ℝ) (hs : s ∈ uIcc (0 : ℝ) 1) : HasDerivAt K (K1 s) s := HasDerivAt.fun_sum fun i _ =>
    (((e1 i d₁ (use bθ (way b1 hs)).2).const_mul w').add ((e1 i d₂ (use bθ (way b2 hs)).2).const_mul (1 - w'))).const_mul (c i)
  have D2 (s : ℝ) (hs : s ∈ uIcc (0 : ℝ) 1) : HasDerivAt K1 (K2 s) s := by
    refine (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => (((e2 i d₁ (use bθ (way b1 hs)).2).const_mul w').add ((e2 i d₂ (use bθ (way b2 hs)).2).const_mul (1 - w'))).const_mul (c i)).congr_deriv ?_
    simp only [hK2, ker, Finset.mul_sum]
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have T := above_tangent (F := fun s => -K s) (F' := fun s => -K1 s) (F'' := fun s => -K2 s) (δ := 1) (β := 0) (fun s hs => (D1 s hs).neg) (fun s hs => (D2 s hs).neg) fun s hs => by
    have a1 := mul_nonpos_of_nonneg_of_nonpos g0.le ((use bθ (way b1 hs)).1 d₁)
    have a2 := mul_nonpos_of_nonneg_of_nonpos g1'.le ((use bθ (way b2 hs)).1 d₂)
    simp only [hK2]; linarith
  have K10 : K1 0 = 0 := by
    simp only [hK1, zero_smul, add_zero, sub_self, exp_zero, one_mul]
    refine Finset.sum_eq_zero fun i _ => ?_
    have m1 : w' * d₁.1 + (1 - w') * d₂.1 = 0 := by simpa using congrArg Prod.fst mid
    have m2 : w' * d₁.2 + (1 - w') * d₂.2 = 0 := by simpa using congrArg Prod.snd mid
    have : w' * h1 (fd i) (y i) θ d₁ + (1 - w') * h1 (fd i) (y i) θ d₂ = 0 := by
      cases fd i <;> simp only [h1, ite_true, ite_false, Bool.false_eq_true]
      · linear_combination (-(y i * exp (θ.1 * y i - θ.2))) * m1 + exp (θ.1 * y i - θ.2) * m2
      · linear_combination (1 / θ.1 + y i * (1 - exp (θ.1 * y i - θ.2))) * m1 - (1 - exp (θ.1 * y i - θ.2)) * m2
    rw [this, mul_zero]
  have K0 : K 0 = ∑ i, c i := by
    simp only [hK, zero_smul, add_zero, sub_self, exp_zero, mul_one]
    exact Finset.sum_congr rfl fun i _ => by ring
  have K1' : K 1 ≤ ∑ i, c i := by rw [← K0]; simp only [K10, neg_zero, zero_mul, add_zero, zero_div] at T; linarith
  -- `log u ≤ u - 1`
  have ends (p : ℝ × ℝ) : θ + (1 : ℝ) • (p - θ) = p := by rw [one_smul, add_sub_cancel]
  have diff : lik2 fd y c (w', θ₁, θ₂) - lik1 fd y c θ ≤ K 1 - ∑ i, c i := by
    unfold lik2 lik1
    simp only [hK, hd₁, hd₂, ends]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    set H := hh (fd i) (y i) θ
    set X := w' * exp (hh (fd i) (y i) θ₁ - H) + (1 - w') * exp (hh (fd i) (y i) θ₂ - H) with hX
    have X0 : 0 < X := by positivity
    have e : w' * exp (hh (fd i) (y i) θ₁) + (1 - w') * exp (hh (fd i) (y i) θ₂) = exp H * X := by
      rw [hX, exp_sub, exp_sub]; have := exp_pos H; field_simp
    rw [e, log_mul (exp_pos H).ne' X0.ne', log_exp]
    have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos X0) (hc i)
    linarith
  linarith

end Surpyval.MixtureHighestPeakEqual

#print axioms Surpyval.MixtureHighestPeakEqual.better_mixtures
#print axioms Surpyval.MixtureHighestPeakEqual.equal_parts_no_peak
#print axioms Surpyval.MixtureHighestPeakEqual.equal_parts_peak
