import Mathlib

/-!
# Two clocks with late entry: a ceiling over a rectangle of the share and the shape

`docs/proofs/equivalence_ageing.rst`, Theorem 14: a Weibull, failures at known ages and units still running, each from its own entry on, and no covariates.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceLateEntry

/-- The combined age of the readings `(h, s)` at the share `t` of the second clock, and its log. -/
def age (u : ℝ × ℝ) (t : ℝ) : ℝ := (1 - t) * u.1 + t * u.2
noncomputable def logAge (u : ℝ × ℝ) (t : ℝ) : ℝ := log (age u t)

/-- The tangent of the log age at the share `m`, and its chord from `t₀` to `t₁`. -/
noncomputable def tangent (u : ℝ × ℝ) (m t : ℝ) : ℝ := logAge u m + (u.2 - u.1) / age u m * (t - m)
noncomputable def chord (u : ℝ × ℝ) (t0 t1 t : ℝ) : ℝ := logAge u t0 + (logAge u t1 - logAge u t0) / (t1 - t0) * (t - t0)

/-- The surface through the four corners of a function that is straight in each variable alone. -/
noncomputable def surface (E : ℝ → ℝ → ℝ) (t0 t1 b0 b1 t b : ℝ) : ℝ :=
  (t1 - t) / (t1 - t0) * ((b1 - b) / (b1 - b0) * E t0 b0 + (b - b0) / (b1 - b0) * E t0 b1) +
    (t - t0) / (t1 - t0) * ((b1 - b) / (b1 - b0) * E t1 b0 + (b - b0) / (b1 - b0) * E t1 b1)

section

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- The data: the readings of each unit, whether it failed there (1) or was still running (0), its weight; the readings and weights at the entries. -/
structure Data (ι κ : Type*) where
  u : ι → ℝ × ℝ
  failed : ι → ℝ
  n : ι → ℝ
  entry : κ → ℝ × ℝ
  m : κ → ℝ

variable (D : Data ι κ)

/-- The weight of the failures. -/
def Data.N : ℝ := ∑ i, D.n i * D.failed i

/-- `W`: the sum of `age ^ β` over the units, less that over the entries. -/
noncomputable def Data.W (t b : ℝ) : ℝ := ∑ i, D.n i * exp (b * logAge (D.u i) t) - ∑ j, D.m j * exp (b * logAge (D.entry j) t)

/-- The log-likelihood with the scale `exp (a / β)`, `C` a term without parameters: a failure adds `log β + W - e^W` at `W = β log T - a` (Lemma 1 of the page), a unit running
`-e^W`, an entry `+e^W`. -/
noncomputable def Data.ell (C t b a : ℝ) : ℝ :=
  ∑ i, D.n i * (D.failed i * (log b + (b * logAge (D.u i) t - a)) - exp (b * logAge (D.u i) t - a)) + ∑ j, D.m j * exp (b * logAge (D.entry j) t - a) + C

/-- `P`, the page's. -/
noncomputable def Data.P (C t b : ℝ) : ℝ := D.N * log b + b * ∑ i, D.n i * D.failed i * logAge (D.u i) t + C - D.N * log (D.W t b)

lemma ell_eq (C t b a : ℝ) : D.ell C t b a = D.N * log b + b * (∑ i, D.n i * D.failed i * logAge (D.u i) t) + C - D.N * a - exp (-a) * D.W t b := by
  have e : ∀ v : ℝ, exp (v - a) = exp (-a) * exp v := fun v => by rw [← exp_add]; congr 1; ring
  simp only [Data.ell, Data.N, Data.W, e, mul_sub, Finset.mul_sum, Finset.sum_mul, Finset.sum_sub_distrib]
  have e1 : ∀ i, D.n i * (D.failed i * (log b + (b * logAge (D.u i) t - a))) =
      D.n i * D.failed i * log b + b * (D.n i * D.failed i * logAge (D.u i) t) - D.n i * D.failed i * a := fun i => by ring
  simp only [e1, Finset.sum_sub_distrib, Finset.sum_add_distrib]
  have e2 : ∀ i, D.n i * (exp (-a) * exp (b * logAge (D.u i) t)) = exp (-a) * (D.n i * exp (b * logAge (D.u i) t)) := fun i => by ring
  have e3 : ∀ j, D.m j * (exp (-a) * exp (b * logAge (D.entry j) t)) = exp (-a) * (D.m j * exp (b * logAge (D.entry j) t)) := fun j => by ring
  simp only [e2, e3]
  ring

/-- **Theorem 14** of equivalence_ageing.rst, its first statement: at its best scale the log-likelihood is `P` and a constant. -/
theorem late_entry_best_scale {C t b : ℝ} (hN : 0 < D.N) (hW : 0 < D.W t b) :
    (∀ a, D.ell C t b a ≤ D.P C t b + (D.N * log D.N - D.N)) ∧ D.ell C t b (log (D.W t b / D.N)) = D.P C t b + (D.N * log D.N - D.N) := by
  constructor
  · intro a
    rw [ell_eq, Data.P]
    have h : log (exp (-a) * D.W t b / D.N) ≤ exp (-a) * D.W t b / D.N - 1 := log_le_sub_one_of_pos (by positivity)
    rw [log_div (by positivity) hN.ne', log_mul (exp_pos _).ne' hW.ne', log_exp] at h
    have h2 := mul_le_mul_of_nonneg_left h hN.le
    have h3 : D.N * (exp (-a) * D.W t b / D.N - 1) = exp (-a) * D.W t b - D.N := by field_simp
    linarith
  · rw [ell_eq, Data.P, exp_neg, exp_log (by positivity), log_div hW.ne' hN.ne']
    field_simp; ring

/-! ## The rectangle -/

variable {D} {t0 t1 b0 b1 : ℝ}

/-- `U` of the page's proof: what is above the terms before the log of `W`. `bm` is the middle shape, `tm` the place of the tangents. -/
noncomputable def Data.U (D : Data ι κ) (C tm bm t b : ℝ) : ℝ :=
  D.N * (log bm + (b - bm) / bm) + b * (∑ i, D.n i * D.failed i * tangent (D.u i) tm t) + C

/-- `V`: what is below `W`. `c i` is the value of `β y i` at the middle. -/
noncomputable def Data.V (D : Data ι κ) (t0 t1 b0 b1 tm : ℝ) (c : ι → ℝ) (t b : ℝ) : ℝ :=
  ∑ i, D.n i * (exp (c i) * (1 + b * chord (D.u i) t0 t1 t - c i)) -
    ∑ j, D.m j * surface (fun t b => exp (b * tangent (D.entry j) tm t)) t0 t1 b0 b1 t b

/-- Straight in each variable alone. -/
def Straight (f : ℝ → ℝ → ℝ) : Prop := ∃ k0 k1 k2 k3 : ℝ, ∀ t b, f t b = k0 + k1 * t + k2 * b + k3 * t * b

lemma Straight.add {f g : ℝ → ℝ → ℝ} (hf : Straight f) (hg : Straight g) : Straight fun t b => f t b + g t b := by
  obtain ⟨a0, a1, a2, a3, h⟩ := hf; obtain ⟨c0, c1, c2, c3, h'⟩ := hg
  exact ⟨a0 + c0, a1 + c1, a2 + c2, a3 + c3, fun t b => by simp only [h, h']; ring⟩
lemma Straight.smul {f : ℝ → ℝ → ℝ} (hf : Straight f) (k : ℝ) : Straight fun t b => k * f t b := by
  obtain ⟨a0, a1, a2, a3, h⟩ := hf
  exact ⟨k * a0, k * a1, k * a2, k * a3, fun t b => by simp only [h]; ring⟩
lemma Straight.sum {β : Type*} (s : Finset β) {f : β → ℝ → ℝ → ℝ} (hf : ∀ i ∈ s, Straight (f i)) : Straight fun t b => ∑ i ∈ s, f i t b := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨0, 0, 0, 0, fun t b => by simp⟩
  | insert i s hi ih =>
    have := (hf i (Finset.mem_insert_self i s)).add (ih fun j hj => hf j (Finset.mem_insert_of_mem hj))
    exact (by simpa only [Finset.sum_insert hi] using this)
/-- A line in the first variable times the second. -/
lemma straight_line (k c d : ℝ) : Straight fun t b => k + b * (c + d * t) := ⟨k, 0, c, d, fun t b => by ring⟩

lemma straight_surface (E : ℝ → ℝ → ℝ) (t0 t1 b0 b1 : ℝ) : Straight (surface E t0 t1 b0 b1) := by
  refine ⟨t1 / (t1 - t0) * (b1 / (b1 - b0) * E t0 b0 - b0 / (b1 - b0) * E t0 b1) - t0 / (t1 - t0) * (b1 / (b1 - b0) * E t1 b0 - b0 / (b1 - b0) * E t1 b1),
    -1 / (t1 - t0) * (b1 / (b1 - b0) * E t0 b0 - b0 / (b1 - b0) * E t0 b1) + 1 / (t1 - t0) * (b1 / (b1 - b0) * E t1 b0 - b0 / (b1 - b0) * E t1 b1),
    t1 / (t1 - t0) * (-1 / (b1 - b0) * E t0 b0 + 1 / (b1 - b0) * E t0 b1) - t0 / (t1 - t0) * (-1 / (b1 - b0) * E t1 b0 + 1 / (b1 - b0) * E t1 b1),
    -1 / (t1 - t0) * (-1 / (b1 - b0) * E t0 b0 + 1 / (b1 - b0) * E t0 b1) + 1 / (t1 - t0) * (-1 / (b1 - b0) * E t1 b0 + 1 / (b1 - b0) * E t1 b1), fun t b => ?_⟩
  unfold surface; ring

/-- What bends up in each variable alone is highest at a corner: `U - N log V`, both straight in each, `V` above 0 at the corners. -/
lemma highest_at_corner {U V : ℝ → ℝ → ℝ} (hU : Straight U) (hV : Straight V) {N : ℝ} (hN : 0 ≤ N) (ht : t0 ≤ t1) (hb : b0 ≤ b1)
    (v00 : 0 < V t0 b0) (v01 : 0 < V t0 b1) (v10 : 0 < V t1 b0) (v11 : 0 < V t1 b1) {t b : ℝ} (hti : t ∈ Icc t0 t1) (hbi : b ∈ Icc b0 b1) :
    0 < V t b ∧ U t b - N * log (V t b) ≤ max (max (U t0 b0 - N * log (V t0 b0)) (U t0 b1 - N * log (V t0 b1)))
      (max (U t1 b0 - N * log (V t1 b0)) (U t1 b1 - N * log (V t1 b1))) := by
  -- in one variable
  have one : ∀ (u0 u1 v0 v1 x0 x1 x : ℝ), x0 ≤ x1 → x ∈ Icc x0 x1 → 0 < v0 + v1 * x0 → 0 < v0 + v1 * x1 →
      0 < v0 + v1 * x ∧ u0 + u1 * x - N * log (v0 + v1 * x) ≤ max (u0 + u1 * x0 - N * log (v0 + v1 * x0)) (u0 + u1 * x1 - N * log (v0 + v1 * x1)) := by
    intro u0 u1 v0 v1 x0 x1 x h hx p0 p1
    have pos : ∀ y ∈ Icc x0 x1, 0 < v0 + v1 * y := fun y hy => by
      rcases le_total 0 v1 with hv | hv
      · have := mul_le_mul_of_nonneg_left hy.1 hv; linarith
      · have := mul_le_mul_of_nonpos_left hy.2 hv; linarith
    refine ⟨pos x hx, ?_⟩
    have conv : ConvexOn ℝ (Icc x0 x1) fun y => u0 + u1 * y - N * log (v0 + v1 * y) := by
      refine ⟨convex_Icc _ _, fun y hy z hz a c ha hc hac => ?_⟩
      have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (pos y hy)) (mem_Ioi.2 (pos z hz)) ha hc hac
      simp only [smul_eq_mul] at h1 ⊢
      have e : a * (v0 + v1 * y) + c * (v0 + v1 * z) = v0 + v1 * (a * y + c * z) := by
        have : c = 1 - a := by linarith
        subst this; ring
      rw [e] at h1
      have h2 := mul_le_mul_of_nonneg_left h1 hN
      have h3 : u0 = a * u0 + c * u0 := by rw [← add_mul, hac, one_mul]
      nlinarith
    exact conv.le_max_of_mem_Icc (left_mem_Icc.2 h) (right_mem_Icc.2 h) hx
  obtain ⟨a0, a1, a2, a3, eU⟩ := hU
  obtain ⟨c0, c1, c2, c3, eV⟩ := hV
  have eU' : ∀ t b, U t b = (a0 + a1 * t) + (a2 + a3 * t) * b := fun t b => by rw [eU]; ring
  have eV' : ∀ t b, V t b = (c0 + c1 * t) + (c2 + c3 * t) * b := fun t b => by rw [eV]; ring
  have eU'' : ∀ t b, U t b = (a0 + a2 * b) + (a1 + a3 * b) * t := fun t b => by rw [eU]; ring
  have eV'' : ∀ t b, V t b = (c0 + c2 * b) + (c1 + c3 * b) * t := fun t b => by rw [eV]; ring
  have l0 := one (a0 + a1 * t0) (a2 + a3 * t0) (c0 + c1 * t0) (c2 + c3 * t0) b0 b1 b hb hbi (by rw [← eV']; exact v00) (by rw [← eV']; exact v01)
  have l1 := one (a0 + a1 * t1) (a2 + a3 * t1) (c0 + c1 * t1) (c2 + c3 * t1) b0 b1 b hb hbi (by rw [← eV']; exact v10) (by rw [← eV']; exact v11)
  simp only [← eU', ← eV'] at l0 l1
  have l := one (a0 + a2 * b) (a1 + a3 * b) (c0 + c2 * b) (c1 + c3 * b) t0 t1 t ht hti (by rw [← eV'']; exact l0.1) (by rw [← eV'']; exact l1.1)
  simp only [← eU'', ← eV''] at l
  exact ⟨l.1, l.2.trans (max_le_max l0.2 l1.2)⟩

lemma tangent_above {u : ℝ × ℝ} {m t : ℝ} (hm : 0 < age u m) (ht : 0 < age u t) : logAge u t ≤ tangent u m t := by
  have h : log (age u t / age u m) ≤ age u t / age u m - 1 := log_le_sub_one_of_pos (by positivity)
  rw [log_div ht.ne' hm.ne'] at h
  have e : age u t / age u m - 1 = (u.2 - u.1) / age u m * (t - m) := by
    rw [div_sub_one hm.ne', div_mul_eq_mul_div]; congr 1; unfold age; ring
  rw [e] at h
  unfold tangent logAge; linarith

lemma chord_below {u : ℝ × ℝ} {t : ℝ} (h : t0 < t1) (h0 : 0 < age u t0) (h1 : 0 < age u t1) (ht : t ∈ Icc t0 t1) : chord u t0 t1 t ≤ logAge u t := by
  have hd : 0 < t1 - t0 := sub_pos.2 h
  have k := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 h0) (mem_Ioi.2 h1)
    (div_nonneg (sub_nonneg.2 ht.2) hd.le) (div_nonneg (sub_nonneg.2 ht.1) hd.le) (show (t1 - t) / (t1 - t0) + (t - t0) / (t1 - t0) = 1 by field_simp; ring)
  simp only [smul_eq_mul] at k
  have e : (t1 - t) / (t1 - t0) * age u t0 + (t - t0) / (t1 - t0) * age u t1 = age u t := by unfold age; field_simp; ring
  rw [e] at k
  refine le_trans (le_of_eq ?_) k
  unfold chord logAge; field_simp; ring

/-- What bends up in each variable alone is below the surface. -/
lemma below_surface {k c t b : ℝ} (h : t0 < t1) (hb : b0 < b1) (ht : t ∈ Icc t0 t1) (hbi : b ∈ Icc b0 b1) :
    exp (b * (c + k * t)) ≤ surface (fun t b => exp (b * (c + k * t))) t0 t1 b0 b1 t b := by
  have hd : 0 < t1 - t0 := sub_pos.2 h
  have hdb : 0 < b1 - b0 := sub_pos.2 hb
  have p0 : 0 ≤ (t1 - t) / (t1 - t0) := div_nonneg (sub_nonneg.2 ht.2) hd.le
  have p1 : 0 ≤ (t - t0) / (t1 - t0) := div_nonneg (sub_nonneg.2 ht.1) hd.le
  have q0 : 0 ≤ (b1 - b) / (b1 - b0) := div_nonneg (sub_nonneg.2 hbi.2) hdb.le
  have q1 : 0 ≤ (b - b0) / (b1 - b0) := div_nonneg (sub_nonneg.2 hbi.1) hdb.le
  have side : ∀ t', exp (b * (c + k * t')) ≤ (b1 - b) / (b1 - b0) * exp (b0 * (c + k * t')) + (b - b0) / (b1 - b0) * exp (b1 * (c + k * t')) := fun t' => by
    have := convexOn_exp.2 (mem_univ (b0 * (c + k * t'))) (mem_univ (b1 * (c + k * t'))) q0 q1 (by field_simp; ring)
    simp only [smul_eq_mul] at this
    rwa [show (b1 - b) / (b1 - b0) * (b0 * (c + k * t')) + (b - b0) / (b1 - b0) * (b1 * (c + k * t')) = b * (c + k * t') by field_simp; ring] at this
  have across := convexOn_exp.2 (mem_univ (b * (c + k * t0))) (mem_univ (b * (c + k * t1))) p0 p1 (by field_simp; ring)
  simp only [smul_eq_mul] at across
  rw [show (t1 - t) / (t1 - t0) * (b * (c + k * t0)) + (t - t0) / (t1 - t0) * (b * (c + k * t1)) = b * (c + k * t) by field_simp; ring] at across
  refine across.trans ?_
  unfold surface
  gcongr
  · exact side t0
  · exact side t1

/-- **Theorem 14** of equivalence_ageing.rst with a known term `C` that moves with `t`, as that of a power rate does: on the rectangle it is replaced by a straight line that is not below it. The rest is as in `late_entry_rectangle`. -/
theorem late_entry_rectangle_known (hn : ∀ i, 0 ≤ D.n i) (hf : ∀ i, 0 ≤ D.failed i) (hm : ∀ j, 0 ≤ D.m j) (ht : t0 < t1) (hb0 : 0 < b0) (hb : b0 < b1)
    (hu : ∀ i, ∀ t ∈ Icc t0 t1, 0 < age (D.u i) t) (he : ∀ j, ∀ t ∈ Icc t0 t1, 0 < age (D.entry j) t) {tm bm : ℝ} (htm : tm ∈ Icc t0 t1) (hbm : 0 < bm)
    (c : ι → ℝ) {C : ℝ → ℝ} (l0 l1 : ℝ) (hC : ∀ t ∈ Icc t0 t1, C t ≤ l0 + l1 * t) {Q : ℝ → ℝ → ℝ} (hQ : Q = fun t b => D.U (l0 + l1 * t) tm bm t b - D.N * log (D.V t0 t1 b0 b1 tm c t b))
    (v00 : 0 < D.V t0 t1 b0 b1 tm c t0 b0) (v01 : 0 < D.V t0 t1 b0 b1 tm c t0 b1) (v10 : 0 < D.V t0 t1 b0 b1 tm c t1 b0) (v11 : 0 < D.V t0 t1 b0 b1 tm c t1 b1)
    {t b : ℝ} (hti : t ∈ Icc t0 t1) (hbi : b ∈ Icc b0 b1) : D.P (C t) t b ≤ max (max (Q t0 b0) (Q t0 b1)) (max (Q t1 b0) (Q t1 b1)) := by
  have hN : 0 ≤ D.N := Finset.sum_nonneg fun i _ => mul_nonneg (hn i) (hf i)
  have hbp : 0 < b := hb0.trans_le hbi.1
  have line : ∀ (u : ℝ × ℝ) (t : ℝ), tangent u tm t = (logAge u tm - (u.2 - u.1) / age u tm * tm) + (u.2 - u.1) / age u tm * t := fun u t => by unfold tangent; ring
  have cline : ∀ (u : ℝ × ℝ) (t : ℝ), chord u t0 t1 t = (logAge u t0 - (logAge u t1 - logAge u t0) / (t1 - t0) * t0) + (logAge u t1 - logAge u t0) / (t1 - t0) * t := fun u t => by
    unfold chord; ring
  have sU : Straight (fun t b => D.U (l0 + l1 * t) tm bm t b) := by
    have h1 : Straight fun t b => D.N * (log bm + (b - bm) / bm) + (l0 + l1 * t) := ⟨D.N * (log bm - 1) + l0, l1, D.N / bm, 0, fun t b => by field_simp; ring⟩
    have h2 : Straight fun t b => ∑ i, (D.n i * D.failed i) * (0 + b * ((logAge (D.u i) tm - ((D.u i).2 - (D.u i).1) / age (D.u i) tm * tm) + ((D.u i).2 - (D.u i).1) / age (D.u i) tm * t)) :=
      Straight.sum _ fun i _ => (straight_line 0 _ _).smul _
    obtain ⟨k0, k1, k2, k3, h⟩ := h1.add h2
    refine ⟨k0, k1, k2, k3, fun t b => ?_⟩
    rw [← h t b]
    simp only [Data.U, line, zero_add]
    rw [Finset.mul_sum]
    have : ∀ i, b * (D.n i * D.failed i * ((logAge (D.u i) tm - ((D.u i).2 - (D.u i).1) / age (D.u i) tm * tm) + ((D.u i).2 - (D.u i).1) / age (D.u i) tm * t)) =
        D.n i * D.failed i * (b * ((logAge (D.u i) tm - ((D.u i).2 - (D.u i).1) / age (D.u i) tm * tm) + ((D.u i).2 - (D.u i).1) / age (D.u i) tm * t)) := fun i => by ring
    simp only [this]; ring
  have sV : Straight (D.V t0 t1 b0 b1 tm c) := by
    have h1 : Straight fun t b => ∑ i, (D.n i * exp (c i)) * ((1 - c i) + b * ((logAge (D.u i) t0 - (logAge (D.u i) t1 - logAge (D.u i) t0) / (t1 - t0) * t0) + (logAge (D.u i) t1 - logAge (D.u i) t0) / (t1 - t0) * t)) :=
      Straight.sum _ fun i _ => (straight_line _ _ _).smul _
    have h2 : Straight fun t b => ∑ j, (-D.m j) * surface (fun t b => exp (b * tangent (D.entry j) tm t)) t0 t1 b0 b1 t b :=
      Straight.sum _ fun j _ => (straight_surface _ _ _ _ _).smul _
    obtain ⟨k0, k1, k2, k3, h⟩ := h1.add h2
    refine ⟨k0, k1, k2, k3, fun t b => ?_⟩
    rw [← h t b, Data.V, sub_eq_add_neg, ← Finset.sum_neg_distrib]
    congr 1
    · exact Finset.sum_congr rfl fun i _ => by rw [cline]; ring
    · exact Finset.sum_congr rfl fun j _ => by ring
  obtain ⟨hV, hle⟩ := highest_at_corner sU sV hN ht.le hb.le v00 v01 v10 v11 hti hbi
  -- `W` is not below `V`
  have hWV : D.V t0 t1 b0 b1 tm c t b ≤ D.W t b := by
    unfold Data.V Data.W
    refine sub_le_sub (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hn i)) (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (hm j))
    · have h1 := chord_below ht (hu i t0 (left_mem_Icc.2 ht.le)) (hu i t1 (right_mem_Icc.2 ht.le)) hti
      have h2 := mul_le_mul_of_nonneg_left h1 hbp.le
      calc exp (c i) * (1 + b * chord (D.u i) t0 t1 t - c i) ≤ exp (c i) * exp (b * logAge (D.u i) t - c i) := by
            gcongr; linarith [add_one_le_exp (b * logAge (D.u i) t - c i)]
        _ = _ := by rw [← exp_add]; congr 1; ring
    · have h1 := tangent_above (he j tm htm) (he j t hti)
      have h2 := below_surface (k := ((D.entry j).2 - (D.entry j).1) / age (D.entry j) tm)
        (c := logAge (D.entry j) tm - ((D.entry j).2 - (D.entry j).1) / age (D.entry j) tm * tm) ht hb hti hbi
      simp only [← line] at h2
      exact (exp_le_exp.2 (mul_le_mul_of_nonneg_left h1 hbp.le)).trans h2
  -- and the rest is not above `U`
  have hU : D.N * log b + b * ∑ i, D.n i * D.failed i * logAge (D.u i) t + C t ≤ D.U (l0 + l1 * t) tm bm t b := by
    have hCt := hC t hti
    unfold Data.U
    have h1 : log b ≤ log bm + (b - bm) / bm := by
      have : log (b / bm) ≤ b / bm - 1 := log_le_sub_one_of_pos (by positivity)
      rw [log_div hbp.ne' hbm.ne'] at this
      have e : (b - bm) / bm = b / bm - 1 := by field_simp
      linarith
    gcongr with i _
    · exact mul_nonneg (hn i) (hf i)
    · exact tangent_above (hu i tm htm) (hu i t hti)
  have hlog : D.N * log (D.V t0 t1 b0 b1 tm c t b) ≤ D.N * log (D.W t b) := by gcongr
  subst hQ
  refine le_trans ?_ hle
  unfold Data.P; linarith


/-- **Theorem 14** of equivalence_ageing.rst: a ceiling of `P` on a rectangle of the share `t` and the shape `β`. The page takes the tangents' place `tm` and the shape `bm` in the middle, and for `c i` the value of `β y i` there; any do. If the `V` so got is above
0 at the four corners, the largest of the four values of `U - N log V` is a ceiling for `P`. -/
theorem late_entry_rectangle (hn : ∀ i, 0 ≤ D.n i) (hf : ∀ i, 0 ≤ D.failed i) (hm : ∀ j, 0 ≤ D.m j) (ht : t0 < t1) (hb0 : 0 < b0) (hb : b0 < b1)
    (hu : ∀ i, ∀ t ∈ Icc t0 t1, 0 < age (D.u i) t) (he : ∀ j, ∀ t ∈ Icc t0 t1, 0 < age (D.entry j) t) {tm bm : ℝ} (htm : tm ∈ Icc t0 t1) (hbm : 0 < bm)
    (c : ι → ℝ) (C : ℝ) {Q : ℝ → ℝ → ℝ} (hQ : Q = fun t b => D.U C tm bm t b - D.N * log (D.V t0 t1 b0 b1 tm c t b))
    (v00 : 0 < D.V t0 t1 b0 b1 tm c t0 b0) (v01 : 0 < D.V t0 t1 b0 b1 tm c t0 b1) (v10 : 0 < D.V t0 t1 b0 b1 tm c t1 b0) (v11 : 0 < D.V t0 t1 b0 b1 tm c t1 b1)
    {t b : ℝ} (hti : t ∈ Icc t0 t1) (hbi : b ∈ Icc b0 b1) : D.P C t b ≤ max (max (Q t0 b0) (Q t0 b1)) (max (Q t1 b0) (Q t1 b1)) :=
  late_entry_rectangle_known hn hf hm ht hb0 hb hu he htm hbm c (C := fun _ => C) C 0 (fun _ _ => by simp) (by rw [hQ]; simp) v00 v01 v10 v11 hti hbi

/-- The known term of a power rate with `p` held: at the share `t` the rate of the failure `i` is `(1 - t) + t w i` (`w i = s i ^ p`), over its age. It is at most the tangents of the logs of the rates less the chords of the log ages. -/
theorem late_entry_known_line {κ' : Type*} [Fintype κ'] {q w : κ' → ℝ} {u : κ' → ℝ × ℝ} (hq : ∀ i, 0 ≤ q i) (ht : t0 < t1) {tm t : ℝ} (htm : tm ∈ Icc t0 t1) (hti : t ∈ Icc t0 t1)
    (hw : ∀ i, ∀ t ∈ Icc t0 t1, 0 < age (1, w i) t) (hu : ∀ i, ∀ t ∈ Icc t0 t1, 0 < age (u i) t) :
    ∑ i, q i * (log ((1 - t) + t * w i) - logAge (u i) t) ≤ (∑ i, q i * (logAge (1, w i) tm - (w i - 1) / age (1, w i) tm * tm - (logAge (u i) t0 - (logAge (u i) t1 - logAge (u i) t0) / (t1 - t0) * t0))) +
      (∑ i, q i * ((w i - 1) / age (1, w i) tm - (logAge (u i) t1 - logAge (u i) t0) / (t1 - t0))) * t := by
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h1 := tangent_above (u := (1, w i)) (hw i tm htm) (hw i t hti)
  have h2 := chord_below ht (hu i t0 (left_mem_Icc.2 ht.le)) (hu i t1 (right_mem_Icc.2 ht.le)) hti
  have e : logAge (1, w i) t = log ((1 - t) + t * w i) := by simp [logAge, age]
  rw [e] at h1
  unfold tangent at h1; unfold chord at h2
  have := mul_le_mul_of_nonneg_left (sub_le_sub h1 h2) (hq i)
  refine this.trans (le_of_eq ?_)
  simp only; ring

/-- "The rectangles, strips and ends cover `[0, 1] × (0, ∞)`": if each `(t, β)` of the model is in a piece on which `P` is at most a number above that of the fit, no parameters are more than that number above the fit. -/
theorem late_entry_cover {γ : Type*} (hN : 0 < D.N) {C : ℝ → ℝ} {Q : Set ℝ} {piece : γ → Set (ℝ × ℝ)} (hcov : ∀ t ∈ Q, ∀ b, 0 < b → ∃ k, (t, b) ∈ piece k) (hW : ∀ t ∈ Q, ∀ b, 0 < b → 0 < D.W t b) {fit eps : ℝ}
    (settled : ∀ k, ∀ x ∈ piece k, D.P (C x.1) x.1 x.2 + (D.N * log D.N - D.N) ≤ fit + eps) : ∀ t ∈ Q, ∀ b, 0 < b → ∀ a, D.ell (C t) t b a ≤ fit + eps := by
  intro t ht b hb a
  obtain ⟨k, hk⟩ := hcov t ht b hb
  have h1 := (late_entry_best_scale D (C := C t) hN (hW t ht b hb)).1 a
  have h2 : D.P (C t) t b + (D.N * log D.N - D.N) ≤ fit + eps := settled k (t, b) hk
  exact h1.trans h2

end

end Surpyval.EquivalenceLateEntry

#print axioms Surpyval.EquivalenceLateEntry.late_entry_best_scale
#print axioms Surpyval.EquivalenceLateEntry.late_entry_rectangle
#print axioms Surpyval.EquivalenceLateEntry.late_entry_rectangle_known
#print axioms Surpyval.EquivalenceLateEntry.late_entry_known_line
#print axioms Surpyval.EquivalenceLateEntry.late_entry_cover
