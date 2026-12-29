import SurpyvalProofs.GrowthGapsModel

/-!
# LittlewoodVerrall: the ceiling and the slopes from the sides

Theorems 18 and 19 of `docs/proofs/growth.rst`. `growth_gap_convex`: both parts of `P` are convex. `growth_gap_ceiling`: a ceiling over a triangle. `growth_gap_corner`: the bound at the corner `x₁ = 1`. `growth_gap_line`: the slope along any line; `growth_gap_first_slope`, `growth_gap_last_slope`: the two bounds of the page;
`growth_gap_first_falls`, `growth_gap_last_falls`: where they are below 0.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthGapsCeiling

open GrowthGapsModel

variable {ι : Type*} [Fintype ι] {D : GapData ι}

/-- The places at which `A` is finite: `x₀ > 0`, and `x₁ > 0` unless no time has passed since the last failure. -/
def Finite (D : GapData ι) : Set (ℝ × ℝ × ℝ) := {x | 0 < x.1 ∧ 0 ≤ x.2.1 ∧ (0 < x.2.1 ∨ D.since = 0) ∧ 0 ≤ x.2.2}

lemma finite_convex : Convex ℝ (Finite D) := by
  rintro x ⟨x0, x1, x1', x2⟩ y ⟨y0, y1, y1', y2⟩ a b ha hb hab
  simp only [Finite, mem_ofPred_eq, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  have p : ∀ {u v : ℝ}, 0 < u → 0 < v → 0 < a * u + b * v := fun hu hv => by
    rcases ha.eq_or_lt with e | l
    · have : b = 1 := by linarith
      rw [← e, this]; linarith
    · exact add_pos_of_pos_of_nonneg (mul_pos l hu) (mul_nonneg hb hv.le)
  refine ⟨p x0 y0, add_nonneg (mul_nonneg ha x1) (mul_nonneg hb y1), ?_, add_nonneg (mul_nonneg ha x2) (mul_nonneg hb y2)⟩
  by_cases e : D.since = 0
  · exact Or.inr e
  · exact Or.inl (p (x1'.resolve_right e) (y1'.resolve_right e))

lemma models_finite {x : ℝ × ℝ × ℝ} (hx : x ∈ Models) : x ∈ Finite D := ⟨hx.1, hx.2.1.le, Or.inl hx.2.1, hx.2.2.1.le⟩

section

variable (h : D.Legal)

include h

/-- There every linear number over which is integrated is above 0. -/
lemma form_pos {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (i : Option ι) (hi : D.tt i ≠ 0) {u : ℝ} (hu : 0 ≤ u) : 0 < ell (D.gg i) u x := by
  obtain ⟨x0, x1, x1', x2⟩ := hx
  have b := mul_nonneg x2 hu
  cases i with
  | none =>
    have := x1'.resolve_right hi
    show 0 < x.1 * (1 - 1) + x.2.1 * 1 + x.2.2 * u; linarith
  | some i =>
    have := mul_pos x0 (sub_pos.2 (h.g_lt i))
    have := mul_nonneg x1 (g_nonneg h i)
    show 0 < x.1 * (1 - D.g i) + x.2.1 * D.g i + x.2.2 * u; linarith

lemma form_pos' {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (i : ι) : 0 < ell (D.g i) (D.t i) x := form_pos h hx (some i) (h.t_pos i).ne' (h.t_pos i).le

omit h in
lemma ell_cont (g : ℝ) (x : ℝ × ℝ × ℝ) : Continuous fun u => ell g u x := by unfold ell; fun_prop

lemma form_ii {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (i : Option ι) (v : ℝ × ℝ × ℝ) (k : ℕ) : IntervalIntegrable (fun u => ell (D.gg i) u v * (ell (D.gg i) u x)⁻¹ ^ k) volume 0 (D.tt i) := by
  by_cases hi : D.tt i = 0
  · rw [hi]
  refine ContinuousOn.intervalIntegrable ?_
  refine (ell_cont _ v).continuousOn.mul (((ell_cont _ x).continuousOn.inv₀ fun u hu => ?_).pow k)
  rw [uIcc_of_le (tt_nonneg h i)] at hu
  exact (form_pos h hx i hi hu.1).ne'

lemma form_ii' {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (i : Option ι) : IntervalIntegrable (fun u => (ell (D.gg i) u x)⁻¹) volume 0 (D.tt i) := by
  by_cases hi : D.tt i = 0
  · rw [hi]
  refine ContinuousOn.intervalIntegrable ((ell_cont _ x).continuousOn.inv₀ fun u hu => ?_)
  rw [uIcc_of_le (tt_nonneg h i)] at hu
  exact (form_pos h hx i hi hu.1).ne'

lemma gapA_pos {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) : 0 < gapA D x := by
  have p : 0 < D.tt (some D.first) := h.t_pos D.first
  refine Finset.sum_pos' (fun i _ => ?_) ⟨some D.first, Finset.mem_univ _, ?_⟩
  · by_cases hi : D.tt i = 0
    · rw [hi, intervalIntegral.integral_same]
    · exact intervalIntegral.integral_nonneg (tt_nonneg h i) fun u hu => (inv_pos.2 (form_pos h hx i hi hu.1)).le
  · exact intervalIntegral.intervalIntegral_pos_of_pos_on (form_ii' h hx _) (fun u hu => inv_pos.2 (form_pos h hx _ p.ne' hu.1.le)) p

end

/-- Minus the slope of `A` at `x` in the direction `v`. -/
noncomputable def gapS (D : GapData ι) (x v : ℝ × ℝ × ℝ) : ℝ := ∑ i, ∫ u in (0:ℝ)..(D.tt i), ell (D.gg i) u v * (ell (D.gg i) u x)⁻¹ ^ 2

section

variable (h : D.Legal)

include h

/-- `log A` is above its tangent plane. -/
lemma support {x y : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (hy : y ∈ Finite D) : log (gapA D x) - (gapS D x y - gapA D x) / gapA D x ≤ log (gapA D y) := by
  have Ax := gapA_pos h hx
  have Ay := gapA_pos h hy
  set c := (gapS D x y - gapA D x) / gapA D x with hc
  have hc' : gapS D x y = (1 + c) * gapA D x := by rw [hc]; field_simp; ring
  rw [le_log_iff_exp_le Ay, sub_eq_add_neg, exp_add, exp_log Ax]
  -- each integral
  have each : ∀ i, exp (-c) * (2 + c) * (∫ u in (0:ℝ)..(D.tt i), (ell (D.gg i) u x)⁻¹) - exp (-c) * ∫ u in (0:ℝ)..(D.tt i), ell (D.gg i) u y * (ell (D.gg i) u x)⁻¹ ^ 2 ≤ ∫ u in (0:ℝ)..(D.tt i), (ell (D.gg i) u y)⁻¹ := fun i => by
    by_cases hi : D.tt i = 0
    · simp [hi]
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_sub ((form_ii' h hx i).const_mul _) ((form_ii h hx i y 2).const_mul _)]
    refine intervalIntegral.integral_mono_on (tt_nonneg h i) (((form_ii' h hx i).const_mul _).sub ((form_ii h hx i y 2).const_mul _)) (form_ii' h hy i) fun u hu => ?_
    have p := form_pos h hx i hi hu.1
    have q := form_pos h hy i hi hu.1
    set a := ell (D.gg i) u x
    set b := ell (D.gg i) u y
    -- `1 / z ≥ e ^ (1 - z) ≥ e ^ (-c) (2 + c - z)`, `z = b / a`
    have z0 : 0 < b / a := div_pos q p
    have k1 : b / a ≤ exp (b / a - 1) := by have := add_one_le_exp (b / a - 1); linarith
    have k2 : exp (-c) * (2 + c - b / a) ≤ exp (1 - b / a) := by
      have := mul_le_mul_of_nonneg_left (add_one_le_exp (1 - b / a + c)) (exp_pos (-c)).le
      rw [← exp_add, show -c + (1 - b / a + c) = 1 - b / a by ring] at this
      linarith
    have k3 : exp (1 - b / a) ≤ (b / a)⁻¹ := by
      rw [show 1 - b / a = -(b / a - 1) by ring, exp_neg]
      exact inv_anti₀ z0 k1
    have := mul_le_mul_of_nonneg_right (k2.trans k3) (inv_pos.2 p).le
    calc _ = exp (-c) * (2 + c - b / a) * a⁻¹ := by field_simp
      _ ≤ _ := this
      _ = b⁻¹ := by field_simp
  have s := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at s
  change exp (-c) * (2 + c) * gapA D x - exp (-c) * gapS D x y ≤ gapA D y at s
  rw [hc'] at s
  calc _ = exp (-c) * (2 + c) * gapA D x - exp (-c) * ((1 + c) * gapA D x) := by ring
    _ ≤ _ := s

lemma gapS_line {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (a b : ℝ) (v w : ℝ × ℝ × ℝ) : gapS D x (a • v + b • w) = a * gapS D x v + b * gapS D x w := by
  unfold gapS
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_add ((form_ii h hx i v 2).const_mul _) ((form_ii h hx i w 2).const_mul _)]
  refine intervalIntegral.integral_congr fun u _ => ?_
  simp only [ell, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma gapS_self {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) : gapS D x x = gapA D x := by
  unfold gapS gapA
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : D.tt i = 0
  · rw [hi, intervalIntegral.integral_same, intervalIntegral.integral_same]
  refine intervalIntegral.integral_congr fun u hu => ?_
  rw [uIcc_of_le (tt_nonneg h i)] at hu
  have := (form_pos h hx i hi hu.1).ne'
  field_simp

lemma gapS_nonneg {x v : ℝ × ℝ × ℝ} (hv : 0 ≤ v.1 ∧ 0 ≤ v.2.1 ∧ 0 ≤ v.2.2) : 0 ≤ gapS D x v := by
  refine Finset.sum_nonneg fun i _ => intervalIntegral.integral_nonneg (tt_nonneg h i) fun u hu => mul_nonneg ?_ (sq_nonneg _)
  obtain ⟨g0, g1⟩ := gg_range h i
  exact add_nonneg (add_nonneg (mul_nonneg hv.1 (by linarith)) (mul_nonneg hv.2.1 g0)) (mul_nonneg hv.2.2 hu.1)

/-- **Theorem 18** of growth.rst: both parts of `P` are convex: the first sum where its logs are finite, and `log A` where `A` is. -/
theorem growth_gap_convex : ConvexOn ℝ {x | ∀ i, 0 < ell (D.g i) (D.t i) x} (gapF D) ∧ ConvexOn ℝ (Finite D) fun x => log (gapA D x) := by
  have lin : ∀ g u (x y : ℝ × ℝ × ℝ) (a b : ℝ), ell g u (a • x + b • y) = a * ell g u x + b * ell g u y := fun g u x y a b => by
    simp only [ell, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  constructor
  · constructor
    · intro x hx y hy a b ha hb hab i
      rw [lin]
      rcases ha.eq_or_lt with e | l
      · have : b = 1 := by linarith
        rw [← e, this]; simpa using hy i
      · exact add_pos_of_pos_of_nonneg (mul_pos l (hx i)) (mul_nonneg hb (hy i).le)
    · intro x hx y hy a b ha hb hab
      simp only [gapF, lin, smul_eq_mul]
      rw [mul_neg, mul_neg, ← neg_add, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, neg_le_neg_iff]
      exact Finset.sum_le_sum fun i _ => strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (hx i)) (mem_Ioi.2 (hy i)) ha hb hab
  · refine ⟨finite_convex, fun x hx y hy a b ha hb hab => ?_⟩
    have hz := finite_convex hx hy ha hb hab
    have Az := gapA_pos h hz
    have s1 := mul_le_mul_of_nonneg_left (support h hz hx) ha
    have s2 := mul_le_mul_of_nonneg_left (support h hz hy) hb
    have e := gapS_line h hz a b x y
    rw [gapS_self h hz] at e
    set A := gapA D (a • x + b • y)
    have z : a * ((gapS D (a • x + b • y) x - A) / A) + b * ((gapS D (a • x + b • y) y - A) / A) = 0 := by
      rw [← mul_div_assoc, ← mul_div_assoc, ← add_div, show a * (gapS D (a • x + b • y) x - A) + b * (gapS D (a • x + b • y) y - A) = 0 by linear_combination -e - A * hab, zero_div]
    have : a * log A + b * log A = log A := by rw [← add_mul, hab, one_mul]
    simp only [smul_eq_mul]; linarith

/-- The number of the page at a corner `c`: the first sum there, less `n` times the tangent plane of `log A` at the middle `m`. -/
noncomputable def gapTop (D : GapData ι) (m c : ℝ × ℝ × ℝ) : ℝ := gapF D c - Fintype.card ι * (log (gapA D m) - (gapS D m c - gapA D m) / gapA D m)

/-- **Theorem 18** of growth.rst: on a triangle `P` is at most the highest of the three numbers. (The corners may be where `A` is not finite, if the first sum is.) -/
theorem growth_gap_ceiling {c : Fin 3 → ℝ × ℝ × ℝ} (hc : ∀ k i, 0 < ell (D.g i) (D.t i) (c k)) {m : ℝ × ℝ × ℝ} (hm : m ∈ Finite D) {z : ℝ × ℝ × ℝ} (hz : z ∈ convexHull ℝ (range c)) (hf : z ∈ Finite D) : ∃ k, gapP D z ≤ gapTop D m (c k) := by
  obtain ⟨w, hw, rfl⟩ : ∃ w : Fin 3 → ℝ, ((∀ k, 0 ≤ w k) ∧ ∑ k, w k = 1) ∧ ∑ k, w k • c k = z := by
    have cv : Convex ℝ {z | ∃ w : Fin 3 → ℝ, ((∀ k, 0 ≤ w k) ∧ ∑ k, w k = 1) ∧ ∑ k, w k • c k = z} := by
      rintro _ ⟨l, ⟨l0, l1⟩, rfl⟩ _ ⟨q, ⟨q0, q1⟩, rfl⟩ a b ha hb hab
      refine ⟨fun k => a * l k + b * q k, ⟨fun k => add_nonneg (mul_nonneg ha (l0 k)) (mul_nonneg hb (q0 k)), ?_⟩, ?_⟩
      · rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, l1, q1]; linarith
      · simp only [add_smul, mul_smul, Finset.sum_add_distrib, Finset.smul_sum]
    refine convexHull_min ?_ cv hz
    rintro _ ⟨k, rfl⟩
    exact ⟨fun j => if j = k then 1 else 0, ⟨fun j => ite_nonneg zero_le_one le_rfl, by simp⟩, by simp⟩
  obtain ⟨w0, w1⟩ := hw
  have Am := gapA_pos h hm
  have n0 := card_pos h
  -- the first sum
  have a : gapF D (∑ k, w k • c k) ≤ ∑ k, w k * gapF D (c k) := by
    have := (growth_gap_convex h).1.map_sum_le (t := Finset.univ) (fun k _ => w0 k) w1 (fun k _ => hc k)
    simpa only [smul_eq_mul] using this
  -- the plane
  have b := support h hm hf
  have e : gapS D m (∑ k, w k • c k) = ∑ k, w k * gapS D m (c k) := by
    rw [Fin.sum_univ_three, Fin.sum_univ_three]
    have q := gapS_line h hm 1 1 (w 0 • c 0 + w 1 • c 1) (w 2 • c 2)
    have q2 := gapS_line h hm (w 0) (w 1) (c 0) (c 1)
    have q3 := gapS_line h hm (w 2) 0 (c 2) (c 2)
    simp only [one_smul, one_mul, zero_smul, add_zero, zero_mul] at q q3
    rw [q, q2, q3]
  have tot : ∑ k, w k * gapTop D m (c k) = ∑ k, w k * gapF D (c k) - Fintype.card ι * (log (gapA D m) - (∑ k, w k * gapS D m (c k) - gapA D m) / gapA D m) := by
    have g : ∀ k, w k * gapTop D m (c k) = w k * gapF D (c k) - w k * (Fintype.card ι * (log (gapA D m) + 1)) + w k * gapS D m (c k) * (Fintype.card ι / gapA D m) := fun k => by unfold gapTop; field_simp; ring
    rw [Finset.sum_congr rfl fun k _ => g k, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul, w1]
    field_simp; ring
  rw [← e] at tot
  by_contra hn
  push Not at hn
  have lt : ∑ k, w k * gapTop D m (c k) < gapP D (∑ k, w k • c k) := by
    obtain ⟨k0, hk⟩ : ∃ k, 0 < w k := by
      by_contra hh
      push Not at hh
      have := Finset.sum_nonpos fun k (_ : k ∈ Finset.univ) => hh k
      linarith
    have := Finset.sum_lt_sum (fun k (_ : k ∈ Finset.univ) => mul_le_mul_of_nonneg_left (hn k).le (w0 k)) ⟨k0, Finset.mem_univ _, mul_lt_mul_of_pos_left (hn k0) hk⟩
    rwa [← Finset.sum_mul, w1, one_mul] at this
  have := mul_le_mul_of_nonneg_left b n0.le
  unfold gapP at lt
  linarith

/-- The first form is that of the first gap. -/
lemma first_form (u : ℝ) (x : ℝ × ℝ × ℝ) : ell (D.g D.first) u x = x.1 + x.2.2 * u := by rw [h.g_first]; unfold ell; ring

/-- `A` is at least the part of the first gap. -/
lemma first_part {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) : ∫ u in (0:ℝ)..(D.t D.first), (x.1 + x.2.2 * u)⁻¹ ≤ gapA D x := by
  have := Finset.single_le_sum (f := fun i => ∫ u in (0:ℝ)..(D.tt i), (ell (D.gg i) u x)⁻¹) (fun i _ => ?_) (Finset.mem_univ (some D.first))
  · refine le_trans (le_of_eq ?_) this
    refine intervalIntegral.integral_congr fun u _ => ?_
    rw [show D.gg (some D.first) = D.g D.first from rfl, first_form h]
  · by_cases hi : D.tt i = 0
    · simp only [hi, intervalIntegral.integral_same]; exact le_rfl
    · exact intervalIntegral.integral_nonneg (tt_nonneg h i) fun u hu => (inv_pos.2 (form_pos h hx i hi hu.1)).le

open Classical in
/-- The bound in the proof of **Theorem 17** of growth.rst, by which the corner `x₁ = 1` is cut off: with `r = x₀ + x₂ t₁`, `P` is at most `(n - 1) log r - n log t₁ - Σ log (x₁ g i)`. -/
theorem growth_gap_corner {x : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (h1 : 0 < x.2.1) :
    gapP D x ≤ (Fintype.card ι - 1) * log (x.1 + x.2.2 * D.t D.first) - Fintype.card ι * log (D.t D.first) - ∑ i ∈ Finset.univ.erase D.first, log (x.2.1 * D.g i) := by
  have n0 := card_pos h
  have t1 := h.t_pos D.first
  have r0 : 0 < x.1 + x.2.2 * D.t D.first := by have := mul_nonneg hx.2.2.2 t1.le; linarith [hx.1]
  have a : D.t D.first / (x.1 + x.2.2 * D.t D.first) ≤ gapA D x := by
    refine le_trans ?_ (first_part h hx)
    have : ∫ _u in (0:ℝ)..(D.t D.first), (x.1 + x.2.2 * D.t D.first)⁻¹ = D.t D.first / (x.1 + x.2.2 * D.t D.first) := by rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero, div_eq_mul_inv]
    rw [← this]
    have ii := form_ii' h hx (some D.first)
    refine intervalIntegral.integral_mono_on t1.le intervalIntegrable_const (ii.congr fun u _ => ?_) fun u hu => ?_
    · rw [show D.gg (some D.first) = D.g D.first from rfl, first_form h]
    · refine inv_anti₀ ?_ ?_
      · have := mul_nonneg hx.2.2.2 hu.1; linarith [hx.1]
      · have := mul_le_mul_of_nonneg_left hu.2 hx.2.2.2; linarith
  have b := log_le_log (div_pos t1 r0) a
  rw [log_div t1.ne' r0.ne'] at b
  have c : ∑ i ∈ Finset.univ.erase D.first, log (x.2.1 * D.g i) ≤ ∑ i ∈ Finset.univ.erase D.first, log (ell (D.g i) (D.t i) x) := by
    refine Finset.sum_le_sum fun i hi => log_le_log (mul_pos h1 (h.g_pos i (Finset.ne_of_mem_erase hi))) ?_
    have := mul_nonneg hx.1.le (sub_nonneg.2 (h.g_lt i).le)
    have := mul_nonneg hx.2.2.2 (h.t_pos i).le
    unfold ell; linarith
  have d : gapF D x = -(log (x.1 + x.2.2 * D.t D.first) + ∑ i ∈ Finset.univ.erase D.first, log (ell (D.g i) (D.t i) x)) := by
    unfold gapF
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ D.first), first_form h]
  have := mul_le_mul_of_nonneg_left b n0.le
  unfold gapP; rw [d]; linarith

/-! ## Along a line -/

/-- The slope of `P` along a line: from `x` in a direction `v` in which no coordinate falls. At all places from `x` to `x + H v` the slope is at most the one that is made of the slope of the first sum at `H` and of that of `-n log A` at 0. It is said for the rise of `P` between any two places on the way. -/
theorem growth_gap_line {x v : ℝ × ℝ × ℝ} (hx : x ∈ Finite D) (hv : 0 ≤ v.1 ∧ 0 ≤ v.2.1 ∧ 0 ≤ v.2.2) {a b H : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ H) :
    gapP D (x + b • v) - gapP D (x + a • v) ≤ (b - a) * (-∑ i, ell (D.g i) (D.t i) v / ell (D.g i) (D.t i) (x + H • v) + Fintype.card ι * (gapS D x v / gapA D x)) := by
  have n0 := card_pos h
  have inF : ∀ {r : ℝ}, 0 ≤ r → x + r • v ∈ Finite D := fun {r} hr => by
    obtain ⟨x0, x1, x1', x2⟩ := hx
    have p0 := mul_nonneg hr hv.1; have p1 := mul_nonneg hr hv.2.1; have p2 := mul_nonneg hr hv.2.2
    refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
    · linarith
    · linarith
    · rcases x1' with q | q
      · left; linarith
      · exact Or.inr q
    · linarith
  have lin : ∀ g u r, ell g u (x + r • v) = ell g u x + r * ell g u v := fun g u r => by
    simp only [ell, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  have dv : ∀ i, 0 ≤ ell (D.g i) (D.t i) v := fun i => add_nonneg (add_nonneg (mul_nonneg hv.1 (sub_nonneg.2 (h.g_lt i).le)) (mul_nonneg hv.2.1 (g_nonneg h i))) (mul_nonneg hv.2.2 (h.t_pos i).le)
  -- the first sum
  have f : gapF D (x + b • v) - gapF D (x + a • v) ≤ (b - a) * -∑ i, ell (D.g i) (D.t i) v / ell (D.g i) (D.t i) (x + H • v) := by
    have e : gapF D (x + b • v) - gapF D (x + a • v) = -∑ i, (log (ell (D.g i) (D.t i) (x + b • v)) - log (ell (D.g i) (D.t i) (x + a • v))) := by unfold gapF; rw [Finset.sum_sub_distrib]; ring
    rw [e, mul_neg, neg_le_neg_iff, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    have pa := form_pos' h (inF ha) i
    have pb := form_pos' h (inF (ha.trans hab)) i
    have pH := form_pos' h (inF ((ha.trans hab).trans hb)) i
    have l := log_le_sub_one_of_pos (div_pos pa pb)
    rw [log_div pa.ne' pb.ne'] at l
    have e1 : ell (D.g i) (D.t i) (x + a • v) / ell (D.g i) (D.t i) (x + b • v) - 1 = -((b - a) * (ell (D.g i) (D.t i) v / ell (D.g i) (D.t i) (x + b • v))) := by
      rw [div_sub_one pb.ne', lin _ _ a]; nth_rewrite 1 [lin _ _ b]; ring
    rw [e1] at l
    have m : ell (D.g i) (D.t i) v / ell (D.g i) (D.t i) (x + H • v) ≤ ell (D.g i) (D.t i) v / ell (D.g i) (D.t i) (x + b • v) :=
      div_le_div_of_nonneg_left (dv i) pb (by rw [lin, lin]; have := mul_le_mul_of_nonneg_right hb (dv i); linarith)
    have := mul_le_mul_of_nonneg_left m (sub_nonneg.2 hab)
    linarith
  -- `log A`: its slope at 0 is the least
  have ax : ∀ {r : ℝ}, 0 ≤ r → ∀ q, gapS D (x + r • v) (x + q • v) - gapA D (x + r • v) = (q - r) * gapS D (x + r • v) v := fun {r} hr q => by
    have := gapS_line h (inF hr) 1 (q - r) (x + r • v) v
    rw [one_smul, gapS_self h (inF hr), show x + r • v + (q - r) • v = x + q • v by rw [add_assoc, ← add_smul]; ring_nf] at this
    rw [this]; ring
  have slope : ∀ {r : ℝ}, 0 ≤ r → gapS D (x + r • v) v / gapA D (x + r • v) ≤ gapS D x v / gapA D x := fun {r} hr => by
    rcases hr.eq_or_lt with e | l
    · rw [← e]; simp
    · have s1 := support h (inF hr) (inF le_rfl)
      have s2 := support h (inF le_rfl) (inF hr)
      rw [ax hr, mul_div_assoc] at s1
      rw [ax le_rfl, mul_div_assoc] at s2
      simp only [zero_smul, add_zero] at s1 s2
      have : r * (gapS D (x + r • v) v / gapA D (x + r • v)) ≤ r * (gapS D x v / gapA D x) := by linarith
      exact le_of_mul_le_mul_left this l
  have g := support h (inF ha) (inF (ha.trans hab))
  rw [ax ha, mul_div_assoc] at g
  have g2 := mul_le_mul_of_nonneg_left (slope ha) (sub_nonneg.2 hab)
  have g3 := mul_le_mul_of_nonneg_left (g.trans le_rfl) n0.le
  have g4 := mul_le_mul_of_nonneg_left g2 n0.le
  unfold gapP
  linarith

/-! ## From the two sides -/

/-- The bound of the page on the line from the side `x₂ = 0`, `m i` the means there. -/
noncomputable def firstSlope (D : GapData ι) (y0 y1 H : ℝ) : ℝ :=
  -∑ i, D.t i / (psi y0 y1 (D.g i) + H * D.t i) + Fintype.card ι * ((∑ i, D.tt i ^ 2 / (2 * psi y0 y1 (D.gg i) ^ 2)) / ∑ i, D.tt i / psi y0 y1 (D.gg i))

lemma side_finite {y0 y1 : ℝ} (h0 : 0 < y0) (h1 : 0 < y1) : ((y0, y1, 0) : ℝ × ℝ × ℝ) ∈ Finite D := ⟨h0, h1.le, Or.inl h1, le_rfl⟩

lemma side_parts {y0 y1 : ℝ} (h0 : 0 < y0) (h1 : 0 < y1) :
    gapA D (y0, y1, 0) = ∑ i, D.tt i / psi y0 y1 (D.gg i) ∧ gapS D (y0, y1, 0) (0, 0, 1) = ∑ i, D.tt i ^ 2 / (2 * psi y0 y1 (D.gg i) ^ 2) := by
  have e : ∀ g u, ell g u (y0, y1, 0) = psi y0 y1 g := fun g u => by unfold ell psi; ring
  have e' : ∀ g u, ell g u (0, 0, 1) = u := fun g u => by unfold ell; ring
  constructor
  · refine Finset.sum_congr rfl fun i _ => ?_
    simp only [e]
    rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero, div_eq_mul_inv]
  · refine Finset.sum_congr rfl fun i _ => ?_
    simp only [e, e']
    rw [intervalIntegral.integral_mul_const, integral_id]
    have := (psi_pos h0 h1 (gg_range h i).1 (gg_range h i).2).ne'
    field_simp; ring

/-- **Theorem 19** of growth.rst, the first line: from a point of the side `x₂ = 0` with the `m i` to the corner `x₂ = 1`, `h = x₂ / (x₀ + x₁)`. All the way from 0 to `H` the slope of `P` in `h` is at most the number of the page. -/
theorem growth_gap_first_slope {y0 y1 : ℝ} (h0 : 0 < y0) (h1 : 0 < y1) {a b H : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ H) : gapP D (y0, y1, b) - gapP D (y0, y1, a) ≤ (b - a) * firstSlope D y0 y1 H := by
  have := growth_gap_line h (side_finite h h0 h1) (v := (0, 0, 1)) ⟨le_rfl, le_rfl, zero_le_one⟩ ha hab hb
  have e : ∀ r : ℝ, ((y0, y1, 0) : ℝ × ℝ × ℝ) + r • ((0, 0, 1) : ℝ × ℝ × ℝ) = (y0, y1, r) := fun r => by ext <;> simp
  simp only [e] at this
  refine this.trans (le_of_eq ?_)
  rw [(side_parts h h0 h1).1, (side_parts h h0 h1).2]
  unfold firstSlope
  congr 3
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  · unfold ell; ring

/-- The bound of the page on the line from the side `x₁ = 0`. -/
noncomputable def lastSlope (D : GapData ι) (w H : ℝ) : ℝ :=
  -∑ i, D.g i / ((1 - w) * (1 - D.g i) + w * D.t i + H * D.g i) +
    Fintype.card ι * ((∑ i, D.g i * D.t i / ((1 - w) * (1 - D.g i) * ((1 - w) * (1 - D.g i) + w * D.t i))) / ((∑ i, log (1 + w * D.t i / ((1 - w) * (1 - D.g i)))) / w))

/-- **Theorem 19** of growth.rst, the second line, where no time has passed since the last failure: from a point of the side `x₁ = 0`, `w = x₂ / (x₀ + x₂)`, to the corner `x₁ = 1`, `h = x₁ / (x₀ + x₂)`. All the way from 0 to `H` the slope of `P` in `h` is at most the number of the page. -/
theorem growth_gap_last_slope (hs : D.since = 0) {w : ℝ} (w0 : 0 < w) (w1 : w < 1) {a b H : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ H) : gapP D (1 - w, b, w) - gapP D (1 - w, a, w) ≤ (b - a) * lastSlope D w H := by
  have fin : ((1 - w, 0, w) : ℝ × ℝ × ℝ) ∈ Finite D := ⟨sub_pos.2 w1, le_rfl, Or.inr hs, w0.le⟩
  have := growth_gap_line h fin (v := (0, 1, 0)) ⟨le_rfl, zero_le_one, le_rfl⟩ ha hab hb
  have e : ∀ r : ℝ, ((1 - w, 0, w) : ℝ × ℝ × ℝ) + r • ((0, 1, 0) : ℝ × ℝ × ℝ) = (1 - w, r, w) := fun r => by ext <;> simp
  simp only [e] at this
  refine this.trans (le_of_eq ?_)
  have μ : ∀ i, 0 < (1 - w) * (1 - D.g i) := fun i => mul_pos (sub_pos.2 w1) (sub_pos.2 (h.g_lt i))
  have eA : gapA D (1 - w, 0, w) = (∑ i, log (1 + w * D.t i / ((1 - w) * (1 - D.g i)))) / w := by
    unfold gapA
    rw [Fintype.sum_option, show D.tt none = 0 from hs, intervalIntegral.integral_same, zero_add, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := cell_int (μ i) w0 (h.t_pos i).le
    rw [← this]
    refine intervalIntegral.integral_congr fun u _ => ?_
    simp only [ell, GapData.gg]; ring_nf
  have eS : gapS D (1 - w, 0, w) (0, 1, 0) = ∑ i, D.g i * D.t i / ((1 - w) * (1 - D.g i) * ((1 - w) * (1 - D.g i) + w * D.t i)) := by
    unfold gapS
    rw [Fintype.sum_option, show D.tt none = 0 from hs, intervalIntegral.integral_same, zero_add]
    refine Finset.sum_congr rfl fun i _ => ?_
    set m := (1 - w) * (1 - D.g i) with hm
    have m0 : 0 < m := μ i
    have t0 : 0 ≤ D.t i := (h.t_pos i).le
    have pos : ∀ u ∈ uIcc 0 (D.t i), 0 < m + w * u := fun u hu => by
      rw [uIcc_of_le t0] at hu
      have := mul_nonneg w0.le hu.1; linarith
    have d : ∀ u ∈ uIcc 0 (D.t i), HasDerivAt (fun u => D.g i * u / (m * (m + w * u))) (D.g i * (m + w * u)⁻¹ ^ 2) u := fun u hu => by
      have p := (pos u hu).ne'
      have q := m0.ne'
      have d1 : HasDerivAt (fun u => D.g i * u) (D.g i) u := by simpa using (hasDerivAt_id u).const_mul (D.g i)
      have d2 : HasDerivAt (fun u => m * (m + w * u)) (m * w) u := by simpa using (((hasDerivAt_id u).const_mul w).const_add m).const_mul m
      refine (d1.div d2 (mul_ne_zero q p)).congr_deriv ?_
      field_simp; ring
    have c : ContinuousOn (fun u => D.g i * (m + w * u)⁻¹ ^ 2) (uIcc 0 (D.t i)) := by
      have k : Continuous fun u : ℝ => m + w * u := by fun_prop
      exact continuousOn_const.mul ((k.continuousOn.inv₀ fun u hu => (pos u hu).ne').pow 2)
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt d c.intervalIntegrable
    rw [mul_zero, zero_div, sub_zero] at this
    rw [← this]
    refine intervalIntegral.integral_congr fun u _ => ?_
    simp only [ell, GapData.gg, hm]; ring_nf
  rw [eA, eS]
  unfold lastSlope
  congr 3
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  · unfold ell; ring
  · unfold ell; ring

/-- **Theorem 19** of growth.rst: where the first number is below 0, `P` at a model is below its value on the side `x₂ = 0`, with the same `m i` to a scale. -/
theorem growth_gap_first_falls {z : ℝ × ℝ × ℝ} (hz : z ∈ Models) (hn : firstSlope D (z.1 / (z.1 + z.2.1)) (z.2.1 / (z.1 + z.2.1)) (z.2.2 / (z.1 + z.2.1)) < 0) : gapP D z < gapP D (z.1 / (z.1 + z.2.1), z.2.1 / (z.1 + z.2.1), 0) := by
  obtain ⟨z0, z1, z2, -⟩ := hz
  have s : 0 < z.1 + z.2.1 := by linarith
  have H := div_pos z2 s
  have a := growth_gap_first_slope h (div_pos z0 s) (div_pos z1 s) le_rfl H.le le_rfl
  have b := mul_neg_of_pos_of_neg (by linarith : 0 < z.2.2 / (z.1 + z.2.1) - 0) hn
  obtain ⟨A, F⟩ := model_parts h z0 z1 z2
  have e := gapP_scale A F (inv_pos.2 s)
  have e2 : (z.1 + z.2.1)⁻¹ • z = (z.1 / (z.1 + z.2.1), z.2.1 / (z.1 + z.2.1), z.2.2 / (z.1 + z.2.1)) := by
    ext <;> simp [div_eq_inv_mul]
  rw [e2] at e
  linarith

/-- **Theorem 19** of growth.rst: the same for the second number and the side `x₁ = 0`. -/
theorem growth_gap_last_falls (hs : D.since = 0) {z : ℝ × ℝ × ℝ} (hz : z ∈ Models) (hn : lastSlope D (z.2.2 / (z.1 + z.2.2)) (z.2.1 / (z.1 + z.2.2)) < 0) : gapP D z < gapP D (z.1 / (z.1 + z.2.2), 0, z.2.2 / (z.1 + z.2.2)) := by
  obtain ⟨z0, z1, z2, -⟩ := hz
  have s : 0 < z.1 + z.2.2 := by linarith
  have H := div_pos z1 s
  have w1 : z.2.2 / (z.1 + z.2.2) < 1 := (div_lt_one s).2 (by linarith)
  have a := growth_gap_last_slope h hs (div_pos z2 s) w1 le_rfl H.le le_rfl
  have b := mul_neg_of_pos_of_neg (by linarith : 0 < z.2.1 / (z.1 + z.2.2) - 0) hn
  obtain ⟨A, F⟩ := model_parts h z0 z1 z2
  have e := gapP_scale A F (inv_pos.2 s)
  have e1 : 1 - z.2.2 / (z.1 + z.2.2) = z.1 / (z.1 + z.2.2) := by field_simp; ring
  have e2 : (z.1 + z.2.2)⁻¹ • z = (z.1 / (z.1 + z.2.2), z.2.1 / (z.1 + z.2.2), z.2.2 / (z.1 + z.2.2)) := by
    ext <;> simp [div_eq_inv_mul]
  rw [e1] at a; rw [e2] at e
  linarith

end

#print axioms growth_gap_convex
#print axioms growth_gap_ceiling
#print axioms growth_gap_corner
#print axioms growth_gap_line
#print axioms growth_gap_first_slope
#print axioms growth_gap_last_slope
#print axioms growth_gap_first_falls
#print axioms growth_gap_last_falls

end Surpyval.GrowthGapsCeiling
