import SurpyvalProofs.GrowthMusaSteep
import SurpyvalProofs.GrowthMusaCover
import SurpyvalProofs.GrowthInflectionCeiling

/-!
# Least squares

Theorem 23 of `docs/proofs/growth.rst`. `growth_squares`: the squared error with the scale at its best. `growth_squares_ceiling`: the ceiling of Theorem 6 for any curves with a convex log; `growth_squares_table`, `growth_squares_power`, `growth_squares_musa`, `growth_squares_steep`: for the models with one shape.
`growth_squares_triangle`: the ceiling over a triangle for any curves with planes; `growth_squares_early`, `growth_squares_late`: for `InflectionS`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthSquares

open GrowthMeans GrowthRates GrowthSpans GrowthOne GrowthCeiling GrowthMusa GrowthMusaCover GrowthMusaSteep GrowthInflectionCurve GrowthInflectionModel GrowthInflectionCeiling

variable {ι : Type*} [Fintype ι] {y F t : ι → ℝ}

/-- The squared error of the curve `a F`. -/
noncomputable def sqErr (y F : ι → ℝ) (a : ℝ) : ℝ := ∑ i, (y i - a * F i) ^ 2

/-- `Q` of the page, `f` the logs of the curve. -/
noncomputable def sqC (y f : ι → ℝ) : ℝ := log (∑ i, y i * exp (f i))
noncomputable def sqD (f : ι → ℝ) : ℝ := 1 / 2 * log (∑ i, exp (2 * f i))
noncomputable def sqQ (y f : ι → ℝ) : ℝ := sqC y f - sqD f

/-- What is asked of the mean cumulative function: no value is below 0, and some value is above. -/
def Some (y : ι → ℝ) : Prop := (∀ i, 0 ≤ y i) ∧ ∃ i, 0 < y i

lemma sum_pos (hy : Some y) (f : ι → ℝ) : 0 < ∑ i, y i * exp (f i) := by
  obtain ⟨i, hi⟩ := hy.2
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hy.1 i) (exp_pos _).le) ⟨i, Finset.mem_univ i, mul_pos hi (exp_pos _)⟩

lemma ne_of (hy : Some y) : Nonempty ι := let ⟨i, _⟩ := hy.2; ⟨i⟩

lemma sq_pos (hy : Some y) (f : ι → ℝ) : 0 < ∑ i, exp (2 * f i) := by
  have := ne_of hy
  exact Finset.sum_pos (fun i _ => exp_pos _) Finset.univ_nonempty

/-- **Theorem 23** of growth.rst: with the scale at its best, which is `Σ y F / Σ F ²` and above 0, the squared error is `Σ y ² - e ^ (2 Q)`; every other scale is worse. -/
theorem growth_squares (hy : Some y) (hF : ∀ i, 0 < F i) :
    0 < (∑ i, y i * F i) / ∑ i, F i ^ 2 ∧ sqErr y F ((∑ i, y i * F i) / ∑ i, F i ^ 2) = ∑ i, y i ^ 2 - exp (2 * sqQ y fun i => log (F i)) ∧
    ∀ a, a ≠ (∑ i, y i * F i) / ∑ i, F i ^ 2 → sqErr y F ((∑ i, y i * F i) / ∑ i, F i ^ 2) < sqErr y F a := by
  have e1 : ∑ i, y i * exp (log (F i)) = ∑ i, y i * F i := Finset.sum_congr rfl fun i _ => by rw [exp_log (hF i)]
  have e2 : ∑ i, exp (2 * log (F i)) = ∑ i, F i ^ 2 := Finset.sum_congr rfl fun i _ => by rw [two_mul, exp_add, exp_log (hF i), sq]
  have p1 := sum_pos hy fun i => log (F i)
  have p2 := sq_pos hy fun i => log (F i)
  rw [e1] at p1; rw [e2] at p2
  set A := ∑ i, y i * F i with hA
  set B := ∑ i, F i ^ 2 with hB
  have ex : ∀ a, sqErr y F a = ∑ i, y i ^ 2 - 2 * a * A + a ^ 2 * B := fun a => by
    unfold sqErr
    rw [hA, hB, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have q : exp (2 * sqQ y fun i => log (F i)) = A ^ 2 / B := by
    unfold sqQ sqC sqD
    rw [e1, e2, show 2 * (log A - 1 / 2 * log B) = log A + log A - log B by ring, exp_sub, exp_add, exp_log p1, exp_log p2, sq]
  refine ⟨div_pos p1 p2, ?_, fun a ha => ?_⟩
  · rw [ex, q]; field_simp; ring
  · have : sqErr y F a - sqErr y F (A / B) = B * (a - A / B) ^ 2 := by rw [ex, ex]; field_simp; ring
    have := mul_pos p2 (sq_pos_of_ne_zero (sub_ne_zero.2 ha))
    linarith

/-- So a curve is closer where `Q` is higher. -/
theorem growth_squares_closer {G : ι → ℝ} (hy : Some y) (hF : ∀ i, 0 < F i) (hG : ∀ i, 0 < G i) :
    sqErr y G ((∑ i, y i * G i) / ∑ i, G i ^ 2) ≤ sqErr y F ((∑ i, y i * F i) / ∑ i, F i ^ 2) ↔ sqQ y (fun i => log (F i)) ≤ sqQ y fun i => log (G i) := by
  rw [(growth_squares hy hF).2.1, (growth_squares hy hG).2.1, sub_le_sub_iff_left, exp_le_exp]
  constructor <;> intro h <;> linarith

/-! ## Convex -/

/-- The log of a sum of exponentials, with weights. -/
lemma log_sum_convex {w : ι → ℝ} (hw : Some w) (f g : ι → ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (h : p + q = 1) :
    log (∑ i, w i * exp (p * f i + q * g i)) ≤ p * log (∑ i, w i * exp (f i)) + q * log (∑ i, w i * exp (g i)) := by
  have W := sum_pos hw fun i => p * f i + q * g i
  set M := ∑ i, w i * exp (p * f i + q * g i) with hM
  -- the tangent
  have tan : ∀ u : ι → ℝ, log M + (∑ i, w i * exp (p * f i + q * g i) * (u i - (p * f i + q * g i))) / M ≤ log (∑ i, w i * exp (u i)) := fun u => by
    set m := (∑ i, w i * exp (p * f i + q * g i) * (u i - (p * f i + q * g i))) / M with hm
    have hm' : ∑ i, w i * exp (p * f i + q * g i) * (u i - (p * f i + q * g i)) = m * M := by rw [hm, div_mul_cancel₀ _ W.ne']
    rw [le_log_iff_exp_le (sum_pos hw u), exp_add, exp_log W]
    have pt : ∀ i, exp m * (w i * exp (p * f i + q * g i) * (u i - (p * f i + q * g i))) + exp m * (1 - m) * (w i * exp (p * f i + q * g i)) ≤ w i * exp (u i) := fun i => by
      have a := mul_le_mul_of_nonneg_left (add_one_le_exp (u i - (p * f i + q * g i) - m)) (mul_nonneg (hw.1 i) (mul_pos (exp_pos (p * f i + q * g i)) (exp_pos m)).le)
      have e : w i * (exp (p * f i + q * g i) * exp m) * exp (u i - (p * f i + q * g i) - m) = w i * exp (u i) := by rw [mul_assoc, ← exp_add, ← exp_add]; ring_nf
      rw [e] at a; linarith
    refine le_trans (le_of_eq ?_) (Finset.sum_le_sum fun i _ => pt i)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hm', ← hM]; ring
  have a := mul_le_mul_of_nonneg_left (tan f) hp
  have b := mul_le_mul_of_nonneg_left (tan g) hq
  have z : p * (∑ i, w i * exp (p * f i + q * g i) * (f i - (p * f i + q * g i))) + q * (∑ i, w i * exp (p * f i + q * g i) * (g i - (p * f i + q * g i))) = 0 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero fun i _ => ?_
    linear_combination (-(w i * exp (p * f i + q * g i) * (p * f i + q * g i))) * h
  have z' : p * ((∑ i, w i * exp (p * f i + q * g i) * (f i - (p * f i + q * g i))) / M) + q * ((∑ i, w i * exp (p * f i + q * g i) * (g i - (p * f i + q * g i))) / M) = 0 := by
    rw [← mul_div_assoc, ← mul_div_assoc, ← add_div, z, zero_div]
  have : p * log M + q * log M = log M := by rw [← add_mul, h, one_mul]
  linarith

lemma log_sum_mono {w f g : ι → ℝ} (hw : Some w) (h : ∀ i, f i ≤ g i) : log (∑ i, w i * exp (f i)) ≤ log (∑ i, w i * exp (g i)) :=
  log_le_log (sum_pos hw f) (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (exp_le_exp.2 (h i)) (hw.1 i))

lemma ones [Nonempty ι] : Some fun _ : ι => (1:ℝ) := ⟨fun _ => zero_le_one, ⟨Classical.arbitrary ι, one_pos⟩⟩

/-- **Theorem 23** of growth.rst: where the log of the curve is convex in the shape at each time, `Q` is a convex function less a convex one. -/
theorem growth_squares_convex (hy : Some y) {S : Set ℝ} {f : ι → ℝ → ℝ} (hS : Convex ℝ S) (hf : ∀ i, ConvexOn ℝ S (f i)) : ConvexOn ℝ S (fun s => sqC y fun i => f i s) ∧ ConvexOn ℝ S fun s => sqD fun i => f i s := by
  have := ne_of hy
  constructor
  · refine ⟨hS, fun s hs r hr p q hp hq hpq => ?_⟩
    refine (log_sum_mono hy fun i => (hf i).2 hs hr hp hq hpq).trans ?_
    exact log_sum_convex hy _ _ hp hq hpq
  · refine ⟨hS, fun s hs r hr p q hp hq hpq => ?_⟩
    have a := log_sum_mono (ones (ι := ι)) (f := fun i => 2 * f i (p • s + q • r)) (g := fun i => p * (2 * f i s) + q * (2 * f i r)) fun i => by
      have := (hf i).2 hs hr hp hq hpq
      simp only [smul_eq_mul] at this ⊢; linarith
    have b := log_sum_convex (ones (ι := ι)) (fun i => 2 * f i s) (fun i => 2 * f i r) hp hq hpq
    simp only [one_mul] at a b
    simp only [sqD, smul_eq_mul] at a ⊢; linarith

/-- The slope of the second part. -/
noncomputable def sqD1 (f d : ι → ℝ) : ℝ := (∑ i, exp (2 * f i) * d i) / ∑ i, exp (2 * f i)

/-- **Theorem 23** of growth.rst, the ceiling of Theorem 6 for `Q`, for any curves with a log that is convex in the shape from `a` to `b`, with the slopes `d` at the middle. -/
theorem growth_squares_ceiling (hy : Some y) {f : ι → ℝ → ℝ} {d : ι → ℝ} {a b s : ℝ} (hab : a < b) (hf : ∀ i, ConvexOn ℝ (Icc a b) (f i)) (hd : ∀ i, HasDerivAt (f i) (d i) ((a + b) / 2)) (hs : s ∈ Icc a b) :
    sqQ y (fun i => f i s) ≤ max (sqC y (fun i => f i a) + sqD1 (fun i => f i ((a + b) / 2)) d * ((b - a) / 2)) (sqC y (fun i => f i b) - sqD1 (fun i => f i ((a + b) / 2)) d * ((b - a) / 2)) - sqD fun i => f i ((a + b) / 2) := by
  obtain ⟨c1, c2⟩ := growth_squares_convex hy (convex_Icc a b) hf
  refine chord_ceiling hab c1 c2 ?_ hs
  have := ((HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ((hd i).const_mul 2).exp).log (sq_pos hy _).ne').const_mul (1 / 2)
  refine this.congr_deriv ?_
  unfold sqD1
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-! ## The models with one shape -/

/-- The log of the curve of a model of the table at the time `t`, and its slope in the shape. -/
noncomputable def curveLog (K : Kind) (t s : ℝ) : ℝ := lg (fun z => z) (Tm K 0 t) s
noncomputable def curveMean (K : Kind) (t s : ℝ) : ℝ := mn (fun z => z) (Tm K 0 t) s

/-- It is that of the integral of the rate from 0. -/
theorem growth_curve_is {K : Kind} {t s : ℝ} (ht : 0 < t) (hs : s ∈ K.shapes ∨ K ≠ .power) : 0 < ∫ u in (0:ℝ)..t, K.rate s u ∧ log (∫ u in (0:ℝ)..t, K.rate s u) = curveLog K t s := by
  have T : Times 0 t := ⟨le_rfl, ht⟩
  have hs' : s ∈ K.shapes ∨ (K = .power → (0:ℝ) ≠ 0) := hs.imp_right fun h e => absurd e h
  rw [rate_span T hs']
  exact ⟨it_pos (Tm_ne T) (dm_of T hs'), rfl⟩

/-- **Theorem 23** of growth.rst: the ceiling for `GoelOkumoto`, `YamadaDelayedS`, `RayleighDefects` and `CoxLewis`, over any shapes, and for `CrowAMSAA` and `Duane` over shapes above 0. -/
theorem growth_squares_table (hy : Some y) (ht : ∀ i, 0 < t i) {K : Kind} {a b s : ℝ} (hab : a < b) (hK : 0 < a ∨ K ≠ .power) (hs : s ∈ Icc a b) :
    sqQ y (fun i => curveLog K (t i) s) ≤ max (sqC y (fun i => curveLog K (t i) a) + sqD1 (fun i => curveLog K (t i) ((a + b) / 2)) (fun i => curveMean K (t i) ((a + b) / 2)) * ((b - a) / 2))
      (sqC y (fun i => curveLog K (t i) b) - sqD1 (fun i => curveLog K (t i) ((a + b) / 2)) (fun i => curveMean K (t i) ((a + b) / 2)) * ((b - a) / 2)) - sqD fun i => curveLog K (t i) ((a + b) / 2) := by
  have able : ∀ i, ∀ r ∈ Icc a b, r ∈ Dm (fun z => z) (Tm K 0 (t i)) := fun i r hr => dm_of ⟨le_rfl, ht i⟩ (by
    rcases hK with h | h
    · by_cases e : K = .power
      · left; subst e; exact h.trans_le hr.1
      · exact Or.inr fun e' => absurd e' e
    · exact Or.inr fun e => absurd e h)
  exact growth_squares_ceiling hy (f := fun i => curveLog K (t i)) hab (fun i => (growth_log_convex.1).subset (able i) (convex_Icc a b)) (fun i => (growth_log_slopes (able i _ ⟨by linarith, by linarith⟩)).1) hs

/-- **Theorem 23** of growth.rst: for `CrowAMSAA` and `Duane` the curve is `t ^ s` to a scale, and the ceiling holds over any shapes, those from 0 too. -/
theorem growth_squares_power (hy : Some y) (ht : ∀ i, 0 < t i) {a b s : ℝ} (hab : a < b) (hs : s ∈ Icc a b) :
    (∀ s, 0 < s → ∀ i, ∫ u in (0:ℝ)..(t i), Kind.power.rate s u = 1 / s * exp (s * log (t i))) ∧
    sqQ y (fun i => s * log (t i)) ≤ max (sqC y (fun i => a * log (t i)) + sqD1 (fun i => (a + b) / 2 * log (t i)) (fun i => log (t i)) * ((b - a) / 2)) (sqC y (fun i => b * log (t i)) - sqD1 (fun i => (a + b) / 2 * log (t i)) (fun i => log (t i)) * ((b - a) / 2)) - sqD fun i => (a + b) / 2 * log (t i) := by
  constructor
  · intro s hs i
    have e : ∫ u in (0:ℝ)..(t i), Kind.power.rate s u = ∫ u in (0:ℝ)..(t i), u ^ (s - 1) := by
      refine intervalIntegral.integral_congr_ae (Eventually.of_forall fun u hu => ?_)
      rw [uIoc_of_le (ht i).le] at hu
      show 1 / u * exp (s * log u) = _
      rw [rpow_sub_one hu.1.ne', rpow_def_of_pos hu.1]; ring_nf
    rw [e, integral_rpow (Or.inl (by linarith)), sub_add_cancel, zero_rpow hs.ne', sub_zero, rpow_def_of_pos (ht i)]; ring_nf
  · refine growth_squares_ceiling hy (f := fun i s => s * log (t i)) hab (fun i => ?_) (fun i => by simpa using (hasDerivAt_id ((a + b) / 2)).mul_const (log (t i))) hs
    refine ⟨convex_Icc a b, fun x _ z _ p q _ _ _ => le_of_eq ?_⟩
    simp only [smul_eq_mul]; ring

/-- One count from the time 0 to `t`. -/
noncomputable def cell (t : ℝ) : History Empty Unit Unit where
  x := Empty.elim
  w := Empty.elim
  l _ := 0
  r _ := t
  n _ := 1
  a _ := 0
  e _ := t

lemma cell_legal {t : ℝ} (ht : 0 < t) : (cell t).Legal where
  w_pos i := i.elim
  n_pos _ := one_pos
  l_nonneg _ := le_rfl
  l_lt _ := ht
  a_nonneg _ := le_rfl
  a_lt _ := ht
  x_in i := i.elim
  k_in _ := ⟨(), le_rfl, le_rfl⟩
  some_event := ⟨Sum.inr ()⟩

/-- The slope of the log of the curve of a `MusaOkumoto`. -/
noncomputable def musaMean (t s : ℝ) : ℝ := -(mo 1 2 0 t s / mo 0 1 0 t s)

/-- **Theorem 23** of growth.rst: the ceiling for `MusaOkumoto` in `s`. -/
theorem growth_squares_musa (hy : Some y) (ht : ∀ i, 0 < t i) {a b s : ℝ} (ha : 0 ≤ a) (hab : a < b) (hs : s ∈ Icc a b) :
    sqQ y (fun i => log (∫ u in (0:ℝ)..(t i), musa s u)) ≤ max (sqC y (fun i => log (∫ u in (0:ℝ)..(t i), musa a u)) + sqD1 (fun i => log (∫ u in (0:ℝ)..(t i), musa ((a + b) / 2) u)) (fun i => musaMean (t i) ((a + b) / 2)) * ((b - a) / 2))
      (sqC y (fun i => log (∫ u in (0:ℝ)..(t i), musa b u)) - sqD1 (fun i => log (∫ u in (0:ℝ)..(t i), musa ((a + b) / 2) u)) (fun i => musaMean (t i) ((a + b) / 2)) * ((b - a) / 2)) - sqD fun i => log (∫ u in (0:ℝ)..(t i), musa ((a + b) / 2) u) := by
  have e : ∀ i, musaC (cell (t i)) = fun s => log (∫ u in (0:ℝ)..(t i), musa s u) := fun i => by funext s; simp [musaC, cell]
  refine growth_squares_ceiling hy (f := fun i s => log (∫ u in (0:ℝ)..(t i), musa s u)) hab (fun i => ?_) (fun i => ?_) hs
  · have := (musa_convex (cell_legal (ht i))).1
    rw [e] at this
    exact this.subset (fun r hr => ha.trans hr.1) (convex_Icc a b)
  · have := (musa_slopes (cell_legal (ht i)) (s := (a + b) / 2) (by linarith)).1
    rw [e] at this
    refine this.congr_deriv ?_
    simp [musaC1, cell, musaMean]

/-- **Theorem 23** of growth.rst: the ceiling for `MusaOkumoto` in `σ = 1 / s`, with the curve `log ((σ + t) / σ)`. -/
theorem growth_squares_steep (hy : Some y) (ht : ∀ i, 0 < t i) {a b c : ℝ} (ha : 0 < a) (hab : a < b) (hc : c ∈ Icc a b) :
    (∀ s, 0 < s → ∀ i, ∫ u in (0:ℝ)..(t i), musa s u = 1 / s * lam 0 (t i) (1 / s)) ∧
    sqQ y (fun i => log (lam 0 (t i) c)) ≤ max (sqC y (fun i => log (lam 0 (t i) a)) + sqD1 (fun i => log (lam 0 (t i) ((a + b) / 2))) (fun i => -(lam1 0 (t i) ((a + b) / 2) / lam 0 (t i) ((a + b) / 2))) * ((b - a) / 2))
      (sqC y (fun i => log (lam 0 (t i) b)) - sqD1 (fun i => log (lam 0 (t i) ((a + b) / 2))) (fun i => -(lam1 0 (t i) ((a + b) / 2) / lam 0 (t i) ((a + b) / 2))) * ((b - a) / 2)) - sqD fun i => log (lam 0 (t i) ((a + b) / 2)) := by
  constructor
  · intro s hs i
    rw [int_musa hs le_rfl (ht i).le, lam, mul_zero, add_zero, add_zero, div_one, div_eq_mul_one_div, mul_comm]
    congr 2; field_simp
  have e : ∀ i, steepC (cell (t i)) = fun c => log (lam 0 (t i) c) := fun i => by funext s; simp [steepC, cell]
  refine growth_squares_ceiling hy (f := fun i c => log (lam 0 (t i) c)) hab (fun i => ?_) (fun i => ?_) hc
  · have := (steep_convex (cell_legal (ht i)) (fun i => i.elim) (convex_Icc a b) fun c hc => Or.inl (ha.trans_le hc.1)).1
    rwa [e] at this
  · have := (steep_slopes (cell_legal (ht i)) (fun i => i.elim) (c := (a + b) / 2) (Or.inl (by linarith))).1
    rw [e] at this
    refine this.congr_deriv ?_
    simp [steepC1, cell]

/-! ## Two shapes -/

/-- The number at the corner `k`: `up` and `lo` are the planes above and below the log of the curve at each time. -/
noncomputable def sqTop (y : ι → ℝ) (up lo : ι → Fin 3 → ℝ) (k : Fin 3) : ℝ :=
  log (∑ i, y i * exp (up i k)) - 1 / 2 * (log (∑ i, exp (2 * bar (lo i))) + (∑ i, exp (2 * bar (lo i)) * (2 * (lo i k - bar (lo i)))) / ∑ i, exp (2 * bar (lo i)))

/-- **Theorem 23** of growth.rst, the ceiling of Theorem 10 for `Q`, for any curves with planes above and below their logs. -/
theorem growth_squares_triangle (hy : Some y) {f : ι → ℝ} {up lo : ι → Fin 3 → ℝ} {w : Fin 3 → ℝ} (w0 : ∀ k, 0 ≤ w k) (w1 : ∑ k, w k = 1) (h1 : ∀ i, f i ≤ ∑ k, w k * up i k) (h2 : ∀ i, ∑ k, w k * lo i k ≤ f i) : ∃ k, sqQ y f ≤ sqTop y up lo k := by
  have := ne_of hy
  obtain ⟨k, hk⟩ := le_corner (v := sqTop y up lo) w0 w1
  refine ⟨k, le_trans ?_ hk⟩
  -- the first part
  have a : sqC y f ≤ ∑ k, w k * log (∑ i, y i * exp (up i k)) := by
    refine (log_sum_mono hy h1).trans ?_
    have cv : ConvexOn ℝ (univ : Set (ι → ℝ)) fun f => log (∑ i, y i * exp (f i)) := ⟨convex_univ, fun f _ g _ p q hp hq hpq => by simpa using log_sum_convex hy f g hp hq hpq⟩
    have := cv.map_sum_le (t := Finset.univ) (p := fun k i => up i k) (fun k _ => w0 k) w1 fun k _ => mem_univ _
    simpa [Finset.sum_apply] using this
  -- the second
  have b := sum_exp_tangent (fun i => 2 * bar (lo i)) fun i => 2 * (∑ k, w k * lo i k - bar (lo i))
  have c : log (∑ i, exp (2 * bar (lo i) + 2 * (∑ k, w k * lo i k - bar (lo i)))) ≤ log (∑ i, exp (2 * f i)) :=
    log_le_log (Finset.sum_pos (fun i _ => exp_pos _) Finset.univ_nonempty) (Finset.sum_le_sum fun i _ => exp_le_exp.2 (by linarith [h2 i]))
  have e : ∑ k, w k * sqTop y up lo k = ∑ k, w k * log (∑ i, y i * exp (up i k)) - 1 / 2 * (log (∑ i, exp (2 * bar (lo i))) + (∑ i, exp (2 * bar (lo i)) * (2 * (∑ k, w k * lo i k - bar (lo i)))) / ∑ i, exp (2 * bar (lo i))) := by
    have s3 : ∑ i, exp (2 * bar (lo i)) * (2 * (∑ k, w k * lo i k - bar (lo i))) = ∑ k, w k * ∑ i, exp (2 * bar (lo i)) * (2 * (lo i k - bar (lo i))) := by
      have : ∀ i, ∑ k, w k * lo i k - bar (lo i) = ∑ k, w k * (lo i k - bar (lo i)) := fun i => by
        simp only [mul_sub, Finset.sum_sub_distrib]; rw [← Finset.sum_mul, w1, one_mul]
      simp only [this, Finset.mul_sum]; rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    rw [s3]
    have g : ∀ k, w k * sqTop y up lo k = w k * log (∑ i, y i * exp (up i k)) - (w k * (1 / 2 * log (∑ i, exp (2 * bar (lo i)))) + w k * (∑ i, exp (2 * bar (lo i)) * (2 * (lo i k - bar (lo i)))) * (1 / 2 / ∑ i, exp (2 * bar (lo i)))) := fun k => by unfold sqTop; ring
    rw [Finset.sum_congr rfl fun k _ => g k, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, w1]
    ring
  rw [e]; unfold sqQ sqD; linarith

/-- The log of the curve in the early chart, which begins at 0, and in the late chart: that of the integral of the rate. -/
theorem inflection_logs {t : ℝ} (ht : 0 < t) : (∀ β τ, 0 ≤ β → 0 ≤ τ → ∫ u in (0:ℝ)..t, early 0 β τ u = exp (log (ss β t) - log (yy β τ t))) ∧ ∀ b m, ∫ u in (0:ℝ)..t, late b m u = exp (log (ee b t) - LL b m 0 - LL b m t) := by
  constructor
  · intro β τ hβ hτ
    have := growth_curve_integral hβ hτ (l := 0) (r := t) le_rfl ht.le
    simp only [early, sub_zero]
    rw [exp_sub, exp_log (ss_pos β ht), exp_log (yy_pos hτ ht.le)]
    simpa [yy_zero] using this
  · intro b m
    rw [growth_late_integral, sub_zero, show log (ee b t) - LL b m 0 - LL b m t = (b * 0 - LL b m 0 - LL b m t) + log (ee b t) by ring, exp_add, exp_log (ee_pos b ht)]

/-- **Theorem 23** of growth.rst for `InflectionS`, on a triangle of the early chart. -/
theorem growth_squares_early (hy : Some y) (ht : ∀ i, 0 < t i) {c : Tri} (hc : ∀ k, 0 ≤ (c k).1 ∧ 0 ≤ (c k).2) (h' : ∃ k, 0 < (c k).1) {z : ℝ × ℝ} (hz : z ∈ convexHull ℝ (range c)) :
    ∃ k, sqQ y (fun i => log (ss z.1 (t i)) - log (yy z.1 z.2 (t i))) ≤ sqTop y (fun i k => sOn c (t i) k - yAt c (t i) k) (fun i k => sAt c (t i) k - yOn c (t i) k) k := by
  obtain ⟨lam, l0, l1, rfl⟩ := weights hz
  have hc' : ∀ k, c k ∈ Ici (0:ℝ) ×ˢ Ici (0:ℝ) := fun k => ⟨(hc k).1, (hc k).2⟩
  have hm := mid_mem ((convex_Ici (0:ℝ)).prod (convex_Ici (0:ℝ))) hc'
  have hm1 := mean_pos (fun k => (hc k).1) h'
  have cS : ∀ u, 0 < u → ConcaveOn ℝ (Ici (0:ℝ) ×ˢ Ici (0:ℝ)) fun z : ℝ × ℝ => log (ss z.1 u) := fun u hu =>
    ((growth_swing_concave hu).comp_linearMap (LinearMap.fst ℝ ℝ ℝ)).subset (fun z hz => hz.1) ((convex_Ici 0).prod (convex_Ici 0))
  refine growth_squares_triangle hy l0 l1 (fun i => ?_) fun i => ?_
  · have a : ∑ k, lam k * yAt c (t i) k ≤ log (yy (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 (t i)) := concave_lo hc' l0 l1 (growth_curve_concave (ht i).le)
    have b : log (ss (∑ k, lam k • c k).1 (t i)) ≤ ∑ k, lam k * sOn c (t i) k := concave_up hc' l0 l1 (cS _ (ht i)) (swing_fderiv hm1 (ht i))
    simp only [mul_sub, Finset.sum_sub_distrib]; linarith
  · have a : log (yy (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 (t i)) ≤ ∑ k, lam k * yOn c (t i) k := concave_up hc' l0 l1 (growth_curve_concave (ht i).le) (curve_fderiv hm1 hm.2 (ht i).le)
    have b : ∑ k, lam k * sAt c (t i) k ≤ log (ss (∑ k, lam k • c k).1 (t i)) := concave_lo hc' l0 l1 (cS _ (ht i))
    simp only [mul_sub, Finset.sum_sub_distrib]; linarith

/-- **Theorem 23** of growth.rst for `InflectionS`, on a triangle of the late chart. -/
theorem growth_squares_late (hy : Some y) (ht : ∀ i, 0 < t i) {c : Tri} (hc : ∀ k, 0 ≤ (c k).1) (h' : ∃ k, 0 < (c k).1) {z : ℝ × ℝ} (hz : z ∈ convexHull ℝ (range c)) :
    ∃ k, sqQ y (fun i => log (ee z.1 (t i)) - LL z.1 z.2 0 - LL z.1 z.2 (t i)) ≤ sqTop y (fun i k => eAt c (t i) k - lOn c 0 k - lOn c (t i) k) (fun i k => eOn c (t i) k - lAt c 0 k - lAt c (t i) k) k := by
  obtain ⟨lam, l0, l1, rfl⟩ := weights hz
  have hc' : ∀ k, c k ∈ (univ : Set (ℝ × ℝ)) := fun k => mem_univ _
  have hm1 := mean_pos hc h'
  have y1 : ∀ t, LL (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 t ≤ ∑ k, lam k * lAt c t k := fun t => convex_up hc' l0 l1 (growth_late_convex t)
  have y2 : ∀ t, ∑ k, lam k * lOn c t k ≤ LL (∑ k, lam k • c k).1 (∑ k, lam k • c k).2 t := fun t => convex_lo hc' l0 l1 (growth_late_convex t) (late_fderiv _ t)
  have cS : ∀ w, 0 < w → ConvexOn ℝ (univ : Set (ℝ × ℝ)) fun z : ℝ × ℝ => log (ee z.1 w) := fun w hw =>
    ((growth_late_span_convex hw).comp_linearMap (LinearMap.fst ℝ ℝ ℝ)).subset (fun z _ => mem_univ _) convex_univ
  refine growth_squares_triangle hy l0 l1 (fun i => ?_) fun i => ?_
  · have b : log (ee (∑ k, lam k • c k).1 (t i)) ≤ ∑ k, lam k * eAt c (t i) k := convex_up hc' l0 l1 (cS _ (ht i))
    simp only [mul_sub, Finset.sum_sub_distrib]; linarith [y2 0, y2 (t i)]
  · have b : ∑ k, lam k * eOn c (t i) k ≤ log (ee (∑ k, lam k • c k).1 (t i)) := convex_lo hc' l0 l1 (cS _ (ht i)) (span_fderiv hm1 (ht i))
    simp only [mul_sub, Finset.sum_sub_distrib]; linarith [y1 0, y1 (t i)]

#print axioms growth_squares
#print axioms growth_squares_closer
#print axioms growth_squares_convex
#print axioms growth_squares_ceiling
#print axioms growth_squares_table
#print axioms growth_squares_power
#print axioms growth_squares_musa
#print axioms growth_squares_steep
#print axioms growth_squares_triangle
#print axioms growth_squares_early
#print axioms growth_squares_late

end Surpyval.GrowthSquares
