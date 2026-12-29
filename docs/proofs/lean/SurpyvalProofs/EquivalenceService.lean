import Mathlib

/-!
# Ageing since a service, with an exponential rate

`docs/proofs/equivalence_ageing.rst`, Lemma 2 and Theorem 6. At the time `σ` since the last service the rate of ageing is `e^(b σ)`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.EquivalenceService

/-! ## A piece of the time that an item was watched -/

/-- The effective age that is added while the time since the last service goes from `lo` to `hi`. -/
noncomputable def piece (lo hi b : ℝ) : ℝ := ∫ g in lo..hi, exp (b * g)

lemma piece_zero (lo hi : ℝ) : piece lo hi 0 = hi - lo := by simp [piece]

lemma piece_eq {b : ℝ} (hb : b ≠ 0) (lo hi : ℝ) : piece lo hi b = (exp (b * hi) - exp (b * lo)) / b := by
  have hd : ∀ g ∈ uIcc lo hi, HasDerivAt (fun g => exp (b * g) / b) (exp (b * g)) g := fun g _ =>
    ((((hasDerivAt_id g).const_mul b).exp).div_const b).congr_deriv (by simp only [id]; field_simp)
  rw [piece, intervalIntegral.integral_eq_sub_of_hasDerivAt hd ((by fun_prop : Continuous fun g : ℝ => exp (b * g)).intervalIntegrable _ _), sub_div]

lemma ii (b lo hi : ℝ) : IntervalIntegrable (fun g => exp (b * g)) volume lo hi := (by fun_prop : Continuous fun g : ℝ => exp (b * g)).intervalIntegrable _ _

lemma piece_pos {lo hi : ℝ} (h : lo < hi) (b : ℝ) : 0 < piece lo hi b :=
  intervalIntegral.intervalIntegral_pos_of_pos (ii b lo hi) (fun _ => exp_pos _) h

/-- Next to its highest rate, on the side of `s`. -/
lemma piece_ge {lo hi : ℝ} (h : lo < hi) {b : ℝ} (hb : 0 ≤ b) {e : ℝ} (he : 0 < e) (he2 : e ≤ hi - lo) : e * exp (b * (hi - e)) ≤ piece lo hi b := by
  have h1 : ∫ _ in (hi - e)..hi, exp (b * (hi - e)) ≤ ∫ g in (hi - e)..hi, exp (b * g) :=
    intervalIntegral.integral_mono_on (by linarith) intervalIntegrable_const (ii b _ _) fun g hg => exp_le_exp.2 (mul_le_mul_of_nonneg_left hg.1 hb)
  rw [intervalIntegral.integral_const, smul_eq_mul, sub_sub_cancel] at h1
  have h2 : ∫ g in lo..hi, exp (b * g) = (∫ g in lo..(hi - e), exp (b * g)) + ∫ g in (hi - e)..hi, exp (b * g) :=
    (intervalIntegral.integral_add_adjacent_intervals (ii b _ _) (ii b _ _)).symm
  have h3 : 0 ≤ ∫ g in lo..(hi - e), exp (b * g) := intervalIntegral.integral_nonneg (by linarith) fun _ _ => (exp_pos _).le
  rw [piece, h2]; linarith

lemma piece_neg (lo hi b : ℝ) : piece lo hi (-b) = piece (-hi) (-lo) b := by
  rw [piece, piece, ← intervalIntegral.integral_comp_neg]
  refine intervalIntegral.integral_congr fun g _ => ?_
  change exp (-b * g) = exp (b * -g); congr 1; ring

lemma cont_piece (lo hi : ℝ) : Continuous (piece lo hi) :=
  intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (f := fun b g => exp (b * g)) (by fun_prop) _ _

/-! ## Theorem 6 -/

section Items

variable {ι φ : Type*} [Fintype ι] [Fintype φ]

/-- What was watched and seen. Each piece `j` is a stretch of the time that an item was watched, from the time `lo j` since its last service to `hi j`, `w j` items of the kind; a service, or the entry, begins a new one. Each failure `i`, `n i` of them, came at the
time `s i` since the last service. -/
structure Watched (ι φ : Type*) where
  lo : ι → ℝ
  hi : ι → ℝ
  w : ι → ℝ
  s : φ → ℝ
  n : φ → ℝ

variable (D : Watched ι φ)

/-- The sum of the effective ages gone through, `V` of the page. -/
noncomputable def Watched.V (b : ℝ) : ℝ := ∑ j, D.w j * piece (D.lo j) (D.hi j) b
def Watched.N : ℝ := ∑ i, D.n i
def Watched.Z : ℝ := ∑ i, D.n i * D.s i

/-- The log-likelihood at the log `a` of the rate of the Exponential life and at `b`: a failure adds the log of its hazard, `a + b s`; all the time watched takes away the cumulative hazard. -/
noncomputable def Watched.ell (x : ℝ × ℝ) : ℝ := D.N * x.1 + x.2 * D.Z - exp x.1 * D.V x.2

/-- The data make sense: every stretch has some length, weights are above 0, and each failure came at a time since a service at which some item was watched. -/
structure Watched.Legal : Prop where
  order : ∀ j, D.lo j < D.hi j
  weight : ∀ j, 0 < D.w j
  count : ∀ i, 0 < D.n i
  seen : ∀ i, ∃ j, D.lo j ≤ D.s i ∧ D.s i ≤ D.hi j

/-- `lowest` and `highest` are the least and the greatest time since a service at which any item was watched. -/
def Watched.Ends (lowest highest : ℝ) : Prop :=
  (∀ j, lowest ≤ D.lo j) ∧ (∃ j, D.lo j = lowest) ∧ (∀ j, D.hi j ≤ highest) ∧ ∃ j, D.hi j = highest

variable {D} {s0 s1 : ℝ}

lemma V_pos (h : D.Legal) (he : D.Ends s0 s1) (b : ℝ) : 0 < D.V b := by
  obtain ⟨j, _⟩ := he.2.1
  exact Finset.sum_pos (fun j _ => mul_pos (h.weight j) (piece_pos (h.order j) b)) ⟨j, Finset.mem_univ j⟩

lemma cont_V : Continuous D.V := continuous_finsetSum _ fun j _ => continuous_const.mul (cont_piece _ _)

/-- `e^a V(b)` is strictly convex in the two, and so the log-likelihood is strictly concave. -/
lemma ell_strict (h : D.Legal) (he : D.Ends s0 s1) : StrictConcaveOn ℝ univ D.ell := by
  refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
  have e : ∀ x : ℝ × ℝ, exp x.1 * D.V x.2 = ∑ j, D.w j * ∫ g in D.lo j..D.hi j, exp (x.1 + x.2 * g) := fun x => by
    rw [Watched.V, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [exp_add]
    rw [intervalIntegral.integral_const_mul, piece]; ring
  have each : ∀ j, ∫ g in D.lo j..D.hi j, exp ((a • x + b • y).1 + (a • x + b • y).2 * g) <
      a * (∫ g in D.lo j..D.hi j, exp (x.1 + x.2 * g)) + b * ∫ g in D.lo j..D.hi j, exp (y.1 + y.2 * g) := fun j => by
    have c : ∀ x : ℝ × ℝ, Continuous fun g : ℝ => exp (x.1 + x.2 * g) := fun x => by fun_prop
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_add (((c x).const_mul a).intervalIntegrable _ _) (((c y).const_mul b).intervalIntegrable _ _)]
    have r : ∀ g : ℝ, (a • x + b • y).1 + (a • x + b • y).2 * g = a * (x.1 + x.2 * g) + b * (y.1 + y.2 * g) := fun g => by
      simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
    -- at one of the two ends the two lines are apart
    obtain ⟨g, hg, hne⟩ : ∃ g ∈ Icc (D.lo j) (D.hi j), x.1 + x.2 * g ≠ y.1 + y.2 * g := by
      by_contra hc
      push Not at hc
      have h1 := hc _ (left_mem_Icc.2 (h.order j).le)
      have h2 := hc _ (right_mem_Icc.2 (h.order j).le)
      have h3 : (x.2 - y.2) * (D.hi j - D.lo j) = 0 := by linear_combination h2 - h1
      have h4 : x.2 = y.2 := sub_eq_zero.1 ((mul_eq_zero.1 h3).resolve_right (sub_ne_zero.2 (h.order j).ne'))
      rw [h4] at h1
      exact hxy (Prod.ext (by linarith) h4)
    refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt (h.order j) (by fun_prop) (by fun_prop) (fun g _ => ?_) ⟨g, hg, ?_⟩
    · rw [r]; simpa using convexOn_exp.2 (mem_univ (x.1 + x.2 * g)) (mem_univ (y.1 + y.2 * g)) ha.le hb.le hab
    · rw [r]; simpa using strictConvexOn_exp.2 (mem_univ (x.1 + x.2 * g)) (mem_univ (y.1 + y.2 * g)) hne ha hb hab
  obtain ⟨j0, _⟩ := he.2.1
  have total : exp (a • x + b • y).1 * D.V (a • x + b • y).2 < a * (exp x.1 * D.V x.2) + b * (exp y.1 * D.V y.2) := by
    rw [e, e, e, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_lt_sum_of_nonempty ⟨j0, Finset.mem_univ j0⟩ fun j _ => ?_
    have := mul_lt_mul_of_pos_left (each j) (h.weight j)
    linarith
  have l1 : (a • x + b • y).1 = a * x.1 + b * y.1 := by simp
  have l2 : (a • x + b • y).2 = a * x.2 + b * y.2 := by simp
  simp only [Watched.ell, smul_eq_mul]
  rw [l1, l2] at total ⊢
  linarith

/-- At the best `a`: what is left as a function of `b`. -/
noncomputable def Watched.prof (D : Watched ι φ) (b : ℝ) : ℝ := b * D.Z - D.N * log (D.V b)

lemma ell_le_prof (hN : 0 < D.N) (h : D.Legal) (he : D.Ends s0 s1) (a b : ℝ) :
    D.ell (a, b) ≤ D.prof b + (D.N * log D.N - D.N) ∧ D.ell (log (D.N / D.V b), b) = D.prof b + (D.N * log D.N - D.N) := by
  have hV := V_pos h he b
  constructor
  · have h1 : log (exp a * D.V b / D.N) ≤ exp a * D.V b / D.N - 1 := log_le_sub_one_of_pos (by positivity)
    rw [log_div (by positivity) hN.ne', log_mul (exp_pos _).ne' hV.ne', log_exp] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hN.le
    have h3 : D.N * (exp a * D.V b / D.N - 1) = exp a * D.V b - D.N := by field_simp
    simp only [Watched.ell, Watched.prof]; linarith
  · simp only [Watched.ell, Watched.prof]
    rw [exp_log (by positivity), log_div hN.ne' hV.ne']; field_simp; ring

/-- If some failure came at a time since a service below the greatest at which any item was watched, the profile goes to minus infinity as `b` grows. -/
lemma prof_right (h : D.Legal) (he : D.Ends s0 s1) (hf : ∃ i, D.s i < s1) : Tendsto D.prof atTop atBot := by
  obtain ⟨i0, hi0⟩ := hf
  obtain ⟨j, hj⟩ := he.2.2.2
  have hle : ∀ i, D.s i ≤ s1 := fun i => by obtain ⟨k, _, hk⟩ := h.seen i; exact hk.trans (he.2.2.1 k)
  have hN : 0 < D.N := Finset.sum_pos (fun i _ => h.count i) ⟨i0, Finset.mem_univ i0⟩
  have hZ : D.Z < D.N * s1 := by
    rw [Watched.Z, Watched.N, Finset.sum_mul]
    exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (hle i) (h.count i).le) ⟨i0, Finset.mem_univ i0, mul_lt_mul_of_pos_left hi0 (h.count i0)⟩
  -- a little below the end
  set e := min (D.hi j - D.lo j) ((D.N * s1 - D.Z) / (2 * D.N)) with hedef
  have hd : 0 < D.N * s1 - D.Z := by linarith
  have he0 : 0 < e := lt_min (sub_pos.2 (h.order j)) (by positivity)
  have he2 : D.N * e ≤ (D.N * s1 - D.Z) / 2 := by
    have := mul_le_mul_of_nonneg_left (min_le_right (D.hi j - D.lo j) ((D.N * s1 - D.Z) / (2 * D.N))) hN.le
    calc _ ≤ D.N * ((D.N * s1 - D.Z) / (2 * D.N)) := this
      _ = _ := by field_simp
  have low : ∀ b, 0 ≤ b → log (D.w j * e) + b * (s1 - e) ≤ log (D.V b) := fun b hb => by
    have h1 : D.w j * (e * exp (b * (s1 - e))) ≤ D.V b := by
      have := piece_ge (h.order j) hb he0 (min_le_left _ _)
      rw [hj] at this
      calc _ ≤ D.w j * piece (D.lo j) (D.hi j) b := mul_le_mul_of_nonneg_left (by rw [hj]; exact this) (h.weight j).le
        _ ≤ _ := Finset.single_le_sum (f := fun j => D.w j * piece (D.lo j) (D.hi j) b) (fun k _ => (mul_pos (h.weight k) (piece_pos (h.order k) b)).le) (Finset.mem_univ j)
    have := log_le_log (by have := h.weight j; positivity) h1
    rwa [← mul_assoc, log_mul (by have := h.weight j; positivity) (exp_pos _).ne', log_exp] at this
  have up : ∀ b, 0 ≤ b → D.prof b ≤ -((D.N * s1 - D.Z) / 2) * b + -(D.N * log (D.w j * e)) := fun b hb => by
    have h1 := mul_le_mul_of_nonneg_left (low b hb) hN.le
    have h2 := mul_le_mul_of_nonneg_left he2 hb
    unfold Watched.prof; nlinarith
  have lim : Tendsto (fun b : ℝ => -((D.N * s1 - D.Z) / 2) * b + -(D.N * log (D.w j * e))) atTop atBot :=
    tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atTop_of_neg (by linarith))
  exact tendsto_atBot_mono' _ (by filter_upwards [eventually_ge_atTop 0] with b hb using up b hb) lim

/-- The same data with the time since a service counted the other way. -/
def Watched.mirror (D : Watched ι φ) : Watched ι φ := ⟨fun j => -D.hi j, fun j => -D.lo j, D.w, fun i => -D.s i, D.n⟩

lemma V_mirror (b : ℝ) : D.mirror.V b = D.V (-b) := by
  simp only [Watched.V, Watched.mirror, piece_neg]

lemma prof_mirror (b : ℝ) : D.mirror.prof b = D.prof (-b) := by
  have h1 : D.mirror.Z = -D.Z := by simp [Watched.Z, Watched.mirror]
  have h2 : D.mirror.N = D.N := rfl
  simp only [Watched.prof, V_mirror, h1, h2]; ring

lemma mirror_legal (h : D.Legal) : D.mirror.Legal where
  order j := neg_lt_neg (h.order j)
  weight := h.weight
  count := h.count
  seen i := by obtain ⟨k, h1, h2⟩ := h.seen i; exact ⟨k, neg_le_neg h2, neg_le_neg h1⟩

lemma mirror_ends (he : D.Ends s0 s1) : D.mirror.Ends (-s1) (-s0) :=
  ⟨fun j => neg_le_neg (he.2.2.1 j), by obtain ⟨j, hj⟩ := he.2.2.2; exact ⟨j, congrArg Neg.neg hj⟩, fun j => neg_le_neg (he.1 j),
    by obtain ⟨j, hj⟩ := he.2.1; exact ⟨j, congrArg Neg.neg hj⟩⟩

/-- And as `b` goes to minus infinity, if some failure came above the least. -/
lemma prof_left (h : D.Legal) (he : D.Ends s0 s1) (hf : ∃ i, s0 < D.s i) : Tendsto D.prof atBot atBot := by
  have := (prof_right (mirror_legal h) (mirror_ends he) (by obtain ⟨i, hi⟩ := hf; exact ⟨i, neg_lt_neg hi⟩)).comp tendsto_neg_atBot_atTop
  refine this.congr fun b => ?_
  rw [Function.comp_apply, prof_mirror, neg_neg]

/-- If every failure came at the greatest time since a service, a larger `b` is always better. -/
lemma prof_rises (h : D.Legal) (he : D.Ends s0 s1) (hN : 0 < D.N) (hf : ∀ i, D.s i = s1) {b c : ℝ} (hbc : b < c) : D.prof b < D.prof c := by
  have hZ : D.Z = D.N * s1 := by rw [Watched.Z, Watched.N, Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by rw [hf i]
  have e : ∀ b, D.prof b = -(D.N * log (∑ j, D.w j * ∫ g in D.lo j..D.hi j, exp (b * (g - s1)))) := fun b => by
    have h1 : ∑ j, D.w j * ∫ g in D.lo j..D.hi j, exp (b * (g - s1)) = exp (-(b * s1)) * D.V b := by
      rw [Watched.V, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      have h2 : ∀ g, exp (-(b * s1)) * exp (b * g) = exp (b * (g - s1)) := fun g => by rw [← exp_add]; congr 1; ring
      have h3 : exp (-(b * s1)) * ∫ g in D.lo j..D.hi j, exp (b * g) = ∫ g in D.lo j..D.hi j, exp (b * (g - s1)) := by
        rw [← intervalIntegral.integral_const_mul]; simp only [h2]
      rw [← h3, piece]; ring
    rw [h1, log_mul (exp_pos _).ne' (V_pos h he b).ne', log_exp, Watched.prof, hZ]; ring
  obtain ⟨j0, _⟩ := he.2.1
  have each : ∀ j, ∫ g in D.lo j..D.hi j, exp (c * (g - s1)) < ∫ g in D.lo j..D.hi j, exp (b * (g - s1)) := fun j => by
    have hj := he.2.2.1 j
    refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt (h.order j) (by fun_prop) (by fun_prop) (fun g hg => ?_)
      ⟨D.lo j, left_mem_Icc.2 (h.order j).le, ?_⟩
    · exact exp_le_exp.2 (mul_le_mul_of_nonpos_right hbc.le (by linarith [hg.2]))
    · exact exp_lt_exp.2 (mul_lt_mul_of_neg_right hbc (by linarith [h.order j]))
  have pos : ∀ b, 0 < ∑ j, D.w j * ∫ g in D.lo j..D.hi j, exp (b * (g - s1)) := fun b =>
    Finset.sum_pos (fun j _ => mul_pos (h.weight j) (intervalIntegral.intervalIntegral_pos_of_pos ((by fun_prop : Continuous fun g : ℝ => exp (b * (g - s1))).intervalIntegrable _ _)
      (fun _ => exp_pos _) (h.order j))) ⟨j0, Finset.mem_univ j0⟩
  have hlt := Finset.sum_lt_sum_of_nonempty (s := Finset.univ) ⟨j0, Finset.mem_univ j0⟩ fun j _ => mul_lt_mul_of_pos_left (each j) (h.weight j)
  rw [e b, e c, neg_lt_neg_iff]
  exact mul_lt_mul_of_pos_left (log_lt_log (pos c) hlt) hN

/-- And if every failure came at the least, a smaller one. -/
lemma prof_falls (h : D.Legal) (he : D.Ends s0 s1) (hN : 0 < D.N) (hf : ∀ i, D.s i = s0) {b c : ℝ} (hbc : b < c) : D.prof c < D.prof b := by
  have := prof_rises (mirror_legal h) (mirror_ends he) hN (fun i => congrArg Neg.neg (hf i)) (neg_lt_neg hbc)
  rwa [prof_mirror, prof_mirror, neg_neg, neg_neg] at this

/-- **Theorem 6** of equivalence_ageing.rst (Exponential life, exponential rate). For failures and units running, and late entry or not: there is a best answer if and only if some failure came at a time since a service below the greatest at which any item was watched, and some
at one above the least. It is the only one, and a point near which nothing is higher is the best answer. -/
theorem service_exponential (h : D.Legal) (he : D.Ends s0 s1) :
    ((∃ x, ∀ y, D.ell y ≤ D.ell x) ↔ (∃ i, D.s i < s1) ∧ ∃ i, s0 < D.s i) ∧
      (∀ x, IsLocalMax D.ell x → ∀ y, y ≠ x → D.ell y < D.ell x) := by
  have strict := ell_strict h he
  refine ⟨⟨fun ⟨x, hx⟩ => ?_, fun ⟨h1, h2⟩ => ?_⟩, fun x hloc y hyx => ?_⟩
  · -- without a failure a smaller rate is always better
    have hN : 0 < D.N := by
      by_contra hc
      have hemp : IsEmpty φ := by
        by_contra hne
        rw [not_isEmpty_iff] at hne
        obtain ⟨i⟩ := hne
        exact hc (Finset.sum_pos (fun i _ => h.count i) ⟨i, Finset.mem_univ i⟩)
      have n0 : D.N = 0 := by simp [Watched.N]
      have z0 : D.Z = 0 := by simp [Watched.Z]
      have h1 := hx (x.1 - 1, x.2)
      simp only [Watched.ell, n0, z0, zero_mul, mul_zero, add_zero, zero_sub, neg_le_neg_iff] at h1
      have h2 : exp (x.1 - 1) < exp x.1 := exp_lt_exp.2 (by linarith)
      have h3 := mul_lt_mul_of_pos_right h2 (V_pos h he x.2)
      linarith
    obtain ⟨i0⟩ : Nonempty φ := by
      by_contra hc
      rw [not_nonempty_iff] at hc
      simp [Watched.N] at hN
    -- a `b` with a better profile would make a better point
    have no : ∀ c, D.prof c ≤ D.prof x.2 := fun c => by
      have h2 := (ell_le_prof hN h he x.1 x.2).1
      have h3 := (ell_le_prof hN h he 0 c).2
      have h4 := hx (log (D.N / D.V c), c)
      rw [h3] at h4
      linarith
    constructor
    · by_contra hc
      push Not at hc
      have hall : ∀ i, D.s i = s1 := fun i => le_antisymm (by obtain ⟨k, _, hk⟩ := h.seen i; exact hk.trans (he.2.2.1 k)) (hc i)
      exact absurd (prof_rises h he hN hall (lt_add_one x.2)) (not_lt.2 (no _))
    · by_contra hc
      push Not at hc
      have hall : ∀ i, D.s i = s0 := fun i => le_antisymm (hc i) (by obtain ⟨k, hk, _⟩ := h.seen i; exact (he.1 k).trans hk)
      exact absurd (prof_falls h he hN hall (sub_one_lt x.2)) (not_lt.2 (no _))
  · obtain ⟨i0, _⟩ := h1
    have hN : 0 < D.N := Finset.sum_pos (fun i _ => h.count i) ⟨i0, Finset.mem_univ i0⟩
    have cont : Continuous D.prof := (continuous_id.mul continuous_const).sub (continuous_const.mul (cont_V.log fun b => (V_pos h he b).ne'))
    have lim : Tendsto D.prof (cocompact ℝ) atBot := by
      rw [cocompact_eq_atBot_atTop]
      exact (prof_left h he h2).sup (prof_right h he ⟨i0, ‹_›⟩)
    obtain ⟨b, hb⟩ := cont.exists_forall_ge lim
    refine ⟨(log (D.N / D.V b), b), fun y => ?_⟩
    rw [(ell_le_prof hN h he 0 b).2]
    exact ((ell_le_prof hN h he y.1 y.2).1).trans (by linarith [hb y.2])
  · have hmax := IsMaxOn.of_isLocalMaxOn_of_concaveOn (mem_univ x) (hloc.isLocalMaxOn univ) strict.concaveOn
    have hle : D.ell y ≤ D.ell x := hmax (mem_univ y)
    rcases hle.lt_or_eq with h1 | h1
    · exact h1
    · have hm := strict.2 (mem_univ x) (mem_univ y) (Ne.symm hyx) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
      have : D.ell ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) ≤ D.ell x := hmax (mem_univ _)
      simp only [smul_eq_mul] at hm
      linarith

end Items

end Surpyval.EquivalenceService

#print axioms Surpyval.EquivalenceService.service_exponential
