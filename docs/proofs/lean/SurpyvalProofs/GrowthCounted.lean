import SurpyvalProofs.GrowthExact
import SurpyvalProofs.GrowthShorter

/-!
# Growth models: counts, every system watched over the same time

Theorem 3 of `docs/proofs/growth.rst`, for counts and failures at known times. `growth_counted_same`: one stretch, the same for all systems. `growth_counted_all`: if every event is counted over the whole of it every shape is as good (Different stretches are in `GrowthStretches.lean`.)
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthCounted

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthEnds GrowthExact GrowthShorter

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-! ## The variance over all that was watched -/

/-- About any other number than the mean it is more. -/
lemma about_mean {μ : Measure ℝ} (hμ : μ ≠ 0) {s : ℝ} (hs : s ∈ Dm (fun z => z) μ) (c : ℝ) : vr (fun z => z) μ s * it (fun z => z) μ s ≤ ∫ z, (z - c) ^ 2 * exp (s * z) ∂μ := by
  have p := it_pos hμ hs
  have j := fun n => integrable_pow_mul_exp_of_mem_interior_integrableExpSet hs n
  have j0 : Integrable (fun z => exp (s * z)) μ := by simpa using j 0
  have j1 : Integrable (fun z => z * exp (s * z)) μ := by simpa using j 1
  have ex : ∀ c : ℝ, ∫ z, (z - c) ^ 2 * exp (s * z) ∂μ = (∫ z, z ^ 2 * exp (s * z) ∂μ) - 2 * c * (∫ z, z * exp (s * z) ∂μ) + c ^ 2 * it (fun z => z) μ s := fun c => by
    have i : Integrable (fun z => z ^ 2 * exp (s * z) - 2 * c * (z * exp (s * z))) μ := (j 2).sub (j1.const_mul _)
    rw [it, ← integral_const_mul, ← integral_const_mul, ← integral_sub (j 2) (j1.const_mul _), ← integral_add i (j0.const_mul _)]
    congr 1; funext z; ring
  have m : mn (fun z => z) μ s * it (fun z => z) μ s = ∫ z, z * exp (s * z) ∂μ := div_mul_cancel₀ _ p.ne'
  rw [vr, div_mul_cancel₀ _ p.ne', ex, ex, ← m]
  nlinarith [mul_nonneg p.le (sq_nonneg (mn (fun z => z) μ s - c))]

/-- It is at least the least of those over the stretches, and more if one of them is. -/
lemma vW_ge (h : D.Legal) {s : ℝ} (hs : s ∈ K.shapes) {m : ℝ} (hm : ∀ j, m ≤ vr (fun z => z) (Tm K (D.a j) (D.e j)) s) : m ≤ vW K D s ∧ ((∃ j, m < vr (fun z => z) (Tm K (D.a j) (D.e j)) s) → m < vW K D s) := by
  have ab : Able K D s := Or.inl hs
  have p := it_pos (Wm_ne (K := K) h) (dm_W h ab)
  have dj := fun j => dm_of (K := K) (h.watch j) (Or.inl hs)
  have pj := fun j => it_pos (Tm_ne (K := K) (h.watch j)) (dj j)
  have e : vW K D s * it (fun z => z) (Wm K D) s = ∑ j, ∫ z, (z - mW K D s) ^ 2 * exp (s * z) ∂(Tm K (D.a j) (D.e j)) := by
    unfold vW; rw [vr, div_mul_cancel₀ _ p.ne']
    unfold Wm
    refine integral_finsetSum_measure fun j _ => ?_
    have j2 := fun n => integrable_pow_mul_exp_of_mem_interior_integrableExpSet (dj j) n
    have := ((j2 2).sub ((j2 1).const_mul (2 * mW K D s))).add ((j2 0).const_mul (mW K D s ^ 2))
    refine this.congr (Eventually.of_forall fun z => ?_)
    show z ^ 2 * exp (s * z) - 2 * mW K D s * (z ^ 1 * exp (s * z)) + mW K D s ^ 2 * (z ^ 0 * exp (s * z)) = (z - mW K D s) ^ 2 * exp (s * z)
    ring
  have b := fun j => about_mean (Tm_ne (K := K) (h.watch j)) (dj j) (mW K D s)
  have c := fun j => mul_le_mul_of_nonneg_right (hm j) (pj j).le
  have ei := it_W (K := K) h ab
  constructor
  · have : m * it (fun z => z) (Wm K D) s ≤ vW K D s * it (fun z => z) (Wm K D) s := by
      rw [e, ei, Finset.mul_sum]; exact Finset.sum_le_sum fun j _ => (c j).trans (b j)
    exact le_of_mul_le_mul_right this p
  · rintro ⟨j, hj⟩
    have : m * it (fun z => z) (Wm K D) s < vW K D s * it (fun z => z) (Wm K D) s := by
      rw [e, ei, Finset.mul_sum]
      exact Finset.sum_lt_sum (fun j _ => (c j).trans (b j)) ⟨j, Finset.mem_univ j, (mul_lt_mul_of_pos_right hj (pj j)).trans_le (b j)⟩
    exact lt_of_mul_lt_mul_right this p.le

/-- If every counted interval has at most the variance of all that was watched, and an event has less, the slope of `P` falls. -/
lemma fall_of_less (h : D.Legal) (le : ∀ s ∈ K.shapes, ∀ k, vI K D k s ≤ vW K D s) (lt : Nonempty ι ∨ ∃ k, ∀ s ∈ K.shapes, vI K D k s < vW K D s) : StrictAntiOn (slopeP K D) K.shapes := by
  refine strictAntiOn_of_deriv_neg shapes_convex (fun s hs => (prof_slopes h (Or.inl hs)).2.continuousAt.continuousWithinAt) fun s hs => ?_
  have hs := interior_subset hs
  rw [(prof_slopes h (Or.inl hs)).2.deriv]
  have vp : 0 < vW K D s := vr_pos (z := fun z : ℝ => z) (Wm_ne (K := K) h) (dm_W h (Or.inl hs)) (Wm_spread h)
  have a : ∑ k, D.n k * vI K D k s ≤ (∑ k, D.n k) * vW K D s := by
    rw [Finset.sum_mul]; exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (le s hs k) (h.n_pos k).le
  have w0 : 0 ≤ ∑ i, D.w i := Finset.sum_nonneg fun i _ => (h.w_pos i).le
  unfold bendP History.N
  rcases lt with ⟨⟨i⟩⟩ | ⟨k, hk⟩
  · have := mul_pos (Finset.sum_pos (fun i _ => h.w_pos i) ⟨i, Finset.mem_univ i⟩) vp
    linarith
  · have : ∑ k, D.n k * vI K D k s < (∑ k, D.n k) * vW K D s := by
      rw [Finset.sum_mul]
      exact Finset.sum_lt_sum (fun k _ => mul_le_mul_of_nonneg_left (le s hs k) (h.n_pos k).le) ⟨k, Finset.mem_univ k, mul_lt_mul_of_pos_left (hk s hs) (h.n_pos k)⟩
    have := mul_nonneg w0 vp.le
    linarith

/-! ## The conditions -/

/-- The first condition: each counted event put at the mean that the limiting rate gives it. A power law with a system watched from the time 0 meets it. -/
def FirstCond (K : Kind) (D : History ι κ σ) : Prop := K = .cox ∨ (K = .power ∧ ∃ j, D.a j = 0) ∨ D.N * muW K D < ∑ i, D.w i * K.z (D.x i) + ∑ k, D.n k * meanH K (D.l k) (D.r k)

/-- Some event has a time, or an interval, that does not reach the last instant watched. -/
def NotLast (D : History ι κ σ) : Prop := (∃ i j, D.x i < D.e j) ∨ ∃ k j, D.r k < D.e j

/-- Some event has one that does not reach the first. -/
def NotFirst (D : History ι κ σ) : Prop := (∃ i j, D.a j < D.x i) ∨ ∃ k j, D.a j < D.l k

/-- The second condition: some event does not reach the instant at which `z` is greatest, and for `CoxLewis` some event does not reach the other end. -/
def SecondCond : Kind → History ι κ σ → Prop
  | .goel, D => NotFirst D
  | .yamada, D => NotFirst D
  | .rayleigh, D => NotFirst D
  | .power, D => NotLast D
  | .cox, D => NotLast D ∧ NotFirst D

lemma miss_times (h : D.Legal) (ht : Timed K D) : 0 < miss K D h ↔ (match K with | .goel => NotFirst D | .yamada => NotFirst D | .rayleigh => NotFirst D | .power => NotLast D | .cox => NotLast D) := by
  rw [miss_pos_iff h ht]
  have e0 := fun j => (h.a_nonneg j).trans_lt (h.a_lt j)
  have r0 := fun k => (h.l_nonneg k).trans_lt (h.l_lt k)
  have x0 : ∀ i, 0 ≤ D.x i := fun i => by obtain ⟨j, h1, -⟩ := h.x_in i; exact (h.a_nonneg j).trans h1
  have lt : ∀ c : ℝ, c < top K D h ↔ ∃ j, c < (span K (D.a j) (D.e j)).hi := fun c => by
    unfold top; rw [Finset.lt_sup'_iff]; simp
  simp only [lt]
  cases K <;> simp only [Kind.z, span, NotFirst, NotLast]
  · refine or_congr (exists₂_congr fun i j => by constructor <;> intro <;> linarith) (exists₂_congr fun k j => by constructor <;> intro <;> linarith)
  · refine or_congr (exists₂_congr fun i j => by constructor <;> intro <;> linarith) (exists₂_congr fun k j => by constructor <;> intro <;> linarith)
  · have sq : ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → (-p ^ 2 / 2 < -q ^ 2 / 2 ↔ q < p) := fun p q hp hq => by
      rw [div_lt_div_iff_of_pos_right two_pos, neg_lt_neg_iff]; exact sq_lt_sq₀ hq hp
    exact or_congr (exists₂_congr fun i j => sq _ _ (x0 i) (h.a_nonneg j)) (exists₂_congr fun k j => sq _ _ (h.l_nonneg k) (h.a_nonneg j))
  · have xp : ∀ i, 0 < D.x i := fun i => (ht i).resolve_right (by simp)
    exact or_congr (exists₂_congr fun i j => log_lt_log_iff (xp i) (e0 j)) (exists₂_congr fun k j => log_lt_log_iff (r0 k) (e0 j))

/-- What Theorem 3 says of the best curve, once the slope of `P` is known to fall. -/
lemma best_of_fall (h : D.Legal) (ht : Timed K D) (fall : StrictAntiOn (slopeP K D) K.shapes) (h0 : K = .power → (∃ j, D.a j = 0) → NotFrom0 D) :
    ((∃ A s, BestCurve K D A s) ↔ FirstCond K D ∧ SecondCond K D) ∧ ∀ A s, BestCurve K D A s → OnePeak K D A s := by
  refine ⟨?_, fun A s hb => one_peak_of h ht fall hb⟩
  rw [best_iff_turns h fall ht, below_iff h fall, miss_times h ht]
  -- the lower end, for all but `CoxLewis`
  have low : K ≠ .cox → ((∃ s ∈ K.shapes, 0 < slopeP K D s) ↔ FirstCond K D) := fun hK => by
    unfold FirstCond
    rw [or_iff_right hK]
    by_cases hp : K = .power ∧ ∃ j, D.a j = 0
    · refine iff_of_true ?_ (Or.inl hp)
      obtain ⟨e, j, hj⟩ := hp
      subst e
      exact above_from0 h hj (h0 rfl ⟨j, hj⟩)
    · have hl : Late K D := fun e j hj => hp ⟨e, j, hj⟩
      rw [or_iff_right hp, above_iff h fall hK hl, growth_slope_zero h hl]
      unfold Zx; constructor <;> intro <;> linarith
  cases K with
  | goel => exact and_congr (low (by simp)) Iff.rfl
  | yamada => exact and_congr (low (by simp)) Iff.rfl
  | rayleigh => exact and_congr (low (by simp)) Iff.rfl
  | power => exact and_congr (low (by simp)) Iff.rfl
  | cox =>
    rw [above_cox h fall]
    have f1 : FirstCond .cox D := Or.inl rfl
    rw [and_iff_right f1]
    show _ ∧ NotLast D ↔ NotLast D ∧ NotFirst D
    rw [and_comm]
    refine and_congr_right fun _ => ?_
    have xl : ∀ i, firstSeen D h ≤ D.x i := fun i => by
      obtain ⟨j, h1, -⟩ := h.x_in i; exact (Finset.inf'_le _ (Finset.mem_univ j)).trans h1
    have kl : ∀ k, firstSeen D h ≤ D.l k := fun k => by
      obtain ⟨j, h1, -⟩ := h.k_in k; exact (Finset.inf'_le _ (Finset.mem_univ j)).trans h1
    have n1 := fun i => mul_nonneg (h.w_pos i).le (sub_nonneg.2 (xl i))
    have n2 := fun k => mul_nonneg (h.n_pos k).le (sub_nonneg.2 (kl k))
    have lt : ∀ c : ℝ, firstSeen D h < c ↔ ∃ j, D.a j < c := fun c => by unfold firstSeen; rw [Finset.inf'_lt_iff]; simp
    unfold NotFirst
    constructor
    · intro hp
      by_contra hcon
      push Not at hcon
      have z1 : ∀ i, D.w i * (D.x i - firstSeen D h) = 0 := fun i => by
        have : D.x i ≤ firstSeen D h := by by_contra hc; push Not at hc; obtain ⟨j, hj⟩ := (lt _).1 hc; exact absurd (hcon.1 i j) (not_le.2 hj)
        rw [le_antisymm this (xl i), sub_self, mul_zero]
      have z2 : ∀ k, D.n k * (D.l k - firstSeen D h) = 0 := fun k => by
        have : D.l k ≤ firstSeen D h := by by_contra hc; push Not at hc; obtain ⟨j, hj⟩ := (lt _).1 hc; exact absurd (hcon.2 k j) (not_le.2 hj)
        rw [le_antisymm this (kl k), sub_self, mul_zero]
      rw [Finset.sum_eq_zero fun i _ => z1 i, Finset.sum_eq_zero fun k _ => z2 k] at hp
      linarith
    · rintro (⟨i, j, hij⟩ | ⟨k, j, hkj⟩)
      · exact add_pos_of_pos_of_nonneg (Finset.sum_pos' (fun i _ => n1 i) ⟨i, Finset.mem_univ i, mul_pos (h.w_pos i) (sub_pos.2 ((lt _).2 ⟨j, hij⟩))⟩) (Finset.sum_nonneg fun k _ => n2 k)
      · exact add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun i _ => n1 i) (Finset.sum_pos' (fun k _ => n2 k) ⟨k, Finset.mem_univ k, mul_pos (h.n_pos k) (sub_pos.2 ((lt _).2 ⟨j, hkj⟩))⟩)

/-- A slope that falls is a strictly concave `P`. -/
lemma concave_of_fall (h : D.Legal) (fall : StrictAntiOn (slopeP K D) K.shapes) : StrictConcaveOn ℝ K.shapes (prof K D) := by
  refine StrictAntiOn.strictConcaveOn_of_deriv shapes_convex (prof_cont h fall) ?_
  rw [shapes_open.interior_eq]
  intro x hx y hy hxy
  rw [(prof_slopes h (Or.inl hx)).1.deriv, (prof_slopes h (Or.inl hy)).1.deriv]
  exact fall hx hy hxy

/-! ## The same stretch for all -/

/-- **Theorem 3** of growth.rst. Every system is watched from `a` to `e`, and not every event is counted over the whole of it; for a power law watched from 0 some event is not counted from 0. Then `P` is strictly concave, there is a best fit exactly under the two conditions, and it is the one peak. -/
theorem growth_counted_same (h : D.Legal) (ht : Timed K D) {a e : ℝ} (ha : ∀ j, D.a j = a) (he : ∀ j, D.e j = e) (hn : Nonempty ι ∨ ∃ k, D.l k ≠ a ∨ D.r k ≠ e) (h0 : K = .power → a = 0 → NotFrom0 D) :
    StrictConcaveOn ℝ K.shapes (prof K D) ∧ ((∃ A s, BestCurve K D A s) ↔ FirstCond K D ∧ SecondCond K D) ∧ ∀ A s, BestCurve K D A s → OnePeak K D A s := by
  obtain ⟨j0⟩ := h.someW
  have T : Times a e := by have := h.watch j0; rwa [ha, he] at this
  have wi : ∀ s ∈ K.shapes, vr (fun z => z) (Tm K a e) s ≤ vW K D s := fun s hs => (vW_ge h hs fun j => by rw [ha, he]).1
  have sh := fun k s (hs : s ∈ K.shapes) => vr_shorter (K := K) (s := s) T (h.cell k) (by obtain ⟨j, h1, -⟩ := h.k_in k; rwa [ha] at h1) (by obtain ⟨j, -, h2⟩ := h.k_in k; rwa [he] at h2) (dm_of T (Or.inl hs)) (dm_of (h.cell k) (Or.inl hs))
  have fall : StrictAntiOn (slopeP K D) K.shapes := by
    refine fall_of_less h (fun s hs k => ((sh k s hs).1).trans (wi s hs)) ?_
    by_cases hp : K = .power ∧ a = 0
    · rcases h0 hp.1 hp.2 with hi | ⟨k, hk⟩
      · exact Or.inl hi
      · exact Or.inr ⟨k, fun s hs => ((sh k s hs).2 (fun _ => hk) (Or.inl (by rw [hp.2]; exact hk))).trans_le (wi s hs)⟩
    · rcases hn with hi | ⟨k, hk⟩
      · exact Or.inl hi
      · refine Or.inr ⟨k, fun s hs => ((sh k s hs).2 (fun e1 e2 => hp ⟨e1, ?_⟩) hk).trans_le (wi s hs)⟩
        obtain ⟨j, h1, -⟩ := h.k_in k
        rw [ha] at h1; exact le_antisymm (by linarith) T.1
  refine ⟨concave_of_fall h fall, best_of_fall h ht fall fun e1 ⟨j, hj⟩ => h0 e1 (by rw [← ha j]; exact hj)⟩

/-- **Theorem 3** of growth.rst: if every event is counted over the whole stretch, every shape is as good as every other. -/
theorem growth_counted_all [IsEmpty ι] (h : D.Legal) {a e : ℝ} (ha : ∀ j, D.a j = a) (he : ∀ j, D.e j = e) (hl : ∀ k, D.l k = a) (hr : ∀ k, D.r k = e) {s : ℝ} (hs : s ∈ K.shapes) :
    prof K D s = -(D.N * log (Fintype.card σ)) := by
  obtain ⟨j0⟩ := h.someW
  have T : Times a e := by have := h.watch j0; rwa [ha, he] at this
  have p := it_pos (Tm_ne (K := K) T) (dm_of T (Or.inl hs))
  have c0 : 0 < (Fintype.card σ : ℝ) := by exact_mod_cast Fintype.card_pos_iff.2 ⟨j0⟩
  have eW : lW K D s = log (Fintype.card σ) + lg (fun z => z) (Tm K a e) s := by
    unfold lW lg
    rw [it_W h (Or.inl hs)]
    simp only [ha, he, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [log_mul c0.ne' p.ne']
  have eN : D.N = ∑ k, D.n k := by unfold History.N; rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty, zero_add]
  unfold prof Zx lI
  simp only [hl, hr]
  rw [eW, Finset.univ_eq_empty (α := ι), Finset.sum_empty, ← Finset.sum_mul, ← eN]; ring

end Surpyval.GrowthCounted

#print axioms Surpyval.GrowthCounted.growth_counted_same
#print axioms Surpyval.GrowthCounted.growth_counted_all
