import SurpyvalProofs.MovedCumulants

/-!
# A ceiling over a strip, from the moments of any laws

`ℓ d e` is a sum over laws `P i` with the weights `n i`, of either sign, of `log ∫ exp (d f + e y) dP`, and a part that is linear in `d` and `e`. `moments_ceiling` bounds it on `lo ≤ d ≤ hi` for every `e`: **Theorem 13** of `docs/proofs/counting_peaks.rst` for one mean,
with the numbers that SurPyval works out: the value in the middle, the rise along the line `e = 0`, and what an `e` off that line adds.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

variable {Ω : Type*} [MeasurableSpace Ω]

namespace Box

variable {P : Measure Ω} {f y : Ω → ℝ} {lo hi p a2 a4 b2 b4 : ℝ} (B : Box P f y lo hi p a2 a4 b2 b4)
include B

/-- One law: how far the log of the integral, the mean of `y` and its variance are from their values, slopes and bends in the middle. -/
lemma lines {F Y : ℝ}
    (k : ∀ d ∈ Icc lo hi, ∀ e ∈ Icc (-p) p, |thirdCum (law P f y d e) f f| ≤ F ^ 3 ∧ |thirdCum (law P f y d e) f y| ≤ F ^ 2 * Y ∧
      |thirdCum (law P f y d e) y f| ≤ Y ^ 2 * F ∧ |thirdCum (law P f y d e) y y| ≤ Y ^ 3) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    |log (mo P f y 0 0 d 0) - mean P f y 2 0 0 0 * d ^ 2 / 2| ≤ F ^ 3 * |d| ^ 3 / 6 ∧
    |mean P f y 0 1 d 0 - mean P f y 1 1 0 0 * d| ≤ F ^ 2 * Y * |d| ^ 2 / 2 ∧
    |mean P f y 0 2 d e - mean P f y 0 1 d e ^ 2 - mean P f y 0 2 0 0| ≤ Y ^ 2 * F * |d| + Y ^ 3 * |e| := by
  have m0 := B.mem0
  have p0 := B.p0.le
  have np := neg_nonpos.mpr p0
  have me : ∀ {i j : ℕ}, i + j ≤ 4 → ∀ {e : ℝ}, e ∈ Icc (-p) p → ContinuousOn (fun d => mean P f y i j d e) (Icc lo hi) := fun h _ he => B.contOn_mean_d h he
  obtain ⟨z1, z2⟩ := B.mean_mid
  have cumff : ∀ d e, thirdCum (law P f y d e) f f = mean P f y 3 0 d e - 3 * mean P f y 1 0 d e * mean P f y 2 0 d e + 2 * mean P f y 1 0 d e ^ 3 := fun d e => by
    simp only [mean_eq, thirdCum, pow_zero, mul_one, pow_one]
    rw [show (fun w => f w ^ 2 * f w) = fun w => f w ^ 3 from funext fun w => by ring, show (fun w => f w * f w) = fun w => f w ^ 2 from funext fun w => by ring]; ring
  have cumyy : ∀ d e, thirdCum (law P f y d e) y y = mean P f y 0 3 d e - 3 * mean P f y 0 1 d e * mean P f y 0 2 d e + 2 * mean P f y 0 1 d e ^ 3 := fun d e => by
    simp only [mean_eq, thirdCum, pow_zero, one_mul, pow_one]
    rw [show (fun w => y w ^ 2 * y w) = fun w => y w ^ 3 from funext fun w => by ring, show (fun w => y w * y w) = fun w => y w ^ 2 from funext fun w => by ring]; ring
  have cumfy : ∀ d e, thirdCum (law P f y d e) f y = mean P f y 2 1 d e - 2 * mean P f y 1 0 d e * mean P f y 1 1 d e - mean P f y 0 1 d e * mean P f y 2 0 d e +
      2 * mean P f y 1 0 d e ^ 2 * mean P f y 0 1 d e := fun d e => by
    simp only [mean_eq, thirdCum, pow_zero, one_mul, mul_one, pow_one]
  have cumyf : ∀ d e, thirdCum (law P f y d e) y f = mean P f y 1 2 d e - 2 * mean P f y 0 1 d e * mean P f y 1 1 d e - mean P f y 1 0 d e * mean P f y 0 2 d e +
      2 * mean P f y 0 1 d e ^ 2 * mean P f y 1 0 d e := fun d e => by
    simp only [mean_eq, thirdCum, pow_zero, one_mul, mul_one, pow_one]
    rw [show (fun w => y w ^ 2 * f w) = fun w => f w * y w ^ 2 from funext fun w => by ring, show (fun w => y w * f w) = fun w => f w * y w from funext fun w => by ring]
  -- along the line
  have c20 : ContinuousOn (fun d => mean P f y 2 0 d 0 - mean P f y 1 0 d 0 ^ 2) (Icc lo hi) := (me (by norm_num) m0.2).sub ((me (by norm_num) m0.2).pow 2)
  have v20 : ∀ x ∈ Icc lo hi, |mean P f y 2 0 x 0 - mean P f y 1 0 x 0 ^ 2 - mean P f y 2 0 0 0| ≤ F ^ 3 * |x| := fun x hx => by
    have := grow 0 B.lo0 B.hi0 c20 (g := fun x => thirdCum (law P f y x 0) f f) (fun x hx => by
      refine ((B.deriv_mean_d (i := 2) (j := 0) (by norm_num) hx m0.2).sub ((B.deriv_mean_d (i := 1) (j := 0) (by norm_num) hx m0.2).pow 2)).congr_deriv ?_
      rw [cumff]; norm_num; ring) (c := F ^ 3) (fun x hx => by simpa using (k x (Ioo_subset_Icc_self hx) 0 m0.2).1) hx
    simpa [z1] using this
  have d10 : ∀ x ∈ Icc lo hi, |mean P f y 1 0 x 0 - mean P f y 2 0 0 0 * x| ≤ F ^ 3 * |x| ^ 2 / 2 := fun x hx => by
    have := grow 1 B.lo0 B.hi0 (G := fun x => mean P f y 1 0 x 0 - mean P f y 2 0 0 0 * x) ((me (by norm_num) m0.2).sub (by fun_prop))
      (g := fun x => mean P f y 2 0 x 0 - mean P f y 1 0 x 0 ^ 2 - mean P f y 2 0 0 0) (fun x hx => by
        refine ((B.deriv_mean_d (i := 1) (j := 0) (by norm_num) hx m0.2).sub ((hasDerivAt_id x).const_mul _)).congr_deriv ?_
        norm_num; ring) (c := F ^ 3) (fun x hx => by simpa using v20 x (Ioo_subset_Icc_self hx)) hx
    norm_num [z1] at this; rw [sq_abs]; exact this
  have cl : ContinuousOn (fun d => log (mo P f y 0 0 d 0)) (Icc lo hi) :=
    (B.contOn_mo_d (by norm_num) m0.2).log fun x hx => by linarith [B.one_le_mo hx m0.2]
  have l0 : log (mo P f y 0 0 0 0) = 0 := by have := B.prob; simp [mo]
  have r1 : |log (mo P f y 0 0 d 0) - mean P f y 2 0 0 0 * d ^ 2 / 2| ≤ F ^ 3 * |d| ^ 3 / 6 := by
    have := grow 2 B.lo0 B.hi0 (G := fun x => log (mo P f y 0 0 x 0) - mean P f y 2 0 0 0 * x ^ 2 / 2) (cl.sub (by fun_prop))
      (g := fun x => mean P f y 1 0 x 0 - mean P f y 2 0 0 0 * x) (fun x hx => by
        refine ((B.deriv_log_d hx m0.2).sub (((hasDerivAt_pow 2 x).const_mul _).div_const _)).congr_deriv ?_
        norm_num; ring) (c := F ^ 3 / 2) (fun x hx => (d10 x (Ioo_subset_Icc_self hx)).trans (le_of_eq (by ring))) hd
    norm_num [l0] at this
    exact this.trans (le_of_eq (by ring))
  have c11 : ContinuousOn (fun d => mean P f y 1 1 d 0 - mean P f y 1 0 d 0 * mean P f y 0 1 d 0) (Icc lo hi) :=
    (me (by norm_num) m0.2).sub ((me (by norm_num) m0.2).mul (me (by norm_num) m0.2))
  have v11 : ∀ x ∈ Icc lo hi, |mean P f y 1 1 x 0 - mean P f y 1 0 x 0 * mean P f y 0 1 x 0 - mean P f y 1 1 0 0| ≤ F ^ 2 * Y * |x| := fun x hx => by
    have := grow 0 B.lo0 B.hi0 c11 (g := fun x => thirdCum (law P f y x 0) f y) (fun x hx => by
      refine ((B.deriv_mean_d (i := 1) (j := 1) (by norm_num) hx m0.2).sub ((B.deriv_mean_d (i := 1) (j := 0) (by norm_num) hx m0.2).mul
        (B.deriv_mean_d (i := 0) (j := 1) (by norm_num) hx m0.2))).congr_deriv ?_
      rw [cumfy]; norm_num; ring) (c := F ^ 2 * Y) (fun x hx => by simpa using (k x (Ioo_subset_Icc_self hx) 0 m0.2).2.1) hx
    simpa [z1] using this
  have r2 : |mean P f y 0 1 d 0 - mean P f y 1 1 0 0 * d| ≤ F ^ 2 * Y * |d| ^ 2 / 2 := by
    have := grow 1 B.lo0 B.hi0 (G := fun x => mean P f y 0 1 x 0 - mean P f y 1 1 0 0 * x) ((me (by norm_num) m0.2).sub (by fun_prop))
      (g := fun x => mean P f y 1 1 x 0 - mean P f y 1 0 x 0 * mean P f y 0 1 x 0 - mean P f y 1 1 0 0) (fun x hx => by
        refine ((B.deriv_mean_d (i := 0) (j := 1) (by norm_num) hx m0.2).sub ((hasDerivAt_id x).const_mul _)).congr_deriv ?_
        norm_num; ring) (c := F ^ 2 * Y) (fun x hx => by simpa using v11 x (Ioo_subset_Icc_self hx)) hd
    norm_num [z2] at this; rw [sq_abs]; exact this
  have c02 : ContinuousOn (fun d => mean P f y 0 2 d 0 - mean P f y 0 1 d 0 ^ 2) (Icc lo hi) := (me (by norm_num) m0.2).sub ((me (by norm_num) m0.2).pow 2)
  have s1 : |mean P f y 0 2 d 0 - mean P f y 0 1 d 0 ^ 2 - mean P f y 0 2 0 0| ≤ Y ^ 2 * F * |d| := by
    have := grow 0 B.lo0 B.hi0 c02 (g := fun x => thirdCum (law P f y x 0) y f) (fun x hx => by
      refine ((B.deriv_mean_d (i := 0) (j := 2) (by norm_num) hx m0.2).sub ((B.deriv_mean_d (i := 0) (j := 1) (by norm_num) hx m0.2).pow 2)).congr_deriv ?_
      rw [cumyf]; norm_num; ring) (c := Y ^ 2 * F) (fun x hx => by simpa using (k x (Ioo_subset_Icc_self hx) 0 m0.2).2.2.1) hd
    simpa [z2] using this
  have ce : ContinuousOn (fun e => mean P f y 0 2 d e - mean P f y 0 1 d e ^ 2) (Icc (-p) p) :=
    (B.contOn_mean_e (by norm_num) hd).sub ((B.contOn_mean_e (by norm_num) hd).pow 2)
  have s2 : |mean P f y 0 2 d e - mean P f y 0 1 d e ^ 2 - (mean P f y 0 2 d 0 - mean P f y 0 1 d 0 ^ 2)| ≤ Y ^ 3 * |e| := by
    have := grow 0 np p0 ce (g := fun x => thirdCum (law P f y d x) y y) (fun x hx => by
      refine ((B.deriv_mean_e (i := 0) (j := 2) (by norm_num) hd hx).sub ((B.deriv_mean_e (i := 0) (j := 1) (by norm_num) hd hx).pow 2)).congr_deriv ?_
      rw [cumyy]; norm_num; ring) (c := Y ^ 3) (fun x hx => by simpa using (k d hd x (Ioo_subset_Icc_self hx)).2.2.2) he
    simpa using this
  refine ⟨r1, r2, ?_⟩
  have := abs_add_le (mean P f y 0 2 d e - mean P f y 0 1 d e ^ 2 - (mean P f y 0 2 d 0 - mean P f y 0 1 d 0 ^ 2))
    (mean P f y 0 2 d 0 - mean P f y 0 1 d 0 ^ 2 - mean P f y 0 2 0 0)
  rw [sub_add_sub_cancel] at this
  linarith

end Box

/-- **What a point off the line adds**, for a concave function with a slope of at most `s` in size at 0 that bends by at least `μ` within `p`. -/
lemma across_gain {g g' g'' : ℝ → ℝ} {p s μ : ℝ} (hp : 0 < p) (hμ : 0 < μ) (hc : ConcaveOn ℝ univ g) (h1 : ∀ x ∈ Ioo (-p) p, HasDerivAt g (g' x) x)
    (h2 : ∀ x ∈ Ioo (-p) p, HasDerivAt g' (g'' x) x) (hb : ∀ x ∈ Ioo (-p) p, g'' x ≤ -μ) (hs : |g' 0| ≤ s) (hsp : 2 * s ≤ p * μ) (x : ℝ) :
    g x ≤ g 0 + s ^ 2 / (2 * μ) := by
  have m0 : (0:ℝ) ∈ Ioo (-p) p := ⟨by linarith, hp⟩
  have s0 := (abs_nonneg _).trans hs
  have gc : Continuous g := continuousOn_univ.mp (hc.continuousOn isOpen_univ)
  have near : ∀ t ∈ Icc (-p) p, g t ≤ g 0 + s * |t| - μ * t ^ 2 / 2 := by
    have o : ∀ t ∈ Ioo (-p) p, g t ≤ g 0 + s * |t| - μ * t ^ 2 / 2 := fun t ht => by
      have := below_parabola (convex_Ioo _ _) m0 ht h1 h2 hb
      have k : g' 0 * (t - 0) ≤ s * |t| := by
        rw [sub_zero]; exact (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right hs (abs_nonneg _))
      rw [sub_zero] at this k; linarith
    intro t ht
    rw [← closure_Ioo (by linarith : -p ≠ p)] at ht
    exact ContinuousWithinAt.closure_le ht gc.continuousWithinAt (by fun_prop) o
  have q : ∀ t : ℝ, s * |t| - μ * t ^ 2 / 2 ≤ s ^ 2 / (2 * μ) := fun t => by
    rw [le_div_iff₀ (by positivity), ← sq_abs t]
    nlinarith [sq_nonneg (s - μ * |t|)]
  have n0 : 0 ≤ s ^ 2 / (2 * μ) := by positivity
  have edge : ∀ t : ℝ, |t| = p → g t ≤ g 0 := fun t ht => by
    have := near t (abs_le.mp ht.le)
    rw [← sq_abs t, ht] at this
    nlinarith
  rcases le_or_gt |x| p with h | h
  · linarith [near x (abs_le.mp h), q x]
  · -- beyond: the point at the distance `p` lies between 0 and `x`
    have hx : 0 < |x| := hp.trans h
    have r1 : p / |x| ≤ 1 := (div_le_one hx).mpr h.le
    have r0 : 0 < p / |x| := div_pos hp hx
    have k := hc.2 (mem_univ 0) (mem_univ x) (sub_nonneg.mpr r1) r0.le (by ring)
    have e := edge (p / |x| * x) (by rw [abs_mul, abs_of_pos r0]; field_simp)
    simp only [smul_eq_mul, mul_zero, zero_add] at k
    have : p / |x| * (g x - g 0) ≤ 0 := by linarith
    have := nonpos_of_mul_nonpos_right this r0
    linarith

/-- **Theorem 13, the ceiling over a strip.** `ℓ` is the sum over any laws, with weights of either sign, of the logs of `∫ exp (d f + e y)`, and `V + d * D + e * S`. `F i` and `Y i` bound the third cumulants in the box (`Box.third`), and `h` its half width.
With the bend `∑ n * mean f ^ 2` along the line, the drift `∑ n * mean (f * y)` of the slope across it, a bend `μ` across it that is there all over the box, and `s` the most that the slope across the line is on it, no point with `lo ≤ d ≤ hi` is above
`V + (d D + bend d ^ 2 / 2) + (∑ |n| F ^ 3) h ^ 3 / 6 + s ^ 2 / (2 μ)`. -/
theorem moments_ceiling {ι : Type*} [Fintype ι] {P : ι → Measure Ω} {f y : ι → Ω → ℝ} {lo hi p : ℝ} {a2 a4 b2 b4 F Y n : ι → ℝ}
    (B : ∀ i, Box (P i) (f i) (y i) lo hi p (a2 i) (a4 i) (b2 i) (b4 i)) (hY : ∀ i, 0 ≤ Y i) (hF : ∀ i, 0 ≤ F i)
    (k : ∀ i, ∀ d ∈ Icc lo hi, ∀ e ∈ Icc (-p) p, |thirdCum (Box.law (P i) (f i) (y i) d e) (f i) (f i)| ≤ F i ^ 3 ∧
      |thirdCum (Box.law (P i) (f i) (y i) d e) (f i) (y i)| ≤ F i ^ 2 * Y i ∧ |thirdCum (Box.law (P i) (f i) (y i) d e) (y i) (f i)| ≤ Y i ^ 2 * F i ∧
      |thirdCum (Box.law (P i) (f i) (y i) d e) (y i) (y i)| ≤ Y i ^ 3)
    {L : ℝ → ℝ → ℝ} {V D S h s μ : ℝ} {d : ℝ} (hL : ∀ e, L d e = V + d * D + e * S + ∑ i, n i * log (mo (P i) (f i) (y i) 0 0 d e))
    (hc : ConcaveOn ℝ univ (L d)) (hl : -lo ≤ h) (hh : hi ≤ h)
    (hμ : 0 < μ) (bent : μ ≤ -(∑ i, n i * mean (P i) (f i) (y i) 0 2 0 0) - h * ∑ i, |n i| * (Y i ^ 2 * F i) - p * ∑ i, |n i| * Y i ^ 3)
    (hs : |S| + |∑ i, n i * mean (P i) (f i) (y i) 1 1 0 0| * h + (∑ i, |n i| * (F i ^ 2 * Y i)) * h ^ 2 / 2 ≤ s) (hsp : 2 * s ≤ p * μ)
    (p0 : 0 < p) (hd : d ∈ Icc lo hi) (e : ℝ) :
    L d e ≤ V + (d * D + (∑ i, n i * mean (P i) (f i) (y i) 2 0 0 0) * d ^ 2 / 2) + (∑ i, |n i| * F i ^ 3) * h ^ 3 / 6 + s ^ 2 / (2 * μ) := by
  have m0 : (0:ℝ) ∈ Icc (-p) p := ⟨by linarith, p0.le⟩
  have dh : |d| ≤ h := Box.abs_side hl hh hd
  have h0 : 0 ≤ h := (abs_nonneg _).trans dh
  have l := fun i {e : ℝ} (he : e ∈ Icc (-p) p) => (B i).lines (k i) hd he
  have sum_abs : ∀ {u v w : ι → ℝ}, (∀ i, |u i - v i| ≤ w i) → |∑ i, n i * u i - ∑ i, n i * v i| ≤ ∑ i, |n i| * w i := fun {u v w} h => by
    rw [← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [← mul_sub, abs_mul]; exact mul_le_mul_of_nonneg_left (h i) (abs_nonneg _)
  -- along the line
  have a1 : L d 0 ≤ V + (d * D + (∑ i, n i * mean (P i) (f i) (y i) 2 0 0 0) * d ^ 2 / 2) + (∑ i, |n i| * F i ^ 3) * h ^ 3 / 6 := by
    have t := (abs_le.mp (sum_abs fun i => (l i m0).1)).2
    have e1 : ∑ i, n i * (mean (P i) (f i) (y i) 2 0 0 0 * d ^ 2 / 2) = (∑ i, n i * mean (P i) (f i) (y i) 2 0 0 0) * d ^ 2 / 2 := by
      rw [Finset.sum_mul, Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
    have e2 : ∑ i, |n i| * (F i ^ 3 * |d| ^ 3 / 6) = (∑ i, |n i| * F i ^ 3) * |d| ^ 3 / 6 := by
      rw [Finset.sum_mul, Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [e1, e2] at t
    have g0 : 0 ≤ ∑ i, |n i| * F i ^ 3 := Finset.sum_nonneg fun i _ => mul_nonneg (abs_nonneg _) (pow_nonneg (hF i) 3)
    have := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg d) dh 3) g0
    rw [hL 0]; linarith
  -- across it
  have der1 : ∀ x ∈ Ioo (-p) p, HasDerivAt (L d) (S + ∑ i, n i * mean (P i) (f i) (y i) 0 1 d x) x := fun x hx => by
    have t : HasDerivAt (fun e => V + d * D + e * S + ∑ i, n i * log (mo (P i) (f i) (y i) 0 0 d e)) (1 * S + ∑ i, n i * mean (P i) (f i) (y i) 0 1 d x) x :=
      (((hasDerivAt_id x).mul_const S).const_add _).add (HasDerivAt.fun_sum fun i _ => ((B i).deriv_log_e hd hx).const_mul (n i))
    rw [one_mul] at t
    exact t.congr_of_eventuallyEq (Eventually.of_forall fun e => hL e)
  have der2 : ∀ x ∈ Ioo (-p) p, HasDerivAt (fun x => S + ∑ i, n i * mean (P i) (f i) (y i) 0 1 d x)
      (∑ i, n i * (mean (P i) (f i) (y i) 0 2 d x - mean (P i) (f i) (y i) 0 1 d x ^ 2)) x := fun x hx => by
    refine ((HasDerivAt.fun_sum fun i _ => ((B i).deriv_mean_e (i := 0) (j := 1) (by norm_num) hd hx).const_mul (n i)).const_add S).congr_deriv ?_
    exact Finset.sum_congr rfl fun i _ => by ring
  have bend : ∀ x ∈ Ioo (-p) p, ∑ i, n i * (mean (P i) (f i) (y i) 0 2 d x - mean (P i) (f i) (y i) 0 1 d x ^ 2) ≤ -μ := fun x hx => by
    have t := (abs_le.mp (sum_abs fun i => (l i (Ioo_subset_Icc_self hx)).2.2)).2
    have xp : |x| ≤ p := abs_le.mpr (Ioo_subset_Icc_self hx)
    have g1 : ∑ i, |n i| * (Y i ^ 2 * F i * |d| + Y i ^ 3 * |x|) ≤ h * (∑ i, |n i| * (Y i ^ 2 * F i)) + p * ∑ i, |n i| * Y i ^ 3 := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      have q1 := mul_le_mul_of_nonneg_left dh (mul_nonneg (abs_nonneg (n i)) (mul_nonneg (sq_nonneg (Y i)) (hF i)))
      have q2 := mul_le_mul_of_nonneg_left xp (mul_nonneg (abs_nonneg (n i)) (pow_nonneg (hY i) 3))
      linarith
    linarith
  have slope : |S + ∑ i, n i * mean (P i) (f i) (y i) 0 1 d 0| ≤ s := by
    have t := sum_abs fun i => (l i m0).2.1
    have e1 : ∑ i, n i * (mean (P i) (f i) (y i) 1 1 0 0 * d) = (∑ i, n i * mean (P i) (f i) (y i) 1 1 0 0) * d := by
      rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring
    have e2 : ∑ i, |n i| * (F i ^ 2 * Y i * |d| ^ 2 / 2) = (∑ i, |n i| * (F i ^ 2 * Y i)) * |d| ^ 2 / 2 := by
      rw [Finset.sum_mul, Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [e1, e2] at t
    have g0 : 0 ≤ ∑ i, |n i| * (F i ^ 2 * Y i) := Finset.sum_nonneg fun i _ => mul_nonneg (abs_nonneg _) (mul_nonneg (sq_nonneg _) (hY i))
    have q1 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg d) dh 2) g0
    have q2 := mul_le_mul_of_nonneg_left dh (abs_nonneg (∑ i, n i * mean (P i) (f i) (y i) 1 1 0 0))
    have q3 := abs_add_le (∑ i, n i * mean (P i) (f i) (y i) 0 1 d 0 - (∑ i, n i * mean (P i) (f i) (y i) 1 1 0 0) * d) ((∑ i, n i * mean (P i) (f i) (y i) 1 1 0 0) * d)
    rw [sub_add_cancel, abs_mul] at q3
    linarith [abs_add_le S (∑ i, n i * mean (P i) (f i) (y i) 0 1 d 0)]
  linarith [across_gain p0 hμ hc der1 der2 bend slope hsp e]

/-- The rise along the line, as SurPyval takes it. -/
lemma line_rise {D K h d : ℝ} (hd : |d| ≤ h) : d * D + K * d ^ 2 / 2 ≤ |D| * h + max K 0 * h ^ 2 / 2 ∧ (K < 0 → d * D + K * d ^ 2 / 2 ≤ D ^ 2 / (-2 * K)) := by
  have h0 := (abs_nonneg _).trans hd
  constructor
  · have q1 : d * D ≤ |D| * h := (le_abs_self _).trans (by rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_left hd (abs_nonneg _))
    have q2 : K * d ^ 2 ≤ max K 0 * h ^ 2 := (mul_le_mul_of_nonneg_right (le_max_left K 0) (sq_nonneg d)).trans
      (mul_le_mul_of_nonneg_left (by rw [← sq_abs d]; exact pow_le_pow_left₀ (abs_nonneg _) hd 2) (le_max_right _ _))
    linarith
  · intro hK
    rw [le_div_iff₀ (by linarith)]
    nlinarith [sq_nonneg (D + K * d)]

end Surpyval

#print axioms Surpyval.moments_ceiling
