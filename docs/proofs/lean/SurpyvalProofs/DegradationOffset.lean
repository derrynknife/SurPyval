import SurpyvalProofs.DegradationCurvedPeaks

/-!
# Offset exponential paths of a unit

Theorem 15 of `degradation_joint.rst` for `a + b exp (c x)`, `c ≠ 0`: when there is a best path, and that there can be none.
-/

open Filter Topology Set Real

namespace Surpyval.DegradationOffset

open Surpyval.DegradationCurvedPaths

variable {ι : Type*} [Fintype ι]

/-- The mean. -/
noncomputable def meanOf (v : ι → ℝ) : ℝ := (∑ i, v i) / Fintype.card ι

/-- What is left about the mean. -/
noncomputable def aboutMean (v : ι → ℝ) (i : ι) : ℝ := v i - meanOf v

/-- What the best `a` and `b` of `a + b v` take off the squares of the readings about their mean. -/
noncomputable def lineG (y v : ι → ℝ) : ℝ := (∑ i, aboutMean y i * aboutMean v i) ^ 2 / ∑ i, aboutMean v i ^ 2

lemma about_sum [Nonempty ι] (v : ι → ℝ) : ∑ i, aboutMean v i = 0 := by
  have hN : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  unfold aboutMean meanOf
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_div_cancel₀ _ hN, sub_self]

/-- The sum of squares about `a + b v`: what is left by the best, and what `a` and `b` are off. -/
lemma line_squares [Nonempty ι] {y v : ι → ℝ} (hv : 0 < ∑ i, aboutMean v i ^ 2) (a b : ℝ) :
    ∑ i, (y i - (a + b * v i)) ^ 2 = (∑ i, aboutMean y i ^ 2) - lineG y v
      + (∑ i, aboutMean v i ^ 2) * (b - (∑ i, aboutMean y i * aboutMean v i) / ∑ i, aboutMean v i ^ 2) ^ 2
      + Fintype.card ι * (meanOf y - (a + b * meanOf v)) ^ 2 := by
  unfold lineG
  rw [← squares_about hv b]
  have h1 : ∀ i, (y i - (a + b * v i)) ^ 2 = (aboutMean y i - b * aboutMean v i) ^ 2
      + 2 * (meanOf y - (a + b * meanOf v)) * (aboutMean y i - b * aboutMean v i) + (meanOf y - (a + b * meanOf v)) ^ 2 :=
    fun i => by unfold aboutMean; ring
  rw [Finset.sum_congr rfl fun i _ => h1 i, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    Finset.sum_sub_distrib, ← Finset.mul_sum, about_sum, about_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  ring

/-- No path is better than the best, -/
lemma line_ge [Nonempty ι] {y v : ι → ℝ} (hv : 0 < ∑ i, aboutMean v i ^ 2) (a b : ℝ) :
    (∑ i, aboutMean y i ^ 2) - lineG y v ≤ ∑ i, (y i - (a + b * v i)) ^ 2 := by
  rw [line_squares hv]
  have := mul_nonneg hv.le (sq_nonneg (b - (∑ i, aboutMean y i * aboutMean v i) / ∑ i, aboutMean v i ^ 2))
  have : 0 ≤ (Fintype.card ι : ℝ) * (meanOf y - (a + b * meanOf v)) ^ 2 := by positivity
  linarith

/-- and one is the best. -/
lemma line_best [Nonempty ι] {y v : ι → ℝ} (hv : 0 < ∑ i, aboutMean v i ^ 2) :
    ∃ a b, ∑ i, (y i - (a + b * v i)) ^ 2 = (∑ i, aboutMean y i ^ 2) - lineG y v := by
  refine ⟨meanOf y - (∑ i, aboutMean y i * aboutMean v i) / (∑ i, aboutMean v i ^ 2) * meanOf v,
    (∑ i, aboutMean y i * aboutMean v i) / ∑ i, aboutMean v i ^ 2, ?_⟩
  rw [line_squares hv]
  ring

/-- `v` may be scaled and moved. -/
lemma lineG_moved [Nonempty ι] (y v : ι → ℝ) {r : ℝ} (hr : r ≠ 0) (s : ℝ) : lineG y (fun i => r * v i + s) = lineG y v := by
  have hN : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have e : ∀ i, aboutMean (fun i => r * v i + s) i = r * aboutMean v i := by
    intro i
    unfold aboutMean meanOf
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp; ring
  unfold lineG
  simp only [e]
  have e1 : ∑ i, aboutMean y i * (r * aboutMean v i) = r * ∑ i, aboutMean y i * aboutMean v i := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : ∑ i, (r * aboutMean v i) ^ 2 = r ^ 2 * ∑ i, aboutMean v i ^ 2 := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e1, e2, mul_pow, mul_div_mul_left _ _ (pow_ne_zero 2 hr)]

/-- It goes along with a limit of `v`. -/
lemma lineG_limit {X : Type*} {l : Filter X} (y : ι → ℝ) {v : X → ι → ℝ} {w : ι → ℝ}
    (hw : 0 < ∑ i, aboutMean w i ^ 2) (h : ∀ i, Tendsto (fun x => v x i) l (𝓝 (w i))) :
    Tendsto (fun x => lineG y (v x)) l (𝓝 (lineG y w)) := by
  have hm : ∀ i, Tendsto (fun x => aboutMean (v x) i) l (𝓝 (aboutMean w i)) := fun i => by
    unfold aboutMean meanOf
    exact (h i).sub ((tendsto_finsetSum _ fun j _ => h j).div_const _)
  unfold lineG
  exact ((tendsto_finsetSum _ fun i _ => (hm i).const_mul _).pow 2).div (tendsto_finsetSum _ fun i _ => (hm i).pow 2) hw.ne'

/-- Values that are not all the same have squares about their mean. -/
lemma about_pos [Nonempty ι] {v : ι → ℝ} (h : ∃ i j, v i ≠ v j) : 0 < ∑ i, aboutMean v i ^ 2 := by
  refine lt_of_le_of_ne (Finset.sum_nonneg fun i _ => sq_nonneg _) fun h0 => ?_
  have h1 : ∀ i, v i = meanOf v := fun i => by
    have := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (aboutMean v i)).1 h0.symm i (Finset.mem_univ i)
    exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 this)
  obtain ⟨i, j, hij⟩ := h
  exact hij ((h1 i).trans (h1 j).symm)

/-- The sum of squares about the path `a + b exp (c x)`, at `(a, b, c)`. -/
noncomputable def offSquares (x y : ι → ℝ) (p : ℝ × ℝ × ℝ) : ℝ := ∑ i, (y i - (p.1 + p.2.1 * exp (p.2.2 * x i))) ^ 2

open Classical in
/-- 1 at the last time, and 0 at the others: the step that a path comes to as `c → ∞`. -/
noncomputable def atLast (x : ι → ℝ) (i : ι) : ℝ := if ∀ j, x j ≤ x i then 1 else 0

/-- 1 at the first time, and 0 at the others: the step that it comes to as `c → -∞`. -/
noncomputable def atFirst (x : ι → ℝ) : ι → ℝ := atLast fun i => -x i

variable {x y : ι → ℝ}

omit [Fintype ι] in
lemma exp_differ {c : ℝ} (hc : c ≠ 0) (h : ∃ i j, x i ≠ x j) : ∃ i j, exp (c * x i) ≠ exp (c * x j) :=
  h.imp fun _ h => h.imp fun _ h => fun h' => h (mul_left_cancel₀ hc (exp_injective h'))

lemma atLast_differ (h : ∃ i j, x i ≠ x j) : ∃ i j, atLast x i ≠ atLast x j := by
  classical
  have : Nonempty ι := ⟨h.choose⟩
  obtain ⟨m, hm⟩ := Finite.exists_max x
  obtain ⟨k, hk⟩ : ∃ k, x k ≠ x m := by
    obtain ⟨i, j, hij⟩ := h
    by_cases hi : x i = x m
    · exact ⟨j, fun h' => hij (hi.trans h'.symm)⟩
    · exact ⟨i, hi⟩
  refine ⟨m, k, ?_⟩
  unfold atLast
  rw [ite_eq_left hm, ite_eq_right fun h => hk (le_antisymm (hm k) (h m))]
  exact one_ne_zero

/-- As `c → ∞`. -/
lemma lineG_top (y : ι → ℝ) (h : ∃ i j, x i ≠ x j) :
    Tendsto (fun c : ℝ => lineG y fun i => exp (c * x i)) atTop (𝓝 (lineG y (atLast x))) := by
  classical
  have : Nonempty ι := ⟨h.choose⟩
  obtain ⟨m, hm⟩ := Finite.exists_max x
  have h1 : Tendsto (fun c : ℝ => lineG y fun i => exp (c * (x i - x m))) atTop (𝓝 (lineG y (atLast x))) := by
    refine lineG_limit y (about_pos (atLast_differ h)) fun i => ?_
    unfold atLast
    by_cases hi : x i = x m
    · rw [ite_eq_left fun j => by rw [hi]; exact hm j]
      simp [hi]
    · rw [ite_eq_right fun h' => hi (le_antisymm (hm i) (h' m))]
      refine (tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg (sub_neg.2 (lt_of_le_of_ne (hm i) hi)))).congr fun c => ?_
      rfl
  refine h1.congr fun c => ?_
  rw [← lineG_moved y (fun i => exp (c * x i)) (exp_pos (-(c * x m))).ne' 0]
  congr 1; funext i
  rw [add_zero, ← exp_add]; congr 1; ring

/-- As `c → -∞`. -/
lemma lineG_bot (y : ι → ℝ) (h : ∃ i j, x i ≠ x j) :
    Tendsto (fun c : ℝ => lineG y fun i => exp (c * x i)) atBot (𝓝 (lineG y (atFirst x))) := by
  have h1 := lineG_top (x := fun i => -x i) y (h.imp fun i h => h.imp fun j h => fun h' => h (neg_injective h'))
  refine (h1.comp tendsto_neg_atBot_atTop).congr fun c => ?_
  simp only [Function.comp]; congr 1; funext i; congr 1; ring

/-- As `c → 0`. -/
lemma lineG_zero (y : ι → ℝ) (h : ∃ i j, x i ≠ x j) :
    Tendsto (fun c : ℝ => lineG y fun i => exp (c * x i)) (𝓝[≠] 0) (𝓝 (lineG y x)) := by
  have : Nonempty ι := ⟨h.choose⟩
  have h1 : Tendsto (fun c : ℝ => lineG y fun i => c⁻¹ * (exp (c * x i) - 1)) (𝓝[≠] 0) (𝓝 (lineG y x)) := by
    refine lineG_limit y (about_pos h) fun i => ?_
    have h2 : HasDerivAt (fun c : ℝ => exp (c * x i)) (x i) 0 := by
      simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (x i)).exp
    have h3 := hasDerivAt_iff_tendsto_slope_zero.1 h2
    simpa using h3
  refine h1.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with c hc
  rw [← lineG_moved y (fun i => exp (c * x i)) (inv_ne_zero hc) (-c⁻¹)]
  congr 1; funext i; ring

lemma lineG_exp_continuousAt (y : ι → ℝ) (h : ∃ i j, x i ≠ x j) {c : ℝ} (hc : c ≠ 0) :
    ContinuousAt (fun c : ℝ => lineG y fun i => exp (c * x i)) c := by
  have : Nonempty ι := ⟨h.choose⟩
  exact lineG_limit y (about_pos (exp_differ hc h)) fun i => by
    have : Continuous fun c : ℝ => exp (c * x i) := by fun_prop
    exact this.tendsto c

/-- **Theorem 15 (offset exponential, a best path)** of degradation_joint.rst. There is a best path `a + b exp (c x)`, `c ≠ 0`, if some
path has a smaller sum of squares than every straight line, and than every step that is level but for the last or the first time. -/
theorem offset_path_best {p₀ : ℝ × ℝ × ℝ} (hc₀ : p₀.2.2 ≠ 0)
    (h0 : ∀ a b, offSquares x y p₀ < ∑ i, (y i - (a + b * x i)) ^ 2)
    (h1 : ∀ a b, offSquares x y p₀ < ∑ i, (y i - (a + b * atLast x i)) ^ 2)
    (h2 : ∀ a b, offSquares x y p₀ < ∑ i, (y i - (a + b * atFirst x i)) ^ 2) :
    ∃ p, p.2.2 ≠ 0 ∧ ∀ p', p'.2.2 ≠ 0 → offSquares x y p ≤ offSquares x y p' := by
  classical
  -- the times differ, or a line does as well
  have hd : ∃ i j, x i ≠ x j := by
    by_contra hcon
    push Not at hcon
    rcases isEmpty_or_nonempty ι with hι | ⟨⟨k⟩⟩
    · exact absurd (h0 0 0) (by simp [offSquares])
    · refine absurd (h0 (p₀.1 + p₀.2.1 * exp (p₀.2.2 * x k)) 0) (not_lt.2 (le_of_eq ?_))
      exact Finset.sum_congr rfl fun i _ => by rw [zero_mul, add_zero, hcon i k]
  have : Nonempty ι := ⟨hd.choose⟩
  have hd' : ∃ i j, -x i ≠ -x j := hd.imp fun i h => h.imp fun j h => fun h' => h (neg_injective h')
  -- the path takes off more than each limit
  have key : ∀ v : ι → ℝ, (∃ i j, v i ≠ v j) → (∀ a b, offSquares x y p₀ < ∑ i, (y i - (a + b * v i)) ^ 2) →
      lineG y v < lineG y fun i => exp (p₀.2.2 * x i) := by
    intro v hv h
    obtain ⟨a, b, hab⟩ := line_best (y := y) (about_pos hv)
    have h3 := h a b
    rw [hab] at h3
    have h4 := line_ge (y := y) (about_pos (exp_differ hc₀ hd)) p₀.1 p₀.2.1
    have h5 : offSquares x y p₀ = ∑ i, (y i - (p₀.1 + p₀.2.1 * exp (p₀.2.2 * x i))) ^ 2 := rfl
    linarith
  -- the hole at 0 filled in
  let G : ℝ → ℝ := Function.update (fun c : ℝ => lineG y fun i => exp (c * x i)) 0 (lineG y x)
  have hG : ∀ c, c ≠ 0 → G c = lineG y fun i => exp (c * x i) := fun c hc => Function.update_of_ne hc _ _
  have hGc : Continuous G := by
    refine continuous_iff_continuousAt.2 fun c => ?_
    by_cases hc : c = 0
    · rw [hc]; exact continuousAt_update_same.2 (lineG_zero y hd)
    · refine (lineG_exp_continuousAt y hd hc).congr ?_
      filter_upwards [isOpen_ne.mem_nhds hc] with c' hc' using (hG c' hc').symm
  have lt : Tendsto G atTop (𝓝 (lineG y (atLast x))) :=
    (lineG_top y hd).congr' (by filter_upwards [eventually_gt_atTop 0] with c hc using (hG c hc.ne').symm)
  have lb : Tendsto G atBot (𝓝 (lineG y (atFirst x))) :=
    (lineG_bot y hd).congr' (by filter_upwards [eventually_lt_atBot 0] with c hc using (hG c hc.ne).symm)
  have k1 := key _ (atLast_differ hd) h1
  have k2 := key _ (atLast_differ hd') h2
  rw [← hG _ hc₀] at k1 k2
  obtain ⟨c, hc⟩ := highest_of_limits hGc lb lt k2 k1
  have hc0 : c ≠ 0 := by
    rintro rfl
    have h3 := hc p₀.2.2
    rw [hG _ hc₀, show G 0 = lineG y x from Function.update_self _ _ _] at h3
    exact absurd (key x hd h0) (not_lt.2 h3)
  obtain ⟨a, b, hab⟩ := line_best (y := y) (about_pos (exp_differ hc0 hd))
  refine ⟨(a, b, c), hc0, fun p' hp' => ?_⟩
  have h3 := hc p'.2.2
  rw [hG _ hc0, hG _ hp'] at h3
  have h4 := line_ge (y := y) (about_pos (exp_differ hp' hd)) p'.1 p'.2.1
  have h5 : offSquares x y (a, b, c) = ∑ i, (y i - (a + b * exp (c * x i))) ^ 2 := rfl
  have h6 : offSquares x y p' = ∑ i, (y i - (p'.1 + p'.2.1 * exp (p'.2.2 * x i))) ^ 2 := rfl
  rw [h5, hab, h6]; linarith

/-! ## None -/

/-- **Theorem 15 (offset exponential, none)** of degradation_joint.rst. At three times, one reading each, there is no best path if the
middle reading is the highest, or the lowest. -/
theorem offset_path_none {x₁ x₂ x₃ y₁ y₂ y₃ : ℝ} (h12 : x₁ < x₂) (h23 : x₂ < x₃)
    (hy : (y₁ < y₂ ∧ y₃ < y₂) ∨ (y₂ < y₁ ∧ y₂ < y₃)) : ¬∃ p, p.2.2 ≠ 0 ∧ ∀ p', p'.2.2 ≠ 0 →
      offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] p ≤ offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] p' := by
  -- the highest is enough
  suffices main : ∀ y₁ y₂ y₃ : ℝ, y₁ < y₂ → y₃ < y₂ → ¬∃ p, p.2.2 ≠ 0 ∧ ∀ p', p'.2.2 ≠ 0 →
      offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] p ≤ offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] p' by
    rcases hy with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact main _ _ _ h1 h2
    · rintro ⟨p, hp, hb⟩
      have flip : ∀ p, offSquares ![x₁, x₂, x₃] ![-y₁, -y₂, -y₃] (-p.1, -p.2.1, p.2.2)
          = offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] p := fun p => by
        simp only [offSquares, Fin.sum_univ_three, Matrix.cons_val]; ring
      refine main (-y₁) (-y₂) (-y₃) (by linarith) (by linarith) ⟨(-p.1, -p.2.1, p.2.2), hp, fun p' hp' => ?_⟩
      have h3 := hb (-p'.1, -p'.2.1, p'.2.2) hp'
      rw [flip, ← flip (-p'.1, -p'.2.1, p'.2.2)] at *
      simpa using h3
  clear hy y₁ y₂ y₃
  intro y₁ y₂ y₃ h1 h3
  rintro ⟨⟨a, b, c⟩, hc, hb⟩
  have hc : c ≠ 0 := hc
  have value : ∀ a b c, offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] (a, b, c)
      = (y₁ - (a + b * exp (c * x₁))) ^ 2 + (y₂ - (a + b * exp (c * x₂))) ^ 2 + (y₃ - (a + b * exp (c * x₃))) ^ 2 := by
    intro a b c; simp only [offSquares, Fin.sum_univ_three, Matrix.cons_val]
  -- the two steps are limits
  have step1 : ∀ S, (y₂ - y₃) ^ 2 / 2 < S → ∃ p, p.2.2 ≠ 0 ∧ offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] p < S := by
    intro S hS
    have h4 : ∀ d : ℝ, 0 < d → Tendsto (fun k : ℝ => exp (-(k * d))) atTop (𝓝 0) := fun d hd =>
      tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hd)
    have hlim : Tendsto (fun k : ℝ => (y₂ - ((y₂ + y₃) / 2 + (y₁ - (y₂ + y₃) / 2) * exp (-(k * (x₂ - x₁))))) ^ 2
        + (y₃ - ((y₂ + y₃) / 2 + (y₁ - (y₂ + y₃) / 2) * exp (-(k * (x₃ - x₁))))) ^ 2) atTop
        (𝓝 ((y₂ - ((y₂ + y₃) / 2 + (y₁ - (y₂ + y₃) / 2) * 0)) ^ 2 + (y₃ - ((y₂ + y₃) / 2 + (y₁ - (y₂ + y₃) / 2) * 0)) ^ 2)) :=
      (((((h4 _ (by linarith)).const_mul _).const_add _).const_sub _).pow 2).add
        ((((h4 _ (by linarith)).const_mul _).const_add _).const_sub _ |>.pow 2)
    have e : (y₂ - ((y₂ + y₃) / 2 + (y₁ - (y₂ + y₃) / 2) * 0)) ^ 2 + (y₃ - ((y₂ + y₃) / 2 + (y₁ - (y₂ + y₃) / 2) * 0)) ^ 2
        = (y₂ - y₃) ^ 2 / 2 := by ring
    rw [e] at hlim
    obtain ⟨k, hk, hk0⟩ := ((hlim.eventually (gt_mem_nhds hS)).and (eventually_gt_atTop 0)).exists
    refine ⟨((y₂ + y₃) / 2, (y₁ - (y₂ + y₃) / 2) * exp (k * x₁), -k), (neg_ne_zero.2 hk0.ne'), ?_⟩
    have e2 : ∀ s, (y₁ - (y₂ + y₃) / 2) * exp (k * x₁) * exp (-k * s) = (y₁ - (y₂ + y₃) / 2) * exp (-(k * (s - x₁))) :=
      fun s => by rw [mul_assoc, ← exp_add]; congr 2; ring
    rw [value, e2, e2, e2, sub_self, mul_zero, neg_zero, exp_zero]
    refine lt_of_le_of_lt (le_of_eq ?_) hk
    ring
  have step2 : ∀ S, (y₂ - y₁) ^ 2 / 2 < S → ∃ p, p.2.2 ≠ 0 ∧ offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] p < S := by
    intro S hS
    have h4 : ∀ d : ℝ, 0 < d → Tendsto (fun k : ℝ => exp (-(k * d))) atTop (𝓝 0) := fun d hd =>
      tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hd)
    have hlim : Tendsto (fun k : ℝ => (y₁ - ((y₁ + y₂) / 2 + (y₃ - (y₁ + y₂) / 2) * exp (-(k * (x₃ - x₁))))) ^ 2
        + (y₂ - ((y₁ + y₂) / 2 + (y₃ - (y₁ + y₂) / 2) * exp (-(k * (x₃ - x₂))))) ^ 2) atTop
        (𝓝 ((y₁ - ((y₁ + y₂) / 2 + (y₃ - (y₁ + y₂) / 2) * 0)) ^ 2 + (y₂ - ((y₁ + y₂) / 2 + (y₃ - (y₁ + y₂) / 2) * 0)) ^ 2)) :=
      (((((h4 _ (by linarith)).const_mul _).const_add _).const_sub _).pow 2).add
        ((((h4 _ (by linarith)).const_mul _).const_add _).const_sub _ |>.pow 2)
    have e : (y₁ - ((y₁ + y₂) / 2 + (y₃ - (y₁ + y₂) / 2) * 0)) ^ 2 + (y₂ - ((y₁ + y₂) / 2 + (y₃ - (y₁ + y₂) / 2) * 0)) ^ 2
        = (y₂ - y₁) ^ 2 / 2 := by ring
    rw [e] at hlim
    obtain ⟨k, hk, hk0⟩ := ((hlim.eventually (gt_mem_nhds hS)).and (eventually_gt_atTop 0)).exists
    refine ⟨((y₁ + y₂) / 2, (y₃ - (y₁ + y₂) / 2) * exp (-(k * x₃)), k), hk0.ne', ?_⟩
    have e2 : ∀ s, (y₃ - (y₁ + y₂) / 2) * exp (-(k * x₃)) * exp (k * s) = (y₃ - (y₁ + y₂) / 2) * exp (-(k * (x₃ - s))) :=
      fun s => by rw [mul_assoc, ← exp_add]; congr 2; ring
    rw [value, e2, e2, e2, sub_self, mul_zero, neg_zero, exp_zero]
    refine lt_of_le_of_lt (le_of_eq ?_) hk
    ring
  -- a path is above one of the two
  have above : (y₂ - y₃) ^ 2 / 2 < offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] (a, b, c) ∨
      (y₂ - y₁) ^ 2 / 2 < offSquares ![x₁, x₂, x₃] ![y₁, y₂, y₃] (a, b, c) := by
    rw [value]
    set p₁ := a + b * exp (c * x₁)
    set p₂ := a + b * exp (c * x₂)
    set p₃ := a + b * exp (c * x₃)
    -- the path rises, falls or is level
    have order : (p₁ < p₂ ∧ p₂ < p₃) ∨ (p₂ < p₁ ∧ p₃ < p₂) ∨ (p₁ = p₂ ∧ p₂ = p₃) := by
      have up : ∀ s t : ℝ, s < t → 0 < c → exp (c * s) < exp (c * t) := fun s t h hc => exp_lt_exp.2 (mul_lt_mul_of_pos_left h hc)
      have dn : ∀ s t : ℝ, s < t → c < 0 → exp (c * t) < exp (c * s) := fun s t h hc => exp_lt_exp.2 (mul_lt_mul_of_neg_left h hc)
      rcases lt_trichotomy b 0 with hb0 | hb0 | hb0 <;> rcases lt_or_gt_of_ne hc with hc0 | hc0
      · left; have := mul_lt_mul_of_neg_left (dn _ _ h12 hc0) hb0; have := mul_lt_mul_of_neg_left (dn _ _ h23 hc0) hb0
        constructor <;> simp only [p₁, p₂, p₃] <;> linarith
      · right; left; have := mul_lt_mul_of_neg_left (up _ _ h12 hc0) hb0; have := mul_lt_mul_of_neg_left (up _ _ h23 hc0) hb0
        constructor <;> simp only [p₁, p₂, p₃] <;> linarith
      · right; right; simp [p₁, p₂, p₃, hb0]
      · right; right; simp [p₁, p₂, p₃, hb0]
      · right; left; have := mul_lt_mul_of_pos_left (dn _ _ h12 hc0) hb0; have := mul_lt_mul_of_pos_left (dn _ _ h23 hc0) hb0
        constructor <;> simp only [p₁, p₂, p₃] <;> linarith
      · left; have := mul_lt_mul_of_pos_left (up _ _ h12 hc0) hb0; have := mul_lt_mul_of_pos_left (up _ _ h23 hc0) hb0
        constructor <;> simp only [p₁, p₂, p₃] <;> linarith
    rcases order with ⟨h4, h5⟩ | ⟨h4, h5⟩ | ⟨h4, h5⟩
    · left
      nlinarith [sq_nonneg (y₁ - p₁), sq_nonneg ((y₂ - p₂) + (y₃ - p₃)), mul_pos (sub_pos.2 h5) (sub_pos.2 h3), sq_nonneg (p₃ - p₂)]
    · right
      nlinarith [sq_nonneg (y₃ - p₃), sq_nonneg ((y₁ - p₁) + (y₂ - p₂)), mul_pos (sub_pos.2 h4) (sub_pos.2 h1), sq_nonneg (p₁ - p₂)]
    · rw [← h5, ← h4]
      by_contra hcon
      push Not at hcon
      obtain ⟨h6, h7⟩ := hcon
      have h8 : (y₁ - p₁) ^ 2 + (y₂ + y₃ - 2 * p₁) ^ 2 / 2 ≤ 0 := by nlinarith
      have h9 : (y₃ - p₁) ^ 2 + (y₁ + y₂ - 2 * p₁) ^ 2 / 2 ≤ 0 := by nlinarith
      have e1 : y₁ = p₁ := by nlinarith [sq_nonneg (y₁ - p₁), sq_nonneg (y₂ + y₃ - 2 * p₁)]
      have e2 : y₃ = p₁ := by nlinarith [sq_nonneg (y₃ - p₁), sq_nonneg (y₁ + y₂ - 2 * p₁)]
      have e3 : (y₂ + y₃ - 2 * p₁) ^ 2 ≤ 0 := by nlinarith [sq_nonneg (y₁ - p₁)]
      nlinarith [sq_nonneg (y₂ + y₃ - 2 * p₁)]
  rcases above with h | h
  · obtain ⟨p, hp, hlt⟩ := step1 _ h
    exact absurd (hb p hp) (not_le.2 hlt)
  · obtain ⟨p, hp, hlt⟩ := step2 _ h
    exact absurd (hb p hp) (not_le.2 hlt)

end Surpyval.DegradationOffset

#print axioms Surpyval.DegradationOffset.offset_path_best
#print axioms Surpyval.DegradationOffset.offset_path_none
