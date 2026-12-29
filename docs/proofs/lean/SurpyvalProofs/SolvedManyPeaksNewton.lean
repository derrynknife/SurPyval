import SurpyvalProofs.StripKinds

/-!
# How far off a shape is, by its slope, and Newton's steps that are kept in

For Theorem 3 (b) and (c) of `docs/proofs/solved_many_peaks.rst`, for any curve `f` with the slope `g` and the slope of that `g'`.

* `off_by_slope`: where `g' ≤ -c < 0`, a shape is at most `|g| / c` from the highest, and at most `g ^ 2 / (2 c)` lower.
* `newton_arrives`: Newton's steps for `g = 0`, each replaced by the middle of the stretch where it would leave it, with the stretch cut at each step by the sign
  of the slope, and halved where a step has not halved it, go to the highest shape.
* `same_height`: the ranges of two peaks of the same height always have a point in common.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksNewton

/-- **Theorem 3 (b)** of solved_many_peaks.rst, the two inequalities. -/
theorem off_by_slope {f g g' : ℝ → ℝ} {I : Set ℝ} (hI : Convex ℝ I) (df : ∀ x ∈ I, HasDerivAt f (g x) x) (dg : ∀ x ∈ I, HasDerivAt g (g' x) x) {c : ℝ}
    (hc : 0 < c) (bend : ∀ x ∈ I, g' x ≤ -c) {t b : ℝ} (ht : t ∈ I) (hb : b ∈ I) (top : g t = 0) :
    |b - t| ≤ |g b| / c ∧ 0 ≤ f t - f b ∧ f t - f b ≤ g b ^ 2 / (2 * c) := by
  -- the slope falls at least at the rate `c`
  have falls : ∀ x ∈ I, ∀ y ∈ I, ∃ z ∈ I, g y = g x + (y - x) * g' z := fun x hx y hy => mean_step hI dg hx hy
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨z, hz, e⟩ := falls t ht b hb
    rw [top, zero_add] at e
    rw [le_div_iff₀ hc, e, abs_mul]
    exact mul_le_mul_of_nonneg_left (by rw [le_abs]; right; linarith [bend z hz]) (abs_nonneg _)
  · have hsub : uIcc t b ⊆ I := by
      rw [← segment_eq_uIcc]; exact hI.segment_subset ht hb
    obtain ⟨z, hz, e⟩ := mean_step (convex_uIcc t b) (fun x hx => df x (hsub hx)) (left_mem_uIcc) (right_mem_uIcc)
    obtain ⟨w, hw, e'⟩ := falls t ht z (hsub hz)
    rw [top, zero_add] at e'
    have hw' := bend w hw
    have : 0 ≤ (b - t) * (z - t) := by
      rcases le_total t b with h | h
      · rw [uIcc_of_le h] at hz; exact mul_nonneg (by linarith) (by linarith [hz.1])
      · rw [uIcc_of_ge h] at hz; exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith [hz.2])
    rw [e, e']
    nlinarith
  · have hsub : uIcc b t ⊆ I := by
      rw [← segment_eq_uIcc]; exact hI.segment_subset hb ht
    obtain ⟨z, hz, e⟩ := mean_step (g := fun x => f x + c / 2 * (x - b) ^ 2) (g' := fun x => g x + c * (x - b)) (convex_uIcc b t) (fun x hx => by
      have := (df x (hsub hx)).add ((((hasDerivAt_id x).sub_const b).pow 2).const_mul (c / 2))
      refine this.congr_deriv ?_
      simp; ring) left_mem_uIcc right_mem_uIcc
    simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, add_zero] at e
    obtain ⟨w, hw, e'⟩ := falls b hb z (hsub hz)
    have hw' := bend w hw
    have : 0 ≤ (t - b) * (z - b) := by
      rcases le_total b t with h | h
      · rw [uIcc_of_le h] at hz; exact mul_nonneg (by linarith) (by linarith [hz.1])
      · rw [uIcc_of_ge h] at hz; exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith [hz.2])
    have h₁ : (t - b) * (g z + c * (z - b)) ≤ (t - b) * g b := by
      rw [e']; nlinarith
    have h₂ : (t - b) * g b - c / 2 * (t - b) ^ 2 ≤ g b ^ 2 / (2 * c) := by
      rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg (g b - c * (t - b))]
    linarith

/-- **Theorem 3 (c)**: two shapes of the same height `L`, each value known between a lower and an upper number. However far one goes, neither range is above the other. -/
theorem same_height {L lo₁ hi₁ lo₂ hi₂ : ℝ} (h₁ : L ∈ Icc lo₁ hi₁) (h₂ : L ∈ Icc lo₂ hi₂) : lo₁ ≤ hi₂ ∧ lo₂ ≤ hi₁ ∧ (Icc lo₁ hi₁ ∩ Icc lo₂ hi₂).Nonempty :=
  ⟨h₁.1.trans h₂.2, h₂.1.trans h₁.2, L, h₁, h₂⟩

/-! ## Newton's steps, kept in -/

/-- The middle of a stretch. -/
noncomputable def middle (p : ℝ × ℝ) : ℝ := (p.1 + p.2) / 2

/-- Newton's step from `y`, or the middle where it would leave the stretch. -/
noncomputable def aim (g g' : ℝ → ℝ) (p : ℝ × ℝ) (y : ℝ) : ℝ := by
  classical exact if y - g y / g' y ∈ Icc p.1 p.2 then y - g y / g' y else middle p

/-- The part of the stretch on which the slope changes its sign, cut at `x`. -/
noncomputable def cut (g : ℝ → ℝ) (p : ℝ × ℝ) (x : ℝ) : ℝ × ℝ := if 0 ≤ g x then (x, p.2) else (p.1, x)

/-- One step: the stretch and the shape after it. -/
noncomputable def step (g g' : ℝ → ℝ) (s : (ℝ × ℝ) × ℝ) : (ℝ × ℝ) × ℝ :=
  let x := aim g g' s.1 s.2
  let p := cut g s.1 x
  (if p.2 - p.1 ≤ (s.1.2 - s.1.1) / 2 then p else cut g p (middle p), x)

/-- **Theorem 3 (b)**, the last part: these steps go to the shape at which the slope is 0. -/
theorem newton_arrives {g g' : ℝ → ℝ} {u v t : ℝ} (ht : t ∈ Icc u v) (sign : ∀ x ∈ Icc u v, (0 ≤ g x → x ≤ t) ∧ (g x < 0 → t ≤ x)) (y : ℝ) :
    let s := fun n => (step g g')^[n] ((u, v), y)
    (∀ n, t ∈ Icc (s n).1.1 (s n).1.2 ∧ (s n).1.2 - (s n).1.1 ≤ (v - u) / 2 ^ n) ∧ Tendsto (fun n => (s n).1.1) atTop (𝓝 t) ∧ Tendsto (fun n => (s n).1.2) atTop (𝓝 t) ∧
      Tendsto (fun n => (s n).2) atTop (𝓝 t) := by
  intro s
  have next : ∀ n, s (n + 1) = step g g' (s n) := fun n => Function.iterate_succ_apply' _ _ _
  -- what a cut keeps
  have keeps : ∀ (p : ℝ × ℝ) x, u ≤ p.1 → p.2 ≤ v → t ∈ Icc p.1 p.2 → x ∈ Icc p.1 p.2 →
      u ≤ (cut g p x).1 ∧ (cut g p x).2 ≤ v ∧ t ∈ Icc (cut g p x).1 (cut g p x).2 ∧ (cut g p x).2 - (cut g p x).1 ≤ p.2 - p.1 := fun p x h₁ h₂ h₃ h₄ => by
    have sx := sign x ⟨h₁.trans h₄.1, h₄.2.trans h₂⟩
    unfold cut
    split_ifs with c
    · exact ⟨h₁.trans h₄.1, h₂, ⟨sx.1 c, h₃.2⟩, by linarith [h₄.1]⟩
    · exact ⟨h₁, h₄.2.trans h₂, ⟨h₃.1, sx.2 (not_le.mp c)⟩, by linarith [h₄.2]⟩
  have mid_in : ∀ p : ℝ × ℝ, p.1 ≤ p.2 → middle p ∈ Icc p.1 p.2 := fun p h => by unfold middle; constructor <;> linarith
  have aim_in : ∀ p y, p.1 ≤ p.2 → aim g g' p y ∈ Icc p.1 p.2 := fun p y h => by
    unfold aim; split_ifs with c
    · exact c
    · exact mid_in p h
  have all : ∀ n, u ≤ (s n).1.1 ∧ (s n).1.2 ≤ v ∧ t ∈ Icc (s n).1.1 (s n).1.2 ∧ (s n).1.2 - (s n).1.1 ≤ (v - u) / 2 ^ n := fun n => by
    induction n with
    | zero => exact ⟨le_rfl, le_rfl, ht, by simp [s]⟩
    | succ n ih =>
      obtain ⟨h₁, h₂, h₃, h₄⟩ := ih
      have hle := h₃.1.trans h₃.2
      obtain ⟨k₁, k₂, k₃, k₄⟩ := keeps _ _ h₁ h₂ h₃ (aim_in _ (s n).2 hle)
      have e : (v - u) / 2 ^ (n + 1) = (v - u) / 2 ^ n / 2 := by rw [pow_succ]; field_simp
      rw [next, e]
      unfold step
      simp only
      split_ifs with c
      · exact ⟨k₁, k₂, k₃, by linarith⟩
      · have hle' := k₃.1.trans k₃.2
        obtain ⟨l₁, l₂, l₃, -⟩ := keeps _ _ k₁ k₂ k₃ (mid_in _ hle')
        refine ⟨l₁, l₂, l₃, ?_⟩
        have half : ∀ p : ℝ × ℝ, (cut g p (middle p)).2 - (cut g p (middle p)).1 = (p.2 - p.1) / 2 := fun p => by
          unfold cut middle; split_ifs <;> ring
        rw [half]; linarith
  have small : Tendsto (fun n : ℕ => (v - u) / 2 ^ n) atTop (𝓝 0) := by
    have := (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1:ℝ) / 2) (by norm_num) (by norm_num)).const_mul (v - u)
    rw [mul_zero] at this
    refine this.congr fun n => ?_
    rw [div_pow, one_pow]; ring
  have low := (tendsto_const_nhds (x := t)).sub small
  have high := (tendsto_const_nhds (x := t)).add small
  rw [sub_zero] at low
  rw [add_zero] at high
  have l₁ := tendsto_of_tendsto_of_tendsto_of_le_of_le low high (g := fun n => t - (v - u) / 2 ^ n) (f := fun n => (s n).1.1) (h := fun n => t + (v - u) / 2 ^ n)
    (fun n => by have := all n; simp only; linarith [this.2.2.1.2, this.2.2.2]) (fun n => by have := all n; simp only; linarith [this.2.2.1.2, this.2.2.1.1, this.2.2.2])
  have l₂ := tendsto_of_tendsto_of_tendsto_of_le_of_le low high (g := fun n => t - (v - u) / 2 ^ n) (f := fun n => (s n).1.2) (h := fun n => t + (v - u) / 2 ^ n)
    (fun n => by have := all n; simp only; linarith [this.2.2.1.2, this.2.2.1.1, this.2.2.2]) (fun n => by have := all n; simp only; linarith [this.2.2.1.1, this.2.2.2])
  refine ⟨fun n => (all n).2.2, l₁, l₂, (tendsto_add_atTop_iff_nat 1).mp ?_⟩
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le l₁ l₂ (fun n => ?_) (fun n => ?_) <;> simp only [next, step]
  · exact (aim_in _ _ ((all n).2.2.1.1.trans (all n).2.2.1.2)).1
  · exact (aim_in _ _ ((all n).2.2.1.1.trans (all n).2.2.1.2)).2

end Surpyval.SolvedManyPeaksNewton

#print axioms Surpyval.SolvedManyPeaksNewton.off_by_slope
#print axioms Surpyval.SolvedManyPeaksNewton.newton_arrives
#print axioms Surpyval.SolvedManyPeaksNewton.same_height
