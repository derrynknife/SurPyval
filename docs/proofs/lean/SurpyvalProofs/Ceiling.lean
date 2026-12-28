import SurpyvalProofs.Between

/-!
# A ceiling on the curve, strip by strip

How a list of strips proves that no Weibull is more likely than a given number, whatever peaks there are:
the general part of Theorems 10a and 10b of `docs/proofs/counting_peaks.rst`.

* `line_ceiling`: how high the log-likelihood can be on a line through a strip of shapes, from its value
  and slope in the middle and a bound on how its slope changes (`W` of Theorem 10a);
* `gain_ceiling`: how much a better rate can add, from the slope in the rate and a bound on how it bends
  (Theorem 10b);
* `strip_ceiling`: the two together, for a sample;
* `strips_cover`: strips that follow each other cover what lies between the first and the last end.
-/

open Real Set Filter Topology

namespace Surpyval

/-- **On the line.** If the slope of `G` changes at a rate of at most `K` on the strip, `G` is there at most
its value in the middle, `|slope| * h` and `max K 0 * h ^ 2 / 2`. -/
theorem line_ceiling {G G' G'' : ℝ → ℝ} {m h K : ℝ}
    (h1 : ∀ b ∈ Icc (m - h) (m + h), HasDerivAt G (G' b) b)
    (h2 : ∀ b ∈ Icc (m - h) (m + h), HasDerivAt G' (G'' b) b)
    (hK : ∀ b ∈ Icc (m - h) (m + h), G'' b ≤ K) {b : ℝ} (hb : b ∈ Icc (m - h) (m + h)) :
    G b ≤ G m + |G' m| * h + max K 0 * h ^ 2 / 2 := by
  have hh : 0 ≤ h := by linarith [hb.1, hb.2]
  have hm : m ∈ Icc (m - h) (m + h) := ⟨by linarith, by linarith⟩
  -- less a parabola the function is concave, so it is below its tangent in the middle
  set F : ℝ → ℝ := fun x => G x - max K 0 * (x - m) ^ 2 / 2 with hF
  have dF : ∀ x ∈ Icc (m - h) (m + h), HasDerivAt F (G' x - max K 0 * (x - m)) x := by
    intro x hx
    have h3 : HasDerivAt (fun x : ℝ => max K 0 * (x - m) ^ 2 / 2) (max K 0 * (x - m)) x := by
      have h4 := ((((hasDerivAt_id x).sub_const m).pow 2).const_mul (max K 0)).div_const 2
      exact h4.congr_deriv (by simp only [id]; ring)
    exact (h1 x hx).sub h3
  have dF' : ∀ x ∈ Icc (m - h) (m + h),
      HasDerivAt (fun x => G' x - max K 0 * (x - m)) (G'' x - max K 0) x := by
    intro x hx
    have h4 := ((hasDerivAt_id x).sub_const m).const_mul (max K 0)
    exact ((h2 x hx).sub h4).congr_deriv (by ring)
  have hc : ConcaveOn ℝ (Icc (m - h) (m + h)) F := by
    apply concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc _ _)
      (f' := fun x => G' x - max K 0 * (x - m)) (f'' := fun x => G'' x - max K 0)
    · exact fun x hx => (dF x hx).continuousAt.continuousWithinAt
    · exact fun x hx => (dF x (interior_subset hx)).hasDerivWithinAt
    · exact fun x hx => (dF' x (interior_subset hx)).hasDerivWithinAt
    · intro x hx
      linarith [hK x (interior_subset hx), le_max_left K 0]
  have dm := dF m hm
  rw [sub_self, mul_zero, sub_zero] at dm
  have tangent : F b ≤ F m + G' m * (b - m) := by
    rcases lt_trichotomy b m with hlt | rfl | hgt
    · have h5 := hc.le_slope_of_hasDerivAt hb hm hlt dm
      rw [slope_def_field, le_div_iff₀ (by linarith)] at h5
      linarith
    · simp
    · have h5 := hc.slope_le_of_hasDerivAt hm hb hgt dm
      rw [slope_def_field, div_le_iff₀ (by linarith)] at h5
      linarith
  have habs : |b - m| ≤ h := abs_le.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have h6 : G' m * (b - m) ≤ |G' m| * h := by
    calc G' m * (b - m) ≤ |G' m * (b - m)| := le_abs_self _
      _ = |G' m| * |b - m| := abs_mul _ _
      _ ≤ |G' m| * h := mul_le_mul_of_nonneg_left habs (abs_nonneg _)
  have h7 : (b - m) ^ 2 ≤ h ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) habs 2
  have h8 := mul_le_mul_of_nonneg_left h7 (le_max_right K 0)
  have e1 : F b = G b - max K 0 * (b - m) ^ 2 / 2 := rfl
  have e2 : F m = G m := by simp [hF]
  rw [e1, e2] at tangent
  linarith

/-- **What a better rate adds.** `g` is concave in the rate, counted from that of the line. If its slope at 1
is at most `s` in size, and it bends by at least `μ` within `f` of 1, with `s ≤ f * μ`, it is nowhere more
than `s ^ 2 / (2 μ)` above its value at 1. -/
theorem gain_ceiling {g g' g'' : ℝ → ℝ} {f s μ : ℝ} (hf : 0 < f) (hf1 : f < 1) (hμ : 0 < μ)
    (hc : ConcaveOn ℝ (Ioi 0) g) (h1 : ∀ x ∈ Icc (1 - f) (1 + f), HasDerivAt g (g' x) x)
    (h2 : ∀ x ∈ Icc (1 - f) (1 + f), HasDerivAt g' (g'' x) x)
    (hb : ∀ x ∈ Icc (1 - f) (1 + f), g'' x ≤ -μ) (hs : |g' 1| ≤ s) (hsf : s ≤ f * μ) {x : ℝ}
    (hx : 0 < x) : g x ≤ g 1 + s ^ 2 / (2 * μ) := by
  have h1m : (1:ℝ) ∈ Icc (1 - f) (1 + f) := ⟨by linarith, by linarith⟩
  have hs0 : 0 ≤ s := (abs_nonneg _).trans hs
  obtain ⟨hs1, hs2⟩ := abs_le.mp hs
  -- the slope falls at a rate of at least `μ`
  have anti : ∀ a ∈ Icc (1 - f) (1 + f), ∀ c ∈ Icc (1 - f) (1 + f), a ≤ c →
      g' c + μ * c ≤ g' a + μ * a := by
    have : AntitoneOn (fun x => g' x + μ * x) (Icc (1 - f) (1 + f)) := by
      have d : ∀ x ∈ Icc (1 - f) (1 + f), HasDerivAt (fun x => g' x + μ * x) (g'' x + μ) x := by
        intro x hx
        exact ((h2 x hx).add ((hasDerivAt_id x).const_mul μ)).congr_deriv (by ring)
      refine antitoneOn_of_deriv_nonpos (convex_Icc _ _)
        (fun x hx => (d x hx).continuousAt.continuousWithinAt)
        (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt)
        fun x hx => ?_
      rw [(d x (interior_subset hx)).deriv]; linarith [hb x (interior_subset hx)]
    exact fun a ha c hc h => this ha hc h
  -- near 1 it is below a parabola
  have near : ∀ y ∈ Icc (1 - f) (1 + f), g y ≤ g 1 + s ^ 2 / (2 * μ) := by
    intro y hy
    have h3 := line_ceiling (G := fun t => g t + μ * (t - 1) ^ 2 / 2 - g' 1 * (t - 1))
      (G' := fun t => g' t + μ * (t - 1) - g' 1) (G'' := fun t => g'' t + μ) (m := 1) (h := f)
      (K := 0) (fun t ht => by
        have h4 := ((((hasDerivAt_id t).sub_const 1).pow 2).const_mul μ).div_const 2
        have h5 := ((hasDerivAt_id t).sub_const 1).const_mul (g' 1)
        exact (((h1 t ht).add h4).sub h5).congr_deriv (by simp only [id]; ring))
      (fun t ht => by
        have h4 := ((hasDerivAt_id t).sub_const 1).const_mul μ
        exact (((h2 t ht).add h4).sub_const (g' 1)).congr_deriv (by ring))
      (fun t ht => by linarith [hb t ht]) hy
    simp only [sub_self, max_self, zero_mul, zero_div, add_zero, mul_zero, sub_zero, ne_eq,
      OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, abs_zero] at h3
    -- `c t - μ t ^ 2 / 2` is at most `c ^ 2 / (2 μ)`
    have h6 : g' 1 * (y - 1) - μ * (y - 1) ^ 2 / 2 ≤ g' 1 ^ 2 / (2 * μ) := by
      rw [le_div_iff₀ (by positivity)]
      nlinarith [sq_nonneg (μ * (y - 1) - g' 1)]
    have h7 : g' 1 ^ 2 / (2 * μ) ≤ s ^ 2 / (2 * μ) := by
      gcongr ?_ / _
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hs 2
    linarith
  by_cases c1 : x < 1 - f
  · -- further down it rises towards `1 - f`
    have hy : (1 - f) ∈ Icc (1 - f) (1 + f) := ⟨le_rfl, by linarith⟩
    have h3 := anti _ hy _ h1m (by linarith)
    have h4 := hc.le_slope_of_hasDerivAt (mem_Ioi.mpr hx) (mem_Ioi.mpr (by linarith)) c1 (h1 _ hy)
    rw [slope_def_field, le_div_iff₀ (by linarith)] at h4
    have h5 : 0 ≤ g' (1 - f) := by nlinarith
    have h6 := mul_nonneg h5 (show 0 ≤ 1 - f - x by linarith)
    linarith [near _ hy]
  by_cases c2 : 1 + f < x
  · have hy : (1 + f) ∈ Icc (1 - f) (1 + f) := ⟨by linarith, le_rfl⟩
    have h3 := anti _ h1m _ hy (by linarith)
    have h4 := hc.slope_le_of_hasDerivAt (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr hx) c2 (h1 _ hy)
    rw [slope_def_field, div_le_iff₀ (by linarith)] at h4
    have h5 : g' (1 + f) ≤ 0 := by nlinarith
    have h6 := mul_nonpos_of_nonpos_of_nonneg h5 (show 0 ≤ x - (1 + f) by linarith)
    linarith [near _ hy]
  exact near x ⟨not_lt.mp c1, not_lt.mp c2⟩

/-- **One strip.** `L` is a log-likelihood in the shape and the rate, concave in the rate, and `line` a rate
for each shape. `W` bounds it on the line, all over the strip, and what a better rate adds is bounded by
`gain_ceiling`. Then no rate gives more. -/
theorem strip_ceiling {L : ℝ → ℝ → ℝ} {line : ℝ → ℝ} {I : Set ℝ} {W f s μ : ℝ}
    (hc : ∀ b ∈ I, ConcaveOn ℝ (Ioi 0) (L b)) (hl : ∀ b ∈ I, 0 < line b)
    (hW : ∀ b ∈ I, L b (line b) ≤ W) (hf : 0 < f) (hf1 : f < 1) (hμ : 0 < μ) (hsf : s ≤ f * μ)
    (hg : ∀ b ∈ I, ∃ g' g'' : ℝ → ℝ,
      (∀ x ∈ Icc (1 - f) (1 + f), HasDerivAt (fun x => L b (x * line b)) (g' x) x) ∧
      (∀ x ∈ Icc (1 - f) (1 + f), HasDerivAt g' (g'' x) x) ∧
      (∀ x ∈ Icc (1 - f) (1 + f), g'' x ≤ -μ) ∧ |g' 1| ≤ s) :
    ∀ b ∈ I, ∀ lam, 0 < lam → L b lam ≤ W + s ^ 2 / (2 * μ) := by
  intro b hb lam hlam
  obtain ⟨g', g'', h1, h2, h3, h4⟩ := hg b hb
  have hp := hl b hb
  have hc' : ConcaveOn ℝ (Ioi 0) (fun x => L b (x * line b)) := by
    refine ⟨convex_Ioi 0, fun x hx y hy s t hs ht hst => ?_⟩
    have h := (hc b hb).2 (mem_Ioi.mpr (mul_pos hx hp)) (mem_Ioi.mpr (mul_pos hy hp)) hs ht hst
    simp only [smul_eq_mul] at h ⊢
    rwa [show (s * x + t * y) * line b = s * (x * line b) + t * (y * line b) by ring]
  have h := gain_ceiling hf hf1 hμ hc' h1 h2 h3 h4 hsf (div_pos hlam hp)
  simp only [one_mul, div_mul_cancel₀ _ hp.ne'] at h
  linarith [hW b hb]

/-- **Strips that follow each other.** Something holds at every shape between the first and the last end if
it holds on each strip. -/
theorem strips_cover {P : ℝ → Prop} (ends : ℕ → ℝ) (n : ℕ)
    (h : ∀ i < n, ∀ b ∈ Icc (ends i) (ends (i + 1)), P b) :
    ∀ b, ends 0 ≤ b → b < ends n → P b := by
  induction n with
  | zero => intro b h1 h2; exact absurd h1 (not_le.mpr h2)
  | succ n ih =>
    intro b h1 h2
    by_cases hb : b < ends n
    · exact ih (fun i hi => h i (Nat.lt_succ_of_lt hi)) b h1 hb
    · exact h n (Nat.lt_succ_self n) b ⟨not_lt.mp hb, h2.le⟩

end Surpyval

#print axioms Surpyval.line_ceiling
#print axioms Surpyval.gain_ceiling
#print axioms Surpyval.strip_ceiling
#print axioms Surpyval.strips_cover
