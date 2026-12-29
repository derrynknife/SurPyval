import SurpyvalProofs.OffsetsMixturesThird

/-!
# A peak beside a fit

Theorem 16 of `docs/proofs/offsets_mixtures.rst`. `ℓ` is any function with three continuous derivatives near the ball `|x| ≤ r`, in
coordinates with the fit at 0 and `ℓ''(0) = -I`. In the page it is the log-likelihood of a mixture, whose third derivative along
a direction of length 1 the package bounds by `K` (`OffsetsMixturesThirdRow`).
-/

open Set Filter Topology
open scoped InnerProductSpace

namespace Surpyval.OffsetsMixturesBeside

open OffsetsMixturesThird

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

lemma eval_slope {F G : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup G] [NormedSpace ℝ G]
    {A : ℝ → F →L[ℝ] G} {A' : F →L[ℝ] G} {t : ℝ} (h : HasDerivAt A A' t) (d : F) : HasDerivAt (fun t => A t d) (A' d) t := by
  have h1 := h.clm_apply (hasDerivAt_const t d)
  simpa using h1

lemma comp_line {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G] {f : E → G} {f' : E →L[ℝ] G} {a d : E} {t : ℝ}
    (h : HasFDerivAt f f' (a + t • d)) : HasDerivAt (fun t : ℝ => f (a + t • d)) (f' d) t := by
  have hl : HasDerivAt (fun t : ℝ => a + t • d) d t := by simpa using ((hasDerivAt_id t).smul_const d).const_add a
  exact h.comp_hasDerivAt t hl

/-- The slope along a line, and the slope of that. -/
lemma line_slopes {ℓ : E → ℝ} {a d : E} {t : ℝ} (h : ContDiffAt ℝ 3 ℓ (a + t • d)) :
    HasDerivAt (fun t : ℝ => ℓ (a + t • d)) (fderiv ℝ ℓ (a + t • d) d) t ∧
      HasDerivAt (fun t : ℝ => fderiv ℝ ℓ (a + t • d) d) (fderiv ℝ (fderiv ℝ ℓ) (a + t • d) d d) t := by
  have h1 : HasFDerivAt ℓ (fderiv ℝ ℓ (a + t • d)) (a + t • d) := (h.differentiableAt (by norm_num)).hasFDerivAt
  have h2 : HasFDerivAt (fderiv ℝ ℓ) (fderiv ℝ (fderiv ℝ ℓ) (a + t • d)) (a + t • d) :=
    ((h.fderiv_right (m := 2) (by norm_num)).differentiableAt (by norm_num)).hasFDerivAt
  exact ⟨comp_line h1, eval_slope (comp_line h2) d⟩

lemma eval_two {B : E → E →L[ℝ] E →L[ℝ] ℝ} {B' : E →L[ℝ] E →L[ℝ] E →L[ℝ] ℝ} {a x : E} {t : ℝ} (h : HasFDerivAt B B' (a + t • x)) (v w : E) :
    HasDerivAt (fun t : ℝ => B (a + t • x) v w) (B' x v w) t :=
  eval_slope (A := fun t : ℝ => B (a + t • x) v) (eval_slope (A := fun t : ℝ => B (a + t • x)) (comp_line h) v) w

lemma second_has {ℓ : E → ℝ} {x : E} (h : ContDiffAt ℝ 3 ℓ x) :
    HasFDerivAt (fderiv ℝ (fderiv ℝ ℓ)) (fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x) x := by
  have h1 : ContDiffAt ℝ 2 (fderiv ℝ ℓ) x := h.fderiv_right (by norm_num)
  have h2 : ContDiffAt ℝ 1 (fderiv ℝ (fderiv ℝ ℓ)) x := h1.fderiv_right (by norm_num)
  have h3 : DifferentiableAt ℝ (fderiv ℝ (fderiv ℝ ℓ)) x := h2.differentiableAt (by norm_num)
  exact h3.hasFDerivAt

lemma third_slope {ℓ : E → ℝ} {a d x : E} {t : ℝ} (h : ContDiffAt ℝ 3 ℓ (a + t • x)) :
    HasDerivAt (fun t : ℝ => fderiv ℝ (fderiv ℝ ℓ) (a + t • x) d d) (fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) (a + t • x) x d d) t :=
  eval_two (second_has h) d d

lemma second_symm {ℓ : E → ℝ} {x : E} (h : ContDiffAt ℝ 3 ℓ x) (v w : E) : fderiv ℝ (fderiv ℝ ℓ) x v w = fderiv ℝ (fderiv ℝ ℓ) x w v :=
  h.isSymmSndFDerivAt (by simp; norm_num) v w

lemma third_symm {ℓ : E → ℝ} {x : E} (h : ContDiffAt ℝ 3 ℓ x) (u v w : E) :
    fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x u v w = fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x v u w ∧
      fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x u v w = fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x u w v := by
  constructor
  · have h1 : ContDiffAt ℝ 2 (fderiv ℝ ℓ) x := h.fderiv_right (by norm_num)
    have h2 : fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x u v = fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x v u := h1.isSymmSndFDerivAt (by simp) u v
    rw [h2]
  · -- the second derivative is symmetric near this place, and so is its slope
    have h0 : ContDiffAt ℝ 3 ℓ (x + (0 : ℝ) • u) := by simpa using h
    have a1 := eval_two (second_has h0) v w
    have a2 := eval_two (second_has h0) w v
    have hline : Tendsto (fun t : ℝ => x + t • u) (𝓝 0) (𝓝 x) := by
      have := (by fun_prop : Continuous fun t : ℝ => x + t • u).tendsto 0
      rwa [zero_smul, add_zero] at this
    have hev : (fun t : ℝ => fderiv ℝ (fderiv ℝ ℓ) (x + t • u) v w) =ᶠ[𝓝 0] fun t : ℝ => fderiv ℝ (fderiv ℝ ℓ) (x + t • u) w v := by
      filter_upwards [hline.eventually (h.eventually (by simp))] with t ht using second_symm ht v w
    have a3 := (a2.congr_of_eventuallyEq hev).unique a1
    rw [zero_smul, add_zero] at a3
    exact a3.symm

/-- What is supposed of the function: `g` is the length of its slope at the fit. -/
structure Beside (ℓ : E → ℝ) (r K : ℝ) : Prop where
  r_pos : 0 < r
  smooth : ∀ x, ‖x‖ ≤ r → ContDiffAt ℝ 3 ℓ x
  unit : ∀ u v, fderiv ℝ (fderiv ℝ ℓ) 0 u v = -⟪u, v⟫_ℝ
  third : ∀ x, ‖x‖ ≤ r → ∀ u, ‖u‖ = 1 → |fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) x u u u| ≤ K
  inside : ‖fderiv ℝ ℓ 0‖ + K * r ^ 2 / 2 < r
  small : K * r < 1

variable {ℓ : E → ℝ} {r K : ℝ}

/-- The second derivative changes by at most `K |x|` in any direction. -/
lemma second_near (H : Beside ℓ r K) {x : E} (hx : ‖x‖ ≤ r) (d : E) :
    fderiv ℝ (fderiv ℝ ℓ) x d d ≤ -(1 - K * ‖x‖) * ‖d‖ ^ 2 := by
  have hin (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : ‖t • x‖ ≤ r := by
    rw [norm_smul, Real.norm_of_nonneg ht.1]; exact (mul_le_of_le_one_left (norm_nonneg x) ht.2).trans hx
  have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => fderiv ℝ (fderiv ℝ ℓ) (0 + t • x) d d)
      (fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) (0 + t • x) x d d) t := fun t ht => third_slope (by rw [zero_add]; exact H.smooth _ (hin t ht))
  have bound : ∀ t ∈ Icc (0 : ℝ) 1, ‖fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) (0 + t • x) x d d‖ ≤ K * ‖x‖ * ‖d‖ ^ 2 := by
    intro t ht
    rw [zero_add]
    have h := H.smooth _ (hin t ht)
    let T : E →ₗ[ℝ] E →ₗ[ℝ] E →ₗ[ℝ] ℝ :=
      { toFun := fun u =>
          { toFun := fun v => (fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) (t • x) u v : E →ₗ[ℝ] ℝ)
            map_add' := fun a b => by ext w; simp
            map_smul' := fun a b => by ext w; simp }
        map_add' := fun a b => by ext v w; simp
        map_smul' := fun a b => by ext v w; simp }
    have hT (u v w : E) : T u v w = fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) (t • x) u v w := rfl
    have h12 (u v w : E) : T u v w = T v u w := (third_symm h u v w).1
    have h23 (u v w : E) : T u v w = T u w v := (third_symm h u v w).2
    have := along_two T h12 h23 (fun u hu => by rw [hT]; exact H.third _ (hin t ht) u hu) d x
    rwa [hT] at this
  have h1 := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (fun t ht => (hd t ht).hasDerivWithinAt) bound
    (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one)
  simp only [one_smul, zero_smul, zero_add, sub_zero, norm_one, mul_one] at h1
  rw [H.unit, real_inner_self_eq_norm_sq] at h1
  have := (le_abs_self _).trans h1
  nlinarith

/-- **Theorem 16** of offsets_mixtures.rst. Let `ℓ''(0) = -I` at the fit 0, `g = |ℓ'(0)|`, let the third derivative along every
direction of length 1 be at most `K` in size for `|x| ≤ r`, and `g + K r² / 2 < r`, `K r < 1`. Then there is exactly one place with
a slope of 0 in `|x| < r`; it is a peak, above every other place of the ball; and the fit is below it by at most
`g² / (2 (1 - K r))`. -/
theorem peak_beside_fit [FiniteDimensional ℝ E] (H : Beside ℓ r K) :
    ∃ x, (‖x‖ < r ∧ fderiv ℝ ℓ x = 0) ∧ (∀ y, ‖y‖ < r → fderiv ℝ ℓ y = 0 → y = x) ∧ IsLocalMax ℓ x ∧
      (∀ y, ‖y‖ ≤ r → y ≠ x → ℓ y < ℓ x) ∧ ℓ x ≤ ℓ 0 + ‖fderiv ℝ ℓ 0‖ ^ 2 / (2 * (1 - K * r)) := by
  have hr := H.r_pos
  have hm : 0 < 1 - K * r := by linarith [H.small]
  have way {a b : E} (ha : ‖a‖ ≤ r) (hb : ‖b‖ ≤ r) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : ‖a + t • (b - a)‖ ≤ r := by
    have h := (convex_closedBall (0 : E) r) (mem_closedBall_zero_iff.mpr ha) (mem_closedBall_zero_iff.mpr hb) (sub_nonneg.mpr ht.2) ht.1
      (by ring : 1 - t + t = 1)
    rw [mem_closedBall_zero_iff] at h
    rwa [show a + t • (b - a) = (1 - t) • a + t • b by rw [smul_sub, sub_smul, one_smul]; abel]
  -- in the ball `ℓ` curves down by `1 - K r` or more
  have curve {x : E} (hx : ‖x‖ ≤ r) (d : E) : fderiv ℝ (fderiv ℝ ℓ) x d d ≤ -(1 - K * r) * ‖d‖ ^ 2 := by
    have h1 := second_near H hx d
    by_cases hd : d = 0
    · simp [hd]
    have hK : 0 ≤ K := (abs_nonneg _).trans (H.third 0 (by simp [hr.le]) (‖d‖⁻¹ • d)
      (by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_pos_iff.mpr hd).ne']))
    have h2 := mul_le_mul_of_nonneg_left hx hK
    nlinarith [sq_nonneg ‖d‖]
  -- so it is below its parabola
  have parab {a b : E} (ha : ‖a‖ ≤ r) (hb : ‖b‖ ≤ r) : ℓ b ≤ ℓ a + fderiv ℝ ℓ a (b - a) - (1 - K * r) * ‖b - a‖ ^ 2 / 2 := by
    set d := b - a with hd'
    let s : ℝ → ℝ := fun t => fderiv ℝ ℓ (a + t • d) d + (1 - K * r) * ‖d‖ ^ 2 * t
    have hs : AntitoneOn s (Icc 0 1) := by
      refine antitoneOn_of_hasDerivWithinAt_nonpos (f' := fun t => fderiv ℝ (fderiv ℝ ℓ) (a + t • d) d d + (1 - K * r) * ‖d‖ ^ 2)
        (convex_Icc 0 1) (fun t ht => ?_) (fun t ht => ?_) fun t ht => ?_
      · exact ((line_slopes (H.smooth _ (way ha hb ht))).2.continuousAt.add (by fun_prop)).continuousWithinAt
      · have h1 := (line_slopes (H.smooth _ (way ha hb (interior_subset ht)))).2
        exact (h1.add ((hasDerivAt_id t).const_mul ((1 - K * r) * ‖d‖ ^ 2)) |>.congr_deriv (by ring)).hasDerivWithinAt
      · have := curve (way ha hb (interior_subset ht)) d; linarith
    let g : ℝ → ℝ := fun t => ℓ (a + t • d) - t * fderiv ℝ ℓ a d + (1 - K * r) * ‖d‖ ^ 2 * t ^ 2 / 2
    have hg : AntitoneOn g (Icc 0 1) := by
      have hgd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt g (s t - fderiv ℝ ℓ a d) t := fun t ht => by
        have h1 := (line_slopes (H.smooth _ (way ha hb ht))).1
        refine ((h1.sub ((hasDerivAt_id t).mul_const _)).add (((hasDerivAt_pow 2 t).const_mul ((1 - K * r) * ‖d‖ ^ 2)).div_const 2)).congr_deriv ?_
        simp only [s]; push_cast; ring
      refine antitoneOn_of_hasDerivWithinAt_nonpos (f' := fun t => s t - fderiv ℝ ℓ a d) (convex_Icc 0 1)
        (fun t ht => (hgd t ht).continuousAt.continuousWithinAt) (fun t ht => (hgd t (interior_subset ht)).hasDerivWithinAt) fun t ht => ?_
      have h1 := hs (left_mem_Icc.mpr zero_le_one) (interior_subset ht) (interior_subset ht).1
      simp only [s, zero_smul, add_zero, mul_zero] at h1
      simp only [s]; linarith
    have h1 := hg (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
    have e : a + d = b := by rw [hd']; abel
    simp only [g, one_smul, zero_smul, add_zero, one_mul, zero_mul, sub_zero, one_pow, mul_one, e] at h1
    have h4 : (1 - K * r) * ‖d‖ ^ 2 * 0 ^ 2 / 2 = 0 := by ring
    rw [h4, add_zero] at h1
    linarith
  -- the highest place of the closed ball
  have hcont : ContinuousOn ℓ (Metric.closedBall 0 r) := fun x hx =>
    (H.smooth x (mem_closedBall_zero_iff.mp hx)).continuousAt.continuousWithinAt
  obtain ⟨x, hx, htop⟩ := (isCompact_closedBall (0 : E) r).exists_isMaxOn ⟨0, Metric.mem_closedBall_self hr.le⟩ hcont
  have hx := mem_closedBall_zero_iff.mp hx
  have hz : ‖(0 : E)‖ ≤ r := by rw [norm_zero]; exact hr.le
  have hlt : ‖x‖ < r := by
    refine lt_of_le_of_ne hx fun he => ?_
    -- on the sphere the slope points inwards
    have hin (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : ‖(0 : E) + t • x‖ ≤ r := by simpa using way hz hx ht
    let c : ℝ → ℝ := fun t => fderiv ℝ ℓ (0 + t • x) x + r ^ 2 * t - K * r ^ 3 * t ^ 2 / 2
    have hc : AntitoneOn c (Icc 0 1) := by
      refine antitoneOn_of_hasDerivWithinAt_nonpos (f' := fun t => fderiv ℝ (fderiv ℝ ℓ) (0 + t • x) x x + r ^ 2 - K * r ^ 3 * t)
        (convex_Icc 0 1) (fun t ht => ?_) (fun t ht => ?_) fun t ht => ?_
      · exact (((line_slopes (H.smooth _ (hin t ht))).2.continuousAt.add (by fun_prop)).sub (by fun_prop)).continuousWithinAt
      · have h1 := (line_slopes (H.smooth _ (hin t (interior_subset ht)))).2
        exact (((h1.add ((hasDerivAt_id t).const_mul (r ^ 2))).sub (((hasDerivAt_pow 2 t).const_mul (K * r ^ 3)).div_const 2)).congr_deriv
          (by push_cast; ring)).hasDerivWithinAt
      · have ht' := interior_subset ht
        have h1 := second_near H (hin t ht') x
        rw [zero_add, norm_smul, Real.norm_of_nonneg ht'.1, he] at h1
        rw [zero_add]; nlinarith
    have h1 := hc (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
    simp only [c, one_smul, zero_smul, zero_add, mul_one, one_pow, mul_zero, add_zero] at h1
    have h2 := (le_abs_self _).trans ((fderiv ℝ ℓ 0).le_opNorm x)
    rw [he] at h2
    have h3 : fderiv ℝ ℓ x x < 0 := by
      have := mul_lt_mul_of_pos_right H.inside hr
      have h4 : K * r ^ 3 * 0 ^ 2 / 2 = 0 := by ring
      rw [h4, sub_zero] at h1
      nlinarith
    have hd : HasDerivAt (fun t : ℝ => ℓ (0 + t • x)) (fderiv ℝ ℓ x x) 1 := by
      have := (line_slopes (a := 0) (d := x) (t := 1) (by simpa using H.smooth x hx)).1
      simpa using this
    have h5 := ((hasDerivAt_iff_tendsto_slope.mp hd).eventually (gt_mem_nhds h3)).filter_mono (nhdsLT_le_nhdsNE 1)
    obtain ⟨t, g1, g2, g3⟩ := (h5.and (Ioo_mem_nhdsLT (show (0 : ℝ) < 1 by norm_num))).exists
    have h6 := htop (mem_closedBall_zero_iff.mpr (hin t ⟨g2.le, g3.le⟩))
    simp only [mem_ofPred_eq] at h6
    rw [slope_def_field, div_lt_iff_of_neg (by linarith), zero_mul, one_smul, zero_add x] at g1
    linarith
  have hloc : IsLocalMax ℓ x := by
    filter_upwards [Metric.isOpen_ball.mem_nhds (mem_ball_zero_iff.mpr hlt)] with y hy
    exact htop (Metric.ball_subset_closedBall hy)
  have h0 : fderiv ℝ ℓ x = 0 := hloc.fderiv_eq_zero
  have strict : ∀ y, ‖y‖ ≤ r → y ≠ x → ℓ y < ℓ x := by
    intro y hy hne
    have h1 := parab hx hy
    rw [h0, show (0 : E →L[ℝ] ℝ) (y - x) = 0 from rfl] at h1
    have : 0 < (1 - K * r) * ‖y - x‖ ^ 2 / 2 := by
      have := norm_pos_iff.mpr (sub_ne_zero.mpr hne); positivity
    linarith
  refine ⟨x, ⟨hlt, h0⟩, fun y hy hy0 => ?_, hloc, strict, ?_⟩
  · by_contra hne
    have h1 := strict y hy.le hne
    have h2 := parab hy.le hx
    rw [hy0, show (0 : E →L[ℝ] ℝ) (x - y) = 0 from rfl] at h2
    have : 0 ≤ (1 - K * r) * ‖x - y‖ ^ 2 / 2 := by positivity
    linarith
  · have h1 := parab hz hx
    rw [sub_zero] at h1
    have h2 := (le_abs_self _).trans ((fderiv ℝ ℓ 0).le_opNorm x)
    set g := ‖fderiv ℝ ℓ 0‖
    have h3 : g * ‖x‖ - (1 - K * r) * ‖x‖ ^ 2 / 2 ≤ g ^ 2 / (2 * (1 - K * r)) := by
      rw [le_div_iff₀ (by positivity)]
      nlinarith [sq_nonneg (g - (1 - K * r) * ‖x‖)]
    linarith

end Surpyval.OffsetsMixturesBeside

#print axioms Surpyval.OffsetsMixturesBeside.peak_beside_fit
