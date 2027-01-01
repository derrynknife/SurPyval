import SurpyvalProofs.MeasureWindowGumbel
import SurpyvalProofs.MeasureWindowOne

/-!
# Units seen through windows: a part left out of the cover that reaches the limits

Theorem 36, parts 3 and 4, of `docs/proofs/other_measures.rst` (section "Units seen through windows"), for the two-parameter Weibull, the Gumbel and the GumbelLEV, where
the part `K` that is left out of the cover around the fit reaches `h = 0` or `β = 0`. The points, the measure `S` (`squaresAt`, over `(h, β)`), the rectangles and what it
is for one to be settled are those of `MeasureWindowCells.lean`. `K` is the rectangle of the `h` from `u₀` to `u₁` and the `β` from `v₀` to `v₁`, where `u₀` and `v₀` can
be 0, and `u₁` and `v₁` are finite.

* `sides_are_limits`: the points `(h, β)` with a 0 are limit laws of the Weibull: the power law for `h = 0`, and an even hazard for `β = 0`.
* `plane_smooth`: `S` is twice continuously differentiable at every pair of numbers, so at those with a 0 too. Its slopes and bends there are the numbers that they tend to.
* `best_by_cells_to_limits` (part 3): the rectangles are settled for `f` and cover every Weibull outside `K`; a member in `K` has an `S` of at most `f`, and no more than
  that of any point of `K` with a 0. Then there is a best answer, and one is in `K`.
* `rises_to_the_side` and `rises_to_the_foot` (part 4): a bound of the second derivatives over `K` that shows `S` at a member of `K` to be below that at every point of
  `K` with `h = 0`, and with `β = 0`. `rise_by_h` and `rise_by_shape` are the same with the other ways in which the package gets what the other coordinate can win back
  (`WinsBack`).
* `best_by_cells_and_bends`: both together, as the package uses them.
* `gumbel_best_by_cells_to_limits` and `lev_best_by_cells_to_limits`: part 3 for the Gumbel and the GumbelLEV, which are fitted as Weibulls.
* `rises_from_the_end`: part 4 with the shape held (the Exponential and the Rayleigh). Part 3 is for them `line_best_in_piece`
  and `line_none_by_cover`.

**Taken as known:** that the numbers `A₁`, `A₂` and `B` bound the second derivatives over a rectangle and over `K` (the package works them out factor by factor). All of it
is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowEdges

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowOne

set_option linter.unusedSectionVars false

/-! ## The sum of squares is smooth over the whole plane -/

section One

variable {A P a x u v : ℝ} {b : WithTop ℝ}

lemma pow_line {y : ℝ} (hy : 0 < y) : ContDiff ℝ 2 fun β : ℝ => y ^ β := by
  simp only [rpow_def_of_pos hy]; fun_prop

lemma smooth_as {f g : ℝ → ℝ} (h : ContDiff ℝ 2 f) (e : ∀ t, g t = f t) : ContDiff ℝ 2 g := (funext e : g = f) ▸ h

/-- `v ^ β - u ^ β` with the factor `β` taken out. -/
lemma pow_sub_eq (hu : 0 < u) (hv : 0 < v) (β : ℝ) : v ^ β - u ^ β = β * (u ^ β * log (v / u) * mean (-(β * log (v / u)))) := by
  have k := gone_eq (-(β * log (v / u)))
  rw [gone, neg_neg] at k
  have e : v ^ β = u ^ β * exp (β * log (v / u)) := by
    rw [rpow_def_of_pos hv, rpow_def_of_pos hu, ← exp_add, log_div hv.ne' hu.ne']; congr 1; ring
  rw [e]
  linear_combination (-(u ^ β)) * k

lemma rho_line (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (huv : u < v) : ContDiff ℝ 2 fun β => rho A P β u v := by
  rcases hA.eq_or_lt with rfl | hA
  · rcases hu.eq_or_lt with rfl | hu
    · refine smooth_as (pow_line (div_pos huv hP)) fun β => ?_
      rcases eq_or_ne β 0 with rfl | h
      · simp [rho]
      · rw [rho, ite_eq_right h, zero_rpow h, sub_zero, sub_zero, div_rpow huv.le hP.le]
    · refine smooth_as (((pow_line (hu.trans huv)).sub (pow_line hu)).div (pow_line hP) fun β => (rpow_pos_of_pos hP β).ne') fun β => ?_
      rcases eq_or_ne β 0 with rfl | h
      · simp [rho, hu.ne']
      · rw [rho, ite_eq_right h, zero_rpow h, sub_zero]; rfl
  · have u0 := hA.trans_le hu
    have l : ∀ {s t : ℝ}, 0 < s → s < t → ContDiff ℝ 2 fun β => s ^ β * log (t / s) * mean (-(β * log (t / s))) := fun {s t} hs _ =>
      ((pow_line hs).mul contDiff_const).mul (mean_smooth.comp (by fun_prop))
    have pos : ∀ β, A ^ β * log (P / A) * mean (-(β * log (P / A))) ≠ 0 := fun β =>
      (mul_pos (mul_pos (rpow_pos_of_pos hA β) (log_pos ((one_lt_div hA).mpr hP))) (mean_pos _)).ne'
    refine smooth_as ((l u0 huv).div (l hA hP) pos) fun β => ?_
    rw [rho, ite_eq_right hA.ne']
    split_ifs with h
    · have m : mean 0 ≠ 0 := (mean_pos 0).ne'
      simp only [h, zero_mul, neg_zero, rpow_zero, one_mul, Pi.div_apply]
      exact (mul_div_mul_right _ _ m).symm
    · rw [pow_sub_eq u0 (u0.trans huv), pow_sub_eq hA (hA.trans hP)]
      exact mul_div_mul_left _ _ h

lemma part_is_rho (β a x b : ℝ) : part β a x b = rho a b β a x := by
  rw [part, rho]; split_ifs <;> rfl

lemma chance_plane (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) : ContDiff ℝ 2 fun z : ℝ × ℝ => chanceAt A P z.1 z.2 a x b := by
  induction b using WithTop.recTopCoe with
  | top =>
    have k : ContDiff ℝ 2 fun z : ℝ × ℝ => z.1 * rho A P z.2 a x := contDiff_fst.mul ((rho_line hA hP ha hx).comp contDiff_snd)
    exact contDiff_const.sub k.neg.exp
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    have kE : ContDiff ℝ 2 fun z : ℝ × ℝ => z.1 * rho A P z.2 a b := contDiff_fst.mul ((rho_line hA hP ha (hx.trans hb)).comp contDiff_snd)
    have kq : ContDiff ℝ 2 fun z : ℝ × ℝ => part z.2 a x b := by
      simp only [part_is_rho]
      exact (rho_line (hA.trans ha) (hx.trans hb) le_rfl hx).comp contDiff_snd
    simp only [chanceAt_real, byShare_eq]
    exact (kq.mul (mean_smooth.comp (kE.mul kq))).div (mean_smooth.comp kE) fun z => (mean_pos _).ne'

end One

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P f : ℝ}

/-- **The sum of squares is twice continuously differentiable over all pairs `(h, β)`**, so up to `h = 0` and `β = 0` and there. (What it is where one of the two is below 0
says nothing of any law.) -/
theorem plane_smooth (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) : ContDiff ℝ 2 fun z : ℝ × ℝ => squaresAt w p a x b A P z.1 z.2 :=
  ContDiff.sum fun i _ => contDiff_const.mul (((chance_plane hA hP (ha i) (hs.after i) (hs.before i)).sub contDiff_const).pow 2)

/-- **The points `(h, β)` with a 0 are limit laws.** For `h = 0` and `β > 0` it is the power law, and for `β = 0` the even hazard: with `l = h / log (P / A)` if the first start
`A` is above 0, and if not with `l = 0` and the chance `1 - exp (-h)` for the points with neither a start nor an end. -/
theorem sides_are_limits (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) {h β : ℝ} (hh : 0 ≤ h) (hβ : 0 ≤ β) (h0 : h = 0 ∨ β = 0) :
    IsLimitLaw a x b fun i => chanceAt A P h β (a i) (x i) (b i) := by
  have same : ∀ {F G : ι → ℝ}, IsLimitLaw a x b F → (∀ i, F i = G i) → IsLimitLaw a x b G := fun h e => funext e ▸ h
  rcases hβ.eq_or_lt with rfl | hβ
  · rcases hA.eq_or_lt with rfl | hA
    · refine same (.evenZero (q := gone h) ⟨gone_nonneg hh, (gone_lt_one h).le⟩) fun i => ?_
      have hx := hs.after i
      have hb := hs.before i
      generalize a i = a at hx ⊢
      generalize b i = b at hb ⊢
      induction b using WithTop.recTopCoe with
      | top =>
        rw [chanceAt_top, rho, ite_eq_left rfl, ite_eq_left rfl]
        simp only [evenZero]
        split_ifs
        · rw [mul_one]
        · rw [mul_zero, gone_zero]
      | coe b =>
        rw [chanceAt_real, rho, ite_eq_left rfl, ite_eq_left rfl, part, ite_eq_left rfl]
        simp only [evenZero]
        split_ifs
        · rw [byShare, mul_one]
          split_ifs with k
          · rfl
          · rw [mul_one, div_self]
            exact (gone_pos (hh.lt_of_ne (Ne.symm k))).ne'
        · rw [mul_zero, byShare, ite_eq_left rfl]
    · have lP := log_pos ((one_lt_div hA).mpr hP)
      have a0 : ∀ i, 0 < a i := fun i => hA.trans_le (ha i)
      have r : ∀ {u v : ℝ}, rho A P 0 u v = log (v / u) / log (P / A) := fun {u v} => by rw [rho, ite_eq_left rfl, ite_eq_right hA.ne']
      rcases hh.eq_or_lt with rfl | hh
      · refine same (.evenZero (q := 0) (by norm_num)) fun i => ?_
        have pa := (a0 i).ne'
        generalize b i = b
        induction b using WithTop.recTopCoe with
        | top => rw [chanceAt_top, zero_mul, gone_zero]; simp [evenZero]
        | coe b => rw [chanceAt_real, zero_mul, byShare, ite_eq_left rfl, part, ite_eq_left rfl, ite_eq_right pa]; simp only [evenZero, ite_eq_right pa]
      · refine same (.even (l := h / log (P / A)) (div_pos hh lP)) fun i => ?_
        have pa := a0 i
        have hx := hs.after i
        have hb := hs.before i
        have e : ∀ {y : ℝ}, 0 < y → gone (h * rho A P 0 (a i) y) = 1 - (a i / y) ^ (h / log (P / A)) := fun {y} hy => by
          rw [r, gone, rpow_def_of_pos (div_pos pa hy), ← inv_div y, log_inv]; congr 2; ring
        generalize b i = b at hb ⊢
        induction b using WithTop.recTopCoe with
        | top => rw [chanceAt_top, e (pa.trans hx)]; rfl
        | coe b =>
          have hb := WithTop.coe_lt_coe.mp hb
          have pb : 0 < h * rho A P 0 (a i) b := by rw [r]; exact mul_pos hh (div_pos (log_pos ((one_lt_div pa).mpr (hx.trans hb))) lP)
          rw [chanceAt_real, byShare_of_pos pb, mul_assoc, rho_mul_part hA.le hP le_rfl (ha i) hx hb.le, e (pa.trans hx), e (pa.trans (hx.trans hb))]
          rfl
  · obtain rfl : h = 0 := h0.resolve_right hβ.ne'
    exact same (.power hβ) fun i => (chance_zero hβ).symm

/-! ## Part 3: a part `K` that reaches the limits -/

variable {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} {u₀ u₁ v₀ v₁ h₀ β₀ : ℝ}

/-- **Theorem 36, part 3: a best answer, by a cover of all but a part `K` that can reach the limits.** The rectangles are settled for `f`, and every Weibull is in one of
them or has its `h` between `u₀` and `u₁` and its `β` between `v₀` and `v₁`; `u₀` and `v₀` can be 0. One of these Weibulls, with `h₀` and `β₀` above 0, has a sum of squares
of at most `f`, and no more than any point of `K` with `h = 0` or `β = 0` has. Then there is a best answer, and one is in `K`. (If `u₀` and `v₀` are above 0 there are no such
points, and it is `best_by_cells`.) -/
theorem best_by_cells_to_limits (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hh₀ : 0 < h₀) (hβ₀ : 0 < β₀)
    (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc v₀ v₁) (hf : squaresAt w p a x b A P h₀ β₀ ≤ f)
    (limits : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, h = 0 ∨ β = 0 → squaresAt w p a x b A P h₀ β₀ ≤ squaresAt w p a x b A P h β)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) ∨ Covered A P flat steep α β) :
    ∃ α β, (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) ∧ IsLeast w p a x b α β := by
  -- a lowest point of `K` with both numbers above 0
  obtain ⟨h', β', hh', hβ', hz, hmin⟩ : ∃ h' β', 0 < h' ∧ 0 < β' ∧ (h' ∈ Icc u₀ u₁ ∧ β' ∈ Icc v₀ v₁) ∧
      ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, squaresAt w p a x b A P h' β' ≤ squaresAt w p a x b A P h β := by
    obtain ⟨⟨h', β'⟩, hz, hmin⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMinOn ⟨(h₀, β₀), hin⟩ (plane_smooth hs hA hP ha).continuous.continuousOn
    have low : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, squaresAt w p a x b A P h' β' ≤ squaresAt w p a x b A P h β := fun h hh β hβ => hmin (a := (h, β)) ⟨hh, hβ⟩
    by_cases c : h' = 0 ∨ β' = 0
    · exact ⟨h₀, β₀, hh₀, hβ₀, hin, fun h hh β hβ => (limits h' hz.1 β' hz.2 c).trans (low h hh β hβ)⟩
    · push Not at c
      exact ⟨h', β', lt_of_le_of_ne (hu.trans hz.1.1) (Ne.symm c.1), lt_of_le_of_ne (hv.trans hz.2.1) (Ne.symm c.2), hz, low⟩
  obtain ⟨α', hα', rfl⟩ := height_onto hA hP hh' hβ'
  refine ⟨α', β', hz, hα', hβ', fun α β hα hβ => ?_⟩
  rw [squares_by_height hs hA hP hα' hβ']
  rcases cover α β hα hβ with k | k
  · rw [squares_by_height hs hA hP hα hβ]; exact hmin _ k.1 _ k.2
  · exact ((hmin _ hin.1 _ hin.2).trans hf).trans (covered_bound hs hA hP ha sides sides' settled settled' hα hβ k)

/-! ## Part 4: that a member is below the limits in `K` -/

section General

variable {S : ℝ → ℝ → ℝ}

/-- Taylor's formula for a function of two numbers, with bounds of the second derivatives over a convex part `K` of the plane. -/
theorem plane_low (hS : ContDiff ℝ 2 fun z : ℝ × ℝ => S z.1 z.2) {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) {A₁ A₂ B : ℝ}
    (hb : ∀ z ∈ K, A₁ ≤ bendHH S z.1 z.2 ∧ A₂ ≤ bendBB S z.1 z.2 ∧ |bendHB S z.1 z.2| ≤ B) {c θ : ℝ × ℝ} (hc : c ∈ K) (hθ : θ ∈ K) :
    S c.1 c.2 + (slopeH S c.1 c.2 * (θ.1 - c.1) + slopeB S c.1 c.2 * (θ.2 - c.2)) +
      1 / 2 * (A₁ * (θ.1 - c.1) ^ 2 + A₂ * (θ.2 - c.2) ^ 2 - 2 * B * |(θ.1 - c.1) * (θ.2 - c.2)|) ≤ S θ.1 θ.2 := by
  have hS' := hS.contDiffOn (s := univ)
  set f : ℝ × ℝ → ℝ := fun z => S z.1 z.2 with hf
  set e : ℝ × ℝ := θ - c with he
  have e1 : θ.1 - c.1 = e.1 := rfl
  have e2 : θ.2 - c.2 = e.2 := rfl
  rw [e1, e2]
  have ee : e = e.1 • ((1 : ℝ), (0 : ℝ)) + e.2 • ((0 : ℝ), (1 : ℝ)) := by ext <;> simp
  have on : ∀ t ∈ Icc (0 : ℝ) 1, c + t • e ∈ K := fun t ht => hK.add_smul_sub_mem hc hθ ht
  have line : ∀ t : ℝ, HasDerivAt (fun t : ℝ => c + t • e) e t := fun t => by
    have := ((hasDerivAt_id t).smul_const e).const_add c
    simpa using this
  have D1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => f (c + t • e)) (fderiv ℝ f (c + t • e) e) t := fun t _ =>
    HasFDerivAt.comp_hasDerivAt (x := t) (f := fun t : ℝ => c + t • e) (l := f) ((hS.differentiable two_ne_zero) _).hasFDerivAt (line t)
  have D2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => fderiv ℝ f (c + t • e) e) (fderiv ℝ (fderiv ℝ f) (c + t • e) e e) t := fun t _ => by
    have d := ((hS.contDiffAt.fderiv_right (x₀ := c + t • e) (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
    have k := HasFDerivAt.comp_hasDerivAt (x := t) (f := fun t : ℝ => c + t • e) (l := fderiv ℝ f) d (line t)
    exact (k.clm_apply (hasDerivAt_const _ e)).congr_deriv (by simp)
  have low : ∀ t ∈ Icc (0 : ℝ) 1, A₁ * e.1 ^ 2 + A₂ * e.2 ^ 2 - 2 * B * |e.1 * e.2| ≤ fderiv ℝ (fderiv ℝ f) (c + t • e) e e := fun t ht => by
    obtain ⟨b1, b2, b3⟩ := hb _ (on t ht)
    obtain ⟨k1, k2, k3⟩ := bends_are isOpen_univ hS' (mem_univ (c + t • e))
    have sym := (hS.contDiffAt (x := c + t • e)).isSymmSndFDerivAt (by simp) ((1 : ℝ), (0 : ℝ)) ((0 : ℝ), (1 : ℝ))
    rw [k1] at b1; rw [k3] at b2; rw [k2] at b3
    set Q := fderiv ℝ (fderiv ℝ f) (c + t • e)
    have expand : Q e e = Q (1, 0) (1, 0) * e.1 ^ 2 + Q (0, 1) (0, 1) * e.2 ^ 2 + 2 * (Q (0, 1) (1, 0) * (e.1 * e.2)) := by
      conv_lhs => rw [ee]
      simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
      rw [sym]; ring
    rw [expand]
    have m1 := mul_le_mul_of_nonneg_right b1 (sq_nonneg e.1)
    have m2 := mul_le_mul_of_nonneg_right b2 (sq_nonneg e.2)
    have m3 := neg_abs_le (Q (0, 1) (1, 0) * (e.1 * e.2))
    rw [abs_mul] at m3
    have m4 := mul_le_mul_of_nonneg_right b3 (abs_nonneg (e.1 * e.2))
    linarith
  have k := line_low D1 D2 low
  obtain ⟨s1, s2⟩ := slopes_are isOpen_univ hS' (mem_univ c)
  have g0 : fderiv ℝ f (c + (0 : ℝ) • e) e = slopeH S c.1 c.2 * e.1 + slopeB S c.1 c.2 * e.2 := by
    rw [zero_smul, add_zero, s1, s2]
    conv_lhs => rw [ee]
    simp only [map_add, map_smul, smul_eq_mul]; ring
  have g1 : f (c + (1 : ℝ) • e) = S θ.1 θ.2 := by rw [one_smul, he, add_sub_cancel]
  have g2 : f (c + (0 : ℝ) • e) = S c.1 c.2 := by rw [zero_smul, add_zero]
  simp only [g0, g1, g2] at k
  linarith

/-- **What the other coordinate can win back**, at most `r`, on the way from a member to a limit: the one coordinate goes down by `s`, and the other from `t₀` to some number
from 0 to `t₁`. `g` is the slope by the other, `m` a number that its second derivative is not below, and `B` one that the mixed derivative is not above in size.

* `any`: `(|g| + B s) ^ 2 / (2 m)`, for an `m` above 0 (the page's);
* `up`: `(B s - g) ^ 2 / (2 m)`, if the other begins at 0, so that it can only go up;
* `none`: nothing, if it begins at 0 and the slope up is enough for all of its side: `B s ≤ g + min m 0 / 2 * t₁`, whatever the sign of `m`. -/
inductive WinsBack (t₀ t₁ g m B s : ℝ) : ℝ → Prop
  | any (hm : 0 < m) : WinsBack t₀ t₁ g m B s ((|g| + B * s) ^ 2 / (2 * m))
  | up (h0 : t₀ = 0) (hm : 0 < m) : WinsBack t₀ t₁ g m B s ((B * s - g) ^ 2 / (2 * m))
  | none (h0 : t₀ = 0) (hg : B * s ≤ g + min m 0 / 2 * t₁) : WinsBack t₀ t₁ g m B s 0

lemma vertex {m c : ℝ} (hm : 0 < m) (t : ℝ) : -(c ^ 2 / (2 * m)) ≤ m / 2 * t ^ 2 - c * t := by
  have e : m / 2 * t ^ 2 - c * t + c ^ 2 / (2 * m) = (m * t - c) ^ 2 / (2 * m) := by field_simp; ring
  have := div_nonneg (sq_nonneg (m * t - c)) (mul_pos two_pos hm).le
  linarith

lemma wins_back {t₀ t₁ g m B s r t : ℝ} (hr : WinsBack t₀ t₁ g m B s r) (ht : t ∈ Icc 0 t₁) :
    -r ≤ g * (t - t₀) + m / 2 * (t - t₀) ^ 2 - B * s * |t - t₀| := by
  cases hr with
  | any hm =>
    have k := vertex (c := |g| + B * s) hm |t - t₀|
    rw [sq_abs] at k
    have l := neg_abs_le (g * (t - t₀))
    rw [abs_mul] at l
    linarith
  | up h0 hm =>
    subst h0
    have k := vertex (c := B * s - g) hm t
    rw [sub_zero, abs_of_nonneg ht.1]
    linarith
  | none h0 hg =>
    subst h0
    rw [sub_zero, abs_of_nonneg ht.1, neg_zero]
    have k1 := mul_le_mul_of_nonpos_left ht.2 (min_le_right m 0)
    have k2 := mul_le_mul_of_nonneg_right (min_le_left m 0) ht.1
    have k3 : 0 ≤ t * (g - B * s + m / 2 * t) := mul_nonneg ht.1 (by linarith)
    linarith

end General

section Bends

variable {A₁ A₂ B r : ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
include hs hA hP ha

/-- **Below the limits with `h = 0`.** `K` is the rectangle of the `h` from 0 to `u₁` and the `β` from `v₀ ≥ 0` to `v₁`. Over it the second derivatives of `S` are at least
`A₁` and `A₂`, and the mixed one is at most `B` in size (taken as known). `(h₀, β₀)` is a point of `K`, `r` a number that `β` can win back at most, and `A₁ h₀ ^ 2 / 2 - |S_h|
h₀ - r` is above 0, with the slope `S_h` at the point. Then `S` is lower there than at every point `(0, β)` of `K`. -/
theorem rise_by_h (hv : 0 ≤ v₀) (hb : ∀ h ∈ Icc 0 u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧
      |bendHB (squaresAt w p a x b A P) h β| ≤ B) (hin : h₀ ∈ Icc 0 u₁ ∧ β₀ ∈ Icc v₀ v₁) (hr : WinsBack β₀ v₁ (slopeB (squaresAt w p a x b A P) h₀ β₀) A₂ B h₀ r)
    (rise : 0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β₀| * h₀ - r) :
    ∀ β ∈ Icc v₀ v₁, squaresAt w p a x b A P h₀ β₀ < squaresAt w p a x b A P 0 β := fun β hβ => by
  have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc 0 u₁).prod (convex_Icc v₀ v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (h₀, β₀)) (θ := (0, β)) hin
    ⟨⟨le_rfl, hin.1.1.trans hin.1.2⟩, hβ⟩
  have l := wins_back hr ⟨hv.trans hβ.1, hβ.2⟩
  have m := mul_le_mul_of_nonneg_right (le_abs_self (slopeH (squaresAt w p a x b A P) h₀ β₀)) hin.1.1
  simp only [zero_sub, neg_mul, abs_neg, neg_sq, abs_mul, abs_of_nonneg hin.1.1] at k
  linarith

/-- **Below the limits with `β = 0`**: the same with `h` and `β` changed about. `K` is the rectangle of the `h` from `u₀ ≥ 0` to `u₁` and the `β` from 0 to `v₁`. -/
theorem rise_by_shape (hu : 0 ≤ u₀) (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧
      |bendHB (squaresAt w p a x b A P) h β| ≤ B) (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc 0 v₁) (hr : WinsBack h₀ u₁ (slopeH (squaresAt w p a x b A P) h₀ β₀) A₁ B β₀ r)
    (rise : 0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB (squaresAt w p a x b A P) h₀ β₀| * β₀ - r) :
    ∀ h ∈ Icc u₀ u₁, squaresAt w p a x b A P h₀ β₀ < squaresAt w p a x b A P h 0 := fun h hh => by
  have k := plane_low (plane_smooth hs hA hP ha) ((convex_Icc u₀ u₁).prod (convex_Icc 0 v₁)) (fun z hz => hb z.1 hz.1 z.2 hz.2) (c := (h₀, β₀)) (θ := (h, 0)) hin
    ⟨hh, ⟨le_rfl, hin.2.1.trans hin.2.2⟩⟩
  have l := wins_back hr ⟨hu.trans hh.1, hh.2⟩
  have m := mul_le_mul_of_nonneg_right (le_abs_self (slopeB (squaresAt w p a x b A P) h₀ β₀)) hin.2.1
  simp only [zero_sub, mul_neg, abs_neg, neg_sq, abs_mul, abs_of_nonneg hin.2.1] at k
  linarith

/-- **Theorem 36, part 4.** `K` reaches `h = 0`, and over it the second derivatives of `S` are at least `A₁` and `A₂ > 0`, and the mixed one is at most `B` in size. At a point
`(h₀, β₀)` of it `A₁ h₀ ^ 2 / 2 - |S_h| h₀ - (|S_β| + B h₀) ^ 2 / (2 A₂)` is above 0. Then `S` is lower there than at every point `(0, β)` of `K`. -/
theorem rises_to_the_side (hv : 0 ≤ v₀) (hA₂ : 0 < A₂) (hb : ∀ h ∈ Icc 0 u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧
      A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B) (hin : h₀ ∈ Icc 0 u₁ ∧ β₀ ∈ Icc v₀ v₁)
    (rise : 0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β₀| * h₀ - (|slopeB (squaresAt w p a x b A P) h₀ β₀| + B * h₀) ^ 2 / (2 * A₂)) :
    ∀ β ∈ Icc v₀ v₁, squaresAt w p a x b A P h₀ β₀ < squaresAt w p a x b A P 0 β :=
  rise_by_h hs hA hP ha hv hb hin (.any hA₂) rise

/-- **Theorem 36, part 4, with `h` and `β` changed about**: `K` reaches `β = 0`, and `A₁` is above 0. -/
theorem rises_to_the_foot (hu : 0 ≤ u₀) (hA₁ : 0 < A₁) (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧
      A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B) (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc 0 v₁)
    (rise : 0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB (squaresAt w p a x b A P) h₀ β₀| * β₀ - (|slopeH (squaresAt w p a x b A P) h₀ β₀| + B * β₀) ^ 2 / (2 * A₁)) :
    ∀ h ∈ Icc u₀ u₁, squaresAt w p a x b A P h₀ β₀ < squaresAt w p a x b A P h 0 :=
  rise_by_shape hs hA hP ha hu hb hin (.any hA₁) rise

/-- **Parts 3 and 4 together, as the package uses them.** The rectangles are settled for `f` and cover every Weibull outside `K`, and a member `(h₀, β₀)` of `K` has an `S` of
at most `f`. Over `K` the second derivatives are bounded as above, with `A₁` and `A₂` above 0. Each side of `K` begins above 0, or at 0 and then the member is shown to be below
the limits there by part 4. Then there is a best answer, and one is in `K`. -/
theorem best_by_cells_and_bends (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hh₀ : 0 < h₀) (hβ₀ : 0 < β₀) (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc v₀ v₁)
    (hf : squaresAt w p a x b A P h₀ β₀ ≤ f) (hA₁ : 0 < A₁) (hA₂ : 0 < A₂)
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧
      |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    (side : 0 < u₀ ∨
      0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β₀| * h₀ - (|slopeB (squaresAt w p a x b A P) h₀ β₀| + B * h₀) ^ 2 / (2 * A₂))
    (foot : 0 < v₀ ∨
      0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB (squaresAt w p a x b A P) h₀ β₀| * β₀ - (|slopeH (squaresAt w p a x b A P) h₀ β₀| + B * β₀) ^ 2 / (2 * A₁))
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) ∨ Covered A P flat steep α β) :
    ∃ α β, (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) ∧ IsLeast w p a x b α β := by
  refine best_by_cells_to_limits hs hA hP ha hu hv hh₀ hβ₀ hin hf (fun h hh β hβ h0 => ?_) sides sides' settled settled' cover
  rcases h0 with rfl | rfl
  · obtain rfl : u₀ = 0 := le_antisymm hh.1 hu
    exact (rises_to_the_side hs hA hP ha hv hA₂ hb hin (side.resolve_left (lt_irrefl _)) β hβ).le
  · obtain rfl : v₀ = 0 := le_antisymm hβ.1 hv
    exact (rises_to_the_foot hs hA hP ha hu hA₁ hb hin (foot.resolve_left (lt_irrefl _)) h hh).le

end Bends

/-- **Theorem 36, part 4, with the shape held** at `β > 0`. Over the `h` from 0 to `h₀` the second derivative of `S` is at least `m` (taken as known), and `m h₀ ^ 2 / 2 - |S_h| h₀`
is above 0. Then `S` is lower at `h₀` than that of the power law, the one limit there. -/
theorem rises_from_the_end {β m : ℝ} (hβ : 0 < β) (hh₀ : 0 ≤ h₀) (hb : ∀ h ∈ Icc 0 h₀, m ≤ bendHH (squaresAt w p a x b A P) h β)
    (rise : 0 < 1 / 2 * m * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β| * h₀) : squaresAt w p a x b A P h₀ β < off w p (powerAt a x b β) := by
  rw [← at_zero (A := A) (P := P) hβ]
  have k := taylor_low (w := w) (p := p) (a := a) (x := x) (b := b) (A := A) (P := P) (β := β) (c := h₀) (θ := 0) (m := m) fun t ht => hb t (by rwa [uIcc_of_ge hh₀] at ht)
  have l := mul_le_mul_of_nonneg_right (le_abs_self (slopeH (squaresAt w p a x b A P) h₀ β)) hh₀
  linarith

/-! ## The Gumbel and the GumbelLEV -/

open MeasureWindowGumbel

variable {m : ι → WithBot ℝ} {D : WithBot ℝ} {Q μ₀ σ₀ : ℝ}

/-- **A best Gumbel, by a cover of all but a part `K` that can reach the limits.** The points have the ages `x i` and the windows `(m i, b i]`; `D` is the first start and `Q`
the last age. The rectangles are settled for `f`, and every Gumbel is in one of them or has its `h` between `u₀` and `u₁` and its `1 / σ` between `v₀` and `v₁`; `u₀` and `v₀`
can be 0. One of these Gumbels has a sum of squares of at most `f`, and no more than any point of `K` with a 0 has. (These are its limit laws in `K`, by `sides_are_limits` at
the Weibull's points.) Then there is a best answer, and one is in `K`. -/
theorem gumbel_best_by_cells_to_limits (hs : Ages w p m x b) (hc : AllSettled w p m x b D Q f flat steep) (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hσ₀ : 0 < σ₀)
    (hin : gumbelHeight D Q μ₀ σ₀ ∈ Icc u₀ u₁ ∧ 1 / σ₀ ∈ Icc v₀ v₁) (hf : gumbelSquares w p m x b μ₀ σ₀ ≤ f)
    (limits : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, h = 0 ∨ β = 0 →
      gumbelSquares w p m x b μ₀ σ₀ ≤ squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) h β)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered D Q flat steep μ σ) :
    ∃ μ σ, (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∧ Best (gumbelSquares w p m x b) μ σ := by
  have hA := start_nonneg D
  have hP := start_lt hc.before
  have pσ := one_div_pos.mpr hσ₀
  have same : gumbelSquares w p m x b μ₀ σ₀ =
      squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) (gumbelHeight D Q μ₀ σ₀) (1 / σ₀) := by
    rw [gumbel_squares hσ₀, squares_by_height (weibull_points hs) hA hP (exp_pos μ₀) pσ, height_is hσ₀]
  rw [same] at hf limits
  obtain ⟨α, β, k, h⟩ := best_by_cells_to_limits (weibull_points hs) hA hP (fun i => start_le (hc.first i)) hu hv
    (by rw [← height_is hσ₀]; exact height_pos hA hP (exp_pos μ₀) pσ) pσ hin hf limits hc.sides hc.sides' hc.settled hc.settled' fun α β hα hβ => by
      have k := cover (log α) (1 / β) (one_div_pos.mpr hβ)
      rwa [← covered_is (one_div_pos.mpr hβ), ← height_is (one_div_pos.mpr hβ), exp_log hα, one_div_one_div] at k
  refine ⟨log α, 1 / β, ?_, gumbel_least.mpr ⟨one_div_pos.mpr h.2.1, ?_⟩⟩
  · rwa [← height_is (one_div_pos.mpr h.2.1), exp_log h.1, one_div_one_div]
  · rwa [exp_log h.1, one_div_one_div]

/-- **A best GumbelLEV, by a cover of all but a part `K` that can reach the limits**, as for the Gumbel, at the points turned round: the ages `-x i`, the windows
`[-b i, -m i)` and the plotted chances `1 - p i`. The GumbelLEV `(μ, σ)` is there the Gumbel `(-μ, σ)`. -/
theorem lev_best_by_cells_to_limits (hs : Ages w p m x b)
    (hc : AllSettled w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (m i)) D Q f flat steep) (hu : 0 ≤ u₀) (hv : 0 ≤ v₀)
    (hσ₀ : 0 < σ₀) (hin : gumbelHeight D Q (-μ₀) σ₀ ∈ Icc u₀ u₁ ∧ 1 / σ₀ ∈ Icc v₀ v₁) (hf : levSquares w p m x b μ₀ σ₀ ≤ f)
    (limits : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, h = 0 ∨ β = 0 → levSquares w p m x b μ₀ σ₀ ≤
      squaresAt w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q) h β)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered D Q flat steep μ σ) :
    ∃ μ σ, (gumbelHeight D Q (-μ) σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∧ Best (levSquares w p m x b) μ σ := by
  rw [lev_squares hs hσ₀] at hf limits
  obtain ⟨μ, σ, k, h⟩ := gumbel_best_by_cells_to_limits (turned_points hs) hc hu hv hσ₀ hin hf limits cover
  exact ⟨-μ, σ, by rwa [neg_neg], (lev_least hs).mpr (by rwa [neg_neg])⟩

section Line

variable {β : ℝ} {κ : Type*} {piece : κ → Piece}

/-- **Theorem 36, part 3, with the shape held: a best answer, and one is in `K`.** As `line_best_by_pieces`, with the place of the best answer: its height is in the part left
out of the cover. -/
theorem line_best_in_piece {α₀ u₀ u₁ : ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (hα₀ : 0 < α₀) (hin : height A P α₀ β ∈ Icc u₀ u₁)
    (hu : 0 < u₀ ∨ u₀ = 0 ∧ squares w p a x b α₀ β ≤ off w p (powerAt a x b β)) (hf : squares w p a x b α₀ β ≤ f) (sides : ∀ k, 0 ≤ (piece k).h0)
    (settled : ∀ k, PieceSettled w p a x b A P β f (piece k)) (cover : ∀ h, 0 < h → h ∈ Icc u₀ u₁ ∨ ∃ k, (piece k).Holds h) :
    ∃ α, height A P α β ∈ Icc u₀ u₁ ∧ MeasureWindowOne.IsBest w p a x b β α := by
  obtain ⟨α, h⟩ := line_best_by_pieces hs hβ hA hP hα₀ hin hu hf sides settled cover
  rcases cover _ (height_pos hA hP h.1 hβ) with k | ⟨k, hk⟩
  · exact ⟨α, k, h⟩
  · refine ⟨α₀, hin, hα₀, fun α' h' => hf.trans ?_⟩
    refine le_trans ?_ (h.2 α' h')
    rw [squares_by_height hs hA hP h.1 hβ]
    exact line_piece_bound hs hβ hA hP (sides k) (settled k) (height_pos hA hP h.1 hβ) hk

/-- **Theorem 36, part 3, with the shape held: no best answer.** One of the two limits, the power law or the chance 1 at every age, is below `f`; the members for which `N` holds,
those in the part left out of the cover, are all above it; and the pieces, settled for `f`, hold the others. Then there is no best answer. -/
theorem line_none_by_cover {N : ℝ → Prop} {L : ι → ℝ} (hs : Points w p a x b) (hβ : 0 < β) (hA : 0 ≤ A) (hP : A < P) (hL : L = powerAt a x b β ∨ L = atOnce ι)
    (hf : off w p L < f) (rises : ∀ α, 0 < α → N α → off w p L < squares w p a x b α β) (sides : ∀ k, 0 ≤ (piece k).h0)
    (settled : ∀ k, PieceSettled w p a x b A P β f (piece k)) (cover : ∀ α, 0 < α → N α ∨ ∃ k, (piece k).Holds (height A P α β)) :
    ¬∃ α, MeasureWindowOne.IsBest w p a x b β α :=
  line_none_of_limit hs hβ hL fun α hα => (cover α hα).elim (rises α hα) fun ⟨k, hk⟩ => by
    rw [squares_by_height hs hA hP hα hβ]
    exact hf.trans_le (line_piece_bound hs hβ hA hP (sides k) (settled k) (height_pos hA hP hα hβ) hk)

end Line

end Surpyval.MeasureWindowEdges

#print axioms Surpyval.MeasureWindowEdges.plane_smooth
#print axioms Surpyval.MeasureWindowEdges.sides_are_limits
#print axioms Surpyval.MeasureWindowEdges.best_by_cells_to_limits
#print axioms Surpyval.MeasureWindowEdges.plane_low
#print axioms Surpyval.MeasureWindowEdges.rise_by_h
#print axioms Surpyval.MeasureWindowEdges.rise_by_shape
#print axioms Surpyval.MeasureWindowEdges.rises_to_the_side
#print axioms Surpyval.MeasureWindowEdges.rises_to_the_foot
#print axioms Surpyval.MeasureWindowEdges.best_by_cells_and_bends
#print axioms Surpyval.MeasureWindowEdges.rises_from_the_end
#print axioms Surpyval.MeasureWindowEdges.gumbel_best_by_cells_to_limits
#print axioms Surpyval.MeasureWindowEdges.lev_best_by_cells_to_limits
#print axioms Surpyval.MeasureWindowEdges.line_best_in_piece
#print axioms Surpyval.MeasureWindowEdges.line_none_by_cover
