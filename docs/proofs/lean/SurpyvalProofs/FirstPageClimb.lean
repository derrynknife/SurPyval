import SurpyvalProofs.FirstPageLooked

/-!
# A climb gets to the best answer: Theorem 4

The page "Proofs That a Fit Has a Solution", Theorem 4. A climb goes from `x` to `x + s P ∇ℓ(x)`, with a symmetric matrix `P`,
which may change from step to step, whose eigenvalues are all between two numbers `0 < lo ≤ hi`. The step `s` starts at 1 and
is halved until the point is a parameter and `ℓ` has gone up by at least a quarter of `s ∇ℓᵀ P ∇ℓ`.
-/

open Real Set Filter Topology InnerProductSpace Metric

namespace Surpyval.FirstPageClimb

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- A symmetric matrix with all its eigenvalues between `lo` and `hi`. -/
def Between (lo hi : ℝ) (P : E →ₗ[ℝ] E) : Prop :=
  P.IsSymmetric ∧ ∀ μ, Module.End.HasEigenvalue P μ → lo ≤ μ ∧ μ ≤ hi

/-- What the eigenvalues give. -/
lemma Between.bounds {lo hi : ℝ} (hlo : 0 < lo) {P : E →ₗ[ℝ] E} (hP : Between lo hi P) (v : E) :
    lo * ‖v‖ ^ 2 ≤ ⟪v, P v⟫_ℝ ∧ ‖P v‖ ≤ hi * ‖v‖ := by
  obtain ⟨hs, hμ⟩ := hP
  set b := hs.eigenvectorBasis rfl with eb
  set ev := hs.eigenvalues rfl with eev
  have hb : ∀ i, lo ≤ ev i ∧ ev i ≤ hi := fun i => hμ _ (hs.hasEigenvalue_eigenvalues rfl i)
  have hrep : ∀ i, b.repr (P v) i = ev i * b.repr v i := fun i => hs.eigenvectorBasis_apply_self_apply rfl v i
  have n1 : ∀ w : E, ‖w‖ ^ 2 = ∑ i, b.repr w i ^ 2 := fun w => by
    rw [← b.repr.norm_map w, EuclideanSpace.norm_sq_eq]
    exact Finset.sum_congr rfl fun i _ => by rw [norm_eq_abs, sq_abs]
  constructor
  · have e : ⟪v, P v⟫_ℝ = ∑ i, ev i * b.repr v i ^ 2 := by
      rw [← b.repr.inner_map_map v (P v), PiLp.inner_apply]
      exact Finset.sum_congr rfl fun i _ => by rw [hrep]; simp; ring
    rw [e, n1, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hb i).1 (sq_nonneg _)
  · rcases eq_or_ne v 0 with rfl | hv
    · simp
    have hhi : 0 ≤ hi := by
      by_contra! hc
      have : ∑ i, b.repr v i ^ 2 = 0 := Finset.sum_eq_zero fun i _ => absurd ((hb i).1.trans (hb i).2) (by linarith)
      rw [← n1] at this
      exact hv (norm_eq_zero.mp (pow_eq_zero_iff (two_ne_zero) |>.mp this))
    refine abs_le_of_sq_le_sq' ?_ (mul_nonneg hhi (norm_nonneg _)) |>.2
    rw [mul_pow, n1, n1, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [hrep, mul_pow]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (hlo.le.trans (hb i).1) (hb i).2 2) (sq_nonneg _)

/-- The step `s` in the direction `P ∇ℓ(x)` is taken: the point is a parameter, and `ℓ` has gone up by a quarter of
`s ∇ℓᵀ P ∇ℓ` at least. -/
def Taken (U : Set E) (ℓ : E → ℝ) (P : E →ₗ[ℝ] E) (x : E) (s : ℝ) : Prop :=
  x + s • P (gradient ℓ x) ∈ U ∧ ℓ x + s * ⟪gradient ℓ x, P (gradient ℓ x)⟫_ℝ / 4 ≤ ℓ (x + s • P (gradient ℓ x))

/-- A climb: at each step 1 is halved until the step is taken for the first time. -/
def IsClimb (U : Set E) (ℓ : E → ℝ) (lo hi : ℝ) (P : ℕ → E →ₗ[ℝ] E) (x : ℕ → E) : Prop :=
  (∀ k, Between lo hi (P k)) ∧
    ∀ k, ∃ j : ℕ, IsLeast {j | Taken U ℓ (P k) (x k) ((1 / 2) ^ j)} j ∧
      x (k + 1) = x k + (1 / 2 : ℝ) ^ j • P k (gradient ℓ (x k))

section
variable {U : Set E} {ℓ : E → ℝ}

lemma inner_grad (x v : E) : ⟪gradient ℓ x, v⟫_ℝ = fderiv ℝ ℓ x v := by
  rw [gradient, toDual_symm_apply]

/-- One size of step is short enough on all of a closed and bounded set of parameters. -/
lemma short_enough (hU : IsOpen U) (hℓ : ContDiffOn ℝ 2 ℓ U) {K : Set E} (hK : IsCompact K) (hKU : K ⊆ U) {lo hi : ℝ}
    (hlo : 0 < lo) : ∃ s₀ : ℝ, 0 < s₀ ∧ ∀ x ∈ K, ∀ P : E →ₗ[ℝ] E, Between lo hi P → ∀ s, 0 < s → s ≤ s₀ → Taken U ℓ P x s := by
  obtain ⟨δ, hδ, hδU⟩ := hK.exists_cthickening_subset_open hU hKU
  have hK' : IsCompact (cthickening δ K) := hK.cthickening
  have c1 : ContDiffOn ℝ 1 (fderiv ℝ ℓ) U := hℓ.fderiv_of_isOpen hU (by norm_num)
  have c0 : ContinuousOn (fderiv ℝ (fderiv ℝ ℓ)) U := c1.continuousOn_fderiv_of_isOpen hU le_rfl
  obtain ⟨M, hM⟩ := hK'.exists_bound_of_continuousOn (f := fderiv ℝ (fderiv ℝ ℓ)) (c0.mono hδU)
  obtain ⟨G, hG⟩ := hK.exists_bound_of_continuousOn (c1.continuousOn.mono hKU)
  set M' := max M 0 with eM
  set H := max hi 0 with eH
  set G' := max G 0 with eG
  have hM' : 0 ≤ M' := le_max_right _ _
  have hH : 0 ≤ H := le_max_right _ _
  have hG' : 0 ≤ G' := le_max_right _ _
  refine ⟨min (δ / (H * G' + 1)) (3 * lo / (4 * (M' * H ^ 2 + 1))), lt_min (by positivity) (by positivity), ?_⟩
  intro x hx P hP s hs hs0
  set g := gradient ℓ x with eg
  set v := P g with ev
  obtain ⟨b1, b2⟩ := hP.bounds hlo g
  have b2 : ‖v‖ ≤ H * ‖g‖ := b2.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _))
  have gG : ‖g‖ ≤ G' := by
    have : ‖g‖ = ‖fderiv ℝ ℓ x‖ := by rw [eg, gradient]; exact (toDual ℝ E).symm.norm_map _
    rw [this]; exact (hG x hx).trans (le_max_left _ _)
  have hsv : ‖s • v‖ ≤ δ := by
    rw [norm_smul, norm_of_nonneg hs.le]
    have h1 : ‖v‖ ≤ H * G' + 1 := by
      have := mul_le_mul_of_nonneg_left gG hH; linarith
    calc s * ‖v‖ ≤ δ / (H * G' + 1) * (H * G' + 1) :=
          mul_le_mul (hs0.trans (min_le_left _ _)) h1 (norm_nonneg _) (by positivity)
      _ = δ := by field_simp
  -- the ball around `x`
  have ball : closedBall x δ ⊆ cthickening δ K := closedBall_subset_cthickening hx δ
  have hin : ∀ t ∈ Icc (0 : ℝ) 1, x + t • (s • v) ∈ closedBall x δ := fun t ht => by
    rw [mem_closedBall, dist_eq_norm, add_sub_cancel_left, norm_smul, norm_of_nonneg ht.1]
    exact (mul_le_of_le_one_left (norm_nonneg _) ht.2).trans hsv
  have h1U : x + s • v ∈ U := by
    have := hδU (ball (hin 1 (by simp))); rwa [one_smul] at this
  refine ⟨h1U, ?_⟩
  -- the mean value along the step
  have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => ℓ (x + t • (s • v))) (fderiv ℝ ℓ (x + t • (s • v)) (s • v)) t := by
    intro t ht
    have a1 : HasDerivAt (fun t : ℝ => x + t • (s • v)) (s • v) t := by
      simpa using ((hasDerivAt_id t).smul_const (s • v)).const_add x
    have hU' := hδU (ball (hin t ht))
    exact ((hℓ.differentiableOn (by norm_num)).differentiableAt (hU.mem_nhds hU')).hasFDerivAt.comp_hasDerivAt t a1
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => ℓ (x + t • (s • v)))
    (fun t => fderiv ℝ ℓ (x + t • (s • v)) (s • v)) one_pos (fun t ht => (hd t ht).continuousAt.continuousWithinAt)
    (fun t ht => hd t (Ioo_subset_Icc_self ht))
  simp only [one_smul, zero_smul, add_zero, sub_zero, div_one] at e
  have hc' : c ∈ Icc (0 : ℝ) 1 := Ioo_subset_Icc_self hc
  -- how far the slope has turned
  have turn : ‖fderiv ℝ ℓ (x + c • (s • v)) - fderiv ℝ ℓ x‖ ≤ M' * (s * ‖v‖) := by
    have := (convex_closedBall x δ).norm_image_sub_le_of_norm_fderiv_le (𝕜 := ℝ) (f := fderiv ℝ ℓ) (C := M')
      (fun y hy => (c1.differentiableOn one_ne_zero).differentiableAt (hU.mem_nhds (hδU (ball hy))))
      (fun y hy => (hM y (ball hy)).trans (le_max_left _ _)) (mem_closedBall_self hδ.le) (hin c hc')
    refine this.trans (mul_le_mul_of_nonneg_left ?_ hM')
    rw [add_sub_cancel_left, norm_smul, norm_smul, norm_of_nonneg hc'.1, norm_of_nonneg hs.le]
    exact mul_le_of_le_one_left (by positivity) hc'.2
  have low : s * ⟪g, v⟫_ℝ - M' * (s * ‖v‖) * (s * ‖v‖) ≤ ℓ (x + s • v) - ℓ x := by
    rw [← e, eg, inner_grad]
    have k1 := (fderiv ℝ ℓ (x + c • (s • v)) - fderiv ℝ ℓ x).le_opNorm (s • v)
    have k2 := mul_le_mul_of_nonneg_right turn (norm_nonneg (s • v))
    have k3 := (abs_le.mp (k1.trans k2)).1
    rw [show (fderiv ℝ ℓ (x + c • (s • v)) - fderiv ℝ ℓ x) (s • v)
      = fderiv ℝ ℓ (x + c • (s • v)) (s • v) - fderiv ℝ ℓ x (s • v) from rfl, norm_smul, norm_of_nonneg hs.le] at k3
    have k4 : fderiv ℝ ℓ x (s • v) = s * fderiv ℝ ℓ x v := by rw [map_smul, smul_eq_mul]
    linarith
  -- it is short enough
  have short : M' * H ^ 2 * s ≤ 3 / 4 * lo := by
    have k1 : s * (4 * (M' * H ^ 2 + 1)) ≤ 3 * lo := (le_div_iff₀ (by positivity)).mp (hs0.trans (min_le_right _ _))
    nlinarith
  have k1 : ‖v‖ ^ 2 ≤ H ^ 2 * ‖g‖ ^ 2 := by
    rw [← mul_pow]; exact pow_le_pow_left₀ (norm_nonneg _) b2 2
  have k2 : M' * (s * ‖v‖) * (s * ‖v‖) ≤ s * (3 / 4 * ⟪g, v⟫_ℝ) := by
    calc M' * (s * ‖v‖) * (s * ‖v‖) = s * (M' * s * ‖v‖ ^ 2) := by ring
      _ ≤ s * (M' * s * (H ^ 2 * ‖g‖ ^ 2)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left k1 (by positivity)) hs.le
      _ = s * (M' * H ^ 2 * s * ‖g‖ ^ 2) := by ring
      _ ≤ s * (3 / 4 * lo * ‖g‖ ^ 2) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right short (sq_nonneg _)) hs.le
      _ ≤ s * (3 / 4 * ⟪g, v⟫_ℝ) := mul_le_mul_of_nonneg_left (by nlinarith) hs.le
  linarith

/-- The halving stops, at every parameter. -/
theorem climb_halving_stops (hU : IsOpen U) (hℓ : ContDiffOn ℝ 2 ℓ U) {lo hi : ℝ} (hlo : 0 < lo) {x : E} (hx : x ∈ U)
    {P : E →ₗ[ℝ] E} (hP : Between lo hi P) : ∃ j : ℕ, IsLeast {j | Taken U ℓ P x ((1 / 2) ^ j)} j := by
  obtain ⟨s₀, hs₀, h⟩ := short_enough hU hℓ (isCompact_singleton (x := x)) (singleton_subset_iff.mpr hx) hlo (hi := hi)
  obtain ⟨j, hj⟩ := exists_pow_lt_of_lt_one hs₀ (show (1 / 2 : ℝ) < 1 by norm_num)
  have hne : {j : ℕ | Taken U ℓ P x ((1 / 2) ^ j)}.Nonempty := ⟨j, h x rfl P hP _ (by positivity) hj.le⟩
  exact ⟨sInf _, Nat.sInf_mem hne, fun m hm => Nat.sInf_le hm⟩

/-- **Theorem 4** of "Proofs That a Fit Has a Solution", what its proof uses and no more: `ℓ` is smooth on an open set of
parameters, the points at which it is at least its value at the start form a closed and bounded set in there, and only one
parameter `x'` has a slope of zero. Then a climb converges to it. -/
theorem climb_converges (hU : IsOpen U) (hℓ : ContDiffOn ℝ 2 ℓ U) {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E}
    (hx : IsClimb U ℓ lo hi P x) (h0 : x 0 ∈ U) (hK : IsCompact {y ∈ U | ℓ (x 0) ≤ ℓ y}) {x' : E}
    (hone : ∀ y ∈ U, fderiv ℝ ℓ y = 0 → y = x') : Tendsto x atTop (𝓝 x') := by
  obtain ⟨hP, hstep⟩ := hx
  set K := {y ∈ U | ℓ (x 0) ≤ ℓ y} with eK
  have hKU : K ⊆ U := fun y hy => hy.1
  obtain ⟨s₀, hs₀, hshort⟩ := short_enough hU hℓ hK hKU hlo (hi := hi)
  -- each step stays in `K` and gains
  have gain : ∀ k, x k ∈ K → x (k + 1) ∈ K ∧
      ℓ (x k) + min 1 (s₀ / 2) * lo / 4 * ‖gradient ℓ (x k)‖ ^ 2 ≤ ℓ (x (k + 1)) := by
    intro k hk
    obtain ⟨j, ⟨hj, hmin⟩, e⟩ := hstep k
    have hj : Taken U ℓ (P k) (x k) ((1 / 2) ^ j) := hj
    have b := ((hP k).bounds hlo (gradient ℓ (x k))).1
    have sj : min 1 (s₀ / 2) ≤ (1 / 2 : ℝ) ^ j := by
      rcases j with _ | j
      · simp
      · have : s₀ < (1 / 2 : ℝ) ^ j := by
          by_contra! hc
          have := hmin (hshort _ hk _ (hP k) _ (by positivity) hc : Taken U ℓ (P k) (x k) ((1 / 2) ^ j))
          omega
        refine (min_le_right _ _).trans ?_
        rw [pow_succ]; linarith
    have up : ℓ (x k) + min 1 (s₀ / 2) * lo / 4 * ‖gradient ℓ (x k)‖ ^ 2 ≤ ℓ (x (k + 1)) := by
      rw [e]
      refine le_trans ?_ hj.2
      have m : 0 < min 1 (s₀ / 2) := lt_min one_pos (by positivity)
      have k1 := mul_le_mul sj b (by positivity) (by positivity)
      linarith
    refine ⟨⟨by rw [e]; exact hj.1, hk.2.trans (le_trans ?_ up)⟩, up⟩
    have : 0 ≤ min 1 (s₀ / 2) * lo / 4 * ‖gradient ℓ (x k)‖ ^ 2 := by
      have m : 0 < min 1 (s₀ / 2) := lt_min one_pos (by positivity)
      positivity
    linarith
  have inK : ∀ k, x k ∈ K := fun k => by
    induction k with
    | zero => exact ⟨h0, le_rfl⟩
    | succ k ih => exact (gain k ih).1
  -- so the slopes go to 0
  set q := min 1 (s₀ / 2) * lo / 4 with eq
  have hq : 0 < q := by
    have m : 0 < min 1 (s₀ / 2) := lt_min one_pos (by positivity)
    positivity
  have mono : Monotone fun k => ℓ (x k) := monotone_nat_of_le_succ fun k => by
    have := (gain k (inK k)).2
    have := mul_nonneg hq.le (sq_nonneg ‖gradient ℓ (x k)‖)
    linarith
  have bdd : BddAbove (range fun k => ℓ (x k)) := by
    obtain ⟨C, hC⟩ := hK.bddAbove_image (hℓ.continuousOn.mono hKU)
    exact ⟨C, by rintro _ ⟨k, rfl⟩; exact hC ⟨x k, inK k, rfl⟩⟩
  have lim := tendsto_atTop_ciSup mono bdd
  have diff : Tendsto (fun k => ℓ (x (k + 1)) - ℓ (x k)) atTop (𝓝 0) := by
    simpa using ((tendsto_add_atTop_iff_nat 1).mpr lim).sub lim
  have g2 : Tendsto (fun k => ‖gradient ℓ (x k)‖ ^ 2) atTop (𝓝 0) := by
    refine squeeze_zero (fun k => sq_nonneg _) (fun k => ?_) (by simpa using diff.div_const q)
    rw [le_div_iff₀ hq]; have := (gain k (inK k)).2; linarith
  have g1 : Tendsto (fun k => ‖fderiv ℝ ℓ (x k)‖) atTop (𝓝 0) := by
    have e : ∀ k, ‖fderiv ℝ ℓ (x k)‖ = √(‖gradient ℓ (x k)‖ ^ 2) := fun k => by
      rw [sqrt_sq (norm_nonneg _), gradient]; exact ((toDual ℝ E).symm.norm_map _).symm
    have h := (continuous_sqrt.tendsto 0).comp g2
    rw [sqrt_zero] at h
    exact h.congr fun k => (e k).symm
  -- and the climb can gather at `x'` only
  refine hK.tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall inK) fun y hy hc => hone y (hKU hy) ?_
  have cont : ContinuousAt (fun y => ‖fderiv ℝ ℓ y‖) y :=
    ((hℓ.continuousOn_fderiv_of_isOpen hU (by norm_num)).continuousAt (hU.mem_nhds (hKU hy))).norm
  have := hc.tendsto_comp cont.tendsto
  exact norm_eq_zero.mp (eq_of_nhds_neBot (NeBot.mono this (inf_le_inf_left _ g1)))
end

/-! ## For the likelihoods of the page -/

open FirstPageLaw FirstPageRows FirstPageExists FirstPageLooked

section
variable {L : Law}

/-- Where the log of the density has a continuous second slope, as on the page, `ℓ` is smooth. -/
lemma smooth_F (hL : ContDiff ℝ 2 L.h) : ContDiff ℝ 2 L.F := by
  have e : deriv L.F = fun w => exp (L.h w) := funext fun w => (L.dens w).deriv
  have : ContDiff ℝ (2 + 1) L.F := by
    rw [contDiff_succ_iff_deriv]
    exact ⟨fun w => (L.dens w).differentiableAt, by simp, by rw [e]; exact contDiff_exp.comp hL⟩
  exact this.of_le (by norm_num)

lemma smooth_Fe (hL : ContDiff ℝ 2 L.h) (e : EReal) : ContDiff ℝ 2 fun p : ℝ × ℝ => L.Fe (place p.1 p.2 e) := by
  induction e with
  | bot => simpa using contDiff_const
  | top => simpa using contDiff_const
  | coe y =>
    simp only [place_coe, Law.Fe_coe]
    exact (smooth_F hL).comp ((contDiff_snd.mul contDiff_const).sub contDiff_fst)

lemma smooth_ell (hL : ContDiff ℝ 2 L.h) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) :
    ContDiffOn ℝ 2 (ell L rows) half := by
  rw [show ell L rows = fun p => ∑ i : Fin rows.length, rows[i].value L p.1 p.2 from funext (ell_eq L rows)]
  refine ContDiffOn.sum fun i _ => ?_
  have hi : rows[i].Legal := h _ (List.getElem_mem _)
  generalize rows[i] = row at hi
  obtain ⟨seen, n⟩ := row
  obtain ⟨-, hs⟩ := hi
  refine contDiffOn_const.mul ?_
  cases seen with
  | «at» y =>
    exact (contDiff_snd.contDiffOn.log fun p hp => ne_of_gt hp).add
      (hL.comp ((contDiff_snd.mul contDiff_const).sub contDiff_fst)).contDiffOn
  | within l r =>
    exact ((smooth_Fe hL r).sub (smooth_Fe hL l)).contDiffOn.log fun p hp => (chance_place_pos L hs.1 hp).ne'

/-- Parameters of the law that are one-to-one with `(a, b)` and smooth both ways: `V` is their range, `T` gives `(a, b)`. -/
structure Parameters (V : Set E) (T : E → ℝ × ℝ) (T' : ℝ × ℝ → E) : Prop where
  isOpen : IsOpen V
  smooth : ContDiffOn ℝ 2 T V
  smooth' : ContDiffOn ℝ 2 T' half
  maps : MapsTo T V half
  maps' : MapsTo T' half V
  left : ∀ x ∈ V, T' (T x) = x
  right : ∀ p ∈ half, T (T' p) = p

/-- What is left once the level sets are closed and bounded and one point is the highest. -/
private lemma climb_of_level (hL : ContDiff ℝ 2 L.h) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hr : Spread rows)
    {V : Set E} {T : E → ℝ × ℝ} {T' : ℝ × ℝ → E} (hT : Parameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E}
    {x : ℕ → E} (hx : IsClimb V (fun x => ell L rows (T x)) lo hi P x) (h0 : x 0 ∈ V)
    (hK : IsCompact {p ∈ half | ell L rows (T (x 0)) ≤ ell L rows p}) :
    ∃ p ∈ half, (∀ q ∈ half, q ≠ p → ell L rows q < ell L rows p) ∧ Tendsto x atTop (𝓝 (T' p)) := by
  -- the highest point
  obtain ⟨p, ⟨hp, hpc⟩, hmax⟩ := hK.exists_isMaxOn ⟨T (x 0), hT.maps h0, le_rfl⟩
    ((continuousOn_ell L h).mono fun p hp => hp.1)
  have top : ∀ q ∈ half, ell L rows q ≤ ell L rows p := fun q hq => by
    rcases le_total (ell L rows (T (x 0))) (ell L rows q) with hq' | hq'
    · exact hmax ⟨hq, hq'⟩
    · exact hq'.trans hpc
  have loc : IsLocalMax (ell L rows) p := by
    filter_upwards [isOpen_half.mem_nhds hp] with r hr using top r hr
  have best := first_only_peak L h hr hp (Or.inl loc)
  refine ⟨p, hp, best, ?_⟩
  have sm : ContDiffOn ℝ 2 (fun x => ell L rows (T x)) V := (smooth_ell hL h).comp hT.smooth hT.maps
  refine climb_converges hT.isOpen sm hlo hx h0 ?_ fun y hy hz => ?_
  · -- the level set is the image of that in `(a, b)`
    have : {y ∈ V | ell L rows (T (x 0)) ≤ ell L rows (T y)} = T' '' {p ∈ half | ell L rows (T (x 0)) ≤ ell L rows p} := by
      ext y
      constructor
      · rintro ⟨h1, h2⟩; exact ⟨T y, ⟨hT.maps h1, h2⟩, hT.left y h1⟩
      · rintro ⟨q, ⟨h1, h2⟩, rfl⟩; exact ⟨hT.maps' h1, by rw [hT.right q h1]; exact h2⟩
    rw [this]
    exact hK.image_of_continuousOn (hT.smooth'.continuousOn.mono fun p hp => hp.1)
  · -- a slope of zero in the parameters is one in `(a, b)`
    have hTy := hT.maps hy
    have d1 : DifferentiableAt ℝ (fun x => ell L rows (T x)) y :=
      (sm.differentiableOn (by norm_num)).differentiableAt (hT.isOpen.mem_nhds hy)
    have d2 : DifferentiableAt ℝ T' (T y) :=
      (hT.smooth'.differentiableOn (by norm_num)).differentiableAt (isOpen_half.mem_nhds hTy)
    have e : ell L rows =ᶠ[𝓝 (T y)] fun q => ell L rows (T (T' q)) := by
      filter_upwards [isOpen_half.mem_nhds hTy] with q hq using by rw [hT.right q hq]
    have d3 : HasFDerivAt (ell L rows) (0 : ℝ × ℝ →L[ℝ] ℝ) (T y) := by
      have f1 := d1.hasFDerivAt
      rw [hz, ← hT.left y hy] at f1
      have := f1.comp (T y) d2.hasFDerivAt
      rw [ContinuousLinearMap.zero_comp] at this
      exact this.congr_of_eventuallyEq e
    by_contra hne
    have hne' : p ≠ T y := fun h => hne (by rw [h, hT.left y hy])
    exact absurd (first_only_peak L h hr hTy (Or.inr d3) p hp hne') (not_lt.mpr (top _ hTy))

/-- **Theorem 4** of "Proofs That a Fit Has a Solution", where Theorem 2 gives a highest point: a climb converges to it from any
start, in any parameters of the law that are one-to-one with `(a, b)` and smooth both ways. -/
theorem climb_to_best (hL : ContDiff ℝ 2 L.h) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal)
    (hb : ∃ row ∈ rows, row.Bounded) (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t)
    {V : Set E} {T : E → ℝ × ℝ} {T' : ℝ × ℝ → E} (hT : Parameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E}
    {x : ℕ → E} (hx : IsClimb V (fun x => ell L rows (T x)) lo hi P x) (h0 : x 0 ∈ V) :
    ∃ p ∈ half, (∀ q ∈ half, q ≠ p → ell L rows q < ell L rows p) ∧ Tendsto x atTop (𝓝 (T' p)) :=
  climb_of_level hL h (spread_of_bounded h hb) hT hlo hx h0 (first_level_compact h hb hn _)

/-- **Theorem 4**, where Theorem 3 gives a highest point: a climb converges to it from any start that is better than every flat
law, that is, than the same chance of failure at every age. -/
theorem climb_to_best_looked (hL : ContDiff ℝ 2 L.h) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal)
    (hl : ∀ row ∈ rows, Looked row) (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t)
    {V : Set E} {T : E → ℝ × ℝ} {T' : ℝ × ℝ → E} (hT : Parameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E}
    {x : ℕ → E} (hx : IsClimb V (fun x => ell L rows (T x)) lo hi P x) (h0 : x 0 ∈ V)
    (hflat : ∀ a, ell L rows (a, 0) < ell L rows (T (x 0))) :
    ∃ p ∈ half, (∀ q ∈ half, q ≠ p → ell L rows q < ell L rows p) ∧ Tendsto x atTop (𝓝 (T' p)) :=
  climb_of_level hL h (spread_of_looked h hl hn) hT hlo hx h0 (looked_level_compact L h hl hn hflat)
end

/-- `(a, b)` themselves are such parameters. -/
theorem parameters_ab : Parameters (E := EuclideanSpace ℝ (Fin 2)) {x | 0 < x 1} (fun x => (x 0, x 1)) fun p => !₂[p.1, p.2] where
  isOpen := isOpen_lt continuous_const (by fun_prop)
  smooth := by fun_prop
  smooth' := by
    refine ContDiff.contDiffOn ?_
    rw [contDiff_euclidean]
    intro i; fin_cases i
    · exact contDiff_fst
    · exact contDiff_snd
  maps x hx := hx
  maps' p hp := hp
  left x _ := by ext i; fin_cases i <;> rfl
  right p _ := rfl

end Surpyval.FirstPageClimb

#print axioms Surpyval.FirstPageClimb.climb_halving_stops
#print axioms Surpyval.FirstPageClimb.climb_converges
#print axioms Surpyval.FirstPageClimb.climb_to_best
#print axioms Surpyval.FirstPageClimb.climb_to_best_looked
#print axioms Surpyval.FirstPageClimb.parameters_ab
