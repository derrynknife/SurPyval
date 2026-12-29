import SurpyvalProofs.TruncatedEndFailure

/-!
# A climb arrives

**Theorem 11** of `docs/proofs/truncated.rst`, with the climb of the first page (`Proofs That a Fit Has a Solution`, its Theorem 4): from `x` to
`x + s P ∇ℓ(x)`, `P` symmetric with all its eigenvalues between two numbers above 0, any other one at each step, and `s = 1, 1/2, 1/4, ...` the first that
stays among the members and gains a quarter of `s ∇ℓ · P ∇ℓ`.

`truncated_climb_arrives` is for any function with a continuous slope on an open set, a closed and bounded set of the points that are as good as the start, and one point only with a
slope of zero. `truncated_climb_to_best` is Theorem 11 for the seven families.
-/

open Real Set Filter Topology InnerProductSpace

namespace Surpyval.TruncatedClimb

open TruncatedDefinitions TruncatedRates TruncatedEnough TruncatedFour TruncatedLimits TruncatedLimitsWhole TruncatedLimitsReached TruncatedEndFailure

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Symmetric, with all eigenvalues between `lo` and `hi`. -/
def Between (lo hi : ℝ) (P : E →L[ℝ] E) : Prop := (∀ v w, ⟪P v, w⟫_ℝ = ⟪v, P w⟫_ℝ) ∧ ∀ v, lo * ‖v‖ ^ 2 ≤ ⟪P v, v⟫_ℝ ∧ ⟪P v, v⟫_ℝ ≤ hi * ‖v‖ ^ 2

lemma Between.norm_le {lo hi : ℝ} (h0 : 0 < lo) (hh : lo ≤ hi) {P : E →L[ℝ] E} (h : Between lo hi P) (v : E) : ‖P v‖ ≤ hi * ‖v‖ := by
  have hi0 : 0 < hi := h0.trans_le hh
  have h1 := (h.2 (v - (1 / hi) • P v)).1
  have h2 := (h.2 (P v)).2
  have h3 := (h.2 v).2
  have h4 : 0 ≤ ⟪P (v - (1 / hi) • P v), v - (1 / hi) • P v⟫_ℝ := le_trans (by positivity) h1
  have e : ⟪P (P v), v⟫_ℝ = ‖P v‖ ^ 2 := by rw [h.1, real_inner_self_eq_norm_sq]
  simp only [map_sub, map_smul, inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right, RCLike.conj_to_real, real_inner_self_eq_norm_sq, e] at h4
  have h5 : ‖P v‖ ^ 2 ≤ (hi * ‖v‖) ^ 2 := by
    have k : 1 / hi * (1 / hi * ⟪P (P v), P v⟫_ℝ) ≤ 1 / hi * ‖P v‖ ^ 2 := by
      have : 1 / hi * ⟪P (P v), P v⟫_ℝ ≤ ‖P v‖ ^ 2 := by rw [one_div, inv_mul_le_iff₀ hi0]; exact h2
      exact mul_le_mul_of_nonneg_left this (by positivity)
    have k2 : 1 / hi * ‖P v‖ ^ 2 ≤ hi * ‖v‖ ^ 2 := by linarith
    rw [one_div, inv_mul_le_iff₀ hi0] at k2
    calc _ ≤ _ := k2
      _ = _ := by ring
  exact le_of_sq_le_sq h5 (by positivity)

/-- One step of a climb. -/
def Step (S : Set E) (f : E → ℝ) (g : E → E) (lo hi : ℝ) (x y : E) : Prop :=
  ∃ P : E →L[ℝ] E, Between lo hi P ∧ ∃ m : ℕ, y = x + ((1 / 2 : ℝ) ^ m) • P (g x) ∧ (y ∈ S ∧ (1 / 2 : ℝ) ^ m * ⟪P (g x), g x⟫_ℝ / 4 ≤ f y - f x) ∧
    ∀ j < m, ¬ (x + ((1 / 2 : ℝ) ^ j) • P (g x) ∈ S ∧ (1 / 2 : ℝ) ^ j * ⟪P (g x), g x⟫_ℝ / 4 ≤ f (x + ((1 / 2 : ℝ) ^ j) • P (g x)) - f x)

variable {S : Set E} {f : E → ℝ} {g : E → E} {lo hi : ℝ}

/-- Near a point with a slope every short step gains enough. -/
lemma short_enough [CompleteSpace E] (hS : IsOpen S) (hf : ∀ x ∈ S, HasGradientAt f (g x) x) (hg : ContinuousOn g S) (h0 : 0 < lo) (hh : lo ≤ hi) {y : E} (hy : y ∈ S) (hn : g y ≠ 0) :
    ∃ r, 0 < r ∧ ∀ᶠ x in 𝓝 y, ∀ P, Between lo hi P → ∀ s, 0 < s → s ≤ r → x + s • P (g x) ∈ S ∧ s * ⟪P (g x), g x⟫_ℝ / 4 ≤ f (x + s • P (g x)) - f x := by
  have hi0 : 0 < hi := h0.trans_le hh
  have G : 0 < ‖g y‖ := norm_pos_iff.mpr hn
  have cg := hg.continuousAt (hS.mem_nhds hy)
  -- a ball in which the slope changes little
  set e := lo * ‖g y‖ / (8 * hi) with he
  have e0 : 0 < e := by positivity
  have near : ∀ᶠ x in 𝓝 y, x ∈ S ∧ ‖g x - g y‖ < e ∧ ‖g y‖ / 2 < ‖g x‖ ∧ ‖g x‖ < 2 * ‖g y‖ := by
    refine (hS.eventually_mem hy).and ((?_ : ∀ᶠ x in 𝓝 y, ‖g x - g y‖ < e).and ((cg.norm.eventually (lt_mem_nhds (by linarith))).and (cg.norm.eventually (gt_mem_nhds (by linarith)))))
    have := (cg.tendsto.sub_const (g y)).norm
    rw [sub_self, norm_zero] at this
    exact this.eventually (gt_mem_nhds e0)
  obtain ⟨d, d0, hd⟩ := Metric.eventually_nhds_iff_ball.mp near
  refine ⟨d / (4 * hi * ‖g y‖), by positivity, ?_⟩
  filter_upwards [Metric.ball_mem_nhds y (half_pos d0)] with x hx P hP s hs hsr
  have hxd : x ∈ Metric.ball y d := Metric.ball_subset_ball (by linarith) hx
  obtain ⟨-, k1, k2, k3⟩ := hd x hxd
  have nP := hP.norm_le h0 hh (g x)
  -- the whole step is in the ball
  have len : ∀ t ∈ Icc (0 : ℝ) 1, x + t • (s • P (g x)) ∈ Metric.ball y d := fun t ht => by
    rw [Metric.mem_ball, dist_eq_norm] at hx ⊢
    have b1 : ‖t • (s • P (g x))‖ ≤ d / 2 := by
      rw [norm_smul, norm_smul, norm_eq_abs, norm_eq_abs, abs_of_nonneg ht.1, abs_of_pos hs]
      rw [le_div_iff₀ (by positivity)] at hsr
      calc t * (s * ‖P (g x)‖) ≤ 1 * (s * (hi * (2 * ‖g y‖))) := by
            have := ht.2
            gcongr
            exact nP.trans (by gcongr)
        _ ≤ d / 2 := by linarith
    calc ‖x + t • (s • P (g x)) - y‖ = ‖(x - y) + t • (s • P (g x))‖ := by congr 1; abel
      _ ≤ ‖x - y‖ + ‖t • (s • P (g x))‖ := norm_add_le _ _
      _ < d := by linarith
  refine ⟨by simpa using (hd _ (len 1 ⟨zero_le_one, le_rfl⟩)).1, ?_⟩
  -- the mean value along it
  have dv : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => f (x + t • (s • P (g x)))) ⟪g (x + t • (s • P (g x))), s • P (g x)⟫_ℝ t := fun t ht => by
    have h1 : HasDerivAt (fun t : ℝ => x + t • (s • P (g x))) (s • P (g x)) t := by simpa using ((hasDerivAt_id t).smul_const (s • P (g x))).const_add x
    exact ((hf _ (hd _ (len t ht)).1).hasFDerivAt.comp_hasDerivAt t h1).congr_deriv (by simp [inner_smul_right])
  obtain ⟨t, ht, em⟩ := exists_hasDerivAt_eq_slope _ _ zero_lt_one (fun t ht => (dv t ht).continuousAt.continuousWithinAt) fun t ht => dv t ⟨ht.1.le, ht.2.le⟩
  have ht' : t ∈ Icc (0 : ℝ) 1 := ⟨ht.1.le, ht.2.le⟩
  simp only [one_smul, zero_smul, add_zero, sub_zero, div_one] at em
  rw [← em]
  obtain ⟨-, k4, -, -⟩ := hd _ (len t ht')
  set z := x + t • (s • P (g x)) with hz
  have dif : ‖g z - g x‖ ≤ 2 * e := by
    calc ‖g z - g x‖ = ‖(g z - g y) - (g x - g y)‖ := by congr 1; abel
      _ ≤ ‖g z - g y‖ + ‖g x - g y‖ := norm_sub_le _ _
      _ ≤ 2 * e := by linarith
  have low := (hP.2 (g x)).1
  have cs : -(2 * e * (hi * ‖g x‖)) ≤ ⟪g z - g x, P (g x)⟫_ℝ := by
    have := neg_le_of_abs_le (abs_real_inner_le_norm (g z - g x) (P (g x)))
    have := mul_le_mul dif nP (norm_nonneg _) (by positivity)
    linarith
  have eq : ⟪g z, s • P (g x)⟫_ℝ = s * (⟪P (g x), g x⟫_ℝ + ⟪g z - g x, P (g x)⟫_ℝ) := by
    rw [inner_smul_right, inner_sub_left, real_inner_comm (P (g x)) (g x)]; ring
  have small : 2 * e * (hi * ‖g x‖) ≤ lo * ‖g x‖ ^ 2 / 2 := by
    have : 2 * e * (hi * ‖g x‖) = lo * ‖g y‖ / 4 * ‖g x‖ := by rw [he]; field_simp; ring
    rw [this]; nlinarith [mul_pos h0 (norm_pos_iff.mpr (fun h => by rw [h, norm_zero] at k2; linarith : g x ≠ 0))]
  rw [eq]
  have h1 : 0 ≤ lo * ‖g x‖ ^ 2 := by positivity
  have := mul_le_mul_of_nonneg_left (show ⟪P (g x), g x⟫_ℝ / 4 ≤ ⟪P (g x), g x⟫_ℝ + ⟪g z - g x, P (g x)⟫_ℝ by linarith) hs.le
  linarith

/-- Near a point with a slope every step of a climb gains at least some fixed amount. -/
lemma step_gains [CompleteSpace E] (hS : IsOpen S) (hf : ∀ x ∈ S, HasGradientAt f (g x) x) (hg : ContinuousOn g S) (h0 : 0 < lo) (hh : lo ≤ hi) {y : E} (hy : y ∈ S) (hn : g y ≠ 0) :
    ∃ d, 0 < d ∧ ∀ᶠ x in 𝓝 y, ∀ x', Step S f g lo hi x x' → d ≤ f x' - f x := by
  obtain ⟨r, hr, hev⟩ := short_enough hS hf hg h0 hh hy hn
  have G : 0 < ‖g y‖ := norm_pos_iff.mpr hn
  have cg := hg.continuousAt (hS.mem_nhds hy)
  refine ⟨min 1 (r / 2) * (lo * (‖g y‖ / 2) ^ 2) / 4, by positivity, ?_⟩
  filter_upwards [hev, cg.norm.eventually (lt_mem_nhds (show ‖g y‖ / 2 < ‖g y‖ by linarith))] with x hx hgx x' hst
  obtain ⟨P, hP, m, e, ⟨-, gain⟩, first⟩ := hst
  -- the step is not short
  have len : min 1 (r / 2) ≤ (1 / 2 : ℝ) ^ m := by
    rcases Nat.eq_zero_or_pos m with rfl | hm
    · rw [pow_zero]; exact min_le_left _ _
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hm.ne'
      have big : r < (1 / 2 : ℝ) ^ j := by
        by_contra hc
        exact first j (Nat.lt_succ_self j) (hx P hP _ (by positivity) (not_lt.mp hc))
      rw [pow_succ]; exact (min_le_right _ _).trans (by linarith)
  refine le_trans ?_ gain
  have low := (hP.2 (g x)).1
  have : lo * (‖g y‖ / 2) ^ 2 ≤ ⟪P (g x), g x⟫_ℝ := le_trans (by gcongr) low
  gcongr

/-- **A climb arrives**: where the points as good as the start are closed and bounded, and only `s` has a slope of zero. -/
theorem truncated_climb_arrives [CompleteSpace E] (hS : IsOpen S) (hf : ∀ x ∈ S, HasGradientAt f (g x) x) (hg : ContinuousOn g S) (h0 : 0 < lo) (hh : lo ≤ hi) {x : ℕ → E} (hx : x 0 ∈ S)
    (hstep : ∀ k, Step S f g lo hi (x k) (x (k + 1))) (hK : IsCompact {y | y ∈ S ∧ f (x 0) ≤ f y}) {s : E} (hs : ∀ y ∈ S, g y = 0 → y = s) :
    Tendsto x atTop (𝓝 s) := by
  -- it goes up, and stays among those points
  have up : ∀ k, f (x k) ≤ f (x (k + 1)) := fun k => by
    obtain ⟨P, hP, m, -, ⟨-, gain⟩, -⟩ := hstep k
    have h1 := (hP.2 (g (x k))).1
    have h2 : 0 ≤ (1 / 2 : ℝ) ^ m * ⟪P (g (x k)), g (x k)⟫_ℝ / 4 := by
      have : 0 ≤ ⟪P (g (x k)), g (x k)⟫_ℝ := le_trans (by positivity) h1
      positivity
    linarith
  have mono : Monotone fun k => f (x k) := monotone_nat_of_le_succ up
  have inS : ∀ k, x k ∈ S := fun k => by
    cases k with
    | zero => exact hx
    | succ k => obtain ⟨P, -, m, -, ⟨h, -⟩, -⟩ := hstep k; exact h
  have inK : ∀ k, x k ∈ {y | y ∈ S ∧ f (x 0) ≤ f y} := fun k => ⟨inS k, mono (Nat.zero_le k)⟩
  have fc : ContinuousOn f {y | y ∈ S ∧ f (x 0) ≤ f y} := fun y hy => (hf y hy.1).hasFDerivAt.continuousAt.continuousWithinAt
  obtain ⟨M, hM⟩ := hK.bddAbove_image fc
  have lim : ∃ c, Tendsto (fun k => f (x k)) atTop (𝓝 c) := ⟨_, tendsto_atTop_ciSup mono ⟨M, by rintro _ ⟨k, rfl⟩; exact hM ⟨x k, inK k, rfl⟩⟩⟩
  obtain ⟨c, hc⟩ := lim
  -- the only point at which it can gather
  refine hK.tendsto_nhds_of_unique_mapClusterPt (.of_forall inK) fun y hy hcl => ?_
  by_contra hne
  obtain ⟨d, d0, hev⟩ := step_gains hS hf hg h0 hh hy.1 fun h => hne (hs y hy.1 h)
  have diff : Tendsto (fun k => f (x (k + 1)) - f (x k)) atTop (𝓝 0) := by simpa using (hc.comp (tendsto_add_atTop_nat 1)).sub hc
  obtain ⟨k, h1, h2⟩ := ((mapClusterPt_iff_frequently.mp hcl _ hev).and_eventually (diff.eventually (gt_mem_nhds d0))).exists
  exact absurd (h1 _ (hstep k)) (not_le.mpr h2)

/-! ## The seven families -/

/-- The density has a continuous slope. -/
def Smooth (L : Law) : Prop := ∃ ψ : ℝ → ℝ, Continuous ψ ∧ ∀ z, HasDerivAt L.f (L.f z * ψ z) z

lemma _root_.Surpyval.TruncatedDefinitions.Family.smooth : ∀ F : Family, Smooth F.law
  | .normal => ⟨_, continuous_neg, normal_shape.slope⟩
  | .logistic => ⟨_, by fun_prop (disch := intro x; positivity), logistic_shape.slope⟩
  | .smallest => ⟨_, by fun_prop, smallest_shape.slope⟩
  | .largest => ⟨fun z => exp (-z) - 1, by fun_prop, fun z => by
      have h : HasDerivAt largest.f _ z := (((hasDerivAt_neg z).exp).mul (((hasDerivAt_neg z).exp).neg.exp))
      refine h.congr_deriv ?_
      change _ = exp (-z) * exp (-exp (-z)) * (exp (-z) - 1)
      simp only [Pi.neg_apply]; ring⟩

lemma Smooth.contDiff {L : Law} (h : Smooth L) : ContDiff ℝ 1 L.f ∧ ContDiff ℝ 1 L.F := by
  obtain ⟨ψ, hc, hd⟩ := h
  constructor
  · refine contDiff_one_iff_deriv.mpr ⟨fun z => (hd z).differentiableAt, ?_⟩
    rw [funext fun z => (hd z).deriv]; exact L.cont.mul hc
  · refine contDiff_one_iff_deriv.mpr ⟨fun z => (L.deriv z).differentiableAt, ?_⟩
    rw [funext fun z => (L.deriv z).deriv]; exact L.cont

/-- The steepness and the place as one point. -/
abbrev Plane := EuclideanSpace ℝ (Fin 2)

/-- The members. -/
def Members : Set Plane := {x | 0 < x 0}

lemma isOpen_members : IsOpen Members := isOpen_lt continuous_const (EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 2)).continuous

variable {ι : Type*} [Fintype ι] {D : ι → LineRow} {L : Law}

/-- The log-likelihood at a member. -/
noncomputable def likAt (L : Law) (D : ι → LineRow) (x : Plane) : ℝ := L.lik D (x 0) (x 1)

lemma contDiff_likAt (hL : Smooth L) (hD : ∀ i, (D i).Legal) : ContDiffOn ℝ 1 (likAt L D) Members := by
  obtain ⟨cf, cF⟩ := hL.contDiff
  have p0 : ContDiff ℝ 1 fun x : Plane => x 0 := (EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 2)).contDiff
  have p1 : ContDiff ℝ 1 fun x : Plane => x 1 := (EuclideanSpace.proj (𝕜 := ℝ) (1 : Fin 2)).contDiff
  have cu : ∀ e : EReal, ContDiff ℝ 1 fun x : Plane => L.upTo (x 0) (x 1) e := fun e => by
    induction e with
    | bot => exact contDiff_const
    | top => exact contDiff_const
    | coe y => exact cF.comp ((p0.mul contDiff_const).add p1)
  refine ContDiffOn.sum fun i _ => ?_
  obtain ⟨-, -, -, o4⟩ := legal_order (hD i)
  refine contDiffOn_const.mul (ContDiffOn.sub ?_ ?_)
  · cases e : (D i).seen with
    | «at» y => exact (p0.mul (cf.comp ((p0.mul contDiff_const).add p1))).contDiffOn.log fun x hx => (L.dens_pos hx _ _).ne'
    | within p q => exact ((cu q).sub (cu p)).contDiffOn.log fun x hx => (L.chance_pos hx _ (o4 p q e)).ne'
  · exact ((cu _).sub (cu _)).contDiffOn.log fun x hx => (L.chance_pos hx _ (hD i).fair.window).ne'

/-- A climb of the first page: from each member a step in the direction `P ∇ℓ`, `P` symmetric with its eigenvalues between `lo` and `hi`, halved until a quarter of what the
slope promises is gained. -/
def Climbs (L : Law) (D : ι → LineRow) (lo hi : ℝ) (x : ℕ → Plane) : Prop := x 0 ∈ Members ∧ ∀ k, Step Members (likAt L D) (gradient (likAt L D)) lo hi (x k) (x (k + 1))

theorem climb_to_best_of_law (hL : Smooth L) (hU : Usual L) (hO : SteepFalls L D) (hD : Data D) (hN : NoTime D)
    (h1 : ∀ x ∈ Members, ∀ y ∈ Members, gradient (likAt L D) x = 0 → gradient (likAt L D) y = 0 → x = y) {s : Plane} (hs : L.IsBest D (s 0) (s 1))
    {lo hi : ℝ} (h0 : 0 < lo) (hh : lo ≤ hi) {x : ℕ → Plane} (hx : Climbs L D lo hi x) (hB : limitTop D < (likAt L D (x 0) : EReal)) : Tendsto x atTop (𝓝 s) := by
  have hc := contDiff_likAt hL hD.legal
  have grad : ∀ y ∈ Members, HasGradientAt (likAt L D) (gradient (likAt L D) y) y := fun y hy =>
    ((hc.differentiableOn one_ne_zero).differentiableAt (isOpen_members.mem_nhds hy)).hasGradientAt
  have cg : ContinuousOn (gradient (likAt L D)) Members :=
    (InnerProductSpace.toDual ℝ Plane).symm.continuous.comp_continuousOn (hc.continuousOn_fderiv_of_isOpen isOpen_members le_rfl)
  have s0 : s ∈ Members := hs.1
  -- the slope at the highest point is zero
  have gs : gradient (likAt L D) s = 0 := by
    have hm : IsLocalMax (likAt L D) s := (isOpen_members.eventually_mem s0).mono fun y hy => hs.2 _ _ hy
    unfold gradient; rw [hm.fderiv_eq_zero, map_zero]
  obtain ⟨a0, A, R, ha0, hbox⟩ := below_limits hU hO hD hN hB
  -- the members as good as the start
  have hK : IsCompact {y | y ∈ Members ∧ likAt L D (x 0) ≤ likAt L D y} := by
    let e : Plane ≃L[ℝ] (Fin 2 → ℝ) := EuclideanSpace.equiv (Fin 2) ℝ
    have big : IsCompact (e ⁻¹' (Icc ![a0, -R] ![A, R])) := e.toHomeomorph.isCompact_preimage.mpr isCompact_Icc
    have sub : e ⁻¹' (Icc ![a0, -R] ![A, R]) ⊆ Members := fun y hy => ha0.trans_le (hy.1 0)
    have eq : {y | y ∈ Members ∧ likAt L D (x 0) ≤ likAt L D y} = e ⁻¹' (Icc ![a0, -R] ![A, R]) ∩ likAt L D ⁻¹' Ici (likAt L D (x 0)) := by
      ext y
      constructor
      · rintro ⟨h, h'⟩
        obtain ⟨b1, b2, b3⟩ := hbox _ _ h h'
        obtain ⟨b4, b5⟩ := abs_le.mp b3
        refine ⟨⟨fun j => ?_, fun j => ?_⟩, h'⟩ <;> fin_cases j
        exacts [b1, b4, b2, b5]
      · rintro ⟨h, h'⟩; exact ⟨sub h, h'⟩
    rw [eq]
    exact (hc.continuousOn.mono sub).preimage_isClosed_of_isClosed big.isClosed isClosed_Ici |> big.of_isClosed_subset <| inter_subset_left
  exact truncated_climb_arrives isOpen_members grad cg h0 hh hx.1 hx.2 hK fun y hy h => h1 y hy s s0 h gs

/-- **Theorem 11** of truncated.rst. Let the data have no more than one point with a slope of zero (`h1`, what is proven of each kind of data in the theorems before), and a highest point `s`. Then a climb reaches it from any start
whose log-likelihood is above the highest limit. -/
theorem truncated_climb_to_best (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D)
    (h1 : ∀ x ∈ Members, ∀ y ∈ Members, gradient (likAt F.law D) x = 0 → gradient (likAt F.law D) y = 0 → x = y) {s : Plane} (hs : F.law.IsBest D (s 0) (s 1))
    {lo hi : ℝ} (h0 : 0 < lo) (hh : lo ≤ hi) {x : ℕ → Plane} (hx : Climbs F.law D lo hi x) (hB : limitTop D < (likAt F.law D (x 0) : EReal)) : Tendsto x atTop (𝓝 s) :=
  climb_to_best_of_law F.smooth F.usual (hF.ends.steepFalls F.tame hD) hD hN h1 hs h0 hh hx hB

/-- **Theorem 11**, its last words: from any start at all if every limit is ruled out. -/
theorem climb_from_anywhere (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D)
    (h1 : ∀ x ∈ Members, ∀ y ∈ Members, gradient (likAt F.law D) x = 0 → gradient (likAt F.law D) y = 0 → x = y) {s : Plane} (hs : F.law.IsBest D (s 0) (s 1))
    {lo hi : ℝ} (h0 : 0 < lo) (hh : lo ≤ hi) {x : ℕ → Plane} (hx : Climbs F.law D lo hi x) (hB : limitTop D = ⊥) : Tendsto x atTop (𝓝 s) :=
  truncated_climb_to_best F hF hD hN h1 hs h0 hh hx (hB ▸ EReal.bot_lt_coe _)

end Surpyval.TruncatedClimb

#print axioms Surpyval.TruncatedClimb.truncated_climb_to_best
#print axioms Surpyval.TruncatedClimb.climb_from_anywhere
