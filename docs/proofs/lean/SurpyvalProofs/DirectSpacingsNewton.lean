import Mathlib

/-!
# Newton's steps, halved where they overshoot, reach the one highest point

For any function that is three times smooth and whose second slope is below 0 in every direction, on an open convex part of a space with finitely many
directions, if the points that are at least as high as any one of it are a closed and bounded set there. That is what Theorem 5 of
`docs/proofs/direct_moments_and_spacings.rst` rests on: the made-up rows of the spacings are shown to be such a function
in `DirectSpacingsFit.lean`.
-/

open Set Filter Topology

namespace Surpyval.DirectSpacingsNewton

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The first slope, and the second. -/
noncomputable abbrev D1 (f : E → ℝ) : E → E →L[ℝ] ℝ := fderiv ℝ f
noncomputable abbrev D2 (f : E → ℝ) : E → E →L[ℝ] E →L[ℝ] ℝ := fderiv ℝ (fderiv ℝ f)

/-- What the steps need. -/
structure Hill (f : E → ℝ) (O : Set E) : Prop where
  opened : IsOpen O
  convex : Convex ℝ O
  smooth : ContDiffOn ℝ 3 f O
  bends : ∀ x ∈ O, ∀ v ≠ 0, D2 f x v v < 0
  held : ∀ x ∈ O, IsCompact {y | y ∈ O ∧ f x ≤ f y}

/-- The direction `-(∇²f)⁻¹ ∇f`. -/
noncomputable def dir (f : E → ℝ) (x : E) : E := -(D2 f x).inverse (D1 f x)

/-- The step of the length `(1/2)^i` is allowed, and `f` rises enough on it. -/
def Enough (f : E → ℝ) (O : Set E) (x : E) (i : ℕ) : Prop :=
  x + (1 / 2 : ℝ) ^ i • dir f x ∈ O ∧
    f x + (1 / 2 : ℝ) ^ i / 4 * D1 f x (dir f x) ≤ f (x + (1 / 2 : ℝ) ^ i • dir f x)

open Classical in
/-- How often the step is halved: the first number that is enough. -/
noncomputable def halvings (f : E → ℝ) (O : Set E) (x : E) : ℕ :=
  if h : ∃ i, Enough f O x i then Nat.find h else 0

/-- One step. -/
noncomputable def next (f : E → ℝ) (O : Set E) (x : E) : E := x + (1 / 2 : ℝ) ^ halvings f O x • dir f x

variable {f : E → ℝ} {O : Set E}

namespace Hill

lemma diff1 (h : Hill f O) {x : E} (hx : x ∈ O) : HasFDerivAt f (D1 f x) x :=
  ((h.smooth.contDiffAt (h.opened.mem_nhds hx)).differentiableAt (by norm_num)).hasFDerivAt

lemma smooth1 (h : Hill f O) {x : E} (hx : x ∈ O) : ContDiffAt ℝ 2 (D1 f) x :=
  (h.smooth.contDiffAt (h.opened.mem_nhds hx)).fderiv_right (by norm_num)

lemma diff2 (h : Hill f O) {x : E} (hx : x ∈ O) : HasFDerivAt (D1 f) (D2 f x) x :=
  ((h.smooth1 hx).differentiableAt (by norm_num)).hasFDerivAt

lemma smooth2 (h : Hill f O) {x : E} (hx : x ∈ O) : ContDiffAt ℝ 1 (D2 f) x :=
  (h.smooth1 hx).fderiv_right (by norm_num)

/-- Along a line. -/
lemma line1 (h : Hill f O) {x v : E} {t : ℝ} (hx : x + t • v ∈ O) :
    HasDerivAt (fun t : ℝ => f (x + t • v)) (D1 f (x + t • v) v) t := by
  have hl : HasDerivAt (fun t : ℝ => x + t • v) v t := by
    simpa using ((hasDerivAt_id t).smul_const v).const_add x
  exact (h.diff1 hx).comp_hasDerivAt t hl

lemma line2 (h : Hill f O) {x v : E} {t : ℝ} (hx : x + t • v ∈ O) :
    HasDerivAt (fun t : ℝ => D1 f (x + t • v) v) (D2 f (x + t • v) v v) t := by
  have hl : HasDerivAt (fun t : ℝ => x + t • v) v t := by
    simpa using ((hasDerivAt_id t).smul_const v).const_add x
  have := (h.diff2 hx).comp_hasDerivAt t hl
  exact (ContinuousLinearMap.apply ℝ ℝ v).hasFDerivAt.comp_hasDerivAt t this

lemma on_segment (h : Hill f O) {x y : E} (hx : x ∈ O) (hy : y ∈ O) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    x + t • (y - x) ∈ O := h.convex.add_smul_sub_mem hx hy ht

/-- What falls all the way from `0`. -/
lemma below {g g' : ℝ → ℝ} (h0 : g 0 = 0) (hg : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt g (g' t) t)
    (hp : ∀ t ∈ Icc (0 : ℝ) 1, 0 ≤ g' t) : ∀ t ∈ Icc (0 : ℝ) 1, 0 ≤ g t := by
  intro t ht
  have : MonotoneOn g (Icc 0 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun y hy => (hg y hy).continuousAt.continuousWithinAt)
      (fun y hy => (hg y (interior_subset hy)).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [(hg y (interior_subset hy)).deriv]
    exact hp y (interior_subset hy)
  simpa [h0] using this ⟨le_rfl, zero_le_one⟩ ht ht.1

/-- If the second slope along the way is at least `-M`, so much is gained at least. -/
lemma gain (h : Hill f O) {x y : E} (hx : x ∈ O) (hy : y ∈ O) {M : ℝ}
    (hM : ∀ t ∈ Icc (0 : ℝ) 1, -M ≤ D2 f (x + t • (y - x)) (y - x) (y - x)) :
    f x + D1 f x (y - x) - M / 2 ≤ f y := by
  have s1 := below (g := fun t => D1 f (x + t • (y - x)) (y - x) - D1 f x (y - x) + M * t)
    (g' := fun t => D2 f (x + t • (y - x)) (y - x) (y - x) + M) (by simp)
    (fun t ht => (((h.line2 (h.on_segment hx hy ht)).sub_const _).add ((hasDerivAt_id t).const_mul M)).congr_deriv (by simp))
    (fun t ht => by linarith [hM t ht])
  have s2 := below (g := fun t => f (x + t • (y - x)) - f x - D1 f x (y - x) * t + M / 2 * t ^ 2)
    (g' := fun t => D1 f (x + t • (y - x)) (y - x) - D1 f x (y - x) + M * t) (by simp)
    (fun t ht => ((((h.line1 (h.on_segment hx hy ht)).sub_const _).sub ((hasDerivAt_id t).const_mul _)).add
      (((hasDerivAt_id t).pow 2).const_mul (M / 2))).congr_deriv (by simp; ring)) s1 1 ⟨zero_le_one, le_rfl⟩
  simp only [one_smul, add_sub_cancel, mul_one, one_pow] at s2
  linarith

/-- A point where `f` is level is above all others. -/
lemma flat_best (h : Hill f O) {x y : E} (hx : x ∈ O) (hy : y ∈ O) (h0 : D1 f x = 0) (hne : y ≠ x) : f y < f x := by
  set v := y - x with hv
  have hv0 : v ≠ 0 := sub_ne_zero.2 hne
  have e1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => f (x + t • v)) (D1 f (x + t • v) v) t :=
    fun t ht => h.line1 (h.on_segment hx hy ht)
  have e2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => D1 f (x + t • v) v) (D2 f (x + t • v) v v) t :=
    fun t ht => h.line2 (h.on_segment hx hy ht)
  have a1 : StrictAntiOn (fun t : ℝ => D1 f (x + t • v) v) (Icc 0 1) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc 0 1) (fun t ht => (e2 t ht).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [(e2 t (interior_subset ht)).deriv]
    exact h.bends _ (h.on_segment hx hy (interior_subset ht)) v hv0
  have a2 : StrictAntiOn (fun t : ℝ => f (x + t • v)) (Icc 0 1) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc 0 1) (fun t ht => (e1 t ht).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Icc] at ht
    rw [(e1 t ⟨ht.1.le, ht.2.le⟩).deriv]
    have := a1 ⟨le_rfl, zero_le_one⟩ ⟨ht.1.le, ht.2.le⟩ ht.1
    simpa [h0] using this
  have := a2 ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ one_pos
  simpa [hv] using this

variable [FiniteDimensional ℝ E]

/-- The second slope can be undone. -/
lemma undone (h : Hill f O) {x : E} (hx : x ∈ O) : ∃ e : E ≃L[ℝ] (E →L[ℝ] ℝ), (e : E →L[ℝ] E →L[ℝ] ℝ) = D2 f x := by
  have inj : Function.Injective (D2 f x) := by
    rw [injective_iff_map_eq_zero]
    intro v hv
    by_contra hne
    have := h.bends x hx v hne
    rw [hv] at this
    simp at this
  have hd : Module.finrank ℝ E = Module.finrank ℝ (E →L[ℝ] ℝ) := by
    rw [LinearMap.toContinuousLinearMap.symm.finrank_eq]
    exact (Subspace.dual_finrank_eq (K := ℝ) (V := E)).symm
  let e := (LinearEquiv.ofInjectiveOfFinrankEq (D2 f x : E →ₗ[ℝ] E →L[ℝ] ℝ) inj hd).toContinuousLinearEquiv
  exact ⟨e, by ext v w; rfl⟩

lemma dir_spec (h : Hill f O) {x : E} (hx : x ∈ O) : D2 f x (dir f x) = -D1 f x := by
  obtain ⟨e, he⟩ := h.undone hx
  rw [dir, ← he, ContinuousLinearMap.inverse_equiv, map_neg]
  simp

/-- How fast `f` rises at the start of the step. -/
lemma rise_eq (h : Hill f O) {x : E} (hx : x ∈ O) : D1 f x (dir f x) = -D2 f x (dir f x) (dir f x) := by
  rw [h.dir_spec hx]; simp

lemma dir_zero (h : Hill f O) {x : E} (hx : x ∈ O) : dir f x = 0 ↔ D1 f x = 0 := by
  constructor
  · intro h0
    have := h.dir_spec hx
    rw [h0, map_zero] at this
    exact (neg_eq_zero.1 this.symm)
  · intro h0; rw [dir, h0, map_zero, neg_zero]

lemma rise_pos (h : Hill f O) {x : E} (hx : x ∈ O) (h0 : D1 f x ≠ 0) : 0 < D1 f x (dir f x) := by
  rw [h.rise_eq hx, neg_pos]
  exact h.bends x hx _ fun e => h0 ((h.dir_zero hx).1 e)

lemma rise_nonneg (h : Hill f O) {x : E} (hx : x ∈ O) : 0 ≤ D1 f x (dir f x) := by
  by_cases h0 : D1 f x = 0
  · rw [h0]; simp
  · exact (h.rise_pos hx h0).le

lemma cont_dir (h : Hill f O) {x : E} (hx : x ∈ O) : ContinuousAt (dir f) x := by
  obtain ⟨e, he⟩ := h.undone hx
  have hi : ContinuousAt (fun y => (D2 f y).inverse) x := by
    have : ContDiffAt ℝ 1 ContinuousLinearMap.inverse (D2 f x) := by
      rw [← he]; exact contDiffAt_map_inverse e
    exact ContinuousAt.comp (g := ContinuousLinearMap.inverse) this.continuousAt (h.smooth2 hx).continuousAt
  exact (hi.clm_apply (h.smooth1 hx).continuousAt).neg

lemma cont_rise (h : Hill f O) {x : E} (hx : x ∈ O) : ContinuousAt (fun y => D1 f y (dir f y)) x :=
  (h.smooth1 hx).continuousAt.clm_apply (h.cont_dir hx)

/-- Near a point where `f` is not level one number of halvings is enough for all. -/
lemma enough_near (h : Hill f O) {x : E} (hx : x ∈ O) (h0 : D1 f x ≠ 0) :
    ∃ i, ∀ᶠ y in 𝓝 x, Enough f O y i := by
  have hm := h.rise_pos hx h0
  -- at `x` itself, with room to spare
  have hd : HasDerivAt (fun t : ℝ => f (x + t • dir f x)) (D1 f x (dir f x)) 0 := by
    simpa using h.line1 (x := x) (v := dir f x) (t := 0) (by simpa using hx)
  have hp : Tendsto (fun i : ℕ => (1 / 2 : ℝ) ^ i) atTop (𝓝[≠] 0) :=
    tendsto_nhdsWithin_iff.2 ⟨tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num),
      Eventually.of_forall fun i => by simp⟩
  have h1 := (hasDerivAt_iff_tendsto_slope.1 hd).comp hp
  have h2 : ∀ᶠ i : ℕ in atTop, x + (1 / 2 : ℝ) ^ i • dir f x ∈ O := by
    have : Tendsto (fun i : ℕ => x + (1 / 2 : ℝ) ^ i • dir f x) atTop (𝓝 x) := by
      simpa using ((hp.mono_right nhdsWithin_le_nhds).smul_const (dir f x)).const_add x
    exact this.eventually (h.opened.mem_nhds hx)
  obtain ⟨i, hi1, hi2⟩ := ((h1.eventually (lt_mem_nhds (by linarith : D1 f x (dir f x) / 4 < D1 f x (dir f x)))).and h2).exists
  have hpos : (0 : ℝ) < (1 / 2) ^ i := by positivity
  simp only [Function.comp, slope_def_field, zero_smul, add_zero, sub_zero] at hi1
  rw [lt_div_iff₀ hpos] at hi1
  have hlt : f x + (1 / 2 : ℝ) ^ i / 4 * D1 f x (dir f x) < f (x + (1 / 2 : ℝ) ^ i • dir f x) := by linarith
  refine ⟨i, ?_⟩
  have c1 : ContinuousAt (fun y => y + (1 / 2 : ℝ) ^ i • dir f y) x :=
    continuousAt_id.add ((h.cont_dir hx).const_smul _)
  have c2 : ContinuousAt (fun y => f (y + (1 / 2 : ℝ) ^ i • dir f y)) x :=
    ContinuousAt.comp (g := f) (h.diff1 hi2).continuousAt c1
  have c3 : ContinuousAt (fun y => f y + (1 / 2 : ℝ) ^ i / 4 * D1 f y (dir f y)) x :=
    (h.diff1 hx).continuousAt.add (continuousAt_const.mul (h.cont_rise hx))
  filter_upwards [c1.eventually (h.opened.mem_nhds hi2), c3.eventually_lt c2 hlt] with y h3 h4
  exact ⟨h3, h4.le⟩

/-- Some number of halvings is always enough. -/
lemma exists_enough (h : Hill f O) {x : E} (hx : x ∈ O) : ∃ i, Enough f O x i := by
  by_cases h0 : D1 f x = 0
  · refine ⟨0, ?_⟩
    have : dir f x = 0 := (h.dir_zero hx).2 h0
    simp [Enough, this, hx]
  · obtain ⟨i, hi⟩ := h.enough_near hx h0
    exact ⟨i, hi.self_of_nhds⟩

lemma halvings_spec (h : Hill f O) {x : E} (hx : x ∈ O) : Enough f O x (halvings f O x) := by
  classical
  have he := h.exists_enough hx
  rw [halvings, dite_eq_left he]
  exact Nat.find_spec he

lemma halvings_le {x : E} {i : ℕ} (hi : Enough f O x i) : halvings f O x ≤ i := by
  classical
  rw [halvings, dite_eq_left ⟨i, hi⟩]
  exact Nat.find_min' _ hi

lemma next_mem (h : Hill f O) {x : E} (hx : x ∈ O) : next f O x ∈ O := (h.halvings_spec hx).1

lemma next_ge (h : Hill f O) {x : E} (hx : x ∈ O) : f x ≤ f (next f O x) := by
  have := (h.halvings_spec hx).2
  have h2 := h.rise_nonneg hx
  have : f x ≤ f x + (1 / 2 : ℝ) ^ halvings f O x / 4 * D1 f x (dir f x) := le_add_of_nonneg_right (by positivity)
  exact this.trans (h.halvings_spec hx).2

/-- Near a point where `f` is not level a step rises by at least one same number. -/
lemma next_rises (h : Hill f O) {x : E} (hx : x ∈ O) (h0 : D1 f x ≠ 0) :
    ∃ d > 0, ∀ᶠ y in 𝓝 x, f y + d ≤ f (next f O y) := by
  obtain ⟨i, hi⟩ := h.enough_near hx h0
  have hm := h.rise_pos hx h0
  refine ⟨(1 / 2 : ℝ) ^ i / 4 * (D1 f x (dir f x) / 2), by positivity, ?_⟩
  filter_upwards [hi, h.opened.mem_nhds hx, (h.cont_rise hx).eventually (lt_mem_nhds (half_lt_self hm))] with y h1 h2 h3
  refine le_trans ?_ (h.halvings_spec h2).2
  gcongr f y + ?_
  have : (1 / 2 : ℝ) ^ i ≤ (1 / 2) ^ halvings f O y :=
    pow_le_pow_of_le_one (by norm_num) (by norm_num) (halvings_le h1)
  gcongr

/-- There is one highest point, and it is the only level one. -/
lemma one_best (h : Hill f O) (hne : O.Nonempty) :
    ∃ x ∈ O, D1 f x = 0 ∧ ∀ y ∈ O, y ≠ x → f y < f x := by
  obtain ⟨x0, hx0⟩ := hne
  obtain ⟨x, hx, hmax⟩ := (h.held x0 hx0).exists_isMaxOn ⟨x0, hx0, le_rfl⟩
    (fun y hy => (h.diff1 hy.1).continuousAt.continuousWithinAt)
  have hbest : ∀ y ∈ O, f y ≤ f x := fun y hy => by
    rcases le_total (f x0) (f y) with h1 | h1
    · exact hmax ⟨hy, h1⟩
    · exact h1.trans hx.2
  have h0 : D1 f x = 0 := by
    have : IsLocalMax f x := by filter_upwards [h.opened.mem_nhds hx.1] using hbest
    exact this.fderiv_eq_zero
  exact ⟨x, hx.1, h0, fun y hy hyx => h.flat_best hx.1 hy h0 hyx⟩

/-- The steps from any start go to it. -/
lemma steps_go {best start : E} (h : Hill f O) (hb : best ∈ O) (hb' : ∀ y ∈ O, y ≠ best → f y < f best)
    (hs : start ∈ O) : Tendsto (fun k => (next f O)^[k] start) atTop (𝓝 best) := by
  set x : ℕ → E := fun k => (next f O)^[k] start
  have hstep : ∀ k, x (k + 1) = next f O (x k) := fun k => Function.iterate_succ_apply' _ _ _
  have hin : ∀ k, x k ∈ O := fun k => by
    induction k with
    | zero => exact hs
    | succ k ih => rw [hstep]; exact h.next_mem ih
  have hmono : Monotone fun k => f (x k) := monotone_nat_of_le_succ fun k => by
    rw [hstep]; exact h.next_ge (hin k)
  have hin' : ∀ k, x k ∈ {y | y ∈ O ∧ f start ≤ f y} := fun k => ⟨hin k, hmono (Nat.zero_le k)⟩
  have hbdd : BddAbove (range fun k => f (x k)) := ⟨f best, by
    rintro _ ⟨k, rfl⟩
    by_cases e : x k = best
    · exact (congrArg f e).le
    · exact (hb' _ (hin k) e).le⟩
  have hlim := tendsto_atTop_ciSup hmono hbdd
  set l := ⨆ k, f (x k)
  refine (h.held start hs).tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall hin') fun y hy hc => ?_
  -- a place that the steps come back to is level
  have hy0 : D1 f y = 0 := by
    by_contra hne
    obtain ⟨d, hd, hnear⟩ := h.next_rises hy.1 hne
    have h1 : ∀ᶠ k in atTop, l - d < f (x k) := hlim.eventually (lt_mem_nhds (by linarith))
    obtain ⟨k, hk1, hk2⟩ := ((hc.frequently hnear).and_eventually h1).exists
    have h2 : f (x (k + 1)) ≤ l := le_ciSup hbdd (k + 1)
    rw [hstep] at h2
    linarith
  by_contra hne
  have h1 := h.flat_best hy.1 hb hy0 (Ne.symm hne)
  have h2 := hb' y hy.1 hne
  linarith

/-- Near a level point the whole step is taken, and squares the distance. -/
lemma fast_near (h : Hill f O) {best : E} (hb : best ∈ O) (h0 : D1 f best = 0) :
    ∃ C, ∀ᶠ y in 𝓝 best, halvings f O y = 0 ∧ ‖next f O y - best‖ ≤ C * ‖y - best‖ ^ 2 := by
  -- the second slope is below `-c |v|²` at `best`
  obtain ⟨c, hc, hcv⟩ : ∃ c > 0, ∀ v, D2 f best v v ≤ -(c * ‖v‖ ^ 2) := by
    rcases subsingleton_or_nontrivial E with hs | hn
    · exact ⟨1, one_pos, fun v => by rw [Subsingleton.elim v 0]; simp⟩
    obtain ⟨u, hu, hmax⟩ := (isCompact_sphere (0 : E) 1).exists_isMaxOn (NormedSpace.sphere_nonempty.2 zero_le_one)
      (f := fun v => D2 f best v v) (by fun_prop)
    have hu0 : u ≠ 0 := fun e => by simp [e] at hu
    refine ⟨-D2 f best u u, neg_pos.2 (h.bends best hb u hu0), fun v => ?_⟩
    rcases eq_or_ne v 0 with rfl | hv
    · simp
    have hnv := norm_pos_iff.2 hv
    have hm : (‖v‖⁻¹ • v) ∈ Metric.sphere (0 : E) 1 := by
      simp [norm_smul, hnv.ne']
    have := hmax hm
    simp only [mem_ofPred_eq, map_smul, smul_eq_mul] at this
    rw [show (‖v‖⁻¹ • D2 f best v) v = ‖v‖⁻¹ * D2 f best v v from rfl] at this
    have h2 : D2 f best v v = ‖v‖ ^ 2 * (‖v‖⁻¹ * (‖v‖⁻¹ * D2 f best v v)) := by field_simp
    rw [h2]
    calc _ ≤ ‖v‖ ^ 2 * D2 f best u u := by gcongr
      _ = _ := by ring
  -- it changes no faster than the distance
  obtain ⟨K, t, ht, hK⟩ := (h.smooth2 hb).exists_lipschitzOnWith
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.1 (inter_mem ht (h.opened.mem_nhds hb))
  have hO : ∀ y ∈ Metric.ball best r, y ∈ O := fun y hy => (hball hy).2
  have hL : ∀ y ∈ Metric.ball best r, ∀ z ∈ Metric.ball best r, ‖D2 f y - D2 f z‖ ≤ K * ‖y - z‖ := fun y hy z hz => by
    have := hK.dist_le_mul y (hball hy).1 z (hball hz).1
    rwa [dist_eq_norm, dist_eq_norm] at this
  -- a smaller ball, on which it is within `c / 4`
  set r' := min r (c / (8 * (K + 1))) with hr'
  have hr'0 : 0 < r' := lt_min hr (by positivity)
  have near : ∀ y ∈ Metric.ball best r', ∀ z ∈ Metric.ball best r', ‖D2 f y - D2 f z‖ ≤ c / 4 := fun y hy z hz => by
    have h1 := hL y (Metric.ball_subset_ball (min_le_left _ _) hy) z (Metric.ball_subset_ball (min_le_left _ _) hz)
    have h2 : ‖y - z‖ ≤ 2 * (c / (8 * (K + 1))) := by
      have a1 : ‖y - best‖ < c / (8 * (K + 1)) := by
        rw [← dist_eq_norm]; exact lt_of_lt_of_le hy (min_le_right _ _)
      have a2 : ‖z - best‖ < c / (8 * (K + 1)) := by
        rw [← dist_eq_norm]; exact lt_of_lt_of_le hz (min_le_right _ _)
      calc ‖y - z‖ = ‖(y - best) - (z - best)‖ := by congr 1; abel
        _ ≤ ‖y - best‖ + ‖z - best‖ := norm_sub_le _ _
        _ ≤ _ := by linarith
    calc _ ≤ K * ‖y - z‖ := h1
      _ ≤ (K + 1) * (2 * (c / (8 * (K + 1)))) := by gcongr; linarith
      _ = c / 4 := by field_simp; norm_num
  have bend_le : ∀ y ∈ Metric.ball best r', ∀ v, D2 f y v v ≤ -(3 / 4 * c * ‖v‖ ^ 2) := fun y hy v => by
    have h1 := near y hy best (Metric.mem_ball_self hr'0)
    have h2 : |(D2 f y - D2 f best) v v| ≤ c / 4 * ‖v‖ * ‖v‖ := by
      rw [← Real.norm_eq_abs]
      exact ((D2 f y - D2 f best).le_opNorm₂ v v).trans (by gcongr)
    have h3 := (abs_le.1 h2).2
    rw [show (D2 f y - D2 f best) v v = D2 f y v v - D2 f best v v from rfl] at h3
    have := hcv v
    nlinarith
  refine ⟨4 / (3 * c) * K, ?_⟩
  have hdir : ContinuousAt (fun y => y + dir f y) best := continuousAt_id.add (h.cont_dir hb)
  have hdb : dir f best = 0 := (h.dir_zero hb).2 h0
  filter_upwards [Metric.ball_mem_nhds best hr'0,
    hdir.eventually (show Metric.ball best r' ∈ 𝓝 (best + dir f best) by
      rw [hdb, add_zero]; exact Metric.ball_mem_nhds best hr'0)] with y hy hyn
  have hyr := Metric.ball_subset_ball (min_le_left _ _) hy
  have hyO := hO y hyr
  have hynO := hO _ (Metric.ball_subset_ball (min_le_left _ _) hyn)
  set d := dir f y with hd
  -- the whole step
  have hz : halvings f O y = 0 := by
    refine Nat.le_zero.1 (halvings_le ?_)
    refine ⟨by simpa using hynO, ?_⟩
    have hg := h.gain hyO hynO (M := D1 f y d + c / 4 * ‖d‖ ^ 2) fun t ht => by
      have hin : y + t • (y + d - y) ∈ Metric.ball best r' :=
        (convex_ball best r').add_smul_sub_mem hy hyn ht
      have h1 := near _ hin y hy
      rw [add_sub_cancel_left] at h1 hin ⊢
      have h2 : |(D2 f (y + t • d) - D2 f y) d d| ≤ c / 4 * ‖d‖ * ‖d‖ := by
        rw [← Real.norm_eq_abs]
        exact ((D2 f (y + t • d) - D2 f y).le_opNorm₂ d d).trans (by gcongr)
      have h3 := (abs_le.1 h2).1
      rw [show (D2 f (y + t • d) - D2 f y) d d = D2 f (y + t • d) d d - D2 f y d d from rfl] at h3
      rw [h.rise_eq hyO]
      nlinarith
    rw [add_sub_cancel_left] at hg
    have h4 : 3 / 4 * c * ‖d‖ ^ 2 ≤ D1 f y d := by
      rw [h.rise_eq hyO]; linarith [bend_le y hy d]
    simp only [pow_zero, one_smul]
    nlinarith [sq_nonneg ‖d‖]
  refine ⟨hz, ?_⟩
  have hn : next f O y = y + d := by rw [next, hz, pow_zero, one_smul]
  rw [hn]
  -- what is left, times the second slope, is what the first slope is off its line
  set w := y + d - best with hw
  have e1 : D2 f y w = -(D1 f y - D1 f best - D2 f y (y - best)) := by
    rw [h0, hw, show y + d - best = d + (y - best) by abel, map_add, h.dir_spec hyO]
    abel
  have e2 : ‖D1 f y - D1 f best - D2 f y (y - best)‖ ≤ K * ‖y - best‖ * ‖y - best‖ := by
    have hseg : segment ℝ y best ⊆ Metric.ball best r := (convex_ball best r).segment_subset hyr (Metric.mem_ball_self hr)
    have := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le' (f := D1 f) (f' := D2 f) (φ := D2 f y)
      (s := segment ℝ y best) (C := K * ‖y - best‖) (x := best) (y := y)
      (fun z hz => (h.diff2 (hO z (hseg hz))).hasFDerivWithinAt)
      (fun z hz => by
        refine (hL z (hseg hz) y hyr).trans ?_
        gcongr
        rw [norm_sub_rev y best, ← norm_neg (z - y), neg_sub]
        obtain ⟨t, ht, rfl⟩ := (segment_eq_image' ℝ y best ▸ hz : z ∈ (fun θ : ℝ => y + θ • (best - y)) '' Icc 0 1)
        rw [show y - (y + t • (best - y)) = -(t • (best - y)) by abel, norm_neg, norm_smul, Real.norm_of_nonneg ht.1]
        exact mul_le_of_le_one_left (norm_nonneg _) ht.2)
      (convex_segment y best) (right_mem_segment ℝ y best) (left_mem_segment ℝ y best)
    exact this
  have e3 : 3 / 4 * c * ‖w‖ ^ 2 ≤ K * ‖y - best‖ * ‖y - best‖ * ‖w‖ := by
    have h1 := bend_le y hy w
    have h2 : |D2 f y w w| ≤ ‖D2 f y w‖ * ‖w‖ := by
      rw [← Real.norm_eq_abs]; exact (D2 f y w).le_opNorm w
    rw [e1, norm_neg] at h2
    have h3 := (abs_le.1 h2).1
    have h4 : ‖D1 f y - D1 f best - D2 f y (y - best)‖ * ‖w‖ ≤ K * ‖y - best‖ * ‖y - best‖ * ‖w‖ := by gcongr
    rw [e1] at h1
    linarith
  rcases (norm_nonneg w).eq_or_lt with e | e
  · rw [← e]; positivity
  · have h5 : 3 / 4 * c * ‖w‖ ≤ K * ‖y - best‖ * ‖y - best‖ := by
      refine le_of_mul_le_mul_right ?_ e
      calc _ = 3 / 4 * c * ‖w‖ ^ 2 := by ring
        _ ≤ _ := e3
    calc ‖w‖ = 4 / (3 * c) * (3 / 4 * c * ‖w‖) := by field_simp
      _ ≤ 4 / (3 * c) * (K * ‖y - best‖ * ‖y - best‖) := by gcongr
      _ = _ := by ring

end Hill

/-- The steps of Theorem 5 of direct_moments_and_spacings.rst on any such function: there is one highest point, the steps from any start converge to it, and from some
step on the whole step is taken and the distance after it is at most a constant times the square of that before. -/
theorem halved_newton_arrives [FiniteDimensional ℝ E] (h : Hill f O) (hne : O.Nonempty) :
    ∃ best ∈ O, (∀ y ∈ O, y ≠ best → f y < f best) ∧ ∀ start ∈ O,
      Tendsto (fun k => (next f O)^[k] start) atTop (𝓝 best) ∧
      ∃ C, ∀ᶠ k in atTop, halvings f O ((next f O)^[k] start) = 0 ∧
        ‖(next f O)^[k + 1] start - best‖ ≤ C * ‖(next f O)^[k] start - best‖ ^ 2 := by
  obtain ⟨best, hb, h0, hu⟩ := h.one_best hne
  refine ⟨best, hb, hu, fun start hs => ⟨h.steps_go hb hu hs, ?_⟩⟩
  obtain ⟨C, hC⟩ := h.fast_near hb h0
  refine ⟨C, ?_⟩
  filter_upwards [(h.steps_go hb hu hs).eventually hC] with k hk
  rw [Function.iterate_succ_apply']
  exact hk

end Surpyval.DirectSpacingsNewton

#print axioms Surpyval.DirectSpacingsNewton.halved_newton_arrives
