import SurpyvalProofs.RegressionsLooked

/-!
# A climb gets to the best answer

Theorem 4 of `docs/proofs/regressions.rst` (and of the page "Proofs That a Fit Has a Solution"). A *climb* goes from `θ` to `θ + s P g(θ)`, `g` the slope; `P` may change from step to step, with all its eigenvalues between two fixed numbers above 0;
and `s` starts at 1 and is halved until the place is one of the parameters and `f` has gone up by at least a quarter of `s g'Pg`.

`regression_climb_converges` is for any function with a continuous slope on an open set: if the places as good as the start are a closed and bounded set in which one place has the slope 0, the climb goes to that place. `climb_other_parameters` is for the same function in other parameters.
`line_climb`, `looked_climb` and `held_climb` are the page's.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsClimb

variable {m : ℕ}

/-! ## Any function -/

/-- The linear map `v ↦ g'v`. -/
noncomputable def dotMap (g : Fin m → ℝ) : (Fin m → ℝ) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap { toFun := fun v => g ⬝ᵥ v, map_add' := fun v w => dotProduct_add _ _ _, map_smul' := fun t v => by simp }

@[simp] lemma dotMap_apply (g v : Fin m → ℝ) : dotMap g v = g ⬝ᵥ v := rfl

lemma self_nonneg' (v : Fin m → ℝ) : 0 ≤ v ⬝ᵥ v := Finset.sum_nonneg fun _ _ => mul_self_nonneg _

lemma self_pos' {v : Fin m → ℝ} (h : v ≠ 0) : 0 < v ⬝ᵥ v := by
  obtain ⟨i, hi⟩ := Function.ne_iff.1 h
  exact Finset.sum_pos' (fun _ _ => mul_self_nonneg _) ⟨i, Finset.mem_univ i, mul_self_pos.2 hi⟩

/-- A matrix that is symmetric and has all its eigenvalues between `lo` and `hi`. -/
def Between (lo hi : ℝ) (P : Matrix (Fin m) (Fin m) ℝ) : Prop := P.IsSymm ∧ ∀ v : Fin m → ℝ, lo * (v ⬝ᵥ v) ≤ v ⬝ᵥ (P *ᵥ v) ∧ v ⬝ᵥ (P *ᵥ v) ≤ hi * (v ⬝ᵥ v)

/-- The step `s` is taken: the new place is in `U` and `f` has risen by at least a quarter of `s g'Pg`. -/
def Taken (f : (Fin m → ℝ) → ℝ) (g : (Fin m → ℝ) → Fin m → ℝ) (U : Set (Fin m → ℝ)) (P : Matrix (Fin m) (Fin m) ℝ) (x : Fin m → ℝ) (s : ℝ) : Prop :=
  x + s • (P *ᵥ g x) ∈ U ∧ f x + s * (g x ⬝ᵥ (P *ᵥ g x)) / 4 ≤ f (x + s • (P *ᵥ g x))

/-- A climb from `x 0`: each step has a matrix `P k`, and the length `1 / 2 ^ i` for the first `i` at which it is taken. -/
def IsClimb (f : (Fin m → ℝ) → ℝ) (g : (Fin m → ℝ) → Fin m → ℝ) (U : Set (Fin m → ℝ)) (lo hi : ℝ) (x : ℕ → Fin m → ℝ) : Prop :=
  ∀ k, ∃ P, Between lo hi P ∧ ∃ i : ℕ, Taken f g U P (x k) ((1 / 2) ^ i) ∧ (∀ j < i, ¬ Taken f g U P (x k) ((1 / 2) ^ j)) ∧ x (k + 1) = x k + ((1 / 2 : ℝ) ^ i) • (P *ᵥ g (x k))

lemma entry_bound {lo hi : ℝ} (hlo : 0 < lo) {P : Matrix (Fin m) (Fin m) ℝ} (hP : Between lo hi P) (i j : Fin m) : P i j ∈ Icc (-(2 * hi)) (2 * hi) := by
  obtain ⟨sym, hP⟩ := hP
  have diag : ∀ i, 0 ≤ P i i ∧ P i i ≤ hi := fun i => by
    have := hP (Pi.single i 1)
    simp only [single_dotProduct, mulVec_single_one, Pi.single_eq_same, one_mul, mul_one, col_apply] at this
    exact ⟨hlo.le.trans this.1, this.2⟩
  by_cases hij : i = j
  · subst hij; exact ⟨by linarith [(diag i).1, (diag i).2], by linarith [(diag i).1, (diag i).2]⟩
  have h := hP (Pi.single i 1 + Pi.single j 1)
  have s : P j i = P i j := congrFun (congrFun sym i) j
  simp only [mulVec_add, add_dotProduct, dotProduct_add, single_dotProduct, mulVec_single_one, Pi.single_eq_same, Pi.single_eq_of_ne hij, Pi.single_eq_of_ne (Ne.symm hij), one_mul, mul_one, col_apply, add_zero, zero_add] at h
  rw [s] at h
  have a := diag i; have b := diag j
  exact ⟨by linarith [h.1], by linarith [h.2]⟩

lemma between_compact (lo : ℝ) {hi : ℝ} (hlo : 0 < lo) : IsCompact {P : Matrix (Fin m) (Fin m) ℝ | Between lo hi P} := by
  classical
  have box : IsCompact (Set.pi univ fun _ : Fin m => Set.pi univ fun _ : Fin m => Icc (-(2 * hi)) (2 * hi)) := isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc
  have cl : IsClosed {P : Matrix (Fin m) (Fin m) ℝ | Between lo hi P} := by
    have c2 : ∀ v : Fin m → ℝ, Continuous fun P : Matrix (Fin m) (Fin m) ℝ => v ⬝ᵥ (P *ᵥ v) := fun v => by fun_prop
    have e : {P : Matrix (Fin m) (Fin m) ℝ | Between lo hi P} = {P | Pᵀ = P} ∩ ⋂ v : Fin m → ℝ, ({P | lo * (v ⬝ᵥ v) ≤ v ⬝ᵥ (P *ᵥ v)} ∩ {P | v ⬝ᵥ (P *ᵥ v) ≤ hi * (v ⬝ᵥ v)}) := by
      ext P; simp [Between, Matrix.IsSymm]
    rw [e]
    exact (isClosed_eq (by fun_prop) continuous_id).inter (isClosed_iInter fun v => (isClosed_le continuous_const (c2 v)).inter (isClosed_le (c2 v) continuous_const))
  refine box.of_isClosed_subset cl fun P hP => ?_
  intro i _ j _
  exact entry_bound hlo hP i j

variable {f : (Fin m → ℝ) → ℝ} {g : (Fin m → ℝ) → Fin m → ℝ} {U : Set (Fin m → ℝ)}

/-- Along a short way the rise is the slope at some place of it. -/
lemma rise_at (hf : ∀ x ∈ U, HasFDerivAt f (dotMap (g x)) x) {x v : Fin m → ℝ} {s : ℝ} (hs : 0 < s) (hin : ∀ t ∈ Icc 0 s, x + t • v ∈ U) : ∃ c ∈ Ioo 0 s, f (x + s • v) - f x = s * (g (x + c • v) ⬝ᵥ v) := by
  have d : ∀ t ∈ Icc 0 s, HasDerivAt (fun t : ℝ => f (x + t • v)) (g (x + t • v) ⬝ᵥ v) t := fun t ht => by
    have h1 : HasDerivAt (fun t : ℝ => x + t • v) v t := by simpa using ((hasDerivAt_id t).smul_const v).const_add x
    exact (hf _ (hin t ht)).comp_hasDerivAt t h1
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => f (x + t • v)) (fun t => g (x + t • v) ⬝ᵥ v) hs (fun t ht => (d t ht).continuousAt.continuousWithinAt) fun t ht => d t (Ioo_subset_Icc_self ht)
  refine ⟨c, hc, ?_⟩
  rw [e]; simp only [zero_smul, add_zero, sub_zero]; field_simp

/-- **The halving stops**: some `1 / 2 ^ i` is taken. -/
theorem regression_halving_stops (hU : IsOpen U) (hf : ∀ x ∈ U, HasFDerivAt f (dotMap (g x)) x) {lo hi : ℝ} (hlo : 0 < lo) {P : Matrix (Fin m) (Fin m) ℝ} (hP : Between lo hi P) {x : Fin m → ℝ} (hx : x ∈ U) : ∃ i : ℕ, Taken f g U P x ((1 / 2) ^ i) := by
  by_cases h0 : g x = 0
  · exact ⟨0, by simp [Taken, h0, hx]⟩
  set v := P *ᵥ g x with hv
  have q : 0 < g x ⬝ᵥ v := (mul_pos hlo (self_pos' h0)).trans_le (hP.2 _).1
  have h1 : HasDerivAt (fun t : ℝ => x + t • v) v 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add x
  have h2 : HasDerivAt (fun t : ℝ => f (x + t • v)) (g x ⬝ᵥ v) 0 := by
    have hx' : HasFDerivAt f (dotMap (g x)) (x + (0 : ℝ) • v) := by simpa using hf x hx
    exact hx'.comp_hasDerivAt (0 : ℝ) h1
  have h3 : Tendsto (fun t : ℝ => t⁻¹ * (f (x + t • v) - f x)) (𝓝[>] 0) (𝓝 (g x ⬝ᵥ v)) := by simpa using h2.tendsto_slope_zero_right
  have pow : Tendsto (fun i : ℕ => (1 / 2 : ℝ) ^ i) atTop (𝓝[>] 0) :=
    tendsto_nhdsWithin_iff.2 ⟨tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num), Eventually.of_forall fun i => by simp only [mem_Ioi]; positivity⟩
  have near : ∀ᶠ t : ℝ in 𝓝[>] 0, x + t • v ∈ U := by
    have : Tendsto (fun t : ℝ => x + t • v) (𝓝 0) (𝓝 x) := by simpa using h1.continuousAt.tendsto
    exact (this.mono_left nhdsWithin_le_nhds).eventually (hU.mem_nhds hx)
  obtain ⟨i, ⟨a, b⟩, c⟩ := (pow.eventually (((h3.eventually (lt_mem_nhds (show g x ⬝ᵥ v / 4 < g x ⬝ᵥ v by linarith))).and near).and self_mem_nhdsWithin)).exists
  refine ⟨i, b, ?_⟩
  have c' : 0 < (1 / 2 : ℝ) ^ i := c
  rw [inv_mul_eq_div, lt_div_iff₀ c'] at a
  change f x + (1 / 2 : ℝ) ^ i * (g x ⬝ᵥ v) / 4 ≤ f (x + (1 / 2 : ℝ) ^ i • v)
  linarith

/-- Where the steps `s k` go to 0, or their gains do, and twice each short step was not taken, the climb gathers only at places with the slope 0. -/
lemma gathers_flat (hU : IsOpen U) (hf : ∀ x ∈ U, HasFDerivAt f (dotMap (g x)) x) (hg : ContinuousOn g U) {lo hi : ℝ} (hlo : 0 < lo) {X : ℕ → Fin m → ℝ} {P : ℕ → Matrix (Fin m) (Fin m) ℝ} {s : ℕ → ℝ} {y : Fin m → ℝ} {PP : Matrix (Fin m) (Fin m) ℝ}
    (hy : y ∈ U) (hPP : Between lo hi PP) (spos : ∀ k, 0 < s k) (xl : Tendsto X atTop (𝓝 y)) (Pl : Tendsto P atTop (𝓝 PP)) (small : Tendsto (fun k => s k * (g (X k) ⬝ᵥ (P k *ᵥ g (X k)))) atTop (𝓝 0))
    (hno : ∀ k, s k < 1 → ¬ Taken f g U (P k) (X k) (2 * s k)) : g y = 0 := by
  have gy : ContinuousAt g y := hg.continuousAt (hU.mem_nhds hy)
  have gl : Tendsto (fun k => g (X k)) atTop (𝓝 (g y)) := gy.tendsto.comp xl
  have cm : Continuous fun z : Matrix (Fin m) (Fin m) ℝ × (Fin m → ℝ) => z.1 *ᵥ z.2 := by fun_prop
  have cd : Continuous fun z : (Fin m → ℝ) × (Fin m → ℝ) => z.1 ⬝ᵥ z.2 := by unfold dotProduct; fun_prop
  obtain ⟨v, hv⟩ : ∃ v : ℕ → Fin m → ℝ, v = fun k => P k *ᵥ g (X k) := ⟨_, rfl⟩
  have vk : ∀ k, P k *ᵥ g (X k) = v k := fun k => by rw [hv]
  obtain ⟨w, hw⟩ : ∃ w : Fin m → ℝ, w = PP *ᵥ g y := ⟨_, rfl⟩
  have vl : Tendsto v atTop (𝓝 w) := by rw [hv, hw]; exact (cm.tendsto (PP, g y)).comp (Pl.prodMk_nhds gl)
  have ql : Tendsto (fun k => g (X k) ⬝ᵥ v k) atTop (𝓝 (g y ⬝ᵥ w)) := (cd.tendsto (g y, w)).comp (gl.prodMk_nhds vl)
  simp only [vk] at small
  by_contra hne
  have Qpos : 0 < g y ⬝ᵥ w := hw ▸ (mul_pos hlo (self_pos' hne)).trans_le (hPP.2 _).1
  -- the steps go to 0
  have sl : Tendsto s atTop (𝓝 0) := by
    have a := small.div ql Qpos.ne'
    rw [zero_div] at a
    refine a.congr' ?_
    filter_upwards [ql.eventually (lt_mem_nhds Qpos)] with k hk
    exact mul_div_cancel_right₀ _ hk.ne'
  -- so twice the step was not taken, near `y`
  obtain ⟨r, r0, hr⟩ := Metric.isOpen_iff.1 hU y hy
  have wl : Tendsto (fun k => (2 * s k) • v k) atTop (𝓝 0) := by simpa using (sl.const_mul 2).smul vl
  have near : ∀ᶠ k in atTop, ∀ t ∈ Icc 0 (2 * s k), X k + t • v k ∈ Metric.ball y r := by
    have a := xl.eventually (Metric.ball_mem_nhds y (half_pos r0))
    have b := wl.eventually (Metric.ball_mem_nhds 0 (half_pos r0))
    filter_upwards [a, b] with k h1 h2 t htt
    rw [dist_eq_norm] at h1
    rw [Metric.mem_ball, dist_eq_norm]
    rw [dist_zero_right, norm_smul, norm_of_nonneg (by have := spos k; positivity)] at h2
    have h3 : ‖t • v k‖ ≤ 2 * s k * ‖v k‖ := by
      rw [norm_smul, norm_of_nonneg htt.1]; exact mul_le_mul_of_nonneg_right htt.2 (norm_nonneg _)
    calc ‖X k + t • v k - y‖ = ‖(X k - y) + t • v k‖ := by congr 1; abel
      _ ≤ ‖X k - y‖ + ‖t • v k‖ := norm_add_le _ _
      _ < r := by linarith
  have back : ∀ᶠ k in atTop, ∃ t ∈ Icc 0 (2 * s k), g (X k + t • v k) ⬝ᵥ v k < g (X k) ⬝ᵥ v k / 4 := by
    filter_upwards [near, sl.eventually (gt_mem_nhds one_pos)] with k h1 h2
    have no := hno k h2
    unfold Taken at no
    rw [vk] at no
    have sp : 0 < 2 * s k := by have := spos k; linarith
    obtain ⟨c, hc, e⟩ := rise_at hf sp fun t ht => hr (h1 t ht)
    refine ⟨c, Ioo_subset_Icc_self hc, ?_⟩
    by_contra hcon
    refine no ⟨hr (h1 _ ⟨sp.le, le_rfl⟩), ?_⟩
    have := mul_le_mul_of_nonneg_left (not_lt.1 hcon) sp.le
    linarith
  -- in the limit the slope is at most a quarter of itself
  have key : ∃ t : ℕ → ℝ, ∀ᶠ k in atTop, t k ∈ Icc 0 (2 * s k) ∧ g (X k + t k • v k) ⬝ᵥ v k < g (X k) ⬝ᵥ v k / 4 := by
    classical
    refine ⟨fun k => if h : ∃ t ∈ Icc 0 (2 * s k), g (X k + t • v k) ⬝ᵥ v k < g (X k) ⬝ᵥ v k / 4 then h.choose else 0, ?_⟩
    filter_upwards [back] with k hk
    rw [dite_eq_left hk]; exact hk.choose_spec
  obtain ⟨t, ht'⟩ := key
  have tl : Tendsto t atTop (𝓝 0) := by
    refine squeeze_zero' (ht'.mono fun k hk => hk.1.1) (ht'.mono fun k hk => hk.1.2) ?_
    simpa using sl.const_mul 2
  have pl : Tendsto (fun k => X k + t k • v k) atTop (𝓝 y) := by simpa using xl.add (tl.smul vl)
  have g2 : Tendsto (fun k => g (X k + t k • v k) ⬝ᵥ v k) atTop (𝓝 (g y ⬝ᵥ w)) := (cd.tendsto (g y, w)).comp ((gy.tendsto.comp pl).prodMk_nhds vl)
  have := le_of_tendsto_of_tendsto g2 (ql.div_const 4) (ht'.mono fun k hk => hk.2.le)
  linarith

/-- **Theorem 4** of the page "Proofs That a Fit Has a Solution", for any function `f` with a continuous slope `g` on an open set `U`: if the places as good as the start are a closed and bounded set, and one place `θs` in it has the slope 0, a climb goes to `θs`. -/
theorem regression_climb_converges (hU : IsOpen U) (hf : ∀ x ∈ U, HasFDerivAt f (dotMap (g x)) x) (hg : ContinuousOn g U) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin m → ℝ} (h0 : x 0 ∈ U) (hK : IsCompact {θ | θ ∈ U ∧ f (x 0) ≤ f θ})
    {θs : Fin m → ℝ} (hs : ∀ θ ∈ U, f (x 0) ≤ f θ → g θ = 0 → θ = θs) (hc : IsClimb f g U lo hi x) : Tendsto x atTop (𝓝 θs) := by
  choose P hP i ht hfirst hstep using hc
  obtain ⟨s, hsdef⟩ : ∃ s : ℕ → ℝ, ∀ k, s k = (1 / 2) ^ i k := ⟨_, fun _ => rfl⟩
  have spos : ∀ k, 0 < s k := fun k => by rw [hsdef]; positivity
  have hno : ∀ k, s k < 1 → ¬ Taken f g U (P k) (x k) (2 * s k) := fun k h2 => by
    have i0 : i k ≠ 0 := fun h => by rw [hsdef, h, pow_zero] at h2; exact lt_irrefl _ h2
    obtain ⟨j, hj⟩ := Nat.exists_eq_succ_of_ne_zero i0
    have e2 : 2 * s k = (1 / 2 : ℝ) ^ j := by rw [hsdef, hj, Nat.succ_eq_add_one, pow_succ]; ring
    rw [e2]; exact hfirst k j (by omega)
  simp only [← hsdef] at ht hstep
  clear hfirst hsdef
  have qnn : ∀ k, 0 ≤ g (x k) ⬝ᵥ (P k *ᵥ g (x k)) := fun k => (mul_nonneg hlo.le (self_nonneg' _)).trans ((hP k).2 _).1
  have gain : ∀ k, f (x k) + s k * (g (x k) ⬝ᵥ (P k *ᵥ g (x k))) / 4 ≤ f (x (k + 1)) := fun k => by rw [hstep k]; exact (ht k).2
  have mono : Monotone fun k => f (x k) := monotone_nat_of_le_succ fun k => by have := gain k; have := mul_nonneg (spos k).le (qnn k); linarith
  have inK : ∀ k, x k ∈ U ∧ f (x 0) ≤ f (x k) := fun k => ⟨by
    cases k with
    | zero => exact h0
    | succ k => rw [hstep k]; exact (ht k).1, mono (Nat.zero_le k)⟩
  -- the gains go to 0
  have cf : ContinuousOn f U := fun y hy => (hf y hy).continuousAt.continuousWithinAt
  obtain ⟨top, -, htop⟩ := hK.exists_isMaxOn ⟨x 0, h0, le_rfl⟩ (cf.mono fun y hy => hy.1)
  have bdd : BddAbove (range fun k => f (x k)) := ⟨f top, by rintro _ ⟨k, rfl⟩; exact htop (inK k)⟩
  have lim := tendsto_atTop_ciSup mono bdd
  have small : Tendsto (fun k => s k * (g (x k) ⬝ᵥ (P k *ᵥ g (x k)))) atTop (𝓝 0) := by
    have d : Tendsto (fun k => 4 * (f (x (k + 1)) - f (x k))) atTop (𝓝 0) := by simpa using ((lim.comp (tendsto_add_atTop_nat 1)).sub lim).const_mul 4
    exact squeeze_zero (fun k => mul_nonneg (spos k).le (qnn k)) (fun k => by linarith [gain k]) d
  -- every place that it gathers at has the slope 0
  have : FirstCountableTopology (Matrix (Fin m) (Fin m) ℝ) := inferInstanceAs (FirstCountableTopology (Fin m → Fin m → ℝ))
  refine tendsto_of_subseq_tendsto fun ns hns => ?_
  obtain ⟨⟨y, PP⟩, ⟨hy, hPP⟩, φ, hφ, hlim⟩ := (hK.prod (between_compact (m := m) lo (hi := hi) hlo)).tendsto_subseq (x := fun k => (x (ns k), P (ns k))) fun k => ⟨inK _, hP _⟩
  refine ⟨φ, ?_⟩
  have kt : Tendsto (fun k => ns (φ k)) atTop atTop := hns.comp hφ.tendsto_atTop
  have xl : Tendsto (fun k => x (ns (φ k))) atTop (𝓝 y) := (continuous_fst.tendsto _).comp hlim
  have Pl : Tendsto (fun k => P (ns (φ k))) atTop (𝓝 PP) := (continuous_snd.tendsto _).comp hlim
  have := gathers_flat hU hf hg hlo (s := fun k => s (ns (φ k))) hy.1 hPP (fun k => spos _) xl Pl (small.comp kt) fun k => hno _
  rw [← hs y hy.1 hy.2 this]; exact xl

/-- The linear maps `v ↦ g'v`, and back: the slope at the unit vectors. -/
lemma dot_of_units {A : (Fin m → ℝ) →L[ℝ] ℝ} : A = dotMap fun j => A (Pi.single j 1) := by
  ext v
  have : v = ∑ j, v j • (Pi.single j 1 : Fin m → ℝ) := by
    funext i; simp [Finset.sum_apply, Pi.single_apply]
  conv_lhs => rw [this]
  simp [dotProduct, mul_comm]

/-- **Theorem 4**, in other parameters `η` with `θ = ψ η`, one-to-one and smooth both ways: `V` is the open set of the parameters, `χ` goes back, and `G` is the slope of `f` in `η`. A climb in `η` goes to the same answer. -/
theorem climb_other_parameters (hU : IsOpen U) (hf : ∀ x ∈ U, HasFDerivAt f (dotMap (g x)) x) (hg : ContinuousOn g U) {V : Set (Fin m → ℝ)} (hV : IsOpen V) {ψ χ : (Fin m → ℝ) → Fin m → ℝ}
    (hψ : ∀ η ∈ V, ψ η ∈ U ∧ χ (ψ η) = η) (hχ : ∀ θ ∈ U, χ θ ∈ V ∧ ψ (χ θ) = θ) (hψ1 : ContDiffOn ℝ 1 ψ V) (hχ1 : ContDiffOn ℝ 1 χ U)
    {G : (Fin m → ℝ) → Fin m → ℝ} (hG : ∀ η ∈ V, HasFDerivAt (fun η => f (ψ η)) (dotMap (G η)) η) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin m → ℝ} (h0 : x 0 ∈ V) (hK : IsCompact {θ | θ ∈ U ∧ f (ψ (x 0)) ≤ f θ})
    {θs : Fin m → ℝ} (hθs : θs ∈ U) (hs : ∀ θ ∈ U, f (ψ (x 0)) ≤ f θ → g θ = 0 → θ = θs) (hc : IsClimb (fun η => f (ψ η)) G V lo hi x) : Tendsto x atTop (𝓝 (χ θs)) ∧ Tendsto (fun k => ψ (x k)) atTop (𝓝 θs) := by
  have cψ : ContinuousOn ψ V := hψ1.continuousOn
  have dψ : ∀ η ∈ V, HasFDerivAt ψ (fderiv ℝ ψ η) η := fun η hη => ((hψ1.differentiableOn one_ne_zero).differentiableAt (hV.mem_nhds hη)).hasFDerivAt
  have dχ : ∀ θ ∈ U, HasFDerivAt χ (fderiv ℝ χ θ) θ := fun θ hθ => ((hχ1.differentiableOn one_ne_zero).differentiableAt (hU.mem_nhds hθ)).hasFDerivAt
  have eG : ∀ η ∈ V, dotMap (G η) = (dotMap (g (ψ η))).comp (fderiv ℝ ψ η) := fun η hη => (hG η hη).unique ((hf _ (hψ η hη).1).comp η (dψ η hη))
  have conv : Tendsto x atTop (𝓝 (χ θs)) := by
    refine regression_climb_converges (f := fun η => f (ψ η)) hV hG ?_ hlo h0 ?_ (fun η hη hle h => ?_) hc
    · refine continuousOn_pi.2 fun j => ?_
      have e : ∀ η ∈ V, G η j = g (ψ η) ⬝ᵥ (fderiv ℝ ψ η (Pi.single j 1)) := fun η hη => by
        have := congrArg (fun A : (Fin m → ℝ) →L[ℝ] ℝ => A (Pi.single j 1)) (eG η hη)
        simpa using this
      refine ContinuousOn.congr ?_ e
      have a : ContinuousOn (fun η => g (ψ η)) V := hg.comp cψ fun η hη => (hψ η hη).1
      have b : ContinuousOn (fun η => fderiv ℝ ψ η (Pi.single j 1)) V := (hψ1.continuousOn_fderiv_of_isOpen hV le_rfl).clm_apply continuousOn_const
      unfold dotProduct
      exact continuousOn_finsetSum _ fun i _ => (continuousOn_pi.1 a i).mul (continuousOn_pi.1 b i)
    · have e : {η | η ∈ V ∧ f (ψ (x 0)) ≤ f (ψ η)} = χ '' {θ | θ ∈ U ∧ f (ψ (x 0)) ≤ f θ} := by
        ext η
        constructor
        · rintro ⟨a, b⟩; exact ⟨ψ η, ⟨(hψ η a).1, b⟩, (hψ η a).2⟩
        · rintro ⟨θ, ⟨a, b⟩, rfl⟩; exact ⟨(hχ θ a).1, by simpa only [(hχ θ a).2] using b⟩
      rw [e]; exact hK.image_of_continuousOn (hχ1.continuousOn.mono fun θ h => h.1)
    · -- the slope 0 in `η` is the slope 0 in `θ`
      have hθ := (hψ η hη).1
      have back : (fderiv ℝ ψ η).comp (fderiv ℝ χ (ψ η)) = ContinuousLinearMap.id ℝ _ := by
        have h1 : HasFDerivAt (ψ ∘ χ) ((fderiv ℝ ψ η).comp (fderiv ℝ χ (ψ η))) (ψ η) := HasFDerivAt.comp (ψ η) (by rw [(hψ η hη).2]; exact dψ η hη) (dχ _ hθ)
        have h2 : HasFDerivAt (ψ ∘ χ) (ContinuousLinearMap.id ℝ _) (ψ η) := (hasFDerivAt_id (ψ η)).congr_of_eventuallyEq (by filter_upwards [hU.mem_nhds hθ] with θ h using (hχ θ h).2)
        exact h1.unique h2
      have z : g (ψ η) = 0 := by
        funext j
        have h1 := congrArg (fun A : (Fin m → ℝ) →L[ℝ] ℝ => A (fderiv ℝ χ (ψ η) (Pi.single j 1))) (eG η hη)
        have h2 := congrArg (fun A : (Fin m → ℝ) →L[ℝ] (Fin m → ℝ) => A (Pi.single j 1)) back
        simp only [ContinuousLinearMap.comp_apply, dotMap_apply, ContinuousLinearMap.id_apply] at h1 h2
        rw [h, h2] at h1
        simpa using h1.symm
      rw [← hs _ hθ hle z, (hψ η hη).2]
  refine ⟨conv, ?_⟩
  have := ((cψ.continuousAt (hV.mem_nhds (hχ θs hθs).1)).tendsto).comp conv
  rwa [(hχ θs hθs).2] at this

end Surpyval.RegressionsClimb

#print axioms Surpyval.RegressionsClimb.regression_halving_stops
#print axioms Surpyval.RegressionsClimb.regression_climb_converges
#print axioms Surpyval.RegressionsClimb.climb_other_parameters
