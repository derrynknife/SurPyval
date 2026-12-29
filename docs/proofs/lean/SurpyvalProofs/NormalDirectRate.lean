import SurpyvalProofs.NormalDirectSteps

/-!
# How the halved Newton steps end

The end of Theorem 2 of `docs/proofs/normal_direct.rst`, for any `Fall` of `NormalDirectSteps.lean`: from some step on the whole step is taken, and each distance to the lowest point is at most a constant times the square of the one before.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.NormalDirectSteps

variable {m : Type*} [Fintype m] [DecidableEq m] {S : Fall m} {θ θs : m → ℝ}

lemma quad_smul (H : Matrix m m ℝ) (c : ℝ) (h : m → ℝ) : (c • h) ⬝ᵥ (H *ᵥ (c • h)) = c ^ 2 * (h ⬝ᵥ (H *ᵥ h)) := by
  rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring

/-- Around a place the second slopes are nearly the same in every direction at once. -/
lemma Fall.Smooth.quad_near (hS : S.Smooth) (hθ : θ ∈ S.Dom) : ∀ᶠ q : (m → ℝ) × (m → ℝ) in 𝓝 (θ, θ), ∀ h, h ⬝ᵥ (S.H q.2 *ᵥ h) ≤ 3 / 2 * (h ⬝ᵥ (S.H q.1 *ᵥ h)) := by
  have cH := hS.continuousAt_H hθ
  have quad : Continuous fun w : Matrix m m ℝ × (m → ℝ) => w.2 ⬝ᵥ (w.1 *ᵥ w.2) := by
    have mv : Continuous fun q : Matrix m m ℝ × (m → ℝ) => q.1 *ᵥ q.2 := continuous_fst.matrix_mulVec continuous_snd
    have dot : Continuous fun w : (m → ℝ) × (m → ℝ) => w.1 ⬝ᵥ w.2 := by unfold dotProduct; fun_prop
    exact dot.comp (continuous_snd.prodMk mv)
  have key := (isCompact_sphere (0 : m → ℝ) 1).eventually_forall_of_forall_eventually (x₀ := ((θ, θ) : (m → ℝ) × (m → ℝ)))
    (P := fun q h => h ⬝ᵥ (S.H q.2 *ᵥ h) < 3 / 2 * (h ⬝ᵥ (S.H q.1 *ᵥ h))) (fun h hh => by
      have h0 : h ≠ 0 := fun e => by rw [e] at hh; simp at hh
      have pos := hS.quad_pos hθ h0
      have c1 : ContinuousAt (fun z : ((m → ℝ) × (m → ℝ)) × (m → ℝ) => (S.H z.1.2, z.2)) ((θ, θ), h) :=
        (ContinuousAt.comp (g := S.H) (f := fun z : ((m → ℝ) × (m → ℝ)) × (m → ℝ) => z.1.2) cH (by fun_prop)).prodMk continuousAt_snd
      have c2 : ContinuousAt (fun z : ((m → ℝ) × (m → ℝ)) × (m → ℝ) => (S.H z.1.1, z.2)) ((θ, θ), h) :=
        (ContinuousAt.comp (g := S.H) (f := fun z : ((m → ℝ) × (m → ℝ)) × (m → ℝ) => z.1.1) cH (by fun_prop)).prodMk continuousAt_snd
      have a1 := ContinuousAt.comp (f := fun z : ((m → ℝ) × (m → ℝ)) × (m → ℝ) => (S.H z.1.2, z.2)) (x := ((θ, θ), h)) quad.continuousAt c1
      have a2 := ContinuousAt.comp (f := fun z : ((m → ℝ) × (m → ℝ)) × (m → ℝ) => (S.H z.1.1, z.2)) (x := ((θ, θ), h)) quad.continuousAt c2
      refine a1.eventually_lt (a2.const_mul (3 / 2)) ?_
      simp only [Function.comp]; linarith)
  filter_upwards [key] with q hq h
  by_cases h0 : h = 0
  · rw [h0]; simp
  · have n0 : 0 < ‖h‖ := norm_pos_iff.2 h0
    have on : ‖h‖⁻¹ • h ∈ Metric.sphere (0 : m → ℝ) 1 := by
      rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ n0.ne']
    have a := (hq _ on).le
    rw [quad_smul, quad_smul, mul_left_comm] at a
    exact le_of_mul_le_mul_left a (by positivity)

/-- **Theorem 2**, for any `Fall`: near the lowest point the whole step is taken. -/
theorem Fall.Smooth.full_step (hS : S.Smooth) (hs : S.Lowest θs) : ∀ᶠ x in 𝓝 θs, S.stepLen x = 1 := by
  obtain ⟨r, hr, hq⟩ := Metric.eventually_nhds_iff.1 (hS.quad_near hs.1)
  have d0 : S.dir θs = 0 := by rw [Fall.dir, hS.slope_lowest hs]; simp
  have ce : Tendsto (fun x => x + S.dir x) (𝓝 θs) (𝓝 θs) := by
    have := (continuousAt_id (x := θs)).add (hS.continuousAt_dir hs.1)
    rw [ContinuousAt, Pi.add_apply, d0, id, add_zero] at this; exact this
  have near : ∀ᶠ x in 𝓝 θs, x + S.dir x ∈ Metric.ball θs r := ce.eventually (Metric.ball_mem_nhds _ hr)
  have dom : ∀ᶠ x in 𝓝 θs, x + S.dir x ∈ S.Dom := ce.eventually (S.isOpen_dom.mem_nhds hs.1)
  filter_upwards [near, dom, Metric.ball_mem_nhds _ hr, S.isOpen_dom.mem_nhds hs.1] with x h1 h2 h3 h4
  have first : S.firstLen x = 1 := ite_eq_right fun h => absurd h.2 (not_le.2 (h2 h.1))
  have enough : S.Enough x 1 := by
    set d := S.dir x with hd
    have mem : ∀ t ∈ Icc (0 : ℝ) 1, x + t • d ∈ S.Dom := fun t ht => S.line_mem h4 h2 ht.1 ht.2
    have small : ∀ t ∈ Icc (0 : ℝ) 1, d ⬝ᵥ (S.H (x + t • d) *ᵥ d) ≤ 3 / 2 * S.dec2 x := fun t ht => by
      rw [← hS.dec2_quad h4]
      have inb : x + t • d ∈ Metric.ball θs r := by
        have := (convex_ball θs r) h3 h1 (sub_nonneg.2 ht.2) ht.1 (by ring)
        convert this using 1
        module
      exact hq (y := (x, x + t • d)) (by rw [Prod.dist_eq]; exact max_lt h3 inb) d
    -- the slope, and then `G`, on the way
    have a1 : AntitoneOn (fun t : ℝ => S.g (x + t • d) ⬝ᵥ d - 3 / 2 * S.dec2 x * t) (Icc 0 1) := by
      have dd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => S.g (x + t • d) ⬝ᵥ d - 3 / 2 * S.dec2 x * t) (d ⬝ᵥ (S.H (x + t • d) *ᵥ d) - 3 / 2 * S.dec2 x) t := fun t ht => by
        exact ((hS.line2 (mem t ht) d).sub ((hasDerivAt_id t).const_mul (3 / 2 * S.dec2 x))).congr_deriv (by rw [mul_one])
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => (dd t ht).continuousAt.continuousWithinAt) (fun t ht => (dd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
      rw [(dd t (interior_subset ht)).deriv]; linarith [small t (interior_subset ht)]
    have slope : ∀ t ∈ Icc (0 : ℝ) 1, S.g (x + t • d) ⬝ᵥ d ≤ -S.dec2 x + 3 / 2 * S.dec2 x * t := fun t ht => by
      have := a1 (left_mem_Icc.2 zero_le_one) ht ht.1
      simp only [zero_smul, add_zero, mul_zero, sub_zero] at this
      rw [hd, S.dec2_eq, ← hd] at this; linarith
    have a2 : AntitoneOn (fun t : ℝ => S.G (x + t • d) - (-S.dec2 x * t + 3 / 4 * S.dec2 x * t ^ 2)) (Icc 0 1) := by
      have dd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => S.G (x + t • d) - (-S.dec2 x * t + 3 / 4 * S.dec2 x * t ^ 2)) (S.g (x + t • d) ⬝ᵥ d - (-S.dec2 x + 3 / 2 * S.dec2 x * t)) t := fun t ht => by
        have b := ((hasDerivAt_id t).const_mul (-S.dec2 x)).add ((hasDerivAt_pow 2 t).const_mul (3 / 4 * S.dec2 x))
        refine ((hS.line1 (mem t ht)).sub b).congr_deriv ?_
        push_cast; ring
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => (dd t ht).continuousAt.continuousWithinAt) (fun t ht => (dd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
      rw [(dd t (interior_subset ht)).deriv]; linarith [slope t (interior_subset ht)]
    have := a2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
    simp only [zero_smul, add_zero, mul_zero, sub_zero, one_smul, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, one_pow, mul_one] at this
    show S.G (x + (1 : ℝ) • S.dir x) ≤ _
    rw [one_smul, ← hd]
    linarith [hS.dec2_nonneg h4]
  have z : S.halvings x 1 = 0 := by
    classical
    have hex : ∃ i : ℕ, S.Enough x (1 / 2 ^ i) := ⟨0, by simpa using enough⟩
    rw [Fall.halvings, dite_eq_left hex]
    exact (Nat.find_eq_zero hex).2 (by simpa using enough)
  rw [Fall.stepLen, first, z]; simp

lemma mulVec_le {A : Matrix m m ℝ} {B : ℝ} (hA : ∀ i j, |A i j| ≤ B) (w : m → ℝ) (i : m) : |(A *ᵥ w) i| ≤ Fintype.card m * B * ‖w‖ := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ j, |A i j * w j| ≤ ∑ _j : m, B * ‖w‖ := Finset.sum_le_sum fun j _ => by
        rw [abs_mul]; exact mul_le_mul (hA i j) (norm_le_pi_norm w j) (abs_nonneg _) ((abs_nonneg _).trans (hA i j))
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring

/-- Near the lowest point the whole step squares the distance, but for a constant. -/
theorem Fall.Smooth.square_step (hS : S.Smooth) (hs : S.Lowest θs) : ∃ C, ∀ᶠ x in 𝓝 θs, ‖x + S.dir x - θs‖ ≤ C * ‖x - θs‖ ^ 2 := by
  -- the matrix changes in proportion to the distance, and its inverse is bounded
  have lip : ∀ i j, ∃ K : ℝ, 0 ≤ K ∧ ∀ᶠ q : (m → ℝ) × (m → ℝ) in 𝓝 (θs, θs), |S.H q.1 i j - S.H q.2 i j| ≤ K * ‖q.1 - q.2‖ := fun i j => by
    obtain ⟨K, t, ht, hK⟩ := (hS.cH θs hs.1 i j).exists_lipschitzOnWith
    refine ⟨K, K.2, ?_⟩
    filter_upwards [prod_mem_nhds ht ht] with q hq
    have := hK.dist_le_mul _ hq.1 _ hq.2
    rwa [Real.dist_eq, dist_eq_norm] at this
  choose K K0 hK using lip
  let L := ∑ i, ∑ j, K i j
  have KL : ∀ i j, K i j ≤ L := fun i j =>
    (Finset.single_le_sum (f := fun j => K i j) (fun j _ => K0 i j) (Finset.mem_univ j)).trans
      (Finset.single_le_sum (f := fun i => ∑ j, K i j) (fun i _ => Finset.sum_nonneg fun j _ => K0 i j) (Finset.mem_univ i))
  have hL : ∀ᶠ q : (m → ℝ) × (m → ℝ) in 𝓝 (θs, θs), ∀ i j, |S.H q.1 i j - S.H q.2 i j| ≤ L * ‖q.1 - q.2‖ := by
    refine eventually_all.2 fun i => eventually_all.2 fun j => (hK i j).mono fun q hq => hq.trans (mul_le_mul_of_nonneg_right (KL i j) (norm_nonneg _))
  let B := (∑ i, ∑ j, |(S.H θs)⁻¹ i j|) + 1
  have hB : ∀ᶠ x in 𝓝 θs, ∀ i j, |(S.H x)⁻¹ i j| ≤ B := by
    refine eventually_all.2 fun i => eventually_all.2 fun j => ?_
    have c : ContinuousAt (fun x => |(S.H x)⁻¹ i j|) θs := by
      have := hS.continuousAt_inv hs.1
      exact ((continuousAt_pi.1 (continuousAt_pi.1 this i)) j).abs
    suffices hlt : |(S.H θs)⁻¹ i j| < B from (Tendsto.eventually_lt_const hlt c).mono fun _ h => h.le
    have := (Finset.single_le_sum (f := fun j => |(S.H θs)⁻¹ i j|) (fun j _ => abs_nonneg _) (Finset.mem_univ j)).trans
      (Finset.single_le_sum (f := fun i => ∑ j, |(S.H θs)⁻¹ i j|) (fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _) (Finset.mem_univ i))
    simp only [B]; linarith
  obtain ⟨r1, hr1, h1⟩ := Metric.eventually_nhds_iff.1 hL
  obtain ⟨r2, hr2, h2⟩ := Metric.eventually_nhds_iff.1 (hB.and (S.isOpen_dom.mem_nhds hs.1))
  let n : ℝ := Fintype.card m
  have B0 : 0 ≤ B := by simp only [B]; positivity
  have L0 : 0 ≤ L := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => K0 i j
  refine ⟨n * B * (n * L), ?_⟩
  filter_upwards [Metric.ball_mem_nhds θs (lt_min hr1 hr2)] with x hx
  have hx1 : dist x θs < r1 := lt_of_lt_of_le hx (min_le_left _ _)
  obtain ⟨hinv, hxD⟩ := h2 (lt_of_lt_of_le hx (min_le_right _ _))
  set d := θs - x with hd
  have nd : ‖d‖ = ‖x - θs‖ := by rw [hd, norm_sub_rev]
  have hu : IsUnit (S.H x).det := (hS.pos x hxD).det_pos.ne'.isUnit
  -- how far the slope is from its tangent
  have rest : ∀ i, |(-S.g x - S.H x *ᵥ d) i| ≤ n * L * ‖d‖ ^ 2 := fun i => by
    have mem : ∀ t ∈ Icc (0 : ℝ) 1, x + t • d ∈ S.Dom := fun t ht => S.line_mem hxD (by rw [hd, add_sub_cancel]; exact hs.1) ht.1 ht.2
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => S.g (x + t • d) ⬝ᵥ Pi.single i 1) _ one_pos
      (fun t ht => (hS.line2 (mem t ht) _).continuousAt.continuousWithinAt) fun t ht => hS.line2 (mem t ⟨ht.1.le, ht.2.le⟩) _
    have ed : x + d = θs := by rw [hd, add_sub_cancel]
    simp only [one_smul, zero_smul, add_zero, ed, hS.slope_lowest hs, sub_zero, div_one, zero_dotProduct, zero_sub, single_dotProduct, dotProduct_single, one_mul, mul_one] at e
    have : (-S.g x - S.H x *ᵥ d) i = ((S.H (x + c • d) - S.H x) *ᵥ d) i := by
      rw [sub_mulVec]; simp only [Pi.sub_apply, Pi.neg_apply]; rw [e]; simp
    rw [this]
    have far : ‖x + c • d - x‖ ≤ ‖d‖ := by
      rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg hc.1.le]; exact mul_le_of_le_one_left (norm_nonneg _) hc.2.le
    have inb : dist (x + c • d) θs < r1 := by
      have := (convex_ball θs r1) hx1 (Metric.mem_ball_self hr1) (sub_nonneg.2 hc.2.le) hc.1.le (by ring)
      have e2 : (1 - c) • x + c • θs = x + c • d := by rw [hd]; module
      rwa [e2] at this
    have ent : ∀ i j, |(S.H (x + c • d) - S.H x) i j| ≤ L * ‖d‖ := fun i j =>
      (h1 (y := (x + c • d, x)) (by rw [Prod.dist_eq]; exact max_lt inb hx1) i j).trans (mul_le_mul_of_nonneg_left far L0)
    refine (mulVec_le ent d i).trans (le_of_eq ?_)
    ring
  have e : x + S.dir x - θs = (S.H x)⁻¹ *ᵥ (-S.g x - S.H x *ᵥ d) := by
    rw [mulVec_sub, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec, mulVec_neg, Fall.dir, hd]; abel
  have w : ‖-S.g x - S.H x *ᵥ d‖ ≤ n * L * ‖d‖ ^ 2 := (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => rest i
  rw [e, ← nd]
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => (mulVec_le hinv _ i).trans ?_
  calc _ ≤ n * B * (n * L * ‖d‖ ^ 2) := mul_le_mul_of_nonneg_left w (by positivity)
    _ = _ := by ring

/-- **Theorem 2**, for any `Fall`: from some step on the whole step is taken, and each distance is at most a constant times the square of the one before. -/
theorem Fall.Smooth.newton_ends (hS : S.Smooth) (hs : S.Lowest θs) {x : ℕ → m → ℝ} (hx : ∀ i, x (i + 1) = S.newton (x i)) (ht : Tendsto x atTop (𝓝 θs)) :
    ∃ C N, ∀ i ≥ N, S.stepLen (x i) = 1 ∧ ‖x (i + 1) - θs‖ ≤ C * ‖x i - θs‖ ^ 2 := by
  obtain ⟨C, hC⟩ := hS.square_step hs
  obtain ⟨N, hN⟩ := eventually_atTop.1 (ht.eventually ((hS.full_step hs).and hC))
  refine ⟨C, N, fun i hi => ?_⟩
  obtain ⟨a, b⟩ := hN i hi
  refine ⟨a, ?_⟩
  rw [hx, Fall.newton, a, one_smul]; exact b

end Surpyval.NormalDirectSteps

#print axioms Surpyval.NormalDirectSteps.Fall.Smooth.full_step
#print axioms Surpyval.NormalDirectSteps.Fall.Smooth.newton_ends
