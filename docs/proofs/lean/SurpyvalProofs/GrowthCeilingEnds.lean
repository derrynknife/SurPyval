import SurpyvalProofs.GrowthCeiling

/-!
# Growth models with one shape: ceilings near the ends of the shapes

Theorem 7 (2) and (3) of `docs/proofs/growth.rst`, and (1) for the other end of `CoxLewis`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthCeilingEnds

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthEnds GrowthExact GrowthCounted GrowthLimits GrowthNear GrowthCeiling

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-- **Theorem 7 (1)** of growth.rst for `CoxLewis` with a falling rate: below a shape `-S` at which the least slope that the events can have is no less than that of the time watched. -/
theorem growth_far_end_cox (h : D.Legal) {S : ℝ} (hc : D.N * mW .cox D S ≤ ∑ i, D.w i * D.x i + ∑ k, D.n k * D.l k) {s : ℝ} (hs : s ≤ S) : prof .cox D s ≤ prof .cox D S := by
  have ab : ∀ t : ℝ, Able .cox D t := fun _ => Or.inl trivial
  have mono : MonotoneOn (prof .cox D) (Iic S) := by
    refine monotoneOn_of_deriv_nonneg (convex_Iic S) (fun t _ => (prof_slopes h (ab t)).1.continuousAt.continuousWithinAt) (fun t _ => (prof_slopes h (ab t)).1.differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(prof_slopes h (ab t)).1.deriv]
    have low : ∀ k, D.l k ≤ mI .cox D k t := fun k => by
      have d := dm_of (K := .cox) (s := t) (h.cell k) (Or.inl trivial)
      have d' : -t ∈ Dm (fun z : ℝ => -z) (Tm .cox (D.l k) (D.r k)) := by rw [dm_mirror _ ((Tm_fin (h.cell k)).2 (fun e => by simp at e))]; trivial
      have := mn_le (Tm_ne (K := .cox) (h.cell k)) d' (c := -D.l k) (by
        refine (withDensity_absolutelyContinuous _ _).ae_le ?_
        filter_upwards [ae_restrict_mem (Span.meas _)] with z hz
        have : D.l k < z := hz.1
        linarith)
      rw [mn_mirror, neg_neg] at this
      unfold mI; linarith
    have a : ∑ k, D.n k * D.l k ≤ ∑ k, D.n k * mI .cox D k t := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (low k) (h.n_pos k).le
    have b : mW .cox D t ≤ mW .cox D S := mn_mono (dm_W h (ab t)) (dm_W h (ab S)) ht
    have := mul_le_mul_of_nonneg_left b h.N_pos.le
    unfold slopeP Zx Kind.z; linarith
  exact mono hs (mem_Iic.2 le_rfl) hs

/-- The integral of the rate over all `z` below the greatest, `Q` of the page, and the share of it that lies in the span `p`. -/
noncomputable def share (K : Kind) (top : ℝ) (p : Span) (s : ℝ) : ℝ := (∫ z in p.set, rho K z * exp (s * z)) / ∫ z in Iio top, rho K z * exp (s * z)

/-- **Theorem 7 (2)** of growth.rst: every event was counted in an interval that reaches the instant of the greatest `z`; `J` systems were watched there (`atTopJ`), the shortest of them the system `j0`. -/
theorem growth_all_at_once [IsEmpty ι] (h : D.Legal) (hk : ∀ k, (span K (D.l k) (D.r k)).hi = top K D h) {j0 : σ} (hj : (span K (D.a j0) (D.e j0)).hi = top K D h)
    (short : ∀ j, (span K (D.a j) (D.e j)).hi = top K D h → (span K (D.a j0) (D.e j0)).set ⊆ (span K (D.a j) (D.e j)).set) {S s : ℝ} (hS : 0 < S) (hs : S ≤ s) :
    prof K D s ≤ -(D.N * log (atTopJ K D h * share K (top K D h) (span K (D.a j0) (D.e j0)) S)) := by
  classical
  set q := top K D h with hq
  have s0 : 0 < s := hS.trans_le hs
  have sh : ∀ t : ℝ, 0 < t → t ∈ K.shapes := fun t ht => by cases K <;> first | exact ht | trivial
  -- the weight is above 0 below `q`
  have rp : ∀ z < q, 0 < rho K z := fun z hz => by
    have q0 : K = .yamada → q ≤ 0 := fun e => by
      rw [← hj]; subst e; simp only [span]; linarith [h.a_nonneg j0]
    cases K <;> simp only [rho, zero_lt_one]
    have := q0 rfl; linarith
  -- everything below `q` is integrable
  have iQ : ∀ t : ℝ, 0 < t → IntegrableOn (fun z => rho K z * exp (t * z)) (Iio q) := fun t ht => by
    by_cases hy : K = .yamada
    · subst hy
      have a : IntegrableOn (fun z => exp (t * z)) (Iic q) := integrableOn_exp_mul_Iic ht _
      have b : IntegrableOn (fun z => exp (t / 2 * z)) (Iic q) := integrableOn_exp_mul_Iic (half_pos ht) _
      have b' : IntegrableOn (fun z => 2 / t * exp (t / 2 * z)) (Iic q) := b.const_mul (2 / t)
      refine Integrable.mono' (b'.mono_set Iio_subset_Iic_self) (((rho_meas .yamada).mul (by fun_prop)).aestronglyMeasurable) ?_
      filter_upwards [ae_restrict_mem measurableSet_Iio] with z hz
      have p := rp z hz
      rw [norm_mul, norm_of_nonneg p.le, norm_of_nonneg (exp_pos _).le]
      simp only [rho] at p ⊢
      have e : exp (t * z) = exp (t / 2 * z) * exp (t / 2 * z) := by rw [← exp_add]; congr 1; ring
      have l : -(t / 2 * z) ≤ exp (-(t / 2 * z)) := by linarith [add_one_le_exp (-(t / 2 * z))]
      have m : -(t / 2 * z) * exp (t / 2 * z) ≤ 1 := by
        have := mul_le_mul_of_nonneg_right l (exp_pos (t / 2 * z)).le
        rwa [← exp_add, neg_add_cancel, exp_zero] at this
      have : -z * exp (t / 2 * z) ≤ 2 / t := by rw [le_div_iff₀ ht]; nlinarith
      rw [e, ← mul_assoc]; exact mul_le_mul_of_nonneg_right this (exp_pos _).le
    · have r1 : ∀ z, rho K z = 1 := fun z => by cases K <;> first | rfl | exact absurd rfl hy
      simp only [r1, one_mul]
      exact (integrableOn_exp_mul_Iic ht _).mono_set Iio_subset_Iic_self
  have subQ : ∀ {l r : ℝ}, (span K l r).hi ≤ q → (span K l r).set ⊆ Iio q := fun {l r} hle z hz => by
    unfold Span.set at hz; split at hz
    · exact (show z < _ from hz).trans_le hle
    · exact hz.2.trans_le hle
  have nn : ∀ t : ℝ, ∀ᵐ z ∂(volume.restrict (Iio q)), 0 ≤ rho K z * exp (t * z) := fun t => by
    filter_upwards [ae_restrict_mem measurableSet_Iio] with z hz using mul_nonneg (rp z hz).le (exp_pos _).le
  set Q := fun t => ∫ z in Iio q, rho K z * exp (t * z) with hQ
  set W := fun t => ∫ z in (span K (D.a j0) (D.e j0)).set, rho K z * exp (t * z) with hW
  have eW : ∀ t, it (fun z => z) (Tm K (D.a j0) (D.e j0)) t = W t := fun t => integral_Tm (h.watch j0) _
  have W0 : ∀ t : ℝ, 0 < t → 0 < W t := fun t ht => by rw [← eW]; exact it_pos (Tm_ne (h.watch j0)) (dm_of (h.watch j0) (Or.inl (sh t ht)))
  have WQ : ∀ t : ℝ, 0 < t → W t ≤ Q t := fun t ht => setIntegral_mono_set (iQ t ht) (nn t) (Eventually.of_forall (subQ hj.le))
  have Q0 : ∀ t : ℝ, 0 < t → 0 < Q t := fun t ht => (W0 t ht).trans_le (WQ t ht)
  -- the share rises
  have rises : W S / Q S ≤ W s / Q s := by
    rcases eL : (span K (D.a j0) (D.e j0)).lo with _ | p
    · have : (span K (D.a j0) (D.e j0)).set = Iio q := by unfold Span.set; rw [eL, hj]
      simp only [hW, hQ, this]
      rw [div_self (Q0 S hS).ne', div_self (Q0 s s0).ne']
    · have eS : (span K (D.a j0) (D.e j0)).set = Ioo p q := by unfold Span.set; rw [eL, hj]
      have pq : p < q := by have := (span_ok (K := K) (h.watch j0)).1 p eL; rwa [hj] at this
      have sub1 : Iic p ⊆ Iio q := fun z hz => lt_of_le_of_lt hz pq
      have sub2 : Ioo p q ⊆ Iio q := fun z hz => hz.2
      have split : ∀ t : ℝ, 0 < t → Q t = (∫ z in Iic p, rho K z * exp (t * z)) + W t := fun t ht => by
        simp only [hQ, hW, eS]
        rw [← setIntegral_union (by rw [Set.disjoint_left]; intro z h1 h2; exact absurd h2.1 (not_lt.2 h1)) measurableSet_Ioo ((iQ t ht).mono_set sub1) ((iQ t ht).mono_set sub2)]
        congr 2; ext z; simp only [mem_Iio, mem_union, mem_Iic, mem_Ioo]
        constructor
        · intro hz; rcases le_or_gt z p with l | l <;> [exact Or.inl l; exact Or.inr ⟨l, hz⟩]
        · rintro (hz | hz) <;> [exact lt_of_le_of_lt hz pq; exact hz.2]
      have lo : ∫ z in Iic p, rho K z * exp (s * z) ≤ exp ((s - S) * p) * ∫ z in Iic p, rho K z * exp (S * z) := by
        rw [← integral_const_mul]
        refine setIntegral_mono_on ((iQ s s0).mono_set sub1) (((iQ S hS).mono_set sub1).const_mul _) measurableSet_Iic fun z hz => ?_
        have hz : z ≤ p := hz
        have : exp (s * z) ≤ exp ((s - S) * p) * exp (S * z) := by rw [← exp_add, exp_le_exp]; nlinarith [mul_le_mul_of_nonneg_left hz (sub_nonneg.2 hs)]
        calc _ ≤ rho K z * (exp ((s - S) * p) * exp (S * z)) := mul_le_mul_of_nonneg_left this (rp z (hz.trans_lt pq)).le
          _ = _ := by ring
      have hi : exp ((s - S) * p) * W S ≤ W s := by
        simp only [hW, eS]
        rw [← integral_const_mul]
        refine setIntegral_mono_on (((iQ S hS).mono_set sub2).const_mul _) ((iQ s s0).mono_set sub2) measurableSet_Ioo fun z hz => ?_
        have : exp ((s - S) * p) * exp (S * z) ≤ exp (s * z) := by rw [← exp_add, exp_le_exp]; nlinarith [mul_le_mul_of_nonneg_left hz.1.le (sub_nonneg.2 hs)]
        calc _ = rho K z * (exp ((s - S) * p) * exp (S * z)) := by ring
          _ ≤ _ := mul_le_mul_of_nonneg_left this (rp z hz.2).le
      have l0 : 0 ≤ ∫ z in Iic p, rho K z * exp (S * z) := setIntegral_nonneg measurableSet_Iic fun z hz => mul_nonneg (rp z (lt_of_le_of_lt hz pq)).le (exp_pos _).le
      rw [div_le_div_iff₀ (Q0 S hS) (Q0 s s0), split s s0, split S hS]
      have a := mul_le_mul_of_nonneg_left lo (W0 S hS).le
      have b := mul_le_mul_of_nonneg_right hi l0
      nlinarith
  have J0 : (0:ℝ) < atTopJ K D h := by exact_mod_cast atTopJ_pos h
  have qS : 0 < W S / Q S := div_pos (W0 S hS) (Q0 S hS)
  -- the events
  have ev : ∀ k, lI K D k s ≤ log (Q s) := fun k => by
    unfold lI lg
    refine log_le_log (it_pos (Tm_ne (h.cell k)) (dm_of (h.cell k) (Or.inl (sh s s0)))) ?_
    rw [it, integral_Tm (h.cell k)]
    exact setIntegral_mono_set (iQ s s0) (nn s) (Eventually.of_forall (subQ (hk k).le))
  -- the time watched
  have wa : log (atTopJ K D h * (W S / Q S)) + log (Q s) ≤ lW K D s := by
    unfold lW lg
    rw [← log_mul (mul_pos J0 qS).ne' (Q0 s s0).ne']
    refine log_le_log (mul_pos (mul_pos J0 qS) (Q0 s s0)) ?_
    have a : (atTopJ K D h : ℝ) * (W S / Q S) * Q s ≤ atTopJ K D h * W s := by
      have := mul_le_mul_of_nonneg_right rises (Q0 s s0).le
      rw [div_mul_cancel₀ _ (Q0 s s0).ne'] at this
      nlinarith
    refine a.trans ?_
    rw [it_W h (Or.inl (sh s s0)), atTopJ, ← nsmul_eq_mul, ← Finset.sum_const]
    refine (Finset.sum_le_sum fun j hj' => ?_).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun j _ _ => (it_pos (Tm_ne (h.watch j)) (dm_of (h.watch j) (Or.inl (sh s s0)))).le)
    have ej : (span K (D.a j) (D.e j)).hi = q := (Finset.mem_filter.1 hj').2
    rw [it, integral_Tm (h.watch j)]
    exact setIntegral_mono_set ((iQ s s0).mono_set (subQ ej.le)) (by filter_upwards [ae_restrict_mem (Span.meas _)] with z hz using mul_nonneg ((span_ok (h.watch j)).2 z hz).le (exp_pos _).le) (Eventually.of_forall (short j ej))
  have eN : D.N = ∑ k, D.n k := by unfold History.N; rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty, zero_add]
  have a1 : ∑ k, D.n k * lI K D k s ≤ D.N * log (Q s) := by rw [eN, Finset.sum_mul]; exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (ev k) (h.n_pos k).le
  have a2 := mul_le_mul_of_nonneg_left wa h.N_pos.le
  have e3 : share K q (span K (D.a j0) (D.e j0)) S = W S / Q S := rfl
  rw [e3]
  unfold prof Zx
  rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty]; linarith

/-- **Theorem 7 (3)** of growth.rst: a power law with a system watched from the time 0, the times over the last one, at a shape from 0 to `S`. (The page has `-Σ log x` as well, which is in its `P` and not in `prof`.) -/
theorem growth_low_shapes (h : D.Legal) (he : ∀ j, D.e j ≤ 1) {j0 : σ} (hj : D.a j0 = 0) {S s : ℝ} (s0 : 0 < s) (hs : s ≤ S) :
    prof .power D s ≤ max 0 (S * (∑ i, D.w i * log (D.x i) + ∑ k, if D.l k = 0 then D.n k * log (D.r k) else 0)) + (∑ i, D.w i + ∑ k, if D.l k = 0 then 0 else D.n k) * log S +
      max (∑ k, if D.l k = 0 then 0 else D.n k * lI .power D k 0) (∑ k, if D.l k = 0 then 0 else D.n k * lI .power D k S) - D.N * log (∑ j, if D.a j = 0 then D.e j ^ S else 0) := by
  have S0 : 0 < S := s0.trans_le hs
  have e0 := fun j => (h.a_nonneg j).trans_lt (h.a_lt j)
  have r0 := fun k => (h.l_nonneg k).trans_lt (h.l_lt k)
  -- the counts, split
  have ek : ∑ k, D.n k * lI .power D k s = s * (∑ k, if D.l k = 0 then D.n k * log (D.r k) else 0) - (∑ k, if D.l k = 0 then D.n k else 0) * log s + ∑ k, if D.l k = 0 then 0 else D.n k * lI .power D k s := by
    rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs with hk
    · have : lI .power D k s = s * log (D.r k) - log s := by unfold lI; rw [hk]; exact lg_from0 (r0 k) s0
      rw [this]; ring
    · ring
  -- the time watched
  have sum0 : 0 < ∑ j, if D.a j = 0 then D.e j ^ S else 0 := Finset.sum_pos' (fun j _ => by split_ifs <;> [exact (rpow_pos_of_pos (e0 j) S).le; exact le_rfl]) ⟨j0, Finset.mem_univ j0, by rw [ite_eq_left hj]; exact rpow_pos_of_pos (e0 j0) S⟩
  have wa : log (∑ j, if D.a j = 0 then D.e j ^ S else 0) - log s ≤ lW .power D s := by
    unfold lW lg
    rw [← log_div sum0.ne' s0.ne']
    refine log_le_log (div_pos sum0 s0) ?_
    rw [it_W h (Or.inl s0), Finset.sum_div]
    refine Finset.sum_le_sum fun j _ => ?_
    split_ifs with ha
    · have t : Times 0 (D.e j) := ⟨le_rfl, e0 j⟩
      have p := it_pos (Tm_ne (K := .power) t) (dm_of t (Or.inl s0))
      have := lg_from0 (e0 j) s0
      unfold lg at this
      rw [ha, ← exp_log p, this, exp_sub, exp_log s0, mul_comm, ← rpow_def_of_pos (e0 j)]
      exact div_le_div_of_nonneg_right (rpow_le_rpow_of_exponent_ge (e0 j) (he j) hs) s0.le
    · rw [zero_div]; exact (it_pos (Tm_ne (h.watch j)) (dm_of (h.watch j) (Or.inl s0))).le
  have wa := mul_le_mul_of_nonneg_left wa h.N_pos.le
  -- the terms that are linear in the shape
  have lin : s * (∑ i, D.w i * log (D.x i) + ∑ k, if D.l k = 0 then D.n k * log (D.r k) else 0) ≤ max 0 (S * (∑ i, D.w i * log (D.x i) + ∑ k, if D.l k = 0 then D.n k * log (D.r k) else 0)) := by
    set A := ∑ i, D.w i * log (D.x i) + ∑ k, if D.l k = 0 then D.n k * log (D.r k) else 0
    rcases le_or_gt A 0 with hA | hA
    · exact (mul_nonpos_of_nonneg_of_nonpos s0.le hA).trans (le_max_left _ _)
    · exact (mul_le_mul_of_nonneg_right hs hA.le).trans (le_max_right _ _)
  -- those of the counts from later on are convex
  have cv : ConvexOn ℝ (Icc 0 S) fun t => ∑ k, if D.l k = 0 then 0 else D.n k * lI .power D k t := by
    have : (fun t => ∑ k, if D.l k = 0 then 0 else D.n k * lI .power D k t) = ∑ k, fun t => if D.l k = 0 then 0 else D.n k * lI .power D k t := by funext s; simp
    rw [this]
    refine Finset.sum_induction _ (fun f => ConvexOn ℝ (Icc 0 S) f) (fun f g hf hg => hf.add hg) (convexOn_const _ (convex_Icc 0 S)) fun k _ => ?_
    by_cases hk : D.l k = 0
    · simp only [ite_eq_left hk]; exact convexOn_const _ (convex_Icc 0 S)
    · simp only [ite_eq_right hk]
      exact ((growth_log_convex (z := fun z : ℝ => z) (μ := Tm .power (D.l k) (D.r k))).1.subset (fun s _ => dm_of (h.cell k) (Or.inr fun _ => hk)) (convex_Icc 0 S)).smul (h.n_pos k).le
  have cx := cv.le_max_of_mem_Icc (left_mem_Icc.2 S0.le) (right_mem_Icc.2 S0.le) (show s ∈ Icc 0 S from ⟨s0.le, hs⟩)
  -- the powers of the shape
  have M0 : 0 ≤ ∑ i, D.w i + ∑ k, if D.l k = 0 then 0 else D.n k := add_nonneg (Finset.sum_nonneg fun i _ => (h.w_pos i).le) (Finset.sum_nonneg fun k _ => by split_ifs <;> [exact le_rfl; exact (h.n_pos k).le])
  have pw := mul_le_mul_of_nonneg_left (log_le_log s0 hs) M0
  have eM : ∑ i, D.w i + ∑ k, (if D.l k = 0 then 0 else D.n k) = D.N - ∑ k, if D.l k = 0 then D.n k else 0 := by
    unfold History.N
    have : ∑ k, D.n k = (∑ k, if D.l k = 0 then 0 else D.n k) + ∑ k, if D.l k = 0 then D.n k else 0 := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun k _ => by split_ifs <;> ring
    rw [this]; ring
  have eZ : Zx .power D = ∑ i, D.w i * log (D.x i) := rfl
  unfold prof
  rw [ek, eZ]
  rw [eM] at pw ⊢
  linarith

end Surpyval.GrowthCeilingEnds

#print axioms Surpyval.GrowthCeilingEnds.growth_far_end_cox
#print axioms Surpyval.GrowthCeilingEnds.growth_all_at_once
#print axioms Surpyval.GrowthCeilingEnds.growth_low_shapes
