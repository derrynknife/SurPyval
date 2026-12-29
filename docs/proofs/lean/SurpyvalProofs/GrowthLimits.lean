import SurpyvalProofs.GrowthStretches

/-!
# Growth models: the limits of the profile, and when there is a best curve

Theorem 5 of `docs/proofs/growth.rst` for the models of the table (`MusaOkumoto` is in `GrowthMusa.lean`). Any mix of events, any stretches.

* `growth_highest_iff_limits`: a function on an open interval has a highest value exactly if one of its values is at least as high as both of its limits.
* The far end: `far_falls`, `far_counted`, `far_exact`. The end at 0: `near_late`, `near_from0`, `near_counted`. The other end of `CoxLewis` is the far end of the times seen backwards (`cox_back`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthLimits

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthEnds GrowthExact GrowthShorter GrowthCounted

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-! ## A highest value from the limits -/

/-- **There is a highest value exactly if some value is at least as high as both limits.** `l0` and `l1` are the two ends of the set `S`: what is outside a closed bounded part of `S` is near one of them. -/
theorem growth_highest_iff_limits {S : Set ℝ} {f : ℝ → ℝ} (hc : ContinuousOn f S) {l0 l1 : Filter ℝ} [l0.NeBot] [l1.NeBot] (h0 : ∀ᶠ s in l0, s ∈ S) (h1 : ∀ᶠ s in l1, s ∈ S)
    (ends : ∀ p0 ∈ l0, ∀ p1 ∈ l1, ∃ C ⊆ S, IsCompact C ∧ S ⊆ C ∪ p0 ∪ p1) {L0 L1 : EReal} (t0 : Tendsto (fun s => (f s : EReal)) l0 (𝓝 L0)) (t1 : Tendsto (fun s => (f s : EReal)) l1 (𝓝 L1)) :
    (∃ s ∈ S, ∀ s' ∈ S, f s' ≤ f s) ↔ ∃ s ∈ S, L0 ≤ f s ∧ L1 ≤ f s := by
  constructor
  · rintro ⟨s, hs, hb⟩
    exact ⟨s, hs, le_of_tendsto t0 (h0.mono fun s' h' => EReal.coe_le_coe_iff.2 (hb s' h')), le_of_tendsto t1 (h1.mono fun s' h' => EReal.coe_le_coe_iff.2 (hb s' h'))⟩
  · rintro ⟨s, hs, g0, g1⟩
    by_cases hb : ∃ s' ∈ S, f s < f s'
    · obtain ⟨s', hs', hlt⟩ := hb
      have hlt' : (f s : EReal) < f s' := EReal.coe_lt_coe_iff.2 hlt
      obtain ⟨C, hCS, hC, cov⟩ := ends _ (t0.eventually (gt_mem_nhds (g0.trans_lt hlt'))) _ (t1.eventually (gt_mem_nhds (g1.trans_lt hlt')))
      have inC : ∀ t ∈ S, f s' ≤ f t → t ∈ C := fun t ht hle => by
        rcases cov ht with (h | h) | h
        · exact h
        · exact absurd (EReal.coe_lt_coe_iff.1 (show ((f t : ℝ) : EReal) < f s' from h)) (not_lt.2 hle)
        · exact absurd (EReal.coe_lt_coe_iff.1 (show ((f t : ℝ) : EReal) < f s' from h)) (not_lt.2 hle)
      obtain ⟨m, hm, hmax⟩ := hC.exists_isMaxOn ⟨s', inC s' hs' le_rfl⟩ (hc.mono hCS)
      have top := isMaxOn_iff.1 hmax s' (inC s' hs' le_rfl)
      refine ⟨m, hCS hm, fun t ht => ?_⟩
      by_cases hle : f s' ≤ f t
      · exact isMaxOn_iff.1 hmax t (inC t ht hle)
      · exact (not_le.1 hle).le.trans top
    · push Not at hb
      exact ⟨s, hs, hb⟩

/-- The two ends of the shapes. -/
noncomputable def lowEnd : Kind → Filter ℝ
  | .cox => atBot
  | _ => 𝓝[>] 0

lemma lowEnd_eq (hK : K ≠ .cox) : lowEnd K = 𝓝[>] 0 := by cases K <;> first | rfl | exact absurd rfl hK

instance : (lowEnd K).NeBot := by
  by_cases hK : K = .cox
  · rw [hK]; exact atBot_neBot
  · rw [lowEnd_eq hK]; infer_instance

lemma shapes_low (K : Kind) : ∀ᶠ s in lowEnd K, s ∈ K.shapes := by
  by_cases hK : K = .cox
  · rw [hK]; exact Eventually.of_forall fun _ => trivial
  · rw [lowEnd_eq hK]
    filter_upwards [self_mem_nhdsWithin] with s hs
    cases K <;> first | exact hs | trivial

lemma half_ends : ∀ p0 ∈ 𝓝[>] (0:ℝ), ∀ p1 ∈ (atTop : Filter ℝ), ∃ C ⊆ Ioi (0:ℝ), IsCompact C ∧ Ioi (0:ℝ) ⊆ C ∪ p0 ∪ p1 := by
  intro p0 h0 p1 h1
  obtain ⟨u, hu, hs⟩ := (mem_nhdsGT_iff_exists_Ioo_subset).1 h0
  obtain ⟨v, hv⟩ := mem_atTop_sets.1 h1
  refine ⟨Icc u v, fun s hs' => (show 0 < s from lt_of_lt_of_le hu hs'.1), isCompact_Icc, fun s (hs' : 0 < s) => ?_⟩
  rcases lt_or_ge s u with l | l
  · exact Or.inl (Or.inr (hs ⟨hs', l⟩))
  · rcases le_or_gt s v with g | g
    · exact Or.inl (Or.inl ⟨l, g⟩)
    · exact Or.inr (hv s g.le)

lemma shapes_ends (K : Kind) : ∀ p0 ∈ lowEnd K, ∀ p1 ∈ (atTop : Filter ℝ), ∃ C ⊆ K.shapes, IsCompact C ∧ K.shapes ⊆ C ∪ p0 ∪ p1 := by
  by_cases hK : K = .cox
  · subst hK
    intro p0 h0 p1 h1
    obtain ⟨u, hu⟩ := mem_atBot_sets.1 h0
    obtain ⟨v, hv⟩ := mem_atTop_sets.1 h1
    refine ⟨Icc u v, subset_univ _, isCompact_Icc, fun s _ => ?_⟩
    rcases le_or_gt s u with l | l
    · exact Or.inl (Or.inr (hu s l))
    · rcases le_or_gt s v with g | g
      · exact Or.inl (Or.inl ⟨l.le, g⟩)
      · exact Or.inr (hv s g.le)
  · have e : K.shapes = Ioi 0 := by cases K <;> first | rfl | exact absurd rfl hK
    rw [lowEnd_eq hK, e]; exact half_ends

/-- **Theorem 5** of growth.rst, for the models of the table: there is a best curve exactly if some curve has a `P` that is at least as high as both limits. -/
theorem growth_best_iff_limits (h : D.Legal) (ht : Timed K D) {L0 L1 : EReal} (t0 : Tendsto (fun s => (prof K D s : EReal)) (lowEnd K) (𝓝 L0)) (t1 : Tendsto (fun s => (prof K D s : EReal)) atTop (𝓝 L1)) :
    (∃ A s, BestCurve K D A s) ↔ ∃ s ∈ K.shapes, L0 ≤ prof K D s ∧ L1 ≤ prof K D s := by
  have hc : ContinuousOn (prof K D) K.shapes := fun s hs => (prof_slopes h (Or.inl hs)).1.continuousAt.continuousWithinAt
  rw [← growth_highest_iff_limits hc (shapes_low K) (by filter_upwards [eventually_ge_atTop 1] with s hs using shapes_up hs) (shapes_ends K) t0 t1]
  constructor
  · rintro ⟨A, s, hb⟩
    obtain ⟨hs, -, top⟩ := (growth_best_iff h ht).1 hb
    exact ⟨s, hs, top⟩
  · rintro ⟨s, hs, top⟩
    exact ⟨_, s, (growth_best_iff h ht).2 ⟨hs, rfl, top⟩⟩

/-! ## The far end -/

/-- **Theorem 5**: if some event misses the instant of the greatest `z`, `P` goes to minus infinity. -/
theorem far_falls (h : D.Legal) (hd : 0 < miss K D h) : Tendsto (prof K D) atTop atBot := by
  have t := slope_far (K := K) h
  obtain ⟨s0, h1⟩ := eventually_atTop.1 (t.eventually (gt_mem_nhds (show -miss K D h < -miss K D h / 2 by linarith)))
  obtain ⟨q, q0, q1⟩ : ∃ q, s0 ≤ q ∧ 1 ≤ q := ⟨max s0 1, le_max_left _ _, le_max_right _ _⟩
  have line : AntitoneOn (fun s => prof K D s + miss K D h / 2 * s) (Ici q) := by
    have m : ∀ s ∈ Ici q, s ∈ K.shapes := fun s hs => shapes_up (show 1 ≤ s from q1.trans hs)
    have d := fun s (hs : s ∈ Ici q) => (prof_slopes h (Or.inl (m s hs))).1.add ((hasDerivAt_id s).const_mul (miss K D h / 2))
    refine antitoneOn_of_deriv_nonpos (convex_Ici _) (fun s hs => (d s hs).continuousAt.continuousWithinAt) (fun s hs => (d s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => ?_
    have e : deriv (fun s => prof K D s + miss K D h / 2 * s) s = slopeP K D s + miss K D h / 2 * 1 := (d s (interior_subset hs)).deriv
    rw [e]; have := h1 s (q0.trans (interior_subset hs)); linarith
  have lim : Tendsto (fun s : ℝ => prof K D q + miss K D h / 2 * q + -(miss K D h / 2) * s) atTop atBot :=
    tendsto_atBot_add_const_left atTop _ (tendsto_id.const_mul_atTop_of_neg (by linarith))
  refine tendsto_atBot_mono' _ ?_ lim
  filter_upwards [eventually_ge_atTop q] with s hs
  have := line (mem_Ici.2 le_rfl) (mem_Ici.2 hs) hs
  simp only at this; linarith

/-- What lies below `c` has a share that goes to 0, if there is something above. -/
lemma share_far {μ : Measure ℝ} (hμ : μ ≠ 0) (hd : Ici (1:ℝ) ⊆ Dm (fun z => z) μ) {zs c : ℝ} (hc : c < zs) (hle : ∀ᵐ z ∂μ, z ≤ zs) (hsup : ∀ c < zs, μ {z | c < z} ≠ 0) :
    Tendsto (fun s => (∫ z in Iic c, exp (s * z) ∂μ) / it (fun z => z) μ s) atTop (𝓝 0) := by
  have m := growth_mean_far hμ hd hle hsup
  have m2 : Tendsto (fun s => (zs - mn (fun z => z) μ s) / (zs - c)) atTop (𝓝 0) := by
    have := (m.const_sub zs).div_const (zs - c); simpa using this
  refine squeeze_zero' ?_ ?_ m2
  · filter_upwards [eventually_ge_atTop 1] with s hs
    exact div_nonneg (integral_nonneg fun _ => (exp_pos _).le) (it_pos hμ (hd hs)).le
  · filter_upwards [eventually_ge_atTop 1] with s hs
    have p := it_pos hμ (hd hs)
    have j := fun n => integrable_pow_mul_exp_of_mem_interior_integrableExpSet (hd hs) n
    have j0 : Integrable (fun z => exp (s * z)) μ := by simpa using j 0
    have j1 : Integrable (fun z => z * exp (s * z)) μ := by simpa using j 1
    have hzc : 0 < zs - c := by linarith
    rw [div_le_div_iff₀ p hzc]
    have e : (zs - mn (fun z => z) μ s) * it (fun z => z) μ s = ∫ z, (zs - z) * exp (s * z) ∂μ := by
      have : mn (fun z => z) μ s * it (fun z => z) μ s = ∫ z, z * exp (s * z) ∂μ := div_mul_cancel₀ _ p.ne'
      rw [sub_mul, this, it, ← integral_const_mul, ← integral_sub (j0.const_mul _) j1]
      congr 1; funext z; ring
    have i : Integrable (fun z => (zs - z) * exp (s * z)) μ := ((j0.const_mul zs).sub j1).congr (Eventually.of_forall fun z => by simp only [Pi.sub_apply]; ring)
    rw [e, mul_comm, ← integral_const_mul]
    calc ∫ z in Iic c, (zs - c) * exp (s * z) ∂μ ≤ ∫ z in Iic c, (zs - z) * exp (s * z) ∂μ :=
          setIntegral_mono_on (j0.integrableOn.const_mul _) i.integrableOn measurableSet_Iic fun z hz => mul_le_mul_of_nonneg_right (by have : z ≤ c := hz; linarith) (exp_pos _).le
      _ ≤ _ := setIntegral_le_integral i (by filter_upwards [hle] with z hz using mul_nonneg (by linarith) (exp_pos _).le)

lemma up_dm {l r : ℝ} (h : Times l r) : Ici (1:ℝ) ⊆ Dm (fun z => z) (Tm K l r) := fun _ hs => dm_of h (Or.inl (shapes_up hs))

lemma it_split {l r s : ℝ} (h : Times l r) (hs : 1 ≤ s) (c : ℝ) : it (fun z => z) (Tm K l r) s = (∫ z in Iic c, exp (s * z) ∂(Tm K l r)) + ∫ z in Ioi c, exp (s * z) ∂(Tm K l r) := by
  have j : Integrable (fun z => exp (s * z)) (Tm K l r) := by simpa using integrable_pow_mul_exp_of_mem_interior_integrableExpSet (up_dm h hs) 0
  have := integral_add_compl (s := Iic c) measurableSet_Iic j
  rw [compl_Iic] at this
  exact this.symm

/-- Two times that reach as far in `z` have the same integral far out, but for a share that goes to 0. -/
lemma same_top {l r l' r' : ℝ} (h : Times l r) (h' : Times l' r') (e : (span K l r).hi = (span K l' r').hi) : Tendsto (fun s => it (fun z => z) (Tm K l r) s / it (fun z => z) (Tm K l' r') s) atTop (𝓝 1) := by
  -- a place above both starts
  obtain ⟨c, hc, g1, g2⟩ : ∃ c < (span K l r).hi, (∀ p ∈ (span K l r).lo, p ≤ c) ∧ ∀ p ∈ (span K l' r').lo, p ≤ c := by
    have o1 := (span_ok (K := K) h).1
    have o2 := (span_ok (K := K) h').1
    rcases e1 : (span K l r).lo with _ | p <;> rcases e2 : (span K l' r').lo with _ | p'
    · exact ⟨_, sub_one_lt _, by simp, by simp⟩
    · exact ⟨p', by rw [e]; exact o2 p' e2, by simp, by simp⟩
    · exact ⟨p, o1 p e1, by simp, by simp⟩
    · exact ⟨max p p', max_lt (o1 p e1) (by rw [e]; exact o2 p' e2), by simp, by simp⟩
  have tail : ∀ s, ∫ z in Ioi c, exp (s * z) ∂(Tm K l r) = ∫ z in Ioi c, exp (s * z) ∂(Tm K l' r') := fun s => by
    have : (Tm K l r).restrict (Ioi c) = (Tm K l' r').restrict (Ioi c) := by
      unfold Tm
      rw [restrict_withDensity measurableSet_Ioi, restrict_withDensity measurableSet_Ioi, Measure.restrict_restrict measurableSet_Ioi, Measure.restrict_restrict measurableSet_Ioi]
      have : Ioi c ∩ (span K l r).set = Ioi c ∩ (span K l' r').set := by
        ext z
        refine and_congr_right fun hz => ?_
        have hz : c < z := hz
        unfold Span.set
        split <;> split
        · rw [e]
        · next p' e2 => exact ⟨fun h => ⟨(g2 p' e2).trans_lt hz, by rw [← e]; exact h⟩, fun h => by rw [e]; exact h.2⟩
        · next p e1 _ _ => exact ⟨fun h => by rw [← e]; exact h.2, fun h => ⟨(g1 p e1).trans_lt hz, by rw [e]; exact h⟩⟩
        · next p e1 _ p' e2 => exact ⟨fun h => ⟨(g2 p' e2).trans_lt hz, by rw [← e]; exact h.2⟩, fun h => ⟨(g1 p e1).trans_lt hz, by rw [e]; exact h.2⟩⟩
      rw [this]
    rw [this]
  have a := share_far (Tm_ne (K := K) h) (up_dm h) hc (Tm_top h).1 (Tm_top h).2
  have b := share_far (Tm_ne (K := K) h') (up_dm h') (by rw [← e]; exact hc) (Tm_top h').1 (Tm_top h').2
  have := (b.const_sub 1).div (a.const_sub 1) (by norm_num)
  refine (this.congr' ?_).trans (by norm_num)
  filter_upwards [eventually_ge_atTop 1, a.eventually (gt_mem_nhds (show (0:ℝ) < 1 by norm_num))] with s hs hlt
  have p1 := it_pos (Tm_ne (K := K) h) (up_dm h hs)
  have p2 := it_pos (Tm_ne (K := K) h') (up_dm h' hs)
  have e1 := it_split (K := K) h hs c
  have e2 := it_split (K := K) h' hs c
  rw [← tail] at e2
  rw [div_lt_one p1] at hlt
  simp only [Pi.div_apply]
  rw [one_sub_div p1.ne', one_sub_div p2.ne', show it (fun z => z) (Tm K l r) s - ∫ z in Iic c, exp (s * z) ∂(Tm K l r) = ∫ z in Ioi c, exp (s * z) ∂(Tm K l r) by linarith,
    show it (fun z => z) (Tm K l' r') s - ∫ z in Iic c, exp (s * z) ∂(Tm K l' r') = ∫ z in Ioi c, exp (s * z) ∂(Tm K l r) by linarith]
  have p3 : 0 < ∫ z in Ioi c, exp (s * z) ∂(Tm K l r) := by linarith
  field_simp

/-- One that does not reach as far has a share that goes to 0. -/
lemma lower_top {l r l' r' : ℝ} (h : Times l r) (h' : Times l' r') (e : (span K l r).hi < (span K l' r').hi) : Tendsto (fun s => it (fun z => z) (Tm K l r) s / it (fun z => z) (Tm K l' r') s) atTop (𝓝 0) := by
  obtain ⟨c, h1, h2⟩ := exists_between e
  set q := (span K l r).hi
  have j : ∀ {l r : ℝ} (_ : Times l r) {s : ℝ}, 1 ≤ s → Integrable (fun z => exp (s * z)) (Tm K l r) := fun h s hs => by simpa using integrable_pow_mul_exp_of_mem_interior_integrableExpSet (up_dm (K := K) h hs) 0
  set t := ∫ z in Ioi c, exp (1 * z) ∂(Tm K l' r') with ht
  have t0 : 0 < t := by
    rw [ht, setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun z => (exp_pos _).le) (j h' le_rfl).integrableOn]
    have : Function.support (fun z : ℝ => exp (1 * z)) = univ := eq_univ_of_forall fun z => (exp_pos _).ne'
    rw [this, univ_inter]; exact pos_iff_ne_zero.2 ((Tm_top h').2 c h2)
  have lim : Tendsto (fun s : ℝ => it (fun z => z) (Tm K l r) 1 / t * exp ((s - 1) * (q - c))) atTop (𝓝 0) := by
    have : Tendsto (fun s : ℝ => (s - 1) * (q - c)) atTop atBot := (tendsto_atTop_add_const_right _ (-1) tendsto_id).atTop_mul_const_of_neg (by linarith)
    simpa using (tendsto_exp_atBot.comp this).const_mul (it (fun z => z) (Tm K l r) 1 / t)
  refine squeeze_zero' ?_ ?_ lim
  · filter_upwards [eventually_ge_atTop 1] with s hs
    exact div_nonneg (it_pos (Tm_ne h) (up_dm h hs)).le (it_pos (Tm_ne h') (up_dm h' hs)).le
  · filter_upwards [eventually_ge_atTop 1] with s hs
    have a : it (fun z => z) (Tm K l r) s ≤ exp ((s - 1) * q) * it (fun z => z) (Tm K l r) 1 := by
      unfold it; rw [← integral_const_mul]
      refine integral_mono_ae (j h hs) ((j h le_rfl).const_mul _) ?_
      filter_upwards [(Tm_top h).1] with z hz
      rw [← exp_add, exp_le_exp]; nlinarith [mul_le_mul_of_nonneg_left hz (sub_nonneg.2 hs)]
    have b : exp ((s - 1) * c) * t ≤ it (fun z => z) (Tm K l' r') s := by
      rw [ht, ← integral_const_mul]
      refine (setIntegral_mono_on ((j h' le_rfl).integrableOn.const_mul _) (j h' hs).integrableOn measurableSet_Ioi fun z hz => ?_).trans (setIntegral_le_integral (j h' hs) (Eventually.of_forall fun z => (exp_pos _).le))
      have hz : c < z := hz
      rw [← exp_add, exp_le_exp]; nlinarith [mul_le_mul_of_nonneg_left hz.le (sub_nonneg.2 hs)]
    have p2 := it_pos (Tm_ne (K := K) h') (up_dm h' hs)
    have p1 := it_pos (Tm_ne (K := K) h) (up_dm h (mem_Ici.2 le_rfl))
    calc _ ≤ (exp ((s - 1) * q) * it (fun z => z) (Tm K l r) 1) / (exp ((s - 1) * c) * t) := div_le_div₀ (by positivity) a (by positivity) b
      _ = _ := by rw [show (s - 1) * (q - c) = (s - 1) * q - (s - 1) * c by ring, exp_sub]; field_simp

/-- How many systems were watched at the instant of the greatest `z`. -/
noncomputable def atTopJ (K : Kind) (D : History ι κ σ) (h : D.Legal) : ℕ := (Finset.univ.filter fun j => (span K (D.a j) (D.e j)).hi = top K D h).card

lemma top_reached (h : D.Legal) : ∃ j, (span K (D.a j) (D.e j)).hi = top K D h := by
  obtain ⟨j, -, hj⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty_iff.2 h.someW) fun j => (span K (D.a j) (D.e j)).hi
  exact ⟨j, hj.symm⟩

lemma atTopJ_pos (h : D.Legal) : 0 < atTopJ K D h := by
  obtain ⟨j, hj⟩ := top_reached (K := K) h
  exact Finset.card_pos.2 ⟨j, by simp [hj]⟩

/-- What the counts and the time watched come to, with the integral of one stretch that reaches the greatest `z` taken away from each log. -/
lemma far_common (h : D.Legal) (hk : ∀ k, (span K (D.l k) (D.r k)).hi = top K D h) {j0 : σ} (hj : (span K (D.a j0) (D.e j0)).hi = top K D h) :
    Tendsto (fun s => ∑ k, D.n k * (lI K D k s - lg (fun z => z) (Tm K (D.a j0) (D.e j0)) s) - D.N * (lW K D s - lg (fun z => z) (Tm K (D.a j0) (D.e j0)) s)) atTop (𝓝 (-(D.N * log (atTopJ K D h)))) := by
  classical
  have p0 : ∀ {s : ℝ}, 1 ≤ s → 0 < it (fun z => z) (Tm K (D.a j0) (D.e j0)) s := fun hs => it_pos (Tm_ne (h.watch j0)) (up_dm (h.watch j0) hs)
  have a : ∀ k, Tendsto (fun s => lI K D k s - lg (fun z => z) (Tm K (D.a j0) (D.e j0)) s) atTop (𝓝 0) := fun k => by
    have t := (same_top (K := K) (h.cell k) (h.watch j0) ((hk k).trans hj.symm)).log one_ne_zero
    rw [log_one] at t
    refine t.congr' ?_
    filter_upwards [eventually_ge_atTop 1] with s hs
    exact log_div (it_pos (Tm_ne (h.cell k)) (up_dm (h.cell k) hs)).ne' (p0 hs).ne'
  have J0 : (0:ℝ) < atTopJ K D h := by exact_mod_cast atTopJ_pos h
  have b : Tendsto (fun s => lW K D s - lg (fun z => z) (Tm K (D.a j0) (D.e j0)) s) atTop (𝓝 (log (atTopJ K D h))) := by
    have each : ∀ j, Tendsto (fun s => it (fun z => z) (Tm K (D.a j) (D.e j)) s / it (fun z => z) (Tm K (D.a j0) (D.e j0)) s) atTop (𝓝 (if (span K (D.a j) (D.e j)).hi = top K D h then 1 else 0)) := fun j => by
      split_ifs with e
      · exact same_top (h.watch j) (h.watch j0) (e.trans hj.symm)
      · refine lower_top (h.watch j) (h.watch j0) ?_
        rw [hj]; exact lt_of_le_of_ne (Finset.le_sup' (fun j => (span K (D.a j) (D.e j)).hi) (Finset.mem_univ j)) e
    have s1 := tendsto_finsetSum Finset.univ fun j _ => each j
    rw [Finset.sum_boole] at s1
    refine (s1.log J0.ne').congr' ?_
    filter_upwards [eventually_ge_atTop 1] with s hs
    rw [← Finset.sum_div, ← it_W h (Or.inl (shapes_up hs))]
    exact log_div (it_pos (Wm_ne h) (dm_W h (Or.inl (shapes_up hs)))).ne' (p0 hs).ne'
  have := (tendsto_finsetSum Finset.univ fun k _ => (a k).const_mul (D.n k)).sub (b.const_mul D.N)
  refine this.trans (le_of_eq ?_)
  simp

/-- **Theorem 5**: if every event was counted, each in an interval that reaches the instant of the greatest `z`, `P` goes to `-N log J`, `J` the systems that were watched at that instant. -/
theorem far_counted [IsEmpty ι] (h : D.Legal) (hk : ∀ k, (span K (D.l k) (D.r k)).hi = top K D h) : Tendsto (prof K D) atTop (𝓝 (-(D.N * log (atTopJ K D h)))) := by
  obtain ⟨j0, hj⟩ := top_reached (K := K) h
  refine (far_common h hk hj).congr fun s => ?_
  have eN : D.N = ∑ k, D.n k := by unfold History.N; rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty, zero_add]
  unfold prof Zx
  rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty]
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  rw [← eN]; ring

/-- The integral of the rate near the greatest `z` that has a weight. -/
lemma sharp {l r : ℝ} (h : Times l r) (hr : 0 < rho K (span K l r).hi) : Tendsto (fun s => log s + (lg (fun z => z) (Tm K l r) s - s * (span K l r).hi)) atTop (𝓝 (log (rho K (span K l r).hi))) := by
  set q := (span K l r).hi with hq
  -- `s e^(-s q) ∫` goes to the weight
  have key : Tendsto (fun s => s * exp (-(s * q)) * it (fun z => z) (Tm K l r) s) atTop (𝓝 (rho K q)) := by
    have inv : Tendsto (fun s : ℝ => 1 / s) atTop (𝓝 0) := by simpa using tendsto_inv_atTop_zero (𝕜 := ℝ)
    have dec : ∀ p < q, Tendsto (fun s : ℝ => exp (-(s * (q - p)))) atTop (𝓝 0) := fun p hp => tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const (by linarith)))
    have ok := (span_ok (K := K) h).1
    have form : ∀ s, it (fun z => z) (Tm K l r) s = ∫ z in (span K l r).set, rho K z * exp (s * z) := fun s => integral_Tm h _
    by_cases hy : K = .yamada
    · subst hy
      have pq : -r < q := by rw [hq]; simp only [span]; linarith [h.2]
      have cl : ∀ s : ℝ, 0 < s → s * exp (-(s * q)) * it (fun z => z) (Tm .yamada l r) s = (-q + 1 / s) - (r + 1 / s) * exp (-(s * (q - -r))) := fun s hs => by
        rw [form]
        have e1 : ∫ z in (span .yamada l r).set, rho .yamada z * exp (s * z) = ∫ z in (-r)..q, -z * exp (s * z) := by
          rw [intervalIntegral.integral_of_le pq.le, integral_Ioc_eq_integral_Ioo]; rfl
        have d : ∀ z ∈ uIcc (-r) q, HasDerivAt (fun z => (-z / s + 1 / s ^ 2) * exp (s * z)) (-z * exp (s * z)) z := fun z _ => by
          refine (((((hasDerivAt_id z).neg).div_const s).add_const (1 / s ^ 2)).mul (((hasDerivAt_id z).const_mul s).exp)).congr_deriv ?_
          simp only [id, Pi.neg_apply]; field_simp; ring
        rw [e1, intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]
        have a1 : exp (-(s * q)) * exp (s * q) = 1 := by rw [← exp_add]; simp
        have a2 : exp (-(s * q)) * exp (s * -r) = exp (-(s * (q - -r))) := by rw [← exp_add]; congr 1; ring
        rw [← a2]
        have : s * exp (-(s * q)) * ((-q / s + 1 / s ^ 2) * exp (s * q) - (- -r / s + 1 / s ^ 2) * exp (s * -r)) = (exp (-(s * q)) * exp (s * q)) * (-q + 1 / s) - (r + 1 / s) * (exp (-(s * q)) * exp (s * -r)) := by field_simp
        rw [this, a1]; ring
      have := ((inv.const_add (-q)).sub ((inv.const_add r).mul (dec (-r) pq)))
      refine (this.congr' ?_).trans (by simp [rho])
      filter_upwards [eventually_gt_atTop 0] with s hs using (cl s hs).symm
    · have r1 : ∀ z, rho K z = 1 := fun z => by cases K <;> first | rfl | exact absurd rfl hy
      rw [r1]
      simp only [r1, one_mul] at form
      rcases eL : (span K l r).lo with _ | p
      · refine tendsto_const_nhds.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with s hs
        have eS : (span K l r).set = Iio q := by unfold Span.set; rw [eL]
        rw [form, eS, ← integral_Iic_eq_integral_Iio, integral_exp_mul_Iic hs, exp_neg]
        have := (exp_pos (s * q)).ne'
        field_simp
      · have pq := ok p eL
        have := (dec p pq).const_sub 1
        refine (this.congr' ?_).trans (by simp)
        filter_upwards [eventually_gt_atTop 0] with s hs
        have eS : (span K l r).set = Ioo p q := by unfold Span.set; rw [eL]
        have d : ∀ z ∈ uIcc p q, HasDerivAt (fun z => exp (s * z) / s) (exp (s * z)) z := fun z _ => by
          refine ((((hasDerivAt_id z).const_mul s).exp).div_const s).congr_deriv ?_
          simp only [id]; field_simp
        rw [form, eS, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le pq.le, intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]
        have a1 : exp (-(s * q)) * exp (s * q) = 1 := by rw [← exp_add]; simp
        have a2 : exp (-(s * q)) * exp (s * p) = exp (-(s * (q - p))) := by rw [← exp_add]; congr 1; ring
        rw [← a2]
        have : s * exp (-(s * q)) * (exp (s * q) / s - exp (s * p) / s) = exp (-(s * q)) * exp (s * q) - exp (-(s * q)) * exp (s * p) := by field_simp
        rw [this, a1]
  refine (key.log hr.ne').congr' ?_
  filter_upwards [eventually_ge_atTop 1] with s hs
  have p := it_pos (Tm_ne (K := K) h) (up_dm h hs)
  have s0 : 0 < s := by linarith
  rw [log_mul (by positivity) p.ne', log_mul s0.ne' (exp_pos _).ne', log_exp]
  show _ = log s + (log _ - s * q); ring

/-- **Theorem 5**: if no event misses the instant of the greatest `z` and `m ≥ 1` failures have it for their time, `P` goes to infinity as `m log s`, and there is no best curve. -/
theorem far_exact [Nonempty ι] (h : D.Legal) (ht : Timed K D) (hd : miss K D h = 0) :
    (∃ C, Tendsto (fun s => prof K D s - (∑ i, D.w i) * log s) atTop (𝓝 C)) ∧ Tendsto (prof K D) atTop atTop ∧ ¬∃ A s, BestCurve K D A s := by
  have hx : ∀ i, K.z (D.x i) = top K D h := fun i => le_antisymm (x_le_top h ht i) (not_lt.1 fun hlt => by have := (miss_pos_iff h ht).2 (Or.inl ⟨i, hlt⟩); linarith)
  have hk : ∀ k, (span K (D.l k) (D.r k)).hi = top K D h := fun k => le_antisymm (k_le_top h k) (not_lt.1 fun hlt => by have := (miss_pos_iff h ht).2 (Or.inr ⟨k, hlt⟩); linarith)
  obtain ⟨i0⟩ := ‹Nonempty ι›
  obtain ⟨j0, hj⟩ := top_reached (K := K) h
  have r0 : 0 < rho K (span K (D.a j0) (D.e j0)).hi := by
    rw [hj, ← hx i0]
    have := ht i0
    cases K <;> simp only [rho, zero_lt_one, Kind.z, neg_neg]
    simpa using this
  have m0 : 0 < ∑ i, D.w i := Finset.sum_pos (fun i _ => h.w_pos i) ⟨i0, Finset.mem_univ i0⟩
  have a := ((sharp (h.watch j0) r0).const_mul (∑ i, D.w i)).const_sub 0
  have t := a.add (far_common h hk hj)
  have t' : Tendsto (fun s => prof K D s - (∑ i, D.w i) * log s) atTop (𝓝 _) := t.congr fun s => by
    unfold prof Zx
    simp only [hx, hj, ← Finset.sum_mul, mul_sub, Finset.sum_sub_distrib]
    unfold History.N; ring
  have up : Tendsto (prof K D) atTop atTop := by
    have := t'.add_atTop (tendsto_log_atTop.const_mul_atTop m0)
    exact this.congr fun s => by ring
  refine ⟨⟨_, t'⟩, up, ?_⟩
  rintro ⟨A, s, hb⟩
  obtain ⟨-, -, top⟩ := (growth_best_iff h ht).1 hb
  obtain ⟨s', h1, h2⟩ := ((up.eventually_gt_atTop (prof K D s)).and (eventually_ge_atTop 1)).exists
  exact absurd (top s' (shapes_up h2)) (not_le.2 h1)

end Surpyval.GrowthLimits
