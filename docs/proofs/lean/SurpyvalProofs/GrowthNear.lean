import SurpyvalProofs.GrowthLimits

/-!
# Growth models: the limits of the profile at the lower end

The rest of Theorem 5 of `docs/proofs/growth.rst` for the models of the table: the shape going to 0 (`near_late`, `near_from0`, `near_counted`), and to minus infinity for `CoxLewis`, which is the far end of the times seen backwards (`cox_low_falls`, `cox_low_counted`, `cox_low_exact`). `growth_exists_enough` is the remark after its proof.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthNear

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthEnds GrowthExact GrowthShorter GrowthCounted GrowthLimits

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-! ## The shape going to 0 -/

/-- **Theorem 5**: as the shape goes to 0 `P` goes to its value at the limiting rate `h`: with `rest` added, the log-likelihood of the best multiple of `h`. -/
theorem near_late (h : D.Legal) (ht : Timed K D) (hl : Late K D) : Tendsto (prof K D) (𝓝[>] 0) (𝓝 (prof K D 0)) ∧ (∀ A, 0 < A → growthLik D K.h A ≤ prof K D 0 + rest K D) ∧ growthLik D K.h (bestScale K D 0) = prof K D 0 + rest K D :=
  ⟨(growth_slope_near h hl).2, fun _ hA => (prof_zero h ht hl hA).1, (prof_zero h ht hl one_pos).2⟩

/-- **Theorem 5**: for a power law with a system watched from the time 0 and an event not counted from it, to minus infinity. -/
theorem near_from0 (h : D.Legal) (ha : ∃ j, D.a j = 0) (hn : NotFrom0 D) : Tendsto (prof .power D) (𝓝[>] 0) atBot := by
  obtain ⟨j, hj⟩ := ha; exact prof_down h hj hn

open Classical in
/-- How many systems were watched from the time 0. -/
noncomputable def from0J (D : History ι κ σ) : ℕ := (Finset.univ.filter fun j => D.a j = 0).card

/-- **Theorem 5**: for a power law with every event counted from the time 0, to `-N log J`, `J` the systems watched from 0. -/
theorem near_counted [IsEmpty ι] (h : D.Legal) (hl : ∀ k, D.l k = 0) : Tendsto (prof .power D) (𝓝[>] 0) (𝓝 (-(D.N * log (from0J D)))) := by
  classical
  have e0 := fun j => (h.a_nonneg j).trans_lt (h.a_lt j)
  have r0 := fun k => (h.l_nonneg k).trans_lt (h.l_lt k)
  have eN : D.N = ∑ k, D.n k := by unfold History.N; rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty, zero_add]
  have J0 : 0 < from0J D := by
    obtain ⟨i | k⟩ := h.some_event
    · exact isEmptyElim i
    · obtain ⟨j, h1, -⟩ := h.k_in k
      rw [hl] at h1
      exact Finset.card_pos.2 ⟨j, by simp [le_antisymm h1 (h.a_nonneg j)]⟩
  have J1 : (0:ℝ) < from0J D := by exact_mod_cast J0
  have ts : Tendsto (fun s : ℝ => s) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  -- each stretch, times `s`
  have each : ∀ j, Tendsto (fun s => s * it (fun z => z) (Tm .power (D.a j) (D.e j)) s) (𝓝[>] 0) (𝓝 (if D.a j = 0 then 1 else 0)) := fun j => by
    split_ifs with hj
    · have : Tendsto (fun s : ℝ => exp (s * log (D.e j))) (𝓝[>] 0) (𝓝 1) := by
        have := (ts.mul_const (log (D.e j))).rexp; simpa using this
      refine this.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with s hs
      have hs : 0 < s := hs
      have t : Times 0 (D.e j) := ⟨le_rfl, e0 j⟩
      have p := it_pos (Tm_ne (K := .power) t) (dm_of t (Or.inl hs))
      have := lg_from0 (e0 j) hs
      unfold lg at this
      rw [hj, ← exp_log p, this, exp_sub, exp_log hs]; field_simp
    · have c : ContinuousAt (it (fun z => z) (Tm .power (D.a j) (D.e j))) 0 := by
        have d := dm_of (K := .power) (s := 0) (h.watch j) (Or.inr fun _ => hj)
        exact (ProbabilityTheory.hasDerivAt_mgf d).continuousAt
      have := ts.mul (c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi (0:ℝ))))
      rwa [zero_mul] at this
  have sW := tendsto_finsetSum Finset.univ fun j _ => each j
  rw [Finset.sum_boole] at sW
  have lim := (tendsto_finsetSum Finset.univ fun k _ => (ts.mul_const (log (D.r k))).const_mul (D.n k)).sub ((sW.log J1.ne').const_mul D.N)
  refine (lim.congr' ?_).trans (le_of_eq (by simp [from0J]))
  filter_upwards [self_mem_nhdsWithin] with s hs
  have hs : 0 < s := hs
  have ek : ∀ k, lI .power D k s = s * log (D.r k) - log s := fun k => by unfold lI; rw [hl]; exact lg_from0 (r0 k) hs
  have pW := it_pos (Wm_ne (K := .power) h) (dm_W h (Or.inl hs))
  have eW : log (∑ j, s * it (fun z => z) (Tm .power (D.a j) (D.e j)) s) = log s + lW .power D s := by
    rw [← Finset.mul_sum, ← it_W h (Or.inl hs), log_mul hs.ne' pW.ne']; rfl
  rw [eW]
  unfold prof Zx
  rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty]
  simp only [ek, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  rw [← eN]; ring

/-! ## `CoxLewis` backwards -/

/-- The history seen backwards from the time `T`. -/
def back (D : History ι κ σ) (T : ℝ) : History ι κ σ where
  x i := T - D.x i
  w := D.w
  l k := T - D.r k
  r k := T - D.l k
  n := D.n
  a j := T - D.e j
  e j := T - D.a j

lemma back_legal (h : D.Legal) {T : ℝ} (hT : ∀ j, D.e j ≤ T) : (back D T).Legal where
  w_pos := h.w_pos
  n_pos := h.n_pos
  l_nonneg k := by obtain ⟨j, -, h2⟩ := h.k_in k; have := hT j; show 0 ≤ T - D.r k; linarith
  l_lt k := by have := h.l_lt k; show T - D.r k < T - D.l k; linarith
  a_nonneg j := by have := hT j; show 0 ≤ T - D.e j; linarith
  a_lt j := by have := h.a_lt j; show T - D.e j < T - D.a j; linarith
  x_in i := by obtain ⟨j, h1, h2⟩ := h.x_in i; exact ⟨j, by show T - D.e j ≤ T - D.x i; linarith, by show T - D.x i ≤ T - D.a j; linarith⟩
  k_in k := by obtain ⟨j, h1, h2⟩ := h.k_in k; exact ⟨j, by show T - D.e j ≤ T - D.r k; linarith, by show T - D.l k ≤ T - D.a j; linarith⟩
  some_event := h.some_event

/-- **Backwards the shape has the other sign.** -/
theorem cox_back (h : D.Legal) {T : ℝ} (hT : ∀ j, D.e j ≤ T) (s : ℝ) : prof .cox (back D T) s = prof .cox D (-s) := by
  have h' := back_legal h hT
  have ab : ∀ s : ℝ, s ∈ Kind.cox.shapes := fun _ => trivial
  have e : ∀ {l r : ℝ}, Times l r → Times (T - r) (T - l) → it (fun z => z) (Tm .cox (T - r) (T - l)) s = exp (s * T) * it (fun z => z) (Tm .cox l r) (-s) := fun {l r} h1 h2 => by
    rw [← rate_span h2 (Or.inl (ab _)), ← rate_span h1 (Or.inl (ab _)), ← intervalIntegral.integral_comp_sub_left, ← intervalIntegral.integral_const_mul]
    congr 1; funext t
    simp only [Kind.rate, Kind.h, Kind.z, one_mul]; rw [← exp_add]; congr 1; ring
  have ek : ∀ k, lI .cox (back D T) k s = s * T + lI .cox D k (-s) := fun k => by
    unfold lI lg
    rw [show it (fun z => z) (Tm .cox ((back D T).l k) ((back D T).r k)) s = _ from e (h.cell k) (h'.cell k), log_mul (exp_pos _).ne' (it_pos (Tm_ne (h.cell k)) (dm_of (h.cell k) (Or.inl (ab _)))).ne', log_exp]
  have eW : lW .cox (back D T) s = s * T + lW .cox D (-s) := by
    unfold lW lg
    rw [it_W h' (Or.inl (ab _)), Finset.sum_congr rfl fun j _ => (show it (fun z => z) (Tm .cox ((back D T).a j) ((back D T).e j)) s = _ from e (h.watch j) (h'.watch j)), ← Finset.mul_sum, ← it_W h (Or.inl (ab _)),
      log_mul (exp_pos _).ne' (it_pos (Wm_ne h) (dm_W h (Or.inl (ab _)))).ne', log_exp]
  unfold prof
  have eZ : Zx .cox (back D T) = (∑ i, D.w i) * T - Zx .cox D := by
    unfold Zx; rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by show D.w i * (T - D.x i) = D.w i * T - D.w i * D.x i; ring
  have eN : (back D T).N = D.N := rfl
  rw [eW, eZ, eN]
  simp only [ek, show (back D T).n = D.n from rfl, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
  unfold History.N; ring

lemma last_exists (D : History ι κ σ) : ∃ T, ∀ j, D.e j ≤ T := ⟨∑ j, |D.e j|, fun j => (le_abs_self _).trans (Finset.single_le_sum (f := fun j => |D.e j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j))⟩

lemma back_last (T : ℝ) : NotLast (back D T) ↔ NotFirst D := by
  unfold NotLast NotFirst
  refine or_congr (exists₂_congr fun i j => ?_) (exists₂_congr fun k j => ?_)
  · show T - D.x i < T - D.a j ↔ _; constructor <;> intro <;> linarith
  · show T - D.l k < T - D.a j ↔ _; constructor <;> intro <;> linarith

lemma low_flip {T : ℝ} (h : D.Legal) (hT : ∀ j, D.e j ≤ T) {l : Filter ℝ} (t : Tendsto (prof .cox (back D T)) atTop l) : Tendsto (prof .cox D) atBot l :=
  (t.comp tendsto_neg_atBot_atTop).congr fun s => by rw [Function.comp, cox_back h hT, neg_neg]

/-- **Theorem 5**, `CoxLewis` at minus infinity: if some event does not reach the first instant, `P` goes to minus infinity. -/
theorem cox_low_falls (h : D.Legal) (hn : NotFirst D) : Tendsto (prof .cox D) atBot atBot := by
  obtain ⟨T, hT⟩ := last_exists D
  have h' := back_legal h hT
  exact low_flip h hT (far_falls h' ((miss_times h' fun _ => Or.inr (Or.inr rfl)).2 ((back_last T).2 hn)))

open Classical in
/-- How many systems were watched at the first instant. -/
noncomputable def firstJ (D : History ι κ σ) : ℕ := (Finset.univ.filter fun j => ∀ j', D.a j ≤ D.a j').card

/-- **Theorem 5**, `CoxLewis` at minus infinity: if every event was counted, each in an interval that begins at the first instant, `P` goes to `-N log J`, `J` the systems that were watched at that instant. -/
theorem cox_low_counted [IsEmpty ι] (h : D.Legal) (hn : ¬NotFirst D) : Tendsto (prof .cox D) atBot (𝓝 (-(D.N * log (firstJ D)))) := by
  classical
  obtain ⟨T, hT⟩ := last_exists D
  have h' := back_legal h hT
  have m : miss .cox (back D T) h' = 0 := le_antisymm (not_lt.1 fun hp => hn ((back_last T).1 ((miss_times h' fun _ => Or.inr (Or.inr rfl)).1 hp))) (miss_nonneg h' fun _ => Or.inr (Or.inr rfl))
  have hk : ∀ k, (span .cox ((back D T).l k) ((back D T).r k)).hi = top .cox (back D T) h' := fun k => le_antisymm (k_le_top h' k) (not_lt.1 fun hlt => by have := (miss_pos_iff h' fun _ => Or.inr (Or.inr rfl)).2 (Or.inr ⟨k, hlt⟩); linarith)
  have eJ : atTopJ .cox (back D T) h' = firstJ D := by
    unfold atTopJ firstJ
    congr 1; ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · intro e j'
      have := Finset.le_sup' (fun j => (span .cox ((back D T).a j) ((back D T).e j)).hi) (Finset.mem_univ j')
      have : T - D.a j' ≤ T - D.a j := this.trans e.symm.le
      linarith
    · intro hj
      refine le_antisymm (Finset.le_sup' (fun j => (span .cox ((back D T).a j) ((back D T).e j)).hi) (Finset.mem_univ j)) ?_
      refine Finset.sup'_le _ _ fun j' _ => ?_
      show T - D.a j' ≤ T - D.a j; linarith [hj j']
  have := low_flip h hT (far_counted h' hk)
  rwa [eJ] at this

/-- **Theorem 5**, `CoxLewis` at minus infinity: if no event misses the first instant and some failures have it for their time, `P` goes to infinity as `m log(-s)`, and there is no best curve. -/
theorem cox_low_exact [Nonempty ι] (h : D.Legal) (hn : ¬NotFirst D) :
    (∃ C, Tendsto (fun s => prof .cox D s - (∑ i, D.w i) * log (-s)) atBot (𝓝 C)) ∧ Tendsto (prof .cox D) atBot atTop ∧ ¬∃ A s, BestCurve .cox D A s := by
  obtain ⟨T, hT⟩ := last_exists D
  have h' := back_legal h hT
  have m : miss .cox (back D T) h' = 0 := le_antisymm (not_lt.1 fun hp => hn ((back_last T).1 ((miss_times h' fun _ => Or.inr (Or.inr rfl)).1 hp))) (miss_nonneg h' fun _ => Or.inr (Or.inr rfl))
  obtain ⟨⟨C, hC⟩, up, -⟩ := far_exact h' (fun _ => Or.inr (Or.inr rfl)) m
  have up' := low_flip h hT up
  refine ⟨⟨C, (hC.comp tendsto_neg_atBot_atTop).congr fun s => ?_⟩, up', ?_⟩
  · simp only [Function.comp]; rw [cox_back h hT, neg_neg]; rfl
  · rintro ⟨A, s, hb⟩
    obtain ⟨-, -, top⟩ := (growth_best_iff h fun _ => Or.inr (Or.inr rfl)).1 hb
    obtain ⟨s', hs'⟩ := (up'.eventually_gt_atTop (prof .cox D s)).exists
    exact absurd (top s' trivial) (not_le.2 hs')

/-! ## Enough for a best curve -/

/-- The remark after Theorem 5 of growth.rst: for all but `CoxLewis` and a power law with a system watched from the time 0 there is a best curve if the first condition of Theorem 3 holds, over any stretches, and some event misses the instant of the greatest `z`. -/
theorem growth_exists_enough (h : D.Legal) (ht : Timed K D) (hK : K ≠ .cox) (hl : Late K D) (h1 : D.N * muW K D < ∑ i, D.w i * K.z (D.x i) + ∑ k, D.n k * meanH K (D.l k) (D.r k)) (h2 : 0 < miss K D h) : ∃ A s, BestCurve K D A s := by
  have t0 : Tendsto (fun s => (prof K D s : EReal)) (lowEnd K) (𝓝 (prof K D 0 : ℝ)) := by
    rw [lowEnd_eq hK]; exact (continuous_coe_real_ereal.tendsto _).comp (near_late h ht hl).1
  have t1 : Tendsto (fun s => (prof K D s : EReal)) atTop (𝓝 ⊥) := by
    have := far_falls h h2
    exact EReal.tendsto_coe_nhds_bot_iff.2 this
  rw [growth_best_iff_limits h ht t0 t1]
  -- it rises from 0
  have p : 0 < slopeP K D 0 := by rw [growth_slope_zero h hl]; unfold Zx; linarith
  have d := (prof_slopes h (late_able h hl 0)).1
  have sl := (hasDerivAt_iff_tendsto_slope.1 d).eventually (lt_mem_nhds p)
  have sl := sl.filter_mono (nhdsWithin_mono (0:ℝ) (s := Ioi 0) (t := {0}ᶜ) fun x hx => (show 0 < x from hx).ne')
  obtain ⟨s, h3, h4⟩ := (sl.and self_mem_nhdsWithin).exists
  have h4 : 0 < s := h4
  rw [slope_def_field, sub_zero] at h3
  have := (div_pos_iff_of_pos_right h4).1 h3
  refine ⟨s, by cases K <;> first | exact h4 | trivial, EReal.coe_le_coe_iff.2 (by linarith), bot_le⟩

end Surpyval.GrowthNear

#print axioms Surpyval.GrowthLimits.growth_best_iff_limits
#print axioms Surpyval.GrowthLimits.far_falls
#print axioms Surpyval.GrowthLimits.far_counted
#print axioms Surpyval.GrowthLimits.far_exact
#print axioms Surpyval.GrowthNear.near_late
#print axioms Surpyval.GrowthNear.near_from0
#print axioms Surpyval.GrowthNear.near_counted
#print axioms Surpyval.GrowthNear.cox_low_falls
#print axioms Surpyval.GrowthNear.cox_low_counted
#print axioms Surpyval.GrowthNear.cox_low_exact
#print axioms Surpyval.GrowthNear.growth_exists_enough
