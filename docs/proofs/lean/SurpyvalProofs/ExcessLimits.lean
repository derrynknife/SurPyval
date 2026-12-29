import SurpyvalProofs.ExcessCurve

/-!
# `ExcessHazard` with one covariate: the two limits, and when there is a best answer

Theorems E7 (`excess_limits`, `excess_best_if_above`, `excess_none_if_below`) and E8 (`excess_far_ceiling`, `excess_far_below`) of
`docs/proofs/additive_distributional.rst`. As the coefficient goes to infinity, the highest log-likelihood over the rates goes to `upper D zs`: that of the units with the largest covariate
`zs k` watched in each interval, with `n log p` for each other event. The limit on the other side is that of the data with the covariate's sign turned round (`flip D`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.ExcessLimits

open Surpyval.ExcessRates Surpyval.ExcessNoBest Surpyval.ExcessConcave Surpyval.ExcessCurve

variable {ι κ : Type*} [Fintype ι] {D : ExData ι κ 1}

/-- `zs k` is the largest covariate of a unit watched in the interval `k`. -/
def IsLast (D : ExData ι κ 1) (zs : κ → ℝ) : Prop := ∀ k, (∃ i, 0 < D.time i k ∧ cov D i = zs k) ∧ ∀ i, 0 < D.time i k → cov D i ≤ zs k

/-- The time watched, by weight, of the units at the largest covariate, `T_k*`. -/
noncomputable def lastTime (D : ExData ι κ 1) (zs : κ → ℝ) (k : κ) : ℝ := ∑ i with cov D i = zs k, D.n i * D.time i k

/-- What the interval `k` adds in the limit: the highest value over a rate from the units at the largest covariate, and `n log p` for each other event. -/
noncomputable def limitPart (D : ExData ι κ 1) (zs : κ → ℝ) (k : κ) : ℝ :=
  oneTop ((D.events k).filter fun i => cov D i = zs k) D.n D.pop (fun _ => 1) (lastTime D zs k) + ∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * log (D.pop i)

open Classical in
/-- `P₊` of the page: minus infinity if an event below the largest covariate has a population rate of 0. -/
noncomputable def upper [Fintype κ] (D : ExData ι κ 1) (zs : κ → ℝ) : EReal :=
  if ∀ k, ∀ i ∈ D.events k, cov D i ≠ zs k → D.pop i ≠ 0 then ((∑ k, limitPart D zs k : ℝ) : EReal) else ⊥

/-- The data with the sign of the covariate turned round. -/
def flip (D : ExData ι κ 1) : ExData ι κ 1 := { D with z := fun i => -D.z i }

omit [Fintype ι] in
lemma flip_legal (hD : D.Legal) : (flip D).Legal := ⟨hD.n_pos, hD.time_nonneg, hD.pop_nonneg, hD.watched, hD.own⟩

omit [Fintype ι] in
lemma cov_flip (i : ι) : cov (flip D) i = -cov D i := rfl

lemma curve_flip [Fintype κ] (b : ℝ) : curve (flip D) b = curve D (-b) := by
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [top_from (D := flip D) k b 0, top_from k (-b) 0]
  have e : ∀ i, b * (cov (flip D) i - 0) = -b * (cov D i - 0) := fun i => by rw [cov_flip]; ring
  simp only [e]
  rfl

section Interval

variable {zs : κ → ℝ} (hD : D.Legal) (hz : IsLast D zs)
include hD hz

lemma event_le {k : κ} {i : ι} (hi : i ∈ D.events k) : cov D i ≤ zs k := (hz k).2 i (hD.own i k (mem_events.1 hi))

lemma lastTime_pos (k : κ) : 0 < lastTime D zs k := by
  obtain ⟨j, hj, e⟩ := (hz k).1
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k)) ⟨j, Finset.mem_filter.2 ⟨Finset.mem_univ j, e⟩, mul_pos (hD.n_pos j) hj⟩

omit hz in
/-- The time watched, measured from the largest covariate, is at least that of the units at it. -/
lemma lastTime_le (k : κ) (b : ℝ) : lastTime D zs k ≤ ∑ i, D.n i * D.time i k * exp (b * (cov D i - zs k)) := by
  calc lastTime D zs k = ∑ i with cov D i = zs k, D.n i * D.time i k * exp (b * (cov D i - zs k)) :=
        Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.1 hi).2, sub_self, mul_zero, exp_zero, mul_one]
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun i _ _ => mul_nonneg (mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k)) (exp_pos _).le

/-- **Theorem E8** of additive_distributional.rst, the ceiling in one interval. -/
lemma far_part {B b : ℝ} (hb : B ≤ b) (k : κ) :
    top D k (fun _ => b) ≤ oneTop (D.events k) D.n D.pop (fun i => exp (B * (cov D i - zs k))) (lastTime D zs k) := by
  rw [top_from k b (zs k)]
  refine oneTop_mono (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun i _ => exp_pos _) (fun i _ => exp_pos _)
    ((lastTime_pos hD hz k).trans_le (lastTime_le hD k b)) (lastTime_pos hD hz k) (fun i hi => ?_) (lastTime_le hD k b)
  exact exp_le_exp.2 (mul_le_mul_of_nonpos_right hb (sub_nonpos.2 (event_le hD hz hi)))

/-- With a lower event at which the population's rate is 0 the interval's part goes to minus infinity. -/
lemma part_falls {k : κ} {j : ι} (hj : j ∈ D.events k) (hjz : cov D j ≠ zs k) (h0 : D.pop j = 0) :
    Tendsto (fun b => top D k fun _ => b) atTop atBot := by
  classical
  set C := oneTop (D.events k) D.n D.pop (fun _ => 1) (lastTime D zs k) with hC
  have hlt : cov D j - zs k < 0 := sub_neg.2 (lt_of_le_of_ne (event_le hD hz hj) hjz)
  have hbound : ∀ b, 0 ≤ b → top D k (fun _ => b) ≤ C + D.n j * (cov D j - zs k) * b := by
    intro b hb
    obtain ⟨x, hx, ex, -, -, -⟩ := oneTop_reached (E := D.events k) (n := D.n) (q := D.pop) (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i)
      (a := fun i => exp (b * (cov D i - zs k))) (fun i _ => exp_pos _) ((lastTime_pos hD hz k).trans_le (lastTime_le hD k b))
    have hx0 : 0 < x := by
      have h1 := hx.2 j hj
      rw [h0, zero_add] at h1
      exact (mul_pos_iff_of_pos_right (exp_pos _)).1 h1
    rw [top_from k b (zs k), ← ex]
    have h1 : oneLik (D.events k) D.n D.pop (fun _ => 1) (lastTime D zs k) x ≤ C :=
      (oneTop_reached (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun _ _ => one_pos) (lastTime_pos hD hz k)).choose_spec.2.2.1 x
        (oneFinite_pos (fun i _ => hD.pop_nonneg i) (fun _ _ => one_pos) hx0)
    refine le_trans ?_ (add_le_add_left h1 _)
    unfold oneLik
    have h2 : ∑ i ∈ D.events k, D.n i * log (D.pop i + x * exp (b * (cov D i - zs k))) ≤
        ∑ i ∈ D.events k, (D.n i * log (D.pop i + x * 1) + if i = j then D.n j * (cov D j - zs k) * b else 0) := by
      refine Finset.sum_le_sum fun i hi => ?_
      split_ifs with hij
      · subst hij
        rw [h0, zero_add, zero_add, mul_one, log_mul hx0.ne' (exp_ne_zero _), log_exp]
        exact le_of_eq (by ring)
      · rw [add_zero]
        refine mul_le_mul_of_nonneg_left (log_le_log (hx.2 i hi) ?_) (hD.n_pos i).le
        have : exp (b * (cov D i - zs k)) ≤ 1 := exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos hb (sub_nonpos.2 (event_le hD hz hi)))
        linarith [mul_le_mul_of_nonneg_left this hx0.le]
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq' _ j, ite_eq_left hj] at h2
    have h3 := mul_le_mul_of_nonneg_left (lastTime_le hD (zs := zs) k b) hx0.le
    linarith
  refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ C (tendsto_id.const_mul_atTop_of_neg (mul_neg_of_pos_of_neg (hD.n_pos j) hlt)))
  filter_upwards [eventually_ge_atTop 0] with b hb using hbound b hb

omit hz in
/-- What the lower units add at the rate `x`, at most: `x` times this number. -/
lemma low_bound {k : κ} (hlow : ∀ i ∈ D.events k, cov D i ≠ zs k → D.pop i ≠ 0) {b x : ℝ} (hx : OneFinite (D.events k) D.pop (fun i => exp (b * (cov D i - zs k))) x) :
    oneLik (D.events k) D.n D.pop (fun i => exp (b * (cov D i - zs k))) (∑ i, D.n i * D.time i k * exp (b * (cov D i - zs k))) x ≤
      oneLik ((D.events k).filter fun i => cov D i = zs k) D.n D.pop (fun _ => 1) (lastTime D zs k) x + ∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * log (D.pop i) +
        x * (∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * exp (b * (cov D i - zs k)) / D.pop i - ∑ i with cov D i ≠ zs k, D.n i * D.time i k * exp (b * (cov D i - zs k))) := by
  unfold oneLik lastTime
  rw [← Finset.sum_filter_add_sum_filter_not (D.events k) (fun i => cov D i = zs k), ← Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => cov D i = zs k)]
  have e1 : ∑ i ∈ D.events k with cov D i = zs k, D.n i * log (D.pop i + x * exp (b * (cov D i - zs k))) = ∑ i ∈ D.events k with cov D i = zs k, D.n i * log (D.pop i + x * 1) :=
    Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.1 hi).2, sub_self, mul_zero, exp_zero]
  have e2 : ∑ i with cov D i = zs k, D.n i * D.time i k * exp (b * (cov D i - zs k)) = ∑ i with cov D i = zs k, D.n i * D.time i k :=
    Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.1 hi).2, sub_self, mul_zero, exp_zero, mul_one]
  have h1 : ∑ i ∈ D.events k with ¬cov D i = zs k, D.n i * log (D.pop i + x * exp (b * (cov D i - zs k))) ≤
      ∑ i ∈ D.events k with ¬cov D i = zs k, (D.n i * log (D.pop i) + x * (D.n i * exp (b * (cov D i - zs k)) / D.pop i)) := by
    refine Finset.sum_le_sum fun i hi => ?_
    obtain ⟨hi, hne⟩ := Finset.mem_filter.1 hi
    have hp : 0 < D.pop i := lt_of_le_of_ne (hD.pop_nonneg i) (hlow i hi hne).symm
    have h2 := log_le_sub_one_of_pos (div_pos (hx.2 i hi) hp)
    rw [log_div (hx.2 i hi).ne' hp.ne', add_div, div_self hp.ne'] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 (hD.n_pos i).le
    have e : D.n i * (x * exp (b * (cov D i - zs k)) / D.pop i) = x * (D.n i * exp (b * (cov D i - zs k)) / D.pop i) := by ring
    nlinarith
  rw [Finset.sum_add_distrib, ← Finset.mul_sum] at h1
  rw [e1, e2]
  simp only [ne_eq]
  linarith

/-- Else it goes to `limitPart`. -/
lemma part_limit {k : κ} (hlow : ∀ i ∈ D.events k, cov D i ≠ zs k → D.pop i ≠ 0) : Tendsto (fun b => top D k fun _ => b) atTop (𝓝 (limitPart D zs k)) := by
  classical
  have hT := lastTime_pos hD hz k
  have hgone : ∀ i, cov D i < zs k → Tendsto (fun b : ℝ => exp (b * (cov D i - zs k))) atTop (𝓝 0) := fun i hi =>
    tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg (sub_neg.2 hi))
  have hstay : ∀ i, cov D i = zs k → ∀ b : ℝ, exp (b * (cov D i - zs k)) = 1 := fun i hi b => by rw [hi, sub_self, mul_zero, exp_zero]
  -- the share of the lower events
  set ε : ℝ → ℝ := fun b => ∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * exp (b * (cov D i - zs k)) / D.pop i with hε
  have hε0 : Tendsto ε atTop (𝓝 0) := by
    have : Tendsto ε atTop (𝓝 (∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * 0 / D.pop i)) := by
      refine tendsto_finsetSum _ fun i hi => ?_
      obtain ⟨hi, hne⟩ := Finset.mem_filter.1 hi
      exact ((hgone i (lt_of_le_of_ne (event_le hD hz hi) hne)).const_mul _).div_const _
    simpa using this
  have hε1 : ∀ b, 0 ≤ ε b := fun b => Finset.sum_nonneg fun i _ => div_nonneg (mul_nonneg (hD.n_pos i).le (exp_pos _).le) (hD.pop_nonneg i)
  set N := ∑ i ∈ D.events k with cov D i = zs k, D.n i with hN
  set T := lastTime D zs k with hTdef
  have hup : ∀ᶠ b in atTop, top D k (fun _ => b) ≤ limitPart D zs k + N * ((T / (T - ε b)) ^ 2 - 1) := by
    filter_upwards [hε0.eventually_lt_const hT] with b hb
    obtain ⟨x, hx, ex, -, -, -⟩ := oneTop_reached (E := D.events k) (n := D.n) (q := D.pop) (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i)
      (a := fun i => exp (b * (cov D i - zs k))) (fun i _ => exp_pos _) (hT.trans_le (lastTime_le hD k b))
    rw [top_from k b (zs k), ← ex]
    refine (low_bound hD hlow hx).trans ?_
    have hTe : 0 < T - ε b := sub_pos.2 hb
    have h1 : oneLik ((D.events k).filter fun i => cov D i = zs k) D.n D.pop (fun _ => 1) (T - ε b) x ≤
        oneTop ((D.events k).filter fun i => cov D i = zs k) D.n D.pop (fun _ => 1) (T - ε b) :=
      (oneTop_reached (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun _ _ => one_pos) hTe).choose_spec.2.2.1 x
        ⟨hx.1, fun i hi => by
          have h : 0 < D.pop i + x * exp (b * (cov D i - zs k)) := hx.2 i (Finset.mem_filter.1 hi).1
          rw [hstay i (Finset.mem_filter.1 hi).2 b] at h
          exact h⟩
    have h2 := oneTop_shift (E := (D.events k).filter fun i => cov D i = zs k) (n := D.n) (q := D.pop) (a := fun _ => 1) (a' := fun _ => 1)
      (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun _ _ => one_pos) (fun _ _ => one_pos) hTe hT (c := T / (T - ε b))
      (by rw [le_div_iff₀ hTe]; linarith [hε1 b]) (fun i _ => by rw [mul_one, le_div_iff₀ hTe]; linarith [hε1 b]) (le_of_eq (by field_simp))
    have h3 : 0 ≤ x * ∑ i with cov D i ≠ zs k, D.n i * D.time i k * exp (b * (cov D i - zs k)) :=
      mul_nonneg hx.1 (Finset.sum_nonneg fun i _ => mul_nonneg (mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k)) (exp_pos _).le)
    have h4 : oneLik ((D.events k).filter fun i => cov D i = zs k) D.n D.pop (fun _ => 1) (T - ε b) x =
        oneLik ((D.events k).filter fun i => cov D i = zs k) D.n D.pop (fun _ => 1) T x + x * ε b := by unfold oneLik; ring
    unfold limitPart
    rw [mul_sub]
    simp only [hε] at h1 h2 h3 h4 ⊢
    linarith
  -- at the best rate of the limit
  obtain ⟨y, hy, ey, -, -, -⟩ := oneTop_reached (E := (D.events k).filter fun i => cov D i = zs k) (n := D.n) (q := D.pop) (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i)
    (a := fun _ => 1) (fun _ _ => one_pos) hT
  have hyf : ∀ b, OneFinite (D.events k) D.pop (fun i => exp (b * (cov D i - zs k))) y := fun b => ⟨hy.1, fun i hi => by
    by_cases h : cov D i = zs k
    · show 0 < D.pop i + y * exp (b * (cov D i - zs k))
      rw [hstay i h b]; exact hy.2 i (Finset.mem_filter.2 ⟨hi, h⟩)
    · exact add_pos_of_pos_of_nonneg (lt_of_le_of_ne (hD.pop_nonneg i) (hlow i hi h).symm) (mul_nonneg hy.1 (exp_pos _).le)⟩
  have hlo : ∀ b, oneLik (D.events k) D.n D.pop (fun i => exp (b * (cov D i - zs k))) (∑ i, D.n i * D.time i k * exp (b * (cov D i - zs k))) y ≤ top D k (fun _ => b) := fun b => by
    rw [top_from k b (zs k)]
    exact (oneTop_reached (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun i _ => exp_pos _) (hT.trans_le (lastTime_le hD k b))).choose_spec.2.2.1 y (hyf b)
  have hlolim : Tendsto (fun b => oneLik (D.events k) D.n D.pop (fun i => exp (b * (cov D i - zs k))) (∑ i, D.n i * D.time i k * exp (b * (cov D i - zs k))) y) atTop
      (𝓝 (limitPart D zs k)) := by
    have e : limitPart D zs k = ∑ i ∈ D.events k, D.n i * log (D.pop i + y * if cov D i = zs k then 1 else 0) - y * ∑ i, D.n i * D.time i k * if cov D i = zs k then 1 else 0 := by
      unfold limitPart
      rw [← ey, ← Finset.sum_filter_add_sum_filter_not (D.events k) (fun i => cov D i = zs k)]
      have a1 : ∑ i ∈ D.events k with cov D i = zs k, D.n i * log (D.pop i + y * if cov D i = zs k then 1 else 0) = ∑ i ∈ D.events k with cov D i = zs k, D.n i * log (D.pop i + y * 1) :=
        Finset.sum_congr rfl fun i hi => by rw [ite_eq_left (Finset.mem_filter.1 hi).2]
      have a2 : ∑ i ∈ D.events k with ¬cov D i = zs k, D.n i * log (D.pop i + y * if cov D i = zs k then 1 else 0) = ∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * log (D.pop i) :=
        Finset.sum_congr rfl fun i hi => by rw [ite_eq_right (Finset.mem_filter.1 hi).2, mul_zero, add_zero]
      have a3 : ∑ i, D.n i * D.time i k * (if cov D i = zs k then 1 else 0) = T := by
        rw [hTdef, lastTime, Finset.sum_filter]; exact Finset.sum_congr rfl fun i _ => by split_ifs <;> simp
      rw [a1, a2, a3]; unfold oneLik; ring
    rw [e]
    have hexp : ∀ i, 0 < D.time i k → Tendsto (fun b : ℝ => exp (b * (cov D i - zs k))) atTop (𝓝 (if cov D i = zs k then 1 else 0)) := fun i hi => by
      split_ifs with h
      · simp only [hstay i h]; exact tendsto_const_nhds
      · exact hgone i (lt_of_le_of_ne ((hz k).2 i hi) h)
    refine Tendsto.sub (tendsto_finsetSum _ fun i hi => ?_) (Tendsto.const_mul _ (tendsto_finsetSum _ fun i _ => ?_))
    · refine Tendsto.const_mul _ (Tendsto.log (((hexp i (hD.own i k (mem_events.1 hi))).const_mul y).const_add _) ?_)
      split_ifs with h
      · exact (hy.2 i (Finset.mem_filter.2 ⟨hi, h⟩)).ne'
      · rw [mul_zero, add_zero]; exact hlow i hi h
    · rcases (hD.time_nonneg i k).eq_or_lt with h | h
      · simp only [← h, mul_zero, zero_mul]; exact tendsto_const_nhds
      · exact (hexp i h).const_mul _
  have huplim : Tendsto (fun b => limitPart D zs k + N * ((T / (T - ε b)) ^ 2 - 1)) atTop (𝓝 (limitPart D zs k)) := by
    have h1 : Tendsto (fun b => T / (T - ε b)) atTop (𝓝 (T / (T - 0))) := tendsto_const_nhds.div (hε0.const_sub T) (by rw [sub_zero]; exact hT.ne')
    rw [sub_zero, div_self hT.ne'] at h1
    have := (((h1.pow 2).sub_const 1).const_mul N).const_add (limitPart D zs k)
    simpa using this
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' hlolim huplim (Eventually.of_forall hlo) hup

end Interval

variable [Fintype κ]

/-- **Theorem E7** of additive_distributional.rst, the limits. As the coefficient goes to infinity the highest log-likelihood over the rates goes to that of the units with the largest covariate in each interval,
with `n log p` for each other event (minus infinity if such an event has the population rate 0); and likewise on the other side. -/
theorem excess_limits (hD : D.Legal) {zs zf : κ → ℝ} (hz : IsLast D zs) (hf : IsLast (flip D) zf) :
    Tendsto (fun b => (curve D b : EReal)) atTop (𝓝 (upper D zs)) ∧ Tendsto (fun b => (curve D b : EReal)) atBot (𝓝 (upper (flip D) zf)) := by
  have key : ∀ (D : ExData ι κ 1), D.Legal → ∀ zs, IsLast D zs → Tendsto (fun b => (curve D b : EReal)) atTop (𝓝 (upper D zs)) := by
    intro D hD zs hz
    classical
    unfold upper
    split_ifs with h
    · exact (continuous_coe_real_ereal.tendsto _).comp (tendsto_finsetSum _ fun k _ => part_limit hD hz (h k))
    · push Not at h
      obtain ⟨k, j, hj, hjz, h0⟩ := h
      rw [EReal.tendsto_coe_nhds_bot_iff]
      -- the other intervals stay bounded
      have h1 : ∀ᶠ b in atTop, curve D b ≤ top D k (fun _ => b) + ∑ k' ∈ Finset.univ.erase k, oneTop (D.events k') D.n D.pop (fun i => exp (0 * (cov D i - zs k'))) (lastTime D zs k') := by
        filter_upwards [eventually_ge_atTop 0] with b hb
        unfold curve
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
        exact add_le_add le_rfl (Finset.sum_le_sum fun k' _ => far_part hD hz hb k')
      exact tendsto_atBot_mono' _ h1 (tendsto_atBot_add_const_right _ _ (part_falls hD hz hj hjz h0))
  refine ⟨key D hD zs hz, ?_⟩
  have h1 := (key (flip D) (flip_legal hD) zf hf).comp tendsto_neg_atBot_atTop
  refine h1.congr fun b => ?_
  simp only [Function.comp, curve_flip, neg_neg]

/-- **Theorem E7** of additive_distributional.rst, existence. If at some coefficient the highest log-likelihood over the rates is above both limits, there is a best answer, with a rate above 0. -/
theorem excess_best_if_above (hD : D.Legal) {zs zf : κ → ℝ} (hz : IsLast D zs) (hf : IsLast (flip D) zf) {b0 : ℝ}
    (h : max (upper D zs) (upper (flip D) zf) < curve D b0) : ∃ lam β, IsExBest D lam β ∧ ∃ k, 0 < lam k := by
  obtain ⟨l1, l2⟩ := excess_limits hD hz hf
  have h1 : ∀ᶠ b in cocompact ℝ, curve D b ≤ curve D b0 := by
    rw [cocompact_eq_atBot_atTop, eventually_sup]
    exact ⟨(l2.eventually_lt_const ((le_max_right _ _).trans_lt h)).mono fun b hb => (EReal.coe_lt_coe_iff.1 hb).le,
      (l1.eventually_lt_const ((le_max_left _ _).trans_lt h)).mono fun b hb => (EReal.coe_lt_coe_iff.1 hb).le⟩
  obtain ⟨b, hb⟩ := (curve_continuous hD).exists_forall_ge' b0 h1
  obtain ⟨lam, hlf, e⟩ := curve_reached hD b
  refine ⟨lam, _, ⟨hlf, fun lam' β' hf' => (below_curve hD hf').trans ((hb _).trans e.ge)⟩, ?_⟩
  by_contra hno
  push Not at hno
  have h0 : lam = 0 := funext fun k => le_antisymm (hno k) (hlf k).1
  subst h0
  -- no excess anywhere has the same value at every coefficient
  have hall : ∀ x, curve D b ≤ curve D x := fun x => by
    have h2 : D.Finite 0 (fun _ => x) := fun k => ⟨le_rfl, fun i hi => by have := (hlf k).2 i hi; simpa using this⟩
    have h3 := below_curve hD h2
    have h4 : D.logLik 0 (fun _ => x) = D.logLik 0 fun _ => b := by simp [ExData.logLik, ExData.partLik]
    rw [h4, e] at h3; exact h3
  have h2 : ((curve D b : ℝ) : EReal) ≤ upper D zs := ge_of_tendsto' l1 fun x => EReal.coe_le_coe_iff.2 (hall x)
  have h3 := ((le_max_left _ _).trans_lt h).trans_le (EReal.coe_le_coe_iff.2 (hb b0))
  exact absurd h2 (not_le.2 h3)

/-- **Theorem E7** of additive_distributional.rst, none. If at every coefficient the highest log-likelihood over the rates is below the higher limit, there is no best answer. -/
theorem excess_none_if_below (hD : D.Legal) {zs zf : κ → ℝ} (hz : IsLast D zs) (hf : IsLast (flip D) zf)
    (h : ∀ b, (curve D b : EReal) < max (upper D zs) (upper (flip D) zf)) : ¬ ∃ lam β, IsExBest D lam β := by
  rintro ⟨lam, β, hlf, hb⟩
  obtain ⟨l1, l2⟩ := excess_limits hD hz hf
  have h1 : ((D.logLik lam β : ℝ) : EReal) < max (upper D zs) (upper (flip D) zf) := (EReal.coe_le_coe_iff.2 (below_curve hD hlf)).trans_lt (h _)
  have h2 : ∃ x, D.logLik lam β < curve D x := by
    rcases lt_max_iff.1 h1 with h1 | h1
    · obtain ⟨x, hx⟩ := (l1.eventually_const_lt h1).exists; exact ⟨x, EReal.coe_lt_coe_iff.1 hx⟩
    · obtain ⟨x, hx⟩ := (l2.eventually_const_lt h1).exists; exact ⟨x, EReal.coe_lt_coe_iff.1 hx⟩
  obtain ⟨x, hx⟩ := h2
  obtain ⟨lam', hf', e⟩ := curve_reached hD x
  exact absurd (hb lam' _ hf') (not_le.2 (by rw [e]; exact hx))

/-! ## Theorem E8 -/

/-- **Theorem E8** of additive_distributional.rst, first part. For all coefficients from `B` on the highest log-likelihood over the rates is at most a sum over the intervals of one upper limit over a rate each. -/
theorem excess_far_ceiling (hD : D.Legal) {zs : κ → ℝ} (hz : IsLast D zs) {B b : ℝ} (hb : B ≤ b) :
    curve D b ≤ ∑ k, oneTop (D.events k) D.n D.pop (fun i => exp (B * (cov D i - zs k))) (lastTime D zs k) := Finset.sum_le_sum fun k _ => far_part hD hz hb k

/-- The covariates below the largest one that were watched in the interval `k`. -/
noncomputable def lower (D : ExData ι κ 1) (zs : κ → ℝ) (k : κ) : Finset ℝ := (Finset.univ.filter fun i => 0 < D.time i k ∧ cov D i < zs k).image (cov D)

/-- `σ_k^ζ` of Theorem E4, for a covariate `ζ` at which every event has a population rate above 0. -/
noncomputable def sig (D : ExData ι κ 1) (k : κ) (ζ : ℝ) : ℝ := ∑ i ∈ D.events k with cov D i = ζ, D.n i / D.pop i - ∑ i with cov D i = ζ, D.n i * D.time i k

/-- What Theorem E8 asks of an interval that has a lower covariate: the nearest, `ζ1`, has a slope below 0, and if some have one above 0, the distance from it to the highest of those is long enough. -/
def FarOff (D : ExData ι κ 1) (zs : κ → ℝ) (B : ℝ) (k : κ) : Prop :=
  ∃ ζ1, IsGreatest (lower D zs k : Set ℝ) ζ1 ∧ sig D k ζ1 < 0 ∧
    ∀ ζ2, IsGreatest {ζ | ζ ∈ lower D zs k ∧ 0 < sig D k ζ} ζ2 → log ((∑ ζ ∈ lower D zs k, max (sig D k ζ) 0) / -sig D k ζ1) ≤ B * (ζ1 - ζ2)

omit [Fintype κ] in
/-- Then the lower units take from the log-likelihood at every rate. -/
lemma far_sum {zs : κ → ℝ} {B : ℝ} (hB : 0 < B) {k : κ} (h : FarOff D zs B k) {b : ℝ} (hb : B ≤ b) :
    ∑ ζ ∈ lower D zs k, exp (b * (ζ - zs k)) * sig D k ζ ≤ 0 ∧ (B < b → ∑ ζ ∈ lower D zs k, exp (b * (ζ - zs k)) * sig D k ζ < 0) := by
  classical
  obtain ⟨ζ1, h1, hneg, hfar⟩ := h
  have hb0 : 0 < b := hB.trans_le hb
  set S := ∑ ζ ∈ lower D zs k, max (sig D k ζ) 0 with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun ζ _ => le_max_right _ _
  -- the factor of the terms above 0
  obtain ⟨c, hc0, hc1, hc2, hc3⟩ : ∃ c, 0 ≤ c ∧ (∀ ζ ∈ lower D zs k, 0 < sig D k ζ → exp (b * (ζ - ζ1)) ≤ c) ∧ sig D k ζ1 + c * S ≤ 0 ∧ (B < b → sig D k ζ1 + c * S < 0) := by
    by_cases hpos : ∃ ζ ∈ lower D zs k, 0 < sig D k ζ
    · obtain ⟨ζ, hζ, hζ0⟩ := hpos
      have hne : ((lower D zs k).filter fun ζ => 0 < sig D k ζ).Nonempty := ⟨ζ, Finset.mem_filter.2 ⟨hζ, hζ0⟩⟩
      have hg : IsGreatest {ζ | ζ ∈ lower D zs k ∧ 0 < sig D k ζ} (((lower D zs k).filter fun ζ => 0 < sig D k ζ).max' hne) :=
        ⟨Finset.mem_filter.1 (Finset.max'_mem _ hne), fun ζ' h' => Finset.le_max' _ _ (Finset.mem_filter.2 h')⟩
      set ζ2 := ((lower D zs k).filter fun ζ => 0 < sig D k ζ).max' hne
      have h2 := hfar ζ2 hg
      have hSp : 0 < S := Finset.sum_pos' (fun ζ _ => le_max_right _ _) ⟨ζ, hζ, lt_max_of_lt_left hζ0⟩
      have h12 : ζ2 < ζ1 := lt_of_le_of_ne (h1.2 hg.1.1) fun e => by have := hg.1.2; rw [e] at this; linarith
      have h3 : S / -sig D k ζ1 ≤ exp (B * (ζ1 - ζ2)) := (log_le_iff_le_exp (div_pos hSp (neg_pos.2 hneg))).1 h2
      rw [div_le_iff₀ (neg_pos.2 hneg)] at h3
      have key : ∀ t, exp (B * (ζ1 - ζ2)) ≤ exp t → sig D k ζ1 + exp (-t) * S ≤ 0 := fun t ht => by
        have h4 : S ≤ exp t * -sig D k ζ1 := h3.trans (mul_le_mul_of_nonneg_right ht (neg_pos.2 hneg).le)
        have h5 := mul_le_mul_of_nonneg_left h4 (exp_pos (-t)).le
        rw [← mul_assoc, ← exp_add, neg_add_cancel, exp_zero, one_mul] at h5
        linarith
      refine ⟨exp (-(b * (ζ1 - ζ2))), (exp_pos _).le, fun ζ' h' h0' => ?_, ?_, fun hlt => ?_⟩
      · have := hg.2 ⟨h', h0'⟩
        rw [exp_le_exp]; nlinarith
      · exact key _ (exp_le_exp.2 (mul_le_mul_of_nonneg_right hb (sub_pos.2 h12).le))
      · have h4 := key _ le_rfl
        have h5 : exp (-(b * (ζ1 - ζ2))) < exp (-(B * (ζ1 - ζ2))) := exp_lt_exp.2 (by nlinarith [sub_pos.2 h12])
        nlinarith
    · push Not at hpos
      refine ⟨0, le_rfl, fun ζ hζ h0 => absurd h0 (not_lt.2 (hpos ζ hζ)), by linarith, fun _ => by linarith⟩
  have h4 : ∑ ζ ∈ lower D zs k, exp (b * (ζ - zs k)) * sig D k ζ ≤ exp (b * (ζ1 - zs k)) * (sig D k ζ1 + c * S) := by
    have h5 : ∀ ζ ∈ lower D zs k, exp (b * (ζ - zs k)) * sig D k ζ ≤ exp (b * (ζ1 - zs k)) * ((if ζ = ζ1 then sig D k ζ1 else 0) + c * max (sig D k ζ) 0) := by
      intro ζ hζ
      split_ifs with e
      · subst e; rw [max_eq_right hneg.le, mul_zero, add_zero]
      · rw [zero_add]
        rcases le_or_gt (sig D k ζ) 0 with h0 | h0
        · rw [max_eq_right h0, mul_zero, mul_zero]; exact mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le h0
        · rw [max_eq_left h0.le]
          have e2 : exp (b * (ζ - zs k)) = exp (b * (ζ1 - zs k)) * exp (b * (ζ - ζ1)) := by rw [← exp_add]; congr 1; ring
          rw [e2, mul_assoc]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hc1 ζ hζ h0) h0.le) (exp_pos _).le
    refine (Finset.sum_le_sum h5).trans (le_of_eq ?_)
    rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_ite_eq' _ ζ1, ite_eq_left (Finset.mem_coe.1 h1.1), ← Finset.mul_sum]
  exact ⟨h4.trans (mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le hc2), fun hlt => h4.trans_lt (mul_neg_of_pos_of_neg (exp_pos _) (hc3 hlt))⟩

omit [Fintype κ] in
/-- The lower units' share, by their covariates. -/
lemma low_rows (hD : D.Legal) {zs : κ → ℝ} (hz : IsLast D zs) (k : κ) (b : ℝ) :
    ∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * exp (b * (cov D i - zs k)) / D.pop i - ∑ i with cov D i ≠ zs k, D.n i * D.time i k * exp (b * (cov D i - zs k)) =
      ∑ ζ ∈ lower D zs k, exp (b * (ζ - zs k)) * sig D k ζ := by
  classical
  have hm : ∀ i, 0 < D.time i k → cov D i ≠ zs k → cov D i ∈ lower D zs k := fun i hi hne =>
    Finset.mem_image_of_mem _ (Finset.mem_filter.2 ⟨Finset.mem_univ i, hi, lt_of_le_of_ne ((hz k).2 i hi) hne⟩)
  have hne : ∀ ζ ∈ lower D zs k, ζ ≠ zs k := fun ζ hζ => by
    obtain ⟨i, hi, rfl⟩ := Finset.mem_image.1 hζ; exact (Finset.mem_filter.1 hi).2.2.ne
  have e1 : ∑ i ∈ D.events k with cov D i ≠ zs k, D.n i * exp (b * (cov D i - zs k)) / D.pop i =
      ∑ ζ ∈ lower D zs k, ∑ i ∈ D.events k with cov D i = ζ, D.n i * exp (b * (cov D i - zs k)) / D.pop i := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := (D.events k).filter fun i => cov D i ≠ zs k) (t := lower D zs k) (g := cov D) (fun i hi => by
      obtain ⟨h1, h2⟩ := Finset.mem_filter.1 hi; exact hm i (hD.own i k (mem_events.1 h1)) h2)]
    refine Finset.sum_congr rfl fun ζ hζ => ?_
    rw [Finset.filter_filter]
    refine Finset.sum_congr (Finset.filter_congr fun i _ => ⟨fun h => h.2, fun h => ⟨by rw [h]; exact hne ζ hζ, h⟩⟩) fun _ _ => rfl
  have e2 : ∑ i with cov D i ≠ zs k, D.n i * D.time i k * exp (b * (cov D i - zs k)) =
      ∑ ζ ∈ lower D zs k, ∑ i with cov D i = ζ, D.n i * D.time i k * exp (b * (cov D i - zs k)) := by
    have h0 : ∑ i with cov D i ≠ zs k, D.n i * D.time i k * exp (b * (cov D i - zs k)) =
        ∑ i with cov D i ∈ lower D zs k, D.n i * D.time i k * exp (b * (cov D i - zs k)) := by
      symm
      refine Finset.sum_subset (fun i hi => ?_) fun i hi hni => ?_
      · exact Finset.mem_filter.2 ⟨Finset.mem_univ i, hne _ (Finset.mem_filter.1 hi).2⟩
      · have h3 : ¬ 0 < D.time i k := fun h => hni (Finset.mem_filter.2 ⟨Finset.mem_univ i, hm i h (Finset.mem_filter.1 hi).2⟩)
        rw [le_antisymm (not_lt.1 h3) (hD.time_nonneg i k)]; ring
    rw [h0, ← Finset.sum_fiberwise_of_maps_to (s := Finset.univ.filter fun i => cov D i ∈ lower D zs k) (t := lower D zs k) (g := cov D) (fun i hi => (Finset.mem_filter.1 hi).2)]
    refine Finset.sum_congr rfl fun ζ hζ => ?_
    rw [Finset.filter_filter]
    refine Finset.sum_congr (Finset.filter_congr fun i _ => ⟨fun h => h.2, fun h => ⟨by rw [h]; exact hζ, h⟩⟩) fun _ _ => rfl
  rw [e1, e2, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun ζ _ => ?_
  unfold sig
  rw [mul_sub, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.1 hi).2]; ring
  · exact Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.1 hi).2]; ring

/-- **Theorem E8** of additive_distributional.rst, second part. Let every event below the largest covariate of its interval have a population rate above 0, and let every interval with a lower covariate be as the page asks
(`FarOff`). Then from `B` on the highest log-likelihood over the rates is not above its limit; and if it is below it anywhere, it is below it at every coefficient above `B`. (On the other side: the same for `flip D`.) -/
theorem excess_far_below (hD : D.Legal) {zs : κ → ℝ} (hz : IsLast D zs) {B : ℝ} (hB : 0 < B) (hlow : ∀ k, ∀ i ∈ D.events k, cov D i ≠ zs k → D.pop i ≠ 0)
    (h : ∀ k, (lower D zs k).Nonempty → FarOff D zs B k) :
    upper D zs = ((∑ k, limitPart D zs k : ℝ) : EReal) ∧ (∀ b, B ≤ b → curve D b ≤ ∑ k, limitPart D zs k) ∧
      ((∃ b, curve D b < ∑ k, limitPart D zs k) → ∀ b, B < b → curve D b < ∑ k, limitPart D zs k) := by
  classical
  -- one interval, at its best rate
  have hone : ∀ b, B ≤ b → ∀ k x, OneFinite (D.events k) D.pop (fun i => exp (b * (cov D i - zs k))) x →
      oneLik (D.events k) D.n D.pop (fun i => exp (b * (cov D i - zs k))) (∑ i, D.n i * D.time i k * exp (b * (cov D i - zs k))) x ≤
        limitPart D zs k + x * ∑ ζ ∈ lower D zs k, exp (b * (ζ - zs k)) * sig D k ζ := by
    intro b hb k x hx
    refine (low_bound hD (hlow k) hx).trans ?_
    rw [low_rows hD hz]
    refine add_le_add (add_le_add ?_ le_rfl) le_rfl
    refine (oneTop_reached (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun _ _ => one_pos) (lastTime_pos hD hz k)).choose_spec.2.2.1 x ⟨hx.1, fun i hi => ?_⟩
    obtain ⟨h1, h2⟩ := Finset.mem_filter.1 hi
    have h3 : 0 < D.pop i + x * exp (b * (cov D i - zs k)) := hx.2 i h1
    rw [h2, sub_self, mul_zero, exp_zero] at h3
    exact h3
  have hsum : ∀ b, B ≤ b → ∀ k, ∑ ζ ∈ lower D zs k, exp (b * (ζ - zs k)) * sig D k ζ ≤ 0 := fun b hb k => by
    rcases (lower D zs k).eq_empty_or_nonempty with e | hne
    · rw [e, Finset.sum_empty]
    · exact (far_sum hB (h k hne) hb).1
  have hbest : ∀ b k, ∃ x, OneFinite (D.events k) D.pop (fun i => exp (b * (cov D i - zs k))) x ∧
      oneLik (D.events k) D.n D.pop (fun i => exp (b * (cov D i - zs k))) (∑ i, D.n i * D.time i k * exp (b * (cov D i - zs k))) x = top D k (fun _ => b) := fun b k => by
    obtain ⟨x, hx, ex, -⟩ := oneTop_reached (E := D.events k) (n := D.n) (q := D.pop) (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i)
      (a := fun i => exp (b * (cov D i - zs k))) (fun i _ => exp_pos _) ((lastTime_pos hD hz k).trans_le (lastTime_le hD k b))
    exact ⟨x, hx, by rw [ex, ← top_from]⟩
  have hle : ∀ b, B ≤ b → ∀ k, top D k (fun _ => b) ≤ limitPart D zs k := fun b hb k => by
    obtain ⟨x, hx, ex⟩ := hbest b k
    have h1 := hone b hb k x hx
    rw [ex] at h1
    linarith [mul_nonpos_of_nonneg_of_nonpos hx.1 (hsum b hb k)]
  refine ⟨by unfold upper; rw [ite_eq_left hlow], fun b hb => Finset.sum_le_sum fun k _ => hle b hb k, ?_⟩
  rintro ⟨b', hb'⟩ b hb
  by_contra hn
  have heq : ∀ k, top D k (fun _ => b) = limitPart D zs k := fun k => by
    refine le_antisymm (hle b hb.le k) ?_
    by_contra hlt
    exact hn (Finset.sum_lt_sum (fun k _ => hle b hb.le k) ⟨k, Finset.mem_univ k, not_le.1 hlt⟩)
  refine absurd hb' (not_lt.2 (Finset.sum_le_sum fun k _ => ?_))
  rw [← heq k]
  obtain ⟨x, hx, ex⟩ := hbest b k
  have hTb := (lastTime_pos hD hz k).trans_le (lastTime_le hD k b')
  rcases (lower D zs k).eq_empty_or_nonempty with e | hne
  · -- no lower covariate: the part does not move with the coefficient
    have h0 : ∀ i, 0 < D.time i k → cov D i = zs k := fun i hi => by
      by_contra hne
      have : cov D i ∈ lower D zs k := Finset.mem_image_of_mem _ (Finset.mem_filter.2 ⟨Finset.mem_univ i, hi, lt_of_le_of_ne ((hz k).2 i hi) hne⟩)
      rw [e] at this; exact absurd this (Finset.notMem_empty _)
    have h1 : ∀ c : ℝ, ∑ i, D.n i * D.time i k * exp (c * (cov D i - zs k)) = ∑ i, D.n i * D.time i k := fun c => Finset.sum_congr rfl fun i _ => by
      rcases (hD.time_nonneg i k).eq_or_lt with h2 | h2
      · rw [← h2]; ring
      · rw [h0 i h2, sub_self, mul_zero, exp_zero, mul_one]
    have hev : ∀ (c : ℝ), ∀ i ∈ D.events k, exp (c * (cov D i - zs k)) = 1 := fun c i hi => by rw [h0 i (hD.own i k (mem_events.1 hi)), sub_self, mul_zero, exp_zero]
    rw [top_from k b (zs k), top_from k b' (zs k), h1, h1]
    have hTT : 0 < ∑ i, D.n i * D.time i k := by rw [← h1 b']; exact hTb
    exact oneTop_mono (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun i _ => exp_pos _) (fun i _ => exp_pos _) hTT hTT
      (fun i hi => by rw [hev b i hi, hev b' i hi]) le_rfl
  · -- with one: the best rate is 0
    have h1 := hone b hb.le k x hx
    rw [ex, heq k] at h1
    have h2 := (far_sum hB (h k hne) hb.le).2 hb
    have hx0 : x = 0 := by
      by_contra hne
      have := mul_neg_of_pos_of_neg (lt_of_le_of_ne hx.1 (Ne.symm hne)) h2
      linarith
    subst hx0
    rw [← ex, top_from k b' (zs k)]
    refine le_trans (le_of_eq ?_) ((oneTop_reached (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun i _ => exp_pos _) hTb).choose_spec.2.2.1 0
      ⟨le_rfl, fun i hi => by have h3 := hx.2 i hi; rw [zero_mul, add_zero] at h3 ⊢; exact h3⟩)
    simp [oneLik]

end Surpyval.ExcessLimits

#print axioms Surpyval.ExcessLimits.excess_limits
#print axioms Surpyval.ExcessLimits.excess_best_if_above
#print axioms Surpyval.ExcessLimits.excess_none_if_below
#print axioms Surpyval.ExcessLimits.excess_far_ceiling
#print axioms Surpyval.ExcessLimits.excess_far_below
