import SurpyvalProofs.LogisticPath
import SurpyvalProofs.LateEntry
import SurpyvalProofs.CeilingRows

/-!
# The LogLogistic and the Logistic with one entry age have one peak at most

**Theorem 7a** of `docs/proofs/truncated.rst`. The rows are failures at known ages and units still running, all under watch from the same age `l` on. With SurPyval's `LogLogistic` (`loglogistic_flat_best`, `loglogistic_top_best`, `loglogistic_best_iff`) and `Logistic`
(`logistic_flat_best`, `logistic_best_iff`).
-/

open Real Set Filter Topology

namespace Surpyval

namespace Sample

variable {ι : Type*} [Fintype ι] {s : Sample ι}

/-- `W(a)` of the page. -/
noncomputable def W (s : Sample ι) (a : ℝ) : ℝ := ∑ i, s.m i * exp (-(a * s.t i))

/-- One time explains every unit: all failures are at it, and nobody was seen later. -/
def OneTime (s : Sample ι) : Prop := ∃ T0, ∀ i, s.t i ≤ T0 ∧ (s.d i = 1 → s.t i = T0)

variable (h : s.Good)
include h

lemma W_anti : StrictAnti s.W := by
  intro a b hab
  obtain ⟨i, -⟩ := h.2
  refine Finset.sum_lt_sum_of_nonempty ⟨i, Finset.mem_univ i⟩ fun j _ => mul_lt_mul_of_pos_left (exp_lt_exp.mpr ?_) (m_pos h j)
  have := (h.1 j).2.2; nlinarith

lemma W_there : ∃! a, 0 < a ∧ s.W a = s.N := by
  have c : Continuous s.W := by unfold W; fun_prop
  have l1 : Tendsto s.W atTop (𝓝 0) := by
    have : Tendsto s.W atTop (𝓝 (∑ i, s.m i * 0)) := tendsto_finsetSum _ fun i _ =>
      ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (h.1 i).2.2))).const_mul (s.m i)
    simpa using this
  have w0 : s.W 0 = s.N + s.D := by unfold W; simp [m_sum]
  obtain ⟨b, hb⟩ := (l1.eventually (gt_mem_nhds (N_pos h))).exists
  obtain ⟨a, ha⟩ := mem_range_of_exists_le_of_exists_ge c ⟨b, hb.le⟩ ⟨0, by rw [w0]; linarith [D_pos h]⟩
  refine ⟨a, ⟨?_, ha⟩, fun b hb => (W_anti h).injective (hb.2.trans ha.symm)⟩
  by_contra hc
  have := (W_anti h).antitone (not_lt.mp hc); rw [w0, ha] at this; linarith [D_pos h]

omit h in
lemma inV_zero (a : ℝ) : s.inV a 0 = s.W a - s.N := by
  have e : ∑ i, s.m i * (s.z i a 0 / (1 + s.z i a 0)) = ∑ i, s.m i - s.W a := by
    unfold W; rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (exp_pos (a * s.t i)).ne'
    unfold z; rw [exp_zero, one_mul, add_sub_cancel, exp_neg]; field_simp
  unfold inV; rw [e, m_sum]; ring

/-- **Step 1.** The best `v` is below 0 exactly for `a > a0`. -/
lemma place_neg_iff {a : ℝ} (ha : 0 < a) : (s.place a < 0 ↔ s.W a < s.N) ∧ (s.W a = s.N → s.place a = 0) := by
  have e := place_spec h ha
  have k := inV_zero (s := s) a
  refine ⟨⟨fun hp => ?_, fun hw => ?_⟩, fun hw => ?_⟩
  · have := inV_anti h ha hp; linarith
  · by_contra hc
    have := (inV_anti h ha).antitone (not_lt.mp hc); linarith
  · exact ((place_iff h ha).mp (by rw [k, hw, sub_self])).symm

/-- At `a0` the slope along the path is that of the exponential law. -/
lemma along_start {a0 : ℝ} (h0 : 0 < a0) (hW : s.W a0 = s.N) : s.along a0 = s.D / a0 - s.T := by
  unfold along
  rw [(place_neg_iff h h0).2 hW]
  have e : ∑ i, s.m i * (s.t i * ((s.z i a0 0 + exp 0) / (1 + s.z i a0 0))) = ∑ i, s.m i * s.t i := Finset.sum_congr rfl fun i _ => by
    have := z_pos h i h0 0
    rw [exp_zero, add_comm (s.z i a0 0) 1, div_self (by linarith), mul_one]
  unfold inA; rw [e, mt_sum]; ring

/-- If one time explains all, no law is the best. -/
lemma one_time_far (ho : s.OneTime) (c : ℝ) : ∃ a v, 0 < a ∧ v < 0 ∧ c < s.lik a v := by
  obtain ⟨T0, hT⟩ := ho
  have T0p : 0 < T0 := by obtain ⟨i, -⟩ := h.2; exact (h.1 i).2.2.trans_le (hT i).1
  have low : ∀ a, 0 < a → s.D * log a - (s.N + s.D) * log 2 ≤ s.lik a (-(a * T0)) := fun a ha => by
    have eT : s.Tf = s.D * T0 := by
      unfold Tf D; rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rcases (h.1 i).2.1 with e | e
      · rw [e]; ring
      · rw [(hT i).2 e]
    have u : ∑ i, s.m i * log (1 + s.z i a (-(a * T0))) ≤ ∑ i, s.m i * log 2 := by
      refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (by linarith [z_pos h i ha (-(a * T0))]) ?_) (m_pos h i).le
      have e : s.z i a (-(a * T0)) = exp (-(a * T0) + a * s.t i) - exp (-(a * T0)) := by unfold z; rw [exp_add]; ring
      have : exp (-(a * T0) + a * s.t i) ≤ 1 := exp_le_one_iff.mpr (by nlinarith [(hT i).1])
      rw [e]; linarith [exp_pos (-(a * T0))]
    rw [← Finset.sum_mul, m_sum] at u
    unfold lik; rw [eT]; linarith
  have lim : Tendsto (fun a => s.D * log a - (s.N + s.D) * log 2) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.const_mul_atTop (D_pos h))
  obtain ⟨a, ha, hc⟩ := ((eventually_gt_atTop 0).and (lim.eventually_gt_atTop c)).exists
  exact ⟨a, _, ha, by nlinarith, hc.trans_le (low a ha)⟩

/-- If none does, the likelihood goes down for `a` far out. -/
lemma far_down (ho : ¬s.OneTime) {a0 : ℝ} (h0 : 0 < a0) : ∃ κ K : ℝ, 0 < κ ∧ ∀ a, a0 ≤ a → ∀ v, s.lik a v ≤ s.D * log a - κ * a + K := by
  classical
  obtain ⟨j, -, hj⟩ := Finset.exists_max_image Finset.univ s.t ⟨h.2.choose, Finset.mem_univ _⟩
  obtain ⟨i, hi, hij⟩ : ∃ i, s.d i = 1 ∧ s.t i < s.t j := by
    by_contra hc
    push Not at hc
    exact ho ⟨s.t j, fun i => ⟨hj i (Finset.mem_univ i), fun hd => le_antisymm (hj i (Finset.mem_univ i)) (hc i hd)⟩⟩
  have hne : i ≠ j := fun e => by rw [e] at hij; exact lt_irrefl _ hij
  set ε := min (s.n i) (s.n j) with hε
  have ε0 : 0 < ε := lt_min (h.1 i).1 (h.1 j).1
  -- a share of the early failure is moved to the last one
  set c : ι → ℝ := fun k => s.n k * s.d k + ((if k = j then ε else 0) - (if k = i then ε else 0)) with hc
  have c0 : ∀ k, 0 ≤ c k ∧ c k ≤ s.m k := fun k => by
    obtain ⟨hn, hd, -⟩ := h.1 k
    have nd : 0 ≤ s.n k * s.d k := by rcases hd with e | e <;> rw [e] <;> linarith
    simp only [hc, m]
    by_cases k1 : k = j
    · subst k1
      rw [ite_eq_left rfl, ite_eq_right (Ne.symm hne)]
      exact ⟨by linarith, by linarith [min_le_right (s.n i) (s.n k)]⟩
    · by_cases k2 : k = i
      · subst k2
        rw [ite_eq_right k1, ite_eq_left rfl, hi]
        exact ⟨by linarith [min_le_left (s.n k) (s.n j)], by linarith⟩
      · rw [ite_eq_right k1, ite_eq_right k2]; exact ⟨by linarith, by linarith⟩
  have sumc : ∑ k, c k = s.D := by
    simp only [hc]; rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]; simp [D]
  have sumct : ∑ k, c k * s.t k = s.Tf + ε * (s.t j - s.t i) := by
    have : ∀ k, c k * s.t k = s.n k * s.d k * s.t k + ((if k = j then ε * s.t k else 0) - (if k = i then ε * s.t k else 0)) := fun k => by
      simp only [hc]; split_ifs <;> ring
    rw [Finset.sum_congr rfl fun k _ => this k, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    simp [Tf]; ring
  refine ⟨ε * (s.t j - s.t i), -∑ k, c k * log (1 - exp (-(a0 * s.t k))), mul_pos ε0 (by linarith), fun a ha v => ?_⟩
  have ap := h0.trans_le ha
  have each : ∀ k, c k * v + a * (c k * s.t k) + c k * log (1 - exp (-(a0 * s.t k))) ≤ s.m k * log (1 + s.z k a v) := fun k => by
    have tk := (h.1 k).2.2
    have zk := z_pos h k ap v
    have q0 : 0 < 1 - exp (-(a0 * s.t k)) := by
      have : exp (-(a0 * s.t k)) < 1 := exp_lt_one_iff.mpr (by nlinarith [mul_pos h0 tk])
      linarith
    have q1 : 1 - exp (-(a0 * s.t k)) ≤ 1 - exp (-(a * s.t k)) := by
      have : exp (-(a * s.t k)) ≤ exp (-(a0 * s.t k)) := exp_le_exp.mpr (by nlinarith)
      linarith
    have e : s.z k a v = exp v * (exp (a * s.t k) * (1 - exp (-(a * s.t k)))) := by
      unfold z; rw [mul_sub (exp (a * s.t k)), ← exp_add]; simp
    have l1 : v + a * s.t k + log (1 - exp (-(a0 * s.t k))) ≤ log (1 + s.z k a v) := by
      have : log (s.z k a v) = v + (a * s.t k + log (1 - exp (-(a * s.t k)))) := by
        rw [e, log_mul (exp_pos _).ne' (mul_pos (exp_pos _) (q0.trans_le q1)).ne', log_mul (exp_pos _).ne' (q0.trans_le q1).ne', log_exp, log_exp]
      linarith [log_le_log q0 q1, log_le_log zk (by linarith : s.z k a v ≤ 1 + s.z k a v)]
    have l2 : 0 ≤ log (1 + s.z k a v) := log_nonneg (by linarith)
    calc c k * v + a * (c k * s.t k) + c k * log (1 - exp (-(a0 * s.t k))) = c k * (v + a * s.t k + log (1 - exp (-(a0 * s.t k)))) := by ring
      _ ≤ c k * log (1 + s.z k a v) := mul_le_mul_of_nonneg_left l1 (c0 k).1
      _ ≤ _ := mul_le_mul_of_nonneg_right (c0 k).2 l2
  have sum := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => each k
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, sumc, sumct] at sum
  unfold lik; linarith

/-- **Step 4.** There is a point with `v < 0` at which both slopes are 0 exactly if `a0 < H` and no one time explains every unit. -/
theorem exists_iff {a0 : ℝ} (h0 : 0 < a0) (hW : s.W a0 = s.N) :
    (∃ a v, 0 < a ∧ v < 0 ∧ s.inA a v = 0 ∧ s.inV a v = 0) ↔ a0 < s.D / s.T ∧ ¬s.OneTime := by
  have T0 := T_pos h
  have start := along_start h h0 hW
  have cond : a0 < s.D / s.T ↔ 0 < s.along a0 := by
    rw [start, lt_div_iff₀ T0, sub_pos, lt_div_iff₀ h0, mul_comm]
  constructor
  · rintro ⟨a, v, ha, hv, hA, hV⟩
    have ev := (place_iff h ha).mp hV
    have e0 : s.along a = 0 := by unfold along; rw [← ev]; exact hA
    have lt : a0 < a := by
      have : s.W a < s.W a0 := by rw [hW]; exact (place_neg_iff h ha).1.mp (ev ▸ hv)
      exact (W_anti h).lt_iff_gt.mp this
    refine ⟨cond.mpr (e0 ▸ path_falls h h0 ha lt), fun ho => ?_⟩
    obtain ⟨a', v', ha', -, k⟩ := one_time_far h ho (s.lik a v)
    by_cases q : a' ≠ a ∨ v' ≠ v
    · exact absurd (flat_best h ha hA hV ha' q) (not_lt.mpr k.le)
    · push Not at q; rw [q.1, q.2] at k; exact lt_irrefl _ k
  · rintro ⟨hH, ho⟩
    have up := cond.mp hH
    obtain ⟨κ, K, hκ, far⟩ := far_down h ho h0
    have lim : Tendsto (fun a : ℝ => s.D * log a - κ * a + K) atTop atBot := by
      have k1 : Tendsto (fun a : ℝ => a * (s.D * (log a / a) - κ)) atTop atBot := by
        have : Tendsto (fun a : ℝ => s.D * (log a / a) - κ) atTop (𝓝 (s.D * 0 - κ)) := ((isLittleO_log_id_atTop.tendsto_div_nhds_zero).const_mul s.D).sub_const κ
        exact tendsto_id.atTop_mul_neg (by linarith) this
      refine tendsto_atBot_add_const_right _ K (k1.congr' ?_)
      filter_upwards [eventually_gt_atTop 0] with a ha
      field_simp
    obtain ⟨b, hb, hlow⟩ := ((eventually_gt_atTop a0).and (lim.eventually_lt_atBot (s.lik a0 (s.place a0)))).exists
    have G : s.lik b (s.place b) < s.lik a0 (s.place a0) := (far b hb.le _).trans_lt hlow
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope (fun a => s.lik a (s.place a)) s.along hb
      (fun x hx => (hasDeriv_top h (h0.trans_le hx.1)).continuousAt.continuousWithinAt) fun x hx => hasDeriv_top h (h0.trans hx.1)
    have down : s.along x < 0 := by rw [e]; exact div_neg_of_neg_of_pos (by linarith) (by linarith)
    have cont : ContinuousOn s.along (Icc a0 x) := fun y hy => by
      obtain ⟨g, -, hg⟩ := hasDeriv_along h (h0.trans_le hy.1); exact hg.continuousAt.continuousWithinAt
    obtain ⟨a, ha, e0⟩ := intermediate_value_Icc' hx.1.le cont ⟨down.le, up.le⟩
    have ap := h0.trans_le ha.1
    have ne : a0 < a := lt_of_le_of_ne ha.1 fun q => by rw [← q] at e0; linarith
    exact ⟨a, s.place a, ap, (place_neg_iff h ap).1.mpr (hW ▸ W_anti h ne), e0, place_spec h ap⟩

end Sample

/-! ## Rows -/

/-- `y` and `exp` of the place of the entry, as the numbers of `LogisticPath.lean`: the log of the chance to have failed by then. -/
noncomputable def atEntry (c : ℝ) : ℝ := c - log (1 + exp c)

lemma atEntry_neg (c : ℝ) : atEntry c < 0 := by
  have := log_lt_log (exp_pos c) (by linarith : exp c < 1 + exp c)
  rw [log_exp] at this; unfold atEntry; linarith

lemma hasDeriv_atEntry (c : ℝ) : HasDerivAt atEntry (1 / (1 + exp c)) c := by
  have p := exp_pos c
  refine ((hasDerivAt_id c).sub (((hasDerivAt_exp c).const_add 1).log (by linarith))).congr_deriv ?_
  field_simp; ring

lemma atEntry_onto {v : ℝ} (hv : v < 0) : ∃ c, atEntry c = v := by
  have e1 : exp v < 1 := exp_lt_one_iff.mpr hv
  have e0 : 0 < 1 - exp v := by linarith
  refine ⟨v - log (1 - exp v), ?_⟩
  unfold atEntry
  rw [exp_sub, exp_log e0, show 1 + exp v / (1 - exp v) = (1 - exp v)⁻¹ by field_simp; ring, log_inv]; ring

lemma atEntry_mono : StrictMono atEntry := strictMono_of_deriv_pos fun c => by
  rw [(hasDeriv_atEntry c).deriv]; have := exp_pos c; positivity

/-- All rows are failures at known ages or units still running, all under watch from `l` on, for some time, and there is a failure. -/
structure OneEntry (rows : List Row) (l : ℝ) : Prop where
  followed : ∀ row ∈ rows, row.Followed
  weight : ∀ row ∈ rows, 0 < row.n
  entry : ∀ row ∈ rows, row.l = l
  later : ∀ row ∈ rows, l < row.last
  failure : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x

/-- The rows as a `Sample`, with the times on the scale `g`. -/
noncomputable def sampleOn (g : ℝ → ℝ) (rows : List Row) (l : ℝ) : Sample (Fin rows.length) where
  n i := (rows.get i).n
  d i := (rows.get i).exact
  t i := g (rows.get i).last - g l

lemma sum_get (rows : List Row) (f : Row → ℝ) : ∑ i : Fin rows.length, f (rows.get i) = (rows.map f).sum := by
  conv_rhs => rw [← List.ofFn_get (l := rows), List.map_ofFn, List.sum_ofFn]
  rfl

lemma exact_or (row : Row) : (row.exact = 0 ∨ row.exact = 1) ∧ (row.exact = 1 ↔ ∃ x, row.seen = .failedAt x) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [Row.exact]

lemma sum_map_less {α : Type*} (rows : List α) (u v : α → ℝ) : (rows.map fun x => u x - v x).sum = (rows.map u).sum - (rows.map v).sum := by
  induction rows with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; ring

section Rows

variable {rows : List Row} {l : ℝ} (h : OneEntry rows l) {g : ℝ → ℝ} (hg : ∀ x, l < x → g l < g x)
include h hg

lemma sampleOn_good : (sampleOn g rows l).Good := by
  refine ⟨fun i => ⟨h.weight _ (List.get_mem _ _), (exact_or _).1, sub_pos.mpr (hg _ (h.later _ (List.get_mem _ _)))⟩, ?_⟩
  obtain ⟨row, hr, hx⟩ := h.failure
  obtain ⟨i, rfl⟩ := List.get_of_mem hr
  exact ⟨i, (exact_or _).2.mpr hx⟩

omit h hg in
/-- The log-likelihood with `a` one over the spread and `c` the place of the entry in spreads. -/
lemma sampleOn_lik (g : ℝ → ℝ) (a c : ℝ) : (sampleOn g rows l).lik a (atEntry c) =
    (rows.map fun row => row.n * (row.exact * (log a + (a * (g row.last - g l) + c)) - (1 + row.exact) * log (1 + exp (a * (g row.last - g l) + c)) + log (1 + exp c))).sum := by
  rw [← sum_get]
  have ec : 0 < 1 + exp c := by linarith [exp_pos c]
  have each : ∀ i : Fin rows.length, log (1 + (sampleOn g rows l).z i a (atEntry c)) = log (1 + exp (a * (g (rows.get i).last - g l) + c)) - log (1 + exp c) := fun i => by
    have p := exp_pos (a * (g (rows.get i).last - g l) + c)
    rw [← log_div (by linarith) ec.ne']
    congr 1
    unfold Sample.z atEntry sampleOn
    simp only
    rw [exp_sub, exp_log ec, exp_add]; field_simp; ring
  unfold Sample.lik
  rw [Finset.sum_congr rfl fun i _ => by rw [each i]]
  unfold Sample.D Sample.Tf Sample.m
  rw [Finset.sum_mul, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [sampleOn, atEntry]; ring

/-- `a0 < H` in the page's words, `H` the rate of the best exponential law. -/
lemma rate_iff_page {a0 : ℝ} (hW : (rows.map fun row => row.n * (1 + row.exact) * exp (-(a0 * (g row.last - g l)))).sum = (rows.map fun row => row.n).sum) (H : ℝ) :
    a0 < H ↔ (rows.map fun row => row.n * row.exact * exp (-(H * (g row.last - g l)))).sum < (rows.map fun row => row.n * (1 - exp (-(H * (g row.last - g l))))).sum := by
  have good := sampleOn_good h hg
  have w : ∀ a, (sampleOn g rows l).W a = (rows.map fun row => row.n * (1 + row.exact) * exp (-(a * (g row.last - g l)))).sum := fun a => by rw [← sum_get]; rfl
  rw [← (Sample.W_anti good).lt_iff_gt, w, w, hW]
  have e : (rows.map fun row => row.n * (1 + row.exact) * exp (-(H * (g row.last - g l)))).sum =
      (rows.map fun row => row.n * row.exact * exp (-(H * (g row.last - g l)))).sum + ((rows.map fun row => row.n).sum -
        (rows.map fun row => row.n * (1 - exp (-(H * (g row.last - g l))))).sum) := by
    rw [← sum_map_less, ← List.sum_map_add]
    exact congrArg List.sum (List.map_congr_left fun row _ => by ring)
  rw [e]; constructor <;> intro k <;> linarith

/-- There is one such `a0`. -/
lemma root_there : ∃ a0, 0 < a0 ∧ (rows.map fun row => row.n * (1 + row.exact) * exp (-(a0 * (g row.last - g l)))).sum = (rows.map fun row => row.n).sum := by
  obtain ⟨a0, ⟨h0, k⟩, -⟩ := Sample.W_there (sampleOn_good h hg)
  refine ⟨a0, h0, ?_⟩
  rw [← sum_get, ← sum_get]; exact k

/-- The condition of Theorem 7a in the rows. -/
lemma sampleOn_exists {a0 : ℝ} (h0 : 0 < a0)
    (hW : (rows.map fun row => row.n * (1 + row.exact) * exp (-(a0 * (g row.last - g l)))).sum = (rows.map fun row => row.n).sum) :
    (∃ a v, 0 < a ∧ v < 0 ∧ (sampleOn g rows l).inA a v = 0 ∧ (sampleOn g rows l).inV a v = 0) ↔
      a0 < (rows.map fun row => row.n * row.exact).sum / (rows.map fun row => row.n * (g row.last - g l)).sum ∧
        ¬∃ T0, ∀ row ∈ rows, g row.last ≤ T0 ∧ (row.exact = 1 → g row.last = T0) := by
  rw [Sample.exists_iff (sampleOn_good h hg) h0 (by
    unfold Sample.W Sample.N Sample.m
    rw [← sum_get rows fun row => row.n * (1 + row.exact) * exp (-(a0 * (g row.last - g l))), ← sum_get rows fun row => row.n] at hW
    exact hW)]
  have e1 : (sampleOn g rows l).D = (rows.map fun row => row.n * row.exact).sum := by rw [← sum_get]; rfl
  have e2 : (sampleOn g rows l).T = (rows.map fun row => row.n * (g row.last - g l)).sum := by rw [← sum_get]; rfl
  rw [e1, e2]
  refine and_congr_right fun _ => not_congr ?_
  constructor
  · rintro ⟨T0, hT⟩
    refine ⟨T0 + g l, fun row hr => ?_⟩
    obtain ⟨i, rfl⟩ := List.get_of_mem hr
    have := hT i
    simp only [sampleOn] at this
    exact ⟨by linarith [this.1], fun hx => by linarith [this.2 hx]⟩
  · rintro ⟨T0, hT⟩
    refine ⟨T0 - g l, fun i => ?_⟩
    have := hT _ (List.get_mem rows i)
    simp only [sampleOn]
    exact ⟨by linarith [this.1], fun hx => by rw [this.2 hx]⟩

end Rows

/-! ## The LogLogistic -/

/-- The chance to live longer than `x` (`LogLogistic.sf`), and the density (`LogLogistic.df`). -/
noncomputable def llSurv (alpha beta x : ℝ) : ℝ := 1 / (1 + (x / alpha) ^ beta)
noncomputable def llDens (alpha beta x : ℝ) : ℝ := beta / alpha * (x / alpha) ^ (beta - 1) / (1 + (x / alpha) ^ beta) ^ 2

/-- The log-likelihood of failures at known ages and units still running, each given that it lived to its age of entry. -/
noncomputable def llLik (rows : List Row) (alpha beta : ℝ) : ℝ := (rows.map fun row => match row.seen with
  | .failedAt x => row.n * (log (llDens alpha beta x) - log (llSurv alpha beta row.l))
  | .running x => row.n * (log (llSurv alpha beta x) - log (llSurv alpha beta row.l))
  | _ => 0).sum

def IsLLBest (rows : List Row) (alpha beta : ℝ) : Prop := 0 < alpha ∧ 0 < beta ∧ ∀ a b, 0 < a → 0 < b → llLik rows a b ≤ llLik rows alpha beta

section LogLogistic

variable {rows : List Row} {l : ℝ} (h : OneEntry rows l) (hl : 0 < l)
include h hl

lemma llLik_eq {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) : llLik rows alpha beta =
    (sampleOn log rows l).lik beta (atEntry (beta * (log l - log alpha))) - (rows.map fun row => row.n * (row.exact * log row.last)).sum := by
  rw [sampleOn_lik, ← sum_map_less]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  have e := h.entry row hr
  have hx := hl.trans (h.later row hr)
  have pw : ∀ x : ℝ, 0 < x → (x / alpha) ^ beta = exp (beta * (log x - log alpha)) := fun x hx => by
    rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne', mul_comm]
  have su : ∀ x : ℝ, 0 < x → log (llSurv alpha beta x) = -log (1 + exp (beta * (log x - log alpha))) := fun x hx => by
    unfold llSurv; rw [pw x hx, one_div, log_inv]
  have ex : ∀ x : ℝ, beta * (log x - log l) + beta * (log l - log alpha) = beta * (log x - log alpha) := fun x => by ring
  obtain ⟨-, x, hs⟩ := h.followed row hr
  obtain ⟨seen, l', r, n⟩ := row
  simp only at e hs
  subst e
  rcases hs with rfl | rfl
  · simp only [Row.exact, Row.last] at hx ⊢
    rw [su _ hl, ex]
    have w := exp_pos (beta * (log x - log alpha))
    have : log (llDens alpha beta x) = log beta + beta * (log x - log alpha) - log x - 2 * log (1 + exp (beta * (log x - log alpha))) := by
      have e1 : llDens alpha beta x = beta * exp (beta * (log x - log alpha)) / x / (1 + exp (beta * (log x - log alpha))) ^ 2 := by
        unfold llDens
        rw [rpow_sub (div_pos hx ha), rpow_one, pw x hx]; field_simp
      rw [e1, log_div (by positivity) (by positivity), log_div (by positivity) hx.ne', log_mul hb.ne' w.ne', log_exp, log_pow]; push_cast; ring
    rw [this]; ring
  · simp only [Row.exact, Row.last] at hx ⊢
    rw [su _ hl, su _ hx, ex]; ring

/-- The slopes in `alpha` and `beta`, from those of `LogisticPath.lean`. -/
lemma ll_slopes {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) : ∃ c1 c2 : ℝ, c1 ≠ 0 ∧
    HasDerivAt (fun a => llLik rows a beta) ((sampleOn log rows l).inV beta (atEntry (beta * (log l - log alpha))) * c1) alpha ∧
    HasDerivAt (fun b => llLik rows alpha b) ((sampleOn log rows l).inA beta (atEntry (beta * (log l - log alpha))) +
      (sampleOn log rows l).inV beta (atEntry (beta * (log l - log alpha))) * c2) beta := by
  have good := sampleOn_good h (g := log) fun x hx => log_lt_log hl hx
  have c0 := exp_pos (beta * (log l - log alpha))
  have d1 : HasDerivAt (fun a => atEntry (beta * (log l - log a))) (1 / (1 + exp (beta * (log l - log alpha))) * (beta * (0 - alpha⁻¹))) alpha :=
    (hasDeriv_atEntry _).comp alpha (((hasDerivAt_const alpha (log l)).sub (hasDerivAt_log ha.ne')).const_mul beta)
  have d3 : HasDerivAt (fun b => atEntry (b * (log l - log alpha))) (1 / (1 + exp (beta * (log l - log alpha))) * (1 * (log l - log alpha))) beta :=
    (hasDeriv_atEntry _).comp beta ((hasDerivAt_id beta).mul_const _)
  refine ⟨_, _, ?_, (((Sample.deriv_v good hb _).1.comp alpha d1).sub_const _).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Ioi_mem_nhds ha) fun a ha => llLik_eq h hl ha hb),
    ((Sample.hasDeriv_lik good hb d3).sub_const _).congr_of_eventuallyEq (Filter.eventually_of_mem (Ioi_mem_nhds hb) fun b hb => llLik_eq h hl ha hb)⟩
  refine mul_ne_zero (by positivity) (mul_ne_zero hb.ne' ?_)
  rw [zero_sub]; exact neg_ne_zero.mpr (inv_ne_zero ha.ne')

lemma ll_flat {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (h1 : HasDerivAt (fun a => llLik rows a beta) 0 alpha) (h2 : HasDerivAt (fun b => llLik rows alpha b) 0 beta) :
    (sampleOn log rows l).inA beta (atEntry (beta * (log l - log alpha))) = 0 ∧ (sampleOn log rows l).inV beta (atEntry (beta * (log l - log alpha))) = 0 := by
  obtain ⟨c1, c2, hc, d1, d2⟩ := ll_slopes h hl ha hb
  have e1 := (mul_eq_zero.mp (h1.unique d1).symm).resolve_right hc
  have e2 := h2.unique d2
  rw [e1, zero_mul, add_zero] at e2
  exact ⟨e2.symm, e1⟩

/-- **Theorem 7a, one peak at most.** A point at which both slopes are 0 is above all others. -/
theorem loglogistic_flat_best {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (h1 : HasDerivAt (fun a => llLik rows a beta) 0 alpha)
    (h2 : HasDerivAt (fun b => llLik rows alpha b) 0 beta) {a b : ℝ} (ha' : 0 < a) (hb' : 0 < b) (hne : (a, b) ≠ (alpha, beta)) :
    llLik rows a b < llLik rows alpha beta := by
  have good := sampleOn_good h (g := log) fun x hx => log_lt_log hl hx
  obtain ⟨hA, hV⟩ := ll_flat h hl ha hb h1 h2
  rw [llLik_eq h hl ha hb, llLik_eq h hl ha' hb']
  refine sub_lt_sub_right (Sample.flat_best good hb hA hV hb' ?_) _
  by_contra hc
  push Not at hc
  obtain ⟨e1, e2⟩ := hc
  subst e1
  have := mul_left_cancel₀ hb'.ne' (atEntry_mono.injective e2)
  exact hne (by rw [log_injOn_pos (mem_Ioi.mpr ha') (mem_Ioi.mpr ha) (by linarith)])

/-- At a top both slopes are 0. -/
lemma ll_top_flat {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), llLik rows p.1 p.2 ≤ llLik rows alpha beta) :
    HasDerivAt (fun a => llLik rows a beta) 0 alpha ∧ HasDerivAt (fun b => llLik rows alpha b) 0 beta := by
  have t1 : IsLocalMax (fun a => llLik rows a beta) alpha := (Continuous.prodMk_left beta).continuousAt.eventually ht
  have t2 : IsLocalMax (fun b => llLik rows alpha b) beta := (Continuous.prodMk_right alpha).continuousAt.eventually ht
  obtain ⟨c1, c2, -, d1, d2⟩ := ll_slopes h hl ha hb
  have e1 := t1.hasDerivAt_eq_zero d1
  have e2 := t2.hasDerivAt_eq_zero d2
  rw [e1] at d1; rw [e2] at d2
  exact ⟨d1, d2⟩

/-- So a top is the best answer, and there is one at most. -/
theorem loglogistic_top_best {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), llLik rows p.1 p.2 ≤ llLik rows alpha beta)
    {a b : ℝ} (ha' : 0 < a) (hb' : 0 < b) (hne : (a, b) ≠ (alpha, beta)) : llLik rows a b < llLik rows alpha beta :=
  loglogistic_flat_best h hl ha hb (ll_top_flat h hl ha hb ht).1 (ll_top_flat h hl ha hb ht).2 ha' hb' hne

/-- **Theorem 7a, when there is a best answer.** `a0` is the root of `∑ n (1 + d) (x / l) ^ (- a0) = ∑ n` (`Sample.W_there`). There is one exactly if `a0` is below the number of failures over the sum of `n log (x / l)`, and no one age explains every row: not all failures are at the
greatest age at which anybody was seen. -/
theorem loglogistic_best_iff {a0 : ℝ} (h0 : 0 < a0)
    (hW : (rows.map fun row => row.n * (1 + row.exact) * exp (-(a0 * (log row.last - log l)))).sum = (rows.map fun row => row.n).sum) :
    (∃ alpha beta, IsLLBest rows alpha beta) ↔
      a0 < (rows.map fun row => row.n * row.exact).sum / (rows.map fun row => row.n * (log row.last - log l)).sum ∧
        ¬∃ T0, ∀ row ∈ rows, row.last ≤ T0 ∧ (row.exact = 1 → row.last = T0) := by
  have up : ∀ x, l < x → log l < log x := fun x hx => log_lt_log hl hx
  have good := sampleOn_good h up
  have same : (∃ T0, ∀ row ∈ rows, row.last ≤ T0 ∧ (row.exact = 1 → row.last = T0)) ↔ ∃ T0, ∀ row ∈ rows, log row.last ≤ T0 ∧ (row.exact = 1 → log row.last = T0) := by
    constructor
    · rintro ⟨T0, hT⟩
      exact ⟨log T0, fun row hr => ⟨log_le_log (hl.trans (h.later row hr)) (hT row hr).1, fun hx => by rw [(hT row hr).2 hx]⟩⟩
    · rintro ⟨T0, hT⟩
      refine ⟨exp T0, fun row hr => ?_⟩
      have p := hl.trans (h.later row hr)
      exact ⟨by rw [← exp_log p]; exact exp_le_exp.mpr (hT row hr).1, fun hx => by rw [← (hT row hr).2 hx, exp_log p]⟩
  rw [same, ← sampleOn_exists h up h0 hW]
  constructor
  · rintro ⟨alpha, beta, ha, hb, best⟩
    refine ⟨beta, atEntry (beta * (log l - log alpha)), hb, atEntry_neg _, ?_⟩
    have ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), llLik rows p.1 p.2 ≤ llLik rows alpha beta := by
      filter_upwards [prod_mem_nhds (Ioi_mem_nhds ha) (Ioi_mem_nhds hb)] with p hp using best _ _ hp.1 hp.2
    exact ll_flat h hl ha hb (ll_top_flat h hl ha hb ht).1 (ll_top_flat h hl ha hb ht).2
  · rintro ⟨a, v, ha, hv, hA, hV⟩
    obtain ⟨c, rfl⟩ := atEntry_onto hv
    have e : a * (log l - log (exp (log l - c / a))) = c := by rw [log_exp]; field_simp; ring
    refine ⟨exp (log l - c / a), a, exp_pos _, ha, fun a' b' ha' hb' => ?_⟩
    rw [llLik_eq h hl (exp_pos _) ha, llLik_eq h hl ha' hb', e]
    refine sub_le_sub_right ?_ _
    by_cases q : b' ≠ a ∨ atEntry (b' * (log l - log a')) ≠ atEntry c
    · exact (Sample.flat_best good ha hA hV hb' q).le
    · push Not at q; rw [q.2, q.1]

/-- **Theorem 7a in the words of the page**: `H` is the rate of the best exponential law, and the last condition is `D > 0`. -/
theorem loglogistic_best_iff_page : (∃ alpha beta, IsLLBest rows alpha beta) ↔
    (¬∃ T0, ∀ row ∈ rows, row.last ≤ T0 ∧ (row.exact = 1 → row.last = T0)) ∧
      (rows.map fun row => row.n * row.exact * exp (-((rows.map fun row => row.n * row.exact).sum / (rows.map fun row => row.n * (log row.last - log l)).sum * (log row.last - log l)))).sum <
        (rows.map fun row => row.n * (1 - exp (-((rows.map fun row => row.n * row.exact).sum / (rows.map fun row => row.n * (log row.last - log l)).sum * (log row.last - log l))))).sum := by
  have up : ∀ x, l < x → log l < log x := fun x hx => log_lt_log hl hx
  obtain ⟨a0, h0, hW⟩ := root_there h up
  rw [loglogistic_best_iff h hl h0 hW, rate_iff_page h up hW, and_comm]

end LogLogistic

/-! ## The Logistic -/

/-- The chance to live longer than `x` (`Logistic.sf`), and the density (`Logistic.df`). -/
noncomputable def logisSurv (mu sigma x : ℝ) : ℝ := 1 / (1 + exp ((x - mu) / sigma))
noncomputable def logisDens (mu sigma x : ℝ) : ℝ := exp ((x - mu) / sigma) / (1 + exp ((x - mu) / sigma)) ^ 2 / sigma

/-- The log-likelihood of failures at known ages and units still running, each given that it lived to its age of entry. The ages can be any numbers. -/
noncomputable def logisLik (rows : List Row) (mu sigma : ℝ) : ℝ := (rows.map fun row => match row.seen with
  | .failedAt x => row.n * (log (logisDens mu sigma x) - log (logisSurv mu sigma row.l))
  | .running x => row.n * (log (logisSurv mu sigma x) - log (logisSurv mu sigma row.l))
  | _ => 0).sum

def IsLogisBest (rows : List Row) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ m s, 0 < s → logisLik rows m s ≤ logisLik rows mu sigma

section Logistic

variable {rows : List Row} {l : ℝ} (h : OneEntry rows l)
include h

lemma logisLik_eq (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) : logisLik rows mu sigma = (sampleOn id rows l).lik (1 / sigma) (atEntry (1 / sigma * (l - mu))) := by
  rw [sampleOn_lik]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  have e := h.entry row hr
  have su : ∀ x : ℝ, log (logisSurv mu sigma x) = -log (1 + exp (1 / sigma * (x - mu))) := fun x => by
    unfold logisSurv; rw [one_div (1 + _), log_inv, show (x - mu) / sigma = 1 / sigma * (x - mu) by ring]
  have ex : ∀ x : ℝ, 1 / sigma * (id x - id l) + 1 / sigma * (l - mu) = 1 / sigma * (x - mu) := fun x => by simp only [id]; ring
  obtain ⟨-, x, hx⟩ := h.followed row hr
  obtain ⟨seen, l', r, n⟩ := row
  simp only at e hx
  subst e
  rcases hx with rfl | rfl
  · simp only [Row.exact, Row.last]
    rw [su, ex]
    have w := exp_pos (1 / sigma * (x - mu))
    have : log (logisDens mu sigma x) = log (1 / sigma) + 1 / sigma * (x - mu) - 2 * log (1 + exp (1 / sigma * (x - mu))) := by
      unfold logisDens
      rw [show (x - mu) / sigma = 1 / sigma * (x - mu) by ring, log_div (by positivity) hs.ne', log_div w.ne' (by positivity), log_exp, log_pow, one_div sigma, log_inv]
      push_cast; ring
    rw [this]; ring
  · simp only [Row.exact, Row.last]
    rw [su, su, ex]; ring

lemma logis_slopes (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) : ∃ c1 c2 c3 : ℝ, c1 ≠ 0 ∧ c3 ≠ 0 ∧
    HasDerivAt (fun m => logisLik rows m sigma) ((sampleOn id rows l).inV (1 / sigma) (atEntry (1 / sigma * (l - mu))) * c1) mu ∧
    HasDerivAt (fun s => logisLik rows mu s) (((sampleOn id rows l).inA (1 / sigma) (atEntry (1 / sigma * (l - mu))) +
      (sampleOn id rows l).inV (1 / sigma) (atEntry (1 / sigma * (l - mu))) * c2) * c3) sigma := by
  have good := sampleOn_good h (g := id) fun x hx => hx
  have c0 := exp_pos (1 / sigma * (l - mu))
  have hb : 0 < 1 / sigma := by positivity
  have d1 : HasDerivAt (fun m => atEntry (1 / sigma * (l - m))) (1 / (1 + exp (1 / sigma * (l - mu))) * (1 / sigma * -1)) mu :=
    (hasDeriv_atEntry _).comp mu (((hasDerivAt_id mu).const_sub l).const_mul _)
  have d3 : HasDerivAt (fun b => atEntry (b * (l - mu))) (1 / (1 + exp (1 / sigma * (l - mu))) * (1 * (l - mu))) (1 / sigma) :=
    (hasDeriv_atEntry _).comp (1 / sigma) ((hasDerivAt_id _).mul_const _)
  have d5 : HasDerivAt (fun s : ℝ => 1 / s) (-(sigma ^ 2)⁻¹) sigma := by simpa only [one_div] using hasDerivAt_inv hs.ne'
  refine ⟨_, _, _, ?_, ?_, ((Sample.deriv_v good hb _).1.comp mu d1).congr_of_eventuallyEq (Eventually.of_forall fun m => logisLik_eq h m hs),
    (HasDerivAt.comp sigma (h := fun s : ℝ => 1 / s) (Sample.hasDeriv_lik good hb d3) d5).congr_of_eventuallyEq
      (Filter.eventually_of_mem (Ioi_mem_nhds hs) fun s hs => logisLik_eq h mu hs)⟩
  · exact mul_ne_zero (by positivity) (mul_ne_zero hb.ne' (by norm_num))
  · exact neg_ne_zero.mpr (inv_ne_zero (by positivity))

lemma logis_flat {mu sigma : ℝ} (hs : 0 < sigma) (h1 : HasDerivAt (fun m => logisLik rows m sigma) 0 mu) (h2 : HasDerivAt (fun s => logisLik rows mu s) 0 sigma) :
    (sampleOn id rows l).inA (1 / sigma) (atEntry (1 / sigma * (l - mu))) = 0 ∧ (sampleOn id rows l).inV (1 / sigma) (atEntry (1 / sigma * (l - mu))) = 0 := by
  obtain ⟨c1, c2, c3, hc, hc3, d1, d2⟩ := logis_slopes h mu hs
  have e1 := (mul_eq_zero.mp (h1.unique d1).symm).resolve_right hc
  have e2 := (mul_eq_zero.mp (h2.unique d2).symm).resolve_right hc3
  rw [e1, zero_mul, add_zero] at e2
  exact ⟨e2, e1⟩

/-- **Theorem 7a for the Logistic, one peak at most.** A point at which both slopes are 0 is above all others. -/
theorem logistic_flat_best {mu sigma : ℝ} (hs : 0 < sigma) (h1 : HasDerivAt (fun m => logisLik rows m sigma) 0 mu)
    (h2 : HasDerivAt (fun s => logisLik rows mu s) 0 sigma) {m s : ℝ} (hs' : 0 < s) (hne : (m, s) ≠ (mu, sigma)) : logisLik rows m s < logisLik rows mu sigma := by
  have good := sampleOn_good h (g := id) fun x hx => hx
  obtain ⟨hA, hV⟩ := logis_flat h hs h1 h2
  rw [logisLik_eq h mu hs, logisLik_eq h m hs']
  refine Sample.flat_best good (by positivity) hA hV (by positivity) ?_
  by_contra hc
  push Not at hc
  obtain ⟨e1, e2⟩ := hc
  have e3 : s = sigma := by rw [one_div, one_div] at e1; exact inv_injective e1
  subst e3
  have := mul_left_cancel₀ (one_div_pos.mpr hs').ne' (atEntry_mono.injective e2)
  exact hne (by rw [show m = mu by linarith])

lemma logis_top_flat {mu sigma : ℝ} (hs : 0 < sigma) (ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), logisLik rows p.1 p.2 ≤ logisLik rows mu sigma) :
    HasDerivAt (fun m => logisLik rows m sigma) 0 mu ∧ HasDerivAt (fun s => logisLik rows mu s) 0 sigma := by
  have t1 : IsLocalMax (fun a => logisLik rows a sigma) mu := (Continuous.prodMk_left sigma).continuousAt.eventually ht
  have t2 : IsLocalMax (fun b => logisLik rows mu b) sigma := (Continuous.prodMk_right mu).continuousAt.eventually ht
  obtain ⟨c1, c2, c3, -, -, d1, d2⟩ := logis_slopes h mu hs
  have e1 := t1.hasDerivAt_eq_zero d1
  have e2 := t2.hasDerivAt_eq_zero d2
  rw [e1] at d1; rw [e2] at d2
  exact ⟨d1, d2⟩

/-- So a top is the best answer, and there is one at most. -/
theorem logistic_top_best {mu sigma : ℝ} (hs : 0 < sigma) (ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), logisLik rows p.1 p.2 ≤ logisLik rows mu sigma)
    {m s : ℝ} (hs' : 0 < s) (hne : (m, s) ≠ (mu, sigma)) : logisLik rows m s < logisLik rows mu sigma :=
  logistic_flat_best h hs (logis_top_flat h hs ht).1 (logis_top_flat h hs ht).2 hs' hne

/-- **Theorem 7a for the Logistic, when there is a best answer**, as `loglogistic_best_iff` with the ages in the place of their logs. -/
theorem logistic_best_iff {a0 : ℝ} (h0 : 0 < a0)
    (hW : (rows.map fun row => row.n * (1 + row.exact) * exp (-(a0 * (row.last - l)))).sum = (rows.map fun row => row.n).sum) :
    (∃ mu sigma, IsLogisBest rows mu sigma) ↔
      a0 < (rows.map fun row => row.n * row.exact).sum / (rows.map fun row => row.n * (row.last - l)).sum ∧
        ¬∃ T0, ∀ row ∈ rows, row.last ≤ T0 ∧ (row.exact = 1 → row.last = T0) := by
  have good := sampleOn_good h (g := id) fun x hx => hx
  refine Iff.trans ?_ (sampleOn_exists h (g := id) (fun x hx => hx) h0 hW)
  constructor
  · rintro ⟨mu, sigma, hs, best⟩
    refine ⟨1 / sigma, atEntry (1 / sigma * (l - mu)), by positivity, atEntry_neg _, ?_⟩
    have ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), logisLik rows p.1 p.2 ≤ logisLik rows mu sigma := by
      filter_upwards [prod_mem_nhds univ_mem (Ioi_mem_nhds hs)] with p hp using best _ _ hp.2
    exact logis_flat h hs (logis_top_flat h hs ht).1 (logis_top_flat h hs ht).2
  · rintro ⟨a, v, ha, hv, hA, hV⟩
    obtain ⟨c, rfl⟩ := atEntry_onto hv
    have e0 : 1 / (1 / a) = a := one_div_one_div a
    have e : 1 / (1 / a) * (l - (l - c / a)) = c := by rw [e0]; field_simp; ring
    refine ⟨l - c / a, 1 / a, by positivity, fun m s hs => ?_⟩
    rw [logisLik_eq h _ (by positivity : 0 < 1 / a), logisLik_eq h m hs, e, e0]
    by_cases q : 1 / s ≠ a ∨ atEntry (1 / s * (l - m)) ≠ atEntry c
    · exact (Sample.flat_best good ha hA hV (by positivity) q).le
    · push Not at q; rw [q.2, q.1]

theorem logistic_best_iff_page : (∃ mu sigma, IsLogisBest rows mu sigma) ↔
    (¬∃ T0, ∀ row ∈ rows, row.last ≤ T0 ∧ (row.exact = 1 → row.last = T0)) ∧
      (rows.map fun row => row.n * row.exact * exp (-((rows.map fun row => row.n * row.exact).sum / (rows.map fun row => row.n * (row.last - l)).sum * (row.last - l)))).sum <
        (rows.map fun row => row.n * (1 - exp (-((rows.map fun row => row.n * row.exact).sum / (rows.map fun row => row.n * (row.last - l)).sum * (row.last - l))))).sum := by
  obtain ⟨a0, h0, hW⟩ := root_there h (g := id) fun x hx => hx
  rw [logistic_best_iff h h0 hW, and_comm]
  exact and_congr_right fun _ => rate_iff_page h (g := id) (fun x hx => hx) hW _

end Logistic

end Surpyval

#print axioms Surpyval.logistic_top_best
#print axioms Surpyval.logistic_best_iff_page
#print axioms Surpyval.loglogistic_best_iff_page

#print axioms Surpyval.loglogistic_top_best
#print axioms Surpyval.loglogistic_best_iff
