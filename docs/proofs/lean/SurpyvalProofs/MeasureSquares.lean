import SurpyvalProofs.FirstPageMembers

/-!
# When there is a best answer by least squares

Lemma C and Theorem 16 of `docs/proofs/other_measures.rst` (`how="MSE"`). The data are the plotted points: different ages `x i` with the plotted chances `p i` of having failed by then,
which do not fall with age, are 0 or more and below 1, and the weights `w i` above 0. The points are numbered by any finite ordered set `ι`. The measure is
`S = Σ w i (F (x i) - p i) ^ 2`, to be made small.

The first part is for every law of the line at once (`Law`), the second for each family of the first page (`Family`), and the last writes it out for the two-parameter Weibull.

* `least_iff_no_worse` (Lemma C): there is a best answer exactly if some member is no worse than every flat law and every step.
* `least_iff` (Theorem 16, all of its cases in one line): there is one exactly if the `p i` are not all the same, and, where the first of them are 0, some member is no worse than
  the step at the first age `x j` with a chance above 0, which has `S_j = Σ_{i > j} w i (1 - p i) ^ 2`.
* `weibull_least_iff_no_worse`, `weibull_least_iff`, and the four cases by themselves: `weibull_none_of_level`, `weibull_least_of_first`, `weibull_none_of_last`, `weibull_least_iff_step`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureSquares

open FirstPageLaw FirstPageRows FirstPageFamilies FirstPageMembers

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [LinearOrder ι]

/-- The sum of the squares of the distances of the chances `F i` from the plotted ones. -/
noncomputable def loss (w p F : ι → ℝ) : ℝ := ∑ i, w i * (F i - p i) ^ 2

/-- What the plotted points are. (`y` is the age, or its log.) -/
structure Points (y w p : ι → ℝ) : Prop where
  rises : StrictMono y
  weight : ∀ i, 0 < w i
  mono : Monotone p
  nonneg : ∀ i, 0 ≤ p i
  below : ∀ i, p i < 1

/-- A flat law: the same chance at every age. -/
def flat (c : ℝ) : ι → ℝ := fun _ => c

/-- A step at the age `j`: the chance 0 before it, `q` at it, and 1 after it. -/
def step (j : ι) (q : ℝ) : ι → ℝ := fun i => if i < j then 0 else if i = j then q else 1

/-- The chances of the member `(a, b)`: `F (b y - a)`. -/
noncomputable def on (L : Law) (y : ι → ℝ) (θ : ℝ × ℝ) : ι → ℝ := fun i => L.F (θ.2 * y i - θ.1)

variable {L : Law} {y w p : ι → ℝ}

lemma loss_continuous : Continuous (loss w p) := by unfold loss; fun_prop

lemma loss_nonneg (h : ∀ i, 0 < w i) (F : ι → ℝ) : 0 ≤ loss w p F := Finset.sum_nonneg fun i _ => mul_nonneg (h i).le (sq_nonneg _)

/-! ## The limits of members -/

/-- Where the chance tends to a number inside (0, 1), so does `z`. -/
lemma z_tends {z : ℕ → ℝ} {q : ℝ} (hq : q ∈ Ioo (0 : ℝ) 1) (h : Tendsto (fun n => L.F (z n)) atTop (𝓝 q)) : ∃ z0, L.F z0 = q ∧ Tendsto z atTop (𝓝 z0) := by
  obtain ⟨z0, rfl⟩ : q ∈ range L.F := mem_range_of_exists_le_of_exists_ge L.continuous_F ((L.bot.eventually (gt_mem_nhds hq.1)).exists.imp fun _ h => h.le)
    ((L.top.eventually (lt_mem_nhds hq.2)).exists.imp fun _ h => h.le)
  exact ⟨z0, rfl, tendsto_order.mpr ⟨fun a ha => (h.eventually (lt_mem_nhds (L.F_mono ha))).mono fun n hn => L.F_mono.lt_iff_lt.mp hn,
    fun a ha => (h.eventually (gt_mem_nhds (L.F_mono ha))).mono fun n hn => L.F_mono.lt_iff_lt.mp hn⟩⟩

/-- A limit of members is a member, a flat law or a step. -/
lemma limit_is (hy : StrictMono y) {θ : ℕ → ℝ × ℝ} (hθ : ∀ n, 0 < (θ n).2) {v : ι → ℝ} (h : Tendsto (fun n => on L y (θ n)) atTop (𝓝 v)) :
    (∃ θ : ℝ × ℝ, 0 < θ.2 ∧ v = on L y θ) ∨ (∃ c ∈ Icc (0 : ℝ) 1, v = flat c) ∨ ∃ j, ∃ q ∈ Icc (0 : ℝ) 1, v = step j q := by
  have hi : ∀ i, Tendsto (fun n => L.F ((θ n).2 * y i - (θ n).1)) atTop (𝓝 (v i)) := tendsto_pi_nhds.mp h
  have v0 : ∀ i, 0 ≤ v i := fun i => ge_of_tendsto' (hi i) fun n => (L.F_pos _).le
  have v1 : ∀ i, v i ≤ 1 := fun i => le_of_tendsto' (hi i) fun n => (L.F_lt_one _).le
  have vm : Monotone v := fun i j hij => le_of_tendsto_of_tendsto' (hi i) (hi j) fun n =>
    L.F_mono.monotone (by have := mul_le_mul_of_nonneg_left (hy.monotone hij) (hθ n).le; linarith)
  by_cases two : ∃ i j, i < j ∧ v i ∈ Ioo (0 : ℝ) 1 ∧ v j ∈ Ioo (0 : ℝ) 1
  · -- two of the `z` have limits, and so have `b` and `a`
    obtain ⟨i, j, hij, h1, h2⟩ := two
    obtain ⟨zi, -, ti⟩ := z_tends h1 (hi i)
    obtain ⟨zj, -, tj⟩ := z_tends h2 (hi j)
    have hd : 0 < y j - y i := sub_pos.mpr (hy hij)
    have tb : Tendsto (fun n => (θ n).2) atTop (𝓝 ((zj - zi) / (y j - y i))) :=
      ((tj.sub ti).div_const (y j - y i)).congr fun n => by field_simp; ring
    set b := (zj - zi) / (y j - y i)
    have ta : Tendsto (fun n => (θ n).1) atTop (𝓝 (b * y i - zi)) := ((tb.mul_const (y i)).sub ti).congr fun n => by ring
    have b0 : 0 ≤ b := ge_of_tendsto' tb fun n => (hθ n).le
    have e : v = on L y (b * y i - zi, b) := by
      ext k
      exact tendsto_nhds_unique (hi k) ((L.continuous_F.tendsto _).comp ((tb.mul_const (y k)).sub ta))
    rcases b0.eq_or_lt with hb | hb
    · refine Or.inr (Or.inl ⟨L.F zi, ⟨(L.F_pos _).le, (L.F_lt_one _).le⟩, ?_⟩)
      rw [e, ← hb]; ext k; simp [on, flat]
    · exact Or.inl ⟨_, hb, e⟩
  · by_cases one : ∃ i, v i ∈ Ioo (0 : ℝ) 1
    · obtain ⟨i, h1⟩ := one
      refine Or.inr (Or.inr ⟨i, v i, ⟨v0 i, v1 i⟩, ?_⟩)
      ext k
      rcases lt_trichotomy k i with hk | rfl | hk
      · rw [step, ite_eq_left hk]
        by_contra h0
        exact two ⟨k, i, hk, ⟨lt_of_le_of_ne (v0 k) (Ne.symm h0), (vm hk.le).trans_lt h1.2⟩, h1⟩
      · simp [step]
      · rw [step, ite_eq_right hk.not_gt, ite_eq_right hk.ne']
        by_contra h0
        exact two ⟨i, k, hk, h1, h1.1.trans_le (vm hk.le), lt_of_le_of_ne (v1 k) h0⟩
    · have ends : ∀ k, v k ≠ 0 → v k = 1 := fun k hk => by
        by_contra h1
        exact one ⟨k, lt_of_le_of_ne (v0 k) (Ne.symm hk), lt_of_le_of_ne (v1 k) h1⟩
      by_cases all : ∀ k, v k ≠ 0
      · exact Or.inr (Or.inl ⟨1, by norm_num, funext fun k => ends k (all k)⟩)
      · push Not at all
        obtain ⟨k0, hk0⟩ := all
        have ne : (Finset.univ.filter fun k => v k = 0).Nonempty := ⟨k0, by simp [hk0]⟩
        set j := (Finset.univ.filter fun k => v k = 0).max' ne with hj
        have j0 : v j = 0 := (Finset.mem_filter.mp (Finset.max'_mem _ ne)).2
        refine Or.inr (Or.inr ⟨j, 0, by norm_num, ?_⟩)
        ext k
        rcases lt_trichotomy k j with hk | hk | hk
        · rw [step, ite_eq_left hk]; exact le_antisymm (j0 ▸ vm hk.le) (v0 k)
        · rw [hk, j0]; simp [step]
        · rw [step, ite_eq_right hk.not_gt, ite_eq_right hk.ne']
          refine ends k fun h0 => ?_
          exact absurd (Finset.le_max' _ k (by simp [h0])) (not_le.mpr hk)

/-- Members tend to each flat law with a chance inside (0, 1). -/
lemma to_flat (z m : ℝ) : Tendsto (fun b : ℝ => on L y (b * m - z, b)) (𝓝[>] 0) (𝓝 (flat (L.F z))) := by
  refine tendsto_pi_nhds.mpr fun i => ?_
  have c : Continuous fun b : ℝ => L.F (b * y i - (b * m - z)) := L.continuous_F.comp (by fun_prop)
  have := c.tendsto 0
  simp only [zero_mul, zero_sub, sub_neg_eq_add, zero_add] at this
  exact this.mono_left nhdsWithin_le_nhds

/-- And to each step, with any chance inside (0, 1) at its age. -/
lemma to_step (hy : StrictMono y) (j : ι) (z : ℝ) : Tendsto (fun b : ℝ => on L y (b * y j - z, b)) atTop (𝓝 (step j (L.F z))) := by
  refine tendsto_pi_nhds.mpr fun i => ?_
  have e : ∀ b : ℝ, b * y i - (b * y j - z) = z + b * (y i - y j) := fun b => by ring
  simp only [on, e]
  rcases lt_trichotomy i j with h | rfl | h
  · rw [step, ite_eq_left h]
    exact L.bot.comp (tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg (sub_neg.mpr (hy h))))
  · simp [step]
  · rw [step, ite_eq_right h.not_gt, ite_eq_right h.ne']
    exact L.top.comp (tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const (sub_pos.mpr (hy h))))

/-- What is so for the chances of `F` inside (0, 1), and is closed, is so for all from 0 to 1. -/
lemma of_inside {g : ℝ → ℝ} (hg : Continuous g) {s : ℝ} (h : ∀ z, s ≤ g (L.F z)) : ∀ q ∈ Icc (0 : ℝ) 1, s ≤ g q := by
  intro q hq
  have hc : IsClosed {q | s ≤ g q} := isClosed_le continuous_const hg
  have : Ioo (0 : ℝ) 1 ⊆ {q | s ≤ g q} := fun q hq => by
    obtain ⟨z, rfl⟩ : q ∈ range L.F := mem_range_of_exists_le_of_exists_ge L.continuous_F ((L.bot.eventually (gt_mem_nhds hq.1)).exists.imp fun _ h => h.le)
      ((L.top.eventually (lt_mem_nhds hq.2)).exists.imp fun _ h => h.le)
    exact h z
  have k := closure_minimal this hc
  rw [closure_Ioo zero_ne_one] at k
  exact k hq

lemma step_continuous (j : ι) : Continuous fun q : ℝ => (step j q : ι → ℝ) := by
  refine continuous_pi fun i => ?_
  unfold step
  split_ifs <;> fun_prop

/-- **Lemma C.** There is a best answer exactly if some member is no worse than every flat law and every step. -/
theorem least_iff_no_worse (hy : StrictMono y) :
    (∃ θ : ℝ × ℝ, 0 < θ.2 ∧ ∀ θ' : ℝ × ℝ, 0 < θ'.2 → loss w p (on L y θ) ≤ loss w p (on L y θ')) ↔
      ∃ θ : ℝ × ℝ, 0 < θ.2 ∧ (∀ c ∈ Icc (0 : ℝ) 1, loss w p (on L y θ) ≤ loss w p (flat c)) ∧ ∀ j, ∀ q ∈ Icc (0 : ℝ) 1, loss w p (on L y θ) ≤ loss w p (step j q) := by
  constructor
  · rintro ⟨θ, h0, h⟩
    refine ⟨θ, h0, of_inside (L := L) (g := fun c => loss w p (flat c)) (loss_continuous.comp (by unfold flat; fun_prop)) fun z => ?_,
      fun j => of_inside (L := L) (g := fun q => loss w p (step j q)) (loss_continuous.comp (step_continuous j)) fun z => ?_⟩
    · refine ge_of_tendsto ((loss_continuous.tendsto _).comp (to_flat (y := y) z 0)) ?_
      filter_upwards [self_mem_nhdsWithin] with b hb using h _ hb
    · refine ge_of_tendsto ((loss_continuous.tendsto _).comp (to_step hy j z)) ?_
      filter_upwards [eventually_gt_atTop 0] with b hb using h _ hb
  · rintro ⟨θ, h0, hf, hs⟩
    -- the least value on the closure of the members
    set K := closure (on L y '' {θ | 0 < θ.2}) with hK
    have sub : K ⊆ Icc (0 : ι → ℝ) 1 := closure_minimal (by
      rintro _ ⟨θ, -, rfl⟩
      exact ⟨fun i => (L.F_pos _).le, fun i => (L.F_lt_one _).le⟩) isClosed_Icc
    have cK : IsCompact K := isCompact_Icc.of_isClosed_subset isClosed_closure sub
    obtain ⟨v, hv, hmin⟩ := cK.exists_isMinOn ⟨_, subset_closure ⟨θ, h0, rfl⟩⟩ (loss_continuous (w := w) (p := p)).continuousOn
    have below : ∀ θ' : ℝ × ℝ, 0 < θ'.2 → loss w p v ≤ loss w p (on L y θ') := fun θ' h' => hmin (subset_closure ⟨θ', h', rfl⟩)
    obtain ⟨u, hu, tu⟩ := mem_closure_iff_seq_limit.mp hv
    choose t ht using hu
    have eu : u = fun n => on L y (t n) := funext fun n => (ht n).2.symm
    rw [eu] at tu
    rcases limit_is hy (fun n => (ht n).1) tu with ⟨θ₁, h1, rfl⟩ | ⟨c, hc, rfl⟩ | ⟨j, q, hq, rfl⟩
    · exact ⟨θ₁, h1, below⟩
    · exact ⟨θ, h0, fun θ' h' => (hf c hc).trans (below θ' h')⟩
    · exact ⟨θ, h0, fun θ' h' => (hs j q hq).trans (below θ' h')⟩

/-! ## A member below the flat laws, and one below a step -/

/-- Where the plotted chances are not all the same some member is better than every flat law. -/
lemma below_flats (h : Points y w p) (hne : ∃ i j, p i ≠ p j) : ∃ θ : ℝ × ℝ, 0 < θ.2 ∧ ∀ c, loss w p (on L y θ) < loss w p (flat c) := by
  obtain ⟨i0, j0, hne⟩ := hne
  have : Nonempty ι := ⟨i0⟩
  set W := ∑ i, w i with hW
  have W0 : 0 < W := Finset.sum_pos (fun i _ => h.weight i) Finset.univ_nonempty
  set m := (∑ i, w i * p i) / W with hm
  have em : ∑ i, w i * (m - p i) = 0 := by
    have : m * W = ∑ i, w i * p i := by rw [hm]; field_simp
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [← this]; ring
  -- one of them is below the mean and one above
  have lo : ∃ i, p i < m := by
    by_contra hn
    push Not at hn
    have z := (Finset.sum_eq_zero_iff_of_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (h.weight i).le (sub_nonpos.mpr (hn i))).mp em
    have k : ∀ i, p i = m := fun i => by
      have := (mul_eq_zero.mp (z i (Finset.mem_univ i))).resolve_left (h.weight i).ne'
      linarith
    exact hne ((k i0).trans (k j0).symm)
  have hi : ∃ i, m < p i := by
    by_contra hn
    push Not at hn
    have z := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (h.weight i).le (sub_nonneg.mpr (hn i))).mp em
    have k : ∀ i, p i = m := fun i => by
      have := (mul_eq_zero.mp (z i (Finset.mem_univ i))).resolve_left (h.weight i).ne'
      linarith
    exact hne ((k i0).trans (k j0).symm)
  obtain ⟨i1, h1⟩ := lo
  obtain ⟨i2, h2⟩ := hi
  have inside : m ∈ Ioo (0 : ℝ) 1 := ⟨(h.nonneg i1).trans_lt h1, h2.trans (h.below i2)⟩
  obtain ⟨z, hz⟩ : m ∈ range L.F := mem_range_of_exists_le_of_exists_ge L.continuous_F ((L.bot.eventually (gt_mem_nhds inside.1)).exists.imp fun _ h => h.le)
    ((L.top.eventually (lt_mem_nhds inside.2)).exists.imp fun _ h => h.le)
  -- the last age with a chance below the mean: the line turns there
  have ne : (Finset.univ.filter fun i => p i < m).Nonempty := ⟨i1, by simp [h1]⟩
  set j := (Finset.univ.filter fun i => p i < m).max' ne with hj
  have pj : p j < m := (Finset.mem_filter.mp (Finset.max'_mem _ ne)).2
  have after : ∀ i, m ≤ p i → j < i := fun i hi => by
    by_contra hn
    exact absurd (h.mono (not_lt.mp hn)) (not_le.mpr (pj.trans_le hi))
  have before : ∀ i, p i < m → i ≤ j := fun i hi => Finset.le_max' _ i (by simp [hi])
  have rise : 0 < ∑ i, w i * ((p i - m) * (y i - y j)) := by
    refine Finset.sum_pos' (fun i _ => mul_nonneg (h.weight i).le ?_) ⟨i2, Finset.mem_univ _, mul_pos (h.weight i2) (mul_pos (sub_pos.mpr h2) (sub_pos.mpr (h.rises (after i2 h2.le))))⟩
    rcases lt_or_ge (p i) m with hi | hi
    · exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (sub_nonpos.mpr (h.rises.monotone (before i hi)))
    · exact mul_nonneg (by linarith) (sub_nonneg.mpr (h.rises (after i hi)).le)
  -- the slope at the flat law
  have d : HasDerivAt (fun b : ℝ => loss w p (on L y (b * y j - z, b))) (∑ i, w i * (2 * (m - p i) * (L.φ z * (y i - y j)))) 0 := by
    unfold loss
    refine HasDerivAt.fun_sum fun i _ => ?_
    have d1 : HasDerivAt (fun b : ℝ => b * y i - (b * y j - z)) (y i - y j) 0 := by
      have k : HasDerivAt (fun b : ℝ => b * (y i - y j) + z) (1 * (y i - y j)) 0 := ((hasDerivAt_id (0 : ℝ)).mul_const (y i - y j)).add_const z
      rw [one_mul] at k
      exact k.congr_of_eventuallyEq (Eventually.of_forall fun b => by ring)
    have d2 : HasDerivAt (fun b : ℝ => L.F (b * y i - (b * y j - z))) (L.φ z * (y i - y j)) 0 := by
      have e0 : (0 : ℝ) * y i - (0 * y j - z) = z := by ring
      exact HasDerivAt.comp (h₂ := L.F) (h := fun b : ℝ => b * y i - (b * y j - z)) 0 (by rw [e0]; exact L.hasDeriv_F z) d1
    have d3 := ((d2.sub_const (p i)).pow 2).const_mul (w i)
    refine d3.congr_deriv ?_
    simp only [zero_mul, zero_sub, sub_neg_eq_add, zero_add, hz]
    push_cast; ring
  have neg : ∑ i, w i * (2 * (m - p i) * (L.φ z * (y i - y j))) < 0 := by
    have : ∑ i, w i * (2 * (m - p i) * (L.φ z * (y i - y j))) = -(2 * L.φ z) * ∑ i, w i * ((p i - m) * (y i - y j)) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]
    have := mul_pos (mul_pos two_pos (L.φ_pos z)) rise
    linarith
  have ev := d.tendsto_slope_zero_right.eventually (gt_mem_nhds neg)
  obtain ⟨b, hb, b0⟩ := (ev.and self_mem_nhdsWithin).exists
  have b0 : 0 < b := b0
  refine ⟨(b * y j - z, b), b0, fun c => ?_⟩
  -- the mean is the best flat law
  have best : loss w p (flat m) ≤ loss w p (flat c) := by
    have : loss w p (flat c) = loss w p (flat m) + (c - m) ^ 2 * W + 2 * (c - m) * ∑ i, w i * (m - p i) := by
      simp only [loss, flat, hW, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this, em]
    nlinarith [mul_nonneg (sq_nonneg (c - m)) W0.le]
  refine lt_of_lt_of_le ?_ best
  have e0 : on L y ((0 : ℝ) * y j - z, 0) = flat m := by ext i; simp [on, flat, hz]
  rw [smul_eq_mul, zero_add, e0] at hb
  exact sub_neg.mp (neg_of_mul_neg_right hb (inv_pos.mpr b0).le)

/-- The sum of squares of a step: the squares before it, at it, and after it. -/
lemma loss_step (j : ι) (q : ℝ) : loss w p (step j q) = ∑ i with i < j, w i * p i ^ 2 + w j * (q - p j) ^ 2 + ∑ i with j < i, w i * (1 - p i) ^ 2 := by
  have e : ∀ i, w i * (step j q i - p i) ^ 2 = (if i < j then w i * p i ^ 2 else 0) + (if i = j then w j * (q - p j) ^ 2 else 0) + if j < i then w i * (1 - p i) ^ 2 else 0 := by
    intro i
    rcases lt_trichotomy i j with h | rfl | h
    · simp [step, h, h.ne, h.not_gt]
    · simp [step]
    · simp [step, h, h.ne', h.not_gt]
  simp only [loss, e, Finset.sum_add_distrib, Finset.sum_filter, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- Where a step is at an age with a chance above 0, and is at the first age or has an age before it with a chance above 0, some member is no worse than it. -/
lemma below_step (h : Points y w p) {j : ι} (hj : 0 < p j) (hb : (∀ i, ¬i < j) ∨ ∃ m < j, 0 < p m) :
    ∃ θ : ℝ × ℝ, 0 < θ.2 ∧ ∀ q, loss w p (on L y θ) ≤ loss w p (step j q) := by
  obtain ⟨z, hz⟩ : p j ∈ range L.F := mem_range_of_exists_le_of_exists_ge L.continuous_F ((L.bot.eventually (gt_mem_nhds hj)).exists.imp fun _ h => h.le)
    ((L.top.eventually (lt_mem_nhds (h.below j))).exists.imp fun _ h => h.le)
  have lim := tendsto_pi_nhds.mp (to_step (L := L) h.rises j z)
  -- after the step each square is no larger
  have up : ∀ᶠ b : ℝ in atTop, ∀ i, j < i → (on L y (b * y j - z, b) i - p i) ^ 2 ≤ (1 - p i) ^ 2 := by
    refine Filter.eventually_all.mpr fun i => ?_
    by_cases hi : j < i
    · have := lim i
      rw [step, ite_eq_right hi.not_gt, ite_eq_right hi.ne'] at this
      filter_upwards [this.eventually (lt_mem_nhds (h.below i))] with b hb' _
      have : on L y (b * y j - z, b) i < 1 := L.F_lt_one _
      nlinarith
    · exact Eventually.of_forall fun b k => absurd k hi
  -- and before it their sum is no larger
  have down : ∀ᶠ b : ℝ in atTop, ∑ i with i < j, w i * (on L y (b * y j - z, b) i - p i) ^ 2 ≤ ∑ i with i < j, w i * p i ^ 2 := by
    rcases hb with hb | ⟨m, hm, pm⟩
    · refine Eventually.of_forall fun b => ?_
      rw [Finset.filter_false_of_mem fun i _ => hb i]; simp
    set W := ∑ i with i < j, w i with hW
    have W0 : 0 ≤ W := Finset.sum_nonneg fun i _ => (h.weight i).le
    have ev : ∀ᶠ b : ℝ in atTop, ∀ i, i < j → 0 < p i → on L y (b * y j - z, b) i < 2 * p i := by
      refine Filter.eventually_all.mpr fun i => ?_
      by_cases hi : i < j ∧ 0 < p i
      · have := lim i
        rw [step, ite_eq_left hi.1] at this
        exact (this.eventually (gt_mem_nhds (show 0 < 2 * p i by linarith [hi.2]))).mono fun b k _ _ => k
      · exact Eventually.of_forall fun b k k' => absurd ⟨k, k'⟩ hi
    have ev2 : ∀ᶠ b : ℝ in atTop, W * on L y (b * y j - z, b) m < 2 * w m * p m := by
      have := (lim m).const_mul W
      rw [step, ite_eq_left hm, mul_zero] at this
      exact this.eventually (gt_mem_nhds (by have := h.weight m; positivity))
    filter_upwards [ev, ev2, eventually_gt_atTop 0] with b h1 h2 b0
    set F := on L y (b * y j - z, b) with hF
    have F0 : ∀ i, 0 < F i := fun i => L.F_pos _
    have Fm : Monotone F := fun i k hik => L.F_mono.monotone (by have := mul_le_mul_of_nonneg_left (h.rises.monotone hik) b0.le; simp only; linarith)
    have each : ∀ i ∈ Finset.univ.filter (· < j), w i * (F i - p i) ^ 2 ≤ w i * p i ^ 2 + w i * F m ^ 2 - if i = m then 2 * w m * p m * F m else 0 := by
      intro i hi
      have hi := (Finset.mem_filter.mp hi).2
      split_ifs with e
      · rw [e]; exact le_of_eq (by ring)
      · rw [sub_zero, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (h.weight i).le
        rcases (h.nonneg i).eq_or_lt with e0 | e0
        · have lm : i < m := by
            by_contra hn
            have := h.mono (not_lt.mp hn)
            rw [← e0] at this; linarith
          rw [← e0]
          have := pow_le_pow_left₀ (F0 i).le (Fm lm.le) 2
          simpa using this
        · have := h1 i hi e0
          nlinarith [F0 i, sq_nonneg (F m)]
    refine (Finset.sum_le_sum each).trans ?_
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← hW, Finset.sum_ite_eq' _ m, ite_eq_left (by simp [hm])]
    nlinarith [mul_lt_mul_of_pos_right h2 (F0 m)]
  obtain ⟨b, hu, hd, b0⟩ := (up.and (down.and (eventually_gt_atTop 0))).exists
  refine ⟨(b * y j - z, b), b0, fun q => ?_⟩
  set F := on L y (b * y j - z, b) with hF
  have Fj : F j = p j := by simp [hF, on, hz]
  have e : loss w p F = ∑ i with i < j, w i * (F i - p i) ^ 2 + ∑ i with j < i, w i * (F i - p i) ^ 2 := by
    have e : ∀ i, w i * (F i - p i) ^ 2 = (if i < j then w i * (F i - p i) ^ 2 else 0) + if j < i then w i * (F i - p i) ^ 2 else 0 := by
      intro i
      rcases lt_trichotomy i j with k | rfl | k
      · simp [k, k.not_gt]
      · simp [Fj]
      · simp [k, k.not_gt]
    rw [loss, Finset.sum_congr rfl fun i _ => e i, Finset.sum_add_distrib, Finset.sum_filter, Finset.sum_filter]
  rw [e, loss_step]
  have k1 : ∑ i with j < i, w i * (F i - p i) ^ 2 ≤ ∑ i with j < i, w i * (1 - p i) ^ 2 :=
    Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hu i (Finset.mem_filter.mp hi).2) (h.weight i).le
  have k2 : 0 ≤ w j * (q - p j) ^ 2 := mul_nonneg (h.weight j).le (sq_nonneg _)
  linarith

/-! ## Theorem 16 for a law of the line -/

/-- **Theorem 16**, its cases in one line. There is a best answer exactly if the plotted chances are not all the same, and, where the first of them are 0 and `j` is the first age with one
above 0, some member has a sum of squares of at most `Σ_{i > j} w i (1 - p i) ^ 2`. -/
theorem least_iff [Nontrivial ι] (h : Points y w p) :
    (∃ θ : ℝ × ℝ, 0 < θ.2 ∧ ∀ θ' : ℝ × ℝ, 0 < θ'.2 → loss w p (on L y θ) ≤ loss w p (on L y θ')) ↔
      (∃ i j, p i ≠ p j) ∧ ∀ j, 0 < p j → (∀ i < j, p i = 0) → (∃ i, i < j) → ∃ θ : ℝ × ℝ, 0 < θ.2 ∧ loss w p (on L y θ) ≤ ∑ i with j < i, w i * (1 - p i) ^ 2 := by
  rw [least_iff_no_worse h.rises]
  constructor
  · rintro ⟨θ, h0, hf, hs⟩
    refine ⟨?_, fun j pj hz _ => ⟨θ, h0, (hs j (p j) ⟨pj.le, (h.below j).le⟩).trans (le_of_eq ?_)⟩⟩
    · by_contra hn
      push Not at hn
      obtain ⟨i, j, hij⟩ := exists_pair_lt ι
      have e : loss w p (flat (p i)) = 0 := Finset.sum_eq_zero fun k _ => by simp [flat, hn k i]
      have le := hf (p i) ⟨h.nonneg i, (h.below i).le⟩
      rw [e] at le
      have z := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => mul_nonneg (h.weight k).le (sq_nonneg _)).mp (le_antisymm le (loss_nonneg h.weight _))
      have k : ∀ k, on L y θ k = p i := fun k => by
        have := pow_eq_zero_iff (two_ne_zero) |>.mp ((mul_eq_zero.mp (z k (Finset.mem_univ k))).resolve_left (h.weight k).ne')
        rw [hn i k]; linarith
      have := L.F_mono.injective ((k i).trans (k j).symm)
      have := mul_lt_mul_of_pos_left (h.rises hij) h0
      linarith
    · rw [loss_step, sub_self, Finset.sum_eq_zero fun i hi => by rw [hz i (Finset.mem_filter.mp hi).2]; ring]
      ring
  · rintro ⟨hne, hs⟩
    obtain ⟨θ₀, t0, hf⟩ := below_flats (L := L) h hne
    -- for each step some member that is no worse
    have each : ∀ j, ∃ θ : ℝ × ℝ, 0 < θ.2 ∧ ∀ q ∈ Icc (0 : ℝ) 1, loss w p (on L y θ) ≤ loss w p (step j q) := by
      -- the first age with a chance above 0
      obtain ⟨i0, hi0⟩ : ∃ i, 0 < p i := by
        by_contra hn
        push Not at hn
        obtain ⟨i, j, hij⟩ := hne
        exact hij ((le_antisymm (hn i) (h.nonneg i)).trans (le_antisymm (hn j) (h.nonneg j)).symm)
      have ne : (Finset.univ.filter fun i => 0 < p i).Nonempty := ⟨i0, by simp [hi0]⟩
      set k := (Finset.univ.filter fun i => 0 < p i).min' ne with hk
      have pk : 0 < p k := (Finset.mem_filter.mp (Finset.min'_mem _ ne)).2
      have before : ∀ i < k, p i = 0 := fun i hi => by
        by_contra hn
        exact absurd (Finset.min'_le _ i (by simp [lt_of_le_of_ne (h.nonneg i) (Ne.symm hn)])) (not_le.mpr hi)
      intro j
      rcases lt_trichotomy j k with hjk | rfl | hjk
      · -- before it: worse than the step there
        obtain ⟨θ, t, ht⟩ := hs k pk before ⟨j, hjk⟩
        refine ⟨θ, t, fun q _ => ht.trans ?_⟩
        rw [loss_step]
        have k1 : ∑ i with k < i, w i * (1 - p i) ^ 2 ≤ ∑ i with j < i, w i * (1 - p i) ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg (fun i hi => by simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢; exact hjk.trans hi)
            fun i _ _ => mul_nonneg (h.weight i).le (sq_nonneg _)
        have k2 : 0 ≤ ∑ i with i < j, w i * p i ^ 2 := Finset.sum_nonneg fun i _ => mul_nonneg (h.weight i).le (sq_nonneg _)
        have k3 : 0 ≤ w j * (q - p j) ^ 2 := mul_nonneg (h.weight j).le (sq_nonneg _)
        linarith
      · by_cases first : ∃ i, i < k
        · obtain ⟨θ, t, ht⟩ := hs k pk before first
          refine ⟨θ, t, fun q _ => ht.trans ?_⟩
          rw [loss_step]
          have k2 : 0 ≤ ∑ i with i < k, w i * p i ^ 2 := Finset.sum_nonneg fun i _ => mul_nonneg (h.weight i).le (sq_nonneg _)
          have k3 : 0 ≤ w k * (q - p k) ^ 2 := mul_nonneg (h.weight k).le (sq_nonneg _)
          linarith
        · obtain ⟨θ, t, ht⟩ := below_step (L := L) h pk (Or.inl fun i hi => first ⟨i, hi⟩)
          exact ⟨θ, t, fun q _ => ht q⟩
      · obtain ⟨θ, t, ht⟩ := below_step (L := L) h (pk.trans_le (h.mono hjk.le)) (Or.inr ⟨k, hjk, pk⟩)
        exact ⟨θ, t, fun q _ => ht q⟩
    choose θs ts hθs using each
    -- the best of these finitely many
    obtain ⟨o, ho⟩ := Finite.exists_min fun o : Option ι => loss w p (on L y (o.elim θ₀ θs))
    refine ⟨o.elim θ₀ θs, ?_, fun c _ => (ho none).trans (hf c).le, fun j q hq => (ho (some j)).trans (hθs j q hq)⟩
    cases o with
    | none => exact t0
    | some j => exact ts j

/-! ## The families of the first page, and the Weibull -/

variable {k : Clock} {S : Set (ℝ × ℝ)} {ab back : ℝ × ℝ → ℝ × ℝ} {F f : ℝ × ℝ → ℝ → ℝ} {x : ι → ℝ}

/-- What is so for some member of the line, or for every one, is so for some member of the family, or for every one. -/
lemma family_members (H : Family L k S ab back F f) (hx : ∀ i, k.Ok (x i)) (Q : (ι → ℝ) → Prop) :
    (∃ θ ∈ S, Q fun i => F θ (x i)) ↔ ∃ p : ℝ × ℝ, 0 < p.2 ∧ Q (on L (fun i => k.at (x i)) p) := by
  have e : ∀ θ ∈ S, (fun i => F θ (x i)) = on L (fun i => k.at (x i)) (ab θ) := fun θ hθ => funext fun i => H.dist θ hθ _ (hx i)
  constructor
  · rintro ⟨θ, hθ, hQ⟩
    exact ⟨ab θ, H.maps hθ, e θ hθ ▸ hQ⟩
  · rintro ⟨p, hp, hQ⟩
    refine ⟨back p, H.maps' hp, ?_⟩
    rw [e _ (H.maps' hp), H.right p hp]; exact hQ

/-- The same with "the best of all". -/
lemma family_least (H : Family L k S ab back F f) (hx : ∀ i, k.Ok (x i)) :
    (∃ θ ∈ S, ∀ θ' ∈ S, loss w p (fun i => F θ (x i)) ≤ loss w p fun i => F θ' (x i)) ↔
      ∃ q : ℝ × ℝ, 0 < q.2 ∧ ∀ q' : ℝ × ℝ, 0 < q'.2 → loss w p (on L (fun i => k.at (x i)) q) ≤ loss w p (on L (fun i => k.at (x i)) q') := by
  rw [← family_members H hx fun v => ∀ q' : ℝ × ℝ, 0 < q'.2 → loss w p v ≤ loss w p (on L (fun i => k.at (x i)) q')]
  refine exists_congr fun θ => and_congr_right fun _ => ?_
  have := (family_members H hx fun v => ¬loss w p (fun i => F θ (x i)) ≤ loss w p v).not
  push Not at this
  exact this

/-- The ages, in the time of the page, are plotted points if the ages are. -/
lemma points_at (h : Points x w p) (hx : ∀ i, k.Ok (x i)) : Points (fun i => k.at (x i)) w p := by
  refine ⟨fun i j hij => ?_, h.weight, h.mono, h.nonneg, h.below⟩
  cases k with
  | age => exact h.rises hij
  | log => exact log_lt_log (hx i) (h.rises hij)

/-- **Lemma C** for a family of the first page. -/
theorem family_least_iff_no_worse (H : Family L k S ab back F f) (hx : ∀ i, k.Ok (x i)) (h : Points x w p) :
    (∃ θ ∈ S, ∀ θ' ∈ S, loss w p (fun i => F θ (x i)) ≤ loss w p fun i => F θ' (x i)) ↔
      ∃ θ ∈ S, (∀ c ∈ Icc (0 : ℝ) 1, loss w p (fun i => F θ (x i)) ≤ loss w p (flat c)) ∧
        ∀ j, ∀ q ∈ Icc (0 : ℝ) 1, loss w p (fun i => F θ (x i)) ≤ loss w p (step j q) := by
  rw [family_least H hx, least_iff_no_worse (points_at h hx).rises]
  exact (family_members H hx fun v => (∀ c ∈ Icc (0 : ℝ) 1, loss w p v ≤ loss w p (flat c)) ∧ ∀ j, ∀ q ∈ Icc (0 : ℝ) 1, loss w p v ≤ loss w p (step j q)).symm

/-- **Theorem 16** for a family of the first page, but for its last remarks on the GumbelLEV, the Logistic and the Normal. -/
theorem family_least_iff [Nontrivial ι] (H : Family L k S ab back F f) (hx : ∀ i, k.Ok (x i)) (h : Points x w p) :
    (∃ θ ∈ S, ∀ θ' ∈ S, loss w p (fun i => F θ (x i)) ≤ loss w p fun i => F θ' (x i)) ↔
      (∃ i j, p i ≠ p j) ∧ ∀ j, 0 < p j → (∀ i < j, p i = 0) → (∃ i, i < j) → ∃ θ ∈ S, loss w p (fun i => F θ (x i)) ≤ ∑ i with j < i, w i * (1 - p i) ^ 2 := by
  rw [family_least H hx, least_iff (points_at h hx)]
  refine and_congr_right fun _ => forall_congr' fun j => ?_
  rw [family_members H hx fun v => loss w p v ≤ ∑ i with j < i, w i * (1 - p i) ^ 2]

/-- The measure of a Weibull: the sum of the squares of the distances of its chances of having failed from the plotted ones. -/
noncomputable def squares (x w p : ι → ℝ) (alpha beta : ℝ) : ℝ := ∑ i, w i * ((1 - surv alpha beta (x i)) - p i) ^ 2

/-- `(alpha, beta)` is a best answer: no Weibull has a smaller sum of squares. -/
def IsLeast (x w p : ι → ℝ) (alpha beta : ℝ) : Prop := 0 < alpha ∧ 0 < beta ∧ ∀ a b, 0 < a → 0 < b → squares x w p alpha beta ≤ squares x w p a b

lemma least_weibull : (∃ a b, IsLeast x w p a b) ↔
    ∃ θ ∈ scales, ∀ θ' ∈ scales, loss w p (fun i => 1 - surv θ.1 θ.2 (x i)) ≤ loss w p fun i => 1 - surv θ'.1 θ'.2 (x i) :=
  ⟨fun ⟨a, b, ha, hb, h⟩ => ⟨(a, b), ⟨ha, hb⟩, fun _ h' => h _ _ h'.1 h'.2⟩, fun ⟨θ, hθ, h⟩ => ⟨θ.1, θ.2, hθ.1, hθ.2, fun a b ha hb => h (a, b) ⟨ha, hb⟩⟩⟩

/-- **Lemma C** for the Weibull: there is a best answer by least squares exactly if some Weibull is no worse than every flat law and every step. -/
theorem weibull_least_iff_no_worse (hx : ∀ i, 0 < x i) (h : Points x w p) :
    (∃ a b, IsLeast x w p a b) ↔ ∃ a b, 0 < a ∧ 0 < b ∧ (∀ c ∈ Icc (0 : ℝ) 1, squares x w p a b ≤ ∑ i, w i * (c - p i) ^ 2) ∧
      ∀ j, ∀ q ∈ Icc (0 : ℝ) 1, squares x w p a b ≤ ∑ i with i < j, w i * p i ^ 2 + w j * (q - p j) ^ 2 + ∑ i with j < i, w i * (1 - p i) ^ 2 := by
  rw [least_weibull, family_least_iff_no_worse weibull_member hx h]
  simp only [loss_step]
  exact ⟨fun ⟨θ, hθ, h1, h2⟩ => ⟨θ.1, θ.2, hθ.1, hθ.2, h1, h2⟩, fun ⟨a, b, ha, hb, h1, h2⟩ => ⟨(a, b), ⟨ha, hb⟩, h1, h2⟩⟩

/-- **Theorem 16** for the Weibull, all of its cases in one line. -/
theorem weibull_least_iff [Nontrivial ι] (hx : ∀ i, 0 < x i) (h : Points x w p) :
    (∃ a b, IsLeast x w p a b) ↔ (∃ i j, p i ≠ p j) ∧ ∀ j, 0 < p j → (∀ i < j, p i = 0) → (∃ i, i < j) →
      ∃ a b, 0 < a ∧ 0 < b ∧ squares x w p a b ≤ ∑ i with j < i, w i * (1 - p i) ^ 2 := by
  rw [least_weibull, family_least_iff weibull_member hx h]
  refine and_congr_right fun _ => forall_congr' fun j => forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ => ?_
  exact ⟨fun ⟨θ, hθ, h1⟩ => ⟨θ.1, θ.2, hθ.1, hθ.2, h1⟩, fun ⟨a, b, ha, hb, h1⟩ => ⟨(a, b), ⟨ha, hb⟩, h1⟩⟩

/-- Case 1: the plotted chances are all the same. No Weibull is a best answer. -/
theorem weibull_none_of_level [Nontrivial ι] (hx : ∀ i, 0 < x i) (h : Points x w p) (hp : ∀ i j, p i = p j) : ¬∃ a b, IsLeast x w p a b := by
  rw [weibull_least_iff hx h]
  rintro ⟨⟨i, j, hij⟩, -⟩
  exact hij (hp i j)

/-- Case 2: they are not, and the first is above 0. Some Weibull is a best answer. -/
theorem weibull_least_of_first [Nontrivial ι] (hx : ∀ i, 0 < x i) (h : Points x w p) (hp : ∃ i j, p i ≠ p j) (h0 : ∀ i, 0 < p i) : ∃ a b, IsLeast x w p a b :=
  (weibull_least_iff hx h).mpr ⟨hp, fun _ _ hz ⟨i, hi⟩ => absurd (hz i hi) (h0 i).ne'⟩

/-- Case 3: all are 0 but that of the last age `k`. None is. -/
theorem weibull_none_of_last [Nontrivial ι] (hx : ∀ i, 0 < x i) (h : Points x w p) {k : ι} (hk : ∀ i, i ≤ k) (h0 : ∀ i < k, p i = 0) (hp : 0 < p k) :
    ¬∃ a b, IsLeast x w p a b := by
  rw [weibull_least_iff hx h]
  rintro ⟨-, hs⟩
  obtain ⟨i, hi⟩ := exists_ne k
  have hik := lt_of_le_of_ne (hk i) hi
  obtain ⟨a, b, ha, hb, hle⟩ := hs k hp h0 ⟨i, hik⟩
  rw [Finset.filter_false_of_mem fun i _ => (hk i).not_gt, Finset.sum_empty] at hle
  have k1 : w i * ((1 - surv a b (x i)) - p i) ^ 2 ≤ 0 :=
    (Finset.single_le_sum (f := fun i => w i * ((1 - surv a b (x i)) - p i) ^ 2) (fun i _ => mul_nonneg (h.weight i).le (sq_nonneg _)) (Finset.mem_univ i)).trans hle
  have k2 : surv a b (x i) < 1 := by
    have := surv_lt (alpha := a) (beta := b) ha hb le_rfl (hx i)
    rwa [surv_zero hb] at this
  rw [h0 i hik, sub_zero] at k1
  have := mul_pos (h.weight i) (pow_pos (sub_pos.mpr k2) 2)
  linarith

/-- Case 4: the first are 0 up to the age `j`, which has a chance above 0 (and is neither the first nor the last). Some Weibull is a best answer exactly if some Weibull has a sum of squares
of at most `S_j = Σ_{i > j} w i (1 - p i) ^ 2`. -/
theorem weibull_least_iff_step [Nontrivial ι] (hx : ∀ i, 0 < x i) (h : Points x w p) {j : ι} (hj : 0 < p j) (h0 : ∀ i < j, p i = 0) (h1 : ∃ i, i < j) :
    (∃ a b, IsLeast x w p a b) ↔ ∃ a b, 0 < a ∧ 0 < b ∧ squares x w p a b ≤ ∑ i with j < i, w i * (1 - p i) ^ 2 := by
  rw [weibull_least_iff hx h]
  obtain ⟨i, hi⟩ := h1
  refine ⟨fun ⟨_, hs⟩ => hs j hj h0 ⟨i, hi⟩, fun hs => ⟨⟨i, j, by rw [h0 i hi]; exact hj.ne⟩, fun j' hj' h0' _ => ?_⟩⟩
  have e : j' = j := by
    rcases lt_trichotomy j' j with k | k | k
    · exact absurd (h0 j' k) hj'.ne'
    · exact k
    · exact absurd (h0' j k) hj.ne'
  rw [e]; exact hs

end Surpyval.MeasureSquares

#print axioms Surpyval.MeasureSquares.least_iff_no_worse
#print axioms Surpyval.MeasureSquares.least_iff
#print axioms Surpyval.MeasureSquares.family_least_iff_no_worse
#print axioms Surpyval.MeasureSquares.family_least_iff
#print axioms Surpyval.MeasureSquares.weibull_least_iff_no_worse
#print axioms Surpyval.MeasureSquares.weibull_least_iff
#print axioms Surpyval.MeasureSquares.weibull_none_of_level
#print axioms Surpyval.MeasureSquares.weibull_least_of_first
#print axioms Surpyval.MeasureSquares.weibull_none_of_last
#print axioms Surpyval.MeasureSquares.weibull_least_iff_step
