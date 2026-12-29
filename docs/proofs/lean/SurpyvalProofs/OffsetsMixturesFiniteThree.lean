import SurpyvalProofs.OffsetsMixturesAnalytic
import SurpyvalProofs.OffsetsMixturesPeakCount

/-!
# Finitely many peaks: a Weibull, a LogNormal and a LogLogistic with an offset (Theorem 7b)

The other part of **Theorem 7b** of `docs/proofs/offsets_mixtures.rst`: exact failures, running units and units found failed by an age after
the first failure `x₁`, no running unit last seen before it. `d` is an age less `x₁`. The far chart `s = 1 / (x₁ - γ)` is used for
the whole range (`Y`): the best log-likelihood is analytic there for `s ≥ 0`. Next to the first failure there is no peak: in the corner
chart `e = 1 / log (1 / v)`, `v = x₁ - γ`, the best `(a, b / e)` has a limit, so `v` times the slope in the offset goes to the weight of the failures at `x₁`.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetsMixturesFiniteThree

set_option linter.unusedSectionVars false

open FirstPageRows OffsetsMixturesProfile OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesAnalytic

/-- The rows of the theorem: weights above 0, failures and running units from `x₁` on, units found failed by an age after it. -/
def Later (x₁ : ℝ) (r : OffRow) : Prop :=
  0 < r.n ∧ match r.seen with
    | .failedAt x => x₁ ≤ x
    | .running x => x₁ ≤ x
    | .failedBy x => x₁ < x
    | .failedBetween _ _ => False

variable {ι : Type*} [Fintype ι] {L : FirstPageLaw.Law} {kind : ι → Kind} {n d : ι → ℝ}

/-- The log-likelihood at the distance `v` of the offset before the first failure. -/
noncomputable def at_ (L : FirstPageLaw.Law) (kind : ι → Kind) (n d : ι → ℝ) (v : ℝ) (p : ℝ × ℝ) : ℝ :=
  lik L kind n (fun i => log (d i + v)) p - ∑ i, fails kind n i * log (d i + v)

/-- What the data have: a failure at `d = 0`, and none before it. -/
structure Data (kind : ι → Kind) (n d : ι → ℝ) : Prop where
  pos : ∀ i, 0 < n i
  nonneg : ∀ i, 0 ≤ d i
  first : ∃ i, kind i = .failed ∧ d i = 0
  by_later : ∀ i, kind i = .failedBy → 0 < d i

/-- Some failure is at another age, or some unit was seen running after the first. -/
def Other (kind : ι → Kind) (d : ι → ℝ) : Prop := ∃ i, kind i ≠ .failedBy ∧ 0 < d i

/-- A peak in the offset (by its distance `v`) and `(a, b)`. -/
def Peak (L : FirstPageLaw.Law) (kind : ι → Kind) (n d : ι → ℝ) (v : ℝ) (p : ℝ × ℝ) : Prop :=
  IsLocalMax (fun q : ℝ × (ℝ × ℝ) => at_ L kind n d q.1 q.2) (v, p)

lemma fails_nonneg (D : Data kind n d) (i : ι) : 0 ≤ fails kind n i := by unfold fails; split_ifs; exacts [(D.pos i).le, le_rfl]

/-- At a peak `(a, b)` is a highest point with the offset held. -/
lemma peak_held (D : Data kind n d) {v : ℝ} {p : ℝ × ℝ} (hp : p ∈ half) (hm : Peak L kind n d v p) :
    ∀ q ∈ half, lik L kind n (fun i => log (d i + v)) q ≤ lik L kind n (fun i => log (d i + v)) p := by
  have t : Tendsto (fun q : ℝ × ℝ => (v, q)) (𝓝 p) (𝓝 (v, p)) := (by fun_prop : Continuous fun q : ℝ × ℝ => (v, q)).tendsto p
  have h : IsLocalMax (lik L kind n fun i => log (d i + v)) p := by
    filter_upwards [t.eventually hm] with q hq
    have hq : at_ L kind n d v q ≤ at_ L kind n d v p := hq
    unfold at_ at hq; linarith
  exact fun q hq => IsMaxOn.of_isLocalMaxOn_of_concaveOn hp (h.filter_mono nhdsWithin_le_nhds) (lik_concave D.pos) hq

/-- If one age explains every row there is no peak. -/
lemma no_peak_explained (D : Data kind n d) (h : ¬Other kind d) {v : ℝ} (hv : 0 < v) {p : ℝ × ℝ} (hp : p ∈ half) : ¬Peak L kind n d v p := by
  intro hm
  obtain ⟨j, hj, hd⟩ := D.first
  obtain ⟨i, hi⟩ := (lik_best (L := L) (y := fun i => log (d i + v)) D.pos ⟨j, hj, by rw [hd, zero_add]⟩).1.mp ⟨p, hp, peak_held D hp hm⟩
  refine h ⟨i, ?_⟩
  have d0 := D.nonneg i
  unfold Against at hi
  cases hk : kind i with
  | failed =>
    simp only [hk] at hi
    exact ⟨by simp, lt_of_le_of_ne d0 fun hc => hi (by rw [← hc, zero_add])⟩
  | running =>
    simp only [hk] at hi
    exact ⟨by simp, by have := (log_lt_log_iff hv (by linarith)).mp hi; linarith⟩
  | failedBy =>
    simp only [hk] at hi
    have := (log_lt_log_iff (by linarith) hv).mp hi; linarith

/-! ## Next to the first failure -/

/-- The distance `v` in the corner chart, and the places there. -/
noncomputable def vee (e : ℝ) : ℝ := exp (-(1 / |e|))
open Classical in
noncomputable def corner (d : ι → ℝ) (i : ι) (e : ℝ) : ℝ := if d i = 0 then -1 else e * log (d i + vee e)

lemma vee_pos (e : ℝ) : 0 < vee e := exp_pos _
lemma vee_le (e : ℝ) : vee e ≤ 1 := by
  have : 0 ≤ 1 / |e| := by positivity
  exact exp_le_one_iff.mpr (by linarith)

lemma corner_continuous (D : Data kind n d) (i : ι) : Continuous (corner d i) := by
  unfold corner
  split_ifs with h
  · exact continuous_const
  · have d0 : 0 < d i := lt_of_le_of_ne (D.nonneg i) (Ne.symm h)
    refine continuous_iff_continuousAt.mpr fun e => ?_
    rcases eq_or_ne e 0 with rfl | he
    · -- the log stays between two numbers
      have b (e : ℝ) : |log (d i + vee e)| ≤ |log (d i)| + |log (d i + 1)| := by
        have h1 := log_le_log d0 (show d i ≤ d i + vee e by linarith [vee_pos e])
        have h2 := log_le_log (show 0 < d i + vee e by linarith [vee_pos e]) (show d i + vee e ≤ d i + 1 by linarith [vee_le e])
        rw [abs_le]
        constructor
        · linarith [neg_abs_le (log (d i)), abs_nonneg (log (d i + 1))]
        · linarith [le_abs_self (log (d i + 1)), abs_nonneg (log (d i))]
      have t : Tendsto (fun e : ℝ => |e| * (|log (d i)| + |log (d i + 1)|)) (𝓝 0) (𝓝 0) := by
        have : Continuous fun e : ℝ => |e| * (|log (d i)| + |log (d i + 1)|) := by fun_prop
        simpa using this.tendsto 0
      rw [ContinuousAt, zero_mul]
      refine squeeze_zero_norm (fun e => ?_) t
      rw [norm_eq_abs, abs_mul]; exact mul_le_mul_of_nonneg_left (b e) (abs_nonneg e)
    · have c : ContinuousAt vee e := ((continuousAt_const.div continuous_abs.continuousAt (abs_ne_zero.mpr he)).neg).rexp
      exact continuousAt_id.mul ((continuousAt_const.add c).log (show d i + vee e ≠ 0 by have := vee_pos e; linarith))

lemma corner_is {e : ℝ} (he : 0 < e) (i : ι) : corner d i e = e * log (d i + vee e) := by
  unfold corner
  split_ifs with h
  · rw [h, zero_add, vee, log_exp, abs_of_pos he]; field_simp
  · rfl

/-- The likelihood in the corner chart: `b` is `b' e`. -/
lemma lik_corner {e : ℝ} (he : 0 < e) {p : ℝ × ℝ} (hp : 0 < p.2) :
    lik L kind n (fun i => log (d i + vee e)) (p.1, p.2 * e) = lik L kind n (fun i => corner d i e) p + ∑ i, fails kind n i * log e := by
  unfold lik
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  dsimp only
  rw [corner_is he, log_mul hp.ne' he.ne', mul_assoc]; ring

/-- The slope of the log-likelihood in the distance `v`, times `-v`. -/
noncomputable def pull (L : FirstPageLaw.Law) (kind : ι → Kind) (n d : ι → ℝ) (v : ℝ) (p : ℝ × ℝ) : ℝ :=
  ∑ i, v / (d i + v) * (fails kind n i - p.2 * (n i * tee1 L (kind i) (p.2 * log (d i + v) - p.1)))

lemma pull_zero (D : Data kind n d) {v : ℝ} (hv : 0 < v) {p : ℝ × ℝ} (hm : Peak L kind n d v p) : pull L kind n d v p = 0 := by
  have w (i : ι) : 0 < d i + v := by linarith [D.nonneg i]
  have l (i : ι) : HasDerivAt (fun v => log (d i + v)) (1 / (d i + v)) v := ((hasDerivAt_id' v).const_add (d i)).log (w i).ne'
  have key : HasDerivAt (fun v => at_ L kind n d v p) ((∑ i, (0 + n i * (tee1 L (kind i) (p.2 * log (d i + v) - p.1) * (p.2 * (1 / (d i + v)))))) -
      ∑ i, fails kind n i * (1 / (d i + v))) v := by
    refine HasDerivAt.sub ?_ (HasDerivAt.fun_sum fun i _ => (l i).const_mul _)
    exact HasDerivAt.fun_sum fun i _ => (hasDerivAt_const v (fails kind n i * log p.2)).add
      (((tee_slope (L := L) (kind i) _).comp v (((l i).const_mul p.2).sub_const p.1)).const_mul (n i))
  have t : Tendsto (fun v : ℝ => (v, p)) (𝓝 v) (𝓝 (v, p)) := (by fun_prop : Continuous fun v : ℝ => (v, p)).tendsto v
  have z := IsLocalMax.hasDerivAt_eq_zero (f := fun v => at_ L kind n d v p) (t.eventually hm) key
  have e : pull L kind n d v p = -v * ((∑ i, (0 + n i * (tee1 L (kind i) (p.2 * log (d i + v) - p.1) * (p.2 * (1 / (d i + v)))))) -
      ∑ i, fails kind n i * (1 / (d i + v))) := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (w i).ne'
    field_simp; ring
  rw [e, z, mul_zero]

/-- There is no peak next to the first failure. -/
lemma no_peak_near (hs : Smooth L) (D : Data kind n d) (ho : Other kind d) : ∀ᶠ v in 𝓝[>] (0 : ℝ), ∀ p ∈ half, ¬Peak L kind n d v p := by
  classical
  obtain ⟨j, hj, hdj⟩ := D.first
  -- one best answer in the corner chart, up to `e = 0`
  have ev : ∀ᶠ e in 𝓝 (0 : ℝ), ∀ i, 0 < d i → -1 < corner d i e := by
    refine eventually_all.mpr fun i => ?_
    by_cases h : 0 < d i
    · have : corner d i 0 = 0 := by simp [corner, h.ne']
      have := ((corner_continuous D i).tendsto 0).eventually (lt_mem_nhds (show -1 < corner d i 0 by rw [this]; norm_num))
      filter_upwards [this] with e he _ using he
    · exact Eventually.of_forall fun e h' => absurd h' h
  obtain ⟨V, hVs, hV, h0V⟩ := eventually_nhds_iff.mp ev
  obtain ⟨pc, hpc, cpc⟩ := moving_best (L := L) (kind := kind) (n := n) D.pos (V := V) hV (Y := corner d) (fun i => (corner_continuous D i).continuousOn) (m := -1)
    ⟨j, hj, fun e _ => by simp [corner, hdj]⟩ (fun e he => by
      obtain ⟨i, hk, hi⟩ := ho
      refine ⟨i, ?_⟩
      have := hVs e he i hi
      unfold Against
      cases h : kind i with
      | failed => exact this.ne'
      | running => exact this
      | failedBy => exact absurd h hk)
  have c0 : Tendsto pc (𝓝[>] 0) (𝓝 (pc 0)) := ((cpc.continuousAt (hV.mem_nhds h0V)).tendsto).mono_left nhdsWithin_le_nhds
  -- the limit of the slope there
  have vee0 : Tendsto vee (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun e : ℝ => -(1 / |e|)) (𝓝[>] 0) atBot := by
      refine tendsto_neg_atTop_atBot.comp ((tendsto_inv_nhdsGT_zero (𝕜 := ℝ)).congr' ?_)
      filter_upwards [self_mem_nhdsWithin] with e he
      rw [abs_of_pos he, one_div]
    exact tendsto_exp_atBot.comp this
  have lim : Tendsto (fun e => pull L kind n d (vee e) ((pc e).1, (pc e).2 * e)) (𝓝[>] 0) (𝓝 (∑ i, (if d i = 0 then 1 else 0) * (fails kind n i - 0))) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    refine Tendsto.mul ?_ (tendsto_const_nhds.sub ?_)
    · split_ifs with h
      · refine tendsto_const_nhds.congr fun e => ?_
        rw [h, zero_add, div_self (vee_pos e).ne']
      · have := vee0.div (tendsto_const_nhds (x := d i) |>.add vee0) (by simpa using h)
        rw [zero_div] at this; exact this
    · have he : Tendsto (fun e : ℝ => e) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
      have c1 : Tendsto (fun e => (pc e).1) (𝓝[>] 0) (𝓝 (pc 0).1) := (continuous_fst.tendsto _).comp c0
      have c2 : Tendsto (fun e => (pc e).2) (𝓝[>] 0) (𝓝 (pc 0).2) := (continuous_snd.tendsto _).comp c0
      have c3 : Tendsto (corner d i) (𝓝[>] 0) (𝓝 (corner d i 0)) := ((corner_continuous D i).tendsto 0).mono_left nhdsWithin_le_nhds
      have c4 := ((tee1_analytic hs (kind i) _).continuousAt.tendsto).comp ((c2.mul c3).sub c1)
      have := (c2.mul he).mul (c4.const_mul (n i))
      rw [mul_zero, zero_mul] at this
      refine this.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with e he
      simp only [Function.comp]
      rw [corner_is he, mul_assoc (pc e).2 e (log _)]
  have pos : 0 < ∑ i, (if d i = 0 then (1 : ℝ) else 0) * (fails kind n i - 0) := by
    refine Finset.sum_pos' (fun i _ => mul_nonneg (by split_ifs <;> norm_num) (by linarith [fails_nonneg D i])) ⟨j, Finset.mem_univ j, ?_⟩
    rw [ite_eq_left hdj, one_mul, sub_zero, fails, ite_eq_left hj]; exact D.pos j
  have good : ∀ᶠ e in 𝓝[>] (0 : ℝ), ∀ p ∈ half, ¬Peak L kind n d (vee e) p := by
    filter_upwards [lim.eventually (lt_mem_nhds pos), self_mem_nhdsWithin, nhdsWithin_le_nhds (hV.mem_nhds h0V)] with e h1 he heV p hp hm
    have he : 0 < e := he
    have hp0 : 0 < p.2 := hp
    have top := peak_held D hp hm
    have hq : (p.1, p.2 / e) ∈ half := div_pos hp0 he
    have hback : p = (p.1, p.2 / e * e) := by rw [div_mul_cancel₀ _ he.ne']
    have same : (p.1, p.2 / e) = pc e := by
      by_contra hne
      have h2 := (hpc e heV).2 _ hq hne
      have hb := (hpc e heV).1
      have h3 := top ((pc e).1, (pc e).2 * e) (mul_pos hb he)
      rw [lik_corner he hb] at h3
      have h4 := lik_corner (L := L) (kind := kind) (n := n) (d := d) he (p := (p.1, p.2 / e)) hq
      rw [show ((p.1, p.2 / e).1, (p.1, p.2 / e).2 * e) = p from hback.symm] at h4
      linarith
    have z := pull_zero D (vee_pos e) hm
    rw [hback, show (p.1, p.2 / e * e) = ((pc e).1, (pc e).2 * e) by rw [← same]] at z
    linarith
  -- from `e` to `v`
  have t : Tendsto (fun v : ℝ => 1 / -log v) (𝓝[>] 0) (𝓝[>] 0) := by
    simp only [one_div]
    exact (tendsto_inv_atTop_nhdsGT_zero).comp (tendsto_neg_atBot_atTop.comp tendsto_log_nhdsGT_zero)
  filter_upwards [t.eventually good, Ioo_mem_nhdsGT one_pos] with v h1 hv
  have : vee (1 / -log v) = v := by
    have hl : 0 < -log v := neg_pos.mpr (log_neg hv.1 hv.2)
    rw [vee, abs_of_pos (one_div_pos.mpr hl), one_div_one_div, neg_neg, exp_log hv.1]
  rwa [this] at h1

/-! ## The far chart -/

/-- The places in `s = 1 / v`: `log (1 + s d) / s`, and `d` at `s = 0`. -/
noncomputable def far (d : ι → ℝ) (i : ι) (s : ℝ) : ℝ := dslope (fun t => log (1 + t * d i)) 0 s

/-- What the failures' ages add there. -/
noncomputable def aged (kind : ι → Kind) (n d : ι → ℝ) (s : ℝ) : ℝ := ∑ i, fails kind n i * log (1 + s * d i)

def Vfar (d : ι → ℝ) : Set ℝ := {s | ∀ i, 0 < 1 + s * d i}

lemma Vfar_open : IsOpen (Vfar d) := by
  have : Vfar d = ⋂ i, {s | 0 < 1 + s * d i} := by ext s; simp [Vfar]
  rw [this]; exact isOpen_iInter_of_finite fun i => isOpen_lt (by fun_prop) (by fun_prop)

lemma Vfar_mem (D : Data kind n d) {s : ℝ} (hs : 0 ≤ s) : s ∈ Vfar d := fun i => by have := mul_nonneg hs (D.nonneg i); linarith

lemma far_is {s : ℝ} (hs : s ≠ 0) (i : ι) : far d i s = log (1 + s * d i) / s := by
  rw [far, dslope_of_ne _ hs, slope_def_field]; simp

lemma far_zero (i : ι) : far d i 0 = d i := by
  have h : HasDerivAt (fun t => log (1 + t * d i)) (d i) 0 := by
    have : HasDerivAt (fun t : ℝ => 1 + t * d i) (d i) 0 := by simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (d i)).const_add 1
    simpa using this.log (by simp)
  rw [far, dslope_same, h.deriv]

lemma log_analytic {s : ℝ} (hs : s ∈ Vfar d) (i : ι) : AnalyticAt ℝ (fun t => log (1 + t * d i)) s :=
  (analyticAt_const.add (analyticAt_id.mul analyticAt_const)).log (hs i)

lemma far_pos {s : ℝ} (hs : s ∈ Vfar d) {i : ι} (hi : 0 < d i) : 0 < far d i s := by
  rcases lt_trichotomy s 0 with h | rfl | h
  · rw [far_is h.ne]
    exact div_pos_of_neg_of_neg (log_neg (hs i) (by have := mul_neg_of_neg_of_pos h hi; linarith)) h
  · rwa [far_zero]
  · rw [far_is h.ne']; exact div_pos (log_pos (by have := mul_pos h hi; linarith)) h

/-- The far chart's parameters: `(a + b log s, b s)`. -/
lemma at_far (D : Data kind n d) {s : ℝ} (hs : 0 < s) {p : ℝ × ℝ} (hp : 0 < p.2) :
    at_ L kind n d (1 / s) p = lik L kind n (fun i => far d i s) (p.1 + p.2 * log s, p.2 * s) - aged kind n d s := by
  unfold at_ lik aged
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have w := Vfar_mem D hs.le i
  have e : d i + 1 / s = (1 + s * d i) / s := by field_simp; ring
  have z : p.2 * s * (log (1 + s * d i) / s) - (p.1 + p.2 * log s) = p.2 * (log (1 + s * d i) - log s) - p.1 := by field_simp; ring
  simp only [far_is hs.ne', e, log_div w.ne' hs.ne', log_mul hp.ne' hs.ne', z]; ring

/-- **Theorem 7b**, the count: the peaks are finitely many. -/
lemma finite_peaks (hs : Smooth L) (D : Data kind n d) : {q : ℝ × (ℝ × ℝ) | 0 < q.1 ∧ q.2 ∈ half ∧ Peak L kind n d q.1 q.2}.Finite := by
  classical
  by_cases ho : Other kind d
  swap
  · refine Set.finite_empty.subset ?_
    rintro ⟨v, p⟩ ⟨hv, hp, hm⟩
    exact absurd hm (no_peak_explained D ho hv hp)
  obtain ⟨j, hj, hdj⟩ := D.first
  have aY (s : ℝ) (h : s ∈ Vfar d) (i : ι) : AnalyticAt ℝ (far d i) s := (log_analytic h i).dslope 0
  obtain ⟨pf, hpf, cpf⟩ := moving_best (L := L) (kind := kind) (n := n) D.pos (V := Vfar d) Vfar_open (Y := far d)
    (fun i s h => (aY s h i).continuousAt.continuousWithinAt) (m := 0) ⟨j, hj, fun s _ => by
      have : (fun t : ℝ => log (1 + t * d j)) = fun _ => 0 := by funext t; simp [hdj]
      rw [far, this]
      rcases eq_or_ne s 0 with rfl | h
      · simp [dslope_same]
      · simp [dslope_of_ne _ h, slope_def_field]⟩ (fun s h => by
      obtain ⟨i, hk, hi⟩ := ho
      refine ⟨i, ?_⟩
      have := far_pos h hi
      unfold Against
      cases h : kind i with
      | failed => exact this.ne'
      | running => exact this
      | failedBy => exact absurd h hk)
  set P := fun s => lik L kind n (fun i => far d i s) (pf s) - aged kind n d s with hP
  have aP (s : ℝ) (h : s ∈ Vfar d) : AnalyticAt ℝ P s :=
    (best_analytic hs D.pos ⟨j, hj⟩ Vfar_open aY hpf cpf h).2.sub (Finset.analyticAt_fun_sum _ fun i _ => analyticAt_const.mul (log_analytic h i))
  have top {s : ℝ} (h : 0 < s) {p : ℝ × ℝ} (hp : 0 < p.2) : at_ L kind n d (1 / s) p ≤ P s := by
    rw [at_far D h hp]
    exact sub_le_sub_right (hpf.le (Vfar_mem D h.le) (show _ ∈ half from mul_pos hp h)) _
  -- the parameters of the best at `s`
  set par := fun s => ((pf s).1 - (pf s).2 / s * log s, (pf s).2 / s) with hpar
  have par_pos {s : ℝ} (h : 0 < s) : 0 < (par s).2 := div_pos (hpf s (Vfar_mem D h.le)).1 h
  have reach {s : ℝ} (h : 0 < s) : at_ L kind n d (1 / s) (par s) = P s := by
    rw [at_far D h (par_pos h)]
    have : ((par s).1 + (par s).2 * log s, (par s).2 * s) = pf s := by
      ext
      · simp only [hpar]; ring
      · simp only [hpar]; field_simp
    rw [this]
  -- a peak is a zero of the slope of `P`
  have peak_is {s : ℝ} (h : 0 < s) {p : ℝ × ℝ} (hp : p ∈ half) (hm : Peak L kind n d (1 / s) p) : p = par s ∧ deriv P s = 0 := by
    have hp0 : 0 < p.2 := hp
    have held := peak_held D hp hm
    have e1 : p = par s := by
      have hb := (hpf s (Vfar_mem D h.le)).1
      have h1 : (p.1 + p.2 * log s, p.2 * s) = pf s := by
        by_contra hne
        have h2 := (hpf s (Vfar_mem D h.le)).2 (p.1 + p.2 * log s, p.2 * s) (mul_pos hp0 h) hne
        have h3 := held _ (show par s ∈ half from par_pos h)
        have h4 : at_ L kind n d (1 / s) (par s) ≤ at_ L kind n d (1 / s) p := sub_le_sub_right h3 _
        rw [reach h, at_far D h hp0] at h4
        simp only [hP] at h4; linarith
      have g1 : p.1 + p.2 * log s = (pf s).1 := congrArg Prod.fst h1
      have g2 : p.2 * s = (pf s).2 := congrArg Prod.snd h1
      ext
      · simp only [hpar, ← g1, ← g2]; field_simp; ring
      · simp only [hpar, ← g2]; field_simp
    refine ⟨e1, IsLocalMax.deriv_eq_zero ?_⟩
    have cp := cpf.continuousAt (Vfar_open.mem_nhds (Vfar_mem D h.le))
    have c1 : ContinuousAt (fun s => (pf s).1) s := continuous_fst.continuousAt.comp cp
    have c2 : ContinuousAt (fun s => (pf s).2 / s) s := (continuous_snd.continuousAt.comp cp).div continuousAt_id h.ne'
    have c : ContinuousAt (fun s => (1 / s, par s)) s := (continuousAt_const.div continuousAt_id h.ne').prodMk
      ((c1.sub (c2.mul (continuousAt_log h.ne'))).prodMk c2)
    have t : Tendsto (fun s => (1 / s, par s)) (𝓝 s) (𝓝 (1 / s, p)) := by rw [e1]; exact c.tendsto
    filter_upwards [t.eventually hm, Ioi_mem_nhds h] with t h2 h3
    have h2 : at_ L kind n d (1 / t) (par t) ≤ at_ L kind n d (1 / s) p := h2
    rwa [reach h3, e1, reach h] at h2
  -- none far out, so `P` is not a constant
  obtain ⟨v₀, hv₀, near⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (no_peak_near hs D ho)
  have hv₀ : (0 : ℝ) < v₀ := hv₀
  have not_all : ¬EqOn (deriv P) 0 (Ici 0) := fun hc => by
    set s := 2 / v₀ with hsdef
    have h : 0 < s := by positivity
    have const (t : ℝ) (ht : 0 < t) : P t = P s :=
      isOpen_Ioi.is_const_of_deriv_eq_zero isPreconnected_Ioi (fun u (hu : 0 < u) => (aP u (Vfar_mem D hu.le)).differentiableAt.differentiableWithinAt)
        (fun u (hu : 0 < u) => hc (mem_Ici.mpr hu.le)) (show t ∈ Ioi 0 from ht) (show s ∈ Ioi 0 from h)
    have hin : 1 / s ∈ Ioo 0 v₀ := ⟨by positivity, by rw [hsdef, one_div_div]; linarith⟩
    refine near hin (par s) (par_pos h) ?_
    have o : IsOpen {q : ℝ × (ℝ × ℝ) | 0 < q.1 ∧ 0 < q.2.2} := (isOpen_Ioi (a := (0 : ℝ))).prod isOpen_half
    filter_upwards [o.mem_nhds (show ((1 / s, par s) : ℝ × (ℝ × ℝ)) ∈ _ from ⟨hin.1, par_pos h⟩)] with q hq
    have h1 := top (one_div_pos.mpr hq.1) (p := q.2) hq.2
    rw [one_div_one_div, const _ (one_div_pos.mpr hq.1)] at h1
    exact h1.trans_eq (reach h).symm
  have an : AnalyticOnNhd ℝ (deriv P) (Ici 0) := fun s h => (aP s (Vfar_mem D h)).deriv
  have fin : {s | s ∈ Icc 0 (1 / v₀) ∧ deriv P s = 0}.Finite := by
    by_contra hinf
    obtain ⟨c, hc, acc⟩ := Set.Infinite.exists_accPt_of_subset_isCompact hinf isCompact_Icc fun s h => h.1
    refine not_all (an.eqOn_zero_of_preconnected_of_frequently_eq_zero isPreconnected_Ici (show c ∈ Ici 0 from hc.1) ?_)
    exact (accPt_iff_frequently_nhdsNE.mp acc).mono fun s h => h.2
  refine (fin.image fun s => (1 / s, par s)).subset ?_
  rintro ⟨v, p⟩ ⟨hv, hp, hm⟩
  have hv : 0 < v := hv
  have e : v = 1 / (1 / v) := (one_div_one_div v).symm
  have hs' : 0 < 1 / v := by positivity
  change Peak L kind n d v p at hm
  have hm' := hm
  rw [e] at hm'
  obtain ⟨h1, h2⟩ := peak_is hs' hp hm'
  refine ⟨1 / v, ⟨⟨hs'.le, ?_⟩, h2⟩, by simp only [← h1, one_div_one_div]⟩
  by_contra hlt
  have : v < v₀ := (one_div_lt_one_div hv₀ hv).mp (not_le.mp hlt)
  exact near ⟨hv, this⟩ p hp hm

/-! ## For the rows of the page -/

noncomputable def kindOf (r : OffRow) : Kind := match r.seen with
  | .running _ => .running
  | .failedBy _ => .failedBy
  | _ => .failed

noncomputable def ageOf (r : OffRow) : ℝ := match r.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween x _ => x

lemma row_at {r : OffRow} {x₁ : ℝ} (h : Later x₁ r) {γ : ℝ} (hγ : γ < x₁) (p : ℝ × ℝ) : rowVal L r γ p =
    (if kindOf r = .failed then r.n else 0) * log p.2 + r.n * tee L (kindOf r) (p.2 * log (ageOf r - x₁ + (x₁ - γ)) - p.1) -
      (if kindOf r = .failed then r.n else 0) * log (ageOf r - x₁ + (x₁ - γ)) := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, h⟩ := h
  have g (x : ℝ) : x - x₁ + (x₁ - γ) = x - γ := by ring
  cases seen with
  | failedAt x => simp only [rowVal, kindOf, ageOf, g, tee, ite_true]; ring
  | running x =>
    have h : x₁ ≤ x := h
    simp only [rowVal, kindOf, ageOf, g, tee, reduceCtorEq, ite_false, byAge_of_pos L (show 0 < x - γ by linarith)]; ring
  | failedBy x =>
    have h : x₁ < x := h
    simp only [rowVal, kindOf, ageOf, g, tee, reduceCtorEq, ite_false, byAge_of_pos L (show 0 < x - γ by linarith)]; ring
  | failedBetween x y => exact absurd h id

lemma total_at {rows : List OffRow} {x₁ : ℝ} (hr : ∀ r ∈ rows, Later x₁ r) {γ : ℝ} (hγ : γ < x₁) (p : ℝ × ℝ) :
    OffsetsMixturesOffsetRows.total L rows γ p =
      at_ L (fun i : Fin rows.length => kindOf rows[i]) (fun i => rows[i].n) (fun i => ageOf rows[i] - x₁) (x₁ - γ) p := by
  classical
  have e : OffsetsMixturesOffsetRows.total L rows γ p = ∑ i : Fin rows.length, rowVal L rows[i] γ p :=
    (Fin.sum_univ_fun_getElem rows (fun r => rowVal L r γ p)).symm
  rw [e, at_, lik, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [row_at (hr rows[i] (List.getElem_mem _)) hγ]
  unfold fails
  congr!

/-- **Theorem 7b** of offsets_mixtures.rst for a Weibull, a LogNormal and a LogLogistic (any analytic law whose log density bends down): on exact
failures, running units and units found failed by an age after the first failure, without a running unit last seen before it, the
number of peaks is finite. -/
theorem three_finitely_many_peaks (hs : Smooth L) {rows : List OffRow} {x₁ : ℝ} (hr : ∀ r ∈ rows, Later x₁ r) (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁) :
    {q : ℝ × (ℝ × ℝ) | q.1 < x₁ ∧ q.2 ∈ half ∧ IsLocalMax (fun q : ℝ × (ℝ × ℝ) => OffsetsMixturesOffsetRows.total L rows q.1 q.2) q}.Finite := by
  have D : Data (fun i : Fin rows.length => kindOf rows[i]) (fun i => rows[i].n) (fun i => ageOf rows[i] - x₁) := by
    have a (i : Fin rows.length) := hr rows[i] (List.getElem_mem _)
    refine ⟨fun i => (a i).1, fun i => ?_, ?_, fun i hi => ?_⟩
    · have h := (a i).2
      unfold ageOf
      generalize rows[i].seen = s at h
      cases s with
      | failedAt x => exact sub_nonneg.mpr h
      | running x => exact sub_nonneg.mpr h
      | failedBy x => exact sub_nonneg.mpr (le_of_lt h)
      | failedBetween x y => exact absurd h id
    · obtain ⟨r, hm, hr⟩ := h1
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hm
      exact ⟨⟨i, hi⟩, by simp [kindOf, hr], by simp [ageOf, hr]⟩
    · have h := (a i).2
      simp only [kindOf] at hi
      unfold ageOf
      generalize rows[i].seen = s at h hi
      cases s with
      | failedAt x => simp at hi
      | running x => simp at hi
      | failedBy x => exact sub_pos.mpr h
      | failedBetween x y => exact absurd h id
  refine ((finite_peaks hs D).image fun q => (x₁ - q.1, q.2)).subset ?_
  rintro ⟨γ, p⟩ ⟨hγ, hp, hm⟩
  have hγ : γ < x₁ := hγ
  refine ⟨(x₁ - γ, p), ⟨sub_pos.mpr hγ, hp, ?_⟩, by simp⟩
  have t : Tendsto (fun q : ℝ × (ℝ × ℝ) => (x₁ - q.1, q.2)) (𝓝 (x₁ - γ, p)) (𝓝 (γ, p)) := by
    have : Continuous fun q : ℝ × (ℝ × ℝ) => (x₁ - q.1, q.2) := by fun_prop
    simpa using this.tendsto (x₁ - γ, p)
  have near : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (x₁ - γ, p), 0 < q.1 := (continuous_fst.tendsto _).eventually (lt_mem_nhds (sub_pos.mpr hγ))
  filter_upwards [t.eventually hm, near] with q h2 h3
  have h2 : OffsetsMixturesOffsetRows.total L rows (x₁ - q.1) q.2 ≤ OffsetsMixturesOffsetRows.total L rows γ p := h2
  rwa [total_at hr hγ, total_at hr (show x₁ - q.1 < x₁ by linarith), sub_sub_cancel] at h2

end Surpyval.OffsetsMixturesFiniteThree

#print axioms Surpyval.OffsetsMixturesFiniteThree.three_finitely_many_peaks
