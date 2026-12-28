import Mathlib

/-!
# One entry age, for the Logistic and the LogLogistic: the function behind the likelihood

Theorem 7a of `docs/proofs/truncated.rst`. Units `i` with the weights `n i`, `d i = 1` for a failure and 0 for a unit still running, and the time `t i > 0` since the entry, the same for all. With `a` one over the spread and `Q` the chance that a unit had failed by the
entry, the log-likelihood is, but for a number, `D log a + a ∑ n d t + D v - ∑ n (1 + d) log (1 + e^v (e^(a t) - 1))`, `v = log Q` (`Sample.lik`). That makes sense for every `v`, not only for `v < 0`, and at `v = 0` it is the exponential law on the scale of the times.

* `Sample.path_falls`: at each `a` there is one best `v`, and along that path the slope in `a` falls strictly. So there is one point at most at which both slopes are 0, and it is the highest one (`Sample.flat_best`).
* `Sample.exists_iff`: there is one with `v < 0` exactly if `a0 < H` and not all failures are at the greatest time, where `∑ n (1 + d) e^(- a0 t) = ∑ n`, and `H` is the number of failures over the sum of the times.
-/

open Real Set Filter Topology

namespace Surpyval

/-- The slope of the root `c x` of `F x`, where `F x` moves with its second number at the rate `F2 x`. -/
lemma implicit_slope {F F2 : ℝ → ℝ → ℝ} {c : ℝ → ℝ} {a f1 : ℝ} {U : Set ℝ} (hU : U ∈ 𝓝 a) (h0 : ∀ x ∈ U, F x (c x) = 0) (cc : ContinuousAt c a)
    (h1 : HasDerivAt (fun x => F x (c a)) f1 a) (h2 : ContinuousAt (fun q : ℝ × ℝ => F2 q.1 q.2) (a, c a)) (hn : ∀ x ∈ U, ∀ y, F2 x y ≠ 0)
    (between : ∀ x, ∃ y, x ∈ U → |y - c a| ≤ |c x - c a| ∧ -F x (c a) = F2 x y * (c x - c a)) : HasDerivAt c (-f1 / F2 a (c a)) a := by
  choose y hy using between
  have pos : ∀ᶠ x in 𝓝[≠] a, x ∈ U := nhdsWithin_le_nhds hU
  have cp := cc.tendsto.mono_left (nhdsWithin_le_nhds (s := {a}ᶜ))
  have ly : Tendsto y (𝓝[≠] a) (𝓝 (c a)) := by
    rw [tendsto_iff_dist_tendsto_zero] at cp ⊢
    refine squeeze_zero' (Eventually.of_forall fun x => dist_nonneg) (pos.mono fun x hx => ?_) cp
    rw [Real.dist_eq, Real.dist_eq]; exact (hy x hx).1
  have lvv : Tendsto (fun x => F2 x (y x)) (𝓝[≠] a) (𝓝 (F2 a (c a))) := by
    have k : Tendsto (fun x => (x, y x)) (𝓝[≠] a) (𝓝 (a, c a)) := (tendsto_id.mono_left nhdsWithin_le_nhds).prodMk_nhds ly
    exact Tendsto.comp (g := fun q : ℝ × ℝ => F2 q.1 q.2) h2 k
  have ls : Tendsto (fun x => (F x (c a) - F a (c a)) / (x - a)) (𝓝[≠] a) (𝓝 f1) := by
    have k := hasDerivAt_iff_tendsto_slope.mp h1
    rwa [slope_fun_def_field] at k
  rw [h0 a (mem_of_mem_nhds hU)] at ls
  rw [hasDerivAt_iff_tendsto_slope, slope_fun_def_field]
  have alg : ∀ A B C D : ℝ, -A = B * C → B ≠ 0 → D ≠ 0 → -((A - 0) / D) / B = C / D := fun A B C D e hB hD => by
    rw [show A = -(B * C) by linarith]; field_simp; ring
  refine Tendsto.congr' ?_ (ls.neg.div lvv (hn a (mem_of_mem_nhds hU) _))
  filter_upwards [pos, self_mem_nhdsWithin] with x hx hne
  exact alg _ _ _ _ (hy x hx).2 (hn x hx _) (sub_ne_zero.mpr hne)

/-- Units under watch from the same age on. -/
structure Sample (ι : Type*) where
  n : ι → ℝ
  d : ι → ℝ
  t : ι → ℝ

namespace Sample

variable {ι : Type*} [Fintype ι] (s : Sample ι)

/-- Weights and times above 0, and at least one failure. -/
def Good : Prop := (∀ i, 0 < s.n i ∧ (s.d i = 0 ∨ s.d i = 1) ∧ 0 < s.t i) ∧ ∃ i, s.d i = 1

noncomputable def m (i : ι) : ℝ := s.n i * (1 + s.d i)
/-- The weight of the failures, and of all. -/
noncomputable def D : ℝ := ∑ i, s.n i * s.d i
noncomputable def N : ℝ := ∑ i, s.n i
/-- The times of the failures, and of all. -/
noncomputable def Tf : ℝ := ∑ i, s.n i * s.d i * s.t i
noncomputable def T : ℝ := ∑ i, s.n i * s.t i

/-- `e^v (e^(a t) - 1)`, for a unit. -/
noncomputable def z (i : ι) (a v : ℝ) : ℝ := exp v * (exp (a * s.t i) - 1)

/-- The log-likelihood, but for a number. -/
noncomputable def lik (a v : ℝ) : ℝ := s.D * log a + a * s.Tf + s.D * v - ∑ i, s.m i * log (1 + s.z i a v)

/-- Its slopes in `v` and in `a`. -/
noncomputable def inV (a v : ℝ) : ℝ := s.D - ∑ i, s.m i * (s.z i a v / (1 + s.z i a v))
noncomputable def inA (a v : ℝ) : ℝ := s.D / a + s.Tf - ∑ i, s.m i * (s.t i * ((s.z i a v + exp v) / (1 + s.z i a v)))

/-- The second slopes: in `v`, mixed, in `a`. -/
noncomputable def inVV (a v : ℝ) : ℝ := -∑ i, s.m i * (s.z i a v / (1 + s.z i a v) ^ 2)
noncomputable def inAV (a v : ℝ) : ℝ := -∑ i, s.m i * (s.t i * (s.z i a v + exp v) / (1 + s.z i a v) ^ 2)
noncomputable def inAA (a v : ℝ) : ℝ := -(s.D / a ^ 2) - ∑ i, s.m i * (s.t i ^ 2 * (s.z i a v + exp v) * (1 - exp v) / (1 + s.z i a v) ^ 2)

variable {s} (h : s.Good)
include h

omit [Fintype ι] in
lemma m_pos (i : ι) : 0 < s.m i := by
  obtain ⟨hn, hd, -⟩ := h.1 i
  unfold m; rcases hd with e | e <;> rw [e] <;> linarith

lemma D_pos : 0 < s.D := by
  obtain ⟨i, hi⟩ := h.2
  refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
  · obtain ⟨hn, hd, -⟩ := h.1 j
    rcases hd with e | e <;> rw [e] <;> linarith
  · rw [hi, mul_one]; exact (h.1 i).1

lemma N_pos : 0 < s.N := by
  obtain ⟨i, -⟩ := h.2
  exact Finset.sum_pos (fun j _ => (h.1 j).1) ⟨i, Finset.mem_univ i⟩

lemma T_pos : 0 < s.T := by
  obtain ⟨i, -⟩ := h.2
  exact Finset.sum_pos (fun j _ => mul_pos (h.1 j).1 (h.1 j).2.2) ⟨i, Finset.mem_univ i⟩

omit h in
lemma m_sum : ∑ i, s.m i = s.N + s.D := by
  unfold m N D; rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring

omit h in
lemma mt_sum : ∑ i, s.m i * s.t i = s.T + s.Tf := by
  unfold m T Tf; rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring

omit [Fintype ι] in
lemma z_pos (i : ι) {a : ℝ} (ha : 0 < a) (v : ℝ) : 0 < s.z i a v :=
  mul_pos (exp_pos v) (sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos ha (h.1 i).2.2)))

/-! ## The slopes, along any path -/

omit [Fintype ι] h in
lemma hasDeriv_z (i : ι) {a : ℝ} {v : ℝ → ℝ} {v' : ℝ} (hv : HasDerivAt v v' a) :
    HasDerivAt (fun a => s.z i a (v a)) (s.t i * (s.z i a (v a) + exp (v a)) + s.z i a (v a) * v') a := by
  refine (hv.exp.mul (((hasDerivAt_id a).mul_const (s.t i)).exp.sub_const 1)).congr_deriv ?_
  simp only [z, id]; ring

lemma hasDeriv_lik {a : ℝ} (ha : 0 < a) {v : ℝ → ℝ} {v' : ℝ} (hv : HasDerivAt v v' a) :
    HasDerivAt (fun a => s.lik a (v a)) (s.inA a (v a) + s.inV a (v a) * v') a := by
  have h1 := (((hasDerivAt_log ha.ne').const_mul s.D).add ((hasDerivAt_id a).mul_const s.Tf)).add (hv.const_mul s.D)
  have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (((hasDeriv_z (s := s) i hv).const_add 1).log (by linarith [z_pos h i ha (v a)])).const_mul (s.m i)
  refine (h1.sub h2).congr_deriv ?_
  unfold inA inV
  rw [sub_mul, Finset.sum_mul, show ∀ x y z w u : ℝ, x + y - z + (w - u) = x + y + w - (z + u) by intros; ring, ← Finset.sum_add_distrib]
  refine congrArg₂ (· - ·) (by ring) (Finset.sum_congr rfl fun i _ => by ring)

lemma hasDeriv_inV {a : ℝ} (ha : 0 < a) {v : ℝ → ℝ} {v' : ℝ} (hv : HasDerivAt v v' a) :
    HasDerivAt (fun a => s.inV a (v a)) (s.inAV a (v a) + s.inVV a (v a) * v') a := by
  have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ((hasDeriv_z (s := s) i hv).div ((hasDeriv_z (s := s) i hv).const_add 1) (by linarith [z_pos h i ha (v a)])).const_mul (s.m i)
  refine (h2.const_sub s.D).congr_deriv ?_
  unfold inAV inVV
  rw [neg_mul, Finset.sum_mul, ← neg_add, ← Finset.sum_add_distrib]
  refine congrArg Neg.neg (Finset.sum_congr rfl fun i _ => ?_)
  have := z_pos h i ha (v a)
  field_simp; ring

lemma hasDeriv_inA {a : ℝ} (ha : 0 < a) {v : ℝ → ℝ} {v' : ℝ} (hv : HasDerivAt v v' a) :
    HasDerivAt (fun a => s.inA a (v a)) (s.inAA a (v a) + s.inAV a (v a) * v') a := by
  have h1 := ((hasDerivAt_const a s.D).div (hasDerivAt_id a) ha.ne').add_const s.Tf
  have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun i _ =>
    ((((hasDeriv_z (s := s) i hv).add hv.exp).div ((hasDeriv_z (s := s) i hv).const_add 1) (by linarith [z_pos h i ha (v a)])).const_mul (s.t i)).const_mul (s.m i)
  refine (h1.sub h2).congr_deriv ?_
  unfold inAA inAV
  rw [neg_mul, Finset.sum_mul, show ∀ x y w : ℝ, -x - y + -w = -x - (y + w) by intros; ring, ← Finset.sum_add_distrib]
  refine congrArg₂ (· - ·) (by simp only [id]; field_simp; ring) (Finset.sum_congr rfl fun i _ => ?_)
  have := z_pos h i ha (v a)
  simp only [Pi.add_apply]
  field_simp; ring

/-! ## The best `v` for each `a` -/

/-- The slope in `v` falls strictly. -/
lemma inVV_neg {a : ℝ} (ha : 0 < a) (v : ℝ) : s.inVV a v < 0 := by
  obtain ⟨i, -⟩ := h.2
  refine neg_neg_of_pos (Finset.sum_pos (fun j _ => ?_) ⟨i, Finset.mem_univ i⟩)
  have := z_pos h j ha v
  have := m_pos h j
  positivity

lemma deriv_v {a : ℝ} (ha : 0 < a) (v : ℝ) : HasDerivAt (fun v => s.lik a v) (s.inV a v) v ∧ HasDerivAt (fun v => s.inV a v) (s.inVV a v) v := by
  have dz : ∀ i, HasDerivAt (fun v => s.z i a v) (s.z i a v) v := fun i => (hasDerivAt_exp v).mul_const _
  constructor
  · have h1 := ((hasDerivAt_id v).const_mul s.D).const_add (s.D * log a + a * s.Tf)
    have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (((dz i).const_add 1).log (by linarith [z_pos h i ha v])).const_mul (s.m i)
    exact (h1.sub h2).congr_deriv (by unfold inV; rw [mul_one])
  · have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ((dz i).div ((dz i).const_add 1) (by linarith [z_pos h i ha v])).const_mul (s.m i)
    refine (h2.const_sub s.D).congr_deriv ?_
    unfold inVV
    refine congrArg Neg.neg (Finset.sum_congr rfl fun i _ => ?_)
    have := z_pos h i ha v
    field_simp; ring

lemma inV_anti {a : ℝ} (ha : 0 < a) : StrictAnti (s.inV a) :=
  strictAnti_of_deriv_neg fun v => by rw [(deriv_v h ha v).2.deriv]; exact inVV_neg h ha v

lemma inV_continuous {a : ℝ} (ha : 0 < a) : Continuous (s.inV a) := continuous_iff_continuousAt.mpr fun v => (deriv_v h ha v).2.continuousAt

lemma exists_place {a : ℝ} (ha : 0 < a) : ∃ v, s.inV a v = 0 := by
  have z0 : ∀ i, Tendsto (fun v => s.z i a v) atBot (𝓝 0) := fun i => by simpa [z] using tendsto_exp_atBot.mul_const (exp (a * s.t i) - 1)
  have z1 : ∀ i, Tendsto (fun v => s.z i a v) atTop atTop := fun i =>
    tendsto_exp_atTop.atTop_mul_const (sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos ha (h.1 i).2.2)))
  have l0 : Tendsto (s.inV a) atBot (𝓝 s.D) := by
    have : Tendsto (s.inV a) atBot (𝓝 (s.D - ∑ i, s.m i * (0 / (1 + 0)))) :=
      tendsto_const_nhds.sub (tendsto_finsetSum _ fun i _ => ((z0 i).div ((z0 i).const_add 1) (by norm_num)).const_mul (s.m i))
    simpa using this
  have l1 : Tendsto (s.inV a) atTop (𝓝 (-s.N)) := by
    have one : ∀ i, Tendsto (fun v => s.z i a v / (1 + s.z i a v)) atTop (𝓝 1) := fun i => by
      have := (tendsto_const_nhds (x := (1:ℝ))).sub (tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_left _ 1 (z1 i)))
      rw [sub_zero] at this
      refine this.congr fun v => ?_
      have := z_pos h i ha v
      simp only [Function.comp]; field_simp; ring
    have : Tendsto (s.inV a) atTop (𝓝 (s.D - ∑ i, s.m i * 1)) := tendsto_const_nhds.sub (tendsto_finsetSum _ fun i _ => (one i).const_mul (s.m i))
    simp only [mul_one, m_sum] at this
    convert this using 2; ring
  obtain ⟨v0, hv0⟩ := (l0.eventually (lt_mem_nhds (D_pos h))).exists
  obtain ⟨v1, hv1⟩ := (l1.eventually (gt_mem_nhds (neg_neg_of_pos (N_pos h)))).exists
  exact mem_range_of_exists_le_of_exists_ge (inV_continuous h ha) ⟨v1, hv1.le⟩ ⟨v0, hv0.le⟩

omit h in
open Classical in
/-- The best `v`. -/
noncomputable def place (s : Sample ι) (a : ℝ) : ℝ := if h : ∃ v, s.inV a v = 0 then h.choose else 0

lemma place_spec {a : ℝ} (ha : 0 < a) : s.inV a (s.place a) = 0 := by
  unfold place; rw [dite_eq_left (exists_place h ha)]; exact (exists_place h ha).choose_spec

lemma place_iff {a v : ℝ} (ha : 0 < a) : s.inV a v = 0 ↔ v = s.place a :=
  ⟨fun e => (inV_anti h ha).injective (e.trans (place_spec h ha).symm), fun e => e ▸ place_spec h ha⟩

lemma place_best {a : ℝ} (ha : 0 < a) (v : ℝ) : s.lik a v ≤ s.lik a (s.place a) ∧ (v ≠ s.place a → s.lik a v < s.lik a (s.place a)) := by
  have c : Continuous (s.lik a) := continuous_iff_continuousAt.mpr fun v => (deriv_v h ha v).1.continuousAt
  have strict : v ≠ s.place a → s.lik a v < s.lik a (s.place a) := fun hne => by
    have e := place_spec h ha
    rcases lt_or_gt_of_ne hne with hv | hv
    · obtain ⟨x, hx, k⟩ := exists_hasDerivAt_eq_slope (s.lik a) (s.inV a) hv c.continuousOn fun x _ => (deriv_v h ha x).1
      have : 0 < s.inV a x := e ▸ inV_anti h ha hx.2
      rw [k, lt_div_iff₀ (by linarith)] at this; linarith
    · obtain ⟨x, hx, k⟩ := exists_hasDerivAt_eq_slope (s.lik a) (s.inV a) hv c.continuousOn fun x _ => (deriv_v h ha x).1
      have : s.inV a x < 0 := e ▸ inV_anti h ha hx.1
      rw [k, div_lt_iff₀ (by linarith)] at this; linarith
  refine ⟨?_, strict⟩
  by_cases hne : v = s.place a
  · rw [hne]
  · exact (strict hne).le

/-! ## The path is smooth -/

lemma inV_near {a : ℝ} (ha : 0 < a) (v : ℝ) : HasDerivAt (fun a => s.inV a v) (s.inAV a v) a := by
  simpa using hasDeriv_inV h ha (hasDerivAt_const a v)

lemma place_continuous {a : ℝ} (ha : 0 < a) : ContinuousAt s.place a := by
  rw [Metric.continuousAt_iff']
  intro ε hε
  have e := place_spec h ha
  have h1 : 0 < s.inV a (s.place a - ε) := e ▸ inV_anti h ha (by linarith)
  have h2 : s.inV a (s.place a + ε) < 0 := e ▸ inV_anti h ha (by linarith)
  filter_upwards [(inV_near h ha _).continuousAt.eventually (lt_mem_nhds h1), (inV_near h ha _).continuousAt.eventually (gt_mem_nhds h2), Ioi_mem_nhds ha] with x x1 x2 x3
  have ex := place_spec h x3
  have k1 : s.place a - ε < s.place x := by
    by_contra hc
    have := (inV_anti h x3).antitone (not_lt.mp hc); linarith
  have k2 : s.place x < s.place a + ε := by
    by_contra hc
    have := (inV_anti h x3).antitone (not_lt.mp hc); linarith
  rw [Real.dist_eq, abs_lt]; constructor <;> linarith

lemma inVV_continuous {a : ℝ} (ha : 0 < a) (v : ℝ) : ContinuousAt (fun q : ℝ × ℝ => s.inVV q.1 q.2) (a, v) := by
  unfold inVV
  refine (tendsto_finsetSum _ fun i _ => ?_).neg
  have cz : ContinuousAt (fun q : ℝ × ℝ => s.z i q.1 q.2) (a, v) := by unfold z; fun_prop
  exact ((cz.div ((cz.const_add 1).pow 2) (by
    have := z_pos h i ha v
    exact (pow_pos (by linarith : 0 < 1 + s.z i a v) 2).ne')).const_mul (s.m i)).tendsto

/-- Between two places the slope in `v` falls at a rate that is taken somewhere between them. -/
lemma place_between (a x : ℝ) : ∃ y, 0 < x → |y - s.place a| ≤ |s.place x - s.place a| ∧ -s.inV x (s.place a) = s.inVV x y * (s.place x - s.place a) := by
  by_cases hx : 0 < x
  · have ex := place_spec h hx
    rcases lt_trichotomy (s.place x) (s.place a) with k | k | k
    · obtain ⟨y, hy, e⟩ := exists_hasDerivAt_eq_slope (s.inV x) (s.inVV x) k (inV_continuous h hx).continuousOn fun y _ => (deriv_v h hx y).2
      refine ⟨y, fun _ => ⟨?_, ?_⟩⟩
      · rw [abs_of_neg (by linarith [hy.2]), abs_of_neg (by linarith)]; linarith [hy.1]
      · rw [e, ex]; have : s.place a - s.place x ≠ 0 := by linarith
        field_simp; ring
    · exact ⟨s.place a, fun _ => ⟨by simp, by rw [k, sub_self, mul_zero, ← k, ex, neg_zero]⟩⟩
    · obtain ⟨y, hy, e⟩ := exists_hasDerivAt_eq_slope (s.inV x) (s.inVV x) k (inV_continuous h hx).continuousOn fun y _ => (deriv_v h hx y).2
      refine ⟨y, fun _ => ⟨?_, ?_⟩⟩
      · rw [abs_of_pos (by linarith [hy.1]), abs_of_pos (by linarith)]; linarith [hy.2]
      · rw [e, ex]; have : s.place x - s.place a ≠ 0 := by linarith
        field_simp; ring
  · exact ⟨0, fun h => absurd h hx⟩

/-- **How the best `v` moves with `a`.** -/
lemma hasDeriv_place {a : ℝ} (ha : 0 < a) : HasDerivAt s.place (-s.inAV a (s.place a) / s.inVV a (s.place a)) a :=
  implicit_slope (F := s.inV) (F2 := s.inVV) (Ioi_mem_nhds ha) (fun x hx => place_spec h hx) (place_continuous h ha) (inV_near h ha _) (inVV_continuous h ha _)
    (fun x hx y => (inVV_neg h hx y).ne) fun x => by
      obtain ⟨y, hy⟩ := place_between h a x
      exact ⟨y, hy⟩

/-! ## Along the path -/

omit [Fintype ι] h in
/-- `x < sinh`: the geometric mean of two different numbers is below their logarithmic mean. -/
lemma mean_below {x : ℝ} (hx : 0 < x) : x ^ 2 * exp x < (exp x - 1) ^ 2 := by
  have h1 : x / 2 < sinh (x / 2) := self_lt_sinh_iff.mpr (by linarith)
  have e2 : exp (x / 2) * exp (-(x / 2)) = 1 := by rw [← exp_add]; simp
  have e1 : exp x = exp (x / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
  have e3 : exp x - 1 = 2 * sinh (x / 2) * exp (x / 2) := by rw [sinh_eq, e1]; linear_combination e2
  rw [e3, e1]
  have p := exp_pos (x / 2)
  have : x ^ 2 < (2 * sinh (x / 2)) ^ 2 := pow_lt_pow_left₀ (by linarith) hx.le (by norm_num)
  nlinarith [pow_pos p 2]

omit [Fintype ι] h in
/-- One row of Step 3. -/
lemma row_step {x Q z : ℝ} (hx : 0 < x) (hQ : 0 < Q) (hz : z = Q * (exp x - 1)) :
    (x * (z + Q) / (1 + z) ^ 2) ^ 2 < z / (1 + z) ^ 2 * (z / (1 + z) + x ^ 2 * (z + Q) * (1 - Q) / (1 + z) ^ 2) := by
  have z0 : 0 < z := by rw [hz]; exact mul_pos hQ (sub_pos.mpr (one_lt_exp_iff.mpr hx))
  have k : x ^ 2 * (Q * (z + Q)) < z ^ 2 := by
    have := mul_lt_mul_of_pos_left (mean_below hx) (pow_pos hQ 2)
    rw [hz]; nlinarith
  have e : z / (1 + z) ^ 2 * (z / (1 + z) + x ^ 2 * (z + Q) * (1 - Q) / (1 + z) ^ 2) - (x * (z + Q) / (1 + z) ^ 2) ^ 2 =
      (z ^ 2 - x ^ 2 * (Q * (z + Q))) / (1 + z) ^ 3 := by field_simp; ring
  have : 0 < (z ^ 2 - x ^ 2 * (Q * (z + Q))) / (1 + z) ^ 3 := div_pos (by linarith) (by positivity)
  linarith

omit h in
/-- The inequality of Cauchy and Schwarz, strict in every term. -/
lemma sums_step {p r y : ι → ℝ} (hι : Nonempty ι) (hp : ∀ i, 0 < p i) (hy : ∀ i, y i ^ 2 < p i * r i) : (∑ i, y i) ^ 2 < (∑ i, p i) * ∑ i, r i := by
  have P : 0 < ∑ i, p i := Finset.sum_pos (fun i _ => hp i) Finset.univ_nonempty
  set c := (∑ i, y i) / ∑ i, p i with hc
  have each : ∀ i, 2 * c * y i - c ^ 2 * p i < r i := fun i => by
    have h1 : y i ^ 2 / p i < r i := by rw [div_lt_iff₀ (hp i)]; linarith [hy i]
    have h2 : 0 ≤ (y i - c * p i) ^ 2 / p i := div_nonneg (sq_nonneg _) (hp i).le
    have h3 : (y i - c * p i) ^ 2 / p i = y i ^ 2 / p i - (2 * c * y i - c ^ 2 * p i) := by have := (hp i).ne'; field_simp; ring
    linarith
  have sum := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i (_ : i ∈ Finset.univ) => each i
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at sum
  have e : (∑ i, p i) * (2 * c * ∑ i, y i - c ^ 2 * ∑ i, p i) = (∑ i, y i) ^ 2 := by rw [hc]; field_simp; ring
  rw [← e]; exact mul_lt_mul_of_pos_left sum P

/-- The slope in `a` along the path. -/
noncomputable def _root_.Surpyval.Sample.along (s : Sample ι) (a : ℝ) : ℝ := s.inA a (s.place a)

/-- **Step 3.** It falls. -/
lemma hasDeriv_along {a : ℝ} (ha : 0 < a) : ∃ g < 0, HasDerivAt s.along g a := by
  refine ⟨_, ?_, hasDeriv_inA h ha (hasDeriv_place h ha)⟩
  set v := s.place a with hv
  have onpath := place_spec h ha
  rw [← hv] at onpath
  have hι : Nonempty ι := ⟨h.2.choose⟩
  set Q := exp v with hQ
  have Q0 : 0 < Q := exp_pos v
  have key := sums_step hι (p := fun i => s.m i * (s.z i a v / (1 + s.z i a v) ^ 2))
    (r := fun i => s.m i * (s.z i a v / (1 + s.z i a v) + (a * s.t i) ^ 2 * (s.z i a v + Q) * (1 - Q) / (1 + s.z i a v) ^ 2))
    (y := fun i => s.m i * ((a * s.t i) * (s.z i a v + Q) / (1 + s.z i a v) ^ 2))
    (fun i => by have := z_pos h i ha v; have := m_pos h i; positivity) fun i => by
      have m0 := m_pos h i
      have := mul_lt_mul_of_pos_left (row_step (mul_pos ha (h.1 i).2.2) Q0 (rfl : s.z i a v = Q * (exp (a * s.t i) - 1))) (pow_pos m0 2)
      calc (s.m i * ((a * s.t i) * (s.z i a v + Q) / (1 + s.z i a v) ^ 2)) ^ 2 = s.m i ^ 2 * ((a * s.t i) * (s.z i a v + Q) / (1 + s.z i a v) ^ 2) ^ 2 := by ring
        _ < _ := this
        _ = _ := by ring
  have eP : ∑ i, s.m i * (s.z i a v / (1 + s.z i a v) ^ 2) = -s.inVV a v := by unfold inVV; ring
  have eY : ∑ i, s.m i * ((a * s.t i) * (s.z i a v + Q) / (1 + s.z i a v) ^ 2) = -(a * s.inAV a v) := by
    unfold inAV; rw [mul_neg, neg_neg, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [hQ]; ring
  have eR : ∑ i, s.m i * (s.z i a v / (1 + s.z i a v) + (a * s.t i) ^ 2 * (s.z i a v + Q) * (1 - Q) / (1 + s.z i a v) ^ 2) = -(a ^ 2 * s.inAA a v) := by
    unfold inAA
    have hD : s.D = ∑ i, s.m i * (s.z i a v / (1 + s.z i a v)) := by unfold inV at onpath; linarith
    have lin : ∀ x y : ℝ, -(a ^ 2 * (-(x / a ^ 2) - y)) = x + a ^ 2 * y := fun x y => by field_simp; ring
    rw [lin, hD, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [hQ]; ring
  rw [eP, eY, eR] at key
  have neg := inVV_neg h ha v
  have e : s.inAA a v + s.inAV a v * (-s.inAV a v / s.inVV a v) = (s.inAA a v * s.inVV a v - s.inAV a v ^ 2) / s.inVV a v := by
    have := neg.ne; field_simp; ring
  rw [e]
  refine div_neg_of_pos_of_neg ?_ neg
  have : 0 < a ^ 2 * (s.inAA a v * s.inVV a v - s.inAV a v ^ 2) := by nlinarith
  exact pos_of_mul_pos_right this (sq_nonneg a)

theorem path_falls : StrictAntiOn s.along (Ioi 0) := by
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun a ha => ?_) fun a ha => ?_
  · obtain ⟨g, -, hg⟩ := hasDeriv_along h ha; exact hg.continuousAt.continuousWithinAt
  · rw [interior_Ioi] at ha
    obtain ⟨g, hg0, hg⟩ := hasDeriv_along h ha; rw [hg.deriv]; exact hg0

lemma hasDeriv_top {a : ℝ} (ha : 0 < a) : HasDerivAt (fun a => s.lik a (s.place a)) (s.along a) a := by
  refine (hasDeriv_lik h ha (hasDeriv_place h ha)).congr_deriv ?_
  rw [place_spec h ha, zero_mul, add_zero]; rfl

/-- **A point at which both slopes are 0 is above all others.** -/
theorem flat_best {a v : ℝ} (ha : 0 < a) (hA : s.inA a v = 0) (hV : s.inV a v = 0) {a' v' : ℝ} (ha' : 0 < a') (hne : a' ≠ a ∨ v' ≠ v) : s.lik a' v' < s.lik a v := by
  have ev := (place_iff h ha).mp hV
  have e0 : s.along a = 0 := by unfold along; rw [← ev]; exact hA
  have cont : ∀ x, 0 < x → ContinuousAt (fun a => s.lik a (s.place a)) x := fun x hx => (hasDeriv_top h hx).continuousAt
  have top : a' ≠ a → s.lik a' (s.place a') < s.lik a (s.place a) := fun hne => by
    rcases lt_or_gt_of_ne hne with k | k
    · obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope (fun a => s.lik a (s.place a)) s.along k (fun x hx => (cont x (ha'.trans_le hx.1)).continuousWithinAt)
        fun x hx => hasDeriv_top h (ha'.trans hx.1)
      have : 0 < s.along x := e0 ▸ path_falls h (ha'.trans hx.1) ha hx.2
      rw [e, lt_div_iff₀ (by linarith)] at this; linarith
    · obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope (fun a => s.lik a (s.place a)) s.along k (fun x hx => (cont x (ha.trans_le hx.1)).continuousWithinAt)
        fun x hx => hasDeriv_top h (ha.trans hx.1)
      have : s.along x < 0 := e0 ▸ path_falls h ha (ha.trans hx.1) hx.1
      rw [e, div_lt_iff₀ (by linarith)] at this; linarith
  rw [ev]
  by_cases q : a' = a
  · subst q
    exact (place_best h ha v').2 (ev ▸ hne.resolve_left (fun h => h rfl))
  · exact ((place_best h ha' v').1).trans_lt (top q)

end Sample

end Surpyval

#print axioms Surpyval.Sample.flat_best
