import Mathlib.Analysis.Calculus.SmoothSeries
import Mathlib.Analysis.Analytic.OfScalars
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.Polynomial.Eval.Subring

/-!
# How many zeros a function made of exponentials, logs and antiderivatives has

A family `F l` of functions on an open interval `J`, one for each `l` (all the data), is made from numbers that
depend on `l` alone by sums, products, reciprocals, exponentials and antiderivatives. Then there is one ceiling on the
number of zeros in `J` for every `l`, unless `F l` is 0 all over `J`. The proof is Rolle's theorem, again and again.
-/

open Set Filter Topology

namespace Surpyval.GeneralZeroCount

/-! ## An antiderivative of an analytic function is analytic -/

theorem analytic_of_deriv {f f' : ℝ → ℝ} {x : ℝ} (h : ∀ᶠ y in 𝓝 x, HasDerivAt f (f' y) y)
    (a : AnalyticAt ℝ f' x) : AnalyticAt ℝ f x := by
  obtain ⟨p, r, hp⟩ := a
  obtain ⟨d, d0, hd⟩ := Metric.eventually_nhds_iff_ball.mp h
  obtain ⟨s, s0, hs⟩ : ∃ s : NNReal, 0 < s ∧ (s : ENNReal) < r := by
    obtain ⟨s, h1, h2⟩ := ENNReal.lt_iff_exists_nnreal_btwn.mp hp.r_pos
    exact ⟨s, by exact_mod_cast h1, h2⟩
  set q : ℕ → ℝ := fun n => p.coeff n with hq
  have sum : Summable fun n => |q n| * (s : ℝ) ^ n := by
    refine (p.summable_norm_mul_pow (hs.trans_le hp.r_le)).congr fun n => ?_
    rw [FormalMultilinearSeries.norm_apply_eq_norm_coef, Real.norm_eq_abs]
  have s0' : (0 : ℝ) < s := s0
  -- the series of the antiderivative
  set c : ℕ → ℝ := fun n => q (n - 1) / n with hc
  set u : ℕ → ℝ := fun n => if n = 0 then 0 else |q (n - 1)| * (s : ℝ) ^ (n - 1) with hu
  have su : Summable u := (summable_nat_add_iff 1).mp (sum.congr fun n => by simp [hu])
  have dg : ∀ n (z : ℝ), HasDerivAt (fun z => c n * z ^ n) (c n * (n * z ^ (n - 1))) z := fun n z =>
    (hasDerivAt_pow n z).const_mul (c n)
  have cn : ∀ n (z : ℝ), c n * (n * z ^ (n - 1)) = if n = 0 then 0 else q (n - 1) * z ^ (n - 1) := fun n z => by
    rcases n with _ | n
    · simp
    · have : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
      rw [hc]; simp only [Nat.add_sub_cancel]; rw [ite_eq_right (Nat.succ_ne_zero n)]; field_simp
  set g : ℝ → ℝ := fun z => ∑' n, c n * z ^ n with hg
  have gd : ∀ z ∈ Metric.ball (0 : ℝ) s, HasDerivAt g (f' (x + z)) z := by
    intro z hz
    have := hasDerivAt_tsum_of_isPreconnected (y₀ := 0) (y := z) su Metric.isOpen_ball
      (convex_ball (0 : ℝ) (s : ℝ)).isPreconnected (fun n y _ => dg n y) (fun n y hy => by
        rw [cn]
        show _ ≤ if n = 0 then 0 else |q (n - 1)| * (s : ℝ) ^ (n - 1)
        by_cases k : n = 0
        · simp [k]
        · rw [ite_eq_right k, ite_eq_right k]
          rw [Real.norm_eq_abs, abs_mul, abs_pow]
          rw [mem_ball_zero_iff, Real.norm_eq_abs] at hy
          exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg y) hy.le _) (abs_nonneg _))
      (Metric.mem_ball_self s0') (summable_of_ne_finset_zero (s := {0}) fun n hn => by
        simp only [Finset.mem_singleton] at hn
        simp [hn]) hz
    refine this.congr_deriv ?_
    have hz' : z ∈ Metric.eball (0 : ℝ) r := by
      rw [mem_eball_zero_iff]
      refine lt_of_lt_of_le ?_ hs.le
      rw [mem_ball_zero_iff] at hz
      rw [← ofReal_norm, ← ENNReal.ofReal_coe_nnreal]
      exact ENNReal.ofReal_lt_ofReal_iff s0' |>.mpr hz
    have hsum := hp.hasSum hz'
    have eq : ∀ n, (p n fun _ => z) = q n * z ^ n := fun n => by
      rw [FormalMultilinearSeries.apply_eq_pow_smul_coeff, smul_eq_mul, mul_comm]
    simp only [eq] at hsum
    simp only [cn]
    have h1 : HasSum (fun n => if n + 1 = 0 then (0 : ℝ) else q (n + 1 - 1) * z ^ (n + 1 - 1)) (f' (x + z)) := by
      simpa using hsum
    have := (hasSum_nat_add_iff (f := fun n => if n = 0 then (0 : ℝ) else q (n - 1) * z ^ (n - 1)) 1).mp h1
    simpa using this.tsum_eq
  have ga : AnalyticAt ℝ g 0 := by
    have rad : (s : ENNReal) ≤ (FormalMultilinearSeries.ofScalars ℝ c).radius := by
      refine FormalMultilinearSeries.le_radius_of_bound _ (s * ∑' n, u n) fun n => ?_
      rw [FormalMultilinearSeries.norm_apply_eq_norm_coef, FormalMultilinearSeries.coeff_ofScalars, Real.norm_eq_abs]
      have un : ∀ n, 0 ≤ u n := fun n => by simp only [hu]; split_ifs <;> positivity
      rcases n with _ | n
      · simp only [hc]; simp; exact mul_nonneg s0'.le (tsum_nonneg un)
      · have a := su.le_tsum (n + 1) fun j _ => un j
        have b : |c (n + 1)| ≤ |q n| := by
          simp only [hc, Nat.add_sub_cancel]
          rw [abs_div, Nat.abs_cast]
          exact div_le_self (abs_nonneg _) (by push_cast; linarith [Nat.cast_nonneg (α := ℝ) n])
        have e : u (n + 1) = |q n| * (s : ℝ) ^ n := by simp [hu]
        rw [e] at a
        calc |c (n + 1)| * (s : ℝ) ^ (n + 1) ≤ |q n| * (s : ℝ) ^ (n + 1) := mul_le_mul_of_nonneg_right b (by positivity)
          _ = s * (|q n| * (s : ℝ) ^ n) := by ring
          _ ≤ _ := mul_le_mul_of_nonneg_left a s0'.le
    have := ((FormalMultilinearSeries.ofScalars ℝ c).hasFPowerSeriesOnBall
      (lt_of_lt_of_le (by exact_mod_cast s0) rad)).analyticAt
    refine this.congr (Eventually.of_forall fun z => ?_)
    simp only [hg, FormalMultilinearSeries.sum]
    refine tsum_congr fun n => ?_
    rw [FormalMultilinearSeries.apply_eq_pow_smul_coeff, FormalMultilinearSeries.coeff_ofScalars, smul_eq_mul, mul_comm]
  -- `f` is `f x` and this series
  have m0 : 0 < min d (s : ℝ) := lt_min d0 s0'
  have near : ∀ y ∈ Metric.ball x (min d s), f y = f x + (g (y - x) - g 0) := by
    intro y hy
    have key : ∀ y ∈ Metric.ball x (min d s), HasDerivAt (fun y => f y - g (y - x)) 0 y := fun y hy => by
      have h1 := hd y (Metric.ball_subset_ball (min_le_left _ _) hy)
      have h2 := gd (y - x) (by
        rw [mem_ball_zero_iff, ← dist_eq_norm]; exact (Metric.mem_ball.mp hy).trans_le (min_le_right _ _))
      rw [show x + (y - x) = y by ring] at h2
      exact (h1.fun_sub (h2.comp_sub_const y x)).congr_deriv (sub_self _)
    have := (convex_ball x (min d (s : ℝ))).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (f := fun y => f y - g (y - x))
      (fun y hy => (key y hy).differentiableAt.differentiableWithinAt)
      (fun y hy => by
        rw [fderivWithin_of_isOpen Metric.isOpen_ball hy, (key y hy).hasFDerivAt.fderiv]; ext; simp)
      hy (Metric.mem_ball_self m0)
    simp only [sub_self] at this
    linarith
  have ha : AnalyticAt ℝ (fun y => f x + (g (y - x) - g 0)) x := by
    refine analyticAt_const.add (AnalyticAt.sub ?_ analyticAt_const)
    exact AnalyticAt.comp (g := g) (f := fun y => y - x) (by simpa using ga) (analyticAt_id.sub analyticAt_const)
  exact ha.congr (Metric.eventually_nhds_iff_ball.mpr ⟨_, m0, fun y hy => (near y hy).symm⟩)

/-! ## Points with another kind of point between any two of them -/

lemma between_two {R : ℝ → Prop} (S : Finset ℝ) (h : ∀ x ∈ S, ∀ y ∈ S, x < y → ∃ t, R t ∧ x < t ∧ t < y) :
    ∃ T : Finset ℝ, (∀ t ∈ T, R t ∧ ∃ x ∈ S, ∃ y ∈ S, x < t ∧ t < y) ∧ S.card ≤ T.card + 1 := by
  classical
  induction S using Finset.induction_on_max with
  | empty => exact ⟨∅, by simp, by simp⟩
  | insert m S hm ih =>
    obtain ⟨T, hT, c⟩ := ih fun x hx y hy => h x (Finset.mem_insert_of_mem hx) y (Finset.mem_insert_of_mem hy)
    have mS : m ∉ S := fun k => lt_irrefl _ (hm m k)
    rcases S.eq_empty_or_nonempty with rfl | ne
    · exact ⟨∅, by simp, by simp⟩
    · have top := S.max'_mem ne
      obtain ⟨t, rt, h1, h2⟩ := h _ (Finset.mem_insert_of_mem top) m (Finset.mem_insert_self m S) (hm _ top)
      have tT : t ∉ T := fun k => by
        obtain ⟨-, x, -, y, hy, -, ty⟩ := hT t k
        exact absurd (ty.trans_le (S.le_max' y hy)) (not_lt.mpr h1.le)
      refine ⟨insert t T, fun r hr => ?_, ?_⟩
      · rcases Finset.mem_insert.mp hr with rfl | hr
        · exact ⟨rt, _, Finset.mem_insert_of_mem top, m, Finset.mem_insert_self m S, h1, h2⟩
        · obtain ⟨a, x, hx, y, hy, k⟩ := hT r hr
          exact ⟨a, x, Finset.mem_insert_of_mem hx, y, Finset.mem_insert_of_mem hy, k⟩
      · rw [Finset.card_insert_of_notMem mS, Finset.card_insert_of_notMem tT]; omega

/-- `f` is 0 all over `J`, or has at most `N` zeros there. -/
def Few (J : Set ℝ) (f : ℝ → ℝ) (N : ℕ) : Prop :=
  (∀ t ∈ J, f t = 0) ∨ ∀ S : Finset ℝ, (∀ t ∈ S, t ∈ J ∧ f t = 0) → S.card ≤ N

lemma Few.mono {J : Set ℝ} {f : ℝ → ℝ} {N M : ℕ} (h : Few J f N) (hM : N ≤ M) : Few J f M :=
  h.imp id fun k S hS => (k S hS).trans hM

/-- The step of Rolle: `p` against `c`, by the zeros of `c p' - c' p`. -/
lemma rolle_step {J : Set ℝ} (hJ : J.OrdConnected) (oJ : IsOpen J) {p p' c c' : ℝ → ℝ}
    (hp : ∀ t ∈ J, HasDerivAt p (p' t) t) (hc : ∀ t ∈ J, HasDerivAt c (c' t) t) (ap : AnalyticOnNhd ℝ p J)
    {N M : ℕ} (h1 : Few J c N) (nz : ¬∀ t ∈ J, c t = 0) (h2 : Few J (fun t => c t * p' t - c' t * p t) M) :
    Few J p (N + (N + M + 1)) := by
  classical
  have h1 := h1.resolve_left nz
  have dq : ∀ t ∈ J, c t ≠ 0 → HasDerivAt (fun t => p t / c t) ((c t * p' t - c' t * p t) / c t ^ 2) t :=
    fun t ht k => ((hp t ht).fun_div (hc t ht) k).congr_deriv (by ring)
  -- the zeros of `p` where `c` is not 0
  have split : ∀ S : Finset ℝ, (∀ t ∈ S, t ∈ J ∧ p t = 0) → S.card ≤ N + (S.filter fun t => c t ≠ 0).card := by
    intro S hS
    have := h1 (S.filter fun t => c t = 0) fun t ht => by
      rw [Finset.mem_filter] at ht; exact ⟨(hS t ht.1).1, ht.2⟩
    have k := Finset.card_filter_add_card_filter_not (s := S) (fun t => c t = 0)
    simp only [ne_eq]; omega
  rcases h2 with z | h2
  · by_cases w : ∃ t ∈ J, c t ≠ 0 ∧ p t = 0
    · -- `p / c` is constant around, so 0, so `p` is 0 all over
      left
      obtain ⟨t, ht, ct, pt⟩ := w
      have U1 : ∀ᶠ s in 𝓝 t, s ∈ J := oJ.mem_nhds ht
      have U : ∀ᶠ s in 𝓝 t, s ∈ J ∧ c s ≠ 0 := U1.and ((hc t ht).continuousAt.eventually_ne ct)
      obtain ⟨e, e0, he⟩ := Metric.eventually_nhds_iff_ball.mp U
      have : ∀ᶠ s in 𝓝 t, p s = 0 := Metric.eventually_nhds_iff_ball.mpr ⟨e, e0, fun s hs => by
        have := (convex_ball t e).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (f := fun t => p t / c t)
          (fun y hy => (dq y (he y hy).1 (he y hy).2).differentiableAt.differentiableWithinAt)
          (fun y hy => by
            have d := dq y (he y hy).1 (he y hy).2
            have z' := z y (he y hy).1
            simp only at z'
            rw [z', zero_div] at d
            rw [fderivWithin_of_isOpen Metric.isOpen_ball hy, d.hasFDerivAt.fderiv]; ext; simp)
          hs (Metric.mem_ball_self e0)
        simp only [pt, zero_div] at this
        exact (div_eq_zero_iff.mp this).resolve_right (he s hs).2⟩
      exact fun s hs => ap.eqOn_zero_of_preconnected_of_eventuallyEq_zero hJ.isPreconnected ht this hs
    · right
      intro S hS
      push Not at w
      have : (S.filter fun t => c t ≠ 0) = ∅ := Finset.filter_eq_empty_iff.mpr fun t ht k =>
        w t (hS t ht).1 k (hS t ht).2
      have k := split S hS
      rw [this] at k; simp at k; omega
  · right
    intro S hS
    have k := split S hS
    set S' := S.filter fun t => c t ≠ 0
    have hS' : ∀ t ∈ S', t ∈ J ∧ p t = 0 ∧ c t ≠ 0 := fun t ht => by
      rw [Finset.mem_filter] at ht; exact ⟨(hS t ht.1).1, (hS t ht.1).2, ht.2⟩
    obtain ⟨T, hT, card⟩ := between_two (R := fun t => c t = 0 ∨ c t * p' t - c' t * p t = 0) S' (by
      intro x hx y hy xy
      have J' : Icc x y ⊆ J := hJ.out (hS' x hx).1 (hS' y hy).1
      by_cases w : ∃ t ∈ Ioo x y, c t = 0
      · obtain ⟨t, ht, k⟩ := w; exact ⟨t, Or.inl k, ht⟩
      · push Not at w
        have cn : ∀ t ∈ Icc x y, c t ≠ 0 := fun t ht => by
          rcases ht.1.eq_or_lt with h | h
          · rw [← h]; exact (hS' x hx).2.2
          · rcases ht.2.eq_or_lt with h' | h'
            · rw [h']; exact (hS' y hy).2.2
            · exact w t ⟨h, h'⟩
        obtain ⟨t, ht, e⟩ := exists_hasDerivAt_eq_zero (f := fun t => p t / c t) xy
          (fun t ht => (dq t (J' ht) (cn t ht)).continuousAt.continuousWithinAt)
          (by simp only [(hS' x hx).2.1, (hS' y hy).2.1, zero_div])
          fun t ht => dq t (J' (Ioo_subset_Icc_self ht)) (cn t (Ioo_subset_Icc_self ht))
        refine ⟨t, Or.inr ?_, ht⟩
        exact (div_eq_zero_iff.mp e).resolve_right (pow_ne_zero 2 (cn t (Ioo_subset_Icc_self ht))))
    have inJ : ∀ t ∈ T, t ∈ J := fun t ht => by
      obtain ⟨-, x, hx, y, hy, a, b⟩ := hT t ht
      exact hJ.out (hS' x hx).1 (hS' y hy).1 ⟨a.le, b.le⟩
    have a := h1 (T.filter fun t => c t = 0) fun t ht => by
      rw [Finset.mem_filter] at ht; exact ⟨inJ t ht.1, ht.2⟩
    have b := h2 (T.filter fun t => ¬c t = 0) fun t ht => by
      rw [Finset.mem_filter] at ht; exact ⟨inJ t ht.1, (hT t ht.1).1.resolve_left ht.2⟩
    have := Finset.card_filter_add_card_filter_not (s := T) (fun t => c t = 0)
    omega

end Surpyval.GeneralZeroCount
