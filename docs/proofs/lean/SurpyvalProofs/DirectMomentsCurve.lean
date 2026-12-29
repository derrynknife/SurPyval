import Mathlib

/-!
# The curve that a Weibull's shape is read from, given a mean and a variance

`docs/proofs/direct_moments_and_spacings.rst`, Lemmas 1 and 2. With `t = 1 / beta` the Weibull's mean is `alpha Γ(1 + t)`
and its mean square `alpha² Γ(1 + 2t)`, so `t` solves `G t = log (1 + v / m²)`. The slopes of `G` are sums over
`k = 0, 1, …` of differences of powers of `t + 1/2 + k` and `t + 1 + k`, from the product for the gamma function and
its duplication formula.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.DirectMomentsCurve

/-- The log of the mean square over the squared mean of a Weibull with the shape `1 / t`. -/
noncomputable def G (t : ℝ) : ℝ := log (Gamma (1 + 2 * t)) - 2 * log (Gamma (1 + t))

/-- The slope of the log of the gamma function (`scipy.special.digamma`). -/
noncomputable def psi (x : ℝ) : ℝ := logDeriv Gamma x

/-- A term of the sums, by its power. -/
noncomputable def a (k : ℕ) (m : ℕ) (t : ℝ) : ℝ := 1 / (t + 1 / 2 + m) ^ k - 1 / (t + 1 + m) ^ k

/-- A term of `G`. -/
noncomputable def u (m : ℕ) (t : ℝ) : ℝ :=
  (log (t + 1 + m) - log (t + 1 / 2 + m)) - (log (1 + m) - log (1 / 2 + m))

/-- Where the sums are looked at: `0` is inside. -/
noncomputable def Dom : Set ℝ := Ioi (-(1 / 4))

lemma quarter_le {t : ℝ} (ht : t ∈ Dom) (m : ℕ) : ((m : ℝ) + 1) / 4 ≤ t + 1 / 2 + m := by
  have : -(1 / 4) < t := ht
  have : (0 : ℝ) ≤ m := m.cast_nonneg
  linarith

lemma half_pos {t : ℝ} (ht : t ∈ Dom) (m : ℕ) : 0 < t + 1 / 2 + m :=
  lt_of_lt_of_le (by positivity) (quarter_le ht m)

lemma one_pos' {t : ℝ} (ht : t ∈ Dom) (m : ℕ) : 0 < t + 1 + m := by linarith [half_pos ht m]

lemma a_nonneg (k : ℕ) {t : ℝ} (ht : t ∈ Dom) (m : ℕ) : 0 ≤ a k m t := by
  have h := half_pos ht m
  unfold a
  rw [sub_nonneg]
  gcongr
  norm_num

lemma a_pos {k : ℕ} (hk : k ≠ 0) {t : ℝ} (ht : t ∈ Dom) (m : ℕ) : 0 < a k m t := by
  have h := half_pos ht m
  unfold a
  rw [sub_pos]
  gcongr
  norm_num

/-- What every term is below. -/
noncomputable def most (m : ℕ) : ℝ := 192 * (1 / ((m : ℝ) + 1) ^ 2)

lemma summable_most : Summable most := by
  have h := (summable_nat_add_iff 1).2 (Real.summable_one_div_nat_pow.2 (by norm_num : 1 < 2))
  exact (by simpa using h : Summable fun m : ℕ => 1 / ((m : ℝ) + 1) ^ 2).mul_left 192

lemma inv_pow_le {t : ℝ} (ht : t ∈ Dom) (m : ℕ) {k : ℕ} (hk : 2 ≤ k) (hk3 : k ≤ 3) :
    1 / (t + 1 / 2 + m) ^ k ≤ 64 * (1 / ((m : ℝ) + 1) ^ 2) := by
  have hq := quarter_le ht m
  have hm : (1 : ℝ) ≤ (m : ℝ) + 1 := by linarith [m.cast_nonneg (α := ℝ)]
  calc 1 / (t + 1 / 2 + m) ^ k ≤ 1 / (((m : ℝ) + 1) / 4) ^ k := by gcongr
    _ = 4 ^ k * (1 / ((m : ℝ) + 1) ^ k) := by rw [div_pow]; field_simp
    _ ≤ 4 ^ 3 * (1 / ((m : ℝ) + 1) ^ 2) := by gcongr; norm_num
    _ = _ := by norm_num

lemma a_le {t : ℝ} (ht : t ∈ Dom) (m : ℕ) {k : ℕ} (hk : 2 ≤ k) (hk3 : k ≤ 3) :
    a k m t ≤ 64 * (1 / ((m : ℝ) + 1) ^ 2) := by
  have h := one_pos' ht m
  have : 0 ≤ 1 / (t + 1 + m) ^ k := by positivity
  have := inv_pow_le ht m hk hk3
  unfold a
  linarith

lemma a_one_le {t : ℝ} (ht : t ∈ Dom) (m : ℕ) : a 1 m t ≤ 64 * (1 / ((m : ℝ) + 1) ^ 2) := by
  refine le_trans ?_ (inv_pow_le ht m le_rfl (by norm_num))
  have h1 := half_pos ht m
  have h2 := one_pos' ht m
  unfold a
  rw [pow_one, pow_one, div_sub_div _ _ h1.ne' h2.ne', div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith

lemma summable_a {t : ℝ} (ht : t ∈ Dom) {k : ℕ} (hk : 1 ≤ k) (hk3 : k ≤ 3) : Summable fun m => a k m t := by
  refine Summable.of_nonneg_of_le (fun m => a_nonneg k ht m) (fun m => ?_) summable_most
  have h0 : (0 : ℝ) ≤ 1 / ((m : ℝ) + 1) ^ 2 := by positivity
  have : a k m t ≤ 64 * (1 / ((m : ℝ) + 1) ^ 2) := by
    rcases Nat.lt_or_ge 1 k with h | h
    · exact a_le ht m h hk3
    · obtain rfl : k = 1 := le_antisymm h hk
      exact a_one_le ht m
  unfold most
  linarith

/-- The sum of the terms with the power `k`. -/
noncomputable def A (k : ℕ) (t : ℝ) : ℝ := ∑' m, a k m t

lemma A_pos {k : ℕ} (hk : 1 ≤ k) (hk3 : k ≤ 3) {t : ℝ} (ht : t ∈ Dom) : 0 < A k t :=
  (summable_a ht hk hk3).tsum_pos (fun m => a_nonneg k ht m) 0 (a_pos (by omega) ht 0)

lemma hasDerivAt_a {k : ℕ} (hk : 1 ≤ k) {t : ℝ} (ht : t ∈ Dom) (m : ℕ) :
    HasDerivAt (a k m) (-(k * a (k + 1) m t)) t := by
  have h1 := (half_pos ht m).ne'
  have h2 := (one_pos' ht m).ne'
  have key : ∀ c : ℝ, t + c + m ≠ 0 →
      HasDerivAt (fun t : ℝ => 1 / (t + c + m) ^ k) (-(k * (1 / (t + c + m) ^ (k + 1)))) t := by
    intro c hc
    have h := (((hasDerivAt_id t).add_const c).add_const (m : ℝ)).pow k |>.inv (pow_ne_zero k hc)
    simp only [id, one_div] at h ⊢
    refine h.congr_deriv ?_
    obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
    simp only [Nat.add_sub_cancel, Pi.pow_apply]
    field_simp
    ring
  refine ((key _ h1).sub (key _ h2)).congr_deriv ?_
  unfold a
  ring

lemma hasDerivAt_u {t : ℝ} (ht : t ∈ Dom) (m : ℕ) : HasDerivAt (u m) (-(a 1 m t)) t := by
  have h1 := (half_pos ht m).ne'
  have h2 := (one_pos' ht m).ne'
  have l1 := (((hasDerivAt_id t).add_const (1 / 2 : ℝ)).add_const (m : ℝ)).log h1
  have l2 := (((hasDerivAt_id t).add_const (1 : ℝ)).add_const (m : ℝ)).log h2
  refine ((l2.sub l1).sub_const _).congr_deriv ?_
  simp only [id, a, pow_one]
  ring

lemma u_zero (m : ℕ) : u m 0 = 0 := by simp [u]

lemma isOpen_dom : IsOpen Dom := isOpen_Ioi
lemma conn_dom : IsPreconnected Dom := isPreconnected_Ioi
lemma zero_dom : (0 : ℝ) ∈ Dom := by simp [Dom]
lemma dom_of_nonneg {t : ℝ} (ht : 0 ≤ t) : t ∈ Dom := lt_of_lt_of_le (by norm_num : -(1 / 4 : ℝ) < 0) ht

lemma summable_u {t : ℝ} (ht : t ∈ Dom) : Summable fun m => u m t :=
  summable_of_summable_hasDerivAt_of_isPreconnected summable_most isOpen_dom conn_dom
    (fun m _ hy => hasDerivAt_u hy m)
    (fun m y hy => by
      rw [norm_neg, Real.norm_of_nonneg (a_nonneg 1 hy m)]
      have h0 : (0 : ℝ) ≤ 1 / ((m : ℝ) + 1) ^ 2 := by positivity
      have := a_one_le hy m
      unfold most
      linarith)
    zero_dom (by simp [u_zero]) ht

lemma hasDerivAt_U {t : ℝ} (ht : t ∈ Dom) : HasDerivAt (fun t => ∑' m, u m t) (-(A 1 t)) t := by
  have h := hasDerivAt_tsum_of_isPreconnected summable_most isOpen_dom conn_dom
    (fun m _ hy => hasDerivAt_u hy m)
    (fun m y hy => by
      rw [norm_neg, Real.norm_of_nonneg (a_nonneg 1 hy m)]
      have h0 : (0 : ℝ) ≤ 1 / ((m : ℝ) + 1) ^ 2 := by positivity
      have := a_one_le hy m
      unfold most
      linarith)
    zero_dom (by simp [u_zero]) ht
  simpa [A, tsum_neg] using h

lemma hasDerivAt_A {k : ℕ} (hk : 1 ≤ k) (hk2 : k ≤ 2) {t : ℝ} (ht : t ∈ Dom) :
    HasDerivAt (A k) (-(k * A (k + 1) t)) t := by
  have h := hasDerivAt_tsum_of_isPreconnected (g := a k) summable_most isOpen_dom conn_dom
    (fun m _ hy => hasDerivAt_a hk hy m)
    (fun m y hy => by
      have h0 : (0 : ℝ) ≤ 1 / ((m : ℝ) + 1) ^ 2 := by positivity
      have h1 := a_le hy m (k := k + 1) (by omega) (by omega)
      have h2 := a_nonneg (k + 1) hy m
      have h3 : (k : ℝ) ≤ 2 := by exact_mod_cast hk2
      rw [norm_neg, Real.norm_of_nonneg (by positivity)]
      calc (k : ℝ) * a (k + 1) m y ≤ 2 * (64 * (1 / ((m : ℝ) + 1) ^ 2)) := by gcongr
        _ ≤ most m := by unfold most; linarith)
    zero_dom (summable_a zero_dom hk (by omega)) ht
  refine h.congr_deriv ?_
  rw [tsum_neg, tsum_mul_left, A]

/-- The log of the ratio of two gamma functions, as a sum. -/
lemma tsum_u {t : ℝ} (ht : t ∈ Dom) :
    ∑' m, u m t = (log (Gamma (t + 1 / 2)) - log (Gamma (t + 1))) - (log (Gamma (1 / 2)) - log (Gamma 1)) := by
  have h1 : (0 : ℝ) < t + 1 / 2 := by simpa using half_pos ht 0
  have h2 : (0 : ℝ) < t + 1 := by linarith
  have lim := ((BohrMollerup.tendsto_log_gamma h1).sub (BohrMollerup.tendsto_log_gamma h2)).sub
    ((BohrMollerup.tendsto_log_gamma (by norm_num : (0 : ℝ) < 1 / 2)).sub
      (BohrMollerup.tendsto_log_gamma one_pos))
  refine tendsto_nhds_unique ?_ lim
  have hs := (summable_u ht).hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
  refine hs.congr fun n => ?_
  simp only [Function.comp, BohrMollerup.logGammaSeq, u, Finset.sum_sub_distrib]
  ring

/-- `G` is a line and a sum. -/
lemma G_eq {t : ℝ} (ht : t ∈ Dom) : G t = 2 * t * log 2 + ∑' m, u m t := by
  have key : ∀ s ∈ Dom, log (Gamma (1 + 2 * s)) =
      log (Gamma (s + 1 / 2)) + log (Gamma (s + 1)) + 2 * s * log 2 - log (√π) := by
    intro s hs
    have h1 : (0 : ℝ) < s + 1 / 2 := by simpa using half_pos hs 0
    have h2 : (0 : ℝ) < s + 1 := by linarith
    have h3 : (0 : ℝ) < 1 + 2 * s := by linarith
    have h := Real.Gamma_mul_Gamma_add_half (s + 1 / 2)
    rw [show s + 1 / 2 + 1 / 2 = s + 1 by ring, show 2 * (s + 1 / 2) = 1 + 2 * s by ring,
      show 1 - (1 + 2 * s) = -(2 * s) by ring] at h
    have h' := congrArg log h
    rw [log_mul (Gamma_pos_of_pos h1).ne' (Gamma_pos_of_pos h2).ne',
      log_mul (mul_pos (Gamma_pos_of_pos h3) (by positivity)).ne' (by positivity),
      log_mul (Gamma_pos_of_pos h3).ne' (by positivity), log_rpow two_pos] at h'
    linarith
  have h0 := key 0 zero_dom
  rw [tsum_u ht, G, key t ht, add_comm 1 t]
  simp only [mul_zero, add_zero, zero_add, zero_mul, Gamma_one, log_one] at h0 ⊢
  linarith

/-- The first slope of `G`. -/
noncomputable def G1 (t : ℝ) : ℝ := 2 * log 2 - A 1 t

lemma hasDerivAt_G {t : ℝ} (ht : t ∈ Dom) : HasDerivAt G (G1 t) t := by
  have h := (((hasDerivAt_id t).const_mul 2).mul_const (log 2)).add (hasDerivAt_U ht)
  refine (h.congr_deriv (by simp [G1]; ring)).congr_of_eventuallyEq ?_
  filter_upwards [isOpen_dom.mem_nhds ht] with s hs
  simp [G_eq hs]

lemma hasDerivAt_G1 {t : ℝ} (ht : t ∈ Dom) : HasDerivAt G1 (A 2 t) t :=
  ((hasDerivAt_A le_rfl (by norm_num) ht).const_sub (2 * log 2)).congr_deriv (by simp)

lemma hasDerivAt_G2 {t : ℝ} (ht : t ∈ Dom) : HasDerivAt (A 2) (-(2 * A 3 t)) t := by
  simpa using hasDerivAt_A (k := 2) (by norm_num) le_rfl ht

lemma G_zero : G 0 = 0 := by simp [G]
lemma G_one : G 1 = log 2 := by
  have : Gamma (1 + 2 * 1) = 2 := by
    rw [show (1 : ℝ) + 2 * 1 = (2 : ℕ) + 1 by norm_num, Gamma_nat_eq_factorial]; norm_num
  have h2 : Gamma (1 + 1) = 1 := by rw [show (1 : ℝ) + 1 = 2 by norm_num, Gamma_two]
  rw [G, this, h2]; simp

lemma hasDerivAt_logGamma {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x => log (Gamma x)) (psi x) x := by
  have hd : DifferentiableAt ℝ Gamma x := differentiableAt_Gamma fun m => by
    have : (0 : ℝ) ≤ m := m.cast_nonneg
    linarith
  exact (hd.hasDerivAt.log (Gamma_pos_of_pos hx).ne').congr_deriv (by rw [psi, logDeriv_apply])

/-- By the definition of `G`. -/
lemma G1_eq {t : ℝ} (ht : t ∈ Dom) : G1 t = 2 * psi (1 + 2 * t) - 2 * psi (1 + t) := by
  have hq : -(1 / 4) < t := ht
  have h1 := (hasDerivAt_logGamma (by linarith : 0 < 1 + 2 * t)).comp t
    (((hasDerivAt_id t).const_mul 2).const_add 1)
  have h2 := (hasDerivAt_logGamma (by linarith : 0 < 1 + t)).comp t ((hasDerivAt_id t).const_add 1)
  refine (hasDerivAt_G ht).unique ((h1.sub (h2.const_mul 2)).congr_deriv ?_)
  simp; ring

lemma G1_zero : G1 0 = 0 := by rw [G1_eq zero_dom]; simp

/-- By the duplication formula. -/
lemma G1_eq' {t : ℝ} (ht : t ∈ Dom) : G1 t = psi (t + 1 / 2) - psi (t + 1) + 2 * log 2 := by
  have hq : -(1 / 4) < t := ht
  have h1 := (hasDerivAt_logGamma (by linarith : 0 < t + 1 / 2)).comp t ((hasDerivAt_id t).add_const _)
  have h2 := (hasDerivAt_logGamma (by linarith : 0 < t + 1)).comp t ((hasDerivAt_id t).add_const _)
  have h : HasDerivAt (fun t => ∑' m, u m t) (psi (t + 1 / 2) - psi (t + 1)) t := by
    refine (((h1.sub h2).sub_const (log (Gamma (1 / 2)) - log (Gamma 1))).congr_deriv
      (by simp)).congr_of_eventuallyEq ?_
    filter_upwards [isOpen_dom.mem_nhds ht] with s hs
    simpa using tsum_u hs
  have := (hasDerivAt_U ht).unique h
  rw [G1]; linarith

lemma G2_zero : A 2 0 = π ^ 2 / 3 := by
  have hz : HasSum (fun n : ℕ => 1 / ((n : ℝ) + 1) ^ 2) (π ^ 2 / 6) := by
    have h := (hasSum_nat_add_iff' (f := fun n : ℕ => 1 / (n : ℝ) ^ 2) 1).2 hasSum_zeta_two
    simpa using h
  -- the terms with an odd number, times 4
  have ho : HasSum (fun n : ℕ => 1 / ((n : ℝ) + 1 / 2) ^ 2) (π ^ 2 / 2) := by
    have hs : Summable fun n : ℕ => 1 / ((n : ℝ) + 1 / 2) ^ 2 := by
      refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hz.summable.mul_left 4)
      have hn : (0 : ℝ) ≤ n := n.cast_nonneg
      rw [mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    have he : HasSum (fun k : ℕ => 1 / (((2 * k + 1 : ℕ) : ℝ) + 1) ^ 2) (π ^ 2 / 24) := by
      have h := hz.mul_left (1 / 4)
      rw [show π ^ 2 / 24 = 1 / 4 * (π ^ 2 / 6) by ring]
      refine h.congr_fun fun k => ?_
      have hk : (k : ℝ) + 1 ≠ 0 := by positivity
      push_cast
      rw [show (2 * (k : ℝ) + 1 + 1) = 2 * (k + 1) by ring, mul_pow]
      field_simp
      norm_num
    have hodd : HasSum (fun k : ℕ => 1 / (((2 * k : ℕ) : ℝ) + 1) ^ 2) (1 / 4 * ∑' n : ℕ, 1 / ((n : ℝ) + 1 / 2) ^ 2) := by
      refine (hs.hasSum.mul_left (1 / 4)).congr_fun fun k => ?_
      have hk : (k : ℝ) + 1 / 2 ≠ 0 := by positivity
      push_cast
      rw [show (2 * (k : ℝ) + 1) = 2 * (k + 1 / 2) by ring, mul_pow]
      field_simp
      norm_num
    have := (HasSum.even_add_odd (f := fun n : ℕ => 1 / ((n : ℝ) + 1) ^ 2) hodd he).unique hz
    have e : ∑' n : ℕ, 1 / ((n : ℝ) + 1 / 2) ^ 2 = π ^ 2 / 2 := by linarith
    exact e ▸ hs.hasSum
  have h := (ho.sub hz).tsum_eq
  rw [A, show π ^ 2 / 3 = π ^ 2 / 2 - π ^ 2 / 6 by ring, ← h]
  exact tsum_congr fun m => by simp only [a]; ring_nf

lemma G1_pos {t : ℝ} (ht : 0 < t) : 0 < G1 t := by
  have hmono : StrictMonoOn G1 (Ici 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici 0)
      (fun x hx => (hasDerivAt_G1 (dom_of_nonneg hx)).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ici] at hx
    have hx' := dom_of_nonneg (le_of_lt hx)
    rw [(hasDerivAt_G1 hx').deriv]
    exact A_pos (by norm_num) (by norm_num) hx'
  simpa [G1_zero] using hmono self_mem_Ici ht.le ht

lemma G1_lt {t : ℝ} (ht : 0 ≤ t) : G1 t < 2 * log 2 := by
  have := A_pos le_rfl (by norm_num) (dom_of_nonneg ht)
  unfold G1; linarith

lemma G_pos {t : ℝ} (ht : 0 < t) : 0 < G t := by
  have hmono : StrictMonoOn G (Ici 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici 0)
      (fun x hx => (hasDerivAt_G (dom_of_nonneg hx)).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ici] at hx
    rw [(hasDerivAt_G (dom_of_nonneg (le_of_lt hx))).deriv]
    exact G1_pos hx
  simpa [G_zero] using hmono self_mem_Ici ht.le ht

/-! ## The second slope as an integral -/

lemma integral_mul_exp {b : ℝ} (hb : 0 < b) :
    IntegrableOn (fun s => s * exp (-(b * s))) (Ioi 0) ∧ ∫ s in Ioi (0 : ℝ), s * exp (-(b * s)) = 1 / b ^ 2 := by
  have h1 := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := 1) (by norm_num) one_pos hb
  have h2 := integral_rpow_mul_exp_neg_mul_Ioi (a := 2) two_pos hb
  constructor
  · refine h1.congr_fun (fun s _ => ?_) measurableSet_Ioi
    simp [neg_mul]
  · rw [show (2 : ℝ) - 1 = 1 by norm_num] at h2
    simp only [rpow_one, Gamma_two, mul_one] at h2
    rw [h2, show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, rpow_natCast]
    simp

lemma G2_integral {t : ℝ} (ht : t ∈ Dom) :
    A 2 t = ∫ s in Ioi (0 : ℝ), s * exp (-(t + 1 / 2) * s) / (1 + exp (-s / 2)) := by
  let f : ℕ → ℝ → ℝ := fun m s => s * exp (-((t + 1 / 2 + m) * s)) - s * exp (-((t + 1 + m) * s))
  have hf : ∀ m, IntegrableOn (f m) (Ioi 0) := fun m =>
    (integral_mul_exp (half_pos ht m)).1.sub (integral_mul_exp (one_pos' ht m)).1
  have hi : ∀ m, ∫ s in Ioi (0 : ℝ), f m s = a 2 m t := fun m => by
    simp only [f]
    rw [integral_sub (integral_mul_exp (half_pos ht m)).1 (integral_mul_exp (one_pos' ht m)).1,
      (integral_mul_exp (half_pos ht m)).2, (integral_mul_exp (one_pos' ht m)).2, a]
  have h0 : ∀ m, ∀ s ∈ Ioi (0 : ℝ), 0 ≤ f m s := fun m s hs => by
    have hs' : 0 < s := hs
    simp only [f, sub_nonneg]
    gcongr
    norm_num
  have hn : ∀ m, ∫ s in Ioi (0 : ℝ), ‖f m s‖ = a 2 m t := fun m => by
    rw [← hi m]
    exact setIntegral_congr_fun measurableSet_Ioi fun s hs => norm_of_nonneg (h0 m s hs)
  have h := hasSum_integral_of_summable_integral_norm hf
    (by simpa only [hn] using summable_a ht (k := 2) (by norm_num) (by norm_num))
  simp only [hi] at h
  rw [A, h.tsum_eq]
  refine setIntegral_congr_fun measurableSet_Ioi fun s hs => ?_
  have hs' : 0 < s := hs
  have hq : exp (-s / 2) < 1 := by rw [exp_lt_one_iff]; linarith
  have hq0 : 0 < exp (-s / 2) := exp_pos _
  have hq2 : exp (-s) = exp (-s / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
  have hr : exp (-s) < 1 := by rw [exp_lt_one_iff]; linarith
  have g := (hasSum_geometric_of_lt_one (exp_pos (-s)).le hr).mul_left
    (s * exp (-(t + 1 / 2) * s) * (1 - exp (-s / 2)))
  have e : (fun m : ℕ => f m s) = fun m : ℕ => s * exp (-(t + 1 / 2) * s) * (1 - exp (-s / 2)) * exp (-s) ^ m := by
    funext m
    simp only [f]
    rw [show -((t + 1 / 2 + (m : ℝ)) * s) = -(t + 1 / 2) * s + m * (-s) by ring,
      show -((t + 1 + (m : ℝ)) * s) = -(t + 1 / 2) * s + (-s / 2) + m * (-s) by ring,
      exp_add, exp_add, exp_add, exp_natCast_mul]
    ring
  simp only [e]
  rw [g.tsum_eq, hq2]
  have h1 : 1 - exp (-s / 2) ≠ 0 := by linarith
  have h2 : 1 + exp (-s / 2) ≠ 0 := by positivity
  rw [show 1 - exp (-s / 2) ^ 2 = (1 - exp (-s / 2)) * (1 + exp (-s / 2)) by ring, mul_inv]
  generalize exp (-s / 2) = q at h1 h2 ⊢
  rw [mul_assoc, ← mul_assoc (1 - q), mul_inv_cancel₀ h1, one_mul, div_eq_mul_inv (_ * _)]

/-- **Lemma 1** of direct_moments_and_spacings.rst. `G` has these three slopes: the first is a difference of two digamma functions
and a constant, the second an integral of what is above 0, and the third is below 0; the second is above 0; the first
lies between 0 and `2 log 2`; and these are the values at 0 and at 1. -/
theorem weibull_moment_curve :
    (∀ t, 0 < t →
      HasDerivAt G (psi (t + 1 / 2) - psi (t + 1) + 2 * log 2) t ∧
      HasDerivAt (deriv G) (∫ s in Ioi (0 : ℝ), s * exp (-(t + 1 / 2) * s) / (1 + exp (-s / 2))) t ∧
      0 < deriv (deriv G) t ∧ deriv (deriv (deriv G)) t < 0 ∧
      0 < deriv G t ∧ deriv G t < 2 * log 2) ∧
    G 0 = 0 ∧ deriv G 0 = 0 ∧ deriv (deriv G) 0 = π ^ 2 / 3 ∧ G 1 = log 2 := by
  have e1 : ∀ t ∈ Dom, deriv G t = G1 t := fun t ht => (hasDerivAt_G ht).deriv
  have h2 : ∀ t ∈ Dom, HasDerivAt (deriv G) (A 2 t) t := fun t ht =>
    (hasDerivAt_G1 ht).congr_of_eventuallyEq (by filter_upwards [isOpen_dom.mem_nhds ht] using e1)
  have e2 : ∀ t ∈ Dom, deriv (deriv G) t = A 2 t := fun t ht => (h2 t ht).deriv
  have h3 : ∀ t ∈ Dom, HasDerivAt (deriv (deriv G)) (-(2 * A 3 t)) t := fun t ht =>
    (hasDerivAt_G2 ht).congr_of_eventuallyEq (by filter_upwards [isOpen_dom.mem_nhds ht] using e2)
  refine ⟨fun t ht => ?_, G_zero, (e1 0 zero_dom).trans G1_zero, (e2 0 zero_dom).trans G2_zero, G_one⟩
  have hd := dom_of_nonneg ht.le
  refine ⟨G1_eq' hd ▸ hasDerivAt_G hd, G2_integral hd ▸ h2 t hd, ?_, ?_, ?_, ?_⟩
  · rw [e2 t hd]; exact A_pos (by norm_num) (by norm_num) hd
  · rw [(h3 t hd).deriv]; linarith [A_pos (k := 3) (by norm_num) (by norm_num) hd]
  · rw [e1 t hd]; exact G1_pos ht
  · rw [e1 t hd]; exact G1_lt ht.le

/-! ## The root of the curve -/

/-- `sqrt G`. -/
noncomputable def H (t : ℝ) : ℝ := √(G t)

lemma bend_pos {t : ℝ} (ht : 0 < t) : 0 < G1 t ^ 2 - 2 * G t * A 2 t := by
  have hd : ∀ t ∈ Dom, HasDerivAt (fun t => G1 t ^ 2 - 2 * G t * A 2 t) (4 * G t * A 3 t) t := fun t ht =>
    (((hasDerivAt_G1 ht).pow 2).sub (((hasDerivAt_G ht).const_mul 2).mul (hasDerivAt_G2 ht))).congr_deriv
      (by simp; ring)
  have hmono : StrictMonoOn (fun t => G1 t ^ 2 - 2 * G t * A 2 t) (Ici 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici 0)
      (fun x hx => (hd x (dom_of_nonneg hx)).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ici] at hx
    have hx' := dom_of_nonneg (le_of_lt hx)
    rw [(hd x hx').deriv]
    have := G_pos hx
    have := A_pos (k := 3) (by norm_num) (by norm_num) hx'
    positivity
  simpa [G1_zero, G_zero] using hmono self_mem_Ici ht.le ht

lemma hasDerivAt_H {t : ℝ} (ht : 0 < t) : HasDerivAt H (G1 t / (2 * H t)) t :=
  (hasDerivAt_G (dom_of_nonneg ht.le)).sqrt (G_pos ht).ne'

lemma H_pos {t : ℝ} (ht : 0 < t) : 0 < H t := sqrt_pos.2 (G_pos ht)
lemma H_zero : H 0 = 0 := by simp [H, G_zero]
lemma G_nonneg {t : ℝ} (ht : 0 ≤ t) : 0 ≤ G t := by
  rcases ht.eq_or_lt with rfl | h
  · exact G_zero.ge
  · exact (G_pos h).le
lemma H_sq {t : ℝ} (ht : 0 ≤ t) : H t ^ 2 = G t := sq_sqrt (G_nonneg ht)

lemma continuousOn_G : ContinuousOn G (Ici 0) := fun _ hx =>
  (hasDerivAt_G (dom_of_nonneg hx)).continuousAt.continuousWithinAt

lemma H_concave : StrictConcaveOn ℝ (Ici 0) H := by
  refine strictConcaveOn_of_deriv2_neg (convex_Ici 0) continuousOn_G.sqrt fun t ht => ?_
  rw [interior_Ici] at ht
  have ht' : 0 < t := ht
  have hh := H_pos ht'
  have h2 : HasDerivAt (deriv H) ((A 2 t * (2 * H t) - G1 t * (2 * (G1 t / (2 * H t)))) / (2 * H t) ^ 2) t := by
    refine ((hasDerivAt_G1 (dom_of_nonneg ht'.le)).div ((hasDerivAt_H ht').const_mul 2) (by positivity)).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds ht'] with s hs using (hasDerivAt_H hs).deriv
  rw [Function.iterate_succ, Function.iterate_one, Function.comp_apply, h2.deriv]
  have hb := bend_pos ht'
  rw [← H_sq ht'.le] at hb
  refine div_neg_of_neg_of_pos ?_ (by positivity)
  have : A 2 t * (2 * H t) - G1 t * (2 * (G1 t / (2 * H t))) = -(G1 t ^ 2 - 2 * H t ^ 2 * A 2 t) / H t := by
    field_simp; ring
  rw [this]
  exact div_neg_of_neg_of_pos (by linarith) hh

/-- `G` lies between two parabolas. -/
lemma G_between {t : ℝ} (ht : 0 ≤ t) : A 2 t * t ^ 2 / 2 ≤ G t ∧ G t ≤ π ^ 2 / 6 * t ^ 2 := by
  have anti : ∀ x y, 0 ≤ x → x ≤ y → A 2 y ≤ A 2 x := by
    have : AntitoneOn (A 2) (Ici 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
        (fun x hx => (hasDerivAt_G2 (dom_of_nonneg hx)).continuousAt.continuousWithinAt)
        (fun x hx => (hasDerivAt_G2 (dom_of_nonneg (interior_subset hx))).differentiableAt.differentiableWithinAt)
        fun x hx => ?_
      have hx' := dom_of_nonneg (interior_subset hx)
      rw [(hasDerivAt_G2 hx').deriv]
      linarith [A_pos (k := 3) (by norm_num) (by norm_num) hx']
    exact fun x y hx hxy => this hx (hx.trans hxy) hxy
  -- twice the mean value theorem, by monotone differences
  have step : ∀ (f f' : ℝ → ℝ), f 0 = 0 → (∀ x, 0 ≤ x → HasDerivAt f (f' x) x) →
      (∀ x, 0 ≤ x → x ≤ t → 0 ≤ f' x) → ∀ x, 0 ≤ x → x ≤ t → 0 ≤ f x := by
    intro f f' h0 hf hp x hx hxt
    have : MonotoneOn f (Icc 0 t) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc 0 t) (fun y hy => (hf y hy.1).continuousAt.continuousWithinAt)
        (fun y hy => (hf y (interior_subset hy).1).differentiableAt.differentiableWithinAt) fun y hy => ?_
      have hy' := interior_subset hy
      rw [(hf y hy'.1).deriv]
      exact hp y hy'.1 hy'.2
    simpa [h0] using this ⟨le_rfl, hx.trans hxt⟩ ⟨hx, hxt⟩ hx
  constructor
  · have h1 := step (fun x => G1 x - A 2 t * x) (fun x => A 2 x - A 2 t) (by simp [G1_zero])
      (fun x hx => ((hasDerivAt_G1 (dom_of_nonneg hx)).sub ((hasDerivAt_id x).const_mul _)).congr_deriv (by simp))
      (fun x hx hxt => sub_nonneg.2 (anti x t hx hxt))
    have h2 := step (fun x => G x - A 2 t * x ^ 2 / 2) (fun x => G1 x - A 2 t * x) (by simp [G_zero])
      (fun x hx => ((hasDerivAt_G (dom_of_nonneg hx)).sub
        ((((hasDerivAt_id x).pow 2).const_mul (A 2 t)).div_const 2)).congr_deriv (by simp; ring)) h1 t ht le_rfl
    linarith
  · have h1 := step (fun x => A 2 0 * x - G1 x) (fun x => A 2 0 - A 2 x) (by simp [G1_zero])
      (fun x hx => (((hasDerivAt_id x).const_mul _).sub (hasDerivAt_G1 (dom_of_nonneg hx))).congr_deriv (by simp))
      (fun x hx _ => sub_nonneg.2 (anti 0 x le_rfl hx))
    have h2 := step (fun x => A 2 0 * x ^ 2 / 2 - G x) (fun x => A 2 0 * x - G1 x) (by simp [G_zero])
      (fun x hx => (((((hasDerivAt_id x).pow 2).const_mul (A 2 0)).div_const 2).sub
        (hasDerivAt_G (dom_of_nonneg hx))).congr_deriv (by simp; ring)) h1 t ht le_rfl
    simp only [G2_zero] at h2
    linarith

lemma H_slope_zero : HasDerivWithinAt H (π / √6) (Ici 0) 0 := by
  rw [hasDerivWithinAt_iff_tendsto_slope, show Ici (0 : ℝ) \ {0} = Ioi 0 by ext; simp [lt_iff_le_and_ne, eq_comm]]
  have lim : Tendsto (fun t => √(A 2 t / 2)) (𝓝[>] 0) (𝓝 (π / √6)) := by
    have h := ((hasDerivAt_G2 zero_dom).continuousAt.div_const 2).sqrt.tendsto
    rw [G2_zero] at h
    have e : √(π ^ 2 / 3 / 2) = π / √6 := by
      rw [show π ^ 2 / 3 / 2 = π ^ 2 / 6 by ring, sqrt_div (by positivity), sqrt_sq pi_pos.le]
    exact (e ▸ h).mono_left nhdsWithin_le_nhds
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' lim tendsto_const_nhds ?_ ?_ <;>
    filter_upwards [self_mem_nhdsWithin] with t ht
  all_goals
    have ht' : 0 < t := ht
    have hb := G_between ht'.le
    rw [slope_def_field, H_zero, sub_zero, sub_zero]
  · rw [le_div_iff₀ ht', H]
    refine le_sqrt_of_sq_le ?_
    have := A_pos (k := 2) (by norm_num) (by norm_num) (dom_of_nonneg ht'.le)
    rw [mul_pow, sq_sqrt (by positivity)]
    linarith
  · rw [div_le_iff₀ ht', H]
    refine sqrt_le_iff.2 ⟨by positivity, ?_⟩
    rw [mul_pow, div_pow, sq_sqrt (by norm_num)]
    exact hb.2

/-- **Lemma 2** of direct_moments_and_spacings.rst. `sqrt G` is strictly concave from 0 on, is 0 at 0, and starts from there with the slope
`π / √6`. -/
theorem weibull_moment_root_concave :
    StrictConcaveOn ℝ (Ici 0) (fun t => √(G t)) ∧ √(G 0) = 0 ∧
      HasDerivWithinAt (fun t => √(G t)) (π / √6) (Ici 0) 0 :=
  ⟨H_concave, H_zero, H_slope_zero⟩

end Surpyval.DirectMomentsCurve

#print axioms Surpyval.DirectMomentsCurve.weibull_moment_curve
#print axioms Surpyval.DirectMomentsCurve.weibull_moment_root_concave
