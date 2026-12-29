import SurpyvalProofs.MixtureHighestPeakTurn

/-!
# A limit for the shapes: failures only

Theorems 1 and 2 of `docs/proofs/mixture_highest_peak.rst`.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakShapes

open MixtureHighestPeakTurn

/-! ## Numbers -/

/-- A sum of the first terms of the series is below `e^x`. -/
lemma exp_ge {x : ℝ} (hx : 0 ≤ x) : 1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 + x ^ 6 / 720 + x ^ 7 / 5040 + x ^ 8 / 40320 + x ^ 9 / 362880 + x ^ 10 / 3628800 ≤ exp x := by
  have := Real.sum_le_exp_of_nonneg hx 11
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at this
  push_cast at this; norm_num at this; linarith

lemma exp_neg_le {x c : ℝ} (hc : 0 < c) (h : 1 / c ≤ exp x) : exp (-x) ≤ c := by
  rw [exp_neg, inv_le_comm₀ (exp_pos x) hc, ← one_div]; exact h

lemma e235 : (10.4 : ℝ) < exp 2.35 := by have := exp_ge (show (0 : ℝ) ≤ 2.35 by norm_num); norm_num at this ⊢; linarith
lemma e28934 : exp (-2.8934) ≤ 0.0565 := exp_neg_le (by norm_num) (by have := exp_ge (show (0 : ℝ) ≤ 2.8934 by norm_num); norm_num at this ⊢; linarith)
lemma e37 : exp (-3.7) ≤ 0.02473 := by
  refine exp_neg_le (by norm_num) ?_
  have h := exp_ge (show (0 : ℝ) ≤ 1.85 by norm_num)
  have e : exp 3.7 = exp 1.85 ^ 2 := by rw [← exp_natCast_mul]; norm_num
  rw [e]
  have h2 : (6.3597 : ℝ) ≤ exp 1.85 := by norm_num at h ⊢; linarith
  refine le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num) h2 2)

/-- `g z = 1 + z - z e^z` is below 0 outside of `[-1.35, 0.8066]`. -/
noncomputable def gg (z : ℝ) : ℝ := 1 + z - z * exp z

lemma gg_slope (z : ℝ) : HasDerivAt gg (1 - (1 + z) * exp z) z :=
  (((hasDerivAt_id' z).const_add 1).sub ((hasDerivAt_id' z).mul (hasDerivAt_exp z))).congr_deriv (by ring)

lemma gg_out {z : ℝ} (h : 0 ≤ gg z) : -1.35 ≤ z ∧ z ≤ 0.8066 := by
  constructor
  · by_contra hc
    push Not at hc
    have m : StrictMonoOn gg (Iic 0) := by
      refine strictMonoOn_of_hasDerivWithinAt_pos (convex_Iic 0) (fun z _ => (gg_slope z).continuousAt.continuousWithinAt) (fun z _ => (gg_slope z).hasDerivWithinAt) fun z hz => ?_
      rw [interior_Iic] at hz
      have hz : z < 0 := hz
      have h1 : exp z < 1 := exp_lt_one_iff.mpr hz
      have := exp_pos z
      nlinarith
    have h1 := m (show z ∈ Iic 0 by simp only [mem_Iic]; linarith) (show (-1.35 : ℝ) ∈ Iic 0 by simp only [mem_Iic]; norm_num) hc
    have h2 : gg (-1.35) < 0 := by
      have h3 : exp (-1.35) < 0.35 / 1.35 := by
        rw [exp_neg, inv_lt_comm₀ (exp_pos _) (by norm_num)]
        have := exp_ge (show (0 : ℝ) ≤ 1.35 by norm_num); norm_num at this ⊢; linarith
      unfold gg; norm_num at h3 ⊢; linarith
    linarith
  · by_contra hc
    push Not at hc
    have m : StrictAntiOn gg (Ici 0) := by
      refine strictAntiOn_of_hasDerivWithinAt_neg (convex_Ici 0) (fun z _ => (gg_slope z).continuousAt.continuousWithinAt) (fun z _ => (gg_slope z).hasDerivWithinAt) fun z hz => ?_
      rw [interior_Ici] at hz
      have hz : 0 < z := hz
      have h1 : 1 < exp z := one_lt_exp_iff.mpr hz
      nlinarith
    have h1 := m (show (0.8066 : ℝ) ∈ Ici 0 by simp only [mem_Ici]; norm_num) (show z ∈ Ici 0 by simp only [mem_Ici]; linarith) hc
    have h2 : gg 0.8066 < 0 := by
      have := exp_ge (show (0 : ℝ) ≤ 0.8066 by norm_num)
      unfold gg; norm_num at this ⊢; linarith
    linarith

variable {ι : Type*} [Fintype ι] {y n o : ι → ℝ} {w a b : ℝ}

/-- The data of failures only: a count above 0 at each age, and what the other parts give each is not below 0. -/
structure Failures (n o : ι → ℝ) : Prop where
  pos : ∀ i, 0 < n i
  other : ∀ i, 0 ≤ o i

/-- The likelihood of failures alone. -/
noncomputable def failLik (y n o : ι → ℝ) (w : ℝ) (p : ℝ × ℝ) : ℝ := ∑ i, n i * log (w * dens p.1 p.2 (y i) + o i)

/-- What holds at a peak, for failures only: `r` the shares, `x = e^z`, `t = b (y - yp)`. -/
lemma fail_slopes (hD : Failures n o) (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (failLik y n o w) (a, b)) :
    let r := shareF y o w a b
    let x := fun i => exp (zz a b (y i))
    (∀ i, 0 < r i ∧ r i ≤ 1) ∧ ∑ i, n i * (r i * (1 - x i)) = 0 ∧ ∀ yp, (∑ i, n i * (r i * (1 + b * (y i - yp) * (1 - x i))) = 0) ∧
      ∑ i, n i * (r i * ((1 - r i) * (1 + b * (y i - yp) * (1 - x i)) ^ 2 + (b * (y i - yp) * (1 - x i) - (b * (y i - yp)) ^ 2 * x i))) ≤ 0 := by
  intro r x
  have hR : Rows n (fun _ => 0) o (fun _ => 0) := ⟨fun i => (hD.pos i).le, fun _ => le_rfl, hD.other, fun _ => le_rfl⟩
  have hm' : IsLocalMax (partLik y n (fun _ => 0) o (fun _ => 0) w) (a, b) := by
    have : partLik y n (fun _ => 0) o (fun _ => 0) w = failLik y n o w := by funext p; simp [partLik, failLik]
    rw [this]; exact hm
  obtain ⟨h1, h2⟩ := peak_slopes hR hw hb hm'
  simp only [zero_mul, Finset.sum_const_zero] at h1
  refine ⟨fun i => share_mem (mul_pos hw (dens_pos hb a (y i))) (hD.other i), h1, fun yp => ?_⟩
  obtain ⟨h3, h4⟩ := h2 yp
  simp only [turn1, turn2, zero_mul, Finset.sum_const_zero, add_zero] at h3 h4
  exact ⟨h3, h4⟩

/-- **Theorem 1 (a)** of mixture_highest_peak.rst. All units have failed, and `(a, b)` is a part of a peak; the others can be any laws. Then there is an age with `-1.35 ≤ z ≤ 0.8066`. -/
theorem age_near (hD : Failures n o) (hw : 0 < w) (hb : 0 < b) (hne : Nonempty ι) (hm : IsLocalMax (failLik y n o w) (a, b)) :
    ∃ p, -1.35 ≤ zz a b (y p) ∧ zz a b (y p) ≤ 0.8066 := by
  obtain ⟨hr, h1, h2⟩ := fail_slopes hD hw hb hm
  -- the slope along `log b` with `a` held
  have h3 := (h2 a).1
  have e (i : ι) : 1 + b * (y i - a) * (1 - exp (zz a b (y i))) = gg (zz a b (y i)) := by unfold gg zz; ring
  simp only [e] at h3
  by_contra hcon
  push Not at hcon
  have neg (i : ι) : gg (zz a b (y i)) < 0 := by
    by_contra h
    obtain ⟨g1, g2⟩ := gg_out (not_lt.mp h)
    exact absurd g2 (not_le.mpr (hcon i g1))
  obtain ⟨i⟩ := hne
  have : ∑ i, n i * (shareF y o w a b i * gg (zz a b (y i))) < 0 :=
    Finset.sum_neg (fun i _ => mul_neg_of_pos_of_neg (hD.pos i) (mul_neg_of_pos_of_neg (hr i).1 (neg i))) ⟨i, Finset.mem_univ i⟩
  linarith

/-- An age before `yp`: `τ = -t ≥ 3.7`, `x = x_p e^(-τ)`, `x_p ≤ 1.379`. -/
lemma before_bends {τ xp x u ν r : ℝ} (hτ : ν + 2.7 ≤ τ) (hν : 1 ≤ ν) (hx0 : 0 < xp) (hxp : xp ≤ 1.379) (hx : x = xp * exp (-τ)) (hu : u = τ * (1 - x) - 1) (hr : r * u ≤ ν) :
    0 < (1 - r) * u ^ 2 - (1 + u) - τ ^ 2 * x := by
  have τ1 : 3.7 ≤ τ := by linarith
  -- `τ e^(-τ)` and `τ² e^(-τ)` fall
  have f1 : τ * exp (-τ) ≤ 3.7 * exp (-3.7) := by
    have h := add_one_le_exp (τ - 3.7)
    have e : exp (-3.7) = exp (-τ) * exp (τ - 3.7) := by rw [← exp_add]; congr 1; ring
    rw [e]
    have := mul_le_mul_of_nonneg_left h (exp_pos (-τ)).le
    nlinarith [exp_pos (-τ)]
  have f2 : τ ^ 2 * exp (-τ) ≤ 3.7 ^ 2 * exp (-3.7) := by
    have h := add_one_le_exp ((τ - 3.7) / 2)
    have e : exp (-3.7) = exp (-τ) * exp ((τ - 3.7) / 2) ^ 2 := by rw [← exp_natCast_mul, ← exp_add]; congr 1; push_cast; ring
    have h0 : 0 < 1 + (τ - 3.7) / 2 := by linarith
    have h2 := pow_le_pow_left₀ h0.le (show 1 + (τ - 3.7) / 2 ≤ exp ((τ - 3.7) / 2) by linarith) 2
    rw [e]
    have h3 := mul_le_mul_of_nonneg_left h2 (exp_pos (-τ)).le
    have h4 : τ ^ 2 ≤ 3.7 ^ 2 * (1 + (τ - 3.7) / 2) ^ 2 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left h4 (exp_pos (-τ)).le]
  have e3 := e37
  have x0 : 0 < x := by rw [hx]; exact mul_pos hx0 (exp_pos _)
  have τ0 : 0 < τ := by linarith
  have g1 : τ * x ≤ 0.1262 := by
    have : τ * x = xp * (τ * exp (-τ)) := by rw [hx]; ring
    rw [this]
    have h1 : 0 ≤ τ * exp (-τ) := by positivity
    have := mul_le_mul hxp (f1.trans (mul_le_mul_of_nonneg_left e3 (by norm_num))) h1 (by norm_num)
    norm_num at this ⊢; linarith
  have g2 : τ ^ 2 * x ≤ 0.467 := by
    have : τ ^ 2 * x = xp * (τ ^ 2 * exp (-τ)) := by rw [hx]; ring
    rw [this]
    have h1 : 0 ≤ τ ^ 2 * exp (-τ) := by positivity
    have := mul_le_mul hxp (f2.trans (mul_le_mul_of_nonneg_left e3 (by norm_num))) h1 (by norm_num)
    norm_num at this ⊢; linarith
  have u1 : ν + 1.5738 ≤ u := by rw [hu]; nlinarith
  have u0 : 0 < u := by linarith
  have e : (1 - r) * u ^ 2 - (1 + u) - τ ^ 2 * x = u * (u - r * u - 1) - 1 - τ ^ 2 * x := by ring
  rw [e]
  have h5 : 0.5738 ≤ u - r * u - 1 := by linarith
  have h6 := mul_le_mul (show 2.5738 ≤ u by linarith) h5 (by norm_num) u0.le
  norm_num at h6 ⊢; linarith

/-- An age after `yp`: `t ≥ 3.7`, `x > 10.4`. -/
lemma after_bends {t x u ν r : ℝ} (ht : ν + 2.7 ≤ t) (hν : 1 ≤ ν) (hx : 10.4 < x) (hu : u = t * (x - 1) - 1) (hr : r * u ≤ ν) :
    0 < (1 - r) * u ^ 2 - (1 + u) - t ^ 2 * x := by
  have t1 : 3.7 ≤ t := by linarith
  have u1 : 9.1 * t < u := by rw [hu]; nlinarith
  have u0 : 0 < u := by linarith
  have e : t ^ 2 * x = t * (u + 1 + t) := by rw [hu]; ring
  have e2 : (1 - r) * u ^ 2 - (1 + u) - t ^ 2 * x = u * (u - r * u - 1 - t) - (1 + t + t ^ 2) := by rw [e]; ring
  rw [e2]
  have h1 : 7.1 * t + 1.7 ≤ u - r * u - 1 - t := by linarith
  have h2 := mul_le_mul u1.le h1 (by linarith) u0.le
  nlinarith

/-- **Theorem 1 (b)** of mixture_highest_peak.rst. `p` is an age as in (a), `δ` at most the distance to every other age, and `ν ≥ 1` with `n_p ≤ ν n_j` for every other. Then
`b δ < ν + 2.7`. The other parts can be any laws, and there is no word of how many units there are. -/
theorem shape_limit (hD : Failures n o) (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (failLik y n o w) (a, b)) {p : ι} (hp1 : -1.35 ≤ zz a b (y p)) (hp2 : zz a b (y p) ≤ 0.8066)
    (hother : ∃ j, j ≠ p) {δ ν : ℝ} (hδ : ∀ j, j ≠ p → δ ≤ |y j - y p|) (hν : 1 ≤ ν) (hn : ∀ j, j ≠ p → n p ≤ ν * n j) : b * δ < ν + 2.7 := by
  classical
  by_contra hcon
  push Not at hcon
  obtain ⟨hr, s1, s2⟩ := fail_slopes hD hw hb hm
  obtain ⟨s2, s3⟩ := s2 (y p)
  set r := shareF y o w a b with hrdef
  set x := fun i => exp (zz a b (y i)) with hx
  set t := fun i => b * (y i - y p) with ht
  set u := fun i => t i * (x i - 1) - 1 with hu
  have xt (i : ι) : x i = x p * exp (t i) := by simp only [hx, ht, zz]; rw [← exp_add]; congr 1; ring
  have x0 (i : ι) : 0 < x i := exp_pos _
  have tp : t p = 0 := by simp [ht]
  have far (j : ι) (hj : j ≠ p) : ν + 2.7 ≤ |t j| := by
    refine hcon.trans ?_
    simp only [ht]; rw [abs_mul, abs_of_pos hb]; exact mul_le_mul_of_nonneg_left (hδ j hj) hb.le
  -- the two kinds of other ages
  have after (j : ι) (hj : j ≠ p) (h : 0 < t j) : ν + 2.7 ≤ t j ∧ 10.4 < x j ∧ 9.1 * t j < u j := by
    have h1 := far j hj
    rw [abs_of_pos h] at h1
    have h2 : 10.4 < x j := by
      refine e235.trans_le ?_
      rw [xt]; simp only [hx]; rw [← exp_add]; exact exp_le_exp.mpr (by linarith)
    exact ⟨h1, h2, by simp only [hu]; nlinarith⟩
  have before (j : ι) (hj : j ≠ p) (h : t j < 0) : ν + 2.7 ≤ -t j ∧ x j ≤ 0.0565 ∧ 2.49 < u j := by
    have h1 := far j hj
    rw [abs_of_neg h] at h1
    have h2 : x j ≤ 0.0565 := by
      refine le_trans ?_ e28934
      rw [xt]; simp only [hx]; rw [← exp_add]; exact exp_le_exp.mpr (by linarith)
    refine ⟨h1, h2, ?_⟩
    simp only [hu]; nlinarith
  have side (j : ι) (hj : j ≠ p) : t j < 0 ∨ 0 < t j := by
    rcases lt_trichotomy (t j) 0 with h | h | h
    · exact Or.inl h
    · have := far j hj; rw [h, abs_zero] at this; linarith
    · exact Or.inr h
  have u0 (j : ι) (hj : j ≠ p) : 0 < u j := by
    rcases side j hj with h | h
    · linarith [(before j hj h).2.2]
    · linarith [(after j hj h).2.2, (after j hj h).1]
  -- the balance
  have bal : n p * r p = ∑ j ∈ Finset.univ.erase p, n j * (r j * u j) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)] at s2
    have e0 : n p * (r p * (1 + b * (y p - y p) * (1 - x p))) = n p * r p := by simp
    rw [e0] at s2
    have e1 : ∑ j ∈ Finset.univ.erase p, n j * (r j * (1 + b * (y j - y p) * (1 - x j))) = -∑ j ∈ Finset.univ.erase p, n j * (r j * u j) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun j _ => by simp only [hu, ht]; ring
    rw [e1] at s2; linarith
  have term (j : ι) (hj : j ∈ Finset.univ.erase p) : 0 < n j * (r j * u j) := mul_pos (hD.pos j) (mul_pos (hr j).1 (u0 j (Finset.ne_of_mem_erase hj)))
  have small (j : ι) (hj : j ≠ p) : r j * u j ≤ ν := by
    have h1 : n j * (r j * u j) ≤ n p * r p := by
      rw [bal]; exact Finset.single_le_sum (fun i hi => (term i hi).le) (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩)
    have h2 : n j * (r j * u j) ≤ n j * ν := by
      refine h1.trans ?_
      have := mul_le_mul (hn j hj) (hr p).2 (hr p).1.le (mul_nonneg (by linarith) (hD.pos j).le)
      linarith
    exact le_of_mul_le_mul_left h2 (hD.pos j)
  -- `x_p` is not much above 1
  have xp_small : x p ≤ 1.379 := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)] at s1
    have h1 : ∑ j ∈ Finset.univ.erase p, n j * (r j * (1 - x j)) ≤ 0.379 * ∑ j ∈ Finset.univ.erase p, n j * (r j * u j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j hj => ?_
      have hj' := Finset.ne_of_mem_erase hj
      have p0 := mul_pos (hD.pos j) (hr j).1
      have h2 : 1 - x j ≤ 0.379 * u j := by
        rcases side j hj' with h | h
        · obtain ⟨h3, h4, h5⟩ := before j hj' h
          have e : u j = -t j * (1 - x j) - 1 := by simp only [hu]; ring
          have h6 : 0 ≤ 1 - x j := by linarith
          have h7 := mul_le_mul_of_nonneg_right (show 3.7 ≤ -t j by linarith) h6
          nlinarith
        · obtain ⟨h3, h4, h5⟩ := after j hj' h
          have := u0 j hj'
          linarith
      have := mul_le_mul_of_nonneg_left h2 p0.le
      linarith
    rw [← bal] at h1
    have h3 : n p * (r p * (x p - 1)) ≤ 0.379 * (n p * r p) := by linarith
    have p0 := mul_pos (hD.pos p) (hr p).1
    have h4 : n p * r p * (x p - 1) ≤ n p * r p * 0.379 := by linarith
    linarith [le_of_mul_le_mul_left h4 p0]
  -- the second slope is above 0
  obtain ⟨j0, hj0⟩ := hother
  refine absurd s3 (not_le.mpr ?_)
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p)]
  have first : n p * (r p * ((1 - r p) * (1 + b * (y p - y p) * (1 - x p)) ^ 2 + (b * (y p - y p) * (1 - x p) - (b * (y p - y p)) ^ 2 * x p))) = n p * (r p * (1 - r p)) := by simp
  rw [first]
  refine add_pos_of_nonneg_of_pos (mul_nonneg (hD.pos p).le (mul_nonneg (hr p).1.le (by linarith [(hr p).2]))) ?_
  refine Finset.sum_pos (fun j hj => ?_) ⟨j0, Finset.mem_erase.mpr ⟨hj0, Finset.mem_univ j0⟩⟩
  have hj' := Finset.ne_of_mem_erase hj
  refine mul_pos (hD.pos j) (mul_pos (hr j).1 ?_)
  have e : (1 - r j) * (1 + b * (y j - y p) * (1 - x j)) ^ 2 + (b * (y j - y p) * (1 - x j) - (b * (y j - y p)) ^ 2 * x j) =
      (1 - r j) * u j ^ 2 - (1 + u j) - t j ^ 2 * x j := by simp only [hu, ht]; ring
  rw [e]
  rcases side j hj' with h | h
  · obtain ⟨h3, h4, h5⟩ := before j hj' h
    have := before_bends (τ := -t j) (x := x j) (u := u j) h3 hν (x0 p) xp_small (by rw [xt, neg_neg]) (by simp only [hu]; ring) (small j hj')
    rwa [neg_sq] at this
  · obtain ⟨h3, h4, h5⟩ := after j hj' h
    exact after_bends h3 hν h4 rfl (small j hj')

/-- "With no two failures at the same age every part has `b d < 3.7`, where `d` is the smallest gap", and with ties `ν + 2.7`: in terms of the smallest gap and the largest ratio of two counts. -/
theorem shape_limit_all (hD : Failures n o) (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (failLik y n o w) (a, b)) {d ν : ℝ} (htwo : ∃ i j : ι, i ≠ j)
    (hd : ∀ i j, i ≠ j → d ≤ |y j - y i|) (hν : 1 ≤ ν) (hn : ∀ i j, n i ≤ ν * n j) : b * d < ν + 2.7 := by
  obtain ⟨i, j, hij⟩ := htwo
  obtain ⟨p, h1, h2⟩ := age_near hD hw hb ⟨i⟩ hm
  refine shape_limit hD hw hb hm h1 h2 ?_ (fun j hj => hd p j hj.symm) hν fun j _ => hn p j
  rcases eq_or_ne i p with h | h
  · exact ⟨j, fun hc => hij (h.trans hc.symm)⟩
  · exact ⟨i, h⟩

/-! ## The other edges -/

/-- `tanh` as a quotient, and what a two-point law gives. -/
lemma chord_le {lo hi : ℝ} (h0 : 0 < lo) (h1 : lo < 1) (h2 : 1 < hi) : (hi - 1) * (1 - lo) / (hi - lo) ≤ tanh ((log hi - log lo) / 4) := by
  set q := exp ((log hi - log lo) / 2) with hq
  have q0 : 0 < q := exp_pos _
  have q2 : q ^ 2 = hi / lo := by
    rw [hq, ← exp_natCast_mul, ← log_div (by linarith) h0.ne', ← exp_log (show 0 < hi / lo by exact div_pos (by linarith) h0), log_exp]
    congr 1; push_cast; ring
  have ehi : hi = q ^ 2 * lo := by rw [q2]; field_simp
  have et : tanh ((log hi - log lo) / 4) = (q - 1) / (q + 1) := by
    have e : q = exp ((log hi - log lo) / 4) ^ 2 := by rw [hq, ← exp_natCast_mul]; congr 1; push_cast; ring
    rw [tanh_eq_sinh_div_cosh, sinh_eq, cosh_eq, exp_neg, e]
    have := exp_pos ((log hi - log lo) / 4)
    field_simp
  have q1 : 1 < q := by
    rw [hq]; exact one_lt_exp_iff.mpr (by have := log_lt_log h0 (h1.trans h2); linarith)
  rw [et, div_le_div_iff₀ (by linarith) (by linarith), ehi]
  nlinarith [mul_nonneg (mul_nonneg q0.le (show 0 ≤ q + 1 by linarith)) (sq_nonneg (q * lo - 1)), sq_nonneg (q * lo - 1), mul_pos q0 h0]

lemma psi_convex : ConvexOn ℝ (Ioi 0) fun x : ℝ => (x - 1) * log x := by
  have h1 : ConvexOn ℝ (Ioi 0) fun x : ℝ => x * log x := (strictConvexOn_mul_log.convexOn).subset Ioi_subset_Ici_self (convex_Ioi 0)
  have h2 : ConvexOn ℝ (Ioi 0) fun x : ℝ => -log x := strictConcaveOn_log_Ioi.concaveOn.neg
  exact (h1.add h2).congr fun x _ => by simp only [Pi.add_apply]; ring

/-- **Theorem 2** of mixture_highest_peak.rst. All units have failed, at the ages from `y₁` to `yM`, not all the same, and `(a, b)` is a part of a peak. Then `y₁ < a < yM`, and with `D = yM - y₁`
`b D tanh (b D / 4) ≥ 1`. -/
theorem other_edges (hD : Failures n o) (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (failLik y n o w) (a, b)) {y₁ yM : ℝ} (hlo : ∀ i, y₁ ≤ y i) (hhi : ∀ i, y i ≤ yM)
    (htwo : ∃ i j, y i ≠ y j) : y₁ < a ∧ a < yM ∧ 1 ≤ b * (yM - y₁) * tanh (b * (yM - y₁) / 4) := by
  obtain ⟨hr, s1, s2⟩ := fail_slopes hD hw hb hm
  set r := shareF y o w a b
  set x := fun i => exp (zz a b (y i)) with hx
  have x0 (i : ι) : 0 < x i := exp_pos _
  have c0 (i : ι) : 0 < n i * r i := mul_pos (hD.pos i) (hr i).1
  -- `x` at the two ends
  set lo := exp (zz a b y₁) with hlo'
  set hi := exp (zz a b yM) with hhi'
  have l1 (i : ι) : lo ≤ x i := exp_le_exp.mpr (mul_le_mul_of_nonneg_left (sub_le_sub_right (hlo i) a) hb.le)
  have h1 (i : ι) : x i ≤ hi := exp_le_exp.mpr (mul_le_mul_of_nonneg_left (sub_le_sub_right (hhi i) a) hb.le)
  have s1' : ∑ i, n i * r i * (1 - x i) = 0 := by rw [← s1]; exact Finset.sum_congr rfl fun i _ => by ring
  obtain ⟨i, j, hij⟩ := htwo
  have xij : x i ≠ x j := fun h => hij (by have := exp_injective h; unfold zz at this; have := mul_left_cancel₀ hb.ne' this; linarith)
  -- one is below 1 and one above
  have some1 : ∃ k, x k ≠ 1 := by by_contra h; push Not at h; exact xij ((h i).trans (h j).symm)
  have below : ∃ k, x k < 1 := by
    by_contra h; push Not at h
    obtain ⟨k, hk⟩ := some1
    have : ∑ i, n i * r i * (1 - x i) < 0 := Finset.sum_neg' (fun i _ => mul_nonpos_of_nonneg_of_nonpos (c0 i).le (by linarith [h i]))
      ⟨k, Finset.mem_univ k, mul_neg_of_pos_of_neg (c0 k) (by linarith [lt_of_le_of_ne (h k) hk.symm])⟩
    linarith
  have above : ∃ k, 1 < x k := by
    by_contra h; push Not at h
    obtain ⟨k, hk⟩ := some1
    have : 0 < ∑ i, n i * r i * (1 - x i) := Finset.sum_pos' (fun i _ => mul_nonneg (c0 i).le (by linarith [h i]))
      ⟨k, Finset.mem_univ k, mul_pos (c0 k) (by linarith [lt_of_le_of_ne (h k) hk])⟩
    linarith
  obtain ⟨k, hk⟩ := below
  obtain ⟨k', hk'⟩ := above
  have lo1 : lo < 1 := (l1 k).trans_lt hk
  have hi1 : 1 < hi := hk'.trans_le (h1 k')
  have a1 : y₁ < a := by
    have := exp_lt_one_iff.mp lo1; unfold zz at this
    by_contra h; push Not at h
    exact absurd this (not_lt.mpr (mul_nonneg hb.le (by linarith)))
  have a2 : a < yM := by
    have := one_lt_exp_iff.mp hi1; unfold zz at this
    exact sub_pos.mp ((mul_pos_iff_of_pos_left hb).mp this)
  refine ⟨a1, a2, ?_⟩
  -- the mean of `(x - 1) log x` is 1
  have mean : ∑ i, n i * r i * ((x i - 1) * log (x i)) = ∑ i, n i * r i := by
    have h2 := (s2 a).1
    have e : ∑ i, n i * (r i * (1 + b * (y i - a) * (1 - x i))) = ∑ i, n i * r i - ∑ i, n i * r i * ((x i - 1) * log (x i)) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by simp only [hx, log_exp, zz]; ring
    rw [e] at h2; linarith
  -- it is below the chord
  set ψ := fun x : ℝ => (x - 1) * log x with hψ
  have lo0 : 0 < lo := exp_pos _
  have hlh : lo < hi := lo1.trans hi1
  have chord (i : ι) : ψ (x i) ≤ ((hi - x i) * ψ lo + (x i - lo) * ψ hi) / (hi - lo) := by
    have hdiff : 0 < hi - lo := sub_pos.mpr hlh
    have := psi_convex.2 (show lo ∈ Ioi 0 from lo0) (show hi ∈ Ioi 0 from lo0.trans hlh) (div_nonneg (sub_nonneg.mpr (h1 i)) hdiff.le) (div_nonneg (sub_nonneg.mpr (l1 i)) hdiff.le)
      (by field_simp; ring)
    have e : ((hi - x i) / (hi - lo)) • lo + ((x i - lo) / (hi - lo)) • hi = x i := by simp only [smul_eq_mul]; field_simp; ring
    rw [e] at this
    refine this.trans (le_of_eq ?_)
    simp only [smul_eq_mul, hψ]; field_simp
  have total : ∑ i, n i * r i ≤ (∑ i, n i * r i) * (((hi - 1) * ψ lo + (1 - lo) * ψ hi) / (hi - lo)) := by
    calc ∑ i, n i * r i = ∑ i, n i * r i * ψ (x i) := mean.symm
      _ ≤ ∑ i, n i * r i * (((hi - x i) * ψ lo + (x i - lo) * ψ hi) / (hi - lo)) := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (chord i) (c0 i).le
      _ = ∑ i, (n i * r i * (((hi - 1) * ψ lo + (1 - lo) * ψ hi) / (hi - lo)) + n i * r i * (1 - x i) * ((ψ lo - ψ hi) / (hi - lo))) :=
          Finset.sum_congr rfl fun i _ => by ring
      _ = _ := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, s1', zero_mul, add_zero]
  have N0 : 0 < ∑ i, n i * r i := Finset.sum_pos (fun i _ => c0 i) ⟨i, Finset.mem_univ i⟩
  have one : 1 ≤ ((hi - 1) * ψ lo + (1 - lo) * ψ hi) / (hi - lo) := by
    have : (∑ i, n i * r i) * 1 ≤ (∑ i, n i * r i) * (((hi - 1) * ψ lo + (1 - lo) * ψ hi) / (hi - lo)) := by rw [mul_one]; exact total
    exact le_of_mul_le_mul_left this N0
  have e2 : ((hi - 1) * ψ lo + (1 - lo) * ψ hi) / (hi - lo) = (log hi - log lo) * ((hi - 1) * (1 - lo) / (hi - lo)) := by simp only [hψ]; ring
  have eΛ : log hi - log lo = b * (yM - y₁) := by simp only [hhi', hlo', log_exp, zz]; ring
  rw [e2] at one
  have c := chord_le lo0 lo1 hi1
  rw [eΛ] at one c
  have Λ0 : 0 < b * (yM - y₁) := mul_pos hb (by linarith)
  exact one.trans (mul_le_mul_of_nonneg_left c Λ0.le)

/-- "So `b D > 2.087`": the left side rises with `b D`, and at 2.087 it is below 1. -/
theorem least_spread {Λ : ℝ} (h0 : 0 < Λ) (h : 1 ≤ Λ * tanh (Λ / 4)) : 2.087 < Λ := by
  by_contra hc
  push Not at hc
  have t0 : 0 < tanh (Λ / 4) := by rw [tanh_eq_sinh_div_cosh]; exact div_pos (sinh_pos_iff.mpr (by linarith)) (cosh_pos _)
  have form (z : ℝ) : tanh z = 1 - 2 / (exp z ^ 2 + 1) := by
    have := exp_pos z
    rw [tanh_eq_sinh_div_cosh, sinh_eq, cosh_eq, exp_neg]; field_simp; ring
  have mono : tanh (Λ / 4) ≤ tanh (2.087 / 4) := by
    rw [form, form]
    have h1 := pow_le_pow_left₀ (exp_pos _).le (exp_le_exp.mpr (show Λ / 4 ≤ 2.087 / 4 by linarith)) 2
    have h2 := div_le_div_of_nonneg_left (show (0 : ℝ) ≤ 2 by norm_num) (show 0 < exp (Λ / 4) ^ 2 + 1 by positivity) (add_le_add_left h1 1)
    linarith
  have small : tanh (2.087 / 4) < 1 / 2.087 := by
    have e1 : exp (2.087 / 4) ≤ 1.68503 := by
      have h := Real.exp_bound' (x := 2.087 / 4) (by norm_num) (by norm_num) (n := 8) (by norm_num)
      simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h
      push_cast at h; norm_num at h ⊢; linarith
    have e2 := pow_le_pow_left₀ (exp_pos _).le e1 2
    rw [form]
    have h2 := div_le_div_of_nonneg_left (show (0 : ℝ) ≤ 2 by norm_num) (show 0 < exp (2.087 / 4) ^ 2 + 1 by positivity) (add_le_add_left e2 1)
    norm_num at h2 ⊢; linarith
  have h1 : Λ * tanh (Λ / 4) ≤ 2.087 * tanh (2.087 / 4) := mul_le_mul hc mono t0.le (by norm_num)
  have h2 : 2.087 * tanh (2.087 / 4) < 1 := by
    have := mul_lt_mul_of_pos_left small (show (0 : ℝ) < 2.087 by norm_num)
    rwa [mul_one_div_cancel (by norm_num)] at this
  linarith

/-- "So on failures alone every part of every peak is in the bounded set `G₀`", and "at a shape `b` it is within `1.35 / b` of an age whose gap is below `(ν + 2.7) / b`". -/
theorem in_G0 (hD : Failures n o) (hw : 0 < w) (hb : 0 < b) (hm : IsLocalMax (failLik y n o w) (a, b)) {y₁ yM d ν : ℝ} (hlo : ∀ i, y₁ ≤ y i) (hhi : ∀ i, y i ≤ yM)
    (htwo : ∃ i j, y i ≠ y j) (hd0 : 0 < d) (hd : ∀ i j, i ≠ j → d ≤ |y j - y i|) (hν : 1 ≤ ν) (hn : ∀ i j, n i ≤ ν * n j) :
    (y₁ < a ∧ a < yM ∧ 2.087 / (yM - y₁) < b ∧ b < (ν + 2.7) / d) ∧
      ∃ p, |a - y p| ≤ 1.35 / b ∧ ∀ δ, (∀ j, j ≠ p → δ ≤ |y j - y p|) → δ < (ν + 2.7) / b := by
  obtain ⟨h1, h2, h3⟩ := other_edges hD hw hb hm hlo hhi htwo
  have D0 : 0 < yM - y₁ := by linarith
  obtain ⟨i, j, hij⟩ := htwo
  have hne : i ≠ j := fun h => hij (by rw [h])
  have h4 := least_spread (mul_pos hb D0) h3
  have h5 := shape_limit_all hD hw hb hm ⟨i, j, hne⟩ hd hν hn
  refine ⟨⟨h1, h2, by rwa [div_lt_iff₀ D0], by rwa [lt_div_iff₀ hd0]⟩, ?_⟩
  obtain ⟨p, p1, p2⟩ := age_near hD hw hb ⟨i⟩ hm
  refine ⟨p, ?_, fun δ hδ => ?_⟩
  · rw [le_div_iff₀ hb]
    have e : |a - y p| * b = |zz a b (y p)| := by unfold zz; rw [abs_mul, abs_of_pos hb, abs_sub_comm]; ring
    rw [e, abs_le]; constructor <;> linarith
  · have hother : ∃ j, j ≠ p := by
      rcases eq_or_ne i p with h | h
      · exact ⟨j, fun hc => hne (h.trans hc.symm)⟩
      · exact ⟨i, h⟩
    have := shape_limit hD hw hb hm p1 p2 hother hδ hν fun j _ => hn p j
    rw [lt_div_iff₀ hb]; linarith

end Surpyval.MixtureHighestPeakShapes

#print axioms Surpyval.MixtureHighestPeakShapes.age_near
#print axioms Surpyval.MixtureHighestPeakShapes.shape_limit
#print axioms Surpyval.MixtureHighestPeakShapes.shape_limit_all
#print axioms Surpyval.MixtureHighestPeakShapes.other_edges
#print axioms Surpyval.MixtureHighestPeakShapes.least_spread
#print axioms Surpyval.MixtureHighestPeakShapes.in_G0
