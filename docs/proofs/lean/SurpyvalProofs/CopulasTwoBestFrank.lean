import SurpyvalProofs.CopulasTwoBest
import SurpyvalProofs.CopulasJointNeeded

/-!
# Data with two best answers: the Frank with `θ ≥ 0` and the Clayton

`docs/proofs/copulas.rst`, Theorem 4 (c), by the swap.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasTwoBest

open CopulasRows CopulasBounds
open CopulasFrankTwo (den low low_pos)

lemma TwoBest.congr {Θ : Set ℝ} {f h : ℝ → ℝ} (H : TwoBest Θ f) (e : ∀ t ∈ Θ, h t = f t) : TwoBest Θ h := by
  obtain ⟨s, hs, t, ht, a, b, m, hm, c, d, k⟩ := H
  exact ⟨s, hs, t, ht, fun x hx => by rw [e x hx, e s hs]; exact a x hx, by rw [e t ht, e s hs, b], m, hm, c, d,
    by rw [e m hm, e s hs]; exact k⟩

lemma LowerPeak.congr {Θ : Set ℝ} {f h : ℝ → ℝ} (H : LowerPeak Θ f) (e : ∀ t ∈ Θ, h t = f t) : LowerPeak Θ h := by
  obtain ⟨s, hs, ⟨d, d0, a⟩, t, ht, b⟩ := H
  exact ⟨s, hs, ⟨d, d0, fun x hx n k => by rw [e x hx, e s hs]; exact a x hx n k⟩, t, ht, by
    rw [e s hs, e t ht]; exact b⟩

/-- For a family with a generator: one row seen in both series with two best answers, and one with a peak at
the closed end that is not the best. -/
def SwapsIn (G : ℝ → Gen) (t0 : ℝ) : Prop :=
  (∃ u ∈ Ioo (0 : ℝ) 1, ∃ v ∈ Ioo (0 : ℝ) 1, TwoBest (Ici t0) fun t => log ((G t).like ⟨[u, v], []⟩)) ∧
  ∃ u ∈ Ioo (0 : ℝ) 1, ∃ v ∈ Ioo (0 : ℝ) 1, LowerPeak (Ici t0) fun t => log ((G t).like ⟨[u, v], []⟩)

/-! ## The Frank -/

/-- The log-density on the row `(u, 1 - u)`. -/
noncomputable def frankRow (u t : ℝ) : ℝ := log (CopulasFrankTwo.like t (.seen u) (.seen (1 - u)))

lemma frankRow_pos {u t : ℝ} (ht : 0 < t) : frankRow u t = log (den t u (1 - u)) := by
  rw [frankRow, CopulasFrankTwo.like_off ht.ne']; rfl

/-- `low` with the middle taken out: `r = e^(-t/2)`, `E = e^(t (1/2 - u))`. -/
lemma low_mid (t u : ℝ) : low t u (1 - u)
    = exp (-(t / 2)) * (exp (t * (1 / 2 - u)) + exp (-(t * (1 / 2 - u))) - 2 * exp (-(t / 2))) := by
  have a : exp (-(t * u)) = exp (-(t / 2)) * exp (t * (1 / 2 - u)) := by rw [← exp_add]; ring_nf
  have b : exp (-(t * (1 - u))) = exp (-(t / 2)) * exp (-(t * (1 / 2 - u))) := by rw [← exp_add]; ring_nf
  have c : exp (-t) = exp (-(t / 2)) * exp (-(t / 2)) := by rw [← exp_add]; ring_nf
  have d : exp (t * (1 / 2 - u)) * exp (-(t * (1 / 2 - u))) = 1 := by rw [← exp_add]; norm_num
  unfold low
  rw [a, b, c]
  linear_combination -(exp (-(t / 2)) * exp (-(t / 2))) * d

lemma den_mid (t u : ℝ) : den t u (1 - u) = t * (1 - exp (-(t / 2)) ^ 2)
    / (exp (t * (1 / 2 - u)) + exp (-(t * (1 / 2 - u))) - 2 * exp (-(t / 2))) ^ 2 := by
  have c : exp (-t) = exp (-(t / 2)) ^ 2 := by rw [← exp_natCast_mul]; ring_nf
  have p : exp (-(t * u)) * exp (-(t * (1 - u))) = exp (-(t / 2)) ^ 2 := by rw [← c, ← exp_add]; ring_nf
  have r0 := (exp_pos (-(t / 2))).ne'
  unfold den
  rw [low_mid, p, c, mul_pow, mul_comm (t * (1 - exp (-(t / 2)) ^ 2)), mul_div_mul_left _ _ (pow_ne_zero 2 r0)]

lemma exp_neg_le {h : ℝ} (h0 : 0 ≤ h) : exp (-h) ≤ 1 - h + h ^ 2 / 2 := by
  have a := quadratic_le_exp_of_nonneg h0
  have p := exp_pos h
  rw [exp_neg, inv_le_iff_one_le_mul₀ p]
  have q : 0 < 1 - h + h ^ 2 / 2 := by nlinarith [sq_nonneg (h - 1)]
  have := mul_le_mul_of_nonneg_left a q.le
  nlinarith [sq_nonneg (h ^ 2)]

/-- Next to independence it is below 1, evenly. -/
lemma frank_near {u t : ℝ} (hu : u ≤ 0.45) (ht : t ∈ Ioc (0 : ℝ) (0 + 0.03)) : den t u (1 - u) < 1 := by
  obtain ⟨t0, t1⟩ := ht
  rw [den_mid]
  set h := t / 2 with hh
  have h0 : 0 < h := by positivity
  have h1 : h ≤ 0.015 := by rw [hh]; norm_num at t1 ⊢; linarith
  set d := 1 / 2 - u with hd
  have d0 : 0.05 ≤ d := by rw [hd]; norm_num at hu ⊢; linarith
  set r := exp (-h) with hr
  have r0 := exp_pos (-h)
  have rl : r ≤ 1 - h + h ^ 2 / 2 := exp_neg_le h0.le
  have x0 : 0 ≤ t * d := by nlinarith
  have a := quadratic_le_exp_of_nonneg x0
  have b := add_one_le_exp (-(t * d))
  have z : 2 + 2 * h ^ 2 * d ^ 2 ≤ exp (t * d) + exp (-(t * d)) := by
    have : (t * d) ^ 2 / 2 = 2 * h ^ 2 * d ^ 2 := by rw [hh]; ring
    linarith
  set w := h ^ 2 * d ^ 2 with hw
  have w0 : 0 < w := by positivity
  set p := 1 - r with hp
  have p1 : h - h ^ 2 / 2 ≤ p := by rw [hp]; linarith
  have p0 : 0 < p := by nlinarith
  have low : 2 * p + 2 * w ≤ exp (t * d) + exp (-(t * d)) - 2 * r := by rw [hp, hw]; linarith
  have sq : (2 * p + 2 * w) ^ 2 ≤ (exp (t * d) + exp (-(t * d)) - 2 * r) ^ 2 :=
    pow_le_pow_left₀ (by positivity) low 2
  have key : h * (2 - p) < 2 * p + 4 * w := by
    have k1 : (h - h ^ 2 / 2) * (h + 2) ≤ p * (h + 2) := mul_le_mul_of_nonneg_right p1 (by linarith)
    have d2 : 0.0025 ≤ d ^ 2 := by nlinarith
    have k2 : h ^ 2 * 0.0025 ≤ w := mul_le_mul_of_nonneg_left d2 (sq_nonneg h)
    have k3 : h ^ 2 * h ≤ h ^ 2 * 0.015 := mul_le_mul_of_nonneg_left h1 (sq_nonneg h)
    have : 0 < h ^ 2 := by positivity
    nlinarith
  rw [div_lt_one (lt_of_lt_of_le (by positivity) sq)]
  refine lt_of_lt_of_le ?_ sq
  have e : t * (1 - r ^ 2) = 2 * p * (h * (2 - p)) := by rw [hp, hh]; ring
  rw [e]
  have := mul_lt_mul_of_pos_left key (show 0 < 2 * p by linarith)
  nlinarith [sq_nonneg w]

lemma frankRow_cont {e T : ℝ} (he : 0 < e) :
    ContinuousOn (fun p : ℝ × ℝ => frankRow p.1 p.2) (Icc (1 / 4) 0.45 ×ˢ Icc e T) := by
  have lp : ∀ p ∈ Icc (1 / 4 : ℝ) 0.45 ×ˢ Icc e T, 0 < p.2 ∧ p.1 ∈ Icc (0 : ℝ) 1 := fun p hp => by
    have a := hp.1.1; have b := hp.1.2; have c := hp.2.1
    norm_num at a b
    exact ⟨by linarith, by linarith, by linarith⟩
  have l0 : ∀ p ∈ Icc (1 / 4 : ℝ) 0.45 ×ˢ Icc e T, 0 < low p.2 p.1 (1 - p.1) := fun p hp =>
    low_pos (lp p hp).1 (lp p hp).2 ⟨by linarith [(lp p hp).2.2], by linarith [(lp p hp).2.1]⟩
  have c : ContinuousOn (fun p : ℝ × ℝ => log (den p.2 p.1 (1 - p.1))) (Icc (1 / 4) 0.45 ×ˢ Icc e T) := by
    refine ContinuousOn.log ?_ fun p hp => ?_
    · have n : Continuous fun p : ℝ × ℝ =>
          p.2 * (1 - exp (-p.2)) * (exp (-(p.2 * p.1)) * exp (-(p.2 * (1 - p.1)))) := by fun_prop
      have m : Continuous fun p : ℝ × ℝ => low p.2 p.1 (1 - p.1) := by
        show Continuous fun p : ℝ × ℝ => exp (-(p.2 * p.1)) + exp (-(p.2 * (1 - p.1)))
          - exp (-(p.2 * p.1)) * exp (-(p.2 * (1 - p.1))) - exp (-p.2)
        fun_prop
      exact n.continuousOn.div (m.pow 2).continuousOn fun p hp => (pow_pos (l0 p hp) 2).ne'
    · have := l0 p hp
      have q : exp (-p.2) < 1 := exp_below_one (by linarith [(lp p hp).1])
      have t0 := (lp p hp).1
      have : 0 < 1 - exp (-p.2) := by linarith
      unfold den; positivity
  exact c.congr fun p hp => frankRow_pos (lp p hp).1

/-- **Theorem 4 (c)** of copulas.rst, the Frank with `θ ≥ 0` only. -/
theorem four_c_frank : SwapsIn frankAll 0 := by
  obtain ⟨T, -, hT⟩ := far_fall (m := 0.1) (by norm_num) 0
  have mem : ∀ u ∈ Icc (1 / 4 : ℝ) 0.45, u ∈ Ioo (0 : ℝ) 1 ∧ 1 - u ∈ Ioo (0 : ℝ) 1 := fun u hu => by
    have a := hu.1; have b := hu.2
    norm_num at a b
    exact ⟨⟨by linarith, by linarith⟩, by linarith, by linarith⟩
  have same : ∀ u ∈ Icc (1 / 4 : ℝ) 0.45, ∀ t ∈ Ici (0 : ℝ),
      log ((frankAll t).like ⟨[u, 1 - u], []⟩) = frankRow u t := fun u hu t ht => by
    rw [frankRow, CopulasFrankTwo.like_right (s := .seen u) (q := .seen (1 - u)) ht (mem u hu).1 (mem u hu).2]; rfl
  have right : ∀ u ∈ Icc (1 / 4 : ℝ) 0.45, ∀ t ≥ 0, frankRow u t ≤ log (1 + t) - 0.1 * t := fun u hu t ht => by
    have := CopulasCovariates.frank_right_side ht (mem u hu).1 (mem u hu).2
    have d : 0.1 ≤ |u - (1 - u)| := by
      rw [abs_sub_comm]
      have b := hu.2
      exact le_trans (by norm_num at b ⊢; linarith) (le_abs_self _)
    have := mul_le_mul_of_nonneg_left d ht
    unfold frankRow; linarith
  have swp := swap (g := frankRow) (a := 1 / 4) (b := 0.45) (t0 := 0) (e := 0.03) (T := max T 1) (p := 1 / 4)
    (q := 0.45) (by norm_num) (frankRow_cont (by norm_num))
    (fun s _ => by simp [frankRow, CopulasFrankTwo.like, CopulasFrankTwo.width])
    (fun s hs t ht => by
      rw [frankRow_pos ht.1]
      refine log_neg ?_ (frank_near hs.2 ht)
      have := low_pos ht.1 (Ioo_subset_Icc_self (mem s hs).1) (Ioo_subset_Icc_self (mem s hs).2)
      have q : exp (-t) < 1 := exp_below_one (by linarith [ht.1])
      have : 0 < 1 - exp (-t) := by linarith
      have t0 : 0 < t := ht.1
      unfold den; positivity)
    (fun s hs t ht => by
      have t1 : 1 ≤ t := (le_max_right _ _).trans ht
      have := right s hs t (by linarith)
      have := hT t ((le_max_left _ _).trans ht)
      linarith)
    (by norm_num) (by norm_num) ?_ ⟨2, two_pos, ?_⟩
  · obtain ⟨⟨u, hu, -, h⟩, k⟩ := swp
    have b : (0.45 : ℝ) ∈ Icc (1 / 4 : ℝ) 0.45 := by norm_num
    exact ⟨⟨u, (mem u hu).1, 1 - u, (mem u hu).2, h.congr (same u hu)⟩,
      0.45, (mem _ b).1, 1 - 0.45, (mem _ b).2, k.congr (same _ b)⟩
  · -- the start
    intro t ht
    have q : exp (-t) < 1 := exp_below_one (by linarith)
    have := frank_density (θ := t) (u0 := 1 / 4) (l := [3 / 4]) ht (by norm_num) (fun v hv => by
      rw [List.mem_singleton.mp hv]; norm_num)
    have e : frankRow (1 / 4) t = logDen (frank t) (1 / 4) [3 / 4] := by
      rw [← same (1 / 4) (by norm_num) t (mem_Ici.mpr ht.le), logDen]
      simp only [frankAll, ite_eq_right ht.ne']
      norm_num
    rw [e]
    simp only [List.length_singleton, Nat.factorial_one, Nat.cast_one, log_one, zero_add, one_mul, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, add_zero] at this
    refine this.trans_lt ?_
    have s := self_lt_sinh_iff.mpr (half_pos ht)
    rw [sinh_eq] at s
    have : t / (1 - exp (-t)) < exp (t / 2) := by
      rw [div_lt_iff₀ (by linarith), mul_sub, mul_one, ← exp_add, show t / 2 + -t = -(t / 2) by ring]
      linarith
    have := log_lt_log (div_pos ht (by linarith)) this
    rw [log_exp] at this
    linarith
  · -- the finish
    rw [frankRow_pos two_pos, den_mid]
    refine log_pos ?_
    have a1 : (2 : ℝ) / 2 = 1 := by norm_num
    have a2 : (2 : ℝ) * (1 / 2 - 0.45) = 0.1 := by norm_num
    rw [a1, a2]
    have x1 : exp (-1) < 0.36788 := by
      rw [exp_neg, inv_lt_comm₀ (exp_pos _) (by norm_num)]
      have := exp_one_gt_d9; norm_num at this ⊢; linarith
    have x2 : 0.36787 < exp (-1) := by
      rw [exp_neg, lt_inv_comm₀ (by norm_num) (exp_pos _)]
      have := exp_one_lt_d9; norm_num at this ⊢; linarith
    have y1 : exp (-0.1) ≤ 0.905 := (exp_neg_le (by norm_num)).trans (by norm_num)
    have y2 : exp 0.1 ≤ 1.1081 := by
      have a : 0.95 ≤ exp (-0.05) := by have := add_one_le_exp (-0.05 : ℝ); norm_num at this ⊢; linarith
      have b : exp (-0.1) = exp (-0.05) * exp (-0.05) := by rw [← exp_add]; norm_num
      have c : exp (-0.1) * exp 0.1 = 1 := by rw [← exp_add]; norm_num
      have d : 0.9025 ≤ exp (-0.1) := by rw [b]; norm_num at a ⊢; nlinarith
      have p := exp_pos (0.1 : ℝ)
      have := mul_le_mul_of_nonneg_right d p.le
      rw [c] at this; norm_num at this ⊢; linarith
    have y3 := add_one_le_exp (0.1 : ℝ)
    have y4 := add_one_le_exp (-0.1 : ℝ)
    set A := exp 0.1 + exp (-0.1) - 2 * exp (-1) with hA
    have A1 : A ≤ 1.27736 := by rw [hA]; norm_num at *; linarith
    have A0 : 1 ≤ A := by rw [hA]; norm_num at *; linarith
    rw [lt_div_iff₀ (by positivity)]
    have : A ^ 2 ≤ 1.27736 ^ 2 := pow_le_pow_left₀ (by linarith) A1 2
    have : exp (-1) ^ 2 ≤ 0.36788 ^ 2 := pow_le_pow_left₀ (exp_pos _).le x1.le 2
    norm_num at *; linarith

end Surpyval.CopulasTwoBest

#print axioms Surpyval.CopulasTwoBest.four_c_frank
