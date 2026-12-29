import SurpyvalProofs.MultistateTwoWay

/-!
# Two states, each left for the other: ceilings, and when there are no best rates

Theorems 12 and 13 of `docs/proofs/multistate.rst`. The total rate is `s`, and the likelihood at `s` and the share `pi` is
`likAt g (exp (-s)) pi`. The ceilings are the page's numbers (`_two_way_proof.py`), in logs.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology

namespace Surpyval.MultistateTwoWay

variable {γ : Type*} [Fintype γ]

/-- The share `F_t(s) = 1 - e^{-s t}`. -/
noncomputable def Gaps.F (g : Gaps) (s : ℝ) : ℝ := 1 - exp (-(s * g.t))

/-- The numbers of moves from the first state to the second and back. -/
noncomputable def moves12 (g : γ → Gaps) : ℝ := ∑ j, (g j).n12
noncomputable def moves21 (g : γ → Gaps) : ℝ := ∑ j, (g j).n21

/-- What Theorem 12 has for the stays, with `F_t(s)`, and for the shares of the moves. -/
noncomputable def stays (g : γ → Gaps) (s pi : ℝ) : ℝ :=
  moves12 g * log pi + moves21 g * log (1 - pi) + ∑ j, (g j).n11 * log (1 - pi * (g j).F s)
    + ∑ j, (g j).n22 * log (1 - (1 - pi) * (g j).F s)

/-- The function of `pi` in the braces of Theorem 12, for the middle `sm` and the end `se` of a range. -/
noncomputable def brace (g : γ → Gaps) (sm se pi : ℝ) : ℝ :=
  ∑ j, ((g j).n12 + (g j).n21) * (log ((g j).F sm) + (g j).t * (se - sm) / (exp (sm * (g j).t) - 1)) + stays g se pi

/-- That for `s ≤ s1`: `F_t = 0` in the stays, and `log F_t(s1)` for the bracket. -/
noncomputable def braceBelow (g : γ → Gaps) (s1 pi : ℝ) : ℝ :=
  ∑ j, ((g j).n12 + (g j).n21) * log ((g j).F s1) + (moves12 g * log pi + moves21 g * log (1 - pi))

lemma F_pos {g : Gaps} (hg : g.Legal) {s : ℝ} (hs : 0 < s) : 0 < g.F s := by
  have : exp (-(s * g.t)) < 1 := exp_lt_one_iff.mpr (by nlinarith [mul_pos hs hg.1])
  unfold Gaps.F; linarith

lemma F_lt (g : Gaps) (s : ℝ) : g.F s < 1 := by unfold Gaps.F; linarith [exp_pos (-(s * g.t))]

lemma F_mono {g : Gaps} (hg : g.Legal) {s s' : ℝ} (h : s ≤ s') : g.F s ≤ g.F s' := by
  have : exp (-(s' * g.t)) ≤ exp (-(s * g.t)) := exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right h hg.1.le])
  unfold Gaps.F; linarith

lemma stay_pos {g : Gaps} {s p : ℝ} (h : 0 ≤ g.F s) (hp : p ∈ Ioo (0 : ℝ) 1) : 0 < 1 - p * g.F s := by
  nlinarith [hp.1, hp.2, F_lt g s, mul_nonneg hp.1.le h]

/-- The likelihood in logs, where no chance is 0. -/
lemma likAt_eq_exp {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {s pi : ℝ} (hs : 0 < s) (hp : pi ∈ Ioo (0 : ℝ) 1) :
    likAt g (exp (-s)) pi = exp (∑ j, ((g j).n12 + (g j).n21) * log ((g j).F s) + stays g s pi) := by
  have hp' : (1 - pi) ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hp.2], by linarith [hp.1]⟩
  have e : ∀ j, (g j).chance (exp (-s)) pi = exp (((g j).n12 + (g j).n21) * log ((g j).F s)
      + ((g j).n12 * log pi + (g j).n21 * log (1 - pi) + (g j).n11 * log (1 - pi * (g j).F s)
        + (g j).n22 * log (1 - (1 - pi) * (g j).F s))) := fun j => by
    have hF := F_pos (hg j) hs
    have a1 := stay_pos hF.le hp
    have a2 := stay_pos hF.le hp'
    rw [Gaps.chance, power_of_exp]
    change (1 - pi * (g j).F s) ^ _ * (pi * (g j).F s) ^ _ * ((1 - pi) * (g j).F s) ^ _
      * (1 - (1 - pi) * (g j).F s) ^ _ = _
    rw [rpow_def_of_pos a1, rpow_def_of_pos a2, rpow_def_of_pos (mul_pos hp.1 hF), rpow_def_of_pos (mul_pos hp'.1 hF),
      log_mul hp.1.ne' hF.ne', log_mul hp'.1.ne' hF.ne', ← exp_add, ← exp_add, ← exp_add]
    congr 1; ring
  rw [likAt, Finset.prod_congr rfl fun j _ => e j, ← exp_sum]
  congr 1
  simp only [stays, moves12, moves21, Finset.sum_add_distrib, Finset.sum_mul]

lemma continuous_share {g : γ → Gaps} (hg : ∀ j, (g j).Legal) (y : ℝ) : Continuous fun pi : ℝ => likAt g y pi := by
  have h : Continuous fun pi : ℝ => (y, pi) := by fun_prop
  simpa only [Function.comp_def] using (likAt_continuous hg).comp h

lemma continuous_total {g : γ → Gaps} (hg : ∀ j, (g j).Legal) (pi : ℝ) : Continuous fun s : ℝ => likAt g (exp (-s)) pi := by
  have h : Continuous fun s : ℝ => (exp (-s), pi) := by fun_prop
  simpa only [Function.comp_def] using (likAt_continuous hg).comp h

/-- What holds for every share between 0 and 1 holds at 0 and at 1. -/
lemma likAt_le_of_inside {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {y M : ℝ} (h : ∀ pi ∈ Ioo (0 : ℝ) 1, likAt g y pi ≤ M)
    {pi : ℝ} (hp : pi ∈ Icc (0 : ℝ) 1) : likAt g y pi ≤ M := by
  have hcl : IsClosed {pi : ℝ | likAt g y pi ≤ M} := isClosed_le (continuous_share hg y) continuous_const
  have hsub : Ioo (0 : ℝ) 1 ⊆ {pi : ℝ | likAt g y pi ≤ M} := fun x hx => h x hx
  have := closure_minimal hsub hcl
  rw [closure_Ioo zero_ne_one] at this
  exact this hp

/-- `log F_t` lies below its tangent. -/
lemma log_F_tangent {g : Gaps} (hg : g.Legal) {s sm : ℝ} (hs : 0 < s) (hm : 0 < sm) :
    log (g.F s) ≤ log (g.F sm) + g.t * (s - sm) / (exp (sm * g.t) - 1) := by
  have hF := F_pos hg hs
  have hFm := F_pos hg hm
  have hE : 1 < exp (sm * g.t) := one_lt_exp_iff.mpr (mul_pos hm hg.1)
  -- `F(s) / F(sm) ≤ 1 + (s - sm) F'(sm) / F(sm)`
  have h1 : exp (-(sm * g.t)) * (1 - g.t * (s - sm)) ≤ exp (-(s * g.t)) := by
    have := add_one_le_exp (-(g.t * (s - sm)))
    have e : exp (-(s * g.t)) = exp (-(sm * g.t)) * exp (-(g.t * (s - sm))) := by rw [← exp_add]; congr 1; ring
    rw [e]
    exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
  have h2 : g.F s / g.F sm ≤ 1 + g.t * (s - sm) / (exp (sm * g.t) - 1) := by
    have e : 1 + g.t * (s - sm) / (exp (sm * g.t) - 1)
        = (g.F sm + exp (-(sm * g.t)) * (g.t * (s - sm))) / g.F sm := by
      have e2 : g.F sm = exp (-(sm * g.t)) * (exp (sm * g.t) - 1) := by
        unfold Gaps.F; rw [mul_sub, ← exp_add]; simp
      have h3 : exp (sm * g.t) - 1 ≠ 0 := by linarith
      have h4 := (exp_pos (-(sm * g.t))).ne'
      rw [e2]
      generalize exp (sm * g.t) - 1 = E at *
      generalize exp (-(sm * g.t)) = E' at *
      field_simp
    rw [e]
    refine div_le_div_of_nonneg_right ?_ hFm.le
    unfold Gaps.F; nlinarith
  have h3 := log_le_sub_one_of_pos (div_pos hF hFm)
  rw [log_div hF.ne' hFm.ne'] at h3
  linarith

/-- The log of a sum of a number and an exponential is convex (Hölder's inequality). -/
lemma log_stay_convex (g : Gaps) {p s0 s1 a b : ℝ} (hp : p ∈ Ioo (0 : ℝ) 1) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    log (1 - p * g.F (a * s0 + b * s1)) ≤ a * log (1 - p * g.F s0) + b * log (1 - p * g.F s1) := by
  have hp' : 0 < 1 - p := by linarith [hp.2]
  have e : ∀ s, 1 - p * g.F s = (1 - p) + p * exp (-(s * g.t)) := fun s => by unfold Gaps.F; ring
  have pos : ∀ s, 0 < (1 - p) + p * exp (-(s * g.t)) := fun s => add_pos hp' (mul_pos hp.1 (exp_pos _))
  rw [e, e, e]
  set A := (1 - p) + p * exp (-(s0 * g.t))
  set B := (1 - p) + p * exp (-(s1 * g.t))
  have hA : 0 < A := pos s0
  have hB : 0 < B := pos s1
  have h1 := geom_mean_le_arith_mean2_weighted ha hb (div_pos hp' hA).le (div_pos hp' hB).le hab
  have h2 := geom_mean_le_arith_mean2_weighted ha hb (div_pos (mul_pos hp.1 (exp_pos (-(s0 * g.t)))) hA).le
    (div_pos (mul_pos hp.1 (exp_pos (-(s1 * g.t)))) hB).le hab
  have hpow : 0 < A ^ a * B ^ b := mul_pos (rpow_pos_of_pos hA _) (rpow_pos_of_pos hB _)
  have e1 : ((1 - p) / A) ^ a * ((1 - p) / B) ^ b = (1 - p) / (A ^ a * B ^ b) := by
    rw [div_rpow hp'.le hA.le, div_rpow hp'.le hB.le, div_mul_div_comm, ← rpow_add hp', hab, rpow_one]
  have e2 : (p * exp (-(s0 * g.t)) / A) ^ a * (p * exp (-(s1 * g.t)) / B) ^ b
      = p * exp (-((a * s0 + b * s1) * g.t)) / (A ^ a * B ^ b) := by
    rw [div_rpow (mul_pos hp.1 (exp_pos _)).le hA.le, div_rpow (mul_pos hp.1 (exp_pos _)).le hB.le, div_mul_div_comm,
      mul_rpow hp.1.le (exp_pos _).le, mul_rpow hp.1.le (exp_pos _).le, ← exp_mul, ← exp_mul]
    have : p ^ a * exp (-(s0 * g.t) * a) * (p ^ b * exp (-(s1 * g.t) * b))
        = p ^ (a + b) * exp (-((a * s0 + b * s1) * g.t)) := by
      rw [rpow_add hp.1, show -((a * s0 + b * s1) * g.t) = -(s0 * g.t) * a + -(s1 * g.t) * b by ring, exp_add]
      ring
    rw [this, hab, rpow_one]
  rw [e1] at h1
  rw [e2] at h2
  have h3 : ((1 - p) + p * exp (-((a * s0 + b * s1) * g.t))) / (A ^ a * B ^ b) ≤ 1 := by
    rw [add_div]
    refine (add_le_add h1 h2).trans (le_of_eq ?_)
    have e3 : (1 - p) / A + p * exp (-(s0 * g.t)) / A = 1 := by rw [← add_div]; exact div_self hA.ne'
    have e4 : (1 - p) / B + p * exp (-(s1 * g.t)) / B = 1 := by rw [← add_div]; exact div_self hB.ne'
    linear_combination a * e3 + b * e4 + hab
  rw [div_le_one hpow] at h3
  have h4 := log_le_log (pos (a * s0 + b * s1)) h3
  rwa [log_mul (rpow_pos_of_pos hA _).ne' (rpow_pos_of_pos hB _).ne', log_rpow hA, log_rpow hB] at h4

lemma stays_convex {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {pi s0 s1 a b : ℝ} (hp : pi ∈ Ioo (0 : ℝ) 1) (ha : 0 ≤ a)
    (hb : 0 ≤ b) (hab : a + b = 1) :
    stays g (a * s0 + b * s1) pi ≤ a * stays g s0 pi + b * stays g s1 pi := by
  have hp' : (1 - pi) ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hp.2], by linarith [hp.1]⟩
  have h1 : ∑ j, (g j).n11 * log (1 - pi * (g j).F (a * s0 + b * s1))
      ≤ a * ∑ j, (g j).n11 * log (1 - pi * (g j).F s0) + b * ∑ j, (g j).n11 * log (1 - pi * (g j).F s1) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun j _ => by
      nlinarith [mul_le_mul_of_nonneg_left (log_stay_convex (g j) (s0 := s0) (s1 := s1) hp ha hb hab) (hg j).2.1]
  have h2 : ∑ j, (g j).n22 * log (1 - (1 - pi) * (g j).F (a * s0 + b * s1))
      ≤ a * ∑ j, (g j).n22 * log (1 - (1 - pi) * (g j).F s0) + b * ∑ j, (g j).n22 * log (1 - (1 - pi) * (g j).F s1) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun j _ => by
      nlinarith [mul_le_mul_of_nonneg_left (log_stay_convex (g j) (s0 := s0) (s1 := s1) hp' ha hb hab) (hg j).2.2.2.2]
  unfold stays
  have e : moves12 g * log pi + moves21 g * log (1 - pi)
      = a * (moves12 g * log pi + moves21 g * log (1 - pi)) + b * (moves12 g * log pi + moves21 g * log (1 - pi)) := by
    rw [← add_mul, hab, one_mul]
  linarith

/-- **Theorem 12** of multistate.rst, a range. For every share, 0 and 1 included, and every `s` from `s0` to `s1` the log-likelihood is at most
the larger of the two numbers: at most any `M` that no share takes either of the two functions above. -/
theorem two_way_ceiling_range {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {s0 s1 M : ℝ} (h0 : 0 < s0)
    (hM : ∀ pi ∈ Ioo (0 : ℝ) 1, brace g ((s0 + s1) / 2) s0 pi ≤ M ∧ brace g ((s0 + s1) / 2) s1 pi ≤ M)
    {s pi : ℝ} (hs : s ∈ Icc s0 s1) (hp : pi ∈ Icc (0 : ℝ) 1) : likAt g (exp (-s)) pi ≤ exp M := by
  refine likAt_le_of_inside hg (fun pi hp => ?_) hp
  have hs' : 0 < s := lt_of_lt_of_le h0 hs.1
  have h1 : 0 < s1 := lt_of_lt_of_le hs' hs.2
  rw [likAt_eq_exp hg hs' hp]
  refine exp_le_exp.mpr ?_
  obtain ⟨a, b, ha, hb, hab, hsab⟩ := (Convex.mem_Icc (h0.le.trans hs.1 |>.trans hs.2 |> fun _ => hs.1.trans hs.2)).mp hs
  have hm : 0 < (s0 + s1) / 2 := by linarith
  obtain ⟨m0, m1⟩ := hM pi hp
  have t : ∑ j, ((g j).n12 + (g j).n21) * log ((g j).F s)
      ≤ ∑ j, ((g j).n12 + (g j).n21) * (log ((g j).F ((s0 + s1) / 2))
        + (g j).t * (s - (s0 + s1) / 2) / (exp ((s0 + s1) / 2 * (g j).t) - 1)) :=
    Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (log_F_tangent (hg j) hs' hm)
      (add_nonneg (hg j).2.2.1 (hg j).2.2.2.1)
  have l : ∑ j, ((g j).n12 + (g j).n21) * (log ((g j).F ((s0 + s1) / 2))
        + (g j).t * (s - (s0 + s1) / 2) / (exp ((s0 + s1) / 2 * (g j).t) - 1))
      = a * ∑ j, ((g j).n12 + (g j).n21) * (log ((g j).F ((s0 + s1) / 2))
          + (g j).t * (s0 - (s0 + s1) / 2) / (exp ((s0 + s1) / 2 * (g j).t) - 1))
        + b * ∑ j, ((g j).n12 + (g j).n21) * (log ((g j).F ((s0 + s1) / 2))
          + (g j).t * (s1 - (s0 + s1) / 2) / (exp ((s0 + s1) / 2 * (g j).t) - 1)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hsab]
    have hb' : b = 1 - a := by linarith
    subst hb'
    ring
  have c := stays_convex hg (s0 := s0) (s1 := s1) hp ha hb hab
  rw [hsab] at c
  unfold brace at m0 m1
  have := add_le_add (mul_le_mul_of_nonneg_left m0 ha) (mul_le_mul_of_nonneg_left m1 hb)
  have e : a * M + b * M = M := by rw [← add_mul, hab, one_mul]
  linarith

lemma log_F_nonpos {g : Gaps} (hg : g.Legal) {s : ℝ} (hs : 0 < s) : log (g.F s) ≤ 0 :=
  log_nonpos (F_pos hg hs).le (F_lt g s).le

lemma stays_anti {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {pi s0 s : ℝ} (hp : pi ∈ Ioo (0 : ℝ) 1) (h : s0 ≤ s) (h0 : 0 ≤ s0) :
    stays g s pi ≤ stays g s0 pi := by
  have hp' : (1 - pi) ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hp.2], by linarith [hp.1]⟩
  have hF : ∀ j, 0 ≤ (g j).F s0 := fun j => by
    have := F_mono (hg j) h0
    simpa [Gaps.F] using this
  have k : ∀ j, ∀ p ∈ Ioo (0 : ℝ) 1, log (1 - p * (g j).F s) ≤ log (1 - p * (g j).F s0) := fun j p hp =>
    log_le_log (stay_pos ((hF j).trans (F_mono (hg j) h)) hp) (by nlinarith [mul_le_mul_of_nonneg_left (F_mono (hg j) h) hp.1.le])
  have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left (k j pi hp) (hg j).2.1
  have h2 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left (k j (1 - pi) hp') (hg j).2.2.2.2
  unfold stays; linarith

/-- **Theorem 12** of multistate.rst, for `s ≥ s0`: the same maximum with `s0` for `s_e`, and 0 for the bracket. -/
theorem two_way_ceiling_above {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {s0 M : ℝ} (h0 : 0 < s0)
    (hM : ∀ pi ∈ Ioo (0 : ℝ) 1, stays g s0 pi ≤ M) {s pi : ℝ} (hs : s0 ≤ s) (hp : pi ∈ Icc (0 : ℝ) 1) :
    likAt g (exp (-s)) pi ≤ exp M := by
  refine likAt_le_of_inside hg (fun pi hp => ?_) hp
  have hs' : 0 < s := lt_of_lt_of_le h0 hs
  rw [likAt_eq_exp hg hs' hp]
  refine exp_le_exp.mpr ?_
  have h1 : ∑ j, ((g j).n12 + (g j).n21) * log ((g j).F s) ≤ 0 := Finset.sum_nonpos fun j _ =>
    mul_nonpos_of_nonneg_of_nonpos (add_nonneg (hg j).2.2.1 (hg j).2.2.2.1) (log_F_nonpos (hg j) hs')
  linarith [stays_anti hg hp hs h0.le, hM pi hp]

/-- **Theorem 12** of multistate.rst, for `s ≤ s1` (0 included): `F_t = 0` in the last two sums and `log F_t(s1)` for the bracket. -/
theorem two_way_ceiling_below {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {s1 M : ℝ} (h1 : 0 < s1)
    (hM : ∀ pi ∈ Ioo (0 : ℝ) 1, braceBelow g s1 pi ≤ M) {s pi : ℝ} (hs : s ∈ Icc (0 : ℝ) s1) (hp : pi ∈ Icc (0 : ℝ) 1) :
    likAt g (exp (-s)) pi ≤ exp M := by
  -- first where `s > 0`, and then at 0 as the limit
  have pos : ∀ s, 0 < s → s ≤ s1 → likAt g (exp (-s)) pi ≤ exp M := fun s hs' hs => by
    refine likAt_le_of_inside hg (fun pi hp => ?_) hp
    rw [likAt_eq_exp hg hs' hp]
    refine exp_le_exp.mpr ?_
    have a1 : ∑ j, ((g j).n12 + (g j).n21) * log ((g j).F s) ≤ ∑ j, ((g j).n12 + (g j).n21) * log ((g j).F s1) :=
      Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (log_le_log (F_pos (hg j) hs') (F_mono (hg j) hs))
        (add_nonneg (hg j).2.2.1 (hg j).2.2.2.1)
    have a2 := stays_anti hg hp hs'.le le_rfl
    have a3 : stays g 0 pi = moves12 g * log pi + moves21 g * log (1 - pi) := by simp [stays, Gaps.F]
    have := hM pi hp
    unfold braceBelow at this
    linarith
  rcases eq_or_lt_of_le hs.1 with h | h
  · rw [← h]
    refine le_of_tendsto (((continuous_total hg pi).tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))) ?_
    filter_upwards [Ioo_mem_nhdsGT h1] with s hs using pos s hs.1 hs.2.le
  · exact pos s h hs.2

/-! ## Theorem 13 -/

/-- `s` is in a range whose ceiling, a number of Theorem 12, is below `B`. -/
def Below (g : γ → Gaps) (s : ℝ) : Prop :=
  ∃ M, exp M < expB g ∧
    ((∃ s0 s1, 0 < s0 ∧ s ∈ Icc s0 s1 ∧
        ∀ pi ∈ Ioo (0 : ℝ) 1, brace g ((s0 + s1) / 2) s0 pi ≤ M ∧ brace g ((s0 + s1) / 2) s1 pi ≤ M) ∨
      (∃ s0, 0 < s0 ∧ s0 ≤ s ∧ ∀ pi ∈ Ioo (0 : ℝ) 1, stays g s0 pi ≤ M) ∨
      (∃ s1, 0 < s1 ∧ s ∈ Icc 0 s1 ∧ ∀ pi ∈ Ioo (0 : ℝ) 1, braceBelow g s1 pi ≤ M))

lemma likAt_lt_of_below {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {s pi : ℝ} (h : Below g s) (hp : pi ∈ Icc (0 : ℝ) 1) :
    likAt g (exp (-s)) pi < expB g := by
  obtain ⟨M, hM, h⟩ := h
  refine lt_of_le_of_lt ?_ hM
  rcases h with ⟨s0, s1, h0, hs, h⟩ | ⟨s0, h0, hs, h⟩ | ⟨s1, h1, hs, h⟩
  · exact two_way_ceiling_range hg h0 h hs hp
  · exact two_way_ceiling_above hg h0 h hs hp
  · exact two_way_ceiling_below hg h1 h hs hp

/-- `log (1 + x) ≤ x` for each part of what a gap adds to `ℓ - B`. -/
lemma gain_le {g : Gaps} (hg : g.Legal) {pi q : ℝ} (hp : pi ∈ Ioo (0 : ℝ) 1) (hq : q ∈ Ioo (0 : ℝ) 1) :
    g.gain pi q ≤ q * g.odds pi := by
  have hp' : 0 < 1 - pi := by linarith [hp.2]
  have a1 : 0 < q * (pi / (1 - pi)) := mul_pos hq.1 (div_pos hp.1 hp')
  have a2 : 0 < q * ((1 - pi) / pi) := mul_pos hq.1 (div_pos hp' hp.1)
  have l1 := log_le_sub_one_of_pos (by linarith : 0 < 1 + q * (pi / (1 - pi)))
  have l2 := log_le_sub_one_of_pos (by linarith : 0 < 1 + q * ((1 - pi) / pi))
  have l3 := log_le_sub_one_of_pos (by linarith [hq.2] : 0 < 1 - q)
  have b1 := mul_le_mul_of_nonneg_left l1 hg.2.1
  have b2 := mul_le_mul_of_nonneg_left l2 hg.2.2.2.2
  have b3 := mul_le_mul_of_nonneg_left l3 (add_nonneg hg.2.2.1 hg.2.2.2.1)
  unfold Gaps.gain Gaps.odds
  refine (add_le_add (add_le_add b1 b2) b3).trans (le_of_eq ?_)
  ring

/-- `c_t` is convex in the share: in a range it is at most the larger of its values at the ends. -/
lemma odds_le {g : Gaps} (hg : g.Legal) {l u pi : ℝ} (hl : 0 < l) (hu : u < 1) (hp : pi ∈ Icc l u) :
    g.odds pi ≤ max (g.odds l) (g.odds u) := by
  have hc : ConvexOn ℝ (Ioo 0 1) g.odds := by
    have hinv : ConvexOn ℝ (Ioi (0 : ℝ)) fun x => x⁻¹ := by
      simpa using convexOn_zpow (𝕜 := ℝ) (-1)
    have h1 : ConvexOn ℝ (Ioo (0 : ℝ) 1) fun x => x⁻¹ := hinv.subset (fun x hx => hx.1) (convex_Ioo 0 1)
    have h2 : ConvexOn ℝ (Ioo (0 : ℝ) 1) fun x => (1 - x)⁻¹ := by
      refine ⟨convex_Ioo 0 1, fun x hx y hy a b ha hb hab => ?_⟩
      have := hinv.2 (mem_Ioi.mpr (by linarith [hx.2] : 0 < 1 - x)) (mem_Ioi.mpr (by linarith [hy.2] : 0 < 1 - y)) ha hb hab
      simp only [smul_eq_mul] at this ⊢
      have e : 1 - (a * x + b * y) = a * (1 - x) + b * (1 - y) := by linear_combination -hab
      rwa [e]
    have h3 := ((h2.smul hg.2.1).add (h1.smul hg.2.2.2.2)).add_const (-(g.n11 + g.n22) - g.n12 - g.n21)
    refine h3.congr fun x hx => ?_
    have h4 : 1 - x ≠ 0 := by linarith [hx.2]
    have h5 : x ≠ 0 := hx.1.ne'
    simp only [Pi.add_apply, smul_eq_mul, Gaps.odds]
    field_simp
    ring
  have hlu : l ≤ u := hp.1.trans hp.2
  exact hc.le_max_of_mem_Icc ⟨hl, by linarith⟩ ⟨by linarith, hu⟩ hp

/-- The page's `e^{U(π)}` as a product, for every share. -/
noncomputable def ceil (g : γ → Gaps) (S pi : ℝ) : ℝ :=
  ∏ j, ((1 - pi * (g j).F S) ^ (g j).n11 * pi ^ (g j).n12 * (1 - pi) ^ (g j).n21 * (1 - (1 - pi) * (g j).F S) ^ (g j).n22)

lemma ceil_eq {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {S pi : ℝ} (hS : 0 < S) (hp : pi ∈ Ioo (0 : ℝ) 1) :
    ceil g S pi = exp (stays g S pi) := by
  have hp' : (1 - pi) ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hp.2], by linarith [hp.1]⟩
  have e : stays g S pi = ∑ j, ((g j).n11 * log (1 - pi * (g j).F S) + (g j).n12 * log pi + (g j).n21 * log (1 - pi)
      + (g j).n22 * log (1 - (1 - pi) * (g j).F S)) := by
    simp only [stays, moves12, moves21, Finset.sum_add_distrib, Finset.sum_mul]; ring
  rw [e, exp_sum, ceil]
  refine Finset.prod_congr rfl fun j _ => ?_
  have hF := (F_pos (hg j) hS).le
  rw [exp_add, exp_add, exp_add, rpow_def_of_pos (stay_pos hF hp), rpow_def_of_pos (stay_pos hF hp'),
    rpow_def_of_pos hp.1, rpow_def_of_pos hp'.1]
  simp only [mul_comm (log _)]

lemma ceil_facts {g : Gaps} (hg : g.Legal) {S : ℝ} (hS : 0 < S) {p : ℝ} (hp : p ∈ Icc (0 : ℝ) 1) :
    0 ≤ 1 - p * g.F S ∧ 0 ≤ 1 - p ∧ 0 ≤ 1 - (1 - p) * g.F S := by
  have hF := F_pos hg hS
  have hF1 := F_lt g S
  exact ⟨by nlinarith [hp.1, hp.2, mul_nonneg hp.1 hF.le], by linarith [hp.2],
    by nlinarith [hp.1, hp.2, mul_nonneg hp.1 hF.le]⟩

lemma ceil_nonneg {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {S : ℝ} (hS : 0 < S) {p : ℝ} (hp : p ∈ Icc (0 : ℝ) 1) :
    0 ≤ ceil g S p := Finset.prod_nonneg fun j _ => by
  obtain ⟨h1, h2, h3⟩ := ceil_facts (hg j) hS hp
  have := hp.1
  positivity

/-- It is at least the likelihood at every `s ≥ S`. -/
lemma le_ceil {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {S s p : ℝ} (hS : 0 < S) (hs : S ≤ s) (hp : p ∈ Icc (0 : ℝ) 1) :
    likAt g (exp (-s)) p ≤ ceil g S p := by
  refine Finset.prod_le_prod₀ (fun j _ => chance_nonneg (hg j) ⟨(exp_pos _).le, exp_le_one_iff.mpr (by linarith)⟩ hp) fun j _ => ?_
  obtain ⟨ht, k1, k2, k3, k4⟩ := hg j
  obtain ⟨h1, h2, h3⟩ := ceil_facts (hg j) hS hp
  obtain ⟨h1', -, h3'⟩ := ceil_facts (hg j) (lt_of_lt_of_le hS hs) hp
  have hF := F_pos (hg j) (lt_of_lt_of_le hS hs)
  have hF1 := (F_lt (g j) s).le
  have hm := F_mono (hg j) hs
  have hp0 := hp.1
  rw [Gaps.chance, power_of_exp]
  change (1 - p * (g j).F s) ^ _ * (p * (g j).F s) ^ _ * ((1 - p) * (g j).F s) ^ _ * (1 - (1 - p) * (g j).F s) ^ _ ≤ _
  have a1 := rpow_le_rpow h1' (by nlinarith [mul_le_mul_of_nonneg_left hm hp0] : 1 - p * (g j).F s ≤ 1 - p * (g j).F S) k1
  have a2 := rpow_le_rpow (mul_nonneg hp0 hF.le) (mul_le_of_le_one_right hp0 hF1) k2
  have a3 := rpow_le_rpow (mul_nonneg h2 hF.le) (mul_le_of_le_one_right h2 hF1) k3
  have a4 := rpow_le_rpow h3' (by nlinarith [mul_le_mul_of_nonneg_left hm h2] : 1 - (1 - p) * (g j).F s ≤ 1 - (1 - p) * (g j).F S) k4
  have h5 := mul_nonneg hp0 hF.le
  have h6 := mul_nonneg h2 hF.le
  gcongr

lemma ceil_concave {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {S p q a b : ℝ} (hS : 0 < S)
    (hp : p ∈ Icc (0 : ℝ) 1) (hq : q ∈ Icc (0 : ℝ) 1) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    ceil g S p ^ a * ceil g S q ^ b ≤ ceil g S (a * p + b * q) := by
  have nn : ∀ p ∈ Icc (0 : ℝ) 1, ∀ j ∈ Finset.univ, 0 ≤ (1 - p * (g j).F S) ^ (g j).n11 * p ^ (g j).n12 * (1 - p) ^ (g j).n21
      * (1 - (1 - p) * (g j).F S) ^ (g j).n22 := fun p hp j _ => by
    obtain ⟨h1, h2, h3⟩ := ceil_facts (hg j) hS hp
    have := hp.1
    positivity
  rw [ceil, ceil, ceil, ← finsetProd_rpow _ _ (nn p hp), ← finsetProd_rpow _ _ (nn q hq), ← Finset.prod_mul_distrib]
  refine Finset.prod_le_prod₀ (fun j hj => mul_nonneg (rpow_nonneg (nn p hp j hj) _) (rpow_nonneg (nn q hq j hj) _))
    fun j _ => ?_
  obtain ⟨ht, k1, k2, k3, k4⟩ := hg j
  obtain ⟨p1, p3, p4⟩ := ceil_facts (hg j) hS hp
  obtain ⟨q1, q3, q4⟩ := ceil_facts (hg j) hS hq
  have m1 := mean_pow p1 q1 ha hb hab k1
  have m2 := mean_pow hp.1 hq.1 ha hb hab k2
  have m3 := mean_pow p3 q3 ha hb hab k3
  have m4 := mean_pow p4 q4 ha hb hab k4
  set F := (g j).F S
  have e1 : a * (1 - p * F) + b * (1 - q * F) = 1 - (a * p + b * q) * F := by linear_combination hab
  have e3 : a * (1 - p) + b * (1 - q) = 1 - (a * p + b * q) := by linear_combination hab
  have e4 : a * (1 - (1 - p) * F) + b * (1 - (1 - q) * F) = 1 - (1 - (a * p + b * q)) * F := by
    linear_combination (1 - F) * hab
  rw [e1] at m1; rw [e3] at m3; rw [e4] at m4
  have r : ∀ {x : ℝ}, 0 ≤ x → ∀ n : ℝ, 0 ≤ x ^ n := fun hx n => rpow_nonneg hx n
  rw [mul_rpow (mul_nonneg (mul_nonneg (r p1 _) (r hp.1 _)) (r p3 _)) (r p4 _),
    mul_rpow (mul_nonneg (r p1 _) (r hp.1 _)) (r p3 _), mul_rpow (r p1 _) (r hp.1 _),
    mul_rpow (mul_nonneg (mul_nonneg (r q1 _) (r hq.1 _)) (r q3 _)) (r q4 _),
    mul_rpow (mul_nonneg (r q1 _) (r hq.1 _)) (r q3 _), mul_rpow (r q1 _) (r hq.1 _)]
  have z : ∀ {x z : ℝ} (n : ℝ), 0 ≤ x → 0 ≤ z → 0 ≤ (x ^ n) ^ a * (z ^ n) ^ b := fun n hx hz =>
    mul_nonneg (r (r hx n) a) (r (r hz n) b)
  have M := mul_le_mul (mul_le_mul (mul_le_mul m1 m2 (z _ hp.1 hq.1) (le_trans (z _ p1 q1) m1)) m3 (z _ p3 q3)
    (mul_nonneg (le_trans (z _ p1 q1) m1) (le_trans (z _ hp.1 hq.1) m2))) m4 (z _ p4 q4)
    (mul_nonneg (mul_nonneg (le_trans (z _ p1 q1) m1) (le_trans (z _ hp.1 hq.1) m2)) (le_trans (z _ p3 q3) m3))
  exact le_trans (le_of_eq (by ring)) M

/-- **Theorem 13** of multistate.rst. There are no best rates if (1) the larger of the two `c_t(π̂ ± δ)` for the shortest gap, with those of
the others that are above 0, each times `e^{-S (t - t_0)}`, add to less than 0; (2) `U` is below `B` at `π̂ ± δ`; and (3) ceilings of
Theorem 12 are below `B` over ranges that cover `0 ≤ s ≤ S`. -/
theorem two_way_none [DecidableEq γ] {g : γ → Gaps} (hg : ∀ j, (g j).Legal) {S δ : ℝ} (hS : 0 < S) (hδ : 0 < δ)
    (hl : 0 < endShare g - δ) (hu : endShare g + δ < 1) {j₀ : γ} (hj : ∀ j, j ≠ j₀ → (g j₀).t < (g j).t)
    (h1 : max ((g j₀).odds (endShare g - δ)) ((g j₀).odds (endShare g + δ))
      + ∑ j ∈ Finset.univ.erase j₀, exp (-(S * ((g j).t - (g j₀).t)))
          * max (max ((g j).odds (endShare g - δ)) ((g j).odds (endShare g + δ))) 0 < 0)
    (h2 : exp (stays g S (endShare g - δ)) < expB g ∧ exp (stays g S (endShare g + δ)) < expB g)
    (h3 : ∀ s ∈ Icc 0 S, Below g s) : ¬ ∃ lam mu, IsBest g lam mu := by
  rw [two_way_best_iff hg]
  rintro ⟨lam, mu, hlam, hmu, hle⟩
  refine absurd hle (not_le.mpr ?_)
  obtain ⟨he, -, hp⟩ := likAt_of_rates g hlam hmu
  rw [he]
  have hs0 : 0 ≤ lam + mu := add_nonneg hlam hmu
  generalize lam + mu = s at *
  generalize lam / s = pi at *
  rcases le_total s S with hs | hs
  · exact likAt_lt_of_below hg (h3 s ⟨hs0, hs⟩) hp
  have hspos : 0 < s := lt_of_lt_of_le hS hs
  set c := endShare g
  have hcI : c ∈ Ioo (0 : ℝ) 1 := ⟨by linarith, by linarith⟩
  have hc : c ∈ Icc (0 : ℝ) 1 := Ioo_subset_Icc_self hcI
  have hBpos : 0 < expB g := lt_trans (exp_pos _) h2.1
  by_cases hin : pi ∈ Icc (c - δ) (c + δ)
  · -- near `π̂`
    have hpI : pi ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hin.1], by linarith [hin.2]⟩
    have hy : exp (-s) ∈ Ioo (0 : ℝ) 1 := ⟨exp_pos _, exp_lt_one_iff.mpr (by linarith)⟩
    have e1 : likAt g (exp (-s)) pi = likAt g 0 pi * exp (∑ j, (g j).gain pi (exp (-s) ^ (g j).t)) := by
      rw [likAt, likAt, exp_sum, ← Finset.prod_mul_distrib]
      exact Finset.prod_congr rfl fun j _ => chance_eq_gain (hg j) hy hpI
    have hq : ∀ j, exp (-s) ^ (g j).t ∈ Ioo (0 : ℝ) 1 := fun j =>
      ⟨rpow_pos_of_pos hy.1 _, rpow_lt_one hy.1.le hy.2 (hg j).1⟩
    have hsum : ∑ j, (g j).gain pi (exp (-s) ^ (g j).t) < 0 := by
      have k1 : ∑ j, (g j).gain pi (exp (-s) ^ (g j).t)
          ≤ ∑ j, exp (-s) ^ (g j).t * max ((g j).odds (c - δ)) ((g j).odds (c + δ)) := Finset.sum_le_sum fun j _ =>
        (gain_le (hg j) hpI (hq j)).trans (mul_le_mul_of_nonneg_left (odds_le (hg j) hl hu hin) (hq j).1.le)
      have k2 : ∑ j, exp (-s) ^ (g j).t * max ((g j).odds (c - δ)) ((g j).odds (c + δ))
          ≤ exp (-s) ^ (g j₀).t * (max ((g j₀).odds (c - δ)) ((g j₀).odds (c + δ))
            + ∑ j ∈ Finset.univ.erase j₀, exp (-(S * ((g j).t - (g j₀).t)))
              * max (max ((g j).odds (c - δ)) ((g j).odds (c + δ))) 0) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j₀), mul_add, Finset.mul_sum]
        refine add_le_add le_rfl (Finset.sum_le_sum fun j hj' => ?_)
        have ht := hj j (Finset.ne_of_mem_erase hj')
        have e2 : exp (-s) ^ (g j).t = exp (-s) ^ (g j₀).t * exp (-(s * ((g j).t - (g j₀).t))) := by
          rw [power_of_exp, power_of_exp, ← exp_add]; congr 1; ring
        rw [e2, mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (hq j₀).1.le
        have e3 : exp (-(s * ((g j).t - (g j₀).t))) ≤ exp (-(S * ((g j).t - (g j₀).t))) :=
          exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right hs (sub_pos.mpr ht).le])
        exact (mul_le_mul_of_nonneg_left (le_max_left _ 0) (exp_pos _).le).trans
          (mul_le_mul_of_nonneg_right e3 (le_max_right _ _))
      exact lt_of_le_of_lt (k1.trans k2) (mul_neg_of_pos_of_neg (hq j₀).1 h1)
    have e4 : 0 < likAt g 0 pi := by
      rw [likAt_zero hg hp]
      exact mul_pos (rpow_pos_of_pos hpI.1 _) (rpow_pos_of_pos (by linarith [hpI.2]) _)
    rw [e1]
    calc likAt g 0 pi * exp (∑ j, (g j).gain pi (exp (-s) ^ (g j).t)) < likAt g 0 pi * 1 :=
          mul_lt_mul_of_pos_left (exp_lt_one_iff.mpr hsum) e4
      _ ≤ expB g := by rw [mul_one]; exact likAt_zero_le hg hp
  · -- far from it: `U` is concave, at least `B` at `π̂` and below it at `π̂ ± δ`
    refine lt_of_le_of_lt (le_ceil hg hS hs hp) ?_
    have hcen : expB g ≤ ceil g S c := by
      have h0 : expB g = likAt g 0 c := (likAt_zero hg hc).symm
      have ht : Tendsto (fun s : ℝ => likAt g (exp (-s)) c) atTop (𝓝 (likAt g 0 c)) := by
        have h5 : Continuous fun y : ℝ => likAt g y c := by
          have h : Continuous fun y : ℝ => (y, c) := by fun_prop
          simpa only [Function.comp_def] using (likAt_continuous hg).comp h
        exact (h5.tendsto 0).comp tendsto_exp_neg_atTop_nhds_zero
      rw [h0]
      refine le_of_tendsto ht ?_
      filter_upwards [eventually_ge_atTop S] with s hs using le_ceil hg hS hs hc
    -- a point on the far side of an end `e` of the range
    have far : ∀ e a b : ℝ, ceil g S e < expB g → 0 < a → 0 ≤ b → a + b = 1 → a * pi + b * c = e → ceil g S pi < expB g :=
      fun e a b h ha hb hab he => by
        by_contra hge
        push Not at hge
        have := ceil_concave hg hS hp hc ha.le hb hab
        rw [he] at this
        have h6 : expB g ^ a * expB g ^ b ≤ ceil g S pi ^ a * ceil g S c ^ b :=
          mul_le_mul (rpow_le_rpow hBpos.le hge ha.le) (rpow_le_rpow hBpos.le hcen hb) (rpow_nonneg hBpos.le _)
            (rpow_nonneg (hBpos.le.trans hge) _)
        rw [← rpow_add hBpos, hab, rpow_one] at h6
        linarith
    have hl' : ceil g S (c - δ) < expB g := by rw [ceil_eq hg hS ⟨hl, by linarith⟩]; exact h2.1
    have hu' : ceil g S (c + δ) < expB g := by rw [ceil_eq hg hS ⟨by linarith, hu⟩]; exact h2.2
    rw [mem_Icc, not_and_or, not_le, not_le] at hin
    rcases hin with h | h
    · have hd : 0 < c - pi := by linarith
      refine far (c - δ) (δ / (c - pi)) (1 - δ / (c - pi)) hl' (div_pos hδ hd) ?_ (by ring) (by field_simp; ring)
      rw [sub_nonneg, div_le_one hd]; linarith
    · have hd : 0 < pi - c := by linarith
      refine far (c + δ) (δ / (pi - c)) (1 - δ / (pi - c)) hu' (div_pos hδ hd) ?_ (by ring) (by field_simp; ring)
      rw [sub_nonneg, div_le_one hd]; linarith

end Surpyval.MultistateTwoWay

#print axioms Surpyval.MultistateTwoWay.two_way_ceiling_range
#print axioms Surpyval.MultistateTwoWay.two_way_ceiling_above
#print axioms Surpyval.MultistateTwoWay.two_way_ceiling_below
#print axioms Surpyval.MultistateTwoWay.two_way_none
