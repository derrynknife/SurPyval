import Mathlib
import SurpyvalProofs.EquivalenceExists

/-!
# Two clocks: when nothing is highest

For the "needed" of Theorem 1 of `docs/proofs/equivalence_ageing.rst`. If one age suits every row at some share, an end included, the likelihood has no upper limit. If all that was reached reads 0 on one clock, every point is beaten by another.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceNone

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceModel Surpyval.EquivalenceExists

variable {K : Law} {ι : Type*} [Fintype ι] {D : Data ι}

/-! ## One age for all -/

/-- If along a path to shapes without limit each row keeps some chance, and a failure at a known age the shape times some density, the likelihood goes to infinity. -/
lemma blows_up (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {t a : ℝ → ℝ} (ht : ∀ᶠ b in atTop, t b ∈ Icc (0 : ℝ) 1)
    (hc : ∀ i, ∃ c > 0, ∀ᶠ b in atTop, c * b ^ (D.row i).exact ≤ (D.row i).term K (age (t b)) (a b) b) :
    Tendsto (fun b => D.lik K (age (t b)) (a b) b) atTop atTop := by
  classical
  choose c hc0 hc1 using hc
  set M := ∏ i, c i ^ D.n i with hM
  have hM0 : 0 < M := Finset.prod_pos fun i _ => rpow_pos_of_pos (hc0 i) _
  have lim : Tendsto (fun b : ℝ => M * b ^ D.n e) atTop atTop := (tendsto_rpow_atTop (hD.weights e)).const_mul_atTop hM0
  refine tendsto_atTop_mono' _ ?_ lim
  filter_upwards [eventually_all.2 hc1, eventually_ge_atTop 1, ht] with b h1 hb hbt
  have hb0 : 0 < b := by linarith
  have h2 : ∀ i, c i ^ D.n i * (b ^ (D.row i).exact) ^ D.n i ≤ (D.row i).term K (age (t b)) (a b) b ^ D.n i := fun i => by
    rw [← mul_rpow (hc0 i).le (rpow_nonneg hb0.le _)]
    exact rpow_le_rpow (mul_nonneg (hc0 i).le (rpow_nonneg hb0.le _)) (h1 i) (hD.weights i).le
  have h3 : b ^ D.n e ≤ ∏ i, (b ^ (D.row i).exact) ^ D.n i := by
    have e1 : ∀ i, 1 ≤ (b ^ (D.row i).exact) ^ D.n i := fun i =>
      one_le_rpow (one_le_rpow hb (by cases D.row i <;> simp [Row.exact])) (hD.weights i).le
    have e2 : (b ^ (D.row e).exact) ^ D.n e = b ^ D.n e := by rw [he]; simp [Row.exact]
    rw [← e2]
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ e)]
    refine le_mul_of_one_le_right (by linarith [e1 e]) ?_
    calc (1 : ℝ) = ∏ _i ∈ Finset.univ.erase e, (1 : ℝ) := Finset.prod_const_one.symm
      _ ≤ _ := Finset.prod_le_prod₀ (fun _ _ => zero_le_one) fun i _ => e1 i
  calc M * b ^ D.n e ≤ M * ∏ i, (b ^ (D.row i).exact) ^ D.n i := by gcongr
    _ = ∏ i, c i ^ D.n i * (b ^ (D.row i).exact) ^ D.n i := by rw [hM, Finset.prod_mul_distrib]
    _ ≤ _ := Finset.prod_le_prod₀ (fun i _ => mul_nonneg (rpow_nonneg (hc0 i).le _) (rpow_nonneg (rpow_nonneg hb0.le _) _)) fun i _ => h2 i

lemma lt_of_legal {l r : ℝ × ℝ} (h1 : l.1 ≤ r.1) (h2 : l.2 ≤ r.2) (h3 : l ≠ r) : l.1 < r.1 ∨ l.2 < r.2 := by
  by_contra hc; push Not at hc; exact h3 (Prod.ext (le_antisymm h1 hc.1) (le_antisymm h2 hc.2))

/-- What one row keeps along the path at a share between the ends. -/
lemma inside_row {R : Row} (hr : R.Legal) {t T : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) (hT : 0 < T) (hi : Suits t T R) :
    ∃ c > 0, ∀ᶠ b in atTop, c * b ^ R.exact ≤ R.term K (age t) (b * log T) b := by
  have w : ∀ (b : ℝ) (x : ℝ × ℝ), b * log (age t x) - b * log T = b * (log (age t x) - log T) := fun b x => by ring
  cases R with
  | failedAt x =>
    refine ⟨K.phi 0, K.phi_pos 0, Eventually.of_forall fun b => ?_⟩
    have : age t x = T := hi
    simp only [Row.exact, rpow_one, Row.term, dens, this, ite_eq_left hT, sub_self]
    exact le_of_eq (mul_comm (K.phi 0) b)
  | running x =>
    have hx := age_pos ht hr
    refine ⟨K.S 0, K.S_pos 0, ?_⟩
    filter_upwards [eventually_ge_atTop 0] with b hb
    have h1 : b * (log (age t x) - log T) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hb (sub_nonpos.2 (log_le_log hx hi))
    have h2 := K.F_strictMono.monotone h1
    simp only [Row.exact, rpow_zero, mul_one, Row.term, cdf, ite_eq_left hx, w]
    linarith [K.F_add_S 0]
  | failedBy x =>
    have hx := age_pos ht hr
    refine ⟨K.F 0, K.F_pos 0, ?_⟩
    filter_upwards [eventually_ge_atTop 0] with b hb
    have h1 : 0 ≤ b * (log (age t x) - log T) := mul_nonneg hb (sub_nonneg.2 (log_le_log hT hi))
    simp only [Row.exact, rpow_zero, mul_one, Row.term, cdf, ite_eq_left hx, w]
    exact K.F_strictMono.monotone h1
  | failedBetween l x =>
    obtain ⟨u, h1, h2, h3⟩ := hr
    have hl := age_pos ht u
    have hlt : age t l < age t x := by
      have a1 : 0 < 1 - t := by linarith [ht.2]
      unfold age
      rcases lt_of_legal h1 h2 h3 with h | h
      · have := mul_lt_mul_of_pos_left h a1; have := mul_le_mul_of_nonneg_left h2 ht.1.le; linarith
      · have := mul_lt_mul_of_pos_left h ht.1; have := mul_le_mul_of_nonneg_left h1 a1.le; linarith
    have hx := hl.trans hlt
    set p := log (age t l) - log T with hp
    set q := log (age t x) - log T with hq
    have p0 : p ≤ 0 := sub_nonpos.2 (log_le_log hl hi.1)
    have q0 : 0 ≤ q := sub_nonneg.2 (log_le_log hT hi.2)
    have pq : p < q := by have := log_lt_log hl hlt; linarith
    refine ⟨K.F q - K.F p, K.range_pos pq, ?_⟩
    filter_upwards [eventually_ge_atTop 1] with b hb
    simp only [Row.exact, rpow_zero, mul_one, Row.term, cdf, ite_eq_left hl, ite_eq_left hx, w, ← hp, ← hq]
    exact sub_le_sub (K.F_strictMono.monotone (by nlinarith)) (K.F_strictMono.monotone (by nlinarith))

/-- At a share between the ends. -/
lemma none_inside (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {t T : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) (hT : 0 < T) (hs : ∀ i, Suits t T (D.row i)) :
    Tendsto (fun b => D.lik K (age t) (b * log T) b) atTop atTop :=
  blows_up hD he (t := fun _ => t) (Eventually.of_forall fun _ => ⟨ht.1.le, ht.2.le⟩) fun i => inside_row (hD.rows i) ht hT (hs i)

/-- The path to the second clock's end: the share `b / (1 + b)`, that is `k = b`, and the place `b log (t T)`. The standard value of a reading `(h, s)` is `b log ((s + h / b) / T)`. -/
lemma end_value {b T : ℝ} (hb : 0 < b) (hT : 0 < T) {x : ℝ × ℝ} (hx : Used x) :
    b * log (age (b / (1 + b)) x) - b * log (b / (1 + b) * T) = b * log ((x.2 + x.1 / b) / T) := by
  have h1 : 0 < b / (1 + b) := by positivity
  have h2 : 0 < x.2 + x.1 / b := by
    obtain ⟨a1, a2, a3⟩ := hx
    rcases a1.eq_or_lt with h | h
    · rw [← h] at a3 ⊢; rw [zero_div, add_zero]; linarith
    · positivity
  have e : age (b / (1 + b)) x = b / (1 + b) * (x.2 + x.1 / b) := by unfold age; field_simp; ring
  rw [e, log_mul h1.ne' h2.ne', log_mul h1.ne' hT.ne', log_div h2.ne' hT.ne']; ring

lemma ratio_pos {b T : ℝ} (hb : 0 < b) (hT : 0 < T) {x : ℝ × ℝ} (hx : Used x) : 0 < (x.2 + x.1 / b) / T := by
  obtain ⟨a1, a2, a3⟩ := hx
  refine div_pos ?_ hT
  rcases a1.eq_or_lt with h | h
  · rw [← h] at a3 ⊢; rw [zero_div, add_zero]; linarith
  · positivity

/-- It has a limit for a reading that has `T` on the second clock, -/
lemma end_same {T : ℝ} (hT : 0 < T) {x : ℝ × ℝ} (h : x.2 = T) : Tendsto (fun b : ℝ => b * log ((x.2 + x.1 / b) / T)) atTop (𝓝 (x.1 / T)) := by
  refine (tendsto_mul_log_one_add_div_atTop (x.1 / T)).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with b hb
  rw [h]; congr 2; field_simp

lemma end_ratio (T : ℝ) (x : ℝ × ℝ) : Tendsto (fun b : ℝ => (x.2 + x.1 / b) / T) atTop (𝓝 (x.2 / T)) := by
  have : Tendsto (fun b : ℝ => x.1 / b) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  simpa using (this.const_add x.2).div_const T

/-- goes to infinity for one that has more, -/
lemma end_more {T : ℝ} (hT : 0 < T) {x : ℝ × ℝ} (h : T < x.2) : Tendsto (fun b : ℝ => b * log ((x.2 + x.1 / b) / T)) atTop atTop := by
  have h1 : 1 < x.2 / T := (one_lt_div hT).2 h
  have := ((end_ratio T x).log (by positivity)).pos_mul_atTop (log_pos h1) tendsto_id
  exact this.congr fun b => mul_comm _ _

/-- and goes to minus infinity for one that has less. -/
lemma end_less {T : ℝ} (hT : 0 < T) {x : ℝ × ℝ} (hx : Used x) (h : x.2 < T) : Tendsto (fun b : ℝ => b * log ((x.2 + x.1 / b) / T)) atTop atBot := by
  -- from some point on the ratio is below a number below 1
  have h1 : x.2 / T < 1 := (div_lt_one hT).2 h
  obtain ⟨u, hu1, hu2⟩ := exists_between (max_lt h1 (by norm_num : (1 / 2 : ℝ) < 1))
  have hu0 : 0 < u := lt_of_lt_of_le (by norm_num) ((le_max_right _ _).trans hu1.le)
  have lim : Tendsto (fun b : ℝ => b * log u) atTop atBot := tendsto_id.atTop_mul_const_of_neg (log_neg hu0 hu2)
  refine tendsto_atBot_mono' _ ?_ lim
  filter_upwards [(end_ratio T x).eventually (gt_mem_nhds (lt_of_le_of_lt (le_max_left _ _) hu1)), eventually_gt_atTop 0] with b h2 hb
  have h3 := ratio_pos hb hT hx
  exact mul_le_mul_of_nonneg_left (log_le_log h3 h2.le) hb.le

lemma end_share : ∀ᶠ b : ℝ in atTop, b / (1 + b) ∈ Ioo (0 : ℝ) 1 := by
  filter_upwards [eventually_gt_atTop 0] with b hb
  exact ⟨by positivity, (div_lt_one (by positivity)).2 (by linarith)⟩

/-- What one row keeps along the path to the end. -/
lemma end_row {R : Row} (hr : R.Legal) {T : ℝ} (hT : 0 < T) (hi : Suits 1 T R) :
    ∃ c > 0, ∀ᶠ b in atTop, c * b ^ R.exact ≤ R.term K (age (b / (1 + b))) (b * log (b / (1 + b) * T)) b := by
  have share := end_share
  have one : ∀ x : ℝ × ℝ, age 1 x = x.2 := fun x => by simp [age]
  have cF := cont_F K
  cases R with
  | failedAt x =>
    have hx : x.2 = T := by rw [← one x]; exact hi
    have h1 := (K.cont_phi.tendsto _).comp (end_same hT hx)
    refine ⟨K.phi (x.1 / T) / 2, half_pos (K.phi_pos _), ?_⟩
    filter_upwards [h1.eventually (lt_mem_nhds (half_lt_self (K.phi_pos (x.1 / T)))), share, eventually_gt_atTop 0] with b h2 hb hb0
    simp only [Row.exact, rpow_one, Row.term, dens, ite_eq_left (age_pos hb hr), end_value hb0 hT hr]
    simp only [Function.comp] at h2
    nlinarith
  | running x =>
    have hx : x.2 ≤ T := by rw [← one x]; exact hi
    refine ⟨K.S (x.1 / T), K.S_pos _, ?_⟩
    filter_upwards [share, eventually_gt_atTop 0] with b hb hb0
    simp only [Row.exact, rpow_zero, mul_one, Row.term, cdf, ite_eq_left (age_pos hb hr), end_value hb0 hT hr]
    have h1 : b * log ((x.2 + x.1 / b) / T) ≤ x.1 / T := by
      have pos := ratio_pos hb0 hT hr
      have h2 := log_le_sub_one_of_pos pos
      have h3 : (x.2 + x.1 / b) / T - 1 ≤ x.1 / b / T := by
        rw [add_div]; have : x.2 / T ≤ 1 := (div_le_one hT).2 hx
        linarith
      calc _ ≤ b * (x.1 / b / T) := mul_le_mul_of_nonneg_left (h2.trans h3) hb0.le
        _ = x.1 / T := by field_simp
    linarith [K.F_strictMono.monotone h1, K.F_add_S (x.1 / T)]
  | failedBy x =>
    have hx : T ≤ x.2 := by rw [← one x]; exact hi
    refine ⟨K.F 0, K.F_pos 0, ?_⟩
    filter_upwards [share, eventually_gt_atTop 0] with b hb hb0
    simp only [Row.exact, rpow_zero, mul_one, Row.term, cdf, ite_eq_left (age_pos hb hr), end_value hb0 hT hr]
    refine K.F_strictMono.monotone (mul_nonneg hb0.le (log_nonneg ?_))
    rw [one_le_div hT]
    have := div_nonneg hr.1 hb0.le; linarith
  | failedBetween l x =>
    obtain ⟨u, h1, h2, h3⟩ := hr
    have ux : Used x := ⟨u.1.trans h1, u.2.1.trans h2, by linarith [u.2.2]⟩
    have i1 : l.2 ≤ T := by rw [← one l]; exact hi.1
    have i2 : T ≤ x.2 := by rw [← one x]; exact hi.2
    -- the two ends have two different limits
    obtain ⟨c, hc, h4⟩ : ∃ c > 0, ∀ᶠ b : ℝ in atTop, c ≤ K.F (b * log ((x.2 + x.1 / b) / T)) - K.F (b * log ((l.2 + l.1 / b) / T)) := by
      have top := Surpyval.EquivalenceModel.tendsto_S K
      have topF : Tendsto K.F atTop (𝓝 1) := by
        have := top.const_sub 1; rw [sub_zero] at this
        exact this.congr fun w => by linarith [K.F_add_S w]
      have lims : ∃ u v, u < v ∧ Tendsto (fun b : ℝ => K.F (b * log ((l.2 + l.1 / b) / T))) atTop (𝓝 u) ∧ Tendsto (fun b : ℝ => K.F (b * log ((x.2 + x.1 / b) / T))) atTop (𝓝 v) := by
        rcases i1.eq_or_lt with j1 | j1 <;> rcases i2.eq_or_lt with j2 | j2
        · have hlt : l.1 < x.1 := (lt_of_legal h1 h2 h3).resolve_right (by rw [j1, ← j2]; exact lt_irrefl _)
          exact ⟨_, _, K.F_strictMono (div_lt_div_of_pos_right hlt hT), (cF.tendsto _).comp (end_same hT j1), (cF.tendsto _).comp (end_same hT j2.symm)⟩
        · exact ⟨_, _, K.F_lt_one _, (cF.tendsto _).comp (end_same hT j1), topF.comp (end_more hT j2)⟩
        · exact ⟨_, _, K.F_pos _, K.tendsto_F.comp (end_less hT u j1), (cF.tendsto _).comp (end_same hT j2.symm)⟩
        · exact ⟨_, _, one_pos, K.tendsto_F.comp (end_less hT u j1), topF.comp (end_more hT j2)⟩
      obtain ⟨u, v, huv, l1, l2⟩ := lims
      exact ⟨(v - u) / 2, by linarith, ((l2.sub l1).eventually (lt_mem_nhds (by linarith : (v - u) / 2 < v - u))).mono fun b hb => hb.le⟩
    refine ⟨c, hc, ?_⟩
    filter_upwards [h4, share, eventually_gt_atTop 0] with b h5 hb hb0
    simp only [Row.exact, rpow_zero, mul_one, Row.term, cdf, ite_eq_left (age_pos hb u), ite_eq_left (age_pos hb ux), end_value hb0 hT u, end_value hb0 hT ux]
    exact h5

/-- At the end `t = 1`, that is as `k` goes to infinity. -/
lemma none_at_end (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {T : ℝ} (hT : 0 < T) (hs : ∀ i, Suits 1 T (D.row i)) :
    Tendsto (fun b => D.lik K (age (b / (1 + b))) (b * log (b / (1 + b) * T)) b) atTop atTop :=
  blows_up hD he (end_share.mono fun b hb => ⟨hb.1.le, hb.2.le⟩) fun i => end_row (hD.rows i) hT (hs i)

lemma suits_swap {t T : ℝ} {R : Row} (h : Suits t T R) : Suits (1 - t) T R.swap := by
  cases R <;> simpa only [Row.swap, Suits, age_swap] using h

/-- **The first condition of Theorem 1 is needed**: if one age suits every row at some share, an end included, the likelihood has no upper limit over the shares between the ends. -/
theorem no_limit_with_one_age (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {t T : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hT : 0 < T) (hs : ∀ i, Suits t T (D.row i)) (M : ℝ) :
    ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ a b, 0 < b ∧ M < D.lik K (age t') a b := by
  have at_end : ∀ {D : Data ι}, D.Legal → ∀ {e : ι} {r : ℝ × ℝ}, D.row e = .failedAt r → (∀ i, Suits 1 T (D.row i)) → ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ a b, 0 < b ∧ M < D.lik K (age t') a b := by
    intro D hD e r he hs
    obtain ⟨b, h1, h2⟩ := (((none_at_end (K := K) hD he hT hs).eventually_gt_atTop M).and (eventually_gt_atTop 0)).exists
    exact ⟨b / (1 + b), ⟨by positivity, (div_lt_one (by positivity)).2 (by linarith)⟩, _, b, h2, h1⟩
  rcases ht.1.eq_or_lt with h0 | h0
  · -- the first clock's end is the second's with the clocks exchanged
    have hs' : ∀ i, Suits 1 T (D.swap.row i) := fun i => by
      have := suits_swap (hs i); rwa [← h0, sub_zero] at this
    obtain ⟨t', ht', a, b, hb, h1⟩ := at_end (legal_swap hD) (r := r.swap) (e := e) (by simp only [Data.swap, he, Row.swap]) hs'
    refine ⟨1 - t', ⟨by linarith [ht'.2], by linarith [ht'.1]⟩, a, b, hb, ?_⟩
    have := lik_swap (K := K) D (1 - t') a b
    rw [sub_sub_cancel] at this
    rwa [← this]
  rcases ht.2.eq_or_lt with h1 | h1
  · subst h1; exact at_end hD he hs
  · obtain ⟨b, h2, h3⟩ := (((none_inside (K := K) hD he ⟨h0, h1⟩ hT hs).eventually_gt_atTop M).and (eventually_gt_atTop 0)).exists
    exact ⟨t, ⟨h0, h1⟩, _, b, h3, h2⟩

/-! ## All that was reached at 0 on one clock -/

/-- **The second condition of Theorem 1 is needed**: if all that was reached reads 0 on the second clock, and something by which a unit had failed does not, every point with a likelihood above 0 is beaten by one with the same shape. -/
theorem beaten_with_one_clock (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) (h0 : ∀ i x, Reached x (D.row i) → x.2 = 0) (h1 : ∃ i x, Gone x (D.row i) ∧ 0 < x.2)
    {t a b : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hb : 0 < b) (hL : 0 < D.lik K (age t) a b) : ∃ t' ∈ Ioo (0 : ℝ) 1, ∃ a', D.lik K (age t) a b < D.lik K (age t') a' b := by
  -- the failure has some age, so `t < 1`
  have ht1 : t < 1 := by
    refine lt_of_le_of_ne ht.2 fun hc => ?_
    have h2 : r.2 = 0 := h0 e r (by rw [he]; rfl)
    have h3 : D.lik K (age t) a b = 0 := Finset.prod_eq_zero (Finset.mem_univ e) (by
      rw [he]; simp only [Row.term, dens]
      rw [ite_eq_right (by rw [hc]; simp [age, h2]), zero_rpow (hD.weights e).ne'])
    exact hL.ne' h3
  have hd : 0 < 1 - t := by linarith
  set x0 := a - b * log (1 - t) with hx0
  -- the path: the place moves with the share, so that what reads 0 on the second clock keeps its value
  let A : ℝ → ℝ := fun s => x0 + b * log (1 - s)
  have same : ∀ s, s < 1 → ∀ x : ℝ × ℝ, 0 < x.1 → x.2 = 0 → 0 < age s x ∧ b * log (age s x) - A s = b * log x.1 - x0 := fun s hs x hx hx2 => by
    have h2 : 0 < 1 - s := by linarith
    have e1 : age s x = (1 - s) * x.1 := by unfold age; rw [hx2]; ring
    rw [e1, log_mul h2.ne' hx.ne']
    exact ⟨by positivity, by simp only [A]; ring⟩
  have hAt : A t = a := by simp only [A, hx0]; ring
  have more : ∀ x : ℝ × ℝ, 0 ≤ x.1 → 0 < x.2 → Tendsto (fun s => cdf K (A s) b (age s x)) (𝓝[<] 1) (𝓝 1) := fun x hx1 hx2 => by
    have topF : Tendsto K.F atTop (𝓝 1) := by
      have := (Surpyval.EquivalenceModel.tendsto_S K).const_sub 1; rw [sub_zero] at this
      exact this.congr fun w => by linarith [K.F_add_S w]
    have h3 : Tendsto (fun s : ℝ => b * (log (age s x) - log (1 - s)) - x0) (𝓝[<] 1) atTop := by
      have g1 : Tendsto (fun s : ℝ => log (age s x)) (𝓝[<] 1) (𝓝 (log x.2)) := by
        have c1 : ContinuousAt (fun s => log (age s x)) 1 := (cont_age_at x).continuousAt.log (by simp [age, hx2.ne'])
        have := c1.tendsto.mono_left (nhdsWithin_le_nhds (s := Iio 1))
        simpa [age] using this
      have g2 : Tendsto (fun s : ℝ => log (1 - s)) (𝓝[<] 1) atBot := by
        refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
        · have : Tendsto (fun s : ℝ => 1 - s) (𝓝 1) (𝓝 (1 - 1)) := (continuous_const.sub continuous_id).tendsto 1
          rw [sub_self] at this; exact this.mono_left nhdsWithin_le_nhds
        · filter_upwards [self_mem_nhdsWithin] with s hs; exact mem_Ioi.2 (by linarith [mem_Iio.1 hs])
      have g3 := (g1.add_atTop (tendsto_neg_atBot_atTop.comp g2)).const_mul_atTop hb
      exact (tendsto_atTop_add_const_right _ (-x0) g3).congr fun s => by simp only [Function.comp]; ring
    refine (topF.comp h3).congr' ?_
    filter_upwards [Ioo_mem_nhdsLT (by norm_num : (0 : ℝ) < 1)] with s hs
    have pos : 0 < age s x := by
      have := mul_nonneg (by linarith [hs.2] : 0 ≤ 1 - s) hx1; have := mul_pos hs.1 hx2; unfold age; linarith
    simp only [Function.comp, cdf, ite_eq_left pos, A]
    congr 1; ring
  -- what each row goes to: no less than it has, and more where the end that it had failed by is on the second clock
  have each : ∀ i, ∃ l, Tendsto (fun s => (D.row i).term K (age s) (A s) b) (𝓝[<] 1) (𝓝 l) ∧ (D.row i).term K (age t) a b ≤ l ∧
      ((∃ x, Gone x (D.row i) ∧ 0 < x.2) → (D.row i).term K (age t) a b < l) := fun i => by
    have hr := hD.rows i
    have hi := h0 i
    have const : ∀ {f : ℝ → ℝ} {v : ℝ}, (∀ s, s < 1 → f s = v) → Tendsto f (𝓝[<] 1) (𝓝 v) ∧ f t = v := fun {f v} h =>
      ⟨tendsto_const_nhds.congr' (by filter_upwards [self_mem_nhdsWithin] with s hs using (h s hs).symm), h t ht1⟩
    have keep : ∀ x : ℝ × ℝ, Used x → x.2 = 0 → ∀ s, s < 1 → cdf K (A s) b (age s x) = K.F (b * log x.1 - x0) := fun x hx hx2 s hs => by
      obtain ⟨g1, g2⟩ := same s hs x (by have := hx.2.2; linarith) hx2
      simp only [cdf, ite_eq_left g1, g2]
    cases hrow : D.row i with
    | failedAt x =>
      rw [hrow] at hr hi
      have hx2 := hi x rfl
      have hv : ∀ s, s < 1 → (Row.failedAt x).term K (age s) (A s) b = b * K.phi (b * log x.1 - x0) := fun s hs => by
        obtain ⟨g1, g2⟩ := same s hs x (by have := hr.2.2; linarith) hx2
        simp only [Row.term, dens, ite_eq_left g1, g2]
      obtain ⟨k1, k2⟩ := const hv
      rw [hAt] at k2
      refine ⟨_, k1, k2.le, ?_⟩
      rintro ⟨y, hy, hy2⟩
      obtain rfl : x = y := hy
      exact absurd hx2 hy2.ne'
    | running x =>
      rw [hrow] at hr hi
      have hv : ∀ s, s < 1 → (Row.running x).term K (age s) (A s) b = 1 - K.F (b * log x.1 - x0) := fun s hs => by simp only [Row.term, keep x hr (hi x rfl) s hs]
      obtain ⟨k1, k2⟩ := const hv
      rw [hAt] at k2
      exact ⟨_, k1, k2.le, fun ⟨y, hy, _⟩ => hy.elim⟩
    | failedBy x =>
      rw [hrow] at hr
      rcases hr.2.1.eq_or_lt with hx2 | hx2
      · have hv : ∀ s, s < 1 → (Row.failedBy x).term K (age s) (A s) b = K.F (b * log x.1 - x0) := fun s hs => by simp only [Row.term, keep x hr hx2.symm s hs]
        obtain ⟨k1, k2⟩ := const hv
        rw [hAt] at k2
        refine ⟨_, k1, k2.le, ?_⟩
        rintro ⟨y, hy, hy2⟩
        obtain rfl : x = y := hy
        exact absurd hx2 hy2.ne
      · exact ⟨1, more x hr.1 hx2, (cdf_lt_one _ _ _).le, fun _ => cdf_lt_one _ _ _⟩
    | failedBetween l x =>
      rw [hrow] at hr hi
      obtain ⟨u, g1, g2, g3⟩ := hr
      have hl2 := hi l rfl
      have hx1 : 0 ≤ x.1 := u.1.trans g1
      have hxu : Used x := ⟨hx1, u.2.1.trans g2, by linarith [u.2.2]⟩
      rcases hxu.2.1.eq_or_lt with hx2 | hx2
      · have hv : ∀ s, s < 1 → (Row.failedBetween l x).term K (age s) (A s) b = K.F (b * log x.1 - x0) - K.F (b * log l.1 - x0) := fun s hs => by
          simp only [Row.term, keep x hxu hx2.symm s hs, keep l u hl2 s hs]
        obtain ⟨k1, k2⟩ := const hv
        rw [hAt] at k2
        refine ⟨_, k1, k2.le, ?_⟩
        rintro ⟨y, hy, hy2⟩
        obtain rfl : x = y := hy
        exact absurd hx2 hy2.ne
      · obtain ⟨k1, k2⟩ := const (keep l u hl2)
        rw [hAt] at k2
        have hlt : (Row.failedBetween l x).term K (age t) a b < 1 - K.F (b * log l.1 - x0) := by
          simp only [Row.term]; rw [k2]; linarith [cdf_lt_one (K := K) a b (age t x)]
        exact ⟨_, (more x hx1 hx2).sub k1, hlt.le, fun _ => hlt⟩
  choose l k1 k2 k3 using each
  have pos : ∀ i, 0 < (D.row i).term K (age t) a b := fun i => by
    refine lt_of_le_of_ne (term_nonneg (hD.rows i) ht hb) fun hc => ?_
    exact hL.ne' (Finset.prod_eq_zero (Finset.mem_univ i) (by rw [← hc, zero_rpow (hD.weights i).ne']))
  have lim : Tendsto (fun s => D.lik K (age s) (A s) b) (𝓝[<] 1) (𝓝 (∏ i, l i ^ D.n i)) :=
    tendsto_finsetProd _ fun i _ => (k1 i).rpow_const (.inr (hD.weights i).le)
  have hlt : D.lik K (age t) a b < ∏ i, l i ^ D.n i := by
    obtain ⟨j, x, hj, hx⟩ := h1
    exact Finset.prod_lt_prod₀ (fun i _ => rpow_pos_of_pos (pos i) _) (fun i _ => rpow_le_rpow (pos i).le (k2 i) (hD.weights i).le)
      ⟨j, Finset.mem_univ j, rpow_lt_rpow (pos j).le (k3 j ⟨x, hj, hx⟩) (hD.weights j)⟩
  obtain ⟨s, g1, g2⟩ := ((lim.eventually (lt_mem_nhds hlt)).and (Ioo_mem_nhdsLT (by norm_num : (0 : ℝ) < 1))).exists
  exact ⟨s, g2, A s, g1⟩

end Surpyval.EquivalenceNone

#print axioms Surpyval.EquivalenceNone.no_limit_with_one_age
#print axioms Surpyval.EquivalenceNone.beaten_with_one_clock
