import SurpyvalProofs.EquivalenceGammaShape
import SurpyvalProofs.EquivalenceBest

/-!
# Two clocks, a Gamma, failures alone

`docs/proofs/equivalence_ageing.rst`, Theorems 3 and 5. The age of the failure `i` is `h i + k s i`, or at the share `t` of the second clock `(1 - t) h i + t s i`. Whatever turns the readings into ages, the best scale at a shape `α` leaves `N (rise α - α D)`, `D` the log of the mean age less the
mean of the logs.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceGamma

open Surpyval.EquivalenceGammaShape Surpyval.EquivalenceModel Surpyval.EquivalenceBest Surpyval.EquivalenceExists Surpyval.GeneralBest

variable {ι : Type*} [Fintype ι]

/-- The likelihood of failures at the ages `T`, for the shape `al` and the rate `lam`: the product of the densities of the log ages. (That of the ages is `T` times less, a number without parameters.) -/
noncomputable def gammaLik (n T : ι → ℝ) (al lam : ℝ) : ℝ := ∏ i, ((lam * T i) ^ al * exp (-(lam * T i)) / Gamma al) ^ n i

/-- The log of the mean age less the mean of the logs, `D` of the page; infinite where some age is 0. -/
noncomputable def apart (n T : ι → ℝ) : EReal :=
  open Classical in if ∃ i, T i = 0 then ⊤ else ((log ((∑ i, n i * T i) / ∑ i, n i) - (∑ i, n i * log (T i)) / ∑ i, n i : ℝ) : EReal)

/-- `e^(-D)`: the geometric mean of the ages over their mean. -/
noncomputable def even (n T : ι → ℝ) : ℝ := (∏ i, T i ^ (n i / ∑ j, n j)) / ((∑ i, n i * T i) / ∑ i, n i)

section Ages

variable [Nonempty ι] {n T : ι → ℝ} (hn : ∀ i, 0 < n i)
include hn

lemma weight_pos : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty

lemma sum_ages (h0 : ∀ i, 0 ≤ T i) (h1 : ∃ i, 0 < T i) : 0 < ∑ i, n i * T i := by
  obtain ⟨i, hi⟩ := h1
  exact Finset.sum_pos' (fun j _ => mul_nonneg (hn j).le (h0 j)) ⟨i, Finset.mem_univ i, mul_pos (hn i) hi⟩

lemma even_zero (h : ∃ i, T i = 0) : even n T = 0 := by
  obtain ⟨i, hi⟩ := h
  have : ∏ i, T i ^ (n i / ∑ j, n j) = 0 := Finset.prod_eq_zero (Finset.mem_univ i) (by rw [hi, zero_rpow (div_pos (hn i) (weight_pos hn)).ne'])
  rw [even, this, zero_div]

lemma even_pos (hT : ∀ i, 0 < T i) : 0 < even n T :=
  div_pos (Finset.prod_pos fun i _ => rpow_pos_of_pos (hT i) _) (div_pos (sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩) (weight_pos hn))

lemma log_even (hT : ∀ i, 0 < T i) : log (even n T) = (∑ i, n i * log (T i)) / ∑ i, n i - log ((∑ i, n i * T i) / ∑ i, n i) := by
  have hM := sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
  rw [even, log_div (Finset.prod_pos fun i _ => rpow_pos_of_pos (hT i) _).ne' (div_pos hM (weight_pos hn)).ne', log_prod (fun i _ => (rpow_pos_of_pos (hT i) _).ne')]
  have e : ∀ i, log (T i ^ (n i / ∑ j, n j)) = n i * log (T i) / ∑ j, n j := fun i => by rw [log_rpow (hT i)]; ring
  simp only [e]
  rw [← Finset.sum_div]

/-- `D` is the smaller the larger `e^(-D)` is. -/
lemma apart_le {U : ι → ℝ} (h0 : ∀ i, 0 ≤ T i) (hU : ∀ i, 0 ≤ U i) : apart n T ≤ apart n U ↔ even n U ≤ even n T := by
  by_cases h1 : ∃ i, U i = 0
  · rw [even_zero hn h1, apart, apart, ite_eq_left h1]
    refine iff_of_true le_top ?_
    by_cases h2 : ∃ i, T i = 0
    · rw [even_zero hn h2]
    · push Not at h2; exact (even_pos hn fun i => (h0 i).lt_of_ne (h2 i).symm).le
  · have pU : ∀ i, 0 < U i := fun i => (hU i).lt_of_ne fun h => h1 ⟨i, h.symm⟩
    by_cases h2 : ∃ i, T i = 0
    · rw [even_zero hn h2, apart, apart, ite_eq_left h2, ite_eq_right h1]
      exact iff_of_false (by rw [top_le_iff]; exact EReal.coe_ne_top _) (not_le.2 (even_pos hn pU))
    · have pT : ∀ i, 0 < T i := fun i => (h0 i).lt_of_ne fun h => h2 ⟨i, h.symm⟩
      rw [apart, apart, ite_eq_right h1, ite_eq_right h2, EReal.coe_le_coe_iff, ← log_le_log_iff (even_pos hn pU) (even_pos hn pT), log_even hn pU, log_even hn pT]
      constructor <;> intro h <;> linarith

lemma lik_zero (h : ∃ i, T i = 0) {al lam : ℝ} (ha : 0 < al) : gammaLik n T al lam = 0 := by
  obtain ⟨i, hi⟩ := h
  exact Finset.prod_eq_zero (Finset.mem_univ i) (by rw [hi, mul_zero, zero_rpow ha.ne', zero_mul, zero_div, zero_rpow (hn i).ne'])

/-- What is left of the likelihood at the best scale, and how far another scale is below. -/
lemma lik_eq (hT : ∀ i, 0 < T i) {al lam : ℝ} (ha : 0 < al) (hl : 0 < lam) :
    let u := lam * (∑ i, n i * T i) / ((∑ i, n i) * al)
    gammaLik n T al lam = exp ((∑ i, n i) * (rise al + al * log (even n T)) + (∑ i, n i) * al * (log u - u + 1)) := by
  intro u
  have hN := weight_pos hn
  have hM := sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
  have hG := Gamma_pos_of_pos ha
  have hp : ∀ i, 0 < (lam * T i) ^ al * exp (-(lam * T i)) / Gamma al := fun i => div_pos (mul_pos (rpow_pos_of_pos (mul_pos hl (hT i)) _) (exp_pos _)) hG
  have h1 : log (gammaLik n T al lam) = (∑ i, n i) * (rise al + al * log (even n T)) + (∑ i, n i) * al * (log u - u + 1) := by
    rw [gammaLik, log_prod (fun i _ => (rpow_pos_of_pos (hp i) _).ne')]
    have e1 : ∀ i, log (((lam * T i) ^ al * exp (-(lam * T i)) / Gamma al) ^ n i) = (al * log lam - log (Gamma al)) * n i + al * (n i * log (T i)) - lam * (n i * T i) := fun i => by
      rw [log_rpow (hp i), log_div (mul_pos (rpow_pos_of_pos (mul_pos hl (hT i)) _) (exp_pos _)).ne' hG.ne', log_mul (rpow_pos_of_pos (mul_pos hl (hT i)) _).ne' (exp_pos _).ne', log_exp, log_rpow (mul_pos hl (hT i)),
        log_mul hl.ne' (hT i).ne']; ring
    simp only [e1]
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, log_even hn hT]
    have e2 : log u = log lam + log (∑ i, n i * T i) - (log (∑ i, n i) + log al) := by
      rw [log_div (mul_pos hl hM).ne' (mul_pos hN ha).ne', log_mul hl.ne' hM.ne', log_mul hN.ne' ha.ne']
    rw [e2, log_div hM.ne' hN.ne', rise]
    simp only [u]; field_simp; ring
  have h2 : 0 < gammaLik n T al lam := Finset.prod_pos fun i _ => rpow_pos_of_pos (hp i) _
  rw [← h1, exp_log h2]

/-- The highest over the rate. -/
lemma lik_top (hT : ∀ i, 0 < T i) {al : ℝ} (ha : 0 < al) :
    (∀ lam, 0 < lam → gammaLik n T al lam ≤ exp ((∑ i, n i) * (rise al + al * log (even n T))) ∧
      (lam ≠ (∑ i, n i) * al / (∑ i, n i * T i) → gammaLik n T al lam < exp ((∑ i, n i) * (rise al + al * log (even n T))))) ∧
      gammaLik n T al ((∑ i, n i) * al / (∑ i, n i * T i)) = exp ((∑ i, n i) * (rise al + al * log (even n T))) := by
  have hN := weight_pos hn
  have hM := sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
  refine ⟨fun lam hl => ?_, ?_⟩
  · have hu : 0 < lam * (∑ i, n i * T i) / ((∑ i, n i) * al) := by positivity
    rw [lik_eq hn hT ha hl]
    refine ⟨exp_le_exp.2 ?_, fun hne => exp_lt_exp.2 ?_⟩
    · have := mul_nonneg (mul_pos hN ha).le (sub_nonneg.2 (log_le_sub_one_of_pos hu)); linarith
    · have hu1 : lam * (∑ i, n i * T i) / ((∑ i, n i) * al) ≠ 1 := fun h => hne (by rw [div_eq_one_iff_eq (by positivity)] at h; rw [eq_div_iff hM.ne', h])
      have := mul_pos (mul_pos hN ha) (sub_pos.2 (log_lt_sub_one_of_pos hu hu1)); linarith
  · rw [lik_eq hn hT ha (by positivity)]
    have : (∑ i, n i) * al / (∑ i, n i * T i) * (∑ i, n i * T i) / ((∑ i, n i) * al) = 1 := by field_simp
    rw [this, log_one]; congr 1; ring

/-- `e^(-D)` is at most 1, and below it where two ages differ. -/
lemma even_lt (hT : ∀ i, 0 < T i) (hd : ∃ i j, T i ≠ T j) : even n T < 1 := by
  have hN := weight_pos hn
  have hM := sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
  have w1 : ∑ i, n i / ∑ j, n j = 1 := by rw [← Finset.sum_div, div_self hN.ne']
  have e : ∑ i, n i / (∑ j, n j) * T i = (∑ i, n i * T i) / ∑ i, n i := by rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
  have hle := geom_mean_le_arith_mean_weighted Finset.univ (fun i => n i / ∑ j, n j) T (fun i _ => (div_pos (hn i) hN).le) w1 fun i _ => (hT i).le
  have hne : ∏ i, T i ^ (n i / ∑ j, n j) ≠ ∑ i, n i / (∑ j, n j) * T i := fun h => by
    have := (geom_mean_eq_arith_mean_weighted_iff_of_pos Finset.univ (fun i => n i / ∑ j, n j) T (fun i _ => div_pos (hn i) hN) w1 fun i _ => (hT i).le).1 h
    obtain ⟨i, j, hij⟩ := hd
    exact hij (this i (Finset.mem_univ i) j (Finset.mem_univ j))
  rw [even, div_lt_one (div_pos hM hN), ← e]
  exact lt_of_le_of_ne hle hne

/-- One factor for all ages is taken up by the rate. -/
lemma lik_factor {c : ℝ} (hc : 0 < c) (al lam : ℝ) : gammaLik n (fun i => c * T i) al (lam / c) = gammaLik n T al lam := by
  refine Finset.prod_congr rfl fun i _ => ?_
  have : lam / c * (c * T i) = lam * T i := by field_simp
  rw [this]

lemma even_factor (h0 : ∀ i, 0 ≤ T i) {c : ℝ} (hc : 0 < c) : even n (fun i => c * T i) = even n T := by
  have hN := weight_pos hn
  have e1 : ∏ i, (c * T i) ^ (n i / ∑ j, n j) = c * ∏ i, T i ^ (n i / ∑ j, n j) := by
    simp only [mul_rpow hc.le (h0 _)]
    rw [Finset.prod_mul_distrib, ← rpow_sum_of_pos hc, ← Finset.sum_div, div_self hN.ne', rpow_one]
  have e2 : ∑ i, n i * (c * T i) = c * ∑ i, n i * T i := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [even, even, e1, e2, mul_div_assoc c (∑ i, n i * T i), mul_div_mul_left _ _ hc.ne']

lemma even_same {c : ℝ} (hc : 0 < c) (h : ∀ i, T i = c) : even n T = 1 := by
  have hN := weight_pos hn
  have e1 : ∏ i, T i ^ (n i / ∑ j, n j) = c := by
    simp only [h]; rw [← rpow_sum_of_pos hc, ← Finset.sum_div, div_self hN.ne', rpow_one]
  have e2 : ∑ i, n i * T i = c * ∑ i, n i := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [h i]; ring
  rw [even, e1, e2, mul_div_assoc, div_self hN.ne', mul_one, div_self hc.ne']

lemma pos_of_even (h0 : ∀ i, 0 ≤ T i) (h : 0 < even n T) (i : ι) : 0 < T i :=
  (h0 i).lt_of_ne fun he => h.ne' (even_zero hn ⟨i, he.symm⟩)

lemma pos_of_lik (h0 : ∀ i, 0 ≤ T i) {al lam : ℝ} (ha : 0 < al) (h : 0 < gammaLik n T al lam) (i : ι) : 0 < T i :=
  (h0 i).lt_of_ne fun he => h.ne' (lik_zero hn ⟨i, he.symm⟩ ha)

end Ages

/-! ## Theorem 3 -/

/-- `(k, al, lam)` is a best answer of the model: `k` from 0 up, and a shape and a rate above 0. -/
def GammaBest (n : ι → ℝ) (r : ι → ℝ × ℝ) (k al lam : ℝ) : Prop :=
  0 ≤ k ∧ 0 < al ∧ 0 < lam ∧ ∀ k', 0 ≤ k' → ∀ al', 0 < al' → ∀ lam', 0 < lam' → gammaLik n (fun i => clock k' (r i)) al' lam' ≤ gammaLik n (fun i => clock k (r i)) al lam

section Clocks

variable [Nonempty ι] {n : ι → ℝ} {r : ι → ℝ × ℝ} (hn : ∀ i, 0 < n i) (hr : ∀ i, Used (r i))
include hn hr

lemma cont_even (h1 : ∃ i, 0 < (r i).1) (h2 : ∃ i, 0 < (r i).2) : ContinuousOn (fun t => even n fun i => age t (r i)) (Icc 0 1) := by
  have hN := weight_pos hn
  have c : ∀ i, Continuous fun t => age t (r i) := fun i => by unfold age; fun_prop
  refine ContinuousOn.div ?_ ((continuous_finsetSum _ fun i _ => continuous_const.mul (c i)).div_const _).continuousOn fun t ht => ?_
  · exact (continuous_finsetProd _ fun i _ => (c i).rpow_const fun _ => .inr (div_pos (hn i) hN).le).continuousOn
  · refine (div_pos (sum_ages hn (fun i => age_nonneg ht (hr i).1 (hr i).2.1) ?_) hN).ne'
    rcases ht.1.eq_or_lt with h | h
    · obtain ⟨i, hi⟩ := h1; exact ⟨i, by rw [← h]; simpa [age] using hi⟩
    · obtain ⟨i, hi⟩ := h2
      exact ⟨i, by have := mul_pos h hi; have := mul_nonneg (sub_nonneg.2 ht.2) (hr i).1; unfold age; linarith⟩

lemma clock_eq {k : ℝ} (hk : 0 ≤ k) : (fun i => clock k (r i)) = fun i => (1 + k) * age (k / (1 + k)) (r i) := by
  funext i; have : 0 < 1 + k := by linarith
  unfold clock age; field_simp; ring

/-- The same at the shares `t` below 1. -/
lemma best_share {k al lam : ℝ} : GammaBest n r k al lam ↔ 0 ≤ k ∧ 0 < al ∧ 0 < lam ∧ ∀ t ∈ Ico (0 : ℝ) 1, ∀ al', 0 < al' → ∀ lam', 0 < lam' →
    gammaLik n (fun i => age t (r i)) al' lam' ≤ gammaLik n (fun i => clock k (r i)) al lam := by
  refine and_congr_right fun hk => and_congr_right fun ha => and_congr_right fun hl => ⟨fun h t ht al' ha' lam' hl' => ?_, fun h k' hk' al' ha' lam' hl' => ?_⟩
  · have hd : 0 < 1 - t := by linarith [ht.2]
    have h1 := h (t / (1 - t)) (div_nonneg ht.1 hd.le) al' ha' (lam' * (1 - t)) (mul_pos hl' hd)
    have e : (fun i => clock (t / (1 - t)) (r i)) = fun i => (1 - t)⁻¹ * age t (r i) := by
      funext i; unfold clock age; field_simp
    rw [e] at h1
    have h2 := lik_factor hn (T := fun i => age t (r i)) (inv_pos.2 hd) al' lam'
    rw [div_inv_eq_mul] at h2
    rwa [h2] at h1
  · have hd : 0 < 1 + k' := by linarith
    have h1 := h (k' / (1 + k')) ⟨div_nonneg hk' hd.le, (div_lt_one hd).2 (by linarith)⟩ al' ha' (lam' * (1 + k')) (mul_pos hl' hd)
    have h2 := lik_factor hn (T := fun i => age (k' / (1 + k')) (r i)) hd al' (lam' * (1 + k'))
    rw [mul_div_cancel_right₀ _ hd.ne'] at h2
    rwa [clock_eq hn hr hk', h2]

/-- **Theorem 3** of equivalence_ageing.rst (Gamma, failures alone). There is a best answer if and only if no `t` from 0 to 1 gives one combined age and some `k` has `D(k) ≤ D(∞)`, `D` the log of the mean age less the mean of the logs, at `∞` by the second clock alone. (Neither clock reads 0 on every
failure: such data are refused before.) -/
theorem two_clocks_best_iff_gamma (h1 : ∃ i, 0 < (r i).1) (h2 : ∃ i, 0 < (r i).2) :
    (∃ k al lam, GammaBest n r k al lam) ↔ NoOneAge ⟨fun i => .failedAt (r i), n⟩ ∧ ∃ k, 0 ≤ k ∧ apart n (fun i => clock k (r i)) ≤ apart n fun i => (r i).2 := by
  have hN := weight_pos hn
  set E : ℝ → ℝ := fun t => even n fun i => age t (r i) with hE
  have hc : ContinuousOn E (Icc 0 1) := cont_even hn hr h1 h2
  have a0 : ∀ {t : ℝ}, t ∈ Icc (0 : ℝ) 1 → ∀ i, 0 ≤ age t (r i) := fun ht i => age_nonneg ht (hr i).1 (hr i).2.1
  have half : 0 < E (1 / 2) := even_pos hn fun i => age_pos ⟨by norm_num, by norm_num⟩ (hr i)
  -- the third condition by the shares
  have three : (∃ k, 0 ≤ k ∧ apart n (fun i => clock k (r i)) ≤ apart n fun i => (r i).2) ↔ ∃ t ∈ Ico (0 : ℝ) 1, E 1 ≤ E t := by
    have e1 : (fun i => (r i).2) = fun i => age 1 (r i) := by funext i; simp [age]
    have key : ∀ k, 0 ≤ k → (apart n (fun i => clock k (r i)) ≤ apart n (fun i => (r i).2) ↔ E 1 ≤ E (k / (1 + k))) := fun k hk => by
      have hd : 0 < 1 + k := by linarith
      have hm : k / (1 + k) ∈ Icc (0 : ℝ) 1 := ⟨div_nonneg hk hd.le, (div_le_one hd).2 (by linarith)⟩
      rw [e1, clock_eq hn hr hk, apart_le hn (fun i => mul_nonneg hd.le (a0 hm i)) (a0 ⟨zero_le_one, le_rfl⟩), even_factor hn (a0 hm) hd]
    constructor
    · rintro ⟨k, hk, h⟩
      have hd : 0 < 1 + k := by linarith
      exact ⟨k / (1 + k), ⟨div_nonneg hk hd.le, (div_lt_one hd).2 (by linarith)⟩, (key k hk).1 h⟩
    · rintro ⟨t, ht, h⟩
      have hd : 0 < 1 - t := by linarith [ht.2]
      refine ⟨t / (1 - t), div_nonneg ht.1 hd.le, (key _ (div_nonneg ht.1 hd.le)).2 ?_⟩
      have : t / (1 - t) / (1 + t / (1 - t)) = t := by field_simp; ring
      rwa [this]
  rw [three]
  constructor
  · rintro ⟨k, al, lam, hb⟩
    obtain ⟨hk, ha, hl, hm⟩ := (best_share hn hr).1 hb
    set top := gammaLik n (fun i => clock k (r i)) al lam with htop
    have below : ∀ t ∈ Ico (0 : ℝ) 1, 0 < E t → ∀ al', 0 < al' → exp ((∑ i, n i) * (rise al' + al' * log (E t))) ≤ top := fun t ht hpos al' ha' => by
      have hT := pos_of_even hn (a0 ⟨ht.1, ht.2.le⟩) hpos
      rw [← (lik_top hn hT ha').2]
      exact hm t ht al' ha' _ (div_pos (mul_pos hN ha') (sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩))
    have at_one : 0 < E 1 → ∀ al', 0 < al' → exp ((∑ i, n i) * (rise al' + al' * log (E 1))) ≤ top := fun hpos al' ha' => by
      have hcl : Tendsto E (𝓝[<] 1) (𝓝 (E 1)) :=
        (hc 1 ⟨zero_le_one, le_rfl⟩).mono_left (nhdsWithin_le_of_mem (by filter_upwards [Ioo_mem_nhdsLT one_pos] with t ht using ⟨ht.1.le, ht.2.le⟩))
      have lim : Tendsto (fun t => exp ((∑ i, n i) * (rise al' + al' * log (E t)))) (𝓝[<] 1) (𝓝 (exp ((∑ i, n i) * (rise al' + al' * log (E 1))))) :=
        ((((hcl.log hpos.ne').const_mul al').const_add (rise al')).const_mul _).rexp
      refine le_of_tendsto lim ?_
      filter_upwards [Ioo_mem_nhdsLT one_pos, hcl.eventually (lt_mem_nhds hpos)] with t ht h3 using below t ⟨ht.1.le, ht.2⟩ h3 al' ha'
    have all : ∀ t ∈ Icc (0 : ℝ) 1, 0 < E t → ∀ al', 0 < al' → exp ((∑ i, n i) * (rise al' + al' * log (E t))) ≤ top := fun t ht hpos => by
      rcases ht.2.eq_or_lt with h | h
      · rw [h] at hpos ⊢; exact at_one hpos
      · exact below t ⟨ht.1, h⟩ hpos
    refine ⟨?_, ?_⟩
    · rintro ⟨t, ht, T, hT, hs⟩
      have h3 : E t = 1 := even_same hn hT hs
      have h4 := all t ht (by rw [h3]; exact one_pos)
      rw [h3] at h4; simp only [log_one, mul_zero, add_zero] at h4
      obtain ⟨al', h5, h6⟩ := (((rise_tendsto.const_mul_atTop hN).eventually_gt_atTop top).and (eventually_gt_atTop 0)).exists
      have := h4 al' h6; have := add_one_le_exp ((∑ i, n i) * rise al'); linarith
    · by_contra hno
      push Not at hno
      have hd : 0 < 1 + k := by linarith
      have hm : k / (1 + k) ∈ Ico (0 : ℝ) 1 := ⟨div_nonneg hk hd.le, (div_lt_one hd).2 (by linarith)⟩
      have h3 := hno _ hm
      have top0 : 0 < top := (exp_pos _).trans_le (below (1 / 2) ⟨by norm_num, by norm_num⟩ half 1 one_pos)
      have hT : ∀ i, 0 < clock k (r i) := pos_of_lik hn (fun i => add_nonneg (hr i).1 (mul_nonneg hk (hr i).2.1)) ha top0
      have h4 := ((lik_top hn hT ha).1 lam hl).1
      have e1 : even n (fun i => clock k (r i)) = E (k / (1 + k)) := by
        rw [clock_eq hn hr hk, even_factor hn (a0 ⟨hm.1, hm.2.le⟩) hd]
      rw [e1] at h4
      have h5 : 0 < E (k / (1 + k)) := by rw [← e1]; exact even_pos hn hT
      have h6 := at_one (h5.trans h3) al ha
      have h7 := mul_lt_mul_of_pos_left (log_lt_log h5 h3) ha
      have h8 : exp ((∑ i, n i) * (rise al + al * log (E (k / (1 + k))))) < exp ((∑ i, n i) * (rise al + al * log (E 1))) := exp_lt_exp.2 (mul_lt_mul_of_pos_left (by linarith) hN)
      exact absurd (h4.trans_lt (h8.trans_le h6)) (lt_irrefl _)
  · rintro ⟨hno, t1, ht1, h1le⟩
    obtain ⟨ts, hts, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨0, by norm_num, by norm_num⟩ hc
    obtain ⟨t2, ht2, hm2⟩ : ∃ t2 ∈ Ico (0 : ℝ) 1, ∀ t ∈ Icc (0 : ℝ) 1, E t ≤ E t2 := by
      rcases hts.2.eq_or_lt with h | h
      · exact ⟨t1, ht1, fun t ht => (hmax ht).trans (by rw [h]; exact h1le)⟩
      · exact ⟨ts, ⟨hts.1, h⟩, fun t ht => hmax ht⟩
    have ht2' : t2 ∈ Icc (0 : ℝ) 1 := ⟨ht2.1, ht2.2.le⟩
    have p2 : 0 < E t2 := half.trans_le (hm2 _ ⟨by norm_num, by norm_num⟩)
    have hT := pos_of_even hn (a0 ht2') p2
    have l2 : E t2 < 1 := by
      refine even_lt hn hT ?_
      by_contra hall
      push Not at hall
      exact hno ⟨t2, ht2', _, hT (Classical.arbitrary ι), fun i => hall i _⟩
    obtain ⟨al, ha, hbest⟩ := best_shape (d := -log (E t2)) (by have := log_neg p2 l2; linarith)
    have hd : 0 < 1 - t2 := by linarith [ht2.2]
    have hM := sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
    set lam := (∑ i, n i) * al / (∑ i, n i * age t2 (r i)) with hlam
    have hl : 0 < lam := div_pos (mul_pos hN ha) hM
    refine ⟨t2 / (1 - t2), al, lam * (1 - t2), (best_share hn hr).2 ⟨div_nonneg ht2.1 hd.le, ha, mul_pos hl hd, fun t ht al' ha' lam' hl' => ?_⟩⟩
    have e : (fun i => clock (t2 / (1 - t2)) (r i)) = fun i => (1 - t2)⁻¹ * age t2 (r i) := by
      funext i; unfold clock age; field_simp
    have h3 := lik_factor hn (T := fun i => age t2 (r i)) (inv_pos.2 hd) al lam
    rw [div_inv_eq_mul] at h3
    rw [e, h3, (lik_top hn hT ha).2]
    by_cases hz : ∃ i, age t (r i) = 0
    · rw [lik_zero hn hz ha']; exact (exp_pos _).le
    · have hT' : ∀ i, 0 < age t (r i) := fun i => (a0 ⟨ht.1, ht.2.le⟩ i).lt_of_ne fun h => hz ⟨i, h.symm⟩
      refine ((lik_top hn hT' ha').1 lam' hl').1.trans (exp_le_exp.2 (mul_le_mul_of_nonneg_left ?_ hN.le))
      have h4 := mul_le_mul_of_nonneg_left (log_le_log (even_pos hn hT') (hm2 t ⟨ht.1, ht.2.le⟩)) ha'.le
      have h5 := hbest al' ha'
      linarith

/-! ## Theorem 5 -/

/-- `D` falls and then rises: between two values of `k` it is below the larger of its two values there, if the failures use the clocks at different rates. -/
lemma even_between (hprop : ∃ i j, (r i).1 * (r j).2 ≠ (r j).1 * (r i).2) {k1 k2 k3 : ℝ} (h0 : 0 ≤ k1) (h12 : k1 < k2) (h23 : k2 < k3) :
    min (even n fun i => clock k1 (r i)) (even n fun i => clock k3 (r i)) < even n fun i => clock k2 (r i) := by
  have hN := weight_pos hn
  have nonneg : ∀ {k}, 0 ≤ k → ∀ i, 0 ≤ clock k (r i) := fun hk i => add_nonneg (hr i).1 (mul_nonneg hk (hr i).2.1)
  have pos : ∀ {k}, 0 < k → ∀ i, 0 < clock k (r i) := fun {k} hk i => by
    obtain ⟨a, b, c⟩ := hr i
    unfold clock
    rcases b.eq_or_lt with h | h
    · rw [← h] at c ⊢; linarith
    · have := mul_pos hk h; linarith
  have p2 := pos (h0.trans_lt h12)
  have p3 := pos (h0.trans_lt (h12.trans h23))
  by_cases hz : ∃ i, clock k1 (r i) = 0
  · rw [even_zero hn hz]
    exact (min_le_left _ _).trans_lt (even_pos hn p2)
  have p1 : ∀ i, 0 < clock k1 (r i) := fun i => (nonneg h0 i).lt_of_ne fun h => hz ⟨i, h.symm⟩
  have M : ∀ {T : ι → ℝ}, (∀ i, 0 < T i) → 0 < ∑ i, n i * T i := fun hT => sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
  have M1 := M p1
  have M2 := M p2
  have M3 := M p3
  set m1 := ∑ i, n i * clock k1 (r i) with hm1
  set m2 := ∑ i, n i * clock k2 (r i) with hm2
  set m3 := ∑ i, n i * clock k3 (r i) with hm3
  -- the ages over their sums at `k2` are a mix of those at `k1` and `k3`
  set w := (k2 - k1) / (k3 - k1) with hw
  have d : 0 < k3 - k1 := by linarith
  have w0 : 0 < w := div_pos (by linarith) d
  have w1 : 0 < 1 - w := by rw [hw, sub_pos, div_lt_one d]; linarith
  have mix : ∀ i, clock k2 (r i) = (1 - w) * clock k1 (r i) + w * clock k3 (r i) := fun i => by rw [hw]; unfold clock; field_simp; ring
  have mmix : m2 = (1 - w) * m1 + w * m3 := by
    rw [hm1, hm2, hm3, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [mix i]; ring
  set a := (1 - w) * m1 / m2 with ha
  set b := w * m3 / m2 with hb
  have a0 : 0 < a := div_pos (mul_pos w1 M1) M2
  have b0 : 0 < b := div_pos (mul_pos w0 M3) M2
  have ab : a + b = 1 := by rw [ha, hb, ← add_div, ← mmix, div_self M2.ne']
  have share : ∀ i, clock k2 (r i) / m2 = a * (clock k1 (r i) / m1) + b * (clock k3 (r i) / m3) := fun i => by rw [mix i, ha, hb]; field_simp
  have each : ∀ i, a * log (clock k1 (r i) / m1) + b * log (clock k3 (r i) / m3) ≤ log (clock k2 (r i) / m2) := fun i => by
    rw [share i]; simpa using strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (div_pos (p1 i) M1)) (mem_Ioi.2 (div_pos (p3 i) M3)) a0.le b0.le ab
  obtain ⟨i0, hi0⟩ : ∃ i, clock k1 (r i) / m1 ≠ clock k3 (r i) / m3 := by
    by_contra hall
    push Not at hall
    set A := ∑ i, n i * (r i).1 with hA
    set B := ∑ i, n i * (r i).2 with hB
    have sum : ∀ k, ∑ i, n i * clock k (r i) = A + k * B := fun k => by
      rw [hA, hB, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by unfold clock; ring
    have prop : ∀ i, (r i).1 * B = (r i).2 * A := fun i => by
      have h := hall i
      rw [div_eq_div_iff M1.ne' M3.ne', hm1, hm3, sum, sum] at h
      unfold clock at h
      have : (k3 - k1) * ((r i).1 * B - (r i).2 * A) = 0 := by linear_combination h
      exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left d.ne')
    obtain ⟨i, j, hij⟩ := hprop
    have hAB : 0 < A ∨ 0 < B := by
      by_contra hc
      push Not at hc
      have h1 := sum k3
      have := mul_nonneg (h0.trans (h12.trans h23).le) (Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (hr i).2.1 : 0 ≤ B)
      have : k3 * B ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (h0.trans (h12.trans h23).le) hc.2
      linarith
    have e1 := prop i
    have e2 := prop j
    apply hij
    rcases hAB with h | h
    · refine mul_right_cancel₀ h.ne' ?_; linear_combination (r j).1 * e1 - (r i).1 * e2
    · refine mul_right_cancel₀ h.ne' ?_; linear_combination (r j).2 * e1 - (r i).2 * e2
  have strict : a * log (clock k1 (r i0) / m1) + b * log (clock k3 (r i0) / m3) < log (clock k2 (r i0) / m2) := by
    rw [share i0]; simpa using strictConcaveOn_log_Ioi.2 (mem_Ioi.2 (div_pos (p1 i0) M1)) (mem_Ioi.2 (div_pos (p3 i0) M3)) hi0 a0 b0 ab
  have logs : ∀ {T : ι → ℝ}, (∀ i, 0 < T i) → log (even n T) = (∑ i, n i * log (T i / ∑ j, n j * T j)) / (∑ i, n i) + log (∑ i, n i) := fun {T} hT => by
    have hMT := M hT
    have e1 : ∑ i, n i * log (T i / ∑ j, n j * T j) = ∑ i, n i * log (T i) - log (∑ j, n j * T j) * ∑ i, n i := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by rw [log_div (hT i).ne' hMT.ne']; ring
    rw [log_even hn hT, e1, log_div hMT.ne' hN.ne', sub_div, mul_div_assoc, div_self hN.ne']; ring
  have total : a * (∑ i, n i * log (clock k1 (r i) / m1)) + b * (∑ i, n i * log (clock k3 (r i) / m3)) < ∑ i, n i * log (clock k2 (r i) / m2) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i0, Finset.mem_univ i0, ?_⟩
    · have := mul_le_mul_of_nonneg_left (each i) (hn i).le; linarith
    · have := mul_lt_mul_of_pos_left strict (hn i0); linarith
  have res : a * log (even n fun i => clock k1 (r i)) + b * log (even n fun i => clock k3 (r i)) < log (even n fun i => clock k2 (r i)) := by
    rw [logs p1, logs p2, logs p3, ← hm1, ← hm2, ← hm3]
    have := div_lt_div_of_pos_right total hN
    have e : log (∑ i, n i) = a * log (∑ i, n i) + b * log (∑ i, n i) := by rw [← add_mul, ab, one_mul]
    rw [add_div, mul_div_assoc, mul_div_assoc] at this
    linarith
  have e1 := even_pos hn p1
  have e2 := even_pos hn p2
  have e3 := even_pos hn p3
  by_contra hc
  rw [not_lt, le_min_iff] at hc
  have g1 := mul_le_mul_of_nonneg_left (log_le_log e2 hc.1) a0.le
  have g3 := mul_le_mul_of_nonneg_left (log_le_log e2 hc.2) b0.le
  have : (a + b) * log (even n fun i => clock k2 (r i)) < log (even n fun i => clock k2 (r i)) := by linarith
  rw [ab, one_mul] at this
  exact lt_irrefl _ this

/-- So `k` is best for `D` where no `k` near it is better. -/
lemma even_local (hprop : ∃ i j, (r i).1 * (r j).2 ≠ (r j).1 * (r i).2) {k : ℝ} (hk : 0 ≤ k) (hloc : ∀ᶠ k' in 𝓝 k, 0 ≤ k' → (even n fun i => clock k' (r i)) ≤ even n fun i => clock k (r i)) :
    ∀ k', 0 ≤ k' → k' ≠ k → (even n fun i => clock k' (r i)) < even n fun i => clock k (r i) := by
  intro k' hk' hne
  by_contra hc
  rw [not_lt] at hc
  rcases lt_or_gt_of_ne hne with h | h
  · obtain ⟨m, h1, h2⟩ := ((hloc.filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsLT h)).exists
    have h3 := even_between hn hr hprop hk' h2.1 h2.2
    rw [min_eq_right hc] at h3
    exact absurd (h1 (hk'.trans h2.1.le)) (not_le.2 h3)
  · obtain ⟨m, h1, h2⟩ := ((hloc.filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT h)).exists
    have h3 := even_between hn hr hprop hk h2.1 h2.2
    rw [min_eq_left hc] at h3
    exact absurd (h1 (hk.trans h2.1.le)) (not_le.2 h3)

/-- What a place with no higher one near it is: `D` is least at its `k`, the shape is the best for that `D`, and the rate the best for the two. `B` is the set of shapes that are allowed: all, or 1 alone. -/
lemma local_is_best (hprop : ∃ i j, (r i).1 * (r j).2 ≠ (r j).1 * (r i).2) {B : Set ℝ} (hB : Convex ℝ B) (hB0 : B ⊆ Ioi 0) {k al lam : ℝ} (hk : 0 ≤ k) (ha : al ∈ B) (hl : 0 < lam)
    (hloc : ∀ᶠ y : ℝ × ℝ × ℝ in 𝓝 (k, al, lam), 0 ≤ y.1 → y.2.1 ∈ B → 0 < y.2.2 → gammaLik n (fun i => clock y.1 (r i)) y.2.1 y.2.2 ≤ gammaLik n (fun i => clock k (r i)) al lam) :
    ∀ k', 0 ≤ k' → ∀ al' ∈ B, ∀ lam', 0 < lam' → (k', al', lam') ≠ (k, al, lam) → gammaLik n (fun i => clock k' (r i)) al' lam' < gammaLik n (fun i => clock k (r i)) al lam := by
  have hN := weight_pos hn
  have ha0 : 0 < al := hB0 ha
  have nonneg : ∀ {k}, 0 ≤ k → ∀ i, 0 ≤ clock k (r i) := fun hk i => add_nonneg (hr i).1 (mul_nonneg hk (hr i).2.1)
  have pos : ∀ {k}, 0 < k → ∀ i, 0 < clock k (r i) := fun {k} hk i => by
    obtain ⟨a, b, c⟩ := hr i
    unfold clock
    rcases b.eq_or_lt with h | h
    · rw [← h] at c ⊢; linarith
    · have := mul_pos hk h; linarith
  set top := gammaLik n (fun i => clock k (r i)) al lam with htop
  -- it is above 0
  have top0 : 0 < top := by
    have h1 : Tendsto (fun e : ℝ => (k + e, al, lam)) (𝓝[>] 0) (𝓝 (k, al, lam)) := by
      have : Continuous fun e : ℝ => (k + e, al, lam) := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    obtain ⟨e, h2, he⟩ := ((h1.eventually hloc).and self_mem_nhdsWithin).exists
    have he : 0 < e := he
    refine lt_of_lt_of_le ?_ (h2 (by simp only; linarith) ha hl)
    exact Finset.prod_pos fun i _ => rpow_pos_of_pos (div_pos (mul_pos (rpow_pos_of_pos (mul_pos hl (pos (by simp only; linarith) i)) _) (exp_pos _)) (Gamma_pos_of_pos ha0)) _
  have hT := pos_of_lik hn (nonneg hk) ha0 top0
  have hM := sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
  have E0 := even_pos hn hT
  set E := even n fun i => clock k (r i) with hE
  -- the rate
  have hlam : lam = (∑ i, n i) * al / (∑ i, n i * clock k (r i)) := by
    by_contra hne
    set g : ℝ → ℝ := fun l => (∑ i, n i) * al * log l - l * ∑ i, n i * clock k (r i) with hg
    have gc : StrictConcaveOn ℝ (Ioi 0) g := by
      refine ⟨convex_Ioi 0, fun x hx y hy hxy a b ha' hb' hab => ?_⟩
      have h1 := strictConcaveOn_log_Ioi.2 hx hy hxy ha' hb' hab
      have h2 := mul_lt_mul_of_pos_left h1 (mul_pos hN ha0)
      simp only [hg, smul_eq_mul] at h2 ⊢; linarith
    have rel : ∀ l, 0 < l → gammaLik n (fun i => clock k (r i)) al l = exp ((∑ i, n i) * (rise al + al * log E) + g l + ((∑ i, n i) * al * (log (∑ i, n i * clock k (r i)) - log ((∑ i, n i) * al) + 1))) := fun l hl' => by
      rw [lik_eq hn hT ha0 hl', log_div (mul_pos hl' hM).ne' (mul_pos hN ha0).ne', log_mul hl'.ne' hM.ne', ← hE]
      congr 1; simp only [hg]; field_simp; ring
    have hpk : IsTopOf g (Ioi 0) lam := by
      refine ⟨hl, ?_⟩
      have h1 : Tendsto (fun l : ℝ => (k, al, l)) (𝓝 lam) (𝓝 (k, al, lam)) := (by fun_prop : Continuous fun l : ℝ => (k, al, l)).tendsto lam
      filter_upwards [h1.eventually hloc] with l h2 hl'
      have h3 := h2 hk ha hl'
      rw [htop, rel l hl', rel lam hl, exp_le_exp] at h3; linarith
    have hh := highest_of_top gc.concaveOn hpk
    have h4 := (lik_top hn hT ha0).1 lam hl |>.2 hne
    have h5 := hh.2 _ (mem_Ioi.2 (div_pos (mul_pos hN ha0) hM))
    rw [← (lik_top hn hT ha0).2, rel _ (div_pos (mul_pos hN ha0) hM), rel lam hl, exp_lt_exp] at h4
    linarith
  have topE : top = exp ((∑ i, n i) * (rise al + al * log E)) := by rw [htop, hlam]; exact (lik_top hn hT ha0).2
  -- the paths with the best rate
  have path : ∀ {ks as : ℝ → ℝ}, ContinuousAt ks 0 → ContinuousAt as 0 → ks 0 = k → as 0 = al → (∀ᶠ e in 𝓝 0, 0 ≤ ks e → as e ∈ B → (∀ i, 0 < clock (ks e) (r i)) →
      rise (as e) + as e * log (even n fun i => clock (ks e) (r i)) ≤ rise al + al * log E) := fun {ks as} c1 c2 e1 e2 => by
    have cM : ContinuousAt (fun e => ∑ i, n i * clock (ks e) (r i)) 0 := by
      unfold clock; exact tendsto_finsetSum _ fun i _ => (continuousAt_const.add (c1.mul continuousAt_const)).const_mul (n i)
    have h1 : ContinuousAt (fun e => (ks e, as e, (∑ i, n i) * as e / (∑ i, n i * clock (ks e) (r i)))) 0 :=
      c1.prodMk (c2.prodMk ((c2.const_mul _).div cM (by rw [e1]; exact hM.ne')))
    have h2 : Tendsto (fun e => (ks e, as e, (∑ i, n i) * as e / (∑ i, n i * clock (ks e) (r i)))) (𝓝 0) (𝓝 (k, al, lam)) := by
      have := h1.tendsto; rwa [e1, e2, ← hlam] at this
    filter_upwards [h2.eventually hloc] with e h3 hke hae hTe
    have hae0 : 0 < as e := hB0 hae
    have h4 := h3 hke hae (div_pos (mul_pos hN hae0) (sum_ages hn (fun i => (hTe i).le) ⟨Classical.arbitrary ι, hTe _⟩))
    rw [(lik_top hn hTe hae0).2, topE, exp_le_exp] at h4
    exact le_of_mul_le_mul_left h4 hN
  -- `k`
  have kbest := even_local hn hr hprop hk (by
    have h1 := path (ks := fun e => k + e) (as := fun _ => al) (by fun_prop) continuousAt_const (by simp) rfl
    have h2 : Tendsto (fun k' : ℝ => k' - k) (𝓝 k) (𝓝 0) := by simpa using (by fun_prop : Continuous fun k' : ℝ => k' - k).tendsto k
    filter_upwards [h2.eventually h1] with k' h3 hk'
    simp only [add_sub_cancel] at h3
    by_cases hz : ∃ i, clock k' (r i) = 0
    · rw [even_zero hn hz]; exact E0.le
    · have hT' : ∀ i, 0 < clock k' (r i) := fun i => (nonneg hk' i).lt_of_ne fun h => hz ⟨i, h.symm⟩
      have h4 := le_of_mul_le_mul_left (by linarith [h3 hk' ha hT'] : al * log (even n fun i => clock k' (r i)) ≤ al * log E) ha0
      exact (log_le_log_iff (even_pos hn hT') E0).1 h4)
  -- the shape
  have scB : StrictConcaveOn ℝ B fun a => rise a - a * (-log E) := (strict_less _).subset hB0 hB
  have abest : Highest (fun a => rise a - a * (-log E)) B al := by
    refine highest_of_top scB.concaveOn ⟨ha, ?_⟩
    have h1 := path (ks := fun _ => k) (as := fun e => al + e) continuousAt_const (by fun_prop) rfl (by simp)
    have h2 : Tendsto (fun a : ℝ => a - al) (𝓝 al) (𝓝 0) := by simpa using (by fun_prop : Continuous fun a : ℝ => a - al).tendsto al
    filter_upwards [h2.eventually h1] with a h3 ha'
    simp only [add_sub_cancel] at h3
    have := h3 hk ha' hT
    linarith
  intro k' hk' al' ha' lam' hl' hne
  have ha0' : 0 < al' := hB0 ha'
  by_cases hz : ∃ i, clock k' (r i) = 0
  · rw [lik_zero hn hz ha0']; exact top0
  have hT' : ∀ i, 0 < clock k' (r i) := fun i => (nonneg hk' i).lt_of_ne fun h => hz ⟨i, h.symm⟩
  rw [topE]
  have s1 := (lik_top hn hT' ha0').1 lam' hl'
  have s3 : rise al' + al' * log E ≤ rise al + al * log E := by have := abest.2 al' ha'; simp only at this; linarith
  by_cases hkk : k' = k
  · subst hkk
    by_cases haa : al' = al
    · subst haa
      exact s1.2 fun h => hne (by rw [h, ← hlam])
    · refine s1.1.trans_lt (exp_lt_exp.2 (mul_lt_mul_of_pos_left ?_ hN))
      have := highest_lt scB abest ha' haa
      rw [← hE]; linarith
  · refine s1.1.trans_lt (exp_lt_exp.2 (mul_lt_mul_of_pos_left ?_ hN))
    have := mul_lt_mul_of_pos_left (log_lt_log (even_pos hn hT') (kbest k' hk' hkk)) ha0'
    linarith

/-- **Theorem 5** of equivalence_ageing.rst (Gamma, failures alone; the failures use the clocks at different rates). No peak is lower than the best answer: a place near which nothing is higher is the best answer, and every other place is strictly lower. -/
theorem two_clocks_one_peak_gamma (hprop : ∃ i j, (r i).1 * (r j).2 ≠ (r j).1 * (r i).2) {x : ℝ × ℝ × ℝ} (hx : 0 ≤ x.1 ∧ 0 < x.2.1 ∧ 0 < x.2.2)
    (hloc : IsLocalMaxOn (fun y : ℝ × ℝ × ℝ => gammaLik n (fun i => clock y.1 (r i)) y.2.1 y.2.2) {y | 0 ≤ y.1 ∧ 0 < y.2.1 ∧ 0 < y.2.2} x) :
    ∀ y : ℝ × ℝ × ℝ, 0 ≤ y.1 → 0 < y.2.1 → 0 < y.2.2 → y ≠ x → gammaLik n (fun i => clock y.1 (r i)) y.2.1 y.2.2 < gammaLik n (fun i => clock x.1 (r i)) x.2.1 x.2.2 := by
  obtain ⟨k, al, lam⟩ := x
  have h1 : ∀ᶠ y in 𝓝 (k, al, lam), y ∈ {y : ℝ × ℝ × ℝ | 0 ≤ y.1 ∧ 0 < y.2.1 ∧ 0 < y.2.2} → gammaLik n (fun i => clock y.1 (r i)) y.2.1 y.2.2 ≤ gammaLik n (fun i => clock k (r i)) al lam :=
    eventually_nhdsWithin_iff.1 hloc
  have h2 := local_is_best hn hr hprop (convex_Ioi 0) subset_rfl hx.1 (mem_Ioi.2 hx.2.1) hx.2.2 (by filter_upwards [h1] with y hy a b c using hy ⟨a, b, c⟩)
  rintro ⟨k', al', lam'⟩ a b c hne
  exact h2 k' a al' b lam' c hne

/-- **Theorem 5** of equivalence_ageing.rst, its first statement. The best `k` of a Gamma is that of the Exponential, the Gamma of the shape 1; there is one such `k` at most. The other way too: the best `k` of the Exponential is that of a best Gamma, if the failures do not all have one age at it. -/
theorem two_clocks_same_clock_gamma (hprop : ∃ i j, (r i).1 * (r j).2 ≠ (r j).1 * (r i).2) :
    let ExpBest : ℝ → Prop := fun k => ∃ lam, 0 < lam ∧ ∀ k', 0 ≤ k' → ∀ lam', 0 < lam' → gammaLik n (fun i => clock k' (r i)) 1 lam' ≤ gammaLik n (fun i => clock k (r i)) 1 lam
    (∀ k al lam, GammaBest n r k al lam → ExpBest k) ∧ (∀ k k', 0 ≤ k → 0 ≤ k' → ExpBest k → ExpBest k' → k = k') ∧
      ∀ k, 0 ≤ k → ExpBest k → (∃ i j, clock k (r i) ≠ clock k (r j)) → ∃ al lam, GammaBest n r k al lam := by
  intro ExpBest
  have hN := weight_pos hn
  have nonneg : ∀ {k}, 0 ≤ k → ∀ i, 0 ≤ clock k (r i) := fun hk i => add_nonneg (hr i).1 (mul_nonneg hk (hr i).2.1)
  have half : ∀ i, 0 < clock 1 (r i) := fun i => by have := (hr i).2.2; unfold clock; linarith
  -- a best answer has the least `D`
  have least : ∀ {k al lam : ℝ}, 0 ≤ k → 0 < al → 0 < lam → (∀ k', 0 ≤ k' → ∀ lam', 0 < lam' → gammaLik n (fun i => clock k' (r i)) al lam' ≤ gammaLik n (fun i => clock k (r i)) al lam) →
      (∀ i, 0 < clock k (r i)) ∧ ∀ k', 0 ≤ k' → (even n fun i => clock k' (r i)) ≤ even n fun i => clock k (r i) := fun {k al lam} hk ha hl h => by
    have h1 := h 1 zero_le_one _ (div_pos (mul_pos hN ha) (sum_ages hn (fun i => (half i).le) ⟨Classical.arbitrary ι, half _⟩))
    rw [(lik_top hn half ha).2] at h1
    have hT := pos_of_lik hn (nonneg hk) ha ((exp_pos _).trans_le h1)
    refine ⟨hT, fun k' hk' => ?_⟩
    by_cases hz : ∃ i, clock k' (r i) = 0
    · rw [even_zero hn hz]; exact (even_pos hn hT).le
    · have hT' : ∀ i, 0 < clock k' (r i) := fun i => (nonneg hk' i).lt_of_ne fun h => hz ⟨i, h.symm⟩
      have h2 := h k' hk' _ (div_pos (mul_pos hN ha) (sum_ages hn (fun i => (hT' i).le) ⟨Classical.arbitrary ι, hT' _⟩))
      rw [(lik_top hn hT' ha).2] at h2
      have h3 := le_of_mul_le_mul_left (exp_le_exp.1 (h2.trans ((lik_top hn hT ha).1 lam hl).1)) hN
      exact (log_le_log_iff (even_pos hn hT') (even_pos hn hT)).1 (le_of_mul_le_mul_left (by linarith) ha)
  -- and with the least `D` a shape that is the best for it gives a best answer
  have back : ∀ {k al : ℝ}, 0 ≤ k → 0 < al → (∀ i, 0 < clock k (r i)) → (∀ k', 0 ≤ k' → (even n fun i => clock k' (r i)) ≤ even n fun i => clock k (r i)) → ∀ al', 0 < al' →
      rise al' + al' * log (even n fun i => clock k (r i)) ≤ rise al + al * log (even n fun i => clock k (r i)) → ∀ k', 0 ≤ k' → ∀ lam', 0 < lam' →
        gammaLik n (fun i => clock k' (r i)) al' lam' ≤ gammaLik n (fun i => clock k (r i)) al ((∑ i, n i) * al / (∑ i, n i * clock k (r i))) := fun {k al} hk ha hT hle al' ha' hal k' hk' lam' hl' => by
    rw [(lik_top hn hT ha).2]
    by_cases hz : ∃ i, clock k' (r i) = 0
    · rw [lik_zero hn hz ha']; exact (exp_pos _).le
    · have hT' : ∀ i, 0 < clock k' (r i) := fun i => (nonneg hk' i).lt_of_ne fun h => hz ⟨i, h.symm⟩
      refine ((lik_top hn hT' ha').1 lam' hl').1.trans (exp_le_exp.2 (mul_le_mul_of_nonneg_left ?_ hN.le))
      have := mul_le_mul_of_nonneg_left (log_le_log (even_pos hn hT') (hle k' hk')) ha'.le
      linarith
  refine ⟨fun k al lam h => ?_, fun k k' hk hk' h h' => ?_, fun k hk h hd => ?_⟩
  · obtain ⟨hk, ha, hl, hb⟩ := h
    obtain ⟨hT, hle⟩ := least hk ha hl fun k' hk' lam' hl' => hb k' hk' al ha lam' hl'
    exact ⟨_, div_pos (mul_pos hN one_pos) (sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩), back hk one_pos hT hle 1 one_pos le_rfl⟩
  · obtain ⟨lam, hl, hb⟩ := h
    obtain ⟨lam', hl', hb'⟩ := h'
    obtain ⟨hT, hle⟩ := least hk one_pos hl hb
    obtain ⟨hT', hle'⟩ := least hk' one_pos hl' hb'
    by_contra hne
    exact absurd (hle' k hk) (not_le.2 (even_local hn hr hprop hk (Eventually.of_forall fun k'' h => hle k'' h) k' hk' (Ne.symm hne)))
  · obtain ⟨lam, hl, hb⟩ := h
    obtain ⟨hT, hle⟩ := least hk one_pos hl hb
    obtain ⟨al, ha, hbest⟩ := best_shape (d := -log (even n fun i => clock k (r i))) (by have := log_neg (even_pos hn hT) (even_lt hn hT hd); linarith)
    refine ⟨al, _, hk, ha, div_pos (mul_pos hN ha) (sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩), fun k' hk' al' ha' lam' hl' => back hk ha hT hle al' ha' ?_ k' hk' lam' hl'⟩
    have := hbest al' ha'; linarith

end Clocks

end Surpyval.EquivalenceGamma

#print axioms Surpyval.EquivalenceGamma.two_clocks_best_iff_gamma
#print axioms Surpyval.EquivalenceGamma.two_clocks_one_peak_gamma
#print axioms Surpyval.EquivalenceGamma.two_clocks_same_clock_gamma
