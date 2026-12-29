import SurpyvalProofs.RepairRows

/-!
# Imperfect repair: when there is a best answer (`docs/proofs/repair.rst`)

`best_on`: on any closed and bounded set `K` of repairs the Weibull likelihood has a highest point if no failure is tied, the
covariates do not separate, and one age explains the data at no `q` of `K`. With `K = [0, 1]` this is the harder half of
Theorem 3. The other half, and what Theorems 3, 4, 5 and 18 share, is in `no_best_of_separates`, `no_ceiling_of_tied` and
`no_ceiling_of_oneAge`.
-/

open Finset Real

namespace Surpyval.RepairBest

open RepairAges RepairRows Rows

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p}

/-! ## How far the coefficients can go -/

/-- What says that `θ` is felt: the size of `η` at the failures, and what of it is above 0 at any row. -/
noncomputable def felt (S : Rows ι p) (θ : ℝ × (Fin p → ℝ)) : ℝ :=
  ∑ r, ((if S.fail r then |eta S θ r| else 0) + max (eta S θ r) 0)

lemma felt_term_nonneg (θ : ℝ × (Fin p → ℝ)) (r : ι) : 0 ≤ (if S.fail r then |eta S θ r| else 0) + max (eta S θ r) 0 :=
  add_nonneg (by split_ifs <;> simp) (le_max_right _ _)

lemma felt_nonneg (θ : ℝ × (Fin p → ℝ)) : 0 ≤ felt S θ := sum_nonneg fun r _ => felt_term_nonneg θ r

lemma felt_smul {c : ℝ} (hc : 0 ≤ c) (θ : ℝ × (Fin p → ℝ)) : felt S (c • θ) = c * felt S θ := by
  rw [felt, felt, mul_sum]
  refine sum_congr rfl fun r _ => ?_
  rw [eta_smul, mul_add, mul_max_of_nonneg _ _ hc, mul_zero, abs_mul, abs_of_nonneg hc]
  split_ifs <;> simp

lemma felt_pos (h : S.Legal) (hs : ¬S.Separates) {θ : ℝ × (Fin p → ℝ)} (h0 : θ ≠ 0) : 0 < felt S θ := by
  refine lt_of_le_of_ne (sum_nonneg fun r _ => felt_term_nonneg θ r) fun e => ?_
  have each := (sum_eq_zero_iff_of_nonneg fun r _ => felt_term_nonneg (S := S) θ r).1 e.symm
  have le0 : ∀ r, eta S θ r ≤ 0 := fun r => by
    have h1 := each r (mem_univ r)
    have h2 : 0 ≤ (if S.fail r then |eta S θ r| else 0) := by split_ifs <;> simp
    linarith [le_max_left (eta S θ r) 0]
  refine h0 (h.rank θ fun r => ?_)
  by_contra hr
  refine hs ⟨θ, fun r hf => ?_, le0, r, lt_of_le_of_ne (le0 r) hr⟩
  have h1 := each r (mem_univ r)
  rw [ite_eq_left hf] at h1
  have h2 := le_max_right (eta S θ r) 0
  exact abs_nonpos_iff.1 (by linarith)

/-- **The part of the proofs of Theorems 3 to 5 and 12 that is about the covariates**: if they do not separate, far out some row
feels it. -/
theorem exists_felt (h : S.Legal) (hs : ¬S.Separates) : ∃ κ > 0, ∀ θ, κ * ‖θ‖ ≤ felt S θ := by
  have hc : Continuous fun θ => felt S θ := by
    unfold felt
    refine continuous_finsetSum _ fun r _ => ?_
    split_ifs <;> fun_prop
  rcases (Metric.sphere (0 : ℝ × (Fin p → ℝ)) 1).eq_empty_or_nonempty with he | hne
  · refine ⟨1, one_pos, fun θ => ?_⟩
    rcases eq_or_ne θ 0 with rfl | h0
    · rw [norm_zero, mul_zero]; exact felt_nonneg 0
    · exact absurd (show ‖θ‖⁻¹ • θ ∈ Metric.sphere (0 : ℝ × (Fin p → ℝ)) 1 by simp [norm_smul, h0]) (he ▸ Set.notMem_empty _)
  · obtain ⟨e, he, hmin⟩ := (isCompact_sphere _ _).exists_isMinOn hne hc.continuousOn
    have e0 : e ≠ 0 := fun e0 => by simp [e0] at he
    refine ⟨felt S e, felt_pos h hs e0, fun θ => ?_⟩
    rcases eq_or_ne θ 0 with rfl | h0
    · rw [norm_zero, mul_zero]; exact felt_nonneg 0
    · have h1 : felt S e ≤ felt S (‖θ‖⁻¹ • θ) := hmin (by simp [norm_smul, h0])
      rw [felt_smul (by positivity)] at h1
      have := norm_pos_iff.2 h0
      calc felt S e * ‖θ‖ ≤ ‖θ‖⁻¹ * felt S θ * ‖θ‖ := by gcongr
        _ = felt S θ := by field_simp

/-- Bounds on `η` are a bound on the coefficients. -/
lemma norm_le_of_eta (h : S.Legal) (hs : ¬S.Separates) : ∃ C > 0, ∀ θ A, 0 ≤ A → (∀ r, S.fail r = true → -A ≤ eta S θ r) →
    (∀ r, eta S θ r ≤ A) → ‖θ‖ ≤ C * A := by
  obtain ⟨κ, hκ, hb⟩ := exists_felt h hs
  refine ⟨2 * Fintype.card ι / κ + 1, by positivity, fun θ A hA h1 h2 => ?_⟩
  have h3 : felt S θ ≤ ∑ _r : ι, 2 * A := by
    refine sum_le_sum fun r _ => ?_
    have := max_le (h2 r) hA
    by_cases hf : S.fail r = true
    · rw [ite_eq_left hf]; linarith [abs_le.2 ⟨h1 r hf, h2 r⟩]
    · rw [ite_eq_right hf]; linarith
  rw [sum_const, card_univ, nsmul_eq_mul] at h3
  have h4 : ‖θ‖ ≤ (Fintype.card ι * (2 * A)) / κ := by
    rw [le_div_iff₀ hκ]; linarith [hb θ]
  calc ‖θ‖ ≤ _ := h4
    _ = 2 * Fintype.card ι / κ * A := by ring
    _ ≤ _ := by linarith [add_mul (2 * (Fintype.card ι : ℝ) / κ) 1 A]

/-! ## One row -/

/-- `s - j e ^ s` is highest at `s = -log j`. -/
lemma sub_mul_exp_le {j : ℝ} (hj : 0 < j) (s : ℝ) : s - j * exp s ≤ -log j - 1 := by
  have := add_one_le_exp (s + log j)
  rw [exp_add, exp_log hj] at this
  linarith

lemma neg_mul_exp_le {j : ℝ} (hj : 0 < j) (s : ℝ) : -(j * exp s) ≤ -s + (-log j - 1) := by linarith [sub_mul_exp_le hj s]

lemma two_sub_mul_exp_le {j : ℝ} (hj : 0 < j) (s : ℝ) : s - j * exp s ≤ -s + 2 * (-log (j / 2) - 1) := by
  have := sub_mul_exp_le (half_pos hj) s
  linarith

/-- What the row `r` adds. -/
noncomputable def term (S : Rows ι p) (q b : ℝ) (θ : ℝ × (Fin p → ℝ)) (r : ι) : ℝ :=
  (if S.fail r then eta S θ r + (b - 1) * log (S.u r q) else 0) - exp (eta S θ r) * S.J r q b

lemma logLik_eq (q b : ℝ) (θ : ℝ × (Fin p → ℝ)) : S.logLik q b θ = ∑ r, term S q b θ r := by
  simp only [Rows.logLik, term, sum_sub_distrib]

/-- If every term is at most `C`, a sum above `M` leaves each term above some number. -/
lemma term_ge {f : ι → ℝ} {C M : ℝ} (hC : 0 ≤ C) (h : ∀ r, f r ≤ C) (hM : M ≤ ∑ r, f r) (r : ι) :
    M - Fintype.card ι * C ≤ f r := by
  classical
  rw [← add_sum_erase _ _ (mem_univ r)] at hM
  have h1 : ∑ i ∈ univ.erase r, f i ≤ Fintype.card ι * C := by
    refine (sum_le_card_nsmul _ _ C fun i _ => h i).trans ?_
    rw [nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast card_le_univ _) hC
  linarith

/-! ## A bound on the ages -/

lemma exists_age_bound (h : S.Legal) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q) :
    ∃ U ≥ 1, ∀ q ∈ K, ∀ r, S.u r q ≤ U := by
  have : ∀ r, ∃ U, ∀ q ∈ K, S.u r q ≤ U := fun r => by
    obtain ⟨U, hU⟩ := (hK.image (h.continuous_u r)).bddAbove
    exact ⟨U, fun q hq => hU (Set.mem_image_of_mem _ hq)⟩
  choose U hU using this
  refine ⟨1 + ∑ r, |U r|, by linarith [sum_nonneg fun r (_ : r ∈ univ) => abs_nonneg (U r)], fun q hq r => ?_⟩
  have := single_le_sum (f := fun r => |U r|) (fun r _ => abs_nonneg (U r)) (mem_univ r)
  linarith [hU r q hq, le_abs_self (U r)]

/-- Without ties the logs of the ages at the end of the rows are bounded. -/
lemma exists_log_bound (h : S.Legal) (ht : ¬S.Tied) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q) :
    ∃ U ≥ 0, ∀ q ∈ K, ∀ r, |log (S.u r q)| ≤ U := by
  have : ∀ r, ∃ U, ∀ q ∈ K, |log (S.u r q)| ≤ U := fun r => by
    have hc : ContinuousOn (fun q => |log (S.u r q)|) K := fun q hq =>
      (((h.continuous_u r).continuousAt.log (h.u_pos (h.x_pos ht r) (hK0 q hq)).ne').abs).continuousWithinAt
    obtain ⟨U, hU⟩ := (hK.image_of_continuousOn hc).bddAbove
    exact ⟨U, fun q hq => hU (Set.mem_image_of_mem _ hq)⟩
  choose U hU using this
  refine ⟨∑ r, |U r|, sum_nonneg fun r _ => abs_nonneg (U r), fun q hq r => ?_⟩
  have := single_le_sum (f := fun r => |U r|) (fun r _ => abs_nonneg (U r)) (mem_univ r)
  exact (hU r q hq).trans ((le_abs_self (U r)).trans this)

/-! ## A small shape -/

/-- The number of failures. -/
def fails (S : Rows ι p) : ℕ := #{r | S.fail r = true}

lemma fails_pos (h : S.Legal) : 0 < fails S := by
  obtain ⟨r, hr⟩ := h.some_fail
  exact card_pos.2 ⟨r, by simp [hr]⟩

lemma sum_fail_const (c : ℝ) : (∑ r, if S.fail r then c else 0) = fails S * c := by
  rw [← sum_filter, sum_const, nsmul_eq_mul, fails]

/-- The first gap of an item weighs on each of its failures. -/
lemma sum_share_le (h : S.Legal) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) (θ : ℝ × (Fin p → ℝ)) :
    (∑ r, if S.fail r then S.J (S.first r) q b / Fintype.card ι * exp (eta S θ r) else 0) ≤
      ∑ r, exp (eta S θ r) * S.J r q b := by
  set T := ∑ r, exp (eta S θ r) * S.J r q b
  have t0 : ∀ r, 0 ≤ exp (eta S θ r) * S.J r q b := fun r => mul_nonneg (exp_pos _).le (h.J_nonneg r hq hb)
  have hT : 0 ≤ T := sum_nonneg fun r _ => t0 r
  obtain ⟨r₀, -⟩ := h.some_fail
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.2 ⟨r₀⟩
  calc _ ≤ ∑ _r : ι, T / Fintype.card ι := by
        refine sum_le_sum fun r _ => ?_
        split_ifs
        · have h1 := single_le_sum (f := fun r => exp (eta S θ r) * S.J r q b) (fun r _ => t0 r) (mem_univ (S.first r))
          simp only [h.eta_first] at h1
          rw [div_mul_eq_mul_div, mul_comm]
          gcongr
        · positivity
    _ = T := by rw [sum_const, card_univ, nsmul_eq_mul]; field_simp

/-- **Theorems 3 to 5 of repair.rst, a shape next to 0**: the likelihood is at most `N log b` and a number that holds for all. -/
lemma small_shape (h : S.Legal) (ht : ¬S.Tied) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q) :
    ∃ C, ∀ q ∈ K, ∀ b, 0 < b → b ≤ 1 → ∀ θ, S.logLik q b θ ≤ fails S * log b + C := by
  obtain ⟨U, hU0, hU⟩ := exists_log_bound h ht hK hK0
  obtain ⟨r₀, -⟩ := h.some_fail
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.2 ⟨r₀⟩
  obtain ⟨m, hm0, hm⟩ : ∃ m > 0, ∀ r, m ≤ min 1 (S.x (S.first r)) := by
    have : Nonempty ι := ⟨r₀⟩
    obtain ⟨r, hr⟩ := Finite.exists_min fun r => min 1 (S.x (S.first r))
    exact ⟨_, lt_min one_pos (h.first_pos r), hr⟩
  refine ⟨fails S * (-log (m / Fintype.card ι) - 1 + U), fun q hq b hb hb1 θ => ?_⟩
  have key : S.logLik q b θ ≤ ∑ r, if S.fail r then log b + (-log (m / Fintype.card ι) - 1 + U) else 0 := by
    calc S.logLik q b θ ≤ (∑ r, if S.fail r then eta S θ r + (b - 1) * log (S.u r q) else 0) -
          ∑ r, if S.fail r then S.J (S.first r) q b / Fintype.card ι * exp (eta S θ r) else 0 :=
          sub_le_sub_left (sum_share_le h (hK0 q hq) hb θ) _
      _ ≤ _ := by
        rw [← sum_sub_distrib]
        refine sum_le_sum fun r _ => ?_
        by_cases hf : S.fail r = true
        · rw [ite_eq_left hf, ite_eq_left hf, ite_eq_left hf]
          have hx := h.first_pos r
          have h1 : m / b ≤ S.J (S.first r) q b := by
            rw [h.J_first r q hb]
            gcongr
            refine (hm r).trans ?_
            rcases le_total 1 (S.x (S.first r)) with h1 | h1
            · exact (min_le_left _ _).trans (one_le_rpow h1 hb.le)
            · calc _ ≤ S.x (S.first r) := min_le_right _ _
                _ = S.x (S.first r) ^ (1 : ℝ) := (rpow_one _).symm
                _ ≤ _ := rpow_le_rpow_of_exponent_ge hx h1 hb1
          have hj : 0 < m / b / Fintype.card ι := by positivity
          have h2 := sub_mul_exp_le hj (eta S θ r)
          have h3 : log (m / b / Fintype.card ι) = log (m / Fintype.card ι) - log b := by
            rw [div_right_comm, log_div (by positivity) hb.ne']
          have h4 : m / b / Fintype.card ι * exp (eta S θ r) ≤ S.J (S.first r) q b / Fintype.card ι * exp (eta S θ r) := by
            gcongr
          have h5 : (b - 1) * log (S.u r q) ≤ U := by
            have h6 := hU q hq r
            calc (b - 1) * log (S.u r q) ≤ |(b - 1) * log (S.u r q)| := le_abs_self _
              _ = |b - 1| * |log (S.u r q)| := abs_mul _ _
              _ ≤ 1 * U := mul_le_mul (abs_le.2 ⟨by linarith, by linarith⟩) h6 (abs_nonneg _) zero_le_one
              _ = U := one_mul U
          rw [h3] at h2
          linarith
        · rw [ite_eq_right hf, ite_eq_right hf, ite_eq_right hf, sub_zero]
  rw [sum_fail_const] at key
  linarith

/-! ## A shape in the middle -/

/-- **Theorems 3 to 5 of repair.rst, a shape in the middle**: where the rows' integrals have a floor and the failures' own logs a
ceiling, a likelihood above `M` keeps the coefficients bounded. The integrals are asked of the rows that are not tied. -/
lemma middle_shape (h : S.Legal) (hs : ¬S.Separates) {Q : Set (ℝ × ℝ)} (hQ : ∀ P ∈ Q, 0 ≤ P.1 ∧ 0 < P.2) {j₀ C₀ : ℝ} (hj : 0 < j₀)
    (hJ : ∀ P ∈ Q, ∀ r, 0 < S.x r → j₀ ≤ S.J r P.1 P.2)
    (hC : ∀ P ∈ Q, ∀ r, S.fail r = true → (P.2 - 1) * log (S.u r P.1) ≤ C₀) (M : ℝ) :
    ∃ R, ∀ P ∈ Q, ∀ θ, M ≤ S.logLik P.1 P.2 θ → ‖θ‖ ≤ R := by
  obtain ⟨C₁, hC1, hn⟩ := norm_le_of_eta h hs
  obtain ⟨r₀, -⟩ := h.some_fail
  have hc : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.2 ⟨r₀⟩
  -- half of what an item's first row takes off is shared among its failures, and half stays
  set j := j₀ / (2 * Fintype.card ι)
  have hj' : 0 < j := by positivity
  set D := |C₀| + |(-log j - 1)| + 2 * |(-log (j / 2) - 1)| + |(-log (j₀ / 2) - 1)|
  have hD : 0 ≤ D := by positivity
  set A := Fintype.card ι * D + D + |M|
  refine ⟨C₁ * A, fun P hP θ hM => hn θ A (by positivity) ?_ ?_⟩
  all_goals
    obtain ⟨q, b⟩ := P
    obtain ⟨hq, hb⟩ := hQ _ hP
    simp only at hq hb hM
    set f : ι → ℝ := fun r => (if S.fail r then eta S θ r + (b - 1) * log (S.u r q) - j * exp (eta S θ r) else 0) -
      1 / 2 * (exp (eta S θ r) * S.J r q b) with hf
    have hle : M ≤ ∑ r, f r := by
      refine hM.trans ?_
      have h1 := sum_share_le h hq hb θ
      have h2 : ∑ r, (if S.fail r then j * exp (eta S θ r) else 0) ≤ 1 / 2 * ∑ r, exp (eta S θ r) * S.J r q b := by
        refine le_trans ?_ (mul_le_mul_of_nonneg_left h1 (by norm_num))
        rw [mul_sum]
        refine sum_le_sum fun r _ => ?_
        by_cases hfr : S.fail r = true
        · rw [ite_eq_left hfr, ite_eq_left hfr]
          have := hJ _ hP (S.first r) (h.first_pos r)
          simp only at this
          calc j * exp (eta S θ r) = 1 / 2 * (j₀ / Fintype.card ι * exp (eta S θ r)) := by simp only [j]; field_simp
            _ ≤ _ := by gcongr
        · rw [ite_eq_right hfr, ite_eq_right hfr, mul_zero]
      have h3 : ∑ r, f r = (∑ r, if S.fail r then eta S θ r + (b - 1) * log (S.u r q) else 0) -
          ∑ r, (if S.fail r then j * exp (eta S θ r) else 0) - 1 / 2 * ∑ r, exp (eta S θ r) * S.J r q b := by
        rw [mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]
        refine sum_congr rfl fun r _ => ?_
        simp only [hf]
        split_ifs <;> ring
      rw [h3, Rows.logLik]
      linarith
    have t0 : ∀ r, 0 ≤ exp (eta S θ r) * S.J r q b := fun r => mul_nonneg (exp_pos _).le (h.J_nonneg r hq hb)
    have hup : ∀ r, f r ≤ D := fun r => by
      simp only [hf]
      by_cases hfr : S.fail r = true
      · rw [ite_eq_left hfr]
        have h1 := hC _ hP r hfr
        simp only at h1
        have h2 := sub_mul_exp_le hj' (eta S θ r)
        linarith [t0 r, le_abs_self C₀, le_abs_self (-log j - 1), abs_nonneg (-log (j / 2) - 1), abs_nonneg (-log (j₀ / 2) - 1)]
      · rw [ite_eq_right hfr]; linarith [t0 r]
    have hlow := term_ge hD hup hle
  · intro r hfr
    have h1 := hlow r
    simp only [hf, ite_eq_left hfr] at h1
    have h2 := hC _ hP r hfr
    simp only at h2
    have h3 : 0 < j * exp (eta S θ r) := mul_pos hj' (exp_pos _)
    have : C₀ ≤ D := (le_abs_self C₀).trans (by simp only [D]; linarith [abs_nonneg (-log j - 1), abs_nonneg (-log (j / 2) - 1), abs_nonneg (-log (j₀ / 2) - 1)])
    simp only [A]
    linarith [t0 r, neg_abs_le M, hD]
  · intro r
    have h1 := hlow r
    by_cases hfr : S.fail r = true
    · simp only [hf, ite_eq_left hfr] at h1
      have h2 := hC _ hP r hfr
      simp only at h2
      have h3 := two_sub_mul_exp_le hj' (eta S θ r)
      have : C₀ + 2 * (-log (j / 2) - 1) ≤ D := by
        simp only [D]
        linarith [le_abs_self C₀, abs_nonneg (-log j - 1), le_abs_self (-log (j / 2) - 1), abs_nonneg (-log (j₀ / 2) - 1)]
      simp only [A]
      linarith [t0 r, neg_abs_le M, hD]
    · simp only [hf, ite_eq_right hfr] at h1
      have h2 := hJ _ hP r (h.running r (by simpa using hfr))
      simp only at h2
      have h3 : j₀ / 2 * exp (eta S θ r) ≤ 1 / 2 * (exp (eta S θ r) * S.J r q b) := by
        have := mul_le_mul_of_nonneg_left h2 (exp_pos (eta S θ r)).le
        linarith
      have h4 := neg_mul_exp_le (half_pos hj) (eta S θ r)
      have : -log (j₀ / 2) - 1 ≤ D := by
        simp only [D]
        linarith [abs_nonneg C₀, abs_nonneg (-log j - 1), abs_nonneg (-log (j / 2) - 1), le_abs_self (-log (j₀ / 2) - 1)]
      simp only [A]
      linarith [neg_abs_le M, hD]

end Surpyval.RepairBest
