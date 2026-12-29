import SurpyvalProofs.GrowthMusa

/-!
# Growth models: two best curves

Theorem 4 of `docs/proofs/growth.rst`. `n₁` events are counted from 1 to 3 in a system watched over just that time, and `n₂` from 0 to 5 in a system watched from 0 to 5. `P` depends on the shape through `q`, the rise of the curve from 1 to 3 over that from 0 to 5, and is highest where `q = n₁ / n₂`. The page has the limits of `q` at the two ends; here it is below `n₁ / n₂` at a shape on each side.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthTwo

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthMusa

/-- The data. -/
noncomputable def pair (n₁ n₂ : ℝ) : History Empty Bool Bool where
  x := Empty.elim
  w := Empty.elim
  l b := if b then 1 else 0
  r b := if b then 3 else 5
  n b := if b then n₁ else n₂
  a b := if b then 1 else 0
  e b := if b then 3 else 5

lemma pair_legal {n₁ n₂ : ℝ} (h1 : 0 < n₁) (h2 : 0 < n₂) : (pair n₁ n₂).Legal where
  w_pos i := i.elim
  n_pos b := by cases b <;> simpa [pair]
  l_nonneg b := by cases b <;> simp [pair]
  l_lt b := by cases b <;> norm_num [pair]
  a_nonneg b := by cases b <;> simp [pair]
  a_lt b := by cases b <;> norm_num [pair]
  x_in i := i.elim
  k_in b := ⟨b, le_rfl, le_rfl⟩
  some_event := ⟨Sum.inr true⟩

/-- `P` in `q`. -/
noncomputable def inQ (n₁ n₂ q : ℝ) : ℝ := n₁ * log q - (n₁ + n₂) * log (1 + q)

lemma pair_profile {n₁ n₂ : ℝ} {g : ℝ → ℝ} (p1 : 0 < ∫ t in (1:ℝ)..3, g t) (p2 : 0 < ∫ t in (0:ℝ)..5, g t) : profile (pair n₁ n₂) g = inQ n₁ n₂ ((∫ t in (1:ℝ)..3, g t) / ∫ t in (0:ℝ)..5, g t) := by
  have eN : (pair n₁ n₂).N = n₁ + n₂ := by unfold History.N; simp [pair]
  have eG : (pair n₁ n₂).G g = (∫ t in (1:ℝ)..3, g t) + ∫ t in (0:ℝ)..5, g t := by unfold History.G; simp [pair]
  unfold profile inQ
  rw [eN, eG]
  have : (∫ t in (1:ℝ)..3, g t) + (∫ t in (0:ℝ)..5, g t) = (∫ t in (0:ℝ)..5, g t) * (1 + (∫ t in (1:ℝ)..3, g t) / ∫ t in (0:ℝ)..5, g t) := by field_simp; ring
  rw [this, log_mul p2.ne' (by positivity), log_div p1.ne' p2.ne']
  simp only [Finset.univ_eq_empty, Finset.sum_empty, Fintype.sum_bool]
  simp only [pair, ite_true, Bool.false_eq_true, ite_false]; ring

/-- It is highest at `n₁ / n₂`, and there only. -/
lemma inQ_top {n₁ n₂ : ℝ} (h1 : 0 < n₁) (h2 : 0 < n₂) {q : ℝ} (hq : 0 < q) : inQ n₁ n₂ q ≤ inQ n₁ n₂ (n₁ / n₂) ∧ (q ≠ n₁ / n₂ → inQ n₁ n₂ q < inQ n₁ n₂ (n₁ / n₂)) := by
  have N : 0 < n₁ + n₂ := by linarith
  -- weights `p` and `1 - p`
  have p1 : 0 < q * (n₁ + n₂) / (n₁ * (1 + q)) := by positivity
  have p2 : 0 < (n₁ + n₂) / (n₂ * (1 + q)) := by positivity
  have k1 := log_le_sub_one_of_pos p1
  have k2 := log_le_sub_one_of_pos p2
  have q1 : 0 < 1 + q := by linarith
  have e1 : log (q * (n₁ + n₂) / (n₁ * (1 + q))) = log q + log (n₁ + n₂) - log n₁ - log (1 + q) := by
    rw [log_div (by positivity) (by positivity), log_mul hq.ne' N.ne', log_mul h1.ne' q1.ne']; ring
  have e2 : log ((n₁ + n₂) / (n₂ * (1 + q))) = log (n₁ + n₂) - log n₂ - log (1 + q) := by
    rw [log_div N.ne' (by positivity), log_mul h2.ne' q1.ne']; ring
  have e3 : inQ n₁ n₂ q - inQ n₁ n₂ (n₁ / n₂) = n₁ * log (q * (n₁ + n₂) / (n₁ * (1 + q))) + n₂ * log ((n₁ + n₂) / (n₂ * (1 + q))) := by
    have : 1 + n₁ / n₂ = (n₁ + n₂) / n₂ := by field_simp; ring
    unfold inQ; rw [e1, e2, this, log_div h1.ne' h2.ne', log_div N.ne' h2.ne']; ring
  have e4 : n₁ * (q * (n₁ + n₂) / (n₁ * (1 + q)) - 1) + n₂ * ((n₁ + n₂) / (n₂ * (1 + q)) - 1) = 0 := by field_simp; ring
  refine ⟨by nlinarith, fun hne => ?_⟩
  have ne1 : q * (n₁ + n₂) / (n₁ * (1 + q)) ≠ 1 := fun e => hne (by rw [div_eq_one_iff_eq (by positivity)] at e; rw [eq_div_iff h2.ne']; linarith)
  have k1 := log_lt_sub_one_of_pos p1 ne1
  nlinarith

/-- Two shapes at which `q` is `ρ`, from three. -/
lemma two_shapes {q : ℝ → ℝ} {S : Set ℝ} (hS : Convex ℝ S) (hc : ContinuousOn q S) {s0 s1 s2 ρ : ℝ} (h0 : s0 ∈ S) (h2 : s2 ∈ S) (l01 : s0 < s1) (l12 : s1 < s2) (q0 : q s0 < ρ) (q1 : ρ < q s1) (q2 : q s2 < ρ) : ∃ t ∈ S, ∃ t' ∈ S, t ≠ t' ∧ q t = ρ ∧ q t' = ρ := by
  have sub : Icc s0 s2 ⊆ S := hS.ordConnected.out h0 h2
  obtain ⟨t, ht, et⟩ := intermediate_value_Ioo l01.le (hc.mono ((Icc_subset_Icc_right l12.le).trans sub)) ⟨q0, q1⟩
  obtain ⟨t', ht', et'⟩ := intermediate_value_Ioo' l12.le (hc.mono ((Icc_subset_Icc_left l01.le).trans sub)) ⟨q2, q1⟩
  exact ⟨t, sub ⟨ht.1.le, (ht.2.trans l12).le⟩, t', sub ⟨(l01.trans ht'.1).le, ht'.2.le⟩, (ht.2.trans ht'.1).ne, et, et'⟩

/-- `q` for the models of the table. -/
noncomputable def qK (K : Kind) (s : ℝ) : ℝ := (∫ t in (1:ℝ)..3, K.rate s t) / ∫ t in (0:ℝ)..5, K.rate s t

variable {K : Kind} {s : ℝ}

lemma t13 : Times 1 3 := ⟨by norm_num, by norm_num⟩
lemma t05 : Times 0 5 := ⟨le_rfl, by norm_num⟩

lemma cell_pos {l r : ℝ} (h : Times l r) (hs : s ∈ K.shapes) : 0 < ∫ t in l..r, K.rate s t := by
  rw [rate_span h (Or.inl hs)]; exact it_pos (Tm_ne h) (dm_of h (Or.inl hs))

lemma qK_cont : ContinuousOn (qK K) K.shapes := by
  have c : ∀ {l r : ℝ}, Times l r → ContinuousOn (fun s => ∫ t in l..r, K.rate s t) K.shapes := fun {l r} h => by
    refine ContinuousOn.congr (f := it (fun z => z) (Tm K l r)) (fun s hs => ?_) fun s hs => rate_span h (Or.inl hs)
    exact (ProbabilityTheory.hasDerivAt_mgf (dm_of h (Or.inl hs))).continuousAt.continuousWithinAt
  exact (c t13).div (c t05) fun s hs => (cell_pos t05 hs).ne'

/-- **Theorem 4** of growth.rst for the models of the table: if `q` is above `n₁ / n₂` at a shape and below it at one on each side, two curves with different shapes are both best. -/
theorem growth_two_best {n₁ n₂ : ℝ} (h1 : 0 < n₁) (h2 : 0 < n₂) {s0 s1 s2 : ℝ} (h0 : s0 ∈ K.shapes) (h2' : s2 ∈ K.shapes) (l01 : s0 < s1) (l12 : s1 < s2) (q0 : qK K s0 < n₁ / n₂) (q1 : n₁ / n₂ < qK K s1) (q2 : qK K s2 < n₁ / n₂) :
    ∃ A s A' s', s ≠ s' ∧ BestCurve K (pair n₁ n₂) A s ∧ BestCurve K (pair n₁ n₂) A' s' ∧ ∀ A'' s'', 0 < A'' → s'' ∈ K.shapes → qK K s'' ≠ n₁ / n₂ → curveLik K (pair n₁ n₂) A'' s'' < curveLik K (pair n₁ n₂) A s := by
  have h := pair_legal h1 h2
  have ht : Timed K (pair n₁ n₂) := fun i => i.elim
  obtain ⟨t, m, t', m', ne, e, e'⟩ := two_shapes shapes_convex qK_cont h0 h2' l01 l12 q0 q1 q2
  have form : ∀ s ∈ K.shapes, prof K (pair n₁ n₂) s = inQ n₁ n₂ (qK K s) := fun s hs => by
    have a := (profile_eq h ht (Or.inl hs)).1
    rw [pair_profile (cell_pos t13 hs) (cell_pos t05 hs)] at a
    rw [Finset.univ_eq_empty, Finset.sum_empty, zero_add] at a; exact a.symm
  have qp : ∀ s ∈ K.shapes, 0 < qK K s := fun s hs => div_pos (cell_pos t13 hs) (cell_pos t05 hs)
  have b : ∀ t ∈ K.shapes, qK K t = n₁ / n₂ → BestCurve K (pair n₁ n₂) (bestScale K (pair n₁ n₂) t) t := fun t m e => (growth_best_iff h ht).2 ⟨m, rfl, fun s hs => by rw [form s hs, form t m, e]; exact (inQ_top h1 h2 (qp s hs)).1⟩
  refine ⟨_, t, _, t', ne, b t m e, b t' m' e', fun A s hA hs hq => ?_⟩
  have a1 := curve_le h ht hA (Or.inl hs)
  have a2 := curve_top h ht (Or.inl m)
  unfold curveLik
  rw [a2, form t m, e]
  rw [form s hs] at a1
  linarith [(inQ_top h1 h2 (qp s hs)).2 hq]

/-! ## The seven models -/

lemma qK_exp {K : Kind} {b y : ℝ} (h0 : 0 < y) (h1 : y < 1) (rt : ∀ t, K.rate b t = exp (log y * t)) : qK K b = (y - y ^ 3) / (1 - y ^ 5) := by
  have ly : log y ≠ 0 := (log_neg h0 h1).ne
  have c : ∀ l r : ℝ, ∫ t in l..r, exp (log y * t) = (y ^ r - y ^ l) / log y := fun l r => by
    have d : ∀ t ∈ uIcc l r, HasDerivAt (fun t => exp (log y * t) / log y) (exp (log y * t)) t := fun t _ => by
      refine ((((hasDerivAt_id t).const_mul (log y)).exp).div_const (log y)).congr_deriv ?_
      simp only [id]; field_simp
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _), rpow_def_of_pos h0, rpow_def_of_pos h0]; ring
  unfold qK
  simp only [rt]
  rw [c, c]
  have e3 : y ^ (3 : ℝ) = y ^ 3 := by exact_mod_cast rpow_natCast y 3
  have e5 : y ^ (5 : ℝ) = y ^ 5 := by exact_mod_cast rpow_natCast y 5
  have p5 : y ^ 5 < 1 := pow_lt_one₀ h0.le h1 (by norm_num)
  rw [e3, e5, rpow_one, rpow_zero]
  have : 1 - y ^ 5 ≠ 0 := by linarith
  have : y ^ 5 - 1 ≠ 0 := by linarith
  field_simp; ring

/-- **Theorem 4** of growth.rst, `GoelOkumoto`: 21 and 50 events. -/
theorem goel_two_best : ∃ A s A' s', s ≠ s' ∧ BestCurve .goel (pair 21 50) A s ∧ BestCurve .goel (pair 21 50) A' s' := by
  have q := fun {y : ℝ} (h0 : 0 < y) (h1 : y < 1) => qK_exp (K := .goel) (b := -log y) h0 h1 fun t => by simp [Kind.rate, Kind.h, Kind.z]
  obtain ⟨A, s, A', s', a, b, c, -⟩ := growth_two_best (K := .goel) (n₁ := 21) (n₂ := 50) (by norm_num) (by norm_num) (s0 := -log (99 / 100)) (s1 := -log (3 / 4)) (s2 := -log (1 / 10))
    (neg_pos.2 (log_neg (by norm_num) (by norm_num))) (neg_pos.2 (log_neg (by norm_num) (by norm_num))) (neg_lt_neg (log_lt_log (by norm_num) (by norm_num))) (neg_lt_neg (log_lt_log (by norm_num) (by norm_num)))
    (by rw [q (by norm_num) (by norm_num)]; norm_num) (by rw [q (by norm_num) (by norm_num)]; norm_num) (by rw [q (by norm_num) (by norm_num)]; norm_num)
  exact ⟨A, s, A', s', a, b, c⟩

/-- **Theorem 4** of growth.rst, `CoxLewis`: 21 and 50 events. -/
theorem cox_two_best : ∃ A s A' s', s ≠ s' ∧ BestCurve .cox (pair 21 50) A s ∧ BestCurve .cox (pair 21 50) A' s' := by
  have q := fun {y : ℝ} (h0 : 0 < y) (h1 : y < 1) => qK_exp (K := .cox) (b := log y) h0 h1 fun t => by simp [Kind.rate, Kind.h, Kind.z]
  obtain ⟨A, s, A', s', a, b, c, -⟩ := growth_two_best (K := .cox) (n₁ := 21) (n₂ := 50) (by norm_num) (by norm_num) (s0 := log (1 / 10)) (s1 := log (3 / 4)) (s2 := log (99 / 100))
    trivial trivial (log_lt_log (by norm_num) (by norm_num)) (log_lt_log (by norm_num) (by norm_num))
    (by rw [q (by norm_num) (by norm_num)]; norm_num) (by rw [q (by norm_num) (by norm_num)]; norm_num) (by rw [q (by norm_num) (by norm_num)]; norm_num)
  exact ⟨A, s, A', s', a, b, c⟩

/-- **Theorem 4** of growth.rst, `RayleighDefects`: 4 and 9 events. -/
theorem rayleigh_two_best : ∃ A s A' s', s ≠ s' ∧ BestCurve .rayleigh (pair 4 9) A s ∧ BestCurve .rayleigh (pair 4 9) A' s' := by
  have q : ∀ {y : ℝ}, 0 < y → y < 1 → qK .rayleigh (-2 * log y) = (y - y ^ 9) / (1 - y ^ 25) := fun {y} h0 h1 => by
    have ly : log y ≠ 0 := (log_neg h0 h1).ne
    have cg : Continuous (Kind.rayleigh.rate (-2 * log y)) := by
      unfold Kind.rate; simp only [Kind.h, Kind.z]; fun_prop
    have c : ∀ l r : ℝ, ∫ t in l..r, Kind.rayleigh.rate (-2 * log y) t = (y ^ (r ^ 2) - y ^ (l ^ 2)) / (2 * log y) := fun l r => by
      have d : ∀ t ∈ uIcc l r, HasDerivAt (fun t => exp (log y * t ^ 2) / (2 * log y)) (Kind.rayleigh.rate (-2 * log y) t) t := fun t _ => by
        refine ((((hasDerivAt_pow 2 t).const_mul (log y)).exp).div_const (2 * log y)).congr_deriv ?_
        have : -2 * log y * (-t ^ 2 / 2) = log y * t ^ 2 := by ring
        simp only [Kind.rate, Kind.h, Kind.z]; rw [this]; push_cast; field_simp
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (cg.intervalIntegrable _ _), rpow_def_of_pos h0, rpow_def_of_pos h0]; ring
    have e9 : y ^ (9 : ℝ) = y ^ 9 := by exact_mod_cast rpow_natCast y 9
    have e25 : y ^ (25 : ℝ) = y ^ 25 := by exact_mod_cast rpow_natCast y 25
    have p : y ^ 25 < 1 := pow_lt_one₀ h0.le h1 (by norm_num)
    unfold qK; rw [c, c]
    norm_num
    have : 1 - y ^ 25 ≠ 0 := by linarith
    have : y ^ 25 - 1 ≠ 0 := by linarith
    field_simp; ring
  have m : ∀ {y : ℝ}, 0 < y → y < 1 → 0 < -2 * log y := fun h0 h1 => by have := log_neg h0 h1; linarith
  have l : ∀ {y y' : ℝ}, 0 < y → y < y' → -2 * log y' < -2 * log y := fun h0 h1 => by have := log_lt_log h0 h1; linarith
  obtain ⟨A, s, A', s', a, b, c, -⟩ := growth_two_best (K := .rayleigh) (n₁ := 4) (n₂ := 9) (by norm_num) (by norm_num) (s0 := -2 * log (99 / 100)) (s1 := -2 * log (9 / 10)) (s2 := -2 * log (1 / 10))
    (m (by norm_num) (by norm_num)) (m (by norm_num) (by norm_num)) (l (by norm_num) (by norm_num)) (l (by norm_num) (by norm_num))
    (by rw [q (by norm_num) (by norm_num)]; norm_num) (by rw [q (by norm_num) (by norm_num)]; norm_num) (by rw [q (by norm_num) (by norm_num)]; norm_num)
  exact ⟨A, s, A', s', a, b, c⟩

/-- **Theorem 4** of growth.rst, `CrowAMSAA` and `Duane`: 3 and 8 events. -/
theorem power_two_best : ∃ A s A' s', s ≠ s' ∧ BestCurve .power (pair 3 8) A s ∧ BestCurve .power (pair 3 8) A' s' := by
  have q : ∀ {s : ℝ}, 0 < s → qK .power s = (3 ^ s - 1) / 5 ^ s := fun {s} hs => by
    have c : ∀ l r : ℝ, 0 ≤ l → l ≤ r → ∫ t in l..r, Kind.power.rate s t = (r ^ s - l ^ s) / s := fun l r hl hr => by
      have e1 : ∫ t in l..r, Kind.power.rate s t = ∫ t in l..r, t ^ (s - 1) := by
        rw [intervalIntegral.integral_of_le hr, intervalIntegral.integral_of_le hr]
        refine setIntegral_congr_fun measurableSet_Ioc fun t ht => ?_
        have ht : 0 < t := hl.trans_lt ht.1
        show 1 / t * exp (s * log t) = _
        rw [mul_comm s, ← rpow_def_of_pos ht, rpow_sub_one ht.ne']; field_simp
      rw [e1, integral_rpow (Or.inl (by linarith)), show s - 1 + 1 = s by ring]
    unfold qK
    rw [c 1 3 (by norm_num) (by norm_num), c 0 5 le_rfl (by norm_num), one_rpow, zero_rpow hs.ne', sub_zero]
    have := (rpow_pos_of_pos (show (0:ℝ) < 5 by norm_num) s).ne'
    field_simp
  have s3 : √3 < 1.7321 := by rw [sqrt_lt' (by norm_num)]; norm_num
  have s5 : 2.236 < √5 := lt_sqrt_of_sq_lt (by norm_num)
  obtain ⟨A, s, A', s', a, b, c, -⟩ := growth_two_best (K := .power) (n₁ := 3) (n₂ := 8) (by norm_num) (by norm_num) (s0 := 1 / 2) (s1 := 1) (s2 := 2)
    (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 2 by norm_num) (by norm_num) (by norm_num)
    (by rw [q (by norm_num), ← sqrt_eq_rpow, ← sqrt_eq_rpow, div_lt_div_iff₀ (by positivity) (by norm_num)]; norm_num at s3 s5 ⊢; linarith)
    (by rw [q (by norm_num), rpow_one, rpow_one]; norm_num) (by rw [q (by norm_num), rpow_two, rpow_two]; norm_num)
  exact ⟨A, s, A', s', a, b, c⟩

/-- **Theorem 4** of growth.rst, `YamadaDelayedS`: 4 and 9 events. -/
theorem yamada_two_best : ∃ A s A' s', s ≠ s' ∧ BestCurve .yamada (pair 4 9) A s ∧ BestCurve .yamada (pair 4 9) A' s' := by
  have q : ∀ {b : ℝ}, 0 < b → qK .yamada b = ((1 + b) * exp (-b) - (1 + 3 * b) * exp (-b) ^ 3) / (1 - (1 + 5 * b) * exp (-b) ^ 5) ∧ 0 < 1 - (1 + 5 * b) * exp (-b) ^ 5 := fun {b} hb => by
    have cg : Continuous (Kind.yamada.rate b) := by
      unfold Kind.rate; simp only [Kind.h, Kind.z]; fun_prop
    have c : ∀ l r : ℝ, ∫ t in l..r, Kind.yamada.rate b t = ((1 + b * l) * exp (-b * l) - (1 + b * r) * exp (-b * r)) / b ^ 2 := fun l r => by
      have d : ∀ t ∈ uIcc l r, HasDerivAt (fun t => -((1 + b * t) * exp (-b * t)) / b ^ 2) (Kind.yamada.rate b t) t := fun t _ => by
        refine ((((((hasDerivAt_id t).const_mul b).const_add 1).mul (((hasDerivAt_id t).const_mul (-b)).exp)).neg).div_const (b ^ 2)).congr_deriv ?_
        have : b * -t = -b * t := by ring
        simp only [Kind.rate, Kind.h, Kind.z, id]; rw [this]; field_simp; ring
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (cg.intervalIntegrable _ _)]; ring
    have p := cell_pos (K := .yamada) (s := b) t05 hb
    have e3 : exp (-b) ^ 3 = exp (-b * 3) := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have e5 : exp (-b) ^ 5 = exp (-b * 5) := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    rw [c] at p
    rw [e3, e5]
    have p' : 0 < 1 - (1 + 5 * b) * exp (-b * 5) := by
      have := (div_pos_iff_of_pos_right (by positivity : 0 < b ^ 2)).1 p
      simp only [mul_zero, add_zero, exp_zero, mul_one] at this
      linarith
    refine ⟨?_, p'⟩
    unfold qK; rw [c, c]
    simp only [mul_zero, add_zero, exp_zero, mul_one]
    rw [div_div_div_cancel_right₀ (by positivity)]
    ring_nf
  -- the numbers
  have e1 := exp_one_gt_d9
  have e2 := exp_one_lt_d9
  obtain ⟨A, s, A', s', a, b, c, -⟩ := growth_two_best (K := .yamada) (n₁ := 4) (n₂ := 9) (by norm_num) (by norm_num) (s0 := 1 / 10) (s1 := 1) (s2 := 10)
    (show (0:ℝ) < 1 / 10 by norm_num) (show (0:ℝ) < 10 by norm_num) (by norm_num) (by norm_num)
    (by
      obtain ⟨e, p⟩ := q (show (0:ℝ) < 1 / 10 by norm_num)
      rw [e, div_lt_div_iff₀ p (by norm_num)]
      have b1 := Real.exp_bound (x := -(1 / 10)) (by norm_num) (n := 6) (by norm_num)
      norm_num [Finset.sum_range_succ, Nat.factorial, abs_le] at b1
      set y := exp (-(1 / 10)) with hy
      have y1 : 0.904837 < y := by norm_num at b1 ⊢; linarith [b1.1]
      have y2 : y < 0.904838 := by norm_num at b1 ⊢; linarith [b1.2]
      have y3 := pow_le_pow_left₀ (by norm_num) y1.le 3
      have y5 := pow_le_pow_left₀ (by linarith) y2.le 5
      norm_num at y3 y5 y2 ⊢
      linarith)
    (by
      obtain ⟨e, p⟩ := q (show (0:ℝ) < 1 by norm_num)
      rw [e, div_lt_div_iff₀ (by norm_num) p, exp_neg]
      set y := (exp 1)⁻¹ with hy
      have y1 : 0.36787 < y := by rw [hy, lt_inv_comm₀ (by norm_num) (exp_pos 1)]; norm_num at e2 ⊢; linarith
      have y2 : y < 0.36788 := by rw [hy, inv_lt_comm₀ (exp_pos 1) (by norm_num)]; norm_num at e1 ⊢; linarith
      have y3 := pow_le_pow_left₀ (by linarith) y2.le 3
      have y5 := pow_le_pow_left₀ (by norm_num) y1.le 5
      norm_num at y3 y5 y1 ⊢
      linarith)
    (by
      obtain ⟨e, p⟩ := q (show (0:ℝ) < 10 by norm_num)
      rw [e, div_lt_div_iff₀ p (by norm_num)]
      set y := exp (-10) with hy
      have y0 : 0 < y := exp_pos _
      have y2 : y < 1 / 1000 := by
        have : exp (-10) = (exp 1)⁻¹ ^ 10 := by rw [← exp_neg, ← exp_natCast_mul]; norm_num
        rw [hy, this, inv_pow, inv_lt_comm₀ (by positivity) (by norm_num)]
        have := pow_lt_pow_left₀ (show (2:ℝ) < exp 1 by norm_num at e1; linarith) (by norm_num) (show 10 ≠ 0 by norm_num)
        norm_num at this ⊢; linarith
      have y5 := pow_le_pow_left₀ y0.le y2.le 5
      have y3 := pow_pos y0 3
      norm_num at y5 y2 ⊢
      linarith)
  exact ⟨A, s, A', s', a, b, c⟩

set_option maxRecDepth 4000 in
/-- The ratio of two logs beside 41 / 100, by whole powers. -/
lemma hundred {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (lb : 0 < log b) : (a ^ 100 < b ^ 41 → log a / log b < 41 / 100) ∧ (b ^ 41 < a ^ 100 → 41 / 100 < log a / log b) := by
  have ea : log (a ^ 100) = 100 * log a := by rw [log_pow]; norm_num
  have eb : log (b ^ 41) = 41 * log b := by rw [log_pow]; norm_num
  have pa := pow_pos ha 100
  have pb := pow_pos hb 41
  generalize a ^ 100 = a' at *
  generalize b ^ 41 = b' at *
  constructor <;> intro h
  · have := log_lt_log pa h
    rw [div_lt_div_iff₀ lb (by norm_num)]; linarith
  · have := log_lt_log pb h
    rw [div_lt_div_iff₀ (by norm_num) lb]; linarith

/-- **Theorem 4** of growth.rst, `MusaOkumoto`: 41 and 100 events. -/
theorem musa_two_best : ∃ A s A' s', s ≠ s' ∧ BestMusa (pair 41 100) A s ∧ BestMusa (pair 41 100) A' s' := by
  have h := pair_legal (n₁ := 41) (n₂ := 100) (by norm_num) (by norm_num)
  set q : ℝ → ℝ := fun s => log ((1 + s * 3) / (1 + s * 1)) / log ((1 + s * 5) / (1 + s * 0)) with hq
  have p : ∀ s, 0 < s → 0 < log ((1 + s * 3) / (1 + s * 1)) ∧ 0 < log ((1 + s * 5) / (1 + s * 0)) := fun s hs => ⟨log_pos (by rw [lt_div_iff₀ (by positivity)]; linarith), log_pos (by rw [lt_div_iff₀ (by positivity)]; linarith)⟩
  have form : ∀ s, 0 < s → profile (pair 41 100) (musa s) = inQ 41 100 (q s) := fun s hs => by
    have e1 := int_musa (l := 1) (r := 3) hs (by norm_num) (by norm_num)
    have e2 := int_musa (l := 0) (r := 5) hs le_rfl (by norm_num)
    obtain ⟨p1, p2⟩ := p s hs
    rw [pair_profile (by rw [e1]; exact div_pos p1 hs) (by rw [e2]; exact div_pos p2 hs), e1, e2, div_div_div_cancel_right₀ hs.ne']
  have cont : ContinuousOn q (Ioi 0) := fun s hs => by
    have hs : 0 < s := hs
    obtain ⟨p1, p2⟩ := p s hs
    refine ContinuousAt.continuousWithinAt ?_
    have a : ∀ r : ℝ, ContinuousAt (fun s : ℝ => 1 + s * r) s := fun r => by fun_prop
    have n1 : 1 + s * 1 ≠ 0 := by linarith
    have n0 : 1 + s * 0 ≠ 0 := by simp
    have c1 : ContinuousAt (fun s : ℝ => (1 + s * 3) / (1 + s * 1)) s := (a 3).div (a 1) n1
    have c2 : ContinuousAt (fun s : ℝ => (1 + s * 5) / (1 + s * 0)) s := (a 5).div (a 0) n0
    exact (c1.log (by positivity)).div (c2.log (by positivity)) p2.ne'
  have key : ∀ s : ℝ, 0 < s → (((1 + s * 3) / (1 + s * 1)) ^ 100 < ((1 + s * 5) / (1 + s * 0)) ^ 41 → q s < 41 / 100) ∧ (((1 + s * 5) / (1 + s * 0)) ^ 41 < ((1 + s * 3) / (1 + s * 1)) ^ 100 → 41 / 100 < q s) := fun s hs => by
    have a0 : 0 < (1 + s * 3) / (1 + s * 1) := div_pos (by linarith) (by linarith)
    have b0 : 0 < (1 + s * 5) / (1 + s * 0) := div_pos (by linarith) (by linarith)
    have l0 := (p s hs).2
    have e : q s = log ((1 + s * 3) / (1 + s * 1)) / log ((1 + s * 5) / (1 + s * 0)) := rfl
    rw [e]
    generalize (1 + s * 3) / (1 + s * 1) = a at *
    generalize (1 + s * 5) / (1 + s * 0) = b at *
    exact hundred a0 b0 l0
  obtain ⟨t, m, t', m', ne, e, e'⟩ := two_shapes (convex_Ioi 0) cont (s0 := 1 / 100) (s1 := 1 / 5) (s2 := 100) (ρ := 41 / 100) (show (0:ℝ) < 1 / 100 by norm_num) (show (0:ℝ) < 100 by norm_num) (by norm_num) (by norm_num)
    ((key _ (by norm_num)).1 (by norm_num)) ((key _ (by norm_num)).2 (by norm_num)) ((key _ (by norm_num)).1 (by norm_num))
  have b : ∀ t : ℝ, 0 < t → q t = 41 / 100 → BestMusa (pair 41 100) ((pair 41 100).N / (pair 41 100).G (musa t)) t := fun t m e => (best_musa_iff h).2 ⟨m, rfl, fun s hs => by
    rw [form s hs, form t m, e]; exact (inQ_top (by norm_num) (by norm_num) (div_pos (p s hs).1 (p s hs).2)).1⟩
  exact ⟨_, t, _, t', ne, b t m e, b t' m' e'⟩

end Surpyval.GrowthTwo

#print axioms Surpyval.GrowthTwo.goel_two_best
#print axioms Surpyval.GrowthTwo.cox_two_best
#print axioms Surpyval.GrowthTwo.rayleigh_two_best
#print axioms Surpyval.GrowthTwo.power_two_best
#print axioms Surpyval.GrowthTwo.yamada_two_best
#print axioms Surpyval.GrowthTwo.musa_two_best
