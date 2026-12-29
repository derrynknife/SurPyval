import SurpyvalProofs.CountsTwoStagesPeak
import SurpyvalProofs.CountsTwoStagesBest

/-!
# Two stages can have more than one peak

**Theorem 12** of `docs/proofs/counts.rst`, for failures at known ages. `meanAge` is their mean, `varAge` their variance, divided by their number.

* `equal_stages_stay`: at equal stages the slope in the share of the rates is 0, for any rows.
* `equal_stages_flat`: at two equal stages with the rate 2 over the mean both slopes are 0, for any data.
* `equal_stages_peak`: they are a peak if the variance is below half the square of the mean; `equal_stages_no_peak`: not even a top if it is above.
* `two_peaks`: seven failures at 1 and eleven at 11: the equal stages are a peak, and the best law is another, and higher.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsTwoPeaks

open CountsStages CountsStagesExist CountsTwoStages CountsTwoStagesPeak CountsTwoStagesBest

variable {rows : List LifeRow}

/-! ## `swell` next to `c = 0` -/

lemma swell_hasSum (c z : ℝ) : HasSum (fun n : ℕ => z * ((c * z) ^ 2) ^ n / (2 * n + 1).factorial) (swell c z) := by
  unfold swell; split_ifs with h
  · have := hasSum_single (f := fun n : ℕ => z * ((c * z) ^ 2) ^ n / (2 * n + 1).factorial) 0 fun n hn => by simp [h, hn]
    simpa using this
  · refine ((hasSum_sinh (c * z)).div_const c).congr_fun fun n => ?_
    have : ((2 * n + 1).factorial : ℝ) ≠ 0 := by positivity
    rw [show (c * z) ^ (2 * n + 1) = ((c * z) ^ 2) ^ n * (c * z) by rw [pow_succ, pow_mul]]; field_simp

lemma factorial_six (n : ℕ) : 6 ^ n * n.factorial ≤ (2 * n + 1).factorial := by
  induction n with
  | zero => simp
  | succ n ih =>
    have e : (2 * (n + 1) + 1).factorial = (2 * n + 3) * ((2 * n + 2) * (2 * n + 1).factorial) := by
      rw [show 2 * (n + 1) + 1 = (2 * n + 1 + 1) + 1 by ring, Nat.factorial_succ, Nat.factorial_succ]
    rw [e, Nat.factorial_succ, pow_succ]
    calc 6 ^ n * 6 * ((n + 1) * n.factorial) = 6 * (n + 1) * (6 ^ n * n.factorial) := by ring
      _ ≤ (2 * n + 3) * (2 * n + 2) * (2 * n + 1).factorial := Nat.mul_le_mul (by nlinarith) ih
      _ = _ := by ring

lemma swell_upper (c : ℝ) {z : ℝ} (hz : 0 < z) : swell c z ≤ z * exp ((c * z) ^ 2 / 6) := by
  have h := (NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℝ) ((c * z) ^ 2 / 6)).mul_left z
  rw [← congr_fun Real.exp_eq_exp_ℝ] at h
  refine hasSum_le (fun n => ?_) (swell_hasSum c z) h
  rw [mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hz.le
  rw [div_pow, div_div]
  refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
  exact_mod_cast factorial_six n

lemma swell_lower (c : ℝ) {z : ℝ} (hz : 0 < z) : z * (1 + (c * z) ^ 2 / 6) ≤ swell c z := by
  have := sum_le_hasSum (Finset.range 2) (fun n _ => by positivity) (swell_hasSum c z)
  refine le_trans (le_of_eq ?_) this
  rw [Finset.sum_range_succ, Finset.sum_range_one]; norm_num [Nat.factorial]; ring

/-! ## The data -/

/-- Every row is a failure at a known age. -/
def Ages (rows : List LifeRow) : Prop := ∀ r ∈ rows, ∃ x n, r = .seen x n

/-- The age of a failure. -/
def age : LifeRow → ℝ
  | .seen x _ => x
  | _ => 0

/-- The sum of `n g(x)`. -/
noncomputable def adds (rows : List LifeRow) (g : ℝ → ℝ) : ℝ := (rows.map fun r => r.weight * g (age r)).sum

/-- The number of failures. -/
noncomputable def number (rows : List LifeRow) : ℝ := adds rows fun _ => 1

/-- Their mean age. -/
noncomputable def meanAge (rows : List LifeRow) : ℝ := adds rows (fun x => x) / number rows

/-- The variance of the ages, divided by their number. -/
noncomputable def varAge (rows : List LifeRow) : ℝ := adds rows (fun x => (x - meanAge rows) ^ 2) / number rows

lemma adds_add (f g : ℝ → ℝ) : adds rows (fun x => f x + g x) = adds rows f + adds rows g := by
  unfold adds
  induction rows with
  | nil => simp
  | cons r k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

lemma adds_mul (a : ℝ) (g : ℝ → ℝ) : adds rows (fun x => a * g x) = a * adds rows g := by
  unfold adds
  induction rows with
  | nil => simp
  | cons r k ih => simp only [List.map_cons, List.sum_cons, ih]; ring

lemma adds_le (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) {f g : ℝ → ℝ} (h : ∀ x, 0 < x → f x ≤ g x) : adds rows f ≤ adds rows g :=
  List.sum_le_sum fun r m => mul_le_mul_of_nonneg_left (h _ (by obtain ⟨x, n, rfl⟩ := ha r m; exact (hr _ m).1)) (Legal.weight_pos (hr r m)).le

lemma adds_congr (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) {f g : ℝ → ℝ} (h : ∀ x, 0 < x → f x = g x) : adds rows f = adds rows g :=
  le_antisymm (adds_le hr ha fun x hx => (h x hx).le) (adds_le hr ha fun x hx => (h x hx).ge)

lemma adds_deriv {G : ℝ → ℝ → ℝ} {d : ℝ → ℝ} {t : ℝ} (h : ∀ x, HasDerivAt (fun t => G t x) (d x) t) : HasDerivAt (fun t => adds rows (G t)) (adds rows d) t := by
  unfold adds
  induction rows with
  | nil => simpa using hasDerivAt_const t (0:ℝ)
  | cons r k ih => simp only [List.map_cons, List.sum_cons]; exact ((h (age r)).const_mul r.weight).add ih

lemma number_pos (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) (hne : rows ≠ []) : 0 < number rows ∧ 0 < adds rows fun x => x := by
  constructor
  · refine List.sum_pos _ ?_ (by simpa using hne)
    simpa using fun r m => Legal.weight_pos (hr r m)
  · refine List.sum_pos _ ?_ (by simpa using hne)
    simp only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
    intro r m
    obtain ⟨x, n, rfl⟩ := ha r m
    exact mul_pos (hr _ m).2 (hr _ m).1

lemma squares_eq (h : 0 < number rows) : adds rows (fun x => x ^ 2) = number rows * (varAge rows + meanAge rows ^ 2) := by
  have h1 : adds rows (fun x => (x - meanAge rows) ^ 2) = number rows * varAge rows := by unfold varAge; field_simp
  have h2 : adds rows (fun x => x) = number rows * meanAge rows := by unfold meanAge; field_simp
  have e : (fun x : ℝ => (x - meanAge rows) ^ 2) = fun x => x ^ 2 + (-(2 * meanAge rows) * x + meanAge rows ^ 2 * 1) := by ext x; ring
  rw [e, adds_add, adds_add, adds_mul, adds_mul, h2] at h1
  have h3 : adds rows (fun _ => 1) = number rows := rfl
  rw [h3] at h1; linarith

/-- The log-likelihood of two stages. -/
lemma log_two (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) {u c : ℝ} (hu : 0 < u) (h0 : -1 < c) (h1 : c < 1) :
    0 < stageLik rows (pair u c) ∧ log (stageLik rows (pair u c)) = adds rows fun x => log (u * (1 - c ^ 2) * exp (-(u * x)) * swell c (u * x)) := by
  have h := two_lik h0 h1 hr (log u)
  rw [exp_log hu] at h
  refine ⟨h.1, h.2.trans ?_⟩
  unfold logTwo adds
  congr 1
  refine List.map_congr_left fun r m => ?_
  obtain ⟨x, n, rfl⟩ := ha r m
  rw [exp_log hu]
  simp only [LifeRow.weight, LifeRow.chance, age, two_density hu h0 h1 (hr _ m).1]

lemma log_term {u c x : ℝ} (hu : 0 < u) (h0 : -1 < c) (h1 : c < 1) (hx : 0 < x) : log (u * (1 - c ^ 2) * exp (-(u * x)) * swell c (u * x)) = log u + log (1 - c ^ 2) + -u * x + log (swell c (u * x)) := by
  have a : 0 < 1 - c ^ 2 := by nlinarith
  have b := swell_pos c (mul_pos hu hx)
  rw [log_mul (by positivity) b.ne', log_mul (by positivity) (exp_pos _).ne', log_mul hu.ne' a.ne', log_exp]; ring

/-- Two equal stages. -/
lemma log_equal (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) {u : ℝ} (hu : 0 < u) : log (stageLik rows (pair u 0)) = 2 * log u * number rows + (-u * adds rows (fun x => x) + adds rows log) := by
  rw [(log_two hr ha hu (by norm_num) one_pos).2, number, ← adds_mul, ← adds_mul, ← adds_add, ← adds_add]
  refine adds_congr hr ha fun x hx => ?_
  rw [log_term hu (by norm_num) one_pos hx]
  simp only [swell, ite_true]
  rw [log_mul hu.ne' hx.ne']; simp; ring

/-- The rate of the equal stages. -/
noncomputable def rate (rows : List LifeRow) : ℝ := 2 / meanAge rows

lemma rate_eq (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) (hne : rows ≠ []) : 0 < meanAge rows ∧ 0 < rate rows ∧ rate rows * adds rows (fun x => x) = 2 * number rows := by
  obtain ⟨a, b⟩ := number_pos hr ha hne
  have m : 0 < meanAge rows := div_pos b a
  refine ⟨m, div_pos two_pos m, ?_⟩
  unfold rate meanAge; field_simp

/-- After Theorem 12 of counts.rst: the law with `-c` is that with `c`, so at equal stages the slope in `c` is 0 at every `u`, and a climb from there never leaves them. -/
theorem equal_stages_stay (hr : ∀ r ∈ rows, r.Legal) {u : ℝ} (hu : 0 < u) : (∀ c, -1 < c → c < 1 → stageLik rows (pair u (-c)) = stageLik rows (pair u c)) ∧ deriv (fun c => log (stageLik rows (pair u c))) 0 = 0 := by
  have even : ∀ c, -1 < c → c < 1 → stageLik rows (pair u (-c)) = stageLik rows (pair u c) := fun c h0 h1 => by
    have sw : ∀ z, swell (-c) z = swell c z := fun z => by
      unfold swell
      by_cases h : c = 0
      · simp [h]
      · simp only [neg_eq_zero, h, ite_false, neg_mul, sinh_neg]; field_simp
    have F : ∀ x, failBy (fun i => (pair u (-c) i)⁻¹) x = failBy (fun i => (pair u c i)⁻¹) x := fun x => by
      rcases le_or_gt x 0 with h | h
      · simp [failBy, not_lt.2 h]
      · rw [two_failBy hu (by linarith) (by linarith) h, two_failBy hu h0 h1 h, outlive, outlive, sw, neg_mul, cosh_neg]
    unfold stageLik meanLik lifeLik
    congr 1
    refine List.map_congr_left fun r m => ?_
    have h := hr r m
    cases r with
    | seen x n => simp only [LifeRow.chance]; rw [two_density hu (by linarith) (by linarith) h.1, two_density hu h0 h1 h.1, sw, neg_sq]
    | between l r n => simp only [LifeRow.chance, F]
    | after l n => simp only [LifeRow.chance, F]
  refine ⟨even, ?_⟩
  set g := fun c => log (stageLik rows (pair u c)) with hg
  have e : (fun c => g (-c)) =ᶠ[𝓝 0] g := by
    filter_upwards [Ioo_mem_nhds (show (-1:ℝ) < 0 by norm_num) one_pos] with c hc
    simp only [hg, even c hc.1 hc.2]
  have h1 := e.deriv_eq
  rw [deriv_comp_neg, neg_zero] at h1
  linarith

/-- **Theorem 12** of counts.rst, first. Two equal stages with the rate 2 over the mean age are a point at which both slopes are 0, for any failures at known ages. -/
theorem equal_stages_flat (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) (hne : rows ≠ []) :
    HasDerivAt (fun u => log (stageLik rows (pair u 0))) 0 (rate rows) ∧ HasDerivAt (fun c => log (stageLik rows (pair (rate rows) c))) 0 0 := by
  obtain ⟨m0, u0, eT⟩ := rate_eq hr ha hne
  set u := rate rows with hu
  constructor
  · have d := ((((hasDerivAt_log u0.ne').const_mul 2).mul_const (number rows)).add (((hasDerivAt_neg u).mul_const (adds rows fun x => x)).add_const (adds rows log)))
    refine (d.congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [lt_mem_nhds u0] with v hv
      exact log_equal hr ha hv
    · have : 2 * u⁻¹ * number rows = adds rows fun x => x := by field_simp; linarith
      rw [this]; ring
  · -- it differs from its value at 0 by at most a multiple of `c ^ 2`
    rw [hasDerivAt_iff_isLittleO]
    have near : ∀ᶠ c in 𝓝 (0:ℝ), c ∈ Ioo (-(1 / 2) : ℝ) (1 / 2) := Ioo_mem_nhds (by norm_num) (by norm_num)
    have big : (fun c => log (stageLik rows (pair u c)) - log (stageLik rows (pair u 0)) - (c - 0) • (0:ℝ)) =O[𝓝 0] fun c : ℝ => c ^ 2 := by
      refine Asymptotics.IsBigO.of_bound (2 * number rows + u ^ 2 / 6 * adds rows fun x => x ^ 2) (near.mono fun c hc => ?_)
      have c0 : -1 < c := by linarith [hc.1]
      have c1 : c < 1 := by linarith [hc.2]
      have c2 : c ^ 2 ≤ 1 / 4 := by nlinarith [hc.1, hc.2]
      have s : 0 < 1 - c ^ 2 := by linarith
      have e0 : ∀ x, 0 < x → log (u * (1 - 0 ^ 2) * exp (-(u * x)) * swell 0 (u * x)) = log u + -u * x + log (u * x) := fun x hx => by
        rw [log_term u0 (by norm_num) one_pos hx]; simp [swell]
      rw [smul_zero, sub_zero, (log_two hr ha u0 c0 c1).2, (log_two hr ha u0 (by norm_num) one_pos).2]
      have up : adds rows (fun x => log (u * (1 - c ^ 2) * exp (-(u * x)) * swell c (u * x))) ≤ adds rows (fun x => log (u * (1 - 0 ^ 2) * exp (-(u * x)) * swell 0 (u * x))) + c ^ 2 * (u ^ 2 / 6 * adds rows fun x => x ^ 2) := by
        rw [← adds_mul, ← adds_mul, ← adds_add]
        refine adds_le hr ha fun x hx => ?_
        have hz := mul_pos u0 hx
        rw [log_term u0 c0 c1 hx, e0 x hx]
        have a := log_le_log (swell_pos c hz) (swell_upper c hz)
        rw [log_mul hz.ne' (exp_pos _).ne', log_exp] at a
        have b := log_nonpos s.le (by linarith [sq_nonneg c])
        have : (c * (u * x)) ^ 2 / 6 = c ^ 2 * (u ^ 2 / 6 * x ^ 2) := by ring
        linarith
      have down : adds rows (fun x => log (u * (1 - 0 ^ 2) * exp (-(u * x)) * swell 0 (u * x))) + -(c ^ 2) * (2 * number rows) ≤ adds rows (fun x => log (u * (1 - c ^ 2) * exp (-(u * x)) * swell c (u * x))) := by
        rw [number, ← adds_mul, ← adds_mul, ← adds_add]
        refine adds_le hr ha fun x hx => ?_
        have hz := mul_pos u0 hx
        rw [log_term u0 c0 c1 hx, e0 x hx]
        have a := log_le_log hz (le_trans (by nlinarith [mul_nonneg hz.le (sq_nonneg (c * (u * x)))]) (swell_lower c hz))
        have b := one_sub_inv_le_log_of_pos s
        have : -(c ^ 2) * 2 ≤ 1 - (1 - c ^ 2)⁻¹ := by
          have : 1 - (1 - c ^ 2)⁻¹ = -(c ^ 2) / (1 - c ^ 2) := by field_simp; ring
          rw [this, le_div_iff₀ s]; nlinarith [sq_nonneg c]
        linarith
      have q : 0 ≤ adds rows fun x => x ^ 2 := by
        have := adds_le hr ha (f := fun _ => 0 * 1) (g := fun x => x ^ 2) fun x _ => by simp; positivity
        rwa [adds_mul, zero_mul] at this
      have n0 := (number_pos hr ha hne).1
      rw [norm_eq_abs, norm_eq_abs, abs_of_nonneg (sq_nonneg c), abs_le]
      have p1 : 0 ≤ c ^ 2 * (u ^ 2 / 6 * adds rows fun x => x ^ 2) := by positivity
      have p2 : 0 ≤ c ^ 2 * (2 * number rows) := by positivity
      rw [show (2 * number rows + u ^ 2 / 6 * adds rows fun x => x ^ 2) * c ^ 2 = c ^ 2 * (u ^ 2 / 6 * adds rows fun x => x ^ 2) + c ^ 2 * (2 * number rows) by ring]
      rw [neg_mul] at down
      generalize c ^ 2 * (2 * number rows) = P at *
      generalize c ^ 2 * (u ^ 2 / 6 * adds rows fun x => x ^ 2) = Q at *
      constructor <;> linarith
    have small : (fun c : ℝ => c ^ 2) =o[𝓝 0] fun c : ℝ => c - 0 := by simpa using Asymptotics.isLittleO_pow_id (𝕜 := ℝ) one_lt_two
    exact big.trans_isLittleO small

/-- Any two rates as a pair. -/
lemma pair_of (r : Fin 2 → ℝ) (h : r ∈ Rates 2) : r = pair ((r 0 + r 1) / 2) ((r 0 - r 1) / (r 0 + r 1)) ∧ 0 < (r 0 + r 1) / 2 ∧ -1 < (r 0 - r 1) / (r 0 + r 1) ∧ (r 0 - r 1) / (r 0 + r 1) < 1 := by
  have a := h 0
  have b := h 1
  have s : 0 < r 0 + r 1 := add_pos a b
  refine ⟨?_, by positivity, by rw [lt_div_iff₀ s]; linarith, by rw [div_lt_one s]; linarith⟩
  ext i; fin_cases i
  · simp [pair]; field_simp; ring
  · simp [pair]; field_simp; ring

/-- **Theorem 12** of counts.rst, second. If the variance of the ages is below half the square of their mean, the two equal stages are a peak. -/
theorem equal_stages_peak (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) (hne : rows ≠ []) (hv : varAge rows / meanAge rows ^ 2 < 1 / 2) : IsPeakOf (stageLik rows) (Rates 2) (pair (rate rows) 0) := by
  obtain ⟨m0, u0, eT⟩ := rate_eq hr ha hne
  have n0 := (number_pos hr ha hne).1
  set u := rate rows with hu
  rw [div_lt_iff₀ (by positivity)] at hv
  have gap : u ^ 2 / 6 * adds rows (fun x => x ^ 2) < number rows := by
    rw [squares_eq n0, hu, rate, div_pow]
    have : 2 ^ 2 / meanAge rows ^ 2 / 6 * (number rows * (varAge rows + meanAge rows ^ 2)) = number rows * ((varAge rows + meanAge rows ^ 2) * 2 / (3 * meanAge rows ^ 2)) := by field_simp; ring
    rw [this]
    refine mul_lt_of_lt_one_right n0 ?_
    rw [div_lt_one (by positivity)]; linarith
  refine ⟨pair_mem u0 (by norm_num) one_pos, ?_⟩
  have near : ∀ᶠ r in 𝓝 (pair u 0), ((r 0 + r 1) / 2) ^ 2 / 6 * adds rows (fun x => x ^ 2) < number rows := by
    have hc : Continuous fun r : Fin 2 → ℝ => ((r 0 + r 1) / 2) ^ 2 / 6 * adds rows (fun x => x ^ 2) := by fun_prop
    refine (hc.tendsto _).eventually (gt_mem_nhds ?_)
    simpa [pair] using gap
  filter_upwards [near] with r hn hmem hne'
  obtain ⟨er, v0, c0, c1⟩ := pair_of r hmem
  set v := (r 0 + r 1) / 2
  set c := (r 0 - r 1) / (r 0 + r 1)
  rw [er] at hne' ⊢
  have s : 0 < 1 - c ^ 2 := by nlinarith
  obtain ⟨pv, lv⟩ := log_two hr ha v0 c0 c1
  have pu := (log_two hr ha u0 (c := 0) (by norm_num) one_pos).1
  rw [← log_lt_log_iff pv pu, lv, log_equal hr ha u0]
  -- the bound in `c`
  have up : adds rows (fun x => log (v * (1 - c ^ 2) * exp (-(v * x)) * swell c (v * x))) ≤ 2 * log v * number rows + (-v * adds rows (fun x => x) + adds rows log) + c ^ 2 * (v ^ 2 / 6 * adds rows (fun x => x ^ 2) + -1 * number rows) := by
    rw [number, ← adds_mul, ← adds_mul, ← adds_mul, ← adds_mul, ← adds_add, ← adds_add, ← adds_add, ← adds_mul, ← adds_add]
    refine adds_le hr ha fun x hx => ?_
    have hz := mul_pos v0 hx
    rw [log_term v0 c0 c1 hx]
    have a := log_le_log (swell_pos c hz) (swell_upper c hz)
    rw [log_mul hz.ne' (exp_pos _).ne', log_exp, log_mul v0.ne' hx.ne'] at a
    have b := log_le_sub_one_of_pos s
    have : (c * (v * x)) ^ 2 / 6 = c ^ 2 * (v ^ 2 / 6 * x ^ 2) := by ring
    linarith
  refine lt_of_le_of_lt up ?_
  -- and in `v`
  have eT' : adds rows (fun x => x) = 2 * number rows / u := by field_simp; linarith
  have l := log_le_sub_one_of_pos (div_pos v0 u0)
  rw [log_div v0.ne' u0.ne'] at l
  have e1 : 2 * log v * number rows + (-v * adds rows (fun x => x) + adds rows log) - (2 * log u * number rows + (-u * adds rows (fun x => x) + adds rows log)) = 2 * number rows * (log v - log u - (v / u - 1)) := by
    rw [eT']; field_simp; ring
  have h1 : 2 * number rows * (log v - log u - (v / u - 1)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  rcases eq_or_ne c 0 with hc | hc
  · have hvu : v ≠ u := fun h => hne' (by rw [h, hc])
    have l' := log_lt_sub_one_of_pos (div_pos v0 u0) (by rwa [Ne, div_eq_one_iff_eq u0.ne'])
    rw [log_div v0.ne' u0.ne'] at l'
    have h2 : 2 * number rows * (log v - log u - (v / u - 1)) < 0 := mul_neg_of_pos_of_neg (by positivity) (by linarith)
    rw [hc]; linarith
  · have h2 : c ^ 2 * (v ^ 2 / 6 * adds rows (fun x => x ^ 2) + -1 * number rows) < 0 := mul_neg_of_pos_of_neg (by positivity) (by linarith)
    linarith

/-- **Theorem 12** of counts.rst, second. If the variance is above half the square of the mean, the two equal stages are not even a top. -/
theorem equal_stages_no_peak (hr : ∀ r ∈ rows, r.Legal) (ha : Ages rows) (hne : rows ≠ []) (hv : 1 / 2 < varAge rows / meanAge rows ^ 2) : ¬IsTopOf (stageLik rows) (Rates 2) (pair (rate rows) 0) := by
  obtain ⟨m0, u0, eT⟩ := rate_eq hr ha hne
  have n0 := (number_pos hr ha hne).1
  set u := rate rows with hu
  rw [lt_div_iff₀ (by positivity)] at hv
  have gap : 0 < u ^ 2 / 6 * adds rows (fun x => x ^ 2) + -1 * number rows := by
    rw [squares_eq n0, hu, rate, div_pow]
    have : 2 ^ 2 / meanAge rows ^ 2 / 6 * (number rows * (varAge rows + meanAge rows ^ 2)) + -1 * number rows = number rows * (2 * varAge rows - meanAge rows ^ 2) / (3 * meanAge rows ^ 2) := by field_simp; ring
    rw [this]; exact div_pos (mul_pos n0 (by linarith)) (by positivity)
  -- a function of `s = c ^ 2` that rises from 0
  have d : HasDerivAt (fun s => adds rows fun x => log (1 - s) + log (1 + s * (u ^ 2 / 6 * x ^ 2))) (adds rows fun x => u ^ 2 / 6 * x ^ 2 + -1 * 1) 0 := adds_deriv fun x => by
    have d1 := (((hasDerivAt_id (0:ℝ)).const_sub 1).log (by simp)).add ((((hasDerivAt_id (0:ℝ)).mul_const (u ^ 2 / 6 * x ^ 2)).const_add 1).log (by simp))
    refine d1.congr_deriv ?_
    simp; ring
  rw [adds_add, adds_mul, adds_mul] at d
  have up := (hasDerivAt_iff_tendsto_slope_zero.1 d).mono_left (nhdsWithin_mono 0 (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => (ne_of_gt hx)))
  rintro ⟨-, hev⟩
  have path : Tendsto (fun s : ℝ => pair u (√s)) (𝓝[>] 0) (𝓝 (pair u 0)) := by
    have hc : Continuous fun s : ℝ => pair u (√s) := by unfold pair; refine continuous_pi fun i => ?_; fin_cases i <;> simp <;> fun_prop
    simpa using (hc.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  obtain ⟨s, ⟨hs1, hs2⟩, hs3⟩ := (((path.eventually hev).and (up.eventually (lt_mem_nhds gap))).and (Ioo_mem_nhdsGT one_pos : Ioo (0:ℝ) 1 ∈ 𝓝[>] 0)).exists
  obtain ⟨s0, s1⟩ := hs3
  have c1 : √s < 1 := by rw [sqrt_lt' one_pos]; simpa using s1
  have c0 : -1 < √s := by linarith [sqrt_nonneg s]
  have hle := hs1 (pair_mem u0 c0 c1)
  refine absurd hle (not_le.2 ?_)
  obtain ⟨pv, lv⟩ := log_two hr ha u0 c0 c1
  have pu := (log_two hr ha u0 (c := 0) (by norm_num) one_pos).1
  rw [← log_lt_log_iff pu pv, lv, log_equal hr ha u0]
  have z : adds rows (fun x => log 1 + log (1 + 0 * (u ^ 2 / 6 * x ^ 2))) = 0 := by
    have := adds_mul (rows := rows) 0 (fun _ => 1)
    simpa using this
  simp only [zero_add, sub_zero, z, smul_eq_mul] at hs2
  have gain := (mul_pos_iff_of_pos_left (inv_pos.2 s0)).1 hs2
  refine lt_of_lt_of_le (lt_add_of_pos_right _ gain) ?_
  rw [number, ← adds_mul, ← adds_mul, ← adds_add, ← adds_add, ← adds_add]
  refine adds_le hr ha fun x hx => ?_
  have hz := mul_pos u0 hx
  rw [log_term u0 c0 c1 hx, sq_sqrt s0.le]
  have a := log_le_log (by positivity) (swell_lower (√s) hz)
  rw [log_mul hz.ne' (by positivity), log_mul u0.ne' hx.ne', mul_pow, sq_sqrt s0.le] at a
  have : s * (u * x) ^ 2 / 6 = s * (u ^ 2 / 6 * x ^ 2) := by ring
  rw [this] at a
  linarith

/-- Seven failures at 1 and eleven at 11. -/
def eighteen : List LifeRow := [.seen 1 7, .seen 11 11]

/-- **Theorem 12** of counts.rst, third. With seven failures at 1 and eleven at 11 the two equal stages are a peak, and the best law with two stages is another top, and higher. -/
theorem two_peaks : IsPeakOf (stageLik eighteen) (Rates 2) (pair (rate eighteen) 0) ∧ ∃ r, Highest (stageLik (k := 2) eighteen) (Rates 2) r ∧ stageLik eighteen (pair (rate eighteen) 0) < stageLik eighteen r := by
  have hr : ∀ r ∈ eighteen, r.Legal := by simp [eighteen, LifeRow.Legal]
  have ha : Ages eighteen := by simp [eighteen, Ages]
  have hne : eighteen ≠ [] := by simp [eighteen]
  have hN : number eighteen = 18 := by simp [number, adds, eighteen, LifeRow.weight]; norm_num
  have hT : adds eighteen (fun x => x) = 128 := by simp [adds, eighteen, LifeRow.weight, age]; norm_num
  have hm : meanAge eighteen = 64 / 9 := by rw [meanAge, hT, hN]; norm_num
  have hv : varAge eighteen = 1338 / 18 - (64 / 9) ^ 2 := by
    rw [varAge, hm, hN]; simp [adds, eighteen, LifeRow.weight, age]; norm_num
  have hu : rate eighteen = 9 / 32 := by rw [rate, hm]; norm_num
  refine ⟨equal_stages_peak hr ha hne (by rw [hv, hm]; norm_num), ?_⟩
  have hs : SeenOrRunning eighteen := fun r m => Or.inl (ha r m)
  have hf : ∃ x n, LifeRow.seen x n ∈ eighteen := ⟨1, 7, by simp [eighteen]⟩
  obtain ⟨r, hr1, hr2⟩ := two_stages_best hr hs hf
  refine ⟨r, ⟨hr1, hr2⟩, ?_⟩
  -- the best Exponential is above the equal stages
  obtain ⟨F, T⟩ := counts_pos hr hf
  obtain ⟨q, hq, h⟩ := second_stage_gains hr hs (show (0:ℝ) < 9 / 64 by norm_num)
  refine lt_of_lt_of_le (lt_of_lt_of_le ?_ h) (hr2 q hq)
  rw [one_lik hr hs (by norm_num)]
  have e1 : failures eighteen = 18 := by simp [failures, eighteen]; norm_num
  have e2 : timeSeen eighteen = 128 := by simp [timeSeen, eighteen]; norm_num
  have pu := (log_two hr ha (show (0:ℝ) < 9 / 32 by norm_num) (c := 0) (by norm_num) one_pos).1
  rw [hu, ← exp_log pu, log_equal hr ha (by norm_num), hN, hT, e1, e2]
  have e3 : adds eighteen log = 11 * log 11 := by simp [adds, eighteen, LifeRow.weight, age]
  rw [e3]
  have e4 : exp (2 * log (9 / 32) * 18 + (-(9 / 32) * 128 + 11 * log 11)) = (9 / 32) ^ 36 * 11 ^ 11 * (exp (-18) * exp (-18)) := by
    have a : exp (36 * log (9 / 32)) = (9 / 32 : ℝ) ^ 36 := by rw [mul_comm, ← rpow_def_of_pos (by norm_num)]; norm_cast
    have b : exp (11 * log 11) = (11 : ℝ) ^ 11 := by rw [mul_comm, ← rpow_def_of_pos (by norm_num)]; norm_cast
    rw [← a, ← b, ← exp_add, ← exp_add, ← exp_add]; congr 1; ring
  have e5 : (9 / 64 : ℝ) ^ (18 : ℝ) * exp (-(9 / 64 * 128)) = (9 / 64) ^ 18 * exp (-18) := by
    norm_num
  rw [e4, e5, ← mul_assoc]
  refine mul_lt_mul_of_pos_right ?_ (exp_pos _)
  rw [exp_neg, ← div_eq_mul_inv, div_lt_iff₀ (exp_pos _)]
  have e6 : (27 / 10 : ℝ) ^ 18 < exp 18 := by
    have : exp 18 = exp 1 ^ 18 := by rw [← exp_natCast_mul]; norm_num
    rw [this]
    exact pow_lt_pow_left₀ (by linarith [exp_one_gt_d9]) (by norm_num) (by norm_num)
  refine lt_of_lt_of_le ?_ (mul_le_mul_of_nonneg_left e6.le (by norm_num))
  norm_num

end Surpyval.CountsTwoPeaks

#print axioms Surpyval.CountsTwoPeaks.equal_stages_flat
#print axioms Surpyval.CountsTwoPeaks.equal_stages_peak
#print axioms Surpyval.CountsTwoPeaks.equal_stages_no_peak
#print axioms Surpyval.CountsTwoPeaks.equal_stages_stay
#print axioms Surpyval.CountsTwoPeaks.two_peaks
