import SurpyvalProofs.ExcessConcave

/-!
# `ExcessHazard` with one covariate: the highest log-likelihood at each coefficient

`curve D b` is the highest log-likelihood over the rates at the coefficient `b` (the page's `P`). Theorem E6 of `docs/proofs/additive_distributional.rst`, a ceiling for it over a
range of coefficients (`excess_ceiling_range`), and the way in which the code bounds each upper limit there (`excess_limit_bound`). And two tools for Theorems E7 and E8: how little the highest value
over a rate moves when the numbers in it do (`oneTop_shift`), and that `curve` is continuous.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.ExcessCurve

open Surpyval.ExcessRates Surpyval.ExcessNoBest Surpyval.ExcessConcave

/-! ## The highest value over one rate -/

section One

variable {ι : Type*} {E : Finset ι} {n q a a' : ι → ℝ} {T T' : ℝ}

/-- The highest value of `oneLik` over its rate. -/
noncomputable def oneTop (E : Finset ι) (n q a : ι → ℝ) (T : ℝ) : ℝ := sSup (oneLik E n q a T '' {x | OneFinite E q a x})

variable (hn : ∀ i ∈ E, 0 < n i) (hq : ∀ i ∈ E, 0 ≤ q i)

include hn hq in
/-- It is reached, at a rate of at most `sum n / T`. -/
lemma oneTop_reached (ha : ∀ i ∈ E, 0 < a i) (hT : 0 < T) : ∃ x, OneFinite E q a x ∧ oneLik E n q a T x = oneTop E n q a T ∧
    (∀ y, OneFinite E q a y → oneLik E n q a T y ≤ oneTop E n q a T) ∧ (x = 0 ↔ ¬ Lifts E n q a T) ∧ x * T ≤ ∑ i ∈ E, n i := by
  have hN : 0 ≤ ∑ i ∈ E, n i := Finset.sum_nonneg fun i hi => (hn i hi).le
  have hx : ∃ x, OneFinite E q a x ∧ (∀ y, OneFinite E q a y → oneLik E n q a T y ≤ oneLik E n q a T x) ∧ (x = 0 ↔ ¬ Lifts E n q a T) ∧ x * T ≤ ∑ i ∈ E, n i := by
    by_cases h : Lifts E n q a T
    · obtain ⟨x, hx, h0, h1⟩ := best_above_zero hn hq ha hT h
      refine ⟨x, oneFinite_pos hq ha hx, fun y hy => (h1 y hy).1, ⟨fun e => absurd e hx.ne', fun h' => absurd h h'⟩, ?_⟩
      have h2 : T = ∑ i ∈ E, n i * a i / (q i + x * a i) := by unfold oneSlope at h0; linarith
      rw [h2, Finset.mul_sum]
      refine Finset.sum_le_sum fun i hi => ?_
      have h3 := (oneFinite_pos hq ha hx).2 i hi
      rw [mul_div_assoc', div_le_iff₀ h3]
      nlinarith [mul_nonneg (hn i hi).le (hq i hi)]
    · obtain ⟨h0, h1⟩ := best_at_zero hn ha hT h hq
      exact ⟨0, h0, fun y hy => (h1 y hy).1, ⟨fun _ => h, fun _ => rfl⟩, by rw [zero_mul]; exact hN⟩
  obtain ⟨x, h1, h2, h3, h4⟩ := hx
  have : IsGreatest (oneLik E n q a T '' {x | OneFinite E q a x}) (oneLik E n q a T x) := ⟨⟨x, h1, rfl⟩, by rintro _ ⟨y, h, rfl⟩; exact h2 y h⟩
  have e : oneTop E n q a T = oneLik E n q a T x := this.csSup_eq
  exact ⟨x, h1, e.symm, fun y hy => by rw [e]; exact h2 y hy, h3, h4⟩

include hn hq in
/-- It does not move by much: with numbers `a` that are at most `c` times others, and a `T` that is at least one `c`-th of the other, it is at most `N (c ^ 2 - 1)` higher. -/
lemma oneTop_shift (ha : ∀ i ∈ E, 0 < a i) (ha' : ∀ i ∈ E, 0 < a' i) (hT : 0 < T) (hT' : 0 < T') {c : ℝ} (hc : 1 ≤ c) (h1 : ∀ i ∈ E, a i ≤ c * a' i) (h2 : T' ≤ c * T) :
    oneTop E n q a T ≤ oneTop E n q a' T' + (∑ i ∈ E, n i) * (c ^ 2 - 1) := by
  have hc0 : 0 < c := by linarith
  obtain ⟨x, hx, ex, -, -, -⟩ := oneTop_reached hn hq ha hT
  obtain ⟨y, hy, ey, hy1, -, hy2⟩ := oneTop_reached (T := T' / c ^ 2) hn hq ha' (by positivity)
  obtain ⟨-, -, -, hz, -, -⟩ := oneTop_reached hn hq ha' hT'
  rw [← ex]
  have hcx : OneFinite E q a' (c * x) := ⟨mul_nonneg hc0.le hx.1, fun i hi => by
    have := hx.2 i hi; have := mul_le_mul_of_nonneg_left (h1 i hi) hx.1; nlinarith⟩
  have h3 : oneLik E n q a T x ≤ oneLik E n q a' (T' / c ^ 2) (c * x) := by
    unfold oneLik
    refine sub_le_sub (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (log_le_log (hx.2 i hi) ?_) (hn i hi).le) ?_
    · have := mul_le_mul_of_nonneg_left (h1 i hi) hx.1; linarith
    · have e : c * x * (T' / c ^ 2) = x * (T' / c) := by field_simp
      rw [e]
      exact mul_le_mul_of_nonneg_left (by rw [div_le_iff₀ hc0]; linarith) hx.1
  have h4 := hy1 _ hcx
  have h5 := hz y hy
  have h6 : oneLik E n q a' (T' / c ^ 2) y = oneLik E n q a' T' y + y * (T' / c ^ 2) * (c ^ 2 - 1) := by
    unfold oneLik; field_simp; ring
  have h7 : 0 ≤ c ^ 2 - 1 := by nlinarith
  have h8 := mul_le_mul_of_nonneg_right hy2 h7
  linarith

include hn hq in
lemma oneTop_mono (ha : ∀ i ∈ E, 0 < a i) (ha' : ∀ i ∈ E, 0 < a' i) (hT : 0 < T) (hT' : 0 < T') (h1 : ∀ i ∈ E, a i ≤ a' i) (h2 : T' ≤ T) :
    oneTop E n q a T ≤ oneTop E n q a' T' := by
  have := oneTop_shift hn hq ha ha' hT hT' le_rfl (by simpa using h1) (by simpa using h2)
  simpa using this

/-- A factor in all the numbers and in `T` is one in the rate. -/
lemma oneTop_scale {s : ℝ} (hs : 0 < s) : oneTop E n q (fun i => s * a i) (s * T) = oneTop E n q a T := by
  unfold oneTop
  congr 1
  ext y
  constructor
  · rintro ⟨x, hx, rfl⟩
    refine ⟨s * x, ⟨mul_nonneg hs.le hx.1, fun i hi => by have := hx.2 i hi; rwa [show s * x * a i = x * (s * a i) by ring]⟩, ?_⟩
    unfold oneLik; congr 1
    · exact Finset.sum_congr rfl fun i _ => by rw [show s * x * a i = x * (s * a i) by ring]
    · ring
  · rintro ⟨x, hx, rfl⟩
    have e : ∀ i, x / s * (s * a i) = x * a i := fun i => by field_simp
    refine ⟨x / s, ⟨div_nonneg hx.1 hs.le, fun i hi => by rw [e]; exact hx.2 i hi⟩, ?_⟩
    unfold oneLik; congr 1
    · exact Finset.sum_congr rfl fun i _ => by rw [e]
    · field_simp

include hn in
/-- The way in which the code bounds an upper limit over a rate (below **Theorem E6** of additive_distributional.rst): for any numbers `c` above 0 with `sum n a / c ≤ T` it is at most
`sum n (log c + q / c - 1)`. -/
theorem excess_limit_bound {c : ι → ℝ} (hc : ∀ i ∈ E, 0 < c i) (h : ∑ i ∈ E, n i * a i / c i ≤ T) {x : ℝ} (hx : OneFinite E q a x) :
    oneLik E n q a T x ≤ ∑ i ∈ E, n i * (log (c i) + q i / c i - 1) := by
  have h1 : ∀ i ∈ E, n i * log (q i + x * a i) ≤ n i * (log (c i) + q i / c i - 1) + x * (n i * a i / c i) := fun i hi => by
    have h2 := log_le_sub_one_of_pos (div_pos (hx.2 i hi) (hc i hi))
    rw [log_div (hx.2 i hi).ne' (hc i hi).ne', add_div] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 (hn i hi).le
    have e : n i * (x * a i / c i) = x * (n i * a i / c i) := by ring
    nlinarith
  have h2 := Finset.sum_le_sum h1
  rw [Finset.sum_add_distrib, ← Finset.mul_sum] at h2
  unfold oneLik
  linarith [mul_le_mul_of_nonneg_left h hx.1]

end One

/-! ## One covariate -/

variable {ι κ : Type*} [Fintype ι] {D : ExData ι κ 1}

/-- The covariate of unit `i`. -/
def cov (D : ExData ι κ 1) (i : ι) : ℝ := D.z i 0

omit [Fintype ι] in
lemma r_one (b : ℝ) (i : ι) : D.r (fun _ => b) i = exp (b * cov D i) := by simp [ExData.r, cov, dotProduct]

/-- An interval's highest value with the covariate measured from `m`. -/
lemma top_from (k : κ) (b m : ℝ) :
    top D k (fun _ => b) = oneTop (D.events k) D.n D.pop (fun i => exp (b * (cov D i - m))) (∑ i, D.n i * D.time i k * exp (b * (cov D i - m))) := by
  have e : ∀ i, exp (b * cov D i) = exp (b * m) * exp (b * (cov D i - m)) := fun i => by rw [← exp_add]; congr 1; ring
  rw [← oneTop_scale (exp_pos (b * m)), Finset.mul_sum]
  unfold top oneTop
  have e1 : D.r (fun _ => b) = fun i => exp (b * m) * exp (b * (cov D i - m)) := funext fun i => by rw [r_one, e]
  have e2 : ∑ i, exp (b * m) * (D.n i * D.time i k * exp (b * (cov D i - m))) = ∑ i, D.n i * D.time i k * D.r (fun _ => b) i :=
    Finset.sum_congr rfl fun i _ => by rw [e1]; ring
  rw [e2, ← e1]
  rfl

variable [Fintype κ]

/-- The page's `P`: the highest log-likelihood over the rates at the coefficient `b`. -/
noncomputable def curve (D : ExData ι κ 1) (b : ℝ) : ℝ := ∑ k, top D k fun _ => b

lemma below_curve (hD : D.Legal) {lam : κ → ℝ} {β : Fin 1 → ℝ} (hf : D.Finite lam β) : D.logLik lam β ≤ curve D (β 0) := by
  have e : β = fun _ => β 0 := by ext j; rw [Subsingleton.elim j 0]
  rw [e] at hf ⊢
  exact Finset.sum_le_sum fun k _ => (top_reached hD k _).choose_spec.2.2.1 _ (hf k)

lemma curve_reached (hD : D.Legal) (b : ℝ) : ∃ lam, D.Finite lam (fun _ => b) ∧ D.logLik lam (fun _ => b) = curve D b := by
  choose lam h1 h2 _ _ using fun k => top_reached hD k fun _ => b
  exact ⟨lam, h1, Finset.sum_congr rfl fun k _ => h2 k⟩

omit [Fintype κ] in
lemma time_sum_pos (hD : D.Legal) (k : κ) (b m : ℝ) : 0 < ∑ i, D.n i * D.time i k * exp (b * (cov D i - m)) := by
  obtain ⟨j, hj⟩ := hD.watched k
  exact Finset.sum_pos' (fun i _ => mul_nonneg (mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k)) (exp_pos _).le)
    ⟨j, Finset.mem_univ j, mul_pos (mul_pos (hD.n_pos j) hj) (exp_pos _)⟩

/-- `curve` is continuous. -/
lemma curve_continuous (hD : D.Legal) : Continuous (curve D) := by
  set C := ∑ i, |cov D i| with hC
  have hCi : ∀ i, |cov D i| ≤ C := fun i => Finset.single_le_sum (f := fun i => |cov D i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
  set N := ∑ k, ∑ i ∈ D.events k, D.n i with hN
  -- one side, at any two coefficients
  have hone : ∀ x y, curve D x ≤ curve D y + N * (exp (|x - y| * C) ^ 2 - 1) := by
    intro x y
    have h1 : ∀ k, top D k (fun _ => x) ≤ top D k (fun _ => y) + (∑ i ∈ D.events k, D.n i) * (exp (|x - y| * C) ^ 2 - 1) := by
      intro k
      have hle : ∀ u v i, |u - v| = |x - y| → exp (u * (cov D i - 0)) ≤ exp (|x - y| * C) * exp (v * (cov D i - 0)) := fun u v i huv => by
        rw [← exp_add, exp_le_exp, sub_zero]
        have h2 : (u - v) * cov D i ≤ |u - v| * |cov D i| := by rw [← abs_mul]; exact le_abs_self _
        have h3 := mul_le_mul_of_nonneg_left (hCi i) (abs_nonneg (u - v))
        rw [huv] at h2 h3; linarith
      rw [top_from k x 0, top_from k y 0]
      refine oneTop_shift (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun i _ => exp_pos _) (fun i _ => exp_pos _) (time_sum_pos hD k x 0)
        (time_sum_pos hD k y 0) (one_le_exp (mul_nonneg (abs_nonneg _) (Finset.sum_nonneg fun i _ => abs_nonneg _))) (fun i _ => hle x y i rfl) ?_
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have := mul_le_mul_of_nonneg_left (hle y x i (abs_sub_comm y x)) (mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k))
      linarith
    have h2 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => h1 k
    rw [Finset.sum_add_distrib, ← Finset.sum_mul] at h2
    exact h2
  rw [continuous_iff_continuousAt]
  intro y
  have hlim : Tendsto (fun x : ℝ => N * (exp (|x - y| * C) ^ 2 - 1)) (𝓝 y) (𝓝 0) := by
    have hc : Continuous fun x : ℝ => N * (exp (|x - y| * C) ^ 2 - 1) := by fun_prop
    have := hc.tendsto y
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le (g := fun x => curve D y - N * (exp (|x - y| * C) ^ 2 - 1)) (h := fun x => curve D y + N * (exp (|x - y| * C) ^ 2 - 1)) ?_ ?_
    (fun x => ?_) (fun x => hone x y)
  · simpa using hlim.const_sub (curve D y)
  · simpa using hlim.const_add (curve D y)
  · have := hone y x
    rw [abs_sub_comm y x] at this
    simp only; linarith

/-! ## Theorem E6 -/

/-- `log (p + e ^ y)` is convex. -/
lemma log_exp_convex {q : ℝ} (hq : 0 ≤ q) : ConvexOn ℝ univ fun y : ℝ => log (q + exp y) := by
  have hp : ∀ y : ℝ, 0 < q + exp y := fun y => by positivity
  have hd : ∀ y : ℝ, HasDerivAt (fun y : ℝ => log (q + exp y)) (1 - q / (q + exp y)) y := fun y => by
    refine (((hasDerivAt_exp y).const_add q).log (hp y).ne').congr_deriv ?_
    have := (hp y).ne'
    field_simp; ring
  have hm : Monotone (deriv fun y : ℝ => log (q + exp y)) := fun x y hxy => by
    rw [(hd x).deriv, (hd y).deriv]
    have := div_le_div_of_nonneg_left hq (hp x) (add_le_add (le_refl q) (exp_le_exp.2 hxy))
    linarith
  exact hm.convexOn_univ_of_deriv fun y => (hd y).differentiableAt

/-- What Theorem E6 works out for the interval `k` at the end `t = ± τ`: the highest value over a rate, with `T_k` for the time watched and the mean `m` of the covariate. -/
noncomputable def endTop (D : ExData ι κ 1) (b0 t : ℝ) (m : κ → ℝ) (k : κ) : ℝ :=
  oneTop (D.events k) D.n D.pop (fun i => exp (b0 * cov D i) * exp (t * (cov D i - m k))) (∑ i, D.n i * D.time i k * exp (b0 * cov D i))

/-- **Theorem E6** of additive_distributional.rst, as the code has it. For all coefficients within `τ` of `b0` the highest log-likelihood over the rates is at most the larger of two sums over the
intervals, one for each end of the range. -/
theorem excess_ceiling_range_sum (hD : D.Legal) {b0 τ : ℝ} {m : κ → ℝ}
    (hm : ∀ k, m k * ∑ i, D.n i * D.time i k * exp (b0 * cov D i) = ∑ i, D.n i * D.time i k * exp (b0 * cov D i) * cov D i) {b : ℝ} (hb : |b - b0| ≤ τ) :
    curve D b ≤ max (∑ k, endTop D b0 (-τ) m k) (∑ k, endTop D b0 τ m k) := by
  classical
  have hτ : 0 ≤ τ := (abs_nonneg _).trans hb
  obtain ⟨lam, hf, e⟩ := curve_reached hD b
  set μ : κ → ℝ := fun k => lam k * exp ((b - b0) * m k) with hμ
  have hμ0 : ∀ k, 0 ≤ μ k := fun k => mul_nonneg (hf k).1 (exp_pos _).le
  -- finite at every point of the range
  have hfin : ∀ k t, OneFinite (D.events k) D.pop (fun i => exp (b0 * cov D i) * exp (t * (cov D i - m k))) (μ k) := fun k t => by
    refine ⟨hμ0 k, fun i hi => ?_⟩
    rcases (hf k).1.eq_or_lt with h0 | h0
    · have h1 := (hf k).2 i hi
      simp only [← h0, zero_mul, add_zero] at h1
      simp only [hμ, ← h0, zero_mul, add_zero]; exact h1
    · exact add_pos_of_nonneg_of_pos (hD.pop_nonneg i) (mul_pos (mul_pos h0 (exp_pos _)) (mul_pos (exp_pos _) (exp_pos _)))
  let F : ℝ → ℝ := fun t => ∑ k, oneLik (D.events k) D.n D.pop (fun i => exp (b0 * cov D i) * exp (t * (cov D i - m k))) (∑ i, D.n i * D.time i k * exp (b0 * cov D i)) (μ k)
  have h1 : curve D b ≤ F (b - b0) := by
    rw [← e]
    refine Finset.sum_le_sum fun k _ => ?_
    unfold ExData.partLik oneLik
    have e1 : ∀ i, lam k * D.r (fun _ => b) i = μ k * (exp (b0 * cov D i) * exp ((b - b0) * (cov D i - m k))) := fun i => by
      rw [r_one, hμ]; simp only
      rw [mul_assoc, ← exp_add, ← exp_add]; congr 2; ring
    have e2 : lam k * ∑ i, D.n i * D.time i k * D.r (fun _ => b) i = μ k * ∑ i, D.n i * D.time i k * (exp (b0 * cov D i) * exp ((b - b0) * (cov D i - m k))) := by
      rw [Finset.mul_sum, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by have := e1 i; linear_combination D.n i * D.time i k * this
    simp only [e1]
    rw [e2]
    refine sub_le_sub_left (mul_le_mul_of_nonneg_left ?_ (hμ0 k)) _
    -- the time watched is at least its tangent, whose slope is 0
    have h2 : ∑ i, D.n i * D.time i k * (exp (b0 * cov D i) * (1 + (b - b0) * (cov D i - m k))) ≤
        ∑ i, D.n i * D.time i k * (exp (b0 * cov D i) * exp ((b - b0) * (cov D i - m k))) := by
      refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (exp_pos _).le) (mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k))
      linarith [add_one_le_exp ((b - b0) * (cov D i - m k))]
    have e3 : ∑ i, D.n i * D.time i k * (exp (b0 * cov D i) * (1 + (b - b0) * (cov D i - m k))) =
        ∑ i, D.n i * D.time i k * exp (b0 * cov D i) + (b - b0) * (∑ i, D.n i * D.time i k * exp (b0 * cov D i) * cov D i - m k * ∑ i, D.n i * D.time i k * exp (b0 * cov D i)) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e3, ← hm k, sub_self, mul_zero, add_zero] at h2
    exact h2
  -- convex along the range
  have hconv : ConvexOn ℝ univ F := by
    have hterm : ∀ k, ConvexOn ℝ univ fun t => oneLik (D.events k) D.n D.pop (fun i => exp (b0 * cov D i) * exp (t * (cov D i - m k)))
        (∑ i, D.n i * D.time i k * exp (b0 * cov D i)) (μ k) := by
      intro k
      unfold oneLik
      have hev : ∀ i, ConvexOn ℝ univ fun t : ℝ => D.n i * log (D.pop i + μ k * (exp (b0 * cov D i) * exp (t * (cov D i - m k)))) := fun i => by
        rcases (hμ0 k).eq_or_lt with h0 | h0
        · simp only [← h0, zero_mul, add_zero]; exact convexOn_const _ convex_univ
        · have e4 : ∀ t : ℝ, μ k * (exp (b0 * cov D i) * exp (t * (cov D i - m k))) = exp (log (μ k) + b0 * cov D i + t * (cov D i - m k)) := fun t => by
            rw [exp_add, exp_add, exp_log h0]; ring
          simp only [e4]
          refine ConvexOn.smul (hD.n_pos i).le ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
          have := (log_exp_convex (hD.pop_nonneg i)).2 (mem_univ (log (μ k) + b0 * cov D i + x * (cov D i - m k))) (mem_univ (log (μ k) + b0 * cov D i + y * (cov D i - m k))) ha hb hab
          simp only [smul_eq_mul] at this
          have e5 : log (μ k) + b0 * cov D i + (a * x + b * y) * (cov D i - m k) =
              a * (log (μ k) + b0 * cov D i + x * (cov D i - m k)) + b * (log (μ k) + b0 * cov D i + y * (cov D i - m k)) := by
            linear_combination (-(log (μ k) + b0 * cov D i)) * hab
          rw [← e5] at this
          exact this
      refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
      have h3 := Finset.sum_le_sum fun i (_ : i ∈ D.events k) => (hev i).2 (mem_univ x) (mem_univ y) ha hb hab
      simp only [smul_eq_mul, Finset.sum_add_distrib, ← Finset.mul_sum] at h3 ⊢
      have h4 : a * (μ k * ∑ i, D.n i * D.time i k * exp (b0 * cov D i)) + b * (μ k * ∑ i, D.n i * D.time i k * exp (b0 * cov D i)) =
        μ k * ∑ i, D.n i * D.time i k * exp (b0 * cov D i) := by rw [← add_mul, hab, one_mul]
      linarith
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have h3 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => (hterm k).2 (mem_univ x) (mem_univ y) ha hb hab
    simp only [smul_eq_mul, Finset.sum_add_distrib, ← Finset.mul_sum] at h3 ⊢
    exact h3
  have h2 : F (b - b0) ≤ max (F (-τ)) (F τ) := hconv.le_max_of_mem_Icc (mem_univ _) (mem_univ _) (abs_le.1 hb)
  have h3 : ∀ t, F t ≤ ∑ k, endTop D b0 t m k := fun t => Finset.sum_le_sum fun k _ => by
    refine (oneTop_reached (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun i _ => mul_pos (exp_pos _) (exp_pos _)) ?_).choose_spec.2.2.1 _ (hfin k t)
    have := time_sum_pos hD k b0 0
    simpa using this
  exact (h1.trans h2).trans (max_le_max (h3 _) (h3 _))

/-- **Theorem E6** of additive_distributional.rst. For all coefficients within `τ` of `b0` the highest log-likelihood over the rates is at most the sum over the intervals of the larger of two numbers, one for
each end of the range. -/
theorem excess_ceiling_range (hD : D.Legal) {b0 τ : ℝ} {m : κ → ℝ}
    (hm : ∀ k, m k * ∑ i, D.n i * D.time i k * exp (b0 * cov D i) = ∑ i, D.n i * D.time i k * exp (b0 * cov D i) * cov D i) {b : ℝ} (hb : |b - b0| ≤ τ) :
    curve D b ≤ ∑ k, max (endTop D b0 (-τ) m k) (endTop D b0 τ m k) :=
  (excess_ceiling_range_sum hD hm hb).trans (max_le (Finset.sum_le_sum fun _ _ => le_max_left _ _) (Finset.sum_le_sum fun _ _ => le_max_right _ _))

end Surpyval.ExcessCurve

#print axioms Surpyval.ExcessCurve.excess_limit_bound
#print axioms Surpyval.ExcessCurve.curve_continuous
#print axioms Surpyval.ExcessCurve.excess_ceiling_range_sum
#print axioms Surpyval.ExcessCurve.excess_ceiling_range
