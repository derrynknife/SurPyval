import SurpyvalProofs.RecurrentFrailtyJointBest

/-!
# Many peaks: the limit of large clusters

For Theorem 26 of `recurrent_frailty.rst`: with a variance that is small in the same measure as a cluster is
large, what the cluster adds tends to a Normal likelihood, for each of the three laws.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.FrailtyCeiling

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyManyLimit

/-! ## `h y = e ^ y - 1 - y` -/

/-- What a count's log-likelihood falls by. -/
noncomputable def fall (y : ℝ) : ℝ := exp y - 1 - y

lemma fall_nonneg (y : ℝ) : 0 ≤ fall y := by have := add_one_le_exp y; unfold fall; linarith

lemma fall_continuous : Continuous fall := by unfold fall; fun_prop

lemma fall_ge (w : ℝ) : w ^ 2 / (2 * (1 + |w|)) ≤ fall w := by
  rcases le_total 0 w with h | h
  · have h1 := quadratic_le_exp_of_nonneg h
    refine le_trans ?_ (show w ^ 2 / 2 ≤ fall w by unfold fall; linarith)
    gcongr; have := abs_nonneg w; linarith
  · obtain ⟨z, rfl⟩ : ∃ z, w = -z := ⟨-w, by ring⟩
    have hz : 0 ≤ z := by linarith
    rw [abs_neg, abs_of_nonneg hz, neg_sq, div_le_iff₀ (by positivity)]
    unfold fall
    rcases le_total z 2 with h2 | h2
    · have h1 := RecurrentFrailtySkew.cubic_le_exp (-z)
      have h3 : z ^ 2 * (3 - z) / 6 ≤ exp (-z) - 1 - -z := by nlinarith
      have h4 : z ^ 2 ≤ z ^ 2 * (3 - z) / 6 * (2 * (1 + z)) := by
        have : z ^ 2 * (3 - z) / 6 * (2 * (1 + z)) - z ^ 2 = z ^ 2 * (z * (2 - z)) / 3 := by ring
        have h5 : 0 ≤ z ^ 2 * (z * (2 - z)) / 3 := by
          have : 0 ≤ 2 - z := by linarith
          positivity
        linarith
      exact h4.trans (mul_le_mul_of_nonneg_right h3 (by positivity))
    · have h3 : z - 1 ≤ exp (-z) - 1 - -z := by have := exp_pos (-z); linarith
      refine le_trans ?_ (mul_le_mul_of_nonneg_right h3 (by positivity))
      nlinarith

lemma fall_near (v : ℝ) : |fall v - v ^ 2 / 2| ≤ |v| ^ 3 * exp |v| := by
  have h := Complex.norm_exp_sub_sum_le_norm_mul_exp (v : ℂ) 3
  have e : Complex.exp (v : ℂ) - ∑ m ∈ Finset.range 3, (v : ℂ) ^ m / (m.factorial : ℂ) =
      ((fall v - v ^ 2 / 2 : ℝ) : ℂ) := by
    simp [Finset.sum_range_succ, Nat.factorial, fall]; ring
  rwa [e, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs] at h

/-- Next to 0 it is half a square. -/
lemma fall_limit {ε y : ℕ → ℝ} {y₀ : ℝ} (h0 : ∀ n, 0 < ε n) (hε : Tendsto ε atTop (𝓝 0)) (hy : Tendsto y atTop (𝓝 y₀)) :
    Tendsto (fun n => fall (ε n * y n) / ε n ^ 2) atTop (𝓝 (y₀ ^ 2 / 2)) := by
  have h1 : Tendsto (fun n => y n ^ 2 / 2) atTop (𝓝 (y₀ ^ 2 / 2)) := (hy.pow 2).div_const 2
  have h2 : Tendsto (fun n => ε n * (|y n| ^ 3 * exp |ε n * y n|)) atTop (𝓝 0) := by
    have h3 : Tendsto (fun n => |y n| ^ 3 * exp |ε n * y n|) atTop (𝓝 (|y₀| ^ 3 * exp |0 * y₀|)) :=
      (hy.abs.pow 3).mul ((hε.mul hy).abs.rexp)
    have := hε.mul h3
    rwa [zero_mul] at this
  have h3 : Tendsto (fun n => fall (ε n * y n) / ε n ^ 2 - y n ^ 2 / 2) atTop (𝓝 0) := by
    refine squeeze_zero_norm (fun n => ?_) h2
    have hp := h0 n
    have h4 := fall_near (ε n * y n)
    rw [Real.norm_eq_abs]
    have e : fall (ε n * y n) / ε n ^ 2 - y n ^ 2 / 2 = (fall (ε n * y n) - (ε n * y n) ^ 2 / 2) / ε n ^ 2 := by
      field_simp
    rw [e, abs_div, abs_of_pos (show 0 < ε n ^ 2 by positivity), div_le_iff₀ (by positivity)]
    refine h4.trans (le_of_eq ?_)
    rw [abs_mul, abs_of_pos hp]; ring
  simpa using h3.add h1

/-! ## The three laws next to a variance of 0 -/

/-- What the proof uses of a law at `θ = 1 / ν`, with its density `exp (r w - ν q w)` over the log `w` of the
frailty: with `w = ε x` and `θ = ε ^ 2 s` it tends to the Normal density of variance `s`, and is dominated. -/
structure Near (r q : ℝ → ℝ) : Prop where
  cr : Continuous r
  cq : Continuous q
  dom : ∀ s : ℝ, 0 < s → ∃ g : ℝ → ℝ, Integrable g ∧
    ∀ ε : ℝ, 0 < ε → ε ≤ 1 → ∀ x, exp (r (ε * x) - (q (ε * x) - q 0) / (ε ^ 2 * s)) ≤ g x
  lim : ∀ s : ℝ, 0 < s → ∀ x : ℝ, ∀ ε : ℕ → ℝ, (∀ n, 0 < ε n) → Tendsto ε atTop (𝓝 0) →
    Tendsto (fun n => r (ε n * x) - (q (ε n * x) - q 0) / (ε n ^ 2 * s)) atTop (𝓝 (-(x ^ 2 / (2 * s))))

lemma slow_integrable {s : ℝ} (hs : 0 < s) : Integrable fun x : ℝ => exp (-(x ^ 2 / (2 * (1 + |x|)) / s)) := by
  have h1 := (RecurrentFrailtyGumbel.exp_abs_integrable (show 0 < 1 / (4 * s) by positivity)).const_mul (exp (1 / (4 * s)))
  refine h1.mono' ?_ (ae_of_all _ fun x => ?_)
  · have : Continuous fun x : ℝ => exp (-(x ^ 2 / (2 * (1 + |x|)) / s)) := by
      have d : ∀ x : ℝ, 2 * (1 + |x|) ≠ 0 := fun x => by have := abs_nonneg x; positivity
      have d' : Continuous fun x : ℝ => 2 * (1 + |x|) := by fun_prop
      exact (((continuous_pow 2).div d' d).div_const s).neg.rexp
    exact this.aestronglyMeasurable
  · rw [Real.norm_of_nonneg (exp_pos _).le, ← exp_add, exp_le_exp]
    have h2 : (|x| - 1) / 4 ≤ x ^ 2 / (2 * (1 + |x|)) := by
      have := abs_nonneg x
      rw [div_le_div_iff₀ (by norm_num) (by positivity), ← sq_abs x]; nlinarith
    have h3 : (|x| - 1) / 4 / s ≤ x ^ 2 / (2 * (1 + |x|)) / s := by gcongr
    have e : (|x| - 1) / 4 / s = 1 / (4 * s) * |x| - 1 / (4 * s) := by field_simp
    linarith

lemma scaled_fall {ε s x : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) (hs : 0 < s) :
    x ^ 2 / (2 * (1 + |x|)) / s ≤ fall (ε * x) / (ε ^ 2 * s) := by
  have h1 := fall_ge (ε * x)
  have h2 : x ^ 2 / (2 * (1 + |x|)) ≤ fall (ε * x) / ε ^ 2 := by
    rw [le_div_iff₀ (by positivity)]
    refine le_trans ?_ h1
    rw [abs_mul, abs_of_pos hε, div_mul_eq_mul_div, mul_pow, mul_comm (x ^ 2)]
    have : ε * |x| ≤ |x| := mul_le_of_le_one_left (abs_nonneg x) hε1
    gcongr
  calc _ ≤ fall (ε * x) / ε ^ 2 / s := by gcongr
    _ = _ := by rw [div_div]

lemma gamma_near : Near (fun _ => 0) fun w => exp w - w := by
  have e : ∀ w : ℝ, exp w - w - (exp 0 - 0) = fall w := fun w => by rw [fall, exp_zero]; ring
  refine ⟨continuous_const, by fun_prop, fun s hs => ⟨_, slow_integrable hs, fun ε h0 h1 x => ?_⟩, fun s hs x ε h0 hε => ?_⟩
  · rw [e, zero_sub, exp_le_exp, neg_le_neg_iff]
    exact scaled_fall h0 h1 hs
  · simp only [e, zero_sub]
    have := (fall_limit h0 hε (tendsto_const_nhds (x := x))).div_const s
    refine (this.neg).congr' (Eventually.of_forall fun n => ?_) |>.trans (le_of_eq ?_)
    · show -(fall (ε n * x) / ε n ^ 2 / s) = _; rw [div_div]
    · rw [div_div]

lemma lognormal_near : Near (fun _ => 0) fun w => w ^ 2 / 2 := by
  have e : ∀ (ε s x : ℝ), 0 < ε → ((ε * x) ^ 2 / 2 - 0 ^ 2 / 2) / (ε ^ 2 * s) = x ^ 2 / (2 * s) := fun ε s x h => by
    have : (ε * x) ^ 2 / 2 - 0 ^ 2 / 2 = ε ^ 2 * (x ^ 2 / 2) := by ring
    rw [this, mul_div_mul_left _ _ (by positivity), div_div]
  refine ⟨continuous_const, by fun_prop, fun s hs => ⟨fun x => exp (-(1 / (2 * s)) * x ^ 2),
    integrable_exp_neg_mul_sq (by positivity), fun ε h0 _ x => ?_⟩, fun s hs x ε h0 _ => ?_⟩
  · rw [e _ _ _ h0, zero_sub, exp_le_exp]; exact le_of_eq (by ring)
  · simp only [e _ _ _ (h0 _), zero_sub]; exact tendsto_const_nhds

lemma cosh_fall (w : ℝ) : cosh w - 1 - (cosh 0 - 1) = (fall w + fall (-w)) / 2 := by
  rw [cosh_zero, cosh_eq, fall, fall]; ring

lemma invGauss_near : Near (fun w => -w / 2) fun w => cosh w - 1 := by
  refine ⟨by fun_prop, by fun_prop, fun s hs => ⟨fun x => exp (s / 4) * exp (-(1 / (4 * s)) * x ^ 2),
    (integrable_exp_neg_mul_sq (by positivity)).const_mul _, fun ε h0 h1 x => ?_⟩, fun s hs x ε h0 hε => ?_⟩
  · show exp _ ≤ exp (s / 4) * exp (-(1 / (4 * s)) * x ^ 2)
    rw [← exp_add, exp_le_exp]
    have h2 : (ε * x) ^ 2 / 2 ≤ cosh (ε * x) - 1 - (cosh 0 - 1) := by
      have a1 := RecurrentFrailtySkew.cubic_le_exp (ε * x)
      have a2 := RecurrentFrailtySkew.cubic_le_exp (-(ε * x))
      have a3 : (-(ε * x)) ^ 3 = -(ε * x) ^ 3 := by ring
      rw [neg_sq, a3] at a2
      rw [cosh_zero, cosh_eq]; linarith
    have h3 : x ^ 2 / (2 * s) ≤ (cosh (ε * x) - 1 - (cosh 0 - 1)) / (ε ^ 2 * s) := by
      rw [le_div_iff₀ (by positivity)]
      refine le_trans (le_of_eq ?_) h2
      field_simp
    have h4 : -(ε * x) / 2 ≤ |x| / 2 := by
      have : |ε * x| ≤ |x| := by rw [abs_mul, abs_of_pos h0]; exact mul_le_of_le_one_left (abs_nonneg x) h1
      linarith [neg_abs_le (ε * x)]
    have h5 : |x| / 2 ≤ s / 4 + x ^ 2 / (4 * s) := by
      have h6 : 0 ≤ (s - |x|) ^ 2 / (4 * s) := by positivity
      have h7 : (s - |x|) ^ 2 / (4 * s) = s / 4 - |x| / 2 + x ^ 2 / (4 * s) := by
        rw [← sq_abs x]; field_simp; ring
      linarith
    have h8 : x ^ 2 / (2 * s) = x ^ 2 / (4 * s) + x ^ 2 / (4 * s) := by field_simp; ring
    have h9 : -(1 / (4 * s)) * x ^ 2 = -(x ^ 2 / (4 * s)) := by ring
    linarith
  · simp only [cosh_fall]
    have h1 := fall_limit h0 hε (tendsto_const_nhds (x := x))
    have h2 := fall_limit h0 hε (tendsto_const_nhds (x := -x))
    have h3 := ((h1.add h2).div_const 2).div_const s
    have h4 : Tendsto (fun n => -(ε n * x) / 2) atTop (𝓝 (-(0 * x) / 2)) := ((hε.mul_const x).neg).div_const 2
    have h5 := h4.sub h3
    refine (h5.congr fun n => ?_).trans (le_of_eq ?_)
    · have := h0 n
      rw [mul_neg]; field_simp
    · congr 1; field_simp; ring

/-- The mean over a law of a small variance tends to the mean over a Normal one. -/
lemma mean_limit {law : ℝ → Measure ℝ} {A r q : ℝ → ℝ} (hM : Mixes law A r q) (hN : Near r q) {s : ℝ} (hs : 0 < s)
    {ε : ℕ → ℝ} (h0 : ∀ n, 0 < ε n) (h1 : ∀ n, ε n ≤ 1) (hε : Tendsto ε atTop (𝓝 0)) {f : ℕ → ℝ → ℝ} {f₀ : ℝ → ℝ}
    (hc : ∀ n, Continuous (f n)) (hf0 : ∀ n x, 0 ≤ f n x) (hf1 : ∀ n x, f n x ≤ 1)
    (hlim : ∀ x, Tendsto (fun n => f n x) atTop (𝓝 (f₀ x))) :
    Tendsto (fun n => ∫ u, f n (log u / ε n) ∂(law (ε n ^ 2 * s))) atTop
      (𝓝 ((∫ x, f₀ x * exp (-(x ^ 2 / (2 * s)))) / ∫ x : ℝ, exp (-(x ^ 2 / (2 * s))))) := by
  set D : ℕ → ℝ → ℝ := fun n x => exp (r (ε n * x) - (q (ε n * x) - q 0) / (ε n ^ 2 * s)) with hD
  have hDc : ∀ n, Continuous (D n) := fun n => by
    have := hN.cr; have := hN.cq; simp only [hD]; fun_prop
  obtain ⟨g, hg, hdom⟩ := hN.dom s hs
  -- the mean, over `x`
  have form : ∀ n (k : ℝ → ℝ), ∫ u, k (log u / ε n) ∂(law (ε n ^ 2 * s)) =
      exp (A (1 / (ε n ^ 2 * s)) - q 0 / (ε n ^ 2 * s)) * ε n * ∫ x, k x * D n x := fun n k => by
    have hp := h0 n
    have hν : 0 < 1 / (ε n ^ 2 * s) := by positivity
    have h2 := hM.mean _ hν fun u => k (log u / ε n)
    rw [one_div_one_div] at h2
    rw [h2]
    unfold FrailtyCeiling.inner
    simp only [log_exp]
    set G : ℝ → ℝ := fun w => k (w / ε n) * exp (r w) * exp (-(1 / (ε n ^ 2 * s) * q w)) with hG
    have h3 : ∫ x, G (ε n * x) = |(ε n)⁻¹| • ∫ w, G w := Measure.integral_comp_mul_left G (ε n)
    have h4 : ∀ x, G (ε n * x) = exp (-(q 0 / (ε n ^ 2 * s))) * (k x * D n x) := fun x => by
      simp only [hG, hD]
      rw [mul_div_cancel_left₀ _ hp.ne', mul_assoc, ← exp_add]
      rw [show exp (-(q 0 / (ε n ^ 2 * s))) * (k x * exp (r (ε n * x) - (q (ε n * x) - q 0) / (ε n ^ 2 * s))) =
        k x * (exp (-(q 0 / (ε n ^ 2 * s))) * exp (r (ε n * x) - (q (ε n * x) - q 0) / (ε n ^ 2 * s))) by ring, ← exp_add]
      congr 2; ring
    simp only [h4] at h3
    rw [integral_const_mul, smul_eq_mul, abs_of_pos (inv_pos.2 hp)] at h3
    have h5 : ∫ w, G w = ε n * (exp (-(q 0 / (ε n ^ 2 * s))) * ∫ x, k x * D n x) := by
      rw [h3]; field_simp
    rw [h5, sub_eq_add_neg, exp_add]; ring
  -- the two integrals converge
  have hbound : ∀ n x, |D n x| ≤ g x := fun n x => by
    rw [abs_of_pos (exp_pos _)]; exact hdom _ (h0 n) (h1 n) x
  have hDlim : ∀ x, Tendsto (fun n => D n x) atTop (𝓝 (exp (-(x ^ 2 / (2 * s))))) := fun x => (hN.lim s hs x ε h0 hε).rexp
  have t1 : Tendsto (fun n => ∫ x, f n x * D n x) atTop (𝓝 (∫ x, f₀ x * exp (-(x ^ 2 / (2 * s))))) := by
    refine tendsto_integral_of_dominated_convergence g (fun n => ((hc n).mul (hDc n)).aestronglyMeasurable) hg
      (fun n => ae_of_all _ fun x => ?_) (ae_of_all _ fun x => (hlim x).mul (hDlim x))
    rw [norm_mul, Real.norm_of_nonneg (hf0 n x), Real.norm_eq_abs]
    exact (mul_le_of_le_one_left (abs_nonneg _) (hf1 n x)).trans (hbound n x)
  have t2 : Tendsto (fun n => ∫ x, D n x) atTop (𝓝 (∫ x : ℝ, exp (-(x ^ 2 / (2 * s))))) :=
    tendsto_integral_of_dominated_convergence g (fun n => (hDc n).aestronglyMeasurable) hg
      (fun n => ae_of_all _ fun x => by rw [Real.norm_eq_abs]; exact hbound n x) (ae_of_all _ hDlim)
  have hpos : 0 < ∫ x : ℝ, exp (-(x ^ 2 / (2 * s))) := by
    have e : (fun x : ℝ => exp (-(x ^ 2 / (2 * s)))) = fun x => exp (-(1 / (2 * s)) * x ^ 2) := by ext x; ring_nf
    refine integral_exp_pos ?_
    rw [e]; exact integrable_exp_neg_mul_sq (by positivity)
  refine (t1.div t2 hpos.ne').congr fun n => ?_
  have hF := hM.frailty (ε n ^ 2 * s) (by have := h0 n; positivity)
  have := hF.prob
  have one := form n fun _ => 1
  simp only [one_mul, integral_const, probReal_univ, smul_eq_mul, mul_one] at one
  have hDp : 0 < ∫ x, D n x := integral_exp_pos (hg.mono' (hDc n).aestronglyMeasurable (ae_of_all _ fun x => by
    rw [Real.norm_eq_abs]; exact hbound n x))
  show (∫ x, f n x * D n x) / ∫ x, D n x = _
  rw [form n (f n), div_eq_iff hDp.ne', mul_right_comm, ← one, one_mul]

/-! ## The Normal integral -/

/-- The Normal likelihood that a cluster tends to: `-log (a + s) / 2 - c ^ 2 / 2 (a + s)`, but for `log a / 2`. -/
noncomputable def bell (a c s : ℝ) : ℝ := (log a - log (a + s)) / 2 - c ^ 2 / (2 * (a + s))

lemma normal_integral {a s : ℝ} (ha : 0 < a) (hs : 0 < s) (c : ℝ) :
    (∫ x, exp (-((x + c) ^ 2 / (2 * a))) * exp (-(x ^ 2 / (2 * s)))) / ∫ x : ℝ, exp (-(x ^ 2 / (2 * s))) =
      exp (bell a c s) := by
  have hp : 0 < a + s := by positivity
  set b := (a + s) / (2 * a * s) with hb
  have hb0 : 0 < b := by positivity
  have e1 : ∀ x, exp (-((x + c) ^ 2 / (2 * a))) * exp (-(x ^ 2 / (2 * s))) =
      exp (-(c ^ 2 / (2 * (a + s)))) * exp (-b * (x + c * s / (a + s)) ^ 2) := fun x => by
    rw [← exp_add, ← exp_add]; congr 1; rw [hb]; field_simp; ring
  have e2 : ∀ x : ℝ, exp (-(x ^ 2 / (2 * s))) = exp (-(1 / (2 * s)) * x ^ 2) := fun x => by ring_nf
  simp only [e1]
  simp only [e2]
  rw [integral_const_mul, integral_add_right_eq_self fun x => exp (-b * x ^ 2), integral_gaussian, integral_gaussian,
    mul_div_assoc, ← sqrt_div (by positivity)]
  have e3 : π / b / (π / (1 / (2 * s))) = a / (a + s) := by rw [hb]; field_simp
  have hq : 0 < a / (a + s) := by positivity
  rw [e3, bell, sub_eq_add_neg, exp_add, mul_comm]
  congr 1
  rw [← log_div ha.ne' hp.ne', ← log_sqrt hq.le, exp_log (sqrt_pos.2 hq)]

/-! ## What a cluster adds -/

/-- What a cluster of `D` events at the exposure `T` adds, at the log `l` of the rate. -/
noncomputable def adds (law : ℝ → Measure ℝ) (T : ℝ) (D : ℕ) (l θ : ℝ) : ℝ := D * l + psi (law θ) D (T * exp l)

lemma adds_eq {μ : Measure ℝ} (hμ : IsFrailty μ) {T : ℝ} (hT : 0 < T) {D : ℕ} (hD : 0 < D) (l : ℝ) :
    D * l + psi μ D (T * exp l) = log (∫ u, exp (-(D * fall (log u + l - log (D / T)))) ∂μ) + (D * log (D / T) - D) := by
  have hD' : (0 : ℝ) < D := by exact_mod_cast hD
  have hm := hμ.mass_pos D (show 0 < T * exp l by positivity)
  have e : ∫ u, exp (-(D * fall (log u + l - log (D / T)))) ∂μ =
      exp (D * l - (D * log (D / T) - D)) * mass μ D (T * exp l) := by
    rw [mass, ← integral_const_mul]
    refine integral_congr_ae ?_
    filter_upwards [hμ.pos] with u hu
    have h1 : exp (log u + l - log (D / T)) = u * exp l * T / D := by
      rw [exp_sub, exp_add, exp_log hu, exp_log (by positivity)]; field_simp
    have h2 : u ^ D = exp (D * log u) := by rw [exp_natCast_mul, exp_log hu]
    unfold fall
    rw [h1, h2, ← exp_add, ← exp_add]
    congr 1; field_simp; ring
  rw [e, log_mul (exp_pos _).ne' hm.ne', log_exp, psi]; ring

/-- A ratio that is within `a ε ^ 2` of `e ^ (t ε)`. -/
lemma ratio_limit {a t : ℝ} (ha : 0 < a) {ε ρ : ℕ → ℝ} (h0 : ∀ n, 0 < ε n) (hε : Tendsto ε atTop (𝓝 0))
    (hρ1 : ∀ n, |ρ n - exp (t * ε n)| ≤ a * ε n ^ 2) :
    Tendsto ρ atTop (𝓝 1) ∧ Tendsto (fun n => log (ρ n) / ε n) atTop (𝓝 t) := by
  have hexp : Tendsto (fun n => exp (t * ε n)) atTop (𝓝 1) := by
    have := (hε.const_mul t).rexp; simpa using this
  have hρlim : Tendsto ρ atTop (𝓝 1) := by
    have h2 : Tendsto (fun n => a * ε n ^ 2) atTop (𝓝 0) := by simpa using (hε.pow 2).const_mul a
    have h3 := squeeze_zero_norm (f := fun n => ρ n - exp (t * ε n)) (fun n => by rw [Real.norm_eq_abs]; exact hρ1 n) h2
    simpa using h3.add hexp
  refine ⟨hρlim, ?_⟩
  -- `log ρ - t ε` is of the order of `ε ^ 2`
  have h2 : ∀ᶠ n in atTop, |log (ρ n) - t * ε n| ≤ 4 * a * ε n ^ 2 := by
    filter_upwards [hρlim.eventually (lt_mem_nhds (show (1 / 2 : ℝ) < 1 by norm_num)),
      hexp.eventually (lt_mem_nhds (show (1 / 2 : ℝ) < 1 by norm_num))] with n h3 h4
    have hr : 0 < ρ n := by linarith
    have he := exp_pos (t * ε n)
    have h5 := hρ1 n
    have h7 : 0 ≤ a * ε n ^ 2 := by positivity
    have h6 : log (ρ n) - t * ε n ≤ 2 * (a * ε n ^ 2) := by
      have := log_le_sub_one_of_pos (div_pos hr he)
      rw [log_div hr.ne' he.ne', log_exp] at this
      refine this.trans ?_
      rw [show ρ n / exp (t * ε n) - 1 = (ρ n - exp (t * ε n)) / exp (t * ε n) by field_simp, div_le_iff₀ he]
      have := (abs_le.1 h5).2
      nlinarith
    have h8 : t * ε n - log (ρ n) ≤ 2 * (a * ε n ^ 2) := by
      have := log_le_sub_one_of_pos (div_pos he hr)
      rw [log_div he.ne' hr.ne', log_exp] at this
      refine this.trans ?_
      rw [show exp (t * ε n) / ρ n - 1 = (exp (t * ε n) - ρ n) / ρ n by field_simp, div_le_iff₀ hr]
      have := (abs_le.1 h5).1
      nlinarith
    exact abs_le.2 ⟨by linarith, by linarith⟩
  have h3 : Tendsto (fun n => log (ρ n) / ε n - t) atTop (𝓝 0) := by
    have h4 : Tendsto (fun n => 4 * a * ε n) atTop (𝓝 0) := by simpa using hε.const_mul (4 * a)
    refine squeeze_zero_norm' ?_ h4
    filter_upwards [h2] with n hn
    have hp := h0 n
    rw [Real.norm_eq_abs, show log (ρ n) / ε n - t = (log (ρ n) - t * ε n) / ε n by field_simp, abs_div,
      abs_of_pos hp, div_le_iff₀ hp]
    exact hn.trans (le_of_eq (by ring))
  simpa using h3.add_const t

/-- **The limit** in the proof of Theorem 26. A cluster with the exposure `1 / (e a)` and events next to
`T e ^ (t √e)`, at the level `m √e` and the variance `e s`, with `e = ε ^ 2 → 0`: but for a number that depends on
neither `m` nor `s` it adds a Normal likelihood. -/
lemma adds_limit {law : ℝ → Measure ℝ} {A r q : ℝ → ℝ} (hM : Mixes law A r q) (hN : Near r q) {a : ℝ} (ha : 0 < a)
    (t : ℝ) {ε T : ℕ → ℝ} {D : ℕ → ℕ} (h0 : ∀ n, 0 < ε n) (h1 : ∀ n, ε n ≤ 1) (hε : Tendsto ε atTop (𝓝 0))
    (hT : ∀ n, T n = 1 / (ε n ^ 2 * a)) (hD : ∀ n, 0 < D n) (hDn : ∀ n, |(D n : ℝ) - T n * exp (t * ε n)| ≤ 1)
    (m : ℝ) {s : ℝ} (hs : 0 < s) : Tendsto (fun n => adds law (T n) (D n) (m * ε n) (ε n ^ 2 * s) -
      (D n * log (D n / T n) - D n)) atTop (𝓝 (bell a (m - t) s)) := by
  have hTp : ∀ n, 0 < T n := fun n => by rw [hT]; have := h0 n; positivity
  have hDp : ∀ n, (0 : ℝ) < D n := fun n => by exact_mod_cast hD n
  -- the ratio of the events to the exposure
  obtain ⟨ρ, hρ⟩ : ∃ ρ : ℕ → ℝ, ∀ n, ρ n = D n / T n := ⟨_, fun _ => rfl⟩
  have hρ1 : ∀ n, |ρ n - exp (t * ε n)| ≤ a * ε n ^ 2 := fun n => by
    have e : ρ n - exp (t * ε n) = ((D n : ℝ) - T n * exp (t * ε n)) / T n := by
      rw [hρ]; have := (hTp n).ne'; field_simp
    rw [e, abs_div, abs_of_pos (hTp n), div_le_iff₀ (hTp n)]
    refine (hDn n).trans (le_of_eq ?_)
    rw [hT]; have := h0 n; field_simp
  obtain ⟨hρlim, hlogρ⟩ := ratio_limit ha h0 hε hρ1
  -- `D ε ^ 2 → 1 / a`
  have hDe : Tendsto (fun n => D n * ε n ^ 2) atTop (𝓝 (1 / a)) := by
    refine (hρlim.div_const a).congr fun n => ?_
    rw [hρ, hT]; have := h0 n; field_simp
  obtain ⟨f, hf⟩ : ∃ f : ℕ → ℝ → ℝ, ∀ n x, f n x = exp (-(D n * fall (ε n * (x + m - log (ρ n) / ε n)))) :=
    ⟨_, fun _ _ => rfl⟩
  have flim : ∀ x, Tendsto (fun n => f n x) atTop (𝓝 (exp (-((x + (m - t)) ^ 2 / (2 * a))))) := fun x => by
    have h2 : Tendsto (fun n => x + m - log (ρ n) / ε n) atTop (𝓝 (x + m - t)) := tendsto_const_nhds.sub hlogρ
    have h3 := hDe.mul (fall_limit h0 hε h2)
    have h4 : Tendsto (fun n => -(D n * fall (ε n * (x + m - log (ρ n) / ε n)))) atTop
        (𝓝 (-(1 / a * ((x + m - t) ^ 2 / 2)))) := h3.neg.congr fun n => by
      have := (h0 n).ne'
      congr 1
      rw [mul_assoc, mul_div_cancel₀ _ (pow_ne_zero 2 this)]
    have h5 : -(1 / a * ((x + m - t) ^ 2 / 2)) = -((x + (m - t)) ^ 2 / (2 * a)) := by
      rw [show x + m - t = x + (m - t) by ring]; field_simp
    simp only [hf]
    rw [← h5]; exact h4.rexp
  have key := mean_limit hM hN hs h0 h1 hε (f := f) (f₀ := fun x => exp (-((x + (m - t)) ^ 2 / (2 * a))))
    (fun n => by
      have e : f n = fun x => exp (-(D n * fall (ε n * (x + m - log (ρ n) / ε n)))) := funext (hf n)
      rw [e]
      exact (continuous_const.mul (fall_continuous.comp (by fun_prop))).neg.rexp)
    (fun n x => by rw [hf]; exact (exp_pos _).le)
    (fun n x => by rw [hf]; exact exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg (hDp n).le (fall_nonneg _)))) flim
  rw [normal_integral ha hs] at key
  have hl := key.log (exp_pos _).ne'
  rw [log_exp] at hl
  refine hl.congr fun n => ?_
  have hF := hM.frailty (ε n ^ 2 * s) (by have := h0 n; positivity)
  have e := adds_eq hF (hTp n) (hD n) (m * ε n)
  unfold adds
  rw [e, add_sub_cancel_right]
  have e2 : ∀ u, f n (log u / ε n) = exp (-(D n * fall (log u + m * ε n - log (D n / T n)))) := fun u => by
    have hp := (h0 n).ne'
    rw [hf, hρ]
    congr 4; field_simp
  simp only [e2]

end Surpyval.RecurrentFrailtyManyLimit

#print axioms Surpyval.RecurrentFrailtyManyLimit.adds_limit
