import SurpyvalProofs.Between

/-!
# A Weibull with three peaks

Theorem 7 of `docs/proofs/counting_peaks.rst` (`three_peaks`): 200 units on which the likelihood of a
Weibull has at least three peaks, with shapes between 1/20 and 2/5, between 2/5 and 2, and between 2
and 8.

Three Weibulls, with the shapes 1/8, 1 and 4, are each more likely than every Weibull with a shape on
either side of it out of 1/20, 2/5, 2 and 8. The numbers behind that are enclosed by the tactic
`dyadic_interval`, whose interval arithmetic Lean's kernel checks. (The shapes are not those in the
table of the page. These are easier numbers.)
-/

open Real Set Filter Topology

namespace Surpyval

/-- The 200 units. -/
noncomputable def units200 : List Row :=
  [⟨.failedBy 5, 0, (600 : ℝ), 2⟩,
   ⟨.failedBy 10, 0, (30 : ℝ), 20⟩,
   ⟨.failedBy 10, 0, (600 : ℝ), 4⟩,
   ⟨.failedBy 150, 0, (600 : ℝ), 60⟩,
   ⟨.failedBetween 5 250, 0, (600 : ℝ), 12⟩,
   ⟨.failedBetween 5 250, 2, ⊤, 7⟩,
   ⟨.running 5, 2, ⊤, 65⟩,
   ⟨.running 10, 2, ⊤, 30⟩]

lemma units200_legal : ∀ row ∈ units200, row.Legal := by
  intro row h
  simp only [units200, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_le_coe.mpr (by norm_num)⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_le_coe.mpr (by norm_num)⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_le_coe.mpr (by norm_num)⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_le_coe.mpr (by norm_num)⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, by norm_num, WithTop.coe_le_coe.mpr (by norm_num)⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, by norm_num, le_top⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_lt_top _⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_lt_top _⟩

lemma units200_curved : ∃ row ∈ units200, row.Curved :=
  ⟨⟨.failedBy 5, 0, (600 : ℝ), 2⟩, by simp [units200], WithTop.coe_lt_coe.mpr (by norm_num)⟩

lemma units200_number : (units200.map Row.n).sum = 200 := by
  simp only [units200, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; norm_num

/-! ## The log-likelihood as one expression -/

/-- `aₓ` is the cumulative hazard at the age `x`, and `sₓ` the chance to live longer. -/
noncomputable def eight (a₂ a₅ a₁₀ s₃₀ s₁₅₀ s₂₅₀ s₆₀₀ : ℝ) : ℝ :=
  2 * (log (1 - exp (-a₅)) - log (1 - s₆₀₀)) + 20 * (log (1 - exp (-a₁₀)) - log (1 - s₃₀)) +
  4 * (log (1 - exp (-a₁₀)) - log (1 - s₆₀₀)) + 60 * (log (1 - s₁₅₀) - log (1 - s₆₀₀)) +
  12 * (log (exp (-a₅) - s₂₅₀) - log (1 - s₆₀₀)) + 7 * (log (exp (-a₅) - s₂₅₀) + a₂) -
  65 * (a₅ - a₂) - 30 * (a₁₀ - a₂)

lemma rateLik_units200 {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) :
    rateLik units200 b lam = eight (2 ^ b * lam) (5 ^ b * lam) (10 ^ b * lam)
      (exp (-(30 ^ b * lam))) (exp (-(150 ^ b * lam))) (exp (-(250 ^ b * lam)))
      (exp (-(600 ^ b * lam))) := by
  have s : ∀ x : ℝ, 0 ≤ x → surv (scaleAt b lam) b x = exp (-(x ^ b * lam)) :=
    fun x hx => surv_scaleAt hb hl hx
  simp only [rateLik, logLik, units200, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Row.logLik, Row.seenChance, Row.windowChance, between, surv_zero hb,
    s 2 (by norm_num), s 5 (by norm_num), s 10 (by norm_num), s 30 (by norm_num),
    s 150 (by norm_num), s 250 (by norm_num), s 600 (by norm_num), log_exp, eight]
  ring

/-! ## Every shape has a best scale -/

/-- A continuous function on the numbers above 0 that goes to minus infinity both ways has a highest
value. -/
lemma exists_best_of_tendsto {f : ℝ → ℝ} (hc : ContinuousOn f (Ioi 0))
    (h0 : Tendsto f (𝓝[>] 0) atBot) (h1 : Tendsto f atTop atBot) :
    ∃ m, 0 < m ∧ ∀ x, 0 < x → f x ≤ f m := by
  obtain ⟨a, ha0, ha⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (h0.eventually_lt_atBot (f 1))
  have ha0 : 0 < a := ha0
  obtain ⟨b, hb⟩ := eventually_atTop.mp (h1.eventually_lt_atBot (f 1))
  have ha1 : a ≤ 1 := by
    by_contra hcon
    exact lt_irrefl (f 1) (ha ⟨one_pos, not_le.mp hcon⟩)
  have hb1 : 1 ≤ b := by
    by_contra hcon
    exact lt_irrefl (f 1) (hb 1 (not_le.mp hcon).le)
  obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨1, ha1, hb1⟩
    (hc.mono (fun x (hx : x ∈ Icc a b) => lt_of_lt_of_le ha0 hx.1))
  have h1m : f 1 ≤ f m := hmax ⟨ha1, hb1⟩
  refine ⟨m, lt_of_lt_of_le ha0 hm.1, fun x hx => ?_⟩
  by_cases hxa : x < a
  · exact (le_of_lt (ha ⟨hx, hxa⟩)).trans h1m
  by_cases hxb : b < x
  · exact (hb x hxb.le).le.trans h1m
  exact hmax ⟨not_lt.mp hxa, not_lt.mp hxb⟩

/-- Two ceilings: the one is low for a small rate, the other for a great one. -/
lemma units200_le {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) :
    rateLik units200 b lam ≤ 7 * log (250 ^ b * lam) + 7 * (2 ^ b * lam) ∧
      rateLik units200 b lam ≤ -(65 * (5 ^ b - 2 ^ b)) * lam := by
  rw [rateLik_units200 hb hl]
  have mono : ∀ x y : ℝ, 0 < x → x < y → x ^ b * lam < y ^ b * lam := by
    intro x y hx hxy
    have := rpow_lt_rpow hx.le hxy hb
    gcongr
  have m1 := mono 2 5 (by norm_num) (by norm_num)
  have m2 := mono 5 10 (by norm_num) (by norm_num)
  have m3 := mono 10 30 (by norm_num) (by norm_num)
  have m4 := mono 30 150 (by norm_num) (by norm_num)
  have m5 := mono 150 250 (by norm_num) (by norm_num)
  have m6 := mono 250 600 (by norm_num) (by norm_num)
  have p2 : 0 < (2:ℝ) ^ b * lam := by positivity
  have p5 : 0 < (5:ℝ) ^ b * lam := by positivity
  have p250 : 0 < (250:ℝ) ^ b * lam := by positivity
  have lt1 : ∀ x : ℝ, 0 < x → exp (-x) < 1 := fun x hx => by rw [exp_lt_one_iff]; linarith
  have q5 := lt1 _ p5
  have q600 := exp_lt_exp.mpr (neg_lt_neg m6)
  have q250 := exp_lt_exp.mpr (neg_lt_neg m5)
  have q150 := exp_lt_exp.mpr (neg_lt_neg m4)
  have q30 := exp_lt_exp.mpr (neg_lt_neg m3)
  have q10 := exp_lt_exp.mpr (neg_lt_neg m2)
  have l1 := log_le_log (show 0 < 1 - exp (-(5 ^ b * lam)) by linarith)
    (show 1 - exp (-(5 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have l2 := log_le_log (show 0 < 1 - exp (-(10 ^ b * lam)) by linarith)
    (show 1 - exp (-(10 ^ b * lam)) ≤ 1 - exp (-(30 ^ b * lam)) by linarith)
  have l3 := log_le_log (show 0 < 1 - exp (-(10 ^ b * lam)) by linarith)
    (show 1 - exp (-(10 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have l4 := log_le_log (show 0 < 1 - exp (-(150 ^ b * lam)) by linarith)
    (show 1 - exp (-(150 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have pd : 0 < exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) := by linarith
  have l5 := log_le_log pd
    (show exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) ≤ 1 - exp (-(600 ^ b * lam)) by linarith)
  have l6 := log_le_log pd (show exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) ≤ 250 ^ b * lam by
    linarith [add_one_le_exp (-(250 ^ b * lam))])
  have l7 := log_le_log pd (show exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) ≤
    exp (-(5 ^ b * lam)) by linarith [exp_pos (-(250 ^ b * lam))])
  rw [log_exp] at l7
  unfold eight
  constructor <;> linarith

lemma units200_best : ∀ b, 0 < b → ∃ alpha, 0 < alpha ∧ ∀ a, 0 < a →
    logLik units200 a b ≤ logLik units200 alpha b := by
  intro b hb
  have hgap : 0 < 65 * ((5:ℝ) ^ b - 2 ^ b) := by
    have := rpow_lt_rpow (show (0:ℝ) ≤ 2 by norm_num) (show (2:ℝ) < 5 by norm_num) hb
    linarith
  obtain ⟨f', f'', hf⟩ := falls_sample units200_legal hb
  have hc : ContinuousOn (rateLik units200 b) (Ioi 0) := fun lam hl =>
    (hf lam hl).1.continuousAt.continuousWithinAt
  obtain ⟨m, hm, hmax⟩ := exists_best_of_tendsto hc (by
      have t1 : Tendsto (fun lam : ℝ => 250 ^ b * lam) (𝓝[>] 0) (𝓝[>] 0) := by
        refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
        · have : Tendsto (fun lam : ℝ => (250:ℝ) ^ b * lam) (𝓝 0) (𝓝 (250 ^ b * 0)) :=
            tendsto_id.const_mul _
          rw [mul_zero] at this
          exact this.mono_left nhdsWithin_le_nhds
        · filter_upwards [self_mem_nhdsWithin] with lam hl
          exact mem_Ioi.mpr (mul_pos (show (0:ℝ) < 250 ^ b by positivity) (mem_Ioi.mp hl))
      have t2 : Tendsto (fun lam : ℝ => 7 * ((2:ℝ) ^ b * lam)) (𝓝[>] 0) (𝓝 0) := by
        have : Tendsto (fun lam : ℝ => 7 * ((2:ℝ) ^ b * lam)) (𝓝 0) (𝓝 (7 * (2 ^ b * 0))) :=
          (tendsto_id.const_mul _).const_mul _
        rw [mul_zero, mul_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
      have t3 := ((tendsto_log_nhdsGT_zero.comp t1).const_mul_atBot
        (show (0:ℝ) < 7 by norm_num)).atBot_add t2
      refine tendsto_atBot_mono' _ ?_ t3
      filter_upwards [self_mem_nhdsWithin] with lam hl using (units200_le hb hl).1) (by
      have t : Tendsto (fun lam : ℝ => -(65 * ((5:ℝ) ^ b - 2 ^ b)) * lam) atTop atBot :=
        tendsto_id.const_mul_atTop_of_neg (neg_neg_of_pos hgap)
      refine tendsto_atBot_mono' _ ?_ t
      filter_upwards [eventually_gt_atTop 0] with lam hl using (units200_le hb hl).2)
  refine ⟨scaleAt b m, scaleAt_pos hm, fun a ha => ?_⟩
  have h := hmax (a ^ (-b)) (rpow_pos_of_pos ha _)
  simpa only [rateLik, scaleAt_rate ha hb] using h

/-! ## A ceiling over a line from three points of it -/

/-- A concave function that is as high at `p` as at `p - h` and `p + h` is nowhere higher than twice
its value at `p` less the lower of those two. -/
lemma concave_ceiling {f : ℝ → ℝ} (hf : ConcaveOn ℝ (Ioi 0) f) {p h M : ℝ} (hh : 0 < h) (hp : h < p)
    (h0 : f (p - h) ≤ f p) (h2 : f (p + h) ≤ f p) (hM0 : 2 * f p - f (p - h) < M)
    (hM2 : 2 * f p - f (p + h) < M) : ∀ x, 0 < x → f x < M := by
  -- on the far side of `q` from `r` the function is below the line through the two
  have line : ∀ x q r u : ℝ, 0 < x → 0 < r → 0 ≤ u → q - x = u * (r - q) →
      f x ≤ f q + u * (f q - f r) := by
    intro x q r u hx hr hu he
    have hu1 : 0 < 1 + u := by linarith
    have h := hf.2 hx hr (show (0:ℝ) ≤ 1 / (1 + u) by positivity)
      (show (0:ℝ) ≤ u / (1 + u) by positivity) (by field_simp)
    have e : 1 / (1 + u) * x + u / (1 + u) * r = q := by field_simp; linarith
    simp only [smul_eq_mul] at h
    rw [e] at h
    have h' := mul_le_mul_of_nonneg_left h hu1.le
    have e2 : (1 + u) * (1 / (1 + u) * f x + u / (1 + u) * f r) = f x + u * f r := by field_simp
    rw [e2] at h'
    linarith
  intro x hx
  rcases le_total x p with hxp | hxp
  · by_cases h3 : p - h ≤ x
    · have hu : (p - x) / h ≤ 1 := by rw [div_le_one hh]; linarith
      have h4 := line x p (p + h) ((p - x) / h) hx (by linarith)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_le_mul_of_nonneg_right hu (sub_nonneg.mpr h2)
      linarith
    · have h4 := line x (p - h) p ((p - h - x) / h) hx (by linarith)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_nonneg (show 0 ≤ (p - h - x) / h from div_nonneg (by linarith) hh.le)
        (sub_nonneg.mpr h0)
      linarith
  · by_cases h3 : x ≤ p + h
    · have hu : (x - p) / h ≤ 1 := by rw [div_le_one hh]; linarith
      have h4 := line x p (p - h) ((x - p) / h) hx (by linarith)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_le_mul_of_nonneg_right hu (sub_nonneg.mpr h0)
      linarith
    · have h4 := line x (p + h) p ((x - p - h) / h) hx (by linarith)
        (div_nonneg (by linarith) hh.le) (by field_simp; ring)
      have h5 := mul_nonneg (show 0 ≤ (x - p - h) / h from div_nonneg (by linarith) hh.le)
        (sub_nonneg.mpr h2)
      linarith

/-- From three values on a line, each in an interval. -/
lemma line_below {b p : ℝ} (hb : 0 < b) (hp : 0 < p) {l₀ u₀ l₁ u₁ l₂ u₂ M : ℝ}
    (h₀ : rateLik units200 b (4 / 5 * p) ∈ Icc l₀ u₀) (h₁ : rateLik units200 b p ∈ Icc l₁ u₁)
    (h₂ : rateLik units200 b (6 / 5 * p) ∈ Icc l₂ u₂) (c₀ : u₀ ≤ l₁) (c₂ : u₂ ≤ l₁)
    (m₀ : 2 * u₁ - l₀ < M) (m₂ : 2 * u₁ - l₂ < M) : ∀ a, 0 < a → logLik units200 a b < M := by
  intro a ha
  have hc := sample_concave_rate units200_legal hb
  have e0 : p - p / 5 = 4 / 5 * p := by ring
  have e2 : p + p / 5 = 6 / 5 * p := by ring
  have h := concave_ceiling (f := rateLik units200 b) (M := M) hc (h := p / 5) (p := p)
    (by positivity) (by linarith)
    (by rw [e0]; linarith [h₀.2, h₁.1]) (by rw [e2]; linarith [h₂.2, h₁.1])
    (by rw [e0]; linarith [h₀.1, h₁.2]) (by rw [e2]; linarith [h₂.1, h₁.2])
    (a ^ (-b)) (rpow_pos_of_pos ha _)
  simpa only [rateLik, scaleAt_rate ha hb] using h

/-! ## The numbers -/

lemma tiny {a : ℝ} (h : 40 ≤ a) : exp (-a) ∈ Icc (0:ℝ) (1 / 10 ^ 15) := by
  refine ⟨(exp_pos _).le, (exp_le_exp.mpr (neg_le_neg h)).trans ?_⟩
  dyadic_interval [prec := 60]

lemma power_eq {x : ℝ} (hx : 0 < x) (b : ℝ) : x ^ b = exp (b * log x) := by
  rw [rpow_def_of_pos hx, mul_comm]

/-- With small chances to live beyond 30, their size does not matter. -/
lemma eight_tiny {a₂ a₅ a₁₀ a₃₀ a₁₅₀ a₂₅₀ a₆₀₀ l u : ℝ} (h₃₀ : 40 ≤ a₃₀) (h₁₅₀ : 40 ≤ a₁₅₀)
    (h₂₅₀ : 40 ≤ a₂₅₀) (h₆₀₀ : 40 ≤ a₆₀₀)
    (h : ∀ s ∈ Icc (0:ℝ) (1 / 10 ^ 15), ∀ t ∈ Icc (0:ℝ) (1 / 10 ^ 15),
      ∀ v ∈ Icc (0:ℝ) (1 / 10 ^ 15), ∀ w ∈ Icc (0:ℝ) (1 / 10 ^ 15),
      eight a₂ a₅ a₁₀ s t v w ∈ Icc l u) :
    eight a₂ a₅ a₁₀ (exp (-a₃₀)) (exp (-a₁₅₀)) (exp (-a₂₅₀)) (exp (-a₆₀₀)) ∈ Icc l u :=
  h _ (tiny h₃₀) _ (tiny h₁₅₀) _ (tiny h₂₅₀) _ (tiny h₆₀₀)

/-! The four lines, each at three rates. -/

lemma line0_0 : rateLik units200 (1 / 20) (63 / 125) ∈ Icc (-47.70) (-47.69) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 40]

lemma line0_1 : rateLik units200 (1 / 20) (63 / 100) ∈ Icc (-47.51) (-47.50) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 40]

lemma line0_2 : rateLik units200 (1 / 20) (189 / 250) ∈ Icc (-47.66) (-47.65) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 40]

lemma line1_0 : rateLik units200 (2 / 5) (24 / 125) ∈ Icc (-47.13) (-47.12) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 40]

lemma line1_1 : rateLik units200 (2 / 5) (6 / 25) ∈ Icc (-46.42) (-46.41) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 40]

lemma line1_2 : rateLik units200 (2 / 5) (36 / 125) ∈ Icc (-46.96) (-46.94) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 40]

lemma line2_0 : rateLik units200 (2) (4 / 1205) ∈ Icc (-49.95) (-49.93) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  norm_num only [rpow_ofNat]
  unfold eight; dyadic_interval [prec := 80]

lemma line2_1 : rateLik units200 (2) (1 / 241) ∈ Icc (-49.55) (-49.53) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  norm_num only [rpow_ofNat]
  unfold eight; dyadic_interval [prec := 80]

lemma line2_2 : rateLik units200 (2) (6 / 1205) ∈ Icc (-49.90) (-49.88) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  norm_num only [rpow_ofNat]
  unfold eight; dyadic_interval [prec := 80]

lemma line3_0 : rateLik units200 (8) (1 / 197500000) ∈ Icc (-49.97) (-49.96) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [rpow_ofNat]
  refine eight_tiny (by norm_num) (by norm_num) (by norm_num) (by norm_num) ?_
  intro s hs t ht v hv w hw
  unfold eight; dyadic_interval [prec := 80]

lemma line3_1 : rateLik units200 (8) (1 / 158000000) ∈ Icc (-49.38) (-49.37) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [rpow_ofNat]
  refine eight_tiny (by norm_num) (by norm_num) (by norm_num) (by norm_num) ?_
  intro s hs t ht v hv w hw
  unfold eight; dyadic_interval [prec := 80]

lemma line3_2 : rateLik units200 (8) (3 / 395000000) ∈ Icc (-49.83) (-49.81) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [rpow_ofNat]
  refine eight_tiny (by norm_num) (by norm_num) (by norm_num) (by norm_num) ?_
  intro s hs t ht v hv w hw
  unfold eight; dyadic_interval [prec := 80]

/-! The three points between them. -/

lemma point0 : rateLik units200 (1 / 8) (7 / 16) ∈ Icc (-42.44) (-42.43) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [power_eq (show (0:ℝ) < 2 by norm_num), power_eq (show (0:ℝ) < 5 by norm_num),
    power_eq (show (0:ℝ) < 10 by norm_num), power_eq (show (0:ℝ) < 30 by norm_num),
    power_eq (show (0:ℝ) < 150 by norm_num), power_eq (show (0:ℝ) < 250 by norm_num),
    power_eq (show (0:ℝ) < 600 by norm_num)]
  unfold eight; dyadic_interval [prec := 40]

lemma point1 : rateLik units200 (1) (1 / 36) ∈ Icc (-41.98) (-41.96) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [rpow_one]
  unfold eight; dyadic_interval [prec := 40]

lemma point2 : rateLik units200 (4) (1 / 17700) ∈ Icc (-46.72) (-46.70) := by
  rw [rateLik_units200 (by norm_num) (by norm_num)]
  simp only [rpow_ofNat]
  refine eight_tiny (by norm_num) (by norm_num) (by norm_num) (by norm_num) ?_
  intro s hs t ht v hv w hw
  unfold eight; dyadic_interval [prec := 80]

lemma below0 : ∀ a, 0 < a → logLik units200 a (1 / 20) < -45 :=
  line_below (p := 63 / 100) (by norm_num) (by norm_num)
    (by rw [show (4:ℝ) / 5 * (63 / 100) = 63 / 125 by norm_num]; exact line0_0) line0_1
    (by rw [show (6:ℝ) / 5 * (63 / 100) = 189 / 250 by norm_num]; exact line0_2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

lemma below1 : ∀ a, 0 < a → logLik units200 a (2 / 5) < -45 :=
  line_below (p := 6 / 25) (by norm_num) (by norm_num)
    (by rw [show (4:ℝ) / 5 * (6 / 25) = 24 / 125 by norm_num]; exact line1_0) line1_1
    (by rw [show (6:ℝ) / 5 * (6 / 25) = 36 / 125 by norm_num]; exact line1_2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

lemma below2 : ∀ a, 0 < a → logLik units200 a (2) < -49 :=
  line_below (p := 1 / 241) (by norm_num) (by norm_num)
    (by rw [show (4:ℝ) / 5 * (1 / 241) = 4 / 1205 by norm_num]; exact line2_0) line2_1
    (by rw [show (6:ℝ) / 5 * (1 / 241) = 6 / 1205 by norm_num]; exact line2_2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

lemma below3 : ∀ a, 0 < a → logLik units200 a (8) < -48.6 :=
  line_below (p := 1 / 158000000) (by norm_num) (by norm_num)
    (by rw [show (4:ℝ) / 5 * (1 / 158000000) = 1 / 197500000 by norm_num]; exact line3_0) line3_1
    (by rw [show (6:ℝ) / 5 * (1 / 158000000) = 3 / 395000000 by norm_num]; exact line3_2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-! ## The theorem -/

/-- **Theorem 7.** On these 200 units the likelihood of a Weibull has at least three peaks. Their shapes are
between 1/20 and 2/5, between 2/5 and 2, and between 2 and 8. -/
theorem three_peaks : ∃ a₀ b₀ a₁ b₁ a₂ b₂ : ℝ,
    IsPeak units200 a₀ b₀ ∧ IsPeak units200 a₁ b₁ ∧ IsPeak units200 a₂ b₂ ∧
      1 / 20 < b₀ ∧ b₀ < 2 / 5 ∧ 2 / 5 < b₁ ∧ b₁ < 2 ∧ 2 < b₂ ∧ b₂ < 8 := by
  obtain ⟨a0, b0, h0, l0, u0⟩ := exists_peak_between units200_legal units200_curved units200_best
    (e₀ := 1 / 20) (e₁ := 2 / 5) (beta := 1 / 8) (alpha := scaleAt (1 / 8) (7 / 16))
    (by norm_num) (by norm_num) (by norm_num) (scaleAt_pos (by norm_num))
    (fun a ha => (below0 a ha).trans_le (le_trans (by norm_num) point0.1))
    (fun a ha => (below1 a ha).trans_le (le_trans (by norm_num) point0.1))
  obtain ⟨a1, b1, h1, l1, u1⟩ := exists_peak_between units200_legal units200_curved units200_best
    (e₀ := 2 / 5) (e₁ := 2) (beta := 1) (alpha := scaleAt (1) (1 / 36))
    (by norm_num) (by norm_num) (by norm_num) (scaleAt_pos (by norm_num))
    (fun a ha => (below1 a ha).trans_le (le_trans (by norm_num) point1.1))
    (fun a ha => (below2 a ha).trans_le (le_trans (by norm_num) point1.1))
  obtain ⟨a2, b2, h2, l2, u2⟩ := exists_peak_between units200_legal units200_curved units200_best
    (e₀ := 2) (e₁ := 8) (beta := 4) (alpha := scaleAt (4) (1 / 17700))
    (by norm_num) (by norm_num) (by norm_num) (scaleAt_pos (by norm_num))
    (fun a ha => (below2 a ha).trans_le (le_trans (by norm_num) point2.1))
    (fun a ha => (below3 a ha).trans_le (le_trans (by norm_num) point2.1))
  exact ⟨a0, b0, a1, b1, a2, b2, h0, h1, h2, l0, u0, l1, u1, l2, u2⟩

end Surpyval

#print axioms Surpyval.units200_legal
#print axioms Surpyval.units200_number
#print axioms Surpyval.three_peaks
