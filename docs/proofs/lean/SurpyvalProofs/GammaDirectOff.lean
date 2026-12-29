import SurpyvalProofs.GammaDirectUnit
import SurpyvalProofs.GammaDirectLik

/-!
# What sums that are a little off do to the slopes of a running unit

The first half of Lemma 3 (ii) of `docs/proofs/gamma_direct.rst`. A unit still running needs the means `E[σ]`, `E[ρ]`, `E[σ²]`, `E[σ ρ]`, `E[ρ²]` beyond its age, `σ = β - P` and `ρ = √k e / q`: its first two slopes are `Means.one` and `Means.two` of them (`runOne_means`, `runTwo_means`).
Two ways to have them from sums (`Means.beyond`, `Means.before`): the sums beyond the age over the first of them, or those up to the age taken from what is known over all ages. `means_forms` says what the errors of the means do to the two slopes.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectOff

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaDirectThird GammaDirectUnit GammaDirectLik

/-- `σ = β - P`. -/
noncomputable def sig (κ θ τ : ℝ) : ℝ := beta (exp κ) - pOf κ θ τ

/-- `ρ = √k e / q`. -/
noncomputable def ris (κ θ τ : ℝ) : ℝ := eOf κ θ τ / (√(exp κ) * reach κ)

/-- `σ^i ρ^j`. -/
noncomputable def fac (κ θ : ℝ) (i j : ℕ) (τ : ℝ) : ℝ := sig κ θ τ ^ i * ris κ θ τ ^ j

/-- The five means a running unit needs. -/
structure Means where
  s : ℝ
  x : ℝ
  s2 : ℝ
  sx : ℝ
  x2 : ℝ

namespace Means

/-- The first slope of a unit along `(a, b)`. -/
noncomputable def one (m : Means) (κ a b : ℝ) : ℝ := a * m.s + b * (√(exp κ) * reach κ) * m.x

/-- The second slope. -/
noncomputable def two (m : Means) (κ a b : ℝ) : ℝ :=
  a ^ 2 * (m.s + (m.s2 - spread (exp κ)) - m.s ^ 2) + 2 * a * b * (√(exp κ) * reach κ) * (m.x + m.sx - m.s * m.x) + b ^ 2 * (exp κ * reach κ ^ 2 * (m.x2 - 1 / reach κ ^ 2) - √(exp κ) * reach κ * m.x - exp κ * reach κ ^ 2 * m.x ^ 2)

/-- The true ones. -/
noncomputable def true' (q κ θ : ℝ) : Means :=
  ⟨mean q (fac κ θ 1 0) κ θ, mean q (fac κ θ 0 1) κ θ, mean q (fac κ θ 2 0) κ θ, mean q (fac κ θ 1 1) κ θ, mean q (fac κ θ 0 2) κ θ⟩

/-- From sums `J i j` for `σ^i ρ^j` beyond the age. -/
noncomputable def beyond (J : ℕ → ℕ → ℝ) : Means := ⟨J 1 0 / J 0 0, J 0 1 / J 0 0, J 2 0 / J 0 0, J 1 1 / J 0 0, J 0 2 / J 0 0⟩

/-- From sums up to the age, taken from the whole, and the sum `S` for the chance beyond it: over all ages the means are `0`, `0`, `A`, `0` and `1 / q²`. -/
noncomputable def before (κ : ℝ) (J : ℕ → ℕ → ℝ) (S : ℝ) : Means :=
  ⟨-J 1 0 / S, -J 0 1 / S, spread (exp κ) + (spread (exp κ) * J 0 0 - J 2 0) / S, -J 1 1 / S, 1 / reach κ ^ 2 + (J 0 0 / reach κ ^ 2 - J 0 2) / S⟩

end Means

lemma rootq_pos (κ : ℝ) : 0 < √(exp κ) * reach κ := mul_pos (sqrt_pos.2 (exp_pos κ)) (by linarith [reach_one κ])

lemma ris_e (κ θ τ : ℝ) : eOf κ θ τ = √(exp κ) * reach κ * ris κ θ τ := by unfold ris; exact (mul_div_cancel₀ _ (rootq_pos κ).ne').symm

lemma rootq_sq (κ : ℝ) : (√(exp κ) * reach κ) ^ 2 = exp κ * reach κ ^ 2 := by rw [mul_pow, sq_sqrt (exp_pos κ).le]

/-- `|σ| ≤ Π` and `|ρ| ≤ 2.71 Π`. -/
lemma factors_le (κ θ τ : ℝ) : |sig κ θ τ| ≤ size κ θ τ ∧ |ris κ θ τ| ≤ 2.71 * size κ θ τ := by
  have hk := exp_pos κ
  have p := pOf_nonneg κ θ τ
  obtain ⟨b1, b2⟩ := beta_bounds hk
  constructor
  · unfold sig size; rw [abs_le]; constructor <;> linarith
  · have e := rise_le κ θ τ
    have r := reach_one κ
    have rk := sqrt_pos.2 hk
    have q1 : 1 ≤ √(exp κ) * reach κ := by
      have : 1 / √(exp κ) ≤ reach κ := le_max_right _ _
      rw [div_le_iff₀ rk] at this; linarith
    unfold ris
    rw [abs_div, abs_of_pos (rootq_pos κ), div_le_iff₀ (rootq_pos κ)]
    have s1 : √(2 * exp κ * pOf κ θ τ) = √(exp κ) * √(2 * pOf κ θ τ) := by rw [← sqrt_mul hk.le]; congr 1; ring
    have s2 : √(2 * pOf κ θ τ) ≤ 0.71 * size κ θ τ := by
      refine sqrt_le_iff.2 ⟨by unfold size; linarith, ?_⟩
      unfold size; nlinarith [sq_nonneg (pOf κ θ τ - 1)]
    rw [s1] at e
    have z : 0 ≤ size κ θ τ := by unfold size; linarith
    have t1 : √(exp κ) * √(2 * pOf κ θ τ) ≤ √(exp κ) * reach κ * (0.71 * size κ θ τ) := by
      have : √(exp κ) ≤ √(exp κ) * reach κ := le_mul_of_one_le_right rk.le r
      exact mul_le_mul this s2 (sqrt_nonneg _) (rootq_pos κ).le
    have t2 : 2 * pOf κ θ τ ≤ √(exp κ) * reach κ * (2 * size κ θ τ) := by
      have : 2 * pOf κ θ τ ≤ 2 * size κ θ τ := by unfold size; linarith
      exact this.trans (le_mul_of_one_le_left (by linarith) q1)
    linarith

lemma continuous_fac (κ θ : ℝ) (i j : ℕ) : Continuous (fac κ θ i j) := by
  have := continuous_pOf κ θ
  have := continuous_eOf κ θ
  unfold fac sig ris; fun_prop

lemma fac_le (κ θ : ℝ) (i j : ℕ) (τ : ℝ) : |fac κ θ i j τ| ≤ 2.71 ^ j * size κ θ τ ^ (i + j) := by
  obtain ⟨h1, h2⟩ := factors_le κ θ τ
  have h0 : 0 ≤ size κ θ τ := (abs_nonneg _).trans h1
  unfold fac
  rw [abs_mul, abs_pow, abs_pow, pow_add]
  calc _ ≤ size κ θ τ ^ i * (2.71 * size κ θ τ) ^ j := by gcongr
    _ = _ := by rw [mul_pow]; ring

lemma good_fac (κ θ : ℝ) {i j : ℕ} (h : i + j ≤ 3) : Good κ θ (fac κ θ i j) := ⟨continuous_fac κ θ i j, 2.71 ^ j, fun τ => (fac_le κ θ i j τ).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (size_one κ θ τ) h) (by positivity))⟩

/-- The first slope of a running unit. -/
lemma runOne_means (q a b κ θ : ℝ) : runOne q a b κ θ = (Means.true' q κ θ).one κ a b := by
  have e : gOne a b κ θ = fun τ => a * fac κ θ 1 0 τ + b * (√(exp κ) * reach κ) * fac κ θ 0 1 τ := by
    funext τ; unfold gOne fac sig; rw [ris_e]; ring
  unfold runOne Means.one Means.true'
  rw [e, mean_add ((good_fac κ θ (by norm_num)).smul _) ((good_fac κ θ (by norm_num)).smul _), mean_smul, mean_smul]

/-- The second. -/
lemma runTwo_means (q a b κ θ : ℝ) : runTwo q a b κ θ = (Means.true' q κ θ).two κ a b := by
  set y := √(exp κ) * reach κ with hy
  have hr : reach κ ≠ 0 := by linarith [reach_one κ]
  have e : (fun τ => gTwo a b κ θ τ + gOne a b κ θ τ ^ 2) = fun τ => ((a ^ 2 * fac κ θ 1 0 τ + (2 * a * b * y - b ^ 2 * y) * fac κ θ 0 1 τ) + (a ^ 2 * fac κ θ 2 0 τ + 2 * a * b * y * fac κ θ 1 1 τ)) +
      (b ^ 2 * y ^ 2 * fac κ θ 0 2 τ + (-(a ^ 2 * spread (exp κ)) - b ^ 2 * exp κ)) := by
    funext τ; unfold gTwo gOne fac sig; rw [ris_e, ← hy]; ring
  rw [runTwo_eq, runOne_means, e]
  have g : ∀ {i j : ℕ}, i + j ≤ 3 → ∀ x, Good κ θ fun τ => x * fac κ θ i j τ := fun h x => (good_fac κ θ h).smul x
  have g1 := g (i := 1) (j := 0) (by norm_num)
  have g2 := g (i := 0) (j := 1) (by norm_num)
  have g3 := g (i := 2) (j := 0) (by norm_num)
  have g4 := g (i := 1) (j := 1) (by norm_num)
  have g5 := g (i := 0) (j := 2) (by norm_num)
  rw [mean_add (((g1 _).add (g2 _)).add ((g3 _).add (g4 _))) ((g5 _).add (good_const _)), mean_add ((g1 _).add (g2 _)) ((g3 _).add (g4 _)), mean_add (g1 _) (g2 _), mean_add (g3 _) (g4 _), mean_add (g5 _) (good_const _),
    mean_const, mean_smul, mean_smul, mean_smul, mean_smul, mean_smul]
  unfold Means.two Means.one Means.true'
  simp only
  rw [← rootq_sq, ← hy]
  have e3 : y ^ 2 * (1 / reach κ ^ 2) = exp κ := by rw [hy, rootq_sq]; field_simp
  linear_combination b ^ 2 * e3

/-! ## A quotient of two numbers that are off -/

lemma quot_off {T Th X Xh x y M : ℝ} (hT : 0 < T) (h1 : |Th - T| ≤ y * T) (h2 : |Xh - X| ≤ x * T) (hM : |X| ≤ M * T) (hy : y ≤ 1 / 10000) : |Xh / Th - X / T| ≤ 1.0002 * (x + M * y) := by
  have hTh : (1 - 1 / 10000) * T ≤ Th := by
    have := (abs_le.1 h1).1
    have := mul_le_mul_of_nonneg_right hy hT.le
    linarith
  have hTh0 : 0 < Th := by linarith
  have hx : 0 ≤ x := by by_contra hc; have := mul_neg_of_neg_of_pos (not_le.1 hc) hT; linarith [abs_nonneg (Xh - X)]
  have hy0 : 0 ≤ y := by by_contra hc; have := mul_neg_of_neg_of_pos (not_le.1 hc) hT; linarith [abs_nonneg (Th - T)]
  have hM0 : 0 ≤ M := by by_contra hc; have := mul_neg_of_neg_of_pos (not_le.1 hc) hT; linarith [abs_nonneg X]
  have e : Xh / Th - X / T = ((Xh - X) * T - X * (Th - T)) / (Th * T) := by field_simp; ring
  rw [e, abs_div, abs_of_pos (mul_pos hTh0 hT), div_le_iff₀ (mul_pos hTh0 hT)]
  have n : |(Xh - X) * T - X * (Th - T)| ≤ x * T * T + M * T * (y * T) := by
    refine (abs_sub _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul, abs_of_pos hT]; exact mul_le_mul_of_nonneg_right h2 hT.le
    · rw [abs_mul]; exact mul_le_mul hM h1 (abs_nonneg _) (by positivity)
  refine n.trans ?_
  have c : T ≤ 1.0002 * Th := by linarith
  have : (x + M * y) * T * T ≤ (x + M * y) * T * (1.0002 * Th) := mul_le_mul_of_nonneg_left c (by positivity)
  linarith

/-! ## From the means to the two slopes -/

/-- The product of two errors is next to nothing. -/
lemma errors_product {V₁ V₂ η c d c' d' : ℝ} (hV₁ : 0 ≤ V₁) (hη : 0 ≤ η) (hη1 : η ≤ 1 / 10 ^ 6) (l1 : V₁ ≤ V₂) (l3 : V₁ ^ 2 ≤ 1 / 10 ^ 5 * V₂) (h1 : 0 ≤ c) (h2 : 0 ≤ d) (h3 : 0 ≤ c') (h4 : 0 ≤ d')
    (i1 : c * c' ≤ 14) (i2 : c * d' + d * c' ≤ 200) (i3 : d * d' ≤ 400) : (c * V₁ + d * η) * (c' * V₁ + d' * η) ≤ 0.001 * V₂ + 0.001 * η := by
  have eηη : η ^ 2 ≤ 1 / 10 ^ 6 * η := by rw [pow_two]; exact mul_le_mul_of_nonneg_right hη1 hη
  have eVη : V₁ * η ≤ 1 / 10 ^ 6 * V₂ := by have := mul_le_mul_of_nonneg_left hη1 hV₁; linarith
  have x1 : c * c' * V₁ ^ 2 ≤ 14 * V₁ ^ 2 := mul_le_mul_of_nonneg_right i1 (by positivity)
  have x2 : (c * d' + d * c') * (V₁ * η) ≤ 200 * (V₁ * η) := mul_le_mul_of_nonneg_right i2 (by positivity)
  have x3 : d * d' * η ^ 2 ≤ 400 * η ^ 2 := mul_le_mul_of_nonneg_right i3 (by positivity)
  have e : (c * V₁ + d * η) * (c' * V₁ + d' * η) = c * c' * V₁ ^ 2 + (c * d' + d * c') * (V₁ * η) + d * d' * η ^ 2 := by ring
  rw [e]; linarith

lemma error_times {u v E c c' d' V₁ V₂ η : ℝ} (hV₁ : 0 ≤ V₁) (hη : 0 ≤ η) (hE : 0 ≤ E) (l2 : E * V₁ ≤ V₂) (l4 : E * η ≤ 3.01 * η) (hc : 0 ≤ c) (hc' : 0 ≤ c') (hd' : 0 ≤ d') (h1 : |u| ≤ c * E) (h2 : |v| ≤ c' * V₁ + d' * η) :
    |u * v| ≤ c * c' * V₂ + 3.01 * c * d' * η := by
  rw [abs_mul]
  refine (mul_le_mul h1 h2 (abs_nonneg _) (by positivity)).trans ?_
  have x1 := mul_le_mul_of_nonneg_left l2 (mul_nonneg hc hc')
  have x2 := mul_le_mul_of_nonneg_left l4 (mul_nonneg hc hd')
  linarith

/-- The errors of the means: `V₁`, `V₂` are those of the sums times the means of `Π` and `Π²`, and `η` is an error that does not shrink with them. -/
structure Errors (m h : Means) (E V₁ V₂ η : ℝ) : Prop where
  V0 : 0 ≤ V₁
  η0 : 0 ≤ η
  η1 : η ≤ 1 / 10 ^ 6
  E0 : 0 ≤ E
  l1 : V₁ ≤ V₂
  l2 : E * V₁ ≤ V₂
  l3 : V₁ ^ 2 ≤ 1 / 10 ^ 5 * V₂
  l4 : E * η ≤ 3.01 * η
  ms : |m.s| ≤ E
  mx : |m.x| ≤ 2.71 * E
  es : |h.s - m.s| ≤ 2.01 * V₁ + 8.2 * η
  ex : |h.x - m.x| ≤ 3.73 * V₁ + 18.5 * η
  es2 : |h.s2 - m.s2| ≤ 3.03 * V₂ + 23 * η
  esx : |h.sx - m.sx| ≤ 3.73 * V₂ + 51 * η
  ex2 : |h.x2 - m.x2| ≤ 9.38 * V₂ + 138 * η

section Forms

variable {m h : Means} {κ a b E V₁ V₂ η : ℝ}

lemma rooted (κ a b : ℝ) : |a| ≤ 1.4143 * √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) ∧ |b * √(exp κ)| ≤ √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) := by
  have hk := exp_pos κ
  have hA := (spread_bounds hk).1
  have L0 : 0 ≤ spread (exp κ) * a ^ 2 + exp κ * b ^ 2 := by positivity
  constructor
  · refine abs_le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, sq_sqrt L0]; nlinarith [sq_nonneg a, mul_nonneg hk.le (sq_nonneg b)]
  · refine abs_le_of_sq_le_sq ?_ (sqrt_nonneg _)
    rw [mul_pow, sq_sqrt L0, sq_sqrt hk.le]; nlinarith [sq_nonneg a]

/-- What the errors do to the first slope. -/
lemma Errors.one (H : Errors m h E V₁ V₂ η) : |h.one κ a b - m.one κ a b| ≤ reach κ * (6.7 * V₁ + 31 * η) * √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) := by
  obtain ⟨a1, b1⟩ := rooted κ a b
  have r := reach_one κ
  have hV₁ := H.V0
  have hη := H.η0
  set l := √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) with hl
  have l0 : 0 ≤ l := sqrt_nonneg _
  have e : h.one κ a b - m.one κ a b = a * (h.s - m.s) + b * √(exp κ) * (reach κ * (h.x - m.x)) := by unfold Means.one; ring
  rw [e]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul (b * √(exp κ)), abs_mul (reach κ), abs_of_pos (by linarith : 0 < reach κ)]
  have t1 : |a| * |h.s - m.s| ≤ 1.4143 * l * (reach κ * (2.01 * V₁ + 8.2 * η)) := mul_le_mul a1 (H.es.trans (le_mul_of_one_le_left (by positivity) r)) (abs_nonneg _) (by positivity)
  have t2 : |b * √(exp κ)| * (reach κ * |h.x - m.x|) ≤ l * (reach κ * (3.73 * V₁ + 18.5 * η)) := mul_le_mul b1 (mul_le_mul_of_nonneg_left H.ex (by linarith)) (by positivity) l0
  have t3 : 0 ≤ l * reach κ * V₁ := by positivity
  have t4 : 0 ≤ l * reach κ * η := by positivity
  linarith

/-- The three entries of the second slopes. -/
lemma Errors.entries (H : Errors m h E V₁ V₂ η) {c : ℝ} (hc : |c| ≤ 1) : |(h.s + h.s2 - h.s ^ 2) - (m.s + m.s2 - m.s ^ 2)| ≤ 9.11 * V₂ + 81 * η ∧ |(h.x + h.sx - h.s * h.x) - (m.x + m.sx - m.s * m.x)| ≤ 16.69 * V₂ + 193 * η ∧
    |(h.x2 - c * h.x - h.x ^ 2) - (m.x2 - c * m.x - m.x ^ 2)| ≤ 33.4 * V₂ + 460 * η := by
  obtain ⟨V0, η0, η1, E0, l1, l2, l3, l4, ms, mx, es, ex, es2, esx, ex2⟩ := H
  have pp : ∀ {u v c d c' d' : ℝ}, 0 ≤ c → 0 ≤ d → 0 ≤ c' → 0 ≤ d' → c * c' ≤ 14 → c * d' + d * c' ≤ 200 → d * d' ≤ 400 → |u| ≤ c * V₁ + d * η → |v| ≤ c' * V₁ + d' * η → |u * v| ≤ 0.001 * V₂ + 0.001 * η :=
    fun h1 h2 h3 h4 i1 i2 i3 hu hv => by rw [abs_mul]; exact (mul_le_mul hu hv (abs_nonneg _) (by positivity)).trans (errors_product V0 η0 η1 l1 l3 h1 h2 h3 h4 i1 i2 i3)
  have dss := pp (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) es es
  have dsx := pp (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) es ex
  have dxx := pp (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) ex ex
  have ms' : |m.s| ≤ 1 * E := by rwa [one_mul]
  have m1 := error_times V0 η0 E0 l2 l4 (by norm_num) (by norm_num) (by norm_num) ms' es
  have m2 := error_times V0 η0 E0 l2 l4 (by norm_num) (by norm_num) (by norm_num) ms' ex
  have m3 := error_times V0 η0 E0 l2 l4 (by norm_num) (by norm_num) (by norm_num) mx es
  have m4 := error_times V0 η0 E0 l2 l4 (by norm_num) (by norm_num) (by norm_num) mx ex
  have cx : |c * (h.x - m.x)| ≤ 3.73 * V₁ + 18.5 * η := by rw [abs_mul]; exact (mul_le_of_le_one_left (abs_nonneg _) hc).trans ex
  rw [abs_le] at es ex es2 esx ex2 dss dsx dxx m1 m2 m3 m4 cx
  refine ⟨abs_le.2 ⟨?_, ?_⟩, abs_le.2 ⟨?_, ?_⟩, abs_le.2 ⟨?_, ?_⟩⟩ <;> linarith

/-- What the errors do to the second slope. -/
lemma Errors.two (H : Errors m h E V₁ V₂ η) : |h.two κ a b - m.two κ a b| ≤ reach κ ^ 2 * (99.6 * V₂ + 1200 * η) * (spread (exp κ) * a ^ 2 + exp κ * b ^ 2) := by
  have hk := exp_pos κ
  have r := reach_one κ
  obtain ⟨a1, b1⟩ := rooted κ a b
  have V₂0 : 0 ≤ V₂ := H.V0.trans H.l1
  have hη := H.η0
  have hy0 : 0 < √(exp κ) := sqrt_pos.2 hk
  have yy : √(exp κ) ^ 2 = exp κ := sq_sqrt hk.le
  have q1 : 1 ≤ √(exp κ) * reach κ := by
    have : 1 / √(exp κ) ≤ reach κ := le_max_right _ _
    rw [div_le_iff₀ hy0] at this; linarith
  have L0 : 0 ≤ spread (exp κ) * a ^ 2 + exp κ * b ^ 2 := by have := (spread_bounds hk).1; positivity
  have ll := sq_sqrt L0
  obtain ⟨e11, e12, e22⟩ := H.entries (c := 1 / (√(exp κ) * reach κ)) (by rw [abs_of_pos (by positivity), div_le_one (by positivity)]; exact q1)
  have e : h.two κ a b - m.two κ a b = a * a * ((h.s + h.s2 - h.s ^ 2) - (m.s + m.s2 - m.s ^ 2)) + 2 * (a * (b * √(exp κ))) * (reach κ * ((h.x + h.sx - h.s * h.x) - (m.x + m.sx - m.s * m.x))) +
      b * √(exp κ) * (b * √(exp κ)) * (reach κ ^ 2 * ((h.x2 - 1 / (√(exp κ) * reach κ) * h.x - h.x ^ 2) - (m.x2 - 1 / (√(exp κ) * reach κ) * m.x - m.x ^ 2))) := by
    unfold Means.two
    generalize √(exp κ) = y at *
    rw [← yy]
    have : reach κ ≠ 0 := by linarith
    field_simp; ring
  rw [e]
  generalize (h.s + h.s2 - h.s ^ 2) - (m.s + m.s2 - m.s ^ 2) = d1 at *
  generalize (h.x + h.sx - h.s * h.x) - (m.x + m.sx - m.s * m.x) = d2 at *
  generalize (h.x2 - 1 / (√(exp κ) * reach κ) * h.x - h.x ^ 2) - (m.x2 - 1 / (√(exp κ) * reach κ) * m.x - m.x ^ 2) = d3 at *
  clear e
  rw [← ll]
  generalize √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) = l at *
  generalize b * √(exp κ) = c at *
  generalize reach κ = q at *
  have l0 : 0 ≤ l := (abs_nonneg _).trans b1
  have q0 : 0 ≤ q := by linarith
  have qq : 1 ≤ q ^ 2 := one_le_pow₀ r
  have q2 : q ≤ q ^ 2 := by nlinarith
  have t1 : |a * a * d1| ≤ 1.4143 * l * (1.4143 * l) * (q ^ 2 * (9.11 * V₂ + 81 * η)) := by
    rw [abs_mul, abs_mul a a]
    exact mul_le_mul (mul_le_mul a1 a1 (abs_nonneg _) (by positivity)) (e11.trans (le_mul_of_one_le_left (by positivity) qq)) (abs_nonneg _) (by positivity)
  have t2 : |2 * (a * c) * (q * d2)| ≤ 2 * (1.4143 * l * l) * (q ^ 2 * (16.69 * V₂ + 193 * η)) := by
    rw [abs_mul, abs_mul 2, abs_mul a, abs_mul q, abs_two, abs_of_nonneg q0]
    exact mul_le_mul (mul_le_mul_of_nonneg_left (mul_le_mul a1 b1 (abs_nonneg _) (by positivity)) (by norm_num)) (mul_le_mul q2 e12 (abs_nonneg _) (by positivity)) (by positivity) (by positivity)
  have t3 : |c * c * (q ^ 2 * d3)| ≤ l * l * (q ^ 2 * (33.4 * V₂ + 460 * η)) := by
    rw [abs_mul, abs_mul c, abs_mul (q ^ 2), abs_of_nonneg (by positivity : 0 ≤ q ^ 2)]
    exact mul_le_mul (mul_le_mul b1 b1 (abs_nonneg _) l0) (mul_le_mul_of_nonneg_left e22 (by positivity)) (by positivity) (by positivity)
  refine (abs_add_le _ _).trans ((add_le_add ((abs_add_le _ _).trans (add_le_add t1 t2)) t3).trans ?_)
  have z1 : 0 ≤ q ^ 2 * l ^ 2 * V₂ := by positivity
  have z2 : 0 ≤ q ^ 2 * l ^ 2 * η := by positivity
  linarith

end Forms

end Surpyval.GammaDirectOff
