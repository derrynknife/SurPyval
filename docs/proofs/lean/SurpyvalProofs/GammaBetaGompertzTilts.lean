import SurpyvalProofs.GammaDirectLik
import SurpyvalProofs.GammaBetaGompertzOnePath

/-!
# More running units than failures: one peak, from an inequality on the Gamma

Lemma 8 of `docs/proofs/gamma_beta_gompertz.rst`. The rows of a Gamma are exact failures, one at least, and units still running, with any weights. `Tilted k s` is what the lemma asks at the shape `k` and the direction `(1, s)` of `(k, log r)`: numbers `α` and `λ`
with (i) and (ii) of the page. If it holds for every `k > 0` and every `s`, a point at which the log-likelihood has no slope is strictly the highest of all (`gamma_one_peak_of_tilts`), and its second slopes there are those of a strict peak
(`gamma_strict_peak_of_tilts`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzTilts

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaBetaGompertzExists GammaDirectRunning GammaDirectLik GammaBetaGompertzOnePath

/-! ## Lemma 8's conditions -/

/-- `E[f(X) | X > q]` for `X` with the Gamma law of the shape `k` and the rate 1. -/
noncomputable def condMean (k q : ℝ) (f : ℝ → ℝ) : ℝ := (∫ x in Ioi q, f x * gammaDens k 1 x) / gammaSurv k 1 q

/-- `Var(f(X) | X > q)`. -/
noncomputable def condVar (k q : ℝ) (f : ℝ → ℝ) : ℝ := condMean k q fun x => (f x - condMean k q f) ^ 2

/-- `e(x) = ψ' - 2 s + s² x - α (log x - ψ) + λ (k - x)`. -/
noncomputable def tiltE (k s α lam x : ℝ) : ℝ := deriv psi k - 2 * s + s ^ 2 * x - α * (log x - psi k) + lam * (k - x)

/-- (i) and (ii) of Lemma 8 hold for some `α` and `λ`; `W = log X - s X`. -/
def Tilted (k s : ℝ) : Prop := ∃ α lam, (∀ x, 0 < x → 0 < tiltE k s α lam x) ∧ ∀ q, 0 < q → condVar k q (fun x => log x - s * x) ≤ condMean k q (tiltE k s α lam)

/-! ## From the ages in the unit `1 / r` to the logs of the ages -/

lemma condMean_eq {c : ℝ} (hc : 0 < c) (κ θ : ℝ) (f : ℝ → ℝ) : condMean (exp κ) (exp (κ - θ) * c) f = mean (log c) (fun τ => f (exp (κ - θ) * exp τ)) κ θ := by
  have hk := exp_pos κ
  have hr := exp_pos (κ - θ)
  have key : ∀ f : ℝ → ℝ, (∫ x in Ioi (exp (κ - θ) * c), f x * gammaDens (exp κ) 1 x) = cut (log c) (fun τ => f (exp (κ - θ) * exp τ)) κ θ := fun f => by
    have h := integral_image_eq_integral_abs_deriv_smul (s := Ioi (log (exp (κ - θ) * c / exp (κ - θ)))) measurableSet_Ioi (fun w _ => (hasDerivAt_age (exp (κ - θ)) w).hasDerivWithinAt) (injective_age hr).injOn
      (fun x => f x * gammaDens (exp κ) 1 x)
    rw [image_age hr (by positivity), mul_div_cancel_left₀ _ hr.ne'] at h
    rw [h]; unfold cut
    refine setIntegral_congr_fun measurableSet_Ioi fun τ _ => ?_
    have hx : 0 < exp (κ - θ) * exp τ := by positivity
    have g := gammaDens_scaled hk one_pos hx
    have e : exp (κ - θ) * exp τ * 1 / exp κ = exp (τ - θ) := by rw [mul_one, ← exp_add, ← exp_sub]; congr 1; ring
    rw [e, log_exp] at g
    have e2 : exp (gOf κ θ τ) = core (exp κ) (τ - θ) / bigN (exp κ) := by
      unfold gOf core pOf; rw [exp_sub, exp_neg (log _), exp_log (bigN_pos hk), exp_neg]; field_simp
    simp only [smul_eq_mul, abs_of_pos hx]
    rw [e2, ← g]; ring
  have s : gammaSurv (exp κ) 1 (exp (κ - θ) * c) = cut (log c) (fun _ => 1) κ θ := by
    have := key fun _ => 1
    simp only [one_mul] at this; simpa [cut, gammaSurv] using this
  unfold condMean mean; rw [key, s]

section Point

variable (κ θ τ a b : ℝ)

/-- `x = r e^τ`, the age in the unit `1 / r`. -/
lemma point_logs : log (exp (κ - θ) * exp τ) = κ - θ + τ ∧ eOf κ θ τ = exp (κ - θ) * exp τ - exp κ ∧ pOf κ θ τ = exp (κ - θ) * exp τ - exp κ - exp κ * (τ - θ) := by
  have e : exp κ * exp (τ - θ) = exp (κ - θ) * exp τ := by rw [← exp_add, ← exp_add]; congr 1; ring
  refine ⟨by rw [log_mul (exp_ne_zero _) (exp_ne_zero _), log_exp, log_exp], ?_, ?_⟩
  · unfold eOf; rw [mul_sub, e, mul_one]
  · unfold pOf phi; rw [← e]; ring

/-- The slope of `g` in `κ` is `k (log x - ψ) + k - x`, and in `θ` it is `x - k`. -/
lemma point_one : gOne 1 0 κ θ τ = exp κ * (log (exp (κ - θ) * exp τ) - psi (exp κ)) + exp κ - exp (κ - θ) * exp τ ∧ gOne 0 1 κ θ τ = exp (κ - θ) * exp τ - exp κ := by
  obtain ⟨h1, h2, h3⟩ := point_logs κ θ τ
  unfold gOne; rw [h1, h2, h3]; unfold beta; rw [log_exp]
  constructor <;> ring

/-- Minus the second slope of `g`, by the direction `(1, s)` of `(k, log r)`, `s = (a - b) / (k a)`. -/
lemma point_two (ha : a ≠ 0) (α lam : ℝ) : -gTwo a b κ θ τ = (exp κ * a) ^ 2 * tiltE (exp κ) ((a - b) / (exp κ * a)) α lam (exp (κ - θ) * exp τ) +
    ((exp κ * a ^ 2 * α - a ^ 2) * gOne 1 0 κ θ τ + (exp κ * a ^ 2 * α - a ^ 2 + (exp κ * a) ^ 2 * lam) * gOne 0 1 κ θ τ) := by
  obtain ⟨o1, o2⟩ := point_one κ θ τ
  obtain ⟨h1, h2, h3⟩ := point_logs κ θ τ
  have hk := (exp_pos κ).ne'
  rw [o1, o2]
  unfold gTwo tiltE; rw [h2, h3, h1]; unfold beta spread; rw [log_exp]
  field_simp; ring

/-- The first slope of `g` is `k a W` and a number that is the same at every age. -/
lemma point_w (ha : a ≠ 0) : gOne a b κ θ τ = exp κ * a * (log (exp (κ - θ) * exp τ) - (a - b) / (exp κ * a) * (exp (κ - θ) * exp τ)) + (-(exp κ * a * psi (exp κ)) + (a - b) * exp κ) := by
  obtain ⟨o1, o2⟩ := point_one κ θ τ
  have hk := (exp_pos κ).ne'
  rw [gOne_linear, o1, o2]; field_simp; ring

end Point

/-! ## A running unit -/

/-- Minus the second slope of a running unit, in the same terms. -/
lemma running_two {c : ℝ} (hc : 0 < c) (κ θ a b : ℝ) (ha : a ≠ 0) (α lam : ℝ) : -runTwo (log c) a b κ θ =
    (exp κ * a) ^ 2 * (condMean (exp κ) (exp (κ - θ) * c) (tiltE (exp κ) ((a - b) / (exp κ * a)) α lam) - condVar (exp κ) (exp (κ - θ) * c) fun x => log x - (a - b) / (exp κ * a) * x) +
    ((exp κ * a ^ 2 * α - a ^ 2) * runOne (log c) 1 0 κ θ + (exp κ * a ^ 2 * α - a ^ 2 + (exp κ * a) ^ 2 * lam) * runOne (log c) 0 1 κ θ) := by
  have hka : exp κ * a ≠ 0 := mul_ne_zero (exp_pos κ).ne' ha
  obtain ⟨h1, h2, -, -, -, -⟩ := good_slopes a b κ θ
  have g10 := (good_slopes 1 0 κ θ).1
  have g01 := (good_slopes 0 1 κ θ).1
  set s := (a - b) / (exp κ * a) with hs
  set u := exp κ * a ^ 2 * α - a ^ 2 with hu
  set v := u + (exp κ * a) ^ 2 * lam with hv
  -- the mean of `e`
  have e1 : (fun τ => tiltE (exp κ) s α lam (exp (κ - θ) * exp τ)) = fun τ => 1 / (exp κ * a) ^ 2 * (-1 * gTwo a b κ θ τ + (-u * gOne 1 0 κ θ τ + -v * gOne 0 1 κ θ τ)) := by
    funext τ
    have := point_two κ θ τ a b ha α lam
    rw [← hs, ← hu, ← hv] at this
    rw [show -1 * gTwo a b κ θ τ + (-u * gOne 1 0 κ θ τ + -v * gOne 0 1 κ θ τ) = (exp κ * a) ^ 2 * tiltE (exp κ) s α lam (exp (κ - θ) * exp τ) by linarith]
    field_simp
  have m1 : condMean (exp κ) (exp (κ - θ) * c) (tiltE (exp κ) s α lam) = 1 / (exp κ * a) ^ 2 * (-1 * mean (log c) (gTwo a b κ θ) κ θ + (-u * runOne (log c) 1 0 κ θ + -v * runOne (log c) 0 1 κ θ)) := by
    rw [condMean_eq hc, e1, mean_smul, mean_add (h2.smul _) ((g10.smul _).add (g01.smul _)), mean_add (g10.smul _) (g01.smul _), mean_smul, mean_smul, mean_smul]; rfl
  -- the variance of `W`
  set w0 := -(exp κ * a * psi (exp κ)) + (a - b) * exp κ with hw0
  have e2 : (fun τ => log (exp (κ - θ) * exp τ) - s * (exp (κ - θ) * exp τ)) = fun τ => 1 / (exp κ * a) * gOne a b κ θ τ + -(w0 / (exp κ * a)) := by
    funext τ; rw [point_w κ θ τ a b ha, ← hs, ← hw0]; field_simp; ring
  have m2 : condMean (exp κ) (exp (κ - θ) * c) (fun x => log x - s * x) = 1 / (exp κ * a) * runOne (log c) a b κ θ + -(w0 / (exp κ * a)) := by
    rw [condMean_eq hc, e2, mean_add (h1.smul _) (good_const _), mean_smul, mean_const]; rfl
  have m3 : condVar (exp κ) (exp (κ - θ) * c) (fun x => log x - s * x) = 1 / (exp κ * a) ^ 2 * mean (log c) (fun τ => (gOne a b κ θ τ - mean (log c) (gOne a b κ θ) κ θ) ^ 2) κ θ := by
    unfold condVar; rw [m2, condMean_eq hc, ← mean_smul]
    congr 1; funext τ
    have := congrFun e2 τ
    simp only at this ⊢; rw [this]; unfold runOne; field_simp; ring
  rw [m1, m3]; unfold runTwo; field_simp; ring

/-! ## A running unit at a given shape -/

/-- The hazard of the log of the age, `w` from the mean: `e^{-P}` over its integral beyond. -/
lemma hazard_mono {k : ℝ} (hk : 0 < k) : Monotone fun y => core k y / above k y := by
  intro y z hyz
  have i := integrable_core hk
  have form : ∀ y, above k y / core k y = ∫ v in Ioi 0, exp (-(k * (exp y * (exp v - 1) - v))) := fun y => by
    unfold above; rw [shift_Ioi, ← integral_div]
    refine integral_congr_ae (Eventually.of_forall fun v => ?_)
    simp only [core]; rw [← exp_sub]; congr 1; unfold phi; rw [exp_add]; ring
  have ii : ∀ y, IntegrableOn (fun v => exp (-(k * (exp y * (exp v - 1) - v)))) (Ioi 0) := fun y => by
    have := ((i.comp_add_right y).div_const (core k y)).integrableOn (s := Ioi 0)
    refine this.congr_fun (fun v _ => ?_) measurableSet_Ioi
    simp only [core]; rw [← exp_sub]; congr 1; unfold phi; rw [exp_add]; ring
  have le : above k z / core k z ≤ above k y / core k y := by
    rw [form, form]
    refine setIntegral_mono_on (ii z) (ii y) measurableSet_Ioi fun v hv => exp_le_exp.2 ?_
    have : 0 ≤ exp v - 1 := by linarith [add_one_le_exp v, mem_Ioi.1 hv]
    have := mul_le_mul_of_nonneg_right (exp_le_exp.2 hyz) this
    nlinarith
  have q := one_div_le_one_div_of_le (div_pos (above_pos hk) (core_pos k z)) le
  simpa only [one_div_div] using q

lemma hasDerivAt_above {k : ℝ} (hk : 0 < k) (y : ℝ) : HasDerivAt (above k) (-core k y) y := by
  have i := integrable_core hk
  have e : above k = fun z => above k 0 - ∫ w in (0 : ℝ)..z, core k w := by
    funext z
    have := intervalIntegral.integral_Ioi_sub_Ioi' (f := core k) (μ := volume) (a := 0) (b := z) i.integrableOn i.integrableOn
    unfold above; linarith
  rw [e]
  exact (intervalIntegral.integral_hasDerivAt_right (i.intervalIntegrable) ((continuous_core k).stronglyMeasurableAtFilter _ _) (continuous_core k).continuousAt).const_sub _ |>.congr_deriv (by simp)

/-- The slope of a running unit in `θ` is the hazard at its age. -/
lemma runOne_theta (q κ θ : ℝ) : runOne q 0 1 κ θ = core (exp κ) (q - θ) / above (exp κ) (q - θ) := by
  have hk := exp_pos κ
  have e : ∀ θ, cut q (fun _ => 1) κ θ = above (exp κ) (q - θ) / bigN (exp κ) := fun θ => by
    have := log_surv (exp_pos q) κ θ
    rw [surv_at (exp_pos q), log_exp] at this; exact this.symm
  have d1 := (running_slopes q κ θ 0 1 0).1
  have d2 : HasDerivAt (runningPart q κ θ 0 1) (core (exp κ) (q - θ) / above (exp κ) (q - θ)) 0 := by
    have f : runningPart q κ θ 0 1 = fun h => log (above (exp κ) (q - (θ + h * 1)) / bigN (exp κ)) := by funext h; unfold runningPart; rw [mul_zero, add_zero, e]
    rw [f]
    have w : HasDerivAt (fun h : ℝ => q - (θ + h * 1)) (-1) 0 := line_w θ 1 q 0
    have w' : HasDerivAt (above (exp κ)) (-core (exp κ) (q - θ)) ((fun h : ℝ => q - (θ + h * 1)) 0) := by simpa using hasDerivAt_above hk (q - θ)
    have p1 := above_pos (q := q - θ) hk
    have p2 := bigN_pos hk
    have g := ((w'.comp (0 : ℝ) w).div_const (bigN (exp κ))).log (by simp only [Function.comp, zero_mul, add_zero]; positivity)
    refine g.congr_deriv ?_
    simp only [Function.comp, zero_mul, add_zero]; field_simp
  have := d1.unique d2
  simpa using this

/-- At a given shape a running unit's part is concave in `θ`. -/
lemma runTwo_theta (q κ θ : ℝ) : runTwo q 0 1 κ θ ≤ 0 := by
  have hk := exp_pos κ
  have d := (running_slopes q κ θ 0 1 0).2.1
  have a : Antitone fun h => runOne q 0 1 (κ + h * 0) (θ + h * 1) := fun x y hxy => by
    simp only [runOne_theta, mul_zero, add_zero]
    exact hazard_mono hk (by linarith)
  have := a.deriv_nonpos (x := 0)
  rw [d.deriv] at this
  simpa using this

/-! ## The rows -/

variable {rows : List Row}

/-- The row is an exact failure. -/
def IsFailure (row : Row) : Prop := ∃ x, row.seen = .failedAt x

lemma rowTwo_theta {row : Row} (h : row.Watched) (κ θ : ℝ) : rowTwo 0 1 κ θ row ≤ 0 ∧ (IsFailure row → rowTwo 0 1 κ θ row < 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  rcases h.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
  · have : rowTwo 0 1 κ θ ⟨.failedAt x, l, r, n⟩ < 0 := by
      show gTwo 0 1 κ θ (log x) < 0
      unfold gTwo eOf
      have : 0 < exp κ * exp (log x - θ) := by positivity
      linarith
    exact ⟨this.le, fun _ => this⟩
  · exact ⟨runTwo_theta _ _ _, fun ⟨y, hy⟩ => by simp at hy⟩

/-- A sum over rows with one that is a failure. -/
lemma sum_neg {f : Row → ℝ} (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (le : ∀ row ∈ rows, f row ≤ 0 ∧ (IsFailure row → f row < 0)) : (rows.map fun row => row.n * f row).sum < 0 := by
  obtain ⟨row, hr, hx⟩ := hf
  have := List.sum_lt_sum (l := rows) (fun row => row.n * f row) (fun _ => (0 : ℝ)) (fun q hq => mul_nonpos_of_nonneg_of_nonpos (h q hq).1.1.1.le (le q hq).1)
    ⟨row, hr, mul_neg_of_pos_of_neg (h row hr).1.1.1 ((le row hr).2 hx)⟩
  simpa using this

/-- At a given shape the log-likelihood is strictly concave in `θ`. -/
lemma likTwo_theta (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (κ θ : ℝ) : likTwo rows 0 1 κ θ < 0 := sum_neg h hf fun row hr => rowTwo_theta (h row hr) κ θ

/-- **Lemma 8** of gamma_beta_gompertz.rst, *where the slope of the whole is zero*: there the second slope is below 0 along every line. -/
lemma likTwo_neg (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (T : ∀ k, 0 < k → ∀ s, Tilted k s) {κ θ : ℝ} (h1 : likOne rows 1 0 κ θ = 0) (h2 : likOne rows 0 1 κ θ = 0)
    {a b : ℝ} (hab : a ≠ 0 ∨ b ≠ 0) : likTwo rows a b κ θ < 0 := by
  by_cases ha : a = 0
  · subst ha
    have hb : b ≠ 0 := hab.resolve_left fun q => q rfl
    rw [likTwo_quadratic]
    have := likTwo_theta h hf κ θ
    have : 0 < b ^ 2 := by positivity
    nlinarith
  · have hka : exp κ * a ≠ 0 := mul_ne_zero (exp_pos κ).ne' ha
    obtain ⟨α, lam, t1, t2⟩ := T (exp κ) (exp_pos κ) ((a - b) / (exp κ * a))
    set u := exp κ * a ^ 2 * α - a ^ 2 with hu
    set v := u + (exp κ * a) ^ 2 * lam with hv
    have sq : 0 < (exp κ * a) ^ 2 := by positivity
    have each : (rows.map fun row => row.n * (rowTwo a b κ θ row + (u * rowOne 1 0 κ θ row + v * rowOne 0 1 κ θ row))).sum < 0 := by
      refine sum_neg h hf fun row hr => ?_
      have hw := h row hr
      have hx := Watched.age_pos hw
      obtain ⟨seen, l, r, n⟩ := row
      rcases hw.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
      · have hx : 0 < x := hx
        have p := point_two κ θ (log x) a b ha α lam
        have q := mul_pos sq (t1 (exp (κ - θ) * exp (log x)) (by positivity))
        have : rowTwo a b κ θ ⟨.failedAt x, l, r, n⟩ + (u * rowOne 1 0 κ θ ⟨.failedAt x, l, r, n⟩ + v * rowOne 0 1 κ θ ⟨.failedAt x, l, r, n⟩) < 0 := by
          show gTwo a b κ θ (log x) + (u * gOne 1 0 κ θ (log x) + v * gOne 0 1 κ θ (log x)) < 0
          linarith
        exact ⟨this.le, fun _ => this⟩
      · have hx : 0 < x := hx
        have p := running_two hx κ θ a b ha α lam
        have q := mul_nonneg sq.le (sub_nonneg.2 (t2 (exp (κ - θ) * x) (by positivity)))
        refine ⟨?_, fun ⟨y, hy⟩ => by simp at hy⟩
        show runTwo (log x) a b κ θ + (u * runOne (log x) 1 0 κ θ + v * runOne (log x) 0 1 κ θ) ≤ 0
        linarith
    have split : (rows.map fun row => row.n * (rowTwo a b κ θ row + (u * rowOne 1 0 κ θ row + v * rowOne 0 1 κ θ row))).sum =
        likTwo rows a b κ θ + (u * likOne rows 1 0 κ θ + v * likOne rows 0 1 κ θ) := by
      unfold likTwo likOne
      clear h hf each h1 h2
      induction rows with
      | nil => simp
      | cons row rest ih => simp only [List.map_cons, List.sum_cons]; rw [ih]; ring
    rw [split, h1, h2] at each
    linarith

/-- A quadratic form with `X < 0` and `X Z > Y²` is below 0. -/
lemma quad_neg {X Y Z a b : ℝ} (n1 : X < 0) (n2 : 0 < X * Z - Y ^ 2) (hab : a ≠ 0 ∨ b ≠ 0) : a ^ 2 * X + 2 * (a * b) * Y + b ^ 2 * Z < 0 := by
  have id : X * (a ^ 2 * X + 2 * (a * b) * Y + b ^ 2 * Z) = (a * X + b * Y) ^ 2 + b ^ 2 * (X * Z - Y ^ 2) := by ring
  have pos : 0 < (a * X + b * Y) ^ 2 + b ^ 2 * (X * Z - Y ^ 2) := by
    by_cases hb0 : b = 0
    · have ha : a ≠ 0 := hab.resolve_right fun q => q hb0
      have : a * X ≠ 0 := mul_ne_zero ha n1.ne
      have : 0 < (a * X) ^ 2 := by positivity
      rw [hb0]; linarith
    · have := sq_nonneg (a * X + b * Y)
      have : 0 < b ^ 2 * (X * Z - Y ^ 2) := by positivity
      linarith
  rw [← id] at pos
  by_contra hc
  push Not at hc
  exact absurd pos (not_lt.2 (mul_nonpos_of_nonpos_of_nonneg n1.le hc))

/-- If the slope along a segment is 0 at its start and the second slope is below 0 on all of it, the end is lower than the start. -/
lemma segment_lt (h : ∀ row ∈ rows, row.Watched) {κ θ a b : ℝ} (s0 : likOne rows a b κ θ = 0) (inside : ∀ t ∈ Icc (0 : ℝ) 1, likTwo rows a b (κ + t * a) (θ + t * b) < 0) :
    scaledLik rows (κ + a, θ + b) < scaledLik rows (κ, θ) := by
  have down : StrictAntiOn (fun t => likOne rows a b (κ + t * a) (θ + t * b)) (Icc 0 1) :=
    strictAntiOn_of_deriv_neg (convex_Icc 0 1) (fun t _ => (lik_slopes h κ θ a b t).2.1.continuousAt.continuousWithinAt) fun t ht => by
      rw [(lik_slopes h κ θ a b t).2.1.deriv]; exact inside t (interior_subset ht)
  have down2 : StrictAntiOn (fun t => scaledLik rows (κ + t * a, θ + t * b)) (Icc 0 1) :=
    strictAntiOn_of_deriv_neg (convex_Icc 0 1) (fun t _ => (lik_slopes h κ θ a b t).1.continuousAt.continuousWithinAt) fun t ht => by
      rw [(lik_slopes h κ θ a b t).1.deriv]
      rw [interior_Icc] at ht
      have := down (left_mem_Icc.2 zero_le_one) (Ioo_subset_Icc_self ht) ht.1
      simp only [zero_mul, add_zero, s0] at this; exact this
  have fin := down2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) one_pos
  simpa only [zero_mul, add_zero, one_mul] using fin

/-- The two inequalities that make the second slopes those of a strict peak hold near a point if they do at it. -/
lemma peak_near (rows : List Row) {κ θ : ℝ} (n1 : likTwo rows 1 0 κ θ < 0) (n2 : 0 < likTwo rows 1 0 κ θ * likTwo rows 0 1 κ θ - likCross rows κ θ ^ 2) :
    ∃ e > 0, ∀ p ∈ Metric.ball (κ, θ) e, likTwo rows 1 0 p.1 p.2 < 0 ∧ 0 < likTwo rows 1 0 p.1 p.2 * likTwo rows 0 1 p.1 p.2 - likCross rows p.1 p.2 ^ 2 := by
  have c1 : Continuous fun p : ℝ × ℝ => likTwo rows 1 0 p.1 p.2 := continuous_likTwo rows 1 0
  have c2 : Continuous fun p : ℝ × ℝ => likTwo rows 0 1 p.1 p.2 := continuous_likTwo rows 0 1
  have c4 : Continuous fun p : ℝ × ℝ => likTwo rows 1 1 p.1 p.2 := continuous_likTwo rows 1 1
  have c3 : Continuous fun p : ℝ × ℝ => likCross rows p.1 p.2 := ((c4.sub c1).sub c2).div_const 2
  have c5 : Continuous fun p : ℝ × ℝ => likTwo rows 1 0 p.1 p.2 * likTwo rows 0 1 p.1 p.2 - likCross rows p.1 p.2 ^ 2 := (c1.mul c2).sub (c3.pow 2)
  have o1 : IsOpen {p : ℝ × ℝ | likTwo rows 1 0 p.1 p.2 < 0} := isOpen_lt c1 continuous_const
  have o2 : IsOpen {p : ℝ × ℝ | 0 < likTwo rows 1 0 p.1 p.2 * likTwo rows 0 1 p.1 p.2 - likCross rows p.1 p.2 ^ 2} := isOpen_lt continuous_const c5
  obtain ⟨e, he, ball⟩ := Metric.isOpen_iff.1 (o1.inter o2) (κ, θ) ⟨n1, n2⟩
  exact ⟨e, he, fun p hp => ball hp⟩

/-- Where there is no slope and the second slopes are below 0 along every line, the point is strictly the highest near it. -/
lemma strict_near (h : ∀ row ∈ rows, row.Watched) {κ θ : ℝ} (h1 : likOne rows 1 0 κ θ = 0) (h2 : likOne rows 0 1 κ θ = 0) (neg : ∀ a b, a ≠ 0 ∨ b ≠ 0 → likTwo rows a b κ θ < 0) :
    ∀ᶠ p in 𝓝 (κ, θ), p ≠ (κ, θ) → scaledLik rows p < scaledLik rows (κ, θ) := by
  have x0 := neg 1 0 (Or.inl one_ne_zero)
  have dis : 0 < likTwo rows 1 0 κ θ * likTwo rows 0 1 κ θ - likCross rows κ θ ^ 2 := by
    have := neg (likCross rows κ θ) (-likTwo rows 1 0 κ θ) (Or.inr (by linarith : 0 < -likTwo rows 1 0 κ θ).ne')
    rw [likTwo_quadratic] at this
    nlinarith
  obtain ⟨e, he, ball⟩ := peak_near rows x0 dis
  filter_upwards [Metric.ball_mem_nhds (κ, θ) he] with p hp hne
  obtain ⟨κ', θ'⟩ := p
  obtain ⟨a, ha⟩ : ∃ a, κ' = κ + a := ⟨κ' - κ, by ring⟩
  obtain ⟨b, hb⟩ : ∃ b, θ' = θ + b := ⟨θ' - θ, by ring⟩
  subst ha hb
  have hab : a ≠ 0 ∨ b ≠ 0 := by
    by_contra hh; push Not at hh
    exact hne (by rw [hh.1, hh.2, add_zero, add_zero])
  refine segment_lt h (by rw [likOne_linear, h1, h2]; ring) fun t ht => ?_
  have mem : (κ + t * a, θ + t * b) ∈ Metric.ball (κ, θ) e := by
    rw [Metric.mem_ball, Prod.dist_eq, max_lt_iff, dist_eq, dist_eq] at hp ⊢
    simp only [add_sub_cancel_left, abs_mul, abs_of_nonneg ht.1] at hp ⊢
    exact ⟨(mul_le_of_le_one_left (abs_nonneg _) ht.2).trans_lt hp.1, (mul_le_of_le_one_left (abs_nonneg _) ht.2).trans_lt hp.2⟩
  obtain ⟨n1, n2⟩ := ball _ mem
  rw [likTwo_quadratic]
  exact quad_neg n1 n2 hab

/-- The log-likelihood falls without end in `θ`, evenly over bounded ranges of `κ`. -/
lemma falls_theta (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (M B : ℝ) : ∃ R, ∀ κ θ, |κ| ≤ M → R ≤ |θ| → scaledLik rows (κ, θ) < B := by
  have plain : ∀ rows : List Row, (∀ row ∈ rows, row.Watched) → ∃ C, ∀ κ θ, |κ| ≤ M → (rows.map fun row => row.n * logSeen row κ θ).sum ≤ C := by
    intro rows
    induction rows with
    | nil => intro _; exact ⟨0, fun κ θ _ => by simp⟩
    | cons row rest ih =>
      intro h
      obtain ⟨C, hC⟩ := ih fun q hq => h q (by simp [hq])
      have hr := h row (by simp)
      obtain ⟨c, hc⟩ := logSeen_le hr.1
      refine ⟨row.n * (c + M) + C, fun κ θ hκ => ?_⟩
      simp only [List.map_cons, List.sum_cons]
      refine add_le_add (mul_le_mul_of_nonneg_left ?_ hr.1.1.1.le) (hC κ θ hκ)
      have p : 0 ≤ exp κ * phi (off row θ) := mul_nonneg (exp_pos κ).le (phi_nonneg _)
      have a := abs_le.1 hκ
      rcases le_total 0 κ with q | q
      · linarith [(hc κ θ).1 q]
      · linarith [(hc κ θ).2.1 q, abs_nonneg κ]
  obtain ⟨row, hr, x, hx⟩ := hf
  obtain ⟨as, bs, rfl⟩ := List.append_of_mem hr
  obtain ⟨C1, g1⟩ := plain as fun q hq => h q (by simp [hq])
  obtain ⟨C2, g2⟩ := plain bs fun q hq => h q (by simp [hq])
  have hw := h row hr
  have hn := hw.1.1.1
  obtain ⟨c, hc⟩ := logSeen_le hw.1
  have ho : ∀ θ, off row θ = log x - θ := fun θ => by unfold off; rw [hx]
  set K := row.n * exp (-M) / 2 with hK
  have hK0 : 0 < K := by positivity
  refine ⟨(|C1| + |C2| + row.n * (|c| + |M|) + |B| + 1) / K + |log x| + 1, fun κ θ hκ hθ => ?_⟩
  rw [scaledLik_eq fun q hq => (h q hq).1]
  simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons]
  have a := abs_le.1 hκ
  have far : (|C1| + |C2| + row.n * (|c| + |M|) + |B| + 1) / K ≤ phi (off row θ) := by
    have p := phi_ge_abs (off row θ)
    rw [ho] at p ⊢
    have := abs_sub_abs_le_abs_sub θ (log x)
    rw [abs_sub_comm θ (log x)] at this
    linarith
  rw [div_le_iff₀ hK0] at far
  have e1 : exp (-M) ≤ exp κ := exp_le_exp.2 a.1
  have p := phi_nonneg (off row θ)
  have m : exp (-M) * phi (off row θ) ≤ exp κ * phi (off row θ) := mul_le_mul_of_nonneg_right e1 p
  have p2 : 0 ≤ exp κ * phi (off row θ) := mul_nonneg (exp_pos κ).le p
  have one : logSeen row κ θ ≤ |c| + |M| - exp (-M) * phi (off row θ) / 2 := by
    have q1 := le_abs_self c
    have q2 := le_abs_self M
    have q3 := abs_nonneg M
    rcases le_total 0 κ with q | q
    · linarith [(hc κ θ).1 q]
    · linarith [(hc κ θ).2.1 q]
  have two := mul_le_mul_of_nonneg_left one hn.le
  have t1 := g1 κ θ hκ
  have t2 := g2 κ θ hκ
  have s1 := le_abs_self C1
  have s2 := le_abs_self C2
  have s3 := neg_abs_le B
  have eK : row.n * (|c| + |M| - exp (-M) * phi (off row θ) / 2) = row.n * (|c| + |M|) - phi (off row θ) * K := by rw [hK]; ring
  rw [eK] at two
  linarith

/-- The log-likelihood is such a function of two numbers as `one_path` asks for. -/
lemma lik_path (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) : Path (scaledLik rows) (fun p => likOne rows 1 0 p.1 p.2) (fun p => likOne rows 0 1 p.1 p.2) where
  cont := continuous_scaledLik fun row hr => (h row hr).1
  cont₁ := continuous_likOne rows 1 0
  slope₁ x y := by
    have d := (lik_slopes h 0 y 1 0 x).1
    simpa using d
  slope₂ x y := by
    have d := (lik_slopes h x 0 0 1 y).1
    simpa using d
  concave x := by
    have d1 : ∀ y, HasDerivAt (fun y => scaledLik rows (x, y)) (likOne rows 0 1 x y) y := fun y => by simpa using (lik_slopes h x 0 0 1 y).1
    have d2 : ∀ y, HasDerivAt (fun y => likOne rows 0 1 x y) (likTwo rows 0 1 x y) y := fun y => by simpa using (lik_slopes h x 0 0 1 y).2.1
    refine strictConcaveOn_univ_of_deriv2_neg (continuous_iff_continuousAt.2 fun y => (d1 y).continuousAt) fun y => ?_
    have e : deriv (fun y => scaledLik rows (x, y)) = fun y => likOne rows 0 1 x y := funext fun y => (d1 y).deriv
    simp only [Nat.iterate]
    rw [e, (d2 y).deriv]; exact likTwo_theta h hf x y
  falls := falls_theta h hf

/-- **Lemma 8** of gamma_beta_gompertz.rst. Exact failures, one at least, and units still running, with any weights. If for every shape and every `s` there are `α` and `λ` with (i) and (ii), then a point at which the log-likelihood has no slope (in `κ = log k` and
`θ = log m`, and so in any parameters) is strictly the highest of all; so there is one at most. -/
theorem gamma_one_peak_of_tilts (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (T : ∀ k, 0 < k → ∀ s, Tilted k s) {κ θ : ℝ} (h1 : likOne rows 1 0 κ θ = 0) (h2 : likOne rows 0 1 κ θ = 0) :
    ∀ p, p ≠ (κ, θ) → scaledLik rows p < scaledLik rows (κ, θ) := fun p hp =>
  one_path (lik_path h hf) (fun z z1 z2 => strict_near h z1 z2 fun a b hab => likTwo_neg h hf T z1 z2 hab) (z := (κ, θ)) h1 h2 hp

/-- **Lemma 8** of gamma_beta_gompertz.rst, from its proof: at such a point the second slopes are those of a strict peak. -/
theorem gamma_strict_peak_of_tilts (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (T : ∀ k, 0 < k → ∀ s, Tilted k s) {κ θ : ℝ} (h1 : likOne rows 1 0 κ θ = 0) (h2 : likOne rows 0 1 κ θ = 0) :
    ∀ a b, a ≠ 0 ∨ b ≠ 0 → likTwo rows a b κ θ < 0 := fun _ _ => likTwo_neg h hf T h1 h2

end Surpyval.GammaBetaGompertzTilts

#print axioms Surpyval.GammaBetaGompertzTilts.gamma_one_peak_of_tilts
#print axioms Surpyval.GammaBetaGompertzTilts.gamma_strict_peak_of_tilts
