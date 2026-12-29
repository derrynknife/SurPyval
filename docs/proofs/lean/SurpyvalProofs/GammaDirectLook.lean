import SurpyvalProofs.GammaDirectUnit
import SurpyvalProofs.GammaDirectBest

/-!
# The solved Gamma: how far off, from one look

Theorem 3 of `docs/proofs/gamma_direct.rst` for SurPyval's rows, failures (one at least) and units still running, and its Corollary 1.

* `gamma_one_look`: at a point let `γ` be the length of the slope, `μ` a number above 0 that is at most the least eigenvalue of `H` on the scale of `diag(A, k)`, and `Λ = 1030 q³ ∑ n R`. If `ρ = 5 γ / μ` is at most `1 / (500 q)` and `μ / (2 Λ)`, there is a best answer
  within the length `ρ`, and the log-likelihood is higher there by at most `γ² / μ`.
* `rTwo_rises`, `rOne_rises`, `rOne_le_rZero`, `gamma_one_look_fewer`: Corollary 1, fewer places to look at.

That the best answer is one rests on `T`, the inequality of Lemma 8 of `docs/proofs/gamma_beta_gompertz.rst` (Theorem 19 there).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectLook

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaDirectThird GammaDirectUnit GammaBetaGompertzExists GammaDirectLik GammaBetaGompertzTilts GammaDirectBest

variable {rows : List Row}

/-- `R` of a row: `Π` at a failure, the smaller of `R₁` and `R₂` for a unit still running. -/
noncomputable def rowR (κ θ : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => size κ θ (log x)
  | .running x => min (rOne (log x) κ θ) (rTwo (log x) κ θ)
  | _ => 0

/-- The third slope of the log-likelihood on the way. -/
lemma third_le (h : ∀ row ∈ rows, row.Watched) {κ θ a b t : ℝ} (w : Way κ a b t) {R : Row → ℝ} (hR : ∀ row ∈ rows, rowR κ θ row ≤ R row) :
    |likThree rows a b (κ + t * a) (θ + t * b)| ≤ 1030 * reach κ ^ 3 * (rows.map fun row => row.n * R row).sum := by
  unfold likThree
  have r1 := reach_one κ
  induction rows with
  | nil => simp
  | cons row rest ih =>
    have ih := ih (fun q hq => h q (by simp [hq])) fun q hq => hR q (by simp [hq])
    have hw := h row (by simp)
    have hn := hw.1.1.1
    have one : |rowThree a b (κ + t * a) (θ + t * b) row| ≤ 1030 * reach κ ^ 3 * R row := by
      refine le_trans ?_ (mul_le_mul_of_nonneg_left (hR row (by simp)) (by positivity))
      obtain ⟨seen, l, r, n⟩ := row
      rcases hw.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
      · exact third_failed w θ (log x)
      · simp only [rowR]
        rcases min_choice (rOne (log x) κ θ) (rTwo (log x) κ θ) with e | e <;> rw [e]
        · exact third_running_one w (log x) θ
        · exact third_running_two w (log x) θ
    simp only [List.map_cons, List.sum_cons]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_of_pos hn]
    have := mul_le_mul_of_nonneg_left one hn.le
    linarith

/-- The length of the slope: `γ = √(G_κ² / A + G_θ² / k)`. -/
noncomputable def slopeLen (rows : List Row) (κ θ : ℝ) : ℝ := √(likOne rows 1 0 κ θ ^ 2 / spread (exp κ) + likOne rows 0 1 κ θ ^ 2 / exp κ)

/-- The square of the length of a move: `A h_κ² + k h_θ²`. -/
noncomputable def moveSq (κ x y : ℝ) : ℝ := spread (exp κ) * x ^ 2 + exp κ * y ^ 2

lemma spread_pos (κ : ℝ) : 0 < spread (exp κ) := by linarith [(spread_bounds (exp_pos κ)).1]

lemma slope_le (rows : List Row) {κ θ a b : ℝ} (u : moveSq κ a b = 1) : likOne rows a b κ θ ≤ slopeLen rows κ θ := by
  have hA := spread_pos κ
  have hk := exp_pos κ
  refine le_sqrt_of_sq_le ?_
  rw [likOne_linear]
  set X := likOne rows 1 0 κ θ
  set Y := likOne rows 0 1 κ θ
  -- Cauchy
  have id : (X ^ 2 / spread (exp κ) + Y ^ 2 / exp κ) * moveSq κ a b - (a * X + b * Y) ^ 2 = (spread (exp κ) * a * Y - exp κ * b * X) ^ 2 / (spread (exp κ) * exp κ) := by unfold moveSq; field_simp; ring
  have : 0 ≤ (spread (exp κ) * a * Y - exp κ * b * X) ^ 2 / (spread (exp κ) * exp κ) := by positivity
  rw [u, mul_one] at id; linarith

/-- Along a direction of the length 1, up to `ρ`, the log-likelihood is below a parabola. -/
lemma below_parabola (h : ∀ row ∈ rows, row.Watched) {κ θ a b μ Lam ρ : ℝ} (u : moveSq κ a b = 1) (hμ : μ ≤ -likTwo rows a b κ θ) (hρ1 : ρ ≤ 1 / (500 * reach κ)) (hρ2 : Lam * ρ ≤ μ / 2) (hL : 0 ≤ Lam)
    (third : ∀ t, 0 ≤ t → t ≤ ρ → |likThree rows a b (κ + t * a) (θ + t * b)| ≤ Lam) {t : ℝ} (t0 : 0 ≤ t) (t1 : t ≤ ρ) :
    scaledLik rows (κ + t * a, θ + t * b) ≤ scaledLik rows (κ, θ) + slopeLen rows κ θ * t - μ / 4 * t ^ 2 := by
  have hρ : 0 ≤ ρ := t0.trans t1
  have d := lik_slopes h κ θ a b
  -- the second slope
  have m2 : AntitoneOn (fun t => likTwo rows a b (κ + t * a) (θ + t * b) - Lam * t) (Icc 0 ρ) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 ρ) (f' := fun t => likThree rows a b (κ + t * a) (θ + t * b) - Lam) (fun t _ => ((d t).2.2.continuousAt.sub (by fun_prop)).continuousWithinAt)
      (fun t _ => (((d t).2.2.sub ((hasDerivAt_id t).const_mul Lam)).congr_deriv (by simp)).hasDerivWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    linarith [(abs_le.1 (third t ht.1 ht.2)).2]
  have two : ∀ t ∈ Icc 0 ρ, likTwo rows a b (κ + t * a) (θ + t * b) ≤ -(μ / 2) := fun t ht => by
    have := m2 (left_mem_Icc.2 hρ) ht ht.1
    simp only [zero_mul, add_zero, mul_zero, sub_zero] at this
    have := mul_le_mul_of_nonneg_left ht.2 hL
    linarith
  have m1 : AntitoneOn (fun t => likOne rows a b (κ + t * a) (θ + t * b) + μ / 2 * t) (Icc 0 ρ) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 ρ) (f' := fun t => likTwo rows a b (κ + t * a) (θ + t * b) + μ / 2) (fun t _ => ((d t).2.1.continuousAt.add (by fun_prop)).continuousWithinAt)
      (fun t _ => (((d t).2.1.add ((hasDerivAt_id t).const_mul (μ / 2))).congr_deriv (by simp)).hasDerivWithinAt) fun t ht => ?_
    linarith [two t (interior_subset ht)]
  have g := slope_le rows (θ := θ) u
  have one : ∀ t ∈ Icc 0 ρ, likOne rows a b (κ + t * a) (θ + t * b) ≤ slopeLen rows κ θ - μ / 2 * t := fun t ht => by
    have := m1 (left_mem_Icc.2 hρ) ht ht.1
    simp only [zero_mul, add_zero, mul_zero] at this; linarith
  have m0 : AntitoneOn (fun t => scaledLik rows (κ + t * a, θ + t * b) - slopeLen rows κ θ * t + μ / 4 * t ^ 2) (Icc 0 ρ) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 ρ) (f' := fun t => likOne rows a b (κ + t * a) (θ + t * b) - slopeLen rows κ θ + μ / 2 * t)
      (fun t _ => (((d t).1.continuousAt.sub (by fun_prop)).add (by fun_prop)).continuousWithinAt) (fun t _ => ?_) fun t ht => by linarith [one t (interior_subset ht)]
    refine ((((d t).1.sub ((hasDerivAt_id t).const_mul _)).add ((hasDerivAt_pow 2 t).const_mul (μ / 4))).congr_deriv ?_).hasDerivWithinAt
    simp; ring
  have := m0 (left_mem_Icc.2 hρ) ⟨t0, t1⟩ t0
  simp only [zero_mul, add_zero, mul_zero, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at this
  linarith

/-- The points within the length `ρ` are a bounded closed set. -/
lemma compact_near (κ θ ρ : ℝ) : IsCompact {p : ℝ × ℝ | moveSq κ (p.1 - κ) (p.2 - θ) ≤ ρ ^ 2} := by
  have hA := spread_pos κ
  have hk := exp_pos κ
  have closed : IsClosed {p : ℝ × ℝ | moveSq κ (p.1 - κ) (p.2 - θ) ≤ ρ ^ 2} := isClosed_le (by unfold moveSq; fun_prop) continuous_const
  set M := ρ ^ 2 / spread (exp κ) + ρ ^ 2 / exp κ + 1 with hM
  refine ((isCompact_Icc (a := κ - M) (b := κ + M)).prod (isCompact_Icc (a := θ - M) (b := θ + M))).of_isClosed_subset closed fun p hp => ?_
  have hp : spread (exp κ) * (p.1 - κ) ^ 2 + exp κ * (p.2 - θ) ^ 2 ≤ ρ ^ 2 := hp
  have u1 : 0 ≤ exp κ * (p.2 - θ) ^ 2 := by positivity
  have u2 : 0 ≤ spread (exp κ) * (p.1 - κ) ^ 2 := by positivity
  have x1 : (p.1 - κ) ^ 2 ≤ ρ ^ 2 / spread (exp κ) := by rw [le_div_iff₀ hA]; linarith
  have x2 : (p.2 - θ) ^ 2 ≤ ρ ^ 2 / exp κ := by rw [le_div_iff₀ hk]; linarith
  have y1 : 0 ≤ ρ ^ 2 / spread (exp κ) := by positivity
  have y2 : 0 ≤ ρ ^ 2 / exp κ := by positivity
  have small : ∀ x : ℝ, x ^ 2 ≤ M - 1 → |x| ≤ M := fun x hx => abs_le_of_sq_le_sq (by nlinarith) (by linarith)
  have z1 := abs_le.1 (small (p.1 - κ) (by linarith))
  have z2 := abs_le.1 (small (p.2 - θ) (by linarith))
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

/-- **Theorem 3** of gamma_direct.rst. Failures, one at least, and units still running, with any weights; `(κ, θ)` is any point. `γ = slopeLen` is the length of the slope there, `μ > 0` is at most the least eigenvalue of `H` on the scale of `diag(A, k)`, and
`Λ = 1030 q³ ∑ n R` with `R` the page's (or larger numbers). If `ρ = 5 γ / μ` is at most `1 / (500 q)` and `μ / (2 Λ)`, there is a best answer, within the length `ρ`, and the log-likelihood is higher there by at most `γ² / μ`. -/
theorem gamma_one_look (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (T : ∀ k, 0 < k → ∀ s, Tilted k s) {κ θ μ : ℝ} {R : Row → ℝ} (hR : ∀ row ∈ rows, rowR κ θ row ≤ R row)
    (hμ : 0 < μ) (eig : ∀ a b, μ * moveSq κ a b ≤ -likTwo rows a b κ θ) (h1 : 5 * slopeLen rows κ θ / μ ≤ 1 / (500 * reach κ))
    (h2 : 5 * slopeLen rows κ θ / μ ≤ μ / (2 * (1030 * reach κ ^ 3 * (rows.map fun row => row.n * R row).sum))) :
    ∃ z : ℝ × ℝ, (∀ p, p ≠ z → scaledLik rows p < scaledLik rows z) ∧ moveSq κ (z.1 - κ) (z.2 - θ) ≤ (5 * slopeLen rows κ θ / μ) ^ 2 ∧
      scaledLik rows z ≤ scaledLik rows (κ, θ) + slopeLen rows κ θ ^ 2 / μ := by
  set γ := slopeLen rows κ θ with hγ
  have γ0 : 0 ≤ γ := sqrt_nonneg _
  set Lam := 1030 * reach κ ^ 3 * (rows.map fun row => row.n * R row).sum with hLam
  set ρ := 5 * γ / μ with hρ
  have ρ0 : 0 ≤ ρ := by positivity
  have hA := spread_pos κ
  have hk := exp_pos κ
  rcases eq_or_lt_of_le γ0 with g0 | gpos
  · -- no slope: the point itself
    have z : likOne rows 1 0 κ θ ^ 2 / spread (exp κ) + likOne rows 0 1 κ θ ^ 2 / exp κ = 0 := by
      have := sqrt_eq_zero'.1 (g0.symm : slopeLen rows κ θ = 0)
      exact le_antisymm this (by positivity)
    have q1 : 0 ≤ likOne rows 1 0 κ θ ^ 2 / spread (exp κ) := by positivity
    have q2 : 0 ≤ likOne rows 0 1 κ θ ^ 2 / exp κ := by positivity
    have e1 : likOne rows 1 0 κ θ = 0 := by
      have : likOne rows 1 0 κ θ ^ 2 / spread (exp κ) = 0 := by linarith
      rcases div_eq_zero_iff.1 this with e | e
      · exact pow_eq_zero_iff two_ne_zero |>.1 e
      · exact absurd e hA.ne'
    have e2 : likOne rows 0 1 κ θ = 0 := by
      have : likOne rows 0 1 κ θ ^ 2 / exp κ = 0 := by linarith
      rcases div_eq_zero_iff.1 this with e | e
      · exact pow_eq_zero_iff two_ne_zero |>.1 e
      · exact absurd e hk.ne'
    exact ⟨(κ, θ), gamma_one_peak_of_tilts h hf T e1 e2, by simp [moveSq]; positivity, by simp; positivity⟩
  · -- the numbers
    have ρpos : 0 < ρ := by positivity
    have Lpos : 0 < Lam := by
      by_contra hc
      push Not at hc
      have : μ / (2 * Lam) ≤ 0 := div_nonpos_of_nonneg_of_nonpos hμ.le (by linarith)
      linarith
    have hρ2 : Lam * ρ ≤ μ / 2 := by
      rw [le_div_iff₀ (by positivity)] at h2; linarith
    -- along every line
    have line : ∀ a b, moveSq κ a b = 1 → ∀ t, 0 ≤ t → t ≤ ρ → scaledLik rows (κ + t * a, θ + t * b) ≤ scaledLik rows (κ, θ) + γ * t - μ / 4 * t ^ 2 := fun a b u t t0 t1 =>
      below_parabola h u (by have := eig a b; rwa [u, mul_one] at this) h1 hρ2 Lpos.le (fun s s0 s1 => third_le h ⟨u.le, s0, s1.trans h1⟩ hR) t0 t1
    have point : ∀ p : ℝ × ℝ, moveSq κ (p.1 - κ) (p.2 - θ) ≤ ρ ^ 2 → ∃ t, 0 ≤ t ∧ t ≤ ρ ∧ t ^ 2 = moveSq κ (p.1 - κ) (p.2 - θ) ∧ scaledLik rows p ≤ scaledLik rows (κ, θ) + γ * t - μ / 4 * t ^ 2 := fun p hp => by
      have m0 : 0 ≤ moveSq κ (p.1 - κ) (p.2 - θ) := by unfold moveSq; positivity
      set t := √(moveSq κ (p.1 - κ) (p.2 - θ)) with ht
      have t2 : t ^ 2 = moveSq κ (p.1 - κ) (p.2 - θ) := sq_sqrt m0
      have t0 : 0 ≤ t := sqrt_nonneg _
      have t1 : t ≤ ρ := (sq_le_sq₀ t0 ρ0).1 (t2.trans_le hp)
      refine ⟨t, t0, t1, t2, ?_⟩
      rcases eq_or_lt_of_le t0 with e | tp
      · have z : spread (exp κ) * (p.1 - κ) ^ 2 + exp κ * (p.2 - θ) ^ 2 = 0 := by have := t2; rw [← e] at this; unfold moveSq at this; linarith
        have q1 : 0 ≤ spread (exp κ) * (p.1 - κ) ^ 2 := by positivity
        have q2 : 0 ≤ exp κ * (p.2 - θ) ^ 2 := by positivity
        have e1 : p.1 = κ := by
          have := (mul_eq_zero.1 (by linarith : spread (exp κ) * (p.1 - κ) ^ 2 = 0)).resolve_left hA.ne'
          have := pow_eq_zero_iff two_ne_zero |>.1 this; linarith
        have e2 : p.2 = θ := by
          have := (mul_eq_zero.1 (by linarith : exp κ * (p.2 - θ) ^ 2 = 0)).resolve_left hk.ne'
          have := pow_eq_zero_iff two_ne_zero |>.1 this; linarith
        have : p = (κ, θ) := Prod.ext e1 e2
        rw [this, ← e]; simp
      · have u : moveSq κ ((p.1 - κ) / t) ((p.2 - θ) / t) = 1 := by
          have : moveSq κ ((p.1 - κ) / t) ((p.2 - θ) / t) = moveSq κ (p.1 - κ) (p.2 - θ) / t ^ 2 := by unfold moveSq; field_simp
          rw [this, t2, div_self (by rw [← t2]; positivity)]
        have l := line _ _ u t t0 t1
        have e1 : κ + t * ((p.1 - κ) / t) = p.1 := by field_simp; ring
        have e2 : θ + t * ((p.2 - θ) / t) = p.2 := by field_simp; ring
        rwa [e1, e2] at l
    -- the highest point within `ρ`
    have cont := continuous_scaledLik fun row hr => (h row hr).1
    obtain ⟨z, hz, top⟩ := (compact_near κ θ ρ).exists_isMaxOn ⟨(κ, θ), by simp [moveSq]; positivity⟩ cont.continuousOn
    have top0 : scaledLik rows (κ, θ) ≤ scaledLik rows z := top (show moveSq κ (κ - κ) (θ - θ) ≤ ρ ^ 2 by simp [moveSq]; positivity)
    obtain ⟨t, t0, t1, t2, bt⟩ := point z hz
    -- it is not on the rim
    have inner : moveSq κ (z.1 - κ) (z.2 - θ) < ρ ^ 2 := by
      refine lt_of_le_of_ne hz fun e => ?_
      have : t = ρ := by rw [← t2] at e; exact (pow_left_inj₀ t0 ρ0 two_ne_zero).1 e
      rw [this] at bt
      have e2 : γ * ρ - μ / 4 * ρ ^ 2 = -(5 / 4 * (γ ^ 2 / μ)) := by rw [hρ]; field_simp; ring
      have : 0 < γ ^ 2 / μ := by positivity
      linarith
    have near : ∀ a b, ∀ᶠ s in 𝓝 (0 : ℝ), scaledLik rows (z.1 + s * a, z.2 + s * b) ≤ scaledLik rows (z.1 + 0 * a, z.2 + 0 * b) := fun a b => by
      have c : Continuous fun s : ℝ => moveSq κ (z.1 + s * a - κ) (z.2 + s * b - θ) := by unfold moveSq; fun_prop
      filter_upwards [c.continuousAt.eventually (gt_mem_nhds (by simpa using inner))] with s hs
      have : scaledLik rows (z.1 + s * a, z.2 + s * b) ≤ scaledLik rows z := top hs.le
      simpa using this
    have flat : ∀ a b, likOne rows a b z.1 z.2 = 0 := fun a b => by
      have d := (lik_slopes h z.1 z.2 a b 0).1
      have m : IsLocalMax (fun s => scaledLik rows (z.1 + s * a, z.2 + s * b)) 0 := near a b
      have := m.hasDerivAt_eq_zero d
      simpa using this
    refine ⟨z, gamma_one_peak_of_tilts h hf T (flat 1 0) (flat 0 1), hz, ?_⟩
    have sq : γ * t - μ / 4 * t ^ 2 ≤ γ ^ 2 / μ := by
      have : γ ^ 2 / μ - (γ * t - μ / 4 * t ^ 2) = (2 * γ - μ * t) ^ 2 / (4 * μ) := by field_simp; ring
      have : 0 ≤ (2 * γ - μ * t) ^ 2 / (4 * μ) := by positivity
      linarith
    linarith

/-! ## Corollary 1 -/

/-- `R₀ = I[h] / I₀ e^{I[Π] / (100 I₀)}`, `I` the integral with `e^{-P}` over all ages and `I₀` that of 1 over the ages above the mean. (Both have `1 / N` here, which goes out.) -/
noncomputable def rZero (κ θ : ℝ) : ℝ := cutOn univ (heavy κ θ) κ θ / chance θ κ θ * exp (cutOn univ (size κ θ) κ θ / (100 * chance θ κ θ))

lemma cut_mono {W : ℝ → ℝ} {κ θ : ℝ} (hW : ∀ τ, 0 ≤ W τ) (i : Integrable fun τ => W τ * exp (gOf κ θ τ)) {s u : Set ℝ} (hu : MeasurableSet u) (hsu : s ⊆ u) : cutOn s W κ θ ≤ cutOn u W κ θ :=
  setIntegral_mono_set i.integrableOn (Eventually.of_forall fun τ => mul_nonneg (hW τ) (exp_pos _).le) (Eventually.of_forall fun x hx => hsu hx)

/-- **Corollary 1** of gamma_direct.rst: `R₂` rises with the age. -/
theorem rTwo_rises {q q' : ℝ} (hq : q ≤ q') (κ θ : ℝ) : rTwo q κ θ ≤ rTwo q' κ θ := by
  have S1 : 0 < chance q κ θ := cut_pos q κ θ
  have S2 : 0 < chance q' κ θ := cut_pos q' κ θ
  have S : chance q' κ θ ≤ chance q κ θ := cut_mono (fun _ => zero_le_one) (integrable_exp_g κ θ) measurableSet_Ioi (Ioi_subset_Ioi hq)
  have B : cutOn (Iic q) (heavy κ θ) κ θ ≤ cutOn (Iic q') (heavy κ θ) κ θ := cut_mono (fun τ => (heavy_pos κ θ τ).le) (integrable_heavy κ θ) measurableSet_Iic (Iic_subset_Iic.2 hq)
  have B0 : 0 ≤ cutOn (Iic q) (heavy κ θ) κ θ := integral_nonneg fun τ => (mul_pos (heavy_pos κ θ τ) (exp_pos _)).le
  unfold rTwo
  gcongr

/-- `P` rises with the age above the mean. -/
lemma size_mono (κ : ℝ) {θ τ τ' : ℝ} (h0 : θ ≤ τ) (h : τ ≤ τ') : size κ θ τ ≤ size κ θ τ' := by
  unfold size pOf
  have := phi_mono_right (by linarith : 0 ≤ τ - θ) (by linarith : τ - θ ≤ τ' - θ)
  have := mul_le_mul_of_nonneg_left this (exp_pos κ).le
  linarith

/-- The mean of what rises with the age rises with the age from which it is taken. -/
lemma mean_rises {W : ℝ → ℝ} {κ θ q q' : ℝ} (i : Integrable fun τ => W τ * exp (gOf κ θ τ)) (hq : q ≤ q') (lo : ∀ τ, q ≤ τ → τ ≤ q' → W τ ≤ W q') (hi : ∀ τ, q' ≤ τ → W q' ≤ W τ) : mean q W κ θ ≤ mean q' W κ θ := by
  have i0 := integrable_exp_g κ θ
  have p := cut_pos q κ θ
  have p' := cut_pos q' κ θ
  have split : ∀ {V : ℝ → ℝ}, (Integrable fun τ => V τ * exp (gOf κ θ τ)) → cut q V κ θ = cutOn (Ioc q q') V κ θ + cut q' V κ θ := fun {V} iv => by
    unfold cut cutOn
    rw [← Ioc_union_Ioi_eq_Ioi hq, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi iv.integrableOn iv.integrableOn]
  have a1 : cutOn (Ioc q q') W κ θ ≤ W q' * cutOn (Ioc q q') (fun _ => 1) κ θ := by
    unfold cutOn; rw [← integral_const_mul]
    exact setIntegral_mono_on i.integrableOn (i0.const_mul _).integrableOn measurableSet_Ioc fun τ hτ => by have := mul_le_mul_of_nonneg_right (lo τ hτ.1.le hτ.2) (exp_pos (gOf κ θ τ)).le; linarith
  have a2 : W q' * cut q' (fun _ => 1) κ θ ≤ cut q' W κ θ := by
    unfold cut; rw [← integral_const_mul]
    exact setIntegral_mono_on (i0.const_mul _).integrableOn i.integrableOn measurableSet_Ioi fun τ hτ => by have := mul_le_mul_of_nonneg_right (hi τ (mem_Ioi.1 hτ).le) (exp_pos (gOf κ θ τ)).le; linarith
  have b0 : 0 ≤ cutOn (Ioc q q') (fun _ => 1) κ θ := integral_nonneg fun τ => by positivity
  unfold mean
  rw [div_le_div_iff₀ p p', split i, split i0]
  nlinarith

lemma heavy_mono (κ : ℝ) {θ τ τ' : ℝ} (h0 : θ ≤ τ) (h : τ ≤ τ') : heavy κ θ τ ≤ heavy κ θ τ' := by
  have s := size_mono κ h0 h
  have p := size_one κ θ τ
  have p' := size_one κ θ τ'
  unfold heavy
  exact mul_le_mul (pow_le_pow_left₀ (by linarith) s 3) (exp_le_exp.2 (by linarith)) (exp_pos _).le (by positivity)

/-- **Corollary 1** of gamma_direct.rst: `R₁` rises with the age above the mean. -/
theorem rOne_rises {q q' κ θ : ℝ} (h0 : θ ≤ q) (hq : q ≤ q') : rOne q κ θ ≤ rOne q' κ θ := by
  have m1 := mean_rises (W := heavy κ θ) (integrable_heavy κ θ) hq (fun τ h1 h2 => heavy_mono κ (h0.trans h1) h2) fun τ h => heavy_mono κ (h0.trans hq) h
  have m2 := mean_rises (W := size κ θ) (by simpa using integrable_pow κ θ (m := 1) (by norm_num)) hq (fun τ h1 h2 => size_mono κ (h0.trans h1) h2) fun τ h => size_mono κ (h0.trans hq) h
  have : 0 ≤ mean q (heavy κ θ) κ θ := div_nonneg (integral_nonneg fun τ => (mul_pos (heavy_pos κ θ τ) (exp_pos _)).le) (cut_pos q κ θ).le
  unfold rOne
  exact mul_le_mul m1 (exp_le_exp.2 (by linarith)) (exp_pos _).le (this.trans m1)

/-- **Corollary 1** of gamma_direct.rst: up to the mean `R₁` is at most `R₀`. -/
theorem rOne_le_rZero {q κ θ : ℝ} (h : q ≤ θ) : rOne q κ θ ≤ rZero κ θ := by
  have S1 : 0 < chance θ κ θ := cut_pos θ κ θ
  have S : chance θ κ θ ≤ chance q κ θ := cut_mono (fun _ => zero_le_one) (integrable_exp_g κ θ) measurableSet_Ioi (Ioi_subset_Ioi h)
  have i1 : Integrable fun τ => size κ θ τ * exp (gOf κ θ τ) := by simpa using integrable_pow κ θ (m := 1) (by norm_num)
  have B1 : cut q (heavy κ θ) κ θ ≤ cutOn univ (heavy κ θ) κ θ := cut_mono (fun τ => (heavy_pos κ θ τ).le) (integrable_heavy κ θ) MeasurableSet.univ (subset_univ _)
  have B2 : cut q (size κ θ) κ θ ≤ cutOn univ (size κ θ) κ θ := cut_mono (fun τ => by linarith [size_one κ θ τ]) i1 MeasurableSet.univ (subset_univ _)
  have c1 : 0 ≤ cut q (heavy κ θ) κ θ := integral_nonneg fun τ => (mul_pos (heavy_pos κ θ τ) (exp_pos _)).le
  have c2 : 0 ≤ cut q (size κ θ) κ θ := integral_nonneg fun τ => (mul_pos (by linarith [size_one κ θ τ] : 0 < size κ θ τ) (exp_pos _)).le
  have m1 : mean q (heavy κ θ) κ θ ≤ cutOn univ (heavy κ θ) κ θ / chance θ κ θ := div_le_div₀ (c1.trans B1) B1 S1 S
  have m2 : mean q (size κ θ) κ θ ≤ cutOn univ (size κ θ) κ θ / chance θ κ θ := div_le_div₀ (c2.trans B2) B2 S1 S
  have m0 : 0 ≤ mean q (heavy κ θ) κ θ := div_nonneg c1 (cut_pos q κ θ).le
  have e : cutOn univ (size κ θ) κ θ / (100 * chance θ κ θ) = cutOn univ (size κ θ) κ θ / chance θ κ θ / 100 := by field_simp
  unfold rOne rZero; rw [e]
  exact mul_le_mul m1 (exp_le_exp.2 (by linarith)) (exp_pos _).le (m0.trans m1)

/-- What stands for the `R` of every unit still running up to the log age `q`: the smaller of `R₂` there and the larger of `R₀` and, above the mean, `R₁` there. -/
noncomputable def rLast (q κ θ : ℝ) : ℝ := min (rTwo q κ θ) (if θ < q then max (rZero κ θ) (rOne q κ θ) else rZero κ θ)

lemma rOne_le_last {q q' : ℝ} (hq : q ≤ q') (κ θ : ℝ) : min (rOne q κ θ) (rTwo q κ θ) ≤ rLast q' κ θ := by
  refine le_min ((min_le_right _ _).trans (rTwo_rises hq κ θ)) ((min_le_left _ _).trans ?_)
  by_cases hs : θ < q'
  · rw [ite_eq_left hs]
    rcases le_total q θ with h | h
    · exact (rOne_le_rZero h).trans (le_max_left _ _)
    · exact (rOne_rises h hq).trans (le_max_right _ _)
  · rw [ite_eq_right hs]; exact rOne_le_rZero (hq.trans (not_lt.1 hs))

/-- **Corollary 1** of gamma_direct.rst. In Theorem 3 the `R` of all the units still running (or of any group of them) of which the last is at `last` can be replaced by the smaller of `R₂` there and the larger of `R₀` and, where that age is above the mean, `R₁` there. -/
theorem gamma_one_look_fewer (h : ∀ row ∈ rows, row.Watched) (hf : ∃ row ∈ rows, IsFailure row) (T : ∀ k, 0 < k → ∀ s, Tilted k s) {κ θ μ : ℝ} {last : Row → ℝ} (hlast : ∀ row ∈ rows, ¬IsFailure row → row.age ≤ last row)
    (hμ : 0 < μ) (eig : ∀ a b, μ * moveSq κ a b ≤ -likTwo rows a b κ θ) (h1 : 5 * slopeLen rows κ θ / μ ≤ 1 / (500 * reach κ)) {R : Row → ℝ}
    (hR : ∀ row ∈ rows, (IsFailure row → R row = size κ θ (log row.age)) ∧ (¬IsFailure row → R row = rLast (log (last row)) κ θ))
    (h2 : 5 * slopeLen rows κ θ / μ ≤ μ / (2 * (1030 * reach κ ^ 3 * (rows.map fun row => row.n * R row).sum))) :
    ∃ z : ℝ × ℝ, (∀ p, p ≠ z → scaledLik rows p < scaledLik rows z) ∧ moveSq κ (z.1 - κ) (z.2 - θ) ≤ (5 * slopeLen rows κ θ / μ) ^ 2 ∧
      scaledLik rows z ≤ scaledLik rows (κ, θ) + slopeLen rows κ θ ^ 2 / μ := by
  refine gamma_one_look h hf T (fun row hr => ?_) hμ eig h1 h2
  have hw := h row hr
  have hx := Watched.age_pos hw
  obtain ⟨r1, r2⟩ := hR row hr
  have hl := hlast row hr
  obtain ⟨seen, l, r, n⟩ := row
  rcases hw.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
  · rw [r1 ⟨x, rfl⟩]; exact le_rfl
  · have nf : ¬IsFailure (⟨.running x, l, r, n⟩ : Row) := fun ⟨y, hy⟩ => by simp at hy
    rw [r2 nf]
    exact rOne_le_last (log_le_log hx (hl nf)) κ θ

/-- The least eigenvalue of `H` on the scale of `diag(A, k)`, that is of `diag(A, k)^{-1/2} H diag(A, k)^{-1/2}`, is such a `μ` as Theorem 3 asks for. -/
theorem least_eigenvalue {κ θ μ : ℝ} (low : ∀ a b, μ * (a ^ 2 + b ^ 2) ≤ -likTwo rows (a / √(spread (exp κ))) (b / √(exp κ)) κ θ) (a b : ℝ) : μ * moveSq κ a b ≤ -likTwo rows a b κ θ := by
  have hA := sqrt_pos.2 (spread_pos κ)
  have hk := sqrt_pos.2 (exp_pos κ)
  have := low (a * √(spread (exp κ))) (b * √(exp κ))
  rw [mul_div_cancel_right₀ _ hA.ne', mul_div_cancel_right₀ _ hk.ne', mul_pow, mul_pow, sq_sqrt (spread_pos κ).le, sq_sqrt (exp_pos κ).le] at this
  unfold moveSq; linarith

end Surpyval.GammaDirectLook

#print axioms Surpyval.GammaDirectLook.gamma_one_look
#print axioms Surpyval.GammaDirectLook.rTwo_rises
#print axioms Surpyval.GammaDirectLook.rOne_rises
#print axioms Surpyval.GammaDirectLook.rOne_le_rZero
#print axioms Surpyval.GammaDirectLook.gamma_one_look_fewer
