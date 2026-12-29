import SurpyvalProofs.TruncatedRegressionsLogistic
import SurpyvalProofs.WeibullRegressionsUnits

/-!
# The smallest value's law: what a row is made of, and Lemmas 5 to 8

Of `docs/proofs/truncated_regressions.rst`. Here `μ` is the page's in the coordinates of this law: `x'k` with `log b` taken in, so that the log of the hazard at `v` is `μ + b v`.
The hazard from `A` to `B` is `hazIn μ b A B = e^t`, `t = μ + J_AB(b)`, where `A` may be `-∞` and then `J = b B - log b` (`JE`).

`g(t) = log(1 - e^(-e^t))` of the page is minus `q` of `WeibullRegressionsTerms.lean`, and `f(e^t) = e^t / (e^(e^t) - 1)` is `eps t`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open WeibullRegressions (q eps qBend eps_pos eps_lt_one eps_gt qBend_pos hasDeriv_q hasDeriv_eps q_nonneg q_ge seen_pos)

/-! ## The hazard -/

/-- `J_AB(b)`, with `J = b B - log b` where `A` is `-∞`. -/
noncomputable def JE (A : EReal) (B b : ℝ) : ℝ := match A with
  | ⊥ => b * B - log b
  | ⊤ => 0
  | (a : ℝ) => J a B b

/-- Its slope: the mean of `v` on the stretch. -/
noncomputable def meanE (A : EReal) (B b : ℝ) : ℝ := match A with
  | ⊥ => B - b⁻¹
  | ⊤ => 0
  | (a : ℝ) => meanIn a B b

@[simp] lemma JE_bot (B b : ℝ) : JE ⊥ B b = b * B - log b := rfl
@[simp] lemma JE_coe (a B b : ℝ) : JE (a : EReal) B b = J a B b := rfl
@[simp] lemma meanE_bot (B b : ℝ) : meanE ⊥ B b = B - b⁻¹ := rfl
@[simp] lemma meanE_coe (a B b : ℝ) : meanE (a : EReal) B b = meanIn a B b := rfl

variable {A : EReal} {B μ b : ℝ}

lemma JE_slope (hAB : A < B) (hb : 0 < b) : HasDerivAt (JE A B) (meanE A B b) b := by
  induction A with
  | bot =>
    have := ((hasDerivAt_id b).mul_const B).sub (hasDerivAt_log hb.ne')
    refine this.congr_deriv ?_
    simp
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe a => exact (J_slopes (EReal.coe_lt_coe_iff.1 hAB) b).1

/-- `J` is convex in `b > 0`. -/
lemma JE_convex (hAB : A < B) : ConvexOn ℝ (Ioi 0) (JE A B) := by
  induction A with
  | bot =>
    have lin : ConvexOn ℝ (Ioi (0 : ℝ)) fun b => b * B := by
      refine ⟨convex_Ioi 0, fun x _ y _ s t _ _ _ => le_of_eq ?_⟩
      simp only [smul_eq_mul]; ring
    exact lin.sub strictConcaveOn_log_Ioi.concaveOn
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe a => exact ((J_convex (EReal.coe_lt_coe_iff.1 hAB)).convexOn).subset (subset_univ _) (convex_Ioi 0)

/-- It is above its tangent. -/
lemma JE_tangent (hAB : A < B) (hb : 0 < b) {b0 : ℝ} (h0 : 0 < b0) : JE A B b0 + meanE A B b0 * (b - b0) ≤ JE A B b := by
  have := concave_le_tangent (JE_convex hAB).neg (mem_Ioi.2 h0) (mem_Ioi.2 hb) (JE_slope hAB h0).neg.hasFDerivAt
  simp only [Pi.neg_apply, ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at this
  linarith

/-- The hazard run through from `A` to `B`. -/
noncomputable def hazIn (μ b : ℝ) (A : EReal) (B : ℝ) : ℝ := exp (μ + JE A B b)

/-- The hazard from the start to an end. -/
noncomputable def cumE (μ b : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (v : ℝ) => exp (μ + b * v) / b

@[simp] lemma cumE_bot (μ b : ℝ) : cumE μ b ⊥ = 0 := rfl
@[simp] lemma cumE_top (μ b : ℝ) : cumE μ b ⊤ = 0 := rfl
@[simp] lemma cumE_coe (μ b v : ℝ) : cumE μ b (v : EReal) = exp (μ + b * v) / b := rfl

/-- `f v` where the end `v` is finite, and 0 where there is none. -/
noncomputable def atEnd (f : ℝ → ℝ) : EReal → ℝ
  | (v : ℝ) => f v
  | _ => 0

@[simp] lemma atEnd_coe (f : ℝ → ℝ) (v : ℝ) : atEnd f (v : EReal) = f v := rfl
@[simp] lemma atEnd_bot (f : ℝ → ℝ) : atEnd f ⊥ = 0 := rfl
@[simp] lemma atEnd_top (f : ℝ → ℝ) : atEnd f ⊤ = 0 := rfl

lemma hazIn_eq (hAB : A < B) (hb : 0 < b) (μ : ℝ) : hazIn μ b A B = cumE μ b B - cumE μ b A := by
  induction A with
  | bot => simp only [hazIn, JE_bot, cumE_coe, cumE_bot]; rw [← add_sub_assoc, exp_sub, exp_log hb, sub_zero]
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe a =>
    have h := EReal.coe_lt_coe_iff.1 hAB
    simp only [hazIn, JE_coe, cumE_coe]
    rw [exp_add, J, exp_log (whole_pos h b), whole_eq h hb.ne', exp_add, exp_add]; ring

/-- For an Exponential, whose hazard is constant in the age `v`, `b` is held at 0: the hazard from `A` to `B` is `e^μ (B - A)`. -/
lemma hazIn_constant {a : ℝ} (hAB : a < B) (μ : ℝ) : hazIn μ 0 a B = exp μ * (B - a) := by
  rw [hazIn, JE_coe, J_zero hAB, exp_add, exp_log (sub_pos.2 hAB)]

/-! ## A row -/

/-- The law of the smallest value, and its density. -/
noncomputable def smallF (z : ℝ) : ℝ := 1 - exp (-exp z)
noncomputable def smallDens (z : ℝ) : ℝ := exp (z - exp z)

/-- What a row adds, in these coordinates: `[μ + b s] - H_ls + [g(t_se)] - [g(t_lr)]`, the first for an exact failure, the second where the row starts inside its window, the third for a range with a finite end, the last for
a window with one. -/
noncomputable def smallRow (row : LineRow) (μ b : ℝ) : ℝ :=
  (match row.seen with
    | .at s => μ + b * s - hazIn μ b row.l s
    | .within s e =>
      -(cumE μ b s - cumE μ b row.l) + atEnd (fun e => -q (μ + JE s e b)) e) -
    atEnd (fun r => -q (μ + JE row.l r b)) row.r

/-- The log of a chance: minus the hazard up to the first age, and `g` of the hazard between. -/
lemma log_small_chance (hb : 0 < b) {A B : EReal} (hAB : A < B) (μ : ℝ) :
    log (chanceIn smallF (μ - log b) b A B) = -cumE μ b A + atEnd (fun e => -q (μ + JE A e b)) B := by
  have surv : ∀ v : ℝ, exp (μ - log b + b * v) = cumE μ b v := fun v => by
    rw [cumE_coe, show μ - log b + b * v = μ + b * v - log b by ring, exp_sub, exp_log hb]
  have low : ∀ X : EReal, X < ⊤ → 1 - failedBy smallF (μ - log b) b X = exp (-cumE μ b X) := fun X hX => by
    induction X with
    | bot => simp
    | top => exact absurd hX (lt_irrefl _)
    | coe v => rw [failedBy_coe, smallF, surv]; ring
  have hA := low A (hAB.trans_le le_top)
  induction B with
  | bot => exact absurd hAB (not_lt.2 bot_le)
  | top =>
    have : chanceIn smallF (μ - log b) b A ⊤ = exp (-cumE μ b A) := by rw [← hA]; rfl
    rw [this, log_exp]; simp
  | coe e =>
    have he := low e (EReal.coe_lt_top e)
    have h : chanceIn smallF (μ - log b) b A e = exp (-cumE μ b A) * (1 - exp (-exp (μ + JE A e b))) := by
      have e1 : chanceIn smallF (μ - log b) b A e = exp (-cumE μ b A) - exp (-cumE μ b e) := by rw [← hA, ← he]; simp only [chanceIn]; ring
      have e2 : exp (μ + JE A e b) = cumE μ b e - cumE μ b A := hazIn_eq hAB hb μ
      rw [e1, e2, mul_sub, mul_one, ← exp_add]; congr 2; ring
    rw [h, log_mul (exp_pos _).ne' (seen_pos _).ne', log_exp]; simp only [atEnd_coe, q]; ring

/-- **The row** of the page, for the smallest value's law. (`μ - log b` is `x'k`.) -/
theorem smallest_row {row : LineRow} (hr : row.Legal) (hb : 0 < b) (μ : ℝ) : rowTerm smallF smallDens row (μ - log b) b = smallRow row μ b := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := hr
  cases seen with
  | «at» s =>
    obtain ⟨h1, h2⟩ : l < s ∧ (s : EReal) ≤ r := h
    have d : log (b * smallDens (μ - log b + b * s)) = μ + b * s - cumE μ b s := by
      rw [smallDens, log_mul hb.ne' (exp_pos _).ne', log_exp]
      have : exp (μ - log b + b * s) = cumE μ b s := by rw [cumE_coe, show μ - log b + b * s = μ + b * s - log b by ring, exp_sub, exp_log hb]
      rw [this]; ring
    simp only [rowTerm, smallRow]
    rw [d, log_small_chance hb (h1.trans_le h2), hazIn_eq h1 hb]; ring
  | within A B =>
    obtain ⟨h1, h2, h3⟩ : l ≤ A ∧ A < B ∧ B ≤ r := h
    simp only [rowTerm, smallRow]
    rw [log_small_chance hb h2, log_small_chance hb ((h1.trans_lt h2).trans_le h3)]; ring

/-! ## Lemma 5 -/

/-- `χ(H) = -log((1 - e^(-H)) / H)`. -/
noncomputable def chi (H : ℝ) : ℝ := -log ((1 - exp (-H)) / H)

/-- Its slope. -/
noncomputable def chiSlope (H : ℝ) : ℝ := 1 / H - 1 / (exp H - 1)

lemma chi_exp (t : ℝ) : chi (exp t) = t + q t := by
  rw [chi, log_div (seen_pos t).ne' (exp_pos t).ne', log_exp, q]; ring

lemma chiSlope_exp (t : ℝ) : chiSlope (exp t) = (1 - eps t) / exp t := by
  have a := (WeibullRegressions.grown_pos t).ne'
  rw [chiSlope, eps]; field_simp

lemma hasDeriv_chi {H : ℝ} (hH : 0 < H) : HasDerivAt chi (chiSlope H) H := by
  have e : chi =ᶠ[𝓝 H] fun H => log H + q (log H) := by
    filter_upwards [lt_mem_nhds hH] with x hx
    have := chi_exp (log x); rwa [exp_log hx] at this
  refine HasDerivAt.congr_of_eventuallyEq ?_ e
  have l := hasDerivAt_log hH.ne'
  refine (l.add ((hasDeriv_q _).comp H l)).congr_deriv ?_
  have := chiSlope_exp (log H)
  rw [exp_log hH] at this; rw [this]; field_simp; ring

/-- **Lemma 5** of truncated_regressions.rst. (a) `g(t) = log(1 - e^(-e^t))` rises, is concave, and is at most 0 and at most `t`. (b) `χ` rises and is concave on `H > 0`, with the slope `1/H - 1/(e^H - 1)`, which is above 0 and
below `1/2` and `1/H`. -/
theorem smallest_lemma5 :
    (StrictMono (fun t => -q t) ∧ StrictConcaveOn ℝ univ (fun t => -q t) ∧ ∀ t, HasDerivAt (fun t => -q t) (eps t) t ∧ -q t ≤ min 0 t) ∧
      StrictMonoOn chi (Ioi 0) ∧ StrictConcaveOn ℝ (Ioi 0) chi ∧ ∀ H, 0 < H → HasDerivAt chi (chiSlope H) H ∧ 0 < chiSlope H ∧ chiSlope H < 1 / 2 ∧ chiSlope H < 1 / H := by
  have dg : ∀ t, HasDerivAt (fun t => -q t) (eps t) t := fun t => (hasDeriv_q t).neg.congr_deriv (neg_neg _)
  have anti : StrictAnti eps := strictAnti_of_deriv_neg fun t => by rw [(hasDeriv_eps t).deriv]; exact neg_neg_of_pos (qBend_pos t)
  have sl : ∀ H, 0 < H → 0 < chiSlope H ∧ chiSlope H < 1 / 2 ∧ chiSlope H < 1 / H := fun H hH => by
    have k := chiSlope_exp (log H)
    have a := eps_lt_one (log H); have b := eps_gt (log H); have c := eps_pos (log H)
    rw [exp_log hH] at k b
    rw [k]
    refine ⟨div_pos (by linarith) hH, ?_, div_lt_div_of_pos_right (by linarith) hH⟩
    rw [div_lt_iff₀ hH]; linarith
  refine ⟨⟨strictMono_of_deriv_pos fun t => by rw [(dg t).deriv]; exact eps_pos t, ?_, fun t => ⟨dg t, le_min (neg_nonpos.2 (q_nonneg t)) (by linarith [q_ge t])⟩⟩, ?_, ?_, fun H hH => ⟨hasDeriv_chi hH, sl H hH⟩⟩
  · refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ (fun t _ => (dg t).continuousAt.continuousWithinAt) fun x _ y _ hxy => ?_
    rw [(dg x).deriv, (dg y).deriv]; exact anti hxy
  · refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun t ht => (hasDeriv_chi ht).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Ioi] at ht
    rw [(hasDeriv_chi ht).deriv]; exact (sl t ht).1
  · -- the second slope: `e^H / (e^H - 1)² < 1 / H²`
    refine GeneralBest.strictConcaveOn_of_derivs (f' := chiSlope) (f'' := fun H => -(1 / H ^ 2) + exp H / (exp H - 1) ^ 2) (convex_Ioi 0) fun H hH => ⟨hasDeriv_chi hH, ?_, ?_⟩
    · have hH : 0 < H := hH
      have g0 : exp H - 1 ≠ 0 := (sub_pos.2 (one_lt_exp_iff.2 hH)).ne'
      have a := ((hasDerivAt_const H (1 : ℝ)).div (hasDerivAt_id H) hH.ne').sub ((hasDerivAt_const H (1 : ℝ)).div ((hasDerivAt_exp H).sub_const 1) g0)
      refine a.congr_deriv ?_
      simp only [id]; ring
    · have hH : 0 < H := hH
      have g0 : 0 < exp H - 1 := sub_pos.2 (one_lt_exp_iff.2 hH)
      -- `H e^(H/2) < e^H - 1`
      have s : H < 2 * sinh (H / 2) := by have := self_lt_sinh_iff.2 (half_pos hH); linarith
      have e2 : exp H = exp (H / 2) * exp (H / 2) := by rw [← exp_add]; ring_nf
      have e3 : exp (H / 2) * exp (-(H / 2)) = 1 := by rw [← exp_add]; simp
      have k : H * exp (H / 2) < exp H - 1 := by
        have : (2 * sinh (H / 2)) * exp (H / 2) = exp H - 1 := by rw [sinh_eq, e2]; linear_combination -e3
        rw [← this]; exact mul_lt_mul_of_pos_right s (exp_pos _)
      have k2 := pow_lt_pow_left₀ k (by positivity) two_ne_zero
      rw [mul_pow, sq (exp (H / 2)), ← e2] at k2
      show -(1 / H ^ 2) + exp H / (exp H - 1) ^ 2 < 0
      have : exp H / (exp H - 1) ^ 2 < 1 / H ^ 2 := by rw [div_lt_div_iff₀ (by positivity) (by positivity)]; linarith
      linarith

/-! ## Ceilings from a line -/

section line
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- What is at most a number and a linear function has that for a ceiling. -/
lemma line_ceiling {g : E → ℝ} (L : E →L[ℝ] ℝ) (a : ℝ) (h : ∀ θ ∈ c.set, θ ∈ M → g θ ≤ a + L θ) : IsCeiling c M g (fun j => a + L (c.P j)) fun k => L (c.D k) := by
  intro w w' hw hM
  refine (h _ ⟨w, w', hw, rfl⟩ hM).trans (le_of_eq ?_)
  have e : L (c.at w w') = ∑ j, w j * L (c.P j) + ∑ k, w' k * L (c.D k) := by simp [Cell.at]
  have e1 : ∑ j, w j * (a + L (c.P j)) = a + ∑ j, w j * L (c.P j) := by simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw.one, one_mul]
  rw [e, e1]; ring

end line

/-! ## Lemma 6 -/

/-- **Lemma 6** of truncated_regressions.rst. Minus the hazard run through is at most its tangent plane at any `(μ0, b0)`, `b0 > 0`, and at most 0. -/
theorem hazard_tangent (hAB : A < B) (hb : 0 < b) {b0 : ℝ} (h0 : 0 < b0) (μ μ0 : ℝ) :
    -hazIn μ b A B ≤ -hazIn μ0 b0 A B * (1 + (μ - μ0) + meanE A B b0 * (b - b0)) ∧ -hazIn μ b A B ≤ 0 := by
  refine ⟨?_, neg_nonpos.2 (exp_pos _).le⟩
  have t := JE_tangent hAB hb h0
  have e := add_one_le_exp (μ + JE A B b - (μ0 + JE A B b0))
  have p := exp_pos (μ0 + JE A B b0)
  have k : hazIn μ b A B = hazIn μ0 b0 A B * exp (μ + JE A B b - (μ0 + JE A B b0)) := by rw [hazIn, hazIn, ← exp_add]; ring_nf
  rw [k, neg_mul, neg_le_neg_iff]
  exact mul_le_mul_of_nonneg_left (by linarith) p.le

/-- **Lemma 6**, the slopes along a direction `(μ, β)`: an exact failure at `s` with that ceiling has `μ + β s - H0 (μ + m β)`, which is `β (s - m)` for the point with `H0 = 1`, whatever `μ` is. -/
theorem hazard_tangent_slope (μ β s m H0 : ℝ) :
    μ + β * s - H0 * (μ + m * β) = (1 - H0) * (μ + β * s) + H0 * (β * (s - m)) ∧ (H0 = 1 → μ + β * s - H0 * (μ + m * β) = β * (s - m)) :=
  ⟨by ring, fun h => by rw [h]; ring⟩

/-! ## Lemma 7 -/

/-- **Lemma 7 (a), (b)** of truncated_regressions.rst: `g(t) ≤ g(t0) + f(H0) (t - t0)` for any `t0`, `g(t) ≤ 0` and `g(t) ≤ t`. The slope `f(H0)` is above 0. -/
theorem range_tangent (t t0 : ℝ) : -q t ≤ -q t0 + eps t0 * (t - t0) ∧ 0 < eps t0 ∧ -q t ≤ 0 ∧ -q t ≤ t := by
  obtain ⟨⟨-, c, h⟩, -⟩ := smallest_lemma5
  have := concave_le_tangent c.concaveOn (mem_univ t0) (mem_univ t) (h t0).1.hasFDerivAt
  simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at this
  exact ⟨by linarith, eps_pos t0, (h t).2.trans (min_le_left _ _), (h t).2.trans (min_le_right _ _)⟩

section seven
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E} {M : Set E}

/-- `t_se = μ + J_se(b)` with a finite `s` has the ceiling of Lemma 2: its values at the points, `b = 0` included, and `μ + b e` along the directions. -/
theorem hazLog_ceiling {s e : ℝ} (hse : s < e) (m b : E →L[ℝ] ℝ) (hd : ∀ k, 0 ≤ b (c.D k)) :
    IsCeiling c M (fun θ => m θ + J s e (b θ)) (fun j => m (c.P j) + J s e (b (c.P j))) fun k => m (c.D k) + e * b (c.D k) := by
  intro w w' hw hM
  have a := J_ceiling (c := c) (M := M) hse b hd w w' hw hM
  have l := linear_ceiling (c := c) (M := M) m w w' hw hM
  simp only [mul_add, Finset.sum_add_distrib] at *
  linarith

/-- With `s = -∞`, on a cell with `b > 0` at every point. -/
theorem hazLog_ceiling_start {e : ℝ} (m b : E →L[ℝ] ℝ) (hp : ∀ j, 0 < b (c.P j)) (hd : ∀ k, 0 ≤ b (c.D k)) :
    IsCeiling c M (fun θ => m θ + JE ⊥ e (b θ)) (fun j => m (c.P j) + JE ⊥ e (b (c.P j))) fun k => m (c.D k) + e * b (c.D k) := by
  have pos : c.set ⊆ {θ | 0 < b θ} := by
    rintro _ ⟨w, w', hw, rfl⟩
    have e1 : b (c.at w w') = ∑ j, w j * b (c.P j) + ∑ k, w' k * b (c.D k) := by simp [Cell.at]
    show 0 < b (c.at w w')
    rw [e1]
    have h2 : 0 ≤ ∑ k, w' k * b (c.D k) := Finset.sum_nonneg fun k _ => mul_nonneg (hw.pos' k) (hd k)
    have nn : ∀ j ∈ Finset.univ, 0 ≤ w j * b (c.P j) := fun j _ => mul_nonneg (hw.pos j) (hp j).le
    have h1 : 0 < ∑ j, w j * b (c.P j) := by
      refine lt_of_le_of_ne (Finset.sum_nonneg nn) fun h0 => ?_
      have z : ∀ j, w j = 0 := fun j => (mul_eq_zero.1 ((Finset.sum_eq_zero_iff_of_nonneg nn).1 h0.symm j (Finset.mem_univ j))).resolve_right (hp j).ne'
      have := hw.one; simp [z] at this
    linarith
  -- `-log b` is convex and grows more slowly than any line
  have cv : ConvexOn ℝ c.set fun θ => -log (b θ) :=
    (strictConcaveOn_log_Ioi.concaveOn.neg.comp_linearMap b.toLinearMap).subset pos c.convex
  have ls : LowerSemicontinuousOn (fun θ => -log (b θ)) c.set :=
    (ContinuousOn.neg (b.continuous.continuousOn.log fun θ hθ => (pos hθ).ne')).lowerSemicontinuousOn
  intro w w' hw hM
  have key := corners_are_ceiling cv ls (s := fun _ => 0) (fun k => ⟨c.at w w', ⟨w, w', hw, rfl⟩, ?_⟩) w w' hw (mem_univ _)
  · have l := linear_ceiling (c := c) (M := M) (m + e • b) w w' hw hM
    simp only [JE_bot, mul_zero, Finset.sum_const_zero, add_zero] at *
    simp only [_root_.add_apply, _root_.smul_apply, smul_eq_mul, mul_add, Finset.sum_add_distrib, mul_sub, Finset.sum_sub_distrib, mul_neg, Finset.sum_neg_distrib] at *
    have e2 : ∑ j, w j * (b (c.P j) * e) = ∑ j, w j * (e * b (c.P j)) := Finset.sum_congr rfl fun j _ => by ring
    rw [e2]; linarith
  · set u := b (c.at w w') with hu
    have u0 : 0 < u := pos ⟨w, w', hw, rfl⟩
    rcases (hd k).eq_or_lt with h0 | h0
    · have : (fun t : ℝ => -log (b (c.at w w' + t • c.D k)) / t) = fun t => -log u / t := by
        funext t; rw [map_add, map_smul, ← h0, smul_zero, add_zero]
      rw [this]; exact tendsto_const_nhds.div_atTop tendsto_id
    · have a : Tendsto (fun t : ℝ => u + t * b (c.D k)) atTop atTop := tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const h0)
      have l1 : Tendsto (fun x : ℝ => log x / x) atTop (𝓝 0) := by simpa using Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero
      have r : Tendsto (fun t : ℝ => (u + t * b (c.D k)) / t) atTop (𝓝 (b (c.D k))) := by
        have : Tendsto (fun t : ℝ => u / t + b (c.D k)) atTop (𝓝 (0 + b (c.D k))) := (tendsto_const_nhds.div_atTop tendsto_id).add_const _
        rw [zero_add] at this
        refine this.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with t ht; field_simp
      have := ((l1.comp a).mul r).neg
      rw [zero_mul, neg_zero] at this
      refine this.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with t ht
      have p : 0 < u + t * b (c.D k) := by positivity
      simp only [Function.comp_apply, map_add, map_smul, smul_eq_mul, ← hu]
      field_simp

/-- A function that is at most a mix of a ceiled one: `a + p g` with `p ≥ 0`. -/
lemma scaled_ceiling {g : E → ℝ} {pl : Fin c.J → ℝ} {pl' : Fin c.K → ℝ} (h : IsCeiling c M g pl pl') (a : ℝ) {p : ℝ} (hp : 0 ≤ p) :
    IsCeiling c M (fun θ => a + p * g θ) (fun j => a + p * pl j) fun k => p * pl' k := by
  intro w w' hw hM
  have k := mul_le_mul_of_nonneg_left (h w w' hw hM) hp
  have e1 : ∑ j, w j * (a + p * pl j) = a + p * ∑ j, w j * pl j := by
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw.one, one_mul, Finset.mul_sum]
    congr 1; exact Finset.sum_congr rfl fun j _ => by ring
  have e2 : ∑ k, w' k * (p * pl' k) = p * ∑ k, w' k * pl' k := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [e1, e2]; linarith

/-- **Lemma 7 (a)** as a ceiling over a cell: `g(t0) + f(H0) (t_se - t0)` at the points, `f(H0) (μ + b e)` along the directions. The start `s` is finite, or `b > 0` at every point of the cell. -/
theorem range_ceiling {s : EReal} {e : ℝ} (hse : s < e) (m b : E →L[ℝ] ℝ) (hs : s = ⊥ → ∀ j, 0 < b (c.P j)) (hd : ∀ k, 0 ≤ b (c.D k)) (t0 : ℝ) :
    IsCeiling c M (fun θ => -q (m θ + JE s e (b θ))) (fun j => -q t0 + eps t0 * (m (c.P j) + JE s e (b (c.P j)) - t0)) fun k => eps t0 * (m (c.D k) + e * b (c.D k)) := by
  have base : IsCeiling c M (fun θ => m θ + JE s e (b θ)) (fun j => m (c.P j) + JE s e (b (c.P j))) fun k => m (c.D k) + e * b (c.D k) := by
    induction s with
    | bot => exact hazLog_ceiling_start m b (hs rfl) hd
    | top => exact absurd hse (not_lt.2 le_top)
    | coe s => exact hazLog_ceiling (EReal.coe_lt_coe_iff.1 hse) m b hd
  have k := scaled_ceiling base (-q t0 - eps t0 * t0) (eps_pos t0).le
  intro w w' hw hM
  have a := k w w' hw hM
  refine ((range_tangent _ t0).1).trans ?_
  have e1 : ∀ x, -q t0 + eps t0 * (x - t0) = -q t0 - eps t0 * t0 + eps t0 * x := fun x => by ring
  simp only [e1]; exact a

/-- **Lemma 7 (c)** of truncated_regressions.rst. A range from the start, on a cell some of whose points have `b = 0`, but none of its directions. Let `0 < κ` be no larger than any `b > 0` at its points, `p b + p0 ≥ -log b` for the `b ≥ κ` of
the cell, and `y = g(t0) + f(H0) (μ + b e + p b + p0 - t0)`. If `y ≥ 0` at each point with `b = 0`, and at the place with `b = κ` on each edge from such a point to one with `b > 0` and along each direction, then `g(t_se) ≤ y` at every member of the cell. -/
theorem range_ceiling_from_edge {e : ℝ} (m b : E →L[ℝ] ℝ) (hp : ∀ j, 0 ≤ b (c.P j)) (hd : ∀ k, 0 < b (c.D k)) {κ : ℝ} (h0 : 0 < κ) (hκ : ∀ j, 0 < b (c.P j) → κ ≤ b (c.P j))
    {p p0 : ℝ} (hl : ∀ θ ∈ c.set, κ ≤ b θ → -log (b θ) ≤ p * b θ + p0) (t0 : ℝ)
    (y : E → ℝ) (hy : ∀ θ, y θ = -q t0 + eps t0 * (m θ + b θ * e + (p * b θ + p0) - t0))
    (h1 : ∀ i, b (c.P i) = 0 → 0 ≤ y (c.P i))
    (h2 : ∀ i, b (c.P i) = 0 → ∀ j, 0 < b (c.P j) → 0 ≤ y (c.P i + (κ / b (c.P j)) • (c.P j - c.P i)))
    (h3 : ∀ i, b (c.P i) = 0 → ∀ k, 0 ≤ y (c.P i + (κ / b (c.D k)) • c.D k)) :
    ∀ θ ∈ c.set, 0 < b θ → -q (m θ + JE ⊥ e (b θ)) ≤ y θ := by
  intro θ hθ hbθ
  have f0 := eps_pos t0
  rcases le_or_gt κ (b θ) with hge | hlt
  · -- the tangent, with the line in the place of `-log b`
    have a := (range_tangent (m θ + JE ⊥ e (b θ)) t0).1
    have l := hl θ hθ hge
    rw [hy]; simp only [JE_bot] at a ⊢
    have : eps t0 * (m θ + (b θ * e - log (b θ)) - t0) ≤ eps t0 * (m θ + b θ * e + (p * b θ + p0) - t0) := mul_le_mul_of_nonneg_left (by linarith) f0.le
    linarith
  -- below `κ` the line is not below 0
  refine ((range_tangent _ t0).2.2.1).trans ?_
  obtain ⟨w, w', hw, rfl⟩ := hθ
  -- `y` is a number and a linear function
  let L : E →L[ℝ] ℝ := eps t0 • (m + (e + p) • b)
  let a0 := -q t0 + eps t0 * (p0 - t0)
  have yL : ∀ θ, y θ = a0 + L θ := fun θ => by rw [hy]; simp only [a0, L, _root_.smul_apply, _root_.add_apply, smul_eq_mul]; ring
  have yat : y (c.at w w') = ∑ j, w j * y (c.P j) + ∑ k, w' k * L (c.D k) := by
    have e1 : ∑ j, w j * y (c.P j) = a0 + ∑ j, w j * L (c.P j) := by simp only [yL, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw.one, one_mul]
    rw [e1, yL]; simp only [Cell.at, map_add, map_sum, map_smul, smul_eq_mul]; ring
  have bat : b (c.at w w') = ∑ j, w j * b (c.P j) + ∑ k, w' k * b (c.D k) := by simp [Cell.at]
  -- the point with `b = 0` at which `y` is the least
  let Z := Finset.univ.filter fun i => b (c.P i) = 0
  have hZ : Z.Nonempty := by
    by_contra hne
    rw [Finset.not_nonempty_iff_eq_empty] at hne
    have all : ∀ j, κ ≤ b (c.P j) := fun j => hκ j (lt_of_le_of_ne (hp j) fun h => by
      have : j ∈ Z := Finset.mem_filter.2 ⟨Finset.mem_univ j, h.symm⟩
      rw [hne] at this; simp at this)
    have a : ∑ j, w j * κ ≤ ∑ j, w j * b (c.P j) := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (all j) (hw.pos j)
    rw [← Finset.sum_mul, hw.one, one_mul] at a
    have b0 : 0 ≤ ∑ k, w' k * b (c.D k) := Finset.sum_nonneg fun k _ => mul_nonneg (hw.pos' k) (hd k).le
    rw [bat] at hlt; linarith
  obtain ⟨i, hi, hmin⟩ := Z.exists_min_image (fun i => y (c.P i)) hZ
  have bi : b (c.P i) = 0 := (Finset.mem_filter.1 hi).2
  set s := y (c.P i) with hs
  have s0 : 0 ≤ s := h1 i bi
  have pt : ∀ j, (1 - b (c.P j) / κ) * s ≤ y (c.P j) := fun j => by
    rcases (hp j).eq_or_lt with h | h
    · rw [← h, zero_div, sub_zero, one_mul]; exact hmin j (Finset.mem_filter.2 ⟨Finset.mem_univ j, h.symm⟩)
    · have k := h2 i bi j h
      have e1 : y (c.P i + (κ / b (c.P j)) • (c.P j - c.P i)) = s + κ / b (c.P j) * (y (c.P j) - s) := by
        rw [hs, yL, yL, yL]; simp only [map_add, map_smul, map_sub, smul_eq_mul]; ring
      rw [e1] at k
      have k2 := mul_nonneg (div_pos h h0).le k
      have e2 : b (c.P j) / κ * (s + κ / b (c.P j) * (y (c.P j) - s)) = b (c.P j) / κ * s + (y (c.P j) - s) := by field_simp
      rw [e2] at k2; linarith
  have wy : ∀ k, -(b (c.D k) / κ) * s ≤ L (c.D k) := fun k => by
    have k1 := h3 i bi k
    have e1 : y (c.P i + (κ / b (c.D k)) • c.D k) = s + κ / b (c.D k) * L (c.D k) := by
      rw [hs, yL, yL]; simp only [map_add, map_smul, smul_eq_mul]; ring
    rw [e1] at k1
    have k2 := mul_nonneg (div_pos (hd k) h0).le k1
    have hk := (hd k).ne'
    have e2 : b (c.D k) / κ * (s + κ / b (c.D k) * L (c.D k)) = b (c.D k) / κ * s + L (c.D k) := by field_simp
    rw [e2] at k2; linarith
  have lower : (1 - b (c.at w w') / κ) * s ≤ y (c.at w w') := by
    rw [yat, bat]
    have a : ∑ j, w j * ((1 - b (c.P j) / κ) * s) ≤ ∑ j, w j * y (c.P j) := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (pt j) (hw.pos j)
    have d : ∑ k, w' k * (-(b (c.D k) / κ) * s) ≤ ∑ k, w' k * L (c.D k) := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (wy k) (hw.pos' k)
    refine le_trans (le_of_eq ?_) (add_le_add a d)
    have a1 : ∑ j, w j * ((1 - b (c.P j) / κ) * s) = s - s / κ * ∑ j, w j * b (c.P j) := by
      have : ∀ j, w j * ((1 - b (c.P j) / κ) * s) = w j * s - s / κ * (w j * b (c.P j)) := fun j => by ring
      simp only [this, Finset.sum_sub_distrib, ← Finset.sum_mul, hw.one, one_mul, ← Finset.mul_sum]
    have d1 : ∑ k, w' k * (-(b (c.D k) / κ) * s) = -(s / κ * ∑ k, w' k * b (c.D k)) := by
      rw [Finset.mul_sum, ← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun k _ => by ring
    rw [a1, d1]; ring
  refine le_trans (mul_nonneg ?_ s0) lower
  rw [sub_nonneg, div_le_one h0]; exact hlt.le

end seven

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.smallest_row
#print axioms Surpyval.TruncatedRegressions.smallest_lemma5
#print axioms Surpyval.TruncatedRegressions.hazard_tangent
#print axioms Surpyval.TruncatedRegressions.range_ceiling
#print axioms Surpyval.TruncatedRegressions.range_ceiling_from_edge
