import SurpyvalProofs.PromotionWeibullBest

/-!
# PromotionTime with a Weibull F₀: a ceiling over the shapes

Theorem 24 of `docs/proofs/counts.rst`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionCeiling

open PromotionRows PromotionExists PromotionWeibull PromotionWeibullEnds PromotionWeibullBest

variable {rows : List PRow}

/-! ## Theorem 24 (a) -/

/-- What the page's `Q(w)` is the highest value of, over `κ` and `q ≥ 0`: the ages `w` can be any numbers above 0. -/
noncomputable def atAges (rows : List PRow) (w : PRow → ℝ) (κ q : ℝ) : ℝ := (rows.map fun r => r.n * ((if r.failed then κ - q * w r else 0) - exp κ * expInt q (w r))).sum

lemma WLik_ages (b κ q : ℝ) : WLik rows b κ q = shapePart rows b + atAges rows (fun r => r.x ^ b) κ q := by
  unfold WLik shapePart atAges
  induction rows with
  | nil => simp
  | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [ih]; split_ifs <;> ring

/-- `log b` and `b - 1` taken out. -/
lemma shapePart_eq (b : ℝ) : shapePart rows b = failWeight rows * log b + (b - 1) * sumDY rows := by
  unfold shapePart failWeight sumDY
  induction rows with
  | nil => simp
  | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [ih]; split_ifs <;> ring

/-- `∫_0^w e^(-q u) du` is concave in `w`. -/
lemma expInt_concave {q w0 w1 s t : ℝ} (hq : 0 ≤ q) (h0 : 0 ≤ w0) (h1 : 0 ≤ w1) (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1) : s * expInt q w0 + t * expInt q w1 ≤ expInt q (s * w0 + t * w1) := by
  have hw : 0 ≤ s * w0 + t * w1 := add_nonneg (mul_nonneg hs h0) (mul_nonneg ht h1)
  rcases hq.eq_or_lt with rfl | hq
  · unfold expInt; simp [h0, h1, hw]
  · rw [expInt_eq hq.ne' h0, expInt_eq hq.ne' h1, expInt_eq hq.ne' hw]
    have := convexOn_exp.2 (mem_univ (-(q * w0))) (mem_univ (-(q * w1))) hs ht hst
    simp only [smul_eq_mul] at this
    have e : -(q * (s * w0 + t * w1)) = s * -(q * w0) + t * -(q * w1) := by ring
    rw [e, mul_div_assoc', mul_div_assoc', ← add_div]
    refine div_le_div_of_nonneg_right ?_ hq.le
    nlinarith

/-- **Theorem 24 (a)** of counts.rst. For `b₀ ≤ b ≤ b₁` let `w(b)` be the tangents of `e^(b y)`, each at a number `β` of its row, all above 0 at both ends, and let `Q₀` and `Q₁` be no lower than `Q(w(b₀))` and `Q(w(b₁))`. Then `P(b)` is at most `R log b + (b - 1) Σ d y` and the straight line from `Q₀` to `Q₁`. -/
theorem promotion_weibull_chord (h : FromNew rows) {b0 b1 : ℝ} (hb : b0 < b1) {β : PRow → ℝ} {Q0 Q1 : ℝ}
    (p0 : ∀ r ∈ rows, 0 < exp (β r * log r.x) * (1 + (b0 - β r) * log r.x)) (p1 : ∀ r ∈ rows, 0 < exp (β r * log r.x) * (1 + (b1 - β r) * log r.x))
    (h0 : ∀ κ q, 0 ≤ q → atAges rows (fun r => exp (β r * log r.x) * (1 + (b0 - β r) * log r.x)) κ q ≤ Q0) (h1 : ∀ κ q, 0 ≤ q → atAges rows (fun r => exp (β r * log r.x) * (1 + (b1 - β r) * log r.x)) κ q ≤ Q1)
    {b : ℝ} (hb' : b ∈ Icc b0 b1) (κ : ℝ) {q : ℝ} (hq : 0 ≤ q) :
    WLik rows b κ q ≤ failWeight rows * log b + (b - 1) * sumDY rows + Q0 + (Q1 - Q0) * ((b - b0) / (b1 - b0)) := by
  rw [WLik_ages, shapePart_eq]
  set t := (b - b0) / (b1 - b0) with ht
  have d : 0 < b1 - b0 := sub_pos.mpr hb
  have t0 : 0 ≤ t := div_nonneg (sub_nonneg.mpr hb'.1) d.le
  have t1 : t ≤ 1 := by rw [ht, div_le_one d]; linarith [hb'.2]
  have bt : b = (1 - t) * b0 + t * b1 := by rw [ht]; field_simp; ring
  set w0 : PRow → ℝ := fun r => exp (β r * log r.x) * (1 + (b0 - β r) * log r.x) with hw0
  set w1 : PRow → ℝ := fun r => exp (β r * log r.x) * (1 + (b1 - β r) * log r.x) with hw1
  have key : atAges rows (fun r => r.x ^ b) κ q ≤ (1 - t) * atAges rows w0 κ q + t * atAges rows w1 κ q := by
    have e : (1 - t) * atAges rows w0 κ q + t * atAges rows w1 κ q = (rows.map fun r => r.n * ((if r.failed then κ - q * ((1 - t) * w0 r + t * w1 r) else 0) - exp κ * ((1 - t) * expInt q (w0 r) + t * expInt q (w1 r)))).sum := by
      unfold atAges
      clear h h0 h1 p0 p1
      induction rows with
      | nil => simp
      | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; split_ifs <;> ring
    rw [e]
    unfold atAges
    refine List.sum_le_sum fun r hr => mul_le_mul_of_nonneg_left ?_ (row_pos h hr).2.le
    -- the tangent is below
    have low : (1 - t) * w0 r + t * w1 r ≤ r.x ^ b := by
      have e1 : (1 - t) * w0 r + t * w1 r = exp (β r * log r.x) * (1 + (b - β r) * log r.x) := by simp only [hw0, hw1]; rw [bt]; ring
      have e2 : r.x ^ b = exp (β r * log r.x) * exp ((b - β r) * log r.x) := by rw [rpow_def_of_pos (row_pos h hr).1, ← exp_add]; congr 1; ring
      rw [e1, e2]
      exact mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp ((b - β r) * log r.x)]) (exp_pos _).le
    have cc := expInt_concave hq (p0 r hr).le (p1 r hr).le (sub_nonneg.mpr t1) t0 (by ring)
    have mm := expInt_mono (q := q) low
    have := mul_le_mul_of_nonneg_left (cc.trans mm) (exp_pos κ).le
    have k := mul_le_mul_of_nonneg_left low hq
    split_ifs <;> linarith
  have a0 := mul_le_mul_of_nonneg_left (h0 κ q hq) (sub_nonneg.mpr t1)
  have a1 := mul_le_mul_of_nonneg_left (h1 κ q hq) t0
  linarith

/-! ## Theorem 24 (b) -/

/-- **Theorem 24 (b)** of counts.rst. Let `ℓ₀` be the log-likelihood of a member. Let intervals cover the shapes at which neither bound of Theorem 23 (b) is below `ℓ₀`, each with a ceiling over it, such as that of part (a), of at most `ℓ₀ + δ`. Then no member is above `ℓ₀ + δ`. If moreover on each interval either the ceiling is below `ℓ₀`, or every law with `q = 0` at its shapes is, there is a best answer. (Finitely many intervals are not asked for.) -/
theorem promotion_weibull_cover (h : WeibRows rows) {m0 : ℝ × ℝ × ℝ} (hm0 : m0 ∈ weibSet) {l0 δ Y : ℝ} (hl : promoLik rows m0.1 (weibDens m0.2.1 m0.2.2) = l0) (hδ : 0 ≤ δ) (hY : ∃ r ∈ rows, r.failed = true ∧ log r.x = Y)
    {I : Set (ℝ × ℝ)} {ceil : ℝ × ℝ → ℝ} (hc : ∀ i ∈ I, ∀ b ∈ Icc i.1 i.2, 0 < b → ∀ κ q, 0 ≤ q → WLik rows b κ q ≤ ceil i) (hle : ∀ i ∈ I, ceil i ≤ l0 + δ)
    (cover : ∀ b, 0 < b → -sumDY rows + failWeight rows * (log b - 1) < l0 ∨
      -sumDY rows + failWeight rows * log b - b * lag rows Y + earlyW rows Y * log (earlyW rows Y / stayW rows Y) - earlyW rows Y + earlyW rows Y * log (earlyW rows Y / atW rows Y) - earlyW rows Y + atW rows Y - (failWeight rows - earlyW rows Y) < l0 ∨ ∃ i ∈ I, b ∈ Icc i.1 i.2) :
    (∀ m ∈ weibSet, promoLik rows m.1 (weibDens m.2.1 m.2.2) ≤ l0 + δ) ∧
      ((∀ i ∈ I, ceil i < l0 ∨ ∀ b ∈ Icc i.1 i.2, 0 < b → WLik rows b (log (cAt rows b)) 0 < l0) → ∃ m, Highest (fun m : ℝ × ℝ × ℝ => promoLik rows m.1 (weibDens m.2.1 m.2.2)) weibSet m) := by
  have val : ∀ m ∈ weibSet, promoLik rows m.1 (weibDens m.2.1 m.2.2) = WLik rows m.2.2 (log (m.1 * m.2.1 ^ (-m.2.2))) (m.2.1 ^ (-m.2.2)) := fun m hm => weib_promo h.1 hm.1 hm.2.1 hm.2.2
  -- what is as high as `ℓ₀` is over an interval
  have inside : ∀ b κ q, 0 < b → 0 ≤ q → l0 ≤ WLik rows b κ q → ∃ i ∈ I, b ∈ Icc i.1 i.2 := fun b κ q hb hq hge => by
    rcases cover b hb with h1 | h1 | h1
    · exact absurd (hge.trans (promotion_weibull_bound_one h.1 b κ hq)) (not_le.mpr h1)
    · exact absurd (hge.trans (promotion_weibull_bound_two h.1 κ hb hq hY)) (not_le.mpr h1)
    · exact h1
  constructor
  · intro m hm
    rw [val m hm]
    by_cases hge : l0 ≤ WLik rows m.2.2 (log (m.1 * m.2.1 ^ (-m.2.2))) (m.2.1 ^ (-m.2.2))
    · obtain ⟨i, hi, hb⟩ := inside _ _ _ hm.2.2 (rpow_nonneg hm.2.1.le _) hge
      exact (hc i hi _ hb hm.2.2 _ _ (rpow_nonneg hm.2.1.le _)).trans (hle i hi)
    · linarith [not_le.mp hge]
  · intro each
    rw [best_iff_WLik h.1]
    obtain ⟨b, κ, q, hb, hq, hm⟩ := promotion_weibull_highest h
    have hge : l0 ≤ WLik rows b κ q := by rw [← hl, val m0 hm0]; exact hm _ _ _ hm0.2.2 (rpow_nonneg hm0.2.1.le _)
    refine ⟨b, κ, q, hb, lt_of_le_of_ne hq fun e => ?_, fun b' κ' q' h1 h2 => hm b' κ' q' h1 h2.le⟩
    subst e
    obtain ⟨i, hi, hbi⟩ := inside b κ 0 hb le_rfl hge
    rcases each i hi with h1 | h1
    · linarith [hc i hi b hbi hb κ 0 le_rfl]
    · linarith [h1 b hbi hb, WLik_zero_top h.1 h.one b κ]

/-! ## Theorem 24 (c) -/

/-- `Σ n f`. -/
noncomputable def wsum (rows : List PRow) (f : PRow → ℝ) : ℝ := (rows.map fun r => r.n * f r).sum

lemma wsum_le (h : FromNew rows) {f g : PRow → ℝ} (hfg : ∀ r ∈ rows, f r ≤ g r) : wsum rows f ≤ wsum rows g :=
  List.sum_le_sum fun r hr => mul_le_mul_of_nonneg_left (hfg r hr) (row_pos h hr).2.le

lemma wsum_mul (f : PRow → ℝ) (c : ℝ) : wsum rows (fun r => c * f r) = c * wsum rows f := by
  unfold wsum; rw [← sum_map_mul]; congr 1; exact List.map_congr_left fun r _ => by ring

lemma wsum_sub (f g : PRow → ℝ) : wsum rows (fun r => f r - g r) = wsum rows f - wsum rows g := by
  unfold wsum
  induction rows with
  | nil => simp
  | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [ih]; ring

/-- The Cauchy-Schwarz inequality, with weights whose sum is `R`. -/
lemma wsum_cs (h : FromNew rows) {H f : PRow → ℝ} (hH : ∀ r ∈ rows, 0 ≤ H r) {R : ℝ} (hR : 0 < R) (hs : wsum rows H = R) : wsum rows (fun r => H r * f r) ≤ R * √(wsum rows (fun r => H r * f r ^ 2) / R) := by
  set a := wsum rows (fun r => H r * f r) with ha
  set c := wsum rows (fun r => H r * f r ^ 2) with hc
  -- the square of `f - a / R` has a mean of at least 0
  have sq : 0 ≤ wsum rows fun r => H r * (f r - a / R) ^ 2 := List.sum_nonneg fun y hy => by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy
    exact mul_nonneg (row_pos h hr).2.le (mul_nonneg (hH r hr) (sq_nonneg _))
  have e : wsum rows (fun r => H r * (f r - a / R) ^ 2) = c - a ^ 2 / R := by
    have e1 : (fun r => H r * (f r - a / R) ^ 2) = fun r => (H r * f r ^ 2 - 2 * (a / R) * (H r * f r)) - -(a / R) ^ 2 * H r := by funext r; ring
    rw [e1, wsum_sub, wsum_sub, wsum_mul, wsum_mul, hs, ← ha, ← hc]; field_simp; ring
  rw [e] at sq
  have h1 : (a / R) ^ 2 ≤ c / R := by rw [div_pow, div_le_div_iff₀ (by positivity) hR]; have := mul_le_mul_of_nonneg_right (sub_nonneg.mp sq) hR.le; rw [div_mul_cancel₀ _ hR.ne'] at this; nlinarith
  have h2 := Real.abs_le_sqrt h1
  have h3 := (le_abs_self _).trans h2
  rwa [div_le_iff₀ hR, mul_comm] at h3

/-- `s(b)` in the unit `e^Y` of age. -/
lemma sAt_unit (h : FromNew rows) (hf : ∃ r ∈ rows, r.failed = true) (b Y : ℝ) : sAt rows b = exp (b * Y) * (1 / 2 * (failWeight rows / wsum rows fun r => exp (b * (log r.x - Y))) * wsum rows (fun r => exp (b * (log r.x - Y)) ^ 2) - (rows.map fun r => if r.failed then r.n * exp (b * (log r.x - Y)) else 0).sum) := by
  have hne : rows ≠ [] := by rintro rfl; obtain ⟨r, hr, -⟩ := hf; simp at hr
  have pw : ∀ r ∈ rows, r.x ^ b = exp (b * Y) * exp (b * (log r.x - Y)) := fun r hr => by rw [rpow_def_of_pos (row_pos h hr).1, ← exp_add]; congr 1; ring
  have e0 := exp_pos (b * Y)
  have e1 : sumW rows b = exp (b * Y) * wsum rows fun r => exp (b * (log r.x - Y)) := by
    rw [← wsum_mul]; unfold sumW wsum; exact congrArg List.sum (List.map_congr_left fun r hr => by rw [pw r hr])
  have e2 : sumWW rows b = exp (b * Y) ^ 2 * wsum rows fun r => exp (b * (log r.x - Y)) ^ 2 := by
    rw [← wsum_mul]; unfold sumWW wsum; exact congrArg List.sum (List.map_congr_left fun r hr => by rw [pw r hr]; ring)
  have e3 : sumDW rows b = exp (b * Y) * (rows.map fun r => if r.failed then r.n * exp (b * (log r.x - Y)) else 0).sum := by
    rw [← sum_map_mul]; unfold sumDW; exact congrArg List.sum (List.map_congr_left fun r hr => by rw [pw r hr]; split_ifs <;> ring)
  have W := sumW_pos h hne b
  have W' : 0 < wsum rows fun r => exp (b * (log r.x - Y)) := by rw [e1] at W; exact (mul_pos_iff_of_pos_left e0).mp W
  unfold sAt cAt; rw [e1, e2, e3]; field_simp

/-- **Theorem 24 (c)** of counts.rst. With `|b - m| ≤ h`, `Y` the last log age, `τ = h (Y - y)`, at most `T`, `w = e^(m (y - Y))`, `H = R w / Σ n w` and `M = e^T (Σ n H (e^τ - 1)² / R)^(1/2) < 1`: if `Σ d w e^(-τ)` is above `Σ n H w e^(2 τ) / (2 (1 - M))`, `s(b) < 0`. -/
theorem promotion_weibull_edge_test (h : FromNew rows) (hf : ∃ r ∈ rows, r.failed = true) {b m d Y T : ℝ} (hb : |b - m| ≤ d) (hY : ∀ r ∈ rows, log r.x ≤ Y) (hT : ∀ r ∈ rows, d * (Y - log r.x) ≤ T) {M : ℝ}
    (hM : M = exp T * √((wsum rows fun r => failWeight rows * exp (m * (log r.x - Y)) / (wsum rows fun r => exp (m * (log r.x - Y))) * (exp (d * (Y - log r.x)) - 1) ^ 2) / failWeight rows)) (hM1 : M < 1)
    (hs : 1 / (2 * (1 - M)) * (wsum rows fun r => failWeight rows * exp (m * (log r.x - Y)) / (wsum rows fun r => exp (m * (log r.x - Y))) * exp (m * (log r.x - Y)) * exp (2 * (d * (Y - log r.x)))) <
      (rows.map fun r => if r.failed then r.n * (exp (m * (log r.x - Y)) * exp (-(d * (Y - log r.x)))) else 0).sum) : sAt rows b < 0 := by
  have hne : rows ≠ [] := by rintro rfl; obtain ⟨r, hr, -⟩ := hf; simp at hr
  have R0 := failWeight_pos h hf
  set R := failWeight rows with hR
  set w : PRow → ℝ := fun r => exp (m * (log r.x - Y)) with hw
  set w' : PRow → ℝ := fun r => exp (b * (log r.x - Y)) with hw'
  set τ : PRow → ℝ := fun r => d * (Y - log r.x) with hτ
  have d0 : 0 ≤ d := (abs_nonneg _).trans hb
  have wpos : ∀ f : PRow → ℝ, (∀ r ∈ rows, 0 < f r) → 0 < wsum rows f := fun f hf => List.sum_pos _ (fun y hy => by
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy; exact mul_pos (row_pos h hr).2 (hf r hr)) (by simpa using hne)
  have A := wpos w fun r _ => exp_pos _
  have A' := wpos w' fun r _ => exp_pos _
  set H : PRow → ℝ := fun r => R * w r / wsum rows w with hH
  have H0 : ∀ r, 0 < H r := fun r => div_pos (mul_pos R0 (exp_pos _)) A
  have Hs : wsum rows H = R := by
    have : H = fun r => R / wsum rows w * w r := by funext r; simp only [hH]; ring
    rw [this, wsum_mul]; field_simp
  have τ0 : ∀ r ∈ rows, 0 ≤ τ r := fun r hr => mul_nonneg d0 (sub_nonneg.mpr (hY r hr))
  -- each `w'` is within `e^τ` of `w`
  have both : ∀ r ∈ rows, w r * exp (-τ r) ≤ w' r ∧ w' r ≤ w r * exp (τ r) := fun r hr => by
    have g := sub_nonneg.mpr (hY r hr)
    obtain ⟨h1, h2⟩ := abs_le.mp hb
    simp only [hw, hw', hτ]
    rw [← exp_add, ← exp_add, exp_le_exp, exp_le_exp]
    constructor <;> nlinarith
  -- the sum of the `w'` is not much lower
  have low : (1 - M) * wsum rows w ≤ wsum rows w' := by
    have h1 : wsum rows (fun r => w r - w r * (exp (τ r) - 1)) ≤ wsum rows w' := wsum_le h fun r hr => by
      refine le_trans ?_ (both r hr).1
      have e : w r - w r * (exp (τ r) - 1) = w r * (2 - exp (τ r)) := by ring
      rw [e]
      refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
      have p := exp_pos (τ r)
      have q : exp (-τ r) * exp (τ r) = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
      nlinarith [sq_nonneg (exp (τ r) - 1), exp_pos (-τ r)]
    rw [wsum_sub] at h1
    have cs := wsum_cs h (H := H) (f := fun r => exp (τ r) - 1) (fun r _ => (H0 r).le) R0 Hs
    have T0 : 1 ≤ exp T := by
      obtain ⟨r, hr, -⟩ := hf
      exact one_le_exp ((τ0 r hr).trans (hT r hr))
    have cs2 : wsum rows (fun r => H r * (exp (τ r) - 1)) ≤ R * M := by
      refine cs.trans (mul_le_mul_of_nonneg_left ?_ R0.le)
      rw [hM]; exact le_mul_of_one_le_left (sqrt_nonneg _) T0
    have e : wsum rows (fun r => H r * (exp (τ r) - 1)) = R / wsum rows w * wsum rows fun r => w r * (exp (τ r) - 1) := by
      rw [← wsum_mul]; congr 1; funext r; simp only [hH]; ring
    rw [e, div_mul_eq_mul_div, div_le_iff₀ A] at cs2
    have : wsum rows (fun r => w r * (exp (τ r) - 1)) ≤ M * wsum rows w := by
      have h3 : R * wsum rows (fun r => w r * (exp (τ r) - 1)) ≤ R * (M * wsum rows w) := by linarith
      exact le_of_mul_le_mul_left h3 R0
    linarith
  have one : 0 < 1 - M := sub_pos.mpr hM1
  rw [sAt_unit h hf b Y]
  refine mul_neg_of_pos_of_neg (exp_pos _) (sub_neg.mpr ?_)
  -- the first part
  have first : 1 / 2 * (R / wsum rows w') * wsum rows (fun r => w' r ^ 2) ≤ 1 / (2 * (1 - M)) * wsum rows fun r => H r * w r * exp (2 * τ r) := by
    have c1 : R / wsum rows w' ≤ R / ((1 - M) * wsum rows w) := div_le_div_of_nonneg_left R0.le (mul_pos one A) low
    have s0 : 0 ≤ wsum rows fun r => w' r ^ 2 := (wpos (fun r => w' r ^ 2) fun r _ => by positivity).le
    have s1 : wsum rows (fun r => w' r ^ 2) ≤ wsum rows fun r => (w r * exp (τ r)) ^ 2 := wsum_le h fun r hr => pow_le_pow_left₀ (exp_pos _).le (both r hr).2 2
    have e : wsum rows (fun r => H r * w r * exp (2 * τ r)) = R / wsum rows w * wsum rows fun r => (w r * exp (τ r)) ^ 2 := by
      rw [← wsum_mul]; congr 1; funext r; simp only [hH]; rw [two_mul, exp_add]; ring
    rw [e]
    calc 1 / 2 * (R / wsum rows w') * wsum rows (fun r => w' r ^ 2) ≤ 1 / 2 * (R / ((1 - M) * wsum rows w)) * wsum rows fun r => (w r * exp (τ r)) ^ 2 := by gcongr
      _ = _ := by field_simp
  refine first.trans_lt (hs.trans_le ?_)
  refine List.sum_le_sum fun r hr => ?_
  split_ifs
  · exact mul_le_mul_of_nonneg_left (both r hr).1 (row_pos h hr).2.le
  · exact le_rfl

end Surpyval.PromotionCeiling

#print axioms Surpyval.PromotionCeiling.promotion_weibull_chord
#print axioms Surpyval.PromotionCeiling.promotion_weibull_cover
#print axioms Surpyval.PromotionCeiling.promotion_weibull_edge_test
