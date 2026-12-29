import SurpyvalProofs.TruncatedRegressionsSlopes

/-!
# The slopes far out

Lemma 18 of `docs/proofs/truncated_regressions.rst` and the two criteria that follow it. A direction leaves `b` alone and moves the predictor of each group `g` of equal covariates by `w_g`.
Where the whole numbers cancel in a group, its part of the slope is `|w_g| e^(-|μ_g|) c_g`, with `c_g` between two bounds that depend on the range of `b` and the least `|μ_g|` only.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open WeibullRegressions

/-! ## The logistic law -/

section logistic
variable {μ b b0 b1 m : ℝ}

/-- `e^(-b v)` between its values at the ends of the range of `b`. -/
lemma exp_between (v : ℝ) (h0 : b0 ≤ b) (h1 : b ≤ b1) : min (exp (-(b0 * v))) (exp (-(b1 * v))) ≤ exp (-(b * v)) ∧ exp (-(b * v)) ≤ max (exp (-(b0 * v))) (exp (-(b1 * v))) := by
  rcases le_total 0 v with hv | hv
  · exact ⟨(min_le_right _ _).trans (exp_le_exp.2 (by nlinarith)), (exp_le_exp.2 (by nlinarith)).trans (le_max_left _ _)⟩
  · exact ⟨(min_le_left _ _).trans (exp_le_exp.2 (by nlinarith)), (exp_le_exp.2 (by nlinarith)).trans (le_max_right _ _)⟩

/-- **Lemma 18**, logistic, a term where the predictor goes up: `p(z) = 1 - e^(-μ) c` with `c = e^(-b v) / (1 + e^(-z))`, and `c` is between two numbers that depend on the range of `b` and
on the least `μ ≥ m` only. -/
theorem logistic_tail_up (v : ℝ) (h0 : b0 ≤ b) (h1 : b ≤ b1) (hμ : m ≤ μ) :
    let c := exp (-(b * v)) / (1 + exp (-(μ + b * v)))
    let most := max (exp (-(b0 * v))) (exp (-(b1 * v)))
    logisF (μ + b * v) = 1 - exp (-μ) * c ∧ min (exp (-(b0 * v))) (exp (-(b1 * v))) / (1 + exp (-m) * most) ≤ c ∧ c ≤ most := by
  intro c most
  obtain ⟨a, d⟩ := exp_between v h0 h1
  have e : exp (-(μ + b * v)) = exp (-μ) * exp (-(b * v)) := by rw [← exp_add]; ring_nf
  have p := exp_pos (-(μ + b * v))
  refine ⟨?_, ?_, ?_⟩
  · simp only [logisF, c]
    rw [← mul_div_assoc, ← e]; field_simp; ring
  · refine div_le_div₀ (exp_pos _).le a (by positivity) ?_
    rw [e]
    have : exp (-μ) * exp (-(b * v)) ≤ exp (-m) * most := mul_le_mul (exp_le_exp.2 (by linarith)) d (exp_pos _).le (exp_pos _).le
    linarith
  · exact (div_le_self (exp_pos _).le (by linarith)).trans d

lemma logisF_neg (z : ℝ) : logisF (-z) = 1 - logisF z := by
  rw [logisF_eq, logisF]
  have := exp_pos (-z)
  field_simp; ring

/-- ... and where it goes down: `p(z) = e^(μ) c` with `c = e^(b v) / (1 + e^z)`. -/
theorem logistic_tail_down (v : ℝ) (h0 : b0 ≤ b) (h1 : b ≤ b1) (hμ : μ ≤ -m) :
    let c := exp (b * v) / (1 + exp (μ + b * v))
    let most := max (exp (b0 * v)) (exp (b1 * v))
    logisF (μ + b * v) = exp μ * c ∧ min (exp (b0 * v)) (exp (b1 * v)) / (1 + exp (-m) * most) ≤ c ∧ c ≤ most := by
  have := logistic_tail_up (μ := -μ) (m := m) (-v) h0 h1 (by linarith)
  simp only [neg_neg, mul_neg] at this
  have z : -μ + -(b * v) = -(μ + b * v) := by ring
  rw [z, neg_neg, logisF_neg] at this
  exact ⟨by linarith [this.1], this.2⟩

end logistic

/-! ## The smallest value's law -/

/-- `F(H) = 1 - f(H)`, `f(H) = H / (e^H - 1)`. -/
noncomputable def oneLess (H : ℝ) : ℝ := 1 - H / (exp H - 1)

lemma oneLess_exp (t : ℝ) : oneLess (exp t) = 1 - eps t := rfl

/-- **Lemma 18**, smallest value: `H/2 - H²/12 ≤ F(H) ≤ H/2`. -/
theorem oneLess_between {H : ℝ} (hH : 0 < H) : H / 2 - H ^ 2 / 12 ≤ oneLess H ∧ oneLess H ≤ H / 2 := by
  have g : 0 < exp H - 1 := by linarith [add_one_lt_exp hH.ne']
  -- a function that is 0 at 0 and rises is at least 0
  have up : ∀ {k k' : ℝ → ℝ}, (∀ x, HasDerivAt k (k' x) x) → k 0 = 0 → (∀ x, 0 ≤ x → 0 ≤ k' x) → ∀ x, 0 ≤ x → 0 ≤ k x := by
    intro k k' d h0 hk x hx
    have m : MonotoneOn k (Ici 0) := monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt)
      fun x hx => by rw [interior_Ici] at hx; rw [(d x).deriv]; exact hk x (mem_Ioi.1 hx).le
    rw [← h0]; exact m (mem_Ici.2 le_rfl) hx hx
  constructor
  · -- `(1 - H/2 + H²/12) (e^H - 1) - H`, from its third slope `e^H H² / 12`
    have k3 : ∀ x : ℝ, 0 ≤ x → 0 ≤ exp x * (1 / 6 - x / 6 + x ^ 2 / 12) - 1 / 6 := up (k' := fun x => exp x * (x ^ 2 / 12)) (fun x => by
      have := ((hasDerivAt_exp x).mul ((((hasDerivAt_id x).div_const 6).const_sub (1 / 6)).add ((hasDerivAt_pow 2 x).div_const 12))).sub_const (1 / 6)
      refine this.congr_deriv ?_
      simp only [id, Pi.add_apply]; push_cast; ring) (by norm_num) fun x _ => by positivity
    have k2 : ∀ x : ℝ, 0 ≤ x → 0 ≤ exp x * (1 / 2 - x / 3 + x ^ 2 / 12) - 1 / 2 - x / 6 := up (k' := fun x => exp x * (1 / 6 - x / 6 + x ^ 2 / 12) - 1 / 6) (fun x => by
      have := (((hasDerivAt_exp x).mul ((((hasDerivAt_id x).div_const 3).const_sub (1 / 2)).add ((hasDerivAt_pow 2 x).div_const 12))).sub_const (1 / 2)).sub ((hasDerivAt_id x).div_const 6)
      refine this.congr_deriv ?_
      simp only [id, Pi.add_apply]; push_cast; ring) (by norm_num) k3
    have k1 : ∀ x : ℝ, 0 ≤ x → 0 ≤ (1 - x / 2 + x ^ 2 / 12) * (exp x - 1) - x := up (k' := fun x => exp x * (1 / 2 - x / 3 + x ^ 2 / 12) - 1 / 2 - x / 6) (fun x => by
      have := ((((((hasDerivAt_id x).div_const 2).const_sub 1).add ((hasDerivAt_pow 2 x).div_const 12))).mul ((hasDerivAt_exp x).sub_const 1)).sub (hasDerivAt_id x)
      refine this.congr_deriv ?_
      simp only [id, Pi.add_apply]; push_cast; ring) (by norm_num) k2
    have a : H / (exp H - 1) ≤ 1 - H / 2 + H ^ 2 / 12 := by rw [div_le_iff₀ g]; linarith [k1 H hH.le]
    unfold oneLess; linarith
  · have k1 : ∀ x : ℝ, 0 ≤ x → 0 ≤ x - (1 - x / 2) * (exp x - 1) := up (k' := fun x => (1 - exp x * (1 - x)) / 2) (fun x => by
      have := (hasDerivAt_id x).sub ((((hasDerivAt_id x).div_const 2).const_sub 1).mul ((hasDerivAt_exp x).sub_const 1))
      refine this.congr_deriv ?_
      simp only [id]; ring) (by norm_num) fun x _ => by
        have : exp x * (1 - x) ≤ 1 := by
          calc exp x * (1 - x) ≤ exp x * exp (-x) := mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (-x)]) (exp_pos _).le
            _ = 1 := by rw [← exp_add]; simp
        linarith
    have a : 1 - H / 2 ≤ H / (exp H - 1) := by rw [le_div_iff₀ g]; linarith [k1 H hH.le]
    unfold oneLess; linarith

/-- **Lemma 18**, smallest value: each hazard is `e^μ` times an integral that depends on `b`, so a part `F(H)` of the slope is `e^μ` times a number between `I/2 - e^μ I²/12` and `I/2`; with
`μ ≤ -m` the first is at least `I (1/2 - e^(-m) I / 12)`. -/
theorem smallest_tail {μ m I I0 I1 : ℝ} (hI0 : 0 < I0) (h0 : I0 ≤ I) (h1 : I ≤ I1) (hμ : μ ≤ -m) :
    ∃ c, oneLess (exp μ * I) = exp μ * c ∧ max (1 / 2 - exp (-m) * I1 / 12) 0 * I0 ≤ c ∧ c ≤ I1 / 2 := by
  have hI := hI0.trans_le h0
  have p := exp_pos μ
  have hH : 0 < exp μ * I := mul_pos p hI
  obtain ⟨a, d⟩ := oneLess_between hH
  have nn : 0 ≤ oneLess (exp μ * I) := by
    have : exp μ * I / (exp (exp μ * I) - 1) ≤ 1 := by
      rw [div_le_one (by linarith [add_one_lt_exp hH.ne'])]; linarith [add_one_lt_exp hH.ne']
    unfold oneLess; linarith
  refine ⟨oneLess (exp μ * I) / exp μ, by field_simp, ?_, ?_⟩
  · rw [le_div_iff₀ p]
    rcases le_total (1 / 2 - exp (-m) * I1 / 12) 0 with h | h
    · rw [max_eq_right h, zero_mul, zero_mul]; exact nn
    · rw [max_eq_left h]
      refine le_trans ?_ a
      have k : exp μ * I ≤ exp (-m) * I1 := mul_le_mul (exp_le_exp.2 hμ) h1 hI.le (exp_pos _).le
      have s1 : (1 / 2 - exp (-m) * I1 / 12) * I0 ≤ (1 / 2 - exp μ * I / 12) * I := mul_le_mul (by linarith) h0 hI0.le (by linarith)
      have := mul_le_mul_of_nonneg_right s1 p.le
      nlinarith
  · rw [div_le_iff₀ p]
    have := mul_le_mul_of_nonneg_left h1 p.le
    linarith

/-- The slope in `μ` of a row of the smallest value's law, in these parts: `F(H_lr) - F(H_se) - H_ls`, for a row that is not a failure in a window without an upper end. -/
theorem smallest_slope_tail {row : LineRow} (hf : (∃ s, row.seen = .at s) → row.r ≠ ⊤) (hr : row.Legal) (hfin : ∀ s e, row.seen = .within s e → e ≠ ⊤ → row.r ≠ ⊤) (μ b : ℝ) :
    ((match row.seen with
        | .at s => 1 - hazIn μ b row.l s
        | .within s e => -onWay (fun s => hazIn μ b row.l s) row.l s + atEnd (fun e => eps (μ + JE s e b)) e) - atEnd (fun r => eps (μ + JE row.l r b)) row.r) =
      atEnd (fun r => oneLess (hazIn μ b row.l r)) row.r -
        (match row.seen with
          | .at _ => 0
          | .within s e => atEnd (fun e => oneLess (hazIn μ b s e)) e) -
        (match row.seen with
          | .at s => hazIn μ b row.l s
          | .within s _ => onWay (fun s => hazIn μ b row.l s) row.l s) := by
  obtain ⟨seen, l, r, n⟩ := row
  have k : ∀ (A : EReal) (B : ℝ), oneLess (hazIn μ b A B) = 1 - eps (μ + JE A B b) := fun A B => rfl
  cases seen with
  | «at» s =>
    have hr' : r ≠ ⊤ := hf ⟨s, rfl⟩
    have : (s : EReal) ≤ r := hr.2.2
    induction r with
    | bot => exact absurd this (not_le.2 (EReal.bot_lt_coe s))
    | top => exact absurd rfl hr'
    | coe r => simp only [atEnd_coe, k]; ring
  | within s e =>
    obtain ⟨-, hls, hse, her⟩ := hr
    simp only at hls hse her
    induction e with
    | bot => exact absurd hse (not_lt.2 bot_le)
    | top =>
      obtain rfl : r = ⊤ := top_le_iff.1 her
      simp
    | coe e =>
      have hr' := hfin s e rfl (EReal.coe_ne_top e)
      induction r with
      | bot => exact absurd her (not_le.2 (EReal.bot_lt_coe e))
      | top => exact absurd rfl hr'
      | coe r => simp only [atEnd_coe, k]; ring

/-! ## The slope by groups, and when it is above 0 all over a cell -/

section groups
variable {G : Type*} [Fintype G]

/-- **Lemma 18**: with `w g` the move of the predictor of group `g`, the slope in its predictor `s g = ±e^(-|μ|) c` (up for a predictor that goes up, down for one that goes down), and the
sign of `μ g` that of `w g` where it is not 0, the slope along the direction is `∑ |w_g| e^(-|μ_g|) c_g`. -/
theorem slope_by_groups {w μ s c : G → ℝ} (up : ∀ g, 0 < w g → 0 ≤ μ g ∧ s g = exp (-μ g) * c g) (down : ∀ g, w g < 0 → μ g ≤ 0 ∧ s g = -(exp (μ g) * c g)) :
    ∑ g, w g * s g = ∑ g, |w g| * exp (-|μ g|) * c g := by
  refine Finset.sum_congr rfl fun g _ => ?_
  rcases lt_trichotomy (w g) 0 with h | h | h
  · obtain ⟨a, e⟩ := down g h
    rw [e, abs_of_neg h, abs_of_nonpos a, neg_neg]; ring
  · rw [h]; simp
  · obtain ⟨a, e⟩ := up g h
    rw [e, abs_of_pos h, abs_of_nonneg a]; ring

/-- **The first criterion**: the slope is above 0 at every point of a cell if for one group `j` the sum of `|w_g| c_g e^(|μ_j| - |μ_g|)` is, with the least `c_g` and with the end of the range
`[lo g, hi g]` of `|μ_j| - |μ_g|` that makes each term least. -/
theorem above_by_one_group {w μ c cl lo hi : G → ℝ} (j : G) (hc : ∀ g, cl g ≤ c g) (hr : ∀ g, lo g ≤ |μ j| - |μ g| ∧ |μ j| - |μ g| ≤ hi g)
    (h : 0 < ∑ g, |w g| * (cl g * exp (if 0 ≤ cl g then lo g else hi g))) : 0 < ∑ g, |w g| * exp (-|μ g|) * c g := by
  have e : ∑ g, |w g| * exp (-|μ g|) * c g = exp (-|μ j|) * ∑ g, |w g| * (c g * exp (|μ j| - |μ g|)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun g _ => ?_
    have : exp (-|μ g|) = exp (-|μ j|) * exp (|μ j| - |μ g|) := by rw [← exp_add]; ring_nf
    rw [this]; ring
  rw [e]
  refine mul_pos (exp_pos _) (h.trans_le (Finset.sum_le_sum fun g _ => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)))
  have a : cl g * exp (|μ j| - |μ g|) ≤ c g * exp (|μ j| - |μ g|) := mul_le_mul_of_nonneg_right (hc g) (exp_pos _).le
  refine le_trans ?_ a
  split_ifs with hs
  · exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (hr g).1) hs
  · exact mul_le_mul_of_nonpos_left (exp_le_exp.2 (hr g).2) (not_le.1 hs).le

/-- **The second criterion**: each group that moves has the sign of `μ g` of its move, and for the groups that move to each side the sum of `|w_g| c_g e^(∓ x_g'a)` is above 0 for every `a`
(for no group on a side, there is nothing to ask), some group moving. -/
theorem above_by_sides {p : ℕ} {x : G → Fin p → ℝ} {w c cl : G → ℝ} {k : Fin p → ℝ} (hc : ∀ g, cl g ≤ c g) (up : ∀ g, 0 < w g → 0 ≤ x g ⬝ᵥ k) (down : ∀ g, w g < 0 → x g ⬝ᵥ k ≤ 0)
    (some : ∃ g, w g ≠ 0) (hu : (∃ g, 0 < w g) → ∀ a : Fin p → ℝ, 0 < ∑ g with 0 < w g, |w g| * cl g * exp (-(x g ⬝ᵥ a)))
    (hd : (∃ g, w g < 0) → ∀ a : Fin p → ℝ, 0 < ∑ g with w g < 0, |w g| * cl g * exp (x g ⬝ᵥ a)) : 0 < ∑ g, |w g| * exp (-|x g ⬝ᵥ k|) * c g := by
  classical
  have low : ∑ g, |w g| * exp (-|x g ⬝ᵥ k|) * cl g ≤ ∑ g, |w g| * exp (-|x g ⬝ᵥ k|) * c g :=
    Finset.sum_le_sum fun g _ => mul_le_mul_of_nonneg_left (hc g) (by positivity)
  refine lt_of_lt_of_le ?_ low
  have split : ∑ g, |w g| * exp (-|x g ⬝ᵥ k|) * cl g = ∑ g with 0 < w g, |w g| * cl g * exp (-(x g ⬝ᵥ k)) + ∑ g with w g < 0, |w g| * cl g * exp (x g ⬝ᵥ k) := by
    rw [Finset.sum_filter, Finset.sum_filter, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun g _ => ?_
    rcases lt_trichotomy (w g) 0 with h | h | h
    · rw [ite_eq_right (not_lt.2 h.le), ite_eq_left h, abs_of_nonpos (down g h), neg_neg]; ring
    · rw [h]; simp
    · rw [ite_eq_left h, ite_eq_right (not_lt.2 h.le), abs_of_nonneg (up g h)]; ring
  rw [split]
  by_cases h1 : ∃ g, 0 < w g
  · by_cases h2 : ∃ g, w g < 0
    · exact add_pos (hu h1 k) (hd h2 k)
    · push Not at h2
      have e : ∑ g with w g < 0, |w g| * cl g * exp (x g ⬝ᵥ k) = 0 := by
        rw [Finset.filter_eq_empty_iff.2 fun g _ => not_lt.2 (h2 g)]; simp
      rw [e, add_zero]; exact hu h1 k
  · have h2 : ∃ g, w g < 0 := by
      obtain ⟨g, hg⟩ := some
      push Not at h1
      exact ⟨g, lt_of_le_of_ne (h1 g) hg⟩
    push Not at h1
    have e : ∑ g with 0 < w g, |w g| * cl g * exp (-(x g ⬝ᵥ k)) = 0 := by
      rw [Finset.filter_eq_empty_iff.2 fun g _ => not_lt.2 (h1 g)]; simp
    rw [e, zero_add]; exact hd h2 k

/-- **With one covariate, on a stretch** `[a0, a1]` of the one number `a`: a term with a factor above 0 is above its tangent at any `t`, the others are above their chord; what they add up to is a
line, so its two ends decide. (`r g` is `∓ x_g`, and what the constant of the predictor does is a factor of each side.) -/
theorem stretch_above {f r t : G → ℝ} {a0 a1 : ℝ} (h01 : a0 < a1)
    (h : ∀ a, a = a0 ∨ a = a1 → 0 < ∑ g, if 0 ≤ f g then f g * (exp (r g * t g) * (1 + r g * (a - t g))) else f g * exp (r g * a)) :
    ∀ a, a0 ≤ a → a ≤ a1 → 0 < ∑ g, f g * exp (r g * a) := by
  intro a h0 h1
  set u := (a1 - a) / (a1 - a0) with hu
  set v := (a - a0) / (a1 - a0) with hv
  have d := sub_pos.2 h01
  have u0 : 0 ≤ u := div_nonneg (by linarith) d.le
  have v0 : 0 ≤ v := div_nonneg (by linarith) d.le
  have uv : u + v = 1 := by rw [hu, hv, ← add_div]; rw [div_eq_one_iff_eq d.ne']; ring
  have ea : u * a0 + v * a1 = a := by rw [hu, hv]; field_simp; ring
  have p0 := h a0 (Or.inl rfl)
  have p1 := h a1 (Or.inr rfl)
  have mix : 0 < u * (∑ g, if 0 ≤ f g then f g * (exp (r g * t g) * (1 + r g * (a0 - t g))) else f g * exp (r g * a0)) +
      v * ∑ g, if 0 ≤ f g then f g * (exp (r g * t g) * (1 + r g * (a1 - t g))) else f g * exp (r g * a1) := by
    rcases u0.eq_or_lt with e | e
    · rw [← e] at uv ⊢; rw [zero_add] at uv; rw [uv]; linarith
    · exact add_pos_of_pos_of_nonneg (mul_pos e p0) (mul_nonneg v0 p1.le)
  refine mix.trans_le ?_
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun g _ => ?_
  split_ifs with hs
  · -- the tangent
    have e : u * (f g * (exp (r g * t g) * (1 + r g * (a0 - t g)))) + v * (f g * (exp (r g * t g) * (1 + r g * (a1 - t g)))) = f g * (exp (r g * t g) * (1 + r g * (a - t g))) := by
      rw [← ea]; linear_combination (f g * exp (r g * t g) * (1 - r g * t g)) * uv
    rw [e]
    refine mul_le_mul_of_nonneg_left ?_ hs
    have k := add_one_le_exp (r g * (a - t g))
    calc exp (r g * t g) * (1 + r g * (a - t g)) ≤ exp (r g * t g) * exp (r g * (a - t g)) := mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
      _ = exp (r g * a) := by rw [← exp_add]; ring_nf
  · -- the chord
    have k := convexOn_exp.2 (mem_univ (r g * a0)) (mem_univ (r g * a1)) u0 v0 uv
    simp only [smul_eq_mul] at k
    have e : u * (r g * a0) + v * (r g * a1) = r g * a := by rw [← ea]; ring
    rw [e] at k
    have := mul_le_mul_of_nonpos_left k (not_le.1 hs).le
    linarith

/-- **With one covariate, beyond** `A`: over the exponential of the group `j` at the end of the range, whose number `r j` is the largest, the others only shrink as `a` grows. So one number
decides for every `a ≥ A`. (`a ≤ -A` is the same with `-r`.) -/
theorem beyond_above {f r : G → ℝ} (j : G) (hj : ∀ g, r g ≤ r j) {A : ℝ} (h : 0 < ∑ g, if r g = r j then f g else min (f g) 0 * exp ((r g - r j) * A)) :
    ∀ a, A ≤ a → 0 < ∑ g, f g * exp (r g * a) := by
  intro a ha
  have e : ∑ g, f g * exp (r g * a) = exp (r j * a) * ∑ g, f g * exp ((r g - r j) * a) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun g _ => ?_
    have : exp (r g * a) = exp (r j * a) * exp ((r g - r j) * a) := by rw [← exp_add]; ring_nf
    rw [this]; ring
  rw [e]
  refine mul_pos (exp_pos _) (h.trans_le (Finset.sum_le_sum fun g _ => ?_))
  split_ifs with hs
  · rw [hs, sub_self, zero_mul, exp_zero, mul_one]
  · have m : exp ((r g - r j) * a) ≤ exp ((r g - r j) * A) := exp_le_exp.2 (mul_le_mul_of_nonpos_left ha (sub_nonpos.2 (hj g)))
    calc min (f g) 0 * exp ((r g - r j) * A) ≤ min (f g) 0 * exp ((r g - r j) * a) := mul_le_mul_of_nonpos_left m (min_le_right _ _)
      _ ≤ f g * exp ((r g - r j) * a) := mul_le_mul_of_nonneg_right (min_le_left _ _) (exp_pos _).le

end groups

#print axioms logistic_tail_up
#print axioms logistic_tail_down
#print axioms oneLess_between
#print axioms smallest_tail
#print axioms smallest_slope_tail
#print axioms slope_by_groups
#print axioms above_by_one_group
#print axioms above_by_sides
#print axioms stretch_above
#print axioms beyond_above

end Surpyval.TruncatedRegressions
