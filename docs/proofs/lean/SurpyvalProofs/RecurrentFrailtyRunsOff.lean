import SurpyvalProofs.RecurrentFrailtyLimit

/-!
# Recurrent events with a gamma frailty: from which variance on nothing reaches the limit

"In the fit" of Theorem 20 of `recurrent_frailty.rst`: what a refusal rests on beyond the last variance
that the ceilings cover. `T'` is any number that the least total `T` is not above.
-/

open Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyEnds Surpyval.RecurrentFrailtyLimit

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyRunsOff

/-! ## Three functions of one number -/

lemma exp_sub_pos {x : ℝ} (hx : 0 < x) : 0 < exp x - 1 := sub_pos.2 (one_lt_exp_iff.2 hx)

/-- `1 / x - 1 / (exp x - 1)` falls. -/
lemma first_falls : AntitoneOn (fun x : ℝ => 1 / x - 1 / (exp x - 1)) (Ioi 0) := by
  have hd : ∀ x ∈ Ioi (0 : ℝ), HasDerivAt (fun x : ℝ => 1 / x - 1 / (exp x - 1))
      (-(1 / x ^ 2) + exp x / (exp x - 1) ^ 2) x := fun x hx => by
    have hx : 0 < x := hx
    have h1 := (hasDerivAt_inv hx.ne').sub (((Real.hasDerivAt_exp x).sub_const 1).fun_inv (exp_sub_pos hx).ne')
    have e : -(1 / x ^ 2) + exp x / (exp x - 1) ^ 2 = -(x ^ 2)⁻¹ - -exp x / (exp x - 1) ^ 2 := by ring
    rw [e]
    simp only [one_div]
    exact h1
  refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
    (fun x hx => ?_) fun x hx => ?_
  · rw [interior_Ioi] at hx; exact (hd x hx).differentiableAt.differentiableWithinAt
  · rw [interior_Ioi] at hx
    have hx0 : 0 < x := hx
    rw [(hd x hx).deriv, neg_add_le_iff_le_add, add_zero, div_le_div_iff₀ (pow_pos (exp_sub_pos hx0) 2) (by positivity),
      one_mul]
    -- `x exp (x / 2) ≤ exp x - 1`
    have h1 := self_le_sinh_iff.2 (show 0 ≤ x / 2 by positivity)
    rw [sinh_eq] at h1
    have h2 : exp x = exp (x / 2) * exp (x / 2) := by rw [← exp_add]; ring_nf
    have h3 : exp (-(x / 2)) * exp (x / 2) = 1 := by rw [← exp_add]; simp
    have h4 := exp_pos (x / 2)
    have h5 : x * exp (x / 2) ≤ exp x - 1 := by
      have := mul_le_mul_of_nonneg_right h1 h4.le
      rw [h2]; nlinarith
    calc exp x * x ^ 2 = (x * exp (x / 2)) ^ 2 := by rw [h2]; ring
      _ ≤ _ := pow_le_pow_left₀ (by positivity) h5 2

/-- `x / (exp x - 1)` falls. -/
lemma second_falls : AntitoneOn (fun x : ℝ => x / (exp x - 1)) (Ioi 0) := by
  intro x hx y hy hxy
  have hx : 0 < x := hx
  have hy : 0 < y := hy
  rcases hxy.eq_or_lt with rfl | hxy
  · exact le_rfl
  have h := convexOn_exp.secant_mono (a := 0) (x := x) (y := y) trivial trivial trivial hx.ne' hy.ne' hxy.le
  rw [exp_zero, sub_zero, sub_zero, div_le_div_iff₀ hx hy] at h
  show y / (exp y - 1) ≤ x / (exp x - 1)
  rw [div_le_div_iff₀ (exp_sub_pos hy) (exp_sub_pos hx)]
  linarith

/-- `- (1 - y) log (1 - y) ≤ - y log y` for a chance of at most a half. -/
lemma less_for_more {y : ℝ} (hy : 0 ≤ y) (hy1 : y ≤ 1 / 2) : (1 - y).negMulLog ≤ y.negMulLog := by
  have hc : ConcaveOn ℝ (Icc 0 (1 / 2 : ℝ)) fun y => negMulLog y - negMulLog (1 - y) := by
    refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc _ _)
      (f' := fun y => (-log y - 1) + (-log (1 - y) - 1)) (f'' := fun y => -y⁻¹ + (1 - y)⁻¹) ?_ ?_ ?_ ?_
    · exact (continuous_negMulLog.sub (continuous_negMulLog.comp (by fun_prop))).continuousOn
    all_goals
      intro y hy
      rw [interior_Icc] at hy
      have h1 : 0 < 1 - y := by linarith [hy.2]
    · have a := hasDerivAt_negMulLog hy.1.ne'
      have b := (hasDerivAt_negMulLog h1.ne').comp y ((hasDerivAt_id' y).const_sub 1)
      have := a.sub b
      refine HasDerivAt.hasDerivWithinAt (this.congr_deriv ?_)
      ring
    · have a := (hasDerivAt_log hy.1.ne').neg.sub_const 1
      have b := ((((hasDerivAt_id' y).const_sub 1).log h1.ne').neg).sub_const 1
      refine HasDerivAt.hasDerivWithinAt ((a.add b).congr_deriv ?_)
      rw [neg_div, neg_neg, one_div]
    · have := inv_anti₀ hy.1 (show y ≤ 1 - y by linarith [hy.2])
      linarith
  have h := hc.2 (show (0 : ℝ) ∈ Icc 0 (1 / 2 : ℝ) by norm_num) (show (1 / 2 : ℝ) ∈ Icc 0 (1 / 2 : ℝ) by norm_num)
    (show 0 ≤ 1 - 2 * y by linarith) (show 0 ≤ 2 * y by linarith) (by ring)
  simp only [smul_eq_mul] at h
  norm_num at h
  rw [show 2 * y * (1 / 2) = y by ring] at h
  linarith

/-- `- x log (1 - exp (-x))` falls from `log 2` on. -/
lemma third_falls : AntitoneOn (fun x : ℝ => -(x * log (1 - exp (-x)))) (Ici (log 2)) := by
  have hl : 0 < log 2 := log_pos (by norm_num)
  have hp : ∀ x, 0 < x → 0 < 1 - exp (-x) := fun x hx => sub_pos.2 (exp_lt_one_iff.2 (by linarith))
  have hd : ∀ x ∈ Ici (log 2), HasDerivAt (fun x : ℝ => -(x * log (1 - exp (-x))))
      (-(log (1 - exp (-x)) + x * (exp (-x) / (1 - exp (-x))))) x := fun x hx => by
    have hx0 : 0 < x := hl.trans_le hx
    have h1 : HasDerivAt (fun x : ℝ => 1 - exp (-x)) (exp (-x)) x := by
      have := ((hasDerivAt_neg x).exp).const_sub 1
      simpa using this
    have := ((hasDerivAt_id' x).mul (h1.log (hp x hx0).ne')).neg
    rw [one_mul] at this
    exact this
  refine antitoneOn_of_deriv_nonpos (convex_Ici _) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
    (fun x hx => ?_) fun x hx => ?_
  · rw [interior_Ici] at hx; exact (hd x (mem_Ici_of_Ioi hx)).differentiableAt.differentiableWithinAt
  · rw [interior_Ici] at hx
    have hx' : log 2 < x := hx
    have hx0 : 0 < x := hl.trans hx'
    rw [(hd x (mem_Ici_of_Ioi hx)).deriv]
    have hy : exp (-x) ≤ 1 / 2 := by
      have : exp (-x) ≤ exp (-log 2) := exp_le_exp.2 (by linarith)
      rwa [exp_neg (log 2), exp_log (by norm_num), ← one_div] at this
    have h1 := less_for_more (exp_pos (-x)).le hy
    simp only [negMulLog, log_exp] at h1
    have h2 := hp x hx0
    have h3 : 0 ≤ log (1 - exp (-x)) + x * (exp (-x) / (1 - exp (-x))) := by
      have : log (1 - exp (-x)) + x * (exp (-x) / (1 - exp (-x))) =
          ((1 - exp (-x)) * log (1 - exp (-x)) + x * exp (-x)) / (1 - exp (-x)) := by field_simp
      rw [this]; exact div_nonneg (by linarith) h2.le
    linarith

/-- `θ H (m / θ)` rises. -/
lemma ent_rises {p r : ℝ} (hp : 0 < p) (hp1 : p < 1) (hr : 0 < r) (hr1 : r ≤ 1) : r * ent p ≤ ent (r * p) := by
  have h1 : r * -(p * log p) ≤ -(r * p * log (r * p)) := by
    rw [log_mul hr.ne' hp.ne']
    have := mul_nonneg (mul_nonneg hr.le hp.le) (neg_nonneg.2 (log_nonpos hr.le hr1))
    linarith
  have h2 := concaveOn_negMulLog.2 (show (1 - p) ∈ Ici (0 : ℝ) from sub_nonneg.2 hp1.le)
    (show (1 : ℝ) ∈ Ici (0 : ℝ) from zero_le_one (α := ℝ)) hr.le (sub_nonneg.2 hr1) (by ring)
  simp only [smul_eq_mul, negMulLog, log_one] at h2
  rw [show r * (1 - p) + (1 - r) * 1 = 1 - r * p by ring] at h2
  unfold ent
  linarith

/-! ## The bound as the variance grows -/

/-- The bound `(*)` at the slope `b`, without the terms that do not depend on it:
`-m log (θ δ / b) - b T / θ` with `δ = 1 - exp (-b l)`. -/
noncomputable def bound (m T l θ b : ℝ) : ℝ := -(m * log (θ * ((1 - exp (-(b * l))) / b))) - b * T / θ

variable {m T l Θ θ b : ℝ}

lemma short_pos (hb : 0 < b) (hl : 0 < l) : 0 < 1 - exp (-(b * l)) :=
  sub_pos.2 (exp_lt_one_iff.2 (by have := mul_pos hb hl; linarith))

lemma bound_eq (hθ : 0 < θ) (hb : 0 < b) (hl : 0 < l) :
    bound m T l θ b = -(m * log (θ / b)) - T / (θ / b) - m * log (1 - exp (-(b * l))) := by
  have h := short_pos hb hl
  unfold bound
  rw [show θ * ((1 - exp (-(b * l))) / b) = θ / b * (1 - exp (-(b * l))) by ring, log_mul (by positivity) h.ne']
  have : b * T / θ = T / (θ / b) := by field_simp
  rw [this]; ring

lemma bound_deriv (hθ : 0 < θ) (hb : 0 < b) (hl : 0 < l) : HasDerivAt (bound m T l θ)
    (m * l * (1 / (b * l) - 1 / (exp (b * l) - 1)) - T / θ) b := by
  have h := short_pos hb hl
  have hx := exp_sub_pos (mul_pos hb hl)
  have h1 : HasDerivAt (fun b : ℝ => 1 - exp (-(b * l))) (l * exp (-(b * l))) b := by
    have := ((((hasDerivAt_id' b).mul_const l).neg).exp).const_sub 1
    refine this.congr_deriv ?_
    show -(exp (-(b * l)) * -(1 * l)) = _
    ring
  have h2 := ((((hasDerivAt_log hb.ne').const_mul m).sub ((hasDerivAt_id' b).mul_const (T / θ))).sub
    ((h1.log h.ne').const_mul m)).sub_const (m * log θ)
  have e : m * l * (1 / (b * l) - 1 / (exp (b * l) - 1)) - T / θ =
      m * b⁻¹ - 1 * (T / θ) - m * (l * exp (-(b * l)) / (1 - exp (-(b * l)))) := by
    have e1 : exp (-(b * l)) / (1 - exp (-(b * l))) = 1 / (exp (b * l) - 1) := by
      rw [div_eq_div_iff h.ne' hx.ne', exp_neg]
      have := (exp_pos (b * l)).ne'
      field_simp
    rw [mul_div_assoc, e1]; field_simp; ring
  rw [e]
  refine h2.congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds hb] with y hy
  rw [bound_eq hθ hy hl, log_div hθ.ne' hy.ne']
  have : T / (θ / y) = y * (T / θ) := by field_simp
  rw [this]
  show _ = m * log y - y * (T / θ) - m * log (1 - exp (-(y * l))) - m * log θ
  ring

/-- Let the bound at `Θ` be highest at `b₁`, with `b₁ l ≥ log 2`. Then `θ` times what the bound has more
than `-m log (T / m) - m` is at `θ ≥ Θ` and any slope no more than it is at `Θ` and `b₁`. -/
lemma bound_falls (hm : 0 < m) (hT : 0 < T) (hl : 0 < l) (hΘ : 0 < Θ) (hθ : Θ ≤ θ) {b₁ : ℝ} (hb₁ : 0 < b₁)
    (hmax : ∀ b, 0 < b → bound m T l Θ b ≤ bound m T l Θ b₁) (h2 : log 2 ≤ b₁ * l) (hb : 0 < b) :
    θ * (bound m T l θ b + m * log (T / m) + m) ≤ Θ * (bound m T l Θ b₁ + m * log (T / m) + m) := by
  have hθ0 : 0 < θ := hΘ.trans_le hθ
  have hl2 : 0 < log 2 := log_pos (by norm_num)
  have hx₁ : 0 < b₁ * l := mul_pos hb₁ hl
  -- the slope of the bound at `Θ` and `b₁` is 0
  have hzero : m * l * (1 / (b₁ * l) - 1 / (exp (b₁ * l) - 1)) = T / Θ := by
    have h1 : IsLocalMax (bound m T l Θ) b₁ := by
      filter_upwards [lt_mem_nhds hb₁] with y hy using hmax y hy
    have := h1.hasDerivAt_eq_zero (bound_deriv hΘ hb₁ hl)
    linarith
  -- the claim where the slope is not too small
  have large : ∀ b, 0 < b → log 2 ≤ Θ * b / θ * l →
      θ * (bound m T l θ b + m * log (T / m) + m) ≤ Θ * (bound m T l Θ b₁ + m * log (T / m) + m) := by
    intro b hb hbl
    set b' := Θ * b / θ with hb'
    have hb'0 : 0 < b' := by positivity
    have hle : b' ≤ b := by rw [hb', div_le_iff₀ hθ0]; nlinarith
    have ht : Θ / b' = θ / b := by rw [hb']; field_simp
    refine le_trans ?_ (mul_le_mul_of_nonneg_left
      (show bound m T l Θ b' + m * log (T / m) + m ≤ _ by linarith [hmax b' hb'0]) hΘ.le)
    rw [bound_eq hθ0 hb hl, bound_eq hΘ hb'0 hl, ht]
    have h1 := peak_of_line hm hT (show 0 < θ / b by positivity)
    have h3 := third_falls (show b' * l ∈ Ici (log 2) from hbl)
      (show b * l ∈ Ici (log 2) from hbl.trans (mul_le_mul_of_nonneg_right hle hl.le))
      (mul_le_mul_of_nonneg_right hle hl.le)
    simp only at h3
    have h4 : -(θ * log (1 - exp (-(b * l)))) ≤ -(Θ * log (1 - exp (-(b' * l)))) := by
      have h5 := mul_le_mul_of_nonneg_left h3 (show 0 ≤ θ / (b * l) by positivity)
      have e1 : θ / (b * l) * -(b * l * log (1 - exp (-(b * l)))) = -(θ * log (1 - exp (-(b * l)))) := by
        field_simp
      have e2 : θ / (b * l) * -(b' * l * log (1 - exp (-(b' * l)))) = -(Θ * log (1 - exp (-(b' * l)))) := by
        rw [hb']; field_simp
      rwa [e1, e2] at h5
    have h5 : (θ - Θ) * (-(m * log (θ / b)) - T / (θ / b) + m * log (T / m) + m) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
    have h6 := mul_le_mul_of_nonneg_left h4 hm.le
    linarith
  set β := θ * log 2 / (Θ * l) with hβ
  have hβ0 : 0 < β := by positivity
  have hβl : Θ * β / θ * l = log 2 := by rw [hβ]; field_simp
  rcases le_total β b with hc | hc
  · refine large b hb (hβl.symm.le.trans ?_)
    gcongr
  · refine le_trans (mul_le_mul_of_nonneg_left ?_ hθ0.le) (large β hβ0 hβl.symm.le)
    have hmono : MonotoneOn (bound m T l θ) (Ioc 0 β) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ioc 0 β)
        (fun x hx => (bound_deriv hθ0 hx.1 hl).continuousAt.continuousWithinAt)
        (fun x hx => ?_) fun x hx => ?_
      · rw [interior_Ioc] at hx; exact (bound_deriv hθ0 hx.1 hl).differentiableAt.differentiableWithinAt
      · rw [interior_Ioc] at hx
        rw [(bound_deriv hθ0 hx.1 hl).deriv, sub_nonneg]
        have hxl : 0 < x * l := mul_pos hx.1 hl
        rcases le_total (x * l) (b₁ * l) with h3 | h3
        · have h4 := first_falls (show x * l ∈ Ioi 0 from hxl) (show b₁ * l ∈ Ioi 0 from hx₁) h3
          simp only at h4
          calc T / θ ≤ T / Θ := by gcongr
            _ = _ := hzero.symm
            _ ≤ _ := mul_le_mul_of_nonneg_left h4 (by positivity)
        · have h4 := second_falls (show b₁ * l ∈ Ioi 0 from hx₁) (show x * l ∈ Ioi 0 from hxl) h3
          simp only at h4
          have e : ∀ y : ℝ, 0 < y → 1 / y - 1 / (exp y - 1) = (1 - y / (exp y - 1)) / y := fun y hy => by
            have := (exp_sub_pos hy).ne'; field_simp
          have h5 : m * l * (1 - b₁ * l / (exp (b₁ * l) - 1)) = T / Θ * (b₁ * l) := by
            rw [← hzero, e _ hx₁]; field_simp
          have h6 : T / Θ * log 2 ≤ m * l * (1 - x * l / (exp (x * l) - 1)) := by
            calc _ ≤ T / Θ * (b₁ * l) := by gcongr
              _ = _ := h5.symm
              _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
          rw [e _ hxl, ← mul_div_assoc, le_div_iff₀ hxl]
          refine le_trans ?_ h6
          have h7 : x * l ≤ θ * log 2 / Θ := by
            have := mul_le_mul_of_nonneg_right hx.2.le hl.le
            refine this.trans (le_of_eq ?_)
            rw [hβ]; field_simp
          calc T / θ * (x * l) ≤ T / θ * (θ * log 2 / Θ) := by gcongr
            _ = _ := by field_simp
    have := hmono ⟨hb, hc⟩ ⟨hβ0, le_rfl⟩ hc
    linarith

/-! ## The rule of the fit -/

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  {d : Watch (ℝ × ℝ × (κ → ℝ)) ι γ F} {zc : γ → κ → ℝ} {V : γ → ℝ}

/-- **"In the fit" of Theorem 20** of recurrent_frailty.rst. Let `l` be a length that no window at the end
of its cluster is shorter than, `K` the log of the largest `I g`, and `T'` not below the least total `T`. Let
the bound at some `Θ ≥ 2 G` be highest at the slope `b₁`, with `b₁ l ≥ log 2`. If at `Θ` its value and
`G K / Θ` are less than `H (m / Θ)` above `-m log (T' / m) - m`, and `-m log (Θ l) - ∑ log I_e` is below the
limit with `T'`, then the likelihood is below `B` at every variance from `Θ` on. -/
theorem recurrent_ends_tail [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) {l K T' Θ b₁ : ℝ}
    (hl : Long d V l) (hK : ∀ g, log (ending d V g) ≤ K) (hT' : least d zc V ≤ T')
    (hΘ : 2 * (Fintype.card γ : ℝ) ≤ Θ) (hb₁ : 0 < b₁)
    (hmax : ∀ b, 0 < b → bound (Fintype.card F) T' l Θ b ≤ bound (Fintype.card F) T' l Θ b₁)
    (h2 : log 2 ≤ b₁ * l)
    (hover : bound (Fintype.card F) T' l Θ b₁ + Fintype.card F * log (T' / Fintype.card F) + Fintype.card F +
      Fintype.card γ * K / Θ < ent (Fintype.card F / Θ))
    (hflat : -(Fintype.card F * log (Θ * l)) - logEnds d V <
      -(Fintype.card F * log (T' / Fintype.card F)) - Fintype.card F - logEnds d V)
    {θ : ℝ} (hθ : Θ ≤ θ) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range) :
    d.logLik φ (gammaLaw θ) < limit d zc V := by
  have hT := recurrent_least_pos h hn
  have hm : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  have hmG := card_le h
  set G : ℝ := (Fintype.card γ : ℝ)
  set m : ℝ := (Fintype.card F : ℝ)
  set T := least d zc V with hTd
  have hΘ0 : 0 < Θ := by linarith
  have hθ0 : 0 < θ := hΘ0.trans_le hθ
  have hT'0 : 0 < T' := hT.trans_le hT'
  have hlim : -(m * log (T' / m)) - m - logEnds d V ≤ limit d zc V := by
    have := mul_le_mul_of_nonneg_left (log_le_log (show 0 < T / m by positivity)
      (show T / m ≤ T' / m by gcongr)) hm.le
    unfold limit; linarith
  rcases le_or_gt φ.2.1 0 with hb | hb
  · have hA : ∀ g, ending d V g * (l * exp (top zc V φ g)) ≤ d.area φ g := fun g => by
      have := area_flat h hφ le_rfl hb hl g
      simpa using this
    have h3 := simple_ceiling h hφ hl.1 hθ0 hA
    have h4 := mul_le_mul_of_nonneg_left (log_le_log (mul_pos hΘ0 hl.1)
      (mul_le_mul_of_nonneg_right hθ hl.1.le)) hm.le
    linarith
  · set b := φ.2.1 with hbd
    have h3 := recurrent_ends_ceiling h hφ hb (div_pos (short_pos hb hl.1) hb) (area_rising h hφ hb hl) hK
      (hΘ.trans hθ)
    -- the slope at which `T'` gives what `T` gives at `b`
    set b' := b * T / T' with hb'
    have hb'0 : 0 < b' := by positivity
    have hle : b' ≤ b := by rw [hb', div_le_iff₀ hT'0]; nlinarith
    have h4 : bound m T l θ b + m * log (T / m) ≤ bound m T' l θ b' + m * log (T' / m) := by
      rw [bound_eq hθ0 hb hl.1, bound_eq hθ0 hb'0 hl.1]
      have e1 : T' / (θ / b') = T / (θ / b) := by rw [hb']; field_simp
      have e2 : log (θ / b') = log (θ / b) + log (T' / T) := by
        rw [← log_mul (by positivity) (by positivity)]; congr 1; rw [hb']; field_simp
      have e3 : log (T' / m) = log (T / m) + log (T' / T) := by
        rw [← log_mul (by positivity) (by positivity)]; congr 1; field_simp
      have h5 := mul_le_mul_of_nonneg_left (log_le_log (short_pos hb'0 hl.1)
        (show 1 - exp (-(b' * l)) ≤ 1 - exp (-(b * l)) by
          have := exp_le_exp.2 (show -(b * l) ≤ -(b' * l) by
            have := mul_le_mul_of_nonneg_right hle hl.1.le; linarith)
          linarith)) hm.le
      rw [e1, e2, e3]; linarith
    have h5 := bound_falls (T := T') hm hT'0 hl.1 hΘ0 hθ hb₁ hmax h2 hb'0
    have h6 := ent_rises (p := m / Θ) (r := Θ / θ) (by positivity) ((div_lt_one hΘ0).2 (by linarith))
      (by positivity) ((div_le_one hθ0).2 hθ)
    rw [show Θ / θ * (m / Θ) = m / θ by field_simp] at h6
    have h7 : bound m T' l θ b' + m * log (T' / m) + m + G * K / θ < ent (m / θ) := by
      refine lt_of_lt_of_le ?_ h6
      have h8 := mul_lt_mul_of_pos_left hover hΘ0
      have e1 : Θ * (bound m T' l Θ b₁ + m * log (T' / m) + m + G * K / Θ) =
          Θ * (bound m T' l Θ b₁ + m * log (T' / m) + m) + G * K := by field_simp
      rw [e1] at h8
      have h9 : θ * (bound m T' l θ b' + m * log (T' / m) + m) + G * K < Θ * ent (m / Θ) := by linarith
      rw [← mul_lt_mul_iff_right₀ hθ0]
      have e2 : θ * (bound m T' l θ b' + m * log (T' / m) + m + G * K / θ) =
          θ * (bound m T' l θ b' + m * log (T' / m) + m) + G * K := by field_simp
      have e3 : θ * (Θ / θ * ent (m / Θ)) = Θ * ent (m / Θ) := by field_simp
      rw [e2, e3]; exact h9
    have h10 : -(m * log (θ * ((1 - exp (-(b * l))) / b))) - (b * T - G * K) / θ = bound m T l θ b + G * K / θ := by
      unfold bound; ring
    unfold limit
    linarith

/-- The same where every window at the end of its cluster is from age 0 on a power law: then only `G K / Θ`
is asked to be less than `H (m / Θ)`. -/
theorem recurrent_ends_tail_fresh [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) {K Θ : ℝ}
    (hlo : ∀ i, d.hi i = V (d.group i) → d.lo i = none) (hK : ∀ g, log (ending d V g) ≤ K)
    (hΘ : 2 * (Fintype.card γ : ℝ) ≤ Θ) (hover : Fintype.card γ * K / Θ < ent (Fintype.card F / Θ))
    {θ : ℝ} (hθ : Θ ≤ θ) {φ : ℝ × ℝ × (κ → ℝ)} (hφ : φ ∈ d.range) :
    d.logLik φ (gammaLaw θ) < limit d zc V := by
  obtain ⟨f₀⟩ := ‹Nonempty F›
  have : Nonempty F := ⟨f₀⟩
  have hT := recurrent_least_pos h hn
  have hm : 0 < (Fintype.card F : ℝ) := by exact_mod_cast Fintype.card_pos
  have hmG := card_le h
  set G : ℝ := (Fintype.card γ : ℝ)
  set m : ℝ := (Fintype.card F : ℝ)
  have hΘ0 : 0 < Θ := by linarith
  have hθ0 : 0 < θ := hΘ0.trans_le hθ
  have hb : 0 < φ.2.1 := by
    obtain ⟨i, h1, h2⟩ := h.last (d.group (d.at f₀))
    have := (piece_none d hφ (hlo i (by rw [h1, h2]))).1
    rwa [h.slope] at this
  have hA : ∀ g, ending d V g * (1 / φ.2.1 * exp (top zc V φ g)) ≤ d.area φ g := fun g =>
    ending_area hφ fun i hg hi => by
      subst hg
      rw [(piece_none d hφ (hlo i hi)).2, h.slope, lin_end h, hi, sub_self, mul_zero, add_zero]
      exact le_of_eq (by ring)
  have h1 := recurrent_ends_ceiling h hφ hb (one_div_pos.2 hb) hA hK (hΘ.trans hθ)
  have h2 := peak_of_line hm hT (show 0 < θ / φ.2.1 by positivity)
  have h4 : least d zc V / (θ / φ.2.1) = φ.2.1 * least d zc V / θ := by field_simp
  have h6 := ent_rises (p := m / Θ) (r := Θ / θ) (by positivity) ((div_lt_one hΘ0).2 (by linarith))
    (by positivity) ((div_le_one hθ0).2 hθ)
  rw [show Θ / θ * (m / Θ) = m / θ by field_simp] at h6
  have h7 : G * K / θ < ent (m / θ) := by
    refine lt_of_lt_of_le ?_ h6
    have := mul_lt_mul_of_pos_left hover (show 0 < Θ / θ by positivity)
    rwa [show Θ / θ * (G * K / Θ) = G * K / θ by field_simp] at this
  rw [h4] at h2
  rw [mul_one_div, sub_div] at h1
  unfold limit
  linarith

/-- The refusal: below `B` up to `Θ` (by the ceilings of Theorem 9) and from there on, there is no best. -/
theorem recurrent_ends_refused [Nonempty F] (h : Ends d zc V) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d)
    (hr : d.range.Nonempty) {Θ : ℝ}
    (h1 : ∀ θ, 0 ≤ θ → θ ≤ Θ → ∀ φ ∈ d.range, d.logLik φ (gammaLaw θ) < limit d zc V)
    (h2 : ∀ θ, Θ ≤ θ → ∀ φ ∈ d.range, d.logLik φ (gammaLaw θ) < limit d zc V) :
    ¬ ∃ φ θ, RecurrentFrailtyBest.Best d gammaLaw φ θ := by
  rw [recurrent_ends_gamma_iff h hn hf hr]
  rintro ⟨φ, hφ, θ, hθ, h3⟩
  rcases le_total θ Θ with h4 | h4
  · exact not_lt.2 h3 (h1 θ hθ h4 φ hφ)
  · exact not_lt.2 h3 (h2 θ h4 φ hφ)

end Surpyval.RecurrentFrailtyRunsOff

#print axioms Surpyval.RecurrentFrailtyRunsOff.recurrent_ends_tail
#print axioms Surpyval.RecurrentFrailtyRunsOff.recurrent_ends_tail_fresh
#print axioms Surpyval.RecurrentFrailtyRunsOff.recurrent_ends_refused
