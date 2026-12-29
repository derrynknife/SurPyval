import SurpyvalProofs.TruncatedRegressionsHeld
import SurpyvalProofs.TruncatedRegressionsNearLaws

/-!
# The slopes of a row on a cell, as numbers

Lemma 17 of `docs/proofs/truncated_regressions.rst`. For each law: the slopes of what a row adds, in its predictor and in the shape, as sums of parts (`logistic_slopes`, `smallest_slopes`,
`normal_slopes`, `ran_on_slopes`), and between which numbers each part is where the predictor is between `μ0` and `μ1` and the shape between `b0` and `b1` (`..._parts`). The bounds of a slope are
the sums of these. Every finite age is at least 0.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave WeibullRegressions

/-! ## The logistic law -/

lemma hasDeriv_zeta (z : ℝ) : HasDerivAt zeta (logisF z) z := by
  have := ((hasDerivAt_exp z).const_add 1).log (show (1 : ℝ) + exp z ≠ 0 by positivity)
  rw [logisF_eq]; exact this

/-- The slope in `μ` of the log of the chance between `A` and `B`: a whole number less `p(z)` at each finite end. -/
noncomputable def chanceByMu (μ b : ℝ) : EReal → EReal → ℝ
  | (A : ℝ), (B : ℝ) => 1 - logisF (μ + b * A) - logisF (μ + b * B)
  | ⊥, (B : ℝ) => 1 - logisF (μ + b * B)
  | (A : ℝ), ⊤ => -logisF (μ + b * A)
  | _, _ => 0

/-- Its slope in `b`: the same with each part times its age, and with two finite ends `1/b` and the mean `J'`. -/
noncomputable def chanceByShape (μ b : ℝ) : EReal → EReal → ℝ
  | (A : ℝ), (B : ℝ) => 1 / b + meanIn A B b - A * logisF (μ + b * A) - B * logisF (μ + b * B)
  | ⊥, (B : ℝ) => B - B * logisF (μ + b * B)
  | (A : ℝ), ⊤ => -(A * logisF (μ + b * A))
  | _, _ => 0

lemma eps_anti : Antitone eps := fun x y hxy => by
  have := (eps_slow y (x - y)).1 (by linarith)
  rwa [add_sub_cancel] at this

section moves
variable {μ b : ℝ}

lemma z_by_mu (b v μ : ℝ) : HasDerivAt (fun μ => μ + b * v) 1 μ := (hasDerivAt_id μ).add_const _
lemma z_by_shape (μ v b : ℝ) : HasDerivAt (fun b => μ + b * v) v b := by simpa using ((hasDerivAt_id b).mul_const v).const_add μ

lemma zeta_by_mu (b v μ : ℝ) : HasDerivAt (fun μ => zeta (μ + b * v)) (logisF (μ + b * v)) μ :=
  ((hasDeriv_zeta (μ + b * v)).comp (h := fun μ => μ + b * v) μ (z_by_mu b v μ)).congr_deriv (mul_one _)
lemma zeta_by_shape (μ v b : ℝ) : HasDerivAt (fun b => zeta (μ + b * v)) (v * logisF (μ + b * v)) b :=
  ((hasDeriv_zeta (μ + b * v)).comp (h := fun b => μ + b * v) b (z_by_shape μ v b)).congr_deriv (mul_comm _ _)

lemma chance_slopes (hb : 0 < b) {A B : EReal} (hAB : A < B) :
    HasDerivAt (fun μ => log (chanceIn logisF μ b A B)) (chanceByMu μ b A B) μ ∧ HasDerivAt (fun b => log (chanceIn logisF μ b A B)) (chanceByShape μ b A B) b := by
  have near : ∀ᶠ b' in 𝓝 b, 0 < b' := lt_mem_nhds hb
  induction A with
  | top => exact absurd hAB (not_lt.2 le_top)
  | bot => induction B with
    | bot => exact absurd hAB (lt_irrefl _)
    | top =>
      have e : ∀ μ b, log (chanceIn logisF μ b ⊥ ⊤) = 0 := fun μ b => by simp [chanceIn]
      simp only [e]; exact ⟨hasDerivAt_const _ _, hasDerivAt_const _ _⟩
    | coe B =>
      simp only [log_from_start]
      exact ⟨(z_by_mu b B μ).sub (zeta_by_mu b B μ), (z_by_shape μ B b).sub (zeta_by_shape μ B b)⟩
  | coe A => induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top => simp only [log_to_end]; exact ⟨(zeta_by_mu b A μ).neg, (zeta_by_shape μ A b).neg⟩
    | coe B =>
      have h := EReal.coe_lt_coe_iff.1 hAB
      constructor
      · have e : (fun μ => log (chanceIn logisF μ b A B)) = fun μ => μ + log b + J A B b - zeta (μ + b * A) - zeta (μ + b * B) := funext fun μ => log_between hb h
        rw [e]
        exact ((((hasDerivAt_id μ).add_const _).add_const _).sub (zeta_by_mu b A μ)).sub (zeta_by_mu b B μ)
      · have d := (((((hasDerivAt_log hb.ne').const_add μ).add (J_slopes h b).1).sub (zeta_by_shape μ A b)).sub (zeta_by_shape μ B b))
        refine (d.congr_of_eventuallyEq ?_).congr_deriv (by rw [← one_div]; rfl)
        filter_upwards [near] with b' hb'
        exact log_between hb' h

/-- **Lemma 17**, logistic: the slopes of a row. -/
theorem logistic_slopes {row : LineRow} (hr : row.Legal) (hb : 0 < b) :
    HasDerivAt (fun μ => rowTerm logisF logisDens row μ b)
        ((match row.seen with
          | .at s => 1 - 2 * logisF (μ + b * s)
          | .within A B => chanceByMu μ b A B) - chanceByMu μ b row.l row.r) μ ∧
      HasDerivAt (fun b => rowTerm logisF logisDens row μ b)
        ((match row.seen with
          | .at s => 1 / b + s - 2 * (s * logisF (μ + b * s))
          | .within A B => chanceByShape μ b A B) - chanceByShape μ b row.l row.r) b := by
  have w := chance_slopes (μ := μ) hb (legal_window hr)
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | within A B => exact ⟨(chance_slopes hb hr.2.2.1).1.sub w.1, (chance_slopes hb hr.2.2.1).2.sub w.2⟩
  | «at» s =>
    refine ⟨HasDerivAt.sub ?_ w.1, HasDerivAt.sub ?_ w.2⟩
    · have e : (fun μ => log (b * logisDens (μ + b * s))) = fun μ => log b + (μ + b * s) - 2 * zeta (μ + b * s) := funext fun μ => log_density hb
      show HasDerivAt (fun μ => log (b * logisDens (μ + b * s))) _ μ
      rw [e]
      exact ((z_by_mu b s μ).const_add _).sub ((zeta_by_mu b s μ).const_mul 2)
    · have d := ((hasDerivAt_log hb.ne').add (z_by_shape μ s b)).sub ((zeta_by_shape μ s b).const_mul 2)
      refine (d.congr_of_eventuallyEq ?_).congr_deriv (by rw [one_div])
      filter_upwards [lt_mem_nhds hb] with b' hb'
      exact log_density hb'

variable {μ0 μ1 b0 b1 : ℝ} (hb : 0 < b) (hμ : μ0 ≤ μ) (hμ' : μ ≤ μ1) (hb0 : b0 ≤ b) (hb1 : b ≤ b1)
include hb hμ hμ' hb0 hb1

/-- **Lemma 17**, logistic: between which numbers each part is. The least `b0` of the cell may be 0; then `1/b` has no upper number. (And where the cell goes on for ever in `b`, `p` is still at
most 1 and the means at most `B`: `J_slopes`.) -/
theorem logistic_parts :
    (∀ v : ℝ, 0 ≤ v → logisF (μ0 + b0 * v) ≤ logisF (μ + b * v) ∧ logisF (μ + b * v) ≤ logisF (μ1 + b1 * v)) ∧ (1 / b1 ≤ 1 / b ∧ (0 < b0 → 1 / b ≤ 1 / b0)) ∧
      ∀ A B : ℝ, A < B → meanIn A B b0 ≤ meanIn A B b ∧ meanIn A B b ≤ meanIn A B b1 := by
  have m := logis_tame.strictMono.monotone
  refine ⟨fun v hv => ⟨m (add_le_add hμ (mul_le_mul_of_nonneg_right hb0 hv)), m (add_le_add hμ' (mul_le_mul_of_nonneg_right hb1 hv))⟩,
    ⟨one_div_le_one_div_of_le hb hb1, fun h => one_div_le_one_div_of_le h hb0⟩, fun A B hAB => ?_⟩
  have mm : StrictMono (meanIn A B) := strictMono_of_deriv_pos fun b => by rw [(J_slopes hAB b).2.1.deriv]; exact (J_slopes hAB b).2.2.1
  exact ⟨mm.monotone hb0, mm.monotone hb1⟩

/-! ## The smallest value's law -/

/-- **Lemma 17**, smallest value: between which numbers each part is. The hazard from a finite age `A ≥ 0` rises with `μ` and `b`; from the start it is `e^(μ + b B) / b`, whose part in `b` falls to
`b = 1/B` and rises after it (`start_least`); `f(H)` falls with the hazard; the means rise with `b`. The least `b0` of the cell may be 0, but for the mean from the start, `B - 1/b`, which has no
lower number then. -/
theorem smallest_parts :
    (∀ A B : ℝ, 0 ≤ A → A < B → hazIn μ0 b0 A B ≤ hazIn μ b A B ∧ hazIn μ b A B ≤ hazIn μ1 b1 A B) ∧
      (∀ B : ℝ, hazIn μ b ⊥ B = exp μ * (exp (b * B) / b) ∧ exp μ0 ≤ exp μ ∧ exp μ ≤ exp μ1) ∧
      (∀ t t' : ℝ, t ≤ t' → eps t' ≤ eps t ∧ 0 < eps t' ∧ eps t < 1) ∧
      (∀ A B : ℝ, A < B → meanIn A B b0 ≤ meanIn A B b ∧ meanIn A B b ≤ meanIn A B b1) ∧ ∀ B : ℝ, (0 < b0 → meanE ⊥ B b0 ≤ meanE ⊥ B b) ∧ meanE ⊥ B b ≤ meanE ⊥ B b1 := by
  refine ⟨fun A B hA hAB => ?_, fun B => ⟨?_, exp_le_exp.2 hμ, exp_le_exp.2 hμ'⟩, fun t t' h => ⟨eps_anti h, eps_pos _, eps_lt_one _⟩, fun A B hAB => ?_, fun B => ⟨fun h => ?_, ?_⟩⟩
  · have mJ : Monotone (J A B) := monotone_of_deriv_nonneg (fun b => (J_slopes hAB b).1.differentiableAt) fun b => by
      rw [(J_slopes hAB b).1.deriv]; exact hA.trans (J_slopes hAB b).2.2.2.1
    exact ⟨exp_le_exp.2 (add_le_add hμ (mJ hb0)), exp_le_exp.2 (add_le_add hμ' (mJ hb1))⟩
  · rw [hazIn, JE_bot, ← add_sub_assoc, exp_sub, exp_log hb, exp_add]; ring
  · have mm : StrictMono (meanIn A B) := strictMono_of_deriv_pos fun b => by rw [(J_slopes hAB b).2.1.deriv]; exact (J_slopes hAB b).2.2.1
    exact ⟨mm.monotone hb0, mm.monotone hb1⟩
  · simp only [meanE_bot]; exact sub_le_sub_left (inv_anti₀ h hb0) B
  · simp only [meanE_bot]; exact sub_le_sub_left (inv_anti₀ hb hb1) B

omit hb hμ hμ' hb0 hb1

/-- `e^(b B) / b` for `B > 0`: least at `b = 1/B`, falling before it and rising after it. (For `B = 0` it falls all the way.) -/
theorem start_least {B : ℝ} (hB : 0 < B) : AntitoneOn (fun b : ℝ => exp (b * B) / b) (Ioc 0 (1 / B)) ∧ MonotoneOn (fun b : ℝ => exp (b * B) / b) (Ici (1 / B)) := by
  have d : ∀ b : ℝ, 0 < b → HasDerivAt (fun b : ℝ => exp (b * B) / b) (exp (b * B) * (b * B - 1) / b ^ 2) b := fun b hb => by
    have := (((hasDerivAt_id b).mul_const B).exp).div (hasDerivAt_id b) hb.ne'
    refine this.congr_deriv ?_
    simp only [id]; field_simp
  constructor
  · refine antitoneOn_of_deriv_nonpos (convex_Ioc _ _) (fun b hb => (d b hb.1).continuousAt.continuousWithinAt) (fun b hb => ?_) fun b hb => ?_
    · rw [interior_Ioc] at hb; exact (d b hb.1).differentiableAt.differentiableWithinAt
    · rw [interior_Ioc] at hb
      rw [(d b hb.1).deriv]
      have : b * B ≤ 1 := by have := mul_le_mul_of_nonneg_right hb.2.le hB.le; rwa [one_div, inv_mul_cancel₀ hB.ne'] at this
      exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (by linarith)) (sq_nonneg _)
  · have p : (0 : ℝ) < 1 / B := by positivity
    refine monotoneOn_of_deriv_nonneg (convex_Ici _) (fun b hb => (d b (p.trans_le hb)).continuousAt.continuousWithinAt) (fun b hb => ?_) fun b hb => ?_
    · rw [interior_Ici] at hb; exact (d b (p.trans hb)).differentiableAt.differentiableWithinAt
    · rw [interior_Ici] at hb
      rw [(d b (p.trans hb)).deriv]
      have : 1 ≤ b * B := by have := mul_le_mul_of_nonneg_right (mem_Ioi.1 hb).le hB.le; rwa [one_div, inv_mul_cancel₀ hB.ne'] at this
      exact div_nonneg (mul_nonneg (exp_pos _).le (by linarith)) (sq_nonneg _)

open Classical in
/-- A part of the hazard run through: `f s` for a way from `l` to a finite `s` after it, and 0 for no way. -/
noncomputable def onWay (f : ℝ → ℝ) (l : EReal) : EReal → ℝ
  | (s : ℝ) => if l < s then f s else 0
  | _ => 0

lemma onWay_of_lt {f : ℝ → ℝ} {l : EReal} {s : ℝ} (h : l < s) : onWay f l s = f s := ite_eq_left h
lemma onWay_self {f : ℝ → ℝ} {l : EReal} : onWay f l l = 0 := by
  induction l with
  | bot => rfl
  | top => rfl
  | coe l => exact ite_eq_right (lt_irrefl (l : EReal))

lemma hazard_by_mu {A : EReal} {B : ℝ} (μ b : ℝ) : HasDerivAt (fun μ => hazIn μ b A B) (hazIn μ b A B) μ := by
  simpa [hazIn] using ((hasDerivAt_id μ).add_const (JE A B b)).exp

lemma hazard_by_shape {A : EReal} {B : ℝ} (hAB : A < B) (μ : ℝ) (hb : 0 < b) : HasDerivAt (fun b => hazIn μ b A B) (hazIn μ b A B * meanE A B b) b :=
  ((JE_slope hAB hb).const_add μ).exp

lemma failing_by_mu {A : EReal} {B : ℝ} (μ b : ℝ) : HasDerivAt (fun μ => -q (μ + JE A B b)) (eps (μ + JE A B b)) μ :=
  (((hasDeriv_q _).comp (h := fun μ => μ + JE A B b) μ ((hasDerivAt_id μ).add_const (JE A B b))).neg).congr_deriv (by rw [mul_one, neg_neg])

lemma failing_by_shape {A : EReal} {B : ℝ} (hAB : A < B) (μ : ℝ) (hb : 0 < b) : HasDerivAt (fun b => -q (μ + JE A B b)) (eps (μ + JE A B b) * meanE A B b) b :=
  (((hasDeriv_q _).comp b ((JE_slope hAB hb).const_add μ)).neg).congr_deriv (by ring)

/-- **Lemma 17**, smallest value: the slopes of a row: 1 for an exact failure, less `H_ls`, with `f(H_se)` less `f(H_lr)`; and in `b` each times its mean. (`eps t` is `f(e^t)`.) -/
theorem smallest_slopes {row : LineRow} (hr : row.Legal) (hb : 0 < b) :
    HasDerivAt (fun μ => smallRow row μ b)
        ((match row.seen with
          | .at s => 1 - hazIn μ b row.l s
          | .within s e => -onWay (fun s => hazIn μ b row.l s) row.l s + atEnd (fun e => eps (μ + JE s e b)) e) - atEnd (fun r => eps (μ + JE row.l r b)) row.r) μ ∧
      HasDerivAt (fun b => smallRow row μ b)
        ((match row.seen with
          | .at s => s - hazIn μ b row.l s * meanE row.l s b
          | .within s e => -onWay (fun s => hazIn μ b row.l s * meanE row.l s b) row.l s + atEnd (fun e => eps (μ + JE s e b) * meanE s e b) e) -
          atEnd (fun r => eps (μ + JE row.l r b) * meanE row.l r b) row.r) b := by
  have w := legal_window hr
  have far : ∀ {A B : EReal}, A < B → HasDerivAt (fun μ => atEnd (fun r => -q (μ + JE A r b)) B) (atEnd (fun r => eps (μ + JE A r b)) B) μ ∧
      HasDerivAt (fun b => atEnd (fun r => -q (μ + JE A r b)) B) (atEnd (fun r => eps (μ + JE A r b) * meanE A r b) B) b := fun {A B} hAB => by
    induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top => simp only [atEnd_top]; exact ⟨hasDerivAt_const _ _, hasDerivAt_const _ _⟩
    | coe B => simp only [atEnd_coe]; exact ⟨failing_by_mu μ b, failing_by_shape hAB μ hb⟩
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» s =>
    have hls : l < (s : EReal) := hr.2.1
    simp only [smallRow]
    exact ⟨((z_by_mu b s μ).sub (hazard_by_mu μ b)).sub (far w).1, ((z_by_shape μ s b).sub (hazard_by_shape hls μ hb)).sub (far w).2⟩
  | within s e =>
    obtain ⟨-, hls, hse, -⟩ := hr
    simp only at hls hse
    have way : HasDerivAt (fun μ => cumE μ b s - cumE μ b l) (onWay (fun s => hazIn μ b l s) l s) μ ∧
        HasDerivAt (fun b => cumE μ b s - cumE μ b l) (onWay (fun s => hazIn μ b l s * meanE l s b) l s) b := by
      rcases hls.eq_or_lt with rfl | hls
      · simp only [sub_self, onWay_self]; exact ⟨hasDerivAt_const _ _, hasDerivAt_const _ _⟩
      · induction s with
        | bot => exact absurd hls (not_lt.2 bot_le)
        | top => exact absurd hse (not_lt.2 le_top)
        | coe s =>
          rw [onWay_of_lt hls, onWay_of_lt hls]
          have e : ∀ μ b, 0 < b → cumE μ b s - cumE μ b l = hazIn μ b l s := fun μ b hb => (hazIn_eq hls hb μ).symm
          constructor
          · rw [show (fun μ => cumE μ b s - cumE μ b l) = fun μ => hazIn μ b l s from funext fun μ => e μ b hb]; exact hazard_by_mu μ b
          · refine (hazard_by_shape hls μ hb).congr_of_eventuallyEq ?_
            filter_upwards [lt_mem_nhds hb] with b' hb' using e μ b' hb'
    simp only [smallRow]
    exact ⟨(way.1.neg.add (far hse).1).sub (far w).1, (way.2.neg.add (far hse).2).sub (far w).2⟩

/-- **Lemma 17** for an Exponential, `b` held at 0 and every entry at a finite age: the slope of a row in `μ`. (Its parts are between the numbers of `smallest_parts` with `b0 = b = b1 = 0`:
`hazOver_constant`, `eps_anti`.) -/
theorem exponential_slope {l : ℝ} {r : EReal} {n μ : ℝ} (hlr : (l : EReal) < r) :
    (∀ s : ℝ, HasDerivAt (expTerm ⟨.at s, l, r, n⟩) (1 - exp μ * (s - l) - atEnd (fun r => eps (μ + J l r 0)) r) μ) ∧
      ∀ (s : ℝ) (e : EReal), s < e → HasDerivAt (expTerm ⟨.within s e, l, r, n⟩) (-(exp μ * (s - l)) + atEnd (fun e => eps (μ + J s e 0)) e - atEnd (fun r => eps (μ + J l r 0)) r) μ := by
  have far : ∀ (A : ℝ) (B : EReal), HasDerivAt (fun μ => atEnd (fun r => -q (μ + J A r 0)) B) (atEnd (fun r => eps (μ + J A r 0)) B) μ := fun A B => by
    induction B with
    | bot => simp only [atEnd_bot]; exact hasDerivAt_const _ _
    | top => simp only [atEnd_top]; exact hasDerivAt_const _ _
    | coe B => simp only [atEnd_coe]; exact failing_by_mu (A := (A : EReal)) μ 0
  have ran : ∀ s : ℝ, HasDerivAt (fun μ => hazOver μ 0 l s) (exp μ * (s - l)) μ := fun s => by
    simp only [hazOver_constant]; exact (hasDerivAt_exp μ).mul_const _
  refine ⟨fun s => ?_, fun s e hse => ?_⟩
  · rw [show expTerm ⟨.at s, l, r, n⟩ = fun μ => μ - hazOver μ 0 l s - atEnd (fun r => -q (μ + J l r 0)) r from funext fun μ => (exponential_row hlr).1 s]
    exact ((hasDerivAt_id μ).sub (ran s)).sub (far l r)
  · rw [show expTerm ⟨.within s e, l, r, n⟩ = fun μ => -hazOver μ 0 l s + atEnd (fun e => -q (μ + J s e 0)) e - atEnd (fun r => -q (μ + J l r 0)) r from
      funext fun μ => (exponential_row hlr).2 s e hse]
    exact ((ran s).neg.add (far s e)).sub (far l r)

end moves

/-! ## The normal law -/

/-- **Lemma 17**, normal: the slopes of a row in `(μ, q)` are the means of `v` and `v²/2` in the window less those in the range, or less the failure's own. -/
theorem normal_slopes {row : LineRow} (hr : row.Legal) {θ : ℝ × ℝ} (h : 0 < θ.2) :
    HasFDerivAt (normalRow row) (pair (meanV row.l row.r θ - match row.seen with | .at s => s | .within s e => meanV s e θ)
      (meanSq row.l row.r θ - match row.seen with | .at s => s ^ 2 / 2 | .within s e => meanSq s e θ)) θ := by
  have w := logWhole_gradient (legal_window hr) h
  have sub : ∀ a b a' b' : ℝ, pair (-a) (-b) - pair (-a') (-b') = pair (a' - a) (b' - b) := fun a b a' b' => ContinuousLinearMap.ext fun u => by
    rw [_root_.sub_apply, pair_apply, pair_apply, pair_apply]; ring
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» s =>
    have d : HasFDerivAt (fun θ : ℝ × ℝ => expo θ s) (pair (-s) (-(s ^ 2 / 2))) θ := by
      have e : (fun θ : ℝ × ℝ => expo θ s) = pair (-s) (-(s ^ 2 / 2)) := by funext θ; rw [pair_apply, expo]; ring
      rw [e]; exact (pair (-s) (-(s ^ 2 / 2))).hasFDerivAt
    have := d.sub w
    rw [sub] at this; exact this
  | within s e =>
    have := (logWhole_gradient hr.2.2.1 h).sub w
    rw [sub] at this; exact this

/-- A mean falls when the density is multiplied by a function that falls where the averaged one rises: `(φ(v) - m) (ρ(v) - ρ₀) ≤ 0`, `m` the mean and `ρ₀` one number. -/
lemma mean_falls {A B : EReal} (hAB : A < B) {θ θ' : ℝ × ℝ} (ht : θ ∈ There A B) (ht' : θ' ∈ There A B) {φ : ℝ → ℝ} (i : IntegrableOn (fun v => φ v * exp (expo θ v)) (ages A B))
    (i' : IntegrableOn (fun v => φ v * exp (expo θ' v)) (ages A B)) (hφ : Continuous φ) (mono : MonotoneOn φ (ages A B)) (anti : AntitoneOn (fun v => expo θ' v - expo θ v) (ages A B)) :
    (∫ v in ages A B, φ v * exp (expo θ' v)) / whole A B θ' ≤ (∫ v in ages A B, φ v * exp (expo θ v)) / whole A B θ := by
  have W := whole_there hAB ht
  have W' := whole_there hAB ht'
  set m := (∫ v in ages A B, φ v * exp (expo θ v)) / whole A B θ with hm
  -- a number that `ρ` is above where `φ` is below `m`, and below where it is above
  have split : ∃ ρ0 : ℝ, ∀ v ∈ ages A B, (φ v - m) * (exp (expo θ' v - expo θ v) - ρ0) ≤ 0 := by
    by_cases h1 : ∃ v ∈ ages A B, m ≤ φ v
    · by_cases h2 : ∃ v ∈ ages A B, φ v ≤ m
      · -- `φ` takes the value `m` in between
        obtain ⟨v1, a1, b1⟩ := h1
        obtain ⟨v2, a2, b2⟩ := h2
        have pc : IsPreconnected (ages A B) := by
          have : OrdConnected (ages A B) := ⟨fun x hx y hy z hz => ⟨hx.1.trans_le (EReal.coe_le_coe_iff.2 hz.1), (EReal.coe_le_coe_iff.2 hz.2).trans_lt hy.2⟩⟩
          exact this.isPreconnected
        obtain ⟨v0, a0, b0⟩ := pc.intermediate_value a2 a1 hφ.continuousOn ⟨b2, b1⟩
        refine ⟨exp (expo θ' v0 - expo θ v0), fun v hv => ?_⟩
        rw [← b0]
        rcases le_total v v0 with h | h
        · exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (mono hv a0 h)) (sub_nonneg.2 (exp_le_exp.2 (anti hv a0 h)))
        · exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.2 (mono a0 hv h)) (sub_nonpos.2 (exp_le_exp.2 (anti a0 hv h)))
      · push Not at h2
        -- then the mean would be above `m`
        exfalso
        have k : 0 < ∫ v in ages A B, (φ v - m) * exp (expo θ v) := by
          have e : (fun v => (φ v - m) * exp (expo θ v)) = fun v => φ v * exp (expo θ v) - m * exp (expo θ v) := funext fun v => by ring
          refine (setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_mem (measurable_ages A B)).mono fun v hv => mul_nonneg (sub_pos.2 (h2 v hv)).le (exp_pos _).le) ?_).2 ?_
          · rw [e]; exact i.sub (ht.const_mul m)
          · have : ages A B ⊆ Function.support (fun v => (φ v - m) * exp (expo θ v)) ∩ ages A B := fun v hv => ⟨(mul_pos (sub_pos.2 (h2 v hv)) (exp_pos _)).ne', hv⟩
            exact ((isOpen_ages A B).measure_pos volume (ages_nonempty hAB)).trans_le (measure_mono this)
        have e : ∫ v in ages A B, (φ v - m) * exp (expo θ v) = 0 := by
          simp only [sub_mul]
          rw [integral_sub i (ht.const_mul m), integral_const_mul]
          show _ - m * whole A B θ = 0
          rw [hm, div_mul_cancel₀ _ W.ne', sub_self]
        rw [e] at k; exact lt_irrefl _ k
    · push Not at h1
      refine ⟨0, fun v hv => ?_⟩
      rw [sub_zero]; exact mul_nonpos_of_nonpos_of_nonneg (sub_neg.2 (h1 v hv)).le (exp_pos _).le
  obtain ⟨ρ0, hρ⟩ := split
  have zero : ∫ v in ages A B, (φ v - m) * exp (expo θ v) = 0 := by
    simp only [sub_mul]
    rw [integral_sub i (ht.const_mul m), integral_const_mul]
    show _ - m * whole A B θ = 0
    rw [hm, div_mul_cancel₀ _ W.ne', sub_self]
  have i1 : IntegrableOn (fun v => (φ v - m) * exp (expo θ v)) (ages A B) := (i.sub (ht.const_mul m)).congr (Eventually.of_forall fun v => by simp only [Pi.sub_apply]; ring)
  have i2 : IntegrableOn (fun v => (φ v - m) * exp (expo θ' v)) (ages A B) := (i'.sub (ht'.const_mul m)).congr (Eventually.of_forall fun v => by simp only [Pi.sub_apply]; ring)
  have le : ∫ v in ages A B, (φ v - m) * exp (expo θ' v) ≤ ∫ v in ages A B, ρ0 * ((φ v - m) * exp (expo θ v)) := by
    refine setIntegral_mono_on i2 (i1.const_mul ρ0) (measurable_ages A B) fun v hv => ?_
    have := mul_le_mul_of_nonneg_right (hρ v hv) (exp_pos (expo θ v)).le
    have e : exp (expo θ' v) = exp (expo θ' v - expo θ v) * exp (expo θ v) := by rw [← exp_add]; ring_nf
    rw [e]; nlinarith
  rw [integral_const_mul, zero, mul_zero] at le
  simp only [sub_mul] at le
  rw [integral_sub i' (ht'.const_mul m), integral_const_mul] at le
  rw [div_le_iff₀ W']
  have : m * whole A B θ' = m * ∫ v in ages A B, exp (expo θ' v) := rfl
  linarith

/-- **Lemma 17**, normal: with every age at least 0 the means of `v` and `v²/2` fall as `μ` and `q` grow, wherever they are finite (at `q > 0` always: `means_finite`). -/
theorem normal_means_fall {A B : EReal} (hAB : A < B) (hA : 0 ≤ A) {θ θ' : ℝ × ℝ} (h1 : θ.1 ≤ θ'.1) (h2 : θ.2 ≤ θ'.2) (ht : θ ∈ There A B) (ht' : θ' ∈ There A B)
    (i : IntegrableOn (fun v => v * exp (expo θ v)) (ages A B)) (i' : IntegrableOn (fun v => v * exp (expo θ' v)) (ages A B))
    (j : IntegrableOn (fun v => v ^ 2 / 2 * exp (expo θ v)) (ages A B)) (j' : IntegrableOn (fun v => v ^ 2 / 2 * exp (expo θ' v)) (ages A B)) :
    meanV A B θ' ≤ meanV A B θ ∧ meanSq A B θ' ≤ meanSq A B θ := by
  have nn : ∀ v ∈ ages A B, 0 ≤ v := fun v hv => EReal.coe_nonneg.1 (hA.trans hv.1.le)
  have anti : AntitoneOn (fun v => expo θ' v - expo θ v) (ages A B) := fun v hv v' hv' h => by
    simp only [expo]
    have a := mul_le_mul_of_nonneg_left h (sub_nonneg.2 h1)
    have b := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (nn v hv) h 2) (sub_nonneg.2 h2)
    linarith
  exact ⟨mean_falls hAB ht ht' i i' continuous_id (fun _ _ _ _ h => h) anti,
    mean_falls hAB ht ht' j j' (by fun_prop) (fun v hv v' _ h => by have := pow_le_pow_left₀ (nn v hv) h 2; linarith) anti⟩

/-- At `q > 0` the means are finite. -/
theorem means_finite {A B : EReal} {θ : ℝ × ℝ} (h : 0 < θ.2) :
    IntegrableOn (fun v => v * exp (expo θ v)) (ages A B) ∧ IntegrableOn (fun v => v ^ 2 / 2 * exp (expo θ v)) (ages A B) := by
  set K := exp (2 * (|θ.1| + 1) ^ 2 / θ.2)
  have g : IntegrableOn (fun v : ℝ => K * ((1 + v ^ 2) * exp (-(θ.2 / 8) * v ^ 2))) (ages A B) := ((sq_gauss_integrable (show 0 < θ.2 / 8 by positivity)).const_mul K).integrableOn
  have dom : ∀ φ : ℝ → ℝ, Continuous φ → (∀ v, |φ v| ≤ 1 + v ^ 2) → IntegrableOn (fun v => φ v * exp (expo θ v)) (ages A B) := fun φ hc hφ =>
    Integrable.mono' g (hc.mul (continuous_exp.comp (expo_continuous θ))).aestronglyMeasurable (Eventually.of_forall fun v => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
      have := mul_le_mul (hφ v) (expo_bound h (Metric.mem_ball_self (lt_min one_pos (by positivity))) v) (exp_pos _).le (by positivity)
      refine this.trans (le_of_eq (by ring)))
  refine ⟨dom _ continuous_id fun v => ?_, dom _ (by fun_prop) fun v => ?_⟩
  · show |v| ≤ _; rw [← sq_abs v]; nlinarith [sq_nonneg (|v| - 1)]
  · rw [abs_of_nonneg (by positivity)]; nlinarith [sq_nonneg v]

/-- `z = (μ + q v) / √q` moves with `q` at the speed `(v - μ/q) / (2 √q)`. -/
lemma std_by_q {μ q : ℝ} (h : 0 < q) (v : ℝ) : HasDerivAt (fun q : ℝ => (μ + q * v) / √q) ((v - μ / q) / (2 * √q)) q := by
  have s := sqrt_pos.2 h
  have := (((hasDerivAt_id q).mul_const v).const_add μ).div (hasDerivAt_sqrt h.ne') s.ne'
  refine this.congr_deriv ?_
  have e := mul_self_sqrt h.le
  simp only [id, one_mul]
  rw [sq_sqrt h.le]
  field_simp
  rw [show √q ^ 2 = q by rw [sq, e]]; ring

/-- **Lemma 17**, normal, a unit that ran on from `l` to `s` in a window without an end: its slope in `μ` is `-∫ h'(z) dv`, between `-(s - l)` and 0, and that in `q` is
`-∫ [v h' + (h - z h') / (2 √q)] dv` with `h - z h'` between 0 and 1; so for `l ≥ 0` it is between `-((s² - l²)/2 + (s - l)/(2 √q))` and 0. -/
theorem ran_on_slopes {l s : ℝ} (hls : l < s) {μ q : ℝ} (h : 0 < q) :
    let z := fun v : ℝ => (μ + q * v) / √q
    HasDerivAt (fun μ => logWhole s ⊤ (μ, q) - logWhole l ⊤ (μ, q)) (-∫ v in l..s, hazSlope (z v)) μ ∧
      HasDerivAt (fun q => logWhole s ⊤ (μ, q) - logWhole l ⊤ (μ, q)) (-∫ v in l..s, (v * hazSlope (z v) + (hazN (z v) - z v * hazSlope (z v)) / (2 * √q))) q ∧
      (-(s - l) ≤ -∫ v in l..s, hazSlope (z v)) ∧ -∫ v in l..s, hazSlope (z v) ≤ 0 ∧ (∀ v, 0 < hazN (z v) - z v * hazSlope (z v) ∧ hazN (z v) - z v * hazSlope (z v) < 1) ∧
      (0 ≤ l → -((s ^ 2 - l ^ 2) / 2 + (s - l) / (2 * √q)) ≤ -∫ v in l..s, (v * hazSlope (z v) + (hazN (z v) - z v * hazSlope (z v)) / (2 * √q)) ∧
        -∫ v in l..s, (v * hazSlope (z v) + (hazN (z v) - z v * hazSlope (z v)) / (2 * √q)) ≤ 0) := by
  intro z
  have sq0 := sqrt_pos.2 h
  -- minus the hazard run through, by the areas that are left
  have form : ∀ μ q : ℝ, 0 < q → logWhole s ⊤ (μ, q) - logWhole l ⊤ (μ, q) = log (tailN ((μ + q * s) / √q)) - log (tailN ((μ + q * l) / √q)) := fun μ q hq => by
    obtain ⟨K, K0, hK⟩ := whole_left (θ := (μ, q)) (s := l) hq (EReal.coe_lt_top l)
    rw [logWhole, logWhole, hK _ (EReal.coe_lt_top s), hK _ (EReal.coe_lt_top l), log_mul K0.ne' (leftOf_pos _ _).ne', log_mul K0.ne' (leftOf_pos _ _).ne']
    simp only [leftOf_coe]; ring
  have dt : ∀ w, HasDerivAt (fun w => log (tailN w)) (-hazN w) w := fun w => ((hasDeriv_tailN w).log (tailN_pos w).ne').congr_deriv (by rw [hazN]; ring)
  have dz : ∀ v, HasDerivAt z √q v := fun v => by
    have := ((((hasDerivAt_id v).const_mul q).const_add μ).div_const √q)
    refine this.congr_deriv ?_
    rw [mul_one]; exact div_sqrt
  have dh : ∀ v, HasDerivAt (fun v => hazN (z v)) (hazSlope (z v) * √q) v := fun v => (hasDeriv_hazN (z v)).comp v (dz v)
  have cz : Continuous z := continuous_iff_continuousAt.2 fun v => (dz v).continuousAt
  have ch : Continuous hazN := continuous_iff_continuousAt.2 fun w => (hasDeriv_hazN w).continuousAt
  have cs : Continuous hazSlope := ch.mul (ch.sub continuous_id)
  have c1 : Continuous fun v => hazSlope (z v) := cs.comp cz
  have c2 : Continuous fun v => v * hazSlope (z v) + (hazN (z v) - z v * hazSlope (z v)) / (2 * √q) := (continuous_id.mul c1).add (((ch.comp cz).sub (cz.mul c1)).div_const _)
  -- the two integrals
  have I1 : ∫ v in l..s, hazSlope (z v) = (hazN (z s) - hazN (z l)) / √q := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun v => hazN (z v) / √q) (fun v _ => ((dh v).div_const √q).congr_deriv (by field_simp)) (c1.intervalIntegrable _ _)]; ring
  have I2 : ∫ v in l..s, (v * hazSlope (z v) + (hazN (z v) - z v * hazSlope (z v)) / (2 * √q)) = hazN (z s) * ((s - μ / q) / (2 * √q)) - hazN (z l) * ((l - μ / q) / (2 * √q)) := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun v => hazN (z v) * ((v - μ / q) / (2 * √q))) (fun v _ => ?_) (c2.intervalIntegrable _ _)]
    have := (dh v).mul (((hasDerivAt_id v).sub_const (μ / q)).div_const (2 * √q))
    refine this.congr_deriv ?_
    have e := mul_self_sqrt h.le
    have ez : z v = √q * (μ / q + v) := by
      show (μ + q * v) / √q = _
      rw [div_eq_iff sq0.ne', show √q * (μ / q + v) * √q = (√q * √q) * (μ / q + v) by ring, e]; field_simp
    simp only [id]
    rw [ez]; field_simp; ring
  refine ⟨?_, ?_, ?_, ?_, fun v => ?_, fun hl => ?_⟩
  · have e : (fun μ => logWhole s ⊤ (μ, q) - logWhole l ⊤ (μ, q)) = fun μ => log (tailN ((μ + q * s) / √q)) - log (tailN ((μ + q * l) / √q)) := funext fun μ => form μ q h
    rw [e, I1]
    have d : ∀ v, HasDerivAt (fun μ : ℝ => (μ + q * v) / √q) (1 / √q) μ := fun v => ((hasDerivAt_id μ).add_const (q * v)).div_const √q
    exact (((dt _).comp μ (d s)).sub ((dt _).comp μ (d l))).congr_deriv (by simp only [z]; ring)
  · rw [I2]
    have := ((dt _).comp q (std_by_q (μ := μ) h s)).sub ((dt _).comp q (std_by_q (μ := μ) h l))
    refine (this.congr_of_eventuallyEq ?_).congr_deriv (by simp only [z]; ring)
    filter_upwards [lt_mem_nhds h] with q' hq' using form μ q' hq'
  · have : ∫ v in l..s, hazSlope (z v) ≤ ∫ _v in l..s, (1 : ℝ) := intervalIntegral.integral_mono_on hls.le (c1.intervalIntegrable _ _) (by simp) fun v _ => (hazN_slope (z v)).2.le
    rw [intervalIntegral.integral_const, smul_eq_mul, mul_one] at this; linarith
  · exact neg_nonpos.2 (intervalIntegral.integral_nonneg hls.le fun v _ => (hazN_slope (z v)).1.le)
  · obtain ⟨-, -, -, p, u⟩ := normal_hazard (z v)
    refine ⟨p, u.trans_lt ?_⟩
    -- `h(0) = √(2/π) < 1`
    have a := hazN_slope 0
    rw [sub_zero] at a
    have := hazN_pos 0
    nlinarith [a.2]
  · have p : ∀ v, 0 < hazN (z v) - z v * hazSlope (z v) := fun v => (normal_hazard (z v)).2.2.2.1
    have u : ∀ v, hazN (z v) - z v * hazSlope (z v) ≤ 1 := fun v => by
      obtain ⟨-, -, -, -, u⟩ := normal_hazard (z v)
      have a := hazN_slope 0
      rw [sub_zero] at a
      have := hazN_pos 0
      refine u.trans (by nlinarith [a.2])
    constructor
    · have m : ∫ v in l..s, (v * hazSlope (z v) + (hazN (z v) - z v * hazSlope (z v)) / (2 * √q)) ≤ ∫ v in l..s, (v + 1 / (2 * √q)) := by
        refine intervalIntegral.integral_mono_on hls.le (c2.intervalIntegrable _ _) ((by fun_prop : Continuous fun v : ℝ => v + 1 / (2 * √q)).intervalIntegrable _ _) fun v hv => ?_
        refine add_le_add ?_ (div_le_div_of_nonneg_right (u v) (by positivity))
        exact mul_le_of_le_one_right (hl.trans hv.1) (hazN_slope (z v)).2.le
      have r : ∫ v in l..s, (v + 1 / (2 * √q)) = (s ^ 2 - l ^ 2) / 2 + (s - l) * (1 / (2 * √q)) := by
        have d : ∀ v ∈ uIcc l s, HasDerivAt (fun v : ℝ => v ^ 2 / 2 + v * (1 / (2 * √q))) (v + 1 / (2 * √q)) v := fun v _ =>
          (((hasDerivAt_pow 2 v).div_const 2).add ((hasDerivAt_id v).mul_const _)).congr_deriv (by push_cast; ring)
        rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d ((by fun_prop : Continuous fun v : ℝ => v + 1 / (2 * √q)).intervalIntegrable _ _)]; ring
      rw [r] at m
      have e : (s - l) * (1 / (2 * √q)) = (s - l) / (2 * √q) := by ring
      rw [e] at m; linarith
    · refine neg_nonpos.2 (intervalIntegral.integral_nonneg hls.le fun v hv => add_nonneg (mul_nonneg (hl.trans hv.1) (hazN_slope (z v)).1.le) (div_nonneg (p v).le (by positivity)))

#print axioms logistic_slopes
#print axioms logistic_parts
#print axioms smallest_slopes
#print axioms smallest_parts
#print axioms exponential_slope
#print axioms start_least
#print axioms normal_slopes
#print axioms normal_means_fall
#print axioms ran_on_slopes

end Surpyval.TruncatedRegressions
