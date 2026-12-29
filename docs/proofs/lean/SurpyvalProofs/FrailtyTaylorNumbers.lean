import SurpyvalProofs.FrailtyTaylor
import SurpyvalProofs.FrailtyCumulants

/-!
# The numbers of Theorem 19a

The bound `M_r` of the fourth derivative of a group's likelihood, from those of its log, and the slope of what a
group adds at a variance of 0. The text after Theorem 19a of `docs/proofs/frailty.rst`.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyInspected Surpyval.FrailtyTaylor Surpyval.FrailtyCumulants

namespace Surpyval.FrailtyTaylorNumbers

/-- `g₁`, …, `g₄` are the first four derivatives of the log of `L` on the open set `U`. -/
structure Logs (U : Set ℝ) (L g₁ g₂ g₃ g₄ : ℝ → ℝ) : Prop where
  isOpen : IsOpen U
  pos : ∀ u ∈ U, 0 < L u
  one : ∀ u ∈ U, HasDerivAt (fun u => log (L u)) (g₁ u) u
  two : ∀ u ∈ U, HasDerivAt g₁ (g₂ u) u
  three : ∀ u ∈ U, HasDerivAt g₂ (g₃ u) u
  four : ∀ u ∈ U, HasDerivAt g₃ (g₄ u) u

variable {U : Set ℝ} {L g₁ g₂ g₃ g₄ : ℝ → ℝ}

lemma step_deriv {f f' : ℝ → ℝ} {k : ℕ} (hU : IsOpen U) (h : ∀ u ∈ U, iteratedDeriv k L u = f u)
    (hf : ∀ u ∈ U, HasDerivAt f (f' u) u) : ∀ u ∈ U, iteratedDeriv (k + 1) L u = f' u := by
  intro u hu
  rw [iteratedDeriv_succ]
  have : iteratedDeriv k L =ᶠ[𝓝 u] f := by filter_upwards [hU.mem_nhds hu] with v hv using h v hv
  rw [this.deriv_eq, (hf u hu).deriv]

/-- The derivatives of `L` from those of its log. -/
lemma Logs.derivs (h : Logs U L g₁ g₂ g₃ g₄) : ∀ u ∈ U, iteratedDeriv 1 L u = L u * g₁ u ∧
    iteratedDeriv 2 L u = L u * (g₁ u ^ 2 + g₂ u) ∧
    iteratedDeriv 3 L u = L u * (g₁ u ^ 3 + 3 * g₁ u * g₂ u + g₃ u) ∧
    iteratedDeriv 4 L u = L u * (g₁ u ^ 4 + 6 * g₁ u ^ 2 * g₂ u + 3 * g₂ u ^ 2 + 4 * g₁ u * g₃ u + g₄ u) := by
  have d0 : ∀ u ∈ U, HasDerivAt L (L u * g₁ u) u := fun u hu => by
    have h1 := (h.one u hu).exp
    rw [exp_log (h.pos u hu)] at h1
    refine h1.congr_of_eventuallyEq ?_
    filter_upwards [h.isOpen.mem_nhds hu] with v hv using (exp_log (h.pos v hv)).symm
  have e1 := step_deriv (k := 0) h.isOpen (fun u _ => by rw [iteratedDeriv_zero]) d0
  have d1 : ∀ u ∈ U, HasDerivAt (fun u => L u * g₁ u) (L u * (g₁ u ^ 2 + g₂ u)) u := fun u hu =>
    ((d0 u hu).fun_mul (h.two u hu)).congr_deriv (by ring)
  have e2 := step_deriv h.isOpen e1 d1
  have d2 : ∀ u ∈ U, HasDerivAt (fun u => L u * (g₁ u ^ 2 + g₂ u)) (L u * (g₁ u ^ 3 + 3 * g₁ u * g₂ u + g₃ u)) u :=
    fun u hu => ((d0 u hu).fun_mul (((h.two u hu).fun_pow 2).fun_add (h.three u hu))).congr_deriv (by
      push_cast; ring)
  have e3 := step_deriv h.isOpen e2 d2
  have d3 : ∀ u ∈ U, HasDerivAt (fun u => L u * (g₁ u ^ 3 + 3 * g₁ u * g₂ u + g₃ u))
      (L u * (g₁ u ^ 4 + 6 * g₁ u ^ 2 * g₂ u + 3 * g₂ u ^ 2 + 4 * g₁ u * g₃ u + g₄ u)) u := fun u hu =>
    ((d0 u hu).fun_mul ((((h.two u hu).fun_pow 3).fun_add (((h.two u hu).const_mul 3).fun_mul (h.three u hu))).fun_add
      (h.four u hu))).congr_deriv (by push_cast; ring)
  have e4 := step_deriv h.isOpen e3 d3
  exact fun u hu => ⟨e1 u hu, e2 u hu, e3 u hu, e4 u hu⟩

/-- **The number `M_r`** of the text after Theorem 19a of `frailty.rst`: with `ℓ k` at least the size of the
derivative of order `k` of `log L` where `|u - a| ≤ r`, the fourth derivative of `L` is at most
`L a exp (r ℓ₁) (ℓ₁⁴ + 6 ℓ₁² ℓ₂ + 3 ℓ₂² + 4 ℓ₁ ℓ₃ + ℓ₄)` there. -/
theorem fourth_near (h : Logs U L g₁ g₂ g₃ g₄) {a r l₁ l₂ l₃ l₄ : ℝ} (hr : 0 ≤ r) (hU : Icc (a - r) (a + r) ⊆ U)
    (h₁ : ∀ u, |u - a| ≤ r → |g₁ u| ≤ l₁) (h₂ : ∀ u, |u - a| ≤ r → |g₂ u| ≤ l₂)
    (h₃ : ∀ u, |u - a| ≤ r → |g₃ u| ≤ l₃) (h₄ : ∀ u, |u - a| ≤ r → |g₄ u| ≤ l₄) :
    ∀ u, |u - a| ≤ r → |iteratedDeriv 4 L u| ≤
      L a * exp (r * l₁) * (l₁ ^ 4 + 6 * l₁ ^ 2 * l₂ + 3 * l₂ ^ 2 + 4 * l₁ * l₃ + l₄) := by
  intro u hu
  have mem : ∀ v, |v - a| ≤ r → v ∈ U := fun v hv => hU (by
    have := abs_le.mp hv; exact ⟨by linarith, by linarith⟩)
  have ha : |a - a| ≤ r := by simpa using hr
  have l1 : 0 ≤ l₁ := (abs_nonneg _).trans (h₁ a ha)
  have l2 : 0 ≤ l₂ := (abs_nonneg _).trans (h₂ a ha)
  have l3 : 0 ≤ l₃ := (abs_nonneg _).trans (h₃ a ha)
  have near : L u ≤ L a * exp (r * l₁) := by
    have cv : Convex ℝ {v : ℝ | |v - a| ≤ r} := by
      have : {v : ℝ | |v - a| ≤ r} = Icc (a - r) (a + r) := by
        ext v; simp only [mem_ofPred_eq, mem_Icc, abs_le]; constructor <;> rintro ⟨p, q⟩ <;> constructor <;> linarith
      rw [this]; exact convex_Icc _ _
    have := cv.norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun u => log (L u)) (f' := g₁) (C := l₁)
      (fun v hv => (h.one v (mem v hv)).hasDerivWithinAt) (fun v hv => h₁ v hv) ha hu
    have h5 : log (L u) ≤ log (L a) + r * l₁ := by
      have h6 := (abs_le.mp this).2
      have h7 : l₁ * ‖u - a‖ ≤ l₁ * r := mul_le_mul_of_nonneg_left hu l1
      linarith
    have := exp_le_exp.mpr h5
    rwa [exp_add, exp_log (h.pos u (mem u hu)), exp_log (h.pos a (mem a ha))] at this
  rw [(h.derivs u (mem u hu)).2.2.2, abs_mul, abs_of_pos (h.pos u (mem u hu))]
  have k1 := h₁ u hu; have k2 := h₂ u hu; have k3 := h₃ u hu; have k4 := h₄ u hu
  refine mul_le_mul near ?_ (abs_nonneg _) (mul_pos (h.pos a (mem a ha)) (exp_pos _)).le
  calc |g₁ u ^ 4 + 6 * g₁ u ^ 2 * g₂ u + 3 * g₂ u ^ 2 + 4 * g₁ u * g₃ u + g₄ u|
      ≤ |g₁ u| ^ 4 + 6 * |g₁ u| ^ 2 * |g₂ u| + 3 * |g₂ u| ^ 2 + 4 * |g₁ u| * |g₃ u| + |g₄ u| := by
        refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans
          (add_le_add ((abs_add_le _ _).trans (add_le_add ?_ ?_)) ?_)) ?_)) le_rfl) <;>
        · simp [abs_mul]
    _ ≤ _ := by gcongr

/-! ## The units -/

/-- The first four derivatives, in the frailty, of the log of a unit's likelihood. For a unit inspected they are
those of a failure with `A` and the cumulants of `Y` in the place of its hazard. -/
noncomputable def dlog {κ : Type*} [Fintype κ] (φ : κ → ℝ) : Unit κ → ℕ → ℝ → ℝ
  | .failed y o, 1, u => 1 / u - exp (level φ y o)
  | .running y o, 1, _ => -exp (level φ y o)
  | .between yL oL yR oR, 1, u => 1 / u - (exp (level φ yL oL) + mean (exp (level φ yR oR) - exp (level φ yL oL)) 1 u)
  | .foundFailed yR oR, 1, u => 1 / u - mean (exp (level φ yR oR)) 1 u
  | .failed _ _, 2, u => -(1 / u ^ 2)
  | .between yL oL yR oR, 2, u => -(1 / u ^ 2) + cum₂ (exp (level φ yR oR) - exp (level φ yL oL)) u
  | .foundFailed yR oR, 2, u => -(1 / u ^ 2) + cum₂ (exp (level φ yR oR)) u
  | .failed _ _, 3, u => 2 / u ^ 3
  | .between yL oL yR oR, 3, u => 2 / u ^ 3 - cum₃ (exp (level φ yR oR) - exp (level φ yL oL)) u
  | .foundFailed yR oR, 3, u => 2 / u ^ 3 - cum₃ (exp (level φ yR oR)) u
  | .failed _ _, 4, u => -(6 / u ^ 4)
  | .between yL oL yR oR, 4, u => -(6 / u ^ 4) + cum₄ (exp (level φ yR oR) - exp (level φ yL oL)) u
  | .foundFailed yR oR, 4, u => -(6 / u ^ 4) + cum₄ (exp (level φ yR oR)) u
  | _, _, _ => 0

/-- The log of `exp (-u A) - exp (-u (A + Δ))`, as `log u - u A + log ∫ exp (-u y)`. -/
lemma log_gap {A Δ u : ℝ} (hΔ : 0 < Δ) (hu : 0 < u) :
    log (exp (-(u * A)) - exp (-(u * (A + Δ)))) = log u - u * A + log (part Δ 0 u) := by
  have e : exp (-(u * A)) - exp (-(u * (A + Δ))) = exp (-(u * A)) * (u * part Δ 0 u) := by
    rw [part_zero, mul_sub, mul_one, ← exp_add]; ring_nf
  rw [e, log_mul (exp_pos _).ne' (mul_pos hu (part_pos hΔ 0 u)).ne', log_exp, log_mul hu.ne' (part_pos hΔ 0 u).ne']
  ring

lemma gap_derivs {A Δ : ℝ} (hΔ : 0 < Δ) :
    (∀ u ∈ Ioi (0 : ℝ), HasDerivAt (fun u => log (exp (-(u * A)) - exp (-(u * (A + Δ))))) (1 / u - (A + mean Δ 1 u)) u) ∧
    (∀ u ∈ Ioi (0 : ℝ), HasDerivAt (fun u => 1 / u - (A + mean Δ 1 u)) (-(1 / u ^ 2) + cum₂ Δ u) u) ∧
    (∀ u ∈ Ioi (0 : ℝ), HasDerivAt (fun u => -(1 / u ^ 2) + cum₂ Δ u) (2 / u ^ 3 - cum₃ Δ u) u) ∧
    (∀ u ∈ Ioi (0 : ℝ), HasDerivAt (fun u => 2 / u ^ 3 - cum₃ Δ u) (-(6 / u ^ 4) + cum₄ Δ u) u) := by
  refine ⟨fun u hu => ?_, fun u hu => ?_, fun u hu => ?_, fun u hu => ?_⟩ <;> have hu : 0 < u := hu <;>
    obtain ⟨c1, c2, c3⟩ := cum_derivs hΔ u
  · have := (((hasDerivAt_log hu.ne').fun_sub ((hasDerivAt_id' u).mul_const A)).fun_add
      ((part_deriv hΔ 0 u).log (part_pos hΔ 0 u).ne')).congr_of_eventuallyEq
        (f₁ := fun u => log (exp (-(u * A)) - exp (-(u * (A + Δ))))) (by
          filter_upwards [Ioi_mem_nhds hu] with v hv using log_gap hΔ hv)
    refine this.congr_deriv ?_
    rw [mean]; ring
  · refine (((hasDerivAt_id' u).fun_inv hu.ne').fun_sub (c1.const_add A)).congr_of_eventuallyEq
      (Eventually.of_forall fun v => by simp only [one_div]) |>.congr_deriv ?_
    ring
  · refine (((hasDerivAt_pow 2 u).fun_inv (by positivity)).fun_neg.fun_add c2).congr_of_eventuallyEq
      (Eventually.of_forall fun v => by simp only [one_div]) |>.congr_deriv ?_
    push_cast; field_simp; ring
  · refine ((((hasDerivAt_pow 3 u).fun_inv (by positivity)).const_mul 2).fun_sub c3).congr_of_eventuallyEq
      (Eventually.of_forall fun v => by simp only [div_eq_mul_inv]) |>.congr_deriv ?_
    push_cast; field_simp; ring

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

lemma dlog_unit {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) :
    Logs (Ioi 0) (fun u => x.lik φ u) (dlog φ x 1) (dlog φ x 2) (dlog φ x 3) (dlog φ x 4) := by
  have pw (c : ℝ) (n : ℕ) {u : ℝ} (hu : 0 < u) : HasDerivAt (fun u => c / u ^ n) (-(c * n / u ^ (n + 1))) u := by
    rcases n with _ | n
    · simpa using hasDerivAt_const u c
    · refine (((hasDerivAt_pow (n + 1) u).fun_inv (by positivity)).const_mul c).congr_of_eventuallyEq
        (Eventually.of_forall fun v => by simp only [div_eq_mul_inv]) |>.congr_deriv ?_
      push_cast; field_simp; ring
  cases x with
  | failed y o =>
    refine ⟨isOpen_Ioi, fun u hu => Unit.lik_pos hx hφ hu, fun u hu => ?_, fun u hu => ?_, fun u hu => ?_, fun u hu => ?_⟩ <;>
      have hu : 0 < u := hu
    · have : HasDerivAt (fun u => log u + level φ y o - u * exp (level φ y o)) (1 / u - exp (level φ y o)) u :=
        (((hasDerivAt_log hu.ne').add_const _).fun_sub ((hasDerivAt_id' u).mul_const _)).congr_deriv (by ring)
      refine this.congr_of_eventuallyEq ?_
      filter_upwards [Ioi_mem_nhds hu] with v hv
      have hv : 0 < v := hv
      simp only [Unit.lik]
      rw [log_mul (by positivity) (exp_pos _).ne', log_mul hv.ne' (exp_pos _).ne', log_exp, log_exp]; ring
    · have := (pw 1 1 hu).sub_const (exp (level φ y o))
      simp only [pow_one] at this
      exact this.congr_deriv (by simp only [dlog]; norm_num)
    · exact (pw 1 2 hu).fun_neg.congr_deriv (by simp only [dlog]; norm_num)
    · exact (pw 2 3 hu).congr_deriv (by simp only [dlog]; norm_num)
  | running y o =>
    refine ⟨isOpen_Ioi, fun u hu => Unit.lik_pos hx hφ hu, fun u hu => ?_, fun u hu => ?_, fun u hu => ?_, fun u hu => ?_⟩
    · have : HasDerivAt (fun u => -(u * exp (level φ y o))) (-exp (level φ y o)) u := by
        simpa using ((hasDerivAt_id' u).mul_const (exp (level φ y o))).fun_neg
      simp only [Unit.lik, log_exp]; exact this
    all_goals exact hasDerivAt_const _ _
  | between yL oL yR oR =>
    have hΔ : 0 < exp (level φ yR oR) - exp (level φ yL oL) := sub_pos.mpr (exp_lt_exp.mpr (hx φ hφ))
    obtain ⟨d1, d2, d3, d4⟩ := gap_derivs (A := exp (level φ yL oL)) hΔ
    rw [add_sub_cancel] at d1
    exact ⟨isOpen_Ioi, fun u hu => Unit.lik_pos hx hφ hu, d1, d2, d3, d4⟩
  | foundFailed yR oR =>
    obtain ⟨d1, d2, d3, d4⟩ := gap_derivs (A := 0) (exp_pos (level φ yR oR))
    simp only [mul_zero, neg_zero, exp_zero, zero_add] at d1 d2
    exact ⟨isOpen_Ioi, fun u hu => Unit.lik_pos hx hφ hu, d1, d2, d3, d4⟩

/-- The derivatives of the log of a group's likelihood add up over its units. -/
theorem group_logs {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) :
    Logs (Ioi 0) (d.lik φ g) (fun u => ∑ i with d.group i = g, dlog φ (d.unit i) 1 u)
      (fun u => ∑ i with d.group i = g, dlog φ (d.unit i) 2 u) (fun u => ∑ i with d.group i = g, dlog φ (d.unit i) 3 u)
      (fun u => ∑ i with d.group i = g, dlog φ (d.unit i) 4 u) := by
  have h := fun i => dlog_unit (hd i) hφ
  refine ⟨isOpen_Ioi, fun u hu => (d.likely hd hφ g).pos u hu, fun u hu => ?_,
    fun u hu => HasDerivAt.fun_sum fun i _ => (h i).two u hu, fun u hu => HasDerivAt.fun_sum fun i _ => (h i).three u hu,
    fun u hu => HasDerivAt.fun_sum fun i _ => (h i).four u hu⟩
  refine (HasDerivAt.fun_sum fun i _ => (h i).one u hu).congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds (show (0 : ℝ) < u from hu)] with v hv
  unfold Inspected.lik
  exact log_prod fun i _ => ((h i).pos v hv).ne'

/-! ## In the log of the frailty -/

/-- The derivatives in `w = log u`, for the lognormal: `u g₁`, `u g₁ + u² g₂`, `u g₁ + 3 u² g₂ + u³ g₃` and
`u g₁ + 7 u² g₂ + 6 u³ g₃ + u⁴ g₄` at `u = exp w`. -/
theorem logs_exp (h : Logs (Ioi 0) L g₁ g₂ g₃ g₄) : Logs univ (fun w => L (exp w)) (fun w => exp w * g₁ (exp w))
    (fun w => exp w * g₁ (exp w) + exp w ^ 2 * g₂ (exp w))
    (fun w => exp w * g₁ (exp w) + 3 * (exp w ^ 2 * g₂ (exp w)) + exp w ^ 3 * g₃ (exp w))
    (fun w => exp w * g₁ (exp w) + 7 * (exp w ^ 2 * g₂ (exp w)) + 6 * (exp w ^ 3 * g₃ (exp w)) +
      exp w ^ 4 * g₄ (exp w)) := by
  have e := fun w => hasDerivAt_exp w
  have p := fun w => (exp_pos w : exp w ∈ Ioi (0 : ℝ))
  have d1 (w : ℝ) := (e w).fun_mul ((h.two (exp w) (p w)).comp w (e w))
  have d2 (w : ℝ) := ((e w).fun_pow 2).fun_mul ((h.three (exp w) (p w)).comp w (e w))
  have d3 (w : ℝ) := ((e w).fun_pow 3).fun_mul ((h.four (exp w) (p w)).comp w (e w))
  refine ⟨isOpen_univ, fun w _ => h.pos (exp w) (p w), fun w _ => ?_, fun w _ => ?_, fun w _ => ?_, fun w _ => ?_⟩
  · exact ((h.one (exp w) (p w)).comp w (e w)).congr_deriv (by ring)
  · exact (d1 w).congr_deriv (by simp only [Function.comp]; ring)
  · exact ((d1 w).fun_add (d2 w)).congr_deriv (by simp only [Function.comp]; push_cast; ring)
  · exact (((d1 w).fun_add ((d2 w).const_mul 3)).fun_add (d3 w)).congr_deriv (by
      simp only [Function.comp]; push_cast; ring)

/-! ## The bounds of a unit's numbers -/

/-- The cumulative hazard of a unit at its first age, 0 for a unit found failed at the first look. -/
noncomputable def first (φ : κ → ℝ) : Unit κ → ℝ
  | .failed y o => exp (level φ y o)
  | .running y o => exp (level φ y o)
  | .between yL oL _ _ => exp (level φ yL oL)
  | .foundFailed _ _ => 0

/-- The hazard between the two looks of a unit inspected, and 0 for the others. -/
noncomputable def gap (φ : κ → ℝ) : Unit κ → ℝ
  | .between yL oL yR oR => exp (level φ yR oR) - exp (level φ yL oL)
  | .foundFailed yR oR => exp (level φ yR oR)
  | _ => 0

/-- 1 for a failure and a unit inspected, 0 for a running unit. -/
def ended : Unit κ → ℝ
  | .running _ _ => 0
  | _ => 1

/-- `κ₁`, …, `κ₄` of the page: the cumulants of a unit's `τ`, which for a failure and a running unit is its
hazard. -/
noncomputable def cum (φ : κ → ℝ) : Unit κ → ℕ → ℝ → ℝ
  | .between yL oL yR oR, 1, u => exp (level φ yL oL) + mean (gap φ (.between yL oL yR oR)) 1 u
  | .foundFailed yR oR, 1, u => mean (gap φ (.foundFailed yR oR)) 1 u
  | .failed y o, 1, _ => exp (level φ y o)
  | .running y o, 1, _ => exp (level φ y o)
  | .between yL oL yR oR, 2, u => cum₂ (gap φ (.between yL oL yR oR)) u
  | .foundFailed yR oR, 2, u => cum₂ (gap φ (.foundFailed yR oR)) u
  | .between yL oL yR oR, 3, u => cum₃ (gap φ (.between yL oL yR oR)) u
  | .foundFailed yR oR, 3, u => cum₃ (gap φ (.foundFailed yR oR)) u
  | .between yL oL yR oR, 4, u => cum₄ (gap φ (.between yL oL yR oR)) u
  | .foundFailed yR oR, 4, u => cum₄ (gap φ (.foundFailed yR oR)) u
  | _, _, _ => 0

/-- The derivatives by the cumulants, as the page has them. -/
lemma dlog_cum (φ : κ → ℝ) (x : Unit κ) (u : ℝ) : dlog φ x 1 u = ended x / u - cum φ x 1 u ∧
    dlog φ x 2 u = -(ended x / u ^ 2) + cum φ x 2 u ∧ dlog φ x 3 u = 2 * ended x / u ^ 3 - cum φ x 3 u ∧
    dlog φ x 4 u = -(6 * ended x / u ^ 4) + cum φ x 4 u := by
  cases x <;> simp [dlog, ended, cum, gap]

/-- **The bounds of the cumulants** in the text after Theorem 19a of `frailty.rst`, with `A` the hazard at the first
age and `Δ` the one between the two looks. -/
theorem cum_bounds {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) {u : ℝ} (hu : 0 < u) :
    let A := first φ x
    let Δ := gap φ x
    (A ≤ cum φ x 1 u ∧ cum φ x 1 u ≤ min (A + Δ) (A + 1 / u)) ∧
    (0 ≤ cum φ x 2 u ∧ cum φ x 2 u ≤ min (1 / u ^ 2) (Δ ^ 2 / 4)) ∧
    |cum φ x 3 u| ≤ min (Δ * cum φ x 2 u) (28 / u ^ 3) ∧
    |cum φ x 4 u| ≤ min (Δ ^ 2 * cum φ x 2 u) (72 / u ^ 4) + 3 * cum φ x 2 u ^ 2 := by
  intro A Δ
  have insp (hΔ : 0 < Δ) (e1 : cum φ x 1 u = A + mean Δ 1 u) (e2 : cum φ x 2 u = cum₂ Δ u)
      (e3 : cum φ x 3 u = cum₃ Δ u) (e4 : cum φ x 4 u = cum₄ Δ u) :
      (A ≤ cum φ x 1 u ∧ cum φ x 1 u ≤ min (A + Δ) (A + 1 / u)) ∧
      (0 ≤ cum φ x 2 u ∧ cum φ x 2 u ≤ min (1 / u ^ 2) (Δ ^ 2 / 4)) ∧
      |cum φ x 3 u| ≤ min (Δ * cum φ x 2 u) (28 / u ^ 3) ∧
      |cum φ x 4 u| ≤ min (Δ ^ 2 * cum φ x 2 u) (72 / u ^ 4) + 3 * cum φ x 2 u ^ 2 := by
    obtain ⟨⟨a1, a2, a3⟩, ⟨b1, b2, b3⟩, ⟨c1, c2⟩, ⟨d1, d2⟩⟩ := cumulant_bounds hΔ hu
    rw [e1, e2, e3, e4]
    refine ⟨⟨by linarith, le_min (by linarith) (by linarith)⟩, ⟨b1, le_min b2 b3⟩, le_min c1 c2, ?_⟩
    rw [← sub_le_iff_le_add]
    exact le_min (by linarith) (by linarith)
  have rest (e0 : Δ = 0) (e1 : cum φ x 1 u = A) (e2 : cum φ x 2 u = 0) (e3 : cum φ x 3 u = 0) (e4 : cum φ x 4 u = 0) :
      (A ≤ cum φ x 1 u ∧ cum φ x 1 u ≤ min (A + Δ) (A + 1 / u)) ∧
      (0 ≤ cum φ x 2 u ∧ cum φ x 2 u ≤ min (1 / u ^ 2) (Δ ^ 2 / 4)) ∧
      |cum φ x 3 u| ≤ min (Δ * cum φ x 2 u) (28 / u ^ 3) ∧
      |cum φ x 4 u| ≤ min (Δ ^ 2 * cum φ x 2 u) (72 / u ^ 4) + 3 * cum φ x 2 u ^ 2 := by
    rw [e0, e1, e2, e3, e4]
    have : 0 < 1 / u := by positivity
    refine ⟨⟨le_rfl, le_min (by linarith) (by linarith)⟩, ⟨le_rfl, le_min (by positivity) (by norm_num)⟩, ?_, ?_⟩
    · rw [abs_zero]; exact le_min (by norm_num) (by positivity)
    · rw [abs_zero]; have := le_min (show (0 : ℝ) ≤ 0 ^ 2 * 0 by norm_num) (show 0 ≤ 72 / u ^ 4 by positivity); linarith
  cases x with
  | failed y o => exact rest rfl rfl rfl rfl rfl
  | running y o => exact rest rfl rfl rfl rfl rfl
  | between yL oL yR oR => exact insp (sub_pos.mpr (exp_lt_exp.mpr (hx φ hφ))) rfl rfl rfl rfl
  | foundFailed yR oR => exact insp (exp_pos _) (by simp [cum, first, A, Δ, gap]) rfl rfl rfl

/-! ## The slope at a variance of 0 -/

/-- **The slope at 0** of the text after Theorem 19a of `frailty.rst`. With `m` the failures and the units
inspected, `E[τ]` and `Var τ` those of an exponential variable of mean 1 between the two hazards of a unit
inspected (`cum φ x 1 1`, `cum φ x 2 1`; for the others the hazard itself, and 0), the second derivative of a
group's likelihood at a frailty of 1 is the likelihood there times `(m - ∑ E[τ]) ^ 2 - m + ∑ Var τ`; and in the
log of the frailty `m - ∑ E[τ]` is added. -/
theorem slope_at_none {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) :
    let m := ∑ i with d.group i = g, ended (d.unit i)
    let e := m - ∑ i with d.group i = g, cum φ (d.unit i) 1 1
    let v := ∑ i with d.group i = g, cum φ (d.unit i) 2 1
    iteratedDeriv 2 (d.lik φ g) 1 = d.lik φ g 1 * (e ^ 2 - m + v) ∧
      iteratedDeriv 2 (fun w => d.lik φ g (exp w)) 0 = d.lik φ g 1 * (e ^ 2 - m + v + e) := by
  intro m e v
  have h := group_logs hd hφ g
  have s1 : ∑ i with d.group i = g, dlog φ (d.unit i) 1 1 = e := by
    simp only [(dlog_cum φ _ 1).1, div_one, Finset.sum_sub_distrib]; rfl
  have s2 : ∑ i with d.group i = g, dlog φ (d.unit i) 2 1 = -m + v := by
    simp only [(dlog_cum φ _ 1).2.1, one_pow, div_one, Finset.sum_add_distrib, Finset.sum_neg_distrib]; rfl
  constructor
  · rw [(h.derivs 1 (mem_Ioi.mpr one_pos)).2.1, s1, s2]; ring
  · rw [((logs_exp h).derivs 0 (mem_univ _)).2.1]
    simp only [exp_zero, one_mul, one_pow]
    rw [s1, s2]; ring

#print axioms fourth_near
#print axioms group_logs
#print axioms logs_exp
#print axioms cum_bounds
#print axioms slope_at_none

end Surpyval.FrailtyTaylorNumbers
