import SurpyvalProofs.GammaBetaGompertzGammaBends
import SurpyvalProofs.GeneralTaylor

/-!
# Theorem 17: many ages of a Gamma at once

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 17. The terms of many running units, or of many units found failed, whose ages are near one another, are taken together by a Taylor sum about one age.
-/

open Real Set Filter Topology MeasureTheory
open scoped Nat ContDiff

namespace Surpyval.GammaBetaGompertzBends

open GammaDirectLaw GammaBetaGompertzHeld GammaBetaGompertzSharper GeneralTaylor

variable {k r x D y : ℝ}

/-- A function whose slope is a smooth function of itself is smooth. -/
lemma smooth_of_slope {A : ℝ → ℝ} (σ : ℝ) (d : ∀ v, HasDerivAt A (A v * (k - exp v + σ * A v)) v) : ContDiff ℝ ∞ A := by
  rw [contDiff_infty]
  intro n
  induction n with
  | zero => exact contDiff_zero.2 (continuous_iff_continuousAt.2 fun v => (d v).continuousAt)
  | succ n ih =>
    rw [Nat.cast_succ, contDiff_succ_iff_deriv]
    refine ⟨fun v => (d v).differentiableAt, by simp, ?_⟩
    rw [show deriv A = fun v => A v * (k - exp v + σ * A v) from funext fun v => (d v).deriv]
    exact ih.mul ((contDiff_const.sub contDiff_exp).add (contDiff_const.mul ih))

/-- The bounds on the derivatives of `A` over the group, for `A' = A (k - e^v + σ A)` with `σ` 1 or -1. -/
lemma group_bound {A : ℝ → ℝ} {σ β : ℝ} (hσ : |σ| = 1) (hA : ∀ v, 0 < A v) (d : ∀ v, HasDerivAt A (A v * (k - exp v + σ * A v)) v) (hb : ∀ v, |v| ≤ D → |k - exp (y + v) + σ * A (y + v)| ≤ β) (j : ℕ) {v : ℝ} (hv : |v| ≤ D) : |iteratedDeriv j (fun v => A (y + v)) v| ≤ orders β (exp y * exp D) (A y * exp (D * β)) j := by
  have cA := smooth_of_slope σ d
  have cs : ContDiff ℝ ∞ (fun v => A (y + v)) := cA.comp (contDiff_const.add contDiff_id)
  have ds : ∀ v, HasDerivAt (fun v => A (y + v)) (A (y + v) * (k - exp (y + v) + σ * A (y + v))) v := fun v => shifted A (d (y + v))
  have ce : ContDiff ℝ ∞ (fun v => -(exp y * exp v)) := (contDiff_const.mul contDiff_exp).neg
  have ch : ContDiff ℝ ∞ (fun v => k + (-(exp y * exp v) + σ * A (y + v))) := contDiff_const.add (ce.add (contDiff_const.mul cs))
  have eh : ∀ v, k + (-(exp y * exp v) + σ * A (y + v)) = k - exp (y + v) + σ * A (y + v) := fun v => by rw [exp_add]; ring
  have g := grows (fun v => hA (y + v)) ds hb hv
  rw [add_zero] at g
  refine orders_bound (h := fun v => k + (-(exp y * exp v) + σ * A (y + v))) cs ch (fun v => (ds v).congr_deriv (by rw [eh])) ?_ ?_ (fun m hm => ?_) j
  · rw [abs_of_pos (hA _)]; exact g
  · rw [eh]; exact hb v hv
  · rw [iteratedDeriv_const_add hm, iteratedDeriv_fun_add (ce.contDiffAt.of_le (mod_cast le_top)) ((contDiff_const.mul cs).contDiffAt.of_le (mod_cast le_top))]
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [show (fun v => -(exp y * exp v)) = fun v => (-exp y) * exp v from funext fun v => by ring, iteratedDeriv_const_mul_field, iteratedDeriv_eq_iterate, iter_deriv_exp, abs_mul, abs_neg, abs_of_pos (exp_pos _), abs_of_pos (exp_pos _)]
      exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (abs_le.1 hv).2) (exp_pos _).le
    · rw [iteratedDeriv_const_mul_field, abs_mul, hσ, one_mul]

/-- The chance of what is known of a unit at `x`: that it is found failed by `x`, or that it still runs. -/
noncomputable def known (found : Bool) (k r x : ℝ) : ℝ := if found then 1 - gammaSurv k r x else gammaSurv k r x

/-- The page's `A` and `β` for either. -/
noncomputable def groupA (found : Bool) (k r x : ℝ) : ℝ := if found then failA k r x else runA k r x
noncomputable def groupB (found : Bool) (k r x D : ℝ) : ℝ := if found then r * x * exp D else max k 1

/-- The log of the chance at the age `x e^v`, as a function of `v`: smooth, and its derivatives from order 1 on are bounded by the page's recursion. -/
lemma known_orders (found : Bool) (hk : 0 < k) (hr : 0 < r) (hx : 0 < x) : ContDiff ℝ ∞ (fun v => log (known found k r (x * exp v))) ∧ ∀ j v, |v| ≤ D → |iteratedDeriv (j + 1) (fun v => log (known found k r (x * exp v))) v| ≤ orders (groupB found k r x D) (r * x * exp D) (groupA found k r x * exp (D * groupB found k r x D)) j := by
  have G := Gamma_pos_of_pos hk
  obtain ⟨e1, -, e3, -⟩ := run_terms hk hr hx
  have z : exp (log (r * x)) = r * x := exp_log (by positivity)
  have at_v : ∀ v, log (r * (x * exp v)) = log (r * x) + v := fun v => by
    rw [show r * (x * exp v) = r * x * exp v by ring, log_mul (by positivity) (exp_pos v).ne', log_exp]
  have up : ∀ v, |v| ≤ D → exp (log (r * x) + v) ≤ r * x * exp D := fun v hv => by
    rw [exp_add, z]; exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (abs_le.1 hv).2) (by positivity)
  cases found with
  | false =>
    have d : ∀ v, HasDerivAt (late k) (late k v * (k - exp v + 1 * late k v)) v := fun v => (late_slope hk v).congr_deriv (by unfold left; ring)
    have form : (fun v => log (known false k r (x * exp v))) = fun v => log (later k (log (r * x) + v)) - log (Gamma k) := funext fun v => by
      change log (gammaSurv k r (x * exp v)) = _
      rw [(gamma_later hk hr (by positivity : 0 < x * exp v)).1, at_v v, log_div (later_pos hk _).ne' G.ne']
    have s : ∀ v, HasDerivAt (fun v => log (known false k r (x * exp v))) (-late k (log (r * x) + v)) v := fun v => by
      rw [form]
      refine (((shifted (later k) (later_slope hk (log (r * x) + v))).log (later_pos hk _).ne').sub_const _).congr_deriv ?_
      unfold late; ring
    have ds : deriv (fun v => log (known false k r (x * exp v))) = -(fun v => late k (log (r * x) + v)) := funext fun v => (s v).deriv
    have cs : ContDiff ℝ ∞ (fun v => late k (log (r * x) + v)) := (smooth_of_slope 1 d).comp (contDiff_const.add contDiff_id)
    refine ⟨contDiff_infty_iff_deriv.2 ⟨fun v => (s v).differentiableAt, by rw [ds]; exact cs.neg⟩, fun j v hv => ?_⟩
    rw [iteratedDeriv_succ', ds, iteratedDeriv_neg, abs_neg]
    have := group_bound (k := k) (y := log (r * x)) (β := max k 1) (abs_one) (late_pos hk) d (fun v _ => by
      have a := left_le hk (log (r * x) + v)
      have b := left_pos hk (log (r * x) + v)
      rw [show k - exp (log (r * x) + v) + 1 * late k (log (r * x) + v) = left k (log (r * x) + v) by unfold left; ring, abs_of_pos b]; exact a) j hv
    rw [z, ← e1] at this; exact this
  | true =>
    have d : ∀ v, HasDerivAt (soon k) (soon k v * (k - exp v + (-1) * soon k v)) v := fun v => (soon_slope hk v).congr_deriv (by unfold gone; ring)
    have form : (fun v => log (known true k r (x * exp v))) = fun v => log (sooner k (log (r * x) + v)) - log (Gamma k) := funext fun v => by
      change log (1 - gammaSurv k r (x * exp v)) = _
      rw [(gamma_later hk hr (by positivity : 0 < x * exp v)).2.2, at_v v, log_div (sooner_pos hk _).ne' G.ne']
    have s : ∀ v, HasDerivAt (fun v => log (known true k r (x * exp v))) (soon k (log (r * x) + v)) v := fun v => by
      rw [form]
      exact ((shifted (sooner k) (sooner_slope hk (log (r * x) + v))).log (sooner_pos hk _).ne').sub_const _
    have ds : deriv (fun v => log (known true k r (x * exp v))) = (fun v => soon k (log (r * x) + v)) := funext fun v => (s v).deriv
    have cs : ContDiff ℝ ∞ (fun v => soon k (log (r * x) + v)) := (smooth_of_slope (-1) d).comp (contDiff_const.add contDiff_id)
    refine ⟨contDiff_infty_iff_deriv.2 ⟨fun v => (s v).differentiableAt, by rw [ds]; exact cs⟩, fun j v hv => ?_⟩
    rw [iteratedDeriv_succ', ds]
    have := group_bound (k := k) (y := log (r * x)) (β := r * x * exp D) (by simp : |(-1 : ℝ)| = 1) (soon_pos hk) d (fun v hv => by
      obtain ⟨a, b⟩ := gone_between hk (log (r * x) + v)
      rw [show k - exp (log (r * x) + v) + (-1) * soon k (log (r * x) + v) = -gone k (log (r * x) + v) by unfold gone; ring, abs_neg, abs_of_pos a]; exact b.trans (up v hv)) j hv
    rw [z, ← e3] at this; exact this

/-- **Theorem 17** of gamma_beta_gompertz.rst. Running units (`found = false`), or units found failed (`found = true`), of one Gamma, with the counts `n i` and the ages `x i`; `m` is the age they are taken about, and `log (x i) - log m` is at most `D` in size. The sum of their terms, and that of the slopes of their terms in the log of the rate, are the page's Taylor sums, up to the page's bounds. -/
theorem gamma_many_ages (found : Bool) (hk : 0 < k) (hr : 0 < r) {m : ℝ} (hm : 0 < m) {ι : Type*} (s : Finset ι) (n x : ι → ℝ) (hn : ∀ i ∈ s, 0 ≤ n i) (hx : ∀ i ∈ s, 0 < x i) (hd : ∀ i ∈ s, |log (x i) - log m| ≤ D) :
    let l := fun v => log (known found k r (m * exp v))
    let T := orders (groupB found k r m D) (r * m * exp D) (groupA found k r m * exp (D * groupB found k r m D))
    |∑ i ∈ s, n i * log (known found k r (x i)) - ∑ j ∈ Finset.range 9, iteratedDeriv j l 0 / j ! * ∑ i ∈ s, n i * (log (x i) - log m) ^ j| ≤ T 8 * (∑ i ∈ s, n i * |log (x i) - log m| ^ 9) / 9 ! ∧
    ∃ slope, HasDerivAt (fun e => ∑ i ∈ s, n i * log (known found k (r * exp e) (x i))) slope 0 ∧
      |slope - ∑ j ∈ Finset.range 9, iteratedDeriv (j + 1) l 0 / j ! * ∑ i ∈ s, n i * (log (x i) - log m) ^ j| ≤ 2 * T 8 * (∑ i ∈ s, n i * |log (x i) - log m| ^ 8) / 8 ! := by
  intro l T
  obtain ⟨c, b⟩ := known_orders (D := D) found hk hr hm
  obtain ⟨a1, a2⟩ := taylor_many c 7 (fun v hv => b 8 v hv) s n (fun i => log (x i) - log m) hn hd
  have back : ∀ i ∈ s, m * exp (log (x i) - log m) = x i := fun i hi => by
    rw [exp_sub, exp_log (hx i hi), exp_log hm]; field_simp
  refine ⟨?_, ∑ i ∈ s, n i * deriv l (log (x i) - log m), ?_, a2⟩
  · have e : ∑ i ∈ s, n i * log (known found k r (x i)) = ∑ i ∈ s, n i * log (known found k r (m * exp (log (x i) - log m))) := Finset.sum_congr rfl fun i hi => by rw [back i hi]
    rw [e]; exact a1
  · refine HasDerivAt.fun_sum fun i hi => HasDerivAt.const_mul _ ?_
    have q := shifted l (c := log (x i) - log m) (v := 0) (f' := deriv l (log (x i) - log m)) (by rw [add_zero]; exact ((contDiff_infty_iff_deriv.1 c).1 _).hasDerivAt)
    refine q.congr_of_eventuallyEq (Eventually.of_forall fun e => ?_)
    change log (known found k (r * exp e) (x i)) = log (known found k r (m * exp (log (x i) - log m + e)))
    rw [exp_add, ← mul_assoc, back i hi]
    have p := hx i hi
    have w : gammaSurv k (r * exp e) (x i) = gammaSurv k r (x i * exp e) := by
      rw [(gamma_later hk (by positivity : 0 < r * exp e) p).1, (gamma_later hk hr (by positivity : 0 < x i * exp e)).1, show r * exp e * x i = r * (x i * exp e) by ring]
    unfold known; rw [w]

end Surpyval.GammaBetaGompertzBends

#print axioms Surpyval.GammaBetaGompertzBends.gamma_many_ages
