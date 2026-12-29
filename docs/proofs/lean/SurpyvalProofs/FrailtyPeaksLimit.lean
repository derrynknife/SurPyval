import SurpyvalProofs.FrailtyConcave
import SurpyvalProofs.FrailtyTrapezoid

/-!
# Shared frailty: many failures with nearly one rate

The limit in the proof of Theorem 14 of `docs/proofs/frailty.rst`: what a group adds when the variance of the frailty
goes to 0 as its failures grow in number.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyCeiling Surpyval.FrailtyConcave

namespace Surpyval.FrailtyPeaksLimit

/-- What the proof uses of a law at `θ = 1 / ν`: next to its lowest value `q₀`, at 0, `q` is as `w² / 2`, and it is
large enough away from it. -/
structure Flat (r q : ℝ → ℝ) (q₀ : ℝ) : Prop where
  cr : Continuous r
  cq : Continuous q
  small : ∀ w, |r w| ≤ |w| / 2
  near : ∀ w, |w| ≤ 1 → |q w - q₀ - w ^ 2 / 2| ≤ |w| ^ 3
  far : ∀ w, w ^ 2 / (2 * (1 + |w|)) ≤ q w - q₀

lemma exp_near {w : ℝ} (h : |w| ≤ 1) : |exp w - w - 1 - w ^ 2 / 2| ≤ |w| ^ 3 := by
  have := Real.exp_bound h (n := 3) (by norm_num)
  norm_num [Finset.sum_range_succ, Nat.factorial] at this
  have e : exp w - w - 1 - w ^ 2 / 2 = exp w - (1 + w + w ^ 2 / 2) := by ring
  rw [e]
  have : 0 ≤ |w| ^ 3 := by positivity
  linarith

/-- `exp w - 1 - w ≥ w² / (2 (1 + |w|))`. -/
lemma exp_far (w : ℝ) : w ^ 2 / (2 * (1 + |w|)) ≤ exp w - w - 1 := by
  rcases le_or_gt 0 w with h | h
  · have h1 := quadratic_le_exp_of_nonneg h
    have h2 : w ^ 2 / (2 * (1 + |w|)) ≤ w ^ 2 / 2 := by
      apply div_le_div_of_nonneg_left (sq_nonneg w) two_pos
      linarith [abs_nonneg w]
    linarith
  · rw [abs_of_neg h, div_le_iff₀ (by linarith)]
    -- with `a = -w`: `exp (-a) ≥ 1 / (1 + a + a² ...)`; the difference falls to 0 at `a = 0`
    obtain ⟨a, ha⟩ : ∃ a, a = -w := ⟨_, rfl⟩
    have a0 : 0 < a := by linarith
    have hw : w = -a := by linarith
    rw [hw]
    have e1 : 0 < exp (-a) := exp_pos _
    -- `f a = (a - 1 + exp (-a)) 2 (1 + a) - a²` rises from 0
    have mono : MonotoneOn (fun a : ℝ => (exp (-a) + a - 1) * (2 * (1 + a)) - a ^ 2) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (by fun_prop) (by fun_prop) fun x hx => ?_
      rw [interior_Ici] at hx
      have d : HasDerivAt (fun a : ℝ => (exp (-a) + a - 1) * (2 * (1 + a)) - a ^ 2)
          (2 * x * (1 - exp (-x))) x := by
        have d1 : HasDerivAt (fun a : ℝ => exp (-a) + a - 1) (exp (-x) * -1 + 1) x :=
          (((hasDerivAt_id' x).fun_neg.exp).fun_add (hasDerivAt_id' x)).sub_const 1
        have d2 : HasDerivAt (fun a : ℝ => 2 * (1 + a)) (2 * 1) x := ((hasDerivAt_id' x).const_add 1).const_mul 2
        refine ((d1.fun_mul d2).fun_sub (hasDerivAt_pow 2 x)).congr_deriv ?_
        push_cast; ring
      rw [d.deriv]
      have : exp (-x) ≤ 1 := exp_le_one_iff.mpr (by linarith [show 0 < x from hx])
      have hx : (0 : ℝ) < x := hx
      have : 0 ≤ 1 - exp (-x) := by linarith
      positivity
    have := mono (show (0 : ℝ) ∈ Ici 0 by simp) (show a ∈ Ici 0 from a0.le) a0.le
    simp only [neg_zero, exp_zero] at this
    nlinarith

lemma flat_gamma : Flat (fun _ => 0) (fun w => exp w - w) 1 :=
  ⟨continuous_const, by fun_prop, fun w => by rw [abs_zero]; positivity, fun w h => exp_near h, exp_far⟩

lemma flat_lognormal : Flat (fun _ => 0) (fun w => w ^ 2 / 2) 0 :=
  ⟨continuous_const, by fun_prop, fun w => by rw [abs_zero]; positivity,
    fun w _ => by rw [sub_zero, sub_self, abs_zero]; positivity,
    fun w => by
      rw [sub_zero]
      exact div_le_div_of_nonneg_left (sq_nonneg w) two_pos (by linarith [abs_nonneg w])⟩

lemma flat_invGauss : Flat (fun w => -w / 2) (fun w => cosh w - 1) 0 := by
  refine ⟨by fun_prop, by fun_prop, fun w => by rw [abs_div, abs_neg, abs_two], fun w h => ?_, fun w => ?_⟩
  · have h1 := abs_le.mp (exp_near h)
    have h2 := abs_le.mp (exp_near (w := -w) (by rwa [abs_neg]))
    rw [abs_neg] at h2
    rw [cosh_eq, abs_le]
    constructor <;> nlinarith [h1.1, h1.2, h2.1, h2.2]
  · have h1 := exp_far w
    have h2 := exp_far (-w)
    rw [abs_neg, neg_sq] at h2
    rw [cosh_eq]; linarith

/-- As `e → 0`, `(q (√e y) - q₀) / e → y² / 2`, where `y` may move. -/
lemma Flat.limit {r q : ℝ → ℝ} {q₀ : ℝ} (h : Flat r q q₀) {y : ℝ → ℝ} {y₀ : ℝ} (hy : Tendsto y (𝓝[>] 0) (𝓝 y₀)) :
    Tendsto (fun e => (q (√e * y e) - q₀) / e) (𝓝[>] 0) (𝓝 (y₀ ^ 2 / 2)) := by
  have hs : Tendsto (fun e : ℝ => √e) (𝓝[>] 0) (𝓝 0) := by
    have := (continuous_sqrt.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
    rwa [sqrt_zero] at this
  have h0 : Tendsto (fun e => √e * y e) (𝓝[>] 0) (𝓝 0) := by simpa using hs.mul hy
  have hb : Tendsto (fun e => √e * |y e| ^ 3) (𝓝[>] 0) (𝓝 0) := by simpa using hs.mul (hy.abs.pow 3)
  have h2 : Tendsto (fun e => (q (√e * y e) - q₀) / e - y e ^ 2 / 2) (𝓝[>] 0) (𝓝 0) := by
    refine squeeze_zero_norm' ?_ hb
    have ev : ∀ᶠ e in 𝓝[>] (0 : ℝ), |√e * y e| < 1 := by
      have := h0.abs; rw [abs_zero] at this
      exact this.eventually (gt_mem_nhds one_pos)
    filter_upwards [ev, self_mem_nhdsWithin] with e he e0
    have e0 : 0 < e := e0
    have k := h.near _ he.le
    have sq : √e ^ 2 = e := sq_sqrt e0.le
    have e1 : (q (√e * y e) - q₀) / e - y e ^ 2 / 2 = (q (√e * y e) - q₀ - (√e * y e) ^ 2 / 2) / e := by
      rw [mul_pow, sq]; field_simp
    have e2 : √e * |y e| ^ 3 * e = |√e * y e| ^ 3 := by
      rw [abs_mul, abs_of_nonneg (sqrt_nonneg e), mul_pow]
      calc √e * |y e| ^ 3 * e = √e * |y e| ^ 3 * √e ^ 2 := by rw [sq]
        _ = _ := by ring
    rw [e1, norm_eq_abs, abs_div, abs_of_pos e0, div_le_iff₀ e0, e2]
    exact k
  have := h2.add ((hy.pow 2).div_const 2)
  simpa using this

/-! ## The law of the log frailty, over the root of `e` -/

/-- The density of `w / √e` at the variance `e s`, but for a constant. -/
noncomputable def dens (r q : ℝ → ℝ) (q₀ s e x : ℝ) : ℝ := exp (r (√e * x)) * exp (-((q (√e * x) - q₀) / (e * s)))

lemma dens_pos (r q : ℝ → ℝ) (q₀ s e x : ℝ) : 0 < dens r q q₀ s e x := mul_pos (exp_pos _) (exp_pos _)

variable {r q : ℝ → ℝ} {q₀ : ℝ}

lemma dens_limit (h : Flat r q q₀) {s : ℝ} (x : ℝ) :
    Tendsto (fun e => dens r q q₀ s e x) (𝓝[>] 0) (𝓝 (exp (-(x ^ 2 / 2 / s)))) := by
  have hs : Tendsto (fun e : ℝ => √e * x) (𝓝[>] 0) (𝓝 0) := by
    have := (continuous_sqrt.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
    rw [sqrt_zero] at this
    simpa using this.mul_const x
  have r0 : r 0 = 0 := by have := h.small 0; simpa using this
  have h1 : Tendsto (fun e => exp (r (√e * x))) (𝓝[>] 0) (𝓝 1) := by
    have := ((h.cr.tendsto 0).comp hs).rexp
    rwa [r0, exp_zero] at this
  have h2 : Tendsto (fun e => exp (-((q (√e * x) - q₀) / (e * s)))) (𝓝[>] 0) (𝓝 (exp (-(x ^ 2 / 2 / s)))) := by
    have := ((h.limit (tendsto_const_nhds (x := x))).div_const s).neg.rexp
    simpa only [div_div] using this
  have := h1.mul h2
  rwa [one_mul] at this

/-- One function above all the densities, for small `e`. -/
lemma dens_le (h : Flat r q q₀) {s : ℝ} (hs : 0 < s) :
    ∀ᶠ e in 𝓝[>] (0 : ℝ), ∀ x, dens r q q₀ s e x ≤ exp (1 / (2 * s)) * exp (-(1 / (4 * s) * |x|)) := by
  have ev : ∀ᶠ e in 𝓝[>] (0 : ℝ), √e < min 1 (1 / (2 * s)) := by
    have := (continuous_sqrt.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
    rw [sqrt_zero] at this
    exact this.eventually (gt_mem_nhds (by positivity))
  filter_upwards [ev, self_mem_nhdsWithin] with e he e0 x
  have e0 : 0 < e := e0
  have s0 : 0 < √e := sqrt_pos.mpr e0
  have sq : √e ^ 2 = e := sq_sqrt e0.le
  have he1 : √e < 1 := he.trans_le (min_le_left _ _)
  have he2 : √e < 1 / (2 * s) := he.trans_le (min_le_right _ _)
  unfold dens
  rw [← exp_add, ← exp_add]
  refine exp_le_exp.mpr ?_
  have a1 : r (√e * x) ≤ 1 / (4 * s) * |x| := by
    refine (le_abs_self _).trans ((h.small _).trans ?_)
    rw [abs_mul, abs_of_pos s0]
    have := mul_le_mul_of_nonneg_right he2.le (abs_nonneg x)
    calc √e * |x| / 2 ≤ 1 / (2 * s) * |x| / 2 := by linarith
      _ = _ := by field_simp; ring
  have a2 : (|x| - 1) / (2 * s) ≤ (q (√e * x) - q₀) / (e * s) := by
    have f := h.far (√e * x)
    rw [mul_pow, sq, abs_mul, abs_of_pos s0] at f
    have g : e * ((|x| - 1) / 2) ≤ e * x ^ 2 / (2 * (1 + √e * |x|)) := by
      rw [le_div_iff₀ (by positivity)]
      have h1 : √e * |x| ≤ |x| := mul_le_of_le_one_left (abs_nonneg x) he1.le
      have h2 : x ^ 2 = |x| ^ 2 := (sq_abs x).symm
      have h3 : (|x| - 1) * (1 + √e * |x|) ≤ x ^ 2 := by
        rw [h2]
        rcases le_or_gt 1 |x| with h4 | h4
        · nlinarith
        · nlinarith [mul_nonneg s0.le (abs_nonneg x), sq_nonneg |x|, mul_nonneg (sub_nonneg.mpr h4.le) (mul_nonneg s0.le (abs_nonneg x))]
      nlinarith
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [g.trans f]
  have e3 : (|x| - 1) / (2 * s) = 1 / (4 * s) * |x| + 1 / (4 * s) * |x| - 1 / (2 * s) := by field_simp; ring
  linarith

lemma dom_integrable {s : ℝ} (hs : 0 < s) :
    Integrable fun x : ℝ => exp (1 / (2 * s)) * exp (-(1 / (4 * s) * |x|)) := by
  refine Integrable.const_mul ?_ _
  exact FrailtyTrapezoid.integrable_exp_abs (by positivity)

/-- The means over the law, but for the constant, tend to those over the normal law with the variance `s`. -/
lemma mean_limit (h : Flat r q q₀) {s : ℝ} (hs : 0 < s) {L : ℝ → ℝ → ℝ} {L₀ : ℝ → ℝ}
    (hm : ∀ᶠ e in 𝓝[>] (0 : ℝ), Continuous (L e)) (h0 : ∀ᶠ e in 𝓝[>] (0 : ℝ), ∀ x, 0 ≤ L e x ∧ L e x ≤ 1)
    (hl : ∀ x, Tendsto (fun e => L e x) (𝓝[>] 0) (𝓝 (L₀ x))) :
    Tendsto (fun e => ∫ x, dens r q q₀ s e x * L e x) (𝓝[>] 0) (𝓝 (∫ x, exp (-(x ^ 2 / 2 / s)) * L₀ x)) := by
  refine tendsto_integral_filter_of_dominated_convergence _ ?_ ?_ (dom_integrable hs)
    (ae_of_all _ fun x => (dens_limit h x).mul (hl x))
  · filter_upwards [hm] with e he
    have c1 := h.cr
    have c2 := h.cq
    unfold dens
    exact Continuous.aestronglyMeasurable (by fun_prop)
  · filter_upwards [h0, dens_le h hs] with e he hd
    refine ae_of_all _ fun x => ?_
    rw [norm_of_nonneg (mul_nonneg (dens_pos ..).le (he x).1)]
    exact (mul_le_of_le_one_right (dens_pos ..).le (he x).2).trans (hd x)

/-! ## The integral of the limit -/

lemma gauss_both {a s : ℝ} (ha : 0 < a) (hs : 0 < s) (c : ℝ) :
    (∫ x, exp (-(x ^ 2 / 2 / s)) * exp (-((x - c) ^ 2 / 2 / a))) / ∫ x, exp (-(x ^ 2 / 2 / s)) * 1 =
      √(a / (a + s)) * exp (-(c ^ 2 / (2 * (a + s)))) := by
  have e1 : ∫ x, exp (-(x ^ 2 / 2 / s)) * 1 = √(π / (1 / (2 * s))) := by
    rw [← integral_gaussian]; congr 1; ext x; rw [mul_one]; congr 1; field_simp
  have e2 : ∫ x, exp (-(x ^ 2 / 2 / s)) * exp (-((x - c) ^ 2 / 2 / a)) =
      exp (-(c ^ 2 / (2 * (a + s)))) * √(π / ((a + s) / (2 * a * s))) := by
    rw [← integral_gaussian, ← integral_const_mul,
      ← integral_sub_right_eq_self (fun x => exp (-(c ^ 2 / (2 * (a + s)))) * exp (-((a + s) / (2 * a * s)) * x ^ 2))
        (c * s / (a + s))]
    congr 1; ext x
    rw [← exp_add, ← exp_add]; congr 1; field_simp; ring
  rw [e1, e2, mul_div_assoc, ← sqrt_div (by positivity), mul_comm]
  congr 2
  field_simp

/-! ## What a group adds -/

/-- The limit of what a group adds, for a law of the three. With `e → 0` let the failures be `D ≈ 1 / (e a)` and
`log (D / T) ≈ τ √e`. At the log rate `√e m` and the variance `e s` the group adds, but for a number that depends on
neither, `-log ((a + s) / a) / 2 - (m - τ)² / (2 (a + s))` in the limit. -/
theorem group_limit {law : ℝ → Measure ℝ} {A : ℝ → ℝ} (hM : Mixes law A r q) (hf : Flat r q q₀) {a s τ : ℝ}
    (ha : 0 < a) (hs : 0 < s) {D : ℝ → ℕ} {T : ℝ → ℝ} (hD : ∀ᶠ e in 𝓝[>] (0 : ℝ), 0 < D e)
    (hT : ∀ᶠ e in 𝓝[>] (0 : ℝ), 0 < T e) (hDe : Tendsto (fun e => e * D e) (𝓝[>] 0) (𝓝 (1 / a)))
    (hτ : Tendsto (fun e => log (D e / T e) / √e) (𝓝[>] 0) (𝓝 τ)) (m : ℝ) :
    Tendsto (fun e => D e * (√e * m) + psi (law (e * s)) (D e) (T e * exp (√e * m)) -
      (D e * log (D e / T e) - D e)) (𝓝[>] 0) (𝓝 (1 / 2 * log (a / (a + s)) - (m - τ) ^ 2 / (2 * (a + s)))) := by
  obtain ⟨L, hL⟩ : ∃ L : ℝ → ℝ → ℝ, ∀ e x, L e x =
      exp (-(D e * (exp (√e * (x + m - log (D e / T e) / √e)) - √e * (x + m - log (D e / T e) / √e) - 1))) :=
    ⟨_, fun _ _ => rfl⟩
  have l1 : ∀ x, Tendsto (fun e => L e x) (𝓝[>] 0) (𝓝 (exp (-((x - (τ - m)) ^ 2 / 2 / a)))) := by
    intro x
    have hy : Tendsto (fun e => x + m - log (D e / T e) / √e) (𝓝[>] 0) (𝓝 (x + m - τ)) := tendsto_const_nhds.sub hτ
    have k := (hDe.mul (flat_gamma.limit hy)).neg.rexp
    have e1 : exp (-(1 / a * ((x + m - τ) ^ 2 / 2))) = exp (-((x - (τ - m)) ^ 2 / 2 / a)) := by
      congr 1; field_simp; ring
    rw [e1] at k
    refine k.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with e e0
    have e0 : (0 : ℝ) < e := e0
    rw [hL]; congr 2; field_simp
  have b : ∀ᶠ e in 𝓝[>] (0 : ℝ), ∀ x, 0 ≤ L e x ∧ L e x ≤ 1 := Eventually.of_forall fun e x => by
    rw [hL]
    refine ⟨(exp_pos _).le, exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg (Nat.cast_nonneg _) ?_))⟩
    linarith [add_one_le_exp (√e * (x + m - log (D e / T e) / √e))]
  have cL (e) : Continuous (L e) := by
    have : L e = fun x => _ := funext (hL e)
    rw [this]; fun_prop
  have n1 := mean_limit hf hs (Eventually.of_forall cL) b l1
  have n2 := mean_limit hf hs (L := fun _ _ => 1) (L₀ := fun _ => 1) (Eventually.of_forall fun _ => continuous_const)
    (Eventually.of_forall fun _ _ => ⟨zero_le_one, le_rfl⟩) fun _ => tendsto_const_nhds
  have p2 : 0 < ∫ x, exp (-(x ^ 2 / 2 / s)) * 1 := by
    have : ∫ x, exp (-(x ^ 2 / 2 / s)) * 1 = √(π / (1 / (2 * s))) := by
      rw [← integral_gaussian]; congr 1; ext x; rw [mul_one]; congr 1; field_simp
    rw [this]; positivity
  have n3 := (n1.div n2 p2.ne')
  rw [gauss_both ha hs] at n3
  have pos : 0 < √(a / (a + s)) * exp (-((τ - m) ^ 2 / (2 * (a + s)))) := by positivity
  have n4 := n3.log pos.ne'
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, log_sqrt (by positivity)] at n4
  have e4 : log (a / (a + s)) / 2 + -((τ - m) ^ 2 / (2 * (a + s))) = 1 / 2 * log (a / (a + s)) - (m - τ) ^ 2 / (2 * (a + s)) := by
    ring
  rw [e4] at n4
  refine n4.congr' ?_
  filter_upwards [hD, hT, self_mem_nhdsWithin] with e hDp hTp e0
  have e0 : (0 : ℝ) < e := e0
  have s0 : 0 < √e := sqrt_pos.mpr e0
  have hDp : (0 : ℝ) < D e := by exact_mod_cast hDp
  obtain ⟨ν, hν⟩ : ∃ ν, ν = 1 / (e * s) := ⟨_, rfl⟩
  have ν0 : 0 < ν := by rw [hν]; positivity
  have ev : e * s = 1 / ν := by rw [hν, one_div_one_div]
  obtain ⟨H, hH⟩ : ∃ H, H = T e * exp (√e * m) := ⟨_, rfl⟩
  have H0 : 0 < H := by rw [hH]; positivity
  -- over `w = √e x`
  have change (g : ℝ → ℝ) : ∫ w, g w = √e * ∫ x, g (√e * x) := by
    rw [Measure.integral_comp_mul_left, abs_of_pos (inv_pos.mpr s0), smul_eq_mul, ← mul_assoc, mul_inv_cancel₀ s0.ne', one_mul]
  have := (hM.frailty (1 / ν) (by positivity)).prob
  have one : Likely fun _ => 1 := ⟨measurable_const, fun _ _ => one_pos, 1, fun _ _ => le_rfl⟩
  have E1 := hM.log_mean one ν0
  have E2 := hM.log_mean (likely_exact (D e) H0) ν0
  simp only [integral_const, probReal_univ, smul_eq_mul, mul_one, log_one] at E1
  have dd (x : ℝ) : exp (-(ν * q (√e * x))) = exp (-(ν * q₀)) * exp (-((q (√e * x) - q₀) / (e * s))) := by
    rw [← exp_add]; congr 1; rw [hν]; field_simp; ring
  have i1 : FrailtyCeiling.inner r q (fun _ => 1) ν = √e * exp (-(ν * q₀)) * ∫ x, dens r q q₀ s e x * 1 := by
    have pt (x : ℝ) : 1 * exp (r (√e * x)) * exp (-(ν * q (√e * x))) = exp (-(ν * q₀)) * (dens r q q₀ s e x * 1) := by
      unfold dens; rw [dd]; ring
    unfold FrailtyCeiling.inner
    rw [change]
    simp only [pt]
    rw [integral_const_mul, mul_assoc]
  have i2 : FrailtyCeiling.inner r q (fun u => u ^ (D e) * exp (-(u * H))) ν =
      √e * exp (-(ν * q₀)) * (exp (D e * log (D e / T e) - D e - D e * (√e * m)) * ∫ x, dens r q q₀ s e x * L e x) := by
    have big (x : ℝ) : exp (√e * x) ^ (D e) * exp (-(exp (√e * x) * H)) =
        exp (D e * log (D e / T e) - D e - D e * (√e * m)) * L e x := by
      have y : √e * (x + m - log (D e / T e) / √e) = √e * x + √e * m - log (D e / T e) := by field_simp
      have z : D e * exp (√e * x + √e * m - log (D e / T e)) = exp (√e * x) * H := by
        rw [exp_sub, exp_add, exp_log (by positivity), hH]; field_simp
      rw [hL, y, ← exp_natCast_mul, ← exp_add, ← exp_add, mul_sub, mul_sub, z]
      congr 1; ring
    have pt (x : ℝ) : exp (√e * x) ^ (D e) * exp (-(exp (√e * x) * H)) * exp (r (√e * x)) * exp (-(ν * q (√e * x))) =
        exp (-(ν * q₀)) * (exp (D e * log (D e / T e) - D e - D e * (√e * m)) * (dens r q q₀ s e x * L e x)) := by
      rw [big, dd]; unfold dens; ring
    unfold FrailtyCeiling.inner
    rw [change]
    simp only [pt]
    rw [integral_const_mul, integral_const_mul, mul_assoc]
  have posL : 0 < ∫ x, dens r q q₀ s e x * L e x := by
    have := hM.inner_pos (likely_exact (D e) H0) ν0
    rw [i2, ← mul_assoc] at this
    exact (mul_pos_iff_of_pos_left (by positivity)).mp this
  have pos1 : 0 < ∫ x, dens r q q₀ s e x * 1 := by
    have := hM.inner_pos one ν0
    rw [i1] at this
    exact (mul_pos_iff_of_pos_left (by positivity)).mp this
  have cp : 0 < √e * exp (-(ν * q₀)) := by positivity
  rw [i1, log_mul cp.ne' pos1.ne'] at E1
  rw [i2, log_mul cp.ne' (mul_pos (exp_pos _) posL).ne', log_mul (exp_pos _).ne' posL.ne', log_exp] at E2
  simp only [Pi.div_apply]
  rw [log_div posL.ne' pos1.ne', ← hH, psi, mass, ev, E2]
  linarith

end Surpyval.FrailtyPeaksLimit
