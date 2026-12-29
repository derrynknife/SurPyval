import SurpyvalProofs.MultistateIllness

/-!
# Healthy, ill and dead without recovery: a ceiling over a box of finite values

Theorem 15 of `docs/proofs/multistate.rst`. The middle of the box is `(lc, mc, pc)`, its half widths `r1`, `r2` and `r3`. The slopes
of the log-likelihood at the middle are those that Lean finds (`HasDerivAt`), and the sizes of the second derivatives in the
box are any numbers that are at least as large; `illness_box_sizes` has those that SurPyval uses.
-/

open Real Set Filter Topology MeasureTheory
open Surpyval.MultistateWindows

namespace Surpyval.MultistateIllness

/-! ## Derivatives under the integral -/

/-- `∫_0^t h(u) e^{-lam u - mu (t - u)} du`. -/
noncomputable def gw (h : ℝ → ℝ) (lam mu t : ℝ) : ℝ := ∫ u in (0 : ℝ)..t, h u * exp (-(lam * u) - mu * (t - u))

/-- The slopes of `g`: `g_lam`, `g_mu`, and the second ones. -/
noncomputable def gl (lam mu t : ℝ) : ℝ := -gw (fun u => u) lam mu t
noncomputable def gm (lam mu t : ℝ) : ℝ := -gw (fun u => t - u) lam mu t
noncomputable def gll (lam mu t : ℝ) : ℝ := gw (fun u => u ^ 2) lam mu t
noncomputable def gmm (lam mu t : ℝ) : ℝ := gw (fun u => (t - u) ^ 2) lam mu t
noncomputable def glm (lam mu t : ℝ) : ℝ := gw (fun u => u * (t - u)) lam mu t

/-- Along a line in the exponent. -/
lemma hasDerivAt_line {w a b : ℝ → ℝ} (hw : Continuous w) (ha : Continuous a) (hb : Continuous b) (t s : ℝ) :
    HasDerivAt (fun s : ℝ => ∫ u in (0 : ℝ)..t, w u * exp (a u + s * b u))
      (∫ u in (0 : ℝ)..t, w u * b u * exp (a u + s * b u)) s := by
  have h := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := 0) (b := t)
    (F := fun s u : ℝ => w u * exp (a u + s * b u)) (F' := fun s u : ℝ => w u * b u * exp (a u + s * b u)) (x₀ := s)
    (s := Metric.ball s 1) (bound := fun u : ℝ => |w u * b u| * exp (a u + (|s| + 1) * |b u|)) (Metric.ball_mem_nhds s one_pos)
    (Eventually.of_forall fun k => (by fun_prop : Continuous fun u : ℝ => w u * exp (a u + k * b u)).aestronglyMeasurable)
    ((by fun_prop : Continuous fun u : ℝ => w u * exp (a u + s * b u)).intervalIntegrable _ _)
    (by fun_prop : Continuous fun u : ℝ => w u * b u * exp (a u + s * b u)).aestronglyMeasurable
    (Eventually.of_forall fun u _ k hk => ?_)
    ((by fun_prop : Continuous fun u : ℝ => |w u * b u| * exp (a u + (|s| + 1) * |b u|)).intervalIntegrable _ _)
    (Eventually.of_forall fun u _ k _ => ?_)
  · exact h.2
  · rw [norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_exp]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr (add_le_add le_rfl ?_)) (abs_nonneg _)
    have hk' : |k| ≤ |s| + 1 := by
      have : |k - s| < 1 := by simpa [Real.dist_eq] using hk
      calc |k| = |s + (k - s)| := by ring_nf
        _ ≤ |s| + |k - s| := abs_add_le _ _
        _ ≤ _ := by linarith
    calc k * b u ≤ |k * b u| := le_abs_self _
      _ = |k| * |b u| := abs_mul _ _
      _ ≤ _ := by gcongr
  · have h1 : HasDerivAt (fun k : ℝ => a u + k * b u) (b u) k := by simpa using ((hasDerivAt_id k).mul_const (b u)).const_add (a u)
    exact (h1.exp.const_mul (w u)).congr_deriv (by ring)

/-- The same for the integrals `gw`, along `(lam + s dl, mu + s dm)`. -/
lemma hasDerivAt_gw {h : ℝ → ℝ} (hh : Continuous h) (lam mu dl dm t s : ℝ) :
    HasDerivAt (fun s : ℝ => gw h (lam + s * dl) (mu + s * dm) t)
      (-(dl * gw (fun u => h u * u) (lam + s * dl) (mu + s * dm) t
        + dm * gw (fun u => h u * (t - u)) (lam + s * dl) (mu + s * dm) t)) s := by
  have h1 := hasDerivAt_line hh (by fun_prop : Continuous fun u : ℝ => -(lam * u) - mu * (t - u))
    (by fun_prop : Continuous fun u : ℝ => -(dl * u) - dm * (t - u)) t s
  have e : ∀ s : ℝ, gw h (lam + s * dl) (mu + s * dm) t
      = ∫ u in (0 : ℝ)..t, h u * exp ((-(lam * u) - mu * (t - u)) + s * (-(dl * u) - dm * (t - u))) := fun s => by
    unfold gw; congr 1; ext u; congr 2; ring
  simp_rw [e]
  refine h1.congr_deriv ?_
  unfold gw
  rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
    ← intervalIntegral.integral_add (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _), ← intervalIntegral.integral_neg]
  congr 1; ext u
  rw [show -((lam + s * dl) * u) - (mu + s * dm) * (t - u)
    = (-(lam * u) - mu * (t - u)) + s * (-(dl * u) - dm * (t - u)) by ring]
  ring

lemma gw_one (lam mu t : ℝ) : gw (fun _ => 1) lam mu t = g lam mu t := by simp [gw, g]

lemma line_g (lam mu dl dm t s : ℝ) : HasDerivAt (fun s : ℝ => g (lam + s * dl) (mu + s * dm) t)
    (dl * gl (lam + s * dl) (mu + s * dm) t + dm * gm (lam + s * dl) (mu + s * dm) t) s := by
  have h := hasDerivAt_gw (h := fun _ => 1) continuous_const lam mu dl dm t s
  simp only [gw_one, one_mul] at h
  exact h.congr_deriv (by unfold gl gm; ring)

lemma line_gl (lam mu dl dm t s : ℝ) : HasDerivAt (fun s : ℝ => gl (lam + s * dl) (mu + s * dm) t)
    (dl * gll (lam + s * dl) (mu + s * dm) t + dm * glm (lam + s * dl) (mu + s * dm) t) s := by
  have h := (hasDerivAt_gw (h := fun u => u) continuous_id lam mu dl dm t s).fun_neg
  exact h.congr_deriv (by simp only [gll, glm, neg_neg, pow_two])

lemma line_gm (lam mu dl dm t s : ℝ) : HasDerivAt (fun s : ℝ => gm (lam + s * dl) (mu + s * dm) t)
    (dl * glm (lam + s * dl) (mu + s * dm) t + dm * gmm (lam + s * dl) (mu + s * dm) t) s := by
  have h := (hasDerivAt_gw (h := fun u => t - u) (by fun_prop) lam mu dl dm t s).fun_neg
  exact h.congr_deriv (by simp only [gmm, glm, neg_neg, pow_two, mul_comm])

/-- `g` lies above its tangent plane. -/
lemma g_tangent {lc mc lam mu t : ℝ} (ht : 0 ≤ t) :
    g lc mc t + gl lc mc t * (lam - lc) + gm lc mc t * (mu - mc) ≤ g lam mu t := by
  have e : g lc mc t + gl lc mc t * (lam - lc) + gm lc mc t * (mu - mc)
      = ∫ u in (0 : ℝ)..t, exp (-(lc * u) - mc * (t - u)) * (1 + (-((lam - lc) * u) - (mu - mc) * (t - u))) := by
    have : (fun u : ℝ => exp (-(lc * u) - mc * (t - u)) * (1 + (-((lam - lc) * u) - (mu - mc) * (t - u))))
        = fun u => (exp (-(lc * u) - mc * (t - u)) - (lam - lc) * (u * exp (-(lc * u) - mc * (t - u))))
          - (mu - mc) * ((t - u) * exp (-(lc * u) - mc * (t - u))) := by ext u; ring
    rw [this, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_sub
      (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
    unfold gl gm gw g; ring
  rw [e]
  refine intervalIntegral.integral_mono_on ht (Continuous.intervalIntegrable (by fun_prop) _ _)
    ((cont _ _ _).intervalIntegrable _ _) fun u _ => ?_
  have h1 := add_one_le_exp (-((lam - lc) * u) - (mu - mc) * (t - u))
  have h2 : exp (-(lam * u) - mu * (t - u))
      = exp (-(lc * u) - mc * (t - u)) * exp (-((lam - lc) * u) - (mu - mc) * (t - u)) := by rw [← exp_add]; congr 1; ring
  rw [h2]
  exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le

/-! ## Taylor's formula -/

/-- A function whose second derivative is at most `B` is at most its tangent and `B / 2`. -/
lemma taylor_le {φ φ' φ'' : ℝ → ℝ} {B : ℝ} (h1 : ∀ s, HasDerivAt φ (φ' s) s) (h2 : ∀ s, HasDerivAt φ' (φ'' s) s)
    (hB : ∀ s ∈ Icc (0 : ℝ) 1, φ'' s ≤ B) : φ 1 ≤ φ 0 + φ' 0 + B / 2 := by
  have h01 : (0 : ℝ) ≤ 1 := zero_le_one
  have m1 : ∀ s ∈ Icc (0 : ℝ) 1, φ' s ≤ φ' 0 + B * s := fun s hs => by
    have hanti : AntitoneOn (fun s => φ' s - B * s) (Icc 0 1) := antitoneOn_of_deriv_nonpos (convex_Icc 0 1)
      (fun s _ => ((h2 s).sub ((hasDerivAt_id s).const_mul B)).continuousAt.continuousWithinAt)
      (fun s _ => ((h2 s).sub ((hasDerivAt_id s).const_mul B)).differentiableAt.differentiableWithinAt) fun s hs => by
        have := ((h2 s).sub ((hasDerivAt_id s).const_mul B)).deriv
        have e : deriv (fun s => φ' s - B * s) s = φ'' s - B * 1 := this
        rw [e]; linarith [hB s (interior_subset hs)]
    have := hanti (left_mem_Icc.mpr h01) hs hs.1
    simp only [mul_zero, sub_zero] at this
    linarith
  have hd : ∀ s, HasDerivAt (fun s => φ s - φ' 0 * s - B / 2 * s ^ 2) (φ' s - φ' 0 - B * s) s := fun s =>
    (((h1 s).sub ((hasDerivAt_id s).const_mul (φ' 0))).sub ((hasDerivAt_pow 2 s).const_mul (B / 2))).congr_deriv (by
      simp; ring)
  have hanti : AntitoneOn (fun s => φ s - φ' 0 * s - B / 2 * s ^ 2) (Icc 0 1) := antitoneOn_of_deriv_nonpos
    (convex_Icc 0 1) (fun s _ => (hd s).continuousAt.continuousWithinAt)
    (fun s _ => (hd s).differentiableAt.differentiableWithinAt) fun s hs => by
      rw [(hd s).deriv]; linarith [m1 s (interior_subset hs)]
  have := hanti (left_mem_Icc.mpr h01) (right_mem_Icc.mpr h01) h01
  norm_num at this
  linarith

/-- `K_w` by Taylor's formula and Lemma 1 (b). -/
lemma logTotal_taylor {w : ℝ} (hw : 0 < w) (x δ : ℝ) :
    logTotal w (x + δ) ≤ logTotal w x - meanIn w x * δ + w ^ 2 * δ ^ 2 / 24 := by
  have hl : ∀ s : ℝ, HasDerivAt (fun s : ℝ => x + s * δ) δ s := fun s => by
    simpa using ((hasDerivAt_id s).mul_const δ).const_add x
  have h := taylor_le (φ := fun s => logTotal w (x + s * δ)) (φ' := fun s => -meanIn w (x + s * δ) * δ)
    (φ'' := fun s => varIn w (x + s * δ) * δ * δ) (B := w ^ 2 / 12 * δ ^ 2)
    (fun s => (hasDerivAt_logTotal hw _).comp s (hl s)) (fun s => ((hasDerivAt_neg_meanIn hw _).comp s (hl s)).mul_const δ)
    fun s _ => by nlinarith [mul_le_mul_of_nonneg_right (multistate_window_variance hw (x + s * δ)) (sq_nonneg δ)]
  simp only [one_mul, zero_mul, add_zero] at h
  linarith

/-! ## The rows -/

/-- What is known of a unit between two looks, a time `t` apart: the state it was seen in first, and where it was then. -/
inductive Seen where
  /-- in the first state, and there still -/
  | stay (t : ℝ)
  /-- in the first state, and then in the second -/
  | ill (t : ℝ)
  /-- in the first state, and then in the last -/
  | dead (t : ℝ)
  /-- in the first state, and then entering the last at just that time -/
  | deadAt (t : ℝ)
  /-- in the second state, and there still -/
  | illStay (t : ℝ)
  /-- in the second state, and then in the last -/
  | illDead (t : ℝ)
  /-- in the second state, and then entering the last at just that time -/
  | illDeadAt (t : ℝ)

/-- The chance (or density). -/
noncomputable def Seen.chance (s : Seen) (lam mu p : ℝ) : ℝ := match s with
  | .stay t => exp (-(lam * t))
  | .ill t => p * E lam mu t
  | .dead t => A lam mu p t
  | .deadAt t => f lam mu p t
  | .illStay t => exp (-(mu * t))
  | .illDead t => 1 - exp (-(mu * t))
  | .illDeadAt t => mu * exp (-(mu * t))

/-- The time between the looks. -/
def Seen.time (s : Seen) : ℝ := match s with
  | .stay t => t | .ill t => t | .dead t => t | .deadAt t => t | .illStay t => t | .illDead t => t | .illDeadAt t => t

/-- `|∂²| ≤` for the density of the first state and that of the sum, in the box: sizes of `k''`, `φ_ll`, `φ_mm` and `φ_lm`. -/
structure Sizes where
  e : ℝ
  k : ℝ
  ll : ℝ
  mm : ℝ
  lm : ℝ

/-- The second derivatives of `k = lam e^{-lam t}` and `φ = lam mu g`. -/
noncomputable def kk (lam t : ℝ) : ℝ := (lam * t ^ 2 - 2 * t) * exp (-(lam * t))
noncomputable def φll (lam mu t : ℝ) : ℝ := mu * (2 * gl lam mu t + lam * gll lam mu t)
noncomputable def φmm (lam mu t : ℝ) : ℝ := lam * (2 * gm lam mu t + mu * gmm lam mu t)
noncomputable def φlm (lam mu t : ℝ) : ℝ := g lam mu t + lam * gl lam mu t + mu * gm lam mu t + lam * mu * glm lam mu t

/-- The box. -/
structure Box where
  lc : ℝ
  mc : ℝ
  pc : ℝ
  r1 : ℝ
  r2 : ℝ
  r3 : ℝ

/-- It lies in the range of the parameters. -/
def Box.Legal (b : Box) : Prop :=
  0 ≤ b.r1 ∧ 0 ≤ b.r2 ∧ 0 ≤ b.r3 ∧ b.r1 ≤ b.lc ∧ b.r2 ≤ b.mc ∧ b.r3 ≤ b.pc ∧ b.pc + b.r3 ≤ 1

def Box.Has (b : Box) (lam mu p : ℝ) : Prop :=
  lam ∈ Icc (b.lc - b.r1) (b.lc + b.r1) ∧ mu ∈ Icc (b.mc - b.r2) (b.mc + b.r2) ∧ p ∈ Icc (b.pc - b.r3) (b.pc + b.r3)

/-- The numbers are at least the sizes in the box. -/
def Sizes.Cover (z : Sizes) (b : Box) (t : ℝ) : Prop :=
  ∀ lam mu p, b.Has lam mu p → |E lam mu t - E b.lc b.mc t| ≤ z.e ∧ |kk lam t| ≤ z.k ∧ |φll lam mu t| ≤ z.ll ∧
    |φmm lam mu t| ≤ z.mm ∧ |φlm lam mu t| ≤ z.lm

/-- The slopes at the middle of `k` and of `φ`. -/
noncomputable def k' (lam t : ℝ) : ℝ := (1 - lam * t) * exp (-(lam * t))
noncomputable def φl (lam mu t : ℝ) : ℝ := mu * (g lam mu t + lam * gl lam mu t)
noncomputable def φm (lam mu t : ℝ) : ℝ := lam * (g lam mu t + mu * gm lam mu t)

/-- The page's `ρ`. -/
noncomputable def rho (b : Box) (z : Sizes) (t : ℝ) : ℝ :=
  (1 - b.pc + b.r3) * (1 / 2 * z.k * b.r1 ^ 2)
    + (b.pc + b.r3) * (1 / 2 * z.ll * b.r1 ^ 2 + 1 / 2 * z.mm * b.r2 ^ 2 + z.lm * b.r1 * b.r2)
    + b.r3 * b.r1 * (|k' b.lc t| + |φl b.lc b.mc t|) + b.r3 * b.r2 * |φm b.lc b.mc t|

/-- What Theorem 15 adds for each unit. -/
noncomputable def Seen.rest (s : Seen) (b : Box) (z : Sizes) : ℝ := match s with
  | .ill t => t ^ 2 * (b.r1 + b.r2) ^ 2 / 24
  | .dead t => (b.pc * (|gl b.lc b.mc t| * b.r1 ^ 2 + |gm b.lc b.mc t| * b.r1 * b.r2) + b.r3 * z.e) / A b.lc b.mc b.pc t
  | .deadAt t => rho b z t / f b.lc b.mc b.pc t
  | _ => 0

/-- The slopes of the log of a chance at the middle of the box. -/
noncomputable def Seen.slopes (s : Seen) (b : Box) : ℝ × ℝ × ℝ := match s with
  | .stay t => (-t, 0, 0)
  | .ill t => (1 / b.lc - meanIn t (b.lc - b.mc), -t + meanIn t (b.lc - b.mc), 1 / b.pc)
  | .dead t => ((t * exp (-(b.lc * t)) - b.pc * (g b.lc b.mc t + b.lc * gl b.lc b.mc t)) / A b.lc b.mc b.pc t,
      -(b.pc * (b.lc * gm b.lc b.mc t)) / A b.lc b.mc b.pc t, -E b.lc b.mc t / A b.lc b.mc b.pc t)
  | .deadAt t => (((1 - b.pc) * k' b.lc t + b.pc * φl b.lc b.mc t) / f b.lc b.mc b.pc t,
      b.pc * φm b.lc b.mc t / f b.lc b.mc b.pc t,
      (both b.lc b.mc t - b.lc * exp (-(b.lc * t))) / f b.lc b.mc b.pc t)
  | .illStay t => (0, -t, 0)
  | .illDead t => (0, t * exp (-(b.mc * t)) / (1 - exp (-(b.mc * t))), 0)
  | .illDeadAt t => (0, 1 / b.mc - t, 0)

/-! ## The slopes at the middle -/

lemma g_eq_total (lam mu t : ℝ) : g lam mu t = exp (-(mu * t)) * total t (lam - mu) := by
  rw [g, total, ← intervalIntegral.integral_const_mul]
  congr 1; ext u; rw [← exp_add]; congr 1; ring

lemma d_exp (t x : ℝ) : HasDerivAt (fun x : ℝ => exp (-(x * t))) (-(t * exp (-(x * t)))) x := by
  have h : HasDerivAt (fun x : ℝ => -(x * t)) (-t) x := by simpa using ((hasDerivAt_id x).mul_const t).fun_neg
  exact h.exp.congr_deriv (by ring)

lemma d_k (t x : ℝ) : HasDerivAt (fun x : ℝ => x * exp (-(x * t))) (k' x t) x :=
  ((hasDerivAt_id x).mul (d_exp t x)).congr_deriv (by simp [k']; ring)

lemma d_k' (t x : ℝ) : HasDerivAt (fun x : ℝ => k' x t) (kk x t) x := by
  have h : HasDerivAt (fun x : ℝ => 1 - x * t) (-t) x := by simpa using ((hasDerivAt_id x).mul_const t).const_sub 1
  exact (h.mul (d_exp t x)).congr_deriv (by simp [kk]; ring)

lemma d_g_lam (x mu t : ℝ) : HasDerivAt (fun x : ℝ => g x mu t) (gl x mu t) x := by
  have h := line_g 0 mu 1 0 t x
  simpa using h

lemma d_g_mu (lam x t : ℝ) : HasDerivAt (fun x : ℝ => g lam x t) (gm lam x t) x := by
  have h := line_g lam 0 0 1 t x
  simpa using h

lemma d_E_lam (x mu t : ℝ) : HasDerivAt (fun x : ℝ => E x mu t) (g x mu t + x * gl x mu t) x :=
  ((hasDerivAt_id x).mul (d_g_lam x mu t)).congr_deriv (by simp)

lemma d_E_mu (lam x t : ℝ) : HasDerivAt (fun x : ℝ => E lam x t) (lam * gm lam x t) x := (d_g_mu lam x t).const_mul lam

lemma d_both_lam (x mu t : ℝ) : HasDerivAt (fun x : ℝ => both x mu t) (φl x mu t) x := by
  have h := (((hasDerivAt_id x).mul_const mu).mul (d_g_lam x mu t))
  exact h.congr_deriv (by simp [φl]; ring)

lemma d_both_mu (lam x t : ℝ) : HasDerivAt (fun x : ℝ => both lam x t) (φm lam x t) x := by
  have h := (((hasDerivAt_id x).const_mul lam).mul (d_g_mu lam x t))
  exact h.congr_deriv (by simp [φm]; ring)

lemma d_log_g {t : ℝ} (ht : 0 < t) (lam mu : ℝ) :
    gl lam mu t / g lam mu t = -meanIn t (lam - mu) ∧ gm lam mu t / g lam mu t = -t + meanIn t (lam - mu) := by
  have hg := (g_pos lam mu ht).ne'
  have hp : g lam mu t = exp (-(mu * t)) * total t (lam - mu) := g_eq_total lam mu t
  have hT := (total_pos ht (lam - mu)).ne'
  have h1 : gl lam mu t = -(exp (-(mu * t)) * ∫ u in (0 : ℝ)..t, u * exp (-((lam - mu) * u))) := by
    rw [gl, gw, ← intervalIntegral.integral_const_mul]
    congr 2; ext u
    rw [show -(lam * u) - mu * (t - u) = -(mu * t) + -((lam - mu) * u) by ring, exp_add]; ring
  have h2 : gm lam mu t = -(t * g lam mu t) - gl lam mu t := by
    rw [gm, gl, gw, gw, g, ← intervalIntegral.integral_const_mul, sub_neg_eq_add, ← sub_eq_neg_add, ← neg_eq_iff_eq_neg.symm,
      neg_sub, ← intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _)]
    congr 1; ext u; ring
  have h3 : gl lam mu t / g lam mu t = -meanIn t (lam - mu) := by
    rw [h1, hp, meanIn]
    rw [neg_div, mul_div_mul_left _ _ (exp_pos (-(mu * t))).ne']
  refine ⟨h3, ?_⟩
  rw [h2, sub_div, neg_div, mul_div_cancel_right₀ _ hg, h3]; ring

/-- The numbers of `Seen.slopes` are the slopes of the log of the chance at the middle, where that is above 0. -/
lemma slopes_right (s : Seen) (b : Box) (ht : 0 < s.time) (hc : 0 < s.chance b.lc b.mc b.pc) :
    HasDerivAt (fun x => log (s.chance x b.mc b.pc)) (s.slopes b).1 b.lc ∧
      HasDerivAt (fun x => log (s.chance b.lc x b.pc)) (s.slopes b).2.1 b.mc ∧
        HasDerivAt (fun x => log (s.chance b.lc b.mc x)) (s.slopes b).2.2 b.pc := by
  cases s with
  | stay t =>
    refine ⟨((d_exp t b.lc).log (exp_pos _).ne').congr_deriv ?_, by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _, by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _⟩
    have := (exp_pos (-(b.lc * t))).ne'
    simp only [Seen.slopes]; field_simp
  | illStay t =>
    refine ⟨by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _, ((d_exp t b.mc).log (exp_pos _).ne').congr_deriv ?_, by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _⟩
    have := (exp_pos (-(b.mc * t))).ne'
    simp only [Seen.slopes]; field_simp
  | illDead t =>
    refine ⟨by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _, (((d_exp t b.mc).const_sub 1).log hc.ne').congr_deriv ?_, by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _⟩
    simp only [Seen.slopes, neg_neg]
  | illDeadAt t =>
    refine ⟨by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _, ((d_k t b.mc).log hc.ne').congr_deriv ?_, by simpa only [Seen.chance, Seen.slopes] using hasDerivAt_const _ _⟩
    have h1 : b.mc ≠ 0 := fun h => by simp [Seen.chance, h] at hc
    have := (exp_pos (-(b.mc * t))).ne'
    simp only [Seen.slopes, k']; field_simp
  | ill t =>
    have ht : 0 < t := ht
    have h0 : b.pc * E b.lc b.mc t ≠ 0 := hc.ne'
    have hp : b.pc ≠ 0 := left_ne_zero_of_mul h0
    have hE : E b.lc b.mc t ≠ 0 := right_ne_zero_of_mul h0
    have hl : b.lc ≠ 0 := left_ne_zero_of_mul hE
    have hg : g b.lc b.mc t ≠ 0 := right_ne_zero_of_mul hE
    obtain ⟨e1, e2⟩ := d_log_g ht b.lc b.mc
    refine ⟨(((d_E_lam b.lc b.mc t).const_mul b.pc).log h0).congr_deriv ?_,
      (((d_E_mu b.lc b.mc t).const_mul b.pc).log h0).congr_deriv ?_,
      (((hasDerivAt_id b.pc).mul_const (E b.lc b.mc t)).log h0).congr_deriv ?_⟩
    · simp only [Seen.slopes]
      rw [sub_eq_add_neg, ← e1]; unfold E; field_simp
    · simp only [Seen.slopes]
      rw [← e2]; unfold E; field_simp
    · simp only [Seen.slopes, id]; field_simp
  | dead t =>
    refine ⟨((((d_exp t b.lc).const_sub 1).sub ((d_E_lam b.lc b.mc t).const_mul b.pc)).log hc.ne').congr_deriv ?_,
      (((d_E_mu b.lc b.mc t).const_mul b.pc).const_sub (1 - exp (-(b.lc * t))) |>.log hc.ne').congr_deriv ?_,
      (((hasDerivAt_id b.pc).mul_const (E b.lc b.mc t)).const_sub (1 - exp (-(b.lc * t))) |>.log hc.ne').congr_deriv ?_⟩
    · simp only [Seen.slopes, neg_neg]; rfl
    · simp only [Seen.slopes]; rfl
    · simp only [Seen.slopes, one_mul]; rfl
  | deadAt t =>
    refine ⟨((((d_k t b.lc).const_mul (1 - b.pc)).add ((d_both_lam b.lc b.mc t).const_mul b.pc)).log hc.ne').congr_deriv ?_,
      (((d_both_mu b.lc b.mc t).const_mul b.pc).const_add ((1 - b.pc) * (b.lc * exp (-(b.lc * t)))) |>.log hc.ne').congr_deriv ?_,
      (((((hasDerivAt_id b.pc).const_sub 1).mul_const (b.lc * exp (-(b.lc * t)))).add
        ((hasDerivAt_id b.pc).mul_const (both b.lc b.mc t))).log hc.ne').congr_deriv ?_⟩
    · simp only [Seen.slopes]; rfl
    · simp only [Seen.slopes]; rfl
    · have e : f b.lc b.mc b.pc t = (1 - b.pc) * (b.lc * exp (-(b.lc * t))) + b.pc * both b.lc b.mc t := rfl
      simp only [Seen.slopes, id, Pi.add_apply]
      rw [e]; congr 1; ring

/-! ## Theorem 15 -/

/-- The box holds the way from its middle to any of its points. -/
lemma Box.has_line {b : Box} {lam mu p : ℝ} (h : b.Has lam mu p) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) :
    b.Has (b.lc + s * (lam - b.lc)) (b.mc + s * (mu - b.mc)) p := by
  obtain ⟨h1, h2, h3⟩ := h
  have key : ∀ {c r x : ℝ}, x ∈ Icc (c - r) (c + r) → c + s * (x - c) ∈ Icc (c - r) (c + r) := fun {c r x} hx => by
    have a1 : x - c ≤ r := by linarith [hx.2]
    have a2 : -r ≤ x - c := by linarith [hx.1]
    have a3 : 0 ≤ r := by linarith
    constructor <;> nlinarith [mul_le_mul_of_nonneg_left a1 hs.1, mul_le_mul_of_nonneg_left a2 hs.1,
      mul_le_mul_of_nonneg_right hs.2 a3]
  exact ⟨key h1, key h2, h3⟩

lemma mul_le_abs (a d : ℝ) {r : ℝ} (h : |d| ≤ r) : a * d ≤ |a| * r :=
  (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left h (abs_nonneg _))

lemma log_tangent {x c : ℝ} (hx : 0 < x) (hc : 0 < c) : log x ≤ log c + (x - c) / c := by
  have h := log_le_sub_one_of_pos (div_pos hx hc)
  rw [log_div hx.ne' hc.ne'] at h
  rw [sub_div, div_self hc.ne']; linarith

lemma abs_mul_le {a c r q : ℝ} (h1 : |a| ≤ r) (h2 : |c| ≤ q) (hr : 0 ≤ r) : a * c ≤ r * q :=
  (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul h1 h2 (abs_nonneg _) hr)

/-- What the log of one chance can be more than at the middle. -/
lemma row_le {s : Seen} {b : Box} {z : Sizes} (hb : b.Legal) (hz : z.Cover b s.time) (ht : 0 < s.time)
    (hc : 0 < s.chance b.lc b.mc b.pc) {lam mu p : ℝ} (h : b.Has lam mu p) (hh : 0 < s.chance lam mu p) :
    log (s.chance lam mu p) ≤ log (s.chance b.lc b.mc b.pc)
      + ((s.slopes b).1 * (lam - b.lc) + (s.slopes b).2.1 * (mu - b.mc) + (s.slopes b).2.2 * (p - b.pc)) + s.rest b z := by
  obtain ⟨hr1, hr2, hr3, hl0, hm0, hp0, hp1⟩ := hb
  have d1 : |lam - b.lc| ≤ b.r1 := abs_le.mpr ⟨by linarith [h.1.1], by linarith [h.1.2]⟩
  have d2 : |mu - b.mc| ≤ b.r2 := abs_le.mpr ⟨by linarith [h.2.1.1], by linarith [h.2.1.2]⟩
  have d3 : |p - b.pc| ≤ b.r3 := abs_le.mpr ⟨by linarith [h.2.2.1], by linarith [h.2.2.2]⟩
  have lam0 : 0 ≤ lam := by linarith [h.1.1]
  have mu0 : 0 ≤ mu := by linarith [h.2.1.1]
  have p0 : 0 ≤ p := by linarith [h.2.2.1]
  have p1 : p ≤ 1 := by linarith [h.2.2.2]
  cases s with
  | stay t => simp only [Seen.chance, Seen.slopes, Seen.rest, log_exp]; apply le_of_eq; ring
  | illStay t => simp only [Seen.chance, Seen.slopes, Seen.rest, log_exp]; apply le_of_eq; ring
  | illDead t =>
    have ht : 0 < t := ht
    simp only [Seen.chance, Seen.slopes, Seen.rest] at *
    refine (log_tangent hh hc).trans ?_
    have h1 : exp (-(b.mc * t)) * (1 - t * (mu - b.mc)) ≤ exp (-(mu * t)) := by
      have h2 := add_one_le_exp (-(t * (mu - b.mc)))
      have e : exp (-(mu * t)) = exp (-(b.mc * t)) * exp (-(t * (mu - b.mc))) := by rw [← exp_add]; congr 1; ring
      rw [e]; exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
    have h3 : (1 - exp (-(mu * t)) - (1 - exp (-(b.mc * t)))) / (1 - exp (-(b.mc * t)))
        ≤ t * exp (-(b.mc * t)) * (mu - b.mc) / (1 - exp (-(b.mc * t))) :=
      div_le_div_of_nonneg_right (by nlinarith) hc.le
    have e : t * exp (-(b.mc * t)) / (1 - exp (-(b.mc * t))) * (mu - b.mc)
        = t * exp (-(b.mc * t)) * (mu - b.mc) / (1 - exp (-(b.mc * t))) := by ring
    rw [e]; linarith
  | illDeadAt t =>
    simp only [Seen.chance, Seen.slopes, Seen.rest] at *
    have m1 : 0 < b.mc := (mul_pos_iff_of_pos_right (exp_pos _)).mp hc
    have m2 : 0 < mu := (mul_pos_iff_of_pos_right (exp_pos _)).mp hh
    rw [log_mul m2.ne' (exp_pos _).ne', log_mul m1.ne' (exp_pos _).ne', log_exp, log_exp]
    have h1 := log_tangent m2 m1
    have e : (1 / b.mc - t) * (mu - b.mc) = (mu - b.mc) / b.mc - t * (mu - b.mc) := by ring
    rw [e]; linarith
  | ill t =>
    have ht : 0 < t := ht
    simp only [Seen.chance, Seen.slopes, Seen.rest] at *
    have pos : ∀ {p l m : ℝ}, 0 ≤ p → 0 ≤ l → 0 < p * E l m t → 0 < p ∧ 0 < l := fun {p l m} hp hl hq =>
      ⟨lt_of_le_of_ne hp (fun e => by simp [← e] at hq), lt_of_le_of_ne hl (fun e => by simp [← e, E] at hq)⟩
    obtain ⟨a1, a2⟩ := pos (by linarith) (by linarith) hc
    obtain ⟨a3, a4⟩ := pos p0 lam0 hh
    have form : ∀ {p l m : ℝ}, 0 < p → 0 < l → log (p * E l m t) = log p + (log l + (-(m * t) + logTotal t (l - m))) :=
      fun {p l m} hp hl => by
        rw [E, log_mul hp.ne' (mul_pos hl (g_pos _ _ ht)).ne', log_mul hl.ne' (g_pos _ _ ht).ne', g_eq_total,
          log_mul (exp_pos _).ne' (total_pos ht _).ne', log_exp, logTotal]
    rw [form a3 a4, form a1 a2]
    have k1 := log_tangent a3 a1
    have k2 := log_tangent a4 a2
    have k3 := logTotal_taylor ht (b.lc - b.mc) ((lam - b.lc) - (mu - b.mc))
    rw [show b.lc - b.mc + ((lam - b.lc) - (mu - b.mc)) = lam - mu by ring] at k3
    have k4 : ((lam - b.lc) - (mu - b.mc)) ^ 2 ≤ (b.r1 + b.r2) ^ 2 := by
      refine sq_le_sq' ?_ ?_ <;> linarith [(abs_le.mp d1).1, (abs_le.mp d1).2, (abs_le.mp d2).1, (abs_le.mp d2).2]
    have k5 := mul_le_mul_of_nonneg_left k4 (sq_nonneg t)
    have e1 : 1 / b.pc * (p - b.pc) = (p - b.pc) / b.pc := by ring
    have e2 : (1 / b.lc - meanIn t (b.lc - b.mc)) * (lam - b.lc)
        = (lam - b.lc) / b.lc - meanIn t (b.lc - b.mc) * (lam - b.lc) := by ring
    rw [e1, e2]
    linarith
  | dead t =>
    have ht : 0 < t := ht
    obtain ⟨z1, -⟩ := hz lam mu p h
    simp only [Seen.chance, Seen.slopes, Seen.rest, Seen.time] at *
    refine (log_tangent hh hc).trans ?_
    set Ac := A b.lc b.mc b.pc t
    have hgt := g_tangent (lc := b.lc) (mc := b.mc) (lam := lam) (mu := mu) ht.le
    have h1 : exp (-(b.lc * t)) * (1 - t * (lam - b.lc)) ≤ exp (-(lam * t)) := by
      have h2 := add_one_le_exp (-(t * (lam - b.lc)))
      have e : exp (-(lam * t)) = exp (-(b.lc * t)) * exp (-(t * (lam - b.lc))) := by rw [← exp_add]; congr 1; ring
      rw [e]; exact mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
    -- `-p_c ΔE`
    have h2 : -(b.pc * (E lam mu t - E b.lc b.mc t)) ≤ -(b.pc * ((g b.lc b.mc t + b.lc * gl b.lc b.mc t) * (lam - b.lc)
        + b.lc * gm b.lc b.mc t * (mu - b.mc))) + b.pc * (|gl b.lc b.mc t| * b.r1 ^ 2 + |gm b.lc b.mc t| * b.r1 * b.r2) := by
      have a1 := mul_le_mul_of_nonneg_left hgt lam0
      have a2 : -(gl b.lc b.mc t * (lam - b.lc) * (lam - b.lc)) ≤ |gl b.lc b.mc t| * b.r1 ^ 2 := by
        have := mul_le_abs (-gl b.lc b.mc t) ((lam - b.lc) * (lam - b.lc)) (r := b.r1 ^ 2) (by
          rw [abs_mul, pow_two]; exact mul_le_mul d1 d1 (abs_nonneg _) hr1)
        rw [abs_neg] at this; linarith
      have a3 : -(gm b.lc b.mc t * (lam - b.lc) * (mu - b.mc)) ≤ |gm b.lc b.mc t| * b.r1 * b.r2 := by
        have := mul_le_abs (-gm b.lc b.mc t) ((lam - b.lc) * (mu - b.mc)) (r := b.r1 * b.r2) (by
          rw [abs_mul]; exact mul_le_mul d1 d2 (abs_nonneg _) hr1)
        rw [abs_neg] at this; linarith
      have hpc : 0 ≤ b.pc := by linarith
      have a4 : -(E lam mu t - E b.lc b.mc t) ≤ -((g b.lc b.mc t + b.lc * gl b.lc b.mc t) * (lam - b.lc)
          + b.lc * gm b.lc b.mc t * (mu - b.mc)) + (|gl b.lc b.mc t| * b.r1 ^ 2 + |gm b.lc b.mc t| * b.r1 * b.r2) := by
        unfold E; linarith
      have := mul_le_mul_of_nonneg_left a4 hpc
      linarith
    have h3 : -((p - b.pc) * (E lam mu t - E b.lc b.mc t)) ≤ b.r3 * z.e := by
      have := abs_mul_le (a := -(p - b.pc)) (by rwa [abs_neg]) z1 hr3
      linarith
    have h4 : A lam mu p t - Ac ≤ (t * exp (-(b.lc * t)) - b.pc * (g b.lc b.mc t + b.lc * gl b.lc b.mc t)) * (lam - b.lc)
        + -(b.pc * (b.lc * gm b.lc b.mc t)) * (mu - b.mc) + -E b.lc b.mc t * (p - b.pc)
        + (b.pc * (|gl b.lc b.mc t| * b.r1 ^ 2 + |gm b.lc b.mc t| * b.r1 * b.r2) + b.r3 * z.e) := by
      have e : A lam mu p t - Ac = -(exp (-(lam * t)) - exp (-(b.lc * t))) - b.pc * (E lam mu t - E b.lc b.mc t)
          - (p - b.pc) * E b.lc b.mc t - (p - b.pc) * (E lam mu t - E b.lc b.mc t) := by simp only [Ac, A]; ring
      rw [e]; linarith
    have h5 := div_le_div_of_nonneg_right h4 hc.le
    refine le_trans (add_le_add_right h5 _) (le_of_eq ?_)
    ring
  | deadAt t =>
    have ht : 0 < t := ht
    simp only [Seen.chance, Seen.slopes, Seen.rest, Seen.time] at *
    refine (log_tangent hh hc).trans ?_
    set fc := f b.lc b.mc b.pc t
    set dl := lam - b.lc
    set dm := mu - b.mc
    have cov : ∀ s ∈ Icc (0 : ℝ) 1, _ := fun s hs => hz _ _ p (Box.has_line h hs)
    -- Taylor's formula for `k` and for `φ`
    have t1 : lam * exp (-(lam * t)) ≤ b.lc * exp (-(b.lc * t)) + k' b.lc t * dl + 1 / 2 * z.k * b.r1 ^ 2 := by
      have hl : ∀ s : ℝ, HasDerivAt (fun s : ℝ => b.lc + s * dl) dl s := fun s => by
        simpa using ((hasDerivAt_id s).mul_const dl).const_add b.lc
      have := taylor_le (φ := fun s => (b.lc + s * dl) * exp (-((b.lc + s * dl) * t)))
        (φ' := fun s => k' (b.lc + s * dl) t * dl) (φ'' := fun s => kk (b.lc + s * dl) t * dl * dl) (B := z.k * b.r1 ^ 2)
        (fun s => (d_k t _).comp s (hl s)) (fun s => ((d_k' t _).comp s (hl s)).mul_const dl) fun s hs => by
          have h1 := (cov s hs).2.1
          have h2 : dl * dl ≤ b.r1 ^ 2 := by rw [pow_two]; exact abs_mul_le d1 d1 hr1
          have h3 : 0 ≤ dl * dl := mul_self_nonneg _
          calc kk (b.lc + s * dl) t * dl * dl = kk (b.lc + s * dl) t * (dl * dl) := by ring
            _ ≤ z.k * (dl * dl) := mul_le_mul_of_nonneg_right ((le_abs_self _).trans h1) h3
            _ ≤ _ := mul_le_mul_of_nonneg_left h2 ((abs_nonneg _).trans h1)
      simp only [one_mul, zero_mul, add_zero] at this
      rw [show b.lc + dl = lam by simp only [dl]; ring] at this
      linarith
    have t2 : both lam mu t ≤ both b.lc b.mc t + (φl b.lc b.mc t * dl + φm b.lc b.mc t * dm)
        + (1 / 2 * z.ll * b.r1 ^ 2 + 1 / 2 * z.mm * b.r2 ^ 2 + z.lm * b.r1 * b.r2) := by
      have hl : ∀ s : ℝ, HasDerivAt (fun s : ℝ => b.lc + s * dl) dl s := fun s => by
        simpa using ((hasDerivAt_id s).mul_const dl).const_add b.lc
      have hm : ∀ s : ℝ, HasDerivAt (fun s : ℝ => b.mc + s * dm) dm s := fun s => by
        simpa using ((hasDerivAt_id s).mul_const dm).const_add b.mc
      have := taylor_le (φ := fun s => both (b.lc + s * dl) (b.mc + s * dm) t)
        (φ' := fun s => φl (b.lc + s * dl) (b.mc + s * dm) t * dl + φm (b.lc + s * dl) (b.mc + s * dm) t * dm)
        (φ'' := fun s => φll (b.lc + s * dl) (b.mc + s * dm) t * (dl * dl) + φmm (b.lc + s * dl) (b.mc + s * dm) t * (dm * dm)
          + 2 * (φlm (b.lc + s * dl) (b.mc + s * dm) t * (dl * dm)))
        (B := z.ll * b.r1 ^ 2 + z.mm * b.r2 ^ 2 + 2 * (z.lm * (b.r1 * b.r2)))
        (fun s => (((hl s).mul (hm s)).mul (line_g b.lc b.mc dl dm t s)).congr_deriv (by simp only [φl, φm, Pi.mul_apply]; ring))
        (fun s => ((((hm s).mul ((line_g b.lc b.mc dl dm t s).add ((hl s).mul (line_gl b.lc b.mc dl dm t s)))).mul_const dl).add
          (((hl s).mul ((line_g b.lc b.mc dl dm t s).add ((hm s).mul (line_gm b.lc b.mc dl dm t s)))).mul_const dm)).congr_deriv
            (by simp only [φll, φmm, φlm, Pi.add_apply, Pi.mul_apply]; ring)) fun s hs => by
          obtain ⟨-, -, h1, h2, h3⟩ := cov s hs
          have k1 : dl * dl ≤ b.r1 ^ 2 := by rw [pow_two]; exact abs_mul_le d1 d1 hr1
          have k2 : dm * dm ≤ b.r2 ^ 2 := by rw [pow_two]; exact abs_mul_le d2 d2 hr2
          have k3 : |dl * dm| ≤ b.r1 * b.r2 := by rw [abs_mul]; exact mul_le_mul d1 d2 (abs_nonneg _) hr1
          have m1 : φll (b.lc + s * dl) (b.mc + s * dm) t * (dl * dl) ≤ z.ll * b.r1 ^ 2 :=
            abs_mul_le h1 (by rwa [abs_of_nonneg (mul_self_nonneg _)]) ((abs_nonneg _).trans h1)
          have m2 : φmm (b.lc + s * dl) (b.mc + s * dm) t * (dm * dm) ≤ z.mm * b.r2 ^ 2 :=
            abs_mul_le h2 (by rwa [abs_of_nonneg (mul_self_nonneg _)]) ((abs_nonneg _).trans h2)
          have m3 : φlm (b.lc + s * dl) (b.mc + s * dm) t * (dl * dm) ≤ z.lm * (b.r1 * b.r2) :=
            abs_mul_le h3 k3 ((abs_nonneg _).trans h3)
          linarith
      simp only [one_mul, zero_mul, add_zero] at this
      rw [show b.lc + dl = lam by simp only [dl]; ring, show b.mc + dm = mu by simp only [dm]; ring] at this
      linarith
    obtain ⟨-, s1, s2, s3, s4⟩ := cov 0 (by simp)
    have zk := (abs_nonneg _).trans s1
    have zl := (abs_nonneg _).trans s2
    have zm := (abs_nonneg _).trans s3
    have zlm := (abs_nonneg _).trans s4
    have R1 : 0 ≤ 1 / 2 * z.k * b.r1 ^ 2 := by positivity
    have R2 : 0 ≤ 1 / 2 * z.ll * b.r1 ^ 2 + 1 / 2 * z.mm * b.r2 ^ 2 + z.lm * b.r1 * b.r2 := by positivity
    have hp2 := (abs_le.mp d3)
    have q1 := mul_le_mul_of_nonneg_left t1 (by linarith : 0 ≤ 1 - p)
    have q2 := mul_le_mul_of_nonneg_left t2 p0
    have q3 := mul_le_mul_of_nonneg_right (by linarith : 1 - p ≤ 1 - b.pc + b.r3) R1
    have q4 := mul_le_mul_of_nonneg_right (by linarith : p ≤ b.pc + b.r3) R2
    have q5 : -((p - b.pc) * dl * k' b.lc t) ≤ b.r3 * b.r1 * |k' b.lc t| := by
      have := mul_le_abs (-(k' b.lc t)) ((p - b.pc) * dl) (r := b.r3 * b.r1) (by
        rw [abs_mul]; exact mul_le_mul d3 d1 (abs_nonneg _) hr3)
      rw [abs_neg] at this; linarith
    have q6 : (p - b.pc) * dl * φl b.lc b.mc t ≤ b.r3 * b.r1 * |φl b.lc b.mc t| := by
      have := mul_le_abs (φl b.lc b.mc t) ((p - b.pc) * dl) (r := b.r3 * b.r1) (by
        rw [abs_mul]; exact mul_le_mul d3 d1 (abs_nonneg _) hr3)
      linarith
    have q7 : (p - b.pc) * dm * φm b.lc b.mc t ≤ b.r3 * b.r2 * |φm b.lc b.mc t| := by
      have := mul_le_abs (φm b.lc b.mc t) ((p - b.pc) * dm) (r := b.r3 * b.r2) (by
        rw [abs_mul]; exact mul_le_mul d3 d2 (abs_nonneg _) hr3)
      linarith
    have h4 : f lam mu p t - fc ≤ ((1 - b.pc) * k' b.lc t + b.pc * φl b.lc b.mc t) * dl + b.pc * φm b.lc b.mc t * dm
        + (both b.lc b.mc t - b.lc * exp (-(b.lc * t))) * (p - b.pc) + rho b z t := by
      simp only [fc, f, rho]
      linarith
    have h5 := div_le_div_of_nonneg_right h4 hc.le
    refine le_trans (add_le_add_right h5 _) (le_of_eq ?_)
    ring

/-- The log-likelihood of units `i`, each with a weight. -/
noncomputable def logLik {ρ : Type*} [Fintype ρ] (seen : ρ → Seen) (n : ρ → ℝ) (lam mu p : ℝ) : ℝ :=
  ∑ i, n i * log ((seen i).chance lam mu p)

/-- **Theorem 15** of multistate.rst. In a box every chance of which is above 0 at the middle, `ℓ` is, wherever no chance is 0 (there it is `-∞`), at
most its value at the middle, the sizes of its slopes there times the half widths, and what `Seen.rest` has for each unit. -/
theorem illness_box_near {ρ : Type*} [Fintype ρ] {seen : ρ → Seen} {n : ρ → ℝ} (hn : ∀ i, 0 ≤ n i) {b : Box} (hb : b.Legal)
    {z : ρ → Sizes} (hz : ∀ i, (z i).Cover b (seen i).time) (ht : ∀ i, 0 < (seen i).time)
    (hc : ∀ i, 0 < (seen i).chance b.lc b.mc b.pc) :
    ∃ dl dm dp : ℝ, HasDerivAt (fun x => logLik seen n x b.mc b.pc) dl b.lc ∧
      HasDerivAt (fun x => logLik seen n b.lc x b.pc) dm b.mc ∧ HasDerivAt (fun x => logLik seen n b.lc b.mc x) dp b.pc ∧
      ∀ lam mu p, b.Has lam mu p → (∀ i, 0 < (seen i).chance lam mu p) →
        logLik seen n lam mu p ≤ logLik seen n b.lc b.mc b.pc + (|dl| * b.r1 + |dm| * b.r2 + |dp| * b.r3)
          + ∑ i, n i * (seen i).rest b (z i) := by
  have hs := fun i => slopes_right (seen i) b (ht i) (hc i)
  refine ⟨∑ i, n i * ((seen i).slopes b).1, ∑ i, n i * ((seen i).slopes b).2.1, ∑ i, n i * ((seen i).slopes b).2.2,
    HasDerivAt.fun_sum fun i _ => (hs i).1.const_mul _, HasDerivAt.fun_sum fun i _ => (hs i).2.1.const_mul _,
    HasDerivAt.fun_sum fun i _ => (hs i).2.2.const_mul _, fun lam mu p h hh => ?_⟩
  have h1 : logLik seen n lam mu p ≤ ∑ i, n i * (log ((seen i).chance b.lc b.mc b.pc)
      + (((seen i).slopes b).1 * (lam - b.lc) + ((seen i).slopes b).2.1 * (mu - b.mc) + ((seen i).slopes b).2.2 * (p - b.pc))
      + (seen i).rest b (z i)) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (row_le hb (hz i) (ht i) (hc i) h (hh i)) (hn i)
  have e : ∑ i, n i * (log ((seen i).chance b.lc b.mc b.pc)
      + (((seen i).slopes b).1 * (lam - b.lc) + ((seen i).slopes b).2.1 * (mu - b.mc) + ((seen i).slopes b).2.2 * (p - b.pc))
      + (seen i).rest b (z i))
      = logLik seen n b.lc b.mc b.pc + ((∑ i, n i * ((seen i).slopes b).1) * (lam - b.lc)
        + (∑ i, n i * ((seen i).slopes b).2.1) * (mu - b.mc) + (∑ i, n i * ((seen i).slopes b).2.2) * (p - b.pc))
        + ∑ i, n i * (seen i).rest b (z i) := by
    simp only [logLik, Finset.sum_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e] at h1
  have d1 : |lam - b.lc| ≤ b.r1 := abs_le.mpr ⟨by linarith [h.1.1], by linarith [h.1.2]⟩
  have d2 : |mu - b.mc| ≤ b.r2 := abs_le.mpr ⟨by linarith [h.2.1.1], by linarith [h.2.1.2]⟩
  have d3 : |p - b.pc| ≤ b.r3 := abs_le.mpr ⟨by linarith [h.2.2.1], by linarith [h.2.2.2]⟩
  linarith [mul_le_abs (∑ i, n i * ((seen i).slopes b).1) _ d1, mul_le_abs (∑ i, n i * ((seen i).slopes b).2.1) _ d2,
    mul_le_abs (∑ i, n i * ((seen i).slopes b).2.2) _ d3]

/-- The integrals with a weight between 0 and `c` are between 0 and `c g`. -/
lemma gw_mem {h : ℝ → ℝ} (hh : Continuous h) {c lam mu t : ℝ} (ht : 0 ≤ t) (h0 : ∀ u ∈ Icc 0 t, 0 ≤ h u ∧ h u ≤ c) :
    0 ≤ gw h lam mu t ∧ gw h lam mu t ≤ c * g lam mu t := by
  refine ⟨intervalIntegral.integral_nonneg ht fun u hu => mul_nonneg (h0 u hu).1 (exp_pos _).le, ?_⟩
  rw [g, ← intervalIntegral.integral_const_mul]
  exact intervalIntegral.integral_mono_on ht (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Continuous.intervalIntegrable (by fun_prop) _ _) fun u hu => mul_le_mul_of_nonneg_right (h0 u hu).2 (exp_pos _).le

/-- **Theorem 15** of multistate.rst, the sizes used, in a box from `(l0, m0)` to `(l1, m1)`: with `g0` at the lowest rates and `g1` at the highest,
`l0 g1 ≤ E ≤ l1 g0`, `|k''| ≤ t (2 + l1 t) e^{-l0 t}`, `|φ_ll| ≤ m1 (2 t + l1 t²) g0`, `|φ_mm| ≤ l1 (2 t + m1 t²) g0` and
`|φ_lm| ≤ (1 + l1 t) (1 + m1 t) g0`. -/
theorem illness_box_sizes {l0 l1 m0 m1 lam mu t : ℝ} (ht : 0 ≤ t) (hl0 : 0 ≤ l0) (hm0 : 0 ≤ m0) (hl : lam ∈ Icc l0 l1)
    (hm : mu ∈ Icc m0 m1) :
    (l0 * g l1 m1 t ≤ E lam mu t ∧ E lam mu t ≤ l1 * g l0 m0 t) ∧ |kk lam t| ≤ t * (2 + l1 * t) * exp (-(l0 * t)) ∧
      |φll lam mu t| ≤ m1 * (2 * t + l1 * t ^ 2) * g l0 m0 t ∧ |φmm lam mu t| ≤ l1 * (2 * t + m1 * t ^ 2) * g l0 m0 t ∧
        |φlm lam mu t| ≤ (1 + l1 * t) * (1 + m1 * t) * g l0 m0 t := by
  have h1 : 0 ≤ lam := hl0.trans hl.1
  have h2 : 0 ≤ mu := hm0.trans hm.1
  have h3 : 0 ≤ l1 := h1.trans hl.2
  have h4 : 0 ≤ m1 := h2.trans hm.2
  have G0 := g_anti ht hl.1 hm.1
  have G1 := g_nonneg lam mu ht
  have G2 := g_nonneg l0 m0 ht
  obtain ⟨a1, a2⟩ := gw_mem (h := fun u => u) continuous_id (c := t) (lam := lam) (mu := mu) ht fun u hu => ⟨hu.1, hu.2⟩
  obtain ⟨b1, b2⟩ := gw_mem (h := fun u => t - u) (by fun_prop) (c := t) (lam := lam) (mu := mu) ht fun u hu =>
    ⟨by linarith [hu.2], by linarith [hu.1]⟩
  obtain ⟨c1, c2⟩ := gw_mem (h := fun u => u ^ 2) (by fun_prop) (c := t ^ 2) (lam := lam) (mu := mu) ht fun u hu =>
    ⟨sq_nonneg _, pow_le_pow_left₀ hu.1 hu.2 2⟩
  obtain ⟨d1, d2⟩ := gw_mem (h := fun u => (t - u) ^ 2) (by fun_prop) (c := t ^ 2) (lam := lam) (mu := mu) ht fun u hu =>
    ⟨sq_nonneg _, pow_le_pow_left₀ (by linarith [hu.2]) (by linarith [hu.1]) 2⟩
  obtain ⟨e1, e2⟩ := gw_mem (h := fun u => u * (t - u)) (by fun_prop) (c := t ^ 2) (lam := lam) (mu := mu) ht fun u hu =>
    ⟨mul_nonneg hu.1 (by linarith [hu.2]), by nlinarith [hu.1, hu.2]⟩
  have two : ∀ {r rr a b : ℝ}, 0 ≤ r → r ≤ rr → 0 ≤ a → a ≤ t * g lam mu t → 0 ≤ b → b ≤ t ^ 2 * g lam mu t →
      |2 * -a + r * b| ≤ (2 * t + rr * t ^ 2) * g l0 m0 t := fun {r rr a b} hr hrr ha ha' hb hb' => by
    have k1 : t * g lam mu t ≤ t * g l0 m0 t := mul_le_mul_of_nonneg_left G0 ht
    have k2 : r * b ≤ rr * (t ^ 2 * g l0 m0 t) :=
      mul_le_mul hrr (hb'.trans (mul_le_mul_of_nonneg_left G0 (sq_nonneg t))) hb (hr.trans hrr)
    have k3 := mul_nonneg hr hb
    have k4 : 0 ≤ t * g l0 m0 t := mul_nonneg ht G2
    rw [abs_le]; constructor <;> nlinarith
  refine ⟨⟨mul_le_mul hl.1 (g_anti ht hl.2 hm.2) (g_nonneg _ _ ht) h1, mul_le_mul hl.2 G0 G1 h3⟩, ?_, ?_, ?_, ?_⟩
  · have k1 : |lam * t ^ 2 - 2 * t| ≤ t * (2 + l1 * t) := by
      have := mul_le_mul_of_nonneg_right hl.2 (sq_nonneg t)
      have := mul_nonneg h1 (sq_nonneg t)
      rw [abs_le]; constructor <;> nlinarith
    rw [kk, abs_mul, abs_exp]
    exact mul_le_mul k1 (exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right hl.1 ht])) (exp_pos _).le
      ((abs_nonneg _).trans k1)
  · rw [φll, abs_mul, abs_of_nonneg h2, mul_assoc]
    exact mul_le_mul hm.2 (two h1 hl.2 a1 a2 c1 c2) (abs_nonneg _) h4
  · rw [φmm, abs_mul, abs_of_nonneg h1, mul_assoc]
    exact mul_le_mul hl.2 (two h2 hm.2 b1 b2 d1 d2) (abs_nonneg _) h3
  · have k1 : lam * gw (fun u => u) lam mu t ≤ l1 * (t * g l0 m0 t) :=
      mul_le_mul hl.2 (a2.trans (mul_le_mul_of_nonneg_left G0 ht)) a1 h3
    have k2 : mu * gw (fun u => t - u) lam mu t ≤ m1 * (t * g l0 m0 t) :=
      mul_le_mul hm.2 (b2.trans (mul_le_mul_of_nonneg_left G0 ht)) b1 h4
    have k3 : lam * mu * glm lam mu t ≤ l1 * m1 * (t ^ 2 * g l0 m0 t) :=
      mul_le_mul (mul_le_mul hl.2 hm.2 h2 h3) (e2.trans (mul_le_mul_of_nonneg_left G0 (sq_nonneg t))) e1 (mul_nonneg h3 h4)
    have k4 := mul_nonneg h1 a1
    have k5 := mul_nonneg h2 b1
    have k6 : 0 ≤ lam * mu * glm lam mu t := mul_nonneg (mul_nonneg h1 h2) e1
    have k7 := mul_nonneg h3 (mul_nonneg ht G2)
    have k8 := mul_nonneg h4 (mul_nonneg ht G2)
    have k9 := mul_nonneg (mul_nonneg h3 h4) (mul_nonneg (sq_nonneg t) G2)
    unfold φlm gl gm
    rw [abs_le]; constructor <;> nlinarith

end Surpyval.MultistateIllness

#print axioms Surpyval.MultistateIllness.illness_box_near
#print axioms Surpyval.MultistateIllness.illness_box_sizes
