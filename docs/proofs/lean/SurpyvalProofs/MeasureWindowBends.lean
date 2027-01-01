import SurpyvalProofs.MeasureWindowEdges
import SurpyvalProofs.MeasureWindowKappa

/-!
# Units seen through windows: the second derivatives of the sum of squares

Theorem 36b, parts 1 and 2, of `docs/proofs/other_measures.rst` (section "Units seen through windows"), for the two-parameter Weibull: the formulas. The points, the
coordinates `(h, β)`, the chance `chanceAt` and the sum `squaresAt` are those of `MeasureWindowCorners.lean`, and the slopes `slopeH` (by `h`), `slopeB` (by `β`) and the
second derivatives `bendHH`, `bendHB`, `bendBB` those of `MeasureWindowCells.lean`. `κ`, `κ'` and `κ''` are `kappa`, `kappa1` and `kappa2` of `MeasureWindowKappa.lean`. The
page has the ages on the log scale: its `x - P` is `log (x / P)` here, and its start at minus infinity is the age 0.

* `logSlope` and `logBend` are the two slopes of `log ρ` by `β` (`log_rho_slopes`), with `1 / β` in them for a point with a start where the first start is 0. `rhoBy k` is the
  `k`-th slope of `ρ` itself for such a point (`rhoBy_zero`, `rhoBy_slope`).
* `slopes_without_an_end` and `slopes_with_an_end` (part 1): the two slopes and the three second derivatives of the chance, by the slopes of `log ρ` and `log σ`.
  `slopes_by_rho_itself` and `slopes_by_rho_itself_with_an_end`: the same by those of `ρ` and `σ`.
* `squares_slopes` (part 2): those of `S`, by those of the chances.

They hold for `h = 0` and for `β = 0` too, but for those with `1 / β` in them, which ask for `β > 0`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowBends

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowKappa MeasureWindowEdges

set_option linter.unusedSectionVars false

/-! ## The five slopes of a function of `(h, β)` -/

/-- `Fh` and `Fb` are the slopes of `F` by `h` and by `β`, and `Fhh`, `Fhb` and `Fbb` the second ones, at every `h` and at the `β` in `U`. -/
structure Jets (U : Set ℝ) (F Fh Fb Fhh Fhb Fbb : ℝ → ℝ → ℝ) : Prop where
  h : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => F t β) (Fh h β) h
  b : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => F h t) (Fb h β) β
  hh : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => Fh t β) (Fhh h β) h
  hb : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => Fh h t) (Fhb h β) β
  bb : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => Fb h t) (Fbb h β) β

section Calculus

variable {U : Set ℝ} {F Fh Fb Fhh Fhb Fbb G Gh Gb Ghh Ghb Gbb : ℝ → ℝ → ℝ}

lemma Jets.congr (hU : IsOpen U) (j : Jets U G Fh Fb Fhh Fhb Fbb) (e : ∀ h, ∀ β ∈ U, F h β = G h β) : Jets U F Fh Fb Fhh Fhb Fbb where
  h := fun h β hβ => by
    have k : (fun t => F t β) = fun t => G t β := funext fun t => e t β hβ
    rw [k]; exact j.h h β hβ
  b := fun h β hβ => (j.b h β hβ).congr_of_eventuallyEq ((hU.mem_nhds hβ |> Filter.eventually_of_mem <| fun t ht => e h t ht))
  hh := j.hh
  hb := j.hb
  bb := j.bb

lemma Jets.values (hU : IsOpen U) (j : Jets U F Fh Fb Fhh Fhb Fbb) {h β : ℝ} (hβ : β ∈ U) :
    slopeH F h β = Fh h β ∧ slopeB F h β = Fb h β ∧ bendHH F h β = Fhh h β ∧ bendHB F h β = Fhb h β ∧ bendBB F h β = Fbb h β := by
  refine ⟨(j.h h β hβ).deriv, (j.b h β hβ).deriv, ?_, ?_, ?_⟩
  · have k : (fun t => slopeH F t β) = fun t => Fh t β := funext fun t => (j.h t β hβ).deriv
    rw [bendHH, k]; exact (j.hh h β hβ).deriv
  · have k : (fun t => slopeH F h t) =ᶠ[𝓝 β] fun t => Fh h t := Filter.eventually_of_mem (hU.mem_nhds hβ) fun t ht => (j.h h t ht).deriv
    rw [bendHB, k.deriv_eq]; exact (j.hb h β hβ).deriv
  · have k : (fun t => slopeB F h t) =ᶠ[𝓝 β] fun t => Fb h t := Filter.eventually_of_mem (hU.mem_nhds hβ) fun t ht => (j.b h t ht).deriv
    rw [bendBB, k.deriv_eq]; exact (j.bb h β hβ).deriv

lemma Jets.sub (j : Jets U F Fh Fb Fhh Fhb Fbb) (k : Jets U G Gh Gb Ghh Ghb Gbb) :
    Jets U (fun h β => F h β - G h β) (fun h β => Fh h β - Gh h β) (fun h β => Fb h β - Gb h β) (fun h β => Fhh h β - Ghh h β) (fun h β => Fhb h β - Ghb h β)
      (fun h β => Fbb h β - Gbb h β) :=
  ⟨fun h β hβ => (j.h h β hβ).sub (k.h h β hβ), fun h β hβ => (j.b h β hβ).sub (k.b h β hβ), fun h β hβ => (j.hh h β hβ).sub (k.hh h β hβ),
    fun h β hβ => (j.hb h β hβ).sub (k.hb h β hβ), fun h β hβ => (j.bb h β hβ).sub (k.bb h β hβ)⟩

/-- A number that depends on `β` alone is added. -/
lemma Jets.add_line {l l1 l2 : ℝ → ℝ} (j : Jets U F Fh Fb Fhh Fhb Fbb) (d1 : ∀ β ∈ U, HasDerivAt l (l1 β) β) (d2 : ∀ β ∈ U, HasDerivAt l1 (l2 β) β) :
    Jets U (fun h β => F h β + l β) Fh (fun h β => Fb h β + l1 β) Fhh Fhb (fun h β => Fbb h β + l2 β) :=
  ⟨fun h β hβ => (j.h h β hβ).add_const _, fun h β hβ => (j.b h β hβ).add (d1 β hβ), j.hh, j.hb, fun h β hβ => (j.bb h β hβ).add (d2 β hβ)⟩

/-- The slopes of `exp L`: `F L_h`, `F L_β`, `F (L_hh + L_h ^ 2)`, `F (L_hβ + L_h L_β)` and `F (L_ββ + L_β ^ 2)`. -/
lemma Jets.exp (j : Jets U F Fh Fb Fhh Fhb Fbb) :
    Jets U (fun h β => exp (F h β)) (fun h β => exp (F h β) * Fh h β) (fun h β => exp (F h β) * Fb h β) (fun h β => exp (F h β) * (Fhh h β + Fh h β ^ 2))
      (fun h β => exp (F h β) * (Fhb h β + Fh h β * Fb h β)) fun h β => exp (F h β) * (Fbb h β + Fb h β ^ 2) :=
  ⟨fun h β hβ => (j.h h β hβ).exp, fun h β hβ => (j.b h β hβ).exp, fun h β hβ => ((j.h h β hβ).exp.mul (j.hh h β hβ)).congr_deriv (by ring),
    fun h β hβ => ((j.b h β hβ).exp.mul (j.hb h β hβ)).congr_deriv (by ring), fun h β hβ => ((j.b h β hβ).exp.mul (j.bb h β hβ)).congr_deriv (by ring)⟩

variable {r r1 r2 : ℝ → ℝ} (d1 : ∀ β ∈ U, HasDerivAt r (r1 β) β) (d2 : ∀ β ∈ U, HasDerivAt r1 (r2 β) β)
include d1 d2

/-- The slopes of `1 - exp (-h ρ)`, by those of `ρ`. -/
lemma jets_gone : Jets U (fun h β => gone (h * r β)) (fun h β => r β * exp (-(h * r β))) (fun h β => h * r1 β * exp (-(h * r β)))
    (fun h β => -(r β ^ 2) * exp (-(h * r β))) (fun h β => r1 β * exp (-(h * r β)) * (1 - h * r β)) fun h β => (h * r2 β - (h * r1 β) ^ 2) * exp (-(h * r β)) := by
  have eh : ∀ h β, HasDerivAt (fun t => Real.exp (-(t * r β))) (Real.exp (-(h * r β)) * -(1 * r β)) h := fun h β => ((hasDerivAt_id h).mul_const (r β)).neg.exp
  have eb : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => Real.exp (-(h * r t))) (Real.exp (-(h * r β)) * -(h * r1 β)) β := fun h β hβ => ((d1 β hβ).const_mul h).neg.exp
  exact ⟨fun h β _ => ((eh h β).const_sub 1).congr_deriv (by ring), fun h β hβ => ((eb h β hβ).const_sub 1).congr_deriv (by ring),
    fun h β _ => ((eh h β).const_mul (r β)).congr_deriv (by ring), fun h β hβ => ((d1 β hβ).mul (eb h β hβ)).congr_deriv (by ring),
    fun h β hβ => (((d2 β hβ).const_mul h).mul (eb h β hβ)).congr_deriv (by ring)⟩

/-- The slopes of `κ (h ρ)`, by those of `ρ`. -/
lemma jets_kappa : Jets U (fun h β => kappa (h * r β)) (fun h β => r β * kappa1 (h * r β)) (fun h β => kappa1 (h * r β) * (h * r1 β))
    (fun h β => r β ^ 2 * kappa2 (h * r β)) (fun h β => r1 β * (kappa1 (h * r β) + h * r β * kappa2 (h * r β)))
    fun h β => kappa2 (h * r β) * (h * r1 β) ^ 2 + kappa1 (h * r β) * (h * r2 β) := by
  have lh : ∀ h β, HasDerivAt (fun t => t * r β) (1 * r β) h := fun h β => (hasDerivAt_id h).mul_const (r β)
  have lb : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => h * r t) (h * r1 β) β := fun h β hβ => (d1 β hβ).const_mul h
  have k1h : ∀ h β, HasDerivAt (fun t => kappa1 (t * r β)) (kappa2 (h * r β) * (1 * r β)) h := fun h β => HasDerivAt.comp (h₂ := kappa1) h (hasDerivAt_kappa1 (h * r β)) (lh h β)
  have k1b : ∀ h, ∀ β ∈ U, HasDerivAt (fun t => kappa1 (h * r t)) (kappa2 (h * r β) * (h * r1 β)) β := fun h β hβ =>
    HasDerivAt.comp (h₂ := kappa1) β (hasDerivAt_kappa1 (h * r β)) (lb h β hβ)
  exact ⟨fun h β _ => (HasDerivAt.comp (h₂ := kappa) h (hasDerivAt_kappa (h * r β)) (lh h β)).congr_deriv (by ring), fun h β hβ => HasDerivAt.comp (h₂ := kappa) β (hasDerivAt_kappa (h * r β)) (lb h β hβ),
    fun h β _ => ((k1h h β).const_mul (r β)).congr_deriv (by ring), fun h β hβ => ((d1 β hβ).mul (k1b h β hβ)).congr_deriv (by ring),
    fun h β hβ => ((k1b h β hβ).mul ((d2 β hβ).const_mul h)).congr_deriv (by ring)⟩

end Calculus

/-! ## `ρ` and the slopes of its log -/

section Rho

variable {A P a x u v β h : ℝ}

/-- `v ^ β - u ^ β = v ^ β · β s · exp (κ (β s))` with `s = log (v / u)`. -/
lemma pow_diff (hu : 0 < u) (hv : 0 < v) (β : ℝ) : v ^ β - u ^ β = exp (β * log v) * (β * log (v / u) * exp (kappa (β * log (v / u)))) := by
  rw [mul_exp_kappa, rpow_def_of_pos hv, rpow_def_of_pos hu, mul_sub, mul_one, ← exp_add, log_div hv.ne' hu.ne', mul_comm (log v), mul_comm (log u)]
  congr 2; ring

/-- **The log of `ρ`**, with a first start `A` above 0: `β log (v / P) + κ (β log (v / u)) - κ (β log (P / A)) + log (log (v / u) / log (P / A))`, at `β = 0` too. -/
theorem rho_by_kappa (hA : 0 < A) (hP : A < P) (hu : A ≤ u) (huv : u < v) (β : ℝ) :
    rho A P β u v = exp (β * log (v / P) + kappa (β * log (v / u)) - kappa (β * log (P / A)) + log (log (v / u) / log (P / A))) := by
  have u0 := hA.trans_le hu
  have v0 := u0.trans huv
  have P0 := hA.trans hP
  have s0 : 0 < log (v / u) := log_pos ((one_lt_div u0).mpr huv)
  have L0 : 0 < log (P / A) := log_pos ((one_lt_div hA).mpr hP)
  have e : exp (β * log (v / P) + kappa (β * log (v / u)) - kappa (β * log (P / A)) + log (log (v / u) / log (P / A))) =
      exp (β * log v) * exp (kappa (β * log (v / u))) * log (v / u) / (exp (β * log P) * exp (kappa (β * log (P / A))) * log (P / A)) := by
    rw [exp_add, exp_sub, exp_add, exp_log (div_pos s0 L0), log_div v0.ne' P0.ne', mul_sub, exp_sub]
    have := (exp_pos (β * log P)).ne'; have := (exp_pos (kappa (β * log (P / A)))).ne'; have := L0.ne'
    field_simp
  rw [e, rho, ite_eq_right hA.ne']
  split_ifs with h
  · simp [h, kappa_zero]
  · rw [pow_diff u0 v0, pow_diff hA P0]
    have := (exp_pos (β * log P)).ne'; have := (exp_pos (kappa (β * log (P / A)))).ne'; have := L0.ne'
    field_simp

/-- With `A = 0` and a start `u` above 0, `ρ = exp (β log (v / P)) - exp (β log (u / P))`, at `β = 0` too. -/
theorem rho_itself (hP : 0 < P) (hu : 0 < u) (huv : u < v) (β : ℝ) : rho 0 P β u v = exp (β * log (v / P)) - exp (β * log (u / P)) := by
  have v0 := hu.trans huv
  rcases eq_or_ne β 0 with h | h
  · simp [rho, h, hu.ne']
  · rw [rho, ite_eq_right h, zero_rpow h, sub_zero, rpow_def_of_pos v0, rpow_def_of_pos hu, rpow_def_of_pos hP, sub_div, ← exp_sub, ← exp_sub, log_div v0.ne' hP.ne', log_div hu.ne' hP.ne']
    congr 2 <;> ring

/-- With `A = 0` and no start, `ρ = exp (β log (v / P))`. -/
theorem rho_no_start (hP : 0 < P) (hv : 0 < v) (β : ℝ) : rho 0 P β 0 v = exp (β * log (v / P)) := by
  rcases eq_or_ne β 0 with h | h
  · simp [rho, h]
  · rw [rho, ite_eq_right h, zero_rpow h, sub_zero, sub_zero, rpow_def_of_pos hv, rpow_def_of_pos hP, ← exp_sub, log_div hv.ne' hP.ne']
    congr 1; ring

/-- The slope of `log ρ` by `β`: with `A > 0` it is `log (v / P) + s κ' (β s) - L κ' (β L)`, where `s = log (v / u)` and `L = log (P / A)`; with `A = 0` it is
`log (v / P) + s κ' (β s) + 1 / β` for a point with a start, and `log (v / P)` for one without. -/
noncomputable def logSlope (A P u v β : ℝ) : ℝ :=
  if A = 0 then if u = 0 then log (v / P) else log (v / P) + log (v / u) * kappa1 (β * log (v / u)) + 1 / β
  else log (v / P) + (log (v / u) * kappa1 (β * log (v / u)) - log (P / A) * kappa1 (β * log (P / A)))

/-- The second derivative of `log ρ` by `β`: `s ^ 2 κ'' (β s) - L ^ 2 κ'' (β L)`, and with `A = 0` it is `s ^ 2 κ'' (β s) - 1 / β ^ 2` for a point with a start and 0 for
one without. -/
noncomputable def logBend (A P u v β : ℝ) : ℝ :=
  if A = 0 then if u = 0 then 0 else log (v / u) ^ 2 * kappa2 (β * log (v / u)) - 1 / β ^ 2
  else log (v / u) ^ 2 * kappa2 (β * log (v / u)) - log (P / A) ^ 2 * kappa2 (β * log (P / A))

/-- The `β` at which the log of `ρ` has slopes: all of them, but those above 0 for a point with a start where the first start `A` is 0. -/
def Sloped (A a : ℝ) : Set ℝ := {β | A = 0 → 0 < a → 0 < β}

lemma sloped_open : IsOpen (Sloped A a) := by
  by_cases h : A = 0 ∧ 0 < a
  · have e : Sloped A a = Ioi 0 := by ext β; exact ⟨fun k => k h.1 h.2, fun k _ _ => k⟩
    rw [e]; exact isOpen_Ioi
  · have e : Sloped A a = univ := by ext β; exact ⟨fun _ => mem_univ _, fun _ h1 h2 => absurd ⟨h1, h2⟩ h⟩
    rw [e]; exact isOpen_univ

lemma pos_sloped (hβ : 0 < β) : β ∈ Sloped A a := fun _ _ => hβ

lemma line_kappa1 (s β : ℝ) : HasDerivAt (fun β => s * kappa1 (β * s)) (s ^ 2 * kappa2 (β * s)) β :=
  ((HasDerivAt.comp (h₂ := kappa1) β (hasDerivAt_kappa1 (β * s)) ((hasDerivAt_id β).mul_const s)).const_mul s).congr_deriv (by ring)

lemma line_kappa (s β : ℝ) : HasDerivAt (fun β => kappa (β * s)) (s * kappa1 (β * s)) β :=
  (HasDerivAt.comp (h₂ := kappa) β (hasDerivAt_kappa (β * s)) ((hasDerivAt_id β).mul_const s)).congr_deriv (by ring)

/-- `logBend` is the slope of `logSlope`. -/
lemma logSlope_slope (hu : 0 ≤ u) (hβ : β ∈ Sloped A u) : HasDerivAt (logSlope A P u v) (logBend A P u v β) β := by
  unfold logSlope logBend
  split_ifs with h1 h2
  · exact hasDerivAt_const _ _
  · have b0 := hβ h1 (lt_of_le_of_ne hu (Ne.symm h2))
    have k := ((line_kappa1 (log (v / u)) β).const_add (log (v / P))).add (hasDerivAt_inv b0.ne')
    simp only [one_div]
    exact k.congr_deriv (by ring)
  · exact ((line_kappa1 _ β).sub (line_kappa1 _ β)).const_add _

/-- **The slope of `ρ`** is `ρ` times `logSlope`, and `ρ` is above 0. -/
lemma rho_slope (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (huv : u < v) (hβ : β ∈ Sloped A u) :
    0 < rho A P β u v ∧ HasDerivAt (fun β => rho A P β u v) (rho A P β u v * logSlope A P u v β) β := by
  rcases hA.eq_or_lt with rfl | hA
  · rcases hu.eq_or_lt with rfl | hu
    · have e : (fun β => rho 0 P β 0 v) = fun β => exp (β * log (v / P)) := funext fun β => rho_no_start hP huv β
      rw [logSlope, ite_eq_left rfl, ite_eq_left rfl, e, rho_no_start hP huv]
      exact ⟨exp_pos _, ((hasDerivAt_id β).mul_const (log (v / P))).exp.congr_deriv (by simp)⟩
    · have b0 := hβ rfl hu
      have v0 := hu.trans huv
      refine ⟨rho_pos le_rfl hP b0 hu.le huv, ?_⟩
      have e : (fun β => rho 0 P β u v) = fun β => exp (β * log (v / P)) - exp (β * log (u / P)) := funext fun β => rho_itself hP hu huv β
      rw [e, rho_itself hP hu huv, logSlope, ite_eq_left rfl, ite_eq_right hu.ne']
      have k := ((hasDerivAt_id β).mul_const (log (v / P))).exp.sub ((hasDerivAt_id β).mul_const (log (u / P))).exp
      refine k.congr_deriv ?_
      have s0 : 0 < log (v / u) := log_pos ((one_lt_div hu).mpr huv)
      have t0 := (mul_pos b0 s0).ne'
      have es : log (v / u) = log (v / P) - log (u / P) := by rw [log_div v0.ne' hu.ne', log_div v0.ne' hP.ne', log_div hu.ne' hP.ne']; ring
      have ev : exp (β * log (v / P)) = exp (β * log (u / P)) * exp (β * log (v / u)) := by rw [← exp_add, es]; congr 1; ring
      have n1 := expm1_ne t0
      rw [kappa1_of_ne t0]
      have e1 : log (v / u) * (1 / (exp (β * log (v / u)) - 1) - 1 / (β * log (v / u))) + 1 / β = log (v / u) / (exp (β * log (v / u)) - 1) := by
        have := b0.ne'; have := s0.ne'
        field_simp; ring
      rw [add_assoc, e1]
      simp only [id, one_mul]
      rw [ev]
      have e2 : log (v / P) = log (v / u) + log (u / P) := by rw [es]; ring
      rw [e2]
      field_simp; ring
  · have e : (fun β => rho A P β u v) = fun β => exp (β * log (v / P) + kappa (β * log (v / u)) - kappa (β * log (P / A)) + log (log (v / u) / log (P / A))) :=
      funext fun β => rho_by_kappa hA hP hu huv β
    rw [logSlope, ite_eq_right hA.ne', e, rho_by_kappa hA hP hu huv]
    refine ⟨exp_pos _, ?_⟩
    have k := ((((hasDerivAt_id β).mul_const (log (v / P))).add (line_kappa (log (v / u)) β)).sub (line_kappa (log (P / A)) β)).add_const
      (log (log (v / u) / log (P / A)))
    exact k.exp.congr_deriv (by simp only [id, Pi.add_apply, Pi.sub_apply]; ring)

/-- **The slopes of `log ρ` by `β`** are `logSlope` and `logBend`. -/
theorem log_rho_slopes (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (huv : u < v) (hβ : β ∈ Sloped A u) :
    HasDerivAt (fun β => log (rho A P β u v)) (logSlope A P u v β) β ∧ HasDerivAt (logSlope A P u v) (logBend A P u v β) β := by
  obtain ⟨p, d⟩ := rho_slope hA hP hu huv hβ
  exact ⟨(d.log p.ne').congr_deriv (by rw [mul_div_cancel_left₀ _ p.ne']), logSlope_slope (hA.trans hu) hβ⟩

lemma rho_slope2 (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (huv : u < v) (hβ : β ∈ Sloped A u) :
    HasDerivAt (fun β => rho A P β u v * logSlope A P u v β) (rho A P β u v * (logBend A P u v β + logSlope A P u v β ^ 2)) β :=
  ((rho_slope hA hP hu huv hβ).2.mul (logSlope_slope (hA.trans hu) hβ)).congr_deriv (by ring)

end Rho

/-! ## The slopes of a chance -/

section Chance

variable {A P a x b β h ρ σ r₁ r₂ s₁ s₂ ρ₁ ρ₂ σ₁ σ₂ l₁ l₂ : ℝ}

/-- `σ · (ρ / σ) = ρ`, at every `β`. -/
lemma rho_part (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : x < b) (β : ℝ) : rho A P β a b * part β a x b = rho A P β a x := by
  rcases eq_or_ne β 0 with rfl | h
  · exact rho_mul_part hA hP le_rfl ha hx hb.le
  · have n : b ^ β - a ^ β ≠ 0 := by
      have b0 := (hA.trans ha).trans_lt (hx.trans hb)
      rcases (hA.trans ha).eq_or_lt with rfl | a0
      · rw [zero_rpow h, sub_zero]; exact (rpow_pos_of_pos b0 β).ne'
      · rw [pow_diff a0 b0]
        exact mul_ne_zero (exp_pos _).ne' (mul_ne_zero (mul_ne_zero h (log_pos ((one_lt_div a0).mpr (hx.trans hb))).ne') (exp_pos _).ne')
    rw [rho, rho, part, ite_eq_right h, ite_eq_right h, ite_eq_right h, div_mul_div_comm, mul_comm (P ^ β - A ^ β), mul_div_mul_left _ _ n]

/-- The chance by `κ`: `(ρ / σ) exp (κ (h ρ) - κ (h σ))`, at `h = 0` and `β = 0` too. -/
lemma chance_by_kappa (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : x < b) (h β : ℝ) :
    chanceAt A P h β a x (b : ℝ) = part β a x b * exp (kappa (h * rho A P β a x) - kappa (h * rho A P β a b)) := by
  have e : ∀ E q : ℝ, byShare E q = q * exp (kappa (E * q) - kappa E) := fun E q => by
    rw [byShare]
    split_ifs with hE
    · simp [hE]
    · rw [gone, gone, ← mul_exp_kappa, ← mul_exp_kappa, exp_sub]
      have := (exp_pos (kappa E)).ne'
      field_simp
  rw [chanceAt_real, e, mul_assoc, rho_part hA hP ha hx hb]

/-- **Theorem 36b, part 1, without an end.** `ρ` is the share of `h` between the start and the age, and `r₁` and `r₂` are the slopes of its log by `β`
(`log_rho_slopes`). Then the slopes of `F = 1 - exp (-h ρ)` by `h` and by `β`, and the second ones by `h` twice, by both and by `β` twice, are these. (`h` can be 0, and
so can `β` unless the first start is 0 and that of the point is not.) -/
theorem slopes_without_an_end (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hβ : A = 0 → 0 < a → 0 < β) (h : ℝ) (eρ : ρ = rho A P β a x)
    (e₁ : r₁ = logSlope A P a x β) (e₂ : r₂ = logBend A P a x β) :
    let F := fun h β => chanceAt A P h β a x ⊤
    F h β = 1 - exp (-(h * ρ)) ∧ slopeH F h β = ρ * exp (-(h * ρ)) ∧ slopeB F h β = h * ρ * exp (-(h * ρ)) * r₁ ∧ bendHH F h β = -ρ * (ρ * exp (-(h * ρ))) ∧
      bendHB F h β = ρ * exp (-(h * ρ)) * r₁ * (1 - h * ρ) ∧ bendBB F h β = h * ρ * exp (-(h * ρ)) * (r₂ + r₁ ^ 2 * (1 - h * ρ)) := by
  subst eρ e₁ e₂
  obtain ⟨v1, v2, v3, v4, v5⟩ := (jets_gone (fun β hβ => (rho_slope hA hP ha hx hβ).2) fun β hβ => rho_slope2 hA hP ha hx hβ).values sloped_open (h := h) hβ
  refine ⟨rfl, v1, v2.trans (by ring), v3.trans (by ring), v4.trans (by ring), v5.trans (by ring)⟩

/-- **Theorem 36b, part 1, with an end.** `ρ` and `σ` are the shares of `h` from the start to the age and to the end, `r₁`, `r₂`, `s₁` and `s₂` the slopes of their logs by
`β`. Then `F = exp L` with `L = κ (h ρ) - κ (h σ) + log (ρ / σ)`; the slopes of `L` are `Lh`, `Lb`, `Lhh`, `Lhb` and `Lbb`; and those of `F` are `F Lh`, `F Lb`,
`F (Lhh + Lh ^ 2)`, `F (Lhb + Lh Lb)` and `F (Lbb + Lb ^ 2)`. -/
theorem slopes_with_an_end (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : x < b) (hβ : A = 0 → 0 < a → 0 < β) (h : ℝ) (eρ : ρ = rho A P β a x)
    (eσ : σ = rho A P β a b) (e₁ : r₁ = logSlope A P a x β) (e₂ : r₂ = logBend A P a x β) (e₃ : s₁ = logSlope A P a b β) (e₄ : s₂ = logBend A P a b β)
    {Lh Lb Lhh Lhb Lbb f : ℝ} (ef : f = chanceAt A P h β a x (b : ℝ))
    (eh : Lh = ρ * kappa1 (h * ρ) - σ * kappa1 (h * σ)) (eb : Lb = (h * ρ * kappa1 (h * ρ) * r₁ + r₁) - (h * σ * kappa1 (h * σ) * s₁ + s₁))
    (ehh : Lhh = ρ ^ 2 * kappa2 (h * ρ) - σ ^ 2 * kappa2 (h * σ))
    (ehb : Lhb = r₁ * (ρ * kappa1 (h * ρ) + h * (ρ ^ 2 * kappa2 (h * ρ))) - s₁ * (σ * kappa1 (h * σ) + h * (σ ^ 2 * kappa2 (h * σ))))
    (ebb : Lbb = (h * ρ * kappa1 (h * ρ) * (r₁ ^ 2 + r₂) + (h * ρ) ^ 2 * kappa2 (h * ρ) * r₁ ^ 2 + r₂) -
      (h * σ * kappa1 (h * σ) * (s₁ ^ 2 + s₂) + (h * σ) ^ 2 * kappa2 (h * σ) * s₁ ^ 2 + s₂)) :
    let F := fun h β => chanceAt A P h β a x (b : ℝ)
    f = exp (kappa (h * ρ) - kappa (h * σ) + log (ρ / σ)) ∧ slopeH F h β = f * Lh ∧ slopeB F h β = f * Lb ∧ bendHH F h β = f * (Lhh + Lh ^ 2) ∧
      bendHB F h β = f * (Lhb + Lh * Lb) ∧ bendBB F h β = f * (Lbb + Lb ^ 2) := by
  have hab := hx.trans hb
  have d1 := fun β (hβ : β ∈ Sloped A a) => (rho_slope hA hP ha hx hβ).2
  have d2 := fun β (hβ : β ∈ Sloped A a) => rho_slope2 hA hP ha hx hβ
  have d3 := fun β (hβ : β ∈ Sloped A a) => (rho_slope hA hP ha hab hβ).2
  have d4 := fun β (hβ : β ∈ Sloped A a) => rho_slope2 hA hP ha hab hβ
  have l1 := fun β (hβ : β ∈ Sloped A a) => (log_rho_slopes hA hP ha hx hβ).1.fun_sub (log_rho_slopes hA hP ha hab hβ).1
  have l2 := fun β (hβ : β ∈ Sloped A a) => (log_rho_slopes hA hP ha hx hβ).2.fun_sub (log_rho_slopes hA hP ha hab hβ).2
  have is : ∀ h, ∀ β ∈ Sloped A a, chanceAt A P h β a x (b : ℝ) =
      exp (kappa (h * rho A P β a x) - kappa (h * rho A P β a b) + (log (rho A P β a x) - log (rho A P β a b))) := fun h β hβ => by
    have p1 := (rho_slope hA hP ha hx hβ).1
    have p2 := (rho_slope hA hP ha hab hβ).1
    rw [chance_by_kappa hA hP ha hx hb, exp_add, ← log_div p1.ne' p2.ne', exp_log (div_pos p1 p2), ← rho_part hA hP ha hx hb, mul_div_cancel_left₀ _ p2.ne', mul_comm]
  obtain ⟨v1, v2, v3, v4, v5⟩ := ((((jets_kappa d1 d2).sub (jets_kappa d3 d4)).add_line l1 l2).exp.congr sloped_open is).values sloped_open (h := h) hβ
  have p1 := (rho_slope hA hP ha hx hβ).1
  have p2 := (rho_slope hA hP ha hab hβ).1
  have is' := is h β hβ
  rw [← is'] at v1 v2 v3 v4 v5
  rw [← log_div p1.ne' p2.ne'] at is'
  subst eρ eσ e₁ e₂ e₃ e₄ ef
  refine ⟨is', v1.trans (by rw [eh]), v2.trans ?_, v3.trans ?_, v4.trans ?_, v5.trans ?_⟩
  · rw [eb]; ring
  · rw [ehh, eh]
  · rw [ehb, eh, eb]; ring
  · rw [ebb, eb]; ring

/-- `∂ ^ k ρ / ∂ β ^ k = log (v / P) ^ k exp (β log (v / P)) - log (u / P) ^ k exp (β log (u / P))` for a point with a start where the first start is 0. -/
noncomputable def rhoBy (k : ℕ) (P u v β : ℝ) : ℝ := log (v / P) ^ k * exp (β * log (v / P)) - log (u / P) ^ k * exp (β * log (u / P))

/-- For `k = 0` it is `ρ`. -/
theorem rhoBy_zero (hP : 0 < P) {u v : ℝ} (hu : 0 < u) (huv : u < v) (β : ℝ) : rho 0 P β u v = rhoBy 0 P u v β := by
  rw [rho_itself hP hu huv, rhoBy, pow_zero, pow_zero, one_mul, one_mul]

/-- **Each is the slope of the one before.** -/
theorem rhoBy_slope (k : ℕ) (P u v β : ℝ) : HasDerivAt (rhoBy k P u v) (rhoBy (k + 1) P u v β) β := by
  have e : ∀ c : ℝ, HasDerivAt (fun β => c ^ k * exp (β * c)) (c ^ (k + 1) * exp (β * c)) β := fun c =>
    (((hasDerivAt_id β).mul_const c).exp.const_mul (c ^ k)).congr_deriv (by simp only [id]; ring)
  exact (e _).sub (e _)

/-- **Theorem 36b, part 1, by `ρ` itself, without an end**: for a point with a start where the first start is 0, and every `β`, 0 too. `ρ₁` and `ρ₂` are the slopes of
`ρ`, not of its log. -/
theorem slopes_by_rho_itself (hP : 0 < P) (ha : 0 < a) (hx : a < x) (h β : ℝ) (eρ : ρ = rho 0 P β a x) (e₁ : ρ₁ = rhoBy 1 P a x β) (e₂ : ρ₂ = rhoBy 2 P a x β) :
    let F := fun h β => chanceAt 0 P h β a x ⊤
    slopeH F h β = ρ * exp (-(h * ρ)) ∧ slopeB F h β = h * ρ₁ * exp (-(h * ρ)) ∧ bendHH F h β = -(ρ ^ 2) * exp (-(h * ρ)) ∧
      bendHB F h β = ρ₁ * exp (-(h * ρ)) * (1 - h * ρ) ∧ bendBB F h β = (h * ρ₂ - (h * ρ₁) ^ 2) * exp (-(h * ρ)) := by
  subst eρ e₁ e₂
  have e : rhoBy 0 P a x = fun β => rho 0 P β a x := funext fun β => (rhoBy_zero hP ha hx β).symm
  have d1 : ∀ β ∈ (univ : Set ℝ), HasDerivAt (fun β => rho 0 P β a x) (rhoBy 1 P a x β) β := fun β _ => e ▸ rhoBy_slope 0 P a x β
  exact (jets_gone d1 fun β _ => rhoBy_slope 1 P a x β).values isOpen_univ (h := h) (mem_univ β)

/-- **Theorem 36b, part 1, by `ρ` and `σ` themselves, with an end.** `l₁` and `l₂` are the slopes of `log (ρ / σ)`, which are `log (x / b) + s κ' (β s) - t κ' (β t)` and
`s ^ 2 κ'' (β s) - t ^ 2 κ'' (β t)` with `s = log (x / a)` and `t = log (b / a)`. -/
theorem slopes_by_rho_itself_with_an_end (hP : 0 < P) (ha : 0 < a) (hx : a < x) (hb : x < b) (h β : ℝ) (eρ : ρ = rho 0 P β a x) (eσ : σ = rho 0 P β a b)
    (e₁ : ρ₁ = rhoBy 1 P a x β) (e₂ : ρ₂ = rhoBy 2 P a x β) (e₃ : σ₁ = rhoBy 1 P a b β) (e₄ : σ₂ = rhoBy 2 P a b β)
    (e₅ : l₁ = log (x / b) + (log (x / a) * kappa1 (β * log (x / a)) - log (b / a) * kappa1 (β * log (b / a))))
    (e₆ : l₂ = log (x / a) ^ 2 * kappa2 (β * log (x / a)) - log (b / a) ^ 2 * kappa2 (β * log (b / a)))
    {Lh Lb Lhh Lhb Lbb f : ℝ} (ef : f = chanceAt 0 P h β a x (b : ℝ))
    (eh : Lh = ρ * kappa1 (h * ρ) - σ * kappa1 (h * σ)) (eb : Lb = kappa1 (h * ρ) * (h * ρ₁) - kappa1 (h * σ) * (h * σ₁) + l₁)
    (ehh : Lhh = ρ ^ 2 * kappa2 (h * ρ) - σ ^ 2 * kappa2 (h * σ))
    (ehb : Lhb = ρ₁ * (kappa1 (h * ρ) + h * ρ * kappa2 (h * ρ)) - σ₁ * (kappa1 (h * σ) + h * σ * kappa2 (h * σ)))
    (ebb : Lbb = (kappa2 (h * ρ) * (h * ρ₁) ^ 2 + kappa1 (h * ρ) * (h * ρ₂)) - (kappa2 (h * σ) * (h * σ₁) ^ 2 + kappa1 (h * σ) * (h * σ₂)) + l₂) :
    let F := fun h β => chanceAt 0 P h β a x (b : ℝ)
    f = exp (kappa (h * ρ) - kappa (h * σ) + log (part β a x b)) ∧ slopeH F h β = f * Lh ∧ slopeB F h β = f * Lb ∧ bendHH F h β = f * (Lhh + Lh ^ 2) ∧
      bendHB F h β = f * (Lhb + Lh * Lb) ∧ bendBB F h β = f * (Lbb + Lb ^ 2) := by
  have hab := hx.trans hb
  have q0 : ∀ v, a < v → rhoBy 0 P a v = fun β => rho 0 P β a v := fun v hv => funext fun β => (rhoBy_zero hP ha hv β).symm
  have d1 : ∀ v, a < v → ∀ β ∈ (univ : Set ℝ), HasDerivAt (fun β => rho 0 P β a v) (rhoBy 1 P a v β) β := fun v hv β _ => q0 v hv ▸ rhoBy_slope 0 P a v β
  have d2 : ∀ v, ∀ β ∈ (univ : Set ℝ), HasDerivAt (rhoBy 1 P a v) (rhoBy 2 P a v β) β := fun v β _ => rhoBy_slope 1 P a v β
  have sl : ∀ β : ℝ, β ∈ Sloped a a := fun β h => absurd h ha.ne'
  have l1 := fun β (_ : β ∈ (univ : Set ℝ)) => (log_rho_slopes ha.le hab le_rfl hx (sl β)).1
  have l2 := fun β (_ : β ∈ (univ : Set ℝ)) => (log_rho_slopes ha.le hab le_rfl hx (sl β)).2
  have is : ∀ h, ∀ β ∈ (univ : Set ℝ), chanceAt 0 P h β a x (b : ℝ) =
      exp (kappa (h * rho 0 P β a x) - kappa (h * rho 0 P β a b) + log (rho a b β a x)) := fun h β _ => by
    rw [chance_by_kappa le_rfl hP ha.le hx hb, exp_add, exp_log (rho_slope ha.le hab le_rfl hx (sl β)).1, part_is_rho, mul_comm]
  obtain ⟨v1, v2, v3, v4, v5⟩ := ((((jets_kappa (d1 x hx) (d2 x)).sub (jets_kappa (d1 b hab) (d2 b))).add_line l1 l2).exp.congr isOpen_univ is).values isOpen_univ
    (h := h) (mem_univ β)
  have is' := is h β (mem_univ β)
  rw [← is'] at v1 v2 v3 v4 v5
  have k5 : l₁ = logSlope a b a x β := by rw [e₅, logSlope, ite_eq_right ha.ne']
  have k6 : l₂ = logBend a b a x β := by rw [e₆, logBend, ite_eq_right ha.ne']
  rw [← k5] at v2 v4 v5
  rw [← k6] at v5
  subst eρ eσ e₁ e₂ e₃ e₄ ef
  refine ⟨by rw [is', part_is_rho], v1.trans (by rw [eh]), v2.trans (by rw [eb]), v3.trans (by rw [ehh, eh]), v4.trans (by rw [ehb, eh, eb]), v5.trans (by rw [ebb, eb])⟩

end Chance

/-! ## The slopes of the sum of squares -/

section Sum

/-- A function of two numbers that is twice continuously differentiable has all five. -/
lemma smooth_jets {F : ℝ → ℝ → ℝ} (hF : ContDiff ℝ 2 fun z : ℝ × ℝ => F z.1 z.2) : Jets univ F (slopeH F) (slopeB F) (bendHH F) (bendHB F) (bendBB F) := by
  have hF' := hF.contDiffOn (s := univ)
  have d0 := hF.differentiable two_ne_zero
  have d1 : ∀ e : ℝ × ℝ, Differentiable ℝ fun z => fderiv ℝ (fun z : ℝ × ℝ => F z.1 z.2) z e := fun e =>
    ((hF.fderiv_right (m := 1) (by norm_num)).differentiable one_ne_zero).clm_apply (differentiable_const e)
  have sH : (fun z : ℝ × ℝ => slopeH F z.1 z.2) = fun z => fderiv ℝ (fun z : ℝ × ℝ => F z.1 z.2) z (1, 0) := funext fun z => (slopes_are isOpen_univ hF' (mem_univ z)).1
  have sB : (fun z : ℝ × ℝ => slopeB F z.1 z.2) = fun z => fderiv ℝ (fun z : ℝ × ℝ => F z.1 z.2) z (0, 1) := funext fun z => (slopes_are isOpen_univ hF' (mem_univ z)).2
  have l1 : ∀ {G : ℝ → ℝ → ℝ}, (Differentiable ℝ fun z : ℝ × ℝ => G z.1 z.2) → ∀ h β : ℝ, DifferentiableAt ℝ (fun t => G t β) h := fun {G} d h β =>
    DifferentiableAt.comp (g := fun z : ℝ × ℝ => G z.1 z.2) h (d (h, β)) (by fun_prop : DifferentiableAt ℝ (fun t : ℝ => (t, β)) h)
  have l2 : ∀ {G : ℝ → ℝ → ℝ}, (Differentiable ℝ fun z : ℝ × ℝ => G z.1 z.2) → ∀ h β : ℝ, DifferentiableAt ℝ (fun t => G h t) β := fun {G} d h β =>
    DifferentiableAt.comp (g := fun z : ℝ × ℝ => G z.1 z.2) β (d (h, β)) (by fun_prop : DifferentiableAt ℝ (fun t : ℝ => (h, t)) β)
  have dH : Differentiable ℝ fun z : ℝ × ℝ => slopeH F z.1 z.2 := sH ▸ d1 _
  have dB : Differentiable ℝ fun z : ℝ × ℝ => slopeB F z.1 z.2 := sB ▸ d1 _
  exact ⟨fun h β _ => (l1 d0 h β).hasDerivAt, fun h β _ => (l2 d0 h β).hasDerivAt, fun h β _ => (l1 dH h β).hasDerivAt, fun h β _ => (l2 dH h β).hasDerivAt,
    fun h β _ => (l2 dB h β).hasDerivAt⟩

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P : ℝ}

/-- **Theorem 36b, part 2.** With `F i h β` the chance that the law gives the point `i`, the slopes of `S = Σ w i (F i - p i) ^ 2` are `S_h = 2 Σ w (F - p) F_h` and
`S_β = 2 Σ w (F - p) F_β`, and the second ones `S_hh = 2 Σ w (F_h ^ 2 + (F - p) F_hh)`, `S_hβ = 2 Σ w (F_h F_β + (F - p) F_hβ)` and
`S_ββ = 2 Σ w (F_β ^ 2 + (F - p) F_ββ)`. -/
theorem squares_slopes (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) {F : ι → ℝ → ℝ → ℝ}
    (hF : ∀ i, F i = fun h β => chanceAt A P h β (a i) (x i) (b i)) (h β : ℝ) :
    let S := squaresAt w p a x b A P
    slopeH S h β = 2 * ∑ i, w i * ((F i h β - p i) * slopeH (F i) h β) ∧ slopeB S h β = 2 * ∑ i, w i * ((F i h β - p i) * slopeB (F i) h β) ∧
      bendHH S h β = 2 * ∑ i, w i * (slopeH (F i) h β ^ 2 + (F i h β - p i) * bendHH (F i) h β) ∧
      bendHB S h β = 2 * ∑ i, w i * (slopeH (F i) h β * slopeB (F i) h β + (F i h β - p i) * bendHB (F i) h β) ∧
      bendBB S h β = 2 * ∑ i, w i * (slopeB (F i) h β ^ 2 + (F i h β - p i) * bendBB (F i) h β) := by
  have j : ∀ i, Jets univ (F i) (slopeH (F i)) (slopeB (F i)) (bendHH (F i)) (bendHB (F i)) (bendBB (F i)) := fun i =>
    smooth_jets (by rw [hF i]; exact chance_plane hA hP (ha i) (hs.after i) (hs.before i))
  have is : squaresAt w p a x b A P = fun h β => ∑ i, w i * (F i h β - p i) ^ 2 := by funext h β; simp only [hF]; rfl
  have J : Jets univ (squaresAt w p a x b A P) (fun h β => ∑ i, 2 * (w i * ((F i h β - p i) * slopeH (F i) h β)))
      (fun h β => ∑ i, 2 * (w i * ((F i h β - p i) * slopeB (F i) h β)))
      (fun h β => ∑ i, 2 * (w i * (slopeH (F i) h β ^ 2 + (F i h β - p i) * bendHH (F i) h β)))
      (fun h β => ∑ i, 2 * (w i * (slopeH (F i) h β * slopeB (F i) h β + (F i h β - p i) * bendHB (F i) h β)))
      (fun h β => ∑ i, 2 * (w i * (slopeB (F i) h β ^ 2 + (F i h β - p i) * bendBB (F i) h β))) := by
    rw [is]
    refine ⟨fun h β u => HasDerivAt.fun_sum fun i _ => ?_, fun h β u => HasDerivAt.fun_sum fun i _ => ?_, fun h β u => HasDerivAt.fun_sum fun i _ => ?_,
      fun h β u => HasDerivAt.fun_sum fun i _ => ?_, fun h β u => HasDerivAt.fun_sum fun i _ => ?_⟩
    · exact ((((j i).h h β u).sub_const (p i)).pow 2 |>.const_mul (w i)).congr_deriv (by push_cast; ring)
    · exact ((((j i).b h β u).sub_const (p i)).pow 2 |>.const_mul (w i)).congr_deriv (by push_cast; ring)
    · exact ((((((j i).h h β u).sub_const (p i)).mul ((j i).hh h β u)).const_mul (w i)).const_mul 2).congr_deriv (by ring)
    · exact ((((((j i).b h β u).sub_const (p i)).mul ((j i).hb h β u)).const_mul (w i)).const_mul 2).congr_deriv (by ring)
    · exact ((((((j i).b h β u).sub_const (p i)).mul ((j i).bb h β u)).const_mul (w i)).const_mul 2).congr_deriv (by ring)
  simp only [Finset.mul_sum]
  exact J.values isOpen_univ (mem_univ β)

end Sum

end Surpyval.MeasureWindowBends

#print axioms Surpyval.MeasureWindowBends.rho_by_kappa
#print axioms Surpyval.MeasureWindowBends.log_rho_slopes
#print axioms Surpyval.MeasureWindowBends.slopes_without_an_end
#print axioms Surpyval.MeasureWindowBends.slopes_with_an_end
#print axioms Surpyval.MeasureWindowBends.rhoBy_slope
#print axioms Surpyval.MeasureWindowBends.slopes_by_rho_itself
#print axioms Surpyval.MeasureWindowBends.slopes_by_rho_itself_with_an_end
#print axioms Surpyval.MeasureWindowBends.squares_slopes
