import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.NormalRegression
import SurpyvalProofs.OffsetsMixturesNoBest

/-!
# The laws with a place and a scale, one set of definitions for the page

Used by the other files for `docs/proofs/offsets_mixtures.rst`. The page writes `z = a + b y` for the seven families with a
place and a scale: `y` is the age for the Normal, Logistic, Gumbel and GumbelLEV, and its log for the Weibull, LogNormal and
LogLogistic. So a family is a law of `z` (`Law`) and an axis (`Axis`). The lemmas `..._is` say that the chance and the density
made of them are those of the package, in the package's own parameters.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.OffsetsMixturesLaws

open GeneralLogConcave LS OffsetsMixturesNoBest

/-- Whether the law is one of the age or of its log. -/
inductive Axis where
  | age | logAge

/-- `y` at the age `x`. -/
noncomputable def Axis.y : Axis → ℝ → ℝ
  | .age, x => x
  | .logAge, x => log x

/-- The slope of `y` at the age `x`. -/
noncomputable def Axis.J : Axis → ℝ → ℝ
  | .age, _ => 1
  | .logAge, x => 1 / x

/-- The ages that the family can have. -/
def Axis.Has : Axis → ℝ → Prop
  | .age, _ => True
  | .logAge, x => 0 < x

/-- The ages of a row are such that the family can have, and a range has a start before its end. -/
def Axis.Allows (t : Axis) : Seen → Prop
  | .failedAt x => t.Has x
  | .running x => t.Has x
  | .failedBy x => t.Has x
  | .failedBetween a b => t.Has a ∧ a < b

lemma Axis.Has.mono {t : Axis} {x x' : ℝ} (h : t.Has x) (hx : x < x') : t.Has x' := by
  cases t
  · trivial
  · exact lt_trans h hx

lemma Axis.y_lt {t : Axis} {x x' : ℝ} (h : t.Has x) (hx : x < x') : t.y x < t.y x' := by
  cases t
  · exact hx
  · exact log_lt_log h hx

lemma Axis.J_pos {t : Axis} {x : ℝ} (h : t.Has x) : 0 < t.J x := by
  cases t
  · exact one_pos
  · exact one_div_pos.mpr h

/-- The chance to have failed by the age `x`, for the law `F` of `z = a + b y`. -/
noncomputable def lineF (F : ℝ → ℝ) (t : Axis) (a b x : ℝ) : ℝ := F (a + b * t.y x)

/-- Its density at the age `x`. -/
noncomputable def linef (g : ℝ → ℝ) (t : Axis) (a b x : ℝ) : ℝ := b * g (a + b * t.y x) * t.J x

/-- No row that the family can have has the chance or density 0. -/
lemma chance_pos {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) {t : Axis} {a b : ℝ} (hb : 0 < b) {s : Seen} (hs : t.Allows s) :
    0 < seenChance (lineF F t a b) (linef g t a b) s := by
  cases s with
  | failedAt x => exact mul_pos (mul_pos hb (h.pos _)) (Axis.J_pos hs)
  | running x => exact sub_pos.mpr (h.F_lt_one _)
  | failedBy x => exact h.F_pos _
  | failedBetween p q =>
    refine sub_pos.mpr (h.strictMono ?_)
    have := mul_lt_mul_of_pos_left (Axis.y_lt hs.1 hs.2) hb
    linarith

/-! ## The four laws -/

/-- The laws of `z`: the normal, the smallest extreme value (Gumbel, and Weibull in the log), the largest one (GumbelLEV) and
the logistic. -/
inductive Law where
  | normal | smallest | largest | logistic

/-- The chance of `z` or less. -/
noncomputable def Law.F : Law → ℝ → ℝ
  | .normal, z => area z / allArea
  | .smallest, z => 1 - exp (-exp z)
  | .largest, z => exp (-exp (-z))
  | .logistic, z => (1 + exp (-z))⁻¹

/-- The density. -/
noncomputable def Law.g : Law → ℝ → ℝ
  | .normal, z => bell z / allArea
  | .smallest, z => exp (z - exp z)
  | .largest, z => exp (-z - exp (-z))
  | .logistic, z => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)

/-- The slope of the log of the density. -/
noncomputable def Law.ψ : Law → ℝ → ℝ
  | .normal, z => -z
  | .smallest, z => 1 - exp z
  | .largest, z => exp (-z) - 1
  | .logistic, z => 1 - 2 * (1 + exp (-z))⁻¹

/-- Each of them has a log-concave density. -/
lemma Law.ok (l : Law) : LogConcaveLaw l.F l.g l.ψ := by
  cases l with
  | normal =>
    have h := normal_law
    rw [← allArea_eq] at h
    have e : (fun z => ∫ u in Iic z, exp (-u ^ 2 / 2) / allArea) = Law.F .normal := by
      funext z; exact integral_div _ _
    rw [e] at h; exact h
  | smallest => exact sev_law
  | largest =>
    have h := sev_law.flip
    have e1 : (fun z : ℝ => 1 - (1 - exp (-exp (-z)))) = Law.F .largest := by funext z; simp [Law.F]
    have e2 : (fun z : ℝ => -(1 - exp (-z))) = Law.ψ .largest := by funext z; simp [Law.ψ]
    rw [e1, e2] at h; exact h
  | logistic => exact logistic_law

/-- The slope of the log density falls strictly for each. -/
lemma Law.falls (l : Law) : StrictAnti l.ψ := by
  intro x y hxy
  cases l with
  | normal => exact neg_lt_neg hxy
  | smallest => exact sub_lt_sub_left (exp_lt_exp.2 hxy) 1
  | largest => exact sub_lt_sub_right (exp_lt_exp.2 (neg_lt_neg hxy)) 1
  | logistic =>
    have h1 : 0 < 1 + exp (-y) := by positivity
    have : (1 + exp (-x))⁻¹ < (1 + exp (-y))⁻¹ :=
      inv_strictAnti₀ h1 (add_lt_add_right (exp_lt_exp.2 (neg_lt_neg hxy)) 1)
    simp only [Law.ψ]; linarith

/-! ## They are the package's families -/

lemma pow_is {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    (x / alpha) ^ beta = exp (-(beta * log alpha) + beta * log x) := by
  rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne']; congr 1; ring

/-- The Weibull with the scale `alpha` and the shape `beta`. -/
lemma weibull_is {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    lineF (Law.F .smallest) .logAge (-(beta * log alpha)) beta x = weibF alpha beta x ∧
      linef (Law.g .smallest) .logAge (-(beta * log alpha)) beta x = weibf alpha beta x := by
  have hd : 0 < x / alpha := div_pos hx ha
  constructor
  · simp only [lineF, Law.F, Axis.y, weibF, ite_eq_right (not_le.mpr hx), pow_is ha hx]
  · simp only [linef, Law.g, Axis.y, Axis.J, weibf, ite_eq_right (not_le.mpr hx)]
    rw [rpow_sub_one hd.ne', sub_eq_add_neg, exp_add, pow_is ha hx]
    field_simp

/-- The LogLogistic with the scale `alpha` and the shape `beta`. -/
lemma loglogistic_is {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    lineF (Law.F .logistic) .logAge (-(beta * log alpha)) beta x = loglF alpha beta x ∧
      linef (Law.g .logistic) .logAge (-(beta * log alpha)) beta x = loglf alpha beta x := by
  have hd : 0 < x / alpha := div_pos hx ha
  have h0 := exp_pos (-(beta * log alpha) + beta * log x)
  constructor
  · simp only [lineF, Law.F, Axis.y, loglF, ite_eq_right (not_le.mpr hx), pow_is ha hx, exp_neg]
    field_simp; ring
  · simp only [linef, Law.g, Axis.y, Axis.J, loglf, ite_eq_right (not_le.mpr hx)]
    rw [rpow_sub_one hd.ne', pow_is ha hx, exp_neg (_ + _)]
    field_simp; ring

/-- The LogNormal with the mean `mu` and the spread `sigma` of the log. -/
lemma lognormal_is {mu sigma x : ℝ} (hs : 0 < sigma) (hx : 0 < x) :
    lineF (Law.F .normal) .logAge (-(mu / sigma)) (1 / sigma) x = lognF mu sigma x ∧
      linef (Law.g .normal) .logAge (-(mu / sigma)) (1 / sigma) x = lognf mu sigma x := by
  have e : -(mu / sigma) + 1 / sigma * log x = (log x - mu) / sigma := by ring
  have := allArea_pos
  constructor
  · simp only [lineF, Law.F, Axis.y, lognF, ite_eq_right (not_le.mpr hx), e]
  · simp only [linef, Law.g, Axis.y, Axis.J, lognf, ite_eq_right (not_le.mpr hx), e]
    field_simp

end Surpyval.OffsetsMixturesLaws
