import SurpyvalProofs.MeasureWindowKappa
import SurpyvalProofs.MeasureWindowEdges

/-!
# Units seen through windows: the ranges of `ρ` and `σ` over a side of shapes

Theorem 36a, parts 2 and 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows"), for the two-parameter Weibull. The page has the ages on the log
scale; here they are the ages themselves, so that `exp (β (v - P))` of the page is `(v / P) ^ β`, its `v - u` is `log (v / u)`, and its start at minus infinity is the age 0.

`P` is the last age and `A` the first start, `0 ≤ A < P`. For two ages `u < v` with `A ≤ u` is `r β = (v ^ β - u ^ β) / (P ^ β - A ^ β)` (`rho A P β u v` of
`MeasureWindowCorners.lean`): with `u = a i` it is `ρ i` for `v = x i` and `σ i` for `v = b i`. The side is that of the shapes `β > 0` from `b0 ≥ 0` up to `b1`, which can be
infinite (`⊤`). Of the numbers here the lower ones are real, and the upper ones real or infinite; where a formula has no number, because it would take an infinite times 0 or
a part over 0, the definitions say by cases what is taken: 0 below and infinity above.

* `partsLow` and `partsHigh` (part 2): `r` is the product of `(v / P) ^ β`, of `1 - (u / v) ^ β`, and of one over `1 - (A / P) ^ β` (`rho_split`); each takes its
  greatest or least number at an end of the side. `parts_hold`: `r` lies between the two products.
* `slopeAt` (part 3): the slope of `log r` (`hasDerivAt_log_rho`), from `log r = β log (v / P) + κ (β log (v / u)) - κ (β log (P / A)) + log (log (v / u) / log (P / A))`
  for `A > 0` (`log_rho_started`) and the formulas for `A = 0` (`log_rho_alone`, `log_rho_mixed`). `slope_between`: over the side it lies between `slopeLow` and `slopeHigh`, in
  which each term is taken at an end. `by_slope_holds`: so `r` lies between `bySlopeLow` and `bySlopeHigh`.
* `rhoLow` and `rhoHigh`: the narrower of the two ranges at each end. `rho_ranges`: `r` lies between them. `ranges_at_the_ends`: so do the numbers of `r` at the two ends
  themselves, which are limits where `b0 = 0` or `b1 = ⊤`; so it changes nothing that the package also takes the least, and the greatest, with these.
* `level_falls` and `level_rises`: for `u = A` the number `r` falls if `v ≤ P` and rises if `v ≥ P`, and lies between its numbers at the two ends of the side.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowRanges

open MeasureWindowKappa MeasureWindowSquares MeasureWindowCorners

set_option linter.unusedSectionVars false

variable {A P u v β b0 : ℝ} {b1 : WithTop ℝ}

/-! ## Part by part -/

/-- `1 - (u / v) ^ β`, the page's `1 - exp (-β (v - u))`: the share of the hazard by `v` that is left after `u`. It is 1 for `u = 0`, no start, and for `β = ∞`. -/
noncomputable def left (u v : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (β : ℝ) => if u = 0 then 1 else 1 - (u / v) ^ β

lemma left_top : left u v ⊤ = 1 := rfl
lemma left_coe (β : ℝ) : left u v β = if u = 0 then 1 else 1 - (u / v) ^ β := rfl

lemma left_of_pos (hβ : 0 < β) : left u v β = 1 - (u / v) ^ β := by
  rw [left_coe]; split_ifs with h
  · rw [h, zero_div, zero_rpow hβ.ne', sub_zero]
  · rfl

lemma left_share_nonneg (hu : 0 ≤ u) (hv : u < v) (hβ : 0 ≤ β) : 0 ≤ left u v β := by
  rw [left_coe]; split_ifs
  · exact zero_le_one
  · exact sub_nonneg.mpr (rpow_le_one (div_nonneg hu (hu.trans hv.le)) ((div_le_one (hu.trans_lt hv)).mpr hv.le) hβ)

lemma left_share_pos (hu : 0 ≤ u) (hv : u < v) (hβ : 0 < β) : 0 < left u v β := by
  rw [left_of_pos hβ]; exact sub_pos.mpr (rpow_lt_one (div_nonneg hu (hu.trans hv.le)) ((div_lt_one (hu.trans_lt hv)).mpr hv) hβ)

lemma left_le_one (hu : 0 ≤ u) (hv : u < v) : left u v β ≤ 1 := by
  rw [left_coe]; split_ifs
  · exact le_rfl
  · exact sub_le_self _ (rpow_nonneg (div_nonneg hu (hu.trans hv.le)) _)

/-- It rises with `β`. -/
lemma left_rises (hu : 0 ≤ u) (hv : u < v) (h : (β : WithTop ℝ) ≤ b1) : left u v β ≤ left u v b1 := by
  induction b1 using WithTop.recTopCoe with
  | top => exact left_le_one hu hv
  | coe b =>
    rw [left_coe, left_coe]; split_ifs with h0
    · exact le_rfl
    · have v0 := hu.trans_lt hv
      exact sub_le_sub_left (rpow_le_rpow_of_exponent_ge (div_pos (lt_of_le_of_ne hu (Ne.symm h0)) v0) ((div_le_one v0).mpr hv.le) (WithTop.coe_le_coe.mp h)) 1

/-- **`r` by its parts.** -/
theorem rho_split (hA : 0 ≤ A) (hP : A < P) (hu : 0 ≤ u) (hv : u < v) (hβ : 0 < β) : rho A P β u v = (v / P) ^ β * left u v β / left A P β := by
  have P0 := hA.trans_lt hP
  have v0 := hu.trans_lt hv
  rw [left_of_pos hβ, left_of_pos hβ, rho_of_pos hβ, div_rpow v0.le P0.le, div_rpow hu v0.le, div_rpow hA P0.le]
  have := (rpow_pos_of_pos v0 β).ne'
  have := (rpow_pos_of_pos P0 β).ne'
  have := (pow_pos_sub hA hP hβ).ne'
  have h3 : 1 - A ^ β / P ^ β = (P ^ β - A ^ β) / P ^ β := by field_simp
  rw [h3]; field_simp

/-- The least that `r ^ β` is over the side: the lesser of its numbers at the two ends. At `β = ∞` that is 0 for `r < 1`. -/
noncomputable def lineLow (r b0 : ℝ) : WithTop ℝ → ℝ
  | ⊤ => if r < 1 then 0 else r ^ b0
  | (b : ℝ) => min (r ^ b0) (r ^ b)

/-- The most that it is: the greater of them. At `β = ∞` that is infinite for `r > 1`. -/
noncomputable def lineHigh (r b0 : ℝ) : WithTop ℝ → WithTop ℝ
  | ⊤ => if r ≤ 1 then (r ^ b0 : ℝ) else ⊤
  | (b : ℝ) => (max (r ^ b0) (r ^ b) : ℝ)

lemma line_between {r : ℝ} (hr : 0 < r) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) : 0 ≤ lineLow r b0 b1 ∧ lineLow r b0 b1 ≤ r ^ β ∧ ((r ^ β : ℝ) : WithTop ℝ) ≤ lineHigh r b0 b1 := by
  have p : ∀ s : ℝ, 0 < r ^ s := rpow_pos_of_pos hr
  induction b1 using WithTop.recTopCoe with
  | top =>
    have e1 : lineLow r b0 ⊤ = if r < 1 then 0 else r ^ b0 := rfl
    have e2 : lineHigh r b0 ⊤ = if r ≤ 1 then ((r ^ b0 : ℝ) : WithTop ℝ) else ⊤ := rfl
    rw [e1, e2]
    refine ⟨?_, ?_, ?_⟩
    · split_ifs <;> [exact le_rfl; exact (p _).le]
    · split_ifs with h
      · exact (p _).le
      · exact rpow_le_rpow_of_exponent_le (not_lt.mp h) k0
    · split_ifs with h
      · exact WithTop.coe_le_coe.mpr (rpow_le_rpow_of_exponent_ge hr h k0)
      · exact le_top
  | coe b =>
    have k1 := WithTop.coe_le_coe.mp k1
    refine ⟨le_min (p _).le (p _).le, ?_, WithTop.coe_le_coe.mpr ?_⟩
    · rcases le_total r 1 with h | h
      · exact (min_le_right _ _).trans (rpow_le_rpow_of_exponent_ge hr h k1)
      · exact (min_le_left _ _).trans (rpow_le_rpow_of_exponent_le h k0)
    · rcases le_total r 1 with h | h
      · exact (rpow_le_rpow_of_exponent_ge hr h k0).trans (le_max_left _ _)
      · exact (rpow_le_rpow_of_exponent_le h k1).trans (le_max_right _ _)

/-- **The number below `r`, part by part**: the least of the line, the share left at the least `β`, over the share left of the whole at the greatest. -/
noncomputable def partsLow (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : ℝ := lineLow (v / P) b0 b1 * left u v b0 / left A P b1

/-- **The number above `r`, part by part**: the other way round. It is infinite where the line is, and where `b0 = 0` and the first start is above 0, as then the whole has
nothing left at `b0`. -/
noncomputable def partsHigh (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : WithTop ℝ :=
  if A ≠ 0 ∧ b0 = 0 then ⊤ else match lineHigh (v / P) b0 b1 with
    | ⊤ => ⊤
    | (l : ℝ) => (l * left u v b1 / left A P b0 : ℝ)

/-- **Theorem 36a, part 2.** Over the side `r` lies between the two numbers worked out part by part. -/
theorem parts_hold (hA : 0 ≤ A) (hP : A < P) (hu : 0 ≤ u) (hv : u < v) (h0 : 0 ≤ b0) (hβ : 0 < β) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    partsLow A P b0 b1 u v ≤ rho A P β u v ∧ ((rho A P β u v : ℝ) : WithTop ℝ) ≤ partsHigh A P b0 b1 u v := by
  have P0 := hA.trans_lt hP
  obtain ⟨l0, l1, l2⟩ := line_between (div_pos (hu.trans_lt hv) P0) k0 k1
  have p := rpow_nonneg (div_nonneg (hu.trans hv.le) P0.le) β
  rw [rho_split hA hP hu hv hβ]
  constructor
  · exact div_le_div₀ (mul_nonneg p (left_share_nonneg hu hv hβ.le)) (mul_le_mul l1 (left_rises hu hv (WithTop.coe_le_coe.mpr k0)) (left_share_nonneg hu hv h0) p) (left_share_pos hA hP hβ)
      (left_rises hA hP k1)
  · rw [partsHigh]; split_ifs with h
    · exact le_top
    · have w : 0 < left A P b0 := by
        rcases h0.eq_or_lt with e | h0
        · have hA0 : A = 0 := by by_contra hc; exact h ⟨hc, e.symm⟩
          rw [left_coe, ite_eq_left hA0]; exact one_pos
        · exact left_share_pos hA hP h0
      generalize lineHigh (v / P) b0 b1 = l at l2
      induction l using WithTop.recTopCoe with
      | top => exact le_top
      | coe l =>
        have l2 := WithTop.coe_le_coe.mp l2
        have q := left_rises hu hv k1
        have q0 := left_share_nonneg hu hv hβ.le
        exact WithTop.coe_le_coe.mpr (div_le_div₀ (mul_nonneg (p.trans l2) (q0.trans q)) (mul_le_mul l2 q q0 (p.trans l2)) w (left_rises hA hP (WithTop.coe_le_coe.mpr k0)))

/-! ## The log of `r` and its slope -/

lemma log_ratio_pos (hu : 0 < u) (hv : u < v) : 0 < log (v / u) := log_pos ((one_lt_div hu).mpr hv)

/-- `1 - (u / v) ^ β = s β exp (κ (β s))` with `s = log (v / u)`. -/
lemma left_by_kappa (hu : 0 < u) (hv : u < v) (hβ : 0 < β) : left u v β = β * log (v / u) * exp (kappa (β * log (v / u))) := by
  have v0 := hu.trans hv
  rw [mul_exp_kappa, left_of_pos hβ, rpow_def_of_pos (div_pos hu v0), log_div hu.ne' v0.ne', log_div v0.ne' hu.ne']
  congr 2; ring

/-- **The log of `r` where the first start is above 0** (on the page's scale: finite), at `β = 0` too. -/
theorem log_rho_started (hA : 0 < A) (hP : A < P) (hu : A ≤ u) (hv : u < v) (hβ : 0 ≤ β) :
    log (rho A P β u v) = β * log (v / P) + kappa (β * log (v / u)) - kappa (β * log (P / A)) + log (log (v / u) / log (P / A)) := by
  have u0 := hA.trans_le hu
  have s0 := log_ratio_pos u0 hv
  have L0 := log_ratio_pos hA hP
  rcases hβ.eq_or_lt with rfl | hβ
  · rw [rho, ite_eq_left rfl, ite_eq_right hA.ne']; simp [kappa_zero]
  · have r0 : 0 < (v / P) ^ β := rpow_pos_of_pos (div_pos (u0.trans hv) (hA.trans hP)) β
    have e : rho A P β u v = (v / P) ^ β * (log (v / u) / log (P / A)) * (exp (kappa (β * log (v / u))) / exp (kappa (β * log (P / A)))) := by
      rw [rho_split hA.le hP u0.le hv hβ, left_by_kappa u0 hv hβ, left_by_kappa hA hP hβ]
      have := (exp_pos (kappa (β * log (P / A)))).ne'
      field_simp
    rw [e, log_mul (mul_pos r0 (div_pos s0 L0)).ne' (div_pos (exp_pos _) (exp_pos _)).ne', log_mul r0.ne' (div_pos s0 L0).ne', ← exp_sub, log_exp,
      log_rpow (div_pos (u0.trans hv) (hA.trans hP))]
    ring

/-- **The log of `r` with no start at all**, `u = A = 0`. -/
theorem log_rho_alone (hP : 0 < P) (hv : 0 < v) (β : ℝ) : log (rho 0 P β 0 v) = β * log (v / P) := by
  rw [← log_rpow (div_pos hv hP)]
  rcases eq_or_ne β 0 with rfl | h
  · simp [rho]
  · rw [rho, ite_eq_right h, zero_rpow h, sub_zero, sub_zero, div_rpow hv.le hP.le]

/-- **The log of `r` for a start where others have none**, `A = 0 < u`. -/
theorem log_rho_mixed (hP : 0 < P) (hu : 0 < u) (hv : u < v) (hβ : 0 < β) :
    log (rho 0 P β u v) = β * log (v / P) + kappa (β * log (v / u)) + log β + log (log (v / u)) := by
  have s0 := log_ratio_pos hu hv
  have q := div_pos (hu.trans hv) hP
  rw [rho_split le_rfl hP hu.le hv hβ, left_by_kappa hu hv hβ, left_coe, ite_eq_left rfl, div_one, log_mul (rpow_pos_of_pos q β).ne' (by positivity),
    log_mul (by positivity) (exp_pos _).ne', log_mul hβ.ne' s0.ne', log_exp, log_rpow q]
  ring

/-- **The slope of `log r` in `β`**: `log (v / P) + s κ' (β s) - L κ' (β L)` with `s = log (v / u)` and `L = log (P / A)`; for `A = 0 < u` the last term is `1 / β`; and
`log (v / P)` alone for `u = 0`. -/
noncomputable def slopeAt (A P u v β : ℝ) : ℝ :=
  if u = 0 then log (v / P) else if A = 0 then log (v / P) + log (v / u) * kappa1 (β * log (v / u)) + 1 / β
  else log (v / P) + log (v / u) * kappa1 (β * log (v / u)) - log (P / A) * kappa1 (β * log (P / A))

lemma hasDerivAt_kappa_mul (s β : ℝ) : HasDerivAt (fun β => kappa (β * s)) (s * kappa1 (β * s)) β := by
  have := (hasDerivAt_kappa (β * s)).comp β ((hasDerivAt_id β).mul_const s)
  exact this.congr_deriv (by ring)

/-- **It is the slope.** -/
theorem hasDerivAt_log_rho (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (hv : u < v) (hβ : 0 < β) : HasDerivAt (fun β => log (rho A P β u v)) (slopeAt A P u v β) β := by
  have near : ∀ᶠ t in 𝓝 β, 0 < t := eventually_gt_nhds hβ
  have line : HasDerivAt (fun β : ℝ => β * log (v / P)) (log (v / P)) β := ((hasDerivAt_id β).mul_const _).congr_deriv (one_mul _)
  rw [slopeAt]
  split_ifs with h1 h2
  · subst h1
    obtain rfl : A = 0 := le_antisymm hu hA
    exact line.congr_of_eventuallyEq (Eventually.of_forall fun t => log_rho_alone hP hv t)
  · subst h2
    have u0 := lt_of_le_of_ne hu (Ne.symm h1)
    have d := ((line.add (hasDerivAt_kappa_mul (log (v / u)) β)).add (hasDerivAt_log hβ.ne')).add_const (log (log (v / u)))
    rw [one_div]
    exact d.congr_of_eventuallyEq (near.mono fun t ht => log_rho_mixed hP u0 hv ht)
  · have A0 := lt_of_le_of_ne hA (Ne.symm h2)
    have d := ((line.add (hasDerivAt_kappa_mul (log (v / u)) β)).sub (hasDerivAt_kappa_mul (log (P / A)) β)).add_const (log (log (v / u) / log (P / A)))
    exact d.congr_of_eventuallyEq (near.mono fun t ht => log_rho_started A0 hP hu hv ht.le)

/-! ## By the slope -/

/-- `κ' (β d)` at an end of the side, and its limit 0 at `β = ∞`. -/
noncomputable def kappa1To (d : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (β : ℝ) => kappa1 (β * d)

/-- `1 / β` at the upper end of the side, and 0 at `β = ∞`. -/
noncomputable def overTo : WithTop ℝ → ℝ
  | ⊤ => 0
  | (β : ℝ) => 1 / β

/-- **The least slope of `log r` over the side**, each term at the end where it is least. (For `u = A` and `v = P` is `r = 1`, and the slope 0.) -/
noncomputable def slopeLow (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : ℝ :=
  if u = 0 then log (v / P) else if A = 0 then log (v / P) + log (v / u) * kappa1 (b0 * log (v / u)) + overTo b1
  else if u = A ∧ v = P then 0 else log (v / P) + log (v / u) * kappa1 (b0 * log (v / u)) - log (P / A) * kappa1To (log (P / A)) b1

/-- **The greatest slope**, each term at the other end. It is infinite for `b0 = 0` and `A = 0 < u`. -/
noncomputable def slopeHigh (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : WithTop ℝ :=
  if u = 0 then (log (v / P) : ℝ) else if A = 0 then if b0 = 0 then ⊤ else (log (v / P) + log (v / u) * kappa1To (log (v / u)) b1 + 1 / b0 : ℝ)
  else if u = A ∧ v = P then (0 : ℝ) else (log (v / P) + log (v / u) * kappa1To (log (v / u)) b1 - log (P / A) * kappa1 (b0 * log (P / A)) : ℝ)

lemma kappa1_between {d : ℝ} (hd : 0 < d) (h0 : 0 ≤ b0) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    d * kappa1 (b0 * d) ≤ d * kappa1 (β * d) ∧ d * kappa1 (β * d) ≤ d * kappa1To d b1 := by
  have hβ := h0.trans k0
  refine ⟨mul_le_mul_of_nonneg_left (kappa1_rises.monotoneOn (mem_Ici.mpr (mul_nonneg h0 hd.le)) (mem_Ici.mpr (mul_nonneg hβ hd.le)) (mul_le_mul_of_nonneg_right k0 hd.le)) hd.le,
    mul_le_mul_of_nonneg_left ?_ hd.le⟩
  induction b1 using WithTop.recTopCoe with
  | top => exact (kappa1_mem (mul_nonneg hβ hd.le)).2.le
  | coe b =>
    have k1 := WithTop.coe_le_coe.mp k1
    exact kappa1_rises.monotoneOn (mem_Ici.mpr (mul_nonneg hβ hd.le)) (mem_Ici.mpr (mul_nonneg (hβ.trans k1) hd.le)) (mul_le_mul_of_nonneg_right k1 hd.le)

/-- **Theorem 36a, part 3, the slope.** Over the side the slope of `log r` lies between the two numbers. -/
theorem slope_between (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (hv : u < v) (h0 : 0 ≤ b0) (hβ : 0 < β) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    slopeLow A P b0 b1 u v ≤ slopeAt A P u v β ∧ ((slopeAt A P u v β : ℝ) : WithTop ℝ) ≤ slopeHigh A P b0 b1 u v := by
  rw [slopeLow, slopeAt, slopeHigh]
  rcases eq_or_ne u 0 with h1 | h1
  · rw [ite_eq_left h1, ite_eq_left h1, ite_eq_left h1]; exact ⟨le_rfl, le_rfl⟩
  have u0 := lt_of_le_of_ne (hA.trans hu) (Ne.symm h1)
  obtain ⟨s1, s2⟩ := kappa1_between (log_ratio_pos u0 hv) h0 k0 k1
  rw [ite_eq_right h1, ite_eq_right h1, ite_eq_right h1]
  rcases eq_or_ne A 0 with h2 | h2
  · rw [ite_eq_left h2, ite_eq_left h2, ite_eq_left h2]
    have o : overTo b1 ≤ 1 / β := by
      induction b1 using WithTop.recTopCoe with
      | top => exact (one_div_pos.mpr hβ).le
      | coe b => exact one_div_le_one_div_of_le hβ (WithTop.coe_le_coe.mp k1)
    refine ⟨by linarith, ?_⟩
    split_ifs with h3
    · exact le_top
    · have := one_div_le_one_div_of_le (lt_of_le_of_ne h0 (Ne.symm h3)) k0
      exact WithTop.coe_le_coe.mpr (by linarith)
  · rw [ite_eq_right h2, ite_eq_right h2, ite_eq_right h2]
    have A0 := lt_of_le_of_ne hA (Ne.symm h2)
    obtain ⟨t1, t2⟩ := kappa1_between (log_ratio_pos A0 hP) h0 k0 k1
    by_cases h3 : u = A ∧ v = P
    · rw [ite_eq_left h3, ite_eq_left h3, h3.1, h3.2, div_self (hA.trans_lt hP).ne', log_one, zero_add, sub_self]
      exact ⟨le_rfl, le_rfl⟩
    · rw [ite_eq_right h3, ite_eq_right h3]
      exact ⟨by linarith, WithTop.coe_le_coe.mpr (by linarith)⟩

/-- A function whose slope lies between two numbers moves between the two lines, and no further than they do over the whole side. -/
lemma moves_between {f f' : ℝ → ℝ} {b lo hi : ℝ} (c : ContinuousOn f (Icc b0 β)) (d : ∀ t ∈ Ioo b0 β, HasDerivAt f (f' t) t) (k0 : b0 ≤ β) (k1 : β ≤ b) :
    ((∀ t ∈ Ioo b0 β, lo ≤ f' t) → f b0 + min lo 0 * (b - b0) ≤ f β) ∧ ((∀ t ∈ Ioo b0 β, f' t ≤ hi) → f β ≤ f b0 + max hi 0 * (b - b0)) := by
  rcases k0.eq_or_lt with rfl | k
  · have := sub_nonneg.mpr k1
    exact ⟨fun _ => by nlinarith [mul_nonneg (sub_nonneg.mpr (min_le_right lo 0)) this], fun _ => by nlinarith [mul_nonneg (le_max_right hi 0) this]⟩
  · obtain ⟨t, ht, e⟩ := exists_hasDerivAt_eq_slope f f' k c d
    rw [eq_div_iff (sub_pos.mpr k).ne'] at e
    have w := sub_nonneg.mpr k0
    have w' : β - b0 ≤ b - b0 := by linarith
    refine ⟨fun h => ?_, fun h => ?_⟩
    · have h1 := mul_le_mul_of_nonneg_right ((min_le_left lo 0).trans (h t ht)) w
      have h2 := mul_le_mul_of_nonpos_left w' (min_le_right lo 0)
      linarith
    · have h1 := mul_le_mul_of_nonneg_right ((h t ht).trans (le_max_left hi 0)) w
      have h2 := mul_le_mul_of_nonneg_left w' (le_max_right hi 0)
      linarith

/-- **The number below `r` by the slope**: `r` at `b0`, times `exp (min (s₀, 0) (b1 - b0))` with the least slope `s₀`. For `b1 = ∞` it says nothing, and 0 is taken. -/
noncomputable def bySlopeLow (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : ℝ :=
  match b1 with
  | ⊤ => 0
  | (b : ℝ) => rho A P b0 u v * exp (min (slopeLow A P b0 b1 u v) 0 * (b - b0))

/-- **The number above `r` by the slope**: `r` at `b0`, times `exp (max (s₁, 0) (b1 - b0))` with the greatest slope `s₁`. It is infinite for `b1 = ∞`, and where `s₁` is. -/
noncomputable def bySlopeHigh (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : WithTop ℝ :=
  match b1 with
  | ⊤ => ⊤
  | (b : ℝ) => match slopeHigh A P b0 b1 u v with
    | ⊤ => ⊤
    | (s : ℝ) => (rho A P b0 u v * exp (max s 0 * (b - b0)) : ℝ)

lemma bySlopeLow_coe (b : ℝ) : bySlopeLow A P b0 b u v = rho A P b0 u v * exp (min (slopeLow A P b0 b u v) 0 * (b - b0)) := rfl
lemma bySlopeHigh_of_top {b : ℝ} (h : slopeHigh A P b0 b u v = ⊤) : bySlopeHigh A P b0 b u v = ⊤ := by
  change (match slopeHigh A P b0 b u v with | ⊤ => ⊤ | (s : ℝ) => ((rho A P b0 u v * exp (max s 0 * (b - b0)) : ℝ) : WithTop ℝ)) = ⊤
  rw [h]
lemma bySlopeHigh_of_coe {b s : ℝ} (h : slopeHigh A P b0 b u v = s) : bySlopeHigh A P b0 b u v = (rho A P b0 u v * exp (max s 0 * (b - b0)) : ℝ) := by
  change (match slopeHigh A P b0 b u v with | ⊤ => ⊤ | (s : ℝ) => ((rho A P b0 u v * exp (max s 0 * (b - b0)) : ℝ) : WithTop ℝ)) = _
  rw [h]

/-- **Theorem 36a, part 3.** Over the side `r` lies between the two numbers worked out by the slope. -/
theorem by_slope_holds (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (hv : u < v) (h0 : 0 ≤ b0) (hβ : 0 < β) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    bySlopeLow A P b0 b1 u v ≤ rho A P β u v ∧ ((rho A P β u v : ℝ) : WithTop ℝ) ≤ bySlopeHigh A P b0 b1 u v := by
  have r0 := rho_pos hA hP hβ (hA.trans hu) hv
  induction b1 using WithTop.recTopCoe with
  | top => exact ⟨r0.le, le_top⟩
  | coe b =>
    have k1' := WithTop.coe_le_coe.mp k1
    by_cases z : b0 = 0 ∧ A = 0 ∧ u ≠ 0
    · -- `r` is 0 at `b0 = 0`, and its slope has no bound
      have e : rho A P b0 u v = 0 := by rw [rho, ite_eq_left z.1, ite_eq_left z.2.1, ite_eq_right z.2.2]
      have e' : slopeHigh A P b0 b u v = ⊤ := by rw [slopeHigh, ite_eq_right z.2.2, ite_eq_left z.2.1, ite_eq_left z.1]
      rw [bySlopeLow_coe, bySlopeHigh_of_top e', e, zero_mul]; exact ⟨r0.le, le_top⟩
    · have pos : ∀ t, b0 ≤ t → 0 < rho A P t u v := fun t ht => by
        rcases (h0.trans ht).eq_or_lt with e | t0
        · subst e
          obtain rfl : b0 = 0 := le_antisymm ht h0
          rw [rho, ite_eq_left rfl]
          split_ifs with h1 h2
          · exact one_pos
          · exact absurd ⟨rfl, h1, h2⟩ z
          · have A0 := lt_of_le_of_ne hA (Ne.symm h1)
            exact div_pos (log_ratio_pos (A0.trans_le hu) hv) (log_ratio_pos A0 hP)
        · exact rho_pos hA hP t0 (hA.trans hu) hv
      have c : ContinuousOn (fun t => log (rho A P t u v)) (Icc b0 β) := fun t ht =>
        ((MeasureWindowEdges.rho_line hA hP hu hv).continuous.continuousAt.log (pos t ht.1).ne').continuousWithinAt
      have d : ∀ t ∈ Ioo b0 β, HasDerivAt (fun t => log (rho A P t u v)) (slopeAt A P u v t) t := fun t ht => hasDerivAt_log_rho hA hP hu hv (h0.trans_lt ht.1)
      have sl : ∀ t ∈ Ioo b0 β, _ := fun t ht => slope_between (b1 := (b : WithTop ℝ)) hA hP hu hv h0 (h0.trans_lt ht.1) ht.1.le (WithTop.coe_le_coe.mpr (ht.2.le.trans k1'))
      have back : ∀ m, rho A P b0 u v * exp m = exp (log (rho A P b0 u v) + m) := fun m => by rw [exp_add, exp_log (pos b0 le_rfl)]
      constructor
      · rw [bySlopeLow_coe, back]
        have := (moves_between (lo := slopeLow A P b0 b u v) (hi := 0) c d k0 k1').1 fun t ht => (sl t ht).1
        exact (le_log_iff_exp_le r0).mp this
      · generalize e : slopeHigh A P b0 b u v = s at sl
        induction s using WithTop.recTopCoe with
        | top => rw [bySlopeHigh_of_top e]; exact le_top
        | coe s =>
          have := (moves_between (lo := 0) (hi := s) c d k0 k1').2 fun t ht => WithTop.coe_le_coe.mp (sl t ht).2
          rw [bySlopeHigh_of_coe e, back]
          exact WithTop.coe_le_coe.mpr ((log_le_iff_le_exp r0).mp this)

/-! ## The narrower of the two -/

/-- **The number below `r` over the side**: the greater of the two. -/
noncomputable def rhoLow (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : ℝ := max (partsLow A P b0 b1 u v) (bySlopeLow A P b0 b1 u v)

/-- **The number above `r` over the side**: the lesser of the two. -/
noncomputable def rhoHigh (A P b0 : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : WithTop ℝ := min (partsHigh A P b0 b1 u v) (bySlopeHigh A P b0 b1 u v)

/-- **Theorem 36a, parts 2 and 3: the range of `ρ` and of `σ`.** For every shape `β > 0` of the side `r` lies between `rhoLow` and `rhoHigh`. The side can begin at 0 and have no
end. -/
theorem rho_ranges (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (hv : u < v) (h0 : 0 ≤ b0) (hβ : 0 < β) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    rhoLow A P b0 b1 u v ≤ rho A P β u v ∧ ((rho A P β u v : ℝ) : WithTop ℝ) ≤ rhoHigh A P b0 b1 u v := by
  obtain ⟨p1, p2⟩ := parts_hold hA hP (hA.trans hu) hv h0 hβ k0 k1
  obtain ⟨s1, s2⟩ := by_slope_holds hA hP hu hv h0 hβ k0 k1
  exact ⟨max_le p1 s1, le_min p2 s2⟩

lemma rhoLow_nonneg (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (hv : u < v) (h0 : 0 ≤ b0) : 0 ≤ rhoLow A P b0 b1 u v := by
  refine le_trans ?_ (le_max_right _ _)
  induction b1 using WithTop.recTopCoe with
  | top => exact le_rfl
  | coe b => exact mul_nonneg (rho_nonneg hA hP h0 hu hv) (exp_pos _).le

/-- `r` at the upper end of the side. At `β = ∞` it is the limit: 0, 1 and infinity for an age `v` before, at and after the last one. -/
noncomputable def rhoTo (A P : ℝ) (b1 : WithTop ℝ) (u v : ℝ) : WithTop ℝ :=
  match b1 with
  | ⊤ => if v < P then (0 : ℝ) else if v = P then (1 : ℝ) else ⊤
  | (b : ℝ) => (rho A P b u v : ℝ)

/-- **The two numbers hold at the ends of the side too**, where `r` is its limit for `b0 = 0` and for `b1 = ∞`: so nothing changes where the lower one is replaced by the least
of it and the numbers at the two ends, and the upper one by the greatest. -/
theorem ranges_at_the_ends (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (hv : u < v) (h0 : 0 ≤ b0) (hb : (b0 : WithTop ℝ) < b1) :
    (rhoLow A P b0 b1 u v ≤ rho A P b0 u v ∧ ((rho A P b0 u v : ℝ) : WithTop ℝ) ≤ rhoHigh A P b0 b1 u v) ∧
      ((rhoLow A P b0 b1 u v : ℝ) : WithTop ℝ) ≤ rhoTo A P b1 u v ∧ rhoTo A P b1 u v ≤ rhoHigh A P b0 b1 u v := by
  have P0 := hA.trans_lt hP
  have u0 := hA.trans hu
  -- a shape within the side, as near to `b0` as one likes
  have near : ∀ᶠ t in 𝓝[>] b0, b0 < t ∧ (t : WithTop ℝ) ≤ b1 := by
    refine eventually_mem_nhdsWithin.and ?_
    induction b1 using WithTop.recTopCoe with
    | top => exact Eventually.of_forall fun _ => le_top
    | coe b => exact (eventually_nhdsWithin_of_eventually_nhds (eventually_le_nhds (WithTop.coe_lt_coe.mp hb))).mono fun t ht => WithTop.coe_le_coe.mpr ht
  have all : ∀ᶠ t in 𝓝[>] b0, rhoLow A P b0 b1 u v ≤ rho A P t u v ∧ ((rho A P t u v : ℝ) : WithTop ℝ) ≤ rhoHigh A P b0 b1 u v :=
    near.mono fun t ht => rho_ranges hA hP hu hv h0 (h0.trans_lt ht.1) ht.1.le ht.2
  have lim : Tendsto (fun t => rho A P t u v) (𝓝[>] b0) (𝓝 (rho A P b0 u v)) :=
    ((MeasureWindowEdges.rho_line hA hP hu hv).continuous.tendsto b0).mono_left nhdsWithin_le_nhds
  refine ⟨⟨ge_of_tendsto lim (all.mono fun t ht => ht.1), ?_⟩, ?_⟩
  · generalize rhoHigh A P b0 b1 u v = H at all
    induction H using WithTop.recTopCoe with
    | top => exact le_top
    | coe H => exact WithTop.coe_le_coe.mpr (le_of_tendsto lim (all.mono fun t ht => WithTop.coe_le_coe.mp ht.2))
  · induction b1 using WithTop.recTopCoe with
    | coe b =>
      have b0b := WithTop.coe_lt_coe.mp hb
      have := rho_ranges (b1 := (b : WithTop ℝ)) hA hP hu hv h0 (h0.trans_lt b0b) b0b.le le_rfl
      exact ⟨WithTop.coe_le_coe.mpr this.1, this.2⟩
    | top =>
      have low : rhoLow A P b0 ⊤ u v = max (lineLow (v / P) b0 ⊤ * left u v b0) 0 := by rw [rhoLow, partsLow, left_top, div_one]; rfl
      have e1 : lineLow (v / P) b0 ⊤ = if v / P < 1 then 0 else (v / P) ^ b0 := rfl
      have high : rhoHigh A P b0 ⊤ u v = partsHigh A P b0 ⊤ u v := min_eq_left le_top
      have e2 : lineHigh (v / P) b0 ⊤ = if v / P ≤ 1 then (((v / P) ^ b0 : ℝ) : WithTop ℝ) else ⊤ := rfl
      have e3 : rhoTo A P ⊤ u v = if v < P then ((0 : ℝ) : WithTop ℝ) else if v = P then ((1 : ℝ) : WithTop ℝ) else ⊤ := rfl
      have hl : ∀ r : ℝ, lineHigh (v / P) b0 ⊤ = r → 0 ≤ r → (partsHigh A P b0 ⊤ u v = ⊤ ∨ ∃ c : ℝ, 1 ≤ c ∧ partsHigh A P b0 ⊤ u v = (r * c : ℝ)) := fun r hr _ => by
        rw [partsHigh]; split_ifs with h
        · exact Or.inl rfl
        · rw [hr]
          refine Or.inr ⟨1 / left A P b0, ?_, ?_⟩
          · rw [one_le_div]
            · exact left_le_one hA hP
            · rcases h0.eq_or_lt with e | h0
              · have hA0 : A = 0 := by by_contra hc; exact h ⟨hc, e.symm⟩
                rw [left_coe, ite_eq_left hA0]; exact one_pos
              · exact left_share_pos hA hP h0
          · change ((r * left u v ⊤ / left A P b0 : ℝ) : WithTop ℝ) = _
            rw [left_top, mul_one, mul_one_div]
      rw [low, high, e1, e3]
      rcases lt_trichotomy v P with h | h | h
      · rw [ite_eq_left h, ite_eq_left ((div_lt_one P0).mpr h), zero_mul, max_self]
        refine ⟨le_rfl, ?_⟩
        rw [ite_eq_left ((div_le_one P0).mpr h.le)] at e2
        have p := rpow_nonneg (div_nonneg (u0.trans hv.le) P0.le) b0
        rcases hl _ e2 p with k | ⟨c, hc, k⟩
        · rw [k]; exact le_top
        · rw [k]; exact WithTop.coe_le_coe.mpr (mul_nonneg p (zero_le_one.trans hc))
      · subst h
        rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl, div_self P0.ne', ite_eq_right (lt_irrefl _), one_rpow, one_mul]
        refine ⟨WithTop.coe_le_coe.mpr (max_le (left_le_one u0 hv) zero_le_one), ?_⟩
        rw [div_self P0.ne', ite_eq_left le_rfl, one_rpow] at e2
        rw [div_self P0.ne'] at hl
        rcases hl _ e2 zero_le_one with k | ⟨c, hc, k⟩
        · rw [k]; exact le_top
        · rw [k, one_mul]; exact WithTop.coe_le_coe.mpr hc
      · rw [ite_eq_right h.not_gt, ite_eq_right h.ne']
        refine ⟨le_top, ?_⟩
        rw [ite_eq_right (not_le.mpr ((one_lt_div P0).mpr h))] at e2
        rw [partsHigh, e2]; split_ifs <;> exact le_rfl

/-! ## Where the ends of the side are enough -/

/-- **From the first start to an age up to the last one `r` falls**, and lies between its numbers at the two ends of the side. -/
theorem level_falls (hA : 0 ≤ A) (hv : A < v) (hvP : v ≤ P) (h0 : 0 ≤ b0) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    rhoTo A P b1 A v ≤ ((rho A P β A v : ℝ) : WithTop ℝ) ∧ rho A P β A v ≤ rho A P b0 A v := by
  have hβ := h0.trans k0
  refine ⟨?_, rho_falls hA h0 k0 hv hvP⟩
  induction b1 using WithTop.recTopCoe with
  | coe b => exact WithTop.coe_le_coe.mpr (rho_falls hA hβ (WithTop.coe_le_coe.mp k1) hv hvP)
  | top =>
    change (if v < P then ((0 : ℝ) : WithTop ℝ) else if v = P then ((1 : ℝ) : WithTop ℝ) else ⊤) ≤ _
    rcases hvP.lt_or_eq with h | h
    · rw [ite_eq_left h]; exact WithTop.coe_le_coe.mpr (rho_nonneg hA (hv.trans h) hβ le_rfl hv)
    · subst h
      rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl]
      have e : rho A v β A v = part β A v v := by rw [MeasureWindowEdges.part_is_rho]
      have e' : part β A v v = 1 := by
        have k := rho_mul_part hA hv hβ le_rfl hv le_rfl
        rw [← e] at k ⊢
        have p : rho A v β A v ≠ 0 := by rw [e]; exact (part_mem' hA hv le_rfl hβ).1.ne'
        exact mul_left_cancel₀ p (by rw [k, mul_one])
      rw [e, e']

/-- **From the first start to an age from the last one on `r` rises**, and lies between its numbers at the two ends of the side. -/
theorem level_rises (hA : 0 ≤ A) (hP : A < P) (hvP : P ≤ v) (h0 : 0 ≤ b0) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    rho A P b0 A v ≤ rho A P β A v ∧ ((rho A P β A v : ℝ) : WithTop ℝ) ≤ rhoTo A P b1 A v := by
  have hβ := h0.trans k0
  refine ⟨rho_rises hA hP h0 k0 hvP, ?_⟩
  induction b1 using WithTop.recTopCoe with
  | coe b => exact WithTop.coe_le_coe.mpr (rho_rises hA hP hβ (WithTop.coe_le_coe.mp k1) hvP)
  | top =>
    rcases hvP.lt_or_eq with h | h
    · change _ ≤ (if v < P then ((0 : ℝ) : WithTop ℝ) else if v = P then ((1 : ℝ) : WithTop ℝ) else ⊤)
      rw [ite_eq_right h.not_gt, ite_eq_right h.ne']; exact le_top
    · subst h
      change _ ≤ (if P < P then ((0 : ℝ) : WithTop ℝ) else if P = P then ((1 : ℝ) : WithTop ℝ) else ⊤)
      rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl]
      refine WithTop.coe_le_coe.mpr ?_
      rw [← MeasureWindowEdges.part_is_rho]; exact (part_mem' hA hP le_rfl hβ).2

/-! ## The share `ρ / σ` -/

/-- **The log of `ρ / σ`**, for a start above 0: `β log (x / b) + κ (β log (x / a)) - κ (β log (b / a)) + log (log (x / a) / log (b / a))`. At `β = 0` too. Its slope is one of
those above, with the window for the whole. -/
theorem log_part {a x b : ℝ} (ha : 0 < a) (hx : a < x) (hb : x < b) (hβ : 0 ≤ β) :
    log (part β a x b) = β * log (x / b) + kappa (β * log (x / a)) - kappa (β * log (b / a)) + log (log (x / a) / log (b / a)) := by
  rw [MeasureWindowEdges.part_is_rho]; exact log_rho_started ha (hx.trans hb) le_rfl hx hβ

/-- Without a start it is `β log (x / b)`. -/
theorem log_part_alone {x b : ℝ} (hx : 0 < x) (hb : x < b) (β : ℝ) : log (part β 0 x b) = β * log (x / b) := by
  rw [MeasureWindowEdges.part_is_rho]; exact log_rho_alone (hx.trans hb) hx β

/-- **`ρ / σ` lies between its numbers at the two ends of the side**: it falls as `β` rises, to 0. -/
theorem share_between {a x b : ℝ} (ha : 0 ≤ a) (hx : a < x) (hb : x < b) (h0 : 0 ≤ b0) (hβ : 0 < β) (k0 : b0 ≤ β) (k1 : (β : WithTop ℝ) ≤ b1) :
    partTo b1 a x b ≤ part β a x b ∧ part β a x b ≤ part b0 a x b :=
  ⟨(partTo_le ha hx hb.le hβ k1).1, part_falls ha hx hb.le h0 k0⟩

/-- Its number for `β = ∞` is the limit. -/
theorem share_lim {a x b : ℝ} (ha : 0 ≤ a) (hx : a < x) (hb : x < b) : Tendsto (fun β => part β a x b) atTop (𝓝 0) := by
  have x0 := ha.trans_lt hx
  have b0 := x0.trans hb
  refine squeeze_zero' ((eventually_gt_atTop 0).mono fun β hβ => (part_mem ha hx hb.le hβ).1.le) ((eventually_gt_atTop 0).mono fun β hβ => ?_)
    (tendsto_rpow_atTop_of_base_lt_one (x / b) (by linarith [div_pos x0 b0]) ((div_lt_one b0).mpr hb))
  rw [part_of_pos hβ, div_rpow x0.le b0.le, div_le_div_iff₀ (pow_pos_sub ha (hx.trans hb) hβ) (rpow_pos_of_pos b0 β)]
  have := mul_le_mul_of_nonneg_left (rpow_le_rpow x0.le hb.le hβ.le) (rpow_nonneg ha β)
  nlinarith

end Surpyval.MeasureWindowRanges

#print axioms Surpyval.MeasureWindowRanges.rho_split
#print axioms Surpyval.MeasureWindowRanges.parts_hold
#print axioms Surpyval.MeasureWindowRanges.log_rho_started
#print axioms Surpyval.MeasureWindowRanges.hasDerivAt_log_rho
#print axioms Surpyval.MeasureWindowRanges.slope_between
#print axioms Surpyval.MeasureWindowRanges.by_slope_holds
#print axioms Surpyval.MeasureWindowRanges.rho_ranges
#print axioms Surpyval.MeasureWindowRanges.ranges_at_the_ends
#print axioms Surpyval.MeasureWindowRanges.level_falls
#print axioms Surpyval.MeasureWindowRanges.level_rises
#print axioms Surpyval.MeasureWindowRanges.log_part
#print axioms Surpyval.MeasureWindowRanges.share_between
#print axioms Surpyval.MeasureWindowRanges.share_lim
