import SurpyvalProofs.LargerFamiliesNearNormal
import SurpyvalProofs.LargerFamiliesGammaLimits

/-!
Theorems 7 and 12 of larger_families.rst, what they share: members of a small shape `k`, on a scale on which their density is at most
`e^{γ k + u - e^{u / k} / b}`, are less likely than the best power law that stops at the last failure.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesNearNormal Surpyval.LargerFamiliesGammaLimits

namespace Surpyval.LargerFamiliesNone

/-- What a family's density `D` of `u` at the small shape `k` is bounded by: `g`, `b` and `M` are `γ`, 1 and `1 / e` for the GeneralizedGamma and 0, 2
and `2 / √e` for the ExpoWeibull. -/
structure SmallLaw (D : ℝ → ℝ) (k g b M : ℝ) : Prop where
  hk : 0 < k
  hb : 0 < b
  hM : 0 < M
  hg : 0 ≤ g
  pos : ∀ u, 0 < D u
  integrable : Integrable D
  one : ∫ u, D u = 1
  dens : ∀ u, D u ≤ exp (g * k + u - exp (u / k) / b)
  tail : ∀ u, 0 ≤ u → ∫ x in Ici u, D x ≤ M * k * exp (g * k) * exp (-(u / (b * k)))

variable {D : ℝ → ℝ} {k g b M : ℝ}

/-- `s = t log t - (1 + t) log (1 + t)`. -/
noncomputable def ess (t : ℝ) : ℝ := t * log t - (1 + t) * log (1 + t)

/-- `t = e^v / (1 - e^v)`. -/
noncomputable def tee (v : ℝ) : ℝ := exp v / (1 - exp v)

lemma tee_facts {v : ℝ} (hv : v < 0) : 0 < tee v ∧ log (1 - exp v) + tee v * v = ess (tee v) := by
  have h1 : 0 < 1 - exp v := by linarith [exp_lt_one_iff.2 hv]
  have h0 : 0 < tee v := div_pos (exp_pos v) h1
  refine ⟨h0, ?_⟩
  have e1 : 1 + tee v = 1 / (1 - exp v) := by rw [tee]; field_simp; ring
  have e2 : log (1 + tee v) = -log (1 - exp v) := by rw [e1, log_div one_ne_zero h1.ne', log_one, zero_sub]
  have e3 : log (tee v) = v - log (1 - exp v) := by rw [tee, log_div (exp_pos v).ne' h1.ne', log_exp]
  rw [ess, e2, e3]; ring

/-- `log (X - z) + t log z` is highest at `s + (1 + t) log X`. -/
lemma split_le {X w t : ℝ} (ht : 0 < t) (h : exp w < X) : log (X - exp w) + t * w ≤ ess t + (1 + t) * log X := by
  have hX : 0 < X := (exp_pos w).trans h
  have hd : 0 < X - exp w := by linarith
  have ht1 : 0 < 1 + t := by linarith
  -- the two parts of `X`, by the weights `1 / (1 + t)` and `t / (1 + t)`
  have a := log_le_sub_one_of_pos (show 0 < (X - exp w) / X * (1 + t) by positivity)
  have b := log_le_sub_one_of_pos (show 0 < exp w / X * (1 + t) / t by positivity)
  rw [log_mul (by positivity) ht1.ne', log_div hd.ne' hX.ne'] at a
  rw [log_div (by positivity) ht.ne', log_mul (by positivity) ht1.ne', log_div (exp_pos w).ne' hX.ne', log_exp] at b
  have b' := mul_le_mul_of_nonneg_left b ht.le
  have e : (X - exp w) / X * (1 + t) - 1 + t * (exp w / X * (1 + t) / t - 1) = 0 := by field_simp; ring
  rw [ess]
  nlinarith

/-! ## One row -/

lemma below_exp (S : SmallLaw D k g b M) (u : ℝ) : D u ≤ exp (g * k) * exp u := by
  refine (S.dens u).trans ?_
  rw [← exp_add, exp_le_exp]
  have := div_pos (exp_pos (u / k)) S.hb
  linarith

/-- A range up to `u`. -/
lemma upto_le (S : SmallLaw D k g b M) (u : ℝ) : log (∫ x in Iic u, D x) ≤ g * k + u := by
  have h1 : ∫ x in Iic u, D x ≤ exp (g * k) * exp u := by
    calc _ ≤ ∫ x in Iic u, exp (g * k) * exp x := setIntegral_mono_on S.integrable.integrableOn
          ((integrableOn_exp_Iic u).const_mul _) measurableSet_Iic fun x _ => below_exp S x
      _ = _ := by rw [integral_const_mul, integral_exp_Iic]
  have h0 : 0 < ∫ x in Iic u, D x := chance_pos S.pos S.integrable (show u - 1 < u by linarith) fun z hz => hz.2.le
  have := log_le_log h0 h1
  rwa [← exp_add, log_exp] at this

/-- A range from `u` on, with the slope `-t`. The page asks for `k / e ≤ e^s` as well, which is not needed. -/
lemma from_le (S : SmallLaw D k g b M) {t : ℝ} (ht : 0 < t) (hkt : b * k * t ≤ 1) (u : ℝ) :
    log (∫ x in Ici u, D x) + t * u ≤ g * k + ess t + (1 + t) * (M * k) := by
  have hk := S.hk
  have hM := S.hM
  have hb := S.hb
  have hMk : 0 < M * k := by positivity
  have h0 : 0 < ∫ x in Ici u, D x := chance_pos S.pos S.integrable (show u < u + 1 by linarith) fun z hz => hz.1.le
  rcases le_total 0 u with hu | hu
  · have h1 := log_le_log h0 (S.tail u hu)
    rw [log_mul (by positivity) (exp_pos _).ne', log_mul hMk.ne' (exp_pos _).ne', log_exp, log_exp] at h1
    have h2 : t * u ≤ u / (b * k) := by
      rw [le_div_iff₀ (by positivity)]
      nlinarith
    -- `log X ≤ (1 + t) X - 1 - log (1 + t) ≤ (1 + t) X + s`
    have h3 := log_le_sub_one_of_pos (show 0 < M * k * (1 + t) by positivity)
    rw [log_mul hMk.ne' (by positivity)] at h3
    have h4 : -1 - log (1 + t) ≤ ess t := by
      have h5 := log_le_sub_one_of_pos (show 0 < (1 + t) / t by positivity)
      rw [log_div (by positivity) ht.ne'] at h5
      have h6 := mul_le_mul_of_nonneg_left h5 ht.le
      have e : t * ((1 + t) / t - 1) = 1 := by field_simp; ring
      rw [ess]; nlinarith
    linarith
  · -- what is before 0, and what is past it
    have h1 : ∫ x in Ici u, D x ≤ exp (g * k) * (1 + M * k - exp u) := by
      have split : ∫ x in Ici u, D x = (∫ x in Ico u 0, D x) + ∫ x in Ici 0, D x := by
        rw [← Ico_union_Ici_eq_Ici hu]
        exact setIntegral_union (disjoint_left.2 fun x hx hx2 => absurd hx.2 (not_lt.2 (mem_Ici.1 hx2))) measurableSet_Ici S.integrable.integrableOn S.integrable.integrableOn
      have a1 : ∫ x in Ico u 0, D x ≤ exp (g * k) * (1 - exp u) := by
        calc _ ≤ ∫ x in Ico u 0, exp (g * k) * exp x := setIntegral_mono_on S.integrable.integrableOn
              ((continuous_exp.integrableOn_Icc.mono_set Ico_subset_Icc_self).const_mul _) measurableSet_Ico fun x _ => below_exp S x
          _ = _ := by
            rw [integral_const_mul, integral_Ico_eq_integral_Ioc, ← intervalIntegral.integral_of_le hu, integral_exp, exp_zero]
      have a2 := S.tail 0 le_rfl
      simp only [zero_div, neg_zero, exp_zero, mul_one] at a2
      rw [split]; linarith
    have h2 : exp u < 1 + M * k := by have := exp_le_one_iff.2 hu; linarith
    have h3 := log_le_log h0 h1
    rw [log_mul (exp_pos _).ne' (by linarith), log_exp] at h3
    have h4 := split_le ht h2
    have h5 := log_le_sub_one_of_pos (show 0 < 1 + M * k by linarith)
    have h6 := mul_le_mul_of_nonneg_left h5 (show 0 ≤ 1 + t by linarith)
    linarith

/-- An interval, with the slopes `-t` and `1 + t`. -/
lemma between_le (S : SmallLaw D k g b M) {t u w : ℝ} (ht : 0 < t) (huw : u < w) :
    log (∫ x in Icc u w, D x) + t * u - (1 + t) * w ≤ g * k + ess t := by
  have h1 : ∫ x in Icc u w, D x ≤ exp (g * k) * (exp w - exp u) := by
    calc _ ≤ ∫ x in Icc u w, exp (g * k) * exp x := setIntegral_mono_on S.integrable.integrableOn
          (continuous_exp.integrableOn_Icc.const_mul _) measurableSet_Icc fun x _ => below_exp S x
      _ = _ := by rw [integral_const_mul, integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le huw.le, integral_exp]
  have h0 : 0 < ∫ x in Icc u w, D x := chance_pos S.pos S.integrable huw Ioo_subset_Icc_self
  have h2 := exp_lt_exp.2 huw
  have h3 := log_le_log h0 h1
  rw [log_mul (exp_pos _).ne' (by linarith), log_exp] at h3
  have h4 := split_le ht h2
  rw [log_exp] at h4
  linarith

/-- A failure at the last age, with the slope `1 - h`. -/
lemma last_le (S : SmallLaw D k g b M) {h : ℝ} (hh : 0 < h) (u : ℝ) : log (D u) - (1 - h) * u ≤ g * k + k * (h * (log (b * k * h) - 1)) := by
  have hk := S.hk
  have hb := S.hb
  have h1 := log_le_log (S.pos u) (S.dens u)
  rw [log_exp] at h1
  -- `h u - e^{u / k} / b` is highest where `e^{u / k} = b k h`
  have h2 := add_one_le_exp (u / k - log (b * k * h))
  rw [exp_sub, exp_log (by positivity), le_div_iff₀ (by positivity)] at h2
  have e : h * u - exp (u / k) / b = (b * k * h * (u / k) - exp (u / k)) / b := by field_simp
  have h3 : h * u - exp (u / k) / b ≤ k * (h * (log (b * k * h) - 1)) := by
    rw [e, div_le_iff₀ hb]; nlinarith
  linarith

/-! ## The rows, against the law that stops at `m` -/

/-- Every failure is at `m` or before, and every range that has a beginning begins before `m`. -/
def Fits (m : ℝ) : Known → Prop
  | .failedAt y => y ≤ m
  | .running y => y < m
  | .failedBy _ => True
  | .failedBetween l _ => l < m

/-- `t` of the row, of the law's rate `r`; 0 for a row with no beginning. -/
noncomputable def rowT (m r : ℝ) : Known → ℝ
  | .running y => tee (r * (y - m))
  | .failedBetween l z => if z < m then tee (r * (l - z)) else tee (r * (l - m))
  | _ => 0

open Classical in
/-- The sum of the slopes in the row's ends; `lam` is that of a failure at `m`. -/
noncomputable def slopeSum (m r lam : ℝ) : Known → ℝ
  | .failedAt y => if y = m then lam else 1
  | .running y => -rowT m r (.running y)
  | .failedBy y => if y < m then 1 else 0
  | .failedBetween l z => if z < m then 1 else -rowT m r (.failedBetween l z)

/-- The slopes times the ends, from `m`. -/
noncomputable def slopeAges (m r : ℝ) : Known → ℝ
  | .failedAt y => y - m
  | .running y => -(rowT m r (.running y) * (y - m))
  | .failedBy y => if y < m then y - m else 0
  | .failedBetween l z => if z < m then -(rowT m r (.failedBetween l z) * (l - m)) + (1 + rowT m r (.failedBetween l z)) * (z - m)
      else -(rowT m r (.failedBetween l z) * (l - m))

/-- 1 for a failure at a known age. -/
def isFailure : Known → ℝ
  | .failedAt _ => 1
  | _ => 0

open Classical in
/-- What the row costs for each `k`: `g`, and `(1 + t) M` for one with a beginning; a failure at `m` has more; a unit found failed at `m` or after it nothing. -/
noncomputable def cost (m r lam k g b M : ℝ) : Known → ℝ
  | .failedAt y => if y = m then g + (1 - lam) * (log (b * k * (1 - lam)) - 1) else g
  | .running y => g + (1 + rowT m r (.running y)) * M
  | .failedBy y => if y < m then g else 0
  | .failedBetween l z => g + (1 + rowT m r (.failedBetween l z)) * M

lemma rowT_pos {m r : ℝ} (hr : 0 < r) {row : Row} (h : row.Legal) (hf : Fits m row.known) : 0 ≤ rowT m r row.known := by
  obtain ⟨known, n⟩ := row
  cases known with
  | failedAt y => exact le_rfl
  | failedBy y => exact le_rfl
  | running y => exact (tee_facts (mul_neg_of_pos_of_neg hr (sub_neg.2 hf))).1.le
  | failedBetween l z =>
    simp only [rowT]; split_ifs
    · exact (tee_facts (mul_neg_of_pos_of_neg hr (sub_neg.2 h.2))).1.le
    · exact (tee_facts (mul_neg_of_pos_of_neg hr (sub_neg.2 hf))).1.le

/-- The chances under the power law. -/
lemma power_upto (m : ℝ) {r : ℝ} (hr : 0 < r) (y : ℝ) : ∫ z in Iic y, powerLaw m r z = if y < m then exp (r * (y - m)) else 1 := by
  have key : ∀ y ≤ m, ∫ z in Iic y, powerLaw m r z = exp (r * (y - m)) := by
    intro y hy
    have e : ∫ z in Iic y, powerLaw m r z = ∫ z in Iic y, r * exp (r * (z - m)) := by
      refine setIntegral_congr_fun measurableSet_Iic fun z hz => ?_
      exact ite_eq_left ((mem_Iic.1 hz).trans hy)
    rw [e]
    have h := (integral_exp_mul_Iic hr y)
    have e2 : ∀ z, r * exp (r * (z - m)) = r * exp (-(r * m)) * exp (r * z) := fun z => by
      rw [mul_assoc, ← exp_add]; congr 2; ring
    simp only [e2]
    rw [integral_const_mul, h]
    have e3 : exp (r * (y - m)) = exp (-(r * m)) * exp (r * y) := by rw [← exp_add]; congr 1; ring
    rw [e3]; field_simp
  split_ifs with h
  · exact key y h.le
  · have h := not_lt.1 h
    have d := powerLaw_density m hr
    have e : ∫ z in Iic y, powerLaw m r z = ∫ z in Iic m, powerLaw m r z := by
      rw [← Iic_union_Ioc_eq_Iic h, setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc d.integrable.integrableOn d.integrable.integrableOn]
      have : ∫ z in Ioc m y, powerLaw m r z = 0 := by
        refine setIntegral_eq_zero_of_forall_eq_zero fun z hz => ite_eq_right (not_le.2 hz.1)
      rw [this, add_zero]
    rw [e, key m le_rfl]; simp

lemma power_after (m : ℝ) {r : ℝ} (hr : 0 < r) {y : ℝ} (hy : y < m) : ∫ z in Ici y, powerLaw m r z = 1 - exp (r * (y - m)) := by
  have d := powerLaw_density m hr
  rw [chance_after d.integrable d.one, power_upto m hr, ite_eq_left hy]

lemma power_between (m : ℝ) {r : ℝ} (hr : 0 < r) {l z : ℝ} (hlz : l < z) (hl : l < m) : ∫ x in Icc l z, powerLaw m r x =
    (if z < m then exp (r * (z - m)) else 1) - exp (r * (l - m)) := by
  have d := powerLaw_density m hr
  rw [integral_Icc_eq_integral_Ioc]
  have h := setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc (d.integrable.integrableOn (s := Iic l)) (d.integrable.integrableOn (s := Ioc l z))
  rw [Iic_union_Ioc_eq_Iic hlz.le, power_upto m hr, power_upto m hr l, ite_eq_left hl] at h
  linarith

/-- One row of a member against the same row of the law. -/
lemma row_le (S : SmallLaw D k g b M) {m r lam : ℝ} (hr : 0 < r) (hlam : lam < 1) {row : Row} (h : row.Legal) (hf : Fits m row.known)
    (ht : b * k * rowT m r row.known ≤ 1) {ρ : ℝ} (hρ : 0 < ρ) (a : ℝ) :
    log (row.known.lik (placed D ρ a)) ≤ isFailure row.known * (log ρ - log r) + log (row.known.lik (powerLaw m r)) +
      (ρ - r) * slopeAges m r row.known + (ρ * m - a) * slopeSum m r lam row.known + k * cost m r lam k g b M row.known := by
  have hk := S.hk
  have hMk : 0 < M * k := mul_pos S.hM S.hk
  obtain ⟨known, n⟩ := row
  cases known with
  | failedAt y =>
    show log (ρ * D (ρ * y - a)) ≤ 1 * _ + log (powerLaw m r y) + _ + _ + _
    have hy : y ≤ m := hf
    rw [log_mul hρ.ne' (S.pos _).ne', powerLaw, ite_eq_left hy, log_mul hr.ne' (exp_pos _).ne', log_exp]
    simp only [slopeAges, slopeSum, cost]
    split_ifs with hym
    · have := last_le S (h := 1 - lam) (by linarith) (ρ * y - a)
      subst hym
      rw [sub_self, mul_zero, mul_zero]
      nlinarith
    · have h1 := log_le_log (S.pos (ρ * y - a)) (below_exp S (ρ * y - a))
      rw [← exp_add, log_exp] at h1
      nlinarith
  | running y =>
    have hy : y < m := hf
    have ht : b * k * tee (r * (y - m)) ≤ 1 := ht
    obtain ⟨t0, ts⟩ := tee_facts (mul_neg_of_pos_of_neg hr (sub_neg.2 hy))
    show log (∫ z in Ici y, placed D ρ a z) ≤ 0 * _ + log (∫ z in Ici y, powerLaw m r z) + _ + _ + _
    rw [(chance_placed (p := (ρ, a)) D hρ y y).1, power_after m hr hy]
    have := from_le S t0 ht (ρ * y - a)
    simp only [slopeAges, slopeSum, cost, rowT]
    nlinarith
  | failedBy y =>
    show log (∫ z in Iic y, placed D ρ a z) ≤ 0 * _ + log (∫ z in Iic y, powerLaw m r z) + _ + _ + _
    rw [(chance_placed (p := (ρ, a)) D hρ y y).2.1, power_upto m hr]
    simp only [slopeAges, slopeSum, cost]
    split_ifs with hy
    · have := upto_le S (ρ * y - a)
      rw [log_exp]; nlinarith
    · have h0 : 0 < ∫ x in Iic (ρ * y - a), D x := chance_pos S.pos S.integrable (show ρ * y - a - 1 < ρ * y - a by linarith) fun z hz => hz.2.le
      have h1 : ∫ x in Iic (ρ * y - a), D x ≤ 1 := by
        rw [← S.one]; exact setIntegral_le_integral S.integrable (.of_forall fun x => (S.pos x).le)
      have := log_nonpos h0.le h1
      rw [log_one]; linarith
  | failedBetween l z =>
    have hl : l < m := hf
    have hlz : l < z := h.2
    have hu : ρ * l - a < ρ * z - a := by nlinarith
    show log (∫ x in Icc l z, placed D ρ a x) ≤ 0 * _ + log (∫ x in Icc l z, powerLaw m r x) + _ + _ + _
    rw [(chance_placed (p := (ρ, a)) D hρ l z).2.2, power_between m hr hlz hl]
    simp only [slopeAges, slopeSum, cost, rowT] at ht ⊢
    split_ifs with hz
    · rw [ite_eq_left hz] at ht
      obtain ⟨t0, ts⟩ := tee_facts (mul_neg_of_pos_of_neg hr (sub_neg.2 hlz))
      set t := tee (r * (l - z))
      have h1 := between_le S t0 hu
      have h2 : 0 < 1 - exp (r * (l - z)) := by linarith [exp_lt_one_iff.2 (mul_neg_of_pos_of_neg hr (sub_neg.2 hlz))]
      have h3 : log (exp (r * (z - m)) - exp (r * (l - m))) = r * (z - m) + log (1 - exp (r * (l - z))) := by
        have e : exp (r * (z - m)) - exp (r * (l - m)) = exp (r * (z - m)) * (1 - exp (r * (l - z))) := by
          have e2 : exp (r * (l - m)) = exp (r * (z - m)) * exp (r * (l - z)) := by rw [← exp_add]; congr 1; ring
          rw [e2]; ring
        rw [e, log_mul (exp_pos _).ne' h2.ne', log_exp]
      rw [h3]
      have h4 : 0 ≤ (1 + t) * (M * k) := by positivity
      nlinarith
    · rw [ite_eq_right hz] at ht
      obtain ⟨t0, ts⟩ := tee_facts (mul_neg_of_pos_of_neg hr (sub_neg.2 hl))
      have h1 := from_le S t0 ht (ρ * l - a)
      have h0 : 0 < ∫ x in Icc (ρ * l - a) (ρ * z - a), D x := chance_pos S.pos S.integrable hu Ioo_subset_Icc_self
      have h2 : ∫ x in Icc (ρ * l - a) (ρ * z - a), D x ≤ ∫ x in Ici (ρ * l - a), D x :=
        setIntegral_mono_set S.integrable.integrableOn (.of_forall fun x => (S.pos x).le) (.of_forall Icc_subset_Ici_self)
      have h3 := log_le_log h0 h2
      nlinarith

/-! ## All rows -/

/-- `E`, the failures at known ages. -/
noncomputable def fails (rows : List Row) : ℝ := (rows.map fun row => row.n * isFailure row.known).sum

open Classical in
/-- `n_T`, the failures at `m`. -/
noncomputable def atLast (rows : List Row) (m : ℝ) : ℝ := (rows.map fun row => row.n * if row.known = .failedAt m then 1 else 0).sum

open Classical in
/-- What the program and the page call `C`: `γ` for each unit and `(1 + t) M` for each with a beginning; 0 for a unit found failed at `m` or after it. -/
noncomputable def bigC (rows : List Row) (m r g M : ℝ) : ℝ := (rows.map fun row => row.n * match row.known with
  | .failedAt _ => g
  | .failedBy y => if y < m then g else 0
  | known => g + (1 + rowT m r known) * M).sum

/-- **Theorems 7 and 12** of larger_families.rst. The law stops at `m` and has the rate `r`; every failure is at `m` or before it, every other range that
begins somewhere begins before `m`. With the slopes of the rows' ends, the number `lam` for the failures at `m` makes them add up to 0, and `r` is
the best rate, which is that the slopes times the ends add up to `-E`. Then a member with a small shape `k`, at any spread and place, is above the
law by at most `k (A log (b k A / n_T) - A + C)`, `A = n_T (1 - lam)`, if `lam < 1` and `b k t ≤ 1` for the rows. -/
theorem families_small_shapes (S : SmallLaw D k g b M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {m r lam : ℝ} (hr : 0 < r) (hlam : lam < 1)
    (hf : ∀ row ∈ rows, Fits m row.known) (ht : ∀ row ∈ rows, b * k * rowT m r row.known ≤ 1)
    (zero : (rows.map fun row => row.n * slopeSum m r lam row.known).sum = 0)
    (rate : r * (rows.map fun row => row.n * slopeAges m r row.known).sum = -fails rows) {ρ : ℝ} (hρ : 0 < ρ) (a : ℝ) :
    logLik rows (placed D ρ a) ≤ logLik rows (powerLaw m r) +
      k * (atLast rows m * ((1 - lam) * (log (b * k * (1 - lam)) - 1)) + bigC rows m r g M) := by
  classical
  have hE : 0 ≤ fails rows := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr', rfl⟩ := List.mem_map.1 hx
    refine mul_nonneg (h row hr').1.le ?_
    cases row.known <;> simp [isFailure]
  have h1 : logLik rows (placed D ρ a) ≤ (rows.map fun row => row.n * (isFailure row.known * (log ρ - log r) + log (row.known.lik (powerLaw m r)) +
      (ρ - r) * slopeAges m r row.known + (ρ * m - a) * slopeSum m r lam row.known + k * cost m r lam k g b M row.known)).sum :=
    List.sum_le_sum fun row hr' => mul_le_mul_of_nonneg_left (row_le S hr hlam (h row hr') (hf row hr') (ht row hr') hρ a) (h row hr').1.le
  have h2 : (rows.map fun row => row.n * (isFailure row.known * (log ρ - log r) + log (row.known.lik (powerLaw m r)) +
      (ρ - r) * slopeAges m r row.known + (ρ * m - a) * slopeSum m r lam row.known + k * cost m r lam k g b M row.known)).sum =
      fails rows * (log ρ - log r) + logLik rows (powerLaw m r) + (ρ - r) * (rows.map fun row => row.n * slopeAges m r row.known).sum +
        (ρ * m - a) * (rows.map fun row => row.n * slopeSum m r lam row.known).sum +
        k * (atLast rows m * ((1 - lam) * (log (b * k * (1 - lam)) - 1)) + bigC rows m r g M) := by
    rw [fails, logLik, atLast, bigC]
    clear h hf ht zero rate hE h1
    induction rows with
    | nil => simp
    | cons row rows ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih]
      obtain ⟨known, n⟩ := row
      cases known with
      | failedAt y =>
        by_cases hy : y = m
        · simp only [cost, hy, if_true]; ring
        · simp only [cost, hy, if_false, Known.failedAt.injEq]; ring
      | running y => simp only [cost, reduceCtorEq, if_false]; ring
      | failedBy y => simp only [cost, reduceCtorEq, if_false]; ring
      | failedBetween l z => simp only [cost, reduceCtorEq, if_false]; ring
  have h3 : (ρ - r) * (rows.map fun row => row.n * slopeAges m r row.known).sum = -(fails rows * (ρ / r - 1)) := by
    have e : (rows.map fun row => row.n * slopeAges m r row.known).sum = -fails rows / r := by rw [← rate]; field_simp
    rw [e]; field_simp
  have h4 := log_le_sub_one_of_pos (div_pos hρ hr)
  rw [log_div hρ.ne' hr.ne'] at h4
  have h5 := mul_le_mul_of_nonneg_left h4 hE
  rw [h2, zero, mul_zero, h3] at h1
  linarith

/-- And that is below 0 for `k < k₀ = n_T / (b A) e^{1 - C / A}`. -/
theorem families_small_enough {A C nT : ℝ} (hk : 0 < k) (hb : 0 < b) (hA : 0 < A) (hn : 0 < nT) (hk0 : k < nT / (b * A) * exp (1 - C / A)) :
    k * (nT * (A / nT * (log (b * k * (A / nT)) - 1)) + C) < 0 := by
  have h1 := log_lt_log hk hk0
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, log_div hn.ne' (by positivity)] at h1
  have e : log (b * k * (A / nT)) = log (b * A) + log k - log nT := by
    have : b * k * (A / nT) = b * A * k / nT := by ring
    rw [this, log_div (by positivity) hn.ne', log_mul (by positivity) hk.ne']
  have h2 : log (b * k * (A / nT)) - 1 < -(C / A) := by rw [e]; linarith
  have h3 := mul_lt_mul_of_pos_left h2 hA
  have e2 : A * -(C / A) = -C := by field_simp
  have e3 : nT * (A / nT * (log (b * k * (A / nT)) - 1)) = A * (log (b * k * (A / nT)) - 1) := by field_simp
  rw [e3]
  exact mul_neg_of_pos_of_neg hk (by linarith)

end Surpyval.LargerFamiliesNone

#print axioms Surpyval.LargerFamiliesNone.families_small_shapes
#print axioms Surpyval.LargerFamiliesNone.families_small_enough
