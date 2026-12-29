import SurpyvalProofs.LargerFamiliesPrekopa

/-!
The data of larger_families.rst on the log of the age, `y`, and its log-likelihood under any density; and what Theorems 4, 8 and 13
share: a family whose density of `u = ρ y - a` is `exp (C s + ψ (s, u))` with `ψ` jointly concave has the log-likelihood
`N C(s)` plus a jointly concave function of `(s, ρ, a)`, for every kind of row, and `C` is convex.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesPrekopa

namespace Surpyval.LargerFamiliesRows

/-! ## The data -/

/-- What is known of a unit, on the log of the age. -/
inductive Known where
  /-- it failed at `y` (`c = 0`) -/
  | failedAt (y : ℝ)
  /-- it was still running at `y` (`c = 1`) -/
  | running (y : ℝ)
  /-- it was found failed at `y` (`c = -1`) -/
  | failedBy (y : ℝ)
  /-- it failed between `l` and `r` (`c = 2`) -/
  | failedBetween (l r : ℝ)

/-- A row: `n` units, or a weight, of which the same is known. -/
structure Row where
  /-- what is known -/
  known : Known
  /-- the count or weight -/
  n : ℝ

/-- The rows that make sense: a weight above 0, and an interval with a length. -/
def Row.Legal (row : Row) : Prop :=
  0 < row.n ∧ match row.known with
    | .failedBetween l r => l < r
    | _ => True

/-- The ages that a row allows. -/
def Known.range : Known → Set ℝ
  | .failedAt y => {y}
  | .running y => Ici y
  | .failedBy y => Iic y
  | .failedBetween l r => Icc l r

/-- What is known has, under the density `g`, this density (a failure at a known age) or chance (any other row). -/
noncomputable def Known.lik (g : ℝ → ℝ) (known : Known) : ℝ :=
  match known with
  | .failedAt y => g y
  | other => ∫ y in other.range, g y

/-- The log-likelihood of the data under the density `g` of the log of the age. -/
noncomputable def logLik (rows : List Row) (g : ℝ → ℝ) : ℝ :=
  (rows.map fun row => row.n * log (row.known.lik g)).sum

/-- `N`, the sum of the weights. -/
def total (rows : List Row) : ℝ := (rows.map Row.n).sum

/-! ## Placed and spread -/

/-- The density of `y` when `u = ρ y - a` has the density `d`. -/
def placed (d : ℝ → ℝ) (r a y : ℝ) : ℝ := r * d (r * y - a)

lemma integral_placed (d : ℝ → ℝ) {r : ℝ} (hr : 0 < r) (a : ℝ) {S : Set ℝ} (hS : MeasurableSet S) :
    ∫ y in S, placed d r a y = ∫ u, indicator {u | (u + a) / r ∈ S} d u := by
  rw [← integral_indicator hS]
  have h1 := Measure.integral_comp_mul_left (fun x => indicator {u | (u + a) / r ∈ S} d (x - a)) r
  rw [integral_sub_right_eq_self (fun u => indicator {u | (u + a) / r ∈ S} d u) a, abs_of_pos (inv_pos.2 hr)] at h1
  have h2 : ∫ u, indicator {u | (u + a) / r ∈ S} d u = r * ∫ y, indicator {u | (u + a) / r ∈ S} d (r * y - a) := by
    rw [h1, smul_eq_mul, mul_inv_cancel_left₀ hr.ne']
  rw [h2, ← integral_const_mul]
  refine integral_congr_ae (.of_forall fun y => ?_)
  have e : (r * y - a + a) / r = y := by field_simp; ring
  have hm : r * y - a ∈ {u | (u + a) / r ∈ S} ↔ y ∈ S := by
    show (r * y - a + a) / r ∈ S ↔ y ∈ S
    rw [e]
  by_cases hy : y ∈ S
  · simp only [indicator_of_mem hy, indicator_of_mem (hm.2 hy), placed]
  · simp only [indicator_of_notMem hy, indicator_of_notMem (mt hm.1 hy), mul_zero]

/-! ## A family with one shape -/

/-- A family of densities of `u`, one for each shape `s > 0`, of the form `exp (C s + ψ (s, u))` with `ψ` concave in both together. -/
structure Family where
  /-- the part that depends on the shape alone -/
  C : ℝ → ℝ
  /-- the part that is concave in the shape and `u` together -/
  psi : ℝ × ℝ → ℝ
  concave : ConcaveOn ℝ (Ioi 0 ×ˢ univ) psi
  integrable : ∀ s, 0 < s → Integrable fun u => exp (psi (s, u))
  bounded : ∀ s, 0 < s → BddAbove (range fun u => exp (psi (s, u)))

/-- Its density of `u`. -/
noncomputable def Family.dens (F : Family) (s u : ℝ) : ℝ := exp (F.C s + F.psi (s, u))

/-- The parameters `(s, ρ, a)`. -/
def Params : Set (ℝ × ℝ × ℝ) := {p | 0 < p.1 ∧ 0 < p.2.1}

lemma convex_params : Convex ℝ Params := by
  refine convex_iff_forall_pos.2 fun x hx y hy a b ha hb _ => ⟨?_, ?_⟩
  · exact add_pos (mul_pos ha hx.1) (mul_pos hb hy.1)
  · exact add_pos (mul_pos ha hx.2) (mul_pos hb hy.2)

variable (F : Family)

open Classical in
/-- `exp ψ` where `u` is a place that the range `S` allows, 0 elsewhere. -/
noncomputable def cut (S : Set ℝ) (p : (ℝ × ℝ × ℝ) × ℝ) : ℝ :=
  if 0 < p.1.1 ∧ 0 < p.1.2.1 ∧ (p.2 + p.1.2.2) / p.1.2.1 ∈ S then exp (F.psi (p.1.1, p.2)) else 0

lemma cut_logConcave {S : Set ℝ} (hS : Convex ℝ S) : LogConcave (cut F S) := by
  constructor
  · intro x; unfold cut; split_ifs <;> positivity
  rintro ⟨⟨s, r, a⟩, u⟩ ⟨⟨s', r', a'⟩, u'⟩ α β hα hβ hαβ
  simp only [cut, Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
  by_cases h1 : 0 < s ∧ 0 < r ∧ (u + a) / r ∈ S
  swap
  · rw [ite_eq_right h1, zero_rpow hα.ne', zero_mul]; split_ifs <;> positivity
  by_cases h2 : 0 < s' ∧ 0 < r' ∧ (u' + a') / r' ∈ S
  swap
  · rw [ite_eq_right h2, zero_rpow hβ.ne', mul_zero]; split_ifs <;> positivity
  have hs := add_pos (mul_pos hα h1.1) (mul_pos hβ h2.1)
  have hr := add_pos (mul_pos hα h1.2.1) (mul_pos hβ h2.2.1)
  have hr1 := h1.2.1
  have hr2 := h2.2.1
  have hmem : (α * u + β * u' + (α * a + β * a')) / (α * r + β * r') ∈ S := by
    have := hS h1.2.2 h2.2.2 (a := α * r / (α * r + β * r')) (b := β * r' / (α * r + β * r')) (by positivity)
      (by positivity) (by rw [← add_div, div_self hr.ne'])
    convert this using 1
    simp only [smul_eq_mul]; field_simp; ring
  rw [ite_eq_left h1, ite_eq_left h2, ite_eq_left ⟨hs, hr, hmem⟩, ← exp_mul, ← exp_mul, ← exp_add, exp_le_exp]
  have := F.concave.2 (x := (s, u)) (y := (s', u')) ⟨h1.1, mem_univ _⟩ ⟨h2.1, mem_univ _⟩ hα.le hβ.le hαβ
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul] at this
  linarith

lemma cut_eq {S : Set ℝ} {p : ℝ × ℝ × ℝ} (hp : p ∈ Params) :
    (fun u => cut F S (p, u)) = indicator {u | (u + p.2.2) / p.2.1 ∈ S} fun u => exp (F.psi (p.1, u)) := by
  have h1 : 0 < p.1 := hp.1
  have h2 : 0 < p.2.1 := hp.2
  ext u
  by_cases hu : (u + p.2.2) / p.2.1 ∈ S
  · rw [indicator_of_mem (show u ∈ {u | (u + p.2.2) / p.2.1 ∈ S} from hu)]
    exact ite_eq_left ⟨h1, h2, hu⟩
  · rw [indicator_of_notMem (show u ∉ {u | (u + p.2.2) / p.2.1 ∈ S} from hu)]
    exact ite_eq_right fun h => hu h.2.2

lemma measurable_allowed {S : Set ℝ} (hS : MeasurableSet S) (r a : ℝ) : MeasurableSet {u : ℝ | (u + a) / r ∈ S} :=
  (show Measurable fun u : ℝ => (u + a) / r by fun_prop) hS

lemma cut_integral_logConcave {S : Set ℝ} (hS : Convex ℝ S) : LogConcave fun p => ∫ u, cut F S (p, u) := by
  have zero : ∀ p : ℝ × ℝ × ℝ, p ∉ Params → (fun u => cut F S (p, u)) = fun _ => 0 := by
    intro p hp; ext u
    simp only [cut]; rw [ite_eq_right]; exact fun h => hp ⟨h.1, h.2.1⟩
  refine families_prekopa (cut_logConcave F hS) (fun p => ?_) fun p => ?_
  · by_cases hp : p ∈ Params
    · obtain ⟨M, hM⟩ := F.bounded p.1 hp.1
      refine ⟨M, ?_⟩
      rintro _ ⟨u, rfl⟩
      have h1 : exp (F.psi (p.1, u)) ≤ M := hM ⟨u, rfl⟩
      simp only [cut]; split_ifs
      · exact h1
      · exact (exp_pos _).le.trans h1
    · rw [zero p hp]; exact ⟨0, by rintro _ ⟨u, rfl⟩; exact le_rfl⟩
  · by_cases hp : p ∈ Params
    · rw [cut_eq F hp]
      exact (F.integrable p.1 hp.1).indicator (measurable_allowed hS.ordConnected.measurableSet _ _)
    · rw [zero p hp]; exact integrable_zero _ _ _

/-- A log-concave function that is above 0 on a convex set has a concave log there. -/
lemma LogConcave.concaveOn_log {E : Type*} [AddCommGroup E] [Module ℝ E] {f : E → ℝ} (hf : LogConcave f) {D : Set E}
    (hD : Convex ℝ D) (hpos : ∀ x ∈ D, 0 < f x) : ConcaveOn ℝ D fun x => log (f x) := by
  refine concaveOn_iff_forall_pos.2 ⟨hD, fun x hx y hy a b ha hb hab => ?_⟩
  have hx' := hpos x hx
  have hy' := hpos y hy
  simp only [smul_eq_mul]
  rw [← log_rpow hx', ← log_rpow hy', ← log_mul (rpow_pos_of_pos hx' _).ne' (rpow_pos_of_pos hy' _).ne']
  exact log_le_log (by positivity) (hf.2 x y a b ha hb hab)

/-- The integral of `cut` over a range with a length is above 0. -/
lemma cut_integral_pos {S : Set ℝ} (hS : Convex ℝ S) {l r : ℝ} (hlr : l < r) (hsub : Ioo l r ⊆ S) {p : ℝ × ℝ × ℝ}
    (hp : p ∈ Params) : 0 < ∫ u, cut F S (p, u) := by
  have hm := measurable_allowed hS.ordConnected.measurableSet p.2.1 p.2.2
  rw [cut_eq F hp, integral_indicator hm]
  refine (setIntegral_pos_iff_support_of_nonneg_ae (.of_forall fun u => (exp_pos _).le)
    (F.integrable p.1 hp.1).integrableOn).2 ?_
  have : (Function.support fun u => exp (F.psi (p.1, u))) = univ := by
    ext u; simp [(exp_pos _).ne']
  rw [this, univ_inter]
  have hr := hp.2
  refine lt_of_lt_of_le ?_ (measure_mono (show Ioo (p.2.1 * l - p.2.2) (p.2.1 * r - p.2.2) ⊆ _ from fun u hu => hsub ⟨?_, ?_⟩))
  · rw [Real.volume_Ioo]; simp only [ENNReal.ofReal_pos]; nlinarith
  · rw [lt_div_iff₀ hr]; linarith [hu.1]
  · rw [div_lt_iff₀ hr]; linarith [hu.2]

/-- The chance of a range under a member. -/
lemma chance_eq {S : Set ℝ} (hS : Convex ℝ S) {p : ℝ × ℝ × ℝ} (hp : p ∈ Params) :
    ∫ y in S, placed (F.dens p.1) p.2.1 p.2.2 y = exp (F.C p.1) * ∫ u, cut F S (p, u) := by
  rw [integral_placed _ hp.2 _ hS.ordConnected.measurableSet, cut_eq F hp, ← integral_const_mul]
  refine integral_congr_ae (.of_forall fun u => ?_)
  simp only [indicator, Family.dens, exp_add]
  split_ifs <;> simp

/-- What one row adds, less its weight times `C`, is jointly concave. -/
lemma row_concave {row : Row} (hrow : row.Legal) :
    ConcaveOn ℝ Params fun p => row.n * log (row.known.lik (placed (F.dens p.1) p.2.1 p.2.2)) - row.n * F.C p.1 := by
  have ranges : ∀ (S : Set ℝ) (l r : ℝ), Convex ℝ S → l < r → Ioo l r ⊆ S → ConcaveOn ℝ Params fun p =>
      row.n * log (∫ y in S, placed (F.dens p.1) p.2.1 p.2.2 y) - row.n * F.C p.1 := by
    intro S l r hS hlr hsub
    have pos := fun p hp => cut_integral_pos F hS hlr hsub (p := p) hp
    refine ((LogConcave.concaveOn_log (cut_integral_logConcave F hS) convex_params pos).smul hrow.1.le).congr fun p hp => ?_
    simp only [smul_eq_mul]
    rw [chance_eq F hS hp, log_mul (exp_pos _).ne' (pos p hp).ne', log_exp]; ring
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    have h1 : ConcaveOn ℝ Params fun p => log p.2.1 := by
      refine ⟨convex_params, fun x hx y hy a b ha hb hab => ?_⟩
      exact strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx.2) (mem_Ioi.2 hy.2) ha hb hab
    have h2 : ConcaveOn ℝ Params fun p => F.psi (p.1, p.2.1 * y - p.2.2) := by
      refine ⟨convex_params, fun x hx z hz a b ha hb hab => ?_⟩
      have := F.concave.2 (x := (x.1, x.2.1 * y - x.2.2)) (y := (z.1, z.2.1 * y - z.2.2)) ⟨hx.1, mem_univ _⟩
        ⟨hz.1, mem_univ _⟩ ha hb hab
      convert this using 2
      simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd]
      congr 1; ring
    refine ((h1.add h2).smul hrow.1.le).congr fun p hp => ?_
    simp only [Known.lik, placed, Family.dens, smul_eq_mul, Pi.add_apply]
    rw [log_mul hp.2.ne' (exp_pos _).ne', log_exp]; ring
  | .running y => exact ranges (Ici y) y (y + 1) (convex_Ici y) (by linarith) fun z hz => hz.1.le
  | .failedBy y => exact ranges (Iic y) (y - 1) y (convex_Iic y) (by linarith) fun z hz => hz.2.le
  | .failedBetween l r => exact ranges (Icc l r) l r (convex_Icc l r) hrow.2 Ioo_subset_Icc_self

/-- What **Theorems 4, 8 and 13** of larger_families.rst share. For every kind of row, the log-likelihood is `N C(s)` plus a jointly concave
function of `(s, ρ, a)`. -/
theorem families_jointly_concave {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Params fun p => logLik rows (placed (F.dens p.1) p.2.1 p.2.2) - total rows * F.C p.1 := by
  induction rows with
  | nil => simpa [logLik, total] using concaveOn_const 0 convex_params
  | cons row rows ih =>
    refine ((row_concave F (h row List.mem_cons_self)).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))).congr
      fun p _ => ?_
    simp only [logLik, total, List.map_cons, List.sum_cons, Pi.add_apply]; ring

/-- And `C` is convex, as the densities have the integral 1. -/
theorem families_constant_convex (h1 : ∀ s, 0 < s → ∫ u, F.dens s u = 1) : ConvexOn ℝ (Ioi 0) F.C := by
  have hc := (LogConcave.concaveOn_log (cut_integral_logConcave F convex_univ) convex_params fun p hp =>
    cut_integral_pos F convex_univ zero_lt_one (subset_univ _) hp).neg
  have e : ∀ s, 0 < s → F.C s = -log (∫ u, cut F univ ((s, 1, 0), u)) := by
    intro s hs
    have hp : ((s, 1, 0) : ℝ × ℝ × ℝ) ∈ Params := ⟨hs, one_pos⟩
    have h2 := chance_eq F convex_univ hp
    have h3 : ∫ y in univ, placed (F.dens s) 1 0 y = 1 := by simpa [placed] using h1 s hs
    rw [h3] at h2
    have h4 := cut_integral_pos F convex_univ zero_lt_one (subset_univ _) hp
    have h5 := congrArg log h2
    rw [log_one, log_mul (exp_pos _).ne' h4.ne', log_exp] at h5
    linarith
  refine ⟨convex_Ioi 0, fun s hs t ht a b ha hb hab => ?_⟩
  have hst : 0 < a * s + b * t := (convex_Ioi (0 : ℝ)) hs ht ha hb hab
  have := hc.2 (x := (s, 1, 0)) (y := (t, 1, 0)) ⟨hs, one_pos⟩ ⟨ht, one_pos⟩ ha hb hab
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, mul_one, mul_zero, add_zero, hab, Pi.neg_apply] at this
  simp only [smul_eq_mul]
  rw [e _ hst, e s hs, e t ht]
  exact this

/-- The perspective `s φ(u / s)` of a convex `φ` is jointly convex. -/
lemma convex_perspective {f : ℝ → ℝ} (hf : ConvexOn ℝ univ f) :
    ConvexOn ℝ (Ioi 0 ×ˢ univ) fun p : ℝ × ℝ => p.1 * f (p.2 / p.1) := by
  refine ⟨(convex_Ioi 0).prod convex_univ, ?_⟩
  rintro ⟨s, u⟩ ⟨hs, -⟩ ⟨t, w⟩ ⟨ht, -⟩ a b ha hb hab
  have hs : 0 < s := hs
  have ht : 0 < t := ht
  have hst : 0 < a * s + b * t := (convex_Ioi (0 : ℝ)) hs ht ha hb hab
  have h := hf.2 (mem_univ (u / s)) (mem_univ (w / t)) (show 0 ≤ a * s / (a * s + b * t) by positivity)
    (show 0 ≤ b * t / (a * s + b * t) by positivity) (by rw [← add_div, div_self hst.ne'])
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul] at h ⊢
  have e : a * s / (a * s + b * t) * (u / s) + b * t / (a * s + b * t) * (w / t) = (a * u + b * w) / (a * s + b * t) := by
    field_simp
  rw [e] at h
  calc (a * s + b * t) * f ((a * u + b * w) / (a * s + b * t))
      ≤ (a * s + b * t) * (a * s / (a * s + b * t) * f (u / s) + b * t / (a * s + b * t) * f (w / t)) :=
        mul_le_mul_of_nonneg_left h hst.le
    _ = _ := by field_simp

end Surpyval.LargerFamiliesRows

#print axioms Surpyval.LargerFamiliesRows.families_jointly_concave
#print axioms Surpyval.LargerFamiliesRows.families_constant_convex
