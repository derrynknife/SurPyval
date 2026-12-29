import SurpyvalProofs.LargerFamiliesLaws
import SurpyvalProofs.GeneralLogConcave

/-!
Theorem 3 of larger_families.rst, first half: where every row is a unit found failed or one still running, no age explains them all,
and the mean age of those found failed is not above that of those running, there is no best answer; and the densities of the
GeneralizedGamma (every `Q`) and of the ExpoWeibull are strictly log-concave.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws
open Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesExpoWeibull
open Surpyval.GeneralLogConcave

namespace Surpyval.LargerFamiliesOneSided

/-- Every law of `M` has a strictly log-concave density of the log age. -/
def LogConcaveLaws (M : Set (ℝ → ℝ)) : Prop :=
  ∀ g ∈ M, ∃ ψ, LogConcaveLaw (fun z => ∫ y in Iic z, g y) g ψ ∧ StrictAnti ψ

/-! ## The two families -/

lemma bell (z : ℝ) : HasDerivAt (fun z : ℝ => exp (-z ^ 2 / 2)) (exp (-z ^ 2 / 2) * -z) z := by
  refine (((hasDerivAt_pow 2 z).neg.div_const 2).exp).congr_deriv ?_
  simp; ring

/-- The GeneralizedGammas, with every `Q`. -/
theorem gg_logConcave : LogConcaveLaws GG := by
  rintro _ ⟨mu, s, Q, hs, rfl⟩
  obtain ⟨p, i, o⟩ := ggLaw_law (mu := mu) Q hs
  have hw : ∀ y, HasDerivAt (fun y => (y - mu) / s) (1 / s) y := fun y =>
    ((hasDerivAt_id y).sub_const mu).div_const s
  rcases eq_or_ne Q 0 with rfl | hQ
  · refine ⟨fun y => -((y - mu) / s) / s, ?_, fun a b hab => ?_⟩
    · refine LogConcaveLaw.of_density (fun y => ?_) p (fun a b hab => ?_) i o
      · have e : ggLaw mu s 0 = fun y => 1 / (s * √(2 * π)) * exp (-((y - mu) / s) ^ 2 / 2) := by
          ext y; rw [ggLaw, ite_eq_left rfl]
        rw [e]
        refine (((bell ((y - mu) / s)).comp y (hw y)).const_mul (1 / (s * √(2 * π)))).congr_deriv ?_
        ring
      · gcongr
    · simp only; gcongr
  · have hQs : ∀ a b, a < b → (1 - exp (Q * ((b - mu) / s))) / (Q * s) < (1 - exp (Q * ((a - mu) / s))) / (Q * s) := by
      intro a b hab
      have hz : (a - mu) / s < (b - mu) / s := by gcongr
      rcases lt_or_gt_of_ne hQ with h | h
      · have h1 : exp (Q * ((b - mu) / s)) < exp (Q * ((a - mu) / s)) := exp_lt_exp.2 (mul_lt_mul_of_neg_left hz h)
        exact div_lt_div_of_neg_of_lt (mul_neg_of_neg_of_pos h hs) (by linarith)
      · have h1 : exp (Q * ((a - mu) / s)) < exp (Q * ((b - mu) / s)) := exp_lt_exp.2 (mul_lt_mul_of_pos_left hz h)
        exact div_lt_div_of_pos_right (by linarith) (mul_pos h hs)
    refine ⟨fun y => (1 - exp (Q * ((y - mu) / s))) / (Q * s), ?_, fun a b hab => hQs a b hab⟩
    refine LogConcaveLaw.of_density (fun y => ?_) p (StrictAnti.antitone fun a b hab => hQs a b hab) i o
    have e : ggLaw mu s Q = ggamma mu s Q := by ext y; rw [ggLaw, ite_eq_right hQ]
    rw [e]
    have h1 := (hw y).const_mul Q
    have h2 := (((h1.sub h1.exp).const_mul (1 / Q ^ 2)).exp).const_mul
      (|Q| * (1 / Q ^ 2) ^ (1 / Q ^ 2) / (s * Gamma (1 / Q ^ 2)))
    refine h2.congr_deriv ?_
    simp only [ggamma, Pi.sub_apply]; field_simp

/-- The ExpoWeibulls. -/
theorem ew_logConcave : LogConcaveLaws EW := by
  rintro g hg
  have p := ew_laws.pos g hg
  have i := ew_laws.integrable g hg
  have o := ew_laws.one g hg
  obtain ⟨al, be, m, ha, hb, hm, rfl⟩ := hg
  have hv : ∀ y, (exp y / al) ^ be = exp (be * (y - log al)) := fun y => by
    nth_rewrite 1 [← exp_log ha]; rw [← exp_sub, ← exp_mul]; congr 1; ring
  have hZ : ∀ y, HasDerivAt (fun y => be * (y - log al)) be y := fun y => by
    simpa using ((hasDerivAt_id y).sub_const (log al)).const_mul be
  have hr : ∀ y, HasDerivAt (fun y => be * rise m (exp (be * (y - log al))))
      (-(be ^ 2 * bend m (exp (be * (y - log al))))) y := by
    intro y
    have h := ((((((hasDeriv_kap (be * (y - log al))).comp y (hZ y)).const_mul (m - 1)).add_const 1).sub
      (hZ y).exp)).const_mul be
    refine h.congr_deriv ?_
    simp only [bend]; ring
  have anti : StrictAnti fun y => be * rise m (exp (be * (y - log al))) := strictAnti_of_deriv_neg fun y => by
    have hB := expoweibull_bend_ge (exp_pos (be * (y - log al))) hm
    rw [(hr y).deriv]
    have := mul_pos (pow_pos hb 2) (hB.2.trans_le hB.1)
    linarith
  refine ⟨_, LogConcaveLaw.of_density (fun y => ?_) p anti.antitone i o, anti⟩
  -- the density is the exponential of `(m - 1) l + z - e^z`, but for a number
  have e : ∀ y, expow al be m y = m * be * exp ((m - 1) * ell (be * (y - log al)) + (be * (y - log al) -
      exp (be * (y - log al)))) := by
    intro y
    simp only [expow, hv]
    rw [rpow_def_of_pos (one_sub_pos _), exp_add, exp_sub, ell, exp_neg]
    rw [mul_comm (log _) (m - 1)]; field_simp
  have e' : expow al be m = fun y => m * be * exp ((m - 1) * ell (be * (y - log al)) + (be * (y - log al) -
      exp (be * (y - log al)))) := funext e
  have h := ((((((hasDeriv_ell (be * (y - log al))).comp y (hZ y)).const_mul (m - 1)).add
    ((hZ y).sub (hZ y).exp))).exp).const_mul (m * be)
  rw [e']
  refine h.congr_deriv ?_
  simp only [rise, Function.comp, Pi.add_apply, Pi.sub_apply]; ring

/-! ## Theorem 3 -/

/-- Rows on one side: units found failed and units still running. -/
def OneSided (rows : List Row) : Prop :=
  ∀ row ∈ rows, match row.known with | .failedBy _ => True | .running _ => True | _ => False

/-- The sums of weight times age, of the units found failed and of those running. -/
def sumFailed (rows : List Row) : ℝ := (rows.map fun row => match row.known with | .failedBy y => row.n * y | _ => 0).sum
def sumRunning (rows : List Row) : ℝ := (rows.map fun row => match row.known with | .running y => row.n * y | _ => 0).sum

/-- `V`, the log-likelihood of a law that gives the same chance of failure at every age. -/
noncomputable def level (rows : List Row) : ℝ :=
  foundFailed rows * log (foundFailed rows / (foundFailed rows + stillRunning rows)) +
    stillRunning rows * log (1 - foundFailed rows / (foundFailed rows + stillRunning rows))

variable {M : Set (ℝ → ℝ)} {g : ℝ → ℝ}

lemma weights_nonneg {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : 0 ≤ foundFailed rows ∧ 0 ≤ stillRunning rows := by
  constructor <;>
  · refine List.sum_nonneg fun x hx => ?_
    obtain ⟨⟨known, n⟩, hr, rfl⟩ := List.mem_map.1 hx
    have := (h _ hr).1
    cases known <;> simp only <;> first | exact le_rfl | exact this.le

/-- If no age explains every row there are units of both kinds. -/
lemma both_kinds {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) : 0 < foundFailed rows ∧ 0 < stillRunning rows := by
  have bound : ∀ l : List Row, OneSided l → (∀ row ∈ l, row.Legal) →
      ((foundFailed l = 0 → ∃ t, ∀ t' ≥ t, ∀ row ∈ l, t' ∈ row.known.range) ∧
        (stillRunning l = 0 → ∃ t, ∀ t' ≤ t, ∀ row ∈ l, t' ∈ row.known.range)) := by
    intro l
    induction l with
    | nil => intro _ _; exact ⟨fun _ => ⟨0, by simp⟩, fun _ => ⟨0, by simp⟩⟩
    | cons row l ih =>
      intro hs h
      have ih := ih (fun r hr => hs r (List.mem_cons_of_mem _ hr)) fun r hr => h r (List.mem_cons_of_mem _ hr)
      have w := weights_nonneg fun r hr => h r (List.mem_cons_of_mem row hr)
      have h0 := hs row List.mem_cons_self
      have hn := (h row List.mem_cons_self).1
      obtain ⟨known, n⟩ := row
      match known with
      | .failedAt y => exact h0.elim
      | .failedBetween l r => exact h0.elim
      | .running y =>
        constructor
        · intro hz
          simp only [foundFailed, List.map_cons, List.sum_cons, zero_add] at hz
          obtain ⟨t, ht⟩ := ih.1 hz
          refine ⟨max t y, fun t' ht' row hr => ?_⟩
          rcases List.mem_cons.1 hr with rfl | hr
          · exact (le_max_right _ _).trans ht'
          · exact ht t' ((le_max_left _ _).trans ht') row hr
        · intro hz
          simp only [stillRunning, List.map_cons, List.sum_cons] at hz w hn
          exact absurd hz (by have := w.2; linarith)
      | .failedBy y =>
        constructor
        · intro hz
          simp only [foundFailed, List.map_cons, List.sum_cons] at hz w hn
          exact absurd hz (by have := w.1; linarith)
        · intro hz
          simp only [stillRunning, List.map_cons, List.sum_cons, zero_add] at hz
          obtain ⟨t, ht⟩ := ih.2 hz
          refine ⟨min t y, fun t' ht' row hr => ?_⟩
          rcases List.mem_cons.1 hr with rfl | hr
          · exact ht'.trans (min_le_right _ _)
          · exact ht t' (ht'.trans (min_le_left _ _)) row hr
  have w := weights_nonneg h
  have b := bound rows hs h
  refine ⟨w.1.lt_of_ne fun e => hno ?_, w.2.lt_of_ne fun e => hno ?_⟩
  · obtain ⟨t, ht⟩ := b.1 e.symm; exact ⟨t, ht t le_rfl⟩
  · obtain ⟨t, ht⟩ := b.2 e.symm; exact ⟨t, ht t le_rfl⟩

/-- A strictly concave function is below its tangent. -/
lemma below_tangent {f : ℝ → ℝ} (hf : StrictConcaveOn ℝ univ f) {x d : ℝ} (hd : HasDerivAt f d x) (y : ℝ) :
    f y ≤ f x + d * (y - x) ∧ (y ≠ x → f y < f x + d * (y - x)) := by
  have strict : y ≠ x → f y < f x + d * (y - x) := by
    intro hne
    rcases lt_or_gt_of_ne hne with h | h
    · have h1 := hf.lt_slope_of_hasDerivAt (mem_univ y) (mem_univ x) h hd
      rw [slope_def_field, lt_div_iff₀ (by linarith)] at h1
      nlinarith
    · have h1 := hf.slope_lt_of_hasDerivAt (mem_univ x) (mem_univ y) h hd
      rw [slope_def_field, div_lt_iff₀ (by linarith)] at h1
      linarith
  refine ⟨?_, strict⟩
  rcases eq_or_ne y x with rfl | h
  · simp
  · exact (strict h).le

/-- The chance up to `y` of a law moved and stretched. -/
lemma upto_placed (g : ℝ → ℝ) {r : ℝ} (hr : 0 < r) (a y : ℝ) : ∫ z in Iic y, placed g r a z = ∫ z in Iic (r * y - a), g z := by
  rw [integral_placed _ hr _ measurableSet_Iic, integral_indicator (measurable_allowed measurableSet_Iic _ _)]
  congr 2; ext u
  show (u + a) / r ≤ y ↔ u ≤ r * y - a
  rw [div_le_iff₀ hr]; constructor <;> intro h <;> linarith

/-- The log-likelihood of one-sided rows from the chance up to an age. -/
noncomputable def fromChance (rows : List Row) (F : ℝ → ℝ) : ℝ :=
  (rows.map fun row => match row.known with
    | .failedBy y => row.n * log (F y) | .running y => row.n * log (1 - F y) | _ => 0).sum

lemma logLik_oneSided (hi : Integrable g) (h1 : ∫ y, g y = 1) {rows : List Row} (hs : OneSided rows) :
    logLik rows g = fromChance rows fun y => ∫ z in Iic y, g z := by
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  have h0 := hs row hr
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y => exact h0.elim
  | .failedBetween l r => exact h0.elim
  | .running y => simp only [Known.lik, Known.range, chance_after hi h1]
  | .failedBy y => simp only [Known.lik, Known.range]

/-- What the tangents at an age `y0` add up to. -/
lemma tangents_sum (rows : List Row) (a b c d y0 : ℝ) :
    (rows.map fun row => match row.known with
      | .failedBy y => row.n * (a + b * (y - y0)) | .running y => row.n * (c + d * (y - y0)) | _ => 0).sum =
      foundFailed rows * a + b * (sumFailed rows - foundFailed rows * y0) + stillRunning rows * c +
        d * (sumRunning rows - stillRunning rows * y0) := by
  induction rows with
  | nil => simp [foundFailed, stillRunning, sumFailed, sumRunning]
  | cons row rows ih =>
    simp only [foundFailed, stillRunning, sumFailed, sumRunning, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    obtain ⟨known, n⟩ := row
    cases known <;> simp only <;> ring

/-- **Theorem 3** of larger_families.rst, in its proof: where the mean age of the units found failed is not above that of those
running, every law is less likely than `V`. -/
theorem families_below_level (hc : LogConcaveLaws M) (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    (hmean : sumFailed rows / foundFailed rows ≤ sumRunning rows / stillRunning rows) (hg : g ∈ M) :
    logLik rows g < level rows := by
  obtain ⟨hA, hB⟩ := both_kinds h hs hno
  obtain ⟨ψ, law, hψ⟩ := hc g hg
  rw [logLik_oneSided (hM.integrable g hg) (hM.one g hg) hs]
  set F := fun y => ∫ z in Iic y, g z with hF
  set A := foundFailed rows
  set B := stillRunning rows
  have hN : 0 < A + B := by positivity
  set p := A / (A + B) with hp
  have hp0 : 0 < p := by positivity
  have hq : 1 - p = B / (A + B) := by rw [hp]; field_simp; ring
  have hq0 : 0 < 1 - p := by rw [hq]; positivity
  have hcont : Continuous F := continuous_iff_continuousAt.2 fun z => (law.density z).continuousAt
  obtain ⟨u, hu⟩ := (law.low.eventually_lt_const hp0).exists
  obtain ⟨v, hv⟩ := (law.high.eventually_const_lt (show p < 1 by linarith)).exists
  obtain ⟨y0, hy0⟩ := mem_range_of_exists_le_of_exists_ge hcont ⟨u, hu.le⟩ ⟨v, hv.le⟩
  have t1 := fun y => below_tangent (law.log_below_strictConcave hψ) (law.hasDeriv_log_below y0).1 y
  have d2 : HasDerivAt (fun z => log (1 - F z)) (-(g y0 / (1 - p))) y0 := by
    have := ((law.density y0).const_sub 1).log (by rw [hy0]; exact hq0.ne')
    refine this.congr_deriv ?_
    rw [hy0]; ring
  have t2 := fun y => below_tangent (law.log_above_strictConcave hψ) d2 y
  simp only [hy0] at t1 t2
  have hsum := tangents_sum rows (log p) (g y0 / p) (log (1 - p)) (-(g y0 / (1 - p))) y0
  have hle : foundFailed rows * log p + g y0 / p * (sumFailed rows - foundFailed rows * y0) +
      stillRunning rows * log (1 - p) + -(g y0 / (1 - p)) * (sumRunning rows - stillRunning rows * y0) ≤ level rows := by
    have e1 : g y0 / p * (sumFailed rows - A * y0) = g y0 * (A + B) * (sumFailed rows / A - y0) := by
      rw [hp]; field_simp
    have e2 : g y0 / (1 - p) * (sumRunning rows - B * y0) = g y0 * (A + B) * (sumRunning rows / B - y0) := by
      rw [hq]; field_simp
    have e3 : level rows = A * log p + B * log (1 - p) := rfl
    have := mul_le_mul_of_nonneg_left hmean (mul_pos (law.pos y0) hN).le
    rw [e3]
    show A * log p + g y0 / p * (sumFailed rows - A * y0) + B * log (1 - p) +
      -(g y0 / (1 - p)) * (sumRunning rows - B * y0) ≤ _
    rw [neg_mul, e1, e2]; linarith
  refine lt_of_lt_of_le ?_ hle
  rw [← hsum]
  -- some row does not end at `y0`
  have hex : ∃ row ∈ rows, ¬y0 ∈ row.known.range := by
    by_contra! hall; exact hno ⟨y0, hall⟩
  obtain ⟨row, hr, hne⟩ := hex
  refine List.sum_lt_sum _ _ (fun row hr => ?_) ⟨row, hr, ?_⟩
  · have h0 := hs row hr
    have hn := (h row hr).1
    obtain ⟨known, n⟩ := row
    match known with
    | .failedAt y => exact h0.elim
    | .failedBetween l r => exact h0.elim
    | .running y => exact mul_le_mul_of_nonneg_left (t2 y).1 (le_of_lt hn)
    | .failedBy y => exact mul_le_mul_of_nonneg_left (t1 y).1 (le_of_lt hn)
  · have h0 := hs row hr
    have hn := (h row hr).1
    obtain ⟨known, n⟩ := row
    match known with
    | .failedAt y => exact h0.elim
    | .failedBetween l r => exact h0.elim
    | .running y =>
      exact mul_lt_mul_of_pos_left ((t2 y).2 fun e => hne (by rw [e]; exact self_mem_Ici)) hn
    | .failedBy y =>
      exact mul_lt_mul_of_pos_left ((t1 y).2 fun e => hne (by rw [e]; exact self_mem_Iic)) hn

/-- ... which members come as near to as one likes, with an ever larger spread (whatever the means are). -/
theorem families_near_level (hc : LogConcaveLaws M) (hM : Laws M) (hne : M.Nonempty) {rows : List Row}
    (hs : OneSided rows) (hA : 0 < foundFailed rows) (hB : 0 < stillRunning rows) {e : ℝ} (he : 0 < e) :
    ∃ g ∈ M, level rows - e < logLik rows g := by
  obtain ⟨g, hg⟩ := hne
  obtain ⟨ψ, law, -⟩ := hc g hg
  set F := fun y => ∫ z in Iic y, g z with hF
  set A := foundFailed rows
  set B := stillRunning rows
  set p := A / (A + B) with hp
  have hp0 : 0 < p := by positivity
  have hp1 : p < 1 := (div_lt_one (by positivity)).2 (by linarith)
  have hcont : Continuous F := continuous_iff_continuousAt.2 fun z => (law.density z).continuousAt
  obtain ⟨u, hu⟩ := (law.low.eventually_lt_const hp0).exists
  obtain ⟨v, hv⟩ := (law.high.eventually_const_lt hp1).exists
  obtain ⟨z0, hz0⟩ := mem_range_of_exists_le_of_exists_ge hcont ⟨u, hu.le⟩ ⟨v, hv.le⟩
  have lim : ∀ l : List Row, Tendsto (fun r => fromChance l fun y => F (r * y - -z0)) (𝓝 0)
      (𝓝 (foundFailed l * log p + stillRunning l * log (1 - p))) := by
    have one : ∀ y, Tendsto (fun r => F (r * y - -z0)) (𝓝 0) (𝓝 p) := by
      intro y
      have h : Tendsto (fun r : ℝ => r * y - -z0) (𝓝 0) (𝓝 (0 * y - -z0)) :=
        Continuous.tendsto (by fun_prop) 0
      have h2 := (hcont.tendsto _).comp h
      rw [zero_mul, zero_sub, neg_neg, hz0] at h2
      exact h2
    intro l
    induction l with
    | nil => simp [fromChance, foundFailed, stillRunning]
    | cons row l ih =>
      simp only [fromChance, foundFailed, stillRunning, List.map_cons, List.sum_cons] at ih ⊢
      obtain ⟨known, n⟩ := row
      match known with
      | .failedAt y => simpa using ih
      | .failedBetween l r => simpa using ih
      | .running y =>
        have h1 : Tendsto (fun r => n * log (1 - F (r * y - -z0))) (𝓝 0) (𝓝 (n * log (1 - p))) :=
          (((one y).const_sub 1).log (by linarith)).const_mul n
        refine (h1.add ih).congr' ?_ |>.trans (le_of_eq (by congr 1; ring))
        exact .of_forall fun r => rfl
      | .failedBy y =>
        have h1 : Tendsto (fun r => n * log (F (r * y - -z0))) (𝓝 0) (𝓝 (n * log p)) :=
          ((one y).log hp0.ne').const_mul n
        refine (h1.add ih).congr' ?_ |>.trans (le_of_eq (by congr 1; ring))
        exact .of_forall fun r => rfl
  have hlim := (lim rows).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  have hlev : foundFailed rows * log p + stillRunning rows * log (1 - p) = level rows := rfl
  rw [hlev] at hlim
  obtain ⟨r, hr1, hr2⟩ := ((hlim.eventually_const_lt (show level rows - e < level rows by linarith)).and
    self_mem_nhdsWithin).exists
  have hr : 0 < r := hr2
  have hm := hM.placed g hg r (-z0) hr
  refine ⟨_, hm, ?_⟩
  rw [logLik_oneSided (hM.integrable _ hm) (hM.one _ hm) hs]
  simp only [upto_placed g hr]
  exact hr1

/-- **Theorem 3** of larger_families.rst, first half. Every row is a unit found failed or one still running, and no age explains them all.
If the mean age of those found failed (by weight) is not above that of those running, there is no best answer. -/
theorem families_no_best_one_sided (hc : LogConcaveLaws M) (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    (hmean : sumFailed rows / foundFailed rows ≤ sumRunning rows / stillRunning rows) (g : ℝ → ℝ) : ¬IsBest M rows g := by
  rintro ⟨hg, hb⟩
  obtain ⟨hA, hB⟩ := both_kinds h hs hno
  have hlt := families_below_level hc hM h hs hno hmean hg
  obtain ⟨f, hf, hf2⟩ := families_near_level hc hM ⟨g, hg⟩ hs hA hB (e := level rows - logLik rows g) (by linarith)
  exact absurd (hb f hf) (by linarith)

end Surpyval.LargerFamiliesOneSided

#print axioms Surpyval.LargerFamiliesOneSided.gg_logConcave
#print axioms Surpyval.LargerFamiliesOneSided.ew_logConcave
#print axioms Surpyval.LargerFamiliesOneSided.families_below_level
#print axioms Surpyval.LargerFamiliesOneSided.families_near_level
#print axioms Surpyval.LargerFamiliesOneSided.families_no_best_one_sided
