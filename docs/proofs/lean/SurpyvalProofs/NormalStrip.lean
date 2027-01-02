import SurpyvalProofs.StripCeiling
import SurpyvalProofs.NormalRegression

/-!
# A ceiling for a normal law over a strip of spreads

Theorem 13 of `docs/proofs/counting_peaks.rst` for one mean, for rows of every kind in every window (`LineRow.logLik`, SurPyval's likelihood). With `k = 1 / sigma ^ 2` and `eta = mu / sigma ^ 2` a row adds the log of
`∫ exp (eta y - k y ^ 2 / 2)` over its range less that over its window. A known age is the law that is all at one point.

* `normal_ceiling_over_strip`: at every spread with `1 / sigma ^ 2` in the strip and at every mean the log-likelihood is at most the number that SurPyval works out from integrals at the middle of the strip.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-- The numbers between two ends. -/
noncomputable def stretch (a b : EReal) : Measure ℝ := volume.restrict {y : ℝ | a < y ∧ (y : EReal) < b}

/-- The exponent of a normal law with `k = 1 / sigma ^ 2` and `eta = mu / sigma ^ 2`. -/
noncomputable def expo (k eta y : ℝ) : ℝ := eta * y - k * y ^ 2 / 2

/-- Its integral over a stretch. -/
noncomputable def whole (ν : Measure ℝ) (k eta : ℝ) : ℝ := ∫ y, exp (expo k eta y) ∂ν

/-- The normal law cut to a stretch. -/
noncomputable def cut (ν : Measure ℝ) (k eta : ℝ) : Measure ℝ := ν.tilted (expo k eta)

/-- What is known of a row: a range, or a point. -/
noncomputable def LineRow.range (row : LineRow) : Measure ℝ :=
  match row.seen with
  | .at y => Measure.dirac y
  | .within a b => stretch a b

/-- Its window. -/
noncomputable def LineRow.view (row : LineRow) : Measure ℝ := stretch row.l row.r

/-- A stretch or a point. -/
def IsStretch (ν : Measure ℝ) : Prop := (∃ a b : EReal, a < b ∧ ν = stretch a b) ∨ ∃ y, ν = Measure.dirac y

/-! ## The integrals are there -/

lemma meas_stretch (a b : EReal) : MeasurableSet {y : ℝ | a < y ∧ (y : EReal) < b} :=
  (measurableSet_lt measurable_const measurable_coe_real_ereal).inter (measurableSet_lt measurable_coe_real_ereal measurable_const)

lemma measurable_expo (k eta : ℝ) : Measurable (expo k eta) := by unfold expo; fun_prop

lemma pow8_le {t c : ℝ} (hc : 0 < c) : 1 + t ^ 8 ≤ (1 + 40320 / c ^ 8) * exp (c * |t|) := by
  have h := pow_div_factorial_le_exp (c * |t|) (by positivity) 8
  have e : (c * |t|) ^ 8 = c ^ 8 * t ^ 8 := by rw [mul_pow, show |t| ^ 8 = t ^ 8 from Even.pow_abs (by decide) t]
  rw [e, show ((Nat.factorial 8 : ℕ) : ℝ) = 40320 by norm_num [Nat.factorial], div_le_iff₀ (by norm_num)] at h
  have h1 : (1:ℝ) ≤ exp (c * |t|) := one_le_exp (by positivity)
  have h2 : t ^ 8 ≤ 40320 / c ^ 8 * exp (c * |t|) := by
    rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; linarith
  linarith

lemma there_curved {k : ℝ} (hk : 0 < k) (eta : ℝ) : Integrable fun y : ℝ => exp (expo k eta y) * (1 + y ^ 8) := by
  have hb := (integrable_exp_neg_mul_sq (show 0 < k / 4 by positivity)).const_mul ((1 + 40320 / (1:ℝ) ^ 8) * exp ((|eta| + 1) ^ 2 / k))
  refine hb.mono' (by unfold expo; fun_prop) (Eventually.of_forall fun y => ?_)
  rw [norm_eq_abs, abs_of_nonneg (by positivity)]
  have h := pow8_le (t := y) one_pos
  have q : expo k eta y + 1 * |y| ≤ (|eta| + 1) ^ 2 / k + -(k / 4) * y ^ 2 := by
    have h1 : eta * y ≤ |eta| * |y| := (le_abs_self _).trans (by rw [abs_mul])
    have h2 : 0 ≤ (k * |y| / 2 - (|eta| + 1)) ^ 2 / k := by positivity
    have h3 : (k * |y| / 2 - (|eta| + 1)) ^ 2 / k = k / 4 * y ^ 2 - (|eta| + 1) * |y| + (|eta| + 1) ^ 2 / k := by rw [← sq_abs y]; field_simp; ring
    unfold expo; linarith
  calc exp (expo k eta y) * (1 + y ^ 8) ≤ exp (expo k eta y) * ((1 + 40320 / 1 ^ 8) * exp (1 * |y|)) := mul_le_mul_of_nonneg_left h (exp_pos _).le
    _ = (1 + 40320 / 1 ^ 8) * exp (expo k eta y + 1 * |y|) := by rw [exp_add]; ring
    _ ≤ (1 + 40320 / 1 ^ 8) * exp ((|eta| + 1) ^ 2 / k + -(k / 4) * y ^ 2) := by gcongr
    _ = _ := by rw [exp_add]; ring

lemma there_falling {s : ℝ} (hs : s < 0) (a : ℝ) : IntegrableOn (fun y : ℝ => exp (s * y) * (1 + y ^ 8)) (Ioi a) := by
  have hb := (integrableOn_exp_mul_Ioi (show s / 2 < 0 by linarith) a).const_mul ((1 + 40320 / (-s / 2) ^ 8) * exp (-s * |a|))
  refine hb.mono' (by fun_prop) ((ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall fun y hy => ?_))
  rw [norm_eq_abs, abs_of_nonneg (by positivity)]
  have h := pow8_le (t := y) (show 0 < -s / 2 by linarith)
  have q : s * y + -s / 2 * |y| ≤ -s * |a| + s / 2 * y := by
    have : |y| ≤ y + 2 * |a| := by
      have hy' : a < y := hy
      rcases abs_cases y with ⟨e, _⟩ | ⟨e, _⟩ <;> rcases abs_cases a with ⟨e', _⟩ | ⟨e', _⟩ <;> linarith
    nlinarith
  calc exp (s * y) * (1 + y ^ 8) ≤ exp (s * y) * ((1 + 40320 / (-s / 2) ^ 8) * exp (-s / 2 * |y|)) := mul_le_mul_of_nonneg_left h (exp_pos _).le
    _ = (1 + 40320 / (-s / 2) ^ 8) * exp (s * y + -s / 2 * |y|) := by rw [exp_add]; ring
    _ ≤ (1 + 40320 / (-s / 2) ^ 8) * exp (-s * |a| + s / 2 * y) := by
      have : 0 < -s / 2 := by linarith
      gcongr
    _ = _ := by rw [exp_add]; ring

lemma there_rising {s : ℝ} (hs : 0 < s) (b : ℝ) : IntegrableOn (fun y : ℝ => exp (s * y) * (1 + y ^ 8)) (Iio b) := by
  have h := there_falling (show -s < 0 by linarith) (-b)
  have h2 := h.comp_neg
  simp only [neg_mul_neg, Set.neg_Ioi, neg_neg, Even.neg_pow (show Even 8 by decide)] at h2
  exact h2

/-- At a spread that is there, or with the law cut on the side where it does not fall, the integrals are there. -/
lemma there_stretch {k eta : ℝ} {a b : EReal} (h : 0 < k ∨ k = 0 ∧ (a ≠ ⊥ ∨ 0 < eta) ∧ (b ≠ ⊤ ∨ eta < 0)) :
    Integrable (fun y : ℝ => exp (expo k eta y) * (1 + y ^ 8)) (stretch a b) := by
  rcases h with h | ⟨rfl, ha, hb⟩
  · exact (there_curved h eta).restrict
  · have e : (fun y : ℝ => exp (expo 0 eta y) * (1 + y ^ 8)) = fun y => exp (eta * y) * (1 + y ^ 8) := funext fun y => by unfold expo; simp
    rw [e]
    have sub1 : ∀ x : ℝ, (x : EReal) = a → {y : ℝ | a < y ∧ (y : EReal) < b} ⊆ Ioi x := fun x hx y hy => by
      have := hy.1; rw [← hx] at this; exact EReal.coe_lt_coe_iff.mp this
    have sub2 : ∀ x : ℝ, (x : EReal) = b → {y : ℝ | a < y ∧ (y : EReal) < b} ⊆ Iio x := fun x hx y hy => by
      have := hy.2; rw [← hx] at this; exact EReal.coe_lt_coe_iff.mp this
    have fromTop : a = ⊤ → Integrable (fun y : ℝ => exp (eta * y) * (1 + y ^ 8)) (stretch a b) := fun h => by
      have : {y : ℝ | a < y ∧ (y : EReal) < b} = ∅ := by
        refine eq_empty_of_forall_notMem fun y hy => ?_
        have := hy.1; rw [h] at this; exact not_top_lt this
      unfold stretch; rw [this]; simp
    have fromBot : b = ⊥ → Integrable (fun y : ℝ => exp (eta * y) * (1 + y ^ 8)) (stretch a b) := fun h => by
      have : {y : ℝ | a < y ∧ (y : EReal) < b} = ∅ := by
        refine eq_empty_of_forall_notMem fun y hy => ?_
        have := hy.2; rw [h] at this; exact not_lt_bot this
      unfold stretch; rw [this]; simp
    have both : ∀ x z : ℝ, (x : EReal) = a → (z : EReal) = b → Integrable (fun y : ℝ => exp (eta * y) * (1 + y ^ 8)) (stretch a b) := fun x z hx hz => by
      have c : IntegrableOn (fun y : ℝ => exp (eta * y) * (1 + y ^ 8)) (Icc x z) := (by fun_prop : Continuous _).continuousOn.integrableOn_Icc
      exact c.mono_set fun y hy => ⟨(sub1 x hx hy).le, (sub2 z hz hy).le⟩
    induction a with
    | top => exact fromTop rfl
    | bot =>
      have he := ha.resolve_left (by simp)
      induction b with
      | bot => exact fromBot rfl
      | top => exact absurd (hb.resolve_left (by simp)) (by linarith)
      | coe z => exact (there_rising he z).mono_set (sub2 z rfl)
    | coe x =>
      induction b with
      | bot => exact fromBot rfl
      | top => exact (there_falling (hb.resolve_left (by simp)) x).mono_set (sub1 x rfl)
      | coe z => exact both x z rfl rfl

lemma stretch_ne_zero {a b : EReal} (h : a < b) : stretch a b ≠ 0 := by
  unfold stretch
  rw [Ne, Measure.restrict_eq_zero]
  obtain ⟨x, hx1, hx2⟩ := EReal.lt_iff_exists_real_btwn.mp h
  have o : IsOpen {y : ℝ | a < y ∧ (y : EReal) < b} :=
    (isOpen_lt continuous_const continuous_coe_real_ereal).inter (isOpen_lt continuous_coe_real_ereal continuous_const)
  exact (o.measure_pos volume ⟨x, hx1, hx2⟩).ne'

/-! ## Chances and integrals -/

lemma chance_eq_integral {mu sigma : ℝ} (hs : 0 < sigma) {a b : EReal} (hab : a < b) :
    normalChance mu sigma a b = ∫ y, normalDens mu sigma y ∂stretch a b := by
  have dens : Integrable (normalDens mu sigma) := by
    rw [show normalDens mu sigma = _ from funext fun y => normalDens_eq hs y]; exact ProbabilityTheory.integrable_gaussianPDFReal _ _
  have upto : ∀ x : ℝ, ∫ y in Iic x, normalDens mu sigma y = areaE (std mu sigma x) / allArea := fun x => by
    have h := integral_Iic_of_hasDerivAt_of_tendsto (a := x) (f := fun x : ℝ => normalChance mu sigma ⊥ x) (m := 0)
      (hasDeriv_normalChance hs x).continuousAt.continuousWithinAt (fun y _ => hasDeriv_normalChance hs y) dens.integrableOn ?_
    · rw [h]; simp [normalChance]
    · have t : Tendsto (fun x : ℝ => (x - mu) / sigma) atBot atBot := (tendsto_atBot_add_const_right _ (-mu) tendsto_id).atBot_div_const hs
      have := (area_atBot.comp t).div_const allArea
      simpa [normalChance, Function.comp_def] using this
  have all : ∫ y, normalDens mu sigma y = 1 := by
    rw [show normalDens mu sigma = _ from funext fun y => normalDens_eq hs y]
    exact ProbabilityTheory.integral_gaussianPDFReal_eq_one _ (by simpa using by positivity)
  unfold stretch normalChance
  have hA := allArea_pos.ne'
  induction a with
  | top => exact absurd hab not_top_lt
  | bot =>
    induction b with
    | bot => exact absurd hab (lt_irrefl _)
    | top => simp [all, hA]
    | coe b =>
      rw [show {y : ℝ | (⊥ : EReal) < y ∧ (y : EReal) < b} = Iio b from ext fun y => by simp [EReal.bot_lt_coe], ← integral_Iic_eq_integral_Iio, upto b]
      simp
  | coe a =>
    have above : ∫ y in Ioi a, normalDens mu sigma y = 1 - areaE (std mu sigma a) / allArea := by
      have := integral_add_compl (measurableSet_Iic (a := a)) dens
      rw [compl_Iic, upto a, all] at this; linarith
    induction b with
    | bot => exact absurd hab not_lt_bot
    | top =>
      rw [show {y : ℝ | (a : EReal) < y ∧ (y : EReal) < ⊤} = Ioi a from ext fun y => by simp [EReal.coe_lt_top], above]
      simp only [std_top, areaE_top]; field_simp
    | coe b =>
      have hab' : a < b := EReal.coe_lt_coe_iff.mp hab
      rw [show {y : ℝ | (a : EReal) < y ∧ (y : EReal) < b} = Ioo a b from ext fun y => by simp, ← integral_Ioc_eq_integral_Ioo,
        ← intervalIntegral.integral_of_le hab'.le, ← intervalIntegral.integral_Iic_sub_Iic dens.integrableOn dens.integrableOn, upto, upto]
      ring

/-- The part of the density that no `y` is in. -/
noncomputable def front (k eta : ℝ) : ℝ := exp (-(eta ^ 2 / k) / 2) / (1 / √k * allArea)

lemma front_pos {k : ℝ} (hk : 0 < k) (eta : ℝ) : 0 < front k eta := div_pos (exp_pos _) (mul_pos (by positivity) allArea_pos)

lemma dens_eq {k : ℝ} (hk : 0 < k) (eta y : ℝ) : normalDens (eta / k) (1 / √k) y = front k eta * exp (expo k eta y) := by
  unfold normalDens bell front expo
  rw [div_mul_eq_mul_div (exp _), ← exp_add]
  congr 2
  have h : √k ^ 2 = k := sq_sqrt hk.le
  rw [div_pow, div_pow, h]; field_simp; ring

lemma whole_pos {ν : Measure ℝ} (h : IsStretch ν) {k : ℝ} (hk : 0 < k) (eta : ℝ) : 0 < whole ν k eta := by
  rcases h with ⟨a, b, hab, rfl⟩ | ⟨y, rfl⟩
  · have : NeZero (stretch a b) := ⟨stretch_ne_zero hab⟩
    refine integral_exp_pos ?_
    refine (there_stretch (eta := eta) (Or.inl hk)).mono' (measurable_expo k eta).exp.aestronglyMeasurable (Eventually.of_forall fun y => ?_)
    rw [norm_eq_abs, abs_of_pos (exp_pos _)]
    exact le_mul_of_one_le_right (exp_pos _).le (by linarith [show 0 ≤ y ^ 8 by positivity])
  · simp only [whole, integral_dirac]; exact exp_pos _

lemma log_row {row : LineRow} (h : row.Legal) {k : ℝ} (hk : 0 < k) (eta : ℝ) :
    row.logLik (eta / k) (1 / √k) = row.n * (log (whole row.range k eta) - log (whole row.view k eta)) := by
  have hs : 0 < 1 / √k := by positivity
  have c : ∀ {a b : EReal}, a < b → log (normalChance (eta / k) (1 / √k) a b) = log (front k eta) + log (whole (stretch a b) k eta) := fun {a b} hab => by
    rw [chance_eq_integral hs hab, show normalDens (eta / k) (1 / √k) = _ from funext fun y => dens_eq hk eta y, integral_const_mul,
      show ∫ y, exp (expo k eta y) ∂stretch a b = whole (stretch a b) k eta from rfl, log_mul (front_pos hk eta).ne' (whole_pos (Or.inl ⟨a, b, hab, rfl⟩) hk eta).ne']
  have w := LineRow.window h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y =>
    simp only [LineRow.logLik, LineRow.range, LineRow.view, whole, integral_dirac]
    rw [c w, dens_eq hk, log_mul (front_pos hk eta).ne' (exp_pos _).ne']; unfold whole; ring
  | within a b =>
    simp only [LineRow.logLik, LineRow.range, LineRow.view]
    rw [c w, c h.2.1]; ring

/-! ## The ceiling -/

/-- What the row adds, as a sum over its range and its window. The range (`ν`, weight `n`) and the window (weight `-n`) of all the rows may be put together where they are the same: what `SurPyval` does. -/
def Merged {ι : Type*} [Fintype ι] (rows : List LineRow) (ν : ι → Measure ℝ) (n : ι → ℝ) : Prop :=
  ∀ g : Measure ℝ → ℝ, (rows.map fun row => row.n * (g row.range - g row.view)).sum = ∑ i, n i * g (ν i)

/-- The mean of `g` under the normal law cut to `ν`. -/
noncomputable def cutAvg (ν : Measure ℝ) (k eta : ℝ) (g : ℝ → ℝ) : ℝ := ∫ y, g y ∂cut ν k eta

/-- The slope of the exponent in `k` along a line on which `eta` has the slope `turn`. -/
noncomputable def lean (turn y : ℝ) : ℝ := turn * y - y ^ 2 / 2

/-- That, less its mean. -/
noncomputable def leanAt (ν : Measure ℝ) (m eta turn : ℝ) (y : ℝ) : ℝ := lean turn y - cutAvg ν m eta (lean turn)
/-- The age less its mean. -/
noncomputable def ageAt (ν : Measure ℝ) (m eta : ℝ) (y : ℝ) : ℝ := y - cutAvg ν m eta id

/-- The integrals are there at the spreads of a strip: it does not reach down to `k = 0`, or at `k = 0` no stretch without an end has an exponent that rises that way, with `far` to spare. -/
def Tails (ν : Measure ℝ) (low eta far : ℝ) : Prop :=
  0 < low ∨ low = 0 ∧ ∀ a b, ν = stretch a b → (a ≠ ⊥ ∨ 0 < eta - far) ∧ (b ≠ ⊤ ∨ eta + far < 0)

lemma there_tails {ν : Measure ℝ} (hν : IsStretch ν) {low eta far k e : ℝ} (h : Tails ν low eta far) (hk : low ≤ k) (he : 0 < k ∨ |e| ≤ far) :
    Integrable (fun y : ℝ => exp (expo k (eta + e) y) * (1 + y ^ 8)) ν := by
  rcases hν with ⟨a, b, -, rfl⟩ | ⟨y, rfl⟩
  · refine there_stretch ?_
    rcases hk.lt_or_eq with h1 | h1
    · refine Or.inl ?_
      rcases h with h | h
      · linarith
      · linarith [h.1]
    · subst h1
      rcases h with h | ⟨h, t⟩
      · exact Or.inl h
      · refine Or.inr ⟨h, ?_⟩
        have he := abs_le.mp (he.resolve_left (by linarith))
        exact (t a b rfl).imp (Or.imp_right fun q => by linarith) (Or.imp_right fun q => by linarith)
  · exact integrable_dirac eNorm_lt_top

lemma quart (u v w : ℝ) : (u + v + w) ^ 4 ≤ 27 * (u ^ 4 + v ^ 4 + w ^ 4) := by
  have h1 : (u + v + w) ^ 2 ≤ 3 * (u ^ 2 + v ^ 2 + w ^ 2) := by nlinarith [sq_nonneg (u - v), sq_nonneg (v - w), sq_nonneg (u - w)]
  have h2 : (u ^ 2 + v ^ 2 + w ^ 2) ^ 2 ≤ 3 * (u ^ 4 + v ^ 4 + w ^ 4) := by nlinarith [sq_nonneg (u ^ 2 - v ^ 2), sq_nonneg (v ^ 2 - w ^ 2), sq_nonneg (u ^ 2 - w ^ 2)]
  have h3 := pow_le_pow_left₀ (sq_nonneg (u + v + w)) h1 2
  nlinarith

lemma wide_le (turn c1 c2 : ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ y : ℝ, 1 + (lean turn y - c1) ^ 4 + (y - c2) ^ 4 ≤ C * (1 + y ^ 8) := by
  refine ⟨1 + 27 * (turn ^ 4 + 1 / 16 + c1 ^ 4) + 27 * (1 + c2 ^ 4), by positivity, fun y => ?_⟩
  have h1 := quart (turn * y) (-(y ^ 2 / 2)) (-c1)
  have h2 := quart y (-c2) 0
  have h4 : y ^ 4 ≤ 1 + y ^ 8 := by nlinarith [sq_nonneg (y ^ 4 - 1 / 2)]
  have h8 : 0 ≤ y ^ 8 := by positivity
  have e1 : (turn * y + -(y ^ 2 / 2) + -c1) ^ 4 = (lean turn y - c1) ^ 4 := by unfold lean; ring
  have e2 : (y + -c2 + 0) ^ 4 = (y - c2) ^ 4 := by ring
  rw [e1] at h1
  rw [e2] at h2
  have q1 := mul_le_mul_of_nonneg_left h4 (show 0 ≤ turn ^ 4 by positivity)
  have q2 : 0 ≤ c1 ^ 4 * y ^ 8 := by positivity
  have q3 : 0 ≤ c2 ^ 4 * y ^ 8 := by positivity
  have e3 : 27 * ((turn * y) ^ 4 + (-(y ^ 2 / 2)) ^ 4 + (-c1) ^ 4) = 27 * (turn ^ 4 * y ^ 4 + 1 / 16 * y ^ 8 + c1 ^ 4) := by ring
  have e4 : 27 * (y ^ 4 + (-c2) ^ 4 + 0 ^ 4) = 27 * (y ^ 4 + c2 ^ 4) := by ring
  rw [e3] at h1
  rw [e4] at h2
  nlinarith

lemma measurable_lean (turn : ℝ) : Measurable (lean turn) := by unfold lean; fun_prop

section OneStretch

variable {ν : Measure ℝ} {m eta turn : ℝ}

/-- The moved law of `MovedLaw.lean` is the normal law cut to the same stretch at other parameters. -/
lemma whole_moved (h0 : 0 < whole ν m eta) (d e : ℝ) : whole ν (m + d) (eta + turn * d + e) =
    whole ν m eta * exp (d * cutAvg ν m eta (lean turn) + e * cutAvg ν m eta id) * mo (cut ν m eta) (leanAt ν m eta turn) (ageAt ν m eta) 0 0 d e := by
  unfold mo cut
  rw [integral_tilted, ← integral_const_mul]
  unfold whole
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  have h1 : (∫ y, exp (expo m eta y) ∂ν) ≠ 0 := h0.ne'
  simp only [pow_zero, mul_one, smul_eq_mul, leanAt, ageAt]
  have e1 : exp (expo (m + d) (eta + turn * d + e) y) = exp (d * cutAvg ν m eta (lean turn) + e * cutAvg ν m eta fun y => y) * (exp (expo m eta y) *
      exp (d * (lean turn y - cutAvg ν m eta (lean turn)) + e * (y - cutAvg ν m eta fun y => y))) := by
    rw [← exp_add, ← exp_add]; congr 1; unfold expo lean; ring
  have e2 : cutAvg ν m eta id = cutAvg ν m eta fun y => y := rfl
  rw [e2, e1]; field_simp

/-- A stretch and its box, from what is asked for at the four corners. -/
lemma box_stretch (hν : IsStretch ν) {back on far a2 a4 b2 b4 : ℝ} (hback : back ≤ 0) (hon : 0 ≤ on) (hfar : 0 < far)
    (t : Tails ν (m + back) (eta + turn * back) far)
    (h2 : ∀ d ∈ ({back, on} : Set ℝ), ∀ e ∈ ({-far, far} : Set ℝ), mo (cut ν m eta) (leanAt ν m eta turn) (ageAt ν m eta) 2 0 d e ≤ a2)
    (h4 : ∀ d ∈ ({back, on} : Set ℝ), ∀ e ∈ ({-far, far} : Set ℝ), mo (cut ν m eta) (leanAt ν m eta turn) (ageAt ν m eta) 4 0 d e ≤ a4)
    (k2 : ∀ d ∈ ({back, on} : Set ℝ), ∀ e ∈ ({-far, far} : Set ℝ), mo (cut ν m eta) (leanAt ν m eta turn) (ageAt ν m eta) 0 2 d e ≤ b2)
    (k4 : ∀ d ∈ ({back, on} : Set ℝ), ∀ e ∈ ({-far, far} : Set ℝ), mo (cut ν m eta) (leanAt ν m eta turn) (ageAt ν m eta) 0 4 d e ≤ b4) :
    Integrable (fun y : ℝ => exp (expo m eta y) * (1 + y ^ 8)) ν ∧ 0 < whole ν m eta ∧
    Box (cut ν m eta) (leanAt ν m eta turn) (ageAt ν m eta) back on far a2 a4 b2 b4 := by
  have mf : Measurable (leanAt ν m eta turn) := (measurable_lean turn).sub_const _
  have my : Measurable (ageAt ν m eta) := measurable_id.sub_const _
  have low0 : 0 ≤ m + back := by rcases t with t | t; exacts [t.le, t.1.ge]
  -- at the corners
  have corner : ∀ d ∈ ({back, on} : Set ℝ), ∀ e ∈ ({-far, far} : Set ℝ), Integrable (fun y : ℝ => exp (expo (m + d) (eta + turn * d + e) y) * (1 + y ^ 8)) ν := by
    intro d hd e he
    have ae : |e| ≤ far := by rcases he with rfl | he; exacts [by rw [abs_neg, abs_of_pos hfar], by rw [mem_singleton_iff.mp he, abs_of_pos hfar]]
    have hd' : back ≤ d := by rcases hd with rfl | hd; exacts [le_rfl, by rw [mem_singleton_iff.mp hd]; linarith]
    rcases hd'.lt_or_eq with q | q
    · have q' : 0 < m + d := by linarith
      have := there_tails hν (low := m + d) (eta := eta + turn * d) (far := far) (e := e) (Or.inl q') le_rfl (Or.inl q')
      exact this
    · rw [← q]; exact there_tails hν t le_rfl (Or.inr ae)
  -- in the middle
  have mid : Integrable (fun y : ℝ => exp (expo m eta y) * (1 + y ^ 8)) ν := by
    obtain ⟨s, r, s0, s1, r0, r1, hc⟩ := corner_mix (lo := back) (hi := on) (p := far) (d := 0) (e := 0) ⟨hback, hon⟩ ⟨by linarith, hfar.le⟩
    have c1 := (corner back (by simp) (-far) (by simp)).const_mul ((1 - s) * (1 - r))
    have c2 := (corner back (by simp) far (by simp)).const_mul ((1 - s) * r)
    have c3 := (corner on (by simp) (-far) (by simp)).const_mul (s * (1 - r))
    have c4 := (corner on (by simp) far (by simp)).const_mul (s * r)
    refine ((c1.add c2).add (c3.add c4)).mono' ((measurable_expo m eta).exp.mul (by fun_prop)).aestronglyMeasurable (Eventually.of_forall fun y => ?_)
    rw [norm_eq_abs, abs_of_nonneg (mul_nonneg (exp_pos _).le (by positivity))]
    have hy := mul_le_mul_of_nonneg_left (hc (lean turn y) y) (mul_nonneg (exp_pos (expo m eta y)).le (show 0 ≤ 1 + y ^ 8 by positivity))
    have ex : ∀ d e, exp (expo (m + d) (eta + turn * d + e) y) = exp (expo m eta y) * exp (d * lean turn y + e * y) := fun d e => by
      rw [← exp_add]; congr 1; unfold expo lean; ring
    simp only [Pi.add_apply, ex]
    rw [zero_mul, zero_mul, add_zero, exp_zero, mul_one] at hy
    exact hy.trans (le_of_eq (by ring))
  have i0 : Integrable (fun y : ℝ => exp (expo m eta y)) ν := by
    refine mid.mono' (measurable_expo m eta).exp.aestronglyMeasurable (Eventually.of_forall fun y => ?_)
    rw [norm_eq_abs, abs_of_pos (exp_pos _)]
    exact le_mul_of_one_le_right (exp_pos _).le (by linarith [show 0 ≤ y ^ 8 by positivity])
  have nz : NeZero ν := ⟨by
    rcases hν with ⟨a, b, hab, rfl⟩ | ⟨y, rfl⟩
    exacts [stretch_ne_zero hab, (inferInstance : NeZero (Measure.dirac y)).ne]⟩
  have w0 : 0 < whole ν m eta := integral_exp_pos i0
  have pr : IsProbabilityMeasure (cut ν m eta) := isProbabilityMeasure_tilted i0
  -- what has at most four powers of `lean` and `y` has a mean
  obtain ⟨C, C0, hC⟩ := wide_le turn (cutAvg ν m eta (lean turn)) (cutAvg ν m eta id)
  have there : ∀ d e, Integrable (fun y : ℝ => exp (expo (m + d) (eta + turn * d + e) y) * (1 + y ^ 8)) ν →
      Integrable (fun y => exp (d * leanAt ν m eta turn y + e * ageAt ν m eta y) * wide (leanAt ν m eta turn) (ageAt ν m eta) y) (cut ν m eta) := fun d e hi => by
    unfold cut
    rw [integrable_tilted_iff i0]
    refine (hi.const_mul (C * exp (-(d * cutAvg ν m eta (lean turn) + e * cutAvg ν m eta id)))).mono' ?_ (Eventually.of_forall fun y => ?_)
    · refine ((measurable_expo m eta).exp.smul ((((mf.const_mul d).add (my.const_mul e)).exp).mul ?_)).aestronglyMeasurable
      exact ((measurable_const.add (mf.pow_const 4)).add (my.pow_const 4))
    · have w : 0 ≤ wide (leanAt ν m eta turn) (ageAt ν m eta) y := by unfold wide; positivity
      rw [norm_eq_abs, smul_eq_mul, abs_of_nonneg (by positivity)]
      have ex : exp (expo m eta y) * exp (d * leanAt ν m eta turn y + e * ageAt ν m eta y) = exp (-(d * cutAvg ν m eta (lean turn) + e * cutAvg ν m eta id)) *
          exp (expo (m + d) (eta + turn * d + e) y) := by
        rw [← exp_add, ← exp_add]; congr 1; unfold expo leanAt ageAt lean; ring
      rw [← mul_assoc, ex]
      refine (mul_le_mul_of_nonneg_left (hC y) (by positivity)).trans (le_of_eq (by ring))
  have first := there 0 0 (by simpa using mid)
  simp only [zero_mul, add_zero, exp_zero, one_mul] at first
  have small : ∀ {g : ℝ → ℝ}, Measurable g → (∀ y, |g y| ≤ wide (leanAt ν m eta turn) (ageAt ν m eta) y) → Integrable g (cut ν m eta) := fun hg hw =>
    first.mono' hg.aestronglyMeasurable (Eventually.of_forall fun y => by rw [norm_eq_abs]; exact hw y)
  have if0 : Integrable (leanAt ν m eta turn) (cut ν m eta) := small mf fun y => by unfold wide; simpa using wide_bound (leanAt ν m eta turn y) (ageAt ν m eta y) (i := 1) (j := 0) (by norm_num)
  have iy0 : Integrable (ageAt ν m eta) (cut ν m eta) := small my fun y => by unfold wide; simpa using wide_bound (leanAt ν m eta turn y) (ageAt ν m eta y) (i := 0) (j := 1) (by norm_num)
  have il : Integrable (lean turn) (cut ν m eta) := by
    have := if0.add (integrable_const (cutAvg ν m eta (lean turn)))
    exact this.congr (Eventually.of_forall fun y => by simp [leanAt])
  have ii : Integrable (id : ℝ → ℝ) (cut ν m eta) := by
    have := iy0.add (integrable_const (cutAvg ν m eta id))
    exact this.congr (Eventually.of_forall fun y => by simp [ageAt])
  refine ⟨mid, w0, ⟨pr, mf, my, ?_, ?_, hback, hon, hfar, fun d hd e he => there d e (corner d hd e he), h2, h4, k2, k4⟩⟩
  · have := integral_sub il (integrable_const (cutAvg ν m eta (lean turn)))
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at this
    exact this.trans (sub_self _)
  · have := integral_sub ii (integrable_const (cutAvg ν m eta id))
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at this
    exact this.trans (sub_self _)

end OneStretch

/-- **Theorem 13 for a normal law, in the numbers that SurPyval works out.** `rows` are any rows in any windows, `ν` their ranges and windows put together with the weights `n` (above 0 for ranges and below 0 for windows). At the middle `m` of a strip of
`k = 1 / sigma ^ 2`, from `m + back` to `m + on`, and at a line `eta0 + turn (k - m)` for `eta = mu / sigma ^ 2`, let

* `value`, `along`, `across` be the log-likelihood there but for a number, and its slopes in `k` along the line and in `eta`;
* `bend`, `drift`, `-curved` its second derivatives (along, mixed, in `eta`);
* `a2`, `a4`, `b2`, `b4` at least the integrals of the squares and the fourth powers of the slope of the exponent and of the age, less their means, at the four corners `back`, `on`, `∓ far`;
* `f3` and `y3` from these as in the program: `A + (h a2 + far R)` and `C + (h R + far b2)`, `A ^ 6 ≥ a2 a4`, `C ^ 6 ≥ b2 b4`, `R ^ 2 ≥ a2 b2`;
* `least` the curvature in `eta` that is left all over the box, and `most` the most that the slope in `eta` is on the line, with `far * least ≥ 2 * most`.

Then no normal law with its `1 / sigma ^ 2` in the strip, whatever its mean, is above the last line. The strip may start at `k = 0`, if `Tails` holds there. -/
theorem normal_ceiling_over_strip {rows : List LineRow} (hr : ∀ r ∈ rows, r.Legal) {ι : Type*} [Fintype ι] {ν : ι → Measure ℝ} {n : ι → ℝ}
    (hν : ∀ i, IsStretch (ν i)) (hm : Merged rows ν n) {m eta0 turn back on far h : ℝ} {a2 a4 b2 b4 A C R f3 y3 : ι → ℝ} (hback : back ≤ 0) (hon : 0 ≤ on)
    (hfar : 0 < far) (hl : -back ≤ h) (hh : on ≤ h) (t : ∀ i, Tails (ν i) (m + back) (eta0 + turn * back) far)
    (corner : ∀ i, ∀ d ∈ ({back, on} : Set ℝ), ∀ e ∈ ({-far, far} : Set ℝ),
      mo (cut (ν i) m eta0) (leanAt (ν i) m eta0 turn) (ageAt (ν i) m eta0) 2 0 d e ≤ a2 i ∧ mo (cut (ν i) m eta0) (leanAt (ν i) m eta0 turn) (ageAt (ν i) m eta0) 4 0 d e ≤ a4 i ∧
      mo (cut (ν i) m eta0) (leanAt (ν i) m eta0 turn) (ageAt (ν i) m eta0) 0 2 d e ≤ b2 i ∧ mo (cut (ν i) m eta0) (leanAt (ν i) m eta0 turn) (ageAt (ν i) m eta0) 0 4 d e ≤ b4 i)
    (hA : ∀ i, 0 ≤ A i ∧ a2 i * a4 i ≤ A i ^ 6) (hC : ∀ i, 0 ≤ C i ∧ b2 i * b4 i ≤ C i ^ 6) (hR : ∀ i, 0 ≤ R i ∧ a2 i * b2 i ≤ R i ^ 2)
    (hf3 : ∀ i, f3 i = A i + (h * a2 i + far * R i)) (hy3 : ∀ i, y3 i = C i + (h * R i + far * b2 i))
    {value along across bend drift curved least most : ℝ}
    (e0 : value = ∑ i, n i * log (whole (ν i) m eta0)) (e1 : along = ∑ i, n i * cutAvg (ν i) m eta0 (lean turn)) (e2 : across = ∑ i, n i * cutAvg (ν i) m eta0 id)
    (e3 : bend = ∑ i, n i * cutAvg (ν i) m eta0 fun y => leanAt (ν i) m eta0 turn y ^ 2)
    (e4 : drift = ∑ i, n i * cutAvg (ν i) m eta0 fun y => leanAt (ν i) m eta0 turn y * ageAt (ν i) m eta0 y)
    (e5 : curved = -∑ i, n i * cutAvg (ν i) m eta0 fun y => ageAt (ν i) m eta0 y ^ 2)
    (h1 : least ≤ curved - h * ∑ i, |n i| * (y3 i ^ 2 * f3 i) - far * ∑ i, |n i| * y3 i ^ 3)
    (h2 : |across| + |drift| * h + (∑ i, |n i| * (f3 i ^ 2 * y3 i)) * h ^ 2 / 2 ≤ most) (h3 : 0 < least) (h4 : 2 * most ≤ far * least)
    {mu sigma : ℝ} (hs : 0 < sigma) (hk : 1 / sigma ^ 2 ∈ Icc (m + back) (m + on)) :
    (rows.map fun row => row.logLik mu sigma).sum ≤ value + ((1 / sigma ^ 2 - m) * along + bend * (1 / sigma ^ 2 - m) ^ 2 / 2) +
      (∑ i, |n i| * f3 i ^ 3) * h ^ 3 / 6 + most ^ 2 / (2 * least) ∧
    (1 / sigma ^ 2 - m) * along + bend * (1 / sigma ^ 2 - m) ^ 2 / 2 ≤ |along| * h + max bend 0 * h ^ 2 / 2 ∧
    (bend < 0 → (1 / sigma ^ 2 - m) * along + bend * (1 / sigma ^ 2 - m) ^ 2 / 2 ≤ along ^ 2 / (-2 * bend)) := by
  have k0 : 0 < 1 / sigma ^ 2 := by positivity
  set d := 1 / sigma ^ 2 - m with hd
  have dm : d ∈ Icc back on := ⟨by linarith [hk.1], by linarith [hk.2]⟩
  have md : m + d = 1 / sigma ^ 2 := by rw [hd]; ring
  have kd : 0 < m + d := md ▸ k0
  have boxes := fun i => box_stretch (hν i) hback hon hfar (t i) (fun d hd e he => (corner i d hd e he).1) (fun d hd e he => (corner i d hd e he).2.1)
    (fun d hd e he => (corner i d hd e he).2.2.1) (fun d hd e he => (corner i d hd e he).2.2.2)
  have B := fun i => (boxes i).2.2
  have a0 : ∀ i, 0 ≤ a2 i ∧ 0 ≤ b2 i := fun i => by
    have := (B i).cov_box (hR i).1 (hR i).2 (B i).mem0.1 (B i).mem0.2
    exact ⟨(abs_nonneg _).trans this.2.1, (abs_nonneg _).trans this.2.2⟩
  have h0 : 0 ≤ h := hon.trans hh
  have f0 : ∀ i, 0 ≤ f3 i := fun i => by
    rw [hf3]; exact add_nonneg (hA i).1 (add_nonneg (mul_nonneg h0 (a0 i).1) (mul_nonneg hfar.le (hR i).1))
  have y0 : ∀ i, 0 ≤ y3 i := fun i => by
    rw [hy3]; exact add_nonneg (hC i).1 (add_nonneg (mul_nonneg h0 (hR i).1) (mul_nonneg hfar.le (a0 i).2))
  -- the log-likelihood in the new coordinates
  set L : ℝ → ℝ := fun e => (rows.map fun row => row.logLik ((eta0 + turn * d + e) / (m + d)) (1 / √(m + d))).sum with hLdef
  have hL : ∀ e, L e = value + d * along + e * across + ∑ i, n i * log (mo (cut (ν i) m eta0) (leanAt (ν i) m eta0 turn) (ageAt (ν i) m eta0) 0 0 d e) := fun e => by
    have s1 : L e = ∑ i, n i * log (whole (ν i) (m + d) (eta0 + turn * d + e)) := by
      rw [hLdef, ← hm fun ν => log (whole ν (m + d) (eta0 + turn * d + e))]
      exact congrArg List.sum (List.map_congr_left fun row hrow => log_row (hr row hrow) kd _)
    rw [s1, e0, e1, e2, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have w0 := (boxes i).2.1
    have wd := whole_pos (hν i) kd (eta0 + turn * d + e)
    have e' := whole_moved (turn := turn) w0 d e
    have mp : 0 < mo (cut (ν i) m eta0) (leanAt (ν i) m eta0 turn) (ageAt (ν i) m eta0) 0 0 d e := by
      rw [e'] at wd; exact pos_of_mul_pos_right wd (mul_pos w0 (exp_pos _)).le
    rw [e', log_mul (mul_pos w0 (exp_pos _)).ne' mp.ne', log_mul w0.ne' (exp_pos _).ne', log_exp]; ring
  have hc : ConcaveOn ℝ univ L := by
    refine ⟨convex_univ, fun u _ v _ a b ha hb hab => ?_⟩
    rw [smul_eq_mul, smul_eq_mul, hLdef]
    simp only []
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
    refine List.sum_le_sum fun row hrow => ?_
    have c := (line_row_concave (hr row hrow) (show 0 < 1 / √(m + d) by positivity)).1.2 (mem_univ ((eta0 + turn * d + u) / (m + d))) (mem_univ ((eta0 + turn * d + v) / (m + d))) ha hb hab
    have e : a • ((eta0 + turn * d + u) / (m + d)) + b • ((eta0 + turn * d + v) / (m + d)) = (eta0 + turn * d + (a • u + b • v)) / (m + d) := by
      simp only [smul_eq_mul]
      rw [← mul_div_assoc, ← mul_div_assoc, ← add_div]; congr 1
      linear_combination (eta0 + turn * d) * hab
    rw [e] at c; exact c
  have me : ∀ i j a, mean (cut (ν a) m eta0) (leanAt (ν a) m eta0 turn) (ageAt (ν a) m eta0) i j 0 0 =
      cutAvg (ν a) m eta0 fun y => leanAt (ν a) m eta0 turn y ^ i * ageAt (ν a) m eta0 y ^ j := fun i j a => by
    have := (B a).prob
    unfold mean mo cutAvg; simp
  have key := moments_ceiling B y0 f0 (fun i d hd e he => by
      rw [hf3, hy3]
      exact (B i).third (hA i).1 (hC i).1 (hR i).1 (hR i).2 (hA i).2 (hC i).2 hl hh hd he) (L := fun _ => L) (V := value) (D := along) (S := across) (h := h)
      (s := most) (μ := least) hL hc hl hh h3 (by
        simp only [me, pow_zero, one_mul]; rw [← e5]; exact h1) (by
        simp only [me, pow_one]; rw [← e4]; exact h2) (by linarith) hfar dm (mu * (m + d) - (eta0 + turn * d))
  have last : L (mu * (m + d) - (eta0 + turn * d)) = (rows.map fun row => row.logLik mu sigma).sum := by
    have q1 : (eta0 + turn * d + (mu * (m + d) - (eta0 + turn * d))) / (m + d) = mu := by
      rw [add_sub_cancel]; field_simp
    have q2 : 1 / √(m + d) = sigma := by
      rw [md, sqrt_div zero_le_one, sqrt_one, sqrt_sq hs.le, one_div_one_div]
    simp only [hLdef, q1, q2]
  simp only [me, pow_zero, mul_one] at key
  rw [← e3, last] at key
  exact ⟨key, line_rise (Box.abs_side hl hh dm)⟩

/-- Every list of rows is merged with its own ranges and windows. -/
lemma merged_self (rows : List LineRow) : Merged rows (fun i : Fin rows.length × Bool => if i.2 then (rows.get i.1).range else (rows.get i.1).view)
    fun i => if i.2 then (rows.get i.1).n else -(rows.get i.1).n := fun g => by
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  conv_lhs => rw [← List.ofFn_get (l := rows), List.map_ofFn, List.sum_ofFn]
  exact Finset.sum_congr rfl fun i _ => by simp only [Function.comp]; ring

end Surpyval

#print axioms Surpyval.normal_ceiling_over_strip
#print axioms Surpyval.merged_self
