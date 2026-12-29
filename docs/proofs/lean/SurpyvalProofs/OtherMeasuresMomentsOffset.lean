import SurpyvalProofs.OtherMeasuresSkewnessStarts
import SurpyvalProofs.DirectMomentsOthers

/-!
# A fit by moments, with an offset

Theorem 5 of other_measures.rst. A member is the law of `gamma + X`, with `X` of a family. It is asked for the mean, the variance and the skewness of the sample (of the
Exponential and the Rayleigh for the first two). The skewness gives the shape, the variance then the scale and the mean the offset.
-/

open MeasureTheory Set Real ProbabilityTheory
open Surpyval.OtherMeasuresSkewness Surpyval.OtherMeasuresSkewnessPowers Surpyval.OtherMeasuresSkewnessStarts
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.DirectMomentsLaws Surpyval.DirectMomentsOthers

namespace Surpyval.OtherMeasuresMomentsOffset

/-- The law `Q`, begun at `gamma`. -/
noncomputable def begun (gamma : ℝ) (Q : Measure ℝ) : Measure ℝ := Q.map fun x => gamma + x

/-- A law has three moments, and this mean, variance and skewness. -/
structure Three (Q : Measure ℝ) (m v g : ℝ) : Prop where
  has : Has3 Q fun x => x
  mean : meanOf Q (fun x => x) = m
  var : varOf Q (fun x => x) = v
  skew : skewOf Q (fun x => x) = g

section Map

variable {P : Measure ℝ} [IsProbabilityMeasure P] {f φ : ℝ → ℝ}

lemma map_varOf (hφ : Measurable φ) (hf : Measurable f) : varOf (P.map φ) f = varOf P (f ∘ φ) := by
  unfold varOf
  rw [Powers.map_meanOf hφ hf, integral_map hφ.aemeasurable ((hf.sub_const _).pow_const 2).aestronglyMeasurable]
  rfl

lemma has3_of_map (hφ : Measurable φ) (hf : Measurable f) (h : Has3 (P.map φ) f) : Has3 P (f ∘ φ) :=
  ⟨(integrable_map_measure hf.aestronglyMeasurable hφ.aemeasurable).1 h.i1,
    (integrable_map_measure (hf.pow_const 2).aestronglyMeasurable hφ.aemeasurable).1 h.i2,
    (integrable_map_measure (hf.pow_const 3).aestronglyMeasurable hφ.aemeasurable).1 h.i3⟩

/-- A law that is a function of another. -/
lemma three_map (hφ : Measurable φ) (m v g : ℝ) : Three (P.map φ) m v g ↔ Has3 P φ ∧ meanOf P φ = m ∧ varOf P φ = v ∧ skewOf P φ = g := by
  constructor
  · rintro ⟨h, rfl, rfl, rfl⟩
    refine ⟨has3_of_map (φ := φ) (f := fun x => x) hφ measurable_id' h, ?_, ?_, ?_⟩
    · rw [Powers.map_meanOf hφ measurable_id']; rfl
    · rw [map_varOf hφ measurable_id']; rfl
    · rw [Powers.map_skewOf hφ measurable_id']; rfl
  · rintro ⟨h, rfl, rfl, rfl⟩
    refine ⟨Powers.map_has3 hφ measurable_id' h, ?_, ?_, ?_⟩
    · rw [Powers.map_meanOf hφ measurable_id']; rfl
    · rw [map_varOf hφ measurable_id']; rfl
    · rw [Powers.map_skewOf hφ measurable_id']; rfl

end Map

/-- **One solution above `g0`, and none otherwise**: among the members with an offset, a scale and a shape. The scale and the offset follow from the shape. -/
def OneAbove (Q : ℝ → ℝ → Measure ℝ) (g0 : ℝ) : Prop :=
  ∀ m v g, 0 < v →
    ((∃ t : ℝ × ℝ × ℝ, 0 < t.2.1 ∧ 0 < t.2.2 ∧ Three (begun t.1 (Q t.2.1 t.2.2)) m v g) ↔ g0 < g) ∧
    ∀ t t' : ℝ × ℝ × ℝ, (0 < t.2.1 ∧ 0 < t.2.2 ∧ Three (begun t.1 (Q t.2.1 t.2.2)) m v g) →
      (0 < t'.2.1 ∧ 0 < t'.2.2 ∧ Three (begun t'.1 (Q t'.2.1 t'.2.2)) m v g) → t = t'

/-- From one member of the scale 1 for each shape: the other members are its stretches. -/
lemma one_above {P : Measure ℝ} [IsProbabilityMeasure P] {Q : ℝ → ℝ → Measure ℝ} {f : ℝ → ℝ → ℝ} {ok : ℝ → Prop} {g0 : ℝ}
    (hf : ∀ b, 0 < b → Measurable (f b)) (hQ : ∀ a b, 0 < a → 0 < b → Q a b = P.map fun w => a * f b w)
    (h3 : ∀ b, 0 < b → (Has3 P (f b) ↔ ok b)) (hv : ∀ b, 0 < b → ok b → 0 < varOf P (f b))
    (one : ∀ g, ((∃ b, 0 < b ∧ ok b ∧ skewOf P (f b) = g) ↔ g0 < g) ∧
      ∀ b b', 0 < b → ok b → 0 < b' → ok b' → skewOf P (f b) = g → skewOf P (f b') = g → b = b') : OneAbove Q g0 := by
  intro m v g hv0
  have key : ∀ c a b, 0 < a → 0 < b → (Three (begun c (Q a b)) m v g ↔
      ok b ∧ c + a * meanOf P (f b) = m ∧ a ^ 2 * varOf P (f b) = v ∧ skewOf P (f b) = g) := by
    intro c a b ha hb
    have hm := hf b hb
    have e : begun c (Q a b) = P.map fun w => c + a * f b w := by
      rw [begun, hQ a b ha hb, Measure.map_map (by fun_prop) (by fun_prop)]; rfl
    rw [e, three_map (by fun_prop)]
    constructor
    · rintro ⟨h, h1, h2, h4⟩
      have hh : Has3 P (f b) := by
        have := h.affine (-c / a) (1 / a)
        refine cast (congrArg _ ?_) this
        funext w; field_simp; ring
      rw [meanOf_affine hh] at h1; rw [varOf_affine hh] at h2; rw [skewOf_affine hh c ha] at h4
      exact ⟨(h3 b hb).1 hh, h1, h2, h4⟩
    · rintro ⟨h, h1, h2, h4⟩
      have hh := (h3 b hb).2 h
      exact ⟨hh.affine c a, by rw [meanOf_affine hh, h1], by rw [varOf_affine hh, h2], by rw [skewOf_affine hh c ha, h4]⟩
  constructor
  · rw [← (one g).1]
    constructor
    · rintro ⟨⟨c, a, b⟩, ha, hb, h⟩
      obtain ⟨h1, -, -, h4⟩ := (key c a b ha hb).1 h
      exact ⟨b, hb, h1, h4⟩
    · rintro ⟨b, hb, h1, h4⟩
      have vb := hv b hb h1
      have ha : 0 < √(v / varOf P (f b)) := sqrt_pos.2 (div_pos hv0 vb)
      refine ⟨⟨m - √(v / varOf P (f b)) * meanOf P (f b), √(v / varOf P (f b)), b⟩, ha, hb, (key _ _ _ ha hb).2 ⟨h1, by ring, ?_, h4⟩⟩
      rw [sq_sqrt (div_pos hv0 vb).le]; field_simp
  · rintro ⟨c, a, b⟩ ⟨c', a', b'⟩ ⟨ha, hb, h⟩ ⟨ha', hb', h'⟩
    simp only at ha hb ha' hb' h h'
    obtain ⟨h1, h2, h5, h4⟩ := (key c a b ha hb).1 h
    obtain ⟨h1', h2', h5', h4'⟩ := (key c' a' b' ha' hb').1 h'
    obtain rfl := (one g).2 b b' hb h1 hb' h1' h4 h4'
    have vb := hv b hb h1
    have ea : a = a' := by
      have : a ^ 2 = a' ^ 2 := mul_right_cancel₀ vb.ne' (h5.trans h5'.symm)
      exact (pow_left_inj₀ ha.le ha'.le two_ne_zero).1 this
    subst ea
    have : c = c' := by linarith
    rw [this]

/-- For the powers: `u = 1 / b`. -/
lemma one_above_powers {P : Measure ℝ} {U : Set ℝ} (h : Powers P U) (hbig : ∀ B, ∃ u ∈ U, B < skewAt P u) (hU : ∀ u, 0 < u → Has3 P (fun w => exp (u * w)) → u ∈ U)
    {Q : ℝ → ℝ → Measure ℝ} (hQ : ∀ a b, 0 < a → 0 < b → Q a b = P.map fun w => a * exp (1 / b * w)) : OneAbove Q (skewOf P fun w => w) := by
  have := h.prob
  refine one_above (P := P) (f := fun b w => exp (1 / b * w)) (ok := fun b => 1 / b ∈ U) (fun b _ => by fun_prop) hQ
    (fun b hb => ⟨hU _ (one_div_pos.2 hb), h.has3⟩) (fun b _ hu => ?_) fun g => ?_
  · have := h.var_pos hu
    rw [varOf_eq (h.has3 hu), Powers.m2]; exact this
  · obtain ⟨h1, h2⟩ := h.one_shape hbig g
    constructor
    · rw [← h1]
      constructor
      · rintro ⟨b, -, hu, e⟩; exact ⟨1 / b, hu, e⟩
      · rintro ⟨u, hu, e⟩
        have hp := h.pos u hu
        exact ⟨1 / u, one_div_pos.2 hp, by simpa using hu, by simp only [one_div_one_div]; exact e⟩
    · intro b b' hb hu hb' hu' e e'
      have := h2 _ hu _ hu' e e'
      have e1 := congrArg (fun x => 1 / x) this
      simpa using e1

lemma law_scale (D : Family) (hD : D.logs = true) {a : ℝ} (s : ℝ) (ha : 0 < a) : law D (log a) s = (std D.law).map fun w => a * exp (s * w) := by
  unfold law
  rw [hD]
  congr 1; funext w
  simp only [ite_true]; rw [exp_add, exp_log ha]

/-- **Theorem 5** of other_measures.rst for the Weibull: with a variance above 0 there is exactly one member with an offset that has the mean, the variance and the skewness `g`
if `g` is above `-12 √6 ζ(3) / π³` (-1.1395), and none otherwise. -/
theorem weibull_offset_moments : OneAbove (fun a b => law Weibull (log a) (1 / b)) (-(12 * √6 * (riemannZeta 3).re / π ^ 3)) := by
  rw [← smallest_start]
  exact one_above_powers smallest_powers smallest_big (fun u hu _ => hu) fun a b ha _ => law_scale Weibull rfl _ ha

/-- **Theorem 5** of other_measures.rst for the LogNormal: `0` in its place. (Its scale is `exp mu`, and its shape `1 / sigma`.) -/
theorem lognormal_offset_moments : OneAbove (fun a b => law LogNormal (log a) (1 / b)) 0 := by
  rw [← normal_start]
  exact one_above_powers normal_powers normal_big (fun u hu _ => hu) fun a b ha _ => law_scale LogNormal rfl _ ha

/-- Three moments of a LogLogistic ask for a shape above 3. -/
lemma logistic_only {u : ℝ} (hu : 0 < u) (h : Has3 (std logistic) fun w => exp (u * w)) : u ∈ Ioo (0 : ℝ) (1 / 3) := by
  refine ⟨hu, ?_⟩
  by_contra hn
  have hs : 1 ≤ 3 * u := by linarith [not_lt.1 hn]
  have h2 := (integrable_std _ _).1 h.i3
  have h3 : IntegrableOn (fun _ : ℝ => (1 : ℝ) / 4) (Ioi 0) := by
    refine Integrable.mono' h2.integrableOn aestronglyMeasurable_const ?_
    refine (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall fun w (hw : 0 < w) => ?_)
    rw [norm_of_nonneg (by norm_num)]
    have e1 : exp (u * w) ^ 3 = exp (3 * u * w) := by rw [← exp_natCast_mul]; push_cast; ring_nf
    have e2 : logistic.phi w = exp w / (1 + exp w) ^ 2 := by
      simp only [Law.phi, logistic]
      rw [exp_sub, show 2 * log (1 + exp w) = log ((1 + exp w) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity)]
    have e3 : exp w ≤ exp (3 * u * w) := exp_le_exp.2 (by nlinarith)
    have e4 : 1 ≤ exp w := one_le_exp hw.le
    rw [e1, e2, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    calc 1 / 4 * (1 + exp w) ^ 2 ≤ 1 / 4 * (2 * exp w) ^ 2 := by gcongr; linarith
      _ = exp w * exp w := by ring
      _ ≤ _ := by gcongr
  rw [integrableOn_const_iff] at h3
  rcases h3 with h4 | h4
  · norm_num at h4
  · simp at h4

/-- **Theorem 5** of other_measures.rst for the LogLogistic. -/
theorem loglogistic_offset_moments : OneAbove (fun a b => law LogLogistic (log a) (1 / b)) 0 := by
  rw [← logistic_start]
  exact one_above_powers logistic_powers logistic_big (fun u hu h => logistic_only hu h) fun a b ha _ => law_scale LogLogistic rfl _ ha

/-! ## The Gamma -/

lemma gamma_int {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (n : ℕ) :
    Integrable (fun x => x ^ n) (dens (Ioi 0) (gammaDf a b)) ∧ ∫ x, x ^ n ∂(dens (Ioi 0) (gammaDf a b)) = Gamma (a + n) / Gamma a / b ^ n := by
  have g0 := Gamma_pos_of_pos ha
  have hbp : 0 < b ^ a := rpow_pos_of_pos hb a
  have an : 0 < a + n := by positivity
  have hmeas : Measurable (gammaDf a b) := by unfold gammaDf; fun_prop
  have hm : Measurable fun x => ENNReal.ofReal (gammaDf a b x) := hmeas.ennreal_ofReal
  have e1 : ∀ x ∈ Ioi (0 : ℝ), gammaDf a b x * x ^ n = b ^ a / Gamma a * (x ^ (a + n - 1) * exp (-(b * x))) := fun x hx => by
    have : x ^ (a + n - 1) = x ^ (a - 1) * x ^ n := by
      rw [show a + n - 1 = a - 1 + n by ring, rpow_add hx, rpow_natCast]
    rw [gammaDf, this]; ring
  have i1 : IntegrableOn (fun x : ℝ => x ^ (a + n - 1) * exp (-(b * x))) (Ioi 0) := by
    have := integrableOn_rpow_mul_exp_neg_mul_rpow (s := a + n - 1) (p := 1) (b := b) (by linarith) one_pos hb
    refine this.congr_fun (fun x _ => ?_) measurableSet_Ioi
    simp only [rpow_one, neg_mul]
  have v1 : ∫ x in Ioi (0 : ℝ), x ^ (a + n - 1) * exp (-(b * x)) = (1 / b) ^ (a + n) * Gamma (a + n) := integral_rpow_mul_exp_neg_mul_Ioi an hb
  constructor
  · rw [dens, integrable_withDensity_iff_integrable_smul' hm (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
    refine (i1.const_mul (b ^ a / Gamma a)).congr ((ae_restrict_iff' measurableSet_Ioi).2 (ae_of_all _ fun x hx => ?_))
    have hx : 0 < x := hx
    have : 0 ≤ gammaDf a b x := by unfold gammaDf; positivity
    simp only [ENNReal.toReal_ofReal this, smul_eq_mul]
    exact (e1 x hx).symm
  · rw [dens, integral_withDensity_eq_integral_toReal_smul hm (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
    have : ∫ x in Ioi (0 : ℝ), (ENNReal.ofReal (gammaDf a b x)).toReal • x ^ n = ∫ x in Ioi (0 : ℝ), b ^ a / Gamma a * (x ^ (a + n - 1) * exp (-(b * x))) :=
      setIntegral_congr_fun measurableSet_Ioi fun x hx => by
        have hx' : 0 < x := hx
        have : 0 ≤ gammaDf a b x := by unfold gammaDf; positivity
        simp only [ENNReal.toReal_ofReal this, smul_eq_mul]
        exact e1 x hx
    rw [this, integral_const_mul, v1, div_rpow zero_le_one hb.le, one_rpow, rpow_add hb, rpow_natCast]
    field_simp

lemma gamma_three {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (c m v g : ℝ) :
    Three (begun c (dens (Ioi 0) (gammaDf a b))) m v g ↔ c + a / b = m ∧ a / b ^ 2 = v ∧ 2 / √a = g := by
  have hp : IsProbabilityMeasure (dens (Ioi 0) (gammaDf a b)) := (gamma_moments ha hb).prob
  have g0 := Gamma_pos_of_pos ha
  have G1 : Gamma (a + 1) = a * Gamma a := Gamma_add_one ha.ne'
  have G2 : Gamma (a + 2) = (a + 1) * (a * Gamma a) := by rw [show a + 2 = a + 1 + 1 by ring, Gamma_add_one (by linarith), G1]
  have G3 : Gamma (a + 3) = (a + 2) * ((a + 1) * (a * Gamma a)) := by rw [show a + 3 = a + 2 + 1 by ring, Gamma_add_one (by linarith), G2]
  obtain ⟨j1, v1⟩ := gamma_int ha hb 1
  obtain ⟨j2, v2⟩ := gamma_int ha hb 2
  obtain ⟨j3, v3⟩ := gamma_int ha hb 3
  simp only [pow_one, Nat.cast_one, Nat.cast_ofNat] at j1 v1 v2 v3
  have h3 : Has3 (dens (Ioi 0) (gammaDf a b)) fun x => x := ⟨j1, j2, j3⟩
  have e1 : ∫ x, x ∂(dens (Ioi 0) (gammaDf a b)) = a / b := by rw [v1, G1]; field_simp
  have e2 : ∫ x, x ^ 2 ∂(dens (Ioi 0) (gammaDf a b)) = a * (a + 1) / b ^ 2 := by rw [v2, G2]; field_simp
  have e3 : ∫ x, x ^ 3 ∂(dens (Ioi 0) (gammaDf a b)) = a * (a + 1) * (a + 2) / b ^ 3 := by rw [v3, G3]; field_simp
  have hvar : varOf (dens (Ioi 0) (gammaDf a b)) (fun x => x) = a / b ^ 2 := by
    rw [varOf_eq h3, meanOf, e1, e2]; field_simp; ring
  have hskew : skewOf (dens (Ioi 0) (gammaDf a b)) (fun x => x) = 2 / √a := by
    rw [skewOf, third_eq h3, hvar, meanOf, e1, e2, e3, sqrt_div ha.le, sqrt_sq hb.le]
    have s := sq_sqrt ha.le
    have sp := sqrt_pos.2 ha
    have s3 : √a ^ 3 = a * √a := by rw [pow_succ, s]
    rw [div_pow (√a) b 3, s3]; field_simp; ring
  have ef : (fun x : ℝ => c + x) = fun x => c + 1 * x := by funext x; ring
  rw [begun, three_map (by fun_prop), ef, meanOf_affine h3, varOf_affine h3, skewOf_affine h3 c one_pos, hvar, hskew, meanOf, e1]
  simp only [one_mul, one_pow]
  exact ⟨fun h => h.2, fun h => ⟨by simpa using h3.affine c 1, h⟩⟩

/-- **Theorem 5** of other_measures.rst for the Gamma: exactly one member with an offset if the skewness is above 0, none otherwise. -/
theorem gamma_offset_moments (m v g : ℝ) (hv : 0 < v) :
    ((∃ t : ℝ × ℝ × ℝ, 0 < t.2.1 ∧ 0 < t.2.2 ∧ Three (begun t.1 (dens (Ioi 0) (gammaDf t.2.1 t.2.2))) m v g) ↔ 0 < g) ∧
    ∀ t t' : ℝ × ℝ × ℝ, (0 < t.2.1 ∧ 0 < t.2.2 ∧ Three (begun t.1 (dens (Ioi 0) (gammaDf t.2.1 t.2.2))) m v g) →
      (0 < t'.2.1 ∧ 0 < t'.2.2 ∧ Three (begun t'.1 (dens (Ioi 0) (gammaDf t'.2.1 t'.2.2))) m v g) → t = t' := by
  -- the shape from the skewness, then the rate from the variance
  have shape : ∀ {a}, 0 < a → 2 / √a = g → a = 4 / g ^ 2 := fun {a} ha h => by
    have sp := sqrt_pos.2 ha
    rw [← h, div_pow, sq_sqrt ha.le]; field_simp; norm_num
  have rate : ∀ {a b}, 0 < a → 0 < b → a / b ^ 2 = v → b = √(a / v) := fun {a b} ha hb h => by
    rw [← h, show a / (a / b ^ 2) = b ^ 2 by field_simp, sqrt_sq hb.le]
  constructor
  · constructor
    · rintro ⟨⟨c, a, b⟩, ha, hb, h⟩
      obtain ⟨-, -, h3⟩ := (gamma_three ha hb _ _ _ _).1 h
      rw [← h3]; simp only at ha; positivity
    · intro hg
      have ha : 0 < 4 / g ^ 2 := by positivity
      have hb : 0 < √(4 / g ^ 2 / v) := by positivity
      refine ⟨⟨m - 4 / g ^ 2 / √(4 / g ^ 2 / v), 4 / g ^ 2, √(4 / g ^ 2 / v)⟩, ha, hb, (gamma_three ha hb _ _ _ _).2 ⟨by ring, ?_, ?_⟩⟩
      · rw [sq_sqrt (by positivity)]; field_simp
      · rw [sqrt_div (by norm_num), sqrt_sq hg.le, show (4 : ℝ) = 2 ^ 2 by norm_num, sqrt_sq two_pos.le]; field_simp
  · rintro ⟨c, a, b⟩ ⟨c', a', b'⟩ ⟨ha, hb, h⟩ ⟨ha', hb', h'⟩
    simp only at ha hb ha' hb' h h'
    obtain ⟨h1, h2, h3⟩ := (gamma_three ha hb _ _ _ _).1 h
    obtain ⟨h1', h2', h3'⟩ := (gamma_three ha' hb' _ _ _ _).1 h'
    obtain rfl : a = a' := (shape ha h3).trans (shape ha' h3').symm
    obtain rfl : b = b' := (rate ha hb h2).trans (rate ha hb' h2').symm
    have : c = c' := by linarith
    rw [this]

/-! ## The Exponential and the Rayleigh -/

/-- A shift moves the mean alone. -/
lemma begun_moments {Q : Measure ℝ} {m v : ℝ} (h : Moments Q m v) (c : ℝ) : Moments (begun c Q) (c + m) v := by
  have := h.affine c 1
  simpa [begun] using this

lemma moments_unique {Q : Measure ℝ} {m v m' v' : ℝ} (h : Moments Q m v) (h' : Moments Q m' v') : m = m' ∧ v = v' :=
  ⟨h.mean.symm.trans h'.mean, h.var.symm.trans h'.var⟩

/-- **Theorem 5** of other_measures.rst for the Exponential: with any mean, and any variance above 0, exactly one member with an offset; it starts at `m - √v`. -/
theorem exponential_offset_moments (m v : ℝ) (hv : 0 < v) :
    Moments (begun (m - √v) (dens (Ioi 0) (exponentialDf (1 / √v)))) m v ∧
    ∀ c b, 0 < b → Moments (begun c (dens (Ioi 0) (exponentialDf b))) m v → c = m - √v ∧ b = 1 / √v := by
  have sv := sqrt_pos.2 hv
  have one : ∀ b, 0 < b → Moments (dens (Ioi 0) (exponentialDf b)) (1 / b) (1 / b ^ 2) := fun b hb => by
    have : exponentialDf b = gammaDf 1 b := by funext x; simp [exponentialDf, gammaDf]
    rw [this]; exact gamma_moments one_pos hb
  constructor
  · have := begun_moments (one _ (one_div_pos.2 sv)) (m - √v)
    rw [one_div_one_div, one_div_pow, sq_sqrt hv.le, one_div_one_div, sub_add_cancel] at this
    exact this
  · intro c b hb h
    obtain ⟨h1, h2⟩ := moments_unique (begun_moments (one b hb) c) h
    have e : √v = 1 / b := by rw [← h2, ← one_div_pow, sqrt_sq (by positivity)]
    exact ⟨by rw [e]; linarith, by rw [e, one_div_one_div]⟩

/-- **Theorem 5** of other_measures.rst for the Rayleigh: the same, and it starts at `m - √(v π / (4 - π))`. -/
theorem rayleigh_offset_moments (m v : ℝ) (hv : 0 < v) :
    Moments (begun (m - √(v * π / (4 - π))) (rayleigh (√(2 / π) * √(v * π / (4 - π))))) m v ∧
    ∀ c s, 0 < s → Moments (begun c (rayleigh s)) m v → c = m - √(v * π / (4 - π)) ∧ s = √(2 / π) * √(v * π / (4 - π)) := by
  have hp := pi_pos
  have h4 : 0 < 4 - π := by linarith [pi_lt_four]
  have hq : 0 < v * π / (4 - π) := by positivity
  set q := √(v * π / (4 - π)) with hqd
  have q0 : 0 < q := sqrt_pos.2 hq
  have q2 : q ^ 2 = v * π / (4 - π) := sq_sqrt hq.le
  have hr : √(π / 2) * √(2 / π) = 1 := by
    rw [← sqrt_mul (by positivity), show π / 2 * (2 / π) = 1 by field_simp, sqrt_one]
  -- a member's mean and variance, by what is known of the family
  have one : ∀ s, 0 < s → Moments (rayleigh s) (√(π / 2) * s) ((4 / π - 1) * (√(π / 2) * s) ^ 2) := fun s hs => by
    have hm : 0 < √(π / 2) * s := by positivity
    have w : 0 < (4 / π - 1) * (√(π / 2) * s) ^ 2 := by
      have : 0 < 4 / π - 1 := by rw [sub_pos, one_lt_div hp]; linarith
      positivity
    have := ((rayleigh_one_member _ _ w).2 ⟨hm, rfl⟩).2.1
    have e : √(2 / π) * (√(π / 2) * s) = s := by linear_combination s * hr
    simp only at this
    rwa [e] at this
  constructor
  · have hs : 0 < √(2 / π) * q := by positivity
    have := begun_moments (one _ hs) (m - q)
    have e : √(π / 2) * (√(2 / π) * q) = q := by linear_combination q * hr
    rw [e, q2, sub_add_cancel] at this
    refine cast (congrArg _ ?_) this
    field_simp
  · intro c s hs h
    obtain ⟨h1, h2⟩ := moments_unique (begun_moments (one s hs) c) h
    have e : √(π / 2) * s = q := by
      rw [hqd, ← h2, show (4 / π - 1) * (√(π / 2) * s) ^ 2 * π / (4 - π) = (√(π / 2) * s) ^ 2 by field_simp, sqrt_sq (by positivity)]
    exact ⟨by linarith, by linear_combination -s * hr + √(2 / π) * e⟩

end Surpyval.OtherMeasuresMomentsOffset

#print axioms Surpyval.OtherMeasuresMomentsOffset.weibull_offset_moments
#print axioms Surpyval.OtherMeasuresMomentsOffset.lognormal_offset_moments
#print axioms Surpyval.OtherMeasuresMomentsOffset.loglogistic_offset_moments
#print axioms Surpyval.OtherMeasuresMomentsOffset.gamma_offset_moments
#print axioms Surpyval.OtherMeasuresMomentsOffset.exponential_offset_moments
#print axioms Surpyval.OtherMeasuresMomentsOffset.rayleigh_offset_moments
