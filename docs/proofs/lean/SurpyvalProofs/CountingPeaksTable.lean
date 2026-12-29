import SurpyvalProofs.CountingPeaksKinds
import SurpyvalProofs.SolvedGompertzCurve
import SurpyvalProofs.TruncatedPackage
import SurpyvalProofs.OneCurve

/-!
# The table after Theorem 2 of the page on counting peaks

`docs/proofs/counting_peaks.rst`: the families for which all rows in all windows leave one best value at most of the free number at each value of the held one, as (H) says it (`OneWay`, at every held value `HasRidge`). A row is left out if it says
no more than its window (`Says`).

* `member_oneWay`: the Normal, the Gumbel and the GumbelLEV, spread held, in the place, and with the log of the age the LogNormal and the Weibull (`TruncatedPackage.lean`: these are SurPyval's likelihoods);
* `weibull_oneWay`: the Weibull as SurPyval has it, shape held;
* `gompertz_oneWay`: the Gompertz, any shape held, below 0 too;
* `gamma_shape_oneWay`, `gamma_rate_oneWay`: the Gamma, rate held, and shape held at 1 or more;
* `beta_first_oneWay`, `beta_second_oneWay`: the Beta, one shape held at 1 or more.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountingPeaksTable

open CountingPeaksRows CountingPeaksLine CountingPeaksKinds TruncatedTilt TruncatedTiltMembers TruncatedTiltLaws TruncatedOther

variable {ι : Type*} [Fintype ι]

/-- A sum over the rows as a list. -/
lemma sum_list (f : LineRow → ℝ) (D : ι → LineRow) : ∑ i, f (D i) = ((Finset.univ.toList.map D).map f).sum := by
  rw [List.map_map, ← Finset.sum_map_toList]; rfl

lemma list_rows {D : ι → LineRow} (h : ∀ i, (D i).Legal ∧ Says (D i)) : ∀ row ∈ (Finset.univ.toList.map D), row.Legal ∧ Says row := fun row hr => by
  obtain ⟨i, -, rfl⟩ := List.mem_map.mp hr; exact h i

lemma list_ne [Nonempty ι] (D : ι → LineRow) : Finset.univ.toList.map D ≠ [] := by
  simp [Finset.toList_eq_nil]

/-! ## The statistics -/

lemma scale_id {φ : ℝ → ℝ} (h : ConcaveOn ℝ univ φ) : OnScale (fun y => y) (fun _ => 1) φ φ where
  slope y := hasStrictDerivAt_id y
  ne _ := one_ne_zero
  same y := by simp
  conc := by simpa using h

/-- `T = - e ^ (c y)`, with the density of a law with the hazard `e ^ (c y)`, times `(-t) ^ m`. -/
lemma scale_exp {c m : ℝ} (hc : c ≠ 0) (hm : 0 ≤ m) : OnScale (fun y => -exp (c * y)) (fun y => -(exp (c * y) * c)) (fun y => (m + 1) * (c * y)) (fun t => m * log (-t) - log |c|) where
  slope y := by
    have := (((hasStrictDerivAt_id y).const_mul c).exp).neg
    simpa [Pi.neg_def] using this
  ne y := neg_ne_zero.mpr (mul_ne_zero (exp_pos _).ne' hc)
  same y := by
    rw [neg_neg, log_exp, abs_neg, abs_mul, abs_exp, log_mul (exp_pos _).ne' (abs_pos.mpr hc).ne', log_exp]; ring
  conc := by
    have sub : range (fun y => -exp (c * y)) ⊆ Iio 0 := by rintro _ ⟨y, rfl⟩; exact neg_neg_of_pos (exp_pos _)
    have cx : Convex ℝ (range fun y => -exp (c * y)) := (isPreconnected_range (by fun_prop)).ordConnected.convex
    have l : ConcaveOn ℝ (Iio 0) fun t : ℝ => log (-t) := by
      have := strictConcaveOn_log_Ioi.concaveOn.comp_linearMap (-LinearMap.id : ℝ →ₗ[ℝ] ℝ)
      refine (this.subset (fun t ht => ?_) (convex_Iio 0)).congr fun t _ => by simp
      simpa using ht
    exact ((l.subset sub cx).smul hm).sub (convexOn_const _ cx)

/-- `T = log (1 / (1 + e ^ (c y)))`, `c = 1` or `-1`: the log of the age of a Beta, or of what is left to 1, on the log odds. -/
lemma scale_odds {c m : ℝ} (hc : c = 1 ∨ c = -1) (hm : 0 ≤ m) : OnScale (fun y => -log (1 + exp (c * y))) (fun y => -(exp (c * y) * c / (1 + exp (c * y))))
    (fun y => (m + 1) * (c * y - log (1 + exp (c * y)))) (fun t => m * log (1 - exp t)) where
  slope y := by
    have p : 0 < 1 + exp (c * y) := by positivity
    have := ((((hasStrictDerivAt_id y).const_mul c).exp.const_add 1).log p.ne').neg
    simpa [Pi.neg_def] using this
  ne y := by
    have p : 0 < 1 + exp (c * y) := by positivity
    have : c ≠ 0 := by rcases hc with h | h <;> rw [h] <;> norm_num
    exact neg_ne_zero.mpr (div_ne_zero (mul_ne_zero (exp_pos _).ne' this) p.ne')
  same y := by
    have p : 0 < 1 + exp (c * y) := by positivity
    have e : 1 - exp (-log (1 + exp (c * y))) = exp (c * y) / (1 + exp (c * y)) := by rw [exp_neg, exp_log p]; field_simp; ring
    have a : |c| = 1 := by rcases hc with h | h <;> rw [h] <;> norm_num
    rw [e, abs_neg, abs_div, abs_mul, a, abs_exp, mul_one, abs_of_pos p, log_div (exp_pos _).ne' p.ne', log_exp]; ring
  conc := by
    have sub : range (fun y => -log (1 + exp (c * y))) ⊆ Iio 0 := by
      rintro _ ⟨y, rfl⟩; exact neg_neg_of_pos (log_pos (by have := exp_pos (c * y); linarith))
    have cx : Convex ℝ (range fun y => -log (1 + exp (c * y))) := (isPreconnected_range (by fun_prop (disch := intro y; positivity))).ordConnected.convex
    have l : ConcaveOn ℝ (Iio 0) fun t : ℝ => log (1 - exp t) := by
      refine ⟨convex_Iio 0, fun x hx y hy a b ha hb hab => ?_⟩
      have px : 0 < 1 - exp x := sub_pos.mpr (exp_lt_one_iff.mpr hx)
      have py : 0 < 1 - exp y := sub_pos.mpr (exp_lt_one_iff.mpr hy)
      have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr px) (mem_Ioi.mpr py) ha hb hab
      have h2 := convexOn_exp.2 (mem_univ x) (mem_univ y) ha hb hab
      simp only [smul_eq_mul] at h1 h2 ⊢
      refine h1.trans (log_le_log ?_ (by linarith))
      rcases ha.eq_or_lt with e | lt
      · rw [← e] at hab ⊢; rw [show b = 1 by linarith]; linarith
      · have := mul_pos lt px; have := mul_nonneg hb py.le; linarith
    exact (l.subset sub cx).smul hm

/-! ## Members of a law with a place and a spread -/

open TruncatedDefinitions

/-- The chance of a range is the integral of the density. -/
lemma chance_integral (L : Law) {a : ℝ} (ha : 0 < a) (b : ℝ) {p q : EReal} (h : p < q) : Integrable (L.dens a b) ∧ L.chance a b p q = ∫ y in stretch p q, L.dens a b y := by
  have d : ∀ y, HasDerivAt (fun y => L.F (a * y + b)) (L.dens a b y) y := fun y => by
    have := (L.deriv (a * y + b)).comp y (((hasDerivAt_id y).const_mul a).add_const b)
    exact this.congr_deriv (by simp only [Law.dens]; ring)
  have lo : Tendsto (fun y => L.F (a * y + b)) atBot (𝓝 0) := L.low.comp (tendsto_atBot_add_const_right _ b (tendsto_id.const_mul_atBot ha))
  have hi : Tendsto (fun y => L.F (a * y + b)) atTop (𝓝 1) := L.high.comp (tendsto_atTop_add_const_right _ b (tendsto_id.const_mul_atTop ha))
  have nn : ∀ y, 0 ≤ L.dens a b y := fun y => (L.dens_pos ha b y).le
  have i1 : IntegrableOn (L.dens a b) (Ioi 0) := integrableOn_Ioi_deriv_of_nonneg (d 0).continuousAt.continuousWithinAt (fun y _ => d y) (fun y _ => nn y) hi
  have i2 : IntegrableOn (L.dens a b) (Iio 0) := by
    have d' : ∀ y ∈ Ioi (0:ℝ), HasDerivAt (fun y => -L.F (a * -y + b)) (L.dens a b (-y)) y := fun y _ => by
      have := ((d (-y)).comp y (hasDerivAt_neg y)).neg
      exact this.congr_deriv (by ring)
    have lim : Tendsto (fun y => -L.F (a * -y + b)) atTop (𝓝 (-0)) := (lo.comp tendsto_neg_atTop_atBot).neg
    have j : IntegrableOn (fun y => L.dens a b (-y)) (Ioi 0) := integrableOn_Ioi_deriv_of_nonneg
      ((((L.cont_F).comp ((continuous_const.mul continuous_neg).add continuous_const)).neg).continuousAt.continuousWithinAt) d' (fun y _ => nn _) lim
    have := ((integrable_indicator_iff measurableSet_Ioi).2 j).comp_neg
    refine (integrable_indicator_iff measurableSet_Iio).1 (this.congr (Eventually.of_forall fun y => ?_))
    by_cases hy : y < 0
    · simp [indicator, hy]
    · simp [indicator, hy]
  have i2 : IntegrableOn (L.dens a b) (Iic 0) := i2.congr_set_ae Iio_ae_eq_Iic.symm
  have all : Integrable (L.dens a b) := by rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0:ℝ))]; exact i2.union i1
  refine ⟨all, ?_⟩
  have upto : ∀ x : ℝ, ∫ y in Iic x, L.dens a b y = L.F (a * x + b) := fun x => by
    rw [integral_Iic_of_hasDerivAt_of_tendsto' (fun y _ => d y) all.integrableOn lo, sub_zero]
  have beyond : ∀ x : ℝ, ∫ y in Ioi x, L.dens a b y = 1 - L.F (a * x + b) := fun x =>
    integral_Ioi_of_hasDerivAt_of_tendsto' (fun y _ => d y) all.integrableOn hi
  induction p with
  | top => exact absurd h not_top_lt
  | bot =>
    induction q with
    | bot => exact absurd h (lt_irrefl _)
    | top =>
      have e : stretch ⊥ ⊤ = (univ : Set ℝ) := eq_univ_of_forall fun y => ⟨EReal.bot_lt_coe y, EReal.coe_lt_top y⟩
      have := integral_add_compl (measurableSet_Iic (a := (0:ℝ))) all
      rw [compl_Iic, upto, beyond] at this
      rw [e, Measure.restrict_univ, ← this]; change (1:ℝ) - 0 = _; ring
    | coe q =>
      have e : stretch ⊥ q = Iio q := ext fun y => by simp [stretch, EReal.bot_lt_coe]
      rw [e, ← integral_Iic_eq_integral_Iio, upto]; exact sub_zero _
  | coe p =>
    induction q with
    | bot => exact absurd h not_lt_bot
    | top =>
      have e : stretch p ⊤ = Ioi p := ext fun y => by simp [stretch, EReal.coe_lt_top]
      rw [e, beyond]; rfl
    | coe q =>
      have hpq : p < q := EReal.coe_lt_coe_iff.mp h
      have e : stretch p q = Ioo p q := ext fun y => by simp [stretch]
      rw [e, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hpq.le, ← intervalIntegral.integral_Iic_sub_Iic all.integrableOn all.integrableOn, upto, upto]
      rfl

/-- Where the density of the member is `Z exp (w y + η S y)` a row adds what it adds on the line. -/
lemma member_add {L : Law} {a : ℝ} (ha : 0 < a) {b η Z : ℝ} (hZ : 0 < Z) {S w : ℝ → ℝ} (e : ∀ y, L.dens a b y = Z * exp (w y + η * S y)) {row : LineRow} (hr : row.Legal) :
    L.add a b row = lineAdd S w η row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  have m : ∀ {p q : EReal}, p < q → log (L.chance a b p q) = log Z + log (∫ y in stretch p q, exp (w y + η * S y)) := fun {p q} h => by
    have c := L.chance_pos ha b h
    have i := (chance_integral L ha b h).2
    simp only [e] at i
    rw [integral_const_mul] at i
    rw [i] at c ⊢
    rw [log_mul hZ.ne' (pos_of_mul_pos_right c hZ.le).ne']
  cases seen with
  | «at» y =>
    simp only [Law.add, Law.seen, lineAdd]
    rw [m (hr.1.trans_le hr.2), e, log_mul hZ.ne' (exp_pos _).ne', log_exp]; ring
  | within p q =>
    simp only [Law.add, Law.seen, lineAdd]
    rw [m (hr.1.trans_lt (hr.2.1.trans_le hr.2.2)), m hr.2.1]; ring

lemma member_int {L : Law} {a : ℝ} (ha : 0 < a) {b η Z : ℝ} (hZ : 0 < Z) {S w : ℝ → ℝ} (e : ∀ y, L.dens a b y = Z * exp (w y + η * S y)) : Integrable fun y => exp (w y + η * S y) := by
  have := (chance_integral L ha b (EReal.bot_lt_coe 0)).1
  refine (this.const_mul Z⁻¹).congr (Eventually.of_forall fun y => ?_)
  simp only [e]; field_simp

/-- **The Normal, the Gumbel and the GumbelLEV** (and the LogNormal and the Weibull on the log of the age): with the spread held, `a = 1 / σ`, any rows in any windows leave one best place at most; `b = - μ / σ`. -/
theorem member_oneWay [Nonempty ι] {L : Law} (hL : L = normal ∨ L = smallest ∨ L = largest) {D : ι → LineRow} (hD : ∀ i, (D i).Legal ∧ Says (D i)) {a : ℝ} (ha : 0 < a) : OneWay (fun b => L.lik D a b) univ := by
  have key : ∀ {S S' w φ η Z : ℝ → ℝ} {H : Set ℝ} (_ : OnScale S S' w φ) (_ : IsOpen H) (_ : Convex ℝ H) (_ : BijOn η univ H) (_ : StrictMonoOn η univ ∨ StrictAntiOn η univ) (_ : ∀ b, 0 < Z b)
      (_ : ∀ b y, L.dens a b y = Z b * exp (w y + η b * S y)) (_ : StrictConcaveOn ℝ (range S) φ ∨ ∀ y, S y < 0), OneWay (fun b => L.lik D a b) univ := by
    intro S S' w φ η Z H hS oH cH hη mono hZ e side
    have := line_oneWay hS oH cH (fun x hx => by obtain ⟨b, -, rfl⟩ := hη.2.2 hx; exact member_int ha (hZ b) (e b)) (list_rows hD) (list_ne D) side
    refine oneWay_congr (fun b _ => ?_) (oneWay_comp hη mono this)
    simp only [Function.comp, Law.lik]
    rw [← sum_list]
    exact Finset.sum_congr rfl fun i _ => member_add ha (hZ b) (e b) (hD i).1
  rcases hL with rfl | rfl | rfl
  · -- the normal law
    have sq : StrictConcaveOn ℝ univ fun y : ℝ => -(a ^ 2 / 2 * y ^ 2) := by
      have : StrictConvexOn ℝ univ fun y : ℝ => y ^ 2 := Even.strictConvexOn_pow (by norm_num) (by norm_num)
      refine ⟨convex_univ, fun x hx y hy hne s t hs ht hst => ?_⟩
      have := this.2 hx hy hne hs ht hst
      simp only [smul_eq_mul] at this ⊢
      have k := mul_lt_mul_of_pos_left this (show 0 < a ^ 2 / 2 by positivity)
      linarith
    refine key (η := fun b => -(a * b)) (Z := fun b => a * exp (-b ^ 2 / 2) / allArea) (scale_id sq.concaveOn) isOpen_univ convex_univ ⟨mapsTo_univ _ _, fun x _ y _ h => ?_, fun x _ => ⟨-(x / a), mem_univ _, ?_⟩⟩
      (Or.inr fun x _ y _ h => ?_) (fun b => ?_) (fun b y => ?_) (Or.inl (by simpa using sq))
    · have h : -(a * x) = -(a * y) := h
      exact mul_left_cancel₀ ha.ne' (neg_injective h)
    · simp only; field_simp
    · exact neg_lt_neg (mul_lt_mul_of_pos_left h ha)
    · have := allArea_pos; positivity
    · simp only [Law.dens, normal, bell]
      rw [mul_div_assoc', mul_div_right_comm, mul_div_right_comm, mul_assoc, ← exp_add]; congr 2; ring
  · -- the smallest value
    refine key (η := exp) (Z := fun b => a * exp b) (scale_exp (c := a) (m := 0) ha.ne' le_rfl) isOpen_Ioi (convex_Ioi 0) ⟨fun x _ => exp_pos x, exp_injective.injOn, fun x hx => ⟨log x, mem_univ _, exp_log hx⟩⟩
      (Or.inl (exp_strictMono.strictMonoOn _)) (fun b => by positivity) (fun b y => ?_) (Or.inr fun y => neg_neg_of_pos (exp_pos _))
    simp only [Law.dens, smallest]
    rw [mul_assoc, ← exp_add, ← exp_add, exp_add (a * y) b]; congr 2; ring
  · -- the largest
    refine key (η := fun b => exp (-b)) (Z := fun b => a * exp (-b)) (scale_exp (c := -a) (m := 0) (neg_ne_zero.mpr ha.ne') le_rfl) isOpen_Ioi (convex_Ioi 0)
      ⟨fun x _ => exp_pos _, fun x _ y _ h => neg_injective (exp_injective h), fun x hx => ⟨-log x, mem_univ _, by simp only [neg_neg]; exact exp_log hx⟩⟩
      (Or.inr fun x _ y _ h => exp_lt_exp.mpr (neg_lt_neg h)) (fun b => by positivity) (fun b y => ?_) (Or.inr fun y => neg_neg_of_pos (exp_pos _))
    simp only [Law.dens, largest]
    rw [mul_assoc, ← exp_add, ← exp_add, neg_add, exp_add (-(a * y)) (-b)]; congr 2; ring_nf

/-! ## The Gamma and the Beta -/

/-- What a row adds in the two shapes of a tilted density. -/
lemma tilt_add {T : Tilt} {θ : ℝ × ℝ} {S w : ℝ → ℝ} {η : ℝ} (e : ∀ y, T.psi θ y = w y + η * S y) (row : LineRow) : T.add θ row = lineAdd S w η row := by
  have m : ∀ p q, T.mass θ p q = ∫ y in stretch p q, exp (w y + η * S y) := fun p q => by unfold Tilt.mass; simp only [e]
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => simp only [Tilt.add, Tilt.seen, lineAdd]; rw [m, log_exp, e]
  | within p q => simp only [Tilt.add, Tilt.seen, lineAdd]; rw [m, m]

lemma tilt_oneWay [Nonempty ι] {T : Tilt} (hT : Shape T) {D : ι → LineRow} (hD : ∀ i, (D i).Legal ∧ Says (D i)) {θ : ℝ → ℝ × ℝ} (hθ : ∀ x, 0 < x → θ x ∈ Inside) {S S' w φ : ℝ → ℝ} (hS : OnScale S S' w φ)
    (e : ∀ x y, T.psi (θ x) y = w y + x * S y) (side : StrictConcaveOn ℝ (range S) φ ∨ ∀ y, S y < 0) : OneWay (fun x => T.lik D (θ x)) (Ioi 0) := by
  have all : (stretch ⊥ ⊤ : Set ℝ) = univ := eq_univ_of_forall fun y => ⟨EReal.bot_lt_coe y, EReal.coe_lt_top y⟩
  have := line_oneWay hS isOpen_Ioi (convex_Ioi 0) (fun x hx => by
    have := whole hT (hθ x hx) ⊥ ⊤
    simp only [Tilt.Finite, Set.mem_ofPred_eq, all, integrableOn_univ, e] at this; exact this) (list_rows hD) (list_ne D) side
  refine oneWay_congr (fun x _ => ?_) this
  simp only [Tilt.lik]
  rw [← sum_list]
  exact Finset.sum_congr rfl fun i _ => tilt_add (e x) (D i)

/-- **The Gamma, rate held**: on the log of the age (`gamma` of `TruncatedTilt.lean`, `u` the shape and `v` the rate) any rows in any windows leave one best shape at most. -/
theorem gamma_shape_oneWay [Nonempty ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal ∧ Says (D i)) {v : ℝ} (hv : 0 < v) : OneWay (fun u => gamma.lik D (u, v)) (Ioi 0) := by
  have sc : StrictConcaveOn ℝ univ fun y : ℝ => -(v * exp y) := by
    refine ⟨convex_univ, fun x hx y hy hne s t hs ht hst => ?_⟩
    have := strictConvexOn_exp.2 hx hy hne hs ht hst
    simp only [smul_eq_mul] at this ⊢
    have := mul_lt_mul_of_pos_left this hv
    linarith
  exact tilt_oneWay gammaShape hD (θ := fun u => (u, v)) (fun u hu => ⟨hu, hv⟩) (scale_id sc.concaveOn) (fun u y => by simp only [Tilt.psi, gamma]; ring) (Or.inl (by simpa using sc))

/-- **The Gamma, shape held at 1 or more**: any rows in any windows leave one best rate at most. -/
theorem gamma_rate_oneWay [Nonempty ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal ∧ Says (D i)) {u : ℝ} (hu : 1 ≤ u) : OneWay (fun v => gamma.lik D (u, v)) (Ioi 0) :=
  tilt_oneWay gammaShape hD (θ := fun v => (u, v)) (fun v hv => ⟨by simp only; linarith, hv⟩) (scale_exp (c := 1) (m := u - 1) one_ne_zero (by linarith))
    (fun v y => by simp only [Tilt.psi, gamma, one_mul]; ring) (Or.inr fun y => neg_neg_of_pos (exp_pos _))

lemma odds_neg (c y : ℝ) : -log (1 + exp (c * y)) < 0 := neg_neg_of_pos (log_pos (by have := exp_pos (c * y); linarith))

/-- **The Beta, the second shape held at 1 or more**: any rows in any windows leave one best first shape at most. -/
theorem beta_first_oneWay [Nonempty ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal ∧ Says (D i)) {v : ℝ} (hv : 1 ≤ v) : OneWay (fun u => TruncatedTilt.beta.lik D (u, v)) (Ioi 0) := by
  have flip : ∀ y : ℝ, log (1 + exp (-1 * y)) = log (1 + exp y) - y := fun y => by
    have : 1 + exp (-1 * y) = (1 + exp y) / exp y := by rw [neg_one_mul, exp_neg]; field_simp; ring
    rw [this, log_div (by positivity) (exp_pos y).ne', log_exp]
  refine tilt_oneWay betaShape hD (θ := fun u => (u, v)) (fun u hu => ⟨hu, by simp only; linarith⟩) (scale_odds (c := -1) (m := v - 1) (Or.inr rfl) (by linarith)) (fun u y => ?_) (Or.inr (odds_neg _))
  rw [flip]; simp only [Tilt.psi, TruncatedTilt.beta]; ring

/-- **The Beta, the first shape held at 1 or more**: any rows in any windows leave one best second shape at most. -/
theorem beta_second_oneWay [Nonempty ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal ∧ Says (D i)) {u : ℝ} (hu : 1 ≤ u) : OneWay (fun v => TruncatedTilt.beta.lik D (u, v)) (Ioi 0) := by
  refine tilt_oneWay betaShape hD (θ := fun v => (u, v)) (fun v hv => ⟨by simp only; linarith, hv⟩) (scale_odds (c := 1) (m := u - 1) (Or.inl rfl) (by linarith)) (fun v y => ?_) (Or.inr (odds_neg _))
  simp only [Tilt.psi, TruncatedTilt.beta, one_mul]; ring

/-! ## The Weibull and the Gompertz -/

/-- **The Weibull, shape held**: any rows in any windows, one of which says something, leave one best scale at most. -/
theorem weibull_oneWay {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b : ℝ} (hb : 0 < b) : OneWay (fun alpha => logLik rows alpha b) (Ioi 0) := by
  have r := hasRidge_rateLik h hs b hb
  have f : BijOn (fun alpha : ℝ => alpha ^ (-b)) (Ioi 0) (Ioi 0) := ⟨fun x hx => rpow_pos_of_pos hx _, fun x hx y hy e => by
    have := congrArg (scaleAt b) (show x ^ (-b) = y ^ (-b) from e); rwa [scaleAt_rate hx hb, scaleAt_rate hy hb] at this, fun x hx => ⟨scaleAt b x, scaleAt_pos hx, rate_scaleAt hb hx⟩⟩
  refine oneWay_congr (fun alpha ha => ?_) (oneWay_comp f (Or.inr fun x hx y _ hxy => rpow_lt_rpow_of_neg hx hxy (by linarith)) r)
  simp only [Function.comp, rateLik]; rw [scaleAt_rate ha hb]

/-- A row that says something still does on the cumulative hazards of a Gompertz. -/
lemma flat_says {row : Row} (l : row.Legal) (hs : row.Says) (b : ℝ) : (SolvedGompertzCurve.flat b row).Says := by
  obtain ⟨seen, l', r, n⟩ := row
  obtain ⟨-, -, l⟩ := l
  have up : ∀ {x : ℝ}, l' ≤ x → (x : WithTop ℝ) < r → ((ageSize l' x b : ℝ) : WithTop ℝ) < r.map fun r => ageSize l' r b := fun {x} hx hr => by
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (SolvedGompertzCurve.ageSize_less hx (WithTop.coe_lt_coe.mp hr) b)
  cases seen with
  | failedAt x => trivial
  | running x => exact ageSize_pos hs b
  | failedBy x => exact up l.1.le hs
  | failedBetween x y => exact hs.imp (fun c => ageSize_pos c b) fun c => up (l.1.trans l.2.1.le) c

/-- **The Gompertz, any shape held**, below 0, 0 or above: any rows in any windows, one of which says something, leave one best rate at most. -/
theorem gompertz_oneWay {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) (b : ℝ) : OneWay (fun k => gompLogLik rows b k) (Ioi 0) := by
  have hL := SolvedGompertzCurve.flat_rows_legal h b
  have hsay : ∃ row ∈ rows.map (SolvedGompertzCurve.flat b), row.Says := by
    obtain ⟨row, hr, hs⟩ := hs
    exact ⟨_, List.mem_map_of_mem hr, flat_says (h row hr) hs b⟩
  have r := hasRidge_rateLik hL hsay 1 (mem_Ioi.mpr one_pos)
  refine oneWay_congr (fun k hk => ?_) (oneWay_add (sumRows rows fun row => row.n * (row.exact * (b * row.aliveAt))) r)
  have hk : 0 < k := hk
  rw [SolvedGompertzCurve.gTwo_eq h b hk, SolvedGompertzCurve.gTwo_flat h, ← SolvedManyPeaksBest.inTwo_eq hL one_pos hk, div_one]; rfl

end Surpyval.CountingPeaksTable

#print axioms Surpyval.CountingPeaksTable.member_oneWay
#print axioms Surpyval.CountingPeaksTable.gamma_shape_oneWay
#print axioms Surpyval.CountingPeaksTable.gamma_rate_oneWay
#print axioms Surpyval.CountingPeaksTable.beta_first_oneWay
#print axioms Surpyval.CountingPeaksTable.beta_second_oneWay
#print axioms Surpyval.CountingPeaksTable.weibull_oneWay
#print axioms Surpyval.CountingPeaksTable.gompertz_oneWay
