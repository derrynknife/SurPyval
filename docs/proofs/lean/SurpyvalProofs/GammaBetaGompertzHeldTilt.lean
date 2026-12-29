import SurpyvalProofs.GammaBetaGompertzHeldFits
import SurpyvalProofs.GammaBetaGompertzHeldBeta
import SurpyvalProofs.GeneralSpread
import SurpyvalProofs.GeneralAnalytic

/-!
# One parameter held: one peak, where the free one is an exponent

Theorem 7a of `docs/proofs/gamma_beta_gompertz.rst` for a Gamma with its rate held, and a Beta with a shape held at 1 or more, any rows without late entry. The density of `y = log x` is `e^{k y} m(y)`, over its integral, with the free `k > 0` and a log-concave `m`. The log of the chance of a range of ages has the second derivative
`Var(y | range) - Var(y)`, which is not above 0.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GammaBetaGompertzHeld

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GeneralSpread

/-- `e^{k y} m(y)`. -/
noncomputable def tilt (m : ℝ → ℝ) (k y : ℝ) : ℝ := exp (k * y) * m y

/-- What is used of `m`: that of `Good` without the integrals, which are asked for at every `k > 0`. -/
structure Base (m : ℝ → ℝ) (s : Set ℝ) : Prop where
  isOpen : IsOpen s
  conn : s.OrdConnected
  pos : ∀ x ∈ s, 0 < m x
  out : ∀ x ∉ s, m x = 0
  cont : ContinuousOn m s
  meas : Measurable m
  crossed : ∀ y e w, y ≤ e → 0 ≤ w → m e * m (y - w) ≤ m y * m (e - w)
  int : ∀ k, 0 < k → Integrable (tilt m k)

variable {m : ℝ → ℝ} {s U : Set ℝ} {k : ℝ}

lemma Base.nonneg (B : Base m s) (x : ℝ) : 0 ≤ m x := by
  by_cases hx : x ∈ s
  · exact (B.pos x hx).le
  · rw [B.out x hx]

/-- The measure with the density `m` on `U`. -/
noncomputable def on (m : ℝ → ℝ) (U : Set ℝ) : Measure ℝ := (volume.restrict U).withDensity fun y => ENNReal.ofReal (m y)

lemma on_integral (B : Base m s) (f : ℝ → ℝ) (U : Set ℝ) : ∫ y, f y ∂(on m U) = ∫ y in U, f y * m y := by
  unfold on
  rw [integral_withDensity_eq_integral_toReal_smul (by have := B.meas; fun_prop) (Eventually.of_forall fun y => ENNReal.ofReal_lt_top)]
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  simp only [ENNReal.toReal_ofReal (B.nonneg y), smul_eq_mul]; ring

lemma on_integrable (B : Base m s) {f : ℝ → ℝ} : Integrable f (on m U) ↔ IntegrableOn (fun y => f y * m y) U := by
  unfold on
  rw [integrable_withDensity_iff_integrable_smul₀' (by have := B.meas; fun_prop) (Eventually.of_forall fun y => ENNReal.ofReal_lt_top)]
  refine integrable_congr (Eventually.of_forall fun y => ?_)
  simp only [ENNReal.toReal_ofReal (B.nonneg y), smul_eq_mul]; ring

lemma on_inside (B : Base m s) (hk : 0 < k) (U : Set ℝ) : k ∈ interior (integrableExpSet id (on m U)) := by
  refine mem_interior.2 ⟨Ioi 0, fun t ht => ?_, isOpen_Ioi, hk⟩
  exact (on_integrable B).2 (B.int t ht).integrableOn

lemma tilt_moments (B : Base m s) (hk : 0 < k) (n : ℕ) : Integrable fun x => x ^ n * tilt m k x := by
  have := integrable_pow_mul_exp_of_mem_interior_integrableExpSet (on_inside B hk univ) n
  have := (on_integrable B).1 this
  rw [integrableOn_univ] at this
  refine this.congr (Eventually.of_forall fun x => ?_)
  simp only [id, tilt]; ring

lemma tilt_good (B : Base m s) (hk : 0 < k) : Good (tilt m k) s where
  isOpen := B.isOpen
  conn := B.conn
  pos := fun x hx => mul_pos (exp_pos _) (B.pos x hx)
  out := fun x hx => by unfold tilt; rw [B.out x hx, mul_zero]
  cont := by have := B.cont; unfold tilt; fun_prop
  crossed := fun y e w hy hw => by
    have h := B.crossed y e w hy hw
    have e1 : tilt m k e * tilt m k (y - w) = exp (k * (e + y - w)) * (m e * m (y - w)) := by
      unfold tilt; rw [show k * (e + y - w) = k * e + k * (y - w) by ring, exp_add]; ring
    have e2 : tilt m k y * tilt m k (e - w) = exp (k * (e + y - w)) * (m y * m (e - w)) := by
      unfold tilt; rw [show k * (e + y - w) = k * y + k * (e - w) by ring, exp_add]; ring
    rw [e1, e2]; exact mul_le_mul_of_nonneg_left h (exp_pos _).le
  zero := B.int k hk
  one := by simpa using tilt_moments B hk 1
  two := tilt_moments B hk 2

/-- The log of the mass of `U`. -/
noncomputable def logMass (m : ℝ → ℝ) (U : Set ℝ) (k : ℝ) : ℝ := log (∫ y in U, tilt m k y)

lemma logMass_cgf (B : Base m s) (U : Set ℝ) : logMass m U = cgf id (on m U) := by
  funext k; unfold logMass cgf mgf
  rw [on_integral B]; rfl

/-- It is analytic, and its second derivative is the variance given `U`. -/
lemma logMass_two (B : Base m s) (hU : MeasurableSet U) (hk : 0 < k) : AnalyticAt ℝ (logMass m U) k ∧ iteratedDeriv 2 (logMass m U) k = GeneralSpread.spread (U.indicator (tilt m k)) ∧ 0 ≤ iteratedDeriv 2 (logMass m U) k := by
  have hi := on_inside B hk U
  rw [logMass_cgf B]
  refine ⟨analyticAt_cgf hi, ?_, ?_⟩
  · rw [iteratedDeriv_two_cgf hi, deriv_cgf hi]
    have e : ∀ g : ℝ → ℝ, ∫ x, g x * U.indicator (tilt m k) x = ∫ x, g x * exp (k * x) ∂(on m U) := fun g => by
      rw [on_integral B, ← integral_indicator hU]
      exact integral_congr_ae (Eventually.of_forall fun x => by simp only [indicator, tilt]; split_ifs <;> ring)
    have e0 := e fun _ => 1
    simp only [one_mul] at e0
    unfold GeneralSpread.spread mgf
    rw [e (fun x => x ^ 2), e (fun x => x), e0]; rfl
  · rw [iteratedDeriv_two_cgf_eq_integral hi]
    exact div_nonneg (integral_nonneg fun x => mul_nonneg (sq_nonneg _) (exp_pos _).le) mgf_nonneg

/-- The log of the chance of `U`, if cutting to `U` does not make the variance higher: concave and analytic. -/
lemma chance_concave (B : Base m s) (hU : MeasurableSet U) (less : ∀ k, 0 < k → GeneralSpread.spread (U.indicator (tilt m k)) ≤ GeneralSpread.spread (tilt m k)) :
    AnalyticOnNhd ℝ (fun k => logMass m U k - logMass m univ k) (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) fun k => logMass m U k - logMass m univ k := by
  have an : AnalyticOnNhd ℝ (fun k => logMass m U k - logMass m univ k) (Ioi 0) := fun k hk => (logMass_two B hU hk).1.sub (logMass_two B MeasurableSet.univ hk).1
  refine ⟨an, concaveOn_of_deriv2_nonpos' (convex_Ioi 0) ?_ ?_ fun k hk => ?_⟩
  · exact fun k hk => (an k hk).differentiableAt.differentiableWithinAt
  · exact fun k hk => (an k hk).deriv.differentiableAt.differentiableWithinAt
  · obtain ⟨a1, a2, -⟩ := logMass_two B hU hk
    obtain ⟨b1, b2, -⟩ := logMass_two B MeasurableSet.univ hk
    rw [← iteratedDeriv_eq_iterate, iteratedDeriv_fun_sub a1.contDiffAt b1.contDiffAt, a2, b2, indicator_univ]
    linarith [less k hk]

/-- The log of the density at `y`: concave and analytic. -/
lemma point_concave (B : Base m s) (y c : ℝ) : AnalyticOnNhd ℝ (fun k => c + k * y - logMass m univ k) (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) fun k => c + k * y - logMass m univ k := by
  have an : AnalyticOnNhd ℝ (fun k => c + k * y - logMass m univ k) (Ioi 0) := fun k hk => (by fun_prop : AnalyticAt ℝ (fun k => c + k * y) k).sub (logMass_two B MeasurableSet.univ hk).1
  have conv : ConvexOn ℝ (Ioi 0) (logMass m univ) := by
    refine convexOn_of_deriv2_nonneg' (convex_Ioi 0) (fun k hk => (logMass_two B MeasurableSet.univ hk).1.differentiableAt.differentiableWithinAt) (fun k hk => (logMass_two B MeasurableSet.univ hk).1.deriv.differentiableAt.differentiableWithinAt) fun k hk => ?_
    rw [← iteratedDeriv_eq_iterate]; exact (logMass_two B MeasurableSet.univ hk).2.2
  refine ⟨an, ConcaveOn.sub ⟨convex_Ioi 0, fun x _ z _ α β _ _ hab => ?_⟩ conv⟩
  change α * (c + x * y) + β * (c + z * y) ≤ c + (α * x + β * z) * y
  refine le_of_eq ?_
  linear_combination c * hab

/-! ## The rows -/

/-- Cutting the law to `U` does not make its variance higher, and leaves something. -/
structure Less (m : ℝ → ℝ) (U : Set ℝ) : Prop where
  meas : MeasurableSet U
  spread : ∀ k, 0 < k → GeneralSpread.spread (U.indicator (tilt m k)) ≤ GeneralSpread.spread (tilt m k)
  mass : ∀ k, 0 < k → 0 < ∫ z in U, tilt m k z

/-- A family whose law of `y(x)` has the density `e^{k y} m(y)` over its integral, for the ages `A`. The unit outlives `x` when `y` is in `T x`, which is what is above, or below, `y(x)`. -/
structure Tilts (m : ℝ → ℝ) (s A : Set ℝ) (y c : ℝ → ℝ) (T : ℝ → Set ℝ) (d S : ℝ → ℝ → ℝ) : Prop where
  base : Base m s
  ne : s.Nonempty
  into : ∀ x ∈ A, y x ∈ s
  runs : ∀ x ∈ A, Less m (T x)
  fails : ∀ x ∈ A, Less m (T x)ᶜ
  between : ∀ x ∈ A, ∀ x' ∈ A, x < x' → T x' ⊆ T x ∧ Less m (T x \ T x')
  c0 : ∀ x ∈ A, 0 < c x
  start : ∀ k, 0 < k → S k 0 = 1
  gone : ∀ k, 0 < k → ∀ x ∉ A, 0 < x → S k x = 0
  surv : ∀ k, 0 < k → ∀ x ∈ A, S k x = (∫ z in T x, tilt m k z) / ∫ z, tilt m k z
  dens : ∀ k, 0 < k → ∀ x ∈ A, d k x = c x * (tilt m k (y x) / ∫ z, tilt m k z)

variable {A : Set ℝ} {y c : ℝ → ℝ} {T : ℝ → Set ℝ} {d S : ℝ → ℝ → ℝ}

lemma mass_pos (B : Base m s) (hk : 0 < k) {T : Set ℝ} {p q : ℝ} (hpq : p < q) (hT : Ioo p q ⊆ T) (hs : Ioo p q ⊆ s) : 0 < ∫ z in T, tilt m k z := by
  have t0 : ∀ z, 0 ≤ tilt m k z := fun z => mul_nonneg (exp_pos _).le (B.nonneg z)
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall t0) (B.int k hk).integrableOn]
  refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo p q) fun z hz => ⟨(mul_pos (exp_pos _) (B.pos z (hs hz))).ne', hT hz⟩)
  simpa using hpq

lemma near (B : Base m s) {z : ℝ} (hz : z ∈ s) : ∃ ε > 0, Ioo (z - ε) (z + ε) ⊆ s := by
  obtain ⟨ε, hε, n⟩ := Metric.isOpen_iff.1 B.isOpen z hz
  exact ⟨ε, hε, fun x hx => n (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hx.1, hx.2])⟩

lemma spread_ae (q : ℝ → ℝ) {U V : Set ℝ} (hU : MeasurableSet U) (hV : MeasurableSet V) (e : U =ᵐ[volume] V) : GeneralSpread.spread (U.indicator q) = GeneralSpread.spread (V.indicator q) := by
  have k : ∀ g : ℝ → ℝ, ∫ x, g x * U.indicator q x = ∫ x, g x * V.indicator q x := fun g => by
    have a : ∀ {W : Set ℝ}, MeasurableSet W → ∫ x, g x * W.indicator q x = ∫ x in W, g x * q x := fun hW => by
      rw [← integral_indicator hW]; exact integral_congr_ae (Eventually.of_forall fun x => by simp only [indicator]; split_ifs <;> simp)
    rw [a hU, a hV]; exact setIntegral_congr_set e
  have k0 := k fun _ => 1
  simp only [one_mul] at k0
  unfold GeneralSpread.spread; rw [k (fun x => x ^ 2), k (fun x => x), k0]

/-- What is above, below or between places inside is such a cut, with or without its ends. -/
lemma less_cuts (B : Base m s) : (∀ p ∈ s, Less m (Ioi p) ∧ Less m (Iic p) ∧ Less m (Iio p) ∧ Less m (Ici p)) ∧ ∀ p ∈ s, ∀ q ∈ s, p < q → Less m (Ioc p q) ∧ Less m (Ico p q) := by
  have cuts := fun k (hk : 0 < k) => cut_spread (tilt_good B hk)
  have more : ∀ {U V : Set ℝ}, MeasurableSet V → V =ᵐ[volume] U → Less m U → Less m V := fun hV e h =>
    ⟨hV, fun k hk => by rw [spread_ae _ hV h.meas e]; exact h.spread k hk, fun k hk => by rw [setIntegral_congr_set e]; exact h.mass k hk⟩
  have a : ∀ p ∈ s, Less m (Ioi p) := fun p hp => by
    obtain ⟨ε, he, n⟩ := near B hp
    exact ⟨measurableSet_Ioi, fun k hk => (cuts k hk).2.1 p hp, fun k hk => mass_pos B hk (by linarith : p < p + ε) (fun z hz => hz.1) fun z hz => n ⟨by linarith [hz.1], hz.2⟩⟩
  have b : ∀ p ∈ s, Less m (Iio p) := fun p hp => by
    obtain ⟨ε, he, n⟩ := near B hp
    exact ⟨measurableSet_Iio, fun k hk => (cuts k hk).1 p hp, fun k hk => mass_pos B hk (by linarith : p - ε < p) (fun z hz => hz.2) fun z hz => n ⟨hz.1, by linarith [hz.2]⟩⟩
  have c : ∀ p ∈ s, ∀ q ∈ s, p < q → Less m (Ioo p q) := fun p hp q hq h =>
    ⟨measurableSet_Ioo, fun k hk => by have := (cuts k hk).2.2 p hp q hq h; rwa [indicator_indicator, Ioi_inter_Iio] at this, fun k hk => mass_pos B hk h Subset.rfl fun z hz => B.conn.out hp hq ⟨hz.1.le, hz.2.le⟩⟩
  exact ⟨fun p hp => ⟨a p hp, more measurableSet_Iic Iio_ae_eq_Iic.symm (b p hp), b p hp, more measurableSet_Ici Ioi_ae_eq_Ici.symm (a p hp)⟩,
    fun p hp q hq h => ⟨more measurableSet_Ioc Ioo_ae_eq_Ioc.symm (c p hp q hq h), more measurableSet_Ico Ioo_ae_eq_Ico.symm (c p hp q hq h)⟩⟩

/-- Each row's term is concave and analytic in the exponent. -/
lemma tilts_row (F : Tilts m s A y c T d S) (A0 : ∀ x ∈ A, 0 < x) {row : Row} (h : InAges A row) :
    AnalyticOnNhd ℝ (fun k => log (lawSeen (d k) (S k) row)) (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) fun k => log (lawSeen (d k) (S k) row) := by
  have B := F.base
  obtain ⟨z₀, hz₀⟩ := F.ne
  obtain ⟨ε₀, e0, n0⟩ := near B hz₀
  have whole : ∀ k, 0 < k → 0 < ∫ z, tilt m k z := fun k hk => by
    have := mass_pos B hk (T := univ) (by linarith : z₀ - ε₀ < z₀ + ε₀) (subset_univ _) n0
    rwa [setIntegral_univ] at this
  -- from a formula on `k > 0`
  have move : ∀ {f g : ℝ → ℝ}, (∀ k, 0 < k → f k = g k) → (AnalyticOnNhd ℝ f (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) f) → AnalyticOnNhd ℝ g (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) g := fun {f g} e h =>
    ⟨fun k hk => (h.1 k hk).congr (by filter_upwards [isOpen_Ioi.mem_nhds hk] with t ht using e t ht), h.2.congr fun k hk => e k hk⟩
  have quot : ∀ {U : Set ℝ}, Less m U → ∀ k, 0 < k → logMass m U k - logMass m univ k = log ((∫ z in U, tilt m k z) / ∫ z, tilt m k z) := fun hU k hk => by
    unfold logMass; rw [setIntegral_univ, log_div (hU.mass k hk).ne' (whole k hk).ne']
  have split : ∀ k, 0 < k → ∀ x ∈ A, 1 - S k x = (∫ z in (T x)ᶜ, tilt m k z) / ∫ z, tilt m k z := fun k hk x hx => by
    have e := integral_add_compl (F.runs x hx).meas (B.int k hk)
    rw [F.surv k hk x hx, eq_div_iff (whole k hk).ne', sub_mul, one_mul, div_mul_cancel₀ _ (whole k hk).ne', ← e]; ring
  have runs : ∀ x ∈ A, AnalyticOnNhd ℝ (fun k => log (S k x)) (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) fun k => log (S k x) := fun x hx =>
    move (fun k hk => by rw [quot (F.runs x hx) k hk, F.surv k hk x hx]) (chance_concave B (F.runs x hx).meas (F.runs x hx).spread)
  have falls : ∀ x ∈ A, AnalyticOnNhd ℝ (fun k => log (1 - S k x)) (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) fun k => log (1 - S k x) := fun x hx =>
    move (fun k hk => by rw [quot (F.fails x hx) k hk, split k hk x hx]) (chance_concave B (F.fails x hx).meas (F.fails x hx).spread)
  have level : AnalyticOnNhd ℝ (fun _ : ℝ => (0 : ℝ)) (Ioi 0) ∧ ConcaveOn ℝ (Ioi (0 : ℝ)) fun _ => (0 : ℝ) := ⟨analyticOnNhd_const, concaveOn_const 0 (convex_Ioi 0)⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hs⟩ := h
  cases seen with
  | failedAt x =>
    have hx : x ∈ A := hs
    have mp := B.pos _ (F.into x hx)
    refine move (fun k hk => ?_) (point_concave B (y x) (log (c x) + log (m (y x))))
    change _ = log (d k x)
    have tp : 0 < tilt m k (y x) := mul_pos (exp_pos _) mp
    have lt : log (tilt m k (y x)) = k * y x + log (m (y x)) := by unfold tilt; rw [log_mul (exp_pos _).ne' mp.ne', log_exp]
    rw [F.dens k hk x hx, log_mul (F.c0 x hx).ne' (div_pos tp (whole k hk)).ne', log_div tp.ne' (whole k hk).ne', lt]
    unfold logMass; rw [setIntegral_univ]; ring
  | running x => exact runs x hs
  | failedBy x =>
    by_cases hx : x ∈ A
    · exact move (fun k hk => by change _ = log (S k 0 - S k x); rw [F.start k hk]) (falls x hx)
    · exact move (fun k hk => by change _ = log (S k 0 - S k x); rw [F.start k hk, F.gone k hk x hx hl.1, sub_zero, log_one]) level
  | failedBetween a b =>
    have b0 : 0 < b := lt_of_le_of_lt hl.1 hl.2.1
    have hab : a < b := hl.2.1
    rcases hs with ha | ha
    · subst ha
      by_cases hb : b ∈ A
      · exact move (fun k hk => by change _ = log (S k 0 - S k b); rw [F.start k hk]) (falls b hb)
      · exact move (fun k hk => by change _ = log (S k 0 - S k b); rw [F.start k hk, F.gone k hk b hb b0, sub_zero, log_one]) level
    · by_cases hb : b ∈ A
      · obtain ⟨sub, less⟩ := F.between a ha b hb hab
        refine move (fun k hk => ?_) (chance_concave B less.meas less.spread)
        rw [quot less k hk]
        change _ = log (S k a - S k b)
        rw [F.surv k hk a ha, F.surv k hk b hb, ← sub_div, ← setIntegral_sdiff (F.runs b hb).meas (B.int k hk).integrableOn sub]
      · exact move (fun k hk => by change _ = log (S k a - S k b); rw [F.gone k hk b hb b0, sub_zero]) (runs a ha)

/-- **For Theorem 7a** of gamma_beta_gompertz.rst: where the log-likelihood falls without limit as the exponent grows, an exponent at which its slope is zero is the best, and every other is lower. -/
theorem tilts_one_peak (F : Tilts m s A y c T d S) (A0 : ∀ x ∈ A, 0 < x) {rows : List Row} (h : ∀ row ∈ rows, InAges A row) (falls : Tendsto (fun k => lawLogLik (d k) (S k) rows) atTop atBot) {k : ℝ} (hk : 0 < k)
    (flat : HasDerivAt (fun k => lawLogLik (d k) (S k) rows) 0 k) {k' : ℝ} (hk' : 0 < k') (hne : k' ≠ k) : lawLogLik (d k') (S k') rows < lawLogLik (d k) (S k) rows := by
  have e : ∀ k, 0 < k → (rows.map fun row => row.n * log (lawSeen (d k) (S k) row)).sum = lawLogLik (d k) (S k) rows := fun k hk => (lawLogLik_whole (fun row hr => (h row hr).1) (F.start k hk)).symm
  have both : ∀ R : List Row, (∀ row ∈ R, InAges A row) → AnalyticOnNhd ℝ (fun k => (R.map fun row => row.n * log (lawSeen (d k) (S k) row)).sum) (Ioi 0) ∧ ConcaveOn ℝ (Ioi 0) fun k => (R.map fun row => row.n * log (lawSeen (d k) (S k) row)).sum := fun R => by
    induction R with
    | nil => intro _; simp only [List.map_nil, List.sum_nil]; exact ⟨analyticOnNhd_const, concaveOn_const 0 (convex_Ioi 0)⟩
    | cons row R ih =>
      intro hR
      obtain ⟨a1, a2⟩ := tilts_row F A0 (hR row (by simp))
      obtain ⟨b1, b2⟩ := ih fun q hq => hR q (by simp [hq])
      simp only [List.map_cons, List.sum_cons]
      exact ⟨(analyticOnNhd_const.mul a1).add b1, (a2.smul (hR row (by simp)).1.1.1.le).add b2⟩
  obtain ⟨an, conc⟩ := both rows h
  have an' : AnalyticOnNhd ℝ (fun k => lawLogLik (d k) (S k) rows) (Ioi 0) := fun k hk => (an k hk).congr (by filter_upwards [isOpen_Ioi.mem_nhds hk] with t ht using e t ht)
  have conc' : ConcaveOn ℝ (Ioi 0) fun k => lawLogLik (d k) (S k) rows := conc.congr fun k hk => e k hk
  have key := GeneralAnalytic.flat_one an' conc' falls hk flat hk' hne
  exact key

/-! ## The Gamma with its rate held -/

variable {rows : List Row}

/-- What the change `x = e^u / r` does. -/
lemma exp_change {f g : ℝ → ℝ} {r : ℝ} (hr : 0 < r) (e : ∀ u, exp u / r * f (exp u / r) = g u) (V : Set ℝ) (hV : MeasurableSet V) : (IntegrableOn f ((fun u => exp u / r) '' V) ↔ IntegrableOn g V) ∧ ∫ x in (fun u => exp u / r) '' V, f x = ∫ u in V, g u := by
  have d : ∀ u ∈ V, HasDerivWithinAt (fun u => exp u / r) (exp u / r) V u := fun u _ => ((hasDerivAt_exp u).div_const r).hasDerivWithinAt
  have inj : InjOn (fun u => exp u / r) V := fun u _ v _ h => exp_injective ((div_left_inj₀ hr.ne').1 h)
  have k : ∀ u, |exp u / r| • f (exp u / r) = g u := fun u => by rw [abs_of_pos (by positivity), smul_eq_mul, e]
  have a := integrableOn_image_iff_integrableOn_abs_deriv_smul hV d inj f
  have b := integral_image_eq_integral_abs_deriv_smul hV d inj f
  simp only [k] at a b
  exact ⟨a, b⟩

lemma image_above {r x : ℝ} (hr : 0 < r) (hx : 0 < x) : (fun u => exp u / r) '' Ioi (log (r * x)) = Ioi x := by
  ext z; simp only [mem_image, mem_Ioi]; constructor
  · rintro ⟨u, hu, rfl⟩
    rw [log_lt_iff_lt_exp (by positivity)] at hu
    rw [lt_div_iff₀ hr]; linarith
  · intro hz
    have z0 := hx.trans hz
    exact ⟨log (r * z), log_lt_log (by positivity) (mul_lt_mul_of_pos_left hz hr), by rw [exp_log (by positivity)]; field_simp⟩

lemma image_whole {r : ℝ} (hr : 0 < r) : (fun u => exp u / r) '' univ = Ioi 0 := by
  ext z; simp only [image_univ, mem_range, mem_Ioi]; constructor
  · rintro ⟨u, rfl⟩; positivity
  · intro hz; exact ⟨log (r * z), by rw [exp_log (by positivity)]; field_simp⟩

/-- `m` for the Gamma: `e^{-e^y}`. -/
lemma gamma_base : Base (fun y => exp (-exp y)) univ where
  isOpen := isOpen_univ
  conn := ordConnected_univ
  pos := fun x _ => exp_pos _
  out := fun x hx => absurd (mem_univ x) hx
  cont := by fun_prop
  meas := by fun_prop
  crossed := fun y e w hy hw => by
    rw [← exp_add, ← exp_add]
    refine exp_le_exp.2 ?_
    have a : exp y ≤ exp e := exp_le_exp.2 hy
    have b : exp (-w) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have e1 : exp (y - w) = exp y * exp (-w) := by rw [← exp_add]; rfl
    have e2 : exp (e - w) = exp e * exp (-w) := by rw [← exp_add]; rfl
    rw [e1, e2]; nlinarith
  int := fun k hk => by
    have h := (exp_change (f := gammaDens k 1) (g := fun u => tilt (fun y => exp (-exp y)) k u / Gamma k) one_pos (fun u => by
      unfold gammaDens tilt; rw [div_one, one_rpow, one_mul, one_mul, ← exp_mul, show u * (k - 1) = k * u - u by ring, exp_sub]; field_simp) univ MeasurableSet.univ).1
    rw [image_whole one_pos, integrableOn_univ] at h
    have := (h.1 (integrable_gammaDens hk one_pos)).mul_const (Gamma k)
    exact this.congr (Eventually.of_forall fun u => div_mul_cancel₀ _ (Gamma_pos_of_pos hk).ne')

lemma gamma_change {k r : ℝ} (hr : 0 < r) (u : ℝ) : exp u / r * gammaDens k r (exp u / r) = tilt (fun y => exp (-exp y)) k u / Gamma k := by
  unfold gammaDens tilt
  have : (exp u / r) ^ (k - 1) = exp (k * u - u) / (r ^ k / r) := by
    rw [div_rpow (exp_pos u).le hr.le, ← exp_mul, rpow_sub_one hr.ne', show u * (k - 1) = k * u - u by ring]
  rw [this, exp_sub, mul_div_cancel₀ _ hr.ne']
  have := rpow_pos_of_pos hr k
  field_simp

lemma gamma_tilts {r : ℝ} (hr : 0 < r) : Tilts (fun y => exp (-exp y)) univ (Ioi 0) (fun x => log (r * x)) (fun x => x⁻¹) (fun x => Ioi (log (r * x))) (fun k => gammaDens k r) (fun k => gammaSurv k r) := by
  have cuts := less_cuts gamma_base
  have whole : ∀ k, 0 < k → ∫ z, tilt (fun y => exp (-exp y)) k z = Gamma k := fun k hk => by
    have h := (exp_change hr (gamma_change (k := k) hr) univ MeasurableSet.univ).2
    rw [image_whole hr, setIntegral_univ, integral_div] at h
    have t : ∫ x in Ioi 0, gammaDens k r x = 1 := gammaSurv_zero hk hr
    rw [t, eq_div_iff (Gamma_pos_of_pos hk).ne'] at h; linarith
  exact {
    base := gamma_base
    ne := univ_nonempty
    into := fun x _ => mem_univ _
    runs := fun x _ => (cuts.1 _ (mem_univ _)).1
    fails := fun x _ => by rw [compl_Ioi]; exact (cuts.1 _ (mem_univ _)).2.1
    between := fun x hx x' _ h => by
      have hx : 0 < x := hx
      have lt : log (r * x) < log (r * x') := log_lt_log (by positivity) (mul_lt_mul_of_pos_left h hr)
      refine ⟨Ioi_subset_Ioi lt.le, ?_⟩
      have e : Ioi (log (r * x)) \ Ioi (log (r * x')) = Ioc (log (r * x)) (log (r * x')) := by ext z; simp [not_lt]
      rw [e]; exact (cuts.2 _ (mem_univ _) _ (mem_univ _) lt).1
    c0 := fun x hx => inv_pos.2 hx
    start := fun k hk => gammaSurv_zero hk hr
    gone := fun k _ x hx h => absurd h hx
    surv := fun k hk x hx => by
      have h := (exp_change hr (gamma_change (k := k) hr) (Ioi (log (r * x))) measurableSet_Ioi).2
      rw [image_above hr hx, integral_div] at h
      rw [whole k hk]; exact h
    dens := fun k hk x hx => by
      have hx : 0 < x := hx
      have h := gamma_change (k := k) hr (log (r * x))
      rw [exp_log (by positivity), mul_div_cancel_left₀ _ hr.ne'] at h
      rw [whole k hk, ← h]; field_simp }

/-- **Theorem 7a** of gamma_beta_gompertz.rst for the Gamma with its rate held, any rows without late entry, some unit known to have failed (as where there is a best answer): a shape at which the slope of the log-likelihood is zero is the best, and every other is lower. -/
theorem gamma_rate_held_one {r : ℝ} (hr : 0 < r) (h : ∀ row ∈ rows, row.Plain) (some : ∃ row ∈ rows, FailedIn (Ioi 0) row) {k : ℝ} (hk : 0 < k) (flat : HasDerivAt (fun k => gammaLogLik rows k r) 0 k) {k' : ℝ} (hk' : 0 < k') (hne : k' ≠ k) :
    gammaLogLik rows k' r < gammaLogLik rows k r := by
  refine tilts_one_peak (gamma_tilts hr) (fun x hx => hx) (inAges_all h) ?_ hk flat hk' hne
  have F := gamma_rate_sweep hr
  obtain ⟨B, hB, fB⟩ := some
  have t := (sum_falls F (inAges_all h) ⟨B, hB, (row_term F (inAges_all h B hB)).2.2.2 fB⟩).comp (tendsto_neg_atTop_atBot.comp tendsto_log_atTop)
  refine t.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with k hk
  simp only [Function.comp, neg_neg, exp_log hk]
  exact (lawLogLik_whole h (gammaSurv_zero hk hr)).symm

end Surpyval.GammaBetaGompertzHeld

#print axioms Surpyval.GammaBetaGompertzHeld.tilts_one_peak
#print axioms Surpyval.GammaBetaGompertzHeld.gamma_rate_held_one
