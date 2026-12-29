import SurpyvalProofs.GrowthSquares
import SurpyvalProofs.GrowthInflectionWays

/-!
# Least squares: when there is a closest curve

What `docs/proofs/growth.rst` says of existence below Theorem 23: `growth_closest_iff_limits`, `growth_closest_musa`, `growth_closest_inflection`, `growth_closest_exact`, and an example of infinitely many `InflectionS` curves that fit exactly, `growth_inflection_many`.

Beside the page, what the code refuses by (`_no_best_fit.least_squares_edge`): no curve is the closest where the mean cumulative function is the same at two times and at all others (`growth_level_none` and the like), and for the power law and `CoxLewis` where it is 0 before the last time (`growth_last_none`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthSquaresExist

open GrowthMeans GrowthRates GrowthSpans GrowthOne GrowthLimits GrowthMusa GrowthInflectionModel GrowthInflectionLimits GrowthInflectionWays GrowthSquares

variable {ι : Type*} [Fintype ι] {y t : ι → ℝ} {S : Type*}

/-- No curve is closer: `F s i` is the curve of the shape `s` at the time `i`, `Sh` the shapes of the model. -/
def IsClosest (y : ι → ℝ) (Sh : Set S) (F : S → ι → ℝ) (a : ℝ) (s : S) : Prop := 0 < a ∧ s ∈ Sh ∧ ∀ a' s', 0 < a' → s' ∈ Sh → sqErr y (F s) a ≤ sqErr y (F s') a'

/-- A closest curve is a highest point of `Q`, with the scale of Theorem 23. -/
lemma closest_iff (hy : Some y) {Sh : Set S} {F : S → ι → ℝ} (hF : ∀ s ∈ Sh, ∀ i, 0 < F s i) {a : ℝ} {s : S} :
    IsClosest y Sh F a s ↔ s ∈ Sh ∧ a = (∑ i, y i * F s i) / ∑ i, F s i ^ 2 ∧ ∀ s' ∈ Sh, sqQ y (fun i => log (F s' i)) ≤ sqQ y fun i => log (F s i) := by
  constructor
  · rintro ⟨ha, hs, hb⟩
    obtain ⟨p, -, u⟩ := growth_squares hy (hF s hs)
    have e : a = (∑ i, y i * F s i) / ∑ i, F s i ^ 2 := by
      by_contra ne; exact absurd (hb _ s p hs) (not_le.2 (u a ne))
    refine ⟨hs, e, fun s' hs' => ?_⟩
    have := hb _ s' (growth_squares hy (hF s' hs')).1 hs'
    rw [e] at this
    exact (growth_squares_closer hy (hF s' hs') (hF s hs)).1 this
  · rintro ⟨hs, e, hb⟩
    refine ⟨e ▸ (growth_squares hy (hF s hs)).1, hs, fun a' s' _ hs' => ?_⟩
    rw [e]
    refine ((growth_squares_closer hy (hF s' hs') (hF s hs)).2 (hb s' hs')).trans ?_
    by_cases h : a' = (∑ i, y i * F s' i) / ∑ i, F s' i ^ 2
    · rw [h]
    · exact ((growth_squares hy (hF s' hs')).2.2 a' h).le

lemma sqQ_continuousOn (hy : Some y) {X : Type*} [TopologicalSpace X] {A : Set X} {f : X → ι → ℝ} (hf : ∀ i, ContinuousOn (fun s => f s i) A) : ContinuousOn (fun s => sqQ y (f s)) A := by
  unfold sqQ sqC sqD
  refine ContinuousOn.sub ?_ (continuousOn_const.mul ?_)
  · exact (continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (hf i).rexp).log fun s _ => (sum_pos hy _).ne'
  · exact (continuousOn_finsetSum _ fun i _ => (continuousOn_const.mul (hf i)).rexp).log fun s _ => (sq_pos hy _).ne'

/-- The curve of a model of the table with the scale 1. -/
noncomputable def curve (K : Kind) (t : ι → ℝ) (s : ℝ) (i : ι) : ℝ := ∫ u in (0:ℝ)..(t i), K.rate s u

lemma curve_pos {K : Kind} (ht : ∀ i, 0 < t i) {s : ℝ} (hs : s ∈ K.shapes) (i : ι) : 0 < curve K t s i := (growth_curve_is (ht i) (Or.inl hs)).1

/-- What growth.rst says below **Theorem 23**, for the models of the table: there is a closest curve exactly if some curve has a `Q` that is at least as high as both limits; in particular if some curve is closer than each. -/
theorem growth_closest_iff_limits (hy : Some y) (ht : ∀ i, 0 < t i) {K : Kind} {L0 L1 : EReal} (t0 : Tendsto (fun s => (sqQ y (fun i => log (curve K t s i)) : EReal)) (lowEnd K) (𝓝 L0)) (t1 : Tendsto (fun s => (sqQ y (fun i => log (curve K t s i)) : EReal)) atTop (𝓝 L1)) :
    (∃ a s, IsClosest y K.shapes (curve K t) a s) ↔ ∃ s ∈ K.shapes, L0 ≤ sqQ y (fun i => log (curve K t s i)) ∧ L1 ≤ sqQ y (fun i => log (curve K t s i)) := by
  have hc : ContinuousOn (fun s => sqQ y (fun i => log (curve K t s i))) K.shapes := sqQ_continuousOn hy fun i s hs => by
    have d := (growth_log_slopes (dm_of (K := K) (s := s) ⟨le_rfl, ht i⟩ (Or.inl hs))).1.continuousAt.continuousWithinAt (s := K.shapes)
    exact d.congr (fun r hr => (growth_curve_is (ht i) (Or.inl hr)).2) (growth_curve_is (ht i) (Or.inl hs)).2
  rw [← growth_highest_iff_limits hc (shapes_low K) (by filter_upwards [eventually_ge_atTop 1] with s hs using shapes_up hs) (shapes_ends K) t0 t1]
  constructor
  · rintro ⟨a, s, hb⟩
    obtain ⟨hs, -, top⟩ := (closest_iff hy fun s hs i => curve_pos ht hs i).1 hb
    exact ⟨s, hs, top⟩
  · rintro ⟨s, hs, top⟩
    exact ⟨_, s, (closest_iff hy fun s hs i => curve_pos ht hs i).2 ⟨hs, rfl, top⟩⟩

noncomputable def musaCurve (t : ι → ℝ) (s : ℝ) (i : ι) : ℝ := ∫ u in (0:ℝ)..(t i), musa s u

lemma musaCurve_eq (ht : ∀ i, 0 < t i) {s : ℝ} (hs : 0 < s) (i : ι) : musaCurve t s i = log (1 + s * t i) / s := by
  unfold musaCurve; rw [int_musa hs le_rfl (ht i).le, mul_zero, add_zero, div_one]

lemma musaCurve_pos (ht : ∀ i, 0 < t i) {s : ℝ} (hs : 0 < s) (i : ι) : 0 < musaCurve t s i := by
  rw [musaCurve_eq ht hs]; exact div_pos (log_pos (by linarith [mul_pos hs (ht i)])) hs

/-- The same for `MusaOkumoto`. -/
theorem growth_closest_musa (hy : Some y) (ht : ∀ i, 0 < t i) {L0 L1 : EReal} (t0 : Tendsto (fun s => (sqQ y (fun i => log (musaCurve t s i)) : EReal)) (𝓝[>] 0) (𝓝 L0)) (t1 : Tendsto (fun s => (sqQ y (fun i => log (musaCurve t s i)) : EReal)) atTop (𝓝 L1)) :
    (∃ a s, IsClosest y (Ioi 0) (musaCurve t) a s) ↔ ∃ s, 0 < s ∧ L0 ≤ sqQ y (fun i => log (musaCurve t s i)) ∧ L1 ≤ sqQ y (fun i => log (musaCurve t s i)) := by
  have hc : ContinuousOn (fun s => sqQ y (fun i => log (musaCurve t s i))) (Ioi 0) := sqQ_continuousOn hy fun i s hs => (musa_cell_cont hs le_rfl (ht i).le).continuousWithinAt.log (musaCurve_pos ht hs i).ne'
  have := growth_highest_iff_limits hc (l0 := 𝓝[>] (0:ℝ)) (l1 := atTop) self_mem_nhdsWithin (eventually_gt_atTop 0) half_ends t0 t1
  refine Iff.trans ?_ this
  constructor
  · rintro ⟨a, s, hb⟩
    obtain ⟨hs, -, top⟩ := (closest_iff hy fun s hs i => musaCurve_pos ht hs i).1 hb
    exact ⟨s, hs, top⟩
  · rintro ⟨s, hs, top⟩
    exact ⟨_, s, (closest_iff hy fun s hs i => musaCurve_pos ht hs i).2 ⟨hs, rfl, top⟩⟩

/-- The curve of an `InflectionS` with `a = 1`, as in the package. -/
noncomputable def inflCurve (t : ι → ℝ) (p : ℝ × ℝ) (i : ι) : ℝ := (1 - exp (-(p.1 * t i))) / (1 + p.2 * exp (-(p.1 * t i)))

lemma inflCurve_eq (ht : ∀ i, 0 < t i) {p : ℝ × ℝ} (hp : p ∈ Shapes) (i : ι) : inflCurve t p i = ∫ u in (0:ℝ)..(t i), infl p.1 p.2 u := by
  have d : ∀ u ∈ uIcc 0 (t i), HasDerivAt (fun t => 1 * (1 - exp (-p.1 * t)) / (1 + p.2 * exp (-p.1 * t))) (1 * infl p.1 p.2 u) u := fun u hu => by
    rw [uIcc_of_le (ht i).le] at hu; exact inflection_count hp.1 hp.2 hu.1
  have c : ContinuousOn (fun u => 1 * infl p.1 p.2 u) (uIcc 0 (t i)) := by
    have n : Continuous fun u : ℝ => p.1 * (1 + p.2) * exp (-(p.1 * u)) := by fun_prop
    have m : Continuous fun u : ℝ => (1 + p.2 * exp (-(p.1 * u))) ^ 2 := by fun_prop
    refine continuousOn_const.mul (n.continuousOn.div m.continuousOn fun u hu => ?_)
    rw [uIcc_of_le (ht i).le] at hu
    exact pow_ne_zero 2 (denom_pos hp.1 hp.2 hu.1).ne'
  have := intervalIntegral.integral_eq_sub_of_hasDerivAt d c.intervalIntegrable
  simp only [one_mul] at this
  rw [this]; simp [inflCurve]

lemma inflCurve_pos (ht : ∀ i, 0 < t i) {p : ℝ × ℝ} (hp : p ∈ Shapes) (i : ι) : 0 < inflCurve t p i :=
  div_pos (sub_pos.2 (exp_lt_one_iff.2 (neg_lt_zero.2 (mul_pos hp.1 (ht i))))) (denom_pos hp.1 hp.2 (ht i).le)

/-- What growth.rst says below **Theorem 23**, for `InflectionS`: there is a closest curve if some curve has a `Q` above the upper limit of `Q` along each of the ways of Theorem 9. -/
theorem growth_closest_inflection (hy : Some y) (ht : ∀ i, 0 < t i) {p : ℝ × ℝ} (hp : p ∈ Shapes)
    (up : ∀ u : ℕ → ℝ × ℝ, (∀ n, u n ∈ Shapes) → Way 0 u → limsup (fun n => (sqQ y (fun i => log (inflCurve t (u n) i)) : EReal)) atTop < sqQ y fun i => log (inflCurve t p i)) : ∃ a q, IsClosest y Shapes (inflCurve t) a q := by
  set F : ℝ × ℝ → ℝ := fun p => sqQ y fun i => log (inflCurve t p i) with eF
  have hc : ContinuousOn F Shapes := sqQ_continuousOn hy fun i => by
    refine ContinuousOn.log ?_ fun p hp => (inflCurve_pos ht hp i).ne'
    have n : Continuous fun p : ℝ × ℝ => 1 - exp (-(p.1 * t i)) := by fun_prop
    have m : Continuous fun p : ℝ × ℝ => 1 + p.2 * exp (-(p.1 * t i)) := by fun_prop
    exact n.continuousOn.div m.continuousOn fun p hp => (denom_pos hp.1 hp.2 (ht i).le).ne'
  suffices ∃ q ∈ Shapes, ∀ p ∈ Shapes, F p ≤ F q by
    obtain ⟨q, hq, top⟩ := this
    exact ⟨_, q, (closest_iff hy fun s hs i => inflCurve_pos ht hs i).2 ⟨hq, rfl, top⟩⟩
  obtain ⟨v, -, tv, hv⟩ := exists_seq_tendsto_sSup (S := (fun p => (F p : EReal)) '' Shapes) ⟨_, p, hp, rfl⟩ (OrderTop.bddAbove _)
  choose u hu eu using hv
  set M := sSup ((fun p => (F p : EReal)) '' Shapes)
  have tF : Tendsto (fun n => (F (u n) : EReal)) atTop (𝓝 M) := tv.congr fun n => (eu n).symm
  have leM : ∀ p ∈ Shapes, (F p : EReal) ≤ M := fun p hp => le_sSup ⟨p, hp, rfl⟩
  by_cases no : ∀ φ : ℕ → ℕ, StrictMono φ → ∀ p ∈ Shapes, ¬ Tendsto (u ∘ φ) atTop (𝓝 p)
  · obtain ⟨φ, hφ, w⟩ := growth_limits le_rfl hu no
    have := up _ (fun n => hu _) w
    have t : Tendsto (fun n => (F (u (φ n)) : EReal)) atTop (𝓝 M) := tF.comp hφ.tendsto_atTop
    have e : limsup (fun n => (F (u (φ n)) : EReal)) atTop = M := t.limsup_eq
    exact absurd ((leM p hp).trans_lt (lt_of_eq_of_lt e.symm this)) (lt_irrefl _)
  · push Not at no
    obtain ⟨φ, hφ, q, hq, t⟩ := no
    have a : Tendsto (fun n => F (u (φ n))) atTop (𝓝 (F q)) := (hc q hq).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨t, Eventually.of_forall fun n => hu _⟩)
    have a' : Tendsto (fun n => (F (u (φ n)) : EReal)) atTop (𝓝 (F q : EReal)) := EReal.tendsto_coe.2 a
    have e : M = F q := tendsto_nhds_unique (tF.comp hφ.tendsto_atTop) a'
    exact ⟨q, hq, fun p hp => by have x := leM p hp; rw [e] at x; exact EReal.coe_le_coe_iff.1 x⟩

/-- What growth.rst says below **Theorem 23**: values that some curve of the model fits exactly have a closest curve. -/
theorem growth_closest_exact {Sh : Set S} {F : S → ι → ℝ} {a : ℝ} {s : S} (ha : 0 < a) (hs : s ∈ Sh) (h : ∀ i, y i = a * F s i) : IsClosest y Sh F a s := by
  refine ⟨ha, hs, fun a' s' _ _ => ?_⟩
  have : sqErr y (F s) a = 0 := Finset.sum_eq_zero fun i _ => by rw [h i, sub_self]; simp
  rw [this]; exact Finset.sum_nonneg fun i _ => sq_nonneg _

/-- What growth.rst says below **Theorem 23**: with two times `InflectionS` can have infinitely many curves that fit exactly. Here the values are 1 and 2 at the times 1 and 2, and for every `b > 0` the curve with `ψ = e ^ b` does. -/
theorem growth_inflection_many {b : ℝ} (hb : 0 < b) : (b, exp b) ∈ Shapes ∧ ∃ a, 0 < a ∧ ∀ i : Fin 2, (![1, 2] : Fin 2 → ℝ) i = a * inflCurve ![1, 2] (b, exp b) i := by
  have q : 0 < 1 - exp (-b) := sub_pos.2 (exp_lt_one_iff.2 (neg_lt_zero.2 hb))
  refine ⟨⟨hb, by have := exp_pos b; show -1 < exp b; linarith⟩, 2 / (1 - exp (-b)), by positivity, fun i => ?_⟩
  have e1 : exp b * exp (-b) = 1 := by rw [← exp_add]; simp
  have e2 : exp (-(b * 2)) = exp (-b) * exp (-b) := by rw [← exp_add]; ring_nf
  have p := exp_pos (-b)
  fin_cases i
  · simp [inflCurve, e1]; field_simp; norm_num
  · simp only [inflCurve, Fin.mk_one, Fin.isValue, Matrix.cons_val_one, Matrix.cons_val_fin_one, e2]
    rw [show exp b * (exp (-b) * exp (-b)) = exp (-b) by rw [← mul_assoc, e1, one_mul]]
    have : 1 + exp (-b) ≠ 0 := by positivity
    field_simp; ring

/-! ## Where the code refuses: no curve is the closest -/

/-- If the curves, each over a number, tend to the values, and no curve fits them exactly, none is the closest. -/
lemma none_of_limit {Sh : Set S} {F : S → ι → ℝ} {l : Filter S} [l.NeBot] (hl : ∀ᶠ s in l, s ∈ Sh) {c : S → ℝ} (hc : ∀ᶠ s in l, 0 < c s) (t : ∀ i, Tendsto (fun s => c s * F s i) l (𝓝 (y i))) (ne : ∀ a, 0 < a → ∀ s ∈ Sh, ∃ i, y i ≠ a * F s i) :
    ¬∃ a s, IsClosest y Sh F a s := by
  rintro ⟨a, s, ha, hs, hb⟩
  obtain ⟨i, hi⟩ := ne a ha s hs
  have p : 0 < sqErr y (F s) a := Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i, Finset.mem_univ i, sq_pos_of_ne_zero (sub_ne_zero.2 hi)⟩
  have z : Tendsto (fun s' => sqErr y (F s') (c s')) l (𝓝 0) := by
    have := tendsto_finsetSum (Finset.univ : Finset ι) fun i _ => ((tendsto_const_nhds (x := y i)).sub (t i)).pow 2
    simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero] at this
    exact this
  obtain ⟨s', h1, h2, h3⟩ := ((z.eventually (gt_mem_nhds p)).and (hc.and hl)).exists
  exact absurd (hb _ s' h2 h3) (not_le.2 h1)

lemma rate_ii {K : Kind} {s l r : ℝ} (hs : s ∈ K.shapes) (hl : 0 ≤ l) (hr : l ≤ r) : IntervalIntegrable (K.rate s) volume l r := by
  by_cases hK : K = .power
  · subst hK
    have : IntervalIntegrable (fun u : ℝ => u ^ (s - 1)) volume l r := intervalIntegral.intervalIntegrable_rpow' (by have : 0 < s := hs; linarith)
    refine this.congr fun u hu => ?_
    rw [uIoc_of_le hr] at hu
    have u0 : 0 < u := hl.trans_lt hu.1
    show u ^ (s - 1) = 1 / u * exp (s * log u)
    rw [rpow_sub_one u0.ne', rpow_def_of_pos u0]; ring_nf
  · have : Continuous (K.rate s) := by
      cases K <;> first | exact absurd rfl hK | (unfold Kind.rate Kind.h Kind.z; fun_prop)
    exact this.intervalIntegrable _ _

/-- The curves rise. -/
lemma curve_rises {K : Kind} (ht : ∀ i, 0 < t i) {s : ℝ} (hs : s ∈ K.shapes) {i j : ι} (hij : t i < t j) : curve K t s i < curve K t s j := by
  have T : Times (t i) (t j) := ⟨(ht i).le, hij⟩
  have p : 0 < ∫ u in (t i)..(t j), K.rate s u := by rw [rate_span T (Or.inl hs)]; exact it_pos (Tm_ne T) (dm_of T (Or.inl hs))
  have := intervalIntegral.integral_add_adjacent_intervals (rate_ii hs le_rfl (ht i).le) (rate_ii hs (ht i).le hij.le)
  unfold curve; linarith

lemma level_ne {K : Kind} (ht : ∀ i, 0 < t i) {v : ℝ} (hv : ∀ i, y i = v) {i j : ι} (hij : t i < t j) : ∀ a, 0 < a → ∀ s ∈ K.shapes, ∃ i, y i ≠ a * curve K t s i := fun a ha s hs => by
  by_contra hn
  push Not at hn
  have h1 := hn i; have h2 := hn j
  rw [hv] at h1 h2
  have := mul_lt_mul_of_pos_left (curve_rises ht hs hij) ha
  linarith

lemma last_ne {K : Kind} (ht : ∀ i, 0 < t i) {i : ι} (hi : y i = 0) : ∀ a, 0 < a → ∀ s ∈ K.shapes, ∃ i, y i ≠ a * curve K t s i := fun a ha s hs =>
  ⟨i, by rw [hi]; exact (mul_pos ha (curve_pos ht hs i)).ne⟩

/-- **Beside growth.rst, what the code refuses by.** Where the values are the same, above 0, at every time, and two times are different, no curve of a model of the table is the closest. -/
theorem growth_level_none {K : Kind} (ht : ∀ i, 0 < t i) {v : ℝ} (v0 : 0 < v) (hv : ∀ i, y i = v) {i j : ι} (hij : t i < t j) : ¬∃ a s, IsClosest y K.shapes (curve K t) a s := by
  have ne := level_ne (K := K) ht hv hij
  -- the ratio to the curve at one time goes to 1
  have go : ∀ {l : Filter ℝ} [l.NeBot], (∀ᶠ s in l, s ∈ K.shapes) → (∀ m, Tendsto (fun s => curve K t s m / curve K t s i) l (𝓝 1)) → ¬∃ a s, IsClosest y K.shapes (curve K t) a s := fun {l} _ hl r => by
    refine none_of_limit hl (c := fun s => v / curve K t s i) (hl.mono fun s hs => div_pos v0 (curve_pos ht hs i)) (fun m => ?_) ne
    have := (r m).const_mul v
    rw [mul_one] at this; rw [hv]
    exact this.congr fun s => by ring
  have far : ∀ K : Kind, (∀ m, (span K 0 (t m)).hi = (span K 0 (t i)).hi) → ∀ m, Tendsto (fun s => curve K t s m / curve K t s i) atTop (𝓝 1) := fun K e m => by
    refine (same_top (K := K) ⟨le_rfl, ht m⟩ ⟨le_rfl, ht i⟩ (e m)).congr' ?_
    filter_upwards [eventually_ge_atTop 1] with s hs
    unfold curve
    rw [rate_span ⟨le_rfl, ht m⟩ (Or.inl (shapes_up hs)), rate_span ⟨le_rfl, ht i⟩ (Or.inl (shapes_up hs))]
  have up : ∀ᶠ s in atTop, s ∈ K.shapes := by filter_upwards [eventually_ge_atTop 1] with s hs using shapes_up hs
  cases K with
  | goel => exact go up (far _ fun m => rfl)
  | yamada => exact go up (far _ fun m => rfl)
  | rayleigh => exact go up (far _ fun m => rfl)
  | power =>
    refine go (l := 𝓝[>] 0) self_mem_nhdsWithin fun m => ?_
    have f : ∀ s : ℝ, 0 < s → ∀ m, curve .power t s m = 1 / s * exp (s * log (t m)) := fun s hs m => by
      have e : ∫ u in (0:ℝ)..(t m), Kind.power.rate s u = ∫ u in (0:ℝ)..(t m), u ^ (s - 1) := by
        refine intervalIntegral.integral_congr_ae (Eventually.of_forall fun u hu => ?_)
        rw [uIoc_of_le (ht m).le] at hu
        show 1 / u * exp (s * log u) = _
        rw [rpow_sub_one hu.1.ne', rpow_def_of_pos hu.1]; ring_nf
      unfold curve
      rw [e, integral_rpow (Or.inl (by linarith)), sub_add_cancel, zero_rpow hs.ne', sub_zero, rpow_def_of_pos (ht m)]; ring_nf
    have : Tendsto (fun s : ℝ => exp (s * log (t m) - s * log (t i))) (𝓝[>] 0) (𝓝 1) := by
      have : Continuous fun s : ℝ => exp (s * log (t m) - s * log (t i)) := by fun_prop
      have := this.tendsto 0
      simp only [zero_mul, sub_zero, exp_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with s hs
    have hs : 0 < s := hs
    rw [f s hs, f s hs, exp_sub, mul_div_mul_left _ _ (by positivity)]
  | cox =>
    refine go (l := atBot) (Eventually.of_forall fun _ => trivial) fun m => ?_
    have f : ∀ s : ℝ, s < 0 → ∀ m, curve .cox t s m = (exp (s * t m) - 1) / s := fun s hs m => by
      have : curve .cox t s m = ∫ u in (0:ℝ)..(t m), exp (s * u) := by unfold curve Kind.rate Kind.h Kind.z; simp
      rw [this, intervalIntegral.integral_comp_mul_left (fun x => exp x) hs.ne, integral_exp, mul_zero, exp_zero, smul_eq_mul, div_eq_inv_mul]
    have z : ∀ m, Tendsto (fun s : ℝ => exp (s * t m) - 1) atBot (𝓝 (0 - 1)) := fun m => (tendsto_exp_atBot.comp (tendsto_id.atBot_mul_const (ht m))).sub_const 1
    have := (z m).div (z i) (by norm_num)
    rw [div_self (by norm_num)] at this
    refine this.congr' ?_
    filter_upwards [eventually_lt_atBot 0] with s hs
    rw [f s hs, f s hs]
    show (exp (s * t m) - 1) / (exp (s * t i) - 1) = _
    rw [div_div_div_cancel_right₀ hs.ne]

/-- **Beside growth.rst, what the code refuses by.** Where the values are 0 before the last time, `v` at it, and some time is before, no curve of a power law and of a `CoxLewis` is the closest. -/
theorem growth_last_none {K : Kind} (hK : K = .power ∨ K = .cox) (ht : ∀ i, 0 < t i) {v : ℝ} (v0 : 0 < v) {j : ι} (hj : ∀ i, t i ≤ t j) (hv : ∀ i, y i = if t i = t j then v else 0) {i : ι} (hij : t i < t j) : ¬∃ a s, IsClosest y K.shapes (curve K t) a s := by
  have up : ∀ᶠ s in atTop, s ∈ K.shapes := by filter_upwards [eventually_ge_atTop 1] with s hs using shapes_up hs
  refine none_of_limit up (c := fun s => v / curve K t s j) (up.mono fun s hs => div_pos v0 (curve_pos ht hs j)) (fun m => ?_) (last_ne ht (i := i) (by rw [hv, ite_eq_right hij.ne]))
  rw [hv]
  split_ifs with hm
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [up] with s hs
    have : curve K t s m = curve K t s j := by unfold curve; rw [hm]
    rw [this, div_mul_cancel₀ _ (curve_pos ht hs j).ne']
  · have lt : t m < t j := lt_of_le_of_ne (hj m) hm
    have hi : (span K 0 (t m)).hi < (span K 0 (t j)).hi := by
      rcases hK with e | e <;> subst e
      · exact log_lt_log (ht m) lt
      · exact lt
    have := (lower_top (K := K) ⟨le_rfl, ht m⟩ ⟨le_rfl, ht j⟩ hi).const_mul v
    rw [mul_zero] at this
    refine this.congr' ?_
    filter_upwards [up] with s hs
    unfold curve
    rw [rate_span ⟨le_rfl, ht m⟩ (Or.inl hs), rate_span ⟨le_rfl, ht j⟩ (Or.inl hs)]; ring

/-- The same as `growth_level_none` for `MusaOkumoto`. -/
theorem growth_level_musa (ht : ∀ i, 0 < t i) {v : ℝ} (v0 : 0 < v) (hv : ∀ i, y i = v) {i j : ι} (hij : t i < t j) : ¬∃ a s, IsClosest y (Ioi 0) (musaCurve t) a s := by
  have rise : ∀ s, 0 < s → musaCurve t s i < musaCurve t s j := fun s hs => by
    rw [musaCurve_eq ht hs, musaCurve_eq ht hs, div_lt_div_iff_of_pos_right hs]
    exact log_lt_log (by linarith [mul_pos hs (ht i)]) (by linarith [mul_lt_mul_of_pos_left hij hs])
  refine none_of_limit (l := atTop) (eventually_gt_atTop 0) (c := fun s => v / musaCurve t s i) ((eventually_gt_atTop 0).mono fun s hs => div_pos v0 (musaCurve_pos ht hs i)) (fun m => ?_) fun a ha s hs => ?_
  · have g : ∀ m, Tendsto (fun s : ℝ => log (1 + s * t m) - log s) atTop (𝓝 (log (t m))) := fun m => by
      have : Tendsto (fun s : ℝ => log (s⁻¹ + t m)) atTop (𝓝 (log (0 + t m))) := (tendsto_inv_atTop_zero.add_const _).log (by rw [zero_add]; exact (ht m).ne')
      rw [zero_add] at this
      refine this.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with s hs
      rw [← log_div (by linarith [mul_pos hs (ht m)] : 0 < 1 + s * t m).ne' hs.ne']; congr 1; field_simp
    have top : Tendsto (fun s : ℝ => log (1 + s * t i)) atTop atTop := tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const (ht i)))
    have r := ((g m).sub (g i)).mul (tendsto_inv_atTop_zero.comp top)
    rw [mul_zero] at r
    have r2 := (r.const_add 1).const_mul v
    rw [add_zero, mul_one] at r2
    rw [hv]
    refine r2.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    have p : 0 < log (1 + s * t i) := log_pos (by linarith [mul_pos hs (ht i)])
    rw [musaCurve_eq ht hs, musaCurve_eq ht hs]
    simp only [Function.comp]
    have := hs.ne'
    field_simp; ring
  · by_contra hn
    push Not at hn
    have h1 := hn i; have h2 := hn j
    rw [hv] at h1 h2
    linarith [mul_lt_mul_of_pos_left (rise s hs) ha]

/-- The same for `InflectionS`. -/
theorem growth_level_inflection (ht : ∀ i, 0 < t i) {v : ℝ} (v0 : 0 < v) (hv : ∀ i, y i = v) {i j : ι} (hij : t i < t j) : ¬∃ a p, IsClosest y Shapes (inflCurve t) a p := by
  rintro ⟨a, p, ha, hp, hb⟩
  have rise : inflCurve t p i < inflCurve t p j := by
    have q1 := denom_pos hp.1 hp.2 (ht i).le
    have q2 := denom_pos hp.1 hp.2 (ht j).le
    unfold inflCurve
    rw [div_lt_div_iff₀ q1 q2]
    have e := exp_lt_exp.2 (show -(p.1 * t j) < -(p.1 * t i) by linarith [mul_lt_mul_of_pos_left hij hp.1])
    nlinarith [mul_pos (sub_pos.2 e) (show 0 < 1 + p.2 by linarith [hp.2])]
  obtain ⟨m, hm⟩ : ∃ m, y m ≠ a * inflCurve t p m := by
    by_contra hn
    push Not at hn
    have h1 := hn i; have h2 := hn j
    rw [hv] at h1 h2
    linarith [mul_lt_mul_of_pos_left rise ha]
  have pos : 0 < sqErr y (inflCurve t p) a := Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨m, Finset.mem_univ m, sq_pos_of_ne_zero (sub_ne_zero.2 hm)⟩
  -- the curves with `ψ = 0`
  have z : Tendsto (fun b : ℝ => sqErr y (inflCurve t (b, 0)) v) atTop (𝓝 0) := by
    have e : ∀ m, Tendsto (fun b : ℝ => v * inflCurve t (b, 0) m) atTop (𝓝 (y m)) := fun m => by
      have := ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (ht m))).const_sub 1).const_mul v
      rw [sub_zero, mul_one] at this; rw [hv]
      refine this.congr fun b => ?_
      simp [inflCurve]
    have := tendsto_finsetSum (Finset.univ : Finset ι) fun i _ => ((tendsto_const_nhds (x := y i)).sub (e i)).pow 2
    simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero] at this
    exact this
  obtain ⟨b, h1, h2⟩ := ((z.eventually (gt_mem_nhds pos)).and (eventually_gt_atTop 0)).exists
  exact absurd (hb v (b, 0) v0 ⟨h2, by norm_num⟩) (not_le.2 h1)

/-- The same as `growth_last_none` for `InflectionS`, which the code does not refuse. -/
theorem growth_last_inflection (ht : ∀ i, 0 < t i) {v : ℝ} (v0 : 0 < v) {j : ι} (hj : ∀ i, t i ≤ t j) (hv : ∀ i, y i = if t i = t j then v else 0) {i : ι} (hij : t i < t j) : ¬∃ a p, IsClosest y Shapes (inflCurve t) a p := by
  have T0 := ht j
  -- the curves with `ψ = e ^ (2 b T)`
  have sh : ∀ b : ℝ, 0 < b → (b, exp (2 * (b * t j))) ∈ Shapes := fun b hb => ⟨hb, by have := exp_pos (2 * (b * t j)); show -1 < exp (2 * (b * t j)); linarith⟩
  rintro ⟨a, p, ha, hp, hb⟩
  have pos : 0 < sqErr y (inflCurve t p) a := Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i, Finset.mem_univ i, by
    rw [hv, ite_eq_right hij.ne]; exact sq_pos_of_ne_zero (by have := mul_pos ha (inflCurve_pos ht hp i); linarith)⟩
  have z : Tendsto (fun b : ℝ => sqErr y (inflCurve t (b, exp (2 * (b * t j)))) (v / inflCurve t (b, exp (2 * (b * t j))) j)) atTop (𝓝 0) := by
    have e : ∀ m, Tendsto (fun b : ℝ => v / inflCurve t (b, exp (2 * (b * t j))) j * inflCurve t (b, exp (2 * (b * t j))) m) atTop (𝓝 (y m)) := fun m => by
      rw [hv]
      split_ifs with hm
      · refine tendsto_const_nhds.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with b hb
        have : inflCurve t (b, exp (2 * (b * t j))) m = inflCurve t (b, exp (2 * (b * t j))) j := by unfold inflCurve; rw [hm]
        rw [this, div_mul_cancel₀ _ (inflCurve_pos ht (sh b hb) j).ne']
      · have lt : t m < t j := lt_of_le_of_ne (hj m) hm
        have E : ∀ {c : ℝ}, 0 < c → Tendsto (fun b : ℝ => exp (-(b * c))) atTop (𝓝 0) := fun hc => tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hc)
        have top : Tendsto (fun b : ℝ => v * (2 * exp (-(b * (t j - t m))) / (1 - exp (-(b * t j))))) atTop (𝓝 0) := by
          have := (((E (sub_pos.2 lt)).const_mul 2).div ((E T0).const_sub 1) (by norm_num)).const_mul v
          rw [mul_zero, zero_div, mul_zero] at this
          exact this
        refine squeeze_zero' ?_ ?_ top
        · filter_upwards [eventually_gt_atTop 0] with b hb
          exact mul_nonneg (div_pos v0 (inflCurve_pos ht (sh b hb) j)).le (inflCurve_pos ht (sh b hb) m).le
        · filter_upwards [eventually_gt_atTop 0] with b hb
          have q1 : 0 < 1 - exp (-(b * t j)) := sub_pos.2 (exp_lt_one_iff.2 (neg_lt_zero.2 (mul_pos hb T0)))
          have e1 : exp (2 * (b * t j)) * exp (-(b * t j)) = exp (b * t j) := by rw [← exp_add]; ring_nf
          have e2 : exp (2 * (b * t j)) * exp (-(b * t m)) = exp (b * t j) * exp (b * (t j - t m)) := by rw [← exp_add, ← exp_add]; ring_nf
          have one : 1 ≤ exp (b * t j) := one_le_exp (mul_pos hb T0).le
          have A := exp_pos (b * t j)
          have B := exp_pos (b * (t j - t m))
          have C := exp_pos (-(b * t m))
          rw [div_mul_eq_mul_div, mul_div_assoc]
          refine mul_le_mul_of_nonneg_left ?_ v0.le
          simp only [inflCurve]
          rw [e1, e2, exp_neg (b * (t j - t m)), div_div_div_eq, div_le_div_iff₀ (by positivity) q1]
          have k : (1 - exp (-(b * t m))) * (1 + exp (b * t j)) ≤ 2 * exp (b * t j) := by nlinarith
          have l : 2 * exp (b * t j) ≤ 2 * (exp (b * (t j - t m)))⁻¹ * (1 + exp (b * t j) * exp (b * (t j - t m))) := by
            have : 2 * (exp (b * (t j - t m)))⁻¹ * (1 + exp (b * t j) * exp (b * (t j - t m))) = 2 * (exp (b * (t j - t m)))⁻¹ + 2 * exp (b * t j) := by field_simp
            rw [this]; have := inv_pos.2 B; linarith
          calc _ ≤ 2 * exp (b * t j) * (1 - exp (-(b * t j))) := mul_le_mul_of_nonneg_right k q1.le
            _ ≤ _ := (mul_le_mul_of_nonneg_right l q1.le).trans (le_of_eq (by ring))
    have := tendsto_finsetSum (Finset.univ : Finset ι) fun i _ => ((tendsto_const_nhds (x := y i)).sub (e i)).pow 2
    simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero] at this
    exact this
  obtain ⟨b, h1, h2⟩ := ((z.eventually (gt_mem_nhds pos)).and (eventually_gt_atTop 0)).exists
  exact absurd (hb _ _ (div_pos v0 (inflCurve_pos ht (sh b h2) j)) (sh b h2)) (not_le.2 h1)

#print axioms growth_last_inflection
#print axioms growth_closest_iff_limits
#print axioms growth_closest_musa
#print axioms growth_closest_inflection
#print axioms growth_closest_exact
#print axioms growth_inflection_many
#print axioms growth_level_none
#print axioms growth_last_none
#print axioms growth_level_musa
#print axioms growth_level_inflection

end Surpyval.GrowthSquaresExist
