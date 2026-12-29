import SurpyvalProofs.TruncatedTiltLimits

/-!
# The Gamma, the Beta and the InverseGaussian, seen through windows

**Theorem 13 (a) and Theorem 14 (a) and (b)** of `docs/proofs/truncated.rst`.

* `gamma_beta_limits`: Theorems 1 and 2 for the Gamma and the Beta, with their own laws that fall and rise;
* `gamma_beta_one_time`, `gamma_beta_touch`, `gamma_beta_flat`, `gamma_beta_four_things`, `gamma_beta_known_unwindowed`, `gamma_beta_known_from_start`, `gamma_beta_known_to_end`: Theorems 3, 4, 4a and 5 and the corollaries for them;
* `inverse_limits`, `inverse_one_time`, `inverse_touch`: Theorem 14 (a) and (b).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedOther

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedGoesOut
  TruncatedLimitsWhole TruncatedEnough TruncatedFour TruncatedTiltEdges TruncatedTiltCorner TruncatedTiltLimits TruncatedOneTime

/-! ## The integrals are finite where they are said to be -/

/-- A density under a falling exponential. -/
lemma finite_under_fall (T : TruncatedTilt.Tilt) {θ : ℝ × ℝ} {K c l : ℝ} (hc : 0 < c) (h : ∀ y, l ≤ y → T.psi θ y ≤ K - c * y) : θ ∈ T.Finite l ⊤ := by
  have e : stretch l ⊤ = Ioi l := by ext y; exact ⟨fun h => EReal.coe_lt_coe_iff.mp h.1, fun h => ⟨EReal.coe_lt_coe_iff.mpr h, EReal.coe_lt_top y⟩⟩
  unfold Tilt.Finite
  rw [mem_ofPred_eq, e]
  refine Integrable.mono' ((integrableOn_exp_mul_Ioi (a := -c) (by linarith) l).const_mul (exp K)) (continuous_exp.comp (T.cont_psi θ)).aestronglyMeasurable ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
  rw [norm_eq_abs, abs_exp, ← exp_add, exp_le_exp]
  have := h y (le_of_lt hy); linarith

lemma finite_under_rise (T : TruncatedTilt.Tilt) {θ : ℝ × ℝ} {K c r : ℝ} (hc : 0 < c) (h : ∀ y, y ≤ r → T.psi θ y ≤ K + c * y) : θ ∈ T.Finite ⊥ r := by
  have e : stretch ⊥ r = Iio r := by ext y; exact ⟨fun h => EReal.coe_lt_coe_iff.mp h.2, fun h => ⟨EReal.bot_lt_coe y, EReal.coe_lt_coe_iff.mpr h⟩⟩
  unfold Tilt.Finite
  rw [mem_ofPred_eq, e]
  refine Integrable.mono' (((integrableOn_exp_mul_Iic (a := c) hc r).mono_set Iio_subset_Iic_self).const_mul (exp K)) (continuous_exp.comp (T.cont_psi θ)).aestronglyMeasurable ?_
  filter_upwards [ae_restrict_mem measurableSet_Iio] with y hy
  rw [norm_eq_abs, abs_exp, ← exp_add, exp_le_exp]
  have := h y (le_of_lt hy); linarith

/-- A line is under an exponential, but for a constant. -/
lemma line_under_exp {k v : ℝ} (hk : 0 ≤ k) (hv : 0 < v) (y : ℝ) : k * y - v * exp y ≤ k ^ 2 / (2 * v) := by
  have e := exp_pos y
  rcases le_total y 0 with hy | hy
  · have : k * y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hk hy
    have : 0 ≤ k ^ 2 / (2 * v) := by positivity
    nlinarith
  · have h1 := quadratic_le_exp_of_nonneg hy
    have h2 : k * y - v * (y ^ 2 / 2) ≤ k ^ 2 / (2 * v) := by
      rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg (k - v * y)]
    nlinarith

/-! ## The three families -/

noncomputable def gammaShape : Shape gamma where
  A' _ := 1
  C' y := exp y
  w' := 0
  derivA := hasDerivAt_id
  derivC := hasDerivAt_exp
  line y := by simp [gamma]
  posA _ := one_pos
  posC := exp_pos
  fallsA := antitone_const
  risesC := exp_monotone
  strict := .inr exp_strictMono
  contA' := continuous_const
  contC' := continuous_exp
  notRising := le_rfl
  finiteR θ h1 h2 l := by
    refine finite_under_fall gamma (K := (θ.1 + 1) ^ 2 / (2 * θ.2)) one_pos fun y _ => ?_
    have := line_under_exp (show 0 ≤ θ.1 + 1 by linarith) h2 y
    simp only [Tilt.psi, gamma]; linarith
  finiteL θ h1 h2 r := by
    refine finite_under_rise gamma (K := 0) h1 fun y _ => ?_
    have := mul_nonneg h2 (exp_pos y).le
    simp only [Tilt.psi, gamma]; linarith
  finiteR' h := absurd h (lt_irrefl _)

lemma log_one_exp (y : ℝ) : 0 ≤ log (1 + exp y) ∧ y ≤ log (1 + exp y) := by
  have e := exp_pos y
  refine ⟨log_nonneg (by linarith), ?_⟩
  rw [le_log_iff_exp_le (by linarith)]; linarith

lemma deriv_log_one_exp (y : ℝ) : HasDerivAt (fun y => log (1 + exp y)) (exp y / (1 + exp y)) y :=
  ((hasDerivAt_exp y).const_add 1).log (by have := exp_pos y; linarith)

noncomputable def betaShape : Shape TruncatedTilt.beta where
  A' y := 1 - exp y / (1 + exp y)
  C' y := exp y / (1 + exp y)
  w' := 0
  derivA y := (hasDerivAt_id y).sub (deriv_log_one_exp y)
  derivC := deriv_log_one_exp
  line y := by simp [TruncatedTilt.beta]
  posA y := by have := exp_pos y; rw [sub_pos, div_lt_one (by linarith)]; linarith
  posC y := by positivity
  fallsA x y hxy := by
    have := exp_le_exp.mpr hxy; have := exp_pos x; have := exp_pos y
    have : exp x / (1 + exp x) ≤ exp y / (1 + exp y) := by rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
    linarith
  risesC x y hxy := by
    have := exp_le_exp.mpr hxy; have := exp_pos x; have := exp_pos y
    simp only; rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
  strict := .inr fun x y hxy => by
    have := exp_lt_exp.mpr hxy; have := exp_pos x; have := exp_pos y
    simp only; rw [div_lt_div_iff₀ (by linarith) (by linarith)]; nlinarith
  contA' := by fun_prop (disch := intro y; positivity)
  contC' := by fun_prop (disch := intro y; positivity)
  notRising := le_rfl
  finiteR θ h1 h2 l := by
    refine finite_under_fall TruncatedTilt.beta (K := 0) h2 fun y _ => ?_
    have := mul_le_mul_of_nonneg_left (log_one_exp y).2 (add_nonneg h1 h2.le)
    simp only [Tilt.psi, TruncatedTilt.beta]; linarith
  finiteL θ h1 h2 r := by
    refine finite_under_rise TruncatedTilt.beta (K := 0) h1 fun y _ => ?_
    have := mul_nonneg (add_nonneg h1.le h2) (log_one_exp y).1
    simp only [Tilt.psi, TruncatedTilt.beta]; linarith
  finiteR' h := absurd h (lt_irrefl _)

noncomputable def inverseShape : Shape inverseGaussian where
  A' y := exp (-y)
  C' y := exp y
  w' := -(1 / 2)
  derivA y := by
    have := ((hasDerivAt_neg y).exp).neg
    exact this.congr_deriv (by ring)
  derivC := hasDerivAt_exp
  line y := by simp only [inverseGaussian]; ring
  posA y := exp_pos _
  posC := exp_pos
  fallsA x y hxy := exp_le_exp.mpr (neg_le_neg hxy)
  risesC := exp_monotone
  strict := .inr exp_strictMono
  contA' := by fun_prop
  contC' := continuous_exp
  notRising := by norm_num
  finiteR θ h1 h2 l := by
    refine finite_under_fall inverseGaussian (K := 0) (c := 1 / 2) (by norm_num) fun y _ => ?_
    have := mul_nonneg h1 (exp_pos (-y)).le; have := mul_nonneg h2.le (exp_pos y).le
    simp only [Tilt.psi, inverseGaussian]; linarith
  finiteL θ h1 h2 r := by
    refine finite_under_rise inverseGaussian (K := (3 / 2) ^ 2 / (2 * θ.1)) one_pos fun y _ => ?_
    have := line_under_exp (show (0 : ℝ) ≤ 3 / 2 by norm_num) h1 (-y); have := mul_nonneg h2 (exp_pos y).le
    simp only [Tilt.psi, inverseGaussian]; linarith
  finiteR' _ θ h1 h2 l := by
    refine finite_under_fall inverseGaussian (K := 0) (c := 1 / 2) (by norm_num) fun y _ => ?_
    have := mul_nonneg h1 (exp_pos (-y)).le; have := mul_nonneg h2 (exp_pos y).le
    simp only [Tilt.psi, inverseGaussian]; linarith

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- There is a highest point among `u, v > 0`. -/
def HasBest (T : TruncatedTilt.Tilt) (D : ι → LineRow) : Prop := ∃ θ : Inside, ∀ θ' : Inside, T.lik D θ' ≤ T.lik D θ

/-- `θ` is one. -/
def IsBest (T : TruncatedTilt.Tilt) (D : ι → LineRow) (θ : Inside) : Prop := ∀ θ' : Inside, T.lik D θ' ≤ T.lik D θ

instance : NoncompactSpace Inside := ⟨fun hc => by
  obtain ⟨B, hB⟩ := (hc.image (f := fun θ : Inside => (θ : ℝ × ℝ).1) (by fun_prop)).bddAbove
  have := hB ⟨⟨(max B 0 + 1, 1), by have := le_max_right B 0; exact (by linarith : (0 : ℝ) < max B 0 + 1), one_pos⟩, mem_univ _, rfl⟩
  simp only at this
  linarith [le_max_left B 0]⟩

/-! ## Theorem 13 (a) -/

/-- The Gamma and the Beta. -/
def Level (T : TruncatedTilt.Tilt) : Prop := T = gamma ∨ T = TruncatedTilt.beta

lemma Level.shape {T : TruncatedTilt.Tilt} (h : Level T) : ∃ s : Shape T, s.w' = 0 := by
  rcases h with rfl | rfl
  exacts [⟨gammaShape, rfl⟩, ⟨betaShape, rfl⟩]

/-- **Theorem 13 (a), Theorems 1 and 2**, of truncated.rst, for the Gamma and the Beta, failures at the end of their own windows allowed. Along members that leave every closed and bounded set of `u, v > 0` the log-likelihood
ends no higher than the best of the four, and along some it tends to that; and there is a highest point exactly if some member is as good. -/
theorem gamma_beta_limits {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) (hN : NoTime D) :
    ((∀ θ : ℕ → Inside, Tendsto θ atTop (cocompact Inside) → limsup (fun k => (T.lik D (θ k) : EReal)) atTop ≤ levelTop T D) ∧
      ∃ θ : ℕ → Inside, Tendsto θ atTop (cocompact Inside) ∧ Tendsto (fun k => (T.lik D (θ k) : EReal)) atTop (𝓝 (levelTop T D))) ∧
    (HasBest T D ↔ ∃ θ : Inside, levelTop T D ≤ (T.lik D θ : EReal)) := by
  obtain ⟨s, hw⟩ := hT.shape
  have e := level_ends s hw hD hN
  exact ⟨ends_sequences e, ends_best_iff (tilt_lik_cont s hD.legal) e⟩

/-- A family of members, for the general theorems. -/
lemma tilt_best_iff {T : TruncatedTilt.Tilt} (s : Shape T) (hD : ∀ i, (D i).Legal) : HasBest T D ↔ ∃ θ, ∀ θ', (s.member θ').lik D ≤ (s.member θ).lik D := by
  simp only [HasBest, member_lik s hD]

/-- **Theorem 3 for any of the three.** -/
theorem tilt_one_time {T : TruncatedTilt.Tilt} (s : Shape T) (hD : Data D) {t : ℝ} (ht : Explains D t) (h : lastStart D < firstEnd D ∨ SomeKnown D) :
    ¬ HasBest T D ∧ (SomeKnown D → ∀ M, ∃ θ : Inside, M < T.lik D θ) ∧ (¬ SomeKnown D → (∀ θ : Inside, T.lik D θ < 0) ∧ ∀ e > 0, ∃ θ : Inside, -e < T.lik D θ) := by
  by_cases hk : SomeKnown D
  · have := member_no_best_of_one_time hD ht (tilt_gatherer s t) (.inr hk)
    simpa only [tilt_best_iff s hD.legal, member_lik s hD.legal] using this
  · obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (h.resolve_right hk)
    have := member_no_best_of_one_time hD ⟨h1.le, h2.le⟩ (tilt_gatherer s x) (.inl ⟨h1, h2⟩)
    simpa only [tilt_best_iff s hD.legal, member_lik s hD.legal] using this

/-- **Theorem 4 for any of the three.** The members that give the two sides of the one window the shares of the weights are then the highest points, and there is more than one. -/
theorem tilt_touch {T : TruncatedTilt.Tilt} (s : Shape T) {c : ℝ} {lw rw : EReal} (hT : Touch D c lw rw) :
    (∀ θ : Inside, T.lik D θ ≤ split (endWeight D c) (startWeight D c)) ∧ ((¬ ∀ i, Fills c lw rw (D i)) → ¬ HasBest T D) ∧
    ((∀ i, Fills c lw rw (D i)) → (∀ θ : Inside, IsBest T D θ ↔ T.mass θ lw c / T.mass θ lw rw = endWeight D c / (endWeight D c + startWeight D c)) ∧
      ∃ θ θ' : Inside, θ ≠ θ' ∧ IsBest T D θ ∧ IsBest T D θ') := by
  have hl := hT.data.legal
  obtain ⟨h1, h2, h3⟩ := member_touch hT (tilt_gatherer s c)
  simp only [member_lik s hl] at h1 h2 h3
  have share : ∀ θ : Inside, shareOf (s.member θ) c lw rw = T.mass θ lw c / T.mass θ lw rw := fun θ => by
    have t := (total_pos s θ).ne'
    unfold shareOf
    rw [member_chance s θ hT.before.le, member_chance s θ (hT.before.trans hT.after).le]; field_simp
  refine ⟨h1, h2, fun hf => ⟨fun θ => ?_, ?_⟩⟩
  · have := h3 hf θ; rwa [share] at this
  · obtain ⟨hu, hv⟩ := weights_pos hT
    have w0 : 0 < endWeight D c / (endWeight D c + startWeight D c) := by positivity
    have w1 : endWeight D c / (endWeight D c + startWeight D c) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    obtain ⟨θ, -, e⟩ := window_share s hT.before hT.after w0 w1 0
    obtain ⟨θ', hK, e'⟩ := window_share s hT.before hT.after w0 w1 ((θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2)
    refine ⟨θ, θ', fun h => lt_irrefl _ (h ▸ hK), ?_, ?_⟩
    · exact (h3 hf θ).mpr (by rw [share]; exact e)
    · exact (h3 hf θ').mpr (by rw [share]; exact e')

/-- **Theorem 13 (a), Theorem 3** for the Gamma and the Beta. -/
theorem gamma_beta_one_time {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) {t : ℝ} (ht : Explains D t) (h : lastStart D < firstEnd D ∨ SomeKnown D) :
    ¬ HasBest T D ∧ (SomeKnown D → ∀ M, ∃ θ : Inside, M < T.lik D θ) ∧ (¬ SomeKnown D → (∀ θ : Inside, T.lik D θ < 0) ∧ ∀ e > 0, ∃ θ : Inside, -e < T.lik D θ) := by
  obtain ⟨s, -⟩ := hT.shape; exact tilt_one_time s hD ht h

/-- **Theorem 13 (a), Theorem 4** for the Gamma and the Beta. -/
theorem gamma_beta_touch {T : TruncatedTilt.Tilt} (hT : Level T) {c : ℝ} {lw rw : EReal} (h : Touch D c lw rw) :
    (∀ θ : Inside, T.lik D θ ≤ split (endWeight D c) (startWeight D c)) ∧ ((¬ ∀ i, Fills c lw rw (D i)) → ¬ HasBest T D) ∧
    ((∀ i, Fills c lw rw (D i)) → (∀ θ : Inside, IsBest T D θ ↔ T.mass θ lw c / T.mass θ lw rw = endWeight D c / (endWeight D c + startWeight D c)) ∧
      ∃ θ θ' : Inside, θ ≠ θ' ∧ IsBest T D θ ∧ IsBest T D θ') := by
  obtain ⟨s, -⟩ := hT.shape; exact tilt_touch s h

omit [Fintype ι] in
lemma no_known_of_ends (hr : ∀ i, (D i).starts = ⊥ ∨ (D i).stops = ⊤) : ¬ SomeKnown D := by
  rintro ⟨i, y, e⟩; have := hr i; simp [LineRow.starts, LineRow.stops, e] at this

/-- **Theorem 13 (a), Theorem 4a** for the Gamma and the Beta. -/
theorem gamma_beta_flat {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) (hw : ∀ i, (D i).l = ⊥ ∨ (D i).r = ⊤) (hr : ∀ i, (D i).starts = ⊥ ∨ (D i).stops = ⊤)
    (h : (∀ i, (D i).l = ⊥ → (D i).r = ⊤ → (D i).starts = ⊥) ∨ ∀ i, (D i).l = ⊥ → (D i).r = ⊤ → (D i).stops = ⊤) : ¬ HasBest T D := by
  classical
  obtain ⟨s, hs⟩ := hT.shape
  have h0 := no_known_of_ends hr
  have hA : FlatAllowed D := fun i p q hp hq => by
    rcases hr i with e | e
    · rw [e] at hp; exact absurd hp.symm (EReal.coe_ne_bot _)
    · rw [e] at hq; exact absurd hq.symm (EReal.coe_ne_top _)
  have both : ∀ i, (D i).starts = ⊥ → (D i).stops = ⊤ → False := fun i e1 e2 => by
    have hl := hD.legal i; have hs := hD.speaks i
    have k := known_starts e1
    revert hl hs e1 e2 k; generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro e1 e2 hl hs k
    cases seen with
    | «at» y => exact k y rfl
    | within p q =>
      simp only [LineRow.starts, LineRow.stops] at e1 e2
      simp only [LineRow.Says, e1, e2] at hs
      exact hs.elim not_lt_bot not_top_lt
  -- the flat law's value is 0
  have hv : flatValue D = 0 := by
    have a : ∑ i, flatAdd (D i) = 0 := Finset.sum_eq_zero fun i _ => by rw [flatAdd, ite_eq_left (hw i)]
    have b : split (foundWeight D) (runWeight D) = 0 := by
      rcases h with h | h
      · have : runWeight D = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun c => both i (h i c.1 c.2.1) c.2.2
        rw [this, split_zero]
      · have : foundWeight D = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun c => both i c.2.2 (h i c.1 c.2.1)
        rw [this, split_zero']
    rw [flatValue, a, b, add_zero]
  rintro ⟨θ, hb⟩
  have neg : T.lik D θ < 0 := by rw [← member_lik s hD.legal]; exact member_neg hD h0 _
  rw [← hv] at neg
  obtain ⟨θ', -, hl⟩ := corner_near s hs (fun i => (hD.legal i).fair) hD.speaks hA neg
  obtain ⟨k, hk⟩ := hl.exists
  exact absurd (hb (θ' k)) (not_le.mpr hk)

/-- **Theorem 13 (a), Theorem 5** for the Gamma and the Beta: the four things are enough, whatever failures are at the ends of their own windows. -/
theorem gamma_beta_four_things {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) (h4 : FourThings D) : HasBest T D := by
  refine (gamma_beta_limits hT hD (.inl h4.apart)).2.mpr ⟨⟨(1, 1), one_pos, one_pos⟩, ?_⟩
  have : levelTop T D = ⊥ := by
    refine sSup_eq_bot.mpr fun x hx => absurd hx ?_
    rintro ((⟨c, hc, -⟩ | ⟨hA, -⟩) | (⟨hA, -⟩ | ⟨hA, -⟩))
    · have := h4.apart; rw [hc.1, hc.2.1] at this; exact lt_irrefl _ this
    · obtain ⟨i, p, q, h1, h2, h3⟩ := h4.between
      obtain ⟨k1, k2⟩ := hA i p q h1 h2
      exact h3.elim k1 k2
    · obtain ⟨i, p, h1, h2⟩ := h4.running
      have := hA i h1; rw [h2] at this; exact EReal.coe_ne_bot _ this
    · obtain ⟨i, q, h1, h2⟩ := h4.failed
      have := hA i h1; rw [h2] at this; exact EReal.coe_ne_top _ this
  rw [this]; exact bot_le

lemma gamma_beta_three {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) (hk : SomeKnown D) (h1 : ∃ i, ∃ p : ℝ, (D i).l = ⊥ ∧ (D i).starts = p)
    (h2 : ∃ i, ∃ q : ℝ, (D i).r = ⊤ ∧ (D i).stops = q) (h3 : ∃ i, ∃ p q : ℝ, (D i).starts = p ∧ (D i).stops = q ∧ ((D i).l = ⊥ ∨ (D i).r = ⊤)) :
    HasBest T D ↔ ¬ ∃ t : ℝ, Explains D t := by
  constructor
  · rintro hb ⟨t, ht⟩; exact (gamma_beta_one_time hT hD ht (.inr hk)).1 hb
  · intro hn
    exact gamma_beta_four_things hT hD ⟨h1, h2, h3, by_contra fun hc => hn (explains_of_not_apart hD hk hc)⟩

/-- **Theorem 13 (a), Corollary 1** for the Gamma and the Beta. -/
theorem gamma_beta_known_unwindowed {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) (h : ∃ i y, (D i).seen = .at y ∧ (D i).l = ⊥ ∧ (D i).r = ⊤) : HasBest T D ↔ ¬ ∃ t : ℝ, Explains D t := by
  obtain ⟨i, y, e, hl, hr⟩ := h
  have e1 : (D i).starts = y := by simp [LineRow.starts, e]
  have e2 : (D i).stops = y := by simp [LineRow.stops, e]
  exact gamma_beta_three hT hD ⟨i, y, e⟩ ⟨i, y, hl, e1⟩ ⟨i, y, hr, e2⟩ ⟨i, y, y, e1, e2, .inl hl⟩

/-- **Theorem 13 (a), Corollary 2** for the Gamma and the Beta. -/
theorem gamma_beta_known_from_start {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) (hr : ∀ i, (D i).r = ⊤) (hk : SomeKnown D) (h1 : ∃ i, ∃ p : ℝ, (D i).l = ⊥ ∧ (D i).starts = p) :
    HasBest T D ↔ ¬ ∃ t : ℝ, Explains D t := by
  obtain ⟨i, y, e⟩ := id hk
  have e1 : (D i).starts = y := by simp [LineRow.starts, e]
  have e2 : (D i).stops = y := by simp [LineRow.stops, e]
  exact gamma_beta_three hT hD hk h1 ⟨i, y, hr i, e2⟩ ⟨i, y, y, e1, e2, .inr (hr i)⟩

/-- **Theorem 13 (a), Corollary 3** for the Gamma and the Beta. -/
theorem gamma_beta_known_to_end {T : TruncatedTilt.Tilt} (hT : Level T) (hD : Data D) (hl : ∀ i, (D i).l = ⊥) (hk : SomeKnown D) (h2 : ∃ i, ∃ q : ℝ, (D i).r = ⊤ ∧ (D i).stops = q) :
    HasBest T D ↔ ¬ ∃ t : ℝ, Explains D t := by
  obtain ⟨i, y, e⟩ := id hk
  have e1 : (D i).starts = y := by simp [LineRow.starts, e]
  have e2 : (D i).stops = y := by simp [LineRow.stops, e]
  exact gamma_beta_three hT hD hk ⟨i, y, hl i, e1⟩ h2 ⟨i, y, y, e1, e2, .inl (hl i)⟩

/-! ## Theorem 14 (a) and (b) -/

/-- **Theorem 14 (a)** of truncated.rst, the InverseGaussian: along members that leave every closed and bounded set of `u, v > 0` the log-likelihood ends no higher than the best of `T`, the laws with `v = 0 < u`, and those with `u = 0 ≤ v`
where no row without a start of its window has a finite start; along some it tends to that; and there is a highest point exactly if some member is as good. -/
theorem inverse_limits (hD : Data D) (hN : NoTime D) :
    ((∀ θ : ℕ → Inside, Tendsto θ atTop (cocompact Inside) → limsup (fun k => (inverseGaussian.lik D (θ k) : EReal)) atTop ≤ fallingTop inverseGaussian D) ∧
      ∃ θ : ℕ → Inside, Tendsto θ atTop (cocompact Inside) ∧ Tendsto (fun k => (inverseGaussian.lik D (θ k) : EReal)) atTop (𝓝 (fallingTop inverseGaussian D))) ∧
    (HasBest inverseGaussian D ↔ ∃ θ : Inside, fallingTop inverseGaussian D ≤ (inverseGaussian.lik D θ : EReal)) := by
  have e := falling_ends inverseShape (by norm_num [inverseShape]) hD hN
  exact ⟨ends_sequences e, ends_best_iff (tilt_lik_cont inverseShape hD.legal) e⟩

/-- **Theorem 14 (b), Theorem 3** for the InverseGaussian. -/
theorem inverse_one_time (hD : Data D) {t : ℝ} (ht : Explains D t) (h : lastStart D < firstEnd D ∨ SomeKnown D) :
    ¬ HasBest inverseGaussian D ∧ (SomeKnown D → ∀ M, ∃ θ : Inside, M < inverseGaussian.lik D θ) ∧
      (¬ SomeKnown D → (∀ θ : Inside, inverseGaussian.lik D θ < 0) ∧ ∀ e > 0, ∃ θ : Inside, -e < inverseGaussian.lik D θ) := tilt_one_time inverseShape hD ht h

/-- **Theorem 14 (b), Theorem 4** for the InverseGaussian. -/
theorem inverse_touch {c : ℝ} {lw rw : EReal} (h : Touch D c lw rw) :
    (∀ θ : Inside, inverseGaussian.lik D θ ≤ split (endWeight D c) (startWeight D c)) ∧ ((¬ ∀ i, Fills c lw rw (D i)) → ¬ HasBest inverseGaussian D) ∧
    ((∀ i, Fills c lw rw (D i)) → (∀ θ : Inside, IsBest inverseGaussian D θ ↔ inverseGaussian.mass θ lw c / inverseGaussian.mass θ lw rw = endWeight D c / (endWeight D c + startWeight D c)) ∧
      ∃ θ θ' : Inside, θ ≠ θ' ∧ IsBest inverseGaussian D θ ∧ IsBest inverseGaussian D θ') := tilt_touch inverseShape h

end Surpyval.TruncatedOther

#print axioms Surpyval.TruncatedOther.gamma_beta_limits
#print axioms Surpyval.TruncatedOther.gamma_beta_one_time
#print axioms Surpyval.TruncatedOther.gamma_beta_touch
#print axioms Surpyval.TruncatedOther.gamma_beta_flat
#print axioms Surpyval.TruncatedOther.gamma_beta_four_things
#print axioms Surpyval.TruncatedOther.gamma_beta_known_unwindowed
#print axioms Surpyval.TruncatedOther.gamma_beta_known_from_start
#print axioms Surpyval.TruncatedOther.gamma_beta_known_to_end
#print axioms Surpyval.TruncatedOther.inverse_limits
#print axioms Surpyval.TruncatedOther.inverse_one_time
#print axioms Surpyval.TruncatedOther.inverse_touch
