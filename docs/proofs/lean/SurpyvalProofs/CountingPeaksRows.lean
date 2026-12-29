import SurpyvalProofs.CountingPeaksVariance
import SurpyvalProofs.TiltedMean
import SurpyvalProofs.GeneralBest

/-!
# One best value at a held first number, for all rows in all windows

**Theorem 2 (b)** of `docs/proofs/counting_peaks.rst`, on the scale of the statistic `T`: its density is `exp (φ t + η t)` on an open interval `J`, but for a constant, with `φ` concave. A row says that `T` is in a stretch `E`, given that it is
in a stretch `F` that holds `E` and more, or that it is just at `t`, given `F`. (`T` is strictly monotone in the age, so it turns the stretches of ages into such stretches.)

* `strict_unless_free`: the log-likelihood is strictly concave in `η` if some row is not *free*;
* a row is free (`StatRow.Free`) if the law is exponential on its window, and its range runs on without an end on one side;
* `linear_if_free`: if all rows are free it is linear, and not level if they all run on to the same side;
* `level_example`: with two sides it can be level. The law there is `exp (-|t|)`.
-/

open Real Set Filter Topology MeasureTheory
open ProbabilityTheory (integrableExpSet)

namespace Surpyval.CountingPeaksRows

open CountingPeaksSpread CountingPeaksVariance

/-- What is known of a unit: that `T` is just at a point, or that it is in a stretch. -/
inductive Known
  | at (t : ℝ)
  | range (E : Set ℝ)

/-- A row on the scale of `T`: a weight, what is known, and the window. -/
structure StatRow where
  n : ℝ
  seen : Known
  F : Set ℝ

def StatRow.Legal (J : Set ℝ) (row : StatRow) : Prop :=
  0 < row.n ∧ IsOpen row.F ∧ row.F.OrdConnected ∧ row.F.Nonempty ∧ row.F ⊆ J ∧
    match row.seen with
    | .at _ => True
    | .range E => IsOpen E ∧ E.OrdConnected ∧ E.Nonempty ∧ E ⊆ row.F ∧ E ≠ row.F

/-- The log of the density at `η`, but for a constant. -/
def tilt (φ : ℝ → ℝ) (η t : ℝ) : ℝ := φ t + η * t

/-- What the row adds to the log-likelihood. -/
noncomputable def StatRow.add (φ : ℝ → ℝ) (η : ℝ) (row : StatRow) : ℝ :=
  row.n * ((match row.seen with
    | .at t => tilt φ η t
    | .range E => log (mass (tilt φ η) E)) - log (mass (tilt φ η) row.F))

/-- The log-likelihood. -/
noncomputable def statLik (φ : ℝ → ℝ) (rows : List StatRow) (η : ℝ) : ℝ := (rows.map (StatRow.add φ η)).sum

/-- The law is exponential on the window of the row, and its range runs on without an end on one side (so its window does as well). -/
def StatRow.Free (φ : ℝ → ℝ) (row : StatRow) : Prop :=
  ∃ E, row.seen = .range E ∧ (∃ c d, ∀ t ∈ row.F, φ t = c * t + d) ∧ ((∃ q, E = Iio q) ∨ ∃ p, E = Ioi p)

variable {J : Set ℝ} {φ : ℝ → ℝ} {H : Set ℝ}

/-- The law at every `η` of an open set. -/
structure Family (J : Set ℝ) (φ : ℝ → ℝ) (H : Set ℝ) : Prop where
  op : IsOpen J
  conc : ConcaveOn ℝ J φ
  opH : IsOpen H
  int : ∀ η ∈ H, IntegrableOn (fun t => exp (tilt φ η t)) J

lemma Family.density (h : Family J φ H) {η : ℝ} (hη : η ∈ H) {S : Set ℝ} (hS : IsOpen S) (cS : S.OrdConnected) (nS : S.Nonempty) (hSJ : S ⊆ J) : Density S (tilt φ η) where
  op := hS
  ne := nS
  conc := by
    have : ConcaveOn ℝ J fun t => η * t := ⟨h.conc.1, fun x _ y _ a b _ _ _ => by simp only [smul_eq_mul]; linarith⟩
    exact (h.conc.add this).subset hSJ cS.convex
  int := (h.int η hη).mono_set hSJ

/-- The slopes of the log of the mass of a stretch are the mean and the variance there. -/
lemma mass_slopes (h : Family J φ H) {S : Set ℝ} (hS : IsOpen S) (cS : S.OrdConnected) (nS : S.Nonempty) (hSJ : S ⊆ J) {η : ℝ} (hη : η ∈ H) :
    HasDerivAt (fun η => log (mass (tilt φ η) S)) (moment (tilt φ η) S 1 / moment (tilt φ η) S 0) η ∧
    HasDerivAt (fun η => moment (tilt φ η) S 1 / moment (tilt φ η) S 0) (spreadOn (tilt φ η) S) η ∧ 0 < spreadOn (tilt φ η) S := by
  have cφ : ContinuousOn φ S := (h.conc.continuousOn h.op).mono hSJ
  have mφ : AEMeasurable (fun t => ENNReal.ofReal (exp (φ t))) (volume.restrict S) := (((continuous_exp.comp_continuousOn cφ).aestronglyMeasurable hS.measurableSet).aemeasurable).ennreal_ofReal
  set μ : Measure ℝ := (volume.restrict S).withDensity fun t => ENNReal.ofReal (exp (φ t)) with hμ
  have fin : ∀ᵐ t ∂volume.restrict S, ENNReal.ofReal (exp (φ t)) < ⊤ := Eventually.of_forall fun t => ENNReal.ofReal_lt_top
  have int' : ∀ k η, tiltInt μ (fun t => t) k η = moment (tilt φ η) S k := fun k η => by
    unfold tiltInt moment
    rw [hμ, integral_withDensity_eq_integral_toReal_smul₀ mφ fin]
    refine integral_congr_ae (Eventually.of_forall fun t => ?_)
    simp only [ENNReal.toReal_ofReal (exp_pos _).le, smul_eq_mul, tilt, exp_add]; ring
  have there : ∀ η ∈ H, η ∈ interior (integrableExpSet (fun t : ℝ => t) μ) := fun η hη => by
    refine mem_interior.mpr ⟨H, fun η' hη' => ?_, h.opH, hη⟩
    change Integrable (fun t => exp (η' * t)) μ
    rw [hμ, integrable_withDensity_iff_integrable_smul₀' mφ fin]
    refine ((h.int η' hη').mono_set hSJ).congr (Eventually.of_forall fun t => ?_)
    simp only [ENNReal.toReal_ofReal (exp_pos _).le, smul_eq_mul, tilt, exp_add]
  have pos : ∀ η ∈ H, 0 < tiltInt μ (fun t => t) 0 η := fun η hη => by rw [int', moment_zero]; exact mass_pos (h.density hη hS cS nS hSJ)
  have d0 := hasDeriv_tiltInt (there η hη) 0
  have d1 := hasDeriv_tiltMean (there η hη) (pos η hη)
  have mean : ∀ η, tiltMean μ (fun t => t) η = moment (tilt φ η) S 1 / moment (tilt φ η) S 0 := fun η => by unfold tiltMean; rw [int', int']
  have var : tiltVar μ (fun t => t) η = spreadOn (tilt φ η) S := by rw [tiltVar_eq (there η hη) (pos η hη), mean, int', int']; rfl
  refine ⟨?_, ?_, ?_⟩
  · have := d0.log (pos η hη).ne'
    rw [zero_add, int', int'] at this
    refine this.congr_of_eventuallyEq (Eventually.of_forall fun η' => ?_)
    simp only; rw [int', moment_zero]
  · rw [← var]; exact d1.congr_of_eventuallyEq (Eventually.of_forall fun η' => (mean η').symm)
  · rw [← var]
    refine tiltVar_pos (there η hη) (pos η hη) fun c hc => ?_
    have ac : volume.restrict S ≪ μ := withDensity_absolutelyContinuous' mφ (Eventually.of_forall fun t => by simp [exp_pos])
    have z : volume.restrict S {c}ᶜ = 0 := ac hc
    rw [Measure.restrict_apply (measurableSet_singleton c).compl] at z
    have op : IsOpen ({c}ᶜ ∩ S) := isOpen_compl_singleton.inter hS
    have e := op.measure_eq_zero_iff volume |>.mp z
    obtain ⟨t, ht⟩ := nS
    obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp hS t ht
    have t2 : t + r / 2 ∈ S := hball (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
    by_cases htc : t = c
    · have : t + r / 2 ∈ ({c}ᶜ ∩ S : Set ℝ) := ⟨by simp only [mem_compl_iff, mem_singleton_iff]; intro h; linarith, t2⟩
      rw [e] at this; exact this
    · have : t ∈ ({c}ᶜ ∩ S : Set ℝ) := ⟨htc, ht⟩
      rw [e] at this; exact this

/-- The slopes of what a row adds: the second is not above 0, and below 0 unless the row is free. -/
lemma row_slopes (h : Family J φ H) {row : StatRow} (hr : row.Legal J) : ∃ d₁ d₂ : ℝ → ℝ, ∀ η ∈ H, HasDerivAt (fun η => StatRow.add φ η row) (d₁ η) η ∧ HasDerivAt d₁ (d₂ η) η ∧ d₂ η ≤ 0 ∧
    (¬row.Free φ → d₂ η < 0) := by
  obtain ⟨n, seen, F⟩ := row
  obtain ⟨hn, oF, cF, nF, FJ, hs⟩ := hr
  dsimp only at hn oF cF nF FJ hs
  cases seen with
  | «at» t =>
    refine ⟨fun η => n * (t - moment (tilt φ η) F 1 / moment (tilt φ η) F 0), fun η => n * (0 - spreadOn (tilt φ η) F), fun η hη => ?_⟩
    obtain ⟨a, b, c⟩ := mass_slopes h oF cF nF FJ hη
    have l : HasDerivAt (fun η => tilt φ η t) t η := by
      have := ((hasDerivAt_id η).mul_const t).const_add (φ t); rw [one_mul] at this; exact this
    exact ⟨(l.sub a).const_mul n, ((hasDerivAt_const η t).sub b).const_mul n, by nlinarith, fun _ => by nlinarith⟩
  | range E =>
    obtain ⟨oE, cE, nE, EF, ne⟩ := hs
    refine ⟨fun η => n * (moment (tilt φ η) E 1 / moment (tilt φ η) E 0 - moment (tilt φ η) F 1 / moment (tilt φ η) F 0), fun η => n * (spreadOn (tilt φ η) E - spreadOn (tilt φ η) F), fun η hη => ?_⟩
    obtain ⟨a, b, -⟩ := mass_slopes h oF cF nF FJ hη
    obtain ⟨a', b', -⟩ := mass_slopes h oE cE nE (EF.trans FJ) hη
    obtain ⟨g1, g2⟩ := spread_grows (h.density hη oF cF nF FJ) oE cE nE oF cF EF Subset.rfl
    refine ⟨(a'.sub a).const_mul n, (b'.sub b).const_mul n, mul_nonpos_of_nonneg_of_nonpos hn.le (by linarith), fun free => ?_⟩
    have := g2 ne fun ⟨⟨c, d, lin⟩, side⟩ => free ⟨E, rfl, ⟨c - η, d, fun t ht => by have := lin t ht; unfold tilt at this; linarith⟩, side⟩
    exact mul_neg_of_pos_of_neg hn (by linarith)

/-- The two slopes of the log-likelihood in `η`: the second is at most 0, and below 0 if some row is not free. -/
lemma lik_slopes (h : Family J φ H) : ∀ rows : List StatRow, (∀ row ∈ rows, row.Legal J) → ∃ d₁ d₂ : ℝ → ℝ, ∀ η ∈ H, HasDerivAt (statLik φ rows) (d₁ η) η ∧ HasDerivAt d₁ (d₂ η) η ∧ d₂ η ≤ 0 ∧ ((∃ row ∈ rows, ¬row.Free φ) → d₂ η < 0) := by
  intro rows
  induction rows with
  | nil => exact fun _ => ⟨fun _ => 0, fun _ => 0, fun η _ => ⟨(hasDerivAt_const η (0:ℝ)).congr_of_eventuallyEq (Eventually.of_forall fun η => by simp [statLik]), hasDerivAt_const η 0, le_rfl, by simp⟩⟩
  | cons r rows ih =>
    intro hr
    obtain ⟨a₁, a₂, ha⟩ := row_slopes h (hr r List.mem_cons_self)
    obtain ⟨b₁, b₂, hb⟩ := ih fun row h' => hr row (List.mem_cons_of_mem _ h')
    refine ⟨fun η => a₁ η + b₁ η, fun η => a₂ η + b₂ η, fun η hη => ?_⟩
    obtain ⟨x1, x2, x3, x4⟩ := ha η hη
    obtain ⟨y1, y2, y3, y4⟩ := hb η hη
    refine ⟨?_, x2.add y2, by linarith, fun ⟨row, hm, hfree⟩ => ?_⟩
    · have : statLik φ (r :: rows) = fun η => StatRow.add φ η r + statLik φ rows η := by funext η; simp [statLik]
      rw [this]; exact x1.add y1
    · rcases List.mem_cons.mp hm with e | e
      · subst e; linarith [x4 hfree]
      · linarith [y4 ⟨row, e, hfree⟩]

/-- **Theorem 2 (b)** of counting_peaks.rst: if `T` has a log-concave density, the log-likelihood of any rows in any windows is strictly concave in `η`, unless every row is free. -/
theorem strict_unless_free (h : Family J φ H) (cH : Convex ℝ H) {rows : List StatRow} (hr : ∀ row ∈ rows, row.Legal J) (hf : ∃ row ∈ rows, ¬row.Free φ) : StrictConcaveOn ℝ H (statLik φ rows) := by
  obtain ⟨d₁, d₂, hd⟩ := lik_slopes h rows hr
  exact GeneralBest.strictConcaveOn_of_derivs cH fun η hη => ⟨(hd η hη).1, (hd η hη).2.1, (hd η hη).2.2.2 hf⟩

/-- The mass of a half line under an exponential law. -/
lemma mass_below {c d q : ℝ} (hc : 0 < c) {S : Set ℝ} {ψ : ℝ → ℝ} (hψ : ∀ t ∈ S, ψ t = c * t + d) (hS : S = Iio q) : log (mass ψ S) = c * q + d - log c := by
  have : mass ψ S = exp (c * q + d) / c := by
    unfold mass
    rw [setIntegral_congr_fun (g := fun t => exp d * exp (c * t)) (hS ▸ measurableSet_Iio) fun t ht => by simp only; rw [hψ t ht, exp_add, mul_comm], integral_const_mul, hS, ← integral_Iic_eq_integral_Iio,
      integral_exp_mul_Iic hc, exp_add]
    ring
  rw [this, log_div (exp_pos _).ne' hc.ne', log_exp]

lemma mass_above {c d p : ℝ} (hc : c < 0) {S : Set ℝ} {ψ : ℝ → ℝ} (hψ : ∀ t ∈ S, ψ t = c * t + d) (hS : S = Ioi p) : log (mass ψ S) = c * p + d - log (-c) := by
  have : mass ψ S = exp (c * p + d) / -c := by
    unfold mass
    rw [setIntegral_congr_fun (g := fun t => exp d * exp (c * t)) (hS ▸ measurableSet_Ioi) fun t ht => by simp only; rw [hψ t ht, exp_add, mul_comm], integral_const_mul, hS,
      integral_exp_mul_Ioi hc, exp_add]
    ring
  rw [this, log_div (exp_pos _).ne' (by linarith), log_exp]

/-- An open stretch with no end below is a half line or the whole line. -/
lemma half_line {F : Set ℝ} {q : ℝ} (oF : IsOpen F) (cF : F.OrdConnected) (h : Iio q ⊆ F) : F = univ ∨ ∃ q', F = Iio q' := by
  by_cases hB : BddAbove F
  · refine Or.inr ⟨sSup F, Subset.antisymm (fun t ht => ?_) fun t ht => ?_⟩
    · obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp oF t ht
      have := le_csSup hB (hball (show t + r / 2 ∈ _ by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith))
      simp only [mem_Iio]; linarith
    · obtain ⟨u, hu, hlt⟩ := exists_lt_of_lt_csSup ⟨q - 1, h (by simp)⟩ ht
      exact cF.out (h (show min t q - 1 ∈ Iio q by simp only [mem_Iio]; linarith [min_le_right t q])) hu ⟨by linarith [min_le_left t q], hlt.le⟩
  · refine Or.inl (eq_univ_of_forall fun t => ?_)
    obtain ⟨u, hu, hlt⟩ := not_bddAbove_iff.mp hB t
    exact cF.out (h (show min t q - 1 ∈ Iio q by simp only [mem_Iio]; linarith [min_le_right t q])) hu ⟨by linarith [min_le_left t q], hlt.le⟩

/-- An open stretch with no end above is a half line or the whole line. -/
lemma half_line_up {F : Set ℝ} {p : ℝ} (oF : IsOpen F) (cF : F.OrdConnected) (h : Ioi p ⊆ F) : F = univ ∨ ∃ p', F = Ioi p' := by
  by_cases hB : BddBelow F
  · refine Or.inr ⟨sInf F, Subset.antisymm (fun t ht => ?_) fun t ht => ?_⟩
    · obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp oF t ht
      have := csInf_le hB (hball (show t - r / 2 ∈ _ by rw [Metric.mem_ball, Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos (by linarith)]; linarith))
      simp only [mem_Ioi]; linarith
    · obtain ⟨u, hu, hlt⟩ := exists_lt_of_csInf_lt ⟨p + 1, h (by simp)⟩ ht
      exact cF.out hu (h (show max t p + 1 ∈ Ioi p by simp only [mem_Ioi]; linarith [le_max_right t p])) ⟨hlt.le, by linarith [le_max_left t p]⟩
  · refine Or.inl (eq_univ_of_forall fun t => ?_)
    obtain ⟨u, hu, hlt⟩ := not_bddBelow_iff.mp hB t
    exact cF.out hu (h (show max t p + 1 ∈ Ioi p by simp only [mem_Ioi]; linarith [le_max_right t p])) ⟨hlt.le, by linarith [le_max_left t p]⟩

/-- A free row adds a line in `η`: one that falls if its range runs on below, and one that rises if it runs on above. -/
lemma free_row (h : Family J φ H) {row : StatRow} (hr : row.Legal J) (hf : row.Free φ) : ∃ a b, (∀ η ∈ H, StatRow.add φ η row = a + b * η) ∧
    ((∃ q, row.seen = .range (Iio q)) → b < 0) ∧ ((∃ p, row.seen = .range (Ioi p)) → 0 < b) := by
  obtain ⟨n, seen, F⟩ := row
  obtain ⟨hn, oF, cF, nF, FJ, hs⟩ := hr
  obtain ⟨E, he, ⟨c, d, lin⟩, side⟩ := hf
  dsimp only at hn oF cF nF FJ hs he lin
  subst he
  obtain ⟨oE, cE, nE, EF, ne⟩ := hs
  have int : ∀ η ∈ H, IntegrableOn (fun t => exp ((c + η) * t + d)) F := fun η hη =>
    ((h.int η hη).mono_set FJ).congr_fun (fun t ht => by simp only [tilt]; rw [lin t ht]; congr 1; ring) oF.measurableSet
  have tl : ∀ η, ∀ t ∈ F, tilt φ η t = (c + η) * t + d := fun η t ht => by unfold tilt; rw [lin t ht]; ring
  have down : ∀ {q}, Iio q ⊆ F → ∀ η ∈ H, 0 < c + η := fun {q} hq η hη => by
    by_contra hc
    have big : IntegrableOn (fun _ => exp ((c + η) * q + d)) (Iio q) :=
      Integrable.mono' ((int η hη).mono_set hq) aestronglyMeasurable_const ((ae_restrict_iff' measurableSet_Iio).2 (Eventually.of_forall fun t ht => by
        rw [Real.norm_eq_abs, abs_exp]
        exact exp_le_exp.mpr (by have := mul_le_mul_of_nonpos_left (le_of_lt ht) (not_lt.mp hc); linarith)))
    rw [integrableOn_const_iff] at big
    simp at big
  have up : ∀ {p}, Ioi p ⊆ F → ∀ η ∈ H, c + η < 0 := fun {p} hp η hη => by
    by_contra hc
    have big : IntegrableOn (fun _ => exp ((c + η) * p + d)) (Ioi p) :=
      Integrable.mono' ((int η hη).mono_set hp) aestronglyMeasurable_const ((ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht => by
        rw [Real.norm_eq_abs, abs_exp]
        exact exp_le_exp.mpr (by have := mul_le_mul_of_nonneg_left (le_of_lt ht) (not_lt.mp hc); linarith)))
    rw [integrableOn_const_iff] at big
    simp at big
  have clash : ∀ {q p : ℝ}, Iio q ≠ Ioi p := fun {q p} e => by
    have : max q p + 1 ∈ Iio q := by rw [e]; simp only [mem_Ioi]; linarith [le_max_right q p]
    simp only [mem_Iio] at this; linarith [le_max_left q p]
  by_cases hH : H.Nonempty
  swap
  · rcases side with ⟨q, rfl⟩ | ⟨p, rfl⟩
    · exact ⟨0, -1, fun η hη => absurd ⟨η, hη⟩ hH, fun _ => by norm_num, fun ⟨p, e⟩ => absurd (by simpa using e) clash⟩
    · exact ⟨0, 1, fun η hη => absurd ⟨η, hη⟩ hH, fun ⟨q, e⟩ => absurd (by simpa using e.symm) clash, fun _ => by norm_num⟩
  obtain ⟨η₀, hη₀⟩ := hH
  rcases side with ⟨q, rfl⟩ | ⟨p, rfl⟩
  · obtain ⟨q', rfl⟩ : ∃ q', F = Iio q' := by
      rcases half_line oF cF EF with e | e
      · have a := down EF η₀ hη₀
        have b := up (p := 0) (by rw [e]; exact subset_univ _) η₀ hη₀
        linarith
      · exact e
    have lt : q < q' := lt_of_le_of_ne (Iio_subset_Iio_iff.mp EF) fun e => ne (by rw [e])
    refine ⟨n * (q - q') * c, n * (q - q'), fun η hη => ?_, fun _ => mul_neg_of_pos_of_neg hn (by linarith), fun ⟨p, e⟩ => absurd (by simpa using e) clash⟩
    have a := down EF η hη
    simp only [StatRow.add]
    rw [mass_below a (fun t ht => tl η t (EF ht)) rfl, mass_below a (tl η) rfl]; ring
  · obtain ⟨p', rfl⟩ : ∃ p', F = Ioi p' := by
      rcases half_line_up oF cF EF with e | e
      · have a := up EF η₀ hη₀
        have b := down (q := 0) (by rw [e]; exact subset_univ _) η₀ hη₀
        linarith
      · exact e
    have lt : p' < p := lt_of_le_of_ne (Ioi_subset_Ioi_iff.mp EF) fun e => ne (by rw [e])
    refine ⟨n * (p - p') * c, n * (p - p'), fun η hη => ?_, fun ⟨q, e⟩ => absurd (by simpa using e.symm) clash, fun _ => mul_pos hn (by linarith)⟩
    have a := up EF η hη
    simp only [StatRow.add]
    rw [mass_above a (fun t ht => tl η t (EF ht)) rfl, mass_above a (tl η) rfl]; ring

/-- **Theorem 2 (b)** of counting_peaks.rst, the case that is left out: if every row is free the log-likelihood is linear in `η`; it falls if every range runs on without an end below, and rises if every one does above, so that it is not level. -/
theorem linear_if_free (h : Family J φ H) {rows : List StatRow} (hr : ∀ row ∈ rows, row.Legal J) (hf : ∀ row ∈ rows, row.Free φ) : ∃ a b, (∀ η ∈ H, statLik φ rows η = a + b * η) ∧
    (rows = [] → b = 0) ∧ (rows ≠ [] → ((∀ row ∈ rows, ∃ q, row.seen = .range (Iio q)) → b < 0) ∧ ((∀ row ∈ rows, ∃ p, row.seen = .range (Ioi p)) → 0 < b)) := by
  induction rows with
  | nil => exact ⟨0, 0, fun η _ => by simp [statLik], fun _ => rfl, fun hne => absurd rfl hne⟩
  | cons r rows ih =>
    obtain ⟨a₁, b₁, h1, h2, h3⟩ := free_row h (hr r List.mem_cons_self) (hf r List.mem_cons_self)
    obtain ⟨a₂, b₂, g1, g0, g2⟩ := ih (fun row h' => hr row (List.mem_cons_of_mem _ h')) fun row h' => hf row (List.mem_cons_of_mem _ h')
    refine ⟨a₁ + a₂, b₁ + b₂, fun η hη => ?_, fun e => absurd e (List.cons_ne_nil _ _), fun _ => ⟨fun all => ?_, fun all => ?_⟩⟩
    · have : statLik φ (r :: rows) η = StatRow.add φ η r + statLik φ rows η := by simp [statLik]
      rw [this, h1 η hη, g1 η hη]; ring
    · have x := h2 (all r List.mem_cons_self)
      by_cases e : rows = []
      · linarith [g0 e]
      · linarith [(g2 e).1 fun row h' => all row (List.mem_cons_of_mem _ h')]
    · have x := h3 (all r List.mem_cons_self)
      by_cases e : rows = []
      · linarith [g0 e]
      · linarith [(g2 e).2 fun row h' => all row (List.mem_cons_of_mem _ h')]

/-- **Two sides.** For the law with the density `exp (-|t|)`, which is not exponential, and two rows of the weight 1, one with its range below -2 in the window below -1 and one with its range above 2 in the window above 1, the
log-likelihood is -2 at every `η` between -1 and 1. So it is level there, and no `η` is best alone. -/
theorem level_example : Family univ (fun t => -|t|) (Ioo (-1) 1) ∧ (∀ row ∈ [(⟨1, .range (Iio (-2)), Iio (-1)⟩ : StatRow), ⟨1, .range (Ioi 2), Ioi 1⟩], row.Legal univ) ∧
    (¬∃ c d : ℝ, ∀ t, -|t| = c * t + d) ∧ ∀ η ∈ Ioo (-1:ℝ) 1, statLik (fun t => -|t|) [⟨1, .range (Iio (-2)), Iio (-1)⟩, ⟨1, .range (Ioi 2), Ioi 1⟩] η = -2 := by
  have lo : ∀ η, ∀ t ∈ Iic (0:ℝ), tilt (fun t => -|t|) η t = (1 + η) * t + 0 := fun η t ht => by simp only [tilt]; rw [abs_of_nonpos ht]; ring
  have hi : ∀ η, ∀ t ∈ Ici (0:ℝ), tilt (fun t => -|t|) η t = (η - 1) * t + 0 := fun η t ht => by simp only [tilt]; rw [abs_of_nonneg ht]; ring
  refine ⟨⟨isOpen_univ, ?_, isOpen_Ioo, fun η hη => ?_⟩, ?_, ?_, fun η hη => ?_⟩
  · exact (convexOn_norm (E := ℝ) convex_univ).neg
  · rw [← Iic_union_Ioi (a := (0:ℝ))]
    refine IntegrableOn.union ((integrableOn_exp_mul_Iic (show 0 < 1 + η by linarith [hη.1]) 0).congr_fun (fun t ht => by simp only; rw [lo η t ht, add_zero]) measurableSet_Iic)
      ((integrableOn_exp_mul_Ioi (show η - 1 < 0 by linarith [hη.2]) 0).congr_fun (fun t ht => by simp only; rw [hi η t (mem_Ici.mpr (le_of_lt ht)), add_zero]) measurableSet_Ioi)
  · intro row hr
    rcases List.mem_cons.mp hr with e | e
    · subst e
      exact ⟨one_pos, isOpen_Iio, ordConnected_Iio, nonempty_Iio, subset_univ _, isOpen_Iio, ordConnected_Iio, nonempty_Iio, Iio_subset_Iio (by norm_num), fun e => by have := Iio_injective e; norm_num at this⟩
    · rw [List.mem_singleton] at e; subst e
      exact ⟨one_pos, isOpen_Ioi, ordConnected_Ioi, nonempty_Ioi, subset_univ _, isOpen_Ioi, ordConnected_Ioi, nonempty_Ioi, Ioi_subset_Ioi (by norm_num), fun e => by have := Ioi_injective e; norm_num at this⟩
  · rintro ⟨c, d, hcd⟩
    have h0 := hcd 0; have h1 := hcd 1; have h2 := hcd (-1)
    norm_num at h0 h1 h2; linarith
  · have a : 0 < 1 + η := by linarith [hη.1]
    have b : η - 1 < 0 := by linarith [hη.2]
    simp only [statLik, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, StatRow.add]
    rw [mass_below a (fun t ht => lo η t (show t ≤ 0 by have : t < -2 := ht; linarith)) rfl, mass_below a (fun t ht => lo η t (show t ≤ 0 by have : t < -1 := ht; linarith)) rfl,
      mass_above b (fun t ht => hi η t (show 0 ≤ t by have : 2 < t := ht; linarith)) rfl, mass_above b (fun t ht => hi η t (show 0 ≤ t by have : 1 < t := ht; linarith)) rfl]
    ring

end Surpyval.CountingPeaksRows

#print axioms Surpyval.CountingPeaksRows.strict_unless_free
#print axioms Surpyval.CountingPeaksRows.linear_if_free
#print axioms Surpyval.CountingPeaksRows.level_example
