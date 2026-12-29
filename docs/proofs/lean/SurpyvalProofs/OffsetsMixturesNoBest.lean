import SurpyvalProofs.LogisticSolved
import SurpyvalProofs.NormalHazard

/-!
# An offset has no best answer

Theorem 5 of `docs/proofs/offsets_mixtures.rst`: without truncation, with an exact failure, and with every unit found
failed and every interval ending after the first exact failure `x₁`, the likelihood of a Weibull, a LogNormal, a
LogLogistic or a Gamma with an offset has no upper limit.

A family is its chance to have failed `F` and its density `f` at an age from the offset (0 up to the offset); with the
offset `g` they are taken at `x - g`. `seenChance` (`LogisticSolved.lean`) is the chance of what is known of a unit.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.OffsetsMixturesNoBest

open Surpyval.LS (seenChance)

/-- `n` units (or a weight) of which the same is known. -/
structure OffRow where
  seen : Seen
  n : ℝ

/-- The log-likelihood of a law with the chance to have failed `F`, the density `f` and the offset `g`. -/
noncomputable def offLik (F f : ℝ → ℝ) (rows : List OffRow) (g : ℝ) : ℝ :=
  (rows.map fun r => r.n * log (seenChance (fun x => F (x - g)) (fun x => f (x - g)) r.seen)).sum

/-- The data of Theorem 5: weights above 0, `x₁` the first exact failure, and every unit found failed and every
interval ends after it. (A unit still running can have any age.) -/
def OffRow.Fits (x₁ : ℝ) (r : OffRow) : Prop :=
  0 < r.n ∧ match r.seen with
    | .failedAt x => x₁ ≤ x
    | .running _ => True
    | .failedBy x => x₁ < x
    | .failedBetween a b => a < b ∧ x₁ < b

/-! ## The four families, at an age `w` from the offset -/

/-- The share failed of a Weibull (`Weibull.ff`). -/
noncomputable def weibF (alpha beta w : ℝ) : ℝ := if w ≤ 0 then 0 else 1 - exp (-(w / alpha) ^ beta)

/-- The density of a Weibull (`Weibull.df`). -/
noncomputable def weibf (alpha beta w : ℝ) : ℝ :=
  if w ≤ 0 then 0 else beta / alpha * (w / alpha) ^ (beta - 1) * exp (-(w / alpha) ^ beta)

/-- The share failed of a LogLogistic (`LogLogistic.ff`). -/
noncomputable def loglF (alpha beta w : ℝ) : ℝ :=
  if w ≤ 0 then 0 else 1 - 1 / (1 + (w / alpha) ^ beta)

/-- The density of a LogLogistic (`LogLogistic.df`). -/
noncomputable def loglf (alpha beta w : ℝ) : ℝ :=
  if w ≤ 0 then 0 else beta / alpha * (w / alpha) ^ (beta - 1) / (1 + (w / alpha) ^ beta) ^ 2

/-- The share failed of a LogNormal (`LogNormal.ff`). -/
noncomputable def lognF (mu sigma w : ℝ) : ℝ :=
  if w ≤ 0 then 0 else area ((log w - mu) / sigma) / allArea

/-- The density of a LogNormal (`LogNormal.df`). -/
noncomputable def lognf (mu sigma w : ℝ) : ℝ :=
  if w ≤ 0 then 0 else bell ((log w - mu) / sigma) / (sigma * w * allArea)

/-- The density of a Gamma with the shape `k` and the rate `r` (`Gamma.df`). -/
noncomputable def gamf (k r w : ℝ) : ℝ :=
  if w ≤ 0 then 0 else r ^ k / Real.Gamma k * w ^ (k - 1) * exp (-(r * w))

/-- The share failed of a Gamma (`Gamma.ff`). -/
noncomputable def gamF (k r w : ℝ) : ℝ := ∫ u in Ioc 0 w, gamf k r u

/-! ## Sums in which one term has no limit -/

/-- A sum of terms with limits, and at least one that grows without a limit, grows without a limit. -/
lemma sum_atTop {ι α : Type*} {l : Filter α} (rows : List ι) (t : ι → α → ℝ)
    (h : ∀ r ∈ rows, Tendsto (t r) l atTop ∨ ∃ c, Tendsto (t r) l (𝓝 c)) (h1 : ∃ r ∈ rows, Tendsto (t r) l atTop) :
    Tendsto (fun a => (rows.map fun r => t r a).sum) l atTop := by
  have all : ∀ rows : List ι, (∀ r ∈ rows, Tendsto (t r) l atTop ∨ ∃ c, Tendsto (t r) l (𝓝 c)) →
      (Tendsto (fun a => (rows.map fun r => t r a).sum) l atTop) ∨
      ((∃ c, Tendsto (fun a => (rows.map fun r => t r a).sum) l (𝓝 c)) ∧
        ∀ r ∈ rows, ∃ c, Tendsto (t r) l (𝓝 c)) := by
    intro rows
    induction rows with
    | nil => intro _; right; exact ⟨⟨0, by simpa using tendsto_const_nhds⟩, by simp⟩
    | cons r rows ih =>
      intro h
      have hr := h r (by simp)
      have ht := ih fun r' hr' => h r' (by simp [hr'])
      simp only [List.map_cons, List.sum_cons]
      rcases hr with hr | ⟨c, hc⟩ <;> rcases ht with ht | ⟨⟨d, hd⟩, hall⟩
      · left; exact hr.atTop_add_atTop ht
      · left; exact hr.atTop_add hd
      · left; exact hc.add_atTop ht
      · right
        refine ⟨⟨c + d, hc.add hd⟩, ?_⟩
        intro r' hr'
        rcases List.mem_cons.mp hr' with rfl | hr'
        · exact ⟨c, hc⟩
        · exact hall r' hr'
  rcases all rows h with h' | ⟨-, h'⟩
  · exact h'
  · obtain ⟨r, hr, hr1⟩ := h1
    obtain ⟨c, hc⟩ := h' r hr
    by_cases hl : l.NeBot
    · exact absurd hc (not_tendsto_nhds_of_tendsto_atTop hr1 c)
    · rw [not_neBot] at hl; subst hl; exact tendsto_bot

/-! ## A law held still whose density has no limit at its start -/

/-- What Theorem 5 asks of a law that is held still: its share failed is continuous, 0 up to the offset and rises
after it to less than 1; its density is above 0 and continuous after the offset, and grows without a limit at it. -/
structure SteepAtStart (F f : ℝ → ℝ) : Prop where
  cont : Continuous F
  zero : ∀ w ≤ 0, F w = 0
  rises : StrictMonoOn F (Ici 0)
  below : ∀ w, F w < 1
  dens_pos : ∀ w, 0 < w → 0 < f w
  dens_cont : ∀ w, 0 < w → ContinuousAt f w
  steep : Tendsto f (𝓝[>] 0) atTop

/-- The offset comes up to `x₁` from below: the age of the first failure comes down to 0. -/
lemma toward {x₁ : ℝ} : Tendsto (fun g => x₁ - g) (𝓝[<] x₁) (𝓝[>] 0) := by
  have h : Tendsto (fun g => x₁ - g) (𝓝[<] x₁) (𝓝 0) := by
    have : Tendsto (fun g => x₁ - g) (𝓝 x₁) (𝓝 (x₁ - x₁)) := (continuous_const.sub continuous_id).tendsto x₁
    rw [sub_self] at this
    exact this.mono_left nhdsWithin_le_nhds
  refine tendsto_nhdsWithin_iff.mpr ⟨h, ?_⟩
  filter_upwards [self_mem_nhdsWithin] with g hg
  exact sub_pos.mpr (mem_Iio.mp hg)

/-- **Theorem 5**, the step for a law held still: with such a law the likelihood grows without a limit as the offset
comes up to the first failure. -/
theorem offset_steep_no_limit {F f : ℝ → ℝ} (h : SteepAtStart F f) {rows : List OffRow} {x₁ : ℝ}
    (hr : ∀ r ∈ rows, r.Fits x₁) (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁) :
    Tendsto (offLik F f rows) (𝓝[<] x₁) atTop := by
  have shift (x : ℝ) : Tendsto (fun g => x - g) (𝓝[<] x₁) (𝓝 (x - x₁)) :=
    ((continuous_const.sub continuous_id).tendsto x₁).mono_left nhdsWithin_le_nhds
  have chance (x : ℝ) : Tendsto (fun g => F (x - g)) (𝓝[<] x₁) (𝓝 (F (x - x₁))) :=
    (h.cont.tendsto _).comp (shift x)
  have pos {w : ℝ} (hw : 0 < w) : 0 < F w := by
    have := h.rises (mem_Ici.mpr le_rfl) (mem_Ici.mpr hw.le) hw
    rwa [h.zero 0 le_rfl] at this
  have first {r : OffRow} (hn : 0 < r.n) (hs : r.seen = .failedAt x₁) : Tendsto
      (fun g => r.n * log (seenChance (fun x => F (x - g)) (fun x => f (x - g)) r.seen)) (𝓝[<] x₁) atTop := by
    rw [hs]
    exact (tendsto_log_atTop.comp (h.steep.comp toward)).const_mul_atTop hn
  refine sum_atTop rows _ ?_ ?_
  · rintro ⟨seen, n⟩ hmem
    obtain ⟨hn, hs⟩ := hr _ hmem
    have fin {c : ℝ} {k : ℝ → ℝ} (hc : 0 < c) (hk : Tendsto k (𝓝[<] x₁) (𝓝 c)) :
        ∃ c, Tendsto (fun g => n * log (k g)) (𝓝[<] x₁) (𝓝 c) :=
      ⟨n * log c, ((continuousAt_log hc.ne').tendsto.comp hk).const_mul n⟩
    cases seen with
    | failedAt x =>
      rcases eq_or_lt_of_le (show x₁ ≤ x from hs) with rfl | hx
      · exact Or.inl (first (r := ⟨.failedAt x₁, n⟩) hn rfl)
      · right
        have hw : 0 < x - x₁ := sub_pos.mpr hx
        exact fin (h.dens_pos _ hw) ((h.dens_cont _ hw).tendsto.comp (shift x))
    | running x => right; exact fin (sub_pos.mpr (h.below _)) ((chance x).const_sub 1)
    | failedBy x => right; exact fin (pos (sub_pos.mpr hs)) (chance x)
    | failedBetween a b =>
      right
      obtain ⟨hab, hb⟩ : a < b ∧ x₁ < b := hs
      have hb' : 0 < b - x₁ := sub_pos.mpr hb
      refine fin (sub_pos.mpr ?_) ((chance b).sub (chance a))
      by_cases ha : a - x₁ ≤ 0
      · rw [h.zero _ ha]; exact pos hb'
      · push Not at ha
        exact h.rises (mem_Ici.mpr ha.le) (mem_Ici.mpr hb'.le) (by linarith)
  · obtain ⟨r, hmem, hs⟩ := h1
    exact ⟨r, hmem, first (hr r hmem).1 hs⟩

/-! ## The Weibull, the LogLogistic and the Gamma with a shape below 1 -/

/-- `w ^ (b - 1)` grows without a limit at 0 for a `b` below 1. -/
lemma rpow_steep {b : ℝ} (hb : b < 1) : Tendsto (fun w : ℝ => w ^ (b - 1)) (𝓝[>] 0) atTop :=
  tendsto_rpow_neg_nhdsGT_zero (by linarith)

/-- A continuous factor above 0 changes nothing of that. -/
lemma steep_of_mul {b c : ℝ} {k : ℝ → ℝ} (hb : b < 1) (hc : 0 < c) (hk : Tendsto k (𝓝[>] 0) (𝓝 c)) {f : ℝ → ℝ}
    (hf : ∀ w, 0 < w → f w = w ^ (b - 1) * k w) : Tendsto f (𝓝[>] 0) atTop := by
  refine ((rpow_steep hb).atTop_mul_pos hc hk).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with w hw
  exact (hf w hw).symm

lemma weibull_steep {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hb1 : beta < 1) :
    SteepAtStart (weibF alpha beta) (weibf alpha beta) := by
  have e : weibF alpha beta = fun w => 1 - exp (-(max w 0 / alpha) ^ beta) := by
    funext w
    unfold weibF
    split_ifs with h
    · rw [max_eq_right h]; simp [zero_rpow hb.ne']
    · rw [max_eq_left (not_le.mp h).le]
  have hk : Continuous fun w : ℝ => (max w 0 / alpha) ^ beta :=
    ((continuous_id.max continuous_const).div_const _).rpow_const fun _ => Or.inr hb.le
  refine ⟨?_, fun w hw => by simp [weibF, hw], ?_, fun w => ?_, fun w hw => ?_, fun w hw => ?_, ?_⟩
  · rw [e]; exact continuous_const.sub (hk.neg.rexp)
  · intro v hv w hw hvw
    simp only [e]
    rw [max_eq_left hv, max_eq_left hw]
    have : (v / alpha) ^ beta < (w / alpha) ^ beta :=
      rpow_lt_rpow (div_nonneg hv ha.le) (by gcongr) hb
    gcongr
  · rw [e]; linarith [exp_pos (-(max w 0 / alpha) ^ beta)]
  · rw [weibf, ite_eq_right (not_le.mpr hw)]; positivity
  · have h1 : ContinuousAt (fun w => beta / alpha * (w / alpha) ^ (beta - 1) * exp (-(w / alpha) ^ beta)) w := by
      have hw' : w / alpha ≠ 0 := by positivity
      have hd : ContinuousAt (fun w => w / alpha) w := by fun_prop
      exact (continuousAt_const.mul (hd.rpow_const (Or.inl hw'))).mul (hd.rpow_const (Or.inl hw')).neg.rexp
    refine h1.congr ?_
    filter_upwards [lt_mem_nhds hw] with v hv
    rw [weibf, ite_eq_right (not_le.mpr hv)]
  · refine steep_of_mul (b := beta) (c := beta / alpha * (1 / alpha) ^ (beta - 1))
      (k := fun w => beta / alpha * (1 / alpha) ^ (beta - 1) * exp (-(max w 0 / alpha) ^ beta)) hb1 (by positivity) ?_ ?_
    · have h : Tendsto (fun w : ℝ => exp (-(max w 0 / alpha) ^ beta)) (𝓝 0) (𝓝 1) := by
        have := (hk.neg.rexp).tendsto 0
        simpa [zero_rpow hb.ne'] using this
      simpa using (h.mono_left nhdsWithin_le_nhds).const_mul (beta / alpha * (1 / alpha) ^ (beta - 1))
    · intro w hw
      rw [weibf, ite_eq_right (not_le.mpr hw), max_eq_left hw.le, div_eq_mul_one_div w alpha,
        mul_rpow hw.le (by positivity)]
      ring

lemma loglogistic_steep {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hb1 : beta < 1) :
    SteepAtStart (loglF alpha beta) (loglf alpha beta) := by
  have e : loglF alpha beta = fun w => 1 - 1 / (1 + (max w 0 / alpha) ^ beta) := by
    funext w
    unfold loglF
    split_ifs with h
    · rw [max_eq_right h]; simp [zero_rpow hb.ne']
    · rw [max_eq_left (not_le.mp h).le]
  have hk : Continuous fun w : ℝ => (max w 0 / alpha) ^ beta :=
    ((continuous_id.max continuous_const).div_const _).rpow_const fun _ => Or.inr hb.le
  have hp (w : ℝ) : 0 ≤ (max w 0 / alpha) ^ beta := rpow_nonneg (div_nonneg (le_max_right _ _) ha.le) _
  refine ⟨?_, fun w hw => by simp [loglF, hw], ?_, fun w => ?_, fun w hw => ?_, fun w hw => ?_, ?_⟩
  · rw [e]
    exact continuous_const.sub (continuous_const.div (continuous_const.add hk) fun w =>
      (add_pos_of_pos_of_nonneg one_pos (hp w)).ne')
  · intro v hv w hw hvw
    simp only [e]
    rw [max_eq_left hv, max_eq_left hw]
    have h0 : 0 ≤ (v / alpha) ^ beta := rpow_nonneg (div_nonneg hv ha.le) _
    have : (v / alpha) ^ beta < (w / alpha) ^ beta :=
      rpow_lt_rpow (div_nonneg hv ha.le) (by gcongr) hb
    gcongr
  · rw [e]
    have : 0 < 1 / (1 + (max w 0 / alpha) ^ beta) := one_div_pos.mpr (by linarith [hp w])
    linarith
  · rw [loglf, ite_eq_right (not_le.mpr hw)]; positivity
  · have hw' : w / alpha ≠ 0 := by positivity
    have hd : ContinuousAt (fun w => w / alpha) w := by fun_prop
    have h1 : ContinuousAt (fun w => beta / alpha * (w / alpha) ^ (beta - 1) / (1 + (w / alpha) ^ beta) ^ 2) w :=
      (continuousAt_const.mul (hd.rpow_const (Or.inl hw'))).div
        ((continuousAt_const.add (hd.rpow_const (Or.inl hw'))).pow 2) (by positivity)
    refine h1.congr ?_
    filter_upwards [lt_mem_nhds hw] with v hv
    rw [loglf, ite_eq_right (not_le.mpr hv)]
  · refine steep_of_mul (b := beta) (c := beta / alpha * (1 / alpha) ^ (beta - 1))
      (k := fun w => beta / alpha * (1 / alpha) ^ (beta - 1) * (1 / (1 + (max w 0 / alpha) ^ beta) ^ 2)) hb1
      (by positivity) ?_ ?_
    · have h : Tendsto (fun w : ℝ => 1 / (1 + (max w 0 / alpha) ^ beta) ^ 2) (𝓝 0) (𝓝 1) := by
        have h2 : Continuous fun w : ℝ => 1 / (1 + (max w 0 / alpha) ^ beta) ^ 2 :=
          continuous_const.div ((continuous_const.add hk).pow 2) fun w =>
            (pow_pos (add_pos_of_pos_of_nonneg one_pos (hp w)) 2).ne'
        have := h2.tendsto 0
        simpa [zero_rpow hb.ne'] using this
      simpa using (h.mono_left nhdsWithin_le_nhds).const_mul (beta / alpha * (1 / alpha) ^ (beta - 1))
    · intro w hw
      rw [loglf, ite_eq_right (not_le.mpr hw), max_eq_left hw.le, div_eq_mul_one_div w alpha,
        mul_rpow hw.le (by positivity)]
      ring

lemma gamf_nonneg {k r : ℝ} (hk : 0 < k) (hr : 0 < r) (w : ℝ) : 0 ≤ gamf k r w := by
  unfold gamf; split_ifs with h
  · exact le_rfl
  · have := Real.Gamma_pos_of_pos hk; push Not at h; positivity

lemma gamf_eq_pdf {k r : ℝ} : ∀ᵐ w, gamf k r w = ProbabilityTheory.gammaPDFReal k r w := by
  filter_upwards [compl_mem_ae_iff.mpr (measure_singleton (0 : ℝ))] with w hw
  have hw : w ≠ 0 := hw
  unfold gamf ProbabilityTheory.gammaPDFReal
  rcases lt_or_gt_of_ne hw with h | h
  · rw [ite_eq_left h.le, ite_eq_right (not_le.mpr h)]
  · rw [ite_eq_right (not_le.mpr h), ite_eq_left h.le]

lemma gamf_integrable {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : Integrable (gamf k r) ∧ ∫ w, gamf k r w = 1 := by
  have h := ProbabilityTheory.lintegral_gammaPDF_eq_one hk hr
  have e : ∫⁻ w, ENNReal.ofReal (gamf k r w) = 1 := by
    rw [← h]
    refine lintegral_congr_ae ?_
    filter_upwards [gamf_eq_pdf (k := k) (r := r)] with w hw
    rw [hw, ProbabilityTheory.gammaPDF]
  have hm : AEStronglyMeasurable (gamf k r) volume :=
    (ProbabilityTheory.measurable_gammaPDFReal k r).aestronglyMeasurable.congr
      (by filter_upwards [gamf_eq_pdf (k := k) (r := r)] with w hw; exact hw.symm)
  have h0 : 0 ≤ᵐ[volume] gamf k r := ae_of_all _ (gamf_nonneg hk hr)
  refine ⟨⟨hm, (hasFiniteIntegral_iff_ofReal h0).mpr (by rw [e]; exact ENNReal.one_lt_top)⟩, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae h0 hm, e, ENNReal.toReal_one]

lemma gamma_steep {k r : ℝ} (hk : 0 < k) (hk1 : k < 1) (hr : 0 < r) : SteepAtStart (gamF k r) (gamf k r) := by
  obtain ⟨hi, h1⟩ := gamf_integrable hk hr
  have pos {w : ℝ} (hw : 0 < w) : 0 < gamf k r w := by
    rw [gamf, ite_eq_right (not_le.mpr hw)]; have := Real.Gamma_pos_of_pos hk; positivity
  have e : gamF k r = fun w => ∫ u in (0 : ℝ)..max w 0, gamf k r u := by
    funext w
    rw [intervalIntegral.integral_of_le (le_max_right _ _), gamF]
    rcases le_total w 0 with h | h
    · rw [max_eq_right h, Ioc_eq_empty (not_lt.mpr h), Ioc_self]
    · rw [max_eq_left h]
  have rises : StrictMonoOn (gamF k r) (Ici 0) := by
    intro v hv w hw hvw
    simp only [e]
    rw [max_eq_left hv, max_eq_left hw, ← sub_pos,
      intervalIntegral.integral_interval_sub_left hi.intervalIntegrable hi.intervalIntegrable]
    refine intervalIntegral.intervalIntegral_pos_of_pos_on hi.intervalIntegrable (fun u hu => pos ?_) hvw
    exact lt_of_le_of_lt hv hu.1
  refine ⟨?_, fun w hw => ?_, rises, fun w => ?_, fun w hw => pos hw, fun w hw => ?_, ?_⟩
  · rw [e]
    exact (intervalIntegral.continuous_primitive (fun a b => hi.intervalIntegrable) 0).comp
      (continuous_id.max continuous_const)
  · rw [gamF, Ioc_eq_empty (not_lt.mpr hw)]; simp
  · have h2 : gamF k r (max w 0 + 1) ≤ 1 := by
      rw [← h1]; exact setIntegral_le_integral hi (ae_of_all _ (gamf_nonneg hk hr))
    have h3 : gamF k r (max w 0) < gamF k r (max w 0 + 1) :=
      rises (mem_Ici.mpr (le_max_right _ _)) (mem_Ici.mpr (by linarith [le_max_right w 0])) (by linarith)
    have h4 : gamF k r w = gamF k r (max w 0) := by simp only [e]; rw [max_eq_left (le_max_right w 0)]
    linarith
  · have h1 : ContinuousAt (fun w => r ^ k / Real.Gamma k * w ^ (k - 1) * exp (-(r * w))) w :=
      (continuousAt_const.mul (continuousAt_id.rpow_const (Or.inl hw.ne'))).mul (by fun_prop)
    refine h1.congr ?_
    filter_upwards [lt_mem_nhds hw] with v hv
    rw [gamf, ite_eq_right (not_le.mpr hv)]
  · have hG := Real.Gamma_pos_of_pos hk
    refine steep_of_mul (b := k) (c := r ^ k / Real.Gamma k)
      (k := fun w => r ^ k / Real.Gamma k * exp (-(r * w))) hk1 (by positivity) ?_ ?_
    · have h : Continuous fun w : ℝ => r ^ k / Real.Gamma k * exp (-(r * w)) := by fun_prop
      have := h.tendsto 0
      simp only [mul_zero, neg_zero, exp_zero, mul_one] at this
      exact this.mono_left nhdsWithin_le_nhds
    · intro w hw
      rw [gamf, ite_eq_right (not_le.mpr hw)]
      ring

/-! ## The LogNormal: its location held at 0, and its spread and the closeness of the offset in step -/

/-- A sum over rows, over a number that grows, whose terms have limits of 0 or more and one above 0. -/
lemma sum_over_atTop {ι : Type*} (rows : List ι) (t : ι → ℝ → ℝ)
    (h : ∀ r ∈ rows, ∃ c, 0 ≤ c ∧ Tendsto (fun q => t r q / q) atTop (𝓝 c))
    (h1 : ∃ r ∈ rows, ∃ c, 0 < c ∧ Tendsto (fun q => t r q / q) atTop (𝓝 c)) :
    Tendsto (fun q => (rows.map fun r => t r q).sum) atTop atTop := by
  have all : ∀ rows : List ι, (∀ r ∈ rows, ∃ c, 0 ≤ c ∧ Tendsto (fun q => t r q / q) atTop (𝓝 c)) →
      ∃ c, 0 ≤ c ∧ Tendsto (fun q => (rows.map fun r => t r q).sum / q) atTop (𝓝 c) ∧
        ((∃ r ∈ rows, ∃ c, 0 < c ∧ Tendsto (fun q => t r q / q) atTop (𝓝 c)) → 0 < c) := by
    intro rows
    induction rows with
    | nil => intro _; exact ⟨0, le_rfl, by simp, by simp⟩
    | cons r rows ih =>
      intro h
      obtain ⟨c, hc, hcl⟩ := h r (by simp)
      obtain ⟨d, hd, hdl, hdp⟩ := ih fun r' hr' => h r' (by simp [hr'])
      refine ⟨c + d, by linarith, ?_, ?_⟩
      · simp only [List.map_cons, List.sum_cons, add_div]; exact hcl.add hdl
      · rintro ⟨r', hr', c', hc', hcl'⟩
        rcases List.mem_cons.mp hr' with rfl | hr'
        · have := tendsto_nhds_unique hcl hcl'; linarith
        · have := hdp ⟨r', hr', c', hc', hcl'⟩; linarith
  obtain ⟨c, -, hcl, hcp⟩ := all rows h
  refine (hcl.pos_mul_atTop (hcp h1) tendsto_id).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with q hq
  simp only [id]
  field_simp

/-- The log of a chance that is at least a constant over `q` is small beside `q`. -/
lemma log_chance_small {P : ℝ → ℝ} {c : ℝ} (hc : 0 < c) (h : ∀ᶠ q in atTop, c / q ≤ P q) (h1 : ∀ᶠ q in atTop, P q ≤ 1) :
    Tendsto (fun q => log (P q) / q) atTop (𝓝 0) := by
  have hl : Tendsto (fun q : ℝ => log q / q) atTop (𝓝 0) := by
    simpa using Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero
  have hc' : Tendsto (fun q : ℝ => log c / q) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  have low : Tendsto (fun q : ℝ => (log c - log q) / q) atTop (𝓝 0) := by
    have := hc'.sub hl
    simpa [sub_div] using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_
  · filter_upwards [h, eventually_gt_atTop 0] with q hq h0
    rw [← log_div hc.ne' h0.ne']
    have : log (c / q) ≤ log (P q) := log_le_log (by positivity) hq
    gcongr
  · filter_upwards [h, h1, eventually_gt_atTop 0] with q hq hq1 h0
    have : 0 < P q := lt_of_lt_of_le (by positivity) hq
    exact div_nonpos_of_nonpos_of_nonneg (log_nonpos this.le hq1) h0.le

/-- So too for one with a limit above 0. -/
lemma log_chance_small' {P : ℝ → ℝ} {p : ℝ} (hp : 0 < p) (h : Tendsto P atTop (𝓝 p)) (h1 : ∀ᶠ q in atTop, P q ≤ 1) :
    Tendsto (fun q => log (P q) / q) atTop (𝓝 0) := by
  refine log_chance_small (c := p / 2) (by linarith) ?_ h1
  filter_upwards [h.eventually_const_lt (show p / 2 < p by linarith), eventually_ge_atTop 1] with q hq h0
  exact le_trans (div_le_self (by linarith) h0) hq.le

/-- The age, from the offset `x₁ - exp (-q)`, of a row that is `d` after `x₁`. -/
lemma age_lim (d : ℝ) : Tendsto (fun q : ℝ => d + exp (-q)) atTop (𝓝 d) := by
  simpa using (tendsto_exp_neg_atTop_nhds_zero).const_add d

/-- Its standard value tends to 0 for a row after `x₁`. -/
lemma std_lim {d : ℝ} (hd : 0 < d) : Tendsto (fun q : ℝ => (log (d + exp (-q)) - 0) / q) atTop (𝓝 0) := by
  have h : Tendsto (fun q : ℝ => log (d + exp (-q)) - 0) atTop (𝓝 (log d - 0)) :=
    ((continuousAt_log hd.ne').tendsto.comp (age_lim d)).sub_const 0
  exact h.div_atTop tendsto_id

lemma allArea_pos : 0 < allArea := (area_pos 0).trans (area_lt_all 0)

/-- **Theorem 5** for a LogNormal: with the location 0 and the spread `q` the likelihood grows without a limit as the
offset comes up to the first failure as `x₁ - exp (-q)`. -/
theorem offset_lognormal_no_limit {rows : List OffRow} {x₁ : ℝ} (hr : ∀ r ∈ rows, r.Fits x₁)
    (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁) :
    Tendsto (fun q => offLik (lognF 0 q) (lognf 0 q) rows (x₁ - exp (-q))) atTop atTop := by
  have hA := allArea_pos
  have age (x q : ℝ) : x - (x₁ - exp (-q)) = (x - x₁) + exp (-q) := by ring
  have share_le (q w : ℝ) : lognF 0 q w ≤ 1 := by
    unfold lognF; split_ifs
    · exact zero_le_one
    · exact (div_le_one hA).mpr (area_lt_all _).le
  have share_nonneg (q w : ℝ) : 0 ≤ lognF 0 q w := by
    unfold lognF; split_ifs
    · exact le_rfl
    · exact div_nonneg (area_pos _).le hA.le
  -- the share failed of a row after the first failure tends to a half
  have after {d : ℝ} (hd : 0 < d) : Tendsto (fun q => lognF 0 q (d + exp (-q))) atTop (𝓝 (area 0 / allArea)) := by
    have := (((hasDeriv_area 0).continuousAt.tendsto.comp (std_lim hd)).div_const allArea)
    refine this.congr fun q => ?_
    rw [lognF, ite_eq_right (not_le.mpr (by positivity))]; rfl
  -- at the first failure it is that at the standard value -1
  have at_first : ∀ᶠ q : ℝ in atTop, lognF 0 q (0 + exp (-q)) = area (-1) / allArea := by
    filter_upwards [eventually_gt_atTop 0] with q hq
    rw [lognF, ite_eq_right (not_le.mpr (by positivity)), zero_add, log_exp, sub_zero, neg_div, div_self hq.ne']
  -- before it, it is 0
  have before {d : ℝ} (hd : d < 0) : ∀ᶠ q : ℝ in atTop, lognF 0 q (d + exp (-q)) = 0 := by
    filter_upwards [(age_lim d).eventually_lt_const hd] with q hq
    rw [lognF, ite_eq_left hq.le]
  have half : 0 < area 0 / allArea := div_pos (area_pos 0) hA
  have failed_after {d : ℝ} (hd : 0 < d) : Tendsto (fun q => log (lognf 0 q (d + exp (-q))) / q) atTop (𝓝 0) := by
    have hl : Tendsto (fun q : ℝ => log q / q) atTop (𝓝 0) := by
      simpa using Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero
    have hz := std_lim hd
    have h2 : Tendsto (fun q : ℝ => -((log (d + exp (-q)) - 0) / q) ^ 2 / 2 / q) atTop (𝓝 0) := by
      have : Tendsto (fun q : ℝ => -((log (d + exp (-q)) - 0) / q) ^ 2 / 2) atTop (𝓝 (-0 ^ 2 / 2)) :=
        ((hz.pow 2).neg).div_const 2
      exact this.div_atTop tendsto_id
    have h3 : Tendsto (fun q : ℝ => log allArea / q) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
    have h4 := ((h2.sub hl).sub hz).sub h3
    simp only [sub_zero] at h4
    refine h4.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with q hq
    have hw : 0 < d + exp (-q) := by positivity
    rw [lognf, ite_eq_right (not_le.mpr hw), log_div (bell_pos _).ne' (by positivity),
      log_mul (by positivity) hA.ne', log_mul hq.ne' hw.ne', bell, log_exp]
    simp only [sub_zero]
    ring
  have failed_first : Tendsto (fun q => log (lognf 0 q (0 + exp (-q))) / q) atTop (𝓝 1) := by
    have hl : Tendsto (fun q : ℝ => log q / q) atTop (𝓝 0) := by
      simpa using Real.isLittleO_log_id_atTop.tendsto_div_nhds_zero
    have h3 : Tendsto (fun q : ℝ => (-(1 : ℝ) / 2 - log allArea) / q) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop tendsto_id
    have h4 := (h3.sub hl).add_const 1
    simp only [sub_zero, zero_add] at h4
    refine h4.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with q hq
    rw [lognf, ite_eq_right (not_le.mpr (by positivity)), log_div (bell_pos _).ne' (by positivity),
      log_mul (by positivity) hA.ne', log_mul hq.ne' (by positivity), bell, log_exp, zero_add, log_exp, sub_zero,
      neg_div q q, div_self hq.ne']
    field_simp
    ring
  have weigh {n c : ℝ} {k : ℝ → ℝ} (h : Tendsto (fun q => k q / q) atTop (𝓝 c)) :
      Tendsto (fun q => n * k q / q) atTop (𝓝 (n * c)) := by
    refine (h.const_mul n).congr fun q => by ring
  refine sum_over_atTop rows _ ?_ ?_
  · rintro ⟨seen, n⟩ hmem
    obtain ⟨hn, hs⟩ := hr _ hmem
    cases seen with
    | failedAt x =>
      simp only [seenChance, age]
      rcases eq_or_lt_of_le (show x₁ ≤ x from hs) with rfl | hx
      · refine ⟨n * 1, by linarith [show 0 < n from hn], weigh ?_⟩
        simpa only [sub_self] using failed_first
      · exact ⟨n * 0, by simp, weigh (failed_after (sub_pos.mpr hx))⟩
    | running x =>
      simp only [seenChance, age]
      refine ⟨n * 0, by simp, weigh ?_⟩
      have le1 : ∀ᶠ q : ℝ in atTop, 1 - lognF 0 q (x - x₁ + exp (-q)) ≤ 1 :=
        Eventually.of_forall fun q => by linarith [share_nonneg q (x - x₁ + exp (-q))]
      rcases lt_trichotomy (x - x₁) 0 with hx | hx | hx
      · refine log_chance_small' (p := 1) one_pos ?_ le1
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [before hx] with q hq
        rw [hq, sub_zero]
      · refine log_chance_small' (p := 1 - area (-1) / allArea)
          (sub_pos.mpr ((div_lt_one hA).mpr (area_lt_all _))) ?_ le1
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [at_first] with q hq
        rw [hx, hq]
      · exact log_chance_small' (sub_pos.mpr ((div_lt_one hA).mpr (area_lt_all 0))) ((after hx).const_sub 1) le1
    | failedBy x =>
      simp only [seenChance, age]
      exact ⟨n * 0, by simp, weigh (log_chance_small' half (after (sub_pos.mpr hs))
        (Eventually.of_forall fun q => share_le q _))⟩
    | failedBetween a b =>
      simp only [seenChance, age]
      obtain ⟨hab, hb⟩ : a < b ∧ x₁ < b := hs
      have hb' : 0 < b - x₁ := sub_pos.mpr hb
      refine ⟨n * 0, by simp, weigh ?_⟩
      have le1 : ∀ᶠ q : ℝ in atTop, lognF 0 q (b - x₁ + exp (-q)) - lognF 0 q (a - x₁ + exp (-q)) ≤ 1 :=
        Eventually.of_forall fun q => by
          linarith [share_le q (b - x₁ + exp (-q)), share_nonneg q (a - x₁ + exp (-q))]
      rcases lt_trichotomy (a - x₁) 0 with ha | ha | ha
      · refine log_chance_small' half ?_ le1
        refine (after hb').congr' ?_
        filter_upwards [before ha] with q hq
        rw [hq, sub_zero]
      · refine log_chance_small' (p := area 0 / allArea - area (-1) / allArea) ?_ ?_ le1
        · rw [← sub_div]
          exact div_pos (sub_pos.mpr (area_strictMono (by norm_num))) hA
        · refine ((after hb').sub_const (area (-1) / allArea)).congr' ?_
          filter_upwards [at_first] with q hq
          rw [ha, hq]
      · -- both ends after the first failure: their standard values are apart by a constant over `q`
        have hL : 0 < log (b - x₁) - log (a - x₁) := sub_pos.mpr (log_lt_log ha (by linarith))
        have hlog : Tendsto (fun q : ℝ => log (b - x₁ + exp (-q)) - log (a - x₁ + exp (-q))) atTop
            (𝓝 (log (b - x₁) - log (a - x₁))) :=
          ((continuousAt_log hb'.ne').tendsto.comp (age_lim _)).sub
            ((continuousAt_log ha.ne').tendsto.comp (age_lim _))
        refine log_chance_small (c := bell 1 * ((log (b - x₁) - log (a - x₁)) / 2) / allArea)
          (div_pos (mul_pos (bell_pos 1) (by linarith)) hA) ?_ le1
        filter_upwards [eventually_gt_atTop 0, hlog.eventually_const_lt (half_lt_self hL),
          (std_lim ha).eventually_const_lt (show (-1 : ℝ) < 0 by norm_num),
          (std_lim hb').eventually_lt_const (show (0 : ℝ) < 1 by norm_num)] with q hq hq2 hza hzb
        rw [lognF, lognF, ite_eq_right (not_le.mpr (by positivity)), ite_eq_right (not_le.mpr (by positivity)),
          ← sub_div, div_right_comm]
        refine div_le_div_of_nonneg_right ?_ hA.le
        set za := (log (a - x₁ + exp (-q)) - 0) / q with hza'
        set zb := (log (b - x₁ + exp (-q)) - 0) / q with hzb'
        have hdiff : (log (b - x₁) - log (a - x₁)) / 2 / q ≤ zb - za := by
          rw [hza', hzb', ← sub_div]
          gcongr
          linarith
        have hzz : za ≤ zb := by
          have : 0 < (log (b - x₁) - log (a - x₁)) / 2 / q := by positivity
          linarith
        have key : bell 1 * (zb - za) ≤ area zb - area za := by
          rw [area_sub]
          have h := intervalIntegral.integral_mono_on (μ := volume) (f := fun _ => bell 1) (g := bell) hzz
            (by simp) (continuous_bell.intervalIntegrable _ _) (fun u hu => by
              unfold bell
              have h1 : -1 < u := lt_of_lt_of_le hza hu.1
              have h2 : u < 1 := lt_of_le_of_lt hu.2 hzb
              have : u ^ 2 ≤ 1 := by nlinarith
              exact exp_le_exp.mpr (by linarith))
          simpa [mul_comm] using h
        calc bell 1 * ((log (b - x₁) - log (a - x₁)) / 2) / q
            = bell 1 * ((log (b - x₁) - log (a - x₁)) / 2 / q) := by ring
          _ ≤ bell 1 * (zb - za) := by have := bell_pos 1; gcongr
          _ ≤ area zb - area za := key
  · obtain ⟨⟨seen, n⟩, hmem, hs⟩ := h1
    have hn : 0 < n := (hr _ hmem).1
    refine ⟨_, hmem, n * 1, by linarith, ?_⟩
    simp only at hs
    subst hs
    simp only [seenChance, age, sub_self]
    exact weigh failed_first

/-! ## Theorem 5 -/

/-- The four families of Theorem 5, with their two parameters as in SurPyval. -/
inductive Family | weibull | logNormal | logLogistic | gamma

/-- The share failed at an age from the offset. -/
noncomputable def Family.F : Family → ℝ → ℝ → ℝ → ℝ
  | .weibull => weibF
  | .logNormal => lognF
  | .logLogistic => loglF
  | .gamma => gamF

/-- The density at an age from the offset. -/
noncomputable def Family.f : Family → ℝ → ℝ → ℝ → ℝ
  | .weibull => weibf
  | .logNormal => lognf
  | .logLogistic => loglf
  | .gamma => gamf

/-- The parameters of a family: a LogNormal's location is any number, all others are above 0. -/
def Family.Legal : Family → ℝ → ℝ → Prop
  | .logNormal, _, sigma => 0 < sigma
  | _, a, b => 0 < a ∧ 0 < b

/-- **Theorem 5** of offsets_mixtures.rst. Without truncation, with an exact failure (`x₁` the first), and with every
unit found failed and every interval ending after `x₁`, the likelihood of a Weibull, LogNormal, LogLogistic or Gamma
with an offset has no upper limit: above every number there is a member with its offset before `x₁`. -/
theorem offset_no_upper_limit (fam : Family) {rows : List OffRow} {x₁ : ℝ} (hr : ∀ r ∈ rows, r.Fits x₁)
    (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁) (M : ℝ) :
    ∃ a b g : ℝ, fam.Legal a b ∧ g < x₁ ∧ M < offLik (fam.F a b) (fam.f a b) rows g := by
  have still {a b : ℝ} (h : SteepAtStart (fam.F a b) (fam.f a b)) (hl : fam.Legal a b) :
      ∃ a b g : ℝ, fam.Legal a b ∧ g < x₁ ∧ M < offLik (fam.F a b) (fam.f a b) rows g := by
    obtain ⟨g, hg, hM⟩ := (((offset_steep_no_limit h hr h1).eventually_gt_atTop M).and
      self_mem_nhdsWithin).exists
    exact ⟨a, b, g, hl, hM, hg⟩
  cases fam with
  | weibull => exact still (weibull_steep one_pos one_half_pos one_half_lt_one) ⟨one_pos, one_half_pos⟩
  | logLogistic => exact still (loglogistic_steep one_pos one_half_pos one_half_lt_one) ⟨one_pos, one_half_pos⟩
  | gamma => exact still (gamma_steep one_half_pos one_half_lt_one one_pos) ⟨one_half_pos, one_pos⟩
  | logNormal =>
    obtain ⟨q, hq, h0⟩ := (((offset_lognormal_no_limit hr h1).eventually_gt_atTop M).and
      (eventually_gt_atTop 0)).exists
    exact ⟨0, q, x₁ - exp (-q), h0, by linarith [exp_pos (-q)], hq⟩

/-- **Theorem 5**, as the package says it: no best answer exists on such data. -/
theorem offset_no_best_answer (fam : Family) {rows : List OffRow} {x₁ : ℝ} (hr : ∀ r ∈ rows, r.Fits x₁)
    (h1 : ∃ r ∈ rows, r.seen = .failedAt x₁) :
    ¬ ∃ a b g : ℝ, fam.Legal a b ∧ g < x₁ ∧ ∀ a' b' g' : ℝ, fam.Legal a' b' → g' < x₁ →
      offLik (fam.F a' b') (fam.f a' b') rows g' ≤ offLik (fam.F a b) (fam.f a b) rows g := by
  rintro ⟨a, b, g, -, -, h⟩
  obtain ⟨a', b', g', hl, hg, hM⟩ := offset_no_upper_limit fam hr h1 (offLik (fam.F a b) (fam.f a b) rows g)
  exact absurd (h a' b' g' hl hg) (not_le.mpr hM)

end Surpyval.OffsetsMixturesNoBest

#print axioms Surpyval.OffsetsMixturesNoBest.offset_steep_no_limit
#print axioms Surpyval.OffsetsMixturesNoBest.offset_lognormal_no_limit
#print axioms Surpyval.OffsetsMixturesNoBest.offset_no_upper_limit
#print axioms Surpyval.OffsetsMixturesNoBest.offset_no_best_answer
