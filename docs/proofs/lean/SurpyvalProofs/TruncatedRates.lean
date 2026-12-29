import SurpyvalProofs.TruncatedGather
import SurpyvalProofs.GeneralLogConcave

/-!
# How fast the laws of truncated.rst rise and fall

What Theorems 1 and 5 of `docs/proofs/truncated.rst` need of a law, and that the page's four have it.

`rev z` is the density over the chance to have failed, `haz z` the hazard. `Tame`: the log of the density is
concave with its top at `0`, and neither rate outruns the log of the chance that it is the slope of.
`OwnEnd`: below `0` the first rate grows at most in proportion to the distance. The law of the largest value
does not have that, which is why the GumbelLEV has a condition of its own.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRates

open TruncatedDefinitions TruncatedGather GeneralLogConcave

/-- The density over the chance to have failed. -/
noncomputable def rev (L : Law) (z : ℝ) : ℝ := L.f z / L.F z

/-- The hazard. -/
noncomputable def haz (L : Law) (z : ℝ) : ℝ := L.f z / (1 - L.F z)

structure Tame (L : Law) : Prop where
  shape : ∃ ψ, LogConcaveLaw L.F L.f ψ ∧ ψ 0 = 0
  left : ∃ K, 0 < K ∧ ∀ z' z, z' ≤ z → z ≤ 0 → rev L z' ≤ K * (rev L z + (log (L.F z) - log (L.F z')))
  right : ∃ K, 0 < K ∧ ∀ z z', 0 ≤ z → z ≤ z' → haz L z' ≤ K * (haz L z + (log (1 - L.F z) - log (1 - L.F z')))

def OwnEnd (L : Law) : Prop := ∃ K, 0 < K ∧ ∀ z t, z ≤ 0 → 0 ≤ t → rev L (z - t) ≤ K * (rev L z + t)

variable {L : Law}

lemma rev_pos (z : ℝ) : 0 < rev L z := div_pos (L.pos z) (L.F_pos z)
lemma haz_pos (z : ℝ) : 0 < haz L z := div_pos (L.pos z) (sub_pos.mpr (L.F_lt_one z))

lemma rev_flip (z : ℝ) : rev L.flip z = haz L (-z) := rfl
lemma haz_flip (z : ℝ) : haz L.flip z = rev L (-z) := by simp [haz, rev, Law.flip]

lemma Tame.flip (h : Tame L) : Tame L.flip where
  shape := by
    obtain ⟨ψ, h1, h2⟩ := h.shape
    exact ⟨_, h1.flip, by simp [h2]⟩
  left := by
    obtain ⟨K, hK, h⟩ := h.right
    refine ⟨K, hK, fun z' z h1 h2 => ?_⟩
    exact h (-z) (-z') (by linarith) (by linarith)
  right := by
    obtain ⟨K, hK, h⟩ := h.left
    refine ⟨K, hK, fun z z' h1 h2 => ?_⟩
    have := h (-z') (-z) (by linarith) (by linarith)
    rw [haz_flip, haz_flip]
    simp only [Law.flip, sub_sub_cancel]
    exact this

/-- The rate falls as `z` rises. -/
lemma Tame.rev_anti (h : Tame L) : Antitone (rev L) := by
  obtain ⟨ψ, hc, -⟩ := h.shape
  refine antitone_of_hasDerivAt_nonpos (fun z => (hc.hasDeriv_log_below z).2) fun z => ?_
  exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (L.pos z).le (by linarith [(hc.below z).1])) (sq_nonneg _)

lemma Tame.haz_mono (h : Tame L) : Monotone (haz L) := fun x y hxy => by
  have := h.flip.rev_anti (neg_le_neg hxy)
  simpa [rev_flip] using this

lemma hasDeriv_logF (z : ℝ) : HasDerivAt (fun z => log (L.F z)) (rev L z) z := (L.deriv z).log (L.F_pos z).ne'

/-- The log of the chance falls at least at the rate at the upper end. -/
lemma Tame.logF_falls (h : Tame L) {z' z : ℝ} (hz : z' ≤ z) : rev L z * (z - z') ≤ log (L.F z) - log (L.F z') := by
  rcases hz.eq_or_lt with rfl | hz
  · simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun z => log (L.F z)) (rev L) hz
      (fun x _ => (hasDeriv_logF x).continuousAt.continuousWithinAt) fun x _ => hasDeriv_logF x
    have h1 := h.rev_anti hc.2.le
    rw [e, le_div_iff₀ (by linarith)] at h1
    exact h1

lemma Tame.steep (h : Tame L) : L.Steep where
  left := ⟨rev L 0, rev_pos 0, fun z hz => by
    have := h.rev_anti hz
    rwa [rev, rev, le_div_iff₀ (L.F_pos z)] at this⟩
  right := ⟨haz L 0, haz_pos 0, fun z hz => by
    have := h.haz_mono hz
    rwa [haz, haz, le_div_iff₀ (sub_pos.mpr (L.F_lt_one z))] at this⟩

/-- The density rises up to `0` and falls from there on. -/
lemma Tame.falls (h : Tame L) : AntitoneOn L.f (Ici 0) := by
  obtain ⟨ψ, hc, h0⟩ := h.shape
  refine antitoneOn_of_deriv_nonpos (convex_Ici 0) L.cont.continuousOn (fun z _ => (hc.slope z).differentiableAt.differentiableWithinAt) fun z hz => ?_
  rw [interior_Ici] at hz
  rw [(hc.slope z).deriv]
  exact mul_nonpos_of_nonneg_of_nonpos (L.pos z).le (h0 ▸ hc.falls (le_of_lt hz))

lemma Tame.rises (h : Tame L) : MonotoneOn L.f (Iic 0) := fun x hx y hy hxy => by
  have := h.flip.falls (show -y ∈ Ici (0 : ℝ) by simpa using hy) (show -x ∈ Ici (0 : ℝ) by simpa using hx) (neg_le_neg hxy)
  simpa [Law.flip] using this

/-- Lemma 3 of the page: beside a point at or above the top a stretch of at most `1` has a fixed share of the density there. -/
lemma Tame.beside_least (h : Tame L) {z t : ℝ} (hz : 0 ≤ z) (ht : 0 ≤ t) (ht1 : t ≤ 1) : min 1 (L.f (-1) / L.f 0) * L.f z * t ≤ L.F z - L.F (z - t) := by
  have key : ∀ u ∈ Icc (z - t) z, min 1 (L.f (-1) / L.f 0) * L.f z ≤ L.f u := fun u hu => by
    have pz := L.pos z
    rcases le_total 0 u with h0 | h0
    · calc _ ≤ 1 * L.f z := by gcongr; exact min_le_left _ _
        _ ≤ L.f u := by rw [one_mul]; exact h.falls h0 (mem_Ici.mpr hz) hu.2
    · calc _ ≤ L.f (-1) / L.f 0 * L.f 0 := by
            have := h.falls (mem_Ici.mpr le_rfl) (mem_Ici.mpr hz) hz
            have h1 := (div_pos (L.pos (-1)) (L.pos 0)).le
            exact mul_le_mul (min_le_right _ _) this pz.le h1
        _ = L.f (-1) := div_mul_cancel₀ _ (L.pos 0).ne'
        _ ≤ L.f u := h.rises (mem_Iic.mpr (by norm_num)) (mem_Iic.mpr h0) (by linarith [hu.1])
  rcases ht.eq_or_lt with rfl | ht
  · simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope L.F L.f (show z - t < z by linarith) L.cont_F.continuousOn fun x _ => L.deriv x
    have h1 := key c ⟨hc.1.le, hc.2.le⟩
    rw [e, sub_sub_cancel, le_div_iff₀ ht] at h1
    exact h1

lemma Tame.beside (h : Tame L) : ∃ k, 0 < k ∧ ∀ z t, 0 ≤ z → 0 ≤ t → t ≤ 1 → k * L.f z * t ≤ L.F z - L.F (z - t) :=
  ⟨min 1 (L.f (-1) / L.f 0), lt_min one_pos (div_pos (L.pos _) (L.pos _)), fun _ _ hz ht ht1 => h.beside_least hz ht ht1⟩

/-! ## The four laws -/

lemma _root_.Surpyval.TruncatedDefinitions.Law.ext' {L M : Law} (h1 : ∀ z, L.F z = M.F z) (h2 : ∀ z, L.f z = M.f z) : L = M := by
  cases L; cases M
  obtain rfl := funext h1
  obtain rfl := funext h2
  rfl

lemma largest_eq : largest = smallest.flip :=
  Law.ext' (fun z => by simp [largest, smallest, Law.flip]) fun z => rfl

lemma normal_shape : LogConcaveLaw normal.F normal.f fun z => -z where
  density := normal.deriv
  slope z := by
    have h : HasDerivAt bell (bell z * -z) z := by
      have := (((hasDerivAt_pow 2 z).neg.div_const 2).exp)
      refine this.congr_deriv ?_
      simp only [bell]; push_cast; simp only [Pi.neg_apply]; ring
    exact (h.div_const allArea).congr_deriv (by simp only [normal]; ring)
  pos := normal.pos
  falls _ _ h := neg_le_neg h
  low := normal.low
  high := normal.high

lemma rev_normal (z : ℝ) : rev normal z = hazN (-z) := by
  have := allArea_pos.ne'
  simp only [rev, normal, hazN, ← area_eq_tail, bell_neg]
  field_simp

lemma haz_normal (z : ℝ) : haz normal z = hazN z := by
  have h := allArea_pos.ne'
  have e : 1 - area z / allArea = tailN z / allArea := by unfold tailN; field_simp
  simp only [haz, normal, hazN, e]
  field_simp

/-- The normal hazard rises by at most the distance. -/
lemma hazN_lipschitz {x y : ℝ} (h : x ≤ y) : hazN y ≤ hazN x + (y - x) := by
  have : Monotone fun z => z - hazN z := monotone_of_hasDerivAt_nonneg (fun z => (hasDerivAt_id z).sub (hasDeriv_hazN z)) fun z => by
    have := (hazN_slope z).2; simp only [Pi.zero_apply]; linarith
  have := this h
  simp only at this; linarith

lemma normal_flip : normal.flip = normal := Law.ext' (fun z => by
    have h := allArea_pos.ne'
    simp only [Law.flip, normal, area_eq_tail (-z), neg_neg]; unfold tailN; field_simp; ring) fun z => by simp [Law.flip, normal, bell_neg]

lemma normal_ownEnd : OwnEnd normal := ⟨1, one_pos, fun z t _ ht => by
  rw [rev_normal, rev_normal, one_mul]
  have := hazN_lipschitz (show -z ≤ -(z - t) by linarith)
  linarith⟩

lemma normal_tame : Tame normal := by
  have right : ∃ K, 0 < K ∧ ∀ z z', 0 ≤ z → z ≤ z' → haz normal z' ≤ K * (haz normal z + (log (1 - normal.F z) - log (1 - normal.F z'))) := by
    have p := hazN_pos 0
    refine ⟨1 + 1 / hazN 0, by positivity, fun z z' h1 h2 => ?_⟩
    -- the log of the tail falls at least at the rate `hazN 0`
    have fall : hazN 0 * (z' - z) ≤ log (1 - normal.F z) - log (1 - normal.F z') := by
      rcases h2.eq_or_lt with rfl | h2
      · simp
      · have d : ∀ x, HasDerivAt (fun x => log (1 - normal.F x)) (-haz normal x) x := fun x =>
          (((normal.deriv x).const_sub 1).log (sub_pos.mpr (normal.F_lt_one x)).ne').congr_deriv (by unfold haz; ring)
        obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope _ _ h2 (fun x _ => (d x).continuousAt.continuousWithinAt) fun x _ => d x
        have h3 := hazN_mono.monotone (h1.trans hc.1.le)
        rw [← haz_normal c] at h3
        have h4 : haz normal c * (z' - z) = log (1 - normal.F z) - log (1 - normal.F z') := by
          have : z' - z ≠ 0 := by linarith
          field_simp at e; linarith
        rw [← h4]; exact mul_le_mul_of_nonneg_right h3 (by linarith)
    have h3 := hazN_lipschitz h2
    rw [haz_normal, haz_normal]
    have h4 : z' - z ≤ 1 / hazN 0 * (log (1 - normal.F z) - log (1 - normal.F z')) := by
      rw [one_div, ← div_eq_inv_mul, le_div_iff₀ p]; linarith
    have h5 : 0 ≤ log (1 - normal.F z) - log (1 - normal.F z') := (mul_nonneg p.le (by linarith)).trans fall
    have h6 : 0 < 1 / hazN 0 * hazN z := mul_pos (by positivity) (hazN_pos z)
    nlinarith
  refine ⟨⟨_, normal_shape, neg_zero⟩, ?_, right⟩
  obtain ⟨K, hK, h⟩ := right
  refine ⟨K, hK, fun z' z h1 h2 => ?_⟩
  have := h (-z) (-z') (by linarith) (by linarith)
  rw [haz_normal, haz_normal, ← rev_normal, ← rev_normal] at this
  have e : ∀ x, 1 - normal.F (-x) = normal.F x := fun x => by
    have := congrArg (fun L => L.F x) normal_flip
    simpa [Law.flip] using this
  rwa [e, e] at this

lemma logistic_shape : LogConcaveLaw logistic.F logistic.f fun z => 1 - 2 * (1 + exp (-z))⁻¹ := by
  have h := logistic_law
  have e1 : (fun z : ℝ => (1 + exp (-z))⁻¹) = logistic.F := by funext z; simp [logistic]
  have e2 : (fun z : ℝ => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)) = logistic.f := by
    funext z; simp only [logistic]; have : 0 < 1 + exp (-z) := by positivity
    field_simp; ring
  rwa [e1, e2] at h

lemma rev_logistic (z : ℝ) : rev logistic z = exp (-z) / (1 + exp (-z)) := by
  simp only [rev, logistic]; have : 0 < 1 + exp (-z) := by positivity
  field_simp

lemma haz_logistic (z : ℝ) : haz logistic z = 1 / (1 + exp (-z)) := by
  have : 0 < 1 + exp (-z) := by positivity
  have h2 := exp_pos (-z)
  have e : 1 - 1 / (1 + exp (-z)) = exp (-z) / (1 + exp (-z)) := by field_simp; ring
  simp only [haz, logistic, e]
  field_simp

/-- A rate that is at most `1` and at least `k` meets both conditions. -/
lemma of_bounded {r x k : ℝ} (hk : 0 < k) (h1 : r ≤ 1) {s : ℝ} (h2 : k ≤ s) (hx : 0 ≤ x) : r ≤ 1 / k * (s + x) := by
  rw [one_div, ← div_eq_inv_mul, le_div_iff₀ hk]
  nlinarith

lemma logistic_tame : Tame logistic := by
  refine ⟨⟨_, logistic_shape, by norm_num⟩, ⟨1 / (1 / 2), by norm_num, fun z' z h1 h2 => ?_⟩, ⟨1 / (1 / 2), by norm_num, fun z z' h1 h2 => ?_⟩⟩
  · refine of_bounded (by norm_num) ?_ ?_ (sub_nonneg.mpr (log_le_log (logistic.F_pos _) (logistic.mono.monotone h1)))
    · rw [rev_logistic]; exact (div_le_one (by positivity)).mpr (by linarith [exp_pos (-z')])
    · rw [rev_logistic, div_le_div_iff₀ (by norm_num) (by positivity)]
      have : 1 ≤ exp (-z) := one_le_exp (by linarith)
      linarith
  · refine of_bounded (by norm_num) ?_ ?_ (sub_nonneg.mpr (log_le_log (sub_pos.mpr (logistic.F_lt_one _)) (by linarith [logistic.mono.monotone h2])))
    · rw [haz_logistic]; exact (div_le_one (by positivity)).mpr (by linarith [exp_pos (-z')])
    · rw [haz_logistic, div_le_div_iff₀ (by norm_num) (by positivity)]
      have : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
      linarith

lemma smallest_shape : LogConcaveLaw smallest.F smallest.f fun z => 1 - exp z := by
  have h := sev_law
  have e : (fun z : ℝ => exp (z - exp z)) = smallest.f := by funext z; simp only [smallest]; rw [sub_eq_add_neg, exp_add]
  rwa [e] at h

lemma haz_smallest (z : ℝ) : haz smallest z = exp z := by
  have := exp_pos (-exp z)
  simp only [haz, smallest, sub_sub_cancel]; field_simp

lemma rev_smallest_le (z : ℝ) : rev smallest z ≤ 1 := by
  have h0 : 0 < 1 - exp (-exp z) := by simpa [smallest] using smallest.F_pos z
  simp only [rev, smallest]
  rw [div_le_one h0]
  have h1 := add_one_le_exp (exp z)
  have h2 := exp_pos (-exp z)
  have h3 : exp (exp z) * exp (-exp z) = 1 := by rw [← exp_add]; simp
  nlinarith

lemma le_rev_smallest {z : ℝ} (hz : z ≤ 0) : exp (-1) ≤ rev smallest z := by
  obtain ⟨⟨k, hk, h⟩, -⟩ := smallest_steep
  have h0 : 0 < 1 - exp (-exp z) := by simpa [smallest] using smallest.F_pos z
  simp only [rev, smallest]
  rw [le_div_iff₀ h0]
  have h1 : exp z ≤ 1 := exp_le_one_iff.mpr hz
  have h2 : 1 - exp (-exp z) ≤ exp z := by have := add_one_le_exp (-exp z); linarith
  have h3 : exp (-1) ≤ exp (-exp z) := exp_le_exp.mpr (by linarith)
  calc exp (-1) * (1 - exp (-exp z)) ≤ exp (-exp z) * exp z := mul_le_mul h3 h2 h0.le (exp_pos _).le
    _ = _ := mul_comm _ _

lemma smallest_tame : Tame smallest := by
  refine ⟨⟨_, smallest_shape, by norm_num⟩, ⟨1 / exp (-1), by positivity, fun z' z h1 h2 => ?_⟩, ⟨1, one_pos, fun z z' h1 h2 => ?_⟩⟩
  · exact of_bounded (exp_pos _) (rev_smallest_le _) (le_rev_smallest h2) (sub_nonneg.mpr (log_le_log (smallest.F_pos _) (smallest.mono.monotone h1)))
  · rw [haz_smallest, haz_smallest]
    simp only [smallest, sub_sub_cancel, log_exp]; linarith

lemma largest_tame : Tame largest := largest_eq ▸ smallest_tame.flip

lemma _root_.Surpyval.TruncatedDefinitions.Family.tame : ∀ F : Family, Tame F.law
  | .normal => normal_tame
  | .logistic => logistic_tame
  | .smallest => smallest_tame
  | .largest => largest_tame

lemma logistic_ownEnd : OwnEnd logistic := ⟨1 / (1 / 2), by norm_num, fun z t hz ht => by
  refine of_bounded (by norm_num) ?_ ?_ ht
  · rw [rev_logistic]; exact (div_le_one (by positivity)).mpr (by linarith [exp_pos (-(z - t))])
  · rw [rev_logistic, div_le_div_iff₀ (by norm_num) (by positivity)]
    have : 1 ≤ exp (-z) := one_le_exp (by linarith)
    linarith⟩

lemma smallest_ownEnd : OwnEnd smallest := ⟨1 / exp (-1), by positivity, fun z _ hz ht =>
  of_bounded (exp_pos _) (rev_smallest_le _) (le_rev_smallest hz) ht⟩

/-- Every law of the page but that of the largest value. -/
lemma _root_.Surpyval.TruncatedDefinitions.Family.ownEnd : ∀ F : Family, F ≠ .largest → OwnEnd F.law
  | .normal, _ => normal_ownEnd
  | .logistic, _ => logistic_ownEnd
  | .smallest, _ => smallest_ownEnd
  | .largest, h => absurd rfl h

end Surpyval.TruncatedRates
