import SurpyvalProofs.RepairPeaks
import SurpyvalProofs.RepairOnce

/-!
# Imperfect repair: data with two peaks (`docs/proofs/repair.rst`, Theorem 6)

No covariates, a Weibull life, no failure tied. `slopeOne q` is `S(q)` of the page: the slope of `P` in the shape `b` at `b = 1`. Where it has
opposite signs at `q = 0` and `q = 1` there is a wall between: a repair at which no likelihood is above that of a constant rate.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairTwoPeaks

open RepairAges RepairRows Rows RepairBest RepairAra RepairNone RepairProfile RepairKijima RepairKijimaBest RepairOnce RepairPeaks GeneralBest

variable {ι : Type*} [Fintype ι] {S : Rows ι 0}

/-- `S(q)` of the page. (`0 log 0` is 0 in Lean too.) -/
noncomputable def slopeOne (S : Rows ι 0) (q : ℝ) : ℝ :=
  ∑ r with S.fail r = true, log (S.u r q) -
    fails S / (∑ r, S.x r) * ∑ r, (S.u r q * log (S.u r q) - S.v r q * log (S.v r q) - S.x r)

lemma sum_x_pos (h : S.Legal) : 0 < ∑ r, S.x r := by
  obtain ⟨r, -⟩ := h.some_fail
  exact sum_pos' (fun r _ => h.x_nonneg r) ⟨S.first r, mem_univ _, h.first_pos r⟩

lemma hasDeriv_rpow_one {v : ℝ} (hv : 0 ≤ v) : HasDerivAt (fun b : ℝ => v ^ b) (v * log v) 1 := by
  rcases hv.eq_or_lt with rfl | h0
  · rw [zero_mul]
    refine (hasDerivAt_const (1 : ℝ) (0 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds one_pos] with b (hb : 0 < b)
    exact zero_rpow hb.ne'
  · have := (hasStrictDerivAt_const_rpow h0 1).hasDerivAt
    rwa [rpow_one] at this

/-- **Theorem 6** of repair.rst: `S(q)` is the slope of `P` in the shape at the shape 1. -/
theorem slope_at_one (h : S.Legal) {q : ℝ} (hq : 0 ≤ q) : HasDerivAt (fun b => profile S one q b) (slopeOne S q) 1 := by
  have hX := sum_x_pos h
  have hJ1 : ∑ r, S.J r q 1 = ∑ r, S.x r := sum_congr rfl fun r _ => by simp [Rows.J, Rows.u]
  have d1 : HasDerivAt (fun b => ∑ r, S.J r q b)
      (∑ r, (S.u r q * log (S.u r q) - S.v r q * log (S.v r q) - S.x r)) 1 := by
    refine HasDerivAt.fun_sum fun r _ => ?_
    have h1 := ((hasDeriv_rpow_one (h.u_nonneg r hq)).sub (hasDeriv_rpow_one (h.v_nonneg r hq))).div (hasDerivAt_id (1 : ℝ)) one_ne_zero
    refine h1.congr_deriv ?_
    simp [Rows.u]
  have e : (fun b => profile S one q b) = fun b => (b - 1) * ∑ r with S.fail r = true, log (S.u r q) - fails S * log (∑ r, S.J r q b) +
      fails S * log (fails S) - fails S := by
    funext b
    simp only [profile, univ_unique, sum_singleton, groupTerm, groupFails_one, groupJ_one, fails]
  rw [e]
  have h2 : HasDerivAt (fun b : ℝ => (b - 1) * ∑ r with S.fail r = true, log (S.u r q)) (1 * ∑ r with S.fail r = true, log (S.u r q)) 1 :=
    ((hasDerivAt_id (1 : ℝ)).sub_const 1).mul_const _
  have h3 := ((h2.sub ((d1.log (by rw [hJ1]; exact hX.ne')).const_mul (fails S : ℝ))).add_const (fails S * log (fails S) : ℝ)).sub_const
    (fails S : ℝ)
  refine h3.congr_deriv ?_
  rw [hJ1, slopeOne]; ring

lemma continuousOn_slopeOne (h : S.Legal) (ht : ¬S.Tied) : ContinuousOn (slopeOne S) (Set.Ici 0) := by
  intro q hq
  refine ContinuousAt.continuousWithinAt ?_
  have hu : ∀ r, 0 < S.u r q := fun r => h.u_pos (h.x_pos ht r) hq
  have c1 : ContinuousAt (fun q => ∑ r with S.fail r = true, log (S.u r q)) q :=
    tendsto_finsetSum _ fun r _ => ((h.continuous_u r).continuousAt.log (hu r).ne').tendsto
  have c2 : Continuous fun q => ∑ r, (S.u r q * log (S.u r q) - S.v r q * log (S.v r q) - S.x r) :=
    continuous_finsetSum _ fun r _ =>
      ((continuous_mul_log.comp (h.continuous_u r)).sub (continuous_mul_log.comp (h.continuous_v r))).sub continuous_const
  exact c1.sub (continuousAt_const.mul c2.continuousAt)

/-- `H` of the page: the log-likelihood of a constant rate. -/
noncomputable def flatHeight (S : Rows ι 0) : ℝ := fails S * log (fails S / ∑ r, S.x r) - fails S

lemma profile_one (h : S.Legal) {q : ℝ} (hq : 0 ≤ q) : profile S one q 1 = flatHeight S := by
  refine le_antisymm ?_ ?_
  · rw [← scaled_best h (good_one h) hq one_pos]
    have := (exponential_height h q).1 (bestScale S one (q, 1) (), 0)
    rw [logLik_one] at this
    exact this
  · have := (exponential_height h q).2
    rw [flatHeight, ← this, logLik_one]
    exact scaled_le_profile h (good_one h) hq one_pos _

lemma logLik_le_profile (h : S.Legal) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) (θ : ℝ × (Fin 0 → ℝ)) : S.logLik q b θ ≤ profile S one q b := by
  rw [logLik_one]; exact scaled_le_profile h (good_one h) hq hb _

lemma exists_logLik_eq (h : S.Legal) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) : ∃ θ, S.logLik q b θ = profile S one q b :=
  ⟨(bestScale S one (q, b) (), 0), by rw [logLik_one, ← scaled_best h (good_one h) hq hb]; rfl⟩

/-- **Theorem 6** of repair.rst: the best shape is 1 exactly where `S(q) = 0`; ... -/
theorem best_shape_one (h : S.Legal) {q : ℝ} (hq : 0 ≤ q) : (∀ b, 0 < b → profile S one q b ≤ profile S one q 1) ↔ slopeOne S q = 0 := by
  have := highest_iff_slope isOpen_Ioi (profile_strictConcave h (good_one h) hq) (fun b hb => (profile_slope h (good_one h) hq hb).1)
    (Set.mem_Ioi.2 one_pos)
  rw [← (profile_slope h (good_one h) hq one_pos).1.unique (slope_at_one h hq), ← this]
  exact ⟨fun h => ⟨Set.mem_Ioi.2 one_pos, fun b hb => h b hb⟩, fun h b hb => h.2 b hb⟩

/-- ... at such a repair no likelihood is above that of a constant rate, ... -/
lemma wall_low (h : S.Legal) {q : ℝ} (hq : 0 ≤ q) (h0 : slopeOne S q = 0) {b : ℝ} (hb : 0 < b) (θ : ℝ × (Fin 0 → ℝ)) :
    S.logLik q b θ ≤ flatHeight S :=
  (logLik_le_profile h hq hb θ).trans (((best_shape_one h hq).2 h0 b hb).trans (profile_one h hq).le)

/-- ... and at every other some likelihood is. -/
lemma above_wall (h : S.Legal) {q : ℝ} (hq : 0 ≤ q) (h0 : slopeOne S q ≠ 0) : ∃ b, 0 < b ∧ ∃ θ, flatHeight S < S.logLik q b θ := by
  by_contra hcon
  push Not at hcon
  refine h0 ((best_shape_one h hq).1 fun b hb => ?_)
  obtain ⟨θ, hθ⟩ := exists_logLik_eq h hq hb
  rw [← hθ, profile_one h hq]
  exact hcon b hb θ

lemma exists_wall (h : S.Legal) (ht : ¬S.Tied) (hS : slopeOne S 0 * slopeOne S 1 < 0) :
    ∃ q ∈ Set.Ioo (0 : ℝ) 1, slopeOne S q = 0 ∧ slopeOne S 0 ≠ 0 ∧ slopeOne S 1 ≠ 0 := by
  have hc := (continuousOn_slopeOne h ht).mono (Set.Icc_subset_Ici_self : Set.Icc (0 : ℝ) 1 ⊆ _)
  have n0 : slopeOne S 0 ≠ 0 := fun e => by rw [e, zero_mul] at hS; exact lt_irrefl _ hS
  have n1 : slopeOne S 1 ≠ 0 := fun e => by rw [e, mul_zero] at hS; exact lt_irrefl _ hS
  rcases lt_or_gt_of_ne n0 with h1 | h1
  · have h2 : 0 < slopeOne S 1 := pos_of_mul_neg_right hS h1.le
    obtain ⟨q, hq, e⟩ := intermediate_value_Ioo zero_le_one hc ⟨h1, h2⟩
    exact ⟨q, hq, e, n0, n1⟩
  · have h2 : slopeOne S 1 < 0 := neg_of_mul_neg_right hS h1.le
    obtain ⟨q, hq, e⟩ := intermediate_value_Ioo' zero_le_one hc ⟨h2, h1⟩
    exact ⟨q, hq, e, n0, n1⟩

/-- A highest point over the repairs of `K₁`, all of `K` on its side of the wall, is a peak among those of `K`. -/
lemma peak_of_best {K K₁ B : Set ℝ} {P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ))} (hP : P ∈ S.Dom K₁ B) (hK : K₁ ∈ 𝓝[K] P.1)
    (hbest : ∀ P' ∈ S.Dom K₁ B, S.logLik P'.1 P'.2.1 P'.2.2 ≤ S.logLik P.1 P.2.1 P.2.2) :
    IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom K B) P := by
  have c : Tendsto (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => P.1) (𝓝[S.Dom K B] P) (𝓝[K] P.1) :=
    tendsto_nhdsWithin_iff.2 ⟨(continuous_fst.tendsto _).mono_left nhdsWithin_le_nhds, by
      filter_upwards [self_mem_nhdsWithin] with X hX; exact hX.1⟩
  filter_upwards [c.eventually hK, self_mem_nhdsWithin] with X h1 h2
  exact hbest X ⟨h1, h2.2⟩

/-- The highest point over a closed range of repairs that ends at the wall is not at the wall. -/
lemma best_off_wall (h : S.Legal) (ht : ¬S.Tied) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q) (h1 : ∀ q ∈ K, ¬S.OneAge q)
    {w : ℝ} (hw : slopeOne S w = 0) (hw0 : 0 ≤ w) {q₀ : ℝ} (hq₀ : q₀ ∈ K) (h0 : slopeOne S q₀ ≠ 0) :
    ∃ P ∈ S.Dom K (Set.Ioi 0), P.1 ≠ w ∧ flatHeight S < S.logLik P.1 P.2.1 P.2.2 ∧
      ∀ P' ∈ S.Dom K (Set.Ioi 0), S.logLik P'.1 P'.2.1 P'.2.2 ≤ S.logLik P.1 P.2.1 P.2.2 := by
  obtain ⟨P, hP, hbest⟩ := best_on h ht (not_separates h) hK ⟨q₀, hq₀⟩ hK0 h1
  obtain ⟨b, hb, θ, hlt⟩ := above_wall h (hK0 q₀ hq₀) h0
  have h2 := hlt.trans_le (hbest (q₀, b, θ) ((dom_of_untied h ht hK0).2 ⟨hq₀, hb⟩))
  refine ⟨P, hP, fun e => ?_, h2, hbest⟩
  have := wall_low h hw0 hw (((dom_of_untied h ht hK0).1 hP).2) P.2.2
  rw [← e] at this
  linarith

/-- **Theorem 6** of repair.rst, of rows, for ARA: two peaks, one on each side of a repair `w` at which every likelihood is below both. -/
theorem two_peaks_ara (h : S.Legal) (ht : ¬S.Tied) (h1 : ∀ q ∈ Set.Icc (0 : ℝ) 1, ¬S.OneAge q) (hS : slopeOne S 0 * slopeOne S 1 < 0) :
    ∃ w ∈ Set.Ioo (0 : ℝ) 1, ∃ P ∈ S.Dom (Set.Icc 0 1) (Set.Ioi 0), ∃ P' ∈ S.Dom (Set.Icc 0 1) (Set.Ioi 0), P.1 < w ∧ w < P'.1 ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom (Set.Icc 0 1) (Set.Ioi 0)) P ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom (Set.Icc 0 1) (Set.Ioi 0)) P' ∧
      ∀ b, 0 < b → ∀ θ, S.logLik w b θ < S.logLik P.1 P.2.1 P.2.2 ∧ S.logLik w b θ < S.logLik P'.1 P'.2.1 P'.2.2 := by
  obtain ⟨w, hw, e, n0, n1⟩ := exists_wall h ht hS
  obtain ⟨P, hP, hne, hlt, hb⟩ := best_off_wall h ht (K := Set.Icc 0 w) isCompact_Icc (fun q hq => hq.1)
    (fun q hq => h1 q ⟨hq.1, hq.2.trans hw.2.le⟩) e hw.1.le ⟨le_rfl, hw.1.le⟩ n0
  obtain ⟨P', hP', hne', hlt', hb'⟩ := best_off_wall h ht (K := Set.Icc w 1) isCompact_Icc (fun q hq => hw.1.le.trans hq.1)
    (fun q hq => h1 q ⟨hw.1.le.trans hq.1, hq.2⟩) e hw.1.le ⟨hw.2.le, le_rfl⟩ n1
  have l1 : P.1 < w := lt_of_le_of_ne hP.1.2 hne
  have l2 : w < P'.1 := lt_of_le_of_ne hP'.1.1 (Ne.symm hne')
  refine ⟨w, hw, P, ⟨⟨hP.1.1, hP.1.2.trans hw.2.le⟩, hP.2⟩, P', ⟨⟨hw.1.le.trans hP'.1.1, hP'.1.2⟩, hP'.2⟩, l1, l2, ?_, ?_,
    fun b hb θ => ⟨(wall_low h hw.1.le e hb θ).trans_lt hlt, (wall_low h hw.1.le e hb θ).trans_lt hlt'⟩⟩
  · refine peak_of_best hP ?_ hb
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds l1)] with q h3 h4
    exact ⟨h3.1, le_of_lt h4⟩
  · refine peak_of_best hP' ?_ hb'
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Ioi_mem_nhds l2)] with q h3 h4
    exact ⟨le_of_lt h4, h3.2⟩

/-! ## Kijima I and II -/

/-- What Kijima I and II have beside `Rows.Legal`: from a minimal repair on, a row after a failure starts no younger than the item's first gap. -/
def Old (S : Rows ι 0) : Prop := ∀ r, 0 < S.d r → S.x (S.first r) ≤ S.v r 1

omit [Fintype ι] in
/-- Where an item failed twice, one age explains the data at no repair from the minimal one on. -/
lemma no_oneAge_of_twice (h : S.Legal) (ht : ¬S.Tied) (hO : Old S) (h2 : Twice S) {q : ℝ} (hq : 1 ≤ q) : ¬S.OneAge q := by
  rintro ⟨θ, h1, -⟩
  obtain ⟨s, hs, hd⟩ := h2
  have e1 := h1 s hs
  have e2 := h1 _ (h.fails s hs)
  rw [eta_none] at e1 e2
  have hx1 := h.first_pos s
  have hx := h.x_pos ht s
  have hv : S.x (S.first s) ≤ S.v s q := (hO s hd).trans (h.v_mono s (Set.mem_Ici.2 zero_le_one) (Set.mem_Ici.2 (by linarith)) hq)
  rw [h.u_first, ← e1] at e2
  have := log_lt_log hx1 (show S.x (S.first s) < S.u s q by rw [Rows.u]; linarith)
  linarith

/-- Where no item failed twice, one age explains the data at some repair only if it does at the perfect one. -/
lemma oneAge_zero_of_once (h : S.Legal) (h2 : ¬Twice S) {q : ℝ} (hq : 0 ≤ q) (h1 : S.OneAge q) : S.OneAge 0 := by
  obtain ⟨θ, h3, h4⟩ := h1
  have hx := h.x_pos (untied_of_once h h2)
  refine ⟨θ, fun r hr => ?_, fun r => ?_⟩
  · have hd : S.d r = 0 := Nat.eq_zero_of_not_pos fun hd => h2 ⟨r, hr, hd⟩
    rw [← h3 r hr, Rows.u, Rows.u, (h.start r hd).2, (h.start r hd).2]
  · refine (log_le_log (h.u_pos (hx r) le_rfl) ?_).trans (h4 r)
    exact add_le_add_left (h.v_mono r (Set.mem_Ici.2 le_rfl) hq hq) _

/-- The likelihoods at the repairs from `w` on. -/
def Beyond (S : Rows ι 0) (w : ℝ) : Set ℝ := {L | ∃ q b θ, w ≤ q ∧ 0 < b ∧ L = S.logLik q b θ}

/-- **Theorem 6** of repair.rst, of rows, for Kijima I and II: one peak below `q = 1`, and beyond it, past a repair `w` at which every likelihood is
lower, ... if some item failed twice another peak, or the least upper bound there is that of the edge, `B`. -/
theorem two_peaks_kijima (h : S.Legal) (ht : ¬S.Tied) (hO : Old S) (h2 : Twice S) (h1 : ∀ q ∈ Set.Icc (0 : ℝ) 1, ¬S.OneAge q)
    (hS : slopeOne S 0 * slopeOne S 1 < 0) :
    ∃ w ∈ Set.Ioo (0 : ℝ) 1, ∃ P ∈ S.Dom (Set.Ici 0) (Set.Ioi 0), P.1 < w ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom (Set.Ici 0) (Set.Ioi 0)) P ∧
      (∀ b, 0 < b → ∀ θ, S.logLik w b θ < S.logLik P.1 P.2.1 P.2.2) ∧
      ((∃ P' ∈ S.Dom (Set.Ici 0) (Set.Ioi 0), w < P'.1 ∧
        IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom (Set.Ici 0) (Set.Ioi 0)) P' ∧
        ∀ b, 0 < b → ∀ θ, S.logLik w b θ < S.logLik P'.1 P'.2.1 P'.2.2) ∨
      ∃ θ c, (∀ θ' c', edge S θ' c' ≤ edge S θ c) ∧ IsLUB (Beyond S w) (edge S θ c)) := by
  have K0 : ∀ q ∈ Set.Ici (0 : ℝ), 0 ≤ q := fun q hq => hq
  have hs := not_separates h
  obtain ⟨w, hw, e, n0, n1⟩ := exists_wall h ht hS
  obtain ⟨P, hP, hne, hlt, hb⟩ := best_off_wall h ht (K := Set.Icc 0 w) isCompact_Icc (fun q hq => hq.1)
    (fun q hq => h1 q ⟨hq.1, hq.2.trans hw.2.le⟩) e hw.1.le ⟨le_rfl, hw.1.le⟩ n0
  have l1 : P.1 < w := lt_of_le_of_ne hP.1.2 hne
  refine ⟨w, hw, P, ⟨hP.1.1, hP.2⟩, l1, ?_, fun b hb θ => (wall_low h hw.1.le e hb θ).trans_lt hlt, ?_⟩
  · refine peak_of_best hP ?_ hb
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds l1)] with q h3 h4
    exact ⟨h3, le_of_lt h4⟩
  obtain ⟨θ, c, hB⟩ := edge_has_best h ht h2 hs
  by_cases hup : ∀ L ∈ Beyond S w, L ≤ edge S θ c
  · refine Or.inr ⟨θ, c, hB, hup, fun M hM => ?_⟩
    have hlim := logLik_tendsto_edge h ht θ c
    refine le_of_tendsto hlim ?_
    have hb1 : ∀ᶠ q : ℝ in atTop, 0 < 1 + c / log q := by
      have : Tendsto (fun q => 1 + c / log q) atTop (𝓝 1) := by
        simpa using (tendsto_const_nhds.div_atTop tendsto_log_atTop).const_add (1 : ℝ)
      exact this.eventually_const_lt one_pos
    filter_upwards [hb1, eventually_ge_atTop w] with q h3 h4
    exact hM ⟨q, _, θ, h4, h3, rfl⟩
  · left
    push Not at hup
    obtain ⟨L, ⟨q₂, b₂, θ₂, h3, h4, rfl⟩, h5⟩ := hup
    obtain ⟨Q, hQ⟩ := eventually_atTop.1 (old_upper_limit h ht hs h2 hB (sub_pos.2 h5))
    set M := max Q 1
    have h6 : q₂ ≤ M := by
      by_contra h7
      have := hQ q₂ ((le_max_left Q 1).trans (not_le.1 h7).le) b₂ h4 θ₂
      linarith
    have KM : ∀ q ∈ Set.Icc w M, 0 ≤ q := fun q hq => hw.1.le.trans hq.1
    obtain ⟨P', hP', hne', hlt', hb'⟩ := best_off_wall h ht (K := Set.Icc w M) isCompact_Icc KM (fun q hq => by
      rcases le_total q 1 with h7 | h7
      · exact h1 q ⟨KM q hq, h7⟩
      · exact no_oneAge_of_twice h ht hO h2 h7) e hw.1.le ⟨hw.2.le, le_max_right Q 1⟩ n1
    have l2 : w < P'.1 := lt_of_le_of_ne hP'.1.1 (Ne.symm hne')
    refine ⟨P', ⟨KM _ hP'.1, hP'.2⟩, l2, ?_, fun b hb θ => (wall_low h hw.1.le e hb θ).trans_lt hlt'⟩
    -- it is highest of all from the wall on
    have all : ∀ X ∈ S.Dom (Set.Ici w) (Set.Ioi 0), S.logLik X.1 X.2.1 X.2.2 ≤ S.logLik P'.1 P'.2.1 P'.2.2 := fun X hX => by
      rcases le_total X.1 M with h7 | h7
      · exact hb' X ⟨⟨hX.1, h7⟩, hX.2⟩
      · have h8 := hQ X.1 ((le_max_left Q 1).trans h7) X.2.1 hX.2.1 X.2.2
        have h9 := hb' (q₂, b₂, θ₂) ((dom_of_untied h ht KM).2 ⟨⟨h3, h6⟩, h4⟩)
        simp only at h9
        linarith
    refine peak_of_best (K₁ := Set.Ici w) ⟨hP'.1.1, hP'.2⟩ ?_ all
    exact nhdsWithin_le_nhds (Ici_mem_nhds l2)

/-- With a shape of 1 or less the first gaps alone have a bounded likelihood: `B'` is a number. -/
lemma firsts_bounded (h : S.Legal) (h2 : ¬Twice S) : ∃ C, ∀ b, 0 < b → b ≤ 1 → ∀ θ, firsts S b θ ≤ C := by
  have hx := h.x_pos (untied_of_once h h2)
  refine ⟨∑ r, if S.fail r then -log (S.x r) - 1 else 0, fun b hb hb1 θ => ?_⟩
  rw [firsts, ← sum_sub_distrib]
  refine sum_le_sum fun r _ => ?_
  have hj : 0 < S.x r ^ b / b := div_pos (rpow_pos_of_pos (hx r) b) hb
  by_cases hf : S.fail r = true
  · have hd : S.d r = 0 := Nat.eq_zero_of_not_pos fun hd => h2 ⟨r, hf, hd⟩
    rw [ite_eq_left hf, ite_eq_left hf, ite_eq_left hd]
    have h3 := sub_mul_exp_le hj (eta S θ r)
    rw [log_div (rpow_pos_of_pos (hx r) b).ne' hb.ne', log_rpow (hx r)] at h3
    have := log_nonpos hb.le hb1
    linarith
  · rw [ite_eq_right hf, ite_eq_right hf]
    split_ifs
    · have := mul_pos (exp_pos (eta S θ r)) hj; linarith
    · simp

/-- **Theorem 6** of repair.rst, of rows, for Kijima I and II: ... and if no item failed twice the least upper bound beyond the wall is `B'` of
Theorem 5, that of the first gaps alone at the shapes from 0 to 1. -/
theorem two_peaks_once (h : S.Legal) (h2 : ¬Twice S) (h1 : ¬S.OneAge 0) (hS : slopeOne S 0 * slopeOne S 1 < 0) :
    ∃ w ∈ Set.Ioo (0 : ℝ) 1, ∃ P ∈ S.Dom (Set.Ici 0) (Set.Ioi 0), P.1 < w ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom (Set.Ici 0) (Set.Ioi 0)) P ∧
      (∀ b, 0 < b → ∀ θ, S.logLik w b θ < S.logLik P.1 P.2.1 P.2.2) ∧
      ∃ B', IsLUB {L | ∃ b θ, 0 < b ∧ b ≤ 1 ∧ L = firsts S b θ} B' ∧ IsLUB (Beyond S w) B' := by
  have ht := untied_of_once h h2
  have h3 : ∃ r, 0 < S.d r := by
    by_contra hcon
    push Not at hcon
    have : slopeOne S 0 = slopeOne S 1 := by
      have hv : ∀ r q, S.v r q = 0 := fun r q => (h.start r (Nat.le_zero.1 (hcon r))).2 q
      simp only [slopeOne, Rows.u, hv]
    rw [this] at hS
    exact absurd hS (not_lt.2 (mul_self_nonneg _))
  obtain ⟨w, hw, e, n0, n1⟩ := exists_wall h ht hS
  obtain ⟨P, hP, hne, hlt, hb⟩ := best_off_wall h ht (K := Set.Icc 0 w) isCompact_Icc (fun q hq => hq.1)
    (fun q hq h4 => h1 (oneAge_zero_of_once h h2 hq.1 h4)) e hw.1.le ⟨le_rfl, hw.1.le⟩ n0
  have l1 : P.1 < w := lt_of_le_of_ne hP.1.2 hne
  refine ⟨w, hw, P, ⟨hP.1.1, hP.2⟩, l1, ?_, fun b hb θ => (wall_low h hw.1.le e hb θ).trans_lt hlt, ?_⟩
  · refine peak_of_best hP ?_ hb
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds l1)] with q h3 h4
    exact ⟨h3, le_of_lt h4⟩
  obtain ⟨C, hC⟩ := firsts_bounded h h2
  have hsup := isLUB_csSup (s := {L | ∃ b θ, 0 < b ∧ b ≤ 1 ∧ L = firsts S b θ}) ⟨_, 1, 0, one_pos, le_rfl, rfl⟩
    ⟨C, by rintro _ ⟨b, θ, h4, h5, rfl⟩; exact hC b h4 h5 θ⟩
  refine ⟨_, hsup, ?_, fun M hM => hsup.2 ?_⟩
  · rintro _ ⟨q, b, θ, h4, h5, rfl⟩
    have hq : 0 ≤ q := hw.1.le.trans h4
    rcases le_total b 1 with h6 | h6
    · exact (logLik_lt_firsts h h2 h3 hq h5 θ).le.trans (hsup.1 ⟨b, θ, h5, h6, rfl⟩)
    · -- the likelihood falls with `q`, and at the wall it is below a constant rate
      have fall : S.logLik q b θ ≤ S.logLik w b θ := by
        have hb0 : 0 < b := h5
        rw [logLik_eq_firsts h h2 q hb0, logLik_eq_firsts h h2 w hb0]
        refine sub_le_sub_left (sum_le_sum fun r _ => ?_) _
        split_ifs with h0
        · exact le_rfl
        · refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
          have hvw := h.v_nonneg r hw.1.le
          have hvq := h.v_mono r (Set.mem_Ici.2 hw.1.le) (Set.mem_Ici.2 hq) h4
          have shift : ∀ v, ∫ t in v..v + S.x r, t ^ (b - 1) = ∫ t in (0 : ℝ)..S.x r, (v + t) ^ (b - 1) := fun v => by
            rw [intervalIntegral.integral_comp_add_left (fun t => t ^ (b - 1)) v, add_zero]
          rw [Rows.Legal.J_eq_integral r w hb0, Rows.Legal.J_eq_integral r q hb0, Rows.u, Rows.u, shift, shift]
          have cont : ∀ v, Continuous fun t : ℝ => (v + t) ^ (b - 1) := fun v =>
            (continuous_const.add continuous_id).rpow_const fun _ => Or.inr (by linarith)
          exact intervalIntegral.integral_mono_on (h.x_nonneg r) ((cont _).intervalIntegrable _ _) ((cont _).intervalIntegrable _ _)
            fun t ht => rpow_le_rpow (by linarith [ht.1]) (by linarith) (by linarith)
      refine fall.trans ((wall_low h hw.1.le e h5 θ).trans ?_)
      obtain ⟨θ₁, hθ₁⟩ := exists_logLik_eq h hw.1.le one_pos
      rw [← profile_one h hw.1.le, ← hθ₁]
      exact (logLik_lt_firsts h h2 h3 hw.1.le one_pos θ₁).le.trans (hsup.1 ⟨1, θ₁, one_pos, le_rfl, rfl⟩)
  · rintro _ ⟨b, θ, h4, h5, rfl⟩
    have below : ∀ b, 0 < b → b < 1 → firsts S b θ ≤ M := fun b h4 h6 =>
      le_of_tendsto (logLik_tendsto_firsts h h2 h4 h6 θ) (by
        filter_upwards [eventually_ge_atTop w] with q hq
        exact hM ⟨q, b, θ, hq, h4, rfl⟩)
    rcases h5.lt_or_eq with h6 | rfl
    · exact below b h4 h6
    · exact le_of_tendsto (firsts_tendsto_one h h2 θ) (by
        filter_upwards [Ioo_mem_nhdsLT one_pos] with b hb
        exact below b hb.1 hb.2)

#print axioms slope_at_one
#print axioms best_shape_one
#print axioms two_peaks_ara
#print axioms two_peaks_kijima
#print axioms two_peaks_once

end Surpyval.RepairTwoPeaks
