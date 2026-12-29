import SurpyvalProofs.TruncatedRegressionsEdge
import SurpyvalProofs.TruncatedRegressionsClimb

/-!
# The normal law, failures in any windows: exactly when there is a best answer

Theorem 11 (b) of `docs/proofs/truncated_regressions.rst`, and what Theorem 13 takes of it. In the coordinates `(b k, b²)` the log-likelihood is `normalSum`. It goes on to `q = 0`, to the laws
at the edge, with the density `e^(-μ v)` cut to the window; such a law is one only where that has a finite integral in every window (`EdgeLaw`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- Where the log-likelihood is a number: `q ≥ 0`, and each window's integral is finite. -/
def Goes (rows : ι → LineRow) (x : ι → Fin p → ℝ) : Set ((Fin p → ℝ) × ℝ) := {θ | 0 ≤ θ.2 ∧ ∀ i, atRow (x i) θ ∈ There (rows i).l (rows i).r}

/-- The law at the edge with the coefficients `y` is one: its density has a finite integral in every window. -/
def EdgeLaw (rows : ι → LineRow) (x : ι → Fin p → ℝ) (y : Fin p → ℝ) : Prop := (y, (0 : ℝ)) ∈ Goes rows x

/-- It is the best of the laws at the edge. -/
def EdgeBest (rows : ι → LineRow) (x : ι → Fin p → ℝ) (y : Fin p → ℝ) : Prop := EdgeLaw rows x y ∧ ∀ y', EdgeLaw rows x y' → normalSum rows x (y', 0) ≤ normalSum rows x (y, 0)

/-- The age of an exact failure. -/
noncomputable def ageOf (row : LineRow) : ℝ := match row.seen with | .at s => s | .within _ _ => 0

/-- The slope of the log-likelihood in `q` at a law at the edge: the mean of `v²/2` in the window less the failure's own. -/
noncomputable def edgeRise (rows : ι → LineRow) (x : ι → Fin p → ℝ) (y : Fin p → ℝ) : ℝ :=
  ∑ i, (rows i).n * (meanSq (rows i).l (rows i).r (x i ⬝ᵥ y, 0) - ageOf (rows i) ^ 2 / 2)

omit [Fintype ι] in
lemma pos_goes {θ : (Fin p → ℝ) × ℝ} (h : 0 < θ.2) : θ ∈ Goes rows x := ⟨h.le, fun _ => there_of_pos h⟩

lemma exact_row {row : LineRow} (he : Exact row) (θ : ℝ × ℝ) : normalRow row θ = expo θ (ageOf row) - logWhole row.l row.r θ := by
  obtain ⟨s, hs⟩ := he; simp [normalRow, ageOf, hs]

lemma exact_age {row : LineRow} (hr : row.Legal) (he : Exact row) : row.l < ageOf row ∧ (ageOf row : EReal) ≤ row.r := by
  obtain ⟨s, hs⟩ := he
  have := hr.2; simp only [hs] at this
  simpa [ageOf, hs] using this

lemma normalSum_exact (he : ∀ i, Exact (rows i)) (θ : (Fin p → ℝ) × ℝ) :
    normalSum rows x θ = ∑ i, (rows i).n * (expo (atRow (x i) θ) (ageOf (rows i)) - logWhole (rows i).l (rows i).r (atRow (x i) θ)) :=
  Finset.sum_congr rfl fun i _ => by rw [exact_row (he i)]

lemma atRow_continuous (x : Fin p → ℝ) : Continuous (atRow x) := param_continuous x

/-! ## Strictly concave up to the edge -/

omit [Fintype ι] in
lemma goes_convex (hr : ∀ i, (rows i).Legal) : Convex ℝ (Goes rows x) := fun θ h θ' h' s t hs ht hst => by
  refine ⟨?_, fun i => ?_⟩
  · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; exact add_nonneg (mul_nonneg hs h.1) (mul_nonneg ht h'.1)
  · rw [atRow_mix]; exact (logWhole_convex (legal_window (hr i))).1 (h.2 i) (h'.2 i) hs ht hst

lemma edge_strict [Nonempty ι] (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) : StrictConcaveOn ℝ (Goes rows x) (normalSum rows x) := by
  have T : ∀ i, StrictConcaveOn ℝ (There (rows i).l (rows i).r) fun q => expo q (ageOf (rows i)) - logWhole (rows i).l (rows i).r q := fun i => by
    have k := logWhole_strict (legal_window (hr i))
    have lin : ConcaveOn ℝ (There (rows i).l (rows i).r) fun q => expo q (ageOf (rows i)) := ⟨k.1, fun q _ q' _ u v _ _ _ => le_of_eq (by simp only [smul_eq_mul]; rw [expo_mix])⟩
    exact lin.sub_strictConvexOn k
  refine ⟨goes_convex hr, fun θ h θ' h' hne s t h0 h1 hst => ?_⟩
  obtain ⟨i0, hi0⟩ := rows_differ hrank hne
  simp only [normalSum_exact he, smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i0, Finset.mem_univ _, ?_⟩
  · have := (T i).concaveOn.2 (h.2 i) (h'.2 i) h0.le h1.le hst
    rw [← atRow_mix, smul_eq_mul, smul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left this (hr i).1.le]
  · have := (T i0).2 (h.2 i0) (h'.2 i0) hi0 h0 h1 hst
    rw [← atRow_mix, smul_eq_mul, smul_eq_mul] at this
    nlinarith [mul_lt_mul_of_pos_left this (hr i0).1]

/-! ## Towards the edge -/

/-- The value at a point is no lower than the limit of the values along points that tend to it, and towards a point where a window's integral is infinite the values fall to minus infinity. -/
lemma edge_upper (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (θ0 : (Fin p → ℝ) × ℝ) {Y : ℝ} (hY : (∀ i, atRow (x i) θ0 ∈ There (rows i).l (rows i).r) → normalSum rows x θ0 < Y) :
    ∀ᶠ θ in 𝓝 θ0, θ ∈ Goes rows x → normalSum rows x θ < Y := by
  classical
  -- what a row can be at most near by, by a bound `z i` from below on each integral
  have near : ∀ i (z : ℝ), 0 < z → (atRow (x i) θ0 ∈ There (rows i).l (rows i).r → z < whole (rows i).l (rows i).r (atRow (x i) θ0)) → ∀ η > 0,
      ∀ᶠ θ in 𝓝 θ0, θ ∈ Goes rows x → expo (atRow (x i) θ) (ageOf (rows i)) - logWhole (rows i).l (rows i).r (atRow (x i) θ) ≤ expo (atRow (x i) θ0) (ageOf (rows i)) + η - log z := by
    intro i z hz hlow η hη
    have a := (atRow_continuous (x i)).continuousAt.eventually (whole_low hlow)
    have c : Continuous fun θ => expo (atRow (x i) θ) (ageOf (rows i)) := by
      have : Continuous fun q : ℝ × ℝ => expo q (ageOf (rows i)) := by unfold expo; fun_prop
      exact this.comp (atRow_continuous (x i))
    have b := c.continuousAt.eventually (gt_mem_nhds (lt_add_of_pos_right (expo (atRow (x i) θ0) (ageOf (rows i))) hη))
    filter_upwards [a, b] with θ h1 h2 h3
    have := log_le_log hz (h1 (h3.2 i)).le
    exact sub_le_sub h2.le this
  -- positive numbers below each integral
  by_cases hall : ∀ i, atRow (x i) θ0 ∈ There (rows i).l (rows i).r
  · -- as near to the values as is needed
    have W : ∀ i, 0 < whole (rows i).l (rows i).r (atRow (x i) θ0) := fun i => whole_there (legal_window (hr i)) (hall i)
    set gap := Y - normalSum rows x θ0 with hg
    have g0 : 0 < gap := sub_pos.2 (hY hall)
    set N := ∑ i, (rows i).n with hN
    have N0 : 0 ≤ N := Finset.sum_nonneg fun i _ => (hr i).1.le
    set η := gap / (4 * (N + 1)) with hη
    have η0 : 0 < η := by positivity
    have ev := eventually_all.2 fun i => near i (whole (rows i).l (rows i).r (atRow (x i) θ0) * exp (-η)) (mul_pos (W i) (exp_pos _))
      (fun _ => mul_lt_of_lt_one_right (W i) ((exp_lt_exp.2 (neg_lt_zero.2 η0)).trans_eq exp_zero)) η η0
    filter_upwards [ev] with θ h1 h2
    rw [normalSum_exact he]
    have le : ∑ i, (rows i).n * (expo (atRow (x i) θ) (ageOf (rows i)) - logWhole (rows i).l (rows i).r (atRow (x i) θ)) ≤
        ∑ i, ((rows i).n * (expo (atRow (x i) θ0) (ageOf (rows i)) - logWhole (rows i).l (rows i).r (atRow (x i) θ0)) + (rows i).n * (2 * η)) := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← mul_add]
      refine mul_le_mul_of_nonneg_left ((h1 i h2).trans (le_of_eq ?_)) (hr i).1.le
      rw [log_mul (W i).ne' (exp_pos _).ne', log_exp, logWhole]; ring
    rw [Finset.sum_add_distrib, ← normalSum_exact he θ0, ← Finset.sum_mul, ← hN] at le
    have e : N * (2 * η) ≤ gap / 2 := by
      have : (N + 1) * (2 * η) = gap / 2 := by rw [hη]; field_simp; ring
      nlinarith
    linarith
  · push Not at hall
    obtain ⟨j, hj⟩ := hall
    -- the other rows stay below a number
    have low : ∀ i, ∃ z : ℝ, 0 < z ∧ (atRow (x i) θ0 ∈ There (rows i).l (rows i).r → z < whole (rows i).l (rows i).r (atRow (x i) θ0)) := fun i => by
      by_cases h : atRow (x i) θ0 ∈ There (rows i).l (rows i).r
      · have := whole_there (legal_window (hr i)) h
        exact ⟨_, half_pos this, fun _ => half_lt_self this⟩
      · exact ⟨1, one_pos, fun h' => absurd h' h⟩
    choose z z0 hz using low
    set S := ∑ i ∈ Finset.univ.erase j, (rows i).n * (expo (atRow (x i) θ0) (ageOf (rows i)) + 1 - log (z i)) with hS
    set E := expo (atRow (x j) θ0) (ageOf (rows j)) + 1 with hE
    have nj := (hr j).1
    set big := E - (Y - S) / (rows j).n + 1 with hbig
    have ev := eventually_all.2 fun i => near i (z i) (z0 i) (hz i) 1 one_pos
    have evj := near j (exp big) (exp_pos _) (fun h => absurd h hj) 1 one_pos
    filter_upwards [ev, evj] with θ h1 h2 h3
    rw [normalSum_exact he, ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
    have a1 : ∑ i ∈ Finset.univ.erase j, (rows i).n * (expo (atRow (x i) θ) (ageOf (rows i)) - logWhole (rows i).l (rows i).r (atRow (x i) θ)) ≤ S :=
      Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h1 i h3) (hr i).1.le
    have a2 := mul_le_mul_of_nonneg_left (h2 h3) nj.le
    rw [log_exp, ← hE] at a2
    have a3 : (rows j).n * (E - big) = Y - S - (rows j).n := by rw [hbig]; field_simp; ring
    rw [a3] at a2; linarith

/-! ## Along a ray -/

/-- Along a direction the log of the integral grows at least at the rate of the exponent at any age of the window, but for as little as one likes. -/
lemma ray_low {A B : EReal} {θ d : ℝ × ℝ} (hd : 0 ≤ d.2) (h : 0 < θ.2) {v0 : ℝ} (hv : v0 ∈ ages A B) {η : ℝ} (hη : 0 < η) :
    ∃ C : ℝ, ∀ t : ℝ, 0 ≤ t → t * (expo d v0 - η) - C ≤ logWhole A B (θ + t • d) := by
  let P := ages A B ∩ {v | expo d v0 - η < expo d v}
  have oP : IsOpen P := (isOpen_ages A B).inter (isOpen_lt continuous_const (expo_continuous d))
  have iP : IntegrableOn (fun v => exp (expo θ v)) P := (there_of_pos (A := A) (B := B) h).mono_set inter_subset_left
  have pP := part_pos oP ⟨v0, hv, show expo d v0 - η < expo d v0 by linarith⟩ (fun v => exp_pos (expo θ v)) iP
  set P0 := ∫ v in P, exp (expo θ v)
  refine ⟨-log P0, fun t ht => ?_⟩
  have mem : θ + t • d ∈ There A B := there_of_pos (by
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; exact add_pos_of_pos_of_nonneg h (mul_nonneg ht hd))
  have low : exp (t * (expo d v0 - η)) * P0 ≤ whole A B (θ + t • d) := by
    rw [← integral_const_mul]
    refine (setIntegral_mono_on (iP.const_mul _) (mem.mono_set inter_subset_left) oP.measurableSet fun v hv => ?_).trans
      (setIntegral_mono_set mem (Eventually.of_forall fun v => (exp_pos _).le) (Eventually.of_forall fun _ hv => inter_subset_left hv))
    rw [expo_line, ← exp_add]; exact exp_le_exp.2 (by have := mul_le_mul_of_nonneg_left (show expo d v0 - η ≤ expo d v from le_of_lt hv.2) ht; linarith)
  have := log_le_log (by positivity) low
  rw [log_mul (exp_pos _).ne' pP.ne', log_exp] at this
  rw [sub_neg_eq_add]; exact this

/-- If along a direction the exponent is higher than at the failure somewhere in the window of some row, the log-likelihood falls to minus infinity along it. -/
lemma falls_along (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) {θ d : (Fin p → ℝ) × ℝ} (h : 0 < θ.2) (hd : 0 ≤ d.2)
    (hi : ∃ i, ∃ v ∈ ages (rows i).l (rows i).r, expo (atRow (x i) d) (ageOf (rows i)) < expo (atRow (x i) d) v) :
    Tendsto (fun t : ℝ => normalSum rows x (θ + t • d)) atTop atBot := by
  classical
  obtain ⟨i0, v0, hv0, hlt⟩ := hi
  set N := ∑ i, (rows i).n with hN
  have N0 : 0 ≤ N := Finset.sum_nonneg fun i _ => (hr i).1.le
  set gap := expo (atRow (x i0) d) v0 - expo (atRow (x i0) d) (ageOf (rows i0)) with hgap
  have g0 : 0 < gap := sub_pos.2 hlt
  have n0 := (hr i0).1
  set η := (rows i0).n * gap / (4 * (N + 1)) with hη
  have η0 : 0 < η := by positivity
  have lin : ∀ i t, atRow (x i) (θ + t • d) = atRow (x i) θ + t • atRow (x i) d := fun i t => by have := atRow_mix (x i) θ d 1 t; simpa using this
  -- each row
  have each : ∀ i, ∃ C : ℝ, ∀ t : ℝ, 0 ≤ t → expo (atRow (x i) (θ + t • d)) (ageOf (rows i)) - logWhole (rows i).l (rows i).r (atRow (x i) (θ + t • d)) ≤ t * (2 * η) + C := fun i => by
    obtain ⟨h1, h2⟩ := exact_age (hr i) (he i)
    -- an age of the window next to the failure's
    obtain ⟨v1, hv1, hc⟩ : ∃ v ∈ ages (rows i).l (rows i).r, expo (atRow (x i) d) (ageOf (rows i)) - η < expo (atRow (x i) d) v := by
      have ev : ∀ᶠ v in 𝓝[<] (ageOf (rows i)), expo (atRow (x i) d) (ageOf (rows i)) - η < expo (atRow (x i) d) v :=
        ((expo_continuous (atRow (x i) d)).continuousAt.eventually (lt_mem_nhds (by linarith))).filter_mono nhdsWithin_le_nhds
      have ev2 : ∀ᶠ v : ℝ in 𝓝[<] (ageOf (rows i)), (rows i).l < v :=
        (continuous_coe_real_ereal.continuousAt.eventually (lt_mem_nhds h1)).filter_mono nhdsWithin_le_nhds
      obtain ⟨v, a, b, c⟩ := (ev.and (ev2.and self_mem_nhdsWithin)).exists
      exact ⟨v, ⟨b, (EReal.coe_lt_coe_iff.2 c).trans_le h2⟩, a⟩
    obtain ⟨C, hC⟩ := ray_low (θ := atRow (x i) θ) (d := atRow (x i) d) hd h hv1 η0
    refine ⟨expo (atRow (x i) θ) (ageOf (rows i)) + C, fun t ht => ?_⟩
    have := hC t ht
    rw [lin, expo_line]
    nlinarith [mul_le_mul_of_nonneg_left hc.le ht]
  choose C hC using each
  -- the row that falls
  obtain ⟨D, hD⟩ := ray_low (θ := atRow (x i0) θ) (d := atRow (x i0) d) hd h hv0 η0
  set K := (rows i0).n * (expo (atRow (x i0) θ) (ageOf (rows i0)) + D) + ∑ i ∈ Finset.univ.erase i0, (rows i).n * C i with hK
  have bound : ∀ t : ℝ, 0 ≤ t → normalSum rows x (θ + t • d) ≤ t * (-((rows i0).n * gap / 2)) + K := fun t ht => by
    rw [normalSum_exact he, ← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
    have a1 : ∑ i ∈ Finset.univ.erase i0, (rows i).n * (expo (atRow (x i) (θ + t • d)) (ageOf (rows i)) - logWhole (rows i).l (rows i).r (atRow (x i) (θ + t • d))) ≤
        ∑ i ∈ Finset.univ.erase i0, ((rows i).n * (t * (2 * η)) + (rows i).n * C i) :=
      Finset.sum_le_sum fun i _ => by rw [← mul_add]; exact mul_le_mul_of_nonneg_left (hC i t ht) (hr i).1.le
    rw [Finset.sum_add_distrib, ← Finset.sum_mul] at a1
    have a2 : ∑ i ∈ Finset.univ.erase i0, (rows i).n = N - (rows i0).n := by rw [hN, ← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]; ring
    rw [a2] at a1
    have a3 := hD t ht
    have a4 : expo (atRow (x i0) (θ + t • d)) (ageOf (rows i0)) - logWhole (rows i0).l (rows i0).r (atRow (x i0) (θ + t • d)) ≤
        t * (-gap + η) + (expo (atRow (x i0) θ) (ageOf (rows i0)) + D) := by
      rw [lin, expo_line, hgap]; linarith
    have a5 := mul_le_mul_of_nonneg_left a4 n0.le
    have a6 : (4 * (N + 1)) * η = (rows i0).n * gap := by rw [hη]; field_simp
    have tη := mul_nonneg ht η0.le
    rw [hK]
    nlinarith [mul_nonneg tη N0, mul_nonneg tη n0.le]
  refine tendsto_atBot_mono' _ (by filter_upwards [eventually_ge_atTop 0] with t ht using bound t ht) ?_
  have neg : -((rows i0).n * gap / 2) < 0 := neg_lt_zero.2 (by positivity)
  exact tendsto_atBot_add_const_right _ _ (tendsto_id.atTop_mul_const_of_neg neg)

/-- 1 and 2 of Theorem 11 leave no direction in which the log-likelihood does not fall. -/
lemma some_row_falls (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0)
    (h2 : ¬∃ γ, RuleExplains rows x γ) {d : (Fin p → ℝ) × ℝ} (hd : 0 ≤ d.2) (hd0 : d ≠ 0) :
    ∃ i, ∃ v ∈ ages (rows i).l (rows i).r, expo (atRow (x i) d) (ageOf (rows i)) < expo (atRow (x i) d) v := by
  by_contra hn
  push Not at hn
  -- each failure is at a lowest point of `β v²/2 + μ v` in its window
  have low : ∀ i, d.2 * ageOf (rows i) + x i ⬝ᵥ d.1 ≤ 0 ∧ ((ageOf (rows i) : EReal) < (rows i).r → 0 ≤ d.2 * ageOf (rows i) + x i ⬝ᵥ d.1) := fun i => by
    obtain ⟨a1, a2⟩ := exact_age (hr i) (he i)
    set s := ageOf (rows i)
    have der : HasDerivAt (fun v => expo (atRow (x i) d) v) (-(d.2 * s + x i ⬝ᵥ d.1)) s := by
      have := ((((hasDerivAt_pow 2 s).const_mul d.2).div_const 2).add ((hasDerivAt_id s).const_mul (x i ⬝ᵥ d.1))).neg
      refine this.congr_deriv ?_
      push_cast; ring
    have slope := hasDerivAt_iff_tendsto_slope_zero.1 der
    constructor
    · have ev : ∀ᶠ t : ℝ in 𝓝[<] 0, 0 ≤ t⁻¹ • (expo (atRow (x i) d) (s + t) - expo (atRow (x i) d) s) := by
        have ev2 : ∀ᶠ t : ℝ in 𝓝[<] 0, (rows i).l < ((s + t : ℝ) : EReal) := by
          have c : Continuous fun t : ℝ => ((s + t : ℝ) : EReal) := continuous_coe_real_ereal.comp (by fun_prop)
          exact (c.continuousAt.eventually (lt_mem_nhds (by simpa using a1))).filter_mono nhdsWithin_le_nhds
        filter_upwards [ev2, self_mem_nhdsWithin] with t b1 b2
        have b2 : t < 0 := b2
        have := hn i (s + t) ⟨b1, (EReal.coe_lt_coe_iff.2 (by linarith)).trans_le a2⟩
        exact mul_nonneg_of_nonpos_of_nonpos (inv_nonpos.2 b2.le) (by linarith)
      have := ge_of_tendsto (slope.mono_left (nhdsWithin_mono (0 : ℝ) (show Iio (0 : ℝ) ⊆ {0}ᶜ from fun t (ht : t < 0) => ht.ne))) ev
      linarith
    · intro hs
      have ev : ∀ᶠ t : ℝ in 𝓝[>] 0, t⁻¹ • (expo (atRow (x i) d) (s + t) - expo (atRow (x i) d) s) ≤ 0 := by
        have ev2 : ∀ᶠ t : ℝ in 𝓝[>] 0, ((s + t : ℝ) : EReal) < (rows i).r := by
          have c : Continuous fun t : ℝ => ((s + t : ℝ) : EReal) := continuous_coe_real_ereal.comp (by fun_prop)
          exact (c.continuousAt.eventually (gt_mem_nhds (by simpa using hs))).filter_mono nhdsWithin_le_nhds
        filter_upwards [ev2, self_mem_nhdsWithin] with t b1 b2
        have b2 : 0 < t := b2
        have := hn i (s + t) ⟨a1.trans (EReal.coe_lt_coe_iff.2 (by linarith)), b1⟩
        exact mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.2 b2.le) (by linarith)
      have := le_of_tendsto (slope.mono_left (nhdsWithin_mono (0 : ℝ) (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t (ht : 0 < t) => ht.ne'))) ev
      linarith
  have ends : ∀ i, (rows i).EndsInside → (ageOf (rows i) : EReal) < (rows i).r := fun i hi => by
    obtain ⟨s, hs⟩ := he i
    simpa [LineRow.EndsInside, ageOf, hs] using hi
  rcases hd.eq_or_lt with e | e
  · refine h1 ⟨d.1, fun i => ⟨fun _ => ?_, fun hi => ?_⟩, ?_⟩
    · have := (low i).1; rw [← e] at this; linarith
    · have := (low i).2 (ends i hi); rw [← e] at this; linarith
    · by_contra hall
      push Not at hall
      exact hd0 (Prod.ext (hrank _ hall) e.symm)
  · refine h2 ⟨-(d.2⁻¹ • d.1), fun i => ?_⟩
    obtain ⟨s, hs⟩ := he i
    have es : ageOf (rows i) = s := by simp [ageOf, hs]
    have t : x i ⬝ᵥ (-(d.2⁻¹ • d.1)) = -(x i ⬝ᵥ d.1) / d.2 := by rw [dotProduct_neg, dotProduct_smul, smul_eq_mul]; ring
    have := low i
    rw [es] at this
    unfold Agrees
    simp only [hs]
    rw [t]
    exact ⟨by rw [le_div_iff₀ e]; linarith [this.1], fun h => by rw [div_le_iff₀ e]; linarith [this.2 h]⟩

/-- **The points as good as a given one**, with the edge, are a closed and bounded set. -/
lemma edge_level_compact [Nonempty ι] (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0)
    (h2 : ¬∃ γ, RuleExplains rows x γ) (c : ℝ) : IsCompact {θ | θ ∈ Goes rows x ∧ c ≤ normalSum rows x θ} := by
  rw [isCompact_iff_ultrafilter_le_nhds]
  intro U hU
  have mem : ∀ᶠ θ in (U : Filter ((Fin p → ℝ) × ℝ)), θ ∈ Goes rows x ∧ c ≤ normalSum rows x θ := le_principal_iff.1 hU
  rcases limit_or_far U with ⟨θ0, h0⟩ | ⟨far, d, hd, hlim⟩
  · have nonneg : 0 ≤ θ0.2 := ge_of_tendsto ((continuous_snd.tendsto θ0).mono_left h0) (mem.mono fun _ h => h.1.1)
    have hall : ∀ i, atRow (x i) θ0 ∈ There (rows i).l (rows i).r := by
      by_contra hn
      obtain ⟨θ, a, b⟩ := ((Eventually.filter_mono h0 (edge_upper hr he θ0 (Y := c) fun h => absurd h hn)).and mem).exists
      exact absurd b.2 (not_le.2 (a b.1))
    refine ⟨θ0, ⟨⟨nonneg, hall⟩, ?_⟩, h0⟩
    by_contra hn
    obtain ⟨θ, a, b⟩ := ((Eventually.filter_mono h0 (edge_upper hr he θ0 (Y := c) fun _ => not_le.1 hn)).and mem).exists
    exact absurd b.2 (not_le.2 (a b.1))
  · exfalso
    have nonneg : 0 ≤ d.2 := ge_of_tendsto ((continuous_snd.tendsto d).comp hlim) (mem.mono fun θ hθ => mul_nonneg (inv_nonneg.2 (norm_nonneg _)) hθ.1.1)
    set θ1 : (Fin p → ℝ) × ℝ := (0, 1) with hθ1
    have w1 : θ1 ∈ Goes rows x := pos_goes one_pos
    have falls := falls_along (θ := θ1) hr he one_pos nonneg (some_row_falls hr he hrank h1 h2 nonneg fun e => by simp [e] at hd)
    set m := min c (normalSum rows x θ1) with hm
    obtain ⟨t, a, t0⟩ := ((falls.eventually_lt_atBot m).and (eventually_ge_atTop 0)).exists
    refine absurd ?_ (not_le.2 a)
    -- points between `θ1` and those that run off
    have p1 : Tendsto (fun θ : (Fin p → ℝ) × ℝ => (1 - t * ‖θ‖⁻¹) • θ1 + (t * ‖θ‖⁻¹) • θ) U (𝓝 (θ1 + t • d)) := by
      have k0 : Tendsto (fun θ : (Fin p → ℝ) × ℝ => t * ‖θ‖⁻¹) U (𝓝 (t * 0)) := (tendsto_inv_atTop_zero.comp far).const_mul t
      rw [mul_zero] at k0
      have k1 := ((k0.const_sub 1).smul_const θ1).add (hlim.const_smul t)
      simp only [sub_zero, one_smul, smul_smul] at k1
      exact k1
    have q0 : 0 < (θ1 + t • d).2 := by simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul, hθ1]; exact add_pos_of_pos_of_nonneg one_pos (mul_nonneg t0 nonneg)
    by_contra hlt
    have ev := p1.eventually (edge_upper hr he (θ1 + t • d) (Y := m) fun _ => not_le.1 hlt)
    obtain ⟨θ, b1, b2, b3⟩ := (ev.and (mem.and (far.eventually_ge_atTop (max 1 t)))).exists
    have f0 : 0 < ‖θ‖ := one_pos.trans_le ((le_max_left _ _).trans b3)
    have l0 : 0 ≤ t * ‖θ‖⁻¹ := mul_nonneg t0 (inv_nonneg.2 f0.le)
    have l1 : t * ‖θ‖⁻¹ ≤ 1 := by rw [mul_inv_le_iff₀ f0, one_mul]; exact (le_max_right _ _).trans b3
    have con := (edge_strict hr he hrank).concaveOn.2 w1 b2.1 (sub_nonneg.2 l1) l0 (sub_add_cancel 1 _)
    have g := goes_convex hr w1 b2.1 (sub_nonneg.2 l1) l0 (sub_add_cancel 1 _)
    have low : m ≤ (1 - t * ‖θ‖⁻¹) • normalSum rows x θ1 + (t * ‖θ‖⁻¹) • normalSum rows x θ := by
      simp only [smul_eq_mul]
      have := mul_le_mul_of_nonneg_left (min_le_right c (normalSum rows x θ1)) (sub_nonneg.2 l1)
      have := mul_le_mul_of_nonneg_left ((min_le_left c (normalSum rows x θ1)).trans b2.2) l0
      rw [← hm] at *; linarith
    exact absurd (low.trans con) (not_le.2 (b1 g))

end rows

#print axioms edge_strict
#print axioms edge_upper
#print axioms falls_along
#print axioms edge_level_compact

end Surpyval.TruncatedRegressions
