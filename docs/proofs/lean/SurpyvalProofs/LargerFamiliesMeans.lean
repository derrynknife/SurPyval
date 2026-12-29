import SurpyvalProofs.LargerFamiliesExpoLimits

/-!
Theorem 3 of larger_families.rst, second half: where every row is a unit found failed or one still running, Theorem 1 holds with the laws that give
the same chance of failure at every age among the limits; the best of them has the log-likelihood `V`.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesBounded Surpyval.LargerFamiliesLimits Surpyval.LargerFamiliesTypes
open Surpyval.LargerFamiliesGammaLimits Surpyval.LargerFamiliesExpoLimits

namespace Surpyval.LargerFamiliesMeans

variable {M : Set (ℝ → ℝ)}

/-- The finite ends of one-sided rows are within a stretch. -/
lemma ends_within (rows : List Row) : ∃ a b : ℝ, a ≤ b ∧ ∀ row ∈ rows, ∀ y, (row.known = .failedBy y ∨ row.known = .running y) → y ∈ Icc a b := by
  induction rows with
  | nil => exact ⟨0, 0, le_rfl, by simp⟩
  | cons row rows ih =>
    obtain ⟨a, b, hab, ih⟩ := ih
    obtain ⟨z, hz⟩ : ∃ z : ℝ, ∀ y, (row.known = .failedBy y ∨ row.known = .running y) → y = z := by
      cases hk : row.known with
      | failedAt y => exact ⟨0, by simp⟩
      | failedBetween l r => exact ⟨0, by simp⟩
      | running y => exact ⟨y, by simp⟩
      | failedBy y => exact ⟨y, by simp⟩
    refine ⟨min a z, max b z, (min_le_left _ _).trans (hab.trans (le_max_left _ _)), fun q hq y hy => ?_⟩
    rcases List.mem_cons.1 hq with rfl | hq
    · rw [hz y hy]; exact ⟨min_le_right _ _, le_max_right _ _⟩
    · have := ih q hq y hy
      exact ⟨(min_le_left _ _).trans this.1, this.2.trans (le_max_left _ _)⟩

/-- Members above `V` have a highest density that is not next to 0. -/
lemma low_one_sided (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows) (hA : 0 < foundFailed rows)
    (hB : 0 < stillRunning rows) {L : ℝ} (hL : level rows < L) :
    ∃ m, 0 < m ∧ ∀ g ∈ M, L ≤ logLik rows g → ∀ t, Peaked g t → m ≤ g t := by
  obtain ⟨a, b, hab, hends⟩ := ends_within rows
  set A := foundFailed rows with hAd
  set B := stillRunning rows with hBd
  have hN : 0 < A + B := by positivity
  have hw : 0 < b - a + 1 := by linarith
  have hgap : 0 < L - level rows := by linarith
  refine ⟨(L - level rows) / (2 * (A + B) * (b - a + 1)), by positivity, fun g hg hLg t ht => ?_⟩
  have hM0 := ht.pos t
  set η := g t * (b - a) with hη
  have hη0 : 0 ≤ η := mul_nonneg hM0.le (by linarith)
  set F := fun y => ∫ z in Iic y, g z with hF
  have hFa := up_to_mem ht.pos ht.integrable ht.one a
  have near : ∀ y ∈ Icc a b, F a ≤ F y ∧ F y ≤ F a + η := by
    intro y hy
    have split : F y = F a + ∫ z in Ioc a y, g z := by
      rw [hF]; simp only
      rw [← setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc ht.integrable.integrableOn ht.integrable.integrableOn,
        Iic_union_Ioc_eq_Iic hy.1]
    have h1 : 0 ≤ ∫ z in Ioc a y, g z := integral_nonneg fun z => (ht.pos z).le
    have h2 := setIntegral_mono_on (f := g) (g := fun _ => g t) (s := Ioc a y) ht.integrable.integrableOn (integrableOn_const (by simp))
      measurableSet_Ioc fun z _ => ht.top z
    rw [setIntegral_const, Real.volume_real_Ioc_of_le hy.1, smul_eq_mul] at h2
    have h3 : (y - a) * g t ≤ η := by rw [hη, mul_comm]; exact mul_le_mul_of_nonneg_left (by linarith [hy.2]) hM0.le
    exact ⟨by linarith, by linarith⟩
  set p := F a with hp
  -- every row at its best within the stretch
  have hsum := tangents_sum rows (log (p + η)) 0 (log (1 - p + η)) 0 0
  have hle : logLik rows g ≤ A * log (p + η) + B * log (1 - p + η) := by
    have e : foundFailed rows * log (p + η) + 0 * (sumFailed rows - foundFailed rows * 0) + stillRunning rows * log (1 - p + η) +
        0 * (sumRunning rows - stillRunning rows * 0) = A * log (p + η) + B * log (1 - p + η) := by ring
    rw [logLik_oneSided ht.integrable ht.one hs, ← e, ← hsum]
    refine List.sum_le_sum fun row hr => ?_
    have h0 := hs row hr
    have hn := (h row hr).1
    have hend := hends row hr
    obtain ⟨known, n⟩ := row
    match known with
    | .failedAt y => exact h0.elim
    | .failedBetween l r => exact h0.elim
    | .running y =>
      have hy := near y (hend y (Or.inr rfl))
      have hy1 := up_to_mem ht.pos ht.integrable ht.one y
      have : log (1 - F y) ≤ log (1 - p + η) := log_le_log (by linarith [hy1.2]) (by linarith [hy.1])
      show n * log (1 - F y) ≤ n * (log (1 - p + η) + 0 * (y - 0))
      rw [zero_mul, add_zero]; exact mul_le_mul_of_nonneg_left this (le_of_lt hn)
    | .failedBy y =>
      have hy := near y (hend y (Or.inl rfl))
      have hy1 := up_to_mem ht.pos ht.integrable ht.one y
      have : log (F y) ≤ log (p + η) := log_le_log hy1.1 hy.2
      show n * log (F y) ≤ n * (log (p + η) + 0 * (y - 0))
      rw [zero_mul, add_zero]; exact mul_le_mul_of_nonneg_left this (le_of_lt hn)
  have h2 : 0 < 1 + 2 * η := by linarith
  have x0 : 0 < (p + η) / (1 + 2 * η) := div_pos (by linarith [hFa.1]) h2
  have ex : 1 - (p + η) / (1 + 2 * η) = (1 - p + η) / (1 + 2 * η) := by field_simp; ring
  have x1 : (p + η) / (1 + 2 * η) < 1 := (div_lt_one h2).2 (by linarith [hFa.2])
  have hv := (share_le hA hB x0 x1).1
  rw [ex, log_div (by linarith [hFa.1]) h2.ne', log_div (by linarith [hFa.2]) h2.ne'] at hv
  have hlog : log (1 + 2 * η) ≤ 2 * η := by have := log_le_sub_one_of_pos h2; linarith
  have hlev : level rows = A * log (A / (A + B)) + B * log (1 - A / (A + B)) := rfl
  have key : L - level rows ≤ 2 * (A + B) * η := by
    have := mul_le_mul_of_nonneg_left hlog hN.le
    rw [hlev]; nlinarith
  rw [div_le_iff₀ (by positivity)]
  have : 2 * (A + B) * η ≤ g t * (2 * (A + B) * (b - a + 1)) := by
    rw [hη]; nlinarith [mul_pos hN hM0]
  linarith

/-- **Theorem 3** of larger_families.rst, second half, for any family of the page. With units found failed and units still running only, and no age
that explains them all, there is a best answer if and only if some member is at least as likely as `V` and as every limit law under
which the data are possible. (Where the mean age of those found failed is not above that of those running no member is as
likely as `V`, by the first half.) -/
theorem families_best_iff_one_sided (hc : LogConcaveLaws M) (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    (near : ∀ μ, IsLimitLaw hM μ → Possible rows μ → ∀ e > 0, ∃ g ∈ M, limLogLik rows μ - e < logLik rows g) :
    (∃ g, IsBest M rows g) ↔ ∃ g ∈ M, level rows ≤ logLik rows g ∧
      ∀ μ, IsLimitLaw hM μ → Possible rows μ → limLogLik rows μ ≤ logLik rows g := by
  obtain ⟨hA, hB⟩ := both_kinds h hs hno
  constructor
  · rintro ⟨g, hg, hb⟩
    refine ⟨g, hg, le_of_forall_pos_lt_add fun e he => ?_, fun μ hμ hp => le_of_forall_pos_lt_add fun e he => ?_⟩
    · obtain ⟨f, hf, hlt⟩ := families_near_level hc hM ⟨g, hg⟩ hs hA hB he
      linarith [hb f hf]
    · obtain ⟨f, hf, hlt⟩ := near μ hμ hp e he
      linarith [hb f hf]
  · rintro ⟨g, hg, hlev, hle⟩
    by_cases hall : ∀ f ∈ M, logLik rows f ≤ logLik rows g
    · exact ⟨g, hg, hall⟩
    push Not at hall
    obtain ⟨f, hf, hlt⟩ := hall
    -- above `V` the peaks are bounded
    obtain ⟨m, hm0, low⟩ := low_one_sided hM h hs hA hB (hlev.trans_lt hlt)
    have kinds : (∃ q ∈ rows, ∃ y, q.known.range ⊆ Ici y) ∧ ∃ q ∈ rows, ∃ y, q.known.range ⊆ Iic y := by
      obtain ⟨i, hi, j, hj, l, r, -, hli, hrj⟩ := two_apart hno
      exact ⟨⟨i, hi, l, hli⟩, ⟨j, hj, r, hrj⟩⟩
    obtain ⟨⟨q, hq, hq2⟩, hend⟩ := kinds
    obtain ⟨μ, hμ, hpos, hsup⟩ := exists_limit_of hM h ⟨q, hq⟩ hf (bounds_of_low hc hM h hno hm0 low ⟨q, hq, hq2⟩ hend)
    rcases hμ with ⟨k, hk, e⟩ | hlim
    · obtain ⟨ψ, law, -⟩ := hc k hk
      have hcont : Continuous k := continuous_iff_continuousAt.2 fun z => (law.slope z).continuousAt
      refine ⟨k, hk, fun f' hf' => (hsup f' hf').trans (le_of_eq ?_)⟩
      rw [e, limLogLik_member (hM.pos k hk) (hM.integrable k hk) hcont]
    · exact absurd ((hsup f hf).trans (hle μ hlim hpos)) (not_le.2 hlt)

/-! ## The two families -/

lemma gg_near {rows : List Row} {μ : ProbabilityMeasure ℝ} (hμ : IsLimitLaw gg_laws μ) (hp : Possible rows μ) :
    ∀ e > 0, ∃ g ∈ GG, limLogLik rows μ - e < logLik rows g := by
  intro e he
  have dens : ∀ g ∈ GG, IsDensity g := fun g hg => ⟨fun y => (gg_laws.pos g hg y).le, gg_laws.integrable g hg, gg_laws.one g hg⟩
  obtain ⟨m, r, hr, h | h⟩ := gg_limit_laws hμ
  · obtain ⟨s, hs, -, hlim⟩ := powerLaw_near m hr
    rw [h, limLogLik_density (powerLaw_density m hr) (powerLaw_side m hr)]
    have hp' : PossibleD rows (powerLaw m r) := fun row hr' => by
      have := hp row hr'; rwa [h, limLik_density (powerLaw_density m hr) (powerLaw_side m hr)] at this
    obtain ⟨n, hn⟩ := ((logLik_tendsto (fun n => dens _ (hs n)) (powerLaw_density m hr) hlim hp').eventually_const_lt
      (show logLik rows (powerLaw m r) - e < logLik rows (powerLaw m r) by linarith)).exists
    exact ⟨_, hs n, hn⟩
  · obtain ⟨s, -, hs, hlim⟩ := powerLaw_near (-m) hr
    rw [h, limLogLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)]
    have hp' : PossibleD rows (paretoLaw m r) := fun row hr' => by
      have := hp row hr'; rwa [h, limLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)] at this
    obtain ⟨n, hn⟩ := ((logLik_tendsto (fun n => dens _ (hs n)) (paretoLaw_density m hr)
      (fun y => by rw [paretoLaw_reversed]; exact hlim (-y)) hp').eventually_const_lt
      (show logLik rows (paretoLaw m r) - e < logLik rows (paretoLaw m r) by linarith)).exists
    exact ⟨_, hs n, hn⟩

lemma ew_near {rows : List Row} {μ : ProbabilityMeasure ℝ} (hμ : IsLimitLaw ew_laws μ) (hp : Possible rows μ) :
    ∀ e > 0, ∃ g ∈ EW, limLogLik rows μ - e < logLik rows g := by
  intro e he
  obtain ⟨r, hr, ⟨a, h⟩ | ⟨a, h⟩⟩ := ew_limit_laws hμ
  · obtain ⟨s, hs, hlim⟩ := ew_power_near a hr
    rw [h, limLogLik_density (powerLaw_density a hr) (powerLaw_side a hr)]
    have hp' : PossibleD rows (powerLaw a r) := fun row hr' => by
      have := hp row hr'; rwa [h, limLik_density (powerLaw_density a hr) (powerLaw_side a hr)] at this
    obtain ⟨n, hn⟩ := ((logLik_tendsto (fun n => ew_density (hs n)) (powerLaw_density a hr) hlim hp').eventually_const_lt
      (show logLik rows (powerLaw a r) - e < logLik rows (powerLaw a r) by linarith)).exists
    exact ⟨_, hs n, hn⟩
  · obtain ⟨s, hs, hlim⟩ := ew_frechet_near hr a
    rw [h, limLogLik_density (frechetLaw_density hr a) (frechetLaw_side r a)]
    have hp' : PossibleD rows (frechetLaw r a) := fun row hr' => by
      have := hp row hr'; rwa [h, limLik_density (frechetLaw_density hr a) (frechetLaw_side r a)] at this
    obtain ⟨n, hn⟩ := ((logLik_tendsto (fun n => ew_density (hs n)) (frechetLaw_density hr a) hlim hp').eventually_const_lt
      (show logLik rows (frechetLaw r a) - e < logLik rows (frechetLaw r a) by linarith)).exists
    exact ⟨_, hs n, hn⟩

/-- What **Theorems 1 and 3** of larger_families.rst say for a `GeneralizedGamma` in hand: with one-sided rows and no age that explains them all, a
member as likely as `V`, as every power law that stops at an age and as every Pareto law that begins at one (among those under which the data
are possible) shows that there is a best answer. -/
theorem gg_best_one_sided {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    {g : ℝ → ℝ} (hg : g ∈ GG) (hV : level rows ≤ logLik rows g)
    (hle : ∀ m r, 0 < r → (PossibleD rows (powerLaw m r) → logLik rows (powerLaw m r) ≤ logLik rows g) ∧
      (PossibleD rows (paretoLaw m r) → logLik rows (paretoLaw m r) ≤ logLik rows g)) : ∃ g, IsBest GG rows g := by
  refine (families_best_iff_one_sided gg_logConcave gg_laws h hs hno fun μ hμ hp => gg_near hμ hp).2 ⟨g, hg, hV, fun μ hμ hp => ?_⟩
  obtain ⟨m, r, hr, e | e⟩ := gg_limit_laws hμ
  · rw [e, limLogLik_density (powerLaw_density m hr) (powerLaw_side m hr)]
    refine (hle m r hr).1 fun row hr' => ?_
    have := hp row hr'; rwa [e, limLik_density (powerLaw_density m hr) (powerLaw_side m hr)] at this
  · rw [e, limLogLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)]
    refine (hle m r hr).2 fun row hr' => ?_
    have := hp row hr'; rwa [e, limLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)] at this

/-- The same for an `ExpoWeibull` in hand, with the power laws and the Frechet laws. -/
theorem ew_best_one_sided {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    {g : ℝ → ℝ} (hg : g ∈ EW) (hV : level rows ≤ logLik rows g)
    (hle : ∀ r, 0 < r → ∀ a, (PossibleD rows (powerLaw a r) → logLik rows (powerLaw a r) ≤ logLik rows g) ∧
      (PossibleD rows (frechetLaw r a) → logLik rows (frechetLaw r a) ≤ logLik rows g)) : ∃ g, IsBest EW rows g := by
  refine (families_best_iff_one_sided ew_logConcave ew_laws h hs hno fun μ hμ hp => ew_near hμ hp).2 ⟨g, hg, hV, fun μ hμ hp => ?_⟩
  obtain ⟨r, hr, ⟨a, e⟩ | ⟨a, e⟩⟩ := ew_limit_laws hμ
  · rw [e, limLogLik_density (powerLaw_density a hr) (powerLaw_side a hr)]
    refine (hle r hr a).1 fun row hr' => ?_
    have := hp row hr'; rwa [e, limLik_density (powerLaw_density a hr) (powerLaw_side a hr)] at this
  · rw [e, limLogLik_density (frechetLaw_density hr a) (frechetLaw_side r a)]
    refine (hle r hr a).2 fun row hr' => ?_
    have := hp row hr'; rwa [e, limLik_density (frechetLaw_density hr a) (frechetLaw_side r a)] at this

/-- **Theorem 3** of larger_families.rst, second half, for the `GeneralizedGamma`: with one-sided rows and no age that explains them all there is a best
answer exactly when some member is at least as likely as `V`, as every power law that stops at an age and as every Pareto law that begins at one
(among those under which the data are possible). -/
theorem gg_best_iff_one_sided {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) :
    (∃ g, IsBest GG rows g) ↔ ∃ g ∈ GG, level rows ≤ logLik rows g ∧
      ∀ m r, 0 < r → (PossibleD rows (powerLaw m r) → logLik rows (powerLaw m r) ≤ logLik rows g) ∧
        (PossibleD rows (paretoLaw m r) → logLik rows (paretoLaw m r) ≤ logLik rows g) := by
  have dens : ∀ g ∈ GG, IsDensity g := fun g hg => ⟨fun y => (gg_laws.pos g hg y).le, gg_laws.integrable g hg, gg_laws.one g hg⟩
  refine ⟨fun hbest => ?_, fun ⟨g, hg, hV, hle⟩ => gg_best_one_sided h hs hno hg hV hle⟩
  obtain ⟨g₁, h₁, hV, -⟩ := (families_best_iff_one_sided gg_logConcave gg_laws h hs hno fun μ hμ hp => gg_near hμ hp).1 hbest
  obtain ⟨g, hg, hb⟩ := hbest
  refine ⟨g, hg, hV.trans (hb _ h₁), fun m r hr => ⟨fun hp => ?_, fun hp => ?_⟩⟩
  · obtain ⟨s, hs, -, hlim⟩ := powerLaw_near m hr
    exact le_of_tendsto' (logLik_tendsto (fun n => dens _ (hs n)) (powerLaw_density m hr) hlim hp) fun n => hb _ (hs n)
  · obtain ⟨s, -, hs, hlim⟩ := powerLaw_near (-m) hr
    exact le_of_tendsto' (logLik_tendsto (fun n => dens _ (hs n)) (paretoLaw_density m hr)
      (fun y => by rw [paretoLaw_reversed]; exact hlim (-y)) hp) fun n => hb _ (hs n)

/-- **Theorem 3**, second half, for the `ExpoWeibull`, with the power laws and the Frechet laws. -/
theorem ew_best_iff_one_sided {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : OneSided rows) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) :
    (∃ g, IsBest EW rows g) ↔ ∃ g ∈ EW, level rows ≤ logLik rows g ∧
      ∀ r, 0 < r → ∀ a, (PossibleD rows (powerLaw a r) → logLik rows (powerLaw a r) ≤ logLik rows g) ∧
        (PossibleD rows (frechetLaw r a) → logLik rows (frechetLaw r a) ≤ logLik rows g) := by
  refine ⟨fun hbest => ?_, fun ⟨g, hg, hV, hle⟩ => ew_best_one_sided h hs hno hg hV hle⟩
  obtain ⟨g₁, h₁, hV, -⟩ := (families_best_iff_one_sided ew_logConcave ew_laws h hs hno fun μ hμ hp => ew_near hμ hp).1 hbest
  obtain ⟨g, hg, hb⟩ := hbest
  refine ⟨g, hg, hV.trans (hb _ h₁), fun r hr a => ⟨fun hp => ?_, fun hp => ?_⟩⟩
  · obtain ⟨s, hs, hlim⟩ := ew_power_near a hr
    exact le_of_tendsto' (logLik_tendsto (fun n => ew_density (hs n)) (powerLaw_density a hr) hlim hp) fun n => hb _ (hs n)
  · obtain ⟨s, hs, hlim⟩ := ew_frechet_near hr a
    exact le_of_tendsto' (logLik_tendsto (fun n => ew_density (hs n)) (frechetLaw_density hr a) hlim hp) fun n => hb _ (hs n)

end Surpyval.LargerFamiliesMeans

#print axioms Surpyval.LargerFamiliesMeans.families_best_iff_one_sided
#print axioms Surpyval.LargerFamiliesMeans.gg_best_one_sided
#print axioms Surpyval.LargerFamiliesMeans.ew_best_one_sided
#print axioms Surpyval.LargerFamiliesMeans.gg_best_iff_one_sided
#print axioms Surpyval.LargerFamiliesMeans.ew_best_iff_one_sided
