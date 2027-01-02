import SurpyvalProofs.MeasureSpacingsOne

/-!
# The product of spacings of a Weibull without windows: the climb, and the fit in hand

"One peak and convergence" and "the fit in hand" after Theorem 7 of `docs/proofs/other_measures.rst`, for the Weibull, with units that failed in a range allowed. See the
head of `MeasureSpacingsBest.lean`.
-/

open Real Set Filter Topology InnerProductSpace

namespace Surpyval.MeasureSpacings

open FirstPageLaw FirstPageRows FirstPageExists FirstPageLooked FirstPageClimb FirstPageCeiling FirstPageFamilies FirstPageMembers

variable {rows : List Row}

/-! ## Two functions that are the same on the parameters have the same climbs -/

section
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {U : Set E} {ℓ ℓ' : E → ℝ}

lemma taken_same (hU : IsOpen U) (e : ∀ y ∈ U, ℓ y = ℓ' y) {P : E →ₗ[ℝ] E} {x : E} (hx : x ∈ U) (s : ℝ) :
    gradient ℓ x = gradient ℓ' x ∧ (Taken U ℓ P x s ↔ Taken U ℓ' P x s) := by
  have g : gradient ℓ x = gradient ℓ' x := by
    have : ℓ =ᶠ[𝓝 x] ℓ' := by filter_upwards [hU.mem_nhds hx] with y hy using e y hy
    rw [gradient, gradient, this.fderiv_eq]
  refine ⟨g, ?_⟩
  unfold Taken
  rw [g, e x hx]
  exact and_congr_right fun hm => by rw [e _ hm]

lemma climb_same (hU : IsOpen U) (e : ∀ y ∈ U, ℓ y = ℓ' y) {lo hi : ℝ} {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E} (hx : IsClimb U ℓ lo hi P x) (h0 : x 0 ∈ U) :
    IsClimb U ℓ' lo hi P x := by
  obtain ⟨h1, h2⟩ := hx
  have inU : ∀ k, x k ∈ U := by
    intro k
    induction k with
    | zero => exact h0
    | succ k ih =>
      obtain ⟨j, ⟨hj, -⟩, e1⟩ := h2 k
      rw [e1]; exact hj.1
  refine ⟨h1, fun k => ?_⟩
  obtain ⟨j, hj, e1⟩ := h2 k
  refine ⟨j, ?_, by rw [e1, (taken_same (P := P k) hU e (inU k) 1).1]⟩
  have : {j : ℕ | Taken U ℓ' (P k) (x k) ((1 / 2) ^ j)} = {j | Taken U ℓ (P k) (x k) ((1 / 2) ^ j)} := by
    ext j; exact ((taken_same (P := P k) hU e (inU k) _).2).symm
  rwa [this]
end

/-! ## The climb -/

/-- The log of the product of spacings at the parameters `y = (alpha, beta)`. -/
noncomputable def spacingsAt (rows : List Row) (y : Params 2) : ℝ := logSpacings rows (y 0) (y 1)

/-- The parameters of a Weibull: both above 0. -/
def parameters : Set (Params 2) := {y | pair y ∈ scales}

lemma lik_same (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) {θ : ℝ × ℝ} (hθ : θ ∈ scales) :
    FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows)) θ = logSpacings rows θ.1 θ.2 := by
  rw [lik_asUnits (madeUp_noWindow hw) hθ, (spacings_is_likelihood h).2 _ _ hθ.1 hθ.2]

lemma onlyBest_same (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) {θ : ℝ × ℝ} (k : IsOnlyBest scales (FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows))) θ) :
    IsBestSpacings rows θ.1 θ.2 ∧ ∀ a b, 0 < a → 0 < b → (a, b) ≠ θ → logSpacings rows a b < logSpacings rows θ.1 θ.2 := by
  obtain ⟨hθ, k⟩ := k
  have lt : ∀ a b, 0 < a → 0 < b → (a, b) ≠ θ → logSpacings rows a b < logSpacings rows θ.1 θ.2 := by
    intro a b ha hb hne
    have := k (a, b) ⟨ha, hb⟩ hne
    rwa [lik_same h hw hθ, lik_same h hw (θ := (a, b)) ⟨ha, hb⟩] at this
  refine ⟨⟨hθ.1, hθ.2, fun a b ha hb => ?_⟩, lt⟩
  rcases eq_or_ne (a, b) θ with rfl | hne
  · exact le_rfl
  · exact (lt a b ha hb hne).le

/-- **No other peak and no other flat point.** A Weibull at which the product of spacings is as high as at all near it, or at which its slope is zero, is the only best one,
unless the rows all end at one age and there is no tie. -/
theorem spacings_only_peak (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (h2 : ¬NoTies rows ∨ TwoEndAges rows) {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hd : IsLocalMax (fun θ : ℝ × ℝ => logSpacings rows θ.1 θ.2) (a, b) ∨ HasFDerivAt (fun θ : ℝ × ℝ => logSpacings rows θ.1 θ.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (a, b)) :
    IsBestSpacings rows a b ∧ ∀ a' b', 0 < a' → 0 < b' → (a', b') ≠ (a, b) → logSpacings rows a' b' < logSpacings rows a b := by
  have hl := asUnits_legal (madeUp_legal h) (madeUp_noWindow hw)
  have hθ : ((a, b) : ℝ × ℝ) ∈ scales := ⟨ha, hb⟩
  have near : FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows)) =ᶠ[𝓝 (a, b)] fun θ => logSpacings rows θ.1 θ.2 := by
    filter_upwards [member.isOpen.mem_nhds hθ] with θ hθ using lik_same h hw hθ
  -- the ends are at two times
  have hr : Spread (rowsOf .log (asUnits (madeUp rows))) := by
    have ends : ∀ e, (∃ row ∈ madeUp rows, row.HasEnd e) → (∃ r ∈ rowsOf .log (asUnits (madeUp rows)), r.Exact) ∨
        ∃ r ∈ rowsOf .log (asUnits (madeUp rows)), r.EndAt (log e) := by
      rintro e ⟨row, hm, h0, k⟩
      have hm' : (⟨row.seen, row.n⟩ : Units) ∈ asUnits (madeUp rows) := List.mem_map.mpr ⟨row, hm, rfl⟩
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt y => exact Or.inl ⟨_, mem_rowsOf.mpr ⟨_, hm', by simp [Units.Empty], rfl⟩, _, rfl⟩
      | running y =>
        have k : e = y := k
        subst k
        refine Or.inr ⟨_, mem_rowsOf.mpr ⟨_, hm', by simp [Units.Empty, h0.ne'], rfl⟩, ?_⟩
        simp [TimeRow.EndAt, Units.row, Clock.time, h0.ne']
      | failedBy y =>
        have k : e = y := k
        subst k
        refine Or.inr ⟨_, mem_rowsOf.mpr ⟨_, hm', by simp [Units.Empty], rfl⟩, ?_⟩
        simp [TimeRow.EndAt, Units.row, Clock.time, h0.ne']
      | failedBetween p q =>
        refine Or.inr ⟨_, mem_rowsOf.mpr ⟨_, hm', by simp [Units.Empty], rfl⟩, ?_⟩
        rcases (show e = p ∨ e = q from k) with rfl | rfl <;> simp [TimeRow.EndAt, Units.row, Clock.time, h0.ne']
    rcases twoAges_madeUp h h2 with ⟨row, hm, x, hs⟩ | ⟨e, e', hne, k1, k2⟩
    · refine Or.inl ⟨_, mem_rowsOf.mpr ⟨_, List.mem_map.mpr ⟨row, hm, rfl⟩, by simp [Units.Empty, hs], rfl⟩, log x, ?_⟩
      simp [Units.row, hs, Clock.at]
    · have p1 : 0 < e := by obtain ⟨row, -, k, -⟩ := k1; exact k
      have p2 : 0 < e' := by obtain ⟨row, -, k, -⟩ := k2; exact k
      rcases ends e k1 with k | ⟨r1, m1, k1⟩
      · exact Or.inl k
      rcases ends e' k2 with k | ⟨r2, m2, k2⟩
      · exact Or.inl k
      exact Or.inr ⟨r1, m1, r2, m2, _, _, k1, k2, fun k => hne (log_injOn_pos p1 p2 k)⟩
  refine onlyBest_same h hw (family_only_peak member hl hr hθ (hd.imp (fun hd => ?_) fun hd => hd.congr_of_eventuallyEq near))
  have := near.self_of_nhds
  filter_upwards [hd, near] with θ k1 k2
  rw [k2, this]; exact k1

/-- **Convergence, cases 1 and 2.** With failures at two different ages, two failures at one age, or a range that starts after the age 0, and no one age that explains every row,
a climb in `(alpha, beta)` from any start converges to the only best Weibull. A climb (`IsClimb`) goes along the slope, turned and stretched by a matrix whose eigenvalues stay
between two numbers above 0, and halves its step until it gains enough. -/
theorem spacings_climb (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : Enough rows) (hn : ¬OneAgeExplains rows) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → Params 2 →ₗ[ℝ] Params 2} {y : ℕ → Params 2} (hy : IsClimb parameters (spacingsAt rows) lo hi P y) (h0 : y 0 ∈ parameters) :
    ∃ a b, IsBestSpacings rows a b ∧ (∀ a' b', 0 < a' → 0 < b' → (a', b') ≠ (a, b) → logSpacings rows a' b' < logSpacings rows a b) ∧
      Tendsto (fun j => pair (y j)) atTop (𝓝 (a, b)) := by
  have hl := asUnits_legal (madeUp_legal h) (madeUp_noWindow hw)
  have hn' : ¬OneAge .log (asUnits (madeUp rows)) := by rwa [oneAge_iff (madeUp_legal h) (madeUp_noWindow hw), explains_madeUp h hw]
  have hU : IsOpen parameters := member.isOpen.preimage smooth_pair.continuous
  have same : ∀ y ∈ parameters, spacingsAt rows y = FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows)) (pair y) := fun y hy => (lik_same h hw hy).symm
  obtain ⟨θ, k, hlim⟩ := family_climb member hl (twoEnds_asUnits (enough_twoEnds h he)) hn' hlo (climb_same hU same hy h0) h0
  obtain ⟨k1, k2⟩ := onlyBest_same h hw k
  exact ⟨θ.1, θ.2, k1, k2, hlim⟩

/-! ### The same in the coordinates of the page's steps -/

section
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {U : Set E} {ℓ ℓ' : E → ℝ} {c : ℝ}

/-- A number added to the function changes no step. -/
lemma taken_add (hU : IsOpen U) (e : ∀ y ∈ U, ℓ' y = ℓ y + c) {P : E →ₗ[ℝ] E} {x : E} (hx : x ∈ U) (s : ℝ) :
    gradient ℓ x = gradient ℓ' x ∧ (Taken U ℓ P x s ↔ Taken U ℓ' P x s) := by
  have g : gradient ℓ x = gradient ℓ' x := by
    have : ℓ' =ᶠ[𝓝 x] fun y => ℓ y + c := by filter_upwards [hU.mem_nhds hx] with y hy using e y hy
    rw [gradient, gradient, this.fderiv_eq, fderiv_add_const]
  refine ⟨g, ?_⟩
  unfold Taken
  rw [← g, e x hx]
  refine and_congr_right fun hm => ?_
  rw [e _ hm]
  constructor <;> intro k <;> linarith

lemma climb_add (hU : IsOpen U) (e : ∀ y ∈ U, ℓ' y = ℓ y + c) {lo hi : ℝ} {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E} (hx : IsClimb U ℓ lo hi P x) (h0 : x 0 ∈ U) :
    IsClimb U ℓ' lo hi P x := by
  obtain ⟨h1, h2⟩ := hx
  have inU : ∀ k, x k ∈ U := by
    intro k
    induction k with
    | zero => exact h0
    | succ k ih =>
      obtain ⟨j, ⟨hj, -⟩, e1⟩ := h2 k
      rw [e1]; exact hj.1
  refine ⟨h1, fun k => ?_⟩
  obtain ⟨j, hj, e1⟩ := h2 k
  refine ⟨j, ?_, by rw [e1, (taken_add (P := P k) hU e (inU k) 1).1]⟩
  have : {j : ℕ | Taken U ℓ' (P k) (x k) ((1 / 2) ^ j)} = {j | Taken U ℓ (P k) (x k) ((1 / 2) ^ j)} := by
    ext j; exact ((taken_add (P := P k) hU e (inU k) _).2).symm
  rwa [this]
end

/-- The log of the product of spacings at the coordinates `(a, b) = (beta log alpha, beta)` of the page, in which its steps are straight. -/
noncomputable def spacingsOnLine (rows : List Row) (y : Params 2) : ℝ := logSpacings rows (toScale (y 0, y 1)).1 (toScale (y 0, y 1)).2

/-- **Theorem 5 of "Direct Fits by Moments and Spacings", for the Weibull.** The same convergence where the climb is made in `(a, b) = (beta log alpha, beta)`: from any start it
converges to the only best Weibull. -/
theorem spacings_climb_on_line (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : Enough rows) (hn : ¬OneAgeExplains rows) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → Params 2 →ₗ[ℝ] Params 2} {y : ℕ → Params 2} (hy : IsClimb {x : Params 2 | 0 < x 1} (spacingsOnLine rows) lo hi P y) (h0 : 0 < y 0 1) :
    ∃ a b, IsBestSpacings rows a b ∧ (∀ a' b', 0 < a' → 0 < b' → (a', b') ≠ (a, b) → logSpacings rows a' b' < logSpacings rows a b) ∧
      Tendsto (fun j => toScale (y j 0, y j 1)) atTop (𝓝 (a, b)) := by
  have hl := asUnits_legal (madeUp_legal h) (madeUp_noWindow hw)
  have hn' : ¬OneAge .log (asUnits (madeUp rows)) := by rwa [oneAge_iff (madeUp_legal h) (madeUp_noWindow hw), explains_madeUp h hw]
  have hU : IsOpen {x : Params 2 | 0 < x 1} := parameters_ab.isOpen
  have same : ∀ y ∈ {x : Params 2 | 0 < x 1}, ell smallest (rowsOf .log (asUnits (madeUp rows))) (y 0, y 1) =
      spacingsOnLine rows y + ((asUnits (madeUp rows)).map (Units.extra .log)).sum := by
    intro y hy
    have hp : ((y 0, y 1) : ℝ × ℝ) ∈ half := hy
    have hs := member.maps' hp
    have e1 := family_lik_eq member hl hs
    rw [member.right _ hp, lik_same h hw hs] at e1
    show _ = logSpacings rows (toScale (y 0, y 1)).1 (toScale (y 0, y 1)).2 + _
    rw [e1]; ring
  obtain ⟨p, hp, best, hlim⟩ := climb_to_best member.second (rows_legal hl) (bounded_of_twoEnds hl (twoEnds_asUnits (enough_twoEnds h he))) (by rwa [← explained_iff hl]) parameters_ab hlo
    (climb_add hU same hy h0) h0
  have k : IsOnlyBest scales (FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows))) (toScale p) := by
    refine ⟨member.maps' hp, fun θ hθ hne => ?_⟩
    rw [family_lik_eq member hl hθ, family_lik_eq member hl (member.maps' hp), member.right p hp]
    have := best _ (member.maps hθ) fun e => hne (by rw [← e, member.left θ hθ])
    linarith
  obtain ⟨k1, k2⟩ := onlyBest_same h hw k
  refine ⟨_, _, k1, k2, ?_⟩
  have c : Continuous fun y : Params 2 => ((y 0, y 1) : ℝ × ℝ) := by fun_prop
  have l : Tendsto (fun j => ((y j 0, y j 1) : ℝ × ℝ)) atTop (𝓝 p) := by
    exact (c.tendsto _).comp hlim
  have hc : ContinuousAt toScale p := by
    unfold toScale
    refine ContinuousAt.prodMk ?_ continuousAt_snd
    exact continuous_exp.continuousAt.comp (continuousAt_fst.div continuousAt_snd (ne_of_gt hp))
  exact hc.tendsto.comp l

/-- At a flat law the first page's log-likelihood is that of one chance of failure `c` at every age. -/
lemma ell_flat (hl : ∀ row ∈ rows, row.Legal) (ho : ∀ row ∈ rows, row.OnlyCensored) (a : ℝ) :
    ell smallest (rowsOf .log (asUnits rows)) (a, 0) = (rows.map Row.found).sum * log (smallest.F (-a)) + (rows.map Row.alive).sum * log (1 - smallest.F (-a)) := by
  classical
  induction rows with
  | nil => simp [asUnits, rowsOf, ell]
  | cons row rows ih =>
    have ih := ih (fun r hr => hl r (List.mem_cons_of_mem _ hr)) fun r hr => ho r (List.mem_cons_of_mem _ hr)
    have hl := hl row List.mem_cons_self
    have ho := ho row List.mem_cons_self
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, l0, hl⟩ := hl
    simp only [asUnits, rowsOf, ell, List.map_cons, List.sum_cons] at ih ⊢
    by_cases hemp : Units.Empty .log ⟨seen, n⟩
    · rw [List.filter_cons_of_neg (by simpa using hemp), ih]
      obtain ⟨-, hs⟩ := hemp
      have hs : seen = .running 0 := hs
      subst hs
      simp [Row.found, Row.alive]
    · rw [List.filter_cons_of_pos (by simpa using hemp), List.map_cons, List.map_cons, List.sum_cons, ih]
      have one : TimeRow.value smallest a 0 (Units.row .log ⟨seen, n⟩) =
          Row.found ⟨seen, l, r, n⟩ * log (smallest.F (-a)) + Row.alive ⟨seen, l, r, n⟩ * log (1 - smallest.F (-a)) := by
        cases seen with
        | failedAt x => exact ho.elim
        | running x =>
          have hx : x ≠ 0 := fun e => hemp ⟨rfl, by rw [e]⟩
          have hx' : 0 < x := lt_of_le_of_ne (le_trans l0 hl.1) hx.symm
          simp [TimeRow.value, Units.row, Clock.time, hx, hx', Row.found, Row.alive, Law.chance, -EReal.coe_neg]
        | failedBy x =>
          have hx : 0 < x := lt_of_le_of_lt l0 hl.1
          simp [TimeRow.value, Units.row, Clock.time, hx.ne', Row.found, Row.alive, Law.chance, -EReal.coe_neg]
        | failedBetween p q =>
          obtain rfl : p = 0 := ho
          have hx : 0 < q := hl.2.1
          simp [TimeRow.value, Units.row, Clock.time, hx.ne', Row.found, Row.alive, Law.chance, -EReal.coe_neg]
      rw [one]; ring

/-- **Convergence, case 3.** One failure at a known age, or none, and otherwise only units found failed and units still running; no one age explains every row. A climb from any
start that is better than every flat law converges to the only best Weibull. A flat law gives one chance of failure `c` at every age. -/
theorem spacings_climb_one_failure (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) (he : ¬Enough rows) (hn : ¬OneAgeExplains rows) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → Params 2 →ₗ[ℝ] Params 2} {y : ℕ → Params 2} (hy : IsClimb parameters (spacingsAt rows) lo hi P y) (h0 : y 0 ∈ parameters)
    (hflat : ∀ c, 0 < c → c < 1 → (rows.map countsFailed).sum * log c + (rows.map countsRan).sum * log (1 - c) < spacingsAt rows (y 0)) :
    ∃ a b, IsBestSpacings rows a b ∧ (∀ a' b', 0 < a' → 0 < b' → (a', b') ≠ (a, b) → logSpacings rows a' b' < logSpacings rows a b) ∧
      Tendsto (fun j => pair (y j)) atTop (𝓝 (a, b)) := by
  have hlm := madeUp_legal h
  have hcm := madeUp_onlyCensored h hw he
  have hl := asUnits_legal hlm (madeUp_noWindow hw)
  have hn' : ¬OneAge .log (asUnits (madeUp rows)) := by rwa [oneAge_iff (madeUp_legal h) (madeUp_noWindow hw), explains_madeUp h hw]
  have hU : IsOpen parameters := member.isOpen.preimage smooth_pair.continuous
  have same : ∀ y ∈ parameters, spacingsAt rows y = FirstPageFamilies.lik weibF weibf (asUnits (madeUp rows)) (pair y) := fun y hy => (lik_same h hw hy).symm
  have ho : ∀ u ∈ asUnits (madeUp rows), u.OnlyLooked .log := by
    intro u hu
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hu
    have := hcm row hr
    obtain ⟨seen, l, r, n⟩ := row
    cases seen <;> first | exact this.elim | exact trivial | exact this
  -- the first page's log-likelihood is the same number here: no row has a density
  have extra : ((asUnits (madeUp rows)).map (Units.extra .log)).sum = 0 := by
    refine List.sum_eq_zero fun z hz => ?_
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hz
    have := ho u hu
    obtain ⟨seen, n⟩ := u
    cases seen <;> first | exact this.elim | rfl
  obtain ⟨θ, k, hlim⟩ := family_climb_looked member hl ho hn' hlo (climb_same hU same hy h0) h0 fun a => by
    have e := family_lik_eq member hl (θ := pair (y 0)) h0
    rw [extra, sub_zero, lik_same h hw h0] at e
    obtain ⟨e1, e2⟩ := weights_madeUp h hw he
    rw [ell_flat hlm hcm, ← e, e1, e2]
    exact hflat _ (smallest.F_pos _) (smallest.F_lt_one _)
  obtain ⟨k1, k2⟩ := onlyBest_same h hw k
  exact ⟨θ.1, θ.2, k1, k2, hlim⟩

/-! ## The fit in hand -/

/-- **The fit in hand** (Theorem 6 of the first page): with the slopes of the log of the product of spacings in `(a, b) = (beta log alpha, beta)`, taken at the fit and at three
points round it, each to within `ρ`, no Weibull has a product of spacings whose log is above that of the fit `(a₀, b₀)` by more than the number `gap`. -/
theorem spacings_gap (h : Data rows) (hw : ∀ row ∈ rows, row.NoWindow) {a₀ b₀ : ℝ} (ha₀ : 0 < a₀) (hb₀ : 0 < b₀)
    {Q : Params 2 ≃L[ℝ] Params 2} {e : Fin 3 → Params 2} {η ρ : ℝ} {G₀ g₀ : Params 2} {G g : Fin 3 → Params 2}
    (hd : RegularSimplex e) (hm : ∀ j, 0 < (vec (ofScale (a₀, b₀)) + Q (G₀ + η • e j)) 1)
    (hg₀ : HasGradientAt (fun p => spacingsAt rows (vec (toScale (pair (vec (ofScale (a₀, b₀)) + Q p))))) g₀ 0)
    (hg : ∀ j, HasGradientAt (fun p => spacingsAt rows (vec (toScale (pair (vec (ofScale (a₀, b₀)) + Q p))))) (g j) (G₀ + η • e j))
    (near₀ : ‖G₀ - g₀‖ ≤ ρ) (near : ∀ j, ‖G j - g j‖ ≤ ρ) (small : ρ < η / (2 * (2 : ℕ)))
    (check : ∀ j, ‖G j + η • e j‖ < η / (2 * (2 : ℕ))) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    logSpacings rows a b ≤ logSpacings rows a₀ b₀ + FirstPageCeiling.gap e η ρ G₀ G := by
  have hl := asUnits_legal (madeUp_legal h) (madeUp_noWindow hw)
  -- the function of the first page is the same but for a number
  have same : ∀ p : Params 2, pair (vec (ofScale (a₀, b₀)) + Q p) ∈ half → ∀ g, HasGradientAt (fun p => spacingsAt rows (vec (toScale (pair (vec (ofScale (a₀, b₀)) + Q p))))) g p →
      HasGradientAt (fun p => ell smallest (rowsOf .log (asUnits (madeUp rows))) (pair (vec (ofScale (a₀, b₀)) + Q p))) g p := by
    intro p hp g hg
    have hc : Continuous fun p : Params 2 => pair (vec (ofScale (a₀, b₀)) + Q p) := smooth_pair.continuous.comp (continuous_const.add Q.continuous)
    have ev : (fun p => ell smallest (rowsOf .log (asUnits (madeUp rows))) (pair (vec (ofScale (a₀, b₀)) + Q p))) =ᶠ[𝓝 p]
        fun p => spacingsAt rows (vec (toScale (pair (vec (ofScale (a₀, b₀)) + Q p)))) + ((asUnits (madeUp rows)).map (Units.extra .log)).sum := by
      filter_upwards [hc.continuousAt.preimage_mem_nhds (isOpen_half.mem_nhds hp)] with p hp
      have hs := member.maps' hp
      have e1 := family_lik_eq member hl hs
      rw [member.right _ hp, lik_same h hw hs] at e1
      show _ = logSpacings rows (toScale (pair (vec (ofScale (a₀, b₀)) + Q p))).1 (toScale (pair (vec (ofScale (a₀, b₀)) + Q p))).2 + _
      rw [e1]; ring
    exact hasGradientAt_iff_hasFDerivAt.mpr ((hg.hasFDerivAt.add_const _).congr_of_eventuallyEq ev)
  have h0 : ((a₀, b₀) : ℝ × ℝ) ∈ scales := ⟨ha₀, hb₀⟩
  have k := family_gap member hl h0 (Q := Q) hd hm
    (same 0 (by rw [map_zero, add_zero, pair_vec]; exact member.maps h0) g₀ hg₀) (fun j => same _ (hm j) _ (hg j)) near₀ near small check (θ := (a, b)) ⟨ha, hb⟩
  rwa [lik_same h hw h0, lik_same h hw (θ := (a, b)) ⟨ha, hb⟩] at k

end Surpyval.MeasureSpacings

#print axioms Surpyval.MeasureSpacings.spacings_only_peak
#print axioms Surpyval.MeasureSpacings.spacings_climb
#print axioms Surpyval.MeasureSpacings.spacings_climb_on_line
#print axioms Surpyval.MeasureSpacings.spacings_climb_one_failure
#print axioms Surpyval.MeasureSpacings.spacings_gap
