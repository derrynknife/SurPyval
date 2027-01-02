import SurpyvalProofs.FirstPageClimb
import SurpyvalProofs.FirstPageCeiling
import SurpyvalProofs.LogisticSolved

/-!
# Every family of the page, in its own parameters

The page "Proofs That a Fit Has a Solution", Theorems 1 to 6, for a family with the distribution function `F θ` and the density
`f θ` of the ages, in the parameters `θ` that SurPyval gives it. `Family` says what it takes: `ab` turns the parameters into
`(a, b) = (μ / σ, 1 / σ)`, one-to-one and smooth both ways, and `F` and `f` are those of a law of the line at the time `y`, which
is the age (`Clock.age`) or its log (`Clock.log`). `FirstPageMembers.lean` shows it of each family of the page.
-/

open Real Set Filter Topology

namespace Surpyval.FirstPageFamilies

open FirstPageLaw FirstPageRows FirstPageExists FirstPageLooked FirstPageClimb FirstPageCeiling

/-! ## The data -/

/-- `n` units of which the same is known: `c = 0`, `1`, `-1` or `2` for the four kinds of `Seen`. No unit has a window. -/
structure Units where
  seen : Seen
  n : ℝ

/-- The time of the page is the age itself (Normal, Logistic, Gumbel, GumbelLEV) or its log (Weibull, LogNormal,
LogLogistic). -/
inductive Clock where
  | age
  | log
  deriving DecidableEq

/-- The rows that make sense: a weight above 0, the ends of a range in order; and for a law of the log no age below 0, and none
at 0 but the start of a range and the age of a unit still running. -/
def Units.Legal (k : Clock) (u : Units) : Prop :=
  0 < u.n ∧ match k, u.seen with
    | .age, .failedBetween x y => x < y
    | .age, _ => True
    | .log, .failedAt x => 0 < x
    | .log, .running x => 0 ≤ x
    | .log, .failedBy x => 0 < x
    | .log, .failedBetween x y => 0 ≤ x ∧ x < y

/-- The time `y` of an age, as an end of a range: the log of 0 is `-∞`. -/
noncomputable def Clock.time (k : Clock) (x : ℝ) : EReal :=
  match k with
  | .age => x
  | .log => if x = 0 then ⊥ else (Real.log x : ℝ)

/-- The same as a number, for an age that is not 0. -/
noncomputable def Clock.at (k : Clock) (x : ℝ) : ℝ :=
  match k with
  | .age => x
  | .log => Real.log x

/-- The ages that a law gives a chance to. -/
def Clock.Ok (k : Clock) (x : ℝ) : Prop :=
  match k with
  | .age => True
  | .log => 0 < x

/-- What is known, in the time of the page. -/
noncomputable def Units.row (k : Clock) (u : Units) : TimeRow :=
  ⟨match u.seen with
    | .failedAt x => .at (k.at x)
    | .running x => .within (k.time x) ⊤
    | .failedBy x => .within ⊥ (k.time x)
    | .failedBetween x y => .within (k.time x) (k.time y), u.n⟩

/-- A unit still running at age 0, for a law of the log: it says nothing, and the page leaves it out. -/
def Units.Empty (k : Clock) (u : Units) : Prop := k = .log ∧ u.seen = .running 0

open Classical in
/-- The rows of the page. -/
noncomputable def rowsOf (k : Clock) (units : List Units) : List TimeRow :=
  (units.filter fun u => ¬u.Empty k).map (Units.row k)

/-- One age `t` explains what is known: the unit can have failed at `t`. -/
def Units.ExplainedBy (t : ℝ) (u : Units) : Prop :=
  match u.seen with
  | .failedAt x => x = t
  | .running x => x ≤ t
  | .failedBy x => t ≤ x
  | .failedBetween x y => x ≤ t ∧ t ≤ y

/-- One age explains every row. (For a law of the log it is above 0.) -/
def OneAge (k : Clock) (units : List Units) : Prop := ∃ t, k.Ok t ∧ ∀ u ∈ units, u.ExplainedBy t

/-- A failure at a known age, or a range with two finite ends: for a law of the log it starts after age 0. -/
def Units.TwoEnds (k : Clock) (u : Units) : Prop :=
  match k, u.seen with
  | _, .failedAt _ => True
  | .age, .failedBetween _ _ => True
  | .log, .failedBetween x _ => 0 < x
  | _, _ => False

/-- A unit that was only looked at: still running, or found failed. For a law of the log a range that starts at age 0 says the
same as "found failed at its end". -/
def Units.OnlyLooked (k : Clock) (u : Units) : Prop :=
  match k, u.seen with
  | _, .running _ => True
  | _, .failedBy _ => True
  | .log, .failedBetween x _ => x = 0
  | _, _ => False

/-- The log-likelihood of a family with the distribution function `F` and the density `f`. -/
noncomputable def lik (F f : ℝ × ℝ → ℝ → ℝ) (units : List Units) (θ : ℝ × ℝ) : ℝ :=
  (units.map fun u => u.n * Real.log (LS.seenChance (F θ) (f θ) u.seen)).sum

/-! ## A family -/

/-- A family in its own parameters, which range over `S`. -/
structure Family (L : Law) (k : Clock) (S : Set (ℝ × ℝ)) (ab back : ℝ × ℝ → ℝ × ℝ) (F f : ℝ × ℝ → ℝ → ℝ) : Prop where
  /-- the log of the density has a continuous second slope -/
  second : ContDiff ℝ 2 L.h
  isOpen : IsOpen S
  smooth : ContDiffOn ℝ 2 ab S
  smooth' : ContDiffOn ℝ 2 back half
  maps : MapsTo ab S half
  maps' : MapsTo back half S
  left : ∀ θ ∈ S, back (ab θ) = θ
  right : ∀ p ∈ half, ab (back p) = p
  /-- the distribution function -/
  dist : ∀ θ ∈ S, ∀ x, k.Ok x → F θ x = L.F ((ab θ).2 * k.at x - (ab θ).1)
  dist_zero : k = .log → ∀ θ ∈ S, F θ 0 = 0
  /-- the density -/
  dens : ∀ θ ∈ S, ∀ x, k.Ok x → f θ x = (ab θ).2 * L.φ ((ab θ).2 * k.at x - (ab θ).1) * (if k = .log then 1 / x else 1)

/-- What the density of the age has besides that of the time, and does not hang on the parameters. -/
noncomputable def Units.extra (k : Clock) (u : Units) : ℝ :=
  match k, u.seen with
  | .log, .failedAt x => u.n * Real.log x
  | _, _ => 0

lemma row_legal {k : Clock} {u : Units} (h : u.Legal k) (he : ¬u.Empty k) : (u.row k).Legal := by
  obtain ⟨seen, n⟩ := u
  obtain ⟨hn, h⟩ := h
  refine ⟨hn, ?_⟩
  cases k <;> cases seen <;> simp only [Units.row, Clock.time]
  · exact ⟨EReal.coe_lt_top _, by simp⟩
  · exact ⟨EReal.bot_lt_coe _, by simp⟩
  · exact ⟨EReal.coe_lt_coe_iff.mpr h, by simp⟩
  · rename_i x
    have hx : x ≠ 0 := fun e => he ⟨rfl, by rw [e]⟩
    rw [ite_eq_right hx]
    exact ⟨EReal.coe_lt_top _, by simp⟩
  · rename_i x
    rw [ite_eq_right (ne_of_gt h)]
    exact ⟨EReal.bot_lt_coe _, by simp⟩
  · rename_i x y
    have hy : 0 < y := lt_of_le_of_lt h.1 h.2
    rw [ite_eq_right hy.ne']
    split_ifs with hx
    · exact ⟨EReal.bot_lt_coe _, by simp⟩
    · exact ⟨EReal.coe_lt_coe_iff.mpr (log_lt_log (lt_of_le_of_ne h.1 (Ne.symm hx)) h.2), by simp⟩

lemma mem_rowsOf {k : Clock} {units : List Units} {row : TimeRow} :
    row ∈ rowsOf k units ↔ ∃ u ∈ units, ¬u.Empty k ∧ u.row k = row := by
  simp [rowsOf, and_assoc]

section
variable {L : Law} {k : Clock} {S : Set (ℝ × ℝ)} {ab back : ℝ × ℝ → ℝ × ℝ} {F f : ℝ × ℝ → ℝ → ℝ} {units : List Units}

lemma rows_legal (h : ∀ u ∈ units, u.Legal k) : ∀ row ∈ rowsOf k units, row.Legal := fun row hr => by
  obtain ⟨u, hu, he, rfl⟩ := mem_rowsOf.mp hr
  exact row_legal (h u hu) he

/-- One row: the log-likelihood of the family is that of the page, less what does not hang on the parameters. -/
lemma unit_value (H : Family L k S ab back F f) {u : Units} (h : u.Legal k) {θ : ℝ × ℝ} (hθ : θ ∈ S) :
    u.n * Real.log (LS.seenChance (F θ) (f θ) u.seen) = (u.row k).value L (ab θ).1 (ab θ).2 - u.extra k ∧
    (u.Empty k → u.n * Real.log (LS.seenChance (F θ) (f θ) u.seen) = 0 ∧ u.extra k = 0) := by
  have hb : 0 < (ab θ).2 := H.maps hθ
  have hF := H.dist θ hθ
  have hf := H.dens θ hθ
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, h⟩ := h
  constructor
  · -- the distribution function at any legal end
    have ends : ∀ x, (k = .log → 0 ≤ x) → F θ x = L.Fe (place (ab θ).1 (ab θ).2 (k.time x)) := by
      intro x hx
      cases k with
      | age => rw [hF x trivial]; simp [Clock.time, Clock.at, place]; rfl
      | log =>
        rcases (hx rfl).eq_or_lt with rfl | hx
        · rw [H.dist_zero rfl θ hθ]; simp [Clock.time]
        · rw [hF x hx]; simp only [Clock.time, ite_eq_right hx.ne', place_coe, Law.Fe_coe, Clock.at]
    cases seen with
    | failedAt x =>
      have hφ := L.φ_pos ((ab θ).2 * k.at x - (ab θ).1)
      cases k with
      | age =>
        simp only [LS.seenChance, Units.row, TimeRow.value, Units.extra, sub_zero]
        rw [hf x trivial, ite_eq_right (by simp), mul_one, log_mul hb.ne' hφ.ne', Law.φ, log_exp]
      | log =>
        have hx : 0 < x := h
        simp only [LS.seenChance, Units.row, TimeRow.value, Units.extra]
        rw [hf x hx, ite_eq_left rfl, log_mul (mul_pos hb hφ).ne' (by positivity), log_mul hb.ne' hφ.ne', Law.φ, log_exp, one_div,
          log_inv]
        ring
    | running x =>
      have e := ends x (fun e => by subst e; exact h)
      have : Units.extra k ⟨.running x, n⟩ = 0 := by cases k <;> rfl
      rw [this, sub_zero]
      simp only [LS.seenChance, Units.row, TimeRow.value, e, Law.chance, place_top, Law.Fe_top]
    | failedBy x =>
      have e := ends x (fun e => by subst e; exact le_of_lt h)
      have : Units.extra k ⟨.failedBy x, n⟩ = 0 := by cases k <;> rfl
      rw [this, sub_zero]
      simp only [LS.seenChance, Units.row, TimeRow.value, e, Law.chance, place_bot, Law.Fe_bot, sub_zero]
    | failedBetween x y =>
      have e1 := ends x (fun e => by subst e; exact h.1)
      have e2 := ends y (fun e => by subst e; exact h.1.trans h.2.le)
      have : Units.extra k ⟨.failedBetween x y, n⟩ = 0 := by cases k <;> rfl
      rw [this, sub_zero]
      simp only [LS.seenChance, Units.row, TimeRow.value, e1, e2, Law.chance]
  · rintro ⟨rfl, hs⟩
    have hs : seen = .running 0 := hs
    subst hs
    simp [LS.seenChance, H.dist_zero rfl θ hθ, Units.extra]

/-- The log-likelihood of the family is that of the page at `(a, b)`, less a number that does not hang on the parameters. -/
theorem family_lik_eq (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) {θ : ℝ × ℝ} (hθ : θ ∈ S) :
    lik F f units θ = ell L (rowsOf k units) (ab θ) - (units.map (Units.extra k)).sum := by
  classical
  induction units with
  | nil => simp [lik, ell, rowsOf]
  | cons u units ih =>
    have ih := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
    obtain ⟨v1, v2⟩ := unit_value H (h u List.mem_cons_self) hθ
    simp only [lik, ell, rowsOf, List.map_cons, List.sum_cons] at ih ⊢
    by_cases he : u.Empty k
    · rw [List.filter_cons_of_neg (by simpa using he), ih, (v2 he).1, (v2 he).2]; ring
    · rw [List.filter_cons_of_pos (by simpa using he), List.map_cons, List.map_cons, List.sum_cons, ih, v1]; ring

/-! ### What the conditions are in the time of the page -/

lemma explained_iff (h : ∀ u ∈ units, u.Legal k) :
    OneAge k units ↔ ∃ t : ℝ, ∀ row ∈ rowsOf k units, row.Explained t := by
  -- one row at a time
  have one : ∀ t, k.Ok t → ∀ u : Units, u.Legal k → ((u.Empty k → u.ExplainedBy t) ∧ (¬u.Empty k →
      (u.ExplainedBy t ↔ (u.row k).Explained (k.at t)))) := by
    intro t ht u hu
    obtain ⟨seen, n⟩ := u
    obtain ⟨-, hu⟩ := hu
    constructor
    · rintro ⟨rfl, hs⟩
      have hs : seen = .running 0 := hs
      subst hs; exact le_of_lt ht
    · intro he
      cases k with
      | age => cases seen <;> simp [Units.ExplainedBy, TimeRow.Explained, Units.row, Clock.at, Clock.time]
      | log =>
        have ht : 0 < t := ht
        cases seen with
        | failedAt x => exact (log_injOn_pos.eq_iff (show 0 < x from hu) ht).symm
        | running x =>
          have hx : x ≠ 0 := fun e => he ⟨rfl, by rw [e]⟩
          have hx' : 0 < x := lt_of_le_of_ne hu (Ne.symm hx)
          simp only [Units.ExplainedBy, TimeRow.Explained, Units.row, Clock.at, Clock.time, ite_eq_right hx, le_top, and_true,
            EReal.coe_le_coe_iff]
          exact (log_le_log_iff hx' ht).symm
        | failedBy x =>
          have hx : 0 < x := hu
          simp only [Units.ExplainedBy, TimeRow.Explained, Units.row, Clock.at, Clock.time, ite_eq_right hx.ne', bot_le, true_and,
            EReal.coe_le_coe_iff]
          exact (log_le_log_iff ht hx).symm
        | failedBetween x y =>
          have hy : 0 < y := lt_of_le_of_lt hu.1 hu.2
          simp only [Units.ExplainedBy, TimeRow.Explained, Units.row, Clock.at, Clock.time, ite_eq_right hy.ne', EReal.coe_le_coe_iff,
            log_le_log_iff ht hy]
          refine and_congr_left fun _ => ?_
          rcases hu.1.eq_or_lt with rfl | hx
          · simp [ht.le]
          · rw [ite_eq_right hx.ne', EReal.coe_le_coe_iff, log_le_log_iff hx ht]
  constructor
  · rintro ⟨t, ht, hall⟩
    refine ⟨k.at t, fun row hr => ?_⟩
    obtain ⟨u, hu, he, rfl⟩ := mem_rowsOf.mp hr
    exact ((one t ht u (h u hu)).2 he).mp (hall u hu)
  · rintro ⟨s, hall⟩
    obtain ⟨t, ht, rfl⟩ : ∃ t, k.Ok t ∧ k.at t = s := by
      cases k with
      | age => exact ⟨s, trivial, rfl⟩
      | log => exact ⟨exp s, exp_pos s, log_exp s⟩
    refine ⟨t, ht, fun u hu => ?_⟩
    by_cases he : u.Empty k
    · exact (one t ht u (h u hu)).1 he
    · exact ((one t ht u (h u hu)).2 he).mpr (hall _ (mem_rowsOf.mpr ⟨u, hu, he, rfl⟩))

lemma bounded_of_twoEnds (h : ∀ u ∈ units, u.Legal k) (h2 : ∃ u ∈ units, u.TwoEnds k) :
    ∃ row ∈ rowsOf k units, row.Bounded := by
  obtain ⟨u, hu, ht⟩ := h2
  have hl := h u hu
  have he : ¬u.Empty k := by
    rintro ⟨rfl, hs⟩
    simp [Units.TwoEnds, hs] at ht
  refine ⟨_, mem_rowsOf.mpr ⟨u, hu, he, rfl⟩, ?_⟩
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, hl⟩ := hl
  cases k <;> cases seen <;> simp only [Units.TwoEnds] at ht <;> simp only [Units.row, TimeRow.Bounded, Clock.time]
  · exact ⟨EReal.coe_ne_bot _, EReal.coe_ne_top _⟩
  · rename_i x y
    have hy : 0 < y := ht.trans hl.2
    rw [ite_eq_right ht.ne', ite_eq_right hy.ne']
    exact ⟨EReal.coe_ne_bot _, EReal.coe_ne_top _⟩

lemma looked_of_onlyLooked (h2 : ∀ u ∈ units, u.OnlyLooked k) : ∀ row ∈ rowsOf k units, Looked row := fun row hr => by
  obtain ⟨u, hu, -, rfl⟩ := mem_rowsOf.mp hr
  have ht := h2 u hu
  obtain ⟨seen, n⟩ := u
  cases k <;> cases seen <;> simp only [Units.OnlyLooked] at ht <;> simp [Units.row, Looked, Clock.time, ht]

/-! ## The theorems of the page -/

/-- `θ` is the one best answer: every other law of the family is less likely. -/
def IsOnlyBest (S : Set (ℝ × ℝ)) (g : ℝ × ℝ → ℝ) (θ : ℝ × ℝ) : Prop := θ ∈ S ∧ ∀ θ' ∈ S, θ' ≠ θ → g θ' < g θ

/-- The best answers go over from `(a, b)`. -/
lemma family_best_unique (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) :
    (∃! θ, θ ∈ S ∧ ∀ θ' ∈ S, lik F f units θ' ≤ lik F f units θ) ↔
      ∃! p, p ∈ half ∧ ∀ q ∈ half, ell L (rowsOf k units) q ≤ ell L (rowsOf k units) p := by
  have e := fun θ (hθ : θ ∈ S) => family_lik_eq H h hθ
  constructor
  · rintro ⟨θ, ⟨hθ, ht⟩, hone⟩
    refine ⟨ab θ, ⟨H.maps hθ, fun q hq => ?_⟩, fun q ⟨hq, hq'⟩ => ?_⟩
    · have := ht _ (H.maps' hq)
      rw [e _ (H.maps' hq), e _ hθ, H.right q hq] at this; linarith
    · rw [← hone (back q) ⟨H.maps' hq, fun θ' hθ' => ?_⟩, H.right q hq]
      have := hq' _ (H.maps hθ')
      rw [e _ (H.maps' hq), e _ hθ', H.right q hq]; linarith
  · rintro ⟨p, ⟨hp, ht⟩, hone⟩
    refine ⟨back p, ⟨H.maps' hp, fun θ' hθ' => ?_⟩, fun θ ⟨hθ, hθ'⟩ => ?_⟩
    · have := ht _ (H.maps hθ')
      rw [e _ (H.maps' hp), e _ hθ', H.right p hp]; linarith
    · rw [← hone (ab θ) ⟨H.maps hθ, fun q hq => ?_⟩, H.left θ hθ]
      have := hθ' _ (H.maps' hq)
      rw [e _ (H.maps' hq), e _ hθ, H.right q hq] at this; linarith

/-- **Theorem 2** of "Proofs That a Fit Has a Solution", for every family of the page. Some row is a failure at a known age, or a
range with two finite ends. Then there is one best answer if no one age explains every row, and none if one does. -/
theorem family_best_iff (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (h2 : ∃ u ∈ units, u.TwoEnds k) :
    (∃! θ, θ ∈ S ∧ ∀ θ' ∈ S, lik F f units θ' ≤ lik F f units θ) ↔ ¬OneAge k units := by
  rw [family_best_unique H h, explained_iff h]
  exact first_one_best_iff (rows_legal h) (bounded_of_twoEnds h h2)

/-- The same without "one": there is no best answer at all if one age explains every row. -/
theorem family_best_exists_iff (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (h2 : ∃ u ∈ units, u.TwoEnds k) :
    (∃ θ ∈ S, ∀ θ' ∈ S, lik F f units θ' ≤ lik F f units θ) ↔ ¬OneAge k units := by
  constructor
  · rintro ⟨θ, hθ, ht⟩
    rw [explained_iff h, ← first_best_iff (L := L) (rows_legal h) (bounded_of_twoEnds h h2)]
    refine ⟨ab θ, H.maps hθ, fun q hq => ?_⟩
    have := ht _ (H.maps' hq)
    rw [family_lik_eq H h (H.maps' hq), family_lik_eq H h hθ, H.right q hq] at this; linarith
  · intro hn
    obtain ⟨θ, ⟨hθ, ht⟩, -⟩ := (family_best_iff H h h2).mpr hn
    exact ⟨θ, hθ, ht⟩

/-- **Theorem 3**, for every family of the page. Every row is a unit found failed or one still running. Then there is a single best
answer exactly if no one age explains every row and the units found failed have the later mean time: the mean age, or for a law
of the log the mean log age. -/
theorem family_looked_iff (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (h2 : ∀ u ∈ units, u.OnlyLooked k) :
    (∃! θ, θ ∈ S ∧ ∀ θ' ∈ S, lik F f units θ' ≤ lik F f units θ) ↔
      ¬OneAge k units ∧ meanRunning (rowsOf k units) < meanFound (rowsOf k units) := by
  rw [family_best_unique H h, explained_iff h]
  exact looked_best_iff L (rows_legal h) (looked_of_onlyLooked h2)

/-- **Theorem 1**, for every family of the page. Some row is a failure at a known age, or the finite ends of the ranges are not all
the same time. Then parameters at which the log-likelihood is as high as at all near them, or at which its slope is zero, are the
one best answer. So there is one at most, and no other peak. -/
theorem family_only_peak (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (hr : Spread (rowsOf k units))
    {θ : ℝ × ℝ} (hθ : θ ∈ S)
    (hd : IsLocalMax (lik F f units) θ ∨ HasFDerivAt (lik F f units) (0 : ℝ × ℝ →L[ℝ] ℝ) θ) :
    IsOnlyBest S (lik F f units) θ := by
  refine ⟨hθ, ?_⟩
  have hp := H.maps hθ
  have hb : back (ab θ) = θ := H.left θ hθ
  -- near `ab θ` the two likelihoods go together
  have near : (fun p => ell L (rowsOf k units) p) =ᶠ[𝓝 (ab θ)]
      fun p => lik F f units (back p) + (units.map (Units.extra k)).sum := by
    filter_upwards [isOpen_half.mem_nhds hp] with p hp
    rw [family_lik_eq H h (H.maps' hp), H.right p hp]; ring
  have cont : ContinuousAt back (ab θ) := H.smooth'.continuousOn.continuousAt (isOpen_half.mem_nhds hp)
  have key := first_only_peak L (rows_legal h) hr hp (by
    rcases hd with hd | hd
    · left
      have t : Tendsto back (𝓝 (ab θ)) (𝓝 θ) := by have := cont.tendsto; rwa [hb] at this
      filter_upwards [t.eventually hd, near] with p h1 h2
      have h3 := near.self_of_nhds
      simp only [hb] at h2 h3
      rw [h2, h3]; linarith
    · right
      have d : DifferentiableAt ℝ back (ab θ) :=
        (H.smooth'.differentiableOn (by norm_num)).differentiableAt (isOpen_half.mem_nhds hp)
      rw [← hb] at hd
      have c := (hd.comp (ab θ) d.hasFDerivAt).add_const (units.map (Units.extra k)).sum
      rw [ContinuousLinearMap.zero_comp] at c
      exact c.congr_of_eventuallyEq near)
  intro θ' hθ' hne
  have := key (ab θ') (H.maps hθ') fun e => hne (by rw [← H.left θ' hθ', e, hb])
  rw [family_lik_eq H h hθ', family_lik_eq H h hθ]; linarith

/-! ### The climb, and the fit in hand -/

/-- Two numbers as a vector. -/
def pair (x : Params 2) : ℝ × ℝ := (x 0, x 1)

/-- ... and back. -/
noncomputable def vec (p : ℝ × ℝ) : Params 2 := !₂[p.1, p.2]

@[simp] lemma pair_vec (p : ℝ × ℝ) : pair (vec p) = p := rfl
@[simp] lemma vec_pair (x : Params 2) : vec (pair x) = x := by ext i; fin_cases i <;> rfl

lemma smooth_pair : ContDiff ℝ 2 pair := by unfold pair; fun_prop

lemma smooth_vec : ContDiff ℝ 2 vec := by
  rw [contDiff_euclidean]
  intro i; fin_cases i
  · exact contDiff_fst
  · exact contDiff_snd

/-- A climb from `θ₀` whose level set is closed and bounded. -/
private lemma climb_of_level (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (hr : Spread (rowsOf k units))
    {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → Params 2 →ₗ[ℝ] Params 2} {x : ℕ → Params 2}
    (hx : IsClimb {x | pair x ∈ S} (fun x => lik F f units (pair x)) lo hi P x) (h0 : pair (x 0) ∈ S)
    (hK : IsCompact {p ∈ half | ell L (rowsOf k units) (ab (pair (x 0))) ≤ ell L (rowsOf k units) p}) :
    ∃ θ, IsOnlyBest S (lik F f units) θ ∧ Tendsto (fun j => pair (x j)) atTop (𝓝 θ) := by
  have e := fun θ (hθ : θ ∈ S) => family_lik_eq H h hθ
  obtain ⟨p, ⟨hp, hpc⟩, hmax⟩ := hK.exists_isMaxOn ⟨_, H.maps h0, le_rfl⟩
    ((continuousOn_ell L (rows_legal h)).mono fun p hp => hp.1)
  have top : ∀ q ∈ half, ell L (rowsOf k units) q ≤ ell L (rowsOf k units) p := fun q hq => by
    rcases le_total (ell L (rowsOf k units) (ab (pair (x 0)))) (ell L (rowsOf k units) q) with hq' | hq'
    · exact hmax ⟨hq, hq'⟩
    · exact hq'.trans hpc
  have hθ := H.maps' hp
  have best : IsOnlyBest S (lik F f units) (back p) := by
    refine family_only_peak H h hr hθ (Or.inl ?_)
    filter_upwards [H.isOpen.mem_nhds hθ] with θ' hθ'
    have := top _ (H.maps hθ')
    rw [e _ hθ', e _ hθ, H.right p hp]; linarith
  refine ⟨back p, best, ?_⟩
  have hU : IsOpen {x : Params 2 | pair x ∈ S} := H.isOpen.preimage smooth_pair.continuous
  have sm : ContDiffOn ℝ 2 (fun x : Params 2 => lik F f units (pair x)) {x | pair x ∈ S} := by
    have s1 : ContDiffOn ℝ 2 (fun θ => ell L (rowsOf k units) (ab θ) - (units.map (Units.extra k)).sum) S :=
      ((smooth_ell H.second (rows_legal h)).comp H.smooth H.maps).sub contDiffOn_const
    exact (s1.congr fun θ hθ => e θ hθ).comp smooth_pair.contDiffOn fun x hx => hx
  have conv := climb_converges hU sm hlo hx h0 (x' := vec (back p)) ?_ ?_
  · have := (smooth_pair.continuous.tendsto _).comp conv
    rwa [pair_vec] at this
  · have : {y : Params 2 | y ∈ {x | pair x ∈ S} ∧ lik F f units (pair (x 0)) ≤ lik F f units (pair y)}
        = (fun p => vec (back p)) '' {p ∈ half | ell L (rowsOf k units) (ab (pair (x 0))) ≤ ell L (rowsOf k units) p} := by
      ext y
      constructor
      · rintro ⟨h1, h2⟩
        refine ⟨ab (pair y), ⟨H.maps h1, ?_⟩, by simp only [H.left _ h1, vec_pair]⟩
        rw [e _ h1, e _ h0] at h2; linarith
      · rintro ⟨q, ⟨h1, h2⟩, rfl⟩
        refine ⟨H.maps' h1, ?_⟩
        rw [pair_vec, e _ (H.maps' h1), e _ h0, H.right q h1]; linarith
    exact this ▸ hK.image_of_continuousOn (smooth_vec.continuous.comp_continuousOn (H.smooth'.continuousOn.mono fun p hp => hp.1))
  · intro y hy hz
    have d1 : DifferentiableAt ℝ (fun x : Params 2 => lik F f units (pair x)) y :=
      (sm.differentiableOn (by norm_num)).differentiableAt (hU.mem_nhds hy)
    have d2 : HasFDerivAt (lik F f units) (0 : ℝ × ℝ →L[ℝ] ℝ) (pair y) := by
      have f1 := d1.hasFDerivAt
      rw [hz, ← vec_pair y] at f1
      have c := f1.comp (pair y) ((smooth_vec.differentiable (by norm_num)) (pair y)).hasFDerivAt
      rw [ContinuousLinearMap.zero_comp] at c
      exact c
    have b2 := family_only_peak H h hr hy (Or.inr d2)
    by_contra hne
    have hne' : pair y ≠ back p := fun h => hne (by rw [← h, vec_pair])
    exact absurd (best.2 _ hy hne') (not_lt.mpr (b2.2 _ hθ hne'.symm).le)

/-- **Theorem 4**, for every family of the page and in its own parameters. Where Theorem 2 gives a best answer, a climb converges to
it from any start. -/
theorem family_climb (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (h2 : ∃ u ∈ units, u.TwoEnds k)
    (hn : ¬OneAge k units) {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → Params 2 →ₗ[ℝ] Params 2} {x : ℕ → Params 2}
    (hx : IsClimb {x | pair x ∈ S} (fun x => lik F f units (pair x)) lo hi P x) (h0 : pair (x 0) ∈ S) :
    ∃ θ, IsOnlyBest S (lik F f units) θ ∧ Tendsto (fun j => pair (x j)) atTop (𝓝 θ) :=
  climb_of_level H h (spread_of_bounded (rows_legal h) (bounded_of_twoEnds h h2)) hlo hx h0
    (first_level_compact (rows_legal h) (bounded_of_twoEnds h h2) (by rwa [← explained_iff h]) _)

/-- **Theorem 4** where Theorem 3 gives a best answer: a climb converges to it from any start that is better than every flat law. A
flat law `(a, 0)` has the same chance of failure at every age. -/
theorem family_climb_looked (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) (h2 : ∀ u ∈ units, u.OnlyLooked k)
    (hn : ¬OneAge k units) {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → Params 2 →ₗ[ℝ] Params 2} {x : ℕ → Params 2}
    (hx : IsClimb {x | pair x ∈ S} (fun x => lik F f units (pair x)) lo hi P x) (h0 : pair (x 0) ∈ S)
    (hflat : ∀ a, ell L (rowsOf k units) (a, 0) < ell L (rowsOf k units) (ab (pair (x 0)))) :
    ∃ θ, IsOnlyBest S (lik F f units) θ ∧ Tendsto (fun j => pair (x j)) atTop (𝓝 θ) := by
  have hn' : ¬∃ t : ℝ, ∀ row ∈ rowsOf k units, row.Explained t := by rwa [← explained_iff h]
  exact climb_of_level H h (spread_of_looked (rows_legal h) (looked_of_onlyLooked h2) hn') hlo hx h0
    (looked_level_compact L (rows_legal h) (looked_of_onlyLooked h2) hn' hflat)

/-- **Theorem 6**, for every family of the page: with the slopes in `(a, b)`, in the units `p` of `(a, b) = ab θ₀ + S p`, no law of the
family is more likely than the fit `θ₀` by more than the number `gap`. -/
theorem family_gap (H : Family L k S ab back F f) (h : ∀ u ∈ units, u.Legal k) {θ₀ : ℝ × ℝ} (hθ₀ : θ₀ ∈ S)
    {Q : Params 2 ≃L[ℝ] Params 2} {e : Fin 3 → Params 2} {η ρ : ℝ} {G₀ g₀ : Params 2} {G g : Fin 3 → Params 2}
    (hd : RegularSimplex e) (hm : ∀ j, pair (vec (ab θ₀) + Q (G₀ + η • e j)) ∈ half)
    (hg₀ : HasGradientAt (fun p => ell L (rowsOf k units) (pair (vec (ab θ₀) + Q p))) g₀ 0)
    (hg : ∀ j, HasGradientAt (fun p => ell L (rowsOf k units) (pair (vec (ab θ₀) + Q p))) (g j) (G₀ + η • e j))
    (near₀ : ‖G₀ - g₀‖ ≤ ρ) (near : ∀ j, ‖G j - g j‖ ≤ ρ) (small : ρ < η / (2 * (2 : ℕ)))
    (check : ∀ j, ‖G j + η • e j‖ < η / (2 * (2 : ℕ))) {θ : ℝ × ℝ} (hθ : θ ∈ S) :
    lik F f units θ ≤ lik F f units θ₀ + FirstPageCeiling.gap e η ρ G₀ G := by
  have conc : ConcaveOn ℝ {x : Params 2 | pair x ∈ half} fun x => ell L (rowsOf k units) (pair x) := by
    have := first_concave L (rows_legal h)
    exact ⟨fun x hx y hy s t hs ht hst => this.1 hx hy hs ht hst, fun x hx y hy s t hs ht hst => this.2 hx hy hs ht hst⟩
  have hand : InHand {p | vec (ab θ₀) + Q p ∈ {x : Params 2 | pair x ∈ half}}
      (fun p => ell L (rowsOf k units) (pair (vec (ab θ₀) + Q p))) e η ρ G₀ g₀ G g :=
    { d_pos := by norm_num
      concave := (slopes_in_units conc (vec (ab θ₀)) Q).1
      simplex := hd
      fit_mem := by
        show pair (vec (ab θ₀) + Q 0) ∈ half
        rw [map_zero, add_zero, pair_vec]; exact H.maps hθ₀
      mem := hm
      slope₀ := hg₀
      slope := hg
      near₀ := near₀
      near := near
      small := small
      check := check }
  have := fit_gap_units (ℓ := fun x => ell L (rowsOf k units) (pair x)) hand (θ := vec (ab θ)) (H.maps hθ)
  simp only [pair_vec] at this
  rw [family_lik_eq H h hθ, family_lik_eq H h hθ₀]; linarith

end

end Surpyval.FirstPageFamilies

#print axioms Surpyval.FirstPageFamilies.family_lik_eq
#print axioms Surpyval.FirstPageFamilies.family_only_peak
#print axioms Surpyval.FirstPageFamilies.family_best_iff
#print axioms Surpyval.FirstPageFamilies.family_best_exists_iff
#print axioms Surpyval.FirstPageFamilies.family_looked_iff
#print axioms Surpyval.FirstPageFamilies.family_climb
#print axioms Surpyval.FirstPageFamilies.family_climb_looked
#print axioms Surpyval.FirstPageFamilies.family_gap
