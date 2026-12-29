import SurpyvalProofs.DegradationBreaksBest

/-!
# Destructive degradation with a Weibull or a LogLogistic response: no best answer

Here `W = b log (y / α)` and the scale `α = β₀ + β₁ φ` itself follows the path, above 0 at every time in the data. Theorem 26
(a) and (b) of `degradation_joint.rst`, and Theorem 12 (a). The law of `W` is any `LogConcaveLaw`: the smallest extreme value for
a Weibull response, the Logistic for a LogLogistic one.
-/

open Set Filter Topology Real

namespace Surpyval.DegradationPositive

open Surpyval.GeneralBest Surpyval.GeneralLogConcave Surpyval.DegradationBreaks Surpyval.DegradationBreaksBest

variable {ι : Type*} [Fintype ι]

/-- The path `β₀ + β₁ φ` at the row `i`, for `θ = (β₀, β₁, b)`. -/
def pathAt (φ : ι → ℝ) (θ : ℝ × ℝ × ℝ) (i : ι) : ℝ := θ.1 + θ.2.1 * φ i

/-- The parameters: a *path*, above 0 at every time in the data, and a shape `b > 0`. -/
def Paths (φ : ι → ℝ) : Set (ℝ × ℝ × ℝ) := {θ | (∀ i, 0 < pathAt φ θ i) ∧ 0 < θ.2.2}

/-- What a row adds at the scale `α` and shape `b`: the log of the density of `y` for an exact reading, of a chance for
another. -/
noncomputable def rowLik (F g : ℝ → ℝ) (y α b : ℝ) : Reading → ℝ
  | .exact => log (g (b * log (y / α)) * (b / y))
  | .atLeast => log (1 - F (b * log (y / α)))
  | .atMost => log (F (b * log (y / α)))

/-- The log-likelihood. -/
noncomputable def posLik (F g : ℝ → ℝ) (φ y : ι → ℝ) (know : ι → Reading) (θ : ℝ × ℝ × ℝ) : ℝ :=
  ∑ i, rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i)

/-- A path, given by its values at the times, *explains* a row. -/
def Explains (y α : ℝ) : Reading → Prop
  | .exact => α = y
  | .atLeast => y ≤ α
  | .atMost => α ≤ y

/-- A *closed path* is above 0 at some time and nowhere below 0. -/
def ClosedPath (φ : ι → ℝ) (β₀ β₁ : ℝ) : Prop := (∀ i, 0 ≤ β₀ + β₁ * φ i) ∧ ∃ i, 0 < β₀ + β₁ * φ i

/-- A closed path explains every row. -/
def Explained (φ y : ι → ℝ) (know : ι → Reading) : Prop :=
  ∃ β₀ β₁, ClosedPath φ β₀ β₁ ∧ ∀ i, Explains (y i) (β₀ + β₁ * φ i) (know i)

/-- All exact readings are at one time `T`, those at every later time are known only to be at least a value and those at
every earlier time only to be at most one, or the other way round. -/
def Turns (φ : ι → ℝ) (know : ι → Reading) : Prop :=
  ∃ T, (∀ i, know i = .exact → φ i = T) ∧
    ((∀ i, (T < φ i → know i = .atLeast) ∧ (φ i < T → know i = .atMost)) ∨
      ∀ i, (T < φ i → know i = .atMost) ∧ (φ i < T → know i = .atLeast))

variable {F g ψ : ℝ → ℝ} {φ y : ι → ℝ} {know : ι → Reading}

lemma rowLik_eq (h : LogConcaveLaw F g ψ) {y α b : ℝ} (hy : 0 < y) (hb : 0 < b) (k : Reading) :
    rowLik F g y α b k = part F g k (b * log (y / α)) + if k = .exact then log b - log y else 0 := by
  cases k with
  | exact =>
    simp only [rowLik, part, ite_true]
    rw [log_mul (h.pos _).ne' (div_pos hb hy).ne', log_div hb.ne' hy.ne']
  | atLeast => simp [rowLik, part]
  | atMost => simp [rowLik, part]

/-! ## (a) -/

/-- **Theorem 26 (a)** of degradation_joint.rst, and more: if a closed path explains every row, one of them exact, the
likelihood has no upper limit. -/
theorem positive_no_limit_if_explained (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    (hp : Explained φ y know) (M : ℝ) : ∃ θ ∈ Paths φ, M < posLik F g φ y know θ := by
  obtain ⟨β₀, β₁, ⟨h0, -⟩, hex⟩ := hp
  obtain ⟨i₀, hi₀⟩ := he
  have : Nonempty ι := ⟨i₀⟩
  obtain ⟨c, hc, hcy⟩ : ∃ c > 0, ∀ i, c ≤ y i := by
    obtain ⟨j, hj⟩ := Finite.exists_min y; exact ⟨y j, hy j, hj⟩
  -- lift the path by `c / b`
  let at' : ℝ → ℝ × ℝ × ℝ := fun b => (β₀ + c / b, β₁, b)
  have hpath : ∀ b i, pathAt φ (at' b) i = β₀ + β₁ * φ i + c / b := fun b i => by simp only [pathAt, at']; ring
  have hmem : ∀ b, 0 < b → at' b ∈ Paths φ := fun b hb => ⟨fun i => by
    rw [hpath]; have := h0 i; positivity, hb⟩
  -- no row's part goes below a fixed number
  obtain ⟨m, hm⟩ : ∃ m, ∀ w ∈ Icc (-1 : ℝ) 0, m ≤ log (g w) := by
    have hcont : Continuous fun w => log (g w) := part_continuous h .exact
    obtain ⟨w, -, hw⟩ := (isCompact_Icc (a := (-1 : ℝ)) (b := 0)).exists_isMinOn ⟨0, by simp⟩ hcont.continuousOn
    exact ⟨_, fun v hv => hw hv⟩
  let L := min m (min (log (1 - F 0)) (log (F (-1))))
  have low : ∀ b, 0 < b → ∀ i, part F g (know i) (b * log (y i / pathAt φ (at' b) i)) ≥ L := by
    intro b hb i
    have hα := (hmem b hb).1 i
    rw [hpath] at hα ⊢
    have hcb : 0 < c / b := by positivity
    -- where the path is at most the reading `W` is at least -1
    have key : β₀ + β₁ * φ i ≤ y i → -1 ≤ b * log (y i / (β₀ + β₁ * φ i + c / b)) := by
      intro hle
      have h1 := log_le_sub_one_of_pos (div_pos hα (hy i))
      have h2 : log (y i / (β₀ + β₁ * φ i + c / b)) = -log ((β₀ + β₁ * φ i + c / b) / y i) := by
        rw [← log_inv, inv_div]
      have h3 : (β₀ + β₁ * φ i + c / b) / y i - 1 ≤ 1 / b := by
        rw [div_sub_one (hy i).ne', div_le_iff₀ (hy i)]
        have : c / b ≤ 1 / b * y i := by rw [div_mul_eq_mul_div, one_mul]; gcongr; exact hcy i
        linarith
      rw [h2]
      have h4 := mul_le_mul_of_nonneg_left (h1.trans h3) hb.le
      have h5 : b * (1 / b) = 1 := by field_simp
      linarith
    have hi := hex i
    cases hk : know i with
    | exact =>
      rw [hk] at hi
      have hi : β₀ + β₁ * φ i = y i := hi
      refine (min_le_left _ _).trans (hm _ ⟨key hi.le, ?_⟩)
      refine mul_nonpos_of_nonneg_of_nonpos hb.le (log_nonpos (div_pos (hy i) hα).le ((div_le_one hα).2 (by linarith)))
    | atLeast =>
      rw [hk] at hi
      have hi : y i ≤ β₀ + β₁ * φ i := hi
      refine ((min_le_right _ _).trans (min_le_left _ _)).trans ?_
      refine log_le_log (sub_pos.2 (h.F_lt_one 0)) (sub_le_sub_left (h.strictMono.monotone ?_) 1)
      exact mul_nonpos_of_nonneg_of_nonpos hb.le (log_nonpos (div_pos (hy i) hα).le ((div_le_one hα).2 (by linarith)))
    | atMost =>
      rw [hk] at hi
      refine ((min_le_right _ _).trans (min_le_right _ _)).trans ?_
      exact log_le_log (h.F_pos _) (h.strictMono.monotone (key hi))
  -- so the sum goes with `log b`
  let S := ∑ i, (L + if know i = .exact then -log (y i) else 0)
  obtain ⟨b, hb1, hbM⟩ := ((eventually_ge_atTop (1 : ℝ)).and
    (tendsto_log_atTop.eventually (eventually_gt_atTop (M - S)))).exists
  have hb : 0 < b := by linarith
  refine ⟨at' b, hmem b hb, ?_⟩
  have h1 : S + log b ≤ posLik F g φ y know (at' b) := by
    classical
    have h2 : ∀ i, (L + if know i = .exact then -log (y i) else 0) + (if i = i₀ then log b else 0)
        ≤ rowLik F g (y i) (pathAt φ (at' b) i) b (know i) := by
      intro i
      rw [rowLik_eq h (hy i) hb]
      have h3 := low b hb i
      have h4 : 0 ≤ log b := log_nonneg hb1
      by_cases hi : i = i₀
      · subst hi; simp only [hi₀, ite_true] at h3 ⊢; linarith
      · simp only [hi, ite_false, add_zero]
        split_ifs <;> linarith
    have h5 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h2 i
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ i₀] at h5
    simp only [Finset.mem_univ, ite_true] at h5
    exact h5
  linarith

/-- **Theorem 26 (a)** of degradation_joint.rst. If a closed path explains every row there is no best answer. -/
theorem positive_none_if_explained (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact)
    (hp : Explained φ y know) : ¬∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  rintro ⟨θ, _, hb⟩
  obtain ⟨θ', hθ', hlt⟩ := positive_no_limit_if_explained h hy he hp (posLik F g φ y know θ)
  exact absurd (hb θ' hθ') (not_le.2 hlt)

/-- **Theorem 12 (a)** of degradation_joint.rst. If a path above 0 at all times passes through every exact reading, of which
there is one, is at or above every reading known to be at least a value, and at or below those known to be at most one, there
is no best answer. -/
theorem positive_none_if_path (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (he : ∃ i, know i = .exact) {β₀ β₁ : ℝ}
    (h0 : ∀ i, 0 < β₀ + β₁ * φ i) (h1 : ∀ i, know i = .exact → β₀ + β₁ * φ i = y i)
    (h2 : ∀ i, know i = .atLeast → y i ≤ β₀ + β₁ * φ i) (h3 : ∀ i, know i = .atMost → β₀ + β₁ * φ i ≤ y i) :
    ¬∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  obtain ⟨i₀, hi₀⟩ := he
  refine positive_none_if_explained h hy ⟨i₀, hi₀⟩ ⟨β₀, β₁, ⟨fun i => (h0 i).le, i₀, h0 i₀⟩, fun i => ?_⟩
  cases hk : know i with
  | exact => exact h1 i hk
  | atLeast => exact h2 i hk
  | atMost => exact h3 i hk

/-- **Under Theorem 26 (no exact reading)** of degradation_joint.rst. If no reading is exact and a closed path is strictly on the right
side of every row, there is no best answer: every chance tends to 1, and none is 1. -/
theorem positive_none_if_all_censored [Nonempty ι] (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) {β₀ β₁ : ℝ}
    (h0 : ∀ i, 0 ≤ β₀ + β₁ * φ i) (hne : ∀ i, know i ≠ .exact) (h1 : ∀ i, know i = .atLeast → y i < β₀ + β₁ * φ i)
    (h2 : ∀ i, know i = .atMost → β₀ + β₁ * φ i < y i) : ¬∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  rintro ⟨θ, _, hb⟩
  -- a little higher the path is above 0 and still on the right side
  obtain ⟨ε, hε, hside⟩ : ∃ ε > 0, ∀ i, know i = .atMost → β₀ + ε + β₁ * φ i < y i := by
    have hev : ∀ᶠ ε : ℝ in 𝓝[>] 0, ∀ i, know i = .atMost → β₀ + ε + β₁ * φ i < y i := by
      refine eventually_all.2 fun i => ?_
      by_cases hi : know i = .atMost
      · have hc : Continuous fun ε : ℝ => β₀ + ε + β₁ * φ i := by fun_prop
        have h3 : (fun ε : ℝ => β₀ + ε + β₁ * φ i) 0 < y i := by simpa using h2 i hi
        exact ((hc.continuousAt.eventually (gt_mem_nhds h3)).filter_mono nhdsWithin_le_nhds).mono fun ε h _ => h
      · exact Eventually.of_forall fun ε h => absurd h hi
    obtain ⟨ε, h3, h4⟩ := (hev.and self_mem_nhdsWithin).exists
    exact ⟨ε, h4, h3⟩
  have hpath : ∀ b i, pathAt φ (β₀ + ε, β₁, b) i = β₀ + ε + β₁ * φ i := fun _ _ => rfl
  have hpos : ∀ i, 0 < β₀ + ε + β₁ * φ i := fun i => by have := h0 i; linarith
  have hlim : Tendsto (fun b : ℝ => posLik F g φ y know (β₀ + ε, β₁, b)) atTop (𝓝 (∑ _i : ι, 0)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    simp only [hpath]
    cases hi : know i with
    | exact => exact absurd hi (hne i)
    | atLeast =>
      have hl : log (y i / (β₀ + ε + β₁ * φ i)) < 0 :=
        log_neg (div_pos (hy i) (hpos i)) ((div_lt_one (hpos i)).2 (by have := h1 i hi; linarith))
      have h3 := h.low.comp (tendsto_id.atTop_mul_const_of_neg hl)
      have h4 := (continuousAt_log one_ne_zero).tendsto.comp (by simpa using h3.const_sub 1)
      rw [log_one] at h4
      exact h4
    | atMost =>
      have hl : 0 < log (y i / (β₀ + ε + β₁ * φ i)) := log_pos ((one_lt_div (hpos i)).2 (hside i hi))
      have h3 := h.high.comp (tendsto_id.atTop_mul_const hl)
      have h4 := (continuousAt_log one_ne_zero).tendsto.comp h3
      rw [log_one] at h4
      exact h4
  rw [Finset.sum_const_zero] at hlim
  -- no answer has a chance of 1
  have hneg : posLik F g φ y know θ < 0 := by
    refine Finset.sum_neg (fun i _ => ?_) Finset.univ_nonempty
    cases hi : know i with
    | exact => exact absurd hi (hne i)
    | atLeast => exact log_neg (sub_pos.2 (h.F_lt_one _)) (by linarith [h.F_pos (θ.2.2 * log (y i / pathAt φ θ i))])
    | atMost => exact log_neg (h.F_pos _) (h.F_lt_one _)
  obtain ⟨b, h3, h4⟩ := ((hlim.eventually (lt_mem_nhds hneg)).and (eventually_gt_atTop 0)).exists
  exact absurd (hb (β₀ + ε, β₁, b) ⟨fun i => by rw [hpath]; exact hpos i, h4⟩) (not_le.2 h3)

/-! ## (b) -/

/-- What a row that is not exact adds rises with the path, for a reading that is at least a value, -/
lemma atLeast_rises (h : LogConcaveLaw F g ψ) {y α α' b : ℝ} (hy : 0 < y) (hb : 0 < b) (hα : 0 < α) (hαα : α < α') :
    rowLik F g y α b .atLeast < rowLik F g y α' b .atLeast := by
  refine log_lt_log (sub_pos.2 (h.F_lt_one _)) (sub_lt_sub_left (h.strictMono ?_) 1)
  refine mul_lt_mul_of_pos_left (log_lt_log (div_pos hy (hα.trans hαα)) ?_) hb
  exact div_lt_div_of_pos_left hy hα hαα

/-- and falls with it for one that is at most a value. -/
lemma atMost_falls (h : LogConcaveLaw F g ψ) {y α α' b : ℝ} (hy : 0 < y) (hb : 0 < b) (hα : 0 < α) (hαα : α < α') :
    rowLik F g y α' b .atMost < rowLik F g y α b .atMost := by
  refine log_lt_log (h.F_pos _) (h.strictMono ?_)
  refine mul_lt_mul_of_pos_left (log_lt_log (div_pos hy (hα.trans hαα)) ?_) hb
  exact div_lt_div_of_pos_left hy hα hαα

/-- A small turn of a path about `T` is a path. -/
lemma small_turn {θ : ℝ × ℝ × ℝ} (hθ : θ ∈ Paths φ) (T s : ℝ) :
    ∃ δ > 0, (θ.1 - δ * s * T, θ.2.1 + δ * s, θ.2.2) ∈ Paths φ := by
  have h1 : ∀ᶠ δ : ℝ in 𝓝[>] 0, ∀ i, 0 < pathAt φ (θ.1 - δ * s * T, θ.2.1 + δ * s, θ.2.2) i := by
    refine eventually_all.2 fun i => ?_
    have hc : Continuous fun δ : ℝ => pathAt φ (θ.1 - δ * s * T, θ.2.1 + δ * s, θ.2.2) i := by
      unfold pathAt; fun_prop
    have h0 : (fun δ : ℝ => pathAt φ (θ.1 - δ * s * T, θ.2.1 + δ * s, θ.2.2) i) 0 = pathAt φ θ i := by simp [pathAt]
    exact (hc.continuousAt.eventually (lt_mem_nhds (by rw [h0]; exact hθ.1 i))).filter_mono nhdsWithin_le_nhds
  obtain ⟨δ, hδ, hδ0⟩ := (h1.and self_mem_nhdsWithin).exists
  exact ⟨δ, hδ0, hδ, hθ.2⟩

/-- **Theorem 26 (b)** of degradation_joint.rst. If all exact readings are at one time, and those at every later time are known
only to be at least a value and those at every earlier time only to be at most one, or the other way round, there is no best
answer. -/
theorem positive_none_if_turns (h : LogConcaveLaw F g ψ) (hy : ∀ i, 0 < y i) (ht : ∃ i j, φ i ≠ φ j)
    (hp : Turns φ know) : ¬∃ θ, Highest (posLik F g φ y know) (Paths φ) θ := by
  rintro ⟨θ, hθ, hb⟩
  obtain ⟨T, hex, hside⟩ := hp
  have hbpos := hθ.2
  -- the turn, up on the side of the readings that are at least a value
  have key : ∀ s : ℝ, s ≠ 0 → (∀ i, (0 < s * (φ i - T) → know i = .atLeast) ∧ (s * (φ i - T) < 0 → know i = .atMost)) → False := by
    intro s hs hk
    obtain ⟨δ, hδ, hmem⟩ := small_turn hθ T s
    set θ' : ℝ × ℝ × ℝ := (θ.1 - δ * s * T, θ.2.1 + δ * s, θ.2.2) with hθ'
    have move : ∀ i, pathAt φ θ' i = pathAt φ θ i + δ * (s * (φ i - T)) := fun i => by
      simp only [pathAt, hθ']; ring
    have each : ∀ i, φ i ≠ T → rowLik F g (y i) (pathAt φ θ i) θ.2.2 (know i) < rowLik F g (y i) (pathAt φ θ' i) θ.2.2 (know i) := by
      intro i hi
      have hne : s * (φ i - T) ≠ 0 := mul_ne_zero hs (sub_ne_zero.2 hi)
      rcases lt_or_gt_of_ne hne with hneg | hpos
      · rw [(hk i).2 hneg]
        exact atMost_falls h (hy i) hbpos (hmem.1 i) (by rw [move]; nlinarith)
      · rw [(hk i).1 hpos]
        exact atLeast_rises h (hy i) hbpos (hθ.1 i) (by rw [move]; nlinarith)
    have hlt : posLik F g φ y know θ < posLik F g φ y know θ' := by
      refine Finset.sum_lt_sum (fun i _ => ?_) ?_
      · by_cases hi : φ i = T
        · rw [move, hi, sub_self, mul_zero, mul_zero, add_zero]
        · exact (each i hi).le
      · obtain ⟨i, j, hij⟩ := ht
        by_cases hi : φ i = T
        · exact ⟨j, Finset.mem_univ j, each j fun hj => hij (hi.trans hj.symm)⟩
        · exact ⟨i, Finset.mem_univ i, each i hi⟩
    exact absurd (hb θ' hmem) (not_le.2 hlt)
  rcases hside with h1 | h1
  · refine key 1 one_ne_zero fun i => ⟨fun hi => (h1 i).1 (by linarith), fun hi => (h1 i).2 (by linarith)⟩
  · refine key (-1) (by norm_num) fun i => ⟨fun hi => (h1 i).2 (by linarith), fun hi => (h1 i).1 (by linarith)⟩

end Surpyval.DegradationPositive

#print axioms Surpyval.DegradationPositive.positive_none_if_explained
#print axioms Surpyval.DegradationPositive.positive_none_if_path
#print axioms Surpyval.DegradationPositive.positive_none_if_turns
#print axioms Surpyval.DegradationPositive.positive_none_if_all_censored
