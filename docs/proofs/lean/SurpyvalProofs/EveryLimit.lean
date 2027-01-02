import SurpyvalProofs.LimitRows

/-!
# Every limit of the likelihood of a Weibull regression

`WeibullPH` with rows of any kind, in any windows, with any number of covariates of full rank. If a rule explains every row, no row is a failure at a
known age (with one there is no best answer: `none_if_rule_windows`).

The likelihood can run off in three ways only, each to the log-likelihood of a smaller problem (`WayLimit`):

* a *rare* way: at a shape above 0 the failures of some units become rare without limit (`IsRareWay`, `rareLimit`);
* a *flat* way: the shape falls to 0 (`IsFlatWay`, `flatLimit`);
* a *steep* way: the shape grows without limit, and the units gather at the ages of a rule that explains every row (`IsSteepWay`, `steepLimit`).

`way_is_limit`: each is a limit of the log-likelihood of regressions. `runs_off_to_a_way`: if regressions leave every closed and bounded set, then on a part
of them the log-likelihood falls to minus infinity or tends to one of these. `ph_best_iff_reaches_every_limit`: **there is a best answer exactly if some regression is at
least as high as all of them.** `finitely_many_ways`: a way matters only by the signs of finitely many numbers, so there are finitely many smaller problems.

This is Theorem 18 of `docs/proofs/truncated_regressions.rst`, for the Weibull. The hazard in `y`, the log of the age, is `exp (atRow r k + b * y)` for a unit of the row
`r`: `b` is the shape, `k` the constant and the coefficients, and `log alpha = (log b - k.1) / b`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## The three ways -/

/-- A constant and a mix of the covariates of the row: `x' k` of the page. -/
def atRow (r : PHRow p) (k : ℝ × (Fin p → ℝ)) : ℝ := k.1 + k.2 ⬝ᵥ r.z

/-- A *rare way*: at most 0 for each unit that was alive at some age, at least 0 for each that failed and whose window has no upper end, and not 0 for every row. -/
def IsRareWay (rows : List (PHRow p)) (kappa : ℝ × (Fin p → ℝ)) : Prop :=
  (∀ r ∈ rows, r.row.StartsInside → atRow r kappa ≤ 0) ∧ (∀ r ∈ rows, r.row.EndsOpen → 0 ≤ atRow r kappa) ∧ ∃ r ∈ rows, atRow r kappa ≠ 0

/-- Its limit at `k` and the shape `b`: the usual terms of the rows with 0, and of those below 0 the share of the window alone. -/
noncomputable def rareLimit (rows : List (PHRow p)) (kappa k : ℝ × (Fin p → ℝ)) (b : ℝ) : ℝ :=
  (rows.map fun r => if atRow r kappa = 0 then r.row.adds b (exp (atRow r k)) else if atRow r kappa < 0 then r.row.rare b else 0).sum

/-- A *flat way*. A unit that was watched from the start and was alive at some age has at least 1 (and its window has no upper end); one that came late and was alive
at some age at least 0; one that was watched from the start and only found failed at most 1, and any other that failed at most 0, if their windows have no upper
end. -/
def IsFlatWay (rows : List (PHRow p)) (theta : ℝ × (Fin p → ℝ)) : Prop :=
  ∀ r ∈ rows, (r.row.StartsInside → r.row.l = 0 → r.row.r = ⊤ ∧ 1 ≤ atRow r theta) ∧ (r.row.StartsInside → 0 < r.row.l → 0 ≤ atRow r theta) ∧
    (r.row.EndsOpen → r.row.l = 0 → ¬r.row.StartsInside → atRow r theta ≤ 1) ∧
    (r.row.EndsOpen → (0 < r.row.l ∨ r.row.StartsInside) → atRow r theta ≤ 0)

/-- What a unit that was watched from the start adds in the limit: minus its hazard if it is still running, the log of the chance to fail if it was found failed, in a window
without an upper end. -/
noncomputable def Row.atStart (row : Row) (H : ℝ) : ℝ := by
  classical exact if row.StartsInside then -(row.n * H) else if row.EndsOpen then row.n * log (1 - exp (-H)) else 0

/-- The limit of a flat way at `k`: of the units watched from the start those with 1 count, of those that came late those with 0, with a hazard that is constant in the log of
the age, and those above 0, with the share of the window alone. -/
noncomputable def flatLimit (rows : List (PHRow p)) (theta k : ℝ × (Fin p → ℝ)) : ℝ :=
  (rows.map fun r => if r.row.l = 0 then (if atRow r theta = 1 then r.row.atStart (exp (atRow r k)) else 0) else
    if atRow r theta = 0 then r.row.adds 0 (exp (atRow r k)) else if 0 < atRow r theta then r.row.rare 0 else 0).sum

/-- A *steep way*: a rule that explains every row, as the log of an age for each unit. -/
def IsSteepWay (rows : List (PHRow p)) (gamma : ℝ × (Fin p → ℝ)) : Prop := ∀ r ∈ rows, r.row.ExplainedBy (exp (atRow r gamma))

/-- Its limit at `k`: only the rows count that start or end at just the age that the rule gives them. -/
noncomputable def steepLimit (rows : List (PHRow p)) (gamma k : ℝ × (Fin p → ℝ)) : ℝ := by
  classical exact (rows.map fun r => (if r.row.StartsInside ∧ log r.row.aliveAt = atRow r gamma then -(r.row.n * exp (atRow r k)) else 0) +
    if r.row.EndsInside ∧ log r.row.endAge = atRow r gamma then r.row.n * log (1 - exp (-exp (atRow r k))) else 0).sum

/-- `v` is a limit of one of the three ways. -/
def WayLimit (rows : List (PHRow p)) (v : ℝ) : Prop :=
  (∃ kappa k b, 0 < b ∧ IsRareWay rows kappa ∧ v = rareLimit rows kappa k b) ∨ (∃ theta k, IsFlatWay rows theta ∧ v = flatLimit rows theta k) ∨
    ∃ gamma k, IsSteepWay rows gamma ∧ v = steepLimit rows gamma k

/-! ## The way behind a sequence -/

section Algebra

variable {J V X : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V] {a : J → V →ₗ[ℝ] ℝ} {U : Filter X} [U.NeBot]
  {w : X → V} {L : J → EReal}

/-- **Lemma 20.** Finitely many linear numbers of a moving point tend each to a number or to one of the infinities. Then some point has 0 for the first, and the sign of the
infinity for the others; and some point has the limits of the first. -/
lemma way_behind [Finite J] (h : ∀ j, Tendsto (fun x => (a j (w x) : EReal)) U (𝓝 (L j))) :
    (∃ v, ∀ j, (L j = ⊤ → 0 < a j v) ∧ (L j = ⊥ → a j v < 0) ∧ (L j ≠ ⊥ → L j ≠ ⊤ → a j v = 0)) ∧
      ∃ v, ∀ j, L j ≠ ⊥ → L j ≠ ⊤ → a j v = (L j).toReal := by
  classical
  have := Fintype.ofFinite J
  set F := {j : J // L j ≠ ⊥ ∧ L j ≠ ⊤}
  set A : V →ₗ[ℝ] (F → ℝ) := LinearMap.pi fun j => a j.1 with hA
  obtain ⟨g, hg⟩ := LinearMap.exists_rightInverse_of_surjective A.rangeRestrict (LinearMap.range_rangeRestrict A)
  have hlim : Tendsto (fun x => A (w x)) U (𝓝 fun j : F => (L j.1).toReal) :=
    tendsto_pi_nhds.mpr fun j => (tendsto_real_of (h j.1)).2.2 j.2.1 j.2.2
  have hcl : IsClosed (A.range : Set (F → ℝ)) := Submodule.isClosed_of_finiteDimensional _
  have hmem : (fun j : F => (L j.1).toReal) ∈ A.range := hcl.mem_of_tendsto hlim (Eventually.of_forall fun x => LinearMap.mem_range_self A (w x))
  have hlim' : Tendsto (fun x => A.rangeRestrict (w x)) U (𝓝 ⟨_, hmem⟩) := tendsto_subtype_rng.mpr hlim
  have hgl : Tendsto (fun x => g (A.rangeRestrict (w x))) U (𝓝 (g ⟨_, hmem⟩)) := (g.continuous_of_finiteDimensional.tendsto _).comp hlim'
  have hgA : ∀ y, A (g y) = y := fun y => congrArg Subtype.val (LinearMap.congr_fun hg y)
  have hfin : ∀ j (h1 : L j ≠ ⊥) (h2 : L j ≠ ⊤) (y), a j (g y) = y.1 ⟨j, h1, h2⟩ := fun j h1 h2 y => congrFun (hgA y) ⟨j, h1, h2⟩
  refine ⟨?_, g ⟨_, hmem⟩, fun j h1 h2 => hfin j h1 h2 _⟩
  have signs : ∀ᶠ x in U, ∀ j, (L j = ⊤ → 0 < a j (w x - g (A.rangeRestrict (w x)))) ∧ (L j = ⊥ → a j (w x - g (A.rangeRestrict (w x))) < 0) := by
    refine eventually_all.mpr fun j => ?_
    have hj : Tendsto (fun x => a j (g (A.rangeRestrict (w x)))) U (𝓝 (a j (g ⟨_, hmem⟩))) :=
      ((a j).continuous_of_finiteDimensional.tendsto _).comp hgl
    obtain ⟨h1, h2, -⟩ := tendsto_real_of (h j)
    simp only [map_sub]
    by_cases hb : L j = ⊥
    · filter_upwards [((h1 hb).atBot_add hj.neg).eventually_lt_atBot 0] with x hx
      exact ⟨fun h => absurd (hb ▸ h) (by simp), fun _ => by linarith⟩
    · by_cases ht : L j = ⊤
      · filter_upwards [((h2 ht).atTop_add hj.neg).eventually_gt_atTop 0] with x hx
        exact ⟨fun _ => by linarith, fun h => absurd h hb⟩
      · exact Eventually.of_forall fun x => ⟨fun h => absurd h ht, fun h => absurd h hb⟩
  obtain ⟨x, hx⟩ := signs.exists
  refine ⟨_, fun j => ⟨(hx j).1, (hx j).2, fun h1 h2 => ?_⟩⟩
  rw [map_sub, hfin j h1 h2]
  exact sub_self _

omit [FiniteDimensional ℝ V] [U.NeBot] in
/-- If all have a limit and only 0 has 0 for each, the point has one. -/
lemma point_tendsto [Finite J] (hL : ∀ j, ∃ y : ℝ, Tendsto (fun x => a j (w x)) U (𝓝 y)) (ha : ∀ v, (∀ j, a j v = 0) → v = 0) :
    ∃ v, Tendsto w U (𝓝 v) := by
  have := Fintype.ofFinite J
  choose y hy using hL
  set A : V →ₗ[ℝ] (J → ℝ) := LinearMap.pi fun j => a j
  obtain ⟨g, hg⟩ := LinearMap.exists_leftInverse_of_injective A (LinearMap.ker_eq_bot'.mpr fun v hv => ha v fun j => congrFun hv j)
  refine ⟨g y, ((g.continuous_of_finiteDimensional.tendsto _).comp (tendsto_pi_nhds.mpr hy : Tendsto (fun x => A (w x)) U (𝓝 y))).congr fun x => ?_⟩
  exact LinearMap.congr_fun hg (w x)

end Algebra

lemma limit_exists {X : Type*} (U : Ultrafilter X) (f : X → ℝ) : ∃ L : EReal, Tendsto (fun x => (f x : EReal)) U (𝓝 L) :=
  ⟨_, (U.map fun x => (f x : EReal)).le_nhds_lim⟩

/-- If each number of a list has a limit or falls to minus infinity, so does the sum. -/
lemma sum_cases {α X : Type*} {U : Filter X} {l : List α} {F : α → X → ℝ} {G : α → ℝ} {good : α → Prop}
    (h : ∀ a ∈ l, good a ∧ Tendsto (F a) U (𝓝 (G a)) ∨ Tendsto (F a) U atBot) :
    Tendsto (fun x => (l.map fun a => F a x).sum) U atBot ∨
      (∀ a ∈ l, good a) ∧ Tendsto (fun x => (l.map fun a => F a x).sum) U (𝓝 (l.map G).sum) := by
  induction l with
  | nil => exact Or.inr ⟨fun a ha => absurd ha List.not_mem_nil, by simp [tendsto_const_nhds]⟩
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases h a List.mem_cons_self with ⟨g1, h1⟩ | h1 <;> rcases ih fun b hb => h b (List.mem_cons_of_mem _ hb) with h2 | ⟨g2, h2⟩
    · exact Or.inl (h1.add_atBot h2)
    · refine Or.inr ⟨fun b hb => ?_, h1.add h2⟩
      rcases List.mem_cons.mp hb with rfl | hb
      exacts [g1, g2 b hb]
    · exact Or.inl (h1.atBot_add_atBot h2)
    · exact Or.inl (h1.atBot_add h2)

/-! ## The log-likelihood -/

/-- the log-likelihood at the shape `e.1` and `k = e.2` -/
noncomputable def allAdds (rows : List (PHRow p)) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ := (rows.map fun r => r.row.adds e.1 (exp (atRow r e.2))).sum

lemma phLogLik_eq_adds {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1) :
    phLogLik rows (scaleOf (e.1, e.2.1)) e.1 e.2.2 = allAdds rows e := by
  unfold phLogLik allAdds
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  rw [phScale_followed he, Row.adds_eq (h r hr) he]
  rfl

lemma phLogLik_eq_adds' {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {a b : ℝ} (g : Fin p → ℝ) (ha : 0 < a) (hb : 0 < b) :
    phLogLik rows a b g = allAdds rows (b, log (b * a ^ (-b)), g) := by
  rw [← phLogLik_eq_adds h (e := (b, log (b * a ^ (-b)), g)) hb]
  simp only
  rw [scaleOf_chart a b ha hb]

/-- `atRow` as a linear map -/
noncomputable def atRowL (r : PHRow p) : (ℝ × (Fin p → ℝ)) →ₗ[ℝ] ℝ where
  toFun := atRow r
  map_add' x y := by simp only [atRow, Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
  map_smul' c x := by simp only [atRow, Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, RingHom.id_apply]; ring

lemma atRow_add (r : PHRow p) (x y : ℝ × (Fin p → ℝ)) : atRow r (x + y) = atRow r x + atRow r y := (atRowL r).map_add x y
lemma atRow_smul (r : PHRow p) (c : ℝ) (x : ℝ × (Fin p → ℝ)) : atRow r (c • x) = c * atRow r x := (atRowL r).map_smul c x
lemma atRow_shift (r : PHRow p) (c : ℝ) (x : ℝ × (Fin p → ℝ)) : atRow r (x.1 - c, x.2) = atRow r x - c := by simp only [atRow]; ring

lemma atRow_continuous (r : PHRow p) : Continuous (atRow r) := (atRowL r).continuous_of_finiteDimensional

lemma ages_pos {row : Row} (h : row.Legal) : (row.StartsInside → 0 < row.aliveAt) ∧ (row.EndsInside → 0 < row.endAge ∧ row.stop = row.endAge) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have hl : 0 ≤ l := hl
  cases seen with
  | failedAt x => exact ⟨fun _ => hl.trans_lt h.1, fun _ => ⟨hl.trans_lt h.1, rfl⟩⟩
  | running x => exact ⟨fun hs => hl.trans_lt hs, fun hs => hs.elim⟩
  | failedBy x => exact ⟨fun hs => hs.elim, fun _ => ⟨hl.trans_lt h.1, rfl⟩⟩
  | failedBetween a c => exact ⟨fun hs => hl.trans_lt hs, fun _ => ⟨(hl.trans h.1).trans_lt h.2.1, rfl⟩⟩

lemma explained_log {row : Row} (h : row.Legal) (t : ℝ) :
    row.ExplainedBy (exp t) ↔ (row.StartsInside → log row.aliveAt ≤ t) ∧ (row.EndsInside → t ≤ log row.endAge) := by
  obtain ⟨p1, p2⟩ := ages_pos h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  cases seen with
  | failedAt x =>
    have hx := p1 h.1
    refine ⟨fun he => ⟨fun _ => (log_le_iff_le_exp hx).mpr he.1, fun hi => (le_log_iff_exp_le hx).mpr (he.2 hi)⟩,
      fun he => ⟨(log_le_iff_le_exp hx).mp (he.1 h.1), fun hi => (le_log_iff_exp_le hx).mp (he.2 hi)⟩⟩
  | running x =>
    exact ⟨fun he => ⟨fun hs => (log_le_iff_le_exp (p1 hs)).mpr (he hs), fun hi => hi.elim⟩, fun he hs => (log_le_iff_le_exp (p1 hs)).mp (he.1 hs)⟩
  | failedBy x =>
    exact ⟨fun he => ⟨fun hs => hs.elim, fun hi => (le_log_iff_exp_le (p2 hi).1).mpr (he hi)⟩, fun he hi => (le_log_iff_exp_le (p2 hi).1).mp (he.2 hi)⟩
  | failedBetween a c =>
    exact ⟨fun he => ⟨fun hs => (log_le_iff_le_exp (p1 hs)).mpr (he.1 hs), fun hi => (le_log_iff_exp_le (p2 hi).1).mpr (he.2 hi)⟩,
      fun he => ⟨fun hs => (log_le_iff_le_exp (p1 hs)).mp (he.1 hs), fun hi => (le_log_iff_exp_le (p2 hi).1).mp (he.2 hi)⟩⟩

/-! ## Where the likelihood runs off to -/

section RunOff

variable {rows : List (PHRow p)} {X : Type*} {U : Ultrafilter X} {e : X → ℝ × ℝ × (Fin p → ℝ)}

/-- **Case A**: the shape tends to a number above 0. -/
lemma run_off_rare (h : ∀ r ∈ rows, r.row.Legal) (hk : FullRank rows) (hp : ∀ᶠ t in U, 0 < (e t).1) {b0 : ℝ} (hb0 : 0 < b0)
    (hb : Tendsto (fun t => (e t).1) U (𝓝 b0)) (hno : ∀ e0 : ℝ × ℝ × (Fin p → ℝ), 0 < e0.1 → ¬Tendsto e U (𝓝 e0)) :
    Tendsto (fun t => allAdds rows (e t)) U atBot ∨ ∃ v, WayLimit rows v ∧ Tendsto (fun t => allAdds rows (e t)) U (𝓝 v) := by
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  choose L hL using fun r : PHRow p => limit_exists U fun t => atRow r (e t).2
  have key := sum_cases (U := (U : Filter X)) (l := rows) (F := fun r t => r.row.adds (e t).1 (exp (atRow r (e t).2)))
    (G := fun r => r.row.middleValue b0 (L r)) (good := fun r => (r.row.StartsInside → L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)) (by
      intro r hr
      by_cases hg : (r.row.StartsInside → L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)
      · exact Or.inl ⟨hg, Row.middle_limit (h r hr) hb hp hb0.le (Or.inr hb0) (hL r) hg.1 hg.2⟩
      · exact Or.inr (Row.middle_falls (h r hr) hb hp hb0.le (Or.inr hb0) (hL r) (by tauto)))
  rcases key with key | ⟨good, key⟩
  · exact Or.inl key
  right
  obtain ⟨⟨v, hv⟩, k, hkk⟩ := way_behind (U := (U : Filter X)) (a := fun r : {r // r ∈ rows} => atRowL r.1) (w := fun t => (e t).2) (L := fun r => L r.1)
    fun r => hL r.1
  have hv' : ∀ r ∈ rows, (L r = ⊤ → 0 < atRow r v) ∧ (L r = ⊥ → atRow r v < 0) ∧ (L r ≠ ⊥ → L r ≠ ⊤ → atRow r v = 0) := fun r hr => hv ⟨r, hr⟩
  have hk' : ∀ r ∈ rows, L r ≠ ⊥ → L r ≠ ⊤ → atRow r k = (L r).toReal := fun r hr => hkk ⟨r, hr⟩
  have hway : IsRareWay rows v := by
    refine ⟨fun r hr hs => ?_, fun r hr ho => ?_, ?_⟩
    · obtain ⟨h1, h2, h3⟩ := hv' r hr
      by_cases hbot : L r = ⊥
      · exact (h2 hbot).le
      · exact (h3 hbot ((good r hr).1 hs)).le
    · obtain ⟨h1, h2, h3⟩ := hv' r hr
      by_cases ht : L r = ⊤
      · exact (h1 ht).le
      · exact (h3 ((good r hr).2 ho) ht).ge
    · by_contra hall
      push Not at hall
      -- then every number is finite, and the points have a limit
      have fin : ∀ r ∈ rows, L r ≠ ⊥ ∧ L r ≠ ⊤ := fun r hr =>
        ⟨fun hb => absurd (hall r hr) ((hv' r hr).2.1 hb).ne, fun ht => absurd (hall r hr) ((hv' r hr).1 ht).ne'⟩
      obtain ⟨k0, hk0⟩ := point_tendsto (U := (U : Filter X)) (a := fun r : {r // r ∈ rows} => atRowL r.1) (w := fun t => (e t).2)
        (fun r => ⟨_, (tendsto_real_of (hL r.1)).2.2 (fin r.1 r.2).1 (fin r.1 r.2).2⟩) (fun v hv => by
          have := hk v.1 v.2 fun r hr _ => hv ⟨r, hr⟩
          exact Prod.ext this.1 this.2)
      exact hno (b0, k0) hb0 (hb.prodMk_nhds hk0)
  refine ⟨_, Or.inl ⟨v, k, b0, hb0, hway, rfl⟩, ?_⟩
  have e : rareLimit rows v k b0 = (rows.map fun r => r.row.middleValue b0 (L r)).sum := by
    unfold rareLimit
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    obtain ⟨h1, h2, h3⟩ := hv' r hr
    unfold Row.middleValue
    by_cases hbot : L r = ⊥
    · have := h2 hbot
      rw [ite_eq_left hbot, ite_eq_right this.ne, ite_eq_left this]
    by_cases ht : L r = ⊤
    · have := h1 ht
      rw [ite_eq_right hbot, ite_eq_left ht, ite_eq_right this.ne', ite_eq_right (not_lt.mpr this.le)]
    · rw [ite_eq_right hbot, ite_eq_right ht, ite_eq_left (h3 hbot ht), hk' r hr hbot ht]
  rw [e]; exact key

/-- the numbers of a flat way: `atRow + x` for a unit watched from the start and `atRow` for one that came late, with `x = - log b` -/
noncomputable def flatL (rows : List (PHRow p)) : Option {r // r ∈ rows} → ((ℝ × (Fin p → ℝ)) × ℝ) →ₗ[ℝ] ℝ
  | none => LinearMap.snd ℝ _ _
  | some r => by
    classical exact if r.1.row.l = 0 then (atRowL r.1).comp (LinearMap.fst ℝ _ _) + LinearMap.snd ℝ _ _ else (atRowL r.1).comp (LinearMap.fst ℝ _ _)

lemma flatL_some (rows : List (PHRow p)) (r : {r // r ∈ rows}) (x : (ℝ × (Fin p → ℝ)) × ℝ) :
    flatL rows (some r) x = atRow r.1 x.1 + if r.1.row.l = 0 then x.2 else 0 := by
  classical
  unfold flatL
  by_cases hl : r.1.row.l = 0
  · simp only [ite_eq_left hl, LinearMap.add_apply, LinearMap.comp_apply, LinearMap.fst_apply, LinearMap.snd_apply]; rfl
  · simp only [ite_eq_right hl, LinearMap.comp_apply, LinearMap.fst_apply, add_zero]; rfl

/-- **Case B**: the shape falls to 0. -/
lemma run_off_flat (h : ∀ r ∈ rows, r.row.Legal) (hp : ∀ᶠ t in U, 0 < (e t).1) (hb : Tendsto (fun t => (e t).1) U (𝓝 0)) :
    Tendsto (fun t => allAdds rows (e t)) U atBot ∨ ∃ v, WayLimit rows v ∧ Tendsto (fun t => allAdds rows (e t)) U (𝓝 v) := by
  classical
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  have hlog : Tendsto (fun t => -log (e t).1) U atTop :=
    tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨hb, hp⟩))
  choose L hL using fun r : PHRow p => limit_exists U fun t => atRow r (e t).2 + if r.row.l = 0 then -log (e t).1 else 0
  have start : ∀ r : PHRow p, r.row.l = 0 → Tendsto (fun t => ((atRow r (e t).2 - log (e t).1 : ℝ) : EReal)) U (𝓝 (L r)) := by
    intro r hl
    refine (hL r).congr fun t => ?_
    rw [ite_eq_left hl]; rfl
  have late : ∀ r : PHRow p, r.row.l ≠ 0 → Tendsto (fun t => ((atRow r (e t).2 : ℝ) : EReal)) U (𝓝 (L r)) := by
    intro r hl
    refine (hL r).congr fun t => ?_
    rw [ite_eq_right hl, add_zero]
  have key := sum_cases (U := (U : Filter X)) (l := rows) (F := fun r t => r.row.adds (e t).1 (exp (atRow r (e t).2)))
    (G := fun r => if r.row.l = 0 then r.row.startValue (L r) else r.row.middleValue 0 (L r))
    (good := fun r => (r.row.l = 0 → (r.row.StartsInside → r.row.r = ⊤ ∧ ¬r.row.EndsOpen ∧ L r ≠ ⊤)) ∧ (r.row.l ≠ 0 → r.row.StartsInside → L r ≠ ⊤) ∧
      (r.row.EndsOpen → L r ≠ ⊥)) (by
      intro r hr
      by_cases hl : r.row.l = 0
      · have e1 : (fun t => r.row.adds (e t).1 (exp (atRow r (e t).2))) =
            fun t => r.row.adds (e t).1 (exp ((atRow r (e t).2 - log (e t).1) + log (e t).1)) := by
          funext t; rw [sub_add_cancel]
        simp only [e1, ite_eq_left hl]
        by_cases hg : (r.row.StartsInside → r.row.r = ⊤ ∧ ¬r.row.EndsOpen ∧ L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)
        · exact Or.inl ⟨⟨fun _ => hg.1, fun h' => absurd hl h', hg.2⟩, Row.start_limit (h r hr) hl hb hp (start r hl) hg.1 hg.2⟩
        · exact Or.inr (Row.start_falls (h r hr) hl hb hp (start r hl) (by tauto))
      · have hl' : 0 < r.row.l := lt_of_le_of_ne (h r hr).2.1 (Ne.symm hl)
        simp only [ite_eq_right hl]
        by_cases hg : (r.row.StartsInside → L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)
        · exact Or.inl ⟨⟨fun h' => absurd h' hl, fun _ => hg.1, hg.2⟩, Row.middle_limit (h r hr) hb hp le_rfl (Or.inl hl') (late r hl) hg.1 hg.2⟩
        · exact Or.inr (Row.middle_falls (h r hr) hb hp le_rfl (Or.inl hl') (late r hl) (by tauto)))
  rcases key with key | ⟨good, key⟩
  · exact Or.inl key
  right
  obtain ⟨⟨v, hv⟩, k, hkk⟩ := way_behind (U := (U : Filter X)) (a := flatL rows) (w := fun t => ((e t).2, -log (e t).1))
    (L := fun j => j.elim ⊤ fun r => L r.1) (by
      rintro (_ | r)
      · exact EReal.tendsto_coe_nhds_top_iff.mpr hlog
      · refine (hL r.1).congr fun t => ?_
        rw [flatL_some])
  have hv0 : 0 < v.2 := (hv none).1 rfl
  have hv' : ∀ r ∈ rows, (L r = ⊤ → 0 < atRow r v.1 + if r.row.l = 0 then v.2 else 0) ∧ (L r = ⊥ → (atRow r v.1 + if r.row.l = 0 then v.2 else 0) < 0) ∧
      (L r ≠ ⊥ → L r ≠ ⊤ → (atRow r v.1 + if r.row.l = 0 then v.2 else 0) = 0) := by
    intro r hr
    have := hv (some ⟨r, hr⟩)
    rw [flatL_some] at this
    exact this
  have hk' : ∀ r ∈ rows, L r ≠ ⊥ → L r ≠ ⊤ → (atRow r k.1 + if r.row.l = 0 then k.2 else 0) = (L r).toReal := by
    intro r hr h1 h2
    have := hkk (some ⟨r, hr⟩) h1 h2
    rwa [flatL_some] at this
  set theta := (-v.2⁻¹) • v.1 with htheta
  have hinv : 0 < v.2⁻¹ := inv_pos.mpr hv0
  have hT : ∀ r, atRow r theta = -(atRow r v.1 / v.2) := fun r => by rw [htheta, atRow_smul]; field_simp
  have s1 : ∀ r ∈ rows, r.row.l = 0 → (L r = ⊤ → atRow r theta < 1) ∧ (L r = ⊥ → 1 < atRow r theta) ∧ (L r ≠ ⊥ → L r ≠ ⊤ → atRow r theta = 1) := by
    intro r hr hl
    have := hv' r hr
    simp only [ite_eq_left hl] at this
    rw [hT, neg_lt, lt_neg, lt_div_iff₀ hv0, div_lt_iff₀ hv0, neg_eq_iff_eq_neg, div_eq_iff hv0.ne']
    exact ⟨fun h' => by linarith [this.1 h'], fun h' => by linarith [this.2.1 h'], fun h1 h2 => by linarith [this.2.2 h1 h2]⟩
  have s0 : ∀ r ∈ rows, r.row.l ≠ 0 → (L r = ⊤ → atRow r theta < 0) ∧ (L r = ⊥ → 0 < atRow r theta) ∧ (L r ≠ ⊥ → L r ≠ ⊤ → atRow r theta = 0) := by
    intro r hr hl
    have := hv' r hr
    simp only [ite_eq_right hl, add_zero] at this
    rw [hT, neg_neg_iff_pos, neg_pos, neg_eq_zero]
    exact ⟨fun h' => div_pos (this.1 h') hv0, fun h' => div_neg_of_neg_of_pos (this.2.1 h') hv0, fun h1 h2 => by rw [this.2.2 h1 h2, zero_div]⟩
  have hway : IsFlatWay rows theta := by
    intro r hr
    obtain ⟨g1, g2, g3⟩ := good r hr
    refine ⟨fun hs hl => ⟨(g1 hl hs).1, ?_⟩, fun hs hl => ?_, fun ho hl _ => ?_, fun ho hl => ?_⟩
    · obtain ⟨-, k2, k3⟩ := s1 r hr hl
      by_cases hbot : L r = ⊥
      · exact (k2 hbot).le
      · exact (k3 hbot (g1 hl hs).2.2).ge
    · obtain ⟨-, k2, k3⟩ := s0 r hr hl.ne'
      by_cases hbot : L r = ⊥
      · exact (k2 hbot).le
      · exact (k3 hbot (g2 hl.ne' hs)).ge
    · obtain ⟨k1, -, k3⟩ := s1 r hr hl
      by_cases ht : L r = ⊤
      · exact (k1 ht).le
      · exact (k3 (g3 ho) ht).le
    · have hl0 : r.row.l ≠ 0 := by
        rcases hl with hl | hs
        · exact hl.ne'
        · exact fun hl => (g1 hl hs).2.1 ho
      obtain ⟨k1, -, k3⟩ := s0 r hr hl0
      by_cases ht : L r = ⊤
      · exact (k1 ht).le
      · exact (k3 (g3 ho) ht).le
  refine ⟨_, Or.inr (Or.inl ⟨theta, k.1 + k.2 • theta, hway, rfl⟩), ?_⟩
  have e : flatLimit rows theta (k.1 + k.2 • theta) =
      (rows.map fun r => if r.row.l = 0 then r.row.startValue (L r) else r.row.middleValue 0 (L r)).sum := by
    unfold flatLimit
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    rw [atRow_add, atRow_smul r k.2 theta]
    by_cases hl : r.row.l = 0
    · obtain ⟨k1, k2, k3⟩ := s1 r hr hl
      rw [ite_eq_left hl, ite_eq_left hl]
      unfold Row.startValue Row.atStart
      by_cases hbot : L r = ⊥
      · rw [ite_eq_right (k2 hbot).ne', ite_eq_left (Or.inl hbot)]
      by_cases ht : L r = ⊤
      · rw [ite_eq_right (k1 ht).ne, ite_eq_left (Or.inr ht)]
      · have := hk' r hr hbot ht
        rw [ite_eq_left hl] at this
        rw [ite_eq_left (k3 hbot ht), ite_eq_right (by tauto : ¬(L r = ⊥ ∨ L r = ⊤)), k3 hbot ht, mul_one, this]
    · obtain ⟨k1, k2, k3⟩ := s0 r hr hl
      rw [ite_eq_right hl, ite_eq_right hl]
      unfold Row.middleValue
      by_cases hbot : L r = ⊥
      · rw [ite_eq_right (k2 hbot).ne', ite_eq_left (k2 hbot), ite_eq_left hbot]
      by_cases ht : L r = ⊤
      · rw [ite_eq_right (k1 ht).ne, ite_eq_right (not_lt.mpr (k1 ht).le), ite_eq_right hbot, ite_eq_left ht]
      · have := hk' r hr hbot ht
        rw [ite_eq_right hl, add_zero] at this
        rw [ite_eq_left (k3 hbot ht), ite_eq_right hbot, ite_eq_right ht, k3 hbot ht, mul_zero, add_zero, this]
  rw [e]; exact key

/-- the numbers of a steep way: `atRow + b * y` for the log `y` of the age at the start and at the end of what is known, and the shape `b` -/
noncomputable def steepL (rows : List (PHRow p)) : Option ({r // r ∈ rows} × Bool) → ((ℝ × (Fin p → ℝ)) × ℝ) →ₗ[ℝ] ℝ
  | none => LinearMap.snd ℝ _ _
  | some (r, i) => (atRowL r.1).comp (LinearMap.fst ℝ _ _) + (log (if i then r.1.row.endAge else r.1.row.aliveAt)) • LinearMap.snd ℝ _ _

lemma steepL_some (rows : List (PHRow p)) (r : {r // r ∈ rows}) (i : Bool) (x : (ℝ × (Fin p → ℝ)) × ℝ) :
    steepL rows (some (r, i)) x = atRow r.1 x.1 + log (if i then r.1.row.endAge else r.1.row.aliveAt) * x.2 := rfl

/-- **Case C, a rule explains every row** and none is a failure at a known age: the shape grows without limit. -/
lemma run_off_steep (h : ∀ r ∈ rows, r.row.Legal) (hx : ∀ r ∈ rows, r.row.exact = 0) (hb : Tendsto (fun t => (e t).1) U atTop) :
    Tendsto (fun t => allAdds rows (e t)) U atBot ∨ ∃ v, WayLimit rows v ∧ Tendsto (fun t => allAdds rows (e t)) U (𝓝 v) := by
  classical
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  choose A hA using fun r : PHRow p => limit_exists U fun t => (atRow r (e t).2 - log (e t).1) + (e t).1 * log r.row.aliveAt
  choose B hB using fun r : PHRow p => limit_exists U fun t => (atRow r (e t).2 - log (e t).1) + (e t).1 * log r.row.endAge
  have key := sum_cases (U := (U : Filter X)) (l := rows) (F := fun r t => r.row.adds (e t).1 (exp (atRow r (e t).2)))
    (G := fun r => r.row.steepValue (A r) (B r)) (good := fun r => (r.row.StartsInside → A r ≠ ⊤) ∧ (r.row.EndsInside → B r ≠ ⊥)) (by
      intro r hr
      have e1 : (fun t => r.row.adds (e t).1 (exp (atRow r (e t).2))) =
          fun t => r.row.adds (e t).1 (exp ((atRow r (e t).2 - log (e t).1) + log (e t).1)) := by
        funext t; rw [sub_add_cancel]
      simp only [e1]
      by_cases hg : (r.row.StartsInside → A r ≠ ⊤) ∧ (r.row.EndsInside → B r ≠ ⊥)
      · exact Or.inl ⟨hg, Row.steep_limit (h r hr) (hx r hr) hb (hA r) (hB r) hg.1 hg.2⟩
      · exact Or.inr (Row.steep_falls (h r hr) (hx r hr) hb (hA r) (hB r) (by tauto)))
  rcases key with key | ⟨good, key⟩
  · exact Or.inl key
  right
  obtain ⟨⟨v, hv⟩, k, hkk⟩ := way_behind (U := (U : Filter X)) (a := steepL rows)
    (w := fun t => (((e t).2.1 - log (e t).1, (e t).2.2), (e t).1))
    (L := fun j => j.elim ⊤ fun j => if j.2 then B j.1.1 else A j.1.1) (by
      rintro (_ | ⟨r, i⟩)
      · exact EReal.tendsto_coe_nhds_top_iff.mpr hb
      · cases i
        · refine (hA r.1).congr fun t => ?_
          rw [steepL_some, atRow_shift r.1 _ (e t).2, mul_comm]; rfl
        · refine (hB r.1).congr fun t => ?_
          rw [steepL_some, atRow_shift r.1 _ (e t).2, mul_comm]; rfl)
  have hv0 : 0 < v.2 := (hv none).1 rfl
  have vA : ∀ r ∈ rows, (A r = ⊤ → 0 < atRow r v.1 + log r.row.aliveAt * v.2) ∧ (A r = ⊥ → atRow r v.1 + log r.row.aliveAt * v.2 < 0) ∧
      (A r ≠ ⊥ → A r ≠ ⊤ → atRow r v.1 + log r.row.aliveAt * v.2 = 0) := fun r hr => hv (some (⟨r, hr⟩, false))
  have vB : ∀ r ∈ rows, (B r = ⊤ → 0 < atRow r v.1 + log r.row.endAge * v.2) ∧ (B r = ⊥ → atRow r v.1 + log r.row.endAge * v.2 < 0) ∧
      (B r ≠ ⊥ → B r ≠ ⊤ → atRow r v.1 + log r.row.endAge * v.2 = 0) := fun r hr => hv (some (⟨r, hr⟩, true))
  have kA : ∀ r ∈ rows, A r ≠ ⊥ → A r ≠ ⊤ → atRow r k.1 + log r.row.aliveAt * k.2 = (A r).toReal := fun r hr => hkk (some (⟨r, hr⟩, false))
  have kB : ∀ r ∈ rows, B r ≠ ⊥ → B r ≠ ⊤ → atRow r k.1 + log r.row.endAge * k.2 = (B r).toReal := fun r hr => hkk (some (⟨r, hr⟩, true))
  set gamma := (-v.2⁻¹) • v.1 with hgamma
  have hG : ∀ r, atRow r gamma = -(atRow r v.1 / v.2) := fun r => by rw [hgamma, atRow_smul]; field_simp
  have side : ∀ (r : PHRow p) (y : ℝ), (0 < atRow r v.1 + y * v.2 ↔ atRow r gamma < y) ∧ (atRow r v.1 + y * v.2 < 0 ↔ y < atRow r gamma) ∧
      (atRow r v.1 + y * v.2 = 0 ↔ y = atRow r gamma) := by
    intro r y
    rw [hG, neg_lt, lt_neg, lt_div_iff₀ hv0, div_lt_iff₀ hv0, eq_neg_iff_add_eq_zero, ← eq_neg_iff_add_eq_zero, eq_neg_iff_add_eq_zero]
    refine ⟨⟨fun h => by linarith, fun h => by linarith⟩, ⟨fun h => by linarith, fun h => by linarith⟩, ?_⟩
    rw [show y + atRow r v.1 / v.2 = (atRow r v.1 + y * v.2) / v.2 by field_simp; ring, div_eq_zero_iff]
    simp [hv0.ne']
  have hway : IsSteepWay rows gamma := by
    intro r hr
    rw [explained_log (h r hr)]
    refine ⟨fun hs => ?_, fun hi => ?_⟩
    · by_cases hbot : A r = ⊥
      · exact ((side r _).2.1.mp ((vA r hr).2.1 hbot)).le
      · exact ((side r _).2.2.mp ((vA r hr).2.2 hbot ((good r hr).1 hs))).le
    · by_cases ht : B r = ⊤
      · exact ((side r _).1.mp ((vB r hr).1 ht)).le
      · exact ((side r _).2.2.mp ((vB r hr).2.2 ((good r hr).2 hi) ht)).ge
  refine ⟨_, Or.inr (Or.inr ⟨gamma, k.1 + k.2 • gamma, hway, rfl⟩), ?_⟩
  have e1 : steepLimit rows gamma (k.1 + k.2 • gamma) = (rows.map fun r => r.row.steepValue (A r) (B r)).sum := by
    unfold steepLimit
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    rw [atRow_add, atRow_smul r k.2 gamma]
    unfold Row.steepValue
    congr 1
    · by_cases hbot : A r = ⊥
      · have := (side r _).2.1.mp ((vA r hr).2.1 hbot)
        rw [ite_eq_right (fun h => this.ne h.2), ite_eq_right (by tauto)]
      by_cases ht : A r = ⊤
      · have := (side r _).1.mp ((vA r hr).1 ht)
        rw [ite_eq_right (fun h => this.ne' h.2), ite_eq_right (by tauto)]
      · have := (side r _).2.2.mp ((vA r hr).2.2 hbot ht)
        by_cases hs : r.row.StartsInside
        · rw [ite_eq_left ⟨hs, this⟩, ite_eq_left ⟨hs, hbot, ht⟩, ← kA r hr hbot ht, ← this, mul_comm k.2]
        · rw [ite_eq_right (by tauto), ite_eq_right (by tauto)]
    · by_cases hbot : B r = ⊥
      · have := (side r _).2.1.mp ((vB r hr).2.1 hbot)
        rw [ite_eq_right (fun h => this.ne h.2), ite_eq_right (by tauto)]
      by_cases ht : B r = ⊤
      · have := (side r _).1.mp ((vB r hr).1 ht)
        rw [ite_eq_right (fun h => this.ne' h.2), ite_eq_right (by tauto)]
      · have := (side r _).2.2.mp ((vB r hr).2.2 hbot ht)
        by_cases hs : r.row.EndsInside
        · rw [ite_eq_left ⟨hs, this⟩, ite_eq_left ⟨hs, hbot, ht⟩, ← kB r hr hbot ht, ← this, mul_comm k.2]
        · rw [ite_eq_right (by tauto), ite_eq_right (by tauto)]
  rw [e1]; exact key

lemma line_falls {N C d : ℝ} (hN : 0 ≤ N) (hd : 0 < d) : Tendsto (fun b => N * log b + C - d * b) atTop atBot := by
  obtain ⟨C', -, hC'⟩ := log_le_line hN (half_pos hd)
  refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left atTop (C + C') (Tendsto.const_mul_atTop_of_neg (neg_lt_zero.mpr (half_pos hd)) tendsto_id))
  filter_upwards [eventually_ge_atTop 0] with b hb
  have := hC' b hb
  simp only [id]; linarith

lemma cumAt_scaleOf {b w x : ℝ} (hb : 0 < b) (hx : 0 < x) : cumAt (scaleOf (b, w)) b x = exp ((w - log b) + b * log x) := by
  show (x / scaleAt b (exp w / b)) ^ b = _
  rw [power_scaleAt hb (div_pos (exp_pos w) hb) hx.le, rpow_def_of_pos hx, exp_add, exp_sub, exp_log hb, mul_comm (log x)]; ring

/-- **Case C, no rule explains every row**: the log-likelihood falls to minus infinity. -/
lemma run_off_no_rule (h : ∀ r ∈ rows, r.row.Legal) (hr0 : ¬RuleExplains rows) (hb : Tendsto (fun t => (e t).1) U atTop) :
    Tendsto (fun t => allAdds rows (e t)) U atBot := by
  classical
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  have hb0 := hb.eventually_gt_atTop 0
  have hb1 := hb.eventually_ge_atTop 1
  choose A hA using fun r : PHRow p => limit_exists U fun t => ((atRow r (e t).2 - log (e t).1) + (e t).1 * log r.row.aliveAt) / (e t).1
  choose B hB using fun r : PHRow p => limit_exists U fun t => ((atRow r (e t).2 - log (e t).1) + (e t).1 * log r.row.endAge) / (e t).1
  -- some row is off by a multiple of the shape
  have off : ∃ r ∈ rows, r.row.StartsInside ∧ 0 < A r ∨ r.row.EndsInside ∧ B r < 0 := by
    by_contra hno
    push Not at hno
    obtain ⟨⟨v, hv⟩, k, hkk⟩ := way_behind (U := (U : Filter X)) (a := steepL rows)
      (w := fun t => ((e t).1)⁻¹ • (((e t).2.1 - log (e t).1, (e t).2.2), (e t).1))
      (L := fun j => j.elim 1 fun j => if j.2 then B j.1.1 else A j.1.1) (by
        rintro (_ | ⟨r, i⟩)
        · refine (tendsto_const_nhds (x := ((1:ℝ) : EReal))).congr' ?_
          filter_upwards [hb0] with t ht
          rw [map_smul, smul_eq_mul]
          exact congrArg _ (inv_mul_cancel₀ ht.ne').symm
        · cases i
          · refine (hA r.1).congr fun t => ?_
            rw [map_smul, smul_eq_mul, steepL_some, atRow_shift r.1 _ (e t).2, mul_comm (log _), div_eq_inv_mul]; rfl
          · refine (hB r.1).congr fun t => ?_
            rw [map_smul, smul_eq_mul, steepL_some, atRow_shift r.1 _ (e t).2, mul_comm (log _), div_eq_inv_mul]; rfl)
    have v2 : v.2 = 0 := (hv none).2.2 (EReal.coe_ne_bot 1) (EReal.coe_ne_top 1)
    have k2 : k.2 = 1 := hkk none (EReal.coe_ne_bot 1) (EReal.coe_ne_top 1)
    -- far along `v` the point `k` explains every row
    have far : ∀ᶠ T : ℝ in atTop, ∀ r : {r // r ∈ rows}, (r.1.row.StartsInside → atRow r.1 k.1 + log r.1.row.aliveAt + T * atRow r.1 v.1 ≤ 0) ∧
        (r.1.row.EndsInside → 0 ≤ atRow r.1 k.1 + log r.1.row.endAge + T * atRow r.1 v.1) := by
      refine eventually_all.mpr fun r => ?_
      have a1 := hv (some (r, false))
      have a2 := hkk (some (r, false))
      have b1 := hv (some (r, true))
      have b2 := hkk (some (r, true))
      simp only [steepL_some, Option.elim, Bool.false_eq_true, ite_false, ite_true, v2, k2, mul_zero, mul_one, add_zero] at a1 a2 b1 b2
      refine Eventually.and ?_ ?_
      · by_cases hs : r.1.row.StartsInside
        · have hA0 := (hno r.1 r.2).1 hs
          by_cases hbot : A r.1 = ⊥
          · have := tendsto_atBot_add_const_left atTop (atRow r.1 k.1 + log r.1.row.aliveAt) (tendsto_id.atTop_mul_const_of_neg (a1.2.1 hbot))
            filter_upwards [this.eventually_le_atBot 0] with T hT _
            exact hT
          · have ht : A r.1 ≠ ⊤ := fun h' => by rw [h'] at hA0; exact absurd hA0 (by simp)
            refine Eventually.of_forall fun T _ => ?_
            rw [a2 hbot ht, a1.2.2 hbot ht, mul_zero, add_zero]
            have := EReal.toReal_le_toReal hA0 hbot EReal.zero_ne_top
            simpa using this
        · exact Eventually.of_forall fun T h' => absurd h' hs
      · by_cases hs : r.1.row.EndsInside
        · have hB0 := (hno r.1 r.2).2 hs
          by_cases ht : B r.1 = ⊤
          · have := tendsto_atTop_add_const_left atTop (atRow r.1 k.1 + log r.1.row.endAge) (tendsto_id.atTop_mul_const (b1.1 ht))
            filter_upwards [this.eventually_ge_atTop 0] with T hT _
            exact hT
          · have hbot : B r.1 ≠ ⊥ := fun h' => by rw [h'] at hB0; exact absurd hB0 (by simp)
            refine Eventually.of_forall fun T _ => ?_
            rw [b2 hbot ht, b1.2.2 hbot ht, mul_zero, add_zero]
            have := EReal.toReal_le_toReal hB0 EReal.zero_ne_bot ht
            simpa using this
        · exact Eventually.of_forall fun T h' => absurd h' hs
    obtain ⟨T, hT⟩ := far.exists
    refine hr0 ⟨((-1 : ℝ) • (k.1 + T • v.1)).1, ((-1 : ℝ) • (k.1 + T • v.1)).2, fun r hr => ?_⟩
    have := hT ⟨r, hr⟩
    change r.row.ExplainedBy (exp (atRow r ((-1 : ℝ) • (k.1 + T • v.1))))
    rw [explained_log (h r hr), atRow_smul, atRow_add, atRow_smul]
    exact ⟨fun hs => by linarith [this.1 hs], fun hs => by linarith [this.2 hs]⟩
  -- so it adds less than minus a multiple of the shape, but for a log
  obtain ⟨r, hr, hoff⟩ := off
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts (h r hr)
  have ev : ∃ N C d : ℝ, 0 ≤ N ∧ 0 < d ∧ ∀ᶠ t in U, r.row.adds (e t).1 (exp (atRow r (e t).2)) ≤
      r.row.most 1 (e t).1 + (N * log (e t).1 + C - d * (e t).1) := by
    rcases hoff with ⟨hs, hpos⟩ | ⟨hi, hneg⟩
    · obtain ⟨d, hd, hdA⟩ := EReal.lt_iff_exists_real_btwn.mp hpos
      have hd0 : 0 < d := by exact_mod_cast hd
      have hla := startsInside_lt hs
      have hs0 : 0 < r.row.aliveAt := hl0.trans_lt hla
      have hκ := shareAfter_pos hl0 hla one_pos
      refine ⟨r.row.n, r.row.n * (46 / 100), r.row.n, hn.le, hn, ?_⟩
      have big : Tendsto (fun b : ℝ => exp (d * b) / b) atTop atTop := by simpa using tendsto_exp_mul_div_rpow_atTop 1 d hd0
      filter_upwards [hb0, hb1, hb.eventually_ge_atTop 2, (hA r).eventually (lt_mem_nhds hdA),
        hb.eventually (big.eventually_ge_atTop (shareAfter r.row.l 1 r.row.aliveAt)⁻¹)] with t ht ht1 ht2 htA htbig
      have hz : d * (e t).1 ≤ (atRow r (e t).2 - log (e t).1) + (e t).1 * log r.row.aliveAt := by
        have := EReal.coe_lt_coe_iff.mp htA
        rw [lt_div_iff₀ ht] at this; exact this.le
      have k1 := Row.late_most (h r hr) (scaleOf_pos (p := ((e t).1, atRow r (e t).2)) ht) one_pos ht1 (show r.row.start = r.row.aliveAt from rfl) hla ht2 (by
        rw [cumAt_after (scaleOf_pos (p := ((e t).1, atRow r (e t).2)) ht) hl0 hs0, cumAt_scaleOf ht hs0]
        have h1 := (shareAfter_spec hl0 (WithTop.coe_lt_coe.mpr hla) one_pos ht1).2.1
        have h2 := exp_le_exp.mpr hz
        rw [le_div_iff₀ ht, inv_mul_le_iff₀ hκ] at htbig
        exact htbig.trans (mul_le_mul h1 h2 (exp_pos _).le (hκ.le.trans h1)))
      rw [← Row.adds_eq (h r hr) ht]
      linarith
    · obtain ⟨d', hd', hdB⟩ := EReal.lt_iff_exists_real_btwn.mp hneg
      have hd0 : d' < 0 := by exact_mod_cast hdB
      obtain ⟨hq0, hq⟩ := (ages_pos (h r hr)).2 hi
      have hqr : (r.row.endAge : WithTop ℝ) < r.row.r := by
        rw [← hq]
        obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
        cases seen with
        | running x => exact hi.elim
        | failedAt x => exact hi
        | failedBy x => exact hi
        | failedBetween a c => exact hi
      obtain ⟨g, hg0, hgd, hgr⟩ : ∃ g : ℝ, 0 < g ∧ g ≤ -d' ∧ ∀ r' : ℝ, r.row.r = r' → g ≤ log r' - log r.row.endAge := by
        by_cases ht : r.row.r = ⊤
        · exact ⟨-d', by linarith, le_rfl, fun r' h' => by rw [ht] at h'; exact absurd h' WithTop.top_ne_coe⟩
        · obtain ⟨r', h'⟩ := WithTop.ne_top_iff_exists.mp ht
          rw [← h'] at hqr
          refine ⟨min (-d') (log r' - log r.row.endAge), lt_min (by linarith) (sub_pos.mpr (log_lt_log hq0 (WithTop.coe_lt_coe.mp hqr))), min_le_left _ _,
            fun r'' h'' => ?_⟩
          rw [← h'] at h''
          rw [← WithTop.coe_injective h'']; exact min_le_right _ _
      refine ⟨0, r.row.n * (log (8 / 5) - log (shareAfter r.row.l 1 r.row.r)), r.row.n * g, le_rfl, mul_pos hn hg0, ?_⟩
      filter_upwards [hb0, hb1, (hB r).eventually (gt_mem_nhds hd')] with t ht ht1 htB
      have hz : (atRow r (e t).2 - log (e t).1) + (e t).1 * log r.row.endAge ≤ -((e t).1 * g) := by
        have := EReal.coe_lt_coe_iff.mp htB
        rw [div_lt_iff₀ ht] at this
        nlinarith
      have k1 := Row.early_most (h r hr) (scaleOf_pos (p := ((e t).1, atRow r (e t).2)) ht) one_pos ht1 hq0 hq hqr hgr (by
        rw [cumAt_scaleOf ht hq0]; exact exp_le_exp.mpr hz)
      rw [← Row.adds_eq (h r hr) ht]
      linarith
  obtain ⟨N1, C1, hN1, hmost⟩ := most_line h
  obtain ⟨N, C, d, hN, hd, hev⟩ := ev
  refine tendsto_atBot_mono' _ ?_ ((line_falls (N := N1 + N) (C := C1 + C) (add_nonneg hN1 hN) hd).comp hb)
  filter_upwards [hb0, hb1, hev] with t ht ht1 hle
  have := list_one (l := rows) (F := fun r => r.row.adds (e t).1 (exp (atRow r (e t).2))) (G := fun r => r.row.most 1 (e t).1)
    (fun r hr => by
      rw [← Row.adds_eq (h r hr) ht]
      exact Row.le_most (h r hr) (scaleOf_pos (p := ((e t).1, atRow r (e t).2)) ht) one_pos ht1) hr hle
  rw [hmost] at this
  simp only [Function.comp]
  unfold allAdds
  linarith

/-- **Theorem 18 (b)**, along an ultrafilter. -/
lemma run_off (h : ∀ r ∈ rows, r.row.Legal) (hk : FullRank rows) (hx : RuleExplains rows → ∀ r ∈ rows, r.row.exact = 0) (hp : ∀ᶠ t in U, 0 < (e t).1)
    (hno : ∀ e0 : ℝ × ℝ × (Fin p → ℝ), 0 < e0.1 → ¬Tendsto e U (𝓝 e0)) :
    Tendsto (fun t => allAdds rows (e t)) U atBot ∨ ∃ v, WayLimit rows v ∧ Tendsto (fun t => allAdds rows (e t)) U (𝓝 v) := by
  obtain ⟨B, hB⟩ := limit_exists U fun t => (e t).1
  obtain ⟨b1, b2, b3⟩ := tendsto_real_of hB
  by_cases ht : B = ⊤
  · by_cases hr : RuleExplains rows
    · exact run_off_steep h (hx hr) (b2 ht)
    · exact Or.inl (run_off_no_rule h hr (b2 ht))
  have hbot : B ≠ ⊥ := fun h' => by
    obtain ⟨t, h1, h2⟩ := (hp.and ((b1 h').eventually_lt_atBot 0)).exists
    linarith
  have hb := b3 hbot ht
  have h0 : 0 ≤ B.toReal := ge_of_tendsto hb (hp.mono fun t ht => ht.le)
  rcases h0.eq_or_lt with h0 | h0
  · rw [← h0] at hb; exact run_off_flat h hp hb
  · exact run_off_rare h hk hp h0 hb hno

end RunOff

/-! ## Each limit is one -/

/-- where `m + T * c` goes -/
noncomputable def rayEnd (m c : ℝ) : EReal := if c = 0 then (m : EReal) else if 0 < c then ⊤ else ⊥

lemma ray_tendsto (m c : ℝ) : Tendsto (fun T : ℝ => ((m + T * c : ℝ) : EReal)) atTop (𝓝 (rayEnd m c)) := by
  unfold rayEnd
  split_ifs with h0 h1
  · subst h0; simp
  · exact EReal.tendsto_coe_nhds_top_iff.mpr (tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const h1))
  · exact EReal.tendsto_coe_nhds_bot_iff.mpr (tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg (lt_of_le_of_ne (not_lt.mp h1) h0)))

lemma ray_ne_top {m c : ℝ} (h : c ≤ 0) : rayEnd m c ≠ ⊤ := by
  unfold rayEnd; split_ifs with h0 h1
  · exact EReal.coe_ne_top m
  · exact absurd h1 (not_lt.mpr h)
  · exact bot_ne_top

lemma ray_ne_bot {m c : ℝ} (h : 0 ≤ c) : rayEnd m c ≠ ⊥ := by
  unfold rayEnd; split_ifs with h0 h1
  · exact EReal.coe_ne_bot m
  · exact top_ne_bot
  · exact absurd (lt_of_le_of_ne h (Ne.symm h0)) h1

lemma ray_iff (m y t : ℝ) : (rayEnd m (y - t) ≠ ⊥ ∧ rayEnd m (y - t) ≠ ⊤ ↔ y = t) ∧ (y = t → (rayEnd m (y - t)).toReal = m) := by
  unfold rayEnd
  rcases lt_trichotomy (y - t) 0 with h' | h' | h'
  · have : y ≠ t := fun h => by linarith
    simp [h'.ne, not_lt.mpr h'.le, this]
  · have : y = t := by linarith
    simp [this]
  · have : y ≠ t := fun h => by linarith
    simp [h'.ne', h', this]

open Classical in
lemma steepValue_ray (row : Row) (m t : ℝ) : row.steepValue (rayEnd m (log row.aliveAt - t)) (rayEnd m (log row.endAge - t)) =
    (if row.StartsInside ∧ log row.aliveAt = t then -(row.n * exp m) else 0) +
      if row.EndsInside ∧ log row.endAge = t then row.n * log (1 - exp (-exp m)) else 0 := by
  unfold Row.steepValue
  refine congrArg₂ (· + ·) ?_ ?_
  · obtain ⟨h1, h2⟩ := ray_iff m (log row.aliveAt) t
    by_cases h' : row.StartsInside ∧ log row.aliveAt = t
    · rw [ite_eq_left h', ite_eq_left ⟨h'.1, h1.mpr h'.2⟩, h2 h'.2]
    · rw [ite_eq_right h', ite_eq_right fun h => h' ⟨h.1, h1.mp h.2⟩]
  · obtain ⟨h1, h2⟩ := ray_iff m (log row.endAge) t
    by_cases h' : row.EndsInside ∧ log row.endAge = t
    · rw [ite_eq_left h', ite_eq_left ⟨h'.1, h1.mpr h'.2⟩, h2 h'.2]
    · rw [ite_eq_right h', ite_eq_right fun h => h' ⟨h.1, h1.mp h.2⟩]

section Limits

variable {rows : List (PHRow p)}

lemma rareLimit_reached (h : ∀ r ∈ rows, r.row.Legal) {kappa : ℝ × (Fin p → ℝ)} (hw : IsRareWay rows kappa) (k : ℝ × (Fin p → ℝ)) {b : ℝ}
    (hb : 0 < b) : Tendsto (fun T : ℝ => allAdds rows (b, k + T • kappa)) atTop (𝓝 (rareLimit rows kappa k b)) := by
  unfold allAdds rareLimit
  refine tendsto_list_sum rows fun r hr => ?_
  have k1 := Row.middle_limit (U := atTop) (b := fun _ : ℝ => b) (w := fun T => atRow r k + T * atRow r kappa) (h r hr) tendsto_const_nhds
    (Eventually.of_forall fun _ => hb) hb.le (Or.inr hb) (ray_tendsto _ _) (fun hs => ray_ne_top (hw.1 r hr hs)) (fun ho => ray_ne_bot (hw.2.1 r hr ho))
  have e1 : r.row.middleValue b (rayEnd (atRow r k) (atRow r kappa)) =
      if atRow r kappa = 0 then r.row.adds b (exp (atRow r k)) else if atRow r kappa < 0 then r.row.rare b else 0 := by
    unfold Row.middleValue rayEnd
    rcases lt_trichotomy (atRow r kappa) 0 with h' | h' | h'
    · simp [h', h'.ne, not_lt.mpr h'.le]
    · simp [h']
    · simp [h', h'.ne', not_lt.mpr h'.le]
  rw [← e1]
  refine k1.congr fun T => ?_
  simp only [atRow_add, atRow_smul]

lemma flatLimit_reached (h : ∀ r ∈ rows, r.row.Legal) {theta : ℝ × (Fin p → ℝ)} (hw : IsFlatWay rows theta) (k : ℝ × (Fin p → ℝ)) :
    Tendsto (fun T : ℝ => allAdds rows (exp (-T), k + (-T) • theta)) atTop (𝓝 (flatLimit rows theta k)) := by
  classical
  unfold allAdds flatLimit
  refine tendsto_list_sum rows fun r hr => ?_
  obtain ⟨w1, w2, w3, w4⟩ := hw r hr
  have hb : Tendsto (fun T : ℝ => exp (-T)) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero
  by_cases hl : r.row.l = 0
  · have k1 := Row.start_limit (U := atTop) (b := fun T : ℝ => exp (-T)) (v := fun T => atRow r k + T * (1 - atRow r theta)) (h r hr) hl hb
      (Eventually.of_forall fun _ => exp_pos _) (ray_tendsto _ _)
      (fun hs => ⟨(w1 hs hl).1, fun ho => by linarith [(w1 hs hl).2, w4 ho (Or.inr hs)], ray_ne_top (by linarith [(w1 hs hl).2])⟩)
      (fun ho => ray_ne_bot (by
        by_cases hs : r.row.StartsInside
        · linarith [w4 ho (Or.inr hs)]
        · linarith [w3 ho hl hs]))
    have e1 : r.row.startValue (rayEnd (atRow r k) (1 - atRow r theta)) = if atRow r theta = 1 then r.row.atStart (exp (atRow r k)) else 0 := by
      unfold Row.startValue rayEnd Row.atStart
      rcases lt_trichotomy (1 - atRow r theta) 0 with h' | h' | h'
      · have : atRow r theta ≠ 1 := fun h => by linarith
        simp [h'.ne, not_lt.mpr h'.le, this]
      · have : atRow r theta = 1 := by linarith
        simp [this]
      · have : atRow r theta ≠ 1 := fun h => by linarith
        simp [h'.ne', h', this]
    simp only [ite_eq_left hl]
    rw [← e1]
    refine k1.congr fun T => ?_
    simp only [atRow_add, atRow_smul, log_exp]
    congr 2; ring
  · have hl' : 0 < r.row.l := lt_of_le_of_ne (h r hr).2.1 (Ne.symm hl)
    have k1 := Row.middle_limit (U := atTop) (b := fun T : ℝ => exp (-T)) (w := fun T => atRow r k + T * -atRow r theta) (h r hr) hb
      (Eventually.of_forall fun _ => exp_pos _) le_rfl (Or.inl hl') (ray_tendsto _ _) (fun hs => ray_ne_top (by linarith [w2 hs hl']))
      (fun ho => ray_ne_bot (by linarith [w4 ho (Or.inl hl')]))
    have e1 : r.row.middleValue 0 (rayEnd (atRow r k) (-atRow r theta)) =
        if atRow r theta = 0 then r.row.adds 0 (exp (atRow r k)) else if 0 < atRow r theta then r.row.rare 0 else 0 := by
      unfold Row.middleValue rayEnd
      rcases lt_trichotomy (atRow r theta) 0 with h' | h' | h'
      · simp [h', h'.ne, not_lt.mpr h'.le]
      · simp [h']
      · simp [h', h'.ne', not_lt.mpr h'.le]
    simp only [ite_eq_right hl]
    rw [← e1]
    refine k1.congr fun T => ?_
    simp only [atRow_add, atRow_smul]
    congr 2; ring

lemma steepLimit_reached (h : ∀ r ∈ rows, r.row.Legal) (hx : ∀ r ∈ rows, r.row.exact = 0) {gamma : ℝ × (Fin p → ℝ)} (hw : IsSteepWay rows gamma)
    (k : ℝ × (Fin p → ℝ)) : Tendsto (fun T : ℝ => allAdds rows (exp T, k + (-exp T) • gamma + (T, 0))) atTop (𝓝 (steepLimit rows gamma k)) := by
  classical
  unfold allAdds steepLimit
  refine tendsto_list_sum rows fun r hr => ?_
  obtain ⟨w1, w2⟩ := (explained_log (h r hr) _).mp (hw r hr)
  have hray : ∀ y : ℝ, Tendsto (fun T : ℝ => (((atRow r k - exp T * atRow r gamma) + exp T * y : ℝ) : EReal)) atTop
      (𝓝 (rayEnd (atRow r k) (y - atRow r gamma))) := by
    intro y
    refine ((ray_tendsto _ _).comp tendsto_exp_atTop).congr fun T => ?_
    simp only [Function.comp]; congr 1; ring
  have k1 := Row.steep_limit (U := atTop) (b := fun T : ℝ => exp T) (v := fun T => atRow r k - exp T * atRow r gamma) (h r hr) (hx r hr)
    tendsto_exp_atTop (hray _) (hray _) (fun hs => ray_ne_top (by linarith [w1 hs])) (fun hi => ray_ne_bot (by linarith [w2 hi]))
  have e1 := steepValue_ray r.row (atRow r k) (atRow r gamma)
  rw [← e1]
  refine k1.congr fun T => ?_
  have e2 : atRow r (T, 0) = T := by simp [atRow]
  simp only [atRow_add, atRow_smul, log_exp, e2]
  congr 2; ring

lemma way_reached (h : ∀ r ∈ rows, r.row.Legal) (hx : RuleExplains rows → ∀ r ∈ rows, r.row.exact = 0) {v : ℝ} (hv : WayLimit rows v) :
    ∃ e : ℝ → ℝ × ℝ × (Fin p → ℝ), (∀ T, 0 < (e T).1) ∧ Tendsto (fun T => allAdds rows (e T)) atTop (𝓝 v) := by
  rcases hv with ⟨kappa, k, b, hb, hw, rfl⟩ | ⟨theta, k, hw, rfl⟩ | ⟨gamma, k, hw, rfl⟩
  · exact ⟨_, fun T => hb, rareLimit_reached h hw k hb⟩
  · exact ⟨_, fun T => exp_pos _, flatLimit_reached h hw k⟩
  · exact ⟨_, fun T => exp_pos _, steepLimit_reached h (hx ⟨gamma.1, gamma.2, hw⟩) hw k⟩

lemma exact_zero {row : Row} (h : ∀ x, row.seen ≠ .failedAt x) : row.exact = 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd rfl (h x)
  | running x => rfl
  | failedBy x => rfl
  | failedBetween a c => rfl

/-- **Theorem 18 (a).** The limit of each way is a limit of the log-likelihood of regressions. -/
theorem way_is_limit (h : ∀ r ∈ rows, r.row.Legal) (hx : RuleExplains rows → ∀ r ∈ rows, ∀ x, r.row.seen ≠ .failedAt x) {v : ℝ}
    (hv : WayLimit rows v) : ∃ u : ℕ → ℝ × ℝ × (Fin p → ℝ), (∀ m, 0 < (u m).1 ∧ 0 < (u m).2.1) ∧
      Tendsto (fun m => phLogLik rows (u m).1 (u m).2.1 (u m).2.2) atTop (𝓝 v) := by
  obtain ⟨e, he, hlim⟩ := way_reached h (fun hr r hr' => exact_zero (hx hr r hr')) hv
  refine ⟨fun m => (scaleOf ((e m).1, (e m).2.1), (e m).1, (e m).2.2), fun m => ⟨scaleOf_pos (p := ((e m).1, (e m).2.1)) (he m), he m⟩, ?_⟩
  refine (hlim.comp tendsto_natCast_atTop_atTop).congr fun m => ?_
  exact (phLogLik_eq_adds h (he m)).symm

/-! ## The theorem -/

lemma allAdds_continuous (h : ∀ r ∈ rows, r.row.Legal) {e0 : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e0.1) : ContinuousAt (allAdds rows) e0 := by
  unfold allAdds
  refine tendsto_list_sum rows fun r hr => ?_
  exact Row.adds_continuous (U := 𝓝 e0) (b := fun e => e.1) (k := fun e => exp (atRow r e.2)) (h r hr) continuous_fst.continuousAt he.le (Or.inr he)
    ((continuous_exp.comp ((atRow_continuous r).comp continuous_snd)).tendsto e0) (exp_pos _)

/-- **Theorem 18 (b).** Regressions that leave every closed and bounded set of scales and shapes above 0 and of coefficients: on a part of them the log-likelihood falls to minus infinity, or it tends to
the limit of one of the three ways. -/
theorem runs_off_to_a_way (h : ∀ r ∈ rows, r.row.Legal) (hk : FullRank rows) (hx : RuleExplains rows → ∀ r ∈ rows, ∀ x, r.row.seen ≠ .failedAt x)
    {u : ℕ → ℝ × ℝ × (Fin p → ℝ)} (hu : ∀ m, 0 < (u m).1 ∧ 0 < (u m).2.1)
    (hleave : ∀ K : Set (ℝ × ℝ × (Fin p → ℝ)), IsCompact K → (∀ q ∈ K, 0 < q.1 ∧ 0 < q.2.1) → ∀ᶠ m in atTop, u m ∉ K) :
    ∃ φ : ℕ → ℕ, StrictMono φ ∧ (Tendsto (fun m => phLogLik rows (u (φ m)).1 (u (φ m)).2.1 (u (φ m)).2.2) atTop atBot ∨
      ∃ v, WayLimit rows v ∧ Tendsto (fun m => phLogLik rows (u (φ m)).1 (u (φ m)).2.1 (u (φ m)).2.2) atTop (𝓝 v)) := by
  set U : Ultrafilter ℕ := Ultrafilter.of atTop
  have hU : (U : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  set e : ℕ → ℝ × ℝ × (Fin p → ℝ) := fun m => ((u m).2.1, log ((u m).2.1 * (u m).1 ^ (-(u m).2.1)), (u m).2.2)
  have hlik : ∀ m, phLogLik rows (u m).1 (u m).2.1 (u m).2.2 = allAdds rows (e m) := fun m => phLogLik_eq_adds' h _ (hu m).1 (hu m).2
  have hno : ∀ e0 : ℝ × ℝ × (Fin p → ℝ), 0 < e0.1 → ¬Tendsto e U (𝓝 e0) := by
    intro e0 h0 hlim
    have back : Tendsto u U (𝓝 (scaleOf (e0.1, e0.2.1), e0.1, e0.2.2)) := by
      have c1 : ContinuousAt (fun e : ℝ × ℝ × (Fin p → ℝ) => scaleOf (e.1, e.2.1)) e0 :=
        ContinuousAt.comp (f := fun e : ℝ × ℝ × (Fin p → ℝ) => (e.1, e.2.1)) (g := scaleOf) (scaleOf_continuous (e0.1, e0.2.1) h0)
          (by fun_prop)
      have c2 : ContinuousAt (fun e : ℝ × ℝ × (Fin p → ℝ) => (scaleOf (e.1, e.2.1), e.1, e.2.2)) e0 := c1.prodMk (by fun_prop)
      refine (c2.tendsto.comp hlim).congr fun m => ?_
      show (scaleOf ((u m).2.1, log ((u m).2.1 * (u m).1 ^ (-(u m).2.1))), (u m).2.1, (u m).2.2) = u m
      rw [scaleOf_chart _ _ (hu m).1 (hu m).2]
    have hopen : IsOpen {q : ℝ × ℝ × (Fin p → ℝ) | 0 < q.1 ∧ 0 < q.2.1} :=
      IsOpen.inter (s := {q : ℝ × ℝ × (Fin p → ℝ) | 0 < q.1}) (t := {q : ℝ × ℝ × (Fin p → ℝ) | 0 < q.2.1})
        (isOpen_lt continuous_const continuous_fst) (isOpen_lt continuous_const (continuous_fst.comp continuous_snd))
    obtain ⟨K, hK, hmem, hsub⟩ := exists_compact_subset hopen (x := (scaleOf (e0.1, e0.2.1), e0.1, e0.2.2)) ⟨scaleOf_pos (p := (e0.1, e0.2.1)) h0, h0⟩
    have hin : ∀ᶠ m in (U : Filter ℕ), u m ∈ K := back (mem_interior_iff_mem_nhds.mp hmem)
    obtain ⟨m, h1, h2⟩ := (hin.and (hU (hleave K hK hsub))).exists
    exact h2 h1
  -- from the ultrafilter to a part of the sequence
  have part : ∀ L : EReal, Tendsto (fun m => (allAdds rows (e m) : EReal)) U (𝓝 L) → ∃ φ : ℕ → ℕ, StrictMono φ ∧
      Tendsto (fun m => (allAdds rows (e (φ m)) : EReal)) atTop (𝓝 L) := by
    intro L hL
    exact subseq_tendsto_of_neBot (hL.mapClusterPt.mono hU)
  simp only [hlik]
  rcases run_off (U := U) (e := e) h hk (fun hr r hr' => exact_zero (hx hr r hr')) (Eventually.of_forall fun m => (hu m).2) hno with hlim | ⟨v, hv, hlim⟩
  · obtain ⟨φ, h1, h2⟩ := part ⊥ (EReal.tendsto_coe_nhds_bot_iff.mpr hlim)
    exact ⟨φ, h1, Or.inl (EReal.tendsto_coe_nhds_bot_iff.mp h2)⟩
  · obtain ⟨φ, h1, h2⟩ := part v (EReal.tendsto_coe.mpr hlim)
    exact ⟨φ, h1, Or.inr ⟨v, hv, EReal.tendsto_coe.mp h2⟩⟩

/-- **Theorem 18 (c).** There is a best answer exactly if some regression is at least as high as every limit; if a rule explains every row, no row may be a failure at a known age. -/
theorem ph_best_iff_reaches_every_limit (h : ∀ r ∈ rows, r.row.Legal) (hk : FullRank rows) :
    (∃ a b g, IsPHBest rows a b g) ↔ (RuleExplains rows → ∀ r ∈ rows, ∀ x, r.row.seen ≠ .failedAt x) ∧
      ∃ a b g, 0 < a ∧ 0 < b ∧ ∀ v, WayLimit rows v → v ≤ phLogLik rows a b g := by
  constructor
  · rintro ⟨a, b, g, hbest⟩
    have hx : RuleExplains rows → ∀ r ∈ rows, ∀ x, r.row.seen ≠ .failedAt x := by
      intro hr r hr' x hs
      refine none_if_rule_windows h ⟨r, hr', ?_⟩ hr ⟨a, b, g, hbest⟩
      unfold Row.exact; rw [hs]
    refine ⟨hx, a, b, g, hbest.1, hbest.2.1, fun v hv => ?_⟩
    obtain ⟨u, hu, hlim⟩ := way_is_limit h hx hv
    exact le_of_tendsto' hlim fun m => hbest.2.2 _ _ _ (hu m).1 (hu m).2
  · rintro ⟨hx, a, b, g, ha, hb, hup⟩
    by_cases hbest : ∀ a' b' g', 0 < a' → 0 < b' → phLogLik rows a' b' g' ≤ phLogLik rows a b g
    · exact ⟨a, b, g, ha, hb, hbest⟩
    push Not at hbest
    obtain ⟨a1, b1, g1, ha1, hb1, hgt⟩ := hbest
    set e1 : ℝ × ℝ × (Fin p → ℝ) := (b1, log (b1 * a1 ^ (-b1)), g1)
    rw [phLogLik_eq_adds' h g1 ha1 hb1] at hgt
    have hgt : phLogLik rows a b g < allAdds rows e1 := hgt
    set S := {e : ℝ × ℝ × (Fin p → ℝ) | 0 < e.1 ∧ allAdds rows e1 ≤ allAdds rows e} with hS
    have hcpt : IsCompact S := by
      rw [isCompact_iff_ultrafilter_le_nhds]
      intro U hU
      have hmem : ∀ᶠ e in (U : Filter (ℝ × ℝ × (Fin p → ℝ))), 0 < e.1 ∧ allAdds rows e1 ≤ allAdds rows e := hU (mem_principal_self S)
      by_cases hlim : ∃ e0 : ℝ × ℝ × (Fin p → ℝ), 0 < e0.1 ∧ Tendsto id (U : Filter _) (𝓝 e0)
      · obtain ⟨e0, h0, hlim⟩ := hlim
        exact ⟨e0, ⟨h0, ge_of_tendsto ((allAdds_continuous h h0).tendsto.comp hlim) (hmem.mono fun e he => he.2)⟩, hlim⟩
      · push Not at hlim
        exfalso
        rcases run_off (U := U) (e := id) h hk (fun hr r hr' => exact_zero (hx hr r hr')) (hmem.mono fun e he => he.1) hlim with hl | ⟨v, hv, hl⟩
        · obtain ⟨e, h1, h2⟩ := (hmem.and (hl.eventually_lt_atBot (allAdds rows e1))).exists
          exact absurd h1.2 (not_le.mpr h2)
        · have h1 := ge_of_tendsto hl (hmem.mono fun e he => he.2)
          exact absurd (h1.trans (hup v hv)) (not_le.mpr hgt)
    obtain ⟨e, he, hmax⟩ := hcpt.exists_isMaxOn ⟨e1, hb1, le_rfl⟩ fun e he => (allAdds_continuous h he.1).continuousWithinAt
    refine ⟨scaleOf (e.1, e.2.1), e.1, e.2.2, scaleOf_pos (p := (e.1, e.2.1)) he.1, he.1, fun a' b' g' ha' hb' => ?_⟩
    rw [phLogLik_eq_adds h he.1, phLogLik_eq_adds' h g' ha' hb']
    by_cases hle : allAdds rows e1 ≤ allAdds rows (b', log (b' * a' ^ (-b')), g')
    · exact isMaxOn_iff.mp hmax _ ⟨hb', hle⟩
    · exact (not_le.mp hle).le.trans he.2

lemma finite_of_signs {W β γ : Type*} [Finite γ] (f : W → β) (g : W → γ) (P : W → Prop) (hfg : ∀ x y, g x = g y → f x = f y) :
    {F | ∃ x, P x ∧ F = f x}.Finite := by
  classical
  rcases isEmpty_or_nonempty W with hW | hW
  · refine Set.finite_empty.subset ?_
    rintro F ⟨x, -⟩; exact hW.elim x
  refine (Set.finite_range fun c : γ => f (Function.invFun g c)).subset ?_
  rintro F ⟨x, -, rfl⟩
  exact ⟨g x, hfg _ _ (Function.invFun_eq ⟨x, rfl⟩)⟩

/-- **There are finitely many smaller problems**: the ways of each kind have finitely many limits between them, as functions of `k` (and the shape). -/
theorem finitely_many_ways (rows : List (PHRow p)) :
    {F | ∃ kappa, IsRareWay rows kappa ∧ F = rareLimit rows kappa}.Finite ∧ {F | ∃ theta, IsFlatWay rows theta ∧ F = flatLimit rows theta}.Finite ∧
      {F | ∃ gamma, IsSteepWay rows gamma ∧ F = steepLimit rows gamma}.Finite := by
  classical
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  refine ⟨finite_of_signs _ (fun kappa (r : {r // r ∈ rows}) => (decide (atRow r.1 kappa = 0), decide (atRow r.1 kappa < 0))) _ fun x y hxy => ?_,
    finite_of_signs _ (fun theta (r : {r // r ∈ rows}) => (decide (atRow r.1 theta = 1), decide (atRow r.1 theta = 0), decide (0 < atRow r.1 theta))) _
      fun x y hxy => ?_,
    finite_of_signs _ (fun gamma (r : {r // r ∈ rows}) => (decide (log r.1.row.aliveAt = atRow r.1 gamma), decide (log r.1.row.endAge = atRow r.1 gamma))) _
      fun x y hxy => ?_⟩
  · funext k b
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    have := congrFun hxy ⟨r, hr⟩
    simp only [Prod.mk.injEq, decide_eq_decide] at this
    simp only [this.1, this.2]
  · funext k
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    have := congrFun hxy ⟨r, hr⟩
    simp only [Prod.mk.injEq, decide_eq_decide] at this
    simp only [this.1, this.2.1, this.2.2]
  · funext k
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    have := congrFun hxy ⟨r, hr⟩
    simp only [Prod.mk.injEq, decide_eq_decide] at this
    simp only [this.1, this.2]

/-! ## What follows for the other theorems of the page -/

/-- **Theorems 14 and 16.** With no rare way and no flat way: if no rule explains every row there is a best answer, and if some row is a failure at a known age there is one only then. -/
theorem ph_best_of_no_way (h : ∀ r ∈ rows, r.row.Legal) (hk : FullRank rows) (h1 : ¬∃ kappa, IsRareWay rows kappa) (h2 : ¬∃ theta, IsFlatWay rows theta) :
    (¬RuleExplains rows → ∃ a b g, IsPHBest rows a b g) ∧
      ((∃ r ∈ rows, ∃ x, r.row.seen = .failedAt x) → ((∃ a b g, IsPHBest rows a b g) ↔ ¬RuleExplains rows)) := by
  have key : ¬RuleExplains rows → ∃ a b g, IsPHBest rows a b g := by
    intro hr
    refine (ph_best_iff_reaches_every_limit h hk).mpr ⟨fun hr' => absurd hr' hr, 1, 1, 0, one_pos, one_pos, ?_⟩
    rintro v (⟨kappa, k, b, -, hw, -⟩ | ⟨theta, k, hw, -⟩ | ⟨gamma, k, hw, -⟩)
    · exact absurd ⟨kappa, hw⟩ h1
    · exact absurd ⟨theta, hw⟩ h2
    · exact absurd ⟨gamma.1, gamma.2, hw⟩ hr
  refine ⟨key, ?_⟩
  rintro ⟨r, hr', x, hx⟩
  exact ⟨fun hbest hr => ((ph_best_iff_reaches_every_limit h hk).mp hbest).1 hr r hr' x hx, key⟩

/-- **Corollary 9**, its first part: Theorem 17 whenever the units came, and whatever is known of them. The covariates name groups, and each group has a unit that was alive at some
age. (Whether `shapeBest` has a highest value is part of the condition here.) -/
theorem groups_best_iff_any (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows) (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) :
    (∃ a b g, IsPHBest rows a b g) ↔ ∃ b, 0 < b ∧ (∀ b', 0 < b' → shapeBest rows b' ≤ shapeBest rows b) ∧
      ∀ r ∈ rows, (∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen) ∨ 0 < middles (groupRows rows r.z) b := by
  have bdd : ∀ b, 0 < b → BddAbove (range fun q : {a : ℝ // 0 < a} × (Fin p → ℝ) => phLogLik rows q.1 b q.2) := by
    intro b hb
    refine ⟨(rows.map fun r => r.row.most b b).sum, ?_⟩
    rintro _ ⟨q, rfl⟩
    exact List.sum_le_sum fun r hr => Row.le_most (h r hr) (phScale_pos q.1.2) hb le_rfl
  constructor
  · rintro ⟨a, b, g, ha, hb, hbest⟩
    refine ⟨b, hb, fun b' hb' => ?_, (best_at_shape_iff h hN hA hb).mp ⟨a, g, ha, fun a' g' ha' => hbest a' b g' ha' hb⟩⟩
    exact (shapeBest_le fun a' g' ha' => hbest a' b' g' ha' hb').trans (le_shapeBest (bdd b hb) ha g)
  · rintro ⟨b, hb, hmax, hc⟩
    obtain ⟨a, g, ha, hbest⟩ := (best_at_shape_iff h hN hA hb).mpr hc
    refine ⟨a, b, g, ha, hb, fun a' b' g' ha' hb' => ?_⟩
    exact ((le_shapeBest (bdd b' hb') ha' g').trans (hmax b' hb')).trans (shapeBest_le hbest)

/-- A row that says something and is not a failure at a known age adds less than 0. -/
lemma Row.logLik_neg {row : Row} (h : row.Legal) (h0 : row.exact = 0) (hs : row.Says) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : row.logLik a b < 0 := by
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts h
  obtain ⟨-, hle⟩ := ends_iff h h0
  rw [Row.logLik_range h0]
  refine mul_neg_of_pos_of_neg hn (sub_neg.mpr (log_lt_log (between_pos ha hb (hl.trans hls) hstop) ?_))
  have hin : row.l < row.aliveAt ∨ row.goneBy < row.r := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => simp [Row.exact] at h0
    | running x => exact Or.inl hs
    | failedBy x => exact Or.inr hs
    | failedBetween a c => exact hs
  have start : ∀ q, between a b row.aliveAt q ≤ between a b row.l q ∧ (row.l < row.aliveAt → between a b row.aliveAt q < between a b row.l q) := by
    intro q
    have k1 : row.l < row.aliveAt → between a b row.aliveAt q < between a b row.l q := by
      intro hlt
      have := surv_lt ha hb hl hlt
      cases q with
      | top => exact this
      | coe q => exact sub_lt_sub_right this _
    refine ⟨?_, k1⟩
    rcases hls.eq_or_lt with hh | hh
    · rw [← hh]
    · exact (k1 hh).le
  have stop : between a b row.l row.goneBy ≤ between a b row.l row.r ∧ (row.goneBy < row.r → between a b row.l row.goneBy < between a b row.l row.r) := by
    have hq0 : ∀ q : ℝ, row.goneBy = q → 0 ≤ q := fun q hq => (hl.trans hls).trans (WithTop.coe_lt_coe.mp (hq ▸ hstop)).le
    have k1 : row.goneBy < row.r → between a b row.l row.goneBy < between a b row.l row.r := by
      intro hlt
      obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hlt.ne_top
      have hq0 := hq0 q hq.symm
      rw [← hq] at hlt ⊢
      generalize row.r = r at hlt
      cases r with
      | top => exact sub_lt_self _ (exp_pos _)
      | coe r => exact sub_lt_sub_left (surv_lt ha hb hq0 (WithTop.coe_lt_coe.mp hlt)) _
    refine ⟨?_, k1⟩
    rcases hle.eq_or_lt with hh | hh
    · rw [hh]
    · exact (k1 hh).le
  rcases hin with hin | hin
  · exact ((start _).2 hin).trans_le stop.1
  · exact ((start _).1).trans_lt (stop.2 hin)

/-- **Corollary 11 (a)**, the second half of Theorem 6 (a): no failure has a known age, some rule explains every row, and no row starts or ends inside its window at just the age that
the rule gives it. Then there is no best answer: the log-likelihood comes as near to 0 as one likes, and is below 0 everywhere. -/
theorem none_if_rule_loose (h : ∀ r ∈ rows, r.row.Legal) (hx : ∀ r ∈ rows, ∀ x, r.row.seen ≠ .failedAt x) (hs : ∃ r ∈ rows, r.row.Says)
    {gamma : ℝ × (Fin p → ℝ)} (hw : IsSteepWay rows gamma)
    (hloose : ∀ r ∈ rows, (r.row.StartsInside → log r.row.aliveAt ≠ atRow r gamma) ∧ (r.row.EndsInside → log r.row.endAge ≠ atRow r gamma)) :
    ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, ha, hb, hbest⟩
  have h0 : steepLimit rows gamma 0 = 0 := by
    unfold steepLimit
    refine List.sum_eq_zero fun y hy => ?_
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy
    rw [ite_eq_right fun h' => (hloose r hr).1 h'.1 h'.2, ite_eq_right fun h' => (hloose r hr).2 h'.1 h'.2, add_zero]
  obtain ⟨u, hu, hlim⟩ := way_is_limit h (fun _ => hx) (v := 0) (Or.inr (Or.inr ⟨gamma, 0, hw, h0.symm⟩))
  have k1 : 0 ≤ phLogLik rows a b g := le_of_tendsto' hlim fun m => hbest _ _ _ (hu m).1 (hu m).2
  have neg : ∀ r ∈ rows, r.row.Says → r.row.logLik (phScale a b g r.z) b < 0 := fun r hr hs =>
    Row.logLik_neg (h r hr) (exact_zero (hx r hr)) hs (phScale_pos ha) hb
  have k2 : phLogLik rows a b g < (rows.map fun _ => (0:ℝ)).sum := by
    obtain ⟨r, hr, hs⟩ := hs
    refine List.sum_lt_sum _ _ (fun r hr => ?_) ⟨r, hr, neg r hr hs⟩
    have := Row.le_most (h r hr) (phScale_pos (gamma := g) (z := r.z) (beta := b) ha) hb le_rfl
    refine this.trans (le_of_eq ?_)
    unfold Row.most; rw [exact_zero (hx r hr)]; ring
  simp only [List.map_const', List.sum_replicate, smul_zero] at k2
  linarith

end Limits

end Surpyval

#print axioms Surpyval.way_is_limit
#print axioms Surpyval.runs_off_to_a_way
#print axioms Surpyval.ph_best_iff_reaches_every_limit
#print axioms Surpyval.finitely_many_ways
#print axioms Surpyval.ph_best_of_no_way
#print axioms Surpyval.groups_best_iff_any
#print axioms Surpyval.none_if_rule_loose
