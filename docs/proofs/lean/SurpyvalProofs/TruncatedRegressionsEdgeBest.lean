import SurpyvalProofs.TruncatedRegressionsEdgeNormal

/-!
# Theorem 11 (b), and a climb

The statement of Theorem 11 of `docs/proofs/truncated_regressions.rst` for the normal law (`normal_edge_best_iff`), the checks that the laws at the edge and their slope are what the page says, and the
rest of Theorem 13 for that law.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave FirstPageClimb

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- The slope inwards from a law at the edge along `d`. -/
noncomputable def inwards (rows : ι → LineRow) (x : ι → Fin p → ℝ) (y : Fin p → ℝ) (d : (Fin p → ℝ) × ℝ) : ℝ :=
  ∑ i, (rows i).n * (expo (atRow (x i) d) (ageOf (rows i)) +
    ((x i ⬝ᵥ d.1) * meanV (rows i).l (rows i).r (x i ⬝ᵥ y, 0) + d.2 * meanSq (rows i).l (rows i).r (x i ⬝ᵥ y, 0)))

/-- It is linear: that along the edge, and `edgeRise` for the way in. -/
lemma inwards_split (y : Fin p → ℝ) (d : (Fin p → ℝ) × ℝ) : inwards rows x y d = inwards rows x y (d.1, 0) + d.2 * edgeRise rows x y := by
  simp only [inwards, edgeRise, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [atRow, expo]; ring

lemma inwards_neg (y u : Fin p → ℝ) : inwards rows x y (-u, 0) = -inwards rows x y (u, 0) := by
  simp only [inwards]
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [atRow, expo, dotProduct_neg]; ring

lemma ray_slope (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) {y : Fin p → ℝ} (hy : EdgeLaw rows x y) {d : (Fin p → ℝ) × ℝ} (hd : 0 ≤ d.2) :
    HasDerivWithinAt (fun t : ℝ => normalSum rows x ((y, 0) + t • d)) (inwards rows x y d) (Ici 0) 0 := by
  have e : (fun t : ℝ => normalSum rows x ((y, 0) + t • d)) = fun t : ℝ => ∑ i, (rows i).n *
      (expo ((x i ⬝ᵥ y, 0) + t • (x i ⬝ᵥ d.1, d.2)) (ageOf (rows i)) - logWhole (rows i).l (rows i).r ((x i ⬝ᵥ y, 0) + t • (x i ⬝ᵥ d.1, d.2))) := funext fun t => by
    rw [normalSum_exact he]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : atRow (x i) ((y, 0) + t • d) = (x i ⬝ᵥ y, 0) + t • (x i ⬝ᵥ d.1, d.2) := by simp [atRow, dotProduct_add, dotProduct_smul]
    rw [this]
  rw [e]
  refine HasDerivWithinAt.fun_sum fun i _ => HasDerivWithinAt.const_mul _ ?_
  have a : HasDerivWithinAt (fun t : ℝ => expo ((x i ⬝ᵥ y, 0) + t • (x i ⬝ᵥ d.1, d.2)) (ageOf (rows i))) (expo (atRow (x i) d) (ageOf (rows i))) (Ici 0) 0 := by
    simp only [expo_line]
    have := ((hasDerivAt_id (0 : ℝ)).mul_const (expo (x i ⬝ᵥ d.1, d.2) (ageOf (rows i)))).const_add (expo (x i ⬝ᵥ y, 0) (ageOf (rows i)))
    exact (this.congr_deriv (one_mul _)).hasDerivWithinAt
  refine (a.sub (edge_slope (legal_window (hr i)) (hy.2 i) (x i ⬝ᵥ d.1) hd)).congr_deriv ?_
  ring

lemma ray_quotient {f : ℝ → ℝ} {s : ℝ} (h : HasDerivWithinAt f s (Ici 0) 0) : Tendsto (fun t : ℝ => (f t - f 0) / t) (𝓝[>] 0) (𝓝 s) := by
  have := (hasDerivWithinAt_iff_tendsto_slope' (by simp : (0 : ℝ) ∉ Ioi 0)).1 (h.mono Ioi_subset_Ici_self)
  refine this.congr fun t => ?_
  rw [slope_def_field, sub_zero]

/-- A concave function is below its slope inwards. -/
lemma below_inwards [Nonempty ι] (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) {y : Fin p → ℝ} (hy : EdgeLaw rows x y) {θ : (Fin p → ℝ) × ℝ} (hθ : θ ∈ Goes rows x) :
    normalSum rows x θ - normalSum rows x (y, 0) ≤ inwards rows x y (θ - (y, 0)) := by
  have d0 : 0 ≤ (θ - (y, 0)).2 := by simpa using hθ.1
  refine ge_of_tendsto (ray_quotient (ray_slope hr he hy d0)) ?_
  filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with t ht
  have := (edge_strict hr he hrank).concaveOn.2 hy hθ (sub_nonneg.2 ht.2.le) ht.1.le (sub_add_cancel 1 t)
  have e : (1 - t) • ((y, 0) : (Fin p → ℝ) × ℝ) + t • θ = (y, 0) + t • (θ - (y, 0)) := by module
  rw [e] at this
  simp only [smul_eq_mul] at this
  rw [le_div_iff₀ ht.1, zero_smul, add_zero]; linarith

/-- Near a law at the edge all are laws. -/
lemma edge_near (hr : ∀ i, (rows i).Legal) {y : Fin p → ℝ} (hy : EdgeLaw rows x y) {d : (Fin p → ℝ) × ℝ} (hd : 0 ≤ d.2) : ∀ᶠ t : ℝ in 𝓝[>] 0, (y, 0) + t • d ∈ Goes rows x := by
  have each : ∀ i, ∀ᶠ t : ℝ in 𝓝[>] 0, atRow (x i) ((y, 0) + t • d) ∈ There (rows i).l (rows i).r := fun i => by
    obtain ⟨ε, hε, hi⟩ := edge_room (legal_window (hr i)) (hy.2 i)
    have c : Tendsto (fun t : ℝ => t * |x i ⬝ᵥ d.1|) (𝓝[>] 0) (𝓝 (0 * |x i ⬝ᵥ d.1|)) := ((continuous_id.mul continuous_const).tendsto 0).mono_left nhdsWithin_le_nhds
    rw [zero_mul] at c
    filter_upwards [c.eventually (ge_mem_nhds (half_pos hε)), self_mem_nhdsWithin] with t h1 h2
    have := edge_there hε hi (x i ⬝ᵥ d.1) hd (le_of_lt h2) h1
    convert this using 1
    simp [atRow, dotProduct_add, dotProduct_smul]
  filter_upwards [eventually_all.2 each, self_mem_nhdsWithin] with t h1 h2
  exact ⟨by simpa using mul_nonneg (le_of_lt h2) hd, h1⟩

/-- Along the edge the slope at the best law there is 0. -/
lemma edge_flat_at_best (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) {y : Fin p → ℝ} (hy : EdgeBest rows x y) (u : Fin p → ℝ) : inwards rows x y (u, 0) = 0 := by
  have le : ∀ u : Fin p → ℝ, inwards rows x y (u, 0) ≤ 0 := fun u => by
    refine le_of_tendsto (ray_quotient (ray_slope hr he hy.1 (d := (u, 0)) le_rfl)) ?_
    filter_upwards [edge_near hr hy.1 (d := (u, 0)) le_rfl, self_mem_nhdsWithin] with t h1 h2
    have e : ((y, 0) : (Fin p → ℝ) × ℝ) + t • (u, 0) = (y + t • u, 0) := by ext <;> simp
    rw [e] at h1
    have := hy.2 _ h1
    refine div_nonpos_of_nonpos_of_nonneg ?_ (le_of_lt h2)
    rw [e, zero_smul, add_zero]; linarith
  have a := le u
  have b := le (-u)
  rw [inwards_neg] at b
  linarith

lemma edge_usc (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) : UpperSemicontinuousOn (normalSum rows x) (Goes rows x) := fun θ _ Y hY => by
  filter_upwards [(edge_upper hr he θ fun _ => hY).filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with θ' h1 h2 using h1 h2

/-- The log-likelihood in `(k, b)` and in `(b k, b²)`. -/
lemma lawLik_natural (hr : ∀ i, (rows i).Legal) {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) : lawLik normF normDens rows x θ = normalSum rows x (toNatural θ) := by
  rw [normalSum_eq hr (show 0 < (toNatural θ).2 from pow_pos hθ 2)]
  congr 1
  simp only [ofNatural, toNatural]
  rw [sqrt_sq hθ.le, inv_smul_smul₀ hθ.ne']

lemma best_natural (hr : ∀ i, (rows i).Legal) : (∃ θ, IsBest normF normDens rows x θ) ↔
    ∃ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 ∧ ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → normalSum rows x θ' ≤ normalSum rows x θ := by
  constructor
  · rintro ⟨θ, h0, h⟩
    refine ⟨toNatural θ, pow_pos h0 2, fun θ' h' => ?_⟩
    rw [← lawLik_natural hr h0, normalSum_eq hr h']; exact h _ (sqrt_pos.2 h')
  · rintro ⟨θ, h0, h⟩
    refine ⟨ofNatural θ, sqrt_pos.2 h0, fun θ' h' => ?_⟩
    rw [← normalSum_eq hr h0, lawLik_natural hr h']; exact h _ (pow_pos h' 2)

/-- **Theorem 11 (b)** of truncated_regressions.rst. The law is the normal, each row an exact failure, in any window, and the covariates have full rank. There is a best answer exactly if (1) no mix
of the covariates is as in Theorem 6 (b), (2) no rule explains every row, and (3) either no law at the edge has a finite likelihood, or at the best of them the slope of the log-likelihood in `q` is
above 0. -/
theorem normal_edge_best_iff [Nonempty ι] (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) : (∃ θ, IsBest normF normDens rows x θ) ↔
    (¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) ∧ (¬∃ γ, RuleExplains rows x γ) ∧ ((¬∃ y, EdgeLaw rows x y) ∨ ∃ y, EdgeBest rows x y ∧ 0 < edgeRise rows x y) := by
  have hsay : ∀ i, (rows i).Says := fun i => by obtain ⟨s, hs⟩ := he i; simp [LineRow.Says, hs]
  constructor
  · intro hb
    have h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0 := fun ⟨κ, a, b⟩ => none_if_one_way normal_is_law norm_tame.strict hr hsay a b hb
    have h2 : ¬∃ γ, RuleExplains rows x γ := fun ⟨γ, hγ⟩ => (no_limit_if_rule norm_tame.toPeaked hr hγ ⟨Classical.arbitrary ι, he _⟩).2 hb
    refine ⟨h1, h2, ?_⟩
    by_cases hedge : ∃ y, EdgeLaw rows x y
    · right
      obtain ⟨y1, hy1⟩ := hedge
      obtain ⟨θb, b0, hbest⟩ := (best_natural hr).1 hb
      -- the best law at the edge
      set S := {θ | θ ∈ Goes rows x ∧ normalSum rows x (y1, 0) ≤ normalSum rows x θ} ∩ {θ : (Fin p → ℝ) × ℝ | θ.2 = 0} with hS
      have cS : IsCompact S := (edge_level_compact hr he hrank h1 h2 _).inter_right (isClosed_eq continuous_snd continuous_const)
      obtain ⟨⟨y, q⟩, ⟨⟨m1, m2⟩, m3⟩, hmax⟩ := ((edge_usc hr he).mono (show S ⊆ Goes rows x from fun θ hθ => hθ.1.1)).exists_isMaxOn (⟨(y1, 0), ⟨hy1, le_rfl⟩, rfl⟩ : S.Nonempty) cS
      obtain rfl : q = 0 := m3
      have best : EdgeBest rows x y := ⟨m1, fun y' h' => by
        rcases le_total (normalSum rows x (y1, 0)) (normalSum rows x (y', 0)) with h | h
        · exact hmax (⟨⟨h', h⟩, rfl⟩ : (y', (0 : ℝ)) ∈ S)
        · exact h.trans m2⟩
      refine ⟨y, best, ?_⟩
      by_contra hn
      have hn := not_lt.1 hn
      have k := below_inwards hr he hrank m1 (pos_goes b0)
      rw [inwards_split, edge_flat_at_best hr he best, zero_add] at k
      have k2 : (θb - (y, 0)).2 * edgeRise rows x y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by simpa using b0.le) hn
      -- half way in it would be higher
      have ne : ((y, 0) : (Fin p → ℝ) × ℝ) ≠ θb := fun e => by rw [← e] at b0; exact lt_irrefl _ b0
      have mid := (edge_strict hr he hrank).2 m1 (pos_goes b0) ne (one_half_pos (α := ℝ)) one_half_pos (by norm_num)
      have up := hbest ((1 / 2 : ℝ) • (y, 0) + (1 / 2 : ℝ) • θb) (by simpa using b0)
      simp only [smul_eq_mul] at mid
      linarith
    · exact Or.inl hedge
  · rintro ⟨h1, h2, h3⟩
    rw [best_natural hr]
    have w1 : ((0, 1) : (Fin p → ℝ) × ℝ) ∈ Goes rows x := pos_goes one_pos
    set S := {θ | θ ∈ Goes rows x ∧ normalSum rows x (0, 1) ≤ normalSum rows x θ} with hS
    obtain ⟨θm, ⟨m1, m2⟩, hmax⟩ := ((edge_usc hr he).mono (show S ⊆ Goes rows x from fun θ hθ => hθ.1)).exists_isMaxOn (⟨(0, 1), w1, le_rfl⟩ : S.Nonempty) (edge_level_compact hr he hrank h1 h2 _)
    have top : ∀ θ ∈ Goes rows x, normalSum rows x θ ≤ normalSum rows x θm := fun θ hθ => by
      rcases le_total (normalSum rows x (0, 1)) (normalSum rows x θ) with h | h
      · exact hmax (⟨hθ, h⟩ : θ ∈ S)
      · exact h.trans m2
    rcases m1.1.eq_or_lt with e | e
    · exfalso
      have em : θm = (θm.1, 0) := Prod.ext rfl e.symm
      have law : EdgeLaw rows x θm.1 := by unfold EdgeLaw; rw [← em]; exact m1
      rcases h3 with h3 | ⟨y, hy, rise⟩
      · exact h3 ⟨_, law⟩
      · have ge : normalSum rows x θm ≤ normalSum rows x (y, 0) := by rw [em]; exact hy.2 _ law
        have s := ray_quotient (ray_slope hr he hy.1 (d := (0, 1)) zero_le_one)
        rw [inwards_split, edge_flat_at_best hr he hy, zero_add, one_mul] at s
        obtain ⟨t, a, b, c⟩ := ((s.eventually (lt_mem_nhds rise)).and ((edge_near hr hy.1 (d := (0, 1)) zero_le_one).and self_mem_nhdsWithin)).exists
        have c : 0 < t := c
        have := top _ b
        rw [zero_smul, add_zero, lt_div_iff₀ c, zero_mul] at a
        linarith
    · exact ⟨θm, e, fun θ' h' => top θ' (pos_goes h')⟩

/-- **A check of the laws at the edge**: `normalSum` there is the limit of the log-likelihood as `q → 0`; it is minus infinity where the law has no finite integral in some window. -/
theorem edge_is_the_limit (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (y : Fin p → ℝ) :
    (EdgeLaw rows x y → Tendsto (fun q : ℝ => normalSum rows x (y, q)) (𝓝[>] 0) (𝓝 (normalSum rows x (y, 0)))) ∧
      (¬EdgeLaw rows x y → Tendsto (fun q : ℝ => normalSum rows x (y, q)) (𝓝[>] 0) atBot) := by
  have e : ∀ q : ℝ, ((y, 0) : (Fin p → ℝ) × ℝ) + q • (0, 1) = (y, q) := fun q => by ext <;> simp
  constructor
  · intro hy
    have := (ray_slope hr he hy (d := (0, 1)) zero_le_one).continuousWithinAt.tendsto
    simp only [e] at this
    exact this.mono_left (nhdsWithin_mono _ Ioi_subset_Ici_self)
  · intro hy
    refine tendsto_atBot.2 fun Y => ?_
    have hn : ¬∀ i, atRow (x i) (y, 0) ∈ There (rows i).l (rows i).r := fun h => hy ⟨le_rfl, h⟩
    have c : Tendsto (fun q : ℝ => ((y, q) : (Fin p → ℝ) × ℝ)) (𝓝[>] 0) (𝓝 (y, 0)) := ((by fun_prop : Continuous fun q : ℝ => ((y, q) : (Fin p → ℝ) × ℝ)).tendsto 0).mono_left nhdsWithin_le_nhds
    filter_upwards [c.eventually (edge_upper hr he (y, 0) (Y := Y) fun h => absurd h hn), self_mem_nhdsWithin] with q h1 h2
    exact (h1 (pos_goes h2)).le

/-- **A check of `edgeRise`**: it is the slope of the log-likelihood in `q` at a law at the edge. -/
theorem edgeRise_is_the_slope (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) {y : Fin p → ℝ} (hy : EdgeLaw rows x y) :
    HasDerivWithinAt (fun q : ℝ => normalSum rows x (y, q)) (edgeRise rows x y) (Ici 0) 0 := by
  have e : ∀ q : ℝ, ((y, 0) : (Fin p → ℝ) × ℝ) + q • (0, 1) = (y, q) := fun q => by ext <;> simp
  have := ray_slope hr he hy (d := (0, 1)) zero_le_one
  simp only [e] at this
  refine this.congr_deriv ?_
  rw [inwards_split]
  have : inwards rows x y (0, 0) = 0 := by simp [inwards, atRow, expo]
  rw [this]; simp

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {V : Set E} {T : E → (Fin p → ℝ) × ℝ} {T' : (Fin p → ℝ) × ℝ → E}

/-- **Theorem 13** under Theorem 11 (b): with 1 and 2 of that theorem a climb goes to the best answer from any start that is better than every law at the edge; so from any start if there is no such
law. -/
theorem normal_climb_arrives [Nonempty ι] (hr : ∀ i, (rows i).Legal) (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0)
    (h2 : ¬∃ γ, RuleExplains rows x γ) (hT : RegressionParameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {y : ℕ → E}
    (hy : IsClimb V (fun y => lawLik normF normDens rows x (T y)) lo hi P y) (h0 : y 0 ∈ V)
    (hstart : ∀ e, EdgeLaw rows x e → normalSum rows x (e, 0) < lawLik normF normDens rows x (T (y 0))) :
    ∃ θ, IsBest normF normDens rows x θ ∧ (∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik normF normDens rows x θ' < lawLik normF normDens rows x θ) ∧ Tendsto y atTop (𝓝 (T' θ)) := by
  refine climb_arrives normal_is_law norm_smooth hr hT (fun θ hθ hz => one_peak_normal hr he hrank hθ (Or.inl hz)) hlo hy h0 ?_
  set c := lawLik normF normDens rows x (T (y 0)) with hc
  have K := edge_level_compact hr he hrank h1 h2 c
  have pos : ∀ θ ∈ {θ | θ ∈ Goes rows x ∧ c ≤ normalSum rows x θ}, 0 < θ.2 := fun θ hθ => by
    refine lt_of_le_of_ne hθ.1.1 fun e => ?_
    have em : θ = (θ.1, 0) := Prod.ext rfl e.symm
    have law : EdgeLaw rows x θ.1 := by unfold EdgeLaw; rw [← em]; exact hθ.1
    have := hstart _ law
    rw [← em] at this
    exact absurd hθ.2 (not_le.2 this)
  have im : {θ : (Fin p → ℝ) × ℝ | 0 < θ.2 ∧ c ≤ lawLik normF normDens rows x θ} = ofNatural '' {θ | θ ∈ Goes rows x ∧ c ≤ normalSum rows x θ} := by
    ext θ
    constructor
    · rintro ⟨a, b⟩
      refine ⟨toNatural θ, ⟨pos_goes (pow_pos a 2), by rw [← lawLik_natural hr a]; exact b⟩, ?_⟩
      simp only [ofNatural, toNatural]
      rw [sqrt_sq (le_of_lt a), inv_smul_smul₀ (ne_of_gt a)]
    · rintro ⟨q, hq, rfl⟩
      exact ⟨sqrt_pos.2 (pos q hq), by rw [← normalSum_eq hr (pos q hq)]; exact hq.2⟩
  rw [im]
  refine K.image_of_continuousOn fun θ hθ => ContinuousAt.continuousWithinAt ?_
  have h0 := pos θ hθ
  have d : ContinuousAt (fun θ : (Fin p → ℝ) × ℝ => √θ.2) θ := continuousAt_snd.sqrt
  unfold ofNatural; exact ((d.inv₀ (sqrt_pos.2 h0).ne').smul continuousAt_fst).prodMk d

end rows

#print axioms normal_edge_best_iff
#print axioms edge_is_the_limit
#print axioms edgeRise_is_the_slope
#print axioms normal_climb_arrives

end Surpyval.TruncatedRegressions
