import SurpyvalProofs.TruncatedRegressionsRule
import SurpyvalProofs.TruncatedRegressionsCorners

/-!
# The corners are enough: the smallest value's law

Lemma 21 of `docs/proofs/truncated_regressions.rst` for the rare, the flat and the steep ways of a Weibull regression. The equalities of a way are: for a rare way the rows with the number 0; for a flat way those with 1 if the unit was watched
from the start and 0 if it came late, where the rows of units watched from the start and only found failed in a window with an end are left out (`Row.LeftOut`), as they add 0 whatever the way is; for a rule the ends that it has to respect and
that are at just the age that it gives.

* `rare_corners_enough`, `flat_corners_enough`, `steep_corners_enough`: a bound on the limits of the corners is a bound on those of all ways of the kind.
* `rare_corner_vectors`, `flat_corner_vectors`, `steep_corner_vectors`: how many independent equalities a corner has, and that it is given by them.
-/

open Real Set Filter Topology Matrix Module

namespace Surpyval

variable {p : ℕ} {rows : List (PHRow p)}

/-- The rows' numbers, as linear maps of the constant and the coefficients. -/
noncomputable def rowDual (rows : List (PHRow p)) (r : {r // r ∈ rows}) : Dual ℝ (ℝ × (Fin p → ℝ)) := atRowL r.1

lemma rowDual_apply (r : {r // r ∈ rows}) (k : ℝ × (Fin p → ℝ)) : rowDual rows r k = atRow r.1 k := rfl

lemma rank_of_rows (hk : FullRank rows) {d : ℝ × (Fin p → ℝ)} (h : ∀ r ∈ rows, r.row.Says → atRow r d = 0) : d = 0 := by
  have := hk d.1 d.2 h
  exact Prod.ext this.1 this.2

lemma space_dim : finrank ℝ (ℝ × (Fin p → ℝ)) = p + 1 := by rw [Module.finrank_prod, finrank_self, finrank_fin_fun, add_comm]

/-! ## Rare ways -/

/-- A corner of the rare ways. -/
def IsRareCorner (rows : List (PHRow p)) (kappa : ℝ × (Fin p → ℝ)) : Prop := IsCorner (rowDual rows) 0 {kappa | IsRareWay rows kappa} kappa

lemma rare_closed : ∀ u ∈ {kappa | IsRareWay rows kappa}, ∀ u1, Nearer (rowDual rows) 0 u u1 → (∃ j, rowDual rows j u1 ≠ 0) → u1 ∈ {kappa | IsRareWay rows kappa} := by
  rintro u ⟨h1, h2, -⟩ u1 near ⟨⟨r0, m0⟩, h3⟩
  have near : ∀ r ∈ rows, atRow r u1 = 0 ∨ 0 < atRow r u * atRow r u1 := fun r hr => by simpa [rowDual_apply] using near ⟨r, hr⟩
  refine ⟨fun r hr hs => ?_, fun r hr ho => ?_, r0, m0, h3⟩
  · rcases near r hr with h | h
    · exact h.le
    · by_contra hn; have := mul_nonpos_of_nonpos_of_nonneg (h1 r hr hs) (not_le.1 hn).le; linarith
  · rcases near r hr with h | h
    · exact h.ge
    · by_contra hn; have := mul_nonpos_of_nonneg_of_nonpos (h2 r hr ho) (not_le.1 hn).le; linarith

/-- **Lemma 21** of truncated_regressions.rst, the rare ways: a bound on the limits of the corners, at one shape, is one on the limits of all rare ways. -/
theorem rare_corners_enough (h : ∀ r ∈ rows, r.row.Legal) {b c : ℝ} (hb : 0 < b) (hc : ∀ kappa, IsRareCorner rows kappa → ∀ k, rareLimit rows kappa k b ≤ c) {kappa : ℝ × (Fin p → ℝ)} (hw : IsRareWay rows kappa)
    (k : ℝ × (Fin p → ℝ)) : rareLimit rows kappa k b ≤ c := by
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  refine corners_enough (a := rowDual rows) (t := 0) (W := {kappa | IsRareWay rows kappa}) (N := fun u1 => ∃ j, rowDual rows j u1 ≠ 0) rare_closed
    (fun u hu v hv hm s _ s1 => cone_between (by obtain ⟨-, -, r, hr, h⟩ := hv; exact ⟨⟨r, hr⟩, h⟩) hm s1) (fun kappa k => rareLimit rows kappa k b) (fun u hu u1 hu1 near c hc k => ?_) hc hw k
  have near : ∀ r ∈ rows, atRow r u1 = 0 ∨ 0 < atRow r u * atRow r u1 := fun r hr => by simpa [rowDual_apply] using near ⟨r, hr⟩
  -- the limits of `u1` along `u`
  have lim : Tendsto (fun T : ℝ => rareLimit rows u1 (k + T • u) b) atTop (𝓝 (rareLimit rows u k b)) := by
    unfold rareLimit
    refine tendsto_list_sum rows fun r hr => ?_
    rcases near r hr with h0 | h0
    · simp only [ite_eq_left h0]
      have k1 := Row.middle_limit (U := atTop) (b := fun _ : ℝ => b) (w := fun T => atRow r k + T * atRow r u) (h r hr) tendsto_const_nhds
        (Eventually.of_forall fun _ => hb) hb.le (Or.inr hb) (ray_tendsto _ _) (fun hs => ray_ne_top (hu.1 r hr hs)) (fun ho => ray_ne_bot (hu.2.1 r hr ho))
      have e1 : r.row.middleValue b (rayEnd (atRow r k) (atRow r u)) = if atRow r u = 0 then r.row.adds b (exp (atRow r k)) else if atRow r u < 0 then r.row.rare b else 0 := by
        unfold Row.middleValue rayEnd
        rcases lt_trichotomy (atRow r u) 0 with h' | h' | h'
        · simp [h', h'.ne, not_lt.mpr h'.le]
        · simp [h']
        · simp [h', h'.ne', not_lt.mpr h'.le]
      rw [← e1]
      refine k1.congr fun T => ?_
      simp only [atRow_add, atRow_smul]
    · have n1 : atRow r u1 ≠ 0 := fun h => by rw [h, mul_zero] at h0; exact lt_irrefl _ h0
      have n0 : atRow r u ≠ 0 := fun h => by rw [h, zero_mul] at h0; exact lt_irrefl _ h0
      simp only [ite_eq_right n1, ite_eq_right n0]
      have : atRow r u1 < 0 ↔ atRow r u < 0 := by
        rcases mul_pos_iff.1 h0 with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · exact ⟨fun h => absurd h (not_lt.2 h2.le), fun h => absurd h (not_lt.2 h1.le)⟩
        · exact ⟨fun _ => h1, fun _ => h2⟩
      simp only [this]; exact tendsto_const_nhds
  exact le_of_tendsto' lim fun T => hc _

/-- **Lemma 21** of truncated_regressions.rst: a corner of the rare ways has one independent covariate vector (with the 1) among its equalities less than there are coefficients, and is given by them but for its length and sign. -/
theorem rare_corner_vectors (hk : FullRank rows) {kappa : ℝ × (Fin p → ℝ)} (hu : IsRareCorner rows kappa) :
    (∀ v, (∀ r ∈ rows, atRow r kappa = 0 → atRow r v = 0) → ∃ c : ℝ, v = c • kappa) ∧ finrank ℝ (Submodule.span ℝ (rowDual rows '' {r | atRow r.1 kappa = 0})) = p := by
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  obtain ⟨h1, h2⟩ := corner_vectors_cone (a := rowDual rows) rare_closed (fun u hu => by obtain ⟨-, -, r, hr, h⟩ := hu; exact ⟨⟨r, hr⟩, h⟩) (fun d hd => rank_of_rows hk fun r hr _ => hd ⟨r, hr⟩) hu
  refine ⟨fun v hv => h1 v fun r hr => hv r.1 r.2 hr, ?_⟩
  rw [space_dim] at h2
  exact Nat.succ_injective h2

/-! ## Flat ways -/

/-- A unit watched from the start and only found failed, in a window with an end. -/
def Row.LeftOut (row : Row) : Prop := row.l = 0 ∧ ¬row.StartsInside ∧ row.r ≠ ⊤

noncomputable def flatDual (rows : List (PHRow p)) (r : {r // r ∈ rows ∧ ¬r.row.LeftOut}) : Dual ℝ (ℝ × (Fin p → ℝ)) := atRowL r.1
/-- 1 for a unit watched from the start, and 0 for one that came late. -/
noncomputable def flatMark (rows : List (PHRow p)) (r : {r // r ∈ rows ∧ ¬r.row.LeftOut}) : ℝ := if r.1.row.l = 0 then 1 else 0

/-- A corner of the flat ways. -/
def IsFlatCorner (rows : List (PHRow p)) (theta : ℝ × (Fin p → ℝ)) : Prop := IsCorner (flatDual rows) (flatMark rows) {theta | IsFlatWay rows theta} theta

lemma same_side {x y t : ℝ} (h : y = t ∨ 0 < (x - t) * (y - t)) : (x ≤ t → y ≤ t) ∧ (t ≤ x → t ≤ y) := by
  rcases h with h | h
  · exact ⟨fun _ => h.le, fun _ => h.ge⟩
  · rcases mul_pos_iff.1 h with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact ⟨fun h => by linarith, fun _ => by linarith⟩
    · exact ⟨fun _ => by linarith, fun h => by linarith⟩

lemma flat_near {u u1 : ℝ × (Fin p → ℝ)} (near : Nearer (flatDual rows) (flatMark rows) u u1) {r : PHRow p} (hr : r ∈ rows) (ho : ¬r.row.LeftOut) :
    (r.row.l = 0 → atRow r u1 = 1 ∨ 0 < (atRow r u - 1) * (atRow r u1 - 1)) ∧ (r.row.l ≠ 0 → atRow r u1 = 0 ∨ 0 < (atRow r u - 0) * (atRow r u1 - 0)) := by
  have k : atRow r u1 = (if r.row.l = 0 then 1 else 0) ∨ 0 < (atRow r u - (if r.row.l = 0 then 1 else 0)) * (atRow r u1 - (if r.row.l = 0 then 1 else 0)) := near ⟨r, hr, ho⟩
  exact ⟨fun h => by simpa only [ite_eq_left h] using k, fun h => by simpa only [ite_eq_right h] using k⟩

lemma flat_closed : ∀ u ∈ {theta | IsFlatWay rows theta}, ∀ u1, Nearer (flatDual rows) (flatMark rows) u u1 → u1 ∈ {theta | IsFlatWay rows theta} := by
  intro u hu u1 near r hr
  obtain ⟨w1, w2, w3, w4⟩ := hu r hr
  by_cases ho : r.row.LeftOut
  · obtain ⟨o1, o2, o3⟩ := ho
    exact ⟨fun hs => absurd hs o2, fun hs => absurd hs o2, fun he => absurd he.2 o3, fun he => absurd he.2 o3⟩
  · obtain ⟨n1, n2⟩ := flat_near near hr ho
    refine ⟨fun hs hl => ⟨(w1 hs hl).1, (same_side (n1 hl)).2 (w1 hs hl).2⟩, fun hs hl => (same_side (n2 hl.ne')).2 (w2 hs hl), fun he hl hs => (same_side (n1 hl)).1 (w3 he hl hs), fun he hm => ?_⟩
    by_cases hl : r.row.l = 0
    · rcases hm with hm | hm
      · exact absurd hl hm.ne'
      · have := (w1 hm hl).2; have := w4 he (Or.inr hm); linarith
    · exact (same_side (n2 hl)).1 (w4 he hm)

/-- At the shape 0, with late entry, what the row adds has a limit (`Row.middle_limit` with the shape held at 0). -/
lemma Row.limit_at_zero {row : Row} (h : row.Legal) (hl : 0 < row.l) {w : ℝ → ℝ} {L : EReal} (hw : Tendsto (fun t => (w t : EReal)) atTop (𝓝 L)) (h1 : row.StartsInside → L ≠ ⊤) (h2 : row.EndsOpen → L ≠ ⊥) :
    Tendsto (fun t => row.adds 0 (exp (w t))) atTop (𝓝 (row.middleValue 0 L)) := by
  obtain ⟨b, hb⟩ : ∃ b : ℝ → ℝ, ∀ t, 0 < b t ∧ |b t| < exp (-t) ∧ |row.adds (b t) (exp (w t)) - row.adds 0 (exp (w t))| < exp (-t) := by
    have : ∀ t : ℝ, ∃ b, 0 < b ∧ |b| < exp (-t) ∧ |row.adds b (exp (w t)) - row.adds 0 (exp (w t))| < exp (-t) := fun t => by
      have k := Row.adds_continuous (U := 𝓝 (0 : ℝ)) (b := id) (k := fun _ => exp (w t)) h tendsto_id le_rfl (Or.inl hl) tendsto_const_nhds (exp_pos _)
      have k1 := (Metric.tendsto_nhds.1 k _ (exp_pos (-t))).filter_mono (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
      have k2 := (Metric.tendsto_nhds.1 (tendsto_id (α := ℝ) (x := 𝓝 0)) _ (exp_pos (-t))).filter_mono (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
      obtain ⟨b, ⟨k1, k2⟩, k3⟩ := ((k1.and k2).and self_mem_nhdsWithin).exists
      exact ⟨b, k3, by simpa [Real.dist_eq] using k2, k1⟩
    choose b hb using this
    exact ⟨b, hb⟩
  have z : Tendsto (fun t : ℝ => exp (-t)) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero
  have k := Row.middle_limit (U := atTop) (b := b) (w := w) h (squeeze_zero_norm (fun t => (Real.norm_eq_abs _).trans_le (hb t).2.1.le) z) (Eventually.of_forall fun t => (hb t).1) le_rfl (Or.inl hl) hw h1 h2
  have k2 : Tendsto (fun t => row.adds (b t) (exp (w t)) - row.adds 0 (exp (w t))) atTop (𝓝 0) := squeeze_zero_norm (fun t => (Real.norm_eq_abs _).trans_le (hb t).2.2.le) z
  have := k.sub k2
  rw [sub_zero] at this
  exact this.congr fun t => by ring

/-- What a unit watched from the start adds goes to 0 where its number runs off to the side that is allowed. -/
lemma atStart_vanishes (row : Row) (m : ℝ) {d : ℝ} (h1 : row.StartsInside → d < 0) (h2 : row.EndsOpen → ¬row.StartsInside → 0 < d) : Tendsto (fun T : ℝ => row.atStart (exp (m + T * d))) atTop (𝓝 0) := by
  classical
  unfold Row.atStart
  by_cases hs : row.StartsInside
  · simp only [ite_eq_left hs]
    have k := (tendsto_exp_atBot.comp (tendsto_atBot_add_const_left atTop m (tendsto_id.atTop_mul_const_of_neg (h1 hs)))).const_mul (-row.n)
    rw [mul_zero] at k
    exact k.congr fun T => by simp only [Function.comp, id]; ring
  · by_cases ho : row.EndsOpen
    · simp only [ite_eq_right hs, ite_eq_left ho]
      have k := (logFail_atTop (tendsto_exp_atTop.comp (tendsto_atTop_add_const_left atTop m (tendsto_id.atTop_mul_const (h2 ho hs))))).const_mul row.n
      rw [mul_zero] at k
      exact k
    · simp only [ite_eq_right hs, ite_eq_right ho]; exact tendsto_const_nhds

/-- **Lemma 21** of truncated_regressions.rst, the flat ways: a bound on the limits of the corners is one on the limits of all flat ways. -/
theorem flat_corners_enough (h : ∀ r ∈ rows, r.row.Legal) {c : ℝ} (hc : ∀ theta, IsFlatCorner rows theta → ∀ k, flatLimit rows theta k ≤ c) {theta : ℝ × (Fin p → ℝ)} (hw : IsFlatWay rows theta) (k : ℝ × (Fin p → ℝ)) :
    flatLimit rows theta k ≤ c := by
  have : Finite {r // r ∈ rows ∧ ¬r.row.LeftOut} := (Set.Finite.subset (t := {r | r ∈ rows ∧ ¬r.row.LeftOut}) (List.finite_toSet rows) fun r hr => hr.1).to_subtype
  refine corners_enough (a := flatDual rows) (t := flatMark rows) (W := {theta | IsFlatWay rows theta}) (N := fun _ => True) (fun u hu u1 near _ => flat_closed u hu u1 near) (fun _ _ _ _ _ _ _ _ => trivial)
    (fun theta k => flatLimit rows theta k) (fun u hu u1 hu1 near c hc k => ?_) hc hw k
  have lim : Tendsto (fun T : ℝ => flatLimit rows u1 (k + T • (u1 - u))) atTop (𝓝 (flatLimit rows u k)) := by
    unfold flatLimit
    refine tendsto_list_sum rows fun r hr => ?_
    obtain ⟨w1, w2, w3, w4⟩ := hu r hr
    have e : ∀ T : ℝ, atRow r (k + T • (u1 - u)) = atRow r k + T * (atRow r u1 - atRow r u) := fun T => by
      rw [atRow_add, atRow_smul, sub_eq_add_neg, atRow_add, ← neg_one_smul ℝ u, atRow_smul]; ring
    simp only [e]
    by_cases hl : r.row.l = 0
    · simp only [ite_eq_left hl]
      by_cases ho : r.row.LeftOut
      · have z : ∀ H, r.row.atStart H = 0 := fun H => by
          classical
          unfold Row.atStart; rw [ite_eq_right ho.2.1, ite_eq_right fun h => ho.2.2 h.2]
        simp only [z, ite_self]; exact tendsto_const_nhds
      · rcases (flat_near near hr ho).1 hl with h0 | h0
        · simp only [ite_eq_left h0]
          by_cases h1 : atRow r u = 1
          · rw [ite_eq_left h1, h0, h1]; simp only [sub_self, mul_zero, add_zero]; exact tendsto_const_nhds
          · rw [ite_eq_right h1, h0]
            exact atStart_vanishes _ _ (fun hs => by have := lt_of_le_of_ne (w1 hs hl).2 (Ne.symm h1); linarith) fun he hs => by have := lt_of_le_of_ne (w3 he hl hs) h1; linarith
        · have n1 : atRow r u1 ≠ 1 := fun h => by rw [h, sub_self, mul_zero] at h0; exact lt_irrefl _ h0
          have n0 : atRow r u ≠ 1 := fun h => by rw [h, sub_self, zero_mul] at h0; exact lt_irrefl _ h0
          simp only [ite_eq_right n1, ite_eq_right n0]; exact tendsto_const_nhds
    · have hl' : 0 < r.row.l := lt_of_le_of_ne (h r hr).2.1 (Ne.symm hl)
      simp only [ite_eq_right hl]
      rcases (flat_near near hr fun h => hl h.1).2 hl with h0 | h0
      · simp only [h0, zero_sub]
        have k1 := Row.limit_at_zero (w := fun T => atRow r k + T * -atRow r u) (h r hr) hl' (ray_tendsto _ _) (fun hs => ray_ne_top (by linarith [w2 hs hl'])) (fun ho => ray_ne_bot (by linarith [w4 ho (Or.inl hl')]))
        have e1 : r.row.middleValue 0 (rayEnd (atRow r k) (-atRow r u)) = if atRow r u = 0 then r.row.adds 0 (exp (atRow r k)) else if 0 < atRow r u then r.row.rare 0 else 0 := by
          unfold Row.middleValue rayEnd
          rcases lt_trichotomy (atRow r u) 0 with h' | h' | h'
          · simp [h', h'.ne, not_lt.mpr h'.le]
          · simp [h']
          · simp [h', h'.ne', not_lt.mpr h'.le]
        rw [← e1]; exact k1
      · rw [sub_zero, sub_zero] at h0
        have n1 : atRow r u1 ≠ 0 := fun h => by rw [h, mul_zero] at h0; exact lt_irrefl _ h0
        have n0 : atRow r u ≠ 0 := fun h => by rw [h, zero_mul] at h0; exact lt_irrefl _ h0
        simp only [ite_eq_right n1, ite_eq_right n0]
        have : 0 < atRow r u1 ↔ 0 < atRow r u := by
          rcases mul_pos_iff.1 h0 with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact ⟨fun _ => h1, fun _ => h2⟩
          · exact ⟨fun h => absurd h (not_lt.2 h2.le), fun h => absurd h (not_lt.2 h1.le)⟩
        simp only [this]; exact tendsto_const_nhds
  exact le_of_tendsto' lim fun T => hc _

/-- **Lemma 21** of truncated_regressions.rst: if the covariates of the rows that are not left out have full rank, a corner of the flat ways has as many independent covariate vectors among its equalities as there are coefficients, and is given
by them. -/
theorem flat_corner_vectors (hk : ∀ d, (∀ r ∈ rows, ¬r.row.LeftOut → atRow r d = 0) → d = 0) {theta : ℝ × (Fin p → ℝ)} (hu : IsFlatCorner rows theta) :
    (∀ v, (∀ r ∈ rows, ¬r.row.LeftOut → atRow r theta = (if r.row.l = 0 then 1 else 0) → atRow r v = if r.row.l = 0 then 1 else 0) → v = theta) ∧
      finrank ℝ (Submodule.span ℝ (flatDual rows '' {r | atRow r.1 theta = if r.1.row.l = 0 then 1 else 0})) = p + 1 := by
  have : Finite {r // r ∈ rows ∧ ¬r.row.LeftOut} := (Set.Finite.subset (t := {r | r ∈ rows ∧ ¬r.row.LeftOut}) (List.finite_toSet rows) fun r hr => hr.1).to_subtype
  obtain ⟨h1, h2⟩ := corner_vectors (a := flatDual rows) flat_closed (fun d hd => hk d fun r hr ho => hd ⟨r, hr, ho⟩) hu
  rw [space_dim] at h2
  exact ⟨fun v hv => h1 v fun r hr => hv r.1 r.2.1 r.2.2 hr, h2⟩

/-! ## Steep ways -/

/-- The ends that a rule has to respect: `false` for the start of what is known, `true` for its end. -/
def EndOf (rows : List (PHRow p)) : Type _ := {q : {r // r ∈ rows} × Bool // if q.2 then q.1.1.row.EndsInside else q.1.1.row.StartsInside}

noncomputable def endDual (rows : List (PHRow p)) (q : EndOf rows) : Dual ℝ (ℝ × (Fin p → ℝ)) := atRowL q.1.1.1
/-- The log of the age of the end. -/
noncomputable def endMark (rows : List (PHRow p)) (q : EndOf rows) : ℝ := log (if q.1.2 then q.1.1.1.row.endAge else q.1.1.1.row.aliveAt)

/-- A corner of the rules. -/
def IsSteepCorner (rows : List (PHRow p)) (gamma : ℝ × (Fin p → ℝ)) : Prop := IsCorner (endDual rows) (endMark rows) {gamma | IsSteepWay rows gamma} gamma

lemma end_near {u u1 : ℝ × (Fin p → ℝ)} (near : Nearer (endDual rows) (endMark rows) u u1) {r : PHRow p} (hr : r ∈ rows) :
    (r.row.StartsInside → atRow r u1 = log r.row.aliveAt ∨ 0 < (atRow r u - log r.row.aliveAt) * (atRow r u1 - log r.row.aliveAt)) ∧
      (r.row.EndsInside → atRow r u1 = log r.row.endAge ∨ 0 < (atRow r u - log r.row.endAge) * (atRow r u1 - log r.row.endAge)) :=
  ⟨fun hs => near ⟨(⟨r, hr⟩, false), hs⟩, fun hs => near ⟨(⟨r, hr⟩, true), hs⟩⟩

lemma steep_closed (h : ∀ r ∈ rows, r.row.Legal) : ∀ u ∈ {gamma | IsSteepWay rows gamma}, ∀ u1, Nearer (endDual rows) (endMark rows) u u1 → u1 ∈ {gamma | IsSteepWay rows gamma} := by
  intro u hu u1 near r hr
  obtain ⟨w1, w2⟩ := (explained_log (h r hr) _).1 (hu r hr)
  obtain ⟨n1, n2⟩ := end_near near hr
  exact (explained_log (h r hr) _).2 ⟨fun hs => (same_side (n1 hs)).2 (w1 hs), fun hs => (same_side (n2 hs)).1 (w2 hs)⟩

/-- **Lemma 21** of truncated_regressions.rst, the steep ways: a bound on the limits of the corners is one on the limits of all rules. -/
theorem steep_corners_enough (h : ∀ r ∈ rows, r.row.Legal) {c : ℝ} (hc : ∀ gamma, IsSteepCorner rows gamma → ∀ k, steepLimit rows gamma k ≤ c) {gamma : ℝ × (Fin p → ℝ)} (hw : IsSteepWay rows gamma) (k : ℝ × (Fin p → ℝ)) :
    steepLimit rows gamma k ≤ c := by
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  have : Finite (EndOf rows) := Subtype.finite
  refine corners_enough (a := endDual rows) (t := endMark rows) (W := {gamma | IsSteepWay rows gamma}) (N := fun _ => True) (fun u hu u1 near _ => steep_closed h u hu u1 near) (fun _ _ _ _ _ _ _ _ => trivial)
    (fun gamma k => steepLimit rows gamma k) (fun u hu u1 hu1 near c hc k => ?_) hc hw k
  have lim : Tendsto (fun T : ℝ => steepLimit rows u1 (k + T • (u1 - u))) atTop (𝓝 (steepLimit rows u k)) := by
    simp only [steepLimit_eq]
    refine tendsto_list_sum rows fun r hr => ?_
    obtain ⟨w1, w2⟩ := (explained_log (h r hr) _).1 (hu r hr)
    obtain ⟨n1, n2⟩ := end_near near hr
    have e : ∀ T : ℝ, atRow r (k + T • (u1 - u)) = atRow r k + T * (atRow r u1 - atRow r u) := fun T => by
      rw [atRow_add, atRow_smul, sub_eq_add_neg, atRow_add, ← neg_one_smul ℝ u, atRow_smul]; ring
    simp only [e]
    unfold Row.ruleTerm
    refine Tendsto.add ?_ ?_
    · by_cases hs : r.row.StartsInside
      swap
      · simp only [hs, false_and, ite_false]; exact tendsto_const_nhds
      simp only [hs, true_and]
      rcases n1 hs with h0 | h0
      · simp only [ite_eq_left h0.symm]
        by_cases h1 : log r.row.aliveAt = atRow r u
        · rw [ite_eq_left h1, h0, h1]; simp only [sub_self, mul_zero, add_zero]; exact tendsto_const_nhds
        · rw [ite_eq_right h1, h0]
          have hd : log r.row.aliveAt - atRow r u < 0 := sub_neg.2 (lt_of_le_of_ne (w1 hs) h1)
          have k1 := (tendsto_exp_atBot.comp (tendsto_atBot_add_const_left atTop (atRow r k) (tendsto_id.atTop_mul_const_of_neg hd))).const_mul (-r.row.n)
          rw [mul_zero] at k1
          exact k1.congr fun T => by simp only [Function.comp, id]; ring
      · have m1 : log r.row.aliveAt ≠ atRow r u1 := fun h => by rw [h, sub_self, mul_zero] at h0; exact lt_irrefl _ h0
        have m0 : log r.row.aliveAt ≠ atRow r u := fun h => by rw [h, sub_self, zero_mul] at h0; exact lt_irrefl _ h0
        simp only [ite_eq_right m1, ite_eq_right m0]; exact tendsto_const_nhds
    · by_cases hs : r.row.EndsInside
      swap
      · simp only [hs, false_and, ite_false]; exact tendsto_const_nhds
      simp only [hs, true_and]
      rcases n2 hs with h0 | h0
      · simp only [ite_eq_left h0.symm]
        by_cases h1 : log r.row.endAge = atRow r u
        · rw [ite_eq_left h1, h0, h1]; simp only [sub_self, mul_zero, add_zero]; exact tendsto_const_nhds
        · rw [ite_eq_right h1, h0]
          have hd : 0 < log r.row.endAge - atRow r u := sub_pos.2 (lt_of_le_of_ne (w2 hs) (Ne.symm h1))
          have k1 := (logFail_atTop (tendsto_exp_atTop.comp (tendsto_atTop_add_const_left atTop (atRow r k) (tendsto_id.atTop_mul_const hd)))).const_mul r.row.n
          rw [mul_zero] at k1
          exact k1
      · have m1 : log r.row.endAge ≠ atRow r u1 := fun h => by rw [h, sub_self, mul_zero] at h0; exact lt_irrefl _ h0
        have m0 : log r.row.endAge ≠ atRow r u := fun h => by rw [h, sub_self, zero_mul] at h0; exact lt_irrefl _ h0
        simp only [ite_eq_right m1, ite_eq_right m0]; exact tendsto_const_nhds
  exact le_of_tendsto' lim fun T => hc _

lemma starts_or_ends {row : Row} (hs : row.Says) (h : row.Legal) : row.StartsInside ∨ row.EndsInside := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact Or.inl h.2.2.1
  | running x => exact Or.inl hs
  | failedBy x => exact Or.inr hs
  | failedBetween a b => exact hs

/-- **Lemma 21** of truncated_regressions.rst: a corner of the steep ways has as many independent covariate vectors among its equalities as there are coefficients, and is given by them. -/
theorem steep_corner_vectors (h : ∀ r ∈ rows, r.row.Legal) (hk : FullRank rows) {gamma : ℝ × (Fin p → ℝ)} (hu : IsSteepCorner rows gamma) :
    (∀ v, (∀ q : EndOf rows, atRow q.1.1.1 gamma = endMark rows q → atRow q.1.1.1 v = endMark rows q) → v = gamma) ∧
      finrank ℝ (Submodule.span ℝ (endDual rows '' {q | atRow q.1.1.1 gamma = endMark rows q})) = p + 1 := by
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  have : Finite (EndOf rows) := Subtype.finite
  obtain ⟨h1, h2⟩ := corner_vectors (a := endDual rows) (steep_closed h) (fun d hd => rank_of_rows hk fun r hr hs => by
    rcases starts_or_ends hs (h r hr) with h | h
    · exact hd ⟨(⟨r, hr⟩, false), h⟩
    · exact hd ⟨(⟨r, hr⟩, true), h⟩) hu
  rw [space_dim] at h2
  exact ⟨h1, h2⟩

#print axioms rare_corners_enough
#print axioms rare_corner_vectors
#print axioms flat_corners_enough
#print axioms flat_corner_vectors
#print axioms steep_corners_enough
#print axioms steep_corner_vectors

end Surpyval
