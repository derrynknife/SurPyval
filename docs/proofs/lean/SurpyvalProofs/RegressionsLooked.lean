import SurpyvalProofs.RegressionsBest

/-!
# Regressions whose law sits on a line: every unit looked at once

Theorem 3 and Corollary 1 of `docs/proofs/regressions.rst`, for any law of `RegressionsLaw.lean`: every row is a unit found failed or one still running. Then `ℓ` makes sense for every `b`, and the flat laws, `b = 0`, say whether there is a best answer.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsLooked

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsBest

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p} {L : Law}

/-- Every row is a unit found failed or one still running. -/
def AllLooked (D : ι → SeenRow p) : Prop := ¬ ∃ i, (D i).Ended

/-- `θ` is a highest point among the flat laws, those with `b = 0`. -/
def IsFlatBest (L : Law) (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : Prop := θ 0 = 0 ∧ ∀ θ', θ' 0 = 0 → lik L D θ' ≤ lik L D θ

/-- What the row pushes `W` with: `φ / Φ` for a unit found failed, `-φ / (1 - Φ)` for one still running. -/
noncomputable def push (L : Law) (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .running x => -(L.f (odds θ x row.z) / (1 - L.F (odds θ x row.z)))
  | .failedBy x => L.f (odds θ x row.z) / L.F (odds θ x row.z)
  | _ => 0

/-- The age at which the unit was looked at. -/
def lookAge (row : SeenRow p) : ℝ :=
  match row.seen with
  | .running x => x
  | .failedBy x => x
  | _ => 0

/-- `S` of Theorem 3: the slope of `ℓ` in `b` at the place `θ`: the sum of `n r φ / Φ` over the units found failed, less that of `n l φ / (1 - Φ)` over those still running. -/
noncomputable def flatSlope (L : Law) (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  ∑ i, match (D i).seen with
    | .failedBy r => (D i).n * r * (L.f (odds θ r (D i).z) / L.F (odds θ r (D i).z))
    | .running l => -((D i).n * l * (L.f (odds θ l (D i).z) / (1 - L.F (odds θ l (D i).z))))
    | _ => 0

/-- The slope along a direction. -/
noncomputable def lineSlope (L : Law) (D : ι → SeenRow p) (θ h : Fin (p + 2) → ℝ) : ℝ := ∑ i, (D i).n * (push L (D i) θ * odds h (lookAge (D i)) (D i).z)

omit [Fintype ι] in
lemma kinds (hE : AllLooked D) (i : ι) : (∃ x, (D i).seen = .running x) ∨ ∃ x, (D i).seen = .failedBy x := by
  have hi : ¬ (D i).Ended := fun h => hE ⟨i, h⟩
  unfold SeenRow.Ended at hi
  cases hs : (D i).seen <;> simp [hs] at hi ⊢

omit [Fintype ι] in
lemma all_dom (hE : AllLooked D) (θ : Fin (p + 2) → ℝ) : θ ∈ Dom D := fun h => absurd h hE

lemma hasDeriv_lik (hE : AllLooked D) (θ h : Fin (p + 2) → ℝ) : HasDerivAt (fun t : ℝ => lik L D (θ + t • h)) (lineSlope L D θ h) 0 := by
  unfold lik lineSlope
  refine HasDerivAt.fun_sum fun i _ => HasDerivAt.const_mul _ ?_
  have o : ∀ x, HasDerivAt (fun t : ℝ => odds (θ + t • h) x (D i).z) (odds h x (D i).z) 0 := fun x => by
    simp only [odds_add, odds_smul]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (odds h x (D i).z)).const_add (odds θ x (D i).z)
  have e : ∀ x, odds (θ + (0 : ℝ) • h) x (D i).z = odds θ x (D i).z := fun x => by rw [zero_smul, add_zero]
  rcases kinds hE i with ⟨x, hx⟩ | ⟨x, hx⟩
  · simp only [rowVal, push, lookAge, hx]
    have q : 0 < 1 - L.F (odds θ x (D i).z) := by linarith [L.F_lt_one (odds θ x (D i).z)]
    have d1 : HasDerivAt (fun t : ℝ => 1 - L.F (odds (θ + t • h) x (D i).z)) (-(L.f (odds θ x (D i).z) * odds h x (D i).z)) 0 := by
      have := (HasDerivAt.comp (0 : ℝ) (by rw [e]; exact L.slope_F _) (o x)).const_sub 1
      exact this
    refine (d1.log (by rw [e]; exact q.ne')).congr_deriv ?_
    rw [e]; ring
  · simp only [rowVal, push, lookAge, hx]
    have q := L.F_pos (odds θ x (D i).z)
    have d1 : HasDerivAt (fun t : ℝ => L.F (odds (θ + t • h) x (D i).z)) (L.f (odds θ x (D i).z) * odds h x (D i).z) 0 :=
      HasDerivAt.comp (0 : ℝ) (by rw [e]; exact L.slope_F _) (o x)
    refine (d1.log (by rw [e]; exact q.ne')).congr_deriv ?_
    rw [e]; ring

lemma lineSlope_add (θ h h' : Fin (p + 2) → ℝ) : lineSlope L D θ (h + h') = lineSlope L D θ h + lineSlope L D θ h' := by
  unfold lineSlope; rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [odds_add]; ring

lemma lineSlope_smul (θ h : Fin (p + 2) → ℝ) (t : ℝ) : lineSlope L D θ (t • h) = t * lineSlope L D θ h := by
  unfold lineSlope; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [odds_smul]; ring

/-- `S` is the slope in `b`. -/
lemma flatSlope_eq (hE : AllLooked D) (θ : Fin (p + 2) → ℝ) : flatSlope L D θ = lineSlope L D θ (Pi.single 0 1) := by
  have o : ∀ x z, odds (Pi.single 0 1 : Fin (p + 2) → ℝ) x z = x := fun x z => by
    have h1 : (Pi.single 0 1 : Fin (p + 2) → ℝ) 1 = 0 := by simp
    have h2 : (fun i : Fin p => (Pi.single 0 1 : Fin (p + 2) → ℝ) i.succ.succ) = 0 := by funext i; simp
    rw [odds, h1, h2]; simp
  unfold flatSlope lineSlope
  refine Finset.sum_congr rfl fun i _ => ?_
  rcases kinds hE i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [hx, push, lookAge, o] <;> ring

/-- At a best flat law the slope along any direction is its part in `b` times `S`. -/
lemma slope_at_flat (hE : AllLooked D) {θ : Fin (p + 2) → ℝ} (hf : IsFlatBest L D θ) (h : Fin (p + 2) → ℝ) : lineSlope L D θ h = h 0 * flatSlope L D θ := by
  set e0 : Fin (p + 2) → ℝ := Pi.single 0 1
  have flat : lineSlope L D θ (h - h 0 • e0) = 0 := by
    have h0 : (h - h 0 • e0) 0 = 0 := by simp [e0]
    have lm : IsLocalMax (fun t : ℝ => lik L D (θ + t • (h - h 0 • e0))) 0 := Eventually.of_forall fun t => by
      simp only [zero_smul, add_zero]
      exact hf.2 _ (by rw [Pi.add_apply, Pi.smul_apply, h0, hf.1]; simp)
    exact lm.hasDerivAt_eq_zero (hasDeriv_lik hE θ _)
  have e : h = (h - h 0 • e0) + h 0 • e0 := by abel
  rw [flatSlope_eq hE, e, lineSlope_add, flat, lineSlope_smul, ← e]; ring

/-- The places with `b ≥ 0` as good as a level are a closed and bounded set. -/
theorem regression_looked_level_compact (hD : ∀ i, (D i).Legal) (hE : AllLooked D) (hno : ¬ ∃ h, WayOut D h) (K : ℝ) : IsCompact {θ : Fin (p + 2) → ℝ | 0 ≤ θ 0 ∧ K ≤ lik L D θ} := by
  obtain ⟨C, c, c0, h1⟩ := lik_bounded L hD hno
  have cont : Continuous (lik L D) := continuous_iff_continuousAt.2 fun θ => lik_continuousAt L hD (all_dom hE θ)
  refine (isCompact_closedBall (0 : Fin (p + 2) → ℝ) ((C - K) / c)).of_isClosed_subset ((isClosed_le continuous_const (continuous_apply 0)).inter (isClosed_le continuous_const cont)) fun θ h => ?_
  rw [mem_closedBall_zero_iff, le_div_iff₀ c0]; linarith [h1 θ h.1 (all_dom hE θ), show K ≤ lik L D θ from h.2]

/-- **Theorem 3** of regressions.rst, first part: with a way out there is no single highest point. (Nothing is asked of the covariates.) -/
theorem looked_none_single (hD : ∀ i, (D i).Legal) (hE : AllLooked D) (hw : ∃ h, WayOut D h) : ¬ ∃! θ, IsLineBest L D θ := by
  rintro ⟨θ, hb, hu⟩
  obtain ⟨h, hw⟩ := hw
  have up := (way_out_up (L := L) hD hw (all_dom hE θ)).1
  have pos : 0 < (θ + h) 0 := by have := hw.2.1; have := hb.1; simp only [Pi.add_apply]; linarith
  have := hu (θ + h) ⟨pos, fun θ' h' => (hb.2 θ' h').trans up⟩
  exact hw.1 (by simpa using this)

/-- **Theorem 3**, second part: without one, one flat law is the best of them. -/
theorem looked_flat_best (hD : ∀ i, (D i).Legal) (hE : AllLooked D) (hno : ¬ ∃ h, WayOut D h) : ∃! θ, IsFlatBest L D θ := by
  have comp : IsCompact ({θ : Fin (p + 2) → ℝ | 0 ≤ θ 0 ∧ lik L D 0 ≤ lik L D θ} ∩ {θ | θ 0 = 0}) := (regression_looked_level_compact hD hE hno _).inter_right (isClosed_eq (continuous_apply 0) continuous_const)
  obtain ⟨θ, hθ, hmax⟩ := comp.exists_isMaxOn ⟨0, ⟨le_rfl, le_rfl⟩, rfl⟩ fun θ _ => (lik_continuousAt L hD (all_dom hE θ)).continuousWithinAt
  have best : IsFlatBest L D θ := ⟨hθ.2, fun θ' h' => by
    rcases le_total (lik L D 0) (lik L D θ') with h | h
    · exact hmax ⟨⟨h'.ge, h⟩, h'⟩
    · exact h.trans hθ.1.2⟩
  refine ⟨θ, best, fun θ' h' => ?_⟩
  have conc := (line_strictConcave (L := L) hD hno).subset (fun θ _ => all_dom hE θ) (held_convex 0)
  exact conc.eq_of_isMaxOn (fun x hx => h'.2 x hx) (fun x hx => best.2 x hx) h'.1 best.1

/-- **Theorem 3** of regressions.rst: at the best flat law `θ`, there is a single highest point with `b > 0` exactly if the slope `S` in `b` is above 0. -/
theorem regression_looked_best_iff (hD : ∀ i, (D i).Legal) (hE : AllLooked D) (hno : ¬ ∃ h, WayOut D h) {θ : Fin (p + 2) → ℝ} (hf : IsFlatBest L D θ) : (∃! θ', IsLineBest L D θ') ↔ 0 < flatSlope L D θ := by
  have conc := line_strictConcave (L := L) hD hno
  set e0 : Fin (p + 2) → ℝ := Pi.single 0 1
  have e00 : e0 0 = 1 := by simp [e0]
  have cont : Continuous (lik L D) := continuous_iff_continuousAt.2 fun θ => lik_continuousAt L hD (all_dom hE θ)
  constructor
  · rintro ⟨θ', hb, -⟩
    -- it is at least as good as the flat law, which is approached
    have ge : lik L D θ ≤ lik L D θ' := by
      have lim : Tendsto (fun t : ℝ => lik L D (θ + t • e0)) (𝓝[>] 0) (𝓝 (lik L D θ)) := by
        have : Tendsto (fun t : ℝ => lik L D (θ + t • e0)) (𝓝 0) (𝓝 (lik L D (θ + (0 : ℝ) • e0))) := (cont.comp (by fun_prop : Continuous fun t : ℝ => θ + t • e0)).tendsto 0
        rw [zero_smul, add_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
      refine le_of_tendsto lim ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      exact hb.2 _ (by rw [Pi.add_apply, Pi.smul_apply, hf.1, e00]; simpa using ht)
    have ne : θ' ≠ θ := fun e => by have := hb.1; rw [e, hf.1] at this; exact lt_irrefl _ this
    have := below_flat conc (all_dom hE θ) (all_dom hE θ') ne (hasDeriv_lik hE θ (θ' - θ))
    rw [slope_at_flat hE hf, Pi.sub_apply, hf.1, sub_zero] at this
    exact pos_of_mul_pos_right (by linarith : 0 < θ' 0 * flatSlope L D θ) hb.1.le
  · intro hS
    -- a flat law can be bettered
    obtain ⟨t, t0, up⟩ : ∃ t : ℝ, 0 < t ∧ lik L D θ < lik L D (θ + t • e0) := by
      have hd := hasDeriv_lik (L := L) hE θ e0
      rw [slope_at_flat hE hf, e00, one_mul] at hd
      have h3 : Tendsto (fun t : ℝ => t⁻¹ * (lik L D (θ + t • e0) - lik L D θ)) (𝓝[>] 0) (𝓝 (flatSlope L D θ)) := by simpa using hd.tendsto_slope_zero_right
      obtain ⟨t, h4, h5⟩ := ((h3.eventually (lt_mem_nhds hS)).and self_mem_nhdsWithin).exists
      have t0 : 0 < t := h5
      exact ⟨t, t0, by have := pos_of_mul_pos_right h4 (inv_pos.2 t0).le; linarith⟩
    obtain ⟨m, hm, hmax⟩ := (regression_looked_level_compact (L := L) hD hE hno (lik L D θ)).exists_isMaxOn ⟨θ, hf.1.ge, le_rfl⟩ cont.continuousOn
    have all : ∀ θ', 0 ≤ θ' 0 → lik L D θ' ≤ lik L D m := fun θ' h' => by
      rcases le_total (lik L D θ) (lik L D θ') with h | h
      · exact hmax ⟨h', h⟩
      · exact h.trans hm.2
    have pos : 0 < m 0 := by
      refine lt_of_le_of_ne hm.1 fun h => ?_
      have a := hf.2 m h.symm
      have b := all (θ + t • e0) (by rw [Pi.add_apply, Pi.smul_apply, hf.1, e00]; simp [t0.le])
      linarith
    exact ⟨m, ⟨pos, fun θ' h' => all θ' h'.le⟩, fun θ' h' => line_one_best hD hno h' ⟨pos, fun θ' h' => all θ' h'.le⟩⟩

/-- After Corollary 1: **where the age at which a unit is looked at is a constant and a mix of its covariates there is never a single best answer**, however many units there are: that age explains every row. -/
theorem looked_own_age (hD : ∀ i, (D i).Legal) (hE : AllLooked D) {α : ℝ} {c : Fin p → ℝ} (h : ∀ i, lookAge (D i) = α + c ⬝ᵥ (D i).z) : ¬ ∃! θ, IsLineBest L D θ := by
  refine looked_none_single hD hE ⟨Matrix.vecCons 1 (Matrix.vecCons (-α) (-c)), fun e => one_ne_zero (congrFun e 0 : (1 : ℝ) = 0), zero_le_one, fun i => ?_⟩
  have o : ∀ x, odds (Matrix.vecCons 1 (Matrix.vecCons (-α) (-c)) : Fin (p + 2) → ℝ) x (D i).z = x - (α + c ⬝ᵥ (D i).z) := fun x => by
    show 1 * x + -α + (-c) ⬝ᵥ (D i).z = _
    rw [neg_dotProduct]; ring
  have hi := h i
  rcases kinds hE i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [lookAge, hx] at hi <;> simp only [SeenRow.AgreesWith, hx, o, hi, sub_self, le_refl]

/-! ## Corollary 1: units in groups -/

section Groups

variable {G : Type*} [Fintype G] [DecidableEq G]

/-- **The covariates say only to which of some groups a unit belongs**: the units of the group `g` have the covariates `X g`, and with a constant and the coefficients each group can be given any number, in one way only. -/
def OnlyGroups (X : G → Fin p → ℝ) : Prop := ∀ d : G → ℝ, ∃! k : ℝ × (Fin p → ℝ), ∀ g, k.1 + k.2 ⬝ᵥ X g = d g

omit [DecidableEq G] in
/-- That is so if there is one group more than covariates and no mix of the covariates is the same number in every group. -/
theorem only_groups_of_rank {X : G → Fin p → ℝ} (hcard : Fintype.card G = p + 1) (hR : ∀ (c : Fin p → ℝ) (α : ℝ), (∀ g, c ⬝ᵥ X g = α) → c = 0) : OnlyGroups X := by
  let T : (ℝ × (Fin p → ℝ)) →ₗ[ℝ] (G → ℝ) :=
    { toFun := fun k g => k.1 + k.2 ⬝ᵥ X g
      map_add' := fun k k' => by funext g; simp only [Prod.fst_add, Prod.snd_add, add_dotProduct, Pi.add_apply]; ring
      map_smul' := fun t k => by funext g; simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, Pi.smul_apply, RingHom.id_apply]; ring }
  have inj : Function.Injective T := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro k hk
    have h1 : ∀ g, k.1 + k.2 ⬝ᵥ X g = 0 := fun g => congrFun hk g
    have h2 := hR k.2 (-k.1) fun g => by linarith [h1 g]
    have : Nonempty G := Fintype.card_pos_iff.1 (by omega)
    obtain ⟨g⟩ := this
    have h3 := h1 g
    rw [h2, zero_dotProduct, add_zero] at h3
    exact Prod.ext h3 h2
  have dim : Module.finrank ℝ (ℝ × (Fin p → ℝ)) = Module.finrank ℝ (G → ℝ) := by simp [hcard, add_comm]
  have sur : Function.Surjective T := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank dim).1 inj
  intro d
  obtain ⟨k, hk⟩ := sur d
  exact ⟨k, fun g => congrFun hk g, fun k' hk' => inj (funext fun g => (hk' g).trans (congrFun hk g).symm)⟩

/-- What a row adds to `F_g`, `F_g ū_g`, `R_g` and `R_g v̄_g` of the group `g`. -/
def inF (γ : ι → G) (D : ι → SeenRow p) (g : G) (i : ι) : ℝ := if γ i = g then (match (D i).seen with | .failedBy _ => (D i).n | _ => 0) else 0
def inFu (γ : ι → G) (D : ι → SeenRow p) (g : G) (i : ι) : ℝ := if γ i = g then (match (D i).seen with | .failedBy x => (D i).n * x | _ => 0) else 0
def inR (γ : ι → G) (D : ι → SeenRow p) (g : G) (i : ι) : ℝ := if γ i = g then (match (D i).seen with | .running _ => (D i).n | _ => 0) else 0
def inRv (γ : ι → G) (D : ι → SeenRow p) (g : G) (i : ι) : ℝ := if γ i = g then (match (D i).seen with | .running x => (D i).n * x | _ => 0) else 0

/-- The weight of the units of the group `g` found failed, and of those still running. -/
noncomputable def groupF (γ : ι → G) (D : ι → SeenRow p) (g : G) : ℝ := ∑ i, inF γ D g i
noncomputable def groupR (γ : ι → G) (D : ι → SeenRow p) (g : G) : ℝ := ∑ i, inR γ D g i
/-- The mean age at which they were found failed, and at which they were running. -/
noncomputable def groupU (γ : ι → G) (D : ι → SeenRow p) (g : G) : ℝ := (∑ i, inFu γ D g i) / groupF γ D g
noncomputable def groupV (γ : ι → G) (D : ι → SeenRow p) (g : G) : ℝ := (∑ i, inRv γ D g i) / groupR γ D g

/-- Condition 1: every group has units of both kinds. -/
def BothKinds (γ : ι → G) (D : ι → SeenRow p) : Prop := ∀ g, (∃ i x, γ i = g ∧ (D i).seen = .failedBy x) ∧ ∃ i x, γ i = g ∧ (D i).seen = .running x

/-- Condition 2: in some group a unit was found failed at an earlier age than another was still running. -/
def Crossed (γ : ι → G) (D : ι → SeenRow p) : Prop := ∃ i j u v, γ i = γ j ∧ (D i).seen = .failedBy u ∧ (D j).seen = .running v ∧ u < v

variable {γ : ι → G} {X : G → Fin p → ℝ}

omit [Fintype G] [DecidableEq G] [Fintype ι] in
lemma group_odds (hz : ∀ i, (D i).z = X (γ i)) (h : Fin (p + 2) → ℝ) (x : ℝ) (i : ι) : odds h x (D i).z = h 0 * x + (h 1 + (fun j : Fin p => h j.succ.succ) ⬝ᵥ X (γ i)) := by rw [odds, hz]; ring

omit [Fintype G] [DecidableEq G] in
/-- A place from `b` and a number for each group. -/
lemma place_of (hX : OnlyGroups X) (b : ℝ) (d : G → ℝ) : ∃ h : Fin (p + 2) → ℝ, h 0 = b ∧ ∀ g, h 1 + (fun j : Fin p => h j.succ.succ) ⬝ᵥ X g = d g := by
  obtain ⟨k, hk, -⟩ := hX d
  exact ⟨Matrix.vecCons b (Matrix.vecCons k.1 k.2), rfl, hk⟩

omit [Fintype G] in
/-- There is no way out exactly if conditions 1 and 2 hold. -/
lemma group_way_out (hE : AllLooked D) (hz : ∀ i, (D i).z = X (γ i)) (hX : OnlyGroups X) : (¬ ∃ h, WayOut D h) ↔ BothKinds γ D ∧ Crossed γ D := by
  classical
  -- a direction in terms of `s` and the numbers of the groups
  have ag : ∀ h : Fin (p + 2) → ℝ, ∀ i, (D i).AgreesWith h ↔ (∀ x, (D i).seen = .failedBy x → 0 ≤ h 0 * x + (h 1 + (fun j : Fin p => h j.succ.succ) ⬝ᵥ X (γ i))) ∧ ∀ x, (D i).seen = .running x → h 0 * x + (h 1 + (fun j : Fin p => h j.succ.succ) ⬝ᵥ X (γ i)) ≤ 0 := fun h i => by
    rcases kinds hE i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [SeenRow.AgreesWith, hx, group_odds hz] <;> simp
  constructor
  · intro hno
    refine ⟨fun g => ⟨?_, ?_⟩, ?_⟩
    · -- nobody found failed in `g`
      by_contra hc; push Not at hc
      obtain ⟨h, h0, hg⟩ := place_of hX 0 (Pi.single g (-1))
      refine hno ⟨h, fun e => ?_, h0.ge, fun i => (ag h i).2 ⟨fun x hx => ?_, fun x _ => ?_⟩⟩
      · have := hg g; rw [e] at this; simp at this
      · have : γ i ≠ g := fun e => hc i x e hx
        rw [h0, hg, Pi.single_eq_of_ne this]; simp
      · rw [h0, hg]; by_cases e : γ i = g
        · rw [e]; simp
        · rw [Pi.single_eq_of_ne e]; simp
    · by_contra hc; push Not at hc
      obtain ⟨h, h0, hg⟩ := place_of hX 0 (Pi.single g 1)
      refine hno ⟨h, fun e => ?_, h0.ge, fun i => (ag h i).2 ⟨fun x _ => ?_, fun x hx => ?_⟩⟩
      · have := hg g; rw [e] at this; simp at this
      · rw [h0, hg]; by_cases e : γ i = g
        · rw [e]; simp
        · rw [Pi.single_eq_of_ne e]; simp
      · have : γ i ≠ g := fun e => hc i x e hx
        rw [h0, hg, Pi.single_eq_of_ne this]; simp
    · -- an age for each group: the latest at which a unit of it was running
      by_contra hc
      unfold Crossed at hc; push Not at hc
      have age : ∀ g, ∃ t, (∀ i x, γ i = g → (D i).seen = .failedBy x → t ≤ x) ∧ ∀ i x, γ i = g → (D i).seen = .running x → x ≤ t := fun g => by
        set T := Finset.univ.filter fun i => γ i = g ∧ ∃ x, (D i).seen = .running x
        rcases T.eq_empty_or_nonempty with he | hne
        · set T' := Finset.univ.filter fun i => γ i = g ∧ ∃ x, (D i).seen = .failedBy x
          have nor : ∀ i x, γ i = g → (D i).seen = .running x → False := fun i x h1 h2 => by
            have : i ∈ T := Finset.mem_filter.2 ⟨Finset.mem_univ _, h1, x, h2⟩
            rw [he] at this; exact absurd this (Finset.notMem_empty _)
          rcases T'.eq_empty_or_nonempty with he' | hne'
          · exact ⟨0, fun i x h1 h2 => by
              have : i ∈ T' := Finset.mem_filter.2 ⟨Finset.mem_univ _, h1, x, h2⟩
              rw [he'] at this; exact absurd this (Finset.notMem_empty _), fun i x h1 h2 => (nor i x h1 h2).elim⟩
          · obtain ⟨m, hm, hmin⟩ := T'.exists_min_image (fun i => lookAge (D i)) hne'
            exact ⟨lookAge (D m), fun i x h1 h2 => by have := hmin i (Finset.mem_filter.2 ⟨Finset.mem_univ _, h1, x, h2⟩); simpa [lookAge, h2] using this, fun i x h1 h2 => (nor i x h1 h2).elim⟩
        · obtain ⟨m, hm, hmax⟩ := T.exists_max_image (fun i => lookAge (D i)) hne
          obtain ⟨-, hm1, v, hm2⟩ := Finset.mem_filter.1 hm
          refine ⟨lookAge (D m), fun i x h1 h2 => ?_, fun i x h1 h2 => by have := hmax i (Finset.mem_filter.2 ⟨Finset.mem_univ _, h1, x, h2⟩); simpa [lookAge, h2] using this⟩
          have := hc i m x v (h1.trans hm1.symm) h2 hm2
          simpa [lookAge, hm2] using this
      choose t ht1 ht2 using age
      obtain ⟨h, h0, hg⟩ := place_of hX 1 fun g => -t g
      refine hno ⟨h, fun e => ?_, by rw [h0]; exact zero_le_one, fun i => (ag h i).2 ⟨fun x hx => ?_, fun x hx => ?_⟩⟩
      · rw [e] at h0; simp at h0
      · rw [h0, hg]; linarith [ht1 _ i x rfl hx]
      · rw [h0, hg]; linarith [ht2 _ i x rfl hx]
  · rintro ⟨h1, i, j, u, v, hij, hu, hv, huv⟩ ⟨h, hne, h0, ha⟩
    have both := fun i => (ag h i).1 (ha i)
    -- `s = 0`, as the ages cross
    have s0 : h 0 = 0 := by
      have a := (both i).1 u hu
      have b := (both j).2 v hv
      rw [← hij] at b
      by_contra hc
      have := mul_pos (lt_of_le_of_ne h0 (Ne.symm hc)) (sub_pos.2 huv)
      linarith
    have all : ∀ g, h 1 + (fun j : Fin p => h j.succ.succ) ⬝ᵥ X g = 0 := fun g => by
      obtain ⟨⟨i, x, e1, e2⟩, i', x', e1', e2'⟩ := h1 g
      have a := (both i).1 x e2; have b := (both i').2 x' e2'
      rw [s0, e1] at a; rw [s0, e1'] at b; linarith
    obtain ⟨k, -, hk⟩ := hX fun _ => 0
    have e := (hk (h 1, fun j => h j.succ.succ) all).trans (hk (0, 0) fun g => by simp).symm
    refine hne (funext fun j => Fin.cases s0 (fun j => Fin.cases (congrArg Prod.fst e) (fun j => congrFun (congrArg Prod.snd e) j) j) j)

omit [Fintype G] in
lemma group_sum (f : ι → ℝ) (c : G → ℝ) [Fintype G] : ∑ i, c (γ i) * f i = ∑ g, c g * ∑ i, if γ i = g then f i else 0 := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single (γ i)] <;> simp +contextual [eq_comm]

/-- **Corollary 1** of regressions.rst. Every row is a unit found failed or one still running, and the covariates say only to which group a unit belongs. There is a single highest point exactly if every group has units of both kinds, in some group a
unit was found failed at an earlier age than another was still running, and the sum of `N_g φ(w_g) (ū_g - v̄_g)` is above 0, where `Φ(w_g) = F_g / N_g`. -/
theorem looked_groups (hD : ∀ i, (D i).Legal) (hE : AllLooked D) (hz : ∀ i, (D i).z = X (γ i)) (hX : OnlyGroups X) :
    (∃! θ, IsLineBest L D θ) ↔ BothKinds γ D ∧ Crossed γ D ∧
      ∃ w : G → ℝ, (∀ g, L.F (w g) = groupF γ D g / (groupF γ D g + groupR γ D g)) ∧ 0 < ∑ g, (groupF γ D g + groupR γ D g) * L.f (w g) * (groupU γ D g - groupV γ D g) := by
  rw [← and_assoc, ← group_way_out hE hz hX]
  by_cases hw : ∃ h, WayOut D h
  · exact ⟨fun h => absurd h (looked_none_single hD hE hw), fun h => absurd hw h.1⟩
  rw [and_iff_right hw]
  obtain ⟨hb1, -⟩ := (group_way_out hE hz hX).1 hw
  obtain ⟨θ, hf, -⟩ := looked_flat_best (L := L) hD hE hw
  rw [regression_looked_best_iff hD hE hw hf]
  have hn := fun i => (hD i).1
  have posF : ∀ g, 0 < groupF γ D g := fun g => by
    obtain ⟨⟨i, x, e1, e2⟩, -⟩ := hb1 g
    refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
    · unfold inF; split
      · split; exacts [(hn j).le, le_rfl]
      · exact le_rfl
    · simp only [inF, e1, e2, ite_true]; exact hn i
  have posR : ∀ g, 0 < groupR γ D g := fun g => by
    obtain ⟨-, i, x, e1, e2⟩ := hb1 g
    refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
    · unfold inR; split
      · split; exacts [(hn j).le, le_rfl]
      · exact le_rfl
    · simp only [inR, e1, e2, ite_true]; exact hn i
  -- the best flat law gives each group its own share
  set w : G → ℝ := fun g => θ 1 + (fun j : Fin p => θ j.succ.succ) ⬝ᵥ X g with hwdef
  have ow : ∀ x i, odds θ x (D i).z = w (γ i) := fun x i => by rw [group_odds hz, hf.1, zero_mul, zero_add]
  have share : ∀ g, L.F (w g) = groupF γ D g / (groupF γ D g + groupR γ D g) := fun g => by
    obtain ⟨h, h0, hg⟩ := place_of hX 0 (Pi.single g 1)
    have s := slope_at_flat hE hf h
    rw [h0, zero_mul] at s
    have e : lineSlope L D θ h = L.f (w g) / L.F (w g) * groupF γ D g - L.f (w g) / (1 - L.F (w g)) * groupR γ D g := by
      rw [groupF, groupR, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [group_odds hz, h0, hg]
      by_cases e : γ i = g
      · rcases kinds hE i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [push, inF, inR, hx, ow, e, ite_true, Pi.single_eq_same] <;> ring
      · simp [inF, inR, e]
    rw [e] at s
    have a := L.f_pos (w g); have b := L.F_pos (w g); have c : 0 < 1 - L.F (w g) := by linarith [L.F_lt_one (w g)]
    have := posF g; have := posR g
    rw [eq_div_iff (by positivity)]
    have k : L.f (w g) * (groupF γ D g * (1 - L.F (w g)) - groupR γ D g * L.F (w g)) = 0 := by
      have e2 : L.f (w g) * (groupF γ D g * (1 - L.F (w g)) - groupR γ D g * L.F (w g)) = (L.f (w g) / L.F (w g) * groupF γ D g - L.f (w g) / (1 - L.F (w g)) * groupR γ D g) * (L.F (w g) * (1 - L.F (w g))) := by
        field_simp
      rw [e2, s, zero_mul]
    linarith [(mul_eq_zero.1 k).resolve_left a.ne']
  have total : flatSlope L D θ = ∑ g, (groupF γ D g + groupR γ D g) * L.f (w g) * (groupU γ D g - groupV γ D g) := by
    have e : flatSlope L D θ = ∑ g, (L.f (w g) / L.F (w g) * ∑ i, inFu γ D g i) - ∑ g, L.f (w g) / (1 - L.F (w g)) * ∑ i, inRv γ D g i := by
      have a := group_sum (γ := γ) (fun i => match (D i).seen with | .failedBy x => (D i).n * x | _ => 0) (fun g => L.f (w g) / L.F (w g))
      have b := group_sum (γ := γ) (fun i => match (D i).seen with | .running x => (D i).n * x | _ => 0) (fun g => L.f (w g) / (1 - L.F (w g)))
      unfold inFu inRv
      rw [← a, ← b, ← Finset.sum_sub_distrib, flatSlope]
      refine Finset.sum_congr rfl fun i _ => ?_
      rcases kinds hE i with ⟨x, hx⟩ | ⟨x, hx⟩ <;> simp only [hx, ow] <;> ring
    rw [e, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun g _ => ?_
    have a := posF g; have b := posR g
    have c : 1 - L.F (w g) = groupR γ D g / (groupF γ D g + groupR γ D g) := by rw [share]; field_simp; ring
    rw [c, share, groupU, groupV]
    field_simp
  rw [total]
  constructor
  · exact fun h => ⟨w, share, h⟩
  · rintro ⟨w', h1, h2⟩
    have : w' = w := funext fun g => L.F_strictMono.injective ((h1 g).trans (share g).symm)
    rwa [this] at h2

/-- After Corollary 1: for the Weibull `N φ(w) = R log (N / R)`, and for the odds `F R / N`. -/
theorem looked_groups_terms {F R w : ℝ} (hF : 0 < F) (hR : 0 < R) : (minLaw.F w = F / (F + R) → (F + R) * minLaw.f w = R * log ((F + R) / R)) ∧ (logisticLaw.F w = F / (F + R) → (F + R) * logisticLaw.f w = F * R / (F + R)) := by
  constructor
  · intro h
    have e : exp (-exp w) = R / (F + R) := by
      have : 1 - exp (-exp w) = F / (F + R) := h
      have h2 : R / (F + R) = 1 - F / (F + R) := by field_simp; ring
      rw [h2, ← this]; ring
    have e2 : exp w = log ((F + R) / R) := by rw [← inv_div, log_inv, ← e, log_exp, neg_neg]
    show (F + R) * exp (w - exp w) = _
    rw [sub_eq_add_neg, exp_add, e, e2]; field_simp
  · intro h
    have h' : 1 / (1 + exp (-w)) = F / (F + R) := h
    have p0 := exp_pos (-w)
    have e : exp (-w) = R / F := by rw [div_eq_div_iff (by positivity) (by positivity)] at h'; rw [eq_div_iff hF.ne']; linarith
    have e2 : exp w = F / R := by rw [← neg_neg w, exp_neg, e, inv_div]
    show (F + R) * exp (w - 2 * log (1 + exp w)) = _
    rw [exp_sub, two_mul, exp_add, exp_log (by positivity), e2]; field_simp; ring

end Groups

end Surpyval.RegressionsLooked

#print axioms Surpyval.RegressionsLooked.looked_none_single
#print axioms Surpyval.RegressionsLooked.looked_flat_best
#print axioms Surpyval.RegressionsLooked.regression_looked_best_iff
#print axioms Surpyval.RegressionsLooked.regression_looked_level_compact
#print axioms Surpyval.RegressionsLooked.only_groups_of_rank
#print axioms Surpyval.RegressionsLooked.looked_own_age
#print axioms Surpyval.RegressionsLooked.looked_groups
#print axioms Surpyval.RegressionsLooked.looked_groups_terms
