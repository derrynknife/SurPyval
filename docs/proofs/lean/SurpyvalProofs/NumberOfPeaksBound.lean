import SurpyvalProofs.NumberOfPeaksTame

/-!
# One number for all data

Lemma 1 and Theorem 1 of `docs/proofs/number_of_peaks.rst`, and the statement there on a parameter that is a whole number.

`Θ` is the set of the parameters of given data and `ℓ` the log-likelihood on it, any function: nothing is asked of it but in Lemma 1 (b). A strict peak is `IsPeakOf ℓ Θ θ` and a top `IsTopOf ℓ Θ θ` (`Ridge.lean`), and a flat top is a connected piece (`pieces`) of the set of the tops.
-/

open Set Filter Topology FirstOrder

namespace Surpyval.NumberOfPeaksBound

open NumberOfPeaksTame

/-- The strict peaks, and the tops. -/
def peaks {X : Type*} [TopologicalSpace X] (ℓ : X → ℝ) (Θ : Set X) : Set X := {θ | IsPeakOf ℓ Θ θ}
def topsOf {X : Type*} [TopologicalSpace X] (ℓ : X → ℝ) (Θ : Set X) : Set X := {θ | IsTopOf ℓ Θ θ}

section Lemma1

variable {X : Type*} [TopologicalSpace X]

/-- **Lemma 1 (a)** of number_of_peaks.rst. There are at most countably many strict peaks, and the tops have at most countably many values. -/
theorem numberOfPeaks_countable [SecondCountableTopology X] (ℓ : X → ℝ) (Θ : Set X) : (peaks ℓ Θ).Countable ∧ (ℓ '' topsOf ℓ Θ).Countable := by
  have hB := TopologicalSpace.isBasis_countableBasis X
  have cB := TopologicalSpace.countable_countableBasis X
  constructor
  · have h : ∀ θ : peaks ℓ Θ, ∃ U ∈ TopologicalSpace.countableBasis X, (θ : X) ∈ U ∧ ∀ y ∈ U, y ∈ Θ → y ≠ θ → ℓ y < ℓ θ := fun θ => by
      obtain ⟨U, hU, hθ, hs⟩ := hB.mem_nhds_iff.mp θ.2.2
      exact ⟨U, hU, hθ, fun y hy => hs hy⟩
    choose U hU hθ hs using h
    have : Countable (TopologicalSpace.countableBasis X) := cB.to_subtype
    refine (Function.Injective.countable (f := fun θ : peaks ℓ Θ => (⟨U θ, hU θ⟩ : TopologicalSpace.countableBasis X)) ?_).to_set
    intro θ θ' e
    have e' : U θ = U θ' := congrArg Subtype.val e
    by_contra hne
    have hne' : (θ : X) ≠ θ' := fun h => hne (Subtype.ext h)
    have h1 := hs θ θ' (e' ▸ hθ θ') θ'.2.1 (Ne.symm hne')
    have h2 := hs θ' θ (e' ▸ hθ θ) θ.2.1 hne'
    exact lt_asymm h1 h2
  · have h : ∀ θ : topsOf ℓ Θ, ∃ U ∈ TopologicalSpace.countableBasis X, (θ : X) ∈ U ∧ ∀ y ∈ U, y ∈ Θ → ℓ y ≤ ℓ θ := fun θ => by
      obtain ⟨U, hU, hθ, hs⟩ := hB.mem_nhds_iff.mp θ.2.2
      exact ⟨U, hU, hθ, fun y hy => hs hy⟩
    choose U hU hθ hs using h
    -- a set of the basis has the value of the tops that have it
    have hv : ∀ θ θ' : topsOf ℓ Θ, U θ = U θ' → ℓ θ = ℓ θ' := fun θ θ' e =>
      le_antisymm (hs θ' θ (e ▸ hθ θ) θ.2.1) (hs θ θ' (e ▸ hθ θ') θ'.2.1)
    have cr : (range U).Countable := cB.mono (range_subset_iff.mpr hU)
    classical
    refine (cr.image fun V => if h : ∃ θ, U θ = V then ℓ h.choose else 0).mono ?_
    rintro _ ⟨θ, hθ', rfl⟩
    refine ⟨U ⟨θ, hθ'⟩, mem_range_self _, ?_⟩
    have hex : ∃ θ₁, U θ₁ = U ⟨θ, hθ'⟩ := ⟨_, rfl⟩
    simp only [hex, ↓reduceDIte]
    exact hv _ _ hex.choose_spec

/-- **Lemma 1 (b)** of number_of_peaks.rst. Where `ℓ` is continuous it is constant on each flat top, and a strict peak is a flat top by itself. -/
theorem numberOfPeaks_flat [SecondCountableTopology X] [T1Space X] {ℓ : X → ℝ} {Θ : Set X} (hc : ContinuousOn ℓ Θ) :
    (∀ C ∈ pieces (topsOf ℓ Θ), ∀ x ∈ C, ∀ y ∈ C, ℓ x = ℓ y) ∧ ∀ θ ∈ peaks ℓ Θ, connectedComponentIn (topsOf ℓ Θ) θ = {θ} := by
  have key : ∀ θ ∈ topsOf ℓ Θ, ∀ x ∈ connectedComponentIn (topsOf ℓ Θ) θ, ∀ y ∈ connectedComponentIn (topsOf ℓ Θ) θ, ℓ x = ℓ y := by
    intro θ _ x hx y hy
    have hsub := connectedComponentIn_subset (topsOf ℓ Θ) θ
    have h1 : IsPreconnected (ℓ '' connectedComponentIn (topsOf ℓ Θ) θ) := isPreconnected_connectedComponentIn.image ℓ (hc.mono (hsub.trans fun z hz => hz.1))
    have h2 : (ℓ '' connectedComponentIn (topsOf ℓ Θ) θ).Countable := (numberOfPeaks_countable ℓ Θ).2.mono (image_mono hsub)
    exact h2.isTotallyDisconnected _ Subset.rfl h1 (mem_image_of_mem ℓ hx) (mem_image_of_mem ℓ hy)
  refine ⟨?_, fun θ hθ => ?_⟩
  · rintro C ⟨θ, hθ, rfl⟩; exact key θ hθ
  · have hT : θ ∈ topsOf ℓ Θ := hθ.isTop
    have hm := mem_connectedComponentIn hT
    obtain ⟨U, hU, hUo, hθU⟩ := _root_.mem_nhds_iff.mp hθ.2
    refine Subset.antisymm (fun y hy => ?_) (singleton_subset_iff.mpr hm)
    by_contra hne
    -- the piece would come apart into `θ` and the rest
    have hp := isPreconnected_connectedComponentIn (x := θ) (F := topsOf ℓ Θ) U {θ}ᶜ hUo isOpen_compl_singleton (fun z _ => by
      by_cases h : z = θ
      · exact Or.inl (h ▸ hθU)
      · exact Or.inr h) ⟨θ, hm, hθU⟩ ⟨y, hy, hne⟩
    obtain ⟨z, hz, hzU, hzne⟩ := hp
    have h1 := hU hzU (connectedComponentIn_subset _ _ hz).1 hzne
    exact absurd (key θ hT z hz θ hm) h1.ne

/-- The points of a finite set are its connected pieces. -/
lemma encard_pieces {Y : Type*} [MetricSpace Y] {s : Set Y} (h : s.Finite) : (pieces s).encard = s.encard := by
  have hs : ∀ x ∈ s, connectedComponentIn s x = {x} := fun x hx => by
    have hd := h.countable.isTotallyDisconnected _ (connectedComponentIn_subset s x) isPreconnected_connectedComponentIn
    exact Subset.antisymm (fun y hy => hd hy (mem_connectedComponentIn hx)) (singleton_subset_iff.mpr (mem_connectedComponentIn hx))
  have e : pieces s = (fun x => ({x} : Set Y)) '' s := by
    ext c; constructor
    · rintro ⟨x, hx, rfl⟩; exact ⟨x, hx, (hs x hx).symm⟩
    · rintro ⟨x, hx, rfl⟩; exact ⟨x, hx, (hs x hx).symm⟩
  rw [e, (singleton_injective.injOn).encard_image]

end Lemma1

/-! ## Theorem 1 -/

variable {L : FirstOrder.Language.{0, 0}} [L.Structure ℝ] {m p : ℕ}

/-- An open box of a dimension of at least 1 is not countable. -/
lemma box_uncountable {k : ℕ} {a b : Fin k → ℝ} (hk : 1 ≤ k) (h : ∀ i, a i < b i) : ¬ (openBox a b).Countable := by
  intro hc
  have i0 : Fin k := ⟨0, hk⟩
  have hsub : Ioo (a i0) (b i0) ⊆ (fun x : Fin k → ℝ => x i0) '' openBox a b := fun t ht => by
    refine ⟨Function.update (fun i => (a i + b i) / 2) i0 t, fun i => ?_, by simp⟩
    by_cases e : i = i0
    · subst e; simpa using ht
    · rw [Function.update_of_ne e]; have := h i; constructor <;> linarith
  have h0 := ((hc.image _).mono hsub).measure_zero MeasureTheory.volume
  rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at h0
  linarith [h i0]

/-- A countable cell is a point. So a countable set that is a union of finitely many cells is finite. -/
lemma finite_of_cells {n : ℕ} {A : Set (Fin n → ℝ)} (hA : A.Countable) (h : ∃ C : Set (Set (Fin n → ℝ)), C.Finite ∧ (∀ c ∈ C, IsCell c) ∧ A = ⋃₀ C) : A.Finite := by
  obtain ⟨C, hC, hc, rfl⟩ := h
  refine hC.sUnion fun c hcC => ?_
  rcases hc c hcC with ⟨x, rfl⟩ | ⟨k, a, b, f, hk, hab, -, hinj, rfl⟩
  · exact finite_singleton x
  · exfalso
    have h1 : (f '' openBox a b).Countable := hA.mono (subset_sUnion_of_mem hcC)
    exact box_uncountable hk hab (countable_of_injective_of_countable_image hinj h1)

/-- Near a point: in a box about it. -/
lemma eventually_iff_box {k : ℕ} {θ : Fin k → ℝ} {q : (Fin k → ℝ) → Prop} : (∀ᶠ y in 𝓝 θ, q y) ↔ ∃ u : Fin k ⊕ Fin k → ℝ, (∀ i, u (Sum.inl i) < θ i ∧ θ i < u (Sum.inr i)) ∧ ∀ y : Fin k → ℝ, (∀ i, u (Sum.inl i) < y i ∧ y i < u (Sum.inr i)) → q y := by
  constructor
  · intro h
    obtain ⟨ε, hε, hb⟩ := Metric.eventually_nhds_iff.mp h
    refine ⟨Sum.elim (fun i => θ i - ε) (fun i => θ i + ε), fun i => ⟨by simp [hε], by simp [hε]⟩, fun y hy => hb ?_⟩
    rw [dist_pi_lt_iff hε]
    intro i
    have := hy i
    simp only [Sum.elim_inl, Sum.elim_inr] at this
    rw [Real.dist_eq, abs_lt]; constructor <;> linarith
  · rintro ⟨u, hu, hq⟩
    have : Set.pi univ (fun i => Ioo (u (Sum.inl i)) (u (Sum.inr i))) ∈ 𝓝 θ := set_pi_mem_nhds finite_univ fun i _ => Ioo_mem_nhds (hu i).1 (hu i).2
    filter_upwards [this] with y hy using hq y fun i => hy i trivial

/-- For the data `D`: the parameters and the log-likelihood. -/
def thetaAt (Θ : Set (Fin m ⊕ Fin p → ℝ)) (D : Fin m → ℝ) : Set (Fin p → ℝ) := {θ | Sum.elim D θ ∈ Θ}
def likAt (ℓ : (Fin m ⊕ Fin p → ℝ) → ℝ) (D : Fin m → ℝ) (θ : Fin p → ℝ) : ℝ := ℓ (Sum.elim D θ)

/-- **The strict peaks and the tops of all data are definable.** -/
lemma def_peaks (hL : OMinimal L) {Θ : Set (Fin m ⊕ Fin p → ℝ)} {ℓ : (Fin m ⊕ Fin p → ℝ) → ℝ} (h : DefOn L Θ ℓ) :
    Def L {v : Fin m ⊕ Fin p → ℝ | v ∘ Sum.inr ∈ peaks (likAt ℓ (v ∘ Sum.inl)) (thetaAt Θ (v ∘ Sum.inl))} ∧
      Def L {v : Fin m ⊕ Fin p → ℝ | v ∘ Sum.inr ∈ topsOf (likAt ℓ (v ∘ Sum.inl)) (thetaAt Θ (v ∘ Sum.inl))} := by
  classical
  obtain ⟨hΘ, hℓ⟩ := h
  -- the variables: the data, the point, the box about it, and another point
  let J : Type := ((Fin m ⊕ Fin p) ⊕ (Fin p ⊕ Fin p)) ⊕ Fin p
  let here : Fin m ⊕ Fin p → J := fun i => Sum.inl (Sum.inl i)
  let there : Fin m ⊕ Fin p → J := Sum.elim (fun i => Sum.inl (Sum.inl (Sum.inl i))) fun i => Sum.inr i
  set f : (Fin m ⊕ Fin p → ℝ) → ℝ := fun v => if v ∈ Θ then ℓ v else 0 with hf
  have f1 : DefF L fun w : J → ℝ => f (w ∘ here) := defF_comp hℓ (F := fun i (w : J → ℝ) => w (here i)) fun i => defF_var _
  have f2 : DefF L fun w : J → ℝ => f (w ∘ there) := defF_comp hℓ (F := fun i (w : J → ℝ) => w (there i)) fun i => defF_var _
  have t2 : Def L {w : J → ℝ | w ∘ there ∈ Θ} := hΘ.preimage_comp there
  have inbox : Def L {w : J → ℝ | ∀ i : Fin p, w (Sum.inl (Sum.inr (Sum.inl i))) < w (Sum.inr i) ∧ w (Sum.inr i) < w (Sum.inl (Sum.inr (Sum.inr i)))} :=
    def_all_fin fun i => def_and (def_lt hL (defF_var _) (defF_var _)) (def_lt hL (defF_var _) (defF_var _))
  have other : Def L {w : J → ℝ | w ∘ there ≠ w ∘ here} := by
    have := def_not (L := L) (p := fun w : J → ℝ => ∀ i, w (there i) = w (here i)) (def_all_fin fun i => def_eq (defF_var _) (defF_var _))
    refine (congrArg (Def L) (Set.ext fun w => ?_)).mp this
    exact not_congr funext_iff.symm
  have about : Def L {w : (Fin m ⊕ Fin p) ⊕ (Fin p ⊕ Fin p) → ℝ | ∀ i : Fin p, w (Sum.inr (Sum.inl i)) < w (Sum.inl (Sum.inr i)) ∧ w (Sum.inl (Sum.inr i)) < w (Sum.inr (Sum.inr i))} :=
    def_all_fin fun i => def_and (def_lt hL (defF_var _) (defF_var _)) (def_lt hL (defF_var _) (defF_var _))
  have d1 := def_all (L := L) (α := (Fin m ⊕ Fin p) ⊕ (Fin p ⊕ Fin p)) (β := Fin p)
    (p := fun v y => (∀ i, v (Sum.inr (Sum.inl i)) < y i ∧ y i < v (Sum.inr (Sum.inr i))) → Sum.elim (fun i => v (Sum.inl (Sum.inl i))) y ∈ Θ → Sum.elim (fun i => v (Sum.inl (Sum.inl i))) y ≠ (fun i => v (Sum.inl i)) →
      f (Sum.elim (fun i => v (Sum.inl (Sum.inl i))) y) < f fun i => v (Sum.inl i)) (by
    refine def_imp inbox ?_
    have e : ∀ w : J → ℝ, Sum.elim (fun i => (w ∘ Sum.inl) (Sum.inl (Sum.inl i))) (w ∘ Sum.inr) = w ∘ there := fun w => by funext i; cases i <;> rfl
    simp only [e]
    exact def_imp t2 (def_imp other (def_lt hL f2 f1)))
  have d2 := def_all (L := L) (α := (Fin m ⊕ Fin p) ⊕ (Fin p ⊕ Fin p)) (β := Fin p)
    (p := fun v y => (∀ i, v (Sum.inr (Sum.inl i)) < y i ∧ y i < v (Sum.inr (Sum.inr i))) → Sum.elim (fun i => v (Sum.inl (Sum.inl i))) y ∈ Θ →
      f (Sum.elim (fun i => v (Sum.inl (Sum.inl i))) y) ≤ f fun i => v (Sum.inl i)) (by
    refine def_imp inbox ?_
    have e : ∀ w : J → ℝ, Sum.elim (fun i => (w ∘ Sum.inl) (Sum.inl (Sum.inl i))) (w ∘ Sum.inr) = w ∘ there := fun w => by funext i; cases i <;> rfl
    simp only [e]
    exact def_imp t2 (def_le hL f2 f1))
  have g1 := def_and hΘ (def_ex (L := L) (α := Fin m ⊕ Fin p) (β := Fin p ⊕ Fin p)
    (p := fun v u => (∀ i, u (Sum.inl i) < v (Sum.inr i) ∧ v (Sum.inr i) < u (Sum.inr i)) ∧ ∀ y : Fin p → ℝ, (∀ i, u (Sum.inl i) < y i ∧ y i < u (Sum.inr i)) → Sum.elim (fun i => v (Sum.inl i)) y ∈ Θ →
      Sum.elim (fun i => v (Sum.inl i)) y ≠ (fun i => v i) → f (Sum.elim (fun i => v (Sum.inl i)) y) < f fun i => v i) (def_and about d1))
  have g2 := def_and hΘ (def_ex (L := L) (α := Fin m ⊕ Fin p) (β := Fin p ⊕ Fin p)
    (p := fun v u => (∀ i, u (Sum.inl i) < v (Sum.inr i) ∧ v (Sum.inr i) < u (Sum.inr i)) ∧ ∀ y : Fin p → ℝ, (∀ i, u (Sum.inl i) < y i ∧ y i < u (Sum.inr i)) → Sum.elim (fun i => v (Sum.inl i)) y ∈ Θ →
      f (Sum.elim (fun i => v (Sum.inl i)) y) ≤ f fun i => v i) (def_and about d2))
  have split : ∀ v : Fin m ⊕ Fin p → ℝ, Sum.elim (v ∘ Sum.inl) (v ∘ Sum.inr) = v := fun v => Sum.elim_comp_inl_inr v
  have ff : ∀ (v : Fin m ⊕ Fin p → ℝ), v ∈ Θ → f v = ℓ v := fun v hv => by simp only [hf, hv, ite_true]
  constructor
  · refine (congrArg (Def L) (Set.ext fun v => ?_)).mp g1
    change (v ∈ Θ ∧ _) ↔ (Sum.elim (v ∘ Sum.inl) (v ∘ Sum.inr) ∈ Θ ∧ _)
    rw [split]
    refine and_congr_right fun hv => ?_
    rw [eventually_iff_box]
    refine exists_congr fun u => and_congr Iff.rfl (forall_congr' fun y => imp_congr_right fun _ => ?_)
    refine imp_congr_right fun hy => ?_
    have hy' : Sum.elim (fun i => v (Sum.inl i)) y ∈ Θ := hy
    refine imp_congr (not_congr ?_) ?_
    · constructor
      · intro e; funext i; exact congrFun e (Sum.inr i)
      · rintro rfl; exact split v
    · change f (Sum.elim (fun i => v (Sum.inl i)) y) < f v ↔ ℓ (Sum.elim (v ∘ Sum.inl) y) < ℓ (Sum.elim (v ∘ Sum.inl) (v ∘ Sum.inr))
      rw [ff _ hy', ff _ hv, split]; rfl
  · refine (congrArg (Def L) (Set.ext fun v => ?_)).mp g2
    change (v ∈ Θ ∧ _) ↔ (Sum.elim (v ∘ Sum.inl) (v ∘ Sum.inr) ∈ Θ ∧ _)
    rw [split]
    refine and_congr_right fun hv => ?_
    rw [eventually_iff_box]
    refine exists_congr fun u => and_congr Iff.rfl (forall_congr' fun y => imp_congr_right fun _ => ?_)
    refine imp_congr_right fun hy => ?_
    have hy' : Sum.elim (fun i => v (Sum.inl i)) y ∈ Θ := hy
    change f (Sum.elim (fun i => v (Sum.inl i)) y) ≤ f v ↔ ℓ (Sum.elim (v ∘ Sum.inl) y) ≤ ℓ (Sum.elim (v ∘ Sum.inl) (v ∘ Sum.inr))
    rw [ff _ hy', ff _ hv, split]; rfl

/-- **Theorem 1** of number_of_peaks.rst. Let the data be in one of finitely many ways `κ`, each with its list of numbers `D` and its parameters `θ`. If the set of the parameters and the log-likelihood are definable, as a set and a function of `(D, θ)`, in an o-minimal structure, there is one number `P`, for all
data, that neither the strict peaks nor the flat tops exceed. The log-likelihood need not be continuous. -/
theorem numberOfPeaks_bound (k1 : K1) (hL : OMinimal L) {κ : Type*} [Finite κ] (m p : κ → ℕ) (Θ : ∀ k, Set (Fin (m k) ⊕ Fin (p k) → ℝ)) (ℓ : ∀ k, (Fin (m k) ⊕ Fin (p k) → ℝ) → ℝ) (h : ∀ k, DefOn L (Θ k) (ℓ k)) :
    ∃ P : ℕ, ∀ k (D : Fin (m k) → ℝ), (peaks (likAt (ℓ k) D) (thetaAt (Θ k) D)).encard ≤ P ∧ (pieces (topsOf (likAt (ℓ k) D) (thetaAt (Θ k) D))).encard ≤ P := by
  have one : ∀ k, ∃ P : ℕ, ∀ D : Fin (m k) → ℝ, (peaks (likAt (ℓ k) D) (thetaAt (Θ k) D)).encard ≤ P ∧ (pieces (topsOf (likAt (ℓ k) D) (thetaAt (Θ k) D))).encard ≤ P := by
    intro k
    obtain ⟨cells, bound⟩ := k1 L hL
    obtain ⟨d1, d2⟩ := def_peaks hL (h k)
    obtain ⟨P1, h1⟩ := bound _ _ _ d1
    obtain ⟨P2, h2⟩ := bound _ _ _ d2
    have e1 : ∀ D : Fin (m k) → ℝ, {θ : Fin (p k) → ℝ | Sum.elim D θ ∈ {v : Fin (m k) ⊕ Fin (p k) → ℝ | v ∘ Sum.inr ∈ peaks (likAt (ℓ k) (v ∘ Sum.inl)) (thetaAt (Θ k) (v ∘ Sum.inl))}} = peaks (likAt (ℓ k) D) (thetaAt (Θ k) D) := fun D => by
      ext θ; simp only [mem_ofPred_eq, Sum.elim_comp_inl, Sum.elim_comp_inr]
    have e2 : ∀ D : Fin (m k) → ℝ, {θ : Fin (p k) → ℝ | Sum.elim D θ ∈ {v : Fin (m k) ⊕ Fin (p k) → ℝ | v ∘ Sum.inr ∈ topsOf (likAt (ℓ k) (v ∘ Sum.inl)) (thetaAt (Θ k) (v ∘ Sum.inl))}} = topsOf (likAt (ℓ k) D) (thetaAt (Θ k) D) := fun D => by
      ext θ; simp only [mem_ofPred_eq, Sum.elim_comp_inl, Sum.elim_comp_inr]
    refine ⟨max P1 P2, fun D => ⟨?_, ?_⟩⟩
    · have hd : Def L (peaks (likAt (ℓ k) D) (thetaAt (Θ k) D)) := by
        rw [← e1 D]
        refine def_sub d1 (F := fun i (θ : Fin (p k) → ℝ) => Sum.elim D θ i) fun i => ?_
        cases i with
        | inl i => exact defF_const _
        | inr i => exact defF_var i
      have hfin := finite_of_cells (numberOfPeaks_countable _ _).1 (cells _ _ hd)
      rw [← encard_pieces hfin, ← e1 D]
      exact (h1 D).trans (by exact_mod_cast le_max_left P1 P2)
    · rw [← e2 D]; exact (h2 D).trans (by exact_mod_cast le_max_right P1 P2)
  choose P hP using one
  cases nonempty_fintype κ
  refine ⟨∑ k, P k, fun k D => ?_⟩
  have hle : ((P k : ℕ) : ℕ∞) ≤ ((∑ k, P k : ℕ) : ℕ∞) := by exact_mod_cast Finset.single_le_sum (f := P) (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)
  exact ⟨(hP k D).1.trans hle, (hP k D).2.trans hle⟩

/-! ## A parameter that is a whole number -/

/-- **A parameter that is a whole number**, of number_of_peaks.rst. Let `h`, the highest log-likelihood over the other parameters, be continuous in it as a real number, on all numbers of at least `a`. There are at most as many whole `N` with two neighbours of at least `a` that are strictly better than both as `h` has
flat tops. -/
theorem numberOfPeaks_whole {h : ℝ → ℝ} {a : ℝ} (hc : ContinuousOn h (Ici a)) :
    {N : ℤ | a ≤ N - 1 ∧ h (N - 1) < h N ∧ h (N + 1) < h N}.encard ≤ (pieces (topsOf h (Ici a))).encard := by
  -- a flat top strictly between the two neighbours
  have ex : ∀ N : {N : ℤ | a ≤ N - 1 ∧ h (N - 1) < h N ∧ h (N + 1) < h N}, ∃ C ∈ pieces (topsOf h (Ici a)), C.Nonempty ∧ C ⊆ Ioo ((N : ℤ) - 1 : ℝ) ((N : ℤ) + 1) := by
    rintro ⟨N, h0, h1, h2⟩
    simp only
    have hsub : Icc ((N : ℝ) - 1) (N + 1) ⊆ Ici a := fun x hx => h0.trans hx.1
    obtain ⟨x, hx, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr (by linarith : (N : ℝ) - 1 ≤ N + 1)) (hc.mono hsub)
    have hN : (N : ℝ) ∈ Icc ((N : ℝ) - 1) (N + 1) := ⟨by linarith, by linarith⟩
    have hxN : h N ≤ h x := hmax hN
    have x1 : (N : ℝ) - 1 < x := lt_of_le_of_ne hx.1 fun e => by rw [← e] at hxN; linarith
    have x2 : x < N + 1 := lt_of_le_of_ne hx.2 fun e => by rw [e] at hxN; linarith
    have ht : x ∈ topsOf h (Ici a) := ⟨hsub hx, by filter_upwards [Ioo_mem_nhds x1 x2] with y hy _ using hmax ⟨hy.1.le, hy.2.le⟩⟩
    refine ⟨_, ⟨x, ht, rfl⟩, ⟨x, mem_connectedComponentIn ht⟩, fun y hy => ?_⟩
    have hflat := (numberOfPeaks_flat (Θ := Ici a) hc).1 _ ⟨x, ht, rfl⟩
    have hoc := (isPreconnected_connectedComponentIn (x := x) (F := topsOf h (Ici a))).ordConnected
    have hxm := mem_connectedComponentIn ht
    constructor
    · by_contra hle
      have := hoc.out hy hxm ⟨not_lt.mp hle, x1.le⟩
      have := hflat _ this _ hxm
      linarith
    · by_contra hle
      have := hoc.out hxm hy ⟨x2.le, not_lt.mp hle⟩
      have := hflat _ this _ hxm
      linarith
  choose C hC hne hsub using ex
  have near : ∀ N M : {N : ℤ | a ≤ N - 1 ∧ h (N - 1) < h N ∧ h (N + 1) < h N}, C N = C M → (N : ℤ) ≤ M := by
    intro N M e
    by_contra hlt
    have hlt : (M : ℤ) + 1 ≤ N := by omega
    obtain ⟨y, hy⟩ := hne N
    have h1 := hsub N hy
    have h2 := hsub M (e ▸ hy)
    have h3 : (N : ℤ) < (M : ℤ) + 2 := by
      have : ((N : ℤ) : ℝ) < ((M : ℤ) : ℝ) + 2 := by linarith [h1.1, h2.2]
      exact_mod_cast this
    have h4 : (N : ℤ) = (M : ℤ) + 1 := by omega
    -- next to one another they cannot both be better
    have n1 := N.2.2.1
    have m1 := M.2.2.2
    rw [h4] at n1
    push_cast at n1
    rw [add_sub_cancel_right] at n1
    exact lt_asymm n1 m1
  have inj : Function.Injective C := fun N M e => Subtype.ext (le_antisymm (near N M e) (near M N e.symm))
  calc _ = (range C).encard := by rw [← image_univ, inj.encard_image, encard_univ, ENat.card_coe_set_eq]
    _ ≤ _ := encard_le_encard (range_subset_iff.mpr hC)

end Surpyval.NumberOfPeaksBound

#print axioms Surpyval.NumberOfPeaksBound.numberOfPeaks_countable
#print axioms Surpyval.NumberOfPeaksBound.numberOfPeaks_flat
#print axioms Surpyval.NumberOfPeaksBound.numberOfPeaks_bound
#print axioms Surpyval.NumberOfPeaksBound.numberOfPeaks_whole
