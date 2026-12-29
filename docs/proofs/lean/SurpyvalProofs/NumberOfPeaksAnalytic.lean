import SurpyvalProofs.NumberOfPeaksBound

/-!
# Given data only

Theorem 3 of `docs/proofs/number_of_peaks.rst`: a log-likelihood that is analytic on an open set of parameters has finitely many strict peaks in each closed and bounded part. It rests on two quoted theorems, (K1) and (K5), which are hypotheses here.
-/

open Set Filter Topology FirstOrder

namespace Surpyval.NumberOfPeaksAnalytic

open NumberOfPeaksTame NumberOfPeaksBound

/-- A closed box. -/
def closedBox {k : ℕ} (a b : Fin k → ℝ) : Set (Fin k → ℝ) := {x | ∀ i, a i ≤ x i ∧ x i ≤ b i}

/-- **(K5)**, analytic functions: there is an o-minimal structure in which every function that is analytic on a neighbourhood of a closed box is, cut to that box, definable. -/
def K5 : Prop := ∃ (L : FirstOrder.Language.{0, 0}) (_ : L.Structure ℝ), OMinimal L ∧ ∀ (k : ℕ) (a b : Fin k → ℝ) (f : (Fin k → ℝ) → ℝ), (∀ i, a i < b i) → AnalyticOnNhd ℝ f (closedBox a b) → DefOn L (closedBox a b) f

variable {p : ℕ}

/-- In the open box of a closed one on which `ℓ` is analytic there are finitely many strict peaks. -/
lemma finite_in_box (k1 : K1) (k5 : K5) {ℓ : (Fin p → ℝ) → ℝ} {Θ : Set (Fin p → ℝ)} {a b : Fin p → ℝ} (hab : ∀ i, a i < b i) (hsub : closedBox a b ⊆ Θ) (hℓ : AnalyticOnNhd ℝ ℓ (closedBox a b)) : (peaks ℓ Θ ∩ openBox a b).Finite := by
  classical
  obtain ⟨L, hs, hL, h5⟩ := k5
  obtain ⟨hB, hf⟩ := h5 p a b ℓ hab hℓ
  -- as a family without data
  have hd : DefOn L {v : Fin 0 ⊕ Fin p → ℝ | v ∘ Sum.inr ∈ closedBox a b} (fun v => ℓ (v ∘ Sum.inr)) := by
    refine ⟨hB.preimage_comp Sum.inr, ?_⟩
    have := defF_comp hf (F := fun i (v : Fin 0 ⊕ Fin p → ℝ) => v (Sum.inr i)) fun i => defF_var _
    refine (congrArg (DefF L) (funext fun v => ?_)).mp this
    exact if_congr Iff.rfl rfl rfl
  have h1 := (def_peaks hL hd).1
  have h2 : Def L {θ : Fin p → ℝ | θ ∈ peaks ℓ (closedBox a b) ∧ ∀ i, a i < θ i ∧ θ i < b i} := by
    refine def_and ?_ (def_all_fin fun i => def_and (def_lt hL (defF_const _) (defF_var _)) (def_lt hL (defF_var _) (defF_const _)))
    have := def_sub h1 (F := fun i (θ : Fin p → ℝ) => Sum.elim (fun _ : Fin 0 => (0 : ℝ)) θ i) fun i => by
      cases i with
      | inl i => exact defF_const _
      | inr i => exact defF_var i
    exact this
  -- in the open box the peaks among all parameters are those among the closed box
  have e : peaks ℓ Θ ∩ openBox a b = {θ : Fin p → ℝ | θ ∈ peaks ℓ (closedBox a b) ∧ ∀ i, a i < θ i ∧ θ i < b i} := by
    ext θ
    refine and_congr_left fun hθ => ?_
    have hn : ∀ᶠ y in 𝓝 θ, y ∈ closedBox a b := by
      have : Set.pi univ (fun i => Ioo (a i) (b i)) ∈ 𝓝 θ := set_pi_mem_nhds finite_univ fun i _ => Ioo_mem_nhds (hθ i).1 (hθ i).2
      filter_upwards [this] with y hy i using ⟨(hy i trivial).1.le, (hy i trivial).2.le⟩
    constructor
    · intro h
      refine ⟨hn.self_of_nhds, ?_⟩
      filter_upwards [h.2] with y hy hyB using hy (hsub hyB)
    · intro h
      refine ⟨hsub h.1, ?_⟩
      filter_upwards [h.2, hn] with y hy hyB _ using hy hyB
  rw [e]
  have hcount : {θ : Fin p → ℝ | θ ∈ peaks ℓ (closedBox a b) ∧ ∀ i, a i < θ i ∧ θ i < b i}.Countable := (numberOfPeaks_countable ℓ (closedBox a b)).1.mono fun θ h => h.1
  exact finite_of_cells hcount ((k1 L hL).1 _ _ h2)

/-- **Theorem 3 (a)** of number_of_peaks.rst. Let `ℓ` be analytic on an open set `Θ` of parameters. In a closed and bounded part of `Θ` there are finitely many strict peaks. -/
theorem numberOfPeaks_compact (k1 : K1) (k5 : K5) {ℓ : (Fin p → ℝ) → ℝ} {Θ K : Set (Fin p → ℝ)} (hΘ : IsOpen Θ) (hℓ : AnalyticOnNhd ℝ ℓ Θ) (hK : IsCompact K) (hKΘ : K ⊆ Θ) : (peaks ℓ Θ ∩ K).Finite := by
  -- a box about each point
  have hbox : ∀ θ ∈ K, ∃ U ∈ 𝓝[K] θ, (peaks ℓ Θ ∩ U).Finite := by
    intro θ hθ
    obtain ⟨ε, hε, hb⟩ := Metric.isOpen_iff.mp hΘ θ (hKΘ hθ)
    have hsub : closedBox (fun i => θ i - ε / 2) (fun i => θ i + ε / 2) ⊆ Θ := fun y hy => hb (by
      rw [Metric.mem_ball, dist_pi_lt_iff hε]
      intro i
      have := hy i
      rw [Real.dist_eq, abs_lt]; constructor <;> linarith)
    refine ⟨openBox (fun i => θ i - ε / 2) (fun i => θ i + ε / 2), mem_nhdsWithin_of_mem_nhds ?_, finite_in_box k1 k5 (fun i => by linarith) hsub (hℓ.mono hsub)⟩
    have : Set.pi univ (fun i => Ioo (θ i - ε / 2) (θ i + ε / 2)) ∈ 𝓝 θ := set_pi_mem_nhds finite_univ fun i _ => Ioo_mem_nhds (by linarith) (by linarith)
    filter_upwards [this] with y hy i using hy i trivial
  refine hK.induction_on (p := fun s => (peaks ℓ Θ ∩ s).Finite) (by simp) (fun s t hst ht => ht.subset (inter_subset_inter_right _ hst)) (fun s t hs ht => ?_) hbox
  rw [inter_union_distrib_left]; exact hs.union ht

/-- **Theorem 3 (b)** of number_of_peaks.rst. If the points with `ℓ ≥ c` are a closed and bounded part of `Θ`, there are finitely many strict peaks as high as `c` or higher. -/
theorem numberOfPeaks_high (k1 : K1) (k5 : K5) {ℓ : (Fin p → ℝ) → ℝ} {Θ : Set (Fin p → ℝ)} (hΘ : IsOpen Θ) (hℓ : AnalyticOnNhd ℝ ℓ Θ) {c : ℝ} (hc : IsCompact {θ | θ ∈ Θ ∧ c ≤ ℓ θ}) : {θ | θ ∈ peaks ℓ Θ ∧ c ≤ ℓ θ}.Finite :=
  (numberOfPeaks_compact k1 k5 hΘ hℓ hc fun _ h => h.1).subset fun _ h => ⟨h.1, h.1.1, h.2⟩

/-- **Theorem 3 (c)** of number_of_peaks.rst. Let `B` be the highest limit of `ℓ` as the parameters leave every closed and bounded part of `Θ` (or a number above): for every `c` above `B`, `ℓ` is below `c` outside such a part. If some point is above `B`, there is a best answer, and of strict peaks as good as it there
are finitely many. -/
theorem numberOfPeaks_best (k1 : K1) (k5 : K5) {ℓ : (Fin p → ℝ) → ℝ} {Θ : Set (Fin p → ℝ)} (hΘ : IsOpen Θ) (hℓ : AnalyticOnNhd ℝ ℓ Θ) {B : EReal}
    (hB : ∀ c : ℝ, B < c → ∃ K, IsCompact K ∧ K ⊆ Θ ∧ ∀ θ ∈ Θ, θ ∉ K → ℓ θ < c) {θ₀ : Fin p → ℝ} (h0 : θ₀ ∈ Θ) (h : B < ℓ θ₀) :
    ∃ θ ∈ Θ, (∀ θ' ∈ Θ, ℓ θ' ≤ ℓ θ) ∧ {θ' | θ' ∈ peaks ℓ Θ ∧ ℓ θ' = ℓ θ}.Finite := by
  obtain ⟨c, hc1, hc2⟩ := EReal.lt_iff_exists_real_btwn.mp h
  have hc2 : c < ℓ θ₀ := by exact_mod_cast hc2
  obtain ⟨K, hK, hKΘ, hout⟩ := hB c hc1
  have hcont : ContinuousOn ℓ K := fun θ hθ => (hℓ θ (hKΘ hθ)).continuousAt.continuousWithinAt
  have h0K : θ₀ ∈ K := by
    by_contra hn; exact lt_asymm hc2 (hout θ₀ h0 hn)
  obtain ⟨θ, hθ, hmax⟩ := hK.exists_isMaxOn ⟨θ₀, h0K⟩ hcont
  have h1 : ℓ θ₀ ≤ ℓ θ := hmax h0K
  refine ⟨θ, hKΘ hθ, fun θ' hθ' => ?_, ?_⟩
  · by_cases hin : θ' ∈ K
    · exact hmax hin
    · exact ((hout θ' hθ' hin).trans hc2).le.trans h1
  · have e : {θ | θ ∈ Θ ∧ c ≤ ℓ θ} = K ∩ ℓ ⁻¹' Ici c := by
      ext y; constructor
      · rintro ⟨hy, hcy⟩
        refine ⟨?_, hcy⟩
        by_contra hn; exact absurd (hout y hy hn) (not_lt.mpr hcy)
      · rintro ⟨hy, hcy⟩; exact ⟨hKΘ hy, hcy⟩
    have hcomp : IsCompact {θ | θ ∈ Θ ∧ c ≤ ℓ θ} := by
      rw [e]; exact hK.of_isClosed_subset (hcont.preimage_isClosed_of_isClosed hK.isClosed isClosed_Ici) inter_subset_left
    refine (numberOfPeaks_high k1 k5 hΘ hℓ hcomp).subset fun y hy => ⟨hy.1, ?_⟩
    rw [hy.2]; linarith

end Surpyval.NumberOfPeaksAnalytic

#print axioms Surpyval.NumberOfPeaksAnalytic.numberOfPeaks_compact
#print axioms Surpyval.NumberOfPeaksAnalytic.numberOfPeaks_high
#print axioms Surpyval.NumberOfPeaksAnalytic.numberOfPeaks_best
