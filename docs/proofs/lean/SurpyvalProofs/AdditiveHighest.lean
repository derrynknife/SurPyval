import Mathlib

/-!
# When a function of finitely many linear numbers has a highest point under finitely many linear limits

`exists_highest`: the parameters `v` obey finitely many limits `0 ≤ c k + C k v`, and the function `f`, finite on a set `P`, depends on the numbers `A j v` only.
If `f` goes to minus infinity along every sequence that runs off in a direction in which some of these numbers move, it has a highest point. Directions in which
none moves do no harm, though the set of points as good as a given one may have no bound: among the points with the same numbers the one next to 0 is taken, and
those are bounded. (Theorem A12 of `docs/proofs/additive_distributional.rst` rests on it. The page has there that a cone with finitely many sides has
finitely many edges.)
-/

open Filter Topology Set

namespace Surpyval.AdditiveHighest

/-- The lemma in a space with a distance of its own. -/
lemma exists_highest_inner {V K J : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V] [Finite K]
    (C : K → V →ₗ[ℝ] ℝ) (c : K → ℝ) (A : J → V →ₗ[ℝ] ℝ) {P : Set V} {f : V → ℝ} (hP : ∀ v ∈ P, ∀ k, 0 ≤ c k + C k v)
    (hsame : ∀ v ∈ P, ∀ w, (∀ k, 0 ≤ c k + C k w) → (∀ j, A j w = A j v) → w ∈ P ∧ f w = f v)
    (hclosed : ∀ M, IsClosed {v | v ∈ P ∧ M ≤ f v})
    (hfar : ∀ (v : ℕ → V) (r : ℕ → ℝ) (d : V), (∀ n, v n ∈ P) → Tendsto r atTop atTop → Tendsto (fun n => (r n)⁻¹ • v n) atTop (𝓝 d) →
      (∀ k, 0 ≤ C k d) → (∃ j, A j d ≠ 0) → ∀ M, ∃ n, f (v n) < M)
    (hne : P.Nonempty) : ∃ v ∈ P, ∀ w ∈ P, f w ≤ f v := by
  obtain ⟨v0, hv0⟩ := hne
  set T := {v | v ∈ P ∧ f v0 ≤ f v} with hT
  have hTc : IsClosed T := hclosed _
  have cC : ∀ k, Continuous (C k) := fun k => (C k).continuous_of_finiteDimensional
  have cA : ∀ j, Continuous (A j) := fun j => (A j).continuous_of_finiteDimensional
  -- points with the same numbers next to 0 are bounded
  have key : ∃ R : ℝ, ∀ v ∈ T, ∃ w ∈ T, ‖w‖ ≤ R ∧ ∀ j, A j w = A j v := by
    by_contra hno
    push Not at hno
    have h1 : ∀ n : ℕ, ∃ w ∈ T, (n : ℝ) < ‖w‖ ∧ ∀ w' ∈ T, (∀ j, A j w' = A j w) → ‖w‖ ≤ ‖w'‖ := by
      intro n
      obtain ⟨v, hv, h⟩ := hno n
      have hF : IsClosed {w | w ∈ T ∧ ∀ j, A j w = A j v} := by
        have e : {w | w ∈ T ∧ ∀ j, A j w = A j v} = T ∩ ⋂ j, {w | A j w = A j v} := by ext w; simp
        rw [e]
        exact hTc.inter <| isClosed_iInter fun j => isClosed_eq (cA j) continuous_const
      obtain ⟨w, hw, hmin⟩ := hF.exists_infDist_eq_dist ⟨v, hv, fun _ => rfl⟩ 0
      have hle : ∀ w' ∈ {w | w ∈ T ∧ ∀ j, A j w = A j v}, ‖w‖ ≤ ‖w'‖ := by
        intro w' hw'
        have := Metric.infDist_le_dist_of_mem (x := (0 : V)) hw'
        rw [hmin, dist_zero_left, dist_zero_left] at this
        exact this
      refine ⟨w, hw.1, ?_, fun w' hw' e => hle w' ⟨hw', fun j => (e j).trans (hw.2 j)⟩⟩
      by_contra hn
      obtain ⟨j, hj⟩ := h w hw.1 (not_lt.1 hn)
      exact hj (hw.2 j)
    choose w hwT hwn hwmin using h1
    have hpos : ∀ n, 0 < ‖w n‖ := fun n => (Nat.cast_nonneg n).trans_lt (hwn n)
    have hr : Tendsto (fun n => ‖w n‖) atTop atTop := tendsto_atTop_mono (fun n => (hwn n).le) tendsto_natCast_atTop_atTop
    have hs : ∀ n, (‖w n‖)⁻¹ • w n ∈ Metric.sphere (0 : V) 1 := fun n => by
      rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (hpos n).ne']
    obtain ⟨d, hd, φ, hφ, hlim⟩ := (isCompact_sphere (0 : V) 1).tendsto_subseq hs
    have hdn : ‖d‖ = 1 := mem_sphere_zero_iff_norm.1 hd
    have hrφ : Tendsto (fun n => ‖w (φ n)‖) atTop atTop := hr.comp hφ.tendsto_atTop
    have hlim' : Tendsto (fun n => (‖w (φ n)‖)⁻¹ • w (φ n)) atTop (𝓝 d) := hlim
    have hCd : ∀ k, 0 ≤ C k d := by
      intro k
      have h2 : Tendsto (fun n => (‖w (φ n)‖)⁻¹ * c k + C k ((‖w (φ n)‖)⁻¹ • w (φ n))) atTop (𝓝 (0 * c k + C k d)) :=
        ((tendsto_inv_atTop_zero.comp hrφ).mul_const _).add (((cC k).tendsto d).comp hlim')
      rw [zero_mul, zero_add] at h2
      refine ge_of_tendsto' h2 fun n => ?_
      rw [map_smul, smul_eq_mul, ← mul_add]
      exact mul_nonneg (inv_nonneg.2 (norm_nonneg _)) (hP _ (hwT _).1 k)
    by_cases hA : ∃ j, A j d ≠ 0
    · obtain ⟨n, hn⟩ := hfar (fun n => w (φ n)) _ d (fun n => (hwT _).1) hrφ hlim' hCd hA (f v0)
      exact absurd (hwT (φ n)).2 (not_le.2 hn)
    · push Not at hA
      -- a step back along `d` stays inside the limits, moves no number and comes nearer to 0
      have h3 : ∀ k, ∀ᶠ n in atTop, 0 ≤ c k + C k (w (φ n) - d) := by
        intro k
        rcases (hCd k).eq_or_lt with h | h
        · exact Eventually.of_forall fun n => by rw [map_sub, ← h, sub_zero]; exact hP _ (hwT _).1 k
        · have h4 : Tendsto (fun n => C k ((‖w (φ n)‖)⁻¹ • w (φ n))) atTop (𝓝 (C k d)) := ((cC k).tendsto d).comp hlim'
          have h5 := (hrφ.atTop_mul_pos h h4)
          filter_upwards [h5.eventually_ge_atTop (C k d - c k)] with n hn
          rw [map_smul, smul_eq_mul, mul_inv_cancel_left₀ (hpos _).ne'] at hn
          rw [map_sub]; linarith
      have h4 : Tendsto (fun n => inner ℝ ((‖w (φ n)‖)⁻¹ • w (φ n)) d) atTop (𝓝 (inner ℝ d d)) := hlim'.inner tendsto_const_nhds
      rw [real_inner_self_eq_norm_sq, hdn, one_pow] at h4
      have h5 := hrφ.atTop_mul_pos one_pos h4
      obtain ⟨n, hn, hn2⟩ := ((eventually_all.2 h3).and (h5.eventually_gt_atTop 1)).exists
      rw [real_inner_smul_left, mul_inv_cancel_left₀ (hpos _).ne'] at hn2
      have hA' : ∀ j, A j (w (φ n) - d) = A j (w (φ n)) := fun j => by rw [map_sub, hA j, sub_zero]
      obtain ⟨h6, h7⟩ := hsame _ (hwT (φ n)).1 _ hn hA'
      have h8 := hwmin (φ n) _ ⟨h6, by rw [h7]; exact (hwT _).2⟩ hA'
      have h9 := norm_sub_sq_real (w (φ n)) d
      rw [hdn] at h9
      nlinarith [norm_nonneg (w (φ n)), norm_nonneg (w (φ n) - d)]
  obtain ⟨R, hR⟩ := key
  obtain ⟨u, huT, huR, -⟩ := hR v0 ⟨hv0, le_rfl⟩
  have hK : IsCompact (T ∩ Metric.closedBall 0 R) := (isCompact_closedBall (0 : V) R).inter_left hTc
  have husc : UpperSemicontinuousOn f (T ∩ Metric.closedBall 0 R) := by
    intro x hx y hy
    by_contra hnot
    have h1 : ∃ᶠ z in 𝓝[T ∩ Metric.closedBall 0 R] x, z ∈ {v | v ∈ P ∧ y ≤ f v} :=
      ((not_eventually.1 hnot).and_eventually self_mem_nhdsWithin).mono fun z hz => ⟨hz.2.1.1, not_lt.1 hz.1⟩
    exact absurd ((hclosed y).mem_of_frequently_of_tendsto h1 (tendsto_nhdsWithin_of_tendsto_nhds tendsto_id)).2 (not_le.2 hy)
  obtain ⟨m, hm, hmax⟩ := UpperSemicontinuousOn.exists_isMaxOn (⟨u, huT, mem_closedBall_zero_iff.2 huR⟩ : (T ∩ Metric.closedBall 0 R).Nonempty) hK husc
  refine ⟨m, hm.1.1, fun w hw => ?_⟩
  rcases le_total (f v0) (f w) with h | h
  · obtain ⟨w', hw', hwR, e⟩ := hR w ⟨hw, h⟩
    have h1 := hmax (show w' ∈ T ∩ Metric.closedBall 0 R from ⟨hw', mem_closedBall_zero_iff.2 hwR⟩)
    rw [← (hsame w hw w' (hP _ hw'.1) e).2]
    exact h1
  · exact h.trans hm.1.2

/-- Finitely many linear limits, and a function of finitely or infinitely many linear numbers of the parameters: if it goes to minus infinity along every
sequence that runs off in a direction in which some number moves, it has a highest point. -/
theorem exists_highest {V K J : Type*} [AddCommGroup V] [Module ℝ V] [TopologicalSpace V] [IsTopologicalAddGroup V] [ContinuousSMul ℝ V] [T2Space V]
    [FiniteDimensional ℝ V] [Finite K]
    (C : K → V →ₗ[ℝ] ℝ) (c : K → ℝ) (A : J → V →ₗ[ℝ] ℝ) {P : Set V} {f : V → ℝ} (hP : ∀ v ∈ P, ∀ k, 0 ≤ c k + C k v)
    (hsame : ∀ v ∈ P, ∀ w, (∀ k, 0 ≤ c k + C k w) → (∀ j, A j w = A j v) → w ∈ P ∧ f w = f v)
    (hclosed : ∀ M, IsClosed {v | v ∈ P ∧ M ≤ f v})
    (hfar : ∀ (v : ℕ → V) (r : ℕ → ℝ) (d : V), (∀ n, v n ∈ P) → Tendsto r atTop atTop → Tendsto (fun n => (r n)⁻¹ • v n) atTop (𝓝 d) →
      (∀ k, 0 ≤ C k d) → (∃ j, A j d ≠ 0) → ∀ M, ∃ n, f (v n) < M)
    (hne : P.Nonempty) : ∃ v ∈ P, ∀ w ∈ P, f w ≤ f v := by
  let E := toEuclidean (E := V)
  let S := E.symm
  obtain ⟨v0, hv0⟩ := hne
  obtain ⟨v, hv, h⟩ := exists_highest_inner (fun k => (C k).comp S.toLinearMap) c (fun j => (A j).comp S.toLinearMap) (P := S ⁻¹' P) (f := f ∘ S)
    (fun v hv k => hP _ hv k) (fun v hv w hw e => hsame _ hv _ hw e) (fun M => (hclosed M).preimage S.continuous)
    (fun v r d hv hr hd hC hA => by
      refine hfar (fun n => S (v n)) r (S d) hv hr ?_ hC hA
      have := (S.continuous.tendsto d).comp hd
      refine this.congr fun n => ?_
      simp [Function.comp])
    ⟨E v0, by simpa [S] using hv0⟩
  refine ⟨S v, hv, fun w hw => ?_⟩
  have := h (E w) (by simpa [S] using hw)
  simpa [S] using this

end Surpyval.AdditiveHighest

#print axioms Surpyval.AdditiveHighest.exists_highest
