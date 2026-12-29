import Mathlib

/-!
# Regression with a free baseline: Lemma A

`docs/proofs/semiparametric.rst`, "The two parts that every concave case shares". `D` is given by finitely many linear inequalities, `ell x = F (M x)`, where `F` is concave, may be minus infinity (off the
set `U`) and is closed: the points with `F ≥ t` are a closed set.

* `lemmaA_exists`, `lemmaA_same`, `lemmaA_one`: the three statements of Lemma A.
-/

open Filter Topology Set

namespace Surpyval.SemiparametricLemmas

variable {V W κ : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V] [NormedAddCommGroup W] [NormedSpace ℝ W] [FiniteDimensional ℝ W] [Finite κ]

/-- The parameters: finitely many linear inequalities. -/
def Poly (A : κ → V →ₗ[ℝ] ℝ) (b : κ → ℝ) : Set V := {x | ∀ i, b i ≤ A i x}

/-- `F` is closed: the points with `F ≥ t` are a closed set, whatever `t` is. -/
def ClosedFn (U : Set W) (F : W → ℝ) : Prop := ∀ t, IsClosed {u | u ∈ U ∧ t ≤ F u}

/-- `x` is a highest point of `F ∘ M` on `D`. -/
def Best (D : Set V) (M : V →ₗ[ℝ] W) (U : Set W) (F : W → ℝ) (x : V) : Prop := x ∈ D ∧ M x ∈ U ∧ ∀ y ∈ D, M y ∈ U → F (M y) ≤ F (M x)

/-- `ell` goes to minus infinity from `x` along `w`. -/
def Falls (M : V →ₗ[ℝ] W) (U : Set W) (F : W → ℝ) (x w : V) : Prop := ∀ t : ℝ, ∀ᶠ s in atTop, M (x + (s : ℝ) • w) ∈ U → F (M (x + s • w)) < t

omit [FiniteDimensional ℝ W] in
/-- A closed concave function that does not fall below `t` along one half line does not go to minus infinity along a parallel one. `u k` are points with `F ≥ t` that go off in the direction `q`. -/
lemma stays {U : Set W} {F : W → ℝ} (hF : ConcaveOn ℝ U F) (hc : ClosedFn U F) {t : ℝ} {u : ℕ → W} {r : ℕ → ℝ} (hr : Tendsto r atTop atTop) {q : W}
    (hu : ∀ k, u k ∈ U ∧ t ≤ F (u k)) (hq : Tendsto (fun k => (r k)⁻¹ • u k) atTop (𝓝 q)) {u₁ : W} (h1 : u₁ ∈ U) {s : ℝ} (hs : 0 ≤ s) : u₁ + s • q ∈ U ∧ min t (F u₁) ≤ F (u₁ + s • q) := by
  refine (hc (min t (F u₁))).mem_of_tendsto (f := fun k => (1 - s * (r k)⁻¹) • u₁ + (s * (r k)⁻¹) • u k) (b := atTop) ?_ ?_
  · have h0 : Tendsto (fun k => s * (r k)⁻¹) atTop (𝓝 0) := by simpa using (tendsto_inv_atTop_zero.comp hr).const_mul s
    have h2 := ((h0.const_sub 1).smul_const u₁).add (hq.const_smul s)
    simp only [sub_zero, one_smul, smul_smul] at h2
    exact h2
  · filter_upwards [hr.eventually_ge_atTop (s + 1)] with k hk
    have hp : 0 < r k := by linarith
    have a0 : 0 ≤ s * (r k)⁻¹ := by positivity
    have a1 : s * (r k)⁻¹ ≤ 1 := by rw [← div_eq_mul_inv, div_le_one hp]; linarith
    refine ⟨hF.1 h1 (hu k).1 (by linarith) a0 (by ring), ?_⟩
    refine le_trans ?_ (hF.2 h1 (hu k).1 (by linarith) a0 (by ring))
    simp only [smul_eq_mul]
    have m1 := min_le_left t (F u₁); have m2 := min_le_right t (F u₁); have := (hu k).2
    nlinarith

/-- The core, in a space with an inner product: of the points with the same `M x` the one nearest to 0 is taken, and these stay bounded. -/
lemma core {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {A : κ → E →ₗ[ℝ] ℝ} {b : κ → ℝ} {M : E →ₗ[ℝ] W} {U : Set W} {F : W → ℝ} (hF : ConcaveOn ℝ U F) (hc : ClosedFn U F)
    {x₀ : E} (hx₀ : x₀ ∈ Poly A b) (hU : M x₀ ∈ U) (hopen : ∀ w, (∀ i, 0 ≤ A i w) → M w ≠ 0 → ∃ x ∈ Poly A b, M x ∈ U ∧ Falls M U F x w) : ∃ x, Best (Poly A b) M U F x := by
  have Mc : Continuous M := M.continuous_of_finiteDimensional
  have Ac : ∀ i, Continuous (A i) := fun i => (A i).continuous_of_finiteDimensional
  have Dc : IsClosed (Poly A b) := by
    have : Poly A b = ⋂ i, {x | b i ≤ A i x} := by ext; simp [Poly]
    rw [this]; exact isClosed_iInter fun i => isClosed_le continuous_const (Ac i)
  -- the nearest
  have near : ∀ x ∈ Poly A b, ∃ y ∈ Poly A b, M y = M x ∧ ∀ z ∈ Poly A b, M z = M x → ‖y‖ ≤ ‖z‖ := fun x hx => by
    have cl : IsClosed {y | y ∈ Poly A b ∧ M y = M x} := Dc.inter (isClosed_eq Mc continuous_const)
    obtain ⟨y, hy, hm⟩ := cl.exists_infDist_eq_dist ⟨x, hx, rfl⟩ (0 : E)
    refine ⟨y, hy.1, hy.2, fun z hz hzx => ?_⟩
    have := Metric.infDist_le_dist_of_mem (x := (0:E)) (show z ∈ {y | y ∈ Poly A b ∧ M y = M x} from ⟨hz, hzx⟩)
    rw [hm] at this; simpa [dist_zero_left] using this
  -- they are bounded
  have bdd : ∃ B : ℝ, ∀ y ∈ Poly A b, M y ∈ U → F (M x₀) ≤ F (M y) → (∀ z ∈ Poly A b, M z = M y → ‖y‖ ≤ ‖z‖) → ‖y‖ ≤ B := by
    by_contra hno
    push Not at hno
    choose y hyD hyU hyF hymin hyB using fun k : ℕ => hno k
    have hr : Tendsto (fun k => ‖y k‖) atTop atTop := tendsto_atTop_mono (fun k => (hyB k).le) tendsto_natCast_atTop_atTop
    have hpos : ∀ k, 0 < ‖y k‖ := fun k => (Nat.cast_nonneg k).trans_lt (hyB k)
    have hsph : ∀ k, ‖y k‖⁻¹ • y k ∈ Metric.sphere (0:E) 1 := fun k => by
      rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (hpos k).ne']
    obtain ⟨d, hd, φ, hφ, hlim⟩ := (isCompact_sphere (0:E) 1).tendsto_subseq hsph
    have hr' : Tendsto (fun k => ‖y (φ k)‖) atTop atTop := hr.comp hφ.tendsto_atTop
    have hd1 : ‖d‖ = 1 := by simpa using hd
    have hA : ∀ i, Tendsto (fun k => ‖y (φ k)‖⁻¹ * A i (y (φ k))) atTop (𝓝 (A i d)) := fun i => by
      have := ((Ac i).tendsto d).comp hlim
      refine this.congr fun k => ?_
      simp only [Function.comp_apply, map_smul, smul_eq_mul]
    have hAd : ∀ i, 0 ≤ A i d := fun i => by
      have h2 : Tendsto (fun k => ‖y (φ k)‖⁻¹ * b i) atTop (𝓝 0) := by simpa using (tendsto_inv_atTop_zero.comp hr').mul_const (b i)
      exact le_of_tendsto_of_tendsto' h2 (hA i) fun k => mul_le_mul_of_nonneg_left (hyD (φ k) i) (by positivity)
    by_cases hMd : M d = 0
    · -- one step back along `d` is nearer
      have back : ∀ᶠ k in atTop, y (φ k) - d ∈ Poly A b := by
        have : ∀ i, ∀ᶠ k in atTop, b i ≤ A i (y (φ k) - d) := fun i => by
          rcases (hAd i).eq_or_lt with h | h
          · exact .of_forall fun k => by rw [map_sub, ← h, sub_zero]; exact hyD (φ k) i
          · have h2 : Tendsto (fun k => A i (y (φ k))) atTop atTop := by
              refine (hr'.atTop_mul_pos h (hA i)).congr fun k => ?_
              rw [← mul_assoc, mul_inv_cancel₀ (hpos (φ k)).ne', one_mul]
            filter_upwards [h2.eventually_ge_atTop (b i + A i d)] with k hk
            rw [map_sub]; linarith
        exact eventually_all.2 this
      have inn : ∀ᶠ k in atTop, 1 / 2 * ‖y (φ k)‖ < inner ℝ (y (φ k)) d := by
        have h2 : Tendsto (fun k => inner ℝ (‖y (φ k)‖⁻¹ • y (φ k)) d) atTop (𝓝 (inner ℝ d d)) := hlim.inner tendsto_const_nhds
        rw [real_inner_self_eq_norm_sq, hd1] at h2
        filter_upwards [h2.eventually_const_lt (show (1/2 : ℝ) < 1 ^ 2 by norm_num)] with k hk
        rw [real_inner_smul_left, inv_mul_eq_div, lt_div_iff₀ (hpos _)] at hk
        exact hk
      obtain ⟨k, h1, h2, h3⟩ := (back.and (inn.and (hr'.eventually_ge_atTop 2))).exists
      have h4 := hymin (φ k) _ h1 (by rw [map_sub, hMd, sub_zero])
      have h5 : ‖y (φ k) - d‖ ^ 2 = ‖y (φ k)‖ ^ 2 - 2 * inner ℝ (y (φ k)) d + ‖d‖ ^ 2 := norm_sub_sq_real _ _
      rw [hd1] at h5
      nlinarith [norm_nonneg (y (φ k)), norm_nonneg (y (φ k) - d)]
    · obtain ⟨x, hxD, hxU, hfall⟩ := hopen d hAd hMd
      have hq : Tendsto (fun k => ‖y (φ k)‖⁻¹ • M (y (φ k))) atTop (𝓝 (M d)) := by
        have := (Mc.tendsto d).comp hlim
        refine this.congr fun k => ?_
        simp only [Function.comp_apply, map_smul]
      obtain ⟨s, h1, h2⟩ := ((hfall (min (F (M x₀)) (F (M x)))).and (eventually_ge_atTop 0)).exists
      have h3 := stays hF hc hr' (fun k => ⟨hyU (φ k), hyF (φ k)⟩) hq hxU h2
      rw [map_add, map_smul] at h1
      exact absurd (h1 h3.1) (not_lt.2 h3.2)
  obtain ⟨B, hB⟩ := bdd
  -- a highest value on a closed and bounded set
  set K : Set E := {y | y ∈ Poly A b ∧ (M y ∈ U ∧ F (M x₀) ≤ F (M y))} ∩ Metric.closedBall 0 B
  have hK : IsCompact K := (isCompact_closedBall 0 B).inter_left (Dc.inter ((hc (F (M x₀))).preimage Mc))
  obtain ⟨y₀, h1, h2, h3⟩ := near x₀ hx₀
  have ne : K.Nonempty := ⟨y₀, ⟨h1, by rw [h2]; exact ⟨hU, le_rfl⟩⟩, mem_closedBall_zero_iff.2 (hB y₀ h1 (by rw [h2]; exact hU) (by rw [h2]) fun z hz e => h3 z hz (e.trans h2))⟩
  have usc : UpperSemicontinuousOn (fun y => F (M y)) K := fun y hy c hyc => by
    have cl : IsClosed {z : E | M z ∈ U ∧ c ≤ F (M z)} := (hc c).preimage Mc
    have : {z : E | M z ∈ U ∧ c ≤ F (M z)}ᶜ ∈ 𝓝 y := cl.isOpen_compl.mem_nhds fun h => absurd h.2 (not_le.2 hyc)
    filter_upwards [mem_nhdsWithin_of_mem_nhds this, self_mem_nhdsWithin] with z hz hzK
    by_contra h
    exact hz ⟨hzK.1.2.1, not_lt.1 h⟩
  obtain ⟨x, hxK, hmax⟩ := usc.exists_isMaxOn ne hK
  refine ⟨x, hxK.1.1, hxK.1.2.1, fun y hy hyU => ?_⟩
  rcases le_or_gt (F (M x₀)) (F (M y)) with h | h
  · obtain ⟨z, g1, g2, g3⟩ := near y hy
    have := hmax (show z ∈ K from ⟨⟨g1, by rw [g2]; exact ⟨hyU, h⟩⟩, mem_closedBall_zero_iff.2 (hB z g1 (by rw [g2]; exact hyU) (by rw [g2]; exact h) fun w hw e => g3 w hw (e.trans g2))⟩)
    simp only [mem_ofPred_eq, g2] at this; exact this
  · exact h.le.trans hxK.1.2.2

/-- **Lemma A** of semiparametric.rst: if from some point of `D` with a finite log-likelihood it goes to minus infinity along every open direction `w` with `M w ≠ 0`, there is a highest point on `D`. -/
theorem lemmaA_exists {A : κ → V →ₗ[ℝ] ℝ} {b : κ → ℝ} {M : V →ₗ[ℝ] W} {U : Set W} {F : W → ℝ} (hF : ConcaveOn ℝ U F) (hc : ClosedFn U F) (h0 : ∃ x ∈ Poly A b, M x ∈ U)
    (hopen : ∀ w, (∀ i, 0 ≤ A i w) → M w ≠ 0 → ∃ x ∈ Poly A b, M x ∈ U ∧ Falls M U F x w) : ∃ x, Best (Poly A b) M U F x := by
  let e : V ≃L[ℝ] EuclideanSpace ℝ (Fin (Module.finrank ℝ V)) := toEuclidean
  obtain ⟨x₀, hx₀, hU⟩ := h0
  have key := core (A := fun i => (A i).comp e.symm.toLinearEquiv.toLinearMap) (b := b) (M := M.comp e.symm.toLinearEquiv.toLinearMap) hF hc (x₀ := e x₀) (fun i => by simpa using hx₀ i) (by simpa using hU) fun w hw hMw => by
    obtain ⟨x, h1, h2, h3⟩ := hopen (e.symm w) hw hMw
    refine ⟨e x, fun i => by simpa using h1 i, by simpa using h2, fun t => ?_⟩
    filter_upwards [h3 t] with s hs
    simpa using hs
  obtain ⟨x, h1, h2, h3⟩ := key
  refine ⟨e.symm x, h1, h2, fun y hy hyU => ?_⟩
  have := h3 (e y) (fun i => by simpa using hy i) (by simpa using hyU)
  simpa using this

omit [FiniteDimensional ℝ V] [FiniteDimensional ℝ W] [Finite κ] in
/-- **Lemma A**, the second statement: if `F` is strictly concave, `M x` is the same at every highest point. -/
theorem lemmaA_same {A : κ → V →ₗ[ℝ] ℝ} {b : κ → ℝ} {M : V →ₗ[ℝ] W} {U : Set W} {F : W → ℝ} (hF : StrictConcaveOn ℝ U F) {x y : V} (hx : Best (Poly A b) M U F x) (hy : Best (Poly A b) M U F y) : M x = M y := by
  by_contra hne
  have h1 := hF.2 hx.2.1 hy.2.1 hne (by norm_num : (0:ℝ) < 1/2) (by norm_num : (0:ℝ) < 1/2) (by norm_num)
  have hD : (1/2:ℝ) • x + (1/2:ℝ) • y ∈ Poly A b := fun i => by
    have a := hx.1 i; have b := hy.1 i
    simp only [map_add, map_smul, smul_eq_mul]; linarith
  have h2 := hx.2.2 _ hD (by rw [map_add, map_smul, map_smul]; exact hF.1 hx.2.1 hy.2.1 (by norm_num) (by norm_num) (by norm_num))
  rw [map_add, map_smul, map_smul] at h2
  have h3 := hx.2.2 y hy.1 hy.2.1
  have h4 := hy.2.2 x hx.1 hx.2.1
  simp only [smul_eq_mul] at h1
  linarith

omit [FiniteDimensional ℝ V] [FiniteDimensional ℝ W] [Finite κ] in
/-- **Lemma A**, the last statement: there is one highest point at most if `M w = 0` only for `w = 0`. -/
theorem lemmaA_one {A : κ → V →ₗ[ℝ] ℝ} {b : κ → ℝ} {M : V →ₗ[ℝ] W} {U : Set W} {F : W → ℝ} (hF : StrictConcaveOn ℝ U F) (hM : ∀ w, M w = 0 → w = 0) {x y : V} (hx : Best (Poly A b) M U F x) (hy : Best (Poly A b) M U F y) : x = y :=
  sub_eq_zero.1 (hM _ (by rw [map_sub, lemmaA_same hF hx hy, sub_self]))

/-! ## Sums of parts that are at most 0 -/

section Sums

variable {J : Type*} [Fintype J]

omit [NormedSpace ℝ W] [FiniteDimensional ℝ W] in
/-- A sum of parts that are at most 0, closed and continuous where they are finite, is closed. -/
lemma closed_sum {U : J → Set W} {F : J → W → ℝ} (hc : ∀ j, ClosedFn (U j) (F j)) (hcont : ∀ j, ContinuousOn (F j) (U j)) (hneg : ∀ j, ∀ u ∈ U j, F j u ≤ 0) :
    ClosedFn (⋂ j, U j) fun u => ∑ j, F j u := fun t => by
  classical
  set C : Set W := ⋂ j, {u | u ∈ U j ∧ t ≤ F j u}
  have hC : IsClosed C := isClosed_iInter fun j => hc j t
  have cont : ContinuousOn (fun u => ∑ j, F j u) C := continuousOn_finsetSum _ fun j _ => (hcont j).mono fun u hu => (mem_iInter.1 hu j).1
  have e : {u | u ∈ ⋂ j, U j ∧ t ≤ ∑ j, F j u} = C ∩ (fun u => ∑ j, F j u) ⁻¹' Ici t := by
    ext u
    constructor
    · rintro ⟨h1, h2⟩
      refine ⟨mem_iInter.2 fun j => ⟨mem_iInter.1 h1 j, ?_⟩, h2⟩
      have := Finset.add_sum_erase Finset.univ (fun j => F j u) (Finset.mem_univ j)
      have h3 : ∑ i ∈ Finset.univ.erase j, F i u ≤ 0 := Finset.sum_nonpos fun i _ => hneg i u (mem_iInter.1 h1 i)
      have h2' : t ≤ ∑ j, F j u := h2
      linarith
    · rintro ⟨h1, h2⟩
      exact ⟨mem_iInter.2 fun j => (mem_iInter.1 h1 j).1, h2⟩
  rw [e]; exact cont.preimage_isClosed_of_isClosed hC isClosed_Ici

variable {X : J → Type*} [∀ j, AddCommGroup (X j)] [∀ j, Module ℝ (X j)]

omit [FiniteDimensional ℝ W] in
/-- A sum of strictly concave functions of parts `π j u` that together give `u` is strictly concave. -/
lemma strict_sum {I : ∀ j, Set (X j)} {G : ∀ j, X j → ℝ} (π : ∀ j, W →ₗ[ℝ] X j) (hG : ∀ j, StrictConcaveOn ℝ (I j) (G j)) (inj : ∀ u v, (∀ j, π j u = π j v) → u = v) :
    StrictConcaveOn ℝ (⋂ j, π j ⁻¹' I j) fun u => ∑ j, G j (π j u) := by
  refine ⟨convex_iInter fun j => (hG j).1.linear_preimage (π j), fun x hx y hy hxy a b ha hb hab => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  obtain ⟨j, hj⟩ : ∃ j, π j x ≠ π j y := by by_contra h; push Not at h; exact hxy (inj x y h)
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩
  · have := (hG i).concaveOn.2 (mem_iInter.1 hx i) (mem_iInter.1 hy i) ha.le hb.le hab
    simpa [map_add, map_smul] using this
  · have := (hG j).2 (mem_iInter.1 hx j) (mem_iInter.1 hy j) hj ha hb hab
    simpa [map_add, map_smul] using this

omit [FiniteDimensional ℝ V] [FiniteDimensional ℝ W] in
/-- One part that goes to minus infinity takes the sum with it. -/
lemma falls_of_part {M : V →ₗ[ℝ] W} {U : J → Set W} {F : J → W → ℝ} (hneg : ∀ j, ∀ u ∈ U j, F j u ≤ 0) {x w : V} (j : J) (h : Falls M (U j) (F j) x w) :
    Falls M (⋂ j, U j) (fun u => ∑ j, F j u) x w := fun t => by
  classical
  filter_upwards [h t] with s hs hU
  have := Finset.add_sum_erase Finset.univ (fun j => F j (M (x + s • w))) (Finset.mem_univ j)
  have h3 : ∑ i ∈ Finset.univ.erase j, F i (M (x + s • w)) ≤ 0 := Finset.sum_nonpos fun i _ => hneg i _ (mem_iInter.1 hU i)
  linarith [hs (mem_iInter.1 hU j)]

end Sums

#print axioms lemmaA_exists
#print axioms lemmaA_same
#print axioms lemmaA_one

end Surpyval.SemiparametricLemmas
