import SurpyvalProofs.GeneralProverBoxes

/-!
# The peak's box, from the ranges in the turned parameters

`docs/proofs/general_prover.rst`, Theorem 3. The code works the slopes and second derivatives out in `u`, with `fit + S u` for the parameters, over ranges that hold all of the peak's box. `peak_from_ranges`: these ranges give all that Theorem 3 asks (`Peak`), so that `peak_gap`, `peak_one`, `peak_near`, `peak_local` and
`peak_only_local` hold. The norm of the second derivatives plus 1 is bounded by the root of the sum of the squares of the largest entries, as in the code.
-/

open Set Filter Topology Matrix

namespace Surpyval.GeneralProver

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ] {strict turn : Prop} {L : (ι → ℝ) → EReal}

/-- A convex set with an inside is roomy. -/
lemma roomy_convex {W : Set κ} {X : Set (κ → ℝ)} (hX : Convex ℝ X) (inside : (interior X).Nonempty) : Roomy W X := by
  have h := (subset_closure (s := X)).trans (hX.closure_interior_eq_closure_of_nonempty_interior inside).ge
  refine h.trans (closure_mono fun x hx => ⟨interior_subset hx, fun j _ => ?_⟩)
  have c : Tendsto (fun t : ℝ => x + t • (Pi.single j 1 : κ → ℝ)) (𝓝 0) (𝓝 x) := by
    have : Continuous fun t : ℝ => x + t • (Pi.single j 1 : κ → ℝ) := by fun_prop
    simpa using this.tendsto 0
  exact uniqueDiffWithinAt_of_mem_nhds (c (mem_interior_iff_mem_nhds.mp hx))

omit [DecidableEq κ] in
/-- The norm of a matrix is at most the root of the sum of its squares. -/
lemma squares_bound {A : κ → κ → ℝ} {err : ℝ} (h0 : 0 ≤ err) (h : ∑ i, ∑ j, A i j ^ 2 ≤ err ^ 2) (u : κ → ℝ) : ∑ i, ∑ j, u i * A i j * u j ≤ err * ∑ j, u j ^ 2 := by
  have c := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (κ × κ)) (fun p => A p.1 p.2) (fun p => u p.1 * u p.2)
  have e1 : ∑ p : κ × κ, A p.1 p.2 * (u p.1 * u p.2) = ∑ i, ∑ j, u i * A i j * u j := by
    rw [Fintype.sum_prod_type]; exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have e2 : ∑ p : κ × κ, (u p.1 * u p.2) ^ 2 = (∑ j, u j ^ 2) ^ 2 := by
    rw [Fintype.sum_prod_type, sq, Finset.sum_mul_sum]; exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have e3 : ∑ p : κ × κ, A p.1 p.2 ^ 2 = ∑ i, ∑ j, A i j ^ 2 := by rw [Fintype.sum_prod_type]
  rw [e1, e2, e3] at c
  have n : 0 ≤ ∑ j, u j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  refine abs_le_of_sq_le_sq' (c.trans ?_) (mul_nonneg h0 n) |>.2
  rw [mul_pow]; exact mul_le_mul_of_nonneg_right h (sq_nonneg _)

/-- **Theorem 3 from the ranges.** `B` is the box from `lo` to `hi`, inside which the fit is in its free parameters; the held ones are at an end `e` of it. The columns of `S` are the directions of `u` in the free parameters, and `R` is its inverse there. Over `B` (`big`) the formula has a ceiling below infinity, and in each held parameter the range of the slope says that
it falls away from the end; in `u` (`turned`), over the points of `B` with the held parameters at their ends, the ranges `H'` of the second derivatives, plus 1 on the diagonal, are at most `A i j` in size with the root of the sum of squares at most `err < 1`; and at the fit (`here`) the slopes are at most `c j` in size, with the root of the sum of squares at most `γ`. -/
theorem peak_from_ranges {lo hi fit e : ι → ℝ} {held : Finset ι} {S : Matrix ι κ ℝ} {R : Matrix κ ι ℝ} {V V' V₀ : Span} {D : ι → Option Span} {H : ι → ι → Option Span} {D' D₀ : κ → Option Span} {H' H₀ : κ → κ → Option Span} {A : κ → κ → ℝ} {c : κ → ℝ} {err γ : ℝ}
    (fitIn : fit ∈ face lo hi e held) (atEnd : ∀ i ∈ held, e i = lo i ∨ e i = hi i) (inner : ∀ i ∉ held, lo i < fit i ∧ fit i < hi i) (free : ∀ u : κ → ℝ, ∀ i ∈ held, (S *ᵥ u) i = 0) (RS : R * S = 1) (SR : ∀ v : ι → ℝ, (∀ i ∈ held, v i = 0) → S *ᵥ (R *ᵥ v) = v)
    (big : Works (Icc lo hi) strict turn L V D H) (hV : V.hi < ⊤) (real : L fit ≠ ⊥) (falls : ∀ i ∈ held, (e i = hi i ∧ 0 < (ends (D i)).lo) ∨ (e i = lo i ∧ (ends (D i)).hi < 0))
    (turned : Works {u | fit + S *ᵥ u ∈ face lo hi e held} True True (fun u => L (fit + S *ᵥ u)) V' D' H') (two : ∀ j, Ends (D' j)) (two' : ∀ i j, Ends (H' i j)) (hA : ∀ i j, ∀ m : ℝ, (ends (H' i j)).has m → |m + if i = j then 1 else 0| ≤ A i j) (err0 : 0 ≤ err) (err1 : err < 1)
    (hAe : ∑ i, ∑ j, A i j ^ 2 ≤ err ^ 2) (here : Works {0} True True (fun u => L (fit + S *ᵥ u)) V₀ D₀ H₀) (two₀ : ∀ j, Ends (D₀ j)) (hc : ∀ j, ∀ m : ℝ, (ends (D₀ j)).has m → |m| ≤ c j) (γ0 : 0 ≤ γ) (hγ : ∑ j, c j ^ 2 ≤ γ ^ 2) :
    ∃ g M, Peak L lo hi fit e held (fun x => (L x).toReal) g M S err γ := by
  set X : Set (κ → ℝ) := {u | fit + S *ᵥ u ∈ face lo hi e held} with hX
  have cS : Continuous fun u : κ → ℝ => fit + S *ᵥ u := by fun_prop
  have conv : Convex ℝ (face lo hi e held) := fun x hx y hy a b ha hb hab => ⟨convex_Icc lo hi hx.1 hy.1 ha hb hab, fun i hi' => by
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, hx.2 i hi', hy.2 i hi']; rw [← add_mul, hab, one_mul]⟩
  have convX : Convex ℝ X := fun x hx y hy a b ha hb hab => by
    have k := conv hx hy ha hb hab
    have e : a • (fit + S *ᵥ x) + b • (fit + S *ᵥ y) = fit + S *ᵥ (a • x + b • y) := by
      rw [mulVec_add, mulVec_smul, mulVec_smul, smul_add, smul_add]
      have : a • fit + b • fit = fit := by rw [← add_smul, hab, one_smul]
      rw [show a • fit + a • S *ᵥ x + (b • fit + b • S *ᵥ y) = (a • fit + b • fit) + (a • S *ᵥ x + b • S *ᵥ y) by abel, this]
    rw [e] at k; exact k
  have zeroX : (0 : κ → ℝ) ∈ X := by simp only [hX, mem_ofPred_eq, mulVec_zero, add_zero]; exact fitIn
  -- 0 is inside
  have ins : (interior X).Nonempty := ⟨0, mem_interior_iff_mem_nhds.mpr (by
    have near : ∀ᶠ u : κ → ℝ in 𝓝 0, ∀ i, i ∉ held → lo i < (fit + S *ᵥ u) i ∧ (fit + S *ᵥ u) i < hi i := by
      rw [eventually_all]
      intro i
      by_cases h : i ∈ held
      · exact Eventually.of_forall fun u k => absurd h k
      · have c : Tendsto (fun u : κ → ℝ => (fit + S *ᵥ u) i) (𝓝 0) (𝓝 (fit i)) := by
          have := ((continuous_apply i).comp cS).tendsto 0
          simp only [Function.comp_def, mulVec_zero, add_zero] at this; exact this
        filter_upwards [c.eventually (lt_mem_nhds (inner i h).1), c.eventually (gt_mem_nhds (inner i h).2)] with u h1 h2 _ using ⟨h1, h2⟩
    filter_upwards [near] with u hu
    have eq : ∀ i ∈ held, (fit + S *ᵥ u) i = fit i := fun i hi' => by simp [free u i hi']
    refine ⟨⟨fun i => ?_, fun i => ?_⟩, fun i hi' => by rw [eq i hi']; exact fitIn.2 i hi'⟩ <;> by_cases h : i ∈ held
    · rw [eq i h]; exact fitIn.1.1 i
    · exact (hu i h).1.le
    · rw [eq i h]; exact fitIn.1.2 i
    · exact (hu i h).2.le)⟩
  have one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice (univ : Set κ) x := fun x _ y _ i hi' => absurd (mem_univ i) hi'
  -- the places in `u`
  set toU : (ι → ℝ) → κ → ℝ := fun x => R *ᵥ (x - fit) with htoU
  have back : ∀ x ∈ face lo hi e held, fit + S *ᵥ toU x = x := fun x hx => by
    rw [htoU]; simp only
    rw [SR _ fun i hi' => by simp [hx.2 i hi', fitIn.2 i hi']]; abel
  have inX : ∀ x ∈ face lo hi e held, toU x ∈ X := fun x hx => by simp only [hX, mem_ofPred_eq]; rw [back x hx]; exact hx
  have uline : ∀ (x y : ι → ℝ) (t : ℝ), toU (x + t • (y - x)) = toU x + t • (toU y - toU x) := fun x y t => by
    simp only [htoU]
    rw [← mulVec_sub, ← mulVec_smul, ← mulVec_add]; congr 1; module
  have udiff : ∀ x y : ι → ℝ, toU y - toU x = R *ᵥ (y - x) := fun x y => by simp only [htoU]; rw [← mulVec_sub]; congr 1; abel
  have u0 : toU fit = 0 := by simp [htoU]
  have fitX : fit + S *ᵥ (0 : κ → ℝ) = fit := by simp
  have topfit : L fit ≠ ⊤ := ((ranges_hold_value big fit fitIn.1).2.trans_lt hV).ne
  rcases smooth_there turned (W := univ) one fun j _ => two j with ⟨a, ha, ff⟩ | ⟨G, F, F2⟩
  · exfalso
    have k := (ff 0 zeroX).self_of_nhdsWithin (self_slice 0)
    simp only [fitX] at k
    rcases ha with rfl | rfl
    · exact topfit k
    · exact real k
  obtain ⟨K, k, -⟩ := F2 (Or.inr ⟨trivial, roomy_convex convX ins⟩) fun i _ j _ => two' i j
  have T := fine_twice convX one F k
  have num : ∀ x ∈ face lo hi e held, L x ≠ ⊤ ∧ L x ≠ ⊥ := fun x hx => by
    have := (F.near _ (inX x hx)).self_of_nhdsWithin (self_slice _)
    simp only [back x hx] at this; exact this
  refine ⟨fun x => G (toU x) ᵥ* R, fun x => Rᵀ * Matrix.of (K (toU x)) * R, ?_⟩
  have quad : ∀ (z : ι → ℝ) (v : ι → ℝ), v ⬝ᵥ (Rᵀ * Matrix.of (K (toU z)) * R) *ᵥ v = (R *ᵥ v) ⬝ᵥ Matrix.of (K (toU z)) *ᵥ (R *ᵥ v) := fun z v => by
    rw [Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  have RSu : ∀ u : κ → ℝ, R *ᵥ (S *ᵥ u) = u := fun u => by rw [mulVec_mulVec, RS, one_mulVec]
  refine ⟨fitIn, atEnd, fun i hi' x hx s hs near => falls_to_end big hV (falls i hi') hx hs near, fun x hx => (is_real (num x hx)).symm, ?_, ?_, fun v hv => ⟨R *ᵥ v, SR v hv⟩, free, err1, fun z hz u => ?_, γ0, fun u => ?_⟩
  · have ct : ContinuousOn (fun x => (L (fit + S *ᵥ toU x)).toReal) (face lo hi e held) := (F.on one).comp (by fun_prop : Continuous toU).continuousOn inX
    exact ct.congr fun x hx => by simp only [back x hx]
  · refine ⟨conv, fun x hx y hy t ht => ?_, fun x hx y hy t ht => ?_⟩
    · have d := T.d1 _ (inX x hx) _ (inX y hy) t ht
      have e : ∀ s : ℝ, toU x + s • (toU y - toU x) = toU (x + s • (y - x)) := fun s => (uline x y s).symm
      simp only [e] at d
      rw [udiff] at d
      rw [← dotProduct_mulVec]
      refine d.congr (fun s hs => ?_) ?_
      · rw [back _ (on_way conv hx hy hs)]
      · rw [back _ (on_way conv hx hy ht)]
    · have d := T.d2 _ (inX x hx) _ (inX y hy) t ht
      have e : ∀ s : ℝ, toU x + s • (toU y - toU x) = toU (x + s • (y - x)) := fun s => (uline x y s).symm
      simp only [e] at d
      rw [udiff] at d
      simp only [quad, ← dotProduct_mulVec]
      exact d
  · rw [quad, RSu]
    have b := squares_bound (A := fun i j => K (toU z) i j + if i = j then 1 else 0) err0 (le_trans (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => by
      have := hA i j _ (k.mem _ (inX z hz) i (mem_univ i) j (mem_univ j))
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) this 2) hAe) u
    have s : ∑ i, ∑ j, u i * (K (toU z) i j + if i = j then 1 else 0) * u j = u ⬝ᵥ Matrix.of (K (toU z)) *ᵥ u + ∑ j, u j ^ 2 := by
      simp only [dotProduct, mulVec, Matrix.of_apply, mul_add, add_mul, Finset.sum_add_distrib, Finset.mul_sum]
      congr 1
      · exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      · refine Finset.sum_congr rfl fun i _ => ?_
        simp [sq]
    rw [s] at b; linarith
  · rw [← dotProduct_mulVec, RSu, u0]
    have m : ∀ j, |G 0 j| ≤ c j := fun j => hc j _ (slope_at_point F zeroX (mem_univ j) here (two₀ j))
    have cs := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (G 0) u
    refine cs.trans (mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _))
    refine Real.sqrt_le_iff.mpr ⟨γ0, le_trans (Finset.sum_le_sum fun j _ => ?_) hγ⟩
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (m j) 2

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.peak_from_ranges
