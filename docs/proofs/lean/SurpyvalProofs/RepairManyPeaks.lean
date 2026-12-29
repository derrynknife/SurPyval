import SurpyvalProofs.RepairPfaffAges

/-!
# Imperfect repair: there is a bound on the peaks (`docs/proofs/repair.rst`, Theorem 19)

**This rests on a theorem that is not proven here**: `Khovanskii` (`RepairPfaff.lean`) is a hypothesis of every statement of this file that needs it.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairManyPeaks

open RepairAges (reach)
open RepairRows Rows RepairBest RepairProfile RepairPeaks RepairTwoPeaks RepairPfaff RepairPfaffAges RepairSard

variable {ι : Type*} [Fintype ι] {S : Rows ι 0}

/-! ## The slopes -/

/-- `P` of the page over `(s, t)`, with `q = e ^ s` and `b = e ^ t`. -/
noncomputable def flat (S : Rows ι 0) (x : ℝ × ℝ) : ℝ := profile S one (exp x.1) (exp x.2)

/-- The polynomials of the ages. -/
structure Ages (S : Rows ι 0) (n : ℕ) (U V : ι → Polynomial ℝ) : Prop where
  u : ∀ r q, (U r).eval q = S.u r q
  v : ∀ r q, S.d r ≠ 0 → (V r).eval q = S.v r q
  /-- (a first row has its end once more in place of its start) -/
  v0 : ∀ r, S.d r = 0 → V r = U r
  du : ∀ r, (U r).natDegree ≤ n
  dv : ∀ r, (V r).natDegree ≤ n

omit [Fintype ι] in
lemma exists_ages (h : S.Legal) {n : ℕ} (hd : ∀ r, S.d r ≤ n) : ∃ U V, Ages S n U V := by
  have key : ∀ r, ∃ V : Polynomial ℝ, V.natDegree ≤ n ∧ ∀ q, V.eval q = S.v r q := fun r => by
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · exact ⟨0, by simp, fun q => by rw [(h.start r e).2]; simp⟩
    · obtain ⟨⟨c, -, -, hc⟩, -⟩ := (h.later r e).1
      refine ⟨∑ j ∈ Icc 1 (S.d r), Polynomial.C (c j) * Polynomial.X ^ j, ?_, fun q => ?_⟩
      · refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun j hj => ?_
        exact (Polynomial.natDegree_C_mul_X_pow_le _ _).trans ((mem_Icc.1 hj).2.trans (hd r))
      · rw [hc, Polynomial.eval_finsetSum]; simp
  choose V h1 h2 using key
  have hU : ∀ r, (V r + Polynomial.C (S.x r)).natDegree ≤ n := fun r => (Polynomial.natDegree_add_le _ _).trans (max_le (h1 r) (by simp))
  exact ⟨fun r => V r + Polynomial.C (S.x r), fun r => if S.d r = 0 then V r + Polynomial.C (S.x r) else V r, fun r q => by simp [h2, Rows.u],
    fun r q hr => by rw [ite_eq_right hr, h2], fun r hr => ite_eq_left hr, hU, fun r => by split_ifs; exacts [hU r, h1 r]⟩

/-- The list of the ages: two for each row. -/
noncomputable def ageList (U V : ι → Polynomial ℝ) : List (Polynomial ℝ) := univ.toList.map U ++ univ.toList.map V

lemma ageList_length (U V : ι → Polynomial ℝ) : (ageList U V).length = 2 * Fintype.card ι := by
  simp [ageList, Finset.length_toList, two_mul]

lemma ageList_mem {U V : ι → Polynomial ℝ} (r : ι) : U r ∈ ageList U V ∧ V r ∈ ageList U V := by simp [ageList]

variable {n : ℕ} {U V : ι → Polynomial ℝ}

lemma age_pos (h : S.Legal) (ht : ¬S.Tied) (A : Ages S n U V) : ∀ Y ∈ ageList U V, ∀ x, 0 < age Y x := by
  have hu : ∀ r x, 0 < age (U r) x := fun r x => by
    rw [age, A.u]; exact h.u_pos (h.x_pos ht r) (exp_pos _).le
  intro Y hY x
  simp only [ageList, List.mem_append, List.mem_map, mem_toList, mem_univ, true_and] at hY
  rcases hY with ⟨r, rfl⟩ | ⟨r, rfl⟩
  · exact hu r x
  · by_cases hd : S.d r = 0
    · rw [A.v0 r hd]; exact hu r x
    · rw [age, A.v r _ hd]; exact (h.later r (Nat.pos_of_ne_zero hd)).1.pos (Nat.pos_of_ne_zero hd) (exp_pos _)

/-- `M` of the page, ... -/
noncomputable def mass (S : Rows ι 0) (U V : ι → Polynomial ℝ) (x : ℝ × ℝ) : ℝ := ∑ r, (agePow (U r) x + (if S.d r = 0 then 0 else -1) * agePow (V r) x)

/-- The slopes of a power, ... -/
noncomputable def powS (Y : Polynomial ℝ) (x : ℝ × ℝ) : ℝ := bE x * (ageSlope Y x * ageInv Y x) * agePow Y x
/-- ... in `s` and in `t`; ... -/
noncomputable def powT (Y : Polynomial ℝ) (x : ℝ × ℝ) : ℝ := bE x * ageLog Y x * agePow Y x
/-- ... those of `M`; ... -/
noncomputable def massS (S : Rows ι 0) (U V : ι → Polynomial ℝ) (x : ℝ × ℝ) : ℝ := ∑ r, (powS (U r) x + (if S.d r = 0 then 0 else -1) * powS (V r) x)
/-- ... -/
noncomputable def massT (S : Rows ι 0) (U V : ι → Polynomial ℝ) (x : ℝ × ℝ) : ℝ := ∑ r, (powT (U r) x + (if S.d r = 0 then 0 else -1) * powT (V r) x)

/-- `M ∂_s P` of the page, ... -/
noncomputable def topS (S : Rows ι 0) (U V : ι → Polynomial ℝ) (x : ℝ × ℝ) : ℝ :=
  (bE x - 1) * (∑ r with S.fail r = true, ageSlope (U r) x * ageInv (U r) x) * mass S U V x - fails S * massS S U V x
/-- ... and `M ∂_t P`. -/
noncomputable def topT (S : Rows ι 0) (U V : ι → Polynomial ℝ) (x : ℝ × ℝ) : ℝ :=
  bE x * (∑ r with S.fail r = true, ageLog (U r) x) * mass S U V x - fails S * massT S U V x + fails S * mass S U V x

lemma mass_eq (h : S.Legal) (A : Ages S n U V) (x : ℝ × ℝ) : mass S U V x = bE x * ∑ r, S.J r (exp x.1) (exp x.2) := by
  rw [mass, mul_sum]
  refine sum_congr rfl fun r _ => ?_
  have hb : 0 < bE x := exp_pos _
  have e : bE x * S.J r (exp x.1) (exp x.2) = S.u r (exp x.1) ^ bE x - S.v r (exp x.1) ^ bE x := by
    rw [Rows.J]; exact mul_div_cancel₀ _ hb.ne'
  rw [e, agePow, age, A.u]
  split_ifs with hd
  · rw [(h.start r hd).2, zero_rpow hb.ne', zero_mul, add_zero, sub_zero]; rfl
  · rw [agePow, age, A.v r _ hd]; ring_nf; rfl

lemma mass_pos (h : S.Legal) (A : Ages S n U V) (x : ℝ × ℝ) : 0 < mass S U V x := by
  rw [mass_eq h A]
  refine mul_pos (exp_pos _) ?_
  have := (good_one h).groupJ_pos h () (exp_pos x.1).le (exp_pos x.2)
  rwa [groupJ_one] at this

lemma flat_eq (h : S.Legal) (A : Ages S n U V) (x : ℝ × ℝ) : flat S x =
    (bE x + -1) * ∑ r with S.fail r = true, ageLog (U r) x + (-(fails S : ℝ) * (log (mass S U V x) + -1 * x.2) + (fails S * log (fails S) - fails S)) := by
  have hJ : 0 < ∑ r, S.J r (exp x.1) (exp x.2) := by
    have := (good_one h).groupJ_pos h () (exp_pos x.1).le (exp_pos x.2)
    rwa [groupJ_one] at this
  have e1 : log (mass S U V x) = x.2 + log (∑ r, S.J r (exp x.1) (exp x.2)) := by
    rw [mass_eq h A, log_mul (show 0 < bE x from exp_pos _).ne' hJ.ne', bE, log_exp]
  have e2 : ∀ r, ageLog (U r) x = log (S.u r (exp x.1)) := fun r => by rw [ageLog, age, A.u]; rfl
  rw [e1]
  simp only [flat, profile, univ_unique, sum_singleton, groupTerm, groupFails_one, groupJ_one, e2, fails, bE]
  ring

/-- **Theorem 19** of repair.rst, "The slopes": those of `P` are `topS / M` and `topT / M`. -/
theorem slopes_flat (h : S.Legal) (ht : ¬S.Tied) (A : Ages S n U V) :
    Slopes (flat S) (fun x => topS S U V x / mass S U V x) fun x => topT S U V x / mass S U V x := by
  have hU : ∀ r x, 0 < age (U r) x := fun r => age_pos h ht A _ (ageList_mem r).1
  have hV : ∀ r x, 0 < age (V r) x := fun r => age_pos h ht A _ (ageList_mem r).2
  have m1 : Slopes (mass S U V) (massS S U V) (massT S U V) := by
    refine Slopes.sum univ fun r _ => ?_
    refine ((slopes_agePow (hU r)).add ((slopes_const (if S.d r = 0 then 0 else -1)).mul (slopes_agePow (hV r)))).of_eq (fun _ => rfl)
      (fun x => ?_) fun x => ?_
    · simp only [powS]; ring
    · simp only [powT]; ring
  have m2 := m1.comp (φ := log) (φ' := fun y => y⁻¹) fun x => hasDerivAt_log (mass_pos h A x).ne'
  have m3 : Slopes (fun x => ∑ r with S.fail r = true, ageLog (U r) x) (fun x => ∑ r with S.fail r = true, ageSlope (U r) x * ageInv (U r) x)
      fun x => ∑ r ∈ ({r | S.fail r = true} : Finset ι), (0 : ℝ) := Slopes.sum _ fun r _ => slopes_ageLog (hU r)
  refine (((slopes_bE.add (slopes_const (-1))).mul m3).add (((slopes_const (-(fails S : ℝ))).mul (m2.add ((slopes_const (-1)).mul slopes_snd))).add
    (slopes_const (fails S * log (fails S) - fails S)))).of_eq (flat_eq h A) (fun x => ?_) fun x => ?_
  · have hM := (mass_pos h A x).ne'
    rw [topS]; field_simp; ring
  · have hM := (mass_pos h A x).ne'
    rw [topT, sum_const_zero]; field_simp; ring

lemma polyIn_parts (A : Ages S n U V) : PolyIn (agesChain (ageList U V)) 1 (mass S U V) ∧ PolyIn (agesChain (ageList U V)) (n + 4) (massS S U V) ∧
    PolyIn (agesChain (ageList U V)) (n + 4) (massT S U V) := by
  obtain ⟨mq, mb, mY⟩ := agesChain_mem (ageList U V)
  have U' := fun r => mY _ (ageList_mem (U := U) (V := V) r).1
  have V' := fun r => mY _ (ageList_mem (U := U) (V := V) r).2
  have pS : ∀ Y ∈ ageList U V, Y.natDegree ≤ n → PolyIn (agesChain (ageList U V)) (n + 4) (powS Y) := fun Y hY hn =>
    (((polyIn_mem mb).mul ((polyIn_ageSlope mq hn).mul (polyIn_mem (mY Y hY).2.2))).mul (polyIn_mem (mY Y hY).1)).mono (by omega)
  have pT : ∀ Y ∈ ageList U V, PolyIn (agesChain (ageList U V)) (n + 4) (powT Y) := fun Y hY =>
    (((polyIn_mem mb).mul (polyIn_mem (mY Y hY).2.1)).mul (polyIn_mem (mY Y hY).1)).mono (by omega)
  exact ⟨PolyIn.sum _ fun r _ => (polyIn_mem (U' r).1).add ((polyIn_mem (V' r).1).const_mul _),
    PolyIn.sum _ fun r _ => (pS _ (ageList_mem r).1 (A.du r)).add ((pS _ (ageList_mem r).2 (A.dv r)).const_mul _),
    PolyIn.sum _ fun r _ => (pT _ (ageList_mem r).1).add ((pT _ (ageList_mem r).2).const_mul _)⟩

/-- **Theorem 19** of repair.rst, "The slopes": `M ∂_s P` and `M ∂_t P` are polynomials in the chain, with degrees that depend on `n` alone. -/
theorem polyIn_tops (A : Ages S n U V) : PolyIn (agesChain (ageList U V)) (n + 4) (topS S U V) ∧ PolyIn (agesChain (ageList U V)) (n + 4) (topT S U V) := by
  obtain ⟨mq, mb, mY⟩ := agesChain_mem (ageList U V)
  obtain ⟨p1, p2, p3⟩ := polyIn_parts A
  have U' := fun r => mY _ (ageList_mem (U := U) (V := V) r).1
  constructor
  · have h1 : PolyIn (agesChain (ageList U V)) 1 fun x => bE x - 1 := (polyIn_mem mb).sub ((polyIn_const 1).mono (Nat.zero_le _))
    have h2 : PolyIn (agesChain (ageList U V)) (n + 2) fun x => ∑ r with S.fail r = true, ageSlope (U r) x * ageInv (U r) x :=
      PolyIn.sum _ fun r _ => ((polyIn_ageSlope mq (A.du r)).mul (polyIn_mem (U' r).2.2)).mono (by omega)
    exact (((h1.mul h2).mul p1).mono (by omega)).sub (p2.const_mul _)
  · have h2 : PolyIn (agesChain (ageList U V)) 1 fun x => ∑ r with S.fail r = true, ageLog (U r) x := PolyIn.sum _ fun r _ => polyIn_mem (U' r).2.1
    exact ((((polyIn_mem mb).mul h2).mul p1).mono (by omega)).sub (p3.const_mul _) |>.add ((p1.const_mul _).mono (by omega))

/-! ## The count in the plane -/

/-- **Theorem 19** of repair.rst, in the plane: given Khovanskii's theorem, `P` over `(s, t)` has at most `K` strict peaks, with a `K` for all data of `n` rows. -/
theorem peaks_in_the_plane (hK : Khovanskii) (n : ℕ) : ∃ K : ℕ, ∀ {ι : Type*} [Fintype ι] {S : Rows ι 0}, Fintype.card ι = n → S.Legal → ¬S.Tied →
    (∀ r, S.d r ≤ n) → ∀ Z : Finset (ℝ × ℝ), (∀ z ∈ Z, StrictPeak (flat S) z) → #Z ≤ K := by
  obtain ⟨K, hK⟩ := hK (3 * (2 * n) + 2) (n + 4) (n + 4)
  refine ⟨K, ?_⟩
  intro ι _ S hn h ht hd Z hZ
  obtain ⟨U, V, A⟩ := exists_ages h hd
  set L := agesChain (ageList U V)
  have hL : L.length = 3 * (2 * n) + 2 := by rw [agesChain_length, ageList_length, hn]
  have hchain : Chain (n + 4) L := agesChain_chain _ (fun Y hY => by
    simp only [ageList, List.mem_append, List.mem_map, mem_toList, mem_univ, true_and] at hY
    rcases hY with ⟨r, rfl⟩ | ⟨r, rfl⟩
    · exact A.du r
    · exact A.dv r) (age_pos h ht A)
  obtain ⟨p1, -, -⟩ := polyIn_parts A
  obtain ⟨t1, t2⟩ := polyIn_tops A
  have hM := mass_pos h A
  -- the second slopes
  obtain ⟨mS, mT, m⟩ := polyIn_slopes hchain p1
  obtain ⟨sS, sT, s⟩ := polyIn_slopes hchain t1
  obtain ⟨uS, uT, u⟩ := polyIn_slopes hchain t2
  have inv := m.comp (φ := fun y => y⁻¹) (φ' := fun y => -(y ^ 2)⁻¹) fun x => hasDerivAt_inv (hM x).ne'
  have q1 := s.mul inv
  have q2 := u.mul inv
  have hP := slopes_flat h ht A
  obtain ⟨c₁, c₂, W, hW, hw⟩ := peaks_to_solutions (P := flat S) (p₁ := fun x => topS S U V x * (mass S U V x)⁻¹)
    (p₂ := fun x => topT S U V x * (mass S U V x)⁻¹) (fun x => by
      have := hP x; simp only [div_eq_mul_inv] at this; exact this) q1 q2 Z hZ
  rw [← hW]
  refine hK L hL hchain (fun x => topS S U V x + c₁ * mass S U V x) (fun x => topT S U V x + c₂ * mass S U V x)
    (t1.add ((p1.const_mul c₁).mono (by omega))) (t2.add ((p1.const_mul c₂).mono (by omega))) W fun w hwW => ?_
  obtain ⟨z1, z2, hdet⟩ := hw w hwW
  have hMw := (hM w).ne'
  have e1 : topS S U V w = -c₁ * mass S U V w := by field_simp at z1; linarith
  have e2 : topT S U V w = -c₂ * mass S U V w := by field_simp at z2; linarith
  refine ⟨by rw [e1]; ring, by rw [e2]; ring, _, _, _, _, (s.add ((slopes_const c₁).mul m)) w, (u.add ((slopes_const c₂).mul m)) w, ?_⟩
  intro h0
  apply hdet
  simp only [zero_mul, zero_add] at h0
  rw [e1, e2]
  have hM2 : mass S U V w ^ 2 ≠ 0 := pow_ne_zero 2 hMw
  field_simp
  linear_combination h0

/-! ## The peaks of the likelihood -/

/-- A strict peak of `f` among the parameters `D`: higher than every other near it. -/
def StrictPeakOn {X : Type*} [TopologicalSpace X] (f : X → ℝ) (D : Set X) (P : X) : Prop := P ∈ D ∧ ∀ᶠ P' in 𝓝[D \ {P}] P, f P' < f P

lemma StrictPeakOn.top {X : Type*} [TopologicalSpace X] {f : X → ℝ} {D : Set X} {P : X} (h : StrictPeakOn f D P) : IsLocalMaxOn f D P := by
  have h1 := eventually_nhdsWithin_iff.1 h.2
  refine eventually_nhdsWithin_iff.2 (h1.mono fun x hx hxD => ?_)
  by_cases e : x = P
  · rw [e]
  · exact (hx ⟨hxD, e⟩).le

/-- The likelihood as one function. -/
noncomputable def lik (S : Rows ι 0) (P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ))) : ℝ := S.logLik P.1 P.2.1 P.2.2

/-- The best scale over the plane, ... -/
noncomputable def planeScale (S : Rows ι 0) (y : ℝ × ℝ) : ℝ := bestScale S one (exp y.1, exp y.2) ()

lemma continuous_planeScale (h : S.Legal) : Continuous (planeScale S) := by
  refine continuous_iff_continuousAt.2 fun y => ?_
  have c2 : ContinuousAt (bestScale S one) (exp y.1, exp y.2) := by
    have := continuousWithinAt_bestScale h (good_one h) (D := Set.univ) (P := (exp y.1, exp y.2)) (exp_pos _).le (exp_pos _)
    rwa [continuousWithinAt_univ] at this
  have c4 : ContinuousAt (fun P : ℝ × ℝ => bestScale S one P ()) (exp y.1, exp y.2) := (continuousAt_pi.1 c2) ()
  have c3 : ContinuousAt (fun y : ℝ × ℝ => (exp y.1, exp y.2)) y := by fun_prop
  exact ContinuousAt.comp (g := fun P : ℝ × ℝ => bestScale S one P ()) (f := fun y : ℝ × ℝ => (exp y.1, exp y.2)) c4 c3

/-- ... and the parameters of the likelihood there. -/
noncomputable def plane (S : Rows ι 0) (γ₀ : Fin 0 → ℝ) (y : ℝ × ℝ) : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) := (exp y.1, exp y.2, (planeScale S y, γ₀))

lemma continuous_plane (h : S.Legal) (γ₀ : Fin 0 → ℝ) : Continuous (plane S γ₀) := by
  have c0 := continuous_planeScale h
  have c1 : Continuous fun y : ℝ × ℝ => exp y.1 := by fun_prop
  have c2 : Continuous fun y : ℝ × ℝ => exp y.2 := by fun_prop
  exact c1.prodMk (c2.prodMk (c0.prodMk continuous_const))

/-- A strict peak away from the ends of the range is one in the plane. -/
lemma peak_to_plane (h : S.Legal) (ht : ¬S.Tied) {K : Set ℝ} (hK0 : ∀ q ∈ K, 0 ≤ q) {P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ))}
    (hP : StrictPeakOn (lik S) (S.Dom K (Set.Ioi 0)) P) (hq : 0 < P.1) (hin : K ∈ 𝓝 P.1) : StrictPeak (flat S) (log P.1, log P.2.1) := by
  obtain ⟨hscale, -⟩ := same_peaks_plain h hK0 (fun b hb => hb) hP.1 hP.top
  obtain ⟨hPd, hev⟩ := hP
  obtain ⟨q, b, a, γ₀⟩ := P
  have hb : 0 < b := hPd.2.1
  simp only at hq hin hscale ⊢
  set φ : ℝ × ℝ → ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) := plane S γ₀ with hφ
  have e0 : φ (log q, log b) = (q, b, a, γ₀) := by simp only [φ, plane, planeScale]; rw [exp_log hq, exp_log hb, hscale]
  have cφ : ContinuousAt φ (log q, log b) := (continuous_plane h γ₀).continuousAt
  have value : ∀ y, lik S (φ y) = flat S y := fun y => by
    show S.logLik _ _ _ = _
    rw [logLik_one, flat, ← scaled_best h (good_one h) (exp_pos y.1).le (exp_pos y.2)]; rfl
  have inside : ∀ᶠ y in 𝓝 (log q, log b), φ y ∈ S.Dom K (Set.Ioi 0) := by
    have c1 : ContinuousAt (fun y : ℝ × ℝ => exp y.1) (log q, log b) := by fun_prop
    have h1 : K ∈ 𝓝 (exp (log q)) := by rwa [exp_log hq]
    filter_upwards [c1.eventually h1] with y hy
    exact (RepairAra.dom_of_untied h ht hK0).2 ⟨hy, exp_pos _⟩
  have tend : Tendsto φ (𝓝[≠] (log q, log b)) (𝓝[S.Dom K (Set.Ioi 0) \ {(q, b, a, γ₀)}] (q, b, a, γ₀)) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · rw [← e0]; exact cφ.tendsto.mono_left nhdsWithin_le_nhds
    · filter_upwards [nhdsWithin_le_nhds inside, self_mem_nhdsWithin] with y h1 h2
      refine ⟨h1, fun h3 => h2 ?_⟩
      have h3 : φ y = (q, b, a, γ₀) := h3
      have h4 : exp y.1 = q := congrArg Prod.fst h3
      have h5 : exp y.2 = b := congrArg (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => P.2.1) h3
      exact Prod.ext (by rw [← h4, log_exp]) (by rw [← h5, log_exp])
  have := tend.eventually hev
  refine this.mono fun y hy => ?_
  rw [← value y, ← value (log q, log b), e0]; exact hy

/-- **Theorem 19** of repair.rst, "The edges": at one repair there is at most one peak. -/
lemma one_at_a_repair (h : S.Legal) (ht : ¬S.Tied) {K : Set ℝ} (hK0 : ∀ q ∈ K, 0 ≤ q) {P P' : ℝ × ℝ × (ℝ × (Fin 0 → ℝ))}
    (hP : StrictPeakOn (lik S) (S.Dom K (Set.Ioi 0)) P) (hP' : StrictPeakOn (lik S) (S.Dom K (Set.Ioi 0)) P') (e : P.1 = P'.1) : P = P' := by
  have along : ∀ P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)), StrictPeakOn (lik S) (S.Dom K (Set.Ioi 0)) P →
      0 < P.2.1 ∧ P.2.2.1 = bestScale S one (P.1, P.2.1) () ∧ IsMaxOn (profile S one P.1) (Set.Ioi 0) P.2.1 := fun P hP => by
    obtain ⟨h1, h2⟩ := same_peaks_plain h hK0 (fun b hb => hb) hP.1 hP.top
    have hb : 0 < P.2.1 := hP.1.2.1
    refine ⟨hb, h1, ?_⟩
    have hloc : IsLocalMaxOn (profile S one P.1) (Set.Ioi 0) P.2.1 := by
      have c : Tendsto (fun b : ℝ => (P.1, b)) (𝓝[Set.Ioi 0] P.2.1)
          (𝓝[{X : ℝ × ℝ | X.1 ∈ K ∧ X.2 ∈ Set.Ioi 0 ∧ (X.2 = 1 ∨ ∀ r, S.fail r = true → 0 < S.u r X.1)}] (P.1, P.2.1)) := by
        refine tendsto_nhdsWithin_iff.2 ⟨((by fun_prop : Continuous fun b : ℝ => (P.1, b)).tendsto _).mono_left nhdsWithin_le_nhds, ?_⟩
        filter_upwards [self_mem_nhdsWithin] with b hb
        exact ⟨hP.1.1, hb, Or.inr fun r _ => h.u_pos (h.x_pos ht r) (hK0 _ hP.1.1)⟩
      exact c.eventually h2
    exact IsMaxOn.of_isLocalMaxOn_of_concaveOn hb hloc (profile_strictConcave h (good_one h) (hK0 _ hP.1.1)).concaveOn
  obtain ⟨b1, s1, m1⟩ := along P hP
  obtain ⟨b2, s2, m2⟩ := along P' hP'
  rw [← e] at m2 s2
  have eb : P.2.1 = P'.2.1 := (profile_strictConcave h (good_one h) (hK0 _ hP.1.1)).eq_of_isMaxOn m1 m2 b1 b2
  refine Prod.ext e (Prod.ext eb (Prod.ext ?_ (Subsingleton.elim _ _)))
  rw [s1, s2, eb]

/-- **Theorem 19** of repair.rst, of rows: given Khovanskii's theorem, the likelihood has at most `K` strict peaks, whatever the times. -/
theorem peaks_bounded (hKh : Khovanskii) (n : ℕ) : ∃ N : ℕ, ∀ {ι : Type*} [Fintype ι] {S : Rows ι 0}, Fintype.card ι = n → S.Legal → ¬S.Tied →
    (∀ r, S.d r ≤ n) → ∀ K : Set ℝ, (∀ q ∈ K, 0 ≤ q) → (∀ q ∈ K, q ≠ 0 → q ≠ 1 → K ∈ 𝓝 q) → ∀ Z : Finset (ℝ × ℝ × (ℝ × (Fin 0 → ℝ))),
      (∀ P ∈ Z, StrictPeakOn (lik S) (S.Dom K (Set.Ioi 0)) P) → #Z ≤ N := by
  classical
  obtain ⟨N, hN⟩ := peaks_in_the_plane hKh n
  refine ⟨N + 2, ?_⟩
  intro ι _ S hn h ht hd K hK0 hKin Z hZ
  have split : #Z = #{P ∈ Z | P.1 ≠ 0 ∧ P.1 ≠ 1} + #{P ∈ Z | ¬(P.1 ≠ 0 ∧ P.1 ≠ 1)} := (card_filter_add_card_filter_not _).symm
  have ends : #{P ∈ Z | ¬(P.1 ≠ 0 ∧ P.1 ≠ 1)} ≤ 2 := by
    have := card_le_card_of_injOn (s := {P ∈ Z | ¬(P.1 ≠ 0 ∧ P.1 ≠ 1)}) (t := ({0, 1} : Finset ℝ)) (fun P => P.1) (fun P hP => by
      have h1 := (mem_filter.1 hP).2
      simp only [mem_coe, mem_insert, mem_singleton]
      by_contra h2
      exact h1 (not_or.1 h2)) fun P hP P' hP' e =>
        one_at_a_repair h ht hK0 (hZ P (mem_filter.1 hP).1) (hZ P' (mem_filter.1 hP').1) e
    exact this.trans (card_le_two)
  have inner : #{P ∈ Z | P.1 ≠ 0 ∧ P.1 ≠ 1} ≤ N := by
    have inj : Set.InjOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (log P.1, log P.2.1)) ({P ∈ Z | P.1 ≠ 0 ∧ P.1 ≠ 1} : Finset _) := fun P hP P' hP' e => by
      obtain ⟨z1, n1, -⟩ := mem_filter.1 hP
      obtain ⟨z2, n2, -⟩ := mem_filter.1 hP'
      have p1 := lt_of_le_of_ne (hK0 _ (hZ P z1).1.1) (Ne.symm n1)
      have p2 := lt_of_le_of_ne (hK0 _ (hZ P' z2).1.1) (Ne.symm n2)
      exact one_at_a_repair h ht hK0 (hZ P z1) (hZ P' z2) (log_injOn_pos p1 p2 (congrArg Prod.fst e))
    rw [← card_image_of_injOn inj]
    refine hN hn h ht hd _ fun z hz => ?_
    obtain ⟨P, hP, rfl⟩ := mem_image.1 hz
    obtain ⟨z1, n1, n2⟩ := mem_filter.1 hP
    exact peak_to_plane h ht hK0 (hZ P z1) (lt_of_le_of_ne (hK0 _ (hZ P z1).1.1) (Ne.symm n1)) (hKin _ (hZ P z1).1.1 n1 n2)
  omega

/-- The power of `q` is at most the number of failures before the row. -/
lemma power_le (R : Repair) (n : ℕ) : R.power n ≤ n := by
  cases R with
  | ara m => cases m <;> simp [Repair.power, reach]
  | _ => simp [Repair.power]

/-- **Theorem 19** of repair.rst: **given Khovanskii's theorem** (`hKh`, quoted and not proven here): for Kijima I and II, all repairs from 0, and for ARA with any
memory, from 0 to 1, with a Weibull life, no covariates and no tied failure, the number of strict peaks of the likelihood is at most a number that depends
only on how many rows there are, whatever their times. -/
theorem repair_peaks_bounded (hKh : Khovanskii) (n : ℕ) : ∃ N : ℕ, ∀ {κ : Type*} [Fintype κ] (R : Repair) (I : κ → Item 0), R.Legal →
    (∀ i, (I i).Legal) → (∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) → ∑ i, (I i).gaps.length = n → ¬(ofItems R I).Tied →
    ∀ Z : Finset (ℝ × ℝ × (ℝ × (Fin 0 → ℝ))),
      (∀ P ∈ Z, StrictPeakOn (lik (ofItems R I)) ((ofItems R I).Dom (match R with | .ara _ => Set.Icc 0 1 | _ => Set.Ici 0) (Set.Ioi 0)) P) →
        #Z ≤ N := by
  obtain ⟨N, hN⟩ := peaks_bounded hKh n
  refine ⟨N, ?_⟩
  intro κ _ R I hR hI hf hn ht Z hZ
  have hcard : Fintype.card (Σ i, Fin (I i).gaps.length) = n := by rw [Fintype.card_sigma]; simpa using hn
  refine hN hcard (ofItems_legal hR hI hf (rank_plain hf)) ht (fun r => ?_) _ (fun q hq => ?_) (fun q hq h0 h1 => ?_) Z hZ
  · refine (power_le R _).trans (r.2.2.le.trans ?_)
    rw [← hn]; exact single_le_sum (f := fun i => (I i).gaps.length) (fun _ _ => Nat.zero_le _) (mem_univ r.1)
  · cases R with
    | ara m => exact hq.1
    | _ => exact hq
  · cases R with
    | ara m => exact Icc_mem_nhds (lt_of_le_of_ne hq.1 (Ne.symm h0)) (lt_of_le_of_ne hq.2 h1)
    | _ => exact Ici_mem_nhds (lt_of_le_of_ne hq (Ne.symm h0))

#print axioms slopes_flat
#print axioms polyIn_tops
#print axioms peaks_in_the_plane
#print axioms repair_peaks_bounded

end Surpyval.RepairManyPeaks
