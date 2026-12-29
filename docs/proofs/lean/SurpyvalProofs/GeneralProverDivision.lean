import Mathlib

/-!
# Proof by boxes: the boxes cover the region, and what the answers state

Theorems 4 and 5 of `docs/proofs/general_prover.rst`, for the method of `surpyval/utils/box_proof.py`. `L` is the log-likelihood as the formula has it: any function of the parameters with values from minus infinity to infinity. It is not asked to be continuous. `R` is the region, a box; `B` is the peak's box, or empty.

`Settled L R K slopes X C` says that the division has closed the box `X`, with `C` not below any ceiling that was used: by a ceiling (`ceiling`), by a slope (`slope`; only if `slopes` is true, which the code has where `T ≤ K`), after a cut to a face (`face`), or in two halves (`halves`). What it asks of a box that is closed by a slope (`BySlope`) and
of one that is cut to a face is what Lemma 5 shows from the ranges of the slopes: `GeneralProverSlopes.lean`.

* `covered`: Theorem 4. No point of the region has more than the larger of `C` and `T`; outside `B` none has more than `K`.
* `proven_states`, `higher_states`, `only_one_states`, `exists_states`, `exists_continuous_states`: Theorem 5.
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- A box: all parameters between two ends each, the ends included. -/
def box (lo hi : ι → ℝ) : Set (ι → ℝ) := Set.Icc lo hi

/-- What a box needs to be closed by a slope: on it `L` is continuous (as it is where it is minus infinity throughout), and from each of its points at which `L` is above minus infinity some point of the region is higher, if `L` is infinite nowhere in the region. -/
structure BySlope (L : (ι → ℝ) → EReal) (R X : Set (ι → ℝ)) : Prop where
  cont : ContinuousOn L X
  out : (∀ y ∈ R, L y < ⊤) → ∀ z ∈ X, L z ≠ ⊥ → ∃ y ∈ R, L z < L y

/-- The division of a box ended, every box of it being closed. `C` is not below any of the ceilings. -/
inductive Settled (L : (ι → ℝ) → EReal) (R : Set (ι → ℝ)) (K : EReal) (slopes : Prop) (C : EReal) : (ι → ℝ) → (ι → ℝ) → Prop
  /-- by a ceiling, which is at most `K` -/
  | ceiling (lo hi : ι → ℝ) (c : EReal) (h : ∀ x ∈ box lo hi, L x ≤ c) (hC : c ≤ C) (hK : c ≤ K) : Settled L R K slopes C lo hi
  /-- by a slope; there `L` is below infinity -/
  | slope (lo hi : ι → ℝ) (s : slopes) (u : ∃ U < ⊤, ∀ x ∈ box lo hi, L x ≤ U) (h : BySlope L R (box lo hi)) : Settled L R K slopes C lo hi
  /-- cut to the face at the upper end of the parameter `i`, where `L` is no lower than anywhere below it in that parameter -/
  | faceUp (lo hi : ι → ℝ) (i : ι) (h : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (hi i))) (rest : Settled L R K slopes C (Function.update lo i (hi i)) hi) : Settled L R K slopes C lo hi
  /-- the same downwards -/
  | faceDown (lo hi : ι → ℝ) (i : ι) (h : ∀ x ∈ box lo hi, L x ≤ L (Function.update x i (lo i))) (rest : Settled L R K slopes C lo (Function.update hi i (lo i))) : Settled L R K slopes C lo hi
  /-- halved across the parameter `i` at `m`, both halves with the cut -/
  | halves (lo hi : ι → ℝ) (i : ι) (m : ℝ) (h1 : Settled L R K slopes C lo (Function.update hi i m)) (h2 : Settled L R K slopes C (Function.update lo i m) hi) : Settled L R K slopes C lo hi

/-- A closed box at the end of the division: the kind that a point is led to. -/
inductive Closed (L : (ι → ℝ) → EReal) (R : Set (ι → ℝ)) (K : EReal) (slopes : Prop) (C : EReal) (Y : Set (ι → ℝ)) : Prop
  | ceiling (h : ∀ x ∈ Y, L x ≤ C) (hK : ∀ x ∈ Y, L x ≤ K)
  | slope (s : slopes) (comp : IsCompact Y) (u : ∃ U < ⊤, ∀ x ∈ Y, L x ≤ U) (h : BySlope L R Y)

variable {L : (ι → ℝ) → EReal} {R : Set (ι → ℝ)} {K C : EReal} {slopes : Prop}

omit [Fintype ι] in
lemma up_mem {lo hi x : ι → ℝ} (hx : x ∈ box lo hi) (i : ι) : Function.update x i (hi i) ∈ box (Function.update lo i (hi i)) hi := by
  constructor <;> intro j <;> by_cases h : j = i
  · subst h; simp
  · simp [h, hx.1 j]
  · subst h; simp
  · simp [h, hx.2 j]

omit [Fintype ι] in
lemma down_mem {lo hi x : ι → ℝ} (hx : x ∈ box lo hi) (i : ι) : Function.update x i (lo i) ∈ box lo (Function.update hi i (lo i)) := by
  constructor <;> intro j <;> by_cases h : j = i
  · subst h; simp
  · simp [h, hx.1 j]
  · subst h; simp
  · simp [h, hx.2 j]

omit [Fintype ι] in
lemma half_mem {lo hi x : ι → ℝ} (hx : x ∈ box lo hi) (i : ι) (m : ℝ) : x ∈ box lo (Function.update hi i m) ∨ x ∈ box (Function.update lo i m) hi := by
  rcases le_total (x i) m with h | h
  · refine Or.inl ⟨hx.1, fun j => ?_⟩
    by_cases e : j = i
    · subst e; simpa using h
    · simp [e, hx.2 j]
  · refine Or.inr ⟨fun j => ?_, hx.2⟩
    by_cases e : j = i
    · subst e; simpa using h
    · simp [e, hx.1 j]

/-- **Down the tree**: each point of a settled box is led to a point of a closed one at which `L` is no lower. There are finitely many closed ones. -/
lemma led {lo hi : ι → ℝ} (h : Settled L R K slopes C lo hi) : ∃ F : Set (Set (ι → ℝ)), F.Finite ∧ (∀ Y ∈ F, Closed L R K slopes C Y) ∧ ∀ x ∈ box lo hi, ∃ Y ∈ F, ∃ x' ∈ Y, L x ≤ L x' := by
  induction h with
  | ceiling lo hi c h hC hK => exact ⟨{box lo hi}, finite_singleton _, by rintro Y rfl; exact .ceiling (fun x hx => (h x hx).trans hC) (fun x hx => (h x hx).trans hK), fun x hx => ⟨_, rfl, x, hx, le_rfl⟩⟩
  | slope lo hi s u h => exact ⟨{box lo hi}, finite_singleton _, by rintro Y rfl; exact .slope s isCompact_Icc u h, fun x hx => ⟨_, rfl, x, hx, le_rfl⟩⟩
  | faceUp lo hi i h rest ih =>
    obtain ⟨F, f1, f2, f3⟩ := ih
    refine ⟨F, f1, f2, fun x hx => ?_⟩
    obtain ⟨Y, hY, x', hx', hle⟩ := f3 _ (up_mem hx i)
    exact ⟨Y, hY, x', hx', (h x hx).trans hle⟩
  | faceDown lo hi i h rest ih =>
    obtain ⟨F, f1, f2, f3⟩ := ih
    refine ⟨F, f1, f2, fun x hx => ?_⟩
    obtain ⟨Y, hY, x', hx', hle⟩ := f3 _ (down_mem hx i)
    exact ⟨Y, hY, x', hx', (h x hx).trans hle⟩
  | halves lo hi i m h1 h2 ih1 ih2 =>
    obtain ⟨F, f1, f2, f3⟩ := ih1
    obtain ⟨G, g1, g2, g3⟩ := ih2
    refine ⟨F ∪ G, f1.union g1, fun Y hY => hY.elim (f2 Y) (g2 Y), fun x hx => ?_⟩
    rcases half_mem hx i m with k | k
    · obtain ⟨Y, hY, r⟩ := f3 x k; exact ⟨Y, Or.inl hY, r⟩
    · obtain ⟨Y, hY, r⟩ := g3 x k; exact ⟨Y, Or.inr hY, r⟩

/-- The whole division: the first boxes, given by their ends, cover what is in the region and not in the peak's box, and each is settled. -/
structure Division (L : (ι → ℝ) → EReal) (R B : Set (ι → ℝ)) (K : EReal) (slopes : Prop) (C : EReal) (first : List ((ι → ℝ) × (ι → ℝ))) : Prop where
  cover : ∀ x ∈ R, x ∉ B → ∃ X ∈ first, x ∈ box X.1 X.2
  settled : ∀ X ∈ first, Settled L R K slopes C X.1 X.2

variable {B : Set (ι → ℝ)} {first : List ((ι → ℝ) × (ι → ℝ))}

lemma Division.led (D : Division L R B K slopes C first) : ∃ F : Set (Set (ι → ℝ)), F.Finite ∧ (∀ Y ∈ F, Closed L R K slopes C Y) ∧ ∀ x ∈ R, x ∉ B → ∃ Y ∈ F, ∃ x' ∈ Y, L x ≤ L x' := by
  have key : ∀ l : List ((ι → ℝ) × (ι → ℝ)), (∀ X ∈ l, Settled L R K slopes C X.1 X.2) → ∃ F : Set (Set (ι → ℝ)), F.Finite ∧ (∀ Y ∈ F, Closed L R K slopes C Y) ∧ ∀ X ∈ l, ∀ x ∈ box X.1 X.2, ∃ Y ∈ F, ∃ x' ∈ Y, L x ≤ L x' := by
    intro l
    induction l with
    | nil => intro _; exact ⟨∅, finite_empty, fun Y h => absurd h (notMem_empty Y), fun X h => absurd h List.not_mem_nil⟩
    | cons X l ih =>
      intro h
      obtain ⟨F, f1, f2, f3⟩ := GeneralProver.led (h X List.mem_cons_self)
      obtain ⟨G, g1, g2, g3⟩ := ih fun X hX => h X (List.mem_cons_of_mem _ hX)
      refine ⟨F ∪ G, f1.union g1, fun Y hY => hY.elim (f2 Y) (g2 Y), fun Z hZ x hx => ?_⟩
      rcases List.mem_cons.mp hZ with rfl | hZ
      · obtain ⟨Y, hY, r⟩ := f3 x hx; exact ⟨Y, Or.inl hY, r⟩
      · obtain ⟨Y, hY, r⟩ := g3 Z hZ x hx; exact ⟨Y, Or.inr hY, r⟩
  obtain ⟨F, f1, f2, f3⟩ := key first D.settled
  exact ⟨F, f1, f2, fun x hx hB => by obtain ⟨X, hX, hxX⟩ := D.cover x hx hB; exact f3 X hX x hxX⟩

/-- **Theorem 4, the region**: no point of it has more than the larger of `C` and `T`. -/
theorem covered (D : Division L R B K slopes C first) {T : EReal} (hT : ∀ x ∈ B, L x ≤ T) : ∀ x ∈ R, L x ≤ max C T := by
  obtain ⟨F, f1, f2, f3⟩ := D.led
  -- the least number that `L` nowhere exceeds
  set σ := ⨆ x ∈ R, L x with hσ
  have le_σ : ∀ x ∈ R, L x ≤ σ := fun x hx => le_iSup₂ (f := fun x (_ : x ∈ R) => L x) x hx
  suffices h : σ ≤ max C T from fun x hx => (le_σ x hx).trans h
  by_contra hcon
  have hlt : max C T < σ := not_le.mp hcon
  -- some closed box has points at which `L` is as near to it as one likes
  have near : ∃ Y ∈ F, ∀ c < σ, ∃ x' ∈ Y, c < L x' := by
    by_contra hno
    push Not at hno
    choose! c c1 c2 using hno
    have fin : ∃ m < σ, max C T ≤ m ∧ ∀ Y ∈ F, c Y ≤ m := by
      have : ∀ G : Set (Set (ι → ℝ)), G.Finite → G ⊆ F → ∃ m < σ, max C T ≤ m ∧ ∀ Y ∈ G, c Y ≤ m := by
        intro G hG
        induction G, hG using Set.Finite.induction_on with
        | empty => intro _; exact ⟨_, hlt, le_rfl, fun Y h => absurd h (notMem_empty Y)⟩
        | insert _ _ ih =>
          rename_i Y G hY hfin
          intro hsub
          obtain ⟨m, m1, m2, m3⟩ := ih fun Z hZ => hsub (mem_insert_of_mem Y hZ)
          refine ⟨max m (c Y), max_lt m1 (c1 Y (hsub (mem_insert Y G))), m2.trans (le_max_left _ _), fun Z hZ => ?_⟩
          rcases mem_insert_iff.mp hZ with rfl | hZ
          exacts [le_max_right _ _, (m3 Z hZ).trans (le_max_left _ _)]
      exact this F f1 Subset.rfl
    obtain ⟨m, m1, m2, m3⟩ := fin
    obtain ⟨x, hx⟩ := lt_iSup_iff.mp m1
    obtain ⟨hxR, hx⟩ := lt_iSup_iff.mp hx
    by_cases hB : x ∈ B
    · exact absurd hx (not_lt.mpr ((hT x hB).trans ((le_max_right _ _).trans m2)))
    · obtain ⟨Y, hY, x', hx', hle⟩ := f3 x hxR hB
      exact absurd (hx.trans_le hle) (not_lt.mpr ((c2 Y hY x' hx').trans (m3 Y hY)))
  obtain ⟨Y, hY, hnear⟩ := near
  rcases f2 Y hY with ⟨h, -⟩ | ⟨-, comp, ⟨U, hU, u⟩, h⟩
  · obtain ⟨x', hx', hlt'⟩ := hnear (max C T) hlt
    exact absurd hlt' (not_lt.mpr ((h x' hx').trans (le_max_left _ _)))
  · -- it was closed by a slope: `L` reaches its bound on the box, and is higher elsewhere
    have ne : Y.Nonempty := by obtain ⟨x', hx', -⟩ := hnear _ hlt; exact ⟨x', hx'⟩
    obtain ⟨z, hz, hmax⟩ := comp.exists_isMaxOn ne h.cont
    have hz1 : σ ≤ L z := le_of_forall_lt fun c hc => by obtain ⟨x', hx', k⟩ := hnear c hc; exact k.trans_le (hmax hx')
    have below : ∀ y ∈ R, L y < ⊤ := fun y hy => ((le_σ y hy).trans (hz1.trans (u z hz))).trans_lt hU
    obtain ⟨y, hy, hhigh⟩ := h.out below z hz (fun e => by rw [e] at hz1; exact absurd (hlt.trans_le hz1) not_lt_bot)
    exact absurd (hhigh.trans_le ((le_σ y hy).trans hz1)) (lt_irrefl _)

/-- **Theorem 4, outside the peak's box**: there no point has more than `K`, if every ceiling is at most `K` and slopes were used only with `T ≤ K`. -/
theorem covered_outside (D : Division L R B K slopes C first) {T : EReal} (hT : ∀ x ∈ B, L x ≤ T) (hC : C ≤ K) (hs : slopes → T ≤ K) : ∀ x ∈ R, x ∉ B → L x ≤ K := by
  intro x hx hB
  by_cases s : slopes
  · exact (covered D hT x hx).trans (max_le hC (hs s))
  · obtain ⟨F, -, f2, f3⟩ := D.led
    obtain ⟨Y, hY, x', hx', hle⟩ := f3 x hx hB
    rcases f2 Y hY with ⟨-, h⟩ | ⟨s', -⟩
    · exact hle.trans (h x' hx')
    · exact absurd s' s

/-! ## What the answers state -/

/-- What Theorem 5 is given. `Θ` is the parameter space, `fit` the fit, `low` a number not above `L` at it (the lower end of its range), `Ω` the ceiling outside the region. -/
structure Asked (L : (ι → ℝ) → EReal) (Θ R : Set (ι → ℝ)) (fit : ι → ℝ) (low Ω : EReal) : Prop where
  inside : R ⊆ Θ
  fitIn : fit ∈ R
  low_le : low ≤ L fit
  outside : ∀ θ ∈ Θ, θ ∉ R → L θ ≤ Ω

variable {Θ : Set (ι → ℝ)} {fit : ι → ℝ} {low Ω : EReal}

/-- **Theorem 5 (a), "proven".** `gap` is not below any of: the ceiling outside less `low`, the largest ceiling of the boxes less `low`, and what Theorem 3 allows in the peak's box, `peakGap`. Then no point of the parameter space is more than `gap` above the fit. -/
theorem proven_states (A : Asked L Θ R fit low Ω) (D : Division L R B K slopes C first) {gap peakGap : ℝ} (hB : ∀ x ∈ B, L x ≤ L fit + (peakGap : EReal)) (h1 : Ω ≤ low + (gap : EReal)) (h2 : C ≤ low + (gap : EReal)) (h3 : peakGap ≤ gap) :
    ∀ θ ∈ Θ, L θ ≤ L fit + (gap : EReal) := by
  intro θ hθ
  have k : low + (gap : EReal) ≤ L fit + (gap : EReal) := add_le_add A.low_le le_rfl
  by_cases hR : θ ∈ R
  · refine (covered D hB θ hR).trans (max_le (h2.trans k) ?_)
    exact add_le_add le_rfl (EReal.coe_le_coe_iff.mpr h3)
  · exact (A.outside θ hθ hR).trans (h1.trans k)

omit [Fintype ι] [DecidableEq ι] in
/-- **Theorem 5 (b), "higher".** The lower end at the point is more than `ε` above the upper end at the fit. -/
theorem higher_states {point : ι → ℝ} {up lowPoint : EReal} {ε : ℝ} (h1 : L fit ≤ up) (h2 : lowPoint ≤ L point) (h : up + (ε : EReal) < lowPoint) : L fit + (ε : EReal) < L point :=
  ((add_le_add h1 le_rfl).trans_lt h).trans_le h2

/-- **Theorem 5 (c), "only one".** `top` is the one highest point of `L` over the peak's box, which lies in the parameter space and holds the fit (Theorem 3 (b)). With the ceilings outside the region and of the boxes below `low` it is the one highest point of all. -/
theorem only_one_states (A : Asked L Θ R fit low Ω) (D : Division L R B K slopes C first) (hBΘ : B ⊆ Θ) (hfit : fit ∈ B) {top : ι → ℝ} (htop : top ∈ B) (hmax : ∀ x ∈ B, x ≠ top → L x < L top) (h1 : Ω < low) (h2 : C < low) :
    top ∈ Θ ∧ ∀ θ ∈ Θ, θ ≠ top → L θ < L top := by
  have m : ∀ x ∈ B, L x ≤ L top := fun x hx => by by_cases e : x = top; exacts [by rw [e], (hmax x hx e).le]
  have lowtop : low ≤ L top := A.low_le.trans (m fit hfit)
  have all : ∀ θ ∈ Θ, L θ ≤ L top := fun θ hθ => by
    by_cases hR : θ ∈ R
    · exact (covered D m θ hR).trans (max_le (h2.le.trans lowtop) le_rfl)
    · exact (A.outside θ hθ hR).trans (h1.le.trans lowtop)
  refine ⟨hBΘ htop, fun θ hθ hne => ?_⟩
  by_cases hB : θ ∈ B
  · exact hmax θ hB hne
  by_cases hR : θ ∈ R
  · refine lt_of_le_of_ne (all θ hθ) fun heq => ?_
    obtain ⟨F, -, f2, f3⟩ := D.led
    obtain ⟨Y, hY, x', hx', hle⟩ := f3 θ hR hB
    rw [heq] at hle
    rcases f2 Y hY with ⟨h, -⟩ | ⟨-, -, ⟨U, hU, u⟩, h⟩
    · exact absurd (h2.trans_le (lowtop.trans (hle.trans (h x' hx')))) (lt_irrefl _)
    · have below : ∀ y ∈ R, L y < ⊤ := fun y hy => ((all y (A.inside hy)).trans (hle.trans (u x' hx'))).trans_lt hU
      obtain ⟨y, hy, k⟩ := h.out below x' hx' fun e => by
        rw [e] at hle; exact absurd (h2.trans_le (lowtop.trans hle)) not_lt_bot
      exact absurd (k.trans_le ((all y (A.inside hy)).trans hle)) (lt_irrefl _)
  · exact (A.outside θ hθ hR).trans_lt (h1.trans_le lowtop)

/-- **Theorem 5 (d), "exists"**, by the peak's box: with `Ω ≤ low` and `C < low` a highest point of the box is one of all. -/
theorem exists_states (A : Asked L Θ R fit low Ω) (D : Division L R B K slopes C first) (hBΘ : B ⊆ Θ) (hfit : fit ∈ B) {top : ι → ℝ} (htop : top ∈ B) (hmax : ∀ x ∈ B, L x ≤ L top) (h1 : Ω ≤ low) (h2 : C ≤ low) :
    top ∈ Θ ∧ ∀ θ ∈ Θ, L θ ≤ L top := by
  have lowtop : low ≤ L top := A.low_le.trans (hmax fit hfit)
  refine ⟨hBΘ htop, fun θ hθ => ?_⟩
  by_cases hR : θ ∈ R
  · exact (covered D hmax θ hR).trans (max_le (h2.trans lowtop) le_rfl)
  · exact (A.outside θ hθ hR).trans (h1.trans lowtop)

omit [DecidableEq ι] in
/-- **Theorem 5 (d), "exists"**, for a function that is continuous on the region, which is closed and bounded. -/
theorem exists_continuous_states (A : Asked L Θ R fit low Ω) (comp : IsCompact R) (cont : ContinuousOn L R) (h1 : Ω ≤ low) : ∃ top ∈ Θ, ∀ θ ∈ Θ, L θ ≤ L top := by
  obtain ⟨z, hz, hmax⟩ := comp.exists_isMaxOn ⟨fit, A.fitIn⟩ cont
  refine ⟨z, A.inside hz, fun θ hθ => ?_⟩
  by_cases hR : θ ∈ R
  · exact hmax hR
  · exact (A.outside θ hθ hR).trans (h1.trans (A.low_le.trans (hmax A.fitIn)))

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.covered
#print axioms Surpyval.GeneralProver.covered_outside
#print axioms Surpyval.GeneralProver.proven_states
#print axioms Surpyval.GeneralProver.higher_states
#print axioms Surpyval.GeneralProver.only_one_states
#print axioms Surpyval.GeneralProver.exists_states
#print axioms Surpyval.GeneralProver.exists_continuous_states
