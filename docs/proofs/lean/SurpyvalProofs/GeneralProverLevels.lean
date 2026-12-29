import SurpyvalProofs.GeneralProverBoxes

/-!
# How many peaks there are

`docs/proofs/general_prover.rst`, Theorem 7. A point at which the formula is a number and every slope exists and is 0 is a *level point* (`LevelAt`). Over a box `X` with a width in every parameter, from the ranges of the slopes and of the second derivatives:

* `no_level`: 1, a slope's range without 0 leaves no level point. `newton_holds`: 2, every level point of `X` is in the box `N` of a Newton step. `at_most_one` and `exactly_one`: 3.
* `all_found`: when the division has ended the level points in the region are those found.
* `level_is_peak`, `level_no_peak`: which of them are peaks, from the diagonal of `Vᵀ M V` for the matrices `M` in the ranges.

For `exactly_one` no theorem of Brouwer is needed: the map `x ↦ x - Y ∇L(x)` brings any two points of the box closer together in the norm of the box, so the point that it moves least is not moved at all.
-/

open Set Filter Topology Matrix

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {turn : Prop} {L : (ι → ℝ) → EReal} {V : Span} {D : ι → Option Span} {H : ι → ι → Option Span} {lo hi : ι → ℝ}

/-- A level point: the formula is a number there and next to it along each parameter, and every slope exists and is 0. -/
def LevelAt (L : (ι → ℝ) → EReal) (x : ι → ℝ) : Prop := ∀ i, (∀ᶠ t : ℝ in 𝓝 0, L (x + t • (Pi.single i 1 : ι → ℝ)) ≠ ⊤ ∧ L (x + t • (Pi.single i 1 : ι → ℝ)) ≠ ⊥) ∧ HasDerivAt (fun t : ℝ => (L (x + t • (Pi.single i 1 : ι → ℝ))).toReal) 0 0

/-- A matrix with its entries in the ranges. -/
def InRanges (H : ι → ι → Option Span) (M : Matrix ι ι ℝ) : Prop := ∀ i j, (ends (H i j)).has (M i j)

/-- What the ranges give on a box with a width in every parameter: slopes `G` that have the slopes `K`. -/
structure Smooth₂ (L : (ι → ℝ) → EReal) (lo hi : ι → ℝ) (D : ι → Option Span) (H : ι → ι → Option Span) (G : (ι → ℝ) → ι → ℝ) (K : (ι → ℝ) → ι → ι → ℝ) : Prop where
  one : Fine univ (Icc lo hi) L D G
  two : Fine₂ univ (Icc lo hi) H G K

/-- The ranges give it, where they have two ends, or the formula is the same infinity on all of the box. -/
theorem ranges_smooth (h : Works (Icc lo hi) True turn L V D H) (wide : ∀ i, lo i < hi i) (two : ∀ i, Ends (D i)) (two' : ∀ i j, Ends (H i j)) : Same univ (Icc lo hi) L ∨ ∃ G K, Smooth₂ L lo hi D H G K := by
  rcases smooth_there h (W := univ) (fun x _ y _ i hi' => absurd (mem_univ i) hi') fun i _ => two i with s | ⟨G, F, F2⟩
  · exact Or.inl s
  · obtain ⟨K, k, -⟩ := F2 (Or.inl (room_box fun i _ => wide i)) fun i _ j _ => two' i j
    exact Or.inr ⟨G, K, F, k⟩

omit [Fintype ι] in
lemma same_no_level {W : Set ι} {X : Set (ι → ℝ)} [Nonempty ι] (h : Same W X L) {x : ι → ℝ} (hx : x ∈ X) : ¬LevelAt L x := fun l => by
  obtain ⟨c, hc, ff⟩ := h
  have e := (ff x hx).self_of_nhdsWithin (self_slice x)
  have k := (l (Classical.arbitrary ι)).1.self_of_nhds
  simp only [zero_smul, add_zero, e] at k
  rcases hc with rfl | rfl
  · exact k.1 rfl
  · exact k.2 rfl

lemma single_sum (g : ι → ℝ) (i : ι) : ∑ j, g j * (Pi.single i (1:ℝ) : ι → ℝ) j = g i := by simp [Pi.single_apply]

/-- In such a box a level point is one at which `G` is 0. -/
lemma level_iff {X : Set (ι → ℝ)} {G : (ι → ℝ) → ι → ℝ} (F : Fine univ X L D G) {x : ι → ℝ} (hx : x ∈ X) : LevelAt L x ↔ G x = 0 := by
  constructor
  · intro l
    funext i
    have d := F.der x hx _ (along_one (mem_univ i))
    rw [single_sum] at d
    exact d.unique (l i).2
  · intro e i
    refine ⟨(to_slice x (along_one (mem_univ i))).eventually (F.near x hx), ?_⟩
    have d := F.der x hx _ (along_one (mem_univ i))
    rw [single_sum, e] at d; exact d

/-- **Theorem 7, 1**: where the ranges of the slopes have two ends and one of them does not hold 0 there is no level point. -/
theorem no_level [Nonempty ι] (h : Works (Icc lo hi) True turn L V D H) (two : ∀ i, Ends (D i)) {i : ι} (off : ¬(ends (D i)).has 0) : ∀ x ∈ Icc lo hi, ¬LevelAt L x := fun x hx l => by
  rcases smooth_there h (W := univ) (fun x _ y _ i hi' => absurd (mem_univ i) hi') fun i _ => two i with s | ⟨G, F, -⟩
  · exact same_no_level s hx l
  · have m := F.mem x hx i (mem_univ i)
    rw [(level_iff F hx).mp l] at m
    exact off m

omit [DecidableEq ι] in
/-- The size of a way in the norm of the box. -/
lemma norm_box (r v : ι → ℝ) [Nonempty ι] : ∃ i, ∀ j, |v j| / r j ≤ |v i| / r i := by
  obtain ⟨i, -, h⟩ := Finset.exists_max_image Finset.univ (fun i => |v i| / r i) Finset.univ_nonempty
  exact ⟨i, fun j => h j (Finset.mem_univ j)⟩

section Newton

variable {G : (ι → ℝ) → ι → ℝ} {K : (ι → ℝ) → ι → ι → ℝ} (S : Smooth₂ L lo hi D H G K) (Y : Matrix ι ι ℝ)

include S

omit [DecidableEq ι] in
/-- Between two points of the box, one entry of `Y ∇L` changes as by a matrix in the ranges. -/
lemma mean_matrix {x y : ι → ℝ} (hx : x ∈ Icc lo hi) (hy : y ∈ Icc lo hi) (i : ι) : ∃ M, InRanges H M ∧ (Y *ᵥ G y) i - (Y *ᵥ G x) i = ((Y * M) *ᵥ (y - x)) i := by
  have al : Along univ (y - x) := fun j hj => absurd (mem_univ j) hj
  have onW : ∀ t ∈ Icc (0:ℝ) 1, x + t • (y - x) ∈ Icc lo hi := fun t ht => on_way (convex_Icc lo hi) hx hy ht
  have d : ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t : ℝ => (Y *ᵥ G (x + t • (y - x))) i) (((Y * Matrix.of (K (x + t • (y - x)))) *ᵥ (y - x)) i) (Icc 0 1) t := fun t ht => by
    have each : ∀ j, HasDerivWithinAt (fun s : ℝ => Y i j * G (x + s • (y - x)) j) (Y i j * ∑ l, K (x + t • (y - x)) j l * (y - x) l) (Icc 0 1) t := fun j => by
      refine HasDerivWithinAt.const_mul _ ?_
      have k := S.two.der _ (onW t ht) _ al j (mem_univ j)
      have k' : HasDerivWithinAt (fun s : ℝ => G (x + t • (y - x) + s • (y - x)) j) (∑ l, K (x + t • (y - x)) j l * (y - x) l) {s | x + t • (y - x) + s • (y - x) ∈ Icc lo hi} (t - t) := by rw [sub_self]; exact k
      have e : ∀ s : ℝ, x + t • (y - x) + (s - t) • (y - x) = x + s • (y - x) := fun s => by module
      have c := k'.scomp_of_eq (h := fun s : ℝ => s - t) (h' := 1) (s := Icc 0 1) t ((hasDerivWithinAt_id t _).sub_const t) (fun s hs => by change _ ∈ Icc lo hi; rw [e]; exact onW s hs) rfl
      rw [one_smul] at c
      refine c.congr (fun s _ => ?_) ?_ <;> simp only [Function.comp, e]
    refine (HasDerivWithinAt.fun_sum (u := Finset.univ) fun j _ => each j).congr_deriv ?_
    rw [← mulVec_mulVec]; rfl
  obtain ⟨t, ht, e⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => (Y *ᵥ G (x + t • (y - x))) i) (fun t => ((Y * Matrix.of (K (x + t • (y - x)))) *ᵥ (y - x)) i) one_pos (fun t ht => (d t ht).continuousWithinAt) fun t ht => (d t ⟨ht.1.le, ht.2.le⟩).hasDerivAt (Icc_mem_nhds ht.1 ht.2)
  refine ⟨Matrix.of (K (x + t • (y - x))), fun a b => S.two.mem _ (onW t ⟨ht.1.le, ht.2.le⟩) a (mem_univ a) b (mem_univ b), ?_⟩
  simp only [one_smul, zero_smul, add_zero, add_sub_cancel, sub_zero, div_one] at e
  exact e.symm

/-- **Theorem 7, 2, a Newton step**: a box `N` that holds `c - Y ∇L(c) + (1 - Y M) (x - c)` for every `x` of the box and every `M` in the ranges holds every level point of the box. `Y` can be any matrix. -/
theorem newton_holds {c : ι → ℝ} (hc : c ∈ Icc lo hi) {N : ι → Set ℝ} (hN : ∀ x ∈ Icc lo hi, ∀ M, InRanges H M → ∀ i, c i - (Y *ᵥ G c) i + ((1 - Y * M) *ᵥ (x - c)) i ∈ N i) {x : ι → ℝ} (hx : x ∈ Icc lo hi) (l : LevelAt L x) (i : ι) : x i ∈ N i := by
  obtain ⟨M, hM, e⟩ := mean_matrix S Y hc hx i
  have z : (Y *ᵥ G x) i = 0 := by rw [(level_iff S.one hx).mp l, mulVec_zero]; rfl
  have k := hN x hx M hM i
  rw [sub_mulVec, one_mulVec] at k
  simp only [Pi.sub_apply] at k
  rw [← e, z] at k
  convert k using 1; ring

variable {r : ι → ℝ} (r0 : ∀ i, 0 < r i) (small : ∀ M, InRanges H M → ∀ i, ∑ j, |(1 - Y * M) i j| * r j < r i)

include r0 small

omit r0 in
/-- `x ↦ x - Y ∇L(x)` brings two points closer together. -/
lemma closer {x y : ι → ℝ} (hx : x ∈ Icc lo hi) (hy : y ∈ Icc lo hi) {c : ℝ} (hc : 0 < c) (h : ∀ j, |y j - x j| ≤ c * r j) (i : ι) : |(y i - (Y *ᵥ G y) i) - (x i - (Y *ᵥ G x) i)| < c * r i := by
  obtain ⟨M, hM, e⟩ := mean_matrix S Y hx hy i
  have k : (y i - (Y *ᵥ G y) i) - (x i - (Y *ᵥ G x) i) = ((1 - Y * M) *ᵥ (y - x)) i := by
    rw [sub_mulVec, one_mulVec]; simp only [Pi.sub_apply]; rw [← e]; ring
  rw [k]
  calc |((1 - Y * M) *ᵥ (y - x)) i| ≤ ∑ j, |(1 - Y * M) i j * (y - x) j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, |(1 - Y * M) i j| * (c * r j) := Finset.sum_le_sum fun j _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (h j) (abs_nonneg _)
    _ = c * ∑ j, |(1 - Y * M) i j| * r j := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    _ < c * r i := mul_lt_mul_of_pos_left (small M hM i) hc

/-- **Theorem 7, 3, at most one**: with the half widths `r`, if `∑ j |(1 - Y M) i j| r j < r i` for every `i` and every `M` in the ranges, the box has at most one level point. -/
theorem at_most_one {x y : ι → ℝ} (hx : x ∈ Icc lo hi) (hy : y ∈ Icc lo hi) (lx : LevelAt L x) (ly : LevelAt L y) : x = y := by
  by_contra hne
  obtain ⟨j, hj⟩ := Function.ne_iff.mp hne
  have : Nonempty ι := ⟨j⟩
  obtain ⟨i, hmax⟩ := norm_box r (y - x)
  have c0 : 0 < |(y - x) i| / r i := lt_of_lt_of_le (div_pos (abs_pos.mpr (by simpa [sub_eq_zero] using Ne.symm hj)) (r0 j)) (hmax j)
  have k := closer S Y small hx hy c0 (fun j => by have := hmax j; rwa [div_le_iff₀ (r0 j)] at this) i
  rw [(level_iff S.one hx).mp lx, (level_iff S.one hy).mp ly, mulVec_zero] at k
  simp only [Pi.zero_apply, sub_zero] at k
  rw [div_mul_cancel₀ _ (r0 i).ne'] at k
  exact lt_irrefl _ k

/-- **Theorem 7, 3, exactly one**: if moreover a Newton step from some point `c` of the box stays in the box, and `Y` can be inverted, there is one. -/
theorem exactly_one {Y' : Matrix ι ι ℝ} (inv : Y' * Y = 1) {c : ι → ℝ} (hc : c ∈ Icc lo hi) (stays : ∀ x ∈ Icc lo hi, ∀ M, InRanges H M → ∀ i, c i - (Y *ᵥ G c) i + ((1 - Y * M) *ᵥ (x - c)) i ∈ Icc (lo i) (hi i)) : ∃! x, x ∈ Icc lo hi ∧ LevelAt L x := by
  classical
  have key : ∃ x ∈ Icc lo hi, LevelAt L x := by
    rcases isEmpty_or_nonempty ι with em | ne
    · exact ⟨c, hc, fun i => (em.false i).elim⟩
    set T : (ι → ℝ) → ι → ℝ := fun x => x - Y *ᵥ G x with hT
    have into : ∀ x ∈ Icc lo hi, T x ∈ Icc lo hi := fun x hx => by
      have : ∀ i, T x i ∈ Icc (lo i) (hi i) := fun i => by
        obtain ⟨M, hM, e⟩ := mean_matrix S Y hc hx i
        have k := stays x hx M hM i
        rw [sub_mulVec, one_mulVec] at k
        simp only [Pi.sub_apply] at k
        rw [← e] at k
        convert k using 1; simp only [hT, Pi.sub_apply]; ring
      exact ⟨fun i => (this i).1, fun i => (this i).2⟩
    have contG : ContinuousOn G (Icc lo hi) := continuousOn_pi.mpr fun i => S.two.contG i (mem_univ i)
    have contT : ContinuousOn T (Icc lo hi) := continuousOn_id.sub ((Continuous.matrix_mulVec continuous_const continuous_id).comp_continuousOn contG)
    -- the size of the step, in the norm of the box
    set size : (ι → ℝ) → ℝ := fun x => Finset.univ.sup' Finset.univ_nonempty fun i => |T x i - x i| / r i with hsize
    have contS : ContinuousOn size (Icc lo hi) := ContinuousOn.finset_sup'_apply _ fun i _ => ((((continuous_apply i).comp_continuousOn contT).sub (continuous_apply i).continuousOn).abs).div_const _
    obtain ⟨x, hx, least⟩ := isCompact_Icc.exists_isMinOn ⟨c, hc⟩ contS
    refine ⟨x, hx, (level_iff S.one hx).mpr ?_⟩
    have at_i : ∀ y i, |T y i - y i| ≤ size y * r i := fun y i => by
      rw [← div_le_iff₀ (r0 i)]; exact Finset.le_sup' (fun i => |T y i - y i| / r i) (Finset.mem_univ i)
    have fixed : size x ≤ 0 := by
      by_contra hpos
      have hpos := not_le.mp hpos
      have less : size (T x) < size x := by
        rw [hsize]; simp only
        rw [Finset.sup'_lt_iff]
        intro i _
        rw [div_lt_iff₀ (r0 i)]
        have := closer S Y small hx (into x hx) hpos (fun j => at_i x j) i
        exact this
      exact absurd (least (into x hx)) (not_le.mpr less)
    have still : Y *ᵥ G x = 0 := by
      funext i
      have a := (at_i x i).trans (mul_nonpos_of_nonpos_of_nonneg fixed (r0 i).le)
      have := abs_nonpos_iff.mp a
      simp only [hT, Pi.sub_apply] at this
      simp only [Pi.zero_apply]; linarith
    have := congrArg (Y' *ᵥ ·) still
    simpa only [mulVec_mulVec, inv, one_mulVec, mulVec_zero] using this
  obtain ⟨x, hx, l⟩ := key
  exact ⟨x, ⟨hx, l⟩, fun y hy => (at_most_one S Y r0 small hx hy.1 l hy.2).symm⟩

end Newton

/-! ## The count -/

/-- The division of a box for the level points has ended. `found` are the level points in the region `R` that were found. -/
inductive Counted (L : (ι → ℝ) → EReal) (R found : Set (ι → ℝ)) : Set (ι → ℝ) → Prop
  /-- there is none in it -/
  | none (X : Set (ι → ℝ)) (h : ∀ x ∈ X, ¬LevelAt L x) : Counted L R found X
  /-- it lies in a box `Z` that has exactly one, which is one of those found or is outside the region -/
  | one (X Z : Set (ι → ℝ)) (p : ι → ℝ) (hX : X ⊆ Z) (h : ∀ x ∈ Z, LevelAt L x → x = p) (hp : p ∈ found ∨ p ∉ R) : Counted L R found X
  /-- cut to a part that holds all of its level points -/
  | cut (X X' : Set (ι → ℝ)) (h : ∀ x ∈ X, LevelAt L x → x ∈ X') (rest : Counted L R found X') : Counted L R found X
  /-- halved -/
  | half (X A B : Set (ι → ℝ)) (h : X ⊆ A ∪ B) (a : Counted L R found A) (b : Counted L R found B) : Counted L R found X

omit [Fintype ι] in
/-- **Theorem 7, the count**: when the division of the region has ended, the level points in it are those found. -/
theorem all_found {R found : Set (ι → ℝ)} (h : Counted L R found R) (true' : ∀ p ∈ found, p ∈ R ∧ LevelAt L p) : {x | x ∈ R ∧ LevelAt L x} = found := by
  have key : ∀ X, Counted L R found X → ∀ x ∈ X, x ∈ R → LevelAt L x → x ∈ found := fun X hX => by
    induction hX with
    | none X h => exact fun x hx _ l => absurd l (h x hx)
    | one X Z p hX h hp =>
      intro x hx hR l
      have e := h x (hX hx) l
      rcases hp with hp | hp
      · rw [e]; exact hp
      · rw [e] at hR; exact absurd hR hp
    | cut X X' h rest ih => exact fun x hx hR l => ih x (h x hx l) hR l
    | half X A B h a b iha ihb => exact fun x hx hR l => (h hx).elim (fun k => iha x k hR l) fun k => ihb x k hR l
  exact Subset.antisymm (fun x hx => key R h x hx.1 hx.1 hx.2) fun p hp => true' p hp

/-! ## Which of them are peaks -/

omit [DecidableEq ι] in
/-- The second slope along a way in the box is that of a symmetric matrix in the ranges, as the range of `∂ᵢ∂ⱼ` is that of `∂ⱼ∂ᵢ`. -/
lemma symmetric_there {G : (ι → ℝ) → ι → ℝ} {K : (ι → ℝ) → ι → ι → ℝ} (S : Smooth₂ L lo hi D H G K) (Hs : ∀ i j, H i j = H j i) {z : ι → ℝ} (hz : z ∈ Icc lo hi) : ∃ M, InRanges H M ∧ (∀ i j, M i j = M j i) ∧ ∀ v : ι → ℝ, v ⬝ᵥ Matrix.of (K z) *ᵥ v = v ⬝ᵥ M *ᵥ v := by
  refine ⟨Matrix.of fun i j => (K z i j + K z j i) / 2, fun i j => ?_, fun i j => by simp only [Matrix.of_apply]; ring, fun v => ?_⟩
  · have a := S.two.mem z hz i (mem_univ i) j (mem_univ j)
    have b := S.two.mem z hz j (mem_univ j) i (mem_univ i)
    rw [← Hs i j] at b
    simp only [Matrix.of_apply]
    rcases le_total (K z i j) (K z j i) with h | h
    · exact Span.has_between a b (EReal.coe_le_coe_iff.mpr (by linarith)) (EReal.coe_le_coe_iff.mpr (by linarith))
    · exact Span.has_between b a (EReal.coe_le_coe_iff.mpr (by linarith)) (EReal.coe_le_coe_iff.mpr (by linarith))
  · simp only [dotProduct, mulVec, Matrix.of_apply, Finset.mul_sum]
    have e : ∑ i, ∑ j, v i * (K z i j * v j) = ∑ i, ∑ j, v i * (K z j i * v j) := by
      rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    have f : ∑ i, ∑ j, v i * ((K z i j + K z j i) / 2 * v j) = (∑ i, ∑ j, v i * (K z i j * v j) + ∑ i, ∑ j, v i * (K z j i * v j)) / 2 := by
      rw [← Finset.sum_add_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.sum_add_distrib, Finset.sum_div]; exact Finset.sum_congr rfl fun j _ => by ring
    rw [f, ← e]; ring

/-- From a level point to another point of the box: up if the second slope that way is above 0 throughout, down if below. -/
lemma from_level {G : (ι → ℝ) → ι → ℝ} {K : (ι → ℝ) → ι → ι → ℝ} (S : Smooth₂ L lo hi D H G K) {x y : ι → ℝ} (hx : x ∈ Icc lo hi) (hy : y ∈ Icc lo hi) (l : LevelAt L x) :
    ((∀ z ∈ Icc lo hi, (y - x) ⬝ᵥ Matrix.of (K z) *ᵥ (y - x) < 0) → L y < L x) ∧ ((∀ z ∈ Icc lo hi, 0 < (y - x) ⬝ᵥ Matrix.of (K z) *ᵥ (y - x)) → L x < L y) := by
  have T := fine_twice (convex_Icc lo hi) (fun a _ b _ i hi' => absurd (mem_univ i) hi') S.one S.two
  have e0 := (level_iff S.one hx).mp l
  have real : ∀ z ∈ Icc lo hi, L z = ((L z).toReal : EReal) := fun z hz => (is_real ((S.one.near z hz).self_of_nhdsWithin (self_slice z))).symm
  have on := fun t (ht : t ∈ Icc (0:ℝ) 1) => on_way (convex_Icc lo hi) hx hy ht
  rw [real y hy, real x hx, EReal.coe_lt_coe_iff, EReal.coe_lt_coe_iff]
  constructor <;> intro q
  · have a1 : StrictAntiOn (fun t : ℝ => G (x + t • (y - x)) ⬝ᵥ (y - x)) (Icc 0 1) :=
      strictAntiOn_of_hasDerivWithinAt_neg (convex_Icc 0 1) (fun t ht => (T.d2 x hx y hy t ht).continuousWithinAt) (fun t ht => (T.d2 x hx y hy t (interior_subset ht)).mono interior_subset) fun t ht => q _ (on t (interior_subset ht))
    have a2 : StrictAntiOn (fun t : ℝ => (L (x + t • (y - x))).toReal) (Icc 0 1) := by
      refine strictAntiOn_of_hasDerivWithinAt_neg (convex_Icc 0 1) (fun t ht => (T.d1 x hx y hy t ht).continuousWithinAt) (fun t ht => (T.d1 x hx y hy t (interior_subset ht)).mono interior_subset) fun t ht => ?_
      have := a1 (left_mem_Icc.mpr zero_le_one) (interior_subset ht) (by rw [interior_Icc] at ht; exact ht.1)
      simpa [e0] using this
    have := a2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) one_pos
    simpa using this
  · have a1 : StrictMonoOn (fun t : ℝ => G (x + t • (y - x)) ⬝ᵥ (y - x)) (Icc 0 1) :=
      strictMonoOn_of_hasDerivWithinAt_pos (convex_Icc 0 1) (fun t ht => (T.d2 x hx y hy t ht).continuousWithinAt) (fun t ht => (T.d2 x hx y hy t (interior_subset ht)).mono interior_subset) fun t ht => q _ (on t (interior_subset ht))
    have a2 : StrictMonoOn (fun t : ℝ => (L (x + t • (y - x))).toReal) (Icc 0 1) := by
      refine strictMonoOn_of_hasDerivWithinAt_pos (convex_Icc 0 1) (fun t ht => (T.d1 x hx y hy t ht).continuousWithinAt) (fun t ht => (T.d1 x hx y hy t (interior_subset ht)).mono interior_subset) fun t ht => ?_
      have := a1 (left_mem_Icc.mpr zero_le_one) (interior_subset ht) (by rw [interior_Icc] at ht; exact ht.1)
      simpa [e0] using this
    have := a2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) one_pos
    simpa using this

/-- **A peak**: with the diagonal of `Vᵀ M V` below 0 by more than the sizes of the other entries of the row, for every `M` in the ranges (every eigenvalue is then below 0), a level point of the box is higher than every other point of it. -/
theorem level_is_peak {G : (ι → ℝ) → ι → ℝ} {K : (ι → ℝ) → ι → ι → ℝ} (S : Smooth₂ L lo hi D H G K) (Hs : ∀ i j, H i j = H j i) {V V' : Matrix ι ι ℝ} (inv : V * V' = 1) (neg : ∀ M, InRanges H M → ∀ i, (Vᵀ * M * V) i i + ∑ j ∈ Finset.univ.erase i, |(Vᵀ * M * V) i j| < 0) {x : ι → ℝ}
    (hx : x ∈ Icc lo hi) (l : LevelAt L x) : ∀ y ∈ Icc lo hi, y ≠ x → L y < L x := by
  intro y hy hne
  refine (from_level S hx hy l).1 fun z hz => ?_
  obtain ⟨M, hMr, hMs, e⟩ := symmetric_there S Hs hz
  rw [e]
  set w := V' *ᵥ (y - x) with hw
  have back : V *ᵥ w = y - x := by rw [hw, mulVec_mulVec, inv, one_mulVec]
  have q : (y - x) ⬝ᵥ M *ᵥ (y - x) = w ⬝ᵥ (Vᵀ * M * V) *ᵥ w := by
    rw [← back, Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec w, vecMul_transpose]
  have w0 : w ≠ 0 := fun e => hne (by rw [e, mulVec_zero] at back; exact (sub_eq_zero.mp back.symm))
  obtain ⟨i₀, hi₀⟩ := Function.ne_iff.mp w0
  have : Nonempty ι := ⟨i₀⟩
  set A := Vᵀ * M * V with hA
  have As : ∀ i j, A i j = A j i := fun i j => by
    have : Aᵀ = A := by
      rw [hA, transpose_mul, transpose_mul, transpose_transpose, ← Matrix.mul_assoc]
      congr 2; ext i j; exact hMs j i
    exact congrFun (congrFun this j) i
  set τ := Finset.univ.sup' Finset.univ_nonempty fun i => A i i + ∑ j ∈ Finset.univ.erase i, |A i j| with hτ
  have τ0 : τ < 0 := (Finset.sup'_lt_iff _).mpr fun i _ => neg M hMr i
  have b := largest_bend As (τ := τ) (fun i => Finset.le_sup' (fun i => A i i + ∑ j ∈ Finset.univ.erase i, |A i j|) (Finset.mem_univ i)) w
  have p : 0 < ∑ i, w i ^ 2 := Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i₀, Finset.mem_univ i₀, by have : w i₀ ≠ 0 := hi₀; positivity⟩
  rw [q]; exact b.trans_lt (mul_neg_of_neg_of_pos τ0 p)

/-- **No peak**: with an entry of the diagonal of `Vᵀ M V` above 0 for every `M` in the ranges (an eigenvalue is then above 0), there are points as near as one likes to a level point inside the box that are higher. -/
theorem level_no_peak {G : (ι → ℝ) → ι → ℝ} {K : (ι → ℝ) → ι → ι → ℝ} (S : Smooth₂ L lo hi D H G K) {V : Matrix ι ι ℝ} {k : ι} (pos : ∀ M, InRanges H M → 0 < (Vᵀ * M * V) k k) {x : ι → ℝ} (hx : ∀ i, lo i < x i ∧ x i < hi i) (l : LevelAt L x) : ∃ᶠ y in 𝓝 x, L x < L y := by
  have hxX : x ∈ Icc lo hi := ⟨fun i => (hx i).1.le, fun i => (hx i).2.le⟩
  set v : ι → ℝ := V *ᵥ Pi.single k 1 with hv
  have c : Tendsto (fun t : ℝ => x + t • v) (𝓝[>] 0) (𝓝 x) := by
    have : Continuous fun t : ℝ => x + t • v := by fun_prop
    have := this.tendsto 0
    rw [zero_smul, add_zero] at this; exact this.mono_left nhdsWithin_le_nhds
  refine c.frequently (Eventually.frequently ?_)
  have inside : ∀ᶠ y in 𝓝 x, y ∈ Icc lo hi := by
    have : ∀ᶠ y in 𝓝 x, ∀ i, lo i < y i ∧ y i < hi i := eventually_all.mpr fun i => by
      have ci := (continuous_apply i).tendsto x
      exact (ci.eventually (lt_mem_nhds (hx i).1)).and (ci.eventually (gt_mem_nhds (hx i).2))
    exact this.mono fun y hy => ⟨fun i => (hy i).1.le, fun i => (hy i).2.le⟩
  filter_upwards [c.eventually inside, self_mem_nhdsWithin] with t ht t0
  have t0 : 0 < t := t0
  refine (from_level S hxX ht l).2 fun z hz => ?_
  have hM : InRanges H (Matrix.of (K z)) := fun i j => S.two.mem z hz i (mem_univ i) j (mem_univ j)
  have p := pos _ hM
  have e : (Vᵀ * Matrix.of (K z) * V) k k = v ⬝ᵥ Matrix.of (K z) *ᵥ v := by
    have q : v ⬝ᵥ Matrix.of (K z) *ᵥ v = (Pi.single k (1:ℝ) : ι → ℝ) ⬝ᵥ (Vᵀ * Matrix.of (K z) * V) *ᵥ Pi.single k 1 := by
      rw [hv, Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec (Pi.single k 1), vecMul_transpose]
    rw [q]; simp
  rw [add_sub_cancel_left, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, ← e]
  positivity

omit [Fintype ι] in
/-- A peak at which every slope exists, the formula being a number next to it, is a level point. -/
theorem peak_is_level {x : ι → ℝ} (top : ∀ᶠ y in 𝓝 x, L y ≤ L x) (sl : ∀ i, (∀ᶠ t : ℝ in 𝓝 0, L (x + t • (Pi.single i 1 : ι → ℝ)) ≠ ⊤ ∧ L (x + t • (Pi.single i 1 : ι → ℝ)) ≠ ⊥) ∧ DifferentiableAt ℝ (fun t : ℝ => (L (x + t • (Pi.single i 1 : ι → ℝ))).toReal) 0) : LevelAt L x := fun i => by
  refine ⟨(sl i).1, ?_⟩
  have c : Tendsto (fun t : ℝ => x + t • (Pi.single i 1 : ι → ℝ)) (𝓝 0) (𝓝 x) := by
    have : Continuous fun t : ℝ => x + t • (Pi.single i 1 : ι → ℝ) := by fun_prop
    simpa using this.tendsto 0
  have m : IsLocalMax (fun t : ℝ => (L (x + t • (Pi.single i 1 : ι → ℝ))).toReal) 0 := by
    have r0 := (sl i).1.self_of_nhds
    filter_upwards [c.eventually top, (sl i).1] with t h1 h2
    simp only [zero_smul, add_zero] at r0 ⊢
    exact EReal.toReal_le_toReal h1 h2.2 r0.1
  have := (sl i).2.hasDerivAt
  rwa [m.hasDerivAt_eq_zero this] at this

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.no_level
#print axioms Surpyval.GeneralProver.newton_holds
#print axioms Surpyval.GeneralProver.at_most_one
#print axioms Surpyval.GeneralProver.exactly_one
#print axioms Surpyval.GeneralProver.all_found
#print axioms Surpyval.GeneralProver.level_is_peak
#print axioms Surpyval.GeneralProver.level_no_peak
#print axioms Surpyval.GeneralProver.peak_is_level
