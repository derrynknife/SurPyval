import SurpyvalProofs.RegressionsRangeCell

/-!
# The ceiling of a cell with ranges, whole

Part 5 of `docs/proofs/regressions.rst` with units that failed between two ages, as the package has it (`Problem.ceilings` with `_with_ranges` and `_Ranges`): the ceiling of Theorem 13 for the parts of the rows and the parabola of `RegressionsRangeCell.lean` for the ranges, together. Under the odds a range adds `n ω(d)` (`odds_cell`). Under the hazards the unit found failed reads its curve at `ψ(v_2) + ω(d) + γ'x`, in the middle too, and its number moves with the cell (`haz_cell`).

`Above` is what is asked of the `ω` of a range: it holds with the parabola in a cell that is clear of `b = 0` (`above_clear`), and with the most of `ω` in one that is not (`above_unclear`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsRangeCeiling

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsCeiling Surpyval.RegressionsCover Surpyval.RegressionsCeilingWays Surpyval.RegressionsRangeCell

variable {κ : Type*} [Fintype κ] {ι : Type*} [Fintype ι] {p : ℕ} {K : Law} {C : Curve}

/-! ## One step, with numbers added to the `z` -/

/-- One step from `θ0` to `θ`, where a number `u` is added to `z = ψ(v) + γ'x` of each part, `u0` in the middle. The number `s` of a part moves by `e`, `v` by `V`; `u` is at most `u0 + o` and half of `q`, times the new number. The `o` stands beside `ψ' V` in the slope and in the product with `e`. -/
theorem shifted_step {P : κ → PartRow p} (hn : ∀ j, 0 ≤ (P j).n) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v) (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v)
    {θ0 θ : Fin (p + 2) → ℝ} {s e V lb pb gb u0 u o q : κ → ℝ} (hV : ∀ j, vOf θ (P j).y = vOf θ0 (P j).y + V j) (he : Cancels P e)
    (hlb : ∀ j, (P j).part = .exact → ∀ t ∈ Icc (0 : ℝ) 1, lam2 (vOf θ0 (P j).y + t * V j) ≤ lb j) (hpb : ∀ j, ∀ t ∈ Icc (0 : ℝ) 1, (s j + e j) * ψ2 (vOf θ0 (P j).y + t * V j) ≤ pb j)
    (hc : ∀ j, conj K (P j).part (s j + e j) ≤ conj K (P j).part (s j) - (C.ψ (vOf θ0 (P j).y) + u0 j + gam θ0 ⬝ᵥ (P j).x) * e j + gb j * e j ^ 2 / 2)
    (hq : ∀ j, (s j + e j) * u j ≤ (s j + e j) * u0 j + (s j + e j) * o j + q j / 2) {lead : ℝ} (hlead : log (θ 0) ≤ lead) :
    ceil K C P (fun j => s j + e j) θ + ∑ j, (P j).n * ((s j + e j) * u j) ≤ exactN P * lead + (restCeil K C P s θ0 + ∑ j, (P j).n * (s j * u0 j))
      + (∑ j, (P j).n * ((match (P j).part with | .exact => lam1 (vOf θ0 (P j).y) * V j | _ => 0) + s j * (C.ψ' (vOf θ0 (P j).y) * V j + o j)))
      + 1 / 2 * ∑ j, (P j).n * (((match (P j).part with | .exact => lb j | _ => 0) + pb j) * V j ^ 2 + 2 * (C.ψ' (vOf θ0 (P j).y) * V j + o j) * e j + gb j * e j ^ 2 + q j) := by
  have N0 : 0 ≤ exactN P := Finset.sum_nonneg fun j _ => by cases (P j).part <;> simp only [le_refl, hn j]
  have lead' := mul_le_mul_of_nonneg_left hlead N0
  rw [ceil_eq]
  have c0 := cancels_dot he (gam θ0)
  suffices restCeil K C P (fun j => s j + e j) θ + ∑ j, (P j).n * ((s j + e j) * u j) ≤ (restCeil K C P s θ0 + ∑ j, (P j).n * (s j * u0 j))
      + (∑ j, (P j).n * ((match (P j).part with | .exact => lam1 (vOf θ0 (P j).y) * V j | _ => 0) + s j * (C.ψ' (vOf θ0 (P j).y) * V j + o j)))
      + 1 / 2 * (∑ j, (P j).n * (((match (P j).part with | .exact => lb j | _ => 0) + pb j) * V j ^ 2 + 2 * (C.ψ' (vOf θ0 (P j).y) * V j + o j) * e j + gb j * e j ^ 2 + q j))
      - ∑ j, (P j).n * (e j * (gam θ0 ⬝ᵥ (P j).x)) by linarith
  rw [restCeil, restCeil, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  have c1 := hc j
  have c4 := hq j
  have c2 := RegressionsCeiling.taylor_le (f := fun v => (s j + e j) * C.ψ v) (f' := fun v => (s j + e j) * C.ψ' v) (f'' := fun v => (s j + e j) * ψ2 v) (x := vOf θ0 (P j).y) (w := V j) (c := pb j)
    (fun t _ => (C.slope _).const_mul _) (fun t _ => (hψ2 _).const_mul _) (hpb j)
  rw [← hV j] at c2
  cases hp : (P j).part with
  | exact =>
    have c3 := RegressionsCeiling.taylor_le (f := fun v => log (C.ψ' v)) (f' := lam1) (f'' := lam2) (x := vOf θ0 (P j).y) (w := V j) (c := lb j) (fun t _ => hl1 _) (fun t _ => hl2 _) (hlb j hp)
    rw [← hV j] at c3
    simp only [hp] at c1 ⊢
    refine le_trans (le_of_eq ?_) ((mul_le_mul_of_nonneg_left (add_le_add c3 (add_le_add c1 (add_le_add c2 c4))) (hn j)).trans (le_of_eq ?_)) <;> ring
  | running =>
    simp only [hp] at c1 ⊢
    refine le_trans (le_of_eq ?_) ((mul_le_mul_of_nonneg_left (add_le_add c1 (add_le_add c2 c4)) (hn j)).trans (le_of_eq ?_)) <;> ring
  | found =>
    simp only [hp] at c1 ⊢
    refine le_trans (le_of_eq ?_) ((mul_le_mul_of_nonneg_left (add_le_add c1 (add_le_add c2 c4)) (hn j)).trans (le_of_eq ?_)) <;> ring

/-! ## The cell -/

/-- How `v` of an age moves along the two edges. -/
def edge (Ea Eb : Fin 2 → ℝ) (y : ℝ) : Fin 2 → ℝ := y • Eb + Ea

lemma edge_moves (θ0 : Fin (p + 2) → ℝ) (Ea Eb δ : Fin 2 → ℝ) (γ : Fin p → ℝ) (y : ℝ) : vOf (inCell θ0 Ea Eb δ γ) y = vOf θ0 y + edge Ea Eb y ⬝ᵥ δ := by
  show (θ0 0 + Eb ⬝ᵥ δ) * y + (θ0 1 + Ea ⬝ᵥ δ) = θ0 0 * y + θ0 1 + _
  rw [edge, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring

/-- What is asked of the parts of the rows in a cell, `u0` the numbers added to the `z` in the middle. `s j + S j δ` are the numbers of the parts: they cancel the covariates, are in reach, and move from `s j` as slopes of `g` do; or a number is held (`S j = 0`), and then any will do for which `g*` is finite. -/
structure PartCell (K : Law) (C : Curve) (P : κ → PartRow p) (g'' : Part → ℝ → ℝ) (ψ2 lam2 : ℝ → ℝ) (θ0 : Fin (p + 2) → ℝ) (Ea Eb : Fin 2 → ℝ) (u0 s : κ → ℝ) (S : κ → Fin 2 → ℝ) (lb pb gb : κ → ℝ) : Prop where
  slopes : Cancels P s
  moves : ∀ k, Cancels P fun j => S j k
  numbers : ∀ j, (S j = 0 ∧ Finite K (P j).part (s j)) ∨ (s j = gSlope K (P j).part (C.ψ (vOf θ0 (P j).y) + u0 j + gam θ0 ⬝ᵥ (P j).x) ∧ ∀ δ ∈ square, (∃ w, gSlope K (P j).part w = s j + S j ⬝ᵥ δ) ∧
    ∀ u, gSlope K (P j).part u = s j + S j ⬝ᵥ δ → 1 / |g'' (P j).part u| ≤ gb j)
  lam : ∀ j, (P j).part = .exact → ∀ δ ∈ square, lam2 (vOf θ0 (P j).y + edge Ea Eb (P j).y ⬝ᵥ δ) ≤ lb j
  psi : ∀ j, ∀ δ ∈ square, ∀ δ' ∈ square, (s j + S j ⬝ᵥ δ) * ψ2 (vOf θ0 (P j).y + edge Ea Eb (P j).y ⬝ᵥ δ') ≤ pb j

lemma cancels_along {P : κ → PartRow p} {S : κ → Fin 2 → ℝ} (h : ∀ k, Cancels P fun j => S j k) (δ : Fin 2 → ℝ) : Cancels P fun j => S j ⬝ᵥ δ := by
  have e : ∀ j, ((P j).n * (S j ⬝ᵥ δ)) • (P j).x = δ 0 • (((P j).n * S j 0) • (P j).x) + δ 1 • (((P j).n * S j 1) • (P j).x) := fun j => by
    rw [smul_smul, smul_smul, ← add_smul]; congr 1; simp only [dotProduct, Fin.sum_univ_two]; ring
  have h0 := h 0; have h1 := h 1
  unfold Cancels at h0 h1 ⊢
  simp only [e]; rw [Finset.sum_add_distrib, ← Finset.smul_sum, ← Finset.smul_sum, h0, h1, smul_zero, smul_zero, add_zero]

/-- The numbers at each place of the cell are allowed, and `g*` there is below its parabola. -/
lemma numbers_move {q : Part} {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope K q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {s z gb : ℝ} {S : Fin 2 → ℝ}
    (h : (S = 0 ∧ Finite K q s) ∨ (s = gSlope K q z ∧ ∀ δ ∈ square, (∃ w, gSlope K q w = s + S ⬝ᵥ δ) ∧ ∀ u, gSlope K q u = s + S ⬝ᵥ δ → 1 / |g'' q u| ≤ gb)) {δ : Fin 2 → ℝ} (hδ : δ ∈ square) :
    Finite K q (s + S ⬝ᵥ δ) ∧ conj K q (s + S ⬝ᵥ δ) ≤ conj K q s - z * (S ⬝ᵥ δ) + gb * (S ⬝ᵥ δ) ^ 2 / 2 := by
  rcases h with ⟨rfl, hf⟩ | ⟨rfl, h⟩
  · simp only [zero_dotProduct, add_zero]; exact ⟨hf, by simp⟩
  · obtain ⟨⟨w, hw⟩, -⟩ := h δ hδ
    refine ⟨by rw [← hw]; exact (conj_at K q w).1, ?_⟩
    have c := conj_taylor K q (hg q) (neg q) (z := z) (w := w) (c := gb) fun u hu => by
      have a := (strictAnti_of_hasDerivAt_neg (hg q) (neg q)).antitone.image_uIcc_subset ⟨u, hu, rfl⟩
      rw [← segment_eq_uIcc, segment_eq_image'] at a
      obtain ⟨t, ht, e⟩ := a
      have b := (h _ (square_smul hδ ht)).2 u (by rw [← e, hw, dotProduct_smul]; simp only [smul_eq_mul]; ring)
      have n0 := neg q u
      rwa [abs_of_neg n0, div_le_iff₀ (by linarith)] at b
    rwa [hw, add_sub_cancel_left] at c

/-! ## The ranges -/

/-- For the second part of a range a function of its two ages, and 0 for any other part. -/
def atSecond (D : ι → SeenRow p) (f : ι → ℝ → ℝ → ℝ) (j : ι × Bool) : ℝ := match (D j.1).seen, j.2 with
  | .failedBetween l r, true => f j.1 l r
  | _, _ => 0

/-- A sum over the ranges is one over the second parts. -/
lemma sum_atSecond (D : ι → SeenRow p) (f : ι → ℝ → ℝ → ℝ) (c : ι × Bool → ℝ) :
    ∑ j, (partsOf D j).n * (c j * atSecond D f j) = ∑ i, (D i).n * (match (D i).seen with | .failedBetween l r => c (i, true) * f i l r | _ => 0) := by
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_bool]
  unfold partsOf atSecond
  cases (D i).seen <;> simp

/-- `d` of a range at `θ`. -/
noncomputable def gapAt (C : Curve) (θ : Fin (p + 2) → ℝ) (l r : ℝ) : ℝ := C.ψ (vOf θ r) - C.ψ (vOf θ l)

/-- At the place `δ` of the cell `c ω(d)` is at most `c (u0 + o)` and half of `q`, for each number `c` between `low` and `high`, wherever `b > 0`. -/
def Above (C : Curve) (θ0 : Fin (p + 2) → ℝ) (Ea Eb : Fin 2 → ℝ) (l r low high u0 : ℝ) (o q : (Fin 2 → ℝ) → ℝ) : Prop :=
  ∀ δ ∈ square, ∀ γ, 0 < θ0 0 + Eb ⬝ᵥ δ → ∀ c, low ≤ c → c ≤ high → c * omega (gapAt C (inCell θ0 Ea Eb δ γ) l r) ≤ c * u0 + c * o δ + q δ / 2

lemma gap_width (C : Curve) (θ0 : Fin (p + 2) → ℝ) (Ea Eb δ : Fin 2 → ℝ) (γ : Fin p → ℝ) (l r : ℝ) :
    gapAt C (inCell θ0 Ea Eb δ γ) l r = widthAt C (vOf θ0 l) (vOf θ0 r) (edge Ea Eb l) ((r - l) • Eb) δ ∧
      (0 < θ0 0 + Eb ⬝ᵥ δ → l < r → vOf θ0 l + moveBy (edge Ea Eb l) δ < vOf θ0 r + (moveBy (edge Ea Eb l) δ + moveBy ((r - l) • Eb) δ)) := by
  have e : ∀ V : Fin 2 → ℝ, moveBy V δ = V ⬝ᵥ δ := fun _ => rfl
  have r' : edge Ea Eb l ⬝ᵥ δ + ((r - l) • Eb) ⬝ᵥ δ = edge Ea Eb r ⬝ᵥ δ := by
    simp only [edge, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  constructor
  · unfold gapAt widthAt; rw [edge_moves, edge_moves, e, e, r']
  · intro hb hlr
    rw [e, e, r', ← edge_moves θ0 Ea Eb δ (0 : Fin p → ℝ), ← edge_moves θ0 Ea Eb δ (0 : Fin p → ℝ)]
    exact vOf_mono (show 0 < inCell θ0 Ea Eb δ (0 : Fin p → ℝ) 0 from hb) hlr

/-- The parabola of the package over a range, twice: the form of degree two of `range_cell_most`, and what is added to it. -/
noncomputable def rangeForm (C : Curve) (ψ2 : ℝ → ℝ) (one two : ℝ) (V G : Fin 2 → ℝ) (third fourth crOff most low high k share : ℝ) (δ : Fin 2 → ℝ) : ℝ :=
  (omegaSlope (C.ψ two - C.ψ one) *
      (((low + high) / 2 * (ψ2 two - ψ2 one) + (high * sqOff one two third fourth V G + (high - low) / 2 * |ψ2 two - ψ2 one|) + k * (high * crOff + (high - low) / 2 * |ψ2 two|)) * moveBy V δ ^ 2 +
        2 * ((low + high) / 2 * ψ2 two) * (moveBy V δ * moveBy G δ) + ((low + high) / 2 * ψ2 two + (1 + 1 / k) * (high * crOff + (high - low) / 2 * |ψ2 two|)) * moveBy G δ ^ 2) -
    low * (omegaSlope most * (1 + omegaSlope most)) * (1 - share) * moveBy (widthMoves C one two V G) δ ^ 2) +
  high * (omegaSlope most * (1 + omegaSlope most)) * (1 / share - 1) * widthOff ψ2 one two third fourth crOff V G ^ 2

/-- **A cell clear of `b = 0`**: `ω` in the middle, its slope there along the moves of `d`, and the parabola. -/
theorem above_clear {ψ2 ψ3 ψ4 : ℝ → ℝ} {θ0 : Fin (p + 2) → ℝ} {Ea Eb : Fin 2 → ℝ} {l r third fourth crOff most low high k share : ℝ} (hlr : l < r) (hR : RangeCell C ψ2 ψ3 ψ4 (vOf θ0 l) (vOf θ0 r) (edge Ea Eb l) ((r - l) • Eb) third fourth crOff)
    (hmost : ∀ δ ∈ square, ∀ γ, 0 < θ0 0 + Eb ⬝ᵥ δ → gapAt C (inCell θ0 Ea Eb δ γ) l r ≤ most) (h0 : 0 ≤ low) (hk : 0 < k) (s0 : 0 < share) (s1 : share < 1) :
    Above C θ0 Ea Eb l r low high (omega (gapAt C θ0 l r)) (fun δ => omegaSlope (gapAt C θ0 l r) * (widthMoves C (vOf θ0 l) (vOf θ0 r) (edge Ea Eb l) ((r - l) • Eb) ⬝ᵥ δ))
      (rangeForm C ψ2 (vOf θ0 l) (vOf θ0 r) (edge Ea Eb l) ((r - l) • Eb) third fourth crOff most low high k share) := fun δ hδ γ hb c hl hh => by
  rw [(gap_width C θ0 Ea Eb δ γ l r).1]
  refine (range_cell_most hR (most := most) (fun y hy hy' => ?_) h0 hl hh hk s0 s1 hδ ((gap_width (p := p) C θ0 Ea Eb δ 0 l r).2 hb hlr)).trans (le_of_eq ?_)
  · rw [← (gap_width C θ0 Ea Eb y (0 : Fin p → ℝ) l r).1]
    refine hmost y hy _ ?_
    have e : ∀ V : Fin 2 → ℝ, moveBy V y = V ⬝ᵥ y := fun _ => rfl
    rw [e, e, smul_dotProduct, smul_eq_mul] at hy'
    unfold vOf at hy'
    have : 0 < (r - l) * (θ0 0 + Eb ⬝ᵥ y) := by linarith
    exact (pos_iff_pos_of_mul_pos this).1 (sub_pos.2 hlr)
  · have e : moveBy (widthMoves C (vOf θ0 l) (vOf θ0 r) (edge Ea Eb l) ((r - l) • Eb)) δ = widthMoves C (vOf θ0 l) (vOf θ0 r) (edge Ea Eb l) ((r - l) • Eb) ⬝ᵥ δ := rfl
    unfold rangeForm gapAt; rw [e]; ring

/-- **A cell that is not**: the most of `ω`, and nothing else. -/
theorem above_unclear {θ0 : Fin (p + 2) → ℝ} {Ea Eb : Fin 2 → ℝ} {l r most low high : ℝ} (hlr : l < r) (hmost : ∀ δ ∈ square, ∀ γ, 0 < θ0 0 + Eb ⬝ᵥ δ → gapAt C (inCell θ0 Ea Eb δ γ) l r ≤ most) (h0 : 0 ≤ low) :
    Above C θ0 Ea Eb l r low high (omega most) (fun _ => 0) (fun _ => 0) := fun δ hδ γ hb c hl _ => by
  have pos : 0 < gapAt C (inCell θ0 Ea Eb δ γ) l r := sub_pos.2 (C.rises (vOf_mono (show 0 < inCell θ0 Ea Eb δ γ 0 from hb) hlr))
  have := range_unclear pos (hmost δ hδ γ hb) (h0.trans hl)
  simpa using this

/-! ## The two ceilings -/

/-- What the parts add to the ceiling of a cell at `δ`: the value in the middle, the slope, and half of the form of degree two. `o j` is what is beside `ψ' V`, `u0 j` what is added to `z`. -/
noncomputable def partCeil (K : Law) (C : Curve) (P : κ → PartRow p) (lam1 : ℝ → ℝ) (θ0 : Fin (p + 2) → ℝ) (Ea Eb : Fin 2 → ℝ) (u0 s : κ → ℝ) (S : κ → Fin 2 → ℝ) (lb pb gb o : κ → ℝ) (lead : ℝ) (δ : Fin 2 → ℝ) : ℝ :=
  exactN P * lead + (restCeil K C P s θ0 + ∑ j, (P j).n * (s j * u0 j))
    + (∑ j, (P j).n * ((match (P j).part with | .exact => lam1 (vOf θ0 (P j).y) * (edge Ea Eb (P j).y ⬝ᵥ δ) | _ => 0) + s j * (C.ψ' (vOf θ0 (P j).y) * (edge Ea Eb (P j).y ⬝ᵥ δ) + o j)))
    + 1 / 2 * ∑ j, (P j).n * (((match (P j).part with | .exact => lb j | _ => 0) + pb j) * (edge Ea Eb (P j).y ⬝ᵥ δ) ^ 2 + 2 * (C.ψ' (vOf θ0 (P j).y) * (edge Ea Eb (P j).y ⬝ᵥ δ) + o j) * (S j ⬝ᵥ δ) + gb j * (S j ⬝ᵥ δ) ^ 2)

omit [Fintype ι] in
lemma parts_nonneg {D : ι → SeenRow p} (hD : ∀ i, (D i).Legal) (j : ι × Bool) : 0 ≤ (partsOf D j).n := by
  obtain ⟨i, b⟩ := j
  have := (hD i).1.le
  unfold partsOf; cases (D i).seen <;> cases b <;> simp only [le_refl, this]

/-- A cell of parts, at one place. -/
lemma part_cell {P : κ → PartRow p} (hn : ∀ j, 0 ≤ (P j).n) {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope K q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v)
    (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v) {θ0 : Fin (p + 2) → ℝ} {Ea Eb : Fin 2 → ℝ} {u0 s : κ → ℝ} {S : κ → Fin 2 → ℝ} {lb pb gb : κ → ℝ} (hc : PartCell K C P g'' ψ2 lam2 θ0 Ea Eb u0 s S lb pb gb)
    {δ : Fin 2 → ℝ} (hδ : δ ∈ square) (γ : Fin p → ℝ) {u o q : κ → ℝ} (hq : ∀ j, (s j + S j ⬝ᵥ δ) * u j ≤ (s j + S j ⬝ᵥ δ) * u0 j + (s j + S j ⬝ᵥ δ) * o j + q j / 2) {lead : ℝ} (hlead : log (θ0 0 + Eb ⬝ᵥ δ) ≤ lead) :
    (∀ j, Finite K (P j).part (s j + S j ⬝ᵥ δ)) ∧ (Cancels P fun j => s j + S j ⬝ᵥ δ) ∧
      ceil K C P (fun j => s j + S j ⬝ᵥ δ) (inCell θ0 Ea Eb δ γ) + ∑ j, (P j).n * ((s j + S j ⬝ᵥ δ) * u j) ≤ partCeil K C P lam1 θ0 Ea Eb u0 s S lb pb gb o lead δ + 1 / 2 * ∑ j, (P j).n * q j := by
  have mv := fun j => numbers_move hg neg (hc.numbers j) hδ
  have ce := cancels_along hc.moves δ
  refine ⟨fun j => (mv j).1, ?_, ?_⟩
  · have hs := hc.slopes
    unfold Cancels at hs ce ⊢
    have : ∀ j, ((P j).n * (s j + S j ⬝ᵥ δ)) • (P j).x = ((P j).n * s j) • (P j).x + ((P j).n * (S j ⬝ᵥ δ)) • (P j).x := fun j => by rw [← add_smul]; congr 1; ring
    simp only [this]; rw [Finset.sum_add_distrib, hs, ce, add_zero]
  · refine (shifted_step (lb := lb) (pb := pb) hn hψ2 hl1 hl2 (fun j => edge_moves θ0 Ea Eb δ γ (P j).y) ce (fun j hj t ht => ?_) (fun j t ht => ?_) (fun j => (mv j).2) hq (lead := lead) hlead).trans (le_of_eq ?_)
    · have := hc.lam j hj _ (square_smul hδ ht); rwa [dotProduct_smul, smul_eq_mul] at this
    · have := hc.psi j δ hδ _ (square_smul hδ ht); rwa [dotProduct_smul, smul_eq_mul] at this
    · unfold partCeil
      simp only [mul_add, Finset.sum_add_distrib]; ring

/-- **The ceiling of a cell with ranges, under the hazards** (Part 5 of regressions.rst): at each place of the cell with `b > 0` and at every `γ`. The numbers of the parts move with the cell, that of a unit found failed at the end of a range from its slope at `ψ(v_2) + ω + γ_0'x`; the slope of `ω` along the moves of `d` stands beside `ψ' V` for it; and the parabola of each range is added. -/
theorem haz_cell {D : ι → SeenRow p} (hD : ∀ i, (D i).Legal) {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope minLaw q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v)
    (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v) {θ0 : Fin (p + 2) → ℝ} {Ea Eb : Fin 2 → ℝ} {w0 low high : ι → ℝ} {o q : ι → (Fin 2 → ℝ) → ℝ} {s : ι × Bool → ℝ} {S : ι × Bool → Fin 2 → ℝ} {lb pb gb : ι × Bool → ℝ}
    (hc : PartCell minLaw C (partsOf D) g'' ψ2 lam2 θ0 Ea Eb (atSecond D fun i _ _ => w0 i) s S lb pb gb) (hw : ∀ i l r, (D i).seen = .failedBetween l r → Above C θ0 Ea Eb l r (low i) (high i) (w0 i) (o i) (q i) ∧ ∀ δ ∈ square, low i ≤ s (i, true) + S (i, true) ⬝ᵥ δ ∧ s (i, true) + S (i, true) ⬝ᵥ δ ≤ high i)
    {δ : Fin 2 → ℝ} (hδ : δ ∈ square) (γ : Fin p → ℝ) (hb : 0 < θ0 0 + Eb ⬝ᵥ δ) {lead : ℝ} (hlead : log (θ0 0 + Eb ⬝ᵥ δ) ≤ lead) :
    bentLik minLaw C D (inCell θ0 Ea Eb δ γ) ≤ partCeil minLaw C (partsOf D) lam1 θ0 Ea Eb (atSecond D fun i _ _ => w0 i) s S lb pb gb (atSecond D fun i _ _ => o i δ) lead δ + 1 / 2 * ∑ i, (D i).n * (match (D i).seen with | .failedBetween _ _ => q i δ | _ => 0) := by
  obtain ⟨f, c, B⟩ := part_cell (parts_nonneg hD) hg neg hψ2 hl1 hl2 hc hδ γ (u := atSecond D fun _ l r => omega (gapAt C (inCell θ0 Ea Eb δ γ) l r)) (o := atSecond D fun i _ _ => o i δ) (q := atSecond D fun i _ _ => q i δ) (fun ⟨i, b⟩ => by
    unfold atSecond
    cases hs : (D i).seen <;> cases b <;> simp only [mul_zero, add_zero, zero_div, le_refl]
    rename_i l r
    obtain ⟨h1, h2⟩ := hw i l r hs
    exact h1 δ hδ γ hb _ (h2 δ hδ).1 (h2 δ hδ).2) hlead
  have A := range_ceiling_haz (C := C) hD f c (θ := inCell θ0 Ea Eb δ γ) hb
  have e1 := sum_atSecond D (fun _ l r => omega (gapAt C (inCell θ0 Ea Eb δ γ) l r)) fun j => s j + S j ⬝ᵥ δ
  have e2 := sum_atSecond D (fun i _ _ => q i δ) fun _ => 1
  simp only [one_mul] at e2
  rw [e1, e2] at B
  refine le_trans (le_of_le_of_eq A ?_) B
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold widthOf gapAt
  cases (D i).seen <;> rfl

/-- **The ceiling of a cell with ranges, under the odds** (Part 5 of regressions.rst): that of the parts, and for each range `n` times `ω` in the middle, its slope along the moves of `d`, and the parabola with the number 1. -/
theorem odds_cell {D : ι → SeenRow p} (hD : ∀ i, (D i).Legal) {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope logisticLaw q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v)
    (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v) {θ0 : Fin (p + 2) → ℝ} {Ea Eb : Fin 2 → ℝ} {w0 : ι → ℝ} {o q : ι → (Fin 2 → ℝ) → ℝ} {s : ι × Bool → ℝ} {S : ι × Bool → Fin 2 → ℝ} {lb pb gb : ι × Bool → ℝ}
    (hc : PartCell logisticLaw C (partsOf D) g'' ψ2 lam2 θ0 Ea Eb (fun _ => 0) s S lb pb gb) (hw : ∀ i l r, (D i).seen = .failedBetween l r → Above C θ0 Ea Eb l r 1 1 (w0 i) (o i) (q i))
    {δ : Fin 2 → ℝ} (hδ : δ ∈ square) (γ : Fin p → ℝ) (hb : 0 < θ0 0 + Eb ⬝ᵥ δ) {lead : ℝ} (hlead : log (θ0 0 + Eb ⬝ᵥ δ) ≤ lead) :
    bentLik logisticLaw C D (inCell θ0 Ea Eb δ γ) ≤ partCeil logisticLaw C (partsOf D) lam1 θ0 Ea Eb (fun _ => 0) s S lb pb gb (fun _ => 0) lead δ + ∑ i, (D i).n * (match (D i).seen with | .failedBetween _ _ => w0 i + o i δ + q i δ / 2 | _ => 0) := by
  obtain ⟨f, c, B⟩ := part_cell (parts_nonneg hD) hg neg hψ2 hl1 hl2 hc hδ γ (u := fun _ => 0) (o := fun _ => 0) (q := fun _ => 0) (fun j => by simp) hlead
  simp only [mul_zero, Finset.sum_const_zero, add_zero] at B
  refine (range_ceiling_odds (C := C) hD f c (θ := inCell θ0 Ea Eb δ γ) hb).trans (add_le_add B (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le))
  unfold widthOf
  cases hs : (D i).seen <;> simp only [le_refl]
  rename_i l r
  have := hw i l r hs δ hδ γ hb 1 le_rfl le_rfl
  simp only [one_mul] at this
  exact this

/-- **What the package takes for `log b`**, the `lead` of the two theorems: in a cell clear of `b = 0` its tangent in the middle less `(b - b_0)² / (2 bb²)`, `bb` the largest `b`; in any other its tangent at any `base > 0`. -/
theorem log_lead {b b0 bb base : ℝ} (hb : 0 < b) : (0 < b0 → b0 ≤ bb → b ≤ bb → log b ≤ log b0 + (b - b0) / b0 - (b - b0) ^ 2 / (2 * bb ^ 2)) ∧ (0 < base → log b ≤ log base + b / base - 1) := by
  constructor
  · intro h0 h1 h2
    have way : ∀ t ∈ Icc (0 : ℝ) 1, 0 < b0 + t * (b - b0) ∧ b0 + t * (b - b0) ≤ bb := fun t ht => by
      have e : b0 + t * (b - b0) = (1 - t) * b0 + t * b := by ring
      rw [e]
      constructor
      · rcases ht.1.eq_or_lt with rfl | h
        · linarith
        · have := mul_pos h hb; have := mul_nonneg (sub_nonneg.2 ht.2) h0.le; linarith
      · have := mul_le_mul_of_nonneg_left h1 (sub_nonneg.2 ht.2); have := mul_le_mul_of_nonneg_left h2 ht.1; linarith
    have := RegressionsCeiling.taylor_le (f := log) (f' := fun x => x⁻¹) (f'' := fun x => -(x ^ 2)⁻¹) (x := b0) (w := b - b0) (c := -(bb ^ 2)⁻¹) (fun t ht => hasDerivAt_log (way t ht).1.ne') (fun t ht => hasDerivAt_inv (way t ht).1.ne')
      fun t ht => neg_le_neg (inv_anti₀ (pow_pos (way t ht).1 2) (pow_le_pow_left₀ (way t ht).1.le (way t ht).2 2))
    rw [add_sub_cancel] at this
    refine this.trans (le_of_eq ?_)
    have : bb ≠ 0 := (h0.trans_le h1).ne'
    field_simp; ring
  · intro h0
    have := log_le_sub_one_of_pos (div_pos hb h0)
    rw [log_div hb.ne' h0.ne'] at this; linarith

end Surpyval.RegressionsRangeCeiling

#print axioms Surpyval.RegressionsRangeCeiling.log_lead
#print axioms Surpyval.RegressionsRangeCeiling.shifted_step
#print axioms Surpyval.RegressionsRangeCeiling.above_clear
#print axioms Surpyval.RegressionsRangeCeiling.above_unclear
#print axioms Surpyval.RegressionsRangeCeiling.haz_cell
#print axioms Surpyval.RegressionsRangeCeiling.odds_cell
