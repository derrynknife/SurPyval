import SurpyvalProofs.TruncatedRegressionsCells

/-!
# The first cells cover the half-space, and a cut leaves nothing out

Theorem 2 of `docs/proofs/truncated_regressions.rst`.

In the box's own coordinates the box is `[0, 1]^d`. `fl` is the coordinate that is 0 on `b = 0` (the *floor* is that side), or `none` where `b` is held. For an
order `σ` of the coordinates `corner σ k` is the corner that is reached after `k` steps, each along an edge. The box is cut into the simplices with all
the corners of one order. `side σ first` are the corners but the first, or but the last, which lie on one side of the box; and for each such side that is not
the floor there are the `d` cells `fan`, with some of its corners as points and the ways from `o` to the others, and to the last point, as directions.
-/

open Set Filter Topology

namespace Surpyval.TruncatedRegressions

/-! ## Affine pictures of cells -/

section maps
variable {V E : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup E] [Module ℝ E]

/-- The cell in the parameters of one in the box's coordinates: `y ↦ q + L y`. -/
def Cell.map (c : Cell V) (q : E) (L : V →ₗ[ℝ] E) : Cell E := ⟨c.J, c.K, fun j => q + L (c.P j), fun k => L (c.D k)⟩

lemma Cell.map_at (c : Cell V) (q : E) (L : V →ₗ[ℝ] E) {w : Fin c.J → ℝ} (w' : Fin c.K → ℝ) (one : ∑ j, w j = 1) :
    ∑ j, w j • (q + L (c.P j)) + ∑ k, w' k • L (c.D k) = q + L (∑ j, w j • c.P j + ∑ k, w' k • c.D k) := by
  simp only [smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, one, one_smul, map_add, map_sum, map_smul]; abel

end maps

/-! ## A fan of cells -/

section fan
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- The cell with the points `u 0, ..., u i` and the directions `u i - o, ..., u (d - 1) - o`. -/
def fan (u : ℕ → V) (o : V) (d i : ℕ) : Cell V := ⟨i + 1, d - i, fun j => u j, fun k => u (i + k) - o⟩

lemma sum_head {X : Type*} [AddCommGroup X] [Module ℝ X] (a : ℕ → ℝ) (r : ℝ) (i : ℕ) (f : ℕ → X) :
    ∑ j ∈ Finset.range (i + 1), (if j < i then a j else r) • f j = ∑ j ∈ Finset.range i, a j • f j + r • f i := by
  rw [Finset.sum_range_succ]
  congr 1
  · exact Finset.sum_congr rfl fun j hj => by simp [Finset.mem_range.1 hj]
  · simp

/-- What lies beyond the simplex of `u 0, ..., u (d - 1)`, seen from `o`, is in one of the `d` cells. -/
lemma fan_covers {u : ℕ → V} {o : V} {d : ℕ} {a : ℕ → ℝ} (ha : ∀ j < d, 0 ≤ a j) (h1 : 1 ≤ ∑ j ∈ Finset.range d, a j) :
    ∃ i < d, o + ∑ j ∈ Finset.range d, a j • (u j - o) ∈ (fan u o d i).set := by
  classical
  have hex : ∃ i, 1 ≤ ∑ j ∈ Finset.range (i + 1), a j := by
    refine ⟨d - 1, ?_⟩
    have : 0 < d := by
      by_contra h
      rw [Nat.eq_zero_of_not_pos h] at h1; simp at h1; linarith
    rwa [Nat.sub_add_cancel this]
  set i := Nat.find hex with hi
  have hf : 1 ≤ ∑ j ∈ Finset.range (i + 1), a j := Nat.find_spec hex
  have hid : i < d := by
    by_contra h
    have h : d ≤ i := not_lt.1 h
    rcases Nat.eq_zero_or_pos i with h0 | h0
    · have : d = 0 := by omega
      rw [this] at h1; simp at h1; linarith
    · have hm := Nat.find_min hex (m := i - 1) (by omega)
      rw [Nat.sub_add_cancel h0] at hm
      by_cases hd : d = 0
      · rw [hd] at h1; simp at h1; linarith
      · have h2 := Nat.find_min' hex (m := d - 1) (by rwa [Nat.sub_add_cancel (Nat.pos_of_ne_zero hd)])
        omega
  have before : ∑ j ∈ Finset.range i, a j ≤ 1 := by
    rcases Nat.eq_zero_or_pos i with h0 | h0
    · rw [h0]; simp
    · have hm := Nat.find_min hex (m := i - 1) (by omega)
      rw [Nat.sub_add_cancel h0] at hm; exact (not_le.1 hm).le
  rw [Finset.sum_range_succ] at hf
  set r := 1 - ∑ j ∈ Finset.range i, a j with hr
  -- the weights
  let w : ℕ → ℝ := fun j => if j < i then a j else r
  let w' : ℕ → ℝ := fun k => if k = 0 then a i - r else a (i + k)
  refine ⟨i, hid, fun j => w j, fun k => w' k, ⟨fun j => ?_, fun k => ?_, ?_⟩, ?_⟩
  · show 0 ≤ w j
    simp only [w]; split_ifs with h
    · exact ha _ (h.trans hid)
    · linarith
  · show 0 ≤ w' k
    have hk : (k : ℕ) < d - i := k.2
    simp only [w']; split_ifs with h
    · linarith
    · exact ha _ (by omega)
  · have := Finset.sum_range (n := i + 1) w
    show ∑ j : Fin (i + 1), w j = 1
    rw [← this]
    have := sum_head a r i (fun _ => (1 : ℝ))
    simp only [smul_eq_mul, mul_one] at this
    show ∑ j ∈ Finset.range (i + 1), (if j < i then a j else r) = 1
    rw [this]; linarith
  · show _ = ∑ j : Fin (i + 1), w j • u j + ∑ k : Fin (d - i), w' k • (u (i + k) - o)
    rw [← Finset.sum_range (n := i + 1) fun j => w j • u j, ← Finset.sum_range (n := d - i) fun k => w' k • (u (i + k) - o), sum_head a r i u]
    obtain ⟨e, he⟩ : ∃ e, d - i = e + 1 := ⟨d - i - 1, by omega⟩
    have hd : d = i + (e + 1) := by omega
    rw [he, Finset.sum_range_succ']
    have t1 : ∑ k ∈ Finset.range e, w' (k + 1) • (u (i + (k + 1)) - o) = ∑ k ∈ Finset.range e, a (i + (k + 1)) • (u (i + (k + 1)) - o) :=
      Finset.sum_congr rfl fun k _ => by simp [w']
    have t0 : w' 0 = a i - r := by simp [w']
    rw [t1, t0, hd, Finset.sum_range_add, Finset.sum_range_succ', add_zero]
    have s1 : ∑ j ∈ Finset.range i, a j • (u j - o) = ∑ j ∈ Finset.range i, a j • u j - (1 - r) • o := by
      simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul]; rw [hr]; congr 2; ring
    rw [s1]; module

end fan

/-! ## The box -/

variable {d : ℕ}

/-- The corner after `k` steps along the edges, in the order `σ`. -/
def corner (σ : Equiv.Perm (Fin d)) (k : ℕ) : Fin d → ℝ := fun i => if (σ.symm i : ℕ) < k then 1 else 0

/-- The simplex of all the corners of one order. -/
def orderCell (σ : Equiv.Perm (Fin d)) : Cell (Fin d → ℝ) := ⟨d + 1, 0, fun k => corner σ k, fun k => k.elim0⟩

/-- All its corners but the first, or but the last. -/
def side (σ : Equiv.Perm (Fin d)) (first : Bool) (j : ℕ) : Fin d → ℝ := corner σ (if first then j + 1 else j)

/-- The numbers of a point in its simplex: `1, f (σ 0), ..., f (σ (d - 1)), 0`, whose steps down are the weights. -/
def ladder (f : Fin d → ℝ) (σ : Equiv.Perm (Fin d)) : ℕ → ℝ
  | 0 => 1
  | k + 1 => if h : k < d then f (σ ⟨k, h⟩) else 0

lemma ladder_steps {f : Fin d → ℝ} (h0 : ∀ i, 0 ≤ f i) (h1 : ∀ i, f i ≤ 1) {σ : Equiv.Perm (Fin d)} (hσ : Antitone (f ∘ σ)) (k : ℕ) (hk : k ≤ d) :
    0 ≤ ladder f σ k - ladder f σ (k + 1) := by
  rw [sub_nonneg]
  cases k with
  | zero => simp only [ladder]; split_ifs with h
            · exact h1 _
            · exact zero_le_one
  | succ k =>
    have hk' : k < d := hk
    simp only [ladder, hk', dite_true]
    split_ifs with h
    · exact hσ (Fin.mk_le_mk.2 (Nat.le_succ k))
    · exact h0 _

/-- A point of the box is the mix of the corners with these weights. -/
lemma ladder_sum (f : Fin d → ℝ) (σ : Equiv.Perm (Fin d)) :
    ∑ k ∈ Finset.range (d + 1), (ladder f σ k - ladder f σ (k + 1)) • corner σ k = f ∧
      ∑ k ∈ Finset.range (d + 1), (ladder f σ k - ladder f σ (k + 1)) = 1 := by
  have last : ladder f σ (d + 1) = 0 := by simp [ladder]
  constructor
  · funext i
    set m : ℕ := (σ.symm i : ℕ) with hm
    have hmd : m < d := (σ.symm i).2
    rw [Finset.sum_apply]
    simp only [Pi.smul_apply, smul_eq_mul, corner, ← hm, mul_ite, mul_one, mul_zero]
    have e : ∑ k ∈ Finset.range (d + 1), (if m < k then ladder f σ k - ladder f σ (k + 1) else 0) = ∑ k ∈ Finset.Ico (m + 1) (d + 1), (ladder f σ k - ladder f σ (k + 1)) := by
      rw [← Finset.sum_filter]
      refine Finset.sum_congr ?_ fun _ _ => rfl
      ext k; simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]; omega
    rw [e, Finset.sum_Ico_eq_sum_range]
    have t := Finset.sum_range_sub' (fun k => ladder f σ (m + 1 + k)) (d + 1 - (m + 1))
    have e2 : m + 1 + (d + 1 - (m + 1)) = d + 1 := by omega
    simp only [add_zero, e2, last, sub_zero] at t
    have e3 : ladder f σ (m + 1) = f i := by
      simp only [ladder, hmd, dite_true]
      congr 1; exact (Equiv.eq_symm_apply σ).1 (Fin.ext rfl)
    rw [e3] at t
    exact t
  · have t := Finset.sum_range_sub' (fun k => ladder f σ k) (d + 1)
    rw [last, sub_zero] at t; exact t

/-- An order that sorts the coordinates downwards. -/
lemma exists_sorted (f : Fin d → ℝ) : ∃ σ : Equiv.Perm (Fin d), Antitone (f ∘ σ) := by
  refine ⟨Tuple.sort (fun i => -f i), fun a b hab => ?_⟩
  have := Tuple.monotone_sort (fun i => -f i) hab
  simpa using this

/-- One in which a coordinate that is 0 comes last. -/
lemma exists_sorted_last {f : Fin d → ℝ} (h0 : ∀ i, 0 ≤ f i) {i : Fin d} (hi : f i = 0) :
    ∃ σ : Equiv.Perm (Fin d), Antitone (f ∘ σ) ∧ (σ.symm i : ℕ) + 1 = d := by
  obtain ⟨σ, hσ⟩ := exists_sorted f
  have hd : 0 < d := i.pos
  let e : Fin d := ⟨d - 1, by omega⟩
  have le_e : ∀ a : Fin d, a ≤ e := fun a => Fin.mk_le_mk.2 (by have := a.2; omega)
  have fe : f (σ e) = 0 := le_antisymm (by have := hσ (le_e (σ.symm i)); simpa [hi] using this) (h0 _)
  let τ : Equiv.Perm (Fin d) := (Equiv.swap (σ.symm i) e).trans σ
  have same : f ∘ τ = f ∘ σ := by
    funext a
    show f (σ (Equiv.swap (σ.symm i) e a)) = f (σ a)
    by_cases h1 : a = σ.symm i
    · rw [h1, Equiv.swap_apply_left, fe, Equiv.apply_symm_apply, hi]
    · by_cases h2 : a = e
      · rw [h2, Equiv.swap_apply_right, fe, Equiv.apply_symm_apply, hi]
      · rw [Equiv.swap_apply_of_ne_of_ne h1 h2]
  refine ⟨τ, by rw [same]; exact hσ, ?_⟩
  have : τ.symm i = e := by
    rw [Equiv.symm_apply_eq]; show i = σ (Equiv.swap (σ.symm i) e e)
    rw [Equiv.swap_apply_right, Equiv.apply_symm_apply]
  rw [this]; show d - 1 + 1 = d; omega

/-- The half-space `b ≥ 0`, in the box's coordinates. -/
def Half (fl : Option (Fin d)) : Set (Fin d → ℝ) := {y | ∀ i, fl = some i → 0 ≤ y i}

/-- `o` is inside the floor; or, where `b` is held, inside the box. -/
def InFloor (fl : Option (Fin d)) (o : Fin d → ℝ) : Prop := ∀ i, (fl = some i → o i = 0) ∧ (fl ≠ some i → 0 < o i) ∧ o i < 1

/-- The way from `o` to a point outside the box leaves the box through a side that is not the floor. -/
lemma leaves {fl : Option (Fin d)} {o y : Fin d → ℝ} (ho : InFloor fl o) (hy : y ∈ Half fl) (hout : ¬∀ i, 0 ≤ y i ∧ y i ≤ 1) :
    ∃ s : ℝ, 0 < s ∧ s ≤ 1 ∧ (∀ i, 0 ≤ (o + s • (y - o)) i ∧ (o + s • (y - o)) i ≤ 1) ∧
      ∃ i, (o + s • (y - o)) i = 1 ∨ (fl ≠ some i ∧ (o + s • (y - o)) i = 0) := by
  set p : ℝ → Fin d → ℝ := fun s => o + s • (y - o) with hp
  have cp : Continuous p := by fun_prop
  -- where no such side is met there is room to go on
  have on : ∀ s, 0 ≤ s → (∀ i, p s i < 1 ∧ (fl ≠ some i → 0 < p s i)) → ∀ᶠ u in 𝓝 s, 0 ≤ u → ∀ i, 0 ≤ p u i ∧ p u i ≤ 1 := fun s _ h => by
    have k : ∀ i, ∀ᶠ u in 𝓝 s, 0 ≤ u → 0 ≤ p u i ∧ p u i ≤ 1 := fun i => by
      have ci : Continuous fun u => p u i := (continuous_apply i).comp cp
      have a := ci.continuousAt.eventually (gt_mem_nhds (h i).1)
      by_cases hf : fl = some i
      · filter_upwards [a] with u hu h0
        refine ⟨?_, le_of_lt hu⟩
        have : p u i = u * y i := by simp [hp, ((ho i).1 hf)]
        rw [this]; exact mul_nonneg h0 (hy i hf)
      · filter_upwards [a, ci.continuousAt.eventually (lt_mem_nhds ((h i).2 hf))] with u hu hu' _ using ⟨le_of_lt hu', le_of_lt hu⟩
    filter_upwards [eventually_all.2 k] with u hu h0 i using hu i h0
  let S : Set ℝ := {s | s ∈ Icc (0 : ℝ) 1 ∧ ∀ i, 0 ≤ p s i ∧ p s i ≤ 1}
  have hS : IsCompact S := by
    refine isCompact_Icc.of_isClosed_subset ?_ fun s hs => hs.1
    show IsClosed (Icc (0 : ℝ) 1 ∩ {s | ∀ i, 0 ≤ p s i ∧ p s i ≤ 1})
    refine IsClosed.inter isClosed_Icc ?_
    have : {s | ∀ i, 0 ≤ p s i ∧ p s i ≤ 1} = p ⁻¹' (Set.univ.pi fun _ => Icc 0 1) := by ext s; simp only [mem_preimage, Set.mem_univ_pi, mem_Icc, mem_ofPred_eq]
    have cl : IsClosed (Set.univ.pi fun _ : Fin d => Icc (0 : ℝ) 1) := isClosed_set_pi fun _ _ => isClosed_Icc
    show IsClosed {s | ∀ i, 0 ≤ p s i ∧ p s i ≤ 1}
    rw [this]; exact cl.preimage cp
  have p0 : p 0 = o := by simp [hp]
  have start : ∀ i, p 0 i < 1 ∧ (fl ≠ some i → 0 < p 0 i) := fun i => by rw [p0]; exact ⟨(ho i).2.2, (ho i).2.1⟩
  have more : ∀ s, 0 ≤ s → s < 1 → (∀ i, p s i < 1 ∧ (fl ≠ some i → 0 < p s i)) → ∃ u ∈ S, s < u := fun s h0 h1 h => by
    obtain ⟨e, he, hball⟩ := Metric.eventually_nhds_iff.1 (on s h0 h)
    refine ⟨s + min (e / 2) (1 - s), ⟨⟨by have := le_min (half_pos he).le (sub_pos.2 h1).le; linarith, by linarith [min_le_right (e / 2) (1 - s)]⟩, ?_⟩, ?_⟩
    · have m0 : 0 ≤ min (e / 2) (1 - s) := le_min (half_pos he).le (sub_pos.2 h1).le
      refine hball ?_ (by linarith)
      rw [Real.dist_eq, add_sub_cancel_left, abs_of_nonneg m0]
      exact (min_le_left _ _).trans_lt (half_lt_self he)
    · have : 0 < min (e / 2) (1 - s) := lt_min (half_pos he) (sub_pos.2 h1)
      linarith
  obtain ⟨u0, hu0, hu0'⟩ := more 0 le_rfl one_pos start
  obtain ⟨s, hs, hmax⟩ := hS.exists_isGreatest ⟨u0, hu0⟩
  have s0 : 0 < s := hu0'.trans_le (hmax hu0)
  have s1 : s < 1 := lt_of_le_of_ne hs.1.2 fun e => hout (by have := hs.2; rw [e] at this; simpa [hp] using this)
  refine ⟨s, s0, s1.le, hs.2, ?_⟩
  by_contra hno
  push Not at hno
  obtain ⟨u, hu, hlt⟩ := more s s0.le s1 fun i => ⟨lt_of_le_of_ne (hs.2 i).2 (hno i).1, fun hf => lt_of_le_of_ne (hs.2 i).1 (Ne.symm ((hno i).2 hf))⟩
  exact absurd (hmax hu) (not_le.2 hlt)

/-- The point of the box is in the simplex of an order that sorts it. -/
lemma mem_orderCell {f : Fin d → ℝ} (h0 : ∀ i, 0 ≤ f i) (h1 : ∀ i, f i ≤ 1) {σ : Equiv.Perm (Fin d)} (hσ : Antitone (f ∘ σ)) : f ∈ (orderCell σ).set := by
  obtain ⟨a, b⟩ := ladder_sum f σ
  refine ⟨fun k => ladder f σ k - ladder f σ (k + 1), fun k => k.elim0, ⟨fun k => ?_, fun k => k.elim0, ?_⟩, ?_⟩
  · exact ladder_steps h0 h1 hσ k (Nat.lt_succ_iff.1 k.2)
  · rw [Finset.sum_range] at b; exact b
  · rw [Finset.sum_range] at a
    show f = ∑ k : Fin (d + 1), (ladder f σ k - ladder f σ (k + 1)) • corner σ k + ∑ k : Fin 0, _
    rw [a]; simp

/-- **Theorem 2** of truncated_regressions.rst, in the box's own coordinates: a point of the half-space is in the simplex of some order, or in one of the `d` cells of a side
that is not the floor. -/
theorem cells_cover_box {fl : Option (Fin d)} {o : Fin d → ℝ} (ho : InFloor fl o) {y : Fin d → ℝ} (hy : y ∈ Half fl) :
    (∃ σ, y ∈ (orderCell σ).set) ∨
      ∃ (σ : Equiv.Perm (Fin d)) (first : Bool), (first = false → ∀ i, (σ.symm i : ℕ) + 1 = d → fl ≠ some i) ∧ ∃ i < d, y ∈ (fan (side σ first) o d i).set := by
  by_cases hin : ∀ i, 0 ≤ y i ∧ y i ≤ 1
  · obtain ⟨σ, hσ⟩ := exists_sorted y
    exact Or.inl ⟨σ, mem_orderCell (fun i => (hin i).1) (fun i => (hin i).2) hσ⟩
  right
  obtain ⟨s, s0, s1, box, i, hi⟩ := leaves ho hy hin
  set f := o + s • (y - o) with hf
  have ey : y = o + s⁻¹ • (f - o) := by
    have : s⁻¹ • s • (y - o) = y - o := by rw [smul_smul, inv_mul_cancel₀ s0.ne', one_smul]
    rw [hf, add_sub_cancel_left, this]; abel
  have t1 : 1 ≤ s⁻¹ := (one_le_inv₀ s0).2 s1
  -- from the weights on a side to the cells beyond it
  have go : ∀ (σ : Equiv.Perm (Fin d)) (first : Bool) (a : ℕ → ℝ), (∀ j < d, 0 ≤ a j) → ∑ j ∈ Finset.range d, a j = 1 →
      ∑ j ∈ Finset.range d, a j • side σ first j = f → ∃ i < d, y ∈ (fan (side σ first) o d i).set := fun σ first a ha one sum => by
    obtain ⟨i, hi, h⟩ := fan_covers (u := side σ first) (o := o) (d := d) (a := fun j => s⁻¹ * a j) (fun j hj => mul_nonneg (inv_pos.2 s0).le (ha j hj))
      (by rw [← Finset.mul_sum, one, mul_one]; exact t1)
    refine ⟨i, hi, ?_⟩
    have e : o + ∑ j ∈ Finset.range d, (s⁻¹ * a j) • (side σ first j - o) = y := by
      rw [ey]
      congr 1
      simp only [mul_smul, ← Finset.smul_sum, smul_sub, Finset.sum_sub_distrib, sum, ← Finset.sum_smul, one, one_smul]
    rw [e] at h; exact h
  rcases hi with hi | ⟨hfl, hi⟩
  · -- a coordinate is 1: the first corner is not needed
    obtain ⟨σ, hσ⟩ := exists_sorted f
    obtain ⟨sum, one⟩ := ladder_sum f σ
    have top : ladder f σ 0 - ladder f σ (0 + 1) = 0 := by
      have hd : 0 < d := i.pos
      have a := hσ (Fin.mk_le_mk.2 (Nat.zero_le _) : (⟨0, hd⟩ : Fin d) ≤ σ.symm i)
      have e : f (σ (σ.symm i)) = 1 := by rw [Equiv.apply_symm_apply, hi]
      have a : f (σ (σ.symm i)) ≤ f (σ ⟨0, hd⟩) := a
      rw [e] at a
      simp only [ladder, hd, dite_true]
      linarith [(box (σ ⟨0, hd⟩)).2]
    rw [Finset.sum_range_succ', top] at one sum
    rw [zero_smul, add_zero] at sum
    rw [add_zero] at one
    refine ⟨σ, true, fun h => by simp at h, go σ true (fun j => ladder f σ (j + 1) - ladder f σ (j + 1 + 1)) (fun j hj => ?_) one ?_⟩
    · exact ladder_steps (fun i => (box i).1) (fun i => (box i).2) hσ (j + 1) hj
    · simpa [side] using sum
  · -- a coordinate that is not `b` is 0: it comes last, and the last corner is not needed
    obtain ⟨σ, hσ, hlast⟩ := exists_sorted_last (fun i => (box i).1) hi
    obtain ⟨sum, one⟩ := ladder_sum f σ
    have hd : 0 < d := i.pos
    have bot : ladder f σ d - ladder f σ (d + 1) = 0 := by
      obtain ⟨e, rfl⟩ : ∃ e, d = e + 1 := ⟨d - 1, by omega⟩
      have ei : σ ⟨e, Nat.lt_succ_self e⟩ = i := by
        rw [← Equiv.eq_symm_apply]; exact Fin.ext (by simpa using (Nat.succ_injective hlast).symm)
      simp only [ladder, Nat.lt_succ_self, lt_irrefl, dite_true, dite_false, sub_zero]
      rw [ei, hi]
    rw [Finset.sum_range_succ, bot] at one sum
    rw [zero_smul, add_zero] at sum
    rw [add_zero] at one
    refine ⟨σ, false, fun _ k hk hk' => ?_, go σ false (fun j => ladder f σ j - ladder f σ (j + 1)) (fun j hj => ?_) one ?_⟩
    · have : k = i := σ.symm.injective (Fin.ext (by omega))
      exact hfl (by rw [← this]; exact hk')
    · exact ladder_steps (fun i => (box i).1) (fun i => (box i).2) hσ j hj.le
    · simpa [side] using sum

/-- **Theorem 2** of truncated_regressions.rst. Let `y ↦ q + L y` be one-to-one onto the parameters, with `b = 0` at `y_fl = 0` and `b` growing with `y_fl`, as it is for a box with one side on
`b = 0`. Then every `θ` with `b ≥ 0` is in the picture of the simplex of some order, or of one of the `d` cells beyond a side that is not the floor. -/
theorem cells_cover {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (b : E →L[ℝ] ℝ) (q : E) (L : (Fin d → ℝ) ≃ₗ[ℝ] E) {i0 : Fin d} {h : ℝ} (hh : 0 < h)
    (hb : ∀ y, b (q + L y) = h * y i0) {o : Fin d → ℝ} (ho : InFloor (some i0) o) {θ : E} (hθ : 0 ≤ b θ) :
    (∃ σ, θ ∈ ((orderCell σ).map q L.toLinearMap).set) ∨
      ∃ (σ : Equiv.Perm (Fin d)) (first : Bool), (first = false → (σ.symm i0 : ℕ) + 1 ≠ d) ∧ ∃ i < d, θ ∈ ((fan (side σ first) o d i).map q L.toLinearMap).set := by
  have back : ∀ (c : Cell (Fin d → ℝ)), L.symm (θ - q) ∈ c.set → θ ∈ (c.map q L.toLinearMap).set := fun c hc => by
    obtain ⟨w, w', hw, e⟩ := hc
    refine ⟨w, w', ⟨hw.pos, hw.pos', hw.one⟩, ?_⟩
    have a := c.map_at q L.toLinearMap w' hw.one
    refine Eq.trans ?_ a.symm
    have e' : L.symm (θ - q) = ∑ j, w j • c.P j + ∑ k, w' k • c.D k := e
    rw [← e']; simp
  have hy : L.symm (θ - q) ∈ Half (some i0) := by
    intro i hi
    obtain rfl : i0 = i := Option.some.inj hi
    have := hb (L.symm (θ - q))
    rw [LinearEquiv.apply_symm_apply, add_sub_cancel] at this
    rw [this] at hθ; exact nonneg_of_mul_nonneg_right hθ hh
  rcases cells_cover_box ho hy with ⟨σ, hσ⟩ | ⟨σ, first, h1, i, hi, h2⟩
  · exact Or.inl ⟨σ, back _ hσ⟩
  · exact Or.inr ⟨σ, first, fun hf hlast => h1 hf i0 hlast rfl, i, hi, back _ h2⟩

/-- **Theorem 2** with `b` held: the same box without a floor, `o` inside it, and all its sides. -/
theorem cells_cover_held {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (q : E) (L : (Fin d → ℝ) ≃ₗ[ℝ] E) {o : Fin d → ℝ} (ho : ∀ i, 0 < o i ∧ o i < 1) (θ : E) :
    (∃ σ, θ ∈ ((orderCell σ).map q L.toLinearMap).set) ∨
      ∃ (σ : Equiv.Perm (Fin d)) (first : Bool), ∃ i < d, θ ∈ ((fan (side σ first) o d i).map q L.toLinearMap).set := by
  have back : ∀ (c : Cell (Fin d → ℝ)), L.symm (θ - q) ∈ c.set → θ ∈ (c.map q L.toLinearMap).set := fun c hc => by
    obtain ⟨w, w', hw, e⟩ := hc
    refine ⟨w, w', ⟨hw.pos, hw.pos', hw.one⟩, ?_⟩
    have a := c.map_at q L.toLinearMap w' hw.one
    refine Eq.trans ?_ a.symm
    have e' : L.symm (θ - q) = ∑ j, w j • c.P j + ∑ k, w' k • c.D k := e
    rw [← e']; simp
  rcases cells_cover_box (fl := none) (o := o) (fun i => ⟨fun h => by simp at h, fun _ => (ho i).1, (ho i).2⟩) (y := L.symm (θ - q)) (fun i hi => by simp at hi) with ⟨σ, hσ⟩ | ⟨σ, first, -, i, hi, h2⟩
  · exact Or.inl ⟨σ, back _ hσ⟩
  · exact Or.inr ⟨σ, first, i, hi, back _ h2⟩

/-! ## Cuts -/

section cuts
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The cell with another point in the place of one. -/
def Cell.point (c : Cell E) (j : Fin c.J) (M : E) : Cell E := ⟨c.J, c.K, Function.update c.P j M, c.D⟩

/-- The cell with another direction in the place of one. -/
def Cell.way (c : Cell E) (k : Fin c.K) (M : E) : Cell E := ⟨c.J, c.K, c.P, Function.update c.D k M⟩

lemma sum_update {n : ℕ} (v : Fin n → E) (j : Fin n) (M : E) (w : Fin n → ℝ) : ∑ i, w i • Function.update v j M i = ∑ i, w i • v i + w j • (M - v j) := by
  have : ∀ i, w i • Function.update v j M i = w i • v i + (if i = j then w j • (M - v j) else 0) := fun i => by
    by_cases h : i = j
    · subst h; simp [smul_sub]
    · simp [h]
  simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

lemma sum_shift {X : Type*} [AddCommGroup X] [Module ℝ X] {n : ℕ} (v : Fin n → X) (j : Fin n) (w : Fin n → ℝ) (a : ℝ) :
    ∑ i, (Function.update w j a) i • v i = ∑ i, w i • v i + (a - w j) • v j := by
  have : ∀ i, (Function.update w j a) i • v i = w i • v i + (if i = j then (a - w j) • v j else 0) := fun i => by
    by_cases h : i = j
    · subst h; simp [sub_smul]
    · simp [h]
  simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

lemma half_sum {X : Type*} [AddCommGroup X] [Module ℝ X] {n : ℕ} (w : Fin n → ℝ) {i j : Fin n} (hij : i ≠ j) (v : Fin n → X) :
    ∑ k, (Function.update (Function.update w i (w i - w j)) j (2 * w j)) k • v k = ∑ k, w k • v k + (w j • v j - w j • v i) := by
  rw [sum_shift, sum_shift]
  have : Function.update w i (w i - w j) j = w j := by simp [hij.symm]
  rw [this]; module

/-- **Theorem 2**, a cut between two points, at their middle. -/
theorem cut_points (c : Cell E) {i j : Fin c.J} (hij : i ≠ j) :
    c.set ⊆ (c.point i ((1 / 2 : ℝ) • (c.P i + c.P j))).set ∪ (c.point j ((1 / 2 : ℝ) • (c.P i + c.P j))).set := by
  -- the half in which the weight of `i` is no less than that of `j`
  have half : ∀ i j : Fin c.J, i ≠ j → ∀ w w', Weights c w w' → w j ≤ w i → c.at w w' ∈ (c.point j ((1 / 2 : ℝ) • (c.P i + c.P j))).set := fun i j hij w w' hw h => by
    let u := Function.update (Function.update w i (w i - w j)) j (2 * w j)
    have uj : u j = 2 * w j := by simp [u]
    have ui : u i = w i - w j := by simp [u, hij]
    have other : ∀ k, k ≠ i → k ≠ j → u k = w k := fun k h1 h2 => by simp [u, h1, h2]
    refine ⟨u, w', ⟨fun k => ?_, hw.pos', ?_⟩, ?_⟩
    · by_cases h1 : k = j
      · rw [h1, uj]; have := hw.pos j; linarith
      · by_cases h2 : k = i
        · rw [h2, ui]; linarith
        · rw [other k h2 h1]; exact hw.pos k
    · have := half_sum w hij (fun _ => (1 : ℝ))
      simp only [smul_eq_mul, mul_one, sub_self, add_zero] at this
      exact this.trans hw.one
    · show ∑ k, w k • c.P k + ∑ k, w' k • c.D k = ∑ k, u k • Function.update c.P j _ k + ∑ k, w' k • c.D k
      rw [sum_update, half_sum w hij c.P, uj]; module
  rintro _ ⟨w, w', hw, rfl⟩
  rcases le_total (w j) (w i) with h | h
  · exact Or.inr (half i j hij w w' hw h)
  · have := half j i hij.symm w w' hw h
    rw [add_comm (c.P j)] at this; exact Or.inl this

/-- **Theorem 2**, a cut between two directions, at `p D₁ + q D₂` with `p, q > 0`. -/
theorem cut_ways (c : Cell E) {i j : Fin c.K} (hij : i ≠ j) {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    c.set ⊆ (c.way i (p • c.D i + q • c.D j)).set ∪ (c.way j (p • c.D i + q • c.D j)).set := by
  have half : ∀ i j : Fin c.K, i ≠ j → ∀ p q : ℝ, 0 < p → 0 < q → ∀ w w', Weights c w w' → w' j / q ≤ w' i / p → c.at w w' ∈ (c.way j (p • c.D i + q • c.D j)).set :=
    fun i j hij p q hp hq w w' hw h => by
    set r := w' j / q with hr
    have r0 : 0 ≤ r := div_nonneg (hw.pos' j) hq.le
    have rq : r * q = w' j := by rw [hr]; field_simp
    rw [le_div_iff₀ hp] at h
    let u := Function.update (Function.update w' i (w' i - r * p)) j r
    have uj : u j = r := by simp [u]
    have ui : u i = w' i - r * p := by simp [u, hij]
    have other : ∀ k, k ≠ i → k ≠ j → u k = w' k := fun k h1 h2 => by simp [u, h1, h2]
    refine ⟨w, u, ⟨hw.pos, fun k => ?_, hw.one⟩, ?_⟩
    · by_cases h1 : k = j
      · rw [h1, uj]; exact r0
      · by_cases h2 : k = i
        · rw [h2, ui]; linarith
        · rw [other k h2 h1]; exact hw.pos' k
    · show ∑ k, w k • c.P k + ∑ k, w' k • c.D k = ∑ k, w k • c.P k + ∑ k, u k • Function.update c.D j _ k
      rw [sum_update, uj]
      simp only [u]
      rw [sum_shift, sum_shift]
      have : Function.update w' i (w' i - r * p) j = w' j := by simp [hij.symm]
      rw [this, ← rq]; module
  rintro _ ⟨w, w', hw, rfl⟩
  rcases le_total (w' j / q) (w' i / p) with h | h
  · exact Or.inr (half i j hij p q hp hq w w' hw h)
  · have := half j i hij.symm q p hq hp w w' hw h
    rw [add_comm (q • c.D j)] at this; exact Or.inl this

/-- The cell with one direction less and one point more. -/
def Cell.swap {J K : ℕ} (P : Fin J → E) (D : Fin (K + 1) → E) (k : Fin (K + 1)) (M : E) : Cell E := ⟨J + 1, K, Fin.cons M P, fun i => D (k.succAbove i)⟩

/-- **Theorem 2**, a cut between a point `P` and a direction `D`, at `P + g D` with `g > 0`: the new point is put in the place of the direction, or of the point. -/
theorem cut_point_way {J K : ℕ} (P : Fin J → E) (D : Fin (K + 1) → E) (j : Fin J) (k : Fin (K + 1)) {g : ℝ} (hg : 0 < g) :
    (⟨J, K + 1, P, D⟩ : Cell E).set ⊆ (Cell.swap P D k (P j + g • D k)).set ∪ ((⟨J, K + 1, P, D⟩ : Cell E).point j (P j + g • D k)).set := by
  rintro _ ⟨w, w', hw, rfl⟩
  have w0 : ∀ i : Fin J, 0 ≤ w i := hw.pos
  have w0' : ∀ i : Fin (K + 1), 0 ≤ w' i := hw.pos'
  have one : ∑ i : Fin J, w i = 1 := hw.one
  show ∑ i : Fin J, w i • P i + ∑ i : Fin (K + 1), w' i • D i ∈ _
  rcases le_total (w' k) (g * w j) with h | h
  · left
    set r := w' k / g with hr
    have r0 : 0 ≤ r := div_nonneg (w0' k) hg.le
    have rg : r * g = w' k := by rw [hr]; field_simp
    have rj : r ≤ w j := by rw [hr, div_le_iff₀ hg]; linarith
    refine ⟨Fin.cons r (Function.update w j (w j - r)), fun i => w' (k.succAbove i), ⟨fun i => ?_, fun i => w0' _, ?_⟩, ?_⟩
    · refine Fin.cases ?_ (fun i => ?_) i
      · exact r0
      · show 0 ≤ Function.update w j (w j - r) i
        by_cases hi : i = j
        · rw [hi]; simp [rj]
        · simp [hi, w0 i]
    · show ∑ i : Fin (J + 1), (Fin.cons r (Function.update w j (w j - r)) : Fin (J + 1) → ℝ) i = 1
      rw [Fin.sum_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ]
      have := sum_shift (fun _ : Fin J => (1 : ℝ)) j w (w j - r)
      simp only [smul_eq_mul, mul_one] at this
      rw [this, one]; ring
    · show _ = ∑ i : Fin (J + 1), (Fin.cons r (Function.update w j (w j - r)) : Fin (J + 1) → ℝ) i • (Fin.cons (P j + g • D k) P : Fin (J + 1) → E) i +
        ∑ i : Fin K, w' (k.succAbove i) • D (k.succAbove i)
      rw [Fin.sum_univ_succAbove (fun i => w' i • D i) k, Fin.sum_univ_succ]
      simp only [Fin.cons_zero, Fin.cons_succ]
      rw [sum_shift, ← rg]; module
  · right
    refine ⟨w, Function.update w' k (w' k - g * w j), ⟨w0, fun (i : Fin (K + 1)) => ?_, one⟩, ?_⟩
    · show 0 ≤ Function.update w' k (w' k - g * w j) i
      by_cases hi : i = k
      · rw [hi]; simp [h]
      · rw [Function.update_of_ne hi]; exact w0' i
    · show _ = ∑ i : Fin J, w i • Function.update P j (P j + g • D k) i + ∑ i : Fin (K + 1), (Function.update w' k (w' k - g * w j)) i • D i
      rw [sum_update, sum_shift]; module

end cuts

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.cells_cover
#print axioms Surpyval.TruncatedRegressions.cells_cover_held
#print axioms Surpyval.TruncatedRegressions.cut_points
#print axioms Surpyval.TruncatedRegressions.cut_ways
#print axioms Surpyval.TruncatedRegressions.cut_point_way
