import SurpyvalProofs.GeneralProverDivision

/-!
# Proof by boxes: ceilings for a box, and the box round a peak

Theorems 2, 3 and 6 of `docs/proofs/general_prover.rst`. `Twice f g H X` says that on `X` the function `f` has the slopes `g` and these the slopes `H`, along every straight line in `X`: what Lemma 5 (a) shows where the ranges of the second derivatives are bounded.

* `slope_ceiling`, `bend_ceiling` (Theorem 2, the second and the third ceiling), `largest_bend`: how its `m` is found.
* `Peak`: what Theorem 3 asks of the peak's box. Some parameters can be held at an end of the parameter space.
* `peak_gap` (a), `peak_one` (b), `peak_near`, `peak_local`, `peak_only_local` (c). Theorem 6 is these.
-/

open Set Filter Topology Matrix

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- `f` has the slopes `g` and the second slopes `H` along the straight lines in `X`. -/
structure Twice (f : (ι → ℝ) → ℝ) (g : (ι → ℝ) → ι → ℝ) (H : (ι → ℝ) → Matrix ι ι ℝ) (X : Set (ι → ℝ)) : Prop where
  conv : Convex ℝ X
  d1 : ∀ x ∈ X, ∀ y ∈ X, ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t : ℝ => f (x + t • (y - x))) (g (x + t • (y - x)) ⬝ᵥ (y - x)) (Icc 0 1) t
  d2 : ∀ x ∈ X, ∀ y ∈ X, ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t : ℝ => g (x + t • (y - x)) ⬝ᵥ (y - x)) ((y - x) ⬝ᵥ H (x + t • (y - x)) *ᵥ (y - x)) (Icc 0 1) t

variable {f : (ι → ℝ) → ℝ} {g : (ι → ℝ) → ι → ℝ} {H : (ι → ℝ) → Matrix ι ι ℝ} {X : Set (ι → ℝ)}

omit [Fintype ι] [DecidableEq ι] in
lemma on_way (hX : Convex ℝ X) {x y : ι → ℝ} (hx : x ∈ X) (hy : y ∈ X) {t : ℝ} (ht : t ∈ Icc (0:ℝ) 1) : x + t • (y - x) ∈ X := by
  have : x + t • (y - x) = (1 - t) • x + t • y := by module
  rw [this]; exact hX hx hy (sub_nonneg.mpr ht.2) ht.1 (by ring)

omit [DecidableEq ι] in
/-- Taylor's step: if the second slope along the way is at most `m`, so much can `f` gain. -/
lemma Twice.up (T : Twice f g H X) {x y : ι → ℝ} (hx : x ∈ X) (hy : y ∈ X) {m : ℝ} (hm : ∀ z ∈ X, (y - x) ⬝ᵥ H z *ᵥ (y - x) ≤ m) : ∀ t ∈ Icc (0:ℝ) 1, f (x + t • (y - x)) ≤ f x + t * (g x ⬝ᵥ (y - x)) + m * t ^ 2 / 2 := by
  set φ : ℝ → ℝ := fun t => f (x + t • (y - x)) with hφ
  set ψ : ℝ → ℝ := fun t => g (x + t • (y - x)) ⬝ᵥ (y - x) with hψ
  have z0 : x + (0:ℝ) • (y - x) = x := by simp
  have slope : ∀ t ∈ Icc (0:ℝ) 1, ψ t ≤ ψ 0 + m * t := fun t ht => by
    have anti : AntitoneOn (fun t => ψ t - m * t) (Icc 0 1) := by
      have d : ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t => ψ t - m * t) ((y - x) ⬝ᵥ H (x + t • (y - x)) *ᵥ (y - x) - m) (Icc 0 1) t := fun t ht => by
        refine ((T.d2 x hx y hy t ht).sub ((hasDerivWithinAt_id t _).const_mul m)).congr_deriv ?_; ring
      refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 1) (fun t ht => (d t ht).continuousWithinAt) (fun t ht => (d t (interior_subset ht)).mono interior_subset) fun t ht => ?_
      linarith [hm _ (on_way T.conv hx hy (interior_subset ht))]
    have := anti (left_mem_Icc.mpr zero_le_one) ht ht.1
    simp only [mul_zero, sub_zero] at this; linarith
  intro t ht
  have anti : AntitoneOn (fun t => φ t - t * ψ 0 - m * t ^ 2 / 2) (Icc 0 1) := by
    have d : ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t => φ t - t * ψ 0 - m * t ^ 2 / 2) (ψ t - ψ 0 - m * t) (Icc 0 1) t := fun t ht => by
      refine (((T.d1 x hx y hy t ht).sub ((hasDerivWithinAt_id t _).mul_const (ψ 0))).sub ((((hasDerivWithinAt_id t _).pow 2).const_mul m).div_const 2)).congr_deriv ?_
      simp only [id]; ring
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 1) (fun t ht => (d t ht).continuousWithinAt) (fun t ht => (d t (interior_subset ht)).mono interior_subset) fun t ht => ?_
    linarith [slope t (interior_subset ht)]
  have k := anti (left_mem_Icc.mpr zero_le_one) ht ht.1
  have p0 : ψ 0 = g x ⬝ᵥ (y - x) := by simp only [hψ, z0]
  have q0 : φ 0 = f x := by simp only [hφ, z0]
  simp only [q0, p0, zero_mul, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div] at k
  linarith

/-! ## Theorem 2 -/

omit [DecidableEq ι] in
/-- **Theorem 2, the second ceiling**: from the centre `c`, with half widths `r` and the slopes in the parameter `i` at most `D i` in size. -/
theorem slope_ceiling (hX : Convex ℝ X) (d1 : ∀ x ∈ X, ∀ y ∈ X, ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t : ℝ => f (x + t • (y - x))) (g (x + t • (y - x)) ⬝ᵥ (y - x)) (Icc 0 1) t)
    {c r D : ι → ℝ} (hc : c ∈ X) (hr : ∀ x ∈ X, ∀ i, |x i - c i| ≤ r i) (hD : ∀ x ∈ X, ∀ i, |g x i| ≤ D i) {x : ι → ℝ} (hx : x ∈ X) : f x ≤ f c + ∑ i, r i * D i := by
  have anti : AntitoneOn (fun t : ℝ => f (c + t • (x - c)) - t * ∑ i, r i * D i) (Icc 0 1) := by
    have d : ∀ t ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun t : ℝ => f (c + t • (x - c)) - t * ∑ i, r i * D i) (g (c + t • (x - c)) ⬝ᵥ (x - c) - ∑ i, r i * D i) (Icc 0 1) t := fun t ht => by
      refine ((d1 c hc x hx t ht).sub ((hasDerivWithinAt_id t _).mul_const (∑ i, r i * D i))).congr_deriv ?_; ring
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 1) (fun t ht => (d t ht).continuousWithinAt) (fun t ht => (d t (interior_subset ht)).mono interior_subset) fun t ht => ?_
    rw [sub_nonpos]
    refine Finset.sum_le_sum fun i _ => ?_
    have h1 := hD _ (on_way hX hc hx (interior_subset ht)) i
    have h2 := hr x hx i
    calc g (c + t • (x - c)) i * (x - c) i ≤ |g (c + t • (x - c)) i * (x - c) i| := le_abs_self _
      _ = |x i - c i| * |g (c + t • (x - c)) i| := by rw [abs_mul, mul_comm]; rfl
      _ ≤ r i * D i := mul_le_mul h2 h1 (abs_nonneg _) ((abs_nonneg _).trans h2)
  have k := anti (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only [one_smul, add_sub_cancel, one_mul, zero_smul, add_zero, zero_mul, sub_zero] at k
  linarith

/-- A convex parabola is highest at an end. -/
lemma ends_highest {a b s t h : ℝ} (hb : 0 ≤ b) (h1 : -s ≤ h) (h2 : h ≤ t) : a * h + b * h ^ 2 ≤ max (t * a + b * t ^ 2) (-s * a + b * s ^ 2) := by
  rcases le_total 0 (a + b * (t - s)) with k | k
  · refine le_max_of_le_left ?_
    have := mul_nonneg (sub_nonneg.mpr h2) k
    have := mul_nonneg hb (mul_nonneg (sub_nonneg.mpr h2) (show 0 ≤ h + s by linarith))
    nlinarith
  · refine le_max_of_le_right ?_
    have := mul_nonneg (show 0 ≤ h + s by linarith) (neg_nonneg.mpr k)
    have := mul_nonneg hb (mul_nonneg (sub_nonneg.mpr h2) (show 0 ≤ h + s by linarith))
    nlinarith

omit [DecidableEq ι] in
/-- **Theorem 2, the third ceiling**: from any point `p` of the box, which reaches from `p i - s i` to `p i + t i`, with any `r i > 0` and any `m ≥ 0` for which no second slope, in units of `r`, is more than `m`. -/
theorem bend_ceiling (T : Twice f g H X) {p s t r : ι → ℝ} (hp : p ∈ X) (hst : ∀ x ∈ X, ∀ i, -s i ≤ x i - p i ∧ x i - p i ≤ t i) (r0 : ∀ i, 0 < r i) {m : ℝ} (m0 : 0 ≤ m)
    (hm : ∀ z ∈ X, ∀ v : ι → ℝ, ∑ i, ∑ j, v i * r i * H z i j * r j * v j ≤ m * ∑ i, v i ^ 2) {x : ι → ℝ} (hx : x ∈ X) :
    f x ≤ f p + ∑ i, max (t i * g p i + m * t i ^ 2 / (2 * r i ^ 2)) (-s i * g p i + m * s i ^ 2 / (2 * r i ^ 2)) := by
  have bend : ∀ z ∈ X, (x - p) ⬝ᵥ H z *ᵥ (x - p) ≤ m * ∑ i, ((x - p) i / r i) ^ 2 := fun z hz => by
    refine le_trans (le_of_eq ?_) (hm z hz fun i => (x - p) i / r i)
    simp only [dotProduct, mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have := (r0 i).ne'; have := (r0 j).ne'; field_simp
  have k := T.up hp hx bend 1 (right_mem_Icc.mpr zero_le_one)
  simp only [one_smul, add_sub_cancel, one_mul, one_pow, mul_one] at k
  refine k.trans ?_
  rw [add_assoc]
  refine add_le_add le_rfl ?_
  have e : g p ⬝ᵥ (x - p) + m * (∑ i, ((x - p) i / r i) ^ 2) / 2 = ∑ i, (g p i * (x i - p i) + m / (2 * r i ^ 2) * (x i - p i) ^ 2) := by
    rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_div]; congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (r0 i).ne'; simp only [Pi.sub_apply]; field_simp
  rw [e]
  refine Finset.sum_le_sum fun i _ => ?_
  have k := ends_highest (a := g p i) (b := m / (2 * r i ^ 2)) (div_nonneg m0 (by positivity)) (hst x hx i).1 (hst x hx i).2
  refine k.trans (le_of_eq ?_)
  congr 1 <;> ring

/-- **How** `m` **is found**: no eigenvalue of a symmetric matrix is more than the largest of the rows' sums, the diagonal entry plus the sizes of the others. -/
theorem largest_bend {T : Matrix ι ι ℝ} (sym : ∀ i j, T i j = T j i) {τ : ℝ} (h : ∀ i, T i i + ∑ j ∈ Finset.univ.erase i, |T i j| ≤ τ) (w : ι → ℝ) : w ⬝ᵥ T *ᵥ w ≤ τ * ∑ i, w i ^ 2 := by
  have e : w ⬝ᵥ T *ᵥ w = ∑ i, (T i i * w i ^ 2 + ∑ j ∈ Finset.univ.erase i, w i * T i j * w j) := by
    simp only [dotProduct, mulVec, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    congr 1
    · ring
    · exact Finset.sum_congr rfl fun j _ => by ring
  have term : ∀ i, ∑ j ∈ Finset.univ.erase i, w i * T i j * w j ≤ ∑ j ∈ Finset.univ.erase i, |T i j| * (w i ^ 2 + w j ^ 2) / 2 := fun i => Finset.sum_le_sum fun j _ => by
    have h1 : w i * T i j * w j ≤ |T i j| * |w i * w j| := by rw [← abs_mul]; exact (le_abs_self _).trans (le_of_eq (by ring_nf))
    have h2 : |w i * w j| ≤ (w i ^ 2 + w j ^ 2) / 2 := by rw [abs_le]; constructor <;> nlinarith [sq_nonneg (w i + w j), sq_nonneg (w i - w j)]
    have := mul_le_mul_of_nonneg_left h2 (abs_nonneg (T i j)); linarith
  have swap : ∑ i, ∑ j ∈ Finset.univ.erase i, |T i j| * w j ^ 2 = ∑ i, ∑ j ∈ Finset.univ.erase i, |T i j| * w i ^ 2 := by
    rw [Finset.sum_comm' (t' := Finset.univ) (s' := fun j => Finset.univ.erase j) (by intro x y; simp [ne_comm])]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [sym]
  rw [e]
  calc ∑ i, (T i i * w i ^ 2 + ∑ j ∈ Finset.univ.erase i, w i * T i j * w j) ≤ ∑ i, (T i i * w i ^ 2 + ∑ j ∈ Finset.univ.erase i, |T i j| * (w i ^ 2 + w j ^ 2) / 2) := Finset.sum_le_sum fun i _ => add_le_add le_rfl (term i)
    _ = ∑ i, (T i i * w i ^ 2 + (∑ j ∈ Finset.univ.erase i, |T i j| * w i ^ 2 + ∑ j ∈ Finset.univ.erase i, |T i j| * w j ^ 2) / 2) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.sum_add_distrib, Finset.sum_div]; congr 1
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ i, (T i i + ∑ j ∈ Finset.univ.erase i, |T i j|) * w i ^ 2 := by
        rw [Finset.sum_add_distrib, ← Finset.sum_div, Finset.sum_add_distrib, swap, ← Finset.sum_add_distrib, Finset.sum_div, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.sum_mul]; ring
    _ ≤ ∑ i, τ * w i ^ 2 := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (h i) (sq_nonneg _)
    _ = _ := by rw [Finset.mul_sum]

/-! ## Theorem 3 -/

/-- The points of the peak's box at which the held parameters are at their ends. -/
def face (lo hi e : ι → ℝ) (held : Finset ι) : Set (ι → ℝ) := {x | x ∈ box lo hi ∧ ∀ i ∈ held, x i = e i}

/-- **What Theorem 3 asks.** `L` is the log-likelihood, `fit` the fit, in the box from `lo` to `hi`; the parameters of `held` are held at the end `e` of the box, the others are free. On the face `L` is the real `f`, with slopes `g` and `H`. The columns of `S` are the directions in the free parameters, and there is one for each. -/
structure Peak {κ : Type*} [Fintype κ] (L : (ι → ℝ) → EReal) (lo hi fit e : ι → ℝ) (held : Finset ι) (f : (ι → ℝ) → ℝ) (g : (ι → ℝ) → ι → ℝ) (H : (ι → ℝ) → Matrix ι ι ℝ) (S : Matrix ι κ ℝ) (err γ : ℝ) : Prop where
  fitIn : fit ∈ face lo hi e held
  ends : ∀ i ∈ held, e i = lo i ∨ e i = hi i
  /-- towards the end at which a parameter is held `L` does not fall, and rises where it is above minus infinity (Lemma 5 (b)) -/
  fall : ∀ i ∈ held, ∀ x ∈ box lo hi, ∀ s ∈ Icc (lo i) (hi i), |s - e i| < |x i - e i| → L x ≤ L (Function.update x i s) ∧ (L x ≠ ⊥ → L x < L (Function.update x i s))
  real : ∀ x ∈ face lo hi e held, L x = (f x : EReal)
  cont : ContinuousOn f (face lo hi e held)
  twice : Twice f g H (face lo hi e held)
  onto : ∀ v : ι → ℝ, (∀ i ∈ held, v i = 0) → ∃ u : κ → ℝ, S *ᵥ u = v
  free : ∀ u : κ → ℝ, ∀ i ∈ held, (S *ᵥ u) i = 0
  small : err < 1
  bend : ∀ z ∈ face lo hi e held, ∀ u : κ → ℝ, (S *ᵥ u) ⬝ᵥ H z *ᵥ (S *ᵥ u) ≤ (-1 + err) * ∑ j, u j ^ 2
  nonneg : 0 ≤ γ
  slope : ∀ u : κ → ℝ, g fit ⬝ᵥ (S *ᵥ u) ≤ γ * √(∑ j, u j ^ 2)

/-- The length of `u`. -/
noncomputable def len {κ : Type*} [Fintype κ] (u : κ → ℝ) : ℝ := √(∑ j, u j ^ 2)

section Peak

variable {κ : Type*} [Fintype κ] {L : (ι → ℝ) → EReal} {lo hi fit e : ι → ℝ} {held : Finset ι} {S : Matrix ι κ ℝ} {err γ : ℝ}
  (P : Peak L lo hi fit e held f g H S err γ)

omit [Fintype ι] in
/-- A point moved to the face. -/
def toFace (e : ι → ℝ) (held : Finset ι) (x : ι → ℝ) : ι → ℝ := fun i => if i ∈ held then e i else x i

include P

lemma end_mem {i : ι} (hi' : i ∈ held) : e i ∈ Icc (lo i) (hi i) := by
  have := P.fitIn.2 i hi'
  rw [← this]; exact ⟨P.fitIn.1.1 i, P.fitIn.1.2 i⟩

lemma toFace_mem {x : ι → ℝ} (hx : x ∈ box lo hi) : toFace e held x ∈ face lo hi e held := by
  refine ⟨⟨fun i => ?_, fun i => ?_⟩, fun i h => by simp [toFace, h]⟩ <;> unfold toFace <;> split_ifs with h
  exacts [(end_mem P h).1, hx.1 i, (end_mem P h).2, hx.2 i]

/-- Moved to the face `L` does not fall, and rises if anything was moved. -/
lemma toFace_up {x : ι → ℝ} (hx : x ∈ box lo hi) : L x ≤ L (toFace e held x) ∧ (L x ≠ ⊥ → toFace e held x ≠ x → L x < L (toFace e held x)) := by
  have key : ∀ A : Finset ι, A ⊆ held → (fun i => if i ∈ A then e i else x i) ∈ box lo hi ∧ L x ≤ L (fun i => if i ∈ A then e i else x i) ∧
      (L x ≠ ⊥ → (fun i => if i ∈ A then e i else x i) ≠ x → L x < L (fun i => if i ∈ A then e i else x i)) := by
    intro A
    induction A using Finset.induction_on with
    | empty => intro _; simpa using hx
    | insert i A hi' ih =>
      intro hsub
      obtain ⟨m, k1, k2⟩ := ih fun j hj => hsub (Finset.mem_insert_of_mem hj)
      have hh := hsub (Finset.mem_insert_self i A)
      set y : ι → ℝ := fun j => if j ∈ A then e j else x j with hy
      have eq : (fun j => if j ∈ insert i A then e j else x j) = Function.update y i (e i) := by
        funext j
        by_cases hj : j = i
        · subst hj; simp
        · simp [hy, hj, Finset.mem_insert]
      have yi : y i = x i := by simp [hy, hi']
      rw [eq]
      by_cases hxe : x i = e i
      · have : Function.update y i (e i) = y := by rw [← hxe, ← yi]; exact Function.update_eq_self i y
        rw [this]; exact ⟨m, k1, k2⟩
      · have st := P.fall i hh y m (e i) (end_mem P hh) (by rw [sub_self, abs_zero, yi]; exact abs_pos.mpr (sub_ne_zero.mpr hxe))
        refine ⟨⟨fun j => ?_, fun j => ?_⟩, k1.trans st.1, fun hb _ => ?_⟩
        · by_cases hj : j = i
          · subst hj; simpa using (end_mem P hh).1
          · simpa [hj] using m.1 j
        · by_cases hj : j = i
          · subst hj; simpa using (end_mem P hh).2
          · simpa [hj] using m.2 j
        · exact k1.trans_lt (st.2 fun h0 => hb (le_bot_iff.mp (h0 ▸ k1)))
  obtain ⟨-, k1, k2⟩ := key held Finset.Subset.rfl
  exact ⟨k1, k2⟩

/-- The parabola above `f` on the face. -/
lemma above_face {x : ι → ℝ} (hx : x ∈ face lo hi e held) : ∃ u : κ → ℝ, x = fit + S *ᵥ u ∧ f x ≤ f fit + γ * len u - (1 - err) / 2 * len u ^ 2 := by
  obtain ⟨u, hu⟩ := P.onto (x - fit) fun i hi' => by rw [Pi.sub_apply, hx.2 i hi', P.fitIn.2 i hi', sub_self]
  refine ⟨u, by rw [hu]; abel, ?_⟩
  have k := P.twice.up P.fitIn hx (m := (-1 + err) * ∑ j, u j ^ 2) (fun z hz => by rw [← hu]; exact P.bend z hz u) 1 (right_mem_Icc.mpr zero_le_one)
  have sl := P.slope u
  rw [hu] at sl
  have sq : len u ^ 2 = ∑ j, u j ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun j _ => sq_nonneg _)
  simp only [one_smul, add_sub_cancel, one_mul, one_pow, mul_one] at k
  unfold len at sq ⊢
  rw [sq]; linarith

/-- **Theorem 3 (a).** No point of the box is more than `γ ^ 2 / (2 (1 - err))` above the fit. -/
theorem peak_gap {x : ι → ℝ} (hx : x ∈ box lo hi) : L x ≤ L fit + ((γ ^ 2 / (2 * (1 - err)) : ℝ) : EReal) := by
  refine (toFace_up P hx).1.trans ?_
  have m := toFace_mem P hx
  obtain ⟨u, -, h⟩ := above_face P m
  rw [P.real _ m, P.real _ P.fitIn, ← EReal.coe_add, EReal.coe_le_coe_iff]
  have w : 0 < 1 - err := sub_pos.mpr P.small
  refine h.trans ?_
  have : γ * len u - (1 - err) / 2 * len u ^ 2 = γ ^ 2 / (2 * (1 - err)) - (1 - err) / 2 * (len u - γ / (1 - err)) ^ 2 := by field_simp; ring
  have : 0 ≤ (1 - err) / 2 * (len u - γ / (1 - err)) ^ 2 := by positivity
  linarith

/-- On the face `f` is strictly concave: between two points it is above the lower one. -/
lemma face_between {x y : ι → ℝ} (hx : x ∈ face lo hi e held) (hy : y ∈ face lo hi e held) (hne : x ≠ y) (hle : f y ≤ f x) {t : ℝ} (h0 : 0 < t) (h1 : t < 1) : f y < f (y + t • (x - y)) := by
  -- the second slope along the way is below 0
  obtain ⟨u, hu⟩ := P.onto (x - y) fun i hi' => by rw [Pi.sub_apply, hx.2 i hi', hy.2 i hi', sub_self]
  have w : 0 < 1 - err := sub_pos.mpr P.small
  set z := y + t • (x - y) with hz
  have mz : z ∈ face lo hi e held := on_way P.twice.conv hy hx ⟨h0.le, h1.le⟩
  have upos : 0 < ∑ j, u j ^ 2 := by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg _) fun h => hne ?_
    have : u = 0 := funext fun j => by
      have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (u j)).mp h.symm j (Finset.mem_univ j)
      exact pow_eq_zero_iff (two_ne_zero) |>.mp this
    rw [this, mulVec_zero] at hu
    exact (sub_eq_zero.mp hu.symm)
  have b : ∀ c : ℝ, ∀ p ∈ face lo hi e held, (c • (x - y)) ⬝ᵥ H p *ᵥ (c • (x - y)) ≤ c ^ 2 * ((-1 + err) * ∑ j, u j ^ 2) := fun c p hp => by
    have : (c • (x - y)) ⬝ᵥ H p *ᵥ (c • (x - y)) = c ^ 2 * ((x - y) ⬝ᵥ H p *ᵥ (x - y)) := by rw [mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring
    rw [this, ← hu]; exact mul_le_mul_of_nonneg_left (P.bend p hp u) (sq_nonneg c)
  -- from the point between to both ends
  have e1 : y - z = (-t) • (x - y) := by rw [hz]; module
  have e2 : x - z = (1 - t) • (x - y) := by rw [hz]; module
  have k1 := P.twice.up mz hy (by intro p hp; rw [e1]; exact b (-t) p hp) 1 (right_mem_Icc.mpr zero_le_one)
  have k2 := P.twice.up mz hx (by intro p hp; rw [e2]; exact b (1 - t) p hp) 1 (right_mem_Icc.mpr zero_le_one)
  simp only [one_smul, add_sub_cancel, one_mul, one_pow, mul_one] at k1 k2
  rw [e1, dotProduct_smul, smul_eq_mul] at k1
  rw [e2, dotProduct_smul, smul_eq_mul] at k2
  set G := g z ⬝ᵥ (x - y)
  set V := ∑ j, u j ^ 2
  have p1 : 0 < 1 - t := by linarith
  have n1 : 0 < t * (1 - t) * ((1 - err) * V) := by positivity
  -- (1 - t) of the first and t of the second
  have m1 := mul_le_mul_of_nonneg_left k1 (show 0 ≤ 1 - t by linarith)
  have m2 := mul_le_mul_of_nonneg_left k2 h0.le
  have m3 := mul_le_mul_of_nonneg_left hle h0.le
  have e3 : (1 - t) * (f z + -t * G + (-t) ^ 2 * ((-1 + err) * V) / 2) + t * (f z + (1 - t) * G + (1 - t) ^ 2 * ((-1 + err) * V) / 2) = f z - t * (1 - t) * ((1 - err) * V) / 2 := by ring
  linarith

/-- **Theorem 3 (b).** There is exactly one point of the box at which `L` is highest, and it is on the face. -/
theorem peak_one : ∃ top ∈ face lo hi e held, ∀ x ∈ box lo hi, x ≠ top → L x < L top := by
  have comp : IsCompact (face lo hi e held) := by
    refine (isCompact_Icc (a := lo) (b := hi)).of_isClosed_subset ?_ fun x hx => hx.1
    have : face lo hi e held = box lo hi ∩ ⋂ i ∈ held, {x | x i = e i} := by ext x; simp [face]
    rw [this]
    exact isClosed_Icc.inter (isClosed_biInter fun i _ => isClosed_eq (continuous_apply i) continuous_const)
  obtain ⟨top, ht, hmax⟩ := comp.exists_isMaxOn ⟨fit, P.fitIn⟩ P.cont
  refine ⟨top, ht, fun x hx hne => ?_⟩
  obtain ⟨k1, k2⟩ := toFace_up P hx
  have m := toFace_mem P hx
  have le : L (toFace e held x) ≤ L top := by rw [P.real _ m, P.real _ ht, EReal.coe_le_coe_iff]; exact hmax m
  by_cases hb : L x = ⊥
  · rw [hb, P.real _ ht]; exact EReal.bot_lt_coe _
  by_cases h : toFace e held x = x
  · rw [h] at m
    have := face_between P ht m (Ne.symm hne) (hmax m) (t := 1 / 2) (by norm_num) (by norm_num)
    rw [P.real _ m, P.real _ ht, EReal.coe_lt_coe_iff]
    exact this.trans_le (hmax (on_way P.twice.conv m ht ⟨by norm_num, by norm_num⟩))
  · exact (k2 hb h).trans_le le

/-- **Theorem 3 (c), how near.** That point is `fit + S u` with the length of `u` at most `2 γ / (1 - err)`. -/
theorem peak_near {top : ι → ℝ} (ht : top ∈ face lo hi e held) (hmax : ∀ x ∈ box lo hi, L x ≤ L top) : ∃ u : κ → ℝ, top = fit + S *ᵥ u ∧ len u ≤ 2 * γ / (1 - err) := by
  obtain ⟨u, hu, h⟩ := above_face P ht
  refine ⟨u, hu, ?_⟩
  have w : 0 < 1 - err := sub_pos.mpr P.small
  have k := hmax fit P.fitIn.1
  rw [P.real _ ht, P.real _ P.fitIn, EReal.coe_le_coe_iff] at k
  have n : 0 ≤ len u := Real.sqrt_nonneg _
  rw [le_div_iff₀ w]
  by_contra hcon
  have hcon := not_le.mp hcon
  have pos : 0 < len u := by
    refine lt_of_le_of_ne n fun h0 => ?_
    rw [← h0, zero_mul] at hcon
    linarith [P.nonneg]
  have := mul_lt_mul_of_pos_right hcon pos
  nlinarith

/-- **Theorem 3 (c), a local maximum of the parameter space** `Θ`: if the highest point of the box is off the box's ends in the free parameters, and in a held one the box reaches from the end of `Θ` some way into it. -/
theorem peak_local {Θ : Set (ι → ℝ)} {top : ι → ℝ} (ht : top ∈ face lo hi e held) (hmax : ∀ x ∈ box lo hi, L x ≤ L top) (inner : ∀ i ∉ held, lo i < top i ∧ top i < hi i)
    (reach : ∀ i ∈ held, lo i < hi i ∧ ∀ x ∈ Θ, (e i = lo i → lo i ≤ x i) ∧ (e i = hi i → x i ≤ hi i)) : ∀ᶠ x in 𝓝 top, x ∈ Θ → L x ≤ L top := by
  have near : ∀ᶠ x in 𝓝 top, ∀ i, (i ∉ held → lo i < x i ∧ x i < hi i) ∧ (i ∈ held → (e i = lo i → x i < hi i) ∧ (e i = hi i → lo i < x i)) := by
    rw [eventually_all]
    intro i
    have c : Tendsto (fun x : ι → ℝ => x i) (𝓝 top) (𝓝 (top i)) := (continuous_apply i).tendsto top
    by_cases h : i ∈ held
    · obtain ⟨r1, -⟩ := reach i h
      have ti := ht.2 i h
      rcases P.ends i h with he | he
      · filter_upwards [c.eventually (gt_mem_nhds (show top i < hi i by rw [ti, he]; exact r1))] with x hx
        exact ⟨fun h' => absurd h h', fun _ => ⟨fun _ => hx, fun e' => absurd (he.symm.trans e') r1.ne⟩⟩
      · filter_upwards [c.eventually (lt_mem_nhds (show lo i < top i by rw [ti, he]; exact r1))] with x hx
        exact ⟨fun h' => absurd h h', fun _ => ⟨fun e' => absurd (e'.symm.trans he) r1.ne, fun _ => hx⟩⟩
    · filter_upwards [c.eventually (lt_mem_nhds (inner i h).1), c.eventually (gt_mem_nhds (inner i h).2)] with x h1 h2
      exact ⟨fun _ => ⟨h1, h2⟩, fun h' => absurd h' h⟩
  filter_upwards [near] with x hx hΘ
  refine hmax x ⟨fun i => ?_, fun i => ?_⟩ <;> by_cases h : i ∈ held
  · rcases P.ends i h with he | he
    exacts [((reach i h).2 x hΘ).1 he, (((hx i).2 h).2 he).le]
  · exact ((hx i).1 h).1.le
  · rcases P.ends i h with he | he
    exacts [(((hx i).2 h).1 he).le, ((reach i h).2 x hΘ).2 he]
  · exact ((hx i).1 h).2.le

/-- **Theorem 3 (c), the only one in the box**: another point of the box at which `L` is above minus infinity is no local maximum of a parameter space that holds the box. -/
theorem peak_only_local {Θ : Set (ι → ℝ)} (hΘ : box lo hi ⊆ Θ) {top : ι → ℝ} (ht : top ∈ face lo hi e held) (hmax : ∀ x ∈ box lo hi, L x ≤ L top) {y : ι → ℝ} (hy : y ∈ box lo hi) (hb : L y ≠ ⊥)
    (hloc : ∀ᶠ x in 𝓝 y, x ∈ Θ → L x ≤ L y) : y = top := by
  -- it is on the face: else a little way towards the end is higher
  have onface : ∀ i ∈ held, y i = e i := fun i hi' => by
    by_contra hne
    have c : Tendsto (fun t : ℝ => Function.update y i (y i + t * (e i - y i))) (𝓝[>] 0) (𝓝 y) := by
      have : Continuous fun t : ℝ => Function.update y i (y i + t * (e i - y i)) := by fun_prop
      have := this.tendsto 0
      simp only [zero_mul, add_zero, Function.update_eq_self] at this
      exact this.mono_left nhdsWithin_le_nhds
    obtain ⟨t, h1, h2⟩ := ((c.eventually hloc).and (Ioc_mem_nhdsGT (show (0:ℝ) < 1 by norm_num))).exists
    have em := end_mem P hi'
    have m : y i + t * (e i - y i) ∈ Icc (lo i) (hi i) := by
      have : y i + t * (e i - y i) = (1 - t) * y i + t * e i := by ring
      rw [this]
      exact convex_Icc (lo i) (hi i) ⟨hy.1 i, hy.2 i⟩ em (by linarith [h2.2]) h2.1.le (by ring)
    have st := P.fall i hi' y hy (y i + t * (e i - y i)) m (by
      have : y i + t * (e i - y i) - e i = (1 - t) * (y i - e i) := by ring
      rw [this, abs_mul, abs_of_nonneg (by linarith [h2.2])]
      have := abs_pos.mpr (sub_ne_zero.mpr hne)
      nlinarith [h2.1])
    refine absurd (h1 (hΘ ⟨fun j => ?_, fun j => ?_⟩)) (not_le.mpr (st.2 hb)) <;> by_cases hj : j = i
    · subst hj; simpa using m.1
    · simpa [hj] using hy.1 j
    · subst hj; simpa using m.2
    · simpa [hj] using hy.2 j
  have my : y ∈ face lo hi e held := ⟨hy, onface⟩
  by_contra hne
  have le : f y ≤ f top := by have := hmax y hy; rwa [P.real _ my, P.real _ ht, EReal.coe_le_coe_iff] at this
  have c : Tendsto (fun t : ℝ => y + t • (top - y)) (𝓝[>] 0) (𝓝 y) := by
    have : Continuous fun t : ℝ => y + t • (top - y) := by fun_prop
    have := this.tendsto 0
    simp only [zero_smul, add_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  obtain ⟨t, h1, h2⟩ := ((c.eventually hloc).and (Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num))).exists
  have mz := on_way P.twice.conv my ht ⟨h2.1.le, h2.2.le⟩
  have := h1 (hΘ mz.1)
  rw [P.real _ mz, P.real _ my, EReal.coe_le_coe_iff] at this
  exact absurd (face_between P ht my (Ne.symm hne) le h2.1 h2.2) (not_lt.mpr this)

end Peak

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.slope_ceiling
#print axioms Surpyval.GeneralProver.bend_ceiling
#print axioms Surpyval.GeneralProver.largest_bend
#print axioms Surpyval.GeneralProver.peak_gap
#print axioms Surpyval.GeneralProver.peak_one
#print axioms Surpyval.GeneralProver.peak_near
#print axioms Surpyval.GeneralProver.peak_local
#print axioms Surpyval.GeneralProver.peak_only_local
