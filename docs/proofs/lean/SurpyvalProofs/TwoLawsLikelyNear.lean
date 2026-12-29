import SurpyvalProofs.TwoLawsMostLikely

/-!
# How far the most likely LogLogistic regression is from the true one, in one sample

For the row "maximum likelihood" of Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst`, without any chance
yet. The distance is held by the slopes at the truth (`distance_le`), and the slopes are a line in it but for something of
the second order (`line_left`).
-/

open Real Set Filter Topology Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsScore Surpyval.TwoLawsMostLikely

namespace Surpyval.TwoLawsLikelyNear

/-- the square of a mix, opened up -/
lemma mix_sq {m : ℕ} (c : ℝ) (r v : Fin m → ℝ) :
    c * (r ⬝ᵥ v) ^ 2 = ∑ i, ∑ j, v i * v j * (c * r i * r j) := by
  rw [sq, dotProduct, Finset.sum_mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- In the end matrices bend at least by half of what their limit does. -/
lemma bend_at_last {m : ℕ} {A : ℕ → Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ}
    {S : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ} (hS : S.PosDef)
    (hA : ∀ i j, Tendsto (fun N => A N i j) atTop (𝓝 (S i j))) :
    ∃ l > 0, ∀ᶠ N in atTop, ∀ v : Fin (m + 1) → ℝ, l * ‖v‖ ^ 2 ≤ v ⬝ᵥ A N *ᵥ v := by
  obtain ⟨l, hl, hbend⟩ := bends hS
  have he : 0 < l / 2 / ((m + 1) * (m + 1)) := by positivity
  have h1 : ∀ᶠ N in atTop, ∀ i j, |A N i j - S i j| ≤ l / 2 / ((m + 1) * (m + 1)) := by
    rw [eventually_all]; intro i; rw [eventually_all]; intro j
    filter_upwards [(hA i j).eventually (Metric.closedBall_mem_nhds _ he)] with N hN
    simpa [Real.dist_eq] using hN
  refine ⟨l / 2, by positivity, ?_⟩
  filter_upwards [h1] with N hN v
  have h2 := bends_near hN v
  have h3 : ((m : ℝ) + 1) * ((m + 1) * (l / 2 / ((m + 1) * (m + 1)))) = l / 2 := by field_simp
  rw [h3] at h2
  linarith [hbend v]

variable {p : ℕ}

/-- the row of a unit for the pair `(q, g)` -/
noncomputable def rowOf (beta : ℝ) (y : (Fin p → ℝ) × ℝ) : Fin (p + 2) → ℝ :=
  Fin.cons (y.2 / beta) fun i => -withOne y.1 i

/-- what the row of a unit is at most, `M` for the covariates -/
noncomputable def sizeOf' (p : ℕ) (beta M u : ℝ) : ℝ := |u| / beta + (p + 1) * M

/-- the weight of a unit: its bend, over one more than its size -/
noncomputable def weight (p : ℕ) (beta M u : ℝ) : ℝ := om u / (1 + sizeOf' p beta M u)

/-- the bend of the shape by itself -/
noncomputable def own (beta : ℝ) : ℝ := 1 / (beta * (beta + 1))

variable {w : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {truth : Fin (p + 1) → ℝ} {beta M : ℝ}

lemma move_eq (q : ℝ) (g : Fin (p + 1) → ℝ) (k : ℕ) :
    move beta w z q g k = rowOf beta (z k, w k) ⬝ᵥ (Fin.cons q g : Fin (p + 2) → ℝ) := by
  show _ = ∑ i : Fin (p + 1 + 1), rowOf beta (z k, w k) i * (Fin.cons q g : Fin (p + 1 + 1) → ℝ) i
  rw [Fin.sum_univ_succ]
  simp only [rowOf, Fin.cons_zero, Fin.cons_succ, neg_mul, Finset.sum_neg_distrib]
  rw [move, dotProduct]; ring

lemma size_pos (hb : 0 < beta) (hM : 0 ≤ M) (u : ℝ) : 0 ≤ sizeOf' p beta M u := by
  unfold sizeOf'; positivity

lemma cons_le (q : ℝ) (g : Fin (p + 1) → ℝ) :
    |q| ≤ ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ ∧ ‖g‖ ≤ ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ := by
  constructor
  · simpa using norm_le_pi_norm (Fin.cons q g : Fin (p + 2) → ℝ) 0
  · refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun i => ?_
    simpa using norm_le_pi_norm (Fin.cons q g : Fin (p + 2) → ℝ) i.succ

lemma move_le (hb : 0 < beta) (hu : ∀ k i, |withOne (z k) i| ≤ M) (q : ℝ) (g : Fin (p + 1) → ℝ) (k : ℕ) :
    |move beta w z q g k| ≤ sizeOf' p beta M (w k) * ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ := by
  obtain ⟨h1, h2⟩ := cons_le q g
  have hM : 0 ≤ M := (abs_nonneg _).trans (hu 0 0)
  have h3 := dot_le (withOne (z k)) g (hu k)
  have h4 : |q * (w k / beta)| ≤ ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ * (|w k| / beta) := by
    rw [abs_mul, abs_div, abs_of_pos hb]; gcongr
  rw [move, sizeOf', add_mul]
  refine (abs_sub _ _).trans ?_
  have h5 : ((p : ℝ) + 1) * M * ‖g‖ ≤ (p + 1) * M * ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ := by gcongr
  linarith

/-- the slopes at the truth: of the shape, and of the coefficients -/
noncomputable def shapeSide (beta u : ℝ) : ℝ := (1 + psi u * u) / beta

/-- their size -/
noncomputable def slopeSize (beta : ℝ) (w : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) : ℝ :=
  ∑ i, |meanOf (fun k => psi (w k) * withOne (z k) i) N| + |meanOf (fun k => shapeSide beta (w k)) N|

lemma slopeSize_nonneg (N : ℕ) : 0 ≤ slopeSize beta w z N :=
  add_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (abs_nonneg _)

section place
variable {N : ℕ} {q : ℝ} {g : Fin (p + 1) → ℝ}

/-- The distance of the highest place is held by the slopes at the truth. -/
lemma distance_le (hN : 0 < N) (hb : 0 < beta) (hq : 0 < beta + q) (hu : ∀ k i, |withOne (z k) i| ≤ M)
    (hs : ∀ i, ∑ k ∈ Finset.range N, psi (w k + move beta w z q g k) * withOne (z k) i = 0)
    (hs' : ∑ k ∈ Finset.range N, (1 / (beta + q) + psi (w k + move beta w z q g k) * (w k / beta)) = 0)
    {l : ℝ} (hl : 0 < l)
    (hA : ∀ v : Fin (p + 2) → ℝ, l * ‖v‖ ^ 2 ≤
      meanOf (fun k => weight p beta M (w k) * (rowOf beta (z k, w k) ⬝ᵥ v) ^ 2) N + own beta * v 0 ^ 2)
    (hG : slopeSize beta w z N ≤ l / 2) :
    ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ ≤ 2 / l * slopeSize beta w z N := by
  set v : Fin (p + 2) → ℝ := Fin.cons q g with hv
  set a := move beta w z q g with ha
  set G := slopeSize beta w z N with hGdef
  have hM : 0 ≤ M := (abs_nonneg _).trans (hu 0 0)
  have hN' : (N : ℝ) ≠ 0 := by positivity
  have hD : 0 ≤ ‖v‖ := norm_nonneg v
  have hG0 : 0 ≤ G := slopeSize_nonneg N
  obtain ⟨hqD, hgD⟩ := cons_le q g
  have mean_const : ∀ c : ℝ, meanOf (fun _ => c) N = c := fun c => by simp [meanOf, hN']
  -- one mix of the two slopes at the place
  have e1 : q / (beta + q) + meanOf (fun k => psi (w k + a k) * a k) N = 0 := by
    have h1 : meanOf (fun k => q * (1 / (beta + q) + psi (w k + a k) * (w k / beta)) +
        ∑ i, -g i * (psi (w k + a k) * withOne (z k) i)) N = 0 := by
      rw [meanOf_add, meanOf_mul, meanOf_sum]
      have : ∀ i, meanOf (fun k => -g i * (psi (w k + a k) * withOne (z k) i)) N = 0 := fun i => by
        rw [meanOf_mul, meanOf, hs i]; simp
      rw [Finset.sum_congr rfl fun i _ => this i, meanOf, hs']; simp
    have h2 : ∀ k, q * (1 / (beta + q) + psi (w k + a k) * (w k / beta)) +
        ∑ i, -g i * (psi (w k + a k) * withOne (z k) i) = q / (beta + q) + psi (w k + a k) * a k := by
      intro k
      have h3 : ∑ i, -g i * (psi (w k + a k) * withOne (z k) i) =
          -(psi (w k + a k) * (withOne (z k) ⬝ᵥ g)) := by
        rw [dotProduct, Finset.mul_sum, ← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [h3, ha, move]; ring
    simp only [h2] at h1
    rwa [meanOf_add, mean_const] at h1
  -- and of those at the truth
  have e2 : q / beta + meanOf (fun k => psi (w k) * a k) N = q * meanOf (fun k => shapeSide beta (w k)) N +
      ∑ i, -g i * meanOf (fun k => psi (w k) * withOne (z k) i) N := by
    have h2 : ∀ k, q / beta + psi (w k) * a k = q * shapeSide beta (w k) +
        ∑ i, -g i * (psi (w k) * withOne (z k) i) := by
      intro k
      have h3 : ∑ i, -g i * (psi (w k) * withOne (z k) i) = -(psi (w k) * (withOne (z k) ⬝ᵥ g)) := by
        rw [dotProduct, Finset.mul_sum, ← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [h3, ha, move, shapeSide]; ring
    calc q / beta + meanOf (fun k => psi (w k) * a k) N = meanOf (fun k => q / beta + psi (w k) * a k) N := by
          rw [meanOf_add, mean_const]
      _ = _ := by
          simp only [h2]; rw [meanOf_add, meanOf_mul, meanOf_sum]
          simp only [meanOf_mul]
  -- the difference is small
  have e3 : q * meanOf (fun k => shapeSide beta (w k)) N +
      ∑ i, -g i * meanOf (fun k => psi (w k) * withOne (z k) i) N ≤ ‖v‖ * G := by
    have h1 : q * meanOf (fun k => shapeSide beta (w k)) N ≤ ‖v‖ * |meanOf (fun k => shapeSide beta (w k)) N| :=
      (le_abs_self _).trans (by rw [abs_mul]; gcongr)
    have h2 : ∑ i, -g i * meanOf (fun k => psi (w k) * withOne (z k) i) N ≤
        ‖v‖ * ∑ i, |meanOf (fun k => psi (w k) * withOne (z k) i) N| := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => (le_abs_self _).trans ?_
      rw [abs_mul, abs_neg]
      gcongr
      exact (norm_le_pi_norm g i).trans hgD
    rw [hGdef, slopeSize, mul_add]; linarith
  -- and grows with the distance
  have e4 : meanOf (fun k => weight p beta M (w k) * (rowOf beta (z k, w k) ⬝ᵥ v) ^ 2) N / (1 + ‖v‖) ≤
      meanOf (fun k => psi (w k) * a k) N - meanOf (fun k => psi (w k + a k) * a k) N := by
    have h1 : meanOf (fun k => psi (w k) * a k) N - meanOf (fun k => psi (w k + a k) * a k) N =
        meanOf (fun k => (psi (w k) - psi (w k + a k)) * a k) N := by
      have h2 : ∀ k, (psi (w k) - psi (w k + a k)) * a k = psi (w k) * a k + -1 * (psi (w k + a k) * a k) :=
        fun k => by ring
      simp only [h2]; rw [meanOf_add, meanOf_mul]; ring
    rw [h1, div_eq_inv_mul, ← meanOf_mul]
    refine meanOf_mono (fun k => ?_) N
    refine le_trans ?_ (psi_gain (w k) (a k))
    rw [ha, ← move_eq, ← ha, weight]
    have h3 := move_le (w := w) hb hu q g k
    have h4 := size_pos (p := p) hb hM (w k)
    set V := sizeOf' p beta M (w k)
    have h5 : 1 + |a k| ≤ (1 + V) * (1 + ‖v‖) := by
      have : |a k| ≤ V * ‖v‖ := h3
      nlinarith
    calc (1 + ‖v‖)⁻¹ * (om (w k) / (1 + V) * a k ^ 2) = om (w k) * a k ^ 2 / ((1 + V) * (1 + ‖v‖)) := by
          field_simp
      _ ≤ _ := by have := (om_pos (w k)).le; gcongr
  have e5 : own beta * q ^ 2 / (1 + ‖v‖) ≤ q / beta - q / (beta + q) := by
    have h1 : q / beta - q / (beta + q) = q ^ 2 / (beta * (beta + q)) := by field_simp; ring
    rw [h1, own, one_div_mul_eq_div, div_div]
    have h2 : q ≤ ‖v‖ := (le_abs_self q).trans hqD
    refine div_le_div_of_nonneg_left (sq_nonneg q) (by positivity) ?_
    have : beta + q ≤ (beta + 1) * (1 + ‖v‖) := by nlinarith
    calc beta * (beta + q) ≤ beta * ((beta + 1) * (1 + ‖v‖)) := by gcongr
      _ = _ := by ring
  have e6 := hA v
  have e7 : l * ‖v‖ ^ 2 / (1 + ‖v‖) ≤ ‖v‖ * G := by
    have h1 : v 0 = q := rfl
    rw [h1] at e6
    calc l * ‖v‖ ^ 2 / (1 + ‖v‖) ≤ (meanOf (fun k => weight p beta M (w k) *
          (rowOf beta (z k, w k) ⬝ᵥ v) ^ 2) N + own beta * q ^ 2) / (1 + ‖v‖) := by gcongr
      _ ≤ _ := by rw [add_div]; linarith
  rcases hD.eq_or_lt with h0 | h0
  · rw [← h0]; positivity
  · rw [div_le_iff₀ (by positivity)] at e7
    have h1 : l * ‖v‖ ≤ G * (1 + ‖v‖) := by
      have : ‖v‖ * (l * ‖v‖) ≤ ‖v‖ * (G * (1 + ‖v‖)) := by linarith
      exact le_of_mul_le_mul_left this h0
    rw [div_mul_eq_mul_div, le_div_iff₀ hl]
    nlinarith

/-- What the slopes of the coefficients leave over, beside a line. `om0` and `om1` stand for the means of `om(w)` and
`om(w) w`, and `S` for that of `u u'`. -/
lemma line_left (hb : 0 < beta) (hu : ∀ k i, |withOne (z k) i| ≤ M)
    (hs : ∀ i, ∑ k ∈ Finset.range N, psi (w k + move beta w z q g k) * withOne (z k) i = 0)
    (S : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ) (om0 om1 : ℝ) {c : ℝ}
    (h0 : ∀ i j, |meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N - om0 * S i j| ≤ c)
    (h1 : ∀ i, |meanOf (fun k => om (w k) * w k * withOne (z k) i) N - om1 * S i 0| ≤ c) (i : Fin (p + 1)) :
    |(S *ᵥ fun j => -(om0 * g j) + if j = 0 then q / beta * om1 else 0) i -
        meanOf (fun k => psi (w k) * withOne (z k) i) N| ≤
      (c / beta + (p + 1) * c + M * ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ *
        meanOf (fun k => sizeOf' p beta M (w k) ^ 2) N) * ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ := by
  set D := ‖(Fin.cons q g : Fin (p + 2) → ℝ)‖ with hD
  set a := move beta w z q g with ha
  obtain ⟨hqD, hgD⟩ := cons_le q g
  have hM : 0 ≤ M := (abs_nonneg _).trans (hu 0 0)
  have hc : 0 ≤ c := (abs_nonneg _).trans (h1 0)
  set P := meanOf (fun k => om (w k) * w k * withOne (z k) i) N with hP
  set R := meanOf (fun k => (psi (w k + a k) - psi (w k) + om (w k) * a k) * withOne (z k) i) N with hR
  -- the slope at the place, opened up
  have e1 : 0 = meanOf (fun k => psi (w k) * withOne (z k) i) N - q / beta * P +
      ∑ j, g j * meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N + R := by
    have h2 : ∀ k, psi (w k + a k) * withOne (z k) i = psi (w k) * withOne (z k) i +
        (-(q / beta) * (om (w k) * w k * withOne (z k) i) +
          (∑ j, g j * (om (w k) * withOne (z k) i * withOne (z k) j) +
            (psi (w k + a k) - psi (w k) + om (w k) * a k) * withOne (z k) i)) := by
      intro k
      have h3 : ∑ j, g j * (om (w k) * withOne (z k) i * withOne (z k) j) =
          om (w k) * withOne (z k) i * (withOne (z k) ⬝ᵥ g) := by
        rw [dotProduct, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [h3, ha, move]; ring
    have h4 : meanOf (fun k => psi (w k + a k) * withOne (z k) i) N = 0 := by rw [meanOf, hs i]; simp
    simp only [h2] at h4
    rw [meanOf_add, meanOf_add, meanOf_add, meanOf_mul, meanOf_sum] at h4
    simp only [meanOf_mul] at h4
    linarith
  have e2 : (S *ᵥ fun j => -(om0 * g j) + if j = 0 then q / beta * om1 else 0) i =
      -∑ j, g j * (om0 * S i j) + q / beta * (om1 * S i 0) := by
    rw [mulVec, dotProduct]
    simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
      ite_true, mul_neg, Finset.sum_neg_distrib]
    congr 1
    · congr 1; exact Finset.sum_congr rfl fun j _ => by ring
    · ring
  have e3 : (S *ᵥ fun j => -(om0 * g j) + if j = 0 then q / beta * om1 else 0) i -
      meanOf (fun k => psi (w k) * withOne (z k) i) N =
      -(q / beta) * (P - om1 * S i 0) +
        (∑ j, g j * (meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N - om0 * S i j) + R) := by
    simp only [mul_sub, Finset.sum_sub_distrib]
    rw [e2]; linarith
  have b1 : |-(q / beta) * (P - om1 * S i 0)| ≤ D * (c / beta) := by
    rw [abs_mul, abs_neg, abs_div, abs_of_pos hb]
    calc |q| / beta * |P - om1 * S i 0| ≤ D / beta * c := by gcongr; exact h1 i
      _ = _ := by ring
  have b2 : |∑ j, g j * (meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N - om0 * S i j)| ≤
      D * ((p + 1) * c) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc _ ≤ ∑ _j : Fin (p + 1), D * c := by
          refine Finset.sum_le_sum fun j _ => ?_
          rw [abs_mul]
          exact mul_le_mul ((norm_le_pi_norm g j).trans hgD) (h0 i j) (abs_nonneg _) (norm_nonneg _)
      _ = _ := by simp; ring
  have b3 : |R| ≤ D * (M * D * meanOf (fun k => sizeOf' p beta M (w k) ^ 2) N) := by
    have h2 : |R| ≤ meanOf (fun k => M * D ^ 2 * sizeOf' p beta M (w k) ^ 2) N := by
      rw [hR, meanOf, abs_div, Nat.abs_cast, meanOf]
      gcongr
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
      rw [abs_mul]
      have h3 := psi_line (w k) (a k)
      have h4 := move_le (w := w) hb hu q g k
      have h5 : a k ^ 2 ≤ (sizeOf' p beta M (w k) * D) ^ 2 := by
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h4 2
      calc _ ≤ (sizeOf' p beta M (w k) * D) ^ 2 * M :=
            mul_le_mul (h3.trans h5) (hu k i) (abs_nonneg _) (sq_nonneg _)
        _ = _ := by ring
    rw [meanOf_mul] at h2
    refine h2.trans (le_of_eq (by ring))
  rw [e3]
  refine (abs_add_le _ _).trans ?_
  have := abs_add_le (∑ j, g j * (meanOf (fun k => om (w k) * withOne (z k) i * withOne (z k) j) N - om0 * S i j)) R
  nlinarith

end place

end Surpyval.TwoLawsLikelyNear

#print axioms Surpyval.TwoLawsLikelyNear.distance_le
#print axioms Surpyval.TwoLawsLikelyNear.line_left
