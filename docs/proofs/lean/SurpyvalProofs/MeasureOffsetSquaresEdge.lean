import SurpyvalProofs.MeasureOffsetSquaresBend

/-!
# A Weibull with an offset fitted by least squares: next to the age it has to be below

Theorem 42, part 5 of `docs/proofs/other_measures.rst` (section "A Weibull with an offset"), its first sentence. The points, the box and the chances are those of
`MeasureOffsetSquares.lean`. At the side `s = 1` the offset is `E` itself, and the chance at `E` is 0. Let a point there have `p i > 0`, and let the shape `λ` be below 1.
Then a slightly lower offset raises the chance at `E` by far more than it changes any other, and that lowers `S`.

* `edge_chance_slow`: with `s = 1 - t` the chance at `E` is of a higher size than `t`, where `0 < λ < 1`.
* `lower_before_the_edge`: so `S (b, λ, s) < S (b, λ, 1)` for every `s` slightly below 1.

What the page says of it, that some Weibull with an offset below `E` has a lower `S` than that with the offset `E`, and the use in part 2, are in
`MeasureOffsetSquaresBest.lean` (`better_than_at_E`, `offset_best_near_E`). All of it is about exact numbers.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetSquares

variable {v b l : ℝ}

/-- For `0 < λ < 1` the chance at a point with `u = 1` goes to 0 more slowly than `1 - s`, as `s` goes to 1. -/
theorem edge_chance_slow (hv : 0 ≤ v) (hv1 : v < 1) (b : ℝ) (l0 : 0 < l) (l1 : l < 1) : Tendsto (fun s => (1 - s) / chance v 1 b l s) (𝓝[<] 1) (𝓝 0) := by
  set r := (l + 1) / 2 with hr
  have r0 : 0 < r := by rw [hr]; linarith
  have r1 : r < 1 := by rw [hr]; linarith
  have lr : l < r := by rw [hr]; linarith
  -- what it is at the most
  have top : Tendsto (fun s : ℝ => (1 + exp b) / exp b * (1 - s) ^ (1 - r)) (𝓝[<] 1) (𝓝 0) := by
    have c : ContinuousAt (fun s : ℝ => (1 + exp b) / exp b * (1 - s) ^ (1 - r)) 1 :=
      continuousAt_const.mul (ContinuousAt.rpow_const (by fun_prop) (Or.inr (by linarith)))
    have c := c.tendsto
    rw [sub_self, zero_rpow (by linarith), mul_zero] at c
    exact c.mono_left nhdsWithin_le_nhds
  refine squeeze_zero' ?_ ?_ top
  · filter_upwards [self_mem_nhdsWithin] with s hs
    exact div_nonneg (sub_nonneg.mpr (le_of_lt hs)) chance_from_zero
  · filter_upwards [Ioo_mem_nhdsLT (show l / r < 1 by rwa [div_lt_one r0])] with s ⟨h0, h1⟩
    have s0 : 0 < s := (div_pos l0 r0).trans h0
    have t0 : 0 < 1 - s := sub_pos.mpr h1
    have pv : s * v < 1 := (mul_le_of_le_one_left hv h1.le).trans_lt hv1
    have q0 : 0 < 1 - s * v := sub_pos.mpr pv
    have e : l / s ≤ r := by rw [div_le_iff₀ s0]; rw [div_lt_iff₀ r0] at h0; linarith
    have base0 : 1 - s ≤ (1 - s) / (1 - s * v) := le_div_self t0.le q0 (by have := mul_nonneg s0.le hv; linarith)
    have base1 : (1 - s) / (1 - s * v) ≤ 1 := (div_le_one q0).mpr (by have := mul_le_of_le_one_right s0.le hv1.le; linarith)
    -- the log of the hazard, and the chance, from below
    have y : exp b * (1 - s) ^ r ≤ exp (b - l * N v 1 s) := by
      rw [exp_z s0 pv (by linarith), mul_one]
      refine mul_le_mul_of_nonneg_left ?_ (exp_pos b).le
      exact (rpow_le_rpow t0.le base0 r0.le).trans (rpow_le_rpow_of_exponent_ge (t0.trans_le base0) base1 e)
    set y0 := exp b * (1 - s) ^ r with hy0
    have y0p : 0 < y0 := mul_pos (exp_pos b) (rpow_pos_of_pos t0 r)
    have y1 : y0 ≤ exp b := mul_le_of_le_one_right (exp_pos b).le (rpow_le_one t0.le (by linarith) r0.le)
    have low : y0 / (1 + exp b) ≤ chance v 1 b l s := by
      rw [chance_in (by linarith), G]
      have a : exp (-exp (b - l * N v 1 s)) ≤ exp (-y0) := exp_le_exp.mpr (neg_le_neg y)
      have c : exp (-y0) ≤ 1 / (1 + y0) := by
        rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by linarith) (by linarith [add_one_le_exp y0])
      have d : y0 / (1 + exp b) ≤ y0 / (1 + y0) := div_le_div_of_nonneg_left y0p.le (by linarith) (by linarith)
      have f : y0 / (1 + y0) = 1 - 1 / (1 + y0) := by field_simp; ring
      linarith
    have lowp : 0 < y0 / (1 + exp b) := div_pos y0p (by linarith [exp_pos b])
    refine (div_le_div_of_nonneg_left t0.le lowp low).trans (le_of_eq ?_)
    have split : (1 - s) ^ (1 - r) * (1 - s) ^ r = 1 - s := by rw [← rpow_add t0]; simp
    have p0 := (rpow_pos_of_pos t0 r).ne'
    have b0 := (exp_pos b).ne'
    rw [hy0, div_div_eq_mul_div, div_eq_iff (mul_ne_zero b0 p0)]
    calc (1 - s) * (1 + exp b) = (1 + exp b) * ((1 - s) ^ (1 - r) * (1 - s) ^ r) := by rw [split]; ring
      _ = _ := by field_simp

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {k : ι}

/-- **Next to the side `s = 1`**: where a point with `u i = 1` has `p i > 0`, and `0 < λ < 1`, `S` is lower at every `s` slightly below 1 than at `s = 1`. -/
theorem lower_before_the_edge (h : Shares u w p k) (lifted : ∃ i, u i = 1 ∧ 0 < p i) (b : ℝ) (l0 : 0 < l) (l1 : l < 1) :
    ∀ᶠ s in 𝓝[<] 1, squaresAt u w p k b l s < squaresAt u w p k b l 1 := by
  have hv := h.nonneg k
  have hv1 := h.pivot
  set F : ℝ → ℝ := fun s => chance (u k) 1 b l s with hF
  have slow : Tendsto (fun s => (1 - s) / F s) (𝓝[<] 1) (𝓝 0) := edge_chance_slow hv hv1 b l0 l1
  have pos : ∀ᶠ s in 𝓝[<] 1, 0 < F s := by
    filter_upwards [self_mem_nhdsWithin] with s hs
    have hs : s < 1 := hs
    rw [hF]; simp only; rw [chance_in (by linarith)]; exact G_pos _
  have F0 : Tendsto F (𝓝[<] 1) (𝓝 0) := by
    have c := (chance_continuous (u := 1) hv hv1) (b, l, 1) ⟨l0, zero_le_one, le_rfl⟩
    have e : chance (u k) 1 b l 1 = 0 := chance_out (by simp)
    have c : Tendsto _ _ (𝓝 _) := c
    simp only [e] at c
    have t : Tendsto (fun s : ℝ => (b, l, s)) (𝓝[<] 1) (𝓝[{q : ℝ × ℝ × ℝ | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1}] (b, l, 1)) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
      · exact ((by fun_prop : Continuous fun s : ℝ => (b, l, s)).tendsto 1).mono_left nhdsWithin_le_nhds
      · filter_upwards [Ioo_mem_nhdsLT zero_lt_one] with s hs using ⟨l0, hs.1.le, hs.2.le⟩
    exact c.comp t
  -- each square's change, measured by that chance
  have each : ∀ i, Tendsto (fun s => (w i * (chance (u k) (u i) b l s - p i) ^ 2 - w i * (chance (u k) (u i) b l 1 - p i) ^ 2) / F s) (𝓝[<] 1)
      (𝓝 (if u i = 1 then -(2 * w i * p i) else 0)) := fun i => by
    rcases lt_trichotomy (u i) 1 with q | q | q
    · rw [ite_eq_right q.ne]
      have d : DifferentiableAt ℝ (fun s => w i * (chance (u k) (u i) b l s - p i) ^ 2) 1 := by
        have g := ((G_slope _).comp 1 (((N_slope (v := u k) (u := u i) (s := 1) (by linarith) (by linarith)).const_mul l).const_sub b)).differentiableAt
        refine (((g.sub_const (p i)).pow 2).const_mul (w i)).congr_of_eventuallyEq ?_
        filter_upwards [(isOpen_lt (by fun_prop : Continuous fun s : ℝ => s * u i) continuous_const).mem_nhds (show (1 : ℝ) * u i < 1 by linarith)] with s hs
        rw [chance_in hs]; rfl
      have t := (d.hasDerivAt.tendsto_slope.mono_left (nhdsWithin_mono 1 (fun s hs => ne_of_lt hs))).mul slow.neg
      rw [neg_zero, mul_zero] at t
      refine t.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with s hs
      have hs : s - 1 ≠ 0 := (sub_neg.mpr hs).ne
      rw [slope_def_field, ← neg_div, neg_sub, div_mul_div_comm, mul_comm (s - 1) (F s), mul_div_mul_right _ _ hs]
    · rw [ite_eq_left q]
      have t := ((F0.sub_const (2 * p i)).const_mul (w i))
      have e : w i * (0 - 2 * p i) = -(2 * w i * p i) := by ring
      rw [e] at t
      refine t.congr' ?_
      filter_upwards [pos] with s hs
      rw [q, chance_out (s := 1) (u := 1) (by simp), eq_div_iff hs.ne']
      ring
    · rw [ite_eq_right (ne_of_gt q)]
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [Ioo_mem_nhdsLT (show 1 / u i < 1 by rw [div_lt_one (by linarith)]; exact q)] with s hs
      have : 1 ≤ s * u i := by have := hs.1; rw [div_lt_iff₀ (by linarith)] at this; exact this.le
      rw [chance_out this, chance_out (by linarith), sub_self, zero_div]
  have all := tendsto_finsetSum Finset.univ fun i _ => each i
  have neg : ∑ i, (if u i = 1 then -(2 * w i * p i) else 0) < 0 := by
    obtain ⟨i, u1, p0⟩ := lifted
    refine Finset.sum_neg' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
    · split_ifs
      · have := mul_nonneg (h.weight j).le (h.chance j).1; linarith
      · exact le_rfl
    · rw [ite_eq_left u1]; have := mul_pos (h.weight i) p0; linarith
  filter_upwards [all.eventually (gt_mem_nhds neg), pos] with s hs hF0
  rw [← Finset.sum_div, div_lt_iff₀ hF0, zero_mul, Finset.sum_sub_distrib] at hs
  exact sub_neg.mp hs

end Surpyval.MeasureOffsetSquares
