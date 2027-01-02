import SurpyvalProofs.MeasureOffsetWindowSquaresFloor

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: from a slope to a step

What is between Theorem 47 and the third and the fourth step of Theorem 48 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"), "a third or a fourth step is made when a slope
has one sign all over it".

* `cell_rises_by_slope`: if the slope of `S` by a number is `m > 0` or more at each point inside the cell, `S` rises strictly with it all over the cell, its sides too, and the slope at the lower face is above 0 unless
  that is at `h = 0` or `s = s⁻`.
* `cell_falls_by_slope`: the same for a slope of `-m` or less, and the upper face.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ} {m : ℝ} {j : Fin 3}

/-- A function of the box that grows along a side by `m` or more inside the cell does so all over it. -/
lemma grow_by_slope {S : ℝ × ℝ × ℝ → ℝ} (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (cont : ∀ y, K.Has y → ContinuousWithinAt S box (K.point y))
    (sl : ∀ y, Inner K.lo K.top y → ∃ d, m ≤ d ∧ HasDerivAt (fun t => S (K.point (Function.update y j t))) d (y j)) (hy : K.Has y) {t : ℝ} (h : y j ≤ t) (ht : t ≤ K.top j) :
    m * (t - y j) ≤ S (K.point (Function.update y j t)) - S (K.point y) := by
  rcases h.eq_or_lt with rfl | h
  · rw [Function.update_eq_self]; simp
  have hy' := (V.has_iff hK).mp hy
  have hz : K.Has (Function.update y j t) := Cell.has_update hy ((hy j).1.trans h.le) (by rw [V.top_is hK j]; exact WithTop.coe_le_coe.mpr ht)
  obtain ⟨T1, N1⟩ := toward_point V hK hy
  obtain ⟨T2, N2⟩ := toward_point V hK hz
  set o := middle K.lo K.top with ho
  have lim : Tendsto (fun r : ℝ => m * (r * (t - y j))) (𝓝[<] 1) (𝓝 (m * (t - y j))) := by
    have : Continuous fun r : ℝ => m * (r * (t - y j)) := by fun_prop
    have := this.tendsto 1
    rw [one_mul] at this; exact this.mono_left nhdsWithin_le_nhds
  refine le_of_tendsto_of_tendsto lim (((cont _ hz).tendsto.comp T2).sub ((cont _ hy).tendsto.comp T1)) ?_
  filter_upwards [N1, N2, mem_nhdsWithin_of_mem_nhds (lt_mem_nhds (zero_lt_one (α := ℝ)))] with r h1 h2 r0
  have r0 : 0 < r := r0
  simp only [Function.comp_apply]
  set x := o + r • (y - o) with hx
  set x' := o + r • (Function.update y j t - o) with hx'
  have e : x' = Function.update x j (x' j) := by
    ext l
    rcases eq_or_ne l j with rfl | n
    · rw [Function.update_self]
    · rw [Function.update_of_ne n]; simp only [hx, hx', Pi.add_apply, Pi.smul_apply, Pi.sub_apply, Function.update_of_ne n]
  have gap : x' j - x j = r * (t - y j) := by simp only [hx, hx', Pi.add_apply, Pi.smul_apply, Pi.sub_apply, Function.update_self, smul_eq_mul]; ring
  have lt : x j ≤ x' j := by have := mul_pos r0 (sub_pos.mpr h); linarith
  -- between the two points the way is inside the cell
  have way : ∀ q ∈ Icc (x j) (x' j), Inner K.lo K.top (Function.update x j q) := fun q hq l => by
    rcases eq_or_ne l j with rfl | n
    · rw [Function.update_self]
      rcases h1.2.2 l with ⟨e1, e2⟩ | ⟨e1, e2⟩
      · have := (hy' l).1; exact absurd (lt_of_le_of_lt this h) (not_lt.mpr (by rw [e1]; exact ht))
      · rcases h2.2.2 l with ⟨e3, -⟩ | ⟨-, e4⟩
        · exact absurd (e1.trans e2) (by rw [e3]; exact lt_irrefl _)
        · exact Or.inr ⟨e1.trans_le hq.1, hq.2.trans_lt e4⟩
    · rw [Function.update_of_ne n]; exact h1.2.2 l
  have der : ∀ q ∈ Icc (x j) (x' j), ∃ d, m ≤ d ∧ HasDerivAt (fun t => S (K.point (Function.update x j t))) d q := fun q hq => by
    obtain ⟨d, hd, D⟩ := sl _ (way q hq)
    simp only [Function.update_idem, Function.update_self] at D
    exact ⟨d, hd, D⟩
  have key := (convex_Icc (x j) (x' j)).mul_sub_le_image_sub_of_le_deriv (f := fun t => S (K.point (Function.update x j t))) (C := m)
    (fun q hq => by obtain ⟨d, -, D⟩ := der q hq; exact D.continuousAt.continuousWithinAt)
    (fun q hq => by obtain ⟨d, -, D⟩ := der q (interior_subset hq); exact D.differentiableAt.differentiableWithinAt)
    (fun q hq => by obtain ⟨d, hd, D⟩ := der q (interior_subset hq); rw [D.deriv]; exact hd) (x j) ⟨le_rfl, lt⟩ (x' j) ⟨lt, le_rfl⟩ lt
  rw [gap] at key
  simp only [Function.update_eq_self] at key
  rw [← e] at key; exact key

/-- `S` along `c` is smooth at a point that is not in `Z`, but for `c = 1` in a slow cell. -/
lemma smooth_by_rate_there (hp : Placed u w p a b k) (V : K.Valid u a k) (hy : K.Has y) (hq : Good a (K.point y)) (h : K.piece.kind = .slow → y 1 < 1) :
    DifferentiableAt ℝ (fun t => sumAt u w p a b k (K.point (Function.update y 1 t))) (y 1) := by
  obtain ⟨⟨h0, c0⟩, l1, l2, s0, s1⟩ := V.within hy
  rcases (V.in_box hy).2.1.eq_or_lt with z | z
  swap
  · exact smooth_by_rate hp s0 s1 z
  have z : K.piece.kind.rate (y 1) (y 2) = 0 := z.symm
  cases hk : K.piece.kind with
  | fast =>
    rw [hk] at z
    have z : y 1 + y 2 = 0 := z
    have z1 : y 1 = 0 := by linarith
    have z2 : y 2 = 0 := by linarith
    have e : K.point y = (y 0, 0, 0) := by simp [Cell.point, hk, Kind.rate, z1, z2]
    rw [e] at hq
    have ca : ∀ i, Clear 0 (a i) := fun i => by obtain ⟨y, e, _⟩ := not_passed (hq.ahead rfl i); rw [e]; simp [Clear]
    have C := (squares_smooth_in_law hp hq (by simp) ca).differentiableAt one_ne_zero
    have f : (fun t => sumAt u w p a b k (K.point (Function.update y 1 t))) = fun t => sumAt u w p a b k (y 0, t, 0) := funext fun t => by
      rw [point_rate, hk, z2]; simp [Kind.rate]
    rw [f, z1]
    exact DifferentiableAt.comp (g := fun q : ℝ × ℝ => seenSquares u w p a b k (y 0) q.1 q.2) (f := fun t : ℝ => ((t, 0) : ℝ × ℝ)) (0 : ℝ) C (by fun_prop)
  | slow =>
    rw [hk] at z
    have z : (1 - y 1) * y 2 = 0 := z
    have z2 : y 2 = 0 := (mul_eq_zero.mp z).resolve_left (by have := h hk; linarith)
    have f : (fun t => sumAt u w p a b k (K.point (Function.update y 1 t))) = fun _ => sumAt u w p a b k (y 0, 0, 0) := funext fun t => by
      rw [point_rate, hk, z2]; simp [Kind.rate]
    rw [f]; exact differentiableAt_const _
  | passed =>
    exact absurd ⟨z, k, (V.fits.kind.mp hk).mono (fun r hr => (hp.start_pos k r hr).le) l1⟩ hq.2

/-- **From the slopes inside a cell to a third step.** -/
theorem cell_rises_by_slope (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (nz : K.NoZed a) (side : (K.lo j : WithTop ℝ) < K.hi j) (hm : 0 < m)
    (sl : ∀ y, Inner K.lo K.top y → ∃ d, m ≤ d ∧ HasDerivAt (fun t => sumAt u w p a b k (K.point (Function.update y j t))) d (y j)) :
    K.Rises (sumAt u w p a b k) j ∧ (¬K.LowEnd j → K.SlopeUp (sumAt u w p a b k) j) := by
  have good : ∀ y, K.Has y → Good a (K.point y) := fun y hy => ⟨V.in_box hy, nz y hy⟩
  have grow := fun (y : Fin 3 → ℝ) (hy : K.Has y) (t : ℝ) => grow_by_slope (S := sumAt u w p a b k) V hK (fun y hy => seenSquares_continuous hp (good y hy)) sl hy (t := t)
  have top := V.top_is hK j
  refine ⟨fun y hy t h1 h2 => ?_, fun ends y hy at_ => ?_⟩
  · have := grow y hy t h1.le (by rw [top] at h2; exact WithTop.coe_le_coe.mp h2)
    have := mul_pos hm (sub_pos.mpr h1); linarith
  obtain ⟨⟨h0, c0⟩, l1, l2, s0, s1⟩ := V.within hy
  have lt : y j < K.top j := by rw [top, ← at_] at side; exact WithTop.coe_lt_coe.mp side
  have D : DifferentiableAt ℝ (fun t => sumAt u w p a b k (K.point (Function.update y j t))) (y j) := by
    fin_cases j
    · exact smooth_by_height
    · refine smooth_by_rate_there hp V hy (good y hy) fun hk => ?_
      have := side.trans_le (V.slow hk); rw [← at_] at this; exact WithTop.coe_lt_coe.mp this
    · refine smooth_by_place hp V (good y hy) ?_ ?_
      · exact lt_of_le_of_ne l1 fun e => ends (Or.inr ⟨rfl, at_.symm.trans e.symm⟩)
      · have := side.trans_le V.high; rw [← at_] at this; exact WithTop.coe_lt_coe.mp this
  refine ⟨_, hm.trans_le ?_, D.hasDerivAt.hasDerivWithinAt⟩
  have lim := (hasDerivWithinAt_iff_tendsto_slope' (s := Ioi (y j)) (by simp)).mp D.hasDerivAt.hasDerivWithinAt
  refine ge_of_tendsto lim ?_
  filter_upwards [Ioc_mem_nhdsGT lt] with t ht
  have g := grow y hy t ht.1.le ht.2
  rw [slope_def_field, Function.update_eq_self, le_div_iff₀ (sub_pos.mpr ht.1)]; exact g

/-- **And to a fourth.** -/
theorem cell_falls_by_slope (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (nz : K.NoZed a) (side : (K.lo j : WithTop ℝ) < K.hi j) (hm : 0 < m)
    (sl : ∀ y, Inner K.lo K.top y → ∃ d, d ≤ -m ∧ HasDerivAt (fun t => sumAt u w p a b k (K.point (Function.update y j t))) d (y j)) :
    K.Falls (sumAt u w p a b k) j ∧ (¬K.HighEnd j → K.SlopeDown (sumAt u w p a b k) j) := by
  have good : ∀ y, K.Has y → Good a (K.point y) := fun y hy => ⟨V.in_box hy, nz y hy⟩
  have grow := fun (y : Fin 3 → ℝ) (hy : K.Has y) (t : ℝ) => grow_by_slope (S := fun q => -sumAt u w p a b k q) V hK (fun y hy => (seenSquares_continuous hp (good y hy)).neg)
    (fun y hy => by obtain ⟨d, hd, D⟩ := sl y hy; exact ⟨-d, by linarith, D.neg⟩) hy (t := t)
  have top := V.top_is hK j
  refine ⟨fun y hy t h1 h2 => ?_, fun ends y hy at_ => ?_⟩
  · have := grow y hy t h1.le (by rw [top] at h2; exact WithTop.coe_le_coe.mp h2)
    have := mul_pos hm (sub_pos.mpr h1); linarith
  obtain ⟨⟨h0, c0⟩, l1, l2, s0, s1⟩ := V.within hy
  have at' : y j = K.top j := by rw [top] at at_; exact WithTop.coe_injective at_
  have lt : K.lo j < y j := by rw [← at_] at side; exact WithTop.coe_lt_coe.mp side
  have D : DifferentiableAt ℝ (fun t => sumAt u w p a b k (K.point (Function.update y j t))) (y j) := by
    fin_cases j
    · exact smooth_by_height
    · refine smooth_by_rate_there hp V hy (good y hy) fun hk => ?_
      refine lt_of_le_of_ne (V.slow_le hy hk) fun e => ends (Or.inr ⟨rfl, hk, ?_⟩)
      rw [show ((⟨1, by decide⟩ : Fin 3)) = 1 from rfl] at at_; rw [← at_, e]; rfl
    · refine smooth_by_place hp V (good y hy) (V.low.trans_lt lt) (lt_of_le_of_ne l2 fun e => ends (Or.inl ⟨rfl, ?_⟩))
      rw [← e]; exact at_.symm
  refine ⟨_, lt_of_le_of_lt ?_ (neg_neg_of_pos hm), D.hasDerivAt.hasDerivWithinAt⟩
  have lim := (hasDerivWithinAt_iff_tendsto_slope' (s := Iio (y j)) (by simp)).mp D.hasDerivAt.hasDerivWithinAt
  refine le_of_tendsto lim ?_
  filter_upwards [Ico_mem_nhdsLT lt] with t ht
  have hx := Cell.has_update (j := j) hy ht.1 ((WithTop.coe_le_coe.mpr ht.2.le).trans (hy j).2)
  have g := grow _ hx (y j) (by rw [Function.update_self]; exact ht.2.le) at'.le
  simp only [Function.update_self, Function.update_idem, Function.update_eq_self] at g
  rw [slope_def_field, Function.update_eq_self, div_le_iff_of_neg (sub_neg.mpr ht.2)]; linarith

end Surpyval.MeasureOffsetWindowSquares
