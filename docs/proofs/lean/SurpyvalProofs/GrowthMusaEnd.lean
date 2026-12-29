import SurpyvalProofs.GrowthMusaSteep

/-!
# `MusaOkumoto`: the end of the shapes

Theorem 7 (4) of `docs/proofs/growth.rst`. The times are over the last one, and a system was watched from the time 0, the shortest such up to `e`. `σ = 1 / s` is `c` here.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthMusaEnd

open GrowthRates GrowthEnds GrowthNear GrowthMusa GrowthMusaCover GrowthMusaSteep

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-! ## Three facts on logs -/

lemma log_low {y : ℝ} (hy : 0 ≤ y) : y / (1 + y) ≤ log (1 + y) := by
  have p : 0 < 1 + y := by linarith
  have := one_sub_inv_le_log_of_pos p
  have e : 1 - (1 + y)⁻¹ = y / (1 + y) := by field_simp; ring
  linarith

/-- `log(1 + y) / log(1 + r y)` falls with `y` for `r ≤ 1`. -/
lemma ratio_falls {r : ℝ} (r0 : 0 < r) (r1 : r ≤ 1) : AntitoneOn (fun y => log (1 + y) / log (1 + r * y)) (Ioi 0) := by
  have p : ∀ y ∈ Ioi (0:ℝ), 0 < 1 + y ∧ 0 < 1 + r * y ∧ 0 < log (1 + r * y) := fun y hy => by
    have hy : 0 < y := hy
    have := mul_pos r0 hy
    exact ⟨by linarith, by linarith, log_pos (by linarith)⟩
  have d1 : ∀ y : ℝ, 0 ≤ y → HasDerivAt (fun y => log (1 + y)) (1 / (1 + y)) y := fun y hy => ((hasDerivAt_id y).const_add 1).log (by simp only [id]; linarith)
  have d2 : ∀ y : ℝ, 0 ≤ y → HasDerivAt (fun y => log (1 + r * y)) (r / (1 + r * y)) y := fun y hy => by
    have : 1 + r * y ≠ 0 := by have := mul_nonneg r0.le hy; linarith
    exact ((((hasDerivAt_id y).const_mul r).const_add 1).log this).congr_deriv (by simp)
  -- `(1 + r y) log(1 + r y) ≤ r (1 + y) log(1 + y)`
  have k : ∀ y : ℝ, 0 ≤ y → (1 + r * y) * log (1 + r * y) ≤ r * ((1 + y) * log (1 + y)) := fun y hy => by
    have m : MonotoneOn (fun y => r * ((1 + y) * log (1 + y)) - (1 + r * y) * log (1 + r * y)) (Ici 0) := by
      have d : ∀ y : ℝ, 0 ≤ y → HasDerivAt (fun y => r * ((1 + y) * log (1 + y)) - (1 + r * y) * log (1 + r * y)) (r * (log (1 + y) - log (1 + r * y))) y := fun y hy => by
        have q1 : 1 + y ≠ 0 := by linarith
        have q2 : 1 + r * y ≠ 0 := by have := mul_nonneg r0.le hy; linarith
        refine (((((hasDerivAt_id y).const_add 1).mul (d1 y hy)).const_mul r).sub (((((hasDerivAt_id y).const_mul r).const_add 1)).mul (d2 y hy))).congr_deriv ?_
        simp only [id]; field_simp; ring
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun y hy => (d y hy).continuousAt.continuousWithinAt) (fun y hy => (d y (interior_subset hy)).differentiableAt.differentiableWithinAt) fun y hy => ?_
      have hy : 0 ≤ y := interior_subset hy
      rw [(d y hy).deriv]
      refine mul_nonneg r0.le (sub_nonneg.2 (log_le_log (by have := mul_nonneg r0.le hy; linarith) (by nlinarith)))
    have := m (mem_Ici.2 le_rfl) (mem_Ici.2 hy) hy
    simp only at this; norm_num at this; linarith
  have d : ∀ y ∈ Ioi (0:ℝ), HasDerivAt (fun y => log (1 + y) / log (1 + r * y)) ((1 / (1 + y) * log (1 + r * y) - log (1 + y) * (r / (1 + r * y))) / log (1 + r * y) ^ 2) y := fun y hy =>
    (d1 y (le_of_lt hy)).div (d2 y (le_of_lt hy)) (p y hy).2.2.ne'
  refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun y hy => (d y hy).continuousAt.continuousWithinAt) (fun y hy => (d y (interior_subset hy)).differentiableAt.differentiableWithinAt) fun y hy => ?_
  have hy := interior_subset hy
  obtain ⟨p1, p2, p3⟩ := p y hy
  rw [(d y hy).deriv]
  refine div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg _)
  have := k y (le_of_lt hy)
  have e : 1 / (1 + y) * log (1 + r * y) - log (1 + y) * (r / (1 + r * y)) = ((1 + r * y) * log (1 + r * y) - r * ((1 + y) * log (1 + y))) / ((1 + y) * (1 + r * y)) := by
    rw [div_mul_eq_mul_div, mul_div_assoc', div_sub_div _ _ p1.ne' p2.ne']; congr 1; ring
  rw [e]; exact div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)

/-- `c log(1 + 1 / c)` rises. -/
lemma mul_log_rises : MonotoneOn (fun c : ℝ => c * log (1 + 1 / c)) (Ioi 0) := by
  have d : ∀ c ∈ Ioi (0:ℝ), HasDerivAt (fun c : ℝ => c * log (1 + 1 / c)) (log (1 + 1 / c) - 1 / (c + 1)) c := fun c hc => by
    have hc : 0 < c := hc
    have p : 0 < 1 + 1 / c := by positivity
    refine ((hasDerivAt_id c).mul ((((hasDerivAt_const c (1:ℝ)).div (hasDerivAt_id c) hc.ne').const_add 1).log p.ne')).congr_deriv ?_
    simp only [id, Pi.div_apply]; field_simp; ring
  refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun y hy => (d y hy).continuousAt.continuousWithinAt) (fun y hy => (d y (interior_subset hy)).differentiableAt.differentiableWithinAt) fun c hc => ?_
  have hc := interior_subset hc
  have c0 : 0 < c := hc
  rw [(d c hc).deriv]
  have := log_low (show 0 ≤ 1 / c by positivity)
  have e : 1 / c / (1 + 1 / c) = 1 / (c + 1) := by field_simp
  linarith

/-! ## The bounds of the page -/

/-- The events counted from the time 0, `N₀` of the page. -/
noncomputable def N0 (D : History ι κ σ) : ℝ := ∑ k, if D.l k = 0 then D.n k else 0

/-- The denominator of `u`. -/
noncomputable def den (D : History ι κ σ) (c : ℝ) : ℝ := log (1 + 1 / c) + 1 / from0J D * ∑ j, if D.a j = 0 then 0 else log (D.e j / D.a j)

/-- `u` and `v` of the page. -/
noncomputable def uu (D : History ι κ σ) (e c : ℝ) : ℝ := D.N * e / (c + e) / den D c
noncomputable def vv (D : History ι κ σ) (r c : ℝ) : ℝ := c * ∑ i, D.w i / D.x i + c * (∑ k, if D.l k = 0 then 0 else D.n k / D.l k) + N0 D / log (1 + r / c)

section
variable (h : D.Legal) (hx : ∀ i, 0 < D.x i) (h1 : ∀ j, D.e j ≤ 1) (ha : ∃ j, D.a j = 0) {e r : ℝ} (e0 : 0 < e) (he : ∀ j, D.a j = 0 → e ≤ D.e j) (r0 : 0 < r) (r1 : r ≤ 1) (hr : ∀ k, D.l k = 0 → r ≤ D.r k)
include h ha

lemma J_pos : (0:ℝ) < from0J D := by
  classical
  obtain ⟨j, hj⟩ := ha
  exact_mod_cast Finset.card_pos.2 ⟨j, by simp [hj]⟩

omit ha in
lemma late_logs : 0 ≤ ∑ j, if D.a j = 0 then 0 else log (D.e j / D.a j) := Finset.sum_nonneg fun j _ => by
  split_ifs with hj
  · exact le_rfl
  · have a0 : 0 < D.a j := lt_of_le_of_ne (h.a_nonneg j) (Ne.symm hj)
    exact log_nonneg (by rw [le_div_iff₀ a0]; linarith [h.a_lt j])

lemma den_pos {c : ℝ} (hc : 0 < c) : 0 < den D c := by
  have := J_pos h ha
  have := late_logs h
  have : 0 < log (1 + 1 / c) := log_pos (by have : 0 < 1 / c := by positivity
                                            linarith)
  unfold den; positivity

omit ha in
lemma N0_nonneg : 0 ≤ N0 D := Finset.sum_nonneg fun k _ => by split_ifs <;> [exact (h.n_pos k).le; exact le_rfl]

include h1

/-- All the time watched, at `c`. -/
lemma watched_le {c : ℝ} (hc : 0 < c) : ∑ j, lam (D.a j) (D.e j) c ≤ from0J D * den D c := by
  classical
  have J0 := J_pos h ha
  have e1 : (from0J D : ℝ) * den D c = ∑ j, ((if D.a j = 0 then log (1 + 1 / c) else 0) + if D.a j = 0 then 0 else log (D.e j / D.a j)) := by
    unfold den
    rw [Finset.sum_add_distrib, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    unfold from0J at J0 ⊢
    field_simp
  rw [e1]
  refine Finset.sum_le_sum fun j _ => ?_
  have ej := (h.a_nonneg j).trans_lt (h.a_lt j)
  unfold lam
  split_ifs with hj
  · rw [hj, add_zero, add_zero]
    refine log_le_log (by positivity) ?_
    have : (c + D.e j) / c = 1 + D.e j / c := by field_simp
    rw [this]; have := div_le_div_of_nonneg_right (h1 j) hc.le; linarith
  · have a0 : 0 < D.a j := lt_of_le_of_ne (h.a_nonneg j) (Ne.symm hj)
    rw [zero_add]
    refine log_le_log (by positivity) ?_
    rw [div_le_div_iff₀ (by positivity) a0]; nlinarith [h.a_lt j]

include hx he r0 hr e0

/-- The slope in `σ`, times `σ`, is at least `u - v`. -/
lemma slope_ge {c : ℝ} (hc : 0 < c) : uu D e c - vv D r c ≤ c * (steepC1 D c - steepD1 D c) := by
  classical
  have J0 := J_pos h ha
  have dp := den_pos h ha hc
  have a : c * ∑ i, D.w i * (1 / (c + D.x i)) ≤ c * ∑ i, D.w i / D.x i := by
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => ?_) hc.le
    rw [mul_one_div]; exact div_le_div_of_nonneg_left (h.w_pos i).le (hx i) (by linarith)
  have b : c * ∑ k, D.n k * (lam1 (D.l k) (D.r k) c / lam (D.l k) (D.r k) c) ≤ c * (∑ k, if D.l k = 0 then 0 else D.n k / D.l k) + N0 D / log (1 + r / c) := by
    have lr : 0 < log (1 + r / c) := log_pos (by have : 0 < r / c := by positivity
                                                 linarith)
    unfold N0
    rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_div, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun k _ => ?_
    have l0 := h.l_nonneg k
    have hlr := h.l_lt k
    have p1 : 0 < c + D.l k := by linarith
    have p2 : 0 < c + D.r k := by linarith
    have lp := lam_pos p1 hlr
    have e1 : lam1 (D.l k) (D.r k) c = (D.r k - D.l k) / ((c + D.l k) * (c + D.r k)) := by unfold lam1; field_simp; ring
    split_ifs with hk
    · rw [mul_zero, zero_add]
      have e2 : c * lam1 (D.l k) (D.r k) c ≤ 1 := by
        rw [e1, hk, ← mul_div_assoc, div_le_one (by positivity)]; nlinarith
      have e3 : log (1 + r / c) ≤ lam (D.l k) (D.r k) c := by
        unfold lam; rw [hk, add_zero]
        refine log_le_log (by positivity) ?_
        have : (c + D.r k) / c = 1 + D.r k / c := by field_simp
        rw [this]; have := div_le_div_of_nonneg_right (hr k hk) hc.le; linarith
      calc c * (D.n k * (lam1 (D.l k) (D.r k) c / lam (D.l k) (D.r k) c)) = D.n k * (c * lam1 (D.l k) (D.r k) c / lam (D.l k) (D.r k) c) := by ring
        _ ≤ D.n k * (1 / log (1 + r / c)) := mul_le_mul_of_nonneg_left (div_le_div₀ zero_le_one e2 lr e3) (h.n_pos k).le
        _ = _ := by ring
    · have l1 : 0 < D.l k := lt_of_le_of_ne l0 (Ne.symm hk)
      rw [zero_div, add_zero]
      refine mul_le_mul_of_nonneg_left ?_ hc.le
      rw [div_eq_mul_one_div (D.n k)]
      refine mul_le_mul_of_nonneg_left ?_ (h.n_pos k).le
      rw [div_le_iff₀ lp]
      have y0 : 0 ≤ (D.r k - D.l k) / (c + D.l k) := div_nonneg (by linarith) p1.le
      have low := log_low y0
      have e2 : 1 + (D.r k - D.l k) / (c + D.l k) = (c + D.r k) / (c + D.l k) := by field_simp; ring
      rw [e2] at low
      have e3 : (D.r k - D.l k) / (c + D.l k) / ((c + D.r k) / (c + D.l k)) = (D.r k - D.l k) / (c + D.r k) := by field_simp
      rw [e3] at low
      have low : (D.r k - D.l k) / (c + D.r k) ≤ lam (D.l k) (D.r k) c := low
      calc lam1 (D.l k) (D.r k) c = 1 / (c + D.l k) * ((D.r k - D.l k) / (c + D.r k)) := by rw [e1]; field_simp
        _ ≤ 1 / D.l k * lam (D.l k) (D.r k) c := mul_le_mul (one_div_le_one_div_of_le l1 (by linarith)) low (div_nonneg (by linarith) p2.le) (by positivity)
  have d : uu D e c ≤ c * (D.N * ((∑ j, lam1 (D.a j) (D.e j) c) / ∑ j, lam (D.a j) (D.e j) c)) := by
    obtain ⟨j0, hj0⟩ := ha
    have sp : 0 < ∑ j, lam (D.a j) (D.e j) c := Finset.sum_pos (fun j _ => lam_pos (by linarith [h.a_nonneg j]) (h.a_lt j)) ⟨j0, Finset.mem_univ j0⟩
    have num : from0J D * (e / (c + e)) ≤ c * ∑ j, lam1 (D.a j) (D.e j) c := by
      rw [Finset.mul_sum]
      unfold from0J
      rw [← nsmul_eq_mul, ← Finset.sum_const]
      refine (Finset.sum_le_sum fun j hj => ?_).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun j _ _ => ?_)
      · have hj : D.a j = 0 := (Finset.mem_filter.1 hj).2
        have ej := he j hj
        have : 0 < D.e j := e0.trans_le ej
        unfold lam1; rw [hj, add_zero]
        have : c * (1 / c - 1 / (c + D.e j)) = D.e j / (c + D.e j) := by field_simp; ring
        rw [this, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
      · have a0 := h.a_nonneg j
        have := h.a_lt j
        exact mul_nonneg hc.le (sub_nonneg.2 (one_div_le_one_div_of_le (by linarith) (by linarith)))
    have w := watched_le h h1 ⟨j0, hj0⟩ hc
    unfold uu
    rw [div_le_iff₀ dp]
    have N := h.N_pos
    have : D.N * e / (c + e) * (∑ j, lam (D.a j) (D.e j) c) ≤ c * D.N * (∑ j, lam1 (D.a j) (D.e j) c) * den D c := by
      calc D.N * e / (c + e) * (∑ j, lam (D.a j) (D.e j) c) ≤ D.N * e / (c + e) * (from0J D * den D c) := mul_le_mul_of_nonneg_left w (by positivity)
        _ = D.N * (from0J D * (e / (c + e))) * den D c := by ring
        _ ≤ D.N * (c * ∑ j, lam1 (D.a j) (D.e j) c) * den D c := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left num N.le) dp.le
        _ = _ := by ring
    calc D.N * e / (c + e) = D.N * e / (c + e) * (∑ j, lam (D.a j) (D.e j) c) / ∑ j, lam (D.a j) (D.e j) c := by field_simp
      _ ≤ c * D.N * (∑ j, lam1 (D.a j) (D.e j) c) * den D c / ∑ j, lam (D.a j) (D.e j) c := div_le_div_of_nonneg_right this sp.le
      _ = _ := by ring
  unfold vv steepC1 steepD1
  linarith

include r1

/-- **Theorem 7 (4)** of growth.rst, the first bound: if `u > v` at `S`, `P` at every `σ` up to `S` is at most that at `S`. -/
theorem musa_end {S c : ℝ} (hS : 0 < S) (huv : vv D r S < uu D e S) (hc : 0 < c) (hcS : c ≤ S) : profile D (steep c) ≤ profile D (steep S) := by
  -- `u > v` at every `σ` up to `S`
  have all : ∀ t, 0 < t → t ≤ S → vv D r t < uu D e t := fun t ht htS => by
    have d1 := den_pos h ha ht
    have d2 := den_pos h ha hS
    have L := late_logs h
    have J0 := J_pos h ha
    set Q := 1 / (from0J D : ℝ) * ∑ j, if D.a j = 0 then 0 else log (D.e j / D.a j) with hQ
    have Q0 : 0 ≤ Q := by positivity
    have ed : ∀ t, den D t = log (1 + 1 / t) + Q := fun t => rfl
    have l1 : 0 < log (1 + r / t) := log_pos (by have : 0 < r / t := by positivity
                                                 linarith)
    have l2 : 0 < log (1 + r / S) := log_pos (by have : 0 < r / S := by positivity
                                                 linarith)
    have l12 : log (1 + r / S) ≤ log (1 + r / t) := log_le_log (by positivity) (by have := div_le_div_of_nonneg_left r0.le ht htS; linarith)
    unfold uu at huv ⊢
    rw [lt_div_iff₀ d2] at huv
    rw [lt_div_iff₀ d1]
    -- the left side rises
    have m1 : t * den D t ≤ S * den D S := by
      have := mul_log_rises (show t ∈ Ioi (0:ℝ) from ht) (show S ∈ Ioi (0:ℝ) from hS) htS
      simp only at this
      rw [ed, ed]; nlinarith
    have m2 : den D t / log (1 + r / t) ≤ den D S / log (1 + r / S) := by
      have q := ratio_falls r0 r1 (show 1 / S ∈ Ioi (0:ℝ) from by show 0 < 1 / S; positivity) (show 1 / t ∈ Ioi (0:ℝ) from by show 0 < 1 / t; positivity) (one_div_le_one_div_of_le ht htS)
      simp only [mul_one_div] at q
      rw [ed, ed, add_div, add_div]
      have := div_le_div_of_nonneg_left Q0 l2 l12
      linarith
    have w0 : 0 ≤ ∑ i, D.w i / D.x i := Finset.sum_nonneg fun i _ => (div_pos (h.w_pos i) (hx i)).le
    have k0 : 0 ≤ ∑ k, if D.l k = 0 then 0 else D.n k / D.l k := Finset.sum_nonneg fun k _ => by
      split_ifs with hk
      · exact le_rfl
      · exact div_nonneg (h.n_pos k).le (h.l_nonneg k)
    have m : vv D r t * den D t ≤ vv D r S * den D S := by
      unfold vv
      have a1 := mul_le_mul_of_nonneg_right m1 (add_nonneg w0 k0)
      have a2 := mul_le_mul_of_nonneg_left m2 (N0_nonneg h)
      have e1 : ∀ t : ℝ, (t * ∑ i, D.w i / D.x i + t * (∑ k, if D.l k = 0 then 0 else D.n k / D.l k) + N0 D / log (1 + r / t)) * den D t = t * den D t * (∑ i, D.w i / D.x i + ∑ k, if D.l k = 0 then 0 else D.n k / D.l k) + N0 D * (den D t / log (1 + r / t)) := fun t => by ring
      rw [e1, e1]; linarith
    refine m.trans_lt (huv.trans_le ?_)
    have := h.N_pos
    exact div_le_div_of_nonneg_left (by positivity) (by positivity) (by linarith)
  have fine : ∀ t : ℝ, 0 < t → Fine D t := fun t ht => Or.inl ht
  have mono : MonotoneOn (fun t => steepC D t - steepD D t) (Icc c S) := by
    have d := fun t (ht : t ∈ Icc c S) => (steep_slopes h hx (fine t (hc.trans_le ht.1))).1.sub (steep_slopes h hx (fine t (hc.trans_le ht.1))).2
    refine monotoneOn_of_deriv_nonneg (convex_Icc c S) (fun t ht => (d t ht).continuousAt.continuousWithinAt) (fun t ht => (d t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    have t0 := hc.trans_le ht.1
    have e1 : deriv (fun t => steepC D t - steepD D t) t = steepC1 D t - steepD1 D t := (d t ht).deriv
    rw [e1]
    have := slope_ge h hx h1 ha e0 he r0 hr t0
    have := all t t0 ht.2
    exact (pos_of_mul_pos_right (show 0 < t * (steepC1 D t - steepD1 D t) by linarith) t0.le).le
  rw [steep_parts h hx (fine c hc), steep_parts h hx (fine S hS)]
  exact mono ⟨le_rfl, hcS⟩ ⟨hcS, le_rfl⟩ hcS

/-- **Theorem 7 (4)** of growth.rst, the second bound, in any case. -/
theorem musa_end_any (he1 : e ≤ 1) {S c : ℝ} (hS : 0 < S) (hc : 0 < c) (hcS : c ≤ S) :
    profile D (steep c) ≤ -(∑ i, D.w i * log (D.x i)) + (∑ k, if D.l k = 0 then 0 else D.n k * log (log (D.r k / D.l k))) + N0 D * log (log (1 + 1 / S) / log (1 + e / S)) - (D.N - N0 D) * log (log (1 + e / S)) - D.N * log (from0J D) := by
  classical
  have J0 := J_pos h ha
  have rk : ∀ k, D.r k ≤ 1 := fun k => by obtain ⟨j, -, h2⟩ := h.k_in k; exact h2.trans (h1 j)
  have lp : ∀ {q t : ℝ}, 0 < q → 0 < t → 0 < log (1 + q / t) := fun hq ht => log_pos (by have := div_pos hq ht; linarith)
  rw [steep_parts h hx (Or.inl hc)]
  -- the failures
  have a : -(∑ i, D.w i * log (c + D.x i)) ≤ -(∑ i, D.w i * log (D.x i)) := neg_le_neg (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (hx i) (by linarith)) (h.w_pos i).le)
  -- the counts
  have b : ∑ k, D.n k * log (lam (D.l k) (D.r k) c) ≤ (∑ k, if D.l k = 0 then 0 else D.n k * log (log (D.r k / D.l k))) + N0 D * log (log (1 + 1 / c)) := by
    unfold N0
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun k _ => ?_
    have l0 := h.l_nonneg k
    have hlr := h.l_lt k
    have p := lam_pos (show 0 < c + D.l k by linarith) hlr
    split_ifs with hk
    · rw [zero_add]
      refine mul_le_mul_of_nonneg_left (log_le_log p ?_) (h.n_pos k).le
      unfold lam; rw [hk, add_zero]
      refine log_le_log (div_pos (by linarith) hc) ?_
      have : (c + D.r k) / c = 1 + D.r k / c := by field_simp
      rw [this]; have := div_le_div_of_nonneg_right (rk k) hc.le; linarith
    · have l1 : 0 < D.l k := lt_of_le_of_ne l0 (Ne.symm hk)
      rw [zero_mul, add_zero]
      refine mul_le_mul_of_nonneg_left (log_le_log p ?_) (h.n_pos k).le
      unfold lam
      refine log_le_log (div_pos (by linarith) (by linarith)) ?_
      rw [div_le_div_iff₀ (by linarith) l1]; nlinarith
  -- the time watched
  have w : log (from0J D) + log (log (1 + e / c)) ≤ log (∑ j, lam (D.a j) (D.e j) c) := by
    rw [← log_mul J0.ne' (lp e0 hc).ne']
    refine log_le_log (mul_pos J0 (lp e0 hc)) ?_
    unfold from0J
    rw [← nsmul_eq_mul, ← Finset.sum_const]
    refine (Finset.sum_le_sum fun j hj => ?_).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun j _ _ => (lam_pos (by linarith [h.a_nonneg j]) (h.a_lt j)).le)
    have hj : D.a j = 0 := (Finset.mem_filter.1 hj).2
    unfold lam; rw [hj, add_zero]
    refine log_le_log (by positivity) ?_
    have : (c + D.e j) / c = 1 + D.e j / c := by field_simp
    rw [this]; have := div_le_div_of_nonneg_right (he j hj) hc.le; linarith
  have w := mul_le_mul_of_nonneg_left w h.N_pos.le
  -- both of the others at `S`
  have N1 : 0 ≤ D.N - N0 D := by
    have : N0 D ≤ ∑ k, D.n k := Finset.sum_le_sum fun k _ => by split_ifs <;> linarith [h.n_pos k]
    have : 0 ≤ ∑ i, D.w i := Finset.sum_nonneg fun i _ => (h.w_pos i).le
    unfold History.N; linarith
  have q1 : log (log (1 + e / S)) ≤ log (log (1 + e / c)) := log_le_log (lp e0 hS) (log_le_log (by positivity) (by have := div_le_div_of_nonneg_left e0.le hc hcS; linarith))
  have q2 : log (log (1 + 1 / c)) - log (log (1 + e / c)) ≤ log (log (1 + 1 / S) / log (1 + e / S)) := by
    rw [← log_div (lp one_pos hc).ne' (lp e0 hc).ne']
    refine log_le_log (div_pos (lp one_pos hc) (lp e0 hc)) ?_
    have q := ratio_falls e0 he1 (show 1 / S ∈ Ioi (0:ℝ) from by show 0 < 1 / S; positivity) (show 1 / c ∈ Ioi (0:ℝ) from by show 0 < 1 / c; positivity) (one_div_le_one_div_of_le hc hcS)
    simpa only [mul_one_div] using q
  have q1 := mul_le_mul_of_nonneg_left q1 N1
  have q2 := mul_le_mul_of_nonneg_left q2 (N0_nonneg h)
  unfold steepC steepD
  linarith

end

end Surpyval.GrowthMusaEnd

#print axioms Surpyval.GrowthMusaSteep.growth_steep_ceiling
#print axioms Surpyval.GrowthMusaEnd.musa_end
#print axioms Surpyval.GrowthMusaEnd.musa_end_any
