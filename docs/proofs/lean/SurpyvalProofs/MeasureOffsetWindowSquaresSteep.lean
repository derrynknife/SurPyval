import SurpyvalProofs.MeasureOffsetWindowSquaresFit
import SurpyvalProofs.MeasureOffsetSquaresFar

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: steep laws, and the pivot

Theorem 45 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

* **Part 1**, `steep_laws_seen`: at a law with `h > 0` and `λ ≥ Λ > 0` `S` is at least `steepLeast`, the least of the numbers of the page over `m = 0, ..., n` and the two cases. The points are in the order of
  their ages (two can be equal). `steep_laws_any_order`: the same for points numbered by any such order. `leastAt` and `mostAt` are the `B i` and the `T i`; `chance_least` and `chance_most` say what they bound.
* **Part 2**, `pivot_least`: `F k ≥ 1 - exp (-h)`, and it is this without an end; `pivot_low` and `pivot_off`: so `S > f`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N placeAt halfGap after_the_first square_over square_under log_hazard_rises)
open MeasureWindowSquares (gone gone_pos gone_zero gone_mono gone_nonneg gone_lt_one)
open MeasureWindowCorners (byShare byShare_mono_left byShare_of_pos)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The chances by the cumulative hazard -/

/-- **`B i(H)`**: `1 - exp (-H (1 - exp (-Λ (u(a) - u))))`, and `1 - exp (-H)` without a start. -/
noncomputable def leastAt (Λ u : ℝ) (a : WithTop ℝ) (H : ℝ) : ℝ :=
  match a with
  | ⊤ => gone H
  | (z : ℝ) => gone (H * (1 - exp (-(Λ * (z - u)))))

/-- **`T i(H)`**: `1 - exp (-H)` without an end, and else `(1 - exp (-H)) / (1 - exp (-H exp (Λ (u - u(b)))))`. -/
noncomputable def mostAt (Λ u : ℝ) (b : WithBot ℝ) (H : ℝ) : ℝ :=
  match b with
  | ⊥ => gone H
  | (c : ℝ) => gone H / gone (H * exp (Λ * (u - c)))

/-- The cumulative hazard `H` of the law at the place `y`: `h e(y) / (1 - e(a k))`. -/
noncomputable def cumAt (v : ℝ) (A : WithTop ℝ) (h l s y : ℝ) : ℝ := h * hazardAt v y l s / (1 - hazardFrom v l s A)

section One

variable {v u h l s Λ : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ}

lemma cumAt_from_zero (hh : 0 ≤ h) (hl : 0 < l) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) {y : ℝ} : 0 ≤ cumAt v A h l s y :=
  div_nonneg (mul_nonneg hh hazardAt_from_zero) (pivot_pos hl hv hA).le

/-- Between two ages after the offset the log of `H` rises by `Λ` times the way between their places or more. -/
lemma cumAt_rises (hh : 0 ≤ h) (hl : 0 < l) (hΛ : Λ ≤ l) (s0 : 0 ≤ s) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) {y z : ℝ} (y0 : 0 ≤ y) (hyz : y ≤ z) :
    cumAt v A h l s z * exp (Λ * (z - y)) ≤ cumAt v A h l s y := by
  have P := pivot_pos hl hv hA
  rcases lt_or_ge (s * z) 1 with hz | hz
  · have r := log_hazard_rises (b := 0) hv y0 hyz s0 hz hl.le hΛ
    rw [cumAt, cumAt, hazardAt_in hz, hazardAt_in (proper_before s0 hyz hz), div_mul_eq_mul_div, mul_assoc, ← exp_add]
    refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) hh) P.le
    linarith
  · rw [cumAt, hazardAt_out hz, mul_zero, zero_div, zero_mul]; exact cumAt_from_zero hh hl hv hA

/-- `D = h ρ` is `H` at the age less `H` at the start. -/
lemma height_by_cum (hl : l ≠ 0) (y : ℝ) : h * ratioTo v A a y l s = cumAt v A h l s y - h * hazardFrom v l s a / (1 - hazardFrom v l s A) := by
  rw [ratio_of_ne hl, cumAt]; ring

lemma start_cum (hh : 0 ≤ h) (hl : 0 < l) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) : 0 ≤ h * hazardFrom v l s a / (1 - hazardFrom v l s A) := by
  refine div_nonneg (mul_nonneg hh ?_) (pivot_pos hl hv hA).le
  cases a with
  | top => exact le_rfl
  | coe z => exact hazardAt_from_zero

/-- **`F ≥ B(H)`** at an age that is not reached. -/
theorem chance_least (hh : 0 < h) (hl : 0 < l) (hΛ : Λ ≤ l) (s0 : 0 ≤ s) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) (u0 : 0 ≤ u) (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ))
    (hu : s * u < 1) : leastAt Λ u a (cumAt v A h l s u) ≤ seenChance v A u a b h l s := by
  have H0 := cumAt_from_zero (y := u) hh.le hl hv hA
  have D : leastAt Λ u a (cumAt v A h l s u) ≤ gone (h * ratioTo v A a u l s) := by
    rw [height_by_cum hl.ne']
    cases a with
    | top => simp [leastAt, hazardFrom_top]
    | coe z =>
      refine gone_mono ?_
      have r := cumAt_rises hh.le hl hΛ s0 hv hA u0 (WithTop.coe_lt_coe.mp ha).le
      have e : cumAt v A h l s z = h * hazardFrom v l s (z : WithTop ℝ) / (1 - hazardFrom v l s A) := rfl
      rw [← e]
      have := mul_le_mul_of_nonneg_right r (exp_pos (-(Λ * (z - u)))).le
      rw [mul_assoc, ← exp_add, add_neg_cancel, exp_zero, mul_one] at this
      linarith
  refine D.trans ?_
  have rp := ratio_above (A := A) (a := a) hl.le hv hu hA ha fun e => absurd e hl.ne'
  cases b with
  | bot => rw [chance_no_end hu]
  | coe c =>
    have cu := WithBot.coe_lt_coe.mp hb
    have pc := ratio_above (A := A) (a := a) hl.le hv (proper_before s0 cu.le hu) hA ((WithTop.coe_lt_coe.mpr cu).trans ha) fun e => absurd e hl.ne'
    unfold seenChance
    rw [ite_eq_right (not_le.mpr hu)]
    simp only
    rw [ite_eq_right hh.ne', le_div_iff₀ (gone_pos (mul_pos hh pc))]
    exact mul_le_of_le_one_right (gone_nonneg (mul_pos hh rp).le) (gone_lt_one _).le

lemma leastAt_mono (hΛ : 0 ≤ Λ) (ha : (u : WithTop ℝ) < a) : Monotone (leastAt Λ u a) := fun H H' h => by
  cases a with
  | top => exact gone_mono h
  | coe z =>
    refine gone_mono (mul_le_mul_of_nonneg_right h (sub_nonneg.mpr (exp_le_one_iff.mpr ?_)))
    have := mul_nonneg hΛ (sub_nonneg.mpr (WithTop.coe_lt_coe.mp ha).le); linarith

/-- **`T` rises**, and is not below 0. -/
lemma mostAt_mono (hΛ : 0 ≤ Λ) (hb : b < (u : WithBot ℝ)) {H H' : ℝ} (H0 : 0 < H) (h : H ≤ H') : mostAt Λ u b H ≤ mostAt Λ u b H' := by
  cases b with
  | bot => exact gone_mono h
  | coe c =>
    set r := exp (Λ * (u - c)) with hr
    have r1 : 1 ≤ r := one_le_exp (mul_nonneg hΛ (sub_nonneg.mpr (WithBot.coe_lt_coe.mp hb).le))
    have rp : 0 < r := exp_pos _
    have is : ∀ {t : ℝ}, 0 < t → gone t / gone (t * r) = byShare (t * r) r⁻¹ := fun ht => by rw [byShare_of_pos (mul_pos ht rp), mul_assoc, mul_inv_cancel₀ rp.ne', mul_one]
    change gone H / gone (H * r) ≤ gone H' / gone (H' * r)
    rw [is H0, is (H0.trans_le h)]
    exact byShare_mono_left (mul_pos H0 rp).le (mul_le_mul_of_nonneg_right h rp.le) ⟨(inv_pos.mpr rp).le, inv_le_one_of_one_le₀ r1⟩

lemma mostAt_nonneg {H : ℝ} (H0 : 0 ≤ H) : 0 ≤ mostAt Λ u b H := by
  cases b with
  | bot => exact gone_nonneg H0
  | coe c => exact div_nonneg (gone_nonneg H0) (gone_nonneg (mul_nonneg H0 (exp_pos _).le))

/-- **`F ≤ T(H)`** at an age that is not reached. -/
theorem chance_most (hh : 0 < h) (hl : 0 < l) (hΛ : Λ ≤ l) (s0 : 0 ≤ s) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ))
    (hc : ∀ c : ℝ, b = c → 0 ≤ c) (hu : s * u < 1) : seenChance v A u a b h l s ≤ mostAt Λ u b (cumAt v A h l s u) := by
  have g0 := start_cum (a := a) hh.le hl hv hA
  have P := pivot_pos hl hv hA
  have pos : ∀ {y : ℝ}, s * y < 1 → 0 < cumAt v A h l s y := fun hy => div_pos (mul_pos hh (by rw [hazardAt_in hy]; exact exp_pos _)) P
  cases b with
  | bot => rw [chance_no_end hu, height_by_cum hl.ne']; exact gone_mono (by linarith)
  | coe c =>
    have cu := WithBot.coe_lt_coe.mp hb
    have hcs := proper_before s0 cu.le hu
    have pc := ratio_above (A := A) (a := a) hl.le hv hcs hA ((WithTop.coe_lt_coe.mpr cu).trans ha) fun e => absurd e hl.ne'
    have rise := cumAt_rises hh.le hl hΛ s0 hv hA (hc c rfl) cu.le
    have rise0 := cumAt_rises (Λ := 0) hh.le hl hl.le s0 hv hA (hc c rfl) cu.le
    rw [zero_mul, exp_zero, mul_one] at rise0
    have dc := gone_pos (mul_pos hh pc)
    have gc := gone_pos (pos hcs)
    have first : seenChance v A u a (c : ℝ) h l s ≤ gone (cumAt v A h l s u) / gone (cumAt v A h l s c) := by
      unfold seenChance
      rw [ite_eq_right (not_le.mpr hu)]
      simp only
      rw [ite_eq_right hh.ne', div_le_div_iff₀ dc gc, height_by_cum hl.ne', height_by_cum hl.ne']
      set g := h * hazardFrom v l s a / (1 - hazardFrom v l s A)
      have e : ∀ t, gone (t - g) = 1 - exp (-t) * exp g := fun t => by rw [gone, ← exp_add]; ring_nf
      rw [e, e, gone, gone]
      have x1 : 1 ≤ exp g := one_le_exp g0
      have x2 : exp (-(cumAt v A h l s c)) ≤ exp (-(cumAt v A h l s u)) := exp_le_exp.mpr (neg_le_neg rise0)
      nlinarith [mul_nonneg (sub_nonneg.mpr x1) (sub_nonneg.mpr x2)]
    exact first.trans (div_le_div_of_nonneg_left (gone_nonneg (pos hu).le) (gone_pos (mul_pos (pos hu) (exp_pos _))) (gone_mono rise))

end One

/-! ## Part 1 -/

section Steep

variable {n : ℕ} {Λ h l s : ℝ}

/-- **The number of part 1** for `m` points before, and `α`, `α'` (`a` and `a'` of the page, which counts the points from 1). -/
noncomputable def steepSum (u w p : Fin n → ℝ) (a : Fin n → WithTop ℝ) (b : Fin n → WithBot ℝ) (Λ : ℝ) (m : ℕ) (α α' : ℝ) : ℝ :=
  ∑ j with j.val < m, w j * max 0 (p j - mostAt Λ (u j) (b j) (exp (-Λ * (u j - placeAt u (m - 1)) - α))) ^ 2 +
    ∑ i with ¬i.val < m, w i * max 0 (leastAt Λ (u i) (a i) (exp (Λ * (placeAt u m - u i) + α')) - p i) ^ 2

/-- The least of them over `m = 0, ..., n` and over `(α, α') = (d, 0)` and `(0, d)`, with `d = ½ Λ (u m - u (m + 1))`, and 0 if `m` is 0 or `n`. -/
noncomputable def steepLeast (u w p : Fin n → ℝ) (a : Fin n → WithTop ℝ) (b : Fin n → WithBot ℝ) (Λ : ℝ) : ℝ :=
  (Finset.range (n + 1)).inf' ⟨0, by simp⟩ fun m => min (steepSum u w p a b Λ m (halfGap u Λ m) 0) (steepSum u w p a b Λ m 0 (halfGap u Λ m))

/-- **Theorem 45, part 1.** -/
theorem steep_laws_seen {u w p : Fin n → ℝ} {a : Fin n → WithTop ℝ} {b : Fin n → WithBot ℝ} {k : Fin n} (hp : Placed u w p a b k) (order : Antitone u) (hΛ0 : 0 < Λ) (hΛ : Λ ≤ l) (hh : 0 < h)
    (s0 : 0 ≤ s) (s1 : s ≤ 1) : steepLeast u w p a b Λ ≤ seenSquares u w p a b k h l s := by
  have hl : 0 < l := hΛ0.trans_le hΛ
  have pv : s * u k < 1 := hp.within s1
  have hA := hp.start k
  have P := pivot_pos (l := l) hl pv hA
  set H : Fin n → ℝ := fun i => cumAt (u k) (a k) h l s (u i) with hH
  -- the log of `H`
  set z : Fin n → ℝ := fun i => log (h / (1 - hazardFrom (u k) l s (a k))) - l * N (u k) (u i) s with hz
  have Hz : ∀ i, s * u i < 1 → H i = exp (z i) := fun i hi => by
    simp only [hH, hz]
    rw [cumAt, hazardAt_in hi, exp_sub, exp_log (div_pos hh P), exp_neg]; ring
  have up : ∀ i j, i ≤ j → s * u i < 1 → s * u j < 1 ∧ z i + Λ * (u i - u j) ≤ z j := fun i j hij hi =>
    ⟨(mul_le_mul_of_nonneg_left (order hij) s0).trans_lt hi, log_hazard_rises pv (hp.nonneg j) (order hij) s0 hi hl.le hΛ⟩
  have up0 : ∀ i j, i ≤ j → s * u i < 1 → z i ≤ z j := fun i j hij hi => by
    have := (up i j hij hi).2
    have := mul_nonneg hΛ0.le (sub_nonneg.mpr (order hij))
    linarith
  obtain ⟨m, hm, M⟩ := after_the_first (fun i => s * u i < 1 ∧ 0 < z i) fun i j hij hi => ⟨(up i j hij hi.1).1, hi.2.trans_le (up0 i j hij hi.1)⟩
  have number : ∀ α α', (∀ (q : 0 < m) (i : Fin n), i.val = m - 1 → s * u i < 1 → z i ≤ -α) → (∀ i : Fin n, i.val = m → α' ≤ z i) →
      steepSum u w p a b Λ m α α' ≤ seenSquares u w p a b k h l s := fun α α' A A' => by
    rw [seenSquares, ← Finset.sum_filter_add_sum_filter_not (s := Finset.univ) (p := fun j : Fin n => j.val < m)]
    refine add_le_add (Finset.sum_le_sum fun j hj => square_over (hp.weight j).le ?_) (Finset.sum_le_sum fun i hi => square_under (hp.weight i).le ?_)
    · have hj : j.val < m := (Finset.mem_filter.mp hj).2
      rcases lt_or_ge (s * u j) 1 with q | q
      · set t : Fin n := ⟨m - 1, by omega⟩ with ht
        have jt : j ≤ t := Fin.le_def.mpr (by simp only [ht]; omega)
        obtain ⟨t1, t2⟩ := up j t jt q
        have e : placeAt u (m - 1) = u t := by simp only [placeAt, ht]; rw [dite_eq_left (show m - 1 < n by omega)]
        have := A (by omega) t rfl t1
        refine (chance_most hh hl hΛ s0 pv hA (hp.start j) (hp.finish j) (hp.last j) q).trans ?_
        have eH : cumAt (u k) (a k) h l s (u j) = exp (z j) := Hz j q
        rw [eH, e]
        exact mostAt_mono hΛ0.le (hp.finish j) (exp_pos _) (exp_le_exp.mpr (by linarith))
      · rw [chance_reached q]; exact mostAt_nonneg (exp_pos _).le
    · have hi : ¬i.val < m := (Finset.mem_filter.mp hi).2
      have i2 := i.2
      set t : Fin n := ⟨m, by omega⟩ with ht
      have ti : t ≤ i := Fin.le_def.mpr (by simp only [ht]; omega)
      have tM := (M t).mpr (by simp [ht])
      obtain ⟨t1, t2⟩ := up t i ti tM.1
      have e : placeAt u m = u t := by simp only [placeAt, ht]; rw [dite_eq_left (show m < n by omega)]
      have := A' t rfl
      refine le_trans ?_ (chance_least hh hl hΛ s0 pv hA (hp.nonneg i) (hp.start i) (hp.finish i) t1)
      have eH : cumAt (u k) (a k) h l s (u i) = exp (z i) := Hz i t1
      rw [eH, e]
      exact leastAt_mono hΛ0.le (hp.start i) (exp_le_exp.mpr (by linarith))
  refine (Finset.inf'_le _ (Finset.mem_range.mpr (Nat.lt_succ_of_le hm))).trans ?_
  have le0 : ∀ i : Fin n, i.val < m → s * u i < 1 → z i ≤ 0 := fun i hi q => by
    by_contra c; exact ((M i).mp ⟨q, not_le.mp c⟩) hi
  have gt0 : ∀ i : Fin n, i.val = m → 0 < z i := fun i hi => ((M i).mpr (by omega)).2
  by_cases D : 0 < m ∧ m < n
  · set i : Fin n := ⟨m - 1, by omega⟩ with hi
    set j : Fin n := ⟨m, D.2⟩ with hj
    have e : halfGap u Λ m = 1 / 2 * Λ * (u i - u j) := by
      rw [halfGap, ite_eq_left D]; simp only [placeAt]; rw [dite_eq_left (show m - 1 < n by omega), dite_eq_left D.2]
    by_cases c : s * u i < 1 → z i ≤ -halfGap u Λ m
    · refine (min_le_left _ _).trans (number _ _ (fun _ r hr => ?_) fun r hr => (gt0 r hr).le)
      have : r = i := Fin.ext (by rw [hr])
      rw [this]; exact c
    · push Not at c
      refine (min_le_right _ _).trans (number _ _ (fun _ r hr q => by rw [neg_zero]; exact le0 r (by omega) q) fun r hr => ?_)
      have : r = j := Fin.ext (by rw [hr])
      rw [this]
      have := (up i j (Fin.le_def.mpr (by simp only [hi, hj]; omega)) c.1).2
      have := c.2
      rw [e] at this ⊢; linarith
  · have e : halfGap u Λ m = 0 := ite_eq_right D
    rw [e, min_self]
    exact number _ _ (fun _ r hr q => by rw [neg_zero]; exact le0 r (by omega) q) fun r hr => (gt0 r hr).le

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι}

/-- There always is such a numbering of the points. -/
theorem ordered_by_age (u : ι → ℝ) : ∃ (n : ℕ) (σ : Fin n ≃ ι), Antitone (u ∘ σ) := by
  have e := (Fintype.equivFin ι).symm
  have := Tuple.monotone_sort fun i => -u (e i)
  exact ⟨_, (Tuple.sort fun i => -u (e i)).trans e, fun i j hij => neg_le_neg_iff.mp (this hij)⟩

/-- **Theorem 45, part 1, for points numbered so that the places do not rise.** -/
theorem steep_laws_any_order (hp : Placed u w p a b k) (σ : Fin n ≃ ι) (order : Antitone (u ∘ σ)) (hΛ0 : 0 < Λ) (hΛ : Λ ≤ l) (hh : 0 < h) (s0 : 0 ≤ s) (s1 : s ≤ 1) :
    steepLeast (u ∘ σ) (w ∘ σ) (p ∘ σ) (a ∘ σ) (b ∘ σ) Λ ≤ seenSquares u w p a b k h l s := by
  have hp' : Placed (u ∘ σ) (w ∘ σ) (p ∘ σ) (a ∘ σ) (b ∘ σ) (σ.symm k) :=
    { nonneg := fun i => hp.nonneg _, start := fun i => hp.start _, finish := fun i => hp.finish _, last := fun i => hp.last _, known := fun i => hp.known _
      pivot := by simpa using hp.pivot, weight := fun i => hp.weight _, chance := fun i => hp.chance _ }
  refine (steep_laws_seen hp' order hΛ0 hΛ hh s0 s1).trans (le_of_eq ?_)
  rw [seenSquares, seenSquares]
  simp only [Function.comp, Equiv.apply_symm_apply]
  exact σ.sum_comp fun i => w i * (seenChance (u k) (a k) (u i) (a i) (b i) h l s - p i) ^ 2

/-! ## Part 2 -/

/-- `D k = h`: at each point of the box that is not in `Z` the pivot has `ρ = 1`. -/
lemma pivot_ratio (hp : Placed u w p a b k) (hq : Good a (h, l, s)) : ratioTo (u k) (a k) (a k) (u k) l s = 1 := by
  have pv : s * u k < 1 := hp.within hq.1.2.2.2
  rcases eq_or_ne l 0 with rfl | hl
  · obtain ⟨z, e, hz⟩ := not_passed (hq.ahead rfl k)
    have : u k < z := by have := hp.start k; rw [e] at this; exact WithTop.coe_lt_coe.mp this
    rw [ratioTo, ite_eq_left rfl, e, wayFrom_coe]; exact div_self (way_above this pv hz).ne'
  · rw [ratio_of_ne hl, hazardAt_pivot pv]
    exact div_self (pivot_pos (lt_of_le_of_ne hq.1.2.1 hl.symm) pv (hp.start k)).ne'

/-- **Theorem 45, part 2**: `F k ≥ 1 - exp (-h)`, and it is this if the pivot has no end. -/
theorem pivot_least (hp : Placed u w p a b k) (hq : Good a (h, l, s)) :
    1 - exp (-h) ≤ seenChance (u k) (a k) (u k) (a k) (b k) h l s ∧ (b k = ⊥ → seenChance (u k) (a k) (u k) (a k) (b k) h l s = 1 - exp (-h)) := by
  have pv : s * u k < 1 := hp.within hq.1.2.2.2
  have h0 : 0 ≤ h := hq.1.1
  have R := pivot_ratio hp hq
  have none_ : b k = ⊥ → seenChance (u k) (a k) (u k) (a k) (b k) h l s = 1 - exp (-h) := fun e => by rw [e, chance_no_end pv, R, mul_one]; rfl
  refine ⟨?_, none_⟩
  cases e : b k with
  | bot => rw [← e, none_ e]
  | coe c =>
    have cu : c < u k := by have := hp.finish k; rw [e] at this; exact WithBot.coe_lt_coe.mp this
    have pc := ratio_above (A := a k) (a := a k) hq.1.2.1 pv (proper_before hq.1.2.2.1 cu.le pv) (hp.start k) ((WithTop.coe_lt_coe.mpr cu).trans (hp.start k))
      fun e => ⟨hq.ahead e k, hq.ahead e k⟩
    unfold seenChance
    rw [ite_eq_right (not_le.mpr pv)]
    simp only
    split_ifs with z
    · rw [z, R, neg_zero, exp_zero, sub_self]; exact (one_div_pos.mpr pc).le
    · have hh : 0 < h := lt_of_le_of_ne h0 (Ne.symm z)
      rw [R, mul_one, le_div_iff₀ (gone_pos (mul_pos hh pc))]
      exact mul_le_of_le_one_right (gone_nonneg h0) (gone_lt_one _).le

lemma pivot_square_seen (hp : Placed u w p a b k) : w k * (seenChance (u k) (a k) (u k) (a k) (b k) h l s - p k) ^ 2 ≤ seenSquares u w p a b k h l s :=
  Finset.single_le_sum (f := fun i => w i * (seenChance (u k) (a k) (u i) (a i) (b i) h l s - p i) ^ 2) (fun i _ => mul_nonneg (hp.weight i).le (sq_nonneg _)) (Finset.mem_univ k)

/-- **Theorem 45, part 2, its end**: `S > f` where `w k ((1 - exp (-h) - p k)⁺)² > f`. -/
theorem pivot_low (hp : Placed u w p a b k) (hq : Good a (h, l, s)) {f : ℝ} (hf : f < w k * max 0 (1 - exp (-h) - p k) ^ 2) : f < seenSquares u w p a b k h l s :=
  (hf.trans_le (square_under (hp.weight k).le (pivot_least hp hq).1)).trans_le (pivot_square_seen hp)

/-- **And if the pivot has no end**, where `w k (1 - exp (-h) - p k)² > f`. -/
theorem pivot_off (hp : Placed u w p a b k) (hq : Good a (h, l, s)) (hb : b k = ⊥) {f : ℝ} (hf : f < w k * (1 - exp (-h) - p k) ^ 2) : f < seenSquares u w p a b k h l s := by
  rw [← (pivot_least hp hq).2 hb] at hf; exact hf.trans_le (pivot_square_seen hp)

end Steep

end Surpyval.MeasureOffsetWindowSquares
