import SurpyvalProofs.MeasureOffsetWindowSquaresRatios
import SurpyvalProofs.MeasureWindowRangesChance

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: the chances in a cell

Theorem 44, part 4, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

`Cell.lowAt` and `Cell.highAt` are the numbers `l i` and `r i`, those of Theorem 36a, part 4, with the ranges of Theorem 44, parts 2 and 3. `chance_in_cell`: `l i ≤ F i ≤ r i` at each point of the cell that is
not in `Z`; `cell_squares`: the bound on `S`. For `h₁ = 0` the fraction in the higher number is `ρ⁺ / σ⁻` (`overHigh`), as that in the lower one for `h₀ = 0`: a cell can have `h = 0` all over. And `h₁ ρ⁺` and `h₁ σ⁺` are
then 0, also where the other number is infinite (`openHigh`, `topHigh`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N)
open MeasureWindowSquares (gone gone_pos gone_zero gone_mono gone_nonneg)
open MeasureWindowCorners (byShare byShare_mono_left byShare_mono_right byShare_of_pos rises_falls rangeBound)
open MeasureWindowRanges (byTwo endLow ageHigh shareHigh)

set_option linter.unusedSectionVars false
set_option autoImplicit false

section Cells

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ}
variable (hp : Placed u w p a b k) (V : K.Valid u a k) (hy : K.Has y)

/-! ## The chance -/

/-- The chance by `h₁`, the greatest `ρ` and the least `σ`: 1 if `h₁` or `ρ` is infinite, or the least `σ` is 0, and `ρ / σ` for `h₁ = 0`. -/
noncomputable def overHigh (h1 rh : WithTop ℝ) (sl : ℝ) : ℝ :=
  match h1 with
  | ⊤ => 1
  | (h : ℝ) => match rh with
    | ⊤ => 1
    | (r : ℝ) => if sl = 0 then 1 else if h = 0 then r / sl else gone (h * r) / gone (h * sl)

/-- The higher number of Theorem 36a, part 4, with an end, for `h₁ = 0` too: then `h₁ σ⁺` is 0, also where `σ⁺` is infinite. -/
noncomputable def topHigh (h1 rh : WithTop ℝ) (sl : ℝ) (sh : WithTop ℝ) (q : ℝ) : ℝ := min (if h1 = 0 then q else shareHigh h1 sh q) (min (overHigh h1 rh sl) 1)

/-- And that without an end, `1 - exp (-h₁ ρ⁺)`: 0 for `h₁ = 0`, also where `ρ⁺` is infinite. -/
noncomputable def openHigh (h1 rh : WithTop ℝ) : ℝ := if h1 = 0 then 0 else ageHigh h1 rh

lemma byShare_le_one {E q : ℝ} (hE : 0 ≤ E) (hq : q ≤ 1) : byShare E q ≤ 1 := by
  refine (byShare_mono_right hE hq).trans ?_
  rcases hE.eq_or_lt with rfl | hE
  · simp [byShare]
  · rw [byShare_of_pos hE, mul_one, div_self (gone_pos hE).ne']

/-- **Theorem 36a, part 4, for any numbers `ρ ≤ σ`**, and with an `h` that can be 0. -/
theorem chance_in_range {h h0 r σ rl sl ql qh : ℝ} {h1 rh sh : WithTop ℝ} (n0 : 0 ≤ h0) (hl : h0 ≤ h) (hh : (h : WithTop ℝ) ≤ h1) (r0 : 0 < r) (hrs : r ≤ σ) (rl0 : 0 ≤ rl) (sl0 : 0 ≤ sl)
    (k1 : rl ≤ r) (k2 : (r : WithTop ℝ) ≤ rh) (k3 : sl ≤ σ) (k4 : (σ : WithTop ℝ) ≤ sh) (k5 : ql ≤ r / σ) (k6 : r / σ ≤ qh) :
    endLow h0 rl sl sh ql ≤ byShare (h * σ) (r / σ) ∧ byShare (h * σ) (r / σ) ≤ topHigh h1 rh sl sh qh := by
  have s0 := r0.trans_le hrs
  have h' := n0.trans hl
  have q : r / σ ∈ Icc (0 : ℝ) 1 := ⟨(div_pos r0 s0).le, (div_le_one s0).mpr hrs⟩
  have back : ∀ {g : ℝ}, 0 < g → byShare (g * σ) (r / σ) = gone (g * r) / gone (g * σ) := fun hg => by
    rw [byShare_of_pos (mul_pos hg s0), mul_assoc, mul_div_cancel₀ _ s0.ne']
  have up : ∀ {g : ℝ}, 0 ≤ g → g ≤ h → byShare (g * σ) (r / σ) ≤ byShare (h * σ) (r / σ) := fun hg hgh =>
    byShare_mono_left (mul_nonneg hg s0.le) (mul_le_mul_of_nonneg_right hgh s0.le) q
  constructor
  · refine max_le ?_ ?_
    · exact (byShare_mono_right (mul_nonneg n0 sl0) k5).trans (byShare_mono_left (mul_nonneg n0 sl0) (mul_le_mul hl k3 sl0 h') q)
    induction sh using WithTop.recTopCoe with
    | top =>
      change gone (h0 * rl) ≤ _
      refine (gone_mono (mul_le_mul hl k1 rl0 h')).trans ?_
      rcases h'.eq_or_lt with rfl | hp
      · rw [zero_mul, zero_mul, gone_zero, byShare, ite_eq_left rfl]; exact q.1
      · rw [back hp, le_div_iff₀ (gone_pos (mul_pos hp s0))]
        exact mul_le_of_le_one_right (gone_nonneg (mul_nonneg hp.le r0.le)) (MeasureWindowSquares.gone_lt_one _).le
    | coe σ' =>
      have k4 := WithTop.coe_le_coe.mp k4
      change (if h0 = 0 then rl / σ' else gone (h0 * rl) / gone (h0 * σ')) ≤ _
      split_ifs with e
      · refine (div_le_div₀ r0.le k1 s0 k4).trans ?_
        have := up le_rfl h'
        rwa [zero_mul, byShare, ite_eq_left rfl] at this
      · have hp : 0 < h0 := lt_of_le_of_ne n0 (Ne.symm e)
        refine le_trans ?_ (up n0 hl)
        rw [back hp]; exact rises_falls n0 rl0 k1 s0 k4
  · have one := byShare_le_one (mul_nonneg h' s0.le) q.2
    refine le_min ?_ (le_min ?_ one)
    · by_cases z : h1 = 0
      · have hz : h = 0 := le_antisymm (by rw [z] at hh; exact WithTop.coe_le_coe.mp hh) h'
        rw [ite_eq_left z, hz, zero_mul, byShare, ite_eq_left rfl]; exact k6
      rw [ite_eq_right z]
      clear z
      induction h1 using WithTop.recTopCoe with
      | top => exact one
      | coe g =>
        induction sh using WithTop.recTopCoe with
        | top => exact one
        | coe σ' =>
          have hh := WithTop.coe_le_coe.mp hh
          have k4 := WithTop.coe_le_coe.mp k4
          have n := mul_le_mul hh k4 s0.le (h'.trans hh)
          exact (byShare_mono_left (mul_nonneg h' s0.le) n q).trans (byShare_mono_right ((mul_nonneg h' s0.le).trans n) k6)
    · induction h1 using WithTop.recTopCoe with
      | top => exact one
      | coe g =>
        induction rh using WithTop.recTopCoe with
        | top => exact one
        | coe r' =>
          have hh := WithTop.coe_le_coe.mp hh
          have k2 := WithTop.coe_le_coe.mp k2
          change _ ≤ if sl = 0 then 1 else if g = 0 then r' / sl else gone (g * r') / gone (g * sl)
          split_ifs with e1 e2
          · exact one
          · have hz : h = 0 := le_antisymm (hh.trans e2.le) h'
            rw [hz, zero_mul, byShare, ite_eq_left rfl]
            exact div_le_div₀ (r0.le.trans k2) k2 (lt_of_le_of_ne sl0 (Ne.symm e1)) k3
          · have gp : 0 < g := lt_of_le_of_ne (h'.trans hh) (Ne.symm e2)
            refine (byShare_mono_left (mul_nonneg h' s0.le) (mul_le_mul_of_nonneg_right hh s0.le) q).trans ?_
            rw [back gp]; exact rises_falls gp.le r0.le k2 (lt_of_le_of_ne sl0 (Ne.symm e1)) k3

/-- **The number `l i`** of a cell, for a point with the age at `u` and the window from `a` to `b`. -/
noncomputable def Cell.lowAt (K : Cell) (v : ℝ) (A : WithTop ℝ) (u : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) : ℝ :=
  if 1 ≤ K.s1 * u then 0 else match b with
    | ⊥ => gone (K.lo 0 * K.ratioLow v A a u)
    | (c : ℝ) => endLow (K.lo 0) (K.ratioLow v A a u) (K.ratioLow v A a c) (K.ratioHigh v A a c) (K.partLow v a c u)

/-- **The number `r i`.** -/
noncomputable def Cell.highAt (K : Cell) (v : ℝ) (A : WithTop ℝ) (u : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) : ℝ :=
  if 1 ≤ K.lo 2 * u then 0 else match b with
    | ⊥ => openHigh (K.hi 0) (K.ratioHigh v A a u)
    | (c : ℝ) => topHigh (K.hi 0) (K.ratioHigh v A a u) (K.ratioLow v A a c) (K.ratioHigh v A a c) (K.partHigh v a c u)

lemma byShare_nonneg {E q : ℝ} (hE : 0 ≤ E) (hq : 0 ≤ q) : 0 ≤ byShare E q := by
  rcases hE.eq_or_lt with rfl | hE
  · simpa [byShare] using hq
  · rw [byShare_of_pos hE]; exact div_nonneg (gone_nonneg (mul_nonneg hE.le hq)) (gone_pos hE).le

/-- The higher numbers are not below 0. -/
lemma topHigh_nonneg {h1 rh sh : WithTop ℝ} {sl q : ℝ} (n1 : 0 ≤ h1) (n2 : 0 ≤ rh) (n3 : 0 ≤ sh) (n4 : 0 ≤ sl) (n5 : 0 ≤ q) : 0 ≤ topHigh h1 rh sl sh q ∧ 0 ≤ openHigh h1 rh := by
  suffices S : 0 ≤ shareHigh h1 sh q ∧ 0 ≤ min (overHigh h1 rh sl) 1 ∧ 0 ≤ ageHigh h1 rh by
    obtain ⟨a, b, c⟩ := S
    refine ⟨le_min ?_ b, ?_⟩
    · split_ifs; exacts [n5, a]
    · unfold openHigh; split_ifs; exacts [le_rfl, c]
  have g := fun {t : ℝ} => gone_nonneg (t := t)
  induction h1 using WithTop.recTopCoe with
  | top => exact ⟨zero_le_one, le_min zero_le_one zero_le_one, zero_le_one⟩
  | coe h =>
    have n1 := WithTop.coe_le_coe.mp n1
    have a : 0 ≤ shareHigh h sh q := by
      induction sh using WithTop.recTopCoe with
      | top => exact zero_le_one
      | coe σ => exact byShare_nonneg (mul_nonneg n1 (WithTop.coe_le_coe.mp n3)) n5
    induction rh using WithTop.recTopCoe with
    | top => exact ⟨a, le_min zero_le_one zero_le_one, zero_le_one⟩
    | coe r =>
      have n2 := WithTop.coe_le_coe.mp n2
      refine ⟨a, le_min ?_ zero_le_one, g (mul_nonneg n1 n2)⟩
      change 0 ≤ if sl = 0 then 1 else if h = 0 then r / sl else gone (h * r) / gone (h * sl)
      split_ifs
      exacts [zero_le_one, div_nonneg n2 n4, div_nonneg (g (mul_nonneg n1 n2)) (g (mul_nonneg n1 n4))]

include hp V hy in
/-- **Theorem 44, part 4, for one point.** `l i ≤ F i ≤ r i` at each point of the cell that is not in `Z` (it has a finite `h`). -/
theorem chance_in_cell (hq : Good a (K.point y)) (i : ι) :
    K.lowAt (u k) (a k) (u i) (a i) (b i) ≤ seenChance (u k) (a k) (u i) (a i) (b i) (K.point y).1 (K.point y).2.1 (K.point y).2.2 ∧
      seenChance (u k) (a k) (u i) (a i) (b i) (K.point y).1 (K.point y).2.1 (K.point y).2.2 ≤ K.highAt (u k) (a k) (u i) (a i) (b i) := by
  have u0 := hp.nonneg i
  have hu := hp.start i
  have hb := hp.finish i
  obtain ⟨-, ⟨r0, r1, r2, -, -⟩, -⟩ := V.sides hy
  have h0 := V.height
  have h1 := (hy 0).1
  have h2 := (hy 0).2
  have h1' : (0 : WithTop ℝ) ≤ K.hi 0 := (WithTop.coe_le_coe.mpr (h0.trans h1)).trans h2
  have n1 := ratioLow_nonneg hp V hy hu
  have n2 := ratioHigh_nonneg hp V hy hu
  have end_ : ∀ c : ℝ, b i = c → 0 ≤ c ∧ c < u i ∧ (c : WithTop ℝ) < a i := fun c e => by
    have hc : c < u i := by have := hb; rw [e] at this; exact WithBot.coe_lt_coe.mp this
    exact ⟨hp.last i c e, hc, (WithTop.coe_lt_coe.mpr hc).trans hu⟩
  rcases lt_or_ge ((K.point y).2.2 * u i) 1 with hs | hs
  · obtain ⟨b1, b2⟩ := ratio_in_cell hp V hy hq u0 hu hs
    have sv : (K.point y).2.2 * u k < 1 := hp.within hq.1.2.2.2
    have pos := ratio_above (A := a k) (a := a i) hq.1.2.1 sv hs (hp.start k) hu fun e => ⟨hq.ahead e k, hq.ahead e i⟩
    have low0 : ¬1 ≤ K.lo 2 * u i := not_le.mpr ((mul_le_mul_of_nonneg_right r1 u0).trans_lt hs)
    have main : ∀ x, (match b i with
        | ⊥ => gone ((K.point y).1 * ratioTo (u k) (a k) (a i) (u i) (K.point y).2.1 (K.point y).2.2)
        | (c : ℝ) => byShare ((K.point y).1 * ratioTo (u k) (a k) (a i) c (K.point y).2.1 (K.point y).2.2)
          (ratioTo (u k) (a k) (a i) (u i) (K.point y).2.1 (K.point y).2.2 / ratioTo (u k) (a k) (a i) c (K.point y).2.1 (K.point y).2.2)) = x → (match b i with
        | ⊥ => gone (K.lo 0 * K.ratioLow (u k) (a k) (a i) (u i))
        | (c : ℝ) => endLow (K.lo 0) (K.ratioLow (u k) (a k) (a i) (u i)) (K.ratioLow (u k) (a k) (a i) c) (K.ratioHigh (u k) (a k) (a i) c) (K.partLow (u k) (a i) c (u i))) ≤ x ∧
        0 ≤ x ∧ x ≤ K.highAt (u k) (a k) (u i) (a i) (b i) := fun x hx => by
      unfold Cell.highAt; rw [ite_eq_right low0]
      cases e : b i with
      | bot =>
        rw [e] at hx
        simp only at hx ⊢
        rw [← hx]
        refine ⟨gone_mono (mul_le_mul h1 b1 n1 (h0.trans h1)), gone_nonneg (mul_nonneg (h0.trans h1) pos.le), ?_⟩
        unfold openHigh
        split_ifs with z
        · have hz : (K.point y).1 = 0 := le_antisymm (by rw [z] at h2; exact WithTop.coe_le_coe.mp h2) (h0.trans h1)
          rw [hz, zero_mul, gone_zero]
        generalize K.hi 0 = H at h2
        generalize K.ratioHigh (u k) (a k) (a i) (u i) = R at b2
        induction H using WithTop.recTopCoe with
        | top => exact (MeasureWindowSquares.gone_lt_one _).le
        | coe H =>
          induction R using WithTop.recTopCoe with
          | top => exact (MeasureWindowSquares.gone_lt_one _).le
          | coe R => exact gone_mono (mul_le_mul (WithTop.coe_le_coe.mp h2) (WithTop.coe_le_coe.mp b2) pos.le ((h0.trans h1).trans (WithTop.coe_le_coe.mp h2)))
      | coe c =>
        rw [e] at hx
        simp only at hx ⊢
        obtain ⟨c0, cu, ca⟩ := end_ c e
        have hsc : (K.point y).2.2 * c < 1 := proper_before hq.1.2.2.1 cu.le hs
        obtain ⟨d1, d2⟩ := ratio_in_cell hp V hy hq c0 ca hsc
        obtain ⟨q1, q2⟩ := part_between hp V hy hq c0 cu hu hs
        have le : ratioTo (u k) (a k) (a i) (u i) (K.point y).2.1 (K.point y).2.2 ≤ ratioTo (u k) (a k) (a i) c (K.point y).2.1 (K.point y).2.2 := by
          have pc := ratio_above (A := a k) (a := a i) hq.1.2.1 sv hsc (hp.start k) ca fun e => ⟨hq.ahead e k, hq.ahead e i⟩
          rw [← div_le_one pc]
          have P := share_by_products (A := a k) (hp.nonneg k) hp.pivot hq.1.2.2.1 hq.1.2.2.2 hq.1.2.1 (hp.start k) (fun e => hq.ahead e k) cu hs
          by_cases pa : Passed (K.point y).2.2 (a i)
          · have l0 : 0 < (K.point y).2.1 := lt_of_le_of_ne hq.1.2.1 fun e => hq.ahead e.symm i pa
            rw [P.2 (a i) pa l0, exp_le_one_iff, neg_nonpos]
            exact mul_nonneg l0.le (way_above cu hsc hs).le
          · obtain ⟨a', ea, ha⟩ := not_passed pa
            have za : u i < a' := by rw [ea] at hu; exact WithTop.coe_lt_coe.mp hu
            rw [ea, P.1 a' za ha.le fun _ => ha, ← rest_is (hp.nonneg k) hp.pivot hq.1.2.2.1 hq.1.2.2.2 hq.1.2.1 cu.le za.le (cu.trans za) ha.le fun _ => ha, sub_le_self_iff]
            exact (shareTo_mem sv hq.1.2.2.1 cu.le za.le ha.le).1
        have R := chance_in_range h0 h1 h2 pos le n1 (ratioLow_nonneg hp V hy ca) b1 b2 d1 d2 q1 q2
        rw [← hx]
        exact ⟨R.1, byShare_nonneg (mul_nonneg (h0.trans h1) (pos.trans_le le).le) (div_pos pos (pos.trans_le le)).le, R.2⟩
    have val : seenChance (u k) (a k) (u i) (a i) (b i) (K.point y).1 (K.point y).2.1 (K.point y).2.2 = (match b i with
        | ⊥ => gone ((K.point y).1 * ratioTo (u k) (a k) (a i) (u i) (K.point y).2.1 (K.point y).2.2)
        | (c : ℝ) => byShare ((K.point y).1 * ratioTo (u k) (a k) (a i) c (K.point y).2.1 (K.point y).2.2)
          (ratioTo (u k) (a k) (a i) (u i) (K.point y).2.1 (K.point y).2.2 / ratioTo (u k) (a k) (a i) c (K.point y).2.1 (K.point y).2.2)) := by
      unfold seenChance
      rw [ite_eq_right (not_le.mpr hs)]
      cases e : b i with
      | bot => rfl
      | coe c =>
        obtain ⟨c0, cu, ca⟩ := end_ c e
        have pc := ratio_above (A := a k) (a := a i) hq.1.2.1 sv (proper_before hq.1.2.2.1 cu.le hs) (hp.start k) ca fun e => ⟨hq.ahead e k, hq.ahead e i⟩
        simp only
        rcases eq_or_ne (K.point y).1 0 with z | z
        · rw [z, ite_eq_left rfl, zero_mul, byShare, ite_eq_left rfl]
        · rw [ite_eq_right z, byShare, ite_eq_right (mul_ne_zero z pc.ne'), mul_assoc, mul_div_cancel₀ _ pc.ne']
    obtain ⟨m1, m2, m3⟩ := main _ val.symm
    refine ⟨?_, m3⟩
    unfold Cell.lowAt
    split_ifs
    · exact m2
    · exact m1
  · -- the age is reached
    rw [chance_reached hs]
    have c1 : 1 ≤ K.s1 * u i := hs.trans (mul_le_mul_of_nonneg_right r2 u0)
    refine ⟨by unfold Cell.lowAt; rw [ite_eq_left c1], ?_⟩
    unfold Cell.highAt
    split_ifs
    · exact le_rfl
    · cases e : b i with
      | bot => exact (topHigh_nonneg (sh := 0) (sl := 0) (q := 0) h1' n2 le_rfl le_rfl le_rfl).2
      | coe c =>
        obtain ⟨c0, cu, ca⟩ := end_ c e
        exact (topHigh_nonneg h1' n2 (ratioHigh_nonneg hp V hy ca) (ratioLow_nonneg hp V hy ca) (partLow_nonneg hp V hy c0 cu hu).2).1

include hp V hy in
/-- **Theorem 44, part 4.** So `S ≥ Σ w i (max (0, l i - p i, p i - r i))²` at each such point. -/
theorem cell_squares (hq : Good a (K.point y)) :
    rangeBound w p (fun i => K.lowAt (u k) (a k) (u i) (a i) (b i)) (fun i => K.highAt (u k) (a k) (u i) (a i) (b i)) ≤ sumAt u w p a b k (K.point y) :=
  MeasureWindowCorners.range_bound hp.weight fun i => chance_in_cell hp V hy hq i

/-- Where `s₁ u ≥ 1` `l i` is 0, and where `s₀ u ≥ 1` both are. -/
theorem numbers_if_reached {v u : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ} (K : Cell) :
    (1 ≤ K.s1 * u → K.lowAt v A u a b = 0) ∧ (1 ≤ K.lo 2 * u → K.highAt v A u a b = 0) := ⟨fun h => ite_eq_left h, fun h => ite_eq_left h⟩

end Cells

end Surpyval.MeasureOffsetWindowSquares
