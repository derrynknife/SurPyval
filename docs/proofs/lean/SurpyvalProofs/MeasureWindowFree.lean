import SurpyvalProofs.MeasureWindowNormal
import SurpyvalProofs.MeasureWindowLogistic

/-!
# Points without a window beside points with one

Theorem 35, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for data in which some points have neither a start nor an end.
`MeasureWindowTilts.lean`, `MeasureWindowNormal.lean` and `MeasureWindowLogistic.lean` ask of every point that it has the one or the other (`Points.ends`, `AgePoints.ends`).
Here that is not asked (`FreePoints`, and `FreeAgePoints` for a law of the log of the age). A point without either is called free. Its chance is the plain `F x`. For a law of
the log of the age a point is free if its window starts at the age 0 or has no start, and has no end.

The limit laws (`IsLimitLaw'`, `IsAgeLimit'`) are the steps, which are the same for all points, and the tilts, with for the free points the chance 1 if `k < 0`, the chance 0
if `0 < k`, and if `k = 0` any one number `c` from 0 to 1, the same for all free points (`freeValue`).

* `limitLaw_old`, `ageLimit_old`: if no point is free these are the limit laws of the finished files. `limitLaw_free`: if all are free they are the steps, and the laws with
  one chance at every age.
* `free_limit`: where the slope of the log density tends to a number `k` at every age, the chance of a free point tends to `freeValue k c`, with one `c` for all ages.
* `closure_parts'`, `closure_age'`, `closure_log'`: the laws that members come as near to as one likes, by their chances at the points, are the members and the limit laws,
  all of these and no others.
* `least_of_ranges'`: that there is a best answer, by ranges of `k`. The law `k = 0` is looked at by itself, with the mean of the plotted chances of the free points for `c`,
  which is the lowest (`flat_lowest`). The ranges cover the other `k`, and none has 0 inside. Over a range a free point has one chance, 1 if the range is below 0 and 0 if it
  is above.
* for the Normal, the Logistic, the LogNormal and the LogLogistic: `normal_closure'`, `normal_least_iff'` (there is a best answer if and only if some member is no worse than
  every limit law), `normal_lowest'`, `normal_none'`, `normal_least_of_ranges'`, and `normal_least_iff_free` for data of which all points are free; and so for the others.

**Taken as known** in the theorems by ranges: that the numbers that they compare are worked out right. A bound on the rounding is not proven, and not that the member is
itself the best.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowFree

open FirstPageLaw FirstPageRows FirstPageFamilies FirstPageMembers FirstPageExists WindowedLaw WindowedRows WindowedLimits WindowedEnds WindowedReached
open MeasureWindowTilts MeasureWindowLaws
open MeasureWindowNormal (normalF logNormalF normal_family logNormal_family spreads_nonempty)
open MeasureWindowLogistic (logisticF logLogisticF logistic_family logLogistic_family scales_nonempty)
open MeasureWindowSquares (off step off_continuous)
open MeasureWindowCorners (rangeBound range_bound)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The points, and the limit laws -/

section Laws

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal}

/-- What the plotted points are: as `Points`, but a point may have neither a start nor an end (`a i = ⊥` and `b i = ⊤`), and is then called free. -/
structure FreePoints (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : Prop where
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1
  after : ∀ i, a i < x i
  before : ∀ i, (x i : EReal) < b i

/-- The points of the finished files are such points. -/
lemma free_of_points (hs : Points w p a x b) : FreePoints w p a x b := ⟨hs.weight, hs.chance, hs.after, hs.before⟩

/-- The chance of a free point under the tilt `k`: 1 for `k < 0`, 0 for `0 < k`, and the number `c` for `k = 0`. -/
noncomputable def freeValue (k c : ℝ) : ℝ := if k < 0 then 1 else if 0 < k then 0 else c

lemma freeValue_neg {k : ℝ} (h : k < 0) (c : ℝ) : freeValue k c = 1 := ite_eq_left h
lemma freeValue_pos {k : ℝ} (h : 0 < k) (c : ℝ) : freeValue k c = 0 := by rw [freeValue, ite_eq_right h.not_gt, ite_eq_left h]
lemma freeValue_zero (c : ℝ) : freeValue 0 c = c := by simp [freeValue]

/-- The tilt `k` at any point: `freeValue k c` if it is free, and else `tilt k`. -/
noncomputable def freeTilt (k c : ℝ) (a : EReal) (x : ℝ) (b : EReal) : ℝ := if a = ⊥ ∧ b = ⊤ then freeValue k c else tilt k a x b

lemma freeTilt_free (k c x : ℝ) : freeTilt k c ⊥ x ⊤ = freeValue k c := ite_eq_left ⟨rfl, rfl⟩

lemma ends_iff {a b : EReal} : ¬(a = ⊥ ∧ b = ⊤) ↔ a ≠ ⊥ ∨ b ≠ ⊤ := not_and_or

lemma freeTilt_ends (k c x : ℝ) {a b : EReal} (h : a ≠ ⊥ ∨ b ≠ ⊤) : freeTilt k c a x b = tilt k a x b := ite_eq_right (ends_iff.mpr h)

/-- **The limit laws of Theorem 35, part 3, with or without free points**, by their chances at the points.

* `zero` and `one`: 0 at every age, and 1 at every age (the step at an age after all of them, or before);
* `step`: 0 before an age `t`, one number `q` from 0 to 1 at it, and 1 after it;
* `tilt`: the tilt `k`, `-∞ < k < ∞`, one `k` for all points, and for the free points 1 if `k < 0`, 0 if `0 < k`, and one number `c` from 0 to 1 for all if `k = 0`. -/
inductive IsLimitLaw' (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : (ι → ℝ) → Prop
  | zero : IsLimitLaw' a x b fun _ => 0
  | one : IsLimitLaw' a x b fun _ => 1
  | step (t : ℝ) {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) : IsLimitLaw' a x b fun i => step t q (x i)
  | tilt (k : ℝ) {c : ℝ} (hc : c ∈ Icc (0 : ℝ) 1) : IsLimitLaw' a x b fun i => freeTilt k c (a i) (x i) (b i)

/-- **If no point is free they are the limit laws of the finished files.** -/
theorem limitLaw_old (he : ∀ i, a i ≠ ⊥ ∨ b i ≠ ⊤) (v : ι → ℝ) : IsLimitLaw' a x b v ↔ IsLimitLaw a x b v := by
  have e : ∀ k c, (fun i => freeTilt k c (a i) (x i) (b i)) = fun i => tilt k (a i) (x i) (b i) := fun k c => funext fun i => freeTilt_ends k c _ (he i)
  constructor
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | step t hq => exact .step t hq
    | @tilt k c hc => rw [e]; exact .tilt k
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | step t hq => exact .step t hq
    | tilt k => rw [← e k 0]; exact .tilt k (by norm_num)

/-- **If all points are free, the case without windows, they are the steps, and the laws with one chance at every age.** -/
theorem limitLaw_free (ha : ∀ i, a i = ⊥) (hb : ∀ i, b i = ⊤) (v : ι → ℝ) :
    IsLimitLaw' a x b v ↔ (∃ t, ∃ q ∈ Icc (0 : ℝ) 1, v = fun i => step t q (x i)) ∨ ∃ c ∈ Icc (0 : ℝ) 1, v = fun _ => c := by
  have e : ∀ k c, (fun i => freeTilt k c (a i) (x i) (b i)) = fun _ => freeValue k c := fun k c => funext fun i => by rw [ha, hb, freeTilt_free]
  constructor
  · intro h
    cases h with
    | zero => exact Or.inr ⟨0, by norm_num, rfl⟩
    | one => exact Or.inr ⟨1, by norm_num, rfl⟩
    | @step t q hq => exact Or.inl ⟨t, q, hq, rfl⟩
    | @tilt k c hc =>
      refine Or.inr ⟨freeValue k c, ?_, e k c⟩
      rcases lt_trichotomy k 0 with h | rfl | h
      · rw [freeValue_neg h]; norm_num
      · rwa [freeValue_zero]
      · rw [freeValue_pos h]; norm_num
  · rintro (⟨t, q, hq, rfl⟩ | ⟨c, hc, rfl⟩)
    · exact .step t hq
    · have h := IsLimitLaw'.tilt (a := a) (x := x) (b := b) 0 hc
      rwa [e, freeValue_zero] at h

end Laws

/-! ## The chance of a free point where the slope of the log density tends to one number -/

section Free

variable {L : Law}

/-- The chance of a free point is the plain chance. -/
lemma part_free (x : ℝ) (p : ℝ × ℝ) : part L ⊥ x ⊤ p = L.F (p.2 * x - p.1) := by
  have h1 : L.Fe (place p.1 p.2 ⊥) = 0 := rfl
  have h2 : L.Fe (place p.1 p.2 ⊤) = 1 := rfl
  simp only [part, ch, Law.chance, h1, h2, sub_zero, div_one, place_coe, Law.Fe_coe]

/-- The chances of two free points: by the chance of the first given the window up to the second, and by that of the second given the window from the first. -/
lemma free_pair (x y : ℝ) (p : ℝ × ℝ) :
    part L ⊥ x ⊤ p = part L ⊥ x y p * part L ⊥ y ⊤ p ∧ 1 - part L ⊥ y ⊤ p = (1 - part L x y ⊤ p) * (1 - part L ⊥ x ⊤ p) := by
  have hy := (L.F_pos (p.2 * y - p.1)).ne'
  have hx : 1 - L.F (p.2 * x - p.1) ≠ 0 := by linarith [L.F_lt_one (p.2 * x - p.1)]
  have h1 : L.Fe (place p.1 p.2 ⊥) = 0 := rfl
  have h2 : L.Fe (place p.1 p.2 ⊤) = 1 := rfl
  rw [part_free, part_free]
  constructor
  · simp only [part, ch, Law.chance, h1, sub_zero, place_coe, Law.Fe_coe]
    rw [div_mul_cancel₀ _ hy]
  · simp only [part, ch, Law.chance, h2, place_coe, Law.Fe_coe]
    rw [sub_mul, div_mul_cancel₀ _ hx]; ring

/-- **The chance of a free point** where the slope of the log density tends to one number `k` at every age: it tends to 1 if `k < 0`, to 0 if `0 < k`, and if `k = 0` to one
number for all ages. -/
theorem free_limit {U : Ultrafilter (ℝ × ℝ)} (hU : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) {k : ℝ} (hk : ∀ y, Tendsto (fun p => rate L p y) U (𝓝 k)) :
    ∃ c ∈ Icc (0 : ℝ) 1, ∀ x : ℝ, Tendsto (part L ⊥ x ⊤) U (𝓝 (freeValue k c)) := by
  have lim : ∀ x : ℝ, ∃ c ∈ Icc (0 : ℝ) 1, Tendsto (part L ⊥ x ⊤) U (𝓝 c) := fun x => by
    obtain ⟨c, hc, h⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := 1)).ultrafilter_le_nhds (U.map (part L ⊥ x ⊤)) (by
      rw [le_principal_iff]
      exact hU.mono fun p hp => part_mem (EReal.bot_lt_coe x) (EReal.coe_lt_top x) hp)
    exact ⟨c, hc, h⟩
  choose g hg h using lim
  -- between two ages
  have two : ∀ {x y : ℝ}, x < y → g x = tilt k ⊥ x y * g y ∧ 1 - g y = (1 - tilt k x y ⊤) * (1 - g x) := fun {x y} hxy => by
    have t1 := part_tilt (L := L) hU (EReal.bot_lt_coe x) (EReal.coe_lt_coe_iff.mpr hxy) (Or.inr (EReal.coe_ne_top y)) hk
    have t2 := part_tilt (L := L) hU (EReal.coe_lt_coe_iff.mpr hxy) (EReal.coe_lt_top y) (Or.inl (EReal.coe_ne_bot x)) hk
    exact ⟨tendsto_nhds_unique (h x) ((t1.mul (h y)).congr' (Eventually.of_forall fun p => (free_pair x y p).1.symm)),
      tendsto_nhds_unique ((h y).const_sub 1) (((t2.const_sub 1).mul ((h x).const_sub 1)).congr' (Eventually.of_forall fun p => (free_pair x y p).2.symm))⟩
  have same : ∀ {x y : ℝ}, x < y → g x = g y := fun {x y} hxy => by
    obtain ⟨h1, h2⟩ := two hxy
    rw [tilt_bot] at h1
    rw [tilt_top] at h2
    by_cases h0 : 0 < k
    · rw [ite_eq_right h0.not_gt] at h2; linarith
    · rw [ite_eq_right h0] at h1; linarith
  have all : ∀ x, g x = g 0 := fun x => by
    rcases lt_trichotomy x 0 with h | rfl | h
    · exact same h
    · rfl
    · exact (same h).symm
  refine ⟨g 0, hg 0, fun x => ?_⟩
  have e : freeValue k (g 0) = g x := by
    rw [all x]
    obtain ⟨h1, h2⟩ := two (zero_lt_one' ℝ)
    rw [all 1] at h1 h2
    rcases lt_trichotomy k 0 with h0 | rfl | h0
    · rw [freeValue_neg h0]
      rw [tilt_top, ite_eq_left h0] at h2
      have h3 : exp (k * (1 - 0)) < 1 := by rw [exp_lt_one_iff]; linarith
      have h4 : (1 - g 0) * (1 - exp (k * (1 - 0))) = 0 := by linarith
      rcases mul_eq_zero.mp h4 with h | h <;> linarith
    · exact freeValue_zero _
    · rw [freeValue_pos h0]
      rw [tilt_bot, ite_eq_left h0] at h1
      have h3 : exp (k * (0 - 1)) < 1 := by rw [exp_lt_one_iff]; linarith
      have h4 : g 0 * (1 - exp (k * (0 - 1))) = 0 := by linarith
      rcases mul_eq_zero.mp h4 with h | h <;> linarith
  rw [e]; exact h x

/-- The same with a window or without. -/
lemma part_tilt' {U : Ultrafilter (ℝ × ℝ)} (hU : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) {k : ℝ} (hk : ∀ y, Tendsto (fun p => rate L p y) U (𝓝 k)) :
    ∃ c ∈ Icc (0 : ℝ) 1, ∀ {a b : EReal} {x : ℝ}, a < x → (x : EReal) < b → Tendsto (part L a x b) U (𝓝 (freeTilt k c a x b)) := by
  obtain ⟨c, hc, h⟩ := free_limit hU hk
  refine ⟨c, hc, fun {a b x} ha hb => ?_⟩
  by_cases hf : a = ⊥ ∧ b = ⊤
  · obtain ⟨rfl, rfl⟩ := hf
    rw [freeTilt_free]; exact h x
  · rw [freeTilt_ends k c x (ends_iff.mp hf)]
    exact part_tilt hU ha hb (ends_iff.mp hf) hk

/-- Members along which the slope of the log density tends to 0 at every age, and the chance of a free point to a given number. -/
lemma some_flat (T : Tame L) {c : ℝ} (hc : c ∈ Ioo (0 : ℝ) 1) : ∃ F : Filter (ℝ × ℝ), F.NeBot ∧ (∀ᶠ p in F, p ∈ half) ∧
    (∀ y, Tendsto (fun p => rate L p y) F (𝓝 0)) ∧ ∀ x : ℝ, Tendsto (part L ⊥ x ⊤) F (𝓝 c) := by
  obtain ⟨z, rfl⟩ := quantile L hc.1 hc.2
  have hF : ∀ᶠ p in map (fun b : ℝ => (-z, b)) (𝓝[>] 0), p ∈ half := self_mem_nhdsWithin
  have hle : map (fun b : ℝ => (-z, b)) (𝓝[>] 0) ≤ 𝓝 (-z, 0) := ((by fun_prop : Continuous fun b : ℝ => (-z, b)).tendsto 0).mono_left nhdsWithin_le_nhds
  refine ⟨_, inferInstance, hF, flat_rates T hF hle, fun x => ?_⟩
  have t := ((continuous_Fe_place L x).tendsto (-z, 0)).mono_left hle
  simp only [place_coe, Law.Fe_coe, zero_mul, zero_sub, neg_neg] at t
  exact t.congr fun p => (part_free x p).symm

end Free

/-! ## The limits of the members are the limit laws -/

section Closure

variable {L : Law} {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal}

/-- What a family of members tends to is a member or a limit law. -/
lemma limit_is' (T : Tame L) (hs : FreePoints w p a x b) (U : Ultrafilter (ℝ × ℝ)) (hU : ∀ᶠ θ in (U : Filter (ℝ × ℝ)), θ ∈ half) :
    ∃ v ∈ parts L a x b '' half ∪ {v | IsLimitLaw' a x b v}, Tendsto (parts L a x b) U (𝓝 v) := by
  rcases runs_to T U hU with ⟨θ, hθ, h⟩ | ⟨R, h⟩ | ⟨m, hβ, hm⟩
  · exact ⟨_, Or.inl ⟨θ, hθ, rfl⟩, tendsto_pi_nhds.mpr fun i => part_member hθ h (hs.after i) (hs.before i)⟩
  · induction R with
    | bot =>
      refine ⟨_, Or.inr .one, tendsto_pi_nhds.mpr fun i => ?_⟩
      obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (hs.after i)
      exact part_one hU (hs.after i) (hs.before i) (EReal.coe_lt_coe_iff.mp h2) h1.le (EReal.tendsto_coe_nhds_bot_iff.mp (h d))
    | top =>
      refine ⟨_, Or.inr .zero, tendsto_pi_nhds.mpr fun i => ?_⟩
      obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (hs.before i)
      exact part_zero hU (hs.after i) (hs.before i) (EReal.coe_lt_coe_iff.mp h1) h2.le (EReal.tendsto_coe_nhds_top_iff.mp (h d))
    | coe k =>
      obtain ⟨c, hc, t⟩ := part_tilt' (L := L) hU fun y => EReal.tendsto_coe.mp (h y)
      exact ⟨_, Or.inr (.tilt k hc), tendsto_pi_nhds.mpr fun i => t (hs.after i) (hs.before i)⟩
  · obtain ⟨q, hq, h⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := 1)).ultrafilter_le_nhds (U.map fun θ : ℝ × ℝ => L.F (θ.2 * m - θ.1)) (by
      rw [le_principal_iff]
      change ∀ᶠ θ : ℝ × ℝ in (U : Filter (ℝ × ℝ)), L.F (θ.2 * m - θ.1) ∈ Icc (0 : ℝ) 1
      exact Eventually.of_forall fun θ => ⟨(L.F_pos _).le, (L.F_lt_one _).le⟩)
    exact ⟨_, Or.inr (IsLimitLaw'.step m hq), tendsto_pi_nhds.mpr fun i => part_step hU hβ hm h (hs.after i) (hs.before i)⟩

/-- Members come as near as one likes to each tilt. -/
lemma reached_tilt (T : Tame L) (hs : FreePoints w p a x b) (k : ℝ) {c : ℝ} (hc : c ∈ Icc (0 : ℝ) 1) :
    (fun i => freeTilt k c (a i) (x i) (b i)) ∈ closure (parts L a x b '' half) := by
  have along : ∀ F : Filter (ℝ × ℝ), F.NeBot → (∀ᶠ p in F, p ∈ half) → (∀ y, Tendsto (fun p => rate L p y) F (𝓝 k)) →
      ∃ U : Ultrafilter (ℝ × ℝ), (U : Filter (ℝ × ℝ)) ≤ F ∧ ∃ c, (∀ x : ℝ, Tendsto (part L ⊥ x ⊤) U (𝓝 (freeValue k c))) ∧
        (fun i => freeTilt k c (a i) (x i) (b i)) ∈ closure (parts L a x b '' half) := fun F hN hF hk => by
    have hle := Ultrafilter.of_le F
    have hU := hF.filter_mono hle
    obtain ⟨c, hc, t⟩ := part_tilt' (L := L) hU fun y => (hk y).mono_left hle
    refine ⟨_, hle, c, fun x => ?_, mem_closure_of_tendsto (tendsto_pi_nhds.mpr fun i => t (hs.after i) (hs.before i)) (hU.mono fun θ h => ⟨θ, h, rfl⟩)⟩
    have := t (EReal.bot_lt_coe x) (EReal.coe_lt_top x)
    rwa [freeTilt_free] at this
  rcases eq_or_ne k 0 with rfl | h0
  · have cont : Continuous fun (c : ℝ) (i : ι) => freeTilt 0 c (a i) (x i) (b i) := continuous_pi fun i => by
      simp only [freeTilt, freeValue_zero]; split_ifs <;> fun_prop
    have m := closure_minimal (s := Ioo (0 : ℝ) 1) (t := {c | (fun i => freeTilt 0 c (a i) (x i) (b i)) ∈ closure (parts L a x b '' half)}) (fun c hc => ?_)
      (isClosed_closure.preimage cont)
    · rw [closure_Ioo zero_ne_one] at m; exact m hc
    · obtain ⟨F, hN, hF, hk, hx⟩ := some_flat T hc
      obtain ⟨U, hle, c', h1, h2⟩ := along F hN hF hk
      have e := tendsto_nhds_unique (h1 0) ((hx 0).mono_left hle)
      rw [freeValue_zero] at e
      exact e ▸ h2
  · obtain ⟨F, hN, hF, hk⟩ := some_slope T k
    obtain ⟨U, -, c', -, h2⟩ := along F hN hF hk
    have e : freeValue k c' = freeValue k c := by
      rcases lt_or_gt_of_ne h0 with h | h
      · rw [freeValue_neg h, freeValue_neg h]
      · rw [freeValue_pos h, freeValue_pos h]
    simpa only [freeTilt, e] using h2

/-- Members come as near as one likes to each limit law. -/
lemma reached' (T : Tame L) (hs : FreePoints w p a x b) {v : ι → ℝ} (hv : IsLimitLaw' a x b v) : v ∈ closure (parts L a x b '' half) := by
  have steps : ∀ t, ∀ q ∈ Icc (0 : ℝ) 1, (fun i => step t q (x i)) ∈ closure (parts L a x b '' half) := fun t => by
    have c : Continuous fun (q : ℝ) (i : ι) => step t q (x i) := continuous_pi fun i => by unfold step; split_ifs <;> fun_prop
    have k := closure_minimal (s := Ioo (0 : ℝ) 1) (t := {q | (fun i => step t q (x i)) ∈ closure (parts L a x b '' half)}) (fun q hq => ?_)
      (isClosed_closure.preimage c)
    · rwa [closure_Ioo zero_ne_one] at k
    · obtain ⟨z, hz⟩ := quantile L hq.1 hq.2
      refine mem_closure_of_tendsto (b := toward t z) (tendsto_pi_nhds.mpr fun i => part_step (toward_half t z) (toward_top t z) (toward_mode t z) ?_ (hs.after i)
        (hs.before i)) ((toward_half t z).mono fun θ h => ⟨θ, h, rfl⟩)
      refine tendsto_const_nhds.congr' ((toward_place t z).mono fun θ h => ?_)
      change q = L.F (θ.2 * t - θ.1)
      rw [h, hz]
  cases hv with
  | zero =>
    obtain ⟨M, hM⟩ := (Set.finite_range x).bddAbove
    convert steps (M + 1) 0 (by norm_num) using 2 with i
    have : x i < M + 1 := (hM ⟨i, rfl⟩).trans_lt (lt_add_one M)
    simp [step, this]
  | one =>
    obtain ⟨M, hM⟩ := (Set.finite_range x).bddBelow
    convert steps (M - 1) 0 (by norm_num) using 2 with i
    have : M - 1 < x i := (sub_one_lt M).trans_le (hM ⟨i, rfl⟩)
    simp [step, this.not_gt, this.ne']
  | step t hq => exact steps t _ hq
  | tilt k hc => exact reached_tilt T hs k hc

/-- **What the limits are**, for a law of the line, with or without free points: the laws that members come as near to as one likes, by their chances at the points, are the
members and the limit laws, all of these and no others. -/
theorem closure_parts' (T : Tame L) (hs : FreePoints w p a x b) : closure (parts L a x b '' half) = parts L a x b '' half ∪ {v | IsLimitLaw' a x b v} := by
  refine Subset.antisymm (fun v hv => ?_) (union_subset subset_closure fun v hv => reached' T hs hv)
  rw [mem_closure_iff_clusterPt, ← map_principal] at hv
  obtain ⟨U, hU, t⟩ := mapClusterPt_iff_ultrafilter.mp hv
  obtain ⟨v', hv', t'⟩ := limit_is' T hs U (le_principal_iff.mp hU)
  rw [tendsto_nhds_unique t t']
  exact hv'

lemma parts_range' (hs : FreePoints w p a x b) : parts L a x b '' half ⊆ Icc 0 1 := by
  rintro _ ⟨θ, hθ, rfl⟩
  have k := fun i => part_mem (L := L) (hs.after i) (hs.before i) hθ
  exact ⟨fun i => (k i).1, fun i => (k i).2⟩

end Closure

/-! ## Families in their own parameters -/

section Families

variable {L : Law} {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal} {D : Set (ℝ × ℝ)} {ab back : ℝ × ℝ → ℝ × ℝ} {G g : ℝ × ℝ → ℝ → ℝ}

/-- The limit laws of a family of the age. -/
theorem closure_age' (T : Tame L) (H : Family L .age D ab back G g) (hs : FreePoints w p a x b) :
    closure (members D G a x b) = members D G a x b ∪ {v | IsLimitLaw' a x b v} := by
  rw [members_age H]; exact closure_parts' T hs

lemma range_age' (H : Family L .age D ab back G g) (hs : FreePoints w p a x b) : members D G a x b ⊆ Icc 0 1 := by
  rw [members_age H]; exact parts_range' hs

lemma logOf_bot_iff {e : EReal} : logOf e = ⊥ ↔ e ≤ 0 := by
  induction e with
  | bot => exact iff_of_true rfl bot_le
  | top => exact iff_of_false (show (⊤ : EReal) ≠ ⊥ from top_ne_bot) (by simp)
  | coe y =>
    rw [← EReal.coe_zero, EReal.coe_le_coe_iff]
    rcases le_or_gt y 0 with h | h
    · exact iff_of_true (by change (if y ≤ 0 then ⊥ else ((log y : ℝ) : EReal)) = ⊥; rw [ite_eq_left h]) h
    · rw [logOf_pos h]; exact iff_of_false (EReal.coe_ne_bot _) h.not_ge

lemma logOf_top_iff {e : EReal} : logOf e = ⊤ ↔ e = ⊤ := by
  induction e with
  | bot => exact iff_of_false (show (⊥ : EReal) ≠ ⊤ from bot_ne_top) bot_ne_top
  | top => exact iff_of_true rfl rfl
  | coe y =>
    refine iff_of_false ?_ (EReal.coe_ne_top y)
    change (if y ≤ 0 then ⊥ else ((log y : ℝ) : EReal)) ≠ ⊤
    split_ifs <;> simp

/-- What the plotted points are for a law of the log of the age: as `AgePoints`, with ages above 0, and windows that start at the age 0 or later or have no start. A point
whose window starts at the age 0 or has no start, and has no end, is free. -/
structure FreeAgePoints (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : Prop where
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1
  start : ∀ i, a i = ⊥ ∨ 0 ≤ a i
  age : ∀ i, 0 < x i
  after : ∀ i, a i < x i
  before : ∀ i, (x i : EReal) < b i

/-- The points of the finished files are such points. -/
lemma free_of_agePoints (hs : AgePoints w p a x b) : FreeAgePoints w p a x b := ⟨hs.weight, hs.chance, fun i => Or.inr (hs.start i), hs.age_pos, hs.after, hs.before⟩

/-- The same points on the scale of the logs. -/
lemma FreeAgePoints.logs (hs : FreeAgePoints w p a x b) : FreePoints w p (fun i => logOf (a i)) (fun i => log (x i)) fun i => logOf (b i) := by
  refine ⟨hs.weight, hs.chance, fun i => ?_, fun i => ?_⟩
  · have h1 := hs.after i
    generalize a i = a at *
    induction a with
    | bot => exact EReal.bot_lt_coe _
    | top => simp at h1
    | coe a =>
      have h1 := EReal.coe_lt_coe_iff.mp h1
      rcases le_or_gt a 0 with h2 | h2
      · rw [logOf_bot_iff.mpr (by exact_mod_cast h2)]; exact EReal.bot_lt_coe _
      · rw [logOf_pos h2]; exact EReal.coe_lt_coe_iff.mpr (log_lt_log h2 h1)
  · have h1 := hs.age i
    have h2 := hs.before i
    generalize b i = b at *
    induction b with
    | bot => simp at h2
    | top => exact EReal.coe_lt_top _
    | coe b =>
      have h2 := EReal.coe_lt_coe_iff.mp h2
      rw [logOf_pos (h1.trans h2)]; exact EReal.coe_lt_coe_iff.mpr (log_lt_log h1 h2)

/-- A family of the log of the age. -/
lemma members_log' (H : Family L .log D ab back G g) (hs : FreeAgePoints w p a x b) :
    members D G a x b = parts L (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) '' half := by
  have e : ∀ θ ∈ D, chances G a x b θ = parts L (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) (ab θ) := fun θ hθ => by
    have h1 : ∀ y : ℝ, 0 < y → G θ y = L.F ((ab θ).2 * log y - (ab θ).1) := fun y hy => H.dist θ hθ y hy
    have h2 : ∀ e : EReal, e = ⊥ ∨ 0 ≤ e → upTo (G θ) e = L.Fe (place (ab θ).1 (ab θ).2 (logOf e)) := fun e he => by
      induction e with
      | bot => rfl
      | top => rfl
      | coe y =>
        have he : 0 ≤ y := by exact_mod_cast he.resolve_left (EReal.coe_ne_bot y)
        rcases he.eq_or_lt with rfl | hy
        · rw [EReal.coe_zero, logOf_zero]; exact H.dist_zero rfl θ hθ
        · rw [logOf_pos hy]; exact h1 y hy
    ext i
    have hb : 0 ≤ b i := (EReal.coe_nonneg.mpr (hs.age i).le).trans (hs.before i).le
    simp only [chances, given, parts, part, ch, Law.chance, h2 _ (hs.start i), h2 _ (Or.inr hb), h1 _ (hs.age i), place_coe, Law.Fe_coe]
  ext v
  constructor
  · rintro ⟨θ, hθ, rfl⟩; exact ⟨ab θ, H.maps hθ, (e θ hθ).symm⟩
  · rintro ⟨q, hq, rfl⟩; exact ⟨back q, H.maps' hq, by rw [e _ (H.maps' hq), H.right q hq]⟩

/-- The tilt `k` on the scale of the logs at any point: `freeValue k c` if its window starts at the age 0 or has no start, and has no end, and else `ageTilt k`. -/
noncomputable def freeAgeTilt (k c : ℝ) (a : EReal) (x : ℝ) (b : EReal) : ℝ := if a ≤ 0 ∧ b = ⊤ then freeValue k c else ageTilt k a x b

lemma freeAgeTilt_logs (k c x : ℝ) (a b : EReal) : freeAgeTilt k c a x b = freeTilt k c (logOf a) (log x) (logOf b) := by
  simp only [freeAgeTilt, freeTilt, logOf_bot_iff, logOf_top_iff, ageTilt]

/-- **The limit laws of Theorem 35, part 3, for a law of the log of the age, with or without free points**, by their chances at the points: 0 at every age, 1 at every age,
the steps at the ages above 0, and the tilts on the scale of the logs, with for the free points 1 if `k < 0`, 0 if `0 < k`, and one number `c` for all of them if `k = 0`. -/
inductive IsAgeLimit' (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : (ι → ℝ) → Prop
  | zero : IsAgeLimit' a x b fun _ => 0
  | one : IsAgeLimit' a x b fun _ => 1
  | step {t q : ℝ} (ht : 0 < t) (hq : q ∈ Icc (0 : ℝ) 1) : IsAgeLimit' a x b fun i => step t q (x i)
  | tilt (k : ℝ) {c : ℝ} (hc : c ∈ Icc (0 : ℝ) 1) : IsAgeLimit' a x b fun i => freeAgeTilt k c (a i) (x i) (b i)

/-- They are the limit laws at the logs of the ages and of the ends of the windows. -/
theorem ageLimit_iff' (hx : ∀ i, 0 < x i) (v : ι → ℝ) :
    IsAgeLimit' a x b v ↔ IsLimitLaw' (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) v := by
  constructor
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | @step t q ht hq =>
      have := IsLimitLaw'.step (a := fun i => logOf (a i)) (x := fun i => log (x i)) (b := fun i => logOf (b i)) (log t) hq
      simpa only [step_log ht (hx _)] using this
    | tilt k hc => simp only [freeAgeTilt_logs]; exact .tilt k hc
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | @step t q hq =>
      have := IsAgeLimit'.step (a := a) (x := x) (b := b) (exp_pos t) hq
      simpa only [← step_log (exp_pos t) (hx _), log_exp] using this
    | tilt k hc => simp only [← freeAgeTilt_logs]; exact .tilt k hc

/-- **If no point is free they are the limit laws of the finished files.** -/
theorem ageLimit_old (he : ∀ i, 0 < a i ∨ b i ≠ ⊤) (v : ι → ℝ) : IsAgeLimit' a x b v ↔ IsAgeLimit a x b v := by
  have e : ∀ k c, (fun i => freeAgeTilt k c (a i) (x i) (b i)) = fun i => ageTilt k (a i) (x i) (b i) := fun k c => funext fun i =>
    ite_eq_right fun h => (he i).elim h.1.not_gt fun h' => h' h.2
  constructor
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | step ht hq => exact .step ht hq
    | @tilt k c hc => rw [e]; exact .tilt k
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | step ht hq => exact .step ht hq
    | tilt k => rw [← e k 0]; exact .tilt k (by norm_num)

/-- The limit laws of a family of the log of the age. -/
theorem closure_log' (T : Tame L) (H : Family L .log D ab back G g) (hs : FreeAgePoints w p a x b) :
    closure (members D G a x b) = members D G a x b ∪ {v | IsAgeLimit' a x b v} := by
  simp only [ageLimit_iff' hs.age]
  rw [members_log' H hs]; exact closure_parts' T hs.logs

lemma range_log' (H : Family L .log D ab back G g) (hs : FreeAgePoints w p a x b) : members D G a x b ⊆ Icc 0 1 := by
  rw [members_log' H hs]; exact parts_range' hs.logs

end Families

/-! ## The best number for the free points at `k = 0` -/

section Mean

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal}

open Classical in
/-- The mean of the plotted chances, by the weights, of the points of which `S` holds (0 if there are none). -/
noncomputable def meanOf (w p : ι → ℝ) (S : ι → Prop) : ℝ := (∑ i with S i, w i * p i) / ∑ i with S i, w i

lemma meanOf_mem (hw : ∀ i, 0 < w i) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (S : ι → Prop) : meanOf w p S ∈ Icc (0 : ℝ) 1 := by
  classical
  have h1 : 0 ≤ ∑ i with S i, w i := Finset.sum_nonneg fun i _ => (hw i).le
  refine ⟨div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hw i).le (hp i).1) h1, div_le_one_of_le₀ (Finset.sum_le_sum fun i _ => ?_) h1⟩
  exact mul_le_of_le_one_right (hw i).le (hp i).2

/-- Of the laws that have one number at the points of which `S` holds, and are the same at the others, the one with the mean is the lowest. -/
lemma meanOf_lowest (hw : ∀ i, 0 < w i) (S : ι → Prop) [DecidablePred S] (F : ι → ℝ) (c : ℝ) :
    off w p (fun i => if S i then meanOf w p S else F i) ≤ off w p fun i => if S i then c else F i := by
  set μ := meanOf w p S with hμ
  have h0 : 0 ≤ ∑ i with S i, w i := Finset.sum_nonneg fun i _ => (hw i).le
  have e : ∑ i with S i, w i * p i = μ * ∑ i with S i, w i := by
    rcases h0.eq_or_lt with h | h
    · have z : ∀ i, ¬S i := fun i hi => absurd h (Finset.sum_pos (fun i _ => hw i) ⟨i, by simpa using hi⟩).ne
      simp [z]
    · rw [hμ, meanOf]
      convert (div_mul_cancel₀ _ h.ne').symm
  have d : off w p (fun i => if S i then c else F i) - off w p (fun i => if S i then μ else F i) = ∑ i with S i, w i * ((c - p i) ^ 2 - (μ - p i) ^ 2) := by
    rw [off, off, ← Finset.sum_sub_distrib, Finset.sum_filter]
    refine Finset.sum_congr rfl fun i _ => ?_
    split_ifs <;> ring
  have s : ∑ i with S i, w i * ((c - p i) ^ 2 - (μ - p i) ^ 2) = (c - μ) ^ 2 * ∑ i with S i, w i := by
    have : ∀ i, w i * ((c - p i) ^ 2 - (μ - p i) ^ 2) = (c ^ 2 - μ ^ 2) * w i - 2 * (c - μ) * (w i * p i) := fun i => by ring
    simp only [this]
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, e]; ring
  have := mul_nonneg (sq_nonneg (c - μ)) h0
  linarith

/-- The mean of the plotted chances of the free points, by the weights. -/
noncomputable def freeMean (w p : ι → ℝ) (a b : ι → EReal) : ℝ := meanOf w p fun i => a i = ⊥ ∧ b i = ⊤

/-- **Of the limit laws with `k = 0` the one with the mean of the plotted chances of the free points is the lowest.** -/
theorem flat_lowest (hw : ∀ i, 0 < w i) (c : ℝ) :
    off w p (fun i => freeTilt 0 (freeMean w p a b) (a i) (x i) (b i)) ≤ off w p fun i => freeTilt 0 c (a i) (x i) (b i) := by
  simp only [freeTilt, freeValue_zero]
  exact meanOf_lowest hw (fun i => a i = ⊥ ∧ b i = ⊤) _ c

/-- The same mean for a law of the log of the age: of the points whose window starts at the age 0 or has no start, and has no end. -/
noncomputable def freeAgeMean (w p : ι → ℝ) (a b : ι → EReal) : ℝ := meanOf w p fun i => a i ≤ 0 ∧ b i = ⊤

lemma freeAgeMean_logs : freeAgeMean w p a b = freeMean w p (fun i => logOf (a i)) fun i => logOf (b i) := by
  simp only [freeAgeMean, freeMean, logOf_bot_iff, logOf_top_iff]

end Mean

/-! ## That there is a best answer, by ranges of the tilts -/

section Ranges

variable {ι : Type*} [Fintype ι] {D : Set (ℝ × ℝ)} {G : ℝ × ℝ → ℝ → ℝ} {w p x : ι → ℝ} {a b : ι → EReal}

/-- The chance of a free point over a range of `k` up to `k1` that has no 0 inside: 1 if it is below 0, and 0 if it is above. -/
noncomputable def sideOf (k1 : EReal) : ℝ := if k1 ≤ 0 then 1 else 0

/-- The sum of the squares of the distances from the plotted chances to the ranges of the chances over `k0 ≤ k ≤ k1`. That of a free point is the one number `sideOf k1`, and
that of another point lies between the tilts at the two ends. -/
noncomputable def freeBound (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (k0 k1 : EReal) : ℝ :=
  rangeBound w p (fun i => if a i = ⊥ ∧ b i = ⊤ then sideOf k1 else tiltTo k1 (a i) (x i) (b i))
    fun i => if a i = ⊥ ∧ b i = ⊤ then sideOf k1 else tiltTo k0 (a i) (x i) (b i)

/-- No tilt but the one with `k = 0` has a smaller sum of squares, if its `k` is in the range and 0 is not inside it. -/
theorem free_bound (hs : FreePoints w p a x b) {k c : ℝ} {k0 k1 : EReal} (side : k1 ≤ 0 ∨ 0 ≤ k0) (h : k ≠ 0) (h0 : k0 ≤ k) (h1 : k ≤ k1) :
    freeBound w p a x b k0 k1 ≤ off w p fun i => freeTilt k c (a i) (x i) (b i) := by
  have e : sideOf k1 = freeValue k c := by
    rcases lt_or_gt_of_ne h with h | h
    · rw [freeValue_neg h, sideOf, ite_eq_left]
      exact side.resolve_right fun h2 => absurd (h2.trans h0) (not_le.mpr (by exact_mod_cast h))
    · rw [freeValue_pos h, sideOf, ite_eq_right]
      exact fun h2 => absurd (h1.trans h2) (not_le.mpr (by exact_mod_cast h))
  refine range_bound hs.weight fun i => ?_
  by_cases hf : a i = ⊥ ∧ b i = ⊤
  · simp only [freeTilt, hf, and_self, ite_true, e, le_refl]
  · simp only [freeTilt, hf, ite_false]
    exact tilt_between (hs.after i) (hs.before i) (ends_iff.mp hf) h0 h1

/-- **There is a best answer** if some member is no worse than

* the step at each age with the mean of the plotted chances there (`steps`);
* the law `k = 0` with the mean of the plotted chances of the free points for their chance (`flat`);
* and all other tilts: ranges that have no 0 inside (`side`; an end can be at 0) cover every `k` but 0 (`cover`), and over each the sum of squares is, by the ends of the
  range, no less than that of the member (`far`).

(The windows `a'`, `b'` and the ages `x'` of the members are those of the limit laws, or for a law of the log of the age these are the logs of them.) -/
theorem least_of_ranges' {a' b' : ι → EReal} {x' : ι → ℝ} (hc : closure (members D G a' x' b') = members D G a' x' b' ∪ {L | IsLimitLaw' a x b L})
    (h01 : members D G a' x' b' ⊆ Icc 0 1) (hs : FreePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ D) {κ : Type*} {k0 k1 : κ → EReal}
    (side : ∀ j, k1 j ≤ 0 ∨ 0 ≤ k0 j) (cover : ∀ k : ℝ, k ≠ 0 → ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j)
    (far : ∀ j, squares G w p a' x' b' θ ≤ freeBound w p a x b (k0 j) (k1 j))
    (flat : squares G w p a' x' b' θ ≤ off w p fun i => freeTilt 0 (freeMean w p a b) (a i) (x i) (b i))
    (steps : ∀ j, squares G w p a' x' b' θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast D G w p a' x' b' θ := by
  rcases isEmpty_or_nonempty ι with h | h
  · exact ⟨θ, hθ, fun θ' _ => by simp [squares]⟩
  rw [least_iff_of_closure hc h01]
  obtain ⟨h0, h1, h2⟩ := steps_by_means hs.weight steps
  refine ⟨θ, hθ, fun L hL => ?_⟩
  cases hL with
  | zero => exact h0
  | one => exact h1
  | step t hq => exact h2 t _
  | @tilt k c hc =>
    rcases eq_or_ne k 0 with rfl | hk
    · exact flat.trans (flat_lowest hs.weight c)
    · obtain ⟨j, h3, h4⟩ := cover k hk
      exact (far j).trans (free_bound hs (side j) hk h3 h4)

/-- **If all points are free, the case without windows**: there is a best answer if and only if some member is no worse than the step at each age with the mean of the plotted
chances there, and no worse than the mean of all plotted chances at every age. -/
theorem least_iff_free {a' b' : ι → EReal} {x' : ι → ℝ} (hc : closure (members D G a' x' b') = members D G a' x' b' ∪ {L | IsLimitLaw' a x b L})
    (h01 : members D G a' x' b' ⊆ Icc 0 1) (hs : FreePoints w p a x b) (ha : ∀ i, a i = ⊥) (hb : ∀ i, b i = ⊤) :
    (∃ θ, IsLeast D G w p a' x' b' θ) ↔ ∃ θ ∈ D, (∀ j, squares G w p a' x' b' θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) ∧
      squares G w p a' x' b' θ ≤ off w p fun _ => (∑ i, w i * p i) / ∑ i, w i := by
  have m : (∑ i, w i * p i) / ∑ i, w i = meanOf w p fun _ => True := by simp [meanOf]
  rw [least_iff_of_closure hc h01]
  simp only [Set.mem_ofPred_eq, limitLaw_free ha hb]
  constructor
  · rintro ⟨θ, hθ, h⟩
    exact ⟨θ, hθ, fun j => h _ (Or.inl ⟨_, _, meanAt_mem hs.weight hs.chance _, rfl⟩), h _ (Or.inr ⟨_, m ▸ meanOf_mem hs.weight hs.chance _, rfl⟩)⟩
  · rintro ⟨θ, hθ, h1, h2⟩
    refine ⟨θ, hθ, fun L hL => ?_⟩
    rcases isEmpty_or_nonempty ι with h | h
    · simp [squares, off]
    rcases hL with ⟨t, q, -, rfl⟩ | ⟨c, -, rfl⟩
    · exact (steps_by_means hs.weight h1).2.2 t q
    · rw [m] at h2
      have := meanOf_lowest (p := p) hs.weight (fun _ => True) (fun _ => 0) c
      simp only [ite_true] at this
      exact h2.trans this

variable {L : Law} {ab back : ℝ × ℝ → ℝ × ℝ} {g : ℝ × ℝ → ℝ → ℝ}

/-- `freeBound` on the scale of the logs. There a point is free if its window starts at the age 0 or has no start, and has no end (`logOf_bot_iff`, `logOf_top_iff`). -/
noncomputable def freeAgeBound (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (k0 k1 : EReal) : ℝ :=
  freeBound w p (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) k0 k1

/-- The step at the age of a point, with the mean there, is the same on the scale of the logs. -/
lemma mean_step_log (hx : ∀ i, 0 < x i) (j i : ι) :
    step (log (x j)) (meanAt w p (fun i => log (x i)) (log (x j))) (log (x i)) = step (x j) (meanAt w p x (x j)) (x i) := by
  have e : meanAt w p (fun i => log (x i)) (log (x j)) = meanAt w p x (x j) := by
    classical
    simp only [meanAt, log_injOn_pos.eq_iff (mem_Ioi.mpr (hx _)) (mem_Ioi.mpr (hx j))]
  rw [e, step_log (hx j) (hx i)]

/-- `least_of_ranges'` for a family of the log of the age. -/
theorem least_of_ranges_log' (T : Tame L) (H : Family L .log D ab back G g) (hs : FreeAgePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ D) {κ : Type*} {k0 k1 : κ → EReal}
    (side : ∀ j, k1 j ≤ 0 ∨ 0 ≤ k0 j) (cover : ∀ k : ℝ, k ≠ 0 → ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j)
    (far : ∀ j, squares G w p a x b θ ≤ freeAgeBound w p a x b (k0 j) (k1 j))
    (flat : squares G w p a x b θ ≤ off w p fun i => freeAgeTilt 0 (freeAgeMean w p a b) (a i) (x i) (b i))
    (steps : ∀ j, squares G w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast D G w p a x b θ := by
  have hc := closure_log' T H hs
  simp only [ageLimit_iff' hs.age] at hc
  simp only [freeAgeTilt_logs, freeAgeMean_logs] at flat
  refine least_of_ranges' hc (range_log' H hs) hs.logs hθ side cover far flat fun j => ?_
  simpa only [mean_step_log hs.age] using steps j

/-- `least_iff_free` for a family of the log of the age. -/
theorem least_iff_free_log (T : Tame L) (H : Family L .log D ab back G g) (hs : FreeAgePoints w p a x b) (ha : ∀ i, a i ≤ 0) (hb : ∀ i, b i = ⊤) :
    (∃ θ, IsLeast D G w p a x b θ) ↔ ∃ θ ∈ D, (∀ j, squares G w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) ∧
      squares G w p a x b θ ≤ off w p fun _ => (∑ i, w i * p i) / ∑ i, w i := by
  have hc := closure_log' T H hs
  simp only [ageLimit_iff' hs.age] at hc
  have := least_iff_free (w := w) (p := p) hc (range_log' H hs) hs.logs (fun i => logOf_bot_iff.mpr (ha i)) fun i => logOf_top_iff.mpr (hb i)
  simpa only [mean_step_log hs.age] using this

end Ranges

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal}

/-! ## The Normal -/

/-- **What the limits are, for the Normal, with or without free points.** The laws that Normals come as near to as one likes, by their chances at the points, are the Normals
and the limit laws, all of these and no others. -/
theorem normal_closure' (hs : FreePoints w p a x b) : closure (members spreads normalF a x b) = members spreads normalF a x b ∪ {L | IsLimitLaw' a x b L} :=
  closure_age' normal_tame normal_family hs

/-- **Theorem 35, part 3, for the Normal, with or without free points.** There is a best answer if and only if some Normal is no worse than every limit law. -/
theorem normal_least_iff' (hs : FreePoints w p a x b) :
    (∃ θ, IsLeast spreads normalF w p a x b θ) ↔ ∃ θ ∈ spreads, ∀ L, IsLimitLaw' a x b L → squares normalF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (normal_closure' hs) (range_age' normal_family hs)

/-- Of the Normals and the limit laws together one is always the lowest. -/
theorem normal_lowest' (hs : FreePoints w p a x b) : ∃ L, (L ∈ members spreads normalF a x b ∨ IsLimitLaw' a x b L) ∧
    ∀ L', (L' ∈ members spreads normalF a x b ∨ IsLimitLaw' a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (normal_closure' hs) (range_age' normal_family hs) spreads_nonempty

/-- One limit law that is better than every Normal leaves no best answer. -/
theorem normal_none' (hs : FreePoints w p a x b) {L : ι → ℝ} (hL : IsLimitLaw' a x b L) (h : ∀ θ ∈ spreads, off w p L < squares normalF w p a x b θ) :
    ¬∃ θ, IsLeast spreads normalF w p a x b θ :=
  none_of_closure (normal_closure' hs) (range_age' normal_family hs) hL h

/-- **That there is a best answer, by ranges of the tilts**, with or without free points. Some Normal is no worse than the step at each age with the mean of the plotted
chances there, and no worse than the law `k = 0` with the mean of those of the free points; and ranges of `k` without 0 inside cover the rest of the line, over each of which
the sum of squares is, by the ends of the range, no less than that of the Normal. Then there is a best answer. -/
theorem normal_least_of_ranges' (hs : FreePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ spreads) {κ : Type*} {k0 k1 : κ → EReal}
    (side : ∀ j, k1 j ≤ 0 ∨ 0 ≤ k0 j) (cover : ∀ k : ℝ, k ≠ 0 → ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j)
    (far : ∀ j, squares normalF w p a x b θ ≤ freeBound w p a x b (k0 j) (k1 j))
    (flat : squares normalF w p a x b θ ≤ off w p fun i => freeTilt 0 (freeMean w p a b) (a i) (x i) (b i))
    (steps : ∀ j, squares normalF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast spreads normalF w p a x b θ :=
  least_of_ranges' (normal_closure' hs) (range_age' normal_family hs) hs hθ side cover far flat steps

/-- **Without windows**: there is a best answer if and only if some Normal is no worse than the step at each age with the mean of the plotted chances there, and no worse than
the mean of all plotted chances at every age. -/
theorem normal_least_iff_free (hs : FreePoints w p a x b) (ha : ∀ i, a i = ⊥) (hb : ∀ i, b i = ⊤) :
    (∃ θ, IsLeast spreads normalF w p a x b θ) ↔ ∃ θ ∈ spreads, (∀ j, squares normalF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) ∧
      squares normalF w p a x b θ ≤ off w p fun _ => (∑ i, w i * p i) / ∑ i, w i :=
  least_iff_free (normal_closure' hs) (range_age' normal_family hs) hs ha hb

/-! ## The Logistic -/

/-- **What the limits are, for the Logistic, with or without free points.** The laws that Logistics come as near to as one likes, by their chances at the points, are the
Logistics and the limit laws, all of these and no others. -/
theorem logistic_closure' (hs : FreePoints w p a x b) : closure (members spreads logisticF a x b) = members spreads logisticF a x b ∪ {L | IsLimitLaw' a x b L} :=
  closure_age' logistic_tame logistic_family hs

/-- **Theorem 35, part 3, for the Logistic, with or without free points.** There is a best answer if and only if some Logistic is no worse than every limit law. -/
theorem logistic_least_iff' (hs : FreePoints w p a x b) :
    (∃ θ, IsLeast spreads logisticF w p a x b θ) ↔ ∃ θ ∈ spreads, ∀ L, IsLimitLaw' a x b L → squares logisticF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (logistic_closure' hs) (range_age' logistic_family hs)

/-- Of the Logistics and the limit laws together one is always the lowest. -/
theorem logistic_lowest' (hs : FreePoints w p a x b) : ∃ L, (L ∈ members spreads logisticF a x b ∨ IsLimitLaw' a x b L) ∧
    ∀ L', (L' ∈ members spreads logisticF a x b ∨ IsLimitLaw' a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (logistic_closure' hs) (range_age' logistic_family hs) spreads_nonempty

/-- One limit law that is better than every Logistic leaves no best answer. -/
theorem logistic_none' (hs : FreePoints w p a x b) {L : ι → ℝ} (hL : IsLimitLaw' a x b L) (h : ∀ θ ∈ spreads, off w p L < squares logisticF w p a x b θ) :
    ¬∃ θ, IsLeast spreads logisticF w p a x b θ :=
  none_of_closure (logistic_closure' hs) (range_age' logistic_family hs) hL h

/-- **That there is a best answer, by ranges of the tilts**, with or without free points. Some Logistic is no worse than the step at each age with the mean of the plotted
chances there, and no worse than the law `k = 0` with the mean of those of the free points; and ranges of `k` without 0 inside cover the rest of the line, over each of which
the sum of squares is, by the ends of the range, no less than that of the Logistic. Then there is a best answer. -/
theorem logistic_least_of_ranges' (hs : FreePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ spreads) {κ : Type*} {k0 k1 : κ → EReal}
    (side : ∀ j, k1 j ≤ 0 ∨ 0 ≤ k0 j) (cover : ∀ k : ℝ, k ≠ 0 → ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j)
    (far : ∀ j, squares logisticF w p a x b θ ≤ freeBound w p a x b (k0 j) (k1 j))
    (flat : squares logisticF w p a x b θ ≤ off w p fun i => freeTilt 0 (freeMean w p a b) (a i) (x i) (b i))
    (steps : ∀ j, squares logisticF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast spreads logisticF w p a x b θ :=
  least_of_ranges' (logistic_closure' hs) (range_age' logistic_family hs) hs hθ side cover far flat steps

/-- **Without windows**: there is a best answer if and only if some Logistic is no worse than the step at each age with the mean of the plotted chances there, and no worse
than the mean of all plotted chances at every age. -/
theorem logistic_least_iff_free (hs : FreePoints w p a x b) (ha : ∀ i, a i = ⊥) (hb : ∀ i, b i = ⊤) :
    (∃ θ, IsLeast spreads logisticF w p a x b θ) ↔ ∃ θ ∈ spreads, (∀ j, squares logisticF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) ∧
      squares logisticF w p a x b θ ≤ off w p fun _ => (∑ i, w i * p i) / ∑ i, w i :=
  least_iff_free (logistic_closure' hs) (range_age' logistic_family hs) hs ha hb

/-! ## The LogNormal -/

/-- **What the limits are, for the LogNormal, with or without free points.** The laws that LogNormals come as near to as one likes, by their chances at the points, are the
LogNormals and the limit laws, all of these and no others. -/
theorem logNormal_closure' (hs : FreeAgePoints w p a x b) : closure (members spreads logNormalF a x b) = members spreads logNormalF a x b ∪ {L | IsAgeLimit' a x b L} :=
  closure_log' normal_tame logNormal_family hs

/-- **Theorem 35, part 3, for the LogNormal, with or without free points.** There is a best answer if and only if some LogNormal is no worse than every limit law. -/
theorem logNormal_least_iff' (hs : FreeAgePoints w p a x b) :
    (∃ θ, IsLeast spreads logNormalF w p a x b θ) ↔ ∃ θ ∈ spreads, ∀ L, IsAgeLimit' a x b L → squares logNormalF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (logNormal_closure' hs) (range_log' logNormal_family hs)

/-- Of the LogNormals and the limit laws together one is always the lowest. -/
theorem logNormal_lowest' (hs : FreeAgePoints w p a x b) : ∃ L, (L ∈ members spreads logNormalF a x b ∨ IsAgeLimit' a x b L) ∧
    ∀ L', (L' ∈ members spreads logNormalF a x b ∨ IsAgeLimit' a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (logNormal_closure' hs) (range_log' logNormal_family hs) spreads_nonempty

/-- One limit law that is better than every LogNormal leaves no best answer. -/
theorem logNormal_none' (hs : FreeAgePoints w p a x b) {L : ι → ℝ} (hL : IsAgeLimit' a x b L) (h : ∀ θ ∈ spreads, off w p L < squares logNormalF w p a x b θ) :
    ¬∃ θ, IsLeast spreads logNormalF w p a x b θ :=
  none_of_closure (logNormal_closure' hs) (range_log' logNormal_family hs) hL h

/-- **That there is a best answer, by ranges of the tilts**, with or without free points. Some LogNormal is no worse than the step at each age with the mean of the plotted
chances there, and no worse than the law `k = 0` with the mean of those of the free points; and ranges of `k` without 0 inside cover the rest of the line, over each of which
the sum of squares is, by the ends of the range, no less than that of the LogNormal. Then there is a best answer. -/
theorem logNormal_least_of_ranges' (hs : FreeAgePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ spreads) {κ : Type*} {k0 k1 : κ → EReal}
    (side : ∀ j, k1 j ≤ 0 ∨ 0 ≤ k0 j) (cover : ∀ k : ℝ, k ≠ 0 → ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j)
    (far : ∀ j, squares logNormalF w p a x b θ ≤ freeAgeBound w p a x b (k0 j) (k1 j))
    (flat : squares logNormalF w p a x b θ ≤ off w p fun i => freeAgeTilt 0 (freeAgeMean w p a b) (a i) (x i) (b i))
    (steps : ∀ j, squares logNormalF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast spreads logNormalF w p a x b θ :=
  least_of_ranges_log' normal_tame logNormal_family hs hθ side cover far flat steps

/-- **Without windows**: there is a best answer if and only if some LogNormal is no worse than the step at each age with the mean of the plotted chances there, and no worse
than the mean of all plotted chances at every age. -/
theorem logNormal_least_iff_free (hs : FreeAgePoints w p a x b) (ha : ∀ i, a i ≤ 0) (hb : ∀ i, b i = ⊤) :
    (∃ θ, IsLeast spreads logNormalF w p a x b θ) ↔ ∃ θ ∈ spreads, (∀ j, squares logNormalF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) ∧
      squares logNormalF w p a x b θ ≤ off w p fun _ => (∑ i, w i * p i) / ∑ i, w i :=
  least_iff_free_log normal_tame logNormal_family hs ha hb

/-! ## The LogLogistic -/

/-- **What the limits are, for the LogLogistic, with or without free points.** The laws that LogLogistics come as near to as one likes, by their chances at the points, are
the LogLogistics and the limit laws, all of these and no others. -/
theorem logLogistic_closure' (hs : FreeAgePoints w p a x b) : closure (members scales logLogisticF a x b) = members scales logLogisticF a x b ∪ {L | IsAgeLimit' a x b L} :=
  closure_log' logistic_tame logLogistic_family hs

/-- **Theorem 35, part 3, for the LogLogistic, with or without free points.** There is a best answer if and only if some LogLogistic is no worse than every limit law. -/
theorem logLogistic_least_iff' (hs : FreeAgePoints w p a x b) :
    (∃ θ, IsLeast scales logLogisticF w p a x b θ) ↔ ∃ θ ∈ scales, ∀ L, IsAgeLimit' a x b L → squares logLogisticF w p a x b θ ≤ off w p L :=
  least_iff_of_closure (logLogistic_closure' hs) (range_log' logLogistic_family hs)

/-- Of the LogLogistics and the limit laws together one is always the lowest. -/
theorem logLogistic_lowest' (hs : FreeAgePoints w p a x b) : ∃ L, (L ∈ members scales logLogisticF a x b ∨ IsAgeLimit' a x b L) ∧
    ∀ L', (L' ∈ members scales logLogisticF a x b ∨ IsAgeLimit' a x b L') → off w p L ≤ off w p L' :=
  lowest_of_closure (logLogistic_closure' hs) (range_log' logLogistic_family hs) scales_nonempty

/-- One limit law that is better than every LogLogistic leaves no best answer. -/
theorem logLogistic_none' (hs : FreeAgePoints w p a x b) {L : ι → ℝ} (hL : IsAgeLimit' a x b L) (h : ∀ θ ∈ scales, off w p L < squares logLogisticF w p a x b θ) :
    ¬∃ θ, IsLeast scales logLogisticF w p a x b θ :=
  none_of_closure (logLogistic_closure' hs) (range_log' logLogistic_family hs) hL h

/-- **That there is a best answer, by ranges of the tilts**, with or without free points. Some LogLogistic is no worse than the step at each age with the mean of the plotted
chances there, and no worse than the law `k = 0` with the mean of those of the free points; and ranges of `k` without 0 inside cover the rest of the line, over each of which
the sum of squares is, by the ends of the range, no less than that of the LogLogistic. Then there is a best answer. -/
theorem logLogistic_least_of_ranges' (hs : FreeAgePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ scales) {κ : Type*} {k0 k1 : κ → EReal}
    (side : ∀ j, k1 j ≤ 0 ∨ 0 ≤ k0 j) (cover : ∀ k : ℝ, k ≠ 0 → ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j)
    (far : ∀ j, squares logLogisticF w p a x b θ ≤ freeAgeBound w p a x b (k0 j) (k1 j))
    (flat : squares logLogisticF w p a x b θ ≤ off w p fun i => freeAgeTilt 0 (freeAgeMean w p a b) (a i) (x i) (b i))
    (steps : ∀ j, squares logLogisticF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast scales logLogisticF w p a x b θ :=
  least_of_ranges_log' logistic_tame logLogistic_family hs hθ side cover far flat steps

/-- **Without windows**: there is a best answer if and only if some LogLogistic is no worse than the step at each age with the mean of the plotted chances there, and no worse
than the mean of all plotted chances at every age. -/
theorem logLogistic_least_iff_free (hs : FreeAgePoints w p a x b) (ha : ∀ i, a i ≤ 0) (hb : ∀ i, b i = ⊤) :
    (∃ θ, IsLeast scales logLogisticF w p a x b θ) ↔ ∃ θ ∈ scales, (∀ j, squares logLogisticF w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) ∧
      squares logLogisticF w p a x b θ ≤ off w p fun _ => (∑ i, w i * p i) / ∑ i, w i :=
  least_iff_free_log logistic_tame logLogistic_family hs ha hb

end Surpyval.MeasureWindowFree

#print axioms Surpyval.MeasureWindowFree.limitLaw_old
#print axioms Surpyval.MeasureWindowFree.limitLaw_free
#print axioms Surpyval.MeasureWindowFree.free_limit
#print axioms Surpyval.MeasureWindowFree.closure_parts'
#print axioms Surpyval.MeasureWindowFree.ageLimit_old
#print axioms Surpyval.MeasureWindowFree.ageLimit_iff'
#print axioms Surpyval.MeasureWindowFree.flat_lowest
#print axioms Surpyval.MeasureWindowFree.free_bound
#print axioms Surpyval.MeasureWindowFree.least_of_ranges'
#print axioms Surpyval.MeasureWindowFree.least_iff_free
#print axioms Surpyval.MeasureWindowFree.normal_closure'
#print axioms Surpyval.MeasureWindowFree.normal_least_iff'
#print axioms Surpyval.MeasureWindowFree.normal_lowest'
#print axioms Surpyval.MeasureWindowFree.normal_none'
#print axioms Surpyval.MeasureWindowFree.normal_least_of_ranges'
#print axioms Surpyval.MeasureWindowFree.normal_least_iff_free
#print axioms Surpyval.MeasureWindowFree.logistic_closure'
#print axioms Surpyval.MeasureWindowFree.logistic_least_iff'
#print axioms Surpyval.MeasureWindowFree.logistic_lowest'
#print axioms Surpyval.MeasureWindowFree.logistic_none'
#print axioms Surpyval.MeasureWindowFree.logistic_least_of_ranges'
#print axioms Surpyval.MeasureWindowFree.logistic_least_iff_free
#print axioms Surpyval.MeasureWindowFree.logNormal_closure'
#print axioms Surpyval.MeasureWindowFree.logNormal_least_iff'
#print axioms Surpyval.MeasureWindowFree.logNormal_lowest'
#print axioms Surpyval.MeasureWindowFree.logNormal_none'
#print axioms Surpyval.MeasureWindowFree.logNormal_least_of_ranges'
#print axioms Surpyval.MeasureWindowFree.logNormal_least_iff_free
#print axioms Surpyval.MeasureWindowFree.logLogistic_closure'
#print axioms Surpyval.MeasureWindowFree.logLogistic_least_iff'
#print axioms Surpyval.MeasureWindowFree.logLogistic_lowest'
#print axioms Surpyval.MeasureWindowFree.logLogistic_none'
#print axioms Surpyval.MeasureWindowFree.logLogistic_least_of_ranges'
#print axioms Surpyval.MeasureWindowFree.logLogistic_least_iff_free
