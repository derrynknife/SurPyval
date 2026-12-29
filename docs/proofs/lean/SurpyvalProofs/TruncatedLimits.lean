import SurpyvalProofs.TruncatedFour
import SurpyvalProofs.TruncatedTouch

/-!
# What the members of a family tend to inside the windows

The section *The limits* of `docs/proofs/truncated.rst`: the four laws that a member can tend to, and what the
log-likelihood tends to with each.

* `touchValue`: one time, touched from both sides (`T` of the page), where `Touched` holds;
* `flatValue`: the flat law (`A`), where `FlatAllowed` holds;
* `fallValue H`: the density `exp (-H y)` (`X_+`), where `FallAllowed` holds;
* the last of the mirror image: rising exponentially (`X_-`).

`limitTop D` is the page's `B`: the least upper bound of all of them, minus infinity if all are ruled out.

`Far` says how members go out to the right, with the top of the law far below every age: then the hazard is the same at
every age in the end, and `Steady` is what is asked of a law for that. The page's four laws have it, and so have their mirror
images.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLimits

open TruncatedDefinitions TruncatedRates TruncatedTouch

/-! ## The values -/

/-- `exp (-H y)`, and 0 at infinity. -/
noncomputable def fade (H : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (x : ℝ) => exp (-(H * x))

@[simp] lemma fade_top (H : ℝ) : fade H ⊤ = 0 := rfl
@[simp] lemma fade_coe (H x : ℝ) : fade H (x : EReal) = exp (-(H * x)) := rfl

/-- The integral of `exp (-H y)` from `p` to `q` (`fallChance_eq`). -/
noncomputable def fallChance (H : ℝ) (p q : EReal) : ℝ := (fade H p - fade H q) / H

noncomputable def fallSeen (H : ℝ) : LineSeen → ℝ
  | .at y => exp (-(H * y))
  | .within p q => fallChance H p q

open Classical in
/-- What a row adds under the law `exp (-H y)`: nothing without a start of its window, as all other failures are before every age. -/
noncomputable def fallAdd (H : ℝ) (row : LineRow) : ℝ :=
  if row.l = ⊥ then 0 else row.n * (log (fallSeen H row.seen) - log (fallChance H row.l row.r))

/-- The length of what is known, 1 for a failure at a known time. -/
noncomputable def flatLen : LineSeen → ℝ
  | .at _ => 1
  | .within p q => q.toReal - p.toReal

open Classical in
/-- What a row in a window with two finite ends adds under the flat law. -/
noncomputable def flatAdd (row : LineRow) : ℝ :=
  if row.l = ⊥ ∨ row.r = ⊤ then 0 else row.n * (log (flatLen row.seen) - log (row.r.toReal - row.l.toReal))

section
variable {ι : Type*} [Fintype ι]

/-- The `X_+ (H)` of the page. -/
noncomputable def fallValue (D : ι → LineRow) (H : ℝ) : ℝ := ∑ i, fallAdd H (D i)

open Classical in
/-- The weight of the units without a window that were found failed. -/
noncomputable def foundWeight (D : ι → LineRow) : ℝ := ∑ i, if (D i).l = ⊥ ∧ (D i).r = ⊤ ∧ (D i).starts = ⊥ then (D i).n else 0

open Classical in
/-- The weight of the units without a window that were still running. -/
noncomputable def runWeight (D : ι → LineRow) : ℝ := ∑ i, if (D i).l = ⊥ ∧ (D i).r = ⊤ ∧ (D i).stops = ⊤ then (D i).n else 0

/-- The `A` of the page. -/
noncomputable def flatValue (D : ι → LineRow) : ℝ := ∑ i, flatAdd (D i) + split (foundWeight D) (runWeight D)

end

/-! ## When a limit is not ruled out -/

variable {ι : Type*}

/-- One time is touched from both sides, and no row is a failure at a known time. -/
def Touched (D : ι → LineRow) (c : ℝ) : Prop := lastStart D = c ∧ firstEnd D = c ∧ ¬ SomeKnown D

/-- No row with two finite ends has a window with an open end. -/
def FlatAllowed (D : ι → LineRow) : Prop := ∀ i, ∀ p q : ℝ, (D i).starts = p → (D i).stops = q → (D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤

/-- No row without a start of its window has a finite start. -/
def FallAllowed (D : ι → LineRow) : Prop := ∀ i, (D i).l = ⊥ → (D i).starts = ⊥

/-- The mirror image of the data. -/
noncomputable def mirror (D : ι → LineRow) : ι → LineRow := fun i => (D i).flip

/-- All values that the log-likelihood can tend to. -/
def limitValues [Fintype ι] (D : ι → LineRow) : Set EReal :=
  {x | ∃ c : ℝ, Touched D c ∧ x = (split (endWeight D c) (startWeight D c) : ℝ)} ∪ {x | FlatAllowed D ∧ x = (flatValue D : ℝ)} ∪
    ({x | FallAllowed D ∧ ∃ H : ℝ, 0 < H ∧ x = (fallValue D H : ℝ)} ∪ {x | FallAllowed (mirror D) ∧ ∃ H : ℝ, 0 < H ∧ x = (fallValue (mirror D) H : ℝ)})

/-- The `B` of the page. -/
noncomputable def limitTop [Fintype ι] (D : ι → LineRow) : EReal := sSup (limitValues D)

/-! ## A law that goes far below every age -/

/-- The hazard tends to a number, or grows without end but not faster than an exponential. -/
def Steady (L : Law) : Prop := (∃ k, 0 < k ∧ Tendsto (haz L) atTop (𝓝 k)) ∨
  (Tendsto (haz L) atTop atTop ∧ ∃ K, 0 < K ∧ ∀ z t, 0 ≤ z → 0 ≤ t → haz L (z + t) ≤ exp (K * t) * haz L z)

/-- The members `(a, b)` go out with the top of the law far below every age, and their hazard tends to `H` at every age. -/
structure Far {α : Type*} (L : Law) (u : Filter α) (a b : α → ℝ) (H : ℝ) : Prop where
  pos : ∀ᶠ k in u, 0 < a k
  far : ∀ y, Tendsto (fun k => a k * y + b k) u atTop
  rate : ∀ y, Tendsto (fun k => a k * haz L (a k * y + b k)) u (𝓝 H)
  even : ∀ c y, c ≤ y → Tendsto (fun k => haz L (a k * y + b k) / haz L (a k * c + b k)) u (𝓝 1)

/-- One age is enough. -/
theorem Steady.far {L : Law} (hT : Tame L) (hs : Steady L) {α : Type*} {u : Filter α} {a b : α → ℝ} {A H : ℝ} (h0 : ∀ᶠ k in u, 0 < a k) (hA : ∀ᶠ k in u, a k ≤ A)
    (hb : Tendsto b u atTop) {c : ℝ} (hc : Tendsto (fun k => a k * haz L (a k * c + b k)) u (𝓝 H)) : Far L u a b H := by
  have far : ∀ y, Tendsto (fun k => a k * y + b k) u atTop := fun y => by
    refine tendsto_atTop_add_left_of_le' u (-(A * |y|)) ?_ hb
    filter_upwards [h0, hA] with k h1 h2
    nlinarith [neg_abs_le y, mul_le_mul_of_nonneg_right h2 (abs_nonneg y), mul_le_mul_of_nonneg_left (neg_abs_le y) h1.le]
  rcases hs with ⟨k0, hk0, hk⟩ | ⟨hi, K, hK, hg⟩
  · have ha : Tendsto a u (𝓝 (H / k0)) := by
      refine (hc.div (hk.comp (far c)) hk0.ne').congr fun k => ?_
      have := (haz_pos (L := L) (a k * c + b k)).ne'
      simp only [Pi.div_apply, Function.comp_apply]; field_simp
    refine ⟨h0, far, fun y => ?_, fun c' y _ => ?_⟩
    · have := ha.mul (hk.comp (far y))
      rwa [div_mul_cancel₀ _ hk0.ne'] at this
    · have := (hk.comp (far y)).div (hk.comp (far c')) hk0.ne'
      rwa [div_self hk0.ne'] at this
  · have ha : Tendsto a u (𝓝 0) := by
      refine (hc.div_atTop (hi.comp (far c))).congr fun k => ?_
      have := (haz_pos (L := L) (a k * c + b k)).ne'
      simp only [Function.comp_apply]; field_simp
    have even : ∀ c y, c ≤ y → Tendsto (fun k => haz L (a k * y + b k) / haz L (a k * c + b k)) u (𝓝 1) := fun c' y hy => by
      have up : Tendsto (fun k => exp (K * (a k * (y - c')))) u (𝓝 1) := by
        have := (continuous_exp.tendsto _).comp ((ha.mul_const (y - c')).const_mul K)
        simpa [Function.comp_def] using this
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds up ?_ ?_
      · filter_upwards [h0] with k h1
        rw [one_le_div (haz_pos _)]
        exact hT.haz_mono (by nlinarith)
      · filter_upwards [h0, (far c').eventually_ge_atTop 0] with k h1 h2
        rw [div_le_iff₀ (haz_pos _)]
        have := hg (a k * c' + b k) (a k * (y - c')) h2 (mul_nonneg h1.le (sub_nonneg.mpr hy))
        rwa [show a k * c' + b k + a k * (y - c') = a k * y + b k by ring] at this
    refine ⟨h0, far, fun y => ?_, even⟩
    rcases le_total c y with h | h
    · have := hc.mul (even c y h)
      rw [mul_one] at this
      refine this.congr fun k => ?_
      have := (haz_pos (L := L) (a k * c + b k)).ne'
      field_simp
    · have := hc.div (even y c h) one_ne_zero
      rw [div_one] at this
      refine this.congr fun k => ?_
      have := (haz_pos (L := L) (a k * c + b k)).ne'
      have := (haz_pos (L := L) (a k * y + b k)).ne'
      simp only [Pi.div_apply]; field_simp

/-- For every hazard there are such members. -/
theorem Steady.exists_far {L : Law} (hT : Tame L) (hs : Steady L) {H : ℝ} (hH : 0 < H) : ∃ a b : ℕ → ℝ, Tendsto b atTop atTop ∧ Far L atTop a b H := by
  refine ⟨fun k => H / haz L k, fun k => k, tendsto_natCast_atTop_atTop, ?_⟩
  refine hs.far hT (A := H / haz L 0) (c := 0) (.of_forall fun k => div_pos hH (haz_pos _)) (.of_forall fun k => ?_) tendsto_natCast_atTop_atTop ?_
  · have := haz_pos (L := L) 0
    have := hT.haz_mono (Nat.cast_nonneg (α := ℝ) k)
    gcongr
  · refine tendsto_const_nhds.congr fun k => ?_
    have := (haz_pos (L := L) k).ne'
    simp only [mul_zero, zero_add]; field_simp

/-! ## The four laws -/

lemma normal_steady : Steady normal := by
  have p := hazN_pos 0
  refine .inr ⟨?_, 1 / hazN 0, by positivity, fun z t hz ht => ?_⟩
  · refine tendsto_atTop_mono (fun z => ?_) tendsto_id
    rw [haz_normal]; exact (lt_hazN z).le
  · rw [haz_normal, haz_normal]
    have h1 := hazN_lipschitz (show z ≤ z + t by linarith)
    have h2 := hazN_mono.monotone hz
    have h3 := add_one_le_exp (1 / hazN 0 * t)
    have h4 : t ≤ 1 / hazN 0 * t * hazN z := by
      calc t = 1 / hazN 0 * t * hazN 0 := by field_simp
        _ ≤ _ := by gcongr
    nlinarith [mul_le_mul_of_nonneg_right h3 (hazN_pos z).le]

lemma logistic_steady : Steady logistic := .inl ⟨1, one_pos, by
  have : Tendsto (fun z : ℝ => 1 / (1 + exp (-z))) atTop (𝓝 (1 / (1 + 0))) := by
    simpa using (tendsto_exp_neg_atTop_nhds_zero.const_add 1).inv₀ (by norm_num)
  rw [add_zero, div_one] at this
  exact this.congr fun z => (haz_logistic z).symm⟩

lemma smallest_steady : Steady smallest := .inr ⟨tendsto_exp_atTop.congr fun z => (haz_smallest z).symm, 1, one_pos, fun z t _ _ => by
  rw [haz_smallest, haz_smallest, exp_add, one_mul, mul_comm]⟩

lemma smallest_flip_steady : Steady smallest.flip := .inl ⟨1, one_pos, by
  -- `x e^{-x} / (1 - e^{-x})` tends to 1 as `x` falls to 0
  have h1 : Tendsto (fun x : ℝ => (exp x - 1) / x) (𝓝[>] 0) (𝓝 1) := by
    have := (hasDerivAt_exp 0).tendsto_slope_zero_right
    simp only [zero_add, exp_zero, smul_eq_mul] at this
    exact this.congr fun x => by rw [div_eq_inv_mul]
  have h2 : Tendsto (fun z : ℝ => exp (-z)) atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨tendsto_exp_neg_atTop_nhds_zero, .of_forall fun z => exp_pos _⟩
  have h3 := (h1.comp h2).inv₀ one_ne_zero
  rw [inv_one] at h3
  refine h3.congr fun z => ?_
  have e : exp (-exp (-z)) = (exp (exp (-z)))⁻¹ := exp_neg _
  have : 0 < exp (exp (-z)) - 1 := by have := add_one_lt_exp (exp_pos (-z)).ne'; have := exp_pos (-z); linarith
  rw [haz_flip]
  simp only [Function.comp_apply, rev, smallest, e]
  have := exp_pos (-z); have := exp_pos (exp (-z))
  field_simp⟩

lemma logistic_flip : logistic.flip = logistic := Law.ext' (fun z => by
    simp only [Law.flip, logistic, neg_neg, exp_neg]; have := exp_pos z; field_simp; ring) fun z => by
    simp only [Law.flip, logistic, neg_neg, exp_neg]; have := exp_pos z; field_simp; ring

lemma largest_flip : largest.flip = smallest := Law.ext' (fun z => by simp [largest, smallest, Law.flip]) fun z => by simp [largest, smallest, Law.flip]

lemma _root_.Surpyval.TruncatedDefinitions.Family.steady : ∀ F : Family, Steady F.law ∧ Steady F.law.flip
  | .normal => ⟨normal_steady, normal_flip.symm ▸ normal_steady⟩
  | .logistic => ⟨logistic_steady, logistic_flip.symm ▸ logistic_steady⟩
  | .smallest => ⟨smallest_steady, smallest_flip_steady⟩
  | .largest => ⟨show Steady largest from largest_eq ▸ smallest_flip_steady, show Steady largest.flip from largest_flip.symm ▸ smallest_steady⟩

end Surpyval.TruncatedLimits
