import SurpyvalProofs.FrailtyRuleInspected
import SurpyvalProofs.FrailtyTaylorCorners

/-!
# The trapezoid rule for the slopes of the likelihood of a group with units inspected

The text after Lemma 5 of `docs/proofs/frailty.rst`. The integrand of a slope is, but for a constant, that of the
likelihood of a group in which one unit is another: so Lemma 5 is for it too, with one more in `m`.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyInspected Surpyval.FrailtyRuleInspected Surpyval.FrailtyTaylorNumbers Surpyval.FrailtyTaylorCorners

namespace Surpyval.FrailtyRuleSlopes

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq ι] [DecidableEq γ]

/-! ## The parts of a slope -/

/-- What a unit's factor becomes in a slope in `φ`: `u A exp (-u A)` or `u B exp (-u B)` for a unit inspected (`b` says
which), `u H exp (-u H)` for a running unit, and a power of `u H` more for a failure. -/
noncomputable def part (φ : κ → ℝ) (b : Bool) (u : ℝ) : Unit κ → ℝ
  | .failed y o => u * exp (level φ y o) * (u * exp (level φ y o) * exp (-(u * exp (level φ y o))))
  | .running y o => u * exp (level φ y o) * exp (-(u * exp (level φ y o)))
  | .between yL oL yR oR => if b then u * exp (level φ yR oR) * exp (-(u * exp (level φ yR oR)))
      else u * exp (level φ yL oL) * exp (-(u * exp (level φ yL oL)))
  | .foundFailed yR oR => u * exp (level φ yR oR) * exp (-(u * exp (level φ yR oR)))

/-- The slope of a unit's factor in the direction `v`, by its parts. -/
noncomputable def unitSlope (φ v : κ → ℝ) (u : ℝ) : Unit κ → ℝ
  | .failed y o => y ⬝ᵥ v * ((Unit.failed y o).lik φ u - part φ true u (.failed y o))
  | .running y o => -(y ⬝ᵥ v) * part φ true u (.running y o)
  | .between yL oL yR oR => yR ⬝ᵥ v * part φ true u (.between yL oL yR oR) -
      yL ⬝ᵥ v * part φ false u (.between yL oL yR oR)
  | .foundFailed yR oR => yR ⬝ᵥ v * part φ true u (.foundFailed yR oR)

/-- The parts are those of the slopes. -/
theorem lik_slope (φ v : κ → ℝ) (u : ℝ) (x : Unit κ) :
    HasDerivAt (fun t : ℝ => x.lik (φ + t • v) u) (unitSlope φ v u x) 0 := by
  have H (y : κ → ℝ) (o : ℝ) : HasDerivAt (fun t : ℝ => exp (level (φ + t • v) y o)) (exp (level φ y o) * y ⬝ᵥ v) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => level (φ + t • v) y o) (y ⬝ᵥ v) 0 := by
      have e : (fun t : ℝ => level (φ + t • v) y o) = fun t => level φ y o + t * y ⬝ᵥ v := by
        ext t; unfold level; rw [dotProduct_add, dotProduct_smul, smul_eq_mul]; ring
      rw [e]; exact (((hasDerivAt_id' (0 : ℝ)).mul_const _).const_add _).congr_deriv (one_mul _)
    have h2 := h1.exp
    simpa using h2
  have E (y : κ → ℝ) (o : ℝ) : HasDerivAt (fun t : ℝ => exp (-(u * exp (level (φ + t • v) y o))))
      (-(y ⬝ᵥ v) * (u * exp (level φ y o) * exp (-(u * exp (level φ y o))))) 0 := by
    have h := ((H y o).const_mul u).fun_neg.exp
    simp only [zero_smul, add_zero] at h
    exact h.congr_deriv (by ring)
  cases x with
  | failed y o =>
    have h := ((H y o).const_mul u).fun_mul (E y o)
    simp only [zero_smul, add_zero] at h
    exact h.congr_deriv (by simp only [unitSlope, part, Unit.lik]; ring)
  | running y o => exact E y o
  | between yL oL yR oR =>
    exact ((E yL oL).fun_sub (E yR oR)).congr_deriv (by
      simp only [unitSlope, part, ite_true, Bool.false_eq_true, ite_false]; ring)
  | foundFailed yR oR =>
    exact ((E yR oR).const_sub 1).congr_deriv (by simp only [unitSlope, part]; ring)

/-- The integrand of a part of a slope, but for the law: the part of the unit `i` and the factors of the others. -/
noncomputable def groupPart (d : Inspected κ ι γ) (φ : κ → ℝ) (i : ι) (b : Bool) (u : ℝ) : ℝ :=
  part φ b u (d.unit i) * ∏ k ∈ (Finset.univ.filter fun k => d.group k = d.group i).erase i, (d.unit k).lik φ u

/-! ## The same as a likelihood -/

/-- The unit whose likelihood is the part, but for a constant. -/
noncomputable def other (b : Bool) : Unit κ → Unit κ
  | .failed y o => .failed y (o - log 2)
  | .running y o => .failed y o
  | .between yL oL yR oR => if b then .failed yR oR else .failed yL oL
  | .foundFailed yR oR => .failed yR oR

/-- A failure's part is that of two failures with half its hazard each. -/
def isFailed : Unit κ → Bool
  | .failed _ _ => true
  | _ => false

/-- The data in which the unit `i` is `other`, and with a failure more if `i` is one. -/
noncomputable def swap (d : Inspected κ ι γ) (i : ι) (b : Bool) : Inspected κ (Option ι) (Option γ) where
  unit k := k.elim (other b (d.unit i)) fun k => if k = i then other b (d.unit i) else d.unit k
  group k := k.elim (if isFailed (d.unit i) then some (d.group i) else none) fun k => some (d.group k)
  shape := d.shape

/-- The constant: 4 for a failure. -/
noncomputable def fold : Unit κ → ℝ
  | .failed _ _ => 4
  | _ => 1

lemma fold_pos (x : Unit κ) : 0 < fold x := by cases x <;> norm_num [fold]

lemma swap_range (d : Inspected κ ι γ) (i : ι) (b : Bool) : (swap d i b).range = d.range := rfl

lemma other_legal (b : Bool) (S : Set (κ → ℝ)) (x : Unit κ) : (other b x).Legal S := by
  cases x with
  | between => cases b <;> trivial
  | _ => trivial

lemma swap_legal {d : Inspected κ ι γ} (hd : d.Legal) (i : ι) (b : Bool) : (swap d i b).Legal := by
  intro k
  rw [swap_range]
  cases k with
  | none => exact other_legal b _ _
  | some k =>
    change (if k = i then other b (d.unit i) else d.unit k).Legal d.range
    split_ifs
    · exact other_legal b _ _
    · exact hd k

lemma part_other (φ : κ → ℝ) (b : Bool) (u : ℝ) (x : Unit κ) :
    part φ b u x = fold x * ((if isFailed x then (other b x).lik φ u else 1) * (other b x).lik φ u) := by
  cases x with
  | failed y o =>
    have e : exp (level φ y (o - log 2)) = exp (level φ y o) / 2 := by
      unfold level; rw [← add_sub_assoc, exp_sub, exp_log two_pos]
    simp only [part, fold, isFailed, other, Unit.lik, ite_true, e]
    have : exp (-(u * exp (level φ y o))) = exp (-(u * (exp (level φ y o) / 2))) * exp (-(u * (exp (level φ y o) / 2))) := by
      rw [← exp_add]; congr 1; ring
    rw [this]; ring
  | running y o => simp [part, fold, isFailed, other, Unit.lik]
  | between yL oL yR oR => cases b <;> simp [part, fold, isFailed, other, Unit.lik]
  | foundFailed yR oR => simp [part, fold, isFailed, other, Unit.lik]

lemma swap_lik (d : Inspected κ ι γ) (φ : κ → ℝ) (i : ι) (b : Bool) (u : ℝ) :
    groupPart d φ i b u = fold (d.unit i) * (swap d i b).lik φ (some (d.group i)) u := by
  unfold groupPart Inspected.lik
  rw [part_other, Finset.prod_filter, Fintype.prod_option]
  have h1 : (if (swap d i b).group none = some (d.group i) then ((swap d i b).unit none).lik φ u else 1) =
      if isFailed (d.unit i) then (other b (d.unit i)).lik φ u else 1 := by
    change (if (if isFailed (d.unit i) then some (d.group i) else none) = some (d.group i) then
      (other b (d.unit i)).lik φ u else 1) = _
    cases isFailed (d.unit i) <;> simp
  have h2 : (∏ k : ι, if (swap d i b).group (some k) = some (d.group i) then ((swap d i b).unit (some k)).lik φ u else 1) =
      (other b (d.unit i)).lik φ u *
        ∏ k ∈ (Finset.univ.filter fun k => d.group k = d.group i).erase i, (d.unit k).lik φ u := by
    have e (k : ι) : (if (swap d i b).group (some k) = some (d.group i) then ((swap d i b).unit (some k)).lik φ u else 1) =
        if d.group k = d.group i then (if k = i then other b (d.unit i) else d.unit k).lik φ u else 1 := by
      change (if some (d.group k) = some (d.group i) then (if k = i then other b (d.unit i) else d.unit k).lik φ u else 1) = _
      simp only [Option.some.injEq]
    simp only [e]
    rw [← Finset.prod_filter, ← Finset.mul_prod_erase _ _ (show i ∈ Finset.univ.filter fun k => d.group k = d.group i by simp)]
    congr 1
    · simp
    · exact Finset.prod_congr rfl fun k hk => by rw [ite_eq_right (Finset.ne_of_mem_erase hk)]
  rw [h1, h2]; ring

lemma swap_number (d : Inspected κ ι γ) (i : ι) (b : Bool) :
    number (swap d i b) (some (d.group i)) ≤ number d (d.group i) + 1 := by
  have so (b : Bool) (x : Unit κ) : seen (other b x) = 1 := by
    cases x with
    | between => cases b <;> rfl
    | _ => rfl
  unfold number
  rw [Finset.sum_filter, Fintype.sum_option]
  have h1 : (if (swap d i b).group none = some (d.group i) then seen ((swap d i b).unit none) else 0) =
      if isFailed (d.unit i) then 1 else 0 := by
    change (if (if isFailed (d.unit i) then some (d.group i) else none) = some (d.group i) then
      seen (other b (d.unit i)) else 0) = _
    rw [so]; cases isFailed (d.unit i) <;> simp
  have h2 : (∑ k : ι, if (swap d i b).group (some k) = some (d.group i) then seen ((swap d i b).unit (some k)) else 0) =
      1 + ∑ k ∈ (Finset.univ.filter fun k => d.group k = d.group i).erase i, seen (d.unit k) := by
    have e (k : ι) : (if (swap d i b).group (some k) = some (d.group i) then seen ((swap d i b).unit (some k)) else 0) =
        if d.group k = d.group i then seen (if k = i then other b (d.unit i) else d.unit k) else 0 := by
      change (if some (d.group k) = some (d.group i) then seen (if k = i then other b (d.unit i) else d.unit k) else 0) = _
      simp only [Option.some.injEq]
    simp only [e]
    rw [← Finset.sum_filter, ← Finset.add_sum_erase _ _ (show i ∈ Finset.univ.filter fun k => d.group k = d.group i by simp)]
    congr 1
    · simp [so]
    · exact Finset.sum_congr rfl fun k hk => by rw [ite_eq_right (Finset.ne_of_mem_erase hk)]
  rw [h1, h2, ← Finset.add_sum_erase _ _ (show i ∈ Finset.univ.filter fun k => d.group k = d.group i by simp)]
  have : (if isFailed (d.unit i) then 1 else 0) ≤ seen (d.unit i) := by cases d.unit i <;> simp [isFailed, seen]
  omega

/-! ## What multiplies the likelihood -/

/-- The part of a unit over its factor: from `u` to a larger `u'` it falls by no more than `exp ((u' - u) Δ)`, `Δ` the
hazard between the two looks (0 for the others), and rises by no more than `u' / u`. -/
lemma part_ratio {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) (b : Bool) :
    ∃ r : ℝ → ℝ, (∀ u, 0 < u → 0 < r u ∧ part φ b u x = r u * x.lik φ u) ∧ ∀ u u', 0 < u → u ≤ u' →
      r u ≤ r u' * exp ((u' - u) * gap φ x) ∧ r u' ≤ r u * (u' / u) := by
  -- `u H`
  have plain (H : ℝ) (hH : 0 < H) (u u' : ℝ) (hu : 0 < u) (h : u ≤ u') :
      u * H ≤ u' * H * exp ((u' - u) * 0) ∧ u' * H ≤ u * H * (u' / u) := by
    rw [mul_zero, exp_zero, mul_one]
    exact ⟨mul_le_mul_of_nonneg_right h hH.le, le_of_eq (by field_simp)⟩
  -- `x / (exp x - 1)` and `x / (1 - exp (-x))`, `x = u Δ`
  have low (Δ : ℝ) (hΔ : 0 < Δ) (u u' : ℝ) (hu : 0 < u) (h : u ≤ u') :
      shareUp (u * Δ) ≤ shareUp (u' * Δ) * exp ((u' - u) * Δ) ∧ shareUp (u' * Δ) ≤ shareUp (u * Δ) := by
    have m1 : u * Δ ∈ Ioi 0 := mul_pos hu hΔ
    have m2 : u' * Δ ∈ Ioi 0 := mul_pos (hu.trans_le h) hΔ
    have le : u * Δ ≤ u' * Δ := mul_le_mul_of_nonneg_right h hΔ.le
    refine ⟨?_, shareUp_falls m1 m2 le⟩
    have k := shareUp_rest_rises m1 m2 le
    have e (y : ℝ) (hy : y ∈ Ioi (0 : ℝ)) : y + shareUp y = shareUp y * exp y := by
      have : exp y - 1 ≠ 0 := by have hy' : 0 < y := hy; have := add_one_lt_exp hy'.ne'; exact (by linarith : 0 < exp y - 1).ne'
      unfold shareUp; field_simp; ring
    simp only [e _ m1, e _ m2] at k
    have : exp ((u' - u) * Δ) = exp (u' * Δ) / exp (u * Δ) := by rw [← exp_sub]; congr 1; ring
    rw [this, ← mul_div_assoc, le_div_iff₀ (exp_pos _)]; exact k
  have pos (y : ℝ) (hy : 0 < y) : 0 < shareUp y := by
    have := add_one_lt_exp hy.ne'; unfold shareUp; apply div_pos hy; linarith
  -- `1 - exp (-u Δ)` by `shareUp`
  have frac (Δ u : ℝ) (hΔ : 0 < Δ) (hu : 0 < u) : exp (-(u * Δ)) * (u * Δ) = shareUp (u * Δ) * (1 - exp (-(u * Δ))) := by
    have : exp (u * Δ) - 1 ≠ 0 := by have := add_one_lt_exp (mul_pos hu hΔ).ne'; have := mul_pos hu hΔ; exact (by linarith : 0 < exp (u * Δ) - 1).ne'
    have e : exp (-(u * Δ)) * exp (u * Δ) = 1 := by rw [← exp_add]; simp
    unfold shareUp
    rw [div_mul_eq_mul_div, eq_div_iff this]
    linear_combination (u * Δ) * e
  cases x with
  | failed y o =>
    refine ⟨fun u => u * exp (level φ y o), fun u hu => ⟨by positivity, rfl⟩, fun u u' hu h => plain _ (exp_pos _) u u' hu h⟩
  | running y o =>
    refine ⟨fun u => u * exp (level φ y o), fun u hu => ⟨by positivity, rfl⟩, fun u u' hu h => plain _ (exp_pos _) u u' hu h⟩
  | foundFailed yR oR =>
    refine ⟨fun u => shareUp (u * exp (level φ yR oR)), fun u hu => ⟨pos _ (by positivity), ?_⟩, fun u u' hu h => ?_⟩
    · have := frac (exp (level φ yR oR)) u (exp_pos _) hu
      simp only [part, Unit.lik]; linarith
    · obtain ⟨a, b⟩ := low (exp (level φ yR oR)) (exp_pos _) u u' hu h
      refine ⟨a, b.trans (le_mul_of_one_le_right (pos _ (by positivity)).le ?_)⟩
      rw [le_div_iff₀ hu]; linarith
  | between yL oL yR oR =>
    obtain ⟨A, hA⟩ : ∃ A, A = exp (level φ yL oL) := ⟨_, rfl⟩
    obtain ⟨B, hB⟩ : ∃ B, B = exp (level φ yR oR) := ⟨_, rfl⟩
    have A0 : 0 < A := by rw [hA]; exact exp_pos _
    have hAB : A < B := by rw [hA, hB]; exact exp_lt_exp.mpr (hx φ hφ)
    have D0 : 0 < B - A := sub_pos.mpr hAB
    have eB (u : ℝ) : exp (-(u * B)) = exp (-(u * A)) * exp (-(u * (B - A))) := by rw [← exp_add]; congr 1; ring
    simp only [gap, part, Unit.lik, ← hA, ← hB]
    cases b with
    | true =>
      refine ⟨fun u => B / (B - A) * shareUp (u * (B - A)), fun u hu =>
        ⟨mul_pos (div_pos (A0.trans hAB) D0) (pos _ (mul_pos hu D0)), ?_⟩, fun u u' hu h => ?_⟩
      · have k := frac (B - A) u D0 hu
        rw [ite_eq_left rfl, eB]
        have : B / (B - A) * shareUp (u * (B - A)) * (exp (-(u * A)) - exp (-(u * A)) * exp (-(u * (B - A)))) =
            B / (B - A) * exp (-(u * A)) * (shareUp (u * (B - A)) * (1 - exp (-(u * (B - A))))) := by ring
        rw [this, ← k]; field_simp
      · obtain ⟨a, b⟩ := low (B - A) D0 u u' hu h
        have c0 : 0 ≤ B / (B - A) := (div_pos (A0.trans hAB) D0).le
        refine ⟨by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left a c0, ?_⟩
        refine (mul_le_mul_of_nonneg_left b c0).trans (le_mul_of_one_le_right ?_ ?_)
        · exact mul_nonneg c0 (pos _ (mul_pos hu D0)).le
        · rw [le_div_iff₀ hu]; linarith
    | false =>
      refine ⟨fun u => A / (B - A) * (u * (B - A) + shareUp (u * (B - A))), fun u hu =>
        ⟨mul_pos (div_pos A0 D0) (add_pos (mul_pos hu D0) (pos _ (mul_pos hu D0))), ?_⟩, fun u u' hu h => ?_⟩
      · have k := frac (B - A) u D0 hu
        rw [ite_eq_right (by simp), eB]
        have : A / (B - A) * (u * (B - A) + shareUp (u * (B - A))) * (exp (-(u * A)) - exp (-(u * A)) * exp (-(u * (B - A)))) =
            A / (B - A) * exp (-(u * A)) * (u * (B - A) * (1 - exp (-(u * (B - A)))) +
              shareUp (u * (B - A)) * (1 - exp (-(u * (B - A))))) := by ring
        rw [this, ← k]; field_simp; ring
      · obtain ⟨-, b⟩ := low (B - A) D0 u u' hu h
        have c0 : 0 ≤ A / (B - A) := (div_pos A0 D0).le
        have m1 : u * (B - A) ∈ Ioi 0 := mul_pos hu D0
        have m2 : u' * (B - A) ∈ Ioi 0 := mul_pos (hu.trans_le h) D0
        have k := shareUp_rest_rises m1 m2 (mul_le_mul_of_nonneg_right h D0.le)
        simp only at k
        have q0 : 0 ≤ A / (B - A) * (u' * (B - A) + shareUp (u' * (B - A))) :=
          mul_nonneg c0 (add_pos m2 (pos _ m2)).le
        refine ⟨(mul_le_mul_of_nonneg_left k c0).trans (le_mul_of_one_le_right q0 (one_le_exp
          (mul_nonneg (by linarith) D0.le))), ?_⟩
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ c0
        have r1 : 1 ≤ u' / u := by rw [le_div_iff₀ hu]; linarith
        have e : u * (B - A) * (u' / u) = u' * (B - A) := by field_simp
        have : shareUp (u * (B - A)) ≤ shareUp (u * (B - A)) * (u' / u) := le_mul_of_one_le_right (pos _ m1).le r1
        rw [add_mul, e]; linarith

/-! ## The integrals -/

variable {d : Inspected κ ι γ}

/-- The integrand of a part of a slope with a gamma frailty, in `w = log u`. -/
noncomputable def gammaPart (d : Inspected κ ι γ) (φ : κ → ℝ) (i : ι) (b : Bool) (ν w : ℝ) : ℝ :=
  groupPart d φ i b (exp w) * exp (ν * (w - exp w))

/-- The same with a lognormal frailty. -/
noncomputable def lognormalPart (d : Inspected κ ι γ) (φ : κ → ℝ) (i : ι) (b : Bool) (ν w : ℝ) : ℝ :=
  groupPart d φ i b (exp w) * exp (-(ν / 2 * w ^ 2))

lemma gammaPart_eq (φ : κ → ℝ) (i : ι) (b : Bool) (ν : ℝ) :
    gammaPart d φ i b ν = fun w => fold (d.unit i) * gammaF (swap d i b) φ (some (d.group i)) ν w := by
  ext w; unfold gammaPart gammaF; rw [swap_lik, mul_assoc]

lemma lognormalPart_eq (φ : κ → ℝ) (i : ι) (b : Bool) (ν : ℝ) :
    lognormalPart d φ i b ν = fun w => fold (d.unit i) * lognormalF (swap d i b) φ (some (d.group i)) ν w := by
  ext w; unfold lognormalPart lognormalF; rw [swap_lik, mul_assoc]

/-- The part of the unit times the others' factors is `r u` times the likelihood of the group. -/
lemma groupPart_ratio (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (i : ι) (b : Bool) :
    ∃ r : ℝ → ℝ, (∀ u, 0 < u → 0 < r u ∧ groupPart d φ i b u = r u * d.lik φ (d.group i) u) ∧ ∀ u u', 0 < u → u ≤ u' →
      r u ≤ r u' * exp ((u' - u) * gap φ (d.unit i)) ∧ r u' ≤ r u * (u' / u) := by
  obtain ⟨r, h1, h2⟩ := part_ratio (hd i) hφ b
  refine ⟨r, fun u hu => ⟨(h1 u hu).1, ?_⟩, h2⟩
  unfold groupPart Inspected.lik
  rw [(h1 u hu).2, ← Finset.mul_prod_erase _ _ (show i ∈ Finset.univ.filter fun k => d.group k = d.group i by simp),
    mul_assoc]

/-- A sum and an integral of a multiple. -/
lemma scale_rule {f : ℝ → ℝ} {c a h ε : ℝ} (hc : 0 < c) (r : (Summable fun k : ℤ => f (a + k * h)) ∧
    |h * ∑' k : ℤ, f (a + k * h) - ∫ w, f w| < ε * ∫ w, f w) :
    (Summable fun k : ℤ => c * f (a + k * h)) ∧
      |h * ∑' k : ℤ, c * f (a + k * h) - ∫ w, c * f w| < ε * ∫ w, c * f w := by
  refine ⟨r.1.mul_left c, ?_⟩
  rw [tsum_mul_left, integral_const_mul]
  have e : h * (c * ∑' k : ℤ, f (a + k * h)) - c * ∫ w, f w = c * (h * ∑' k : ℤ, f (a + k * h) - ∫ w, f w) := by ring
  rw [e, abs_mul, abs_of_pos hc]
  calc _ < c * (ε * ∫ w, f w) := mul_lt_mul_of_pos_left r.2 hc
    _ = _ := by ring

lemma step_le {h K K' : ℝ} (hK : 0 < K') (hKK : K' ≤ K) (h1 : h ≤ 0.33 / √K) : h ≤ 0.33 / √K' :=
  h1.trans (div_le_div_of_nonneg_left (by norm_num) (sqrt_pos.mpr hK) (sqrt_le_sqrt hKK))

/-- **The slopes, the gamma**: the text after Lemma 5 of `frailty.rst`. With `m + 1` for `m`, the trapezoid rule with the
step `h` over the whole line is off by less than `3 exp (-45)` of the integral for each part of a slope too. -/
theorem gamma_slope_rule (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (i : ι) (b : Bool) {ν h : ℝ} (hν : 0 < ν)
    (hh : 0 < h) (h1 : h ≤ 0.33 / √(number d (d.group i) + 1 + ν)) (h2 : h ≤ 0.12) (c : ℝ) :
    (Summable fun k : ℤ => gammaPart d φ i b ν (c + k * h)) ∧
    |h * ∑' k : ℤ, gammaPart d φ i b ν (c + k * h) - ∫ w, gammaPart d φ i b ν w| <
      3 * exp (-45) * ∫ w, gammaPart d φ i b ν w := by
  have n : ((number (swap d i b) (some (d.group i)) : ℕ) : ℝ) ≤ number d (d.group i) + 1 := by
    exact_mod_cast swap_number d i b
  rw [gammaPart_eq]
  exact scale_rule (fold_pos _) (gamma_rule (swap_legal hd i b) (swap_range d i b ▸ hφ) (some (d.group i)) hν hh
    (step_le (by positivity) (by linarith) h1) h2 c)

/-- A concave function less `ν w² / 2` falls from its highest point at least as `ν (w - w₀)² / 2`. -/
lemma strong_top {p : ℝ → ℝ} (hp : ConcaveOn ℝ univ p) {ν w₀ : ℝ} (hν : 0 < ν)
    (h0 : ∀ w, p w - ν / 2 * w ^ 2 ≤ p w₀ - ν / 2 * w₀ ^ 2) (w : ℝ) : p w - p w₀ ≤ ν * w₀ * (w - w₀) := by
  refine le_of_forall_pos_le_add fun ε hε => ?_
  obtain ⟨μ, hμ, hμ1, hμ2⟩ : ∃ μ, 0 < μ ∧ μ ≤ 1 ∧ ν / 2 * μ * (w - w₀) ^ 2 ≤ ε := by
    refine ⟨min 1 (ε / (ν / 2 * (w - w₀) ^ 2 + 1)), by positivity, min_le_left _ _, ?_⟩
    have q : 0 < ν / 2 * (w - w₀) ^ 2 + 1 := by positivity
    calc ν / 2 * min 1 (ε / (ν / 2 * (w - w₀) ^ 2 + 1)) * (w - w₀) ^ 2
        ≤ ν / 2 * (ε / (ν / 2 * (w - w₀) ^ 2 + 1)) * (w - w₀) ^ 2 := by gcongr; exact min_le_right _ _
      _ = ε * ((ν / 2 * (w - w₀) ^ 2) / (ν / 2 * (w - w₀) ^ 2 + 1)) := by ring
      _ ≤ ε * 1 := by gcongr; rw [div_le_one q]; linarith
      _ = ε := mul_one ε
  have c := hp.2 (mem_univ w) (mem_univ w₀) hμ.le (sub_nonneg.mpr hμ1) (by ring)
  have t := h0 (μ • w + (1 - μ) • w₀)
  simp only [smul_eq_mul] at c t
  have : μ * (p w - p w₀) ≤ μ * (ν * w₀ * (w - w₀) + ν / 2 * μ * (w - w₀) ^ 2) := by nlinarith
  linarith [le_of_mul_le_mul_left this hμ]

/-- *The highest point moves down by at most `x₀ / ν`*, `x₀ = exp w₀ Δ`: for the lognormal. -/
lemma top_moves (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (i : ι) (b : Bool) {ν w₀ w₁ : ℝ} (hν : 0 < ν)
    (hw : ∀ w, lognormalF d φ (d.group i) ν w ≤ lognormalF d φ (d.group i) ν w₀)
    (hw₁ : ∀ w, lognormalPart d φ i b ν w ≤ lognormalPart d φ i b ν w₁) :
    w₀ - w₁ ≤ exp w₀ * gap φ (d.unit i) / ν := by
  obtain ⟨X, hX⟩ : ∃ X, X = exp w₀ * gap φ (d.unit i) := ⟨_, rfl⟩
  have g0 : 0 ≤ gap φ (d.unit i) := by
    have := hd i; revert this
    cases d.unit i with
    | between yL oL yR oR => intro h; exact sub_nonneg.mpr (exp_le_exp.mpr (h φ hφ).le)
    | foundFailed yR oR => intro _; exact (exp_pos _).le
    | failed y o => intro _; exact le_rfl
    | running y o => intro _; exact le_rfl
  have X0 : 0 ≤ X := by rw [hX]; exact mul_nonneg (exp_pos _).le g0
  rw [← hX]
  rcases le_or_gt w₀ w₁ with h | h
  · have : 0 ≤ X / ν := by positivity
    linarith
  obtain ⟨p, hp⟩ : ∃ p : ℝ → ℝ, p = fun w => log (d.lik φ (d.group i) (exp w)) := ⟨_, rfl⟩
  have pc : ConcaveOn ℝ univ p := by rw [hp]; exact log_lik_concave hd hφ _
  have fe (w) : lognormalF d φ (d.group i) ν w = exp (p w - ν / 2 * w ^ 2) := by rw [hp]; exact lognormalF_exp hd hφ _ ν w
  have st := strong_top pc hν (fun w => by have := hw w; rw [fe, fe] at this; exact exp_le_exp.mp this) w₁
  obtain ⟨r, r1, r2⟩ := groupPart_ratio hd hφ i b
  have ge (w) : lognormalPart d φ i b ν w = r (exp w) * exp (p w - ν / 2 * w ^ 2) := by
    rw [← fe]; unfold lognormalPart lognormalF; rw [(r1 _ (exp_pos w)).2, mul_assoc]
  rw [le_div_iff₀ hν]
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = w₀ - w₁ := ⟨_, rfl⟩
  have δ0 : 0 < δ := by linarith
  rw [← hδ]
  -- a small step up from `w₁`
  refine le_of_forall_pos_le_add fun ε hε => ?_
  obtain ⟨μ, hμ, hμ1, hμ2⟩ : ∃ μ, 0 < μ ∧ μ ≤ 1 ∧ ν / 2 * μ * δ ≤ ε := by
    refine ⟨min 1 (ε / (ν / 2 * δ)), by positivity, min_le_left _ _, ?_⟩
    calc _ ≤ ν / 2 * (ε / (ν / 2 * δ)) * δ := by gcongr; exact min_le_right _ _
      _ = ε := by field_simp
  obtain ⟨w, hwe⟩ : ∃ w, w = w₁ + μ * δ := ⟨_, rfl⟩
  have μδ : 0 < μ * δ := by positivity
  have w1w : w₁ ≤ w := by linarith
  have ww0 : w ≤ w₀ := by have : μ * δ ≤ δ := mul_le_of_le_one_left δ0.le hμ1
                          linarith
  have c := pc.2 (mem_univ w₀) (mem_univ w₁) hμ.le (sub_nonneg.mpr hμ1) (by ring)
  simp only [smul_eq_mul] at c
  have e : μ * w₀ + (1 - μ) * w₁ = w := by rw [hwe, hδ]; ring
  rw [e] at c
  have t := hw₁ w
  rw [ge, ge] at t
  have rr := (r2 (exp w₁) (exp w) (exp_pos _) (exp_le_exp.mpr w1w)).1
  have rp := (r1 _ (exp_pos w)).1
  have t2 : exp (p w - ν / 2 * w ^ 2) ≤ exp ((exp w - exp w₁) * gap φ (d.unit i) + (p w₁ - ν / 2 * w₁ ^ 2)) := by
    rw [exp_add]
    refine le_of_mul_le_mul_left (t.trans ((mul_le_mul_of_nonneg_right rr (exp_pos _).le).trans_eq (by ring))) rp
  have t3 := exp_le_exp.mp t2
  have up : (exp w - exp w₁) * gap φ (d.unit i) ≤ X * (μ * δ) := by
    have h1 : exp w - exp w₁ ≤ exp w * (μ * δ) := by
      have := add_one_le_exp (-(μ * δ))
      have e2 : exp w₁ = exp w * exp (-(μ * δ)) := by rw [← exp_add]; congr 1; rw [hwe]; ring
      rw [e2]; nlinarith [exp_pos w]
    have h2 : exp w * (μ * δ) ≤ exp w₀ * (μ * δ) := mul_le_mul_of_nonneg_right (exp_le_exp.mpr ww0) μδ.le
    calc _ ≤ exp w₀ * (μ * δ) * gap φ (d.unit i) := mul_le_mul_of_nonneg_right (h1.trans h2) g0
      _ = _ := by rw [hX]; ring
  have fin : (μ * δ) * (δ * ν) ≤ (μ * δ) * (X + ν / 2 * μ * δ) := by
    have a : μ * (p w₀ - p w₁) ≤ p w - p w₁ := by linarith
    have b : μ * (ν * w₀ * δ) ≤ μ * (p w₀ - p w₁) := mul_le_mul_of_nonneg_left (by
      have : w₁ - w₀ = -δ := by rw [hδ]; ring
      rw [this] at st; linarith) hμ.le
    have sq : ν / 2 * w ^ 2 - ν / 2 * w₁ ^ 2 = ν / 2 * (μ * δ) * (2 * w₁ + μ * δ) := by rw [hwe]; ring
    have z : w₀ = w₁ + δ := by rw [hδ]; ring
    have z' : μ * (ν * w₀ * δ) = μ * (ν * w₁ * δ) + μ * δ * (δ * ν) := by rw [z]; ring
    have A : μ * (ν * w₀ * δ) ≤ X * (μ * δ) + ν / 2 * (μ * δ) * (2 * w₁ + μ * δ) := by linarith
    rw [z'] at A
    linarith
  linarith [le_of_mul_le_mul_left fin μδ]

/-- The lognormal's integrand has a highest point. -/
lemma lognormal_top (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν : ℝ} (hν : 0 < ν) :
    ∃ w₀, ∀ w, lognormalF d φ g ν w ≤ lognormalF d φ g ν w₀ := by
  have pos (w) : 0 < lognormalF d φ g ν w := mul_pos (lik_exp_pos hd hφ g w) (exp_pos _)
  have cont : Continuous (lognormalF d φ g ν) := by
    have e : lognormalF d φ g ν = fun w => exp (log (d.lik φ g (exp w)) - ν / 2 * w ^ 2) :=
      funext fun w => lognormalF_exp hd hφ g ν w
    rw [e]; exact ((log_lik_continuous hd hφ g).sub (by fun_prop)).rexp
  have one (w) : d.lik φ g (exp w) ≤ 1 := Finset.prod_le_one₀ (fun i _ => ((d.unit i).lik_pos (hd i) hφ (exp_pos w)).le)
    fun i _ => (d.unit i).lik_le_one (exp_pos w)
  obtain ⟨m, hm⟩ : ∃ m, m = lognormalF d φ g ν 0 := ⟨_, rfl⟩
  have m0 : 0 < m := by rw [hm]; exact pos 0
  obtain ⟨R, hR0, hR⟩ : ∃ R, 0 ≤ R ∧ -(ν / 2 * R ^ 2) ≤ log m := by
    refine ⟨√(2 / ν * |log m|), sqrt_nonneg _, ?_⟩
    rw [sq_sqrt (by positivity)]
    have : ν / 2 * (2 / ν * |log m|) = |log m| := by field_simp
    rw [this]; exact neg_abs_le _
  obtain ⟨w₀, -, h⟩ := (isCompact_Icc (a := -R) (b := R)).exists_isMaxOn ⟨0, by simp [hR0]⟩ cont.continuousOn
  have h0 : m ≤ lognormalF d φ g ν w₀ := by rw [hm]; exact h (show (0 : ℝ) ∈ Icc (-R) R by simp [hR0])
  refine ⟨w₀, fun w => ?_⟩
  by_cases hw : w ∈ Icc (-R) R
  · exact h hw
  · refine le_trans ?_ h0
    have far : R ^ 2 ≤ w ^ 2 := by
      rw [mem_Icc, ← abs_le, not_le] at hw
      rw [← sq_abs w]; exact pow_le_pow_left₀ hR0 hw.le 2
    calc lognormalF d φ g ν w ≤ 1 * exp (-(ν / 2 * w ^ 2)) := mul_le_mul_of_nonneg_right (one w) (exp_pos _).le
      _ ≤ exp (log m) := by rw [one_mul]; refine exp_le_exp.mpr (le_trans ?_ hR); nlinarith
      _ = m := exp_log m0

/-- **The slopes, the lognormal**. With `w₀` the highest point of the integrand of the likelihood, and `X` at least
`x₀ = exp w₀ Δ` of the unit, the step of Lemma 5 with `m + 1 + X` for `m` will do for each part of a slope. -/
theorem lognormal_slope_rule (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (i : ι) (b : Bool) {ν h w₀ X : ℝ} (hν : 0 < ν)
    (hh : 0 < h) (hw : ∀ w, lognormalF d φ (d.group i) ν w ≤ lognormalF d φ (d.group i) ν w₀)
    (hX : exp w₀ * gap φ (d.unit i) ≤ X)
    (h1 : h ≤ 0.33 / √(number d (d.group i) + 1 + X + ν + ν * max (-w₀) 0 + √ν)) (h2 : h ≤ 0.12) (c : ℝ) :
    (Summable fun k : ℤ => lognormalPart d φ i b ν (c + k * h)) ∧
    |h * ∑' k : ℤ, lognormalPart d φ i b ν (c + k * h) - ∫ w, lognormalPart d φ i b ν w| <
      3 * exp (-45) * ∫ w, lognormalPart d φ i b ν w := by
  have n : ((number (swap d i b) (some (d.group i)) : ℕ) : ℝ) ≤ number d (d.group i) + 1 := by
    exact_mod_cast swap_number d i b
  have hφ' : φ ∈ (swap d i b).range := swap_range d i b ▸ hφ
  obtain ⟨w₁, hw₁⟩ := lognormal_top (swap_legal hd i b) hφ' (some (d.group i)) hν
  have move := top_moves hd hφ i b hν hw (w₁ := w₁) fun w => by
    rw [lognormalPart_eq]; exact mul_le_mul_of_nonneg_left (hw₁ w) (fold_pos _).le
  have mx : ν * max (-w₁) 0 ≤ X + ν * max (-w₀) 0 := by
    have a : ν * (w₀ - w₁) ≤ X := by
      have := mul_le_mul_of_nonneg_left move hν.le
      rw [mul_div_cancel₀ _ hν.ne'] at this; linarith
    have x0 : 0 ≤ X := by
      refine le_trans ?_ hX
      obtain ⟨r, r1, r2⟩ := part_ratio (hd i) hφ b
      refine mul_nonneg (exp_pos _).le ?_
      have := hd i; revert this
      cases d.unit i with
      | between yL oL yR oR => intro h; exact sub_nonneg.mpr (exp_le_exp.mpr (h φ hφ).le)
      | foundFailed yR oR => intro _; exact (exp_pos _).le
      | failed y o => intro _; exact le_rfl
      | running y o => intro _; exact le_rfl
    rcases le_total (-w₁) 0 with h | h
    · rw [max_eq_right h, mul_zero]; positivity
    · rw [max_eq_left h]
      have := mul_le_mul_of_nonneg_left (le_max_left (-w₀) 0) hν.le
      linarith
  rw [lognormalPart_eq]
  exact scale_rule (fold_pos _) (lognormal_rule (swap_legal hd i b) hφ' (some (d.group i)) hν hh hw₁
    (step_le (by positivity) (by linarith) h1) h2 c)

/-- **The slopes, the ends**. Where the integrand of the likelihood has fallen from its value at `w₀` by `50 + x₀` at the
distance `T` on the left, or by `50 + T` on the right, each part of a slope has fallen by 50, and what the sum loses
there is at most `1.01 exp (-45) (1 + 45 h / T)` of that part's own integral. -/
theorem slope_ends (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (i : ι) (b : Bool) {ν h w₀ T a : ℝ} (hν : 0 < ν)
    (hh : 0 < h) (hT : 0 < T) (ha : 0 ≤ a) {f g : ℝ → ℝ}
    (hf : (f = gammaF d φ (d.group i) ν ∧ g = gammaPart d φ i b ν) ∨
      (f = lognormalF d φ (d.group i) ν ∧ g = lognormalPart d φ i b ν)) :
    (f (w₀ + T) ≤ exp (-(50 + T)) * f w₀ → g (w₀ + T) ≤ exp (-50) * g w₀ ∧
      h * ∑' k : ℕ, g (w₀ + (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ w, g w) ∧
    (f (w₀ - T) ≤ exp (-(50 + exp w₀ * gap φ (d.unit i))) * f w₀ → g (w₀ - T) ≤ exp (-50) * g w₀ ∧
      h * ∑' k : ℕ, g (w₀ - (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ w, g w) := by
  obtain ⟨r, r1, r2⟩ := groupPart_ratio hd hφ i b
  have hφ' : φ ∈ (swap d i b).range := swap_range d i b ▸ hφ
  -- `g = r f`, and `g` is a multiple of an integrand of the other data
  have gr (w) : g w = r (exp w) * f w := by
    rcases hf with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · unfold gammaPart gammaF; rw [(r1 _ (exp_pos w)).2, mul_assoc]
    · unfold lognormalPart lognormalF; rw [(r1 _ (exp_pos w)).2, mul_assoc]
  have f0 (w) : 0 < f w := by
    rcases hf with ⟨rfl, -⟩ | ⟨rfl, -⟩
    · exact mul_pos (lik_exp_pos hd hφ _ w) (exp_pos _)
    · exact mul_pos (lik_exp_pos hd hφ _ w) (exp_pos _)
  have g0 (w) : 0 < g w := by rw [gr]; exact mul_pos (r1 _ (exp_pos w)).1 (f0 w)
  obtain ⟨F, hF, gF⟩ : ∃ F, (F = gammaF (swap d i b) φ (some (d.group i)) ν ∨ F = lognormalF (swap d i b) φ (some (d.group i)) ν) ∧
      g = fun w => fold (d.unit i) * F w := by
    rcases hf with ⟨-, rfl⟩ | ⟨-, rfl⟩
    · exact ⟨_, .inl rfl, gammaPart_eq φ i b ν⟩
    · exact ⟨_, .inr rfl, lognormalPart_eq φ i b ν⟩
  obtain ⟨E1, E2⟩ := ends_from (swap_legal hd i b) hφ' (some (d.group i)) (w₀ := w₀) hν hh hT ha hF
  have c0 := fold_pos (d.unit i)
  have less : exp (-50 : ℝ) ≤ exp (-45) := exp_le_exp.mpr (by norm_num)
  have down {w : ℝ} (hg : g w ≤ exp (-50) * g w₀) : F w ≤ exp (-45) * F w₀ := by
    have h1 : g w ≤ exp (-45) * g w₀ := hg.trans (mul_le_mul_of_nonneg_right less (g0 _).le)
    rw [gF] at h1; simp only at h1
    exact le_of_mul_le_mul_left (h1.trans_eq (by ring)) c0
  have scale {s : ℕ → ℝ} {Z : ℝ} (hs : h * ∑' k : ℕ, F (s k) ≤ Z * ∫ w, F w) : h * ∑' k : ℕ, g (s k) ≤ Z * ∫ w, g w := by
    rw [gF]; simp only
    rw [tsum_mul_left, integral_const_mul]
    calc _ = fold (d.unit i) * (h * ∑' k : ℕ, F (s k)) := by ring
      _ ≤ fold (d.unit i) * (Z * ∫ w, F w) := mul_le_mul_of_nonneg_left hs c0.le
      _ = _ := by ring
  constructor
  · intro hd'
    have hg : g (w₀ + T) ≤ exp (-50) * g w₀ := by
      rw [gr, gr]
      have k := (r2 (exp w₀) (exp (w₀ + T)) (exp_pos _) (exp_le_exp.mpr (by linarith))).2
      have e : exp (w₀ + T) / exp w₀ = exp T := by rw [← exp_sub]; congr 1; ring
      rw [e] at k
      calc _ ≤ r (exp w₀) * exp T * (exp (-(50 + T)) * f w₀) :=
            mul_le_mul k hd' (f0 _).le (mul_nonneg (r1 _ (exp_pos _)).1.le (exp_pos _).le)
        _ = _ := by
            have : exp T * exp (-(50 + T)) = exp (-50) := by rw [← exp_add]; congr 1; ring
            rw [← this]; ring
    exact ⟨hg, scale (E1 (down hg))⟩
  · intro hd'
    have hg : g (w₀ - T) ≤ exp (-50) * g w₀ := by
      rw [gr, gr]
      have k := (r2 (exp (w₀ - T)) (exp w₀) (exp_pos _) (exp_le_exp.mpr (by linarith))).1
      have gp : 0 ≤ gap φ (d.unit i) := by
        have := hd i; revert this
        cases d.unit i with
        | between yL oL yR oR => intro h; exact sub_nonneg.mpr (exp_le_exp.mpr (h φ hφ).le)
        | foundFailed yR oR => intro _; exact (exp_pos _).le
        | failed y o => intro _; exact le_rfl
        | running y o => intro _; exact le_rfl
      have k2 : r (exp (w₀ - T)) ≤ r (exp w₀) * exp (exp w₀ * gap φ (d.unit i)) :=
        k.trans (mul_le_mul_of_nonneg_left (exp_le_exp.mpr (mul_le_mul_of_nonneg_right
          (by linarith [exp_pos (w₀ - T)]) gp)) (r1 _ (exp_pos _)).1.le)
      calc _ ≤ r (exp w₀) * exp (exp w₀ * gap φ (d.unit i)) * (exp (-(50 + exp w₀ * gap φ (d.unit i))) * f w₀) :=
            mul_le_mul k2 hd' (f0 _).le (mul_nonneg (r1 _ (exp_pos _)).1.le (exp_pos _).le)
        _ = _ := by
            have : exp (exp w₀ * gap φ (d.unit i)) * exp (-(50 + exp w₀ * gap φ (d.unit i))) = exp (-50) := by
              rw [← exp_add]; congr 1; ring
            rw [← this]; ring
    exact ⟨hg, scale (E2 (down hg))⟩

#print axioms lik_slope
#print axioms gamma_slope_rule
#print axioms lognormal_slope_rule
#print axioms slope_ends

end Surpyval.FrailtyRuleSlopes
