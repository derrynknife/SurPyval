import SurpyvalProofs.RegressionsConcave
import SurpyvalProofs.RegressionsModels

/-!
# The other baselines: what the data need

Part 4 of `docs/proofs/regressions.rst`. With `v = b y + a` (the page has `- a`) a unit has `z = ψ(v) + γ'x`, where `ψ` is a rising curve (`Curve`), and `z` has the logistic law under the odds and that of the smallest extreme value under the hazards: that law is `K` here, any of `RegressionsLaw.lean`.
So `g_0 = K.h`, `g_1 = log (1 - K.F)` and `g_2 = log K.F`.

This file has the likelihood, the rows that are left (`y1`, `yK`), the way out of this part, Lemma 4 (`bent_lost`), Theorem 9 (`bent_best`, `bent_held_best`) and Theorem 10 (`bent_separated`). The curves are in `RegressionsCurves.lean`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsBent

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## The likelihood -/

/-- A rising curve with a continuous slope. The page's `λ` is `log ψ'`. -/
structure Curve where
  ψ : ℝ → ℝ
  ψ' : ℝ → ℝ
  slope : ∀ v, HasDerivAt ψ (ψ' v) v
  pos : ∀ v, 0 < ψ' v
  cont : Continuous ψ'

namespace Curve
variable (C : Curve)
lemma continuous : Continuous C.ψ := continuous_iff_continuousAt.2 fun v => (C.slope v).continuousAt
lemma rises : StrictMono C.ψ := strictMono_of_deriv_pos fun v => by rw [(C.slope v).deriv]; exact C.pos v
end Curve

/-- `v = b y + a`. -/
def vOf (θ : Fin (p + 2) → ℝ) (y : ℝ) : ℝ := θ 0 * y + θ 1

/-- The coefficients `γ`. -/
def gam (θ : Fin (p + 2) → ℝ) : Fin p → ℝ := fun j => θ j.succ.succ

/-- What one unit adds. -/
noncomputable def bentVal (K : Law) (C : Curve) (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => log (θ 0) + log (C.ψ' (vOf θ x)) + K.h (C.ψ (vOf θ x) + gam θ ⬝ᵥ row.z)
  | .running x => log (1 - K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ row.z))
  | .failedBy x => log (K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ row.z))
  | .failedBetween x y => log (K.F (C.ψ (vOf θ y) + gam θ ⬝ᵥ row.z) - K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ row.z))

/-- The log-likelihood. -/
noncomputable def bentLik (K : Law) (C : Curve) (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := ∑ i, (D i).n * bentVal K C (D i) θ

/-! ## The rows left -/

/-- An age at which some unit failed or was found failed (the later age of a range). -/
def FoundAt (D : ι → SeenRow p) (x : ℝ) : Prop := ∃ i, (D i).seen = .failedAt x ∨ (D i).seen = .failedBy x ∨ ∃ l, (D i).seen = .failedBetween l x

/-- An age at which some unit failed or was still running (the first age of a range). -/
def AliveAt (D : ι → SeenRow p) (x : ℝ) : Prop := ∃ i, (D i).seen = .failedAt x ∨ (D i).seen = .running x ∨ ∃ r, (D i).seen = .failedBetween x r

/-- `y1` is the earliest of the first ages, and `yK` the latest of the second. -/
structure Ends (D : ι → SeenRow p) (y1 yK : ℝ) : Prop where
  first : IsLeast {x | FoundAt D x} y1
  last : IsGreatest {x | AliveAt D x} yK

/-- What is left of a row says something of the age `x`: a unit running before `y1` is left out, and so is one found failed after `yK`; a range that begins before `y1` counts as found failed at its end, one that ends after `yK` as running at its start. -/
def Speaks (y1 yK : ℝ) (row : SeenRow p) (x : ℝ) : Prop :=
  match row.seen with
  | .failedAt u => x = u
  | .running u => x = u ∧ y1 ≤ u
  | .failedBy u => x = u ∧ u ≤ yK
  | .failedBetween l r => (x = l ∧ y1 ≤ l) ∨ (x = r ∧ r ≤ yK)

/-- The different ages in what is left. -/
def Ages (D : ι → SeenRow p) (y1 yK : ℝ) : Set ℝ := {x | ∃ i, Speaks y1 yK (D i) x}

/-- What is left of the row agrees with the numbers `m` of the ages and with `γ`: `z = m + γ'x` is 0 at an exact failure, at most 0 at a running unit, at least 0 at one found failed. -/
def Agrees4 (y1 yK : ℝ) (m : ℝ → ℝ) (γ : Fin p → ℝ) (row : SeenRow p) : Prop :=
  match row.seen with
  | .failedAt u => m u + γ ⬝ᵥ row.z = 0
  | .running u => y1 ≤ u → m u + γ ⬝ᵥ row.z ≤ 0
  | .failedBy u => u ≤ yK → 0 ≤ m u + γ ⬝ᵥ row.z
  | .failedBetween l r => (y1 ≤ l → m l + γ ⬝ᵥ row.z ≤ 0) ∧ (r ≤ yK → 0 ≤ m r + γ ⬝ᵥ row.z)

/-- **The way out of Part 4**: `(m, γ)`, not 0, with a number `m` for each age that does not fall as the age rises, that agrees with every row left. -/
def BentWayOut (D : ι → SeenRow p) (y1 yK : ℝ) : Prop :=
  ∃ (m : ℝ → ℝ) (γ : Fin p → ℝ), MonotoneOn m (Ages D y1 yK) ∧ ((∃ x ∈ Ages D y1 yK, m x ≠ 0) ∨ γ ≠ 0) ∧ ∀ i, Agrees4 y1 yK m γ (D i)

variable {D : ι → SeenRow p} {y1 yK : ℝ}

omit [Fintype ι] in
lemma speaks_finite [Finite ι] : (Ages D y1 yK).Finite := by
  have : Ages D y1 yK = ⋃ i, {x | Speaks y1 yK (D i) x} := by ext x; simp [Ages]
  rw [this]
  refine finite_iUnion fun i => ?_
  unfold Speaks
  cases (D i).seen with
  | failedAt u => exact (finite_singleton u).subset fun x hx => hx
  | running u => exact (finite_singleton u).subset fun x hx => hx.1
  | failedBy u => exact (finite_singleton u).subset fun x hx => hx.1
  | failedBetween l r => exact ((finite_singleton l).union (finite_singleton r)).subset fun x hx => hx.imp (fun h => h.1) fun h => h.1

/-! ## Lemma 4 -/

/-- How far what is left of the row is out. -/
noncomputable def off4 (y1 yK : ℝ) (m : ℝ → ℝ) (γ : Fin p → ℝ) (row : SeenRow p) : ℝ :=
  match row.seen with
  | .failedAt u => |m u + γ ⬝ᵥ row.z|
  | .running u => if y1 ≤ u then max (m u + γ ⬝ᵥ row.z) 0 else 0
  | .failedBy u => if u ≤ yK then max (-(m u + γ ⬝ᵥ row.z)) 0 else 0
  | .failedBetween l r => (if y1 ≤ l then max (m l + γ ⬝ᵥ row.z) 0 else 0) + if r ≤ yK then max (-(m r + γ ⬝ᵥ row.z)) 0 else 0

lemma off4_nonneg (m : ℝ → ℝ) (γ : Fin p → ℝ) (row : SeenRow p) : 0 ≤ off4 y1 yK m γ row := by
  unfold off4
  cases row.seen <;> simp only
  · positivity
  · split <;> positivity
  · split <;> positivity
  · refine add_nonneg ?_ ?_ <;> split <;> positivity

/-- It hangs on the ages left only. -/
lemma off4_congr {m m' : ℝ → ℝ} {γ : Fin p → ℝ} {row : SeenRow p} (h : ∀ x, Speaks y1 yK row x → m x = m' x) : off4 y1 yK m γ row = off4 y1 yK m' γ row := by
  unfold off4; unfold Speaks at h
  cases hs : row.seen <;> simp only [hs] at h ⊢
  · rw [h _ rfl]
  · split
    · rename_i hu; rw [h _ ⟨rfl, hu⟩]
    · rfl
  · split
    · rename_i hu; rw [h _ ⟨rfl, hu⟩]
    · rfl
  · congr 1
    · split
      · rename_i hu; rw [h _ (.inl ⟨rfl, hu⟩)]
      · rfl
    · split
      · rename_i hu; rw [h _ (.inr ⟨rfl, hu⟩)]
      · rfl

lemma off4_smul {t : ℝ} (ht : 0 ≤ t) (m : ℝ → ℝ) (γ : Fin p → ℝ) (row : SeenRow p) : off4 y1 yK (fun x => t * m x) (t • γ) row = t * off4 y1 yK m γ row := by
  have e : ∀ x, t * m x + (t • γ) ⬝ᵥ row.z = t * (m x + γ ⬝ᵥ row.z) := fun x => by rw [smul_dotProduct, smul_eq_mul]; ring
  have k : ∀ x : ℝ, max (t * x) 0 = t * max x 0 := fun x => by rw [mul_max_of_nonneg _ _ ht, mul_zero]
  have k' : ∀ x : ℝ, max (-(t * x)) 0 = t * max (-x) 0 := fun x => by rw [← mul_neg, k]
  unfold off4
  cases row.seen <;> simp only [e]
  · rw [abs_mul, abs_of_nonneg ht]
  · split
    · rw [k]
    · rw [mul_zero]
  · split
    · rw [k']
    · rw [mul_zero]
  · conv_rhs => rw [mul_add]
    refine congrArg₂ (fun u v : ℝ => u + v) ?_ ?_ <;> split
    · rw [k]
    · rw [mul_zero]
    · rw [k']
    · rw [mul_zero]

lemma agrees_of_off4 {m : ℝ → ℝ} {γ : Fin p → ℝ} {row : SeenRow p} (h : off4 y1 yK m γ row = 0) : Agrees4 y1 yK m γ row := by
  have k : ∀ x : ℝ, max x 0 = 0 → x ≤ 0 := fun x hx => hx ▸ le_max_left x 0
  unfold off4 at h; unfold Agrees4
  cases hs : row.seen <;> simp only [hs] at h ⊢
  · exact abs_eq_zero.1 h
  · intro hu; rw [ite_eq_left hu] at h; exact k _ h
  · intro hu; rw [ite_eq_left hu] at h; linarith [k _ h]
  · rename_i l r
    have a : 0 ≤ if y1 ≤ l then max (m l + γ ⬝ᵥ row.z) 0 else 0 := by split <;> positivity
    have b : 0 ≤ if r ≤ yK then max (-(m r + γ ⬝ᵥ row.z)) 0 else 0 := by split <;> positivity
    have a0 := (add_eq_zero_iff_of_nonneg a b).1 h
    exact ⟨fun hu => by have := a0.1; rw [ite_eq_left hu] at this; exact k _ this, fun hu => by have := a0.2; rw [ite_eq_left hu] at this; linarith [k _ this]⟩

lemma cont_ite {X : Type*} [TopologicalSpace X] {P : Prop} [Decidable P] {f : X → ℝ} (hf : Continuous f) : Continuous fun q => if P then f q else 0 := by
  by_cases h : P
  · simpa only [ite_eq_left h] using hf
  · simpa only [ite_eq_right h] using continuous_const

/-- The rows are out by at least a multiple of the sizes of the numbers of the ages and of `γ`. -/
lemma off4_least (hD : ∀ i, (D i).Legal) (hno : ¬ BentWayOut D y1 yK) :
    ∃ c, 0 < c ∧ ∀ (m : ℝ → ℝ) (γ : Fin p → ℝ), MonotoneOn m (Ages D y1 yK) → ∀ x ∈ Ages D y1 yK, c * (|m x| + ‖γ‖) ≤ ∑ i, (D i).n * off4 y1 yK m γ (D i) := by
  classical
  set Y := Ages D y1 yK with hY
  have fin : Finite Y := speaks_finite
  have : Fintype Y := Fintype.ofFinite Y
  -- the numbers of the ages as a point
  let ext : (Y → ℝ) → ℝ → ℝ := fun u x => if h : x ∈ Y then u ⟨x, h⟩ else 0
  have extY : ∀ u (x : Y), ext u x = u x := fun u x => by simp only [ext, dite_eq_left x.2]
  set O : (Y → ℝ) × (Fin p → ℝ) → ℝ := fun q => ∑ i, (D i).n * off4 y1 yK (ext q.1) q.2 (D i) with hO
  have cext : ∀ x, Continuous fun q : (Y → ℝ) × (Fin p → ℝ) => ext q.1 x := fun x => by
    by_cases h : x ∈ Y
    · simp only [ext, dite_eq_left h]; fun_prop
    · simp only [ext, dite_eq_right h]; fun_prop
  have cz : ∀ x (z : Fin p → ℝ), Continuous fun q : (Y → ℝ) × (Fin p → ℝ) => ext q.1 x + q.2 ⬝ᵥ z := fun x z => (cext x).add (by unfold dotProduct; fun_prop)
  have cont : Continuous O := by
    refine continuous_finsetSum _ fun i _ => Continuous.const_mul ?_ _
    unfold off4
    cases (D i).seen <;> simp only
    · exact (cz _ _).abs
    · exact cont_ite ((cz _ _).max continuous_const)
    · exact cont_ite ((cz _ _).neg.max continuous_const)
    · exact (cont_ite ((cz _ _).max continuous_const)).add (cont_ite ((cz _ _).neg.max continuous_const))
  have nn : ∀ q, 0 ≤ O q := fun q => Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (off4_nonneg _ _ _)
  set Cn : Set ((Y → ℝ) × (Fin p → ℝ)) := {q | Monotone q.1} with hCn
  have cl : IsClosed Cn := by
    have : Cn = ⋂ (a : Y) (b : Y) (_ : a ≤ b), {q | q.1 a ≤ q.1 b} := by ext q; simp [hCn, Monotone]
    rw [this]
    exact isClosed_iInter fun a => isClosed_iInter fun b => isClosed_iInter fun _ => isClosed_le (by fun_prop) (by fun_prop)
  have scale : ∀ q : (Y → ℝ) × (Fin p → ℝ), ∀ t : ℝ, 0 ≤ t → O (t • q) = t * O q := fun q t ht => by
    simp only [hO, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have e : ext (t • q).1 = fun x => t * ext q.1 x := by
      funext x
      by_cases h : x ∈ Y
      · simp only [ext, dite_eq_left h]; rfl
      · simp only [ext, dite_eq_right h, mul_zero]
    rw [e, show (t • q).2 = t • q.2 from rfl, off4_smul ht]; ring
  have key : ∃ c, 0 < c ∧ ∀ q ∈ Cn, c * ‖q‖ ≤ O q := by
    rcases (Metric.sphere (0 : (Y → ℝ) × (Fin p → ℝ)) 1 ∩ Cn).eq_empty_or_nonempty with he | hne
    · refine ⟨1, one_pos, fun q hq => ?_⟩
      have : q = 0 := by
        by_contra h
        have hn : 0 < ‖q‖ := norm_pos_iff.2 h
        have : ‖q‖⁻¹ • q ∈ Metric.sphere (0 : (Y → ℝ) × (Fin p → ℝ)) 1 ∩ Cn := ⟨by simp [norm_smul, hn.ne'], fun a b hab => mul_le_mul_of_nonneg_left (hq hab) (inv_nonneg.2 hn.le)⟩
        rw [he] at this; exact this
      rw [this, norm_zero, mul_zero]; exact nn _
    · obtain ⟨u, hu, hmin⟩ := ((isCompact_sphere _ _).inter_right cl).exists_isMinOn hne cont.continuousOn
      have pos : 0 < O u := by
        refine lt_of_le_of_ne (nn u) fun h0 => hno ?_
        have hz := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (hD i).1.le (off4_nonneg (ext u.1) u.2 (D i))).1 h0.symm
        refine ⟨ext u.1, u.2, fun a ha b hb hab => ?_, ?_, fun i => agrees_of_off4 ((mul_eq_zero.1 (hz i (Finset.mem_univ i))).resolve_left (hD i).1.ne')⟩
        · rw [extY u.1 ⟨a, ha⟩, extY u.1 ⟨b, hb⟩]; exact hu.2 hab
        · by_contra hc; push Not at hc
          have : u = 0 := Prod.ext (funext fun x => by have := hc.1 x x.2; rwa [extY] at this) hc.2
          have h1 := hu.1; rw [this] at h1; simp at h1
      refine ⟨O u, pos, fun q hq => ?_⟩
      rcases eq_or_ne q 0 with rfl | h
      · rw [norm_zero, mul_zero]; exact nn _
      · have hn : 0 < ‖q‖ := norm_pos_iff.2 h
        have mem : ‖q‖⁻¹ • q ∈ Metric.sphere (0 : (Y → ℝ) × (Fin p → ℝ)) 1 ∩ Cn := ⟨by simp [norm_smul, hn.ne'], fun a b hab => mul_le_mul_of_nonneg_left (hq hab) (inv_nonneg.2 hn.le)⟩
        have h1 : O u ≤ O (‖q‖⁻¹ • q) := hmin mem
        rw [scale _ _ (inv_nonneg.2 hn.le), inv_mul_eq_div, le_div_iff₀ hn] at h1; exact h1
  obtain ⟨c, c0, hc⟩ := key
  refine ⟨c / 2, by positivity, fun m γ hm x hx => ?_⟩
  have h1 := hc (fun y : Y => m y, γ) fun a b hab => hm a.2 b.2 hab
  have h2 : O (fun y : Y => m y, γ) = ∑ i, (D i).n * off4 y1 yK m γ (D i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    refine off4_congr fun y hy => ?_
    have : y ∈ Y := ⟨i, hy⟩
    simp only [ext, dite_eq_left this]
  rw [h2] at h1
  have a1 : |m x| ≤ ‖((fun y : Y => m y), γ)‖ := (norm_le_pi_norm (fun y : Y => m y) ⟨x, hx⟩).trans (le_max_left _ _)
  have a2 : ‖γ‖ ≤ ‖((fun y : Y => m y), γ)‖ := le_max_right _ _
  nlinarith

/-- **Lemma 4** of regressions.rst. `J` is what the rows add but for `log b + λ`, that of a range counted as at most `g_1` at the first age and `g_2` at the second. With no way out, for all numbers `u` of the ages that do not fall as the age rises and all `γ`, it is at most a constant less a multiple of the sizes of `u` and `γ`. -/
theorem bent_lost (K : Law) (hD : ∀ i, (D i).Legal) (hno : ¬ BentWayOut D y1 yK) :
    ∃ A c : ℝ, 0 < c ∧ ∀ (u : ℝ → ℝ) (γ : Fin p → ℝ), MonotoneOn u (Ages D y1 yK) → ∀ x ∈ Ages D y1 yK,
      (∑ i, (D i).n * match (D i).seen with
        | .failedAt x => K.h (u x + γ ⬝ᵥ (D i).z)
        | .running x => if y1 ≤ x then log (1 - K.F (u x + γ ⬝ᵥ (D i).z)) else 0
        | .failedBy x => if x ≤ yK then log (K.F (u x + γ ⬝ᵥ (D i).z)) else 0
        | .failedBetween l r => (if y1 ≤ l then log (1 - K.F (u l + γ ⬝ᵥ (D i).z)) else 0) + if r ≤ yK then log (K.F (u r + γ ⬝ᵥ (D i).z)) else 0) ≤ A - c * (|u x| + ‖γ‖) := by
  obtain ⟨A, B, B0, h1, h2, h3⟩ := K.F_far
  obtain ⟨c, c0, hc⟩ := off4_least hD hno
  refine ⟨(∑ i, (D i).n) * (2 * max A 0), B * c, by positivity, fun u γ hu x hx => ?_⟩
  have a0 := le_max_right A 0; have a1 := le_max_left A 0
  have key : ∀ i, (match (D i).seen with
        | .failedAt x => K.h (u x + γ ⬝ᵥ (D i).z)
        | .running x => if y1 ≤ x then log (1 - K.F (u x + γ ⬝ᵥ (D i).z)) else 0
        | .failedBy x => if x ≤ yK then log (K.F (u x + γ ⬝ᵥ (D i).z)) else 0
        | .failedBetween l r => (if y1 ≤ l then log (1 - K.F (u l + γ ⬝ᵥ (D i).z)) else 0) + if r ≤ yK then log (K.F (u r + γ ⬝ᵥ (D i).z)) else 0) ≤ 2 * max A 0 - B * off4 y1 yK u γ (D i) := fun i => by
    unfold off4
    cases (D i).seen <;> simp only
    · rename_i x; linarith [h1 (u x + γ ⬝ᵥ (D i).z)]
    · rename_i x; split; exacts [by linarith [h3 (u x + γ ⬝ᵥ (D i).z)], by linarith]
    · rename_i x; split; exacts [by linarith [h2 (u x + γ ⬝ᵥ (D i).z)], by linarith]
    · rename_i l r
      have e1 : (if y1 ≤ l then log (1 - K.F (u l + γ ⬝ᵥ (D i).z)) else 0) ≤ max A 0 - B * if y1 ≤ l then max (u l + γ ⬝ᵥ (D i).z) 0 else 0 := by split; exacts [by linarith [h3 (u l + γ ⬝ᵥ (D i).z)], by linarith]
      have e2 : (if r ≤ yK then log (K.F (u r + γ ⬝ᵥ (D i).z)) else 0) ≤ max A 0 - B * if r ≤ yK then max (-(u r + γ ⬝ᵥ (D i).z)) 0 else 0 := by split; exacts [by linarith [h2 (u r + γ ⬝ᵥ (D i).z)], by linarith]
      linarith
  refine (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (key i) (hD i).1.le).trans ?_
  have e : ∑ i, (D i).n * (2 * max A 0 - B * off4 y1 yK u γ (D i)) = (∑ i, (D i).n) * (2 * max A 0) - B * ∑ i, (D i).n * off4 y1 yK u γ (D i) := by
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  have := mul_le_mul_of_nonneg_left (hc u γ hu x hx) B0.le
  linarith

/-! ## The likelihood is below that count -/

lemma vOf_mono {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) : StrictMono (vOf θ) := fun x y h => by unfold vOf; have := mul_lt_mul_of_pos_left h hb; linarith

lemma row_below (K : Law) (C : Curve) {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) :
    bentVal K C row θ ≤ (match row.seen with | .failedAt x => log (θ 0) + log (C.ψ' (vOf θ x)) | _ => 0) + match row.seen with
        | .failedAt x => K.h (C.ψ (vOf θ x) + gam θ ⬝ᵥ row.z)
        | .running x => if y1 ≤ x then log (1 - K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ row.z)) else 0
        | .failedBy x => if x ≤ yK then log (K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ row.z)) else 0
        | .failedBetween l r => (if y1 ≤ l then log (1 - K.F (C.ψ (vOf θ l) + gam θ ⬝ᵥ row.z)) else 0) + if r ≤ yK then log (K.F (C.ψ (vOf θ r) + gam θ ⬝ᵥ row.z)) else 0 := by
  have neg1 : ∀ z, log (1 - K.F z) ≤ 0 := fun z => log_nonpos (by linarith [K.F_lt_one z]) (by linarith [K.F_pos z])
  have neg2 : ∀ z, log (K.F z) ≤ 0 := fun z => log_nonpos (K.F_pos z).le (K.F_lt_one z).le
  obtain ⟨seen, n, z⟩ := row
  cases seen <;> simp only [bentVal]
  · linarith
  · split; exacts [by linarith, by linarith [neg1 (C.ψ (vOf θ ‹ℝ›) + gam θ ⬝ᵥ z)]]
  · split; exacts [by linarith, by linarith [neg2 (C.ψ (vOf θ ‹ℝ›) + gam θ ⬝ᵥ z)]]
  · rename_i l r
    -- `F2 - F1 ≤ (1 - F1) F2`
    set F1 := K.F (C.ψ (vOf θ l) + gam θ ⬝ᵥ z)
    set F2 := K.F (C.ψ (vOf θ r) + gam θ ⬝ᵥ z)
    have lt : F1 < F2 := K.F_strictMono (by have := C.rises (vOf_mono hb hr.2); linarith)
    have p1 : 0 < F1 := K.F_pos _
    have q1 : F1 < 1 := K.F_lt_one _
    have q2 : F2 < 1 := K.F_lt_one _
    have two : log (F2 - F1) ≤ log (1 - F1) + log F2 := by
      rw [← log_mul (by linarith) (by linarith)]
      exact log_le_log (by linarith) (by nlinarith)
    have n1 : log (1 - F1) ≤ 0 := neg1 _
    have n2 : log F2 ≤ 0 := neg2 _
    split <;> split <;> linarith

/-- The likelihood is at most what the exact failures add of `log b + λ`, and the count of Lemma 4. -/
lemma lik_below (K : Law) (C : Curve) (hD : ∀ i, (D i).Legal) (hno : ¬ BentWayOut D y1 yK) :
    ∃ A c : ℝ, 0 < c ∧ ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → ∀ x ∈ Ages D y1 yK,
      bentLik K C D θ ≤ (∑ i, (D i).n * match (D i).seen with | .failedAt x => log (θ 0) + log (C.ψ' (vOf θ x)) | _ => 0) + A - c * (|C.ψ (vOf θ x)| + ‖gam θ‖) := by
  obtain ⟨A, c, c0, h⟩ := bent_lost K hD hno
  refine ⟨A, c, c0, fun θ hb x hx => ?_⟩
  have h1 := h (fun y => C.ψ (vOf θ y)) (gam θ) (fun a _ b _ hab => (C.rises.monotone ((vOf_mono hb).monotone hab))) x hx
  have h2 : bentLik K C D θ ≤ _ := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (row_below (y1 := y1) (yK := yK) K C (hD i) hb) (hD i).1.le
  refine h2.trans ?_
  simp only [mul_add, Finset.sum_add_distrib] at h1 ⊢
  linarith

/-! ## Continuity -/

lemma continuous_vOf (y : ℝ) : Continuous fun θ : Fin (p + 2) → ℝ => vOf θ y := by unfold vOf; fun_prop

lemma continuous_zOf (C : Curve) (y : ℝ) (z : Fin p → ℝ) : Continuous fun θ : Fin (p + 2) → ℝ => C.ψ (vOf θ y) + gam θ ⬝ᵥ z :=
  (C.continuous.comp (continuous_vOf y)).add (by unfold gam dotProduct; fun_prop)

lemma bent_continuousAt (K : Law) (C : Curve) (hD : ∀ i, (D i).Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) : ContinuousAt (bentLik K C D) θ := by
  unfold bentLik
  refine tendsto_finsetSum _ fun i _ => Tendsto.const_mul _ ?_
  have cF : ∀ x, ContinuousAt (fun θ : Fin (p + 2) → ℝ => K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z)) θ := fun x => (K.continuous_F.comp (continuous_zOf C x _)).continuousAt
  have hr := (hD i).2
  unfold bentVal
  cases hs : (D i).seen <;> simp only [hs] at hr ⊢
  · rename_i x
    have c0 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => log (θ 0)) θ := (continuous_apply (0 : Fin (p + 2))).continuousAt.log hb.ne'
    have c1 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => log (C.ψ' (vOf θ x))) θ := (C.cont.comp (continuous_vOf x)).continuousAt.log (C.pos _).ne'
    have c2 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => K.h (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z)) θ := (K.continuous_h.comp (continuous_zOf C x _)).continuousAt
    exact (c0.add c1).add c2
  · rename_i x
    have q : 1 - K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z) ≠ 0 := by have := K.F_lt_one (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z); linarith
    have c0 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => 1 - K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z)) θ := continuousAt_const.sub (cF x)
    exact c0.log q
  · rename_i x; exact (cF x).log (K.F_pos _).ne'
  · rename_i l r
    have lt := K.F_strictMono (show C.ψ (vOf θ l) + gam θ ⬝ᵥ (D i).z < C.ψ (vOf θ r) + gam θ ⬝ᵥ (D i).z by have := C.rises (vOf_mono hb hr); linarith)
    exact ((cF r).sub (cF l)).log (sub_pos.2 lt).ne'

/-! ## From a ceiling to a highest point -/

/-- The weight of the exact failures at which the row fails. -/
lemma exact_sum (θ : Fin (p + 2) → ℝ) (C : Curve) {M : ℝ} (hD : ∀ i, (D i).Legal) (hM : ∀ i x, (D i).seen = .failedAt x → log (C.ψ' (vOf θ x)) ≤ M) :
    (∑ i, (D i).n * match (D i).seen with | .failedAt x => log (θ 0) + log (C.ψ' (vOf θ x)) | _ => 0) ≤ exactWeight D * (log (θ 0) + M) := by
  rw [exactWeight, Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  have := hM i
  cases hs : (D i).seen <;> simp only [mul_zero, zero_mul, le_refl]
  · rename_i x; exact mul_le_mul_of_nonneg_left (by linarith [this x hs]) (hD i).1.le

lemma exactWeight_pos (hD : ∀ i, (D i).Legal) (hE : ∃ i x, (D i).seen = .failedAt x) : 0 < exactWeight D := by
  obtain ⟨i, x, hx⟩ := hE
  refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, by simp only [hx]; exact (hD i).1⟩
  split; exacts [(hD j).1.le, le_rfl]

/-- **What Theorems 9 and 12 end with.** Let there be two ages in what is left, an exact failure, and a ceiling `A - c (|ψ(v)| + |γ|)` at every age left, and let `|ψ(v)|` grow without end with `|v|`. Then the places as good as a level are a closed and bounded set inside `b > 0`. -/
lemma compact_of_ceiling (K : Law) (C : Curve) (hD : ∀ i, (D i).Legal) (hE : ∃ i x, (D i).seen = .failedAt x) {x1 x2 : ℝ} (h1 : x1 ∈ Ages D y1 yK) (h2 : x2 ∈ Ages D y1 yK) (h12 : x1 < x2) (hno : ¬ BentWayOut D y1 yK)
    (hψ : ∀ R, ∃ V, ∀ v, |C.ψ v| ≤ R → |v| ≤ V) (hceil : ∃ A c : ℝ, 0 < c ∧ ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → ∀ x ∈ Ages D y1 yK, bentLik K C D θ ≤ A - c * (|C.ψ (vOf θ x)| + ‖gam θ‖)) (K0 : ℝ) :
    IsCompact {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K0 ≤ bentLik K C D θ} := by
  obtain ⟨A, c, c0, hc⟩ := hceil
  obtain ⟨A', c', c0', hc'⟩ := lik_below K C hD hno
  set R := (A - K0) / c with hR
  obtain ⟨V, hV⟩ := hψ R
  have V0 : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → K0 ≤ bentLik K C D θ → (∀ x ∈ Ages D y1 yK, |vOf θ x| ≤ V) ∧ ‖gam θ‖ ≤ R := fun θ hb hK => by
    have each : ∀ x ∈ Ages D y1 yK, |C.ψ (vOf θ x)| + ‖gam θ‖ ≤ R := fun x hx => by rw [hR, le_div_iff₀ c0]; linarith [hc θ hb x hx]
    exact ⟨fun x hx => hV _ (by linarith [each x hx, norm_nonneg (gam θ)]), by linarith [each x1 h1, abs_nonneg (C.ψ (vOf θ x1))]⟩
  have gap : 0 < x2 - x1 := sub_pos.2 h12
  have bB : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → K0 ≤ bentLik K C D θ → θ 0 ≤ 2 * V / (x2 - x1) := fun θ hb hK => by
    have a := (V0 θ hb hK).1 x1 h1; have b := (V0 θ hb hK).1 x2 h2
    rw [le_div_iff₀ gap]; unfold vOf at a b; linarith [(abs_le.1 a).1, (abs_le.1 b).2]
  -- the slope of the curve is bounded where `v` is
  obtain ⟨M, hM⟩ : ∃ M, ∀ v, |v| ≤ V → log (C.ψ' v) ≤ M := by
    have comp : IsCompact (Icc (-V) V) := isCompact_Icc
    obtain ⟨M, hM⟩ := (comp.image_of_continuousOn (f := fun v => log (C.ψ' v)) fun v _ => (C.cont.continuousAt.log (C.pos v).ne').continuousWithinAt).bddAbove
    exact ⟨M, fun v hv => hM ⟨v, abs_le.1 hv, rfl⟩⟩
  have Np := exactWeight_pos hD hE
  -- away from `b = 0`
  set δ := exp ((K0 - A') / exactWeight D - M) with hδ
  have bδ : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → K0 ≤ bentLik K C D θ → δ ≤ θ 0 := fun θ hb hK => by
    have a := hc' θ hb x1 h1
    have b := exact_sum (D := D) θ C (M := M) hD fun i x hx => hM _ ((V0 θ hb hK).1 x ⟨i, by simp only [Speaks, hx]⟩)
    have e : 0 ≤ c' * (|C.ψ (vOf θ x1)| + ‖gam θ‖) := by positivity
    rw [hδ, ← le_log_iff_exp_le hb, sub_le_iff_le_add, div_le_iff₀ Np]; linarith
  set B := 2 * V / (x2 - x1)
  set S : Set (Fin (p + 2) → ℝ) := Metric.closedBall 0 (max (max |B| (V + |B| * |x1|)) R) ∩ {θ | δ ≤ θ 0} with hS
  have clS : IsClosed {θ : Fin (p + 2) → ℝ | δ ≤ θ 0} := isClosed_le continuous_const (continuous_apply 0)
  have compS : IsCompact S := (isCompact_closedBall _ _).inter_right clS
  have posS : ∀ θ ∈ S, 0 < θ 0 := fun θ h => (exp_pos _).trans_le h.2
  have e : {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K0 ≤ bentLik K C D θ} = {θ | θ ∈ S ∧ K0 ≤ bentLik K C D θ} := by
    ext θ
    refine ⟨fun ⟨a, b⟩ => ⟨⟨?_, bδ θ a b⟩, b⟩, fun ⟨a, b⟩ => ⟨posS θ a, b⟩⟩
    have a' : 0 < θ 0 := a
    have k0 : |θ 0| ≤ |B| := by rw [abs_of_pos a']; exact (bB θ a b).trans (le_abs_self _)
    rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg ((abs_nonneg B).trans ((le_max_left _ _).trans (le_max_left _ _)))]
    intro j
    refine Fin.cases ?_ (fun j => Fin.cases ?_ (fun j => ?_) j) j
    · exact k0.trans ((le_max_left _ _).trans (le_max_left _ _))
    · refine le_trans ?_ ((le_max_right _ _).trans (le_max_left _ _))
      have h3 := (V0 θ a b).1 x1 h1
      have h4 : |θ 1| ≤ |vOf θ x1| + |θ 0 * x1| := by
        have : θ 1 = vOf θ x1 - θ 0 * x1 := by unfold vOf; ring
        rw [this]; exact abs_sub _ _
      rw [abs_mul] at h4
      have := mul_le_mul_of_nonneg_right k0 (abs_nonneg x1)
      show |θ 1| ≤ _
      linarith
    · exact (norm_le_pi_norm (gam θ) j).trans ((V0 θ a b).2.trans (le_max_right _ _))
  rw [e]
  exact compS.of_isClosed_subset (compS.isClosed.isClosed_le continuousOn_const fun θ h => (bent_continuousAt K C hD (posS θ h)).continuousWithinAt) fun θ h => h.1

lemma bent_top_of_compact (K : Law) (C : Curve) (hD : ∀ i, (D i).Legal) (hc : ∀ K0, IsCompact {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K0 ≤ bentLik K C D θ}) : ∃ θ, IsSummit (bentLik K C D) {θ | 0 < θ 0} θ :=
  top_of_compact (fun _ h => (bent_continuousAt K C hD h).continuousWithinAt) (show (Pi.single 0 1 : Fin (p + 2) → ℝ) ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} by simp) (hc _)

/-! ## Theorem 9 -/

/-- What Lemma 3 (a) and (b) say of the curves of the odds: `ψ` grows at least as `v`, and `λ = log ψ'` at most as `log (1 + |ψ|)`. -/
structure Curve.Odds (C : Curve) (c0 : ℝ) : Prop where
  a : ∀ v, |v| - c0 ≤ |C.ψ v|
  b : ∀ v, log (C.ψ' v) ≤ c0 + log (1 + |C.ψ v|)

/-- A log is below a small multiple and a constant. -/
lemma log_small {N d : ℝ} (hN : 0 ≤ N) (hd : 0 < d) : ∃ A, 0 ≤ A ∧ ∀ x, 0 ≤ x → N * log (1 + x) ≤ d * x + A := by
  obtain ⟨A, A0, h⟩ := log_le_line hN hd
  exact ⟨A + d, by positivity, fun x hx => (h (1 + x) (by linarith)).trans (by linarith)⟩

/-- **Theorem 9** of regressions.rst. For the curves of the odds: with an exact failure and two ages in what is left, and no way out, there is a highest point. (Of the ages left two are named: `x1 < x2`.) -/
theorem bent_best (K : Law) {C : Curve} {k : ℝ} (hC : C.Odds k) (hD : ∀ i, (D i).Legal) (hE : ∃ i x, (D i).seen = .failedAt x) {x1 x2 : ℝ} (h1 : x1 ∈ Ages D y1 yK) (h2 : x2 ∈ Ages D y1 yK) (h12 : x1 < x2) (hno : ¬ BentWayOut D y1 yK) :
    (∃ θ, IsSummit (bentLik K C D) {θ | 0 < θ 0} θ) ∧ ∀ K0, IsCompact {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K0 ≤ bentLik K C D θ} := by
  have comp : ∀ K0, IsCompact {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K0 ≤ bentLik K C D θ} := by
    refine compact_of_ceiling K C hD hE h1 h2 h12 hno (fun R => ⟨R + k, fun v hv => by linarith [hC.a v]⟩) ?_
    obtain ⟨A, c, c0, hc⟩ := lik_below K C hD hno
    have fin : (Ages D y1 yK).Finite := speaks_finite
    have Np := exactWeight_pos hD hE
    have gap : 0 < x2 - x1 := sub_pos.2 h12
    have k0 : 0 ≤ |k| := abs_nonneg k
    set N := exactWeight D
    -- each age has its own ceiling: take the one at which `|ψ|` is largest
    obtain ⟨A1, A10, hA1⟩ := log_small (N := N) (d := c / 4) Np.le (by positivity)
    obtain ⟨A2, A20, hA2⟩ := log_small (N := N) (d := c * (x2 - x1) / 8) Np.le (by positivity)
    refine ⟨A + A1 + A2 + N * |k| + c / 4 * |k|, c / 2, by positivity, fun θ hb x hx => ?_⟩
    obtain ⟨xm, hxm, hmax⟩ := fin.exists_maximalFor (fun x => |C.ψ (vOf θ x)|) _ ⟨x1, h1⟩
    have hmax' : ∀ y ∈ Ages D y1 yK, |C.ψ (vOf θ y)| ≤ |C.ψ (vOf θ xm)| := fun y hy => by
      rcases le_total (|C.ψ (vOf θ y)|) (|C.ψ (vOf θ xm)|) with h | h
      · exact h
      · exact hmax hy h
    set U := |C.ψ (vOf θ xm)| with hU
    have U0 : 0 ≤ U := abs_nonneg _
    have a := hc θ hb xm hxm
    have b := exact_sum (D := D) θ C (M := |k| + log (1 + U)) hD fun i y hy => (hC.b _).trans (add_le_add (le_abs_self k) (log_le_log (by positivity) (by linarith [hmax' y ⟨i, by simp only [Speaks, hy]⟩])))
    -- `b` is at most a multiple of `U + k`
    have b1 : θ 0 * (x2 - x1) ≤ 2 * (U + |k|) := by
      have e1 := hC.a (vOf θ x1); have e2 := hC.a (vOf θ x2)
      have e3 := hmax' x1 h1; have e4 := hmax' x2 h2
      have e5 := le_abs_self k
      have e6 := neg_abs_le (vOf θ x1); have e7 := le_abs_self (vOf θ x2)
      unfold vOf at *; linarith
    have b2 : θ 0 ≤ 2 * (U + |k|) / (x2 - x1) := by rw [le_div_iff₀ gap]; exact b1
    have b3 : N * log (θ 0) ≤ c / 4 * (U + |k|) + A2 := by
      have t := hA2 (θ 0) hb.le
      have l := mul_le_mul_of_nonneg_left (log_le_log hb (show θ 0 ≤ 1 + θ 0 by linarith)) Np.le
      have m := mul_le_mul_of_nonneg_left b1 (show 0 ≤ c / 8 by positivity)
      linarith
    have b4 := hA1 U U0
    have d1 := mul_le_mul_of_nonneg_left (hmax' x hx) c0.le
    have g0 := mul_nonneg c0.le (norm_nonneg (gam θ))
    have e : N * (log (θ 0) + (|k| + log (1 + U))) = N * log (θ 0) + N * |k| + N * log (1 + U) := by ring
    rw [e] at b
    linarith
  exact ⟨bent_top_of_compact K C hD comp, comp⟩

/-! ## With `b` known -/

/-- **Theorem 9**, last sentence: with `b` known the same holds, and one age is enough. -/
theorem bent_held_best (K : Law) {C : Curve} {k : ℝ} (hC : C.Odds k) (hD : ∀ i, (D i).Legal) {x1 : ℝ} (h1 : x1 ∈ Ages D y1 yK) (hno : ¬ BentWayOut D y1 yK) {b : ℝ} (hb : 0 < b) :
    (∃ θ : Fin (p + 2) → ℝ, θ 0 = b ∧ ∀ θ', θ' 0 = b → bentLik K C D θ' ≤ bentLik K C D θ) ∧ ∀ K0, IsCompact {θ : Fin (p + 2) → ℝ | θ 0 = b ∧ K0 ≤ bentLik K C D θ} := by
  have comp : ∀ K0, IsCompact {θ : Fin (p + 2) → ℝ | θ 0 = b ∧ K0 ≤ bentLik K C D θ} := fun K0 => by
    obtain ⟨A, c, c0, hc⟩ := lik_below K C hD hno
    have fin : (Ages D y1 yK).Finite := speaks_finite
    have Nn := exactWeight_nonneg hD
    set N := exactWeight D
    obtain ⟨A1, A10, hA1⟩ := log_small (N := N) (d := c / 2) Nn (by positivity)
    have ceil : ∀ θ : Fin (p + 2) → ℝ, θ 0 = b → bentLik K C D θ ≤ A + A1 + N * (log b + |k|) - c / 2 * (|C.ψ (vOf θ x1)| + ‖gam θ‖) := fun θ h0 => by
      have hb' : 0 < θ 0 := by rw [h0]; exact hb
      obtain ⟨xm, hxm, hmax⟩ := fin.exists_maximalFor (fun x => |C.ψ (vOf θ x)|) _ ⟨x1, h1⟩
      have hmax' : ∀ y ∈ Ages D y1 yK, |C.ψ (vOf θ y)| ≤ |C.ψ (vOf θ xm)| := fun y hy => by
        rcases le_total (|C.ψ (vOf θ y)|) (|C.ψ (vOf θ xm)|) with h | h
        · exact h
        · exact hmax hy h
      set U := |C.ψ (vOf θ xm)| with hU
      have U0 : 0 ≤ U := abs_nonneg _
      have a := hc θ hb' xm hxm
      have b' := exact_sum (D := D) θ C (M := |k| + log (1 + U)) hD fun i y hy => (hC.b _).trans (add_le_add (le_abs_self k) (log_le_log (by positivity) (by linarith [hmax' y ⟨i, by simp only [Speaks, hy]⟩])))
      have b4 := hA1 U U0
      have d1 := mul_le_mul_of_nonneg_left (hmax' x1 h1) c0.le
      have g0 := mul_nonneg c0.le (norm_nonneg (gam θ))
      replace b' := b'.trans_eq (show _ = N * (log b + |k|) + N * log (1 + U) by rw [h0]; ring)
      linarith
    set R := 2 * (A + A1 + N * (log b + |k|) - K0) / c with hR
    set S : Set (Fin (p + 2) → ℝ) := Metric.closedBall 0 (max (max b (R + k + b * |x1|)) R) ∩ {θ | θ 0 = b} with hS
    have clS : IsClosed {θ : Fin (p + 2) → ℝ | θ 0 = b} := isClosed_eq (continuous_apply 0) continuous_const
    have compS : IsCompact S := (isCompact_closedBall _ _).inter_right clS
    have e : {θ : Fin (p + 2) → ℝ | θ 0 = b ∧ K0 ≤ bentLik K C D θ} = {θ | θ ∈ S ∧ K0 ≤ bentLik K C D θ} := by
      ext θ
      refine ⟨fun ⟨a, hK⟩ => ⟨⟨?_, a⟩, hK⟩, fun ⟨a, hK⟩ => ⟨a.2, hK⟩⟩
      have s : |C.ψ (vOf θ x1)| + ‖gam θ‖ ≤ R := by rw [hR, le_div_iff₀ c0]; linarith [ceil θ a]
      rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg (hb.le.trans ((le_max_left _ _).trans (le_max_left _ _)))]
      intro j
      refine Fin.cases ?_ (fun j => Fin.cases ?_ (fun j => ?_) j) j
      · rw [a, norm_of_nonneg hb.le]; exact (le_max_left _ _).trans (le_max_left _ _)
      · refine le_trans ?_ ((le_max_right _ _).trans (le_max_left _ _))
        have h3 := hC.a (vOf θ x1)
        have h4 : |θ 1| ≤ |vOf θ x1| + |θ 0 * x1| := by
          have : θ 1 = vOf θ x1 - θ 0 * x1 := by unfold vOf; ring
          rw [this]; exact abs_sub _ _
        rw [abs_mul, a, abs_of_pos hb] at h4
        show |θ 1| ≤ R + k + b * |x1|
        linarith [norm_nonneg (gam θ)]
      · exact (norm_le_pi_norm (gam θ) j).trans ((by linarith [abs_nonneg (C.ψ (vOf θ x1))] : ‖gam θ‖ ≤ R).trans (le_max_right _ _))
    rw [e]
    exact compS.of_isClosed_subset (compS.isClosed.isClosed_le continuousOn_const fun θ h => (bent_continuousAt K C hD (by rw [show θ 0 = b from h.2]; exact hb)).continuousWithinAt) fun θ h => h.1
  refine ⟨?_, comp⟩
  set θ0 : Fin (p + 2) → ℝ := b • Pi.single 0 1
  have h0 : θ0 0 = b := by simp [θ0]
  obtain ⟨θ, hθ, hmax⟩ := (comp (bentLik K C D θ0)).exists_isMaxOn ⟨θ0, h0, le_rfl⟩ fun θ hθ => (bent_continuousAt K C hD (by rw [show θ 0 = b from hθ.1]; exact hb)).continuousWithinAt
  refine ⟨θ, hθ.1, fun θ' h' => ?_⟩
  rcases le_total (bentLik K C D θ0) (bentLik K C D θ') with h | h
  · exact hmax ⟨h', h⟩
  · exact h.trans hθ.2

/-! ## Theorem 10 -/

/-- **Theorem 10** of regressions.rst (separation), for the odds and the hazards and any curve: if some `γ` makes `γ'x` 0 at every exact failure and range, at most 0 at every running unit, at least 0 at every one found failed, and not 0 at some row, there is no highest point, whatever `b` is held at or not. -/
theorem bent_separated (K : Law) (C : Curve) (hD : ∀ i, (D i).Legal) {γ : Fin p → ℝ}
    (hs : ∀ i, match (D i).seen with | .failedAt _ => γ ⬝ᵥ (D i).z = 0 | .running _ => γ ⬝ᵥ (D i).z ≤ 0 | .failedBy _ => 0 ≤ γ ⬝ᵥ (D i).z | .failedBetween _ _ => γ ⬝ᵥ (D i).z = 0) (hne : ∃ i, γ ⬝ᵥ (D i).z ≠ 0) (θ : Fin (p + 2) → ℝ) :
    ∃ θ' : Fin (p + 2) → ℝ, θ' 0 = θ 0 ∧ θ' 1 = θ 1 ∧ bentLik K C D θ < bentLik K C D θ' := by
  set θ' : Fin (p + 2) → ℝ := vecCons (θ 0) (vecCons (θ 1) (gam θ + γ)) with hθ'
  have v : ∀ y, vOf θ' y = vOf θ y := fun _ => rfl
  have g : ∀ z, gam θ' ⬝ᵥ z = gam θ ⬝ᵥ z + γ ⬝ᵥ z := fun z => by rw [← add_dotProduct]; rfl
  refine ⟨θ', rfl, rfl, ?_⟩
  have F := K.F_strictMono
  have le : ∀ i, bentVal K C (D i) θ ≤ bentVal K C (D i) θ' ∧ (γ ⬝ᵥ (D i).z ≠ 0 → bentVal K C (D i) θ < bentVal K C (D i) θ') := fun i => by
    have a := hs i
    unfold bentVal
    cases hk : (D i).seen <;> simp only [hk, v, g] at a ⊢
    · rw [a, add_zero]; exact ⟨le_of_eq rfl, fun h => absurd rfl h⟩
    · rename_i x
      have q := K.F_lt_one (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z)
      exact ⟨log_le_log (by linarith) (by linarith [F.monotone (show C.ψ (vOf θ x) + (gam θ ⬝ᵥ (D i).z + γ ⬝ᵥ (D i).z) ≤ C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z by linarith)]),
        fun h => log_lt_log (by linarith) (by linarith [F (show C.ψ (vOf θ x) + (gam θ ⬝ᵥ (D i).z + γ ⬝ᵥ (D i).z) < C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z by linarith [lt_of_le_of_ne a h])])⟩
    · exact ⟨log_le_log (K.F_pos _) (F.monotone (by linarith)), fun h => log_lt_log (K.F_pos _) (F (by linarith [lt_of_le_of_ne a (Ne.symm h)]))⟩
    · rw [a, add_zero]; exact ⟨le_of_eq rfl, fun h => absurd rfl h⟩
  obtain ⟨j, hj⟩ := hne
  exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (le i).1 (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ((le j).2 hj) (hD j).1⟩

end Surpyval.RegressionsBent

#print axioms Surpyval.RegressionsBent.bent_lost
#print axioms Surpyval.RegressionsBent.bent_best
#print axioms Surpyval.RegressionsBent.bent_held_best
#print axioms Surpyval.RegressionsBent.bent_separated
