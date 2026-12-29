import SurpyvalProofs.GeneralZeroTower
import Mathlib.Analysis.Calculus.DSlope
import Mathlib.Analysis.Analytic.IsolatedZeros
import Mathlib.Analysis.Calculus.FDeriv.Analytic

/-!
# More ways to build a family: quotients that are analytic, lists of rows, and local maxima at a closed end
-/

open Set Filter Topology

namespace Surpyval.GeneralZeroCount

variable {L : Type*} {J : Set ℝ}

/-- The analytic families that are members once multiplied by a power of `g`. -/
def divided (K : Set ℝ) (A : Subring (L → ℝ → ℝ)) (g : L → ℝ → ℝ) (hg : g ∈ A) : Subring (L → ℝ → ℝ) where
  carrier := {p | (∀ l, AnalyticOnNhd ℝ (p l) K) ∧ ∃ n : ℕ, ∃ a ∈ A, ∀ l, ∀ t ∈ K, p l t * g l t ^ n = a l t}
  one_mem' := ⟨fun _ => analyticOnNhd_const, 0, 1, one_mem A, fun _ _ _ => by simp⟩
  zero_mem' := ⟨fun _ => analyticOnNhd_const, 0, 0, zero_mem A, fun _ _ _ => by simp⟩
  neg_mem' := by
    rintro p ⟨h, n, a, ha, e⟩
    exact ⟨fun l => (h l).neg, n, -a, neg_mem ha, fun l t ht => by simp [e l t ht]⟩
  add_mem' := by
    rintro p q ⟨h, n, a, ha, e⟩ ⟨h', m, b, hb, e'⟩
    refine ⟨fun l => (h l).add (h' l), n + m, a * g ^ m + b * g ^ n,
      add_mem (mul_mem ha (pow_mem hg m)) (mul_mem hb (pow_mem hg n)), fun l t ht => ?_⟩
    simp only [Pi.add_apply, Pi.mul_apply, Pi.pow_apply, ← e l t ht, ← e' l t ht]; ring
  mul_mem' := by
    rintro p q ⟨h, n, a, ha, e⟩ ⟨h', m, b, hb, e'⟩
    refine ⟨fun l => (h l).mul (h' l), n + m, a * b, mul_mem ha hb, fun l t ht => ?_⟩
    simp only [Pi.mul_apply, ← e l t ht, ← e' l t ht]; ring

theorem Closed.quotient (hJ : J.OrdConnected) (oJ : IsOpen J) {A : Subring (L → ℝ → ℝ)} (hA : Closed J A)
    {g : L → ℝ → ℝ} (hg : g ∈ A) (g0 : ∀ l, ∃ t ∈ J, g l t ≠ 0) :
    Closed J (divided J A g hg) ∧ A ≤ divided J A g hg := by
  have le : A ≤ divided J A g hg := fun a ha => ⟨hA.an a ha, 0, a, ha, fun _ _ _ => by simp⟩
  refine ⟨⟨fun c => le (hA.const c), ?_, fun F hF => hF.1, ?_⟩, le⟩
  · rintro p ⟨h, n, a, ha, e⟩
    obtain ⟨a', ha', da⟩ := hA.deriv a ha
    obtain ⟨g', hg', dg⟩ := hA.deriv g hg
    refine ⟨fun l => _root_.deriv (p l), ⟨fun l => (h l).deriv, n + 1, a' * g - (fun _ _ => (n : ℝ)) * a * g',
      sub_mem (mul_mem ha' hg) (mul_mem (mul_mem (hA.const fun _ => _) ha) hg'), fun l t ht => ?_⟩,
      fun l t ht => (h l t ht).differentiableAt.hasDerivAt⟩
    have d1 := (h l t ht).differentiableAt.hasDerivAt.fun_mul ((dg l t ht).fun_pow n)
    have d2 : HasDerivAt (fun t => p l t * g l t ^ n) (a' l t) t := (da l t ht).congr_of_eventuallyEq (by
      filter_upwards [oJ.mem_nhds ht] with s hs using e l s hs)
    have u := d1.unique d2
    simp only [Pi.sub_apply, Pi.mul_apply, ← u, ← e l t ht]
    rcases n with _ | n
    · simp
    · simp only [Nat.add_sub_cancel]; ring
  · rintro p ⟨h, n, a, ha, e⟩
    obtain ⟨N, hN⟩ := hA.few a ha
    refine ⟨N, fun l => (hN l).imp (fun k => ?_) fun k S hS => k S fun t ht => ⟨(hS t ht).1, ?_⟩⟩
    · -- next to a point where `g` is not 0
      obtain ⟨t, ht, gt⟩ := g0 l
      have c := (hA.an g hg l t ht).continuousAt.eventually_ne gt
      exact fun s hs => (h l).eqOn_zero_of_preconnected_of_eventuallyEq_zero hJ.isPreconnected ht (by
        filter_upwards [c, oJ.mem_nhds ht] with s k1 k2
        have := e l s k2
        rw [k s k2] at this
        exact (mul_eq_zero.mp this).resolve_right (pow_ne_zero n k1)) hs
    · rw [← e l t (hS t ht).1, (hS t ht).2, zero_mul]

namespace Built

variable {F G : L → ℝ → ℝ}

/-- A quotient that is analytic, though the denominator may have zeros. -/
lemma quot (hJ : J.OrdConnected) (oJ : IsOpen J) (h : Built J F) (k : Built J G) {q : L → ℝ → ℝ}
    (aq : ∀ l, AnalyticOnNhd ℝ (q l) J) (g0 : ∀ l, ∃ t ∈ J, G l t ≠ 0) (e : ∀ l, ∀ t ∈ J, q l t * G l t = F l t) :
    Built J q := fun A hA => by
  obtain ⟨B, hB, le, ⟨F0, m, e1⟩, G0, m', e2⟩ := both h k A hA
  obtain ⟨c, le'⟩ := hB.quotient hJ oJ m' fun l => by
    obtain ⟨t, ht, h⟩ := g0 l; exact ⟨t, ht, by rw [← e2 l t ht]; exact h⟩
  exact ⟨_, c, le.trans le', q, ⟨aq, 1, F0, m, fun l t ht => by rw [pow_one, ← e2 l t ht, ← e1 l t ht, e l t ht]⟩,
    fun _ _ _ => rfl⟩

/-- A sum over a list of the data, of bounded length. -/
lemma list_sum {α : Type*} {P : α → Prop} {a₀ : α} (h0 : P a₀) {φ : ℝ → α → ℝ}
    (h : ∀ r : L → α, (∀ l, P (r l)) → Built J fun l t => φ t (r l)) (K : ℕ) :
    ∀ R : L → List α, (∀ l, (R l).length ≤ K ∧ ∀ a ∈ R l, P a) → Built J fun l t => ((R l).map (φ t)).sum := by
  classical
  induction K with
  | zero =>
    exact fun R hR => (const fun _ => 0).congr fun l t _ => by
      rw [List.length_eq_zero_iff.mp (Nat.le_zero.mp (hR l).1)]; simp
  | succ K ih =>
    intro R hR
    have one := h (fun l => (R l).headD a₀) fun l => by
      have := (hR l).2
      cases e : R l with
      | nil => simpa [e] using h0
      | cons a r => simpa [e] using this a (by simp [e])
    have two := ih (fun l => (R l).tail) fun l => ⟨by
      have := (hR l).1
      rw [List.length_tail]; omega, fun a ha => (hR l).2 a (List.mem_of_mem_tail ha)⟩
    refine (cases (const fun _ => 0) (one.add two) fun l => R l = []).congr fun l t _ => ?_
    rcases e : R l with _ | ⟨a, r⟩ <;> simp

/-- A product over a list of the data, of bounded length. -/
lemma list_prod {α : Type*} {P : α → Prop} {a₀ : α} (h0 : P a₀) {φ : ℝ → α → ℝ}
    (h : ∀ r : L → α, (∀ l, P (r l)) → Built J fun l t => φ t (r l)) (K : ℕ) :
    ∀ R : L → List α, (∀ l, (R l).length ≤ K ∧ ∀ a ∈ R l, P a) → Built J fun l t => ((R l).map (φ t)).prod := by
  classical
  induction K with
  | zero =>
    exact fun R hR => (const fun _ => 1).congr fun l t _ => by
      rw [List.length_eq_zero_iff.mp (Nat.le_zero.mp (hR l).1)]; simp
  | succ K ih =>
    intro R hR
    have one := h (fun l => (R l).headD a₀) fun l => by
      have := (hR l).2
      cases e : R l with
      | nil => simpa [e] using h0
      | cons a r => simpa [e] using this a (by simp [e])
    have two := ih (fun l => (R l).tail) fun l => ⟨by
      have := (hR l).1
      rw [List.length_tail]; omega, fun a ha => (hR l).2 a (List.mem_of_mem_tail ha)⟩
    refine (cases (const fun _ => 1) (one.mul two) fun l => R l = []).congr fun l t _ => ?_
    rcases e : R l with _ | ⟨a, r⟩ <;> simp

end Built

/-- At most `N` peaks on `T`, unless `f` is the same all over `T`: a peak is a point near which nothing in `T` is higher. -/
def FewPeaks (T : Set ℝ) (f : ℝ → ℝ) (N : ℕ) : Prop :=
  (∀ s ∈ T, ∀ t ∈ T, f s = f t) ∨ ∀ S : Finset ℝ, (∀ t ∈ S, t ∈ T ∧ IsLocalMaxOn f T t) → S.card ≤ N

/-- From the open interval to the range with its closed ends. -/
lemma few_peaks_ends {T : Set ℝ} (oJ : IsOpen J) (JT : J ⊆ T) (dense : T ⊆ closure J) {f : ℝ → ℝ} (hf : ContinuousOn f T)
    {E : Finset ℝ} (hE : T ⊆ J ∪ E) {N : ℕ} (h : (∀ s ∈ J, ∀ t ∈ J, f s = f t) ∨
      ∀ S : Finset ℝ, (∀ t ∈ S, t ∈ J ∧ IsLocalMax f t) → S.card ≤ N) : FewPeaks T f (N + E.card) := by
  classical
  rcases h with h | h
  · left
    rcases J.eq_empty_or_nonempty with rfl | ⟨s₀, hs₀⟩
    · intro s hs; have := dense hs; simp at this
    · have : ∀ s ∈ T, f s = f s₀ := fun s hs =>
        Set.EqOn.of_subset_closure (s := J) (t := T) (g := fun _ => f s₀) (fun t ht => h t ht s₀ hs₀) hf
          continuousOn_const JT dense hs
      exact fun s hs t ht => by rw [this s hs, this t ht]
  · right
    intro S hS
    have a := h (S.filter fun t => t ∈ J) fun t ht => by
      rw [Finset.mem_filter] at ht
      refine ⟨ht.2, (hS t ht.1).2.isLocalMax (mem_of_superset (oJ.mem_nhds ht.2) JT)⟩
    have b : (S.filter fun t => t ∉ J).card ≤ E.card := Finset.card_le_card fun t ht => by
      rw [Finset.mem_filter] at ht
      exact Finset.mem_coe.mp ((hE (hS t ht.1).1).resolve_left ht.2)
    have := Finset.card_filter_add_card_filter_not (s := S) (fun t => t ∈ J)
    omega

end Surpyval.GeneralZeroCount
