import SurpyvalProofs.CopulasCount
import SurpyvalProofs.CopulasWindowsTwo
import SurpyvalProofs.CopulasAMH

/-!
# Theorem 3 of copulas.rst for the AMH and the Frank of two series

`docs/proofs/copulas.rst`, Theorem 3. The Frank is over all `θ`: at 0 the usual formulas are quotients of two
functions that are 0 there, and analytic.
-/

open Set Filter Topology

namespace Surpyval.CopulasCount

open GeneralZeroCount
open CopulasAMH (Side)

variable {L : Type}

/-! ## The AMH -/

lemma ooc : (Ioo (-1 : ℝ) 1).OrdConnected := ordConnected_Ioo
lemma ooo : IsOpen (Ioo (-1 : ℝ) 1) := isOpen_Ioo

/-- By the kinds of the two sides. -/
lemma sides {J : Set ℝ} {f : ℝ → Side → Side → ℝ}
    (h1 : ∀ u v : L → ℝ, (∀ l, u l ∈ Ioo (0 : ℝ) 1) → (∀ l, v l ∈ Ioo (0 : ℝ) 1) →
      Built J fun l t => f t (.seen (u l)) (.seen (v l)))
    (h2 : ∀ u a b : L → ℝ, (∀ l, u l ∈ Ioo (0 : ℝ) 1) → (∀ l, 0 ≤ a l ∧ a l < b l ∧ b l ≤ 1) →
      Built J fun l t => f t (.seen (u l)) (.range (a l) (b l)))
    (h3 : ∀ u a b : L → ℝ, (∀ l, u l ∈ Ioo (0 : ℝ) 1) → (∀ l, 0 ≤ a l ∧ a l < b l ∧ b l ≤ 1) →
      Built J fun l t => f t (.range (a l) (b l)) (.seen (u l)))
    (h4 : ∀ a b a' b' : L → ℝ, (∀ l, 0 ≤ a l ∧ a l < b l ∧ b l ≤ 1) → (∀ l, 0 ≤ a' l ∧ a' l < b' l ∧ b' l ≤ 1) →
      Built J fun l t => f t (.range (a l) (b l)) (.range (a' l) (b' l)))
    (s q : L → Side) (hs : ∀ l, (s l).Legal) (hq : ∀ l, (q l).Legal) : Built J fun l t => f t (s l) (q l) := by
  classical
  let u : Side → ℝ := fun s => match s with | .seen u => u | .range _ _ => 1 / 2
  let a : Side → ℝ := fun s => match s with | .seen _ => 0 | .range a _ => a
  let b : Side → ℝ := fun s => match s with | .seen _ => 1 | .range _ b => b
  let S : Side → Prop := fun s => match s with | .seen _ => True | .range _ _ => False
  have hu : ∀ s : Side, s.Legal → u s ∈ Ioo (0 : ℝ) 1 := fun s h => by cases s <;> simp only [u] <;> [exact h; norm_num]
  have hab : ∀ s : Side, s.Legal → 0 ≤ a s ∧ a s < b s ∧ b s ≤ 1 := fun s h => by
    cases s <;> simp only [a, b] <;> [norm_num; exact h]
  refine (((h1 _ _ (fun l => hu _ (hs l)) fun l => hu _ (hq l)).cases (h2 _ _ _ (fun l => hu _ (hs l)) fun l => hab _ (hq l))
    fun l => S (q l)).cases ((h3 _ _ _ (fun l => hu _ (hq l)) fun l => hab _ (hs l)).cases
      (h4 _ _ _ _ (fun l => hab _ (hs l)) fun l => hab _ (hq l)) fun l => S (q l)) fun l => S (s l)).congr fun l t _ => ?_
  rcases s l with _ | _ <;> rcases q l with _ | _ <;> simp [S, u, a, b]

lemma amh_built (s q : L → Side) (hs : ∀ l, (s l).Legal) (hq : ∀ l, (q l).Legal) :
    Built (Ioo (-1) 1) fun l t => CopulasAMH.like t (s l) (q l) := by
  have v := Built.var (L := L) ooc ooo
  have one := Built.const (J := Ioo (-1 : ℝ) 1) fun _ : L => (1 : ℝ)
  have base : ∀ u w : L → ℝ, Built (Ioo (-1) 1) fun l t => 1 - t * (1 - u l) * (1 - w l) := fun u w =>
    one.sub ((v.mul (Built.const fun l => 1 - u l)).mul (Built.const fun l => 1 - w l))
  have b0 : ∀ u w : ℝ, u ∈ Icc (0 : ℝ) 1 → w ∈ Icc (0 : ℝ) 1 → ∀ t ∈ Ioo (-1 : ℝ) 1, 0 < 1 - t * (1 - u) * (1 - w) := by
    intro u w hu hw t ht
    have p : 0 ≤ (1 - u) * (1 - w) := mul_nonneg (by linarith [hu.2]) (by linarith [hw.2])
    have p1 : (1 - u) * (1 - w) ≤ 1 := by nlinarith [hu.1, hw.1, hu.2, hw.2]
    rw [mul_assoc]; nlinarith [ht.1, ht.2]
  have cop : ∀ u w : L → ℝ, (∀ l, u l ∈ Icc (0 : ℝ) 1) → (∀ l, w l ∈ Icc (0 : ℝ) 1) →
      Built (Ioo (-1) 1) fun l t => CopulasAMH.cop t (u l) (w l) := fun u w hu hw =>
    (Built.const fun l => u l * w l).div (base u w) fun l t ht => (b0 _ _ (hu l) (hw l) t ht).ne'
  have giv : ∀ u w : L → ℝ, (∀ l, u l ∈ Icc (0 : ℝ) 1) → (∀ l, w l ∈ Icc (0 : ℝ) 1) →
      Built (Ioo (-1) 1) fun l t => CopulasAMH.giv t (u l) (w l) := fun u w hu hw =>
    ((Built.const w).mul (one.sub (v.mul (Built.const fun l => 1 - w l)))).div ((base u w).pow 2) fun l t ht =>
      (pow_pos (b0 _ _ (hu l) (hw l) t ht) 2).ne'
  have den : ∀ u w : L → ℝ, (∀ l, u l ∈ Icc (0 : ℝ) 1) → (∀ l, w l ∈ Icc (0 : ℝ) 1) →
      Built (Ioo (-1) 1) fun l t => CopulasAMH.den t (u l) (w l) := fun u w hu hw =>
    (((one.sub v).mul (base u w)).add (((Built.const fun _ => 2).mul v).mul (Built.const fun l => u l * w l))).div
      ((base u w).pow 3) fun l t ht => (pow_pos (b0 _ _ (hu l) (hw l) t ht) 3).ne'
  have ia : ∀ {a b : ℝ}, 0 ≤ a ∧ a < b ∧ b ≤ 1 → a ∈ Icc (0 : ℝ) 1 := fun h => ⟨h.1, h.2.1.le.trans h.2.2⟩
  have ib : ∀ {a b : ℝ}, 0 ≤ a ∧ a < b ∧ b ≤ 1 → b ∈ Icc (0 : ℝ) 1 := fun h => ⟨h.1.trans h.2.1.le, h.2.2⟩
  have oc : ∀ {u : ℝ}, u ∈ Ioo (0 : ℝ) 1 → u ∈ Icc (0 : ℝ) 1 := fun h => ⟨h.1.le, h.2.le⟩
  refine sides (fun u w hu hw => den u w (fun l => oc (hu l)) fun l => oc (hw l))
    (fun u a b hu h => (giv u b (fun l => oc (hu l)) fun l => ib (h l)).sub (giv u a (fun l => oc (hu l)) fun l => ia (h l)))
    (fun u a b hu h => (giv u b (fun l => oc (hu l)) fun l => ib (h l)).sub (giv u a (fun l => oc (hu l)) fun l => ia (h l)))
    (fun a b a' b' h h' => ?_) s q hs hq
  exact ((cop b b' (fun l => ib (h l)) fun l => ib (h' l)).sub (cop a b' (fun l => ia (h l)) fun l => ib (h' l))).sub
    ((cop b a' (fun l => ib (h l)) fun l => ia (h' l)).sub (cop a a' (fun l => ia (h l)) fun l => ia (h' l)))

/-- **Theorem 3** of copulas.rst, the AMH, windows included. -/
theorem amh_count (K : ℕ) : ∃ N : ℕ, ∀ rows : List CopulasAMH.Row, rows.length ≤ K → (∀ r ∈ rows, r.Legal) →
    FewPeaks (Icc (-1) 1) (CopulasAMH.logLik rows) N := by
  let D := {rows : List CopulasAMH.Row // rows.length ≤ K ∧ ∀ r ∈ rows, r.Legal}
  have h0 : CopulasAMH.Row.Legal ⟨.range 0 1, .range 0 1, ((0, 1), (0, 1)), 1⟩ := by
    refine ⟨?_, ?_, ?_, ?_⟩ <;> (simp only [Side.Legal]; norm_num)
  have all : Built (L := D) (Ioo (-1) 1) fun l t => CopulasAMH.logLik l.1 t := by
    refine Built.list_sum (P := CopulasAMH.Row.Legal) h0 (φ := fun t r => r.n * Real.log (CopulasAMH.like t r.one r.two /
      CopulasAMH.like t (.range r.window.1.1 r.window.1.2) (.range r.window.2.1 r.window.2.2)))
      (fun r hr => ?_) K (fun l : D => l.1) fun l => l.2
    have a := amh_built (fun l => (r l).one) (fun l => (r l).two) (fun l => (hr l).1) fun l => (hr l).2.1
    have b := amh_built (fun l => Side.range (r l).window.1.1 (r l).window.1.2)
      (fun l => Side.range (r l).window.2.1 (r l).window.2.2) (fun l => (hr l).2.2.1) fun l => (hr l).2.2.2
    have a0 := fun l t (ht : t ∈ Ioo (-1 : ℝ) 1) => CopulasAMH.like_pos (Ioo_subset_Icc_self ht) (hr l).1 (hr l).2.1
    have b0 := fun l t (ht : t ∈ Ioo (-1 : ℝ) 1) => CopulasAMH.like_pos (Ioo_subset_Icc_self ht) (hr l).2.2.1 (hr l).2.2.2
    exact (Built.const fun l => (r l).n).mul ((a.div b fun l t ht => (b0 l t ht).ne').log ooc ooo fun l t ht =>
      (div_pos (a0 l t ht) (b0 l t ht)).ne')
  obtain ⟨N, hN⟩ := all.peaks ooc ooo
  refine ⟨N + ({-1, 1} : Finset ℝ).card, fun rows hK hr => few_peaks_ends ooo Ioo_subset_Icc_self
    (by rw [closure_Ioo (by norm_num)]) ?_ (fun t ht => ?_) (hN ⟨rows, hK, hr⟩)⟩
  · -- continuity
    unfold CopulasAMH.logLik
    have : ∀ rows : List CopulasAMH.Row, (∀ r ∈ rows, r.Legal) → ContinuousOn (fun t => (rows.map fun r => r.n *
        Real.log (CopulasAMH.like t r.one r.two / CopulasAMH.like t (.range r.window.1.1 r.window.1.2)
          (.range r.window.2.1 r.window.2.2))).sum) (Icc (-1) 1) := by
      intro rows
      induction rows with
      | nil => exact fun _ => by simpa using continuousOn_const
      | cons r rows ih =>
        intro h
        simp only [List.map_cons, List.sum_cons]
        have hr := h r List.mem_cons_self
        refine ContinuousOn.add (continuousOn_const.mul (ContinuousOn.log ((CopulasAMH.like_cont hr.1 hr.2.1).div
          (CopulasAMH.like_cont hr.2.2.1 hr.2.2.2) fun t ht => (CopulasAMH.like_pos ht hr.2.2.1 hr.2.2.2).ne')
          fun t ht => (div_pos (CopulasAMH.like_pos ht hr.1 hr.2.1) (CopulasAMH.like_pos ht hr.2.2.1 hr.2.2.2)).ne'))
          (ih fun q hq => h q (List.mem_cons_of_mem r hq))
    exact this rows hr
  · rcases ht.1.eq_or_lt with h | h
    · exact Or.inr (by simp [h])
    · rcases ht.2.eq_or_lt with k | k
      · exact Or.inr (by simp [k])
      · exact Or.inl ⟨h, k⟩

end Surpyval.CopulasCount

#print axioms Surpyval.CopulasCount.amh_count
