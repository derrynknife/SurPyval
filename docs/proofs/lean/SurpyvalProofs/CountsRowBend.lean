import SurpyvalProofs.CountsLaws
import SurpyvalProofs.CountsChord

/-!
# How far the log of the chance of a row bends down

For **Theorem 15a** of `docs/proofs/counts.rst`. A family of masses `f x y` is moved by a number `x` in a range. `bend y x` is the second derivative of `log (f x y)`. If the mean of `bend` over the counts of a row, weighted by their masses, is nowhere below `-k`, then the log of the chance of the row with `k x² / 2` added is convex: `row_convex` for a row
that ends, by Lemma 5, and `tail_convex` for one that does not, as a limit of rows that end. `rows_convex` puts the rows together.
-/

open Real Set Filter Topology

namespace Surpyval.CountsRowBend

open CountsDefinitions CountsOneNumber CountsLaws CountsChord

variable {f a bend : ℝ → ℕ → ℝ} {x₀ x₁ k : ℝ}

/-- The masses, their logs' slopes `a` and second derivatives `bend`, on an open set around the range, for counts up to `b`. -/
structure Smooth (f a bend : ℝ → ℕ → ℝ) (x₀ x₁ : ℝ) (b : ℕ) : Prop where
  near : ∃ U, IsOpen U ∧ Icc x₀ x₁ ⊆ U ∧ ∀ x ∈ U, ∀ y ≤ b, 0 < f x y ∧ HasDerivAt (fun x => log (f x y)) (a x y) x ∧ HasDerivAt (fun x => a x y) (bend x y) x

/-- A row that ends. -/
theorem row_convex {s b : ℕ} (hsb : s ≤ b) (h : Smooth f a bend x₀ x₁ b) (hk : ∀ x ∈ Icc x₀ x₁, -k * ∑ y ∈ Finset.Icc s b, f x y ≤ ∑ y ∈ Finset.Icc s b, f x y * bend x y) :
    ConvexOn ℝ (Icc x₀ x₁) fun x => log (chance (f x) s (b : ℕ∞)) + k / 2 * x ^ 2 := by
  obtain ⟨U, hU, hI, hd⟩ := h.near
  have ne : (Finset.Icc s b).Nonempty := ⟨s, Finset.mem_Icc.2 ⟨le_rfl, hsb⟩⟩
  have le : ∀ y ∈ Finset.Icc s b, y ≤ b := fun y hy => (Finset.mem_Icc.1 hy).2
  have key := fun x (hx : x ∈ U) => log_sum_bend (Finset.Icc s b) ne (f := fun y x => f x y) (a := fun y x => a x y) (b := fun y => bend x y) hU hx (fun y hy z hz => (hd z hz y (le y hy)).1) (fun y hy z hz => (hd z hz y (le y hy)).2.1) fun y hy => (hd x hx y (le y hy)).2.2
  -- the slope, as one function
  have d1 : ∀ x ∈ U, HasDerivAt (fun x => log (∑ y ∈ Finset.Icc s b, f x y)) (deriv (fun x => log (∑ y ∈ Finset.Icc s b, f x y)) x) x := fun x hx => by
    obtain ⟨D, D₂, h1, -, -⟩ := key x hx
    exact (h1 x hx).differentiableAt.hasDerivAt
  have d2 : ∀ x ∈ Icc x₀ x₁, ∃ D₂, HasDerivAt (deriv fun x => log (∑ y ∈ Finset.Icc s b, f x y)) D₂ x ∧ -k ≤ D₂ := fun x hx => by
    obtain ⟨D, D₂, h1, h2, h3⟩ := key x (hI hx)
    refine ⟨D₂, h2.congr_of_eventuallyEq ?_, le_trans ?_ h3⟩
    · filter_upwards [hU.mem_nhds (hI hx)] with z hz
      exact (h1 z hz).deriv
    · rw [le_div_iff₀ (Finset.sum_pos (fun y hy => (hd x (hI hx) y (le y hy)).1) ne)]; exact hk x hx
  choose! D₂ hD₂ using d2
  have o : interior (Icc x₀ x₁) ⊆ Icc x₀ x₁ := interior_subset
  refine convexOn_of_hasDerivWithinAt2_nonneg (f' := fun x => deriv (fun x => log (∑ y ∈ Finset.Icc s b, f x y)) x + k * x) (f'' := fun x => D₂ x + k) (convex_Icc _ _) (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
  · exact ((d1 x (hI hx)).continuousAt.continuousWithinAt).add (by fun_prop : Continuous fun x : ℝ => k / 2 * x ^ 2).continuousWithinAt
  · have q : HasDerivAt (fun x : ℝ => k / 2 * x ^ 2) (k * x) x := ((hasDerivAt_pow 2 x).const_mul (k / 2)).congr_deriv (by push_cast; ring)
    exact ((d1 x (hI (o hx))).add q).hasDerivWithinAt
  · exact ((hD₂ x (o hx)).1.add (((hasDerivAt_id x).const_mul k).congr_deriv (mul_one k))).hasDerivWithinAt
  · linarith [(hD₂ x (o hx)).2]

/-- A limit of convex functions is convex. -/
lemma convex_limit {g : ℕ → ℝ → ℝ} {h : ℝ → ℝ} {I : Set ℝ} (hI : Convex ℝ I) (hc : ∀ᶠ n in atTop, ConvexOn ℝ I (g n)) (hl : ∀ x ∈ I, Tendsto (fun n => g n x) atTop (𝓝 (h x))) : ConvexOn ℝ I h := by
  refine ⟨hI, fun x hx y hy u v hu hv huv => ?_⟩
  exact le_of_tendsto_of_tendsto (hl _ (hI hx hy hu hv huv)) (((hl x hx).const_smul u).add ((hl y hy).const_smul v)) (hc.mono fun n h => h.2 hx hy hu hv huv)

/-- The chance of a row that does not end is the limit of those that do. -/
lemma chance_limit {g : ℕ → ℝ} (hg : HasSum g 1) (s : ℕ) : Tendsto (fun b : ℕ => chance g s (b : ℕ∞)) atTop (𝓝 (chance g s ⊤)) := by
  have h1 := (hg.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)).sub_const (∑ y ∈ Finset.range s, g y)
  rw [chance_top]
  refine h1.congr' ?_
  filter_upwards [eventually_ge_atTop s] with b hb
  exact (chance_fin (fun _ : ℝ => g) 0 hb).symm

/-- A row that does not end. -/
theorem tail_convex {s : ℕ} (hl : ∀ x ∈ Icc x₀ x₁, Law (f x)) (h : ∀ b, Smooth f a bend x₀ x₁ b) (hk : ∀ b, s ≤ b → ∀ x ∈ Icc x₀ x₁, -k * ∑ y ∈ Finset.Icc s b, f x y ≤ ∑ y ∈ Finset.Icc s b, f x y * bend x y) :
    ConvexOn ℝ (Icc x₀ x₁) fun x => log (chance (f x) s ⊤) + k / 2 * x ^ 2 := by
  refine convex_limit (convex_Icc _ _) (eventually_atTop.2 ⟨s, fun b hb => row_convex hb (h b) (hk b hb)⟩) fun x hx => ?_
  have p := (hl x hx).chance_pos (s := s) (b := ⊤) le_top
  exact (((continuousAt_log p.ne').tendsto.comp (chance_limit (hl x hx).one s))).add_const _

/-- All rows together, with a `k` for each. -/
theorem rows_convex {rows : List Row} (hr : PlainRows rows) {κ : Row → ℝ} (h : ∀ r ∈ rows, ConvexOn ℝ (Icc x₀ x₁) fun x => log (chance (f x) r.s r.b) + κ r / 2 * x ^ 2) {K : ℝ} (hK : (rows.map fun r => r.n * κ r).sum ≤ K) :
    ConvexOn ℝ (Icc x₀ x₁) fun x => logLik rows (f x) + K / 2 * x ^ 2 := by
  have gen : ∀ l : List Row, (∀ r ∈ l, r ∈ rows) → ConvexOn ℝ (Icc x₀ x₁) fun x => (l.map fun r => r.n * log (chance (f x) r.s r.b)).sum + (l.map fun r => r.n * κ r).sum / 2 * x ^ 2 := by
    intro l
    induction l with
    | nil => intro _; simpa using convexOn_const (0:ℝ) (convex_Icc x₀ x₁)
    | cons r l ih =>
      intro hl
      have h1 := ((h r (hl r (by simp))).smul (hr.legal r (hl r (by simp))).weight.le).add (ih fun q hq => hl q (by simp [hq]))
      refine h1.congr fun x _ => ?_
      simp only [Pi.add_apply, smul_eq_mul, List.map_cons, List.sum_cons]; ring
  have sq : ConvexOn ℝ (Icc x₀ x₁) fun x : ℝ => x ^ 2 := (even_two.convexOn_pow (𝕜 := ℝ)).subset (subset_univ _) (convex_Icc _ _)
  have h2 := (gen rows fun _ h => h).add (sq.smul (show 0 ≤ (K - (rows.map fun r => r.n * κ r).sum) / 2 by linarith))
  refine h2.congr fun x _ => ?_
  simp only [Pi.add_apply, smul_eq_mul, logLik_eq hr]; ring

end Surpyval.CountsRowBend
