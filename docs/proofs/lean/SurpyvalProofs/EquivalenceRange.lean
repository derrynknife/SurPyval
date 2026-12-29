import Mathlib
import SurpyvalProofs.EquivalenceCeiling

/-!
# The ceiling over a range of the free number

`docs/proofs/equivalence_ageing.rst`, Theorem 12 and "the bends used": each function that bends one way is replaced by its tangent at one end or its chord, and the result is highest at one of the two ends of the range.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceRange

open Surpyval.EquivalenceCeiling

/-- `f` bends one way between `q₀` and `q₁`: up all the way, or down all the way. -/
def BendsOneWay (f : ℝ → ℝ) (q0 q1 : ℝ) : Prop := ConvexOn ℝ (Icc q0 q1) f ∨ ConcaveOn ℝ (Icc q0 q1) f

/-- The chord from `q₀` to `q₁`, and the line from `q₀` with the slope `d`. -/
noncomputable def chord (f : ℝ → ℝ) (q0 q1 q : ℝ) : ℝ := f q0 + (f q1 - f q0) / (q1 - q0) * (q - q0)
noncomputable def tangentLine (f : ℝ → ℝ) (d q0 q : ℝ) : ℝ := f q0 + d * (q - q0)

/-- Of the two, whichever makes `w f` the smaller: they start from one point, so that is one of them on the whole range. -/
noncomputable def least (w : ℝ) (f : ℝ → ℝ) (d q0 q1 q : ℝ) : ℝ := min (w * tangentLine f d q0 q) (w * chord f q0 q1 q)

variable {q0 q1 q : ℝ}

lemma chord_above {f : ℝ → ℝ} (hf : ConvexOn ℝ (Icc q0 q1) f) (h : q0 < q1) (hq : q ∈ Icc q0 q1) : f q ≤ chord f q0 q1 q := by
  have hd : 0 < q1 - q0 := sub_pos.2 h
  have h1 := hf.2 (left_mem_Icc.2 h.le) (right_mem_Icc.2 h.le)
    (div_nonneg (sub_nonneg.2 hq.2) hd.le) (div_nonneg (sub_nonneg.2 hq.1) hd.le)
    (show (q1 - q) / (q1 - q0) + (q - q0) / (q1 - q0) = 1 by field_simp; ring)
  simp only [smul_eq_mul] at h1
  have e : (q1 - q) / (q1 - q0) * q0 + (q - q0) / (q1 - q0) * q1 = q := by field_simp; ring
  rw [e] at h1
  refine h1.trans (le_of_eq ?_)
  unfold chord; field_simp; ring

lemma tangent_below {f : ℝ → ℝ} {d : ℝ} (hf : ConvexOn ℝ (Icc q0 q1) f) (h : q0 < q1) (hd : HasDerivWithinAt f d (Ici q0) q0) (hq : q ∈ Icc q0 q1) :
    tangentLine f d q0 q ≤ f q := by
  rcases hq.1.eq_or_lt with rfl | hlt
  · simp [tangentLine]
  · have h1 := hf.le_slope_of_hasDerivWithinAt_Ioi (left_mem_Icc.2 h.le) hq hlt (hd.mono Ioi_subset_Ici_self)
    rw [slope_def_field, le_div_iff₀ (sub_pos.2 hlt)] at h1
    unfold tangentLine; linarith

/-- The smaller of the two is not above `w f`. -/
lemma least_le {w : ℝ} {f : ℝ → ℝ} {d : ℝ} (hf : BendsOneWay f q0 q1) (h : q0 < q1) (hd : HasDerivWithinAt f d (Ici q0) q0) (hq : q ∈ Icc q0 q1) :
    least w f d q0 q1 q ≤ w * f q := by
  have key : (tangentLine f d q0 q ≤ f q ∧ f q ≤ chord f q0 q1 q) ∨ (chord f q0 q1 q ≤ f q ∧ f q ≤ tangentLine f d q0 q) := by
    rcases hf with hf | hf
    · exact .inl ⟨tangent_below hf h hd hq, chord_above hf h hq⟩
    · have h1 := tangent_below hf.neg h hd.neg hq
      have h2 := chord_above hf.neg h hq
      simp only [tangentLine, chord, Pi.neg_apply] at h1 h2 ⊢
      refine .inr ⟨?_, by linarith⟩
      have e : (-f q1 - -f q0) / (q1 - q0) * (q - q0) = -((f q1 - f q0) / (q1 - q0) * (q - q0)) := by ring
      rw [e] at h2; linarith
  unfold least
  rcases le_total 0 w with hw | hw <;> rcases key with ⟨a, b⟩ | ⟨a, b⟩
  · exact min_le_of_left_le (mul_le_mul_of_nonneg_left a hw)
  · exact min_le_of_right_le (mul_le_mul_of_nonneg_left a hw)
  · exact min_le_of_right_le (mul_le_mul_of_nonpos_left b hw)
  · exact min_le_of_left_le (mul_le_mul_of_nonpos_left b hw)

/-- It is a straight line on the range. -/
lemma least_line (w : ℝ) (f : ℝ → ℝ) (d q0 q1 : ℝ) : ∃ s, ∀ q ∈ Icc q0 q1, least w f d q0 q1 q = w * f q0 + s * (q - q0) := by
  refine ⟨min (w * d) (w * ((f q1 - f q0) / (q1 - q0))), fun q hq => ?_⟩
  have h0 : 0 ≤ q - q0 := sub_nonneg.2 hq.1
  unfold least tangentLine chord
  rw [mul_add, mul_add, min_add_add_left, ← mul_assoc, ← mul_assoc, min_mul_of_nonneg _ _ h0]

/-- A straight line is as high at the one or the other end; so is what bends up. -/
lemma max_at_ends {U : ℝ → ℝ} (hU : ConvexOn ℝ (Icc q0 q1) U) (h : q0 ≤ q1) (hq : q ∈ Icc q0 q1) : U q ≤ max (U q0) (U q1) :=
  hU.le_max_of_mem_Icc (left_mem_Icc.2 h) (right_mem_Icc.2 h) hq

lemma line_convex (c s : ℝ) (I : Set ℝ) (hI : Convex ℝ I) : ConvexOn ℝ I fun q => c + s * (q - q0) := by
  refine ⟨hI, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩
  simp only [smul_eq_mul]
  have : b = 1 - a := by linarith
  subst this; ring

section Statement

variable {α κ : Type*} [Fintype α] [Fintype κ]

/-- The line below `S = Σ w y`, and the line above `C = Σ c`, of Theorem 12. -/
noncomputable def lineBelow (w : α → ℝ) (y : α → ℝ → ℝ) (d : α → ℝ) (q0 q1 q : ℝ) : ℝ := ∑ i, least (w i) (y i) (d i) q0 q1 q
noncomputable def lineAbove (c : κ → ℝ → ℝ) (e : κ → ℝ) (q0 q1 q : ℝ) : ℝ := -∑ k, least (-1) (c k) (e k) q0 q1 q

variable {w : α → ℝ} {y : α → ℝ → ℝ} {d : α → ℝ} {c : κ → ℝ → ℝ} {e : κ → ℝ}

lemma sum_least_line (w : α → ℝ) (y : α → ℝ → ℝ) (d : α → ℝ) (q0 q1 : ℝ) : ∃ c s, ∀ q ∈ Icc q0 q1, ∑ i, least (w i) (y i) (d i) q0 q1 q = c + s * (q - q0) := by
  choose s hs using fun i => least_line (w i) (y i) (d i) q0 q1
  refine ⟨∑ i, w i * y i q0, ∑ i, s i, fun q hq => ?_⟩
  rw [Finset.sum_congr rfl fun i _ => hs i q hq, Finset.sum_add_distrib, Finset.sum_mul]

/-- The two lines are on their sides. -/
lemma lines_hold (h : q0 < q1) (hy : ∀ i, BendsOneWay (y i) q0 q1) (hd : ∀ i, HasDerivWithinAt (y i) (d i) (Ici q0) q0)
    (hc : ∀ k, BendsOneWay (c k) q0 q1) (he : ∀ k, HasDerivWithinAt (c k) (e k) (Ici q0) q0) (hq : q ∈ Icc q0 q1) :
    lineBelow w y d q0 q1 q ≤ ∑ i, w i * y i q ∧ ∑ k, c k q ≤ lineAbove c e q0 q1 q := by
  refine ⟨Finset.sum_le_sum fun i _ => least_le (hy i) h (hd i) hq, ?_⟩
  have := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => least_le (w := -1) (hc k) h (he k) hq
  simp only [neg_mul, one_mul, Finset.sum_neg_distrib] at this
  unfold lineAbove; linarith

/-- What rises with a straight line below 0 slope: `-N log` of a line above 0 bends up. -/
lemma neg_log_line_convex {N c s : ℝ} (hN : 0 ≤ N) (hq : ∀ q ∈ Icc q0 q1, 0 < c + s * (q - q0)) :
    ConvexOn ℝ (Icc q0 q1) fun q => -(N * log (c + s * (q - q0))) := by
  refine ⟨convex_Icc _ _, fun x hx y hy a b ha hb hab => ?_⟩
  have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (hq x hx)) (mem_Ioi.2 (hq y hy)) ha hb hab
  simp only [smul_eq_mul] at h1 ⊢
  have e : a * (c + s * (x - q0)) + b * (c + s * (y - q0)) = c + s * (a * x + b * y - q0) := by
    have : b = 1 - a := by linarith
    subst this; ring
  rw [e] at h1
  have := mul_le_mul_of_nonneg_left h1 hN
  linarith

/-- **Theorem 12** of equivalence_ageing.rst (a range of `q`), with the ceiling of Theorem 11 for a law with a shape. Let each log age `y i` bend one way between `q₀` and `q₁`, and let `C` be a sum of functions that do. Replace each by its tangent at `q₀` or its
chord, whichever makes the ceiling larger: `S` by the line `lineBelow`, `C` by the line `lineAbove`. If the line for `S` is above 0 at both ends, then on the whole range `S > 0`, and the ceiling is at most the larger of the two values
of the ceiling so got at the ends. -/
theorem equivalence_range {B N : ℝ} (hN : 0 ≤ N) (h : q0 < q1) (hy : ∀ i, BendsOneWay (y i) q0 q1) (hd : ∀ i, HasDerivWithinAt (y i) (d i) (Ici q0) q0)
    (hc : ∀ k, BendsOneWay (c k) q0 q1) (he : ∀ k, HasDerivWithinAt (c k) (e k) (Ici q0) q0)
    (h0 : 0 < lineBelow w y d q0 q1 q0) (h1 : 0 < lineBelow w y d q0 q1 q1) {U : ℝ → ℝ}
    (hU : U = fun q => B + N * log (N / lineBelow w y d q0 q1 q) - N + lineAbove c e q0 q1 q) (hq : q ∈ Icc q0 q1) :
    0 < ∑ i, w i * y i q ∧ B + N * log (N / ∑ i, w i * y i q) - N + ∑ k, c k q ≤ max (U q0) (U q1) := by
  obtain ⟨c1, s1, l1⟩ := sum_least_line w y d q0 q1
  obtain ⟨c2, s2, l2⟩ := sum_least_line (fun _ => -1) c e q0 q1
  have l1' : ∀ q ∈ Icc q0 q1, lineBelow w y d q0 q1 q = c1 + s1 * (q - q0) := l1
  have l2' : ∀ q ∈ Icc q0 q1, lineAbove c e q0 q1 q = -c2 + -s2 * (q - q0) := fun q hq => by
    rw [lineAbove, l2 q hq]; ring
  have m0 : q0 ∈ Icc q0 q1 := left_mem_Icc.2 h.le
  have m1 : q1 ∈ Icc q0 q1 := right_mem_Icc.2 h.le
  have pos : ∀ q ∈ Icc q0 q1, 0 < c1 + s1 * (q - q0) := fun q hq => by
    rw [l1' q0 m0, sub_self, mul_zero, add_zero] at h0
    rw [l1' q1 m1] at h1
    rcases le_total 0 s1 with hs | hs
    · have := mul_nonneg hs (sub_nonneg.2 hq.1); linarith
    · have := mul_le_mul_of_nonpos_left (sub_le_sub_right hq.2 q0) hs; linarith
  obtain ⟨b1, b2⟩ := lines_hold (w := w) h hy hd hc he hq
  have hS : 0 < lineBelow w y d q0 q1 q := by rw [l1' q hq]; exact pos q hq
  refine ⟨hS.trans_le b1, ?_⟩
  -- the ceiling so got bends up
  have conv : ConvexOn ℝ (Icc q0 q1) U := by
    have h2 : ConvexOn ℝ (Icc q0 q1) fun q => -(N * log (c1 + s1 * (q - q0))) + (-c2 + -s2 * (q - q0)) + (B + N * log N - N) :=
      ((neg_log_line_convex hN pos).add (line_convex _ _ _ (convex_Icc _ _))).add_const _
    refine h2.congr fun q hq => ?_
    rw [hU]
    simp only
    rw [l1' q hq, l2' q hq]
    rcases hN.eq_or_lt with rfl | hN'
    · simp; ring
    · rw [log_div hN'.ne' (pos q hq).ne']; ring
  refine le_trans ?_ (max_at_ends conv h.le hq)
  rw [hU]
  simp only
  have h3 : N * log (N / ∑ i, w i * y i q) ≤ N * log (N / lineBelow w y d q0 q1 q) := by
    rcases hN.eq_or_lt with rfl | hN'
    · simp
    · have := hS.trans_le b1
      gcongr
  linarith

/-- **Theorem 12** for an Exponential, whose shape is 1: the ceiling is `B - S(q) + C(q)`. -/
theorem equivalence_range_exponential {B : ℝ} (h : q0 < q1) (hy : ∀ i, BendsOneWay (y i) q0 q1) (hd : ∀ i, HasDerivWithinAt (y i) (d i) (Ici q0) q0)
    (hc : ∀ k, BendsOneWay (c k) q0 q1) (he : ∀ k, HasDerivWithinAt (c k) (e k) (Ici q0) q0) {U : ℝ → ℝ}
    (hU : U = fun q => B - lineBelow w y d q0 q1 q + lineAbove c e q0 q1 q) (hq : q ∈ Icc q0 q1) :
    B - ∑ i, w i * y i q + ∑ k, c k q ≤ max (U q0) (U q1) := by
  obtain ⟨c1, s1, l1⟩ := sum_least_line w y d q0 q1
  obtain ⟨c2, s2, l2⟩ := sum_least_line (fun _ => -1) c e q0 q1
  obtain ⟨b1, b2⟩ := lines_hold (w := w) h hy hd hc he hq
  have conv : ConvexOn ℝ (Icc q0 q1) U := by
    refine (line_convex (q0 := q0) (B - c1 - c2) (-s1 - s2) _ (convex_Icc q0 q1)).congr fun q hq => ?_
    rw [hU]
    simp only [lineBelow, lineAbove]
    rw [l1 q hq, l2 q hq]; ring
  refine le_trans ?_ (max_at_ends conv h.le hq)
  rw [hU]; simp only; linarith

/-- **Theorem 12** for any ceiling that is a function `G` of `S`, which bends up and falls, such as `N G(S / N)` of a Gamma. -/
theorem equivalence_range_of_convex {G : ℝ → ℝ} (hG : ConvexOn ℝ (Ioi 0) G) (hG' : AntitoneOn G (Ioi 0)) (h : q0 < q1) (hy : ∀ i, BendsOneWay (y i) q0 q1)
    (hd : ∀ i, HasDerivWithinAt (y i) (d i) (Ici q0) q0) (hc : ∀ k, BendsOneWay (c k) q0 q1) (he : ∀ k, HasDerivWithinAt (c k) (e k) (Ici q0) q0)
    (h0 : 0 < lineBelow w y d q0 q1 q0) (h1 : 0 < lineBelow w y d q0 q1 q1) {U : ℝ → ℝ}
    (hU : U = fun q => G (lineBelow w y d q0 q1 q) + lineAbove c e q0 q1 q) (hq : q ∈ Icc q0 q1) :
    0 < ∑ i, w i * y i q ∧ G (∑ i, w i * y i q) + ∑ k, c k q ≤ max (U q0) (U q1) := by
  obtain ⟨c1, s1, l1⟩ := sum_least_line w y d q0 q1
  obtain ⟨c2, s2, l2⟩ := sum_least_line (fun _ => -1) c e q0 q1
  have l1' : ∀ q ∈ Icc q0 q1, lineBelow w y d q0 q1 q = c1 + s1 * (q - q0) := l1
  have l2' : ∀ q ∈ Icc q0 q1, lineAbove c e q0 q1 q = -c2 + -s2 * (q - q0) := fun q hq => by
    rw [lineAbove, l2 q hq]; ring
  have pos : ∀ q ∈ Icc q0 q1, 0 < c1 + s1 * (q - q0) := fun q hq => by
    rw [l1' q0 (left_mem_Icc.2 h.le), sub_self, mul_zero, add_zero] at h0
    rw [l1' q1 (right_mem_Icc.2 h.le)] at h1
    rcases le_total 0 s1 with hs | hs
    · have := mul_nonneg hs (sub_nonneg.2 hq.1); linarith
    · have := mul_le_mul_of_nonpos_left (sub_le_sub_right hq.2 q0) hs; linarith
  obtain ⟨b1, b2⟩ := lines_hold (w := w) h hy hd hc he hq
  have hS : 0 < lineBelow w y d q0 q1 q := by rw [l1' q hq]; exact pos q hq
  refine ⟨hS.trans_le b1, ?_⟩
  have conv : ConvexOn ℝ (Icc q0 q1) U := by
    have g : ConvexOn ℝ (Icc q0 q1) fun q => G (c1 + s1 * (q - q0)) := by
      refine ⟨convex_Icc _ _, fun x hx y hy a b ha hb hab => ?_⟩
      have := hG.2 (mem_Ioi.2 (pos x hx)) (mem_Ioi.2 (pos y hy)) ha hb hab
      simp only [smul_eq_mul] at this ⊢
      have e : a * (c1 + s1 * (x - q0)) + b * (c1 + s1 * (y - q0)) = c1 + s1 * (a * x + b * y - q0) := by
        have : b = 1 - a := by linarith
        subst this; ring
      rwa [e] at this
    refine (g.add (line_convex (q0 := q0) (-c2) (-s2) _ (convex_Icc q0 q1))).congr fun q hq => ?_
    rw [hU]
    simp only [Pi.add_apply]
    rw [l1' q hq, l2' q hq]
  refine le_trans ?_ (max_at_ends conv h.le hq)
  rw [hU]; simp only
  have := hG' (mem_Ioi.2 hS) (mem_Ioi.2 (hS.trans_le b1)) b1
  linarith

/-- **Theorem 12** for the pair of lines in the shape, where no failure has a known age: `B₁ + τ (B₂ - B₁)`, `τ = S₁⁻ / (S₁⁻ + S₂)`. With the straight lines `L₁` below `S₁` and `L₂ > 0` below `S₂` it is highest at one of the two ends. -/
theorem equivalence_range_pair {B1 B2 a1 s1 a2 s2 : ℝ} (hB : B1 ≤ B2) (h : q0 ≤ q1) (hL : ∀ q ∈ Icc q0 q1, 0 < a2 + s2 * (q - q0)) {S1 S2 : ℝ}
    (hS1 : a1 + s1 * (q - q0) ≤ S1) (hS2 : a2 + s2 * (q - q0) ≤ S2) (hq : q ∈ Icc q0 q1) {U : ℝ → ℝ}
    (hU : U = fun q => B1 + max (-(a1 + s1 * (q - q0))) 0 / (max (-(a1 + s1 * (q - q0))) 0 + (a2 + s2 * (q - q0))) * (B2 - B1)) :
    B1 + max (-S1) 0 / (max (-S1) 0 + S2) * (B2 - B1) ≤ max (U q0) (U q1) := by
  have hD : 0 ≤ B2 - B1 := sub_nonneg.2 hB
  -- the share rises as `S₁` or `S₂` falls
  have mono : ∀ {u u' v v' : ℝ}, 0 ≤ u → u ≤ u' → 0 < v' → v' ≤ v → u / (u + v) ≤ u' / (u' + v') := fun {u u' v v'} hu huu hv hvv => by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
  have step : B1 + max (-S1) 0 / (max (-S1) 0 + S2) * (B2 - B1) ≤ U q := by
    rw [hU]; simp only; gcongr B1 + ?_ * (B2 - B1)
    exact mono (le_max_right _ _) (max_le_max (by linarith) le_rfl) (hL q hq) hS2
  refine step.trans ?_
  -- on the range the share is at most a number exactly where a line is not above 0
  set M := max (U q0) (U q1) with hM
  by_contra hlt
  rw [not_le] at hlt
  set m : ℝ → ℝ := fun q => max (-(a1 + s1 * (q - q0))) 0 with hm
  have m0 : ∀ q, 0 ≤ m q := fun q => le_max_right _ _
  have posd : ∀ q ∈ Icc q0 q1, 0 < m q + (a2 + s2 * (q - q0)) := fun q hq => by linarith [m0 q, hL q hq]
  -- `U q > M` says `m q (B₂ - M) > (M - B₁) L₂ q`
  have trans : ∀ q ∈ Icc q0 q1, U q - M = (m q * (B2 - M) - (M - B1) * (a2 + s2 * (q - q0))) / (m q + (a2 + s2 * (q - q0))) := fun q hq => by
    have := (posd q hq).ne'
    rw [hU]; simp only; rw [show max (-(a1 + s1 * (q - q0))) 0 = m q from rfl]; field_simp; ring
  have e0 : m q0 * (B2 - M) - (M - B1) * (a2 + s2 * (q0 - q0)) ≤ 0 := by
    have h1 := trans q0 (left_mem_Icc.2 h)
    have h2 : U q0 - M ≤ 0 := sub_nonpos.2 (le_max_left _ _)
    rw [h1, div_nonpos_iff] at h2
    rcases h2 with h2 | h2
    · exact absurd h2.2 (not_le.2 (posd q0 (left_mem_Icc.2 h)))
    · exact h2.1
  have e1 : m q1 * (B2 - M) - (M - B1) * (a2 + s2 * (q1 - q0)) ≤ 0 := by
    have h1 := trans q1 (right_mem_Icc.2 h)
    have h2 : U q1 - M ≤ 0 := sub_nonpos.2 (le_max_right _ _)
    rw [h1, div_nonpos_iff] at h2
    rcases h2 with h2 | h2
    · exact absurd h2.2 (not_le.2 (posd q1 (right_mem_Icc.2 h)))
    · exact h2.1
  have ex : 0 < m q * (B2 - M) - (M - B1) * (a2 + s2 * (q - q0)) := by
    have h1 := trans q hq
    have h2 : 0 < U q - M := sub_pos.2 hlt
    rw [h1] at h2
    exact (div_pos_iff_of_pos_right (posd q hq)).1 h2
  -- `U` is at most `B₂`, so `B₂ - M > 0`
  have hUB : ∀ q ∈ Icc q0 q1, U q ≤ B2 := fun q hq => by
    rw [hU]; simp only
    have : max (-(a1 + s1 * (q - q0))) 0 / (max (-(a1 + s1 * (q - q0))) 0 + (a2 + s2 * (q - q0))) ≤ 1 :=
      (div_le_one (posd q hq)).2 (by linarith [hL q hq])
    nlinarith
  have hBM : 0 ≤ B2 - M := by linarith [hUB q hq]
  have hc : ConvexOn ℝ (Icc q0 q1) fun q => m q * (B2 - M) - (M - B1) * (a2 + s2 * (q - q0)) := by
    have c1 : ConvexOn ℝ (Icc q0 q1) m :=
      ((line_convex (q0 := q0) (-a1) (-s1) _ (convex_Icc q0 q1)).congr fun q _ => by ring).sup (convexOn_const 0 (convex_Icc _ _))
    have c2 := (c1.smul hBM).add (line_convex (q0 := q0) (-((M - B1) * a2)) (-((M - B1) * s2)) _ (convex_Icc q0 q1))
    refine c2.congr fun q _ => ?_
    simp only [Pi.add_apply, smul_eq_mul]; ring
  have := max_at_ends hc h hq
  exact absurd (this.trans (max_le e0 e1)) (not_le.2 ex)

end Statement

/-! ## The bends used -/

/-- The log of a sum of exponentials of functions that bend up bends up. -/
lemma log_sum_exp_convex {β : Type*} [Fintype β] [Nonempty β] {s : Set ℝ} {f : β → ℝ → ℝ} (hf : ∀ i, ConvexOn ℝ s (f i)) :
    ConvexOn ℝ s fun q => log (∑ i, exp (f i q)) := by
  obtain ⟨i0⟩ := ‹Nonempty β›
  have pos : ∀ q, 0 < ∑ i, exp (f i q) := fun q => Finset.sum_pos (fun i _ => exp_pos _) ⟨i0, Finset.mem_univ _⟩
  refine ⟨(hf i0).1, fun x hx y hy a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  rw [log_le_iff_le_exp (pos _)]
  set X := log (∑ i, exp (f i x)) with hX
  set Y := log (∑ i, exp (f i y)) with hY
  -- each term, less the two logs, is below a mean of its shares at `x` and at `y`
  have e : ∀ i, exp (f i (a * x + b * y)) ≤ exp (a * X + b * Y) * (a * exp (f i x - X) + b * exp (f i y - Y)) := fun i => by
    have h1 := (hf i).2 hx hy ha hb hab
    simp only [smul_eq_mul] at h1
    have h2 := convexOn_exp.2 (mem_univ (f i x - X)) (mem_univ (f i y - Y)) ha hb hab
    simp only [smul_eq_mul] at h2
    calc exp (f i (a * x + b * y)) ≤ exp ((a * X + b * Y) + (a * (f i x - X) + b * (f i y - Y))) := exp_le_exp.2 (by linarith)
      _ = exp (a * X + b * Y) * exp (a * (f i x - X) + b * (f i y - Y)) := exp_add _ _
      _ ≤ _ := by gcongr
  have s1 : ∑ i, exp (f i x - X) = 1 := by
    simp only [exp_sub, ← Finset.sum_div]; rw [hX, exp_log (pos x), div_self (pos x).ne']
  have s2 : ∑ i, exp (f i y - Y) = 1 := by
    simp only [exp_sub, ← Finset.sum_div]; rw [hY, exp_log (pos y), div_self (pos y).ne']
  calc ∑ i, exp (f i (a * x + b * y)) ≤ ∑ i, exp (a * X + b * Y) * (a * exp (f i x - X) + b * exp (f i y - Y)) := Finset.sum_le_sum fun i _ => e i
    _ = exp (a * X + b * Y) := by rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, s1, s2]; rw [mul_one, mul_one, hab, mul_one]

/-- **The bends used**, 1: the log age `log ((1 - t) h + t s)` of two clocks bends down in the share `t`, wherever the age is above 0. -/
theorem equivalence_age_bends_down {h s t0 t1 : ℝ} (hp : ∀ t ∈ Icc t0 t1, 0 < (1 - t) * h + t * s) :
    ConcaveOn ℝ (Icc t0 t1) fun t => log ((1 - t) * h + t * s) := by
  refine ⟨convex_Icc _ _, fun x hx y hy a b ha hb hab => ?_⟩
  have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (hp x hx)) (mem_Ioi.2 (hp y hy)) ha hb hab
  simp only [smul_eq_mul] at h1 ⊢
  have e : a * ((1 - x) * h + x * s) + b * ((1 - y) * h + y * s) = (1 - (a * x + b * y)) * h + (a * x + b * y) * s := by
    have : b = 1 - a := by linarith
    subst this; ring
  rwa [e] at h1

/-- **The bends used**, 2: `log (h + k s)` bends up in `log k`. -/
theorem equivalence_age_bends_up {h s : ℝ} (hh : 0 < h) (hs : 0 < s) : ConvexOn ℝ univ fun l => log (h + exp l * s) := by
  have := log_sum_exp_convex (β := Bool) (s := univ) (f := fun i l => if i then log h else log s + l) (fun i => by
    cases i
    · refine ((convexOn_id (𝕜 := ℝ) (convex_univ (E := ℝ))).add_const (log s)).congr fun l _ => ?_
      simp [add_comm]
    · simpa using convexOn_const (log h) convex_univ)
  refine this.congr fun l _ => ?_
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  rw [exp_add, exp_log hh, exp_log hs, mul_comm s]

/-- **The bends used**, 4: with `θ` held, the log of the effective age `Σ g (1 + (g / θ)^p / (p + 1))` of a power rate bends up in the power `p`. -/
theorem power_age_bends_up {β : Type*} [Fintype β] [Nonempty β] {g : β → ℝ} (hg : ∀ j, 0 < g j) {th : ℝ} (ht : 0 < th) :
    ConvexOn ℝ (Ici 0) fun p => log (∑ j, g j * (1 + (g j / th) ^ p / (p + 1))) := by
  have := log_sum_exp_convex (β := β × Bool) (s := Ici 0)
    (f := fun i p => if i.2 then log (g i.1) else log (g i.1) + (p * log (g i.1 / th) - log (p + 1))) (fun i => by
      obtain ⟨j, b⟩ := i
      cases b
      · simp only [Bool.false_eq_true, ite_false]
        have h1 : ConvexOn ℝ (Ici 0) fun p : ℝ => p * log (g j / th) := by
          refine ⟨convex_Ici 0, fun x _ y _ a b _ _ _ => le_of_eq ?_⟩
          simp only [smul_eq_mul]; ring
        have h2 : ConvexOn ℝ (Ici 0) fun p : ℝ => -log (p + 1) := by
          refine ⟨convex_Ici 0, fun x (hx : 0 ≤ x) y (hy : 0 ≤ y) a b ha hb hab => ?_⟩
          have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (by linarith : 0 < x + 1)) (mem_Ioi.2 (by linarith : 0 < y + 1)) ha hb hab
          simp only [smul_eq_mul] at this ⊢
          rw [show a * (x + 1) + b * (y + 1) = a * x + b * y + 1 by linear_combination hab] at this
          linarith
        exact ((h1.add h2).add_const (log (g j))).congr fun p _ => by simp only [Pi.add_apply]; ring
      · simpa using convexOn_const (log (g j)) (convex_Ici (0 : ℝ)))
  refine this.congr fun p (hp : 0 ≤ p) => congrArg log ?_
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h1 : 0 < g j / th := div_pos (hg j) ht
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  rw [exp_add, exp_sub, exp_log (hg j), exp_log (by linarith), rpow_def_of_pos h1, mul_comm (log _)]; ring

end Surpyval.EquivalenceRange

#print axioms Surpyval.EquivalenceRange.equivalence_range
#print axioms Surpyval.EquivalenceRange.equivalence_range_exponential
#print axioms Surpyval.EquivalenceRange.equivalence_range_of_convex
#print axioms Surpyval.EquivalenceRange.equivalence_range_pair
#print axioms Surpyval.EquivalenceRange.equivalence_age_bends_down
#print axioms Surpyval.EquivalenceRange.equivalence_age_bends_up
#print axioms Surpyval.EquivalenceRange.power_age_bends_up
