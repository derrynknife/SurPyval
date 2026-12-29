import SurpyvalProofs.RepairPfaffAges
import SurpyvalProofs.RepairSard

/-!
# Recurrent events with a gamma frailty: the likelihood of the counts in a Pfaffian chain

The first half of the proof of Theorem 27 of `recurrent_frailty.rst`: the chain `e ^ x`, `e ^ y`, `1 / (1 + T X Y)`,
`log (1 + T X Y)`, the slopes of the likelihood in it, and the ceiling on the strict peaks in the plane.

`KhovanskiiNumber` is Khovanskii's theorem with its number (A. G. Khovanskii, *Fewnomials*, 1991), as the page quotes it.
**It is not proven here**: it is a proposition, and what rests on it has it as a hypothesis.
-/

open Finset Real
open Surpyval.RepairPfaff Surpyval.RepairPfaffAges Surpyval.RepairSard

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyChain

/-- **Khovanskii's theorem** with its number, in the plane: two polynomials of the degrees `β₁` and `β₂` in a Pfaffian
chain of the length `r` and the degree `α` have at most `2 ^ (r (r - 1) / 2) β₁ β₂ (2 α + β₁ + β₂ - 1) ^ r` common zeros
at which their Jacobian is not 0. Quoted, not proven. -/
def KhovanskiiNumber : Prop :=
  ∀ α β₁ β₂ : ℕ, 1 ≤ α → 1 ≤ β₁ → 1 ≤ β₂ → ∀ L : List (ℝ × ℝ → ℝ), Chain α L →
    ∀ g₁ g₂, PolyIn L β₁ g₁ → PolyIn L β₂ g₂ → ∀ Z : Finset (ℝ × ℝ),
    (∀ z ∈ Z, g₁ z = 0 ∧ g₂ z = 0 ∧ ∃ a₁ b₁ a₂ b₂ : ℝ, HasFDerivAt g₁ (lin a₁ b₁) z ∧ HasFDerivAt g₂ (lin a₂ b₂) z ∧
      a₁ * b₂ - a₂ * b₁ ≠ 0) →
    #Z ≤ 2 ^ (L.length * (L.length - 1) / 2) * (β₁ * β₂) * (2 * α + β₁ + β₂ - 1) ^ L.length

/-! ## The chain -/

/-- `r = 1 / (1 + T X Y)`, ... -/
noncomputable def rE (t : ℝ) (z : ℝ × ℝ) : ℝ := (1 + t * (qE z * bE z))⁻¹
/-- ... and `f = log (1 + T X Y)`. -/
noncomputable def fE (t : ℝ) (z : ℝ × ℝ) : ℝ := log (1 + t * (qE z * bE z))

/-- The chain of the page, the last function first. -/
noncomputable def countChain : List ℝ → List (ℝ × ℝ → ℝ)
  | [] => [bE, qE]
  | t :: l => fE t :: rE t :: countChain l

lemma countChain_length (l : List ℝ) : (countChain l).length = 2 * l.length + 2 := by
  induction l with
  | nil => rfl
  | cons t l ih => simp only [countChain, List.length_cons, ih]; ring

lemma countChain_mem (l : List ℝ) : qE ∈ countChain l ∧ bE ∈ countChain l ∧ ∀ t ∈ l, fE t ∈ countChain l ∧ rE t ∈ countChain l := by
  induction l with
  | nil => simp [countChain]
  | cons t l ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    refine ⟨by simp [countChain, h1], by simp [countChain, h2], fun s hs => ?_⟩
    rcases List.mem_cons.1 hs with rfl | hs
    · simp [countChain]
    · obtain ⟨a, b⟩ := h3 s hs
      simp [countChain, a, b]

lemma base_pos {t : ℝ} (ht : 0 < t) (z : ℝ × ℝ) : 0 < 1 + t * (qE z * bE z) := by
  have h1 : 0 < qE z := exp_pos _
  have h2 : 0 < bE z := exp_pos _
  positivity

lemma slopes_base (t : ℝ) : Slopes (fun z => 1 + t * (qE z * bE z)) (fun z => t * (qE z * bE z)) fun z => t * (qE z * bE z) :=
  ((slopes_const 1).add ((slopes_const t).mul (slopes_qE.mul slopes_bE))).of_eq (fun _ => rfl) (fun _ => by ring) fun _ => by ring

lemma slopes_rE {t : ℝ} (ht : 0 < t) : Slopes (rE t) (fun z => -(t * (qE z * bE z * rE t z ^ 2))) fun z => -(t * (qE z * bE z * rE t z ^ 2)) :=
  ((slopes_base t).comp (φ := fun y => y⁻¹) (φ' := fun y => -(y ^ 2)⁻¹) fun z => hasDerivAt_inv (base_pos ht z).ne').of_eq (fun _ => rfl)
    (fun z => by rw [rE, inv_pow]; ring) fun z => by rw [rE, inv_pow]; ring

lemma slopes_fE {t : ℝ} (ht : 0 < t) : Slopes (fE t) (fun z => t * (qE z * bE z * rE t z)) fun z => t * (qE z * bE z * rE t z) :=
  ((slopes_base t).comp (φ := log) (φ' := fun y => y⁻¹) fun z => hasDerivAt_log (base_pos ht z).ne').of_eq (fun _ => rfl)
    (fun z => by rw [rE]; ring) fun z => by rw [rE]; ring

/-- "The chain" of the page: Pfaffian, of the degree 4. -/
lemma countChain_chain (l : List ℝ) (hl : ∀ t ∈ l, 0 < t) : Chain 4 (countChain l) := by
  induction l with
  | nil =>
    exact ⟨⟨_, _, slopes_bE, (polyIn_const 0).mono (Nat.zero_le _), (polyIn_mem (by simp)).mono (by omega)⟩,
      ⟨_, _, slopes_qE, (polyIn_mem (by simp)).mono (by omega), (polyIn_const 0).mono (Nat.zero_le _)⟩, trivial⟩
  | cons t l ih =>
    have ht := hl t List.mem_cons_self
    obtain ⟨mq, mb, -⟩ := countChain_mem l
    have p1 : PolyIn (fE t :: rE t :: countChain l) 4 fun z => t * (qE z * bE z * rE t z) :=
      ((((polyIn_mem (by simp [mq])).mul (polyIn_mem (by simp [mb]))).mul (polyIn_mem (by simp))).const_mul t).mono (by omega)
    have p2 : PolyIn (rE t :: countChain l) 4 fun z => -(t * (qE z * bE z * rE t z ^ 2)) :=
      ((((polyIn_mem (by simp [mq])).mul (polyIn_mem (by simp [mb]))).mul ((polyIn_mem (by simp)).pow 2)).const_mul t).neg.mono (by omega)
    exact ⟨⟨_, _, slopes_fE ht, p1, p1⟩, ⟨_, _, slopes_rE ht, p2, p2⟩, ih fun s hs => hl s (List.mem_cons_of_mem _ hs)⟩

/-! ## The likelihood and its slopes -/

variable {γ : Type*} [Fintype γ] (n : γ → ℕ) (T : γ → ℝ)

/-- The log-likelihood of the counts over the log level and the log variance. -/
noncomputable def plane (z : ℝ × ℝ) : ℝ :=
  ∑ g, (n g * z.1 + (∑ k ∈ range (n g), log (1 + k * bE z) + -1 * ((n g + (bE z)⁻¹) * fE (T g) z)))

/-- Its slope in the log level, ... -/
noncomputable def slopeX (z : ℝ × ℝ) : ℝ := ∑ g, (n g + -1 * ((1 + n g * bE z) * (T g * (qE z * rE (T g) z))))

/-- ... and in the log variance, times the variance. -/
noncomputable def slopeY (z : ℝ × ℝ) : ℝ :=
  ∑ g, (∑ k ∈ range (n g), k * (bE z ^ 2 * (1 + k * bE z)⁻¹) + (fE (T g) z + -1 * ((1 + n g * bE z) * (T g * (qE z * bE z * rE (T g) z)))))

variable {n T}

lemma one_add_pos (k : ℕ) (z : ℝ × ℝ) : 0 < 1 + (k : ℝ) * bE z := by
  have h2 : 0 < bE z := exp_pos _
  positivity

/-- "The slopes" of the page. -/
lemma slopes_plane (hT : ∀ g, 0 < T g) : Slopes (plane n T) (slopeX n T) fun z => slopeY n T z * (bE z)⁻¹ := by
  have hb : ∀ z, bE z ≠ 0 := fun z => (exp_pos _).ne'
  have h1 := fun k : ℕ => ((slopes_const 1).add ((slopes_const (k : ℝ)).mul slopes_bE)).comp (φ := log) (φ' := fun y => y⁻¹)
    fun z => hasDerivAt_log (one_add_pos k z).ne'
  have h2 := slopes_bE.comp (φ := fun y => y⁻¹) (φ' := fun y => -(y ^ 2)⁻¹) fun z => hasDerivAt_inv (hb z)
  have h3 := fun g => ((slopes_const (n g : ℝ)).mul slopes_fst).add ((Slopes.sum (range (n g)) fun k _ => h1 k).add
    ((slopes_const (-1)).mul (((slopes_const (n g : ℝ)).add h2).mul (slopes_fE (hT g)))))
  refine (Slopes.sum univ fun g _ => h3 g).of_eq (fun _ => rfl) (fun z => ?_) fun z => ?_
  · refine sum_congr rfl fun g _ => ?_
    have := hb z
    simp only [mul_zero, zero_mul, add_zero, zero_add, sum_const_zero, mul_one]
    field_simp
    ring
  · rw [slopeY, sum_mul]
    refine sum_congr rfl fun g _ => ?_
    have := hb z
    simp only [mul_zero, zero_mul, add_zero, zero_add]
    rw [add_mul, sum_mul]
    congr 1
    · refine sum_congr rfl fun k _ => ?_
      field_simp
    · field_simp
      ring

/-! ## The degrees -/

/-- `Δ` of the page, for at most `N + 1` events in a cluster (its factor at `k = 0` is 1). -/
noncomputable def clear (N : ℕ) (z : ℝ × ℝ) : ℝ := ∏ k ∈ range N, (1 + ((k + 1 : ℕ) : ℝ) * bE z)

lemma clear_pos (N : ℕ) (z : ℝ × ℝ) : 0 < clear N z := prod_pos fun k _ => one_add_pos (k + 1) z

section degrees
variable {L : List (ℝ × ℝ → ℝ)} (mq : qE ∈ L) (mb : bE ∈ L)

lemma _root_.Surpyval.RepairPfaff.PolyIn.of_eq {D : ℕ} {h k : ℝ × ℝ → ℝ} (hh : PolyIn L D h) (e : ∀ z, k z = h z) : PolyIn L D k := by
  rw [funext e]; exact hh

include mb

lemma polyIn_factor (k : ℕ) : PolyIn L 1 fun z => 1 + (k : ℝ) * bE z :=
  ((polyIn_const 1).mono (Nat.zero_le _)).add ((polyIn_mem mb).const_mul _)

lemma polyIn_factors (s : Finset ℕ) : PolyIn L #s fun z => ∏ k ∈ s, (1 + ((k + 1 : ℕ) : ℝ) * bE z) := by
  induction s using Finset.induction_on with
  | empty => simpa using polyIn_const (L := L) 1
  | insert i s hi ih =>
    simp only [prod_insert hi, card_insert_of_notMem hi]
    exact ((polyIn_factor mb (i + 1)).mul ih).mono (by omega)

lemma polyIn_clear (N : ℕ) : PolyIn L N (clear N) := by
  have := polyIn_factors mb (range N); rw [card_range] at this; exact this

lemma polyIn_part {N k : ℕ} (hk : k < N + 1) : PolyIn L (N + 4) fun z => clear N z * (k * (bE z ^ 2 * (1 + k * bE z)⁻¹)) := by
  rcases k with _ | k
  · simpa using (polyIn_const (L := L) 0).mono (Nat.zero_le (N + 4))
  have hk' : k ∈ range N := mem_range.2 (by omega)
  have h1 := polyIn_factors mb ((range N).erase k)
  rw [card_erase_of_mem hk', card_range] at h1
  have h2 := ((h1.mul ((polyIn_mem mb).pow 2)).const_mul ((k + 1 : ℕ) : ℝ)).mono (show N - 1 + 2 * 1 ≤ N + 4 by omega)
  refine h2.of_eq fun z => ?_
  have h3 := (one_add_pos (k + 1) z).ne'
  rw [clear, ← mul_prod_erase _ _ hk']
  field_simp

include mq

lemma polyIn_slopeX (hL : ∀ g, rE (T g) ∈ L) : PolyIn L 3 (slopeX n T) :=
  PolyIn.sum _ fun g _ => ((polyIn_const _).mono (Nat.zero_le _)).add
    (((polyIn_factor mb (n g)).mul (((polyIn_mem mq).mul (polyIn_mem (hL g))).const_mul (T g))).const_mul (-1))

lemma polyIn_slopeY {N : ℕ} (hn : ∀ g, n g ≤ N + 1) (hL : ∀ g, fE (T g) ∈ L ∧ rE (T g) ∈ L) :
    PolyIn L (N + 4) fun z => clear N z * slopeY n T z := by
  simp only [slopeY, mul_sum, mul_add]
  refine PolyIn.sum _ fun g _ => (PolyIn.sum _ fun k hk => polyIn_part mb ?_).add ?_
  · exact (mem_range.1 hk).trans_le (hn g)
  have h1 := (polyIn_clear mb N).mul ((((polyIn_mem (hL g).1).mono (show 1 ≤ 4 by omega))).add
    (((polyIn_factor mb (n g)).mul ((((polyIn_mem mq).mul (polyIn_mem mb)).mul (polyIn_mem (hL g).2)).const_mul (T g))).const_mul (-1)))
  exact h1.of_eq fun z => by ring

end degrees

/-! ## The ceiling in the plane -/

/-- The number of the page, less 1. -/
def ceiling (G n : ℕ) : ℕ := 3 * (n + 3) * (n + 13) ^ (2 * G + 2) * 2 ^ ((G + 1) * (2 * G + 1))

/-- Given Khovanskii's theorem, the likelihood over the log level and the log variance has at most this many strict peaks. -/
theorem strict_peaks_in_the_plane (hK : KhovanskiiNumber) (hT : ∀ g, 0 < T g) {N : ℕ} (hn : ∀ g, n g ≤ N + 1) (Z : Finset (ℝ × ℝ))
    (hZ : ∀ z ∈ Z, StrictPeak (plane n T) z) : #Z ≤ ceiling #(univ.image T) (N + 1) := by
  classical
  obtain ⟨l, hl⟩ : ∃ l, l = (univ.image T).toList := ⟨_, rfl⟩
  obtain ⟨L, hLd⟩ : ∃ L, L = countChain l := ⟨_, rfl⟩
  have hlen : L.length = 2 * #(univ.image T) + 2 := by rw [hLd, countChain_length, hl, length_toList]
  have hmem : ∀ g, T g ∈ l := fun g => by simp [hl]
  have hchain : Chain 4 L := hLd ▸ countChain_chain l fun t ht => by
    simp only [hl, mem_toList, mem_image, mem_univ, true_and] at ht
    obtain ⟨g, rfl⟩ := ht; exact hT g
  obtain ⟨mq, mb, mt⟩ := countChain_mem l
  rw [← hLd] at mq mb mt
  have p1 : PolyIn L 3 (slopeX n T) := polyIn_slopeX mq mb fun g => (mt _ (hmem g)).2
  have p2 := polyIn_slopeY mq mb hn fun g => mt _ (hmem g)
  have pD : PolyIn L (N + 1) fun z => bE z * clear N z := ((polyIn_mem mb).mul (polyIn_clear mb N)).mono (by omega)
  obtain ⟨a1, b1, s1⟩ := polyIn_slopes hchain p1
  obtain ⟨a2, b2, s2⟩ := polyIn_slopes hchain p2
  obtain ⟨aD, bD, sD⟩ := polyIn_slopes hchain pD
  have hD : ∀ z, bE z * clear N z ≠ 0 := fun z => mul_ne_zero (exp_pos _).ne' (clear_pos N z).ne'
  have s3 := s2.mul (sD.comp (φ := fun y => y⁻¹) (φ' := fun y => -(y ^ 2)⁻¹) fun z => hasDerivAt_inv (hD z))
  have e3 : ∀ z, slopeY n T z * (bE z)⁻¹ = clear N z * slopeY n T z * (bE z * clear N z)⁻¹ := fun z => by
    have := (clear_pos N z).ne'
    have : bE z ≠ 0 := (exp_pos _).ne'
    field_simp
  obtain ⟨c₁, c₂, W, hW, hw⟩ := peaks_to_solutions (P := plane n T) (slopes_plane hT) s1 (s3.of_eq e3 (fun _ => rfl) fun _ => rfl) Z hZ
  rw [← hW]
  have key := hK 4 3 (N + 4) (by omega) (by omega) (by omega) L hchain (fun z => slopeX n T z + c₁)
    (fun z => clear N z * slopeY n T z + c₂ * (bE z * clear N z)) (p1.add ((polyIn_const c₁).mono (by omega)))
    (p2.add ((pD.const_mul c₂).mono (by omega))) W fun w hwW => ?_
  · refine key.trans (le_of_eq ?_)
    rw [hlen, ceiling, show (2 * #(univ.image T) + 2) * (2 * #(univ.image T) + 2 - 1) / 2 = (#(univ.image T) + 1) * (2 * #(univ.image T) + 1) by
      rw [show 2 * #(univ.image T) + 2 - 1 = 2 * #(univ.image T) + 1 by omega,
        show (2 * #(univ.image T) + 2) * (2 * #(univ.image T) + 1) = 2 * ((#(univ.image T) + 1) * (2 * #(univ.image T) + 1)) by ring]
      exact Nat.mul_div_cancel_left _ two_pos, show 2 * 4 + 3 + (N + 4) - 1 = N + 1 + 13 by omega]
    ring
  · obtain ⟨z1, z2, hdet⟩ := hw w hwW
    have hDw := hD w
    have e2 : clear N w * slopeY n T w = -c₂ * (bE w * clear N w) := by
      rw [e3] at z2
      have h5 : clear N w * slopeY n T w * (bE w * clear N w)⁻¹ = -c₂ := by linarith
      rw [← h5, mul_assoc, inv_mul_cancel₀ hDw, mul_one]
    refine ⟨z1, by rw [e2]; ring, _, _, _, _, (s1.add (slopes_const c₁)) w, (s2.add ((slopes_const c₂).mul sD)) w, fun h0 => hdet ?_⟩
    simp only [zero_mul, zero_add, add_zero] at h0
    rw [e2]
    generalize bE w * clear N w = D at hDw
    have h6 : a1 w * (b2 w * D⁻¹ + -c₂ * D * (-(D ^ 2)⁻¹ * bD w)) - (a2 w * D⁻¹ + -c₂ * D * (-(D ^ 2)⁻¹ * aD w)) * b1 w =
        D⁻¹ * (a1 w * (b2 w + c₂ * bD w) - (a2 w + c₂ * aD w) * b1 w) := by
      field_simp
    rw [h6, h0, mul_zero]

end Surpyval.RecurrentFrailtyChain

#print axioms Surpyval.RecurrentFrailtyChain.strict_peaks_in_the_plane
