import SurpyvalProofs.RepairPfaff
import SurpyvalProofs.RepairSard
import SurpyvalProofs.RepairTwoPeaks

/-!
# Imperfect repair: the chain of the ages, and the slopes in it (`docs/proofs/repair.rst`, Theorem 19, "The chain" and "The slopes")

With `q = e ^ s` and `b = e ^ t`, the chain is `q`, `b`, and for each age `y`, a polynomial in `q`, then `1 / y`, `log y` and `y ^ b`.
-/

open Finset Real

namespace Surpyval.RepairPfaffAges

open RepairPfaff

/-! ## Slopes -/

variable {h k a b c d : ℝ × ℝ → ℝ} {L : List (ℝ × ℝ → ℝ)} {D E α : ℕ}

lemma _root_.Surpyval.RepairPfaff.Slopes.of_eq {h' a' b' : ℝ × ℝ → ℝ} (hh : Slopes h a b) (e : ∀ x, h' x = h x) (ea : ∀ x, a' x = a x) (eb : ∀ x, b' x = b x) : Slopes h' a' b' := by
  rw [funext e, funext ea, funext eb]; exact hh

lemma slopes_const (r : ℝ) : Slopes (fun _ => r) (fun _ => 0) (fun _ => 0) := fun x => by simpa using hasFDerivAt_const r x

lemma slopes_fst : Slopes (fun x => x.1) (fun _ => 1) (fun _ => 0) := fun x => by simpa using hasFDerivAt_fst (𝕜 := ℝ) (p := x)

lemma slopes_snd : Slopes (fun x => x.2) (fun _ => 0) (fun _ => 1) := fun x => by simpa using hasFDerivAt_snd (𝕜 := ℝ) (p := x)

lemma _root_.Surpyval.RepairPfaff.Slopes.add (hh : Slopes h a b) (hk : Slopes k c d) : Slopes (fun x => h x + k x) (fun x => a x + c x) fun x => b x + d x := fun x => by
  refine ((hh x).fun_add (hk x)).congr_fderiv ?_; module

lemma _root_.Surpyval.RepairPfaff.Slopes.mul (hh : Slopes h a b) (hk : Slopes k c d) :
    Slopes (fun x => h x * k x) (fun x => a x * k x + h x * c x) fun x => b x * k x + h x * d x := fun x => by
  refine ((hh x).fun_mul (hk x)).congr_fderiv ?_; module

lemma _root_.Surpyval.RepairPfaff.Slopes.sum {ι : Type*} (s : Finset ι) {h a b : ι → ℝ × ℝ → ℝ} (hh : ∀ i ∈ s, Slopes (h i) (a i) (b i)) :
    Slopes (fun x => ∑ i ∈ s, h i x) (fun x => ∑ i ∈ s, a i x) fun x => ∑ i ∈ s, b i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using slopes_const 0
  | insert i s hi ih =>
    simp only [sum_insert hi]
    exact (hh i (mem_insert_self i s)).add (ih fun j hj => hh j (mem_insert_of_mem hj))

/-- The chain rule, for a function of one number. -/
lemma _root_.Surpyval.RepairPfaff.Slopes.comp {φ φ' : ℝ → ℝ} (hh : Slopes h a b) (hφ : ∀ x, HasDerivAt φ (φ' (h x)) (h x)) :
    Slopes (fun x => φ (h x)) (fun x => φ' (h x) * a x) fun x => φ' (h x) * b x := fun x => by
  refine ((hφ x).comp_hasFDerivAt x (hh x)).congr_fderiv ?_; module

/-- What is a polynomial in a chain has slopes. -/
lemma polyIn_slopes : ∀ {L : List (ℝ × ℝ → ℝ)}, Chain α L → PolyIn L D h → ∃ a b, Slopes h a b := by
  intro L hL hP
  obtain ⟨P, -, hP⟩ := hP
  have mem : ∀ {L : List (ℝ × ℝ → ℝ)}, Chain α L → ∀ f ∈ L, ∃ a b, Slopes f a b := by
    intro L
    induction L with
    | nil => intro _ f hf; simp at hf
    | cons g L ih =>
      rintro ⟨⟨a, b, h1, -, -⟩, h2⟩ f hf
      rcases List.mem_cons.1 hf with rfl | hf
      · exact ⟨a, b, h1⟩
      · exact ih h2 f hf
  rw [funext hP]
  clear hP
  induction P using MvPolynomial.induction_on with
  | C r => exact ⟨_, _, by simpa using slopes_const r⟩
  | add p q hp hq =>
    obtain ⟨a, b, h1⟩ := hp; obtain ⟨c, d, h2⟩ := hq
    exact ⟨_, _, (h1.add h2).of_eq (fun x => by rw [map_add]) (fun _ => rfl) fun _ => rfl⟩
  | mul_X p i hp =>
    obtain ⟨a, b, h1⟩ := hp
    obtain ⟨c, d, h2⟩ : ∃ c d, Slopes (fun x => val L x i) c d := by
      rcases i with i | i
      · fin_cases i
        · exact ⟨_, _, slopes_fst⟩
        · exact ⟨_, _, slopes_snd⟩
      · exact mem hL (L.get i) (List.get_mem L i)
    exact ⟨_, _, (h1.mul h2).of_eq (fun x => by rw [map_mul, MvPolynomial.eval_X]) (fun _ => rfl) fun _ => rfl⟩

/-! ## The chain -/

/-- `q`, ... -/
noncomputable def qE (x : ℝ × ℝ) : ℝ := exp x.1
/-- ... `b`, ... -/
noncomputable def bE (x : ℝ × ℝ) : ℝ := exp x.2
/-- ... and an age: a polynomial in `q`; ... -/
noncomputable def age (Y : Polynomial ℝ) (x : ℝ × ℝ) : ℝ := Y.eval (qE x)
/-- ... one over it, ... -/
noncomputable def ageInv (Y : Polynomial ℝ) (x : ℝ × ℝ) : ℝ := (age Y x)⁻¹
/-- ... its log, ... -/
noncomputable def ageLog (Y : Polynomial ℝ) (x : ℝ × ℝ) : ℝ := log (age Y x)
/-- ... and its power. -/
noncomputable def agePow (Y : Polynomial ℝ) (x : ℝ × ℝ) : ℝ := age Y x ^ bE x

/-- The chain, the last function first. -/
noncomputable def agesChain : List (Polynomial ℝ) → List (ℝ × ℝ → ℝ)
  | [] => [bE, qE]
  | Y :: Ys => agePow Y :: ageLog Y :: ageInv Y :: agesChain Ys

lemma agesChain_length (Ys : List (Polynomial ℝ)) : (agesChain Ys).length = 3 * Ys.length + 2 := by
  induction Ys with
  | nil => rfl
  | cons Y Ys ih => simp only [agesChain, List.length_cons, ih]; ring

lemma agesChain_mem (Ys : List (Polynomial ℝ)) : qE ∈ agesChain Ys ∧ bE ∈ agesChain Ys ∧
    ∀ Y ∈ Ys, agePow Y ∈ agesChain Ys ∧ ageLog Y ∈ agesChain Ys ∧ ageInv Y ∈ agesChain Ys := by
  induction Ys with
  | nil => simp [agesChain]
  | cons Y Ys ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    refine ⟨by simp [agesChain, h1], by simp [agesChain, h2], fun Z hZ => ?_⟩
    rcases List.mem_cons.1 hZ with rfl | hZ
    · simp [agesChain]
    · obtain ⟨a, b, c⟩ := h3 Z hZ
      simp [agesChain, a, b, c]

lemma slopes_qE : Slopes qE qE fun _ => 0 := (slopes_fst.comp (φ := exp) (φ' := exp) fun _ => hasDerivAt_exp _).of_eq (fun _ => rfl)
  (fun _ => (mul_one _).symm) fun _ => (mul_zero _).symm

lemma slopes_bE : Slopes bE (fun _ => 0) bE := (slopes_snd.comp (φ := exp) (φ' := exp) fun _ => hasDerivAt_exp _).of_eq (fun _ => rfl)
  (fun _ => (mul_zero _).symm) fun _ => (mul_one _).symm

/-- The slope of an age in `s`. -/
noncomputable def ageSlope (Y : Polynomial ℝ) (x : ℝ × ℝ) : ℝ := qE x * age (Polynomial.derivative Y) x

lemma slopes_age (Y : Polynomial ℝ) : Slopes (age Y) (ageSlope Y) fun _ => 0 :=
  (slopes_qE.comp (φ := fun q => Y.eval q) (φ' := fun q => (Polynomial.derivative Y).eval q) fun _ => Y.hasDerivAt _).of_eq (fun _ => rfl)
    (fun _ => mul_comm _ _) fun _ => (mul_zero _).symm

section Age

variable {Y : Polynomial ℝ} (hY : ∀ x, 0 < age Y x)
include hY

lemma slopes_ageInv : Slopes (ageInv Y) (fun x => -(ageSlope Y x * ageInv Y x ^ 2)) fun _ => 0 :=
  ((slopes_age Y).comp (φ := fun y => y⁻¹) (φ' := fun y => -(y ^ 2)⁻¹) fun x => hasDerivAt_inv (hY x).ne').of_eq (fun _ => rfl)
    (fun x => by rw [ageInv, inv_pow]; ring) fun _ => (mul_zero _).symm

lemma slopes_ageLog : Slopes (ageLog Y) (fun x => ageSlope Y x * ageInv Y x) fun _ => 0 :=
  ((slopes_age Y).comp (φ := log) (φ' := fun y => y⁻¹) fun x => hasDerivAt_log (hY x).ne').of_eq (fun _ => rfl)
    (fun _ => mul_comm _ _) fun _ => (mul_zero _).symm

lemma slopes_agePow : Slopes (agePow Y) (fun x => bE x * (ageSlope Y x * ageInv Y x) * agePow Y x) fun x => bE x * ageLog Y x * agePow Y x := by
  have e : ∀ x, agePow Y x = exp (ageLog Y x * bE x) := fun x => rpow_def_of_pos (hY x) _
  refine (((slopes_ageLog hY).mul slopes_bE).comp (φ := exp) (φ' := exp) fun _ => hasDerivAt_exp _).of_eq e (fun x => ?_) fun x => ?_
  · rw [e]; ring
  · rw [e]; ring

end Age

lemma polyIn_ageSlope {Y : Polynomial ℝ} {n : ℕ} (hq : qE ∈ L) (hn : Y.natDegree ≤ n) : PolyIn L (n + 1) (ageSlope Y) := by
  have h1 := (polyIn_mem hq).comp_polynomial (Polynomial.derivative Y)
  exact ((polyIn_mem hq).mul (h1.mono ((Polynomial.natDegree_derivative_le Y).trans (by omega : Y.natDegree - 1 ≤ n)))).mono (by omega)

/-- **Theorem 19** of repair.rst, "The chain": a Pfaffian chain of the degree `n + 4`, for ages of the degree `n` at most that are above 0. -/
theorem agesChain_chain {n : ℕ} (Ys : List (Polynomial ℝ)) (hn : ∀ Y ∈ Ys, Y.natDegree ≤ n) (hpos : ∀ Y ∈ Ys, ∀ x, 0 < age Y x) :
    Chain (n + 4) (agesChain Ys) := by
  induction Ys with
  | nil =>
    refine ⟨⟨_, _, slopes_bE, (polyIn_const 0).mono (Nat.zero_le _), (polyIn_mem (by simp)).mono (by omega)⟩,
      ⟨_, _, slopes_qE, (polyIn_mem (by simp)).mono (by omega), (polyIn_const 0).mono (Nat.zero_le _)⟩, trivial⟩
  | cons Y Ys ih =>
    have hY := hpos Y List.mem_cons_self
    have hd := hn Y List.mem_cons_self
    obtain ⟨mq, mb, -⟩ := agesChain_mem Ys
    refine ⟨⟨_, _, slopes_agePow hY, ?_, ?_⟩, ⟨_, _, slopes_ageLog hY, ?_, (polyIn_const 0).mono (Nat.zero_le _)⟩,
      ⟨_, _, slopes_ageInv hY, ?_, (polyIn_const 0).mono (Nat.zero_le _)⟩, ih (fun Z hZ => hn Z (List.mem_cons_of_mem _ hZ))
        fun Z hZ => hpos Z (List.mem_cons_of_mem _ hZ)⟩
    · exact (((polyIn_mem (by simp [mb])).mul ((polyIn_ageSlope (by simp [mq]) hd).mul (polyIn_mem (by simp)))).mul (polyIn_mem (by simp))).mono (by omega)
    · exact (((polyIn_mem (by simp [mb])).mul (polyIn_mem (by simp))).mul (polyIn_mem (by simp))).mono (by omega)
    · exact ((polyIn_ageSlope (by simp [mq]) hd).mul (polyIn_mem (by simp))).mono (by omega)
    · exact ((polyIn_ageSlope (by simp [mq]) hd).mul ((polyIn_mem (by simp)).pow 2)).neg.mono (by omega)

#print axioms agesChain_chain
#print axioms polyIn_slopes

end Surpyval.RepairPfaffAges
