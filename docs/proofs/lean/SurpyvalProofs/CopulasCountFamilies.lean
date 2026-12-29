import SurpyvalProofs.CopulasCount
import SurpyvalProofs.CopulasBounds

/-!
# Theorem 3 of copulas.rst for the Clayton, the Gumbel, the Joe and the Frank

`docs/proofs/copulas.rst`, Theorem 3.
-/

open Set Filter Topology Polynomial

namespace Surpyval.CopulasCount

open CopulasRows CopulasWindows CopulasBounds GeneralZeroCount

variable {L : Type} {J : Set ℝ}

/-- A polynomial whose coefficients and point can be reached. -/
lemma eval_built {p : ℝ → ℝ[X]} (n : ℕ) (hn : ∀ t ∈ J, (p t).natDegree ≤ n)
    (hc : ∀ j, Built (L := L) J fun _ t => (p t).coeff j) {x : L → ℝ → ℝ} (hx : Built J x) :
    Built J fun l t => (p t).eval (x l t) :=
  (Built.sum (Finset.range (n + 1)) fun j _ => (hc j).mul (hx.pow j)).congr fun l t ht =>
    eval_eq_sum_range' (Nat.lt_succ_of_le (hn t ht)) _

section

variable (hJ : J.OrdConnected) (oJ : IsOpen J)

include hJ oJ

lemma coeff_gumbel (k : ℕ) : ∀ j, Built (L := L) J fun _ t => (gumbelPoly t k).coeff j := by
  induction k with
  | zero => exact fun j => (Built.const fun _ => (1 : ℝ[X]).coeff j).congr fun _ _ _ => rfl
  | succ k ih =>
    intro j
    have v := Built.var (L := L) hJ oJ
    rcases j with _ | j
    · exact (((Built.const fun _ => (k : ℝ)).mul v).mul (ih 0)).congr fun _ t _ => by
        simp [gumbelPoly, add_mul]
    · refine (((((Built.const fun _ => (k : ℝ)).mul v).mul (ih (j + 1))).add (ih j)).sub
        ((ih (j + 1)).mul (Built.const fun _ => ((j + 1 : ℕ) : ℝ)))).congr fun _ t _ => ?_
      simp only [gumbelPoly, coeff_sub, add_mul, coeff_add, coeff_C_mul, coeff_X_mul, coeff_derivative]
      push_cast; ring

omit hJ oJ in
lemma coeff_joe {s : ℝ → ℝ} (hs : Built (L := L) J fun _ t => s t) (k : ℕ) :
    ∀ j, Built (L := L) J fun _ t => (joePoly (s t) k).coeff j := by
  induction k with
  | zero => exact fun j => (Built.const fun _ => (X : ℝ[X]).coeff j).congr fun _ _ _ => rfl
  | succ k ih =>
    intro j
    have e : ∀ s : ℝ, joePoly s (k + 1) = X * derivative (joePoly s k) + X * (X * derivative (joePoly s k))
        - C s * (X * joePoly s k) := fun s => by rw [joePoly]; ring
    rcases j with _ | _ | j
    · exact (Built.const fun _ => 0).congr fun _ t _ => by rw [e]; simp
    · refine (((ih 1).mul (Built.const fun _ => 1)).sub (hs.mul (ih 0))).congr fun _ t _ => ?_
      rw [e]
      simp only [coeff_sub, coeff_add, coeff_C_mul, coeff_X_mul, coeff_derivative, zero_add, mul_coeff_zero, coeff_X_zero]
      norm_num
    · refine ((((ih (j + 2)).mul (Built.const fun _ => ((j + 2 : ℕ) : ℝ))).add
        ((ih (j + 1)).mul (Built.const fun _ => ((j + 1 : ℕ) : ℝ)))).sub (hs.mul (ih (j + 1)))).congr fun _ t _ => ?_
      rw [e]
      simp only [coeff_sub, coeff_add, coeff_C_mul, coeff_X_mul, coeff_derivative]
      push_cast; ring

/-- A power of a number that depends on the data. -/
lemma pow_built {c : L → ℝ} (hc : ∀ l, 0 < c l) {x : L → ℝ → ℝ} (hx : Built J x) : Built J fun l t => c l ^ x l t :=
  (Built.const c).rpow hJ oJ hx fun l _ _ => hc l

end

/-- The Clayton. -/
theorem clayton_buildable : Buildable (Ioi 0) clayton where
  good t ht := clayton_good ht
  tau {L} w hw := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (0 : ℝ))
    exact ((pow_built ordConnected_Ioi isOpen_Ioi (fun l => (hw l).1) v.neg).sub (Built.const fun _ => 1)).div v
      fun _ t ht => ne_of_gt ht
  g {L} u hu := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (0 : ℝ))
    exact pow_built ordConnected_Ioi isOpen_Ioi (fun l => (hu l).1) (v.neg.sub (Built.const fun _ => 1))
  D {L} k T hT h0 := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (0 : ℝ))
    have i := (Built.const fun _ => 1).div v fun _ t ht => ne_of_gt ht
    have p : ∀ m : ℕ, Built (L := L) (Ioi 0) fun _ t => ∏ i ∈ Finset.range m, (1 + (i : ℝ) * t) := by
      intro m
      induction m with
      | zero => exact (Built.const fun _ => 1).congr fun _ _ _ => rfl
      | succ m ih =>
        refine (ih.mul ((Built.const fun _ => 1).add ((Built.const fun _ => (m : ℝ)).mul v))).congr fun _ t _ => ?_
        exact Finset.prod_range_succ _ _
    exact (p k).mul (((Built.const fun _ => 1).add (v.mul hT)).rpow ordConnected_Ioi isOpen_Ioi
      (i.neg.sub (Built.const fun _ => (k : ℝ))) fun l t ht => by
        have := mul_pos (mem_Ioi.mp ht) (h0 l t ht); linarith)

/-- The Gumbel. -/
theorem gumbel_buildable : Buildable (Ioi 1) gumbel where
  good t ht := gumbel_good (mem_Ioi.mp ht).le
  tau {L} w hw := by
    classical
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (1 : ℝ))
    refine ((Built.const fun _ => 0).cases (pow_built ordConnected_Ioi isOpen_Ioi
      (c := fun l => if w l = 1 then 1 else -Real.log (w l)) (fun l => ?_) v) fun l => w l = 1).congr fun l t ht => ?_
    · split_ifs with h
      · exact one_pos
      · exact neg_pos.mpr (Real.log_neg (hw l).1 (lt_of_le_of_ne (hw l).2 h))
    · by_cases h : w l = 1
      · have : t ≠ 0 := by have := mem_Ioi.mp ht; linarith
        simp [gumbel, h, Real.zero_rpow this]
      · simp [gumbel, h]
  g {L} u hu := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (1 : ℝ))
    exact (v.mul (pow_built ordConnected_Ioi isOpen_Ioi (fun l => neg_pos.mpr (Real.log_neg (hu l).1 (hu l).2))
      (v.sub (Built.const fun _ => 1)))).mul (Built.const fun l => (u l)⁻¹)
  D {L} k T hT h0 := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (1 : ℝ))
    have t0 : ∀ t ∈ Ioi (1 : ℝ), 0 < t := fun t ht => one_pos.trans ht
    have i := (Built.const fun _ => 1).div v fun _ t ht => (t0 t ht).ne'
    have x := hT.rpow ordConnected_Ioi isOpen_Ioi i h0
    refine (((v.mul hT).pow k).inv fun l t ht => pow_ne_zero k (mul_pos (t0 t ht) (h0 l t ht)).ne').mul
      ((x.neg.exp ordConnected_Ioi isOpen_Ioi).mul (eval_built k (fun t ht => ?_)
        (coeff_gumbel ordConnected_Ioi isOpen_Ioi k) x))
    exact natDegree_le_iff_coeff_eq_zero.mpr fun j hj => (gumbelPoly_coeff (mem_Ioi.mp ht).le k).2.1 j hj

/-- The Joe. -/
theorem joe_buildable : Buildable (Ioi 1) joe where
  good t ht := joe_good (mem_Ioi.mp ht).le
  tau {L} w hw := by
    classical
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (1 : ℝ))
    have c0 : ∀ l, 0 < if w l = 1 then 1 / 2 else 1 - w l := fun l => by
      split_ifs with h
      · norm_num
      · linarith [lt_of_le_of_ne (hw l).2 h]
    have p := pow_built ordConnected_Ioi isOpen_Ioi c0 v
    refine ((Built.const fun _ => 0).cases (((Built.const fun _ => 1).sub p).log ordConnected_Ioi isOpen_Ioi
      fun l t ht => ?_).neg fun l => w l = 1).congr fun l t ht => ?_
    · have t0 : 0 < t := one_pos.trans ht
      have : (if w l = 1 then 1 / 2 else 1 - w l) < 1 := by
        split_ifs
        · norm_num
        · linarith [(hw l).1]
      have := Real.rpow_lt_one (c0 l).le this t0
      linarith
    · by_cases h : w l = 1
      · have : t ≠ 0 := by have := mem_Ioi.mp ht; linarith
        simp [joe, h, Real.zero_rpow this]
      · simp [joe, h]
  g {L} u hu := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (1 : ℝ))
    have c0 : ∀ l, 0 < 1 - u l := fun l => by linarith [(hu l).2]
    exact (v.mul (pow_built ordConnected_Ioi isOpen_Ioi c0 (v.sub (Built.const fun _ => 1)))).div
      ((Built.const fun _ => 1).sub (pow_built ordConnected_Ioi isOpen_Ioi c0 v)) fun l t ht => by
        have := Real.rpow_lt_one (c0 l).le (by linarith [(hu l).1]) (one_pos.trans (mem_Ioi.mp ht)); linarith
  D {L} k T hT h0 := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (1 : ℝ))
    have t0 : ∀ t ∈ Ioi (1 : ℝ), 0 < t := fun t ht => one_pos.trans ht
    have i := fun L : Type => (Built.const (L := L) fun _ => 1).div (Built.var ordConnected_Ioi isOpen_Ioi (J := Ioi (1 : ℝ)))
      fun _ t ht => (t0 t ht).ne'
    have e := hT.neg.exp ordConnected_Ioi isOpen_Ioi
    have q := (Built.const fun _ => 1).sub e
    have q0 : ∀ l, ∀ t ∈ Ioi (1 : ℝ), 0 < 1 - Real.exp (-T l t) := fun l t ht => by
      linarith [exp_below_one (neg_lt_zero.mpr (h0 l t ht))]
    have r := q.rpow ordConnected_Ioi isOpen_Ioi (i L) q0
    rcases k with _ | k
    · exact (Built.const fun _ => 1).sub r
    · exact (r.mul (eval_built (k + 1) (fun t _ => joePoly_degree _ k) (coeff_joe (i L) k)
        (e.div q fun l t ht => (q0 l t ht).ne'))).div v fun _ t ht => (t0 t ht).ne'

/-- The Frank. -/
theorem frank_buildable : Buildable (Ioi 0) frank where
  good t ht := frank_good ht
  tau {L} w hw := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (0 : ℝ))
    have a := (Built.const fun _ => 1).sub ((v.mul (Built.const w)).neg.exp ordConnected_Ioi isOpen_Ioi)
    have b := (Built.const fun _ => 1).sub (v.neg.exp ordConnected_Ioi isOpen_Ioi)
    have b0 : ∀ t ∈ Ioi (0 : ℝ), 0 < 1 - Real.exp (-t) := fun t ht => by
      linarith [exp_below_one (neg_lt_zero.mpr (mem_Ioi.mp ht))]
    have a0 : ∀ l, ∀ t ∈ Ioi (0 : ℝ), 0 < 1 - Real.exp (-(t * w l)) := fun l t ht => by
      linarith [exp_below_one (neg_lt_zero.mpr (mul_pos (mem_Ioi.mp ht) (hw l).1))]
    exact ((a.div b fun _ t ht => (b0 t ht).ne').log ordConnected_Ioi isOpen_Ioi fun l t ht =>
      (div_pos (a0 l t ht) (b0 t ht)).ne').neg
  g {L} u hu := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (0 : ℝ))
    have e := (v.mul (Built.const u)).neg.exp ordConnected_Ioi isOpen_Ioi
    exact (v.mul e).div ((Built.const fun _ => 1).sub e) fun l t ht => by
      linarith [exp_below_one (neg_lt_zero.mpr (mul_pos (mem_Ioi.mp ht) (hu l).1))]
  D {L} k T hT h0 := by
    have v := Built.var (L := L) ordConnected_Ioi isOpen_Ioi (J := Ioi (0 : ℝ))
    have p := ((Built.const fun _ => 1).sub (v.neg.exp ordConnected_Ioi isOpen_Ioi)).mul
      (hT.neg.exp ordConnected_Ioi isOpen_Ioi)
    have q := (Built.const fun _ => 1).sub p
    have q0 : ∀ l, ∀ t ∈ Ioi (0 : ℝ), 0 < 1 - (1 - Real.exp (-t)) * Real.exp (-T l t) := fun l t ht => by
      have a := exp_below_one (neg_lt_zero.mpr (mem_Ioi.mp ht))
      have b := exp_below_one (neg_lt_zero.mpr (h0 l t ht))
      have c := Real.exp_pos (-t)
      have d := Real.exp_pos (-T l t)
      nlinarith
    rcases k with _ | k
    · exact (q.log ordConnected_Ioi isOpen_Ioi fun l t ht => (q0 l t ht).ne').neg.div v fun _ t ht => ne_of_gt ht
    · exact (eval_built (p := fun _ => joePoly 0 k) (k + 1) (fun _ _ => joePoly_degree _ k)
        (fun j => Built.const fun _ => (joePoly 0 k).coeff j) (p.div q fun l t ht => (q0 l t ht).ne')).div v
          fun _ t ht => ne_of_gt ht

/-- The same family off its closed end. -/
lemma Buildable.congr {G H : ℝ → Gen} (h : Buildable J G) (e : ∀ t ∈ J, H t = G t) : Buildable J H where
  good t ht := by rw [e t ht]; exact h.good t ht
  tau {L} w hw := (h.tau w hw).congr fun l t ht => by rw [e t ht]
  g {L} u hu := (h.g u hu).congr fun l t ht => by rw [e t ht]
  D {L} k T hT h0 := (h.D k T hT h0).congr fun l t ht => by rw [e t ht]

/-- **Theorem 3** of copulas.rst, the Clayton. -/
theorem clayton_count (K d : ℕ) : ∃ N : ℕ, ∀ rows, Sized K d rows →
    FewPeaks (Ici 0) (fun t => wLik rows (claytonAll t)) N :=
  family_count clayton_family (clayton_buildable.congr fun t ht => ite_eq_right (ne_of_gt ht)) K d

/-- **Theorem 3** of copulas.rst, the Gumbel. -/
theorem gumbel_count (K d : ℕ) : ∃ N : ℕ, ∀ rows, Sized K d rows →
    FewPeaks (Ici 1) (fun t => wLik rows (gumbel t)) N := family_count gumbel_family gumbel_buildable K d

/-- **Theorem 3** of copulas.rst, the Joe. -/
theorem joe_count (K d : ℕ) : ∃ N : ℕ, ∀ rows, Sized K d rows →
    FewPeaks (Ici 1) (fun t => wLik rows (joe t)) N := family_count joe_family joe_buildable K d

/-- **Theorem 3** of copulas.rst, the Frank with `θ ≥ 0`, of any number of series. -/
theorem frank_count (K d : ℕ) : ∃ N : ℕ, ∀ rows, Sized K d rows →
    FewPeaks (Ici 0) (fun t => wLik rows (frankAll t)) N :=
  family_count frank_family (frank_buildable.congr fun t ht => ite_eq_right (ne_of_gt ht)) K d

end Surpyval.CopulasCount

#print axioms Surpyval.CopulasCount.clayton_count
#print axioms Surpyval.CopulasCount.gumbel_count
#print axioms Surpyval.CopulasCount.joe_count
#print axioms Surpyval.CopulasCount.frank_count
