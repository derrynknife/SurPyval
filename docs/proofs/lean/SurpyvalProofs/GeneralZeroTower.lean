import SurpyvalProofs.GeneralZeroCount
import Mathlib.Algebra.Polynomial.Eval.Degree
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Families of functions built up by exponentials, antiderivatives and reciprocals

`Built J F`: the family `F l` can be reached from numbers that depend on `l` alone by sums, products, reciprocals,
exponentials, logs and antiderivatives. `Built.few`: then one ceiling on the number of zeros holds for every `l`.
-/

open Set Filter Topology

namespace Surpyval.GeneralZeroCount

variable {L : Type*} {J : Set ℝ}

/-- A ring of families that has the derivatives of its members, and for each member a ceiling on the zeros. -/
structure Closed (J : Set ℝ) (A : Subring (L → ℝ → ℝ)) : Prop where
  const : ∀ c : L → ℝ, (fun l _ => c l) ∈ A
  deriv : ∀ F ∈ A, ∃ F' ∈ A, ∀ l, ∀ t ∈ J, HasDerivAt (F l) (F' l t) t
  an : ∀ F ∈ A, ∀ l, AnalyticOnNhd ℝ (F l) J
  few : ∀ F ∈ A, ∃ N, ∀ l, Few J (F l) N

/-- The polynomials in `f` with coefficients in `A`. -/
noncomputable def adj (A : Subring (L → ℝ → ℝ)) (f : L → ℝ → ℝ) : Subring (L → ℝ → ℝ) :=
  (Polynomial.eval₂RingHom A.subtype f).range

lemma le_adj (A : Subring (L → ℝ → ℝ)) (f : L → ℝ → ℝ) : A ≤ adj A f := fun F hF =>
  ⟨Polynomial.C ⟨F, hF⟩, by simp⟩

lemma mem_adj (A : Subring (L → ℝ → ℝ)) (f : L → ℝ → ℝ) : f ∈ adj A f := ⟨Polynomial.X, by simp⟩

/-- A sum of powers of `f`. -/
noncomputable def powers (m : ℕ) (a : ℕ → L → ℝ → ℝ) (f : L → ℝ → ℝ) (l : L) (t : ℝ) : ℝ :=
  ∑ i ∈ Finset.range m, a i l t * f l t ^ i

lemma of_adj {A : Subring (L → ℝ → ℝ)} {f F : L → ℝ → ℝ} (h : F ∈ adj A f) :
    ∃ m a, (∀ i, a i ∈ A) ∧ F = powers m a f := by
  obtain ⟨p, rfl⟩ := h
  refine ⟨p.natDegree + 1, fun i => p.coeff i, fun i => (p.coeff i).2, ?_⟩
  funext l t
  rw [Polynomial.coe_eval₂RingHom, Polynomial.eval₂_eq_sum_range]
  simp [powers, Finset.sum_apply]

lemma to_adj {A : Subring (L → ℝ → ℝ)} {f : L → ℝ → ℝ} {m : ℕ} {a : ℕ → L → ℝ → ℝ} (h : ∀ i, a i ∈ adj A f) :
    powers m a f ∈ adj A f := by
  have : powers m a f = ∑ i ∈ Finset.range m, a i * f ^ i := by
    funext l t; simp [powers, Finset.sum_apply]
  rw [this]
  exact sum_mem fun i _ => mul_mem (h i) (pow_mem (mem_adj A f) i)

/-- The slope of a sum of powers. -/
lemma powers_slope {m : ℕ} {a a' : ℕ → L → ℝ → ℝ} {f f' : L → ℝ → ℝ} {l : L} {t : ℝ}
    (ha : ∀ i, HasDerivAt (a i l) (a' i l t) t) (hf : HasDerivAt (f l) (f' l t) t) :
    HasDerivAt (powers m a f l)
      (∑ i ∈ Finset.range m, (a' i l t * f l t ^ i + a i l t * (i * f l t ^ (i - 1) * f' l t))) t :=
  HasDerivAt.fun_sum fun i _ => (ha i).fun_mul (hf.fun_pow i)

/-- One more function: what has to be shown. -/
theorem Closed.grow {A : Subring (L → ℝ → ℝ)} (hA : Closed J A) {f f' : L → ℝ → ℝ} (af : ∀ l, AnalyticOnNhd ℝ (f l) J)
    (hf' : f' ∈ adj A f) (df : ∀ l, ∀ t ∈ J, HasDerivAt (f l) (f' l t) t)
    (few : ∀ m a, (∀ i, a i ∈ A) → ∃ N, ∀ l, Few J (powers m a f l) N) : Closed J (adj A f) where
  const c := le_adj A f (hA.const c)
  deriv F hF := by
    obtain ⟨m, a, ha, rfl⟩ := of_adj hF
    choose a' ha' da using fun i => hA.deriv (a i) (ha i)
    refine ⟨∑ i ∈ Finset.range m, (a' i * f ^ i + a i * ((fun _ _ => (i : ℝ)) * f ^ (i - 1) * f')), ?_, fun l t ht => ?_⟩
    · refine sum_mem fun i _ => add_mem (mul_mem (le_adj A f (ha' i)) (pow_mem (mem_adj A f) i))
        (mul_mem (le_adj A f (ha i)) (mul_mem (mul_mem (le_adj A f (hA.const fun _ => (i : ℝ))) (pow_mem (mem_adj A f) _)) hf'))
    · refine (powers_slope (fun i => da i l t ht) (df l t ht)).congr_deriv ?_
      simp [Finset.sum_apply]
  an F hF l := by
    obtain ⟨m, a, ha, rfl⟩ := of_adj hF
    exact Finset.analyticOnNhd_fun_sum _ fun i _ => (hA.an _ (ha i) l).mul ((af l).pow i)
  few F hF := by
    obtain ⟨m, a, ha, rfl⟩ := of_adj hF
    exact few m a ha

lemma powers_an {A : Subring (L → ℝ → ℝ)} (hA : Closed J A) {f : L → ℝ → ℝ} (af : ∀ l, AnalyticOnNhd ℝ (f l) J)
    (m : ℕ) {a : ℕ → L → ℝ → ℝ} (ha : ∀ i, a i ∈ A) (l : L) : AnalyticOnNhd ℝ (powers m a f l) J :=
  Finset.analyticOnNhd_fun_sum _ fun i _ => (hA.an _ (ha i) l).mul ((af l).pow i)

/-- An antiderivative of a member. -/
theorem Closed.antiderivative (hJ : J.OrdConnected) (oJ : IsOpen J) {A : Subring (L → ℝ → ℝ)} (hA : Closed J A)
    {f f' : L → ℝ → ℝ} (hf' : f' ∈ A) (df : ∀ l, ∀ t ∈ J, HasDerivAt (f l) (f' l t) t) : Closed J (adj A f) := by
  have af : ∀ l, AnalyticOnNhd ℝ (f l) J := fun l t ht =>
    analytic_of_deriv (by filter_upwards [oJ.mem_nhds ht] with s hs using df l s hs) (hA.an f' hf' l t ht)
  refine hA.grow af (le_adj A f hf') df fun m => ?_
  induction m with
  | zero => exact fun a _ => ⟨0, fun l => Or.inl fun t _ => by simp [powers]⟩
  | succ m ih =>
    intro a ha
    choose a' ha' da using fun i => hA.deriv (a i) (ha i)
    set c := a m with hc
    set c' := a' m with hc'
    obtain ⟨N, hN⟩ := hA.few c (ha m)
    obtain ⟨K, hK⟩ := ih a ha
    let b : ℕ → L → ℝ → ℝ := fun i => c * a' i - c' * a i + (fun _ _ => ((i + 1 : ℕ) : ℝ)) * c * a (i + 1) * f'
    obtain ⟨M, hM⟩ := ih b fun i => add_mem (sub_mem (mul_mem (ha m) (ha' i)) (mul_mem (ha' m) (ha i)))
      (mul_mem (mul_mem (mul_mem (hA.const fun _ => _) (ha m)) (ha _)) hf')
    refine ⟨max K (N + (N + M + 1)), fun l => ?_⟩
    by_cases z : ∀ t ∈ J, c l t = 0
    · -- the first coefficient is not there
      have : ∀ t ∈ J, powers (m + 1) a f l t = powers m a f l t := fun t ht => by
        rw [powers, Finset.sum_range_succ, ← hc, z t ht, zero_mul, add_zero]; rfl
      refine Few.mono ?_ (le_max_left K _)
      refine (hK l).imp (fun k t ht => by rw [this t ht]; exact k t ht) fun k S hS => k S fun t ht => ⟨(hS t ht).1, ?_⟩
      rw [← this t (hS t ht).1]; exact (hS t ht).2
    · refine Few.mono ?_ (le_max_right K _)
      refine rolle_step hJ oJ (fun t ht => powers_slope (fun i => da i l t ht) (df l t ht)) (fun t ht => da m l t ht)
        (powers_an hA af (m + 1) ha l) (hN l) z ?_
      have e : (fun t => a m l t * (∑ i ∈ Finset.range (m + 1), (a' i l t * f l t ^ i
          + a i l t * (i * f l t ^ (i - 1) * f' l t))) - a' m l t * powers (m + 1) a f l t) = powers m b f l := by
        funext t
        have s : ∑ i ∈ Finset.range (m + 1), a i l t * (i * f l t ^ (i - 1) * f' l t)
            = ∑ i ∈ Finset.range m, a (i + 1) l t * (((i + 1 : ℕ) : ℝ) * f l t ^ i * f' l t) := by
          rw [Finset.sum_range_succ']; simp
        rw [Finset.sum_add_distrib, s, Finset.sum_range_succ, powers, Finset.sum_range_succ, powers]
        have : ∀ i, b i l t * f l t ^ i = a m l t * (a' i l t * f l t ^ i) - a' m l t * (a i l t * f l t ^ i)
            + a m l t * (a (i + 1) l t * (((i + 1 : ℕ) : ℝ) * f l t ^ i * f' l t)) := fun i => by
          show (a m l t * a' i l t - a' m l t * a i l t + ((i + 1 : ℕ) : ℝ) * a m l t * a (i + 1) l t * f' l t) * f l t ^ i = _
          ring
        simp only [this]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
        ring
      show Few J (fun t => a m l t * _ - a' m l t * _) M
      rw [e]; exact hM l

/-- The exponential of a member: any function without zeros whose slope is a member times itself. -/
theorem Closed.exponential (hJ : J.OrdConnected) (oJ : IsOpen J) {A : Subring (L → ℝ → ℝ)} (hA : Closed J A)
    {f h : L → ℝ → ℝ} (hh : h ∈ A) (f0 : ∀ l, ∀ t ∈ J, f l t ≠ 0) (af : ∀ l, AnalyticOnNhd ℝ (f l) J)
    (df : ∀ l, ∀ t ∈ J, HasDerivAt (f l) (h l t * f l t) t) : Closed J (adj A f) := by
  refine hA.grow (f' := h * f) af (mul_mem (le_adj A f hh) (mem_adj A f)) df fun m => ?_
  induction m with
  | zero => exact fun a _ => ⟨0, fun l => Or.inl fun t _ => by simp [powers]⟩
  | succ m ih =>
    intro a ha
    choose a' ha' da using fun i => hA.deriv (a i) (ha i)
    obtain ⟨N, hN⟩ := hA.few (a 0) (ha 0)
    obtain ⟨K, hK⟩ := ih (fun i => a (i + 1)) fun i => ha _
    let b : ℕ → L → ℝ → ℝ := fun i =>
      a 0 * a' (i + 1) - a' 0 * a (i + 1) + (fun _ _ => ((i + 1 : ℕ) : ℝ)) * h * a 0 * a (i + 1)
    obtain ⟨M, hM⟩ := ih b fun i => add_mem (sub_mem (mul_mem (ha 0) (ha' _)) (mul_mem (ha' 0) (ha _)))
      (mul_mem (mul_mem (mul_mem (hA.const fun _ => _) hh) (ha 0)) (ha _))
    refine ⟨max K (N + (N + M + 1)), fun l => ?_⟩
    -- a factor `f` changes no zero
    have fac : ∀ {g k : ℝ → ℝ} {n : ℕ}, (∀ t ∈ J, g t = f l t * k t) → Few J k n → Few J g n := fun e w =>
      w.imp (fun k t ht => by rw [e t ht, k t ht, mul_zero]) fun k S hS => k S fun t ht => ⟨(hS t ht).1, by
        have := (hS t ht).2
        rw [e t (hS t ht).1] at this
        exact (mul_eq_zero.mp this).resolve_left (f0 l t (hS t ht).1)⟩
    by_cases z : ∀ t ∈ J, a 0 l t = 0
    · refine Few.mono (fac (fun t ht => ?_) (hK l)) (le_max_left K _)
      rw [powers, Finset.sum_range_succ', z t ht, zero_mul, add_zero, powers, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    · refine Few.mono ?_ (le_max_right K _)
      refine rolle_step hJ oJ (fun t ht => powers_slope (f' := h * f) (fun i => da i l t ht) (df l t ht))
        (fun t ht => da 0 l t ht) (powers_an hA af (m + 1) ha l) (hN l) z (fac (fun t _ => ?_) (hM l))
      rw [Finset.sum_range_succ', powers, Finset.sum_range_succ', powers]
      have : ∀ i, b i l t * f l t ^ i * f l t = a 0 l t * (a' (i + 1) l t * f l t ^ (i + 1)
          + a (i + 1) l t * (((i + 1 : ℕ) : ℝ) * f l t ^ (i + 1 - 1) * (h * f) l t))
          - a' 0 l t * (a (i + 1) l t * f l t ^ (i + 1)) := fun i => by
        show (a 0 l t * a' (i + 1) l t - a' 0 l t * a (i + 1) l t + ((i + 1 : ℕ) : ℝ) * h l t * a 0 l t * a (i + 1) l t)
          * f l t ^ i * f l t = _
        simp only [Nat.add_sub_cancel, Pi.mul_apply]
        ring
      rw [mul_comm (f l t), Finset.sum_mul]
      simp only [this]
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      simp
      ring

/-- The reciprocal of a member without zeros. -/
theorem Closed.reciprocal {A : Subring (L → ℝ → ℝ)} (hA : Closed J A) {h : L → ℝ → ℝ} (hh : h ∈ A)
    (h0 : ∀ l, ∀ t ∈ J, h l t ≠ 0) : Closed J (adj A fun l t => (h l t)⁻¹) := by
  obtain ⟨h', hh', dh⟩ := hA.deriv h hh
  set f : L → ℝ → ℝ := fun l t => (h l t)⁻¹ with hf
  refine hA.grow (f' := -(h' * f ^ 2)) (fun l => (hA.an h hh l).inv (h0 l))
    (neg_mem (mul_mem (le_adj A f hh') (pow_mem (mem_adj A f) 2)))
    (fun l t ht => ((dh l t ht).fun_inv (h0 l t ht)).congr_deriv (by
      simp only [Pi.neg_apply, Pi.mul_apply, Pi.pow_apply, hf]; field_simp)) fun m a ha => ?_
  obtain ⟨N, hN⟩ := hA.few (∑ i ∈ Finset.range m, a i * h ^ (m - i))
    (sum_mem fun i _ => mul_mem (ha i) (pow_mem hh _))
  have e : ∀ l, ∀ t ∈ J, (∑ i ∈ Finset.range m, a i * h ^ (m - i)) l t = powers m a f l t * h l t ^ m := fun l t ht => by
    simp only [Finset.sum_apply, Pi.mul_apply, Pi.pow_apply, powers, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i hi => ?_
    have := h0 l t ht
    rw [mul_assoc, hf]
    congr 1
    simp only [inv_pow]
    rw [← pow_sub_mul_pow (h l t) (Finset.mem_range.mp hi).le]
    field_simp
  refine ⟨N, fun l => (hN l).imp (fun k t ht => ?_) fun k S hS => k S fun t ht => ⟨(hS t ht).1, ?_⟩⟩
  · have := k t ht
    rw [e l t ht] at this
    exact (mul_eq_zero.mp this).resolve_right (pow_ne_zero m (h0 l t ht))
  · rw [e l t (hS t ht).1, (hS t ht).2, zero_mul]

/-- Numbers that depend on the data alone. -/
def numbers (L : Type*) : Subring (L → ℝ → ℝ) where
  carrier := {F | ∃ c : L → ℝ, F = fun l _ => c l}
  mul_mem' := by rintro _ _ ⟨c, rfl⟩ ⟨d, rfl⟩; exact ⟨c * d, rfl⟩
  one_mem' := ⟨1, rfl⟩
  add_mem' := by rintro _ _ ⟨c, rfl⟩ ⟨d, rfl⟩; exact ⟨c + d, rfl⟩
  zero_mem' := ⟨0, rfl⟩
  neg_mem' := by rintro _ ⟨c, rfl⟩; exact ⟨-c, rfl⟩

lemma numbers_closed (J : Set ℝ) : Closed J (numbers L) where
  const c := ⟨c, rfl⟩
  deriv := by rintro _ ⟨c, rfl⟩; exact ⟨fun _ _ => 0, ⟨0, rfl⟩, fun l t _ => hasDerivAt_const t (c l)⟩
  an := by rintro _ ⟨c, rfl⟩ l; exact analyticOnNhd_const
  few := by
    rintro _ ⟨c, rfl⟩
    refine ⟨0, fun l => ?_⟩
    by_cases h : c l = 0
    · exact Or.inl fun _ _ => h
    · exact Or.inr fun S hS => by
        have : S = ∅ := Finset.eq_empty_of_forall_notMem fun t ht => h (hS t ht).2
        rw [this]; simp

/-! ## What can be reached -/

/-- The family can be reached: every closed ring lies in one that has it (on `J`). -/
def Built (J : Set ℝ) (F : L → ℝ → ℝ) : Prop :=
  ∀ A : Subring (L → ℝ → ℝ), Closed J A → ∃ B, Closed J B ∧ A ≤ B ∧ ∃ F0 ∈ B, ∀ l, ∀ t ∈ J, F l t = F0 l t

namespace Built

variable {F G : L → ℝ → ℝ}

lemma congr (h : Built J F) (e : ∀ l, ∀ t ∈ J, G l t = F l t) : Built J G := fun A hA => by
  obtain ⟨B, hB, le, F0, m, k⟩ := h A hA
  exact ⟨B, hB, le, F0, m, fun l t ht => by rw [e l t ht, k l t ht]⟩

lemma const (c : L → ℝ) : Built J fun l _ => c l := fun A hA => ⟨A, hA, le_rfl, _, hA.const c, fun _ _ _ => rfl⟩

/-- Two at a time. -/
lemma both (h : Built J F) (k : Built J G) (A : Subring (L → ℝ → ℝ)) (hA : Closed J A) :
    ∃ B, Closed J B ∧ A ≤ B ∧ (∃ F0 ∈ B, ∀ l, ∀ t ∈ J, F l t = F0 l t) ∧ ∃ G0 ∈ B, ∀ l, ∀ t ∈ J, G l t = G0 l t := by
  obtain ⟨B, hB, le, F0, m, e⟩ := h A hA
  obtain ⟨C, hC, le', G0, m', e'⟩ := k B hB
  exact ⟨C, hC, le.trans le', ⟨F0, le' m, e⟩, G0, m', e'⟩

lemma add (h : Built J F) (k : Built J G) : Built J fun l t => F l t + G l t := fun A hA => by
  obtain ⟨B, hB, le, ⟨F0, m, e⟩, G0, m', e'⟩ := both h k A hA
  exact ⟨B, hB, le, _, add_mem m m', fun l t ht => by simp only [Pi.add_apply, e l t ht, e' l t ht]⟩

lemma mul (h : Built J F) (k : Built J G) : Built J fun l t => F l t * G l t := fun A hA => by
  obtain ⟨B, hB, le, ⟨F0, m, e⟩, G0, m', e'⟩ := both h k A hA
  exact ⟨B, hB, le, _, mul_mem m m', fun l t ht => by simp only [Pi.mul_apply, e l t ht, e' l t ht]⟩

lemma neg (h : Built J F) : Built J fun l t => -F l t := (h.mul (const fun _ => -1)).congr fun l t _ => by ring

lemma sub (h : Built J F) (k : Built J G) : Built J fun l t => F l t - G l t :=
  (h.add k.neg).congr fun l t _ => by ring

lemma pow (h : Built J F) (n : ℕ) : Built J fun l t => F l t ^ n := by
  induction n with
  | zero => exact (const fun _ => 1).congr fun _ _ _ => pow_zero _
  | succ n ih => exact (ih.mul h).congr fun _ _ _ => pow_succ _ _

lemma sum {I : Type*} (S : Finset I) {F : I → L → ℝ → ℝ} (h : ∀ i ∈ S, Built J (F i)) :
    Built J fun l t => ∑ i ∈ S, F i l t := by
  classical
  induction S using Finset.induction_on with
  | empty => exact (const fun _ => 0).congr fun _ _ _ => Finset.sum_empty
  | insert a S ha ih =>
    exact ((h a (Finset.mem_insert_self a S)).add (ih fun i hi => h i (Finset.mem_insert_of_mem hi))).congr
      fun l t _ => Finset.sum_insert ha

/-- By cases of the data. -/
lemma cases (h : Built J F) (k : Built J G) (P : L → Prop) [DecidablePred P] :
    Built J fun l t => if P l then F l t else G l t :=
  (((const fun l => if P l then 1 else 0).mul h).add ((const fun l => if P l then 0 else 1).mul k)).congr
    fun l t _ => by by_cases p : P l <;> simp [p]

lemma inv (h : Built J F) (h0 : ∀ l, ∀ t ∈ J, F l t ≠ 0) : Built J fun l t => (F l t)⁻¹ := fun A hA => by
  obtain ⟨B, hB, le, F0, m, e⟩ := h A hA
  exact ⟨_, hB.reciprocal m fun l t ht => by rw [← e l t ht]; exact h0 l t ht, le.trans (le_adj B _), _, mem_adj B _,
    fun l t ht => by simp only [e l t ht]⟩

lemma div (h : Built J F) (k : Built J G) (k0 : ∀ l, ∀ t ∈ J, G l t ≠ 0) : Built J fun l t => F l t / G l t :=
  (h.mul (k.inv k0)).congr fun _ _ _ => div_eq_mul_inv _ _

section Interval

variable (hJ : J.OrdConnected) (oJ : IsOpen J)

include hJ oJ

/-- A family whose slope can be reached. -/
lemma of_slope (h : Built J G) (d : ∀ l, ∀ t ∈ J, HasDerivAt (F l) (G l t) t) : Built J F := fun A hA => by
  obtain ⟨B, hB, le, G0, m, e⟩ := h A hA
  exact ⟨_, hB.antiderivative hJ oJ m fun l t ht => by rw [← e l t ht]; exact d l t ht, le.trans (le_adj B _), _,
    mem_adj B _, fun _ _ _ => rfl⟩

lemma var : Built (L := L) J fun _ t => t :=
  of_slope hJ oJ (G := fun _ _ => 1) (const fun _ => 1) fun _ t _ => hasDerivAt_id t

lemma exp (h : Built J F) : Built J fun l t => Real.exp (F l t) := fun A hA => by
  obtain ⟨B, hB, le, F0, m, e⟩ := h A hA
  obtain ⟨F', m', d⟩ := hB.deriv F0 m
  refine ⟨_, hB.exponential hJ oJ (f := fun l t => Real.exp (F0 l t)) m' (fun l t _ => (Real.exp_pos _).ne')
    (fun l => (hB.an F0 m l).rexp) fun l t ht => (d l t ht).exp.congr_deriv (mul_comm _ _),
    le.trans (le_adj B _), _, mem_adj B _, fun l t ht => by simp only [e l t ht]⟩

lemma log (h : Built J F) (h0 : ∀ l, ∀ t ∈ J, F l t ≠ 0) : Built J fun l t => Real.log (F l t) := fun A hA => by
  obtain ⟨B, hB, le, F0, m, e⟩ := h A hA
  obtain ⟨F', m', d⟩ := hB.deriv F0 m
  have F00 : ∀ l, ∀ t ∈ J, F0 l t ≠ 0 := fun l t ht => by rw [← e l t ht]; exact h0 l t ht
  have hC := hB.reciprocal m F00
  refine ⟨_, hC.antiderivative hJ oJ (f := fun l t => Real.log (F0 l t))
    (mul_mem (le_adj B _ m') (mem_adj B _)) fun l t ht => ((d l t ht).log (F00 l t ht)).congr_deriv (div_eq_mul_inv _ _),
    le.trans ((le_adj B _).trans (le_adj _ _)), _, mem_adj _ _, fun l t ht => by simp only [e l t ht]⟩

/-- A power with an exponent that can be reached. -/
lemma rpow (h : Built J F) (k : Built J G) (h0 : ∀ l, ∀ t ∈ J, 0 < F l t) : Built J fun l t => F l t ^ G l t :=
  (exp hJ oJ ((log hJ oJ h fun l t ht => (h0 l t ht).ne').mul k)).congr fun l t ht => Real.rpow_def_of_pos (h0 l t ht) _

end Interval

/-- **One ceiling on the number of zeros for all data.** -/
theorem few (h : Built J F) : ∃ N, ∀ l, Few J (F l) N := by
  obtain ⟨B, hB, -, F0, m, e⟩ := h _ (numbers_closed J)
  obtain ⟨N, hN⟩ := hB.few F0 m
  exact ⟨N, fun l => (hN l).imp (fun k t ht => by rw [e l t ht]; exact k t ht) fun k S hS => k S fun t ht =>
    ⟨(hS t ht).1, by rw [← e l t (hS t ht).1]; exact (hS t ht).2⟩⟩

/-- **One ceiling on the number of peaks for all data**: a family has at most `N` points in the open interval near
which nothing is higher, unless it is the same all over the interval. -/
theorem peaks (hJ : J.OrdConnected) (oJ : IsOpen J) (h : Built J F) : ∃ N : ℕ, ∀ l,
    (∀ s ∈ J, ∀ t ∈ J, F l s = F l t) ∨ ∀ S : Finset ℝ, (∀ t ∈ S, t ∈ J ∧ IsLocalMax (F l) t) → S.card ≤ N := by
  obtain ⟨B, hB, -, F0, m, e⟩ := h _ (numbers_closed J)
  obtain ⟨F', m', d⟩ := hB.deriv F0 m
  obtain ⟨N, hN⟩ := hB.few F' m'
  have d' : ∀ l, ∀ t ∈ J, HasDerivAt (F l) (F' l t) t := fun l t ht => (d l t ht).congr_of_eventuallyEq (by
    filter_upwards [oJ.mem_nhds ht] with s hs using e l s hs)
  refine ⟨N, fun l => (hN l).imp (fun k => ?_) fun k S hS => k S fun t ht => ⟨(hS t ht).1, ?_⟩⟩
  · have c : Convex ℝ J := hJ.convex
    intro s hs t ht
    refine c.is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (fun y hy => (d' l y hy).differentiableAt.differentiableWithinAt)
      (fun y hy => ?_) hs ht
    have := d' l y hy
    rw [k y hy] at this
    rw [fderivWithin_of_isOpen oJ hy, this.hasFDerivAt.fderiv]; ext; simp
  · exact (hS t ht).2.hasDerivAt_eq_zero (d' l t (hS t ht).1)

end Built

end Surpyval.GeneralZeroCount

#print axioms Surpyval.GeneralZeroCount.Built.few
#print axioms Surpyval.GeneralZeroCount.Built.peaks
