import Mathlib

/-!
# The sign of a sum of powers and exponentials, by its slopes

A function `∑ c p^a q^b e^{i p + j q}` of `p, q ≥ 0`, with whole numbers `c` and natural numbers `a, b, i, j`, is not below 0 if all `c` are not below 0; or if it is so at `p = 0` for every `q`, and its slope in `p` is so everywhere; and the same with `q`. A `Tree` says which of the three is used, again and again,
and `ok` goes through it. `sign_of_ok`: if `ok` says yes, the function is not below 0. It is used for the one- and two-variable inequalities of Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`.
-/

open Real Set

namespace Surpyval.GammaRunningSigns

/-- `c p^a q^b P^i Q^j`. -/
structure Term where
  c : ℤ
  a : ℕ
  b : ℕ
  i : ℕ
  j : ℕ

/-- The value at `p`, `q`, with `e^p` and `e^q`. -/
noncomputable def Term.val (t : Term) (p q : ℝ) : ℝ := t.c * p ^ t.a * q ^ t.b * exp p ^ t.i * exp q ^ t.j

noncomputable def val (f : List Term) (p q : ℝ) : ℝ := (f.map fun t => t.val p q).sum

/-- Add a term to one with the same powers, if there is one. -/
def put (t : Term) : List Term → List Term
  | [] => if t.c = 0 then [] else [t]
  | u :: f => if u.a = t.a ∧ u.b = t.b ∧ u.i = t.i ∧ u.j = t.j then (if u.c + t.c = 0 then f else ⟨u.c + t.c, u.a, u.b, u.i, u.j⟩ :: f) else u :: put t f

def tidy (f : List Term) : List Term := f.foldr put []

/-- The slope in `p`. -/
def slopeP (f : List Term) : List Term := tidy (f.flatMap fun t => [⟨t.c * t.a, t.a - 1, t.b, t.i, t.j⟩, ⟨t.c * t.i, t.a, t.b, t.i, t.j⟩])
/-- The slope in `q`. -/
def slopeQ (f : List Term) : List Term := tidy (f.flatMap fun t => [⟨t.c * t.b, t.a, t.b - 1, t.i, t.j⟩, ⟨t.c * t.j, t.a, t.b, t.i, t.j⟩])
/-- At `p = 0`. -/
def startP (f : List Term) : List Term := tidy ((f.filter fun t => t.a == 0).map fun t => ⟨t.c, 0, t.b, 0, t.j⟩)
/-- At `q = 0`. -/
def startQ (f : List Term) : List Term := tidy ((f.filter fun t => t.b == 0).map fun t => ⟨t.c, t.a, 0, t.i, 0⟩)
/-- Without `m` powers of `e^p` and `n` of `e^q`. -/
def drop' (m n : ℕ) (f : List Term) : List Term := f.map fun t => ⟨t.c, t.a, t.b, t.i - m, t.j - n⟩

/-- What is used: all `c ≥ 0`; the slope in `p`; the slope in `q`; or a factor `e^{m p + n q}` is left out first. -/
inductive Tree
  | all
  | byP (start slope : Tree)
  | byQ (start slope : Tree)
  | less (m n : ℕ) (rest : Tree)

def ok : Tree → List Term → Bool
  | .all, f => f.all fun t => decide (0 ≤ t.c)
  | .byP s d, f => ok s (startP f) && ok d (slopeP f)
  | .byQ s d, f => ok s (startQ f) && ok d (slopeQ f)
  | .less m n r, f => (f.all fun t => decide (m ≤ t.i) && decide (n ≤ t.j)) && ok r (drop' m n f)

lemma val_cons (t : Term) (f : List Term) (p q : ℝ) : val (t :: f) p q = t.val p q + val f p q := by simp [val]

lemma val_put (t : Term) (f : List Term) (p q : ℝ) : val (put t f) p q = t.val p q + val f p q := by
  induction f with
  | nil =>
    unfold put; split_ifs with h
    · simp [val, Term.val, h]
    · simp [val]
  | cons u f ih =>
    unfold put
    split_ifs with h h0
    · obtain ⟨h1, h2, h3, h4⟩ := h
      rw [val_cons]
      have : t.val p q + u.val p q = 0 := by
        have e : (u.c : ℝ) + t.c = 0 := by exact_mod_cast h0
        have : t.val p q + u.val p q = (u.c + t.c) * p ^ t.a * q ^ t.b * exp p ^ t.i * exp q ^ t.j := by unfold Term.val; rw [h1, h2, h3, h4]; ring
        rw [this, e]; ring
      linarith
    · obtain ⟨h1, h2, h3, h4⟩ := h
      rw [val_cons, val_cons]
      have : (⟨u.c + t.c, u.a, u.b, u.i, u.j⟩ : Term).val p q = t.val p q + u.val p q := by unfold Term.val; push_cast; rw [h1, h2, h3, h4]; ring
      rw [this]; ring
    · rw [val_cons, ih, val_cons]; ring

lemma val_tidy (f : List Term) (p q : ℝ) : val (tidy f) p q = val f p q := by
  induction f with
  | nil => rfl
  | cons t f ih => unfold tidy at *; rw [List.foldr_cons, val_put, ih, val_cons]

lemma val_slopeP (f : List Term) (p q : ℝ) : HasDerivAt (fun p => val f p q) (val (slopeP f) p q) p := by
  unfold slopeP; rw [val_tidy]
  induction f with
  | nil => simpa [val] using hasDerivAt_const p (0 : ℝ)
  | cons t f ih =>
    have d : HasDerivAt (fun p => t.val p q) ((⟨t.c * t.a, t.a - 1, t.b, t.i, t.j⟩ : Term).val p q + (⟨t.c * t.i, t.a, t.b, t.i, t.j⟩ : Term).val p q) p := by
      have h := ((((hasDerivAt_pow t.a p).const_mul (t.c : ℝ)).mul_const (q ^ t.b)).mul ((hasDerivAt_exp p).fun_pow t.i)).mul_const (exp q ^ t.j)
      refine h.congr_deriv ?_
      unfold Term.val; push_cast
      rcases Nat.eq_zero_or_pos t.i with z | z
      · rw [z]; simp only [Nat.cast_zero, zero_mul, mul_zero, add_zero]; ring
      · have : exp p ^ t.i = exp p ^ (t.i - 1) * exp p := by rw [← pow_succ]; congr 1; omega
        rw [this]; ring
    have := d.add ih
    refine (this.congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => val_cons t f x q)).congr_deriv ?_
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, val_cons]; ring

/-- The same with the two exchanged. -/
def turn (t : Term) : Term := ⟨t.c, t.b, t.a, t.j, t.i⟩

lemma val_turn (f : List Term) (p q : ℝ) : val (f.map turn) q p = val f p q := by
  induction f with
  | nil => rfl
  | cons t f ih => rw [List.map_cons, val_cons, val_cons, ih]; congr 1; unfold turn Term.val; ring

lemma val_slopeQ (f : List Term) (p q : ℝ) : HasDerivAt (fun q => val f p q) (val (slopeQ f) p q) q := by
  have h := val_slopeP (f.map turn) q p
  simp only [val_turn] at h
  refine h.congr_deriv ?_
  unfold slopeP slopeQ; rw [val_tidy, val_tidy]
  induction f with
  | nil => rfl
  | cons t f ih =>
    simp only [List.map_cons, List.flatMap_cons, List.cons_append, List.nil_append, val_cons]
    rw [ih (by simpa only [val_turn] using val_slopeP (f.map turn) q p)]
    unfold turn Term.val; ring

lemma val_startP (f : List Term) (p q : ℝ) : val (startP f) p q = val f 0 q := by
  unfold startP; rw [val_tidy]
  induction f with
  | nil => rfl
  | cons t f ih =>
    rw [val_cons, ← ih, List.filter_cons]
    split_ifs with h
    · have h : t.a = 0 := by simpa using h
      rw [List.map_cons, val_cons]; congr 1; unfold Term.val; simp [h]
    · have h : t.a ≠ 0 := by simpa using h
      have : t.val 0 q = 0 := by unfold Term.val; rw [zero_pow h]; ring
      rw [this, zero_add]

lemma val_startQ (f : List Term) (p q : ℝ) : val (startQ f) p q = val f p 0 := by
  unfold startQ; rw [val_tidy]
  induction f with
  | nil => rfl
  | cons t f ih =>
    rw [val_cons, ← ih, List.filter_cons]
    split_ifs with h
    · have h : t.b = 0 := by simpa using h
      rw [List.map_cons, val_cons]; congr 1; unfold Term.val; simp [h]
    · have h : t.b ≠ 0 := by simpa using h
      have : t.val p 0 = 0 := by unfold Term.val; rw [zero_pow h]; ring
      rw [this, zero_add]

lemma val_drop {m n : ℕ} {f : List Term} (h : ∀ t ∈ f, m ≤ t.i ∧ n ≤ t.j) (p q : ℝ) : val f p q = exp p ^ m * exp q ^ n * val (drop' m n f) p q := by
  unfold drop'
  induction f with
  | nil => simp [val]
  | cons t f ih =>
    rw [List.map_cons, val_cons, val_cons, ih fun u hu => h u (by simp [hu]), mul_add]
    congr 1
    obtain ⟨h1, h2⟩ := h t (by simp)
    unfold Term.val; simp only
    have e1 : exp p ^ t.i = exp p ^ (t.i - m) * exp p ^ m := by rw [← pow_add]; congr 1; omega
    have e2 : exp q ^ t.j = exp q ^ (t.j - n) * exp q ^ n := by rw [← pow_add]; congr 1; omega
    rw [e1, e2]; ring

/-- A function that starts at 0 or above and does not fall is not below 0. -/
lemma of_slope {f f' : ℝ → ℝ} (d : ∀ x, HasDerivAt f (f' x) x) (h0 : 0 ≤ f 0) (h : ∀ x, 0 ≤ x → 0 ≤ f' x) {x : ℝ} (hx : 0 ≤ x) : 0 ≤ f x := by
  have m : MonotoneOn f (Ici 0) := monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => by
    rw [interior_Ici] at hx; rw [(d x).deriv]; exact h x (mem_Ioi.1 hx).le
  exact h0.trans (m self_mem_Ici hx hx)

/-- If `ok` says yes, the function is not below 0. -/
theorem sign_of_ok (T : Tree) (f : List Term) (h : ok T f = true) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : 0 ≤ val f p q := by
  induction T generalizing f p q with
  | all =>
    unfold ok at h
    rw [List.all_eq_true] at h
    unfold val
    refine List.sum_nonneg fun x hx => ?_
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hx
    have : (0 : ℝ) ≤ t.c := by exact_mod_cast of_decide_eq_true (h t ht)
    unfold Term.val; positivity
  | byP s d i1 i2 =>
    unfold ok at h; rw [Bool.and_eq_true] at h
    refine of_slope (f := fun p => val f p q) (fun x => val_slopeP f x q) ?_ (fun x hx => i2 _ h.2 hx hq) hp
    have := i1 _ h.1 (p := 0) (q := q) le_rfl hq
    rwa [val_startP] at this
  | byQ s d i1 i2 =>
    unfold ok at h; rw [Bool.and_eq_true] at h
    refine of_slope (f := fun q => val f p q) (fun x => val_slopeQ f p x) ?_ (fun x hx => i2 _ h.2 hp hx) hq
    have := i1 _ h.1 (p := p) (q := 0) hp le_rfl
    rwa [val_startQ] at this
  | less m n r i =>
    unfold ok at h; rw [Bool.and_eq_true, List.all_eq_true] at h
    rw [val_drop fun t ht => by have := h.1 t ht; rw [Bool.and_eq_true] at this; exact ⟨of_decide_eq_true this.1, of_decide_eq_true this.2⟩]
    exact mul_nonneg (by positivity) (i _ h.2 hp hq)

end Surpyval.GammaRunningSigns

#print axioms Surpyval.GammaRunningSigns.sign_of_ok
