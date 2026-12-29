import Mathlib

/-!
# The rows of an Archimedean copula

`docs/proofs/copulas.rst`: the likelihood of a row of any number of series, each seen or known to a
range, for a copula `psi (∑ psi⁻¹ (u j))`. `D k` is `(-1)^k` times the `k`-th derivative of `psi`,
`tau = psi⁻¹` and `g = -tau'`. A row seen at `u₁ … u_k` has the density `∏ g (u j) * D k (∑ tau (u j))`
of these series, and each range takes the difference of its two ends.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

/-! ## A chain of derivatives with alternating signs -/

/-- `D 0, D 1, …` on `t > 0`: each is minus the derivative of the one before. -/
def Chain (D : ℕ → ℝ → ℝ) : Prop := ∀ k, ∀ t > 0, HasDerivAt (D k) (-(D (k + 1) t)) t

/-- All that the ranges `r` of a row make of `D k` at `t`: a range from `a` to `b` takes the value
with `tau b` added less that with `tau a` added, which is 0 for `a = 0`. -/
noncomputable def rng (D : ℕ → ℝ → ℝ) (tau : ℝ → ℝ) (k : ℕ) : List (ℝ × ℝ) → ℝ → ℝ
  | [], t => D k t
  | (a, b) :: r, t => rng D tau k r (t + tau b) - if a = 0 then 0 else rng D tau k r (t + tau a)

/-- A range is an interval of positive length in `[0, 1]`. -/
def Legal (r : List (ℝ × ℝ)) : Prop := ∀ p ∈ r, 0 ≤ p.1 ∧ p.1 < p.2 ∧ p.2 ≤ 1

lemma Legal.tail {p : ℝ × ℝ} {r : List (ℝ × ℝ)} (h : Legal (p :: r)) : Legal r :=
  fun q hq => h q (List.mem_cons_of_mem _ hq)

lemma Legal.head {p : ℝ × ℝ} {r : List (ℝ × ℝ)} (h : Legal (p :: r)) :
    0 ≤ p.1 ∧ p.1 < p.2 ∧ p.2 ≤ 1 := h p List.mem_cons_self

/-- What is asked of `tau`: it falls from above to `tau 1 = 0`. -/
structure Falls (tau : ℝ → ℝ) : Prop where
  one : tau 1 = 0
  anti : StrictAntiOn tau (Ioc 0 1)

lemma Falls.nonneg {tau : ℝ → ℝ} (h : Falls tau) {u : ℝ} (hu : u ∈ Ioc (0 : ℝ) 1) : 0 ≤ tau u := by
  rw [← h.one]; exact h.anti.antitoneOn hu ⟨one_pos, le_rfl⟩ hu.2

lemma Falls.pos {tau : ℝ → ℝ} (h : Falls tau) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : 0 < tau u := by
  rw [← h.one]; exact h.anti ⟨hu.1, hu.2.le⟩ ⟨one_pos, le_rfl⟩ hu.2

section

variable {D : ℕ → ℝ → ℝ} {tau : ℝ → ℝ}

lemma rng_slope (hD : Chain D) (ht : Falls tau) (k : ℕ) (r : List (ℝ × ℝ)) (hr : Legal r) :
    ∀ t > 0, HasDerivAt (rng D tau k r) (-(rng D tau (k + 1) r t)) t := by
  induction r with
  | nil => exact hD k
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    have hb := ht.nonneg (u := b) ⟨h1.trans_lt h2, h3⟩
    intro t h
    have d1 := (ih hr.tail (t + tau b) (by linarith)).comp_add_const t (tau b)
    by_cases ha : a = 0
    · simpa [rng, ha] using d1
    · have ha' := ht.nonneg (u := a) ⟨lt_of_le_of_ne h1 (Ne.symm ha), (h2.trans_le h3).le⟩
      have d2 := (ih hr.tail (t + tau a) (by linarith)).comp_add_const t (tau a)
      simp only [rng, ha, ite_false]
      exact (d1.fun_sub d2).congr_deriv (by ring)

/-- The value is above 0 and falls, for `t > 0`. -/
lemma rng_pos_anti (hD : Chain D) (ht : Falls tau) (k0 : ℕ) (pos : ∀ k ≥ k0, ∀ t > 0, 0 < D k t)
    (r : List (ℝ × ℝ)) (hr : Legal r) : ∀ k ≥ k0, ∀ t > 0, 0 < rng D tau k r t := by
  induction r with
  | nil => exact pos
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    have hb := ht.nonneg (u := b) ⟨h1.trans_lt h2, h3⟩
    intro k hk t h
    have ih' := ih hr.tail
    by_cases ha : a = 0
    · simpa [rng, ha] using ih' k hk _ (by linarith)
    · have hab : tau b < tau a :=
        ht.anti ⟨lt_of_le_of_ne h1 (Ne.symm ha), (h2.trans_le h3).le⟩ ⟨h1.trans_lt h2, h3⟩ h2
      simp only [rng, ha, ite_false]
      have anti : StrictAntiOn (rng D tau k r) (Ioi 0) := by
        refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun s hs =>
          (rng_slope hD ht k r hr.tail s hs).continuousAt.continuousWithinAt) fun s hs => ?_
        rw [interior_Ioi] at hs
        rw [(rng_slope hD ht k r hr.tail s hs).deriv]
        exact neg_neg_of_pos (ih' (k + 1) (by omega) s hs)
      exact sub_pos.mpr (anti (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr (by linarith)) (by linarith))

lemma rng_anti (hD : Chain D) (ht : Falls tau) {k0 : ℕ} (pos : ∀ k ≥ k0, ∀ t > 0, 0 < D k t)
    {r : List (ℝ × ℝ)} (hr : Legal r) {k : ℕ} (hk : k0 ≤ k + 1) :
    StrictAntiOn (rng D tau k r) (Ioi 0) := by
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun s hs =>
    (rng_slope hD ht k r hr s hs).continuousAt.continuousWithinAt) fun s hs => ?_
  rw [interior_Ioi] at hs
  rw [(rng_slope hD ht k r hr s hs).deriv]
  exact neg_neg_of_pos (rng_pos_anti hD ht k0 pos r hr (k + 1) hk s hs)

/-- Each range makes the value smaller. -/
lemma rng_le (hD : Chain D) (ht : Falls tau) {k0 : ℕ} (pos : ∀ k ≥ k0, ∀ t > 0, 0 < D k t)
    (r : List (ℝ × ℝ)) (hr : Legal r) {k : ℕ} (hk : k0 ≤ k) : ∀ t > 0, rng D tau k r t ≤ D k t := by
  induction r with
  | nil => exact fun t _ => le_rfl
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    have hb := ht.nonneg (u := b) ⟨h1.trans_lt h2, h3⟩
    intro t h
    have s1 : rng D tau k r (t + tau b) ≤ rng D tau k r t :=
      (rng_anti hD ht pos hr.tail (by omega)).antitoneOn h (mem_Ioi.mpr (by linarith)) (by linarith)
    by_cases ha : a = 0
    · simp only [rng, ha, ite_true, sub_zero]
      exact s1.trans (ih hr.tail t h)
    · have ha' := ht.nonneg (u := a) ⟨lt_of_le_of_ne h1 (Ne.symm ha), (h2.trans_le h3).le⟩
      have := rng_pos_anti hD ht k0 pos r hr.tail k hk (t + tau a) (by linarith)
      simp only [rng, ha, ite_false]
      linarith [ih hr.tail t h]

/-- The order of the ranges does not matter. -/
lemma rng_perm {r r' : List (ℝ × ℝ)} (h : r.Perm r') (k : ℕ) (t : ℝ) :
    rng D tau k r t = rng D tau k r' t := by
  induction h generalizing t with
  | nil => rfl
  | cons p _ ih => obtain ⟨a, b⟩ := p; simp only [rng, ih]
  | swap p q r =>
    obtain ⟨a, b⟩ := p; obtain ⟨a', b'⟩ := q
    simp only [rng]
    have e1 := add_right_comm t (tau b) (tau b')
    have e2 := add_right_comm t (tau b) (tau a')
    have e3 := add_right_comm t (tau a) (tau b')
    have e4 := add_right_comm t (tau a) (tau a')
    rw [e1, e2, e3, e4]
    split_ifs <;> ring
  | trans _ _ h1 h2 => rw [h1, h2]

end

/-! ## A generator -/

/-- The generator of an Archimedean copula at one parameter. -/
structure Gen where
  /-- `(-1)^k` times the `k`-th derivative of `psi` -/
  D : ℕ → ℝ → ℝ
  /-- the inverse of `psi` -/
  tau : ℝ → ℝ
  /-- minus the slope of `tau` -/
  g : ℝ → ℝ

/-- What makes it one: `psi` falls from 1 at 0 to 0, its derivatives alternate in sign, and `tau` is
its inverse. -/
structure Gen.Good (G : Gen) : Prop where
  chain : Chain G.D
  pos : ∀ k, ∀ t > 0, 0 < G.D k t
  zero : G.D 0 0 = 1
  cont : ContinuousOn (G.D 0) (Ici 0)
  inv : ∀ u ∈ Ioc (0 : ℝ) 1, G.D 0 (G.tau u) = u
  falls : Falls G.tau
  slope : ∀ u ∈ Ioo (0 : ℝ) 1, HasDerivAt G.tau (-(G.g u)) u
  gpos : ∀ u ∈ Ioo (0 : ℝ) 1, 0 < G.g u

/-- What a row says: the probabilities of the series that are seen, and the ranges of the others. -/
structure Says where
  seen : List ℝ
  ranges : List (ℝ × ℝ)

def Says.Legal (s : Says) : Prop := (∀ u ∈ s.seen, u ∈ Ioo (0 : ℝ) 1) ∧ CopulasRows.Legal s.ranges

/-- The likelihood of a row: the density of the series seen, times the chance, given them, that the
others are in their ranges. -/
noncomputable def Gen.like (G : Gen) (s : Says) : ℝ :=
  (s.seen.map G.g).prod * rng G.D G.tau s.seen.length s.ranges (s.seen.map G.tau).sum

namespace Gen.Good

variable {G : Gen} (hG : G.Good)
include hG

lemma pos' (k : ℕ) : ∀ j ≥ k, ∀ t > 0, 0 < G.D j t := fun j _ => hG.pos j

lemma sum_tau_nonneg {l : List ℝ} (h : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) : 0 ≤ (l.map G.tau).sum :=
  List.sum_nonneg fun x hx => by
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hx
    exact (hG.falls.pos (h u hu)).le

lemma sum_tau_pos {l : List ℝ} (h : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) (hl : l ≠ []) :
    0 < (l.map G.tau).sum := by
  cases l with
  | nil => exact absurd rfl hl
  | cons u l =>
    have h1 := hG.falls.pos (h u List.mem_cons_self)
    have h2 := hG.sum_tau_nonneg fun v hv => h v (List.mem_cons_of_mem _ hv)
    simp only [List.map_cons, List.sum_cons]; linarith

lemma prod_g_pos {l : List ℝ} (h : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) : 0 < (l.map G.g).prod :=
  List.prod_pos fun x hx => by
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hx
    exact hG.gpos u (h u hu)

/-- At 0 too, the ranges alone are continuous. -/
lemma rng_cont (r : List (ℝ × ℝ)) (hr : CopulasRows.Legal r) :
    ContinuousOn (rng G.D G.tau 0 r) (Ici 0) := by
  induction r with
  | nil => exact hG.cont
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    have shift : ∀ v ∈ Ioc (0 : ℝ) 1,
        ContinuousOn (fun t => rng G.D G.tau 0 r (t + G.tau v)) (Ici 0) := fun v hv =>
      (ih hr.tail).comp (by fun_prop) fun t ht => by
        have := hG.falls.nonneg hv
        simp only [mem_Ici] at ht ⊢; linarith
    have hb := shift b ⟨h1.trans_lt h2, h3⟩
    by_cases ha : a = 0
    · refine hb.congr fun t _ => ?_
      simp [rng, ha]
    · refine (hb.sub (shift a ⟨lt_of_le_of_ne h1 (Ne.symm ha), (h2.trans_le h3).le⟩)).congr
        fun t _ => ?_
      simp [rng, ha]

lemma rng_anti0 {r : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) :
    StrictAntiOn (rng G.D G.tau 0 r) (Ici 0) := by
  refine strictAntiOn_of_deriv_neg (convex_Ici 0) (hG.rng_cont r hr) fun s hs => ?_
  rw [interior_Ici] at hs
  rw [(rng_slope hG.chain hG.falls 0 r hr s hs).deriv]
  exact neg_neg_of_pos (rng_pos_anti hG.chain hG.falls 0 (hG.pos' 0) r hr 1 (by omega) s hs)

lemma rng_pos0 {r : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) {t : ℝ} (ht : 0 ≤ t) :
    0 < rng G.D G.tau 0 r t :=
  (rng_pos_anti hG.chain hG.falls 0 (hG.pos' 0) r hr 0 le_rfl (t + 1) (by linarith)).trans
    (hG.rng_anti0 hr ht (mem_Ici.mpr (by linarith)) (by linarith))

lemma rng_le_one {r : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) {t : ℝ} (ht : 0 ≤ t) :
    rng G.D G.tau 0 r t ≤ 1 := by
  induction r generalizing t with
  | nil =>
    rw [← hG.zero]
    have : StrictAntiOn (rng G.D G.tau 0 []) (Ici 0) := hG.rng_anti0 hr
    exact this.antitoneOn (mem_Ici.mpr le_rfl) ht ht
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    have hb := hG.falls.nonneg (u := b) ⟨h1.trans_lt h2, h3⟩
    have i1 := ih hr.tail (t := t + G.tau b) (by linarith)
    by_cases ha : a = 0
    · simpa [rng, ha] using i1
    · have ha' := hG.falls.nonneg (u := a) ⟨lt_of_le_of_ne h1 (Ne.symm ha), (h2.trans_le h3).le⟩
      have := hG.rng_pos0 hr.tail (t := t + G.tau a) (by linarith)
      simp only [rng, ha, ite_false]; linarith

/-- **The likelihood of a row is above 0.** -/
lemma like_pos {s : Says} (hs : s.Legal) : 0 < G.like s := by
  refine mul_pos (hG.prod_g_pos hs.1) ?_
  rcases eq_or_ne s.seen [] with h | h
  · rw [h]; exact hG.rng_pos0 hs.2 le_rfl
  · exact rng_pos_anti hG.chain hG.falls 0 (hG.pos' 0) _ hs.2 _ (Nat.zero_le _) _
      (hG.sum_tau_pos hs.1 h)

/-! ## The one bound that all of Theorem 1 (a) needs -/

/-- `t D (k + 1) (s + t) ≤ D k s`: a tangent of a convex function that falls to 0 or more. -/
lemma tangent (k : ℕ) {s t : ℝ} (hs : 0 < s) (ht : 0 ≤ t) :
    t * G.D (k + 1) (s + t) ≤ G.D k s := by
  have h : ∀ y ∈ Icc s (s + t), t * G.D (k + 1) (s + t) ≤ t * G.D (k + 1) y := fun y hy =>
    mul_le_mul_of_nonneg_left ((rng_anti (r := []) (k := k + 1) hG.chain hG.falls
      (hG.pos' 0) (fun _ h => by simp at h) (by omega)).antitoneOn
      (mem_Ioi.mpr (hs.trans_le hy.1)) (mem_Ioi.mpr (by linarith)) hy.2) ht
  rcases ht.eq_or_lt with rfl | h0
  · simpa using (hG.pos k s hs).le
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (G.D k) (fun y => -(G.D (k + 1) y))
    (show s < s + t by linarith)
    (fun y hy => (hG.chain k y (hs.trans_le hy.1)).continuousAt.continuousWithinAt)
    (fun y hy => hG.chain k y (hs.trans hy.1))
  have e' : t * G.D (k + 1) c = G.D k s - G.D k (s + t) := by
    rw [add_sub_cancel_left, eq_div_iff h0.ne'] at e
    linarith
  linarith [h c (Ioo_subset_Icc_self hc), hG.pos k (s + t) (by linarith)]

/-- `D k t ≤ ((k + 1) / t)^k`. -/
lemma power_bound (k : ℕ) {t : ℝ} (ht : 0 < t) : G.D k t ≤ ((k + 1) / t) ^ k := by
  have step : ∀ j : ℕ, ∀ h > 0, G.D j ((j + 1) * h) ≤ (1 / h) ^ j := by
    intro j h hh
    induction j with
    | zero =>
      have := hG.rng_le_one (r := []) (fun _ h => by simp at h) (t := h) hh.le
      simpa [rng] using this
    | succ j ih =>
      have := hG.tangent j (s := (j + 1) * h) (t := h) (by positivity) hh.le
      have e : ((j + 1 : ℕ) + 1 : ℝ) * h = (j + 1) * h + h := by push_cast; ring
      rw [e, pow_succ, mul_one_div, le_div_iff₀ hh, mul_comm]
      exact this.trans ih
  have := step k (t / (k + 1)) (by positivity)
  have e1 : ((k : ℝ) + 1) * (t / (k + 1)) = t := by field_simp
  rw [e1, one_div_div] at this
  exact this

end Gen.Good

end Surpyval.CopulasRows
