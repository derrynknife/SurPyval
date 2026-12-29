import SurpyvalProofs.CopulasOrderTwo
import SurpyvalProofs.CopulasGiven

/-!
# Past the last point: rows seen in one series or in none, and windows

`docs/proofs/copulas.rst`, after Theorem 5, "Past `x_m`": what the walk takes for the rows of a family
with one end when it has come to its last point `x`. Each bound here holds at every parameter from `x`
on.
-/

open Set Filter Topology

namespace Surpyval.CopulasFar

open CopulasRows CopulasOrder

/-! ## A row is at most as likely as less of what it says -/

/-- The range `q` holds the range `p`. -/
def Wider (p q : ℝ × ℝ) : Prop := q.1 ≤ p.1 ∧ p.2 ≤ q.2

section

variable {G : Gen} (hG : G.Good)
include hG

/-- Where a row is looked at: past 0, or at 0 for a row seen in no series. -/
def At (k : ℕ) (t : ℝ) : Prop := 0 < t ∨ k = 0 ∧ t = 0

omit hG in
lemma At.nonneg {k : ℕ} {t : ℝ} (h : At k t) : 0 ≤ t := by
  rcases h with h | ⟨-, h⟩ <;> linarith

lemma falls_from {k : ℕ} {t : ℝ} (ht : At k t) {r : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) {a b : ℝ}
    (ha : 0 ≤ a) (hab : a ≤ b) : rng G.D G.tau k r (t + b) ≤ rng G.D G.tau k r (t + a) := by
  rcases ht with ht | ⟨rfl, rfl⟩
  · exact (rng_anti hG.chain hG.falls (hG.pos' 0) hr (by omega)).antitoneOn
      (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr (by linarith)) (by linarith)
  · exact (hG.rng_anti0 hr).antitoneOn (mem_Ici.mpr (by linarith)) (mem_Ici.mpr (by linarith))
      (by linarith)

lemma not_below {k : ℕ} {t : ℝ} (ht : At k t) {r : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) :
    0 ≤ rng G.D G.tau k r t := by
  rcases ht with ht | ⟨rfl, rfl⟩
  · exact (rng_pos_anti hG.chain hG.falls 0 (hG.pos' 0) r hr k (by omega) t ht).le
  · exact (hG.rng_pos0 hr le_rfl).le

lemma head_wider {k : ℕ} {t : ℝ} (ht : At k t) {p q : ℝ × ℝ} {r : List (ℝ × ℝ)}
    (hp : CopulasRows.Legal (p :: r)) (hq : CopulasRows.Legal (q :: r)) (h : Wider p q) :
    rng G.D G.tau k (p :: r) t ≤ rng G.D G.tau k (q :: r) t := by
  obtain ⟨a, b⟩ := p
  obtain ⟨a', b'⟩ := q
  obtain ⟨h1, h2⟩ := h
  obtain ⟨p1, p2, p3⟩ := hp.head
  obtain ⟨q1, q2, q3⟩ := hq.head
  simp only at h1 h2 p1 p2 p3 q1 q2 q3
  have hr := hp.tail
  have mb : b ∈ Ioc (0 : ℝ) 1 := ⟨by linarith, p3⟩
  have mb' : b' ∈ Ioc (0 : ℝ) 1 := ⟨by linarith, q3⟩
  have s1 := falls_from hG ht hr (hG.falls.nonneg mb') (hG.falls.anti.antitoneOn mb mb' h2)
  simp only [rng]
  by_cases ha' : a' = 0
  · simp only [ha', if_true, sub_zero]
    split_ifs with ha
    · linarith
    · have ma : a ∈ Ioc (0 : ℝ) 1 := ⟨lt_of_le_of_ne p1 (Ne.symm ha), by linarith⟩
      have := hG.falls.nonneg ma
      have := not_below hG (k := k) (t := t + G.tau a) (r := r) (by
        rcases ht with ht | ⟨rfl, rfl⟩
        · left; linarith
        · rcases this.eq_or_lt with e | e
          · right; exact ⟨rfl, by linarith⟩
          · left; linarith) hr
      linarith
  · have a0' : 0 < a' := lt_of_le_of_ne q1 (Ne.symm ha')
    have ma : a ∈ Ioc (0 : ℝ) 1 := ⟨by linarith, by linarith⟩
    have ma' : a' ∈ Ioc (0 : ℝ) 1 := ⟨a0', by linarith⟩
    have s2 := falls_from hG ht hr (hG.falls.nonneg ma) (hG.falls.anti.antitoneOn ma' ma h1)
    simp only [ha', ma.1.ne', if_false]
    linarith

lemma rng_wider {k : ℕ} {t : ℝ} (ht : At k t) {r r' : List (ℝ × ℝ)} (h : List.Forall₂ Wider r r')
    (hr : CopulasRows.Legal r) (hr' : CopulasRows.Legal r') :
    ∀ s, CopulasRows.Legal s → rng G.D G.tau k (r ++ s) t ≤ rng G.D G.tau k (r' ++ s) t := by
  have app : ∀ {a b : List (ℝ × ℝ)}, CopulasRows.Legal a → CopulasRows.Legal b →
      CopulasRows.Legal (a ++ b) := fun ha hb p hp => (List.mem_append.mp hp).elim (ha p) (hb p)
  induction h with
  | nil => exact fun s _ => le_rfl
  | @cons p q r r' hpq _ ih =>
    intro s hs
    have hq : CopulasRows.Legal (q :: s) := fun x hx => by
      rcases List.mem_cons.mp hx with rfl | hx
      · exact hr'.head
      · exact hs x hx
    have h1 := head_wider hG ht (p := p) (q := q) (r := r ++ s) (app hr hs)
      (fun x hx => by
        rcases List.mem_cons.mp hx with rfl | hx
        · exact hr'.head
        · exact app hr.tail hs x hx) hpq
    have h2 := ih hr.tail hr'.tail (q :: s) hq
    rw [rng_perm (List.perm_middle (a := q) (l₁ := r) (l₂ := s)),
      rng_perm (List.perm_middle (a := q) (l₁ := r') (l₂ := s))] at h2
    exact h1.trans h2

/-- The range from 0 to 1 says nothing. -/
lemma rng_free (k : ℕ) (r s : List (ℝ × ℝ)) (t : ℝ) :
    rng G.D G.tau k (r.map (fun _ => ((0 : ℝ), (1 : ℝ))) ++ s) t = rng G.D G.tau k s t := by
  induction r with
  | nil => rfl
  | cons p r ih =>
    simp only [List.map_cons, List.cons_append, rng, if_true, sub_zero, hG.falls.one, add_zero, ih]

omit hG in
lemma at_seen (hG : G.Good) {seen : List ℝ} (h : ∀ u ∈ seen, u ∈ Ioo (0 : ℝ) 1) :
    At seen.length (seen.map G.tau).sum := by
  rcases eq_or_ne seen [] with rfl | e
  · right; simp
  · left; exact hG.sum_tau_pos h e

/-- **Past the last point** of copulas.rst: with its ranges made larger a row is at least as likely. -/
theorem like_wider {seen : List ℝ} {r r' : List (ℝ × ℝ)} (hs : (⟨seen, r⟩ : Says).Legal)
    (hs' : (⟨seen, r'⟩ : Says).Legal) (h : List.Forall₂ Wider r r') :
    G.like ⟨seen, r⟩ ≤ G.like ⟨seen, r'⟩ := by
  have := rng_wider hG (at_seen hG hs.1) h hs.2 hs'.2 [] (fun _ h => by simp at h)
  simp only [List.append_nil] at this
  exact mul_le_mul_of_nonneg_left this (hG.prod_g_pos hs.1).le

/-- **Past the last point** of copulas.rst: a row is at most as likely as what it says of some of its
series, `s`, with the ranges `r` of the others left out. -/
theorem like_drop {seen : List ℝ} {q r s : List (ℝ × ℝ)} (hs : (⟨seen, q⟩ : Says).Legal)
    (h : q.Perm (r ++ s)) : G.like ⟨seen, q⟩ ≤ G.like ⟨seen, s⟩ := by
  have hl : CopulasRows.Legal (r ++ s) := fun p hp => hs.2 p (h.mem_iff.mpr hp)
  have w : List.Forall₂ Wider r (r.map fun _ => ((0 : ℝ), (1 : ℝ))) := by
    rw [List.forall₂_map_right_iff, List.forall₂_same]
    intro p hp
    obtain ⟨h1, h2, h3⟩ := hl p (List.mem_append_left _ hp)
    exact ⟨h1, h3⟩
  have := rng_wider hG (at_seen hG hs.1) w (fun p hp => hl p (List.mem_append_left _ hp))
    (fun p hp => by
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hp
      exact ⟨le_rfl, one_pos, le_rfl⟩) s (fun p hp => hl p (List.mem_append_right _ hp))
  rw [rng_free hG] at this
  refine mul_le_mul_of_nonneg_left ?_ (hG.prod_g_pos hs.1).le
  simp only
  rw [rng_perm h]; exact this

/-- One range alone has its length as its chance. -/
lemma like_length {p : ℝ × ℝ} (h : 0 ≤ p.1 ∧ p.1 < p.2 ∧ p.2 ≤ 1) :
    G.like ⟨[], [p]⟩ = p.2 - p.1 := by
  obtain ⟨a, b⟩ := p
  obtain ⟨h1, h2, h3⟩ := h
  simp only at h1 h2 h3
  have eb := hG.inv b ⟨by linarith, h3⟩
  simp only [Gen.like, List.map_nil, List.prod_nil, List.sum_nil, List.length_nil, rng, zero_add,
    one_mul, eb]
  split_ifs with ha
  · rw [ha]
  · rw [hG.inv a ⟨lt_of_le_of_ne h1 (Ne.symm ha), by linarith⟩]

/-- **Past the last point**: a row seen in no series is at most the length of the range of one. -/
theorem none_le_length {r : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) {p : ℝ × ℝ} (hp : p ∈ r) :
    G.like ⟨[], r⟩ ≤ p.2 - p.1 := by
  rw [← like_length hG (hr p hp)]
  refine like_drop hG (r := r.erase p) ⟨fun _ h => by simp at h, hr⟩ ?_
  exact (List.perm_cons_erase hp).trans (List.perm_append_singleton p (r.erase p)).symm

/-- **The mass of a window**: at least 1 less the mass outside, series by series. -/
theorem window_outside {r : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) :
    1 - (r.map fun p => 1 - (p.2 - p.1)).sum ≤ G.like ⟨[], r⟩ := by
  have e : ∀ r, G.like ⟨[], r⟩ = rng G.D G.tau 0 r 0 := fun r => by simp [Gen.like]
  have le : ∀ {p r}, CopulasRows.Legal (p :: r) → rng G.D G.tau 0 (p :: r) 0 ≤ p.2 - p.1 :=
    fun {p r} h => by rw [← e]; exact none_le_length hG h List.mem_cons_self
  rw [e]
  induction r with
  | nil => simp [rng, hG.zero]
  | cons p r ih =>
    have ih := ih hr.tail
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    have leg : ∀ a b : ℝ, 0 ≤ a → a < b → b ≤ 1 → CopulasRows.Legal ((a, b) :: r) :=
      fun a b x y z q hq => by
        rcases List.mem_cons.mp hq with rfl | hq
        · exact ⟨x, y, z⟩
        · exact hr.tail q hq
    have b0 : 0 < b := by linarith
    have up : rng G.D G.tau 0 r 0 - rng G.D G.tau 0 r (0 + G.tau b) ≤ 1 - b := by
      rcases h3.eq_or_lt with rfl | hb
      · simp [hG.falls.one]
      · have := le (leg b 1 b0.le hb le_rfl)
        simpa [rng, b0.ne', hG.falls.one] using this
    have low : (if a = 0 then 0 else rng G.D G.tau 0 r (0 + G.tau a)) ≤ a := by
      split_ifs with ha
      · exact ha.symm.le
      · have := le (leg 0 a le_rfl (lt_of_le_of_ne h1 (Ne.symm ha)) (by linarith))
        simpa [rng] using this
    simp only [List.map_cons, List.sum_cons, rng]
    linarith

/-- **The mass of a window** of two series, one of them turned: at least its limit `u - v`. -/
theorem window_side {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    u - v ≤ G.like ⟨[], [(0, u), (v, 1)]⟩ := by
  have := window_outside hG (r := [(0, u), (v, 1)]) fun p hp => by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl
    · exact ⟨le_rfl, hu.1, hu.2.le⟩
    · exact ⟨hv.1.le, hv.2, le_rfl⟩
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil] at this
  linarith

end

/-- **Past the last point**: a range up to `u` or less in one series and one from `v` or more in
another, whatever the rest says. From `x` on the row is at most the chance at `x` that the one is below
`u` and the other above `v`. -/
theorem none_far {G : ℝ → Gen} {t0 : ℝ} (good : ∀ θ ∈ Ici t0, (G θ).Good) (H : Rises G t0)
    {p q : ℝ × ℝ} {r r' : List (ℝ × ℝ)} (hr : CopulasRows.Legal r) (h : r.Perm (r' ++ [p, q])) {u v : ℝ}
    (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) (hp : p.2 ≤ u) (hq : v ≤ q.1) {x θ : ℝ}
    (hx : t0 ≤ x) (hθ : x ≤ θ) : (G θ).like ⟨[], r⟩ ≤ (G x).like ⟨[], [(0, u), (v, 1)]⟩ := by
  have g := good θ (hx.trans hθ)
  have lp := hr p (h.mem_iff.mpr (by simp))
  have lq := hr q (h.mem_iff.mpr (by simp))
  have two : CopulasRows.Legal [p, q] := fun s hs => by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl <;> assumption
  have big : CopulasRows.Legal [(0, u), (v, 1)] := fun s hs => by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl
    · exact ⟨le_rfl, hu.1, hu.2.le⟩
    · exact ⟨hv.1.le, hv.2, le_rfl⟩
  have no : ∀ w ∈ ([] : List ℝ), w ∈ Ioo (0 : ℝ) 1 := fun _ h => by simp at h
  refine (like_drop g ⟨no, hr⟩ h).trans ((like_wider g ⟨no, two⟩ ⟨no, big⟩ ?_).trans
    (corner_falls good H hu hv hx (mem_Ici.mpr (hx.trans hθ)) hθ))
  exact .cons ⟨lp.1, hp⟩ (.cons ⟨hq, lq.2.2⟩ .nil)

/-- **The mass of a window** open at the same side in every series: from `x` on at least what it is at
`x`. -/
theorem window_far {G : ℝ → Gen} {t0 : ℝ} (H : Rises G t0) {l : List ℝ}
    (hl : ∀ u ∈ l, u ∈ Ioo (0 : ℝ) 1) {x θ : ℝ} (hx : t0 ≤ x) (hθ : x ≤ θ) :
    (G x).like (allAbove l) ≤ (G θ).like (allAbove l) ∧
      (G x).like (allBelow l) ≤ (G θ).like (allBelow l) :=
  ⟨(H l hl).2 hx (mem_Ici.mpr (hx.trans hθ)) hθ, (H l hl).1 hx (mem_Ici.mpr (hx.trans hθ)) hθ⟩

/-! ## Seen in one series -/

section

variable {G : Gen} (hG : G.Good)
include hG

/-- **Past the last point**: a row seen at `u` is at most as likely as one range `[0, v]` that holds
the range `p` of one of its other series. -/
theorem one_low {u v : ℝ} {r : List (ℝ × ℝ)} (hu : u ∈ Ioo (0 : ℝ) 1) (hr : CopulasRows.Legal r)
    {p : ℝ × ℝ} (hp : p ∈ r) (hv : p.2 ≤ v) (hv1 : v ≤ 1) :
    G.like ⟨[u], r⟩ ≤ G.like ⟨[u], [(0, v)]⟩ := by
  obtain ⟨h1, h2, h3⟩ := hr p hp
  have s : ∀ w ∈ [u], w ∈ Ioo (0 : ℝ) 1 := fun w hw => by rw [List.mem_singleton.mp hw]; exact hu
  refine (like_drop hG (r := r.erase p) (s := [p]) ⟨s, hr⟩ ?_).trans
    (like_wider hG ⟨s, ?_⟩ ⟨s, ?_⟩ (.cons ⟨h1, hv⟩ .nil))
  · exact (List.perm_cons_erase hp).trans (List.perm_append_singleton p (r.erase p)).symm
  · intro q hq; rw [List.mem_singleton.mp hq]; exact ⟨h1, h2, h3⟩
  · intro q hq; rw [List.mem_singleton.mp hq]; exact ⟨le_rfl, by simp only; linarith, hv1⟩

/-- The same with a range `[v, 1]`. -/
theorem one_high {u v : ℝ} {r : List (ℝ × ℝ)} (hu : u ∈ Ioo (0 : ℝ) 1) (hr : CopulasRows.Legal r)
    {p : ℝ × ℝ} (hp : p ∈ r) (hv : v ≤ p.1) (hv0 : 0 ≤ v) :
    G.like ⟨[u], r⟩ ≤ G.like ⟨[u], [(v, 1)]⟩ := by
  obtain ⟨h1, h2, h3⟩ := hr p hp
  have s : ∀ w ∈ [u], w ∈ Ioo (0 : ℝ) 1 := fun w hw => by rw [List.mem_singleton.mp hw]; exact hu
  refine (like_drop hG (r := r.erase p) (s := [p]) ⟨s, hr⟩ ?_).trans
    (like_wider hG ⟨s, ?_⟩ ⟨s, ?_⟩ (.cons ⟨hv, h3⟩ .nil))
  · exact (List.perm_cons_erase hp).trans (List.perm_append_singleton p (r.erase p)).symm
  · intro q hq; rw [List.mem_singleton.mp hq]; exact ⟨h1, h2, h3⟩
  · intro q hq; rw [List.mem_singleton.mp hq]; exact ⟨hv0, by simp only; linarith, le_rfl⟩

/-- And at most 1. -/
theorem one_le_one {u : ℝ} {r : List (ℝ × ℝ)} (hu : u ∈ Ioo (0 : ℝ) 1) (hr : CopulasRows.Legal r) :
    G.like ⟨[u], r⟩ ≤ 1 := by
  have s : ∀ w ∈ [u], w ∈ Ioo (0 : ℝ) 1 := fun w hw => by rw [List.mem_singleton.mp hw]; exact hu
  have := like_drop hG (r := r) (s := []) ⟨s, hr⟩ (by simp)
  refine this.trans (le_of_eq ?_)
  simpa [Gen.like, rng] using CopulasGiven.whole hG hu

end

/-- **Past the last point**: the right sides of Lemma 8 do not rise. `d` is the distance. -/
theorem low_side_falls {a d : ℝ} (hd : 0 ≤ d) : Antitone fun θ : ℝ => Real.exp (-((θ + a) * d)) :=
  fun x y h => Real.exp_le_exp.mpr (by nlinarith)

/-- `c = 0` for the Joe (twice) and the Frank, 1 for the Clayton and `-2 log u` for the Gumbel. -/
theorem high_side_falls {c d : ℝ} (hc : 0 ≤ c) (hd : 0 ≤ d) :
    AntitoneOn (fun θ : ℝ => (1 + c / θ) * Real.exp (-(θ * d))) (Ioi 0) := by
  intro x hx y hy h
  have hx' : (0 : ℝ) < x := hx
  have hy' : (0 : ℝ) < y := hy
  have h1 : c / y ≤ c / x := div_le_div_of_nonneg_left hc hx' h
  have h2 : Real.exp (-(y * d)) ≤ Real.exp (-(x * d)) := Real.exp_le_exp.mpr (by nlinarith)
  have h3 : 0 ≤ c / x := div_nonneg hc hx'.le
  exact mul_le_mul (by linarith) h2 (Real.exp_pos _).le (by linarith)

end Surpyval.CopulasFar

#print axioms Surpyval.CopulasFar.like_wider
#print axioms Surpyval.CopulasFar.like_drop
#print axioms Surpyval.CopulasFar.none_le_length
#print axioms Surpyval.CopulasFar.none_far
#print axioms Surpyval.CopulasFar.window_outside
#print axioms Surpyval.CopulasFar.window_side
#print axioms Surpyval.CopulasFar.window_far
#print axioms Surpyval.CopulasFar.one_low
#print axioms Surpyval.CopulasFar.one_high
#print axioms Surpyval.CopulasFar.one_le_one
#print axioms Surpyval.CopulasFar.low_side_falls
#print axioms Surpyval.CopulasFar.high_side_falls
