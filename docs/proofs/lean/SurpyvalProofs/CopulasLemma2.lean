import SurpyvalProofs.CopulasFrank

/-!
# Lemma 2 in the page's own numbers

`docs/proofs/copulas.rst`, Lemma 2: the limits of `CopulasPowers.lean` are
`(k-1)! / k^k * γ^(1-k) * χ` and `γ ω`, with the sums `χ` and `ω` of the page.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

/-- How many ranges end at `u`, and how many start there: `a` and `b` of the page. -/
noncomputable def ending (u : ℝ) (r : List (ℝ × ℝ)) : ℕ := open Classical in r.countP fun p => p.2 = u
noncomputable def starting (u : ℝ) (r : List (ℝ × ℝ)) : ℕ :=
  open Classical in r.countP fun p => p.1 = u

/-- The alternating sum over the ranges that start at `u`. -/
noncomputable def alt (f : ℝ → ℝ) (b : ℕ) (t : ℝ) : ℝ :=
  ∑ j ∈ Finset.range (b + 1), (-1) ^ j * (b.choose j : ℝ) * f (t + j)

lemma alt_zero (f : ℝ → ℝ) (t : ℝ) : alt f 0 t = f t := by simp [alt]

/-- One more range that starts at `u`. -/
lemma alt_succ (f : ℝ → ℝ) (b : ℕ) (t : ℝ) : alt f (b + 1) t = alt f b t - alt f b (t + 1) := by
  have e1 : alt f b t = f t + ∑ j ∈ Finset.range (b + 1),
      (-1) ^ (j + 1) * (b.choose (j + 1) : ℝ) * f (t + (j + 1 : ℕ)) := by
    rw [alt, Finset.sum_range_succ' _ b]
    have : ∑ j ∈ Finset.range (b + 1), (-1) ^ (j + 1) * (b.choose (j + 1) : ℝ) * f (t + (j + 1 : ℕ))
        = ∑ j ∈ Finset.range b, (-1) ^ (j + 1) * (b.choose (j + 1) : ℝ) * f (t + (j + 1 : ℕ)) := by
      rw [Finset.sum_range_succ]; simp
    rw [this]; simp; ring
  rw [alt, Finset.sum_range_succ', e1, alt, add_comm, add_sub_assoc, ← Finset.sum_sub_distrib]
  congr 1
  · simp
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Nat.choose_succ_succ]
  have : t + ((j + 1 : ℕ) : ℝ) = t + 1 + j := by push_cast; ring
  rw [this]
  push_cast
  ring

/-- What the ranges that hold `u` make of a function of the number of times `tau u`. -/
theorem rng_alt {Φ : ℕ → ℝ → ℝ} {k : ℕ} {u : ℝ} (r : List (ℝ × ℝ)) (hr : ∀ p ∈ r, p.1 < p.2) (t : ℝ) :
    rng Φ flat k (r.map (place u)) t = alt (Φ k) (starting u r) (t + ending u r) := by
  classical
  induction r generalizing t with
  | nil => simp [rng, starting, ending, alt_zero]
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    have hab := hr (a, b) List.mem_cons_self
    simp only at hab
    have ih' := ih fun q hq => hr q (List.mem_cons_of_mem _ hq)
    by_cases ha : a = u
    · have hb : b ≠ u := by rw [← ha]; exact hab.ne'
      have e1 : starting u ((a, b) :: r) = starting u r + 1 := by
        simp [starting, ha]
      have e2 : ending u ((a, b) :: r) = ending u r := by simp [ending, hb]
      have pl : place u (a, b) = (1 / 2, 1) := by simp [place, ha, hb]
      rw [e1, e2, alt_succ, List.map_cons, pl]
      simp only [rng, flat_one, flat_half, add_zero, show ¬((1 : ℝ) / 2 = 0) by norm_num, ite_false]
      rw [ih', ih', add_right_comm]
    · have e1 : starting u ((a, b) :: r) = starting u r := by
        simp [starting, ha]
      by_cases hb : b = u
      · have e2 : ending u ((a, b) :: r) = ending u r + 1 := by
          simp [ending, hb]
        have pl : place u (a, b) = (0, 1 / 2) := by simp [place, ha, hb]
        rw [e1, e2, List.map_cons, pl]
        simp only [rng, flat_half, ite_true, sub_zero]
        rw [ih']; congr 1; push_cast; ring
      · have e2 : ending u ((a, b) :: r) = ending u r := by simp [ending, hb]
        have pl : place u (a, b) = (0, 1) := by simp [place, ha, hb]
        rw [e1, e2, List.map_cons, pl]
        simp only [rng, flat_one, add_zero, ite_true, sub_zero]
        rw [ih']

/-- `χ` of the page. -/
noncomputable def chi (k a b : ℕ) : ℝ :=
  ∑ j ∈ Finset.range (b + 1), (-1) ^ j * (b.choose j : ℝ) * ((k : ℝ) / (k + a + j)) ^ k

/-- `ω` of the page. -/
noncomputable def omega (a b : ℕ) : ℝ :=
  -∑ j ∈ Finset.range (b + 1), (-1) ^ j * (b.choose j : ℝ) * Real.log (a + j)

section Family

variable {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ)
include hG

/-- **Lemma 2** of copulas.rst, `k ≥ 1` series seen, all at `u`, and every range holds `u`: `a` of
them end there and `b` start there. The likelihood over `(k-1)! / k^k (θ / γ u)^(k-1) χ` tends to
1, and `0 < χ ≤ 1`. -/
theorem lemma2_seen {s : Says} (hs : s.Legal) (h0 : s.seen ≠ []) {u : ℝ} (hc : s.Can u) :
    0 < chi s.seen.length (ending u s.ranges) (starting u s.ranges) ∧
    chi s.seen.length (ending u s.ranges) (starting u s.ranges) ≤ 1 ∧
    Tendsto (fun θ => (G θ).like s / (((s.seen.length - 1).factorial / (s.seen.length : ℝ) ^ s.seen.length)
      * (θ / γ u) ^ (s.seen.length - 1)
      * chi s.seen.length (ending u s.ranges) (starting u s.ranges))) atTop (𝓝 1) := by
  have hu : u ∈ Ioo (0 : ℝ) 1 := by
    obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil _ h0
    rw [← hc.1 v hv]; exact hs.1 v hv
  have g0 := hG.gpos u hu
  have lim := seen_limit hG hs h0 hc
  have pos := seen_limit_pos hG hs h0 hc
  have legal := place_legal (u := u) (r := s.ranges) fun p hp => (hs.2 p hp).2.1
  set k := s.seen.length with hk
  have hk1 : 1 ≤ k := List.length_pos_iff.mpr h0
  have k0 : (0 : ℝ) < k := by exact_mod_cast hk1
  obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0)
  set a := ending u s.ranges
  set b := starting u s.ranges
  have f0 : (0 : ℝ) < (k - 1).factorial := by exact_mod_cast (k - 1).factorial_pos
  -- the limit in the page's numbers
  have e : rng (logs (γ u)) flat k (s.ranges.map (place u)) k
      = γ u * ((k - 1).factorial / (k : ℝ) ^ k) * chi k a b := by
    rw [rng_alt s.ranges fun p hp => (hs.2 p hp).2.1, alt, chi, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have : logs (γ u) k ((k : ℝ) + a + j) = γ u * (k - 1).factorial / ((k : ℝ) + a + j) ^ k := by
      rw [hm]; simp [logs]
    rw [this, div_pow]
    have := (pow_pos k0 k).ne'
    change (-1) ^ j * (b.choose j : ℝ) * _ = _
    field_simp
  have c0 : 0 < chi k a b := by
    rw [e] at pos
    have p1 : 0 < (γ u)⁻¹ ^ k := pow_pos (inv_pos.mpr g0) k
    have p2 : 0 < γ u * ((k - 1).factorial / (k : ℝ) ^ k) := by positivity
    exact (mul_pos_iff_of_pos_left p2).mp ((mul_pos_iff_of_pos_left p1).mp pos)
  refine ⟨c0, ?_, ?_⟩
  · -- the ranges make less of it than there is
    have le := rng_le (logs_chain (γ u)) flat_falls (logs_pos g0) _ legal hk1 (k : ℝ) k0
    rw [e] at le
    have v : logs (γ u) k (k : ℝ) = γ u * ((k - 1).factorial / (k : ℝ) ^ k) := by
      rw [hm]; simp [logs]; ring
    rw [v] at le
    have p2 : 0 < γ u * ((k - 1).factorial / (k : ℝ) ^ k) := by positivity
    nlinarith
  · rw [e] at lim
    have ne : (γ u)⁻¹ ^ k * (γ u * ((k - 1).factorial / (k : ℝ) ^ k) * chi k a b) ≠ 0 := by
      rw [e] at pos; exact pos.ne'
    have := lim.div_const ((γ u)⁻¹ ^ k * (γ u * ((k - 1).factorial / (k : ℝ) ^ k) * chi k a b))
    rw [div_self ne] at this
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with θ ht
    rw [div_div]
    congr 1
    have pk : (γ u)⁻¹ ^ k * γ u = (γ u)⁻¹ ^ (k - 1) := by
      rw [hm]; simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel, pow_succ]
      rw [mul_assoc, inv_mul_cancel₀ g0.ne', mul_one]
    calc θ ^ (k - 1) * ((γ u)⁻¹ ^ k * (γ u * ((k - 1).factorial / (k : ℝ) ^ k) * chi k a b))
        = θ ^ (k - 1) * ((γ u)⁻¹ ^ k * γ u) * ((k - 1).factorial / (k : ℝ) ^ k) * chi k a b := by ring
      _ = _ := by rw [pk, div_pow, inv_pow]; ring

/-- **Lemma 2** of copulas.rst, no series seen and ranges that share `u` only, `a` of them ending
there and `b` starting there, both at least 1: the likelihood over `γ u ω / θ` tends to 1, and
`ω > 0`. -/
theorem lemma2_none {r : List (ℝ × ℝ)} (hr : Legal r) {u : ℝ} (hu : Holds u r) (hn : ¬Room r) :
    1 ≤ ending u r ∧ 1 ≤ starting u r ∧ 0 < omega (ending u r) (starting u r) ∧
    Tendsto (fun θ => (G θ).like ⟨[], r⟩ / (γ u / θ * omega (ending u r) (starting u r))) atTop
      (𝓝 1) := by
  classical
  obtain ⟨a, b, rest, perm, hau, hub, pos, lim⟩ := touch_limit' hG hr hu hn
  have hr' : Legal ((a, u) :: (u, b) :: rest) := fun x hx => hr x (perm.mem_iff.mpr hx)
  have hu1 : u ∈ Ioo (0 : ℝ) 1 := ⟨hr'.head.1.trans_lt hau, hub.trans_le hr'.tail.head.2.2⟩
  have g0 := hG.gpos u hu1
  have hrest : ∀ p ∈ rest, p.1 < p.2 := fun p hp => (hr'.tail.tail p hp).2.1
  have c1 : ending u r = ending u rest + 1 := by
    simp only [ending]; rw [perm.countP_eq]; simp [hub.ne']
  have c2 : starting u r = starting u rest + 1 := by
    simp only [starting]; rw [perm.countP_eq]; simp [hau.ne]
  -- the limit in the page's numbers
  have e : rng (logs (γ u)) flat 0 (rest.map (place u)) 1
      - rng (logs (γ u)) flat 0 (rest.map (place u)) 2
      = γ u * omega (ending u r) (starting u r) := by
    rw [rng_alt rest hrest, rng_alt rest hrest]
    have s2 : (2 : ℝ) + ending u rest = 1 + ending u rest + 1 := by ring
    rw [s2, ← alt_succ, ← c2, alt, omega, ← Finset.sum_neg_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    have : (1 : ℝ) + ending u rest + j = (ending u r : ℝ) + j := by rw [c1]; push_cast; ring
    rw [this]; simp only [logs]; ring
  rw [e] at pos lim
  refine ⟨by omega, by omega, (mul_pos_iff_of_pos_left g0).mp pos, ?_⟩
  have := lim.div_const (γ u * omega (ending u r) (starting u r))
  rw [div_self pos.ne'] at this
  refine this.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with θ ht
  have := ht.ne'
  field_simp

end Family

end Surpyval.CopulasRows

#print axioms Surpyval.CopulasRows.lemma2_seen
#print axioms Surpyval.CopulasRows.lemma2_none
