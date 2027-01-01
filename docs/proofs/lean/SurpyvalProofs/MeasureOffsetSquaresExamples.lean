import SurpyvalProofs.MeasureOffsetSquaresBest

/-!
# A Weibull with an offset fitted by least squares: small examples

For the section "A Weibull with an offset" of `docs/proofs/other_measures.rst`: each of the three conclusions of Theorem 42 for three points, with a whole cover, so that its
conditions are seen to be met by something.

* `example_settled` (part 1): two cells show by numbers alone that no member has a sum of squares below 6/25. `example_ties`: the same for data with two points at one age,
  which are taken together (Theorem 40, part 4).
* `example_far`: numbers of Theorem 41a that bound `b` above, where the square at the pivot does not.
* `example_best` (part 2): five cells, of which one reaches no side, show that there is a best answer. The points lie on a Weibull, and `one_through_three` shows that it is the
  only one: two members with the same chances at the pivot, at an age before it and at one after it are the same. `example_best_near_E`: the same by four cells, one of them a
  cell of part 5, up to the side `s = 1`.
* `example_none` (part 3): one cell, at each member of which `S` falls as `s` rises, shows that there is none.
* `example_slopes`: the inequalities of `FallsByNumbers` and `RisesByNumbers` can be met, here in a cell of one point.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.MeasureOffsetSquares

set_option linter.unusedSectionVars false

/-! ## Three ages tell which Weibull it is -/

/-- `N s · (1 - s v)` rises with `s` for a point above the pivot, and falls in size for one below it. -/
lemma tilted_integrals {v u s r : ℝ} (hsr : s < r) :
    (0 ≤ v → v < u → r * u < 1 → N v u s * (1 - s * v) < N v u r * (1 - r * v)) ∧ (0 ≤ u → u < v → r * v < 1 → N u v r * (1 - r * v) < N u v s * (1 - s * v)) := by
  have p : ∀ {a c : ℝ}, 0 ≤ a → r * c < 1 → ∀ q ≤ r, ∀ t ∈ Icc a c, 0 < 1 - q * t := fun {a c} ha hc q hq t ht => by
    have t0 := ha.trans ht.1
    have := mul_le_mul_of_nonneg_right hq t0
    rcases le_total r 0 with k | k
    · linarith [mul_nonpos_of_nonpos_of_nonneg k t0]
    · linarith [mul_le_mul_of_nonneg_left ht.2 k]
  have c : ∀ {a c : ℝ}, 0 ≤ a → r * c < 1 → ∀ q ≤ r, ContinuousOn (fun t => 1 / (1 - q * t) * (1 - q * v)) (Icc a c) := fun ha hc q hq =>
    (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => (p ha hc q hq t ht).ne').mul continuousOn_const
  have e : ∀ a c q, N a c q * (1 - q * v) = ∫ t in a..c, 1 / (1 - q * t) * (1 - q * v) := fun a c q => (intervalIntegral.integral_mul_const _ _).symm
  have cross : ∀ q q' t : ℝ, 0 < 1 - q * t → 0 < 1 - q' * t →
      (1 / (1 - q * t) * (1 - q * v) ≤ 1 / (1 - q' * t) * (1 - q' * v) ↔ (q' - q) * (v - t) ≤ 0) ∧
        (1 / (1 - q * t) * (1 - q * v) < 1 / (1 - q' * t) * (1 - q' * v) ↔ (q' - q) * (v - t) < 0) := fun q q' t h h' => by
    rw [one_div_mul_eq_div, one_div_mul_eq_div, div_le_div_iff₀ h h', div_lt_div_iff₀ h h']
    constructor <;> constructor <;> intro k <;> nlinarith
  constructor
  · intro hv h hr
    rw [e, e]
    refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt h (c hv hr s hsr.le) (c hv hr r le_rfl) (fun t ht => ?_) ⟨u, right_mem_Icc.mpr h.le, ?_⟩
    · have ht := Ioc_subset_Icc_self ht
      exact (cross s r t (p hv hr s hsr.le t ht) (p hv hr r le_rfl t ht)).1.mpr (mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith [ht.1]))
    · have m := right_mem_Icc.mpr h.le
      exact (cross s r u (p hv hr s hsr.le u m) (p hv hr r le_rfl u m)).2.mpr (mul_neg_of_pos_of_neg (by linarith) (by linarith))
  · intro hu h hr
    rw [e, e]
    refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt h (c hu hr r le_rfl) (c hu hr s hsr.le) (fun t ht => ?_) ⟨u, left_mem_Icc.mpr h.le, ?_⟩
    · have ht := Ioc_subset_Icc_self ht
      exact (cross r s t (p hu hr r le_rfl t ht) (p hu hr s hsr.le t ht)).1.mpr (mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith [ht.2]))
    · have m := left_mem_Icc.mpr h.le
      exact (cross r s u (p hu hr r le_rfl u m) (p hu hr s hsr.le u m)).2.mpr (mul_neg_of_neg_of_pos (by linarith) (by linarith))

/-- **Two points of the box with the same chances above 0 at three ages are one**: at the pivot, at an age before it (`u₁ > v`) and at one after it (`u₃ < v`). -/
theorem one_through_three {v u₁ u₃ b l s b' l' s' : ℝ} (h3 : 0 ≤ u₃) (h : u₃ < v) (h1 : v < u₁) (hl : 0 < l) (hl' : 0 < l') (hs : 0 ≤ s) (hs' : 0 ≤ s')
    (r : s * u₁ < 1) (r' : s' * u₁ < 1) (e1 : chance v u₁ b l s = chance v u₁ b' l' s') (e2 : chance v v b l s = chance v v b' l' s')
    (e3 : chance v u₃ b l s = chance v u₃ b' l' s') : b = b' ∧ l = l' ∧ s = s' := by
  have v0 := h3.trans_lt h
  have rv := (mul_le_mul_of_nonneg_left h1.le hs).trans_lt r
  have rv' := (mul_le_mul_of_nonneg_left h1.le hs').trans_lt r'
  have r3 := (mul_le_mul_of_nonneg_left h.le hs).trans_lt rv
  have r3' := (mul_le_mul_of_nonneg_left h.le hs').trans_lt rv'
  rw [chance_level rv, chance_level rv'] at e2
  have eb := G_mono.injective e2
  subst eb
  rw [chance_in r, chance_in r'] at e1
  rw [chance_in r3, chance_in r3', N_turned, N_turned (s := s')] at e3
  have e1 := G_mono.injective e1
  have e3 := G_mono.injective e3
  have pos : ∀ {a c s : ℝ}, 0 ≤ a → a < c → s * c < 1 → 0 < N a c s := fun ha hc hs => by
    have := (power_rises 0 ha hc hs hs).1; simpa [N] using this
  -- two different `s` cannot be
  have no : ∀ {l l' s s' : ℝ}, 0 < l → 0 < l' → s * u₁ < 1 → s' * u₁ < 1 → s * v < 1 → s' * v < 1 → l * N v u₁ s = l' * N v u₁ s' → l * N u₃ v s = l' * N u₃ v s' →
      ¬s < s' := fun {l l' s s'} hl hl' r r' rv rv' e1 e3 lt => by
    have a := mul_lt_mul_of_pos_left ((tilted_integrals (v := v) (u := u₁) lt).1 v0.le h1 r') hl
    have c := mul_lt_mul_of_pos_left ((tilted_integrals (v := v) (u := u₃) lt).2 h3 h rv') hl'
    have a : l' * N v u₁ s' * (1 - s * v) < l * N v u₁ s' * (1 - s' * v) := by rw [← e1]; linarith
    have c : l * N u₃ v s * (1 - s' * v) < l' * N u₃ v s * (1 - s * v) := by rw [e3]; linarith
    have a : l' * (1 - s * v) < l * (1 - s' * v) := lt_of_mul_lt_mul_left (by linarith) (pos v0.le h1 r').le
    have c : l * (1 - s' * v) < l' * (1 - s * v) := lt_of_mul_lt_mul_left (by linarith) (pos h3 h rv).le
    linarith
  have f1 : l * N v u₁ s = l' * N v u₁ s' := by linarith
  have f3 : l * N u₃ v s = l' * N u₃ v s' := by linarith
  have es : s = s' := le_antisymm (not_lt.mp (no hl' hl r' r rv' rv f1.symm f3.symm)) (not_lt.mp (no hl hl' r r' rv rv' f1 f3))
  subst es
  exact ⟨rfl, mul_right_cancel₀ (pos v0.le h1 r).ne' f1, rfl⟩

/-! ## A cover that settles a number -/

/-- `G (log (log a)) = 1 - 1 / a`. -/
lemma G_log_log {a : ℝ} (h : 1 < a) : G (log (log a)) = 1 - 1 / a := by
  rw [G, exp_log (log_pos h), exp_neg, exp_log (one_pos.trans h), one_div]

/-- The ages 1, 2 and 3 with the weights 1. -/
def ages : Fin 3 → ℝ := ![1, 2, 3]

/-- At them the chances 1, 1/2 and 0: out of order, so that no law is near all three. -/
noncomputable def downwards : Fin 3 → ℝ := ![1, 1 / 2, 0]

lemma three_points {p : Fin 3 → ℝ} (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) : Points 1 3 ages (fun _ => 1) p 1 where
  start := by norm_num
  last i := by fin_cases i <;> norm_num [ages]
  weight _ := one_pos
  chance := hp
  pivot := by norm_num [ages]

lemma three_shares : (fun i => share 1 3 (ages i)) = ![1, 1 / 2, 0] := by
  ext i; fin_cases i <;> norm_num [share, ages]

/-- Two cells, one for the `b` up to `log (log 2)` and one for those from there, each with every `λ` from 0 to infinity and every `s` from 0 to 1. -/
noncomputable def halves : Fin 2 → Cell := ![⟨log (log (100 / 99)), log (log 2), 0, ⊤, 0, 1⟩, ⟨log (log 2), log (log 100), 0, ⊤, 0, 1⟩]

lemma halves_ends : G (log (log (100 / 99))) = 1 / 100 ∧ G (log (log 2)) = 1 / 2 ∧ G (log (log 100)) = 99 / 100 := by
  refine ⟨?_, ?_, ?_⟩ <;> rw [G_log_log (by norm_num)] <;> norm_num

lemma halves_cover : Covers halves (log (log (100 / 99))) (log (log 100)) := by
  intro b l s hb hl h0 h1
  rcases le_total b (log (log 2)) with q | q
  · exact ⟨0, ⟨hb.1, q⟩, ⟨hl.le, le_top⟩, h0.le, h1.le⟩
  · exact ⟨1, ⟨q, hb.2⟩, ⟨hl.le, le_top⟩, h0.le, h1.le⟩

/-- The number of each is at least 1/4, with any weight at the pivot. -/
lemma halves_numbers {w : Fin 3 → ℝ} (w0 : w 0 = 1) (w1 : 0 < w 1) (w2 : w 2 = 1) (j : Fin 2) : ∃ n, CellNumber ![1, 1 / 2, 0] w downwards 1 (halves j) n ∧ 1 / 4 ≤ n := by
  obtain ⟨-, g2, -⟩ := halves_ends
  have wn : ∀ i, 0 ≤ w i := fun i => by fin_cases i; exacts [by simp [w0], w1.le, by simp [w2]]
  refine ⟨_, .corners, ?_⟩
  fin_cases j
  · -- the point at the age 1: its chance is at most 1/2
    refine le_trans ?_ (Finset.single_le_sum (fun i _ => mul_nonneg (wn i) (sq_nonneg _)) (Finset.mem_univ (0 : Fin 3)))
    have e : high (1 / 2) 1 (halves 0) = 1 / 2 := by
      rw [high, ite_eq_left (by norm_num)]
      change chance (1 / 2) 1 (log (log 2)) 0 0 = 1 / 2
      rw [chance_in (by norm_num), zero_mul, sub_zero, g2]
    have l : (1 / 2 : ℝ) ≤ max 0 (max (low (1 / 2) 1 (halves 0) - downwards 0)
        (downwards 0 - high (1 / 2) 1 (halves 0))) := by
      refine le_max_of_le_right (le_max_of_le_right ?_)
      rw [e]; norm_num [downwards]
    have := pow_le_pow_left₀ (by norm_num) l 2
    rw [w0, one_mul]
    exact le_trans (by norm_num) this
  · -- the point at the age 3: its chance is at least 1/2
    refine le_trans ?_ (Finset.single_le_sum (fun i _ => mul_nonneg (wn i) (sq_nonneg _)) (Finset.mem_univ (2 : Fin 3)))
    have e : low (1 / 2) 0 (halves 1) = 1 / 2 := by
      rw [low, ite_eq_right (by norm_num)]
      change chance (1 / 2) 0 (log (log 2)) 0 0 = 1 / 2
      rw [chance_in (by norm_num), zero_mul, sub_zero, g2]
    have l : (1 / 2 : ℝ) ≤ max 0 (max (low (1 / 2) 0 (halves 1) - downwards 2)
        (downwards 2 - high (1 / 2) 0 (halves 1))) := by
      refine le_max_of_le_right (le_max_of_le_left ?_)
      rw [e]; norm_num [downwards]
    have := pow_le_pow_left₀ (by norm_num) l 2
    rw [w2, one_mul]
    exact le_trans (by norm_num) this

lemma halves_inside (j : Fin 2) : (halves j).InBox := by fin_cases j <;> exact ⟨le_rfl, le_rfl, le_rfl⟩

/-- **A whole cover, by numbers alone** (Theorem 42, part 1, by `settled_by_numbers`). Two cells show that no Weibull with an offset below 1 has a sum of squares below 6/25
at the ages 1, 2 and 3 with the chances 1, 1/2 and 0. -/
theorem example_settled : ∀ θ ∈ members 1, 6 / 25 ≤ squares ages (fun _ => 1) downwards θ.1 θ.2.1 θ.2.2 := by
  obtain ⟨g1, -, g3⟩ := halves_ends
  have pts : Points 1 3 ages (fun _ => 1) downwards 1 := three_points fun i => by fin_cases i <;> norm_num [downwards]
  refine ((settled_by_numbers (f := 6 / 25) pts three_shares.symm halves_inside halves_cover (Or.inl ?_) (Or.inl ?_)).1 fun j => ?_).1
  · simp only [g1, downwards]; norm_num
  · simp only [g3, downwards]; norm_num
  · obtain ⟨n, hn, le⟩ := halves_numbers (w := fun _ => 1) rfl one_pos rfl j
    exact ⟨n, hn, by linarith⟩

/-- Four units at the ages 1, 2, 2 and 3. -/
def tiedAges : Fin 4 → ℝ := ![1, 2, 2, 3]

/-- With the chances 1, 1/4, 3/4 and 0. -/
noncomputable def tiedChances : Fin 4 → ℝ := ![1, 1 / 4, 3 / 4, 0]

/-- **The same with two points at one age** (Theorem 40, part 4, by `settled_for_the_data`). Taken together the two at the age 2 have the weight 2 and the chance 1/2, and the
fixed sum is 1/8. So the two cells show that no Weibull with an offset below 1 has a sum of squares of these four points below 1/8 + 1/4. -/
theorem example_ties : ∀ θ ∈ members 1, 1 / 8 + 1 / 4 ≤ squares tiedAges (fun _ => 1) tiedChances θ.1 θ.2.1 θ.2.2 := by
  obtain ⟨g1, -, g3⟩ := halves_ends
  set of : Fin 4 → Fin 3 := ![0, 1, 1, 2] with hof
  have W : weightOf of (fun _ => 1) = ![1, 2, 1] := by
    ext i; rw [weightOf, Finset.sum_filter, Fin.sum_univ_four]; fin_cases i <;> simp [hof]
    norm_num
  have P : meanOf of (fun _ => 1) tiedChances = downwards := by
    ext i; rw [meanOf, W]; fin_cases i <;> simp [Finset.sum_filter, Fin.sum_univ_four, hof, tiedChances, downwards]
    norm_num
  have R : restOf of (fun _ => 1) tiedChances = 1 / 8 := by
    rw [restOf, P, Fin.sum_univ_four]; simp only [hof, tiedChances, downwards, Matrix.cons_val]; norm_num
  have pts : Points 1 3 tiedAges (fun _ => 1) tiedChances 1 :=
    { start := by norm_num
      last := fun i => by fin_cases i <;> norm_num [tiedAges]
      weight := fun _ => one_pos
      chance := fun i => by fin_cases i <;> norm_num [tiedChances]
      pivot := by norm_num [tiedAges] }
  refine ((settled_for_the_data (x := ages) (of := of) (k := 1) pts (fun i => ?_) (fun j => ?_) W.symm P.symm R.symm rfl three_shares.symm halves_inside halves_cover
    (Or.inl ?_) (Or.inl ?_)).1 fun j => ?_).1
  · fin_cases i
    exacts [⟨0, rfl⟩, ⟨1, rfl⟩, ⟨3, rfl⟩]
  · fin_cases j <;> simp [hof, tiedAges, ages]
  · simp only [g1, downwards, Matrix.cons_val]; norm_num
  · simp only [g3, downwards, Matrix.cons_val]; norm_num
  · obtain ⟨n, hn, le⟩ := halves_numbers (w := ![1, 2, 1]) rfl (by norm_num) rfl j
    exact ⟨n, hn, by linarith⟩

/-! ## Laws far out -/

/-- The number of steep laws is at least the square of any one point. -/
lemma one_before {n m : ℕ} {u w p : Fin n → ℝ} {Λ a a' : ℝ} (hw : ∀ i, 0 ≤ w i) (j : Fin n) (hj : j.val < m) :
    w j * max 0 (p j - G (-Λ * (u j - placeAt u (m - 1)) - a)) ^ 2 ≤ steepNumber u w p Λ m a a' :=
  le_add_of_le_of_nonneg (Finset.single_le_sum (f := fun j => w j * max 0 (p j - G (-Λ * (u j - placeAt u (m - 1)) - a)) ^ 2)
    (fun _ _ => mul_nonneg (hw _) (sq_nonneg _)) (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hj⟩)) (Finset.sum_nonneg fun _ _ => mul_nonneg (hw _) (sq_nonneg _))

lemma one_after {n m : ℕ} {u w p : Fin n → ℝ} {Λ a a' : ℝ} (hw : ∀ i, 0 ≤ w i) (i : Fin n) (hi : ¬i.val < m) :
    w i * max 0 (G (Λ * (placeAt u m - u i) + a') - p i) ^ 2 ≤ steepNumber u w p Λ m a a' :=
  le_add_of_nonneg_of_le (Finset.sum_nonneg fun _ _ => mul_nonneg (hw _) (sq_nonneg _))
    (Finset.single_le_sum (f := fun i => w i * max 0 (G (Λ * (placeAt u m - u i) + a') - p i) ^ 2) (fun _ _ => mul_nonneg (hw _) (sq_nonneg _))
      (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩))

/-- **The numbers of Theorem 41a can be above a given one.** The shares 2/3, 1/3 and 0 with the chances 1/2, 1/2 and 1, and the last point as the pivot. As its chance is 1,
its square is as small as one likes for large `b`, and shows nothing. But with `Λ = 6` the number of part 1 is above 1/100, and so is that of part 2 for `B = 6 log 3`. So
`S > 1/100` at every member with `b` above that. -/
theorem example_far : HighByNumbers ![2 / 3, 1 / 3, 0] (fun _ => 1) ![1 / 2, 1 / 2, 1] 2 (1 / 100) (6 * log 3) := by
  have e1 : exp (-1) < 37 / 100 := by have := exp_neg_one_lt_d9; linarith
  have G0 : 63 / 100 < G 0 := by rw [G, exp_zero]; linarith
  have G1 : G (-1) < 37 / 100 := by rw [G]; have := add_one_le_exp (-exp (-1)); linarith
  have up : ∀ {z : ℝ}, 0 ≤ z → 1 / 100 < (1 : ℝ) * max 0 (G z - 1 / 2) ^ 2 := fun hz => by
    have := G0.trans_le (G_mono.monotone hz)
    rw [max_eq_right (by linarith)]; nlinarith
  have down : ∀ {z : ℝ}, z ≤ -1 → 1 / 100 < (1 : ℝ) * max 0 (1 / 2 - G z) ^ 2 := fun hz => by
    have := (G_mono.monotone hz).trans_lt G1
    rw [max_eq_right (by linarith)]; nlinarith
  refine Or.inr ⟨6, _, ⟨3, Equiv.refl _, ?_, rfl⟩, ?_, ?_⟩
  · refine Fin.antitone_iff_succ_le.mpr fun i => ?_
    fin_cases i <;> norm_num
  · set u : Fin 3 → ℝ := ![2 / 3, 1 / 3, 0] with hu
    set p : Fin 3 → ℝ := ![1 / 2, 1 / 2, 1] with hp
    have before : ∀ {m : ℕ} {a a' : ℝ}, 0 < m → -6 * (2 / 3 - placeAt u (m - 1)) - a ≤ -1 → 1 / 100 < steepNumber u (fun _ => 1) p 6 m a a' := fun hm hz =>
      (down hz).trans_le (one_before (u := u) (p := p) (Λ := 6) (fun _ => zero_le_one) 0 hm)
    have after : ∀ {m : ℕ} {a a' : ℝ} (i : Fin 3), p i = 1 / 2 → ¬i.val < m → 0 ≤ 6 * (placeAt u m - u i) + a' → 1 / 100 < steepNumber u (fun _ => 1) p 6 m a a' :=
      fun i hi hm hz => (up hz).trans_le (hi ▸ one_after (u := u) (p := p) (Λ := 6) (fun _ => zero_le_one) i hm)
    refine (Finset.lt_inf'_iff _).mpr fun m hm => ?_
    have hm := Finset.mem_range.mp hm
    change _ < min (steepNumber u (fun _ => 1) p 6 m (halfGap u 6 m) 0) (steepNumber u (fun _ => 1) p 6 m 0 (halfGap u 6 m))
    interval_cases m
    · have d : halfGap u 6 0 = 0 := by simp [halfGap]
      rw [d, min_self]
      exact after 0 rfl (by simp) (by simp [placeAt])
    · have d : halfGap u 6 1 = 1 := by norm_num [halfGap, placeAt, hu]
      rw [d]
      exact lt_min (before one_pos (by norm_num [placeAt, hu])) (after 1 rfl (by simp) (by norm_num [placeAt]))
    · have d : halfGap u 6 2 = 1 := by norm_num [halfGap, placeAt, hu]
      rw [d]
      exact lt_min (before two_pos (by norm_num [placeAt, hu])) (before two_pos (by norm_num [placeAt, hu]))
    · have d : halfGap u 6 3 = 0 := by simp [halfGap]
      rw [d, min_self]
      exact before three_pos (by norm_num [placeAt, hu])
  · refine lt_of_lt_of_le ?_ (Finset.single_le_sum (fun i _ => by positivity) (Finset.mem_univ (0 : Fin 3)))
    have e : lowFar 0 (2 / 3) 6 (6 * log 3) = G 0 := by
      have n : N 0 (2 / 3) 1 = log 3 := by rw [N_closed one_ne_zero (by norm_num) (by norm_num)]; norm_num
      rw [lowFar, ite_eq_left (by norm_num), n, max_eq_right (log_nonneg (by norm_num)), sub_self]
    change _ < (1 : ℝ) * max 0 (lowFar 0 (2 / 3) 6 (6 * log 3) - 1 / 2) ^ 2
    rw [e]; exact up le_rfl

/-! ## A cover that shows a best answer -/

/-- At the ages 1, 2 and 3 the chances of the Weibull with the offset 0, the scale 1 and the shape 1. -/
noncomputable def onALaw : Fin 3 → ℝ := fun i => offsetWeibull 0 1 1 (ages i)

lemma law_points : Points 1 3 ages (fun _ => 1) onALaw 1 := three_points fun i => by
  have := chance_of_law (x := ages i) (β := 1) (show (1 : ℝ) < 3 by norm_num) (show (1 : ℝ) < 2 by norm_num) (show (0 : ℝ) ≤ 1 by norm_num) one_pos
  rw [onALaw, ← this]; exact ⟨chance_from_zero, chance_lt_one.le⟩

/-- The place of the law in the box. -/
lemma law_place (i : Fin 3) : onALaw i = chance (1 / 2) ((![1, 1 / 2, 0] : Fin 3 → ℝ) i) (log 2) (2 / 3) (2 / 3) := by
  have := chance_of_law (x := ages i) (β := 1) (show (1 : ℝ) < 3 by norm_num) (show (1 : ℝ) < 2 by norm_num) (show (0 : ℝ) ≤ 1 by norm_num) one_pos
  rw [onALaw, ← this, congrFun three_shares i]
  norm_num [share]

lemma law_pivot : PivotAbove (fun _ => 1) onALaw 1 0 (log 2 - 1) (log 2 + 1) := by
  have g : onALaw 1 = G (log 2) := by rw [law_place]; exact chance_level (by norm_num)
  refine pivot_above one_pos ?_ ?_ (by positivity) (by positivity) <;> rw [g] <;> exact G_mono.monotone (by linarith)

/-- Where `S` is 0 the law is that one. -/
lemma only_the_law {b l s : ℝ} (hl : 0 < l) (h0 : 0 < s) (h1 : s < 1) (hS : squaresAt (fun i => share 1 3 (ages i)) (fun _ => 1) onALaw 1 b l s ≤ 0) :
    l = 2 / 3 ∧ s = 2 / 3 := by
  have z := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (law_points.weight i).le (sq_nonneg _)).mp (le_antisymm hS (squaresAt_nonneg law_points.shares _ _ _))
  have e : ∀ i, chance (1 / 2) ((![1, 1 / 2, 0] : Fin 3 → ℝ) i) b l s = chance (1 / 2) ((![1, 1 / 2, 0] : Fin 3 → ℝ) i) (log 2) (2 / 3) (2 / 3) := fun i => by
    have k := z i (Finset.mem_univ i)
    rw [one_mul, sq_eq_zero_iff, sub_eq_zero, law_place, three_shares] at k
    exact k
  exact (one_through_three (v := 1 / 2) (u₁ := 1) (u₃ := 0) le_rfl (by norm_num) (by norm_num) hl (by norm_num) h0.le (by norm_num) (by linarith) (by norm_num)
    (e 0) (e 1) (e 2)).2

/-- **A cover of the kind of Theorem 42, part 2.** The points lie on a member, so with `f = 0` some member has an `S` of at most `f`. Five cells cover the box: the sides
`λ ≤ 1/3`, `λ ≥ 1`, `s ≤ 1/3` and `s ≥ 5/6`, each with `S > 0` at each of its members, and a cell between them that reaches no side. So there is a best answer. -/
theorem example_best : ∃ θ ∈ members 1, ∀ θ' ∈ members 1,
    squares ages (fun _ => 1) onALaw θ.1 θ.2.1 θ.2.2 ≤ squares ages (fun _ => 1) onALaw θ'.1 θ'.2.1 θ'.2.2 := by
  set b := log 2 with hb
  set cell : Fin 5 → Cell := ![⟨b - 1, b + 1, 0, (1 / 3 : ℝ), 0, 1⟩, ⟨b - 1, b + 1, 1, ⊤, 0, 1⟩, ⟨b - 1, b + 1, 0, ⊤, 0, 1 / 3⟩, ⟨b - 1, b + 1, 0, ⊤, 5 / 6, 1⟩,
    ⟨b - 1, b + 1, 1 / 3, (1 : ℝ), 1 / 3, 5 / 6⟩] with hcell
  refine offset_best_by_cells (cell := cell) (f := 0) (b0 := b - 1) (b1 := b + 1) law_points (above_by_the_pivot law_points.shares law_pivot) ?_
    ⟨(0, 1, 1), ⟨one_pos, one_pos, one_pos⟩, ?_⟩ ?_
  · intro b' l s hb' hl h0 h1
    rcases le_total l (1 / 3) with q | q
    · exact ⟨0, hb', ⟨hl.le, WithTop.coe_le_coe.mpr q⟩, h0.le, h1.le⟩
    rcases le_total 1 l with q' | q'
    · exact ⟨1, hb', ⟨q', le_top⟩, h0.le, h1.le⟩
    rcases le_total s (1 / 3) with r | r
    · exact ⟨2, hb', ⟨hl.le, le_top⟩, h0.le, r⟩
    rcases le_total (5 / 6) s with r' | r'
    · exact ⟨3, hb', ⟨hl.le, le_top⟩, r', h1.le⟩
    · exact ⟨4, hb', ⟨q, WithTop.coe_le_coe.mpr q'⟩, r, r'⟩
  · exact (Finset.sum_eq_zero fun i _ => by simp [onALaw]).le
  · intro j hj b' l s hl h0 h1 hq
    by_contra hn
    obtain ⟨el, es⟩ := only_the_law hl h0 h1 (not_lt.mp hn)
    subst el es
    obtain ⟨-, ⟨l0, l1⟩, s0, s1⟩ := hq
    fin_cases j
    · have l1 := WithTop.coe_le_coe.mp l1
      norm_num at l1
    · have l0 : (1 : ℝ) ≤ 2 / 3 := l0
      norm_num at l0
    · have s1 : (2 / 3 : ℝ) ≤ 1 / 3 := s1
      norm_num at s1
    · have s0 : (5 / 6 : ℝ) ≤ 2 / 3 := s0
      norm_num at s0
    · rcases hj with k | k | k | k
      · have k : (1 / 3 : ℝ) ≤ 0 := k
        norm_num at k
      · exact absurd k (WithTop.coe_ne_top (a := (1 : ℝ)))
      · have k : (1 / 3 : ℝ) ≤ 0 := k
        norm_num at k
      · have k : (1 : ℝ) ≤ 5 / 6 := k
        norm_num at k

/-- **The same with a cell of part 5.** The chance plotted at `E = 1` is above 0. So nothing is asked of the cell with `λ` from 1/3 to 5/6 and `s` from 1/3 up to 1, which
holds the best law and reaches the side `s = 1`; and three cells more are enough. -/
theorem example_best_near_E : ∃ θ ∈ members 1, ∀ θ' ∈ members 1,
    squares ages (fun _ => 1) onALaw θ.1 θ.2.1 θ.2.2 ≤ squares ages (fun _ => 1) onALaw θ'.1 θ'.2.1 θ'.2.2 := by
  set b := log 2 with hb
  set cell : Fin 4 → Cell := ![⟨b - 1, b + 1, 0, (1 / 3 : ℝ), 0, 1⟩, ⟨b - 1, b + 1, 5 / 6, ⊤, 0, 1⟩, ⟨b - 1, b + 1, 0, ⊤, 0, 1 / 3⟩,
    ⟨b - 1, b + 1, 1 / 3, (5 / 6 : ℝ), 1 / 3, 1⟩] with hcell
  refine offset_best_near_E (cell := cell) (f := 0) (b0 := b - 1) (b1 := b + 1) law_points (above_by_the_pivot law_points.shares law_pivot) ?_
    ⟨(0, 1, 1), ⟨one_pos, one_pos, one_pos⟩, ?_⟩ ?_
  · intro b' l s hb' hl h0 h1
    rcases le_total l (1 / 3) with q | q
    · exact ⟨0, hb', ⟨hl.le, WithTop.coe_le_coe.mpr q⟩, h0.le, h1.le⟩
    rcases le_total (5 / 6) l with q' | q'
    · exact ⟨1, hb', ⟨q', le_top⟩, h0.le, h1.le⟩
    rcases le_total s (1 / 3) with r | r
    · exact ⟨2, hb', ⟨hl.le, le_top⟩, h0.le, r⟩
    · exact ⟨3, hb', ⟨q, WithTop.coe_le_coe.mpr q'⟩, r, h1.le⟩
  · exact (Finset.sum_eq_zero fun i _ => by simp [onALaw]).le
  · intro j _
    by_cases last : j = 3
    · subst last
      refine Or.inr ⟨⟨0, rfl, ?_⟩, show (0 : ℝ) < 1 / 3 by norm_num, WithTop.coe_lt_coe.mpr (show (5 / 6 : ℝ) < 1 by norm_num), show (0 : ℝ) < 1 / 3 by norm_num⟩
      norm_num [onALaw, offsetWeibull, ages]
    refine Or.inl fun b' l s hl h0 h1 hq => ?_
    by_contra hn
    obtain ⟨el, es⟩ := only_the_law hl h0 h1 (not_lt.mp hn)
    subst el es
    obtain ⟨-, ⟨l0, l1⟩, s0, s1⟩ := hq
    fin_cases j
    · have l1 := WithTop.coe_le_coe.mp l1
      norm_num at l1
    · have l0 : (5 / 6 : ℝ) ≤ 2 / 3 := l0
      norm_num at l0
    · have s1 : (2 / 3 : ℝ) ≤ 1 / 3 := s1
      norm_num at s1
    · exact last rfl

/-! ## A cover that shows that there is none -/

/-- The ages 1/2, 1 and 2: before, at and after `E = 1`. -/
noncomputable def earlyAges : Fin 3 → ℝ := ![1 / 2, 1, 2]

/-- With the chances 0, 0 and 1/2. -/
noncomputable def flatStart : Fin 3 → ℝ := ![0, 0, 1 / 2]

/-- **A cover of the kind of Theorem 42, part 3.** At the ages 1/2, 1 and 2, with `E = 1`, and the chances 0, 0 and 1/2, a Weibull with the offset 1 passes through all
three, `f = 0`. One cell covers the box, and at each of its members `S` falls as `s` rises. So for every member, a Weibull with an offset below 1, there is a better one. -/
theorem example_none : ∀ θ ∈ members 1, ∃ θ' ∈ members 1,
    squares earlyAges (fun _ => 1) flatStart θ'.1 θ'.2.1 θ'.2.2 < squares earlyAges (fun _ => 1) flatStart θ.1 θ.2.1 θ.2.2 := by
  have pts : Points 1 2 earlyAges (fun _ => 1) flatStart 2 :=
    { start := by norm_num
      last := fun i => by fin_cases i <;> norm_num [earlyAges]
      weight := fun _ => one_pos
      chance := fun i => by fin_cases i <;> norm_num [flatStart]
      pivot := by norm_num [earlyAges] }
  have sh : (fun i => share 1 2 (earlyAges i)) = ![3 / 2, 1, 0] := by ext i; fin_cases i <;> norm_num [share, earlyAges]
  have g2 : G (log (log 2)) = 1 / 2 := by rw [G_log_log (by norm_num)]; norm_num
  have l2 : 0 < log 2 := log_pos (by norm_num)
  refine offset_none_by_cells (cell := fun _ : Unit => ⟨log (log 2) - 1, log (log 2) + 1, 0, ⊤, 0, 1⟩) (f := 0) (b0 := log (log 2) - 1) (b1 := log (log 2) + 1) pts ?_
    (fun b l s hb hl h0 h1 => ⟨(), hb, ⟨hl.le, le_top⟩, h0.le, h1.le⟩) (Or.inr ⟨1 / log 2, 1, by positivity, one_pos, ?_⟩) fun _ => Or.inr (Or.inr ?_)
  · refine above_by_the_pivot pts.shares (pivot_above one_pos ?_ ?_ (by positivity) (by positivity)) <;> simp only [flatStart, Matrix.cons_val] <;> rw [← g2] <;>
      exact G_mono.monotone (by linarith)
  · have e : ∀ i, offsetWeibull 1 (1 / log 2) 1 (earlyAges i) = flatStart i := fun i => by
      fin_cases i
      · norm_num [offsetWeibull, earlyAges, flatStart]
      · norm_num [offsetWeibull, earlyAges, flatStart]
      · have : exp (-log 2) = 1 / 2 := by rw [exp_neg, exp_log two_pos]; norm_num
        norm_num [offsetWeibull, earlyAges, flatStart, this]
    exact (Finset.sum_eq_zero fun i _ => by rw [e, sub_self]; ring).symm
  · intro b l s hl h0 h1 _
    rw [sh]
    filter_upwards [Ioo_mem_nhdsGT h1] with r hr
    simp only [squaresAt, Fin.sum_univ_three, flatStart, Matrix.cons_val]
    have a0 := never_rises (v := 0) (u := 3 / 2) le_rfl (by norm_num) one_pos b hl.le hr.1.le
    have a1 := (chance_falls_above (v := 0) (u := 1) (b := b) le_rfl one_pos hl.le le_rfl hr.1.le).2 (by linarith) (Or.inr ⟨hr.1, hl⟩)
    have a1 := pow_lt_pow_left₀ a1 chance_from_zero two_ne_zero
    rw [chance_level (by simp), chance_level (by simp)]
    linarith

/-- The numbers of `FallsByNumbers` and `RisesByNumbers` can be met: for a cell of one point, with a point of the data between `E` and the last age and the plotted chance 0
there, or 1. -/
theorem example_slopes : FallsByNumbers ![1 / 2, 0] (fun _ => 1) ![0, 1 / 2] 1 ⟨0, 0, 1, (1 : ℝ), 1 / 2, 1 / 2⟩ ∧
    RisesByNumbers ![1 / 2, 0] (fun _ => 1) ![1, 1 / 2] 1 ⟨0, 0, 1, (1 : ℝ), 1 / 2, 1 / 2⟩ := by
  set C : Cell := ⟨0, 0, 1, (1 : ℝ), 1 / 2, 1 / 2⟩ with hC
  have top : C.top = 1 := rfl
  have half : ∀ j, C.half j = 0 := fun j => by fin_cases j <;> norm_num [Cell.half, hC, top, Cell.top]
  have all : ∀ i, C.s1 * (![1 / 2, 0] : Fin 2 → ℝ) i < 1 := fun i => by fin_cases i <;> norm_num [hC]
  have fr : free ![1 / 2, 0] C = Finset.univ := Finset.filter_true_of_mem fun i _ => all i
  have cu : cut ![1 / 2, 0] C = ∅ := Finset.filter_false_of_mem fun i _ => not_not.mpr (all i)
  have n1 : 0 < N1 0 (1 / 2) (C.mid 2) := by
    have m : C.mid 2 = 1 / 2 := by norm_num [Cell.mid, hC]
    have := (power_rises 1 (v := 0) (u := 1 / 2) (s := C.mid 2) (r := C.mid 2) le_rfl (by norm_num) (by rw [m]; norm_num) (by rw [m]; norm_num)).1
    simpa [N1] using this
  have l1 : C.mid 1 = 1 := by norm_num [Cell.mid, hC, Cell.top]
  have slope : ∀ q : ℝ, slopeAt ![1 / 2, 0] (fun _ => 1) ![q, 1 / 2] 1 Finset.univ (C.mid 0) (C.mid 1) (C.mid 2) 2 =
      -2 * ((G (zAt 0 (1 / 2) (C.mid 0) (C.mid 1) (C.mid 2)) - q) * g (zAt 0 (1 / 2) (C.mid 0) (C.mid 1) (C.mid 2)) * N1 0 (1 / 2) (C.mid 2)) := fun q => by
    simp only [slopeAt, Fin.sum_univ_two, zSlope, pull, Matrix.cons_val, N1_same, l1]
    ring
  set z := zAt 0 (1 / 2) (C.mid 0) (C.mid 1) (C.mid 2)
  constructor
  · refine ⟨WithTop.coe_ne_top, fun i hi => absurd (all i) (not_lt.mpr hi), ?_⟩
    rw [fr, cu, slope]
    simp only [half, mul_zero, Finset.sum_const_zero, Finset.sum_empty, add_zero, sub_zero]
    have := mul_pos (mul_pos (G_pos z) (g_pos z)) n1
    linarith
  · refine ⟨WithTop.coe_ne_top, all, ?_⟩
    rw [fr, slope]
    simp only [half, mul_zero, Finset.sum_const_zero]
    have := mul_pos (mul_pos (sub_pos.mpr (G_lt_one z)) (g_pos z)) n1
    linarith

end Surpyval.MeasureOffsetSquares
