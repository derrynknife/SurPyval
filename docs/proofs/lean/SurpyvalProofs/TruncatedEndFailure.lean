import SurpyvalProofs.TruncatedLimitsReached

/-!
# A GumbelLEV with a failure at the end of its own window

**Theorem 9** of `docs/proofs/truncated.rst`. `s* > e*`, and some failures at a known time can be at the ends of their own
windows. `endGain D e` is the page's `Γ`, for `e = e*`.

* `no_upper_limit_at_ends`: with `Γ ≥ 0` and such a failure before `e*` the log-likelihood has no upper limit;
* `steep_falls`: with `Γ < 0`, or without such a failure before `e*`, members that get steep are bad ones;
* `ways_out_at_ends`, `best_iff_at_ends`, `four_things_at_ends`: then Theorems 1, 2 and 5 hold as they stand.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedEndFailure

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedLosses TruncatedEnough TruncatedFour TruncatedLimits TruncatedLimitsRight
  TruncatedLimitsWhole TruncatedLimitsReached

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

open Classical in
/-- What a failure at the end of its own window, before `t`, gains for each unit of the steepness. -/
noncomputable def early (t : ℝ) (row : LineRow) : ℝ := match row.seen with
  | .at y => if (y : EReal) = row.r ∧ y < t then row.n * (t - y) else 0
  | .within _ _ => 0

open Classical in
/-- What a row that starts inside its window, after `t`, loses. -/
noncomputable def late (t : ℝ) (row : LineRow) : ℝ :=
  if row.l < row.starts ∧ (t : EReal) < row.starts then row.n * (row.starts.toReal - (max row.l t).toReal) else 0

/-- The `Γ` of the page, with `t` for `e*`. -/
noncomputable def endGain (D : ι → LineRow) (t : ℝ) : ℝ := ∑ i, early t (D i) - ∑ i, late t (D i)

/-- Some failure is at the end of its own window, before `t`. -/
def FailsAtEnd (D : ι → LineRow) (t : ℝ) : Prop := ∃ i y, (D i).seen = .at y ∧ (y : EReal) = (D i).r ∧ y < t

/-! ## The law -/

lemma tail_le (z : ℝ) : 1 - largest.F z ≤ exp (-z) := by have := add_one_le_exp (-exp (-z)); simp only [largest]; linarith

lemma le_tail {z : ℝ} (hz : 0 ≤ z) : exp (-z) / 2 ≤ 1 - largest.F z := by
  have h1 : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  have h0 := exp_pos (-z)
  simp only [largest]
  set x := exp (-z)
  have h2 := add_one_le_exp x
  have h3 : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
  have h4 := exp_pos (-x)
  nlinarith [mul_le_mul_of_nonneg_left h2 h4.le]

lemma dens_largest_le {a : ℝ} (ha : 0 < a) (b y : ℝ) : largest.dens a b y ≤ a * exp (-(a * y + b)) := by
  have : exp (-exp (-(a * y + b))) ≤ 1 := exp_le_one_iff.mpr (by linarith [exp_pos (-(a * y + b))])
  have h0 := exp_pos (-(a * y + b))
  simp only [Law.dens, largest]
  exact mul_le_mul_of_nonneg_left (by nlinarith) ha.le

/-! ## What each row adds, at most -/

lemma after_start {row : LineRow} (h : row.Legal) {t : ℝ} (h1 : row.l < row.starts) (h2 : (t : EReal) < row.starts) :
    ∃ p u : ℝ, row.starts = p ∧ max row.l t = u ∧ t ≤ u ∧ u < p ∧ row.l ≤ u := by
  obtain ⟨p, hp⟩ := real_start h h1
  have hm : max row.l t < p := hp ▸ max_lt h1 h2
  have hb : (⊥ : EReal) < max row.l t := (EReal.bot_lt_coe t).trans_le (le_max_right _ _)
  have e : max row.l t = ((max row.l t).toReal : ℝ) := (EReal.coe_toReal (hm.trans_le le_top).ne hb.ne').symm
  refine ⟨p, (max row.l t).toReal, hp, e, ?_, ?_, ?_⟩
  · exact EReal.coe_le_coe_iff.mp (e ▸ le_max_right _ _)
  · exact EReal.coe_lt_coe_iff.mp (e ▸ hm)
  · exact e ▸ le_max_left _ _

/-- What a row that starts inside its window after `u` has of it. -/
lemma late_le {row : LineRow} (h : row.Legal) {a t p u G : ℝ} (ha : 0 < a) (hp : row.starts = p) (htu : t ≤ u) (hup : u < p) (hl : row.l ≤ u) (hG : 1 ≤ G)
    (hgain : largest.add a (-(a * t)) row ≤ row.n * log G) (haG : a ≤ G) : largest.add a (-(a * t)) row ≤ row.n * (-(a * (p - u)) + log (4 * G)) := by
  have hF := h.fair
  have G0 : 0 < G := by linarith
  have w := largest.chance_pos ha (-(a * t)) hF.window
  have sp := hF.seen_pos (L := largest) ha (-(a * t))
  rcases le_or_gt (exp (-(a * (p - u)))) (1 / 4) with hs | hs
  · -- far out
    have pr : (p : EReal) ≤ row.r := hp ▸ (hF.order.trans hF.last)
    have k1 := le_tail (z := a * (u - t)) (mul_nonneg ha.le (by linarith))
    have k2 := tail_le (a * (p - t))
    have e : exp (-(a * (p - t))) = exp (-(a * (u - t))) * exp (-(a * (p - u))) := by rw [← exp_add]; congr 1; ring
    have x0 := exp_pos (-(a * (u - t)))
    have k3 : exp (-(a * (u - t))) / 4 ≤ largest.chance a (-(a * t)) row.l row.r := by
      have m1 := (largest.upTo_strictMono ha (-(a * t))).monotone hl
      have m2 := (largest.upTo_strictMono ha (-(a * t))).monotone pr
      rw [Law.upTo_coe, show a * u + -(a * t) = a * (u - t) by ring] at m1
      rw [Law.upTo_coe, show a * p + -(a * t) = a * (p - t) by ring] at m2
      rw [e] at k2
      have := mul_le_mul_of_nonneg_left hs x0.le
      unfold Law.chance; linarith
    have k4 : largest.seen a (-(a * t)) row.seen ≤ G * (exp (-(a * (u - t))) * exp (-(a * (p - u)))) := by
      rw [← e]
      have x1 := exp_pos (-(a * (p - t)))
      cases es : row.seen with
      | «at» y =>
        obtain rfl : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
        have := dens_largest_le ha (-(a * t)) y
        rw [show a * y + -(a * t) = a * (y - t) by ring] at this
        exact this.trans (mul_le_mul_of_nonneg_right haG x1.le)
      | within p' q =>
        obtain rfl : p' = p := by rw [LineRow.starts, es] at hp; exact hp
        have m := largest.upTo_le_one a (-(a * t)) q
        have : largest.chance a (-(a * t)) p q ≤ exp (-(a * (p - t))) := by
          unfold Law.chance; rw [Law.upTo_coe, show a * p + -(a * t) = a * (p - t) by ring]; linarith
        simp only [Law.seen]; nlinarith
    refine mul_le_mul_of_nonneg_left ?_ h.1.le
    have k5 : largest.seen a (-(a * t)) row.seen ≤ 4 * G * exp (-(a * (p - u))) * largest.chance a (-(a * t)) row.l row.r := by
      have := mul_le_mul_of_nonneg_left k3 (show 0 ≤ 4 * G * exp (-(a * (p - u))) by positivity)
      linarith
    have := log_le_log sp k5
    rw [log_mul (by positivity) w.ne', log_mul (by positivity) (exp_pos _).ne', log_exp] at this
    linarith
  · refine hgain.trans (mul_le_mul_of_nonneg_left ?_ h.1.le)
    have := log_lt_log (by norm_num) hs
    rw [log_exp, one_div, log_inv] at this
    rw [log_mul (by norm_num) G0.ne']; linarith

lemma early_nonneg (t : ℝ) {row : LineRow} (h : 0 < row.n) : 0 ≤ early t row := by
  unfold early; split
  · split_ifs with c
    · exact mul_nonneg h.le (by linarith [c.2])
    · exact le_rfl
  · exact le_rfl

/-- **What a row adds** at the most, with the top at `t`. -/
lemma add_le_gain (h : ∀ i, (D i).Legal) : ∃ C, 1 ≤ C ∧ ∀ i a t, 0 < a → largest.add a (-(a * t)) (D i) ≤ a * (early t (D i) - late t (D i)) + (D i).n * log (C * (1 + a)) := by
  obtain ⟨delta, hdelta, hroom⟩ := common_room h
  obtain ⟨C, hC, hgain⟩ := gain (Family.largest.tame) hdelta
  refine ⟨8 * C, by linarith, fun i a t ha => ?_⟩
  have hn := (h i).1
  have big : ∀ {x}, 1 ≤ x → x ≤ 8 * C * (1 + a) → (D i).n * log x ≤ (D i).n * log (8 * C * (1 + a)) := fun h1 h2 => mul_le_mul_of_nonneg_left (log_le_log (by linarith) h2) hn.le
  have hC1 : 1 ≤ C * (1 + a) := one_le_mul_of_one_le_of_one_le hC (by linarith)
  by_cases hs : (D i).l < (D i).starts ∧ (t : EReal) < (D i).starts
  · obtain ⟨p, u, hp, hu, htu, hup, hl⟩ := after_start (h i) hs.1 hs.2
    have e1 : late t (D i) = (D i).n * (p - u) := by rw [late, if_pos hs, hp, hu, EReal.toReal_coe, EReal.toReal_coe]
    have e2 : early t (D i) = 0 := by
      unfold early
      cases es : (D i).seen with
      | «at» y =>
        have : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
        exact if_neg fun c => by linarith [c.2]
      | within p q => rfl
    have g := hgain (D i) a (-(a * t)) 0 (h i) (hroom i) ha le_rfl fun y e _ hz => by
      have : y = p := by rw [LineRow.starts, e] at hp; exact EReal.coe_eq_coe_iff.mp hp
      exfalso; nlinarith
    rw [add_zero] at g
    have := late_le (h i) ha hp htu hup hl hC1 g (by nlinarith)
    have := big (x := 4 * (C * (1 + a))) (by linarith) (by nlinarith)
    rw [e1, e2]; nlinarith
  · have e1 : late t (D i) = 0 := if_neg hs
    have g := hgain (D i) a (-(a * t)) (a * exp (a * (early t (D i) / (D i).n))) (h i) (hroom i) ha (by positivity) fun y e hr hz => by
      have hy : y < t := by nlinarith
      have : early t (D i) = (D i).n * (t - y) := by simp only [early, e]; exact if_pos ⟨hr, hy⟩
      have e3 : rev Family.largest.law (a * y + -(a * t)) = exp (a * (t - y)) := by
        change rev largest _ = _; rw [rev_largest]; congr 1; ring
      rw [this, mul_div_cancel_left₀ _ hn.ne', e3]
    have x0 : 0 ≤ early t (D i) / (D i).n := div_nonneg (early_nonneg t hn) hn.le
    have x1 : 1 ≤ exp (a * (early t (D i) / (D i).n)) := one_le_exp (by positivity)
    have k : C * (1 + a + a * exp (a * (early t (D i) / (D i).n))) ≤ exp (a * (early t (D i) / (D i).n)) * (2 * (C * (1 + a))) := by
      have : 1 + a + a * exp (a * (early t (D i) / (D i).n)) ≤ exp (a * (early t (D i) / (D i).n)) * (2 * (1 + a)) := by nlinarith
      calc _ ≤ C * (exp (a * (early t (D i) / (D i).n)) * (2 * (1 + a))) := mul_le_mul_of_nonneg_left this (by linarith)
        _ = _ := by ring
    have k2 := log_le_log (by positivity) k
    rw [log_mul (exp_pos _).ne' (by positivity), log_exp] at k2
    have k3 : largest.add a (-(a * t)) (D i) ≤ _ := g.trans (mul_le_mul_of_nonneg_left k2 hn.le)
    have k4 := big (x := 2 * (C * (1 + a))) (by linarith) (by nlinarith)
    have k5 : (D i).n * (a * (early t (D i) / (D i).n)) = a * early t (D i) := by field_simp
    rw [e1]; rw [mul_add, k5] at k3; linarith

/-! ## `Γ` as the top moves -/

lemma early_moves {row : LineRow} (hn : 0 < row.n) (e t : ℝ) : early t row ≤ early e row + row.n * max 0 (t - e) := by
  have m0 := le_max_left 0 (t - e)
  have m1 := le_max_right 0 (t - e)
  unfold early
  split
  · rename_i y _
    split_ifs with c1 c2 c2
    · nlinarith
    · have : e ≤ y := not_lt.mp fun h => c2 ⟨c1.1, h⟩
      nlinarith
    · have : 0 < e - y := by linarith [c2.2]
      positivity
    · positivity
  · positivity

lemma late_moves {row : LineRow} (h : row.Legal) (e t : ℝ) : late e row - row.n * max 0 (t - e) ≤ late t row := by
  have m0 := le_max_left 0 (t - e)
  have m1 := le_max_right 0 (t - e)
  have hn := h.1
  have l0 : 0 ≤ late t row := by
    unfold late; split_ifs with c
    · obtain ⟨p, u, hp, hu, -, hup, -⟩ := after_start h c.1 c.2
      rw [hp, hu, EReal.toReal_coe, EReal.toReal_coe]; exact mul_nonneg hn.le (by linarith)
    · exact le_rfl
  by_cases c : row.l < row.starts ∧ (e : EReal) < row.starts
  · obtain ⟨p, u, hp, hu, heu, hup, hlu⟩ := after_start h c.1 c.2
    have e1 : late e row = row.n * (p - u) := by rw [late, if_pos c, hp, hu, EReal.toReal_coe, EReal.toReal_coe]
    by_cases c' : (t : EReal) < row.starts
    · obtain ⟨p', u', hp', hu', htu, hup', hlu'⟩ := after_start h c.1 c'
      obtain rfl : p = p' := by rw [hp] at hp'; exact EReal.coe_eq_coe_iff.mp hp'
      have e2 : late t row = row.n * (p - u') := by rw [late, if_pos ⟨c.1, c'⟩, hp, hu', EReal.toReal_coe, EReal.toReal_coe]
      -- the later of the starts moves no more than the top
      have : u' ≤ u + max 0 (t - e) := by
        refine EReal.coe_le_coe_iff.mp (hu' ▸ max_le ?_ ?_)
        · exact hlu.trans (EReal.coe_le_coe_iff.mpr (by linarith))
        · exact EReal.coe_le_coe_iff.mpr (by linarith)
      rw [e1, e2]; nlinarith
    · have : p ≤ t := by rw [hp] at c'; exact EReal.coe_le_coe_iff.mp (not_lt.mp c')
      rw [e1]; nlinarith
  · have : late e row = 0 := if_neg c
    rw [this]; have := mul_nonneg hn.le m0; linarith

lemma endGain_moves (h : ∀ i, (D i).Legal) (e t : ℝ) : endGain D t ≤ endGain D e + 2 * (∑ i, (D i).n) * max 0 (t - e) := by
  have h1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => early_moves (h i).1 e t
  have h2 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => late_moves (h i) e t
  rw [Finset.sum_add_distrib, ← Finset.sum_mul] at h1
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul] at h2
  unfold endGain; linarith

/-- With all failures at the ends of their own windows at or after `e*` the page's `Γ` is below 0. -/
lemma endGain_neg (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (hN : firstEnd D < lastStart D) (h : ¬ FailsAtEnd D e) : endGain D e < 0 := by
  have h1 : ∑ i, early e (D i) = 0 := Finset.sum_eq_zero fun i _ => by
    unfold early
    split
    · rename_i y es; exact if_neg fun c => h ⟨i, y, es, c.1, c.2⟩
    · rfl
  obtain ⟨i, hi⟩ := lt_iSup_iff.mp hN
  rw [he] at hi
  have hl : (D i).l < (D i).starts := by by_contra hc; simp [insideStart, hc] at hi
  rw [insideStart, if_pos hl] at hi
  have l0 : ∀ j, 0 ≤ late e (D j) := fun j => by
    unfold late; split_ifs with c
    · obtain ⟨p, u, hp, hu, -, hup, -⟩ := after_start (hD j) c.1 c.2
      rw [hp, hu, EReal.toReal_coe, EReal.toReal_coe]; exact mul_nonneg (hD j).1.le (by linarith)
    · exact le_rfl
  have h2 : 0 < ∑ i, late e (D i) := Finset.sum_pos' (fun j _ => l0 j) ⟨i, Finset.mem_univ i, by
    obtain ⟨p, u, hp, hu, -, hup, -⟩ := after_start (hD i) hl hi
    rw [late, if_pos ⟨hl, hi⟩, hp, hu, EReal.toReal_coe, EReal.toReal_coe]; exact mul_pos (hD i).1 (by linarith)⟩
  unfold endGain; linarith

/-! ## With `Γ < 0` -/

/-- The sum of what the rows add at the most, with the top at `t`. -/
lemma lik_le_gain {C a : ℝ} (hC : ∀ i t, largest.add a (-(a * t)) (D i) ≤ a * (early t (D i) - late t (D i)) + (D i).n * log (C * (1 + a))) (t : ℝ) :
    largest.lik D a (-(a * t)) ≤ a * endGain D t + (∑ i, (D i).n) * log (C * (1 + a)) := by
  have := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hC i t
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_sub_distrib] at this
  exact this

lemma drop_largest (a b q c : ℝ) : drop largest a b q c = exp (-(a * c + b)) * (exp (a * (c - q)) - 1) := by
  simp only [drop, largest, log_exp]
  rw [mul_sub, ← exp_add, show -(a * c + b) + a * (c - q) = -(a * q + b) by ring]; ring

/-- A square outweighs a line. -/
lemma square_beats_line {k u v : ℝ} (hk : 0 < k) (hu : 0 ≤ u) (hv : 0 ≤ v) {a : ℝ} (h1 : 1 ≤ a) (h2 : (u + v) / k ≤ a) : u * a + v ≤ k * a ^ 2 := by
  rw [div_le_iff₀ hk] at h2; nlinarith

/-- Members that get steep are bad ones where `Γ < 0`. -/
theorem steep_falls (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (hg : endGain D e < 0) (M : ℝ) : ∃ A, ∀ a b, 0 < a → -M ≤ largest.lik D a b → a ≤ A := by
  classical
  obtain ⟨C, hC, hgain⟩ := add_le_gain hD
  -- the row that ends inside at `e*`
  obtain ⟨j, hj⟩ : ∃ j, insideEnd (D j) = e := by
    rcases isEmpty_or_nonempty ι with h | h
    · simp [endGain] at hg
    · obtain ⟨j, hj⟩ := exists_eq_ciInf_of_finite (f := fun i => insideEnd (D i))
      exact ⟨j, hj.trans he⟩
  obtain ⟨hq, hqr⟩ : (D j).stops = e ∧ (e : EReal) < (D j).r := by
    unfold insideEnd at hj
    split_ifs at hj with c
    · exact ⟨hj, hj ▸ c⟩
    · exact absurd hj (by simp)
  set N := ∑ i, (D i).n with hN
  have hn := (hD j).1
  have N0 : 0 < N := Finset.sum_pos (fun i _ => (hD i).1) ⟨j, Finset.mem_univ j⟩
  -- a time a little after it
  obtain ⟨c, hec, hcr, hc⟩ : ∃ c : ℝ, e < c ∧ (c : EReal) ≤ (D j).r ∧ 2 * N * (c - e) ≤ -endGain D e / 2 := by
    obtain ⟨x, hx, hxr⟩ := EReal.lt_iff_exists_real_btwn.mp hqr
    have hx := EReal.coe_lt_coe_iff.mp hx
    have h1 : 0 < -endGain D e / (4 * N) := div_pos (by linarith) (by positivity)
    refine ⟨min x (e + -endGain D e / (4 * N)), lt_min hx (by linarith), (EReal.coe_le_coe_iff.mpr (min_le_left _ _)).trans hxr.le, ?_⟩
    have := min_le_right x (e + -endGain D e / (4 * N))
    calc 2 * N * (min x (e + -endGain D e / (4 * N)) - e) ≤ 2 * N * (-endGain D e / (4 * N)) := by gcongr; linarith
      _ = _ := by field_simp; ring
  have hd : 0 < c - e := by linarith
  obtain ⟨K, hK, hlose⟩ := loses_left (Family.largest.tame)
  obtain ⟨X, hX⟩ := line_beats_log (n := -endGain D e) (by linarith) N (show 0 < C by linarith) M
  -- the line that the square outweighs
  set E := ∑ i, early c (D i) with hE
  have E0 : 0 ≤ E := Finset.sum_nonneg fun i _ => early_nonneg c (hD i).1
  set u := E + (D j).n * K + N * C with hu
  set v := (D j).n * (K * (1 + 1 / (c - e))) + N * C + |M| + 1 + N with hv
  set k := (D j).n / 4 * (c - e) ^ 2 with hk
  have k0 : 0 < k := by positivity
  have v0 : 0 ≤ v := by positivity
  refine ⟨max X (max 1 ((u + v) / k)), fun a b ha hM => ?_⟩
  by_contra hA
  push Not at hA
  obtain ⟨A1, hA⟩ := max_lt_iff.mp hA
  obtain ⟨A2, A3⟩ := max_lt_iff.mp hA
  have hCa : 1 ≤ C * (1 + a) := one_le_mul_of_one_le_of_one_le hC (by linarith)
  -- the top of the law
  obtain ⟨t, rfl⟩ : ∃ t, b = -(a * t) := ⟨-b / a, by field_simp⟩
  have g := fun i t => hgain i a t ha
  rcases le_or_gt t c with ht | ht
  · have h1 := lik_le_gain g t
    have h2 := endGain_moves hD e t
    have h3 : 2 * N * max 0 (t - e) ≤ -endGain D e / 2 := (mul_le_mul_of_nonneg_left (max_le hd.le (by linarith)) (by positivity)).trans hc
    have h4 : a * endGain D t ≤ a * (endGain D e / 2) := mul_le_mul_of_nonneg_left (by linarith) ha.le
    have h5 : log (C * (1 + a)) ≤ log (C * (1 + a) ^ 2) := log_le_log (by linarith) (mul_le_mul_of_nonneg_left (by nlinarith) (by linarith))
    have h6 := mul_le_mul_of_nonneg_left h5 N0.le
    exact absurd (hX a ha.le (by linarith)) (not_le.mpr A1)
  · obtain ⟨o1, o2, -, o4⟩ := legal_order (hD j)
    have hz : a * c + -(a * t) ≤ 0 := by nlinarith
    have h1 : largest.add a (-(a * t)) (D j) ≤ _ := hlose (D j) a (-(a * t)) e c hn o1 o2 o4 hq ha hec hcr hz
    change _ ≤ (D j).n * (-(drop largest _ _ _ _ / 2) + _) at h1
    rw [drop_largest, show -(a * c + -(a * t)) = a * (t - c) by ring] at h1
    set w := a * (t - c) with hw
    have w0 : 0 ≤ w := mul_nonneg ha.le (by linarith)
    -- all the others
    have h2 : ∀ i, largest.add a (-(a * t)) (D i) ≤ a * early c (D i) + (D i).n * w + (D i).n * (C * (1 + a)) := fun i => by
      have k1 := g i t
      have k2 := early_moves (row := D i) (hD i).1 c t
      rw [max_eq_right (by linarith : (0 : ℝ) ≤ t - c)] at k2
      have k3 : 0 ≤ late t (D i) := by
        unfold late; split_ifs with c'
        · obtain ⟨p, u, hp, hu, -, hup, -⟩ := after_start (hD i) c'.1 c'.2
          rw [hp, hu, EReal.toReal_coe, EReal.toReal_coe]; exact mul_nonneg (hD i).1.le (by linarith)
        · exact le_rfl
      have k4 := mul_le_mul_of_nonneg_left k2 ha.le
      have k5 := mul_nonneg ha.le k3
      have k6 := mul_le_mul_of_nonneg_left ((log_le_sub_one_of_pos (by linarith : 0 < C * (1 + a))).trans (sub_le_self _ zero_le_one)) (hD i).1.le
      rw [hw]; linarith
    have h3 : largest.lik D a (-(a * t)) ≤ largest.add a (-(a * t)) (D j) + (a * E + N * w + N * (C * (1 + a))) := by
      have e1 : largest.lik D a (-(a * t)) = largest.add a (-(a * t)) (D j) + ∑ i ∈ Finset.univ.erase j, largest.add a (-(a * t)) (D i) := (Finset.add_sum_erase _ _ (Finset.mem_univ j)).symm
      have nn : ∀ i, 0 ≤ a * early c (D i) + (D i).n * w + (D i).n * (C * (1 + a)) := fun i => by
        have := early_nonneg c (hD i).1; have := (hD i).1.le
        have : 0 ≤ C * (1 + a) := by linarith
        positivity
      have e2 := (Finset.sum_le_sum fun i (_ : i ∈ Finset.univ.erase j) => h2 i).trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun i _ _ => nn i)
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, ← Finset.sum_mul] at e2
      rw [e1]; linarith
    have d1 : 0 < 1 / (c - e) := by positivity
    have h4 := mul_le_mul_of_nonneg_left ((log_le_sub_one_of_pos (by positivity : 0 < K * (1 + 1 / (c - e) + a))).trans (sub_le_self _ zero_le_one)) hn.le
    -- the exponential
    have h5 := quadratic_le_exp_of_nonneg (mul_nonneg ha.le hd.le)
    have h6 := add_one_le_exp w
    have h7 : k * a ^ 2 ≤ (D j).n / 2 * (exp (a * (c - e)) - 1) := by
      have : 0 ≤ a * (c - e) := mul_nonneg ha.le hd.le
      rw [hk]; nlinarith
    have h8 := square_beats_line k0 (by positivity) v0 A2.le A3.le
    set Q := (D j).n / 2 * (exp (a * (c - e)) - 1) with hQ
    have h9 : u * a + v ≤ Q := h8.trans h7
    have u0 : 0 ≤ u * a := by positivity
    have m0 := neg_abs_le M
    have m1 := le_abs_self M
    have Q1 : N ≤ Q := by
      have : 0 ≤ (D j).n * (K * (1 + 1 / (c - e))) + N * C + |M| + 1 := by positivity
      linarith
    have h10 : (w + 1) * Q ≤ exp w * Q := mul_le_mul_of_nonneg_right h6 (by linarith)
    have h11 : largest.add a (-(a * t)) (D j) ≤ -(exp w * Q) + (D j).n * (K * (1 + 1 / (c - e) + a)) := by rw [hQ]; linarith
    have h12 : N * w ≤ w * Q := by nlinarith
    have h13 : u * a + v = a * E + N * (C * (1 + a)) + (D j).n * (K * (1 + 1 / (c - e) + a)) + |M| + 1 + N := by rw [hu, hv]; ring
    linarith

lemma steepFalls_of (hD : ∀ i, (D i).Legal) {e : ℝ} (he : firstEnd D = e) (hg : endGain D e < 0 ∨ ¬ FailsAtEnd D e) : SteepFalls largest D := fun hN M =>
  steep_falls hD he (hg.elim id (endGain_neg hD he hN)) M

/-- **Theorem 9, its second half, for Theorem 1.** With `s* > e*`, and `Γ < 0` or all failures at the ends of their own windows at or after `e*`,
Theorem 1 holds for the GumbelLEV as it stands. -/
theorem ways_out_at_ends (hD : Data D) (hN : firstEnd D < lastStart D) {e : ℝ} (he : firstEnd D = e) (hg : endGain D e < 0 ∨ ¬ FailsAtEnd D e) :
    (∀ a b : ℕ → ℝ, (∀ k, 0 < a k) → Leaves a b → limsup (fun k => (largest.lik D (a k) (b k) : EReal)) atTop ≤ limitTop D) ∧
      ∃ a b : ℕ → ℝ, (∀ k, 0 < a k) ∧ Leaves a b ∧ Tendsto (fun k => (largest.lik D (a k) (b k) : EReal)) atTop (𝓝 (limitTop D)) :=
  ways_out_of_law Family.largest.usual (steepFalls_of hD.legal he hg) hD (.inl hN)

/-- **Theorem 9, its second half, for Theorem 2.** -/
theorem best_iff_at_ends (hD : Data D) (hN : firstEnd D < lastStart D) {e : ℝ} (he : firstEnd D = e) (hg : endGain D e < 0 ∨ ¬ FailsAtEnd D e) :
    largest.HasBest D ↔ ∃ a b, 0 < a ∧ limitTop D ≤ (largest.lik D a b : EReal) :=
  best_iff_limits_of_law Family.largest.usual (steepFalls_of hD.legal he hg) hD (.inl hN)

/-- **Theorem 9, its second half, for Theorem 5.** -/
theorem four_things_at_ends (hD : Data D) (h4 : FourThings D) {e : ℝ} (he : firstEnd D = e) (hg : endGain D e < 0 ∨ ¬ FailsAtEnd D e) : largest.HasBest D :=
  (best_iff_at_ends hD h4.apart he hg).mpr ⟨1, 0, one_pos, four_things_no_limit h4 ▸ bot_le⟩

end Surpyval.TruncatedEndFailure

#print axioms Surpyval.TruncatedEndFailure.ways_out_at_ends
#print axioms Surpyval.TruncatedEndFailure.best_iff_at_ends
#print axioms Surpyval.TruncatedEndFailure.four_things_at_ends
