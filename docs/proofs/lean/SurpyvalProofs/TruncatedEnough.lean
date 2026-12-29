import SurpyvalProofs.TruncatedLosses

/-!
# Four things that are enough for a best answer

**Theorem 5** of `docs/proofs/truncated.rst` with its corollaries, for the seven families.

1. some unit whose window has no lower limit was running at some age;
2. some unit whose window has no upper limit had failed by some age;
3. some unit was running at one age and had failed by another, or failed at a known age, in a window without a
   limit on one side at least;
4. no single time explains every row.

For the law of the largest value no failure at a known time is at the end of its own window. Then there is a
highest point (`four_things`), and all members that are as good as a given one are in a closed box
(`coercive`). For any law that is `Tame`, with `OwnEnd` or that last condition.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedEnough

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedOneTime TruncatedLosses

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- What is asked of failures at the end of their own windows. -/
def EndsAllowed (L : Law) (D : ι → LineRow) : Prop := OwnEnd L ∨ ∀ i y, (D i).seen = .at y → (y : EReal) ≠ (D i).r

lemma legal_order {row : LineRow} (h : row.Legal) : row.l ≤ row.starts ∧ row.starts ≤ row.stops ∧ row.stops ≤ row.r ∧ ∀ p s, row.seen = .within p s → p < s := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact ⟨h.2.1.le, le_rfl, h.2.2, fun p s e => by simp at e⟩
  | within p q => exact ⟨h.2.1, h.2.2.1.le, h.2.2.2, fun p' s e => by simp only [LineSeen.within.injEq] at e; rw [← e.1, ← e.2]; exact h.2.2.1⟩

/-- One room for all rows. -/
lemma common_room (h : ∀ i, (D i).Legal) : ∃ delta, 0 < delta ∧ ∀ i, Room (D i) delta := by
  classical
  choose d hd using fun i => exists_room (h i)
  rcases isEmpty_or_nonempty ι with he | he
  · exact ⟨1, one_pos, fun i => (he.false i).elim⟩
  · obtain ⟨j, hj⟩ := Finite.exists_min d
    refine ⟨d j, (hd j).1, fun i => ⟨(hd j).1, fun y e => ?_⟩⟩
    obtain ⟨g1, g2⟩ := (hd i).2 y e
    exact ⟨g1.trans (EReal.coe_le_coe_iff.mpr (by linarith [hj i])), fun hr => (EReal.coe_le_coe_iff.mpr (by linarith [hj i])).trans (g2 hr)⟩

/-- A line outweighs a logarithm. -/
lemma line_beats_log {n : ℝ} (hn : 0 < n) (N : ℝ) {C : ℝ} (hC : 0 < C) (M : ℝ) :
    ∃ X, ∀ x, 0 ≤ x → -M ≤ -(n * x / 2) + N * log (C * (1 + x) ^ 2) → x ≤ X := by
  have h1 : Tendsto (fun x : ℝ => -(n * x / 2) + N * log (C * (1 + x) ^ 2)) atTop atBot := by
    have h2 : Tendsto (fun x : ℝ => log (1 + x) / (1 + x)) atTop (𝓝 0) := by
      have := (isLittleO_log_id_atTop.tendsto_div_nhds_zero).comp (tendsto_atTop_add_const_left atTop 1 tendsto_id)
      exact this
    have h3 : Tendsto (fun x : ℝ => -(n / 2) + 2 * N * (log (1 + x) / (1 + x))) atTop (𝓝 (-(n / 2) + 2 * N * 0)) := (h2.const_mul _).const_add _
    rw [mul_zero, add_zero] at h3
    have h4 := (h3.neg_mul_atTop (by linarith) (tendsto_atTop_add_const_left atTop 1 tendsto_id)).atBot_add (tendsto_const_nhds (x := n / 2 + N * log C))
    refine h4.congr' ?_
    filter_upwards [eventually_ge_atTop 0] with x hx
    have hx' : 0 < 1 + x := by linarith
    simp only [id]
    rw [log_mul hC.ne' (by positivity), log_pow]
    push_cast; field_simp; ring
  obtain ⟨X, hX⟩ := (h1.eventually (eventually_lt_atBot (-M))).exists_forall_of_atTop
  exact ⟨X, fun x _ h => not_lt.mp fun hlt => absurd (hX x hlt.le) (not_lt.mpr h)⟩

/-- All rows but one gain at most this. -/
lemma lik_le_of_loser (h : ∀ i, (D i).Legal) {a b : ℝ} (j : ι) {u v : ℝ} (hj : L.add a b (D j) ≤ (D j).n * (-(u / 2) + v)) (hv : 0 ≤ v)
    (hall : ∀ i, L.add a b (D i) ≤ (D i).n * v) : L.lik D a b ≤ -((D j).n * u / 2) + (∑ i, (D i).n) * v := by
  classical
  have h1 : L.lik D a b = L.add a b (D j) + ∑ i ∈ Finset.univ.erase j, L.add a b (D i) := (Finset.add_sum_erase _ _ (Finset.mem_univ j)).symm
  have h2 : ∑ i ∈ Finset.univ.erase j, L.add a b (D i) ≤ ∑ i ∈ Finset.univ.erase j, (D i).n * v := Finset.sum_le_sum fun i _ => hall i
  have h3 : ∑ i, (D i).n * v = (D j).n * v + ∑ i ∈ Finset.univ.erase j, (D i).n * v := (Finset.add_sum_erase _ _ (Finset.mem_univ j)).symm
  rw [h1, Finset.sum_mul, h3]
  nlinarith

/-- How far the known times are before `q` at most. -/
lemma known_far (D : ι → LineRow) (q : ℝ) : ∃ Y, 0 ≤ Y ∧ ∀ i y, (D i).seen = .at y → q - y ≤ Y := by
  let g : ι → ℝ := fun i => match (D i).seen with | .at y => |q - y| | _ => 0
  have g0 : ∀ i, 0 ≤ g i := fun i => by simp only [g]; split <;> positivity
  refine ⟨∑ i, g i, Finset.sum_nonneg fun i _ => g0 i, fun i y e => ?_⟩
  have : g i = |q - y| := by simp only [g, e]
  exact (le_abs_self _).trans (this ▸ Finset.single_le_sum (fun i _ => g0 i) (Finset.mem_univ i))

omit [Fintype ι] in
/-- The constant of `OwnEnd`, for the rows that need it. -/
lemma own_const (hO : EndsAllowed L D) : ∃ K, 0 < K ∧ ∀ i y, (D i).seen = .at y → (y : EReal) = (D i).r → ∀ z t, z ≤ 0 → 0 ≤ t → rev L (z - t) ≤ K * (rev L z + t) := by
  rcases hO with ⟨K, hK, hO⟩ | hO
  · exact ⟨K, hK, fun _ _ _ _ => hO⟩
  · exact ⟨1, one_pos, fun i y e hr => absurd hr (hO i y e)⟩

/-- One constant for the gains and for the loser. -/
lemma one_const {C B K k d : ℝ} (hC : 1 ≤ C) (hB : 1 ≤ B) (hK : 1 ≤ K) (hk : 0 < k) (hd : 0 < d) : ∃ C', 1 ≤ C' ∧ ∀ x, 0 ≤ x →
    (∀ w, w ≤ B * (1 + x) ^ 2 → C * w ≤ C' * (1 + x) ^ 2) ∧ ∀ a dist, d ≤ dist → a ≤ x / (k * d) → K * (1 + 1 / dist + a) ≤ C' * (1 + x) ^ 2 := by
  have h1 : 1 ≤ C * B := one_le_mul_of_one_le_of_one_le hC hB
  have h2 : 0 ≤ K * (1 + 1 / d + 1 / (k * d)) := by positivity
  refine ⟨C * B + K * (1 + 1 / d + 1 / (k * d)), by linarith, fun x hx => ⟨fun w hw => ?_, fun a dist hdist ha => ?_⟩⟩
  · calc C * w ≤ C * (B * (1 + x) ^ 2) := by gcongr
      _ = C * B * (1 + x) ^ 2 := by ring
      _ ≤ _ := by gcongr; linarith
  · have e0 : 0 < dist := hd.trans_le hdist
    have e1 : 1 / dist ≤ 1 / d := by gcongr
    have e2 : a ≤ 1 / (k * d) * (1 + x) ^ 2 := by
      calc a ≤ x / (k * d) := ha
        _ = 1 / (k * d) * x := by ring
        _ ≤ _ := by gcongr; nlinarith
    have e3 : 1 ≤ (1 + x) ^ 2 := by nlinarith
    have e4 : 0 < 1 / d := by positivity
    calc K * (1 + 1 / dist + a) ≤ K * ((1 + 1 / d) * (1 + x) ^ 2 + 1 / (k * d) * (1 + x) ^ 2) := by
          gcongr; nlinarith
      _ = K * (1 + 1 / d + 1 / (k * d)) * (1 + x) ^ 2 := by ring
      _ ≤ _ := by gcongr; linarith

/-- The sum of it: with the loser's `x` at least `k a dist` and the gains by `G`, a member that is not too bad has a bounded `x`. -/
lemma settle (h : ∀ i, (D i).Legal) (hT : Tame L) {k d : ℝ} (hk : 0 < k) (hd : 0 < d) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) (j : ι) (M : ℝ) :
    ∃ X, ∀ a b x G dist : ℝ, 0 < a → 0 ≤ x → 0 ≤ G → d ≤ dist → a ≤ x / (k * d) → 1 + a + G ≤ B * (1 + x) ^ 2 →
      (∀ i y, (D i).seen = .at y → (y : EReal) = (D i).r → a * y + b < 0 → a * rev L (a * y + b) ≤ G) →
      L.add a b (D j) ≤ (D j).n * (-(x / 2) + log (K * (1 + 1 / dist + a))) → -M ≤ L.lik D a b → x ≤ X := by
  obtain ⟨delta, hdelta, hroom⟩ := common_room h
  obtain ⟨C, hC, hgain⟩ := gain hT hdelta
  obtain ⟨C', hC', hc⟩ := one_const hC hB hK hk hd
  obtain ⟨X, hX⟩ := line_beats_log (h j).1 (∑ i, (D i).n) (show 0 < C' by linarith) M
  refine ⟨X, fun a b x G dist ha hx hG hdist h1 h2 h3 h4 h5 => hX x hx (h5.trans (lik_le_of_loser h j (v := log (C' * (1 + x) ^ 2)) ?_ ?_ fun i => ?_))⟩
  · refine h4.trans (mul_le_mul_of_nonneg_left ?_ (h j).1.le)
    have e0 : 0 < 1 / dist := by have := hd.trans_le hdist; positivity
    have := log_le_log (by positivity) ((hc x hx).2 a dist hdist h1)
    linarith
  · exact log_nonneg (one_le_mul_of_one_le_of_one_le hC' (by nlinarith))
  · refine (hgain (D i) a b G (h i) (hroom i) ha hG (h3 i)).trans (mul_le_mul_of_nonneg_left ?_ (h i).1.le)
    exact log_le_log (by positivity) ((hc x hx).1 _ h2)

/-- Sums of what is at most a square. -/
lemma under_square {x u v w : ℝ} (hx : 0 ≤ x) (hu : 0 ≤ u) (hv : 0 ≤ v) (hw : 0 ≤ w) : u + v * x + w * x ^ 2 ≤ (u + v + w) * (1 + x) ^ 2 := by
  have e1 : 1 ≤ (1 + x) ^ 2 := by nlinarith
  have e2 : x ≤ (1 + x) ^ 2 := by nlinarith
  have e3 : x ^ 2 ≤ (1 + x) ^ 2 := by nlinarith
  nlinarith [mul_le_mul_of_nonneg_left e1 hu, mul_le_mul_of_nonneg_left e2 hv, mul_le_mul_of_nonneg_left e3 hw]

/-- **Beyond a row that ends inside at `q`.** Where the top is at or after `c`, at least `d` after `q`, a member that is not too bad has a bounded `a (c - q)`, and a bounded
product of that with the rate at `c`. -/
lemma left_core (hT : Tame L) {P : ℝ → ℝ → ℝ → Prop} (hP : ∃ K, 0 < K ∧ ∀ i y, (D i).seen = .at y → (y : EReal) = (D i).r → ∀ a b c, P a b c → 0 < a → a * c + b ≤ 0 →
      rev L (a * y + b) ≤ K * (rev L (a * c + b) + max 0 (a * (c - y)))) (h : ∀ i, (D i).Legal) {j : ι} {q d : ℝ} (hq : (D j).stops = q) (hd : 0 < d) (M : ℝ) :
    ∃ X, ∀ a b c, P a b c → 0 < a → q + d ≤ c → (c : EReal) ≤ (D j).r → a * c + b ≤ 0 → -M ≤ L.lik D a b → a * (c - q) ≤ X ∧ rev L (a * c + b) * (a * (c - q)) ≤ X := by
  obtain ⟨K, hK, hlose⟩ := loses_left hT
  obtain ⟨Y, hY0, hY⟩ := known_far D q
  obtain ⟨K2, hK2, hown⟩ := hP
  have k0 := rev_pos (L := L) 0
  set k := rev L 0 with hk
  have hkd : 0 < k * d := by positivity
  have hB : 1 ≤ 1 + (1 / (k * d) + K2 / d) + (K2 / (k * d * k) + K2 * Y / (k * d) ^ 2) := by
    have : 0 ≤ (1 / (k * d) + K2 / d) + (K2 / (k * d * k) + K2 * Y / (k * d) ^ 2) := by positivity
    linarith
  obtain ⟨X, hX⟩ := settle h hT k0 hd hB hK j M
  refine ⟨max (X / k) X, fun a b c hPc ha hcd hcr hc hM => ?_⟩
  have hD : d ≤ c - q := by linarith
  have hD0 : 0 < c - q := by linarith
  set x := drop L a b q c with hx
  have x1 : rev L (a * c + b) * (a * (c - q)) ≤ x := drop_ge hT ha (by linarith)
  have x3 : k * (a * (c - q)) ≤ x := (mul_le_mul_of_nonneg_right (hT.rev_anti hc) (by positivity)).trans x1
  have x0 : 0 ≤ x := le_trans (by positivity) x3
  have x4 : a ≤ x / (k * d) := by
    rw [le_div_iff₀ hkd]
    calc a * (k * d) = k * (a * d) := by ring
      _ ≤ k * (a * (c - q)) := by gcongr
      _ ≤ x := x3
  have x5 : a * (c - q) ≤ x / k := by rw [le_div_iff₀ k0]; linarith
  have x6 : a * rev L (a * c + b) ≤ x / d := by
    rw [le_div_iff₀ hd]
    have := (rev_pos (L := L) (a * c + b)).le
    calc a * rev L (a * c + b) * d ≤ a * rev L (a * c + b) * (c - q) := by gcongr
      _ = rev L (a * c + b) * (a * (c - q)) := by ring
      _ ≤ x := x1
  have fin := hX a b x (K2 * (x / d + x / (k * d) * (x / k + x / (k * d) * Y))) (c - q) ha x0 (by positivity) hD x4 ?_ (fun i y e hr hz => ?_) ?_ hM
  · exact ⟨le_max_of_le_left (by rw [le_div_iff₀ k0]; linarith), le_max_of_le_right (x1.trans fin)⟩
  · have e := under_square (u := 1) (v := 1 / (k * d) + K2 / d) (w := K2 / (k * d * k) + K2 * Y / (k * d) ^ 2) x0 (by norm_num) (by positivity) (by positivity)
    have e' : 1 + (1 / (k * d) + K2 / d) * x + (K2 / (k * d * k) + K2 * Y / (k * d) ^ 2) * x ^ 2 = 1 + x / (k * d) + K2 * (x / d + x / (k * d) * (x / k + x / (k * d) * Y)) := by
      field_simp; ring
    linarith
  · have t0 : 0 ≤ max 0 (a * (c - y)) := le_max_left _ _
    have t3 : rev L (a * y + b) ≤ K2 * (rev L (a * c + b) + max 0 (a * (c - y))) := hown i y e hr a b c hPc ha hc
    have t4 : max 0 (a * (c - y)) ≤ x / k + x / (k * d) * Y := by
      refine max_le (by positivity) ?_
      calc a * (c - y) = a * (c - q) + a * (q - y) := by ring
        _ ≤ x / k + a * Y := add_le_add x5 (mul_le_mul_of_nonneg_left (hY i y e) ha.le)
        _ ≤ _ := by gcongr
    calc a * rev L (a * y + b) ≤ a * (K2 * (rev L (a * c + b) + max 0 (a * (c - y)))) := mul_le_mul_of_nonneg_left t3 ha.le
      _ = K2 * (a * rev L (a * c + b) + a * max 0 (a * (c - y))) := by ring
      _ ≤ _ := by
        have : a * max 0 (a * (c - y)) ≤ x / (k * d) * (x / k + x / (k * d) * Y) := mul_le_mul x4 t4 t0 (by positivity)
        exact mul_le_mul_of_nonneg_left (add_le_add x6 this) hK2.le
  · obtain ⟨o1, o2, -, o4⟩ := legal_order (h j)
    exact hlose (D j) a b q c (h j).1 o1 o2 o4 hq ha (by linarith) hcr hc

lemma left_both (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) {j : ι} {q d : ℝ} (hq : (D j).stops = q) (hd : 0 < d) (M : ℝ) :
    ∃ X, ∀ a b c, 0 < a → q + d ≤ c → (c : EReal) ≤ (D j).r → a * c + b ≤ 0 → -M ≤ L.lik D a b → a * (c - q) ≤ X ∧ rev L (a * c + b) * (a * (c - q)) ≤ X := by
  obtain ⟨K2, hK2, hown⟩ := own_const hO
  obtain ⟨X, hX⟩ := left_core hT (P := fun _ _ _ => True) ⟨K2, hK2, fun i y e hr a b c _ _ hc => (hT.rev_anti (by have := le_max_right 0 (a * (c - y)); linarith)).trans
    (hown i y e hr (a * c + b) _ hc (le_max_left _ _))⟩ h hq hd M
  exact ⟨X, fun a b c => hX a b c trivial⟩

lemma left_side (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) {j : ι} {q d : ℝ} (hq : (D j).stops = q) (hd : 0 < d) (M : ℝ) :
    ∃ X, ∀ a b c, 0 < a → q + d ≤ c → (c : EReal) ≤ (D j).r → a * c + b ≤ 0 → -M ≤ L.lik D a b → a * (c - q) ≤ X := by
  obtain ⟨X, hX⟩ := left_both hT hO h hq hd M
  exact ⟨X, fun a b c h1 h2 h3 h4 h5 => (hX a b c h1 h2 h3 h4 h5).1⟩

/-- **Beyond a row that starts inside at `p`.** Where the top is at or before `c`, at least `d` before `p`, the same. -/
lemma right_core (hT : Tame L) {P : ℝ → ℝ → ℝ → Prop} (hP : ∃ K, 0 < K ∧ ∀ i y, (D i).seen = .at y → (y : EReal) = (D i).r → ∀ a b c, P a b c → 0 < a → 0 ≤ a * c + b → a * y + b < 0 →
      rev L (a * y + b) ≤ K * (rev L 0 + -(a * y + b))) (h : ∀ i, (D i).Legal) {j : ι} {p d : ℝ} (hp : (D j).starts = p) (hd : 0 < d) (M : ℝ) :
    ∃ X, ∀ a b c, P a b c → 0 < a → c + d ≤ p → (D j).l ≤ (c : EReal) → 0 ≤ a * c + b → -M ≤ L.lik D a b → a * (p - c) ≤ X ∧ haz L (a * c + b) * (a * (p - c)) ≤ X := by
  obtain ⟨K, hK, hlose⟩ := loses_right hT
  obtain ⟨Y, hY0, hY⟩ := known_far D p
  obtain ⟨K2, hK2, hown⟩ := hP
  have k0 := haz_pos (L := L) 0
  set k := haz L 0 with hk
  set R := rev L 0 with hR
  have hR0 : 0 < R := rev_pos 0
  have hkd : 0 < k * d := by positivity
  have hB : 1 ≤ 1 + (1 / (k * d) + K2 * R / (k * d)) + K2 * Y / (k * d) ^ 2 := by
    have : 0 ≤ (1 / (k * d) + K2 * R / (k * d)) + K2 * Y / (k * d) ^ 2 := by positivity
    linarith
  obtain ⟨X, hX⟩ := settle h hT k0 hd hB hK j M
  refine ⟨max (X / k) X, fun a b c hPc ha hcd hcl hc hM => ?_⟩
  have hD : d ≤ p - c := by linarith
  have hD0 : 0 < p - c := by linarith
  set x := rise L a b c p with hx
  have x1 : haz L (a * c + b) * (a * (p - c)) ≤ x := rise_ge hT ha (by linarith)
  have x3 : k * (a * (p - c)) ≤ x := (mul_le_mul_of_nonneg_right (hT.haz_mono hc) (by positivity)).trans x1
  have x0 : 0 ≤ x := le_trans (by positivity) x3
  have x4 : a ≤ x / (k * d) := by
    rw [le_div_iff₀ hkd]
    calc a * (k * d) = k * (a * d) := by ring
      _ ≤ k * (a * (p - c)) := by gcongr
      _ ≤ x := x3
  have fin := hX a b x (K2 * (x / (k * d) * R + x / (k * d) * (x / (k * d) * Y))) (p - c) ha x0 (by positivity) hD x4 ?_ (fun i y e hr hz => ?_) ?_ hM
  · exact ⟨le_max_of_le_left (by rw [le_div_iff₀ k0]; linarith), le_max_of_le_right (x1.trans fin)⟩
  · have e := under_square (u := 1) (v := 1 / (k * d) + K2 * R / (k * d)) (w := K2 * Y / (k * d) ^ 2) x0 (by norm_num) (by positivity) (by positivity)
    have e' : 1 + (1 / (k * d) + K2 * R / (k * d)) * x + K2 * Y / (k * d) ^ 2 * x ^ 2 = 1 + x / (k * d) + K2 * (x / (k * d) * R + x / (k * d) * (x / (k * d) * Y)) := by
      field_simp; ring
    linarith
  · have t2 := hown i y e hr a b c hPc ha hc hz
    have t0 : 0 ≤ -(a * y + b) := by linarith
    have t4 : -(a * y + b) ≤ x / (k * d) * Y := by
      calc -(a * y + b) ≤ a * (c - y) := by linarith
        _ ≤ a * (p - y) := mul_le_mul_of_nonneg_left (by linarith) ha.le
        _ ≤ a * Y := mul_le_mul_of_nonneg_left (hY i y e) ha.le
        _ ≤ _ := by gcongr
    calc a * rev L (a * y + b) ≤ a * (K2 * (R + -(a * y + b))) := mul_le_mul_of_nonneg_left t2 ha.le
      _ = K2 * (a * R + a * -(a * y + b)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add (mul_le_mul_of_nonneg_right x4 hR0.le) (mul_le_mul x4 t4 t0 (by positivity))) hK2.le
  · obtain ⟨-, o2, o3, o4⟩ := legal_order (h j)
    exact hlose (D j) a b p c (h j).1 o3 o2 o4 hp ha (by linarith) hcl hc

lemma right_both (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) {j : ι} {p d : ℝ} (hp : (D j).starts = p) (hd : 0 < d) (M : ℝ) :
    ∃ X, ∀ a b c, 0 < a → c + d ≤ p → (D j).l ≤ (c : EReal) → 0 ≤ a * c + b → -M ≤ L.lik D a b → a * (p - c) ≤ X ∧ haz L (a * c + b) * (a * (p - c)) ≤ X := by
  obtain ⟨K2, hK2, hown⟩ := own_const hO
  obtain ⟨X, hX⟩ := right_core hT (P := fun _ _ _ => True) ⟨K2, hK2, fun i y e hr a b c _ _ _ hz => by
    have t2 := hown i y e hr 0 (-(a * y + b)) le_rfl (by linarith)
    rwa [show 0 - -(a * y + b) = a * y + b by ring] at t2⟩ h hp hd M
  exact ⟨X, fun a b c => hX a b c trivial⟩

lemma right_side (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) {j : ι} {p d : ℝ} (hp : (D j).starts = p) (hd : 0 < d) (M : ℝ) :
    ∃ X, ∀ a b c, 0 < a → c + d ≤ p → (D j).l ≤ (c : EReal) → 0 ≤ a * c + b → -M ≤ L.lik D a b → a * (p - c) ≤ X := by
  obtain ⟨X, hX⟩ := right_both hT hO h hp hd M
  exact ⟨X, fun a b c h1 h2 h3 h4 h5 => (hX a b c h1 h2 h3 h4 h5).1⟩

/-! ## Members that do not get steep

With `a` bounded the condition on failures at the end of their own windows is not needed, for any of the page's laws. -/

/-- Below `0` the density over the chance grows by a bounded factor over a bounded distance. -/
def OwnEndNear (L : Law) : Prop := ∀ T, ∃ K, 0 < K ∧ ∀ z t, z ≤ 0 → 0 ≤ t → t ≤ T → rev L (z - t) ≤ K * (rev L z + t)

lemma _root_.Surpyval.TruncatedRates.OwnEnd.near (h : OwnEnd L) : OwnEndNear L := fun _ => by
  obtain ⟨K, hK, h⟩ := h
  exact ⟨K, hK, fun z t h1 h2 _ => h z t h1 h2⟩

lemma rev_largest (z : ℝ) : rev largest z = exp (-z) := by
  have := exp_pos (-exp (-z))
  simp only [rev, largest]; field_simp

lemma _root_.Surpyval.TruncatedDefinitions.Family.ownEndNear (F : Family) : OwnEndNear F.law := by
  by_cases hF : F = .largest
  · subst hF
    refine fun T => ⟨exp T, exp_pos _, fun z t _ h1 h2 => ?_⟩
    change rev largest (z - t) ≤ exp T * (rev largest z + t)
    rw [rev_largest, rev_largest, show -(z - t) = t + -z by ring, exp_add]
    have h3 := exp_le_exp.mpr h2
    have h4 := exp_pos (-z)
    have h5 := exp_pos T
    calc exp t * exp (-z) ≤ exp T * exp (-z) := by gcongr
      _ ≤ _ := by gcongr; linarith
  · exact (F.ownEnd hF).near

/-- `left_both` at one `c`, for members that do not get steep. -/
lemma left_slow (hT : Tame L) (hO : OwnEndNear L) (h : ∀ i, (D i).Legal) {j : ι} {q c : ℝ} (hq : (D j).stops = q) (hd : q < c) (hcr : (c : EReal) ≤ (D j).r) (A M : ℝ) :
    ∃ X, ∀ a b, 0 < a → a ≤ A → a * c + b ≤ 0 → -M ≤ L.lik D a b → a * (c - q) ≤ X ∧ rev L (a * c + b) * (a * (c - q)) ≤ X := by
  obtain ⟨Y, hY0, hY⟩ := known_far D c
  obtain ⟨K2, hK2, hown⟩ := hO (|A| * Y)
  obtain ⟨X, hX⟩ := left_core hT (P := fun a _ c' => a ≤ A ∧ c' = c) ⟨K2, hK2, fun i y e hr a b c' hP ha hc => by
    obtain ⟨hA, rfl⟩ := hP
    have h1 : a * (c' - y) ≤ |A| * Y := (mul_le_mul_of_nonneg_left (hY i y e) ha.le).trans (mul_le_mul_of_nonneg_right (hA.trans (le_abs_self A)) hY0)
    exact (hT.rev_anti (by have := le_max_right 0 (a * (c' - y)); linarith)).trans (hown (a * c' + b) _ hc (le_max_left _ _) (max_le (by positivity) h1))⟩ h hq (sub_pos.mpr hd) M
  exact ⟨X, fun a b h0 hA hc hM => hX a b c ⟨hA, rfl⟩ h0 (by linarith) hcr hc hM⟩

/-- `right_both` at one `c`, for members that do not get steep. -/
lemma right_slow (hT : Tame L) (hO : OwnEndNear L) (h : ∀ i, (D i).Legal) {j : ι} {p c : ℝ} (hp : (D j).starts = p) (hd : c < p) (hcl : (D j).l ≤ (c : EReal)) (A M : ℝ) :
    ∃ X, ∀ a b, 0 < a → a ≤ A → 0 ≤ a * c + b → -M ≤ L.lik D a b → a * (p - c) ≤ X ∧ haz L (a * c + b) * (a * (p - c)) ≤ X := by
  obtain ⟨Y, hY0, hY⟩ := known_far D c
  obtain ⟨K2, hK2, hown⟩ := hO (|A| * Y)
  obtain ⟨X, hX⟩ := right_core hT (P := fun a _ c' => a ≤ A ∧ c' = c) ⟨K2, hK2, fun i y e hr a b c' hP ha hc hz => by
    obtain ⟨hA, rfl⟩ := hP
    have h1 : a * (c' - y) ≤ |A| * Y := (mul_le_mul_of_nonneg_left (hY i y e) ha.le).trans (mul_le_mul_of_nonneg_right (hA.trans (le_abs_self A)) hY0)
    have t2 := hown 0 (-(a * y + b)) le_rfl (by linarith) (by linarith)
    rwa [show 0 - -(a * y + b) = a * y + b by ring] at t2⟩ h hp (sub_pos.mpr hd) M
  exact ⟨X, fun a b h0 hA hc hM => hX a b c ⟨hA, rfl⟩ h0 (by linarith) hcl hc hM⟩

end Surpyval.TruncatedEnough
