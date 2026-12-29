import SurpyvalProofs.SolvedManyPeaksMethod

/-!
# How many looks the method takes, and where it says that the best shape is

Theorems 2 (a), (b) and 3 (a) of `docs/proofs/solved_many_peaks.rst`, for any curve whose ceilings are of the second
order on a stretch (`SecondOrder`, what Lemma 1 of the page gives).

* `halved_looks`: Theorem 2 (a). `halved_looks_peaks`: Theorem 2 (b).
* `best_shape_left`, `left_near_best`, `left_near_one_best`: Theorem 3 (a).
-/

open Set Filter Topology

namespace Surpyval.SolvedManyPeaksLooks

open SolvedManyPeaksMethod

/-- What Lemma 1 of the page gives on the stretch from `a` to `B`, for pieces of a half length up to `h₀`, about a shape
`b₀` in it at which the curve is highest. -/
structure SecondOrder (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (a B h₀ C L b₀ : ℝ) : Prop where
  /-- the curve has no jumps -/
  smooth : ContinuousOn f (Icc a B)
  /-- a piece is nowhere above its ceiling -/
  above : ∀ x y b, a ≤ x → x < y → y ≤ B → x ≤ b → b ≤ y → f b ≤ U x y
  /-- the ceiling is above the highest value on the piece by at most `C h ^ 2` -/
  tight : ∀ x y M, a ≤ x → x < y → y ≤ B → (y - x) / 2 ≤ h₀ → (∀ b, x ≤ b → b ≤ y → f b ≤ M) → U x y ≤ M + C * ((y - x) / 2) ^ 2
  /-- the last claim of the lemma, from the best shape, where the slope is 0 -/
  falls : ∀ b, a ≤ b → b ≤ B → |b - b₀| ≤ h₀ → L - C / 2 * (b - b₀) ^ 2 ≤ f b
  inside : a < b₀ ∧ b₀ < B
  best : f b₀ = L
  high : ∀ b, a ≤ b → b ≤ B → f b ≤ L

/-- One round in which no end is moved: looks, pieces dropped, the others halved. -/
def Halves (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (s t : State) : Prop :=
  ∃ H', (∀ p ∈ s.pieces, f (mid p) ≤ H') ∧ H' = t.H ∧ t.lo = s.lo ∧ t.hi = s.hi ∧ t.pieces = (kept U s H').flatMap halves

/-- A round of the method in which no end is moved is one of these. -/
lemma goes_halves {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {ε : ℝ} {s t : State} (h : Goes f U E₀ E₁ ε s t)
    (h₀ : E₀ s.lo ≤ ((t.H + ε : ℝ) : EReal))
    (h₁ : E₁ s.hi ≤ ((t.H + ε : ℝ) : EReal)) :
    Halves f U s t ∧ ∃ p ∈ kept U s t.H, t.H + ε < U p.1 p.2 := by
  obtain ⟨H', h, hs, rfl⟩ := h
  change E₀ s.lo ≤ ((H' + ε : ℝ) : EReal) at h₀
  change E₁ s.hi ≤ ((H' + ε : ℝ) : EReal) at h₁
  constructor
  · exact ⟨H', h.seen, rfl, by simp [-EReal.coe_add, next, not_lt.mpr h₀], by simp [-EReal.coe_add, next, not_lt.mpr h₁],
      by simp [-EReal.coe_add, next, not_lt.mpr h₀, not_lt.mpr h₁]⟩
  · by_contra hno
    push Not at hno
    exact hs ⟨h₀, h₁, hno⟩

/-! ## The pieces of a round -/

/-- The piece number `i` of the `2 ^ k` equal ones from `a` to `B`. -/
noncomputable def piece (a B : ℝ) (k i : ℕ) : ℝ × ℝ := (a + i * ((B - a) / 2 ^ k), a + (i + 1) * ((B - a) / 2 ^ k))

/-- All of them. -/
noncomputable def level (a B : ℝ) (k : ℕ) : List (ℝ × ℝ) := (List.range (2 ^ k)).map (piece a B k)

lemma range_double {α : Type*} (g : ℕ → α) (n : ℕ) :
    (List.range (2 * n)).map g = (List.range n).flatMap fun i => [g (2 * i), g (2 * i + 1)] := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by ring, List.range_succ, List.range_succ, List.range_succ]
    simp [ih]

lemma halves_piece (a B : ℝ) (k i : ℕ) : halves (piece a B k i) = [piece a B (k + 1) (2 * i), piece a B (k + 1) (2 * i + 1)] := by
  have h : (B - a) / 2 ^ (k + 1) = (B - a) / 2 ^ k / 2 := by rw [pow_succ, div_div]
  simp only [halves, piece, mid, h]
  congr 1
  · ext <;> push_cast <;> ring
  · congr 1
    ext <;> push_cast <;> ring

lemma level_succ (a B : ℝ) (k : ℕ) : level a B (k + 1) = (level a B k).flatMap halves := by
  rw [level, level, pow_succ, mul_comm, range_double, List.flatMap_map]
  simp only [halves_piece]

lemma length_level (a B : ℝ) (k : ℕ) : (level a B k).length = 2 ^ k := by simp [level]

lemma mem_level {a B : ℝ} (h : a < B) {k : ℕ} {p : ℝ × ℝ} (hp : p ∈ level a B k) :
    a ≤ p.1 ∧ p.1 < p.2 ∧ p.2 ≤ B ∧ p.2 - p.1 = (B - a) / 2 ^ k := by
  simp only [level, List.mem_map, List.mem_range] at hp
  obtain ⟨i, hi, rfl⟩ := hp
  have hw : 0 < (B - a) / 2 ^ k := div_pos (sub_pos.mpr h) (by positivity)
  have hi' : (i:ℝ) + 1 ≤ 2 ^ k := by exact_mod_cast hi
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [piece]
  · have : 0 ≤ (i:ℝ) * ((B - a) / 2 ^ k) := by positivity
    linarith
  · linarith
  · have := mul_le_mul_of_nonneg_right hi' hw.le
    rw [mul_div_cancel₀ _ (by positivity : (2:ℝ) ^ k ≠ 0)] at this
    linarith
  · ring

/-- Whole numbers in a stretch are at most one more than its length. -/
lemma card_between (t : Finset ℕ) {u v : ℝ} (huv : u ≤ v + 1) (h : ∀ i ∈ t, u ≤ i ∧ (i:ℝ) ≤ v) : (t.card : ℝ) ≤ v - u + 1 := by
  rcases t.eq_empty_or_nonempty with rfl | hne
  · simp only [Finset.card_empty, Nat.cast_zero]; linarith
  · have hsub : t ⊆ Finset.Icc (t.min' hne) (t.max' hne) := fun i hi =>
      Finset.mem_Icc.mpr ⟨t.min'_le i hi, t.le_max' i hi⟩
    have hc := Finset.card_le_card hsub
    rw [Nat.card_Icc] at hc
    have hle : t.min' hne ≤ t.max' hne := t.min'_le _ (t.max'_mem hne)
    have h₀ := (h _ (t.min'_mem hne)).1
    have h₁ := (h _ (t.max'_mem hne)).2
    have : (t.card : ℝ) ≤ (t.max' hne : ℝ) + 1 - (t.min' hne : ℝ) := by
      have : t.card + t.min' hne ≤ t.max' hne + 1 := by omega
      have : ((t.card + t.min' hne : ℕ) : ℝ) ≤ ((t.max' hne + 1 : ℕ) : ℝ) := by exact_mod_cast this
      push_cast at this
      linarith
    linarith

/-! ## The rounds -/

section Rounds

variable {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {a B h₀ C L b₀ : ℝ} {s : ℕ → State} {K : ℕ}

/-- The rounds from the one piece between two ends that stand, `K` of them. -/
structure Rounds (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (a B L : ℝ) (s : ℕ → State) (K : ℕ) : Prop where
  lo : (s 0).lo = a
  hi : (s 0).hi = B
  one : (s 0).pieces = [(a, B)]
  low : ∀ k ≤ K, (s k).H ≤ L
  goes : ∀ k < K, Halves f U (s k) (s (k + 1))

lemma Rounds.sub (h : Rounds f U a B L s K) {k : ℕ} (hk : k ≤ K) : ((s k).pieces).Sublist (level a B k) := by
  induction k with
  | zero => rw [h.one]; simp [level, piece]
  | succ k ih =>
    obtain ⟨H', -, -, -, -, e⟩ := h.goes k hk
    rw [e, level_succ]
    exact (List.filter_sublist.trans (ih (Nat.le_of_succ_le hk))).flatMap _

/-- The best shape is in a piece that is left. -/
lemma Rounds.holds (h : Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) {k : ℕ} (hk : k ≤ K) :
    ∃ p ∈ (s k).pieces, p.1 ≤ b₀ ∧ b₀ ≤ p.2 := by
  have hab := hs.inside.1.trans hs.inside.2
  induction k with
  | zero => exact ⟨(a, B), by rw [h.one]; exact List.mem_singleton_self _, hs.inside.1.le, hs.inside.2.le⟩
  | succ k ih =>
    obtain ⟨p, hp, i₀, i₁⟩ := ih (Nat.le_of_succ_le hk)
    obtain ⟨H', -, eH, -, -, e⟩ := h.goes k hk
    obtain ⟨j₀, j₁, j₂, -⟩ := mem_level hab ((h.sub (Nat.le_of_succ_le hk)).subset hp)
    obtain ⟨q, hq, l₀, l₁, -⟩ := half_with i₀ i₁
    refine ⟨q, ?_, l₀, l₁⟩
    rw [e, List.mem_flatMap]
    refine ⟨p, mem_kept.mpr ⟨hp, ?_⟩, hq⟩
    rw [eH]
    exact (h.low _ hk).trans (hs.best ▸ hs.above _ _ _ j₀ j₁ j₂ i₀ i₁)

/-- After a round with pieces of the half length `h ≤ h₀` the highest value seen is at least `L - C h ^ 2 / 2`. -/
lemma Rounds.seen (h : Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) (hC : 0 ≤ C) {k : ℕ} (hk : k < K)
    (hh : (B - a) / 2 ^ k / 2 ≤ h₀) : L - C / 2 * ((B - a) / 2 ^ k / 2) ^ 2 ≤ (s (k + 1)).H := by
  have hab := hs.inside.1.trans hs.inside.2
  obtain ⟨p, hp, i₀, i₁⟩ := h.holds hs hk.le
  obtain ⟨H', hl, eH, -, -, -⟩ := h.goes k hk
  obtain ⟨j₀, j₁, j₂, j₃⟩ := mem_level hab ((h.sub hk.le).subset hp)
  have near : |mid p - b₀| ≤ (B - a) / 2 ^ k / 2 := by
    rw [← j₃, abs_le, mid]; constructor <;> linarith
  have hm := hs.falls (mid p) (by rw [mid]; linarith) (by rw [mid]; linarith) (near.trans hh)
  have hsq : (mid p - b₀) ^ 2 ≤ ((B - a) / 2 ^ k / 2) ^ 2 := by
    rw [← sq_abs (mid p - b₀)]
    exact pow_le_pow_left₀ (abs_nonneg _) near 2
  have := mul_le_mul_of_nonneg_left hsq (by linarith : 0 ≤ C / 2)
  rw [← eH]
  linarith [hl p hp]

/-- **(*)** in the proof: a piece left has a shape at which the curve is within `3 C h ^ 2 / 2` of the highest value. -/
lemma Rounds.left_high (h : Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) (hC : 0 ≤ C) {k : ℕ} (hk : k < K)
    (hh : (B - a) / 2 ^ k / 2 ≤ h₀) {p : ℝ × ℝ} (hp : p ∈ kept U (s k) (s (k + 1)).H) :
    ∃ y, p.1 ≤ y ∧ y ≤ p.2 ∧ L - 3 / 2 * C * ((B - a) / 2 ^ k / 2) ^ 2 ≤ f y := by
  have hab := hs.inside.1.trans hs.inside.2
  obtain ⟨hp, hU⟩ := mem_kept.mp hp
  obtain ⟨j₀, j₁, j₂, j₃⟩ := mem_level hab ((h.sub hk.le).subset hp)
  obtain ⟨y, hy, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr j₁.le)
    (hs.smooth.mono (Icc_subset_Icc j₀ j₂))
  refine ⟨y, hy.1, hy.2, ?_⟩
  have ht := hs.tight p.1 p.2 (f y) j₀ j₁ j₂ (by rw [j₃]; exact hh) fun b i₀ i₁ => top ⟨i₀, i₁⟩
  rw [j₃] at ht
  linarith [h.seen hs hC hk hh]

/-- A round after which some ceiling is above `H + ε` has pieces that are not short. -/
lemma Rounds.long (h : Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) (hC : 0 ≤ C) {ε : ℝ} {k : ℕ} (hk : k < K)
    (hgo : ∃ p ∈ kept U (s k) (s (k + 1)).H, (s (k + 1)).H + ε < U p.1 p.2) :
    h₀ < (B - a) / 2 ^ k / 2 ∨ ε < 3 / 2 * C * ((B - a) / 2 ^ k / 2) ^ 2 := by
  by_contra hno
  push Not at hno
  obtain ⟨hh, hε⟩ := hno
  have hab := hs.inside.1.trans hs.inside.2
  obtain ⟨p, hp, hU⟩ := hgo
  obtain ⟨j₀, j₁, j₂, j₃⟩ := mem_level hab ((h.sub hk.le).subset (mem_kept.mp hp).1)
  have ht := hs.tight p.1 p.2 L j₀ j₁ j₂ (by rw [j₃]; exact hh) fun b i₀ i₁ => hs.high b (j₀.trans i₀) (i₁.trans j₂)
  rw [j₃] at ht
  linarith [h.seen hs hC hk hh]

lemma pow_le_of_long (hD : 0 < B - a) (hh₀ : 0 < h₀) {η : ℝ} (hη : 0 < η) {k : ℕ}
    (h : h₀ < (B - a) / 2 ^ k / 2 ∨ η ≤ 3 / 2 * C * ((B - a) / 2 ^ k / 2) ^ 2) :
    2 * (2:ℝ) ^ (k + 1) ≤ 2 * (B - a) / h₀ + (B - a) * √(6 * C / η) := by
  set D := B - a
  have hpow : (0:ℝ) < 2 ^ (k + 1) := by positivity
  have e : D / 2 ^ k / 2 = D / 2 ^ (k + 1) := by rw [pow_succ, div_div]
  rw [e] at h
  have hroot : 0 ≤ D * √(6 * C / η) := by positivity
  rcases h with h | h
  · have : (2:ℝ) ^ (k + 1) ≤ D / h₀ := by
      rw [lt_div_iff₀ hpow] at h
      rw [le_div_iff₀ hh₀]; linarith
    have e' : 2 * D / h₀ = 2 * (D / h₀) := by ring
    linarith
  · have : 2 * (2:ℝ) ^ (k + 1) ≤ D * √(6 * C / η) := by
      have h2 : (2 * (2:ℝ) ^ (k + 1) / D) ^ 2 ≤ 6 * C / η := by
        rw [le_div_iff₀ hη]
        rw [div_pow, ← mul_div_assoc, le_div_iff₀ (by positivity)] at h
        rw [div_pow, div_mul_eq_mul_div, div_le_iff₀ (by positivity), mul_pow]
        nlinarith
      have := Real.le_sqrt_of_sq_le h2
      rw [div_le_iff₀ hD] at this
      linarith
    have : 0 ≤ 2 * D / h₀ := by positivity
    linarith

lemma sum_pow (K : ℕ) : ∑ k ∈ Finset.range (K + 1), (2:ℝ) ^ k = 2 * 2 ^ K - 1 := by
  induction K with
  | zero => norm_num
  | succ K ih => rw [Finset.sum_range_succ, ih, pow_succ]; ring

lemma Rounds.length_le (h : Rounds f U a B L s K) {k : ℕ} (hk : k ≤ K) : ((s k).pieces.length : ℝ) ≤ 2 ^ k := by
  have := (h.sub hk).length_le
  rw [length_level] at this
  exact_mod_cast this

/-- The looks of the first rounds, up to one whose pieces are not short. -/
lemma Rounds.first_looks (h : Rounds f U a B L s K) (hD : 0 < B - a) (hh₀ : 0 < h₀) {η : ℝ} (hη : 0 < η) {N : ℕ}
    (hN : N ≤ K) (hlong : ∀ k < N, h₀ < (B - a) / 2 ^ k / 2 ∨ η ≤ 3 / 2 * C * ((B - a) / 2 ^ k / 2) ^ 2) :
    ∑ k ∈ Finset.range (N + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - a) / h₀ + (B - a) * √(6 * C / η) := by
  have hle : ∑ k ∈ Finset.range (N + 1), ((s k).pieces.length : ℝ) ≤ 2 * 2 ^ N - 1 := by
    rw [← sum_pow]
    exact Finset.sum_le_sum fun k hk => h.length_le ((Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)).trans hN)
  have h₁ : 0 ≤ 2 * (B - a) / h₀ := by positivity
  have h₂ : 0 ≤ (B - a) * √(6 * C / η) := by positivity
  rcases N with _ | N
  · simp only [zero_add, Finset.sum_range_one, pow_zero] at hle ⊢
    linarith
  · have := pow_le_of_long hD hh₀ hη (hlong N N.lt_succ_self)
    linarith

/-- **Theorem 2 (a)** of solved_many_peaks.rst: with the pieces from halving a stretch of the length `B - a` at whose ends
the method stands, the looks of all rounds, the one that ends it too, are at most
`1 + 2 (B - a) / h₀ + (B - a) √(6 C / ε)`. -/
theorem halved_looks (h : Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) (hh₀ : 0 < h₀) (hC : 0 ≤ C) {ε : ℝ}
    (hε : 0 < ε) (hgo : ∀ k < K, ∃ p ∈ kept U (s k) (s (k + 1)).H, (s (k + 1)).H + ε < U p.1 p.2) :
    ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - a) / h₀ + (B - a) * √(6 * C / ε) :=
  h.first_looks (sub_pos.mpr (hs.inside.1.trans hs.inside.2)) hh₀ hε le_rfl fun _ hk =>
    (h.long hs hC hk (hgo _ hk)).imp id le_of_lt

/-- The pieces of a round that come within `ρ` of one shape are at most `ρ / h + 2`. -/
lemma near_pieces (hab : a < B) {k : ℕ} {l : List (ℝ × ℝ)} (hl : l.Sublist (level a B k)) {ρ : ℝ} (hρ : 0 ≤ ρ) (tops : Finset ℝ)
    (hn : ∀ p ∈ l, ∃ t ∈ tops, ∃ y, p.1 ≤ y ∧ y ≤ p.2 ∧ |y - t| ≤ ρ) :
    (l.length : ℝ) ≤ tops.card * (ρ / ((B - a) / 2 ^ k / 2) + 2) := by
  classical
  set w := (B - a) / 2 ^ k with hw'
  have hw : 0 < w := div_pos (sub_pos.mpr hab) (by positivity)
  let Q : ℝ → ℝ × ℝ → Prop := fun t p => ∃ y, p.1 ≤ y ∧ y ≤ p.2 ∧ |y - t| ≤ ρ
  let I : Finset ℕ := (Finset.range (2 ^ k)).filter fun i => ∃ t ∈ tops, Q t (piece a B k i)
  have hlen : l.length ≤ I.card := by
    have h₁ : l.Sublist ((level a B k).filter fun p => ∃ t ∈ tops, Q t p) := by
      have := hl.filter fun p => decide (∃ t ∈ tops, Q t p)
      rwa [List.filter_eq_self.mpr fun p hp => decide_eq_true (hn p hp)] at this
    refine h₁.length_le.trans (le_of_eq ?_)
    rw [level, List.filter_map, List.length_map]
    rfl
  have hsub : I ⊆ tops.biUnion fun t => (Finset.range (2 ^ k)).filter fun i => Q t (piece a B k i) := by
    intro i hi
    obtain ⟨hi, t, ht, hq⟩ := Finset.mem_filter.mp hi
    exact Finset.mem_biUnion.mpr ⟨t, ht, Finset.mem_filter.mpr ⟨hi, hq⟩⟩
  have one : ∀ t ∈ tops, (((Finset.range (2 ^ k)).filter fun i => Q t (piece a B k i)).card : ℝ) ≤ ρ / (w / 2) + 2 := by
    intro t _
    have := card_between ((Finset.range (2 ^ k)).filter fun i => Q t (piece a B k i)) (u := (t - ρ - a) / w - 1)
      (v := (t + ρ - a) / w) (by
        have : (t - ρ - a) / w ≤ (t + ρ - a) / w := by gcongr; linarith
        linarith) (by
        intro i hi
        obtain ⟨-, y, h₀, h₁, h₂⟩ := Finset.mem_filter.mp hi
        simp only [piece, ← hw'] at h₀ h₁
        rw [abs_le] at h₂
        constructor
        · rw [sub_le_iff_le_add, div_le_iff₀ hw]; linarith
        · rw [le_div_iff₀ hw]; linarith)
    refine this.trans (le_of_eq ?_)
    field_simp
    ring
  calc (l.length : ℝ) ≤ I.card := by exact_mod_cast hlen
    _ ≤ (tops.biUnion fun t => (Finset.range (2 ^ k)).filter fun i => Q t (piece a B k i)).card := by
      exact_mod_cast Finset.card_le_card hsub
    _ ≤ ∑ t ∈ tops, (((Finset.range (2 ^ k)).filter fun i => Q t (piece a B k i)).card : ℝ) := by
      exact_mod_cast Finset.card_biUnion_le
    _ ≤ ∑ t ∈ tops, (ρ / (w / 2) + 2) := Finset.sum_le_sum one
    _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]

lemma length_halved (l : List (ℝ × ℝ)) : (l.flatMap halves).length = 2 * l.length := by
  induction l with
  | nil => rfl
  | cons p l ih => simp only [List.flatMap_cons, List.length_append, ih, List.length_cons, halves, List.length_nil]; ring

/-- **Theorem 2 (b)** of solved_many_peaks.rst: let the highest value be had at `J` shapes only, `tops`, let the curve fall
from each like a parabola of the bend `c` up to the distance `r`, and be lower by `η` farther from all of them. Then the
looks grow with `log₂ (η / ε)` only. -/
theorem halved_looks_peaks (h : Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) (hh₀ : 0 < h₀) (hC : 0 ≤ C)
    {ε η c r : ℝ} (hε : 0 < ε) (hεη : ε ≤ η) (hc : 0 < c) (tops : Finset ℝ)
    (hnear : ∀ t ∈ tops, ∀ b, a ≤ b → b ≤ B → |b - t| ≤ r → f b ≤ L - c / 2 * (b - t) ^ 2)
    (hfar : ∀ b, a ≤ b → b ≤ B → (∀ t ∈ tops, r < |b - t|) → f b ≤ L - η)
    (hgo : ∀ k < K, ∃ p ∈ kept U (s k) (s (k + 1)).H, (s (k + 1)).H + ε < U p.1 p.2) :
    ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤
      1 + 2 * (B - a) / h₀ + (B - a) * √(6 * C / η) +
        2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) := by
  classical
  have hab := hs.inside.1.trans hs.inside.2
  have hD := sub_pos.mpr hab
  have hη := hε.trans_le hεη
  have hlog : 0 ≤ Real.logb 2 (η / ε) := Real.logb_nonneg one_lt_two ((one_le_div hε).mpr hεη)
  have hlast : 0 ≤ 2 * (tops.card : ℝ) * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) := by positivity
  let Q : ℕ → Prop := fun k => h₀ < (B - a) / 2 ^ k / 2 ∨ η ≤ 3 / 2 * C * ((B - a) / 2 ^ k / 2) ^ 2
  by_cases hex : ∃ k, k < K ∧ ¬Q k
  swap
  · push Not at hex
    linarith [h.first_looks hD hh₀ hη le_rfl hex]
  -- the first round with short pieces
  set N := Nat.find hex
  obtain ⟨hNK, hNQ⟩ := Nat.find_spec hex
  have first := h.first_looks hD hh₀ hη hNK.le fun k hk => by
    by_contra hq; exact Nat.find_min hex hk ⟨hk.trans hNK, hq⟩
  have half : ∀ {i j : ℕ}, i ≤ j → (B - a) / 2 ^ j / 2 ≤ (B - a) / 2 ^ i / 2 := by
    intro i j hij
    have : (2:ℝ) ^ i ≤ 2 ^ j := pow_le_pow_right₀ one_le_two hij
    gcongr
  have small : ∀ k ≥ N, (B - a) / 2 ^ k / 2 ≤ h₀ ∧ 3 / 2 * C * ((B - a) / 2 ^ k / 2) ^ 2 < η := by
    intro k hk
    have hq : ¬Q N := hNQ
    simp only [Q, not_or, not_lt, not_le] at hq
    refine ⟨(half hk).trans hq.1, lt_of_le_of_lt ?_ hq.2⟩
    have := half hk
    gcongr
  -- each later round has few pieces
  have few : ∀ k, N ≤ k → k < K → ((s (k + 1)).pieces.length : ℝ) ≤ 2 * tops.card * (√(3 * C / c) + 3) := by
    intro k hk hkK
    obtain ⟨hh, h3⟩ := small k hk
    set w := (B - a) / 2 ^ k / 2 with hw'
    have hw : 0 < w := by positivity
    have hnear' := near_pieces hab (List.filter_sublist.trans (h.sub hkK.le) : (kept U (s k) (s (k + 1)).H).Sublist _)
      (ρ := w * √(3 * C / c)) (by positivity) tops (by
        intro p hp
        obtain ⟨y, i₀, i₁, hy⟩ := h.left_high hs hC hkK hh hp
        rw [← hw'] at hy
        obtain ⟨j₀, j₁, j₂, -⟩ := mem_level hab ((h.sub hkK.le).subset (mem_kept.mp hp).1)
        have ex : ∃ t ∈ tops, |y - t| ≤ r := by
          by_contra hno
          push Not at hno
          linarith [hfar y (j₀.trans i₀) (i₁.trans j₂) hno]
        obtain ⟨t, ht, hr⟩ := ex
        refine ⟨t, ht, y, i₀, i₁, ?_⟩
        have h4 := hnear t ht y (j₀.trans i₀) (i₁.trans j₂) hr
        have h5 : (y - t) ^ 2 ≤ w ^ 2 * (3 * C / c) := by
          rw [← mul_div_assoc, le_div_iff₀ hc]; linarith
        rw [← Real.sqrt_sq_eq_abs]
        refine (Real.sqrt_le_sqrt h5).trans (le_of_eq ?_)
        rw [Real.sqrt_mul (sq_nonneg w), Real.sqrt_sq hw.le])
    obtain ⟨H', -, eH, -, -, e⟩ := h.goes k hkK
    rw [e, length_halved, eH]
    push_cast
    rw [← hw', mul_div_cancel_left₀ _ hw.ne'] at hnear'
    change ((kept U (s k) (s (k + 1)).H).length : ℝ) ≤ _ at hnear'
    have : (0:ℝ) ≤ tops.card := Nat.cast_nonneg _
    nlinarith
  -- and there are few of them
  have rounds : ((K - N : ℕ) : ℝ) ≤ 1 + 1 / 2 * Real.logb 2 (η / ε) := by
    obtain ⟨m, hm⟩ : ∃ m, K = N + m + 1 := ⟨K - N - 1, by omega⟩
    have hlast : ε < 3 / 2 * C * ((B - a) / 2 ^ (N + m) / 2) ^ 2 :=
      (h.long hs hC (k := N + m) (by omega) (hgo _ (by omega))).resolve_left (not_lt.mpr (small _ (Nat.le_add_right _ _)).1)
    have hfirst : 3 / 2 * C * ((B - a) / 2 ^ N / 2) ^ 2 < η := (small N le_rfl).2
    have hp : (0:ℝ) < 2 ^ (2 * m) := by positivity
    have e : ((B - a) / 2 ^ (N + m) / 2) ^ 2 * 2 ^ (2 * m) = ((B - a) / 2 ^ N / 2) ^ 2 := by
      rw [pow_add, mul_comm 2 m, pow_mul (2:ℝ) m 2]; field_simp
    have h4 : (2:ℝ) ^ (2 * m) ≤ η / ε := by
      rw [le_div_iff₀ hε]
      have := mul_lt_mul_of_pos_right hlast hp
      rw [mul_assoc (3 / 2 * C), e] at this
      linarith
    have h5 : (2 * m : ℝ) ≤ Real.logb 2 (η / ε) := by
      rw [Real.le_logb_iff_rpow_le one_lt_two (by positivity)]
      calc (2:ℝ) ^ (2 * m : ℝ) = 2 ^ (2 * m) := by rw [← Real.rpow_natCast]; push_cast; rfl
        _ ≤ _ := h4
    rw [hm, show N + m + 1 - N = m + 1 by omega]
    push_cast
    linarith
  have split : ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) =
      ∑ k ∈ Finset.range (N + 1), ((s k).pieces.length : ℝ) + ∑ k ∈ Finset.Ico N K, ((s (k + 1)).pieces.length : ℝ) := by
    rw [Finset.sum_Ico_add' (fun k => ((s k).pieces.length : ℝ)) N K 1, ← Finset.sum_range_add_sum_Ico _ (by omega : N + 1 ≤ K + 1)]
  have later : ∑ k ∈ Finset.Ico N K, ((s (k + 1)).pieces.length : ℝ) ≤ (K - N : ℕ) * (2 * tops.card * (√(3 * C / c) + 3)) := by
    refine (Finset.sum_le_sum fun k hk => few k (Finset.mem_Ico.mp hk).1 (Finset.mem_Ico.mp hk).2).trans (le_of_eq ?_)
    rw [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul]
  have : ((K - N : ℕ) : ℝ) * (2 * tops.card * (√(3 * C / c) + 3)) ≤
      (1 + 1 / 2 * Real.logb 2 (η / ε)) * (2 * tops.card * (√(3 * C / c) + 3)) :=
    mul_le_mul_of_nonneg_right rounds (by positivity)
  rw [split]
  linarith

/-! ## Where the best shape is -/

/-- A best shape between the ends is in a piece that has not been dropped. -/
lemma best_shape_held {E₀ E₁ : ℝ → EReal} {best : EReal} (hc : Ceilings f U E₀ E₁ best) {L : ℝ} (hL : ∀ b > 0, f b ≤ L)
    (hbest : best ≤ L) {t₀ t : State} (h₀ : Begins f best t₀) {ε : ℝ} (h : Relation.ReflTransGen (Goes f U E₀ E₁ ε) t₀ t)
    {b : ℝ} (htop : f b = L) (i₀ : t.lo ≤ b) (i₁ : b ≤ t.hi) : ∃ p ∈ t.pieces, p.1 ≤ b ∧ b ≤ p.2 := by
  induction h with
  | refl => exact ⟨(t₀.lo, t₀.hi), by rw [h₀.one]; exact List.mem_singleton_self _, i₀, i₁⟩
  | @tail u v hu h ih =>
    have su := reached_sound hc hL hbest h₀ hu
    obtain ⟨H', h, -, rfl⟩ := h
    by_cases j₀ : u.lo ≤ b
    · by_cases j₁ : b ≤ u.hi
      · obtain ⟨p, hp, k₀, k₁⟩ := ih j₀ j₁
        obtain ⟨q, hq, l₀, l₁, -⟩ := half_with k₀ k₁
        refine ⟨q, half_in_next (mem_kept.mpr ⟨hp, ?_⟩) hq, l₀, l₁⟩
        exact (looked_low hL su.low h).trans (htop ▸ hc.above _ _ _ (su.pos.trans_le (su.inside p hp).1) k₀ k₁)
      · by_cases hE : ((H' + ε : ℝ) : EReal) < E₁ u.hi
        · simp only [next, hE, ite_true] at i₁
          exact ⟨(u.hi, 2 * u.hi), by simp [-EReal.coe_add, next, hE], (not_le.mp j₁).le, i₁⟩
        · simp only [next, hE, ite_false] at i₁
          exact absurd i₁ j₁
    · by_cases hE : ((H' + ε : ℝ) : EReal) < E₀ u.lo
      · simp only [next, hE, ite_true] at i₀
        exact ⟨(u.lo / 2, u.lo), by simp [-EReal.coe_add, next, hE], i₀, (not_le.mp j₀).le⟩
      · simp only [next, hE, ite_false] at i₀
        exact absurd i₀ j₀

/-- **Theorem 3 (a)** of solved_many_peaks.rst, its first claim: every shape with the highest value is in a piece that is
left, after any number of rounds, or beyond an end whose ceiling is not below `H`. -/
theorem best_shape_left {E₀ E₁ : ℝ → EReal} {best : EReal} (hc : Ceilings f U E₀ E₁ best) {L : ℝ} (hL : ∀ b > 0, f b ≤ L)
    (hbest : best ≤ L) {t₀ t : State} (h₀ : Begins f best t₀) {ε : ℝ} (h : Relation.ReflTransGen (Goes f U E₀ E₁ ε) t₀ t)
    {H' : ℝ} (hlook : Looked f t H') {b : ℝ} (hb : 0 < b) (htop : f b = L) :
    (b < t.lo ∧ (H' : EReal) ≤ E₀ t.lo) ∨ (t.hi < b ∧ (H' : EReal) ≤ E₁ t.hi) ∨ ∃ p ∈ kept U t H', p.1 ≤ b ∧ b ≤ p.2 := by
  have ht := reached_sound hc hL hbest h₀ h
  have low := looked_low hL ht.low hlook
  rcases lt_or_ge b t.lo with i₀ | i₀
  · exact Or.inl ⟨i₀, (EReal.coe_le_coe_iff.mpr low).trans (htop ▸ hc.above₀ _ _ hb i₀.le)⟩
  rcases lt_or_ge t.hi b with i₁ | i₁
  · exact Or.inr (Or.inl ⟨i₁, (EReal.coe_le_coe_iff.mpr low).trans (htop ▸ hc.above₁ _ _ (ht.pos.trans ht.lt) i₁.le)⟩)
  obtain ⟨p, hp, j₀, j₁⟩ := best_shape_held hc hL hbest h₀ h htop i₀ i₁
  refine Or.inr (Or.inr ⟨p, mem_kept.mpr ⟨hp, ?_⟩, j₀, j₁⟩)
  exact low.trans (htop ▸ hc.above _ _ _ (ht.pos.trans_le (ht.inside p hp).1) j₀ j₁)

/-- **Theorem 3 (a)** of solved_many_peaks.rst, its second claim: go on halving the stretch between two ends that stand. Then
the largest distance from a point of the pieces left to the nearest best shape tends to 0. (That the best shapes are all
in that stretch, beyond whose ends the ceilings are below `H`, is the first claim.) -/
theorem left_near_best (h : ∀ K, Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) (hh₀ : 0 < h₀) (hC : 0 ≤ C) {δ : ℝ}
    (hδ : 0 < δ) : ∃ N, ∀ k ≥ N, ∀ p ∈ kept U (s k) (s (k + 1)).H, ∀ x, p.1 ≤ x → x ≤ p.2 →
      ∃ b, a ≤ b ∧ b ≤ B ∧ f b = L ∧ |x - b| < δ := by
  have hab := hs.inside.1.trans hs.inside.2
  by_contra hno
  push Not at hno
  choose k hk p hp x i₀ i₁ hx using hno
  have small : Tendsto (fun k : ℕ => (B - a) / 2 ^ k / 2) atTop (𝓝 0) := by
    have := (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1/2 : ℝ)) (by norm_num) (by norm_num)).const_mul ((B - a) / 2)
    rw [mul_zero] at this
    exact this.congr fun k => by rw [one_div, inv_pow]; ring
  have hkt : Tendsto k atTop atTop := tendsto_atTop_mono hk tendsto_id
  have small' := small.comp hkt
  obtain ⟨N, hN⟩ := eventually_atTop.mp (small'.eventually (gt_mem_nhds hh₀))
  -- in each of these pieces a point that is nearly as high as the best
  have hy : ∀ n, ∃ y, a ≤ y ∧ y ≤ B ∧ |x (N + n) - y| ≤ 2 * ((B - a) / 2 ^ k (N + n) / 2) ∧
      L - 3 / 2 * C * ((B - a) / 2 ^ k (N + n) / 2) ^ 2 ≤ f y := by
    intro n
    have hr := h (k (N + n) + 1)
    obtain ⟨y, j₀, j₁, hy⟩ := hr.left_high hs hC (Nat.lt_succ_self _) (hN _ (Nat.le_add_right _ _)).le (hp (N + n))
    obtain ⟨l₀, l₁, l₂, l₃⟩ := mem_level hab ((hr.sub (Nat.le_succ _)).subset (mem_kept.mp (hp (N + n))).1)
    refine ⟨y, l₀.trans j₀, j₁.trans l₂, ?_, hy⟩
    rw [mul_div_cancel₀ _ two_ne_zero, ← l₃, abs_le]
    constructor <;> linarith [i₀ (N + n), i₁ (N + n)]
  choose y y₀ y₁ near high using hy
  obtain ⟨b, hb, φ, hφ, lim⟩ := isCompact_Icc.tendsto_subseq fun n => (⟨y₀ n, y₁ n⟩ : y n ∈ Icc a B)
  have shift : Tendsto (fun n => N + φ n) atTop atTop := tendsto_atTop_mono (fun n => Nat.le_add_left _ _) hφ.tendsto_atTop
  have small'' : Tendsto (fun n => (B - a) / 2 ^ k (N + φ n) / 2) atTop (𝓝 0) := small'.comp shift
  have hfb : f b = L := by
    refine le_antisymm (hs.high b hb.1 hb.2) ?_
    have h₁ : Tendsto (fun n => f (y (φ n))) atTop (𝓝 (f b)) :=
      (hs.smooth b hb).tendsto.comp (tendsto_nhdsWithin_iff.mpr ⟨lim, Eventually.of_forall fun n => ⟨y₀ _, y₁ _⟩⟩)
    have h₂ : Tendsto (fun n => L - 3 / 2 * C * ((B - a) / 2 ^ k (N + φ n) / 2) ^ 2) atTop (𝓝 L) := by
      have := ((small''.pow 2).const_mul (3 / 2 * C)).const_sub L
      simpa using this
    exact le_of_tendsto_of_tendsto' h₂ h₁ fun n => high (φ n)
  have h₃ : Tendsto (fun n => 2 * ((B - a) / 2 ^ k (N + φ n) / 2)) atTop (𝓝 0) := by simpa using small''.const_mul 2
  obtain ⟨n, hn, hn'⟩ := ((h₃.eventually (gt_mem_nhds (half_pos hδ))).and
    (lim.eventually (Metric.ball_mem_nhds b (half_pos hδ)))).exists
  have hn'' : |y (φ n) - b| < δ / 2 := by simpa [Real.dist_eq] using hn'
  refine absurd (hx (N + φ n) b hb.1 hb.2 hfb) (not_le.mpr ?_)
  calc |x (N + φ n) - b| ≤ |x (N + φ n) - y (φ n)| + |y (φ n) - b| := abs_sub_le _ _ _
    _ < δ := by linarith [near (φ n)]

/-- **Theorem 3 (a)**, its last claim: if there is one best shape, the pieces left are all in a stretch about it whose length
tends to 0, and one of them holds it. -/
theorem left_near_one_best (h : ∀ K, Rounds f U a B L s K) (hs : SecondOrder f U a B h₀ C L b₀) (hh₀ : 0 < h₀) (hC : 0 ≤ C)
    (one : ∀ b, a ≤ b → b ≤ B → f b = L → b = b₀) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N, ∀ k ≥ N, (∀ p ∈ kept U (s k) (s (k + 1)).H, b₀ - δ < p.1 ∧ p.2 < b₀ + δ) ∧
      ∃ p ∈ kept U (s k) (s (k + 1)).H, p.1 ≤ b₀ ∧ b₀ ≤ p.2 := by
  have hab := hs.inside.1.trans hs.inside.2
  obtain ⟨N, hN⟩ := left_near_best h hs hh₀ hC hδ
  refine ⟨N, fun k hk => ⟨fun p hp => ?_, ?_⟩⟩
  · have hlt := (mem_level hab (((h k).sub le_rfl).subset (mem_kept.mp hp).1)).2.1
    obtain ⟨b, i₀, i₁, hb, hn⟩ := hN k hk p hp p.1 le_rfl hlt.le
    obtain ⟨b', j₀, j₁, hb', hn'⟩ := hN k hk p hp p.2 hlt.le le_rfl
    rw [one b i₀ i₁ hb, abs_lt] at hn
    rw [one b' j₀ j₁ hb', abs_lt] at hn'
    exact ⟨by linarith, by linarith⟩
  · obtain ⟨p, hp, i₀, i₁⟩ := (h k).holds hs le_rfl
    obtain ⟨j₀, j₁, j₂, -⟩ := mem_level hab (((h k).sub le_rfl).subset hp)
    exact ⟨p, mem_kept.mpr ⟨hp, ((h (k + 1)).low _ le_rfl).trans (hs.best ▸ hs.above _ _ _ j₀ j₁ j₂ i₀ i₁)⟩, i₀, i₁⟩

end Rounds

end Surpyval.SolvedManyPeaksLooks

#print axioms Surpyval.SolvedManyPeaksLooks.halved_looks
#print axioms Surpyval.SolvedManyPeaksLooks.halved_looks_peaks
#print axioms Surpyval.SolvedManyPeaksLooks.best_shape_left
#print axioms Surpyval.SolvedManyPeaksLooks.left_near_best
#print axioms Surpyval.SolvedManyPeaksLooks.left_near_one_best
