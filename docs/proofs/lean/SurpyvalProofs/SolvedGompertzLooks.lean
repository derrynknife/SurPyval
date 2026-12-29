import SurpyvalProofs.SolvedGompertzRight
import SurpyvalProofs.SolvedManyPeaksWeibull

/-!
# How many looks the method takes for a Gompertz, and where it says that the best shape is

Theorem 2 of `docs/proofs/solved_gompertz.rst`: Theorem 2 (a), (b) and Theorem 3 (a) of the first page, for the rows of a Gompertz on any stretch `[b₀, B]` of the line at whose ends the method stands, 0 inside it or not
(`gomp_looks`, `gomp_looks_peaks`, `gomp_left_near_best`, `line_best_shape_left`). The counts are those of `SolvedManyPeaksLooks.lean`, for any curve. The ceilings are those of Lemma 1 (b).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzLooks

open SolvedManyPeaksMethod (State mid halves kept Stops half_with mem_kept)
open SolvedManyPeaksLooks SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedGompertzCurve
open SolvedManyPeaksWeibull (second_order_of)
open SolvedGompertzMethod

variable {rows : List Row}

/-- What Lemma 1 (b) gives on a stretch: `C`, and the slope `d` at the middle of each piece. -/
structure GLemma1 (rows : List Row) (b₀ B C : ℝ) (d : ℝ → ℝ) : Prop where
  nonneg : 0 ≤ C
  near : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |gHighest rows b - (gHighest rows m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2

/-- There are such numbers for any rows with (D), and `d` is the slope of the likelihood in the shape at the best rate. -/
lemma glemma1_holds (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) (b₀ B : ℝ) :
    ∃ C, ∃ t : ℝ → ℝ, (∀ m ∈ Icc b₀ B, 0 ≤ t m ∧ (m, t m) ∈ gDomain rows ∧ gHighest rows m = gTwo rows (m, t m)) ∧
      GLemma1 rows b₀ B C fun m => SolvedManyPeaksBend.inShape (gTwo rows) (m, t m) := by
  obtain ⟨C, hC, t, ht, hf⟩ := gomp_near_tangent h hD (b₀ := b₀) (B := B)
  exact ⟨C, t, ht, hC, hf⟩

/-- A round of the method on the line in which no end is moved. -/
lemma line_goes_halves {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {ε : ℝ} {s t : State} (h : Goes f U E₀ E₁ ε s t)
    (h₀ : E₀ s.lo ≤ ((t.H + ε : ℝ) : EReal)) (h₁ : E₁ s.hi ≤ ((t.H + ε : ℝ) : EReal)) :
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

/-- The rounds of the method on a stretch at whose ends it stands: the ceilings beyond them are never above `H + ε`. -/
structure GStands (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (E₀ E₁ : ℝ → EReal) (ε b₀ B : ℝ) (s : ℕ → State) (K : ℕ) : Prop where
  lo : (s 0).lo = b₀
  hi : (s 0).hi = B
  one : (s 0).pieces = [(b₀, B)]
  goes : ∀ k < K, Goes f U E₀ E₁ ε (s k) (s (k + 1))
  end₀ : ∀ k < K, E₀ b₀ ≤ (((s (k + 1)).H + ε : ℝ) : EReal)
  end₁ : ∀ k < K, E₁ B ≤ (((s (k + 1)).H + ε : ℝ) : EReal)

lemma GStands.rounds {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {ε b₀ B L : ℝ} {s : ℕ → State} {K : ℕ}
    (h : GStands f U E₀ E₁ ε b₀ B s K) (hs : (s 0).H ≤ L) (hL : ∀ b, f b ≤ L) :
    Rounds f U b₀ B L s K ∧ ∀ k < K, ∃ p ∈ kept U (s k) (s (k + 1)).H, (s (k + 1)).H + ε < U p.1 p.2 := by
  have ends : ∀ k ≤ K, (s k).lo = b₀ ∧ (s k).hi = B ∧ (s k).H ≤ L := by
    intro k
    induction k with
    | zero => exact fun _ => ⟨h.lo, h.hi, hs⟩
    | succ k ih =>
      intro hk
      obtain ⟨i₀, i₁, i₂⟩ := ih (Nat.le_of_succ_le hk)
      have hg := h.goes k hk
      obtain ⟨⟨H', -, e, e₀, e₁, -⟩, -⟩ := line_goes_halves hg (by rw [i₀]; exact h.end₀ k hk) (by rw [i₁]; exact h.end₁ k hk)
      obtain ⟨H'', hl, -, e'⟩ := hg
      exact ⟨e₀.trans i₀, e₁.trans i₁, by rw [e']; exact looked_low hL i₂ hl⟩
  refine ⟨⟨h.lo, h.hi, h.one, fun k hk => (ends k hk).2.2, fun k hk => ?_⟩, fun k hk => ?_⟩ <;>
    obtain ⟨i₀, i₁, -⟩ := ends k hk.le <;>
    have := line_goes_halves (h.goes k hk) (by rw [i₀]; exact h.end₀ k hk) (by rw [i₁]; exact h.end₁ k hk)
  · exact this.1
  · exact this.2

lemma line_best_shape_held {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {best : EReal} (hc : Ceilings f U E₀ E₁ best) {L : ℝ} (hL : ∀ b, f b ≤ L)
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
        exact (looked_low hL su.low h).trans (htop ▸ hc.above _ _ _ k₀ k₁)
      · by_cases hE : ((H' + ε : ℝ) : EReal) < E₁ u.hi
        · simp only [next, hE, ite_true] at i₁
          exact ⟨(u.hi, 2 * u.hi), by simp [-EReal.coe_add, next, hE], (not_le.mp j₁).le, i₁⟩
        · simp only [next, hE, ite_false] at i₁
          exact absurd i₁ j₁
    · by_cases hE : ((H' + ε : ℝ) : EReal) < E₀ u.lo
      · simp only [next, hE, ite_true] at i₀
        exact ⟨(2 * u.lo, u.lo), by simp [-EReal.coe_add, next, hE], i₀, (not_le.mp j₀).le⟩
      · simp only [next, hE, ite_false] at i₀
        exact absurd i₀ j₀

/-- **Theorem 2** of solved_gompertz.rst, the first claim of Theorem 3 (a) of the first page: every shape with the highest value is in a piece that is left, after any number of rounds, or beyond an end whose ceiling
is not below `H`. -/
theorem line_best_shape_left {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {best : EReal} (hc : Ceilings f U E₀ E₁ best) {L : ℝ} (hL : ∀ b, f b ≤ L)
    (hbest : best ≤ L) {t₀ t : State} (h₀ : Begins f best t₀) {ε : ℝ} (h : Relation.ReflTransGen (Goes f U E₀ E₁ ε) t₀ t)
    {H' : ℝ} (hlook : Looked f t H') {b : ℝ} (htop : f b = L) :
    (b < t.lo ∧ (H' : EReal) ≤ E₀ t.lo) ∨ (t.hi < b ∧ (H' : EReal) ≤ E₁ t.hi) ∨ ∃ p ∈ kept U t H', p.1 ≤ b ∧ b ≤ p.2 := by
  have ht := reached_sound hc hL hbest h₀ h
  have low := looked_low hL ht.low hlook
  rcases lt_or_ge b t.lo with i₀ | i₀
  · exact Or.inl ⟨i₀, (EReal.coe_le_coe_iff.mpr low).trans (htop ▸ hc.above₀ _ _ ht.neg i₀.le)⟩
  rcases lt_or_ge t.hi b with i₁ | i₁
  · exact Or.inr (Or.inl ⟨i₁, (EReal.coe_le_coe_iff.mpr low).trans (htop ▸ hc.above₁ _ _ ht.pos i₁.le)⟩)
  obtain ⟨p, hp, j₀, j₁⟩ := line_best_shape_held hc hL hbest h₀ h htop i₀ i₁
  refine Or.inr (Or.inr ⟨p, mem_kept.mpr ⟨hp, ?_⟩, j₀, j₁⟩)
  exact low.trans (htop ▸ hc.above _ _ _ j₀ j₁)

variable {b₀ B C ε L b : ℝ} {d : ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {s : ℕ → State} {K : ℕ}

/-- **Theorem 2** of solved_gompertz.rst, the number of looks (Theorem 2 (a) of the first page), for the rows of a Gompertz with (D): with the ceilings of Lemma 1 on the
stretch at which the ends stand, `K` rounds after which the method goes on, and the looks of the next, are at most
`1 + (B - b₀) √(6 C / ε)` looks. (The page's `2 D / h₀` falls away, as Lemma 1 holds for pieces of any length.) -/
theorem gomp_looks (hl : GLemma1 rows b₀ B C d) (hε : 0 < ε) (hL : ∀ x, gHighest rows x ≤ L) (hb : b₀ < b ∧ b < B)
    (htop : gHighest rows b = L) (h : GStands (gHighest rows) (ceiling (gHighest rows) d C) E₀ E₁ ε b₀ B s K) (hs : (s 0).H ≤ L) :
    ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + (B - b₀) * √(6 * C / ε) := by
  obtain ⟨hr, hgo⟩ := h.rounds hs hL
  have hD : 0 < B - b₀ := by linarith [hb.1, hb.2]
  -- the bound with any `h₀`, and these go to infinity
  have key : ∀ w > 0, ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / ε) :=
    fun w hw => halved_looks hr (second_order_of hl.near hl.nonneg hb htop (fun x _ => hL x) w) hw hl.nonneg hε hgo
  have lim : Tendsto (fun w : ℝ => 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / ε)) atTop (𝓝 (1 + 0 + (B - b₀) * √(6 * C / ε))) :=
    ((tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id))).add tendsto_const_nhds
  have := ge_of_tendsto lim ((eventually_gt_atTop 0).mono key)
  linarith

/-- **Theorem 2** of solved_gompertz.rst, the number of looks with a bend at each top (Theorem 2 (b) of the first page), for the rows of a Gompertz with (D): where the highest value is had at the shapes
`tops` only, each with a bend of at least `c` down to the distance `r`, and all else is lower by `η`, the looks grow with the
log of `1 / ε` only. -/
theorem gomp_looks_peaks (hl : GLemma1 rows b₀ B C d) {η c r : ℝ} (hε : 0 < ε) (hεη : ε ≤ η) (hc : 0 < c)
    (hL : ∀ x, gHighest rows x ≤ L) (hb : b₀ < b ∧ b < B) (htop : gHighest rows b = L) (tops : Finset ℝ)
    (hnear : ∀ t ∈ tops, ∀ x, b₀ ≤ x → x ≤ B → |x - t| ≤ r → gHighest rows x ≤ L - c / 2 * (x - t) ^ 2)
    (hfar : ∀ x, b₀ ≤ x → x ≤ B → (∀ t ∈ tops, r < |x - t|) → gHighest rows x ≤ L - η)
    (h : GStands (gHighest rows) (ceiling (gHighest rows) d C) E₀ E₁ ε b₀ B s K) (hs : (s 0).H ≤ L) :
    ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤
      1 + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) := by
  obtain ⟨hr, hgo⟩ := h.rounds hs hL
  have key : ∀ w > 0, ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / η) +
      2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) :=
    fun w hw => halved_looks_peaks hr (second_order_of hl.near hl.nonneg hb htop (fun x _ => hL x) w) hw hl.nonneg
      hε hεη hc tops hnear hfar hgo
  have lim : Tendsto (fun w : ℝ => 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / η) +
      2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε))) atTop
      (𝓝 (1 + 0 + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)))) :=
    ((tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)).add tendsto_const_nhds).add tendsto_const_nhds
  have := ge_of_tendsto lim ((eventually_gt_atTop 0).mono key)
  linarith

/-- **Theorem 2** of solved_gompertz.rst, where the best shape is (Theorem 3 (a) of the first page), for the rows of a Gompertz with (D): halve on between ends that stand, with the
ceilings of Lemma 1. Then all that is left comes as near as one likes to the shapes with the highest value; and if there
is one, it is in a piece left and all pieces left are about it. -/
theorem gomp_left_near_best (hl : GLemma1 rows b₀ B C d) (hL : ∀ x, gHighest rows x ≤ L) (hb : b₀ < b ∧ b < B)
    (htop : gHighest rows b = L) (h : ∀ K, Rounds (gHighest rows) (ceiling (gHighest rows) d C) b₀ B L s K) {δ : ℝ} (hδ : 0 < δ) :
    (∃ N, ∀ k ≥ N, ∀ p ∈ kept (ceiling (gHighest rows) d C) (s k) (s (k + 1)).H, ∀ x, p.1 ≤ x → x ≤ p.2 →
      ∃ y, b₀ ≤ y ∧ y ≤ B ∧ gHighest rows y = L ∧ |x - y| < δ) ∧
    ((∀ y, b₀ ≤ y → y ≤ B → gHighest rows y = L → y = b) →
      ∃ N, ∀ k ≥ N, (∀ p ∈ kept (ceiling (gHighest rows) d C) (s k) (s (k + 1)).H, b - δ < p.1 ∧ p.2 < b + δ) ∧
        ∃ p ∈ kept (ceiling (gHighest rows) d C) (s k) (s (k + 1)).H, p.1 ≤ b ∧ b ≤ p.2) := by
  have hs := second_order_of hl.near hl.nonneg hb htop (fun x _ => hL x) 1
  exact ⟨left_near_best h hs one_pos hl.nonneg hδ, fun one => left_near_one_best h hs one_pos hl.nonneg one hδ⟩

end Surpyval.SolvedGompertzLooks

#print axioms Surpyval.SolvedGompertzLooks.glemma1_holds
#print axioms Surpyval.SolvedGompertzLooks.gomp_looks
#print axioms Surpyval.SolvedGompertzLooks.gomp_looks_peaks
#print axioms Surpyval.SolvedGompertzLooks.gomp_left_near_best
#print axioms Surpyval.SolvedGompertzLooks.line_best_shape_left
