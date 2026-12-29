import SurpyvalProofs.GrowthInflectionBeyond

/-!
# `InflectionS`: the bound for steep curves needs only finitely many places of the peak

Part 1 of Theorem 11 of `docs/proofs/growth.rst` has the greatest value over all places `ν` of the peak. The package takes the greatest over a finite list, `bends` of `_inflection_cover.steep`: the events, the starts and the ends of their stretches, and the places from which on a counted event's bound is below 0. Between two neighbours of the list the sum is linear in `ν`, and beyond the list it is constant (`growth_steep_bends`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionBends

open GrowthRates GrowthInflectionShares GrowthInflectionBeyond

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-- `f` is linear from `p` to `q`. -/
def Straight (f : ℝ → ℝ) (p q : ℝ) : Prop := ∃ m c, ∀ x ∈ Icc p q, f x = m * x + c

lemma Straight.sum {α : Type*} [Fintype α] {f : α → ℝ → ℝ} {w : α → ℝ} {p q : ℝ} (h : ∀ i, Straight (f i) p q) : Straight (fun x => ∑ i, w i * f i x) p q := by
  choose m c e using h
  refine ⟨∑ i, w i * m i, ∑ i, w i * c i, fun x hx => ?_⟩
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [e i x hx]; ring

lemma Straight.line {f : ℝ → ℝ} {p q : ℝ} (h : Straight f p q) (u v : ℝ) : Straight (fun x => u + v * f x) p q := by
  obtain ⟨m, c, e⟩ := h
  exact ⟨v * m, u + v * c, fun x hx => by beta_reduce; rw [e x hx]; ring⟩

lemma Straight.le {f : ℝ → ℝ} {p q x : ℝ} (h : Straight f p q) (hx : x ∈ Icc p q) : f x ≤ f p ∨ f x ≤ f q := by
  obtain ⟨m, c, e⟩ := h
  have hpq := hx.1.trans hx.2
  rw [e x hx, e p ⟨le_rfl, hpq⟩, e q ⟨hpq, le_rfl⟩]
  rcases le_total 0 m with l | l
  · exact Or.inr (by have := mul_le_mul_of_nonneg_left hx.2 l; linarith)
  · exact Or.inl (by have := mul_le_mul_of_nonpos_left hx.1 l; linarith)

/-- No number of `B` is strictly between `p` and `q`. -/
def Gap (B : Finset ℝ) (p q : ℝ) : Prop := ∀ c ∈ B, c ≤ p ∨ q ≤ c

section
variable {B : Finset ℝ} {p q a e l r : ℝ} (g : Gap B p q) (ha : a ∈ B) (he : e ∈ B) (hl : l ∈ B) (hr : r ∈ B) (hae : a ≤ e) (hlr : l ≤ r)
include g ha he hl hr hae hlr

/-- Between neighbours the nearest point of the stretch stays, or goes with `ν`; the distance is constant or the one or the other difference. -/
lemma off_cases : (∃ c, ∀ x ∈ Icc p q, off l r (clip a e x) = c) ∨ (a ≤ p ∧ q ≤ e ∧ q ≤ l ∧ ∀ x ∈ Icc p q, off l r (clip a e x) = l - x) ∨ (a ≤ p ∧ q ≤ e ∧ r ≤ p ∧ ∀ x ∈ Icc p q, off l r (clip a e x) = x - r) := by
  rcases g a ha with h1 | h1
  swap
  · exact Or.inl ⟨off l r a, fun x hx => by rw [clip_early (hx.2.trans h1)]⟩
  rcases g e he with h2 | h2
  · exact Or.inl ⟨off l r e, fun x hx => by unfold clip; rw [min_eq_right (h2.trans hx.1), max_eq_right hae]⟩
  have cl : ∀ x ∈ Icc p q, clip a e x = x := fun x hx => by unfold clip; rw [min_eq_left (hx.2.trans h2), max_eq_right (h1.trans hx.1)]
  rcases g l hl with h3 | h3
  · rcases g r hr with h4 | h4
    · refine Or.inr (Or.inr ⟨h1, h2, h4, fun x hx => ?_⟩)
      rw [cl x hx]; unfold off
      rw [max_eq_right (by linarith [hx.1] : l - x ≤ x - r), max_eq_right (by linarith [hx.1])]
    · refine Or.inl ⟨0, fun x hx => ?_⟩
      rw [cl x hx]; unfold off
      exact max_eq_left (max_le (by linarith [hx.1]) (by linarith [hx.2]))
  · refine Or.inr (Or.inl ⟨h1, h2, h3, fun x hx => ?_⟩)
    rw [cl x hx]; unfold off
    rw [max_eq_left (by linarith [hx.2] : x - r ≤ l - x), max_eq_right (by linarith [hx.2])]

lemma off_straight : Straight (fun x => off l r (clip a e x)) p q := by
  rcases off_cases g ha he hl hr hae hlr with ⟨c, h⟩ | ⟨-, -, -, h⟩ | ⟨-, -, -, h⟩
  · exact ⟨0, c, fun x hx => by beta_reduce; rw [h x hx]; ring⟩
  · exact ⟨-1, l, fun x hx => by beta_reduce; rw [h x hx]; ring⟩
  · exact ⟨1, -r, fun x hx => by beta_reduce; rw [h x hx]; ring⟩

/-- The least of 0 and the bound of a counted event, with the times over the last. -/
lemma least_straight {R b : ℝ} (hb : 0 < b) (a0 : 0 ≤ a) (e1 : e ≤ 1) (l1 : l ≤ 1) (r0 : 0 ≤ r) (h1 : l - min (R / b) 1 ∈ B) (h2 : r + min (R / b) 1 ∈ B) : Straight (fun x => min 0 (R - b * off l r (clip a e x))) p q := by
  have low : ∀ z, R / b ≤ z → min 0 (R - b * z) = R - b * z := fun z hz => min_eq_right (by rw [div_le_iff₀ hb] at hz; linarith)
  have high : ∀ z, z ≤ R / b → min 0 (R - b * z) = 0 := fun z hz => min_eq_left (by rw [le_div_iff₀ hb] at hz; linarith)
  rcases off_cases g ha he hl hr hae hlr with ⟨c, h⟩ | ⟨pa, qe, -, h⟩ | ⟨pa, qe, -, h⟩
  · exact ⟨0, min 0 (R - b * c), fun x hx => by beta_reduce; rw [h x hx]; ring⟩
  · rcases le_total (R / b) 1 with m | m
    · rw [min_eq_left m] at h1
      rcases g _ h1 with k | k
      · exact ⟨0, 0, fun x hx => by beta_reduce; rw [h x hx, high _ (by linarith [hx.1])]; ring⟩
      · exact ⟨b, R - b * l, fun x hx => by beta_reduce; rw [h x hx, low _ (by linarith [hx.2])]; ring⟩
    · exact ⟨0, 0, fun x hx => by beta_reduce; rw [h x hx, high _ (by linarith [hx.1])]; ring⟩
  · rcases le_total (R / b) 1 with m | m
    · rw [min_eq_left m] at h2
      rcases g _ h2 with k | k
      · exact ⟨-b, R + b * r, fun x hx => by beta_reduce; rw [h x hx, low _ (by linarith [hx.1])]; ring⟩
      · exact ⟨0, 0, fun x hx => by beta_reduce; rw [h x hx, high _ (by linarith [hx.2])]; ring⟩
    · exact ⟨0, 0, fun x hx => by beta_reduce; rw [h x hx, high _ (by linarith [hx.2])]; ring⟩
end

/-- The list of the package. -/
structure Bends (D : History ι κ σ) (o : ι → σ) (ok : κ → σ) (b : ℝ) (B : Finset ℝ) : Prop where
  x : ∀ i, D.x i ∈ B
  a : ∀ i, D.a (o i) ∈ B
  e : ∀ i, D.e (o i) ∈ B
  l : ∀ k, D.l k ∈ B
  r : ∀ k, D.r k ∈ B
  ak : ∀ k, D.a (ok k) ∈ B
  ek : ∀ k, D.e (ok k) ∈ B
  before : ∀ k, D.l k ≠ 0 → D.l k - min (log (ci b (D.l k) (D.e (ok k) - D.a (ok k))) / b) 1 ∈ B
  after : ∀ k, D.l k ≠ 0 → D.r k + min (log (ci b (D.l k) (D.e (ok k) - D.a (ok k))) / b) 1 ∈ B

/-- With part 1 of Theorem 11 of growth.rst: the greatest of the page's sum over all places `ν` of the peak is at one of the list. -/
theorem growth_steep_bends (h : D.Legal) (h1 : ∀ j, D.e j ≤ 1) {o : ι → σ} {ok : κ → σ} (ho : Own D o ok) {b : ℝ} (hb : 0 < b) {B : Finset ℝ} (hB : Bends D o ok b B) (ν : ℝ) : ∃ c ∈ B, steepTop D o ok b ν ≤ steepTop D o ok b c := by
  have ne : B.Nonempty := by
    obtain ⟨i | k⟩ := h.some_event
    · exact ⟨_, hB.x i⟩
    · exact ⟨_, hB.l k⟩
  have str : ∀ p q, Gap B p q → Straight (steepTop D o ok b) p q := fun p q g => by
    have s1 : Straight (fun x => ∑ i, D.w i * (log b + log (ci b (D.x i) (D.e (o i) - D.a (o i))) - b * off (D.x i) (D.x i) (clip (D.a (o i)) (D.e (o i)) x))) p q :=
      Straight.sum fun i => by
        have := (off_straight g (hB.a i) (hB.e i) (hB.x i) (hB.x i) (h.a_lt _).le le_rfl).line (log b + log (ci b (D.x i) (D.e (o i) - D.a (o i)))) (-b)
        simpa only [neg_mul, ← sub_eq_add_neg] using this
    have s2 : Straight (fun x => ∑ k, D.n k * (if D.l k = 0 then 0 else min 0 (log (ci b (D.l k) (D.e (ok k) - D.a (ok k))) - b * off (D.l k) (D.r k) (clip (D.a (ok k)) (D.e (ok k)) x)))) p q :=
      Straight.sum fun k => by
        by_cases z : D.l k = 0
        · exact ⟨0, 0, fun x _ => by simp [z]⟩
        · simp only [z, ite_false]
          have r1 := (ho.k k).2.trans (h1 _)
          exact least_straight g (hB.ak k) (hB.ek k) (hB.l k) (hB.r k) (h.a_lt _).le (h.l_lt k).le hb (h.a_nonneg _) (h1 _) ((h.l_lt k).le.trans r1) ((h.l_nonneg k).trans (h.l_lt k).le) (hB.before k z) (hB.after k z)
    obtain ⟨m, c, e⟩ := s1
    obtain ⟨m', c', e'⟩ := s2
    exact ⟨m + m', c + c', fun x hx => by have a := e x hx; have b := e' x hx; beta_reduce at a b; unfold steepTop; rw [a, b]; ring⟩
  -- beyond the list nothing changes
  have same : ∀ x y, (∀ i, clip (D.a (o i)) (D.e (o i)) x = clip (D.a (o i)) (D.e (o i)) y) → (∀ k, clip (D.a (ok k)) (D.e (ok k)) x = clip (D.a (ok k)) (D.e (ok k)) y) → steepTop D o ok b x = steepTop D o ok b y := fun x y p q => by
    unfold steepTop; simp only [p, q]
  by_cases lo : ∃ c ∈ B, c ≤ ν
  · by_cases hi : ∃ c ∈ B, ν ≤ c
    · obtain ⟨c1, m1, k1⟩ := lo
      obtain ⟨c2, m2, k2⟩ := hi
      obtain ⟨p, hp, tp⟩ := (B.filter (· ≤ ν)).exists_max_image id ⟨c1, Finset.mem_filter.2 ⟨m1, k1⟩⟩
      obtain ⟨q, hq, tq⟩ := (B.filter (ν ≤ ·)).exists_min_image id ⟨c2, Finset.mem_filter.2 ⟨m2, k2⟩⟩
      obtain ⟨p1, p2⟩ := Finset.mem_filter.1 hp
      obtain ⟨q1, q2⟩ := Finset.mem_filter.1 hq
      have g : Gap B p q := fun c hc => (le_total c ν).imp (fun l => tp c (Finset.mem_filter.2 ⟨hc, l⟩)) fun l => tq c (Finset.mem_filter.2 ⟨hc, l⟩)
      rcases (str p q g).le ⟨p2, q2⟩ with l | l
      · exact ⟨p, p1, l⟩
      · exact ⟨q, q1, l⟩
    · push Not at hi
      obtain ⟨c, hc, top⟩ := B.exists_max_image id ne
      have top : ∀ x ∈ B, x ≤ c := top
      have late : ∀ a e x, e ≤ x → clip a e x = max a e := fun a e x hx => by unfold clip; rw [min_eq_right hx]
      exact ⟨c, hc, (same _ _ (fun i => by rw [late _ _ _ (hi _ (hB.e i)).le, late _ _ _ (top _ (hB.e i))]) fun k => by rw [late _ _ _ (hi _ (hB.ek k)).le, late _ _ _ (top _ (hB.ek k))]).le⟩
  · push Not at lo
    obtain ⟨c, hc, top⟩ := B.exists_min_image id ne
    have top : ∀ x ∈ B, c ≤ x := top
    exact ⟨c, hc, (same _ _ (fun i => by rw [clip_early (lo _ (hB.a i)).le, clip_early (top _ (hB.a i))]) fun k => by rw [clip_early (lo _ (hB.ak k)).le, clip_early (top _ (hB.ak k))]).le⟩

end Surpyval.GrowthInflectionBends

#print axioms Surpyval.GrowthInflectionBends.growth_steep_bends
