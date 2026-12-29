import SurpyvalProofs.CountingPeaksLine

/-!
# One best value at most

The hypothesis (H) of `docs/proofs/counting_peaks.rst` at one value of the first number, `OneWay g H`: `g` rises strictly up to a point of `H` and falls strictly from there on, or it is strictly monotone on `H`. `HasRidge` of `Ridge.lean` is that at every value.

* `strict_oneWay`: a strictly concave function is of this kind;
* `oneWay_comp`: so is one with another number in the place of the first, one to one with it and in order;
* `line_oneWay`: **the last claim of Theorem 2 (b)**, for the rows of a line whose statistic has a law that is curved everywhere, or lies below 0 (so that rows are free on one side only).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountingPeaksKinds

open CountingPeaksSpread CountingPeaksRows CountingPeaksLine TruncatedTilt

/-- (H) at one value of the first number. -/
def OneWay (g : ℝ → ℝ) (H : Set ℝ) : Prop := (∃ x, RisesFalls g H x) ∨ StrictMonoOn g H ∨ StrictAntiOn g H

lemma hasRidge_iff {ℓ : ℝ → ℝ → ℝ} {I J : Set ℝ} : HasRidge ℓ I J ↔ ∀ b ∈ I, OneWay (ℓ b) J := Iff.rfl

variable {g : ℝ → ℝ} {H : Set ℝ}

/-- A strictly concave function falls away from a highest point. -/
lemma strict_falls (h : StrictConcaveOn ℝ H g) {x : ℝ} (hx : x ∈ H) (top : ∀ y ∈ H, g y ≤ g x) : RisesFalls g H x := by
  have ne : ∀ y ∈ H, y ≠ x → g y < g x := fun y hy hne => by
    refine lt_of_le_of_ne (top y hy) fun e => ?_
    have m := h.1 hy hx (show (0:ℝ) ≤ 1 / 2 by norm_num) (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
    have := h.2 hy hx hne (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
    have t := top _ m
    simp only [smul_eq_mul] at this t
    rw [e] at this; linarith
  -- a point between two others is above the lower of them
  have mid : ∀ {a b c : ℝ}, a ∈ H → c ∈ H → a < b → b < c → min (g a) (g c) < g b := fun {a b c} ha hc h1 h2 =>
    h.lt_on_openSegment ha hc (h1.trans h2).ne (by rw [openSegment_eq_Ioo (h1.trans h2)]; exact ⟨h1, h2⟩)
  refine ⟨hx, fun y hy z hz hyz => ?_, fun y hy z hz hyz => ?_⟩
  · rcases (show z ≤ x from hz.2).eq_or_lt with e | lt
    · rw [e] at hyz ⊢; exact ne y hy.1 hyz.ne
    · have := mid hy.1 hx hyz lt
      rwa [min_eq_left (top y hy.1)] at this
  · rcases (show x ≤ y from hy.2).eq_or_lt with e | lt
    · rw [← e] at hyz ⊢; exact ne z hz.1 hyz.ne'
    · have := mid hx hz.1 lt hyz
      rwa [min_eq_right (top z hz.1)] at this

/-- **A strictly concave function on an open stretch is of one of the kinds of (H).** -/
lemma strict_oneWay (oH : IsOpen H) (h : StrictConcaveOn ℝ H g) : OneWay g H := by
  by_cases hm : ∃ x ∈ H, ∀ y ∈ H, g y ≤ g x
  · obtain ⟨x, hx, top⟩ := hm
    exact Or.inl ⟨x, strict_falls h hx top⟩
  refine Or.inr ?_
  by_contra hno
  rw [not_or] at hno
  obtain ⟨n1, n2⟩ := hno
  simp only [StrictMonoOn, StrictAntiOn, not_forall, not_lt] at n1 n2
  obtain ⟨y₁, hy₁, z₁, hz₁, l₁, e₁⟩ := n1
  obtain ⟨y₂, hy₂, z₂, hz₂, l₂, e₂⟩ := n2
  have oc := h.1.ordConnected
  set u := min y₁ y₂
  set v := max z₁ z₂
  have hu : u ∈ H := by rcases min_choice y₁ y₂ with e | e <;> simp only [u, e] <;> assumption
  have hv : v ∈ H := by rcases max_choice z₁ z₂ with e | e <;> simp only [v, e] <;> assumption
  have m1 : y₁ ∈ Icc u v := ⟨min_le_left _ _, l₁.le.trans (le_max_left _ _)⟩
  have m1' : z₁ ∈ Icc u v := ⟨(min_le_left _ _).trans l₁.le, le_max_left _ _⟩
  have m2 : y₂ ∈ Icc u v := ⟨min_le_right _ _, l₂.le.trans (le_max_right _ _)⟩
  have m2' : z₂ ∈ Icc u v := ⟨(min_le_right _ _).trans l₂.le, le_max_right _ _⟩
  have cont : ContinuousOn g (Icc u v) := (h.concaveOn.continuousOn oH).mono (oc.out hu hv)
  obtain ⟨x, hx, top⟩ := isCompact_Icc.exists_isMaxOn ⟨_, m1⟩ cont
  have top : ∀ y ∈ Icc u v, g y ≤ g x := fun y hy => top hy
  have sm := h.subset (oc.out hu hv) (convex_Icc u v)
  have rf := strict_falls sm hx top
  rcases hx.1.eq_or_lt with e | lt
  · -- the highest is at the lower end
    have := rf.2.2 ⟨m2, by rw [← e]; exact m2.1⟩ ⟨m2', by rw [← e]; exact m2'.1⟩ l₂
    linarith
  rcases hx.2.eq_or_lt with e | lt'
  · have := rf.2.1 ⟨m1, by rw [e]; exact m1.2⟩ ⟨m1', by rw [e]; exact m1'.2⟩ l₁
    linarith
  · have loc : IsLocalMaxOn g H x := by
      have : IsLocalMax g x := Filter.mem_of_superset (Icc_mem_nhds lt lt') fun y hy => top y hy
      exact this.isLocalMaxOn H
    exact hm ⟨x, oc.out hu hv hx, fun y hy => IsMaxOn.of_isLocalMaxOn_of_concaveOn (oc.out hu hv hx) loc h.concaveOn hy⟩

/-- Another number in the place of the first. -/
lemma oneWay_comp {f : ℝ → ℝ} {I : Set ℝ} (hf : BijOn f I H) (mono : StrictMonoOn f I ∨ StrictAntiOn f I) (h : OneWay g H) : OneWay (g ∘ f) I := by
  have back : ∀ {x}, x ∈ I → f x ∈ H := fun hx => hf.1 hx
  rcases h with ⟨x, hx, up, down⟩ | h | h
  · obtain ⟨t, ht, rfl⟩ := hf.2.2 hx
    refine Or.inl ⟨t, ht, ?_⟩
    rcases mono with m | m
    · exact ⟨fun y hy z hz hyz => up ⟨back hy.1, m.monotoneOn hy.1 ht hy.2⟩ ⟨back hz.1, m.monotoneOn hz.1 ht hz.2⟩ (m hy.1 hz.1 hyz),
        fun y hy z hz hyz => down ⟨back hy.1, m.monotoneOn ht hy.1 hy.2⟩ ⟨back hz.1, m.monotoneOn ht hz.1 hz.2⟩ (m hy.1 hz.1 hyz)⟩
    · exact ⟨fun y hy z hz hyz => down ⟨back hz.1, m.antitoneOn hz.1 ht hz.2⟩ ⟨back hy.1, m.antitoneOn hy.1 ht hy.2⟩ (m hy.1 hz.1 hyz),
        fun y hy z hz hyz => up ⟨back hz.1, m.antitoneOn ht hz.1 hz.2⟩ ⟨back hy.1, m.antitoneOn ht hy.1 hy.2⟩ (m hy.1 hz.1 hyz)⟩
  · rcases mono with m | m
    · exact Or.inr (Or.inl (h.comp m hf.1))
    · exact Or.inr (Or.inr (h.comp_strictAntiOn m hf.1))
  · rcases mono with m | m
    · exact Or.inr (Or.inr (h.comp_strictMonoOn m hf.1))
    · exact Or.inr (Or.inl (h.comp m hf.1))

lemma oneWay_congr {f : ℝ → ℝ} (e : EqOn f g H) (h : OneWay g H) : OneWay f H := by
  rcases h with ⟨x, hx, up, down⟩ | h | h
  · exact Or.inl ⟨x, hx, up.congr fun y hy => (e hy.1).symm, down.congr fun y hy => (e hy.1).symm⟩
  · exact Or.inr (Or.inl (h.congr e.symm))
  · exact Or.inr (Or.inr (h.congr e.symm))

lemma oneWay_add (c : ℝ) (h : OneWay g H) : OneWay (fun x => g x + c) H := by
  rcases h with ⟨x, hx, up, down⟩ | h | h
  · exact Or.inl ⟨x, hx, fun y hy z hz l => by have := up hy hz l; simp only; linarith, fun y hy z hz l => by have := down hy hz l; simp only; linarith⟩
  · exact Or.inr (Or.inl fun y hy z hz l => by have := h hy hz l; simp only; linarith)
  · exact Or.inr (Or.inr fun y hy z hz l => by have := h hy hz l; simp only; linarith)

/-- **Theorem 2 (b)** of counting_peaks.rst, its last claim: (H) holds, unless every row is free and they are of both sides. -/
theorem stat_oneWay {J : Set ℝ} {φ : ℝ → ℝ} (h : Family J φ H) (cH : Convex ℝ H) {rows : List StatRow} (hr : ∀ row ∈ rows, row.Legal J) (hne : rows ≠ [])
    (hs : (∃ row ∈ rows, ¬row.Free φ) ∨ (∀ row ∈ rows, ∃ q, row.seen = .range (Iio q)) ∨ ∀ row ∈ rows, ∃ p, row.seen = .range (Ioi p)) : OneWay (statLik φ rows) H := by
  by_cases hf : ∃ row ∈ rows, ¬row.Free φ
  · exact strict_oneWay h.opH (strict_unless_free h cH hr hf)
  · push Not at hf
    obtain ⟨a, b, e, -, side⟩ := linear_if_free h hr hf
    obtain ⟨s1, s2⟩ := side hne
    have e' : EqOn (statLik φ rows) (fun η => a + b * η) H := e
    rcases hs with ⟨row, hm, hfree⟩ | hs | hs
    · exact absurd (hf row hm) hfree
    · refine oneWay_congr e' (Or.inr (Or.inr fun y _ z _ l => ?_))
      have := s1 hs; simp only; nlinarith
    · refine oneWay_congr e' (Or.inr (Or.inl fun y _ z _ l => ?_))
      have := s2 hs; simp only; nlinarith

/-- The same for the rows of a line, with a statistic whose law is curved everywhere, or that is below 0. -/
theorem line_oneWay {S S' w φ : ℝ → ℝ} (h : OnScale S S' w φ) (oH : IsOpen H) (cH : Convex ℝ H) (hi : ∀ η ∈ H, Integrable fun y => exp (w y + η * S y)) {rows : List LineRow}
    (hr : ∀ row ∈ rows, row.Legal ∧ Says row) (hne : rows ≠ []) (hs : StrictConcaveOn ℝ (range S) φ ∨ ∀ y, S y < 0) : OneWay (fun η => (rows.map (lineAdd S w η)).sum) H := by
  obtain ⟨c, hc⟩ := h.lik_eq rows
  rw [show (fun η => (rows.map (lineAdd S w η)).sum) = fun η => statLik φ (rows.map (toStat S)) η + c from funext hc]
  have leg : ∀ row ∈ rows.map (toStat S), row.Legal (range S) := fun row hm => by
    obtain ⟨r, h1, rfl⟩ := List.mem_map.mp hm; exact toStat_legal h (hr r h1).1 (hr r h1).2
  refine oneWay_add c (stat_oneWay (h.family oH hi) cH leg (by simpa using hne) ?_)
  rcases hs with sc | low
  · obtain ⟨r, hr'⟩ := List.exists_mem_of_ne_nil rows hne
    exact Or.inl ⟨_, List.mem_map_of_mem hr', not_free h sc (hr r hr').1 (hr r hr').2⟩
  · by_cases hf : ∃ row ∈ rows.map (toStat S), ¬row.Free φ
    · exact Or.inl hf
    · push Not at hf
      refine Or.inr (Or.inl fun row hm => ?_)
      obtain ⟨E, h1, -, side⟩ := hf row hm
      rcases side with ⟨q, rfl⟩ | ⟨p, rfl⟩
      · exact ⟨q, h1⟩
      · have l := leg row hm
        obtain ⟨-, -, -, -, FJ, l⟩ := l
        rw [h1] at l
        obtain ⟨y, hy⟩ := FJ (l.2.2.2.1 (show max p 0 + 1 ∈ Ioi p by simp only [mem_Ioi]; linarith [le_max_left p 0]))
        have := low y
        rw [hy] at this
        linarith [le_max_right p 0]

end Surpyval.CountingPeaksKinds

#print axioms Surpyval.CountingPeaksKinds.stat_oneWay
#print axioms Surpyval.CountingPeaksKinds.line_oneWay
