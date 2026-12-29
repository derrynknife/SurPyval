import SurpyvalProofs.SolvedManyPeaksCeiling

/-!
# Theorems 2 (a), (b) and 3 (a) of the page, for the rows of a Weibull

`docs/proofs/solved_many_peaks.rst`. The rounds are those of `SolvedManyPeaksMethod.lean` on a stretch from `b₀` to `B` at whose ends the
method stands, with the ceilings of Lemma 1 (`SolvedManyPeaksCeiling.ceiling`). `highest rows` is `ℓ*`.
-/

open Set Filter Topology

namespace Surpyval.SolvedManyPeaksWeibull

open SolvedManyPeaksMethod SolvedManyPeaksLooks SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend

variable {rows : List Row}

/-- What Lemma 1 gives on a stretch: `C`, and the slope `d` at the middle of each piece. -/
structure Lemma1 (rows : List Row) (b₀ B C : ℝ) (d : ℝ → ℝ) : Prop where
  nonneg : 0 ≤ C
  near : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |highest rows b - (highest rows m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2

/-- There are such numbers for any rows with (D), and `d` is the slope of the likelihood in the shape at the best rate. -/
lemma lemma1_holds (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b₀ B : ℝ} (hb₀ : 0 < b₀) :
    ∃ C, ∃ t : ℝ → ℝ, (∀ m ∈ Icc b₀ B, 0 ≤ t m ∧ (m, t m) ∈ domain rows ∧ highest rows m = inTwo rows (m, t m)) ∧
      Lemma1 rows b₀ B C fun m => inShape (inTwo rows) (m, t m) := by
  obtain ⟨C, hC, t, ht, hf⟩ := highest_near_tangent h hD hb₀ (B := B)
  exact ⟨C, t, ht, hC, hf⟩

lemma continuous_of_near {f d : ℝ → ℝ} {b₀ B C : ℝ}
    (hf : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |f b - (f m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) : ContinuousOn f (Icc b₀ B) := by
  intro m hm
  have h₁ : Tendsto (fun b => f m + d m * (b - m)) (𝓝[Icc b₀ B] m) (𝓝 (f m)) := by
    have : Continuous fun b => f m + d m * (b - m) := by fun_prop
    simpa using this.continuousWithinAt.tendsto (s := Icc b₀ B) (x := m)
  have h₂ : Tendsto (fun b => C / 2 * (b - m) ^ 2) (𝓝[Icc b₀ B] m) (𝓝 0) := by
    have : Continuous fun b => C / 2 * (b - m) ^ 2 := by fun_prop
    simpa using this.continuousWithinAt.tendsto (s := Icc b₀ B) (x := m)
  have h₃ : Tendsto (fun b => f b - (f m + d m * (b - m))) (𝓝[Icc b₀ B] m) (𝓝 0) :=
    squeeze_zero_norm' (eventually_mem_nhdsWithin.mono fun b hb => hf m hm b hb) h₂
  have := h₃.add h₁
  simp only [sub_add_cancel, zero_add] at this
  exact this

/-- At a highest shape inside the stretch the slope is 0. -/
lemma slope_at_best {f d : ℝ → ℝ} {b₀ B C b : ℝ} (hC : 0 ≤ C)
    (hf : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |f b - (f m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) (hb : b₀ < b ∧ b < B)
    (htop : ∀ x ∈ Icc b₀ B, f x ≤ f b) : d b = 0 := by
  have hbm : b ∈ Icc b₀ B := ⟨hb.1.le, hb.2.le⟩
  have key : ∀ x ∈ Icc b₀ B, d b * (x - b) ≤ C / 2 * (x - b) ^ 2 := fun x hx => by
    have := (abs_le.mp (hf b hbm x hx)).1
    linarith [htop x hx]
  by_contra hne
  set e := min (min (b - b₀) (B - b)) (|d b| / (C + 1))
  have hd : 0 < |d b| := abs_pos.mpr hne
  have he : 0 < e := lt_min (lt_min (by linarith [hb.1]) (by linarith [hb.2])) (by positivity)
  have e₁ : e ≤ b - b₀ := (min_le_left _ _).trans (min_le_left _ _)
  have e₂ : e ≤ B - b := (min_le_left _ _).trans (min_le_right _ _)
  have e₃ : e * (C + 1) ≤ |d b| := by
    have := min_le_right (min (b - b₀) (B - b)) (|d b| / (C + 1))
    rwa [le_div_iff₀ (by positivity)] at this
  have h₁ : |d b| * e ≤ C / 2 * e ^ 2 := by
    rcases le_total 0 (d b) with h | h
    · have := key (b + e) ⟨by linarith [hb.1], by linarith⟩
      rw [add_sub_cancel_left] at this
      rwa [abs_of_nonneg h]
    · have := key (b - e) ⟨by linarith, by linarith [hb.2]⟩
      rw [show b - e - b = -e by ring, neg_sq] at this
      rw [abs_of_nonpos h]; linarith
  nlinarith

/-- What Theorem 2 asks of the ceilings holds, about a highest shape inside the stretch, with no bound on the length. -/
lemma second_order_of {f d : ℝ → ℝ} {b₀ B C : ℝ} (h : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |f b - (f m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) (hC : 0 ≤ C)
    {b L : ℝ} (hb : b₀ < b ∧ b < B) (hL : f b = L) (high : ∀ x ∈ Icc b₀ B, f x ≤ L) (w : ℝ) :
    SecondOrder f (ceiling f d C) b₀ B w C L b where
  smooth := continuous_of_near h
  above := fun x y c hx hxy hy h₀ h₁ => (ceiling_is h hC hx hxy hy).1 c ⟨h₀, h₁⟩
  tight := fun x y M hx hxy hy _ hM => (ceiling_is h hC hx hxy hy).2 M fun c hc => hM c hc.1 hc.2
  falls := fun x h₀ h₁ _ => by
    have hbm : b ∈ Icc b₀ B := ⟨hb.1.le, hb.2.le⟩
    have := (abs_le.mp (h b hbm x ⟨h₀, h₁⟩)).1
    rw [slope_at_best hC h hb (by rw [hL]; exact high), hL] at this
    linarith
  inside := hb
  best := hL
  high := fun x h₀ h₁ => high x ⟨h₀, h₁⟩

/-- The rounds of the method on a stretch at whose ends it stands: the ceilings beyond them are never above `H + ε`. -/
structure Stands (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (E₀ E₁ : ℝ → EReal) (ε b₀ B : ℝ) (s : ℕ → State) (K : ℕ) : Prop where
  lo : (s 0).lo = b₀
  hi : (s 0).hi = B
  one : (s 0).pieces = [(b₀, B)]
  goes : ∀ k < K, Goes f U E₀ E₁ ε (s k) (s (k + 1))
  end₀ : ∀ k < K, E₀ b₀ ≤ (((s (k + 1)).H + ε : ℝ) : EReal)
  end₁ : ∀ k < K, E₁ B ≤ (((s (k + 1)).H + ε : ℝ) : EReal)

lemma Stands.rounds {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {ε b₀ B L : ℝ} {s : ℕ → State} {K : ℕ}
    (h : Stands f U E₀ E₁ ε b₀ B s K) (hs : (s 0).H ≤ L) (hL : ∀ b > 0, f b ≤ L) :
    Rounds f U b₀ B L s K ∧ ∀ k < K, ∃ p ∈ kept U (s k) (s (k + 1)).H, (s (k + 1)).H + ε < U p.1 p.2 := by
  have ends : ∀ k ≤ K, (s k).lo = b₀ ∧ (s k).hi = B ∧ (s k).H ≤ L := by
    intro k
    induction k with
    | zero => exact fun _ => ⟨h.lo, h.hi, hs⟩
    | succ k ih =>
      intro hk
      obtain ⟨i₀, i₁, i₂⟩ := ih (Nat.le_of_succ_le hk)
      have hg := h.goes k hk
      obtain ⟨⟨H', -, e, e₀, e₁, -⟩, -⟩ := goes_halves hg (by rw [i₀]; exact h.end₀ k hk) (by rw [i₁]; exact h.end₁ k hk)
      obtain ⟨H'', hl, -, e'⟩ := hg
      exact ⟨e₀.trans i₀, e₁.trans i₁, by rw [e']; exact looked_low hL i₂ hl⟩
  refine ⟨⟨h.lo, h.hi, h.one, fun k hk => (ends k hk).2.2, fun k hk => ?_⟩, fun k hk => ?_⟩ <;>
    obtain ⟨i₀, i₁, -⟩ := ends k hk.le <;>
    have := goes_halves (h.goes k hk) (by rw [i₀]; exact h.end₀ k hk) (by rw [i₁]; exact h.end₁ k hk)
  · exact this.1
  · exact this.2

variable {b₀ B C ε L b : ℝ} {d : ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {s : ℕ → State} {K : ℕ}

/-- **Theorem 2 (a)** of solved_many_peaks.rst, for the rows of a Weibull with (D): with the ceilings of Lemma 1 on the
stretch at which the ends stand, `K` rounds after which the method goes on, and the looks of the next, are at most
`1 + (B - b₀) √(6 C / ε)` looks. (The page's `2 D / h₀` falls away, as Lemma 1 holds for pieces of any length.) -/
theorem weibull_looks (hb₀ : 0 < b₀) (hl : Lemma1 rows b₀ B C d) (hε : 0 < ε) (hL : ∀ x > 0, highest rows x ≤ L) (hb : b₀ < b ∧ b < B)
    (htop : highest rows b = L) (h : Stands (highest rows) (ceiling (highest rows) d C) E₀ E₁ ε b₀ B s K) (hs : (s 0).H ≤ L) :
    ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + (B - b₀) * √(6 * C / ε) := by
  obtain ⟨hr, hgo⟩ := h.rounds hs hL
  have hD : 0 < B - b₀ := by linarith [hb.1, hb.2]
  -- the bound with any `h₀`, and these go to infinity
  have key : ∀ w > 0, ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / ε) :=
    fun w hw => halved_looks hr (second_order_of hl.near hl.nonneg hb htop (fun x hx => hL x (hb₀.trans_le hx.1)) w) hw hl.nonneg hε hgo
  have lim : Tendsto (fun w : ℝ => 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / ε)) atTop (𝓝 (1 + 0 + (B - b₀) * √(6 * C / ε))) :=
    ((tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id))).add tendsto_const_nhds
  have := ge_of_tendsto lim ((eventually_gt_atTop 0).mono key)
  linarith

/-- **Theorem 2 (b)** of solved_many_peaks.rst, for the rows of a Weibull with (D): where the highest value is had at the shapes
`tops` only, each with a bend of at least `c` down to the distance `r`, and all else is lower by `η`, the looks grow with the
log of `1 / ε` only. -/
theorem weibull_looks_peaks (hb₀ : 0 < b₀) (hl : Lemma1 rows b₀ B C d) {η c r : ℝ} (hε : 0 < ε) (hεη : ε ≤ η) (hc : 0 < c)
    (hL : ∀ x > 0, highest rows x ≤ L) (hb : b₀ < b ∧ b < B) (htop : highest rows b = L) (tops : Finset ℝ)
    (hnear : ∀ t ∈ tops, ∀ x, b₀ ≤ x → x ≤ B → |x - t| ≤ r → highest rows x ≤ L - c / 2 * (x - t) ^ 2)
    (hfar : ∀ x, b₀ ≤ x → x ≤ B → (∀ t ∈ tops, r < |x - t|) → highest rows x ≤ L - η)
    (h : Stands (highest rows) (ceiling (highest rows) d C) E₀ E₁ ε b₀ B s K) (hs : (s 0).H ≤ L) :
    ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤
      1 + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) := by
  obtain ⟨hr, hgo⟩ := h.rounds hs hL
  have key : ∀ w > 0, ∑ k ∈ Finset.range (K + 1), ((s k).pieces.length : ℝ) ≤ 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / η) +
      2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)) :=
    fun w hw => halved_looks_peaks hr (second_order_of hl.near hl.nonneg hb htop (fun x hx => hL x (hb₀.trans_le hx.1)) w) hw hl.nonneg
      hε hεη hc tops hnear hfar hgo
  have lim : Tendsto (fun w : ℝ => 1 + 2 * (B - b₀) / w + (B - b₀) * √(6 * C / η) +
      2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε))) atTop
      (𝓝 (1 + 0 + (B - b₀) * √(6 * C / η) + 2 * tops.card * (√(3 * C / c) + 3) * (1 + 1 / 2 * Real.logb 2 (η / ε)))) :=
    ((tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)).add tendsto_const_nhds).add tendsto_const_nhds
  have := ge_of_tendsto lim ((eventually_gt_atTop 0).mono key)
  linarith

/-- **Theorem 3 (a)** of solved_many_peaks.rst, for the rows of a Weibull with (D): halve on between ends that stand, with the
ceilings of Lemma 1. Then all that is left comes as near as one likes to the shapes with the highest value; and if there
is one, it is in a piece left and all pieces left are about it. -/
theorem weibull_left_near_best (hb₀ : 0 < b₀) (hl : Lemma1 rows b₀ B C d) (hL : ∀ x > 0, highest rows x ≤ L) (hb : b₀ < b ∧ b < B)
    (htop : highest rows b = L) (h : ∀ K, Rounds (highest rows) (ceiling (highest rows) d C) b₀ B L s K) {δ : ℝ} (hδ : 0 < δ) :
    (∃ N, ∀ k ≥ N, ∀ p ∈ kept (ceiling (highest rows) d C) (s k) (s (k + 1)).H, ∀ x, p.1 ≤ x → x ≤ p.2 →
      ∃ y, b₀ ≤ y ∧ y ≤ B ∧ highest rows y = L ∧ |x - y| < δ) ∧
    ((∀ y, b₀ ≤ y → y ≤ B → highest rows y = L → y = b) →
      ∃ N, ∀ k ≥ N, (∀ p ∈ kept (ceiling (highest rows) d C) (s k) (s (k + 1)).H, b - δ < p.1 ∧ p.2 < b + δ) ∧
        ∃ p ∈ kept (ceiling (highest rows) d C) (s k) (s (k + 1)).H, p.1 ≤ b ∧ b ≤ p.2) := by
  have hs := second_order_of hl.near hl.nonneg hb htop (fun x hx => hL x (hb₀.trans_le hx.1)) 1
  exact ⟨left_near_best h hs one_pos hl.nonneg hδ, fun one => left_near_one_best h hs one_pos hl.nonneg one hδ⟩

end Surpyval.SolvedManyPeaksWeibull

#print axioms Surpyval.SolvedManyPeaksWeibull.lemma1_holds
#print axioms Surpyval.SolvedManyPeaksWeibull.weibull_looks
#print axioms Surpyval.SolvedManyPeaksWeibull.weibull_looks_peaks
#print axioms Surpyval.SolvedManyPeaksWeibull.weibull_left_near_best
