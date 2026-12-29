import SurpyvalProofs.SolvedManyPeaksRight

/-!
# The ends can be moved until their ceilings are below what was seen

Theorem 3 (a) of `docs/proofs/solved_many_peaks.rst`, its second sentence, for the rows of a Weibull with (D): if the highest value `L` is above the limits of the likelihood at both ends, so above the upper limits of `ℓ*` there, then the ceilings beyond the ends
are below a number that is itself below `L`, from some ends on (`ends_there`); and on a stretch with such ends `H` passes that number after finitely many rounds, and all that is left is then as near to the best shapes as one likes (`left_closes_in`).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksMoved

open SolvedManyPeaksMethod SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRight SolvedManyPeaksStart SolvedManyPeaksFar SolvedManyPeaksLooks SolvedManyPeaksWeibull

variable {rows : List Row}

/-- `L` is above the limits at both ends: near the shape 0 and for large shapes `ℓ*` is at most a number below `L`. -/
def AboveEnds (rows : List Row) (L : ℝ) : Prop := ∃ M < L, (∀ᶠ b in 𝓝[>] 0, highest rows b ≤ M) ∧ ∀ᶠ b in atTop, highest rows b ≤ M

/-- **The ends are there**: if `L` is above the limits at both ends there are a number `H₀ < L`, a lower end `a₀` and an upper end `B₀` between which every best shape is, such that every lower end up to `a₀` and every upper end from `B₀` on has a ceiling below
`H₀`. Halving any lower end and doubling any upper one comes to them. -/
theorem ends_there (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {L : ℝ} (hE : AboveEnds rows L) :
    ∃ a₀ B₀ H₀ : ℝ, 0 < a₀ ∧ a₀ < B₀ ∧ H₀ < L ∧ (∀ y, 0 < y → highest rows y = L → a₀ < y ∧ y < B₀) ∧ (∀ v, 0 < v → v ≤ a₀ → lowerCeiling rows v < (H₀ : EReal)) ∧ (∀ w, B₀ ≤ w → upperCeiling rows w < (H₀ : EReal)) ∧
      ∀ lo hi : ℝ, 0 < lo → 0 < hi → ∃ n : ℕ, ∀ m ≥ n, lo / 2 ^ m ≤ a₀ ∧ B₀ ≤ 2 ^ m * hi := by
  obtain ⟨M, hM, near, far⟩ := hE
  set η := (L - M) / 3 with hη
  have η0 : 0 < η := by rw [hη]; linarith
  have e₀ := (lower_tends h hD).1 M near η η0
  have e₁ := (upper_tends h hD).1 M far η η0
  obtain ⟨u, hu, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (near.and e₀)
  have hu : 0 < u := hu
  obtain ⟨w, hw⟩ := eventually_atTop.mp (far.and e₁)
  have lt : ((M + η : ℝ) : EReal) < ((M + 2 * η : ℝ) : EReal) := EReal.coe_lt_coe_iff.mpr (by linarith)
  refine ⟨u / 2, max w u, M + 2 * η, half_pos hu, lt_of_lt_of_le (half_lt_self hu) (le_max_right _ _), by linarith [show 3 * η = L - M by rw [hη]; ring], fun y hy e => ⟨?_, ?_⟩, fun v hv hvu => ?_, fun x hx => ?_, fun lo hi hlo hhi => ?_⟩
  · by_contra hc
    have := (hsub ⟨hy, by linarith [not_lt.mp hc]⟩).1
    linarith
  · by_contra hc
    have := (hw y ((le_max_left _ _).trans (not_lt.mp hc))).1
    linarith
  · exact (hsub ⟨hv, by linarith⟩).2.trans_lt lt
  · exact (hw x ((le_max_left _ _).trans hx)).2.trans_lt lt
  · have g := tendsto_pow_atTop_atTop_of_one_lt (one_lt_two (α := ℝ))
    obtain ⟨n, hn⟩ := eventually_atTop.mp ((g.eventually_ge_atTop (lo / (u / 2))).and (g.eventually_ge_atTop (max w u / hi)))
    refine ⟨n, fun m hm => ?_⟩
    obtain ⟨h1, h2⟩ := hn m hm
    have p : (0:ℝ) < 2 ^ m := by positivity
    exact ⟨by rw [div_le_iff₀ (half_pos hu)] at h1; rw [div_le_iff₀ p]; linarith, by rwa [div_le_iff₀ hhi] at h2⟩

/-- **Theorem 3 (a)** of solved_many_peaks.rst. `L` is the highest value, had at the shape `b`, and above the limits at both ends. Then there are ends `a₀` and `B₀`, come to by moving any ends outwards, such that from any ends `v ≤ a₀` and `w ≥ B₀`, with the ceilings of
Lemma 1 on the pieces, after finitely many rounds the ceilings beyond both ends are below `H`, so that every best shape is in a piece that is left, and every point of a piece left is as near to a best shape as one likes. -/
theorem left_closes_in (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {L b : ℝ} (hL : ∀ x > 0, highest rows x ≤ L) (hb : 0 < b) (htop : highest rows b = L) (hE : AboveEnds rows L) :
    ∃ a₀ B₀ : ℝ, 0 < a₀ ∧ a₀ < B₀ ∧ (∀ y, 0 < y → highest rows y = L → a₀ < y ∧ y < B₀) ∧ (∀ lo hi : ℝ, 0 < lo → 0 < hi → ∃ n : ℕ, ∀ m ≥ n, lo / 2 ^ m ≤ a₀ ∧ B₀ ≤ 2 ^ m * hi) ∧
      ∀ (v w C : ℝ) (d : ℝ → ℝ) (s : ℕ → State), 0 < v → v ≤ a₀ → B₀ ≤ w → Lemma1 rows v w C d → (∀ K, Rounds (highest rows) (ceiling (highest rows) d C) v w L s K) → ∀ δ > 0,
        ∃ N, ∀ k ≥ N, lowerCeiling rows v < ((s (k + 1)).H : EReal) ∧ upperCeiling rows w < ((s (k + 1)).H : EReal) ∧
          (∀ y, 0 < y → highest rows y = L → ∃ p ∈ (s (k + 1)).pieces, p.1 ≤ y ∧ y ≤ p.2) ∧
          ∀ p ∈ kept (ceiling (highest rows) d C) (s k) (s (k + 1)).H, ∀ x, p.1 ≤ x → x ≤ p.2 → ∃ y, 0 < y ∧ highest rows y = L ∧ |x - y| < δ := by
  obtain ⟨a₀, B₀, H₀, ha, hab, hH, best, low, up, move⟩ := ends_there h hD hE
  refine ⟨a₀, B₀, ha, hab, best, move, fun v w C d s hv hva hBw hl hr δ hδ => ?_⟩
  have inside : ∀ y, 0 < y → highest rows y = L → v < y ∧ y < w := fun y hy e => ⟨hva.trans_lt (best y hy e).1, (best y hy e).2.trans_le hBw⟩
  have hs : ∀ y, 0 < y → highest rows y = L → SecondOrder (highest rows) (ceiling (highest rows) d C) v w 1 C L y := fun y hy e =>
    second_order_of hl.near hl.nonneg (inside y hy e) e (fun x hx => hL x (hv.trans_le hx.1)) 1
  obtain ⟨N₁, hN₁⟩ := (weibull_left_near_best hv hl hL (inside b hb htop) htop hr hδ).1
  -- the highest value seen passes `H₀`
  have small : Tendsto (fun k : ℕ => (w - v) / 2 ^ k / 2) atTop (𝓝 0) := by
    have := (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1/2 : ℝ)) (by norm_num) (by norm_num)).const_mul ((w - v) / 2)
    rw [mul_zero] at this
    exact this.congr fun k => by rw [one_div, inv_pow]; ring
  have lim : Tendsto (fun k : ℕ => L - C / 2 * ((w - v) / 2 ^ k / 2) ^ 2) atTop (𝓝 L) := by simpa using ((small.pow 2).const_mul (C / 2)).const_sub L
  obtain ⟨N₂, hN₂⟩ := eventually_atTop.mp ((small.eventually (ge_mem_nhds one_pos)).and (lim.eventually (lt_mem_nhds hH)))
  refine ⟨max N₁ N₂, fun k hk => ?_⟩
  obtain ⟨g1, g2⟩ := hN₂ k ((le_max_right _ _).trans hk)
  have seen := (hr (k + 1)).seen (hs b hb htop) hl.nonneg (Nat.lt_succ_self k) g1
  have H : (H₀ : EReal) ≤ ((s (k + 1)).H : EReal) := EReal.coe_le_coe_iff.mpr (g2.le.trans seen)
  refine ⟨(low v hv hva).trans_le H, (up w hBw).trans_le H, fun y hy e => (hr (k + 1)).holds (hs y hy e) le_rfl, fun p hp x h1 h2 => ?_⟩
  obtain ⟨y, y0, -, y2, y3⟩ := hN₁ k ((le_max_left _ _).trans hk) p hp x h1 h2
  exact ⟨y, hv.trans_le y0, y2, y3⟩

end Surpyval.SolvedManyPeaksMoved

#print axioms Surpyval.SolvedManyPeaksMoved.ends_there
#print axioms Surpyval.SolvedManyPeaksMoved.left_closes_in
