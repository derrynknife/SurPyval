import SurpyvalProofs.SolvedManyPeaksRight
import SurpyvalProofs.SolvedManyPeaksTops
import SurpyvalProofs.SolvedManyPeaksZero

/-!
# The ceilings of the pieces that the package works out

`docs/proofs/solved_many_peaks.rst`, "The ceilings of the package", after Lemma 4. They are those of Theorem 10a of the counting page with Lemma 4, along a line in the log of the rate
(`LineBound`), or that of Lemma 3 where it is lower (`ZeroBound`), and not those of Lemma 1. Here it is shown that they serve Theorem 1 as well: `pieceCeiling_serves`.

`pieceCeiling rows best x y` is the least number that these theorems show for the piece from `x` to `y`, and infinite where they show none. The method of `SolvedManyPeaksMethod.lean` has numbers
for the ceilings of the pieces. `asReal top` puts a number `top` for infinity; with `top > L + ε` the method does the same with it as with infinity (`asReal_kept`, `asReal_stops`): it
keeps the piece, and does not stop.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksPieces

open SolvedManyPeaksMethod SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksRate SolvedManyPeaksRight SolvedManyPeaksFar SolvedManyPeaksRanges SolvedManyPeaksSettled
  SolvedManyPeaksZero SolvedManyPeaksRows

variable {rows : List Row}

/-! ## The bounds -/

open Classical in
/-- Theorem 10a of the counting page with Lemma 4: `V` is the value at `m` on the line `c + φ (b - m)` of the log of the rate, what the likelihood rises by at most along the line on either side
(`sideRise`, by the slope at `m`, between `-Am` and `Ap`, and `M`, at least the second slope along the line all over the piece), and what a better rate adds at most, `s ^ 2 / (2 μ)`:
`s` is at least the slope in the log of the rate in size, all over the piece, `μ` at most the sum of Lemma 4 (a), and `s ≤ f μ`. -/
def LineBound (rows : List Row) (x y V : ℝ) : Prop :=
  ∃ (m c φ Ap Am M s f μ : ℝ) (most least : Row → ℝ), 0 < x ∧ m ∈ Icc x y ∧ 0 ≤ Ap ∧ 0 ≤ Am ∧ lineSum rows φ m (exp c) ≤ Ap ∧ -Am ≤ lineSum rows φ m (exp c) ∧
    (∀ b ∈ Icc x y, (sumRows rows fun row => row.bendsAlong φ b (lineK c φ m b)) ≤ M) ∧ (∀ b ∈ Icc x y, |rateSum rows b (lineK c φ m b)| ≤ s) ∧
    (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → lineK c φ m b * hazSize row.aliveAt q b ≤ most row) ∧
    (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ lineK c φ m b * hazSize row.l r b) ∧ 0 < μ ∧
    μ ≤ (sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0) ∧ s ≤ f * μ ∧
    V = (sumRows rows fun row => row.valueAt m (exp c)) + max (sideRise Ap M (y - m)) (sideRise Am M (m - x)) + s ^ 2 / (2 * μ)

/-- Lemma 3: no unit is known to have failed in a window without an end, `g` is at least the slope in the rate at the rate 0 all over the piece, and `V` is the best limit `B`, or that and
`g ^ 2 / (2 μ)`. -/
def ZeroBound (rows : List Row) (best : EReal) (x y V : ℝ) : Prop :=
  0 < x ∧ SolvedManyPeaksRows.openFound rows = 0 ∧ ∃ B g : ℝ, best = B ∧ (∀ b ∈ Icc x y, (sumRows rows fun row => Row.smoothSlope row b 0) ≤ g) ∧
    ((g ≤ 0 ∧ V = B) ∨ ∃ (K : ℝ) (E₁ E₂ : Row → ℝ), 0 < K ∧ (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → hazSize row.aliveAt q b ≤ E₁ row) ∧
      (∀ b ∈ Icc x y, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < E₂ row ∧ E₂ row ≤ hazSize row.l r b) ∧ 0 < g ∧ g ≤ K * zeroBend rows K E₁ E₂ ∧ V = B + g ^ 2 / (2 * zeroBend rows K E₁ E₂))

/-- The ceiling of a piece: the least of these. -/
noncomputable def pieceCeiling (rows : List Row) (best : EReal) (x y : ℝ) : EReal := sInf {V | ∃ V' : ℝ, (LineBound rows x y V' ∨ ZeroBound rows best x y V') ∧ V = V'}

lemma line_above (h : ∀ row ∈ rows, row.Legal) {x y V b : ℝ} (hV : LineBound rows x y V) (hb : b ∈ Icc x y) : highest rows b ≤ V := by
  classical
  obtain ⟨m, c, φ, Ap, Am, M, s, f, μ, most, least, hx, hm, hAp0, hAm0, hAp, hAm, hM, hs, hmost, hleast, hμ, hμ', hsf, rfl⟩ := hV
  have pos : ∀ b ∈ Icc x y, 0 < b := fun b hb => hx.trans_le hb.1
  have em : lineK c φ m m = exp c := by simp [lineK]
  have h1 := below_parabola (G := fun b => sumRows rows fun row => row.valueAt b (lineK c φ m b)) (G' := fun b => sumRows rows fun row => row.alongLine φ b (lineK c φ m b))
    (G'' := fun b => sumRows rows fun row => row.bendsAlong φ b (lineK c φ m b)) (convex_Icc x y) hm hb
    (fun x hx => hasDeriv_sumRows (F := fun row b => row.valueAt b (lineK c φ m b)) (F' := fun row b => row.alongLine φ b (lineK c φ m b)) fun row hr =>
      Row.hasDeriv_valueAt (h row hr) (hasDeriv_lineK c φ m x) (lineK_pos _ _ _ _) (pos x hx))
    (fun x hx => hasDeriv_sumRows (F := fun row b => row.alongLine φ b (lineK c φ m b)) (F' := fun row b => row.bendsAlong φ b (lineK c φ m b)) fun row hr =>
      Row.hasDeriv_alongLine (h row hr) (hasDeriv_lineK c φ m x) (lineK_pos _ _ _ _) (pos x hx)) hM
  simp only [em] at h1
  have line : (sumRows rows fun row => row.valueAt b (lineK c φ m b)) ≤ (sumRows rows fun row => row.valueAt m (exp c)) + max (sideRise Ap M (y - m)) (sideRise Am M (m - x)) := by
    rcases le_total m b with hmb | hbm
    · have h2 := (side_ceiling (M := M) hAp0 hAp (sub_nonneg.mpr hmb) (sub_le_sub_right hb.2 m)).1
      have := le_max_left (sideRise Ap M (y - m)) (sideRise Am M (m - x))
      unfold lineSum at h2; linarith
    · have h2 := (side_ceiling (M := M) (s := -lineSum rows φ m (exp c)) hAm0 (by linarith) (sub_nonneg.mpr hbm) (sub_le_sub_left hb.1 m)).1
      have e : (m - b) ^ 2 = (b - m) ^ 2 := by ring
      rw [e] at h2
      have := le_max_right (sideRise Ap M (y - m)) (sideRise Am M (m - x))
      unfold lineSum at h2; linarith
  have b0 := pos b hb
  refine highest_le' fun alpha ha => ?_
  have hk := lineK_pos c φ m b
  have h3 := better_rate_adds h b0 hk most least (hmost b hb) (hleast b hb) hμ hμ' (hs b hb) hsf (x := b * alpha ^ (-b) / lineK c φ m b)
    (div_pos (mul_pos b0 (rpow_pos_of_pos ha _)) hk)
  rw [div_mul_cancel₀ _ hk.ne', ← logLik_sumRows h b0 (mul_pos b0 (rpow_pos_of_pos ha _)), rateLik, mul_div_cancel_left₀ _ b0.ne', scaleAt_rate ha b0] at h3
  linarith

lemma zero_above (h : ∀ row ∈ rows, row.Legal) {best : EReal} (hbest : ∀ b, (b, 0) ∈ domain rows → (inTwo rows (b, 0) : EReal) ≤ best) {x y V b : ℝ} (hV : ZeroBound rows best x y V)
    (hb : b ∈ Icc x y) : highest rows b ≤ V := by
  obtain ⟨hx, h0, B, g, rfl, hg, hh⟩ := hV
  have b0 := hx.trans_le hb.1
  have le := EReal.coe_le_coe_iff.mp (hbest b ⟨b0, Or.inl h0⟩)
  obtain ⟨z₁, z₂⟩ := rate_zero_ceiling h h0 b0 (hg b hb)
  rcases hh with ⟨hg0, rfl⟩ | ⟨K, E₁, E₂, hK, h₁, h₂, hg0, hgK, rfl⟩
  · exact (z₁ hg0).trans le
  · have := z₂ hK (h₁ b hb) (h₂ b hb) hg0 hgK; linarith

/-- No value on a piece is above its ceiling. -/
theorem pieceCeiling_above (h : ∀ row ∈ rows, row.Legal) {best : EReal} (hbest : ∀ b, (b, 0) ∈ domain rows → (inTwo rows (b, 0) : EReal) ≤ best) {x y b : ℝ} (hb : b ∈ Icc x y) :
    (highest rows b : EReal) ≤ pieceCeiling rows best x y := by
  refine le_sInf ?_
  rintro _ ⟨V, hV | hV, rfl⟩
  · exact EReal.coe_le_coe_iff.mpr (line_above h hV hb)
  · exact EReal.coe_le_coe_iff.mpr (zero_above h hbest hV hb)

/-! ## Short pieces, where the best rate is above 0 -/

lemma chi_continuous {z : ℝ} (hz : 0 < z) : ContinuousAt chiOf z := by
  have e : chiOf =ᶠ[𝓝 z] fun z => shareBend z * z ^ 2 := by
    filter_upwards [lt_mem_nhds hz] with w hw
    rw [shareBend_eq hw, div_mul_cancel₀ _ (by positivity)]
  exact ((shareBend_continuous.continuousAt.mul (continuousAt_id.pow 2)) : ContinuousAt (fun z => shareBend z * z ^ 2) z).congr e.symm

open Classical in
/-- The sum of Lemma 4 (a) for a small `f = t`, with hazards that are off by the share `t`, is more than half the bend at the shape and the best rate. -/
lemma least_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a k : ℝ} (ha : 0 < a) (hk : 0 < k) : ∃ t, 0 < t ∧ t < 1 / 2 ∧
    bendSum rows a k / 2 < sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then
      Row.leastBend row t (onEnd (fun q => (1 + t) * (k * hazSize row.aliveAt q a)) row.goneBy) (onEnd (fun r => (1 - t) * (k * hazSize row.l r a)) row.r) else 0 := by
  have hB := bendSum_pos h hD ha hk
  -- each row's number is at least one that is continuous
  let G : Row → ℝ → ℝ := fun row t => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then
    row.n * ((if row.r = ⊤ then 1 else onEnd (fun r => chiOf ((1 + t) * ((1 - t) * (k * hazSize row.l r a)))) row.r) / (1 + t) ^ 2 -
      onEnd (fun q => chiOf ((1 - t) * ((1 + t) * (k * hazSize row.aliveAt q a))) / (1 - t) ^ 2) row.goneBy) else 0
  have lim : ∀ row ∈ rows, Tendsto (G row) (𝓝[>] 0) (𝓝 (row.bendsInRate a k)) := fun row hr => by
    obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts (h row hr)
    by_cases hf : row.exact = 1 ∨ row.goneBy ≠ ⊤
    · have e := row_bend_eq (b := a) (k := k) (h row hr) hf 1
      simp only [one_mul] at e
      rw [e]
      have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
      have up : ∀ {z : ℝ}, 0 < z → Tendsto (fun t : ℝ => chiOf ((1 + t) * ((1 - t) * z))) (𝓝[>] 0) (𝓝 (chiOf z)) := fun {z} hz => by
        have p := ((t0.const_add 1).mul (((t0.const_sub 1)).mul_const z))
        rw [add_zero, sub_zero, one_mul, one_mul] at p
        exact (chi_continuous hz).tendsto.comp p
      have dn : ∀ {z : ℝ}, 0 < z → Tendsto (fun t : ℝ => chiOf ((1 - t) * ((1 + t) * z)) / (1 - t) ^ 2) (𝓝[>] 0) (𝓝 (chiOf z)) := fun {z} hz => by
        have p := ((t0.const_sub 1).mul (((t0.const_add 1)).mul_const z))
        rw [add_zero, sub_zero, one_mul, one_mul] at p
        have := ((chi_continuous hz).tendsto.comp p).div ((t0.const_sub 1).pow 2) (by norm_num)
        rw [sub_zero, one_pow, div_one] at this; exact this
      have one : Tendsto (fun t : ℝ => (1 + t) ^ 2) (𝓝[>] 0) (𝓝 1) := by simpa using (t0.const_add 1).pow 2
      simp only [G, ite_eq_left hf]
      refine Tendsto.const_mul _ (Tendsto.sub ?_ ?_)
      · generalize row.r = r at *
        induction r with
        | top => simp only [ite_true, gEnd_top, zero_add]; simpa [Pi.div_def] using (tendsto_const_nhds (x := (1:ℝ))).div one one_ne_zero
        | coe r =>
          have hz := mul_pos hk (hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) ha)
          simp only [WithTop.coe_ne_top, ite_false, gEnd_coe, add_zero]
          simpa [Pi.div_def] using (up hz).div one one_ne_zero
      · generalize row.goneBy = q at *
        induction q with
        | top => simp only [gEnd_top]; exact tendsto_const_nhds
        | coe q =>
          simp only [gEnd_coe]
          exact dn (mul_pos hk (hazSize_pos (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) ha))
    · simp only [G, ite_eq_right hf]
      push Not at hf
      have hg : row.exact = 0 := by rcases hkind with ⟨h₁, -⟩ | ⟨h₁, -⟩ <;> [exact absurd h₁ hf.1; exact h₁]
      have hr' : row.r = ⊤ := by
        rcases hkind with ⟨h₁, -⟩ | ⟨-, h₂⟩
        · exact absurd h₁ hf.1
        · rw [hf.2] at h₂; exact top_le_iff.mp h₂
      have : row.bendsInRate a k = 0 := by unfold Row.bendsInRate; rw [hg, hf.2, hr']; simp [onEnd]
      rw [this]; exact tendsto_const_nhds
  have tot := tendsto_sumRows (F := G) lim
  obtain ⟨t, ht, ht1⟩ := ((tot.eventually (lt_mem_nhds (show bendSum rows a k / 2 < sumRows rows fun row => row.bendsInRate a k from half_lt_self hB))).and
    (Ioo_mem_nhdsGT (show (0:ℝ) < 1 / 2 by norm_num))).exists
  refine ⟨t, ht1.1, ht1.2, ht.trans_le (sumRows_le fun row hr => ?_)⟩
  obtain ⟨hn, -, -, -, -, hkind⟩ := Row.parts (h row hr)
  by_cases hf : row.exact = 1 ∨ row.goneBy ≠ ⊤
  swap
  · simp only [G, ite_eq_right hf]; exact le_rfl
  simp only [G, ite_eq_left hf]
  unfold Row.leastBend
  refine mul_le_mul_of_nonneg_left (le_max_of_le_right (le_max_of_le_left (sub_le_sub (le_of_eq ?_) ?_))) hn.le
  · congr 1
    generalize row.r = r
    induction r with
    | top => simp
    | coe r => simp [onEnd]
  · rcases hkind with ⟨h₁, h₂, -⟩ | ⟨h₁, -⟩
    · rw [h₁, h₂, ite_eq_left rfl, gEnd_top]
    · rw [h₁, ite_eq_right zero_ne_one]
      have hq := hf.resolve_left (by rw [h₁]; exact zero_ne_one)
      obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hq
      rw [← hq, gEnd_coe, gEnd_coe]
      unfold mostChi
      rw [ite_eq_left (by linarith [ht1.2])]
      exact min_le_left _ _

/-- A finite number of rows, each for all shapes near `a`. -/
lemma rows_near {P : Row → ℝ → Prop} {a : ℝ} (h : ∀ row ∈ rows, ∀ᶠ b in 𝓝 a, P row b) : ∀ᶠ b in 𝓝 a, ∀ row ∈ rows, P row b := by
  induction rows with
  | nil => simp
  | cons r rows ih =>
    filter_upwards [h r List.mem_cons_self, ih fun row hr => h row (List.mem_cons_of_mem _ hr)] with b h₁ h₂ row hr
    rcases List.mem_cons.mp hr with rfl | hr
    · exact h₁
    · exact h₂ row hr

lemma hazSize_near {p q a : ℝ} (hp : 0 ≤ p) (hpq : p < q) (ha : 0 < a) : ContinuousAt (fun b => hazSize p q b) a := (hasDeriv_hazSize hp hpq ha).continuousAt

/-- **Short pieces about a shape with a best rate above 0** have a ceiling of the first kind that is next to `ℓ*` there. -/
lemma line_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (ha : 0 < a) (h0 : rateSum rows a (exp c₀) = 0) {η : ℝ} (hη : 0 < η) :
    ∃ δ > 0, ∀ x y, 0 < x → x < y → a - δ < x → y < a + δ → ∃ V, LineBound rows x y V ∧ V ≤ highest rows a + η := by
  classical
  have hk := exp_pos c₀
  set k := exp c₀ with hkdef
  have hB := bendSum_pos h hD ha hk
  obtain ⟨t, t0, t1, hleast⟩ := least_near h hD ha hk
  set μ := bendSum rows a k / 2 with hμ
  have μ0 : 0 < μ := half_pos hB
  set most : Row → ℝ := fun row => onEnd (fun q => (1 + t) * (k * hazSize row.aliveAt q a)) row.goneBy
  set least : Row → ℝ := fun row => onEnd (fun r => (1 - t) * (k * hazSize row.l r a)) row.r
  -- the slope in the rate that is allowed
  set s := min (t * μ) (min 1 (μ * η / 2)) with hs
  have s0 : 0 < s := lt_min (mul_pos t0 μ0) (lt_min one_pos (by positivity))
  have s1 : s ≤ t * μ := min_le_left _ _
  have s2 : s ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have s3 : s ≤ μ * η / 2 := (min_le_right _ _).trans (min_le_right _ _)
  have gain : s ^ 2 / (2 * μ) ≤ η / 4 := by
    rw [div_le_iff₀ (by positivity)]
    have : s ^ 2 ≤ s := by nlinarith
    linarith
  set A := |lineSum rows 0 a k| + 1
  set M := |sumRows rows fun row => row.bendsAlong 0 a k| + 1
  have A0 : 0 < A := by positivity
  have M0 : 0 < M := by positivity
  have at_k : ∀ {F : ℝ × ℝ → ℝ}, ContinuousAt F (a, c₀) → ContinuousAt (fun b => F (b, c₀)) a := fun hF => ContinuousAt.comp (f := fun b : ℝ => (b, c₀)) (x := a) hF (by fun_prop)
  have e₁ : ∀ᶠ b in 𝓝 a, |rateSum rows b k| < s := by
    have := (at_k (near_rate ha h (c := c₀))).abs
    exact this.eventually (gt_mem_nhds (by change |rateSum rows a k| < s; rw [h0, abs_zero]; exact s0))
  have e₂ : ∀ᶠ b in 𝓝 a, |lineSum rows 0 b k| < A := (at_k (near_line ha h 0 (c := c₀))).abs.eventually (gt_mem_nhds (lt_add_one _))
  have e₃ : ∀ᶠ b in 𝓝 a, |sumRows rows fun row => row.bendsAlong 0 b k| < M := (at_k (near_bends ha h 0 (c := c₀))).abs.eventually (gt_mem_nhds (lt_add_one _))
  have e₄ : ∀ᶠ b in 𝓝 a, (sumRows rows fun row => row.valueAt b k) < highest rows a + η / 4 := by
    have hv : highest rows a = sumRows rows fun row => row.valueAt a k := by
      rw [hkdef, ← SolvedManyPeaksTops.highest_at h (apart_says hD) ha h0]
    have c := (path_slopes h (hasDerivAt_const a c₀) ha).1.continuousAt
    exact c.eventually (gt_mem_nhds (by rw [hv]; linarith))
  have e₅ : ∀ᶠ b in 𝓝 a, ∀ row ∈ rows, (∀ q : ℝ, row.goneBy = q → k * hazSize row.aliveAt q b ≤ most row) ∧ ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * hazSize row.l r b := by
    refine rows_near fun row hr => ?_
    obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    refine Filter.Eventually.and ?_ ?_
    · simp only [most]
      generalize row.goneBy = q at *
      induction q with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe q =>
        have hz := mul_pos hk (hazSize_pos (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) ha)
        have := ((hazSize_near (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) ha).const_mul k).eventually (gt_mem_nhds (show k * hazSize row.aliveAt q a < (1 + t) * (k * hazSize row.aliveAt q a) by nlinarith))
        filter_upwards [this] with b hb q' hq
        obtain rfl := WithTop.coe_injective hq
        exact hb.le
    · simp only [least]
      generalize row.r = r at *
      induction r with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe r =>
        have hz := mul_pos hk (hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) ha)
        have := ((hazSize_near hl (WithTop.coe_lt_coe.mp hlr) ha).const_mul k).eventually (lt_mem_nhds (show (1 - t) * (k * hazSize row.l r a) < k * hazSize row.l r a by nlinarith))
        filter_upwards [this] with b hb r' hr'
        obtain rfl := WithTop.coe_injective hr'
        exact ⟨mul_pos (by linarith) hz, hb.le⟩
  obtain ⟨δ, hδ, near⟩ := Metric.eventually_nhds_iff.mp (e₁.and (e₂.and (e₃.and (e₄.and e₅))))
  refine ⟨min δ (min 1 (η / (4 * (A + M)))), lt_min hδ (lt_min one_pos (by positivity)), fun x y hx hxy h₁ h₂ => ?_⟩
  set d := min δ (min 1 (η / (4 * (A + M)))) with hd
  have d1 : d ≤ δ := min_le_left _ _
  have d2 : d ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have d3 : d * (4 * (A + M)) ≤ η := by rw [← le_div_iff₀ (by positivity)]; exact (min_le_right _ _).trans (min_le_right _ _)
  have line : ∀ m b, lineK c₀ 0 m b = k := fun m b => by simp [lineK, hkdef]
  have inn : ∀ b ∈ Icc x y, dist b a < δ := fun b hb => by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hb.1, hb.2]
  have mm : (x + y) / 2 ∈ Icc x y := ⟨by linarith, by linarith⟩
  have N := fun b (hb : b ∈ Icc x y) => near (inn b hb)
  have lm := abs_lt.mp (N _ mm).2.1
  refine ⟨_, ⟨(x + y) / 2, c₀, 0, A, A, M, s, t, μ, most, least, hx, mm, A0.le, A0.le, lm.2.le, lm.1.le, fun b hb => ?_, fun b hb => ?_, fun b hb row hr => ?_, fun b hb row hr => ?_, μ0, ?_, s1, rfl⟩, ?_⟩
  · rw [line]; exact (le_abs_self _).trans (N b hb).2.2.1.le
  · rw [line]; exact (N b hb).1.le
  · rw [line]; exact ((N b hb).2.2.2.2 row hr).1
  · rw [line]; exact ((N b hb).2.2.2.2 row hr).2
  · refine hleast.le.trans (le_of_eq (sumRows_congr fun row _ => ?_))
    congr
  · have side : ∀ w, 0 ≤ w → w ≤ d → sideRise A M w ≤ η / 4 := fun w hw hwd => by
      unfold sideRise
      rw [ite_eq_right (fun hc => absurd hc.1 (not_lt.mpr M0.le))]
      have : w * (A + M * w / 2) ≤ d * (A + M) := mul_le_mul hwd (by nlinarith) (by positivity) (hw.trans hwd)
      linarith
    have v := (N _ mm).2.2.2.1
    have := max_le (side (y - (x + y) / 2) (by linarith) (by linarith)) (side ((x + y) / 2 - x) (by linarith) (by linarith))
    linarith

/-! ## Short pieces, where the best rate is 0 -/

/-- The second slope of `log ((1 - e ^ (- z)) / z)` at 0. -/
lemma shareBend_zero : shareBend 0 = 1 / 12 := by
  refine le_antisymm (shareBend_le le_rfl) (ge_of_tendsto (b := (1:ℝ) / 12) (f := fun z : ℝ => shareBend z + z ^ 2 / 192) (x := 𝓝[>] (0:ℝ)) ?_ ?_)
  · have : ContinuousAt (fun z : ℝ => shareBend z + z ^ 2 / 192) 0 := shareBend_continuous.continuousAt.add (by fun_prop)
    simpa using this.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  · filter_upwards [self_mem_nhdsWithin] with z hz
    have hz : 0 < z := hz
    rw [shareBend_eq hz]
    -- `sinh x ≥ x + x ^ 3 / 6`
    have hx : 0 < z / 2 := half_pos hz
    have hs : z / 2 + (z / 2) ^ 3 / 6 ≤ sinh (z / 2) := by
      have := sum_le_hasSum (Finset.range 2) (fun n _ => by positivity) (Real.hasSum_sinh (z / 2))
      norm_num [Finset.sum_range_succ, Nat.factorial] at this ⊢
      linarith
    have q : z / 2 / sinh (z / 2) ≤ 1 / (1 + z ^ 2 / 24) := by
      rw [div_le_div_iff₀ (by linarith [pow_pos hx 3]) (by positivity)]
      nlinarith
    have q0 : 0 ≤ z / 2 / sinh (z / 2) := div_nonneg hx.le (by linarith [pow_pos hx 3])
    have q2 : (z / 2 / sinh (z / 2)) ^ 2 ≤ (1 / (1 + z ^ 2 / 24)) ^ 2 := pow_le_pow_left₀ q0 q 2
    have key : z ^ 2 / 12 - z ^ 4 / 192 ≤ 1 - (1 / (1 + z ^ 2 / 24)) ^ 2 := by
      rw [div_pow, one_pow, le_sub_iff_add_le, ← le_sub_iff_add_le', div_le_iff₀ (by positivity)]
      have : 0 ≤ z ^ 2 := sq_nonneg z
      have e : z ^ 4 = (z ^ 2) ^ 2 := by ring
      rw [e]
      generalize z ^ 2 = u at *
      nlinarith [mul_nonneg this this, mul_nonneg (mul_nonneg this this) this, mul_nonneg (mul_nonneg this this) (mul_nonneg this this)]
    unfold chiOf
    have : z ^ 2 / 12 - z ^ 4 / 192 ≤ 1 - (z / 2 / sinh (z / 2)) ^ 2 := by linarith
    have e : (1:ℝ) / 12 = (z ^ 2 / 12 - z ^ 4 / 192) / z ^ 2 + z ^ 2 / 192 := by field_simp; ring
    rw [e]
    gcongr

/-- **Short pieces about a shape with a best rate of 0** have a ceiling of the second kind that is next to `B^∞`. -/
lemma zero_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a B : ℝ} (hin : (a, 0) ∈ domain rows) (hle : inRate (inTwo rows) (a, 0) ≤ 0) {η : ℝ} (hη : 0 < η) :
    ∃ δ > 0, ∀ x y, 0 < x → x < y → a - δ < x → y < a + δ → ∃ V, ZeroBound rows (B : EReal) x y V ∧ V ≤ B + η := by
  have ha : 0 < a := hin.1
  have h0 : SolvedManyPeaksRows.openFound rows = 0 := hin.2.resolve_right (lt_irrefl _)
  have closed := each_closed h h0
  -- the page's `μ` for a small `K`
  have low : (sumRows rows fun row => Row.smoothBend row a 0) < 0 := by
    obtain ⟨-, e, -, ⟨row, hr, he⟩, -⟩ := hD
    exact sum_neg (fun r hr => (bend_at_zero (h r hr) (closed r hr) ha).1) ⟨row, hr, (bend_at_zero (h row hr) (closed row hr) ha).2 ⟨e, he⟩⟩
  let E₁ : ℝ → Row → ℝ := fun t row => onEnd (fun q => (1 + t) * hazSize row.aliveAt q a) row.goneBy
  let E₂ : ℝ → Row → ℝ := fun t row => onEnd (fun r => (1 - t) * hazSize row.l r a) row.r
  have lim : Tendsto (fun t => zeroBend rows t (E₁ t) (E₂ t)) (𝓝[>] 0) (𝓝 (sumRows rows fun row => -Row.smoothBend row a 0)) := by
    unfold zeroBend
    simp only [sums_two]
    refine tendsto_sumRows (F := fun row t => 1 / t ^ 2 * onEnd (fun _ => row.n * chiOf (t * E₂ t row)) row.r - 1 / 12 * onEnd (fun _ => row.n * E₁ t row ^ 2) row.goneBy) fun row hr => ?_
    obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
    have e : -Row.smoothBend row a 0 = row.n * (1 / 12 * onEnd (fun r => hazSize row.l r a ^ 2) row.r) - 1 / 12 * (row.n * onEnd (fun q => hazSize row.aliveAt q a ^ 2) row.goneBy) := by
      unfold Row.smoothBend
      simp only [zero_mul, shareBend_zero]
      have m : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => F q * (1 / 12)) q = 1 / 12 * onEnd F q := fun F q => by
        induction q with
        | top => simp [onEnd]
        | coe q => simp only [gEnd_coe]; ring
      rw [m, m]; ring
    rw [e]
    refine Tendsto.sub ?_ (Tendsto.const_mul _ ?_)
    · simp only [E₂]
      generalize row.r = r at *
      induction r with
      | top => simp only [gEnd_top, mul_zero]; exact tendsto_const_nhds
      | coe r =>
        simp only [gEnd_coe]
        have hz := hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) ha
        set z := hazSize row.l r a
        have p := t0.mul ((t0.const_sub 1).mul_const z)
        rw [zero_mul] at p
        have q := ((shareBend_continuous.tendsto 0).comp p).mul (((t0.const_sub 1).mul_const z).pow 2)
        rw [shareBend_zero, sub_zero, one_mul] at q
        refine (q.const_mul row.n).congr' ?_
        filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t ht
        have hu : 0 < (1 - t) * z := mul_pos (by linarith [ht.2]) hz
        have := ht.1.ne'
        have := hu.ne'
        have : 1 - t ≠ 0 := by linarith [ht.2]
        simp only [Function.comp]
        rw [shareBend_eq (mul_pos ht.1 hu)]
        field_simp
    · simp only [E₁]
      generalize row.goneBy = q at *
      induction q with
      | top => simp only [gEnd_top, mul_zero]; exact tendsto_const_nhds
      | coe q =>
        simp only [gEnd_coe]
        have := (((t0.const_add 1).mul_const (hazSize row.aliveAt q a)).pow 2).const_mul row.n
        simpa using this
  rw [sumRows_neg] at lim
  set Z := -(sumRows rows fun row => Row.smoothBend row a 0) / 2 with hZ
  have Z0 : 0 < Z := by rw [hZ]; linarith
  obtain ⟨t, hZt, t0, t1⟩ := ((lim.eventually (lt_mem_nhds (show Z < _ by rw [hZ]; linarith))).and (Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num))).exists
  set g := min (t * Z) (min 1 (Z * η)) with hg
  have g0 : 0 < g := lt_min (mul_pos t0 Z0) (lt_min one_pos (mul_pos Z0 hη))
  have g1 : g ≤ t * Z := min_le_left _ _
  have g2 : g ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have g3 : g ≤ Z * η := (min_le_right _ _).trans (min_le_right _ _)
  have gain : g ^ 2 / (2 * zeroBend rows t (E₁ t) (E₂ t)) ≤ η := by
    rw [div_le_iff₀ (by linarith)]
    have : g ^ 2 ≤ g := by nlinarith
    have : Z * η ≤ η * zeroBend rows t (E₁ t) (E₂ t) := by rw [mul_comm]; exact mul_le_mul_of_nonneg_left hZt.le hη.le
    nlinarith
  have slope : ∀ b, 0 < b → (sumRows rows fun row => Row.smoothSlope row b 0) = inRate (inTwo rows) (b, 0) := fun b hb => by
    have first : HasDerivAt (fun k => inTwo rows (b, k)) (sumRows rows fun row => Row.smoothSlope row b 0) 0 := by
      have : (fun k => inTwo rows (b, k)) = fun k => sumRows rows fun row => Row.smoothPart row (b, k) := by
        funext k; simp [inTwo, h0, smoothPart]
      rw [this]
      exact sum_hasDeriv (F := fun row k => Row.smoothPart row (b, k)) rows fun row => hasDeriv_smooth row b 0
    exact first.unique (inTwo_deriv h ⟨hb, Or.inl h0⟩).1
  have cr : ContinuousAt (fun b => inRate (inTwo rows) (b, 0)) a :=
    ContinuousAt.comp (f := fun b : ℝ => (b, (0:ℝ))) (x := a) ((inRate_smooth (isOpen_domain rows) (twice_smooth h)).continuousOn.continuousAt ((isOpen_domain rows).mem_nhds hin)) (by fun_prop)
  have e₁ : ∀ᶠ b in 𝓝 a, inRate (inTwo rows) (b, 0) < g := cr.eventually (gt_mem_nhds (hle.trans_lt g0))
  have e₅ : ∀ᶠ b in 𝓝 a, ∀ row ∈ rows, (∀ q : ℝ, row.goneBy = q → hazSize row.aliveAt q b ≤ E₁ t row) ∧ ∀ r : ℝ, row.r = r → 0 < E₂ t row ∧ E₂ t row ≤ hazSize row.l r b := by
    refine rows_near fun row hr => ?_
    obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
    refine Filter.Eventually.and ?_ ?_
    · simp only [E₁]
      generalize row.goneBy = q at *
      induction q with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe q =>
        have hz := hazSize_pos (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) ha
        have := (hazSize_near (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) ha).eventually (gt_mem_nhds (show hazSize row.aliveAt q a < (1 + t) * hazSize row.aliveAt q a by nlinarith))
        filter_upwards [this] with b hb q' hq
        obtain rfl := WithTop.coe_injective hq
        exact hb.le
    · simp only [E₂]
      generalize row.r = r at *
      induction r with
      | top => exact Eventually.of_forall fun b q hq => absurd hq.symm (WithTop.coe_ne_top)
      | coe r =>
        have hz := hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) ha
        have := (hazSize_near hl (WithTop.coe_lt_coe.mp hlr) ha).eventually (lt_mem_nhds (show (1 - t) * hazSize row.l r a < hazSize row.l r a by nlinarith))
        filter_upwards [this] with b hb r' hr'
        obtain rfl := WithTop.coe_injective hr'
        exact ⟨mul_pos (by linarith) hz, hb.le⟩
  obtain ⟨δ, hδ, near⟩ := Metric.eventually_nhds_iff.mp (e₁.and e₅)
  refine ⟨δ, hδ, fun x y hx hxy h₁ h₂ => ?_⟩
  have N := fun b (hb : b ∈ Icc x y) => near (y := b) (by rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hb.1, hb.2])
  refine ⟨_, ⟨hx, h0, B, g, rfl, fun b hb => ?_, Or.inr ⟨t, E₁ t, E₂ t, t0, fun b hb row hr => ((N b hb).2 row hr).1, fun b hb row hr => ((N b hb).2 row hr).2, g0, ?_, rfl⟩⟩, by linarith⟩
  · rw [slope b (hx.trans_le hb.1)]; exact (N b hb).1.le
  · exact g1.trans (mul_le_mul_of_nonneg_left hZt.le t0.le)

/-! ## They serve Theorem 1 -/

/-- A number for a ceiling that may be infinite: `top` in the place of infinity. -/
noncomputable def asReal (top : ℝ) (E : EReal) : ℝ := by classical exact if E = ⊤ then top else E.toReal

lemma asReal_ge {top f : ℝ} {E : EReal} (h : (f : EReal) ≤ E) (ht : f ≤ top) : f ≤ asReal top E := by
  unfold asReal
  split_ifs with c
  · exact ht
  · exact EReal.coe_le_coe_iff.mp (h.trans (EReal.le_coe_toReal c))

/-- With `top` above `H` the method keeps the same pieces with `asReal top` as with the ceilings themselves. -/
lemma asReal_kept {top H : ℝ} {E : EReal} (hE : E ≠ ⊥) (ht : H ≤ top) : H ≤ asReal top E ↔ (H : EReal) ≤ E := by
  unfold asReal
  split_ifs with c
  · simp [c, ht]
  · rw [← EReal.coe_le_coe_iff, EReal.coe_toReal c hE]

/-- With `top` above `H + ε` the method stops with `asReal top` where it does with the ceilings themselves. -/
lemma asReal_stops {top M : ℝ} {E : EReal} (hE : E ≠ ⊥) (ht : M < top) : asReal top E ≤ M ↔ E ≤ (M : EReal) := by
  unfold asReal
  split_ifs with c
  · simp [c, not_le.mpr ht]
  · rw [← EReal.coe_le_coe_iff, EReal.coe_toReal c hE]

/-- **The ceilings of the package serve Theorem 1**, "The ceilings of the package" in solved_many_peaks.rst: no value on a piece is above its ceiling, and as pieces shrink to a shape the ceilings tend to
no more than the larger of `ℓ*` there and `B^∞`. `best` is `B^∞`: it is at most `L`, and no limit of the likelihood at a rate of 0 is above it (Lemma 3 (a), `limit_not_above`). `top` is any number
not below `L`, in the place of infinity. -/
theorem pieceCeiling_serves (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {best : EReal} (hbest : ∀ b, (b, 0) ∈ domain rows → (inTwo rows (b, 0) : EReal) ≤ best) {L top : ℝ}
    (hL : IsLUB (SolvedManyPeaksRight.values rows) L) (htop : L ≤ top) : PieceCeiling rows (fun x y => asReal top (pieceCeiling rows best x y)) best where
  above := fun x y b hx hxb hby => by
    refine asReal_ge (pieceCeiling_above h hbest ⟨hxb, hby⟩) (le_trans ?_ htop)
    exact ((same_bound h hD).mpr hL).1 ⟨b, hx.trans_le hxb, rfl⟩
  tends := fun b M hb hM hbM η hη => by
    -- a bound that is a number
    have fin : ∀ {x y V : ℝ}, (LineBound rows x y V ∨ ZeroBound rows best x y V) → V ≤ M + η → x ≤ y → 0 < x → asReal top (pieceCeiling rows best x y) ≤ M + η := fun {x y V} hV hVM hxy hx => by
      have le : pieceCeiling rows best x y ≤ (V : EReal) := sInf_le ⟨V, hV, rfl⟩
      have nt : pieceCeiling rows best x y ≠ ⊤ := ne_top_of_le_ne_top (EReal.coe_ne_top V) le
      have nb : pieceCeiling rows best x y ≠ ⊥ := fun c => by
        have := pieceCeiling_above h hbest (x := x) (y := y) (b := x) ⟨le_rfl, hxy⟩
        rw [c] at this; exact EReal.coe_ne_bot _ (le_bot_iff.mp this)
      unfold asReal
      rw [ite_eq_right nt]
      refine le_trans ?_ hVM
      rwa [← EReal.coe_le_coe_iff, EReal.coe_toReal nt nb]
    rcases best_or_zero h hD hb with ⟨c₀, h0⟩ | ⟨hin, hle, -⟩
    · obtain ⟨δ, hδ, hall⟩ := line_tends h hD hb h0 hη
      refine ⟨δ, hδ, fun x y hx hxy h₁ h₂ => ?_⟩
      obtain ⟨V, hV, hVa⟩ := hall x y hx hxy h₁ h₂
      exact fin (Or.inl hV) (by linarith) hxy.le hx
    · have nb : best ≠ ⊥ := fun c => EReal.coe_ne_bot _ (le_bot_iff.mp (c ▸ hbest b hin))
      have nt : best ≠ ⊤ := ne_top_of_le_ne_top (EReal.coe_ne_top M) hbM
      obtain ⟨B, rfl⟩ : ∃ B : ℝ, best = B := ⟨_, (EReal.coe_toReal nt nb).symm⟩
      have := EReal.coe_le_coe_iff.mp hbM
      obtain ⟨δ, hδ, hall⟩ := zero_tends h hD (B := B) hin hle hη
      refine ⟨δ, hδ, fun x y hx hxy h₁ h₂ => ?_⟩
      obtain ⟨V, hV, hVa⟩ := hall x y hx hxy h₁ h₂
      exact fin (Or.inr hV) (by linarith) hxy.le hx

end Surpyval.SolvedManyPeaksPieces

#print axioms Surpyval.SolvedManyPeaksPieces.pieceCeiling_above
#print axioms Surpyval.SolvedManyPeaksPieces.pieceCeiling_serves
