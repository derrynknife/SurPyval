import SurpyvalProofs.Pieces

/-!
# Shapes near 0, where the best scale goes off

**Theorem 5 (d)** of `docs/proofs/turning_count.rst` (`no_level_small_rare`): no unit was seen to run on from the start, and some unit is known to have failed in a window without an end. The best `k` then goes to 0 as `b log (1 / b)` does.
-/

open Real Set Filter Topology

namespace Surpyval

/-- `σ(z)` for a piece failed in, and 1 for one run through. -/
noncomputable def Piece.soft (J : Piece) (z : ℝ) : ℝ := if J.gone then sigmaOf z else 1

/-- `T` and `T₁`, over the pieces with a start; and `∑ W m` over those of them that were failed in. -/
noncomputable def lateSum (rows : List Row) (b k : ℝ) : ℝ := sumP (pieces rows) fun J => if J.s ≠ 0 then J.W * J.E b * J.soft (k * J.E b) else 0
noncomputable def lateAges (rows : List Row) (b k : ℝ) : ℝ := sumP (pieces rows) fun J => if J.s ≠ 0 then J.W * J.E b * J.m b * J.soft (k * J.E b) else 0
noncomputable def goneAges (rows : List Row) (b : ℝ) : ℝ := sumP (pieces rows) fun J => if J.s ≠ 0 ∧ J.gone then J.W * J.m b else 0

open Classical in
/-- `f q` for a unit known to have failed by `q` in a window without an end (`U` of the page), and 0 for others. -/
noncomputable def Row.openPart (row : Row) (f : ℝ → ℝ) : ℝ := if row.r = ⊤ then onEnd f row.goneBy else 0

/-- `∑ n η(u e ^ (B q⁺))` over `U`. -/
noncomputable def openGone (rows : List Row) (B u : ℝ) : ℝ := sumRows rows fun row => row.openPart fun q => row.n * etaOf (u * exp (B * max (log q) 0))

section Rare

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
include h

lemma no_fifth (N0 : heldCount rows = 0) : ∀ row ∈ rows, ¬row.Fifth := by
  classical
  intro row hr f
  rw [(heldCount_eq h).1] at N0
  have : 0 < sumRows rows fun row => if row.Fifth then row.n else 0 := sumRows_pos (fun row hr => by
    split_ifs
    · exact (Row.parts (h row hr)).1.le
    · exact le_rfl) ⟨row, hr, by rw [ite_eq_left f]; exact (Row.parts (h row hr)).1⟩
  exact this.ne' N0

/-- What the pieces from the start add, row by row. -/
lemma start_row {b k y : ℝ} (hb : 0 < b) (hk : 0 < k) (N0 : heldCount rows = 0) (live : ∀ J ∈ pieces rows, J.s = 0 → J.gone) (hy : ∀ J ∈ pieces rows, J.s = 0 → log J.e ≤ y) {row : Row} (hr : row ∈ rows) :
    (row.openPart fun q => row.n * etaOf (k * hazSize 0 q b)) ≤ (sumP (rowPieces row) fun J => if J.s = 0 then J.W * etaOf (k * J.E b) else 0) ∧
    (sumP (rowPieces row) fun J => if J.s = 0 then J.W * etaOf (k * J.E b) * log J.e else 0) ≤ y * sumP (rowPieces row) fun J => if J.s = 0 then J.W * etaOf (k * J.E b) else 0 := by
  have nof := no_fifth h N0 row hr
  have mem : ∀ J ∈ rowPieces row, J ∈ pieces rows := fun J hJ => List.mem_flatMap.mpr ⟨row, hr, hJ⟩
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts (h row hr)
  rw [sumP_row, sumP_row]
  by_cases l0 : row.l = 0
  · -- watched from the start, and not seen to run
    have p0 : row.aliveAt = 0 := by
      by_contra hc
      have lt : row.l < row.aliveAt := lt_of_le_of_ne hls (by rw [l0]; exact Ne.symm hc)
      have : (⟨row.l, row.aliveAt, row.n, false⟩ : Piece) ∈ rowPieces row := List.mem_append_left _ (by rw [ite_eq_left lt]; exact List.mem_singleton.mpr rfl)
      exact absurd (live _ (mem _ this) l0) (by simp)
    have h1 : row.exact = 0 ∧ row.goneBy ≤ row.r := by
      rcases hkind with ⟨-, -, h3⟩ | h3
      · rw [l0, p0] at h3; exact absurd h3 (lt_irrefl _)
      · exact h3
    have ends : ∀ (q : ℝ) (W : ℝ), (⟨0, q, W, true⟩ : Piece) ∈ rowPieces row → log q ≤ y := fun q W hq => hy _ (mem _ hq) rfl
    have lst : rowPieces row = endPiece (fun q => ⟨0, q, row.n, true⟩) row.goneBy ++ endPiece (fun r => ⟨0, r, -row.n, true⟩) row.r := by
      unfold rowPieces; rw [ite_eq_right (by rw [l0, p0]; exact lt_irrefl _), l0, p0]; rfl
    rw [lst] at ends
    simp only [Row.openPart, l0, p0, lt_irrefl, ite_false, ite_true, zero_add, Piece.E]
    rw [p0] at hstop
    rw [l0] at hlr
    have h2 := h1.2
    generalize row.goneBy = q at *
    generalize row.r = r at *
    induction q with
    | top => rw [top_le_iff.mp h2]; simp only [ite_true, onEnd, add_zero, mul_zero]; exact ⟨le_rfl, le_rfl⟩
    | coe q =>
      have q0 := WithTop.coe_lt_coe.mp hstop
      have zq := mul_pos hk (hazSize_pos le_rfl q0 hb)
      have eq := ends q row.n (List.mem_append_left _ (List.mem_singleton.mpr rfl))
      induction r with
      | top =>
        simp only [ite_true, onEnd, add_zero]
        exact ⟨le_rfl, by have := mul_le_mul_of_nonneg_left eq (mul_pos hn (etaOf_pos zq)).le; linarith⟩
      | coe r =>
        have qr := WithTop.coe_le_coe.mp h2
        have er := ends r (-row.n) (List.mem_append_right _ (List.mem_singleton.mpr rfl))
        have a : etaOf (k * hazSize 0 r b) ≤ etaOf (k * hazSize 0 q b) := by
          refine etaOf_anti zq (mul_le_mul_of_nonneg_left ?_ hk.le)
          unfold hazSize
          exact div_le_div_of_nonneg_right (sub_le_sub_right (rpow_le_rpow q0.le qr hb.le) _) hb.le
        have g := etaOf_pos (mul_pos hk (hazSize_pos le_rfl (q0.trans_le qr) hb))
        have lg := log_le_log q0 qr
        rw [ite_eq_right WithTop.coe_ne_top]
        simp only [onEnd]
        refine ⟨by nlinarith, ?_⟩
        nlinarith [mul_nonneg hn.le (mul_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr eq)), mul_nonneg hn.le (mul_nonneg g.le (sub_nonneg.mpr lg)), mul_nonneg hn.le (mul_nonneg g.le (sub_nonneg.mpr er))]
  · have p0 : row.aliveAt ≠ 0 := ((lt_of_le_of_ne hl (Ne.symm l0)).trans_le hls).ne'
    have zero : (row.openPart fun q => row.n * etaOf (k * hazSize 0 q b)) = 0 := by
      unfold Row.openPart
      split_ifs with c
      · by_cases g : row.goneBy = ⊤
        · rw [g]; rfl
        · exact absurd ⟨Or.inr g, lt_of_le_of_ne (hl.trans hls) (Ne.symm p0), fun k => k.2 c⟩ nof
      · rfl
    rw [zero]
    have e0 : ∀ q : WithTop ℝ, onEnd (fun _ => (0:ℝ)) q = 0 := fun q => by induction q <;> rfl
    simp only [l0, p0, ite_false, ite_self, e0]; simp

/-- Where the slope in `log k` is 0, the pieces from the start add `k T` to it. -/
lemma start_total {b k : ℝ} (b0 : 0 < b) (hk : 0 < k) (live : ∀ J ∈ pieces rows, J.s = 0 → J.gone) (N0 : heldCount rows = 0) (f : rateSum rows b k = 0) :
    (sumP (pieces rows) fun J => if J.s = 0 then J.W * etaOf (k * J.E b) else 0) = k * lateSum rows b k := by
  have f0 : (sumP (pieces rows) fun J => J.W * J.psi (k * J.E b)) + exactly rows = 0 := by rw [← rate_pieces h]; exact f
  unfold heldCount at N0
  unfold lateSum
  have : (sumP (pieces rows) fun J => J.W * J.psi (k * J.E b)) = (sumP (pieces rows) fun J => if J.s = 0 then J.W * etaOf (k * J.E b) else 0) + (sumP (pieces rows) fun J => if J.s ≠ 0 ∧ J.gone then J.W else 0) -
      k * sumP (pieces rows) fun J => if J.s ≠ 0 then J.W * J.E b * J.soft (k * J.E b) else 0 := by
    rw [← sumP_scaled, ← sumP_add, ← sumP_sub]
    refine sumP_congr fun J hJ => ?_
    by_cases s : J.s = 0
    · have g := live J hJ s
      simp only [s, g, Piece.psi, ne_eq, not_true_eq_false, false_and, ite_true, ite_false]; ring
    · cases g : J.gone
      · simp only [s, g, Piece.psi, Piece.soft, ne_eq, not_false_eq_true, ite_true, Bool.false_eq_true, and_false, ite_false]; ring
      · simp only [s, g, Piece.psi, Piece.soft, ne_eq, not_false_eq_true, ite_true, and_self, ite_false]
        rw [eta_sigma_eq (mul_pos hk (J.E_pos (pieces_fine h J hJ) b0))]; ring
  linarith

omit h in
/-- `S`, where no piece from the start is run through. -/
lemma held_split {b u : ℝ} (live : ∀ J ∈ pieces rows, J.s = 0 → J.gone) :
    heldSum rows b u = goneAges rows b - u * (lateSum rows b (u * b) + b * lateAges rows b (u * b)) + (sumP (pieces rows) fun J => if J.s = 0 then J.W * etaOf (u * b * J.E b) * log J.e else 0) + exactAges rows := by
  unfold heldSum goneAges lateSum lateAges
  rw [mul_add, ← mul_assoc u b, ← sumP_scaled, ← sumP_scaled, ← sumP_add, ← sumP_sub, ← sumP_add]
  refine congrArg (· + exactAges rows) (sumP_congr fun J hJ => ?_)
  by_cases s : J.s = 0
  · have g := live J hJ s
    rw [ite_eq_right (not_not.mpr s), ite_eq_left g, ite_eq_right (fun c => c.1 s), ite_eq_right (not_not.mpr s), ite_eq_right (not_not.mpr s), ite_eq_left s]; ring
  · rw [ite_eq_left s, ite_eq_left s, ite_eq_left s, ite_eq_right s]
    unfold Piece.soft
    generalize sigmaOf (u * b * J.E b) = σ
    generalize J.E b = E
    generalize J.m b = m
    cases g : J.gone
    · rw [ite_eq_right Bool.false_ne_true, ite_eq_right Bool.false_ne_true, ite_eq_right (fun c => Bool.false_ne_true c.2)]; ring
    · rw [ite_eq_left rfl, ite_eq_left rfl, ite_eq_left ⟨s, rfl⟩]; ring

/-- With a smaller `u` than `u₀` the units in `U` add more than the page's sum. -/
lemma open_least {B b u u₀ : ℝ} (b0 : 0 < b) (hb : b ≤ B) (u0 : 0 < u) (hu : u ≤ u₀) :
    openGone rows B u₀ ≤ sumRows rows fun row => row.openPart fun q => row.n * etaOf (u * b * hazSize 0 q b) := by
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hls, hstop, -, -⟩ := Row.parts (h row hr)
  unfold Row.openPart
  split_ifs
  · generalize row.goneBy = q at *
    induction q with
    | top => simp only [onEnd, le_refl]
    | coe q =>
      have q0 : 0 < q := (hl.trans hls).trans_lt (WithTop.coe_lt_coe.mp hstop)
      simp only [onEnd]
      refine mul_le_mul_of_nonneg_left (etaOf_anti (mul_pos (mul_pos u0 b0) (hazSize_pos le_rfl q0 b0)) ?_) hn.le
      have : u * b * hazSize 0 q b = u * exp (b * log q) := by
        unfold hazSize; rw [zero_rpow b0.ne', rpow_def_of_pos q0, mul_comm (log q)]; have := b0.ne'; field_simp; ring
      rw [this]
      refine mul_le_mul hu (exp_le_exp.mpr ?_) (exp_pos _).le (u0.le.trans hu)
      exact (mul_le_mul_of_nonneg_left (le_max_left _ _) b0.le).trans (mul_le_mul_of_nonneg_right hb (le_max_right _ _))
  · exact le_rfl

variable (hs : ∃ row ∈ rows, row.Says)
include hs

/-- **Theorem 5 (d).** No piece from the start is run through, and `N = 0`. For all `b ≤ B` and `0 < k ≤ κ`: `T > 0`, the slope in `log k` is below 0 at `κ`, `∑ n η(u₀ e ^ (B q⁺)) > u₀ B T` over the units known to have failed in a window without an end, `R = T (1 - b y⁺) + b T₁ > 0`, and `∑ W m + A < u₀ R`. Here `y⁺` is at least 0 and at least every end of a piece from the start. Then no `b ≤ B` is a level point. -/
theorem no_level_small_rare {B κ u₀ y : ℝ} (live : ∀ J ∈ pieces rows, J.s = 0 → J.gone) (N0 : heldCount rows = 0) (hκ : 0 < κ) (T0 : ∀ b ∈ Ioc 0 B, ∀ k ∈ Ioc 0 κ, 0 < lateSum rows b k)
    (down : ∀ b ∈ Ioc 0 B, rateSum rows b κ < 0) (hu : 0 < u₀) (many : ∀ b ∈ Ioc 0 B, ∀ k ∈ Ioc 0 κ, u₀ * B * lateSum rows b k < openGone rows B u₀)
    (hy0 : 0 ≤ y) (hy : ∀ J ∈ pieces rows, J.s = 0 → log J.e ≤ y) (R0 : ∀ b ∈ Ioc 0 B, ∀ k ∈ Ioc 0 κ, 0 < lateSum rows b k * (1 - b * y) + b * lateAges rows b k)
    (last : ∀ b ∈ Ioc 0 B, ∀ k ∈ Ioc 0 κ, goneAges rows b + exactAges rows < u₀ * (lateSum rows b k * (1 - b * y) + b * lateAges rows b k)) : ∀ b ∈ Ioc 0 B, ¬LevelAt rows b := by
  rintro b hb ⟨k, hk, f⟩
  have b0 := hb.1
  have kκ : k ∈ Ioc 0 κ := by
    refine ⟨hk, ?_⟩
    by_contra hc
    have e : rateSum rows b (exp (log k)) = 0 := by rw [exp_log hk]; exact f.1
    have := (best_rate h hs b0 e).2.1 (log κ) (log_lt_log hκ (not_le.mp hc))
    rw [exp_log hκ] at this
    exact lt_asymm this (down b hb)
  obtain ⟨u, rfl⟩ : ∃ u, k = u * b := ⟨k / b, by rw [div_mul_cancel₀ _ b0.ne']⟩
  have u0 : 0 < u := pos_of_mul_pos_left hk b0.le
  have start := start_total h b0 hk live N0 f.1
  have least : (sumRows rows fun row => row.openPart fun q => row.n * etaOf (u * b * hazSize 0 q b)) ≤ u * b * lateSum rows b (u * b) := by
    rw [← start, sumP_pieces]; exact sumRows_le fun row hr => (start_row h b0 hk N0 live hy hr).1
  have most : (sumP (pieces rows) fun J => if J.s = 0 then J.W * etaOf (u * b * J.E b) * log J.e else 0) ≤ y * (u * b * lateSum rows b (u * b)) := by
    rw [← start, sumP_pieces, sumP_pieces, ← sumRows_scaled]; exact sumRows_le fun row hr => (start_row h b0 hk N0 live hy hr).2
  have g0 : heldSum rows b u = 0 := by
    have := slope_held h b0 u0
    rw [N0, zero_div, zero_add, show lineSum rows (1 / b) b (u * b) = 0 from f.2 _] at this
    exact this.symm
  rw [held_split live] at g0
  have Tpos := T0 b hb _ kκ
  have a := last b hb _ kκ
  have r := R0 b hb _ kκ
  have ma := many b hb _ kκ
  generalize lateSum rows b (u * b) = T at *
  generalize lateAges rows b (u * b) = T1 at *
  -- so `u` is above `u₀`
  have big : u₀ < u := by
    by_contra hc
    have hc := not_lt.mp hc
    have := (open_least h b0 hb.2 u0 hc).trans least
    have : u * b * T ≤ u₀ * B * T := mul_le_mul_of_nonneg_right (mul_le_mul hc hb.2 b0.le hu.le) Tpos.le
    linarith
  have : u₀ * (T * (1 - b * y) + b * T1) < u * (T * (1 - b * y) + b * T1) := mul_lt_mul_of_pos_right big r
  have i : u * (T * (1 - b * y) + b * T1) = u * (T + b * T1) - y * (u * b * T) := by ring
  linarith

end Rare

end Surpyval

#print axioms Surpyval.no_level_small_rare
