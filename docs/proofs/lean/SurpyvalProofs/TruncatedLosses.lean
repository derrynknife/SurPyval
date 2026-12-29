import SurpyvalProofs.TruncatedRates
import SurpyvalProofs.TruncatedOneTime

/-!
# What rows lose and gain far out

For Theorem 5 of `docs/proofs/truncated.rst` and the proofs that nothing ends higher than a limit. With `c` a
time between a row and the top of the law, a row that ends inside its window before `c` loses at least half of
the log of `F` between the two (`loses_left`), and one that starts inside after `c` the mirror image
(`loses_right`). A failure at a known time gains at most the log of `a` (`gain`), but at the end of its own
window, before the top, where it gains the log of `a` times the rate there.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLosses

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedOneTime

variable {L : Law}

/-- The log of `F` between two times. -/
noncomputable def drop (L : Law) (a b q c : ℝ) : ℝ := log (L.F (a * c + b)) - log (L.F (a * q + b))

/-- `drop` is at least the rate at the upper end times the distance. -/
lemma drop_ge (h : Tame L) {a b q c : ℝ} (ha : 0 < a) (hqc : q ≤ c) : rev L (a * c + b) * (a * (c - q)) ≤ drop L a b q c := by
  have := h.logF_falls (show a * q + b ≤ a * c + b by nlinarith)
  rwa [show a * c + b - (a * q + b) = a * (c - q) by ring] at this

/-- **A row that ends inside at `q`**, before `c`, with the top of the law at or after `c`. -/
lemma loses_left (h : Tame L) : ∃ K, 1 ≤ K ∧ ∀ (row : LineRow) (a b q c : ℝ), 0 < row.n → row.l ≤ row.starts → row.starts ≤ row.stops →
    (∀ p s, row.seen = .within p s → p < s) → row.stops = q → 0 < a → q < c → (c : EReal) ≤ row.r → a * c + b ≤ 0 →
    L.add a b row ≤ row.n * (-(drop L a b q c / 2) + log (K * (1 + 1 / (c - q) + a))) := by
  obtain ⟨K, hK, hk⟩ := h.left
  refine ⟨max 1 K, le_max_left _ _, fun row a b q c hn h1 h2 h3 h4 ha hqc hcr hc => ?_⟩
  have hD : 0 < c - q := sub_pos.mpr hqc
  have hz : a * q + b < a * c + b := by nlinarith
  have pq := L.F_pos (a * q + b)
  have pc := L.F_pos (a * c + b)
  have hd0 : 0 ≤ drop L a b q c := (mul_nonneg (rev_pos _).le (by positivity)).trans (drop_ge h ha hqc.le)
  have hr : 1 ≤ 1 + 1 / (c - q) + a := by have : 0 < 1 / (c - q) := by positivity
                                          linarith
  have m := L.upTo_strictMono ha b
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | within p s =>
    obtain rfl : s = q := h4
    have hps : p < (q : EReal) := h3 p q rfl
    have h1 : l ≤ p := h1
    have hqr : (q : EReal) < r := (EReal.coe_lt_coe_iff.mpr hqc).trans_le hcr
    have e1 : L.chance a b p q ≤ L.upTo a b q - L.upTo a b l := by have := m.monotone h1; unfold Law.chance; linarith
    have hlq := h1.trans_lt hps
    have w := L.chance_pos ha b (hlq.trans hqr)
    -- the share is at most `F q / F c`
    have e2 : L.chance a b p q / L.chance a b l r ≤ L.F (a * q + b) / L.F (a * c + b) := by
      have e3 : L.chance a b l c ≤ L.chance a b l r := L.chance_mono ha b le_rfl hcr
      have w' := L.chance_pos ha b (hlq.trans (EReal.coe_lt_coe_iff.mpr hqc))
      calc L.chance a b p q / L.chance a b l r ≤ (L.upTo a b q - L.upTo a b l) / L.chance a b l c := by
            have := (L.chance_pos ha b hps).le
            gcongr
            linarith
        _ ≤ _ := sub_div_sub_le (L.upTo_nonneg _ _ _) (m (EReal.coe_lt_coe_iff.mpr hqc)).le (m (hlq.trans (EReal.coe_lt_coe_iff.mpr hqc)))
    have e4 := log_le_log (div_pos (L.chance_pos ha b hps) w) e2
    rw [log_div (L.chance_pos ha b hps).ne' w.ne', log_div pq.ne' pc.ne'] at e4
    have e5 : 0 ≤ log (max 1 K * (1 + 1 / (c - q) + a)) := log_nonneg (one_le_mul_of_one_le_of_one_le (le_max_left _ _) hr)
    simp only [Law.seen]
    unfold drop at hd0 ⊢
    linarith
  | «at» y =>
    obtain rfl : y = q := EReal.coe_eq_coe_iff.mp h4
    have h1 : l ≤ (y : EReal) := h1
    have w0 : 0 < L.F (a * c + b) - L.F (a * y + b) := sub_pos.mpr (L.mono hz)
    have w1 : L.F (a * c + b) - L.F (a * y + b) ≤ L.chance a b l r := L.chance_mono ha b h1 hcr
    have w := w0.trans_le w1
    set d := drop L a b y c with hd
    have hF : L.F (a * c + b) = exp d * L.F (a * y + b) := by
      rw [hd, drop, exp_sub, exp_log pc, exp_log pq]; field_simp
    -- `rev` at `y` against the drop
    have r1 := hk _ _ hz.le hc
    have r2 : rev L (a * c + b) * (a * (c - y)) ≤ d := drop_ge h ha hqc.le
    have r3 : a * rev L (a * c + b) ≤ d * (1 / (c - y)) := by rw [mul_one_div, le_div_iff₀ hD]; nlinarith
    have r4 : a * rev L (a * y + b) ≤ K * (d * (1 / (c - y) + a)) := by
      calc a * rev L (a * y + b) ≤ a * (K * (rev L (a * c + b) + d)) := mul_le_mul_of_nonneg_left r1 ha.le
        _ = K * (a * rev L (a * c + b) + d * a) := by ring
        _ ≤ K * (d * (1 / (c - y)) + d * a) := by gcongr
        _ = _ := by ring
    -- `exp d - 1` is at least `d exp (d / 2)`
    have r5 : d * exp (d / 2) ≤ exp d - 1 := by
      have := self_le_sinh_iff.mpr (show 0 ≤ d / 2 by linarith)
      rw [sinh_eq] at this
      have e6 : exp d = exp (d / 2) * exp (d / 2) := by rw [← exp_add]; ring_nf
      have e7 : exp (-(d / 2)) * exp (d / 2) = 1 := by rw [← exp_add]; simp
      have := mul_le_mul_of_nonneg_right this (exp_pos (d / 2)).le
      nlinarith
    have key : L.dens a b y ≤ max 1 K * (1 + 1 / (c - y) + a) * exp (-(d / 2)) * L.chance a b l r := by
      have e8 : L.dens a b y = a * rev L (a * y + b) * L.F (a * y + b) := by unfold Law.dens rev; field_simp
      have e9 : exp (-(d / 2)) * (d * exp (d / 2)) = d := by rw [mul_left_comm, ← exp_add]; simp
      have e10 : 0 < 1 / (c - y) := by positivity
      calc L.dens a b y ≤ K * (d * (1 / (c - y) + a)) * L.F (a * y + b) := by rw [e8]; gcongr
        _ ≤ max 1 K * (d * (1 + 1 / (c - y) + a)) * L.F (a * y + b) := by
          gcongr
          · exact le_max_right _ _
          · linarith
        _ = max 1 K * (1 + 1 / (c - y) + a) * (exp (-(d / 2)) * (d * exp (d / 2))) * L.F (a * y + b) := by rw [e9]; ring
        _ ≤ max 1 K * (1 + 1 / (c - y) + a) * (exp (-(d / 2)) * (exp d - 1)) * L.F (a * y + b) := by gcongr
        _ = max 1 K * (1 + 1 / (c - y) + a) * exp (-(d / 2)) * (L.F (a * c + b) - L.F (a * y + b)) := by rw [hF]; ring
        _ ≤ _ := by gcongr
    have k0 : 0 < max 1 K * (1 + 1 / (c - y) + a) := mul_pos (lt_max_of_lt_left one_pos) (by linarith)
    have k1 := log_le_log (L.dens_pos ha b y) key
    rw [log_mul (by positivity) w.ne', log_mul k0.ne' (exp_pos _).ne', log_exp] at k1
    simp only [Law.seen]
    linarith

/-! ## The mirror image -/

lemma upTo_flip (a b : ℝ) (e : EReal) : L.flip.upTo a (-b) (-e) = 1 - L.upTo a b e := by
  induction e with
  | bot => simp
  | top => simp
  | coe x =>
    rw [← EReal.coe_neg, Law.upTo_coe, Law.upTo_coe]
    simp only [Law.flip]; congr 2; ring

lemma chance_flipped (a b : ℝ) (p q : EReal) : L.flip.chance a (-b) (-q) (-p) = L.chance a b p q := by
  unfold Law.chance; rw [upTo_flip, upTo_flip]; ring

lemma add_flip (a b : ℝ) (row : LineRow) : L.flip.add a (-b) row.flip = L.add a b row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    simp only [Law.add, LineRow.flip, chance_flipped]
    simp only [Law.seen, Law.dens, Law.flip]
    rw [show -(a * -y + -b) = a * y + b by ring]
  | within p q => simp only [Law.add, LineRow.flip, chance_flipped, Law.seen]

/-- The log of the chance to live on between two times. -/
noncomputable def rise (L : Law) (a b c p : ℝ) : ℝ := log (1 - L.F (a * c + b)) - log (1 - L.F (a * p + b))

lemma drop_flip (a b c p : ℝ) : drop L.flip a (-b) (-p) (-c) = rise L a b c p := by
  simp only [drop, rise, Law.flip]
  rw [show -(a * -c + -b) = a * c + b by ring, show -(a * -p + -b) = a * p + b by ring]

lemma rise_ge (h : Tame L) {a b c p : ℝ} (ha : 0 < a) (hcp : c ≤ p) : haz L (a * c + b) * (a * (p - c)) ≤ rise L a b c p := by
  have := drop_ge h.flip (b := -b) ha (neg_le_neg hcp)
  rwa [drop_flip, rev_flip, show -(a * -c + -b) = a * c + b by ring, show -c - -p = p - c by ring] at this

/-- **A row that starts inside at `p`**, after `c`, with the top of the law at or before `c`. -/
lemma loses_right (h : Tame L) : ∃ K, 1 ≤ K ∧ ∀ (row : LineRow) (a b p c : ℝ), 0 < row.n → row.stops ≤ row.r → row.starts ≤ row.stops →
    (∀ p s, row.seen = .within p s → p < s) → row.starts = p → 0 < a → c < p → row.l ≤ (c : EReal) → 0 ≤ a * c + b →
    L.add a b row ≤ row.n * (-(rise L a b c p / 2) + log (K * (1 + 1 / (p - c) + a))) := by
  obtain ⟨K, hK, hk⟩ := loses_left h.flip
  refine ⟨K, hK, fun row a b p c hn h1 h2 h3 h4 ha hcp hcl hc => ?_⟩
  have e1 : row.flip.starts = -row.stops := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> simp [LineRow.flip, LineRow.starts, LineRow.stops]
  have e2 : row.flip.stops = -row.starts := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> simp [LineRow.flip, LineRow.starts, LineRow.stops]
  have := hk row.flip a (-b) (-p) (-c) hn (by rw [e1]; exact EReal.neg_le_neg_iff.mpr h1) (by rw [e1, e2]; exact EReal.neg_le_neg_iff.mpr h2)
    (fun u v e => by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y => simp [LineRow.flip] at e
      | within p' s =>
        simp only [LineRow.flip, LineSeen.within.injEq] at e
        rw [← e.1, ← e.2]; exact EReal.neg_lt_neg_iff.mpr (h3 p' s rfl))
    (by rw [e2, h4, EReal.coe_neg]) ha (neg_lt_neg hcp) (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr hcl) (by linarith)
  rw [add_flip, drop_flip, show -c - -p = p - c by ring] at this
  exact this

/-! ## What a failure at a known time gains -/

/-- A stretch of `delta` beside the failure is in its window, and on both sides if the window goes on after it. -/
def Room (row : LineRow) (delta : ℝ) : Prop :=
  0 < delta ∧ ∀ y, row.seen = .at y → row.l ≤ ((y - delta : ℝ) : EReal) ∧ ((y : EReal) < row.r → ((y + delta : ℝ) : EReal) ≤ row.r)

lemma exists_room {row : LineRow} (h : row.Legal) : ∃ delta, Room row delta := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | within p q => exact ⟨1, one_pos, fun y e => by simp at e⟩
  | «at» y =>
    obtain ⟨-, h1, h2⟩ := h
    obtain ⟨u, hu, hu'⟩ : ∃ u, 0 < u ∧ l ≤ ((y - u : ℝ) : EReal) := by
      obtain ⟨x, hx, hxy⟩ := EReal.lt_iff_exists_real_btwn.mp h1
      exact ⟨y - x, sub_pos.mpr (EReal.coe_lt_coe_iff.mp hxy), by rw [sub_sub_cancel]; exact hx.le⟩
    obtain ⟨v, hv, hv'⟩ : ∃ v, 0 < v ∧ ((y : EReal) < r → ((y + v : ℝ) : EReal) ≤ r) := by
      by_cases hr : (y : EReal) < r
      · obtain ⟨x, hx, hxy⟩ := EReal.lt_iff_exists_real_btwn.mp hr
        exact ⟨x - y, sub_pos.mpr (EReal.coe_lt_coe_iff.mp hx), fun _ => by rw [add_sub_cancel]; exact hxy.le⟩
      · exact ⟨1, one_pos, fun h => absurd h hr⟩
    refine ⟨min u v, lt_min hu hv, fun y' e => ?_⟩
    obtain rfl : y = y' := by simpa using e
    exact ⟨hu'.trans (EReal.coe_le_coe_iff.mpr (by linarith [min_le_left u v])),
      fun hr => (EReal.coe_le_coe_iff.mpr (by linarith [min_le_right u v])).trans (hv' hr)⟩

/-- **What a row can gain.** `G` bounds `a` times the rate for a failure at the end of its own window and before the top. -/
lemma gain (h : Tame L) {delta : ℝ} (hd : 0 < delta) : ∃ C, 1 ≤ C ∧ ∀ (row : LineRow) (a b G : ℝ), row.Legal → Room row delta → 0 < a → 0 ≤ G →
    (∀ y, row.seen = .at y → (y : EReal) = row.r → a * y + b < 0 → a * rev L (a * y + b) ≤ G) →
    L.add a b row ≤ row.n * log (C * (1 + a + G)) := by
  obtain ⟨k, hk, hk1⟩ := h.beside
  obtain ⟨k', hk', hk2⟩ := h.flip.beside
  refine ⟨1 + (1 + 1 / delta) * (1 / k + 1 / k' + 1), ?_, fun row a b G hl hroom ha hG hown => ?_⟩
  · have : 0 < (1 + 1 / delta) * (1 / k + 1 / k' + 1) := by positivity
    linarith
  set C := 1 + (1 + 1 / delta) * (1 / k + 1 / k' + 1) with hC
  have hC1 : 1 ≤ C := by have : 0 < (1 + 1 / delta) * (1 / k + 1 / k' + 1) := by positivity
                         linarith
  have big : ∀ x, 0 < x → x ≤ 1 / k + 1 / k' + 1 → x * (1 / delta + a) ≤ C * (1 + a + G) := fun x hx hx' => by
    have p1 : 0 < 1 / delta := by positivity
    calc x * (1 / delta + a) ≤ (1 / k + 1 / k' + 1) * ((1 + 1 / delta) * (1 + a + G)) := by
          gcongr; nlinarith [mul_nonneg p1.le ha.le, mul_nonneg p1.le hG]
      _ ≤ _ := by rw [hC]; nlinarith
  have q1 : 0 < 1 / k := by positivity
  have q2 : 0 < 1 / k' := by positivity
  refine mul_le_mul_of_nonneg_left ?_ hl.1.le
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | within p q =>
    obtain ⟨-, h1, h2, h3⟩ := hl
    have := log_le_log (L.chance_pos ha b h2) (L.chance_mono ha b h1 h3)
    have : 0 ≤ log (C * (1 + a + G)) := log_nonneg (one_le_mul_of_one_le_of_one_le hC1 (by linarith))
    simp only [Law.seen]; linarith
  | «at» y =>
    obtain ⟨-, h1, h2⟩ := hl
    obtain ⟨g1, g2⟩ := hroom.2 y rfl
    have w := L.chance_pos ha b (h1.trans_le h2)
    suffices key : L.dens a b y ≤ C * (1 + a + G) * L.chance a b l r by
      have := log_le_log (L.dens_pos ha b y) key
      rw [log_mul (by positivity) w.ne'] at this
      simp only [Law.seen]; linarith
    have pf := L.pos (a * y + b)
    -- the part of a stretch of `a delta` that is not above `1`
    have ht0 : 0 < a * delta / (1 + a * delta) := by positivity
    have ht1 : a * delta / (1 + a * delta) ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
    have ht2 : a * delta / (1 + a * delta) ≤ a * delta := div_le_self (by positivity) (by nlinarith [mul_pos ha hd])
    set t := a * delta / (1 + a * delta) with ht
    have a_eq : a = (1 / delta + a) * t := by rw [ht]; field_simp
    rcases le_or_gt 0 (a * y + b) with hz | hz
    · -- after the top: the stretch before it
      have e1 := hk1 _ t hz ht0.le ht1
      have e2 : L.F (a * y + b) - L.F (a * y + b - t) ≤ L.chance a b l r := by
        have : L.upTo a b ((y - delta : ℝ) : EReal) ≤ L.F (a * y + b - t) := by
          rw [Law.upTo_coe]; exact L.mono.monotone (by nlinarith)
        have h5 := (L.upTo_strictMono ha b).monotone g1
        have h6 := (L.upTo_strictMono ha b).monotone h2
        rw [Law.upTo_coe] at h6
        unfold Law.chance; linarith
      calc L.dens a b y = (1 / k) * (1 / delta + a) * (k * L.f (a * y + b) * t) := by
            unfold Law.dens; nth_rewrite 1 [a_eq]; field_simp
        _ ≤ (1 / k) * (1 / delta + a) * L.chance a b l r := by gcongr; exact e1.trans e2
        _ ≤ _ := mul_le_mul_of_nonneg_right (big _ q1 (by linarith)) w.le
    · by_cases hr : (y : EReal) < r
      · -- before the top and inside: the stretch after it
        have e1 := hk2 (-(a * y + b)) t (by linarith) ht0.le ht1
        simp only [Law.flip, neg_neg] at e1
        have e2 : L.F (a * y + b + t) - L.F (a * y + b) ≤ L.chance a b l r := by
          have h5 : L.F (a * y + b + t) ≤ L.upTo a b ((y + delta : ℝ) : EReal) := by
            rw [Law.upTo_coe]; exact L.mono.monotone (by nlinarith)
          have h6 := (L.upTo_strictMono ha b).monotone (g2 hr)
          have h7 := (L.upTo_strictMono ha b).monotone h1.le
          rw [Law.upTo_coe] at h7
          unfold Law.chance; linarith
        have e3 : k' * L.f (a * y + b) * t ≤ L.F (a * y + b + t) - L.F (a * y + b) := by
          rw [show -(-(a * y + b) - t) = a * y + b + t by ring] at e1; linarith
        calc L.dens a b y = (1 / k') * (1 / delta + a) * (k' * L.f (a * y + b) * t) := by
              unfold Law.dens; nth_rewrite 1 [a_eq]; field_simp
          _ ≤ (1 / k') * (1 / delta + a) * L.chance a b l r := by gcongr; exact e3.trans e2
          _ ≤ _ := mul_le_mul_of_nonneg_right (big _ q2 (by linarith)) w.le
      · -- at the end of its window
        have hyr : (y : EReal) = r := le_antisymm h2 (not_lt.mp hr)
        have hg := hown y rfl hyr hz
        have pF := L.F_pos (a * y + b)
        set x := rev L (a * y + b) * (a * delta) with hx
        have hx0 : 0 < x := mul_pos (rev_pos _) (by positivity)
        -- what is before the stretch is at most `1 / (1 + x)` of what is before the failure
        have f1 : L.F (a * (y - delta) + b) * (1 + x) ≤ L.F (a * y + b) := by
          have := drop_ge h (b := b) ha (show y - delta ≤ y by linarith)
          rw [sub_sub_cancel, ← hx] at this
          have f2 := exp_le_exp.mpr this
          rw [drop, exp_sub, exp_log pF, exp_log (L.F_pos _), le_div_iff₀ (L.F_pos _)] at f2
          have f3 := add_one_le_exp x
          have := L.F_pos (a * (y - delta) + b)
          nlinarith
        have e2 : L.F (a * y + b) - L.F (a * (y - delta) + b) ≤ L.chance a b l r := by
          have h5 := (L.upTo_strictMono ha b).monotone g1
          rw [Law.upTo_coe] at h5
          rw [Law.chance, ← hyr, Law.upTo_coe]; linarith
        have e3 : L.dens a b y ≤ (1 / delta + G) * (L.F (a * y + b) - L.F (a * (y - delta) + b)) := by
          have e8 : L.dens a b y = a * rev L (a * y + b) * L.F (a * y + b) := by unfold Law.dens rev; field_simp
          have e9 : a * rev L (a * y + b) = x / delta := by rw [hx]; field_simp
          have e10 : x / (1 + x) * L.F (a * y + b) ≤ L.F (a * y + b) - L.F (a * (y - delta) + b) := by
            rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]; nlinarith
          calc L.dens a b y = (1 / delta + x / delta) * (x / (1 + x) * L.F (a * y + b)) := by rw [e8, e9]; field_simp
            _ ≤ (1 / delta + G) * (x / (1 + x) * L.F (a * y + b)) := by rw [← e9]; gcongr
            _ ≤ _ := by gcongr
        calc L.dens a b y ≤ (1 / delta + G) * (L.F (a * y + b) - L.F (a * (y - delta) + b)) := e3
          _ ≤ (1 / delta + G) * L.chance a b l r := by gcongr
          _ ≤ _ := by
            gcongr
            have p1 : 0 < 1 / delta := by positivity
            rw [hC]
            nlinarith [mul_pos p1 q1, mul_pos p1 q2, mul_nonneg p1.le ha.le, mul_nonneg p1.le hG, mul_nonneg q1.le ha.le, mul_nonneg q2.le ha.le, mul_nonneg q1.le hG, mul_nonneg q2.le hG,
              mul_nonneg (mul_pos p1 q1).le ha.le, mul_nonneg (mul_pos p1 q2).le ha.le, mul_nonneg (mul_pos p1 q1).le hG, mul_nonneg (mul_pos p1 q2).le hG]

end Surpyval.TruncatedLosses
