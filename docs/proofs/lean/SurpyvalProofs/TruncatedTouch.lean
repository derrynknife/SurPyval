import SurpyvalProofs.TruncatedBest

/-!
# Truncated data and a Weibull: ranges that only touch at one age

No failure has a known age, and the ranges have just one age `c` in common: some end there and others start there, inside their windows (each row with a window of
its own). If the windows of those that start there start no later and end no later than those of the ones that end there, no Weibull is above the number of the two
shares (`touch_bound`). There is no best answer (`none_if_touch`), but where every row fills one of the two sides of `c` in one window; then there are best answers
on a whole curve (`level_if_filled`).

This is Theorem 4 of `docs/proofs/truncated.rst`, for the Weibull; the package reads it in `_only_touch` and `_why_level`.
-/

open Real Set Filter Topology

namespace Surpyval.Truncated

variable {rows : List Row}

/-! ## Rows that only touch at one age -/

/-- What is known ends at `c`, sooner than the window. -/
def EndsAtAge (c : ℝ) (row : Row) : Prop := row.EndsInside ∧ row.stop = c

/-- What is known starts at `c`, later than the window. -/
def StartsAtAge (c : ℝ) (row : Row) : Prop := row.StartsInside ∧ row.aliveAt = c

/-- The row fills one of the two sides of `c` in the window from `l` to `r`. -/
def FillsSide (l c : ℝ) (r : WithTop ℝ) (row : Row) : Prop :=
  row.l = l ∧ row.r = r ∧ (row.aliveAt = l ∧ row.stop = c ∨ row.aliveAt = c ∧ row.stop = r)

/-- What a row that is no failure at a known age adds, from the chance of what is known. -/
lemma logLik_stop {row : Row} (h0 : row.exact = 0) (a b : ℝ) :
    row.logLik a b = row.n * (log (between a b row.aliveAt row.stop) - log (between a b row.l row.r)) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => simp [Row.exact] at h0
  | running x => rfl
  | failedBy x => rfl
  | failedBetween p q => rfl

lemma alive_lt_stop {row : Row} (h : row.Legal) (h0 : row.exact = 0) : (row.aliveAt : WithTop ℝ) < row.stop := by
  obtain ⟨-, -, -, hstop, -⟩ := Row.parts h
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => simp [Row.exact] at h0
  | running x => exact hstop
  | failedBy x => exact hstop
  | failedBetween p q => exact hstop

section Chances

variable {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
include ha hb

omit ha hb in
/-- A stretch is made of its two parts. -/
lemma between_add {p c : ℝ} (q : WithTop ℝ) : between a b p c + between a b c q = between a b p q := by
  induction q with
  | top => show surv a b p - surv a b c + surv a b c = surv a b p; ring
  | coe q => show surv a b p - surv a b c + (surv a b c - surv a b q) = surv a b p - surv a b q; ring

lemma between_start {p p' : ℝ} (hp : 0 ≤ p) (hpp : p ≤ p') (q : WithTop ℝ) :
    between a b p' q ≤ between a b p q ∧ (p < p' → between a b p' q < between a b p q) := by
  have key : p < p' → surv a b p' < surv a b p := fun hlt => surv_lt ha hb hp hlt
  have key' : surv a b p' ≤ surv a b p := by rcases hpp.eq_or_lt with e | e; exacts [e ▸ le_rfl, (key e).le]
  induction q with
  | top => exact ⟨key', key⟩
  | coe q => exact ⟨sub_le_sub_right key' _, fun hlt => sub_lt_sub_right (key hlt) _⟩

lemma between_stop {c : ℝ} (hc : 0 ≤ c) {q q' : WithTop ℝ} (hcq : (c : WithTop ℝ) ≤ q) (hqq : q ≤ q') :
    between a b c q ≤ between a b c q' ∧ (q < q' → between a b c q < between a b c q') := by
  rcases hqq.eq_or_lt with rfl | hlt
  · exact ⟨le_rfl, fun k => absurd k (lt_irrefl _)⟩
  lift q to ℝ using (hlt.trans_le le_top).ne
  have hcq := WithTop.coe_le_coe.mp hcq
  have : between a b c q < between a b c q' := by
    have h1 := between_pos (q := q') ha hb (hc.trans hcq) hlt
    rw [← between_add (p := c) (c := q) q']; linarith
  exact ⟨this.le, fun _ => this⟩

/-- **The step of Theorem 4.** A range that ends at `c`, in a window that starts no sooner and ends no sooner than that from `l` to `r`, has at most the share that
the stretch from `l` to `c` has there; and less if it or its window is another one. -/
lemma end_share {l c p : ℝ} {r : WithTop ℝ} {l' : ℝ} {r' : WithTop ℝ} (hl : 0 ≤ l) (hlc : l < c) (hcr : (c : WithTop ℝ) < r) (h1 : l ≤ l') (h2 : r ≤ r') (h3 : l' ≤ p) (h4 : p < c) :
    between a b p c * between a b l r ≤ between a b l c * between a b l' r' ∧
      ((l < p ∨ r < r') → between a b p c * between a b l r < between a b l c * between a b l' r') := by
  have hc : 0 ≤ c := hl.trans hlc.le
  have x1 := between_start ha hb hl (h1.trans h3) (c : WithTop ℝ)
  have x2 := between_start ha hb (hl.trans h1) h3 (c : WithTop ℝ)
  have x3 := between_stop ha hb hc hcr.le h2
  have x0 := between_pos (q := (c : WithTop ℝ)) ha hb hl (WithTop.coe_lt_coe.mpr hlc)
  have x5 := between_pos (q := r) ha hb hc hcr
  have x6 := between_pos (q := (c : WithTop ℝ)) ha hb (hl.trans (h1.trans h3)) (WithTop.coe_lt_coe.mpr h4)
  rw [← between_add (p := l) (c := c) r, ← between_add (p := l') (c := c) r']
  constructor
  · nlinarith [mul_le_mul x1.1 x3.1 x5.le x0.le, mul_le_mul_of_nonneg_left x2.1 x0.le]
  · rintro (k | k)
    · nlinarith [mul_lt_mul_of_pos_right (x1.2 k) x5, mul_le_mul_of_nonneg_left x3.1 x0.le, mul_le_mul_of_nonneg_left x2.1 x0.le]
    · nlinarith [mul_le_mul_of_nonneg_right x1.1 x5.le, mul_lt_mul_of_pos_left (x3.2 k) x0, mul_le_mul_of_nonneg_left x2.1 x0.le]

/-- The same on the other side of `c`. -/
lemma start_share {l c : ℝ} {q r : WithTop ℝ} {l' : ℝ} {r' : WithTop ℝ} (hl : 0 ≤ l') (hlc : l < c) (hlc' : l' < c) (hcr : (c : WithTop ℝ) < r) (h1 : l' ≤ l)
    (h2 : r' ≤ r) (h3 : q ≤ r') (h4 : (c : WithTop ℝ) < q) :
    between a b c q * between a b l r ≤ between a b c r * between a b l' r' ∧
      ((q < r ∨ l' < l) → between a b c q * between a b l r < between a b c r * between a b l' r') := by
  have hc : 0 ≤ c := hl.trans hlc'.le
  have x1 := between_stop ha hb hc h4.le (h3.trans h2)
  have x2 := between_stop ha hb hc h4.le h3
  have x3 := between_start ha hb hl h1 (c : WithTop ℝ)
  have x0 := between_pos (q := r) ha hb hc hcr
  have x5 := between_pos (q := (c : WithTop ℝ)) ha hb (hl.trans h1) (WithTop.coe_lt_coe.mpr hlc)
  have x6 := between_pos (q := q) ha hb hc h4
  rw [← between_add (p := l) (c := c) r, ← between_add (p := l') (c := c) r']
  constructor
  · nlinarith [mul_le_mul x1.1 x3.1 x5.le x0.le, mul_le_mul_of_nonneg_left x2.1 x0.le]
  · rintro (k | k)
    · nlinarith [mul_lt_mul_of_pos_right (x1.2 k) x5, mul_le_mul_of_nonneg_left x3.1 x0.le, mul_le_mul_of_nonneg_left x2.1 x0.le]
    · nlinarith [mul_le_mul_of_nonneg_right x1.1 x5.le, mul_lt_mul_of_pos_left (x3.2 k) x0, mul_le_mul_of_nonneg_left x2.1 x0.le]

end Chances

/-- the share of the first side of `c` in the window from `l` to `r` -/
noncomputable def shareTo (a b l c : ℝ) (r : WithTop ℝ) : ℝ := between a b l c / between a b l r

lemma share_facts {a b l c : ℝ} {r : WithTop ℝ} (ha : 0 < a) (hb : 0 < b) (hl : 0 ≤ l) (hlc : l < c) (hcr : (c : WithTop ℝ) < r) :
    0 < shareTo a b l c r ∧ shareTo a b l c r < 1 ∧ 1 - shareTo a b l c r = between a b c r / between a b l r := by
  have x0 := between_pos (q := (c : WithTop ℝ)) ha hb hl (WithTop.coe_lt_coe.mpr hlc)
  have x5 := between_pos (q := r) ha hb (hl.trans hlc.le) hcr
  have e := between_add (a := a) (b := b) (p := l) (c := c) r
  have x6 : 0 < between a b l r := by linarith
  unfold shareTo
  exact ⟨by positivity, (div_lt_one x6).mpr (by linarith), by field_simp; linarith⟩

section Touch

variable (h : ∀ row ∈ rows, row.Legal) {c l : ℝ} {r : WithTop ℝ}

/-- what a row adds is at most this -/
noncomputable def touchTerm (c l : ℝ) (r : WithTop ℝ) (a b : ℝ) (row : Row) : ℝ := by
  classical exact (if EndsAtAge c row then row.n else 0) * log (shareTo a b l c r) + (if StartsAtAge c row then row.n else 0) * log (1 - shareTo a b l c r)

include h

lemma touch_one_row (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hl : 0 ≤ l) (hlc : l < c) (hcr : (c : WithTop ℝ) < r)
    (h1 : ∀ row ∈ rows, EndsAtAge c row → l ≤ row.l ∧ r ≤ row.r) (h2 : ∀ row ∈ rows, StartsAtAge c row → row.l ≤ l ∧ row.r ≤ r)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : ∀ row ∈ rows, row.logLik a b ≤ touchTerm c l r a b row ∧
      (row.Says → ¬FillsSide l c r row → row.logLik a b < touchTerm c l r a b row) ∧ (FillsSide l c r row → row.logLik a b = touchTerm c l r a b row) := by
  classical
  intro row hr
  have h0 : row.exact = 0 := exact_zero fun x e => hx ⟨row, hr, x, e⟩
  obtain ⟨hn, hl0, hls, -, hlr, -⟩ := Row.parts (h row hr)
  have hap := alive_lt_stop (h row hr) h0
  have hends := ends_iff_lt (h row hr)
  have hstarts := starts_iff_lt (h row hr)
  obtain ⟨s1, s2, s3⟩ := share_facts ha hb hl hlc hcr
  have hc : 0 ≤ c := hl.trans hlc.le
  have w0 := between_pos (q := r) ha hb hl ((WithTop.coe_lt_coe.mpr hlc).trans hcr)
  have w1 := between_pos (q := row.r) ha hb hl0 hlr
  have w2 := between_pos (q := row.stop) ha hb (hl0.trans hls) hap
  have x0 := between_pos (q := (c : WithTop ℝ)) ha hb hl (WithTop.coe_lt_coe.mpr hlc)
  have x5 := between_pos (q := r) ha hb hc hcr
  unfold touchTerm
  rw [logLik_stop h0]
  -- not both
  have both : EndsAtAge c row → ¬StartsAtAge c row := fun k k' => by
    rw [k.2, k'.2] at hap; exact lt_irrefl _ hap
  by_cases k1 : EndsAtAge c row
  · have k2 := both k1
    obtain ⟨g1, g2⟩ := h1 row hr k1
    rw [ite_eq_left k1, ite_eq_right k2, zero_mul, add_zero, k1.2]
    rw [k1.2] at hap w2
    have hap := WithTop.coe_lt_coe.mp hap
    obtain ⟨m1, m2⟩ := end_share ha hb hl hlc hcr g1 g2 hls hap
    unfold shareTo
    rw [log_div x0.ne' w0.ne']
    have e1 : log (between a b row.aliveAt c) + log (between a b l r) ≤ log (between a b l c) + log (between a b row.l row.r) := by
      rw [← log_mul w2.ne' w0.ne', ← log_mul x0.ne' w1.ne']; exact log_le_log (mul_pos w2 w0) m1
    refine ⟨mul_le_mul_of_nonneg_left (by linarith) hn.le, fun _ hf => ?_, fun hf => ?_⟩
    · have k3 : l < row.aliveAt ∨ r < row.r := by
        by_contra hc'
        push Not at hc'
        have e1 : row.r = r := le_antisymm hc'.2 g2
        have e2 : row.aliveAt = l := le_antisymm hc'.1 (g1.trans hls)
        exact hf ⟨le_antisymm (hls.trans hc'.1) g1, e1, Or.inl ⟨e2, k1.2⟩⟩
      have e2 : log (between a b row.aliveAt c) + log (between a b l r) < log (between a b l c) + log (between a b row.l row.r) := by
        rw [← log_mul w2.ne' w0.ne', ← log_mul x0.ne' w1.ne']; exact log_lt_log (mul_pos w2 w0) (m2 k3)
      exact mul_lt_mul_of_pos_left (by linarith) hn
    · obtain ⟨f1, f2, f3 | f3⟩ := hf
      · rw [f1, f2, f3.1]
      · have := k1.2.symm.trans f3.2
        rw [← this] at hcr
        exact absurd hcr (lt_irrefl _)
  by_cases k2 : StartsAtAge c row
  · obtain ⟨g1, g2⟩ := h2 row hr k2
    rw [ite_eq_right k1, ite_eq_left k2, zero_mul, zero_add, k2.2]
    rw [k2.2] at hap w2
    have hrow : row.l < c := k2.2 ▸ hstarts.mp k2.1
    obtain ⟨m1, m2⟩ := start_share ha hb hl0 hlc hrow hcr g1 g2 hends.2 hap
    rw [s3, log_div x5.ne' w0.ne']
    have e1 : log (between a b c row.stop) + log (between a b l r) ≤ log (between a b c r) + log (between a b row.l row.r) := by
      rw [← log_mul w2.ne' w0.ne', ← log_mul x5.ne' w1.ne']; exact log_le_log (mul_pos w2 w0) m1
    refine ⟨mul_le_mul_of_nonneg_left (by linarith) hn.le, fun _ hf => ?_, fun hf => ?_⟩
    · have k3 : row.stop < r ∨ row.l < l := by
        by_contra hc'
        push Not at hc'
        have e1 : row.stop = r := le_antisymm (hends.2.trans g2) hc'.1
        exact hf ⟨le_antisymm g1 hc'.2, le_antisymm g2 (hc'.1.trans hends.2), Or.inr ⟨k2.2, e1⟩⟩
      have e2 : log (between a b c row.stop) + log (between a b l r) < log (between a b c r) + log (between a b row.l row.r) := by
        rw [← log_mul w2.ne' w0.ne', ← log_mul x5.ne' w1.ne']; exact log_lt_log (mul_pos w2 w0) (m2 k3)
      exact mul_lt_mul_of_pos_left (by linarith) hn
    · obtain ⟨f1, f2, f3 | f3⟩ := hf
      · exact absurd (k2.2.symm.trans f3.1) hlc.ne'
      · rw [f1, f2, f3.2]
  · rw [ite_eq_right k1, ite_eq_right k2, zero_mul, zero_mul, zero_add, ← logLik_stop h0]
    obtain ⟨n1, n2⟩ := nonpos_rows h hx ha hb row hr
    refine ⟨n1, fun hs _ => n2 hs, fun hf => ?_⟩
    obtain ⟨f1, f2, f3 | f3⟩ := hf
    · exact absurd ⟨hends.1.mpr (by rw [f3.2, f2]; exact hcr), f3.2⟩ k1
    · exact absurd ⟨hstarts.mpr (by rw [f1, f3.1]; exact hlc), f3.1⟩ k2

lemma touch_sums (hc1 : lastStart rows = c) (hc2 : firstEnd rows = c) (a b : ℝ) : (rows.map (touchTerm c l r a b)).sum =
    endingThere rows * log (shareTo a b l c r) + startingThere rows * log (1 - shareTo a b l c r) := by
  classical
  unfold endingThere startingThere touchTerm
  rw [← List.sum_map_mul_right, ← List.sum_map_mul_right, ← List.sum_map_add]
  refine sum_eq_of fun row hr => ?_
  have e1 : EndsAtAge c row ↔ row.EndsInside ∧ (row.endAge : EReal) = firstEnd rows := by
    rw [hc2, EReal.coe_eq_coe_iff]
    refine and_congr_right fun k => ?_
    rw [((ages_pos (h row hr)).2 k).2]; exact WithTop.coe_inj
  have e2 : StartsAtAge c row ↔ row.StartsInside ∧ (row.aliveAt : EReal) = lastStart rows := by
    rw [hc1, EReal.coe_eq_coe_iff]; rfl
  simp only [e1, e2]

end Touch

/-- No other shares do as well, if there are units on both sides. -/
lemma share_lt_best {u v w : ℝ} (hu : 0 < u) (hv : 0 < v) (hw : 0 < w) (hw1 : w < 1) (hne : w ≠ u / (u + v)) : u * log w + v * log (1 - w) < twoShares u v := by
  have hs : 0 < u + v := add_pos hu hv
  have hw' : 0 < 1 - w := by linarith
  have key : ∀ x y : ℝ, 0 < x → 0 < y → x * log y - x * log (x / (u + v)) ≤ y * (u + v) - x := by
    intro x y hx hy
    have h1 := log_le_sub_one_of_pos (show 0 < y * (u + v) / x by positivity)
    rw [log_div (by positivity) hx.ne', log_mul hy.ne' hs.ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hx.le
    rw [show x * (y * (u + v) / x - 1) = y * (u + v) - x by field_simp] at h2
    rw [log_div hx.ne' hs.ne']; linarith
  have h1 : u * log w - u * log (u / (u + v)) < w * (u + v) - u := by
    have h1 := log_lt_sub_one_of_pos (show 0 < w * (u + v) / u by positivity) (fun e => hne (by
      rw [div_eq_one_iff_eq hu.ne'] at e; rw [eq_div_iff hs.ne']; exact e))
    rw [log_div (by positivity) hu.ne', log_mul hw.ne' hs.ne'] at h1
    have h2 := mul_lt_mul_of_pos_left h1 hu
    rw [show u * (w * (u + v) / u - 1) = w * (u + v) - u by field_simp] at h2
    rw [log_div hu.ne' hs.ne']; linarith
  have h2 := key v (1 - w) hv hw'
  unfold twoShares; nlinarith

/-- The share of a part `A` of a longer stretch `B` runs, as the rate grows, from `A / B` to 1. -/
lemma share_rate {A B w0 : ℝ} (hA : 0 < A) (hB : 0 < B) (hw : 0 < w0) (hw1 : w0 < 1) (hAB : A / B < w0) :
    ∃ lam, 0 < lam ∧ (1 - exp (-(A * lam))) / (1 - exp (-(B * lam))) = w0 := by
  have hlog : 0 < -log (1 - w0) := by linarith [log_neg (show 0 < 1 - w0 by linarith) (by linarith)]
  have hden : ∀ lam, 0 < lam → 0 < 1 - exp (-(B * lam)) := fun lam h => fail_pos (mul_pos hB h)
  have c0 : ∀ D : ℝ, Continuous fun lam : ℝ => 1 - exp (-(D * lam)) := fun D =>
    continuous_const.sub (Real.continuous_exp.comp (continuous_const.mul continuous_id).neg)
  have hcont : ContinuousOn (fun lam => (1 - exp (-(A * lam))) / (1 - exp (-(B * lam)))) (Ioi 0) :=
    (c0 A).continuousOn.div (c0 B).continuousOn fun lam h => (hden lam h).ne'
  -- a rate with a smaller share
  obtain ⟨lam1, h1, f1⟩ : ∃ lam, 0 < lam ∧ (1 - exp (-(A * lam))) / (1 - exp (-(B * lam))) ≤ w0 := by
    obtain ⟨d, hd⟩ : ∃ d, d = 1 - A / B / w0 := ⟨_, rfl⟩
    have hq : A / B / w0 < 1 := (div_lt_one hw).mpr hAB
    have hq0 : 0 < A / B / w0 := by positivity
    have hd0 : 0 < d := by linarith
    refine ⟨d / B, div_pos hd0 hB, ?_⟩
    have n1 := add_one_le_exp (-(A / B * d))
    have n2 : d - d ^ 2 / 2 ≤ 1 - exp (-d) := by
      have k1 := quadratic_le_exp_of_nonneg hd0.le
      have k2 : exp (-d) * exp d = 1 := by rw [← exp_add]; simp
      have k3 := exp_pos (-d)
      have k4 : exp (-d) * (1 + d + d ^ 2 / 2) ≤ 1 := (mul_le_mul_of_nonneg_left k1 k3.le).trans k2.le
      have k5 : 1 ≤ (1 - d + d ^ 2 / 2) * (1 + d + d ^ 2 / 2) := by nlinarith [sq_nonneg (d ^ 2)]
      by_contra hcon
      have k6 : 1 - d + d ^ 2 / 2 < exp (-d) := by linarith [not_le.mp hcon]
      have := mul_lt_mul_of_pos_right k6 (show 0 < 1 + d + d ^ 2 / 2 by positivity)
      linarith
    rw [show B * (d / B) = d by field_simp, show A * (d / B) = A / B * d by ring, div_le_iff₀ (fail_pos hd0)]
    have e3 : A / B = w0 * (1 - d) := by rw [hd]; field_simp; ring
    rw [e3] at n1 ⊢
    have n3 := mul_le_mul_of_nonneg_left n2 hw.le
    nlinarith [mul_pos hw hd0, mul_pos (mul_pos hw hd0) hd0]
  -- and one with a greater
  obtain ⟨lam2, h2, f2⟩ : ∃ lam, 0 < lam ∧ w0 ≤ (1 - exp (-(A * lam))) / (1 - exp (-(B * lam))) := by
    refine ⟨-log (1 - w0) / A, div_pos hlog hA, ?_⟩
    have := hden (-log (1 - w0) / A) (div_pos hlog hA)
    rw [le_div_iff₀ this, show A * (-log (1 - w0) / A) = -log (1 - w0) by field_simp, neg_neg, exp_log (by linarith), sub_sub_cancel]
    nlinarith [exp_pos (-(B * (-log (1 - w0) / A)))]
  obtain ⟨lam, h3, f3⟩ := isPreconnected_Ioi.intermediate_value (mem_Ioi.mpr h1) (mem_Ioi.mpr h2) hcont ⟨f1, f2⟩
  exact ⟨lam, h3, f3⟩

/-- For each shape that is large enough some scale gives the first side of `c` any share that is asked for; without an end of the window, for each shape. -/
lemma share_along {l c w0 : ℝ} {r : WithTop ℝ} (hl : 0 ≤ l) (hlc : l < c) (hcr : (c : WithTop ℝ) < r) (hw : 0 < w0) (hw1 : w0 < 1) :
    ∃ b0 : ℝ, ∀ b, b0 < b → 0 < b → ∃ a, 0 < a ∧ shareTo a b l c r = w0 := by
  have hc : 0 < c := lt_of_le_of_lt hl hlc
  have sv : ∀ b lam x : ℝ, 0 < b → 0 < lam → 0 ≤ x → surv (scaleAt b lam) b x = exp (-(x ^ b * lam)) := by
    intro b lam x hb hlam hx; unfold surv; rw [power_scaleAt hb hlam hx]
  have split : ∀ b lam x y : ℝ, exp (-(x ^ b * lam)) - exp (-(y ^ b * lam)) = exp (-(x ^ b * lam)) * (1 - exp (-((y ^ b - x ^ b) * lam))) := by
    intro b lam x y; rw [mul_sub, mul_one, ← exp_add]; ring_nf
  have hlog : 0 < -log (1 - w0) := by linarith [log_neg (show 0 < 1 - w0 by linarith) (by linarith)]
  induction r with
  | top =>
    refine ⟨0, fun b _ hb => ?_⟩
    have hA := power_gap hl hlc hb
    set lam := -log (1 - w0) / (c ^ b - l ^ b) with hlam
    have h1 : 0 < lam := div_pos hlog hA
    refine ⟨scaleAt b lam, scaleAt_pos h1, ?_⟩
    show (surv _ b l - surv _ b c) / surv _ b l = w0
    rw [sv b lam l hb h1 hl, sv b lam c hb h1 hc.le, split, mul_div_cancel_left₀ _ (exp_ne_zero _),
      show (c ^ b - l ^ b) * lam = -log (1 - w0) by rw [hlam]; field_simp, neg_neg, exp_log (by linarith)]
    ring
  | coe r =>
    have hcr := WithTop.coe_lt_coe.mp hcr
    have hr : 0 < r := hc.trans hcr
    -- the share at a small rate falls to 0 with the shape
    have hpow : Tendsto (fun b : ℝ => (c / r) ^ b) atTop (𝓝 0) :=
      tendsto_rpow_atTop_of_base_lt_one _ (by linarith [div_pos hc hr]) ((div_lt_one hr).mpr hcr)
    obtain ⟨b0, hb0⟩ := eventually_atTop.mp (hpow.eventually_lt_const hw)
    refine ⟨b0, fun b hbb hb => ?_⟩
    have hA := power_gap hl hlc hb
    have hB := power_gap hl (hlc.trans hcr) hb
    have hAB : (c ^ b - l ^ b) / (r ^ b - l ^ b) < w0 := by
      refine lt_of_le_of_lt ?_ (hb0 b hbb.le)
      rw [div_rpow hc.le hr.le, div_le_div_iff₀ hB (rpow_pos_of_pos hr b)]
      have h1 : c ^ b ≤ r ^ b := rpow_le_rpow hc.le hcr.le hb.le
      have h2 := rpow_nonneg hl b
      nlinarith
    obtain ⟨lam, h3, f3⟩ := share_rate hA hB hw hw1 hAB
    refine ⟨scaleAt b lam, scaleAt_pos h3, ?_⟩
    show (surv _ b l - surv _ b c) / (surv _ b l - surv _ b r) = w0
    rw [sv b lam l hb h3 hl, sv b lam c hb h3 hc.le, sv b lam r hb h3 hr.le, split, split, mul_div_mul_left _ _ (exp_ne_zero _)]
    exact f3

/-- The windows of the ranges that start at `c` start no later, and end no later, than those of the ranges that end there: what `_only_touch` of the package asks for. -/
def WindowsNest (c : ℝ) (rows : List Row) : Prop := ∀ r1 ∈ rows, ∀ r2 ∈ rows, EndsAtAge c r1 → StartsAtAge c r2 → r2.l ≤ r1.l ∧ r2.r ≤ r1.r

section Touching

variable (h : ∀ row ∈ rows, row.Legal) {c : ℝ}
include h

/-- one window that all of them can be compared in -/
lemma common_window (hc1 : lastStart rows = c) (hn : WindowsNest c rows) (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) :
    ∃ (l : ℝ) (r : WithTop ℝ), 0 ≤ l ∧ l < c ∧ (c : WithTop ℝ) < r ∧ (∀ row ∈ rows, EndsAtAge c row → l ≤ row.l ∧ r ≤ row.r) ∧
      ∀ row ∈ rows, StartsAtAge c row → row.l ≤ l ∧ row.r ≤ r := by
  have hfin : {row | row ∈ rows ∧ StartsAtAge c row}.Finite := (List.finite_toSet rows).subset fun row k => k.1
  have hne : {row | row ∈ rows ∧ StartsAtAge c row}.Nonempty := by
    rcases lastStart_mem rows with e | ⟨row, hr, hs, e⟩
    · rw [hc1] at e; exact absurd e (EReal.coe_ne_bot _)
    · rw [hc1, EReal.coe_eq_coe_iff] at e; exact ⟨row, hr, hs, e⟩
  obtain ⟨r1, ⟨hr1, hs1⟩, m1⟩ := Set.exists_max_image _ (fun row : Row => row.l) hfin hne
  obtain ⟨r2, ⟨hr2, hs2⟩, m2⟩ := Set.exists_max_image _ (fun row : Row => row.r) hfin hne
  have h0 : r2.exact = 0 := exact_zero fun x e => hx ⟨r2, hr2, x, e⟩
  refine ⟨r1.l, r2.r, (h r1 hr1).2.1, hs1.2 ▸ (starts_iff_lt (h r1 hr1)).mp hs1.1, ?_, fun row hr k => ⟨(hn row hr r1 hr1 k hs1).1, (hn row hr r2 hr2 k hs2).2⟩,
    fun row hr k => ⟨m1 row ⟨hr, k⟩, m2 row ⟨hr, k⟩⟩⟩
  have := alive_lt_stop (h r2 hr2) h0
  rw [hs2.2] at this
  exact this.trans_le (ends_iff_lt (h r2 hr2)).2

/-- **Theorem 4, the bound.** The ranges touch at one age `c` from both sides, no failure has a known age, and the windows nest. Then no Weibull is more likely than
failures that gather at `c` with the best shares before and after it. -/
theorem touch_bound (hc1 : lastStart rows = c) (hc2 : firstEnd rows = c) (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hn : WindowsNest c rows)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logLik rows a b ≤ twoShares (endingThere rows) (startingThere rows) := by
  obtain ⟨l, r, hl, hlc, hcr, h1, h2⟩ := common_window h hc1 hn hx
  obtain ⟨s1, s2, -⟩ := share_facts ha hb hl hlc hcr
  have k := List.sum_le_sum fun row hr => (touch_one_row h hx hl hlc hcr h1 h2 ha hb row hr).1
  rw [touch_sums h hc1 hc2] at k
  exact k.trans (share_le_best (endingThere_nonneg h) (startingThere_nonneg h) s1 s2)

/-- **Theorem 4, there is none** then, unless every row that says something fills one of the two sides of `c` in one window. -/
theorem none_if_touch (hc1 : lastStart rows = c) (hc2 : firstEnd rows = c) (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hn : WindowsNest c rows)
    (hf : ¬∃ l r, ∀ row ∈ rows, row.Says → FillsSide l c r row) : ¬∃ a b, IsBest rows a b := by
  classical
  obtain ⟨l, r, hl, hlc, hcr, h1, h2⟩ := common_window h hc1 hn hx
  rintro ⟨a, b, hbest⟩
  have ha := hbest.1
  have hb := hbest.2.1
  obtain ⟨s1, s2, -⟩ := share_facts ha hb hl hlc hcr
  push Not at hf
  obtain ⟨row0, hr0, k1, k2⟩ := hf l r
  have k := sum_lt_of (fun row hr => (touch_one_row h hx hl hlc hcr h1 h2 ha hb row hr).1) ⟨row0, hr0, (touch_one_row h hx hl hlc hcr h1 h2 ha hb row0 hr0).2.1 k1 k2⟩
  rw [touch_sums h hc1 hc2] at k
  have k3 := k.trans_le (share_le_best (endingThere_nonneg h) (startingThere_nonneg h) s1 s2)
  have k4 := best_reaches h ⟨row0, hr0⟩ hbest
  have k5 : ((twoShares (endingThere rows) (startingThere rows) : ℝ) : EReal) ≤ numberToBeat rows := by
    unfold numberToBeat
    rw [ite_eq_right (fun k => hx k.2), ite_eq_right (by rw [hc1, hc2]; exact lt_irrefl _), ite_eq_left (hc1.trans hc2.symm)]
    exact le_sup_of_le_left (le_sup_of_le_left le_sup_left)
  exact absurd (k5.trans k4) (not_le.mpr (by exact_mod_cast k3))

/-- **Theorem 4, a whole curve.** If every row that says something fills one of the two sides of `c` in one window, the best answers are the Weibulls that give those
sides the shares of the units that they have; and there is one at each shape that is large enough. -/
theorem level_if_filled (hc1 : lastStart rows = c) (hc2 : firstEnd rows = c) (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
    {l : ℝ} {r : WithTop ℝ} (hf : ∀ row ∈ rows, row.Says → FillsSide l c r row) :
    (∀ a b, IsBest rows a b ↔ 0 < a ∧ 0 < b ∧ shareTo a b l c r = endingThere rows / (endingThere rows + startingThere rows)) ∧
      ∃ b0, ∀ b, b0 < b → 0 < b → ∃ a, IsBest rows a b := by
  classical
  -- a row on each side
  obtain ⟨r1, hr1, s1, e1⟩ : ∃ row ∈ rows, row.StartsInside ∧ row.aliveAt = c := by
    rcases lastStart_mem rows with e | ⟨row, hr, hs, e⟩
    · rw [hc1] at e; exact absurd e (EReal.coe_ne_bot _)
    · rw [hc1, EReal.coe_eq_coe_iff] at e; exact ⟨row, hr, hs, e⟩
  obtain ⟨r2, hr2, s2, e2⟩ : ∃ row ∈ rows, row.EndsInside ∧ (row.endAge : EReal) = firstEnd rows := by
    rcases firstEnd_mem rows with e | e
    · rw [hc2] at e; exact absurd e (EReal.coe_ne_top _)
    · exact e
  have hu : 0 < endingThere rows := sideWeight_pos h _ hr2 ⟨s2, e2⟩
  have hv : 0 < startingThere rows := sideWeight_pos h _ hr1 ⟨s1, by rw [e1, hc1]⟩
  have f1 := hf r1 hr1 (Row.says_of_inside (Or.inl s1))
  have hl : 0 ≤ l := f1.1 ▸ (h r1 hr1).2.1
  have hlc : l < c := by have := (starts_iff_lt (h r1 hr1)).mp s1; rwa [f1.1, e1] at this
  have hcr : (c : WithTop ℝ) < r := by
    have := alive_lt_stop (h r1 hr1) (exact_zero fun x e => hx ⟨r1, hr1, x, e⟩)
    rw [e1] at this
    exact this.trans_le (f1.2.1 ▸ (ends_iff_lt (h r1 hr1)).2)
  have h1 : ∀ row ∈ rows, EndsAtAge c row → l ≤ row.l ∧ r ≤ row.r := fun row hr k => by
    have := hf row hr (Row.says_of_inside (Or.inr k.1)); exact ⟨this.1.ge, this.2.1.ge⟩
  have h2 : ∀ row ∈ rows, StartsAtAge c row → row.l ≤ l ∧ row.r ≤ r := fun row hr k => by
    have := hf row hr (Row.says_of_inside (Or.inl k.1)); exact ⟨this.1.le, this.2.1.le⟩
  have value : ∀ a b, 0 < a → 0 < b → logLik rows a b = endingThere rows * log (shareTo a b l c r) + startingThere rows * log (1 - shareTo a b l c r) := by
    intro a b ha hb
    rw [← touch_sums h hc1 hc2]
    refine sum_eq_of fun row hr => ?_
    by_cases hs : row.Says
    · exact (touch_one_row h hx hl hlc hcr h1 h2 ha hb row hr).2.2 (hf row hr hs)
    · have i1 : ¬EndsAtAge c row := fun k => hs (Row.says_of_inside (Or.inr k.1))
      have i2 : ¬StartsAtAge c row := fun k => hs (Row.says_of_inside (Or.inl k.1))
      unfold touchTerm
      rw [logLik_under, under_quiet (h row hr) hs, ite_eq_right i1, ite_eq_right i2]; ring
  have hs : 0 < endingThere rows + startingThere rows := add_pos hu hv
  have hw : 0 < endingThere rows / (endingThere rows + startingThere rows) := by positivity
  have hw1 : endingThere rows / (endingThere rows + startingThere rows) < 1 := (div_lt_one hs).mpr (by linarith)
  have there : ∀ a b, 0 < a → 0 < b → shareTo a b l c r = endingThere rows / (endingThere rows + startingThere rows) →
      logLik rows a b = twoShares (endingThere rows) (startingThere rows) := by
    intro a b ha hb e
    rw [value a b ha hb, e, show 1 - endingThere rows / (endingThere rows + startingThere rows) = startingThere rows / (endingThere rows + startingThere rows) by field_simp; ring]
    rfl
  have up : ∀ a b, 0 < a → 0 < b → logLik rows a b ≤ twoShares (endingThere rows) (startingThere rows) := by
    intro a b ha hb
    obtain ⟨s1, s2, -⟩ := share_facts ha hb hl hlc hcr
    rw [value a b ha hb]; exact share_le_best hu.le hv.le s1 s2
  have good : ∀ a b, 0 < a → 0 < b → shareTo a b l c r = endingThere rows / (endingThere rows + startingThere rows) → IsBest rows a b :=
    fun a b ha hb e => ⟨ha, hb, fun a' b' ha' hb' => by rw [there a b ha hb e]; exact up a' b' ha' hb'⟩
  obtain ⟨b0, hb0⟩ := share_along hl hlc hcr hw hw1
  have curve : ∀ b, b0 < b → 0 < b → ∃ a, IsBest rows a b := fun b k hb => by
    obtain ⟨a, ha, e⟩ := hb0 b k hb; exact ⟨a, good a b ha hb e⟩
  refine ⟨fun a b => ⟨fun hbest => ⟨hbest.1, hbest.2.1, ?_⟩, fun k => good a b k.1 k.2.1 k.2.2⟩, b0, curve⟩
  by_contra hne
  obtain ⟨s1, s2, -⟩ := share_facts hbest.1 hbest.2.1 hl hlc hcr
  have k1 := share_lt_best hu hv s1 s2 hne
  rw [← value a b hbest.1 hbest.2.1] at k1
  obtain ⟨a', ha', e⟩ := hb0 (max b0 0 + 1) (by linarith [le_max_left b0 0]) (by linarith [le_max_right b0 0])
  have k2 := hbest.2.2 a' (max b0 0 + 1) ha' (by linarith [le_max_right b0 0])
  rw [there _ _ ha' (by linarith [le_max_right b0 0]) e] at k2
  linarith

end Touching

end Surpyval.Truncated

#print axioms Surpyval.Truncated.touch_bound
#print axioms Surpyval.Truncated.none_if_touch
#print axioms Surpyval.Truncated.level_if_filled
