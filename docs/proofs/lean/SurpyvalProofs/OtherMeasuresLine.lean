import SurpyvalProofs.PlotPivot

/-!
# The line goes to the truth: what is enough

`docs/proofs/other_measures.rst`, "This is enough" in the proof of Theorem 29. There is no chance in this file. `S n` are the points of the plot of `n` units, at the ages `z` on the scale of the truth and the positions `q n` on the scale of the family.
If the mean square of `z - q` goes to 0, the squares of the `z` stay bounded, and two stretches of ages apart hold a share of the points, then the place and the spread of the line go to the truth, for both directions, and the correlation goes to 1.

The page finds the limits of the sums about the means. Here it is enough that they stay between two numbers above 0, so that samples that end at a failure need no case of their own.
-/

open Real Set Filter Topology Finset

namespace Surpyval.OtherMeasuresLine

/-- With `c` between two numbers above 0, and `x ^ 2 ≤ c y` with `y` that goes to 0, both ratios go to 1. -/
lemma ratios_one {c x y : ℕ → ℝ} {σ M : ℝ} (hσ : 0 < σ) (h1 : ∀ᶠ n in atTop, σ ≤ c n ∧ c n ≤ M) (h2 : ∀ᶠ n in atTop, x n ^ 2 ≤ c n * y n) (hy : Tendsto y atTop (𝓝 0)) :
    Tendsto (fun n => (c n + x n) / c n) atTop (𝓝 1) ∧ Tendsto (fun n => (c n + x n) / (c n + 2 * x n + y n)) atTop (𝓝 1) ∧ ∀ᶠ n in atTop, 0 < c n + x n ∧ 0 < c n + 2 * x n + y n := by
  have x0 : Tendsto x atTop (𝓝 0) := by
    have s : Tendsto (fun n => x n ^ 2) atTop (𝓝 0) := by
      refine squeeze_zero' (.of_forall fun n => sq_nonneg _) (g := fun n => |M| * |y n|) ?_ (by simpa using hy.abs.const_mul |M|)
      filter_upwards [h1, h2] with n a b
      have c0 : 0 ≤ c n := hσ.le.trans a.1
      calc x n ^ 2 ≤ c n * y n := b
        _ ≤ c n * |y n| := mul_le_mul_of_nonneg_left (le_abs_self _) c0
        _ ≤ |M| * |y n| := mul_le_mul_of_nonneg_right (a.2.trans (le_abs_self _)) (abs_nonneg _)
    have := s.sqrt
    simp only [sqrt_sq_eq_abs, sqrt_zero] at this
    exact (tendsto_zero_iff_abs_tendsto_zero _).2 this
  have go : ∀ {a b : ℕ → ℝ}, (∀ᶠ n in atTop, σ / 2 ≤ b n) → Tendsto (fun n => a n - b n) atTop (𝓝 0) → Tendsto (fun n => a n / b n) atTop (𝓝 1) := fun {a b} hb hd => by
    have z : Tendsto (fun n => (a n - b n) / b n) atTop (𝓝 0) := by
      refine squeeze_zero_norm' (a := fun n => 2 / σ * |a n - b n|) ?_ (by simpa using hd.abs.const_mul (2 / σ))
      filter_upwards [hb] with n k
      have b0 : 0 < b n := by linarith
      rw [Real.norm_eq_abs, abs_div, abs_of_pos b0, div_eq_mul_inv, mul_comm]
      refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
      rw [show 2 / σ = (σ / 2)⁻¹ by rw [inv_div]]
      exact inv_anti₀ (by linarith) k
    have := z.add_const 1
    rw [zero_add] at this
    refine this.congr' ?_
    filter_upwards [hb] with n k
    have : b n ≠ 0 := by linarith
    field_simp; ring
  have d : Tendsto (fun n => 2 * x n + y n) atTop (𝓝 0) := by simpa using (x0.const_mul 2).add hy
  have b2 : ∀ᶠ n in atTop, σ / 2 ≤ c n + 2 * x n + y n := by
    filter_upwards [h1, d.eventually_const_lt (show -(σ / 2) < 0 by linarith)] with n a b; linarith [a.1]
  refine ⟨go (h1.mono fun n a => by linarith [a.1]) (by simpa using x0), go b2 ?_, ?_⟩
  · have : Tendsto (fun n => -(x n + y n)) atTop (𝓝 0) := by simpa using (x0.add hy).neg
    exact this.congr fun n => by ring
  · filter_upwards [b2, h1, x0.eventually_const_lt (show -(σ / 2) < 0 by linarith)] with n a b e
    exact ⟨by linarith [b.1], by linarith⟩

lemma over_same {c x y N : ℝ} (hN : 0 < N) : (c / N + x / N) / (c / N) = (c + x) / c ∧ (c / N + x / N) / (c / N + 2 * (x / N) + y / N) = (c + x) / (c + 2 * x + y) := by
  constructor
  · rw [← add_div, div_div_div_cancel_right₀ hN.ne']
  · rw [← add_div, show c / N + 2 * (x / N) + y / N = (c + 2 * x + y) / N by ring, div_div_div_cancel_right₀ hN.ne']

section Sums
variable {S : Finset ℕ} {f g : ℕ → ℝ}

lemma cov_self_le (hS : S.Nonempty) (f : ℕ → ℝ) : cov S f f ≤ ∑ i ∈ S, f i ^ 2 := by
  have e : cov S f f = ∑ i ∈ S, f i ^ 2 - #S * avg S f ^ 2 := by
    rw [cov_right hS]
    have : ∑ i ∈ S, (f i - avg S f) * f i = ∑ i ∈ S, f i ^ 2 - avg S f * ∑ i ∈ S, f i := by rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
    rw [this, sum_avg hS f]; ring
  rw [e]
  have : 0 ≤ (#S : ℝ) * avg S f ^ 2 := by positivity
  linarith

lemma cov_schwarz (f g : ℕ → ℝ) : cov S f g ^ 2 ≤ cov S f f * cov S g g := by
  have := sum_mul_sq_le_sq_mul_sq S (fun i => f i - avg S f) fun i => g i - avg S g
  simp only [pow_two] at this ⊢; exact this

lemma avg_sq_le (hS : S.Nonempty) (f : ℕ → ℝ) : #S * avg S f ^ 2 ≤ ∑ i ∈ S, f i ^ 2 := by
  have h := cov_self_nonneg (S := S) f
  have e : cov S f f = ∑ i ∈ S, f i ^ 2 - #S * avg S f ^ 2 := by
    rw [cov_right hS]
    have : ∑ i ∈ S, (f i - avg S f) * f i = ∑ i ∈ S, f i ^ 2 - avg S f * ∑ i ∈ S, f i := by rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
    rw [this, sum_avg hS f]; ring
  linarith

/-- Points in two stretches apart keep the spread of the ages up. -/
lemma cov_apart {r l a : ℝ} (hrl : r < l) (ha : 0 ≤ a) (h1 : a ≤ #(S.filter fun k => f k ≤ r)) (h2 : a ≤ #(S.filter fun k => l ≤ f k)) (hS : S.Nonempty) : a ^ 2 * (l - r) ^ 2 ≤ #S * cov S f f := by
  have p := cov_pairs hS f f
  have two : ∑ i ∈ S.filter (fun k => f k ≤ r), ∑ j ∈ S.filter (fun k => l ≤ f k), (l - r) ^ 2 ≤ ∑ i ∈ S.filter (fun k => f k ≤ r), ∑ j ∈ S.filter (fun k => l ≤ f k), (f i - f j) * (f i - f j) := by
    refine sum_le_sum fun i hi => sum_le_sum fun j hj => ?_
    have a := (Finset.mem_filter.1 hi).2
    have b := (Finset.mem_filter.1 hj).2
    nlinarith
  have pos : ∀ i j, 0 ≤ (f i - f j) * (f i - f j) := fun i j => mul_self_nonneg _
  have half1 : ∑ i ∈ S.filter (fun k => f k ≤ r), ∑ j ∈ S.filter (fun k => l ≤ f k), (f i - f j) * (f i - f j) ≤ ∑ i ∈ S.filter (fun k => f k ≤ r), ∑ j ∈ S, (f i - f j) * (f i - f j) :=
    sum_le_sum fun i _ => sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun j _ _ => pos i j
  have half2 : ∑ i ∈ S.filter (fun k => f k ≤ r), ∑ j ∈ S.filter (fun k => l ≤ f k), (f i - f j) * (f i - f j) ≤ ∑ i ∈ S.filter (fun k => ¬f k ≤ r), ∑ j ∈ S, (f i - f j) * (f i - f j) := by
    rw [sum_comm]
    calc _ ≤ ∑ j ∈ S.filter (fun k => l ≤ f k), ∑ i ∈ S, (f j - f i) * (f j - f i) := sum_le_sum fun j _ => by
            refine (sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun i _ _ => pos i j).trans (le_of_eq (sum_congr rfl fun i _ => by ring))
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun j hj => by
            have := Finset.mem_filter.1 hj; exact Finset.mem_filter.2 ⟨this.1, not_le.2 (hrl.trans_le this.2)⟩) fun j _ _ => sum_nonneg fun i _ => pos j i
  have all := sum_filter_add_sum_filter_not S (fun k => f k ≤ r) fun i => ∑ j ∈ S, (f i - f j) * (f i - f j)
  rw [p] at all
  simp only [sum_const, nsmul_eq_mul] at two
  have : a ^ 2 * (l - r) ^ 2 ≤ #(S.filter fun k => f k ≤ r) * (#(S.filter fun k => l ≤ f k) * (l - r) ^ 2) := by
    rw [← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    rw [pow_two]; exact mul_le_mul h1 h2 ha (ha.trans h1)
  linarith

end Sums

/-- What is asked of the points. -/
structure Settling (S : ℕ → Finset ℕ) (z : ℕ → ℝ) (q : ℕ → ℕ → ℝ) : Prop where
  most : ∀ n, #(S n) ≤ n
  /-- the mean square of the distance goes to 0: the page's (*) -/
  star : Tendsto (fun n : ℕ => (∑ k ∈ S n, (z k - q n k) ^ 2) / n) atTop (𝓝 0)
  held : ∃ M : ℝ, ∀ᶠ n : ℕ in atTop, ∑ k ∈ S n, z k ^ 2 ≤ M * n
  apart : ∃ η r l : ℝ, 0 < η ∧ r < l ∧ ∀ᶠ n : ℕ in atTop, η * n ≤ #((S n).filter fun k => z k ≤ r) ∧ η * n ≤ #((S n).filter fun k => l ≤ z k)

variable {S : ℕ → Finset ℕ} {z : ℕ → ℝ} {q : ℕ → ℕ → ℝ}

/-- The sums about the means, over each other. -/
lemma Settling.slopes (h : Settling S z q) : Tendsto (fun n => cov (S n) z (q n) / cov (S n) z z) atTop (𝓝 1) ∧ Tendsto (fun n => cov (S n) z (q n) / cov (S n) (q n) (q n)) atTop (𝓝 1) ∧
    (∀ᶠ n in atTop, 0 < cov (S n) z z ∧ 0 < cov (S n) z (q n) ∧ 0 < cov (S n) (q n) (q n) ∧ (S n).Nonempty) ∧ Tendsto (fun n => avg (S n) (q n) - avg (S n) z) atTop (𝓝 0) ∧ ∃ A, ∀ᶠ n in atTop, |avg (S n) z| ≤ A := by
  obtain ⟨M, hM⟩ := h.held
  obtain ⟨η, r, l, hη, hrl, ha⟩ := h.apart
  have base : ∀ᶠ n : ℕ in atTop, (0:ℝ) < n ∧ (S n).Nonempty ∧ η * n ≤ #(S n) := by
    filter_upwards [ha, eventually_gt_atTop 0] with n a n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    have s : η * n ≤ #(S n) := a.1.trans (by exact_mod_cast card_filter_le _ _)
    exact ⟨n0', by rw [← card_pos]; exact_mod_cast (mul_pos hη n0').trans_le s, s⟩
  set e : ℕ → ℕ → ℝ := fun n k => q n k - z k with he
  have qe : ∀ n, q n = fun k => z k + e n k := fun n => funext fun k => by simp [he]
  have st : ∀ n, (∑ k ∈ S n, e n k ^ 2) / n = (∑ k ∈ S n, (z k - q n k) ^ 2) / n := fun n => by congr 1; exact sum_congr rfl fun k _ => by simp only [he]; ring
  have star : Tendsto (fun n : ℕ => (∑ k ∈ S n, e n k ^ 2) / n) atTop (𝓝 0) := by simp only [st]; exact h.star
  have c1 : ∀ᶠ n : ℕ in atTop, cov (S n) z (q n) = cov (S n) z z + cov (S n) z (e n) ∧ cov (S n) (q n) (q n) = cov (S n) z z + 2 * cov (S n) z (e n) + cov (S n) (e n) (e n) := by
    filter_upwards [base] with n b
    have a : ∀ f, cov (S n) f (q n) = cov (S n) f z + cov (S n) f (e n) := fun f => by rw [cov_comm, qe n, cov_add b.2.1, cov_comm z f, cov_comm (e n) f]
    refine ⟨a z, ?_⟩
    rw [a (q n), cov_comm (q n) z, a z, cov_comm (q n) (e n), a (e n), cov_comm (e n) z]; ring
  have y0 : Tendsto (fun n : ℕ => cov (S n) (e n) (e n) / n) atTop (𝓝 0) := by
    refine squeeze_zero' (.of_forall fun n => div_nonneg (cov_self_nonneg _) n.cast_nonneg) ?_ star
    filter_upwards [base] with n b using div_le_div_of_nonneg_right (cov_self_le b.2.1 _) n.cast_nonneg
  have σ0 : 0 < η ^ 2 * (l - r) ^ 2 := by have := sub_pos.2 hrl; positivity
  have between : ∀ᶠ n : ℕ in atTop, η ^ 2 * (l - r) ^ 2 ≤ cov (S n) z z / n ∧ cov (S n) z z / n ≤ M := by
    filter_upwards [base, ha, hM] with n b a m
    refine ⟨?_, by rw [div_le_iff₀ b.1]; exact (cov_self_le b.2.1 _).trans m⟩
    have k := cov_apart hrl (mul_pos hη b.1).le a.1 a.2 b.2.1
    have m' : (#(S n) : ℝ) * cov (S n) z z ≤ n * cov (S n) z z := mul_le_mul_of_nonneg_right (by exact_mod_cast h.most n) (cov_self_nonneg _)
    rw [le_div_iff₀ b.1]
    have := k.trans m'
    rw [mul_pow, show η ^ 2 * (n:ℝ) ^ 2 * (l - r) ^ 2 = n * (η ^ 2 * (l - r) ^ 2 * n) by ring] at this
    exact le_of_mul_le_mul_left this b.1
  have sch : ∀ᶠ n : ℕ in atTop, (cov (S n) z (e n) / n) ^ 2 ≤ cov (S n) z z / n * (cov (S n) (e n) (e n) / n) := by
    filter_upwards [base] with n b
    rw [div_pow, div_mul_div_comm, ← pow_two]; exact div_le_div_of_nonneg_right (cov_schwarz _ _) (sq_nonneg _)
  obtain ⟨r1, r2, r3⟩ := ratios_one σ0 between sch y0
  refine ⟨r1.congr' ?_, r2.congr' ?_, ?_, ?_, ?_⟩
  · filter_upwards [base, c1] with n b c
    rw [c.1]; exact (over_same (y := 0) b.1).1
  · filter_upwards [base, c1] with n b c
    rw [c.1, c.2]; exact (over_same b.1).2
  · filter_upwards [base, c1, between, r3] with n b c d f
    refine ⟨?_, ?_, ?_, b.2.1⟩
    · have := σ0.trans_le d.1; exact (div_pos_iff_of_pos_right b.1).1 this
    · rw [c.1]; have := f.1; rw [← add_div] at this; exact (div_pos_iff_of_pos_right b.1).1 this
    · rw [c.2]; have := f.2; rw [← mul_div_assoc, ← add_div, ← add_div] at this; exact (div_pos_iff_of_pos_right b.1).1 this
  · -- the means
    have s : Tendsto (fun n => (avg (S n) (q n) - avg (S n) z) ^ 2) atTop (𝓝 0) := by
      refine squeeze_zero' (.of_forall fun n => sq_nonneg _) (g := fun n : ℕ => 1 / η * ((∑ k ∈ S n, e n k ^ 2) / n)) ?_ (by simpa using star.const_mul (1 / η))
      filter_upwards [base] with n b
      have ae : avg (S n) (q n) - avg (S n) z = avg (S n) (e n) := by unfold avg; rw [← sub_div, ← sum_sub_distrib]
      have k := avg_sq_le b.2.1 (e n)
      have := mul_le_mul_of_nonneg_right b.2.2 (sq_nonneg (avg (S n) (e n)))
      rw [ae, div_mul_div_comm, one_mul, le_div_iff₀ (mul_pos hη b.1), mul_comm]; linarith
    have := s.sqrt
    simp only [sqrt_sq_eq_abs, sqrt_zero] at this
    exact (tendsto_zero_iff_abs_tendsto_zero _).2 this
  · refine ⟨√(M / η), ?_⟩
    filter_upwards [base, hM] with n b m
    refine abs_le_sqrt ?_
    have k := avg_sq_le b.2.1 z
    have := mul_le_mul_of_nonneg_right b.2.2 (sq_nonneg (avg (S n) z))
    rw [le_div_iff₀ hη]
    have : n * (avg (S n) z ^ 2 * η) ≤ n * M := by linarith
    exact le_of_mul_le_mul_left this b.1

/-- **The line goes to the truth**, for the ages `u + b z`: with x on y and with y on x the place goes to `u` and the spread to `b`, and the correlation goes to 1. -/
theorem line_to_truth (h : Settling S z q) (u : ℝ) {b : ℝ} (hb : 0 < b) :
    (Tendsto (fun n => placeXY (S n) (fun k => u + b * z k) (q n)) atTop (𝓝 u) ∧ Tendsto (fun n => spreadXY (S n) (fun k => u + b * z k) (q n)) atTop (𝓝 b)) ∧
      (Tendsto (fun n => placeYX (S n) (fun k => u + b * z k) (q n)) atTop (𝓝 u) ∧ Tendsto (fun n => spreadYX (S n) (fun k => u + b * z k) (q n)) atTop (𝓝 b)) ∧
      Tendsto (fun n => corr (S n) (fun k => u + b * z k) (q n)) atTop (𝓝 1) := by
  obtain ⟨r1, r2, pos, m, A, hA⟩ := h.slopes
  -- a mean times what goes to 0
  have held : ∀ {x : ℕ → ℝ}, Tendsto x atTop (𝓝 0) → Tendsto (fun n => avg (S n) z * x n) atTop (𝓝 0) := fun {x} hx => by
    refine squeeze_zero_norm' (a := fun n => |A| * |x n|) ?_ (by simpa using hx.abs.const_mul |A|)
    filter_upwards [hA] with n k
    rw [Real.norm_eq_abs, abs_mul]; exact mul_le_mul_of_nonneg_right (k.trans (le_abs_self _)) (abs_nonneg _)
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
  · have t : Tendsto (fun n => u + b * (avg (S n) z * (1 - cov (S n) z (q n) / cov (S n) (q n) (q n)) - cov (S n) z (q n) / cov (S n) (q n) (q n) * (avg (S n) (q n) - avg (S n) z))) atTop (𝓝 (u + b * (0 - 1 * 0))) :=
      (((held (by simpa using r2.const_sub 1)).sub (r2.mul m)).const_mul b).const_add u
    simp only [mul_zero, sub_zero, add_zero] at t
    refine t.congr' ?_
    filter_upwards [pos] with n p
    rw [(pivot_XY p.2.2.2 u b z (q n)).2]
    unfold placeXY lineStartLS lineSlopeLS; rw [cov_comm (q n) z]; ring
  · have t := r2.const_mul b
    rw [mul_one] at t
    refine t.congr' ?_
    filter_upwards [pos] with n p
    rw [(pivot_XY p.2.2.2 u b z (q n)).1]
    unfold spreadXY lineSlopeLS; rw [cov_comm (q n) z]
  · have t : Tendsto (fun n => u + b * (avg (S n) z * (1 - (cov (S n) z (q n) / cov (S n) z z)⁻¹) - (cov (S n) z (q n) / cov (S n) z z)⁻¹ * (avg (S n) (q n) - avg (S n) z))) atTop (𝓝 (u + b * (0 - 1⁻¹ * 0))) :=
      (((held (by simpa using (r1.inv₀ one_ne_zero).const_sub 1)).sub ((r1.inv₀ one_ne_zero).mul m)).const_mul b).const_add u
    simp only [mul_zero, sub_zero, add_zero] at t
    refine t.congr' ?_
    filter_upwards [pos] with n p
    have c0 := p.1.ne'
    have c1 := p.2.1.ne'
    have b0 := hb.ne'
    unfold placeYX lineStartLS lineSlopeLS
    rw [cov_move p.2.2.2, cov_move p.2.2.2, cov_comm z fun i => u + b * z i, cov_move p.2.2.2, avg_move p.2.2.2]
    field_simp; ring
  · have t := ((r1.inv₀ one_ne_zero).const_mul b)
    rw [inv_one, mul_one] at t
    refine t.congr' ?_
    filter_upwards [pos] with n p
    have c0 := p.1.ne'
    have c1 := p.2.1.ne'
    have b0 := hb.ne'
    unfold spreadYX lineSlopeLS
    rw [cov_move p.2.2.2, cov_move p.2.2.2, cov_comm z fun i => u + b * z i, cov_move p.2.2.2]
    field_simp
  · have t := (r1.mul r2).sqrt
    rw [mul_one, sqrt_one] at t
    refine t.congr' ?_
    filter_upwards [pos] with n p
    have c0 := p.1
    have c1 := p.2.1
    have c2 := p.2.2.1
    unfold corr
    rw [cov_move p.2.2.2, cov_move p.2.2.2, cov_comm z fun i => u + b * z i, cov_move p.2.2.2]
    rw [← sqrt_mul (by positivity), eq_comm, div_eq_iff (by positivity), ← sqrt_mul (by positivity), eq_comm, sqrt_eq_iff_eq_sq (by positivity) (by positivity)]
    field_simp

/-! ## Through the origin -/

/-- **The line through the origin**, for the ages `b z`: both spreads go to `b`. It is enough that one stretch of ages above 0 holds a share of the points. -/
theorem ray_to_truth (star : Tendsto (fun n : ℕ => (∑ k ∈ S n, (z k - q n k) ^ 2) / n) atTop (𝓝 0)) (held : ∃ M : ℝ, ∀ᶠ n : ℕ in atTop, ∑ k ∈ S n, z k ^ 2 ≤ M * n)
    (some : ∃ η l : ℝ, 0 < η ∧ 0 < l ∧ ∀ᶠ n : ℕ in atTop, η * n ≤ #((S n).filter fun k => l ≤ z k)) {b : ℝ} (hb : 0 < b) :
    Tendsto (fun n => (∑ k ∈ S n, (b * z k) ^ 2) / ∑ k ∈ S n, q n k * (b * z k)) atTop (𝓝 b) ∧ Tendsto (fun n => (∑ k ∈ S n, q n k * (b * z k)) / ∑ k ∈ S n, q n k ^ 2) atTop (𝓝 b) := by
  obtain ⟨M, hM⟩ := held
  obtain ⟨η, l, hη, hl, ha⟩ := some
  have star' : Tendsto (fun n : ℕ => (∑ k ∈ S n, (q n k - z k) ^ 2) / n) atTop (𝓝 0) := star.congr fun n => by congr 1; exact sum_congr rfl fun k _ => by ring
  have between : ∀ᶠ n : ℕ in atTop, η * l ^ 2 ≤ (∑ k ∈ S n, z k ^ 2) / n ∧ (∑ k ∈ S n, z k ^ 2) / n ≤ M := by
    filter_upwards [ha, hM, eventually_gt_atTop 0] with n a m n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    refine ⟨?_, by rwa [div_le_iff₀ n0']⟩
    rw [le_div_iff₀ n0']
    have : ∑ _k ∈ (S n).filter (fun k => l ≤ z k), l ^ 2 ≤ ∑ k ∈ S n, z k ^ 2 :=
      (sum_le_sum fun k hk => pow_le_pow_left₀ hl.le (Finset.mem_filter.1 hk).2 2).trans (sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => sq_nonneg _)
    rw [sum_const, nsmul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_right a (sq_nonneg l)]
  have sch : ∀ᶠ n : ℕ in atTop, ((∑ k ∈ S n, z k * (q n k - z k)) / n) ^ 2 ≤ (∑ k ∈ S n, z k ^ 2) / n * ((∑ k ∈ S n, (q n k - z k) ^ 2) / n) := .of_forall fun n => by
    rw [div_pow, div_mul_div_comm, ← pow_two]; exact div_le_div_of_nonneg_right (sum_mul_sq_le_sq_mul_sq _ _ _) (sq_nonneg _)
  obtain ⟨r1, r2, r3⟩ := ratios_one (by positivity) between sch star'
  have e1 : ∀ n, ∑ k ∈ S n, q n k * z k = ∑ k ∈ S n, z k ^ 2 + ∑ k ∈ S n, z k * (q n k - z k) := fun n => by rw [← sum_add_distrib]; exact sum_congr rfl fun k _ => by ring
  have e2 : ∀ n, ∑ k ∈ S n, q n k ^ 2 = ∑ k ∈ S n, z k ^ 2 + 2 * ∑ k ∈ S n, z k * (q n k - z k) + ∑ k ∈ S n, (q n k - z k) ^ 2 := fun n => by
    rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]; exact sum_congr rfl fun k _ => by ring
  constructor
  · have t := (r1.inv₀ one_ne_zero).const_mul b
    rw [inv_one, mul_one] at t
    refine t.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    rw [(pivot_ray hb z (q n)).1, e1, (over_same (y := 0) n0').1, inv_div]
  · have t := r2.const_mul b
    rw [mul_one] at t
    refine t.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    rw [(pivot_ray hb z (q n)).2, e1, e2, (over_same n0').2]

end Surpyval.OtherMeasuresLine

#print axioms Surpyval.OtherMeasuresLine.line_to_truth
#print axioms Surpyval.OtherMeasuresLine.ray_to_truth
