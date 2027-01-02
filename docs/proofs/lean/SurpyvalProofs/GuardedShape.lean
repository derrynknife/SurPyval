import SurpyvalProofs.OneWayWeibull

/-!
# The Weibull shape by factors, with two ends to fall back on

Theorem 7 of `docs/proofs/weibull_direct_looks.rst`: failures at known ages and units still running. Two numbers `l ≤ b* ≤ c` are kept. A *look* at a shape `b` takes the sums over the data once. It gives
`b U(b) - 1` (`lookOff`), which has the sign of `b - b*`, so `b` takes the place of one of the ends. The next shape is a factor times `b`, if that is between the ends and the look's error is at
most half of that of the last look from which a factor was taken; and else the geometric mean of the ends (`Look.next`).

Nothing is asked of the factor: `F` is any function. So the theorems hold for Newton's factor, Halley's, or any other.

* `guarded_converges`: from any start between the ends the shapes go to the best one, always.
* `mean_halves`, `factor_halves`: what each look gains.
* `guarded_looks`: how many looks are needed at most until the error is at most `eps`; with the page's numbers, `guarded_looks_page`.
* `product_bound`: the page's upper end, by Lambert's function.
-/

open Real Set Filter Topology Finset

namespace Surpyval

variable {ι : Type*}

/-- `b U(b) - 1`, the error that a look gives. -/
noncomputable def lookOff (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := b * meanU S n u b - 1

/-- What is known before a look: the two ends, the shape to look at, and the size of the error at the last look from which a factor was taken (`⊤` if there was none). -/
structure Look where
  l : ℝ
  c : ℝ
  b : ℝ
  e : WithTop ℝ

/-- The ends after the look. -/
noncomputable def Look.left (S : Finset ι) (n u : ι → ℝ) (s : Look) : ℝ := if lookOff S n u s.b ≤ 0 then s.b else s.l
noncomputable def Look.right (S : Finset ι) (n u : ι → ℝ) (s : Look) : ℝ := if lookOff S n u s.b ≤ 0 then s.c else s.b

/-- When a factor is taken: the mean `U` is above 0, the shape it leads to is between the ends, and the error is at most half of that of the last look from which one was taken. -/
def Look.TakesFactor (S : Finset ι) (n u : ι → ℝ) (F : ℝ → ℝ) (s : Look) : Prop :=
  0 < meanU S n u s.b ∧ s.left S n u < F s.b ∧ F s.b < s.right S n u ∧ ((2 * |lookOff S n u s.b| : ℝ) : WithTop ℝ) ≤ s.e

open Classical in
/-- One look, and where the next one is. -/
noncomputable def Look.next (S : Finset ι) (n u : ι → ℝ) (F : ℝ → ℝ) (s : Look) : Look :=
  if s.TakesFactor S n u F then ⟨s.left S n u, s.right S n u, F s.b, (|lookOff S n u s.b| : ℝ)⟩
  else ⟨s.left S n u, s.right S n u, √(s.left S n u * s.right S n u), s.e⟩

/-- The looks, from the ends `l0`, `c0` and the start `b0`. -/
noncomputable def looks (S : Finset ι) (n u : ι → ℝ) (F : ℝ → ℝ) (l0 c0 b0 : ℝ) (k : ℕ) : Look := (Look.next S n u F)^[k] ⟨l0, c0, b0, ⊤⟩

/-- The width of the bracket, on the log scale. -/
noncomputable def Look.width (s : Look) : ℝ := log s.c - log s.l

section Guarded

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hM : ∃ i ∈ S, 0 < u i) {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0)

include hn hM hbs hroot

/-- The sign of the error says on which side of the best shape the look was. -/
lemma lookOff_side {b : ℝ} (hb : 0 < b) : (lookOff S n u b ≤ 0 → b ≤ bs) ∧ (0 < lookOff S n u b → bs ≤ b) := by
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := hM; exact ⟨i, hi⟩
  have e := meanU_root hn hM hbs hroot
  unfold lookOff
  constructor
  · intro h
    by_contra hcon
    have hlt := not_le.mp hcon
    have k := meanU_mono hn (u := u) hS hlt.le
    rw [e] at k
    have k2 := mul_le_mul_of_nonneg_left k hb.le
    have : 1 < b * (1 / bs) := by rw [mul_one_div, one_lt_div hbs]; exact hlt
    linarith
  · intro h
    by_contra hcon
    have hlt := not_le.mp hcon
    have k := meanU_mono hn (u := u) hS hlt.le
    rw [e] at k
    have k2 := mul_le_mul_of_nonneg_left k hb.le
    have : b * (1 / bs) < 1 := by rw [mul_one_div, div_lt_one hbs]; exact hlt
    linarith

/-- The best shape is between the ends, and so is the look. -/
def Look.Holds (bs : ℝ) (s : Look) : Prop := 0 < s.l ∧ s.l ≤ bs ∧ bs ≤ s.c ∧ s.l ≤ s.b ∧ s.b ≤ s.c

lemma ends_hold {s : Look} (h : s.Holds bs) : 0 < s.left S n u ∧ s.left S n u ≤ bs ∧ bs ≤ s.right S n u ∧ s.l ≤ s.left S n u ∧ s.right S n u ≤ s.c ∧
    s.left S n u ≤ s.b ∧ s.b ≤ s.right S n u ∧ (s.b = s.left S n u ∨ s.b = s.right S n u) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  have hb := h1.trans_le h4
  obtain ⟨a1, a2⟩ := lookOff_side hn hM hbs hroot hb
  unfold Look.left Look.right
  split_ifs with h
  · exact ⟨hb, a1 h, h3, h4, le_rfl, le_rfl, h5, Or.inl rfl⟩
  · exact ⟨h1, h2, a2 (not_le.mp h), le_rfl, h5, h4, le_rfl, Or.inr rfl⟩

omit hn hM hbs hroot in
lemma next_ends (F : ℝ → ℝ) (s : Look) : (s.next S n u F).l = s.left S n u ∧ (s.next S n u F).c = s.right S n u := by
  unfold Look.next; split_ifs <;> exact ⟨rfl, rfl⟩

omit hn hM hbs hroot in
lemma mean_between {l c : ℝ} (hl : 0 < l) (hlc : l ≤ c) : l ≤ √(l * c) ∧ √(l * c) ≤ c := by
  constructor
  · exact le_sqrt_of_sq_le (by nlinarith)
  · exact sqrt_le_iff.mpr ⟨hl.le.trans hlc, by nlinarith⟩

lemma next_holds (F : ℝ → ℝ) {s : Look} (h : s.Holds bs) : (s.next S n u F).Holds bs := by
  obtain ⟨h1, h2, h3, -⟩ := ends_hold hn hM hbs hroot h
  unfold Look.next Look.Holds
  split_ifs with ht
  · exact ⟨h1, h2, h3, ht.2.1.le, ht.2.2.1.le⟩
  · obtain ⟨m1, m2⟩ := mean_between h1 (h2.trans h3)
    exact ⟨h1, h2, h3, m1, m2⟩

omit hn hM hbs hroot in
lemma width_nonneg {s : Look} (h : s.Holds bs) : 0 ≤ s.width := sub_nonneg.mpr (log_le_log h.1 (h.2.1.trans h.2.2.1))

lemma next_width (F : ℝ → ℝ) {s : Look} (h : s.Holds bs) : (s.next S n u F).width ≤ s.width := by
  obtain ⟨h1, h2, h3, h4, h5, -⟩ := ends_hold hn hM hbs hroot h
  obtain ⟨e1, e2⟩ := next_ends (S := S) (n := n) (u := u) F s
  unfold Look.width
  rw [e1, e2]
  exact sub_le_sub (log_le_log (hbs.trans_le h3) h5) (log_le_log h.1 h4)

/-- **The look at a mean halves the bracket** (on the log scale). -/
theorem mean_halves (F : ℝ → ℝ) {s : Look} (h : s.Holds bs) (ht : ¬s.TakesFactor S n u F) :
    ((s.next S n u F).next S n u F).width ≤ (s.next S n u F).width / 2 := by
  have h' := next_holds hn hM hbs hroot F h
  obtain ⟨k1, k2, k3, -⟩ := ends_hold hn hM hbs hroot h
  obtain ⟨e1, e2⟩ := next_ends (S := S) (n := n) (u := u) F s
  obtain ⟨f1, f2⟩ := next_ends (S := S) (n := n) (u := u) F (s.next S n u F)
  have eb : (s.next S n u F).b = √(s.left S n u * s.right S n u) := by unfold Look.next; rw [ite_eq_right ht]
  have hc := k1.trans_le (k2.trans k3)
  have elog : log (s.next S n u F).b = (log (s.left S n u) + log (s.right S n u)) / 2 := by
    rw [eb, log_sqrt (mul_pos k1 hc).le, log_mul k1.ne' hc.ne']
  unfold Look.width
  by_cases hside : lookOff S n u (s.next S n u F).b ≤ 0
  · have g1 : (s.next S n u F).left S n u = (s.next S n u F).b := by unfold Look.left; rw [ite_eq_left hside]
    have g2 : (s.next S n u F).right S n u = (s.next S n u F).c := by unfold Look.right; rw [ite_eq_left hside]
    rw [f1, f2, g1, g2, elog, e1, e2]; linarith
  · have g1 : (s.next S n u F).left S n u = (s.next S n u F).l := by unfold Look.left; rw [ite_eq_right hside]
    have g2 : (s.next S n u F).right S n u = (s.next S n u F).b := by unfold Look.right; rw [ite_eq_right hside]
    rw [f1, f2, g1, g2, elog, e1, e2]; linarith

omit hn hM hbs hroot in
/-- **A factor is taken only if the error has halved** since the last look from which one was taken; and this look's error is then kept. -/
theorem factor_halves (F : ℝ → ℝ) {s : Look} (ht : s.TakesFactor S n u F) :
    ((2 * |lookOff S n u s.b| : ℝ) : WithTop ℝ) ≤ s.e ∧ (s.next S n u F).e = (|lookOff S n u s.b| : ℝ) :=
  ⟨ht.2.2.2, by unfold Look.next; rw [ite_eq_left ht]⟩

/-! ## The looks one after the other -/

variable (F : ℝ → ℝ) {l0 c0 b0 : ℝ} (hl0 : 0 < l0) (hl : l0 ≤ bs) (hc : bs ≤ c0) (hb0 : b0 ∈ Set.Icc l0 c0)

omit hn hM hbs hroot in
lemma looks_succ (k : ℕ) : looks S n u F l0 c0 b0 (k + 1) = (looks S n u F l0 c0 b0 k).next S n u F := Function.iterate_succ_apply' _ _ _

include hl0 hl hc hb0

lemma looks_hold (k : ℕ) : (looks S n u F l0 c0 b0 k).Holds bs := by
  induction k with
  | zero => exact ⟨hl0, hl, hc, hb0.1, hb0.2⟩
  | succ k ih => rw [looks_succ]; exact next_holds hn hM hbs hroot F ih

open Classical in
/-- how many of the first `k` looks were followed by a factor, and by a mean -/
noncomputable def factorsIn (S : Finset ι) (n u : ι → ℝ) (F : ℝ → ℝ) (l0 c0 b0 : ℝ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => factorsIn S n u F l0 c0 b0 k + if (looks S n u F l0 c0 b0 k).TakesFactor S n u F then 1 else 0

open Classical in
noncomputable def meansIn (S : Finset ι) (n u : ι → ℝ) (F : ℝ → ℝ) (l0 c0 b0 : ℝ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => meansIn S n u F l0 c0 b0 k + if (looks S n u F l0 c0 b0 k).TakesFactor S n u F then 0 else 1

omit hn hM hbs hroot hl0 hl hc hb0 in
lemma counts_succ (k : ℕ) : ((looks S n u F l0 c0 b0 k).TakesFactor S n u F → factorsIn S n u F l0 c0 b0 (k + 1) = factorsIn S n u F l0 c0 b0 k + 1 ∧
      meansIn S n u F l0 c0 b0 (k + 1) = meansIn S n u F l0 c0 b0 k) ∧
    (¬(looks S n u F l0 c0 b0 k).TakesFactor S n u F → factorsIn S n u F l0 c0 b0 (k + 1) = factorsIn S n u F l0 c0 b0 k ∧
      meansIn S n u F l0 c0 b0 (k + 1) = meansIn S n u F l0 c0 b0 k + 1) := by
  constructor <;> intro h <;> simp [factorsIn, meansIn, h]

omit hn hM hbs hroot hl0 hl hc hb0 in
lemma counts_add (k : ℕ) : factorsIn S n u F l0 c0 b0 k + meansIn S n u F l0 c0 b0 k = k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨h1, h2⟩ := counts_succ (S := S) (n := n) (u := u) F (l0 := l0) (c0 := c0) (b0 := b0) k
    by_cases ht : (looks S n u F l0 c0 b0 k).TakesFactor S n u F
    · rw [(h1 ht).1, (h1 ht).2]; omega
    · rw [(h2 ht).1, (h2 ht).2]; omega

/-- After each look the bracket is at most the first one halved as often as a mean was taken before. -/
lemma width_means (k : ℕ) : (looks S n u F l0 c0 b0 (k + 1)).width ≤ (log c0 - log l0) / 2 ^ meansIn S n u F l0 c0 b0 k := by
  have H := looks_hold hn hM hbs hroot F hl0 hl hc hb0
  induction k with
  | zero =>
    rw [looks_succ]
    have := next_width hn hM hbs hroot F (H 0)
    simpa [meansIn, looks, Look.width] using this
  | succ k ih =>
    unfold meansIn
    split_ifs with ht
    · rw [add_zero, looks_succ]
      exact (next_width hn hM hbs hroot F (H (k + 1))).trans ih
    · have := mean_halves hn hM hbs hroot F (H k) ht
      rw [← looks_succ, ← looks_succ] at this
      refine this.trans ?_
      rw [pow_succ, ← div_div]
      linarith

/-- With `B` an upper bound of the errors from which a factor is taken: the last such error is at most `B`, halved as often as a factor was taken after the first. -/
lemma e_le {B : ℝ} (hB : ∀ b, l0 ≤ b → b ≤ c0 → 0 < meanU S n u b → |lookOff S n u b| ≤ B) (k : ℕ) (hj : 0 < factorsIn S n u F l0 c0 b0 k) :
    ∃ i < k, (looks S n u F l0 c0 b0 k).e = (|lookOff S n u (looks S n u F l0 c0 b0 i).b| : ℝ) ∧
      |lookOff S n u (looks S n u F l0 c0 b0 i).b| * 2 ^ factorsIn S n u F l0 c0 b0 k ≤ 2 * B := by
  have H := looks_hold hn hM hbs hroot F hl0 hl hc hb0
  have inside : ∀ k, l0 ≤ (looks S n u F l0 c0 b0 k).l ∧ (looks S n u F l0 c0 b0 k).c ≤ c0 := fun k => by
    induction k with
    | zero => exact ⟨le_rfl, le_rfl⟩
    | succ k ih =>
      obtain ⟨-, -, -, h4, h5, -⟩ := ends_hold hn hM hbs hroot (H k)
      obtain ⟨e1, e2⟩ := next_ends (S := S) (n := n) (u := u) F (looks S n u F l0 c0 b0 k)
      rw [looks_succ, e1, e2]; exact ⟨ih.1.trans h4, h5.trans ih.2⟩
  induction k with
  | zero => simp [factorsIn] at hj
  | succ k ih =>
    by_cases ht : (looks S n u F l0 c0 b0 k).TakesFactor S n u F
    · obtain ⟨g1, g2⟩ := factor_halves F ht
      refine ⟨k, k.lt_succ_self, by rw [looks_succ]; exact g2, ?_⟩
      have ef := ((counts_succ (S := S) (n := n) (u := u) F (l0 := l0) (c0 := c0) (b0 := b0) k).1 ht).1
      rw [ef]
      rcases Nat.eq_zero_or_pos (factorsIn S n u F l0 c0 b0 k) with h0 | h0
      · rw [h0]
        have := hB _ ((inside k).1.trans (H k).2.2.2.1) ((H k).2.2.2.2.trans (inside k).2) ht.1
        simp only [zero_add, pow_one]; linarith
      · obtain ⟨i, -, h1, h2⟩ := ih h0
        rw [h1] at g1
        have g1 := WithTop.coe_le_coe.mp g1
        have p : (0:ℝ) < 2 ^ factorsIn S n u F l0 c0 b0 k := by positivity
        rw [pow_succ]
        nlinarith [mul_le_mul_of_nonneg_right g1 p.le]
    · have ef := ((counts_succ (S := S) (n := n) (u := u) F (l0 := l0) (c0 := c0) (b0 := b0) k).2 ht).1
      rw [ef] at hj ⊢
      obtain ⟨i, hi, h1, h2⟩ := ih hj
      refine ⟨i, hi.trans k.lt_succ_self, ?_, h2⟩
      rw [looks_succ]; unfold Look.next; rw [ite_eq_right ht]; exact h1

/-- **Theorem 7, that it always converges**, whatever the factor is: the shapes looked at go to the best one, from any start between two ends with the best shape between them. -/
theorem guarded_converges : Tendsto (fun k => (looks S n u F l0 c0 b0 k).b) atTop (𝓝 bs) := by
  have H := looks_hold hn hM hbs hroot F hl0 hl hc hb0
  have mono : Monotone (meansIn S n u F l0 c0 b0) := monotone_nat_of_le_succ fun k => by
    show _ ≤ _ + _; exact Nat.le_add_right _ _
  by_cases hinf : ∀ m, ∃ k, m ≤ meansIn S n u F l0 c0 b0 k
  · -- the bracket closes
    have w : Tendsto (fun k => (looks S n u F l0 c0 b0 (k + 1)).width) atTop (𝓝 0) := by
      have h1 : Tendsto (fun k => (log c0 - log l0) / 2 ^ meansIn S n u F l0 c0 b0 k) atTop (𝓝 0) :=
        ((tendsto_pow_atTop_atTop_of_one_lt (one_lt_two (α := ℝ))).comp (tendsto_atTop_atTop_of_monotone mono hinf)).const_div_atTop _
      exact squeeze_zero (fun k => width_nonneg (H (k + 1))) (width_means hn hM hbs hroot F hl0 hl hc hb0) h1
    have lg : Tendsto (fun k => log (looks S n u F l0 c0 b0 (k + 1)).b) atTop (𝓝 (log bs)) := by
      rw [tendsto_iff_dist_tendsto_zero]
      refine squeeze_zero (fun _ => dist_nonneg) (fun k => ?_) w
      obtain ⟨h1, h2, h3, h4, h5⟩ := H (k + 1)
      have a1 := log_le_log h1 h2
      have a2 := log_le_log hbs h3
      have a3 := log_le_log h1 h4
      have a4 := log_le_log (h1.trans_le h4) h5
      rw [Real.dist_eq, abs_le]; unfold Look.width
      constructor <;> linarith
    have := (continuous_exp.tendsto _).comp lg
    rw [exp_log hbs] at this
    refine (tendsto_add_atTop_iff_nat 1).mp (this.congr fun k => ?_)
    exact exp_log ((H (k + 1)).1.trans_le (H (k + 1)).2.2.2.1)
  · -- from some look on only factors are taken, and each time the error has halved
    push Not at hinf
    obtain ⟨m, hm⟩ := hinf
    obtain ⟨K, hK⟩ : ∃ K, ∀ k, K ≤ k → (looks S n u F l0 c0 b0 k).TakesFactor S n u F := by
      by_contra hcon
      push Not at hcon
      have : ∀ m, ∃ k, m ≤ meansIn S n u F l0 c0 b0 k := fun m => by
        induction m with
        | zero => exact ⟨0, Nat.zero_le _⟩
        | succ m ih =>
          obtain ⟨k, hk⟩ := ih
          obtain ⟨k', hk', ht⟩ := hcon k
          refine ⟨k' + 1, ?_⟩
          rw [((counts_succ (S := S) (n := n) (u := u) F (l0 := l0) (c0 := c0) (b0 := b0) k').2 ht).2]
          exact Nat.succ_le_succ (hk.trans (mono hk'))
      obtain ⟨k, hk⟩ := this m
      exact absurd hk (not_le.mpr (hm k))
    set x : ℕ → ℝ := fun j => |lookOff S n u (looks S n u F l0 c0 b0 (K + j)).b| with hx
    have half : ∀ j, x (j + 1) ≤ x j / 2 := fun j => by
      have h1 := (factor_halves F (hK (K + j) (Nat.le_add_right _ _))).2
      have h2 := (factor_halves F (hK (K + (j + 1)) (Nat.le_add_right _ _))).1
      rw [← looks_succ, show K + j + 1 = K + (j + 1) from rfl] at h1
      rw [h1] at h2
      have h2 := WithTop.coe_le_coe.mp h2
      simp only [hx]; linarith
    have geo : ∀ j, x j ≤ x 0 * (1 / 2) ^ j := fun j => by
      induction j with
      | zero => simp
      | succ j ih => have := half j; rw [pow_succ]; linarith
    have x0 : Tendsto x atTop (𝓝 0) := squeeze_zero (fun j => abs_nonneg _) geo (by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)).const_mul (x 0))
    have lim : Tendsto (fun j => (looks S n u F l0 c0 b0 (K + j)).b) atTop (𝓝 bs) := by
      rw [tendsto_iff_dist_tendsto_zero]
      refine squeeze_zero (fun _ => dist_nonneg) (fun j => ?_) (by simpa using x0.const_mul bs)
      have hb := (H (K + j)).1.trans_le (H (K + j)).2.2.2.1
      have k1 := look_error hn hM hbs hroot hb
      have e : (looks S n u F l0 c0 b0 (K + j)).b - bs = bs * ((looks S n u F l0 c0 b0 (K + j)).b / bs - 1) := by field_simp
      rw [Real.dist_eq, e, abs_mul, abs_of_pos hbs]
      exact mul_le_mul_of_nonneg_left k1 hbs.le
    refine (tendsto_add_atTop_iff_nat K).mp (lim.congr fun j => by rw [add_comm])

/-- **How many looks at most**, until one has an error of at most `eps`. `B` bounds the errors from which a factor is taken, and `D` how fast the error moves with the log of the shape. -/
theorem guarded_looks {B D eps : ℝ} (heps : 0 < eps) (hBe : eps ≤ B) (hB : ∀ b, l0 ≤ b → b ≤ c0 → 0 < meanU S n u b → |lookOff S n u b| ≤ B)
    (hD0 : 0 ≤ D) (hD : ∀ b, l0 ≤ b → b ≤ c0 → |lookOff S n u b| ≤ D * |log b - log bs|) :
    ∃ k : ℕ, |lookOff S n u (looks S n u F l0 c0 b0 k).b| ≤ eps ∧
      (k : ℝ) + 1 ≤ 3 + logb 2 (B / eps) + logb 2 (max 1 (D * (log c0 - log l0) / eps)) := by
  classical
  have H := looks_hold hn hM hbs hroot F hl0 hl hc hb0
  have inside : ∀ k, l0 ≤ (looks S n u F l0 c0 b0 k).l ∧ (looks S n u F l0 c0 b0 k).c ≤ c0 := fun k => by
    induction k with
    | zero => exact ⟨le_rfl, le_rfl⟩
    | succ k ih =>
      obtain ⟨-, -, -, h4, h5, -⟩ := ends_hold hn hM hbs hroot (H k)
      obtain ⟨e1, e2⟩ := next_ends (S := S) (n := n) (u := u) F (looks S n u F l0 c0 b0 k)
      rw [looks_succ, e1, e2]; exact ⟨ih.1.trans h4, h5.trans ih.2⟩
  have L1 : 0 ≤ logb 2 (B / eps) := logb_nonneg one_lt_two ((one_le_div heps).mpr hBe)
  have L2 : 0 ≤ logb 2 (max 1 (D * (log c0 - log l0) / eps)) := logb_nonneg one_lt_two (le_max_left _ _)
  -- while all errors are above `eps`
  have few : ∀ k, (∀ j ≤ k, eps < |lookOff S n u (looks S n u F l0 c0 b0 j).b|) →
      (k : ℝ) ≤ 1 + logb 2 (B / eps) + logb 2 (max 1 (D * (log c0 - log l0) / eps)) := by
    intro k hk
    have cnt := counts_add (S := S) (n := n) (u := u) F (l0 := l0) (c0 := c0) (b0 := b0) k
    have cnt' : (k : ℝ) = factorsIn S n u F l0 c0 b0 k + meansIn S n u F l0 c0 b0 k := by exact_mod_cast cnt.symm
    have f1 : (factorsIn S n u F l0 c0 b0 k : ℝ) ≤ 1 + logb 2 (B / eps) := by
      rcases Nat.eq_zero_or_pos (factorsIn S n u F l0 c0 b0 k) with h0 | h0
      · rw [h0]; push_cast; linarith
      · obtain ⟨i, hi, -, h2⟩ := e_le hn hM hbs hroot F hl0 hl hc hb0 hB k h0
        have p : (0:ℝ) < 2 ^ factorsIn S n u F l0 c0 b0 k := by positivity
        have k1 : (2:ℝ) ^ factorsIn S n u F l0 c0 b0 k ≤ 2 * (B / eps) := by
          rw [← mul_div_assoc, le_div_iff₀ heps]
          nlinarith [mul_le_mul_of_nonneg_right (hk i hi.le).le p.le]
        have k2 := logb_le_logb_of_le one_lt_two p k1
        rw [logb_pow, logb_self_eq_one one_lt_two, mul_one, logb_mul two_ne_zero (div_pos (heps.trans_le hBe) heps).ne', logb_self_eq_one one_lt_two] at k2
        exact k2
    have f2 : (meansIn S n u F l0 c0 b0 k : ℝ) ≤ logb 2 (max 1 (D * (log c0 - log l0) / eps)) := by
      have hw := width_means hn hM hbs hroot F hl0 hl hc hb0 k
      obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8⟩ := ends_hold hn hM hbs hroot (H k)
      obtain ⟨e1, e2⟩ := next_ends (S := S) (n := n) (u := u) F (looks S n u F l0 c0 b0 k)
      unfold Look.width at hw
      rw [looks_succ, e1, e2] at hw
      have hbk := (H k).1.trans_le (H k).2.2.2.1
      have near : |log (looks S n u F l0 c0 b0 k).b - log bs| ≤ (log c0 - log l0) / 2 ^ meansIn S n u F l0 c0 b0 k := by
        refine le_trans ?_ hw
        have b1 := log_le_log a1 a2
        have b2 := log_le_log hbs a3
        rcases a8 with a8 | a8
        · rw [a8, abs_le]; constructor <;> linarith
        · rw [a8, abs_le]; constructor <;> linarith
      have k1 := (hk k le_rfl).trans_le ((hD _ ((inside k).1.trans (H k).2.2.2.1) ((H k).2.2.2.2.trans (inside k).2)).trans (mul_le_mul_of_nonneg_left near hD0))
      have p : (0:ℝ) < 2 ^ meansIn S n u F l0 c0 b0 k := by positivity
      have k2 : (2:ℝ) ^ meansIn S n u F l0 c0 b0 k ≤ D * (log c0 - log l0) / eps := by
        rw [← mul_div_assoc, lt_div_iff₀ p] at k1
        rw [le_div_iff₀ heps]; linarith
      have k3 := logb_le_logb_of_le one_lt_two p (k2.trans (le_max_right 1 _))
      rwa [logb_pow, logb_self_eq_one one_lt_two, mul_one] at k3
    rw [cnt']; linarith
  have ex : ∃ k, |lookOff S n u (looks S n u F l0 c0 b0 k).b| ≤ eps := by
    by_contra hcon
    push Not at hcon
    obtain ⟨k, hk⟩ := exists_nat_gt (1 + logb 2 (B / eps) + logb 2 (max 1 (D * (log c0 - log l0) / eps)))
    exact absurd (few k fun j _ => hcon j) (not_le.mpr hk)
  refine ⟨Nat.find ex, Nat.find_spec ex, ?_⟩
  rcases Nat.eq_zero_or_pos (Nat.find ex) with h0 | h0
  · rw [h0]; push_cast; linarith
  · have := few (Nat.find ex - 1) fun j hj => not_le.mp (Nat.find_min ex (by omega))
    rw [Nat.cast_sub h0] at this
    push_cast at this; linarith

end Guarded

/-! ## The page's numbers -/

section Page

variable {S D : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i)

include hn

/-- **Lemma 1 (c).** `B` is `1 + W((N - n_M) / (e n_M))`, with Lambert's `W`: the number from 1 on with `(B - 1) exp (B - 1) = (N - n_M) / (e n_M)`. -/
theorem product_bound {bs : ℝ} (hroot : shapeP S n u bs = 0) {j : ι} (hj : j ∈ S) {B : ℝ} (hB : 1 ≤ B)
    (hW : (B - 1) * exp (B - 1) = (∑ i ∈ S, n i - n j) / (exp 1 * n j)) : bs * u j ≤ B := by
  have hnj := hn j hj
  set w := bs * u j with hw
  have k1 : n j * (exp w * (w - 1)) + n j ≤ ∑ i ∈ S, n i := by
    have e : ∑ i ∈ S, (n i * (exp (bs * u i) * (bs * u i - 1)) + n i) = shapeP S n u bs + ∑ i ∈ S, n i := sum_add_distrib
    rw [hroot, zero_add] at e
    rw [← e]
    exact single_le_sum (f := fun i => n i * (exp (bs * u i) * (bs * u i - 1)) + n i) (fun i hi => by linarith [term_low (u := u) hn hi bs]) hj
  have k2 : exp B * (B - 1) * n j = ∑ i ∈ S, n i - n j := by
    have e : exp B = exp (B - 1) * exp 1 := by rw [← exp_add]; ring_nf
    rw [e]
    have := exp_pos (1:ℝ)
    field_simp at hW
    linarith
  by_contra hcon
  have hlt := not_le.mp hcon
  have k3 : exp B * (B - 1) < exp w * (w - 1) :=
    mul_lt_mul'' (exp_lt_exp.mpr hlt) (by linarith) (exp_pos _).le (by linarith) |>.trans_le le_rfl
  nlinarith [mul_lt_mul_of_pos_right k3 hnj]

variable (hDS : D ⊆ S) (hD : D.Nonempty) (h0 : ∑ i ∈ D, n i * u i = 0) {j : ι} (hj : j ∈ S) (hmax : ∀ i ∈ S, u i ≤ u j) (hu : 0 < u j)

include hj hmax

omit hj in
lemma mean_top (hS : S.Nonempty) (b : ℝ) : meanU S n u b ≤ u j := by
  have E0 : 0 < expSum S n u b := sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) hS
  unfold meanU
  rw [div_le_iff₀ E0]
  unfold expSum1 expSum; rw [mul_sum]
  exact sum_le_sum fun i hi => by
    have := mul_le_mul_of_nonneg_left (hmax i hi) (mul_pos (hn i hi) (exp_pos (b * u i))).le
    linarith

include hDS hD h0 hu

/-- The error moves with the log of the shape at most `3 ν B ^ 2` times as fast, `ν` the number of units to a failure, at shapes up to `B / u j`. -/
lemma lookOff_lip {B nu : ℝ} (hB : 1 ≤ B) (hnu : nu = (∑ i ∈ S, n i) / ∑ i ∈ D, n i) {b b' : ℝ} (hb : 0 < b) (hb' : 0 < b') (h1 : b * u j ≤ B) (h2 : b' * u j ≤ B) :
    |lookOff S n u b - lookOff S n u b'| ≤ 3 * nu * B ^ 2 * |log b - log b'| := by
  have hS : S.Nonempty := ⟨j, hj⟩
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hN : ∑ i ∈ D, n i ≤ ∑ i ∈ S, n i := sum_le_sum_of_subset_of_nonneg hDS fun i hi _ => (hn i hi).le
  have hnu1 : 1 ≤ nu := by rw [hnu, one_le_div hr]; exact hN
  have E0 : ∀ b, 0 < expSum S n u b := fun b => sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) hS
  have d : ∀ t, HasDerivAt (fun t => lookOff S n u (exp t)) (exp t * meanU S n u (exp t) + exp t ^ 2 *
      ((expSum2 S n u (exp t) * expSum S n u (exp t) - expSum1 S n u (exp t) * expSum1 S n u (exp t)) / expSum S n u (exp t) ^ 2)) t := fun t => by
    have dU := (hasDeriv_expSum1 (S := S) (n := n) (u := u) (exp t)).div (hasDeriv_expSum (exp t)) (E0 (exp t)).ne'
    have := ((hasDerivAt_exp t).mul (HasDerivAt.comp t dU (hasDerivAt_exp t))).sub_const 1
    refine this.congr_deriv ?_
    simp only [Function.comp, Pi.div_apply, meanU]; ring
  have bound : ∀ t ∈ Set.Iic (log (B / u j)), ‖exp t * meanU S n u (exp t) + exp t ^ 2 *
      ((expSum2 S n u (exp t) * expSum S n u (exp t) - expSum1 S n u (exp t) * expSum1 S n u (exp t)) / expSum S n u (exp t) ^ 2)‖ ≤ 3 * nu * B ^ 2 := by
    intro t ht
    have hB0 : 0 < B := by linarith
    have htB : exp t * u j ≤ B := by
      have := exp_le_exp.mpr (show t ≤ log (B / u j) from ht)
      rwa [exp_log (div_pos hB0 hu), le_div_iff₀ hu] at this
    have hp := exp_pos t
    generalize exp t = b at htB hp ⊢
    have hE := E0 b
    -- the second moment
    have sec : b ^ 2 * expSum2 S n u b ≤ (B ^ 2 + 0.6 * nu) * expSum S n u b := by
      have term : ∀ i ∈ S, b ^ 2 * (n i * (u i ^ 2 * exp (b * u i))) ≤ B ^ 2 * (n i * exp (b * u i)) + 0.6 * n i := by
        intro i hi
        have hni := hn i hi
        have hvB : b * u i ≤ B := (mul_le_mul_of_nonneg_left (hmax i hi) hp.le).trans htB
        have e : b ^ 2 * (n i * (u i ^ 2 * exp (b * u i))) = n i * ((b * u i) ^ 2 * exp (b * u i)) := by ring
        rw [e]
        generalize b * u i = v at hvB ⊢
        have hv := exp_pos v
        have : v ^ 2 * exp v ≤ B ^ 2 * exp v + 0.6 := by
          rcases le_total 0 v with h | h
          · nlinarith [mul_le_mul_of_nonneg_right (pow_le_pow_left₀ h hvB 2) hv.le]
          · have k1 := add_one_le_exp (-v / 2 - 1)
            have k2 := pow_le_pow_left₀ (show 0 ≤ -v / 2 by linarith) (show -v / 2 ≤ exp (-v / 2 - 1) by linarith) 2
            rw [← exp_natCast_mul] at k2
            have k3 := mul_le_mul_of_nonneg_right k2 hv.le
            have k4 : exp (((2:ℕ):ℝ) * (-v / 2 - 1)) * exp v = exp (-2) := by rw [← exp_add]; congr 1; push_cast; ring
            have k5 : exp (-2:ℝ) ≤ 0.15 := by dyadic_interval [prec := 60]
            rw [k4] at k3
            nlinarith [mul_nonneg (sq_nonneg B) hv.le]
        nlinarith
      have k := sum_le_sum term
      rw [← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum] at k
      change b ^ 2 * expSum2 S n u b ≤ B ^ 2 * expSum S n u b + 0.6 * ∑ i ∈ S, n i at k
      -- the failures alone keep the sum from being small
      have low : ∑ i ∈ D, n i ≤ expSum S n u b := by
        have k1 : ∑ i ∈ D, n i * (b * u i + 1) ≤ ∑ i ∈ D, n i * exp (b * u i) := sum_le_sum fun i hi =>
          mul_le_mul_of_nonneg_left (add_one_le_exp _) (hn i (hDS hi)).le
        have k2 : ∑ i ∈ D, n i * (b * u i + 1) = b * ∑ i ∈ D, n i * u i + ∑ i ∈ D, n i := by
          rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
        rw [k2, h0, mul_zero, zero_add] at k1
        exact k1.trans (sum_le_sum_of_subset_of_nonneg hDS fun i hi _ => (mul_pos (hn i hi) (exp_pos _)).le)
      have k3 : ∑ i ∈ S, n i ≤ nu * expSum S n u b := by
        have : ∑ i ∈ S, n i = nu * ∑ i ∈ D, n i := by rw [hnu, div_mul_cancel₀ _ hr.ne']
        rw [this]; exact mul_le_mul_of_nonneg_left low (by linarith)
      linarith
    have top := mean_top hn hmax hS b
    have m1 : b * meanU S n u b ≤ B := (mul_le_mul_of_nonneg_left top hp.le).trans htB
    have var : (expSum2 S n u b * expSum S n u b - expSum1 S n u b * expSum1 S n u b) / expSum S n u b ^ 2 =
        expSum2 S n u b / expSum S n u b - meanU S n u b ^ 2 := by unfold meanU; field_simp
    have s2 : b ^ 2 * (expSum2 S n u b / expSum S n u b) ≤ B ^ 2 + 0.6 * nu := by
      rw [← mul_div_assoc, div_le_iff₀ hE]; exact sec
    have var0 : meanU S n u b ^ 2 ≤ expSum2 S n u b / expSum S n u b := by
      have k : expSum1 S n u b ^ 2 ≤ expSum S n u b * expSum2 S n u b :=
        sum_sq_le_sum_mul_sum_of_sq_le_mul S (fun i hi => (mul_pos (hn i hi) (exp_pos _)).le)
          (fun i hi => mul_nonneg (hn i hi).le (mul_nonneg (sq_nonneg _) (exp_pos _).le)) fun i _ => le_of_eq (by ring)
      unfold meanU
      rw [div_pow, div_le_div_iff₀ (pow_pos hE 2) hE]
      nlinarith [mul_le_mul_of_nonneg_right k hE.le]
    rw [var, mul_sub, Real.norm_eq_abs, abs_le]
    have q1 : (b * meanU S n u b) ^ 2 ≤ b ^ 2 * (expSum2 S n u b / expSum S n u b) := by
      rw [mul_pow]; exact mul_le_mul_of_nonneg_left var0 (sq_nonneg b)
    have q2 : nu ≤ nu * B ^ 2 := le_mul_of_one_le_right (by linarith) (one_le_pow₀ hB)
    have q3 : B ^ 2 ≤ nu * B ^ 2 := le_mul_of_one_le_left (sq_nonneg B) hnu1
    have q4 : B ≤ B ^ 2 := by nlinarith
    rw [← mul_pow]
    generalize b * meanU S n u b = y at *
    constructor
    · nlinarith [sq_nonneg (y + 1)]
    · nlinarith [sq_nonneg y]
  have hB0 : 0 < B := by linarith
  have mem : ∀ b, 0 < b → b * u j ≤ B → log b ∈ Set.Iic (log (B / u j)) := fun b hb h => log_le_log hb ((le_div_iff₀ hu).mpr h)
  have k := (convex_Iic (log (B / u j))).norm_image_sub_le_of_norm_hasDerivWithin_le (fun t _ => (d t).hasDerivWithinAt) bound (mem b' hb' h2) (mem b hb h1)
  rw [exp_log hb, exp_log hb', Real.norm_eq_abs, Real.norm_eq_abs] at k
  exact k

/-- **Theorem 7, how many looks at most** until the error is at most `1 / (128 ν B)`, with the page's ends `1 / M` and `B / M`. (There the page goes on with the factors alone.) -/
theorem guarded_looks_page {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0) (F : ℝ → ℝ) {B nu b0 : ℝ} (hB : 1 ≤ B)
    (hW : (B - 1) * exp (B - 1) = (∑ i ∈ S, n i - n j) / (exp 1 * n j)) (hnu : nu = (∑ i ∈ S, n i) / ∑ i ∈ D, n i)
    (hb0 : b0 ∈ Set.Icc (1 / u j) (B / u j)) :
    ∃ k : ℕ, |lookOff S n u (looks S n u F (1 / u j) (B / u j) b0 k).b| ≤ 1 / (128 * nu * B) ∧
      (k : ℝ) + 1 ≤ 3 + logb 2 (128 * nu * B ^ 2) + logb 2 (max 1 (384 * nu ^ 2 * B ^ 3 * log B)) := by
  have hM : ∃ i ∈ S, 0 < u i := ⟨j, hj, hu⟩
  have hB0 : 0 < B := by linarith
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hnu1 : 1 ≤ nu := by rw [hnu, one_le_div hr]; exact sum_le_sum_of_subset_of_nonneg hDS fun i hi _ => (hn i hi).le
  have hnu0 : 0 < nu := by linarith
  have hbB := product_bound hn hroot hj hB hW
  have eps0 : 0 < 1 / (128 * nu * B) := by positivity
  have l0 : 0 < 1 / u j := one_div_pos.mpr hu
  have zero : lookOff S n u bs = 0 := by
    unfold lookOff; rw [meanU_root hn hM hbs hroot]; field_simp; ring
  obtain ⟨k, h1, h2⟩ := guarded_looks hn hM hbs hroot F l0 (running_bounds hn hM hbs hroot hj hmax).1 ((le_div_iff₀ hu).mpr hbB) hb0
    (B := B) (D := 3 * nu * B ^ 2) eps0 (by
      rw [div_le_iff₀ (by positivity)]
      nlinarith [mul_le_mul hnu1 (one_le_pow₀ hB : 1 ≤ B ^ 2) zero_le_one hnu0.le]) (fun b hb hb' hU => by
      have hbp := l0.trans_le hb
      have t1 := mul_le_mul_of_nonneg_left (mean_top hn hmax ⟨j, hj⟩ b) hbp.le
      have t2 := (le_div_iff₀ hu).mp hb'
      have t3 := mul_pos hbp hU
      unfold lookOff; rw [abs_le]; constructor <;> linarith) (by positivity) (fun b hb hb' => by
      have := lookOff_lip hn hDS hD h0 hj hmax hu hB hnu (l0.trans_le hb) hbs ((le_div_iff₀ hu).mp hb') hbB
      rwa [zero, sub_zero] at this)
  refine ⟨k, h1, h2.trans (le_of_eq ?_)⟩
  have e1 : B / (1 / (128 * nu * B)) = 128 * nu * B ^ 2 := by field_simp
  have e2 : 3 * nu * B ^ 2 * (log (B / u j) - log (1 / u j)) / (1 / (128 * nu * B)) = 384 * nu ^ 2 * B ^ 3 * log B := by
    rw [log_div hB0.ne' hu.ne', log_div one_ne_zero hu.ne', log_one]; field_simp; ring
  rw [e1, e2]

end Page

end Surpyval

#print axioms Surpyval.mean_halves
#print axioms Surpyval.factor_halves
#print axioms Surpyval.guarded_converges
#print axioms Surpyval.guarded_looks
#print axioms Surpyval.product_bound
#print axioms Surpyval.guarded_looks_page
