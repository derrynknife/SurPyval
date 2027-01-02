import SurpyvalProofs.LateLook

/-!
# The search for the shape, with a number of looks known beforehand

Theorems 4 and 5 of `docs/proofs/weibull_direct_late.rst`. Two ends with the best shape between them are kept. A look at a place says on which side of it the best shape is, so one end moves there. The next place is one that is *proposed*,
by whatever means, if it is between the ends and

* the last look has at least halved the range, or
* it has at least halved the size of the error since the last look from which a proposal was taken (or was the first), and this has been the reason fewer than `J` times;

and else the middle (`Hunt.next`). The proposals `P 0`, `P 1`, ... are any numbers at all.

`hunt_width`: after `2 h + 1 + J` looks the range is at most `2 ^ (-h)` of the first. `late_search_start` and `late_search_late`: so the look after them has `q ≤ 1/4`, and from there Newton's steps go to the best shape
(`late_steps_start`, `late_steps_late`). Theorem 4 is `J = 0`, with Newton's places as the proposals.

Places, ends and the middle are on the log scale if some unit was watched from the start: there `f` is `F` at `exp x`.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The rule -/

/-- Before a look: the ends, the place to look at, the size of the error at the last look from which a proposal was taken (`⊤` if none was), and how often the second reason has been used. -/
structure Hunt where
  l : ℝ
  c : ℝ
  x : ℝ
  e : WithTop ℝ
  j : ℕ

section Rule

variable (f s : ℝ → ℝ) (J : ℕ)

/-- The ends after the look. -/
noncomputable def Hunt.left (t : Hunt) : ℝ := if f t.x ≤ 0 then t.x else t.l
noncomputable def Hunt.right (t : Hunt) : ℝ := if f t.x ≤ 0 then t.c else t.x

/-- The look has at least halved the range. -/
def Hunt.Halved (t : Hunt) : Prop := t.right f - t.left f ≤ (t.c - t.l) / 2

/-- One look, and the next place, if `p` is proposed. -/
noncomputable def Hunt.next (p : ℝ) (t : Hunt) : Hunt := by
  classical exact
    if (t.left f < p ∧ p < t.right f) ∧ t.Halved f then ⟨t.left f, t.right f, p, (s t.x : ℝ), t.j⟩
    else if (t.left f < p ∧ p < t.right f) ∧ ((2 * s t.x : ℝ) : WithTop ℝ) ≤ t.e ∧ t.j < J then ⟨t.left f, t.right f, p, (s t.x : ℝ), t.j + 1⟩
    else ⟨t.left f, t.right f, (t.left f + t.right f) / 2, t.e, t.j⟩

/-- The looks, from the ends `l0`, `c0` and the place `x0`, with the proposals `P`. -/
noncomputable def hunt (P : ℕ → ℝ) (l0 c0 x0 : ℝ) : ℕ → Hunt
  | 0 => ⟨l0, c0, x0, ⊤, 0⟩
  | k + 1 => (hunt P l0 c0 x0 k).next f s J (P k)

variable {f s J}

/-- What the rule can do. -/
lemma Hunt.next_cases (p : ℝ) (t : Hunt) : (t.next f s J p).l = t.left f ∧ (t.next f s J p).c = t.right f ∧
    ((t.left f < (t.next f s J p).x ∧ (t.next f s J p).x < t.right f ∧ t.Halved f ∧ (t.next f s J p).j = t.j) ∨
      (t.left f < (t.next f s J p).x ∧ (t.next f s J p).x < t.right f ∧ (t.next f s J p).j = t.j + 1 ∧ t.j < J) ∨
      ((t.next f s J p).x = (t.left f + t.right f) / 2 ∧ (t.next f s J p).j = t.j)) := by
  unfold Hunt.next
  split_ifs with h1 h2
  · exact ⟨rfl, rfl, Or.inl ⟨h1.1.1, h1.1.2, h1.2, rfl⟩⟩
  · exact ⟨rfl, rfl, Or.inr (Or.inl ⟨h2.1.1, h2.1.2, rfl, h2.2.2⟩)⟩
  · exact ⟨rfl, rfl, Or.inr (Or.inr ⟨rfl, rfl⟩)⟩

/-- The look and the root `r` are between the ends. -/
def Hunt.Holds (r : ℝ) (t : Hunt) : Prop := t.l ≤ r ∧ r ≤ t.c ∧ t.l ≤ t.x ∧ t.x ≤ t.c

variable {r : ℝ} (hside : ∀ x, (f x ≤ 0 → x ≤ r) ∧ (0 < f x → r ≤ x))

include hside

lemma Hunt.ends {t : Hunt} (h : t.Holds r) : t.left f ≤ r ∧ r ≤ t.right f ∧ t.l ≤ t.left f ∧ t.right f ≤ t.c := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  unfold Hunt.left Hunt.right
  split_ifs with hf
  · exact ⟨(hside _).1 hf, h2, h3, le_rfl⟩
  · exact ⟨h1, (hside _).2 (not_le.mp hf), le_rfl, h4⟩

lemma Hunt.next_holds (p : ℝ) {t : Hunt} (h : t.Holds r) : (t.next f s J p).Holds r := by
  obtain ⟨h1, h2, -, -⟩ := t.ends hside h
  obtain ⟨e1, e2, h3⟩ := t.next_cases (f := f) (s := s) (J := J) p
  unfold Hunt.Holds
  rw [e1, e2]
  refine ⟨h1, h2, ?_⟩
  rcases h3 with ⟨k1, k2, -⟩ | ⟨k1, k2, -⟩ | ⟨k1, -⟩
  · exact ⟨k1.le, k2.le⟩
  · exact ⟨k1.le, k2.le⟩
  · rw [k1]; constructor <;> linarith

omit hside in
/-- A look in the middle halves the range. -/
lemma Hunt.middle_halved {t : Hunt} (h : t.x = (t.l + t.c) / 2) : t.Halved f := by
  unfold Hunt.Halved Hunt.left Hunt.right
  split_ifs <;> rw [h] <;> linarith

variable (P : ℕ → ℝ) {l0 c0 x0 : ℝ} (hl : l0 ≤ r) (hc : r ≤ c0) (hx : x0 ∈ Set.Icc l0 c0)

include hl hc hx

lemma hunt_holds (k : ℕ) : (hunt f s J P l0 c0 x0 k).Holds r := by
  induction k with
  | zero => exact ⟨hl, hc, hx.1, hx.2⟩
  | succ k ih => exact Hunt.next_holds hside _ ih

lemma hunt_inside (k : ℕ) : l0 ≤ (hunt f s J P l0 c0 x0 k).l ∧ (hunt f s J P l0 c0 x0 k).c ≤ c0 := by
  induction k with
  | zero => exact ⟨le_rfl, le_rfl⟩
  | succ k ih =>
    obtain ⟨-, -, h3, h4⟩ := Hunt.ends hside (hunt_holds (s := s) (J := J) hside P hl hc hx k)
    obtain ⟨e1, e2, -⟩ := Hunt.next_cases (f := f) (s := s) (J := J) (P k) (hunt f s J P l0 c0 x0 k)
    change l0 ≤ ((hunt f s J P l0 c0 x0 k).next f s J (P k)).l ∧ ((hunt f s J P l0 c0 x0 k).next f s J (P k)).c ≤ c0
    rw [e1, e2]; exact ⟨ih.1.trans h3, h4.trans ih.2⟩

/-- **The count.** Among the first `k` looks let `H` have halved the range. Then `k ≤ 2 H + J + 1`, and the range is at most the first one halved `H` times. -/
lemma hunt_count (k : ℕ) : ∃ H : ℕ, k ≤ 2 * H + J + 1 ∧ (hunt f s J P l0 c0 x0 k).c - (hunt f s J P l0 c0 x0 k).l ≤ (c0 - l0) / 2 ^ H := by
  have w0 : 0 ≤ c0 - l0 := by linarith
  -- with the reasons used, and whether the next look is in the middle after one that did not halve
  have key : ∀ k, ∃ H : ℕ, (hunt f s J P l0 c0 x0 k).c - (hunt f s J P l0 c0 x0 k).l ≤ (c0 - l0) / 2 ^ H ∧ (hunt f s J P l0 c0 x0 k).j ≤ J ∧
      (k ≤ 2 * H + (hunt f s J P l0 c0 x0 k).j ∨
        k ≤ 2 * H + (hunt f s J P l0 c0 x0 k).j + 1 ∧ (hunt f s J P l0 c0 x0 k).x = ((hunt f s J P l0 c0 x0 k).l + (hunt f s J P l0 c0 x0 k).c) / 2) := by
    intro k
    induction k with
    | zero => exact ⟨0, by simp [hunt], Nat.zero_le _, Or.inl (Nat.zero_le _)⟩
    | succ k ih =>
      obtain ⟨H, h1, hj, h2⟩ := ih
      have hold := hunt_holds (s := s) (J := J) hside P hl hc hx k
      have en : hunt f s J P l0 c0 x0 (k + 1) = (hunt f s J P l0 c0 x0 k).next f s J (P k) := rfl
      rw [en]
      set t := hunt f s J P l0 c0 x0 k
      obtain ⟨-, -, h3, h4⟩ := Hunt.ends hside hold
      obtain ⟨e1, e2, hcase⟩ := Hunt.next_cases (f := f) (s := s) (J := J) (P k) t
      by_cases hh : t.Halved f
      · refine ⟨H + 1, ?_, ?_, ?_⟩
        · rw [e1, e2, pow_succ, ← div_div]
          have : t.right f - t.left f ≤ (t.c - t.l) / 2 := hh
          linarith
        · rcases hcase with ⟨-, -, -, k3⟩ | ⟨-, -, k3, k4⟩ | ⟨-, k3⟩ <;> rw [k3] <;> omega
        · left
          have : k ≤ 2 * H + t.j + 1 := by rcases h2 with h2 | h2 <;> omega
          rcases hcase with ⟨-, -, -, k3⟩ | ⟨-, -, k3, k4⟩ | ⟨-, k3⟩ <;> rw [k3] <;> omega
      · have h2 : k ≤ 2 * H + t.j := h2.resolve_right fun h => hh (Hunt.middle_halved h.2)
        refine ⟨H, by rw [e1, e2]; linarith, ?_, ?_⟩
        · rcases hcase with ⟨-, -, -, k3⟩ | ⟨-, -, k3, k4⟩ | ⟨-, k3⟩ <;> rw [k3] <;> omega
        · rcases hcase with ⟨-, -, k3, -⟩ | ⟨-, -, k3, k4⟩ | ⟨k3, k4⟩
          · exact absurd k3 hh
          · left; rw [k3]; omega
          · right; rw [k3, k4, e1, e2]; exact ⟨by omega, rfl⟩
  obtain ⟨H, h1, h2, h3⟩ := key k
  exact ⟨H, by rcases h3 with h3 | h3 <;> omega, h1⟩

/-- **Theorem 5, the range**: after `2 h + 1 + J` looks it is at most `2 ^ (-h)` times as long as at first. So the next look, the one with the number `2 h + 2 + J`, is that near the root. -/
theorem hunt_width (h : ℕ) : |(hunt f s J P l0 c0 x0 (2 * h + 1 + J)).x - r| ≤ (c0 - l0) / 2 ^ h := by
  obtain ⟨H, h1, h2⟩ := hunt_count (s := s) (J := J) hside P hl hc hx (2 * h + 1 + J)
  obtain ⟨k1, k2, k3, k4⟩ := hunt_holds (s := s) (J := J) hside P hl hc hx (2 * h + 1 + J)
  have w0 : 0 ≤ c0 - l0 := by linarith
  have hH : h ≤ H := by omega
  have : (c0 - l0) / 2 ^ H ≤ (c0 - l0) / 2 ^ h := div_le_div_of_nonneg_left w0 (by positivity) (pow_le_pow_right₀ (by norm_num) hH)
  rw [abs_le]; constructor <;> linarith

end Rule

/-! ## Near the root `q` is small -/

/-- If `k` times the distance from the root is at most `log (5/4)`, `q` is at most one quarter. -/
lemma SlowBend.near_root {F F1 F2 k : ℝ → ℝ} {I : Set ℝ} (h : SlowBend F F1 F2 k I) {b r : ℝ} (hb : b ∈ I) (hr : F r = 0)
    (hd : k b * |r - b| ≤ log (5 / 4)) : lookSize F F1 k b ≤ 1 / 4 := by
  have p0 := h.pos b hb
  have hk := h.kpos b hb
  set d := |r - b| with hd0
  have d0 : 0 ≤ d := abs_nonneg _
  have l54 : log (5 / 4) ≤ log 2 := log_le_log (by norm_num) (by norm_num)
  have hdn : d ≤ log 2 / k b := by rw [le_div_iff₀ hk]; linarith
  set e : ℝ := if b ≤ r then 1 else -1 with he
  have he' : e = 1 ∨ e = -1 := by rw [he]; split_ifs <;> simp
  have he2 : e * e = 1 := by rcases he' with h | h <;> rw [h] <;> norm_num
  have er : b + e * d = r := by
    rw [he, hd0]; split_ifs with h1
    · rw [abs_of_nonneg (by linarith)]; ring
    · rw [abs_of_nonpos (by linarith)]; ring
  have habs : ∀ s, 0 ≤ s → |b + e * s - b| = s := fun s hs => by
    rw [add_sub_cancel_left, abs_mul, abs_of_nonneg hs]; rcases he' with h | h <;> rw [h] <;> simp
  set φ : ℝ → ℝ := fun s => F1 b * (exp (k b * s) / k b) - e * F (b + e * s) with hφ
  have dφ : ∀ s ∈ Set.Icc 0 d, HasDerivAt φ (F1 b * exp (k b * s) - F1 (b + e * s)) s := fun s hs => by
    have hsI := (h.near b hb (b + e * s) (by rw [habs s hs.1]; exact hs.2.trans hdn)).1
    have d1 : HasDerivAt (fun s => b + e * s) e s := by simpa using ((hasDerivAt_id s).const_mul e).const_add b
    have d2 : HasDerivAt (fun s => exp (k b * s)) (exp (k b * s) * k b) s := by simpa using ((hasDerivAt_id s).const_mul (k b)).exp
    have d3 : HasDerivAt (fun s => F (b + e * s)) (F1 (b + e * s) * e) s := HasDerivAt.comp s (h.d0 _ hsI) d1
    refine (((d2.div_const (k b)).const_mul (F1 b)).sub (d3.const_mul e)).congr_deriv ?_
    have e1 : e * (F1 (b + e * s) * e) = F1 (b + e * s) := by linear_combination F1 (b + e * s) * he2
    rw [e1]; field_simp
  have mono : MonotoneOn φ (Set.Icc 0 d) := monotoneOn_of_deriv_nonneg (convex_Icc 0 d) (fun s hs => (dφ s hs).continuousAt.continuousWithinAt)
    (fun s hs => (dφ s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => by
      have hs := interior_subset hs
      rw [(dφ s hs).deriv]
      have := (h.slope_ratio hb (x := b + e * s) (by rw [habs s hs.1]; exact hs.2.trans hdn)).2
      rw [habs s hs.1] at this
      linarith
  have m := mono (left_mem_Icc.mpr d0) (right_mem_Icc.mpr d0) d0
  simp only [hφ, mul_zero, add_zero, exp_zero, er, hr, sub_zero] at m
  have hE : exp (k b * d) ≤ 5 / 4 := by rw [← exp_log (show (0:ℝ) < 5 / 4 by norm_num)]; exact exp_le_exp.mpr hd
  have low : -(e * F b) ≤ F1 b * (1 / 4) / k b := by
    have : F1 b * (exp (k b * d) / k b) ≤ F1 b * ((5 / 4) / k b) := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hE hk.le) p0.le
    have e3 : F1 b * ((5 / 4) / k b) - F1 b * (1 / k b) = F1 b * (1 / 4) / k b := by field_simp; ring
    linarith
  -- `F b` has the other sign, as `F` rises
  have sgn : |F b| = -(e * F b) := by
    have mF : 0 ≤ e * (F (b + e * d) - F b) := by
      have : MonotoneOn (fun s => e * F (b + e * s)) (Set.Icc 0 d) := monotoneOn_of_deriv_nonneg (convex_Icc 0 d)
        (fun s hs => by
          have hsI := (h.near b hb (b + e * s) (by rw [habs s hs.1]; exact hs.2.trans hdn)).1
          have d1 : HasDerivAt (fun s => b + e * s) e s := by simpa using ((hasDerivAt_id s).const_mul e).const_add b
          exact ((HasDerivAt.comp s (h.d0 _ hsI) d1).const_mul e).continuousAt.continuousWithinAt)
        (fun s hs => by
          have hs := interior_subset hs
          have hsI := (h.near b hb (b + e * s) (by rw [habs s hs.1]; exact hs.2.trans hdn)).1
          have d1 : HasDerivAt (fun s => b + e * s) e s := by simpa using ((hasDerivAt_id s).const_mul e).const_add b
          exact ((HasDerivAt.comp s (h.d0 _ hsI) d1).const_mul e).differentiableAt.differentiableWithinAt) fun s hs => by
          have hs := interior_subset hs
          have hsI := (h.near b hb (b + e * s) (by rw [habs s hs.1]; exact hs.2.trans hdn)).1
          have d1 : HasDerivAt (fun s => b + e * s) e s := by simpa using ((hasDerivAt_id s).const_mul e).const_add b
          have dd : HasDerivAt (fun s => e * F (b + e * s)) (F1 (b + e * s)) s :=
            ((HasDerivAt.comp s (h.d0 _ hsI) d1).const_mul e).congr_deriv (by linear_combination F1 (b + e * s) * he2)
          rw [dd.deriv]; exact (h.pos _ hsI).le
      have := this (left_mem_Icc.mpr d0) (right_mem_Icc.mpr d0) d0
      simp only [mul_zero, add_zero] at this
      linarith
    rw [er, hr, zero_sub] at mF
    rcases he' with h | h <;> rw [h] at mF ⊢
    · rw [abs_of_nonpos (by linarith)]; ring
    · rw [abs_of_nonneg (by linarith)]; ring
  unfold lookSize
  rw [sgn, div_le_iff₀ p0]
  have := mul_le_mul_of_nonneg_left low hk.le
  have e4 : k b * (F1 b * (1 / 4) / k b) = 1 / 4 * F1 b := by field_simp
  linarith

lemma log_five_fourths : (0.2231 : ℝ) < log (5 / 4) := by
  rw [lt_log_iff_exp_lt (by norm_num)]; dyadic_interval [prec := 60]

/-! ## For the rows -/

section Rows

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) {al M : ℝ} (hw : Within rows al M)
  (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include h hf hw hd

/-- **Theorem 5, units watched from the start.** The best shape `r` is between `l` and `c`; places are on the log scale. With `h` at least the log to the base 2 of `(R c + 6) log (c / l) / 0.214`, the look after `2 h + 1 + J` others has
`q ≤ 1/4`, whatever was proposed, and whatever `s` measures the size of the error. -/
theorem late_search_start (haM : al ≤ M) (hs : SomeFromStart rows) {a r : ℝ} (hbest : IsBest rows a r) {l c x0 : ℝ} (hl0 : 0 < l) (hl : l ≤ r) (hc : r ≤ c)
    (hx0 : x0 ∈ Set.Icc (log l) (log c)) (s : ℝ → ℝ) (J : ℕ) (P : ℕ → ℝ) (m : ℕ) (hm : ((M - al) * c + 6) * (log c - log l) / 0.214 ≤ 2 ^ m) :
    lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => M - al + 6 / b)
      (exp (hunt (fun x => lateF rows (exp x)) s J P (log l) (log c) x0 (2 * m + 1 + J)).x) ≤ 1 / 4 := by
  have sb := late_slowBend_start h hf hw haM hs
  obtain ⟨hr0, hr⟩ := (late_shape_iff h hf hd r).mp ⟨a, hbest⟩
  have mono : StrictMonoOn (lateF rows) (Set.Ioi 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun c hc => (sb.d0 c hc).continuousAt.continuousWithinAt) fun c hc => ?_
    rw [interior_Ioi] at hc
    rw [(sb.d0 c hc).deriv]; exact sb.pos c hc
  have side : ∀ x, (lateF rows (exp x) ≤ 0 → x ≤ log r) ∧ (0 < lateF rows (exp x) → log r ≤ x) := fun x => by
    constructor
    · intro hx
      rw [le_log_iff_exp_le hr0]
      by_contra hcon
      have k : lateF rows r < lateF rows (exp x) := mono hr0 (exp_pos x) (not_le.mp hcon)
      rw [hr] at k; exact absurd hx (not_le.mpr k)
    · intro hx
      rw [log_le_iff_le_exp hr0]
      by_contra hcon
      have k : lateF rows (exp x) < lateF rows r := mono (exp_pos x) hr0 (not_le.mp hcon)
      rw [hr] at k; exact absurd hx (not_lt.mpr k.le)
  have hl' := log_le_log hl0 hl
  have hc' := log_le_log hr0 hc
  have w := hunt_width (s := s) (J := J) side P hl' hc' hx0 m
  have ins := hunt_inside (s := s) (J := J) side P hl' hc' hx0 (2 * m + 1 + J)
  have hol := hunt_holds (s := s) (J := J) side P hl' hc' hx0 (2 * m + 1 + J)
  set x := (hunt (fun x => lateF rows (exp x)) s J P (log l) (log c) x0 (2 * m + 1 + J)).x
  have hc0 : 0 < c := hr0.trans_le hc
  have hR : 0 ≤ M - al := by linarith
  have hK : 0 < (M - al) * c + 6 := by positivity
  have hbc : exp x ≤ c := by rw [← exp_log hc0]; exact exp_le_exp.mpr (hol.2.2.2.trans ins.2)
  have hbp := exp_pos x
  -- the distance on the log scale
  have w1 : ((M - al) * c + 6) * |x - log r| ≤ 0.214 := by
    have p : (0:ℝ) < 2 ^ m := by positivity
    rw [le_div_iff₀ p] at w
    have k1 := mul_le_mul_of_nonneg_left w hK.le
    rw [div_le_iff₀ (by norm_num)] at hm
    have : ((M - al) * c + 6) * |x - log r| * 2 ^ m ≤ 0.214 * 2 ^ m := by linarith
    exact le_of_mul_le_mul_right this p
  set d := |x - log r| with hd0
  have d0 : 0 ≤ d := abs_nonneg _
  have d1 : d ≤ 0.036 := by
    have : 6 * d ≤ ((M - al) * c + 6) * d := mul_le_mul_of_nonneg_right (by linarith [mul_nonneg hR hc0.le]) d0
    linarith
  -- and on the plain one
  have near : |r - exp x| ≤ exp x * (exp d - 1) := by
    have e1 : r = exp x * exp (log r - x) := by rw [← exp_add, add_sub_cancel, exp_log hr0]
    have e2 : exp (log r - x) ≤ exp d := exp_le_exp.mpr (by rw [hd0, abs_sub_comm]; exact le_abs_self _)
    have e3 : exp (-d) ≤ exp (log r - x) := exp_le_exp.mpr (by rw [hd0, abs_sub_comm]; exact neg_abs_le _)
    have e4 : 2 ≤ exp d + exp (-d) := by linarith [add_one_le_exp d, add_one_le_exp (-d)]
    have e5 : |exp (log r - x) - 1| ≤ exp d - 1 := by rw [abs_le]; constructor <;> linarith
    calc |r - exp x| = exp x * |exp (log r - x) - 1| := by rw [← abs_of_pos hbp, ← abs_mul, abs_of_pos hbp, mul_sub, mul_one, ← e1]
      _ ≤ _ := mul_le_mul_of_nonneg_left e5 hbp.le
  refine sb.near_root (b := exp x) (r := r) hbp hr (le_trans ?_ log_five_fourths.le)
  have E : exp d - 1 ≤ 1.0367 * d := by
    have c1 := convexOn_exp.2 (mem_univ (0:ℝ)) (mem_univ (0.036 : ℝ)) (show 0 ≤ 1 - d / 0.036 by rw [sub_nonneg, div_le_one (by norm_num)]; exact d1)
      (show 0 ≤ d / 0.036 by positivity) (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at c1
    rw [show d / 0.036 * 0.036 = d by field_simp] at c1
    have h5 : exp (0.036 : ℝ) ≤ 1.03667 := by dyadic_interval [prec := 60]
    have h6 : d / 0.036 * exp 0.036 ≤ d / 0.036 * 1.03667 := mul_le_mul_of_nonneg_left h5 (by positivity)
    have h7 : d / 0.036 * 1.03667 - d / 0.036 = d * (0.03667 / 0.036) := by field_simp; ring
    have h8 : d * (0.03667 / 0.036) ≤ d * 1.0367 := by
      refine mul_le_mul_of_nonneg_left (by norm_num) d0
    linarith
  calc (M - al + 6 / exp x) * |r - exp x| ≤ (M - al + 6 / exp x) * (exp x * (exp d - 1)) := mul_le_mul_of_nonneg_left near (by positivity)
    _ = ((M - al) * exp x + 6) * (exp d - 1) := by field_simp
    _ ≤ ((M - al) * c + 6) * (1.0367 * d) := mul_le_mul (by linarith [mul_le_mul_of_nonneg_left hbc hR]) E (by linarith [add_one_le_exp d]) hK.le
    _ ≤ 0.2231 := by linarith

/-- **Theorem 5, all units late**: the root `r`, wherever it is, between `l` and `c`; places are on the plain scale. -/
theorem late_search_late (hlate : AllLate rows) {r : ℝ} (hr : lateF rows r = 0) {l c x0 : ℝ} (hl : l ≤ r) (hc : r ≤ c) (hx0 : x0 ∈ Set.Icc l c) (s : ℝ → ℝ) (J : ℕ)
    (P : ℕ → ℝ) (m : ℕ) (hm : 4.5 * (M - al) * (c - l) ≤ 2 ^ m) :
    lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun _ => M - al) (hunt (lateF rows) s J P l c x0 (2 * m + 1 + J)).x ≤ 1 / 4 := by
  have sb := late_slowBend_late h hf hw hd hlate
  have mono : StrictMono (lateF rows) := strictMono_of_deriv_pos fun c => by rw [(sb.d0 c (mem_univ c)).deriv]; exact sb.pos c (mem_univ c)
  have side : ∀ x, (lateF rows x ≤ 0 → x ≤ r) ∧ (0 < lateF rows x → r ≤ x) := fun x => by
    rw [← hr]; exact ⟨fun hx => mono.le_iff_le.mp hx, fun hx => (mono.lt_iff_lt.mp hx).le⟩
  have w := hunt_width (s := s) (J := J) side P hl hc hx0 m
  refine sb.near_root (mem_univ _) hr (le_trans ?_ log_five_fourths.le)
  have hR := sb.kpos 0 (mem_univ 0)
  have hR : 0 < M - al := hR
  change (M - al) * |r - _| ≤ 0.2231
  rw [abs_sub_comm]
  have p : (0:ℝ) < 2 ^ m := by positivity
  have k1 := mul_le_mul_of_nonneg_left w hR.le
  have k2 : (M - al) * ((c - l) / 2 ^ m) ≤ 1 / 4.5 := by
    rw [← mul_div_assoc, div_le_iff₀ p]; linarith
  exact (k1.trans k2).trans (by norm_num)

end Rows

end Surpyval

#print axioms Surpyval.hunt_width
#print axioms Surpyval.SlowBend.near_root
#print axioms Surpyval.late_search_start
#print axioms Surpyval.late_search_late
