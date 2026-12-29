import SurpyvalProofs.OneWayWeibull

/-!
# The Weibull shape in a fixed number of passes

Lemma 1 (a) and Theorem 3 of `docs/proofs/weibull_direct_looks.rst`. `S` holds all units and `D` the failures among them; the others were still running. `n i` is a count or a weight and `u i` the
log of the age less the mean log age of the failures, so that `∑ i ∈ D, n i * u i = 0`. `u j` is the largest, `M` of the page, and `atTop` the number of units there, `n_M`.

`looksG` is the slope `G` of the page. Between two neighbours of the grid `l / (8 M)` it changes its sign (`place_exists`), and from the sums `m_0, ..., m_17` at the lower one a polynomial of degree 17
(`passP`) gives the shape, to `9e-16 N / r + 2e-30 B` (`passes_near`).
-/

open Real Set Filter Topology Finset

namespace Surpyval.DirectLooksPasses

variable {ι : Type*}

/-- `K(b)`: the log of the sum of `n exp (b u)`. -/
noncomputable def logSum (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := log (∑ i ∈ S, n i * exp (b * u i))

/-- `G(b) = K'(b) - 1 / b`. -/
noncomputable def looksG (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := deriv (logSum S n u) b - 1 / b

/-- `n_M`: how many units are at the greatest age. -/
noncomputable def atTop (S : Finset ι) (n u : ι → ℝ) (M : ℝ) : ℝ := ∑ i ∈ S with u i = M, n i

section Root

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hM : ∃ i ∈ S, 0 < u i)

include hn hM

lemma sum_pos' (b : ℝ) : 0 < expSum S n u b := expSum_pos hn (u_ne hM) b

lemma looksG_eq (b : ℝ) : looksG S n u b = meanU S n u b - 1 / b := by
  unfold looksG
  have h : HasDerivAt (logSum S n u) (expSum1 S n u b / expSum S n u b) b := (hasDeriv_expSum b).log (sum_pos' hn hM b).ne'
  rw [h.deriv]; rfl

lemma looksG_shapeP {b : ℝ} (hb : 0 < b) : shapeP S n u b = b * expSum S n u b * looksG S n u b := by
  have := (sum_pos' hn hM b).ne'
  rw [looksG_eq hn hM, shapeP_eq]; unfold meanU; field_simp

/-- **Lemma 1 (a)** of weibull_direct_looks.rst, the second half. From `b` to `b' > b` the slope `G` rises by at least `1 / b - 1 / b'`. -/
theorem looks_slope_rises {b b' : ℝ} (h : b < b') : 1 / b - 1 / b' ≤ looksG S n u b' - looksG S n u b := by
  rw [looksG_eq hn hM, looksG_eq hn hM]
  obtain ⟨i, hi, -⟩ := hM
  linarith [meanU_mono (u := u) hn ⟨i, hi⟩ h.le]

lemma looksG_mono {b b' : ℝ} (hb : 0 < b) (h : b ≤ b') : looksG S n u b ≤ looksG S n u b' := by
  rcases h.eq_or_lt with rfl | h
  · rfl
  · linarith [looks_slope_rises hn hM h, one_div_le_one_div_of_le hb h.le]

lemma looksG_zero {b : ℝ} (hb : 0 < b) : looksG S n u b = 0 ↔ shapeP S n u b = 0 := by
  rw [looksG_shapeP hn hM hb, mul_eq_zero, or_iff_right (mul_pos hb (sum_pos' hn hM b)).ne']

/-- **Lemma 1 (a)** of weibull_direct_looks.rst, the first half. `G` has exactly one root above 0. -/
theorem looks_one_root : ∃! b, 0 < b ∧ looksG S n u b = 0 := by
  obtain ⟨b, ⟨hb, h⟩, hu⟩ := running_root hn hM
  exact ⟨b, ⟨hb, (looksG_zero hn hM hb).mpr h⟩, fun c hc => hu c ⟨hc.1, (looksG_zero hn hM hc.1).mp hc.2⟩⟩

variable {bs : ℝ} (hbs : 0 < bs) (hroot : looksG S n u bs = 0)

include hbs hroot

/-- The sign of `G` says on which side of the best shape one is. -/
lemma looksG_side {b : ℝ} (hb : 0 < b) : (looksG S n u b ≤ 0 → b ≤ bs) ∧ (0 ≤ looksG S n u b → bs ≤ b) := by
  constructor <;> intro h <;> by_contra hc <;> rw [not_le] at hc
  · have := looks_slope_rises hn hM hc
    have := one_div_lt_one_div_of_lt hbs hc
    linarith
  · have := looks_slope_rises hn hM hc
    have := one_div_lt_one_div_of_lt hb hc
    linarith

/-- **Lemma 1 (c)** with all units of the greatest age counted together. -/
theorem looks_product_bound {j : ι} (hj : j ∈ S) {B : ℝ} (hB : 1 ≤ B)
    (hW : (B - 1) * exp (B - 1) = (∑ i ∈ S, n i - atTop S n u (u j)) / (exp 1 * atTop S n u (u j))) : bs * u j ≤ B := by
  have hr := (looksG_zero hn hM hbs).mp hroot
  set nM := atTop S n u (u j) with hnM
  have hnj : 0 < nM := Finset.sum_pos (fun i hi => hn i (Finset.mem_filter.mp hi).1) ⟨j, Finset.mem_filter.mpr ⟨hj, rfl⟩⟩
  set w := bs * u j with hw
  have k1 : nM * (exp w * (w - 1)) + nM ≤ ∑ i ∈ S, n i := by
    have e : ∑ i ∈ S, (n i * (exp (bs * u i) * (bs * u i - 1)) + n i) = shapeP S n u bs + ∑ i ∈ S, n i := sum_add_distrib
    rw [hr, zero_add] at e
    rw [← e, hnM, atTop, Finset.sum_mul, ← sum_add_distrib]
    calc _ = ∑ i ∈ S with u i = u j, (n i * (exp (bs * u i) * (bs * u i - 1)) + n i) :=
          sum_congr rfl fun i hi => by rw [(Finset.mem_filter.mp hi).2]
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun i hi _ => by linarith [term_low (u := u) hn hi bs]
  have k2 : exp B * (B - 1) * nM = ∑ i ∈ S, n i - nM := by
    have e : exp B = exp (B - 1) * exp 1 := by rw [← exp_add]; ring_nf
    rw [e]
    have := exp_pos (1:ℝ)
    field_simp at hW
    linarith
  by_contra hcon
  have hlt := not_le.mp hcon
  have k3 : exp B * (B - 1) < exp w * (w - 1) := mul_lt_mul'' (exp_lt_exp.mpr hlt) (by linarith) (exp_pos _).le (by linarith)
  nlinarith [mul_lt_mul_of_pos_right k3 hnj]

/-- The best shape is above `1 / M`, but for units that are all at the greatest age. -/
lemma above_first {j : ι} (hmax : ∀ i ∈ S, u i ≤ u j) : 1 ≤ bs * u j := by
  have hr := (looksG_zero hn hM hbs).mp hroot
  by_contra hc
  obtain ⟨i, hi, -⟩ := hM
  have : shapeP S n u bs < 0 := sum_neg (fun i hi => by
    have := mul_le_mul_of_nonneg_left (hmax i hi) hbs.le
    exact mul_neg_of_pos_of_neg (hn i hi) (mul_neg_of_pos_of_neg (exp_pos _) (by linarith [not_le.mp hc]))) ⟨i, hi⟩
  linarith

/-- **The place.** On the grid `l / (Q M)` there are two neighbours, from `Q` on and up to the first that is not below `Q B`, between which `G` changes its sign. -/
theorem place_exists {j : ι} (hmax : ∀ i ∈ S, u i ≤ u j) {B : ℝ} (hB : 1 < B) (hBb : bs * u j ≤ B) {Q : ℕ} (hQ : 0 < Q) :
    ∃ l : ℕ, Q ≤ l ∧ l < ⌈Q * B⌉₊ ∧ looksG S n u (l / (Q * u j)) ≤ 0 ∧ 0 ≤ looksG S n u ((l + 1 : ℕ) / (Q * u j)) := by
  have hu : 0 < u j := by obtain ⟨i, hi, h⟩ := hM; exact h.trans_le (hmax i hi)
  have hQ' : (0:ℝ) < Q := by exact_mod_cast hQ
  have h1 := above_first hn hM hbs hroot hmax
  have ex : ∃ l : ℕ, 0 ≤ looksG S n u ((l + Q + 1 : ℕ) / (Q * u j)) := by
    refine ⟨⌈Q * B⌉₊, ?_⟩
    rw [← hroot]
    refine looksG_mono hn hM hbs ?_
    rw [le_div_iff₀ (by positivity)]
    push_cast
    nlinarith [Nat.le_ceil (Q * B)]
  classical
  have hlow : ∀ l < Nat.find ex, looksG S n u ((l + Q + 1 : ℕ) / (Q * u j)) < 0 := fun l hl => not_le.mp (Nat.find_min ex hl)
  have hfirst : looksG S n u ((Nat.find ex + Q : ℕ) / (Q * u j)) ≤ 0 := by
    rcases Nat.eq_zero_or_pos (Nat.find ex) with h0 | h0
    · rw [h0, zero_add, ← hroot]
      refine looksG_mono hn hM (by positivity) ?_
      rw [div_le_iff₀ (by positivity)]; nlinarith
    · have := hlow (Nat.find ex - 1) (by omega)
      rw [show Nat.find ex - 1 + Q + 1 = Nat.find ex + Q by omega] at this
      exact this.le
  refine ⟨Nat.find ex + Q, by omega, ?_, hfirst, Nat.find_spec ex⟩
  rcases Nat.eq_zero_or_pos (Nat.find ex) with h0 | h0
  · rw [h0, zero_add, Nat.lt_ceil]; nlinarith
  · have h2 := hlow (Nat.find ex - 1) (by omega)
    rw [show Nat.find ex - 1 + Q + 1 = Nat.find ex + Q by omega] at h2
    have hp : 0 < ((Nat.find ex + Q : ℕ) : ℝ) / (Q * u j) := by
      have : (0:ℝ) < (Nat.find ex + Q : ℕ) := by exact_mod_cast (by omega : 0 < Nat.find ex + Q)
      positivity
    have h3 : ((Nat.find ex + Q : ℕ) : ℝ) / (Q * u j) < bs := by
      by_contra hc
      linarith [looksG_mono hn hM hbs (not_lt.mp hc)]
    rw [div_lt_iff₀ (by positivity)] at h3
    rw [Nat.lt_ceil]
    nlinarith

end Root

/-! ## The exponential series, cut -/

/-- What the powers up to `k` leave of `exp (-s)` has the sign of the next one and is not larger. -/
lemma exp_neg_cut (k : ℕ) : ∀ s : ℝ, 0 ≤ s → 0 ≤ (-1) ^ k * (exp (-s) - ∑ l ∈ range k, (-s) ^ l / l.factorial) ∧
    (-1) ^ k * (exp (-s) - ∑ l ∈ range k, (-s) ^ l / l.factorial) ≤ s ^ k / k.factorial := by
  induction k with
  | zero => intro s hs; simpa using ⟨(exp_pos _).le, hs⟩
  | succ k ih =>
    have d : ∀ s : ℝ, HasDerivAt (fun s => (-1) ^ (k + 1) * (exp (-s) - ∑ l ∈ range (k + 1), (-s) ^ l / l.factorial))
        ((-1) ^ k * (exp (-s) - ∑ l ∈ range k, (-s) ^ l / l.factorial)) s := fun s => by
      have h1 : HasDerivAt (fun s : ℝ => exp (-s)) (-exp (-s)) s := by simpa using (hasDerivAt_neg s).exp
      have h2 : HasDerivAt (fun s : ℝ => ∑ l ∈ range (k + 1), (-s) ^ l / l.factorial) (-∑ l ∈ range k, (-s) ^ l / l.factorial) s := by
        have : HasDerivAt (fun s : ℝ => ∑ l ∈ range (k + 1), (-s) ^ l / l.factorial) (∑ l ∈ range (k + 1), (l * (-s) ^ (l - 1) * -1) / l.factorial) s :=
          HasDerivAt.fun_sum fun l _ => ((hasDerivAt_neg s).pow l).div_const _
        refine this.congr_deriv ?_
        rw [sum_range_succ', ← sum_neg_distrib]
        simp only [Nat.cast_zero, zero_mul, zero_div, add_zero]
        refine sum_congr rfl fun l _ => ?_
        rw [Nat.factorial_succ]; push_cast
        have : ((l:ℝ) + 1) ≠ 0 := by positivity
        have : (l.factorial : ℝ) ≠ 0 := by positivity
        field_simp
      refine ((h1.sub h2).const_mul ((-1 : ℝ) ^ (k + 1))).congr_deriv ?_
      rw [pow_succ]; ring
    have e : ∀ s : ℝ, HasDerivAt (fun s : ℝ => s ^ (k + 1) / (k + 1).factorial) (s ^ k / k.factorial) s := fun s => by
      refine ((hasDerivAt_pow (k + 1) s).div_const _).congr_deriv ?_
      rw [Nat.factorial_succ, Nat.add_sub_cancel]; push_cast
      have : ((k:ℝ) + 1) ≠ 0 := by positivity
      field_simp
    have z : (-1 : ℝ) ^ (k + 1) * (exp (-0) - ∑ l ∈ range (k + 1), (-0 : ℝ) ^ l / l.factorial) = 0 := by
      rw [sum_range_succ']; simp
    intro s hs
    constructor
    · have m : MonotoneOn (fun s => (-1 : ℝ) ^ (k + 1) * (exp (-s) - ∑ l ∈ range (k + 1), (-s) ^ l / l.factorial)) (Ici 0) :=
        monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun s _ => (d s).continuousAt.continuousWithinAt) (fun s _ => (d s).differentiableAt.differentiableWithinAt)
          fun s hs => by rw [interior_Ici] at hs; rw [(d s).deriv]; exact (ih s (le_of_lt hs)).1
      have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr hs) hs
      simp only at this; rwa [z] at this
    · have m : MonotoneOn (fun s : ℝ => s ^ (k + 1) / (k + 1).factorial - (-1 : ℝ) ^ (k + 1) * (exp (-s) - ∑ l ∈ range (k + 1), (-s) ^ l / l.factorial)) (Ici 0) :=
        monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun s _ => ((e s).sub (d s)).continuousAt.continuousWithinAt)
          (fun s _ => ((e s).sub (d s)).differentiableAt.differentiableWithinAt)
          fun s hs => by rw [interior_Ici] at hs; exact (((e s).sub (d s)).deriv).symm ▸ sub_nonneg.mpr (ih s (le_of_lt hs)).2
      have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr hs) hs
      simp only at this
      rw [z, zero_pow (Nat.succ_ne_zero k), zero_div, sub_zero] at this
      linarith

/-- `ρ(x)`: what is left of `exp x` after the powers up to 16. -/
noncomputable def cutOff (x : ℝ) : ℝ := exp x - ∑ l ∈ range 17, x ^ l / l.factorial

lemma cutOff_neg {s : ℝ} (hs : 0 ≤ s) : |cutOff (-s)| ≤ s ^ 17 / 355687428096000 := by
  have h := exp_neg_cut 17 s hs
  have f : ((17).factorial : ℝ) = 355687428096000 := by norm_num [Nat.factorial]
  rw [f] at h
  unfold cutOff
  norm_num only at h ⊢
  rw [abs_le]; constructor <;> linarith [h.1, h.2]

lemma cutOff_small {x : ℝ} (hx : 0 ≤ x) (hx1 : x ≤ 1 / 8) : |cutOff x| ≤ 1.33e-30 := by
  have h := Real.exp_bound (x := x) (by rw [abs_of_nonneg hx]; linarith) (n := 17) (by norm_num)
  refine h.trans ?_
  rw [abs_of_nonneg hx]
  have : x ^ 17 ≤ (1 / 8) ^ 17 := pow_le_pow_left₀ hx hx1 17
  have f : ((17).factorial : ℝ) = 355687428096000 := by norm_num [Nat.factorial]
  rw [f]
  refine (mul_le_mul_of_nonneg_right this (by positivity)).trans ?_
  norm_num

/-- `s ^ a exp (-s)` is highest at `s = a`. -/
lemma pow_exp_le {a : ℕ} (ha : 0 < a) {s : ℝ} (hs : 0 ≤ s) : s ^ a * exp (-s) ≤ (a / 2.7182818283) ^ a := by
  have ha' : (0:ℝ) < a := by exact_mod_cast ha
  have h1 : s / a ≤ exp (s / a - 1) := by linarith [add_one_le_exp (s / a - 1)]
  have h2 : (s / a) ^ a ≤ exp (s - a) := by
    refine (pow_le_pow_left₀ (by positivity) h1 a).trans (le_of_eq ?_)
    rw [← exp_natCast_mul]; congr 1; field_simp
  have h3 : s ^ a * exp (-s) ≤ (a / exp 1) ^ a := by
    rw [div_pow, div_le_iff₀ (by positivity)] at h2
    rw [div_pow, ← exp_natCast_mul, mul_one, le_div_iff₀ (exp_pos _)]
    calc _ ≤ exp (s - a) * a ^ a * exp (-s) * exp a := by gcongr
      _ = (a:ℝ) ^ a * (exp (s - a) * exp (-s) * exp a) := by ring
      _ = _ := by rw [← exp_add, ← exp_add, show s - a + -s + a = 0 by ring, exp_zero, mul_one]
  refine h3.trans (pow_le_pow_left₀ (by positivity) ?_ a)
  exact div_le_div_of_nonneg_left ha'.le (by norm_num) exp_one_gt_d9.le

/-- One unit's part of the difference. -/
lemma unit_cut {v δ B : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1 / 8) (hB : 1 ≤ B) (hx : δ * v ≤ 1 / 8) (hv : (1 + δ) * v ≤ 9 / 8 * B) :
    |((1 + δ) * v - 1) * exp v * cutOff (δ * v)| ≤ 9e-16 + 2e-30 * B * exp ((1 + δ) * v) := by
  rw [abs_mul, abs_mul, abs_of_pos (exp_pos v)]
  rcases le_total 0 v with hv0 | hv0
  · have a1 : |(1 + δ) * v - 1| ≤ 9 / 8 * B := by rw [abs_le]; constructor <;> nlinarith [mul_nonneg h0 hv0]
    have a2 := cutOff_small (mul_nonneg h0 hv0) hx
    have a3 : exp v ≤ exp ((1 + δ) * v) := exp_le_exp.mpr (by nlinarith [mul_nonneg h0 hv0])
    calc _ ≤ (9 / 8 * B) * exp ((1 + δ) * v) * 1.33e-30 := by gcongr
      _ ≤ _ := by nlinarith [mul_pos (by linarith : 0 < B) (exp_pos ((1 + δ) * v))]
  · obtain ⟨s, rfl⟩ : ∃ s, v = -s := ⟨-v, by ring⟩
    have hs : 0 ≤ s := by linarith
    have a1 : |(1 + δ) * -s - 1| = 1 + (1 + δ) * s := by rw [abs_of_nonpos (by nlinarith [mul_nonneg h0 hs])]; ring
    have a2 := cutOff_neg (mul_nonneg h0 hs)
    rw [show δ * -s = -(δ * s) by ring, a1]
    have p1 := pow_exp_le (a := 17) (by norm_num) hs
    have p2 := pow_exp_le (a := 18) (by norm_num) hs
    have p3 : δ ^ 17 ≤ (1 / 8) ^ 17 := pow_le_pow_left₀ h0 h1 17
    have e := exp_pos (-s)
    have : (1 + (1 + δ) * s) * exp (-s) * |cutOff (-(δ * s))| ≤ 9e-16 := by
      calc _ ≤ (1 + (9 / 8) * s) * exp (-s) * ((δ * s) ^ 17 / 355687428096000) := by gcongr; linarith
        _ = δ ^ 17 / 355687428096000 * (s ^ 17 * exp (-s) + 9 / 8 * (s ^ 18 * exp (-s))) := by ring
        _ ≤ (1 / 8) ^ 17 / 355687428096000 * (((17:ℕ) / 2.7182818283) ^ 17 + 9 / 8 * ((18:ℕ) / 2.7182818283) ^ 18) := by gcongr
        _ ≤ _ := by norm_num
    have := mul_pos (by linarith : 0 < B) (exp_pos ((1 + δ) * -s))
    linarith

/-! ## Theorem 3 -/

/-- `m_l`: the sum of `n w ^ l' v ^ l` over the units, with `v = b u` and the weights `w ^ l' = exp v`. -/
noncomputable def passSum (S : Finset ι) (n u : ι → ℝ) (b : ℝ) (l : ℕ) : ℝ := ∑ i ∈ S, n i * exp (b * u i) * (b * u i) ^ l

/-- The polynomial `P(δ)` of the page, for `d = 16`, from the sums at `b`. -/
noncomputable def passP (S : Finset ι) (n u : ι → ℝ) (b δ : ℝ) : ℝ :=
  ∑ l ∈ range (16 + 1), δ ^ l / l.factorial * ((1 + δ) * passSum S n u b (l + 1) - passSum S n u b l)

/-- The answer of the page: `δ` is a root of the polynomial in `[0, 1 / l]`, or `1 / l` if there is none. -/
def IsPass (S : Finset ι) (n u : ι → ℝ) (b : ℝ) (l : ℕ) (δ : ℝ) : Prop :=
  (δ ∈ Set.Icc 0 (1 / (l:ℝ)) ∧ passP S n u b δ = 0) ∨ (δ = 1 / l ∧ ∀ e ∈ Set.Icc 0 (1 / (l:ℝ)), passP S n u b e ≠ 0)

/-- There is always such an answer. -/
theorem pass_exists (S : Finset ι) (n u : ι → ℝ) (b : ℝ) (l : ℕ) : ∃ δ, IsPass S n u b l δ := by
  by_cases h : ∃ δ ∈ Set.Icc 0 (1 / (l:ℝ)), passP S n u b δ = 0
  · obtain ⟨δ, h1, h2⟩ := h; exact ⟨δ, .inl ⟨h1, h2⟩⟩
  · push Not at h; exact ⟨_, .inr ⟨rfl, h⟩⟩

/-- The weights at the grid's places are powers of one exponential for each age. -/
theorem grid_weight (u M : ℝ) (Q l : ℕ) : exp (u / (Q * M)) ^ l = exp (l / (Q * M) * u) := by
  rw [← exp_natCast_mul]; congr 1; ring

lemma passP_eq (S : Finset ι) (n u : ι → ℝ) (b δ : ℝ) :
    shapeP S n u ((1 + δ) * b) - passP S n u b δ = ∑ i ∈ S, n i * (((1 + δ) * (b * u i) - 1) * exp (b * u i) * cutOff (δ * (b * u i))) := by
  have e : passP S n u b δ = ∑ i ∈ S, n i * (((1 + δ) * (b * u i) - 1) * exp (b * u i) * ∑ l ∈ range 17, (δ * (b * u i)) ^ l / l.factorial) := by
    unfold passP passSum
    simp_rw [mul_sum, ← sum_sub_distrib]
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => sum_congr rfl fun l _ => ?_
    rw [mul_pow]; ring
  rw [e, shapeP, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  unfold cutOff
  rw [show (1 + δ) * b * u i = b * u i + δ * (b * u i) by ring, exp_add]; ring

lemma passP_cont (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : Continuous (passP S n u b) := by
  unfold passP
  exact continuous_finsetSum _ fun l _ => by fun_prop

attribute [local irreducible] passP

section Three

variable {S D : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hDS : D ⊆ S) (h0 : ∑ i ∈ D, n i * u i = 0)

include hn hDS h0

/-- By Jensen's inequality the sum of `n exp (b u)` is at least the number of failures. -/
lemma failures_le (b : ℝ) : ∑ i ∈ D, n i ≤ expSum S n u b := by
  calc ∑ i ∈ D, n i = ∑ i ∈ D, n i * (b * u i + 1) := by
        have : ∑ i ∈ D, n i * (b * u i + 1) = b * ∑ i ∈ D, n i * u i + ∑ i ∈ D, n i := by
          rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
        rw [this, h0]; ring
    _ ≤ ∑ i ∈ D, n i * exp (b * u i) := sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (add_one_le_exp _) (hn i (hDS hi)).le
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg hDS fun i hi _ => (mul_pos (hn i hi) (exp_pos _)).le

/-- **Theorem 3** of weibull_direct_looks.rst. For failures at known ages and units still running, the greatest age above the mean of the failures: on the grid `l / (8 M)` take the place between two neighbours
where `G` changes its sign. The shape that the polynomial gives from the 18 sums there is off by at most `9e-16 N / r + 2e-30 B`, as a share of the best one. `B` is `1 + W((N - n_M) / (e n_M))`, that is the
number from 1 on with `(B - 1) exp (B - 1) = (N - n_M) / (e n_M)`. -/
theorem passes_near (hD : D.Nonempty) {j : ι} (hj : j ∈ S) (hmax : ∀ i ∈ S, u i ≤ u j) (hu : 0 < u j)
    {bs : ℝ} (hbs : 0 < bs) (hroot : looksG S n u bs = 0) {B : ℝ} (hB : 1 ≤ B)
    (hW : (B - 1) * exp (B - 1) = (∑ i ∈ S, n i - atTop S n u (u j)) / (exp 1 * atTop S n u (u j)))
    {l : ℕ} (hl : 8 ≤ l) (hl1 : looksG S n u (l / (8 * u j)) ≤ 0) (hl2 : 0 ≤ looksG S n u ((l + 1 : ℕ) / (8 * u j)))
    {δ : ℝ} (hδ : IsPass S n u (l / (8 * u j)) l δ) :
    |(1 + δ) * (l / (8 * u j)) / bs - 1| ≤ 9e-16 * ((∑ i ∈ S, n i) / ∑ i ∈ D, n i) + 2e-30 * B := by
  have hM : ∃ i ∈ S, 0 < u i := ⟨j, hj, hu⟩
  have hl' : (8:ℝ) ≤ l := by exact_mod_cast hl
  have hl0 : (0:ℝ) < l := by linarith
  set b := (l:ℝ) / (8 * u j) with hb
  have hb0 : 0 < b := by positivity
  have hbu : b * u j = l / 8 := by rw [hb]; field_simp
  have hbbs : b ≤ bs := (looksG_side hn hM hbs hroot hb0).1 hl1
  have hBb := looks_product_bound hn hM hbs hroot hj hB hW
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  -- the difference
  have diff : ∀ e ∈ Set.Icc 0 (1 / (l:ℝ)), |shapeP S n u ((1 + e) * b) - passP S n u b e| ≤ 9e-16 * ∑ i ∈ S, n i + 2e-30 * B * expSum S n u ((1 + e) * b) := by
    intro e he
    have he1 : e * l ≤ 1 := (le_div_iff₀ hl0).mp he.2
    have he8 : e ≤ 1 / 8 := he.2.trans (one_div_le_one_div_of_le (by norm_num) hl')
    rw [passP_eq]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    have : 9e-16 * ∑ i ∈ S, n i + 2e-30 * B * expSum S n u ((1 + e) * b) = ∑ i ∈ S, n i * (9e-16 + 2e-30 * B * exp ((1 + e) * (b * u i))) := by
      unfold expSum; rw [mul_sum, mul_sum, ← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      rw [show (1 + e) * b * u i = (1 + e) * (b * u i) by ring]; ring
    rw [this]
    refine sum_le_sum fun i hi => ?_
    rw [abs_mul, abs_of_pos (hn i hi)]
    have t1 : b * u i ≤ l / 8 := by rw [← hbu]; exact mul_le_mul_of_nonneg_left (hmax i hi) hb0.le
    have t2 : e * (b * u i) ≤ e * (l / 8) := mul_le_mul_of_nonneg_left t1 he.1
    have t3 : (l:ℝ) / 8 ≤ B := by rw [← hbu]; exact (mul_le_mul_of_nonneg_right hbbs hu.le).trans hBb
    exact mul_le_mul_of_nonneg_left (unit_cut he.1 he8 hB (by linarith) (by linarith)) (hn i hi).le
  have hG : ∀ c, 0 < c → shapeP S n u c = c * expSum S n u c * looksG S n u c := fun c hc => looksG_shapeP hn hM hc
  -- the size of `shapeP` at the answer
  have key : δ ∈ Set.Icc 0 (1 / (l:ℝ)) ∧ |shapeP S n u ((1 + δ) * b)| ≤ 9e-16 * ∑ i ∈ S, n i + 2e-30 * B * expSum S n u ((1 + δ) * b) := by
    have zero_mem : (0:ℝ) ∈ Set.Icc 0 (1 / (l:ℝ)) := ⟨le_rfl, by positivity⟩
    have one_mem : 1 / (l:ℝ) ∈ Set.Icc 0 (1 / (l:ℝ)) := ⟨by positivity, le_rfl⟩
    rcases hδ with ⟨h1, h2⟩ | ⟨rfl, h2⟩
    · have := diff δ h1
      rw [h2, sub_zero] at this
      exact ⟨h1, this⟩
    · refine ⟨one_mem, ?_⟩
      have p0 : passP S n u b 0 ≤ 0 := by
        have e := passP_eq S n u b 0
        have : ∀ i, cutOff (0 * (b * u i)) = 0 := fun i => by
          rw [zero_mul, cutOff, sum_range_succ']; simp
        simp only [this, mul_zero, sum_const_zero, add_zero, one_mul] at e
        have := hG b hb0
        have := mul_nonpos_of_nonneg_of_nonpos (mul_pos hb0 (sum_pos' hn hM b)).le hl1
        linarith
      have p1 : passP S n u b (1 / l) < 0 := by
        by_contra hc
        obtain ⟨e, he, he'⟩ := intermediate_value_Icc one_mem.1 (passP_cont S n u b).continuousOn ⟨p0, not_lt.mp hc⟩
        exact h2 e he he'
      have eb : (1 + 1 / (l:ℝ)) * b = (l + 1 : ℕ) / (8 * u j) := by rw [hb]; push_cast; field_simp
      have p2 : 0 ≤ shapeP S n u ((1 + 1 / (l:ℝ)) * b) := by
        have hp : 0 < (1 + 1 / (l:ℝ)) * b := by positivity
        rw [hG _ hp]
        exact mul_nonneg (mul_pos hp (sum_pos' hn hM _)).le (by rw [eb]; exact hl2)
      have := diff _ one_mem
      rw [abs_of_nonneg p2]
      exact (by linarith [le_abs_self (shapeP S n u ((1 + 1 / (l:ℝ)) * b) - passP S n u b (1 / l))])
  have hδ0 := key.1.1
  have hc : 0 < (1 + δ) * b := by positivity
  have hE := sum_pos' hn hM ((1 + δ) * b)
  refine (look_error hn hM hbs ((looksG_zero hn hM hbs).mp hroot) hc).trans ?_
  have e : (1 + δ) * b * meanU S n u ((1 + δ) * b) - 1 = shapeP S n u ((1 + δ) * b) / expSum S n u ((1 + δ) * b) := by
    rw [shapeP_eq]; unfold meanU; field_simp
  rw [e, abs_div, abs_of_pos hE, div_le_iff₀ hE]
  refine key.2.trans ?_
  have hJ := failures_le hn hDS h0 ((1 + δ) * b)
  have hN : 0 < ∑ i ∈ S, n i := sum_pos hn ⟨j, hj⟩
  have : 9e-16 * ∑ i ∈ S, n i ≤ 9e-16 * ((∑ i ∈ S, n i) / ∑ i ∈ D, n i) * expSum S n u ((1 + δ) * b) := by
    rw [mul_assoc, div_mul_eq_mul_div]
    refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    rw [le_div_iff₀ hr]
    exact mul_le_mul_of_nonneg_left hJ hN.le
  linarith

/-- **Lemma 1 (c)** of weibull_direct_looks.rst: `1 < b* M ≤ B`, all units of the greatest age counted together. -/
theorem looks_product_between (hD : D.Nonempty) {j : ι} (hj : j ∈ S) (hmax : ∀ i ∈ S, u i ≤ u j) (hu : 0 < u j) {bs : ℝ} (hbs : 0 < bs) (hroot : looksG S n u bs = 0) {B : ℝ} (hB : 1 ≤ B)
    (hW : (B - 1) * exp (B - 1) = (∑ i ∈ S, n i - atTop S n u (u j)) / (exp 1 * atTop S n u (u j))) : 1 < bs * u j ∧ bs * u j ≤ B := by
  have hM : ∃ i ∈ S, 0 < u i := ⟨j, hj, hu⟩
  refine ⟨(above_first hn hM hbs hroot hmax).lt_of_ne fun h => ?_, looks_product_bound hn hM hbs hroot hj hB hW⟩
  -- some failure is not above the mean
  obtain ⟨k, hkD, hk0⟩ : ∃ k ∈ D, u k ≤ 0 := by
    by_contra hc
    push Not at hc
    exact (Finset.sum_pos (fun i hi => mul_pos (hn i (hDS hi)) (hc i hi)) hD).ne' h0
  have hr := (looksG_zero hn hM hbs).mp hroot
  have neg : shapeP S n u bs < 0 := by
    refine sum_neg' (fun i hi => ?_) ⟨k, hDS hkD, ?_⟩
    · have := mul_le_mul_of_nonneg_left (hmax i hi) hbs.le
      exact mul_nonpos_of_nonneg_of_nonpos (hn i hi).le (mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (by linarith))
    · have := mul_nonpos_of_nonneg_of_nonpos hbs.le hk0
      exact mul_neg_of_pos_of_neg (hn k (hDS hkD)) (mul_neg_of_pos_of_neg (exp_pos _) (by linarith))
  linarith

/-- The first two steps of the page lead somewhere, for any whole number `Q` in the place of 8: there is a place `l` with `Q ≤ l < ⌈Q B⌉` at which `G` changes its sign. -/
theorem passes_place (hD : D.Nonempty) {j : ι} (hj : j ∈ S) (hmax : ∀ i ∈ S, u i ≤ u j) (hu : 0 < u j) {bs : ℝ} (hbs : 0 < bs) (hroot : looksG S n u bs = 0) {B : ℝ} (hB : 1 ≤ B)
    (hW : (B - 1) * exp (B - 1) = (∑ i ∈ S, n i - atTop S n u (u j)) / (exp 1 * atTop S n u (u j))) {Q : ℕ} (hQ : 0 < Q) :
    ∃ l : ℕ, Q ≤ l ∧ l < ⌈Q * B⌉₊ ∧ looksG S n u (l / (Q * u j)) ≤ 0 ∧ 0 ≤ looksG S n u ((l + 1 : ℕ) / (Q * u j)) := by
  obtain ⟨h1, h2⟩ := looks_product_between hn hDS h0 hD hj hmax hu hbs hroot hB hW
  exact place_exists hn ⟨j, hj, hu⟩ hbs hroot hmax (h1.trans_le h2) h2 hQ

end Three

/-- The root of `G` is the shape of the best Weibull: with some age above the mean log age of the failures, `(a, b)` is a best Weibull if and only if `b > 0` is the root of `G` and `a` the scale at which the sum of
`n (x / a) ^ b` over all units is the number of failures, that is `(∑ n x ^ b / r) ^ (1 / b)`. -/
theorem looks_best_iff [DecidableEq ι] {S D : Finset ι} {n x : ι → ℝ} (hDS : D ⊆ S) (hD : D.Nonempty) (hn : ∀ i ∈ S, 0 < n i) (hx : ∀ i ∈ S, 0 < x i) (hM : ∃ i ∈ S, 0 < centred D n x i) (a b : ℝ) :
    IsBest (runningRows S D n x) a b ↔ 0 < a ∧ 0 < b ∧ looksG S n (centred D n x) b = 0 ∧ ∑ i ∈ S, n i * (x i / a) ^ b = ∑ i ∈ D, n i := by
  rw [running_best_iff hDS hD hn hx hM a b]
  constructor
  · rintro ⟨h1, h2, h3, h4⟩; exact ⟨h1, h2, (looksG_zero hn hM h2).mpr h3, h4⟩
  · rintro ⟨h1, h2, h3, h4⟩; exact ⟨h1, h2, (looksG_zero hn hM h2).mp h3, h4⟩

end Surpyval.DirectLooksPasses

#print axioms Surpyval.DirectLooksPasses.looks_slope_rises
#print axioms Surpyval.DirectLooksPasses.looks_one_root
#print axioms Surpyval.DirectLooksPasses.looks_product_bound
#print axioms Surpyval.DirectLooksPasses.place_exists
#print axioms Surpyval.DirectLooksPasses.pass_exists
#print axioms Surpyval.DirectLooksPasses.passes_near
#print axioms Surpyval.DirectLooksPasses.looks_product_between
#print axioms Surpyval.DirectLooksPasses.passes_place
#print axioms Surpyval.DirectLooksPasses.looks_best_iff
