import SurpyvalProofs.GeneralBest

/-!
# An InverseGaussian with an offset, on failures only

Theorems 3 and 4 of `docs/proofs/offsets_mixtures.rst`. The failures are at the ages `x i`, not all the same, with the weights
`n i`; `x₁` is the first. `s` in `(0, 1)` stands for the offset at the distance `1 / s` before the mean, in units of the
distance from the mean to `x₁`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesInverse

open GeneralBest

variable {ι : Type*} [Fintype ι]

/-- The density of an InverseGaussian at the time `w` since the offset (`InverseGaussian.df`). -/
noncomputable def igf (mu lam w : ℝ) : ℝ := √(lam / (2 * π * w ^ 3)) * exp (-(lam * (w - mu) ^ 2 / (2 * mu ^ 2 * w)))

/-- The log-likelihood of failures at the ages `x` with the offset `γ`. -/
noncomputable def igLik (x n : ι → ℝ) (γ mu lam : ℝ) : ℝ := ∑ i, n i * log (igf mu lam (x i - γ))

/-- The data: weights above 0, `x₁` the first age, and not all ages the same. -/
structure Ages (x n : ι → ℝ) (x₁ : ℝ) : Prop where
  pos : ∀ i, 0 < n i
  first : ∀ i, x₁ ≤ x i
  isAge : ∃ i, x i = x₁
  other : ∃ i, x i ≠ x₁

/-- `E` of the page: the mean over the units. -/
noncomputable def E (n g : ι → ℝ) : ℝ := (∑ i, n i * g i) / ∑ i, n i

/-- The ages from their mean, in units of the distance from it to `x₁`. -/
noncomputable def d (x n : ι → ℝ) (x₁ : ℝ) (i : ι) : ℝ := (x i - E n x) / (E n x - x₁)

/-- `D` of the page. -/
noncomputable def pD (n d : ι → ℝ) (s : ℝ) : ℝ := -E n fun i => log (1 + s * d i)

/-- `C` of the page. -/
noncomputable def pC (n d : ι → ℝ) (s : ℝ) : ℝ := E n fun i => d i ^ 2 / (1 + s * d i)

/-- `P` of the page. -/
noncomputable def pP (n d : ι → ℝ) (s : ℝ) : ℝ := 3 / 2 * pD n d s - 1 / 2 * log (pC n d s)

open Classical in
/-- `f`: the share of the units that failed at `x₁`. -/
noncomputable def share (x n : ι → ℝ) (x₁ : ℝ) : ℝ := E n fun i => if x i = x₁ then 1 else 0

variable {x n : ι → ℝ} {x₁ : ℝ}

namespace Ages

lemma total (h : Ages x n x₁) : 0 < ∑ i, n i := by
  obtain ⟨i, -⟩ := h.isAge
  exact Finset.sum_pos (fun i _ => h.pos i) ⟨i, Finset.mem_univ i⟩

end Ages

lemma E_add (n g g' : ι → ℝ) : E n (fun i => g i + g' i) = E n g + E n g' := by
  simp only [E, mul_add, Finset.sum_add_distrib, add_div]

lemma E_mul (n g : ι → ℝ) (c : ℝ) : E n (fun i => c * g i) = c * E n g := by
  simp only [E]; rw [← mul_div_assoc, Finset.mul_sum]; congr 1; exact Finset.sum_congr rfl fun i _ => by ring

lemma E_const (h : 0 < ∑ i, n i) (c : ℝ) : E n (fun _ => c) = c := by
  simp only [E, ← Finset.sum_mul]; field_simp

lemma E_pos (hn : ∀ i, 0 < n i) {g : ι → ℝ} (hg : ∀ i, 0 ≤ g i) (h : ∃ i, 0 < g i) : 0 < E n g := by
  obtain ⟨i, hi⟩ := h
  exact div_pos (Finset.sum_pos' (fun j _ => mul_nonneg (hn j).le (hg j)) ⟨i, Finset.mem_univ i, mul_pos (hn i) hi⟩)
    (Finset.sum_pos (fun i _ => hn i) ⟨i, Finset.mem_univ i⟩)

lemma sum_E (h : 0 < ∑ i, n i) (g : ι → ℝ) : ∑ i, n i * g i = (∑ i, n i) * E n g := by
  rw [E]; field_simp

/-! ## With the offset held -/

lemma log_igf {mu lam w : ℝ} (hl : 0 < lam) (hw : 0 < w) :
    log (igf mu lam w) = 1 / 2 * log lam - 1 / 2 * log (2 * π) - 3 / 2 * log w - lam / 2 * ((w - mu) ^ 2 / (mu ^ 2 * w)) := by
  have hp : 0 < 2 * π * w ^ 3 := by positivity
  rw [igf, log_mul (sqrt_pos.mpr (div_pos hl hp)).ne' (exp_ne_zero _), log_exp, log_sqrt (div_pos hl hp).le, log_div hl.ne' hp.ne',
    log_mul (by positivity) (by positivity), log_pow]
  push_cast; ring

/-- The mean of `(w - μ)² / (μ² w)`: least at the mean `A` of the ages. -/
lemma mean_q (h : 0 < ∑ i, n i) {w : ι → ℝ} (hw : ∀ i, 0 < w i) {mu : ℝ} (hmu : 0 < mu) (hA : E n w ≠ 0) :
    E n (fun i => (w i - mu) ^ 2 / (mu ^ 2 * w i)) = (E n fun i => 1 / w i) - 1 / E n w + E n w * (1 / mu - 1 / E n w) ^ 2 := by
  have e : (fun i => (w i - mu) ^ 2 / (mu ^ 2 * w i)) = fun i => 1 / mu ^ 2 * w i + (-(2 / mu) + 1 / w i) := by
    funext i; have := (hw i).ne'; field_simp; ring
  rw [e, E_add, E_mul, E_add, E_const h]
  field_simp; ring

/-- `½ log λ - λ q / 2` is highest at `λ = 1 / q`, and only there. -/
lemma best_lam {q lam : ℝ} (hq : 0 < q) (hl : 0 < lam) : 1 / 2 * log lam - lam / 2 * q ≤ -(1 / 2) * log q - 1 / 2 ∧
    (lam ≠ 1 / q → 1 / 2 * log lam - lam / 2 * q < -(1 / 2) * log q - 1 / 2) := by
  have h0 : 0 < lam * q := mul_pos hl hq
  have e := log_mul hl.ne' hq.ne'
  constructor
  · have := log_le_sub_one_of_pos h0; linarith
  · intro hne
    have := log_lt_sub_one_of_pos h0 fun hc => hne (by rw [eq_div_iff hq.ne']; exact hc)
    linarith

/-- The best value with the offset held, for the ages `w` from it. -/
noncomputable def heldBest (n w : ι → ℝ) : ℝ :=
  (∑ i, n i) * (-(1 / 2) * log (2 * π) - 1 / 2 - 3 / 2 * E n (fun i => log (w i)) -
    1 / 2 * log ((E n fun i => 1 / w i) - 1 / E n w))

lemma harmonic_gap (hn : ∀ i, 0 < n i) {w : ι → ℝ} (hw : ∀ i, 0 < w i) (hne : ∃ i, w i ≠ E n w) (hA : 0 < E n w) :
    0 < (E n fun i => 1 / w i) - 1 / E n w := by
  have hN : 0 < ∑ i, n i := by
    obtain ⟨i, -⟩ := hne
    exact Finset.sum_pos (fun i _ => hn i) ⟨i, Finset.mem_univ i⟩
  have h := mean_q hN hw hA hA.ne'
  rw [sub_self, zero_pow two_ne_zero, mul_zero, add_zero] at h
  rw [← h]
  refine E_pos hn (fun i => div_nonneg (sq_nonneg _) (mul_pos (pow_pos hA 2) (hw i)).le) ?_
  obtain ⟨i, hi⟩ := hne
  exact ⟨i, div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hi)) (mul_pos (pow_pos hA 2) (hw i))⟩

/-- With the offset held the best `(μ, λ)` is one point: `μ` the mean `A` of the ages from the offset, `1 / λ` the mean of their
inverses less `1 / A`. -/
theorem inverse_held_best (hn : ∀ i, 0 < n i) {γ : ℝ} (hw : ∀ i, 0 < x i - γ) (hne : ∃ i, x i - γ ≠ E n fun i => x i - γ) :
    let A := E n fun i => x i - γ
    let lam' := 1 / ((E n fun i => 1 / (x i - γ)) - 1 / A)
    0 < A ∧ 0 < lam' ∧ igLik x n γ A lam' = heldBest n (fun i => x i - γ) ∧
      ∀ mu lam, 0 < mu → 0 < lam → (mu, lam) ≠ (A, lam') → igLik x n γ mu lam < heldBest n fun i => x i - γ := by
  intro A lam'
  have hN : 0 < ∑ i, n i := by
    obtain ⟨i, -⟩ := hne
    exact Finset.sum_pos (fun i _ => hn i) ⟨i, Finset.mem_univ i⟩
  have hA : 0 < A := by
    obtain ⟨i, -⟩ := hne
    exact E_pos hn (fun i => (hw i).le) ⟨i, hw i⟩
  set q := (E n fun i => 1 / (x i - γ)) - 1 / A with hqdef
  have hq : 0 < q := harmonic_gap hn hw hne hA
  have val (mu lam : ℝ) (hmu : 0 < mu) (hl : 0 < lam) : igLik x n γ mu lam = (∑ i, n i) * (1 / 2 * log lam - 1 / 2 * log (2 * π) -
      3 / 2 * E n (fun i => log (x i - γ)) - lam / 2 * (q + A * (1 / mu - 1 / A) ^ 2)) := by
    have e : igLik x n γ mu lam = (∑ i, n i) * E n fun i => (1 / 2 * log lam - 1 / 2 * log (2 * π)) + (-(3 / 2) * log (x i - γ) +
        -(lam / 2) * ((x i - γ - mu) ^ 2 / (mu ^ 2 * (x i - γ)))) := by
      rw [← sum_E hN]
      exact Finset.sum_congr rfl fun i _ => by rw [log_igf hl (hw i)]; ring
    rw [e, E_add, E_const hN, E_add, E_mul, E_mul, mean_q hN hw hmu hA.ne']; ring
  refine ⟨hA, one_div_pos.mpr hq, ?_, fun mu lam hmu hl hne => ?_⟩
  · rw [val A lam' hA (one_div_pos.mpr hq), heldBest, sub_self, zero_pow two_ne_zero, mul_zero, add_zero]
    have e1 : lam' * q = 1 := one_div_mul_cancel hq.ne'
    have e2 : log lam' = -log q := by rw [show lam' = 1 / q from rfl, one_div, log_inv]
    rw [e2]
    congr 1; linear_combination -(1 / 2) * e1
  · rw [val mu lam hmu hl, heldBest]
    refine mul_lt_mul_of_pos_left ?_ hN
    obtain ⟨h1, h2⟩ := best_lam hq hl
    have h3 : 0 ≤ lam / 2 * (A * (1 / mu - 1 / A) ^ 2) := by positivity
    by_cases hlam : lam = lam'
    · have hmu' : mu ≠ A := fun hc => hne (by rw [hc, hlam])
      have h4 : 1 / mu - 1 / A ≠ 0 := fun hc => hmu' (by simpa using sub_eq_zero.mp hc)
      have h5 : 0 < lam / 2 * (A * (1 / mu - 1 / A) ^ 2) := by positivity
      linarith
    · have := h2 hlam; linarith

/-! ## In the coordinate `s` -/

lemma mean_beyond (h : Ages x n x₁) : x₁ < E n x := by
  have hN := h.total
  have h1 : 0 < E n fun i => x i + -x₁ := by
    refine E_pos h.pos (fun i => by linarith [h.first i]) ?_
    obtain ⟨i, hi⟩ := h.other
    exact ⟨i, by linarith [lt_of_le_of_ne (h.first i) (Ne.symm hi)]⟩
  rw [E_add, E_const hN] at h1; linarith

lemma d_ge (h : Ages x n x₁) (i : ι) : -1 ≤ d x n x₁ i ∧ (d x n x₁ i = -1 ↔ x i = x₁) := by
  have hc := sub_pos.mpr (mean_beyond h)
  constructor
  · rw [d, le_div_iff₀ hc]; linarith [h.first i]
  · rw [d, div_eq_iff hc.ne']; constructor <;> intro h <;> linarith

lemma d_mean (h : Ages x n x₁) : E n (d x n x₁) = 0 := by
  have e : d x n x₁ = fun i => 1 / (E n x - x₁) * (x i + -E n x) := by funext i; rw [d]; ring
  rw [e, E_mul, E_add, E_const h.total]; ring

lemma one_add_pos (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) (i : ι) : 0 < 1 + s * d x n x₁ i := by
  have := mul_le_mul_of_nonneg_left (d_ge h i).1 hs.1; linarith [hs.2]

lemma pC_pos (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) : 0 < pC n (d x n x₁) s := by
  refine E_pos h.pos (fun i => div_nonneg (sq_nonneg _) (one_add_pos h hs i).le) ?_
  obtain ⟨i, hi⟩ := h.isAge
  refine ⟨i, div_pos ?_ (one_add_pos h hs i)⟩
  rw [(d_ge h i).2.mpr hi]; norm_num

/-- The offset that `s` stands for. -/
noncomputable def offsetAt (x n : ι → ℝ) (x₁ s : ℝ) : ℝ := E n x - (E n x - x₁) / s

lemma offsetAt_lt (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) : offsetAt x n x₁ s < x₁ := by
  have hc := sub_pos.mpr (mean_beyond h)
  have : E n x - x₁ < (E n x - x₁) / s := by rw [lt_div_iff₀ hs.1]; nlinarith [hs.2]
  unfold offsetAt; linarith

lemma offsetAt_onto (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : ∃ s ∈ Ioo (0 : ℝ) 1, offsetAt x n x₁ s = γ := by
  have hc := sub_pos.mpr (mean_beyond h)
  have hg : 0 < E n x - γ := by linarith
  refine ⟨(E n x - x₁) / (E n x - γ), ⟨div_pos hc hg, (div_lt_one hg).mpr (by linarith)⟩, ?_⟩
  unfold offsetAt; field_simp; ring

/-- What `P` leaves out: it does not depend on the offset. -/
noncomputable def fixedPart (x n : ι → ℝ) (x₁ : ℝ) : ℝ := -(1 / 2) * log (2 * π) - 1 / 2 - log (E n x - x₁)

/-- **Theorem 3** of offsets_mixtures.rst, its first sentence: with the offset held at `s` the best `(μ, λ)` is one point, and the
log-likelihood of a unit there is `P s` plus a constant. -/
theorem inverse_offset_profile (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) :
    ∃ mu lam, 0 < mu ∧ 0 < lam ∧
      igLik x n (offsetAt x n x₁ s) mu lam = (∑ i, n i) * (pP n (d x n x₁) s + fixedPart x n x₁) ∧
      ∀ mu' lam', 0 < mu' → 0 < lam' → (mu', lam') ≠ (mu, lam) →
        igLik x n (offsetAt x n x₁ s) mu' lam' < (∑ i, n i) * (pP n (d x n x₁) s + fixedPart x n x₁) := by
  have hN := h.total
  have hc := sub_pos.mpr (mean_beyond h)
  set c := E n x - x₁ with hcdef
  have hs' : s ∈ Ico (0 : ℝ) 1 := ⟨hs.1.le, hs.2⟩
  have hs0 := hs.1
  have w_is (i : ι) : x i - offsetAt x n x₁ s = c / s * (1 + s * d x n x₁ i) := by
    have : x i - E n x = c * d x n x₁ i := by rw [d, ← hcdef]; field_simp
    unfold offsetAt; rw [← hcdef]; field_simp; linear_combination s * this
  have hw (i : ι) : 0 < x i - offsetAt x n x₁ s := by rw [w_is]; exact mul_pos (div_pos hc hs0) (one_add_pos h hs' i)
  have hA : (E n fun i => x i - offsetAt x n x₁ s) = c / s := by
    simp only [w_is, E_mul, E_add, E_const hN, d_mean h]; ring
  have hne : ∃ i, x i - offsetAt x n x₁ s ≠ E n fun i => x i - offsetAt x n x₁ s := by
    obtain ⟨i, hi⟩ := h.isAge
    refine ⟨i, ?_⟩
    rw [hA, w_is, (d_ge h i).2.mpr hi]
    have := div_pos hc hs0
    nlinarith
  obtain ⟨a1, a2, a3, a4⟩ := inverse_held_best h.pos hw hne
  have key : heldBest n (fun i => x i - offsetAt x n x₁ s) = (∑ i, n i) * (pP n (d x n x₁) s + fixedPart x n x₁) := by
    unfold heldBest
    rw [hA]
    -- the mean of the logs
    have e1 : (E n fun i => log (x i - offsetAt x n x₁ s)) = log c - log s - pD n (d x n x₁) s := by
      have : (fun i => log (x i - offsetAt x n x₁ s)) = fun i => (log c - log s) + log (1 + s * d x n x₁ i) := by
        funext i; rw [w_is, log_mul (div_pos hc hs0).ne' (one_add_pos h hs' i).ne', log_div hc.ne' hs0.ne']
      rw [this, E_add, E_const hN, pD]; ring
    -- and of the inverses
    have e2 : (E n fun i => 1 / (x i - offsetAt x n x₁ s)) - 1 / (c / s) = s ^ 3 / c * pC n (d x n x₁) s := by
      have : (fun i => 1 / (x i - offsetAt x n x₁ s)) =
          fun i => s / c + (-(s ^ 2 / c) * d x n x₁ i + s ^ 3 / c * (d x n x₁ i ^ 2 / (1 + s * d x n x₁ i))) := by
        funext i
        have := (one_add_pos h hs' i).ne'
        rw [w_is]; field_simp; ring
      rw [this, E_add, E_const hN, E_add, E_mul, E_mul, d_mean h, pC, one_div_div]; ring
    rw [e1, e2, log_mul (by positivity) (pC_pos h hs').ne', log_div (by positivity) hc.ne', log_pow]
    unfold pP fixedPart
    rw [← hcdef]; push_cast; ring
  rw [key] at a3 a4
  exact ⟨_, _, a1, a2, a3, a4⟩

/-! ## Next to the first failure -/

open Classical in
/-- The part of `D` that has a limit at `s = 1`. -/
noncomputable def restD (x n : ι → ℝ) (x₁ s : ℝ) : ℝ := -E n fun i => if x i = x₁ then 0 else log (1 + s * d x n x₁ i)

open Classical in
/-- `c` of Theorem 4: the part of `C` that has a limit at `s = 1`. -/
noncomputable def restC (x n : ι → ℝ) (x₁ s : ℝ) : ℝ := E n fun i => if x i = x₁ then 0 else d x n x₁ i ^ 2 / (1 + s * d x n x₁ i)

lemma share_pos (h : Ages x n x₁) : 0 < share x n x₁ := by
  classical
  refine E_pos h.pos (fun i => by split_ifs <;> norm_num) ?_
  obtain ⟨i, hi⟩ := h.isAge
  exact ⟨i, by simp [hi]⟩

lemma D_split (h : Ages x n x₁) (s : ℝ) : pD n (d x n x₁) s = -(share x n x₁ * log (1 - s)) + restD x n x₁ s := by
  classical
  have : (fun i => log (1 + s * d x n x₁ i)) =
      fun i => log (1 - s) * (if x i = x₁ then 1 else 0) + if x i = x₁ then 0 else log (1 + s * d x n x₁ i) := by
    funext i
    split_ifs with hi
    · rw [(d_ge h i).2.mpr hi]; ring_nf
    · ring
  rw [pD, this, E_add, E_mul, restD, share]; ring

lemma C_split (h : Ages x n x₁) (s : ℝ) : pC n (d x n x₁) s = share x n x₁ / (1 - s) + restC x n x₁ s := by
  classical
  have : (fun i => d x n x₁ i ^ 2 / (1 + s * d x n x₁ i)) =
      fun i => 1 / (1 - s) * (if x i = x₁ then 1 else 0) + if x i = x₁ then 0 else d x n x₁ i ^ 2 / (1 + s * d x n x₁ i) := by
    funext i
    split_ifs with hi
    · rw [(d_ge h i).2.mpr hi]; ring_nf
    · ring
  rw [pC, this, E_add, E_mul, restC, share]; ring

lemma later_pos (h : Ages x n x₁) {i : ι} (hi : x i ≠ x₁) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) : 0 < 1 + s * d x n x₁ i := by
  have h1 : -1 < d x n x₁ i := lt_of_le_of_ne (d_ge h i).1 fun hc => hi ((d_ge h i).2.mp hc.symm)
  rcases hs.1.eq_or_lt with rfl | h0
  · simp
  · nlinarith [hs.2]

lemma restC_nonneg (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) : 0 ≤ restC x n x₁ s := by
  classical
  refine div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (h.pos i).le ?_) h.total.le
  dsimp only
  split_ifs with hi
  · exact le_rfl
  · exact div_nonneg (sq_nonneg _) (later_pos h hi hs).le

lemma rest_continuous (h : Ages x n x₁) : ContinuousOn (restD x n x₁) (Icc 0 1) ∧ ContinuousOn (restC x n x₁) (Icc 0 1) := by
  classical
  have hl (a : ℝ) : ContinuousOn (fun s : ℝ => 1 + s * a) (Icc 0 1) := by fun_prop
  have t1 (i : ι) : ContinuousOn (fun s : ℝ => if x i = x₁ then 0 else log (1 + s * d x n x₁ i)) (Icc 0 1) := by
    by_cases hi : x i = x₁
    · simp only [hi, ite_true]; exact continuousOn_const
    · simp only [hi, ite_false]; exact (hl _).log fun s hs => (later_pos h hi hs).ne'
  have t2 (i : ι) : ContinuousOn (fun s : ℝ => if x i = x₁ then 0 else d x n x₁ i ^ 2 / (1 + s * d x n x₁ i)) (Icc 0 1) := by
    by_cases hi : x i = x₁
    · simp only [hi, ite_true]; exact continuousOn_const
    · simp only [hi, ite_false]; exact continuousOn_const.div (hl _) fun s hs => (later_pos h hi hs).ne'
  constructor
  · unfold restD E
    exact ((continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (t1 i)).div_const _).neg
  · unfold restC E
    exact (continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (t2 i)).div_const _

/-- What is left of `P` when its growth at `s = 1` is taken off. -/
noncomputable def restP (x n : ι → ℝ) (x₁ s : ℝ) : ℝ :=
  3 / 2 * restD x n x₁ s - 1 / 2 * log (share x n x₁ + (1 - s) * restC x n x₁ s)

lemma restP_continuous (h : Ages x n x₁) : ContinuousOn (restP x n x₁) (Icc 0 1) := by
  obtain ⟨h1, h2⟩ := rest_continuous h
  refine (continuousOn_const.mul h1).sub (continuousOn_const.mul (ContinuousOn.log (continuousOn_const.add
    ((by fun_prop : ContinuousOn (fun s : ℝ => 1 - s) _).mul h2)) fun s hs => ?_))
  have := mul_nonneg (sub_nonneg.mpr hs.2) (restC_nonneg h hs)
  have := share_pos h
  linarith

lemma P_split (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ico (0 : ℝ) 1) :
    pP n (d x n x₁) s = (1 - 3 * share x n x₁) / 2 * log (1 - s) + restP x n x₁ s := by
  have hv : 0 < 1 - s := by linarith [hs.2]
  have h1 := mul_nonneg hv.le (restC_nonneg h ⟨hs.1, hs.2.le⟩)
  have h2 := share_pos h
  have e : pC n (d x n x₁) s = (share x n x₁ + (1 - s) * restC x n x₁ s) / (1 - s) := by rw [C_split h]; field_simp
  rw [pP, e, D_split h, log_div (by linarith) hv.ne', restP]; ring

lemma P_continuous (h : Ages x n x₁) : ContinuousOn (pP n (d x n x₁)) (Ico 0 1) := by
  refine ContinuousOn.congr (f := fun s => (1 - 3 * share x n x₁) / 2 * log (1 - s) + restP x n x₁ s) ?_ fun s hs => P_split h hs
  exact (continuousOn_const.mul (ContinuousOn.log (by fun_prop) fun s hs => by have := hs.2; linarith)).add
    ((restP_continuous h).mono Ico_subset_Icc_self)

lemma log_gap : Tendsto (fun s : ℝ => log (1 - s)) (𝓝[<] 1) atBot := by
  refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩)
  · have := (by fun_prop : Continuous fun s : ℝ => 1 - s).tendsto 1
    rw [sub_self] at this; exact this.mono_left nhdsWithin_le_nhds
  · filter_upwards [self_mem_nhdsWithin] with s hs; exact sub_pos.mpr (mem_Iio.mp hs)

lemma restP_limit (h : Ages x n x₁) : Tendsto (restP x n x₁) (𝓝[<] 1) (𝓝 (restP x n x₁ 1)) := by
  have h1 := restP_continuous h 1 (right_mem_Icc.mpr zero_le_one)
  refine Tendsto.mono_left h1 ?_
  rw [← nhdsWithin_Ioo_eq_nhdsLT (show (0 : ℝ) < 1 by norm_num)]
  exact nhdsWithin_mono _ Ioo_subset_Icc_self

lemma near_one {q : ℝ → Prop} (h : ∀ᶠ s in 𝓝[<] (1 : ℝ), q s) : ∃ s ∈ Ioo (0 : ℝ) 1, q s :=
  have h0 : ∀ᶠ s in 𝓝[<] (1 : ℝ), s ∈ Ioo (0 : ℝ) 1 := Ioo_mem_nhdsLT (by norm_num)
  (h0.and h).exists

/-- **Theorem 3 (a)** of offsets_mixtures.rst: if more than a third of the units failed at the first age, the likelihood of an
InverseGaussian with an offset has no upper limit. -/
theorem inverse_offset_no_limit (h : Ages x n x₁) (hf : 1 / 3 < share x n x₁) (B : ℝ) :
    ∃ γ < x₁, ∃ mu lam, 0 < mu ∧ 0 < lam ∧ B < igLik x n γ mu lam := by
  have hN := h.total
  have h1 : Tendsto (fun s => (1 - 3 * share x n x₁) / 2 * log (1 - s) + restP x n x₁ s) (𝓝[<] 1) atTop :=
    (log_gap.const_mul_atBot_of_neg (by linarith)).atTop_add (restP_limit h)
  obtain ⟨s, hs, hP⟩ := near_one (h1.eventually_gt_atTop (B / (∑ i, n i) - fixedPart x n x₁))
  obtain ⟨mu, lam, hmu, hl, e, -⟩ := inverse_offset_profile h hs
  refine ⟨_, offsetAt_lt h hs, mu, lam, hmu, hl, ?_⟩
  rw [e, P_split h ⟨hs.1.le, hs.2⟩, ← div_lt_iff₀' hN]; linarith

/-- The parameters of an InverseGaussian with an offset before `x₁`. -/
def members (x₁ : ℝ) : Set (ℝ × ℝ × ℝ) := {q | q.1 < x₁ ∧ 0 < q.2.1 ∧ 0 < q.2.2}

/-- **Theorem 3 (b)** of offsets_mixtures.rst: if less than a third of the units failed at the first age, there is a highest
point exactly where `P s ≥ P 0` for some `s` between 0 and 1. -/
theorem inverse_offset_best_iff (h : Ages x n x₁) (hf : share x n x₁ < 1 / 3) :
    (∃ q, Highest (fun q : ℝ × ℝ × ℝ => igLik x n q.1 q.2.1 q.2.2) (members x₁) q) ↔
      ∃ s ∈ Ioo (0 : ℝ) 1, pP n (d x n x₁) 0 ≤ pP n (d x n x₁) s := by
  have hN := h.total
  have le (s : ℝ) (hs : s ∈ Ioo (0 : ℝ) 1) (mu lam : ℝ) (hmu : 0 < mu) (hl : 0 < lam) :
      igLik x n (offsetAt x n x₁ s) mu lam ≤ (∑ i, n i) * (pP n (d x n x₁) s + fixedPart x n x₁) := by
    obtain ⟨mu', lam', -, -, e, hlt⟩ := inverse_offset_profile h hs
    by_cases hc : (mu, lam) = (mu', lam')
    · obtain ⟨rfl, rfl⟩ := Prod.mk.injEq _ _ _ _ ▸ hc; exact e.le
    · exact (hlt mu lam hmu hl hc).le
  constructor
  · rintro ⟨⟨γ, mu, lam⟩, ⟨hγ, hmu, hl⟩, htop⟩
    obtain ⟨s, hs, rfl⟩ := offsetAt_onto h hγ
    refine ⟨s, hs, ?_⟩
    -- `P s` is at least as high as `P` on `(0, 1)`, and so as `P 0`
    have hall : ∀ t ∈ Ioo (0 : ℝ) 1, pP n (d x n x₁) t ≤ pP n (d x n x₁) s := by
      intro t ht
      obtain ⟨mu', lam', hmu', hl', e, -⟩ := inverse_offset_profile h ht
      have h1 := htop (offsetAt x n x₁ t, mu', lam') ⟨offsetAt_lt h ht, hmu', hl'⟩
      have h2 := le s hs mu lam hmu hl
      simp only at h1
      rw [e] at h1
      have := le_of_mul_le_mul_left (h1.trans h2) hN
      linarith
    have hc : Tendsto (pP n (d x n x₁)) (𝓝[>] 0) (𝓝 (pP n (d x n x₁) 0)) := by
      have := P_continuous h 0 (left_mem_Ico.mpr one_pos)
      refine Tendsto.mono_left this ?_
      rw [← nhdsWithin_Ioo_eq_nhdsGT (show (0 : ℝ) < 1 by norm_num)]
      exact nhdsWithin_mono _ Ioo_subset_Ico_self
    exact le_of_tendsto hc (by filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with t ht using hall t ht)
  · rintro ⟨s₀, hs₀, h0⟩
    -- `P` has a highest value on `[0, 1)`
    have hlim : Tendsto (pP n (d x n x₁)) (𝓝[<] 1) atBot := by
      refine Tendsto.congr' ?_ ((log_gap.const_mul_atBot (show 0 < (1 - 3 * share x n x₁) / 2 by linarith)).atBot_add (restP_limit h))
      filter_upwards [Ioo_mem_nhdsLT (show (0 : ℝ) < 1 by norm_num)] with t ht
      exact (P_split h ⟨ht.1.le, ht.2⟩).symm
    obtain ⟨u, hu, hu'⟩ := (mem_nhdsLT_iff_exists_Ioo_subset).mp (hlim.eventually (eventually_lt_atBot (pP n (d x n x₁) s₀)))
    have hu : u < 1 := hu
    set v := max u s₀ with hv
    have hv1 : v < 1 := max_lt hu hs₀.2
    have hs₀v : s₀ ∈ Icc 0 v := ⟨hs₀.1.le, le_max_right _ _⟩
    obtain ⟨s, hsm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨s₀, hs₀v⟩ ((P_continuous h).mono fun t ht => ⟨ht.1, lt_of_le_of_lt ht.2 hv1⟩)
    have hall : ∀ t ∈ Ico (0 : ℝ) 1, pP n (d x n x₁) t ≤ pP n (d x n x₁) s := by
      intro t ht
      rcases le_or_gt t v with h1 | h1
      · exact hmax ⟨ht.1, h1⟩
      · have := hu' ⟨lt_of_le_of_lt (le_max_left _ _) h1, ht.2⟩
        exact (le_of_lt this).trans (hmax hs₀v)
    -- if it is at 0, it is at `s₀` too
    obtain ⟨s', hs', hs'top⟩ : ∃ s' ∈ Ioo (0 : ℝ) 1, ∀ t ∈ Ico (0 : ℝ) 1, pP n (d x n x₁) t ≤ pP n (d x n x₁) s' := by
      rcases hsm.1.eq_or_lt with h2 | h2
      · exact ⟨s₀, hs₀, fun t ht => (hall t ht).trans (by rw [← h2]; exact h0)⟩
      · exact ⟨s, ⟨h2, lt_of_le_of_lt hsm.2 hv1⟩, hall⟩
    obtain ⟨mu, lam, hmu, hl, e, -⟩ := inverse_offset_profile h hs'
    refine ⟨(offsetAt x n x₁ s', mu, lam), ⟨offsetAt_lt h hs', hmu, hl⟩, ?_⟩
    rintro ⟨γ, mu', lam'⟩ ⟨hγ, hmu', hl'⟩
    obtain ⟨t, ht, rfl⟩ := offsetAt_onto h hγ
    change igLik x n (offsetAt x n x₁ t) mu' lam' ≤ igLik x n (offsetAt x n x₁ s') mu lam
    rw [e]
    refine (le t ht mu' lam' hmu' hl').trans (mul_le_mul_of_nonneg_left ?_ hN.le)
    linarith [hs'top t ⟨ht.1.le, ht.2⟩]

end Surpyval.OffsetsMixturesInverse

#print axioms Surpyval.OffsetsMixturesInverse.inverse_held_best
#print axioms Surpyval.OffsetsMixturesInverse.inverse_offset_profile
#print axioms Surpyval.OffsetsMixturesInverse.inverse_offset_no_limit
#print axioms Surpyval.OffsetsMixturesInverse.inverse_offset_best_iff
