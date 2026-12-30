import SurpyvalProofs.StripKinds
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.RingTheory.Polynomial.Cyclotomic.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Arg

/-!
# Counting the peaks by going round them

Parts of `docs/proofs/turning_count.rst`.

* **Theorem 1**, for a polynomial: the mean of `log |G|` over `N` points of a ring, on two rings, gives the number of zeros inside both, with the error that the page has (`ring_count`), which goes to 0 (`ring_count_tendsto`).
* **Theorem 3**, the step from one arc to the next: where two lines meet, both nearer to the slope than to 0, the principal values of the two turns add up to the one from line to line (`turn_adds`).
* **Theorem 4**: a ring with `N` level points, and `N` places apart from each other that hold one each, has no other (`brackets_hold_one`).
* **Theorem 5 (b), (c)** and **Theorem 7 (b)**, the step from the signs to the claim: with the slope in `log k` above 0 at one `k` and below 0 at a larger one, and the slope in `b` not 0 between them, there is no level point at that `b` (`no_flat_between`).
-/

open Real Set Filter Topology

namespace Surpyval.Turning

/-! ## Theorem 1: the number as a limit -/

/-- The `N` points on the ring of radius `R` about 0. -/
noncomputable def ringPoint (N : ℕ) (R : ℝ) (j : ℕ) : ℂ := R * Complex.exp (2 * π * Complex.I / N) ^ j

/-- The mean of `log |G|` over them. -/
noncomputable def meanLog (G : ℂ → ℂ) (N : ℕ) (R : ℝ) : ℝ := (∑ j ∈ Finset.range N, log ‖G (ringPoint N R j)‖) / N

lemma prod_ring {N : ℕ} (hN : 0 < N) (R : ℝ) (a : ℂ) : ∏ j ∈ Finset.range N, ‖ringPoint N R j - a‖ = ‖(R : ℂ) ^ N - a ^ N‖ := by
  have : NeZero N := ⟨hN.ne'⟩
  have hz := Complex.isPrimitiveRoot_exp N hN.ne'
  have h := hz.pow_sub_pow_eq_prod_sub_mul a (R : ℂ) hN
  have e : Polynomial.nthRootsFinset N (1 : ℂ) = (Finset.range N).image fun j => Complex.exp (2 * π * Complex.I / N) ^ j := by
    ext z
    rw [Polynomial.mem_nthRootsFinset hN, Finset.mem_image]
    constructor
    · intro hz1
      obtain ⟨i, hi, e⟩ := hz.eq_pow_of_pow_eq_one hz1
      exact ⟨i, Finset.mem_range.mpr hi, e⟩
    · rintro ⟨i, -, rfl⟩
      rw [← pow_mul, mul_comm i N, pow_mul, hz.pow_eq_one, one_pow]
  rw [e, Finset.prod_image] at h
  · rw [norm_sub_rev, h, norm_prod]
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [norm_sub_rev, ringPoint, mul_comm]
  · intro i hi j hj hij
    exact hz.pow_inj (Finset.mem_range.mp hi) (Finset.mem_range.mp hj) hij

/-- The mean of `log |v - a|` over the ring, for an `a` inside. -/
lemma mean_one {N : ℕ} (hN : 0 < N) {R : ℝ} {a : ℂ} (ha : ‖a‖ < R) :
    (∀ j, ringPoint N R j - a ≠ 0) ∧ (∑ j ∈ Finset.range N, log ‖ringPoint N R j - a‖) = N * log R + log ‖1 - (a / R) ^ N‖ := by
  have R0 : 0 < R := (norm_nonneg a).trans_lt ha
  have off : ∀ j, ringPoint N R j - a ≠ 0 := by
    intro j hj
    have hz := (Complex.isPrimitiveRoot_exp N hN.ne').norm'_eq_one hN.ne'
    have : ‖ringPoint N R j‖ = R := by
      rw [ringPoint, norm_mul, norm_pow, hz, one_pow, mul_one, Complex.norm_real, norm_of_nonneg R0.le]
    rw [sub_eq_zero.mp hj] at this
    exact ha.ne this
  refine ⟨off, ?_⟩
  rw [← log_prod fun j _ => norm_ne_zero_iff.mpr (off j), prod_ring hN]
  have RC : (R : ℂ) ≠ 0 := by exact_mod_cast R0.ne'
  have e : (R : ℂ) ^ N - a ^ N = R ^ N * (1 - (a / R) ^ N) := by
    rw [div_pow]; field_simp
  have small : ‖(a / R) ^ N‖ < 1 := by
    rw [norm_pow, norm_div, Complex.norm_real, norm_of_nonneg R0.le]
    exact pow_lt_one₀ (by positivity) ((div_lt_one R0).mpr ha) hN.ne'
  have ne : 1 - (a / R) ^ N ≠ 0 := by
    intro h; rw [← sub_eq_zero.mp h, norm_one] at small; exact lt_irrefl _ small
  rw [e, norm_mul, log_mul (norm_ne_zero_iff.mpr (pow_ne_zero N RC)) (norm_ne_zero_iff.mpr ne), norm_pow, Complex.norm_real, norm_of_nonneg R0.le, log_pow]

variable {M : ℕ} {a : Fin M → ℂ} {c : ℂ} {R₁ R₂ : ℝ}

lemma mean_poly (hc : c ≠ 0) {R : ℝ} (ha : ∀ i, ‖a i‖ < R) {N : ℕ} (hN : 0 < N) :
    meanLog (fun v => c * ∏ i, (v - a i)) N R = log ‖c‖ + M * log R + (∑ i, log ‖1 - (a i / R) ^ N‖) / N := by
  have N0 : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  have e : ∀ j, log ‖c * ∏ i, (ringPoint N R j - a i)‖ = log ‖c‖ + ∑ i, log ‖ringPoint N R j - a i‖ := fun j => by
    rw [norm_mul, norm_prod, log_mul (norm_ne_zero_iff.mpr hc) (Finset.prod_ne_zero_iff.mpr fun i _ => norm_ne_zero_iff.mpr ((mean_one hN (ha i)).1 j)),
      log_prod fun i _ => norm_ne_zero_iff.mpr ((mean_one hN (ha i)).1 j)]
  unfold meanLog
  simp only [e]
  rw [Finset.sum_add_distrib, Finset.sum_comm, Finset.sum_congr rfl fun i _ => (mean_one hN (ha i)).2, Finset.sum_add_distrib]
  simp only [Finset.sum_const, Finset.card_range, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- **Theorem 1** for a polynomial with all its zeros inside the smaller ring: the number of zeros, and the error with `N` points. -/
theorem ring_count (hc : c ≠ 0) (h₁ : 0 < R₁) (h₁₂ : R₁ < R₂) (ha : ∀ i, ‖a i‖ < R₁) {N : ℕ} (hN : 0 < N) :
    (meanLog (fun v => c * ∏ i, (v - a i)) N R₂ - meanLog (fun v => c * ∏ i, (v - a i)) N R₁) / log (R₂ / R₁) =
      M + (∑ i, (log ‖1 - (a i / R₂) ^ N‖ - log ‖1 - (a i / R₁) ^ N‖)) / (N * log (R₂ / R₁)) := by
  have N0 : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  have L : 0 < log (R₂ / R₁) := log_pos ((one_lt_div h₁).mpr h₁₂)
  rw [mean_poly hc (fun i => (ha i).trans h₁₂) hN, mean_poly hc ha hN, Finset.sum_sub_distrib]
  have e : log (R₂ / R₁) = log R₂ - log R₁ := log_div (h₁.trans h₁₂).ne' h₁.ne'
  rw [e] at L ⊢
  have := L.ne'
  field_simp
  ring

/-- And the limit. -/
theorem ring_count_tendsto (hc : c ≠ 0) (h₁ : 0 < R₁) (h₁₂ : R₁ < R₂) (ha : ∀ i, ‖a i‖ < R₁) :
    Tendsto (fun N => (meanLog (fun v => c * ∏ i, (v - a i)) N R₂ - meanLog (fun v => c * ∏ i, (v - a i)) N R₁) / log (R₂ / R₁)) atTop (𝓝 M) := by
  have one : ∀ R, R₁ ≤ R → ∀ i, Tendsto (fun N : ℕ => log ‖1 - (a i / (R : ℂ)) ^ N‖) atTop (𝓝 0) := by
    intro R hR i
    have R0 := h₁.trans_le hR
    have small : ‖a i / (R : ℂ)‖ < 1 := by
      rw [norm_div, Complex.norm_real, norm_of_nonneg R0.le]
      exact (div_lt_one R0).mpr ((ha i).trans_le hR)
    have := ((tendsto_pow_atTop_nhds_zero_of_norm_lt_one small).const_sub 1).norm
    rw [sub_zero, norm_one] at this
    simpa using this.log one_ne_zero
  have sum : Tendsto (fun N : ℕ => ∑ i, (log ‖1 - (a i / (R₂ : ℂ)) ^ N‖ - log ‖1 - (a i / (R₁ : ℂ)) ^ N‖)) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum Finset.univ fun i _ => (one R₂ h₁₂.le i).sub (one R₁ le_rfl i)
  have L : 0 < log (R₂ / R₁) := log_pos ((one_lt_div h₁).mpr h₁₂)
  have all := (sum.div_atTop (tendsto_natCast_atTop_atTop.atTop_mul_const L)).const_add (M : ℝ)
  rw [add_zero] at all
  refine all.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with N hN
  exact (ring_count hc h₁ h₁₂ ha hN).symm

/-! ## Theorem 3: from one arc to the next -/

lemma right_half {z : ℂ} (h : ‖z - 1‖ < 1) : 0 < z.re := by
  have := (Complex.abs_re_le_norm (z - 1)).trans_lt h
  rw [Complex.sub_re, Complex.one_re, abs_lt] at this
  linarith

/-- The slope `H` where two arcs meet, and the ends `P`, `Q` there of the lines of both, each nearer to `H` than to 0: the principal values of the turns from `P` to `H` and from `H` to `Q` add up to that from `P` to `Q`. -/
theorem turn_adds {H P Q : ℂ} (hP : ‖H - P‖ < ‖P‖) (hQ : ‖H - Q‖ < ‖Q‖) :
    H ≠ 0 ∧ (Q / P).arg = (H / P).arg + (Q / H).arg := by
  have P0 : P ≠ 0 := by rintro rfl; rw [norm_zero] at hP; exact (norm_nonneg _).not_gt hP
  have Q0 : Q ≠ 0 := by rintro rfl; rw [norm_zero] at hQ; exact (norm_nonneg _).not_gt hQ
  have near : ∀ {Z : ℂ}, Z ≠ 0 → ‖H - Z‖ < ‖Z‖ → 0 < (H / Z).re := fun {Z} Z0 hZ => right_half (by
    rw [show H / Z - 1 = (H - Z) / Z by field_simp, norm_div]
    exact (div_lt_one (norm_pos_iff.mpr Z0)).mpr hZ)
  have p := near P0 hP
  have q := near Q0 hQ
  have H0 : H ≠ 0 := by rintro rfl; simp at p
  refine ⟨H0, ?_⟩
  have q' : 0 < (Q / H).re := by
    rw [← inv_div, Complex.inv_re]
    exact div_pos q (Complex.normSq_pos.mpr (div_ne_zero H0 Q0))
  have ap := abs_lt.mp (Complex.abs_arg_lt_pi_div_two_iff.mpr (Or.inl p))
  have aq := abs_lt.mp (Complex.abs_arg_lt_pi_div_two_iff.mpr (Or.inl q'))
  rw [← Complex.arg_mul (div_ne_zero H0 P0) (div_ne_zero Q0 H0) ⟨by linarith [ap.1, aq.1], by linarith [ap.2, aq.2]⟩]
  congr 1; field_simp

/-! ## Theorem 4: none is missed -/

/-- The level points in a ring are `Z`, each counted `m` times, at least once, `N` in all. If `N` places at least, no two with a point in common, hold one each, then every one of these holds exactly one, which counts once, and every level point is in one of them. -/
theorem brackets_hold_one {α ι : Type*} [DecidableEq ι] {Z : Finset α} {m : α → ℕ} (hm : ∀ z ∈ Z, 1 ≤ m z) {B : Finset ι} {I : ι → Set α}
    (apart : ∀ i ∈ B, ∀ j ∈ B, i ≠ j → Disjoint (I i) (I j)) (holds : ∀ i ∈ B, ∃ z ∈ Z, z ∈ I i) (all : ∑ z ∈ Z, m z ≤ B.card) :
    ∑ z ∈ Z, m z = B.card ∧ (∀ i ∈ B, ∃! z, z ∈ Z ∧ z ∈ I i) ∧ (∀ z ∈ Z, m z = 1) ∧ ∀ z ∈ Z, ∃ i ∈ B, z ∈ I i := by
  classical
  rcases B.eq_empty_or_nonempty with rfl | ⟨i₀, h₀⟩
  · have none : ∀ z ∈ Z, False := fun z hz => by
      have a := hm z hz
      have b := Finset.single_le_sum (f := m) (fun _ _ => Nat.zero_le _) hz
      rw [Finset.card_empty] at all; omega
    rw [Finset.eq_empty_of_forall_notMem fun z hz => none z hz]
    simp
  have : Nonempty α := ⟨(holds i₀ h₀).choose⟩
  choose! f fZ fI using holds
  have inj : Set.InjOn f (B : Set ι) := by
    intro i hi j hj e
    by_contra ne
    exact Set.disjoint_left.mp (apart i hi j hj ne) (fI i hi) (e ▸ fI j hj)
  have sub : B.image f ⊆ Z := Finset.image_subset_iff.mpr fZ
  have card : (B.image f).card = B.card := Finset.card_image_of_injOn inj
  have least : Z.card ≤ ∑ z ∈ Z, m z := by
    simpa using Finset.sum_le_sum hm
  have full : B.image f = Z := Finset.eq_of_subset_of_card_le sub (by omega)
  have same : Z.card = B.card := by rw [← full, card]
  have eq : ∑ z ∈ Z, m z = Z.card := le_antisymm (same ▸ all) least
  have ones : ∀ z ∈ Z, m z = 1 := by
    have := (Finset.sum_eq_sum_iff_of_le (f := fun _ => 1) (g := m) hm).mp (by simpa using eq.symm)
    exact fun z hz => (this z hz).symm
  have inside : ∀ z ∈ Z, ∃ i ∈ B, f i = z := fun z hz => by
    rw [← full] at hz; simpa using hz
  refine ⟨eq.trans same, fun i hi => ⟨f i, ⟨fZ i hi, fI i hi⟩, ?_⟩, ones, fun z hz => ?_⟩
  · rintro z ⟨hz, hzi⟩
    obtain ⟨j, hj, rfl⟩ := inside z hz
    by_contra ne
    exact Set.disjoint_left.mp (apart j hj i hi fun e => ne (by rw [e])) (fI j hj) hzi
  · obtain ⟨i, hi, rfl⟩ := inside z hz
    exact ⟨i, hi, fI i hi⟩

/-! ## Theorems 5 and 7: from the signs to the claim -/

/-- With the slope in `log k` above 0 at `k₁` and below 0 at `k₂`, a level point at the shape `b` has its `k` between the two; so there is none if the slope in `b`, with any scale held, is not 0 there. -/
theorem no_flat_between {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {b k₁ k₂ : ℝ} (hb : 0 < b) (h1 : 0 < k₁) (h2 : 0 < k₂)
    (up : 0 < rateSum rows b k₁) (down : rateSum rows b k₂ < 0) (φ : ℝ) (held : ∀ k ∈ Ioo k₁ k₂, lineSum rows φ b k ≠ 0) : ∀ k, 0 < k → ¬FlatAt rows b k := by
  rintro k hk ⟨h0, h3⟩
  have e : exp (log k) = k := exp_log hk
  have h0' : rateSum rows b (exp (log k)) = 0 := by rw [e]; exact h0
  obtain ⟨-, below, above⟩ := best_rate h hs hb h0'
  have one : k₁ < k := by
    by_contra hc
    rcases (not_lt.mp hc).lt_or_eq with g | g
    · have := above (log k₁) (log_lt_log hk g); rw [exp_log h1] at this; linarith
    · rw [← g] at up; exact up.ne' h0
  have two : k < k₂ := by
    by_contra hc
    rcases (not_lt.mp hc).lt_or_eq with g | g
    · have := below (log k₂) (log_lt_log h2 g); rw [exp_log h2] at this; linarith
    · rw [g] at down; exact down.ne h0
  exact held k ⟨one, two⟩ (h3 φ)

end Surpyval.Turning

#print axioms Surpyval.Turning.ring_count
#print axioms Surpyval.Turning.ring_count_tendsto
#print axioms Surpyval.Turning.turn_adds
#print axioms Surpyval.Turning.brackets_hold_one
#print axioms Surpyval.Turning.no_flat_between
