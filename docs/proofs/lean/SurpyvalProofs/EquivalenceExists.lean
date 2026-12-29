import Mathlib
import SurpyvalProofs.EquivalenceModel

/-!
# Two clocks: the highest likelihood is reached

For the "enough" of Theorem 1 of `docs/proofs/equivalence_ageing.rst`. Over the shares `0 ≤ t ≤ 1`, both ends included, the likelihood reaches its highest value if no share gives one age that suits every row, and at each end some failure, some unit running or some start of
an interval does not read 0.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceExists

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceModel

variable {K : Law} {ι : Type*} [Fintype ι]

/-- The age `T` is in the closed range of what is known of the unit. -/
def Suits (t T : ℝ) : Row → Prop
  | .failedAt r => age t r = T
  | .running r => age t r ≤ T
  | .failedBy r => T ≤ age t r
  | .failedBetween l r => age t l ≤ T ∧ T ≤ age t r

/-- A reading that the unit is known to have reached: that of a failure or of a unit running, or the start of an interval. -/
def Reached (r : ℝ × ℝ) : Row → Prop
  | .failedAt x => x = r
  | .running x => x = r
  | .failedBy _ => False
  | .failedBetween l _ => l = r

/-- One by which it is known to have failed. -/
def Gone (r : ℝ × ℝ) : Row → Prop
  | .failedAt x => x = r
  | .running _ => False
  | .failedBy x => x = r
  | .failedBetween _ x => x = r

/-! ## What a row has at most -/

/-- One constant and one rate for the tails. -/
structure Tail (K : Law) (C k : ℝ) : Prop where
  one : 1 ≤ C
  pos : 0 < k
  phi : ∀ w, K.phi w ≤ C * exp (-(k * |w|))
  left : ∀ w, K.F w ≤ C * exp (k * w)
  right : ∀ w, K.S w ≤ C * exp (-(k * w))

variable {C k : ℝ}

lemma Tail.phi_le (h : Tail K C k) (w : ℝ) : K.phi w ≤ C := (h.phi w).trans (by
  have : exp (-(k * |w|)) ≤ 1 := exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg h.pos.le (abs_nonneg w)))
  nlinarith [h.one])

lemma big_ge (h : Tail K C k) {b : ℝ} (hb : 0 < b) : 1 ≤ C * (1 + b) := by nlinarith [h.one]

lemma term_le (h : Tail K C k) (R : Row) {A : ℝ × ℝ → ℝ} {a b : ℝ} (hb : 0 < b) : R.term K A a b ≤ C * (1 + b) := by
  have h1 := big_ge h hb
  cases R with
  | failedAt r =>
    simp only [Row.term, dens]; split_ifs
    · have := mul_le_mul_of_nonneg_left (h.phi_le (b * log (A r) - a)) hb.le
      nlinarith [h.one]
    · linarith
  | running r => simp only [Row.term]; linarith [cdf_nonneg (K := K) a b (A r)]
  | failedBy r => simp only [Row.term]; linarith [cdf_lt_one (K := K) a b (A r)]
  | failedBetween l r => simp only [Row.term]; linarith [cdf_lt_one (K := K) a b (A r), cdf_nonneg (K := K) a b (A l)]

/-- A reading reached at a high standard value. -/
lemma term_right (h : Tail K C k) {R : Row} {r : ℝ × ℝ} (hr : Reached r R) {A : ℝ × ℝ → ℝ} {a b : ℝ} (hb : 0 < b) (hT : 0 < A r) :
    R.term K A a b ≤ C * (1 + b) * exp (-(k * (b * log (A r) - a))) := by
  have hC : 0 < C := by linarith [h.one]
  set w := b * log (A r) - a with hw
  have hS : 1 - K.F w ≤ C * (1 + b) * exp (-(k * w)) := by
    have h1 : 1 - K.F w = K.S w := by linarith [K.F_add_S w]
    rw [h1]; refine (h.right w).trans ?_
    gcongr; nlinarith
  cases R with
  | failedAt x =>
    obtain rfl : x = r := hr
    simp only [Row.term, dens, ite_eq_left hT, ← hw]
    have h2 : exp (-(k * |w|)) ≤ exp (-(k * w)) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left (le_abs_self w) h.pos.le))
    calc b * K.phi w ≤ b * (C * exp (-(k * w))) := by gcongr; exact (h.phi w).trans (by gcongr)
      _ ≤ C * (1 + b) * exp (-(k * w)) := by nlinarith [mul_pos hC (exp_pos (-(k * w)))]
  | running x =>
    obtain rfl : x = r := hr
    simp only [Row.term, cdf, ite_eq_left hT, ← hw]; exact hS
  | failedBy x => exact hr.elim
  | failedBetween x y =>
    obtain rfl : x = r := hr
    have : (Row.failedBetween x y).term K A a b ≤ 1 - K.F w := by
      have := cdf_lt_one (K := K) a b (A y)
      simp only [Row.term]
      rw [show cdf K a b (A x) = K.F w by simp only [cdf, ite_eq_left hT, ← hw]]; linarith
    exact this.trans hS

/-- One by which it had failed, at a low one. -/
lemma term_left (h : Tail K C k) {R : Row} {r : ℝ × ℝ} (hr : Gone r R) {A : ℝ × ℝ → ℝ} {a b : ℝ} (hb : 0 < b) (hT : 0 < A r) :
    R.term K A a b ≤ C * (1 + b) * exp (k * (b * log (A r) - a)) := by
  have hC : 0 < C := by linarith [h.one]
  set w := b * log (A r) - a with hw
  have hS : K.F w ≤ C * (1 + b) * exp (k * w) := by
    refine (h.left w).trans ?_
    gcongr; nlinarith
  cases R with
  | failedAt x =>
    obtain rfl : x = r := hr
    simp only [Row.term, dens, ite_eq_left hT, ← hw]
    have h2 : exp (-(k * |w|)) ≤ exp (k * w) := exp_le_exp.2 (by nlinarith [neg_abs_le w, h.pos])
    calc b * K.phi w ≤ b * (C * exp (k * w)) := by gcongr; exact (h.phi w).trans (by gcongr)
      _ ≤ C * (1 + b) * exp (k * w) := by nlinarith [mul_pos hC (exp_pos (k * w))]
  | running x => exact hr.elim
  | failedBy x =>
    obtain rfl : x = r := hr
    simp only [Row.term, cdf, ite_eq_left hT, ← hw]; exact hS
  | failedBetween y x =>
    obtain rfl : x = r := hr
    have : (Row.failedBetween y x).term K A a b ≤ K.F w := by
      have := cdf_nonneg (K := K) a b (A y)
      simp only [Row.term]
      rw [show cdf K a b (A x) = K.F w by simp only [cdf, ite_eq_left hT, ← hw]]; linarith
    exact this.trans hS

lemma term_gone_zero {R : Row} {r : ℝ × ℝ} (hr : Gone r R) {t a b : ℝ} (hR : R.Legal) (ht : t ∈ Icc (0 : ℝ) 1) (hT : ¬0 < age t r) (hb : 0 < b) :
    R.term K (age t) a b = 0 := by
  cases R with
  | failedAt x => obtain rfl : x = r := hr; simp only [Row.term, dens, ite_eq_right hT]
  | running x => exact hr.elim
  | failedBy x => obtain rfl : x = r := hr; simp only [Row.term, cdf, ite_eq_right hT]
  | failedBetween y x =>
    obtain rfl : x = r := hr
    have h1 := age_le ht hR.2.1 hR.2.2.1
    have : ¬0 < age t y := fun h => hT (h.trans_le h1)
    simp only [Row.term, cdf, ite_eq_right hT, ite_eq_right this, sub_zero]

/-! ## The likelihood by one of its rows -/

variable {D : Data ι}

/-- All the weight. -/
def total (D : Data ι) : ℝ := ∑ i, D.n i

lemma lik_le (h : Tail K C k) (hD : D.Legal) {t a b : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hb : 0 < b) (j : ι) {x : ℝ} (hx : (D.row j).term K (age t) a b ≤ x) (hx0 : 0 ≤ x) :
    D.lik K (age t) a b ≤ x ^ D.n j * (C * (1 + b)) ^ total D := by
  classical
  have hY := big_ge h hb
  rw [Data.lik, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
  have h1 : (D.row j).term K (age t) a b ^ D.n j ≤ x ^ D.n j := rpow_le_rpow (term_nonneg (hD.rows j) ht hb) hx (hD.weights j).le
  have h2 : ∏ i ∈ Finset.univ.erase j, (D.row i).term K (age t) a b ^ D.n i ≤ (C * (1 + b)) ^ total D := by
    calc _ ≤ ∏ i ∈ Finset.univ.erase j, (C * (1 + b)) ^ D.n i := Finset.prod_le_prod₀
            (fun i _ => rpow_nonneg (term_nonneg (hD.rows i) ht hb) _) fun i _ => rpow_le_rpow (term_nonneg (hD.rows i) ht hb) (term_le h _ hb) (hD.weights i).le
      _ = (C * (1 + b)) ^ ∑ i ∈ Finset.univ.erase j, D.n i := by rw [← rpow_sum_of_pos (by linarith)]
      _ ≤ _ := rpow_le_rpow_of_exponent_le hY (Finset.sum_le_univ_sum_of_nonneg fun i => (hD.weights i).le)
  exact mul_le_mul h1 h2 (Finset.prod_nonneg fun i _ => rpow_nonneg (term_nonneg (hD.rows i) ht hb) _) (rpow_nonneg hx0 _)

/-- With a row that is small by an exponential. -/
lemma lik_le_exp (h : Tail K C k) (hD : D.Legal) {t a b : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hb : 0 < b) (j : ι) {m z : ℝ} (hm : m ≤ D.n j) (hm0 : 0 < m) (hz : 0 ≤ z)
    (hx : (D.row j).term K (age t) a b ≤ C * (1 + b) * exp (-(k * z))) :
    D.lik K (age t) a b ≤ (C * (1 + b)) ^ (2 * total D) * exp (-(k * m * z)) := by
  have hY := big_ge h hb
  have hY0 : 0 < C * (1 + b) := by linarith
  refine (lik_le h hD ht hb j hx (by positivity)).trans ?_
  have hle : D.n j ≤ total D := Finset.single_le_sum (fun i _ => (hD.weights i).le) (Finset.mem_univ j)
  rw [mul_rpow hY0.le (exp_pos _).le, ← exp_mul]
  have e1 : exp (-(k * z) * D.n j) ≤ exp (-(k * m * z)) := exp_le_exp.2 (by
    have := mul_le_mul_of_nonneg_left hm (mul_nonneg h.pos.le hz); linarith)
  have e2 : (C * (1 + b)) ^ D.n j ≤ (C * (1 + b)) ^ total D := rpow_le_rpow_of_exponent_le hY hle
  calc (C * (1 + b)) ^ D.n j * exp (-(k * z) * D.n j) * (C * (1 + b)) ^ total D
      ≤ (C * (1 + b)) ^ total D * exp (-(k * m * z)) * (C * (1 + b)) ^ total D := by gcongr
    _ = _ := by rw [show 2 * total D = total D + total D by ring, rpow_add hY0]; ring

/-- Two rows whose log ages are apart by `d` the wrong way round: one failed at `r`, and another had reached `x`, later by `d`, or had failed by `x`, earlier by `d`. Whatever the place, one of the two is small. -/
lemma apart (h : Tail K C k) (hD : D.Legal) {t a b : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hb : 0 < b) {e j : ι} {r x : ℝ × ℝ} (he : D.row e = .failedAt r) {m : ℝ} (hme : m ≤ D.n e) (hmj : m ≤ D.n j)
    (hm0 : 0 < m) {d : ℝ} (hd : 0 ≤ d) (hj : (Reached x (D.row j) ∧ 0 < age t x ∧ (0 < age t r → log (age t r) + d ≤ log (age t x))) ∨
      (Gone x (D.row j) ∧ (0 < age t r → 0 < age t x → log (age t x) + d ≤ log (age t r)))) :
    D.lik K (age t) a b ≤ (C * (1 + b)) ^ (2 * total D) * exp (-(k * m * (b * d / 2))) := by
  have hC : 0 < C := by linarith [h.one]
  have zero : ∀ i, (D.row i).term K (age t) a b = 0 → D.lik K (age t) a b ≤ (C * (1 + b)) ^ (2 * total D) * exp (-(k * m * (b * d / 2))) := fun i hi => by
    have : D.lik K (age t) a b = 0 := Finset.prod_eq_zero (Finset.mem_univ i) (by rw [hi, zero_rpow (hD.weights i).ne'])
    rw [this]; positivity
  by_cases hr : 0 < age t r
  swap
  · exact zero e (term_gone_zero (r := r) (by rw [he]; rfl) (hD.rows e) ht hr hb)
  have hz : 0 ≤ b * d / 2 := by positivity
  set w := b * log (age t r) - a with hw
  -- the failure far from its middle, on either side
  have fe1 := term_right h (R := D.row e) (r := r) (A := age t) (a := a) (by rw [he]; rfl) hb hr
  have fe2 := term_left h (R := D.row e) (r := r) (A := age t) (a := a) (by rw [he]; rfl) hb hr
  rw [← hw] at fe1 fe2
  rcases hj with ⟨h1, h2, h3⟩ | ⟨h1, h3⟩
  · have h4 := mul_le_mul_of_nonneg_left (h3 hr) hb.le
    have fj := term_right h h1 (A := age t) (a := a) hb h2
    rcases le_total (b * d / 2) (-w) with hc | hc
    · refine lik_le_exp h hD ht hb e hme hm0 hz (fe2.trans ?_)
      gcongr; nlinarith [h.pos]
    · refine lik_le_exp h hD ht hb j hmj hm0 hz (fj.trans ?_)
      have : b * d / 2 ≤ b * log (age t x) - a := by linarith
      have := mul_le_mul_of_nonneg_left this h.pos.le
      gcongr
  · by_cases hx : 0 < age t x
    swap
    · exact zero j (term_gone_zero h1 (hD.rows j) ht hx hb)
    have h4 := mul_le_mul_of_nonneg_left (h3 hr hx) hb.le
    have fj := term_left h h1 (A := age t) (a := a) hb hx
    rcases le_total (b * d / 2) w with hc | hc
    · refine lik_le_exp h hD ht hb e hme hm0 hz (fe1.trans ?_)
      have := mul_le_mul_of_nonneg_left hc h.pos.le
      gcongr
    · refine lik_le_exp h hD ht hb j hmj hm0 hz (fj.trans ?_)
      have : b * log (age t x) - a ≤ -(b * d / 2) := by linarith
      have := mul_le_mul_of_nonneg_left this h.pos.le
      gcongr; linarith

/-! ## A power against an exponential -/

lemma dies {C P q : ℝ} (hC : 0 < C) (hP : 0 ≤ P) (hq : 0 < q) {c : ℝ} (hc : 0 < c) : ∃ b1, 0 < b1 ∧ ∀ b, b1 ≤ b → (C * (1 + b)) ^ P * exp (-(q * b)) < c := by
  have h1 := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero P q hq).const_mul ((2 * C) ^ P)
  rw [mul_zero] at h1
  obtain ⟨b1, h2⟩ := eventually_atTop.1 (h1.eventually (gt_mem_nhds hc))
  refine ⟨max b1 1, by positivity, fun b hb => ?_⟩
  have hb1 : 1 ≤ b := (le_max_right _ _).trans hb
  refine lt_of_le_of_lt ?_ (h2 b ((le_max_left _ _).trans hb))
  rw [← mul_assoc, ← mul_rpow (by positivity) (by linarith), show -(q * b) = -q * b by ring]
  exact mul_le_mul_of_nonneg_right (rpow_le_rpow (by positivity) (by nlinarith) hP) (exp_pos _).le

lemma bounded {C P q : ℝ} (hC : 0 < C) (hP : 0 ≤ P) (hq : 0 < q) : ∃ M, 0 < M ∧ ∀ b, 0 ≤ b → (C * (1 + b)) ^ P * exp (-(q * b)) ≤ M := by
  obtain ⟨b1, h0, h1⟩ := dies hC hP hq one_pos
  refine ⟨(C * (1 + b1)) ^ P + 1, by positivity, fun b hb => ?_⟩
  rcases le_total b1 b with h | h
  · have := h1 b h; have : 0 < (C * (1 + b1)) ^ P := by positivity
    linarith
  · have h2 : exp (-(q * b)) ≤ 1 := exp_le_one_iff.2 (neg_nonpos.2 (by positivity))
    calc _ ≤ (C * (1 + b1)) ^ P * 1 := by gcongr
      _ ≤ _ := by linarith

/-- Apart by enough, it is small for every shape from `b₀` on. -/
lemma dies_apart {C P q b0 : ℝ} (hC : 0 < C) (hP : 0 ≤ P) (hq : 0 < q) (hb0 : 0 < b0) {c : ℝ} (hc : 0 < c) :
    ∃ d, 0 < d ∧ ∀ d', d ≤ d' → ∀ b, b0 ≤ b → (C * (1 + b)) ^ P * exp (-(q * (b * d'))) < c := by
  obtain ⟨M, hM, h⟩ := bounded hC hP hq
  -- beyond a distance of 1 the exponential of the rest is small
  have h1 : Tendsto (fun d : ℝ => M * exp (-(q * b0 * d))) atTop (𝓝 0) := by
    have := (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop (by positivity : 0 < q * b0))).const_mul M
    simpa using this
  obtain ⟨d, hd⟩ := eventually_atTop.1 (h1.eventually (gt_mem_nhds hc))
  refine ⟨max d 0 + 1, by positivity, fun d' hd' b hb => ?_⟩
  have hbp : 0 < b := hb0.trans_le hb
  have e0 : 0 ≤ d' - 1 := by linarith [le_max_right d 0]
  have e1 : exp (-(q * (b * d'))) = exp (-(q * b)) * exp (-(q * b * (d' - 1))) := by rw [← exp_add]; congr 1; ring
  have e2 : exp (-(q * b * (d' - 1))) ≤ exp (-(q * b0 * (d' - 1))) := exp_le_exp.2 (neg_le_neg (by gcongr))
  rw [e1, ← mul_assoc]
  calc _ ≤ M * exp (-(q * b0 * (d' - 1))) := mul_le_mul (h b hbp.le) e2 (exp_pos _).le hM.le
    _ < c := hd (d' - 1) (by linarith [le_max_left d 0])

/-! ## Next to one share -/

/-- What the two conditions of the page say: at an end some failure, unit running or start of an interval does not read 0. (Between the ends every age is above 0.) -/
def NotAtZero (D : Data ι) : Prop := ∀ t, t = 0 ∨ t = 1 → ∃ i r, Reached r (D.row i) ∧ 0 < age t r

lemma cont_age_at (r : ℝ × ℝ) : Continuous fun t => age t r := by unfold age; fun_prop

lemma least_weight (hD : D.Legal) [Nonempty ι] : ∃ m, 0 < m ∧ ∀ i, m ≤ D.n i := by
  obtain ⟨i, hi⟩ := Finite.exists_min D.n
  exact ⟨D.n i, hD.weights i, hi⟩

/-- If every failure's age goes to 0 at `t₀`, the likelihood does, for all places and all shapes from `b₀` on. -/
lemma near_dead (h : Tail K C k) (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {t0 : ℝ} (hr0 : age t0 r = 0) {j : ι} {x : ℝ × ℝ} (hj : Reached x (D.row j)) (hx : 0 < age t0 x)
    {b0 c : ℝ} (hb0 : 0 < b0) (hc : 0 < c) : ∀ᶠ t in 𝓝 t0, t ∈ Icc (0 : ℝ) 1 → ∀ a b, b0 ≤ b → D.lik K (age t) a b < c := by
  have : Nonempty ι := ⟨e⟩
  obtain ⟨m, hm0, hm⟩ := least_weight hD
  have hC : 0 < C := by linarith [h.one]
  have hP : 0 ≤ 2 * total D := mul_nonneg two_pos.le (Finset.sum_nonneg fun i _ => (hD.weights i).le)
  obtain ⟨d, hd, h1⟩ := dies_apart (q := k * m / 2) hC hP (by have := h.pos; positivity) hb0 hc
  -- near `t₀` the two ages are apart by the factor `e^d`
  have n1 : ∀ᶠ t in 𝓝 t0, age t0 x / 2 < age t x := (cont_age_at x).continuousAt.eventually (lt_mem_nhds (half_lt_self hx))
  have n2 : ∀ᶠ t in 𝓝 t0, age t r < age t0 x / 2 * exp (-d) := (cont_age_at r).continuousAt.eventually (gt_mem_nhds (by
    change age t0 r < _; rw [hr0]; positivity))
  filter_upwards [n1, n2] with t h2 h3 ht a b hb
  have hbp : 0 < b := hb0.trans_le hb
  have hxt : 0 < age t x := (half_pos hx).trans h2
  have := apart h hD (a := a) ht hbp he (hm e) (hm j) hm0 hd.le (.inl ⟨hj, hxt, fun hr => by
    have h4 : log (age t r) ≤ log (age t0 x / 2 * exp (-d)) := log_le_log hr h3.le
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp] at h4
    have h5 := log_le_log (half_pos hx) h2.le
    linarith⟩)
  refine this.trans_lt ?_
  rw [show k * m * (b * d / 2) = k * m / 2 * (b * d) by ring]
  exact h1 d le_rfl b hb

/-- If some failure's age stays above 0, the place is held for the shapes between two numbers. -/
lemma near_place (h : Tail K C k) (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {t0 : ℝ} (hr0 : 0 < age t0 r) {b0 b1 c : ℝ} (hb0 : 0 < b0) (hc : 0 < c) :
    ∃ A, ∀ᶠ t in 𝓝 t0, t ∈ Icc (0 : ℝ) 1 → ∀ a b, b0 ≤ b → b ≤ b1 → c ≤ D.lik K (age t) a b → |a| ≤ A := by
  have hC : 0 < C := by linarith [h.one]
  have hP : 0 ≤ 2 * total D := mul_nonneg two_pos.le (Finset.sum_nonneg fun i _ => (hD.weights i).le)
  have hq : 0 < k * D.n e := mul_pos h.pos (hD.weights e)
  -- the most that the standard value of the failure can be
  set M := (C * (1 + b1)) ^ (2 * total D) with hM
  set Z := max 0 (log ((M + 1) / c) / (k * D.n e)) with hZ
  set X := |log (age t0 r)| + 1 with hX
  refine ⟨Z + |b1| * X, ?_⟩
  have n1 : ∀ᶠ t in 𝓝 t0, 0 < age t r := (cont_age_at r).continuousAt.eventually (lt_mem_nhds hr0)
  have n2 : ∀ᶠ t in 𝓝 t0, |log (age t r)| < X :=
    (((cont_age_at r).continuousAt.log hr0.ne').abs).eventually (gt_mem_nhds (lt_add_one _))
  filter_upwards [n1, n2] with t h2 h3 ht a b hb hb1 hle
  have hbp : 0 < b := hb0.trans_le hb
  have hb1p : 0 < b1 := hbp.trans_le hb1
  set w := b * log (age t r) - a with hw
  have small : ∀ z, 0 ≤ z → (D.row e).term K (age t) a b ≤ C * (1 + b) * exp (-(k * z)) → z ≤ Z := fun z hz hx => by
    have h4 := hle.trans (lik_le_exp h hD ht hbp e le_rfl (hD.weights e) hz hx)
    have h5 : (C * (1 + b)) ^ (2 * total D) ≤ M := by rw [hM]; gcongr
    have hM0 : 0 < M := by rw [hM]; positivity
    have h6 : c ≤ (M + 1) * exp (-(k * D.n e * z)) := h4.trans (by gcongr; linarith)
    have h7 : k * D.n e * z ≤ log ((M + 1) / c) := by
      rw [le_log_iff_exp_le (by positivity), le_div_iff₀ hc]
      rw [exp_neg] at h6
      calc exp (k * D.n e * z) * c ≤ exp (k * D.n e * z) * ((M + 1) * (exp (k * D.n e * z))⁻¹) := by gcongr
        _ = M + 1 := by field_simp
    exact le_max_of_le_right (by rw [le_div_iff₀ hq]; linarith)
  have hwZ : |w| ≤ Z := by
    rcases le_total 0 w with h0 | h0
    · rw [abs_of_nonneg h0]
      exact small w h0 (term_right h (R := D.row e) (r := r) (by rw [he]; rfl) hbp h2)
    · rw [abs_of_nonpos h0]
      refine small (-w) (neg_nonneg.2 h0) ?_
      have := term_left h (R := D.row e) (r := r) (A := age t) (a := a) (by rw [he]; rfl) hbp h2
      rwa [← hw, show k * w = -(k * -w) by ring] at this
  have ha : a = b * log (age t r) - w := by rw [hw]; ring
  calc |a| = |b * log (age t r) - w| := by rw [← ha]
    _ ≤ |b * log (age t r)| + |w| := abs_sub _ _
    _ ≤ |b1| * X + Z := by
        rw [abs_mul]
        gcongr
    _ = _ := add_comm _ _

/-- And if no age suits every row, the shape is held from above. -/
lemma near_shape (h : Tail K C k) (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {t0 : ℝ} (hr0 : 0 < age t0 r) (hno : ¬∀ i, Suits t0 (age t0 r) (D.row i)) {c : ℝ} (hc : 0 < c) :
    ∃ b1, ∀ᶠ t in 𝓝 t0, t ∈ Icc (0 : ℝ) 1 → ∀ a b, 0 < b → c ≤ D.lik K (age t) a b → b ≤ b1 := by
  have : Nonempty ι := ⟨e⟩
  obtain ⟨m, hm0, hm⟩ := least_weight hD
  have hC : 0 < C := by linarith [h.one]
  have hP : 0 ≤ 2 * total D := mul_nonneg two_pos.le (Finset.sum_nonneg fun i _ => (hD.weights i).le)
  push Not at hno
  obtain ⟨j, hj⟩ := hno
  set T := age t0 r with hT
  -- a reading on the wrong side
  have side : (∃ x, Reached x (D.row j) ∧ T < age t0 x) ∨ ∃ x, Gone x (D.row j) ∧ age t0 x < T := by
    cases hrow : D.row j with
    | failedAt x =>
      rw [hrow] at hj
      rcases lt_or_gt_of_ne (hj : age t0 x ≠ T) with h1 | h1
      · exact .inr ⟨x, rfl, h1⟩
      · exact .inl ⟨x, rfl, h1⟩
    | running x => rw [hrow] at hj; exact .inl ⟨x, rfl, not_le.1 hj⟩
    | failedBy x => rw [hrow] at hj; exact .inr ⟨x, rfl, not_le.1 hj⟩
    | failedBetween l x =>
      rw [hrow] at hj
      by_cases h1 : age t0 l ≤ T
      · exact .inr ⟨x, rfl, not_le.1 fun h2 => hj ⟨h1, h2⟩⟩
      · exact .inl ⟨l, rfl, not_le.1 h1⟩
  -- apart by some `d` near `t₀`
  obtain ⟨d, hd, x, near⟩ : ∃ d > 0, ∃ x, ∀ᶠ t in 𝓝 t0, (Reached x (D.row j) ∧ 0 < age t x ∧ (0 < age t r → log (age t r) + d ≤ log (age t x))) ∨
      (Gone x (D.row j) ∧ (0 < age t r → 0 < age t x → log (age t x) + d ≤ log (age t r))) := by
    rcases side with ⟨x, hx, hlt⟩ | ⟨x, hx, hlt⟩
    · have hx0 : 0 < age t0 x := hr0.trans hlt
      have hl : log T < log (age t0 x) := log_lt_log hr0 hlt
      refine ⟨(log (age t0 x) - log T) / 2, by linarith, x, ?_⟩
      have c1 : ContinuousAt (fun t => log (age t x) - log (age t r)) t0 :=
        ((cont_age_at x).continuousAt.log hx0.ne').sub ((cont_age_at r).continuousAt.log hr0.ne')
      filter_upwards [(cont_age_at x).continuousAt.eventually (lt_mem_nhds hx0), c1.eventually (lt_mem_nhds (by linarith : (log (age t0 x) - log T) / 2 < log (age t0 x) - log (age t0 r)))] with t a1 a2
      exact .inl ⟨hx, a1, fun _ => by linarith⟩
    · -- the lower age may be 0
      have hx0 : age t0 x < T := hlt
      obtain ⟨u, hu1, hu2⟩ := exists_between (max_lt hx0 hr0)
      have hu0 : 0 < u := lt_of_le_of_lt (le_max_right _ _) hu1
      obtain ⟨v, hv1, hv2⟩ := exists_between hu2
      have hv0 : 0 < v := hu0.trans hv1
      refine ⟨log v - log u, sub_pos.2 (log_lt_log hu0 hv1), x, ?_⟩
      filter_upwards [(cont_age_at x).continuousAt.eventually (gt_mem_nhds (lt_of_le_of_lt (le_max_left _ _) hu1)), (cont_age_at r).continuousAt.eventually (lt_mem_nhds hv2)] with t a1 a2
      refine .inr ⟨hx, fun _ a3 => ?_⟩
      have b1 := log_le_log a3 a1.le
      have b2 := log_le_log hv0 a2.le
      linarith
  obtain ⟨b1, hb1, h1⟩ := dies (q := k * m * d / 2) hC hP (by have := h.pos; positivity) hc
  refine ⟨b1, ?_⟩
  filter_upwards [near] with t h2 ht a b hb hle
  by_contra hlt
  have h3 := apart h hD (a := a) ht hb he (hm e) (hm j) hm0 hd.le h2
  have h4 := h1 b (not_le.1 hlt).le
  rw [show k * m * (b * d / 2) = k * m * d / 2 * b by ring] at h3
  linarith

/-! ## All shares together -/

/-- From next to each share to all of them. -/
lemma all_shares {Q : ℝ → ℝ → Prop} (mono : ∀ {x y t}, x ≤ y → Q x t → Q y t) (h : ∀ t0 ∈ Icc (0 : ℝ) 1, ∃ x, ∀ᶠ t in 𝓝 t0, t ∈ Icc (0 : ℝ) 1 → Q x t) :
    ∃ x, ∀ t ∈ Icc (0 : ℝ) 1, Q x t := by
  refine isCompact_Icc.induction_on (p := fun s => ∃ x, ∀ t ∈ s, t ∈ Icc (0 : ℝ) 1 → Q x t) ⟨0, fun t ht => ht.elim⟩ ?_ ?_ ?_ |>.imp fun x hx t ht => hx t ht ht
  · rintro s s' hss ⟨x, hx⟩; exact ⟨x, fun t ht => hx t (hss ht)⟩
  · rintro s s' ⟨x, hx⟩ ⟨y, hy⟩
    exact ⟨max x y, fun t ht hI => ht.elim (fun h => mono (le_max_left _ _) (hx t h hI)) fun h => mono (le_max_right _ _) (hy t h hI)⟩
  · intro t ht
    obtain ⟨x, hx⟩ := h t ht
    exact ⟨_, mem_nhdsWithin_of_mem_nhds hx, x, fun t ht => ht⟩

/-- A failure with an age above 0 at `t₀`, or failures all at 0 and a reading reached that is not. -/
lemma split_at (hD : D.Legal) (hz : NotAtZero D) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {t0 : ℝ} (ht : t0 ∈ Icc (0 : ℝ) 1) :
    (∃ i x, D.row i = .failedAt x ∧ 0 < age t0 x) ∨ (age t0 r = 0 ∧ ∃ j x, Reached x (D.row j) ∧ 0 < age t0 x) := by
  by_cases h : 0 < age t0 r
  · exact .inl ⟨e, r, he, h⟩
  have hu : Used r := by have := hD.rows e; rwa [he] at this
  have h0 : age t0 r = 0 := le_antisymm (not_lt.1 h) (age_nonneg ht hu.1 hu.2.1)
  have hend : t0 = 0 ∨ t0 = 1 := by
    by_contra hc
    push Not at hc
    exact h (age_pos ⟨lt_of_le_of_ne ht.1 (Ne.symm hc.1), lt_of_le_of_ne ht.2 hc.2⟩ hu)
  obtain ⟨j, x, hj, hx⟩ := hz t0 hend
  exact .inr ⟨h0, j, x, hj, hx⟩

/-- The shape is held from below. -/
lemma shape_below (h : Tail K C k) (hD : D.Legal) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {c : ℝ} (hc : 0 < c) :
    ∃ b0, 0 < b0 ∧ ∀ t ∈ Icc (0 : ℝ) 1, ∀ a b, 0 < b → c ≤ D.lik K (age t) a b → b0 ≤ b := by
  have hC : 0 < C := by linarith [h.one]
  have hP : 0 ≤ total D := Finset.sum_nonneg fun i _ => (hD.weights i).le
  have hne := hD.weights e
  have lim : Tendsto (fun b : ℝ => (b * C) ^ D.n e * (C * 2) ^ total D) (𝓝 0) (𝓝 0) := by
    have h1 : ContinuousAt (fun b : ℝ => (b * C) ^ D.n e * (C * 2) ^ total D) 0 :=
      ((continuous_id.mul continuous_const).continuousAt.rpow_const (.inr hne.le)).mul continuousAt_const
    have h2 := h1.tendsto
    simpa [zero_rpow hne.ne'] using h2
  obtain ⟨d, hd, h1⟩ := Metric.eventually_nhds_iff.1 (lim.eventually (gt_mem_nhds hc))
  refine ⟨min (d / 2) 1, by positivity, fun t ht a b hb hle => ?_⟩
  by_contra hlt
  rw [not_le] at hlt
  have hb1 : b < 1 := hlt.trans_le (min_le_right _ _)
  have hbd : b < d := hlt.trans_le ((min_le_left _ _).trans (by linarith))
  have h2 : (D.row e).term K (age t) a b ≤ b * C := by
    rw [he]; simp only [Row.term, dens]; split_ifs
    · exact mul_le_mul_of_nonneg_left (h.phi_le _) hb.le
    · positivity
  have h3 := lik_le h hD ht hb e h2 (by positivity)
  have h4 : (C * (1 + b)) ^ total D ≤ (C * 2) ^ total D := by gcongr; linarith
  have h5 := h1 (y := b) (by rw [dist_zero_right, norm_eq_abs, abs_of_pos hb]; exact hbd)
  have h6 : (b * C) ^ D.n e * (C * (1 + b)) ^ total D ≤ (b * C) ^ D.n e * (C * 2) ^ total D := by gcongr
  linarith

/-- A continuous function on a closed and bounded part of the box, which holds all points as high as a first one, has a highest value over all points allowed. -/
lemma reached_on_box {f : ℝ × ℝ × ℝ → ℝ} (hf : ContinuousOn f Box) {A b0 b1 : ℝ} (hb0 : 0 < b0) {B : Set ℝ} (hB : IsClosed B) {p0 : ℝ × ℝ × ℝ} (h0 : p0 ∈ Box) (h0B : p0.2.2 ∈ B)
    (hin : ∀ p ∈ Box, p.2.2 ∈ B → f p0 ≤ f p → |p.2.1| ≤ A ∧ b0 ≤ p.2.2 ∧ p.2.2 ≤ b1) :
    ∃ p ∈ Box, p.2.2 ∈ B ∧ f p0 ≤ f p ∧ ∀ q ∈ Box, q.2.2 ∈ B → f q ≤ f p := by
  set Z : Set (ℝ × ℝ × ℝ) := Icc 0 1 ×ˢ Icc (-A) A ×ˢ (Icc b0 b1 ∩ B) with hZ
  have hZc : IsCompact Z := isCompact_Icc.prod (isCompact_Icc.prod (isCompact_Icc.inter_right hB))
  have hZB : Z ⊆ Box := fun p hp => ⟨hp.1, mem_univ _, hb0.trans_le hp.2.2.1.1⟩
  have hmem : ∀ p ∈ Box, p.2.2 ∈ B → f p0 ≤ f p → p ∈ Z := fun p hp hpB hle => by
    obtain ⟨h1, h2, h3⟩ := hin p hp hpB hle
    exact ⟨hp.1, abs_le.1 h1, ⟨h2, h3⟩, hpB⟩
  obtain ⟨p, hp, hmax⟩ := hZc.exists_isMaxOn ⟨p0, hmem p0 h0 h0B le_rfl⟩ (hf.mono hZB)
  have hs : f p0 ≤ f p := hmax (hmem p0 h0 h0B le_rfl)
  refine ⟨p, hZB hp, hp.2.2.2, hs, fun q hq hqB => ?_⟩
  rcases le_total (f p0) (f q) with h1 | h1
  · exact hmax (hmem q hq hqB h1)
  · exact h1.trans hs

/-- The likelihood, times a continuous number above 0 for each share, reaches its highest value over all shares, both ends included, all places, and the shapes above 0 in a closed set `B` (all of them, or the shape 1 alone). It is enough that at an end some reading reached is not 0, and that
the shapes in `B` are bounded or no share gives one age that suits every row. -/
theorem highest_reached (hD : D.Legal) (hz : NotAtZero D) {e : ι} {r : ℝ × ℝ} (he : D.row e = .failedAt r) {B : Set ℝ} (hB : IsClosed B) (hB1 : ∃ b ∈ B, 0 < b)
    (hh : BddAbove B ∨ ∀ t ∈ Icc (0 : ℝ) 1, ∀ T, 0 < T → ¬∀ i, Suits t T (D.row i)) {G : ℝ → ℝ} (hG : ContinuousOn G (Icc 0 1)) (hG0 : ∀ t ∈ Icc (0 : ℝ) 1, 0 < G t) :
    ∃ t ∈ Icc (0 : ℝ) 1, ∃ a, ∃ b ∈ B, 0 < b ∧ 0 < G t * D.lik K (age t) a b ∧
      ∀ t' ∈ Icc (0 : ℝ) 1, ∀ a', ∀ b' ∈ B, 0 < b' → G t' * D.lik K (age t') a' b' ≤ G t * D.lik K (age t) a b := by
  obtain ⟨C, k, c1, c2, c3, c4, c5⟩ := tails K
  have h : Tail K C k := ⟨c1, c2, c3, c4, c5⟩
  obtain ⟨g1, hg1, hg⟩ : ∃ g1, 0 < g1 ∧ ∀ t ∈ Icc (0 : ℝ) 1, G t ≤ g1 := by
    obtain ⟨t, ht, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.2 zero_le_one) hG
    exact ⟨G t, hG0 t ht, fun s hs => hmax hs⟩
  -- some point with a likelihood above 0
  obtain ⟨bs, hbs, hbs0⟩ := hB1
  have half : (1 / 2 : ℝ) ∈ Ioo (0 : ℝ) 1 := by norm_num
  have half' : (1 / 2 : ℝ) ∈ Icc (0 : ℝ) 1 := by norm_num
  have start : 0 < G (1 / 2) * D.lik K (age (1 / 2)) 0 bs := by
    refine mul_pos (hG0 _ half') (Finset.prod_pos fun i _ => rpow_pos_of_pos ?_ _)
    have hr := hD.rows i
    cases hrow : D.row i with
    | failedAt x => rw [hrow] at hr; simp only [Row.term, dens, ite_eq_left (age_pos half hr)]; exact mul_pos hbs0 (K.phi_pos _)
    | running x => simp only [Row.term]; linarith [cdf_lt_one (K := K) 0 bs (age (1 / 2) x)]
    | failedBy x => rw [hrow] at hr; simp only [Row.term, cdf, ite_eq_left (age_pos half hr)]; exact K.F_pos _
    | failedBetween l x =>
      rw [hrow] at hr
      obtain ⟨u, h1, h2, h3⟩ := hr
      have hlt : age (1 / 2) l < age (1 / 2) x := by
        have : l.1 < x.1 ∨ l.2 < x.2 := by
          by_contra hc; push Not at hc; exact h3 (Prod.ext (le_antisymm h1 hc.1) (le_antisymm h2 hc.2))
        unfold age; rcases this with h4 | h4 <;> linarith
      have hl := age_pos half u
      simp only [Row.term, cdf, ite_eq_left hl, ite_eq_left (hl.trans hlt)]
      exact K.range_pos (by have := mul_lt_mul_of_pos_left (log_lt_log hl hlt) hbs0; linarith)
  set c := G (1 / 2) * D.lik K (age (1 / 2)) 0 bs / g1 with hcdef
  have hc : 0 < c := by positivity
  have conv : ∀ t ∈ Icc (0 : ℝ) 1, ∀ a b, 0 < b → G (1 / 2) * D.lik K (age (1 / 2)) 0 bs ≤ G t * D.lik K (age t) a b → c ≤ D.lik K (age t) a b := fun t ht a b hb hle => by
    have h0 : 0 ≤ D.lik K (age t) a b := Finset.prod_nonneg fun i _ => rpow_nonneg (term_nonneg (hD.rows i) ht hb) _
    rw [hcdef, div_le_iff₀ hg1]
    calc _ ≤ G t * D.lik K (age t) a b := hle
      _ ≤ g1 * D.lik K (age t) a b := mul_le_mul_of_nonneg_right (hg t ht) h0
      _ = _ := mul_comm _ _
  -- the shape is between two numbers
  obtain ⟨b0, hb0, low⟩ := shape_below h hD he hc
  obtain ⟨b1, high⟩ : ∃ b1, ∀ t ∈ Icc (0 : ℝ) 1, ∀ a, ∀ b ∈ B, 0 < b → c ≤ D.lik K (age t) a b → b ≤ b1 := by
    rcases hh with ⟨b1, hb1⟩ | hno
    · exact ⟨b1, fun t _ a b hb _ _ => hb1 hb⟩
    · obtain ⟨b1, h1⟩ := all_shares (Q := fun x t => ∀ a b, 0 < b → c ≤ D.lik K (age t) a b → b ≤ x) (fun hxy hq a b hb hle => (hq a b hb hle).trans hxy) fun t0 ht0 => by
        rcases split_at hD hz he ht0 with ⟨i, x, hi, hx⟩ | ⟨hr0, j, x, hj, hx⟩
        · exact near_shape h hD hi hx (hno t0 ht0 _ hx) hc
        · refine ⟨0, ?_⟩
          filter_upwards [near_dead h hD he hr0 hj hx hb0 hc] with t h2 ht a b hb hle
          exact absurd (h2 ht a b (low t ht a b hb hle)) (not_lt.2 hle)
      exact ⟨b1, fun t ht a b _ hb hle => h1 t ht a b hb hle⟩
  -- and then the place is
  obtain ⟨A, place⟩ := all_shares (Q := fun x t => ∀ a b, b0 ≤ b → b ≤ b1 → c ≤ D.lik K (age t) a b → |a| ≤ x) (fun hxy hq a b h1 h2 h3 => (hq a b h1 h2 h3).trans hxy) fun t0 ht0 => by
    rcases split_at hD hz he ht0 with ⟨i, x, hi, hx⟩ | ⟨hr0, j, x, hj, hx⟩
    · exact near_place h hD hi hx hb0 hc
    · refine ⟨0, ?_⟩
      filter_upwards [near_dead h hD he hr0 hj hx hb0 hc] with t h2 ht a b hb _ hle
      exact absurd (h2 ht a b hb) (not_lt.2 hle)
  -- so the highest value is on a closed and bounded set
  have hcont : ContinuousOn (fun p : ℝ × ℝ × ℝ => G p.1 * D.lik K (age p.1) p.2.1 p.2.2) Box :=
    ContinuousOn.mul (ContinuousOn.comp (g := G) (f := fun p : ℝ × ℝ × ℝ => p.1) hG continuousOn_fst fun p (hp : p ∈ Box) => hp.1) (cont_lik hD)
  obtain ⟨p, hp, hpB, hle, hmax⟩ := reached_on_box (A := A) (b1 := b1) hcont hb0 hB (p0 := (1 / 2, 0, bs)) ⟨half', mem_univ _, hbs0⟩ hbs fun p hp hpB hle => by
    have h1 := conv p.1 hp.1 p.2.1 p.2.2 hp.2.2 hle
    have h2 := low p.1 hp.1 p.2.1 p.2.2 hp.2.2 h1
    have h3 := high p.1 hp.1 p.2.1 p.2.2 hpB hp.2.2 h1
    exact ⟨place p.1 hp.1 p.2.1 p.2.2 h2 h3 h1, h2, h3⟩
  exact ⟨p.1, hp.1, p.2.1, p.2.2, hpB, hp.2.2, start.trans_le hle, fun t' ht' a' b' hbB hb' => hmax (t', a', b') ⟨ht', mem_univ _, hb'⟩ hbB⟩

end Surpyval.EquivalenceExists

#print axioms Surpyval.EquivalenceExists.highest_reached
