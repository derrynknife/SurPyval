import SurpyvalProofs.LargerFamiliesF
import SurpyvalProofs.LargerFamiliesGammaCeiling
import SurpyvalProofs.LargerFamiliesExpoBeyond

/-!
**Theorem 14** of larger_families.rst: when the likelihood of the Beta4, a Beta variable placed between two free ends, has no upper limit. The rows are on
the age itself here.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesF
open Surpyval.LargerFamiliesGammaCeiling

namespace Surpyval.LargerFamiliesBeta4

/-- The density of `a + (b - a) X`, `X` a Beta variable of the shapes `al` and `be`. -/
noncomputable def beta4 (al be a b x : ℝ) : ℝ := ProbabilityTheory.betaPDFReal al be ((x - a) / (b - a)) / (b - a)

variable {al be a b x : ℝ}

/-- `1 / (B(al, be) (b - a)^{al + be - 1})`. -/
noncomputable def front (al be a b : ℝ) : ℝ := 1 / (ProbabilityTheory.beta al be * (b - a) ^ (al + be - 1))

lemma beta4_eq (hab : a < b) (x : ℝ) : beta4 al be a b x =
    if a < x ∧ x < b then front al be a b * ((x - a) ^ (al - 1) * (b - x) ^ (be - 1)) else 0 := by
  have h : 0 < b - a := by linarith
  have c1 : 0 < (x - a) / (b - a) ↔ a < x := by rw [div_pos_iff_of_pos_right h]; exact sub_pos
  have c2 : (x - a) / (b - a) < 1 ↔ x < b := by rw [div_lt_one h]; constructor <;> intro h <;> linarith
  rw [beta4, ProbabilityTheory.betaPDFReal]
  simp only [c1, c2]
  split_ifs with hx
  · have e : 1 - (x - a) / (b - a) = (b - x) / (b - a) := by field_simp; ring
    have p1 : 0 < x - a := by linarith [hx.1]
    have p2 : 0 < b - x := by linarith [hx.2]
    rw [e, div_rpow p1.le h.le, div_rpow p2.le h.le, front]
    have e2 : (b - a) ^ (al + be - 1) = (b - a) ^ (al - 1) * (b - a) ^ (be - 1) * (b - a) := by
      rw [← rpow_add h, ← rpow_add_one h.ne']; congr 1; ring
    rw [e2]
    have := (rpow_pos_of_pos h (al - 1)).ne'
    have := (rpow_pos_of_pos h (be - 1)).ne'
    field_simp
  · rw [zero_div]

lemma front_pos (ha : 0 < al) (hb : 0 < be) (hab : a < b) : 0 < front al be a b :=
  one_div_pos.2 (mul_pos (beta_pos ha hb) (rpow_pos_of_pos (by linarith) _))

lemma beta4_pos (ha : 0 < al) (hb : 0 < be) (hab : a < b) (h1 : a < x) (h2 : x < b) : 0 < beta4 al be a b x := by
  rw [beta4_eq hab, ite_eq_left ⟨h1, h2⟩]
  exact mul_pos (front_pos ha hb hab) (mul_pos (rpow_pos_of_pos (by linarith) _) (rpow_pos_of_pos (by linarith) _))

lemma pdf_density (ha : 0 < al) (hb : 0 < be) : IsDensity (ProbabilityTheory.betaPDFReal al be) := by
  have nn : ∀ x, 0 ≤ ProbabilityTheory.betaPDFReal al be x := fun x => by
    rw [ProbabilityTheory.betaPDFReal]
    split_ifs with h
    · have := beta_pos ha hb
      exact mul_nonneg (mul_nonneg (by positivity) (rpow_nonneg h.1.le _)) (rpow_nonneg (by linarith [h.2]) _)
    · exact le_rfl
  have meas : Measurable (ProbabilityTheory.betaPDFReal al be) := ProbabilityTheory.measurable_betaPDFReal al be
  have h := ProbabilityTheory.lintegral_betaPDF_eq_one ha hb
  have h' : ∫⁻ x, ENNReal.ofReal (ProbabilityTheory.betaPDFReal al be x) = 1 := h
  refine ⟨nn, ⟨meas.aestronglyMeasurable, ?_⟩, ?_⟩
  · rw [hasFiniteIntegral_iff_ofReal (.of_forall nn), h']; exact ENNReal.one_lt_top
  · rw [integral_eq_lintegral_of_nonneg_ae (.of_forall nn) meas.aestronglyMeasurable, h', ENNReal.toReal_one]

lemma beta4_density (ha : 0 < al) (hb : 0 < be) (hab : a < b) : IsDensity (beta4 al be a b) := by
  have h : 0 < b - a := by linarith
  have p := density_placed (pdf_density ha hb) (show 0 < 1 / (b - a) by positivity) (a / (b - a))
  have e : beta4 al be a b = placed (ProbabilityTheory.betaPDFReal al be) (1 / (b - a)) (a / (b - a)) := by
    ext x; rw [beta4, placed]
    have : 1 / (b - a) * x - a / (b - a) = (x - a) / (b - a) := by field_simp
    rw [this]; ring
  rw [e]; exact p

/-- Read the other way. -/
lemma beta4_flip (hab : a < b) (x : ℝ) : beta4 al be a b (-x) = beta4 be al (-b) (-a) x := by
  rw [beta4_eq hab, beta4_eq (by linarith)]
  have c : (a < -x ∧ -x < b) ↔ (-b < x ∧ x < -a) := by constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  have e : front al be a b = front be al (-b) (-a) := by
    rw [front, front, ProbabilityTheory.beta, ProbabilityTheory.beta]
    have e1 : -a - -b = b - a := by ring
    rw [e1, add_comm be al, mul_comm (Gamma be)]
  simp only [c, e]
  split_ifs
  · have e1 : -x - a = -a - x := by ring
    have e2 : b - -x = x - -b := by ring
    rw [e1, e2]; ring
  · rfl

/-! ## The density at an age that is not next to an end -/

/-- With the first shape at most 1 and an age `x` further than `η` from both ends, the density at `x` is at most `2 / η`. -/
lemma low_shape (ha : 0 < al) (hb : 0 < be) (hab : a < b) (h1 : al ≤ 1) {η : ℝ} (hη : 0 < η) (hx1 : a + η < x) (hx2 : x + η < b) :
    beta4 al be a b x ≤ 2 / η := by
  have d := beta4_density (al := al) (be := be) ha hb hab
  have hF := front_pos (al := al) (be := be) ha hb hab
  -- half of it all the way from `x - η`
  have half : ∀ t ∈ Icc (x - η) x, beta4 al be a b x / 2 ≤ beta4 al be a b t := by
    intro t ht
    have t1 : 0 < t - a := by linarith [ht.1]
    have t2 : 0 < b - x := by linarith
    rw [beta4_eq hab, beta4_eq hab, ite_eq_left ⟨by linarith, by linarith⟩, ite_eq_left ⟨by linarith, by linarith [ht.2]⟩]
    have s1 : (x - a) ^ (al - 1) ≤ (t - a) ^ (al - 1) := rpow_le_rpow_of_nonpos t1 (by linarith [ht.2]) (by linarith)
    have s2 : (b - x) ^ (be - 1) / 2 ≤ (b - t) ^ (be - 1) := by
      rcases le_total 1 be with hbe | hbe
      · have := rpow_le_rpow t2.le (show b - x ≤ b - t by linarith [ht.2]) (show 0 ≤ be - 1 by linarith)
        have := rpow_pos_of_pos t2 (be - 1)
        linarith
      · have e1 : (2 * (b - x)) ^ (be - 1) ≤ (b - t) ^ (be - 1) :=
          rpow_le_rpow_of_nonpos (by linarith [ht.2]) (by linarith [ht.1]) (by linarith)
        rw [mul_rpow two_pos.le t2.le] at e1
        have e2 : (2 : ℝ)⁻¹ ≤ 2 ^ (be - 1) := by
          rw [← rpow_neg_one]; exact rpow_le_rpow_of_exponent_le one_le_two (by linarith)
        have := mul_le_mul_of_nonneg_right e2 (rpow_pos_of_pos t2 (be - 1)).le
        linarith
    have := mul_le_mul s1 s2 (by have := rpow_pos_of_pos t2 (be - 1); positivity) (rpow_pos_of_pos t1 _).le
    have := mul_le_mul_of_nonneg_left this hF.le
    linarith
  have h2 : ∫ _ in Icc (x - η) x, beta4 al be a b x / 2 ≤ ∫ t in Icc (x - η) x, beta4 al be a b t :=
    setIntegral_mono_on (integrableOn_const (by simp)) d.integrable.integrableOn measurableSet_Icc half
  have h3 : ∫ t in Icc (x - η) x, beta4 al be a b t ≤ 1 := by
    rw [← d.one]; exact setIntegral_le_integral d.integrable (.of_forall d.nonneg)
  rw [setIntegral_const, smul_eq_mul, Real.volume_real_Icc_of_le (by linarith)] at h2
  rw [le_div_iff₀ hη]; linarith

/-- With both shapes at least 1 the density is log-concave, so where it is high at `x` little is left past `g > x`. -/
lemma high_shapes (ha : 1 ≤ al) (hb : 1 ≤ be) (hab : a < b) (hx1 : a < x) {g : ℝ} (hg : g < b) (hxg : x + 2 / beta4 al be a b x ≤ g) :
    ∫ t in Ici g, beta4 al be a b t ≤ 2 / log 2 * exp (-(log 2 / 2 * beta4 al be a b x * (g - x))) := by
  have a0 : 0 < al := by linarith
  have b0 : 0 < be := by linarith
  have d := beta4_density (al := al) (be := be) a0 b0 hab
  set f := beta4 al be a b with hf
  have l2 : 0 < log 2 := log_pos one_lt_two
  have hF : 0 < f x := by
    by_contra! h
    have h0 : f x = 0 := le_antisymm h (d.nonneg x)
    by_cases hxb : x < b
    · exact (beta4_pos a0 b0 hab hx1 hxb).ne' h0
    · rw [h0, div_zero, add_zero] at hxg; exact hxb (hxg.trans_lt hg)
  set F := f x with hFd
  have w0 : 0 < 2 / F := by positivity
  have hxb : x < b := by linarith
  -- its log between `x` and a later age
  have logc : ∀ t, x < t → t < b → ∀ u ∈ Icc x t, log F + (u - x) / (t - x) * (log (f t) - log F) ≤ log (f u) := by
    intro t ht htb u hu
    have val : ∀ y, a < y → y < b → log (f y) = log (front al be a b) + ((al - 1) * log (y - a) + (be - 1) * log (b - y)) := by
      intro y h1 h2
      have p1 : 0 < y - a := by linarith
      have p2 : 0 < b - y := by linarith
      rw [hf, beta4_eq hab, ite_eq_left ⟨h1, h2⟩, log_mul (front_pos a0 b0 hab).ne' (mul_pos (rpow_pos_of_pos p1 _) (rpow_pos_of_pos p2 _)).ne',
        log_mul (rpow_pos_of_pos p1 _).ne' (rpow_pos_of_pos p2 _).ne', log_rpow p1, log_rpow p2]
    rw [hFd, val x hx1 hxb, val t (by linarith) htb, val u (by linarith [hu.1]) (by linarith [hu.2])]
    set s := (u - x) / (t - x) with hs
    have s0 : 0 ≤ s := div_nonneg (by linarith [hu.1]) (by linarith)
    have s1 : s ≤ 1 := (div_le_one (by linarith)).2 (by linarith [hu.2])
    have hu' : u = (1 - s) * x + s * t := by rw [hs]; field_simp; ring
    have c1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (show 0 < x - a by linarith)) (mem_Ioi.2 (show 0 < t - a by linarith)) (sub_nonneg.2 s1) s0
      (by ring)
    have c2 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (show 0 < b - x by linarith)) (mem_Ioi.2 (show 0 < b - t by linarith)) (sub_nonneg.2 s1) s0
      (by ring)
    simp only [smul_eq_mul] at c1 c2
    have e1 : (1 - s) * (x - a) + s * (t - a) = u - a := by rw [hu']; ring
    have e2 : (1 - s) * (b - x) + s * (b - t) = b - u := by rw [hu']; ring
    rw [e1] at c1
    rw [e2] at c2
    have m1 := mul_le_mul_of_nonneg_left c1 (show 0 ≤ al - 1 by linarith)
    have m2 := mul_le_mul_of_nonneg_left c2 (show 0 ≤ be - 1 by linarith)
    linarith
  -- so it has halved for every `2 / F`
  have falls : ∀ t ∈ Ici g, f t ≤ F * exp (-(log 2 / 2 * F * (t - x))) := by
    intro t ht
    have ht : g ≤ t := ht
    have hxt : x < t := by linarith
    by_cases htb : t < b
    swap
    · have : f t = 0 := by rw [hf, beta4_eq hab, ite_eq_right fun h => htb h.2]
      rw [this]; positivity
    by_contra! hlt
    have ft : 0 < f t := beta4_pos a0 b0 hab (by linarith) htb
    have hl := log_lt_log (by positivity) hlt
    rw [log_mul hF.ne' (exp_pos _).ne', log_exp] at hl
    have above : ∀ u ∈ Icc x (x + 2 / F), F * exp (-(log 2 / 2 * F * (u - x))) ≤ f u := by
      intro u hu
      have hut : u ≤ t := by linarith [hu.2]
      have fu : 0 < f u := beta4_pos a0 b0 hab (by linarith [hu.1]) (by linarith)
      have h1 := logc t hxt htb u ⟨hu.1, hut⟩
      have h2 : (u - x) / (t - x) * -(log 2 / 2 * F * (t - x)) ≤ (u - x) / (t - x) * (log (f t) - log F) :=
        mul_le_mul_of_nonneg_left (by linarith) (div_nonneg (by linarith [hu.1]) (by linarith))
      have e : (u - x) / (t - x) * -(log 2 / 2 * F * (t - x)) = -(log 2 / 2 * F * (u - x)) := by
        have : t - x ≠ 0 := by linarith
        field_simp
      rw [← log_le_log_iff (by positivity) fu, log_mul hF.ne' (exp_pos _).ne', log_exp]
      linarith
    -- more than 1 there
    let G : ℝ → ℝ := fun u => -(2 / log 2 * exp (-(log 2 / 2 * F * (u - x))))
    have hd : ∀ u, HasDerivAt G (F * exp (-(log 2 / 2 * F * (u - x)))) u := fun u => by
      have h1 : HasDerivAt (fun u => -(log 2 / 2 * F * (u - x))) (-(log 2 / 2 * F)) u := by
        have : HasDerivAt (fun u => log 2 / 2 * F * (u - x)) (log 2 / 2 * F) u := by simpa using ((hasDerivAt_id u).sub_const x).const_mul (log 2 / 2 * F)
        exact this.neg
      exact ((h1.exp.const_mul (2 / log 2)).neg).congr_deriv (by field_simp)
    have hv : ∫ u in x..(x + 2 / F), F * exp (-(log 2 / 2 * F * (u - x))) = G (x + 2 / F) - G x :=
      intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => hd u) (Continuous.intervalIntegrable (by fun_prop) _ _)
    have e1 : exp (-(log 2 / 2 * F * (x + 2 / F - x))) = 1 / 2 := by
      have : log 2 / 2 * F * (x + 2 / F - x) = log 2 := by field_simp; ring
      rw [this, exp_neg, exp_log two_pos, one_div]
    have e2 : G (x + 2 / F) - G x = 1 / log 2 := by
      simp only [G, e1, sub_self, mul_zero, neg_zero, exp_zero]; field_simp; ring
    have m1 : ∫ u in Icc x (x + 2 / F), F * exp (-(log 2 / 2 * F * (u - x))) ≤ ∫ u in Icc x (x + 2 / F), f u :=
      setIntegral_mono_on (Continuous.integrableOn_Icc (by fun_prop)) d.integrable.integrableOn measurableSet_Icc above
    have m2 : ∫ u in Icc x (x + 2 / F), f u ≤ 1 := by rw [← d.one]; exact setIntegral_le_integral d.integrable (.of_forall d.nonneg)
    rw [integral_Icc_eq_integral_Ioc, ← intervalIntegral.integral_of_le (by linarith), hv, e2] at m1
    have l3 : log 2 < 1 := by have := log_two_lt_d9; linarith
    have := (one_lt_div l2).2 l3
    linarith
  -- the tail
  set c := log 2 / 2 * F with hc
  have c0 : 0 < c := by positivity
  have e3 : ∀ t, F * exp (-(c * (t - x))) = F * exp (c * x) * exp (-c * t) := fun t => by
    have : exp (-(c * (t - x))) = exp (c * x) * exp (-c * t) := by rw [← exp_add]; congr 1; ring
    rw [this, ← mul_assoc]
  have it : IntegrableOn (fun t => F * exp (-(c * (t - x)))) (Ici g) := by
    simp only [e3]
    rw [integrableOn_Ici_iff_integrableOn_Ioi]
    exact (integrableOn_exp_mul_Ioi (neg_neg_of_pos c0) g).const_mul _
  refine (setIntegral_mono_on d.integrable.integrableOn it measurableSet_Ici falls).trans (le_of_eq ?_)
  simp only [e3]
  rw [integral_const_mul, integral_Ici_eq_integral_Ioi, integral_exp_mul_Ioi (neg_neg_of_pos c0)]
  have e4 : exp (-(c * (g - x))) = exp (c * x) * exp (-c * g) := by rw [← exp_add]; congr 1; ring
  rw [e4, neg_div_neg_eq, hc]; field_simp

/-! ## With an upper limit -/

variable {rows : List Row}

lemma range_le_one {f : ℝ → ℝ} (d : IsDensity f) (S : Set ℝ) : ∫ y in S, f y ≤ 1 := by
  rw [← d.one]; exact setIntegral_le_integral d.integrable (.of_forall d.nonneg)

lemma sum_sub (l : List Row) (f g : Row → ℝ) : (l.map fun r => f r - g r).sum = (l.map f).sum - (l.map g).sum := by
  induction l with
  | nil => simp
  | cons q l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- 1 for a failure at a known age. -/
def failure : Known → ℝ
  | .failedAt _ => 1
  | _ => 0

lemma fails_nonneg (h : ∀ row ∈ rows, row.Legal) : 0 ≤ (rows.map fun row => row.n * failure row.known).sum :=
  List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx
    refine mul_nonneg (h row hr).1.le ?_
    cases row.known <;> simp [failure]

/-- With `L` above every failure's log density, the sum is at most `E L` and what any other row adds. -/
lemma sum_top (h : ∀ row ∈ rows, row.Legal) {f : ℝ → ℝ} (d : IsDensity f) (hp : PossibleD rows f) {L : ℝ}
    (hL : ∀ row ∈ rows, ∀ y, row.known = .failedAt y → log (f y) ≤ L) {j : Row} (hj : j ∈ rows) (hjf : failure j.known = 0) :
    logLik rows f ≤ (rows.map fun row => row.n * failure row.known).sum * L + j.n * log (j.known.lik f) := by
  have f0 : ∀ row ∈ rows, row.n * (log (row.known.lik f) - failure row.known * L) ≤ 0 := by
    intro row hr
    refine mul_nonpos_of_nonneg_of_nonpos (h row hr).1.le ?_
    have hl := hp row hr
    obtain ⟨known, n⟩ := row
    cases known with
    | failedAt y => have := hL _ hr y rfl; simp only [failure, one_mul]; exact sub_nonpos.2 this
    | running y => have := log_nonpos hl.le (range_le_one d _); simp only [failure, zero_mul, sub_zero]; exact this
    | failedBy y => have := log_nonpos hl.le (range_le_one d _); simp only [failure, zero_mul, sub_zero]; exact this
    | failedBetween l r => have := log_nonpos hl.le (range_le_one d _); simp only [failure, zero_mul, sub_zero]; exact this
  have h1 := Surpyval.LargerFamiliesExpoBeyond.sum_le_one f0 hj
  rw [hjf, zero_mul, sub_zero] at h1
  have e : (rows.map fun row => row.n * (log (row.known.lik f) - failure row.known * L)).sum =
      logLik rows f - (rows.map fun row => row.n * failure row.known).sum * L := by
    rw [logLik, ← List.sum_map_mul_right, ← sum_sub]
    exact congrArg List.sum (List.map_congr_left fun row _ => by ring)
  rw [e] at h1; linarith

lemma room (rows : List Row) (e g : ℝ) (hr : ∀ row ∈ rows, ∀ y, row.known = .failedAt y → e < y ∧ y < g) :
    ∃ η > 0, ∀ row ∈ rows, ∀ y, row.known = .failedAt y → e + η < y ∧ y + η < g := by
  induction rows with
  | nil => exact ⟨1, one_pos, by simp⟩
  | cons row rows ih =>
    obtain ⟨η, h0, h1⟩ := ih fun r hr' => hr r (List.mem_cons_of_mem _ hr')
    by_cases hf : ∃ y, row.known = .failedAt y
    · obtain ⟨y, hy⟩ := hf
      obtain ⟨a1, a2⟩ := hr row List.mem_cons_self y hy
      refine ⟨min η (min ((y - e) / 2) ((g - y) / 2)), lt_min h0 (lt_min (by linarith) (by linarith)), fun r hr' z hz => ?_⟩
      have m1 := min_le_left η (min ((y - e) / 2) ((g - y) / 2))
      have m2 := (min_le_right η (min ((y - e) / 2) ((g - y) / 2))).trans (min_le_left _ _)
      have m3 := (min_le_right η (min ((y - e) / 2) ((g - y) / 2))).trans (min_le_right _ _)
      rcases List.mem_cons.1 hr' with rfl | hr'
      · rw [hy] at hz; obtain rfl : y = z := Known.failedAt.inj hz
        constructor <;> linarith
      · have := h1 r hr' z hz; constructor <;> linarith
    · refine ⟨η, h0, fun r hr' z hz => ?_⟩
      rcases List.mem_cons.1 hr' with rfl | hr'
      · exact absurd ⟨z, hz⟩ hf
      · exact h1 r hr' z hz

/-- What the members under which the data are possible have in common: the ends are past the two rows. -/
lemma support {f : ℝ → ℝ} {S : Set ℝ} (h : 0 < ∫ y in S, f y) {T : Set ℝ} (hST : S ⊆ T) (h0 : ∀ y ∈ T, f y = 0) : False := by
  rw [setIntegral_eq_zero_of_forall_eq_zero fun y hy => h0 y (hST hy)] at h; exact lt_irrefl _ h

lemma lik_range {f : ℝ → ℝ} {known : Known} (h : failure known = 0) : known.lik f = ∫ y in known.range, f y := by
  cases known with
  | failedAt y => simp [failure] at h
  | _ => rfl

theorem beta4_bounded_between (h : ∀ row ∈ rows, row.Legal) {e g : ℝ} {i j : Row} (hi : i ∈ rows) (hj : j ∈ rows) (hif : failure i.known = 0)
    (hjf : failure j.known = 0) (hie : i.known.range ⊆ Iic e) (hjg : j.known.range ⊆ Ici g)
    (hr : ∀ row ∈ rows, ∀ y, row.known = .failedAt y → e < y ∧ y < g) :
    ∃ B, ∀ al be a b, 0 < al → 0 < be → a < b → PossibleD rows (beta4 al be a b) → logLik rows (beta4 al be a b) ≤ B := by
  classical
  obtain ⟨η, hη, room⟩ := room rows e g hr
  set E := (rows.map fun row => row.n * failure row.known).sum with hE
  have E0 : 0 ≤ E := fails_nonneg h
  have l2 : 0 < log 2 := log_pos one_lt_two
  have nj := (h j hj).1
  set κ := log 2 / 2 * η with hκ
  have κ0 : 0 < κ := by positivity
  set ε := j.n * κ / (E + 1) with hε
  have ε0 : 0 < ε := by positivity
  have Eε : E * ε ≤ j.n * κ := by
    rw [hε, mul_div_assoc', div_le_iff₀ (by linarith)]
    nlinarith [mul_pos nj κ0]
  refine ⟨max (E * |log (2 / η)|) (E * |log ε| + j.n * |log (2 / log 2)|), fun al be a b ha hb hab hp => ?_⟩
  have d := beta4_density (al := al) (be := be) ha hb hab
  -- the ends
  have hae : a < e := by
    by_contra! hc
    have := hp i hi
    rw [lik_range hif] at this
    refine support this hie fun y hy => ?_
    rw [beta4_eq hab, ite_eq_right fun hx => absurd (hx.1.trans_le hy) (not_lt.2 hc)]
  have hgb : g < b := by
    by_contra! hc
    have := hp j hj
    rw [lik_range hjf] at this
    refine support this hjg fun y hy => ?_
    rw [beta4_eq hab, ite_eq_right fun hx => absurd (lt_of_le_of_lt hy hx.2) (not_lt.2 hc)]
  have jle : j.n * log (j.known.lik (beta4 al be a b)) ≤ 0 := by
    refine mul_nonpos_of_nonneg_of_nonpos nj.le (log_nonpos (hp j hj).le ?_)
    rw [lik_range hjf]; exact range_le_one d _
  -- where no failure's density is above `2 / η`
  have flat : (∀ row ∈ rows, ∀ y, row.known = .failedAt y → beta4 al be a b y ≤ 2 / η) → logLik rows (beta4 al be a b) ≤ E * |log (2 / η)| := by
    intro hle
    have := sum_top h d hp (L := |log (2 / η)|) (fun row hr' y hy => by
      obtain ⟨r1, r2⟩ := room row hr' y hy
      exact (log_le_log (beta4_pos ha hb hab (by linarith) (by linarith)) (hle row hr' y hy)).trans (le_abs_self _)) hj hjf
    linarith
  rcases le_total al 1 with h1 | h1
  · refine (flat fun row hr' y hy => ?_).trans (le_max_left _ _)
    obtain ⟨r1, r2⟩ := room row hr' y hy
    exact low_shape ha hb hab h1 hη (by linarith) (by linarith)
  rcases le_total be 1 with h2 | h2
  · refine (flat fun row hr' y hy => ?_).trans (le_max_left _ _)
    obtain ⟨r1, r2⟩ := room row hr' y hy
    have := low_shape (al := be) (be := al) (a := -b) (b := -a) (x := -y) hb ha (by linarith) h2 hη (by linarith) (by linarith)
    rwa [← beta4_flip hab, neg_neg] at this
  by_cases hall : ∀ row ∈ rows, ∀ y, row.known = .failedAt y → beta4 al be a b y ≤ 2 / η
  · exact (flat hall).trans (le_max_left _ _)
  push Not at hall
  obtain ⟨row₀, hr₀, y₀, hy₀, big₀⟩ := hall
  -- the failure with the highest density
  obtain ⟨y, F, hF, hyF, hyr, top⟩ : ∃ y F, 2 / η < F ∧ F = beta4 al be a b y ∧ (e + η < y ∧ y + η < g) ∧
      ∀ row ∈ rows, ∀ z, row.known = .failedAt z → beta4 al be a b z ≤ F := by
    let S := rows.toFinset.filter fun row => ∃ y, row.known = .failedAt y
    have hS : S.Nonempty := ⟨row₀, Finset.mem_filter.2 ⟨List.mem_toFinset.2 hr₀, y₀, hy₀⟩⟩
    obtain ⟨r, hr', hmax⟩ := S.exists_max_image (fun row => row.known.lik (beta4 al be a b)) hS
    obtain ⟨hr1, y, hy⟩ := Finset.mem_filter.1 hr'
    have hall : ∀ row ∈ rows, ∀ z, row.known = .failedAt z → beta4 al be a b z ≤ beta4 al be a b y := fun row hrow z hz => by
      have := hmax row (Finset.mem_filter.2 ⟨List.mem_toFinset.2 hrow, z, hz⟩)
      rwa [hz, hy] at this
    exact ⟨y, _, big₀.trans_le (hall row₀ hr₀ y₀ hy₀), rfl, room r (List.mem_toFinset.1 hr1) y hy, hall⟩
  have F0 : 0 < F := lt_trans (by positivity) hF
  have hw : 2 / F < η := by rw [div_lt_iff₀ F0]; rw [div_lt_iff₀ hη] at hF; linarith
  have tail := high_shapes h1 h2 hab (show a < y by linarith [hyr.1]) hgb (by rw [← hyF]; linarith [hyr.2])
  have jl : log (j.known.lik (beta4 al be a b)) ≤ log (2 / log 2) - κ * F := by
    have hl := hp j hj
    rw [lik_range hjf] at hl ⊢
    have s1 : ∫ z in j.known.range, beta4 al be a b z ≤ ∫ z in Ici g, beta4 al be a b z :=
      setIntegral_mono_set d.integrable.integrableOn (.of_forall d.nonneg) (.of_forall hjg)
    have := log_le_log hl (s1.trans tail)
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp, ← hyF] at this
    have : log 2 / 2 * F * η ≤ log 2 / 2 * F * (g - y) := mul_le_mul_of_nonneg_left (by linarith [hyr.2]) (by positivity)
    rw [hκ]; linarith
  have s := sum_top h d hp (L := log F) (fun row hr' z hz => by
    obtain ⟨r1, r2⟩ := room row hr' z hz
    exact log_le_log (beta4_pos ha hb hab (by linarith) (by linarith)) (top row hr' z hz)) hj hjf
  -- `E log F` against `n_j κ F`
  have lF : log F ≤ ε * F - log ε := by
    have := log_le_sub_one_of_pos (mul_pos ε0 F0)
    rw [log_mul ε0.ne' F0.ne'] at this; linarith
  refine le_trans ?_ (le_max_right _ _)
  have m1 := mul_le_mul_of_nonneg_left lF E0
  have m2 := mul_le_mul_of_nonneg_left jl nj.le
  have m3 := mul_le_mul_of_nonneg_right Eε F0.le
  have m4 := mul_le_mul_of_nonneg_left (neg_abs_le (log ε)) E0
  have m5 := mul_le_mul_of_nonneg_left (le_abs_self (log (2 / log 2))) nj.le
  linarith

/-! ## Without one -/

/-- With the second shape 1 and the first below 1, `a = x₁ - δ`: the density past `a`, and what it is next to `a`. -/
lemma power_dens (ha : 0 < al) (ha1 : al ≤ 1) (hab : a < b) {D : ℝ} (hD : b - a ≤ D) (hD1 : 1 ≤ D) {x w : ℝ} (hx : a < x) (hxb : x < b)
    (hxw : x - a ≤ w) : al * w ^ (al - 1) * D ^ (-al) ≤ beta4 al 1 a b x := by
  have h0 : 0 < x - a := by linarith
  have h1 : 0 < b - a := by linarith
  have hw : 0 < w := by linarith
  rw [beta4_eq hab, ite_eq_left ⟨hx, hxb⟩, front, ProbabilityTheory.beta, Gamma_one, Gamma_add_one ha.ne', mul_one, sub_self, rpow_zero, mul_one]
  have hG := (Gamma_pos_of_pos ha).ne'
  have e : 1 / (Gamma al / (al * Gamma al) * (b - a) ^ (al + 1 - 1)) * (x - a) ^ (al - 1) = al * (x - a) ^ (al - 1) * (b - a) ^ (-al) := by
    rw [add_sub_cancel_right, rpow_neg h1.le]; field_simp
  rw [e]
  exact mul_le_mul (mul_le_mul_of_nonneg_left (rpow_le_rpow_of_nonpos h0 hxw (by linarith)) ha.le) (rpow_le_rpow_of_nonpos h1 hD (by linarith))
    (rpow_nonneg (by linarith) _) (mul_nonneg ha.le (rpow_nonneg h0.le _))

/-- A chance is at least a length in the range times a bound on the density there. -/
lemma chance_ge {f : ℝ → ℝ} (d : IsDensity f) {S : Set ℝ} {l r c : ℝ} (hlr : l ≤ r) (hS : Ioo l r ⊆ S) (hc : ∀ x ∈ Ioo l r, c ≤ f x) :
    (r - l) * c ≤ ∫ y in S, f y := by
  have h1 : ∫ _ in Ioo l r, c ≤ ∫ y in Ioo l r, f y := setIntegral_mono_on (integrableOn_const (by simp)) d.integrable.integrableOn measurableSet_Ioo hc
  have h2 : ∫ y in Ioo l r, f y ≤ ∫ y in S, f y := setIntegral_mono_set d.integrable.integrableOn (.of_forall d.nonneg) (.of_forall hS)
  rw [setIntegral_const, smul_eq_mul, Real.volume_real_Ioo_of_le hlr] at h1
  linarith

/-- The finite ends of a row are at most `T`. -/
def Within (T : ℝ) : Known → Prop
  | .failedAt y => y ≤ T | .running y => y ≤ T | .failedBy y => y ≤ T | .failedBetween l r => l ≤ T ∧ r ≤ T

lemma Within.mono {T T' : ℝ} (hT : T ≤ T') {known : Known} (h : Within T known) : Within T' known := by
  cases known with
  | failedBetween l r => exact ⟨h.1.trans hT, h.2.trans hT⟩
  | _ => exact le_trans h hT

lemma exists_within (rows : List Row) : ∃ T, ∀ row ∈ rows, Within T row.known := by
  induction rows with
  | nil => exact ⟨0, by simp⟩
  | cons row rows ih =>
    obtain ⟨T, hT⟩ := ih
    obtain ⟨T', hT'⟩ : ∃ T', Within T' row.known := by
      cases row.known with
      | failedAt y => exact ⟨y, le_rfl⟩
      | running y => exact ⟨y, le_rfl⟩
      | failedBy y => exact ⟨y, le_rfl⟩
      | failedBetween l r => exact ⟨max l r, le_max_left _ _, le_max_right _ _⟩
    refine ⟨max T T', fun r hr => ?_⟩
    rcases List.mem_cons.1 hr with rfl | hr
    · exact hT'.mono (le_max_right _ _)
    · exact (hT r hr).mono (le_max_left _ _)

/-- Every row whose range does not end before `x₁` keeps `α log δ - K` or more as `a = x₁ - δ` comes to `x₁`. -/
lemma row_keeps {x₁ T : ℝ} (hT : x₁ ≤ T) (ha : 0 < al) (ha1 : al ≤ 1) {row : Row} (h : row.Legal) (hw : Within T row.known)
    (hr : ¬row.known.range ⊆ Iio x₁) : ∃ K, ∃ d > 0, ∀ δ, 0 < δ → δ < d → δ < 1 →
      0 < row.known.lik (beta4 al 1 (x₁ - δ) (T + 1)) ∧ al * log δ - K ≤ log (row.known.lik (beta4 al 1 (x₁ - δ) (T + 1))) := by
  set D := T + 2 - x₁ with hD
  have hD1 : 1 ≤ D := by linarith
  have D0 : 0 < D := by linarith
  -- the density everywhere past `a`, and just past it
  set w := al * D ^ (al - 1) * D ^ (-al) with hwd
  have w0 : 0 < w := by positivity
  have low : ∀ δ, 0 < δ → δ < 1 → ∀ x, x₁ - δ < x → x < T + 1 → w ≤ beta4 al 1 (x₁ - δ) (T + 1) x := fun δ h0 h1 x hx hx2 =>
    power_dens ha ha1 (by linarith) (by linarith) hD1 hx hx2 (by linarith)
  have next : ∀ δ, 0 < δ → δ < 1 → ∀ x ∈ Ioo (x₁ - δ) x₁, al * δ ^ (al - 1) * D ^ (-al) ≤ beta4 al 1 (x₁ - δ) (T + 1) x := fun δ h0 h1 x hx =>
    power_dens ha ha1 (by linarith) (by linarith) hD1 hx.1 (by linarith [hx.2]) (by linarith [hx.2])
  have dens : ∀ δ, 0 < δ → IsDensity (beta4 al 1 (x₁ - δ) (T + 1)) := fun δ h0 => beta4_density ha one_pos (by linarith)
  -- a bound that does not depend on `δ`
  have const : ∀ c : ℝ, 0 < c → (∀ δ, 0 < δ → δ < 1 → c ≤ row.known.lik (beta4 al 1 (x₁ - δ) (T + 1))) → ∃ K, ∃ d > 0, ∀ δ, 0 < δ → δ < d → δ < 1 →
      0 < row.known.lik (beta4 al 1 (x₁ - δ) (T + 1)) ∧ al * log δ - K ≤ log (row.known.lik (beta4 al 1 (x₁ - δ) (T + 1))) := by
    intro c hc hle
    refine ⟨-log c, 1, one_pos, fun δ h0 _ h1 => ⟨hc.trans_le (hle δ h0 h1), ?_⟩⟩
    have a1 := log_le_log hc (hle δ h0 h1)
    have a2 := mul_nonpos_of_nonneg_of_nonpos ha.le (log_nonpos h0.le h1.le)
    linarith
  -- one that takes in the stretch from `a` to `x₁`
  have stretch : ∀ d₀ : ℝ, 0 < d₀ → (∀ f : ℝ → ℝ, row.known.lik f = ∫ y in row.known.range, f y) → (∀ δ, 0 < δ → δ < d₀ → Ioo (x₁ - δ) x₁ ⊆ row.known.range) →
      ∃ K, ∃ d > 0, ∀ δ, 0 < δ → δ < d → δ < 1 →
      0 < row.known.lik (beta4 al 1 (x₁ - δ) (T + 1)) ∧ al * log δ - K ≤ log (row.known.lik (beta4 al 1 (x₁ - δ) (T + 1))) := by
    intro d₀ hd₀ hlik hsub
    refine ⟨-log (al * D ^ (-al)), d₀, hd₀, fun δ h0 hd h1 => ?_⟩
    have c := chance_ge (dens δ h0) (by linarith) (hsub δ h0 hd) (next δ h0 h1)
    have e : (x₁ - (x₁ - δ)) * (al * δ ^ (al - 1) * D ^ (-al)) = δ ^ al * (al * D ^ (-al)) := by
      rw [sub_sub_cancel, rpow_sub_one h0.ne']; field_simp
    rw [e] at c
    have p : 0 < δ ^ al * (al * D ^ (-al)) := by positivity
    rw [hlik]
    refine ⟨p.trans_le c, ?_⟩
    have := log_le_log p c
    rw [log_mul (by positivity) (by positivity), log_rpow h0] at this
    linarith
  obtain ⟨known, n⟩ := row
  cases known with
  | failedAt y =>
    have hy : x₁ ≤ y := by by_contra! hc; exact hr fun z hz => by rw [show z = y from hz]; exact hc
    have hyT : y ≤ T := hw
    exact const w w0 fun δ h0 h1 => low δ h0 h1 y (by linarith) (by linarith)
  | running y =>
    have hyT : y ≤ T := hw
    refine const ((T + 1 - T) * w) (by nlinarith) fun δ h0 h1 => chance_ge (dens δ h0) (by linarith) (fun z hz => hyT.trans hz.1.le) fun x hx =>
      low δ h0 h1 x (by linarith [hx.1]) hx.2
  | failedBy y =>
    have hy : x₁ ≤ y := by by_contra! hc; exact hr fun z hz => lt_of_le_of_lt hz hc
    exact stretch 1 one_pos (fun _ => rfl) fun δ h0 _ z hz => hz.2.le.trans hy
  | failedBetween l r =>
    have hlr : l < r := h.2
    have hrT : r ≤ T := hw.2
    have hy : x₁ ≤ r := by by_contra! hc; exact hr fun z hz => lt_of_le_of_lt hz.2 hc
    rcases hy.eq_or_lt with he | hlt
    · exact stretch (x₁ - l) (by linarith) (fun _ => rfl) fun δ h0 hd z hz => ⟨by linarith [hz.1], by linarith [hz.2]⟩
    · have hm : max l x₁ < r := max_lt hlr hlt
      refine const ((r - max l x₁) * w) (mul_pos (by linarith) w0) fun δ h0 h1 => chance_ge (dens δ h0) hm.le
        (fun z hz => ⟨(le_max_left _ _).trans hz.1.le, hz.2.le⟩) fun x hx => low δ h0 h1 x ?_ (by linarith [hx.2])
      have := (le_max_right l x₁).trans_lt hx.1; linarith

lemma all_keep {x₁ T : ℝ} (hT : x₁ ≤ T) (ha : 0 < al) (ha1 : al ≤ 1) (h : ∀ row ∈ rows, row.Legal) (hw : ∀ row ∈ rows, Within T row.known)
    (hr : ∀ row ∈ rows, ¬row.known.range ⊆ Iio x₁) : ∃ K, ∃ d > 0, ∀ δ, 0 < δ → δ < d → δ < 1 → ∀ row ∈ rows,
      0 < row.known.lik (beta4 al 1 (x₁ - δ) (T + 1)) ∧ al * log δ - K ≤ log (row.known.lik (beta4 al 1 (x₁ - δ) (T + 1))) := by
  induction rows with
  | nil => exact ⟨0, 1, one_pos, by simp⟩
  | cons row rows ih =>
    obtain ⟨K, d, hd, hK⟩ := ih (fun r hr' => h r (List.mem_cons_of_mem _ hr')) (fun r hr' => hw r (List.mem_cons_of_mem _ hr'))
      fun r hr' => hr r (List.mem_cons_of_mem _ hr')
    obtain ⟨K', d', hd', hK'⟩ := row_keeps hT ha ha1 (h row List.mem_cons_self) (hw row List.mem_cons_self) (hr row List.mem_cons_self)
    refine ⟨max K K', min d d', lt_min hd hd', fun δ h0 h1 h2 r hr' => ?_⟩
    have := le_max_left K K'
    have := le_max_right K K'
    rcases List.mem_cons.1 hr' with rfl | hr'
    · obtain ⟨a1, a2⟩ := hK' δ h0 (h1.trans_le (min_le_right _ _)) h2; exact ⟨a1, by linarith⟩
    · obtain ⟨a1, a2⟩ := hK δ h0 (h1.trans_le (min_le_left _ _)) h2 r hr'; exact ⟨a1, by linarith⟩

theorem beta4_no_limit_low (h : ∀ row ∈ rows, row.Legal) {x₁ n₁ : ℝ} (hx : (⟨.failedAt x₁, n₁⟩ : Row) ∈ rows)
    (hr : ∀ row ∈ rows, ¬row.known.range ⊆ Iio x₁) (B : ℝ) :
    ∃ al be a b, 0 < al ∧ 0 < be ∧ a < b ∧ PossibleD rows (beta4 al be a b) ∧ B < logLik rows (beta4 al be a b) := by
  have n0 : 0 < n₁ := (h _ hx).1
  obtain ⟨T, hT⟩ := exists_within rows
  have hxT : x₁ ≤ T := hT _ hx
  set N := total rows with hN
  have hnN : n₁ ≤ N := List.single_le_sum (l := rows.map Row.n) (fun x hx => by
    obtain ⟨r, hr', rfl⟩ := List.mem_map.1 hx; exact (h r hr').1.le) _ (List.mem_map.2 ⟨_, hx, rfl⟩)
  have N0 : 0 < N := n0.trans_le hnN
  set α := n₁ / (2 * N) with hα
  have α0 : 0 < α := by positivity
  have α1 : α ≤ 1 := by rw [hα, div_le_one (by positivity)]; linarith
  obtain ⟨K, d, hd, keep⟩ := all_keep hxT α0 α1 h hT hr
  set D := T + 2 - x₁ with hD
  have D1 : 1 ≤ D := by linarith
  set K' := K + |log (α * D ^ (-α))| with hK'
  -- all of the sum
  have key : ∀ δ, 0 < δ → δ < d → δ < 1 → PossibleD rows (beta4 α 1 (x₁ - δ) (T + 1)) ∧
      -(n₁ / 2) * log δ - (N * K + n₁ * (|K| + |log (α * D ^ (-α))|)) ≤ logLik rows (beta4 α 1 (x₁ - δ) (T + 1)) := by
    intro δ h0 h1 h2
    have k := keep δ h0 h1 h2
    refine ⟨fun row hr' => (k row hr').1, ?_⟩
    set f := beta4 α 1 (x₁ - δ) (T + 1) with hf
    -- the row at `x₁`
    have fx : α * δ ^ (α - 1) * D ^ (-α) ≤ f x₁ := power_dens α0 α1 (by linarith) (by linarith) D1 (by linarith) (by linarith) (by linarith)
    have D0 : 0 < D := by linarith
    have hl := log_le_log (by positivity) fx
    have e : α * δ ^ (α - 1) * D ^ (-α) = δ ^ (α - 1) * (α * D ^ (-α)) := by ring
    rw [e, log_mul (by positivity) (by positivity), log_rpow h0] at hl
    have nonneg : ∀ row ∈ rows, 0 ≤ row.n * (log (row.known.lik f) - (α * log δ - K)) := fun row hr' =>
      mul_nonneg (h row hr').1.le (by linarith [(k row hr').2])
    have one := List.single_le_sum (l := rows.map fun row => row.n * (log (row.known.lik f) - (α * log δ - K))) (fun x hx => by
      obtain ⟨r, hr', rfl⟩ := List.mem_map.1 hx; exact nonneg r hr') _ (List.mem_map.2 ⟨_, hx, rfl⟩)
    have e2 : (rows.map fun row => row.n * (log (row.known.lik f) - (α * log δ - K))).sum = logLik rows f - N * (α * log δ - K) := by
      rw [logLik, hN, total, ← List.sum_map_mul_right, ← sum_sub]
      exact congrArg List.sum (List.map_congr_left fun row _ => by ring)
    rw [e2] at one
    have one : n₁ * (log (f x₁) - (α * log δ - K)) ≤ logLik rows f - N * (α * log δ - K) := one
    have m1 : n₁ * (-log δ + log (α * D ^ (-α)) + K) ≤ n₁ * (log (f x₁) - (α * log δ - K)) := mul_le_mul_of_nonneg_left (by linarith) n0.le
    have m2 : n₁ * (-|K| - |log (α * D ^ (-α))|) ≤ n₁ * (log (α * D ^ (-α)) + K) :=
      mul_le_mul_of_nonneg_left (by linarith [neg_abs_le K, neg_abs_le (log (α * D ^ (-α)))]) n0.le
    have e3 : N * (α * log δ) = n₁ / 2 * log δ := by rw [hα]; field_simp
    linarith
  -- and it runs off
  have lim : Tendsto (fun δ => -(n₁ / 2) * log δ - (N * K + n₁ * (|K| + |log (α * D ^ (-α))|))) (𝓝[>] 0) atTop := by
    refine tendsto_atTop_add_const_right _ _ ?_
    have := tendsto_log_nhdsGT_zero.const_mul_atBot_of_neg (show -(n₁ / 2) < 0 by linarith)
    exact this
  have ev := (lim.eventually (eventually_gt_atTop B)).and (Ioo_mem_nhdsGT (lt_min hd one_pos))
  obtain ⟨δ, h1, h2⟩ := ev.exists
  obtain ⟨p, q⟩ := key δ h2.1 (h2.2.trans_le (min_le_left _ _)) (h2.2.trans_le (min_le_right _ _))
  exact ⟨α, 1, x₁ - δ, T + 1, α0, one_pos, by linarith [h2.1], p, h1.trans_le q⟩

/-- **Theorem 14** of larger_families.rst. The likelihood of the Beta4, over all its members under which the data are possible, has no upper limit if and only
if some failure is at a known age `x` and either no row's range ends before `x` (so `x` is the first such age), or none begins after it (so it is the
last). -/
theorem beta4_no_limit_iff (h : ∀ row ∈ rows, row.Legal) :
    (∀ B, ∃ al be a b, 0 < al ∧ 0 < be ∧ a < b ∧ PossibleD rows (beta4 al be a b) ∧ B < logLik rows (beta4 al be a b)) ↔
      ∃ row₀ ∈ rows, ∃ x, row₀.known = .failedAt x ∧ ((∀ row ∈ rows, ¬row.known.range ⊆ Iio x) ∨ ∀ row ∈ rows, ¬row.known.range ⊆ Ioi x) := by
  classical
  constructor
  · intro hun
    by_contra! hno
    suffices ∃ B, ∀ al be a b, 0 < al → 0 < be → a < b → PossibleD rows (beta4 al be a b) → logLik rows (beta4 al be a b) ≤ B by
      obtain ⟨B, hB⟩ := this
      obtain ⟨al, be, a, b, h1, h2, h3, h4, h5⟩ := hun B
      exact absurd (hB al be a b h1 h2 h3 h4) (not_le.2 h5)
    by_cases hf : ∃ row ∈ rows, ∃ x, row.known = .failedAt x
    swap
    · -- no failure at a known age
      push Not at hf
      refine ⟨0, fun al be a b h1 h2 h3 hp => ?_⟩
      have d := beta4_density h1 h2 h3
      refine Surpyval.LargerFamiliesExpoBeyond.sum_nonpos fun row hr => mul_nonpos_of_nonneg_of_nonpos (h row hr).1.le (log_nonpos (hp row hr).le ?_)
      have := hf row hr
      cases hk : row.known with
      | failedAt y => exact absurd hk (this y)
      | running y => exact range_le_one d _
      | failedBy y => exact range_le_one d _
      | failedBetween l r => exact range_le_one d _
    -- the first and the last
    let S := rows.toFinset.filter fun row => ∃ y, row.known = .failedAt y
    let age : Row → ℝ := fun row => match row.known with | .failedAt y => y | _ => 0
    have hS : S.Nonempty := by obtain ⟨row, hr, hx⟩ := hf; exact ⟨row, Finset.mem_filter.2 ⟨List.mem_toFinset.2 hr, hx⟩⟩
    have mem : ∀ row ∈ rows, ∀ y, row.known = .failedAt y → row ∈ S ∧ age row = y := fun row hr y hy =>
      ⟨Finset.mem_filter.2 ⟨List.mem_toFinset.2 hr, y, hy⟩, by simp only [age, hy]⟩
    obtain ⟨r₁, hr₁, min₁⟩ := S.exists_min_image age hS
    obtain ⟨r₂, hr₂, max₂⟩ := S.exists_max_image age hS
    obtain ⟨m₁, x₁, k₁⟩ := Finset.mem_filter.1 hr₁
    obtain ⟨m₂, x₂, k₂⟩ := Finset.mem_filter.1 hr₂
    have a₁ := (mem r₁ (List.mem_toFinset.1 m₁) x₁ k₁).2
    have a₂ := (mem r₂ (List.mem_toFinset.1 m₂) x₂ k₂).2
    have lo : ∀ row ∈ rows, ∀ y, row.known = .failedAt y → x₁ ≤ y := fun row hr y hy => by
      have := min₁ row (mem row hr y hy).1; rwa [a₁, (mem row hr y hy).2] at this
    have hi : ∀ row ∈ rows, ∀ y, row.known = .failedAt y → y ≤ x₂ := fun row hr y hy => by
      have := max₂ row (mem row hr y hy).1; rwa [a₂, (mem row hr y hy).2] at this
    obtain ⟨⟨i, hi', hi1⟩, -⟩ := hno r₁ (List.mem_toFinset.1 m₁) x₁ k₁
    obtain ⟨-, ⟨j, hj', hj1⟩⟩ := hno r₂ (List.mem_toFinset.1 m₂) x₂ k₂
    obtain ⟨e, he, hie, hif⟩ : ∃ e < x₁, i.known.range ⊆ Iic e ∧ failure i.known = 0 := by
      have li := (h i hi').2
      cases hk : i.known with
      | failedAt y => rw [hk] at hi1; exact absurd (hi1 (show y ∈ ({y} : Set ℝ) from rfl)) (not_lt.2 (lo i hi' y hk))
      | running y => rw [hk] at hi1; exact absurd (mem_Iio.1 (hi1 (show max y x₁ ∈ Ici y from mem_Ici.2 (le_max_left _ _)))) (not_lt.2 (le_max_right _ _))
      | failedBy y => rw [hk] at hi1; exact ⟨y, hi1 (show y ∈ Iic y from mem_Iic.2 le_rfl), le_rfl, rfl⟩
      | failedBetween l r =>
        rw [hk] at hi1 li; exact ⟨r, hi1 (show r ∈ Icc l r from ⟨le_of_lt li, le_rfl⟩), fun z hz => hz.2, rfl⟩
    obtain ⟨g, hg, hjg, hjf⟩ : ∃ g > x₂, j.known.range ⊆ Ici g ∧ failure j.known = 0 := by
      have lj := (h j hj').2
      cases hk : j.known with
      | failedAt y => rw [hk] at hj1; exact absurd (hj1 (show y ∈ ({y} : Set ℝ) from rfl)) (not_lt.2 (hi j hj' y hk))
      | running y => rw [hk] at hj1; exact ⟨y, hj1 (show y ∈ Ici y from mem_Ici.2 le_rfl), le_rfl, rfl⟩
      | failedBy y => rw [hk] at hj1; exact absurd (mem_Ioi.1 (hj1 (show min y x₂ ∈ Iic y from mem_Iic.2 (min_le_left _ _)))) (not_lt.2 (min_le_right _ _))
      | failedBetween l r =>
        rw [hk] at hj1 lj; exact ⟨l, hj1 (show l ∈ Icc l r from ⟨le_rfl, le_of_lt lj⟩), fun z hz => hz.1, rfl⟩
    exact beta4_bounded_between h hi' hj' hif hjf hie hjg fun row hr y hy => ⟨he.trans_le (lo row hr y hy), (hi row hr y hy).trans_lt hg⟩
  · rintro ⟨⟨known, n⟩, hr₀, x, hk, hcase⟩ B
    simp only at hk
    subst hk
    rcases hcase with hlow | hup
    · exact beta4_no_limit_low h hr₀ hlow B
    · -- the mirror image
      have hx' : (⟨.failedAt (-x), n⟩ : Row) ∈ rows.map flipRow := List.mem_map.2 ⟨_, hr₀, rfl⟩
      have hr' : ∀ row ∈ rows.map flipRow, ¬row.known.range ⊆ Iio (-x) := by
        intro row hr hsub
        obtain ⟨⟨known, m⟩, hr1, rfl⟩ := List.mem_map.1 hr
        refine hup _ hr1 fun z hz => ?_
        have : -z ∈ (flip known).range := by
          cases known with
          | failedAt y => exact congrArg Neg.neg (show z = y from hz)
          | running y => exact neg_le_neg (show y ≤ z from hz)
          | failedBy y => exact neg_le_neg (show z ≤ y from hz)
          | failedBetween l r => exact ⟨neg_le_neg hz.2, neg_le_neg hz.1⟩
        exact neg_lt_neg_iff.1 (mem_Iio.1 (hsub this))
      obtain ⟨al, be, a, b, h1, h2, h3, h4, h5⟩ := beta4_no_limit_low (flip_legal h) hx' hr' B
      have e : beta4 al be a b = fun y => beta4 be al (-b) (-a) (-y) := by
        ext y; have := beta4_flip (al := be) (be := al) (a := -b) (b := -a) (by linarith) y; rw [neg_neg, neg_neg] at this; exact this.symm
      refine ⟨be, al, -b, -a, h2, h1, by linarith, fun row hr => ?_, ?_⟩
      · have := h4 (flipRow row) (List.mem_map_of_mem hr)
        rw [e] at this
        rwa [show (flipRow row).known = flip row.known from rfl, flip_lik] at this
      · rwa [e, flip_logLik] at h5

end Surpyval.LargerFamiliesBeta4

#print axioms Surpyval.LargerFamiliesBeta4.beta4_no_limit_iff
