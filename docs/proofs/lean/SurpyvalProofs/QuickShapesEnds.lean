import SurpyvalProofs.QuickShapesBounds
import SurpyvalProofs.LargerFamiliesGammaCeiling
import SurpyvalProofs.LargerFamiliesExpoLimits

/-!
Theorem 3 of quick_shapes.rst, and the part of Theorem 5 that goes with it: where the best power law that stops at an age is above the level, members that the
level allows come as near as one likes to the chance that any power law at the level gives, and leave no value between out.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesPlace Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesGammaLimits
open Surpyval.LargerFamiliesNone Surpyval.LargerFamiliesGammaCeiling Surpyval.QuickShapesBounds

namespace Surpyval.QuickShapesEnds

variable {M : Set (ℝ → ℝ)} {rows : List Row} {h t : ℝ}

/-! ## The power laws on the scale `(r, r c)` -/

/-- The power law with the rate `r = q.1` that stops at `c = q.2 / q.1`. -/
noncomputable def powerAt (q : ℝ × ℝ) : ℝ → ℝ := powerLaw (q.2 / q.1) q.1

lemma powerAt_eq (c : ℝ) {r : ℝ} (hr : 0 < r) : powerAt (r, r * c) = powerLaw c r := by
  simp only [powerAt]; rw [mul_div_cancel_left₀ _ hr.ne']

lemma at_lt {q : ℝ × ℝ} (hq : 0 < q.1) (y : ℝ) : y < q.2 / q.1 ↔ q.1 * y - q.2 < 0 := by
  rw [lt_div_iff₀ hq]; constructor <;> intro h <;> linarith

lemma at_exp {q : ℝ × ℝ} (hq : 0 < q.1) (y : ℝ) : q.1 * (y - q.2 / q.1) = q.1 * y - q.2 := by field_simp

/-- The chance to have failed. -/
lemma failed_powerAt {q : ℝ × ℝ} (hq : 0 < q.1) (y : ℝ) : failed (powerAt q) y = exp (min (q.1 * y - q.2) 0) := by
  simp only [failed, powerAt]
  rw [power_upto _ hq, at_exp hq]
  by_cases hy : y < q.2 / q.1
  · rw [ite_eq_left hy, min_eq_left ((at_lt hq y).1 hy).le]
  · rw [ite_eq_right hy, min_eq_right (not_lt.1 (mt (at_lt hq y).2 hy)), exp_zero]

lemma alive_powerAt {q : ℝ × ℝ} (hq : 0 < q.1) (y : ℝ) : alive (powerAt q) y = 1 - exp (min (q.1 * y - q.2) 0) := by
  rw [← failed_powerAt hq]
  exact chance_after (powerLaw_density _ hq).integrable (powerLaw_density _ hq).one y

/-- What a row asks of the end. -/
def Ok (k : Known) (q : ℝ × ℝ) : Prop :=
  match k with
  | .failedAt y => q.1 * y - q.2 ≤ 0
  | .running y => q.1 * y - q.2 < 0
  | .failedBy _ => True
  | .failedBetween l _ => q.1 * l - q.2 < 0

/-- The log of what is known of it. -/
noncomputable def val (k : Known) (q : ℝ × ℝ) : ℝ :=
  match k with
  | .failedAt y => log q.1 + (q.1 * y - q.2)
  | .running y => log (1 - exp (q.1 * y - q.2))
  | .failedBy y => min (q.1 * y - q.2) 0
  | .failedBetween l z => log (exp (min (q.1 * z - q.2) 0) - exp (q.1 * l - q.2))

lemma lik_powerAt {row : Row} (hl : row.Legal) {q : ℝ × ℝ} (hq : 0 < q.1) :
    (0 < row.known.lik (powerAt q) ↔ Ok row.known q) ∧ (Ok row.known q → log (row.known.lik (powerAt q)) = val row.known q) := by
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    have e : (Known.failedAt y).lik (powerAt q) = if y ≤ q.2 / q.1 then q.1 * exp (q.1 * y - q.2) else 0 := by
      show powerLaw _ _ y = _; rw [powerLaw, at_exp hq]
    have i : y ≤ q.2 / q.1 ↔ q.1 * y - q.2 ≤ 0 := by rw [le_div_iff₀ hq]; constructor <;> intro h <;> linarith
    show (0 < (Known.failedAt y).lik (powerAt q) ↔ q.1 * y - q.2 ≤ 0) ∧ (q.1 * y - q.2 ≤ 0 → log ((Known.failedAt y).lik (powerAt q)) = log q.1 + (q.1 * y - q.2))
    rw [e]
    by_cases hy : y ≤ q.2 / q.1
    · rw [ite_eq_left hy]
      exact ⟨⟨fun _ => i.1 hy, fun _ => by positivity⟩, fun _ => by rw [log_mul hq.ne' (exp_pos _).ne', log_exp]⟩
    · rw [ite_eq_right hy]
      exact ⟨⟨fun h => absurd h (lt_irrefl _), fun h => absurd (i.2 h) hy⟩, fun h => absurd (i.2 h) hy⟩
  | .running y =>
    have e : (Known.running y).lik (powerAt q) = 1 - exp (min (q.1 * y - q.2) 0) := alive_powerAt hq y
    show (0 < (Known.running y).lik (powerAt q) ↔ q.1 * y - q.2 < 0) ∧ (q.1 * y - q.2 < 0 → log ((Known.running y).lik (powerAt q)) = log (1 - exp (q.1 * y - q.2)))
    rw [e]
    refine ⟨⟨fun h => ?_, fun h => ?_⟩, fun h => by rw [min_eq_left h.le]⟩
    · by_contra! hn; rw [min_eq_right hn, exp_zero, sub_self] at h; exact lt_irrefl _ h
    · rw [min_eq_left h.le, sub_pos]; exact exp_lt_one_iff.2 h
  | .failedBy y =>
    have e : (Known.failedBy y).lik (powerAt q) = exp (min (q.1 * y - q.2) 0) := failed_powerAt hq y
    show (0 < (Known.failedBy y).lik (powerAt q) ↔ True) ∧ (True → log ((Known.failedBy y).lik (powerAt q)) = min (q.1 * y - q.2) 0)
    rw [e]
    exact ⟨⟨fun _ => trivial, fun _ => exp_pos _⟩, fun _ => log_exp _⟩
  | .failedBetween l z =>
    have hlz : l < z := hl.2
    have d := powerLaw_density (q.2 / q.1) hq
    have e : (Known.failedBetween l z).lik (powerAt q) = exp (min (q.1 * z - q.2) 0) - exp (min (q.1 * l - q.2) 0) := by
      rw [← failed_powerAt hq, ← failed_powerAt hq]
      show ∫ x in Icc l z, powerAt q x = _
      rw [integral_Icc_eq_integral_Ioc]
      have h := setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc (d.integrable.integrableOn (s := Iic l))
        (d.integrable.integrableOn (s := Ioc l z))
      rw [Iic_union_Ioc_eq_Iic hlz.le] at h
      simp only [failed, powerAt]; linarith
    show (0 < (Known.failedBetween l z).lik (powerAt q) ↔ q.1 * l - q.2 < 0) ∧
      (q.1 * l - q.2 < 0 → log ((Known.failedBetween l z).lik (powerAt q)) = log (exp (min (q.1 * z - q.2) 0) - exp (q.1 * l - q.2)))
    rw [e]
    have up : q.1 * l - q.2 < q.1 * z - q.2 := by nlinarith
    refine ⟨⟨fun h => ?_, fun h => ?_⟩, fun h => by rw [min_eq_left (a := q.1 * l - q.2) h.le]⟩
    · by_contra! hn
      rw [min_eq_right hn, min_eq_right (hn.trans up.le), sub_self] at h; exact lt_irrefl _ h
    · rw [min_eq_left (a := q.1 * l - q.2) h.le, sub_pos, exp_lt_exp]; exact lt_min up h

/-- `log (1 - e^x)` before 0 is concave. -/
lemma gap_concave : ConcaveOn ℝ (Iio 0) fun x : ℝ => log (1 - exp x) := by
  have hp : ∀ x ∈ Iio (0 : ℝ), 0 < 1 - exp x := fun x hx => sub_pos.2 (exp_lt_one_iff.2 hx)
  refine ⟨convex_Iio 0, fun x hx y hy s t hs ht hst => ?_⟩
  have h1 := convexOn_exp.2 (mem_univ x) (mem_univ y) hs ht hst
  have h2 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (hp x hx)) (mem_Ioi.2 (hp y hy)) hs ht hst
  simp only [smul_eq_mul] at h1 h2 ⊢
  refine h2.trans (log_le_log ?_ ?_)
  · have := (convex_Ioi (0 : ℝ)) (mem_Ioi.2 (hp x hx)) (mem_Ioi.2 (hp y hy)) hs ht hst
    exact mem_Ioi.1 this
  · linarith

/-- One row between two power laws. -/
lemma val_between {k : Known} (hl : ∀ l z, k = .failedBetween l z → l < z) {p q : ℝ × ℝ} (hp : 0 < p.1) (hq : 0 < q.1) (op : Ok k p) (oq : Ok k q) {s t : ℝ} (hs : 0 < s)
    (ht : 0 < t) (hst : s + t = 1) : Ok k (s • p + t • q) ∧ s * val k p + t * val k q ≤ val k (s • p + t • q) := by
  have at_ : ∀ y, (s • p + t • q).1 * y - (s • p + t • q).2 = s * (p.1 * y - p.2) + t * (q.1 * y - q.2) := fun y => by
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  have neg : ∀ {x y : ℝ}, x < 0 → y < 0 → s * x + t * y < 0 := fun hx hy => add_neg (mul_neg_of_pos_of_neg hs hx) (mul_neg_of_pos_of_neg ht hy)
  have mins : ∀ x y : ℝ, s * min x 0 + t * min y 0 ≤ min (s * x + t * y) 0 := fun x y => by
    refine le_min (add_le_add (mul_le_mul_of_nonneg_left (min_le_left _ _) hs.le) (mul_le_mul_of_nonneg_left (min_le_left _ _) ht.le)) ?_
    exact add_nonpos (mul_nonpos_of_nonneg_of_nonpos hs.le (min_le_right _ _)) (mul_nonpos_of_nonneg_of_nonpos ht.le (min_le_right _ _))
  match k with
  | .failedAt y =>
    simp only [Ok, val] at op oq ⊢
    rw [at_]
    refine ⟨add_nonpos (mul_nonpos_of_nonneg_of_nonpos hs.le op) (mul_nonpos_of_nonneg_of_nonpos ht.le oq), ?_⟩
    have b : s * log p.1 + t * log q.1 ≤ log (s • p + t • q).1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hp) (mem_Ioi.2 hq) hs.le ht.le hst
    linarith
  | .running y =>
    simp only [Ok, val] at op oq ⊢
    rw [at_]
    exact ⟨neg op oq, gap_concave.2 op oq hs.le ht.le hst⟩
  | .failedBy y =>
    simp only [Ok, val]
    rw [at_]
    exact ⟨trivial, mins _ _⟩
  | .failedBetween l z =>
    simp only [Ok, val] at op oq ⊢
    rw [at_, at_]
    refine ⟨neg op oq, ?_⟩
    have hlz := hl l z rfl
    have form : ∀ {u v : ℝ}, u < v → log (exp v - exp u) = v + log (1 - exp (u - v)) := fun {u v} huv => by
      have : exp v - exp u = exp v * (1 - exp (u - v)) := by rw [mul_sub, ← exp_add]; ring_nf
      rw [this, log_mul (exp_pos _).ne' (sub_pos.2 (exp_lt_one_iff.2 (sub_neg.2 huv))).ne', log_exp]
    have lp : p.1 * l - p.2 < min (p.1 * z - p.2) 0 := lt_min (by nlinarith) op
    have lq : q.1 * l - q.2 < min (q.1 * z - q.2) 0 := lt_min (by nlinarith) oq
    set vp := min (p.1 * z - p.2) 0
    set vq := min (q.1 * z - q.2) 0
    set up := p.1 * l - p.2
    set uq := q.1 * l - q.2
    have hm := mins (p.1 * z - p.2) (q.1 * z - q.2)
    have c := gap_concave.2 (show up - vp ∈ Iio (0 : ℝ) from sub_neg.2 lp) (show uq - vq ∈ Iio (0 : ℝ) from sub_neg.2 lq) hs.le ht.le hst
    simp only [smul_eq_mul] at c
    have e : s * (up - vp) + t * (uq - vq) = (s * up + t * uq) - (s * vp + t * vq) := by ring
    have lt : s * up + t * uq < s * vp + t * vq := add_lt_add (mul_lt_mul_of_pos_left lp hs) (mul_lt_mul_of_pos_left lq ht)
    rw [e] at c
    rw [form lp, form lq]
    calc s * (vp + log (1 - exp (up - vp))) + t * (vq + log (1 - exp (uq - vq))) =
          (s * vp + t * vq) + (s * log (1 - exp (up - vp)) + t * log (1 - exp (uq - vq))) := by ring
      _ ≤ (s * vp + t * vq) + log (1 - exp ((s * up + t * uq) - (s * vp + t * vq))) := by linarith
      _ = log (exp (s * vp + t * vq) - exp (s * up + t * uq)) := (form lt).symm
      _ ≤ _ := log_le_log (sub_pos.2 (exp_lt_exp.2 lt)) (sub_le_sub_right (exp_le_exp.2 hm) _)

/-- In `(r, r c)` the log-likelihood of the power laws is concave on the convex set where the data are possible. -/
theorem power_line (hl : ∀ row ∈ rows, row.Legal) {p q : ℝ × ℝ} (hp : 0 < p.1) (hq : 0 < q.1) (pp : PossibleD rows (powerAt p))
    (pq : PossibleD rows (powerAt q)) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    PossibleD rows (powerAt (s • p + t • q)) ∧ s * logLik rows (powerAt p) + t * logLik rows (powerAt q) ≤ logLik rows (powerAt (s • p + t • q)) := by
  have h0 : 0 < (s • p + t • q).1 := add_pos (mul_pos hs hp) (mul_pos ht hq)
  have one : ∀ row ∈ rows, Ok row.known (s • p + t • q) ∧ s * val row.known p + t * val row.known q ≤ val row.known (s • p + t • q) := fun row hr => by
    refine val_between (fun l z e => ?_) hp hq ((lik_powerAt (hl row hr) hp).1.1 (pp row hr)) ((lik_powerAt (hl row hr) hq).1.1 (pq row hr)) hs ht hst
    have := (hl row hr).2; rw [e] at this; exact this
  refine ⟨fun row hr => (lik_powerAt (hl row hr) h0).1.2 (one row hr).1, ?_⟩
  simp only [logLik]
  rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
  refine List.sum_le_sum fun row hr => ?_
  have hn := (hl row hr).1
  rw [(lik_powerAt (hl row hr) hp).2 ((lik_powerAt (hl row hr) hp).1.1 (pp row hr)),
    (lik_powerAt (hl row hr) hq).2 ((lik_powerAt (hl row hr) hq).1.1 (pq row hr)), (lik_powerAt (hl row hr) h0).2 (one row hr).1]
  have := mul_le_mul_of_nonneg_left (one row hr).2 hn.le
  linarith

/-! ## Members near a power law, with the same shape for all of them -/

/-- Shapes whose members come near every power law. -/
def PowerNear (M : Set (ℝ → ℝ)) : Prop :=
  ∃ d : ℕ → ℝ → ℝ, (∀ n, d n ∈ M) ∧ ∀ c r, 0 < r → ∃ a : ℕ → ℝ, ∀ y, Tendsto (fun n => placed (d n) r (a n) y) atTop (𝓝 (powerLaw c r y))

/-- The log-likelihood and the chance to have failed tend to those of the law. -/
lemma near_law (hM : Laws M) {s : ℕ → ℝ → ℝ} (hs : ∀ n, s n ∈ M) {q : ℝ × ℝ} (hq : 0 < q.1) (lim : ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (powerAt q y)))
    (hp : PossibleD rows (powerAt q)) (t : ℝ) : Tendsto (fun n => logLik rows (s n)) atTop (𝓝 (logLik rows (powerAt q))) ∧
      Tendsto (fun n => failed (s n) t) atTop (𝓝 (failed (powerAt q) t)) := by
  have dens : ∀ n, IsDensity (s n) := fun n => ⟨fun y => (hM.pos _ (hs n) y).le, hM.integrable _ (hs n), hM.one _ (hs n)⟩
  have hd := powerLaw_density (q.2 / q.1) hq
  refine ⟨logLik_tendsto dens hd lim hp, ?_⟩
  have f0 : 0 < failed (powerAt q) t := by rw [failed_powerAt hq]; exact exp_pos _
  have one := logLik_tendsto dens hd lim (rows := [⟨.failedBy t, 1⟩]) (fun row hr => by
    rw [List.mem_singleton.1 hr]; exact f0)
  have e : ∀ g : ℝ → ℝ, logLik [⟨.failedBy t, 1⟩] g = log (failed g t) := fun g => by simp [logLik, failed, Known.lik, Known.range]
  simp only [e] at one
  have h2 := (continuous_exp.tendsto _).comp one
  have h3 : exp (log (failed (powerLaw (q.2 / q.1) q.1) t)) = failed (powerAt q) t := exp_log f0
  rw [h3] at h2
  refine h2.congr fun n => ?_
  exact exp_log (up_to_mem (hM.pos _ (hs n)) (hM.integrable _ (hs n)) (hM.one _ (hs n)) t).1

/-- The line from `P` to a power law above the level: all past `P` are above the level. -/
lemma above_on_line (hl : ∀ row ∈ rows, row.Legal) {p q : ℝ × ℝ} (hp : 0 < p.1) (hq : 0 < q.1) (pp : PossibleD rows (powerAt p))
    (pq : PossibleD rows (powerAt q)) (h1 : h ≤ logLik rows (powerAt p)) (h2 : h < logLik rows (powerAt q)) {s : ℝ} (hs : 0 < s) (hs1 : s ≤ 1) :
    0 < ((1 - s) • p + s • q).1 ∧ PossibleD rows (powerAt ((1 - s) • p + s • q)) ∧ h < logLik rows (powerAt ((1 - s) • p + s • q)) := by
  rcases eq_or_lt_of_le hs1 with rfl | hs1
  · have : ((1 : ℝ) - 1) • p + (1 : ℝ) • q = q := by simp
    rw [this]; exact ⟨hq, pq, h2⟩
  · have hs' : 0 < 1 - s := by linarith
    obtain ⟨a, b⟩ := power_line hl hp hq pp pq hs' hs (by ring)
    refine ⟨add_pos (mul_pos hs' hp) (mul_pos hs hq), a, lt_of_lt_of_le ?_ b⟩
    have := mul_le_mul_of_nonneg_left h1 hs'.le
    have := mul_lt_mul_of_pos_left h2 hs
    linarith

lemma failed_on_line {p q : ℝ × ℝ} (hp : 0 < p.1) (hq : 0 < q.1) (t : ℝ) :
    ContinuousOn (fun s : ℝ => failed (powerAt ((1 - s) • p + s • q)) t) (Icc 0 1) := by
  have hw : ∀ s ∈ Icc (0 : ℝ) 1, 0 < ((1 - s) • p + s • q).1 := fun s hs => convex_places hp hq (show (0 : ℝ) ≤ 1 - s by linarith [hs.2]) hs.1 (show (1 : ℝ) - s + s = 1 by ring)
  have cw : Continuous fun s : ℝ => (1 - s) • p + s • q := by fun_prop
  have c : Continuous fun s : ℝ => exp (min (((1 - s) • p + s • q).1 * t - ((1 - s) • p + s • q).2) 0) :=
    continuous_exp.comp ((((continuous_fst.comp cw).mul_const t).sub (continuous_snd.comp cw)).min continuous_const)
  exact c.continuousOn.congr fun s hs => failed_powerAt (hw s hs) t

/-- Next to `P` on the line. -/
lemma near_start {p q : ℝ × ℝ} (hp : 0 < p.1) (hq : 0 < q.1) (t : ℝ) {U : Set ℝ} (hU : U ∈ 𝓝 (failed (powerAt p) t)) :
    ∃ s : ℝ, 0 < s ∧ s ≤ 1 ∧ failed (powerAt ((1 - s) • p + s • q)) t ∈ U := by
  have c := failed_on_line hp hq t 0 ⟨le_rfl, zero_le_one⟩
  have e0 : ((1 : ℝ) - 0) • p + (0 : ℝ) • q = p := by simp
  simp only [ContinuousWithinAt, e0] at c
  have h1 := c.mono_left (nhdsWithin_mono 0 (show Ioc (0 : ℝ) 1 ⊆ Icc 0 1 from Ioc_subset_Icc_self))
  haveI : (𝓝[Ioc (0 : ℝ) 1] 0).NeBot := by rw [nhdsWithin_Ioc_eq_nhdsGT zero_lt_one]; infer_instance
  obtain ⟨s, hs, hs2⟩ := ((h1.eventually hU).and self_mem_nhdsWithin).exists
  exact ⟨s, hs2.1, hs2.2, hs⟩

/-! ## Theorem 3 -/

/-- **Theorem 3** of quick_shapes.rst, for the chance to have failed by `t` itself. -/
theorem families_end_near (hM : Laws M) (hN : PowerNear M) (hl : ∀ row ∈ rows, row.Legal) {p q : ℝ × ℝ} (hp : 0 < p.1) (hq : 0 < q.1)
    (pp : PossibleD rows (powerAt p)) (pq : PossibleD rows (powerAt q)) (h1 : h ≤ logLik rows (powerAt p)) (h2 : h < logLik rows (powerAt q)) {U : Set ℝ}
    (hU : U ∈ 𝓝 (failed (powerAt p) t)) : ∃ g ∈ Region M rows h, failed g t ∈ U := by
  obtain ⟨V, hV, hVo, hpV⟩ := mem_nhds_iff.1 hU
  obtain ⟨s, hs, hs1, hsU⟩ := near_start hp hq t (hVo.mem_nhds hpV)
  obtain ⟨w0, wp, wh⟩ := above_on_line hl hp hq pp pq h1 h2 hs hs1
  obtain ⟨d, hd, hnear⟩ := hN
  obtain ⟨a, ha⟩ := hnear (((1 - s) • p + s • q).2 / ((1 - s) • p + s • q).1) _ w0
  have mem : ∀ n, placed (d n) ((1 - s) • p + s • q).1 (a n) ∈ M := fun n => hM.placed _ (hd n) _ _ w0
  obtain ⟨l1, l2⟩ := near_law hM mem w0 ha wp t
  obtain ⟨n, hn1, hn2⟩ := ((l1.eventually_const_lt wh).and (l2.eventually (hVo.mem_nhds hsU))).exists
  exact ⟨_, ⟨mem n, hn1.le⟩, hV hn2⟩

/-! ## Theorem 5, for the power laws -/

/-- **Theorem 5** of quick_shapes.rst, its last sentence: every value strictly between the chance that `P` gives and that of the law above the level is that of a member
that the level allows. -/
theorem families_end_no_gap (hc : LogConcaveLaws M) (hM : Laws M) (hN : PowerNear M) (hl : ∀ row ∈ rows, row.Legal) {p q : ℝ × ℝ} (hp : 0 < p.1)
    (hq : 0 < q.1) (pp : PossibleD rows (powerAt p)) (pq : PossibleD rows (powerAt q)) (h1 : h ≤ logLik rows (powerAt p))
    (h2 : h < logLik rows (powerAt q)) {x : ℝ} (hx : (failed (powerAt p) t < x ∧ x < failed (powerAt q) t) ∨ (failed (powerAt q) t < x ∧ x < failed (powerAt p) t)) :
    ∃ g ∈ Region M rows h, failed g t = x := by
  -- a law next to `P`, on its side of `x`, and members with one shape near it and near the other
  have go : ∀ U V : Set ℝ, IsOpen U → IsOpen V → failed (powerAt p) t ∈ U → failed (powerAt q) t ∈ V → (∀ u ∈ U, ∀ v ∈ V, x ∈ uIcc u v) →
      ∃ g ∈ Region M rows h, failed g t = x := by
    intro U V oU oV hU hV sep
    obtain ⟨s, hs, hs1, hsU⟩ := near_start hp hq t (oU.mem_nhds hU)
    obtain ⟨w0, wp, wh⟩ := above_on_line hl hp hq pp pq h1 h2 hs hs1
    obtain ⟨d, hd, hnear⟩ := hN
    obtain ⟨a, ha⟩ := hnear (((1 - s) • p + s • q).2 / ((1 - s) • p + s • q).1) _ w0
    obtain ⟨b, hb⟩ := hnear (q.2 / q.1) _ hq
    obtain ⟨l1, l2⟩ := near_law hM (fun n => hM.placed _ (hd n) _ (a n) w0) w0 ha wp t
    obtain ⟨m1, m2⟩ := near_law hM (fun n => hM.placed _ (hd n) _ (b n) hq) hq hb pq t
    obtain ⟨n, hn1, hn2, hn3, hn4⟩ := ((l1.eventually_const_lt wh).and ((l2.eventually (oU.mem_nhds hsU)).and
      ((m1.eventually_const_lt h2).and (m2.eventually (oV.mem_nhds hV))))).exists
    obtain ⟨w, -, hw, e⟩ := families_no_gap hc hM hl (hd n) (p := (_, a n)) (q := (q.1, b n)) w0 hq hn1.le hn3.le (sep _ hn2 _ hn4)
    exact ⟨_, hw, e⟩
  rcases hx with ⟨a, b⟩ | ⟨a, b⟩
  · exact go (Iio x) (Ioi x) isOpen_Iio isOpen_Ioi a b fun u hu v hv => mem_uIcc.2 (Or.inl ⟨(mem_Iio.1 hu).le, (mem_Ioi.1 hv).le⟩)
  · exact go (Ioi x) (Iio x) isOpen_Ioi isOpen_Iio b a fun u hu v hv => mem_uIcc.2 (Or.inr ⟨(mem_Iio.1 hv).le, (mem_Ioi.1 hu).le⟩)

/-- The chance to have failed under a power law rises strictly up to where it is 1. -/
lemma power_rises {q : ℝ × ℝ} (hq : 0 < q.1) {x y : ℝ} (hxy : x < y) (h1 : failed (powerAt q) x < 1) : failed (powerAt q) x < failed (powerAt q) y := by
  rw [failed_powerAt hq] at h1 ⊢
  rw [failed_powerAt hq, exp_lt_exp]
  have h1 := exp_lt_one_iff.1 h1
  have h2 : q.1 * x - q.2 < 0 := by by_contra! hn; rw [min_eq_right hn] at h1; exact lt_irrefl _ h1
  rw [min_eq_left h2.le]
  exact lt_min (by nlinarith) h2

/-- The same for the ages by which the share `u` has failed. -/
theorem families_end_no_gap_quantile (hc : LogConcaveLaws M) (hM : Laws M) (hN : PowerNear M) (hl : ∀ row ∈ rows, row.Legal) {p q : ℝ × ℝ}
    (hp : 0 < p.1) (hq : 0 < q.1) (pp : PossibleD rows (powerAt p)) (pq : PossibleD rows (powerAt q)) (h1 : h ≤ logLik rows (powerAt p))
    (h2 : h < logLik rows (powerAt q)) {x₁ x₂ x u : ℝ} (hu : u < 1) (e1 : failed (powerAt p) x₁ = u) (e2 : failed (powerAt q) x₂ = u)
    (hx : (x₁ < x ∧ x < x₂) ∨ (x₂ < x ∧ x < x₁)) : ∃ g ∈ Region M rows h, failed g x = u := by
  refine families_end_no_gap hc hM hN hl hp hq pp pq h1 h2 ?_
  have down : ∀ {w : ℝ × ℝ}, 0 < w.1 → ∀ {y z : ℝ}, failed (powerAt w) z = u → y < z → failed (powerAt w) y < u := fun {w} hw {y z} e hyz => by
    have m : failed (powerAt w) y ≤ failed (powerAt w) z := by
      rw [failed_powerAt hw, failed_powerAt hw, exp_le_exp]; exact min_le_min_right _ (by nlinarith)
    rw [← e]; exact power_rises hw hyz (by linarith)
  rcases hx with ⟨a, b⟩ | ⟨a, b⟩
  · refine Or.inr ⟨down hq e2 b, ?_⟩
    rw [← e1]; exact power_rises hp a (by rw [e1]; exact hu)
  · refine Or.inl ⟨down hp e1 b, ?_⟩
    rw [← e2]; exact power_rises hq a (by rw [e2]; exact hu)

end Surpyval.QuickShapesEnds

#print axioms Surpyval.QuickShapesEnds.power_line
#print axioms Surpyval.QuickShapesEnds.families_end_near
#print axioms Surpyval.QuickShapesEnds.families_end_no_gap
#print axioms Surpyval.QuickShapesEnds.families_end_no_gap_quantile
