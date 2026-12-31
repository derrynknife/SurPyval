import SurpyvalProofs.TruncatedLaws
import SurpyvalProofs.CeilingRows

/-!
# Truncated data and the laws that a Weibull tends to: the search for the best power of the age has one peak

Any rows, each with a window of its own. The log-likelihood of the laws that fall like a power of the age is concave in the power, and so is that of the laws that
rise (`power_laws_concave`). The page `docs/proofs/truncated.rst` says so where it names the limits, and the package's search for the best power (`_power_law`) rests
on it.
-/

open Real Set Filter Topology

namespace Surpyval.Truncated

variable {rows : List Row}

/-! ## The two curves of power laws have one peak at most -/

section Bend

/-- the first two slopes of the log of the chance to fail in a stretch of length `z`, in the rate `x` -/
lemma ratio_bend {z x : ℝ} (hz : 0 < z) (hx : 0 < x) :
    HasDerivAt (fun x => log (1 - exp (-(x * z)))) (etaOf (x * z) / x) x ∧ HasDerivAt (fun x => etaOf (x * z) / x) (-(cschPart (x * z) / x ^ 2)) x := by
  have hxz := mul_pos hx hz
  have d : HasDerivAt (fun x : ℝ => x * z) z x := by simpa using (hasDerivAt_id x).mul_const z
  constructor
  · refine ((d.neg.exp.const_sub 1).log (fail_pos hxz).ne').congr_deriv ?_
    have h1 := (expm1_pos hxz).ne'
    have h2 := (fail_pos hxz).ne'
    have e : exp (x * z) * exp (-(x * z)) = 1 := by rw [← exp_add]; simp
    simp only [Pi.neg_apply]
    unfold etaOf
    rw [div_eq_div_iff h2 hx.ne']
    field_simp
    linear_combination e
  · refine (((hasDeriv_etaOf hxz).comp x d).div (hasDerivAt_id x) hx.ne').congr_deriv ?_
    have h1 := etaOf_chiOf hxz
    rw [chiOf_eq, sub_sub_cancel] at h1
    rw [← h1]
    simp only [id, Function.comp]
    field_simp; ring

lemma concave_of_slopes {f f' f'' : ℝ → ℝ} (h1 : ∀ x, 0 < x → HasDerivAt f (f' x) x) (h2 : ∀ x, 0 < x → HasDerivAt f' (f'' x) x) (h3 : ∀ x, 0 < x → f'' x ≤ 0) :
    ConcaveOn ℝ (Ioi 0) f := by
  refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ioi 0) (fun x hx => (h1 x hx).continuousAt.continuousWithinAt) (f' := f') (f'' := f'') ?_ ?_ ?_
  all_goals rw [interior_Ioi]
  exacts [fun x hx => (h1 x hx).hasDerivWithinAt, fun x hx => (h2 x hx).hasDerivWithinAt, h3]

/-- the chance to fail in a stretch over that in a longer one -/
lemma concave_ratio {z w : ℝ} (hz : 0 < z) (hzw : z ≤ w) : ConcaveOn ℝ (Ioi 0) fun x => log (1 - exp (-(x * z))) - log (1 - exp (-(x * w))) := by
  have hw := hz.trans_le hzw
  refine concave_of_slopes (fun x hx => (ratio_bend hz hx).1.sub (ratio_bend hw hx).1) (fun x hx => (ratio_bend hz hx).2.sub (ratio_bend hw hx).2) fun x hx => ?_
  have : cschPart (x * w) ≤ cschPart (x * z) := by
    rcases hzw.eq_or_lt with e | e
    exacts [e ▸ le_rfl, (cschPart_lt (mul_pos hx hz) (mul_lt_mul_of_pos_left e hx)).le]
  have := div_le_div_of_nonneg_right this (pow_pos hx 2).le
  linarith

lemma concave_open {z : ℝ} (hz : 0 < z) : ConcaveOn ℝ (Ioi 0) fun x => log (1 - exp (-(x * z))) :=
  concave_of_slopes (fun x hx => (ratio_bend hz hx).1) (fun x hx => (ratio_bend hz hx).2) fun x hx => by
    have : 0 ≤ cschPart (x * z) / x ^ 2 := div_nonneg (sq_nonneg _) (sq_nonneg _)
    linarith

/-- the density over the chance to fail in a stretch -/
lemma concave_density {w : ℝ} (hw : 0 < w) : ConcaveOn ℝ (Ioi 0) fun x => log x - log (1 - exp (-(x * w))) := by
  refine concave_of_slopes (fun x hx => (hasDerivAt_log hx.ne').sub (ratio_bend hw hx).1) (fun x hx => (hasDerivAt_inv hx.ne').sub (ratio_bend hw hx).2) fun x hx => ?_
  have h1 := cschPart_lt_one (mul_pos hx hw)
  have h2 := div_le_div_of_nonneg_right h1.le (pow_pos hx 2).le
  rw [one_div] at h2
  linarith

lemma concave_line (c d : ℝ) : ConcaveOn ℝ (Ioi 0) fun x : ℝ => c * x + d :=
  ⟨convex_Ioi 0, fun x _ y _ s t _ _ hst => by simp only [smul_eq_mul]; exact le_of_eq (by linear_combination d * hst)⟩

lemma concave_mul {f : ℝ → ℝ} {c : ℝ} (hc : 0 ≤ c) (hf : ConcaveOn ℝ (Ioi 0) f) : ConcaveOn ℝ (Ioi 0) fun x => c * f x := hf.smul hc

lemma concave_congr {f g : ℝ → ℝ} (hf : ConcaveOn ℝ (Ioi 0) f) (e : ∀ x, 0 < x → g x = f x) : ConcaveOn ℝ (Ioi 0) g := hf.congr fun x hx => (e x hx).symm

lemma concave_sum {F : Row → ℝ → ℝ} (h : ∀ row ∈ rows, ConcaveOn ℝ (Ioi 0) (F row)) : ConcaveOn ℝ (Ioi 0) fun x => (rows.map fun row => F row x).sum := by
  induction rows with
  | nil => simpa using concaveOn_const (0:ℝ) (convex_Ioi (0:ℝ))
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h r List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

end Bend

/-- a unit that entered late, under the laws that fall -/
lemma concave_fall_row {row : Row} (h : row.Legal) (hl : 0 < row.l) : ConcaveOn ℝ (Ioi 0) fun H => underLaw (fallMass H) (fallDens H) row := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have hstop' := (ends_iff_lt h).2
  have pos : ∀ p q : ℝ, 0 < p → p < q → 0 < cum p q 0 := fun p q hp hpq => cum_pos_edge hp.le hpq le_rfl (Or.inl hp)
  have c0 : ∀ x y : ℝ, cum x y 0 = log y - log x := fun x y => by unfold cum; rw [ite_eq_left rfl]
  -- a range in the window
  have range : ∀ (a : ℝ) (q r : WithTop ℝ), row.l ≤ a → (a : WithTop ℝ) < q → q ≤ r → ConcaveOn ℝ (Ioi 0) fun H =>
      onEnd (fun q => log (1 - exp (-(H * cum a q 0)))) q - onEnd (fun q => log (1 - exp (-(H * cum row.l q 0)))) r := by
    intro a q r ha haq hqr
    induction r with
    | top =>
      induction q with
      | top => simpa [onEnd] using concaveOn_const (0:ℝ) (convex_Ioi (0:ℝ))
      | coe q => exact concave_congr (concave_open (pos a q (hl.trans_le ha) (WithTop.coe_lt_coe.mp haq))) fun x _ => by simp only [onEnd, sub_zero]
    | coe r =>
      lift q to ℝ using (hqr.trans_lt (WithTop.coe_lt_top r)).ne
      have hqr := WithTop.coe_le_coe.mp hqr
      have haq := WithTop.coe_lt_coe.mp haq
      refine concave_ratio (pos a q (hl.trans_le ha) haq) ?_
      rw [c0, c0]
      linarith [log_le_log hl ha, log_le_log ((hl.trans_le ha).trans haq) hqr]
  have key : ConcaveOn ℝ (Ioi 0) fun H => row.adds 0 H := by
    unfold Row.adds
    refine concave_mul hn.le ?_
    have line := concave_line (-cum row.l row.aliveAt 0) (row.exact * (0 * log row.aliveAt - log row.aliveAt))
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x =>
      have dens : ConcaveOn ℝ (Ioi 0) fun H => log H - onEnd (fun q => log (1 - exp (-(H * cum l q 0)))) r := by
        induction r with
        | top => exact concave_congr (strictConcaveOn_log_Ioi.concaveOn) fun x _ => by simp only [onEnd, sub_zero]
        | coe r => exact concave_density (pos l r hl (WithTop.coe_lt_coe.mp hlr))
      exact concave_congr (line.add dens) fun H _ => by simp only [Row.exact, Row.aliveAt, Row.goneBy, onEnd, Pi.add_apply]; ring
    | running x => exact concave_congr (line.add (range x r r hls hstop le_rfl)) fun H _ => by simp only [Row.exact, Row.aliveAt, Row.goneBy, Pi.add_apply]; ring
    | failedBy x => exact concave_congr (line.add (range l x r le_rfl hstop hstop')) fun H _ => by simp only [Row.exact, Row.aliveAt, Row.goneBy, Pi.add_apply]; ring
    | failedBetween a c => exact concave_congr (line.add (range a c r hls hstop hstop')) fun H _ => by simp only [Row.exact, Row.aliveAt, Row.goneBy, Pi.add_apply]; ring
  exact concave_congr key fun H hH => under_fall h hl hH

/-- a unit whose window has an end, under the laws that rise -/
lemma concave_rise_row {row : Row} (h : row.Legal) (hr : row.r ≠ ⊤) : ConcaveOn ℝ (Ioi 0) fun b => underLaw (riseMass b) (riseDens b) row := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  obtain ⟨seen, l, r, n⟩ := row
  lift r to ℝ using hr
  have hl0 : 0 ≤ l := hl0
  have hlr : l < r := WithTop.coe_lt_coe.mp hlr
  have hr : 0 < r := hl0.trans_lt hlr
  have hlr' : l < r := hlr
  -- the log of a mass, from its end
  have mass : ∀ p q b : ℝ, 0 < b → 0 < p → p < q → log (q ^ b - p ^ b) = b * log q + log (1 - exp (-(b * (log q - log p)))) := by
    intro p q b hb hp hpq
    have hq := hp.trans hpq
    have hL := mul_pos hb (sub_pos.mpr (log_lt_log hp hpq))
    have e : q ^ b - p ^ b = q ^ b * (1 - exp (-(b * (log q - log p)))) := by
      rw [rpow_def_of_pos hp, rpow_def_of_pos hq, mul_sub, mul_one, ← exp_add]; ring_nf
    rw [e, log_mul (rpow_pos_of_pos hq _).ne' (fail_pos hL).ne', log_rpow hq]
  have mass0 : ∀ q b : ℝ, 0 < b → 0 < q → log (q ^ b - 0 ^ b) = b * log q := fun q b hb hq => by rw [zero_rpow hb.ne', sub_zero, log_rpow hq]
  have range : ∀ a q : ℝ, l ≤ a → a < q → q ≤ r → ConcaveOn ℝ (Ioi (0:ℝ)) fun b : ℝ => n * (log (q ^ b - a ^ b) - log (r ^ b - l ^ b)) := by
    intro a q ha haq hqr
    refine concave_mul hn.le ?_
    have hq : 0 < q := (hl0.trans ha).trans_lt haq
    rcases hl0.eq_or_lt with rfl | hl
    · rcases ha.eq_or_lt with rfl | ha
      · exact concave_congr (concave_line (log q - log r) 0) fun b hb => by rw [mass0 q b hb hq, mass0 r b hb hr]; ring
      · exact concave_congr ((concave_line (log q - log r) 0).add (concave_open (sub_pos.mpr (log_lt_log ha haq)))) fun b hb => by
          rw [mass a q b hb ha haq, mass0 r b hb hr]; simp only [Pi.add_apply]; ring
    · have ha0 := hl.trans_le ha
      refine concave_congr ((concave_line (log q - log r) 0).add (concave_ratio (sub_pos.mpr (log_lt_log ha0 haq)) (w := log r - log l) ?_)) fun b hb => by
        rw [mass a q b hb ha0 haq, mass l r b hb hl hlr']; simp only [Pi.add_apply]; ring
      linarith [log_le_log hl ha, log_le_log hq hqr]
  obtain ⟨-, -, h⟩ := h
  unfold underLaw
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl0 h.1
    refine concave_mul hn.le ?_
    have dens : ∀ b, 0 < b → log (b * x ^ (b - 1)) = log b + (b - 1) * log x := fun b hb => by rw [log_mul hb.ne' (rpow_pos_of_pos hx _).ne', log_rpow hx]
    rcases hl0.eq_or_lt with rfl | hl
    · refine concave_congr ((concave_line (log x - log r) (-log x)).add strictConcaveOn_log_Ioi.concaveOn) fun b hb => ?_
      show log (b * x ^ (b - 1)) - log (r ^ b - 0 ^ b) = _
      rw [dens b hb, mass0 r b hb hr]; simp only [Pi.add_apply]; ring
    · refine concave_congr ((concave_line (log x - log r) (-log x)).add (concave_density (sub_pos.mpr (log_lt_log hl hlr')))) fun b hb => ?_
      show log (b * x ^ (b - 1)) - log (r ^ b - l ^ b) = _
      rw [dens b hb, mass l r b hb hl hlr']; simp only [Pi.add_apply]; ring
  | running x => exact range x r h.1 (WithTop.coe_lt_coe.mp h.2) le_rfl
  | failedBy x => exact range l x le_rfl h.1 (WithTop.coe_le_coe.mp h.2)
  | failedBetween a c => exact range a c h.1 h.2.1 (WithTop.coe_le_coe.mp h.2.2)

/-- **The log-likelihood of the laws that fall like a power of the age is concave in the power, and so is that of those that rise.** So each has one peak at most,
and a power at which the slope turns gives the highest value: what the package's search for the best power law rests on. -/
theorem power_laws_concave (h : ∀ row ∈ rows, row.Legal) : ConcaveOn ℝ (Ioi 0) (fallLawLik rows) ∧ ConcaveOn ℝ (Ioi 0) (riseLawLik rows) := by
  classical
  constructor
  · unfold fallLawLik
    refine concave_sum (F := fun row H => if 0 < row.l then underLaw (fallMass H) (fallDens H) row else 0) fun row hr => ?_
    by_cases hl : 0 < row.l
    · simp only [ite_eq_left hl]; exact concave_fall_row (h row hr) hl
    · simp only [ite_eq_right hl]; exact concaveOn_const (0:ℝ) (convex_Ioi (0:ℝ))
  · unfold riseLawLik
    refine concave_sum (F := fun row b => if row.r ≠ ⊤ then underLaw (riseMass b) (riseDens b) row else 0) fun row hr => ?_
    by_cases ht : row.r ≠ ⊤
    · simp only [ite_eq_left ht]; exact concave_rise_row (h row hr) ht
    · simp only [ite_eq_right ht]; exact concaveOn_const (0:ℝ) (convex_Ioi (0:ℝ))

end Surpyval.Truncated

#print axioms Surpyval.Truncated.power_laws_concave
