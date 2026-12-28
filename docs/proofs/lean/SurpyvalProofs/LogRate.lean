import SurpyvalProofs.Rate
import SurpyvalProofs.NoWindows

/-!
# One row in the log of its rate, without the end of a window

At a held shape `beta` let the rate be `exp s`. What a row in a window without an end adds to the
log-likelihood is concave in `s`, and strictly if the row says something (`row_log_rate`). This is what
Theorem 2 (a) of `docs/proofs/ph_one_curve.rst` rests on. In the rate itself a unit still running adds a
straight line. In the log of the rate it bends, so every kind of row counts here.
-/

open Real Set

namespace Surpyval

lemma strictConcave_shift {f : ℝ → ℝ} (hf : StrictConcaveOn ℝ univ f) (c : ℝ) :
    StrictConcaveOn ℝ univ (fun s => f (c + s)) := by
  refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
  have h := hf.2 (mem_univ (c + x)) (mem_univ (c + y)) (fun he => hxy (add_left_cancel he)) ha hb hab
  simp only [smul_eq_mul] at h ⊢
  rwa [show c + (a * x + b * y) = a * (c + x) + b * (c + y) by linear_combination -c * hab]

/-- The cumulative hazard run through costs more and more. -/
lemma strictConcave_hazard {A : ℝ} (hA : 0 < A) : StrictConcaveOn ℝ univ (fun s => -(A * exp s)) := by
  have h := strictConcave_shift strictConcave_logS (log A)
  simpa only [exp_add, exp_log hA] using h

lemma concave_hazard {A : ℝ} (hA : 0 ≤ A) : ConcaveOn ℝ univ (fun s => -(A * exp s)) := by
  rcases hA.eq_or_lt with rfl | hA
  · simpa using concaveOn_const (𝕜 := ℝ) (0:ℝ) (convex_univ (𝕜 := ℝ) (E := ℝ))
  · exact (strictConcave_hazard hA).concaveOn

/-- The log of the chance to fail in a stretch with an end. -/
lemma strictConcave_mass {d : ℝ} (hd : 0 < d) :
    StrictConcaveOn ℝ univ (fun s => logMass (d : ℝ) (exp s)) := by
  have h := strictConcave_shift strictConcave_logF (log d)
  show StrictConcaveOn ℝ univ (fun s => log (1 - exp (-(d * exp s))))
  simpa only [exp_add, exp_log hd] using h

lemma concave_mass {d : WithTop ℝ} (hd : 0 < d) :
    ConcaveOn ℝ univ (fun s => logMass d (exp s)) := by
  induction d with
  | top => exact concaveOn_const (𝕜 := ℝ) (0:ℝ) convex_univ
  | coe d => exact (strictConcave_mass (WithTop.coe_pos.mp hd)).concaveOn

/-- What a row adds, in the log `s` of its rate. -/
noncomputable def Row.inLogRate (row : Row) (beta s : ℝ) : ℝ :=
  row.logLik (scaleAt beta (exp s)) beta

lemma concave_scaled {f g : ℝ → ℝ} {n : ℝ} (hn : 0 < n) (e : ∀ s, g s = n * f s)
    (hf : ConcaveOn ℝ univ f) : ConcaveOn ℝ univ g := by
  have : g = fun s => n • f s := funext e
  rw [this]; exact hf.smul hn.le

lemma strictConcave_scaled {f g : ℝ → ℝ} {n : ℝ} (hn : 0 < n) (e : ∀ s, g s = n * f s)
    (hf : StrictConcaveOn ℝ univ f) : StrictConcaveOn ℝ univ g := by
  refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
  have h := mul_lt_mul_of_pos_left (hf.2 (mem_univ x) (mem_univ y) hxy ha hb hab) hn
  simp only [smul_eq_mul, e] at h ⊢
  linarith

/-- **One row.** In a window without an end a row is concave in the log of its rate, and strictly
concave if it says something. -/
theorem row_log_rate {row : Row} (h : row.Legal) (hr : row.r = ⊤) {beta : ℝ} (hb : 0 < beta) :
    ConcaveOn ℝ univ (row.inLogRate beta) ∧
      (row.Says → StrictConcaveOn ℝ univ (row.inLogRate beta)) := by
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hr
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have window : ∀ s : ℝ, log (between (scaleAt beta (exp s)) beta l ⊤) = -(l ^ beta * exp s) := by
    intro s
    rw [log_between_scaleAt hb (exp_pos s) hl (WithTop.coe_lt_top l)]; simp [gap, logMass]
  -- a range from `a` to `q`
  have range : ∀ (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → ∀ s : ℝ,
      n * (log (between (scaleAt beta (exp s)) beta a q) -
        log (between (scaleAt beta (exp s)) beta l ⊤)) =
      n * (-((a ^ beta - l ^ beta) * exp s) + logMass (gap beta a q) (exp s)) := by
    intro a q hla haq s
    rw [window, log_between_scaleAt hb (exp_pos s) (hl.trans hla) haq]; ring
  have grow : ∀ a, l ≤ a → 0 ≤ a ^ beta - l ^ beta := fun a ha =>
    sub_nonneg.mpr (rpow_le_rpow hl ha hb.le)
  have grow' : ∀ a, l < a → 0 < a ^ beta - l ^ beta := fun a ha =>
    sub_pos.mpr (rpow_lt_rpow hl ha hb)
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    have hs : StrictConcaveOn ℝ univ (Row.inLogRate ⟨.failedAt x, l, ⊤, n⟩ beta) := by
      refine strictConcave_scaled (f := fun s => -((x ^ beta - l ^ beta) * exp s) +
        (s + log (beta * x ^ beta / x))) hn (fun s => ?_) ?_
      · simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance]
        rw [window, log_dens_scaleAt hb (exp_pos s) hx, log_exp]; ring
      · refine (strictConcave_hazard (grow' x h.1)).add_concaveOn ?_
        exact (concaveOn_id convex_univ).add (concaveOn_const _ convex_univ)
    exact ⟨hs.concaveOn, fun _ => hs⟩
  | running x =>
    have e := range x ⊤ h.1 (WithTop.coe_lt_top x)
    refine ⟨concave_scaled hn e ((concave_hazard (grow x h.1)).add
      (concave_mass (gap_pos hb (hl.trans h.1) (WithTop.coe_lt_top x)))), fun hs => ?_⟩
    exact strictConcave_scaled hn e ((strictConcave_hazard (grow' x hs)).add_concaveOn
      (concave_mass (gap_pos hb (hl.trans h.1) (WithTop.coe_lt_top x))))
  | failedBy x =>
    have hlx : (l : WithTop ℝ) < x := WithTop.coe_lt_coe.mpr h.1
    have e := range l x le_rfl hlx
    have hs := strictConcave_scaled hn e ((concave_hazard (grow l le_rfl)).add_strictConcaveOn
      (strictConcave_mass (grow' x h.1)))
    exact ⟨hs.concaveOn, fun _ => hs⟩
  | failedBetween a b =>
    have hab : (a : WithTop ℝ) < b := WithTop.coe_lt_coe.mpr h.2.1
    have e := range a b h.1 hab
    have hs := strictConcave_scaled hn e ((concave_hazard (grow a h.1)).add_strictConcaveOn
      (strictConcave_mass (sub_pos.mpr (rpow_lt_rpow (hl.trans h.1) h.2.1 hb))))
    exact ⟨hs.concaveOn, fun _ => hs⟩

end Surpyval

#print axioms Surpyval.row_log_rate
