import SurpyvalProofs.Stretch
import SurpyvalProofs.Separation

/-!
# The middle rule: one row in a window that ends

Theorem 3 of `docs/proofs/ph_one_curve.rst`. At a held shape a row is concave in the log of its rate
exactly if the middle of its range is not before the middle of its window, on the scale `x ^ beta`
(`concave_iff_middleRule`). If it says something it is then strictly concave (`strict_of_middleRule`).
A row in a window without an end is always concave (`LogRate.lean`), and `MiddleRule` asks nothing of it.
-/

open Real Set Filter Topology

namespace Surpyval

/-- Where what is known starts. A failure at a known age starts and ends there. -/
def Row.start (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy _ => row.l
  | .failedBetween a _ => a

/-- Where it ends. A unit still running fails by the end of its window. -/
def Row.stop (row : Row) : WithTop ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running _ => row.r
  | .failedBy x => x
  | .failedBetween _ b => b

/-- **The middle rule** at the shape `beta`, for a row in a window that ends: the middle of what is
known, on the scale `x ^ beta`, is not before the middle of the window. (Twice the middles are
compared.) -/
def Row.MiddleRule (row : Row) (beta : ℝ) : Prop :=
  ∀ q r : ℝ, row.stop = q → row.r = r →
    row.l ^ beta + r ^ beta ≤ row.start ^ beta + q ^ beta

/-! ## The two kinds of rows -/

/-- a range of the length `B` that starts `A` after its window, which has the length `C` -/
noncomputable def rangeIn (A B C s : ℝ) : ℝ :=
  -(A * exp s) + logMass (B : ℝ) (exp s) - logMass (C : ℝ) (exp s)

/-- a failure at a known age, `A` after the start of its window -/
noncomputable def exactIn (A C K s : ℝ) : ℝ := s + K - A * exp s - logMass (C : ℝ) (exp s)

lemma hasDeriv_rangeIn {A B C : ℝ} (hB : 0 < B) (hC : 0 < C) (s : ℝ) :
    HasDerivAt (rangeIn A B C)
      ((C - B - 2 * A) / 2 * exp s + cothPart (B * exp s) - cothPart (C * exp s)) s ∧
    HasDerivAt (fun s => (C - B - 2 * A) / 2 * exp s + cothPart (B * exp s) - cothPart (C * exp s))
      ((C - B - 2 * A) / 2 * exp s + hump (B * exp s) - hump (C * exp s)) s := by
  have hB' := hasDeriv_massLog hB s
  have hC' := hasDeriv_massLog hC s
  have hA : HasDerivAt (fun s => -(A * exp s)) (-(A * exp s)) s := ((hasDerivAt_exp s).const_mul A).neg
  constructor
  · refine ((hA.add hB'.1).sub hC'.1).congr_deriv ?_
    unfold massLogSlope; ring
  · have h := (hA.add hB'.2).sub hC'.2
    refine (h.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv (by ring)
    simp only [Pi.add_apply, Pi.sub_apply, massLogSlope]; ring

lemma hasDeriv_exactIn {A C K : ℝ} (hC : 0 < C) (s : ℝ) :
    HasDerivAt (exactIn A C K) ((C - 2 * A) / 2 * exp s + 1 - cothPart (C * exp s)) s ∧
    HasDerivAt (fun s => (C - 2 * A) / 2 * exp s + 1 - cothPart (C * exp s))
      ((C - 2 * A) / 2 * exp s - hump (C * exp s)) s := by
  have hC' := hasDeriv_massLog hC s
  have hA : HasDerivAt (fun s => A * exp s) (A * exp s) s := (hasDerivAt_exp s).const_mul A
  constructor
  · refine ((((hasDerivAt_id s).add_const K).sub hA).sub hC'.1).congr_deriv ?_
    unfold massLogSlope; ring
  · have h := (((hasDerivAt_const s (1:ℝ)).sub hA).sub hC'.2)
    refine (h.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv (by ring)
    simp only [Pi.sub_apply, massLogSlope]; ring

lemma hump_mono_le {B C s : ℝ} (hB : 0 < B) (h : B < C) : hump (B * exp s) < hump (C * exp s) :=
  hump_lt (mul_pos hB (exp_pos s)) (by have := exp_pos s; gcongr)

lemma strictConcave_rangeIn {A B C : ℝ} (hB : 0 < B) (hBC : B < C) (h : C ≤ 2 * A + B) :
    StrictConcaveOn ℝ univ (rangeIn A B C) := by
  refine strictConcave_of_derivs convex_univ fun s _ =>
    ⟨(hasDeriv_rangeIn hB (hB.trans hBC) s).1, (hasDeriv_rangeIn hB (hB.trans hBC) s).2, ?_⟩
  have h1 := hump_mono_le (s := s) hB hBC
  have h2 := mul_nonneg (show 0 ≤ (2 * A + B - C) / 2 by linarith) (exp_pos s).le
  linarith

lemma strictConcave_exactIn {A C K : ℝ} (hC : 0 < C) (h : C ≤ 2 * A) :
    StrictConcaveOn ℝ univ (exactIn A C K) := by
  refine strictConcave_of_derivs convex_univ fun s _ =>
    ⟨(hasDeriv_exactIn hC s).1, (hasDeriv_exactIn (K := K) hC s).2, ?_⟩
  have h1 := hump_pos (mul_pos hC (exp_pos s))
  have h2 := mul_nonneg (show 0 ≤ (2 * A - C) / 2 by linarith) (exp_pos s).le
  linarith

/-- Under the rule it does not rise with the rate. -/
lemma antitone_rangeIn {A B C : ℝ} (hB : 0 < B) (hBC : B < C) (h : C ≤ 2 * A + B) :
    Antitone (rangeIn A B C) := by
  have d := fun s => (hasDeriv_rangeIn (A := A) hB (hB.trans hBC) s).1
  refine antitone_of_deriv_nonpos (fun s => (d s).differentiableAt) fun s => ?_
  rw [(d s).deriv]
  have h1 := cothPart_lt (mul_pos hB (exp_pos s))
    (show B * exp s < C * exp s by have := exp_pos s; gcongr)
  have h2 := mul_nonneg (show 0 ≤ (2 * A + B - C) / 2 by linarith) (exp_pos s).le
  linarith

lemma antitone_exactIn {A C K : ℝ} (hC : 0 < C) (h : C ≤ 2 * A) : Antitone (exactIn A C K) := by
  have d := fun s => (hasDeriv_exactIn (A := A) (K := K) hC s).1
  refine antitone_of_deriv_nonpos (fun s => (d s).differentiableAt) fun s => ?_
  rw [(d s).deriv]
  have h1 := one_lt_cothPart (mul_pos hC (exp_pos s))
  have h2 := mul_nonneg (show 0 ≤ (2 * A - C) / 2 by linarith) (exp_pos s).le
  linarith

/-- The second derivative of a concave function is at most 0. -/
lemma second_nonpos {f f' : ℝ → ℝ} {f'' s : ℝ} (hf : ConcaveOn ℝ univ f)
    (h1 : ∀ t, HasDerivAt f (f' t) t) (h2 : HasDerivAt f' f'' s) : f'' ≤ 0 := by
  refine h2.nonpos_of_antitone fun x y hxy => ?_
  rcases hxy.eq_or_lt with rfl | hxy
  · exact le_rfl
  · exact (hf.le_slope_of_hasDerivAt (mem_univ x) (mem_univ y) hxy (h1 y)).trans
      (hf.slope_le_of_hasDerivAt (mem_univ x) (mem_univ y) hxy (h1 x))

/-- A rate so small that the first order decides. -/
lemma exists_small {D C : ℝ} (hD : 0 < D) (hC : 0 < C) :
    ∃ s, C * exp s ≤ 1 ∧ (C * exp s) ^ 2 < D * exp s := by
  have hm : 0 < min (1 / C) (D / (2 * C ^ 2)) := by positivity
  refine ⟨log (min (1 / C) (D / (2 * C ^ 2))), ?_, ?_⟩
  · rw [exp_log hm]
    calc C * min (1 / C) (D / (2 * C ^ 2)) ≤ C * (1 / C) := by gcongr; exact min_le_left _ _
      _ = 1 := by field_simp
  · rw [exp_log hm]
    set t := min (1 / C) (D / (2 * C ^ 2)) with ht
    have h1 : t ≤ D / (2 * C ^ 2) := min_le_right _ _
    rw [le_div_iff₀ (by positivity)] at h1
    nlinarith

lemma not_concave_rangeIn {A B C : ℝ} (hB : 0 < B) (hBC : B < C) (h : 2 * A + B < C) :
    ¬ConcaveOn ℝ univ (rangeIn A B C) := by
  intro hc
  have hC := hB.trans hBC
  obtain ⟨s, h1, h2⟩ := exists_small (D := (C - B - 2 * A) / 2) (by linarith) hC
  have h3 := second_nonpos hc (fun t => (hasDeriv_rangeIn hB hC t).1) (hasDeriv_rangeIn hB hC s).2
  have h4 := hump_pos (mul_pos hB (exp_pos s))
  have h5 := hump_le_sq (mul_pos hC (exp_pos s)) h1
  linarith

lemma not_concave_exactIn {A C K : ℝ} (hC : 0 < C) (h : 2 * A < C) :
    ¬ConcaveOn ℝ univ (exactIn A C K) := by
  intro hc
  obtain ⟨s, h1, h2⟩ := exists_small (D := (C - 2 * A) / 2) (by linarith) hC
  have h3 := second_nonpos hc (fun t => (hasDeriv_exactIn hC t).1) (hasDeriv_exactIn (K := K) hC s).2
  have h5 := hump_le_sq (mul_pos hC (exp_pos s)) h1
  linarith

/-! ## The row -/

/-- The three kinds of rows in a window that ends: one that says nothing, a range, and a failure at a
known age. -/
lemma row_kinds {row : Row} (h : row.Legal) {r : ℝ} (hr : row.r = r) {beta : ℝ} (hb : 0 < beta) :
    (¬row.Says ∧ row.MiddleRule beta ∧ ∀ s, row.inLogRate beta s = 0) ∨
    (∃ A B C, 0 ≤ A ∧ 0 < B ∧ B < C ∧ (row.StartsInside ↔ 0 < A) ∧
      (row.MiddleRule beta ↔ C ≤ 2 * A + B) ∧ row.Says ∧
      ∀ s, row.inLogRate beta s = row.n * rangeIn A B C s) ∨
    (∃ A C K, 0 < A ∧ 0 < C ∧ row.StartsInside ∧ (row.MiddleRule beta ↔ C ≤ 2 * A) ∧ row.Says ∧
      ∀ s, row.inLogRate beta s = row.n * exactIn A C K s) := by
  obtain ⟨seen, l, r', n⟩ := row
  simp only at hr
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have lt : ∀ a b : ℝ, 0 ≤ a → a < b → a ^ beta < b ^ beta := fun a b ha hab => rpow_lt_rpow ha hab hb
  have le : ∀ a b : ℝ, 0 ≤ a → a ≤ b → a ^ beta ≤ b ^ beta := fun a b ha hab =>
    rpow_le_rpow ha hab hb.le
  -- a range from `a` to `q`
  have range : ∀ a q : ℝ, l ≤ a → a < q → q ≤ r → ∀ s : ℝ,
      n * (log (between (scaleAt beta (exp s)) beta a q) -
        log (between (scaleAt beta (exp s)) beta l (r : ℝ))) =
      n * rangeIn (a ^ beta - l ^ beta) (q ^ beta - a ^ beta) (r ^ beta - l ^ beta) s := by
    intro a q hla haq hqr s
    rw [log_between_scaleAt hb (exp_pos s) (hl.trans hla) (WithTop.coe_lt_coe.mpr haq),
      log_between_scaleAt hb (exp_pos s) hl
        (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt hla (haq.trans_le hqr)))]
    simp only [gap, rangeIn]; ring
  have kinds : ∀ (seen : Seen) (a q : ℝ), l ≤ a → a < q → q ≤ r →
      (Row.StartsInside ⟨seen, l, (r : ℝ), n⟩ ↔ l < a) →
      (Row.Says ⟨seen, l, (r : ℝ), n⟩ ↔ l < a ∨ q < r) →
      Row.start ⟨seen, l, (r : ℝ), n⟩ = a → Row.stop ⟨seen, l, (r : ℝ), n⟩ = (q : ℝ) →
      (∀ s, Row.inLogRate ⟨seen, l, (r : ℝ), n⟩ beta s =
        n * (log (between (scaleAt beta (exp s)) beta a q) -
          log (between (scaleAt beta (exp s)) beta l (r : ℝ)))) →
      (¬Row.Says ⟨seen, l, (r : ℝ), n⟩ ∧ Row.MiddleRule ⟨seen, l, (r : ℝ), n⟩ beta ∧
        ∀ s, Row.inLogRate ⟨seen, l, (r : ℝ), n⟩ beta s = 0) ∨
      ∃ A B C, 0 ≤ A ∧ 0 < B ∧ B < C ∧ (Row.StartsInside ⟨seen, l, (r : ℝ), n⟩ ↔ 0 < A) ∧
        (Row.MiddleRule ⟨seen, l, (r : ℝ), n⟩ beta ↔ C ≤ 2 * A + B) ∧
        Row.Says ⟨seen, l, (r : ℝ), n⟩ ∧
        ∀ s, Row.inLogRate ⟨seen, l, (r : ℝ), n⟩ beta s = n * rangeIn A B C s := by
    intro seen a q hla haq hqr hS hsays hstart hstop hval
    have rule : Row.MiddleRule ⟨seen, l, (r : ℝ), n⟩ beta ↔
        l ^ beta + r ^ beta ≤ a ^ beta + q ^ beta := by
      constructor
      · intro h
        have := h q r hstop rfl
        rwa [hstart] at this
      · intro h q' r' hq' hr'
        rw [hstop] at hq'
        obtain rfl := WithTop.coe_injective hq'
        obtain rfl : r = r' := WithTop.coe_injective hr'
        rw [hstart]; exact h
    by_cases hs : Row.Says ⟨seen, l, (r : ℝ), n⟩
    · right
      refine ⟨a ^ beta - l ^ beta, q ^ beta - a ^ beta, r ^ beta - l ^ beta,
        sub_nonneg.mpr (le l a hl hla), sub_pos.mpr (lt a q (hl.trans hla) haq), ?_, ?_, ?_, hs,
        fun s => (hval s).trans (range a q hla haq hqr s)⟩
      · have h1 := le l a hl hla
        have h2 := le q r ((hl.trans hla).trans haq.le) hqr
        rcases hsays.mp hs with h3 | h3
        · linarith [lt l a hl h3]
        · linarith [lt q r ((hl.trans hla).trans haq.le) h3]
      · rw [hS, sub_pos, rpow_lt_rpow_iff hl (hl.trans hla) hb]
      · rw [rule]; constructor <;> intro h <;> linarith
    · left
      rw [hsays] at hs
      push Not at hs
      have e1 : a = l := le_antisymm hs.1 hla
      have e2 : q = r := le_antisymm hqr hs.2
      refine ⟨by rw [hsays]; push Not; exact hs, by rw [rule, e1, e2], fun s => ?_⟩
      rw [hval, e1, e2, sub_self, mul_zero]
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    have hxr : x ≤ r := WithTop.coe_le_coe.mp h.2
    right; right
    refine ⟨x ^ beta - l ^ beta, r ^ beta - l ^ beta, log (beta * x ^ beta / x),
      sub_pos.mpr (lt l x hl h.1), sub_pos.mpr (lt l r hl (h.1.trans_le hxr)), h.1, ?_, trivial,
      fun s => ?_⟩
    · constructor
      · intro h; have := h x r rfl rfl; simp only [Row.start] at this; linarith
      · intro h q' r' hq' hr'
        obtain rfl : x = q' := WithTop.coe_injective hq'
        obtain rfl : r = r' := WithTop.coe_injective hr'
        simp only [Row.start]; linarith
    · simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance]
      rw [log_dens_scaleAt hb (exp_pos s) hx, log_exp, log_between_scaleAt hb (exp_pos s) hl
        (WithTop.coe_lt_coe.mpr (h.1.trans_le hxr))]
      simp only [gap, exactIn]; ring
  | running x =>
    have hxr : x < r := WithTop.coe_lt_coe.mp h.2
    refine (kinds (.running x) x r h.1 hxr le_rfl Iff.rfl ?_ rfl rfl fun s => rfl).imp_right Or.inl
    simp [Row.Says]
  | failedBy x =>
    have hxr : x ≤ r := WithTop.coe_le_coe.mp h.2
    refine (kinds (.failedBy x) l x le_rfl h.1 hxr ?_ ?_ rfl rfl fun s => rfl).imp_right Or.inl
    · simp [Row.StartsInside]
    · simp [Row.Says, WithTop.coe_lt_coe]
  | failedBetween a b =>
    have hbr : b ≤ r := WithTop.coe_le_coe.mp h.2.2
    refine (kinds (.failedBetween a b) a b h.1 h.2.1 hbr Iff.rfl ?_ rfl rfl
      fun s => rfl).imp_right Or.inl
    simp [Row.Says, WithTop.coe_lt_coe]

/-- A row in a window without an end always has the rule: it asks nothing of it. -/
lemma middleRule_of_top {row : Row} (hr : row.r = ⊤) (beta : ℝ) : row.MiddleRule beta := by
  intro q r _ h; rw [hr] at h; exact absurd h WithTop.top_ne_coe

/-- **Theorem 3.** A legal row that has the middle rule and says something is strictly concave in the
log of its rate. -/
theorem strict_of_middleRule {row : Row} (h : row.Legal) {beta : ℝ} (hb : 0 < beta)
    (hm : row.MiddleRule beta) (hs : row.Says) : StrictConcaveOn ℝ univ (row.inLogRate beta) := by
  have hn : 0 < row.n := h.1
  by_cases hr : row.r = ⊤
  · exact (row_log_rate h hr hb).2 hs
  obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp hr
  rcases row_kinds h hr.symm hb with ⟨h1, -⟩ | ⟨A, B, C, -, hB, hBC, -, h1, -, e⟩ |
    ⟨A, C, K, -, hC, -, h1, -, e⟩
  · exact absurd hs h1
  · exact strictConcave_scaled hn e (strictConcave_rangeIn hB hBC (h1.mp hm))
  · exact strictConcave_scaled hn e (strictConcave_exactIn hC (h1.mp hm))

/-- It is concave exactly if it has the rule. -/
theorem concave_iff_middleRule {row : Row} (h : row.Legal) {beta : ℝ} (hb : 0 < beta) :
    ConcaveOn ℝ univ (row.inLogRate beta) ↔ row.MiddleRule beta := by
  have hn : 0 < row.n := h.1
  by_cases hr : row.r = ⊤
  · exact ⟨fun _ => middleRule_of_top hr beta, fun _ => (row_log_rate h hr hb).1⟩
  obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp hr
  have back : ∀ f : ℝ → ℝ, (∀ s, row.inLogRate beta s = row.n * f s) →
      ConcaveOn ℝ univ (row.inLogRate beta) → ConcaveOn ℝ univ f := by
    intro f e hc
    refine concave_scaled (inv_pos.mpr hn) (fun s => ?_) hc
    rw [e, inv_mul_cancel_left₀ hn.ne']
  rcases row_kinds h hr.symm hb with ⟨-, h1, e⟩ | ⟨A, B, C, -, hB, hBC, -, h1, hs, e⟩ |
    ⟨A, C, K, -, hC, -, h1, hs, e⟩
  · refine ⟨fun _ => h1, fun _ => ?_⟩
    rw [show row.inLogRate beta = fun _ => 0 from funext e]
    exact concaveOn_const _ convex_univ
  · refine ⟨fun hc => ?_, fun hm => (strict_of_middleRule h hb hm hs).concaveOn⟩
    by_contra hcon
    rw [h1, not_le] at hcon
    exact not_concave_rangeIn hB hBC hcon (back _ e hc)
  · refine ⟨fun hc => ?_, fun hm => (strict_of_middleRule h hb hm hs).concaveOn⟩
    by_contra hcon
    rw [h1, not_le] at hcon
    exact not_concave_exactIn hC hcon (back _ e hc)

end Surpyval

#print axioms Surpyval.strict_of_middleRule
#print axioms Surpyval.concave_iff_middleRule
