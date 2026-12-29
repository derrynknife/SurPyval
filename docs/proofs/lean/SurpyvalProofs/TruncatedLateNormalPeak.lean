import SurpyvalProofs.TruncatedLateNormalRidge

/-!
# Theorem 8a of the truncated data: the Normal and the LogNormal with late entry

Theorem 8a of `docs/proofs/truncated.rst`. Every row is a failure at a known age, one at least, or a unit still running, and no window has an end. The rows are those of `NormalRegression.lean` (`LineRow`, and `Row.onLog` for the ages of a LogNormal). `(μ, σ)` is *flat* where the log-likelihood has the slope 0 in both.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLateNormalPeak

open TruncatedLateNormalRidge

/-- A failure at a known place or a unit still running, first watched at `l` (`⊥`: all along), in a window without an end. -/
def LateRow (row : LineRow) : Prop := row.Legal ∧ row.r = ⊤ ∧ ((∃ y, row.seen = .at y) ∨ ∃ a, row.seen = .within a ⊤)

/-- It failed at a known place. -/
def FailedRow (row : LineRow) : Prop := ∃ y, row.seen = .at y

/-- The start, as a number or none. -/
noncomputable def lo (l : EReal) : Option ℝ := if l = ⊥ then none else some l.toReal

@[simp] lemma lo_bot : lo ⊥ = none := by simp [lo]
@[simp] lemma lo_coe (x : ℝ) : lo x = some x := by simp [lo]

/-- The row as a `Life`. One of which nothing is known has the length 0. -/
noncomputable def life (row : LineRow) : Life :=
  match row.seen with
  | .at y => ⟨row.n, row.n, y, lo row.l⟩
  | .within a _ => if a = ⊥ then ⟨row.n, 0, 0, some 0⟩ else ⟨row.n, 0, a.toReal, lo row.l⟩

lemma life_legal {row : LineRow} (h : LateRow row) : (life row).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨hn, h⟩, hr, hs⟩ := h
  have hr : r = ⊤ := hr
  subst hr
  rcases hs with ⟨y, hs⟩ | ⟨a, hs⟩
  · have hs : seen = .at y := hs
    subst hs
    refine ⟨hn, .inl ⟨rfl, fun u hu => ?_⟩⟩
    have hl : l < y := h.1
    induction l using EReal.rec with
    | bot => exact absurd hu (by simp [life])
    | top => exact absurd hl (not_lt.2 le_top)
    | coe x => have : u = x := by simpa [life, eq_comm] using hu
               rw [this]; exact EReal.coe_lt_coe_iff.1 hl
  · have hs : seen = .within a ⊤ := hs
    subst hs
    have ha : l ≤ a := h.1
    have ht : a < ⊤ := h.2.1
    induction a using EReal.rec with
    | bot => simp only [life, if_true]; exact ⟨hn, .inr ⟨rfl, fun u hu => by simp at hu; exact hu.symm.le⟩⟩
    | top => exact absurd ht (lt_irrefl _)
    | coe a =>
      simp only [life, EReal.coe_ne_bot, if_false, EReal.toReal_coe]
      refine ⟨hn, .inr ⟨rfl, fun u hu => ?_⟩⟩
      induction l using EReal.rec with
      | bot => simp at hu
      | top => exact absurd ha (not_le.2 ht)
      | coe x => have : u = x := by simpa [eq_comm] using hu
                 rw [this]; exact EReal.coe_le_coe_iff.1 ha

lemma life_failed {row : LineRow} (h : LateRow row) (hf : FailedRow row) : (life row).f ≠ 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨y, hs⟩ := hf
  have hs : seen = .at y := hs
  subst hs
  exact (show 0 < n from h.1.1).ne'

lemma log_after (m : ℝ) {s : ℝ} (x : ℝ) : log (normalChance m s x ⊤) = -cumN (1 / s * x + -m / s) - log allArea := by
  have e : (x - m) / s = 1 / s * x + -m / s := by ring
  unfold normalChance
  simp only [std_top, areaE_top, std_coe, areaE_coe]
  rw [e]
  show log (tailN _ / allArea) = _
  rw [log_div (tailN_pos _).ne' allArea_pos.ne']; unfold cumN; ring

lemma log_after_bot (m s : ℝ) : log (normalChance m s ⊥ ⊤) = 0 := by unfold normalChance; simp [allArea_pos.ne']

/-- What a row adds to the log-likelihood is what its `Life` does. -/
lemma life_val {row : LineRow} (h : LateRow row) (m : ℝ) {s : ℝ} (hs : 0 < s) : row.logLik m s = (life row).val (1 / s) (-m / s) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨hn, h⟩, hr, hk⟩ := h
  have hr : r = ⊤ := hr
  subst hr
  have hA := allArea_pos
  rcases hk with ⟨y, hk⟩ | ⟨a, hk⟩
  · have hk : seen = .at y := hk
    subst hk
    have hl : l < y := h.1
    have ed : log (normalDens m s y) = log (1 / s) + log (hazN (1 / s * y + -m / s)) - cumN (1 / s * y + -m / s) - log allArea := by
      have e : (y - m) / s = 1 / s * y + -m / s := by ring
      unfold normalDens hazN cumN
      rw [e]
      set z := 1 / s * y + -m / s
      rw [log_div (bell_pos z).ne' (mul_pos hs hA).ne', log_mul hs.ne' hA.ne', log_div (bell_pos z).ne' (tailN_pos z).ne', one_div, log_inv]; ring
    simp only [LineRow.logLik, life, Life.val]
    rw [ed]
    induction l using EReal.rec with
    | bot => rw [log_after_bot]; simp only [lo_bot, lo_coe, Option.elim]; ring
    | top => exact absurd hl (not_lt.2 le_top)
    | coe x => rw [log_after]; simp only [lo_bot, lo_coe, Option.elim]; ring
  · have hk : seen = .within a ⊤ := hk
    subst hk
    have ha : l ≤ a := h.1
    have ht : a < ⊤ := h.2.1
    simp only [LineRow.logLik]
    induction a using EReal.rec with
    | bot =>
      have : l = ⊥ := le_bot_iff.1 ha
      subst this
      simp only [life, if_true, Life.val, Option.elim]; ring
    | top => exact absurd ht (lt_irrefl _)
    | coe a =>
      simp only [life, EReal.coe_ne_bot, if_false, EReal.toReal_coe, Life.val]
      rw [log_after]
      induction l using EReal.rec with
      | bot => rw [log_after_bot]; simp only [lo_bot, lo_coe, Option.elim]; ring
      | top => exact absurd ha (not_le.2 ht)
      | coe x => rw [log_after]; simp only [lo_bot, lo_coe, Option.elim]; ring

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of a Normal with the mean `m` and the spread `s`. -/
noncomputable def lateLik (D : ι → LineRow) (m s : ℝ) : ℝ := ∑ i, (D i).logLik m s

/-- `f` has the slope 0 at `(m, s)`. -/
def FlatPlace (f : ℝ → ℝ → ℝ) (m s : ℝ) : Prop := HasFDerivAt (fun p : ℝ × ℝ => f p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (m, s)

variable {D : ι → LineRow}

lemma lateLik_eq (hD : ∀ i, LateRow (D i)) (m : ℝ) {s : ℝ} (hs : 0 < s) : lateLik D m s = lik (fun i => life (D i)) (1 / s) (-m / s) :=
  Finset.sum_congr rfl fun i _ => life_val (hD i) m hs

/-- A flat place has both slopes 0 on the line. -/
lemma flat_line (hD : ∀ i, LateRow (D i)) {m s : ℝ} (hs : 0 < s) (hf : FlatPlace (lateLik D) m s) :
    Sb (fun i => life (D i)) (1 / s) (-m / s) = 0 ∧ Sc (fun i => life (D i)) (1 / s) (-m / s) = 0 := by
  set b := 1 / s with hb
  set c := -m / s with hc
  have b0 : 0 < b := by positivity
  -- along any line in `(b, c)`
  have key : ∀ h k : ℝ, h * Sb (fun i => life (D i)) b c + k * Sc (fun i => life (D i)) b c = 0 := fun h k => by
    have d1 := lik_along (W := fun i => life (D i)) (b := b) (c := c) (h := h) (k := k) (t := 0) (by simpa using b0)
    have db : HasDerivAt (fun t => b + t * h) h 0 := (((hasDerivAt_id (0:ℝ)).mul_const h).const_add b).congr_deriv (by ring)
    have dc : HasDerivAt (fun t => c + t * k) k 0 := (((hasDerivAt_id (0:ℝ)).mul_const k).const_add c).congr_deriv (by ring)
    have n0 : b + 0 * h ≠ 0 := by simpa using b0.ne'
    have d2 : HasDerivAt (fun t => (-(c + t * k) / (b + t * h), 1 / (b + t * h))) ((-k * (b + 0 * h) - -(c + 0 * k) * h) / (b + 0 * h) ^ 2, (0 * (b + 0 * h) - 1 * h) / (b + 0 * h) ^ 2) 0 :=
      (dc.neg.div db n0).prodMk ((hasDerivAt_const (0:ℝ) (1:ℝ)).div db n0)
    have e0 : (-(c + 0 * k) / (b + 0 * h), 1 / (b + 0 * h)) = (m, s) := by
      have := hs.ne'
      simp only [zero_mul, add_zero, Prod.mk.injEq, hb, hc]
      constructor <;> field_simp
    have hf' : HasFDerivAt (fun p : ℝ × ℝ => lateLik D p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (-(c + 0 * k) / (b + 0 * h), 1 / (b + 0 * h)) := by rw [e0]; exact hf
    have d3 := hf'.comp_hasDerivAt (0:ℝ) d2
    have d4 : HasDerivAt (fun t => lik (fun i => life (D i)) (b + t * h) (c + t * k)) 0 0 := by
      refine d3.congr_of_eventuallyEq ?_
      have : ∀ᶠ t in 𝓝 (0:ℝ), 0 < b + t * h := db.continuousAt.eventually (lt_mem_nhds (by simpa using b0))
      filter_upwards [this] with t ht
      have p : 0 < 1 / (b + t * h) := by positivity
      simp only [Function.comp]
      rw [lateLik_eq hD _ p, one_div_one_div]
      congr 1; field_simp
    have := d1.unique d4
    simpa using this
  have h1 := key 1 0
  have h2 := key 0 1
  simp only [one_mul, zero_mul, add_zero, zero_add] at h1 h2
  exact ⟨h1, h2⟩

/-- **Theorem 8a** of truncated.rst, for the Normal: a place with the slope 0 is higher than every other. -/
theorem late_normal_flat_is_best (hD : ∀ i, LateRow (D i)) (hf : ∃ i, FailedRow (D i)) {m s : ℝ} (hs : 0 < s) (h : FlatPlace (lateLik D) m s) {m' s' : ℝ} (hs' : 0 < s') (hne : (m', s') ≠ (m, s)) :
    lateLik D m' s' < lateLik D m s := by
  obtain ⟨h1, h2⟩ := flat_line hD hs h
  obtain ⟨i, hi⟩ := hf
  rw [lateLik_eq hD m hs, lateLik_eq hD m' hs']
  refine late_normal_ridge_best (fun i => life_legal (hD i)) ⟨i, life_failed (hD i) hi⟩ (by positivity) h1 h2 (by positivity) fun e => hne ?_
  obtain ⟨e1, e2⟩ := Prod.mk.inj e
  have es : s' = s := by simpa using e1
  subst es
  have := hs'.ne'
  have : m' = m := by field_simp at e2; linarith
  rw [this]

/-- **Theorem 8a** of truncated.rst, for the Normal: there is one place with the slope 0 at most. -/
theorem late_normal_one_flat (hD : ∀ i, LateRow (D i)) (hf : ∃ i, FailedRow (D i)) {m s m' s' : ℝ} (hs : 0 < s) (hs' : 0 < s') (h : FlatPlace (lateLik D) m s) (h' : FlatPlace (lateLik D) m' s') : m' = m ∧ s' = s := by
  by_contra hne
  have hne : (m', s') ≠ (m, s) := fun e => hne (Prod.mk.inj e)
  exact lt_asymm (late_normal_flat_is_best hD hf hs h hs' hne) (late_normal_flat_is_best hD hf hs' h' hs hne.symm)

/-! ## The LogNormal -/

/-- The log-likelihood of a LogNormal whose log has the mean `m` and the spread `s`: that of the logs of the ages, less the logs of the ages of the failures. -/
noncomputable def lateLogLik (D : ι → Row) (m s : ℝ) : ℝ := ∑ i, ((D i).onLog.logLik m s - (D i).logAge)

lemma lateLogLik_eq (D : ι → Row) (m s : ℝ) : lateLogLik D m s = lateLik (fun i => (D i).onLog) m s - ∑ i, (D i).logAge := Finset.sum_sub_distrib ..

/-- A failure or a unit still running, in a window without an end. -/
lemma late_onLog {row : Row} (h : row.Legal) (hf : row.Followed) : LateRow row.onLog ∧ (0 < row.failed → FailedRow row.onLog) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hr, x, hx⟩ := hf
  have hr : r = ⊤ := hr
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have hl : 0 ≤ l := hl
  rcases hx with hx | hx
  · have hx : seen = .failedAt x := hx
    subst hx
    have hlt : l < x := h.1
    have hx0 : 0 < x := lt_of_le_of_lt hl hlt
    refine ⟨⟨⟨hn, ?_, le_top⟩, rfl, .inl ⟨log x, rfl⟩⟩, fun _ => ⟨log x, rfl⟩⟩
    have := logEnd_lt hl hlt
    show logEnd l < ((log x : ℝ) : EReal)
    rwa [show logEnd x = ((log x : ℝ) : EReal) from if_neg (not_le.2 hx0)] at this
  · have hx : seen = .running x := hx
    subst hx
    have hle : l ≤ x := h.1
    refine ⟨⟨⟨hn, ?_, ?_, le_rfl⟩, rfl, .inr ⟨logEnd x, rfl⟩⟩, fun h0 => absurd h0 (lt_irrefl _)⟩
    · show logEnd l ≤ logEnd x
      rcases hle.eq_or_lt with e | e
      · rw [e]
      · exact (logEnd_lt hl e).le
    · show logEnd x < ⊤
      unfold logEnd; split_ifs
      · exact bot_lt_top
      · exact EReal.coe_lt_top _

/-- **Theorem 8a** of truncated.rst, for the LogNormal: a place with the slope 0 is higher than every other. -/
theorem late_lognormal_flat_is_best {D : ι → Row} (hD : ∀ i, (D i).Legal) (hF : ∀ i, (D i).Followed) (hf : ∃ i, 0 < (D i).failed) {m s : ℝ} (hs : 0 < s) (h : FlatPlace (lateLogLik D) m s) {m' s' : ℝ} (hs' : 0 < s') (hne : (m', s') ≠ (m, s)) :
    lateLogLik D m' s' < lateLogLik D m s := by
  obtain ⟨i, hi⟩ := hf
  have h' : FlatPlace (lateLik fun i => (D i).onLog) m s := by
    have := HasFDerivAt.add_const (∑ i, (D i).logAge) h
    refine this.congr_of_eventuallyEq (Eventually.of_forall fun p => ?_)
    show lateLik _ p.1 p.2 = lateLogLik D p.1 p.2 + _
    rw [lateLogLik_eq]; ring
  have := late_normal_flat_is_best (fun i => (late_onLog (hD i) (hF i)).1) ⟨i, (late_onLog (hD i) (hF i)).2 hi⟩ hs h' hs' hne
  rw [lateLogLik_eq, lateLogLik_eq]; linarith

/-- **Theorem 8a** of truncated.rst, for the LogNormal: there is one place with the slope 0 at most. -/
theorem late_lognormal_one_flat {D : ι → Row} (hD : ∀ i, (D i).Legal) (hF : ∀ i, (D i).Followed) (hf : ∃ i, 0 < (D i).failed) {m s m' s' : ℝ} (hs : 0 < s) (hs' : 0 < s') (h : FlatPlace (lateLogLik D) m s) (h' : FlatPlace (lateLogLik D) m' s') : m' = m ∧ s' = s := by
  by_contra hne
  have hne : (m', s') ≠ (m, s) := fun e => hne (Prod.mk.inj e)
  exact lt_asymm (late_lognormal_flat_is_best hD hF hf hs h hs' hne) (late_lognormal_flat_is_best hD hF hf hs' h' hs hne.symm)

end Surpyval.TruncatedLateNormalPeak

#print axioms Surpyval.TruncatedLateNormalPeak.late_normal_flat_is_best
#print axioms Surpyval.TruncatedLateNormalPeak.late_normal_one_flat
#print axioms Surpyval.TruncatedLateNormalPeak.late_lognormal_flat_is_best
#print axioms Surpyval.TruncatedLateNormalPeak.late_lognormal_one_flat
