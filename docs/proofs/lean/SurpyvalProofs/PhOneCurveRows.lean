import SurpyvalProofs.RegressionsConjugate
import SurpyvalProofs.Groups
import SurpyvalProofs.OneCurveBelow

/-!
# One curve for a Weibull regression: the rows

Of `docs/proofs/ph_one_curve.rst`: Lemma 1 (`lemma_one`), the second slope (1) of a row (`row_shape`, `row_bend`), Theorem 2 in one statement (`one_curve_without_ends`), and Theorem 4 (`same_covariates_strictConcave`, `same_covariates_best_iff`, `same_covariates_needed`).

The rows are `PHRow`, and `linLik rows b (u, g)` is the log-likelihood with the shape `b`, the log rate `u` and the coefficients `g` (`Covariates.lean`, `OneCurvePH.lean`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveRows

open Surpyval.RegressionsConjugate

variable {p : ℕ}

/-! ## Lemma 1 -/

/-- `G(w) = f(w) (w + f(w) - 1)`, `f(w) = w / (e^w - 1)`. -/
noncomputable def bigG (w : ℝ) : ℝ := share w * rest w

lemma share_coth {w : ℝ} (hw : 0 < w) : share w = cothPart w - w / 2 := by
  have h := rateSlope_eq hw one_pos
  rw [mul_one, mul_one] at h
  rw [← h, rateSlope, mul_one, share]

/-- The page's `G` is `w / 2` less `hump`. -/
lemma bigG_hump {w : ℝ} (hw : 0 < w) : bigG w = w / 2 - hump w := by
  have s0 := sinh_half_pos hw
  have c := cosh_sq (w / 2)
  rw [bigG, rest, share_coth hw, hump, cothPart, cschPart]
  field_simp
  linear_combination w * c

/-- **Lemma 1** of ph_one_curve.rst: `0 < G(w) < w / 2` and `G'(w) < 1/2` for `w > 0`. -/
theorem lemma_one {w : ℝ} (hw : 0 < w) : 0 < bigG w ∧ bigG w < w / 2 ∧ HasDerivAt bigG (share w * (1 - rest w * (rest w + share w) / w)) w ∧ share w * (1 - rest w * (rest w + share w) / w) < 1 / 2 := by
  have g0 : 0 < bigG w := mul_pos (share_pos hw) (rest_pos hw)
  have g1 : bigG w < w / 2 := by rw [bigG_hump hw]; linarith [hump_pos hw]
  have ds := share_slope hw
  have d : HasDerivAt bigG (share w * (1 - rest w * (rest w + share w) / w)) w := by
    have dr : HasDerivAt rest (1 + -(share w * rest w) / w) w := ((hasDerivAt_id w).add ds).sub_const 1
    refine (ds.mul dr).congr_deriv ?_; field_simp; ring
  refine ⟨g0, g1, d, ?_⟩
  -- `G = q² - f`, and `q² = f (f + w)` does not rise
  have e : ∀ v : ℝ, 0 < v → cschPart v = share v * (share v + v) := fun v hv => by
    have := bigG_hump hv
    rw [hump, bigG, rest, share_coth hv] at this
    rw [share_coth hv]; linarith
  have dq : HasDerivAt cschPart (-(share w * rest w) / w * (share w + w) + share w * (-(share w * rest w) / w + 1)) w := by
    refine (ds.mul (ds.add (hasDerivAt_id w))).congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hw] with v hv using e v hv
  have le : -(share w * rest w) / w * (share w + w) + share w * (-(share w * rest w) / w + 1) ≤ 0 := by
    have anti : AntitoneOn cschPart (Ioi 0) := fun x hx y _ hxy => by
      rcases hxy.eq_or_lt with rfl | h
      · exact le_rfl
      · exact (cschPart_lt hx h).le
    have := anti.derivWithin_nonpos (x := w)
    rwa [derivWithin_of_isOpen isOpen_Ioi (mem_Ioi.2 hw), dq.deriv] at this
  have : share w * (1 - rest w * (rest w + share w) / w) = (-(share w * rest w) / w * (share w + w) + share w * (-(share w * rest w) / w + 1)) + bigG w / w := by rw [bigG]; unfold rest; field_simp; ring
  rw [this]
  have : bigG w / w < 1 / 2 := by rw [div_lt_iff₀ hw]; linarith
  linarith

/-! ## The second slope of a row -/

/-- What a row adds in the log `s` of its rate, as on the page: `A`, `B` and `C` are its lengths on the scale `x ^ b`, without an end where the range or the window has none, `e` is 1 for an exact failure, and `middles` is (3) of the page for the one row. -/
lemma row_shape {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) : ∃ (e K : ℝ) (B C : WithTop ℝ), 0 < B ∧ 0 < C ∧ (e = 0 ∨ e = 1 ∧ B = ⊤ ∧ row.StartsInside) ∧ (row.r = ⊤ ↔ C = ⊤) ∧
    (∀ s, row.inLogRate b s = row.n * (e * (s + K) - (row.start ^ b - row.l ^ b) * exp s + logMass B (exp s) - logMass C (exp s))) ∧
    (C = ⊤ → row.middles b = -(row.n * (row.start ^ b - row.l ^ b)) ∧ (B ≠ ⊤ ↔ ((∃ x, row.seen = .failedBy x) ∨ ∃ a x, row.seen = .failedBetween a x))) ∧
    (∀ c : ℝ, C = c → (e = 1 ∧ row.middles b = row.n * (c / 2 - (row.start ^ b - row.l ^ b))) ∨
      ∃ β : ℝ, B = β ∧ β ≤ c ∧ row.middles b = row.n * (c / 2 - β / 2 - (row.start ^ b - row.l ^ b)) ∧ (row.Says → β < c)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have lt : ∀ a c : ℝ, 0 ≤ a → a < c → a ^ b < c ^ b := fun a c ha hac => rpow_lt_rpow ha hac hb
  have le : ∀ a c : ℝ, 0 ≤ a → a ≤ c → a ^ b ≤ c ^ b := fun a c ha hac => rpow_le_rpow ha hac hb.le
  have window : ∀ s : ℝ, (l : WithTop ℝ) < r → log (between (scaleAt b (exp s)) b l r) = -(l ^ b * exp s) + logMass (gap b l r) (exp s) := fun s hlr => log_between_scaleAt hb (exp_pos s) hl hlr
  -- a range from `a` to `q`
  have range : ∀ (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → q ≤ r → ∀ s : ℝ,
      n * (log (between (scaleAt b (exp s)) b a q) - log (between (scaleAt b (exp s)) b l r)) =
      n * (0 * (s + 0) - (a ^ b - l ^ b) * exp s + logMass (gap b a q) (exp s) - logMass (gap b l r) (exp s)) := fun a q hla haq hqr s => by
    rw [window s ((WithTop.coe_le_coe.2 hla).trans_lt (haq.trans_le hqr)), log_between_scaleAt hb (exp_pos s) (hl.trans hla) haq]; ring
  have gtop : ∀ a : ℝ, ∀ q : WithTop ℝ, q = ⊤ ↔ gap b a q = ⊤ := fun a q => by
    cases q with
    | top => simp [gap]
    | coe q => simp only [gap, WithTop.coe_ne_top]
  -- the last part, for a range
  have fin : ∀ (seen : Seen) (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → q ≤ r → Row.start ⟨seen, l, r, n⟩ = a → Row.stop ⟨seen, l, r, n⟩ = q → (Row.Says ⟨seen, l, r, n⟩ → l < a ∨ q < r) →
      ∀ c : ℝ, gap b l r = c → ∃ β : ℝ, gap b a q = β ∧ β ≤ c ∧ Row.middles ⟨seen, l, r, n⟩ b = n * (c / 2 - β / 2 - (Row.start ⟨seen, l, r, n⟩ ^ b - l ^ b)) ∧ (Row.Says ⟨seen, l, r, n⟩ → β < c) := fun seen a q hla haq hqr hstart hstop hsays c hc => by
    cases r with
    | top => simp [gap] at hc
    | coe r =>
      cases q with
      | top => exact absurd hqr (by simp)
      | coe q =>
        have hc' : r ^ b - l ^ b = c := WithTop.coe_injective hc
        have haq' := WithTop.coe_lt_coe.1 haq
        have hqr' := WithTop.coe_le_coe.1 hqr
        have a0 := hl.trans hla
        refine ⟨q ^ b - a ^ b, rfl, ?_, ?_, fun hs => ?_⟩
        · linarith [le l a hl hla, le q r (a0.trans haq'.le) hqr']
        · have : Row.middles ⟨seen, l, (r : ℝ), n⟩ b = n * ((r ^ b + l ^ b) / 2 - (q ^ b + Row.start ⟨seen, l, (r : ℝ), n⟩ ^ b) / 2) := by unfold Row.middles; rw [hstop]
          rw [this, hstart, ← hc']; ring
        · rcases hsays hs with h | h
          · linarith [lt l a hl h, le q r (a0.trans haq'.le) hqr']
          · linarith [le l a hl hla, lt q r (a0.trans haq'.le) (WithTop.coe_lt_coe.1 h)]
  have mtop : ∀ seen : Seen, r = ⊤ → Row.middles ⟨seen, l, r, n⟩ b = -(n * (Row.start ⟨seen, l, r, n⟩ ^ b - l ^ b)) := fun seen hr => by subst hr; rfl
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    have hlr : (l : WithTop ℝ) < r := (WithTop.coe_lt_coe.2 h.1).trans_le h.2
    refine ⟨1, log (b * x ^ b / x), ⊤, gap b l r, WithTop.coe_lt_top 0, gap_pos hb hl hlr, Or.inr ⟨rfl, rfl, h.1⟩, gtop l r, fun s => ?_, fun hC => ⟨mtop _ ((gtop l r).2 hC), by simp⟩, fun c hc => Or.inl ⟨rfl, ?_⟩⟩
    · simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance, Row.start]
      rw [window s hlr, log_dens_scaleAt hb (exp_pos s) hx, log_exp]; simp only [logMass]; ring
    · cases r with
      | top => simp [gap] at hc
      | coe r =>
        have hc' : r ^ b - l ^ b = c := WithTop.coe_injective hc
        show n * ((r ^ b + l ^ b) / 2 - (x ^ b + x ^ b) / 2) = n * (c / 2 - (x ^ b - l ^ b))
        rw [← hc']; ring
  | running x =>
    refine ⟨0, 0, gap b x r, gap b l r, gap_pos hb (hl.trans h.1) h.2, gap_pos hb hl ((WithTop.coe_le_coe.2 h.1).trans_lt h.2), Or.inl rfl, gtop l r, range x r h.1 h.2 le_rfl, fun hC => ⟨mtop _ ((gtop l r).2 hC), ?_⟩, fun c hc => Or.inr (fin (.running x) x r h.1 h.2 le_rfl rfl rfl Or.inl c hc)⟩
    rw [ne_eq, ← gtop, (gtop l r).2 hC]; simp
  | failedBy x =>
    have hlx : (l : WithTop ℝ) < x := WithTop.coe_lt_coe.2 h.1
    refine ⟨0, 0, gap b l x, gap b l r, gap_pos hb hl hlx, gap_pos hb hl (hlx.trans_le h.2), Or.inl rfl, gtop l r, range l x le_rfl hlx h.2, fun hC => ⟨mtop _ ((gtop l r).2 hC), ?_⟩, fun c hc => Or.inr (fin (.failedBy x) l x le_rfl hlx h.2 rfl rfl Or.inr c hc)⟩
    rw [ne_eq, ← gtop]; simp
  | failedBetween a x =>
    have hax : (a : WithTop ℝ) < x := WithTop.coe_lt_coe.2 h.2.1
    refine ⟨0, 0, gap b a x, gap b l r, gap_pos hb (hl.trans h.1) hax, gap_pos hb hl ((WithTop.coe_le_coe.2 h.1).trans_lt (hax.trans_le h.2.2)), Or.inl rfl, gtop l r, range a x h.1 hax h.2.2, fun hC => ⟨mtop _ ((gtop l r).2 hC), ?_⟩, fun c hc => Or.inr (fin (.failedBetween a x) a x h.1 hax h.2.2 rfl rfl id c hc)⟩
    rw [ne_eq, ← gtop]; simp

/-- The second slope of `logMass d (e^s)` in `s`: `-G(d e^s)`, and 0 for a stretch without an end. -/
noncomputable def massBend : WithTop ℝ → ℝ → ℝ
  | ⊤ => fun _ => 0
  | (d : ℝ) => fun s => hump (d * exp s) - d * exp s / 2

lemma massBend_eq {d : ℝ} (hd : 0 < d) (s : ℝ) : massBend d s = -bigG (d * exp s) := by rw [bigG_hump (mul_pos hd (exp_pos s))]; show hump _ - _ = _; ring

/-- **(1)** of ph_one_curve.rst and what Lemma 1 makes of it: the second slope of a row is at most `middles` times the rate, and below it for a row that says something in a window that ends, or is a unit found failed or a range in one that does not. For a row in a window that ends, an exact failure or a running unit it is that to the first order. -/
lemma row_bend {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) : ∃ g1 g2 : ℝ → ℝ, (∀ s, HasDerivAt (row.inLogRate b) (g1 s) s) ∧ (∀ s, HasDerivAt g1 (g2 s) s) ∧
    (∀ s, g2 s ≤ row.middles b * exp s) ∧ (row.Says → (row.r ≠ ⊤ ∨ (∃ x, row.seen = .failedBy x) ∨ ∃ a x, row.seen = .failedBetween a x) → ∀ s, g2 s < row.middles b * exp s) ∧
    ((row.r ≠ ⊤ ∨ (∃ x, row.seen = .failedAt x) ∨ ∃ x, row.seen = .running x) → ∃ D, 0 < D ∧ ∀ s, D * exp s ≤ 1 → row.middles b * exp s - row.n * (D * exp s) ^ 2 ≤ g2 s) := by
  obtain ⟨e, K, B, C, hB, hC, he, hr, hf, htop, hfin⟩ := row_shape h hb
  have hn : 0 < row.n := h.1
  set A := row.start ^ b - row.l ^ b with hA
  -- the slopes of a `logMass`
  have mass : ∀ d : WithTop ℝ, 0 < d → ∃ m1 : ℝ → ℝ, (∀ s, HasDerivAt (fun s => logMass d (exp s)) (m1 s) s) ∧ ∀ s, HasDerivAt m1 (massBend d s) s := fun d hd => by
    cases d with
    | top => exact ⟨fun _ => 0, fun s => hasDerivAt_const s 0, fun s => hasDerivAt_const s 0⟩
    | coe d => have hd := WithTop.coe_pos.1 hd; exact ⟨massLogSlope d, fun s => (hasDeriv_massLog hd s).1, fun s => (hasDeriv_massLog hd s).2⟩
  have mt : ∀ s, massBend ⊤ s = 0 := fun _ => rfl
  have mc : ∀ (d : ℝ) (s : ℝ), massBend d s = hump (d * exp s) - d * exp s / 2 := fun _ _ => rfl
  obtain ⟨mB, dB, dB'⟩ := mass B hB
  obtain ⟨mC, dC, dC'⟩ := mass C hC
  refine ⟨fun s => row.n * (e - A * exp s + mB s - mC s), fun s => row.n * (-(A * exp s) + massBend B s - massBend C s), fun s => ?_, fun s => ?_, ?_⟩
  · rw [show row.inLogRate b = fun s => _ from funext hf]
    refine (((((((hasDerivAt_id s).add_const K).const_mul e).sub ((hasDerivAt_exp s).const_mul A)).add (dB s)).sub (dC s)).const_mul row.n).congr_deriv ?_
    ring
  · refine ((((((hasDerivAt_const s e).sub ((hasDerivAt_exp s).const_mul A)).add (dB' s)).sub (dC' s))).const_mul row.n).congr_deriv ?_
    ring
  cases C with
  | top =>
    obtain ⟨hm, hk⟩ := htop rfl
    cases B with
    | top =>
      have hk' : ¬((∃ x, row.seen = .failedBy x) ∨ ∃ a x, row.seen = .failedBetween a x) := fun hc => hk.2 hc rfl
      refine ⟨fun s => le_of_eq (by rw [hm]; show row.n * (-(A * exp s) + 0 - 0) = _; ring), fun _ hc => absurd (hc.resolve_left (not_not.2 (hr.2 rfl))) hk', fun _ => ⟨1, one_pos, fun s _ => ?_⟩⟩
      have := mul_nonneg hn.le (sq_nonneg (1 * exp s)); rw [hm]; simp only [mt]; linarith
    | coe β =>
      have hβ := WithTop.coe_pos.1 hB
      have lt : ∀ s, row.n * (-(A * exp s) + (hump (β * exp s) - β * exp s / 2) - 0) < row.middles b * exp s := fun s => by
        have w := mul_pos hβ (exp_pos s)
        have g := (lemma_one w).1; rw [bigG_hump w] at g
        rw [hm]; nlinarith [mul_pos hn g]
      refine ⟨fun s => (lt s).le, fun _ _ s => lt s, fun hc => ?_⟩
      rcases hc with hc | hc | hc
      · exact absurd (hr.2 rfl) hc
      · obtain ⟨x, hx⟩ := hc; have := hk.1 WithTop.coe_ne_top; simp [hx] at this
      · obtain ⟨x, hx⟩ := hc; have := hk.1 WithTop.coe_ne_top; simp [hx] at this
  | coe c =>
    have hc := WithTop.coe_pos.1 hC
    rcases hfin c rfl with ⟨he1, hm⟩ | ⟨β, rfl, hle, hm, hs⟩
    · have hBt : B = ⊤ := by
        rcases he with h0 | h1
        · rw [h0] at he1; exact absurd he1 zero_ne_one
        · exact h1.2.1
      subst hBt
      have lt : ∀ s, row.n * (-(A * exp s) + 0 - (hump (c * exp s) - c * exp s / 2)) < row.middles b * exp s := fun s => by
        have := hump_pos (mul_pos hc (exp_pos s)); rw [hm]; nlinarith [mul_pos hn this]
      refine ⟨fun s => (lt s).le, fun _ _ s => lt s, fun _ => ⟨c, hc, fun s hs => ?_⟩⟩
      have := mul_le_mul_of_nonneg_left (hump_le_sq (mul_pos hc (exp_pos s)) hs) hn.le
      rw [hm]; simp only [mt, mc]; linarith
    · have hβ := WithTop.coe_pos.1 hB
      have mono : ∀ s, hump (β * exp s) ≤ hump (c * exp s) := fun s => by
        rcases hle.eq_or_lt with rfl | hlt
        · exact le_rfl
        · exact (hump_mono_le hβ hlt).le
      refine ⟨fun s => ?_, fun hsay _ s => ?_, fun _ => ⟨c, hc, fun s hs => ?_⟩⟩
      · have := mul_le_mul_of_nonneg_left (mono s) hn.le; rw [hm]; simp only [mc]; linarith
      · have := mul_lt_mul_of_pos_left (hump_mono_le (s := s) hβ (hs hsay)) hn; rw [hm]; simp only [mc]; linarith
      · have := mul_le_mul_of_nonneg_left (hump_le_sq (mul_pos hc (exp_pos s)) hs) hn.le
        have := mul_pos hn (hump_pos (mul_pos hβ (exp_pos s)))
        rw [hm]; simp only [mc]; linarith

/-! ## Theorem 2 in one statement -/

/-- **Theorem 2** of ph_one_curve.rst. No window ends. (a) At each shape the log-likelihood is strictly concave in the log rate and the coefficients. (b) It has a highest point there exactly if the covariates do not separate the rows, and the shape is not in that condition. So either there is one at every shape, and the peaks are those of one curve; or at none, and the likelihood has no top. -/
theorem one_curve_without_ends {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hr : ∀ r ∈ rows, r.row.r = ⊤) (hf : FullRank rows) :
    (∀ b, 0 < b → StrictConcaveOn ℝ univ (linLik rows b)) ∧ (∀ b, 0 < b → ((∃ k, Highest (linLik rows b) univ k) ↔ NotSeparated rows)) ∧
    (NotSeparated rows → bestPHShapes rows = Ioi 0 ∧ BijOn (fun q : ℝ × ℝ × (Fin p → ℝ) => q.2.1) {q | IsPHPeak rows q.1 q.2.1 q.2.2} {b | IsPeakOf (bestPHLik rows) (Ioi 0) b}) ∧
    (¬NotSeparated rows → bestPHShapes rows = ∅ ∧ ∀ alpha beta gamma, ¬IsPHTop rows alpha beta gamma) := by
  refine ⟨fun b hb => strictConcave_linLik h hr hf hb, fun b hb => ?_, fun hs => ?_, fun hs => no_top_if_separated h hr hf hs⟩
  · rw [← best_iff_notSeparated h hr hf hb, ← curveSet_linLik]; exact ⟨fun hk => ⟨hb, hk⟩, fun hk => hk.2⟩
  · have e := best_at_every_shape h hr hs
    exact ⟨e, by have := ph_peaks_of_curve h hr hf; rwa [e] at this⟩

/-! ## Theorem 4 -/

/-- What the rows of one value of the covariates add, in the log of their rate. -/
noncomputable def oneValue (rows : List (PHRow p)) (b : ℝ) (z : Fin p → ℝ) (s : ℝ) : ℝ := ((groupRows rows z).map fun row => row.inLogRate b s).sum

/-- The log-likelihood is the sum over the values. -/
lemma linLik_values (rows : List (PHRow p)) : ∃ Z : Finset (Fin p → ℝ), (∀ z, z ∈ Z ↔ ∃ r ∈ rows, r.z = z) ∧ ∀ b k, linLik rows b k = ∑ z ∈ Z, oneValue rows b z (k.1 + k.2 ⬝ᵥ z) := by
  obtain ⟨Z, hZ, e⟩ := rowsLik_groups rows
  exact ⟨Z, hZ, fun b k => e b fun z => exp (k.1 + k.2 ⬝ᵥ z)⟩

/-- **(3)** of ph_one_curve.rst at the shape `b`: for each value of the covariates, the sum over its rows in windows that end of `n (l^b + r^b - a^b - b^b)` is at most twice that over the others of `n (a^b - l^b)`. -/
def SameCovariatesRule (rows : List (PHRow p)) (b : ℝ) : Prop := ∀ z, (∃ r ∈ rows, r.z = z) → middles (groupRows rows z) b ≤ 0

/-- The sum over a list of functions with two slopes. -/
lemma list_slopes {α : Type*} (l : List α) {f f1 f2 : α → ℝ → ℝ} (h1 : ∀ a ∈ l, ∀ s, HasDerivAt (f a) (f1 a s) s) (h2 : ∀ a ∈ l, ∀ s, HasDerivAt (f1 a) (f2 a s) s) :
    (∀ s, HasDerivAt (fun s => (l.map fun a => f a s).sum) (l.map fun a => f1 a s).sum s) ∧ ∀ s, HasDerivAt (fun s => (l.map fun a => f1 a s).sum) (l.map fun a => f2 a s).sum s := by
  induction l with
  | nil => simp only [List.map_nil, List.sum_nil]; exact ⟨fun s => hasDerivAt_const s 0, fun s => hasDerivAt_const s 0⟩
  | cons a l ih =>
    have := ih (fun a ha => h1 a (List.mem_cons_of_mem _ ha)) fun a ha => h2 a (List.mem_cons_of_mem _ ha)
    simp only [List.map_cons, List.sum_cons]
    exact ⟨fun s => (h1 a List.mem_cons_self s).add (this.1 s), fun s => (h2 a List.mem_cons_self s).add (this.2 s)⟩

/-- The two slopes of the rows of one value in the log of their rate: with (3) the second is at most 0, and below 0 if a row says something. -/
lemma one_value_slopes {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) {z : Fin p → ℝ} (hm : middles (groupRows rows z) b ≤ 0) :
    ∃ G1 G2 : ℝ → ℝ, (∀ s, HasDerivAt (oneValue rows b z) (G1 s) s) ∧ (∀ s, HasDerivAt G1 (G2 s) s) ∧ (∀ s, G2 s ≤ 0) ∧ ((∃ row ∈ groupRows rows z, row.Says) → ∀ s, G2 s < 0) := by
  have legal : ∀ row ∈ groupRows rows z, row.Legal := fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr
  choose! g1 g2 d1 d2 le lt _low using fun row (hrow : row ∈ groupRows rows z) => row_bend (legal row hrow) hb
  obtain ⟨D1, D2⟩ := list_slopes (groupRows rows z) d1 d2
  have m : ∀ s, middles (groupRows rows z) b * exp s = ((groupRows rows z).map fun row => row.middles b * exp s).sum := fun s => by rw [List.sum_map_mul_right]; rfl
  have up : ∀ s, ((groupRows rows z).map fun row => g2 row s).sum ≤ middles (groupRows rows z) b * exp s := fun s => by
    rw [m]; exact List.sum_le_sum fun row hrow => le row hrow s
  refine ⟨_, _, D1, D2, fun s => (up s).trans (mul_nonpos_of_nonpos_of_nonneg hm (exp_pos s).le), ?_⟩
  rintro ⟨row, hrow, hs⟩ s
  by_cases hc : ∃ row ∈ groupRows rows z, row.Says ∧ (row.r ≠ ⊤ ∨ (∃ x, row.seen = .failedBy x) ∨ ∃ a x, row.seen = .failedBetween a x)
  · obtain ⟨row, hrow, hs, hk⟩ := hc
    refine lt_of_lt_of_le ?_ (mul_nonpos_of_nonpos_of_nonneg hm (exp_pos s).le)
    rw [m]; exact List.sum_lt_sum _ _ (fun row hrow => le row hrow s) ⟨row, hrow, lt row hrow hs hk s⟩
  · -- every row that says something is an exact failure or a running unit in a window without an end
    push Not at hc
    have neg : ∀ row ∈ groupRows rows z, row.middles b ≤ 0 ∧ (row.Says → row.middles b < 0) := fun row hrow => by
      have hl := legal row hrow
      by_cases hsay : row.Says
      · obtain ⟨hr, h1, h2⟩ := hc row hrow hsay
        have hin : row.StartsInside := by
          obtain ⟨seen, l, r, n⟩ := row
          cases seen with
          | failedAt x => exact hl.2.2.1
          | running x => exact hsay
          | failedBy x => exact absurd rfl (h1 x)
          | failedBetween a x => exact absurd rfl (h2 a x)
        have ne : row.middles b < 0 := by
          have : row.middles b = -(row.n * (row.start ^ b - row.l ^ b)) := by unfold Row.middles; rw [hr]
          rw [this, neg_lt_zero]
          refine mul_pos hl.1 (sub_pos.2 (rpow_lt_rpow hl.2.1 ?_ hb))
          obtain ⟨seen, l, r, n⟩ := row
          cases seen <;> first | exact hin | exact absurd hin id
        exact ⟨ne.le, fun _ => ne⟩
      · refine ⟨?_, fun hcon => absurd hcon hsay⟩
        obtain ⟨seen, l, r, n⟩ := row
        obtain ⟨hn, hl0, hleg⟩ := hl
        have A0 : ∀ x : ℝ, l ≤ x → 0 ≤ x ^ b - l ^ b := fun x hx => sub_nonneg.2 (rpow_le_rpow hl0 hx hb.le)
        cases r with
        | top =>
          refine neg_nonpos.2 (mul_nonneg (le_of_lt hn) (A0 _ ?_))
          cases seen with
          | failedAt x => exact le_of_lt hleg.1
          | running x => exact hleg.1
          | failedBy x => exact le_rfl
          | failedBetween a x => exact hleg.1
        | coe r =>
          cases seen with
          | failedAt x => exact absurd trivial hsay
          | running x =>
            have : x = l := le_antisymm (not_lt.1 hsay) hleg.1
            show n * ((r ^ b + l ^ b) / 2 - (r ^ b + x ^ b) / 2) ≤ 0
            rw [this, sub_self, mul_zero]
          | failedBy x =>
            have : x = r := le_antisymm (WithTop.coe_le_coe.1 hleg.2) (WithTop.coe_le_coe.1 (not_lt.1 hsay))
            show n * ((r ^ b + l ^ b) / 2 - (x ^ b + l ^ b) / 2) ≤ 0
            rw [this, sub_self, mul_zero]
          | failedBetween a x =>
            have hsay := not_or.1 hsay
            have e1 : a = l := le_antisymm (not_lt.1 hsay.1) hleg.1
            have e2 : x = r := le_antisymm (WithTop.coe_le_coe.1 hleg.2.2) (WithTop.coe_le_coe.1 (not_lt.1 hsay.2))
            show n * ((r ^ b + l ^ b) / 2 - (x ^ b + a ^ b) / 2) ≤ 0
            rw [e1, e2, sub_self, mul_zero]
    refine lt_of_le_of_lt (up s) (mul_neg_of_neg_of_pos ?_ (exp_pos s))
    have := List.sum_lt_sum (l := groupRows rows z) (fun row => row.middles b) (fun _ => (0 : ℝ)) (fun row hrow => (neg row hrow).1) ⟨row, hrow, (neg row hrow).2 hs⟩
    rw [List.map_const', List.sum_replicate, smul_zero] at this; exact this

/-- **Theorem 4**, for the rows of one value: with (3) their sum is concave in the log of the rate, and strictly if one of them says something. -/
theorem one_value_concave {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) {z : Fin p → ℝ} (hm : middles (groupRows rows z) b ≤ 0) :
    ConcaveOn ℝ univ (oneValue rows b z) ∧ ((∃ row ∈ groupRows rows z, row.Says) → StrictConcaveOn ℝ univ (oneValue rows b z)) := by
  obtain ⟨G1, G2, D1, D2, le, lt⟩ := one_value_slopes h hb hm
  have e1 : deriv (oneValue rows b z) = G1 := funext fun s => (D1 s).deriv
  have cont : ContinuousOn (oneValue rows b z) univ := fun s _ => (D1 s).continuousAt.continuousWithinAt
  constructor
  · refine concaveOn_of_deriv2_nonpos convex_univ cont (fun s _ => (D1 s).differentiableAt.differentiableWithinAt) (fun s _ => ?_) fun s _ => ?_
    · rw [e1]; exact (D2 s).differentiableAt.differentiableWithinAt
    · show deriv (deriv (oneValue rows b z)) s ≤ 0
      rw [e1, (D2 s).deriv]; exact le s
  · intro hs
    refine strictConcaveOn_of_deriv2_neg convex_univ cont fun s _ => ?_
    show deriv (deriv (oneValue rows b z)) s < 0
    rw [e1, (D2 s).deriv]; exact lt hs s

/-- **Theorem 4** of ph_one_curve.rst: with (3) at the shape `b` the log-likelihood is strictly concave in the log rate and the coefficients, for any covariates of full rank. -/
theorem same_covariates_strictConcave {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : FullRank rows) {b : ℝ} (hb : 0 < b) (hm : SameCovariatesRule rows b) : StrictConcaveOn ℝ univ (linLik rows b) := by
  obtain ⟨Z, hZ, e⟩ := linLik_values rows
  refine ⟨convex_univ, fun k _ k' _ hne s t hs ht hst => ?_⟩
  obtain ⟨r, hr, hsay, hd⟩ : ∃ r ∈ rows, r.row.Says ∧ k.1 + k.2 ⬝ᵥ r.z ≠ k'.1 + k'.2 ⬝ᵥ r.z := by
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hf (k.1 - k'.1) (k.2 - k'.2) fun r hrr hs => by rw [sub_dotProduct]; linarith [hcon r hrr hs]
    exact hne (Prod.ext (sub_eq_zero.mp h1) (sub_eq_zero.mp h2))
  have lin : ∀ z : Fin p → ℝ, (s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ z = s • (k.1 + k.2 ⬝ᵥ z) + t • (k'.1 + k'.2 ⬝ᵥ z) := fun z => by
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  rw [e, e, e, Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum (fun z hz => ?_) ⟨r.z, (hZ _).2 ⟨r, hr, rfl⟩, ?_⟩
  · rw [lin]; exact (one_value_concave h hb (hm z ((hZ z).1 hz))).1.2 (mem_univ _) (mem_univ _) hs.le ht.le hst
  · rw [lin]; exact ((one_value_concave h hb (hm _ ⟨r, hr, rfl⟩)).2 ⟨r.row, mem_groupRows.2 ⟨r, hr, rfl, rfl⟩, hsay⟩).2 (mem_univ _) (mem_univ _) hd hs ht hst

/-- A concave function that has a bound from below to the left does not rise. -/
lemma antitone_of_bounded_left {f : ℝ → ℝ} (hf : ConcaveOn ℝ univ f) {m : ℝ} (hm : ∀ s ≤ 0, m ≤ f s) : Antitone f := by
  intro x y hxy
  by_contra hno
  push Not at hno
  have hlt : x < y := lt_of_le_of_ne hxy fun he => by rw [he] at hno; exact lt_irrefl _ hno
  set d := (f y - f x) / (y - x) with hd
  have d0 : 0 < d := div_pos (by linarith) (by linarith)
  set w := min (min 0 (x - 1)) (x - (f x - m) / d - 1) with hw
  have w1 : w < x := by have := (min_le_left _ _ : w ≤ min 0 (x - 1)).trans (min_le_right _ _); linarith
  have w2 : w ≤ 0 := (min_le_left _ _ : w ≤ min 0 (x - 1)).trans (min_le_left _ _)
  have w3 : w ≤ x - (f x - m) / d - 1 := min_le_right _ _
  have a := hf.slope_anti_adjacent (mem_univ w) (mem_univ y) w1 hlt
  rw [← hd, le_div_iff₀ (by linarith)] at a
  have b := hm w w2
  have c : (f x - m) / d < x - w := by linarith
  rw [div_lt_iff₀ d0] at c
  linarith

/-- As the rate goes to 0 a row that does not end inside a window without an end stays above some number. -/
lemma low_rate {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) (ho : ¬row.EndsOpen) : ∃ m, ∀ s ≤ 0, m ≤ row.inLogRate b s := by
  have g : ContinuousOn (fun lam : ℝ => (b, lam)) (Icc 0 1) := Continuous.continuousOn (continuous_const.prodMk continuous_id)
  have c : ContinuousOn (fun lam => row.smooth b lam) (Icc 0 1) := by
    have k := Row.continuousOn_smooth h
    have mp : MapsTo (fun lam : ℝ => (b, lam)) (Icc 0 1) (Ioi 0 ×ˢ Ici 0) := fun lam hlam => ⟨hb, hlam.1⟩
    have := ContinuousOn.comp (g := fun q : ℝ × ℝ => row.smooth q.1 q.2) k g mp
    exact this
  obtain ⟨m, hm⟩ := (isCompact_Icc.image_of_continuousOn c).bddBelow
  refine ⟨m, fun s hs => ?_⟩
  rw [Row.inLogRate, Row.split h hb (exp_pos s), (Row.freeWeight_pos h).2 ho, zero_mul, zero_add]
  exact hm ⟨exp s, ⟨(exp_pos s).le, exp_le_one_iff.2 hs⟩, rfl⟩

lemma list_low {α : Type*} {l : List α} {F : α → ℝ → ℝ} (h : ∀ a ∈ l, ∃ m, ∀ s ≤ 0, m ≤ F a s) : ∃ m, ∀ s ≤ 0, m ≤ (l.map fun a => F a s).sum := by
  induction l with
  | nil => exact ⟨0, fun s _ => by simp⟩
  | cons a l ih =>
    obtain ⟨m, hm⟩ := h a List.mem_cons_self
    obtain ⟨m', hm'⟩ := ih fun a ha => h a (List.mem_cons_of_mem _ ha)
    exact ⟨m + m', fun s hs => by simp only [List.map_cons, List.sum_cons]; exact add_le_add (hm s hs) (hm' s hs)⟩

/-- **Theorem 4** of ph_one_curve.rst, when there is a highest point: with (3), exactly under the condition of Corollary 1 (b) (`NotSeparatedOpen`). -/
theorem same_covariates_best_iff {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : FullRank rows) {b : ℝ} (hb : 0 < b) (hm : SameCovariatesRule rows b) : b ∈ bestPHShapes rows ↔ NotSeparatedOpen rows := by
  have hc := same_covariates_strictConcave h hf hb hm
  rw [← curveSet_linLik]
  constructor
  · rintro ⟨-, k, hk⟩ c kappa hdir
    by_contra hne
    obtain ⟨Z, hZ, e⟩ := linLik_values rows
    have h1 : linLik rows b k ≤ linLik rows b (k + (c, kappa)) := by
      rw [e, e]
      refine Finset.sum_le_sum fun z hz => ?_
      have ez : (k + (c, kappa)).1 + (k + (c, kappa)).2 ⬝ᵥ z = (k.1 + k.2 ⬝ᵥ z) + (c + kappa ⬝ᵥ z) := by simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
      rw [ez]
      set v := c + kappa ⬝ᵥ z with hv
      have hzr := (hZ z).1 hz
      have mem : ∀ row ∈ groupRows rows z, row.Legal ∧ (row.StartsInside → v ≤ 0) ∧ (row.EndsOpen → 0 ≤ v) := fun row hrow => by
        obtain ⟨r, hr, rfl, rfl⟩ := mem_groupRows.1 hrow; exact ⟨h r hr, (hdir r hr).1, (hdir r hr).2⟩
      rcases lt_or_ge v 0 with hneg | hpos
      · -- no row ends inside a window without an end
        obtain ⟨m, hlow⟩ := list_low (l := groupRows rows z) (F := fun row s => row.inLogRate b s) fun row hrow => low_rate (mem row hrow).1 hb fun hcon => absurd ((mem row hrow).2.2 hcon) (not_le.2 hneg)
        exact antitone_of_bounded_left (one_value_concave h hb (hm z hzr)).1 hlow (by linarith)
      · rcases hpos.eq_or_lt with h0 | hpos
        · rw [← h0, add_zero]
        -- no row starts inside, so that each has the middle rule
        have start : ∀ row ∈ groupRows rows z, row.start = row.l := fun row hrow => by
          have hl := (mem row hrow).1
          have hs : ¬row.StartsInside := fun hcon => absurd ((mem row hrow).2.1 hcon) (not_le.2 hpos)
          obtain ⟨seen, l, r, n⟩ := row
          cases seen with
          | failedAt x => exact absurd hl.2.2.1 hs
          | running x => exact le_antisymm (not_lt.1 hs) hl.2.2.1
          | failedBy x => rfl
          | failedBetween a x => exact le_antisymm (not_lt.1 hs) hl.2.2.1
        have order : ∀ row ∈ groupRows rows z, ∀ q r : ℝ, row.stop = q → row.r = r → q ≤ r ∧ 0 ≤ q := fun row hrow q r hq hr => by
          obtain ⟨o1, o2, o3, o4⟩ := Row.ordered (mem row hrow).1 hq hr; exact ⟨o4, o1.trans (o2.trans o3)⟩
        have nonneg : ∀ row ∈ groupRows rows z, 0 ≤ row.middles b := fun row hrow => by
          unfold Row.middles
          split
          · rename_i r q hr hq
            obtain ⟨o1, o2⟩ := order row hrow q r hq hr
            have := rpow_le_rpow o2 o1 hb.le
            rw [start row hrow]; exact mul_nonneg (mem row hrow).1.1.le (by linarith)
          · rw [start row hrow]; simp
        have zero : ∀ row ∈ groupRows rows z, row.middles b ≤ 0 := fun row hrow => by
          have := List.single_le_sum (l := (groupRows rows z).map fun row => row.middles b) (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact nonneg row hr) (row.middles b) (List.mem_map.2 ⟨row, hrow, rfl⟩)
          exact this.trans (hm z hzr)
        refine List.sum_le_sum fun row hrow => ruled_not_falls (mem row hrow).1 hb (fun q r hq hr => ?_) (mem row hrow).2.1 (mem row hrow).2.2 _
        have := zero row hrow
        unfold Row.middles at this; rw [hr, hq] at this
        have := nonpos_of_mul_nonpos_right this (mem row hrow).1.1
        linarith
    have h2 := hk.lt hc (mem_univ (k + (c, kappa))) (fun he => ?_)
    · exact absurd h1 (not_le.mpr h2)
    · have h3 : (c, kappa) = (0 : ℝ × (Fin p → ℝ)) := by simpa using he
      exact hne ⟨congrArg Prod.fst h3, congrArg Prod.snd h3⟩
  · intro hsep
    refine ⟨hb, exists_highest_of_lines hc.concaveOn (linLik_continuous h hb) fun d hd => ?_⟩
    have hex : ∃ r ∈ rows, (r.row.StartsInside ∧ 0 < d.1 + d.2 ⬝ᵥ r.z) ∨ (r.row.EndsOpen ∧ d.1 + d.2 ⬝ᵥ r.z < 0) := by
      by_contra hcon
      push Not at hcon
      obtain ⟨h1, h2⟩ := hsep d.1 d.2 fun r hrr => hcon r hrr
      exact hd (Prod.ext h1 h2)
    have hlim : Tendsto (fun t : ℝ => linLik rows b (t • d)) atTop atBot := by
      have e : ∀ (t : ℝ) (z : Fin p → ℝ), (t • d).1 + (t • d).2 ⬝ᵥ z = (d.1 + d.2 ⬝ᵥ z) * t := fun t z => by
        simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring
      simp only [linLik, e]
      refine sum_atBot (F := fun r t => r.row.inLogRate b ((d.1 + d.2 ⬝ᵥ r.z) * t)) (fun r hrr => ⟨r.row.most b b, fun t => Row.le_most (h r hrr) (scaleAt_pos (exp_pos _)) hb le_rfl⟩) ?_
      obtain ⟨r, hrr, ⟨hs, hv⟩ | ⟨hs, hv⟩⟩ := hex
      · exact ⟨r, hrr, (ruled_atTop (h r hrr) hb hs).comp (tendsto_id.const_mul_atTop hv)⟩
      · exact ⟨r, hrr, (row_atBot (h r hrr) hs.2 hb hs.1).comp (tendsto_id.const_mul_atTop_of_neg hv)⟩
    obtain ⟨t, ht, ht0⟩ := ((hlim.eventually_lt_atBot (linLik rows b 0)).and (eventually_gt_atTop 0)).exists
    exact ⟨t, ht0, ht⟩

/-- **Theorem 4**, the other way round: if the rows of one value in windows without an end are failures at known ages and running units, and the sum of the rows of that value is concave in the log of the rate, they have (3). -/
theorem same_covariates_needed {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) {z : Fin p → ℝ} (hk : ∀ row ∈ groupRows rows z, row.r = ⊤ → (∃ x, row.seen = .failedAt x) ∨ ∃ x, row.seen = .running x)
    (hc : ConcaveOn ℝ univ (oneValue rows b z)) : middles (groupRows rows z) b ≤ 0 := by
  have legal : ∀ row ∈ groupRows rows z, row.Legal := fun row hrow => by obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow; exact h r hr
  choose! g1 g2 d1 d2 _le _lt low using fun row (hrow : row ∈ groupRows rows z) => row_bend (legal row hrow) hb
  obtain ⟨D1, D2⟩ := list_slopes (groupRows rows z) d1 d2
  -- one bound for all rows
  have key : ∀ l : List Row, (∀ row ∈ l, row.Legal ∧ ∃ D, 0 < D ∧ ∀ s, D * exp s ≤ 1 → row.middles b * exp s - row.n * (D * exp s) ^ 2 ≤ g2 row s) →
      ∃ D N, 0 < D ∧ 0 < N ∧ ∀ s, D * exp s ≤ 1 → (l.map fun row => row.middles b).sum * exp s - N * (D * exp s) ^ 2 ≤ (l.map fun row => g2 row s).sum := by
    intro l hl
    induction l with
    | nil => exact ⟨1, 1, one_pos, one_pos, fun s _ => by simp only [List.map_nil, List.sum_nil]; nlinarith [sq_nonneg (1 * exp s)]⟩
    | cons row l ih =>
      obtain ⟨D, N, hD, hN, hs⟩ := ih fun row hr => hl row (List.mem_cons_of_mem _ hr)
      obtain ⟨hleg, D', hD', hs'⟩ := hl row List.mem_cons_self
      refine ⟨max D D', N + row.n, lt_max_of_lt_left hD, add_pos hN hleg.1, fun s h1 => ?_⟩
      have E := exp_pos s
      have a1 : D * exp s ≤ max D D' * exp s := mul_le_mul_of_nonneg_right (le_max_left _ _) E.le
      have a2 : D' * exp s ≤ max D D' * exp s := mul_le_mul_of_nonneg_right (le_max_right _ _) E.le
      have b1 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) a1 2) hN.le
      have b2 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) a2 2) hleg.1.le
      have c1 := hs s (a1.trans h1); have c2 := hs' s (a2.trans h1)
      simp only [List.map_cons, List.sum_cons]; linarith
  obtain ⟨D, N, hD, hN, hs⟩ := key (groupRows rows z) fun row hrow => ⟨legal row hrow, low row hrow (by
    by_cases ht : row.r = ⊤
    · exact Or.inr (hk row hrow ht)
    · exact Or.inl ht)⟩
  by_contra hcon
  push Not at hcon
  obtain ⟨s, s1, s2⟩ := exists_small (div_pos hcon hN) hD
  have a := second_nonpos hc D1 (D2 s)
  have b' := hs s s1
  have c : N * (D * exp s) ^ 2 < middles (groupRows rows z) b * exp s := by
    have := mul_lt_mul_of_pos_left s2 hN
    calc _ < _ := this
      _ = _ := by field_simp
  change middles (groupRows rows z) b * exp s - _ ≤ _ at b'
  linarith

end Surpyval.PhOneCurveRows

#print axioms Surpyval.PhOneCurveRows.lemma_one
#print axioms Surpyval.PhOneCurveRows.row_bend
#print axioms Surpyval.PhOneCurveRows.one_curve_without_ends
#print axioms Surpyval.PhOneCurveRows.one_value_concave
#print axioms Surpyval.PhOneCurveRows.same_covariates_strictConcave
#print axioms Surpyval.PhOneCurveRows.same_covariates_best_iff
#print axioms Surpyval.PhOneCurveRows.same_covariates_needed
