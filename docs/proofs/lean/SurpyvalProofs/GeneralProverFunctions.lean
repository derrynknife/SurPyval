import SurpyvalProofs.GeneralProverRanges
import SurpyvalProofs.SolvedManyPeaksPieces

/-!
# The functions of the list

`docs/proofs/general_prover.rst`, Lemma 3: what the rules of `GeneralProverRanges.lean` ask of a function (`Known`), for the functions of the list.

* `known_inside`: on a range inside the domain it is enough that the ranges `P` and `P₂` hold the first and the second derivative at every number of the range. `known_from`: for a log, which is minus infinity from the end of its domain down, the range may reach that end or go past it, if `P` then has no upper end. `known_nothing`: where nothing is said.
* `exp_known`, `log_known`, `square_known`, `inverse_known`, `log1mexp_known`, `softplus_known`. `log (1 + t)` and `exp t - 1` are a sum and one of these.
* Where the derivatives rise and fall, so that their values at the two ends of the range are enough: `log1mexp_falls`, `softplus_rises`.
-/

open Set Filter Topology Real

namespace Surpyval.GeneralProver

variable {V P P₂ : Span} {turn : Prop}

/-- Where the code says nothing. -/
lemma known_nothing (φ : EReal → EReal) (V : Span) (h : ∃ p, P₂.has p ∧ p ≠ 0) : Known turn φ V Span.all P₂ where
  alive := ⟨⊤, ⟨bot_le, le_rfl⟩, EReal.top_ne_zero⟩
  alive₂ := h
  slopes := Or.inl rfl
  flat₂ := fun b => absurd b.1 (lt_irrefl _)
  smooth := fun b => absurd b.1 (lt_irrefl _)

/-- Between two numbers with slopes in `P` all the way. -/
lemma rises_between {h d : ℝ → ℝ} {s t : ℝ} (hst : s < t) (hd : ∀ x ∈ Icc s t, HasDerivAt h (d x) x ∧ P.has (d x)) : Rises P (t - s) (h s) (h t) := by
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope h d hst (fun x hx => (hd x hx).1.continuousAt.continuousWithinAt) fun x hx => (hd x ⟨hx.1.le, hx.2.le⟩).1
  rw [rises_real (sub_pos.mpr hst), ← e]; exact (hd c ⟨hc.1.le, hc.2.le⟩).2

/-- **A function on a range inside its domain.** `h` is the function on numbers, with the derivatives `d` and `e`. -/
lemma known_inside {φ : EReal → EReal} {h d e : ℝ → ℝ} (cont : ContinuousOn φ {t | V.has t}) (near : ∀ t : ℝ, V.has t → ∀ᶠ s : ℝ in 𝓝 t, φ s = h s) (d1 : ∀ t : ℝ, V.has t → HasDerivAt h (d t) t ∧ P.has (d t)) (d2 : ∀ t : ℝ, V.has t → HasDerivAt d (e t) t ∧ P₂.has (e t))
    (ce : ContinuousOn e {s | V.has s}) (alive : ∃ p, P.has p ∧ p ≠ 0) (alive₂ : ∃ p, P₂.has p ∧ p ≠ 0) (flat : ∀ c, V.has c → c = ⊤ ∨ c = ⊥ → φ c ≠ ⊤ → φ c ≠ ⊥ → P.has 0 ∧ P₂.has 0) : Known turn φ V P P₂ where
  alive := alive
  alive₂ := alive₂
  slopes := Or.inr
    { cont := cont
      sec := fun s t hst hs ht => by
        rw [(near s hs).self_of_nhds, (near t ht).self_of_nhds]
        exact rises_between hst fun x hx => d1 x (Span.has_between hs ht (EReal.coe_le_coe_iff.mpr hx.1) (EReal.coe_le_coe_iff.mpr hx.2))
      flat := fun c hc hi h1 h2 => (flat c hc hi h1 h2).1 }
  flat₂ := fun _ c hc hi h1 h2 => (flat c hc hi h1 h2).2
  smooth := fun _ => ⟨h, d, fun t ht => ⟨near t ht, d1 t ht⟩, fun _ => ⟨e, fun _ => ce, fun t ht => ⟨(d2 t ht).1.hasDerivWithinAt, (d2 t ht).2⟩⟩⟩

/-- **A log**: minus infinity at 0 and below, with the derivatives `d` and `e` above. If the range reaches 0, `P` has no upper end. -/
lemma known_from {φ : EReal → EReal} {h d e : ℝ → ℝ} (cont : Continuous φ) (below : ∀ t : EReal, t ≤ 0 → φ t = ⊥) (above : ∀ t : ℝ, 0 < t → φ t = h t) (d1 : ∀ t : ℝ, 0 < t → HasDerivAt h (d t) t) (hP : ∀ t : ℝ, V.has t → 0 < t → P.has (d t)) (d2 : ∀ t : ℝ, 0 < t → HasDerivAt d (e t) t)
    (hP₂ : ∀ t : ℝ, V.has t → 0 < t → P₂.has (e t)) (ce : ContinuousOn e (Ioi 0)) (reach : V.lo ≤ 0 → P.hi = ⊤) (alive : ∃ p, P.has p ∧ p ≠ 0) (alive₂ : ∃ p, P₂.has p ∧ p ≠ 0) (flat : V.has ⊤ → φ ⊤ ≠ ⊤ → P.has 0 ∧ P₂.has 0) : Known turn φ V P P₂ where
  alive := alive
  alive₂ := alive₂
  slopes := Or.inr
    { cont := cont.continuousOn
      sec := fun s t hst hs ht => by
        rcases le_or_gt s 0 with h0 | h0
        · have top := reach (hs.1.trans (by exact_mod_cast h0))
          exact rises_of (Or.inr (Or.inl (below s (by exact_mod_cast h0)))) (Or.inl top)
        · rw [above s h0, above t (h0.trans hst)]
          exact rises_between hst fun x hx => ⟨d1 x (h0.trans_le hx.1), hP x (Span.has_between hs ht (EReal.coe_le_coe_iff.mpr hx.1) (EReal.coe_le_coe_iff.mpr hx.2)) (h0.trans_le hx.1)⟩
      flat := fun c hc hi h1 h2 => by
        rcases hi with rfl | rfl
        · exact (flat hc h1).1
        · exact absurd (below ⊥ bot_le) h2 }
  flat₂ := fun _ c hc hi h1 h2 => by
    rcases hi with rfl | rfl
    · exact (flat hc h1).2
    · exact absurd (below ⊥ bot_le) h2
  smooth := fun b => by
    have pos : ∀ t : ℝ, V.has t → 0 < t := fun t ht => by
      by_contra hc
      have := reach (ht.1.trans (by exact_mod_cast not_lt.mp hc))
      exact absurd this b.2.ne
    refine ⟨h, d, fun t ht => ⟨?_, d1 t (pos t ht), hP t ht (pos t ht)⟩, fun _ => ⟨e, fun _ => ce.mono fun t ht => pos t ht, fun t ht => ⟨(d2 t (pos t ht)).hasDerivWithinAt, hP₂ t ht (pos t ht)⟩⟩⟩
    filter_upwards [lt_mem_nhds (pos t ht)] with s hs using above s hs

/-! ## The functions -/

/-- A range that is there after rounding: it holds a number that is not 0. -/
def Live (P : Span) : Prop := ∃ p, P.has p ∧ p ≠ 0

/-- `e ^ t`, with its limits 0 and infinity. -/
noncomputable def expX (t : EReal) : EReal := EReal.exp t

lemma expX_real (t : ℝ) : expX t = (exp t : ℝ) := by unfold expX; rw [EReal.exp_coe, EReal.coe_ennreal_ofReal, max_eq_left (exp_pos t).le]
lemma expX_bot : expX ⊥ = 0 := by simp [expX]
lemma expX_top : expX ⊤ = ⊤ := by simp [expX]
lemma expX_cont : Continuous expX := continuous_coe_ennreal_ereal.comp EReal.expHomeomorph.continuous

/-- `log t`, minus infinity from 0 down. -/
noncomputable def logX (t : EReal) : EReal := ENNReal.log t.toENNReal

lemma logX_below {t : EReal} (h : t ≤ 0) : logX t = ⊥ := by unfold logX; rw [EReal.toENNReal_of_nonpos h, ENNReal.log_zero]
lemma logX_top : logX ⊤ = ⊤ := by unfold logX; simp

lemma logX_real {t : ℝ} (h : 0 < t) : logX t = (log t : ℝ) := by
  unfold logX
  rw [EReal.toENNReal_of_ne_top (EReal.coe_ne_top _), EReal.toReal_coe, ENNReal.log_ofReal_of_pos h]

lemma logX_cont : Continuous logX := ENNReal.continuous_log.comp EReal.continuous_toENNReal

/-- `log (1 + e ^ t)` -/
noncomputable def softplusX (t : EReal) : EReal := ENNReal.log (1 + EReal.exp t)

lemma softplusX_real (t : ℝ) : softplusX t = (log (1 + exp t) : ℝ) := by
  unfold softplusX
  rw [EReal.exp_coe, ← ENNReal.ofReal_one, ← ENNReal.ofReal_add zero_le_one (exp_pos t).le, ENNReal.log_ofReal_of_pos (by positivity)]

/-- `log (1 - e ^ (-t))`, minus infinity from 0 down. -/
noncomputable def log1mexpX (t : EReal) : EReal := ENNReal.log (1 - EReal.exp (-t))

lemma log1mexpX_below {t : EReal} (h : t ≤ 0) : log1mexpX t = ⊥ := by
  unfold log1mexpX
  have : (1 : ENNReal) ≤ EReal.exp (-t) := by rw [← EReal.exp_zero]; exact EReal.exp_monotone (by simpa using EReal.neg_le_neg_iff.mpr h)
  rw [tsub_eq_zero_of_le this, ENNReal.log_zero]

lemma log1mexpX_real {t : ℝ} (h : 0 < t) : log1mexpX t = (log (1 - exp (-t)) : ℝ) := by
  have k : exp (-t) < 1 := by rw [exp_lt_one_iff]; linarith
  unfold log1mexpX
  rw [← EReal.coe_neg, EReal.exp_coe, ← ENNReal.ofReal_one, ← ENNReal.ofReal_sub _ (exp_pos _).le, ENNReal.log_ofReal_of_pos (by linarith)]

lemma log1mexpX_cont : Continuous log1mexpX :=
  ENNReal.continuous_log.comp ((ENNReal.continuous_sub_left ENNReal.one_ne_top).comp (EReal.expHomeomorph.continuous.comp continuous_neg))

/-- `t ^ 2` -/
noncomputable def squareX (t : EReal) : EReal := ((t.toENNReal ^ 2 + (-t).toENNReal ^ 2 : ENNReal) : EReal)

lemma squareX_real (t : ℝ) : squareX t = (t ^ 2 : ℝ) := by
  unfold squareX
  rw [← EReal.coe_neg, EReal.toENNReal_of_ne_top (EReal.coe_ne_top _), EReal.toENNReal_of_ne_top (EReal.coe_ne_top _), EReal.toReal_coe, EReal.toReal_coe]
  rcases le_total 0 t with h | h
  · rw [ENNReal.ofReal_of_nonpos (show -t ≤ 0 by linarith), ← ENNReal.ofReal_pow h]
    simp [max_eq_left (sq_nonneg t)]
  · rw [ENNReal.ofReal_of_nonpos h, ← ENNReal.ofReal_pow (show 0 ≤ -t by linarith)]
    simp [max_eq_left (sq_nonneg t)]

lemma squareX_cont : Continuous squareX :=
  continuous_coe_ennreal_ereal.comp (((ENNReal.continuous_pow 2).comp EReal.continuous_toENNReal).add ((ENNReal.continuous_pow 2).comp (EReal.continuous_toENNReal.comp continuous_neg)))

/-- `1 / t`, infinity at 0, and 0 at the infinities -/
noncomputable def inverseX (t : EReal) : EReal := by classical exact if 0 ≤ t then (((t.toENNReal)⁻¹ : ENNReal) : EReal) else -(((((-t).toENNReal)⁻¹ : ENNReal)) : EReal)

/-! ## They are known -/

theorem exp_known (hP : ∀ t, V.has t → P.has (expX t)) (hP₂ : ∀ t, V.has t → P₂.has (expX t)) (l : Live P) (l₂ : Live P₂) : Known turn expX V P P₂ :=
  known_inside (h := exp) (d := exp) (e := exp) expX_cont.continuousOn (fun t _ => Eventually.of_forall expX_real) (fun t ht => ⟨hasDerivAt_exp t, by rw [← expX_real]; exact hP t ht⟩) (fun t ht => ⟨hasDerivAt_exp t, by rw [← expX_real]; exact hP₂ t ht⟩)
    continuous_exp.continuousOn l l₂ fun c hc hi h1 _ => by
      rcases hi with rfl | rfl
      · exact absurd expX_top h1
      · have a := hP _ hc; have b := hP₂ _ hc; rw [expX_bot] at a b; exact ⟨a, b⟩

/-- The log: `P` holds `1 / t` and `P₂` holds `- 1 / t ^ 2` for the numbers above 0 of the range; where it reaches 0, `P` has no upper end. -/
theorem log_known (hP : ∀ t : ℝ, V.has t → 0 < t → P.has ((t⁻¹ : ℝ) : EReal)) (hP₂ : ∀ t : ℝ, V.has t → 0 < t → P₂.has ((-(t ^ 2)⁻¹ : ℝ) : EReal)) (reach : V.lo ≤ 0 → P.hi = ⊤) (l : Live P) (l₂ : Live P₂) : Known turn logX V P P₂ :=
  known_from logX_cont (fun _ h => logX_below h) (fun _ h => logX_real h) (fun _ ht => hasDerivAt_log ht.ne') hP (fun _ ht => hasDerivAt_inv ht.ne') hP₂
    (fun _ ht => ((continuousAt_id.pow 2).inv₀ (pow_ne_zero 2 (ne_of_gt ht))).neg.continuousWithinAt) reach l l₂ fun _ h => absurd logX_top h

/-- `log (1 - e ^ (-t))`: `P` holds `1 / (e ^ t - 1)` and `P₂` holds `- e ^ t / (e ^ t - 1) ^ 2`. -/
theorem log1mexp_known (hP : ∀ t : ℝ, V.has t → 0 < t → P.has (((exp t - 1)⁻¹ : ℝ) : EReal)) (hP₂ : ∀ t : ℝ, V.has t → 0 < t → P₂.has ((-(exp t / (exp t - 1) ^ 2) : ℝ) : EReal)) (reach : V.lo ≤ 0 → P.hi = ⊤) (l : Live P) (l₂ : Live P₂) (far : V.has ⊤ → P.has 0 ∧ P₂.has 0) :
    Known turn log1mexpX V P P₂ := by
  have pos : ∀ {t : ℝ}, 0 < t → 0 < exp t - 1 := fun h => by linarith [add_one_lt_exp h.ne']
  refine known_from log1mexpX_cont (fun _ h => log1mexpX_below h) (fun _ h => log1mexpX_real h) (d := fun t => (exp t - 1)⁻¹) (e := fun t => -(exp t / (exp t - 1) ^ 2)) (fun t ht => ?_) hP (fun t ht => ?_) hP₂ ?_ reach l l₂ fun h _ => far h
  · have := hasDeriv_logFail ht
    refine this.congr_deriv ?_
    unfold etaOf; have := (pos ht).ne'; field_simp
  · refine (((hasDerivAt_exp t).sub_const 1).inv (pos ht).ne').congr_deriv ?_
    rw [neg_div]
  · intro t ht
    have : (exp t - 1) ^ 2 ≠ 0 := pow_ne_zero 2 (pos ht).ne'
    have k : ContinuousAt (fun t : ℝ => exp t / (exp t - 1) ^ 2) t := ContinuousAt.div (continuous_exp.continuousAt) (((continuous_exp.sub continuous_const).pow 2).continuousAt) this
    exact k.neg.continuousWithinAt

/-- `log (1 + e ^ t)`: `P` holds `s = e ^ t / (1 + e ^ t)` and `P₂` holds `s (1 - s)`. -/
theorem softplus_known (hP : ∀ t : ℝ, V.has t → P.has ((exp t / (1 + exp t) : ℝ) : EReal)) (hP₂ : ∀ t : ℝ, V.has t → P₂.has ((exp t / (1 + exp t) ^ 2 : ℝ) : EReal)) (l : Live P) (l₂ : Live P₂) (far : V.has ⊥ → P.has 0 ∧ P₂.has 0) : Known turn softplusX V P P₂ := by
  have pos : ∀ t : ℝ, 1 + exp t ≠ 0 := fun t => by positivity
  refine known_inside (h := fun t => log (1 + exp t)) (d := fun t => exp t / (1 + exp t)) (e := fun t => exp t / (1 + exp t) ^ 2) ?_ (fun t _ => Eventually.of_forall fun s => softplusX_real s) (fun t ht => ⟨?_, hP t ht⟩) (fun t ht => ⟨?_, hP₂ t ht⟩) ?_ l l₂ fun c hc hi h1 _ => ?_
  · exact (ENNReal.continuous_log.comp (continuous_const.add EReal.expHomeomorph.continuous)).continuousOn
  · exact ((hasDerivAt_exp t).const_add 1).log (pos t)
  · refine ((hasDerivAt_exp t).div ((hasDerivAt_exp t).const_add 1) (pos t)).congr_deriv ?_
    ring
  · exact (Continuous.div (by fun_prop) (by fun_prop) fun t => pow_ne_zero 2 (pos t)).continuousOn
  · rcases hi with rfl | rfl
    · exact absurd (by simp [softplusX]) h1
    · exact far hc

/-- `t ^ 2`: `P` holds `2 t` and `P₂` holds 2. -/
theorem square_known (hP : ∀ t : ℝ, V.has t → P.has ((2 * t : ℝ) : EReal)) (hP₂ : P₂.has ((2 : ℝ) : EReal)) (l : Live P) : Known turn squareX V P P₂ :=
  known_inside (h := fun t => t ^ 2) (d := fun t => 2 * t) (e := fun _ => 2) squareX_cont.continuousOn (fun t _ => Eventually.of_forall fun s => squareX_real s) (fun t ht => ⟨by simpa using hasDerivAt_pow 2 t, hP t ht⟩) (fun t ht => ⟨by simpa using (hasDerivAt_id t).const_mul 2, hP₂⟩)
    continuousOn_const l ⟨_, hP₂, by simp⟩ fun c hc hi h1 _ => by
      refine absurd ?_ h1
      rcases hi with rfl | rfl <;> simp [squareX]

lemma inverseX_real {t : ℝ} (h : t ≠ 0) : inverseX t = (t⁻¹ : ℝ) := by
  classical
  unfold inverseX
  rcases lt_or_gt_of_ne h with k | k
  · have n : ¬(0 : EReal) ≤ t := not_le.mpr (by exact_mod_cast k)
    rw [ite_eq_right n, ← EReal.coe_neg, EReal.toENNReal_of_ne_top (EReal.coe_ne_top _), EReal.toReal_coe, ← ENNReal.ofReal_inv_of_pos (by linarith), EReal.coe_ennreal_ofReal, max_eq_left (inv_nonneg.mpr (by linarith)), ← EReal.coe_neg]
    congr 1; rw [inv_neg, neg_neg]
  · have n : (0 : EReal) ≤ t := by exact_mod_cast k.le
    rw [ite_eq_left n, EReal.toENNReal_of_ne_top (EReal.coe_ne_top _), EReal.toReal_coe, ← ENNReal.ofReal_inv_of_pos k, EReal.coe_ennreal_ofReal, max_eq_left (inv_nonneg.mpr k.le)]

/-- `1 / t` on a range on one side of 0: `P` holds `- 1 / t ^ 2` and `P₂` holds `2 / t ^ 3`. (On a range that holds 0 the code says nothing.) -/
theorem inverse_known (side : 0 < V.lo ∨ V.hi < 0) (hP : ∀ t : ℝ, V.has t → P.has ((-(t ^ 2)⁻¹ : ℝ) : EReal)) (hP₂ : ∀ t : ℝ, V.has t → P₂.has ((2 * (t ^ 3)⁻¹ : ℝ) : EReal)) (l : Live P) (l₂ : Live P₂) (far : V.has ⊤ ∨ V.has ⊥ → P.has 0 ∧ P₂.has 0) : Known turn inverseX V P P₂ := by
  classical
  have off : ∀ t : ℝ, V.has t → t ≠ 0 := fun t ht e => by
    subst e
    rcases side with h | h
    · exact absurd (h.trans_le ht.1) (lt_irrefl _)
    · exact absurd (ht.2.trans_lt h) (lt_irrefl _)
  refine known_inside (h := fun t => t⁻¹) (d := fun t => -(t ^ 2)⁻¹) (e := fun t => 2 * (t ^ 3)⁻¹) ?_ (fun t ht => ?_) (fun t ht => ⟨hasDerivAt_inv (off t ht), hP t ht⟩) (fun t ht => ⟨?_, hP₂ t ht⟩) (fun t ht => ?_) l l₂ fun c hc hi _ _ => far (by rcases hi with rfl | rfl <;> tauto)
  · rcases side with h | h
    · refine ((continuous_coe_ennreal_ereal.comp (continuous_inv.comp EReal.continuous_toENNReal)).continuousOn (s := {t | V.has t})).congr fun t ht => ?_
      unfold inverseX; rw [ite_eq_left (h.le.trans ht.1)]; rfl
    · refine ((continuous_neg.comp (continuous_coe_ennreal_ereal.comp (continuous_inv.comp (EReal.continuous_toENNReal.comp continuous_neg)))).continuousOn (s := {t | V.has t})).congr fun t ht => ?_
      unfold inverseX; rw [ite_eq_right (not_le.mpr (ht.2.trans_lt h))]; rfl
  · filter_upwards [isOpen_ne.mem_nhds (off t ht)] with s hs using inverseX_real hs
  · have t0 := off t ht
    refine ((hasDerivAt_pow 2 t).inv (pow_ne_zero 2 t0)).neg.congr_deriv ?_
    field_simp; norm_num; ring
  · have t0 := off t ht
    exact (continuousAt_const.mul ((continuousAt_id.pow 3).inv₀ (pow_ne_zero 3 t0))).continuousWithinAt

/-- **The share of the repair models.** Both ways to it, `v / u` and `1 - g / u`, divide by an age `u` that is at least the gap `g > 0`: on such a range the range of the slope of `1 / u` has two ends, and that of its second derivative. So both ways have bounded slopes wherever those of `u` and `v` are. -/
theorem share_divides {g : ℝ} (hg : 0 < g) (hV : ((g : ℝ) : EReal) ≤ V.lo) : Known turn inverseX V ⟨((-(g ^ 2)⁻¹ : ℝ) : EReal), 0⟩ ⟨0, ((2 * (g ^ 3)⁻¹ : ℝ) : EReal)⟩ ∧ (⟨((-(g ^ 2)⁻¹ : ℝ) : EReal), 0⟩ : Span).Bounded ∧ (⟨0, ((2 * (g ^ 3)⁻¹ : ℝ) : EReal)⟩ : Span).Bounded := by
  have big : ∀ t : ℝ, V.has t → g ≤ t := fun t ht => by exact_mod_cast hV.trans ht.1
  have a : (((-(g ^ 2)⁻¹ : ℝ) : EReal)) ≤ 0 := by exact_mod_cast (by have := inv_pos.mpr (pow_pos hg 2); linarith : -(g ^ 2)⁻¹ ≤ 0)
  have b : (0 : EReal) ≤ ((2 * (g ^ 3)⁻¹ : ℝ) : EReal) := by exact_mod_cast (by positivity : 0 ≤ 2 * (g ^ 3)⁻¹)
  refine ⟨inverse_known (Or.inl ((by exact_mod_cast hg : (0 : EReal) < g).trans_le hV)) (fun t ht => ?_) (fun t ht => ?_) ⟨_, ⟨le_rfl, a⟩, ?_⟩ ⟨_, ⟨b, le_rfl⟩, ?_⟩ fun _ => ⟨⟨a, le_rfl⟩, ⟨le_rfl, b⟩⟩, ⟨EReal.bot_lt_coe _, EReal.zero_lt_top⟩, ⟨EReal.bot_lt_zero, EReal.coe_lt_top _⟩⟩
  · have h := big t ht; have t0 := hg.trans_le h
    refine ⟨?_, ?_⟩
    · have : (t ^ 2)⁻¹ ≤ (g ^ 2)⁻¹ := inv_anti₀ (by positivity) (by gcongr)
      exact EReal.coe_le_coe_iff.mpr (neg_le_neg this)
    · exact EReal.coe_nonpos.mpr (by have := inv_pos.mpr (pow_pos t0 2); linarith)
  · have h := big t ht; have t0 := hg.trans_le h
    refine ⟨EReal.coe_nonneg.mpr (by positivity), ?_⟩
    have : (t ^ 3)⁻¹ ≤ (g ^ 3)⁻¹ := inv_anti₀ (by positivity) (by gcongr)
    exact EReal.coe_le_coe_iff.mpr (mul_le_mul_of_nonneg_left this zero_le_two)
  · have : (-(g ^ 2)⁻¹ : ℝ) ≠ 0 := by have := inv_pos.mpr (pow_pos hg 2); linarith
    exact EReal.coe_ne_zero.mpr this
  · have : (2 * (g ^ 3)⁻¹ : ℝ) ≠ 0 := by positivity
    exact EReal.coe_ne_zero.mpr this

/-- `(1 - e ^ (-t)) / t`, 1 at 0, on numbers. -/
noncomputable def expRatioX (t : EReal) : EReal := ((SolvedManyPeaksRows.share t.toReal : ℝ) : EReal)

/-- It is known on ranges with two ends: `P` and `P₂` hold its derivatives. -/
theorem expRatio_known (two : V.Bounded) (hP : ∀ t : ℝ, V.has t → P.has ((deriv SolvedManyPeaksRows.share t : ℝ) : EReal)) (hP₂ : ∀ t : ℝ, V.has t → P₂.has ((deriv (deriv SolvedManyPeaksRows.share) t : ℝ) : EReal)) (l : Live P) (l₂ : Live P₂) : Known turn expRatioX V P P₂ := by
  have s2 := SolvedManyPeaksRows.share_smooth
  have s1 : ContDiff ℝ 1 (deriv SolvedManyPeaksRows.share) := by
    have := (contDiff_succ_iff_deriv (n := 1) (f := SolvedManyPeaksRows.share)).mp (by simpa [one_add_one_eq_two] using s2)
    exact this.2.2
  have fin : ∀ c, V.has c → c ≠ ⊤ ∧ c ≠ ⊥ := fun c hc => ⟨(hc.2.trans_lt two.2).ne, (two.1.trans_le hc.1).ne'⟩
  refine known_inside (h := SolvedManyPeaksRows.share) (d := deriv SolvedManyPeaksRows.share) (e := deriv (deriv SolvedManyPeaksRows.share)) ?_ (fun t _ => Eventually.of_forall fun s => by simp [expRatioX])
    (fun t ht => ⟨((s2.differentiable two_ne_zero) t).hasDerivAt, hP t ht⟩) (fun t ht => ⟨((s1.differentiable one_ne_zero) t).hasDerivAt, hP₂ t ht⟩) (s1.continuous_deriv le_rfl).continuousOn l l₂ fun c hc hi _ _ => ?_
  · refine continuous_coe_real_ereal.comp_continuousOn (s2.continuous.comp_continuousOn (EReal.continuousOn_toReal.mono fun c hc => ?_))
    have := fin c hc
    simp [this.1, this.2]
  · rcases hi with rfl | rfl
    · exact absurd rfl (fin _ hc).1
    · exact absurd rfl (fin _ hc).2

/-! ## Where the derivatives rise and fall -/

/-- The slope of `log (1 - e ^ (-t))` falls and its second derivative rises above 0. -/
theorem log1mexp_falls {s t : ℝ} (hs : 0 < s) (hst : s ≤ t) : (exp t - 1)⁻¹ ≤ (exp s - 1)⁻¹ ∧ -(exp s / (exp s - 1) ^ 2) ≤ -(exp t / (exp t - 1) ^ 2) := by
  have a : 0 < exp s - 1 := by linarith [add_one_lt_exp hs.ne']
  have b : exp s - 1 ≤ exp t - 1 := by linarith [exp_le_exp.mpr hst]
  have i := inv_anti₀ a b
  refine ⟨i, neg_le_neg ?_⟩
  -- `e ^ t / (e ^ t - 1) ^ 2 = w + w ^ 2` with `w = 1 / (e ^ t - 1)`
  have e : ∀ x : ℝ, 0 < exp x - 1 → exp x / (exp x - 1) ^ 2 = (exp x - 1)⁻¹ + (exp x - 1)⁻¹ ^ 2 := fun x hx => by have := hx.ne'; field_simp; ring
  rw [e s a, e t (a.trans_le b)]
  have := inv_pos.mpr (a.trans_le b)
  gcongr

/-- The slope of `log (1 + e ^ t)` rises, and its second derivative falls away from 0 on both sides. -/
theorem softplus_rises {s t : ℝ} (hst : s ≤ t) : exp s / (1 + exp s) ≤ exp t / (1 + exp t) ∧ (0 ≤ s → exp t / (1 + exp t) ^ 2 ≤ exp s / (1 + exp s) ^ 2) ∧ (t ≤ 0 → exp s / (1 + exp s) ^ 2 ≤ exp t / (1 + exp t) ^ 2) := by
  have a := exp_pos s; have b := exp_pos t; have c := exp_le_exp.mpr hst
  refine ⟨?_, fun h => ?_, fun h => ?_⟩
  · rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  · have d : 1 ≤ exp s := one_le_exp h
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (sub_nonneg.mpr c) (show 0 ≤ exp s * exp t - 1 by nlinarith)]
  · have d : exp t ≤ 1 := by rw [← exp_zero]; exact exp_le_exp.mpr h
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (sub_nonneg.mpr c) (show 0 ≤ 1 - exp s * exp t by nlinarith)]

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.exp_known
#print axioms Surpyval.GeneralProver.log_known
#print axioms Surpyval.GeneralProver.log1mexp_known
#print axioms Surpyval.GeneralProver.softplus_known
#print axioms Surpyval.GeneralProver.square_known
#print axioms Surpyval.GeneralProver.inverse_known
#print axioms Surpyval.GeneralProver.share_divides
#print axioms Surpyval.GeneralProver.expRatio_known
