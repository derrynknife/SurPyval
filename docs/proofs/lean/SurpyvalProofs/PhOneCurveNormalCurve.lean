import SurpyvalProofs.PhOneCurveNormalRows

/-!
# The ends of the curve of a normal regression

Theorem 7a (a), Theorem 7b and the first half of Corollary 2 of `docs/proofs/ph_one_curve.rst`: `wide_falls`, `normal_rules_miss`, `narrow_falls`, `narrow_grows`, `narrow_to_zero`, `normal_best_exists`. The limit of the curve as the spread grows is in `PhOneCurveNormalWide`.
-/

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.PhOneCurveNormalCurve

open Surpyval.PhOneCurveNormalEnds Surpyval.PhOneCurveNormalRows

variable {p : ℕ} {rows : List (LineRowZ p)}

/-! ## The curve -/

/-- With a curve there is a best at each spread, and the curve is its height. -/
lemma on_curve (h : ∀ r ∈ rows, r.row.Legal) (hs : LineNotSeparated rows) {σ : ℝ} (h0 : 0 < σ) : ∃ k, (∀ k', lineLik rows σ k' ≤ lineLik rows σ k) ∧ bestAtSpread (lineLik rows) σ = lineLik rows σ k := by
  have : σ ∈ bestSpreads (lineLik rows) := by rw [normal_best_at_every_spread h hs]; exact h0
  obtain ⟨-, k, hk⟩ := this
  exact ⟨k, hk, bestAtSpread_eq hk⟩

lemma le_curve (h : ∀ r ∈ rows, r.row.Legal) (hs : LineNotSeparated rows) {σ : ℝ} (h0 : 0 < σ) (k : ℝ × (Fin p → ℝ)) : lineLik rows σ k ≤ bestAtSpread (lineLik rows) σ := by
  obtain ⟨k', hk, e⟩ := on_curve h hs h0
  rw [e]; exact hk k

/-- The curve is continuous. -/
lemma normal_curve_continuous (h : ∀ r ∈ rows, r.row.Legal) (hs : LineNotSeparated rows) : ContinuousOn (bestAtSpread (lineLik rows)) (Ioi 0) := by
  have c := (highestAt_continuous isOpen_Ioi isOpen_univ (continuousOn_lineLik h) fun b hb => strictConcave_lineLik h hs.fullRank hb).2.2
  have e1 : curveSet (lineLik rows) (Ioi 0) univ = Ioi 0 := by
    ext s
    refine ⟨fun hs' => hs'.1, fun h0 => ?_⟩
    obtain ⟨k, hk, -⟩ := on_curve h hs h0
    exact ⟨h0, k, mem_univ _, fun k' _ => hk k'⟩
  rw [e1] at c
  refine c.congr fun s h0 => ?_
  obtain ⟨k, hk, -⟩ := on_curve h hs h0
  have h1 := highestAt_spec (ℓ := lineLik rows) (J := univ) (b := s) ⟨k, mem_univ _, fun k' _ => hk k'⟩
  exact bestAtSpread_eq fun k' => h1.2 k' (mem_univ _)

/-- A best answer: a spread with a constant and coefficients that no other is above. -/
def IsNormalBest (rows : List (LineRowZ p)) (σ : ℝ) (k : ℝ × (Fin p → ℝ)) : Prop := 0 < σ ∧ ∀ σ' k', 0 < σ' → lineLik rows σ' k' ≤ lineLik rows σ k

/-- There is a best answer if and only if the curve has a highest value. -/
lemma best_iff_curve (h : ∀ r ∈ rows, r.row.Legal) (hs : LineNotSeparated rows) : (∃ σ k, IsNormalBest rows σ k) ↔ ∃ σ, 0 < σ ∧ ∀ σ', 0 < σ' → bestAtSpread (lineLik rows) σ' ≤ bestAtSpread (lineLik rows) σ := by
  constructor
  · rintro ⟨σ, k, h0, hk⟩
    exact ⟨σ, h0, fun σ' h' => (ciSup_le fun k' => hk σ' k' h').trans (le_curve h hs h0 k)⟩
  · rintro ⟨σ, h0, hmax⟩
    obtain ⟨k, -, e⟩ := on_curve h hs h0
    exact ⟨σ, k, h0, fun σ' k' h' => (le_curve h hs h' k').trans ((hmax σ' h').trans e.le)⟩

/-- With both ends below a member the curve has a highest value. -/
lemma highest_between (h : ∀ r ∈ rows, r.row.Legal) (hs : LineNotSeparated rows) {σ₀ : ℝ} (h0 : 0 < σ₀)
    (low : ∀ᶠ σ in 𝓝[>] 0, bestAtSpread (lineLik rows) σ ≤ bestAtSpread (lineLik rows) σ₀) (high : ∀ᶠ σ in atTop, bestAtSpread (lineLik rows) σ ≤ bestAtSpread (lineLik rows) σ₀) :
    ∃ σ, 0 < σ ∧ ∀ σ', 0 < σ' → bestAtSpread (lineLik rows) σ' ≤ bestAtSpread (lineLik rows) σ := by
  obtain ⟨b1, h1⟩ := eventually_atTop.1 high
  obtain ⟨b0, hb0, h2⟩ := (mem_nhdsGT_iff_exists_Ioo_subset (a := (0 : ℝ))).1 low
  have b0p : 0 < b0 := hb0
  set lo := min (b0 / 2) σ₀; set hi := max b1 σ₀
  have lo0 : 0 < lo := lt_min (half_pos b0p) h0
  have one : σ₀ ∈ Icc lo hi := ⟨min_le_right _ _, le_max_right _ _⟩
  obtain ⟨b, hb, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨σ₀, one⟩ ((normal_curve_continuous h hs).mono fun x hx => lo0.trans_le hx.1)
  refine ⟨b, lo0.trans_le hb.1, fun b' hb' => ?_⟩
  rcases lt_or_ge b' lo with hl | hl
  · exact (h2 ⟨hb', by have := hl.trans_le (min_le_left _ _); linarith⟩ : bestAtSpread (lineLik rows) b' ≤ _).trans (hmax one)
  · rcases lt_or_ge hi b' with hh | hh
    · exact (h1 b' ((le_max_left _ _).trans hh.le)).trans (hmax one)
    · exact hmax ⟨hl, hh⟩

/-! ## A large spread, with an open window -/

/-- The row has an open window, and is an exact failure or a range with two finite ends. -/
def OpenKnown (row : LineRow) : Prop := row.l = ⊥ ∧ row.r = ⊤ ∧ match row.seen with
  | .at _ => True
  | .within a b => a ≠ ⊥ ∧ b ≠ ⊤

/-- What such a row adds at most: `-n log (σ √(2π))`, or `n log ((b - a) / (σ √(2π)))`. -/
noncomputable def openBound (σ : ℝ) (row : LineRow) : ℝ := match row.seen with
  | .at _ => -row.n * log (σ * √(2 * π))
  | .within a b => row.n * log ((b.toReal - a.toReal) / (σ * √(2 * π)))

open Classical in
/-- What a row adds at most: `openBound` where it applies, and Lemma 3 for the others. -/
noncomputable def wideBound (σ : ℝ) (row : LineRow) : ℝ := if OpenKnown row then openBound σ row else roomBound σ row

lemma dens_le (m : ℝ) {σ : ℝ} (hs : 0 < σ) (y : ℝ) : normalDens m σ y ≤ 1 / (σ * √(2 * π)) := by
  rw [normalDens, allArea_eq]
  exact div_le_div_of_nonneg_right (exp_le_one_iff.2 (by have := sq_nonneg ((y - m) / σ); linarith)) (by positivity)

lemma known_ends {row : LineRow} (h : row.Legal) (ho : OpenKnown row) {a b : EReal} (hy : row.seen = .within a b) : ∃ a' b' : ℝ, a = a' ∧ b = b' ∧ a' < b' := by
  have h1 := ho.2.2; rw [hy] at h1
  have h2 := h.2; rw [hy] at h2
  have e1 := EReal.coe_toReal (h2.2.1.trans_le le_top).ne h1.1
  have e2 := EReal.coe_toReal h1.2 (bot_le.trans_lt h2.2.1).ne'
  refine ⟨a.toReal, b.toReal, e1.symm, e2.symm, ?_⟩
  have := h2.2.1; rw [← e1, ← e2] at this; exact_mod_cast this

/-- The bound of Theorem 7a (a) for the row with an open window. -/
lemma open_no_more_than {row : LineRow} (h : row.Legal) (ho : OpenKnown row) {σ : ℝ} (hs : 0 < σ) (m : ℝ) : row.logLik m σ ≤ openBound σ row := by
  have hn := h.1
  have W : log (normalChance m σ row.l row.r) = 0 := by rw [ho.1, ho.2.1, normalChance_all, log_one]
  unfold LineRow.logLik openBound
  rw [W]
  cases hy : row.seen with
  | «at» y =>
    have := log_le_log (normalDens_pos hs y) (dens_le m hs y)
    rw [one_div, log_inv] at this
    simp only; nlinarith
  | within a b =>
    obtain ⟨a, b, rfl, rfl, hab⟩ := known_ends h ho hy
    have hab' : (a : EReal) < b := by exact_mod_cast hab
    have : normalChance m σ a b ≤ (b - a) / (σ * √(2 * π)) := by
      rw [chance_integral m hs hab'.le, stretch_coe]
      refine (setIntegral_mono_on (dens_integrable m hs).integrableOn (integrableOn_const (by simp)) measurableSet_Ioo fun y _ => dens_le m hs y).trans (le_of_eq ?_)
      rw [setIntegral_const, measureReal_def, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith), smul_eq_mul]; ring
    have := log_le_log (normalChance_pos hs hab') this
    simp only [EReal.toReal_coe, sub_zero]
    exact mul_le_mul_of_nonneg_left this hn.le

lemma openBound_falls {row : LineRow} (h : row.Legal) (ho : OpenKnown row) {σ : ℝ} (hs : 0 < σ) : openBound σ row = openBound 1 row + -row.n * log σ := by
  have P : √(2 * π) ≠ 0 := by positivity
  unfold openBound
  cases hy : row.seen with
  | «at» y => simp only; rw [log_mul hs.ne' P, one_mul]; ring
  | within a b =>
    obtain ⟨a, b, rfl, rfl, hab⟩ := known_ends h ho hy
    simp only [EReal.toReal_coe]
    rw [log_div (sub_pos.2 hab).ne' (by positivity), log_div (sub_pos.2 hab).ne' (by positivity), log_mul hs.ne' P, one_mul]; ring

/-- **Theorem 7a (a)** of ph_one_curve.rst. At each spread the curve is at most the sum of `openBound` for the rows with an open window that are exact failures or ranges with two finite ends, and of the bound of Lemma 3 for the others. If there is such a row, the curve goes to minus infinity as the spread grows. -/
theorem wide_falls (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) :
    (∀ σ, 0 < σ → bestAtSpread (lineLik rows) σ ≤ (rows.map fun r => wideBound σ r.row).sum) ∧ ((∃ r ∈ rows, OpenKnown r.row) → Tendsto (bestAtSpread (lineLik rows)) atTop atBot) := by
  classical
  have B : ∀ σ, 0 < σ → bestAtSpread (lineLik rows) σ ≤ (rows.map fun r => wideBound σ r.row).sum := fun σ hs => ciSup_le fun k => List.sum_le_sum fun r hr => by
    unfold wideBound
    split_ifs with ho
    · exact open_no_more_than (h r hr) ho hs _
    · exact (normal_no_more_than (h r hr) (hw r hr) hs _).1
  refine ⟨B, fun ⟨r0, hr0, ho⟩ => ?_⟩
  have hn := (h r0 hr0).1
  have lim : Tendsto (fun σ => (rows.map fun r => wideBound 1 r.row).sum + -r0.row.n * log σ) atTop atBot :=
    tendsto_atBot_add_const_left _ _ (tendsto_log_atTop.const_mul_atTop_of_neg (by linarith))
  refine tendsto_atBot_mono' _ ?_ lim
  filter_upwards [eventually_ge_atTop 1] with σ hσ
  have s0 : 0 < σ := by linarith
  refine (B σ s0).trans (list_one (fun r hr => ?_) hr0 ?_)
  · unfold wideBound
    split_ifs with ho'
    · rw [openBound_falls (h r hr) ho' s0]
      nlinarith [log_nonneg hσ, (h r hr).1]
    · exact roomBound_anti (h r hr) (hw r hr) (mem_Ioi.2 one_pos) s0 hσ
  · unfold wideBound; rw [ite_eq_left ho, ite_eq_left ho, openBound_falls (h r0 hr0) ho s0]

/-! ## A small spread -/

/-- One rule, a mix of the covariates with a constant, explains every row. -/
def NormalRuleExplains (rows : List (LineRowZ p)) : Prop := ∃ k : ℝ × (Fin p → ℝ), ∀ r ∈ rows, Explains (k.1 + k.2 ⬝ᵥ r.z) r.row

/-- By how much an age misses a row, and 0 if it explains it. -/
noncomputable def missOf (row : LineRow) (t : ℝ) : ℝ := by
  classical exact max (if row.StartsInside then (start row).toReal - t else 0) (if row.EndsInside then t - (stop row).toReal else 0)

lemma start_coe {row : LineRow} (h : row.Legal) (hw : Within row) (hs : row.StartsInside) : ((start row).toReal : EReal) = start row := by
  obtain ⟨-, -, -, h1, -⟩ := legal_ends h hw
  exact EReal.coe_toReal (h1 hs).2.2.2 (h1 hs).2.2.1

lemma stop_coe {row : LineRow} (h : row.Legal) (hw : Within row) (hs : row.EndsInside) : ((stop row).toReal : EReal) = stop row := by
  obtain ⟨-, -, -, -, h1⟩ := legal_ends h hw
  exact EReal.coe_toReal (h1 hs).2.2.2 (h1 hs).2.2.1

lemma misses_of {row : LineRow} (hl : row.Legal) (hw : Within row) {t δ : ℝ} (hδ : 0 < δ) (h : δ ≤ missOf row t) : Misses t δ row := by
  classical
  unfold missOf at h
  rcases le_max_iff.1 h with h | h
  · split_ifs at h with hs
    · exact Or.inl ⟨hs, by rw [← start_coe hl hw hs]; exact_mod_cast (by linarith)⟩
    · linarith
  · split_ifs at h with hs
    · exact Or.inr ⟨hs, by rw [← stop_coe hl hw hs]; exact_mod_cast (by linarith)⟩
    · linarith

lemma explained_of {row : LineRow} (h : row.Legal) (hw : Within row) {t : ℝ} (h0 : missOf row t ≤ 0) : Explains t row := by
  classical
  unfold missOf at h0
  obtain ⟨h1, h2⟩ := max_le_iff.1 h0
  refine ⟨fun hs => ?_, fun hs => ?_⟩
  · rw [ite_eq_left hs] at h1
    rw [← start_coe h hw hs]; exact_mod_cast (by linarith)
  · rw [ite_eq_left hs] at h2
    rw [← stop_coe h hw hs]; exact_mod_cast (by linarith)

lemma missOf_continuous (row : LineRow) : Continuous (missOf row) := by
  classical
  unfold missOf
  split_ifs <;> fun_prop

/-- **Theorem 7b (a)** of ph_one_curve.rst, first half: if there is a curve and no rule explains every row, there is a `δ > 0` by which each rule misses some row. -/
theorem normal_rules_miss (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) (hr : ¬NormalRuleExplains rows) :
    ∃ δ, 0 < δ ∧ ∀ k : ℝ × (Fin p → ℝ), ∃ r ∈ rows, Misses (k.1 + k.2 ⬝ᵥ r.z) δ r.row := by
  classical
  have ne : rows ≠ [] := by
    rintro rfl
    obtain ⟨h1, -⟩ := hs 1 0 (fun r hr => absurd hr List.not_mem_nil); exact one_ne_zero h1
  set G : ℝ × (Fin p → ℝ) → ℝ := fun k => (rows.map fun r => max (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0).sum with hG
  set H : ℝ × (Fin p → ℝ) → ℝ := fun k => (rows.map fun r => max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0)).sum with hH
  have pl : ∀ z : Fin p → ℝ, Continuous fun k : ℝ × (Fin p → ℝ) => k.1 + k.2 ⬝ᵥ z := fun z => by
    unfold dotProduct; fun_prop
  have cG : Continuous G := continuous_list_sum _ fun r _ => ((missOf_continuous r.row).comp (pl r.z)).max continuous_const
  have cH : Continuous H := continuous_list_sum _ fun r _ => by have := pl r.z; split_ifs <;> fun_prop
  -- `H` is above 0 but at 0, and grows with the size
  have nn : ∀ k : ℝ × (Fin p → ℝ), ∀ r ∈ rows, 0 ≤ max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0) := fun k r _ => by
    by_cases h1 : r.row.StartsInside <;> by_cases h2 : r.row.EndsInside <;> simp only [h1, h2, ite_true, ite_false]
    · rcases le_total 0 (k.1 + k.2 ⬝ᵥ r.z) with h | h
      · exact le_max_of_le_right h
      · exact le_max_of_le_left (by linarith)
    · exact le_max_right _ _
    · exact le_max_left _ _
    · exact le_max_left _ _
  have H0 : ∀ k : ℝ × (Fin p → ℝ), k ≠ 0 → 0 < H k := fun k hk => by
    refine lt_of_le_of_ne (List.sum_nonneg fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx; exact nn k r hr) fun he => hk ?_
    have z : ∀ r ∈ rows, max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0) ≤ 0 := fun r hr => by
      have := List.single_le_sum (l := rows.map fun r => max (if r.row.StartsInside then -(k.1 + k.2 ⬝ᵥ r.z) else 0) (if r.row.EndsInside then k.1 + k.2 ⬝ᵥ r.z else 0)) (fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx; exact nn k r hr) _ (List.mem_map.2 ⟨r, hr, rfl⟩)
      exact this.trans_eq he.symm
    obtain ⟨a, b⟩ := hs k.1 k.2 fun r hr => by
      obtain ⟨z1, z2⟩ := max_le_iff.1 (z r hr)
      refine ⟨fun h1 => ?_, fun h2 => ?_⟩
      · rw [ite_eq_left h1] at z1; linarith
      · rw [ite_eq_left h2] at z2; linarith
    exact Prod.ext (a) (b)
  have Hs : ∀ (t : ℝ) (k : ℝ × (Fin p → ℝ)), 0 ≤ t → H (t • k) = t * H k := fun t k ht' => by
    simp only [hH, ← List.sum_map_mul_left]
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have e : (t • k).1 + (t • k).2 ⬝ᵥ r.z = t * (k.1 + k.2 ⬝ᵥ r.z) := by simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring
    rw [e, mul_max_of_nonneg _ _ ht']
    congr 1 <;> split_ifs <;> ring
  obtain ⟨d, d0, hd⟩ : ∃ d, 0 < d ∧ ∀ k, d * ‖k‖ ≤ H k := by
    have : Nontrivial (ℝ × (Fin p → ℝ)) := ⟨(1, 0), 0, fun h => one_ne_zero (congrArg Prod.fst h)⟩
    obtain ⟨k0, hk0, hmin⟩ := (isCompact_sphere (0 : ℝ × (Fin p → ℝ)) 1).exists_isMinOn (NormedSpace.sphere_nonempty.2 zero_le_one) cH.continuousOn
    have k0n : ‖k0‖ = 1 := by simpa using hk0
    refine ⟨H k0, H0 k0 fun h => by rw [h, norm_zero] at k0n; exact zero_ne_one k0n, fun k => ?_⟩
    rcases eq_or_ne k 0 with rfl | hk
    · rw [norm_zero, mul_zero]; exact List.sum_nonneg fun x hx => by obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx; exact nn 0 r hr
    · have n0 := norm_pos_iff.2 hk
      have := hmin (show ‖k‖⁻¹ • k ∈ Metric.sphere (0 : ℝ × (Fin p → ℝ)) 1 by simp [norm_smul, n0.ne'])
      have := this.trans_eq (Hs _ k (inv_pos.2 n0).le)
      rw [inv_mul_eq_div, le_div_iff₀ n0] at this; exact this
  -- `G ≥ H` less a constant
  set W := (rows.map fun r => |(start r.row).toReal| + |(stop r.row).toReal|).sum with hW
  have low : ∀ k, H k - W ≤ G k := fun k => by
    rw [sub_le_iff_le_add, hG, hW, ← List.sum_map_add]
    refine List.sum_le_sum fun r _ => ?_
    have a := abs_nonneg ((start r.row).toReal); have b := abs_nonneg ((stop r.row).toReal)
    have a1 := neg_abs_le ((start r.row).toReal); have b1 := le_abs_self ((stop r.row).toReal)
    have m := le_max_left (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0
    refine max_le ?_ ?_
    · have : (if r.row.StartsInside then (start r.row).toReal - (k.1 + k.2 ⬝ᵥ r.z) else 0) ≤ missOf r.row (k.1 + k.2 ⬝ᵥ r.z) := le_max_left _ _
      split_ifs at this ⊢ <;> linarith
    · have : (if r.row.EndsInside then (k.1 + k.2 ⬝ᵥ r.z) - (stop r.row).toReal else 0) ≤ missOf r.row (k.1 + k.2 ⬝ᵥ r.z) := le_max_right _ _
      split_ifs at this ⊢ <;> linarith
  have G0 : ∀ k, 0 < G k := fun k => by
    by_contra hno
    push Not at hno
    have z : ∀ r ∈ rows, missOf r.row (k.1 + k.2 ⬝ᵥ r.z) ≤ 0 := fun r hr => by
      have := List.single_le_sum (l := rows.map fun r => max (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0) (fun x hx => by obtain ⟨r, _, rfl⟩ := List.mem_map.1 hx; exact le_max_right _ _) _ (List.mem_map.2 ⟨r, hr, rfl⟩)
      exact (le_max_left _ _).trans (this.trans hno)
    exact hr ⟨k, fun r hr => explained_of (h r hr) (hw r hr) (z r hr)⟩
  -- so it has a least value
  have coer : Tendsto G (cocompact _) atTop := by
    refine tendsto_atTop_mono (fun k => ?_) (tendsto_atTop_add_const_right _ (-W) ((tendsto_norm_cocompact_atTop (E := ℝ × (Fin p → ℝ))).const_mul_atTop d0))
    have := hd k; have := low k; linarith
  obtain ⟨k0, hk0⟩ := cG.exists_forall_le coer
  have len : 0 < (rows.length : ℝ) := by exact_mod_cast List.length_pos_iff.2 ne
  refine ⟨G k0 / rows.length, div_pos (G0 k0) len, fun k => ?_⟩
  by_contra hno
  push Not at hno
  have lt : ∀ r ∈ rows, max (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0 < G k0 / rows.length := fun r hr => by
    refine max_lt ?_ (div_pos (G0 k0) len)
    by_contra hcon
    push Not at hcon
    exact hno r hr (misses_of (h r hr) (hw r hr) (div_pos (G0 k0) len) hcon)
  obtain ⟨r, hr'⟩ := List.exists_mem_of_ne_nil rows ne
  have := List.sum_lt_sum (l := rows) (fun r => max (missOf r.row (k.1 + k.2 ⬝ᵥ r.z)) 0) (fun _ => G k0 / rows.length) (fun r hr => (lt r hr).le) ⟨r, hr', lt r hr'⟩
  rw [List.map_const', List.sum_replicate, nsmul_eq_mul, mul_div_cancel₀ _ len.ne'] at this
  exact absurd (hk0 k) (not_le.2 this)

/-- **Theorem 7b (a)** of ph_one_curve.rst, second half: then the curve goes to minus infinity as the spread goes to 0. The bound of the row that is missed is `normal_missed`. -/
theorem narrow_falls (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) (hr : ¬NormalRuleExplains rows) : Tendsto (bestAtSpread (lineLik rows)) (𝓝[>] 0) atBot := by
  obtain ⟨δ, hδ, hmiss⟩ := normal_rules_miss h hw hs hr
  set N := (rows.map fun r => r.row.n).sum
  set K := (rows.map fun r => r.row.n * (1 / 2)).sum
  have fin : {r | r ∈ rows}.Finite := List.finite_toSet rows
  refine tendsto_atBot.2 fun M => ?_
  have all : ∀ᶠ σ in 𝓝[>] (0 : ℝ), ∀ r ∈ rows, roomBound σ r.row ≤ r.row.n * (1 / 2 - log σ) := (eventually_all_finite fin).2 fun r hr => roomBound_small (h r hr) (hw r hr)
  have one1 : ∀ᶠ σ in 𝓝[>] (0 : ℝ), ∀ r ∈ rows, r.row.StartsInside → missBound r.row.n (missRoom δ (start r.row - r.row.l)) σ - N * log σ ≤ M - K := (eventually_all_finite fin).2 fun r hr => by
    by_cases hin : r.row.StartsInside
    · obtain ⟨-, -, -, h1, -⟩ := legal_ends (h r hr) (hw r hr)
      filter_upwards [(missBound_falls (h r hr).1 (missRoom_spec hδ (EReal.sub_pos.2 (h1 hin).1)).1 N).eventually_le_atBot (M - K)] with σ hσ _ using hσ
    · exact Eventually.of_forall fun σ hin' => absurd hin' hin
  have one2 : ∀ᶠ σ in 𝓝[>] (0 : ℝ), ∀ r ∈ rows, r.row.EndsInside → missBound r.row.n (missRoom δ (r.row.r - stop r.row)) σ - N * log σ ≤ M - K := (eventually_all_finite fin).2 fun r hr => by
    by_cases hin : r.row.EndsInside
    · obtain ⟨-, -, -, -, h1⟩ := legal_ends (h r hr) (hw r hr)
      filter_upwards [(missBound_falls (h r hr).1 (missRoom_spec hδ (EReal.sub_pos.2 (h1 hin).1)).1 N).eventually_le_atBot (M - K)] with σ hσ _ using hσ
    · exact Eventually.of_forall fun σ hin' => absurd hin' hin
  filter_upwards [all, one1, one2, Ioc_mem_nhdsGT one_pos] with σ h1 h2 h3 hσ
  have s0 : 0 < σ := hσ.1
  have L := log_nonpos s0.le hσ.2
  refine ciSup_le fun k => ?_
  obtain ⟨r0, hr0, hm⟩ := hmiss k
  have each : ∀ r ∈ rows, r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) σ ≤ r.row.n * (1 / 2 - log σ) := fun r hr => (normal_no_more_than (h r hr) (hw r hr) s0 _).1.trans (h1 r hr)
  have row0 : r0.row.logLik (k.1 + k.2 ⬝ᵥ r0.z) σ ≤ r0.row.n * (1 / 2 - log σ) + (M - K + N * log σ) := by
    have nn : 0 ≤ r0.row.n * (1 / 2 - log σ) := mul_nonneg (h r0 hr0).1.le (by linarith)
    obtain ⟨m1, m2⟩ := normal_missed (h r0 hr0) (hw r0 hr0) s0 hδ (k.1 + k.2 ⬝ᵥ r0.z)
    rcases hm with ⟨a, b⟩ | ⟨a, b⟩
    · have := m1 a b; have := h2 r0 hr0 a; linarith
    · have := m2 a b; have := h3 r0 hr0 a; linarith
  have := list_one each hr0 row0
  have e : (rows.map fun r => r.row.n * (1 / 2 - log σ)).sum = K - N * log σ := by
    simp only [K, N, List.sum_map_mul_right]; ring
  rw [e] at this
  unfold lineLik; linarith

/-- **Theorem 7b (b)** of ph_one_curve.rst: if a rule explains every row and some row is an exact failure, the curve goes to infinity as the spread goes to 0, and there is no best answer. -/
theorem narrow_grows (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) (hr : NormalRuleExplains rows) (hx : ∃ r ∈ rows, ∃ y, r.row.seen = .at y) :
    Tendsto (bestAtSpread (lineLik rows)) (𝓝[>] 0) atTop ∧ ¬∃ σ k, IsNormalBest rows σ k := by
  classical
  obtain ⟨k, hk⟩ := hr
  obtain ⟨r0, hr0, y, hy⟩ := hx
  have ex : ∀ r : LineRowZ p, ∃ K, r ∈ rows → ∀ᶠ σ in 𝓝[>] 0, K ≤ r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) σ := fun r => by
    by_cases hr : r ∈ rows
    · obtain ⟨K, hK⟩ := (explained_stays (h r hr) (hw r hr) (hk r hr)).1; exact ⟨K, fun _ => hK⟩
    · exact ⟨0, fun h => absurd h hr⟩
  choose K hK using ex
  have all : ∀ᶠ σ in 𝓝[>] (0 : ℝ), ∀ r ∈ rows, K r ≤ r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) σ := (eventually_all_finite (List.finite_toSet rows)).2 fun r hr => hK r hr
  have lim : Tendsto (bestAtSpread (lineLik rows)) (𝓝[>] 0) atTop := by
    have P : √(2 * π) ≠ 0 := by positivity
    have t : Tendsto (fun σ : ℝ => ((rows.map K).sum - K r0 - r0.row.n * log √(2 * π)) + -r0.row.n * log σ) (𝓝[>] 0) atTop :=
      tendsto_atTop_add_const_left _ _ (tendsto_log_nhdsGT_zero.const_mul_atBot_of_neg (by linarith [(h r0 hr0).1]))
    refine tendsto_atTop_mono' _ ?_ t
    filter_upwards [all, self_mem_nhdsWithin] with σ hσ s0
    have s0 : 0 < σ := s0
    refine le_trans ?_ (le_curve h hs s0 k)
    have b := (explained_stays (h r0 hr0) (hw r0 hr0) (hk r0 hr0)).2 y hy σ s0
    rw [log_mul s0.ne' P] at b
    have := list_one (l := rows) (F := fun r => -r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) σ) (G := fun r => -K r) (fun r hr => neg_le_neg (hσ r hr)) hr0
      (A := K r0 + r0.row.n * (log σ + log √(2 * π))) (by linarith)
    have n1 : ∀ f : LineRowZ p → ℝ, (rows.map fun r => -f r).sum = -(rows.map f).sum := fun f => by
      have := List.sum_map_mul_left (l := rows) (f := f) (r := -1); simpa using this
    rw [n1, n1] at this
    unfold lineLik; linarith
  refine ⟨lim, fun hb => ?_⟩
  obtain ⟨σ, h0, hmax⟩ := (best_iff_curve h hs).1 hb
  obtain ⟨σ', h1, h2⟩ := ((lim.eventually_gt_atTop (bestAtSpread (lineLik rows) σ)).and self_mem_nhdsWithin).exists
  exact absurd (hmax σ' h2) (not_le.2 h1)

/-- **Theorem 7b (c)** of ph_one_curve.rst: if no row is an exact failure and a rule explains every row with room, the curve goes to 0 as the spread goes to 0, is below 0 at every spread, and there is no best answer. -/
theorem narrow_to_zero (h : ∀ r ∈ rows, r.row.Legal) (hs : LineNotSeparated rows) (hno : ∀ r ∈ rows, ∀ y, r.row.seen ≠ .at y) (hr : ∃ k : ℝ × (Fin p → ℝ), ∀ r ∈ rows, WithRoom (k.1 + k.2 ⬝ᵥ r.z) r.row) :
    Tendsto (bestAtSpread (lineLik rows)) (𝓝[>] 0) (𝓝 0) ∧ (∀ σ, 0 < σ → bestAtSpread (lineLik rows) σ < 0) ∧ ¬∃ σ k, IsNormalBest rows σ k := by
  have hw : ∀ r ∈ rows, Within r.row := fun r hr y hy => absurd hy (hno r hr y)
  obtain ⟨k, hk⟩ := hr
  -- some row says something
  obtain ⟨r0, hr0, hsay⟩ : ∃ r ∈ rows, r.row.Says := by
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, -⟩ := hs.fullRank 1 0 fun r hr hsay => absurd hsay (hcon r hr)
    exact one_ne_zero h1
  have neg : ∀ σ, 0 < σ → bestAtSpread (lineLik rows) σ < 0 := fun σ h0 => by
    obtain ⟨k', -, e⟩ := on_curve h hs h0
    rw [e]
    have le : ∀ r ∈ rows, r.row.logLik (k'.1 + k'.2 ⬝ᵥ r.z) σ ≤ 0 := fun r hr => by
      have := (normal_no_more_than (h r hr) (hw r hr) h0 (k'.1 + k'.2 ⬝ᵥ r.z)).1
      cases hy : r.row.seen with
      | «at» y => exact absurd hy (hno r hr y)
      | within a b => simpa [roomBound, hy] using this
    have := List.sum_lt_sum (l := rows) (fun r => r.row.logLik (k'.1 + k'.2 ⬝ᵥ r.z) σ) (fun _ => 0) le ⟨r0, hr0, (normal_no_more_than (h r0 hr0) (hw r0 hr0) h0 _).2 (hno r0 hr0) hsay⟩
    simpa [lineLik] using this
  have low : ∀ l : List (LineRowZ p), (∀ r ∈ l, r ∈ rows) → Tendsto (fun σ => (l.map fun r => r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) σ).sum) (𝓝[>] 0) (𝓝 0) := fun l => by
    induction l with
    | nil => intro _; simp
    | cons r l ih =>
      intro hl
      have := (room_tends (h r (hl r List.mem_cons_self)) (hno r (hl r List.mem_cons_self)) (hk r (hl r List.mem_cons_self))).add (ih fun r' hr' => hl r' (List.mem_cons_of_mem _ hr'))
      simpa only [List.map_cons, List.sum_cons, add_zero] using this
  have lim : Tendsto (bestAtSpread (lineLik rows)) (𝓝[>] 0) (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (low rows fun _ hr => hr) tendsto_const_nhds ?_ ?_
    · filter_upwards [self_mem_nhdsWithin] with σ s0 using le_curve h hs s0 k
    · filter_upwards [self_mem_nhdsWithin] with σ s0 using (neg σ s0).le
  refine ⟨lim, neg, fun hb => ?_⟩
  obtain ⟨σ, h0, hmax⟩ := (best_iff_curve h hs).1 hb
  obtain ⟨σ', h1, h2⟩ := ((lim.eventually_const_lt (neg σ h0)).and self_mem_nhdsWithin).exists
  exact absurd (hmax σ' h2) (not_le.2 h1)

/-- **Corollary 2** of ph_one_curve.rst, first half: let there be a curve, and let no rule explain every row. If some row with an open window is an exact failure or a range with two finite ends, there is a best answer. -/
theorem normal_best_exists (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) (hr : ¬NormalRuleExplains rows) (ho : ∃ r ∈ rows, OpenKnown r.row) : ∃ σ k, IsNormalBest rows σ k :=
  (best_iff_curve h hs).2 (highest_between h hs one_pos ((narrow_falls h hw hs hr).eventually_le_atBot _) (((wide_falls h hw).2 ho).eventually_le_atBot _))

end Surpyval.PhOneCurveNormalCurve

#print axioms Surpyval.PhOneCurveNormalCurve.wide_falls
#print axioms Surpyval.PhOneCurveNormalCurve.normal_rules_miss
#print axioms Surpyval.PhOneCurveNormalCurve.narrow_falls
#print axioms Surpyval.PhOneCurveNormalCurve.narrow_grows
#print axioms Surpyval.PhOneCurveNormalCurve.narrow_to_zero
#print axioms Surpyval.PhOneCurveNormalCurve.normal_best_exists
