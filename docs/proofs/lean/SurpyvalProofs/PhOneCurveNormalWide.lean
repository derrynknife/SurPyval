import SurpyvalProofs.PhOneCurveNormalCurve
import SurpyvalProofs.PhOneCurveNormalTilt

/-!
# The curve of a normal regression as the spread grows

Theorem 7a (b) and (c) and the second half of Corollary 2 of `docs/proofs/ph_one_curve.rst`: `wide_limit`, `wide_no_more`, `normal_best_exists_iff`.
-/

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.PhOneCurveNormalWide

open Surpyval.PhOneCurveNormalEnds Surpyval.PhOneCurveNormalRows Surpyval.PhOneCurveNormalCurve Surpyval.PhOneCurveNormalTilt

variable {p : ℕ} {rows : List (LineRowZ p)}

/-- `Σ L_i(x_i κ)` of Theorem 7a. (The numbers of units are in `limitRow`.) -/
noncomputable def limitSum (rows : List (LineRowZ p)) (k : ℝ × (Fin p → ℝ)) : EReal := (rows.map fun r => limitRow (k.1 + k.2 ⬝ᵥ r.z) r.row).sum

/-- `ℓ*(∞)` of Theorem 7a: the least number that no `Σ L_i(x_i κ)` is above. -/
noncomputable def limitCurve (rows : List (LineRowZ p)) : EReal := ⨆ k, limitSum rows k

/-- A vector with its length taken off. -/
noncomputable def unitOf (k : ℝ × (Fin p → ℝ)) : ℝ × (Fin p → ℝ) := ‖k‖⁻¹ • k

/-! ## Sums that may be minus infinity -/

lemma split_up {A B : EReal} (hA : A < ⊤) (hB : B < ⊤) {c : ℝ} (h : A + B < c) : ∃ a b : ℝ, A < a ∧ B < b ∧ a + b ≤ c := by
  induction A with
  | top => exact absurd hA (lt_irrefl _)
  | bot =>
    induction B with
    | top => exact absurd hB (lt_irrefl _)
    | bot => exact ⟨c, 0, EReal.bot_lt_coe _, EReal.bot_lt_coe _, by simp⟩
    | coe b => exact ⟨c - (b + 1), b + 1, EReal.bot_lt_coe _, EReal.coe_lt_coe_iff.2 (by linarith), by linarith⟩
  | coe a =>
    induction B with
    | top => exact absurd hB (lt_irrefl _)
    | bot => exact ⟨a + 1, c - (a + 1), EReal.coe_lt_coe_iff.2 (by linarith), EReal.bot_lt_coe _, by linarith⟩
    | coe b =>
      have h : a + b < c := by exact_mod_cast h
      exact ⟨a + (c - (a + b)) / 2, b + (c - (a + b)) / 2, EReal.coe_lt_coe_iff.2 (by linarith), EReal.coe_lt_coe_iff.2 (by linarith), by linarith⟩

lemma split_low {A B : EReal} (hA : A < ⊤) (hB : B < ⊤) {c : ℝ} (h : (c : EReal) < A + B) : ∃ a b : ℝ, (a : EReal) < A ∧ (b : EReal) < B ∧ c ≤ a + b := by
  induction A with
  | top => exact absurd hA (lt_irrefl _)
  | bot => rw [EReal.bot_add] at h; exact absurd h not_lt_bot
  | coe a =>
    induction B with
    | top => exact absurd hB (lt_irrefl _)
    | bot => rw [EReal.add_bot] at h; exact absurd h not_lt_bot
    | coe b =>
      have h : c < a + b := by exact_mod_cast h
      exact ⟨a - (a + b - c) / 2, b - (a + b - c) / 2, EReal.coe_lt_coe_iff.2 (by linarith), EReal.coe_lt_coe_iff.2 (by linarith), by linarith⟩

lemma sum_lt_top {α : Type*} (l : List α) {L : α → EReal} (h : ∀ x ∈ l, L x < ⊤) : (l.map L).sum < ⊤ := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact EReal.add_lt_top (h x List.mem_cons_self).ne (ih fun y hy => h y (List.mem_cons_of_mem _ hy)).ne

lemma sum_up {α β : Type*} {F : Filter β} {f : α → β → ℝ} {L : α → EReal} (l : List α) (h1 : ∀ x ∈ l, L x < ⊤) (h2 : ∀ x ∈ l, ∀ c : ℝ, L x < c → ∀ᶠ q in F, f x q ≤ c) :
    ∀ c : ℝ, (l.map L).sum < c → ∀ᶠ q in F, (l.map fun x => f x q).sum ≤ c := by
  induction l with
  | nil => intro c hc; have hc : 0 < c := by simpa using hc
           exact Eventually.of_forall fun q => by simpa using hc.le
  | cons x l ih =>
    intro c hc
    simp only [List.map_cons, List.sum_cons] at hc ⊢
    have t := fun y hy => h1 y (List.mem_cons_of_mem x hy)
    obtain ⟨a, b, ha, hb, hab⟩ := split_up (h1 x List.mem_cons_self) (sum_lt_top l t) hc
    filter_upwards [h2 x List.mem_cons_self a ha, ih t (fun y hy => h2 y (List.mem_cons_of_mem _ hy)) b hb] with q q1 q2
    linarith

lemma sum_low {α β : Type*} {F : Filter β} {f : α → β → ℝ} {L : α → EReal} (l : List α) (h1 : ∀ x ∈ l, L x < ⊤) (h2 : ∀ x ∈ l, ∀ c : ℝ, (c : EReal) < L x → ∀ᶠ q in F, c ≤ f x q) :
    ∀ c : ℝ, (c : EReal) < (l.map L).sum → ∀ᶠ q in F, c ≤ (l.map fun x => f x q).sum := by
  induction l with
  | nil => intro c hc; have hc : c < 0 := by simpa using hc
           exact Eventually.of_forall fun q => by simpa using hc.le
  | cons x l ih =>
    intro c hc
    simp only [List.map_cons, List.sum_cons] at hc ⊢
    have t := fun y hy => h1 y (List.mem_cons_of_mem x hy)
    obtain ⟨a, b, ha, hb, hab⟩ := split_low (h1 x List.mem_cons_self) (sum_lt_top l t) hc
    filter_upwards [h2 x List.mem_cons_self a ha, ih t (fun y hy => h2 y (List.mem_cons_of_mem _ hy)) b hb] with q q1 q2
    linarith

/-! ## Every member at a large spread -/

/-- `1 / (2σ²)` goes to 0 from above. -/
lemma v_tends : Tendsto (fun σ : ℝ => 1 / (2 * σ ^ 2)) atTop (𝓝[>] 0) := by
  refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
  · have : Tendsto (fun σ : ℝ => 2 * σ ^ 2) atTop atTop := (tendsto_pow_atTop two_ne_zero).const_mul_atTop two_pos
    exact (tendsto_inv_atTop_zero.comp this).congr fun σ => (one_div _).symm
  · filter_upwards [eventually_gt_atTop 0] with σ hσ
    exact mem_Ioi.2 (by positivity)

/-- The log-likelihood in `v` and `κ = c / σ²`. -/
noncomputable def tiltLik (rows : List (LineRowZ p)) (v : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ := (rows.map fun r => tiltRow v (k.1 + k.2 ⬝ᵥ r.z) r.row).sum

lemma tiltLik_eq (h : ∀ r ∈ rows, r.row.Legal) {σ : ℝ} (hs : 0 < σ) (k : ℝ × (Fin p → ℝ)) : lineLik rows σ (σ ^ 2 • k) = tiltLik rows (1 / (2 * σ ^ 2)) k := by
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  rw [← tiltRow_eq (h r hr) hs]
  congr 1
  simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring

lemma plane_continuous (z : Fin p → ℝ) : Continuous fun k : ℝ × (Fin p → ℝ) => k.1 + k.2 ⬝ᵥ z := by unfold dotProduct; fun_prop

lemma plane_tends {α : Type*} {F : Filter α} {f : α → ℝ × (Fin p → ℝ)} {k : ℝ × (Fin p → ℝ)} (z : Fin p → ℝ) (h : Tendsto f F (𝓝 k)) : Tendsto (fun q => (f q).1 + (f q).2 ⬝ᵥ z) F (𝓝 (k.1 + k.2 ⬝ᵥ z)) :=
  ((plane_continuous z).tendsto k).comp h

/-- No row grows without a bound: for `v` up to a half it is at most the bound of Lemma 3 at the spread 1. -/
lemma row_bounded {row : LineRow} (h : row.Legal) (hw : Within row) {v : ℝ} (hv : 0 < v) (hv1 : v ≤ 1 / 2) (η : ℝ) : tiltRow v η row ≤ roomBound 1 row := by
  set σ := √(1 / (2 * v)) with hσ
  have s0 : 0 < σ := sqrt_pos.2 (by positivity)
  have s2 : σ ^ 2 = 1 / (2 * v) := sq_sqrt (by positivity)
  have e : 1 / (2 * σ ^ 2) = v := by rw [s2]; field_simp
  have s1 : 1 ≤ σ := by
    refine (one_le_sq_iff₀ s0.le).1 ?_
    rw [s2, le_div_iff₀ (by positivity)]; linarith
  rw [← e, ← tiltRow_eq h s0]
  exact (normal_no_more_than h hw s0 _).1.trans (roomBound_anti h hw (mem_Ioi.2 one_pos) s0 s1)

/-- Along points that come to one, at a large spread. -/
lemma near_up (h : ∀ r ∈ rows, r.row.Legal) {c : ℝ} (hc : limitCurve rows < c) {α : Type*} {U : Filter α} {v : α → ℝ} {k : α → ℝ × (Fin p → ℝ)} (tv : Tendsto v U (𝓝[>] 0)) {k0 : ℝ × (Fin p → ℝ)} (tk : Tendsto k U (𝓝 k0)) :
    ∀ᶠ q in U, tiltLik rows (v q) (k q) ≤ c := by
  have at0 : limitSum rows k0 < c := (le_iSup (limitSum rows) k0).trans_lt hc
  unfold limitSum at at0
  unfold tiltLik
  refine sum_up (F := U) (f := fun (r : LineRowZ p) q => tiltRow (v q) ((k q).1 + (k q).2 ⬝ᵥ r.z) r.row) (L := fun r : LineRowZ p => limitRow (k0.1 + k0.2 ⬝ᵥ r.z) r.row) rows (fun r _ => limitRow_lt _ _) (fun r hr c' hc' => ?_) c at0
  have t2 : Tendsto (fun q => (k q).1 + (k q).2 ⬝ᵥ r.z) U (𝓝 (k0.1 + k0.2 ⬝ᵥ r.z)) := plane_tends r.z tk
  exact (tv.prodMk t2).eventually (row_up (h r hr) hc')

/-- Along points that go off in a direction, at a large spread. -/
lemma far_up (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) (c : ℝ) {α : Type*} {U : Filter α} {v : α → ℝ} {k : α → ℝ × (Fin p → ℝ)} (tv : Tendsto v U (𝓝[>] 0))
    (tn : Tendsto (fun q => ‖(k q)‖) U atTop) {d : ℝ × (Fin p → ℝ)} (d0 : d ≠ 0) (tD : Tendsto (fun q => unitOf (k q)) U (𝓝 d)) : ∀ᶠ q in U, tiltLik rows (v q) (k q) ≤ c := by
  unfold tiltLik
  obtain ⟨r0, hr0, hbad⟩ : ∃ r ∈ rows, (r.row.StartsInside ∧ d.1 + d.2 ⬝ᵥ r.z < 0) ∨ (r.row.EndsInside ∧ 0 < d.1 + d.2 ⬝ᵥ r.z) := by
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hs d.1 d.2 fun r hrr => hcon r hrr
    exact d0 (Prod.ext h1 h2)
  have tz : Tendsto (fun q => (unitOf (k q)).1 + (unitOf (k q)).2 ⬝ᵥ r0.z) U (𝓝 (d.1 + d.2 ⬝ᵥ r0.z)) := plane_tends r0.z tD
  have eq : ∀ᶠ q in U, ‖(k q)‖ * ((unitOf (k q)).1 + (unitOf (k q)).2 ⬝ᵥ r0.z) = (k q).1 + (k q).2 ⬝ᵥ r0.z := by
    filter_upwards [tn.eventually_gt_atTop 0] with q hq
    simp only [unitOf, Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]
    field_simp
  have small : ∀ᶠ q in U, (v q) ∈ Ioc (0 : ℝ) (1 / 2) := tv.eventually (Ioc_mem_nhdsGT (by norm_num))
  have lost : ∀ M : ℝ, ∀ᶠ q in U, tiltRow (v q) ((k q).1 + (k q).2 ⬝ᵥ r0.z) r0.row ≤ M := fun M => by
    obtain ⟨L1, L2⟩ := row_lost (h r0 hr0) (hw r0 hr0) M
    rcases hbad with ⟨hin, hneg⟩ | ⟨hin, hpos⟩
    · obtain ⟨T, hT⟩ := L2 hin
      have t := tn.atTop_mul_neg hneg tz
      filter_upwards [t.eventually_le_atBot (-T), eq, small] with q q1 q2 q3
      rw [q2] at q1
      exact hT (v q) ⟨q3.1, q3.2.trans (by norm_num)⟩ _ q1
    · obtain ⟨T, hT⟩ := L1 hin
      have t := tn.atTop_mul_pos hpos tz
      filter_upwards [t.eventually_ge_atTop T, eq, small] with q q1 q2 q3
      rw [q2] at q1
      exact hT (v q) ⟨q3.1, q3.2.trans (by norm_num)⟩ _ q1
  set K := (rows.map fun r => roomBound 1 r.row).sum
  filter_upwards [lost (roomBound 1 r0.row + (c - K)), small] with q q1 q2
  have := list_one (F := fun r : LineRowZ p => tiltRow (v q) ((k q).1 + (k q).2 ⬝ᵥ r.z) r.row) (G := fun r : LineRowZ p => roomBound 1 r.row) (fun r hr => row_bounded (h r hr) (hw r hr) q2.1 q2.2 _) hr0 q1
  linarith

/-- Along an ultrafilter the points do the one or the other. -/
lemma ultra_up (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) {c : ℝ} (hc : limitCurve rows < c) {α : Type*} (U : Ultrafilter α) {v : α → ℝ} {k : α → ℝ × (Fin p → ℝ)}
    (tv : Tendsto v (U : Filter α) (𝓝[>] 0)) : ∀ᶠ q in (U : Filter α), tiltLik rows (v q) (k q) ≤ c := by
  by_cases hb : ∃ R : ℝ, ∀ᶠ q in (U : Filter α), ‖(k q)‖ ≤ R
  · obtain ⟨R, hR⟩ := hb
    have ball : ∀ᶠ q in (U : Filter α), (k q) ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R := by
      filter_upwards [hR] with q hq; rwa [mem_closedBall_zero_iff]
    obtain ⟨k0, -, hk0⟩ := (isCompact_closedBall (0 : ℝ × (Fin p → ℝ)) R).ultrafilter_le_nhds (U.map k) (le_principal_iff.2 ball)
    exact near_up h hc tv hk0
  · push Not at hb
    have unit : ∀ᶠ q in (U : Filter α), unitOf (k q) ∈ Metric.sphere (0 : ℝ × (Fin p → ℝ)) 1 := by
      filter_upwards [hb 0] with q hq
      rw [mem_sphere_zero_iff_norm, unitOf, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hq.ne']
    obtain ⟨d, hd, hd'⟩ := (isCompact_sphere (0 : ℝ × (Fin p → ℝ)) 1).ultrafilter_le_nhds (U.map fun q => unitOf (k q)) (le_principal_iff.2 unit)
    have d0 : d ≠ 0 := by rintro rfl; rw [mem_sphere_zero_iff_norm, norm_zero] at hd; exact zero_ne_one hd
    exact far_up h hw hs c tv (tendsto_atTop.2 fun R => (hb R).mono fun q hq => hq.le) d0 hd'

/-- At a large spread no member is above a number that is above the limit. -/
lemma members_up (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) {c : ℝ} (hc : limitCurve rows < c) :
    ∀ᶠ v in 𝓝[>] (0 : ℝ), ∀ k, tiltLik rows v k ≤ c := by
  by_contra hno
  rw [Filter.not_eventually] at hno
  set A : Set (ℝ × (ℝ × (Fin p → ℝ))) := {q | c < tiltLik rows q.1 q.2}
  set F : Filter (ℝ × (ℝ × (Fin p → ℝ))) := comap Prod.fst (𝓝[>] 0) ⊓ 𝓟 A
  have ne : F.NeBot := by
    refine inf_principal_neBot_iff.2 fun U hU => ?_
    obtain ⟨V, hV, hVU⟩ := hU
    obtain ⟨v, h1, h2⟩ := (hno.and_eventually hV).exists
    push Not at h1
    obtain ⟨k, hk⟩ := h1
    exact ⟨(v, k), hVU h2, hk⟩
  set U := Ultrafilter.of F
  have UF : (U : Filter _) ≤ F := Ultrafilter.of_le F
  have tv : Tendsto Prod.fst (U : Filter (ℝ × (ℝ × (Fin p → ℝ)))) (𝓝[>] 0) := tendsto_comap.mono_left (UF.trans inf_le_left)
  have inA : ∀ᶠ q : ℝ × (ℝ × (Fin p → ℝ)) in (U : Filter _), c < tiltLik rows q.1 q.2 := (UF.trans inf_le_right) (mem_principal_self A)
  obtain ⟨q, h1, h2⟩ := (inA.and (ultra_up h hw hs hc U tv)).exists
  exact absurd h1 (not_lt.2 h2)

lemma curve_up (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) {c : ℝ} (hc : limitCurve rows < c) :
    ∀ᶠ σ in atTop, bestAtSpread (lineLik rows) σ ≤ c := by
  filter_upwards [v_tends.eventually (members_up h hw hs hc), eventually_gt_atTop 0] with σ hσ s0
  refine ciSup_le fun k => ?_
  have := hσ ((σ ^ 2)⁻¹ • k)
  rwa [← tiltLik_eq h s0, smul_smul, mul_inv_cancel₀ (by positivity), one_smul] at this

/-- **Theorem 7a (c)** of ph_one_curve.rst, and half of (b): in any windows, open ones too, the curve has no limit point above `ℓ*(∞)` as the spread grows. What `L` is for a row with an open window is said by `limit_open`. -/
theorem wide_no_more (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) :
    limsup (fun σ => (bestAtSpread (lineLik rows) σ : EReal)) atTop ≤ limitCurve rows := by
  by_contra hno
  obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 (not_le.1 hno)
  refine absurd h2 (not_lt.2 (limsup_le_of_le ?_ ?_))
  · exact isCobounded_le_of_bot
  · filter_upwards [curve_up h hw hs h1] with σ hσ using EReal.coe_le_coe_iff.2 hσ

/-- **Theorem 7a (b)** of ph_one_curve.rst: if no window is open, the curve goes to `ℓ*(∞)` as the spread grows. That can be minus infinity. -/
theorem wide_limit (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) (ho : ∀ r ∈ rows, ¬(r.row.l = ⊥ ∧ r.row.r = ⊤)) :
    Tendsto (fun σ => (bestAtSpread (lineLik rows) σ : EReal)) atTop (𝓝 (limitCurve rows)) := by
  refine tendsto_order.2 ⟨fun a ha => ?_, fun a ha => ?_⟩
  · obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 ha
    obtain ⟨k, hk⟩ := lt_iSup_iff.1 h2
    have low : ∀ᶠ v in 𝓝[>] (0 : ℝ), c ≤ tiltLik rows v k :=
      sum_low (f := fun (r : LineRowZ p) v => tiltRow v (k.1 + k.2 ⬝ᵥ r.z) r.row) (L := fun r : LineRowZ p => limitRow (k.1 + k.2 ⬝ᵥ r.z) r.row) rows (fun r _ => limitRow_lt _ _) (fun r hr c' hc' =>
        ((tendsto_id : Tendsto id (𝓝[>] (0 : ℝ)) _).prodMk (tendsto_const_nhds (x := k.1 + k.2 ⬝ᵥ r.z))).eventually (row_low (h r hr) (ho r hr) hc')) c hk
    filter_upwards [v_tends.eventually low, eventually_gt_atTop 0] with σ hσ s0
    rw [← tiltLik_eq h s0] at hσ
    exact h1.trans_le (EReal.coe_le_coe_iff.2 (hσ.trans (le_curve h hs s0 _)))
  · obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 ha
    filter_upwards [curve_up h hw hs h1] with σ hσ using (EReal.coe_le_coe_iff.2 hσ).trans_lt h2

/-- **Corollary 2** of ph_one_curve.rst, second half: let there be a curve, let no rule explain every row, and let no window be open. Then there is a best answer if and only if the curve is at least `ℓ*(∞)` at some spread. -/
theorem normal_best_exists_iff (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, Within r.row) (hs : LineNotSeparated rows) (hr : ¬NormalRuleExplains rows) (ho : ∀ r ∈ rows, ¬(r.row.l = ⊥ ∧ r.row.r = ⊤)) :
    (∃ σ k, IsNormalBest rows σ k) ↔ ∃ σ, 0 < σ ∧ limitCurve rows ≤ (bestAtSpread (lineLik rows) σ : EReal) := by
  have lim := wide_limit h hw hs ho
  rw [best_iff_curve h hs]
  constructor
  · rintro ⟨σ, h0, hmax⟩
    refine ⟨σ, h0, le_of_tendsto lim ?_⟩
    filter_upwards [eventually_gt_atTop 0] with σ' h' using EReal.coe_le_coe_iff.2 (hmax σ' h')
  · rintro ⟨σ, h0, hle⟩
    by_cases hlt : ∃ σ, 0 < σ ∧ limitCurve rows < (bestAtSpread (lineLik rows) σ : EReal)
    · obtain ⟨σ₀, h1, h2⟩ := hlt
      refine highest_between h hs h1 ((narrow_falls h hw hs hr).eventually_le_atBot _) ?_
      filter_upwards [lim.eventually_lt_const h2] with σ' h' using (EReal.coe_lt_coe_iff.1 h').le
    · push Not at hlt
      exact ⟨σ, h0, fun σ' h' => EReal.coe_le_coe_iff.1 ((hlt σ' h').trans hle)⟩

end Surpyval.PhOneCurveNormalWide

#print axioms Surpyval.PhOneCurveNormalWide.wide_no_more
#print axioms Surpyval.PhOneCurveNormalWide.wide_limit
#print axioms Surpyval.PhOneCurveNormalWide.normal_best_exists_iff
