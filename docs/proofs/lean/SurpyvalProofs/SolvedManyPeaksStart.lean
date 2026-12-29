import SurpyvalProofs.SolvedManyPeaksRate
import SurpyvalProofs.LimitRows

/-!
# The ceiling below the lower end

The small shapes of Lemma 5 of `docs/proofs/solved_many_peaks.rst`, for the rows of a Weibull with (D). `lowerCeiling rows v` is the least that
Theorem 11 (a) of the counting page shows for the shapes in `(0, v]` (`LowerBound`): a rate that is held, `θ` itself or `θ b`, a bound of
the log-likelihood at it, and what a better rate adds by any of the ways of Lemma 4.

* `lower_above`: no value on `(0, v]` is above it.
* `lower_tends`: as `v` goes to 0 its upper limit is not above that of `ℓ*`.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksStart

open SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRate

variable {rows : List Row} {row : Row}

/-- The factor `k` of the hazard with a rate held: `θ` itself, for `k = θ b`, or `θ b`, for a `k` that is held. -/
noncomputable def heldRate (own : Bool) (c b : ℝ) : ℝ := if own then c * b else c

lemma heldRate_pos {own : Bool} {c b : ℝ} (hc : 0 < c) (hb : 0 < b) : 0 < heldRate own c b := by
  unfold heldRate; split <;> positivity

/-- The row says no more than that its unit was found failed, watched from the start: it adds at most 0. -/
def _root_.Surpyval.Row.FoundOnly (row : Row) : Prop := row.l = 0 ∧ row.aliveAt = 0

open Classical in
/-- The rows without those. -/
noncomputable def others (rows : List Row) : List Row := rows.filter fun row => ¬Row.FoundOnly row

/-- What Theorem 11 (a) of the counting page shows on `(0, v]`, a number `V`: the log-likelihood at the held rate is at most `W`, and a better rate adds at most `add`, by any of the ways of Lemma 4. Rows that add at most 0 (`Row.FoundOnly`) may be left
out. -/
def LowerBound (rows : List Row) (v V : ℝ) : Prop :=
  ∃ (some : List Row) (own : Bool) (c W add : ℝ), (some = rows ∨ some = others rows) ∧ 0 < c ∧ (∀ b ∈ Ioc 0 v, (sumRows some fun row => row.valueAt b (heldRate own c b)) ≤ W) ∧ Adds some (Ioc 0 v) (heldRate own c) add ∧ V = W + add

/-- The ceiling below the lower end: the least of these numbers, and none (infinite) where there is none. -/
noncomputable def lowerCeiling (rows : List Row) (v : ℝ) : EReal := sInf {V | ∃ V' : ℝ, LowerBound rows v V' ∧ V = V'}

lemma highest_le (h : ∀ row ∈ rows, row.Legal) {b V : ℝ} (hb : 0 < b) (hV : ∀ k, 0 < k → (sumRows rows fun row => row.valueAt b k) ≤ V) :
    highest rows b ≤ V := by
  refine csSup_le ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ ?_
  rintro _ ⟨alpha, ha, rfl⟩
  have hk : 0 < b * alpha ^ (-b) := mul_pos hb (rpow_pos_of_pos ha _)
  have e := logLik_sumRows h hb hk
  rw [rateLik, mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb] at e
  change logLik rows alpha b ≤ V
  rw [e]; exact hV _ hk

lemma foundOnly_adds (h : row.Legal) (hf : Row.FoundOnly row) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : row.valueAt b k ≤ 0 := by
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts h
  obtain ⟨h1, h2⟩ := hf
  have ex : row.exact = 0 := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact absurd h.2.2.1 (by have : l = 0 := h1; have : x = 0 := h2; simp_all)
    | running x => rfl
    | failedBy x => rfl
    | failedBetween a b => rfl
  have gr : row.goneBy ≤ row.r := by
    rcases hkind with ⟨h₁, -⟩ | ⟨-, h₂⟩
    · rw [h₁] at ex; exact absurd ex one_ne_zero
    · exact h₂
  unfold Row.valueAt
  refine mul_nonpos_of_nonneg_of_nonpos hn.le ?_
  have z0 : hazSize row.l row.aliveAt b = 0 := by rw [h1, h2]; simp [hazSize]
  rw [ex, z0]
  rw [h2] at hag ⊢
  rw [h1] at hlr ⊢
  generalize row.goneBy = q at *
  generalize row.r = r at *
  have size : ∀ {x : ℝ}, 0 < x → 0 < k * hazSize 0 x b := fun hx => mul_pos hk (hazSize_pos le_rfl hx hb)
  have neg : ∀ {x : ℝ}, 0 < x → 0 < 1 - exp (-(k * hazSize 0 x b)) := fun hx => sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (size hx)))
  induction r with
  | top =>
    induction q with
    | top => simp [onEnd]
    | coe q =>
      have q0 : 0 < q := WithTop.coe_lt_coe.mp hag
      have := log_nonpos (neg q0).le (by linarith [exp_pos (-(k * hazSize 0 q b))])
      simp only [onEnd]; linarith
  | coe r =>
    induction q with
    | top => exact absurd gr (not_le.mpr (WithTop.coe_lt_top r))
    | coe q =>
      have q0 : 0 < q := WithTop.coe_lt_coe.mp hag
      have qr : q ≤ r := WithTop.coe_le_coe.mp gr
      have m : k * hazSize 0 q b ≤ k * hazSize 0 r b := by
        refine mul_le_mul_of_nonneg_left ?_ hk.le
        unfold hazSize
        have := rpow_le_rpow q0.le qr hb.le
        gcongr
      have := log_le_log (neg q0) (show 1 - exp (-(k * hazSize 0 q b)) ≤ 1 - exp (-(k * hazSize 0 r b)) by have := exp_le_exp.mpr (neg_le_neg m); linarith)
      simp only [onEnd]; linarith

lemma others_above (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : (sumRows rows fun row => row.valueAt b k) ≤ sumRows (others rows) fun row => row.valueAt b k := by
  classical
  unfold others
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    have ih := ih fun row hr => h row (List.mem_cons_of_mem _ hr)
    by_cases hf : Row.FoundOnly r
    · have := foundOnly_adds (h r List.mem_cons_self) hf hb hk
      rw [List.filter_cons_of_neg (by simpa using hf)]
      simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢; linarith
    · rw [List.filter_cons_of_pos (by simpa using hf)]
      simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢; linarith

/-- **Lemma 5** of solved_many_peaks.rst, the lower end: `E₀(v)` is not below `ℓ*` on `(0, v]`. -/
theorem lower_above (h : ∀ row ∈ rows, row.Legal) {v b : ℝ} (hb : 0 < b) (hbv : b ≤ v) : (highest rows b : EReal) ≤ lowerCeiling rows v := by
  refine le_sInf ?_
  rintro _ ⟨V, ⟨some, own, c, W, add, hsome, hc, hW, hadd, rfl⟩, rfl⟩
  refine EReal.coe_le_coe_iff.mpr (highest_le h hb fun k hk => ?_)
  have hr := heldRate_pos (own := own) hc hb
  have hs : ∀ row ∈ some, row.Legal := by
    rcases hsome with rfl | rfl
    · exact h
    · exact fun row hr => h row (List.mem_of_mem_filter hr)
  have up : (sumRows rows fun row => row.valueAt b k) ≤ sumRows some fun row => row.valueAt b k := by
    rcases hsome with rfl | rfl
    · exact le_rfl
    · exact others_above h hb hk
  have := adds_above hs hadd ⟨hb, hbv⟩ hb hr hk
  linarith [hW b ⟨hb, hbv⟩]

/-! ## The slopes as the shape goes to 0 -/

/-- the hazards of a row, before, in the range and in the window, with their limits as `b` goes to 0 -/
lemma eta_const {z : ℝ → ℝ} {c : ℝ} (h : Tendsto z (𝓝[>] 0) (𝓝 c)) (hc : 0 < c) : Tendsto (fun b => etaOf (z b)) (𝓝[>] 0) (𝓝 (etaOf c)) :=
  ((hasDeriv_etaOf hc).continuousAt.tendsto).comp h

lemma power_one {q : ℝ} (hq : 0 < q) : Tendsto (fun b : ℝ => q ^ b) (𝓝[>] 0) (𝓝 1) := by
  have : ContinuousAt (fun b : ℝ => q ^ b) 0 := continuousAt_const_rpow hq.ne'
  simpa using this.tendsto.mono_left nhdsWithin_le_nhds

/-- With the rate itself held a stretch from the age 0 has the hazard `θ` in the limit, and any other none. -/
lemma own_hazard {c p q : ℝ} (hc : 0 < c) (hp : 0 ≤ p) (hpq : p < q) :
    Tendsto (fun b => c * b * hazSize p q b) (𝓝[>] 0) (𝓝 (if p = 0 then c else 0)) ∧
      Tendsto (fun b => etaOf (c * b * hazSize p q b)) (𝓝[>] 0) (𝓝 (if p = 0 then etaOf c else 1)) := by
  have hq := hp.trans_lt hpq
  have e : (fun b => c * (q ^ b - p ^ b)) =ᶠ[𝓝[>] 0] fun b => c * b * hazSize p q b := by
    filter_upwards [self_mem_nhdsWithin] with b hb
    have : (0:ℝ) < b := hb
    unfold hazSize; field_simp
  rcases hp.eq_or_lt with rfl | hp
  · have h₁ : Tendsto (fun b => c * b * hazSize 0 q b) (𝓝[>] 0) (𝓝 c) := by
      refine Tendsto.congr' e ?_
      have h₂ : Tendsto (fun b : ℝ => c * q ^ b) (𝓝[>] 0) (𝓝 (c * 1)) := (power_one hq).const_mul c
      rw [mul_one] at h₂
      refine h₂.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with b hb
      rw [zero_rpow (ne_of_gt hb), sub_zero]
    simp only [ite_true]
    exact ⟨h₁, eta_const h₁ hc⟩
  · have h₁ : Tendsto (fun b => c * b * hazSize p q b) (𝓝[>] 0) (𝓝 0) := by
      refine Tendsto.congr' e ?_
      simpa using ((power_one hq).sub (power_one hp)).const_mul c
    simp only [hp.ne', ite_false]
    refine ⟨h₁, eta_one.comp (tendsto_nhdsWithin_iff.mpr ⟨h₁, ?_⟩)⟩
    filter_upwards [self_mem_nhdsWithin] with b hb
    exact mul_pos (mul_pos hc hb) (hazSize_pos hp.le hpq hb)

/-- With `k` held a stretch from the age 0 has a hazard without end, and any other that of its length on the log age. -/
lemma other_hazard {c p q : ℝ} (hc : 0 < c) (hp : 0 ≤ p) (hpq : p < q) :
    (0 < p → Tendsto (fun b => c * hazSize p q b) (𝓝[>] 0) (𝓝 (c * (log q - log p)))) ∧
      Tendsto (fun b => etaOf (c * hazSize p q b)) (𝓝[>] 0) (𝓝 (if p = 0 then 0 else etaOf (c * (log q - log p)))) := by
  have hq := hp.trans_lt hpq
  have h₁ : 0 < p → Tendsto (fun b => c * hazSize p q b) (𝓝[>] 0) (𝓝 (c * (log q - log p))) := fun hp0 => by
    have := (cum_tendsto (U := 𝓝[>] (0:ℝ)) (b := fun b => b) (b0 := 0) (x := p) (y := q) (tendsto_id.mono_left nhdsWithin_le_nhds) hp hpq.le le_rfl (Or.inl hp0)).const_mul c
    simp only [cum, ite_true] at this
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb
    simp only [ne_of_gt (show (0:ℝ) < b from hb), ite_false, hazSize]
  refine ⟨h₁, ?_⟩
  rcases hp.eq_or_lt with rfl | hp0
  · simp only [ite_true]
    refine eta_far.comp ?_
    have h₂ : Tendsto (fun b : ℝ => c * q ^ b) (𝓝[>] 0) (𝓝 (c * 1)) := (power_one hq).const_mul c
    have h₃ := h₂.pos_mul_atTop (by linarith) tendsto_inv_nhdsGT_zero
    refine h₃.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb
    rw [hazSize, zero_rpow (ne_of_gt hb), sub_zero]; ring
  · simp only [hp0.ne', ite_false]
    exact eta_const (h₁ hp0) (mul_pos hc (sub_pos.mpr (log_lt_log hp0 hpq)))

/-- The slope in the log of the rate that a row adds, in the limit of the shape 0. -/
noncomputable def Row.slopeNear0 (own : Bool) (c : ℝ) (row : Row) : ℝ :=
  if own then row.n * (row.exact - (if row.l = 0 ∧ row.aliveAt ≠ 0 then c else 0) + onEnd (fun _ => if row.aliveAt = 0 then etaOf c else 1) row.goneBy -
      onEnd (fun _ => if row.l = 0 then etaOf c else 1) row.r)
  else row.n * (row.exact - c * (if row.l = 0 then 0 else log row.aliveAt - log row.l) +
      onEnd (fun q => if row.aliveAt = 0 then 0 else etaOf (c * (log q - log row.aliveAt))) row.goneBy -
      onEnd (fun r => if row.l = 0 then 0 else etaOf (c * (log r - log row.l))) row.r)

/-- Some unit was watched from the start and running at some age. -/
def RanFromStart (rows : List Row) : Prop := ∃ row ∈ rows, row.l = 0 ∧ row.aliveAt ≠ 0

lemma slope_near0 (h : row.Legal) {own : Bool} (ho : own = false → row.l = 0 → row.aliveAt = 0) {c : ℝ} (hc : 0 < c) :
    Tendsto (fun b => row.inRate b (heldRate own c b)) (𝓝[>] 0) (𝓝 (Row.slopeNear0 own c row)) := by
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts h
  have ha := hl.trans hla
  cases own with
  | true =>
    simp only [heldRate, Row.slopeNear0, ite_true]
    refine Tendsto.const_mul _ (((tendsto_const_nhds.sub ?_).add ?_).sub ?_)
    · rcases hla.eq_or_lt with e | hlt
      · have : ¬(row.l = 0 ∧ row.aliveAt ≠ 0) := by rw [← e]; tauto
        have h0 : (fun b => c * b * hazSize row.l row.aliveAt b) = fun _ => 0 := by funext b; simp [← e, hazSize]
        rw [h0, ite_eq_right this]; exact tendsto_const_nhds
      · have := (own_hazard hc hl hlt).1
        have hne : row.aliveAt ≠ 0 := (hl.trans_lt hlt).ne'
        simpa [hne] using this
    · exact tendsto_onEnd fun q hq => (own_hazard hc ha (WithTop.coe_lt_coe.mp (hq ▸ hag))).2
    · exact tendsto_onEnd fun r hr => (own_hazard hc hl (WithTop.coe_lt_coe.mp (hr ▸ hlr))).2
  | false =>
    simp only [heldRate, Row.slopeNear0, Bool.false_eq_true, ite_false]
    refine Tendsto.const_mul _ (((tendsto_const_nhds.sub ?_).add ?_).sub ?_)
    · rcases hla.eq_or_lt with e | hlt
      · simp only [← e, hazSize, sub_self, zero_div, mul_zero, ite_self]
        exact tendsto_const_nhds
      · have hl0 : row.l ≠ 0 := fun h0 => by have := ho rfl h0; rw [h0, this] at hlt; exact lt_irrefl _ hlt
        simp only [hl0, ite_false]
        exact (other_hazard hc hl hlt).1 (hl.lt_of_ne' hl0)
    · exact tendsto_onEnd fun q hq => (other_hazard hc ha (WithTop.coe_lt_coe.mp (hq ▸ hag))).2
    · exact tendsto_onEnd fun r hr => (other_hazard hc hl (WithTop.coe_lt_coe.mp (hr ▸ hlr))).2

lemma tendsto_sumRows {X : Type*} {U : Filter X} {F : Row → X → ℝ} {G : Row → ℝ} (h : ∀ row ∈ rows, Tendsto (F row) U (𝓝 (G row))) :
    Tendsto (fun t => sumRows rows fun row => F row t) U (𝓝 (sumRows rows G)) := by
  induction rows with
  | nil => simpa [sumRows] using tendsto_const_nhds
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    exact (h r List.mem_cons_self).add (ih fun row hr => h row (List.mem_cons_of_mem _ hr))

/-! ## A rate at which the slope is next to 0 in the limit -/

lemma eta_continuous {A : ℝ} (hA : 0 < A) : ContinuousOn (fun c : ℝ => etaOf (c * A)) (Ioi 0) := fun c hc =>
  ((hasDeriv_etaOf (mul_pos hc hA)).continuousAt.comp (f := fun c : ℝ => c * A) (by fun_prop)).continuousWithinAt

lemma sum_continuous {F : Row → ℝ → ℝ} {S : Set ℝ} (h : ∀ row ∈ rows, ContinuousOn (F row) S) :
    ContinuousOn (fun t => sumRows rows fun row => F row t) S := by
  induction rows with
  | nil => simpa [sumRows] using continuousOn_const
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    exact (h r List.mem_cons_self).add (ih fun row hr => h row (List.mem_cons_of_mem _ hr))

lemma onEnd_continuous {F : ℝ → ℝ → ℝ} {S : Set ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → ContinuousOn (F x) S) :
    ContinuousOn (fun c => onEnd (fun x => F x c) q) S := by
  induction q with
  | top => exact continuousOn_const
  | coe q => exact h q rfl

lemma slope_continuous (h : row.Legal) (own : Bool) : ContinuousOn (fun c => Row.slopeNear0 own c row) (Ioi 0) := by
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts h
  have ha := hl.trans hla
  have e₁ : ContinuousOn etaOf (Ioi 0) := by simpa using eta_continuous one_pos
  cases own with
  | true =>
    have e₂ : ContinuousOn (fun c : ℝ => if row.l = 0 ∧ row.aliveAt ≠ 0 then c else 0) (Ioi 0) := by
      by_cases hz : row.l = 0 ∧ row.aliveAt ≠ 0
      · exact continuousOn_id.congr fun c _ => ite_eq_left hz
      · exact continuousOn_const.congr fun c _ => ite_eq_right hz
    simp only [Row.slopeNear0, ite_true]
    refine continuousOn_const.mul (((continuousOn_const.sub ?_).add ?_).sub ?_)
    · exact e₂
    · exact onEnd_continuous fun q _ => by split_ifs <;> [exact e₁; exact continuousOn_const]
    · exact onEnd_continuous fun q _ => by split_ifs <;> [exact e₁; exact continuousOn_const]
  | false =>
    simp only [Row.slopeNear0, Bool.false_eq_true, ite_false]
    have e₂ : ContinuousOn (fun c : ℝ => c * (if row.l = 0 then 0 else log row.aliveAt - log row.l)) (Ioi 0) := by fun_prop
    refine continuousOn_const.mul (((continuousOn_const.sub e₂).add ?_).sub ?_)
    · refine onEnd_continuous fun q hq => ?_
      split_ifs with h0
      · exact continuousOn_const
      · exact eta_continuous (sub_pos.mpr (log_lt_log (ha.lt_of_ne' h0) (WithTop.coe_lt_coe.mp (hq ▸ hag))))
    · refine onEnd_continuous fun r hr => ?_
      split_ifs with h0
      · exact continuousOn_const
      · exact eta_continuous (sub_pos.mpr (log_lt_log (hl.lt_of_ne' h0) (WithTop.coe_lt_coe.mp (hr ▸ hlr))))

/-- At small rates the limit of the slope is not below 0, but for as little as one likes. -/
lemma slope_small (h : row.Legal) (own : Bool) : ∃ L, 0 ≤ L ∧ Tendsto (fun c => Row.slopeNear0 own c row) (𝓝[>] 0) (𝓝 L) := by
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts h
  have ha := hl.trans hla
  have alone := Row.alone_nonneg h
  have id0 : Tendsto (fun c : ℝ => c) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have near : ∀ {A : ℝ}, 0 < A → Tendsto (fun c => etaOf (c * A)) (𝓝[>] 0) (𝓝 1) := fun {A} hA => by
    refine eta_one.comp (tendsto_nhdsWithin_iff.mpr ⟨by simpa using id0.mul_const A, ?_⟩)
    filter_upwards [self_mem_nhdsWithin] with c hc using mul_pos hc hA
  cases own with
  | true =>
    refine ⟨row.n * (row.exact - 0 + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r), by rw [sub_zero]; exact mul_nonneg hn.le alone, ?_⟩
    simp only [Row.slopeNear0, ite_true]
    refine Tendsto.const_mul _ (((tendsto_const_nhds.sub ?_).add ?_).sub ?_)
    · split_ifs <;> [exact id0; exact tendsto_const_nhds]
    · exact tendsto_onEnd fun q _ => by split_ifs <;> [exact eta_one; exact tendsto_const_nhds]
    · exact tendsto_onEnd fun q _ => by split_ifs <;> [exact eta_one; exact tendsto_const_nhds]
  | false =>
    refine ⟨row.n * (row.exact - 0 + onEnd (fun _ => if row.aliveAt = 0 then 0 else 1) row.goneBy - onEnd (fun _ => if row.l = 0 then 0 else 1) row.r), ?_, ?_⟩
    · refine mul_nonneg hn.le ?_
      rcases eq_or_ne row.l 0 with hl0 | hl0
      · simp only [hl0, ite_true, sub_zero]
        have h₁ : 0 ≤ row.exact := by unfold Row.exact; split <;> norm_num
        have h₂ : onEnd (fun _ => (0:ℝ)) row.r = 0 := by cases row.r <;> rfl
        have h₃ : 0 ≤ onEnd (fun _ => if row.aliveAt = 0 then (0:ℝ) else 1) row.goneBy := onEnd_nonneg fun _ _ => by split_ifs <;> norm_num
        rw [h₂]; linarith
      · have ha0 : row.aliveAt ≠ 0 := ((hl.lt_of_ne' hl0).trans_le hla).ne'
        simp only [hl0, ha0, ite_false, sub_zero]; exact alone
    · simp only [Row.slopeNear0, Bool.false_eq_true, ite_false]
      refine Tendsto.const_mul _ (((tendsto_const_nhds.sub ?_).add ?_).sub ?_)
      · simpa using id0.mul_const (if row.l = 0 then 0 else log row.aliveAt - log row.l)
      · refine tendsto_onEnd fun q hq => ?_
        split_ifs with h0
        · exact tendsto_const_nhds
        · exact near (sub_pos.mpr (log_lt_log (ha.lt_of_ne' h0) (WithTop.coe_lt_coe.mp (hq ▸ hag))))
      · refine tendsto_onEnd fun r hr => ?_
        split_ifs with h0
        · exact tendsto_const_nhds
        · exact near (sub_pos.mpr (log_lt_log (hl.lt_of_ne' h0) (WithTop.coe_lt_coe.mp (hr ▸ hlr))))

/-- What holds the slope down at large rates. -/
noncomputable def Row.holds (own : Bool) (row : Row) : ℝ :=
  if own then (if row.l = 0 ∧ row.aliveAt ≠ 0 then 1 else 0) else if row.l = 0 then 0 else log row.aliveAt - log row.l

lemma slope_most (h : row.Legal) {own : Bool} {c : ℝ} (hc : 0 < c) :
    Row.slopeNear0 own c row ≤ row.n * (row.exact + onEnd (fun _ => 1) row.goneBy) - c * (row.n * Row.holds own row) := by
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts h
  have ha := hl.trans hla
  have small : ∀ {A : ℝ}, 0 < A → 0 ≤ etaOf (c * A) ∧ etaOf (c * A) ≤ 1 := fun {A} hA =>
    ⟨(etaOf_pos (mul_pos hc hA)).le, (etaOf_lt_one (mul_pos hc hA)).le⟩
  have small' := small one_pos
  rw [mul_one] at small'
  have key : ∀ {A G R : ℝ}, G ≤ onEnd (fun _ => 1) row.goneBy → 0 ≤ R → row.n * (row.exact - c * A + G - R) ≤
      row.n * (row.exact + onEnd (fun _ => 1) row.goneBy) - c * (row.n * A) := fun {A G R} hG hR => by
    have := mul_le_mul_of_nonneg_left (by linarith : row.exact - c * A + G - R ≤ row.exact + onEnd (fun _ => 1) row.goneBy - c * A) hn.le
    linarith
  cases own with
  | true =>
    simp only [Row.slopeNear0, Row.holds, ite_true]
    have e : (if row.l = 0 ∧ row.aliveAt ≠ 0 then c else 0) = c * (if row.l = 0 ∧ row.aliveAt ≠ 0 then 1 else 0) := by split_ifs <;> simp
    rw [e]
    refine key (onEnd_mono fun _ _ => ?_) (onEnd_nonneg fun _ _ => ?_)
    · split_ifs <;> [exact small'.2; exact le_rfl]
    · split_ifs <;> [exact small'.1; exact zero_le_one]
  | false =>
    simp only [Row.slopeNear0, Row.holds, Bool.false_eq_true, ite_false]
    refine key (onEnd_mono fun q hq => ?_) (onEnd_nonneg fun r hr => ?_)
    · split_ifs with h0
      · exact zero_le_one
      · exact (small (sub_pos.mpr (log_lt_log (ha.lt_of_ne' h0) (WithTop.coe_lt_coe.mp (hq ▸ hag))))).2
    · split_ifs with h0
      · exact le_rfl
      · exact (small (sub_pos.mpr (log_lt_log (hl.lt_of_ne' h0) (WithTop.coe_lt_coe.mp (hr ▸ hlr))))).1

/-- **A held rate** at which the slope is as near to 0 as one likes in the limit, and not above it, and a larger one at which it is below 0. -/
lemma good_rate (h : ∀ row ∈ rows, row.Legal) {own : Bool} (hH : 0 < sumRows rows fun row => row.n * Row.holds own row) {η : ℝ} (hη : 0 < η) :
    ∃ c x, 0 < c ∧ 1 < x ∧ -η ≤ (sumRows rows fun row => Row.slopeNear0 own c row) ∧ (sumRows rows fun row => Row.slopeNear0 own c row) ≤ 0 ∧
      (sumRows rows fun row => Row.slopeNear0 own (x * c) row) < 0 := by
  set S := fun c => sumRows rows fun row => Row.slopeNear0 own c row
  set H := sumRows rows fun row => row.n * Row.holds own row
  have cont : ContinuousOn S (Ioi 0) := sum_continuous (F := fun row c => Row.slopeNear0 own c row) fun row hr => slope_continuous (h row hr) own
  have most : ∀ c, 0 < c → S c ≤ allFound rows - c * H := fun c hc => by
    refine (sumRows_le fun row hr => slope_most (h row hr) hc).trans (le_of_eq ?_)
    rw [allFound, ← sumRows_sub_mul]
  have hF : 0 ≤ allFound rows := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    have hn := (row.parts (h row hr)).1
    refine mul_nonneg hn.le (add_nonneg ?_ (onEnd_nonneg fun _ _ => zero_le_one))
    unfold Row.exact; split <;> norm_num
  -- far out it is below 0
  have far : ∀ c, (allFound rows + 1) / H ≤ c → S c < 0 := fun c hc => by
    have hc0 : 0 < c := lt_of_lt_of_le (by positivity) hc
    rw [div_le_iff₀ hH] at hc
    linarith [most c hc0]
  have next : ∀ c, 0 < c → -η ≤ S c → S c ≤ 0 → ∃ c x, 0 < c ∧ 1 < x ∧ -η ≤ S c ∧ S c ≤ 0 ∧ S (x * c) < 0 := fun c hc h₁ h₂ => by
    refine ⟨c, max 2 ((allFound rows + 1) / H / c), hc, lt_of_lt_of_le one_lt_two (le_max_left _ _), h₁, h₂, far _ ?_⟩
    rw [← div_le_iff₀ hc]; exact le_max_right _ _
  -- next to 0 it is not below `-η`
  choose! L hL lim using fun row hr => slope_small (h row hr) own
  have lim' : Tendsto S (𝓝[>] 0) (𝓝 (sumRows rows L)) := tendsto_sumRows (F := fun row c => Row.slopeNear0 own c row) lim
  have hL0 : 0 ≤ sumRows rows L := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    exact hL row hr
  obtain ⟨c₀, hc₀, hc₀'⟩ := ((lim'.eventually (lt_mem_nhds (by linarith : -η < sumRows rows L))).and self_mem_nhdsWithin).exists
  have hc₀p : 0 < c₀ := hc₀'
  rcases le_or_gt (S c₀) 0 with h₀ | h₀
  · exact next c₀ hc₀p hc₀.le h₀
  · -- it goes through 0
    set c₁ := max c₀ ((allFound rows + 1) / H)
    have h₁ : S c₁ < 0 := far c₁ (le_max_right _ _)
    have hsub : Icc c₀ c₁ ⊆ Ioi 0 := fun c hc => hc₀p.trans_le hc.1
    obtain ⟨c, hc, hc'⟩ := intermediate_value_Icc' (le_max_left _ _) (cont.mono hsub) ⟨h₁.le, h₀.le⟩
    exact next c (hsub hc) (by rw [hc']; linarith) hc'.le

/-! ## The value as the shape goes to 0 -/

lemma sum_limit {X : Type*} {U : Filter X} {F : Row → X → ℝ} (h : ∀ row ∈ rows, (∃ L, Tendsto (F row) U (𝓝 L)) ∨ Tendsto (F row) U atBot) :
    (∃ L, Tendsto (fun t => sumRows rows fun row => F row t) U (𝓝 L)) ∨ Tendsto (fun t => sumRows rows fun row => F row t) U atBot := by
  induction rows with
  | nil => exact Or.inl ⟨0, by simpa [sumRows] using tendsto_const_nhds⟩
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    have := ih fun row hr => h row (List.mem_cons_of_mem _ hr)
    rcases h r List.mem_cons_self with ⟨L, h₁⟩ | h₁ <;> rcases this with ⟨M, h₂⟩ | h₂
    · exact Or.inl ⟨L + M, h₁.add h₂⟩
    · exact Or.inr (h₁.add_atBot h₂)
    · exact Or.inr (h₁.atBot_add h₂)
    · exact Or.inr (h₁.atBot_add_atBot h₂)

lemma value_near0 (h : row.Legal) {own : Bool} (ho : own = false → row.l = 0 → row.aliveAt = 0) {c : ℝ} (hc : 0 < c) :
    (∃ L, Tendsto (fun b => row.valueAt b (heldRate own c b)) (𝓝[>] 0) (𝓝 L)) ∨ Tendsto (fun b => row.valueAt b (heldRate own c b)) (𝓝[>] 0) atBot := by
  have e : ∀ b k : ℝ, 0 < b → row.valueAt b k = row.adds b k := fun b k hb => by
    simp only [Row.valueAt, Row.adds, cum_eq_hazSize hb]
  have hb : Tendsto (fun b : ℝ => b) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have hbp : ∀ᶠ b : ℝ in 𝓝[>] 0, 0 < b := self_mem_nhdsWithin
  have alive : row.StartsInside → row.l ≠ row.aliveAt := fun hs => (startsInside_lt hs).ne
  classical
  cases own with
  | true =>
    have e' : ∀ᶠ b in 𝓝[>] (0:ℝ), row.adds b (exp (log c + log b)) = row.valueAt b (heldRate true c b) := by
      filter_upwards [hbp] with b hb
      rw [e b _ hb, exp_add, exp_log hc, exp_log hb]; rfl
    rcases eq_or_ne row.l 0 with hl | hl
    · have hv : Tendsto (fun _ : ℝ => ((log c : ℝ) : EReal)) (𝓝[>] 0) (𝓝 ((log c : ℝ) : EReal)) := tendsto_const_nhds
      by_cases hf : row.StartsInside ∧ (row.r ≠ ⊤ ∨ row.EndsOpen)
      · exact Or.inr ((Row.start_falls h hl hb hbp hv (Or.inl ⟨hf.1, hf.2.imp id Or.inl⟩)).congr' e')
      · refine Or.inl ⟨_, (Row.start_limit h hl hb hbp hv (fun hs => ?_) fun _ => EReal.coe_ne_bot _).congr' e'⟩
        rw [not_and, not_or, not_not] at hf
        exact ⟨(hf hs).1, (hf hs).2, EReal.coe_ne_top _⟩
    · have hl' : 0 < row.l ∨ (0:ℝ) < 0 := Or.inl ((row.parts h).2.1.lt_of_ne' hl)
      have hw : Tendsto (fun b : ℝ => ((log c + log b : ℝ) : EReal)) (𝓝[>] 0) (𝓝 ⊥) := by
        rw [EReal.tendsto_coe_nhds_bot_iff]
        exact tendsto_atBot_add_const_left _ _ tendsto_log_nhdsGT_zero
      by_cases ho : row.EndsOpen
      · exact Or.inr ((Row.middle_falls h hb hbp le_rfl hl' hw (Or.inr ⟨ho, rfl⟩)).congr' e')
      · exact Or.inl ⟨_, (Row.middle_limit h hb hbp le_rfl hl' hw (fun _ => bot_ne_top) fun hh => absurd hh ho).congr' e'⟩
  | false =>
    rcases eq_or_ne row.l 0 with hl | hl
    · have hns : ¬row.StartsInside := fun hs => alive hs (by rw [hl, ho rfl hl])
      have hv : Tendsto (fun b : ℝ => ((log c - log b : ℝ) : EReal)) (𝓝[>] 0) (𝓝 ⊤) := by
        rw [EReal.tendsto_coe_nhds_top_iff]
        simpa [sub_eq_add_neg] using tendsto_atTop_add_const_left _ (log c) (tendsto_neg_atBot_atTop.comp tendsto_log_nhdsGT_zero)
      refine Or.inl ⟨_, (Row.start_limit h hl hb hbp hv (fun hs => absurd hs hns) fun _ => top_ne_bot).congr' ?_⟩
      filter_upwards [hbp] with b hb
      rw [e b _ hb, sub_add_cancel, exp_log hc]; rfl
    · have hl' : 0 < row.l ∨ (0:ℝ) < 0 := Or.inl ((row.parts h).2.1.lt_of_ne' hl)
      have hw : Tendsto (fun _ : ℝ => ((log c : ℝ) : EReal)) (𝓝[>] 0) (𝓝 ((log c : ℝ) : EReal)) := tendsto_const_nhds
      refine Or.inl ⟨_, (Row.middle_limit h hb hbp le_rfl hl' hw (fun _ => EReal.coe_ne_top _) fun _ => EReal.coe_ne_bot _).congr' ?_⟩
      filter_upwards [hbp] with b hb
      rw [e b _ hb, exp_log hc]; rfl

/-! ## The limit of the ceiling -/

lemma down_to_0 {P : ℝ → Prop} (h : ∀ᶠ b in 𝓝[>] (0:ℝ), P b) : ∀ᶠ v in 𝓝[>] (0:ℝ), ∀ b, 0 < b → b ≤ v → P b := by
  obtain ⟨u, hu, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp h
  filter_upwards [Ioo_mem_nhdsGT hu] with v hv b hb hbv using hsub ⟨hb, hbv.trans_lt hv.2⟩

lemma value_le_highest (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    (sumRows rows fun row => row.valueAt b k) ≤ highest rows b := by
  obtain ⟨lo, hi, -, -, hbest⟩ := rate_between h hD hb (B := b)
  obtain ⟨t, -, -, top, hh⟩ := hbest b ⟨le_rfl, le_rfl⟩
  rw [hh]
  refine le_trans (le_of_eq ?_) (top k hk)
  rw [← inTwo_eq h hb hk, ← logLik_sumRows h hb hk]; rfl

/-- **Lemma 5** of solved_many_peaks.rst, the lower end: as `v` goes to 0 the upper limit of `E₀(v)` is not above that of `ℓ*`. -/
theorem lower_tends (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) :
    (∀ M, (∀ᶠ b in 𝓝[>] 0, highest rows b ≤ M) → ∀ η > 0, ∀ᶠ v in 𝓝[>] 0, lowerCeiling rows v ≤ ((M + η : ℝ) : EReal)) ∧
      ∃ v > 0, lowerCeiling rows v ≠ ⊤ := by
  classical
  -- which rate is held
  obtain ⟨own, ho, hH⟩ : ∃ own : Bool, (own = false → ∀ row ∈ rows, row.l = 0 → row.aliveAt = 0) ∧
      0 < sumRows rows fun row => row.n * Row.holds own row := by
    by_cases hR : ∃ row ∈ rows, row.l = 0 ∧ row.aliveAt ≠ 0
    · refine ⟨true, by simp, sum_pos (fun row hr => ?_) ?_⟩
      · refine mul_nonneg (row.parts (h row hr)).1.le ?_
        simp only [Row.holds, ite_true]; split_ifs <;> norm_num
      · obtain ⟨row, hr, hR⟩ := hR
        exact ⟨row, hr, by simp only [Row.holds, ite_true, hR, and_self, ne_eq, not_false_eq_true, mul_one]; exact (row.parts (h row hr)).1⟩
    · push Not at hR
      refine ⟨false, fun _ => hR, sum_pos (fun row hr => ?_) ?_⟩
      · obtain ⟨hn, hl, hla, -⟩ := row.parts (h row hr)
        refine mul_nonneg hn.le ?_
        simp only [Row.holds, Bool.false_eq_true, ite_false]
        split_ifs with h0
        · exact le_rfl
        · exact sub_nonneg.mpr (log_le_log (hl.lt_of_ne' h0) hla)
      · obtain ⟨s, -, ⟨row, hr, hs⟩, -⟩ := hD
        obtain ⟨hn, hl, hla, -⟩ := row.parts (h row hr)
        have hlt : row.l < row.aliveAt := by rw [← start_eq, hs.1]; exact hs.2
        have h0 : row.l ≠ 0 := fun h0 => by have := hR row hr h0; rw [h0, this] at hlt; exact lt_irrefl _ hlt
        refine ⟨row, hr, mul_pos hn ?_⟩
        simp only [Row.holds, Bool.false_eq_true, ite_false, h0]
        exact sub_pos.mpr (log_lt_log (hl.lt_of_ne' h0) hlt)
  -- what is shown for a rate that is good to within `η`
  have shown : ∀ η > 0, ∃ c, 0 < c ∧ ∀ W, (∀ᶠ b in 𝓝[>] (0:ℝ), (sumRows rows fun row => row.valueAt b (heldRate own c b)) ≤ W) →
      ∀ᶠ v in 𝓝[>] (0:ℝ), lowerCeiling rows v ≤ ((W + η : ℝ) : EReal) := by
    intro η hη
    obtain ⟨c, x, hc, hx, h₁, h₂, h₃⟩ := good_rate h hH (half_pos hη)
    refine ⟨c, hc, fun W hW => ?_⟩
    have l₁ : Tendsto (fun b => sumRows rows fun row => row.inRate b (heldRate own c b)) (𝓝[>] 0) (𝓝 (sumRows rows fun row => Row.slopeNear0 own c row)) :=
      tendsto_sumRows (F := fun row b => row.inRate b (heldRate own c b)) fun row hr => slope_near0 (h row hr) (fun e => ho e row hr) hc
    have hxc : 0 < x * c := by positivity
    have l₂ : Tendsto (fun b => sumRows rows fun row => row.inRate b (heldRate own (x * c) b)) (𝓝[>] 0) (𝓝 (sumRows rows fun row => Row.slopeNear0 own (x * c) row)) :=
      tendsto_sumRows (F := fun row b => row.inRate b (heldRate own (x * c) b)) fun row hr => slope_near0 (h row hr) (fun e => ho e row hr) hxc
    have hx' : 0 < x - 1 := by linarith
    have e₁ := l₁.eventually (gt_mem_nhds (lt_of_le_of_lt h₂ (show 0 < η / (x - 1) by positivity)))
    have e₂ := l₁.eventually (lt_mem_nhds (show -η < sumRows rows fun row => Row.slopeNear0 own c row by linarith))
    have e₃ := l₂.eventually (gt_mem_nhds h₃)
    filter_upwards [down_to_0 (hW.and (e₁.and (e₂.and e₃)))] with v hv
    refine sInf_le_of_le ⟨W + max (max (η / (x - 1)) 0 * (x - 1)) (max η 0),
      ⟨rows, own, c, W, _, Or.inl rfl, hc, fun b hb => (hv b hb.1 hb.2).1, Or.inr ⟨1, fun i => if i = 0 then 1 else x, fun i => if i = 0 then η / (x - 1) else 0, η, by simp, ?_, fun b hb i hi => ?_, fun b hb => (hv b hb.1 hb.2).2.2.1.le, by simp, by simp⟩, rfl⟩, rfl⟩ ?_
    · intro i hi; interval_cases i; simpa using hx
    · obtain ⟨g₁, g₂, g₃, g₄⟩ := hv b hb.1 hb.2
      interval_cases i
      · simpa using g₂.le
      · have : x * heldRate own c b = heldRate own (x * c) b := by unfold heldRate; split_ifs <;> ring
        simp only [one_ne_zero, ite_false, this]; exact g₄.le
    · refine EReal.coe_le_coe_iff.mpr (add_le_add le_rfl (max_le (le_of_eq ?_) (max_le le_rfl hη.le)))
      rw [max_eq_left (by positivity), div_mul_cancel₀ _ hx'.ne']
  have values : ∀ c, 0 < c → (∃ L, Tendsto (fun b => sumRows rows fun row => row.valueAt b (heldRate own c b)) (𝓝[>] 0) (𝓝 L)) ∨
      Tendsto (fun b => sumRows rows fun row => row.valueAt b (heldRate own c b)) (𝓝[>] 0) atBot := fun c hc =>
    sum_limit (F := fun row b => row.valueAt b (heldRate own c b)) fun row hr => value_near0 (h row hr) (fun e => ho e row hr) hc
  constructor
  · intro M hM η hη
    obtain ⟨c, hc, hshown⟩ := shown (η / 2) (half_pos hη)
    have := hshown (M + η / 2) ?_
    · filter_upwards [this] with v hv
      rwa [show M + η / 2 + η / 2 = M + η by ring] at hv
    · rcases values c hc with ⟨L, hL⟩ | hL
      · have hLM : L ≤ M := by
          refine le_of_tendsto hL ?_
          filter_upwards [hM, self_mem_nhdsWithin] with b hb hb0
          exact (value_le_highest h hD hb0 (heldRate_pos hc hb0)).trans hb
        filter_upwards [hL.eventually (gt_mem_nhds (by linarith : L < M + η / 2))] with b hb using hb.le
      · exact hL.eventually_le_atBot _
  · obtain ⟨c, hc, hshown⟩ := shown 1 one_pos
    obtain ⟨W, hW⟩ : ∃ W, ∀ᶠ b in 𝓝[>] (0:ℝ), (sumRows rows fun row => row.valueAt b (heldRate own c b)) ≤ W := by
      rcases values c hc with ⟨L, hL⟩ | hL
      · exact ⟨L + 1, (hL.eventually (gt_mem_nhds (by linarith : L < L + 1))).mono fun b hb => hb.le⟩
      · exact ⟨0, hL.eventually_le_atBot _⟩
    obtain ⟨v, hv, hv0⟩ := ((hshown W hW).and self_mem_nhdsWithin).exists
    exact ⟨v, hv0, fun htop => by rw [htop] at hv; exact absurd hv (not_le.mpr (EReal.coe_lt_top _))⟩

end Surpyval.SolvedManyPeaksStart

#print axioms Surpyval.SolvedManyPeaksStart.lower_above
#print axioms Surpyval.SolvedManyPeaksStart.lower_tends
