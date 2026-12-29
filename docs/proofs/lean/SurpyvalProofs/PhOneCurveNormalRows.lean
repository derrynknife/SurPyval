import SurpyvalProofs.PhOneCurveNormalEnds

/-!
# One row under a normal law, with a small and with a large spread

The bounds of a row for the ends of the curve of a normal regression, for Theorems 7a and 7b of `docs/proofs/ph_one_curve.rst`: a row that a rule misses (`normal_missed`), one that a rule explains (`room_tends`, `explained_stays`), and one with an open window (`wide_row`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PhOneCurveNormalRows

open Surpyval.PhOneCurveNormalEnds

/-- Where what is known starts. -/
def start (row : LineRow) : EReal := match row.seen with
  | .at y => y
  | .within a _ => a

/-- Where what is known ends. -/
def stop (row : LineRow) : EReal := match row.seen with
  | .at y => y
  | .within _ b => b

/-- The mean `t` misses the row by `δ`: the row starts inside at `t + δ` or later, or ends inside at `t - δ` or sooner. -/
def Misses (t δ : ℝ) (row : LineRow) : Prop := (row.StartsInside ∧ ((t + δ : ℝ) : EReal) ≤ start row) ∨ (row.EndsInside ∧ stop row ≤ ((t - δ : ℝ) : EReal))

/-- The mean `t` misses the row by nothing. -/
def Explains (t : ℝ) (row : LineRow) : Prop := (row.StartsInside → start row ≤ t) ∧ (row.EndsInside → (t : EReal) ≤ stop row)

/-- And with room: what starts inside starts before `t`, what ends inside ends after it. -/
def WithRoom (t : ℝ) (row : LineRow) : Prop := (row.StartsInside → start row < t) ∧ (row.EndsInside → (t : EReal) < stop row)

lemma legal_ends {row : LineRow} (h : row.Legal) (hw : Within row) : row.l ≤ start row ∧ start row ≤ stop row ∧ stop row ≤ row.r ∧ (row.StartsInside → row.l < start row ∧ start row < row.r ∧ start row ≠ ⊥ ∧ start row ≠ ⊤) ∧
    (row.EndsInside → stop row < row.r ∧ row.l < stop row ∧ stop row ≠ ⊥ ∧ stop row ≠ ⊤) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y => exact ⟨h.1.le, le_rfl, h.2, fun _ => ⟨h.1, hw y rfl, EReal.coe_ne_bot y, EReal.coe_ne_top y⟩, fun hs => ⟨hs, h.1, EReal.coe_ne_bot y, EReal.coe_ne_top y⟩⟩
  | within a b =>
    refine ⟨h.1, h.2.1.le, h.2.2, fun hs => ⟨hs, h.2.1.trans_le h.2.2, (bot_le.trans_lt hs).ne', (h.2.1.trans_le le_top).ne⟩, fun hs => ⟨hs, h.1.trans_lt h.2.1, (bot_le.trans_lt h.2.1).ne', ((show b < r from hs).trans_le le_top).ne⟩⟩

/-! ## A row that is missed -/

/-- The bound of Theorem 7b (a), for a row with `n` units and the room `d`. -/
noncomputable def missBound (n d σ : ℝ) : ℝ := n * (max (log (σ * √(2 * π) / d)) 0 + max (log (2 / d)) 0 - 3 * d ^ 2 / (8 * σ ^ 2))

/-- The room of a row that is missed by `δ`, with the way `w` to the end of its window. -/
noncomputable def missRoom (δ : ℝ) (w : EReal) : ℝ := (min (δ : EReal) w).toReal

lemma missRoom_spec {δ : ℝ} (hδ : 0 < δ) {w : EReal} (hw : 0 < w) : 0 < missRoom δ w ∧ missRoom δ w ≤ δ ∧ (missRoom δ w : EReal) ≤ w := by
  have p : 0 < min (δ : EReal) w := lt_min (by exact_mod_cast hδ) hw
  have t : min (δ : EReal) w ≠ ⊤ := ((min_le_left _ _).trans_lt (EReal.coe_lt_top δ)).ne
  have c : (missRoom δ w : EReal) = min (δ : EReal) w := EReal.coe_toReal t (bot_le.trans_lt p).ne'
  exact ⟨by rw [← c] at p; exact_mod_cast p, by have := min_le_left (δ : EReal) w; rw [← c] at this; exact_mod_cast this, c.trans_le (min_le_right _ _)⟩

lemma log_of_share {x W c E : ℝ} (hx : 0 < x) (hW : 0 < W) (hc : 0 < c) (h : x ≤ c * exp (-E) * W) : log x - log W ≤ log c - E := by
  have := log_le_log hx h
  rw [log_mul (by positivity) hW.ne', log_mul hc.ne' (exp_pos _).ne', log_exp] at this
  linarith

/-- What is known starts at `s` in the direction `e` away from the mean, and is missed. -/
lemma missed_in (row : LineRow) (h : row.Legal) {σ : ℝ} (hs : 0 < σ) (m : ℝ) {s d e : ℝ} (he : e = 1 ∨ e = -1) (hd : 0 < d) (hq : d ≤ e * (s - m))
    (hin : ∀ u ∈ Ioo (d / 2) d, s - e * u ∈ stretch row.l row.r) (hy : ∀ y, row.seen = .at y → y = s) (hab : ∀ a b, row.seen = .within a b → ∀ y ∈ stretch a b, 0 < e * (y - s)) :
    row.logLik m σ ≤ missBound row.n d σ := by
  have W := normalChance_pos (m := m) hs (LineRow.window h)
  obtain ⟨B1, B2⟩ := beyond m hs (LineRow.window h).le he hd hq hin
  have hn := h.1
  unfold LineRow.logLik missBound
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have a1 := le_max_left (log (σ * √(2 * π) / d)) 0
  have a2 := le_max_right (log (σ * √(2 * π) / d)) 0
  have a3 := le_max_left (log (2 / d)) 0
  have a4 := le_max_right (log (2 / d)) 0
  cases hseen : row.seen with
  | «at» y =>
    obtain rfl := hy y hseen
    have := log_of_share (normalDens_pos (m := m) hs y) W (by positivity) B1
    simp only; linarith
  | within a b =>
    have hlt : a < b := by have := h.2; rw [hseen] at this; exact this.2.1
    have := log_of_share (normalChance_pos (m := m) hs hlt) W (by positivity) (B2 a b hlt.le (hab a b hseen))
    simp only; linarith

/-- **Theorem 7b (a)** of ph_one_curve.rst, the bound of a row: one that starts inside and is missed by `δ` adds at most `n [log⁺ (σ √(2π) / d) + log⁺ (2 / d) - 3 d² / (8 σ²)]` with `d = min (δ, a - l)`, and one that ends inside the same with `r - b`. -/
theorem normal_missed {row : LineRow} (h : row.Legal) (hw : Within row) {σ δ : ℝ} (hs : 0 < σ) (hδ : 0 < δ) (m : ℝ) :
    (row.StartsInside → ((m + δ : ℝ) : EReal) ≤ start row → row.logLik m σ ≤ missBound row.n (missRoom δ (start row - row.l)) σ) ∧
      (row.EndsInside → stop row ≤ ((m - δ : ℝ) : EReal) → row.logLik m σ ≤ missBound row.n (missRoom δ (row.r - stop row)) σ) := by
  obtain ⟨-, -, -, h1, h2⟩ := legal_ends h hw
  constructor
  · intro hin hm
    obtain ⟨g1, g2, g3, g4⟩ := h1 hin
    obtain ⟨s, hs'⟩ : ∃ s : ℝ, start row = s := ⟨_, (EReal.coe_toReal g4 g3).symm⟩
    rw [hs'] at g1 g2 hm ⊢
    obtain ⟨d0, d1, d2⟩ := missRoom_spec hδ (EReal.sub_pos.2 g1)
    have hm : m + δ ≤ s := by exact_mod_cast hm
    refine missed_in row h hs m (s := s) (Or.inl rfl) d0 (by linarith) (fun u hu => ⟨?_, ?_⟩) ?_ ?_
    · have : (u : EReal) < s - row.l := (EReal.coe_lt_coe_iff.2 hu.2).trans_le d2
      cases hl : row.l with
      | bot => exact EReal.bot_lt_coe _
      | top => rw [hl] at g1; exact absurd g1 not_top_lt
      | coe l => rw [hl, ← EReal.coe_sub, EReal.coe_lt_coe_iff] at this; exact EReal.coe_lt_coe_iff.2 (by linarith)
    · exact (EReal.coe_lt_coe_iff.2 (by linarith [hu.1] : s - 1 * u < s)).trans g2
    · intro y hy; rw [start, hy] at hs'; exact EReal.coe_injective hs'
    · intro a b hab y hy; rw [start, hab] at hs'; simp only at hs'; subst hs'
      have := EReal.coe_lt_coe_iff.1 hy.1; linarith
  · intro hin hm
    obtain ⟨g1, g2, g3, g4⟩ := h2 hin
    obtain ⟨s, hs'⟩ : ∃ s : ℝ, stop row = s := ⟨_, (EReal.coe_toReal g4 g3).symm⟩
    rw [hs'] at g1 g2 hm ⊢
    obtain ⟨d0, d1, d2⟩ := missRoom_spec hδ (EReal.sub_pos.2 g1)
    have hm : s ≤ m - δ := by exact_mod_cast hm
    refine missed_in row h hs m (s := s) (Or.inr rfl) d0 (by linarith) (fun u hu => ⟨?_, ?_⟩) ?_ ?_
    · exact g2.trans (EReal.coe_lt_coe_iff.2 (by linarith [hu.1] : s < s - -1 * u))
    · have : (u : EReal) < row.r - s := (EReal.coe_lt_coe_iff.2 hu.2).trans_le d2
      cases hl : row.r with
      | bot => rw [hl] at g1; exact absurd g1 not_lt_bot
      | top => exact EReal.coe_lt_top _
      | coe r => rw [hl, ← EReal.coe_sub, EReal.coe_lt_coe_iff] at this; exact EReal.coe_lt_coe_iff.2 (by linarith)
    · intro y hy; rw [stop, hy] at hs'; exact EReal.coe_injective hs'
    · intro a b hab y hy; rw [stop, hab] at hs'; simp only at hs'; subst hs'
      have := EReal.coe_lt_coe_iff.1 hy.2; linarith

/-- Below a small spread the bound of a row that is missed is as low as one likes, whatever the others add. -/
lemma missBound_falls {n d : ℝ} (hn : 0 < n) (hd : 0 < d) (N : ℝ) : Tendsto (fun σ => missBound n d σ - N * log σ) (𝓝[>] 0) atBot := by
  set K := n * (max (log (√(2 * π) / d)) 0 + max (log (2 / d)) 0)
  set c := n * (3 * d ^ 2 / 8)
  have c0 : 0 < c := by positivity
  -- in `t = 1/σ` it is at most `K + |N| t - c t²`
  have t : Tendsto (fun σ : ℝ => σ⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero
  have q : Tendsto (fun x : ℝ => K + x * (|N| - c * x)) atTop atBot := by
    refine tendsto_atBot_add_const_left _ K (tendsto_id.atTop_mul_atBot₀ ?_)
    exact tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop c0))
  refine tendsto_atBot_mono' _ ?_ (q.comp t)
  filter_upwards [Ioc_mem_nhdsGT one_pos] with σ hσ
  have s0 : 0 < σ := hσ.1
  have l1 : log (σ * √(2 * π) / d) ≤ log (√(2 * π) / d) := log_le_log (by positivity) (div_le_div_of_nonneg_right (mul_le_of_le_one_left (sqrt_nonneg _) hσ.2) hd.le)
  have l2 := max_le_max_right 0 l1
  have l3 : -(N * log σ) ≤ |N| * σ⁻¹ := by
    have a : 0 ≤ -log σ := neg_nonneg.2 (log_nonpos s0.le hσ.2)
    have b : -log σ ≤ σ⁻¹ := by rw [← log_inv]; exact (log_le_sub_one_of_pos (inv_pos.2 s0)).trans (by linarith)
    calc -(N * log σ) = N * -log σ := by ring
      _ ≤ |N| * -log σ := mul_le_mul_of_nonneg_right (le_abs_self N) a
      _ ≤ _ := mul_le_mul_of_nonneg_left b (abs_nonneg N)
  have e : missBound n d σ = n * (max (log (σ * √(2 * π) / d)) 0 + max (log (2 / d)) 0) - c * σ⁻¹ * σ⁻¹ := by
    unfold missBound; simp only [c]; field_simp
  simp only [Function.comp]
  rw [e]
  have := mul_le_mul_of_nonneg_left (add_le_add_left l2 (max (log (2 / d)) 0)) hn.le
  simp only [K]
  linarith

/-- The bound of Lemma 3 with a small spread. -/
lemma roomBound_small {row : LineRow} (h : row.Legal) (hw : Within row) : ∀ᶠ σ in 𝓝[>] (0 : ℝ), roomBound σ row ≤ row.n * (1 / 2 - log σ) := by
  have hn := h.1
  cases hy : row.seen with
  | within a b =>
    filter_upwards [Ioc_mem_nhdsGT one_pos] with σ hσ
    have := log_nonpos hσ.1.le hσ.2
    simp only [roomBound, hy]; exact mul_nonneg hn.le (by linarith)
  | «at» y =>
    have hl : row.l < y := by have := h.2; rw [hy] at this; exact this.1
    obtain ⟨x, x0, hx⟩ := some_way (way_pos hl (hw y hy))
    filter_upwards [Ioc_mem_nhdsGT x0] with σ hσ
    have s0 : 0 < σ := hσ.1
    have low : exp (-(1 / 2)) * σ ≤ room σ (way y row.l row.r) := by
      have c : ∫ u in Ioo 0 σ, exp (-(1 / 2)) = exp (-(1 / 2)) * σ := by
        rw [setIntegral_const, measureReal_def, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith), smul_eq_mul]; ring
      rw [← c]
      refine (setIntegral_mono_on (integrableOn_const (by simp)) (square_integrable s0).integrableOn measurableSet_Ioo fun u hu => exp_le_exp.2 ?_).trans
        (setIntegral_mono_set (square_integrable s0).integrableOn (Eventually.of_forall fun u => (exp_pos _).le) (Eventually.of_forall fun u hu => ⟨by exact_mod_cast hu.1, ?_⟩))
      · rw [neg_div, neg_le_neg_iff, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith [pow_le_pow_left₀ hu.1.le hu.2.le 2]
      · exact lt_of_lt_of_le (by exact_mod_cast hu.2.trans_le hσ.2) hx
    have := log_le_log (by positivity) low
    rw [log_mul (exp_pos _).ne' s0.ne', log_exp] at this
    simp only [roomBound, hy]
    nlinarith

/-! ## A row that is explained -/

/-- A part of the window that is missed has a chance that is lost against that of the window. -/
lemma part_lost {l r : EReal} (hlr : l < r) {t s e : ℝ} (he : e = 1 ∨ e = -1) (hts : 0 < e * (s - t)) (hls : l < s) (hsr : (s : EReal) < r) {a b : EReal} (hab : a ≤ b) (hb : ∀ y ∈ stretch a b, 0 < e * (y - s)) :
    ∃ c, 0 ≤ c ∧ ∀ σ, 0 < σ → normalChance t σ a b ≤ c * σ * normalChance t σ l r := by
  obtain ⟨x, x0, hx⟩ := some_way (way_pos hls hsr)
  set d := min x (e * (s - t))
  have d0 : 0 < d := lt_min x0 hts
  have he' : -e = 1 ∨ -e = -1 := by rcases he with rfl | rfl <;> norm_num
  refine ⟨√(2 * π) / d, by positivity, fun σ hs => ?_⟩
  refine ((beyond t hs hlr.le he d0 (min_le_right _ _) fun u hu => ?_).2 a b hab hb).trans ?_
  · have := way_spec (u := u) ⟨by exact_mod_cast (by linarith [hu.1] : 0 < u), lt_of_lt_of_le (by exact_mod_cast hu.2.trans_le (min_le_left _ _)) hx⟩ he' hls hsr
    rwa [neg_mul, ← sub_eq_add_neg] at this
  · refine mul_le_mul_of_nonneg_right ?_ (normalChance_pos hs hlr).le
    calc σ * √(2 * π) / d * exp (-(3 * d ^ 2 / (8 * σ ^ 2))) ≤ σ * √(2 * π) / d * 1 := mul_le_mul_of_nonneg_left (exp_le_one_iff.2 (neg_nonpos.2 (by positivity))) (by positivity)
      _ = _ := by ring

/-- A range that a mean explains with room has, as the spread goes to 0, the whole of its window. -/
lemma room_tends {row : LineRow} (h : row.Legal) (hno : ∀ y, row.seen ≠ .at y) {t : ℝ} (ht : WithRoom t row) : Tendsto (fun σ => row.logLik t σ) (𝓝[>] 0) (𝓝 0) := by
  have hw : Within row := fun y hy => absurd hy (hno y)
  have hlr := LineRow.window h
  obtain ⟨L1, L2, L3, L4, L5⟩ := legal_ends h hw
  -- what the range leaves out
  have left : ∃ c, 0 ≤ c ∧ ∀ σ, 0 < σ → normalChance t σ row.l (start row) ≤ c * σ * normalChance t σ row.l row.r := by
    by_cases hin : row.StartsInside
    · obtain ⟨g1, g2, g3, g4⟩ := L4 hin
      obtain ⟨s, hs'⟩ : ∃ s : ℝ, start row = s := ⟨_, (EReal.coe_toReal g4 g3).symm⟩
      have g := ht.1 hin
      rw [hs'] at g1 g2 g ⊢
      have g : s < t := by exact_mod_cast g
      exact part_lost hlr (e := -1) (Or.inr rfl) (by linarith) g1 g2 g1.le fun y hy => by have := EReal.coe_lt_coe_iff.1 hy.2; linarith
    · have : start row = row.l := by
        obtain ⟨seen, l, r, n⟩ := row
        cases seen with
        | «at» y => exact absurd rfl (hno y)
        | within a b => exact le_antisymm (not_lt.1 hin) L1
      exact ⟨0, le_rfl, fun σ _ => by rw [this]; simp [normalChance]⟩
  have right : ∃ c, 0 ≤ c ∧ ∀ σ, 0 < σ → normalChance t σ (stop row) row.r ≤ c * σ * normalChance t σ row.l row.r := by
    by_cases hin : row.EndsInside
    · obtain ⟨g1, g2, g3, g4⟩ := L5 hin
      obtain ⟨s, hs'⟩ : ∃ s : ℝ, stop row = s := ⟨_, (EReal.coe_toReal g4 g3).symm⟩
      have g := ht.2 hin
      rw [hs'] at g1 g2 g ⊢
      have g : t < s := by exact_mod_cast g
      exact part_lost hlr (e := 1) (Or.inl rfl) (by linarith) g2 g1 g1.le fun y hy => by have := EReal.coe_lt_coe_iff.1 hy.1; linarith
    · have : stop row = row.r := by
        obtain ⟨seen, l, r, n⟩ := row
        cases seen with
        | «at» y => exact absurd rfl (hno y)
        | within a b => exact le_antisymm L3 (not_lt.1 hin)
      exact ⟨0, le_rfl, fun σ _ => by rw [this]; simp [normalChance]⟩
  obtain ⟨c1, c10, H1⟩ := left
  obtain ⟨c2, c20, H2⟩ := right
  have low : Tendsto (fun σ : ℝ => row.n * log (1 - (c1 + c2) * σ)) (𝓝[>] 0) (𝓝 0) := by
    have : ContinuousAt (fun σ : ℝ => row.n * log (1 - (c1 + c2) * σ)) 0 := by
      refine continuousAt_const.mul (ContinuousAt.log (by fun_prop) (by norm_num))
    have := this.tendsto; simp only [mul_zero, sub_zero, log_one] at this
    exact this.mono_left nhdsWithin_le_nhds
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_
  · have small : ∀ᶠ σ : ℝ in 𝓝[>] 0, 0 < 1 - (c1 + c2) * σ := by
      have : Tendsto (fun σ : ℝ => 1 - (c1 + c2) * σ) (𝓝[>] 0) (𝓝 (1 - (c1 + c2) * 0)) := (Continuous.tendsto (by fun_prop) 0).mono_left nhdsWithin_le_nhds
      exact this.eventually_const_lt (by norm_num)
    filter_upwards [small, self_mem_nhdsWithin] with σ hσ s0
    have s0 : 0 < σ := s0
    have W := normalChance_pos (m := t) s0 hlr
    have p1 := chance_parts t σ row.l (start row) row.r
    have p2 := chance_parts t σ (start row) (stop row) row.r
    have := H1 σ s0; have := H2 σ s0
    have share : (1 - (c1 + c2) * σ) * normalChance t σ row.l row.r ≤ normalChance t σ (start row) (stop row) := by linarith
    have := log_le_log (mul_pos hσ W) share
    rw [log_mul hσ.ne' W.ne'] at this
    unfold LineRow.logLik
    cases hseen : row.seen with
    | «at» y => exact absurd hseen (hno y)
    | within a b =>
      simp only [start, stop, hseen] at this
      exact mul_le_mul_of_nonneg_left (by simp only; linarith) h.1.le
  · filter_upwards [self_mem_nhdsWithin] with σ s0
    have := (normal_no_more_than h hw (show 0 < σ from s0) t).1
    cases hseen : row.seen with
    | «at» y => exact absurd hseen (hno y)
    | within a b => simpa [roomBound, hseen] using this

lemma area_zero : area 0 = allArea / 2 := by have := area_neg 0; rw [neg_zero] at this; linarith

/-- The chance to be between the mean and an end on one side of it goes to one half. -/
lemma half_above (t : ℝ) {b : EReal} (hb : (t : EReal) < b) : Tendsto (fun σ => normalChance t σ t b) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have A := allArea_pos
  have e : (1 / 2 : ℝ) = (allArea - area 0) / allArea := by rw [area_zero]; field_simp; ring
  have z : ∀ σ : ℝ, areaE (std t σ t) = area 0 := fun σ => by rw [std_coe, sub_self, zero_div, areaE_coe]
  rw [e]
  simp only [normalChance, z]
  refine (Tendsto.sub_const ?_ _).div_const _
  induction b with
  | bot => exact absurd hb not_lt_bot
  | top => exact tendsto_const_nhds
  | coe b =>
    have : 0 < b - t := sub_pos.2 (by exact_mod_cast hb)
    have lim : Tendsto (fun σ : ℝ => (b - t) / σ) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero.const_mul_atTop this
    exact area_atTop.comp lim

lemma half_below (t : ℝ) {a : EReal} (ha : a < t) : Tendsto (fun σ => normalChance t σ a t) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have A := allArea_pos
  have e : (1 / 2 : ℝ) = (area 0 - 0) / allArea := by rw [area_zero]; field_simp; ring
  have z : ∀ σ : ℝ, areaE (std t σ t) = area 0 := fun σ => by rw [std_coe, sub_self, zero_div, areaE_coe]
  rw [e]
  simp only [normalChance, z]
  refine (Tendsto.const_sub _ ?_).div_const _
  induction a with
  | top => exact absurd ha not_top_lt
  | bot => exact tendsto_const_nhds
  | coe a =>
    have : a - t < 0 := sub_neg.2 (by exact_mod_cast ha)
    have lim : Tendsto (fun σ : ℝ => (a - t) / σ) (𝓝[>] 0) atBot := tendsto_inv_nhdsGT_zero.const_mul_atTop_of_neg this
    exact area_atBot.comp lim

/-- What a mean explains stays bounded from below as the spread goes to 0. An exact failure at the mean adds at least `-n log (σ √(2π))`. -/
lemma explained_stays {row : LineRow} (h : row.Legal) (hw : Within row) {t : ℝ} (ht : Explains t row) :
    (∃ K, ∀ᶠ σ in 𝓝[>] 0, K ≤ row.logLik t σ) ∧ ∀ y, row.seen = .at y → ∀ σ, 0 < σ → -row.n * log (σ * √(2 * π)) ≤ row.logLik t σ := by
  have hn := h.1
  have hlr := LineRow.window h
  have exact_ : ∀ y, row.seen = .at y → ∀ σ, 0 < σ → -row.n * log (σ * √(2 * π)) ≤ row.logLik t σ := fun y hy σ hs => by
    have e1 : row.StartsInside := by rw [LineRow.StartsInside, hy]; trivial
    have e2 : row.EndsInside := by rw [LineRow.EndsInside, hy]; exact hw y hy
    have a := ht.1 e1; have b := ht.2 e2
    rw [start, hy] at a; rw [stop, hy] at b
    obtain rfl : t = y := le_antisymm (EReal.coe_le_coe_iff.1 b) (EReal.coe_le_coe_iff.1 a)
    have W := normalChance_pos (m := t) hs hlr
    have := log_nonpos W.le (chance_le_one t hs row.l row.r)
    have D : log (normalDens t σ t) = -log (σ * √(2 * π)) := by
      rw [normalDens, sub_self, zero_div, allArea_eq, bell, ← log_inv]; congr 1; norm_num
    simp only [LineRow.logLik, hy, D]
    nlinarith
  refine ⟨?_, exact_⟩
  by_cases hat : ∃ y, row.seen = .at y
  · obtain ⟨y, hy⟩ := hat
    refine ⟨-row.n * log (1 * √(2 * π)), ?_⟩
    filter_upwards [Ioc_mem_nhdsGT one_pos] with σ hσ
    refine le_trans ?_ (exact_ y hy σ hσ.1)
    have s0 : 0 < σ := hσ.1
    have := log_le_log (by positivity) (mul_le_mul_of_nonneg_right hσ.2 (sqrt_nonneg (2 * π)))
    nlinarith
  have hno : ∀ y, row.seen ≠ .at y := fun y hy => hat ⟨y, hy⟩
  by_cases hroom : WithRoom t row
  · exact ⟨-1, (room_tends h hno hroom).eventually_const_le (by norm_num)⟩
  -- the mean is at an end
  refine ⟨row.n * log (1 / 4), ?_⟩
  have key : ∀ᶠ σ in 𝓝[>] (0 : ℝ), 1 / 4 ≤ normalChance t σ (start row) (stop row) := by
    have hlt : start row < stop row := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y => exact absurd rfl (hno y)
      | within a b => exact h.2.2.1
    unfold WithRoom at hroom
    rw [not_and_or] at hroom
    rcases hroom with hr | hr
    · push Not at hr
      have e : start row = t := le_antisymm (ht.1 hr.1) hr.2
      rw [e] at hlt ⊢
      exact (half_above t hlt).eventually_const_le (by norm_num)
    · push Not at hr
      have e : stop row = t := le_antisymm hr.2 (ht.2 hr.1)
      rw [e] at hlt ⊢
      exact (half_below t hlt).eventually_const_le (by norm_num)
  filter_upwards [key, self_mem_nhdsWithin] with σ hσ s0
  have s0 : 0 < σ := s0
  have W := normalChance_pos (m := t) s0 hlr
  have := log_nonpos W.le (chance_le_one t s0 row.l row.r)
  have := log_le_log (by norm_num) hσ
  unfold LineRow.logLik
  cases hseen : row.seen with
  | «at» y => exact absurd hseen (hno y)
  | within a b =>
    simp only [start, stop, hseen] at this
    exact mul_le_mul_of_nonneg_left (by simp only; linarith) hn.le

end Surpyval.PhOneCurveNormalRows

#print axioms Surpyval.PhOneCurveNormalRows.normal_missed
