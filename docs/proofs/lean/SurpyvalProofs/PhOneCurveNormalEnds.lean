import SurpyvalProofs.NormalSeparation
import SurpyvalProofs.Groups

/-!
# One row under a normal law: what it adds at most

Lemma 3 of `docs/proofs/ph_one_curve.rst` (`normal_no_more_than`, `room_bound_falls`), and the bound of its Theorem 7b (a) for a row that is missed (`normal_missed`). The ends of the curve that follow from them are in `PhOneCurveNormalCurve`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PhOneCurveNormalEnds

/-! ## Chances as integrals -/

/-- The numbers between two ends. -/
def stretch (a b : EReal) : Set ℝ := {y | a < (y : EReal) ∧ (y : EReal) < b}

lemma stretch_open (a b : EReal) : IsOpen (stretch a b) :=
  (isOpen_lt continuous_const continuous_coe_real_ereal).inter (isOpen_lt continuous_coe_real_ereal continuous_const)

lemma stretch_meas (a b : EReal) : MeasurableSet (stretch a b) := (stretch_open a b).measurableSet

lemma stretch_mono {l a b r : EReal} (h1 : l ≤ a) (h2 : b ≤ r) : stretch a b ⊆ stretch l r := fun _ h => ⟨h1.trans_lt h.1, h.2.trans_le h2⟩

lemma stretch_coe (a b : ℝ) : stretch a b = Ioo a b := by ext y; simp [stretch]

/-- One number has no area. -/
lemma point_null (a : EReal) : volume {y : ℝ | (y : EReal) = a} = 0 :=
  (show {y : ℝ | (y : EReal) = a}.Subsingleton from fun _ hx _ hy => EReal.coe_injective (hx.trans hy.symm)).measure_zero _

lemma stretch_parts {l a b : EReal} (h1 : l ≤ a) (h2 : a ≤ b) : stretch l b =ᵐ[volume] (stretch l a ∪ stretch a b : Set ℝ) := by
  filter_upwards [compl_mem_ae_iff.2 (point_null a)] with y hy
  refine ⟨fun h => ?_, fun h => ?_⟩
  · rcases lt_trichotomy (y : EReal) a with h3 | h3 | h3
    · exact Or.inl ⟨h.1, h3⟩
    · exact absurd h3 hy
    · exact Or.inr ⟨h3, h.2⟩
  · rcases h with h | h
    · exact ⟨h.1, h.2.trans_le h2⟩
    · exact ⟨h1.trans_lt h.1, h.2⟩

lemma stretch_disjoint (l a b : EReal) : Disjoint (stretch l a) (stretch a b) :=
  Set.disjoint_left.2 fun _ h h' => absurd (h.2.trans h'.1) (lt_irrefl _)

lemma stretch_add {l a b : EReal} (h1 : l ≤ a) (h2 : a ≤ b) {f : ℝ → ℝ} (hf : IntegrableOn f (stretch l b)) :
    ∫ y in stretch l b, f y = (∫ y in stretch l a, f y) + ∫ y in stretch a b, f y := by
  rw [setIntegral_congr_set (stretch_parts h1 h2)]
  exact setIntegral_union (stretch_disjoint l a b) (stretch_meas a b) (hf.mono_set (stretch_mono le_rfl h2)) (hf.mono_set (stretch_mono h1 le_rfl))

lemma dens_integrable (m : ℝ) {σ : ℝ} (hs : 0 < σ) : Integrable (normalDens m σ) := by
  rw [show normalDens m σ = ProbabilityTheory.gaussianPDFReal m (σ ^ 2).toNNReal from funext (normalDens_eq hs)]
  exact ProbabilityTheory.integrable_gaussianPDFReal _ _

/-- The chance of a stretch is the integral of the density over it. -/
lemma chance_integral (m : ℝ) {σ : ℝ} (hs : 0 < σ) {a b : EReal} (hab : a ≤ b) : normalChance m σ a b = ∫ y in stretch a b, normalDens m σ y := by
  have I := dens_integrable m hs
  have base : ∀ e : EReal, ∫ y in stretch ⊥ e, normalDens m σ y = normalChance m σ ⊥ e := fun e => by
    induction e with
    | bot =>
      have : stretch ⊥ ⊥ = ∅ := by ext y; simp [stretch]
      rw [this]; simp [normalChance]
    | top =>
      have : stretch ⊥ ⊤ = univ := by ext y; simp [stretch, EReal.bot_lt_coe, EReal.coe_lt_top]
      rw [this, setIntegral_univ, normalChance_all, show normalDens m σ = ProbabilityTheory.gaussianPDFReal m (σ ^ 2).toNNReal from funext (normalDens_eq hs)]
      exact ProbabilityTheory.integral_gaussianPDFReal_eq_one _ (by simp [hs.ne'])
    | coe x =>
      have e1 : stretch ⊥ x = Iio x := by ext y; simp [stretch, EReal.bot_lt_coe]
      have lim : Tendsto (fun x : ℝ => normalChance m σ ⊥ x) atBot (𝓝 0) := by
        have h1 : Tendsto (fun x : ℝ => (x - m) / σ) atBot atBot := (tendsto_atBot_add_const_right _ (-m) tendsto_id).atBot_div_const hs
        have := ((area_atBot.comp h1).sub_const 0).div_const allArea
        simpa [normalChance, Function.comp_def] using this
      rw [e1, ← integral_Iic_eq_integral_Iio]
      simpa using integral_Iic_of_hasDerivAt_of_tendsto' (fun y _ => hasDeriv_normalChance (m := m) hs y) I.integrableOn lim
  have := stretch_add bot_le hab I.integrableOn
  rw [base, base] at this
  rw [← sub_eq_iff_eq_add'.2 this]
  simp only [normalChance]; ring

lemma chance_mono (m : ℝ) {σ : ℝ} (hs : 0 < σ) {l a b r : EReal} (h1 : l ≤ a) (h3 : b ≤ r) : normalChance m σ a b ≤ normalChance m σ l r := by
  have mono := areaE_strictMono.monotone; have st := (std_strictMono (m := m) hs).monotone
  exact div_le_div_of_nonneg_right (sub_le_sub (mono (st h3)) (mono (st h1))) allArea_pos.le

lemma chance_le_one (m : ℝ) {σ : ℝ} (hs : 0 < σ) (a b : EReal) : normalChance m σ a b ≤ 1 :=
  (chance_mono m hs bot_le le_top).trans_eq normalChance_all

lemma chance_parts (m σ : ℝ) (a b c : EReal) : normalChance m σ a c = normalChance m σ a b + normalChance m σ b c := by
  simp only [normalChance]; ring

/-- The density at one place from that at another. -/
lemma dens_ratio (m : ℝ) {σ : ℝ} (hs : 0 < σ) (y z : ℝ) : normalDens m σ z = normalDens m σ y * exp (-((z - m) ^ 2 - (y - m) ^ 2) / (2 * σ ^ 2)) := by
  unfold normalDens bell
  rw [div_mul_eq_mul_div, ← exp_add]
  congr 2; field_simp; ring

/-- An integral over a stretch, from a place in one of the two directions. -/
lemma integral_from (S : Set ℝ) (y : ℝ) {e : ℝ} (he : e = 1 ∨ e = -1) (f : ℝ → ℝ) : ∫ u in {u | y + e * u ∈ S}, f (y + e * u) = ∫ z in S, f z := by
  rcases he with rfl | rfl
  · simp only [one_mul]
    exact (measurePreserving_add_left volume y).setIntegral_preimage_emb (measurableEmbedding_addLeft y) f S
  · simp only [neg_one_mul, ← sub_eq_add_neg]
    exact (Measure.measurePreserving_sub_left volume y).setIntegral_preimage_emb (MeasurableEquiv.subLeft y).measurableEmbedding f S

lemma integrable_from {S : Set ℝ} (y : ℝ) {e : ℝ} (he : e = 1 ∨ e = -1) {f : ℝ → ℝ} (hf : Integrable f) : IntegrableOn (fun u => f (y + e * u)) S := by
  rcases he with rfl | rfl
  · simp only [one_mul]; exact (hf.comp_add_left y).integrableOn
  · simp only [neg_one_mul, ← sub_eq_add_neg]; exact (hf.comp_sub_left y).integrableOn

lemma square_integrable {σ : ℝ} (hs : 0 < σ) : Integrable fun u : ℝ => exp (-u ^ 2 / (2 * σ ^ 2)) := by
  have := integrable_exp_neg_mul_sq (b := 1 / (2 * σ ^ 2)) (by positivity)
  exact this.congr (Eventually.of_forall fun u => by simp only; congr 1; ring)

lemma meas_from {S : Set ℝ} (hS : MeasurableSet S) (y e : ℝ) : MeasurableSet {u : ℝ | y + e * u ∈ S} := by
  exact (show Measurable fun u : ℝ => y + e * u by fun_prop) hS

/-! ## Lemma 3 -/

/-- `∫ e^(-u²/(2σ²)) du` from 0 to `d`. -/
noncomputable def room (σ : ℝ) (d : EReal) : ℝ := ∫ u in stretch 0 d, exp (-u ^ 2 / (2 * σ ^ 2))

/-- The lesser of the ways from a failure to the two ends of its window. -/
noncomputable def way (y : ℝ) (l r : EReal) : EReal := min ((y : EReal) - l) (r - y)

lemma way_spec {y u : ℝ} {l r : EReal} (hu : u ∈ stretch 0 (way y l r)) {e : ℝ} (he : e = 1 ∨ e = -1) (hl : l < y) (hr : (y : EReal) < r) : y + e * u ∈ stretch l r := by
  obtain ⟨u0, u1⟩ := hu
  obtain ⟨h1, h2⟩ := lt_min_iff.1 u1
  have u0 : 0 < u := by exact_mod_cast u0
  have a : ((y - u : ℝ) : EReal) > l := by
    induction l with
    | bot => exact EReal.bot_lt_coe _
    | top => exact absurd hl not_top_lt
    | coe l => rw [← EReal.coe_sub, EReal.coe_lt_coe_iff] at h1; exact EReal.coe_lt_coe_iff.2 (by linarith)
  have b : ((y + u : ℝ) : EReal) < r := by
    induction r with
    | bot => exact absurd hr not_lt_bot
    | top => exact EReal.coe_lt_top _
    | coe r => rw [← EReal.coe_sub, EReal.coe_lt_coe_iff] at h2; exact EReal.coe_lt_coe_iff.2 (by linarith)
  have hl' : l < ((y + u : ℝ) : EReal) := hl.trans (EReal.coe_lt_coe_iff.2 (by linarith))
  have hr' : ((y - u : ℝ) : EReal) < r := (EReal.coe_lt_coe_iff.2 (by linarith : y - u < y)).trans hr
  rcases he with rfl | rfl
  · rw [one_mul]; exact ⟨hl', b⟩
  · rw [neg_one_mul, ← sub_eq_add_neg]; exact ⟨a, hr'⟩

lemma way_pos {y : ℝ} {l r : EReal} (hl : l < y) (hr : (y : EReal) < r) : 0 < way y l r :=
  lt_min (EReal.sub_pos.2 hl) (EReal.sub_pos.2 hr)

/-- An open stretch from 0 has a part `(0, x)`. -/
lemma some_way {d : EReal} (hd : 0 < d) : ∃ x : ℝ, 0 < x ∧ (x : EReal) ≤ d := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 hd
  exact ⟨x, by exact_mod_cast h1, h2.le⟩

lemma room_pos {σ : ℝ} (hs : 0 < σ) {d : EReal} (hd : 0 < d) : 0 < room σ d := by
  obtain ⟨x, x0, xd⟩ := some_way hd
  refine (setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun u => (exp_pos _).le) (square_integrable hs).integrableOn).2 ?_
  have : Function.support (fun u : ℝ => exp (-u ^ 2 / (2 * σ ^ 2))) = univ := by ext u; simp [(exp_pos _).ne']
  rw [this, univ_inter]
  refine lt_of_lt_of_le ?_ (measure_mono (stretch_mono le_rfl xd))
  rw [show (0 : EReal) = ((0 : ℝ) : EReal) from rfl, stretch_coe, Real.volume_Ioo]
  simpa using x0

/-- The number in Lemma 3 rises in the spread. -/
lemma room_strictMono {d : EReal} (hd : 0 < d) : StrictMonoOn (fun σ => room σ d) (Ioi 0) := fun σ hs σ' hs' h => by
  have hs : 0 < σ := hs; have hs' : 0 < σ' := hs'
  obtain ⟨x, x0, xd⟩ := some_way hd
  have lt : ∀ u : ℝ, u ≠ 0 → exp (-u ^ 2 / (2 * σ ^ 2)) < exp (-u ^ 2 / (2 * σ' ^ 2)) := fun u hu => by
    have : 0 < u ^ 2 := by positivity
    rw [exp_lt_exp, neg_div, neg_div, neg_lt_neg_iff]
    exact div_lt_div_of_pos_left this (by positivity) (by nlinarith)
  refine sub_pos.1 ?_
  unfold room
  rw [← integral_sub (square_integrable hs').integrableOn (square_integrable hs).integrableOn]
  refine (setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun u => ?_) ((square_integrable hs').sub (square_integrable hs)).integrableOn).2 ?_
  · rcases eq_or_ne u 0 with rfl | hu
    · simp
    · exact sub_nonneg.2 (lt u hu).le
  · refine lt_of_lt_of_le ?_ (measure_mono (show Ioo 0 x ⊆ _ from fun u hu => ⟨(sub_pos.2 (lt u hu.1.ne')).ne', by exact_mod_cast hu.1, lt_of_lt_of_le (by exact_mod_cast hu.2) xd⟩))
    rw [Real.volume_Ioo]; simpa using x0

/-- The chance of the window is at least the density times the room. -/
lemma window_room (m : ℝ) {σ : ℝ} (hs : 0 < σ) {l r : EReal} {y : ℝ} (hl : l < y) (hr : (y : EReal) < r) : normalDens m σ y * room σ (way y l r) ≤ normalChance m σ l r := by
  obtain ⟨e, he, hem⟩ : ∃ e : ℝ, (e = 1 ∨ e = -1) ∧ e * (y - m) ≤ 0 := by
    rcases le_total y m with h | h
    · exact ⟨1, Or.inl rfl, by linarith⟩
    · exact ⟨-1, Or.inr rfl, by linarith⟩
  have e2 : e ^ 2 = 1 := by rcases he with rfl | rfl <;> norm_num
  have D := normalDens_pos (m := m) hs
  rw [chance_integral m hs (hl.trans hr).le, ← integral_from (stretch l r) y he, room, ← integral_const_mul]
  refine (setIntegral_mono_on ((square_integrable hs).const_mul _).integrableOn (integrable_from y he (dens_integrable m hs)) (stretch_meas _ _) fun u hu => ?_).trans
    (setIntegral_mono_set (integrable_from y he (dens_integrable m hs)) (Eventually.of_forall fun u => (D _).le) (Eventually.of_forall fun u hu => way_spec hu he hl hr))
  rw [dens_ratio m hs y (y + e * u)]
  refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (D _).le
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have u0 : 0 < u := by exact_mod_cast hu.1
  nlinarith [mul_nonneg u0.le (neg_nonneg.2 hem)]

/-- What Lemma 3 says a row adds at most. -/
noncomputable def roomBound (σ : ℝ) (row : LineRow) : ℝ :=
  match row.seen with
  | .at y => -row.n * log (room σ (way y row.l row.r))
  | .within _ _ => 0

/-- An exact failure is inside its window, before its end. (Legal rows have it after the start.) -/
def Within (row : LineRow) : Prop := ∀ y, row.seen = .at y → (y : EReal) < row.r

/-- **Lemma 3** of ph_one_curve.rst. Whatever the mean is, an exact failure inside its window adds at most `-n log ∫₀ᵈ e^(-u²/(2σ²)) du`, with `d` the lesser of its ways to the two ends of the window, and any other row at most 0, and less than 0 if it says something. -/
theorem normal_no_more_than {row : LineRow} (h : row.Legal) (hw : Within row) {σ : ℝ} (hs : 0 < σ) (m : ℝ) :
    row.logLik m σ ≤ roomBound σ row ∧ ((∀ y, row.seen ≠ .at y) → row.Says → row.logLik m σ < 0) := by
  have W := normalChance_pos (m := m) hs (LineRow.window h)
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  simp only at hn
  cases seen with
  | «at» y =>
    refine ⟨?_, fun hno => absurd rfl (hno y)⟩
    have hr := hw y rfl
    have R := room_pos hs (way_pos h.1 hr)
    have D := normalDens_pos (m := m) hs y
    have := log_le_log (mul_pos D R) (window_room m hs h.1 hr)
    rw [log_mul D.ne' R.ne'] at this
    simp only [LineRow.logLik, roomBound]
    nlinarith
  | within a b =>
    have S := normalChance_pos (m := m) hs h.2.1
    refine ⟨mul_nonpos_of_nonneg_of_nonpos hn.le (sub_nonpos.2 (log_le_log S (chance_mono m hs h.1 h.2.2))), fun _ hsay => mul_neg_of_pos_of_neg hn (sub_neg.2 (log_lt_log S ?_))⟩
    have st := std_strictMono (m := m) hs
    refine div_lt_div_of_pos_right ?_ allArea_pos
    rcases hsay with h1 | h1
    · have := areaE_strictMono.monotone (st.monotone h.2.2); have := areaE_strictMono (st h1); linarith
    · have := areaE_strictMono (st h1); have := areaE_strictMono.monotone (st.monotone h.1); linarith

/-- **Lemma 3** of ph_one_curve.rst, that its bound falls in the spread. -/
theorem room_bound_falls {row : LineRow} (h : row.Legal) (hw : Within row) {y : ℝ} (hy : row.seen = .at y) : StrictAntiOn (fun σ => roomBound σ row) (Ioi 0) := fun σ hs σ' hs' hlt => by
  have hl : row.l < y := by have := h.2; rw [hy] at this; exact this.1
  have W := way_pos hl (hw y hy)
  have := log_lt_log (room_pos hs W) (room_strictMono W hs hs' hlt)
  simp only [roomBound, hy]
  nlinarith [h.1]

lemma roomBound_anti {row : LineRow} (h : row.Legal) (hw : Within row) : AntitoneOn (fun σ => roomBound σ row) (Ioi 0) := by
  cases hy : row.seen with
  | «at» y => exact (room_bound_falls h hw hy).antitoneOn
  | within a b => intro _ _ _ _ _; simp [roomBound, hy]

/-! ## A row that is missed -/

/-- Beyond a place `s` that is `d` or more from the mean, in the direction `e` away from it. -/
lemma beyond (m : ℝ) {σ : ℝ} (hs : 0 < σ) {l r : EReal} (hlr : l ≤ r) {s d e : ℝ} (he : e = 1 ∨ e = -1) (hd : 0 < d) (hq : d ≤ e * (s - m))
    (hin : ∀ u ∈ Ioo (d / 2) d, s - e * u ∈ stretch l r) :
    normalDens m σ s ≤ 2 / d * exp (-(3 * d ^ 2 / (8 * σ ^ 2))) * normalChance m σ l r ∧
      ∀ a b : EReal, a ≤ b → (∀ y ∈ stretch a b, 0 < e * (y - s)) → normalChance m σ a b ≤ σ * √(2 * π) / d * exp (-(3 * d ^ 2 / (8 * σ ^ 2))) * normalChance m σ l r := by
  have e2 : e ^ 2 = 1 := by rcases he with rfl | rfl <;> norm_num
  have he' : -e = 1 ∨ -e = -1 := by rcases he with rfl | rfl <;> norm_num
  have D := normalDens_pos (m := m) hs
  have q0 : 0 < e * (s - m) := hd.trans_le hq
  have I := dens_integrable m hs
  -- the window has at least the density at the middle
  have low : d / 2 * normalDens m σ (s - e * (d / 2)) ≤ normalChance m σ l r := by
    rw [chance_integral m hs hlr, ← integral_from (stretch l r) s he']
    have c : ∫ u in Ioo (d / 2) d, normalDens m σ (s - e * (d / 2)) = d / 2 * normalDens m σ (s - e * (d / 2)) := by
      rw [setIntegral_const, measureReal_def, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith), smul_eq_mul]; ring
    rw [← c]
    refine (setIntegral_mono_on (integrableOn_const (by simp)) (integrable_from s he' I) measurableSet_Ioo fun u hu => ?_).trans
      (setIntegral_mono_set (integrable_from s he' I) (Eventually.of_forall fun u => (D _).le) (Eventually.of_forall fun u hu => by
        have := hin u hu; rw [mem_ofPred_eq]; rwa [neg_mul, ← sub_eq_add_neg]))
    rw [dens_ratio m hs (s - e * (d / 2)) (s + -e * u)]
    refine le_mul_of_one_le_right (D _).le (one_le_exp (div_nonneg ?_ (by positivity)))
    obtain ⟨h1, h2⟩ := hu
    have : (s + -e * u - m) ^ 2 - (s - e * (d / 2) - m) ^ 2 = -((u - d / 2) * (2 * (e * (s - m)) - e ^ 2 * (u + d / 2))) := by ring
    rw [this, e2, neg_neg]
    exact mul_nonneg (by linarith) (by linarith)
  -- the density falls from there to `s`
  have fall : normalDens m σ s ≤ normalDens m σ (s - e * (d / 2)) * exp (-(3 * d ^ 2 / (8 * σ ^ 2))) := by
    rw [dens_ratio m hs (s - e * (d / 2)) s]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) (D _).le
    rw [neg_div, neg_le_neg_iff, div_le_div_iff₀ (by positivity) (by positivity)]
    have : (s - m) ^ 2 - (s - e * (d / 2) - m) ^ 2 = d * (e * (s - m)) - e ^ 2 * (d ^ 2 / 4) := by ring
    rw [this, e2]
    have : 3 * d ^ 2 / 4 ≤ d * (e * (s - m)) - 1 * (d ^ 2 / 4) := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_right this (sq_nonneg σ)]
  have first : normalDens m σ s ≤ 2 / d * exp (-(3 * d ^ 2 / (8 * σ ^ 2))) * normalChance m σ l r := by
    refine fall.trans ?_
    have := mul_le_mul_of_nonneg_left low (show 0 ≤ 2 / d * exp (-(3 * d ^ 2 / (8 * σ ^ 2))) by positivity)
    refine le_trans (le_of_eq ?_) this
    field_simp
  refine ⟨first, fun a b hab hb => ?_⟩
  -- what is beyond `s` has at most the density at `s` times half a bell
  have G : ∫ u in Ioi (0 : ℝ), exp (-u ^ 2 / (2 * σ ^ 2)) = σ * √(2 * π) / 2 := by
    have := integral_gaussian_Ioi (1 / (2 * σ ^ 2))
    rw [show π / (1 / (2 * σ ^ 2)) = σ ^ 2 * (2 * π) by field_simp, sqrt_mul (sq_nonneg σ), sqrt_sq hs.le] at this
    rw [← this]; congr 1; funext u; congr 1; ring
  have up : normalChance m σ a b ≤ normalDens m σ s * (σ * √(2 * π) / 2) := by
    rw [chance_integral m hs hab, ← integral_from (stretch a b) s he, ← G, ← integral_const_mul]
    refine (setIntegral_mono_on (integrable_from s he I) ((square_integrable hs).const_mul _).integrableOn (meas_from (stretch_meas a b) s e) fun u hu => ?_).trans
      (setIntegral_mono_set ((square_integrable hs).const_mul _).integrableOn (Eventually.of_forall fun u => (mul_pos (D _) (exp_pos _)).le) (Eventually.of_forall fun u hu => ?_))
    all_goals
      have u0 := hb _ hu
      rw [add_sub_cancel_left, ← mul_assoc, ← sq, e2, one_mul] at u0
    · rw [dens_ratio m hs s (s + e * u)]
      refine mul_le_mul_of_nonneg_left (exp_le_exp.2 (div_le_div_of_nonneg_right ?_ (by positivity))) (D _).le
      have : (s + e * u - m) ^ 2 - (s - m) ^ 2 = 2 * u * (e * (s - m)) + e ^ 2 * u ^ 2 := by ring
      rw [this, e2]; nlinarith [mul_pos u0 q0]
    · exact u0
  refine up.trans ((mul_le_mul_of_nonneg_right first (by positivity)).trans (le_of_eq ?_))
  ring

end Surpyval.PhOneCurveNormalEnds

#print axioms Surpyval.PhOneCurveNormalEnds.normal_no_more_than
#print axioms Surpyval.PhOneCurveNormalEnds.room_bound_falls
