import SurpyvalProofs.TruncatedBestFlat
import SurpyvalProofs.NormalDirectAnyRows

/-!
# The limit laws of failures in any windows, for Theorem 8

`docs/proofs/truncated.rst`, Theorem 8. For failures at known times the four limits of Theorem 1 are one family: the laws `exp (-H y)` cut to the windows, `H` above 0, below 0 or 0
(`limits_are_tilts`). `Carries` says for which `H` the law is one in the window. If there is such an `H`, and no single time explains every row, the highest of the values is reached
(`tilt_reached`), and at such an `H` the failures have the mean of the law (`balance`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.TruncatedBestTilt

open TruncatedDefinitions TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedFour TruncatedBestNear NormalDirectAnyWindow

/-! ## One window -/

/-- `exp (-H y)` can be a law in the window: it falls where there is no upper limit, and rises where there is no lower one. -/
def Carries (l r : EReal) (H : ℝ) : Prop := (l = ⊥ → H < 0) ∧ (r = ⊤ → 0 < H)

/-- The integral of `exp (-H y)` over the window. -/
noncomputable def size (l r : EReal) (H : ℝ) : ℝ := ∫ y in cut l r, exp (-(H * y))

/-- The integral of `y ^ j exp (-H y)` over the window. -/
noncomputable def moment (l r : EReal) (j : ℕ) (H : ℝ) : ℝ := ∫ y in cut l r, y ^ j * exp (-(H * y))

lemma cut_ae (l r : EReal) : cut l r =ᵐ[volume] win l r := by
  refine ae_eq_set.mpr ⟨measure_mono_null (t := {r.toReal}) (fun y hy => ?_) (by simp), ?_⟩
  · obtain ⟨⟨h1, h2⟩, h3⟩ := hy
    have : (y : EReal) = r := le_antisymm h2 (not_lt.mp fun h => h3 ⟨h1, h⟩)
    rw [mem_singleton_iff, ← this, EReal.toReal_coe]
  · have : win l r \ cut l r = ∅ := sdiff_eq_empty.mpr fun y hy => ⟨hy.1, hy.2.le⟩
    rw [this, measure_empty]

lemma cut_win {l r : EReal} (f : ℝ → ℝ) : ∫ y in cut l r, f y = ∫ y in win l r, f y := setIntegral_congr_set (cut_ae l r)

section
variable {l r : EReal} {H : ℝ}

lemma carries_open (l r : EReal) : IsOpen {H | Carries l r H} := by
  have a : IsOpen {H : ℝ | l = ⊥ → H < 0} := by by_cases h : l = ⊥ <;> simp [h]; exact isOpen_Iio
  have b : IsOpen {H : ℝ | r = ⊤ → 0 < H} := by by_cases h : r = ⊤ <;> simp [h]; exact isOpen_Ioi
  exact a.inter b

lemma win_integrable (h : Carries l r H) : IntegrableOn (fun y => exp (-(H * y))) (win l r) := by
  have low : ∀ y : ℝ, l ≠ ⊥ → y ∈ win l r → l.toReal < y := fun y hl hy => by
    have := hy.1; rw [← EReal.coe_toReal (ne_top_of_lt hy.1) hl] at this; exact EReal.coe_lt_coe_iff.mp this
  have high : ∀ y : ℝ, r ≠ ⊤ → y ∈ win l r → y < r.toReal := fun y hr hy => by
    have := hy.2; rw [← EReal.coe_toReal hr (ne_bot_of_gt hy.2)] at this; exact EReal.coe_lt_coe_iff.mp this
  have e : (fun y => exp (-(H * y))) = fun y => exp (-H * y) := by funext y; rw [neg_mul]
  by_cases hl : l = ⊥
  · have hH := h.1 hl
    have hr : r ≠ ⊤ := fun c => lt_asymm hH (h.2 c)
    rw [e]; exact (integrableOn_exp_mul_Iic (neg_pos.mpr hH) r.toReal).mono_set fun y hy => (high y hr hy).le
  · by_cases hr : r = ⊤
    · rw [e]; exact (integrableOn_exp_mul_Ioi (neg_lt_zero.mpr (h.2 hr)) l.toReal).mono_set fun y hy => low y hl hy
    · exact ((by fun_prop : Continuous fun y => exp (-(H * y))).integrableOn_Icc (a := l.toReal) (b := r.toReal)).mono_set fun y hy => ⟨(low y hl hy).le, (high y hr hy).le⟩

/-- The rate is inside the set of the rates at which the integral is finite. -/
lemma inside (h : Carries l r H) : -H ∈ interior (integrableExpSet (id : ℝ → ℝ) (volume.restrict (win l r))) := by
  refine mem_interior.mpr ⟨{t | Carries l r (-t)}, fun t ht => ?_, (carries_open l r).preimage continuous_neg, by simpa using h⟩
  have := win_integrable (show Carries l r (-t) from ht)
  simpa [integrableExpSet, IntegrableOn] using this

lemma moment_integrable (h : Carries l r H) (j : ℕ) : IntegrableOn (fun y => y ^ j * exp (-(H * y))) (win l r) := by
  have := integrable_pow_mul_exp_of_mem_interior_integrableExpSet (inside h) j
  simpa [IntegrableOn] using this

lemma size_deriv (h : Carries l r H) : HasDerivAt (size l r) (-moment l r 1 H) H := by
  have e : size l r = fun H => mgf (id : ℝ → ℝ) (volume.restrict (win l r)) (-H) := by
    funext H; rw [size, cut_win, mgf]; simp
  have d := (hasDerivAt_mgf (inside h)).comp H (hasDerivAt_neg H)
  rw [e]
  refine d.congr_deriv ?_
  rw [moment, cut_win]; simp

/-- The integral is at least that over a stretch of the window. -/
lemma size_ge (h : Carries l r H) {p q m : ℝ} (hp : l ≤ p) (hq : (q : EReal) ≤ r) (hpq : p ≤ q) (hm : ∀ y ∈ Ioo p q, m ≤ exp (-(H * y))) : (q - p) * m ≤ size l r H := by
  have sub : Ioo p q ⊆ win l r := fun y hy => ⟨hp.trans_lt (EReal.coe_lt_coe_iff.mpr hy.1), (EReal.coe_lt_coe_iff.mpr hy.2).trans_le hq⟩
  rw [size, cut_win]
  refine le_trans ?_ (setIntegral_mono_set (win_integrable h) (.of_forall fun y => (exp_pos _).le) (.of_forall sub))
  have c : ∫ _ in Ioo p q, m = (q - p) * m := by rw [setIntegral_const]; simp [hpq]
  rw [← c]
  exact setIntegral_mono_on (integrableOn_const (by simp)) ((win_integrable h).mono_set sub) measurableSet_Ioo hm

lemma size_pos (h : Carries l r H) (hw : l < r) : 0 < size l r H := by
  obtain ⟨p, hp, hp'⟩ := EReal.lt_iff_exists_real_btwn.mp hw
  obtain ⟨q, hq, hq'⟩ := EReal.lt_iff_exists_real_btwn.mp hp'
  have hpq := EReal.coe_lt_coe_iff.mp hq
  refine lt_of_lt_of_le ?_ (size_ge h (p := p) (q := q) (m := exp (-(|H| * (|p| + |q|)))) hp.le hq'.le hpq.le fun y hy => exp_le_exp.mpr (neg_le_neg ?_))
  · exact mul_pos (sub_pos.mpr hpq) (exp_pos _)
  · have : |y| ≤ |p| + |q| := abs_le.mpr ⟨by linarith [neg_abs_le p, hy.1, abs_nonneg q], by linarith [le_abs_self q, hy.2, abs_nonneg p]⟩
    calc H * y ≤ |H * y| := le_abs_self _
      _ = |H| * |y| := abs_mul _ _
      _ ≤ _ := mul_le_mul_of_nonneg_left this (abs_nonneg _)

/-- What a failure at `y` has under the law `exp (-H y)` cut to its window: the log of its density. -/
noncomputable def unit (l r : EReal) (y H : ℝ) : ℝ := -(H * y) - log (size l r H)

lemma unit_deriv (h : Carries l r H) (hw : l < r) (y : ℝ) : HasDerivAt (unit l r y) (moment l r 1 H / size l r H - y) H := by
  refine ((((hasDerivAt_id H).mul_const y).neg).sub ((size_deriv h).log (size_pos h hw).ne')).congr_deriv ?_
  ring

/-- From a stretch of the window. -/
lemma unit_le (h : Carries l r H) {y p q c : ℝ} (hp : l ≤ p) (hq : (q : EReal) ≤ r) (hpq : p < q) (hm : ∀ x ∈ Ioo p q, H * x ≤ c) : unit l r y H ≤ c - H * y - log (q - p) := by
  have := size_ge h hp hq hpq.le fun x hx => exp_le_exp.mpr (neg_le_neg (hm x hx))
  have k := log_le_log (mul_pos (sub_pos.mpr hpq) (exp_pos _)) this
  rw [log_mul (sub_pos.mpr hpq).ne' (exp_pos _).ne', log_exp] at k
  unfold unit; linarith

/-- It grows with `H`, either way, not faster than a log. -/
lemma unit_slow {y : ℝ} (hl : l < y) (hr : (y : EReal) ≤ r) : ∃ K, ∀ H, Carries l r H → unit l r y H ≤ K + log (1 + |H|) := by
  obtain ⟨p, hp, hpy⟩ := EReal.lt_iff_exists_real_btwn.mp hl
  have hpy := sub_pos.mpr (EReal.coe_lt_coe_iff.mp hpy)
  refine ⟨(y - p) - log (y - p), fun H h => ?_⟩
  have a : 0 < 1 + |H| := by positivity
  have e0 : 0 < (y - p) / (1 + |H|) := div_pos hpy a
  have e1 : (y - p) / (1 + |H|) ≤ y - p := div_le_self hpy.le (by linarith [abs_nonneg H])
  have e2 : |H| * ((y - p) / (1 + |H|)) ≤ y - p := by
    rw [← mul_div_assoc, div_le_iff₀ a]; nlinarith [abs_nonneg H]
  have := unit_le (y := y) (c := H * y + (y - p)) h (p := y - (y - p) / (1 + |H|)) (q := y) (hp.le.trans (EReal.coe_le_coe_iff.mpr (by linarith))) hr (by linarith) fun x hx => by
    have k1 : H * (x - y) ≤ |H| * |x - y| := by rw [← abs_mul]; exact le_abs_self _
    have k2 : |x - y| ≤ (y - p) / (1 + |H|) := abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩
    have k3 := mul_le_mul_of_nonneg_left k2 (abs_nonneg H)
    linarith
  rw [show y - (y - (y - p) / (1 + |H|)) = (y - p) / (1 + |H|) by ring, log_div hpy.ne' a.ne'] at this
  linarith

/-- For large `H` it falls as a line. -/
lemma unit_up {y : ℝ} (hl : l < y) (hr : (y : EReal) ≤ r) : ∃ K c, 0 < c ∧ ∀ H, 0 ≤ H → Carries l r H → unit l r y H ≤ K - c * |H| := by
  obtain ⟨p, hp, hpy⟩ := EReal.lt_iff_exists_real_btwn.mp hl
  have hpy := EReal.coe_lt_coe_iff.mp hpy
  refine ⟨-log ((p + y) / 2 - p), y - (p + y) / 2, by linarith, fun H h0 h => ?_⟩
  have := unit_le (y := y) (c := H * ((p + y) / 2)) h (p := p) (q := (p + y) / 2) hp.le ((EReal.coe_le_coe_iff.mpr (by linarith)).trans hr) (by linarith) fun x hx => mul_le_mul_of_nonneg_left hx.2.le h0
  rw [abs_of_nonneg h0]; linarith

/-- And for `H` far below 0, if the failure is not at the end of the window. -/
lemma unit_down {y : ℝ} (hl : l < y) (hr : (y : EReal) < r) : ∃ K c, 0 < c ∧ ∀ H, H ≤ 0 → Carries l r H → unit l r y H ≤ K - c * |H| := by
  obtain ⟨q, hq, hqr⟩ := EReal.lt_iff_exists_real_btwn.mp hr
  have hq := EReal.coe_lt_coe_iff.mp hq
  refine ⟨-log (q - (y + q) / 2), (y + q) / 2 - y, by linarith, fun H h0 h => ?_⟩
  have := unit_le (y := y) (c := H * ((y + q) / 2)) h (p := (y + q) / 2) (q := q) (hl.le.trans (EReal.coe_le_coe_iff.mpr (by linarith))) hqr.le (by linarith) fun x hx => mul_le_mul_of_nonpos_left hx.1.le h0
  rw [abs_of_nonpos h0]; linarith

/-- Where the window has an open end it goes down without end as `H` goes to 0. -/
lemma unit_open {y : ℝ} (hl : l < y) (hr : (y : EReal) ≤ r) (ho : l = ⊥ ∨ r = ⊤) (h : Carries l r H) : unit l r y H ≤ 1 + log |H| := by
  rcases ho with rfl | rfl
  · have h0 := h.1 rfl
    have a : 0 < 1 / |H| := by rw [abs_of_neg h0]; exact one_div_pos.mpr (neg_pos.mpr h0)
    have := unit_le (y := y) (c := H * y + 1) h (p := y - 1 / |H|) (q := y) bot_le hr (by linarith) fun x hx => by
      have k := mul_le_mul_of_nonpos_left hx.1.le h0.le
      have : H * (y - 1 / |H|) = H * y + 1 := by rw [abs_of_neg h0]; have := h0.ne; field_simp; ring
      linarith
    rw [show y - (y - 1 / |H|) = 1 / |H| by ring, one_div, log_inv] at this; linarith
  · have h0 := h.2 rfl
    have a : 0 < 1 / |H| := by rw [abs_of_pos h0]; exact one_div_pos.mpr h0
    have := unit_le (y := y) (c := H * y + 1) h (p := y) (q := y + 1 / |H|) hl.le le_top (by linarith) fun x hx => by
      have k := mul_le_mul_of_nonneg_left hx.2.le h0.le
      have : H * (y + 1 / |H|) = H * y + 1 := by rw [abs_of_pos h0]; field_simp
      linarith
    rw [show y + 1 / |H| - y = 1 / |H| by ring, one_div, log_inv] at this; linarith

/-- The mirror image of a window. -/
lemma moment_flip (l r : EReal) (j : ℕ) (H : ℝ) : moment (-r) (-l) j H = (-1) ^ j * moment l r j (-H) := by
  rw [moment, moment, cut_win, cut_win, ← integral_const_mul, ← integral_indicator (win_open _ _).measurableSet, ← integral_indicator (win_open _ _).measurableSet,
    ← integral_neg_eq_self]
  congr 1; funext y
  have : -y ∈ win (-r) (-l) ↔ y ∈ win l r := by
    simp only [win, mem_ofPred_eq, EReal.coe_neg, EReal.neg_lt_neg_iff]; exact and_comm
  by_cases hy : y ∈ win l r
  · rw [indicator_of_mem hy, indicator_of_mem (this.mpr hy), neg_pow]; ring_nf
  · rw [indicator_of_notMem hy, indicator_of_notMem (fun h => hy (this.mp h))]

lemma size_eq (l r : EReal) (H : ℝ) : size l r H = moment l r 0 H := by simp [size, moment]

lemma size_flip (l r : EReal) (H : ℝ) : size (-r) (-l) H = size l r (-H) := by rw [size_eq, size_eq, moment_flip, pow_zero, one_mul]
end

/-! ## All rows -/

variable {ι : Type*} {D : ι → LineRow}

/-- Every row is a failure at a known time. -/
def Exact (D : ι → LineRow) : Prop := ∀ i, ∃ y : ℝ, (D i).seen = .at y

/-- `exp (-H y)` can be a law in every window. -/
def AllCarry (D : ι → LineRow) (H : ℝ) : Prop := ∀ i, Carries (D i).l (D i).r H

/-- The time of a failure. -/
noncomputable def age (row : LineRow) : ℝ := row.starts.toReal

/-- The log-likelihood of the law `exp (-H y)` cut to the windows; `H` can be above 0, below 0 or 0. -/
noncomputable def tiltValue [Fintype ι] (D : ι → LineRow) (H : ℝ) : ℝ := ∑ i, (D i).n * (-(H * age (D i)) - log (∫ y in cut (D i).l (D i).r, exp (-(H * y))))

lemma row_facts (hD : ∀ i, (D i).Legal) (hE : Exact D) (i : ι) :
    (D i).seen = .at (age (D i)) ∧ (D i).l < age (D i) ∧ (age (D i) : EReal) ≤ (D i).r ∧ 0 < (D i).n ∧ (D i).l < (D i).r := by
  obtain ⟨y, e⟩ := hE i
  have a : age (D i) = y := by simp [age, LineRow.starts, e]
  have h := hD i
  rw [LineRow.Legal, e] at h
  rw [a]; exact ⟨e, h.2.1, h.2.2, h.1, h.2.1.trans_le h.2.2⟩

section
variable [Fintype ι] (hD : ∀ i, (D i).Legal) (hE : Exact D)

lemma value_units (H : ℝ) : tiltValue D H = ∑ i, (D i).n * unit (D i).l (D i).r (age (D i)) H := rfl

/-! ### The four limits are these laws -/

include hD hE

lemma fall_tilt {H : ℝ} (h0 : 0 < H) (h : ∀ i, (D i).l ≠ ⊥) : fallValue D H = tiltValue D H := by
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨k1, k2, k3, k4, k5⟩ := row_facts hD hE i
  have e : ((D i).l.toReal : EReal) = (D i).l := EReal.coe_toReal (ne_top_of_lt k2) (h i)
  have := cut_fall h0 (p := (D i).l.toReal) (q := (D i).r) (by rw [e]; exact k5.le)
  rw [e] at this
  rw [fallAdd, ite_eq_right (h i), k1, fallSeen, log_exp, this]

lemma flat_tilt (h : ∀ i, (D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤) : flatValue D = tiltValue D 0 := by
  have e1 : foundWeight D = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun k => (h i).1 k.1
  have e2 : runWeight D = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun k => (h i).1 k.1
  have e3 : flatValue D = ∑ i, flatAdd (D i) := by simp [flatValue, e1, e2, TruncatedTouch.split]
  rw [e3]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨k1, k2, k3, k4, k5⟩ := row_facts hD hE i
  have a := EReal.coe_toReal (ne_top_of_lt k2) (h i).1
  have b := EReal.coe_toReal (h i).2 (ne_bot_of_gt k5)
  have lt : (D i).l.toReal < (D i).r.toReal := by rw [← a, ← b] at k5; exact EReal.coe_lt_coe_iff.mp k5
  have c : cut (D i).l (D i).r = Ioc (D i).l.toReal (D i).r.toReal := by
    ext y; rw [← EReal.coe_toReal (ne_top_of_lt k2) (h i).1, ← EReal.coe_toReal (h i).2 (ne_bot_of_gt k5)]; simp [cut]
  rw [flatAdd, ite_eq_right (by simp [h i]), k1, flatLen, log_one, c]
  simp [lt.le]

lemma rise_tilt {H : ℝ} (h0 : 0 < H) (h : ∀ i, (D i).r ≠ ⊤) : fallValue (mirror D) H = tiltValue D (-H) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨k1, k2, k3, k4, k5⟩ := row_facts hD hE i
  have hl : -(D i).r ≠ ⊥ := by simpa using h i
  have e : ((-(D i).r).toReal : EReal) = -(D i).r := EReal.coe_toReal (by simpa using ne_bot_of_gt k5) hl
  have w : -(D i).r < -(D i).l := EReal.neg_lt_neg_iff.mpr k5
  have := cut_fall h0 (p := (-(D i).r).toReal) (q := -(D i).l) (by rw [e]; exact w.le)
  rw [e] at this
  have s : (mirror D i).seen = .at (-age (D i)) := by rw [mirror, LineRow.flip, k1]
  have sz := size_flip (D i).l (D i).r H
  rw [size, size] at sz
  rw [fallAdd, ite_eq_right (show (mirror D i).l ≠ ⊥ from hl), s, fallSeen, log_exp, show (mirror D i).l = -(D i).r from rfl, show (mirror D i).r = -(D i).l from rfl,
    show (mirror D i).n = (D i).n from rfl, ← this, sz]
  ring_nf

/-- **The four limits are one family**: the values that the log-likelihood can tend to are those of the laws `exp (-H y)` with an `H` that can be a law in every window. -/
theorem limits_are_tilts [Nonempty ι] : limitValues D = {x : EReal | ∃ H : ℝ, AllCarry D H ∧ x = (tiltValue D H : ℝ)} := by
  have fall : FallAllowed D ↔ ∀ i, (D i).l ≠ ⊥ := forall_congr' fun i => by
    obtain ⟨k1, k2, -⟩ := row_facts hD hE i
    simp [LineRow.starts, k1]
  have rise : FallAllowed (mirror D) ↔ ∀ i, (D i).r ≠ ⊤ := forall_congr' fun i => by
    obtain ⟨k1, k2, -⟩ := row_facts hD hE i
    have s : (mirror D i).starts = ((-age (D i) : ℝ) : EReal) := by rw [LineRow.starts, mirror, LineRow.flip, k1]
    rw [s]; simp [mirror, LineRow.flip]
  have flat : FlatAllowed D ↔ ∀ i, (D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤ := forall_congr' fun i => by
    obtain ⟨k1, -⟩ := row_facts hD hE i
    simp only [LineRow.starts, LineRow.stops, k1, EReal.coe_eq_coe_iff]
    exact ⟨fun h => h _ _ rfl rfl, fun h _ _ _ _ => h⟩
  ext x
  constructor
  · rintro ((⟨c, hc, -⟩ | ⟨hA, rfl⟩) | (⟨hA, H, h0, rfl⟩ | ⟨hA, H, h0, rfl⟩))
    · obtain ⟨i⟩ := ‹Nonempty ι›
      exact absurd ⟨i, _, (row_facts hD hE i).1⟩ hc.2.2
    · have h := flat.mp hA
      exact ⟨0, fun i => ⟨fun c => absurd c (h i).1, fun c => absurd c (h i).2⟩, by rw [flat_tilt hD hE h]⟩
    · have h := fall.mp hA
      exact ⟨H, fun i => ⟨fun c => absurd c (h i), fun _ => h0⟩, by rw [fall_tilt hD hE h0 h]⟩
    · have h := rise.mp hA
      exact ⟨-H, fun i => ⟨fun _ => neg_lt_zero.mpr h0, fun c => absurd c (h i)⟩, by rw [rise_tilt hD hE h0 h]⟩
  · rintro ⟨H, hH, rfl⟩
    rcases lt_trichotomy H 0 with h0 | rfl | h0
    · have h : ∀ i, (D i).r ≠ ⊤ := fun i c => lt_asymm h0 ((hH i).2 c)
      exact .inr (.inr ⟨rise.mpr h, -H, neg_pos.mpr h0, by rw [rise_tilt hD hE (neg_pos.mpr h0) h, neg_neg]⟩)
    · have h : ∀ i, (D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤ := fun i => ⟨fun c => lt_irrefl _ ((hH i).1 c), fun c => lt_irrefl _ ((hH i).2 c)⟩
      exact .inl (.inr ⟨flat.mpr h, by rw [flat_tilt hD hE h]⟩)
    · have h : ∀ i, (D i).l ≠ ⊥ := fun i c => lt_asymm h0 ((hH i).1 c)
      exact .inr (.inl ⟨fall.mpr h, H, h0, by rw [fall_tilt hD hE h0 h]⟩)

/-! ### The slope in `H` -/

lemma value_deriv {H : ℝ} (h : AllCarry D H) : HasDerivAt (tiltValue D) (∑ i, (D i).n * (moment (D i).l (D i).r 1 H / size (D i).l (D i).r H - age (D i))) H :=
  HasDerivAt.fun_sum fun i _ => (unit_deriv (h i) (row_facts hD hE i).2.2.2.2 _).const_mul _

omit hD hE in
lemma carry_open (D : ι → LineRow) : IsOpen {H | AllCarry D H} := by
  have : {H | AllCarry D H} = ⋂ i, {H | Carries (D i).l (D i).r H} := by ext H; simp [AllCarry]
  rw [this]; exact isOpen_iInter_of_finite fun i => carries_open _ _

/-- At the best rate the failures have the mean of the law. -/
theorem balance {H : ℝ} (h : AllCarry D H) (best : ∀ H', AllCarry D H' → tiltValue D H' ≤ tiltValue D H) :
    ∑ i, (D i).n * (moment (D i).l (D i).r 1 H / size (D i).l (D i).r H - age (D i)) = 0 :=
  IsLocalMax.hasDerivAt_eq_zero (Filter.mem_of_superset ((carry_open D).mem_nhds h) best) (value_deriv hD hE h)

/-! ### The highest value is reached -/

/-- From bounds on the rows. -/
lemma sum_bound {P : ℝ → Prop} {g : ℝ → ℝ} (hb : ∀ i, ∃ K c, 0 ≤ c ∧ ∀ H, P H → AllCarry D H → unit (D i).l (D i).r (age (D i)) H ≤ K + g H - c * |H|)
    (hc : ∃ i, ∃ K c, 0 < c ∧ ∀ H, P H → AllCarry D H → unit (D i).l (D i).r (age (D i)) H ≤ K + g H - c * |H|) :
    ∃ K c, 0 < c ∧ ∀ H, P H → AllCarry D H → tiltValue D H ≤ K + (∑ i, (D i).n) * g H - c * |H| := by
  classical
  obtain ⟨j, Kj, cj, cj0, hj⟩ := hc
  choose K c c0 hK using hb
  have n0 := fun i => (row_facts hD hE i).2.2.2.1
  let K' := Function.update K j Kj
  let c' := Function.update c j cj
  have all : ∀ i H, P H → AllCarry D H → unit (D i).l (D i).r (age (D i)) H ≤ K' i + g H - c' i * |H| := fun i H h1 h2 => by
    by_cases e : i = j
    · subst e; simpa [K', c'] using hj H h1 h2
    · simpa [K', c', e] using hK i H h1 h2
  have c1 : ∀ i, 0 ≤ c' i := fun i => by
    by_cases e : i = j
    · subst e; simpa [c'] using cj0.le
    · simpa [c', e] using c0 i
  refine ⟨∑ i, (D i).n * K' i, ∑ i, (D i).n * c' i, Finset.sum_pos' (fun i _ => mul_nonneg (n0 i).le (c1 i)) ⟨j, Finset.mem_univ j, by simpa [c'] using mul_pos (n0 j) cj0⟩, fun H h1 h2 => ?_⟩
  rw [value_units, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_le_sum fun i _ => by have := mul_le_mul_of_nonneg_left (all i H h1 h2) (n0 i).le; linarith

omit hD hE in
/-- A line beats a log. -/
lemma line_beats {K N c v : ℝ} (hN : 0 < N) (hc : 0 < c) : ∃ R, ∀ x, 0 ≤ x → v ≤ K + N * log (1 + x) - c * x → x ≤ R := by
  refine ⟨2 / c * (K + N * (c / (2 * N) - 1 - log (c / (2 * N))) - v), fun x hx h => ?_⟩
  have e : 0 < c / (2 * N) := by positivity
  have := log_le_sub_one_of_pos (mul_pos e (show 0 < 1 + x by linarith))
  rw [log_mul e.ne' (by linarith)] at this
  have k := mul_le_mul_of_nonneg_left this hN.le
  have k2 : N * (c / (2 * N) * (1 + x)) = c / 2 * (1 + x) := by field_simp
  have k3 : N * (c / (2 * N)) = c / 2 := by field_simp
  have : c / 2 * x ≤ K + N * (c / (2 * N) - 1 - log (c / (2 * N))) - v := by linarith
  rw [div_mul_eq_mul_div, le_div_iff₀ hc]; linarith

/-- **The highest value is reached**: if some `H` can be a law in every window, and no single time explains every row, there is a best one. -/
theorem tilt_reached [Nonempty ι] (ht : ¬∃ t : ℝ, Explains D t) (hC : ∃ H, AllCarry D H) : ∃ H, AllCarry D H ∧ ∀ H', AllCarry D H' → tiltValue D H' ≤ tiltValue D H := by
  obtain ⟨H1, h1⟩ := hC
  have rows := row_facts hD hE
  -- one failure is before the end of its window
  obtain ⟨j, hj⟩ : ∃ j, (age (D j) : EReal) < (D j).r := by
    by_contra hc
    push Not at hc
    refine ht ⟨Finset.univ.sup' Finset.univ_nonempty fun i => age (D i), iSup_le fun i => ?_, le_iInf fun i => ?_⟩
    · rw [insideStart]; split
      · rw [LineRow.starts, (rows i).1]; exact EReal.coe_le_coe_iff.mpr (Finset.le_sup' (fun i => age (D i)) (Finset.mem_univ i))
      · exact bot_le
    · have : ¬ (D i).stops < (D i).r := by rw [LineRow.stops, (rows i).1]; exact not_lt.mpr (hc i)
      rw [insideEnd, ite_eq_right this]; exact le_top
  have slow : ∀ (P : ℝ → Prop) i, ∃ K c, 0 ≤ c ∧ ∀ H, P H → AllCarry D H → unit (D i).l (D i).r (age (D i)) H ≤ K + log (1 + |H|) - c * |H| := fun P i => by
    obtain ⟨K, hK⟩ := unit_slow (rows i).2.1 (rows i).2.2.1
    exact ⟨K, 0, le_rfl, fun H _ h => by rw [zero_mul, sub_zero]; exact hK H (h i)⟩
  have lg : ∀ H : ℝ, 0 ≤ log (1 + |H|) := fun H => log_nonneg (by linarith [abs_nonneg H])
  have N0 : 0 < ∑ i, (D i).n := Finset.sum_pos (fun i _ => (rows i).2.2.2.1) Finset.univ_nonempty
  obtain ⟨K1, c1, c1p, b1⟩ := sum_bound (P := fun H => 0 ≤ H) (g := fun H => log (1 + |H|)) hD hE (slow _) (by
    obtain ⟨i⟩ := ‹Nonempty ι›
    obtain ⟨K, c, c0, hK⟩ := unit_up (rows i).2.1 (rows i).2.2.1
    exact ⟨i, K, c, c0, fun H h0 h => by linarith [hK H h0 (h i), lg H]⟩)
  obtain ⟨K2, c2, c2p, b2⟩ := sum_bound (P := fun H => H ≤ 0) (g := fun H => log (1 + |H|)) hD hE (slow _) (by
    obtain ⟨K, c, c0, hK⟩ := unit_down (rows j).2.1 hj
    exact ⟨j, K, c, c0, fun H h0 h => by linarith [hK H h0 (h j), lg H]⟩)
  obtain ⟨R1, r1⟩ := line_beats (K := K1) (v := tiltValue D H1) N0 c1p
  obtain ⟨R2, r2⟩ := line_beats (K := K2) (v := tiltValue D H1) N0 c2p
  have far : ∀ H, AllCarry D H → tiltValue D H1 ≤ tiltValue D H → |H| ≤ max R1 R2 := fun H h hv => by
    rcases le_total 0 H with h0 | h0
    · exact (r1 _ (abs_nonneg H) (hv.trans (b1 H h0 h))).trans (le_max_left _ _)
    · exact (r2 _ (abs_nonneg H) (hv.trans (b2 H h0 h))).trans (le_max_right _ _)
  -- where a window is open, it does not come near 0
  obtain ⟨e, e0, near⟩ : ∃ e, 0 < e ∧ ∀ H, AllCarry D H → tiltValue D H1 ≤ tiltValue D H → ∀ i, ((D i).l = ⊥ → H ≤ -e) ∧ ((D i).r = ⊤ → e ≤ H) := by
    by_cases ho : ∃ i, (D i).l = ⊥ ∨ (D i).r = ⊤
    · classical
      obtain ⟨m, hm⟩ := ho
      choose K hK using fun i => unit_slow (rows i).2.1 (rows i).2.2.1
      have n0 := fun i => (rows i).2.2.2.1
      let K' := fun i => if i = m then 1 else K i + log 2
      let z := fun i => if i = m then (1 : ℝ) else 0
      have bound : ∀ H, AllCarry D H → |H| ≤ 1 → tiltValue D H ≤ ∑ i, (D i).n * K' i + (D m).n * log |H| := fun H h hH => by
        have : (D m).n * log |H| = ∑ i, (D i).n * (z i * log |H|) := by simp [z]
        rw [this, value_units, ← Finset.sum_add_distrib]
        refine Finset.sum_le_sum fun i _ => ?_
        rw [← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (n0 i).le
        by_cases c : i = m
        · subst c; simpa [K', z] using unit_open (rows i).2.1 (rows i).2.2.1 hm (h i)
        · have a := hK i H (h i)
          have b := log_le_log (show 0 < 1 + |H| by positivity) (show 1 + |H| ≤ 2 by linarith)
          simp only [K', z, c, ite_false, zero_mul, add_zero]; linarith
      refine ⟨min 1 (exp ((tiltValue D H1 - ∑ i, (D i).n * K' i) / (D m).n)), lt_min one_pos (exp_pos _), fun H h hv => ?_⟩
      have big : min 1 (exp ((tiltValue D H1 - ∑ i, (D i).n * K' i) / (D m).n)) ≤ |H| := by
        rcases le_total |H| 1 with c | c
        · have H0 : 0 < |H| := abs_pos.mpr fun c => by
            subst c; rcases hm with c | c
            · exact lt_irrefl _ ((h m).1 c)
            · exact lt_irrefl _ ((h m).2 c)
          refine (min_le_right _ _).trans ((le_log_iff_exp_le H0).mp ?_)
          rw [div_le_iff₀ (n0 m)]; linarith [hv.trans (bound H h c)]
        · exact (min_le_left _ _).trans c
      refine fun i => ⟨fun c => ?_, fun c => ?_⟩
      · rw [abs_of_neg ((h i).1 c)] at big; linarith
      · rwa [abs_of_pos ((h i).2 c)] at big
    · push Not at ho
      exact ⟨1, one_pos, fun H _ _ i => ⟨fun c => absurd c (ho i).1, fun c => absurd c (ho i).2⟩⟩
  obtain ⟨Q, hQ⟩ : ∃ Q : Set ℝ, Q = Icc (-max R1 R2) (max R1 R2) ∩ ⋂ i, {H | ((D i).l = ⊥ → H ≤ -e) ∧ ((D i).r = ⊤ → e ≤ H)} := ⟨_, rfl⟩
  have comp : IsCompact Q := hQ ▸ isCompact_Icc.inter_right (isClosed_iInter fun i => by
    have a : IsClosed {H : ℝ | (D i).l = ⊥ → H ≤ -e} := by by_cases h : (D i).l = ⊥ <;> simp [h]; exact isClosed_Iic
    have b : IsClosed {H : ℝ | (D i).r = ⊤ → e ≤ H} := by by_cases h : (D i).r = ⊤ <;> simp [h]; exact isClosed_Ici
    exact a.inter b)
  have mem : ∀ H, AllCarry D H → tiltValue D H1 ≤ tiltValue D H → H ∈ Q := fun H h hv => by
    rw [hQ]; exact ⟨abs_le.mp (far H h hv), mem_iInter.mpr fun i => near H h hv i⟩
  have sub : ∀ H ∈ Q, AllCarry D H := fun H h i => by
    rw [hQ] at h
    have := mem_iInter.mp h.2 i
    exact ⟨fun c => (this.1 c).trans_lt (by linarith), fun c => e0.trans_le (this.2 c)⟩
  obtain ⟨H, hH, top⟩ := comp.exists_isMaxOn ⟨H1, mem H1 h1 le_rfl⟩ fun H h => (value_deriv hD hE (sub H h)).continuousAt.continuousWithinAt
  refine ⟨H, sub H hH, fun H' h' => ?_⟩
  by_cases c : tiltValue D H1 ≤ tiltValue D H'
  · exact isMaxOn_iff.mp top H' (mem H' h' c)
  · exact (not_le.mp c).le.trans (isMaxOn_iff.mp top H1 (mem H1 h1 le_rfl))
end

end Surpyval.TruncatedBestTilt

#print axioms Surpyval.TruncatedBestTilt.limits_are_tilts
#print axioms Surpyval.TruncatedBestTilt.balance
#print axioms Surpyval.TruncatedBestTilt.tilt_reached
