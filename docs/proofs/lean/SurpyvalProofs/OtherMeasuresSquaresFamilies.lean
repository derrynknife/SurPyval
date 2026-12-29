import SurpyvalProofs.OtherMeasuresSquares
import SurpyvalProofs.DirectSpacingsFit

/-!
# Least squares for the seven families

`docs/proofs/other_measures.rst`, Theorem 16 for the Weibull, Gumbel, GumbelLEV, LogLogistic, Logistic, LogNormal and Normal: that they are what `Spans` asks,
and the distances of the ages that settle case 4 for five of them.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresSquaresFamilies

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresSquares

variable {n : ℕ} (K : Law) {y : Fin n → ℝ}

/-- The chances of failure at the ages `y` of every member: `Φ (b y - a)` with `b > 0`. -/
def members (y : Fin n → ℝ) : Set (Fin n → ℝ) := {v | ∃ a b, 0 < b ∧ v = fun i => K.F (b * y i - a)}

lemma F_top : Tendsto K.F atTop (𝓝 1) := by
  have h := (K.mirror.tendsto_F.comp tendsto_neg_atTop_atBot).const_sub 1
  rw [sub_zero] at h
  refine h.congr fun w => ?_
  have := K.F_add_S w
  rw [K.S_eq] at this
  simp only [Function.comp_apply]; linarith

lemma F_lt_one (w : ℝ) : K.F w < 1 := by linarith [K.F_add_S w, K.S_pos w]

lemma F_cont : Continuous K.F := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_F w).continuousAt

/-- Every chance between 0 and 1 is had somewhere. -/
lemma reach {c : ℝ} (hc : c ∈ Ioo (0:ℝ) 1) : ∃ z, K.F z = c := by
  obtain ⟨a, ha⟩ := (K.tendsto_F.eventually_lt_const hc.1).exists
  obtain ⟨b, hb⟩ := ((F_top K).eventually_const_lt hc.2).exists
  exact mem_range_of_exists_le_of_exists_ge (F_cont K) ⟨a, ha.le⟩ ⟨b, hb.le⟩

/-- Where the chances tend to that of a place, the places tend to it. -/
lemma back {ι : Type*} {l : Filter ι} {u : ι → ℝ} {z : ℝ} (h : Tendsto (fun i => K.F (u i)) l (𝓝 (K.F z))) : Tendsto u l (𝓝 z) :=
  tendsto_order.2 ⟨fun _ ha => (h.eventually_const_lt (K.F_strictMono ha)).mono fun _ hi => K.F_strictMono.lt_iff_lt.1 hi,
    fun _ ha => (h.eventually_lt_const (K.F_strictMono ha)).mono fun _ hi => K.F_strictMono.lt_iff_lt.1 hi⟩

lemma members_up (hy : StrictMono y) : ∀ v ∈ members K y, StrictMono v := by
  rintro v ⟨a, b, hb, rfl⟩ i j hij
  exact K.F_strictMono (by linarith [mul_lt_mul_of_pos_left (hy hij) hb])

lemma members_ends (hy : StrictMono y) : ∀ v ∈ closure (members K y), v ∈ members K y ∨ (∃ c ∈ Icc (0:ℝ) 1, v = fun _ => c) ∨ ∃ j, ∃ q ∈ Icc (0:ℝ) 1, v = step j q := by
  intro v hv
  obtain ⟨u, hu, lim⟩ := mem_closure_iff_seq_limit.1 hv
  have lims := tendsto_pi_nhds.1 lim
  choose a b hb e using hu
  have in01 : ∀ i, v i ∈ Icc (0:ℝ) 1 := fun i => isClosed_Icc.mem_of_tendsto (lims i) (.of_forall fun m => by
    rw [e m]; exact ⟨(K.F_pos _).le, (F_lt_one K _).le⟩)
  have mono : Monotone v := fun i j hij => le_of_tendsto_of_tendsto' (lims i) (lims j) fun m => (members_up K hy (u m) ⟨a m, b m, hb m, e m⟩).monotone hij
  by_cases two : ∃ i j, i < j ∧ v i ∈ Ioo (0:ℝ) 1 ∧ v j ∈ Ioo (0:ℝ) 1
  · obtain ⟨i, j, hij, hi, hj⟩ := two
    obtain ⟨zi, ei⟩ := reach K hi
    obtain ⟨zj, ej⟩ := reach K hj
    have li : Tendsto (fun m => b m * y i - a m) atTop (𝓝 zi) := back K (by rw [ei]; exact (lims i).congr fun m => by rw [e m])
    have lj : Tendsto (fun m => b m * y j - a m) atTop (𝓝 zj) := back K (by rw [ej]; exact (lims j).congr fun m => by rw [e m])
    have d : 0 < y j - y i := sub_pos.2 (hy hij)
    have lb : Tendsto b atTop (𝓝 ((zj - zi) / (y j - y i))) := ((lj.sub li).div_const (y j - y i)).congr fun m => by field_simp; ring
    have la : Tendsto a atTop (𝓝 ((zj - zi) / (y j - y i) * y i - zi)) := ((lb.mul_const (y i)).sub li).congr fun m => by ring
    have b0 : 0 ≤ (zj - zi) / (y j - y i) := ge_of_tendsto' lb fun m => (hb m).le
    set b' := (zj - zi) / (y j - y i)
    set a' := b' * y i - zi
    have lv : v = fun k => K.F (b' * y k - a') := by
      refine funext fun k => tendsto_nhds_unique (lims k) ?_
      refine (((F_cont K).tendsto _).comp ((lb.mul_const (y k)).sub la)).congr fun m => ?_
      rw [e m]; rfl
    rcases b0.eq_or_lt with z | z
    · right; left
      refine ⟨K.F (-a'), ⟨(K.F_pos _).le, (F_lt_one K _).le⟩, ?_⟩
      rw [lv, ← z]; simp
    · left; exact ⟨a', b', z, lv⟩
  · right
    have edge : ∀ i, v i ∉ Ioo (0:ℝ) 1 → v i = 0 ∨ v i = 1 := fun i h => by
      rcases (in01 i).1.eq_or_lt with a | a
      · exact Or.inl a.symm
      · rcases (in01 i).2.eq_or_lt with b | b
        · exact Or.inr b
        · exact absurd ⟨a, b⟩ h
    by_cases one : ∃ j, v j ∈ Ioo (0:ℝ) 1
    · obtain ⟨j, hj⟩ := one
      right
      refine ⟨j, v j, in01 j, funext fun i => ?_⟩
      rcases lt_trichotomy i j with h | h | h
      · rw [step_before h]
        rcases edge i fun hi => two ⟨i, j, h, hi, hj⟩ with a | a
        · exact a
        · have := mono h.le; linarith [hj.2]
      · subst h; rw [step_at]
      · rw [step_after h]
        rcases edge i fun hi => two ⟨j, i, h, hj, hi⟩ with a | a
        · have := mono h.le; linarith [hj.1]
        · exact a
    · push Not at one
      by_cases z : ∃ j, v j = 0
      · right
        have fin : (Finset.univ.filter fun j => v j = 0).Nonempty := by obtain ⟨j, hj⟩ := z; exact ⟨j, by simp [hj]⟩
        set j := (Finset.univ.filter fun j => v j = 0).max' fin with hj
        have j0 : v j = 0 := (Finset.mem_filter.1 (Finset.max'_mem _ fin)).2
        refine ⟨j, 0, ⟨le_rfl, zero_le_one⟩, funext fun i => ?_⟩
        rcases lt_trichotomy i j with h | h | h
        · rw [step_before h]; exact le_antisymm (j0 ▸ mono h.le) (in01 i).1
        · rw [h, step_at, j0]
        · rw [step_after h]
          refine (edge i (one i)).resolve_left fun a => ?_
          exact absurd (Finset.le_max' _ i (by simp [a])) h.not_ge
      · left
        push Not at z
        exact ⟨1, ⟨zero_le_one, le_rfl⟩, funext fun i => (edge i (one i)).resolve_left (z i)⟩

/-- The member with the chance of `z` at the age `y j`, as `b` rises: the chances elsewhere go to 0 and to 1. -/
lemma turning (hy : StrictMono y) (j : Fin n) (z : ℝ) {i : Fin n} (h : i ≠ j) : Tendsto (fun b => K.F (b * y i - (b * y j - z))) atTop (𝓝 (step j (K.F z) i)) := by
  have e : ∀ b, b * y i - (b * y j - z) = b * (y i - y j) + z := fun b => by ring
  simp only [e]
  rcases lt_or_gt_of_ne h with h | h
  · rw [step_before h]
    exact K.tendsto_F.comp (tendsto_atBot_add_const_right _ z (tendsto_id.atTop_mul_const_of_neg (sub_neg.2 (hy h))))
  · rw [step_after h]
    exact (F_top K).comp (tendsto_atTop_add_const_right _ z (tendsto_id.atTop_mul_const (sub_pos.2 (hy h))))

/-- The seven families are such families of laws. -/
theorem members_span (hy : StrictMono y) : Spans (members K y) where
  up := members_up K hy
  inside := by rintro v ⟨a, b, -, rfl⟩ i; exact ⟨K.F_pos _, F_lt_one K _⟩
  ends := members_ends K hy
  near_step j q hq ε hε := by
    obtain ⟨z, rfl⟩ := reach K hq
    have ev : ∀ᶠ b in atTop, ∀ i, i ≠ j → |K.F (b * y i - (b * y j - z)) - step j (K.F z) i| < ε := eventually_all.2 fun i => by
      by_cases h : i = j
      · exact .of_forall fun b c => absurd h c
      · exact ((Metric.tendsto_nhds.1 (turning K hy j z h)) ε hε).mono fun b hb _ => hb
    obtain ⟨b, hb, b0⟩ := (ev.and (eventually_gt_atTop 0)).exists
    exact ⟨_, ⟨b * y j - z, b, b0, rfl⟩, by ring_nf, hb⟩
  near_flat c hc := by
    obtain ⟨z, rfl⟩ := reach K hc
    refine ⟨fun b i => K.F (b * y i + z), fun i => K.phi z * y i, fun i j h => mul_lt_mul_of_pos_left (hy h) (exp_pos _), ?_, by simp, fun i => ?_⟩
    · filter_upwards [self_mem_nhdsWithin] with b hb
      exact ⟨-z, b, hb, funext fun i => by rw [sub_neg_eq_add]⟩
    · have g : HasDerivAt (fun b => b * y i + z) (y i) 0 := by simpa using ((hasDerivAt_id (0:ℝ)).mul_const (y i)).add_const z
      have k := HasDerivAt.comp (0:ℝ) (by simpa using K.hasDerivAt_F (0 * y i + z)) g
      exact (k.congr_deriv (by simp)).hasDerivWithinAt

/-! ## The distances of the ages -/

/-- What case 4 needs of the law: going out from `z` by `B` to the left and `A` to the right for each unit of `b`, the square of the chance on the left is in the end small beside the chance that is left on the right. -/
def Beats (A B : ℝ) : Prop := ∀ z W C : ℝ, 0 < W → 0 < C → ∀ᶠ b in atTop, W * K.F (z - b * B) ^ 2 ≤ C * K.S (z + b * A)

/-- Case 4: with such distances there is a best answer. -/
theorem beats_best (hy : StrictMono y) {w p : Fin n → ℝ} (hP : Plotted w p) {a j b : Fin n} (haj : a < j) (hjb : j < b) (next : ∀ i < j, i ≤ a) (zero : ∀ k < j, p k = 0) (pj : 0 < p j)
    (h : Beats K (y b - y j) (y j - y a)) : HasBest (members K y) w p := by
  refine (squares_after_zeros (members_span K hy) hP haj hjb zero pj).2 ?_
  obtain ⟨z, hz⟩ := reach K ⟨pj, hP.high j⟩
  have s : ∀ᶠ t in atTop, ∀ i, j < i → 1 - K.F (t * y i - (t * y j - z)) ≤ 1 - p i := eventually_all.2 fun i => by
    by_cases c : j < i
    · have := turning K hy j z c.ne'
      rw [step_after c] at this
      exact (this.eventually_const_lt (hP.high i)).mono fun t ht _ => by linarith
    · exact .of_forall fun t d => absurd d c
  obtain ⟨t, h1, h2, t0⟩ := ((h z (∑ i, w i) (w b * (1 - p b)) (heavy_sum hP.heavy j) (mul_pos (hP.heavy b) (sub_pos.2 (hP.high b)))).and (s.and (eventually_gt_atTop 0))).exists
  refine ⟨_, ⟨t * y j - z, t, t0, rfl⟩, beats_after_zeros (members_span K hy) hP haj hjb next zero ⟨t * y j - z, t, t0, rfl⟩ (by rw [← hz]; ring_nf) h2 ?_⟩
  have e1 : t * y a - (t * y j - z) = z - t * (y j - y a) := by ring
  have e2 : t * y b - (t * y j - z) = z + t * (y b - y j) := by ring
  simp only [e1, e2]
  have := K.F_add_S (z + t * (y b - y j))
  rw [show 1 - K.F (z + t * (y b - y j)) = K.S (z + t * (y b - y j)) by linarith]
  exact h1

/-- It is enough to bound both by powers of `e`. -/
lemma beats_of {A B : ℝ} (hA : 0 < A) (hB : 0 < B) {l r : ℝ → ℝ} {c : ℝ} (hc : 0 < c) (hl : ∀ᶠ w in atBot, K.F w ≤ exp (l w)) (hr : ∀ᶠ w in atTop, c * exp (r w) ≤ K.S w)
    (h : ∀ z, Tendsto (fun b => 2 * l (z - b * B) - r (z + b * A)) atTop atBot) : Beats K A B := fun z W C hW hC => by
  have t1 : Tendsto (fun b : ℝ => z - b * B) atTop atBot := by
    exact (tendsto_atBot_add_const_left atTop z (tendsto_id.atTop_mul_const_of_neg (neg_lt_zero.2 hB))).congr fun b => by simp only [id]; ring
  have t2 : Tendsto (fun b : ℝ => z + b * A) atTop atTop := tendsto_atTop_add_const_left _ z (tendsto_id.atTop_mul_const hA)
  filter_upwards [t1.eventually hl, t2.eventually hr, (h z).eventually_le_atBot (log (C * c / W))] with b h1 h2 h3
  have e := exp_le_exp.2 h3
  rw [exp_log (by positivity), exp_sub, div_le_div_iff₀ (exp_pos _) hW] at e
  have sq : K.F (z - b * B) ^ 2 ≤ exp (2 * l (z - b * B)) := by
    rw [two_mul, exp_add, ← sq]; exact pow_le_pow_left₀ (K.F_pos _).le h1 2
  calc W * K.F (z - b * B) ^ 2 ≤ W * exp (2 * l (z - b * B)) := mul_le_mul_of_nonneg_left sq hW.le
    _ = exp (2 * l (z - b * B)) * W := mul_comm _ _
    _ ≤ C * c * exp (r (z + b * A)) := e
    _ = C * (c * exp (r (z + b * A))) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left h2 hC.le

/-- A parabola that opens downwards goes to `-∞`. -/
lemma parabola {q : ℝ} (hq : q < 0) (m k : ℝ) : Tendsto (fun b : ℝ => q * b ^ 2 + m * b + k) atTop atBot := by
  refine tendsto_atBot_add_const_right _ k ?_
  have : Tendsto (fun b : ℝ => b * (q * b + m)) atTop atBot := tendsto_id.atTop_mul_atBot₀ (tendsto_atBot_add_const_right _ m (tendsto_id.const_mul_atTop_of_neg hq))
  exact this.congr fun b => by ring

theorem beats_logistic {A B : ℝ} (hA : 0 < A) (hB : 0 < B) (h : A < 2 * B) : Beats logistic A B := by
  refine beats_of logistic hA hB (l := fun w => w) (r := fun w => -w) (c := 1 / 2) (by norm_num) (.of_forall fun w => ?_) ?_ fun z => ?_
  · rw [logistic_F, div_le_iff₀ (by positivity), mul_add, ← exp_add, add_neg_cancel, exp_zero]
    linarith [exp_pos w]
  · filter_upwards [eventually_ge_atTop 0] with w hw
    have a := logistic.F_add_S w
    have e : logistic.S w = exp (-w) / (1 + exp (-w)) := by
      rw [logistic_F] at a; field_simp at a ⊢; linarith
    rw [e, div_mul_eq_mul_div, one_mul]
    exact div_le_div_of_nonneg_left (exp_pos _).le (by positivity) (by linarith [exp_le_one_iff.2 (neg_nonpos.2 hw)])
  · have : Tendsto (fun b : ℝ => b * (A - 2 * B) + 3 * z) atTop atBot := tendsto_atBot_add_const_right _ _ (tendsto_id.atTop_mul_const_of_neg (by linarith))
    exact this.congr fun b => by ring

theorem beats_largest {A B : ℝ} (hA : 0 < A) (hB : 0 < B) : Beats smallest.mirror A B := by
  have F : ∀ w, smallest.mirror.F w = exp (-exp (-w)) := fun w => by
    have a := smallest.F_add_S (-w)
    rw [smallest.S_eq, neg_neg, smallest_F] at a; linarith
  refine beats_of _ hA hB (l := fun w => -exp (-w)) (r := fun w => -w) (c := 1 / 2) (by norm_num) (.of_forall fun w => (F w).le) ?_ fun z => ?_
  · filter_upwards [eventually_ge_atTop 0] with w hw
    have a := smallest.mirror.F_add_S w
    rw [F] at a
    have t0 := exp_pos (-w)
    have t1 := exp_le_one_iff.2 (neg_nonpos.2 hw)
    -- `e ^ (-t) ≤ 1 / (1 + t) ≤ 1 - t / 2`
    have b : exp (-exp (-w)) ≤ 1 / (1 + exp (-w)) := by
      rw [exp_neg, ← one_div]
      exact one_div_le_one_div_of_le (by positivity) (by linarith [add_one_le_exp (exp (-w))])
    have c : 1 / (1 + exp (-w)) ≤ 1 - 1 / 2 * exp (-w) := by
      rw [div_le_iff₀ (by positivity)]; nlinarith
    linarith
  · refine tendsto_atBot_mono' _ ?_ (parabola (q := -(exp (-z) * B ^ 2)) (by have := exp_pos (-z); nlinarith [mul_pos this (pow_pos hB 2)]) A z)
    filter_upwards [eventually_ge_atTop 0] with b hb
    have q := quadratic_le_exp_of_nonneg (mul_nonneg hb hB.le)
    have e : exp (-(z - b * B)) = exp (-z) * exp (b * B) := by rw [← exp_add]; ring_nf
    rw [e]
    have k := mul_le_mul_of_nonneg_left q (exp_pos (-z)).le
    nlinarith [mul_nonneg (exp_pos (-z)).le (mul_nonneg hb hB.le), exp_pos (-z)]

lemma normal_left {t : ℝ} (ht : 0 ≤ t) : normal.F (-t) ≤ exp (-(t ^ 2 / 2)) := by
  have k : ∀ x ∈ Iic (-t), normal.phi x ≤ exp (-(t ^ 2 / 2)) * normal.phi (x + t) := fun x hx => by
    rw [Law.phi, Law.phi, ← exp_add]
    refine exp_le_exp.2 ?_
    simp only [normal]
    have : x ≤ -t := hx
    nlinarith
  have i1 := normal.integrable_phi
  have i2 : MeasureTheory.Integrable fun x => exp (-(t ^ 2 / 2)) * normal.phi (x + t) := (i1.comp_add_right t).const_mul _
  calc normal.F (-t) ≤ ∫ x in Iic (-t), exp (-(t ^ 2 / 2)) * normal.phi (x + t) := MeasureTheory.setIntegral_mono_on i1.integrableOn i2.integrableOn measurableSet_Iic k
    _ ≤ ∫ x, exp (-(t ^ 2 / 2)) * normal.phi (x + t) := MeasureTheory.setIntegral_le_integral i2 (.of_forall fun x => by have := exp_pos (normal.h (x + t)); unfold Law.phi; positivity)
    _ = exp (-(t ^ 2 / 2)) := by
      rw [MeasureTheory.integral_const_mul, MeasureTheory.integral_add_right_eq_self normal.phi t]
      have := normal.one
      unfold Law.phi; rw [this, mul_one]

lemma normal_right {w : ℝ} (hw : 0 ≤ w) : exp (-(log √(2 * π))) * exp (-((w + 1) ^ 2 / 2)) ≤ normal.S w := by
  obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope normal.F normal.phi (by linarith : w < w + 1) (F_cont normal).continuousOn fun x _ => normal.hasDerivAt_F x
  rw [show w + 1 - w = 1 by ring, div_one] at e
  have a := normal.F_add_S w
  have b := F_lt_one normal (w + 1)
  have c : exp (-(log √(2 * π))) * exp (-((w + 1) ^ 2 / 2)) ≤ normal.phi x := by
    rw [Law.phi, ← exp_add]
    refine exp_le_exp.2 ?_
    simp only [normal]
    have : x ^ 2 ≤ (w + 1) ^ 2 := pow_le_pow_left₀ (hw.trans hx.1.le) hx.2.le 2
    linarith
  linarith

theorem beats_normal {A B : ℝ} (hA : 0 < A) (hB : 0 < B) (h : A < √2 * B) : Beats normal A B := by
  have q : A ^ 2 < 2 * B ^ 2 := by
    have := pow_lt_pow_left₀ h hA.le two_ne_zero
    rwa [mul_pow, sq_sqrt (by norm_num)] at this
  refine beats_of normal hA hB (l := fun w => -(w ^ 2 / 2)) (r := fun w => -((w + 1) ^ 2 / 2)) (exp_pos (-(log √(2 * π)))) ?_ ?_ fun z => ?_
  · filter_upwards [eventually_le_atBot 0] with w hw
    have := normal_left (neg_nonneg.2 hw)
    rwa [neg_neg, neg_sq] at this
  · filter_upwards [eventually_ge_atTop 0] with w hw using normal_right hw
  · refine (parabola (q := A ^ 2 / 2 - B ^ 2) (by linarith) (2 * z * B + (z + 1) * A) ((z + 1) ^ 2 / 2 - z ^ 2)).congr fun b => by ring

/-! ## Theorem 16 -/

/-- The sum of squares that `how="MSE"` makes small: the points are at the different ages `x`, with the plotted chances `p` and the weights `w`. -/
noncomputable def loss (D : Family) (x w p : Fin n → ℝ) (mu sigma : ℝ) : ℝ := ∑ i, w i * (D.ff mu sigma (x i) - p i) ^ 2

/-- A best answer. -/
def BestFit (D : Family) (x w p : Fin n → ℝ) : Prop := ∃ mu sigma, 0 < sigma ∧ ∀ mu' sigma', 0 < sigma' → loss D x w p mu sigma ≤ loss D x w p mu' sigma'

/-- The ages: different, in order, and above 0 for the families of the log age. -/
structure Ages (D : Family) (x : Fin n → ℝ) : Prop where
  order : StrictMono x
  above : D.logs = true → ∀ i, 0 < x i

variable {D : Family} {x w p : Fin n → ℝ}

lemma Ages.line (h : Ages D x) : StrictMono fun i => D.line (x i) := fun _ _ hij => line_lt (fun hl => h.above hl _) (h.order hij)

lemma ff_member (D : Family) (x : Fin n → ℝ) {mu sigma : ℝ} (hs : 0 < sigma) : (fun i => D.ff mu sigma (x i)) = fun i => D.law.F (1 / sigma * D.line (x i) - mu / sigma) :=
  funext fun i => by unfold Family.ff; congr 1; field_simp

lemma best_iff (D : Family) (x w p : Fin n → ℝ) : BestFit D x w p ↔ HasBest (members D.law fun i => D.line (x i)) w p := by
  constructor
  · rintro ⟨mu, sigma, hs, h⟩
    refine ⟨fun i => D.ff mu sigma (x i), ⟨mu / sigma, 1 / sigma, by positivity, ff_member D x hs⟩, ?_⟩
    rintro v ⟨a, b, hb, rfl⟩
    have k := h (a / b) (1 / b) (by positivity)
    have e := ff_member D x (mu := a / b) (sigma := 1 / b) (by positivity)
    rw [show 1 / (1 / b) = b by simp, show a / b / (1 / b) = a by field_simp] at e
    rw [← e]; exact k
  · rintro ⟨v, ⟨a, b, hb, rfl⟩, h⟩
    refine ⟨a / b, 1 / b, by positivity, fun mu sigma hs => ?_⟩
    have e := ff_member D x (mu := a / b) (sigma := 1 / b) (by positivity)
    rw [show 1 / (1 / b) = b by simp, show a / b / (1 / b) = a by field_simp] at e
    have k := h (fun i => D.ff mu sigma (x i)) ⟨mu / sigma, 1 / sigma, by positivity, ff_member D x hs⟩
    rw [← e] at k; exact k

/-- **Theorem 16, 1** of other_measures.rst. For the seven families: if all the plotted chances are the same there is no best answer. -/
theorem seven_all_same (hx : Ages D x) (hP : Plotted w p) {i j : Fin n} (hij : i < j) (same : ∀ k, p k = p i) : ¬BestFit D x w p := by
  rw [best_iff]; exact squares_all_same (members_span _ hx.line) hP hij same

/-- **Theorem 16, 2** of other_measures.rst. If they are not all the same, and the first is above 0, there is a best answer. -/
theorem seven_first_above (hx : Ages D x) (hP : Plotted w p) {i j : Fin n} (hij : p i ≠ p j) {f : Fin n} (first : ∀ k, f ≤ k) (pf : 0 < p f) : BestFit D x w p := by
  rw [best_iff]; exact squares_first_above (members_span _ hx.line) hP hij fun k => pf.trans_le (hP.rises (first k))

/-- **Theorem 16, 3** of other_measures.rst. If only the last chance is above 0, or none, there is none. -/
theorem seven_last_only (hx : Ages D x) (hP : Plotted w p) {i l : Fin n} (hil : i < l) (last : ∀ k, k ≤ l) (zero : ∀ k < l, p k = 0) : ¬BestFit D x w p := by
  rw [best_iff]; exact squares_last_only (members_span _ hx.line) hP hil last zero

/-- **Theorem 16, 4** of other_measures.rst, the rule. Let the chances be 0 before the age `j` and not at it, with ages before it and after it. There is a best answer if and only if some member has a sum of
squares of at most `S_j`, the sum of `w (1 - p) ^ 2` over the ages after `j`. -/
theorem seven_after_zeros (hx : Ages D x) (hP : Plotted w p) {i j k : Fin n} (hij : i < j) (hjk : j < k) (zero : ∀ k < j, p k = 0) (pj : 0 < p j) :
    BestFit D x w p ↔ ∃ mu sigma, 0 < sigma ∧ loss D x w p mu sigma ≤ stepSquares w p j := by
  rw [best_iff, squares_after_zeros (members_span _ hx.line) hP hij hjk zero pj]
  constructor
  · rintro ⟨v, ⟨a, b, hb, rfl⟩, h⟩
    have e := ff_member D x (mu := a / b) (sigma := 1 / b) (by positivity)
    rw [show 1 / (1 / b) = b by simp, show a / b / (1 / b) = a by field_simp] at e
    exact ⟨a / b, 1 / b, by positivity, by rw [← e] at h; exact h⟩
  · rintro ⟨mu, sigma, hs, h⟩
    exact ⟨_, ⟨mu / sigma, 1 / sigma, by positivity, ff_member D x hs⟩, h⟩

/-- **Theorem 16, 4** for a GumbelLEV: then there always is one. -/
theorem gumbel_lev_after_zeros (hx : Ages GumbelLEV x) (hP : Plotted w p) {a j b : Fin n} (haj : a < j) (hjb : j < b) (next : ∀ i < j, i ≤ a) (zero : ∀ k < j, p k = 0) (pj : 0 < p j) :
    BestFit GumbelLEV x w p :=
  (best_iff _ _ _ _).2 (beats_best _ hx.line hP haj hjb next zero pj (beats_largest (sub_pos.2 (hx.line hjb)) (sub_pos.2 (hx.line haj))))

/-- **Theorem 16, 4** for a LogLogistic or Logistic: there is one if the age after `j` is less than twice as far from it as the age before it, by the log age for the first. -/
theorem logistics_after_zeros (hD : D = LogLogistic ∨ D = Logistic) (hx : Ages D x) (hP : Plotted w p) {a j b : Fin n} (haj : a < j) (hjb : j < b) (next : ∀ i < j, i ≤ a) (zero : ∀ k < j, p k = 0) (pj : 0 < p j)
    (far : D.line (x b) - D.line (x j) < 2 * (D.line (x j) - D.line (x a))) : BestFit D x w p := by
  have e : D.law = logistic := by rcases hD with rfl | rfl <;> rfl
  exact (best_iff _ _ _ _).2 (beats_best _ hx.line hP haj hjb next zero pj (e ▸ beats_logistic (sub_pos.2 (hx.line hjb)) (sub_pos.2 (hx.line haj)) far))

/-- **Theorem 16, 4** for a LogNormal or Normal: the same with the square root of 2 in the place of 2. -/
theorem normals_after_zeros (hD : D = LogNormal ∨ D = DirectSpacingsFit.Normal) (hx : Ages D x) (hP : Plotted w p) {a j b : Fin n} (haj : a < j) (hjb : j < b) (next : ∀ i < j, i ≤ a) (zero : ∀ k < j, p k = 0) (pj : 0 < p j)
    (far : D.line (x b) - D.line (x j) < √2 * (D.line (x j) - D.line (x a))) : BestFit D x w p := by
  have e : D.law = normal := by rcases hD with rfl | rfl <;> rfl
  exact (best_iff _ _ _ _).2 (beats_best _ hx.line hP haj hjb next zero pj (e ▸ beats_normal (sub_pos.2 (hx.line hjb)) (sub_pos.2 (hx.line haj)) far))

/-- **Theorem 16**, its last sentence: where the first age is that of `d ≥ 1` failures among `r` units, the Fleming-Harrington chance of failure there, `1 - e ^ (- ∑ 1 / (r - i))`, is above 0. -/
theorem first_age_above {d r : ℕ} (hd : 1 ≤ d) (hr : d ≤ r) : 0 < 1 - exp (-∑ i ∈ Finset.range d, 1 / ((r:ℝ) - i)) := by
  have : 0 < ∑ i ∈ Finset.range d, 1 / ((r:ℝ) - i) := Finset.sum_pos (fun i hi => one_div_pos.2 (sub_pos.2 (by exact_mod_cast (Finset.mem_range.1 hi).trans_le hr))) ⟨0, Finset.mem_range.2 hd⟩
  linarith [exp_lt_one_iff.2 (neg_neg_of_pos this)]

end Surpyval.OtherMeasuresSquaresFamilies

#print axioms Surpyval.OtherMeasuresSquaresFamilies.seven_all_same
#print axioms Surpyval.OtherMeasuresSquaresFamilies.seven_first_above
#print axioms Surpyval.OtherMeasuresSquaresFamilies.seven_last_only
#print axioms Surpyval.OtherMeasuresSquaresFamilies.seven_after_zeros
#print axioms Surpyval.OtherMeasuresSquaresFamilies.gumbel_lev_after_zeros
#print axioms Surpyval.OtherMeasuresSquaresFamilies.logistics_after_zeros
#print axioms Surpyval.OtherMeasuresSquaresFamilies.normals_after_zeros
#print axioms Surpyval.OtherMeasuresSquaresFamilies.first_age_above
