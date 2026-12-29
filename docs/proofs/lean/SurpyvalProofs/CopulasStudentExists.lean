import SurpyvalProofs.CopulasStudentBest

/-!
# The Student-t and the Gaussian copulas together have a best answer

`docs/proofs/copulas.rst`, Theorem 9 (b), from the bounds of `CopulasStudentEdges.lean` and
`CopulasStudentBest.lean`.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudentPath

open CopulasAMH (Side)
open CopulasStudent (Tied Plain turn toScore)

/-! ## The log-likelihood over both -/

/-- The log-likelihood at `p` and `r`: with `nu = 1 / p²`, or that of the Gaussian at `p = 0`. -/
noncomputable def total (rows : List Plain) (p r : ℝ) : ℝ :=
  (rows.map fun q => q.n * Real.log (row p r q.one q.two)).sum

/-- An opposite row, `u + v = 1`. -/
def Opposite : Side → Side → Prop
  | .seen u, .seen v => u + v = 1
  | _, _ => False

/-- A plain row: neither tied nor opposite. -/
def Free : Side → Side → Prop
  | .seen u, .seen v => u ≠ v ∧ u + v ≠ 1
  | _, _ => False

/-- The weight of the rows of which something holds. -/
noncomputable def share (rows : List Plain) (P : Side → Side → Prop) : ℝ :=
  open Classical in (rows.map fun q => if P q.one q.two then q.n else 0).sum

/-- What a row seen in both series adds, and 0 for any other. -/
noncomputable def both (p r : ℝ) : Side → Side → ℝ
  | .seen u, .seen v => Real.log (seenAt p r (quant p u) v)
  | _, _ => 0

noncomputable def up (rows : List Plain) (p r : ℝ) : ℝ := (rows.map fun q => q.n * both p r q.one q.two).sum

/-! ## A row is above 0, and a chance is at most 1 -/

lemma seenAt_pos (p : ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x v : ℝ) : 0 < seenAt p r x v :=
  div_pos (div_pos (law_pos _ _) (width_pos _ hr _)) (law_pos _ _)

lemma endAt_lt (p : ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) {c d : ℝ} (h0 : 0 ≤ c) (hcd : c < d)
    (h1 : d ≤ 1) : endAt p r x c < endAt p r x d := by
  have w := width_pos p hr x
  have d0 : ¬d ≤ 0 := not_le.mpr (h0.trans_lt hcd)
  have c1 : ¬1 ≤ c := not_le.mpr (hcd.trans_le h1)
  simp only [endAt, d0, c1, ite_false]
  split_ifs with a b b
  · exact one_pos
  · exact (cum_mem _ _).1
  · exact (cum_mem _ _).2
  · refine cum_mono _ (div_lt_div_of_pos_right ?_ w)
    have := (quant_mono p ⟨not_le.mp a, not_le.mp c1⟩ ⟨not_le.mp d0, not_le.mp b⟩).mpr hcd
    linarith

lemma ends_lt (p : ℝ) {a b : ℝ} (h0 : 0 ≤ a) (hab : a < b) (h1 : b ≤ 1) : ends' p a < ends' p b := by
  have b0 : ¬b ≤ 0 := not_le.mpr (h0.trans_lt hab)
  have a1 : ¬1 ≤ a := not_le.mpr (hab.trans_le h1)
  simp only [ends', b0, a1, ite_false]
  split_ifs with a' b' b'
  · exact bot_lt_top
  · exact EReal.bot_lt_coe _
  · exact EReal.coe_lt_top _
  · exact EReal.coe_lt_coe_iff.mpr
      ((quant_mono p ⟨not_le.mp a', not_le.mp a1⟩ ⟨not_le.mp b0, not_le.mp b'⟩).mpr hab)

lemma ranges_int (p : ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (e f : EReal) {c d : ℝ} (hc : c ∈ Icc (0 : ℝ) 1)
    (hd : d ∈ Icc (0 : ℝ) 1) : Integrable fun x => CopulasGauss.inside e f x * law p x
      * (endAt p r x d - endAt p r x c) := by
  have ct : ∀ {v : ℝ}, v ∈ Icc (0 : ℝ) 1 → Continuous fun x => endAt p r x v := fun {v} hv =>
    continuous_iff_continuousAt.mpr fun x =>
      ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => endAt q.1 q.2.1 q.2.2 v)
        (f := fun x : ℝ => (p, r, x)) (endAt_cont hv hr) (by fun_prop)
  have i1 : Integrable fun x => CopulasGauss.inside e f x * law p x :=
    (law_integrable p).bdd_mul (c := 1) (CopulasGauss.measurable_inside e f).aestronglyMeasurable
      (Eventually.of_forall fun y => by
        rw [Real.norm_of_nonneg (CopulasGauss.inside_nonneg _ _ _)]; exact CopulasGauss.inside_le _ _ _)
  refine i1.mul_bdd (c := 1) ((ct hd).sub (ct hc)).aestronglyMeasurable (Eventually.of_forall fun x => ?_)
  have h1 := endAt_mem p r x d
  have h2 := endAt_mem p r x c
  rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

theorem row_pos (p : ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Side} (hs : s.Legal) (ht : t.Legal) :
    0 < row p r s t := by
  cases s with
  | seen u => cases t with
    | seen v => exact seenAt_pos p hr _ _
    | range c d => exact sub_pos.mpr (endAt_lt p hr _ ht.1 ht.2.1 ht.2.2)
  | range a b => cases t with
    | seen v => exact sub_pos.mpr (endAt_lt p hr _ hs.1 hs.2.1 hs.2.2)
    | range c d =>
      have dp : ∀ x, 0 < endAt p r x d - endAt p r x c := fun x =>
        sub_pos.mpr (endAt_lt p hr x ht.1 ht.2.1 ht.2.2)
      simp only [row]
      rw [integral_pos_iff_support_of_nonneg (fun x => mul_nonneg (mul_nonneg
        (CopulasGauss.inside_nonneg _ _ _) (law_pos p x).le) (dp x).le)
        (ranges_int p hr _ _ ⟨ht.1, ht.2.1.le.trans ht.2.2⟩ ⟨ht.1.trans ht.2.1.le, ht.2.2⟩)]
      obtain ⟨y, z, hyz, h1, h2⟩ := CopulasStudent.real_between (ends_lt p hs.1 hs.2.1 hs.2.2)
      refine lt_of_lt_of_le (by simp [hyz] : (0 : ENNReal) < volume (Ioo y z)) (measure_mono fun w hw => ?_)
      have e1 : CopulasGauss.inside (ends' p a) (ends' p b) w = 1 := by
        simp only [CopulasGauss.inside]
        rw [ite_eq_left]
        exact ⟨h1.trans_lt (EReal.coe_lt_coe_iff.mpr hw.1), (EReal.coe_lt_coe_iff.mpr hw.2).trans_le h2⟩
      simp only [Function.mem_support, e1, one_mul]
      exact (mul_pos (law_pos p w) (dp w)).ne'

lemma law_whole (p : ℝ) : ∫ z, law p z = 1 := by
  simp only [law]; rw [integral_div, div_self (arc_total p).ne']

lemma row_le (p : ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Side} (hs : s.Legal) (ht : t.Legal) :
    Real.log (row p r s t) ≤ both p r s t := by
  have pos := row_pos p hr hs ht
  have one : ∀ x c d, endAt p r x d - endAt p r x c ≤ 1 := fun x c d => by
    linarith [(endAt_mem p r x d).2, (endAt_mem p r x c).1]
  cases s with
  | seen u => cases t with
    | seen v => exact le_rfl
    | range c d => exact Real.log_nonpos pos.le (one _ _ _)
  | range a b => cases t with
    | seen v => exact Real.log_nonpos pos.le (one _ _ _)
    | range c d =>
      refine Real.log_nonpos pos.le ?_
      simp only [row]
      rw [← law_whole p]
      refine integral_mono (ranges_int p hr _ _ ⟨ht.1, ht.2.1.le.trans ht.2.2⟩ ⟨ht.1.trans ht.2.1.le, ht.2.2⟩)
        (law_integrable p) fun x => ?_
      have l0 := (law_pos p x).le
      have d0 := (sub_pos.mpr (endAt_lt p hr x ht.1 ht.2.1 ht.2.2)).le
      calc _ ≤ 1 * law p x * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (CopulasGauss.inside_le _ _ _) l0)
            (one _ _ _) d0 (by linarith)
        _ = _ := by ring

lemma total_le {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) (p : ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) :
    total rows p r ≤ up rows p r :=
  List.sum_le_sum fun q hq => mul_le_mul_of_nonneg_left (row_le p hr (h q hq).1 (h q hq).2.1) (h q hq).2.2.le

lemma both_cont {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) :
    ContinuousOn (fun q : ℝ × ℝ => total rows q.1 q.2) Inside := by
  intro s hs
  refine ContinuousAt.continuousWithinAt ?_
  exact tendsto_list_sum rows fun q hq => ((row_cont (h q hq).1 (h q hq).2.1 hs).log
    (row_pos s.1 hs (h q hq).1 (h q hq).2.1).ne').const_mul q.n

/-! ## The two ways off, for all rows together -/

/-- `log (1 / √(1 - r²))`, twice. -/
noncomputable def gapLog (r : ℝ) : ℝ := -Real.log (1 - r ^ 2)

lemma gapLog_nonneg {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) : 0 ≤ gapLog r :=
  neg_nonneg.mpr (Real.log_nonpos (CopulasGauss.one_sub_pos hr).le (by nlinarith [sq_nonneg r]))

lemma log_root {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) : Real.log (√(1 - r ^ 2)) = -(gapLog r / 2) := by
  rw [Real.log_sqrt (CopulasGauss.one_sub_pos hr).le, gapLog]; ring

lemma share_cons (q : Plain) (rows : List Plain) (P : Side → Side → Prop) [Decidable (P q.one q.two)] :
    share (q :: rows) P = (if P q.one q.two then q.n else 0) + share rows P := by
  simp only [share, List.map_cons, List.sum_cons]; congr

/-- The first way off: `r → 1` with `p` up to `P`. -/
lemma edge_sum {P : ℝ} (hP : 0 ≤ P) {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) :
    ∃ C, ∃ c ∈ Ioo (0 : ℝ) 1, ∀ p ∈ Icc (0 : ℝ) P, ∀ r ∈ Ioo c 1,
      up rows p r ≤ C + (share rows Tied - share rows Free) / 2 * gapLog r := by
  classical
  induction rows with
  | nil => exact ⟨0, 1 / 2, ⟨by norm_num, by norm_num⟩, fun p _ r _ => by simp [up, share]⟩
  | cons q rows ih =>
    obtain ⟨C, c, hc, ih⟩ := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    obtain ⟨g1, g2, g3⟩ := h q List.mem_cons_self
    -- one row
    have one : ∃ D, ∃ d ∈ Ioo (0 : ℝ) 1, ∀ p ∈ Icc (0 : ℝ) P, ∀ r ∈ Ioo d 1, both p r q.one q.two
        ≤ D + ((if Tied q.one q.two then 1 else 0) - (if Free q.one q.two then 1 else 0)) / 2 * gapLog r := by
      have sm : ∀ {d r : ℝ}, 0 < d → r ∈ Ioo d 1 → r ∈ Ioo (-1 : ℝ) 1 := fun hd hr => ⟨by linarith [hr.1], hr.2⟩
      have other : both = both → (∀ p r, both p r q.one q.two = 0) → ¬Tied q.one q.two → ¬Free q.one q.two →
          ∃ D, ∃ d ∈ Ioo (0 : ℝ) 1, ∀ p ∈ Icc (0 : ℝ) P, ∀ r ∈ Ioo d 1, both p r q.one q.two
            ≤ D + ((if Tied q.one q.two then 1 else 0) - (if Free q.one q.two then 1 else 0)) / 2 * gapLog r :=
        fun _ z t f => ⟨0, 1 / 2, ⟨by norm_num, by norm_num⟩, fun p _ r _ => by simp [z, t, f]⟩
      cases e1 : q.one with
      | range a b => simpa [e1] using other rfl (by simp [e1, both]) (by simp [e1, Tied]) (by simp [e1, Free])
      | seen u => cases e2 : q.two with
        | range a b =>
          simpa [e1, e2] using other rfl (by simp [e1, e2, both]) (by simp [e1, e2, Tied]) (by simp [e1, e2, Free])
        | seen v =>
          rw [e1] at g1; rw [e2] at g2
          have hu : u ∈ Ioo (0 : ℝ) 1 := g1
          have hv : v ∈ Ioo (0 : ℝ) 1 := g2
          by_cases uv : u = v
          · subst uv
            obtain ⟨K, K0, hK⟩ := edge_any hP (u := u) hu
            refine ⟨Real.log K, 1 / 2, ⟨by norm_num, by norm_num⟩, fun p hp r hr => ?_⟩
            have r1 := sm (by norm_num) hr
            have s0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr (CopulasGauss.one_sub_pos r1)
            have := Real.log_le_log (seenAt_pos p r1 _ _) (hK p hp r r1)
            rw [Real.log_div K0.ne' s0.ne', log_root r1] at this
            simp only [both, Tied, Free, ite_true, ne_eq, not_true_eq_false, false_and, ite_false]
            linarith
          · obtain ⟨K, K0, d, hd, hK⟩ := edge_apart hP hu hv uv
            refine ⟨Real.log K, d, hd, fun p hp r hr => ?_⟩
            have r1 := sm hd.1 hr
            have s0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr (CopulasGauss.one_sub_pos r1)
            have := Real.log_le_log (seenAt_pos p r1 _ _) (hK p hp r hr)
            rw [Real.log_mul K0.ne' s0.ne', log_root r1] at this
            have g := gapLog_nonneg r1
            by_cases o : u + v = 1
            · simp only [both, Tied, Free, uv, ite_false, o, ne_eq, not_true_eq_false, and_false]; linarith
            · simp only [both, Tied, Free, uv, ite_false, o, ne_eq, not_false_eq_true, and_self, ite_true]
              linarith
    obtain ⟨D, d, hd, one⟩ := one
    refine ⟨q.n * D + C, max c d, ⟨hc.1.trans_le (le_max_left _ _), max_lt hc.2 hd.2⟩, fun p hp r hr => ?_⟩
    have a1 := ih p hp r ⟨(le_max_left _ _).trans_lt hr.1, hr.2⟩
    have a2 := mul_le_mul_of_nonneg_left (one p hp r ⟨(le_max_right _ _).trans_lt hr.1, hr.2⟩) g3.le
    rw [share_cons, share_cons]
    simp only [up, List.map_cons, List.sum_cons] at a1 ⊢
    refine (add_le_add a2 a1).trans (le_of_eq ?_)
    split_ifs <;> ring

/-- The second way off: `nu → 0`, for all `0 ≤ r < 1` at once. -/
lemma low_sum {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) :
    ∃ C S δ : ℝ, 0 ≤ S ∧ 0 ≤ δ ∧ (0 < share rows Free → 0 < δ) ∧ ∃ P ≥ 1, ∀ p ≥ P, ∀ r ∈ Ico (0 : ℝ) 1,
      up rows p r ≤ C + S * Real.log (p ^ 2) - δ * p ^ 2 + (share rows Tied - share rows Free) / 2 * gapLog r := by
  classical
  induction rows with
  | nil => exact ⟨0, 0, 0, le_rfl, le_rfl, fun h => by simp [share] at h, 1, le_rfl, fun p _ r _ => by
      simp [up, share]⟩
  | cons q rows ih =>
    obtain ⟨C, S, δ, S0, δ0, δ1, P, P1, ih⟩ := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    obtain ⟨g1, g2, g3⟩ := h q List.mem_cons_self
    have one : ∃ D s e : ℝ, 0 ≤ s ∧ 0 ≤ e ∧ (Free q.one q.two → 0 < e) ∧ ∃ Q ≥ 1, ∀ p ≥ Q, ∀ r ∈ Ico (0 : ℝ) 1,
        both p r q.one q.two ≤ D + s * Real.log (p ^ 2) - e * p ^ 2
          + ((if Tied q.one q.two then 1 else 0) - (if Free q.one q.two then 1 else 0)) / 2 * gapLog r := by
      have sm : ∀ {r : ℝ}, r ∈ Ico (0 : ℝ) 1 → r ∈ Ioo (-1 : ℝ) 1 := fun hr => ⟨by linarith [hr.1], hr.2⟩
      have other : (∀ p r, both p r q.one q.two = 0) → ¬Tied q.one q.two → ¬Free q.one q.two →
          ∃ D s e : ℝ, 0 ≤ s ∧ 0 ≤ e ∧ (Free q.one q.two → 0 < e) ∧ ∃ Q ≥ 1, ∀ p ≥ Q, ∀ r ∈ Ico (0 : ℝ) 1,
            both p r q.one q.two ≤ D + s * Real.log (p ^ 2) - e * p ^ 2
              + ((if Tied q.one q.two then 1 else 0) - (if Free q.one q.two then 1 else 0)) / 2 * gapLog r :=
        fun z t f => ⟨0, 0, 0, le_rfl, le_rfl, fun k => absurd k f, 1, le_rfl, fun p _ r _ => by simp [z, t, f]⟩
      cases e1 : q.one with
      | range a b => simpa [e1] using other (by simp [e1, both]) (by simp [e1, Tied]) (by simp [e1, Free])
      | seen u => cases e2 : q.two with
        | range a b =>
          simpa [e1, e2] using other (by simp [e1, e2, both]) (by simp [e1, e2, Tied]) (by simp [e1, e2, Free])
        | seen v =>
          rw [e1] at g1; rw [e2] at g2
          have hu : u ∈ Ioo (0 : ℝ) 1 := g1
          have hv : v ∈ Ioo (0 : ℝ) 1 := g2
          by_cases uv : u = v
          · subst uv
            obtain ⟨K, K0, hK⟩ := low_tied hu
            refine ⟨Real.log K, 1, 0, zero_le_one, le_rfl, fun k => absurd rfl k.1, 1, le_rfl, fun p hp r hr => ?_⟩
            have r1 := sm hr
            have p2 : 0 < p ^ 2 := by positivity
            have s0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr (CopulasGauss.one_sub_pos r1)
            have := Real.log_le_log (seenAt_pos p r1 _ _) (hK p hp r r1)
            rw [Real.log_div (by positivity) s0.ne', Real.log_mul K0.ne' p2.ne', log_root r1] at this
            simp only [both, Tied, Free, ite_true, ne_eq, not_true_eq_false, false_and, ite_false]
            linarith
          · by_cases o : u + v = 1
            · have ev : v = 1 - u := by linarith
              subst ev
              obtain ⟨K, K0, Q, Q1, hK⟩ := low_opposite hu (fun k => uv (by rw [k]; norm_num))
              refine ⟨Real.log K, 1, 0, zero_le_one, le_rfl, fun k => absurd o k.2, Q, Q1, fun p hp r hr => ?_⟩
              have r1 := sm hr
              have p2 : 0 < p ^ 2 := by have : 1 ≤ p := Q1.trans hp
                                        positivity
              have := Real.log_le_log (seenAt_pos p r1 _ _) (hK p hp r hr)
              rw [Real.log_mul K0.ne' p2.ne'] at this
              simp only [both, Tied, Free, uv, ite_false, o, ne_eq, not_true_eq_false, and_false]; linarith
            · obtain ⟨K, K0, d, d0, Q, Q1, hK⟩ := low_plain hu hv uv o
              refine ⟨Real.log K, 1, d, zero_le_one, d0.le, fun _ => d0, Q, Q1, fun p hp r hr => ?_⟩
              have r1 := sm hr
              have p2 : 0 < p ^ 2 := by have : 1 ≤ p := Q1.trans hp
                                        positivity
              have s0 : 0 < √(1 - r ^ 2) := Real.sqrt_pos.mpr (CopulasGauss.one_sub_pos r1)
              have := Real.log_le_log (seenAt_pos p r1 _ _) (hK p hp r hr)
              rw [Real.log_mul (by positivity) s0.ne', Real.log_mul (by positivity) (Real.exp_ne_zero _),
                Real.log_exp, Real.log_mul K0.ne' p2.ne', log_root r1] at this
              simp only [both, Tied, Free, uv, ite_false, o, ne_eq, not_false_eq_true, and_self, ite_true]
              linarith
    obtain ⟨D, s, e, s0, e0, e1, Q, Q1, one⟩ := one
    refine ⟨q.n * D + C, q.n * s + S, q.n * e + δ, by positivity, by positivity, fun k => ?_, max P Q,
      P1.trans (le_max_left _ _), fun p hp r hr => ?_⟩
    · by_cases f : Free q.one q.two
      · have := mul_pos g3 (e1 f); linarith
      · rw [share_cons] at k; simp only [f, ite_false, zero_add] at k
        have := mul_nonneg g3.le e0; linarith [δ1 k]
    · have a1 := ih p ((le_max_left _ _).trans hp) r hr
      have a2 := mul_le_mul_of_nonneg_left (one p ((le_max_right _ _).trans hp) r hr) g3.le
      rw [share_cons, share_cons]
      simp only [up, List.map_cons, List.sum_cons] at a1 ⊢
      refine (add_le_add a2 a1).trans (le_of_eq ?_)
      split_ifs <;> ring

/-! ## One series turned -/

def flip (q : Plain) : Plain := ⟨q.one, turn q.two, q.n⟩

lemma flip_legal {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) : ∀ q ∈ rows.map flip, q.Legal := by
  intro x hx
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
  exact ⟨(h q hq).1, CopulasStudent.turn_legal (h q hq).2.1, (h q hq).2.2⟩

lemma up_flip {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) (p r : ℝ) : up rows p (-r) = up (rows.map flip) p r := by
  simp only [up, List.map_map]
  congr 1
  refine List.map_congr_left fun q hq => ?_
  simp only [Function.comp, flip]
  congr 1
  have g := (h q hq).2.1
  cases e1 : q.one with
  | range a b => simp [both]
  | seen u => cases e2 : q.two with
    | range a b => simp [both, turn]
    | seen v =>
      rw [e2] at g
      simp only [both, turn, seen_turn p r _ (show v ∈ Ioo (0 : ℝ) 1 from g)]

lemma share_flip (rows : List Plain) : share (rows.map flip) Tied = share rows Opposite ∧
    share (rows.map flip) Free = share rows Free := by
  constructor <;>
  · simp only [share, List.map_map]
    congr 1
    refine List.map_congr_left fun q _ => ?_
    simp only [Function.comp, flip]
    congr 1
    cases q.one <;> cases q.two <;> simp only [turn, Tied, Opposite, Free]
    apply propext
    constructor <;> intro k
    all_goals first
      | linarith
      | exact ⟨fun e => k.2 (by linarith), fun e => k.1 (by linarith)⟩

/-! ## The theorem -/

/-- For one sign of `r`: outside a closed and bounded set the log-likelihood is below any number. -/
lemma falls {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) (hT : share rows Tied < share rows Free) (B : ℝ) :
    ∃ P ≥ 0, (∀ p ≥ P, ∀ r ∈ Ico (0 : ℝ) 1, up rows p r < B) ∧ ∀ P' ≥ 0, ∃ c ∈ Ioo (0 : ℝ) 1,
      ∀ p ∈ Icc (0 : ℝ) P', ∀ r ∈ Ioo c 1, up rows p r < B := by
  have T0 : 0 ≤ share rows Tied := by
    unfold share
    refine List.sum_nonneg fun x hx => ?_
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    have := (h q hq).2.2.le
    split_ifs <;> linarith
  have sm : ∀ {r : ℝ}, 0 ≤ r → r < 1 → r ∈ Ioo (-1 : ℝ) 1 := fun h0 h1 => ⟨by linarith, h1⟩
  obtain ⟨C, S, δ, S0, -, δ1, P, P1, low⟩ := low_sum h
  have d0 := δ1 (T0.trans_lt hT)
  set η := δ / (2 * (S + 1)) with hη
  have η0 : 0 < η := by positivity
  set C' := C + S * (-1 - Real.log η) with hC'
  refine ⟨max P (2 * (C' - B) / δ + 1), le_max_of_le_left (by linarith), fun p hp r hr => ?_, fun P' hP' => ?_⟩
  · have p1 : 1 ≤ p := P1.trans ((le_max_left _ _).trans hp)
    have p2 : 0 < p ^ 2 := by positivity
    have a := low p ((le_max_left _ _).trans hp) r hr
    have g := gapLog_nonneg (sm hr.1 hr.2)
    have l : Real.log (p ^ 2) ≤ η * p ^ 2 + (-1 - Real.log η) := by
      have := Real.log_le_sub_one_of_pos (mul_pos η0 p2)
      rw [Real.log_mul η0.ne' p2.ne'] at this; linarith
    have l' := mul_le_mul_of_nonneg_left l S0
    have k : S * (η * p ^ 2) ≤ δ / 2 * p ^ 2 := by
      have : S * η ≤ δ / 2 := by
        rw [hη, mul_div_assoc', div_le_div_iff₀ (by positivity) two_pos]; nlinarith
      nlinarith
    have t : (share rows Tied - share rows Free) / 2 * gapLog r ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (by linarith) g
    have big : 2 * (C' - B) / δ < p ^ 2 := by
      have := (le_max_right _ _).trans hp
      nlinarith
    rw [div_lt_iff₀ d0] at big
    nlinarith
  · obtain ⟨C, c, hc, edge⟩ := edge_sum hP' h
    set m := (share rows Free - share rows Tied) / 2 with hm
    have m0 : 0 < m := by rw [hm]; linarith
    set X := (C - B) / m with hX
    have e0 := Real.exp_pos (-X)
    refine ⟨max c (1 - Real.exp (-X) / 2), ⟨hc.1.trans_le (le_max_left _ _), max_lt hc.2 (by linarith)⟩,
      fun p hp r hr => ?_⟩
    have r0 : 0 < r := hc.1.trans ((le_max_left _ _).trans_lt hr.1)
    have r1 := sm r0.le hr.2
    have a := edge p hp r ⟨(le_max_left _ _).trans_lt hr.1, hr.2⟩
    have g : X < gapLog r := by
      have h1 := (le_max_right c (1 - Real.exp (-X) / 2)).trans_lt hr.1
      have h2 : 1 - r ^ 2 < Real.exp (-X) := by nlinarith [hr.2]
      have := Real.log_lt_log (CopulasGauss.one_sub_pos r1) h2
      rw [Real.log_exp] at this
      rw [gapLog]; linarith
    have := mul_lt_mul_of_pos_left g m0
    have e : m * X = C - B := by rw [hX]; field_simp
    have t : (share rows Tied - share rows Free) / 2 * gapLog r = -(m * gapLog r) := by rw [hm]; ring
    linarith

/-- A continuous function that is no higher than at `(0, 0)` outside a box has a highest value. -/
lemma highest {F : ℝ → ℝ → ℝ} (hF : ContinuousOn (fun q : ℝ × ℝ => F q.1 q.2) Inside) {P c : ℝ} (P0 : 0 ≤ P)
    (hc : c ∈ Ioo (0 : ℝ) 1) (out : ∀ p ≥ 0, ∀ r ∈ Ioo (-1 : ℝ) 1, (P < p ∨ c < |r|) → F p r ≤ F 0 0) :
    ∃ p ≥ 0, ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ p' ≥ 0, ∀ r' ∈ Ioo (-1 : ℝ) 1, F p' r' ≤ F p r := by
  have cK : IsCompact (Icc (0 : ℝ) P ×ˢ Icc (-c) c) := isCompact_Icc.prod isCompact_Icc
  have sK : Icc (0 : ℝ) P ×ˢ Icc (-c) c ⊆ Inside := fun q hq =>
    ⟨by linarith [hq.2.1, hc.2], by linarith [hq.2.2, hc.2]⟩
  have zK : ((0 : ℝ), (0 : ℝ)) ∈ Icc (0 : ℝ) P ×ˢ Icc (-c) c :=
    ⟨⟨le_rfl, P0⟩, ⟨by linarith [hc.1], hc.1.le⟩⟩
  obtain ⟨q, hq, best⟩ := cK.exists_isMaxOn ⟨_, zK⟩ (hF.mono sK)
  have zero : F 0 0 ≤ F q.1 q.2 := best zK
  refine ⟨q.1, hq.1.1, q.2, sK hq, fun p' hp' r' hr' => ?_⟩
  by_cases k : P < p' ∨ c < |r'|
  · exact (out p' hp' r' hr' k).trans zero
  · push Not at k
    have := abs_le.mp k.2
    exact best (show (p', r') ∈ Icc (0 : ℝ) P ×ˢ Icc (-c) c from ⟨⟨hp', k.1⟩, ⟨this.1, this.2⟩⟩)

/-- Outside a box the log-likelihood is below its value at `p = 0`, `r = 0`. -/
lemma out_of_box {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) (hT : share rows Tied < share rows Free)
    (hO : share rows Opposite < share rows Free) (B : ℝ) : ∃ P ≥ 0, ∃ c ∈ Ioo (0 : ℝ) 1, ∀ p ≥ 0,
      ∀ r ∈ Ioo (-1 : ℝ) 1, (P < p ∨ c < |r|) → total rows p r ≤ B := by
  obtain ⟨f1, f2⟩ := share_flip rows
  obtain ⟨P1, P10, low1, edge1⟩ := falls h hT B
  obtain ⟨P2, P20, low2, edge2⟩ := falls (flip_legal h) (by rw [f1, f2]; exact hO) B
  have P0 : 0 ≤ max P1 P2 := P10.trans (le_max_left _ _)
  obtain ⟨c1, hc1, e1⟩ := edge1 (max P1 P2) P0
  obtain ⟨c2, hc2, e2⟩ := edge2 (max P1 P2) P0
  refine ⟨max P1 P2, P0, max c1 c2, ⟨hc1.1.trans_le (le_max_left _ _), max_lt hc1.2 hc2.2⟩,
    fun p hp r hr k => (total_le h p hr).trans ?_⟩
  have out : ∀ s ∈ Ico (0 : ℝ) 1, (max P1 P2 < p ∨ max c1 c2 < s) →
      up rows p s < B ∧ up (rows.map flip) p s < B := by
    intro s hs k
    rcases le_or_gt p (max P1 P2) with kp | kp
    · have ks := k.resolve_left (not_lt.mpr kp)
      exact ⟨e1 p ⟨hp, kp⟩ s ⟨(le_max_left _ _).trans_lt ks, hs.2⟩,
        e2 p ⟨hp, kp⟩ s ⟨(le_max_right _ _).trans_lt ks, hs.2⟩⟩
    · exact ⟨low1 p ((le_max_left _ _).trans kp.le) s hs, low2 p ((le_max_right _ _).trans kp.le) s hs⟩
  rcases le_total 0 r with a | a
  · rw [abs_of_nonneg a] at k
    exact (out r ⟨a, hr.2⟩ k).1.le
  · rw [abs_of_nonpos a] at k
    have e : up rows p r = up (rows.map flip) p (-r) := by rw [← up_flip h, neg_neg]
    rw [e]
    exact (out (-r) ⟨by linarith, by linarith [hr.1]⟩ k).2.le

/-- **Theorem 9 (b)** of copulas.rst, over `p ≥ 0` with `nu = 1 / p²`, the Gaussian at `p = 0`: if the
plain rows weigh more than the tied and more than the opposite, there is a highest point. -/
theorem student_best {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) (hT : share rows Tied < share rows Free)
    (hO : share rows Opposite < share rows Free) :
    ∃ p ≥ 0, ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ p' ≥ 0, ∀ r' ∈ Ioo (-1 : ℝ) 1, total rows p' r' ≤ total rows p r := by
  obtain ⟨P, P0, c, hc, out⟩ := out_of_box h hT hO (total rows 0 0)
  exact highest (both_cont h) P0 hc out

/-- The log-likelihood of the Gaussian copula, each probability at its normal score. -/
noncomputable def normal (rows : List Plain) (r : ℝ) : ℝ :=
  (rows.map fun q => q.n * Real.log (CopulasGauss.like r (normalScore q.one) (normalScore q.two))).sum

lemma total_zero (rows : List Plain) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) : total rows 0 r = normal rows r := by
  simp only [total, normal, row_gauss hr]

lemma total_student {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) {p r : ℝ} (hp : p ≠ 0)
    (hr : r ∈ Ioo (-1 : ℝ) 1) : total rows p r = CopulasStudent.bare rows (1 / p ^ 2) r := by
  simp only [total, CopulasStudent.bare]
  congr 1
  exact List.map_congr_left fun q hq => by rw [row_student hp hr (h q hq).1 (h q hq).2.1]

/-- **Theorem 9 (b)** of copulas.rst: with `L > T` and `L > O` the log-likelihood has a highest point over
the Student-t copulas and the Gaussian ones; and it is a Student-t copula if some Student-t copula is
better than every Gaussian one. -/
theorem student_or_gauss {rows : List Plain} (h : ∀ q ∈ rows, q.Legal)
    (hT : share rows Tied < share rows Free) (hO : share rows Opposite < share rows Free) :
    ((∃ nu > 0, ∃ r ∈ Ioo (-1 : ℝ) 1,
        (∀ m > 0, ∀ s ∈ Ioo (-1 : ℝ) 1, CopulasStudent.bare rows m s ≤ CopulasStudent.bare rows nu r) ∧
        ∀ s ∈ Ioo (-1 : ℝ) 1, normal rows s ≤ CopulasStudent.bare rows nu r) ∨
      ∃ r ∈ Ioo (-1 : ℝ) 1,
        (∀ m > 0, ∀ s ∈ Ioo (-1 : ℝ) 1, CopulasStudent.bare rows m s ≤ normal rows r) ∧
        ∀ s ∈ Ioo (-1 : ℝ) 1, normal rows s ≤ normal rows r) ∧
    ((∃ nu > 0, ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ s ∈ Ioo (-1 : ℝ) 1, normal rows s < CopulasStudent.bare rows nu r) →
      ∃ nu > 0, ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ m > 0, ∀ s ∈ Ioo (-1 : ℝ) 1,
        CopulasStudent.bare rows m s ≤ CopulasStudent.bare rows nu r) := by
  obtain ⟨p, p0, r, hr, best⟩ := student_best h hT hO
  have all : ∀ m > 0, ∀ s ∈ Ioo (-1 : ℝ) 1, CopulasStudent.bare rows m s ≤ total rows p r := fun m hm s hs => by
    have q := Real.sqrt_pos.mpr (show 0 < 1 / m by positivity)
    have := best (√(1 / m)) q.le s hs
    rwa [total_student h q.ne' hs, Real.sq_sqrt (by positivity), one_div_one_div] at this
  have gs : ∀ s ∈ Ioo (-1 : ℝ) 1, normal rows s ≤ total rows p r := fun s hs => by
    rw [← total_zero rows hs]; exact best 0 le_rfl s hs
  rcases p0.lt_or_eq with k | k
  · have e := total_student h k.ne' hr
    rw [e] at all gs
    have n : 0 < 1 / p ^ 2 := by positivity
    exact ⟨Or.inl ⟨_, n, r, hr, all, gs⟩, fun _ => ⟨_, n, r, hr, all⟩⟩
  · have e : total rows p r = normal rows r := by rw [← k]; exact total_zero rows hr
    rw [e] at all gs
    refine ⟨Or.inr ⟨r, hr, all, gs⟩, ?_⟩
    rintro ⟨nu, hn, t, ht, lt⟩
    exact absurd (all nu hn t ht) (not_le.mpr (lt r hr))

end Surpyval.CopulasStudentPath

#print axioms Surpyval.CopulasStudentPath.student_best
#print axioms Surpyval.CopulasStudentPath.student_or_gauss
