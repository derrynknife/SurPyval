import SurpyvalProofs.CopulasStudentPath

/-!
# The likelihood of a row over the Student-t copulas and the Gaussian ones

`docs/proofs/copulas.rst`, Theorem 9 (b). `row p r` is the likelihood of a row at `nu = 1 / p²`, and of
the Gaussian copula at `p = 0`; it is continuous in both numbers.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudentPath

open CopulasAMH (Side)
open CopulasGauss (Score inside inside_nonneg inside_le measurable_inside)
open CopulasStudent

/-! ## Given a score -/

/-- `1 / √(nu + 1)`, which takes the place of `p` for the law of one score given the other. -/
noncomputable def step (p : ℝ) : ℝ := p / √(1 + p ^ 2)

/-- The scale of one score given the other. -/
noncomputable def width (p r x : ℝ) : ℝ := √((1 + p ^ 2 * x ^ 2) * (1 - r ^ 2) / (1 + p ^ 2))

lemma step_cont : Continuous step := by
  have : ∀ p : ℝ, √(1 + p ^ 2) ≠ 0 := fun p => (Real.sqrt_pos.mpr (by positivity)).ne'
  unfold step
  exact continuous_id.div (by fun_prop) this

lemma step_eq {p : ℝ} (hp : p ≠ 0) : step p ≠ 0 ∧ 1 / step p ^ 2 = 1 / p ^ 2 + 1 := by
  have s : 0 < √(1 + p ^ 2) := Real.sqrt_pos.mpr (by positivity)
  refine ⟨div_ne_zero hp s.ne', ?_⟩
  rw [step, div_pow, Real.sq_sqrt (by positivity)]
  field_simp

lemma step_zero : step 0 = 0 := by simp [step]

lemma width_pos (p : ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) : 0 < width p r x := by
  have := CopulasGauss.one_sub_pos hr
  exact Real.sqrt_pos.mpr (by positivity)

lemma width_eq {p : ℝ} (hp : p ≠ 0) (r x : ℝ) : width p r x = scale (1 / p ^ 2) r x := by
  rw [width, scale]
  congr 1; field_simp

lemma width_zero (r x : ℝ) : width 0 r x = CopulasGauss.spread r := by
  simp [width, CopulasGauss.spread]

/-- The end of a range, as a place on the scale of the law of the one score given the other `x`. -/
noncomputable def place (p r x u : ℝ) : ℝ := (quant p u - r * x) / width p r x

/-- The chance, given `x`, that the other probability is below `u`. -/
noncomputable def endAt (p r x u : ℝ) : ℝ :=
  if u ≤ 0 then 0 else if 1 ≤ u then 1 else cum (step p) (place p r x u)

/-- The density of the other score at that of `u`, given `x`, over its own. -/
noncomputable def seenAt (p r x u : ℝ) : ℝ :=
  law (step p) (place p r x u) / width p r x / law p (quant p u)

/-- The end of a range as a score. -/
noncomputable def ends' (p u : ℝ) : EReal := if u ≤ 0 then ⊥ else if 1 ≤ u then ⊤ else (quant p u : ℝ)

/-- The likelihood of a row at `p` and `r`. -/
noncomputable def row (p r : ℝ) : Side → Side → ℝ
  | .seen u, .seen v => seenAt p r (quant p u) v
  | .seen u, .range c d => endAt p r (quant p u) d - endAt p r (quant p u) c
  | .range a b, .seen v => endAt p r (quant p v) b - endAt p r (quant p v) a
  | .range a b, .range c d =>
      ∫ x, inside (ends' p a) (ends' p b) x * law p x * (endAt p r x d - endAt p r x c)

lemma ends_eq {p : ℝ} (hp : p ≠ 0) (u : ℝ) : ends' p u = ends (1 / p ^ 2) u := by
  simp only [ends', ends]
  split_ifs with h1 h2
  · rfl
  · rfl
  · rw [quant_eq hp ⟨not_le.mp h1, not_le.mp h2⟩]

lemma endAt_eq {p : ℝ} (hp : p ≠ 0) (r x u : ℝ) :
    endAt p r x u = mass (1 / p ^ 2 + 1) (std (r * x) (scale (1 / p ^ 2) r x) (ends (1 / p ^ 2) u)) := by
  have n : 0 < 1 / p ^ 2 + 1 := by positivity
  simp only [endAt, ends]
  split_ifs with h1 h2
  · rw [std_bot, mass_bot]
  · rw [std_top, mass_top n]
  · obtain ⟨s1, s2⟩ := step_eq hp
    rw [std_coe, mass_coe, cum_eq s1, s2, place, width_eq hp, quant_eq hp ⟨not_le.mp h1, not_le.mp h2⟩]

/-- For `p ≠ 0` it is the likelihood of the Student-t copula with `nu = 1 / p²`. -/
theorem row_student {p r : ℝ} (hp : p ≠ 0) (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Side} (hs : s.Legal)
    (ht : t.Legal) : row p r s t = like (1 / p ^ 2) r (toScore (1 / p ^ 2) s) (toScore (1 / p ^ 2) t) := by
  have n : 0 < 1 / p ^ 2 := by positivity
  obtain ⟨s1, s2⟩ := step_eq hp
  cases s with
  | seen u => cases t with
    | seen v =>
      simp only [row, seenAt, toScore, like, next, place]
      rw [law_eq s1, law_eq hp, s2, width_eq hp, quant_eq hp hs, quant_eq hp ht]
    | range c d =>
      have l := toScore_legal n ht
      simp only [row, toScore, like]
      rw [chance_ends n hr _ l, endAt_eq hp, endAt_eq hp, quant_eq hp hs]
  | range a b => cases t with
    | seen v =>
      have l := toScore_legal n hs
      simp only [row, toScore, like]
      rw [chance_ends n hr _ l, endAt_eq hp, endAt_eq hp, quant_eq hp ht]
    | range c d =>
      have l := toScore_legal n ht
      simp only [row, toScore, like]
      congr 1; funext x
      rw [chance_ends n hr _ l, endAt_eq hp, endAt_eq hp, law_eq hp, ← ends_eq hp a, ← ends_eq hp b]

/-- What is said of a series, in normal scores. -/
noncomputable def normalScore : Side → Score
  | .seen u => .at (quant 0 u)
  | .range a b => .range (ends' 0 a) (ends' 0 b)

/-- `quant 0` is the inverse of the normal distribution function. -/
lemma normal_quant {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : area (quant 0 u) / allArea = u := by
  rw [← cum_zero]; exact quant_spec 0 hu

lemma endAt_zero (r x u : ℝ) : endAt 0 r x u
    = areaE (std (r * x) (CopulasGauss.spread r) (ends' 0 u)) / allArea := by
  simp only [endAt, ends']
  split_ifs with h1 h2
  · simp
  · simp [allArea_pos.ne']
  · rw [std_coe, areaE_coe, step_zero, cum_zero, place, width_zero]

/-- At `p = 0` it is the likelihood of the Gaussian copula. -/
theorem row_gauss {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (s t : Side) :
    row 0 r s t = CopulasGauss.like r (normalScore s) (normalScore t) := by
  have sp := CopulasGauss.spread_pos hr
  have q := CopulasGauss.one_sub_pos hr
  have A := allArea_pos
  have ch : ∀ x c d, endAt 0 r x d - endAt 0 r x c = CopulasGauss.cond r x (ends' 0 c) (ends' 0 d) :=
    fun x c d => by rw [endAt_zero, endAt_zero, CopulasGauss.cond, normalChance, sub_div]
  cases s with
  | seen u => cases t with
    | seen v =>
      simp only [row, seenAt, normalScore, CopulasGauss.like, place]
      rw [step_zero, law_zero, law_zero, width_zero, CopulasPeaks.gauss]
      have e1 : (1 - r ^ 2) ^ (-(1 / 2) : ℝ) = (CopulasGauss.spread r)⁻¹ := by
        rw [Real.rpow_neg q.le, ← Real.sqrt_eq_rpow, CopulasGauss.spread]
      have s2 := CopulasGauss.spread_sq hr
      have e2 : bell ((quant 0 v - r * quant 0 u) / CopulasGauss.spread r) / bell (quant 0 v)
          = Real.exp (-(r ^ 2 * (quant 0 u ^ 2 + quant 0 v ^ 2) - 2 * r * quant 0 u * quant 0 v)
            / (2 * (1 - r ^ 2))) := by
        rw [bell, bell, ← Real.exp_sub, div_pow, s2]
        congr 1; field_simp; ring
      rw [e1, ← e2]
      have := (bell_pos (quant 0 v)).ne'
      field_simp
    | range c d => simp only [row, normalScore, CopulasGauss.like]; exact ch _ _ _
  | range a b => cases t with
    | seen v => simp only [row, normalScore, CopulasGauss.like]; exact ch _ _ _
    | range c d =>
      simp only [row, normalScore, CopulasGauss.like, ch, law_zero]
      rw [← integral_div]
      congr 1; funext x; ring

/-! ## Continuity -/

/-- The parameters. -/
def Inside : Set (ℝ × ℝ) := {q | q.2 ∈ Ioo (-1 : ℝ) 1}

lemma inside_open : IsOpen Inside := isOpen_Ioo.preimage continuous_snd

lemma width_cont : Continuous fun q : ℝ × ℝ × ℝ => width q.1 q.2.1 q.2.2 := by
  have : ∀ q : ℝ × ℝ × ℝ, 1 + q.1 ^ 2 ≠ 0 := fun q => by positivity
  unfold width
  exact (((by fun_prop : Continuous fun q : ℝ × ℝ × ℝ => (1 + q.1 ^ 2 * q.2.2 ^ 2) * (1 - q.2.1 ^ 2))).div
    (by fun_prop) this).sqrt

lemma place_cont {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) {q : ℝ × ℝ × ℝ} (hq : q.2.1 ∈ Ioo (-1 : ℝ) 1) :
    ContinuousAt (fun q : ℝ × ℝ × ℝ => place q.1 q.2.1 q.2.2 u) q := by
  have a : Continuous fun q : ℝ × ℝ × ℝ => quant q.1 u := (quant_cont hu).comp continuous_fst
  have b : Continuous fun q : ℝ × ℝ × ℝ => q.2.1 * q.2.2 := by fun_prop
  exact (a.sub b).continuousAt.div width_cont.continuousAt (width_pos _ hq _).ne'

lemma endAt_cont {u : ℝ} (_ : u ∈ Icc (0 : ℝ) 1) {q : ℝ × ℝ × ℝ} (hq : q.2.1 ∈ Ioo (-1 : ℝ) 1) :
    ContinuousAt (fun q : ℝ × ℝ × ℝ => endAt q.1 q.2.1 q.2.2 u) q := by
  simp only [endAt]
  split_ifs with h1 h2
  · exact continuousAt_const
  · exact continuousAt_const
  · have s : ContinuousAt (fun q : ℝ × ℝ × ℝ => step q.1) q := (step_cont.comp continuous_fst).continuousAt
    exact ContinuousAt.comp (g := fun q : ℝ × ℝ => cum q.1 q.2)
      (f := fun q : ℝ × ℝ × ℝ => (step q.1, place q.1 q.2.1 q.2.2 u)) cum_cont.continuousAt
      (s.prodMk (place_cont ⟨not_le.mp h1, not_le.mp h2⟩ hq))

lemma over_two {X : Type*} [TopologicalSpace X] {f g h : X → ℝ} {x : X} (hf : ContinuousAt f x)
    (hg : ContinuousAt g x) (hh : ContinuousAt h x) (g0 : g x ≠ 0) (h0 : h x ≠ 0) :
    ContinuousAt (fun x => f x / g x / h x) x := (hf.div hg g0).div hh h0

lemma along {F : ℝ → ℝ → ℝ} (h : Continuous fun q : ℝ × ℝ => F q.1 q.2) {k : ℝ → ℝ} (hk : Continuous k) :
    Continuous fun p => F p (k p) := by
  have f : Continuous fun p : ℝ => (p, k p) := by fun_prop
  exact h.comp f

lemma over_cont {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : Continuous fun p => law p (quant p u) := by
  exact along (k := fun p => quant p u) law_cont (quant_cont hu)

lemma place_law_cont {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) {q : ℝ × ℝ × ℝ} (hq : q.2.1 ∈ Ioo (-1 : ℝ) 1) :
    ContinuousAt (fun q : ℝ × ℝ × ℝ => law (step q.1) (place q.1 q.2.1 q.2.2 u)) q := by
  have s : ContinuousAt (fun q : ℝ × ℝ × ℝ => step q.1) q := (step_cont.comp continuous_fst).continuousAt
  exact ContinuousAt.comp (g := fun q : ℝ × ℝ => law q.1 q.2)
    (f := fun q : ℝ × ℝ × ℝ => (step q.1, place q.1 q.2.1 q.2.2 u)) law_cont.continuousAt
    (s.prodMk (place_cont hu hq))

lemma seenAt_cont {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) {q : ℝ × ℝ × ℝ} (hq : q.2.1 ∈ Ioo (-1 : ℝ) 1) :
    ContinuousAt (fun q : ℝ × ℝ × ℝ => seenAt q.1 q.2.1 q.2.2 u) q := by
  have b' : Continuous fun q : ℝ × ℝ × ℝ => law q.1 (quant q.1 u) :=
    Continuous.comp (g := fun p => law p (quant p u)) (f := fun q : ℝ × ℝ × ℝ => q.1) (over_cont hu)
      continuous_fst
  have b := b'.continuousAt (x := q)
  have a := place_law_cont hu hq
  have w : ContinuousAt (fun q : ℝ × ℝ × ℝ => width q.1 q.2.1 q.2.2) q := width_cont.continuousAt
  have w0 : width q.1 q.2.1 q.2.2 ≠ 0 := (width_pos _ hq _).ne'
  have l0 : law q.1 (quant q.1 u) ≠ 0 := (law_pos _ _).ne'
  have := over_two a w b w0 l0
  simpa only [seenAt] using this

lemma endAt_mem (p r x u : ℝ) : endAt p r x u ∈ Icc (0 : ℝ) 1 := by
  simp only [endAt]
  split_ifs
  · exact ⟨le_rfl, zero_le_one⟩
  · exact ⟨zero_le_one, le_rfl⟩
  · exact ⟨(cum_mem _ _).1.le, (cum_mem _ _).2.le⟩

theorem row_cont {s t : Side} (hs : s.Legal) (ht : t.Legal) {q : ℝ × ℝ} (hq : q ∈ Inside) :
    ContinuousAt (fun q : ℝ × ℝ => row q.1 q.2 s t) q := by
  have hq' : q.2 ∈ Ioo (-1 : ℝ) 1 := hq
  have at_seen : ∀ {u : ℝ}, u ∈ Ioo (0 : ℝ) 1 →
      Continuous fun q : ℝ × ℝ => (q.1, q.2, quant q.1 u) := fun hu =>
    continuous_fst.prodMk (continuous_snd.prodMk ((quant_cont hu).comp continuous_fst))
  have one : ∀ {u v : ℝ}, u ∈ Ioo (0 : ℝ) 1 → v ∈ Icc (0 : ℝ) 1 →
      ContinuousAt (fun q : ℝ × ℝ => endAt q.1 q.2 (quant q.1 u) v) q := fun {u v} hu hv =>
    ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => endAt q.1 q.2.1 q.2.2 v)
      (f := fun q : ℝ × ℝ => (q.1, q.2, quant q.1 u)) (endAt_cont hv hq') (at_seen hu).continuousAt
  cases s with
  | seen u => cases t with
    | seen v =>
      exact ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => seenAt q.1 q.2.1 q.2.2 v)
        (f := fun q : ℝ × ℝ => (q.1, q.2, quant q.1 u)) (seenAt_cont ht hq') (at_seen hs).continuousAt
    | range c d =>
      exact (one hs ⟨ht.1.trans ht.2.1.le, ht.2.2⟩).sub (one hs ⟨ht.1, ht.2.1.le.trans ht.2.2⟩)
  | range a b => cases t with
    | seen v =>
      exact (one ht ⟨hs.1.trans hs.2.1.le, hs.2.2⟩).sub (one ht ⟨hs.1, hs.2.1.le.trans hs.2.2⟩)
    | range c d =>
      obtain ⟨g, hg, hb⟩ := law_bound q.1
      have ic : c ∈ Icc (0 : ℝ) 1 := ⟨ht.1, ht.2.1.le.trans ht.2.2⟩
      have id : d ∈ Icc (0 : ℝ) 1 := ⟨ht.1.trans ht.2.1.le, ht.2.2⟩
      -- the range of the first score, as its end moves
      have ind : ∀ {u : ℝ}, u ∈ Icc (0 : ℝ) 1 → ∀ᵐ x : ℝ, (∀ᶠ s in 𝓝 q, ((x : EReal) < ends' s.1 u ↔
          (x : EReal) < ends' q.1 u) ∧ (ends' s.1 u < (x : EReal) ↔ ends' q.1 u < (x : EReal))) := by
        intro u hu
        simp only [ends']
        split_ifs with h1 h2
        · exact Eventually.of_forall fun x => Eventually.of_forall fun s => ⟨Iff.rfl, Iff.rfl⟩
        · exact Eventually.of_forall fun x => Eventually.of_forall fun s => ⟨Iff.rfl, Iff.rfl⟩
        · have ne : ∀ᵐ x : ℝ, x ≠ quant q.1 u := by simp [ae_iff, measure_singleton]
          have qc : Tendsto (fun s : ℝ × ℝ => quant s.1 u) (𝓝 q) (𝓝 (quant q.1 u)) :=
            ((quant_cont ⟨not_le.mp h1, not_le.mp h2⟩).comp continuous_fst).tendsto q
          filter_upwards [ne] with x hx
          simp only [EReal.coe_lt_coe_iff]
          rcases lt_or_gt_of_ne hx with k | k
          · filter_upwards [qc.eventually_const_lt k] with s hs
            exact ⟨⟨fun _ => k, fun _ => hs⟩, ⟨fun h => absurd h hs.not_gt, fun h => absurd h k.not_gt⟩⟩
          · filter_upwards [qc.eventually_lt_const k] with s hs
            exact ⟨⟨fun h => absurd h hs.not_gt, fun h => absurd h k.not_gt⟩, ⟨fun _ => k, fun _ => hs⟩⟩
      have e1 : ∀ x (s : ℝ × ℝ), 0 ≤ law s.1 x := fun x s => (law_pos _ _).le
      refine continuousAt_of_dominated (bound := g) ?_ ?_ hg ?_
      · filter_upwards [inside_open.mem_nhds hq] with s hs'
        have m1 : AEStronglyMeasurable (fun x => endAt s.1 s.2 x d - endAt s.1 s.2 x c) volume := by
          have ct : ∀ {v : ℝ}, v ∈ Icc (0 : ℝ) 1 → Continuous fun x => endAt s.1 s.2 x v := fun {v} hv =>
            continuous_iff_continuousAt.mpr fun x =>
              ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => endAt q.1 q.2.1 q.2.2 v)
                (f := fun x : ℝ => (s.1, s.2, x)) (endAt_cont hv hs') (by fun_prop)
          exact ((ct id).sub (ct ic)).aestronglyMeasurable
        exact ((measurable_inside _ _).aestronglyMeasurable.mul (law_integrable s.1).aestronglyMeasurable).mul m1
      · filter_upwards [(continuous_fst.tendsto q).eventually hb] with s hs'
        refine Eventually.of_forall fun x => ?_
        have i0 := inside_nonneg (ends' s.1 a) (ends' s.1 b) x
        have i1 := inside_le (ends' s.1 a) (ends' s.1 b) x
        have l0 := (law_pos s.1 x).le
        have d1 : |endAt s.1 s.2 x d - endAt s.1 s.2 x c| ≤ 1 := by
          have h1 := endAt_mem s.1 s.2 x d
          have h2 := endAt_mem s.1 s.2 x c
          rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
        rw [norm_mul, norm_mul, Real.norm_of_nonneg i0, Real.norm_of_nonneg l0, Real.norm_eq_abs]
        calc _ ≤ 1 * law s.1 x * 1 := mul_le_mul (mul_le_mul_of_nonneg_right i1 l0) d1 (abs_nonneg _)
              (by linarith)
          _ ≤ g x := by rw [one_mul, mul_one]; exact hs' x
      · have ia : a ∈ Icc (0 : ℝ) 1 := ⟨hs.1, hs.2.1.le.trans hs.2.2⟩
        have ib : b ∈ Icc (0 : ℝ) 1 := ⟨hs.1.trans hs.2.1.le, hs.2.2⟩
        filter_upwards [ind ia, ind ib] with x ha hb'
        have c1 : ContinuousAt (fun s : ℝ × ℝ => inside (ends' s.1 a) (ends' s.1 b) x) q := by
          refine (continuousAt_const (y := inside (ends' q.1 a) (ends' q.1 b) x)).congr ?_
          filter_upwards [ha, hb'] with s h1 h2
          simp only [inside, h1.2, h2.1]
        have c2 : ContinuousAt (fun s : ℝ × ℝ => law s.1 x) q :=
          ((slice_one law_cont x).comp continuous_fst).continuousAt
        have c3 : ∀ {v : ℝ}, v ∈ Icc (0 : ℝ) 1 → ContinuousAt (fun s : ℝ × ℝ => endAt s.1 s.2 x v) q :=
          fun {v} hv => ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => endAt q.1 q.2.1 q.2.2 v)
            (f := fun s : ℝ × ℝ => (s.1, s.2, x)) (endAt_cont hv hq') (by fun_prop)
        exact (c1.mul c2).mul ((c3 id).sub (c3 ic))

end Surpyval.CopulasStudentPath

#print axioms Surpyval.CopulasStudentPath.row_student
#print axioms Surpyval.CopulasStudentPath.row_gauss
#print axioms Surpyval.CopulasStudentPath.row_cont
