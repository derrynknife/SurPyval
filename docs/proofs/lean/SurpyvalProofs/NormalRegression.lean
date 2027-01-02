import SurpyvalProofs.NormalStretch
import SurpyvalProofs.Rate
import SurpyvalProofs.NoWindows
import SurpyvalProofs.RidgeConcave
import SurpyvalProofs.Covariates

/-!
# Regressions of the normal law: one curve for any rows and any windows

Theorem 7 of `docs/proofs/ph_one_curve.rst` with Theorem 1 (b). The age (`Normal`) or the log of the age
(`LogNormal`) of a unit with the covariates `z` is normal with the mean `c + kappa ⬝ᵥ z` and the spread
`sigma`. At a held spread the log-likelihood is strictly concave in `c` and `kappa` together
(`strictConcave_lineLik`), so the peaks are one to one with those of one curve in the spread
(`normal_peaks_of_curve`, `lognormal_peaks_of_curve`). Late entry, right truncation and both are
allowed, for any rows. The covariates have to have full rank.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-! ## The data on the line, and the likelihood -/

/-- What is known of one unit: its place on the line, or a stretch that it is in. -/
inductive LineSeen where
  /-- it is at `y` -/
  | at (y : ℝ)
  /-- it is above `a` and at most `b`; either can be without an end -/
  | within (a b : EReal)

/-- One row: `n` units of which the same is known, each in the data only because it is in the window from
`l` to `r`. -/
structure LineRow where
  seen : LineSeen
  l : EReal
  r : EReal
  n : ℝ

/-- The rows that make sense. -/
def LineRow.Legal (row : LineRow) : Prop :=
  0 < row.n ∧ match row.seen with
    | .at y => row.l < y ∧ (y : EReal) ≤ row.r
    | .within a b => row.l ≤ a ∧ a < b ∧ b ≤ row.r

/-- The row says something: more than that the unit is in its window. -/
def LineRow.Says (row : LineRow) : Prop :=
  match row.seen with
  | .at _ => True
  | .within a b => row.l < a ∨ b < row.r

/-- An end in spreads from the mean `m`. -/
noncomputable def std (m sigma : ℝ) : EReal → EReal
  | ⊥ => ⊥
  | ⊤ => ⊤
  | (x : ℝ) => (((x - m) / sigma : ℝ) : EReal)

@[simp] lemma std_bot (m sigma : ℝ) : std m sigma ⊥ = ⊥ := rfl
@[simp] lemma std_top (m sigma : ℝ) : std m sigma ⊤ = ⊤ := rfl
@[simp] lemma std_coe (m sigma x : ℝ) :
    std m sigma (x : EReal) = (((x - m) / sigma : ℝ) : EReal) := rfl

/-- The chance that a normal law with the mean `m` and the spread `sigma` gives to the stretch from `a`
to `b`. -/
noncomputable def normalChance (m sigma : ℝ) (a b : EReal) : ℝ :=
  (areaE (std m sigma b) - areaE (std m sigma a)) / allArea

/-- Its density at `y`. -/
noncomputable def normalDens (m sigma y : ℝ) : ℝ := bell ((y - m) / sigma) / (sigma * allArea)

/-- What a row adds to the log-likelihood: the log of the chance (or the density) of what is known, given
the window. -/
noncomputable def LineRow.logLik (m sigma : ℝ) (row : LineRow) : ℝ :=
  row.n * ((match row.seen with
    | .at y => log (normalDens m sigma y)
    | .within a b => log (normalChance m sigma a b)) - log (normalChance m sigma row.l row.r))

variable {p : ℕ}

/-- A row with its covariates. -/
structure LineRowZ (p : ℕ) where
  row : LineRow
  z : Fin p → ℝ

/-- The log-likelihood of a regression: the mean of a unit is `k.1 + k.2 ⬝ᵥ z`, the spread `sigma`. -/
noncomputable def lineLik (rows : List (LineRowZ p)) (sigma : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ :=
  (rows.map fun r => r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) sigma).sum

/-! ## Checks of the definitions -/

lemma allArea_eq : allArea = √(2 * π) := by
  have h := integral_gaussian (1 / 2)
  rw [show π / (1 / 2) = 2 * π by ring] at h
  rw [← h, allArea]
  congr 1; funext x; simp only [bell]; congr 1; ring

lemma allArea_pos : 0 < allArea := (area_pos 0).trans (area_lt_all 0)

/-- The density is that of Mathlib's normal law with the variance `sigma ^ 2`. -/
lemma normalDens_eq {m sigma : ℝ} (hs : 0 < sigma) (y : ℝ) :
    normalDens m sigma y = ProbabilityTheory.gaussianPDFReal m (sigma ^ 2).toNNReal y := by
  have h1 : √(2 * π * sigma ^ 2) = √(2 * π) * sigma := by
    rw [sqrt_mul (by positivity), sqrt_sq hs.le]
  have e : (((sigma ^ 2).toNNReal : NNReal) : ℝ) = sigma ^ 2 := coe_toNNReal _ (sq_nonneg sigma)
  simp only [normalDens, ProbabilityTheory.gaussianPDFReal, e, allArea_eq, h1, bell]
  rw [div_eq_inv_mul, mul_comm sigma]
  congr 2; field_simp

/-- The chance to be at most `x` has the density for its derivative, and goes to 0 at the lower end: it is
the chance of that law. -/
lemma hasDeriv_normalChance {m sigma : ℝ} (hs : 0 < sigma) (x : ℝ) :
    HasDerivAt (fun x : ℝ => normalChance m sigma ⊥ x) (normalDens m sigma x) x := by
  have h1 : HasDerivAt (fun x : ℝ => (x - m) / sigma) (1 / sigma) x :=
    ((hasDerivAt_id x).sub_const m).div_const sigma
  have h2 := (((hasDeriv_area ((x - m) / sigma)).comp x h1).sub_const 0).div_const allArea
  refine h2.congr_deriv ?_
  have := allArea_pos.ne'
  rw [normalDens]; field_simp

lemma normalChance_all {m sigma : ℝ} : normalChance m sigma ⊥ ⊤ = 1 := by
  simp [normalChance, allArea_pos.ne']

lemma std_strictMono {m sigma : ℝ} (hs : 0 < sigma) : StrictMono (std m sigma) := by
  intro a b hab
  induction a with
  | bot =>
    induction b with
    | bot => exact absurd hab (lt_irrefl _)
    | top => exact bot_lt_top
    | coe b => exact EReal.bot_lt_coe _
  | top => exact absurd hab not_top_lt
  | coe a =>
    induction b with
    | bot => exact absurd hab not_lt_bot
    | top => exact EReal.coe_lt_top _
    | coe b =>
      refine EReal.coe_lt_coe_iff.mpr ?_
      have := EReal.coe_lt_coe_iff.mp hab
      gcongr

lemma normalChance_pos {m sigma : ℝ} (hs : 0 < sigma) {a b : EReal} (hab : a < b) :
    0 < normalChance m sigma a b :=
  div_pos (sub_pos.mpr (areaE_strictMono (std_strictMono hs hab))) allArea_pos

lemma normalDens_pos {m sigma : ℝ} (hs : 0 < sigma) (y : ℝ) : 0 < normalDens m sigma y :=
  div_pos (bell_pos _) (mul_pos hs allArea_pos)

lemma LineRow.window {row : LineRow} (h : row.Legal) : row.l < row.r := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y => exact h.1.trans_le h.2
  | within a b => exact (h.1.trans_lt h.2.1).trans_le h.2.2

/-! ## One row in the mean -/

lemma hasDeriv_std {sigma : ℝ} (e : EReal) (m : ℝ) :
    HasDerivAt (fun m => areaE (std m sigma e)) (-(bellE (std m sigma e) / sigma)) m ∧
      HasDerivAt (fun m => bellE (std m sigma e)) (sideE (std m sigma e) / sigma) m := by
  induction e with
  | bot => constructor <;> simpa using hasDerivAt_const m (0:ℝ)
  | top =>
    constructor
    · simpa using hasDerivAt_const m allArea
    · simpa using hasDerivAt_const m (0:ℝ)
  | coe x =>
    have h1 : HasDerivAt (fun m : ℝ => (x - m) / sigma) (-1 / sigma) m :=
      ((hasDerivAt_id m).const_sub x).div_const sigma
    constructor
    · refine ((hasDeriv_area ((x - m) / sigma)).comp m h1).congr_deriv ?_
      simp only [std_coe, bellE_coe]; ring
    · refine ((hasDeriv_bell ((x - m) / sigma)).comp m h1).congr_deriv ?_
      simp only [std_coe, sideE_coe]; ring

/-- The mean of a normal law cut to a stretch, in spreads from its own mean. -/
noncomputable def cutMean (a b : EReal) : ℝ := (bellE a - bellE b) / (areaE b - areaE a)

/-- The log of the chance of a stretch: its slope in the mean, and how that falls. -/
lemma hasDeriv_logChance {sigma : ℝ} (hs : 0 < sigma) {a b : EReal} (hab : a < b) (m : ℝ) :
    HasDerivAt (fun m => log (normalChance m sigma a b))
      (cutMean (std m sigma a) (std m sigma b) / sigma) m ∧
    HasDerivAt (fun m => cutMean (std m sigma a) (std m sigma b) / sigma)
      ((spread (std m sigma a) (std m sigma b) - 1) / sigma ^ 2) m := by
  have hP : 0 < areaE (std m sigma b) - areaE (std m sigma a) :=
    sub_pos.mpr (areaE_strictMono (std_strictMono hs hab))
  have hA := allArea_pos
  have da := hasDeriv_std (sigma := sigma) a m
  have db := hasDeriv_std (sigma := sigma) b m
  have dP := db.1.sub da.1
  constructor
  · have h := (dP.div_const allArea).log (div_pos hP hA).ne'
    refine h.congr_deriv ?_
    simp only [cutMean, Pi.sub_apply]
    field_simp; ring
  · have h := ((da.2.sub db.2).div dP hP.ne').div_const sigma
    refine h.congr_deriv ?_
    simp only [spread, Pi.sub_apply]
    field_simp; ring

/-- The slope of a row in the mean, but for the factor `n / sigma`: where the unit is, on average, by what
is known, less where it is by its window alone. -/
noncomputable def LineRow.pull (m sigma : ℝ) (row : LineRow) : ℝ :=
  (match row.seen with
    | .at y => (y - m) / sigma
    | .within a b => cutMean (std m sigma a) (std m sigma b)) -
  cutMean (std m sigma row.l) (std m sigma row.r)

/-- **One row.** Its slope in the mean, and that it falls if the row says something. -/
lemma hasDeriv_lineRow {row : LineRow} (h : row.Legal) {sigma : ℝ} (hs : 0 < sigma) :
    (∀ m, HasDerivAt (fun m => row.logLik m sigma) (row.n / sigma * row.pull m sigma) m) ∧
    ∃ g : ℝ → ℝ, (∀ m, HasDerivAt (fun m => row.n / sigma * row.pull m sigma) (g m) m) ∧
      (∀ m, g m ≤ 0) ∧ (row.Says → ∀ m, g m < 0) := by
  have hw := LineRow.window h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  have dw := fun m => hasDeriv_logChance hs hw m
  cases seen with
  | «at» y =>
    have d0 : ∀ m, HasDerivAt (fun m : ℝ => (y - m) / sigma) (-1 / sigma) m := fun m =>
      ((hasDerivAt_id m).const_sub y).div_const sigma
    have d1 : ∀ m, HasDerivAt (fun m => log (normalDens m sigma y)) ((y - m) / sigma / sigma) m := by
      intro m
      have h1 := (((hasDeriv_bell ((y - m) / sigma)).comp m (d0 m)).div_const
        (sigma * allArea)).log (normalDens_pos hs y).ne'
      refine h1.congr_deriv ?_
      have := (bell_pos ((y - m) / sigma)).ne'
      have := allArea_pos.ne'
      simp only [Function.comp]
      field_simp
    refine ⟨fun m => ?_, fun m => n / sigma ^ 2 * -spread (std m sigma l) (std m sigma r),
      fun m => ?_, fun m => ?_, fun _ m => ?_⟩
    · refine (((d1 m).sub (dw m).1).const_mul n).congr_deriv ?_
      simp only [LineRow.pull]; ring
    · have h1 := (((d0 m).div_const sigma).sub (dw m).2).const_mul n
      refine (h1.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
      · simp only [LineRow.pull, Pi.sub_apply]; ring
      · field_simp; ring
    · have := spread_pos (std_strictMono (m := m) hs hw)
      have := mul_pos (show 0 < n / sigma ^ 2 by positivity) this
      linarith
    · have := spread_pos (std_strictMono (m := m) hs hw)
      have := mul_pos (show 0 < n / sigma ^ 2 by positivity) this
      linarith
  | within a b =>
    have dr := fun m => hasDeriv_logChance hs h.2.1 m
    have hle : ∀ m, spread (std m sigma a) (std m sigma b) ≤
        spread (std m sigma l) (std m sigma r) := by
      intro m
      by_cases hsay : l < a ∨ b < r
      · exact (spread_lt ((std_strictMono hs).monotone h.1) (std_strictMono hs h.2.1)
          ((std_strictMono hs).monotone h.2.2)
          (hsay.imp (fun h => std_strictMono hs h) fun h => std_strictMono hs h)).le
      · push Not at hsay
        have e1 : a = l := le_antisymm hsay.1 h.1
        have e2 : b = r := le_antisymm h.2.2 hsay.2
        rw [e1, e2]
    refine ⟨fun m => ?_, fun m => n / sigma ^ 2 * (spread (std m sigma a) (std m sigma b) -
      spread (std m sigma l) (std m sigma r)), fun m => ?_, fun m => ?_, fun hsay m => ?_⟩
    · refine (((dr m).1.sub (dw m).1).const_mul n).congr_deriv ?_
      simp only [LineRow.pull]; ring
    · have h1 := ((dr m).2.sub (dw m).2).const_mul n
      refine (h1.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
      · simp only [LineRow.pull, Pi.sub_apply]; ring
      · field_simp; ring
    · exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith [hle m])
    · refine mul_neg_of_pos_of_neg (by positivity) (sub_neg.mpr ?_)
      exact spread_lt ((std_strictMono hs).monotone h.1) (std_strictMono hs h.2.1)
        ((std_strictMono hs).monotone h.2.2)
        (hsay.imp (fun h => std_strictMono hs h) fun h => std_strictMono hs h)

/-- A row is concave in the mean, and strictly if it says something. -/
theorem line_row_concave {row : LineRow} (h : row.Legal) {sigma : ℝ} (hs : 0 < sigma) :
    ConcaveOn ℝ univ (fun m => row.logLik m sigma) ∧
      (row.Says → StrictConcaveOn ℝ univ (fun m => row.logLik m sigma)) := by
  obtain ⟨d1, g, d2, hle, hlt⟩ := hasDeriv_lineRow h hs
  refine ⟨?_, fun hsay => strictConcave_of_derivs convex_univ fun m _ => ⟨d1 m, d2 m, hlt hsay m⟩⟩
  apply concaveOn_of_hasDerivWithinAt2_nonpos convex_univ
    (f' := fun m => row.n / sigma * row.pull m sigma) (f'' := g)
  · exact fun m _ => (d1 m).continuousAt.continuousWithinAt
  · exact fun m _ => (d1 m).hasDerivWithinAt
  · exact fun m _ => (d2 m).hasDerivWithinAt
  · exact fun m _ => hle m

/-! ## The sample -/

/-- The covariates, with a 1 in front, of the rows that say something have full rank. -/
def LineFullRank (rows : List (LineRowZ p)) : Prop :=
  ∀ (c : ℝ) (kappa : Fin p → ℝ), (∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z = 0) →
    c = 0 ∧ kappa = 0

/-- **Theorem 7.** At a held spread the log-likelihood is strictly concave in the constant and all the
coefficients together, for any rows in any windows. -/
theorem strictConcave_lineLik {rows : List (LineRowZ p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : LineFullRank rows) {sigma : ℝ} (hs : 0 < sigma) :
    StrictConcaveOn ℝ univ (lineLik rows sigma) := by
  refine ⟨convex_univ, fun k _ k' _ hne s t hs' ht hst => ?_⟩
  have hex : ∃ r ∈ rows, r.row.Says ∧ k.1 + k.2 ⬝ᵥ r.z ≠ k'.1 + k'.2 ⬝ᵥ r.z := by
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hf (k.1 - k'.1) (k.2 - k'.2) fun r hrr hs => by
      rw [sub_dotProduct]; linarith [hcon r hrr hs]
    exact hne (Prod.ext (sub_eq_zero.mp h1) (sub_eq_zero.mp h2))
  have lin : ∀ z : Fin p → ℝ, (s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ z =
      s • (k.1 + k.2 ⬝ᵥ z) + t • (k'.1 + k'.2 ⬝ᵥ z) := by
    intro z
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct,
      smul_dotProduct, smul_eq_mul]
    ring
  have le : ∀ r ∈ rows, s * r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) sigma +
      t * r.row.logLik (k'.1 + k'.2 ⬝ᵥ r.z) sigma ≤
      r.row.logLik ((s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ r.z) sigma := by
    intro r hrr
    rw [lin]
    exact (line_row_concave (h r hrr) hs).1.2 (mem_univ _) (mem_univ _) hs'.le ht.le hst
  have lt : ∃ r ∈ rows, s * r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) sigma +
      t * r.row.logLik (k'.1 + k'.2 ⬝ᵥ r.z) sigma <
      r.row.logLik ((s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ r.z) sigma := by
    obtain ⟨r, hrr, hsays, hd⟩ := hex
    refine ⟨r, hrr, ?_⟩
    rw [lin]
    exact ((line_row_concave (h r hrr) hs).2 hsays).2 (mem_univ _) (mem_univ _) hd hs' ht hst
  have e : s • lineLik rows sigma k + t • lineLik rows sigma k' =
      (rows.map fun r => s * r.row.logLik (k.1 + k.2 ⬝ᵥ r.z) sigma +
        t * r.row.logLik (k'.1 + k'.2 ⬝ᵥ r.z) sigma).sum := by
    simp only [lineLik, smul_eq_mul, List.sum_map_add, List.sum_map_mul_left]
  rw [e]
  exact List.sum_lt_sum _ _ le lt

lemma continuousAt_areaE {q : ℝ × ℝ} (hs : 0 < q.1) (e : EReal) :
    ContinuousAt (fun q : ℝ × ℝ => areaE (std q.2 q.1 e)) q := by
  induction e with
  | bot => exact continuousAt_const
  | top => exact continuousAt_const
  | coe x =>
    have h1 : ContinuousAt (fun q : ℝ × ℝ => (x - q.2) / q.1) q :=
      (continuousAt_const.sub continuousAt_snd).div continuousAt_fst hs.ne'
    exact ContinuousAt.comp (g := area) (f := fun q : ℝ × ℝ => (x - q.2) / q.1)
      (hasDeriv_area _).continuousAt h1

lemma continuousAt_logChance {q : ℝ × ℝ} (hs : 0 < q.1) {a b : EReal} (hab : a < b) :
    ContinuousAt (fun q : ℝ × ℝ => log (normalChance q.2 q.1 a b)) q :=
  (((continuousAt_areaE hs b).sub (continuousAt_areaE hs a)).div_const allArea).log
    (normalChance_pos hs hab).ne'

/-- A row is continuous in the spread and the mean at once. -/
lemma continuousAt_lineRow {row : LineRow} (h : row.Legal) {q : ℝ × ℝ} (hs : 0 < q.1) :
    ContinuousAt (fun q : ℝ × ℝ => row.logLik q.2 q.1) q := by
  have hw := continuousAt_logChance hs (LineRow.window h)
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, h⟩ := h
  refine continuousAt_const.mul (ContinuousAt.sub ?_ hw)
  cases seen with
  | «at» y =>
    have h1 : ContinuousAt (fun q : ℝ × ℝ => (y - q.2) / q.1) q :=
      (continuousAt_const.sub continuousAt_snd).div continuousAt_fst hs.ne'
    have h2 : ContinuousAt (fun q : ℝ × ℝ => bell ((y - q.2) / q.1)) q :=
      ContinuousAt.comp (g := bell) (f := fun q : ℝ × ℝ => (y - q.2) / q.1)
        continuous_bell.continuousAt h1
    exact (h2.div (continuousAt_fst.mul continuousAt_const) (mul_pos hs allArea_pos).ne').log
      (normalDens_pos hs y).ne'
  | within a b => exact continuousAt_logChance hs h.2.1

lemma continuousOn_lineLik {rows : List (LineRowZ p)} (h : ∀ r ∈ rows, r.row.Legal) :
    ContinuousOn (fun q : ℝ × (ℝ × (Fin p → ℝ)) => lineLik rows q.1 q.2) (Ioi 0 ×ˢ univ) := by
  intro q hq
  have hs : 0 < q.1 := hq.1
  refine ContinuousAt.continuousWithinAt ?_
  induction rows with
  | nil => simpa [lineLik] using continuousAt_const
  | cons r rows ih =>
    have h1 : ContinuousAt (fun q : ℝ × (ℝ × (Fin p → ℝ)) =>
        r.row.logLik (q.2.1 + q.2.2 ⬝ᵥ r.z) q.1) q := by
      have hd : Continuous (fun q : ℝ × (ℝ × (Fin p → ℝ)) => q.2.2 ⬝ᵥ r.z) := by
        unfold dotProduct; fun_prop
      have hm : ContinuousAt (fun q : ℝ × (ℝ × (Fin p → ℝ)) => (q.1, q.2.1 + q.2.2 ⬝ᵥ r.z)) q :=
        (continuous_fst.prodMk ((continuous_fst.comp continuous_snd).add hd)).continuousAt
      exact ContinuousAt.comp (f := fun q : ℝ × (ℝ × (Fin p → ℝ)) => (q.1, q.2.1 + q.2.2 ⬝ᵥ r.z))
        (x := q) (g := fun p : ℝ × ℝ => r.row.logLik p.2 p.1)
        (continuousAt_lineRow (h r List.mem_cons_self) hs) hm
    have h2 := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    refine (h1.add h2).congr (Eventually.of_forall fun q => ?_)
    simp only [lineLik, List.map_cons, List.sum_cons, Pi.add_apply]

/-! ## The curve -/

/-- For a log-likelihood `L` in the spread and `k`, the constant and the coefficients: a *peak*. Near it,
in all of them at once, every other point is lower. -/
def IsSpreadPeak (L : ℝ → ℝ × (Fin p → ℝ) → ℝ) (sigma : ℝ) (k : ℝ × (Fin p → ℝ)) : Prop :=
  0 < sigma ∧ ∀ᶠ q : ℝ × (ℝ × (Fin p → ℝ)) in 𝓝 (sigma, k), q ≠ (sigma, k) → L q.1 q.2 < L sigma k

/-- The spreads at which some constant and coefficients are the best. -/
def bestSpreads (L : ℝ → ℝ × (Fin p → ℝ) → ℝ) : Set ℝ :=
  {sigma | 0 < sigma ∧ ∃ k, ∀ k', L sigma k' ≤ L sigma k}

/-- The curve: the highest log-likelihood (the least upper bound) at each spread. -/
noncomputable def bestAtSpread (L : ℝ → ℝ × (Fin p → ℝ) → ℝ) (sigma : ℝ) : ℝ := ⨆ k, L sigma k

lemma isSpreadPeak_iff (L : ℝ → ℝ × (Fin p → ℝ) → ℝ) {sigma : ℝ} (hs : 0 < sigma)
    (k : ℝ × (Fin p → ℝ)) : IsSpreadPeak L sigma k ↔
      IsPeakOf (fun q : ℝ × (ℝ × (Fin p → ℝ)) => L q.1 q.2) (Ioi 0 ×ˢ univ) (sigma, k) := by
  constructor
  · rintro ⟨-, h⟩
    refine ⟨⟨hs, mem_univ _⟩, ?_⟩
    filter_upwards [h] with q hq _ hne using hq hne
  · rintro ⟨-, h⟩
    refine ⟨hs, ?_⟩
    filter_upwards [h, continuousAt_fst.eventually_const_lt hs] with q hq h1 hne
    exact hq ⟨h1, mem_univ _⟩ hne

lemma bestAtSpread_eq {L : ℝ → ℝ × (Fin p → ℝ) → ℝ} {sigma : ℝ} {k : ℝ × (Fin p → ℝ)}
    (h : ∀ k', L sigma k' ≤ L sigma k) : bestAtSpread L sigma = L sigma k :=
  le_antisymm (ciSup_le h) (le_ciSup (f := L sigma) ⟨L sigma k, by rintro _ ⟨k', rfl⟩; exact h k'⟩ k)

/-- The peaks are one to one with those of the curve, for any log-likelihood that is continuous and, at
each spread, strictly concave. -/
lemma spread_peaks {L : ℝ → ℝ × (Fin p → ℝ) → ℝ}
    (hc : ContinuousOn (fun q : ℝ × (ℝ × (Fin p → ℝ)) => L q.1 q.2) (Ioi 0 ×ˢ univ))
    (H : ∀ s ∈ Ioi (0:ℝ), StrictConcaveOn ℝ univ (L s)) :
    BijOn Prod.fst {q : ℝ × (ℝ × (Fin p → ℝ)) | IsSpreadPeak L q.1 q.2}
      {sigma | IsPeakOf (bestAtSpread L) (bestSpreads L) sigma} := by
  have e1 : curveSet L (Ioi 0) univ = bestSpreads L := by
    ext s
    constructor
    · rintro ⟨hs, k, -, hk⟩; exact ⟨hs, k, fun k' => hk k' (mem_univ _)⟩
    · rintro ⟨hs, k, hk⟩; exact ⟨hs, k, mem_univ _, fun k' _ => hk k'⟩
  have e2 : EqOn (highCurve L univ) (bestAtSpread L) (bestSpreads L) := by
    rintro s ⟨-, k, hk⟩
    have h1 := highestAt_spec (ℓ := L) (J := univ) (b := s) ⟨k, mem_univ _, fun k' _ => hk k'⟩
    exact (bestAtSpread_eq fun k' => h1.2 k' (mem_univ _)).symm
  have congr : ∀ {f g : ℝ → ℝ} {S : Set ℝ} {x : ℝ}, EqOn f g S → IsPeakOf f S x → IsPeakOf g S x := by
    intro f g S x e h
    refine ⟨h.1, ?_⟩
    filter_upwards [h.2] with y hy hyS hne
    rw [← e hyS, ← e h.1]; exact hy hyS hne
  have key := peaks_bijOn_highCurve isOpen_Ioi isOpen_univ hc H
  rw [e1] at key
  have s1 : {q : ℝ × (ℝ × (Fin p → ℝ)) | IsSpreadPeak L q.1 q.2} =
      {q | IsPeakOf (fun q : ℝ × (ℝ × (Fin p → ℝ)) => L q.1 q.2) (Ioi 0 ×ˢ univ) q} := by
    ext q
    exact ⟨fun h => (isSpreadPeak_iff L h.1 q.2).mp h, fun h => (isSpreadPeak_iff L h.1.1 q.2).mpr h⟩
  have s2 : {s | IsPeakOf (highCurve L univ) (bestSpreads L) s} =
      {s | IsPeakOf (bestAtSpread L) (bestSpreads L) s} := by
    ext s; exact ⟨congr e2, congr e2.symm⟩
  rwa [s1, ← s2]

/-- **The peaks of a normal regression are those of one curve.** Let the rows be legal, of any kind and in
any windows, and the covariates of full rank. Then the peaks of the log-likelihood in the spread, the
constant and the coefficients are one to one with the peaks of the curve in the spread alone. -/
theorem normal_peaks_of_curve {rows : List (LineRowZ p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : LineFullRank rows) :
    BijOn Prod.fst {q : ℝ × (ℝ × (Fin p → ℝ)) | IsSpreadPeak (lineLik rows) q.1 q.2}
      {sigma | IsPeakOf (bestAtSpread (lineLik rows)) (bestSpreads (lineLik rows)) sigma} :=
  spread_peaks (continuousOn_lineLik h) fun _ hs => strictConcave_lineLik h hf hs

/-! ## The LogNormal -/

/-- An age on the log scale: the age 0 is the lower end. -/
noncomputable def logEnd (x : ℝ) : EReal := if x ≤ 0 then ⊥ else (log x : ℝ)

/-- The end of a window on the log scale. -/
noncomputable def logEndTop : WithTop ℝ → EReal
  | ⊤ => ⊤
  | (x : ℝ) => logEnd x

/-- A row of ages, on the log scale. -/
noncomputable def Row.onLog (row : Row) : LineRow where
  seen := match row.seen with
    | .failedAt x => .at (log x)
    | .running x => .within (logEnd x) (logEndTop row.r)
    | .failedBy x => .within (logEnd row.l) (logEnd x)
    | .failedBetween a b => .within (logEnd a) (logEnd b)
  l := logEnd row.l
  r := logEndTop row.r
  n := row.n

/-- The log of the age, times the weight, for a failure at a known age: the density of the age is that of
its log, divided by the age. -/
noncomputable def Row.logAge (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * log x
  | _ => 0

/-- The log-likelihood of a LogNormal regression: the log of the age of a unit is normal with the mean
`k.1 + k.2 ⬝ᵥ z` and the spread `sigma`. In SurPyval's `LogNormalAFT` `mu` is `k.1` and the coefficients are
`-k.2`: there the mean is `mu - coefficients ⬝ᵥ z`. That changes no peak but its sign in `k.2`. -/
noncomputable def lognormalLik (rows : List (PHRow p)) (sigma : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ :=
  (rows.map fun r => r.row.onLog.logLik (k.1 + k.2 ⬝ᵥ r.z) sigma - r.row.logAge).sum

lemma logEnd_lt {x y : ℝ} (hx : 0 ≤ x) (h : x < y) : logEnd x < logEnd y := by
  have hy : ¬y ≤ 0 := not_le.mpr (hx.trans_lt h)
  unfold logEnd
  rw [ite_eq_right hy]
  split_ifs with h1
  · exact EReal.bot_lt_coe _
  · exact EReal.coe_lt_coe_iff.mpr (log_lt_log (not_le.mp h1) h)

lemma logEndTop_lt {x : ℝ} {y : WithTop ℝ} (hx : 0 ≤ x) (h : (x : WithTop ℝ) < y) :
    logEnd x < logEndTop y := by
  induction y with
  | top =>
    show logEnd x < ⊤
    unfold logEnd
    split_ifs
    · exact bot_lt_top
    · exact EReal.coe_lt_top _
  | coe y => exact logEnd_lt hx (WithTop.coe_lt_coe.mp h)

lemma logEndTop_le {x : ℝ} {y : WithTop ℝ} (hx : 0 ≤ x) (h : (x : WithTop ℝ) ≤ y) :
    logEnd x ≤ logEndTop y := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (logEndTop_lt hx h).le

lemma logEnd_coe {x : ℝ} (hx : 0 < x) : logEnd x = (log x : ℝ) := ite_eq_right (not_le.mpr hx)

lemma Row.onLog_legal {row : Row} (h : row.Legal) : row.onLog.Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have le : ∀ x y : ℝ, 0 ≤ x → x ≤ y → logEnd x ≤ logEnd y := fun x y hx hxy => by
    rcases hxy.eq_or_lt with rfl | hxy
    · exact le_rfl
    · exact (logEnd_lt hx hxy).le
  refine ⟨hn, ?_⟩
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    have h1 := logEnd_lt hl h.1
    have h2 := logEndTop_le hx.le h.2
    rw [logEnd_coe hx] at h1 h2
    exact ⟨h1, h2⟩
  | running x => exact ⟨le _ _ hl h.1, logEndTop_lt (hl.trans h.1) h.2, le_rfl⟩
  | failedBy x => exact ⟨le_rfl, logEnd_lt hl h.1, logEndTop_le (hl.trans h.1.le) h.2⟩
  | failedBetween a b =>
    exact ⟨le _ _ hl h.1, logEnd_lt (hl.trans h.1) h.2.1,
      logEndTop_le ((hl.trans h.1).trans h.2.1.le) h.2.2⟩

/-- A row says something on the log scale exactly if it does. -/
lemma Row.onLog_says {row : Row} (h : row.Legal) : row.onLog.Says ↔ row.Says := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have iff : ∀ x y : ℝ, 0 ≤ x → x ≤ y → (logEnd x < logEnd y ↔ x < y) := fun x y hx hxy =>
    ⟨fun h => lt_of_le_of_ne hxy fun he => by rw [he] at h; exact lt_irrefl _ h, logEnd_lt hx⟩
  have iff' : ∀ (x : ℝ) (y : WithTop ℝ), 0 ≤ x → (x : WithTop ℝ) ≤ y →
      (logEnd x < logEndTop y ↔ (x : WithTop ℝ) < y) := fun x y hx hxy =>
    ⟨fun h => lt_of_le_of_ne hxy fun he => by rw [← he] at h; exact lt_irrefl _ h, logEndTop_lt hx⟩
  cases seen with
  | failedAt x => exact Iff.rfl
  | running x =>
    show logEnd l < logEnd x ∨ logEndTop r < logEndTop r ↔ l < x
    rw [iff l x hl h.1]; simp
  | failedBy x =>
    show logEnd l < logEnd l ∨ logEnd x < logEndTop r ↔ (x : WithTop ℝ) < r
    rw [iff' x r (hl.trans h.1.le) h.2]; simp
  | failedBetween a b =>
    show logEnd l < logEnd a ∨ logEnd b < logEndTop r ↔ l < a ∨ (b : WithTop ℝ) < r
    rw [iff l a hl h.1, iff' b r ((hl.trans h.1).trans h.2.1.le) h.2.2]

lemma lognormalLik_eq (rows : List (PHRow p)) (sigma : ℝ) (k : ℝ × (Fin p → ℝ)) :
    lognormalLik rows sigma k = lineLik (rows.map fun r => ⟨r.row.onLog, r.z⟩) sigma k -
      (rows.map fun r => r.row.logAge).sum := by
  induction rows with
  | nil => simp [lognormalLik, lineLik]
  | cons r rows ih =>
    simp only [lognormalLik, lineLik, List.map_cons, List.sum_cons, List.map_map,
      Function.comp_def] at ih ⊢
    rw [ih]; ring

/-- What the theorem on the LogNormal asks of the covariates is `LineFullRank` on the log scale. -/
lemma onLog_fullRank {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : ∀ (c : ℝ) (kappa : Fin p → ℝ), (∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z = 0) →
      c = 0 ∧ kappa = 0) :
    (∀ r ∈ (rows.map fun r => (⟨r.row.onLog, r.z⟩ : LineRowZ p)), r.row.Legal) ∧
      LineFullRank (rows.map fun r => (⟨r.row.onLog, r.z⟩ : LineRowZ p)) := by
  refine ⟨fun r hr => ?_, fun c kappa h0 => hf c kappa fun r hr hsay =>
    h0 ⟨r.row.onLog, r.z⟩ (List.mem_map.mpr ⟨r, hr, rfl⟩) ((Row.onLog_says (h r hr)).mpr hsay)⟩
  obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hr
  exact Row.onLog_legal (h r' hr')

/-- **Theorem 7 for the LogNormal:** at a held spread the log-likelihood is strictly concave in the
constant and all the coefficients together. -/
theorem strictConcave_lognormalLik {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : ∀ (c : ℝ) (kappa : Fin p → ℝ), (∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z = 0) →
      c = 0 ∧ kappa = 0) {sigma : ℝ} (hs : 0 < sigma) :
    StrictConcaveOn ℝ univ (lognormalLik rows sigma) := by
  obtain ⟨hL, hF⟩ := onLog_fullRank h hf
  have e : lognormalLik rows sigma = fun k =>
      lineLik (rows.map fun r => ⟨r.row.onLog, r.z⟩) sigma k + -(rows.map fun r => r.row.logAge).sum := by
    funext k; rw [lognormalLik_eq]; ring
  rw [e]; exact (strictConcave_lineLik hL hF hs).add_const _

/-- **The peaks of a LogNormal regression are those of one curve.** Let the rows be legal, of any kind,
with late entry, right truncation or both, and the 1 and the covariates of the rows that say something of
full rank. Then the peaks of the log-likelihood in the spread, the constant and the coefficients are one to
one with the peaks of the curve in the spread alone. -/
theorem lognormal_peaks_of_curve {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : ∀ (c : ℝ) (kappa : Fin p → ℝ), (∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z = 0) →
      c = 0 ∧ kappa = 0) :
    BijOn Prod.fst {q : ℝ × (ℝ × (Fin p → ℝ)) | IsSpreadPeak (lognormalLik rows) q.1 q.2}
      {sigma | IsPeakOf (bestAtSpread (lognormalLik rows)) (bestSpreads (lognormalLik rows))
        sigma} := by
  set line : List (LineRowZ p) := rows.map fun r => ⟨r.row.onLog, r.z⟩ with hline
  set A := (rows.map fun r => r.row.logAge).sum with hA
  have hL : ∀ r ∈ line, r.row.Legal := by
    intro r hr
    obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hr
    exact Row.onLog_legal (h r' hr')
  have hF : LineFullRank line := fun c kappa h0 => hf c kappa fun r hr hsay =>
    h0 ⟨r.row.onLog, r.z⟩ (List.mem_map.mpr ⟨r, hr, rfl⟩) ((Row.onLog_says (h r hr)).mpr hsay)
  have e : lognormalLik rows = fun s k => lineLik line s k + -A := by
    funext s k; rw [lognormalLik_eq]; ring
  refine spread_peaks ?_ fun s hs => ?_
  · rw [e]; exact (continuousOn_lineLik hL).add continuousOn_const
  · rw [e]; exact (strictConcave_lineLik hL hF hs).add_const (-A)

end Surpyval

#print axioms Surpyval.strictConcave_lineLik
#print axioms Surpyval.strictConcave_lognormalLik
#print axioms Surpyval.normal_peaks_of_curve
#print axioms Surpyval.lognormal_peaks_of_curve
