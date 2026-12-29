import SurpyvalProofs.NormalEnds

/-!
# What the theorems of truncated.rst are about

The data, a law with a place and a spread, and its log-likelihood, for every file on
`docs/proofs/truncated.rst`.

* A row is a `LineRow` (`NormalRegression.lean`): a failure at `y`, or a range from `p` to `q`, in the
  window from `l` to `r`, with a weight. An end is a number or infinite. `y` is the log of the age for a
  Weibull, a LogNormal and a LogLogistic, and the age itself for a Normal, a Logistic, a Gumbel and a
  GumbelLEV. `TruncatedPackage.lean` has the step from the rows of SurPyval.
* A `Law` is a distribution on the line with a density that is continuous and above `0`. The four of the
  page are `normal`, `logistic`, `smallest` and `largest`; `Law.ratio` is one with a known hazard ratio,
  and `Law.flip` the mirror image.
* A member is `z = a y + b` with `0 < a`: `a` is one over the spread, and `b = - mu / sigma`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedDefinitions

/-! ## Laws -/

/-- A distribution on the line: `F` the chance to have failed, `f` its density. -/
structure Law where
  F : ℝ → ℝ
  f : ℝ → ℝ
  deriv : ∀ z, HasDerivAt F (f z) z
  cont : Continuous f
  pos : ∀ z, 0 < f z
  low : Tendsto F atBot (𝓝 0)
  high : Tendsto F atTop (𝓝 1)

namespace Law

variable (L : Law)

lemma mono : StrictMono L.F := strictMono_of_deriv_pos fun z => by rw [(L.deriv z).deriv]; exact L.pos z

lemma F_pos (z : ℝ) : 0 < L.F z :=
  lt_of_le_of_lt (le_of_tendsto L.low ((eventually_le_atBot (z - 1)).mono fun _ h => L.mono.monotone h))
    (L.mono (by linarith : z - 1 < z))

lemma F_lt_one (z : ℝ) : L.F z < 1 :=
  lt_of_lt_of_le (L.mono (by linarith : z < z + 1))
    (ge_of_tendsto L.high ((eventually_ge_atTop (z + 1)).mono fun _ h => L.mono.monotone h))

lemma cont_F : Continuous L.F := continuous_iff_continuousAt.mpr fun z => (L.deriv z).continuousAt

/-- The chance of a member to have failed by an end: `0` at minus infinity and `1` at infinity. -/
noncomputable def upTo (a b : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (x : ℝ) => L.F (a * x + b)

@[simp] lemma upTo_bot (a b : ℝ) : L.upTo a b ⊥ = 0 := rfl
@[simp] lemma upTo_top (a b : ℝ) : L.upTo a b ⊤ = 1 := rfl
@[simp] lemma upTo_coe (a b x : ℝ) : L.upTo a b (x : EReal) = L.F (a * x + b) := rfl

lemma upTo_nonneg (a b : ℝ) (e : EReal) : 0 ≤ L.upTo a b e := by
  induction e with
  | bot => exact le_rfl
  | top => exact zero_le_one
  | coe x => exact (L.F_pos _).le

lemma upTo_le_one (a b : ℝ) (e : EReal) : L.upTo a b e ≤ 1 := by
  induction e with
  | bot => exact zero_le_one
  | top => exact le_rfl
  | coe x => exact (L.F_lt_one _).le

lemma upTo_strictMono {a : ℝ} (ha : 0 < a) (b : ℝ) : StrictMono (L.upTo a b) := by
  intro p q h
  induction p with
  | bot =>
    induction q with
    | bot => exact absurd h (lt_irrefl _)
    | top => exact zero_lt_one
    | coe q => exact L.F_pos _
  | top => exact absurd h not_top_lt
  | coe p =>
    induction q with
    | bot => exact absurd h not_lt_bot
    | top => exact L.F_lt_one _
    | coe q => exact L.mono (by have := EReal.coe_lt_coe_iff.mp h; nlinarith)

/-- The chance of the range from `p` to `q`. -/
noncomputable def chance (a b : ℝ) (p q : EReal) : ℝ := L.upTo a b q - L.upTo a b p

lemma chance_pos {a : ℝ} (ha : 0 < a) (b : ℝ) {p q : EReal} (h : p < q) : 0 < L.chance a b p q :=
  sub_pos.mpr (L.upTo_strictMono ha b h)

lemma chance_le_one (a b : ℝ) (p q : EReal) : L.chance a b p q ≤ 1 := by
  have := L.upTo_nonneg a b p; have := L.upTo_le_one a b q; unfold chance; linarith

lemma chance_mono {a : ℝ} (ha : 0 < a) (b : ℝ) {p q l r : EReal} (h1 : l ≤ p) (h2 : q ≤ r) :
    L.chance a b p q ≤ L.chance a b l r := by
  have := (L.upTo_strictMono ha b).monotone h1; have := (L.upTo_strictMono ha b).monotone h2
  unfold chance; linarith

/-- The density of a member at `y`. -/
noncomputable def dens (a b y : ℝ) : ℝ := a * L.f (a * y + b)

lemma dens_pos {a : ℝ} (ha : 0 < a) (b y : ℝ) : 0 < L.dens a b y := mul_pos ha (L.pos _)

/-- The chance of what is known of a unit, the density for a failure at a known time. -/
noncomputable def seen (a b : ℝ) : LineSeen → ℝ
  | .at y => L.dens a b y
  | .within p q => L.chance a b p q

/-- What a row adds to the log-likelihood. -/
noncomputable def add (a b : ℝ) (row : LineRow) : ℝ :=
  row.n * (log (L.seen a b row.seen) - log (L.chance a b row.l row.r))

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of the member `(a, b)`. -/
noncomputable def lik (D : ι → LineRow) (a b : ℝ) : ℝ := ∑ i, L.add a b (D i)

/-- `(a, b)` is a highest point. -/
def IsBest (D : ι → LineRow) (a b : ℝ) : Prop := 0 < a ∧ ∀ a' b', 0 < a' → L.lik D a' b' ≤ L.lik D a b

/-- There is a highest point. -/
def HasBest (D : ι → LineRow) : Prop := ∃ a b, L.IsBest D a b

/-! ### The mirror image, and a known hazard ratio -/

/-- The law of `-z`. -/
noncomputable def flip : Law where
  F z := 1 - L.F (-z)
  f z := L.f (-z)
  deriv z := by simpa using ((L.deriv (-z)).comp z (hasDerivAt_neg z)).const_sub 1
  cont := L.cont.comp continuous_neg
  pos z := L.pos _
  low := by simpa using (L.high.comp tendsto_neg_atBot_atTop).const_sub 1
  high := by simpa using (L.low.comp tendsto_neg_atTop_atBot).const_sub 1

/-- The law with `rho` times the hazard: the chance to live past `z` is `(1 - F z) ^ rho` (`hr=`). -/
noncomputable def ratio (rho : ℝ) (h : 0 < rho) : Law where
  F z := 1 - (1 - L.F z) ^ rho
  f z := rho * L.f z * (1 - L.F z) ^ (rho - 1)
  deriv z := by
    have h0 : 0 < 1 - L.F z := sub_pos.mpr (L.F_lt_one z)
    refine ((((L.deriv z).const_sub 1).rpow_const (p := rho) (Or.inl h0.ne')).const_sub 1).congr_deriv ?_
    ring
  cont := by
    refine (continuous_const.mul L.cont).mul ((continuous_const.sub L.cont_F).rpow_const fun z => Or.inl ?_)
    exact (sub_pos.mpr (L.F_lt_one z)).ne'
  pos z := mul_pos (mul_pos h (L.pos z)) (rpow_pos_of_pos (sub_pos.mpr (L.F_lt_one z)) _)
  low := by
    have := (((L.low.const_sub 1).rpow_const (p := rho) (Or.inl (by norm_num)))).const_sub 1
    simpa using this
  high := by
    have := (((L.high.const_sub 1).rpow_const (p := rho) (Or.inr h.le))).const_sub 1
    simpa [zero_rpow h.ne'] using this

end Law

/-! ## The four laws of the page -/

/-- The standard normal law (Normal, LogNormal). -/
noncomputable def normal : Law where
  F z := area z / allArea
  f z := bell z / allArea
  deriv z := (hasDeriv_area z).div_const _
  cont := by unfold bell; fun_prop
  pos z := div_pos (bell_pos z) allArea_pos
  low := by
    have h := (tailN_atTop.comp tendsto_neg_atBot_atTop).div_const allArea
    rw [zero_div] at h
    exact h.congr fun z => by rw [Function.comp, area_eq_tail]
  high := by
    have h := (tailN_atTop.const_sub allArea).div_const allArea
    rw [sub_zero, div_self allArea_pos.ne'] at h
    exact h.congr fun z => by unfold tailN; ring

/-- The logistic law (Logistic, LogLogistic). -/
noncomputable def logistic : Law where
  F z := 1 / (1 + exp (-z))
  f z := exp (-z) / (1 + exp (-z)) ^ 2
  deriv z := by
    have h : HasDerivAt (fun z : ℝ => 1 + exp (-z)) (-exp (-z)) z := by
      simpa using ((hasDerivAt_neg z).exp).const_add 1
    have := h.inv (by positivity)
    simp only [one_div]
    refine this.congr_deriv ?_
    ring
  cont := by fun_prop (disch := intro z; positivity)
  pos z := by positivity
  low := by
    simp only [one_div]
    exact (tendsto_atTop_add_const_left _ 1 (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)).inv_tendsto_atTop
  high := by simpa using ((tendsto_exp_neg_atTop_nhds_zero.const_add 1).inv₀ (by norm_num))

/-- The law of the smallest value (Weibull, Gumbel). -/
noncomputable def smallest : Law where
  F z := 1 - exp (-exp z)
  f z := exp z * exp (-exp z)
  deriv z := by
    refine (((Real.hasDerivAt_exp z).neg.exp).const_sub 1).congr_deriv ?_
    simp only [Pi.neg_apply]; ring
  cont := by fun_prop
  pos z := by positivity
  low := by simpa using ((continuous_exp.tendsto _).comp (tendsto_exp_atBot.neg)).const_sub 1
  high := by simpa using (tendsto_exp_neg_atTop_nhds_zero.comp tendsto_exp_atTop).const_sub 1

/-- The law of the largest value (GumbelLEV). -/
noncomputable def largest : Law where
  F z := exp (-exp (-z))
  f z := exp (-z) * exp (-exp (-z))
  deriv z := by
    refine ((((hasDerivAt_neg z).exp).neg).exp).congr_deriv ?_
    simp only [Pi.neg_apply]; ring
  cont := by fun_prop
  pos z := by positivity
  low := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)
  high := by simpa [Function.comp_def] using (continuous_exp.tendsto _).comp (tendsto_exp_neg_atTop_nhds_zero.neg)

/-- The four. -/
inductive Family where
  | normal | logistic | smallest | largest

noncomputable def Family.law : Family → Law
  | .normal => TruncatedDefinitions.normal
  | .logistic => TruncatedDefinitions.logistic
  | .smallest => TruncatedDefinitions.smallest
  | .largest => TruncatedDefinitions.largest

/-! ## What the rows say -/

/-- The start of what is known, if that is after the start of the window (*starts inside*). -/
noncomputable def insideStart (row : LineRow) : EReal := by
  classical exact if row.l < row.starts then row.starts else ⊥

/-- The end of what is known, if that is before the end of the window (*ends inside*). -/
noncomputable def insideEnd (row : LineRow) : EReal := by
  classical exact if row.stops < row.r then row.stops else ⊤

variable {ι : Type*}

/-- `s*`: the latest start inside a window. -/
noncomputable def lastStart (D : ι → LineRow) : EReal := ⨆ i, insideStart (D i)

/-- `e*`: the earliest end inside a window. -/
noncomputable def firstEnd (D : ι → LineRow) : EReal := ⨅ i, insideEnd (D i)

/-- The time `t` explains every row. -/
def Explains (D : ι → LineRow) (t : ℝ) : Prop := lastStart D ≤ t ∧ (t : EReal) ≤ firstEnd D

/-- Some row is a failure at a known time. -/
def SomeKnown (D : ι → LineRow) : Prop := ∃ i y, (D i).seen = .at y

/-- Data as on the page: every row makes sense and says something, and there is one. -/
structure Data (D : ι → LineRow) : Prop where
  legal : ∀ i, (D i).Legal
  speaks : ∀ i, (D i).Says
  nonempty : Nonempty ι

end Surpyval.TruncatedDefinitions
