import SurpyvalProofs.OffsetWindowSettled

/-!
# The best Weibull with an offset in windows: the corner where every unit that failed entered late

**Theorem 11g (c)** of `docs/proofs/offsets_mixtures.rst`: a ceiling on a cell that `s = b = 0` is on, where no exact row and no range with `p > -∞` and `q < ∞` has `l = -∞`.

* The scale is the hazard's own multiplier `κ`, `H = κ e^(b y) / b`. The stretch between two ages is then `κ` times `rateGap b y₁ y₂`, which is `(e^(b y₂) - e^(b y₁)) / b` and, at `b = 0`, its limit `y₂ - y₁`
  (`rateGap_eq`, `rateGap_zero`, `rateGap_tendsto`). `heldRate` is the least that `e^(b y(p; s)) / b` is on the cell, by Theorem 11g (b).
* A `LateCell` is a cell with the ages `V` that are held at `s = 0`. `toLate` is the function of the page, in the form of Theorem 11d, with `κ = x e^(P(ω))`; `lateTerm` is what a row adds to it.
  `Split` is what the page asks of the share `ϑ` and the number `E`.
* **`late_bound`**: the log-likelihood of every law of the cell with `b > 0`, at every scale, is at most that function. **`late_smooth`**: its parts are smooth on the whole cell, `b = 0` included.
  **`late_concave`**: it is concave in the scale; `late_curve` is the curvature, row by row.
* **`settled_late`** and **`settled_late_ceiling`**: so a ceiling of Theorem 11d on it settles the cell, as Theorem 11h (a) asks. `late_can_hold` is an example.
* `late_iff_not_falls`: Theorem 11g (a) is for the other rows, so the corner is always one of the two kinds.
* `scale_names`: `κ = b e^a` is another name for the scale, so what is asked at every scale is the same. `settled_rate_ceiling` is a cell away from `b = 0` with `κ` in the place of `e^a`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-! ## A stretch with the hazard's own multiplier -/

/-- `(1 - e^(-w)) / w`, and `1` at `w = 0`. -/
noncomputable def levelPart (w : ℝ) : ℝ := dslope (fun w => -exp (-w)) 0 w

lemma levelPart_mul (w : ℝ) : w * levelPart w = 1 - exp (-w) := by
  have h := sub_smul_dslope (fun w : ℝ => -exp (-w)) 0 w
  simp only [sub_zero, smul_eq_mul, neg_zero, exp_zero] at h
  rw [levelPart, h]; ring

lemma levelPart_zero : levelPart 0 = 1 := by
  have h : HasDerivAt (fun w : ℝ => -exp (-w)) 1 0 := ((hasDerivAt_neg (0:ℝ)).exp.neg).congr_deriv (by simp)
  rw [levelPart, dslope_same, h.deriv]

lemma levelPart_pos (w : ℝ) : 0 < levelPart w := by
  have h := levelPart_mul w
  rcases lt_trichotomy w 0 with h0 | rfl | h0
  · have : 1 < exp (-w) := one_lt_exp_iff.mpr (by linarith)
    exact pos_of_mul_neg_left (by linarith) h0.le
  · rw [levelPart_zero]; exact one_pos
  · have : exp (-w) < 1 := by rw [exp_lt_one_iff]; linarith
    exact pos_of_mul_pos_right (by linarith : 0 < w * levelPart w) h0.le

lemma levelPart_smooth (w : ℝ) : ContDiffAt ℝ 2 levelPart w := by
  have h : AnalyticAt ℝ (fun w : ℝ => -exp (-w)) w := by fun_prop
  exact (h.dslope 0).contDiffAt

/-- The stretch of the cumulative hazard from `y₁` to `y₂`, but for the hazard's own multiplier: `(e^(b y₂) - e^(b y₁)) / b`, and `y₂ - y₁` at `b = 0`. -/
noncomputable def rateGap (b y₁ y₂ : ℝ) : ℝ := exp (b * y₂) * (y₂ - y₁) * levelPart (b * (y₂ - y₁))

lemma rateGap_mul (b y₁ y₂ : ℝ) : b * rateGap b y₁ y₂ = exp (b * y₂) - exp (b * y₁) := by
  have h := levelPart_mul (b * (y₂ - y₁))
  have e : exp (b * y₂) * exp (-(b * (y₂ - y₁))) = exp (b * y₁) := by rw [← exp_add]; congr 1; ring
  calc b * rateGap b y₁ y₂ = exp (b * y₂) * (b * (y₂ - y₁) * levelPart (b * (y₂ - y₁))) := by rw [rateGap]; ring
    _ = _ := by rw [h, mul_sub, e, mul_one]

theorem rateGap_eq {b : ℝ} (hb : b ≠ 0) (y₁ y₂ : ℝ) : rateGap b y₁ y₂ = (exp (b * y₂) - exp (b * y₁)) / b := by
  rw [← rateGap_mul, mul_div_cancel_left₀ _ hb]

theorem rateGap_zero (y₁ y₂ : ℝ) : rateGap 0 y₁ y₂ = y₂ - y₁ := by simp [rateGap, levelPart_zero]

/-- The value at `b = 0` is the limit. -/
theorem rateGap_tendsto (y₁ y₂ : ℝ) : Tendsto (fun b => (exp (b * y₂) - exp (b * y₁)) / b) (𝓝[≠] 0) (𝓝 (y₂ - y₁)) := by
  have h : ContinuousAt (fun b => rateGap b y₁ y₂) 0 := by
    have h1 : ContinuousAt (fun b : ℝ => levelPart (b * (y₂ - y₁))) 0 :=
      ContinuousAt.comp (f := fun b : ℝ => b * (y₂ - y₁)) (levelPart_smooth _).continuousAt (by fun_prop)
    have h2 : ContinuousAt (fun b : ℝ => exp (b * y₂) * (y₂ - y₁)) 0 := by fun_prop
    exact h2.mul h1
  have h2 := h.tendsto.mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
  rw [rateGap_zero] at h2
  refine h2.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb using rateGap_eq hb _ _

lemma rateGap_pos (b : ℝ) {y₁ y₂ : ℝ} (h : y₁ < y₂) : 0 < rateGap b y₁ y₂ := mul_pos (mul_pos (exp_pos _) (sub_pos.mpr h)) (levelPart_pos _)

/-- A longer stretch has more hazard. -/
lemma rateGap_mono {b y₁ y₂ z₁ z₂ : ℝ} (hb : 0 ≤ b) (h1 : z₁ ≤ y₁) (h2 : y₂ ≤ z₂) : rateGap b y₁ y₂ ≤ rateGap b z₁ z₂ := by
  rcases hb.eq_or_lt with rfl | hb
  · rw [rateGap_zero, rateGap_zero]; linarith
  · rw [rateGap_eq hb.ne', rateGap_eq hb.ne']
    have := exp_le_exp.mpr (mul_le_mul_of_nonneg_left h1 hb.le)
    have := exp_le_exp.mpr (mul_le_mul_of_nonneg_left h2 hb.le)
    gcongr

/-- A stretch has at least its length times the hazard where it begins. -/
lemma rateGap_ge {b : ℝ} (hb : 0 ≤ b) (y₁ y₂ : ℝ) : exp (b * y₁) * (y₂ - y₁) ≤ rateGap b y₁ y₂ := by
  rcases hb.eq_or_lt with rfl | hb
  · rw [rateGap_zero, zero_mul, exp_zero, one_mul]
  · rw [rateGap_eq hb.ne', le_div_iff₀ hb]
    have h1 := mul_le_mul_of_nonneg_left (add_one_le_exp (b * (y₂ - y₁))) (exp_pos (b * y₁)).le
    rw [← exp_add, show b * y₁ + b * (y₂ - y₁) = b * y₂ by ring] at h1
    linarith

/-- It is smooth in `b` and the two ages, `b = 0` included. -/
lemma Smooth.rateGap {Ω : Set (ℝ × ℝ)} (hΩ : Convex ℝ Ω) {b f g : ℝ × ℝ → ℝ} (hb : Smooth Ω b) (hf : Smooth Ω f) (hg : Smooth Ω g) : Smooth Ω fun ω => rateGap (b ω) (f ω) (g ω) :=
  (((hb.mul hg).exp hΩ).mul (hg.sub hf)).mul ((hb.mul (hg.sub hf)).comp hΩ fun _ _ => levelPart_smooth _)

/-! ## The cell, and the function -/

/-- A cell that `s = 0` is on, with its greatest `s`, `s₂`, and a number `b₀` that `b` is not above on it. -/
structure LateCell extends WindowCell where
  /-- the greatest `s` -/
  s₂ : ℝ
  /-- at least every `b` of the cell -/
  b₀ : ℝ

/-- What a part of a row is for: a stretch between two ages, or what a unit watched from the start lived through up to `p`. -/
inductive LatePart where
  /-- there is none -/
  | none
  /-- the stretch from the first to the second -/
  | gap (v w : AgeValue)
  /-- the hazard up to `p` -/
  | held (p : ℝ)

/-- Found failed by `q`, watched from the start, in a window without an end. -/
def WindowRow.FoundFromStart (row : WindowRow) (q : ℝ) : Prop := row.l = ⊥ ∧ row.seen = .range ⊥ q ∧ row.r = ⊤

/-- Still running at `p`, watched from the start, in a window without an end. -/
def WindowRow.RunsFromStart (row : WindowRow) (p : ℝ) : Prop := row.l = ⊥ ∧ row.seen = .range p ⊤ ∧ row.r = ⊤

/-- **The rows of Theorem 11g (c)**: no exact row, and no range with `p > -∞` and `q < ∞`, has `l = -∞`. -/
def WindowRow.Late (row : WindowRow) : Prop := (∀ x, row.seen = .exact x → row.l ≠ ⊥) ∧ ∀ p q, row.seen = .range p q → row.l = ⊥ → p = ⊥ ∨ q = ⊤

/-- These are the rows for which Theorem 11g (a) does not take the log-likelihood to minus infinity: each row is of the one kind or the other. -/
theorem late_iff_not_falls (row : WindowRow) : row.Late ↔ ¬row.Falls := by
  constructor
  · rintro ⟨h1, h2⟩ ⟨hl, ⟨x, e⟩ | ⟨p, q, e⟩⟩
    · exact h1 x e hl
    · exact (h2 p q e hl).elim WithBot.coe_ne_bot WithTop.coe_ne_top
  · refine fun h => ⟨fun x e hl => h ⟨hl, .inl ⟨x, e⟩⟩, fun p q e hl => ?_⟩
    by_contra hpq
    obtain ⟨hp, hq⟩ := not_or.mp hpq
    lift p to ℝ using hp
    lift q to ℝ using hq
    exact h ⟨hl, .inr ⟨p, q, e⟩⟩

/-- `n₁ log (n₁ / (n₁ + n₃)) + n₃ log (n₃ / (n₁ + n₃))`. -/
noncomputable def splitMost (n₁ n₃ : ℝ) : ℝ := n₁ * log (n₁ / (n₁ + n₃)) + n₃ * log (n₃ / (n₁ + n₃))

namespace LateCell

variable (c : LateCell)

/-- What the page has of the cell: `0 ≤ s ≤ s₂`, with `s₂` on it, and `s ≤ b ≤ b₀`, `b` a smooth function of the point. Ages are held at `s₁ = 0`. -/
structure Good : Prop where
  unit : 0 < c.u
  convex : Convex ℝ c.Ω
  smooth : ContDiff ℝ 2 c.b
  first : c.s₁ = 0
  later : ∀ ω ∈ c.Ω, 0 ≤ ω.1
  upto : ∀ ω ∈ c.Ω, ω.1 ≤ c.s₂
  last : ∃ ω ∈ c.Ω, ω.1 = c.s₂
  shape : ∀ ω ∈ c.Ω, ω.1 ≤ c.b ω
  most : ∀ ω ∈ c.Ω, c.b ω ≤ c.b₀
  pos : 0 < c.b₀

/-- `y` of an age, held at `s₁ = 0` or not. -/
noncomputable def y (ω : ℝ × ℝ) : AgeValue → ℝ
  | .zero => 0
  | .hat t => farAge c.s₁ (c.age t)
  | .own t => farAge ω.1 (c.age t)

/-- `ŷ(t) < y(t')` all over the cell. -/
def Above (t t' : ℝ) : Prop := ∀ ω ∈ c.Ω, c.y ω (.hat t) < c.y ω (.own t')

/-- The ranges that are left out: those with `p = -∞` or `p ∈ V`, or with `l ∈ V` and not `L̂ < P` all over the cell. -/
def Drops (l p : WithBot ℝ) : Prop := p = ⊥ ∨ ∃ t : ℝ, p = t ∧ (t ∈ c.V ∨ ∃ t' ∈ c.V, l = (t' : ℝ) ∧ ¬c.Above t' t)

/-- The exact rows of which `-(H(x) - L)` is left out. -/
def Leaves (l : WithBot ℝ) (x : ℝ) : Prop := x ∈ c.V ∨ ∃ t' ∈ c.V, l = (t' : ℝ) ∧ ¬c.Above t' x

open Classical in
/-- The stretches of a row that is in the function, held or not. -/
noncomputable def stretch (row : WindowRow) (k : ScaleKind) : LatePart :=
  match row.l, row.seen, k, row.r with
  | (l : ℝ), .exact x, .alive, _ => if c.Leaves row.l x then .none else .gap (c.ending l) (.own x)
  | (l : ℝ), .exact _, .window, (r : ℝ) => .gap (c.ending l) (.own r)
  | (l : ℝ), .range (p : ℝ) _, .alive, _ => if c.Drops l p ∨ p = l then .none else .gap (c.ending l) (.own p)
  | (l : ℝ), .range (p : ℝ) (q : ℝ), .found, _ => if c.Drops l p then .none else .gap (.own p) (c.ending q)
  | (l : ℝ), .range (p : ℝ) _, .window, (r : ℝ) => if c.Drops l p then .none else .gap (c.ending l) (.own r)
  | ⊥, .range (p : ℝ) _, .alive, _ => if p ∈ c.V then .none else .held p
  | _, _, _, _ => .none

/-- The least that `e^(b y(p; s)) / b` is on the cell, by Theorem 11g (b): `e^(-b₀ max (-y(p; s₂), 0)) / b₀`. -/
noncomputable def heldRate (p : ℝ) : ℝ := exp (-(c.b₀ * max (-farAge c.s₂ (c.age p)) 0)) / c.b₀

open Classical in
/-- The log density of an exact row without `log κ`: `c y(x; s)`, with `y(x; 0)` where `x ∈ V`. -/
noncomputable def dens (x : ℝ) (ω : ℝ × ℝ) : ℝ := (c.b ω - ω.1) * farAge (if x ∈ c.V then c.s₁ else ω.1) (c.age x)

/-- What a part of a row adds, for the multiplier `κ`. What is held has the share `ϑ` of its weight. -/
noncomputable def partVal (th : ℝ) (row : WindowRow) (k : ScaleKind) (ω : ℝ × ℝ) (κ : ℝ) : ℝ :=
  match c.stretch row k with
  | .none => 0
  | .gap v w => k.val (κ * rateGap (c.b ω) (c.y ω v) (c.y ω w))
  | .held p => th * k.val (κ * c.heldRate p)

/-- **What a row adds to the function of the page**, its weight apart: for an exact row `log κ + c y(x)`, and the parts of its stretches. -/
noncomputable def lateTerm (th : ℝ) (row : WindowRow) (ω : ℝ × ℝ) (κ : ℝ) : ℝ :=
  (match row.seen with | .exact x => log κ + c.dens x ω | .range _ _ => 0) + ∑ k, c.partVal th row k ω κ

/-- **The function of Theorem 11g (c), in the form of Theorem 11d**, for `κ = x e^(P(ω))`. -/
noncomputable def toLate {ι : Type*} [Fintype ι] (P : ℝ × ℝ → ℝ) (th E : ℝ) (rows : ι → WindowRow) : CellSum (ι × ScaleKind) where
  N := exactCount rows
  φ ω := E + ∑ i, match (rows i).seen with | .exact x => (rows i).n * (P ω + c.dens x ω) | .range _ _ => 0
  kind j := j.2
  n j := match c.stretch (rows j.1) j.2 with
    | .none => 0
    | .gap _ _ => (rows j.1).n
    | .held _ => th * (rows j.1).n
  ζ j ω := match c.stretch (rows j.1) j.2 with
    | .none => 0
    | .gap v w => P ω + log (rateGap (c.b ω) (c.y ω v) (c.y ω w))
    | .held p => P ω + log (c.heldRate p)

/-- **The proviso**, as in Theorem 11e (b): a row with `r < ∞` that is not left out has `r ∉ V`; `L̂ < R` all over the cell if `l ∈ V` and it is exact; and `Q̂ ≤ R` all over it if `q ∈ V` and `q < r`. -/
def Fits (row : WindowRow) : Prop :=
  (∀ p q, row.seen = .range p q → ¬c.Drops row.l p) → ∀ t : ℝ, row.r = t → t ∉ c.V ∧
    (∀ x, row.seen = .exact x → ∀ t' ∈ c.V, row.l = (t' : ℝ) → c.Above t' t) ∧
    ∀ p, ∀ t' ∈ c.V, row.seen = .range p (t' : ℝ) → t' < t → ∀ ω ∈ c.Ω, c.y ω (.hat t') ≤ c.y ω (.own t)

/-- Every age of the row that the offset reaches on the cell is in `V`. -/
def Clear (row : WindowRow) : Prop := ∀ t : ℝ, row.l = t ∨ row.known = t ∨ row.r = t ∨ (∃ q, row.seen = .range t q) → c.Reached t → t ∈ c.V

open Classical in
/-- **The share `ϑ` and the number `E`**: `ϑ = 1` and `E = 0`; or `0 ≤ ϑ < 1`, and `E = n₁ log (n₁ / (n₁ + n₃)) + n₃ log (n₃ / (n₁ + n₃))` with `n₃ = (1 - ϑ) n₂ e^(-2 b₀ ȳ)`, where `n₁` is the count of
the ranges `(-∞, -∞, q, ∞)`, none with `q ∈ V`, `n₂` that of the units `(-∞, p, ∞, ∞)` with `p ∉ V`, and `|y| ≤ ȳ` at these `q` and `p` all over the cell. -/
def Split {ι : Type*} [Fintype ι] (rows : ι → WindowRow) (th E : ℝ) : Prop :=
  (th = 1 ∧ E = 0) ∨ (0 ≤ th ∧ th < 1 ∧ ∃ ybar,
    (∀ i q, (rows i).FoundFromStart q → q ∉ c.V ∧ ∀ ω ∈ c.Ω, |c.y ω (.own q)| ≤ ybar) ∧ (∀ i p, (rows i).RunsFromStart p → p ∉ c.V → ∀ ω ∈ c.Ω, |c.y ω (.own p)| ≤ ybar) ∧
    E = splitMost (∑ i, if ∃ q, (rows i).FoundFromStart q then (rows i).n else 0)
      ((1 - th) * (∑ i, if ∃ p, (rows i).RunsFromStart p ∧ p ∉ c.V then (rows i).n else 0) * exp (-(2 * c.b₀ * ybar))))

/-! ## The stretches are above `0`, and smooth -/

variable {c}

/-- `E` is never above `0`. -/
lemma split_le_zero {ι : Type*} [Fintype ι] {rows : ι → WindowRow} {th E : ℝ} (hr : ∀ i, (rows i).Legal) (hS : c.Split rows th E) : E ≤ 0 := by
  rcases hS with ⟨-, rfl⟩ | ⟨-, h1, ybar, -, -, rfl⟩
  · exact le_rfl
  · have part : ∀ n n' : ℝ, 0 ≤ n → 0 ≤ n' → n * log (n / (n + n')) ≤ 0 := fun n n' h h' =>
      mul_nonpos_of_nonneg_of_nonpos h (log_nonpos (div_nonneg h (add_nonneg h h')) (div_le_one_of_le₀ (by linarith) (add_nonneg h h')))
    have sum : ∀ p : ι → Prop, ∀ _ : ∀ i, Decidable (p i), 0 ≤ ∑ i, if p i then (rows i).n else 0 := fun p _ => Finset.sum_nonneg fun i _ => by split_ifs <;> first | exact (hr i).1.le | exact le_rfl
    have n1 := sum _ fun i => Classical.propDecidable (∃ q, (rows i).FoundFromStart q)
    have n2 := mul_nonneg (mul_nonneg (by linarith : 0 ≤ 1 - th) (sum _ fun i => Classical.propDecidable (∃ p, (rows i).RunsFromStart p ∧ p ∉ c.V))) (exp_pos (-(2 * c.b₀ * ybar))).le
    have h2 := part _ _ n1 n2
    have h3 := part _ _ n2 n1
    rw [add_comm] at h3
    exact add_nonpos h2 h3

lemma Good.start (hg : c.Good) : 0 ≤ c.s₁ := hg.first.ge

/-- What is held is the age itself: `y(t; 0) = d_t`. -/
lemma y_hat (hg : c.Good) (ω : ℝ × ℝ) (t : ℝ) : c.y ω (.hat t) = c.age t := by rw [y, hg.first]; simp [farAge]

lemma Good.b_nonneg (hg : c.Good) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) : 0 ≤ c.b ω := (hg.later ω hω).trans (hg.shape ω hω)

lemma age_mono (hg : c.Good) {t t' : ℝ} (h : t < t') : c.age t < c.age t' := (div_lt_div_iff_of_pos_right hg.unit).mpr (by linarith)

lemma ahead_mono (hg : c.Good) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {t t' : ℝ} (h : t ≤ t') (ht : 0 < 1 + ω.1 * c.age t) : 0 < 1 + ω.1 * c.age t' := by
  have h1 : c.age t ≤ c.age t' := (div_le_div_iff_of_pos_right hg.unit).mpr (by linarith)
  have := mul_le_mul_of_nonneg_left h1 (hg.later ω hω); linarith

lemma not_reached {t : ℝ} (h : ¬c.Reached t) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) : 0 < 1 + ω.1 * c.age t := by
  by_contra h1; exact h ⟨ω, hω, not_lt.mp h1⟩

lemma y_lt (hg : c.Good) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {t t' : ℝ} (h : t < t') (ht : 0 < 1 + ω.1 * c.age t) : c.y ω (.own t) < c.y ω (.own t') := farAge_lt (hg.later ω hω) ht (age_mono hg h)

lemma y_le (hg : c.Good) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {t t' : ℝ} (h : t ≤ t') (ht : 0 < 1 + ω.1 * c.age t) : c.y ω (.own t) ≤ c.y ω (.own t') := by
  rcases h.eq_or_lt with rfl | h
  exacts [le_rfl, (y_lt hg hω h ht).le]

lemma y_le_hat (hg : c.Good) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {t : ℝ} (ht : 0 < 1 + ω.1 * c.age t) : c.y ω (.own t) ≤ c.y ω (.hat t) := by
  refine age_anti ?_ ht ?_ <;> rw [hg.first]
  · simp
  · exact hg.later ω hω

/-- The age of a start that is held, or is not reached, is before one that it is before. -/
lemma ending_lt (hg : c.Good) {l t : ℝ} (hlt : l < t) (hl : c.Reached l → l ∈ c.V) (hhat : l ∈ c.V → c.Above l t) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) : c.y ω (c.ending l) < c.y ω (.own t) := by
  rw [WindowCell.ending]
  split_ifs with h
  · exact hhat h ω hω
  · exact y_lt hg hω hlt (not_reached (fun h1 => h (hl h1)) hω)

lemma smooth_y_own (hg : c.Good) {t : ℝ} (h : ¬c.Reached t) : Smooth c.Ω fun ω => c.y ω (.own t) := Smooth.age hg.convex fun _ hω => not_reached h hω

lemma smooth_y_ending (hg : c.Good) {t : ℝ} (h : c.Reached t → t ∈ c.V) : Smooth c.Ω fun ω => c.y ω (c.ending t) := by
  rw [WindowCell.ending]
  split_ifs with h1
  · exact Smooth.const _
  · exact smooth_y_own hg fun h2 => h1 (h h2)

lemma not_drops {l p : ℝ} (h : ¬c.Drops (l : WithBot ℝ) p) : p ∉ c.V ∧ (l ∈ c.V → c.Above l p) := by
  refine ⟨fun h1 => h (.inr ⟨p, rfl, .inl h1⟩), fun h1 => ?_⟩
  by_contra h2
  exact h (.inr ⟨p, rfl, .inr ⟨l, h1, rfl, h2⟩⟩)

lemma not_leaves {l : WithBot ℝ} {x : ℝ} (h : ¬c.Leaves l x) : x ∉ c.V ∧ ∀ t ∈ c.V, l = (t : ℝ) → c.Above t x := by
  refine ⟨fun h1 => h (.inl h1), fun t h1 h2 => ?_⟩
  by_contra h3
  exact h (.inr ⟨t, h1, h2, h3⟩)

/-- **The stretches of the function go up, all over the cell, and their ages are smooth.** -/
lemma gap_ok (hg : c.Good) {row : WindowRow} (hr : row.Legal) (hf : c.Fits row) (hC : c.Clear row) {k : ScaleKind} {v w : AgeValue} (hv : c.stretch row k = .gap v w) :
    (∀ ω ∈ c.Ω, c.y ω v < c.y ω w) ∧ (Smooth c.Ω fun ω => c.y ω v) ∧ Smooth c.Ω fun ω => c.y ω w := by
  classical
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  cases l with
  | bot =>
    cases seen with
    | exact x => cases k <;> simp [stretch] at hv
    | range p q =>
      cases p <;> cases k <;> simp [stretch] at hv
      split_ifs at hv
  | coe l =>
    have hl : c.Reached l → l ∈ c.V := hC l (.inl rfl)
    have sl := smooth_y_ending hg hl
    cases seen with
    | exact x =>
      obtain ⟨hlx, hxr⟩ := hr
      have hlx' : l < x := WithBot.coe_lt_coe.mp hlx
      change (x : WithTop ℝ) ≤ r at hxr
      have hx : c.Reached x → x ∈ c.V := hC x (.inr (.inl rfl))
      cases k with
      | alive =>
        simp only [stretch] at hv
        split_ifs at hv with h
        cases hv
        obtain ⟨n1, n2⟩ := not_leaves h
        exact ⟨fun ω hω => ending_lt hg hlx' hl (fun h => n2 l h rfl) hω, sl, smooth_y_own hg fun h => n1 (hx h)⟩
      | found => simp [stretch] at hv
      | window =>
        cases r with
        | top => simp [stretch] at hv
        | coe t =>
          have hxt : x ≤ t := WithTop.coe_le_coe.mp hxr
          simp only [stretch] at hv
          cases hv
          obtain ⟨n1, n2, -⟩ := hf (fun p q h => by cases h) t rfl
          exact ⟨fun ω hω => ending_lt hg (hlx'.trans_le hxt) hl (fun h => n2 x rfl l h rfl) hω, sl, smooth_y_own hg fun h => n1 (hC t (.inr (.inr (.inl rfl))) h)⟩
    | range p q =>
      obtain ⟨hlp, hpq, hqr⟩ := hr
      change q ≤ r at hqr
      cases p with
      | bot => cases k <;> simp [stretch] at hv
      | coe p =>
        have hlp' : l ≤ p := WithBot.coe_le_coe.mp hlp
        have hp : c.Reached p → p ∈ c.V := hC p (.inr (.inr (.inr ⟨q, rfl⟩)))
        cases k with
        | alive =>
          simp only [stretch] at hv
          split_ifs at hv with h
          cases hv
          rw [not_or] at h
          obtain ⟨n1, n2⟩ := not_drops h.1
          exact ⟨fun ω hω => ending_lt hg (lt_of_le_of_ne hlp' fun h' => h.2 (by rw [h'])) hl n2 hω, sl, smooth_y_own hg fun h => n1 (hp h)⟩
        | found =>
          cases q with
          | top => simp [stretch] at hv
          | coe q =>
            simp only [stretch] at hv
            split_ifs at hv with h
            cases hv
            obtain ⟨n1, -⟩ := not_drops h
            have hlt : p < q := hpq p q rfl rfl
            have hp' : ¬c.Reached p := fun h => n1 (hp h)
            refine ⟨fun ω hω => ?_, smooth_y_own hg hp', smooth_y_ending hg (hC q (.inr (.inl rfl)))⟩
            have h1 := y_lt hg hω hlt (not_reached hp' hω)
            rw [WindowCell.ending]
            split_ifs
            · exact h1.trans_le (y_le_hat hg hω (ahead_mono hg hω hlt.le (not_reached hp' hω)))
            · exact h1
        | window =>
          cases r with
          | top => simp [stretch] at hv
          | coe r =>
            simp only [stretch] at hv
            split_ifs at hv with h
            cases hv
            cases q with
            | top => simp at hqr
            | coe q =>
              obtain ⟨n1, n2⟩ := not_drops h
              have hp' : ¬c.Reached p := fun h => n1 (hp h)
              obtain ⟨n3, -, -⟩ := hf (fun p' q' h' => by cases h'; exact h) r rfl
              have hpr : p < r := (hpq p q rfl rfl).trans_le (WithTop.coe_le_coe.mp hqr)
              refine ⟨fun ω hω => ?_, sl, smooth_y_own hg fun h => n3 (hC r (.inr (.inr (.inl rfl))) h)⟩
              refine lt_of_le_of_lt ?_ (y_lt hg hω hpr (not_reached hp' hω))
              rcases hlp'.eq_or_lt with rfl | hlp'
              · rw [WindowCell.ending, ite_eq_right n1]
              · exact (ending_lt hg hlp' hl n2 hω).le

lemma heldRate_pos (hg : c.Good) (p : ℝ) : 0 < c.heldRate p := div_pos (exp_pos _) hg.pos

variable {ι : Type*} [Fintype ι] {rows : ι → WindowRow}

/-- **Theorem 11g (c): the function is smooth on the whole cell**, `b = 0` included: the part without a scale, and the log of each stretch. `P` is any plane. -/
theorem late_smooth (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) (th E : ℝ) :
    Smooth c.Ω (c.toLate P th E rows).φ ∧ ∀ j, Smooth c.Ω ((c.toLate P th E rows).ζ j) := by
  classical
  constructor
  · refine (Smooth.const E).add (Smooth.sum (Ω := c.Ω) Finset.univ fun i _ => ?_)
    have hCi := hC i
    cases h : (rows i).seen with
    | range p q => exact Smooth.const 0
    | exact x =>
      have hx : c.Reached x → x ∈ c.V := hCi x (.inr (.inl (by rw [WindowRow.known, h])))
      refine (Smooth.const _).mul ((Smooth.of_contDiff hP).add (((Smooth.of_contDiff hg.smooth).sub Smooth.fst).mul ?_))
      by_cases hV : x ∈ c.V
      · simp only [hV, ite_true]; exact Smooth.const _
      · simp only [hV, ite_false]; exact smooth_y_own hg fun h => hV (hx h)
  · rintro ⟨i, k⟩
    simp only [toLate]
    cases h : c.stretch (rows i) k with
    | none => exact Smooth.const 0
    | held p => exact (Smooth.of_contDiff hP).add (Smooth.const _)
    | gap v w =>
      obtain ⟨h1, h2, h3⟩ := gap_ok hg (hr i) (hf i) (hC i) h
      exact (Smooth.of_contDiff hP).add ((Smooth.rateGap hg.convex (Smooth.of_contDiff hg.smooth) h2 h3).log hg.convex fun ω hω => rateGap_pos _ (h1 ω hω))

/-- The function is the sum of what the rows add and of `E`, at `κ = x e^(P(ω))`. -/
theorem late_is_sum (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) (P : ℝ × ℝ → ℝ) (th E : ℝ) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {x : ℝ} (hx : 0 < x) :
    (c.toLate P th E rows).f ω x = E + ∑ i, (rows i).n * c.lateTerm th (rows i) ω (x * exp (P ω)) := by
  have h1 : ∀ i, (rows i).n * c.lateTerm th (rows i) ω (x * exp (P ω)) = (rows i).exactWeight * log x +
      (match (rows i).seen with | .exact x => (rows i).n * (P ω + c.dens x ω) | .range _ _ => 0) + ∑ k, (rows i).n * c.partVal th (rows i) k ω (x * exp (P ω)) := fun i => by
    rw [lateTerm, mul_add, Finset.mul_sum]
    congr 1
    unfold WindowRow.exactWeight
    cases (rows i).seen with
    | exact x => simp only []; rw [log_mul hx.ne' (exp_pos _).ne', log_exp]; ring
    | range p q => simp
  simp only [h1, Finset.sum_add_distrib]
  unfold CellSum.f toLate exactCount
  simp only [Fintype.sum_prod_type, Finset.sum_mul]
  have h2 : ∀ i k, (match c.stretch (rows i) k with | .none => 0 | .gap _ _ => (rows i).n | .held _ => th * (rows i).n) *
      k.val (x * exp (match c.stretch (rows i) k with | .none => 0 | .gap v w => P ω + log (rateGap (c.b ω) (c.y ω v) (c.y ω w)) | .held p => P ω + log (c.heldRate p))) =
      (rows i).n * c.partVal th (rows i) k ω (x * exp (P ω)) := fun i k => by
    unfold partVal
    cases h : c.stretch (rows i) k with
    | none => simp
    | held p => simp only [exp_add, exp_log (heldRate_pos hg p), mul_assoc]; ring
    | gap v w => simp only [exp_add, exp_log (rateGap_pos _ ((gap_ok hg (hr i) (hf i) (hC i) h).1 ω hω)), mul_assoc]
  simp only [h2]
  ring

/-! ## It is concave in the scale -/

/-- **The curvature of a row in the scale**, at the multiplier `κ`: as in *How it is used*, with the stretches of this function. What is held, and a row that is left out, adds `0`. -/
noncomputable def lateCurve (c : LateCell) (row : WindowRow) (ω : ℝ × ℝ) (κ : ℝ) : ℝ :=
  (match row.seen with | .exact _ => 1 | .range _ _ => 0) +
    (match c.stretch row .found with | .gap v w => 1 - chiOf (κ * rateGap (c.b ω) (c.y ω v) (c.y ω w)) | _ => 0) -
    match c.stretch row .window with | .gap v w => 1 - chiOf (κ * rateGap (c.b ω) (c.y ω v) (c.y ω w)) | _ => 0

/-- It is not below `0`: a range that is in the function is a part of its window. -/
lemma lateCurve_nonneg (hg : c.Good) {row : WindowRow} (hr : row.Legal) (hf : c.Fits row) (hC : c.Clear row) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {κ : ℝ} (hκ : 0 < κ) : 0 ≤ c.lateCurve row ω κ := by
  classical
  have ok : ∀ k v w, c.stretch row k = .gap v w → c.y ω v < c.y ω w := fun k v w h => (gap_ok hg hr hf hC h).1 ω hω
  obtain ⟨l, seen, r, n⟩ := row
  have hr2 := hr.2
  cases l with
  | bot =>
    cases seen with
    | exact x => simp [lateCurve, stretch]
    | range p q => cases p <;> simp [lateCurve, stretch]
  | coe l =>
    cases seen with
    | exact x =>
      cases r with
      | top => simp [lateCurve, stretch]
      | coe t =>
        have h := chiOf_nonneg (mul_pos hκ (rateGap_pos (c.b ω) (ok .window _ _ rfl)))
        simp only [lateCurve, stretch]
        linarith
    | range p q =>
      obtain ⟨hlp, hpq, hqr⟩ := hr2
      change q ≤ r at hqr
      cases p with
      | bot => simp [lateCurve, stretch]
      | coe p =>
        have hlp' : l ≤ p := WithBot.coe_le_coe.mp hlp
        cases q with
        | top =>
          obtain rfl : r = ⊤ := top_le_iff.mp hqr
          simp [lateCurve, stretch]
        | coe q =>
          by_cases h : c.Drops (l : WithBot ℝ) p
          · cases r <;> simp [lateCurve, stretch, h]
          · have e1 : c.stretch ⟨l, .range p q, r, n⟩ .found = .gap (.own p) (c.ending q) := by simp [stretch, h]
            have o1 := ok _ _ _ e1
            cases r with
            | top => simp only [lateCurve, e1]; simp only [stretch]; linarith [chiOf_le_one (κ * rateGap (c.b ω) (c.y ω (.own p)) (c.y ω (c.ending q)))]
            | coe r =>
              have e2 : c.stretch ⟨l, .range p q, r, n⟩ .window = .gap (c.ending l) (.own r) := by simp [stretch, h]
              simp only [lateCurve, e1, e2]
              have hqr' : q ≤ r := WithTop.coe_le_coe.mp hqr
              obtain ⟨n1, n2⟩ := not_drops h
              have hp' : ¬c.Reached p := fun h => n1 (hC p (.inr (.inr (.inr ⟨q, rfl⟩))) h)
              have hpq' : p < q := hpq p q rfl rfl
              obtain ⟨n3, -, n4⟩ := hf (fun p' q' h' => by cases h'; exact h) r rfl
              -- `L ≤ P`
              have h1 : c.y ω (c.ending l) ≤ c.y ω (.own p) := by
                rcases hlp'.eq_or_lt with rfl | hlp'
                · rw [WindowCell.ending, ite_eq_right n1]
                · exact (ending_lt hg hlp' (hC l (.inl rfl)) n2 hω).le
              -- `Q ≤ R`
              have h2 : c.y ω (c.ending q) ≤ c.y ω (.own r) := by
                rw [WindowCell.ending]
                split_ifs with hV
                · rcases hqr'.eq_or_lt with rfl | hqr'
                  · exact absurd hV n3
                  · exact n4 p q hV rfl hqr' ω hω
                · exact y_le hg hω hqr' (ahead_mono hg hω hpq'.le (not_reached hp' hω))
              have h3 := chiOf_mono (mul_pos hκ (rateGap_pos (c.b ω) o1)) (mul_le_mul_of_nonneg_left (rateGap_mono (hg.b_nonneg hω) h1 h2) hκ.le)
              linarith

/-- **The curvature in the scale, row by row**: minus the second derivative of the function in `x` is the sum of these. -/
theorem late_curve (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) (P : ℝ × ℝ → ℝ) (th E : ℝ) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {x : ℝ} (hx : 0 < x) :
    -deriv (deriv ((c.toLate P th E rows).f ω)) x = ∑ i, (rows i).n * c.lateCurve (rows i) ω (x * exp (P ω)) / x ^ 2 ∧
      ∀ i, 0 ≤ (rows i).n * c.lateCurve (rows i) ω (x * exp (P ω)) / x ^ 2 := by
  classical
  have hw : 0 < x * exp (P ω) := mul_pos hx (exp_pos _)
  refine ⟨?_, fun i => div_nonneg (mul_nonneg (hr i).1.le (lateCurve_nonneg hg (hr i) (hf i) (hC i) hω hw)) (sq_nonneg x)⟩
  rw [CellSum.deriv_scale2 ω hx, ← Finset.sum_div, ← neg_div]
  congr 1
  have part : ∀ i k, (c.toLate P th E rows).n (i, k) * (((c.toLate P th E rows).kind (i, k)).slope (x * exp ((c.toLate P th E rows).ζ (i, k) ω)) -
      ((c.toLate P th E rows).kind (i, k)).bend (x * exp ((c.toLate P th E rows).ζ (i, k) ω))) =
      match c.stretch (rows i) k with
      | .gap v w => (rows i).n * (k.slope (x * exp (P ω) * rateGap (c.b ω) (c.y ω v) (c.y ω w)) - k.bend (x * exp (P ω) * rateGap (c.b ω) (c.y ω v) (c.y ω w)))
      | .held p => th * (rows i).n * (k.slope (x * exp (P ω) * c.heldRate p) - k.bend (x * exp (P ω) * c.heldRate p))
      | .none => 0 := fun i k => by
    simp only [toLate]
    cases h : c.stretch (rows i) k with
    | none => simp
    | held p => simp only [exp_add, exp_log (heldRate_pos hg p), mul_assoc]
    | gap v w => simp only [exp_add, exp_log (rateGap_pos _ ((gap_ok hg (hr i) (hf i) (hC i) h).1 ω hω)), mul_assoc]
  have chi : ∀ z, 0 < z → etaOf z - restOf z = 1 - chiOf z := fun z hz => by rw [restOf, ← etaOf_chiOf hz]; ring
  have nofound : ∀ i k p, c.stretch (rows i) k = .held p → k = .alive := fun i k p h => by
    unfold stretch at h
    split at h <;> first | rfl | (split_ifs at h) | cases h
  have row : ∀ i, (rows i).exactWeight + ∑ k, (c.toLate P th E rows).n (i, k) * (((c.toLate P th E rows).kind (i, k)).slope (x * exp ((c.toLate P th E rows).ζ (i, k) ω)) -
      ((c.toLate P th E rows).kind (i, k)).bend (x * exp ((c.toLate P th E rows).ζ (i, k) ω))) = (rows i).n * c.lateCurve (rows i) ω (x * exp (P ω)) := fun i => by
    rw [WindowCell.sum_kinds, part, part, part]
    have e1 : (match c.stretch (rows i) .alive with
      | .gap v w => (rows i).n * (ScaleKind.alive.slope (x * exp (P ω) * rateGap (c.b ω) (c.y ω v) (c.y ω w)) - ScaleKind.alive.bend (x * exp (P ω) * rateGap (c.b ω) (c.y ω v) (c.y ω w)))
      | .held p => th * (rows i).n * (ScaleKind.alive.slope (x * exp (P ω) * c.heldRate p) - ScaleKind.alive.bend (x * exp (P ω) * c.heldRate p))
      | .none => 0) = 0 := by cases c.stretch (rows i) .alive <;> simp [ScaleKind.slope, ScaleKind.bend]
    rw [e1]
    have e0 : (rows i).exactWeight = (rows i).n * (match (rows i).seen with | .exact _ => 1 | .range _ _ => 0) := by unfold WindowRow.exactWeight; cases (rows i).seen <;> simp
    rw [e0]
    unfold lateCurve
    have pos : ∀ k v w, c.stretch (rows i) k = .gap v w → 0 < x * exp (P ω) * rateGap (c.b ω) (c.y ω v) (c.y ω w) := fun k v w h =>
      mul_pos hw (rateGap_pos _ ((gap_ok hg (hr i) (hf i) (hC i) h).1 ω hω))
    cases h1 : c.stretch (rows i) .found with
    | held p => exact absurd (nofound i _ p h1) (by decide)
    | none =>
      cases h2 : c.stretch (rows i) .window with
      | held p => exact absurd (nofound i _ p h2) (by decide)
      | none => simp only []; ring
      | gap v w => simp only [ScaleKind.slope, ScaleKind.bend, ← chi _ (pos _ _ _ h2)]; ring
    | gap v' w' =>
      cases h2 : c.stretch (rows i) .window with
      | held p => exact absurd (nofound i _ p h2) (by decide)
      | none => simp only [ScaleKind.slope, ScaleKind.bend, ← chi _ (pos _ _ _ h1)]; ring
      | gap v w => simp only [ScaleKind.slope, ScaleKind.bend, ← chi _ (pos _ _ _ h2), ← chi _ (pos _ _ _ h1)]; ring
  simp only [← row, Finset.sum_add_distrib]
  have e3 : (c.toLate P th E rows).N = ∑ i, (rows i).exactWeight := rfl
  rw [← e3, ← Fintype.sum_prod_type (f := fun j : ι × ScaleKind => (c.toLate P th E rows).n j * (((c.toLate P th E rows).kind j).slope (x * exp ((c.toLate P th E rows).ζ j ω)) -
      ((c.toLate P th E rows).kind j).bend (x * exp ((c.toLate P th E rows).ζ j ω))))]
  simp only [mul_sub, Finset.sum_sub_distrib]
  ring

/-- **Theorem 11g (c): the function is concave in the scale**, at every point of the cell, `b = 0` included. -/
theorem late_concave (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) (P : ℝ × ℝ → ℝ) (th E : ℝ) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) :
    ConcaveOn ℝ (Ioi 0) ((c.toLate P th E rows).f ω) := by
  refine concaveOn_of_deriv2_nonpos (convex_Ioi 0) (fun x hx => (CellSum.hasDeriv_scale (c := c.toLate P th E rows) ω hx).continuousAt.continuousWithinAt) ?_ ?_ ?_
  · rw [interior_Ioi]; exact fun x hx => (CellSum.hasDeriv_scale (c := c.toLate P th E rows) ω hx).differentiableAt.differentiableWithinAt
  · rw [interior_Ioi]
    intro x hx
    refine (HasDerivAt.congr_of_eventuallyEq (CellSum.hasDeriv_scale2 (c := c.toLate P th E rows) ω hx) ?_).differentiableAt.differentiableWithinAt
    filter_upwards [Ioi_mem_nhds (mem_Ioi.mp hx)] with y hy using CellSum.deriv_scale (c := c.toLate P th E rows) ω hy
  · rw [interior_Ioi]
    intro x hx
    obtain ⟨h1, h2⟩ := late_curve hg hr hf hC P th E hω hx
    have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => h2 i
    change deriv (deriv _) x ≤ 0
    linarith

/-! ## It is a ceiling -/

/-- With `κ = b e^a` a stretch of the function is that of the law. -/
lemma rate_gap_eq (ω : ℝ × ℝ) (a y₁ y₂ : ℝ) : c.b ω * exp a * rateGap (c.b ω) y₁ y₂ = exp a * (exp (c.b ω * y₂) - exp (c.b ω * y₁)) := by
  rw [← rateGap_mul]; ring

/-- The cell of one point, for which the changes of Theorem 11e (b) are made. -/
def atPoint (c : LateCell) (ω : ℝ × ℝ) : WindowCell := { c.toWindowCell with Ω := {ω} }

lemma atPoint_good (hg : c.Good) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) (hb : 0 < c.b ω) : (c.atPoint ω).Good where
  unit := hg.unit
  convex := convex_singleton ω
  smooth := hg.smooth
  start := hg.start
  later := by rintro _ rfl; rw [show (c.atPoint _).s₁ = 0 from hg.first]; exact hg.later _ hω
  pos := by rintro _ rfl; exact hb
  shape := by rintro _ rfl; exact hg.shape _ hω

lemma val_hat (hg : c.Good) (ω : ℝ × ℝ) (t : ℝ) : (c.atPoint ω).val ω (.hat t) = exp (c.b ω * c.y ω (.hat t)) := passPow_ahead _ (by rw [show (c.atPoint ω).s₁ = 0 from hg.first]; simp)

lemma val_own {ω : ℝ × ℝ} {t : ℝ} (h : 0 < 1 + ω.1 * c.age t) : (c.atPoint ω).val ω (.own t) = exp (c.b ω * c.y ω (.own t)) := passPow_ahead _ h

lemma val_ending (hg : c.Good) {t : ℝ} (ht : c.Reached t → t ∈ c.V) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) : (c.atPoint ω).val ω ((c.atPoint ω).ending t) = exp (c.b ω * c.y ω (c.ending t)) := by
  have e : (c.atPoint ω).ending t = c.ending t := rfl
  rw [e, WindowCell.ending]
  split_ifs with h
  · exact val_hat hg ω t
  · exact val_own (not_reached (fun h1 => h (ht h1)) hω)

/-- At the point the changed start is the one of the function. -/
lemma start_ending {t : ℝ} (ht : c.Reached t → t ∈ c.V) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) : (c.atPoint ω).start (t : WithBot ℝ) = (c.atPoint ω).ending t := by
  rw [WindowCell.start_coe, WindowCell.ending]
  split_ifs with h1 h2
  · rfl
  · exact absurd (ht ⟨ω, hω, h2 ω rfl⟩) h1
  · rfl

lemma hat_below (hg : c.Good) {t t' : ℝ} (h : c.Above t t') {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) (hb : 0 < c.b ω) (ht : 0 < 1 + ω.1 * c.age t') : (c.atPoint ω).HatBelow t t' := by
  rintro _ rfl
  rw [val_hat hg, val_own ht, exp_lt_exp]
  exact mul_lt_mul_of_pos_left (h _ hω) hb

/-- **Row by row**: for every law of the cell with `b > 0` a row adds at most what it does in the function, but for a unit watched from the start that is still running. -/
lemma row_le_late (hg : c.Good) {row : WindowRow} (hr : row.Legal) (hl : row.Late) (hf : c.Fits row) (hC : c.Clear row) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) (hb : 0 < c.b ω) (hk : c.KnownAt row ω)
    (hn : ¬∃ p, row.RunsFromStart p ∧ p ∉ c.V) (th a : ℝ) : chartTerm row c.m c.u ω.1 a (c.b ω) ≤ c.lateTerm th row ω (c.b ω * exp a) := by
  classical
  have g1 := atPoint_good hg hω hb
  have hs := hg.later ω hω
  have zero : ∀ p q, row.seen = .range p q → (∀ k, c.stretch row k = .none) → chartTerm row c.m c.u ω.1 a (c.b ω) ≤ c.lateTerm th row ω (c.b ω * exp a) := fun p q e h => by
    have h1 : c.lateTerm th row ω (c.b ω * exp a) = 0 := by simp [lateTerm, partVal, h, e]
    rw [h1]
    exact corner_range_le_zero hg.unit hs hb hr e fun t ht => hk t (by rw [WindowRow.known, e, ht])
  have gapE : ∀ y₁ y₂, exp (-(c.b ω * exp a * rateGap (c.b ω) y₁ y₂)) = exp (-(exp a * exp (c.b ω * y₂) - exp a * exp (c.b ω * y₁))) := fun y₁ y₂ => by rw [rate_gap_eq, mul_sub]
  have main : (c.atPoint ω).Fits row → chartTerm row c.m c.u ω.1 a (c.b ω) ≤ (c.atPoint ω).changedTerm row ω a := fun h => WindowCell.row_le_changed g1 hr h rfl hk a
  obtain ⟨l, seen, r, n⟩ := row
  have hr2 := hr.2
  cases l with
  | bot =>
    cases seen with
    | exact x => exact absurd rfl (hl.1 x rfl)
    | range p q =>
      refine zero p q rfl fun k => ?_
      cases p with
      | bot => cases k <;> simp [stretch]
      | coe p =>
        rcases hl.2 p q rfl rfl with h | rfl
        · exact absurd h WithBot.coe_ne_bot
        · have hV : p ∈ c.V := by
            by_contra h
            exact hn ⟨p, ⟨rfl, rfl, top_le_iff.mp hr2.2.2⟩, h⟩
          cases k <;> simp [stretch, hV]
  | coe l =>
    have hlr : c.Reached l → l ∈ c.V := hC l (.inl rfl)
    have vl := val_ending hg hlr hω
    cases seen with
    | exact x =>
      obtain ⟨hlx, hxr⟩ := hr2
      have hlx' : l < x := WithBot.coe_lt_coe.mp hlx
      change (x : WithTop ℝ) ≤ r at hxr
      have hx : 0 < 1 + ω.1 * c.age x := hk x rfl
      have vx := val_own hx
      have hfit := hf fun p q h => by cases h
      have aheadr : ∀ t : ℝ, r = t → 0 < 1 + ω.1 * c.age t := fun t h => by subst h; exact ahead_mono hg hω (WithTop.coe_le_coe.mp hxr) hx
      have fits : (c.atPoint ω).Fits ⟨l, .exact x, r, n⟩ := fun _ t ht => by
        obtain ⟨h1, h2, -⟩ := hfit t ht
        exact ⟨h1, fun x' e t' h3 h4 => hat_below hg (h2 x' e t' h3 h4) hω hb (aheadr t ht), fun p t' _ e => by cases e⟩
      refine (main fits).trans ?_
      simp only [WindowCell.changedTerm, lateTerm, WindowCell.sum_kinds, start_ending hlr hω]
      have hkap : log (c.b ω * exp a) = log (c.b ω) + a := by rw [log_mul hb.ne' (exp_ne_zero _), log_exp]
      have hd : a + (c.atPoint ω).dens x ω = log (c.b ω * exp a) + c.dens x ω := by
        have e : (c.atPoint ω).dens x ω = log (c.b ω) + c.dens x ω := by unfold WindowCell.dens dens; rfl
        rw [hkap, e]; ring
      have cl : (c.atPoint ω).cum a ω ((c.atPoint ω).ending l) = exp a * exp (c.b ω * c.y ω (c.ending l)) := by rw [WindowCell.cum, vl]
      have cx : (c.atPoint ω).cum a ω (.own x) = exp a * exp (c.b ω * c.y ω (.own x)) := by rw [WindowCell.cum, vx]
      have p2 : c.partVal th ⟨l, .exact x, r, n⟩ .found ω (c.b ω * exp a) = 0 := by simp [partVal, stretch]
      have p3 : c.partVal th ⟨l, .exact x, r, n⟩ .window ω (c.b ω * exp a) = -logWithin ((c.atPoint ω).cum a ω ((c.atPoint ω).ending l)) (r.map fun t => (c.atPoint ω).cum a ω (.own t)) := by
        cases r with
        | top => simp [partVal, stretch]
        | coe t => simp only [partVal, stretch, ScaleKind.val, WithTop.map_coe, logWithin_coe, cl, gapE]; rw [WindowCell.cum, val_own (aheadr t rfl)]
      have p1 : -(if (c.atPoint ω).LeavesGap l x then 0 else (c.atPoint ω).cum a ω (.own x) - (c.atPoint ω).cum a ω ((c.atPoint ω).ending l)) ≤
          c.partVal th ⟨l, .exact x, r, n⟩ .alive ω (c.b ω * exp a) := by
        by_cases h : c.Leaves (l : WithBot ℝ) x
        · have e : c.partVal th ⟨l, .exact x, r, n⟩ .alive ω (c.b ω * exp a) = 0 := by simp [partVal, stretch, h]
          rw [e]
          split_ifs with h1
          · simp
          · have h2 := WindowCell.start_le g1 (rfl : ω ∈ (c.atPoint ω).Ω) hlx.le (WindowCell.not_leaves h1).2
            rw [start_ending hlr hω] at h2
            linarith [WindowCell.cum_le (a := a) h2]
        · have h1 : ¬(c.atPoint ω).LeavesGap l x := by
            obtain ⟨n1, n2⟩ := not_leaves h
            rintro (h1 | ⟨t', h1, h2, h3⟩)
            · exact n1 h1
            · exact h3 (hat_below hg (n2 t' h1 h2) hω hb hx)
          simp only [h1, ite_false, partVal, stretch, h, ScaleKind.val, rate_gap_eq, cl, cx, mul_sub]
          exact le_rfl
      rw [p2, p3, hd]
      linarith
    | range p q =>
      obtain ⟨hlp, hpq, hqr⟩ := hr2
      change q ≤ r at hqr
      cases p with
      | bot => exact absurd (le_bot_iff.mp hlp) WithBot.coe_ne_bot
      | coe p =>
        by_cases h : c.Drops (l : WithBot ℝ) p
        · refine zero p q rfl fun k => ?_
          cases k <;> cases q <;> cases r <;> simp [stretch, h]
        · obtain ⟨n1, n2⟩ := not_drops h
          have hp' : ¬c.Reached p := fun h => n1 (hC p (.inr (.inr (.inr ⟨q, rfl⟩))) h)
          have hp := not_reached hp' hω
          have hd : ¬(c.atPoint ω).Drops (l : WithBot ℝ) p := by
            rintro ⟨t, h1, h2 | h2 | ⟨t', h2, h3, h4⟩⟩
            · rw [← WithBot.coe_injective h1] at h2; exact n1 h2
            · rw [← WithBot.coe_injective h1] at h2; exact absurd hp (not_lt.mpr (h2 ω rfl))
            · obtain rfl := WithBot.coe_injective h1
              obtain rfl := WithBot.coe_injective h3
              exact h4 (hat_below hg (n2 h2) hω hb hp)
          have hfit := hf fun p' q' e => by cases e; exact h
          have aheadq : ∀ t : ℝ, q = t → 0 < 1 + ω.1 * c.age t := fun t e => hk t (by rw [WindowRow.known]; exact e)
          have aheadr : ∀ t : ℝ, r = t → 0 < 1 + ω.1 * c.age t := fun t e => by
            subst e
            cases q with
            | top => simp at hqr
            | coe q => exact ahead_mono hg hω (WithTop.coe_le_coe.mp hqr) (aheadq q rfl)
          have fits : (c.atPoint ω).Fits ⟨l, .range p q, r, n⟩ := fun _ t ht => by
            obtain ⟨h1, -, h3⟩ := hfit t ht
            refine ⟨h1, (fun x e => by cases e), fun p' t' h4 e h5 ω' h6 => ?_⟩
            obtain rfl : ω' = ω := h6
            rw [val_hat hg, val_own (aheadr t ht), exp_le_exp]
            exact mul_le_mul_of_nonneg_left (h3 p' t' h4 e h5 _ hω) hb.le
          refine (main fits).trans (le_of_eq ?_)
          simp only [WindowCell.changedTerm, hd, ite_false, lateTerm, WindowCell.sum_kinds, start_ending hlr hω, rangeTerm, atStart_coe, zero_add]
          have cl : (c.atPoint ω).cum a ω ((c.atPoint ω).ending l) = exp a * exp (c.b ω * c.y ω (c.ending l)) := by rw [WindowCell.cum, vl]
          have cp : (c.atPoint ω).cum a ω (.own p) = exp a * exp (c.b ω * c.y ω (.own p)) := by rw [WindowCell.cum, val_own hp]
          have p1 : c.partVal th ⟨l, .range p q, r, n⟩ .alive ω (c.b ω * exp a) = -((c.atPoint ω).cum a ω (.own p) - (c.atPoint ω).cum a ω ((c.atPoint ω).ending l)) := by
            by_cases hpl : p = l
            · subst hpl
              simp [partVal, stretch, WindowCell.ending, show p ∉ (c.atPoint ω).V from n1]
            · simp only [partVal, stretch, h, hpl, or_false, ite_false, ScaleKind.val, rate_gap_eq, cl, cp, mul_sub]
          have p2 : c.partVal th ⟨l, .range p q, r, n⟩ .found ω (c.b ω * exp a) = logWithin ((c.atPoint ω).cum a ω (.own p)) (q.map fun t => (c.atPoint ω).cum a ω ((c.atPoint ω).ending t)) := by
            cases q with
            | top => simp [partVal, stretch]
            | coe t =>
              simp only [partVal, stretch, h, ite_false, ScaleKind.val, WithTop.map_coe, logWithin_coe, cp, gapE]
              rw [WindowCell.cum, val_ending hg (hC t (.inr (.inl rfl))) hω]
          have p3 : c.partVal th ⟨l, .range p q, r, n⟩ .window ω (c.b ω * exp a) = -logWithin ((c.atPoint ω).cum a ω ((c.atPoint ω).ending l)) (r.map fun t => (c.atPoint ω).cum a ω (.own t)) := by
            cases r with
            | top => simp [partVal, stretch]
            | coe t =>
              simp only [partVal, stretch, h, ite_false, ScaleKind.val, WithTop.map_coe, logWithin_coe, cl, gapE]
              rw [WindowCell.cum, val_own (aheadr t rfl)]
          rw [p1, p2, p3]; ring

/-- A unit watched from the start that is still running: what it lived through is at least what is held. -/
lemma row_runs (hg : c.Good) {row : WindowRow} {p : ℝ} (h : row.RunsFromStart p) (hC : c.Clear row) (hV : p ∉ c.V) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) (hb : 0 < c.b ω) (th a : ℝ) :
    chartTerm row c.m c.u ω.1 a (c.b ω) = -chartCum ω.1 a (c.b ω) ((p - c.m) / c.u) ∧ c.lateTerm th row ω (c.b ω * exp a) = -(th * (c.b ω * exp a * c.heldRate p)) ∧
      c.b ω * exp a * c.heldRate p ≤ chartCum ω.1 a (c.b ω) ((p - c.m) / c.u) := by
  classical
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨h1, h2, h3⟩ := h
  simp only at h1 h2 h3
  subst h1 h2 h3
  have hp : ¬c.Reached p := fun h => hV (hC p (.inr (.inr (.inr ⟨⊤, rfl⟩))) h)
  refine ⟨?_, ?_, ?_⟩
  · simp [chartTerm, WindowRow.term, rangeTerm]
  · simp [lateTerm, WindowCell.sum_kinds, partVal, stretch, hV, ScaleKind.val]
  · obtain ⟨ω', h4, h5⟩ := hg.last
    have h6 := (corner_multiplier (κ := c.b ω * exp a) (mul_pos hb (exp_pos a)) hb (hg.most ω hω) (not_reached hp hω)).2
    rw [mul_div_cancel_left₀ _ hb.ne', log_exp] at h6
    refine le_trans ?_ h6
    rw [heldRate, mul_div_assoc]
    have h7 : farAge c.s₂ (c.age p) ≤ farAge ω.1 (c.age p) := age_anti (not_reached hp hω) (by rw [← h5]; exact not_reached hp h4) (hg.upto ω hω)
    have h8 := mul_le_mul_of_nonneg_left (max_le_max_right 0 (neg_le_neg h7)) hg.pos.le
    have h9 := div_le_div_of_nonneg_right (exp_le_exp.mpr (neg_le_neg h8)) hg.pos.le
    exact mul_le_mul_of_nonneg_left h9 (mul_pos hb (exp_pos a)).le

/-- **Theorem 11g (c).** The log-likelihood of every law of the cell with `b > 0` and its offset before every `x` and `q` is, at every scale `a`, at most the function, at the place `x = κ e^(-P(ω))` of its
multiplier `κ = b e^a`. -/
theorem late_bound (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hl : ∀ i, (rows i).Late) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) (P : ℝ × ℝ → ℝ) {th E : ℝ} (hS : c.Split rows th E)
    {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) (hb : 0 < c.b ω) (hk : ∀ i, c.KnownAt (rows i) ω) (a : ℝ) :
    chartWindow rows c.m c.u ω.1 a (c.b ω) ≤ (c.toLate P th E rows).f ω (c.b ω * exp a * exp (-P ω)) := by
  classical
  have hκ : 0 < c.b ω * exp a := mul_pos hb (exp_pos a)
  have e0 : c.b ω * exp a * exp (-P ω) * exp (P ω) = c.b ω * exp a := by rw [mul_assoc, ← exp_add]; simp
  rw [late_is_sum hg hr hf hC P th E hω (mul_pos hκ (exp_pos _)), e0, chartWindow_sum]
  set T : ι → ℝ := fun i => (rows i).n * chartTerm (rows i) c.m c.u ω.1 a (c.b ω) with hT
  set R : ι → ℝ := fun i => (rows i).n * c.lateTerm th (rows i) ω (c.b ω * exp a) with hR
  let B : Finset ι := Finset.univ.filter fun i => ∃ p, (rows i).RunsFromStart p ∧ p ∉ c.V
  let A : Finset ι := Finset.univ.filter fun i => ∃ q, (rows i).FoundFromStart q
  have off : ∀ i, i ∉ B → T i ≤ R i := fun i hi => mul_le_mul_of_nonneg_left
    (row_le_late hg (hr i) (hl i) (hf i) (hC i) hω hb (hk i) (fun h => hi (Finset.mem_filter.mpr ⟨Finset.mem_univ i, h⟩)) th a) (hr i).1.le
  have inB : ∀ i ∈ B, ∃ p, (rows i).RunsFromStart p ∧ p ∉ c.V := fun i hi => (Finset.mem_filter.mp hi).2
  have inA : ∀ i ∈ A, ∃ q, (rows i).FoundFromStart q := fun i hi => (Finset.mem_filter.mp hi).2
  rcases hS with ⟨rfl, rfl⟩ | ⟨h0, h1, ybar, yA, yB, rfl⟩
  · rw [zero_add]
    refine Finset.sum_le_sum fun i _ => ?_
    by_cases hi : i ∈ B
    · obtain ⟨p, h2, h3⟩ := inB i hi
      obtain ⟨e1, e2, e3⟩ := row_runs hg h2 (hC i) h3 hω hb 1 a
      refine mul_le_mul_of_nonneg_left ?_ (hr i).1.le
      rw [e1, e2, one_mul]; linarith
    · exact off i hi
  · have dis : Disjoint A B := Finset.disjoint_left.mpr fun i h2 h3 => by
      obtain ⟨q, -, h4, -⟩ := inA i h2
      obtain ⟨p, ⟨-, h5, -⟩, -⟩ := inB i h3
      rw [h4] at h5; cases h5
    let qf : ι → ℝ := fun i => if h : ∃ q, (rows i).FoundFromStart q then h.choose else 0
    let pf : ι → ℝ := fun i => if h : ∃ p, (rows i).RunsFromStart p ∧ p ∉ c.V then h.choose else 0
    have eA : ∀ i ∈ A, (rows i).FoundFromStart (qf i) := fun i hi => by have h := inA i hi; simp only [qf, h, dite_true]; exact h.choose_spec
    have eB : ∀ i ∈ B, (rows i).RunsFromStart (pf i) ∧ pf i ∉ c.V := fun i hi => by have h := inB i hi; simp only [pf, h, dite_true]; exact h.choose_spec
    have key := corner_found_and_running (m := c.m) (u := c.u) (s := ω.1) (a := a) (b := c.b ω) (b₀ := c.b₀) (ybar := ybar) A B (fun i _ => (hr i).1) (fun i _ => (hr i).1) qf pf eA (fun i hi => (eB i hi).1)
      hb (hg.most ω hω) (fun i hi => ⟨hk i _ (by rw [WindowRow.known, (eA i hi).2.1]), (yA i _ (eA i hi)).2 ω hω⟩)
      (fun i hi => ⟨not_reached (fun h => (eB i hi).2 (hC i _ (.inr (.inr (.inr ⟨⊤, (eB i hi).1.2.1⟩))) h)) hω, yB i _ (eB i hi).1 (eB i hi).2 ω hω⟩) h1 rfl rfl rfl
    have rA : ∀ i ∈ A, R i = 0 := fun i hi => by
      obtain ⟨h2, h3, h4⟩ := eA i hi
      have : ∀ k, c.stretch (rows i) k = .none := fun k => by unfold stretch; rw [h2, h3, h4]
      simp [hR, lateTerm, partVal, this, h3]
    have rB : ∀ i ∈ B, -(th * ((rows i).n * chartCum ω.1 a (c.b ω) ((pf i - c.m) / c.u))) ≤ R i := fun i hi => by
      obtain ⟨-, e2, e3⟩ := row_runs hg (eB i hi).1 (hC i) (eB i hi).2 hω hb th a
      simp only [hR, e2]
      have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left e3 h0) (hr i).1.le
      linarith
    have sumA : (∑ i, if ∃ q, (rows i).FoundFromStart q then (rows i).n else 0) = ∑ i ∈ A, (rows i).n := (Finset.sum_filter _ _).symm
    have sumB : (∑ i, if ∃ p, (rows i).RunsFromStart p ∧ p ∉ c.V then (rows i).n else 0) = ∑ i ∈ B, (rows i).n := (Finset.sum_filter _ _).symm
    rw [sumA, sumB, splitMost]
    have h2 : ∑ i ∈ Finset.univ \ (A ∪ B), T i ≤ ∑ i ∈ Finset.univ \ (A ∪ B), R i := Finset.sum_le_sum fun i hi => off i fun h => (Finset.mem_sdiff.mp hi).2 (Finset.mem_union_right _ h)
    have h3 : ∀ f : ι → ℝ, ∑ i, f i = ∑ i ∈ Finset.univ \ (A ∪ B), f i + (∑ i ∈ A, f i + ∑ i ∈ B, f i) := fun f => by
      rw [← Finset.sum_union dis, Finset.sum_sdiff (Finset.subset_univ _)]
    have h4 : ∑ i ∈ A, R i = 0 := Finset.sum_eq_zero rA
    have h5 := Finset.sum_le_sum rB
    rw [Finset.sum_neg_distrib, ← Finset.mul_sum] at h5
    rw [h3 T, h3 R, h4]
    simp only [hT] at h2 ⊢
    linarith

end LateCell

/-! ## It settles a cell -/

variable {ι : Type*} [Fintype ι] {rows : ι → WindowRow}

/-- **A cell that `b = 0` is on**: a ceiling on the function of Theorem 11g (c) is one on the log-likelihood of every law of the cell, at every scale, as Theorem 11h (a) asks (`Strip.Settled`). -/
theorem settled_late {c : LateCell} (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hl : ∀ i, (rows i).Late) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0)
    {th E : ℝ} (hS : c.Split rows th E) {P : ℝ × ℝ → ℝ} {M : ℝ} (hM : ∀ ω ∈ c.Ω, ∀ x, 0 < x → (c.toLate P th E rows).f ω x ≤ M) :
    ∀ p ∈ cell_of c.toWindowCell, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ M := by
  rintro _ ⟨ω, hω, rfl⟩ hs hlast hsb a
  have hb : 0 < c.b ω := lt_of_lt_of_le hs hsb
  refine (LateCell.late_bound hg hr hl hf hC P hS hω hb (fun i t ht => ?_) a).trans (hM ω hω _ (mul_pos (mul_pos hb (exp_pos a)) (exp_pos _)))
  have h1 := h0.1 i
  rw [ht] at h1
  exact LateCell.ahead_mono hg hω (WithTop.coe_le_coe.mp h1) (before_last hg.unit hm hlast)

/-- **A cell that `b = 0` is on, with the ceiling of Theorem 11d (a).** The conditions on the function are those of `cell_ceiling`; that it is concave in the scale and that its parts are smooth is proved. -/
theorem settled_late_ceiling {c : LateCell} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hl : ∀ i, (rows i).Late) (hf : ∀ i, c.Fits (rows i)) (hC : ∀ i, c.Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) {th E : ℝ} (hS : c.Split rows th E) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) :
    ∃ φ' ζ', GradOn (Icc lo hi) (c.toLate P th E rows).φ φ' ∧ (∀ j, GradOn (Icc lo hi) ((c.toLate P th E rows).ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, (c.toLate P th E rows).BendsWithin (Icc lo hi) ω0 𝒦 → ∀ {κ₁ κ₂ μ ρ C : ℝ},
        (∀ ω ∈ Icc lo hi, |(c.toLate P th E rows).gradS ζ' ω (1, 0)| ≤ κ₁ ∧ |(c.toLate P th E rows).gradS ζ' ω (0, 1)| ≤ κ₂) → 0 < μ →
        (∀ ω ∈ Icc lo hi, ∀ x, 0 < x → |x - 1| ≤ ρ → μ ≤ -deriv (deriv ((c.toLate P th E rows).f ω)) x) →
        ((∀ ω ∈ Icc lo hi, |(c.toLate P th E rows).S ω| ≤ ρ * μ) ∨ 1 ≤ ρ ∧ ∀ ω ∈ Icc lo hi, (c.toLate P th E rows).S ω ≤ ρ * μ) →
        (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, (c.toLate P th E rows).gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 +
          (|(c.toLate P th E rows).S ω0| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2|) ^ 2 / (2 * μ) ≤ C) →
        ∀ p ∈ cell_of c.toWindowCell, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ (c.toLate P th E rows).F ω0 + C := by
  obtain ⟨s1, s2⟩ := LateCell.late_smooth hg hr hf hC hP th E
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toLate P th E rows).f ω) := fun ω hω => LateCell.late_concave hg hr hf hC P th E hω
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK {κ₁ κ₂ μ ρ C} hκ hμ hcurve near hC' => ?_⟩
  refine settled_late hg hr hl hf hC hm h0 hS (P := P) ?_
  rw [hΩ]
  exact cell_ceiling conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hκ hμ hcurve near hC'

/-! ## The hazard's own multiplier away from `b = 0` -/

/-- **Another name for the scale.** With `κ = b e^a` the cumulative hazard is `κ e^(b y) / b`, and what holds at every scale `a` is what holds at every `κ > 0`. -/
theorem scale_names {m u s b : ℝ} (hb : 0 < b) (M : ℝ) : ((∀ a, chartWindow rows m u s a b ≤ M) ↔ ∀ κ, 0 < κ → chartWindow rows m u s (log (κ / b)) b ≤ M) ∧
    ∀ κ, 0 < κ → ∀ d, 0 < 1 + s * d → chartCum s (log (κ / b)) b d = κ * exp (b * farAge s d) / b := by
  refine ⟨⟨fun h κ _ => h _, fun h a => ?_⟩, fun κ hκ d hd => (corner_multiplier hκ hb le_rfl hd).1⟩
  have := h (b * exp a) (mul_pos hb (exp_pos a))
  rwa [mul_div_cancel_left₀ _ hb.ne', log_exp] at this

/-- With `κ = x e^(P(ω))` the function that Theorem 11e (b) makes of a cell has `e^a = x e^(P(ω)) / b`; its parts are smooth all the same. -/
lemma rate_smooth {c : WindowCell} {V : ι → Set ℝ} (hg : c.Good) (hr : ∀ i, (rows i).Legal) (hf : ∀ i, (c.holding (V i)).Fits (rows i))
    (hC : ∀ i, (c.holding (V i)).Clear (rows i)) (h0 : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω) {P : ℝ × ℝ → ℝ}
    (hP : ContDiff ℝ 2 P) : Smooth c.Ω (c.toSum V (fun ω => P ω - log (c.b ω)) rows).φ ∧ ∀ j, Smooth c.Ω ((c.toSum V (fun ω => P ω - log (c.b ω)) rows).ζ j) := by
  obtain ⟨s1, s2⟩ := WindowCell.changed_smooth hg hr hf hC h0 hP
  have sb : Smooth c.Ω fun ω => log (c.b ω) := (Smooth.of_contDiff hg.smooth).log hg.convex hg.pos
  constructor
  · refine (s1.sub ((Smooth.const (exactCount rows)).mul sb)).congr hg.convex fun ω _ => ?_
    change ∑ i, (c.holding (V i)).noScale _ (rows i) ω = ∑ i, (c.holding (V i)).noScale P (rows i) ω - exactCount rows * log (c.b ω)
    rw [exactCount, Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold WindowCell.noScale WindowRow.exactWeight
    cases (rows i).seen with
    | exact x => simp only []; ring
    | range p q => simp
  · intro j
    cases h : (c.holding (V j.1)).stretch (rows j.1) j.2 with
    | none => exact (Smooth.const 0).congr hg.convex fun ω _ => by simp only [WindowCell.toSum, h]
    | some v => exact ((s2 j).sub sb).congr hg.convex fun ω _ => by simp only [WindowCell.toSum, h]; ring

/-- **A cell away from `b = 0`, with the hazard's own multiplier in the place of `e^a`** (`κ = x e^(P(ω))`): the ceiling of Theorem 11d (a) for it settles the cell just as well. -/
theorem settled_rate_ceiling {c : WindowCell} {V : ι → Set ℝ} {lo hi ω0 : ℝ × ℝ} (hΩ : c.Ω = Icc lo hi) (h1 : lo.1 < hi.1) (h2 : lo.2 < hi.2) (hin : ω0 ∈ Icc lo hi) (hg : c.Good) (hr : ∀ i, (rows i).Legal)
    (hf : ∀ i, (c.holding (V i)).Fits (rows i)) (hC : ∀ i, (c.holding (V i)).Clear (rows i)) {e0 : ℝ} (hm : e0 < c.m) (h0 : FirstKnown rows e0) (hlaw : ∃ ω ∈ c.Ω, ω.1 < lastPlace c.m c.u e0) {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P)
    {f : CellSum (ι × ScaleKind)} (e : f = c.toSum V (fun ω => P ω - log (c.b ω)) rows) :
    ∃ φ' ζ', GradOn (Icc lo hi) f.φ φ' ∧ (∀ j, GradOn (Icc lo hi) (f.ζ j) (ζ' j)) ∧
      ∀ {𝒦 : Set (ℝ × ℝ × ℝ)}, f.BendsWithin (Icc lo hi) ω0 𝒦 → ∀ {κ₁ κ₂ μ ρ C : ℝ},
        (∀ ω ∈ Icc lo hi, |f.gradS ζ' ω (1, 0)| ≤ κ₁ ∧ |f.gradS ζ' ω (0, 1)| ≤ κ₂) → 0 < μ → (∀ ω ∈ Icc lo hi, ∀ x, 0 < x → |x - 1| ≤ ρ → μ ≤ -deriv (deriv (f.f ω)) x) →
        ((∀ ω ∈ Icc lo hi, |f.S ω| ≤ ρ * μ) ∨ 1 ≤ ρ ∧ ∀ ω ∈ Icc lo hi, f.S ω ≤ ρ * μ) →
        (∀ ω ∈ Icc lo hi, ∀ K ∈ 𝒦, f.gradF φ' ζ' ω0 (ω - ω0) + quadForm K (ω - ω0) / 2 + (|f.S ω0| + κ₁ * |(ω - ω0).1| + κ₂ * |(ω - ω0).2|) ^ 2 / (2 * μ) ≤ C) →
        ∀ p ∈ cell_of c, 0 < p.1 → p.1 < lastPlace c.m c.u e0 → p.1 ≤ p.2 → ∀ a, chartWindow rows c.m c.u p.1 a p.2 ≤ f.F ω0 + C := by
  obtain ⟨ω1, hω1, hl1⟩ := hlaw
  have known : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω := ⟨ω1, hω1, fun i t ht => by
    have h3 := h0.1 i
    rw [ht] at h3
    exact WindowCell.ahead_later hg hω1 (WithTop.coe_le_coe.mp h3) (before_last hg.unit hm hl1)⟩
  obtain ⟨s1, s2⟩ := rate_smooth hg hr hf hC known hP
  have conc : ∀ ω ∈ c.Ω, ConcaveOn ℝ (Ioi 0) ((c.toSum V (fun ω => P ω - log (c.b ω)) rows).f ω) := fun ω hω => WindowCell.changed_concave hg hr hf hC known _ hω
  subst e
  rw [hΩ] at s1 s2 conc
  refine ⟨_, _, s1.gradOn h1 h2, fun j => (s2 j).gradOn h1 h2, fun {𝒦} hK {κ₁ κ₂ μ ρ C} hκ hμ hcurve near hC' => ?_⟩
  refine settled_cell hg hr hf hC hm h0 (P := fun ω => P ω - log (c.b ω)) ?_
  rw [hΩ]
  exact cell_ceiling conc (s1.gradOn h1 h2) (fun j => (s2 j).gradOn h1 h2) hin hK hκ hμ hcurve near hC'

/-! ## An example -/

/-- **The conditions can hold, with `s = b = 0` on the cell.** A unit that failed at the age 1, watched from 0 on; one found failed at 1 and one still running at 1, both watched from the start. The cell has
`0 ≤ s ≤ 1/4` and `s ≤ b ≤ s + 1/4` (ages from 2 on), and the share is `1/2`. The function is at most 1 on it, and so is the log-likelihood of every law of the cell. -/
theorem late_can_hold : ∃ (c : LateCell) (rows : Fin 3 → WindowRow) (th E : ℝ), c.Good ∧ (∀ i, (rows i).Legal) ∧ (∀ i, (rows i).Late) ∧ (∀ i, c.Fits (rows i)) ∧ (∀ i, c.Clear (rows i)) ∧
    (1 < c.m ∧ FirstKnown rows 1) ∧ (c.Split rows th E ∧ 0 < th ∧ th < 1) ∧ ((0, 0) ∈ c.Ω ∧ c.b (0, 0) = 0) ∧ (∀ ω ∈ c.Ω, ∀ x, 0 < x → (c.toLate (fun _ => 0) th E rows).f ω x ≤ 1) ∧
    (1 / 8, 1 / 4) ∈ cell_of c.toWindowCell ∧ ∀ a, chartWindow rows c.m c.u (1 / 8) a (1 / 4) ≤ 1 := by
  let c : LateCell := ⟨⟨2, 1, Icc (0, 0) (1 / 4, 1 / 4), fun ω => ω.1 + ω.2, 0, ∅⟩, 1 / 4, 1 / 2⟩
  let rows : Fin 3 → WindowRow := ![⟨(0 : ℝ), .exact 1, ⊤, 1⟩, ⟨⊥, .range ⊥ (1 : ℝ), ⊤, 1⟩, ⟨⊥, .range (1 : ℝ) ⊤, ⊤, 1⟩]
  have age : ∀ t, c.age t = t - 2 := fun t => by simp [WindowCell.age, c]
  have hΩ : ∀ ω ∈ c.Ω, 0 ≤ ω.1 ∧ ω.1 ≤ 1 / 4 ∧ 0 ≤ ω.2 ∧ ω.2 ≤ 1 / 4 := fun ω hω => ⟨hω.1.1, hω.2.1, hω.1.2, hω.2.2⟩
  have hb : ∀ ω, c.b ω = ω.1 + ω.2 := fun _ => rfl
  have hg : c.Good := by
    refine ⟨one_pos, convex_Icc _ _, contDiff_fst.add contDiff_snd, rfl, fun ω hω => (hΩ ω hω).1, fun ω hω => (hΩ ω hω).2.1, ⟨(1 / 4, 0), ?_, rfl⟩, fun ω hω => ?_, fun ω hω => ?_, by norm_num [c]⟩
    · constructor <;> constructor <;> norm_num
    · have := hΩ ω hω; rw [hb]; linarith
    · have := hΩ ω hω; rw [hb]; change _ ≤ (1:ℝ) / 2; linarith
  have nV : ∀ t : ℝ, t ∉ c.V := fun _ h => h
  have ahead : ∀ t : ℝ, 0 ≤ t → ¬c.Reached t := fun t ht ⟨ω, hω, h⟩ => by
    have := hΩ ω hω
    rw [age] at h; nlinarith
  have hr : ∀ i, (rows i).Legal := by
    intro i; fin_cases i
    · exact ⟨one_pos, WithBot.coe_lt_coe.mpr one_pos, le_top⟩
    · exact ⟨one_pos, le_rfl, fun a b h => absurd h WithBot.bot_ne_coe, le_top⟩
    · exact ⟨one_pos, bot_le, fun a b _ h => absurd h WithTop.top_ne_coe, le_top⟩
  have hl : ∀ i, (rows i).Late := by
    intro i; fin_cases i
    · exact ⟨fun x _ => WithBot.coe_ne_bot, fun p q h => by cases h⟩
    · exact ⟨(fun x h => by cases h), fun p q h _ => by cases h; exact .inl rfl⟩
    · exact ⟨(fun x h => by cases h), fun p q h _ => by cases h; exact .inr rfl⟩
  have hf : ∀ i, c.Fits (rows i) := by
    intro i; fin_cases i <;> exact fun _ t ht => absurd ht WithTop.top_ne_coe
  have hC : ∀ i, c.Clear (rows i) := by
    intro i t ht h
    refine absurd h (ahead t ?_)
    fin_cases i
    · rcases ht with h | h | h | ⟨q, h⟩
      · exact (WithBot.coe_injective h).le
      · exact zero_le_one.trans (WithTop.coe_injective h).le
      · exact absurd h WithTop.top_ne_coe
      · cases h
    · rcases ht with h | h | h | ⟨q, h⟩
      · exact absurd h WithBot.bot_ne_coe
      · exact zero_le_one.trans (WithTop.coe_injective h).le
      · exact absurd h WithTop.top_ne_coe
      · cases h
    · rcases ht with h | h | h | ⟨q, h⟩
      · exact absurd h WithBot.bot_ne_coe
      · exact absurd h WithTop.top_ne_coe
      · exact absurd h WithTop.top_ne_coe
      · cases h; exact zero_le_one
  have h0 : FirstKnown rows 1 := by
    refine ⟨fun i => ?_, 0, rfl⟩
    fin_cases i
    exacts [le_rfl, le_rfl, le_top]
  have y1 : ∀ ω ∈ c.Ω, -2 ≤ c.y ω (.own 1) ∧ c.y ω (.own 1) ≤ -1 := fun ω hω => by
    have h := hΩ ω hω
    have e : c.y ω (.own 1) = farAge ω.1 (-1) := by rw [LateCell.y, age]; norm_num
    have a1 : farAge (1 / 4) (-1) ≤ farAge ω.1 (-1) := age_anti (by linarith) (by norm_num) h.2.1
    have a2 : farAge ω.1 (-1) ≤ farAge 0 (-1) := age_anti (by norm_num) (by linarith) h.1
    have a3 := mul_farAge (1 / 4) (-1)
    have a4 := one_sub_inv_le_log_of_pos (show (0:ℝ) < 1 + 1 / 4 * -1 by norm_num)
    have a5 : farAge 0 (-1) = -1 := by simp [farAge]
    rw [e]
    constructor
    · norm_num at a3 a4 ⊢; linarith
    · linarith
  have y0 : ∀ ω ∈ c.Ω, -4 ≤ c.y ω (.own 0) ∧ c.y ω (.own 0) + 1 ≤ c.y ω (.own 1) := fun ω hω => by
    have h := hΩ ω hω
    have e : c.y ω (.own 0) = farAge ω.1 (-2) := by rw [LateCell.y, age]; norm_num
    have e1 : c.y ω (.own 1) = farAge ω.1 (-1) := by rw [LateCell.y, age]; norm_num
    have a1 : farAge (1 / 4) (-2) ≤ farAge ω.1 (-2) := age_anti (by linarith) (by norm_num) h.2.1
    have a3 := mul_farAge (1 / 4) (-2)
    have a4 := one_sub_inv_le_log_of_pos (show (0:ℝ) < 1 + 1 / 4 * -2 by norm_num)
    rw [e, e1]
    constructor
    · norm_num at a3 a4 ⊢; linarith
    · rcases h.1.eq_or_lt with h2 | h2
      · rw [← h2]; norm_num [farAge]
      · have b1 := mul_farAge ω.1 (-1)
        have b2 := mul_farAge ω.1 (-2)
        have p1 : 0 < 1 + ω.1 * -1 := by linarith
        have p2 : 0 < 1 + ω.1 * -2 := by linarith
        have b3 := one_sub_inv_le_log_of_pos (div_pos p1 p2)
        rw [log_div p1.ne' p2.ne', inv_div] at b3
        have b4 : ω.1 ≤ 1 - (1 + ω.1 * -2) / (1 + ω.1 * -1) := by
          rw [one_sub_div p1.ne', le_div_iff₀ p1]; nlinarith
        have : ω.1 * (farAge ω.1 (-2) + 1) ≤ ω.1 * farAge ω.1 (-1) := by rw [mul_add]; linarith
        exact le_of_mul_le_mul_left this h2
  obtain ⟨E, hS⟩ : ∃ E, c.Split rows (1 / 2) E := by
    refine ⟨_, .inr ⟨by norm_num, by norm_num, 2, fun i q h => ⟨fun h' => h', fun ω hω => ?_⟩, fun i p h _ ω hω => ?_, rfl⟩⟩
    · obtain rfl : q = 1 := by
        obtain ⟨h1, h2, -⟩ := h
        fin_cases i
        · cases h2
        · injection h2 with _ h3; exact (WithTop.coe_injective h3).symm
        · injection h2 with h3 _; exact absurd h3 WithBot.coe_ne_bot
      have := y1 ω hω; rw [abs_le]; constructor <;> linarith
    · obtain rfl : p = 1 := by
        obtain ⟨h1, h2, -⟩ := h
        fin_cases i
        · cases h2
        · injection h2 with h3 _; exact absurd h3 WithBot.bot_ne_coe
        · injection h2 with h3 _; exact (WithBot.coe_injective h3).symm
      have := y1 ω hω; rw [abs_le]; constructor <;> linarith
  have top : ∀ ω ∈ c.Ω, ∀ x, 0 < x → (c.toLate (fun _ => 0) (1 / 2) E rows).f ω x ≤ 1 := fun ω hω x hx => by
    rw [LateCell.late_is_sum hg hr hf hC _ _ _ hω hx, Fin.sum_univ_three, exp_zero, mul_one]
    have h := hΩ ω hω
    obtain ⟨-, y1'⟩ := y1 ω hω
    obtain ⟨y2, y3⟩ := y0 ω hω
    have hE := LateCell.split_le_zero hr hS
    have bn : 0 ≤ c.b ω := hg.b_nonneg hω
    have bm : c.b ω ≤ 1 / 2 := hg.most ω hω
    have t1 : c.lateTerm (1 / 2) (rows 1) ω x = 0 := by simp [LateCell.lateTerm, LateCell.partVal, LateCell.stretch, rows]
    have t2 : c.lateTerm (1 / 2) (rows 2) ω x ≤ 0 := by
      have e : c.lateTerm (1 / 2) (rows 2) ω x = -(1 / 2 * (x * c.heldRate 1)) := by
        simp [LateCell.lateTerm, WindowCell.sum_kinds, LateCell.partVal, LateCell.stretch, rows, c, ScaleKind.val]
      have := mul_pos hx (LateCell.heldRate_pos hg 1)
      rw [e]; linarith
    have t0 : c.lateTerm (1 / 2) (rows 0) ω x = log x + c.dens 1 ω - x * rateGap (c.b ω) (c.y ω (.own 0)) (c.y ω (.own 1)) := by
      have h1 : ¬c.Leaves ((0 : ℝ) : WithBot ℝ) 1 := by rintro (h | ⟨t, h, -⟩) <;> exact h
      have h2 : c.ending 0 = .own 0 := by rw [WindowCell.ending, ite_eq_right (nV 0)]
      have e0 : c.stretch (rows 0) .alive = .gap (.own 0) (.own 1) := by
        have h3 : c.stretch (rows 0) .alive = .gap (c.ending 0) (.own 1) := ite_eq_right h1
        rw [h3, h2]
      have e1 : c.stretch (rows 0) .found = .none := rfl
      have e2 : c.stretch (rows 0) .window = .none := rfl
      simp only [LateCell.lateTerm, WindowCell.sum_kinds, LateCell.partVal, e0, e1, e2, ScaleKind.val, add_zero]
      change log x + c.dens 1 ω + -_ = _
      ring
    have hd : c.dens 1 ω ≤ 0 := by
      have e : c.dens 1 ω = ω.2 * c.y ω (.own 1) := by
        unfold LateCell.dens
        rw [ite_eq_right (nV 1), hb]
        change (ω.1 + ω.2 - ω.1) * _ = ω.2 * farAge ω.1 (c.age 1)
        ring
      rw [e]
      exact mul_nonpos_of_nonneg_of_nonpos h.2.2.1 (by linarith)
    have hG : exp (-2) ≤ rateGap (c.b ω) (c.y ω (.own 0)) (c.y ω (.own 1)) := by
      refine le_trans ?_ (rateGap_ge bn _ _)
      have h1 : exp (-2) ≤ exp (c.b ω * c.y ω (.own 0)) := exp_le_exp.mpr (by nlinarith)
      have h2 := exp_pos (c.b ω * c.y ω (.own 0))
      nlinarith
    have hxe := mul_le_mul_of_nonneg_left hG hx.le
    have hlog : log x - 2 + 1 ≤ x * exp (-2) := by
      have := add_one_le_exp (log x - 2)
      rw [sub_eq_add_neg, exp_add, exp_log hx] at this
      linarith
    have n0 : ∀ i, (rows i).n = 1 := fun i => by fin_cases i <;> rfl
    rw [n0, n0, n0, t0, t1]
    linarith
  have mem : ((1 / 8, 1 / 4) : ℝ × ℝ) ∈ cell_of c.toWindowCell := by
    refine ⟨(1 / 8, 1 / 8), ?_, ?_⟩
    · constructor <;> constructor <;> norm_num
    · simp only [c]; norm_num
  have hm : 1 < c.m := by norm_num [c]
  refine ⟨c, rows, 1 / 2, E, hg, hr, hl, hf, hC, ⟨hm, h0⟩, ⟨hS, by norm_num, by norm_num⟩, ⟨?_, by rw [hb]; norm_num⟩, top, mem, fun a => ?_⟩
  · constructor <;> constructor <;> norm_num
  · exact settled_late hg hr hl hf hC hm h0 hS top _ mem (by norm_num) (by norm_num [lastPlace, c]) (by norm_num) a

end Surpyval.OffsetWindow
