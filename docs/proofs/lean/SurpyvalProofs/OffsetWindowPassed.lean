import SurpyvalProofs.OffsetWindowChances
import SurpyvalProofs.OffsetWindowSmooth
import SurpyvalProofs.CeilingNumbers

/-!
# The best Weibull with an offset in windows: a cell on which the offset passes some ages

**Theorem 11e (b)** of `docs/proofs/offsets_mixtures.rst`, in the page's coordinates.

* A `WindowCell` is a cell: the points `ω = (s, e)` with `s ≥ s₁`, the shape `b` at each of them, and the set `V` of ages. `AgeValue` is what stands for the cumulative hazard at an age, but for
  `e^a`: `0`, its own value `e^(b y(t; s))`, or `Ĥ`, `e^(b y(t; s₁))`, with the offset held at `s₁` (`0` where that is past the age).
* `changedTerm` is what a row adds after the changes that the page lists, in that order, and `Fits` is the page's proviso for a row with `r < ∞` that is not left out.
  `own_le_hat` is `H ≤ Ĥ`, and **`chart_le_changed`** that the log-likelihood is at most the changed sum.
* In `chart_le_changed` and all that follows it each row `i` has a set `V i` of its own (`holding`): an age can be held in one row and be the start that (c) keeps in another (`passed_can_hold`).
* `toSum` is that sum in the form of Theorem 11d (`CellSum`), with the scale `e^a = x e^(P(ω))`; `changed_is_sum` says that it is the same. `Clear` is what the page asks of the ages that the offset
  reaches on the cell. **`changed_smooth`**: then the part without a scale and the logs of the stretches are smooth. **`changed_concave`**: and the sum is concave in the scale;
  `changed_curve` gives the curvature, row by row, as the page lists it in *How it is used*.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-! ## The cell, and the changes -/

/-- What stands for the cumulative hazard at an age, but for `e^a`. -/
inductive AgeValue where
  /-- `0` -/
  | zero
  /-- `Ĥ(t)`: the value with the offset held at `s₁` -/
  | hat (t : ℝ)
  /-- `H(t)` itself -/
  | own (t : ℝ)

/-- A cell of laws. Ages are `d = (t - m) / u`; a point `ω` is `(s, e)`, and `b ω` its `b`. -/
structure WindowCell where
  /-- the middle of the ages -/
  m : ℝ
  /-- the unit of age -/
  u : ℝ
  /-- the points `(s, e)` -/
  Ω : Set (ℝ × ℝ)
  /-- `b` at each point -/
  b : ℝ × ℝ → ℝ
  /-- the least `s` -/
  s₁ : ℝ
  /-- the ages that are held at `s₁`, for one row: in what is said of all the rows each has a set of its own (`holding`) -/
  V : Set ℝ

/-- `f t` at a finite end `t`, and nothing at `∞`. -/
def atEnd {α : Type*} (f : ℝ → α) : WithTop ℝ → Option α
  | ⊤ => none
  | (t : ℝ) => some (f t)

/-- `f t` at a start `t`, and nothing at `-∞`. -/
def atBegin {α : Type*} (f : ℝ → α) : WithBot ℝ → Option α
  | ⊥ => none
  | (t : ℝ) => some (f t)

@[simp] lemma atEnd_top {α : Type*} (f : ℝ → α) : atEnd f ⊤ = none := rfl
@[simp] lemma atEnd_coe {α : Type*} (f : ℝ → α) (t : ℝ) : atEnd f (t : WithTop ℝ) = some (f t) := rfl
@[simp] lemma atBegin_bot {α : Type*} (f : ℝ → α) : atBegin f ⊥ = none := rfl
@[simp] lemma atBegin_coe {α : Type*} (f : ℝ → α) (t : ℝ) : atBegin f (t : WithBot ℝ) = some (f t) := rfl

namespace WindowCell

variable (c : WindowCell)

/-- The age `t` in the chart. -/
noncomputable def age (t : ℝ) : ℝ := (t - c.m) / c.u

/-- What the page has of a cell: `s ≥ s₁ ≥ 0`, `b > 0` and `b ≥ s` (shapes of 1 or more), `b` a smooth function of the point (on the page `s + C + D s + e (A + B s)`). -/
structure Good : Prop where
  unit : 0 < c.u
  convex : Convex ℝ c.Ω
  smooth : ContDiff ℝ 2 c.b
  start : 0 ≤ c.s₁
  later : ∀ ω ∈ c.Ω, c.s₁ ≤ ω.1
  pos : ∀ ω ∈ c.Ω, 0 < c.b ω
  shape : ∀ ω ∈ c.Ω, ω.1 ≤ c.b ω

/-- A value at a point of the cell, but for `e^a`. -/
noncomputable def val (ω : ℝ × ℝ) : AgeValue → ℝ
  | .zero => 0
  | .hat t => passPow c.s₁ (c.b ω) (c.age t)
  | .own t => passPow ω.1 (c.b ω) (c.age t)

/-- The same with `e^a`: a cumulative hazard. -/
noncomputable def cum (a : ℝ) (ω : ℝ × ℝ) (v : AgeValue) : ℝ := exp a * c.val ω v

/-- The offset is past `t` all over the cell. -/
def PastAll (t : ℝ) : Prop := ∀ ω ∈ c.Ω, 1 + ω.1 * c.age t ≤ 0

/-- The offset reaches `t` somewhere on the cell. -/
def Reached (t : ℝ) : Prop := ∃ ω ∈ c.Ω, 1 + ω.1 * c.age t ≤ 0

/-- `Ĥ(t) < H(t')` all over the cell. -/
def HatBelow (t t' : ℝ) : Prop := ∀ ω ∈ c.Ω, c.val ω (.hat t) < c.val ω (.own t')

open Classical in
/-- What `L` is: `L̂` where `l ∈ V`, and `0` where the offset is past `l` all over the cell. -/
noncomputable def start : WithBot ℝ → AgeValue
  | ⊥ => .zero
  | (t : ℝ) => if t ∈ c.V then .hat t else if c.PastAll t then .zero else .own t

@[simp] lemma start_bot : c.start ⊥ = .zero := rfl

open Classical in
lemma start_coe (t : ℝ) : c.start (t : WithBot ℝ) = if t ∈ c.V then .hat t else if c.PastAll t then .zero else .own t := rfl

open Classical in
/-- What `Q` is: `Q̂` where `q ∈ V`. -/
noncomputable def ending (t : ℝ) : AgeValue := if t ∈ c.V then .hat t else .own t

/-- The ranges that get `L = P = 0`: those with `p ∈ V`, or with the offset past `p` all over the cell, or with `l ∈ V` and not `L̂ < P` all over it. -/
def Drops (l p : WithBot ℝ) : Prop := ∃ t : ℝ, p = t ∧ (t ∈ c.V ∨ c.PastAll t ∨ ∃ t' ∈ c.V, l = (t' : ℝ) ∧ ¬c.HatBelow t' t)

/-- The exact rows of which `-(H(x) - L)` is left out: those with `x ∈ V`, or with `l ∈ V` and not `L̂ < H(x)` all over the cell. -/
def LeavesGap (l : WithBot ℝ) (x : ℝ) : Prop := x ∈ c.V ∨ ∃ t' ∈ c.V, l = (t' : ℝ) ∧ ¬c.HatBelow t' x

/-- The row is left out: a range that gets `L = P = 0` and has `q = r`. -/
def LeftOut (row : WindowRow) : Prop := ∃ p q, row.seen = .range p q ∧ c.Drops row.l p ∧ q = row.r

open Classical in
/-- The log density of an exact row without `a` and the cumulative hazard: `log b + c y(x; s)`, with `y(x; s₁)` where `x ∈ V`. -/
noncomputable def dens (x : ℝ) (ω : ℝ × ℝ) : ℝ := log (c.b ω) + (c.b ω - ω.1) * farAge (if x ∈ c.V then c.s₁ else ω.1) (c.age x)

open Classical in
/-- **What a row adds after the changes**, its weight apart, at the point `ω` and the scale `e^a`. -/
noncomputable def changedTerm (row : WindowRow) (ω : ℝ × ℝ) (a : ℝ) : ℝ :=
  match row.seen with
  | .exact x =>
    a + c.dens x ω - (if c.LeavesGap row.l x then 0 else c.cum a ω (.own x) - c.cum a ω (c.start row.l)) -
      logWithin (c.cum a ω (c.start row.l)) (row.r.map fun t => c.cum a ω (.own t))
  | .range p q =>
    if c.Drops row.l p then
      if q = row.r then 0 else logWithin 0 (q.map fun t => c.cum a ω (c.ending t)) - logWithin 0 (row.r.map fun t => c.cum a ω (.own t))
    else rangeTerm (c.cum a ω (c.start row.l)) (atStart (fun t => c.cum a ω (.own t)) p) (q.map fun t => c.cum a ω (c.ending t)) (row.r.map fun t => c.cum a ω (.own t))

/-- **The proviso.** A row with `r < ∞` that is not left out has `r ∉ V`; `L̂ < R` all over the cell if `l ∈ V` and it is exact; and `Q̂ ≤ R` all over it if `q ∈ V` and `q < r`. -/
def Fits (row : WindowRow) : Prop :=
  ¬c.LeftOut row → ∀ t : ℝ, row.r = t → t ∉ c.V ∧
    (∀ x, row.seen = .exact x → ∀ t' ∈ c.V, row.l = (t' : ℝ) → c.HatBelow t' t) ∧
    ∀ p, ∀ t' ∈ c.V, row.seen = .range p (t' : ℝ) → t' < t → ∀ ω ∈ c.Ω, c.val ω (.hat t') ≤ c.val ω (.own t)

/-- The cell with the ages `V` held: a row can have a set of its own. -/
def holding (V : Set ℝ) : WindowCell := { c with V := V }

variable {c}

lemma Good.holding (hg : c.Good) (V : Set ℝ) : (c.holding V).Good := ⟨hg.unit, hg.convex, hg.smooth, hg.start, hg.later, hg.pos, hg.shape⟩

/-- What stands for the cumulative hazard at an age does not turn on the set. -/
@[simp] lemma holding_val (V : Set ℝ) : (c.holding V).val = c.val := by
  funext ω v; cases v <;> rfl

/-! ## The bound -/

lemma age_lt_age (hg : c.Good) {t t' : ℝ} (h : t < t') : c.age t < c.age t' := (div_lt_div_iff_of_pos_right hg.unit).mpr (by linarith)

section Values

variable (hg : c.Good) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω)

include hg hω

lemma point_nonneg : 0 ≤ ω.1 := hg.start.trans (hg.later ω hω)

/-- An offset before an age at `s` is before it at `s₁`. -/
lemma ahead_first {t : ℝ} (h : 0 < 1 + ω.1 * c.age t) : 0 < 1 + c.s₁ * c.age t := by
  rcases le_or_gt 0 (c.age t) with h1 | h1
  · have := mul_nonneg hg.start h1; linarith
  · have := mul_le_mul_of_nonpos_right (hg.later ω hω) h1.le; linarith

omit hg hω in
lemma val_nonneg (ω : ℝ × ℝ) (v : AgeValue) : 0 ≤ c.val ω v := by cases v <;> simp [val, passPow_nonneg]

lemma ahead_later {t t' : ℝ} (h : t ≤ t') (ht : 0 < 1 + ω.1 * c.age t) : 0 < 1 + ω.1 * c.age t' := by
  have h1 : c.age t ≤ c.age t' := (div_le_div_iff_of_pos_right hg.unit).mpr (by linarith)
  have := mul_le_mul_of_nonneg_left h1 (point_nonneg hg hω); linarith

lemma own_lt {t t' : ℝ} (h : t < t') (ht : 0 < 1 + ω.1 * c.age t') : c.val ω (.own t) < c.val ω (.own t') :=
  passPow_lt (point_nonneg hg hω) (hg.pos ω hω) (age_lt_age hg h) ht

omit hg hω in
lemma own_past {t : ℝ} (h : 1 + ω.1 * c.age t ≤ 0) : c.val ω (.own t) = 0 := passPow_past _ h

omit hg hω in
lemma own_pos {t : ℝ} (h : 0 < 1 + ω.1 * c.age t) : 0 < c.val ω (.own t) := by change 0 < passPow _ _ _; rw [passPow_ahead _ h]; exact exp_pos _

omit hg hω in
lemma hat_pos {t : ℝ} (h : 0 < 1 + c.s₁ * c.age t) : 0 < c.val ω (.hat t) := by change 0 < passPow _ _ _; rw [passPow_ahead _ h]; exact exp_pos _

lemma own_le {t t' : ℝ} (h : t ≤ t') : c.val ω (.own t) ≤ c.val ω (.own t') := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  rcases lt_or_ge 0 (1 + ω.1 * c.age t') with h1 | h1
  · exact (own_lt hg hω h h1).le
  · rw [own_past (not_lt.mp fun h2 => absurd (ahead_later hg hω h.le h2) (not_lt.mpr h1))]; exact val_nonneg _ _

/-- **Theorem 11e (b)**: `H(t) ≤ Ĥ(t)` for every `s ≥ s₁`. -/
theorem own_le_hat (t : ℝ) : c.val ω (.own t) ≤ c.val ω (.hat t) := by
  rcases lt_or_ge 0 (1 + ω.1 * c.age t) with h | h
  · have h1 := ahead_first hg hω h
    change passPow _ _ _ ≤ passPow _ _ _
    rw [passPow_ahead _ h, passPow_ahead _ h1, exp_le_exp]
    exact mul_le_mul_of_nonneg_left (age_anti h1 h (hg.later ω hω)) (hg.pos ω hω).le
  · rw [own_past h]; exact val_nonneg _ _

lemma own_lt_hat {t t' : ℝ} (h : t < t') (ht : 0 < 1 + c.s₁ * c.age t') : c.val ω (.own t) < c.val ω (.hat t') := by
  rcases lt_or_ge 0 (1 + ω.1 * c.age t') with h1 | h1
  · exact (own_lt hg hω h h1).trans_le (own_le_hat hg hω t')
  · rw [own_past (not_lt.mp fun h2 => absurd (ahead_later hg hω h.le h2) (not_lt.mpr h1))]; exact hat_pos ht

/-- The changed start is at least `L`. -/
lemma start_ge (l : WithBot ℝ) : atStart (fun t => c.val ω (.own t)) l ≤ c.val ω (c.start l) := by
  cases l with
  | bot => exact le_rfl
  | coe t =>
    rw [atStart_coe, start_coe]
    split_ifs with h1 h2
    · exact own_le_hat hg hω t
    · rw [own_past (h2 ω hω)]; exact le_rfl
    · exact le_rfl

lemma ending_ge (t : ℝ) : c.val ω (.own t) ≤ c.val ω (c.ending t) := by
  rw [ending]; split_ifs
  · exact own_le_hat hg hω t
  · exact le_rfl

/-- The changed start is before an age that the start is before, if `Ĥ` is where it is used. -/
lemma start_lt {l : WithBot ℝ} {t : ℝ} (h : l < t) (ht : 0 < 1 + ω.1 * c.age t) (hhat : ∀ t' ∈ c.V, l = (t' : ℝ) → c.HatBelow t' t) : c.val ω (c.start l) < c.val ω (.own t) := by
  cases l with
  | bot => exact own_pos ht
  | coe t' =>
    rw [start_coe]
    split_ifs with h1 h2
    · exact hhat t' h1 rfl ω hω
    · exact own_pos ht
    · exact own_lt hg hω (WithBot.coe_lt_coe.mp h) ht

lemma start_le {l : WithBot ℝ} {t : ℝ} (h : l ≤ t) (hhat : ∀ t' ∈ c.V, l = (t' : ℝ) → c.HatBelow t' t) : c.val ω (c.start l) ≤ c.val ω (.own t) := by
  cases l with
  | bot => exact val_nonneg _ _
  | coe t' =>
    rw [start_coe]
    split_ifs with h1 h2
    · exact (hhat t' h1 rfl ω hω).le
    · exact val_nonneg _ _
    · exact own_le hg hω (WithBot.coe_le_coe.mp h)

end Values

lemma cum_le {a : ℝ} {ω : ℝ × ℝ} {v w : AgeValue} (h : c.val ω v ≤ c.val ω w) : c.cum a ω v ≤ c.cum a ω w := mul_le_mul_of_nonneg_left h (exp_nonneg a)

lemma cum_lt {a : ℝ} {ω : ℝ × ℝ} {v w : AgeValue} (h : c.val ω v < c.val ω w) : c.cum a ω v < c.cum a ω w := mul_lt_mul_of_pos_left h (exp_pos a)

lemma not_drops {l p : WithBot ℝ} (h : ¬c.Drops l p) {t : ℝ} (hp : p = t) : t ∉ c.V ∧ ¬c.PastAll t ∧ ∀ t' ∈ c.V, l = (t' : ℝ) → c.HatBelow t' t := by
  refine ⟨fun h1 => h ⟨t, hp, .inl h1⟩, fun h1 => h ⟨t, hp, .inr (.inl h1)⟩, fun t' h1 h2 => ?_⟩
  by_contra h3
  exact h ⟨t, hp, .inr (.inr ⟨t', h1, h2, h3⟩)⟩

lemma not_leaves {l : WithBot ℝ} {x : ℝ} (h : ¬c.LeavesGap l x) : x ∉ c.V ∧ ∀ t' ∈ c.V, l = (t' : ℝ) → c.HatBelow t' x := by
  refine ⟨fun h1 => h (.inl h1), fun t' h1 h2 => ?_⟩
  by_contra h3
  exact h (.inr ⟨t', h1, h2, h3⟩)

/-- The offset at the point `ω` is before the age by which the unit is known to have failed. -/
def KnownAt (c : WindowCell) (row : WindowRow) (ω : ℝ × ℝ) : Prop := ∀ t : ℝ, row.known = t → 0 < 1 + ω.1 * c.age t

/-- **Theorem 11e (b), row by row**: each row adds at most what it does after the changes. -/
theorem row_le_changed (hg : c.Good) {row : WindowRow} (hr : row.Legal) (hf : c.Fits row) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) (hk : c.KnownAt row ω) (a : ℝ) :
    row.term (fun t => chartHaz ω.1 a (c.b ω) ((t - c.m) / c.u)) (fun t => chartCum ω.1 a (c.b ω) ((t - c.m) / c.u)) ≤ c.changedTerm row ω a := by
  have hs := point_nonneg hg hω
  have hH : (fun t => chartCum ω.1 a (c.b ω) ((t - c.m) / c.u)) = fun t => c.cum a ω (.own t) := funext fun t => chartCum_scale _ _ _ _
  have hst : ∀ l : WithBot ℝ, atStart (fun t => c.cum a ω (.own t)) l ≤ c.cum a ω (c.start l) := fun l => by
    have h1 := mul_le_mul_of_nonneg_left (start_ge hg hω l) (exp_nonneg a)
    cases l with
    | bot => simpa [cum] using h1
    | coe t => exact h1
  have cnn : ∀ v, 0 ≤ c.cum a ω v := fun v => mul_nonneg (exp_nonneg a) (val_nonneg _ _)
  rw [hH]
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  cases seen with
  | exact x =>
    obtain ⟨hlx, hxr⟩ := hr
    change l < x at hlx
    change (x : WithTop ℝ) ≤ r at hxr
    have hx : 0 < 1 + ω.1 * c.age x := hk x rfl
    have hfit := hf (by rintro ⟨p, q, h, -⟩; cases h)
    simp only [WindowRow.term, changedTerm]
    -- the density
    have hdens : chartHaz ω.1 a (c.b ω) ((x - c.m) / c.u) ≤ a + c.dens x ω := by
      unfold chartHaz dens
      change _ + (c.b ω - ω.1) * farAge ω.1 (c.age x) ≤ _
      split_ifs with h1
      · have := mul_le_mul_of_nonneg_left (age_anti (ahead_first hg hω hx) hx (hg.later ω hω)) (sub_nonneg.mpr (hg.shape ω hω))
        linarith
      · linarith
    have hLx : atStart (fun t => c.cum a ω (.own t)) l ≤ c.cum a ω (.own x) := by
      cases l with
      | bot => exact cnn _
      | coe t => exact cum_le (own_le hg hω (WithBot.coe_lt_coe.mp hlx).le)
    -- the window goes on beyond the changed start
    have hR : (c.cum a ω (c.start l) : WithTop ℝ) < r.map fun t => c.cum a ω (.own t) := by
      cases r with
      | top => exact WithTop.coe_lt_top _
      | coe t =>
        have hxt : x ≤ t := WithTop.coe_le_coe.mp hxr
        refine WithTop.coe_lt_coe.mpr (cum_lt (start_lt hg hω (hlx.trans_le (WithBot.coe_le_coe.mpr hxt)) (ahead_later hg hω hxt hx) ?_))
        exact fun t' h1 h2 => (hfit t rfl).2.1 x rfl t' h1 h2
    have h1 := exact_mono_start (g := chartHaz ω.1 a (c.b ω) ((x - c.m) / c.u)) (X := c.cum a ω (.own x)) (hst l) hR
    split_ifs with h2
    · have h3 := exact_le_without (g := chartHaz ω.1 a (c.b ω) ((x - c.m) / c.u)) (r.map fun t => c.cum a ω (.own t)) hLx
      have h4 := logWithin_anti (hst l) hR
      linarith
    · refine h1.trans ?_
      unfold exactTerm
      linarith
  | range p q =>
    obtain ⟨hlp, hpq, hqr⟩ := hr
    change l ≤ p at hlp
    change q ≤ r at hqr
    have hq : ∀ t : ℝ, q = t → 0 < 1 + ω.1 * c.age t := fun t h => hk t h
    have h1 : atStart (fun t => c.cum a ω (.own t)) l ≤ atStart (fun t => c.cum a ω (.own t)) p := by
      cases p with
      | bot => rw [le_bot_iff.mp hlp]
      | coe t =>
        cases l with
        | bot => exact cnn _
        | coe t' => exact cum_le (own_le hg hω (WithBot.coe_le_coe.mp hlp))
    have h2 : (atStart (fun t => c.cum a ω (.own t)) p : WithTop ℝ) < q.map fun t => c.cum a ω (.own t) := by
      cases q with
      | top => exact WithTop.coe_lt_top _
      | coe t =>
        refine WithTop.coe_lt_coe.mpr ?_
        cases p with
        | bot => exact mul_pos (exp_pos a) (own_pos (hq t rfl))
        | coe t' => exact cum_lt (own_lt hg hω (hpq t' t rfl rfl) (hq t rfl))
    have h3 : (q.map fun t => c.cum a ω (.own t)) ≤ r.map fun t => c.cum a ω (.own t) := by
      cases r with
      | top => exact le_top
      | coe t =>
        cases q with
        | top => simp at hqr
        | coe t' => exact WithTop.coe_le_coe.mpr (cum_le (own_le hg hω (WithTop.coe_le_coe.mp hqr)))
    have h4 : (q.map fun t => c.cum a ω (.own t)) ≤ q.map fun t => c.cum a ω (c.ending t) := by
      cases q with
      | top => exact le_top
      | coe t => exact WithTop.coe_le_coe.mpr (cum_le (ending_ge hg hω t))
    have h0 : 0 ≤ atStart (fun t => c.cum a ω (.own t)) l := by cases l with | bot => exact le_rfl | coe t => exact cnn _
    simp only [WindowRow.term, changedTerm]
    split_ifs with hd hqe
    · exact rangeTerm_le_zero h1 h2 h3
    · refine (rangeTerm_le_found h0 h1 h2 h3).trans ?_
      have := logWithin_mono ((WithTop.coe_le_coe.mpr (h0.trans h1)).trans_lt h2) h4
      exact sub_le_sub_right this _
    · have hfit := hf (by rintro ⟨p', q', h, h', -⟩; cases h; exact hd h')
      refine rangeTerm_mono (hst l) ?_ h2 h4 ?_
      · cases p with
        | bot => rw [le_bot_iff.mp hlp]; exact (mul_zero _).le
        | coe t => exact cum_le (start_le hg hω hlp (not_drops hd rfl).2.2)
      · cases r with
        | top => exact le_top
        | coe t =>
          cases q with
          | top => simp at hqr
          | coe t' =>
            have htt : t' ≤ t := WithTop.coe_le_coe.mp hqr
            refine WithTop.coe_le_coe.mpr (cum_le ?_)
            rw [ending]
            split_ifs with hV
            · rcases htt.eq_or_lt with rfl | htt
              · exact absurd hV (hfit _ rfl).1
              · exact (hfit t rfl).2.2 p t' hV rfl htt ω hω
            · exact own_le hg hω htt

variable {ι : Type*} [Fintype ι]

/-- **Theorem 11e (b)**: on a cell the log-likelihood is at most what it is after the changes, for every law whose offset is before every `x` and `q`. -/
theorem chart_le_changed (hg : c.Good) {rows : ι → WindowRow} {V : ι → Set ℝ} (hr : ∀ i, (rows i).Legal)
    (hf : ∀ i, (c.holding (V i)).Fits (rows i)) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) (hk : ∀ i, c.KnownAt (rows i) ω) (a : ℝ) :
    chartWindow rows c.m c.u ω.1 a (c.b ω) ≤ ∑ i, (rows i).n * (c.holding (V i)).changedTerm (rows i) ω a :=
  Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (row_le_changed (hg.holding (V i)) (hr i) (hf i) hω (hk i) a) (hr i).1.le

/-! ## The changed sum is of the kind of Theorem 11d -/

deriving instance Fintype, DecidableEq for ScaleKind

omit [Fintype ι] in
lemma sum_kinds (f : ScaleKind → ℝ) : ∑ k, f k = f .alive + f .found + f .window := by
  have : (Finset.univ : Finset ScaleKind) = {.alive, .found, .window} := by decide
  rw [this, Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_singleton, add_assoc]

variable (c) in
open Classical in
/-- The stretches of a changed row, from the first value to the second: that of `-(P - L)` or `-(H(x) - L)` (`alive`), that of `log (1 - e^(-(Q - P)))` (`found`), and that of the window,
`-log (1 - e^(-(R - L)))`. There is none where the row has no such part. -/
noncomputable def stretch (row : WindowRow) (k : ScaleKind) : Option (AgeValue × AgeValue) :=
  match row.seen with
  | .exact x =>
    match k with
    | .alive => if c.LeavesGap row.l x then none else some (c.start row.l, .own x)
    | .found => none
    | .window => atEnd (fun t => (c.start row.l, .own t)) row.r
  | .range p q =>
    if c.Drops row.l p then
      if q = row.r then none else
        match k with
        | .alive => none
        | .found => atEnd (fun t => (.zero, c.ending t)) q
        | .window => atEnd (fun t => (.zero, .own t)) row.r
    else
      match k with
      | .alive => if p = row.l then none else atBegin (fun t => (c.start row.l, .own t)) p
      | .found => atEnd (fun t => (match p with | ⊥ => .zero | (t' : ℝ) => .own t', c.ending t)) q
      | .window => atEnd (fun t => (c.start row.l, .own t)) row.r

variable (c) in
/-- What a changed row adds to the part without a scale: `P + log b + c y(x)` for an exact row, where the scale is `e^a = x e^P`. -/
noncomputable def noScale (P : ℝ × ℝ → ℝ) (row : WindowRow) (ω : ℝ × ℝ) : ℝ :=
  match row.seen with
  | .exact x => row.n * (P ω + c.dens x ω)
  | .range _ _ => 0

variable (c) in
/-- **The changed sum as a function of Theorem 11d**, for the scale `e^a = x e^(P(ω))`. -/
noncomputable def toSum (V : ι → Set ℝ) (P : ℝ × ℝ → ℝ) (rows : ι → WindowRow) : CellSum (ι × ScaleKind) where
  N := exactCount rows
  φ ω := ∑ i, (c.holding (V i)).noScale P (rows i) ω
  kind j := j.2
  n j := match (c.holding (V j.1)).stretch (rows j.1) j.2 with
    | none => 0
    | some _ => (rows j.1).n
  ζ j ω := match (c.holding (V j.1)).stretch (rows j.1) j.2 with
    | none => 0
    | some v => P ω + log (c.val ω v.2 - c.val ω v.1)

/-- **The stretches of (c) in this sum**: from a start `l` that is not held, to an end `t` that the offset does not reach, or to one that is held, the log is `stretchLog`, whose derivatives are in
`OffsetWindowSmooth.lean` and `OffsetWindowBounds.lean`. -/
theorem stretch_is_log {ω : ℝ × ℝ} (l : ℝ) {t : ℝ} :
    (0 < 1 + ω.1 * c.age t → log (c.val ω (.own t) - c.val ω (.own l)) = stretchLog (c.b ω * farAge ω.1 (c.age t)) ω.1 (c.b ω) (c.age l)) ∧
      (0 < 1 + c.s₁ * c.age t → log (c.val ω (.hat t) - c.val ω (.own l)) = stretchLog (c.b ω * farAge c.s₁ (c.age t)) ω.1 (c.b ω) (c.age l)) :=
  ⟨fun h => by simp only [val, stretchLog, passPow_ahead _ h], fun h => by simp only [val, stretchLog, passPow_ahead _ h]⟩

variable (c) in
/-- What the page asks of the ages that the offset reaches on the cell, without being past them all over: each is in `V`, or is one of 11e (c), the start `l` of the row's window, with
`β = b / s ≥ 2` all over the cell. -/
def Clear (row : WindowRow) : Prop :=
  ∀ t : ℝ, row.l = t ∨ row.known = t ∨ row.r = t ∨ (∃ q, row.seen = .range t q) → c.Reached t → t ∈ c.V ∨ c.PastAll t ∨ (row.l = t ∧ ∀ ω ∈ c.Ω, 2 * ω.1 ≤ c.b ω)

/-- `z` of a part of a row at the point `ω` and the scale `w = e^a`; `0` if there is none. -/
noncomputable def part (c : WindowCell) (row : WindowRow) (k : ScaleKind) (ω : ℝ × ℝ) (w : ℝ) : ℝ :=
  match c.stretch row k with
  | none => 0
  | some v => w * (c.val ω v.2 - c.val ω v.1)

/-- The term of Theorem 11d of a part of a row. -/
noncomputable def partVal (c : WindowCell) (row : WindowRow) (k : ScaleKind) (ω : ℝ × ℝ) (w : ℝ) : ℝ :=
  match c.stretch row k with
  | none => 0
  | some v => k.val (w * (c.val ω v.2 - c.val ω v.1))

@[simp] lemma val_zero (ω : ℝ × ℝ) : c.val ω .zero = 0 := rfl

open Classical in
/-- A changed row is the sum of its parts. -/
lemma changed_parts {row : WindowRow} (hr : row.Legal) (ω : ℝ × ℝ) (a : ℝ) :
    c.changedTerm row ω a = (match row.seen with | .exact x => a + c.dens x ω | .range _ _ => 0) + ∑ k, c.partVal row k ω (exp a) := by
  rw [sum_kinds]
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  have cs : ∀ v w : AgeValue, c.cum a ω v - c.cum a ω w = exp a * (c.val ω v - c.val ω w) := fun v w => (mul_sub _ _ _).symm
  have c0 : ∀ v : AgeValue, exp a * c.val ω v = c.cum a ω v := fun _ => rfl
  cases seen with
  | exact x =>
    have h1 : c.partVal ⟨l, .exact x, r, n⟩ .alive ω (exp a) = -(if c.LeavesGap l x then 0 else c.cum a ω (.own x) - c.cum a ω (c.start l)) := by
      unfold partVal stretch
      by_cases h : c.LeavesGap l x
      · simp [h]
      · simp [h, ScaleKind.val, cs]
    have h2 : c.partVal ⟨l, .exact x, r, n⟩ .found ω (exp a) = 0 := rfl
    have h3 : c.partVal ⟨l, .exact x, r, n⟩ .window ω (exp a) = -logWithin (c.cum a ω (c.start l)) (r.map fun t => c.cum a ω (.own t)) := by
      cases r with
      | top => simp [partVal, stretch]
      | coe t => simp [partVal, stretch, ScaleKind.val, cs]
    rw [h1, h2, h3]
    simp only [changedTerm]
    ring
  | range p q =>
    obtain ⟨hlp, hpq, hqr⟩ := hr
    change l ≤ p at hlp
    by_cases hd : c.Drops l p
    · by_cases hq : q = r
      · simp [changedTerm, partVal, stretch, hd, hq]
      · have h1 : c.partVal ⟨l, .range p q, r, n⟩ .alive ω (exp a) = 0 := by simp [partVal, stretch, hd, hq]
        have h2 : c.partVal ⟨l, .range p q, r, n⟩ .found ω (exp a) = logWithin 0 (q.map fun t => c.cum a ω (c.ending t)) := by
          cases q with
          | top => simp [partVal, stretch, hd, hq]
          | coe t => simp [partVal, stretch, hd, hq, ScaleKind.val, c0]
        have h3 : c.partVal ⟨l, .range p q, r, n⟩ .window ω (exp a) = -logWithin 0 (r.map fun t => c.cum a ω (.own t)) := by
          cases r with
          | top => simp [partVal, stretch, hd, hq]
          | coe t => simp [partVal, stretch, hd, hq, ScaleKind.val, c0]
        rw [h1, h2, h3]
        simp only [changedTerm, hd, hq, ite_true, ite_false]
        ring
    · have h1 : c.partVal ⟨l, .range p q, r, n⟩ .alive ω (exp a) = -(atStart (fun t => c.cum a ω (.own t)) p - c.cum a ω (c.start l)) := by
        by_cases hpl : p = l
        · subst hpl
          simp only [partVal, stretch, hd, ite_true, ite_false]
          cases p with
          | bot => simp [cum, val]
          | coe t =>
            obtain ⟨n1, n2, -⟩ := not_drops hd rfl
            simp [start_coe, n1, n2]
        · cases p with
          | bot => exact absurd (le_bot_iff.mp hlp).symm hpl
          | coe t => simp [partVal, stretch, hd, hpl, ScaleKind.val, cs]
      have h2 : c.partVal ⟨l, .range p q, r, n⟩ .found ω (exp a) = logWithin (atStart (fun t => c.cum a ω (.own t)) p) (q.map fun t => c.cum a ω (c.ending t)) := by
        cases q with
        | top => simp [partVal, stretch, hd]
        | coe t =>
          cases p with
          | bot => simp [partVal, stretch, hd, ScaleKind.val, c0]
          | coe t' => simp [partVal, stretch, hd, ScaleKind.val, cs]
      have h3 : c.partVal ⟨l, .range p q, r, n⟩ .window ω (exp a) = -logWithin (c.cum a ω (c.start l)) (r.map fun t => c.cum a ω (.own t)) := by
        cases r with
        | top => simp [partVal, stretch, hd]
        | coe t => simp [partVal, stretch, hd, ScaleKind.val, cs]
      rw [h1, h2, h3]
      simp only [changedTerm, hd, ite_false, rangeTerm]
      ring

/-! ### The stretches are above `0`, and smooth -/

section Stretches

variable (hg : c.Good) {row : WindowRow}

lemma Clear.ahead (hC : c.Clear row) {t : ℝ} (ht : row.l = t ∨ row.known = t ∨ row.r = t ∨ (∃ q, row.seen = .range t q)) (hV : t ∉ c.V) (hP : ¬c.PastAll t) (hl : row.l ≠ t) :
    ∀ ω ∈ c.Ω, 0 < 1 + ω.1 * c.age t := by
  intro ω hω
  by_contra h
  rcases hC t ht ⟨ω, hω, not_lt.mp h⟩ with h | h | h
  exacts [hV h, hP h, hl h.1]

include hg

lemma smooth_hat (t : ℝ) : Smooth c.Ω fun ω => c.val ω (.hat t) := by
  rcases lt_or_ge 0 (1 + c.s₁ * c.age t) with h | h
  · exact (((Smooth.of_contDiff hg.smooth).mul (Smooth.const (farAge c.s₁ (c.age t)))).exp hg.convex).congr hg.convex fun ω _ => passPow_ahead _ h
  · exact (Smooth.const 0).congr hg.convex fun ω _ => passPow_past _ h

lemma smooth_own {t : ℝ} (h : ∀ ω ∈ c.Ω, 0 < 1 + ω.1 * c.age t) : Smooth c.Ω fun ω => c.val ω (.own t) := passPow_smooth_ahead hg.convex (Smooth.of_contDiff hg.smooth) h

/-- An age of 11e (c): reached, with shapes of 2 or more. -/
lemma smooth_own_passed {t : ℝ} (h : c.Reached t) (h2 : ∀ ω ∈ c.Ω, 2 * ω.1 ≤ c.b ω) : Smooth c.Ω fun ω => c.val ω (.own t) := by
  obtain ⟨ω, hω, h⟩ := h
  have hd : c.age t < 0 := by
    by_contra h3
    have := mul_nonneg (point_nonneg hg hω) (not_lt.mp h3); linarith
  exact passPow_smooth hg.smooth (fun ω hω => point_nonneg hg hω) hg.pos h2 hd

lemma Clear.smooth_start (hC : c.Clear row) : Smooth c.Ω fun ω => c.val ω (c.start row.l) := by
  cases hl : row.l with
  | bot => exact Smooth.const 0
  | coe t =>
    simp only [start_coe]
    split_ifs with h1 h2
    · exact smooth_hat hg t
    · exact Smooth.const 0
    · by_cases h3 : c.Reached t
      · rcases hC t (.inl hl) h3 with h | h | h
        exacts [absurd h h1, absurd h h2, smooth_own_passed hg h3 h.2]
      · exact smooth_own hg fun ω hω => by by_contra h; exact h3 ⟨ω, hω, not_lt.mp h⟩

/-- **The stretches of a changed row are above `0` all over the cell, and smooth.** `h0` is that some law of the cell has its offset before the age by which the unit is known to have failed. -/
lemma stretch_ok (hr : row.Legal) (hf : c.Fits row) (hC : c.Clear row) (h0 : ∃ ω ∈ c.Ω, c.KnownAt row ω) {k : ScaleKind} {v : AgeValue × AgeValue} (hv : c.stretch row k = some v) :
    (∀ ω ∈ c.Ω, c.val ω v.1 < c.val ω v.2) ∧ (Smooth c.Ω fun ω => c.val ω v.1) ∧ Smooth c.Ω fun ω => c.val ω v.2 := by
  classical
  obtain ⟨ω0, hω0, hk0⟩ := h0
  have hS := hC.smooth_start hg
  have notpast : ∀ t t' : ℝ, row.known = t → t ≤ t' → ¬c.PastAll t' := fun t t' h1 h2 h3 => absurd (ahead_later hg hω0 h2 (hk0 t h1)) (not_lt.mpr (h3 ω0 hω0))
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  -- the end of the window, of a row that is not left out
  have hend : ¬c.LeftOut ⟨l, seen, r, n⟩ → ∀ t : ℝ, r = t → (∀ t' : ℝ, l = t' → t' ≠ t) → (∃ t' ≤ t, WindowRow.known ⟨l, seen, r, n⟩ = (t' : ℝ)) → ∀ ω ∈ c.Ω, 0 < 1 + ω.1 * c.age t := by
    intro h1 t h2 h3 ⟨t', h4, h5⟩
    exact hC.ahead (.inr (.inr (.inl h2))) (hf h1 t h2).1 (notpast t' t h5 h4) fun h => h3 t h rfl
  cases seen with
  | exact x =>
    obtain ⟨hlx, hxr⟩ := hr
    change l < x at hlx
    change (x : WithTop ℝ) ≤ r at hxr
    have hout : ¬c.LeftOut ⟨l, .exact x, r, n⟩ := by rintro ⟨p, q, h, -⟩; cases h
    cases k with
    | alive =>
      by_cases hlg : c.LeavesGap l x
      · simp [stretch, hlg] at hv
      · simp only [stretch, hlg, ite_false, Option.some.injEq] at hv
        subst hv
        obtain ⟨n1, n2⟩ := not_leaves hlg
        have ha := hC.ahead (t := x) (.inr (.inl rfl)) n1 (notpast x x rfl le_rfl) fun h => absurd hlx (by change l = x at h; rw [h]; exact lt_irrefl _)
        exact ⟨fun ω hω => start_lt hg hω hlx (ha ω hω) n2, hS, smooth_own hg ha⟩
    | found => simp [stretch] at hv
    | window =>
      cases r with
      | top => simp [stretch] at hv
      | coe t =>
        have hxt : x ≤ t := WithTop.coe_le_coe.mp hxr
        have hlt : l < t := hlx.trans_le (WithBot.coe_le_coe.mpr hxt)
        simp only [stretch, atEnd_coe, Option.some.injEq] at hv
        subst hv
        have ha := hend hout t rfl (fun t' h h' => by subst h'; rw [h] at hlt; exact lt_irrefl _ hlt) ⟨x, hxt, rfl⟩
        exact ⟨fun ω hω => start_lt hg hω hlt (ha ω hω) fun t' h1 h2 => (hf hout t rfl).2.1 x rfl t' h1 h2, hS, smooth_own hg ha⟩
  | range p q =>
    obtain ⟨hlp, hpq, hqr⟩ := hr
    change l ≤ p at hlp
    change q ≤ r at hqr
    have hlq : ∀ t : ℝ, q = t → l < t := fun t h => by
      refine hlp.trans_lt ?_
      cases p with
      | bot => exact WithBot.bot_lt_coe t
      | coe t' => exact WithBot.coe_lt_coe.mpr (hpq t' t rfl h)
    -- the changed end of the range
    have hqs : ∀ t : ℝ, q = t → (Smooth c.Ω fun ω => c.val ω (c.ending t)) ∧ (∀ ω ∈ c.Ω, 0 < c.val ω (c.ending t)) ∧ ∀ t' < t, ∀ ω ∈ c.Ω, c.val ω (.own t') < c.val ω (c.ending t) := by
      intro t ht
      have h1 : 0 < 1 + c.s₁ * c.age t := ahead_first hg hω0 (hk0 t ht)
      rw [ending]
      split_ifs with hV
      · exact ⟨smooth_hat hg t, fun ω _ => hat_pos h1, fun t' h ω hω => own_lt_hat hg hω h h1⟩
      · have ha := hC.ahead (t := t) (.inr (.inl ht)) hV (notpast t t ht le_rfl) fun h => by have := hlq t ht; change l = t at h; rw [h] at this; exact lt_irrefl _ this
        exact ⟨smooth_own hg ha, fun ω hω => own_pos (ha ω hω), fun t' h ω hω => own_lt hg hω h (ha ω hω)⟩
    have hrs : ¬c.LeftOut ⟨l, .range p q, r, n⟩ → ∀ t : ℝ, r = t → l < t ∧ ∀ ω ∈ c.Ω, 0 < 1 + ω.1 * c.age t := by
      intro h1 t ht
      subst ht
      cases q with
      | top => simp at hqr
      | coe t' =>
        have h2 : t' ≤ t := WithTop.coe_le_coe.mp hqr
        have h3 : l < t := (hlq t' rfl).trans_le (WithBot.coe_le_coe.mpr h2)
        exact ⟨h3, hend h1 t rfl (fun t' h h' => by subst h'; rw [h] at h3; exact lt_irrefl _ h3) ⟨t', h2, rfl⟩⟩
    by_cases hd : c.Drops l p
    · by_cases hq : q = r
      · simp [stretch, hd, hq] at hv
      · have hout : ¬c.LeftOut ⟨l, .range p q, r, n⟩ := by rintro ⟨p', q', h, -, h'⟩; cases h; exact hq h'
        cases k with
        | alive => simp [stretch, hd, hq] at hv
        | found =>
          cases q with
          | top => simp [stretch, hd, hq] at hv
          | coe t =>
            simp only [stretch, hd, hq, ite_true, ite_false, atEnd_coe, Option.some.injEq] at hv
            subst hv
            exact ⟨(hqs t rfl).2.1, Smooth.const 0, (hqs t rfl).1⟩
        | window =>
          cases r with
          | top => simp [stretch, hd, hq] at hv
          | coe t =>
            simp only [stretch, hd, hq, ite_true, ite_false, atEnd_coe, Option.some.injEq] at hv
            subst hv
            have ha := (hrs hout t rfl).2
            exact ⟨fun ω hω => own_pos (ha ω hω), Smooth.const 0, smooth_own hg ha⟩
    · have hout : ¬c.LeftOut ⟨l, .range p q, r, n⟩ := by rintro ⟨p', q', h, h', -⟩; cases h; exact hd h'
      cases k with
      | alive =>
        by_cases hpl : p = l
        · simp [stretch, hpl] at hv
        · cases p with
          | bot => simp [stretch, hd, hpl] at hv
          | coe t =>
            simp only [stretch, hd, hpl, ite_false, atBegin_coe, Option.some.injEq] at hv
            subst hv
            obtain ⟨n1, n2, n3⟩ := not_drops hd rfl
            have ha := hC.ahead (t := t) (.inr (.inr (.inr ⟨q, rfl⟩))) n1 n2 fun h => hpl h.symm
            exact ⟨fun ω hω => start_lt hg hω (lt_of_le_of_ne hlp fun h => hpl h.symm) (ha ω hω) n3, hS, smooth_own hg ha⟩
      | found =>
        cases q with
        | top => simp [stretch, hd] at hv
        | coe t =>
          cases p with
          | bot =>
            simp only [stretch, hd, ite_false, atEnd_coe, Option.some.injEq] at hv
            subst hv
            exact ⟨(hqs t rfl).2.1, Smooth.const 0, (hqs t rfl).1⟩
          | coe t' =>
            simp only [stretch, hd, ite_false, atEnd_coe, Option.some.injEq] at hv
            subst hv
            obtain ⟨n1, n2, n3⟩ := not_drops hd rfl
            refine ⟨(hqs t rfl).2.2 t' (hpq t' t rfl rfl), ?_, (hqs t rfl).1⟩
            by_cases h3 : c.Reached t'
            · rcases hC t' (.inr (.inr (.inr ⟨t, rfl⟩))) h3 with h | h | h
              exacts [absurd h n1, absurd h n2, smooth_own_passed hg h3 h.2]
            · exact smooth_own hg fun ω hω => by by_contra h; exact h3 ⟨ω, hω, not_lt.mp h⟩
      | window =>
        cases r with
        | top => simp [stretch, hd] at hv
        | coe t =>
          simp only [stretch, hd, ite_false, atEnd_coe, Option.some.injEq] at hv
          subst hv
          obtain ⟨hlt, ha⟩ := hrs hout t rfl
          refine ⟨fun ω hω => ?_, hS, smooth_own hg ha⟩
          -- `L* ≤ P < R`
          cases p with
          | bot => rw [le_bot_iff.mp hlp]; exact own_pos (ha ω hω)
          | coe t' =>
            have h1 := start_le hg hω hlp (not_drops hd rfl).2.2
            cases q with
            | top => simp at hqr
            | coe t'' => exact h1.trans_lt (own_lt hg hω ((hpq t' t'' rfl rfl).trans_le (WithTop.coe_le_coe.mp hqr)) (ha ω hω))

end Stretches

/-- **Theorem 11e (b): the logs of the stretches are smooth**, and so is the part without a scale, where every age that the offset reaches on the cell is in `V` or is one of (c). `P` is any plane. -/
theorem changed_smooth (hg : c.Good) {rows : ι → WindowRow} {V : ι → Set ℝ} (hr : ∀ i, (rows i).Legal) (hf : ∀ i, (c.holding (V i)).Fits (rows i))
    (hC : ∀ i, (c.holding (V i)).Clear (rows i)) (h0 : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω)
    {P : ℝ × ℝ → ℝ} (hP : ContDiff ℝ 2 P) : Smooth c.Ω (c.toSum V P rows).φ ∧ ∀ j, Smooth c.Ω ((c.toSum V P rows).ζ j) := by
  classical
  obtain ⟨ω0, hω0, hk0⟩ := h0
  constructor
  · refine Smooth.sum (Ω := c.Ω) Finset.univ fun i _ => ?_
    have hCi := hC i
    have hki := hk0 i
    have hri := (hr i).2
    unfold noScale
    cases h : (rows i).seen with
    | range p q => exact Smooth.const 0
    | exact x =>
      rw [h] at hri
      have hx : (rows i).known = x := by rw [WindowRow.known, h]
      refine (Smooth.const _).mul ((Smooth.of_contDiff hP).add ?_)
      unfold dens
      refine ((Smooth.of_contDiff hg.smooth).log hg.convex hg.pos).add (((Smooth.of_contDiff hg.smooth).sub Smooth.fst).mul ?_)
      by_cases hV : x ∈ V i
      · have hV' : x ∈ (c.holding (V i)).V := hV
        simp only [hV', ite_true]; exact Smooth.const _
      · have hV' : x ∉ (c.holding (V i)).V := hV
        simp only [hV', ite_false]
        refine Smooth.age hg.convex (hCi.ahead (.inr (.inl hx)) hV (fun h1 => absurd (hki x hx) (not_lt.mpr (h1 ω0 hω0))) fun h1 => ?_)
        rw [h1] at hri; exact lt_irrefl _ hri.1
  · rintro ⟨i, k⟩
    simp only [toSum]
    cases h : (c.holding (V i)).stretch (rows i) k with
    | none => exact Smooth.const 0
    | some v =>
      obtain ⟨h1, h2, h3⟩ := stretch_ok (hg.holding (V i)) (hr i) (hf i) (hC i) ⟨ω0, hω0, hk0 i⟩ h
      exact (Smooth.of_contDiff hP).add ((h3.sub h2).log hg.convex fun ω hω => sub_pos.mpr (h1 ω hω))

/-- **The changed sum is that function of Theorem 11d**, at the scale `e^a = x e^(P(ω))`. -/
theorem changed_is_sum (hg : c.Good) {rows : ι → WindowRow} {V : ι → Set ℝ} (hr : ∀ i, (rows i).Legal) (hf : ∀ i, (c.holding (V i)).Fits (rows i))
    (hC : ∀ i, (c.holding (V i)).Clear (rows i)) (h0 : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω)
    (P : ℝ × ℝ → ℝ) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {x : ℝ} (hx : 0 < x) : (c.toSum V P rows).f ω x = ∑ i, (rows i).n * (c.holding (V i)).changedTerm (rows i) ω (log x + P ω) := by
  obtain ⟨ω0, hω0, hk0⟩ := h0
  have hw : exp (log x + P ω) = x * exp (P ω) := by rw [exp_add, exp_log hx]
  have h1 : ∀ i, (rows i).n * (c.holding (V i)).changedTerm (rows i) ω (log x + P ω) = ((rows i).exactWeight * log x + (c.holding (V i)).noScale P (rows i) ω) + ∑ k, (rows i).n * (c.holding (V i)).partVal (rows i) k ω (exp (log x + P ω)) := fun i => by
    rw [changed_parts (c := c.holding (V i)) (hr i), mul_add, Finset.mul_sum]
    congr 1
    unfold WindowRow.exactWeight noScale
    cases (rows i).seen with
    | exact x => simp only []; ring
    | range p q => simp
  simp only [h1, Finset.sum_add_distrib]
  unfold CellSum.f toSum exactCount
  simp only [Fintype.sum_prod_type, Finset.sum_mul]
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => ?_
  unfold partVal
  cases h : (c.holding (V i)).stretch (rows i) k with
  | none => simp
  | some v =>
    have h2 := (stretch_ok (hg.holding (V i)) (hr i) (hf i) (hC i) ⟨ω0, hω0, hk0 i⟩ h).1 ω hω
    rw [holding_val] at h2
    simp only [hw, holding_val, exp_add, exp_log (sub_pos.mpr h2), mul_assoc]

/-! ### It is concave in the scale -/

/-- **The curvature of a row in the scale**, as *How it is used* lists it: `1` for an exact row without a window's end and `χ(x z₂)` with one; `1 - χ(x z₁)` for a range with `q < r = ∞`, and
`χ(x z₂) - χ(x z₁)` with `r < ∞`; `0` for a unit running on without a window's end. -/
noncomputable def rowCurve (c : WindowCell) (row : WindowRow) (ω : ℝ × ℝ) (w : ℝ) : ℝ :=
  match row.seen, row.r with
  | .exact _, ⊤ => 1
  | .exact _, (_ : ℝ) => chiOf (c.part row .window ω w)
  | .range _ ⊤, _ => 0
  | .range _ (_ : ℝ), ⊤ => 1 - chiOf (c.part row .found ω w)
  | .range _ (_ : ℝ), (_ : ℝ) => chiOf (c.part row .window ω w) - chiOf (c.part row .found ω w)

/-- The curvature of one part of a row. -/
noncomputable def partCurve (c : WindowCell) (row : WindowRow) (k : ScaleKind) (ω : ℝ × ℝ) (w : ℝ) : ℝ :=
  match c.stretch row k with
  | none => 0
  | some v => (k.slope (w * (c.val ω v.2 - c.val ω v.1)) - k.bend (w * (c.val ω v.2 - c.val ω v.1)))

lemma curve_parts {row : WindowRow} (hr : row.Legal) {ω : ℝ × ℝ} {w : ℝ} (hw : 0 < w) (hpos : ∀ k v, c.stretch row k = some v → c.val ω v.1 < c.val ω v.2) :
    row.exactWeight + ∑ k, row.n * c.partCurve row k ω w = row.n * c.rowCurve row ω w := by
  classical
  rw [sum_kinds]
  have alive : c.partCurve row .alive ω w = 0 := by
    unfold partCurve
    cases c.stretch row .alive with
    | none => rfl
    | some v => simp [ScaleKind.slope, ScaleKind.bend]
  have found : ∀ v, c.stretch row .found = some v → c.partCurve row .found ω w = 1 - chiOf (c.part row .found ω w) := fun v h => by
    have hz : 0 < w * (c.val ω v.2 - c.val ω v.1) := mul_pos hw (sub_pos.mpr (hpos _ v h))
    simp only [partCurve, part, h, ScaleKind.slope, ScaleKind.bend, restOf]
    rw [← etaOf_chiOf hz]; ring
  have window : ∀ v, c.stretch row .window = some v → c.partCurve row .window ω w = -(1 - chiOf (c.part row .window ω w)) := fun v h => by
    have hz : 0 < w * (c.val ω v.2 - c.val ω v.1) := mul_pos hw (sub_pos.mpr (hpos _ v h))
    simp only [partCurve, part, h, ScaleKind.slope, ScaleKind.bend, restOf]
    rw [← etaOf_chiOf hz]; ring
  have foundn : c.stretch row .found = none → c.partCurve row .found ω w = 0 := fun h => by simp only [partCurve, h]
  have windown : c.stretch row .window = none → c.partCurve row .window ω w = 0 := fun h => by simp only [partCurve, h]
  rw [alive]
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  cases seen with
  | exact x =>
    rw [foundn rfl]
    cases r with
    | top => rw [windown rfl]; simp [WindowRow.exactWeight, rowCurve]
    | coe t => rw [window _ rfl]; simp only [WindowRow.exactWeight, rowCurve]; ring
  | range p q =>
    have hqr : q ≤ r := hr.2.2
    by_cases hd : c.Drops l p ∧ q = r
    · obtain ⟨hd, rfl⟩ := hd
      have h1 : ∀ k, c.stretch ⟨l, .range p q, q, n⟩ k = none := fun k => by simp [stretch, hd]
      rw [foundn (h1 _), windown (h1 _)]
      cases q with
      | top => simp [WindowRow.exactWeight, rowCurve]
      | coe t => simp [WindowRow.exactWeight, rowCurve, part, h1]
    · have h2 : ∀ t : ℝ, q = t → ∃ v, c.stretch ⟨l, .range p q, r, n⟩ .found = some v := fun t h => by
        subst h
        by_cases h3 : c.Drops l p
        · have h4 : (t : WithTop ℝ) ≠ r := fun h => hd ⟨h3, h⟩
          simp [stretch, h3, h4]
        · simp [stretch, h3]
      have h3 : ∀ t : ℝ, r = t → ∃ v, c.stretch ⟨l, .range p q, r, n⟩ .window = some v := fun t h => by
        subst h
        by_cases h3 : c.Drops l p
        · have h4 : q ≠ (t : WithTop ℝ) := fun h => hd ⟨h3, h⟩
          simp [stretch, h3, h4]
        · simp [stretch, h3]
      cases q with
      | top =>
        obtain rfl : r = ⊤ := top_le_iff.mp hqr
        have h4 : c.stretch ⟨l, .range p ⊤, ⊤, n⟩ .found = none := by simp [stretch]
        have h5 : c.stretch ⟨l, .range p ⊤, ⊤, n⟩ .window = none := by simp [stretch]
        rw [foundn h4, windown h5]; simp [WindowRow.exactWeight, rowCurve]
      | coe t =>
        obtain ⟨v, hv⟩ := h2 t rfl
        cases r with
        | top =>
          have h5 : c.stretch ⟨l, .range p t, ⊤, n⟩ .window = none := by by_cases h3 : c.Drops l p <;> simp [stretch, h3]
          rw [found v hv, windown h5]; simp [WindowRow.exactWeight, rowCurve]
        | coe t' =>
          obtain ⟨v', hv'⟩ := h3 t' rfl
          rw [found v hv, window v' hv']; simp only [WindowRow.exactWeight, rowCurve]; ring

/-- **Every row's curvature is at least `0`**: after the changes a range has `L ≤ P < Q ≤ R` again, so `z₁ ≤ z₂`, and `χ` rises. -/
lemma rowCurve_nonneg (hg : c.Good) {row : WindowRow} (hr : row.Legal) (hf : c.Fits row) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {w : ℝ} (hw : 0 < w)
    (hpos : ∀ k v, c.stretch row k = some v → c.val ω v.1 < c.val ω v.2) : 0 ≤ c.rowCurve row ω w := by
  classical
  have hp : ∀ k v, c.stretch row k = some v → 0 < c.part row k ω w := fun k v h => by
    simp only [part, h]; exact mul_pos hw (sub_pos.mpr (hpos k v h))
  obtain ⟨l, seen, r, n⟩ := row
  obtain ⟨-, hr⟩ := hr
  cases seen with
  | exact x =>
    cases r with
    | top => simp [rowCurve]
    | coe t => exact chiOf_nonneg (hp .window _ rfl)
  | range p q =>
    obtain ⟨hlp, hpq, hqr⟩ := hr
    change l ≤ p at hlp
    change q ≤ r at hqr
    cases q with
    | top => simp [rowCurve]
    | coe t =>
      cases r with
      | top => simp only [rowCurve]; linarith [chiOf_le_one (c.part ⟨l, .range p t, ⊤, n⟩ .found ω w)]
      | coe t' =>
        simp only [rowCurve]
        have htt : t ≤ t' := WithTop.coe_le_coe.mp hqr
        by_cases hd : c.Drops l p ∧ t = t'
        · obtain ⟨hd, rfl⟩ := hd
          have h1 : ∀ k, c.stretch ⟨l, .range p t, t, n⟩ k = none := fun k => by simp [stretch, hd]
          simp [part, h1]
        · have hfit := hf (by rintro ⟨p', q', h, h', h''⟩; cases h; exact hd ⟨h', WithTop.coe_injective h''⟩) t' rfl
          -- `Q* ≤ R`
          have hQR : c.val ω (c.ending t) ≤ c.val ω (.own t') := by
            rw [ending]
            split_ifs with hV
            · rcases htt.eq_or_lt with rfl | htt
              · exact absurd hV hfit.1
              · exact hfit.2.2 p t hV rfl htt ω hω
            · exact own_le hg hω htt
          rw [sub_nonneg]
          by_cases h3 : c.Drops l p
          · have h4 : t ≠ t' := fun h => hd ⟨h3, h⟩
            have e1 : c.stretch ⟨l, .range p t, t', n⟩ .found = some (.zero, c.ending t) := by simp [stretch, h3, h4]
            have e2 : c.stretch ⟨l, .range p t, t', n⟩ .window = some (.zero, .own t') := by simp [stretch, h3, h4]
            refine chiOf_mono (hp _ _ e1) ?_
            simp only [part, e1, e2]
            exact mul_le_mul_of_nonneg_left (by linarith) hw.le
          · have e2 : c.stretch ⟨l, .range p t, t', n⟩ .window = some (c.start l, .own t') := by simp [stretch, h3]
            cases p with
            | bot =>
              have e1 : c.stretch ⟨l, .range ⊥ t, t', n⟩ .found = some (.zero, c.ending t) := by simp [stretch, h3]
              obtain rfl := le_bot_iff.mp hlp
              refine chiOf_mono (hp _ _ e1) ?_
              simp only [part, e1, e2, start_bot]
              exact mul_le_mul_of_nonneg_left (by linarith) hw.le
            | coe t'' =>
              have e1 : c.stretch ⟨l, .range t'' t, t', n⟩ .found = some (.own t'', c.ending t) := by simp [stretch, h3]
              have hLP := start_le hg hω hlp (not_drops h3 rfl).2.2
              refine chiOf_mono (hp _ _ e1) ?_
              simp only [part, e1, e2]
              exact mul_le_mul_of_nonneg_left (by linarith) hw.le

/-- **The curvature in the scale, row by row**: minus the second derivative of the changed sum in `x` is the sum of the page's list. -/
theorem changed_curve (hg : c.Good) {rows : ι → WindowRow} {V : ι → Set ℝ} (hr : ∀ i, (rows i).Legal) (hf : ∀ i, (c.holding (V i)).Fits (rows i))
    (hC : ∀ i, (c.holding (V i)).Clear (rows i)) (h0 : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω)
    (P : ℝ × ℝ → ℝ) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) {x : ℝ} (hx : 0 < x) :
    -deriv (deriv ((c.toSum V P rows).f ω)) x = ∑ i, (rows i).n * (c.holding (V i)).rowCurve (rows i) ω (x * exp (P ω)) / x ^ 2 ∧ ∀ i, 0 ≤ (rows i).n * (c.holding (V i)).rowCurve (rows i) ω (x * exp (P ω)) / x ^ 2 := by
  classical
  obtain ⟨ω0, hω0, hk0⟩ := h0
  have hw : 0 < x * exp (P ω) := mul_pos hx (exp_pos _)
  have hpos : ∀ i k v, (c.holding (V i)).stretch (rows i) k = some v → c.val ω v.1 < c.val ω v.2 := fun i k v h => (stretch_ok (hg.holding (V i)) (hr i) (hf i) (hC i) ⟨ω0, hω0, hk0 i⟩ h).1 ω hω
  refine ⟨?_, fun i => div_nonneg (mul_nonneg (hr i).1.le (rowCurve_nonneg (hg.holding (V i)) (hr i) (hf i) hω hw fun k v h => by rw [holding_val]; exact hpos i k v h)) (sq_nonneg x)⟩
  rw [CellSum.deriv_scale2 ω hx, ← Finset.sum_div, ← neg_div]
  congr 1
  simp only [← fun i => curve_parts (c := c.holding (V i)) (hr i) hw (fun k v h => by rw [holding_val]; exact hpos i k v h), Finset.sum_add_distrib]
  have e : ∀ j, (c.toSum V P rows).n j * ((c.toSum V P rows).kind j).slope (x * exp ((c.toSum V P rows).ζ j ω)) -
      (c.toSum V P rows).n j * ((c.toSum V P rows).kind j).bend (x * exp ((c.toSum V P rows).ζ j ω)) = (rows j.1).n * (c.holding (V j.1)).partCurve (rows j.1) j.2 ω (x * exp (P ω)) := by
    rintro ⟨i, k⟩
    simp only [toSum, partCurve]
    cases h : (c.holding (V i)).stretch (rows i) k with
    | none => simp
    | some v =>
      simp only [holding_val, exp_add, exp_log (sub_pos.mpr (hpos i k v h)), mul_assoc]
      ring
  have e2 := Finset.sum_congr (rfl : (Finset.univ : Finset (ι × ScaleKind)) = Finset.univ) fun j _ => e j
  rw [Finset.sum_sub_distrib, Fintype.sum_prod_type (f := fun j : ι × ScaleKind => (rows j.1).n * (c.holding (V j.1)).partCurve (rows j.1) j.2 ω (x * exp (P ω)))] at e2
  have e3 : (c.toSum V P rows).N = ∑ i, (rows i).exactWeight := rfl
  rw [e3]
  linarith

/-- **Theorem 11e (b): the changed sum is concave in the scale.** -/
theorem changed_concave (hg : c.Good) {rows : ι → WindowRow} {V : ι → Set ℝ} (hr : ∀ i, (rows i).Legal) (hf : ∀ i, (c.holding (V i)).Fits (rows i))
    (hC : ∀ i, (c.holding (V i)).Clear (rows i)) (h0 : ∃ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω)
    (P : ℝ × ℝ → ℝ) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω) : ConcaveOn ℝ (Ioi 0) ((c.toSum V P rows).f ω) := by
  refine concaveOn_of_deriv2_nonpos (convex_Ioi 0) (fun x hx => (CellSum.hasDeriv_scale (c := c.toSum V P rows) ω hx).continuousAt.continuousWithinAt) ?_ ?_ ?_
  · rw [interior_Ioi]; exact fun x hx => (CellSum.hasDeriv_scale (c := c.toSum V P rows) ω hx).differentiableAt.differentiableWithinAt
  · rw [interior_Ioi]
    intro x hx
    refine (HasDerivAt.congr_of_eventuallyEq (CellSum.hasDeriv_scale2 (c := c.toSum V P rows) ω hx) ?_).differentiableAt.differentiableWithinAt
    filter_upwards [Ioi_mem_nhds (mem_Ioi.mp hx)] with y hy using CellSum.deriv_scale (c := c.toSum V P rows) ω hy
  · rw [interior_Ioi]
    intro x hx
    obtain ⟨h1, h2⟩ := changed_curve hg hr hf hC h0 P hω hx
    have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => h2 i
    change deriv (deriv _) x ≤ 0
    linarith

/-- **Theorem 11e (b), together**: the log-likelihood of every law of the cell is at most the function of Theorem 11d, at the place `x = e^(a - P(ω))` of its scale. So a ceiling of Theorem 11d on
that function is one on the likelihood. -/
theorem chart_le_sum (hg : c.Good) {rows : ι → WindowRow} {V : ι → Set ℝ} (hr : ∀ i, (rows i).Legal) (hf : ∀ i, (c.holding (V i)).Fits (rows i))
    (hC : ∀ i, (c.holding (V i)).Clear (rows i)) (P : ℝ × ℝ → ℝ) {ω : ℝ × ℝ} (hω : ω ∈ c.Ω)
    (hk : ∀ i, c.KnownAt (rows i) ω) (a : ℝ) : chartWindow rows c.m c.u ω.1 a (c.b ω) ≤ (c.toSum V P rows).f ω (exp (a - P ω)) := by
  rw [changed_is_sum hg hr hf hC ⟨ω, hω, hk⟩ P hω (exp_pos _), log_exp, sub_add_cancel]
  exact chart_le_changed hg hr hf hω hk a

/-- **The conditions can hold, and an age can be treated in two ways on one cell**, so that the rows need sets of their own: shapes of 3 or more, offsets from `-2` to `0`, a unit that failed at `3/2` and was seen only
from `-1` on, whose start is one of (c); and one that failed between `-1` and `8/5`, whose `p = -1` is held. -/
theorem passed_can_hold : ∃ (c : WindowCell) (rows : Fin 2 → WindowRow) (V : Fin 2 → Set ℝ), c.Good ∧ (∀ i, (rows i).Legal) ∧ (∀ i, (c.holding (V i)).Fits (rows i)) ∧
    (∀ i, (c.holding (V i)).Clear (rows i)) ∧ (∀ ω ∈ c.Ω, ∀ i, c.KnownAt (rows i) ω) ∧ c.Ω.Nonempty ∧ (c.Reached (-1) ∧ ¬c.PastAll (-1)) ∧ ((rows 0).l = (-1 : ℝ) ∧ -1 ∉ V 0) ∧
    (rows 1).seen = .range ((-1 : ℝ) : WithBot ℝ) ((8 / 5 : ℝ) : WithTop ℝ) ∧ -1 ∈ V 1 := by
  let c : WindowCell := ⟨2, 1, Icc (1 / 4, 1) (1 / 2, 2), fun ω => ω.1 + ω.2, 1 / 4, ∅⟩
  let rows : Fin 2 → WindowRow := ![⟨(-1 : ℝ), .exact (3 / 2), ⊤, 1⟩, ⟨⊥, .range ((-1 : ℝ) : WithBot ℝ) ((8 / 5 : ℝ) : WithTop ℝ), ⊤, 1⟩]
  let V : Fin 2 → Set ℝ := ![∅, {-1}]
  have age : ∀ t, c.age t = t - 2 := fun t => by simp [WindowCell.age, c]
  have hΩ : ∀ ω ∈ c.Ω, 1 / 4 ≤ ω.1 ∧ ω.1 ≤ 1 / 2 ∧ 1 ≤ ω.2 := fun ω hω => ⟨hω.1.1, hω.2.1, hω.1.2⟩
  have lo : ((1 / 4, 1) : ℝ × ℝ) ∈ c.Ω := by constructor <;> constructor <;> norm_num
  have hi : ((1 / 2, 2) : ℝ × ℝ) ∈ c.Ω := by constructor <;> constructor <;> norm_num
  have r1 : c.Reached (-1) := ⟨_, hi, by rw [age]; norm_num⟩
  have p1 : ¬c.PastAll (-1) := fun h => by have := h _ lo; rw [age] at this; norm_num at this
  have notreached : ∀ t : ℝ, 3 / 2 ≤ t → ∀ ω ∈ c.Ω, 0 < 1 + ω.1 * c.age t := fun t ht ω hω => by
    obtain ⟨h1, h2, -⟩ := hΩ ω hω
    rw [age]; nlinarith
  refine ⟨c, rows, V, ⟨one_pos, convex_Icc _ _, contDiff_fst.add contDiff_snd, by norm_num [c], fun ω hω => (hΩ ω hω).1, fun ω hω => ?_, fun ω hω => ?_⟩, ?_, ?_, ?_, ?_, ⟨_, lo⟩, ⟨r1, p1⟩,
    ⟨rfl, notMem_empty (-1 : ℝ)⟩, rfl, rfl⟩
  · obtain ⟨h1, -, h3⟩ := hΩ ω hω; change 0 < ω.1 + ω.2; linarith
  · obtain ⟨h1, -, h3⟩ := hΩ ω hω; change ω.1 ≤ ω.1 + ω.2; linarith
  · intro i; fin_cases i
    · exact ⟨one_pos, WithBot.coe_lt_coe.mpr (by norm_num), le_top⟩
    · refine ⟨one_pos, bot_le, fun a b ha hb => ?_, le_top⟩
      obtain rfl := WithBot.coe_injective ha
      obtain rfl := WithTop.coe_injective hb
      norm_num
  · intro i _ t ht; fin_cases i <;> exact absurd ht (WithTop.top_ne_coe)
  · intro i t ht hR
    obtain ⟨ω, hω, hR⟩ := hR
    have hR : 1 + ω.1 * c.age t ≤ 0 := hR
    fin_cases i
    · rcases ht with h | h | h | ⟨q, h⟩
      · refine .inr (.inr ⟨h, fun ω hω => ?_⟩)
        obtain ⟨h1, h2, h3⟩ := hΩ ω hω; change 2 * ω.1 ≤ ω.1 + ω.2; linarith
      · obtain rfl := WithTop.coe_injective h
        exact absurd (notreached _ le_rfl ω hω) (not_lt.mpr hR)
      · exact absurd h WithTop.top_ne_coe
      · cases h
    · rcases ht with h | h | h | ⟨q, h⟩
      · exact absurd h WithBot.bot_ne_coe
      · obtain rfl := WithTop.coe_injective h
        exact absurd (notreached _ (by norm_num) ω hω) (not_lt.mpr hR)
      · exact absurd h WithTop.top_ne_coe
      · have h2 : ((-1 : ℝ) : WithBot ℝ) = t := by injection h
        exact .inl (WithBot.coe_injective h2).symm
  · intro ω hω i t ht
    fin_cases i <;> obtain rfl := WithTop.coe_injective ht <;> exact notreached _ (by norm_num) ω hω

end WindowCell

end Surpyval.OffsetWindow
