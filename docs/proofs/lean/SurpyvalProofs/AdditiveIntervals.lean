import SurpyvalProofs.AdditiveNoLimit

/-!
# Additive hazards with units found failed, intervals and windows: no upper limit

Theorem A11 of `docs/proofs/additive_distributional.rst`. A row (`LookedRow`) is a failure at a known age, or a unit still running at the age `l` that had failed by `b`; both can be without one. A row can say that its unit is in the data only because it failed in a window
from `l'` to `b'`. The conditions 1 and 2 are `Cancels` and `Helps`, and the theorem for any baseline that gathers at `A` (`GathersEvenly`) is `additive_no_limit_looked`; that for the six laws is `additive_no_limit_laws`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveIntervals

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit

/-! ## The data and the likelihood -/

/-- What is known: the unit failed at the age `x`; or it was still running at `l` (`⊥`: it was not looked at before) and had failed by `b` (`⊤`: nothing more is known). -/
inductive Look where
  | failed (x : ℝ)
  | between (l : WithBot ℝ) (b : WithTop ℝ)

/-- A row: `n` units with the covariates `z`, and the window from `l'` (`⊥`: from the start) to `b'` (`⊤`: without an end). -/
structure LookedRow (p : ℕ) where
  n : ℝ
  z : Fin p → ℝ
  look : Look
  l' : WithBot ℝ
  b' : WithTop ℝ

variable {p : ℕ}

/-- The chance to live past an age, with 1 at `⊥`, for a unit with the cumulative hazard `H`. -/
noncomputable def past (H : ℝ → ℝ) : WithBot ℝ → ℝ
  | ⊥ => 1
  | (l : ℝ) => exp (-H l)

/-- The same with 0 at `⊤`. -/
noncomputable def beyond (H : ℝ → ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (b : ℝ) => exp (-H b)

/-- The cumulative hazard and the hazard of a unit. -/
def LookedRow.cum (r : LookedRow p) (B : Base) (β : Fin p → ℝ) (t : ℝ) : ℝ := B.cum t + t * (β ⬝ᵥ r.z)
def LookedRow.haz (r : LookedRow p) (B : Base) (β : Fin p → ℝ) (t : ℝ) : ℝ := B.haz t + β ⬝ᵥ r.z

/-- The chance of what is known, the density for a failure, and that of the window. -/
noncomputable def LookedRow.seen (r : LookedRow p) (B : Base) (β : Fin p → ℝ) : ℝ :=
  match r.look with
  | .failed x => r.haz B β x * exp (-r.cum B β x)
  | .between l b => past (r.cum B β) l - beyond (r.cum B β) b
noncomputable def LookedRow.window (r : LookedRow p) (B : Base) (β : Fin p → ℝ) : ℝ := past (r.cum B β) r.l' - beyond (r.cum B β) r.b'

/-- The log-likelihood: for each row the log of the chance of what is known, given the window. -/
noncomputable def lookedLik {ι : Type*} [Fintype ι] (D : ι → LookedRow p) (B : Base) (β : Fin p → ℝ) : ℝ :=
  ∑ i, (D i).n * (log ((D i).seen B β) - log ((D i).window B β))

/-- The unit is *alive* at the age `t > 0`: it was seen running then, came under watch then, or failed then. -/
def LookedRow.Alive (r : LookedRow p) (t : ℝ) : Prop :=
  0 < t ∧ (r.l' = t ∨ match r.look with | .failed x => x = t | .between l _ => l = t)

/-- It is *dead* at the age `t`: it had failed by then, or its window ends then. -/
def LookedRow.Dead (r : LookedRow p) (t : ℝ) : Prop := r.b' = t ∨ match r.look with | .failed _ => False | .between _ b => b = t

/-- It was seen at 0: it failed at 0, or was looked at then. -/
def LookedRow.SeenAtZero (r : LookedRow p) : Prop := match r.look with | .failed x => x = 0 | .between l _ => l = (0 : ℝ)

/-- The ages at which the hazard may not be below 0: those of a failure, and those at which the unit was looked at. -/
def LookedRow.LookedAt (r : LookedRow p) (t : ℝ) : Prop := match r.look with | .failed x => x = t | .between l b => l = t ∨ b = t

/-- A row makes sense: a weight above 0, no age below 0, every end above 0 and after its start. -/
structure LookedRow.Legal (r : LookedRow p) : Prop where
  n_pos : 0 < r.n
  start : ∀ t : ℝ, r.l' = t → 0 ≤ t
  end_pos : ∀ t, r.Dead t → 0 < t
  window : ∀ s t : ℝ, r.l' = s → r.b' = t → s < t
  look : match r.look with | .failed x => 0 ≤ x | .between l b => (∀ t : ℝ, l = t → 0 ≤ t) ∧ ∀ s t : ℝ, l = s → b = t → s < t

/-- The log-likelihood is a number, inside the support: no cumulative hazard is below 0 at any age of the row, no hazard at one at which it was looked at, and every chance is above 0. -/
def LookedFinite {ι : Type*} (D : ι → LookedRow p) (B : Base) (β : Fin p → ℝ) : Prop :=
  ∀ i, (∀ t, (D i).Alive t ∨ (D i).Dead t ∨ (t = 0 ∧ ((D i).SeenAtZero ∨ (D i).l' = (0 : ℝ))) → 0 ≤ (D i).cum B β t) ∧ (∀ t, (D i).LookedAt t → 0 ≤ (D i).haz B β t) ∧
    0 < (D i).seen B β ∧ 0 < (D i).window B β

/-! ## The baseline -/

/-- The baseline gathers at `A` along a path, *evenly*: as `GathersAt`, and between two ages after `A`, as far as `ok`, the bound for `x h₀ / H₀` holds at all ages at once. Later than that both still go to infinity. -/
structure GathersEvenly {α : Type*} (l : Filter α) (B : α → Base) (A : ℝ) (ok : ℝ → Prop) : Prop where
  haz_nonneg : ∀ᶠ k in l, ∀ x > 0, 0 ≤ (B k).haz x
  cum_nonneg : ∀ᶠ k in l, ∀ x ≥ 0, 0 ≤ (B k).cum x
  slope : ∀ᶠ k in l, ∀ x > 0, HasDerivAt (B k).cum ((B k).haz x) x
  before : ∀ x > 0, x < A → Tendsto (fun k => (B k).cum x) l (𝓝 0)
  cum_at : ∃ H > 0, Tendsto (fun k => (B k).cum A) l (𝓝 H)
  haz_at : Tendsto (fun k => (B k).haz A) l atTop
  later : ∀ x > A, Tendsto (fun k => (B k).cum x) l atTop ∧ Tendsto (fun k => (B k).haz x) l atTop
  even : ∀ r b, A < r → r ≤ b → ok b → ∃ κ > 1, ∀ᶠ k in l, ∀ x ∈ Icc r b, κ * (B k).cum x ≤ x * (B k).haz x

/-- The cumulative hazard over the age grows between `r` and `b`: at `r` it is at most a share, below 1, of that at `b`. -/
lemma share_grows {B : Base} {r b κ : ℝ} (hr : 0 < r) (hrb : r < b) (hs : ∀ x > 0, HasDerivAt B.cum (B.haz x) x) (h : ∀ x ∈ Icc r b, κ * B.cum x ≤ x * B.haz x) :
    B.cum r / r ≤ (r / b) ^ (κ - 1) * (B.cum b / b) := by
  have hb : 0 < b := hr.trans hrb
  have hd : ∀ x ∈ Icc r b, HasDerivAt (fun x => B.cum x * x ^ (-κ)) (B.haz x * x ^ (-κ) + B.cum x * (-κ * x ^ (-κ - 1))) x := fun x hx =>
    (hs x (hr.trans_le hx.1)).mul (hasDerivAt_rpow_const (Or.inl (hr.trans_le hx.1).ne'))
  have hm : MonotoneOn (fun x => B.cum x * x ^ (-κ)) (Icc r b) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc r b) (fun x hx => (hd x hx).continuousAt.continuousWithinAt) (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    have hx' := interior_subset hx
    have hx0 : 0 < x := hr.trans_le hx'.1
    rw [(hd x hx').deriv, rpow_sub_one hx0.ne']
    have h1 : B.haz x * x ^ (-κ) + B.cum x * (-κ * (x ^ (-κ) / x)) = x ^ (-κ) / x * (x * B.haz x - κ * B.cum x) := by field_simp; ring
    rw [h1]
    exact mul_nonneg (div_nonneg (rpow_nonneg hx0.le _) hx0.le) (sub_nonneg.2 (h x hx'))
  have h1 := hm (left_mem_Icc.2 hrb.le) (right_mem_Icc.2 hrb.le) hrb.le
  simp only at h1
  have e1 : (r / b) ^ (κ - 1) * (B.cum b / b) = B.cum b * b ^ (-κ) * (r ^ κ / r) := by
    rw [div_rpow hr.le hb.le, rpow_sub_one hr.ne', rpow_sub_one hb.ne', rpow_neg hb.le]; field_simp
  have e2 : B.cum r / r = B.cum r * r ^ (-κ) * (r ^ κ / r) := by
    rw [rpow_neg hr.le]
    have := (rpow_pos_of_pos hr κ).ne'
    field_simp
  rw [e1, e2]
  exact mul_le_mul_of_nonneg_right h1 (div_nonneg (rpow_nonneg hr.le _) hr.le)

/-! ## The conditions -/

section Theorem

variable {ι : Type*} [Fintype ι] {D : ι → LookedRow p} {A : ℝ} {R : Finset ℝ} {u : ℝ → Fin p → ℝ} {d : Fin p → ℝ} {ok : ℝ → Prop}

/-- Condition 1 of the page. `R` are the alive ages after `A`. For each there is a `u r` that takes 1 from the units alive at `r`, and moves no unit at another alive age; at a dead age `b < r` it takes nothing, and at one `b ≥ r` at most 1; what all of them take
at a dead age is at most 1 together, and such an age is one that the baseline allows; and none takes from a unit seen at 0. -/
structure Cancels (D : ι → LookedRow p) (A : ℝ) (R : Finset ℝ) (u : ℝ → Fin p → ℝ) (ok : ℝ → Prop) : Prop where
  ages : ∀ r, r ∈ R ↔ A < r ∧ ∃ i, (D i).Alive r
  ok_ages : ∀ r ∈ R, ok r
  at_r : ∀ r ∈ R, ∀ i, (D i).Alive r → u r ⬝ᵥ (D i).z = -1
  off_r : ∀ r ∈ R, ∀ i t, (D i).Alive t → t ≠ r → u r ⬝ᵥ (D i).z = 0
  dead_before : ∀ r ∈ R, ∀ i b, (D i).Dead b → b < r → 0 ≤ u r ⬝ᵥ (D i).z
  dead_after : ∀ r ∈ R, ∀ i b, (D i).Dead b → r ≤ b → -1 ≤ u r ⬝ᵥ (D i).z
  together : ∀ i b, (D i).Dead b → -1 ≤ ∑ r ∈ R, min (u r ⬝ᵥ (D i).z) 0
  ok_dead : ∀ r ∈ R, ∀ i b, (D i).Dead b → u r ⬝ᵥ (D i).z < 0 → ok b
  zero : ∀ r ∈ R, ∀ i, (D i).SeenAtZero → 0 ≤ u r ⬝ᵥ (D i).z

/-- Condition 2 of the page. `d` takes from no unit at an alive age but `A`, nor from one seen at 0; it adds to each failure before `A`, and at each dead age before `A`, or at which some `u r` takes 1 with `r` that age, but for those at which some `u r` adds. -/
structure Helps (D : ι → LookedRow p) (A : ℝ) (R : Finset ℝ) (u : ℝ → Fin p → ℝ) (d : Fin p → ℝ) : Prop where
  alive : ∀ i t, (D i).Alive t → t ≠ A → 0 ≤ d ⬝ᵥ (D i).z
  zero : ∀ i, (D i).SeenAtZero → 0 ≤ d ⬝ᵥ (D i).z
  failed : ∀ i x, (D i).look = .failed x → x < A → 0 < d ⬝ᵥ (D i).z
  dead : ∀ i b, (D i).Dead b → (b < A ∨ (b ∈ R ∧ u b ⬝ᵥ (D i).z = -1)) → (∀ r ∈ R, u r ⬝ᵥ (D i).z ≤ 0) → 0 < d ⬝ᵥ (D i).z

/-- The coefficients along the path. -/
noncomputable def pathOf (R : Finset ℝ) (u : ℝ → Fin p → ℝ) (d : Fin p → ℝ) (B : Base) : Fin p → ℝ := d + ∑ r ∈ R, (B.cum r / r) • u r

lemma pathOf_dot (R : Finset ℝ) (u : ℝ → Fin p → ℝ) (d : Fin p → ℝ) (B : Base) (z : Fin p → ℝ) : pathOf R u d B ⬝ᵥ z = d ⬝ᵥ z + ∑ r ∈ R, B.cum r / r * (u r ⬝ᵥ z) := by
  simp [pathOf, add_dotProduct, sum_dotProduct, smul_dotProduct]

/-! ## The limits at each age -/

variable {α : Type*} {l : Filter α} {B : α → Base} {H : ℝ}

omit [Fintype ι] in
/-- At an alive age the cumulative hazard has a limit, `t d ⬝ᵥ z` and at `A` besides `H`, the baseline's; and the hazard, where the unit was looked at, is not below 0 in the end. -/
lemma at_alive (hB : GathersEvenly l B A ok) (hc : Cancels D A R u ok) (hH : Tendsto (fun k => (B k).cum A) l (𝓝 H)) {i : ι} {t : ℝ} (ht : (D i).Alive t) :
    Tendsto (fun k => (D i).cum (B k) (pathOf R u d (B k)) t) l (𝓝 ((if t = A then H else 0) + t * (d ⬝ᵥ (D i).z))) ∧
      (∀ᶠ k in l, t * (d ⬝ᵥ (D i).z) ≤ (D i).cum (B k) (pathOf R u d (B k)) t) ∧ (t < A → ∀ᶠ k in l, d ⬝ᵥ (D i).z ≤ (D i).haz (B k) (pathOf R u d (B k)) t) ∧ (A ≤ t → Tendsto (fun k => (D i).haz (B k) (pathOf R u d (B k)) t) l atTop) := by
  classical
  have ht0 := ht.1
  by_cases hR : t ∈ R
  · have hAt := ((hc.ages t).1 hR).1
    have hsum : ∀ k, ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ (D i).z) = -((B k).cum t / t) := fun k => by
      rw [Finset.sum_eq_single t (fun r hr hne => by rw [hc.off_r r hr i t ht (Ne.symm hne), mul_zero]) fun h => absurd hR h, hc.at_r t hR i ht]; ring
    have hcum : ∀ k, t * (d ⬝ᵥ (D i).z) = (D i).cum (B k) (pathOf R u d (B k)) t := fun k => by rw [LookedRow.cum, pathOf_dot, hsum]; field_simp; ring
    refine ⟨?_, Eventually.of_forall fun k => (hcum k).le, fun h => absurd hAt h.not_gt, fun _ => ?_⟩
    · rw [ite_eq_right hAt.ne', zero_add]
      exact tendsto_const_nhds.congr hcum
    · obtain ⟨κ, hκ, he⟩ := hB.even t t hAt le_rfl (hc.ok_ages t hR)
      have h1 : Tendsto (fun k => (κ - 1) / t * (B k).cum t + d ⬝ᵥ (D i).z) l atTop :=
        tendsto_atTop_add_const_right _ _ ((hB.later t hAt).1.const_mul_atTop (div_pos (by linarith) ht0))
      refine tendsto_atTop_mono' _ ?_ h1
      filter_upwards [he] with k hk
      have h2 := hk t (left_mem_Icc.2 le_rfl)
      have h3 : κ * (B k).cum t / t ≤ (B k).haz t := by rw [div_le_iff₀ ht0]; linarith
      rw [LookedRow.haz, pathOf_dot, hsum]
      have e : (κ - 1) / t * (B k).cum t = κ * (B k).cum t / t - (B k).cum t / t := by ring
      linarith
  · have hle : t ≤ A := by by_contra h; exact hR ((hc.ages t).2 ⟨not_le.1 h, i, ht⟩)
    have hsum : ∀ k, ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ (D i).z) = 0 := fun k => Finset.sum_eq_zero fun r hr => by
      rw [hc.off_r r hr i t ht fun e => hR (e ▸ hr), mul_zero]
    have hcum : ∀ k, (D i).cum (B k) (pathOf R u d (B k)) t = (B k).cum t + t * (d ⬝ᵥ (D i).z) := fun k => by rw [LookedRow.cum, pathOf_dot, hsum, add_zero]
    have hhaz : ∀ k, (D i).haz (B k) (pathOf R u d (B k)) t = (B k).haz t + d ⬝ᵥ (D i).z := fun k => by rw [LookedRow.haz, pathOf_dot, hsum, add_zero]
    simp only [hcum, hhaz]
    refine ⟨?_, hB.cum_nonneg.mono fun k hk => by linarith [hk t ht0.le], fun _ => ?_, fun h => ?_⟩
    · split_ifs with h
      · rw [h]; exact hH.add_const _
      · exact (hB.before t ht0 (lt_of_le_of_ne hle h)).add_const _
    · filter_upwards [hB.haz_nonneg] with k hk; linarith [hk t ht0]
    · rw [le_antisymm hle h]; exact tendsto_atTop_add_const_right _ _ hB.haz_at

omit [Fintype ι] in
/-- At a dead age: either the cumulative hazard goes to infinity; or it has the limit `b d ⬝ᵥ z > 0`, and `b` is before `A` or a cancelled age; or `b = A` and the limit is `H + A d ⬝ᵥ z`. And the hazard is not below 0 in the end. -/
lemma at_dead (hB : GathersEvenly l B A ok) (hc : Cancels D A R u ok) (hh : Helps D A R u d) (hA : 0 < A) (hH : Tendsto (fun k => (B k).cum A) l (𝓝 H))
    {i : ι} {b : ℝ} (hb : (D i).Dead b) (hb0 : 0 < b) :
    (Tendsto (fun k => (D i).cum (B k) (pathOf R u d (B k)) b) l atTop ∨
      (0 < d ⬝ᵥ (D i).z ∧ (b < A ∨ b ∈ R ∧ u b ⬝ᵥ (D i).z = -1) ∧ Tendsto (fun k => (D i).cum (B k) (pathOf R u d (B k)) b) l (𝓝 (b * (d ⬝ᵥ (D i).z)))) ∨
      (b = A ∧ Tendsto (fun k => (D i).cum (B k) (pathOf R u d (B k)) b) l (𝓝 (H + A * (d ⬝ᵥ (D i).z))))) ∧
    ∀ᶠ k in l, 0 ≤ (D i).haz (B k) (pathOf R u d (B k)) b := by
  classical
  set z := (D i).z with hz
  have hR0 : ∀ r ∈ R, 0 < r := fun r hr => hA.trans ((hc.ages r).1 hr).1
  have hγ : ∀ r ∈ R, Tendsto (fun k => (B k).cum r / r) l atTop := fun r hr => (hB.later r ((hc.ages r).1 hr).1).1.atTop_div_const (hR0 r hr)
  have hcum : ∀ k, (D i).cum (B k) (pathOf R u d (B k)) b = b * ((B k).cum b / b + d ⬝ᵥ z + ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ z)) := fun k => by
    rw [LookedRow.cum, pathOf_dot]; field_simp; ring
  have hhaz : ∀ k, (D i).haz (B k) (pathOf R u d (B k)) b = (B k).haz b + d ⬝ᵥ z + ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ z) := fun k => by
    rw [LookedRow.haz, pathOf_dot]; ring
  simp only [hcum, hhaz]
  have hγ0 : ∀ᶠ k in l, ∀ x ≥ 0, 0 ≤ (B k).cum x := hB.cum_nonneg
  -- a sum of which one term goes to infinity and none is below 0
  have hgrow : ∀ S ⊆ R, (∀ r ∈ S, 0 ≤ u r ⬝ᵥ z) → (∃ r ∈ S, 0 < u r ⬝ᵥ z) → Tendsto (fun k => ∑ r ∈ S, (B k).cum r / r * (u r ⬝ᵥ z)) l atTop := by
    rintro S hS h0 ⟨r, hr, hr0⟩
    refine sum_atTop S (fun r k => (B k).cum r / r * (u r ⬝ᵥ z)) (fun r hr => ⟨0, ?_⟩) hr ((hγ r (hS hr)).atTop_mul_const hr0)
    filter_upwards [hγ0] with k hk using mul_nonneg (div_nonneg (hk r (hR0 r (hS hr)).le) (hR0 r (hS hr)).le) (h0 r hr)
  have hnn : ∀ S ⊆ R, (∀ r ∈ S, 0 ≤ u r ⬝ᵥ z) → ∀ᶠ k in l, 0 ≤ ∑ r ∈ S, (B k).cum r / r * (u r ⬝ᵥ z) := fun S hS h0 => by
    filter_upwards [hγ0] with k hk
    exact Finset.sum_nonneg fun r hr => mul_nonneg (div_nonneg (hk r (hR0 r (hS hr)).le) (hR0 r (hS hr)).le) (h0 r hr)
  rcases le_or_gt b A with hbA | hbA
  · -- no `u` takes anything here
    have h0 : ∀ r ∈ R, 0 ≤ u r ⬝ᵥ z := fun r hr => hc.dead_before r hr i b hb (hbA.trans_lt ((hc.ages r).1 hr).1)
    by_cases hpos : ∃ r ∈ R, 0 < u r ⬝ᵥ z
    · have hg := hgrow R (Finset.Subset.refl R) h0 hpos
      refine ⟨Or.inl ?_, ?_⟩
      · refine Tendsto.const_mul_atTop hb0 (tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_left _ (d ⬝ᵥ z) hg))
        filter_upwards [hγ0] with k hk; linarith [div_nonneg (hk b hb0.le) hb0.le]
      · filter_upwards [hB.haz_nonneg, (tendsto_atTop_add_const_left _ (d ⬝ᵥ z) hg).eventually_ge_atTop 0] with k k1 k2
        linarith [k1 b hb0]
    · push Not at hpos
      have hz0 : ∀ r ∈ R, u r ⬝ᵥ z = 0 := fun r hr => le_antisymm (hpos r hr) (h0 r hr)
      have hs : ∀ k, ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ z) = 0 := fun k => Finset.sum_eq_zero fun r hr => by rw [hz0 r hr, mul_zero]
      simp only [hs, add_zero]
      have e : ∀ k, b * ((B k).cum b / b + d ⬝ᵥ z) = (B k).cum b + b * (d ⬝ᵥ z) := fun k => by field_simp
      simp only [e]
      rcases hbA.eq_or_lt with rfl | hlt
      · exact ⟨Or.inr (Or.inr ⟨rfl, hH.add_const _⟩), (tendsto_atTop_add_const_right _ (d ⬝ᵥ z) hB.haz_at).eventually_ge_atTop 0⟩
      · have hd := hh.dead i b hb (Or.inl hlt) hpos
        refine ⟨Or.inr (Or.inl ⟨hd, Or.inl hlt, ?_⟩), ?_⟩
        · have := (hB.before b hb0 hlt).add_const (b * (d ⬝ᵥ z)); rwa [zero_add] at this
        · filter_upwards [hB.haz_nonneg] with k hk; linarith [hk b hb0]
  · -- after `A`
    have hbig := hB.later b hbA
    have hγb : Tendsto (fun k => (B k).cum b / b) l atTop := hbig.1.atTop_div_const hb0
    by_cases hcan : b ∈ R ∧ u b ⬝ᵥ z = -1
    · -- cancelled: no other takes anything
      obtain ⟨hbR, hb1⟩ := hcan
      have hmin : ∀ r ∈ R.erase b, 0 ≤ u r ⬝ᵥ z := by
        have h1 := hc.together i b hb
        rw [← Finset.add_sum_erase _ _ hbR, hb1, min_eq_left (by norm_num : (-1 : ℝ) ≤ 0)] at h1
        have h2 : ∀ r ∈ R.erase b, min (u r ⬝ᵥ z) 0 ≤ 0 := fun r _ => min_le_right _ _
        have h3 : ∑ r ∈ R.erase b, min (u r ⬝ᵥ z) 0 = 0 := le_antisymm (Finset.sum_nonpos h2) (by linarith)
        intro r hr
        have := (Finset.sum_eq_zero_iff_of_nonpos h2).1 h3 r hr
        exact min_eq_right_iff.1 this
      have hsplit : ∀ k, ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ z) = -((B k).cum b / b) + ∑ r ∈ R.erase b, (B k).cum r / r * (u r ⬝ᵥ z) := fun k => by
        rw [← Finset.add_sum_erase _ _ hbR, hb1]; ring
      simp only [hsplit]
      refine ⟨?_, ?_⟩
      · by_cases hpos : ∃ r ∈ R.erase b, 0 < u r ⬝ᵥ z
        · left
          refine Tendsto.const_mul_atTop hb0 ?_
          refine (tendsto_atTop_add_const_left _ (d ⬝ᵥ z) (hgrow _ (Finset.erase_subset _ _) hmin hpos)).congr fun k => by ring
        · push Not at hpos
          right; left
          have hall : ∀ r ∈ R, u r ⬝ᵥ z ≤ 0 := fun r hr => by
            by_cases e : r = b
            · rw [e, hb1]; norm_num
            · exact hpos r (Finset.mem_erase.2 ⟨e, hr⟩)
          refine ⟨hh.dead i b hb (Or.inr ⟨hbR, hb1⟩) hall, Or.inr ⟨hbR, hb1⟩, tendsto_const_nhds.congr fun k => ?_⟩
          rw [Finset.sum_eq_zero fun r hr => by rw [le_antisymm (hpos r hr) (hmin r hr), mul_zero]]; ring
      · obtain ⟨κ, hκ, he⟩ := hB.even b b hbA le_rfl (hc.ok_ages b hbR)
        have h1 : Tendsto (fun k => (κ - 1) * ((B k).cum b / b) + d ⬝ᵥ z) l atTop := tendsto_atTop_add_const_right _ _ (hγb.const_mul_atTop (by linarith))
        filter_upwards [he, hnn _ (Finset.erase_subset b R) hmin, h1.eventually_ge_atTop 0] with k k1 k2 k3
        have k4 := k1 b (left_mem_Icc.2 le_rfl)
        have k5 : κ * ((B k).cum b / b) ≤ (B k).haz b := by rw [mul_div_assoc', div_le_iff₀ hb0]; linarith
        linarith
    · -- not cancelled
      by_cases hneg : ∃ r ∈ R, u r ⬝ᵥ z < 0
      · obtain ⟨r0, hr0, hr0n⟩ := hneg
        have hokb := hc.ok_dead r0 hr0 i b hb hr0n
        -- the first late age, and a share for all of them before `b`
        have hRb : ∀ r ∈ R, u r ⬝ᵥ z < 0 → r ≤ b := fun r hr h => by
          by_contra hn; exact absurd h (not_lt.2 (hc.dead_before r hr i b hb (not_le.1 hn)))
        obtain ⟨a, ha, hamin⟩ := Finset.exists_min_image R id ⟨r0, hr0⟩
        obtain ⟨κ, hκ, he⟩ := hB.even a b ((hc.ages a).1 ha).1 ((hamin r0 hr0).trans (hRb r0 hr0 hr0n)) hokb
        obtain ⟨θ, hθ0, hθ1, hθ⟩ : ∃ θ, 0 ≤ θ ∧ θ < 1 ∧ ∀ r ∈ R, r < b → (r / b) ^ (κ - 1) ≤ θ := by
          by_cases hne : (R.filter (· < b)).Nonempty
          · obtain ⟨m, hm, hmax⟩ := Finset.exists_max_image _ id hne
            obtain ⟨hmR, hmb⟩ := Finset.mem_filter.1 hm
            have hm0 := hR0 m hmR
            refine ⟨(m / b) ^ (κ - 1), by positivity, rpow_lt_one (by positivity) (by rw [div_lt_one hb0]; exact hmb) (by linarith), fun r hr hrb => ?_⟩
            have := hmax r (Finset.mem_filter.2 ⟨hr, hrb⟩)
            have hr0 := hR0 r hr
            exact rpow_le_rpow (by positivity) (div_le_div_of_nonneg_right this hb0.le) (by linarith)
          · exact ⟨0, le_rfl, zero_lt_one, fun r hr hrb => absurd ⟨r, Finset.mem_filter.2 ⟨hr, hrb⟩⟩ hne⟩
        -- what is taken in all, in units of the baseline's own
        set η := if b ∈ R then -min (u b ⬝ᵥ z) 0 else 0 with hη
        have hη0 : 0 ≤ η := by rw [hη]; split_ifs; exacts [neg_nonneg.2 (min_le_right _ _), le_rfl]
        have hη1 : η < 1 := by
          rw [hη]; split_ifs with h
          · have h1 := hc.dead_after b h i b hb le_rfl
            have h2 : u b ⬝ᵥ z ≠ -1 := fun e => hcan ⟨h, e⟩
            have h3 : -1 < u b ⬝ᵥ z := lt_of_le_of_ne h1 (Ne.symm h2)
            have : -1 < min (u b ⬝ᵥ z) 0 := lt_min h3 (by norm_num)
            linarith
          · norm_num
        have hrest : -(1 - η) ≤ ∑ r ∈ R.filter (· ≠ b), min (u r ⬝ᵥ z) 0 := by
          have h1 := hc.together i b hb
          rw [← Finset.sum_filter_add_sum_filter_not R (· ≠ b)] at h1
          have h2 : ∑ r ∈ R.filter (fun r => ¬ r ≠ b), min (u r ⬝ᵥ z) 0 = -η := by
            rw [hη]
            split_ifs with h
            · have : R.filter (fun r => ¬ r ≠ b) = {b} := by ext r; simp only [Finset.mem_filter, not_not, Finset.mem_singleton]; exact ⟨fun h => h.2, fun e => ⟨e ▸ h, e⟩⟩
              rw [this, Finset.sum_singleton, neg_neg]
            · have : R.filter (fun r => ¬ r ≠ b) = ∅ := Finset.filter_eq_empty_iff.2 fun r hr e => h (by simpa using (not_not.1 e) ▸ hr)
              rw [this, Finset.sum_empty, neg_zero]
          rw [h2] at h1; linarith
        have hmain : ∀ᶠ k in l, -(η + (1 - η) * θ) * ((B k).cum b / b) ≤ ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ z) := by
          filter_upwards [hγ0, hB.slope, he] with k k1 k2 k3
          have hgb : 0 ≤ (B k).cum b / b := div_nonneg (k1 b hb0.le) hb0.le
          have e1 : ∀ r ∈ R.filter (· ≠ b), θ * ((B k).cum b / b) * min (u r ⬝ᵥ z) 0 ≤ (B k).cum r / r * (u r ⬝ᵥ z) := fun r hr => by
            obtain ⟨hr, hne⟩ := Finset.mem_filter.1 hr
            have hgr : 0 ≤ (B k).cum r / r := div_nonneg (k1 r (hR0 r hr).le) (hR0 r hr).le
            rcases le_or_gt 0 (u r ⬝ᵥ z) with h | h
            · rw [min_eq_right h, mul_zero]; exact mul_nonneg hgr h
            · rw [min_eq_left h.le]
              have hrb : r < b := lt_of_le_of_ne (hRb r hr h) hne
              have h1 := share_grows (hR0 r hr) hrb k2 fun x hx => k3 x ⟨(hamin r hr).trans hx.1, hx.2⟩
              have h2 := h1.trans (mul_le_mul_of_nonneg_right (hθ r hr hrb) hgb)
              exact mul_le_mul_of_nonpos_right h2 h.le
          have e2 := Finset.sum_le_sum e1
          rw [← Finset.mul_sum] at e2
          have e3 : -η * ((B k).cum b / b) ≤ ∑ r ∈ R.filter (fun r => ¬ r ≠ b), (B k).cum r / r * (u r ⬝ᵥ z) := by
            rw [hη]
            split_ifs with h
            · have : R.filter (fun r => ¬ r ≠ b) = {b} := by ext r; simp only [Finset.mem_filter, not_not, Finset.mem_singleton]; exact ⟨fun h => h.2, fun e => ⟨e ▸ h, e⟩⟩
              rw [this, Finset.sum_singleton, neg_neg, mul_comm]
              exact mul_le_mul_of_nonneg_left (min_le_left _ _) hgb
            · have : R.filter (fun r => ¬ r ≠ b) = ∅ := Finset.filter_eq_empty_iff.2 fun r hr e => h (by simpa using (not_not.1 e) ▸ hr)
              rw [this, Finset.sum_empty, neg_zero, zero_mul]
          have e4 := mul_le_mul_of_nonneg_left hrest (mul_nonneg hθ0 hgb)
          rw [← Finset.sum_filter_add_sum_filter_not R (· ≠ b)]
          linarith
        have hleft : 0 < 1 - (η + (1 - η) * θ) := by nlinarith
        refine ⟨Or.inl (Tendsto.const_mul_atTop hb0 ?_), ?_⟩
        · refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_right _ (d ⬝ᵥ z) (hγb.const_mul_atTop hleft))
          filter_upwards [hmain] with k hk; linarith
        · have h1 : Tendsto (fun k => (κ - 1) * ((B k).cum b / b) + d ⬝ᵥ z) l atTop := tendsto_atTop_add_const_right _ _ (hγb.const_mul_atTop (by linarith))
          have hab : a ≤ b := (hamin r0 hr0).trans (hRb r0 hr0 hr0n)
          filter_upwards [hmain, he, hγ0, h1.eventually_ge_atTop 0] with k k1 k2 k3 k4
          have k5 := k2 b (right_mem_Icc.2 hab)
          have k6 : κ * ((B k).cum b / b) ≤ (B k).haz b := by rw [mul_div_assoc', div_le_iff₀ hb0]; linarith
          have k7 := mul_nonneg hleft.le (div_nonneg (k3 b hb0.le) hb0.le)
          linarith
      · -- nothing is taken
        push Not at hneg
        refine ⟨Or.inl (Tendsto.const_mul_atTop hb0 ?_), ?_⟩
        · refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_right _ (d ⬝ᵥ z) hγb)
          filter_upwards [hnn R (Finset.Subset.refl R) hneg] with k hk; linarith
        · filter_upwards [hnn R (Finset.Subset.refl R) hneg, (tendsto_atTop_add_const_right _ (d ⬝ᵥ z) hbig.2).eventually_ge_atTop 0] with k k1 k2; linarith

/-! ## Chances -/

/-- Baselines that have a hazard at the age 0: there the cumulative hazard goes to 0. (Asked only if some unit was seen at 0, or came under watch then.) -/
def ZeroGone (l : Filter α) (B : α → Base) : Prop := Tendsto (fun k => (B k).cum 0) l (𝓝 0) ∧ ∀ᶠ k in l, 0 ≤ (B k).haz 0

omit [Fintype ι] in
/-- A range that starts at an alive age, at 0 or without a start, and ends at a dead one or without an end, keeps a chance above some number. And the chance to live to its start is at most 1. -/
lemma chance_stays (hB : GathersEvenly l B A ok) (hc : Cancels D A R u ok) (hh : Helps D A R u d) (hA : 0 < A) (hH : Tendsto (fun k => (B k).cum A) l (𝓝 H)) (hH0 : 0 < H)
    (hsmall : ∀ i, 0 < H + A * (d ⬝ᵥ (D i).z)) {i : ι} {s : WithBot ℝ} {e : WithTop ℝ} (hs : ∀ t : ℝ, s = t → t = 0 ∧ ZeroGone l B ∨ (D i).Alive t) (he : ∀ t : ℝ, e = t → (D i).Dead t ∧ 0 < t)
    (hse : ∀ a b : ℝ, s = a → e = b → a < b) :
    (∃ c > 0, ∀ᶠ k in l, c ≤ past ((D i).cum (B k) (pathOf R u d (B k))) s - beyond ((D i).cum (B k) (pathOf R u d (B k))) e) ∧
      ∀ᶠ k in l, past ((D i).cum (B k) (pathOf R u d (B k))) s - beyond ((D i).cum (B k) (pathOf R u d (B k))) e ≤ 1 := by
  set F := fun k => (D i).cum (B k) (pathOf R u d (B k)) with hF
  -- the start: its chance has a limit `e ^ (-S)`
  obtain ⟨S, hS, hS1, hSle⟩ : ∃ S : ℝ, Tendsto (fun k => past (F k) s) l (𝓝 (exp (-S))) ∧ (S = 0 ∧ (∀ a : ℝ, s = a → a = 0) ∨ ∃ a : ℝ, s = a ∧ (D i).Alive a ∧ S = (if a = A then H else 0) + a * (d ⬝ᵥ (D i).z)) ∧
      ∀ᶠ k in l, past (F k) s ≤ 1 := by
    induction s with
    | bot => exact ⟨0, by simp only [past, neg_zero, exp_zero]; exact tendsto_const_nhds, Or.inl ⟨rfl, fun a h => absurd h WithBot.bot_ne_coe⟩, Eventually.of_forall fun _ => le_rfl⟩
    | coe a =>
      rcases hs a rfl with ⟨rfl, hz⟩ | ha
      · have e0 : ∀ k, F k 0 = (B k).cum 0 := fun k => by simp [hF, LookedRow.cum]
        refine ⟨0, ?_, Or.inl ⟨rfl, fun a h => (WithBot.coe_injective h).symm⟩, ?_⟩
        · simp only [past, e0]; exact (continuous_exp.tendsto _).comp hz.1.neg
        · filter_upwards [hB.cum_nonneg] with k hk
          simp only [past, e0]; exact exp_le_one_iff.2 (neg_nonpos.2 (hk 0 le_rfl))
      · obtain ⟨h1, h2, -, -⟩ := at_alive (d := d) hB hc hH ha
        refine ⟨_, (continuous_exp.tendsto _).comp h1.neg, Or.inr ⟨a, rfl, ha, rfl⟩, ?_⟩
        have h3 : ∀ᶠ k in l, 0 ≤ F k a := by
          by_cases haA : a = A
          · rw [ite_eq_left haA, haA] at h1
            exact ((h1.eventually_const_lt (hsmall i)).mono fun k hk => by rw [hF, haA]; exact hk.le)
          · filter_upwards [h2] with k hk
            exact (mul_nonneg ha.1.le (hh.alive i a ha haA)).trans hk
        filter_upwards [h3] with k hk
        exact exp_le_one_iff.2 (neg_nonpos.2 hk)
  -- the end: its chance has a limit that is less
  obtain ⟨E, hE, hElt⟩ : ∃ E : ℝ, Tendsto (fun k => beyond (F k) e) l (𝓝 E) ∧ E < exp (-S) := by
    induction e with
    | top => exact ⟨0, by simp only [beyond]; exact tendsto_const_nhds, exp_pos _⟩
    | coe b =>
      obtain ⟨hb, hb0⟩ := he b rfl
      have hAlivene : ∀ a : ℝ, s = a → a < b := fun a h => hse a b h rfl
      rcases (at_dead hB hc hh hA hH hb hb0).1 with h | ⟨hd, hkind, h⟩ | ⟨rfl, h⟩
      · exact ⟨0, tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp h), exp_pos _⟩
      · refine ⟨_, (continuous_exp.tendsto _).comp h.neg, exp_lt_exp.2 (neg_lt_neg ?_)⟩
        rcases hS1 with ⟨h0, -⟩ | ⟨a, hsa, ha, hSa⟩
        · rw [h0]; exact mul_pos hb0 hd
        · have hab := hAlivene a hsa
          rcases hkind with hbA | ⟨hbR, hb1⟩
          · rw [hSa, ite_eq_right (hab.trans hbA).ne, zero_add]; exact mul_lt_mul_of_pos_right hab hd
          · have := hc.off_r b hbR i a ha hab.ne
            rw [hb1] at this; norm_num at this
      · refine ⟨_, (continuous_exp.tendsto _).comp h.neg, exp_lt_exp.2 (neg_lt_neg ?_)⟩
        rcases hS1 with ⟨h0, -⟩ | ⟨a, hsa, ha, hSa⟩
        · rw [h0]; exact hsmall i
        · have hab := hAlivene a hsa
          have h1 := hh.alive i a ha hab.ne
          rw [hSa, ite_eq_right hab.ne, zero_add]
          nlinarith [mul_le_mul_of_nonneg_right hab.le h1]
  constructor
  · refine ⟨(exp (-S) - E) / 2, by linarith, ?_⟩
    exact ((hS.sub hE).eventually_const_lt (show (exp (-S) - E) / 2 < exp (-S) - E by linarith)).mono fun k hk => hk.le
  · filter_upwards [hSle] with k hk
    have : 0 ≤ beyond (F k) e := by cases e with | top => exact le_rfl | coe b => exact (exp_pos _).le
    linarith

/-! ## The theorem -/

/-- With a `d` that is small enough. -/
lemma no_limit_small (hB : GathersEvenly l B A ok) (hD : ∀ i, (D i).Legal) (hc : Cancels D A R u ok) (hh : Helps D A R u d) (hA : 0 < A) (hH : Tendsto (fun k => (B k).cum A) l (𝓝 H)) (hH0 : 0 < H)
    (hsmall : ∀ i, 0 < H + A * (d ⬝ᵥ (D i).z)) (hzero : (∃ i, (D i).SeenAtZero ∨ (D i).l' = (0 : ℝ)) → ZeroGone l B) (hlast : ∀ i x, (D i).look = .failed x → x ≤ A) (hat : ∃ i, (D i).look = .failed A) :
    (∀ᶠ k in l, LookedFinite D (B k) (pathOf R u d (B k))) ∧ Tendsto (fun k => lookedLik D (B k) (pathOf R u d (B k))) l atTop := by
  classical
  -- the window of each row
  have hwin : ∀ i, (∃ c > 0, ∀ᶠ k in l, c ≤ (D i).window (B k) (pathOf R u d (B k))) ∧ ∀ᶠ k in l, (D i).window (B k) (pathOf R u d (B k)) ≤ 1 := fun i => by
    refine chance_stays hB hc hh hA hH hH0 hsmall (fun t ht => ?_) (fun t ht => ⟨Or.inl ht, (hD i).end_pos t (Or.inl ht)⟩) (hD i).window
    rcases ((hD i).start t ht).eq_or_lt with h | h
    · exact Or.inl ⟨h.symm, hzero ⟨i, Or.inr (by rw [ht, h])⟩⟩
    · exact Or.inr ⟨h, Or.inl ht⟩
  -- what is known of it, with the log of it
  have hhaz0 : ∀ i, (D i).SeenAtZero → ∀ᶠ k in l, d ⬝ᵥ (D i).z ≤ (D i).haz (B k) (pathOf R u d (B k)) 0 := fun i hi => by
    filter_upwards [(hzero ⟨i, Or.inl hi⟩).2, hB.cum_nonneg] with k k1 k2
    rw [LookedRow.haz, pathOf_dot]
    have : 0 ≤ ∑ r ∈ R, (B k).cum r / r * (u r ⬝ᵥ (D i).z) := Finset.sum_nonneg fun r hr => mul_nonneg (div_nonneg (k2 r (hA.trans ((hc.ages r).1 hr).1).le) (hA.trans ((hc.ages r).1 hr).1).le) (hc.zero r hr i hi)
    linarith
  have hfail : ∀ i x, (D i).look = .failed x → (∃ c, ∀ᶠ k in l, (D i).cum (B k) (pathOf R u d (B k)) x ≤ c) ∧ (x < A → ∃ c > 0, ∀ᶠ k in l, c ≤ (D i).haz (B k) (pathOf R u d (B k)) x) ∧
      (x = A → Tendsto (fun k => (D i).haz (B k) (pathOf R u d (B k)) x) l atTop) := by
    intro i x hx
    have hx0 : 0 ≤ x := by have := (hD i).look; rw [hx] at this; exact this
    rcases hx0.eq_or_lt with h | h
    · subst h
      have hz : (D i).SeenAtZero := by unfold LookedRow.SeenAtZero; rw [hx]
      have e : ∀ k, (D i).cum (B k) (pathOf R u d (B k)) 0 = (B k).cum 0 := fun k => by simp [LookedRow.cum]
      refine ⟨⟨1, ?_⟩, fun h => ⟨_, hh.failed i 0 hx h, hhaz0 i hz⟩, fun h => absurd h hA.ne⟩
      simp only [e]
      exact ((hzero ⟨i, Or.inl hz⟩).1.eventually_lt_const zero_lt_one).mono fun k hk => hk.le
    · have ha : (D i).Alive x := ⟨h, Or.inr (by rw [hx])⟩
      obtain ⟨h1, -, h3, h4⟩ := at_alive (d := d) hB hc hH ha
      exact ⟨⟨_, (h1.eventually_lt_const (lt_add_one _)).mono fun k hk => hk.le⟩, fun hlt => ⟨_, hh.failed i x hx hlt, h3 hlt⟩, fun e => h4 e.ge⟩
  have hseen : ∀ i, ∃ c > 0, ∀ᶠ k in l, c ≤ (D i).seen (B k) (pathOf R u d (B k)) := fun i => by
    unfold LookedRow.seen
    cases hk : (D i).look with
    | failed x =>
      obtain ⟨⟨c, hcum⟩, h1, h2⟩ := hfail i x hk
      obtain ⟨a, ha, h3⟩ : ∃ a > 0, ∀ᶠ k in l, a ≤ (D i).haz (B k) (pathOf R u d (B k)) x := by
        rcases (hlast i x hk).lt_or_eq with h | h
        exacts [h1 h, ⟨1, one_pos, (h2 h).eventually_ge_atTop 1⟩]
      refine ⟨a * exp (-c), by positivity, ?_⟩
      filter_upwards [hcum, h3] with k k1 k2
      exact mul_le_mul k2 (exp_le_exp.2 (neg_le_neg k1)) (exp_pos _).le (ha.le.trans k2)
    | between s e =>
      have hL := (hD i).look
      rw [hk] at hL
      refine (chance_stays hB hc hh hA hH hH0 hsmall (fun t ht => ?_) (fun t ht => ?_) hL.2).1
      · rcases (hL.1 t ht).eq_or_lt with h | h
        · exact Or.inl ⟨h.symm, hzero ⟨i, Or.inl (by unfold LookedRow.SeenAtZero; rw [hk]; simp only; rw [ht, h])⟩⟩
        · exact Or.inr ⟨h, Or.inr (by rw [hk]; exact ht)⟩
      · have hdead : (D i).Dead t := Or.inr (by rw [hk]; exact ht)
        exact ⟨hdead, (hD i).end_pos t hdead⟩
  constructor
  · refine eventually_all.2 fun i => ?_
    -- the ages of a row are few
    have f1 : {t : ℝ | (D i).l' = t}.Finite := Set.Subsingleton.finite fun a ha b hb => WithBot.coe_injective ((show (D i).l' = a from ha).symm.trans hb)
    have f2 : {t : ℝ | (D i).b' = t}.Finite := Set.Subsingleton.finite fun a ha b hb => WithTop.coe_injective ((show (D i).b' = a from ha).symm.trans hb)
    have f3 : {t : ℝ | (D i).LookedAt t}.Finite := by
      unfold LookedRow.LookedAt
      cases (D i).look with
      | failed x => exact (Set.finite_singleton x).subset fun t ht => (show x = t from ht).symm
      | between s e =>
        refine Set.Finite.union (s := {t : ℝ | s = t}) (t := {t : ℝ | e = t}) (Set.Subsingleton.finite fun a ha b hb => WithBot.coe_injective ((show s = a from ha).symm.trans hb))
          (Set.Subsingleton.finite fun a ha b hb => WithTop.coe_injective ((show e = a from ha).symm.trans hb))
    have f4 : {t : ℝ | (D i).Alive t ∨ (D i).Dead t ∨ (t = 0 ∧ ((D i).SeenAtZero ∨ (D i).l' = (0 : ℝ)))}.Finite := by
      refine (((f1.union f2).union f3).union (Set.finite_singleton 0)).subset ?_
      rintro t (⟨-, h | h⟩ | (h | h) | h)
      · exact Or.inl (Or.inl (Or.inl h))
      · refine Or.inl (Or.inr ?_)
        show (D i).LookedAt t
        unfold LookedRow.LookedAt
        cases hk : (D i).look with
        | failed x => rw [hk] at h; exact h
        | between s e => rw [hk] at h; exact Or.inl h
      · exact Or.inl (Or.inl (Or.inr h))
      · refine Or.inl (Or.inr ?_)
        show (D i).LookedAt t
        unfold LookedRow.LookedAt
        cases hk : (D i).look with
        | failed x => rw [hk] at h; exact absurd h id
        | between s e => rw [hk] at h; exact Or.inr h
      · exact Or.inr h.1
    have g1 : ∀ᶠ k in l, ∀ t ∈ {t : ℝ | (D i).Alive t ∨ (D i).Dead t ∨ (t = 0 ∧ ((D i).SeenAtZero ∨ (D i).l' = (0 : ℝ)))}, 0 ≤ (D i).cum (B k) (pathOf R u d (B k)) t := by
      refine (eventually_all_finite f4).2 fun t ht => ?_
      rcases ht with ht | ht | ⟨rfl, -⟩
      · obtain ⟨h1, h2, -, -⟩ := at_alive (d := d) hB hc hH ht
        by_cases htA : t = A
        · rw [ite_eq_left htA] at h1
          exact (h1.eventually_const_lt (by rw [htA]; exact hsmall i)).mono fun k hk => hk.le
        · filter_upwards [h2] with k hk using (mul_nonneg ht.1.le (hh.alive i t ht htA)).trans hk
      · have ht0 := (hD i).end_pos t ht
        rcases (at_dead hB hc hh hA hH ht ht0).1 with h | ⟨hd, -, h⟩ | ⟨-, h⟩
        · exact h.eventually_ge_atTop 0
        · exact (h.eventually_const_lt (mul_pos ht0 hd)).mono fun k hk => hk.le
        · exact (h.eventually_const_lt (hsmall i)).mono fun k hk => hk.le
      · filter_upwards [hB.cum_nonneg] with k hk
        simpa [LookedRow.cum] using hk 0 le_rfl
    have g2 : ∀ᶠ k in l, ∀ t ∈ {t : ℝ | (D i).LookedAt t}, 0 ≤ (D i).haz (B k) (pathOf R u d (B k)) t := by
      refine (eventually_all_finite f3).2 fun t ht => ?_
      -- an age at which it was seen alive
      have alive : (D i).Alive t → ∀ᶠ k in l, 0 ≤ (D i).haz (B k) (pathOf R u d (B k)) t := fun ha => by
        obtain ⟨-, -, h3, h4⟩ := at_alive (d := d) hB hc hH ha
        rcases lt_or_ge t A with h | h
        · filter_upwards [h3 h] with k hk using (hh.alive i t ha h.ne).trans hk
        · exact (h4 h).eventually_ge_atTop 0
      have ht' : (D i).LookedAt t := ht
      unfold LookedRow.LookedAt at ht'
      cases hk : (D i).look with
      | failed x =>
        rw [hk] at ht'
        have ht' : x = t := ht'
        subst ht'
        have hx0 : 0 ≤ x := by have := (hD i).look; rw [hk] at this; exact this
        rcases hx0.eq_or_lt with h | h
        · subst h
          have hz : (D i).SeenAtZero := by unfold LookedRow.SeenAtZero; rw [hk]
          filter_upwards [hhaz0 i hz] with k hk using (hh.zero i hz).trans hk
        · exact alive ⟨h, Or.inr (by rw [hk])⟩
      | between s e =>
        rw [hk] at ht'
        rcases ht' with ht' | ht'
        · have hL := (hD i).look
          rw [hk] at hL
          rcases (hL.1 t ht').eq_or_lt with h | h
          · subst h
            have hz : (D i).SeenAtZero := by unfold LookedRow.SeenAtZero; rw [hk]; exact ht'
            filter_upwards [hhaz0 i hz] with k hk using (hh.zero i hz).trans hk
          · exact alive ⟨h, Or.inr (by rw [hk]; exact ht')⟩
        · have hdead : (D i).Dead t := Or.inr (by rw [hk]; exact ht')
          exact (at_dead hB hc hh hA hH hdead ((hD i).end_pos t hdead)).2
    obtain ⟨c1, hc1, g3⟩ := hseen i
    obtain ⟨⟨c2, hc2, g4⟩, -⟩ := hwin i
    filter_upwards [g1, g2, g3, g4] with k k1 k2 k3 k4 using ⟨k1, k2, hc1.trans_le k3, hc2.trans_le k4⟩
  · obtain ⟨j, hj⟩ := hat
    refine sum_atTop Finset.univ (fun i k => (D i).n * (log ((D i).seen (B k) (pathOf R u d (B k))) - log ((D i).window (B k) (pathOf R u d (B k))))) (fun i _ => ?_) (Finset.mem_univ j) ?_
    · obtain ⟨c1, hc1, g3⟩ := hseen i
      obtain ⟨⟨c2, hc2, g4⟩, g5⟩ := hwin i
      refine ⟨(D i).n * log c1, ?_⟩
      filter_upwards [g3, g4, g5] with k k1 k2 k3
      refine mul_le_mul_of_nonneg_left ?_ (hD i).n_pos.le
      linarith [log_le_log hc1 k1, log_nonpos (hc2.le.trans k2) k3]
    · obtain ⟨⟨c, hcum⟩, -, h2⟩ := hfail j A hj
      obtain ⟨⟨c2, hc2, g4⟩, g5⟩ := hwin j
      have h3 := (tendsto_atTop_add_const_right l (-c) (tendsto_log_atTop.comp (h2 rfl))).const_mul_atTop (hD j).n_pos
      refine tendsto_atTop_mono' _ ?_ h3
      filter_upwards [hcum, g4, g5, (h2 rfl).eventually_gt_atTop 0] with k k1 k2 k3 k4
      refine mul_le_mul_of_nonneg_left ?_ (hD j).n_pos.le
      have e : log ((D j).seen (B k) (pathOf R u d (B k))) = log ((D j).haz (B k) (pathOf R u d (B k)) A) - (D j).cum (B k) (pathOf R u d (B k)) A := by
        simp only [LookedRow.seen, hj]; exact log_density k4
      rw [e]
      simp only [Function.comp]
      linarith [log_nonpos (hc2.le.trans k2) k3]

/-- **Theorem A11** of additive_distributional.rst, for any baseline that gathers evenly at `A`, the last failure at a known age. Under the conditions 1 (`Cancels`) and 2 (`Helps`), the log-likelihood has no upper limit. Rows of every kind, in any windows. -/
theorem additive_no_limit_looked [l.NeBot] (hB : GathersEvenly l B A ok) (hD : ∀ i, (D i).Legal) (hc : Cancels D A R u ok) (hh : Helps D A R u d) (hA : 0 < A)
    (hzero : (∃ i, (D i).SeenAtZero ∨ (D i).l' = (0 : ℝ)) → ZeroGone l B) (hlast : ∀ i x, (D i).look = .failed x → x ≤ A) (hat : ∃ i, (D i).look = .failed A) :
    ∃ β : α → Fin p → ℝ, (∀ᶠ k in l, LookedFinite D (B k) (β k)) ∧ Tendsto (fun k => lookedLik D (B k) (β k)) l atTop := by
  obtain ⟨H, hH, hHt⟩ := hB.cum_at
  -- a small multiple of `d`
  set S := ∑ i, |A * (d ⬝ᵥ (D i).z)| with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun i _ => abs_nonneg _
  set ε := H / 2 / (S + 1) with hε
  have he : 0 < ε := by positivity
  have hsmall : ∀ i, 0 < H + A * ((ε • d) ⬝ᵥ (D i).z) := fun i => by
    have h1 : |A * (d ⬝ᵥ (D i).z)| ≤ S := Finset.single_le_sum (f := fun i => |A * (d ⬝ᵥ (D i).z)|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
    have h2 := neg_abs_le (A * (d ⬝ᵥ (D i).z))
    have h4 : ε * (S + 1) = H / 2 := by rw [hε]; field_simp
    rw [smul_dotProduct, smul_eq_mul]
    nlinarith
  have hh' : Helps D A R u (ε • d) := by
    have e : ∀ i, (ε • d) ⬝ᵥ (D i).z = ε * (d ⬝ᵥ (D i).z) := fun i => by rw [smul_dotProduct, smul_eq_mul]
    exact ⟨fun i t h1 h2 => by rw [e]; exact mul_nonneg he.le (hh.alive i t h1 h2), fun i h => by rw [e]; exact mul_nonneg he.le (hh.zero i h),
      fun i x h1 h2 => by rw [e]; exact mul_pos he (hh.failed i x h1 h2), fun i b h1 h2 h3 => by rw [e]; exact mul_pos he (hh.dead i b h1 h2 h3)⟩
  exact ⟨_, no_limit_small hB hD hc hh' hA hHt hH hsmall hzero hlast hat⟩

end Theorem

end Surpyval.AdditiveIntervals

#print axioms Surpyval.AdditiveIntervals.at_alive
#print axioms Surpyval.AdditiveIntervals.at_dead
#print axioms Surpyval.AdditiveIntervals.additive_no_limit_looked
