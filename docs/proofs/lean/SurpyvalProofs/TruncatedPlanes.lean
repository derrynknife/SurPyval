import SurpyvalProofs.TruncatedTilt
import SurpyvalProofs.TruncatedRates

/-!
# A plane over each row, on a triangle

**Theorem 17** of `docs/proofs/truncated.rst`: the ceiling that the code puts on the log-likelihood over a triangle of the parameters, for the Gamma, the
Beta, the InverseGaussian (`tilt_below_corner`) and the BirnbaumSaunders (`saunders_below_corner`). It rests on one step for convex functions (`plane_above`): with the
corners `θ j`, any point `θ₀` in place of the centre and the points `θ₀ - τ (θ j - θ₀)` on the other side of it.
-/

open Real Set MeasureTheory

namespace Surpyval.TruncatedPlanes

open TruncatedDefinitions TruncatedTilt TruncatedRates GeneralLogConcave

variable {J : Type*} [Fintype J]

/-- The point beyond the centre `θ₀`, seen from the corner `x`. -/
def beyond (τ : ℝ) (θ₀ x : ℝ × ℝ) : ℝ × ℝ := θ₀ - τ • (x - θ₀)

/-- The value of the plane at the corner `x`: `f` there, less what `g` is at least there. -/
noncomputable def corner (f g : ℝ × ℝ → ℝ) (τ : ℝ) (θ₀ x : ℝ × ℝ) : ℝ := f x - g θ₀ - (g θ₀ - g (beyond τ θ₀ x)) / τ

/-- For convex `f` and `g`, `f - g` is on the triangle at most the plane through those values. -/
lemma plane_above {S S' : Set (ℝ × ℝ)} {f g : ℝ × ℝ → ℝ} (hf : ConvexOn ℝ S f) (hg : ConvexOn ℝ S' g) {τ : ℝ} (h0 : 0 < τ) {θ : J → ℝ × ℝ} {θ₀ : ℝ × ℝ} (h1 : ∀ j, θ j ∈ S)
    (h2 : ∀ j, beyond τ θ₀ (θ j) ∈ S') {t : J → ℝ} (ht : ∀ j, 0 ≤ t j) (hs : ∑ j, t j = 1) (h3 : ∑ j, t j • θ j ∈ S') :
    f (∑ j, t j • θ j) - g (∑ j, t j • θ j) ≤ ∑ j, t j * corner f g τ θ₀ (θ j) := by
  have a1 : f (∑ j, t j • θ j) ≤ ∑ j, t j * f (θ j) := by simpa using hf.map_sum_le (t := Finset.univ) (w := t) (p := θ) (fun j _ => ht j) hs fun j _ => h1 j
  have a2 : g (∑ j, t j • beyond τ θ₀ (θ j)) ≤ ∑ j, t j * g (beyond τ θ₀ (θ j)) := by
    simpa using hg.map_sum_le (t := Finset.univ) (w := t) (p := fun j => beyond τ θ₀ (θ j)) (fun j _ => ht j) hs fun j _ => h2 j
  have m : ∑ j, t j • beyond τ θ₀ (θ j) ∈ S' := hg.1.sum_mem (fun j _ => ht j) hs fun j _ => h2 j
  -- the centre is between the point and the mean of those beyond
  have e : ∑ j, t j • beyond τ θ₀ (θ j) = θ₀ - τ • (∑ j, t j • θ j - θ₀) := by
    have : ∀ j, t j • beyond τ θ₀ (θ j) = t j • ((1 + τ) • θ₀) - τ • (t j • θ j) := fun j => by unfold beyond; module
    rw [Finset.sum_congr rfl fun j _ => this j, Finset.sum_sub_distrib, ← Finset.sum_smul, hs, ← Finset.smul_sum]; module
  have hp : 0 < 1 + τ := by linarith
  have a3 := hg.2 m h3 (show 0 ≤ 1 / (1 + τ) by positivity) (show 0 ≤ τ / (1 + τ) by positivity) (by field_simp)
  have e2 : (1 / (1 + τ)) • ∑ j, t j • beyond τ θ₀ (θ j) + (τ / (1 + τ)) • ∑ j, t j • θ j = θ₀ := by
    rw [e]
    have : (1 / (1 + τ)) • (θ₀ - τ • (∑ j, t j • θ j - θ₀)) + (τ / (1 + τ)) • ∑ j, t j • θ j = ((1 + τ) / (1 + τ)) • θ₀ := by
      rw [div_eq_mul_inv τ, div_eq_mul_inv (1 + τ), one_div]; module
    rw [this, div_self hp.ne', one_smul]
  rw [e2, smul_eq_mul, smul_eq_mul, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, le_div_iff₀ hp, one_mul] at a3
  have e3 : ∑ j, t j * corner f g τ θ₀ (θ j) = ∑ j, t j * f (θ j) - g θ₀ - (g θ₀ - ∑ j, t j * g (beyond τ θ₀ (θ j))) / τ := by
    have : ∀ j, t j * corner f g τ θ₀ (θ j) = t j * f (θ j) - t j * (g θ₀ + g θ₀ / τ) + t j * g (beyond τ θ₀ (θ j)) / τ := fun j => by unfold corner; ring
    rw [Finset.sum_congr rfl fun j _ => this j, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hs, ← Finset.sum_div]; ring
  rw [e3]
  have a4 : g θ₀ + (g θ₀ - ∑ j, t j * g (beyond τ θ₀ (θ j))) / τ ≤ g (∑ j, t j • θ j) := by
    rw [← sub_nonneg]
    have : g (∑ j, t j • θ j) - (g θ₀ + (g θ₀ - ∑ j, t j * g (beyond τ θ₀ (θ j))) / τ) =
        (τ * g (∑ j, t j • θ j) + ∑ j, t j * g (beyond τ θ₀ (θ j)) - g θ₀ * (1 + τ)) / τ := by field_simp; ring
    rw [this]; exact div_nonneg (by linarith) h0.le
  linarith

/-- A sum of planes is highest at a corner. -/
lemma highest_corner {ι : Type*} [Fintype ι] {t : J → ℝ} (ht : ∀ j, 0 ≤ t j) (hs : ∑ j, t j = 1) {n x : ι → ℝ} (hn : ∀ i, 0 ≤ n i) {V : ι → J → ℝ}
    (h : ∀ i, x i ≤ ∑ j, t j * V i j) : ∃ j, ∑ i, n i * x i ≤ ∑ i, n i * V i j := by
  classical
  have h1 : ∑ i, n i * x i ≤ ∑ j, t j * ∑ i, n i * V i j := by
    refine (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (hn i)).trans (le_of_eq ?_)
    simp only [Finset.mul_sum]; rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  by_contra hc
  push Not at hc
  obtain ⟨j, -, hj⟩ : ∃ j ∈ Finset.univ, 0 < t j := Finset.exists_lt_of_sum_lt (by rw [hs]; simp)
  have h2 : ∑ j, t j * ∑ i, n i * V i j < ∑ j, t j * ∑ i, n i * x i :=
    Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (hc j).le (ht j)) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left (hc j) hj⟩
  rw [← Finset.sum_mul, hs, one_mul] at h2
  exact absurd h1 (not_le.mpr h2)

/-! ## The Gamma, the Beta and the InverseGaussian -/

/-- The log of what is seen: of an integral, or `ψ` at a known time. -/
noncomputable def seenLog (T : Tilt) (s : LineSeen) (θ : ℝ × ℝ) : ℝ := log (T.seen θ s)

/-- The parameters at which it is finite. -/
def SeenFinite (T : Tilt) : LineSeen → Set (ℝ × ℝ)
  | .at _ => univ
  | .within p q => T.Finite p q

lemma seenLog_convex (T : Tilt) {s : LineSeen} (h : ∀ p q, s = .within p q → p < q) : ConvexOn ℝ (SeenFinite T s) (seenLog T s) := by
  cases s with
  | «at» y =>
    have e : seenLog T (.at y) = fun θ => T.psi θ y := funext fun θ => log_exp _
    rw [e]
    refine ⟨convex_univ, fun a _ b _ s t _ _ hst => ?_⟩
    exact (psi_line s t y hst).le
  | within p q => exact logMass_convex T (h p q rfl)

/-- **Theorem 17 (a), a row**, of truncated.rst: on the triangle with the corners `θ j` a row, for one unit, is at most the plane whose value at the corner `j` is
`𝒜(E)(θ j) - 𝒜(F)(θ₀) - (𝒜(F)(θ₀) - 𝒜(F)(θ₀ - τ (θ j - θ₀))) / τ`. -/
theorem tilt_row_below_plane (T : Tilt) {row : LineRow} (h : row.Legal) {τ : ℝ} (h0 : 0 < τ) {θ : J → ℝ × ℝ} {θ₀ : ℝ × ℝ} (h1 : ∀ j, θ j ∈ SeenFinite T row.seen)
    (h2 : ∀ j, beyond τ θ₀ (θ j) ∈ T.Finite row.l row.r) (h3 : ∀ j, θ j ∈ T.Finite row.l row.r) {t : J → ℝ} (ht : ∀ j, 0 ≤ t j) (hs : ∑ j, t j = 1) :
    seenLog T row.seen (∑ j, t j • θ j) - log (T.mass (∑ j, t j • θ j) row.l row.r) ≤
      ∑ j, t j * corner (seenLog T row.seen) (fun θ => log (T.mass θ row.l row.r)) τ θ₀ (θ j) := by
  have hw : row.l < row.r ∧ ∀ p q, row.seen = .within p q → p < q := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact ⟨h.2.1.trans_le h.2.2, fun p q e => by simp at e⟩
    | within p q => exact ⟨(h.2.1.trans_lt h.2.2.1).trans_le h.2.2.2, fun p' q' e => by simp only [LineSeen.within.injEq] at e; rw [← e.1, ← e.2]; exact h.2.2.1⟩
  exact plane_above (seenLog_convex T hw.2) (logMass_convex T hw.1) h0 h1 h2 ht hs ((finite_convex T _ _).sum_mem (fun j _ => ht j) hs fun j _ => h3 j)

/-- **Theorem 17 (a)** of truncated.rst: so on the triangle the log-likelihood is at most the highest, over the corners, of the sum of those values. For the Gamma, the
Beta and the InverseGaussian, `T` being any of the three, and wherever the integrals are finite, the edges `u = 0` and `v = 0` included. -/
theorem tilt_below_corner {ι : Type*} [Fintype ι] (T : Tilt) {D : ι → LineRow} (hD : ∀ i, (D i).Legal) {τ : ℝ} (h0 : 0 < τ) {θ : J → ℝ × ℝ} {θ₀ : ℝ × ℝ}
    (h1 : ∀ i j, θ j ∈ SeenFinite T (D i).seen) (h2 : ∀ i j, beyond τ θ₀ (θ j) ∈ T.Finite (D i).l (D i).r) (h3 : ∀ i j, θ j ∈ T.Finite (D i).l (D i).r)
    {t : J → ℝ} (ht : ∀ j, 0 ≤ t j) (hs : ∑ j, t j = 1) :
    ∃ j, T.lik D (∑ j, t j • θ j) ≤ ∑ i, (D i).n * corner (seenLog T (D i).seen) (fun θ => log (T.mass θ (D i).l (D i).r)) τ θ₀ (θ j) :=
  highest_corner ht hs (fun i => (hD i).1.le) fun i => tilt_row_below_plane T (hD i) h0 (h1 i) (h2 i) (h3 i) ht hs

/-! ## The BirnbaumSaunders -/

/-- The place `z` of the log of an age: `u √x - v / √x`, `x = exp y`. -/
noncomputable def place (θ : ℝ × ℝ) (y : ℝ) : ℝ := θ.1 * exp (y / 2) - θ.2 * exp (-(y / 2))

/-- Its slope in `y`. -/
noncomputable def placeSlope (θ : ℝ × ℝ) (y : ℝ) : ℝ := (θ.1 * exp (y / 2) + θ.2 * exp (-(y / 2))) / 2

/-- The chance to have failed by an end. At `v = 0` the half of the failures that is at the age 0 is after `-∞`. -/
noncomputable def saundersUpTo (θ : ℝ × ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (y : ℝ) => normal.F (place θ y)

@[simp] lemma saundersUpTo_bot (θ : ℝ × ℝ) : saundersUpTo θ ⊥ = 0 := rfl
@[simp] lemma saundersUpTo_top (θ : ℝ × ℝ) : saundersUpTo θ ⊤ = 1 := rfl
@[simp] lemma saundersUpTo_coe (θ : ℝ × ℝ) (y : ℝ) : saundersUpTo θ (y : EReal) = normal.F (place θ y) := rfl

noncomputable def saundersChance (θ : ℝ × ℝ) (p q : EReal) : ℝ := saundersUpTo θ q - saundersUpTo θ p

/-- What is seen; the density is that on the log of the age. -/
noncomputable def saundersSeen (θ : ℝ × ℝ) : LineSeen → ℝ
  | .at y => normal.f (place θ y) * placeSlope θ y
  | .within p q => saundersChance θ p q

noncomputable def saundersLik {ι : Type*} [Fintype ι] (D : ι → LineRow) (θ : ℝ × ℝ) : ℝ :=
  ∑ i, (D i).n * (log (saundersSeen θ (D i).seen) - log (saundersChance θ (D i).l (D i).r))

/-- The parameters: neither below 0, and not both 0. -/
def Quadrant : Set (ℝ × ℝ) := {θ | 0 ≤ θ.1 ∧ 0 ≤ θ.2 ∧ 0 < θ.1 + θ.2}

lemma quadrant_convex : Convex ℝ Quadrant := fun x hx y hy s t hs ht hst => by
  obtain ⟨a1, a2, a3⟩ := hx
  obtain ⟨b1, b2, b3⟩ := hy
  refine ⟨by simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; positivity, by simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; positivity, ?_⟩
  simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]
  rcases hs.eq_or_lt with rfl | hs
  · have : t = 1 := by linarith
    subst this; linarith
  · nlinarith [mul_pos hs a3, mul_nonneg ht b3.le]

lemma placeSlope_pos {θ : ℝ × ℝ} (h : θ ∈ Quadrant) (y : ℝ) : 0 < placeSlope θ y := by
  obtain ⟨a1, a2, a3⟩ := h
  have e1 := exp_pos (y / 2)
  have e2 := exp_pos (-(y / 2))
  refine div_pos ?_ two_pos
  rcases a1.eq_or_lt with h | h
  · have : 0 < θ.2 := by linarith
    rw [← h, zero_mul, zero_add]; positivity
  · positivity

lemma hasDeriv_place (θ : ℝ × ℝ) (y : ℝ) : HasDerivAt (place θ) (placeSlope θ y) y := by
  have h := (((hasDerivAt_id y).div_const 2).exp.const_mul θ.1).sub (((hasDerivAt_id y).div_const 2).neg.exp.const_mul θ.2)
  refine h.congr_deriv ?_
  simp only [placeSlope, Pi.neg_apply, id]; ring

lemma place_mono {θ : ℝ × ℝ} (h : θ ∈ Quadrant) : StrictMono (place θ) := strictMono_of_deriv_pos fun y => by rw [(hasDeriv_place θ y).deriv]; exact placeSlope_pos h y

lemma place_line (s t : ℝ) (x y : ℝ × ℝ) (z : ℝ) : place (s • x + t • y) z = s * place x z + t * place y z := by
  simp only [place, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

/-- The log of the chance of a stretch is concave in the parameters. -/
lemma saunders_chance_concave {p q : EReal} (h : p < q) : ConcaveOn ℝ Quadrant fun θ => log (saundersChance θ p q) := by
  have hL := normal_shape
  refine ⟨quadrant_convex, fun x hx y hy s t hs ht hst => ?_⟩
  induction p with
  | top => exact absurd h not_top_lt
  | bot =>
    induction q with
    | bot => exact absurd h (lt_irrefl _)
    | top => simp [saundersChance]
    | coe q =>
      have := hL.log_below_concave.2 (mem_univ (place x q)) (mem_univ (place y q)) hs ht hst
      simpa [saundersChance, place_line] using this
  | coe p =>
    induction q with
    | bot => exact absurd h not_lt_bot
    | top =>
      have := hL.log_above_concave.2 (mem_univ (place x p)) (mem_univ (place y p)) hs ht hst
      simpa [saundersChance, place_line] using this
    | coe q =>
      have hpq := EReal.coe_lt_coe_iff.mp h
      have := hL.log_range_concave.2 (x := (place x p, place x q)) (place_mono hx hpq) (y := (place y p, place y q)) (place_mono hy hpq) hs ht hst
      simpa [saundersChance, place_line] using this

lemma saunders_seen_concave {s : LineSeen} (h : ∀ p q, s = .within p q → p < q) : ConcaveOn ℝ Quadrant fun θ => log (saundersSeen θ s) := by
  cases s with
  | within p q => exact saunders_chance_concave (h p q rfl)
  | «at» z =>
    refine ⟨quadrant_convex, fun x hx y hy s t hs ht hst => ?_⟩
    have e : placeSlope (s • x + t • y) z = s * placeSlope x z + t * placeSlope y z := by
      simp only [placeSlope, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
    have p1 := placeSlope_pos hx z
    have p2 := placeSlope_pos hy z
    have p3 := placeSlope_pos (quadrant_convex hx hy hs ht hst) z
    simp only [saundersSeen, smul_eq_mul]
    rw [log_mul (normal.pos _).ne' p1.ne', log_mul (normal.pos _).ne' p2.ne', log_mul (normal.pos _).ne' p3.ne', e, place_line]
    generalize placeSlope x z = m1 at *
    generalize placeSlope y z = m2 at *
    have a := normal_shape.log_density_concave.2 (mem_univ (place x z)) (mem_univ (place y z)) hs ht hst
    have b := strictConcaveOn_log_Ioi.concaveOn.2 p1 p2 hs ht hst
    simp only [smul_eq_mul] at a b
    linarith

/-- **Theorem 17 (b)** of truncated.rst for one row: what it adds is under the plane through its bounds at the corners. -/
theorem saunders_row_below_plane {row : LineRow} (h : row.Legal) {τ : ℝ} (h0 : 0 < τ) {θ : J → ℝ × ℝ} {θ₀ : ℝ × ℝ} (h1 : ∀ j, θ j ∈ Quadrant) (h2 : ∀ j, beyond τ θ₀ (θ j) ∈ Quadrant) {t : J → ℝ} (ht : ∀ j, 0 ≤ t j)
    (hs : ∑ j, t j = 1) : log (saundersSeen (∑ j, t j • θ j) row.seen) - log (saundersChance (∑ j, t j • θ j) row.l row.r) ≤
      ∑ j, t j * (log (saundersSeen θ₀ row.seen) + (log (saundersSeen θ₀ row.seen) - log (saundersSeen (beyond τ θ₀ (θ j)) row.seen)) / τ - log (saundersChance (θ j) row.l row.r)) := by
  have hw : row.l < row.r ∧ ∀ p q, row.seen = .within p q → p < q := by
    revert h; intro h
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact ⟨h.2.1.trans_le h.2.2, fun p q e => by simp at e⟩
    | within p q => exact ⟨(h.2.1.trans_lt h.2.2.1).trans_le h.2.2.2, fun p' q' e => by simp only [LineSeen.within.injEq] at e; rw [← e.1, ← e.2]; exact h.2.2.1⟩
  have key := plane_above (saunders_chance_concave hw.1).neg (saunders_seen_concave hw.2).neg h0 h1 h2 ht hs (quadrant_convex.sum_mem (fun j _ => ht j) hs fun j _ => h1 j)
  refine le_trans (le_of_eq ?_) (key.trans (le_of_eq (Finset.sum_congr rfl fun j _ => ?_)))
  · simp only [Pi.neg_apply]; ring
  · simp only [corner, Pi.neg_apply]; ring

/-- **Theorem 17 (b)** of truncated.rst: the BirnbaumSaunders. On the triangle the log-likelihood is at most the highest, over the corners, of the sum of
`log P(E)(θ₀) + (log P(E)(θ₀) - log P(E)(θ₀ - τ (θ j - θ₀))) / τ - log P(F)(θ j)`, with the density for a failure at a known time. The edges `u = 0` and `v = 0` are included. -/
theorem saunders_below_corner {ι : Type*} [Fintype ι] {D : ι → LineRow} (hD : ∀ i, (D i).Legal) {τ : ℝ} (h0 : 0 < τ) {θ : J → ℝ × ℝ} {θ₀ : ℝ × ℝ}
    (h1 : ∀ j, θ j ∈ Quadrant) (h2 : ∀ j, beyond τ θ₀ (θ j) ∈ Quadrant) {t : J → ℝ} (ht : ∀ j, 0 ≤ t j) (hs : ∑ j, t j = 1) :
    ∃ j, saundersLik D (∑ j, t j • θ j) ≤ ∑ i, (D i).n * (log (saundersSeen θ₀ (D i).seen) +
      (log (saundersSeen θ₀ (D i).seen) - log (saundersSeen (beyond τ θ₀ (θ j)) (D i).seen)) / τ - log (saundersChance (θ j) (D i).l (D i).r)) := by
  exact highest_corner ht hs (fun i => (hD i).1.le) fun i => saunders_row_below_plane (hD i) h0 h1 h2 ht hs

end Surpyval.TruncatedPlanes

#print axioms Surpyval.TruncatedPlanes.tilt_below_corner
#print axioms Surpyval.TruncatedPlanes.saunders_below_corner
#print axioms Surpyval.TruncatedPlanes.saunders_row_below_plane
