import SurpyvalProofs.GeneralBest

/-!
# Ceilings over cells, and what they prove of a fit

Lemmas 1, 2 and 3 (b) and Theorems 1, 3, 4 and 5 of `docs/proofs/truncated_regressions.rst`, for any function `ℓ` of the parameters. What a row
adds, and the ceilings of its parts, are in the files on the three laws.

A *cell* is the set of all `∑ w_j P_j + ∑ w'_j D_j` with weights at least 0, those of the points `P_j` adding up to 1. A *plane* on it is a number for each
point and one for each direction. The parameters are the points with `b > 0`, where `b` is a linear function.
-/

open Set Filter Topology

set_option linter.deprecated false

namespace Surpyval.TruncatedRegressions

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-! ## Cells and planes -/

/-- Some points and some directions. -/
structure Cell (E : Type*) where
  J : ℕ
  K : ℕ
  P : Fin J → E
  D : Fin K → E

/-- The weights of a member. -/
structure Weights (c : Cell E) (w : Fin c.J → ℝ) (w' : Fin c.K → ℝ) : Prop where
  pos : ∀ j, 0 ≤ w j
  pos' : ∀ k, 0 ≤ w' k
  one : ∑ j, w j = 1

/-- The member with these weights. -/
def Cell.at (c : Cell E) (w : Fin c.J → ℝ) (w' : Fin c.K → ℝ) : E := ∑ j, w j • c.P j + ∑ k, w' k • c.D k

/-- All the members. -/
def Cell.set (c : Cell E) : Set E := {θ | ∃ w w', Weights c w w' ∧ θ = c.at w w'}

/-- The plane with the numbers `π` and `π'` is a *ceiling* of `g` at the members of the cell that are in `M`. -/
def IsCeiling (c : Cell E) (M : Set E) (g : E → ℝ) (π : Fin c.J → ℝ) (π' : Fin c.K → ℝ) : Prop :=
  ∀ w w', Weights c w w' → c.at w w' ∈ M → g (c.at w w') ≤ ∑ j, w j * π j + ∑ k, w' k * π' k

variable {c : Cell E} {M : Set E} {g : E → ℝ} {π : Fin c.J → ℝ} {π' : Fin c.K → ℝ}

lemma Cell.convex (c : Cell E) : Convex ℝ c.set := by
  rintro _ ⟨u, u', hu, rfl⟩ _ ⟨v, v', hv, rfl⟩ a b ha hb hab
  refine ⟨fun j => a * u j + b * v j, fun k => a * u' k + b * v' k, ⟨fun j => ?_, fun k => ?_, ?_⟩, ?_⟩
  · have := mul_nonneg ha (hu.pos j); have := mul_nonneg hb (hv.pos j); linarith
  · have := mul_nonneg ha (hu.pos' k); have := mul_nonneg hb (hv.pos' k); linarith
  · rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hu.one, hv.one]; linarith
  · simp only [Cell.at, add_smul, mul_smul, Finset.sum_add_distrib, smul_add, Finset.smul_sum]; abel

lemma Cell.point_mem (c : Cell E) (j : Fin c.J) : c.P j ∈ c.set := by
  refine ⟨Pi.single j 1, 0, ⟨fun i => ?_, fun _ => le_rfl, by simp⟩, by simp [Cell.at, Pi.single_apply, ite_smul]⟩
  by_cases h : i = j
  · rw [h]; simp
  · simp [h]

/-- A move along a direction stays in the cell. -/
lemma Cell.move_mem {θ : E} (h : θ ∈ c.set) (k : Fin c.K) {t : ℝ} (ht : 0 ≤ t) : θ + t • c.D k ∈ c.set := by
  obtain ⟨w, w', hw, rfl⟩ := h
  refine ⟨w, w' + Pi.single k t, ⟨hw.pos, fun i => ?_, hw.one⟩, ?_⟩
  · have : 0 ≤ (Pi.single k t : Fin c.K → ℝ) i := by by_cases h : i = k <;> simp [h, ht]
    exact add_nonneg (hw.pos' i) this
  · simp [Cell.at, add_smul, Finset.sum_add_distrib, Pi.single_apply, ite_smul, add_assoc]

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
/-- **Of a plane**: if none of its slopes is above 0 it is nowhere above its largest value at a point. -/
lemma plane_le {w : Fin c.J → ℝ} {w' : Fin c.K → ℝ} (hw : Weights c w w') (h' : ∀ k, π' k ≤ 0) {T : ℝ} (hT : ∀ j, π j ≤ T) :
    ∑ j, w j * π j + ∑ k, w' k * π' k ≤ T := by
  have a : ∑ j, w j * π j ≤ ∑ j, w j * T := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hT j) (hw.pos j)
  have b : ∑ k, w' k * π' k ≤ 0 := Finset.sum_nonpos fun k _ => mul_nonpos_of_nonneg_of_nonpos (hw.pos' k) (h' k)
  rw [← Finset.sum_mul, hw.one, one_mul] at a; linarith

/-! ## Lemma 1 -/

/-- A concave function is below its tangent plane. -/
lemma concave_le_tangent {S : Set E} {g : E → ℝ} (hg : ConcaveOn ℝ S g) {x y : E} (hx : x ∈ S) (hy : y ∈ S) {G : E →L[ℝ] ℝ} (hd : HasFDerivAt g G x) :
    g y ≤ g x + G (y - x) := by
  have hline : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
  have h2 : HasDerivAt (fun t : ℝ => g (x + t • (y - x))) (G (y - x)) 0 := HasFDerivAt.comp_hasDerivAt (l := g) (0 : ℝ) (by simpa using hd) hline
  have h3 := (hasDerivAt_iff_tendsto_slope_zero.mp h2).mono_left (nhdsWithin_mono (0 : ℝ) (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t (ht : 0 < t) => ht.ne'))
  have h4 : ∀ᶠ t in 𝓝[>] (0 : ℝ), g y - g x ≤ t⁻¹ • (g (x + (0 + t) • (y - x)) - g (x + (0 : ℝ) • (y - x))) := by
    have h5 : ∀ᶠ t in 𝓝[>] (0 : ℝ), t < 1 := (eventually_lt_nhds one_pos).filter_mono nhdsWithin_le_nhds
    filter_upwards [self_mem_nhdsWithin, h5] with t (h0 : 0 < t) h1
    have k := hg.2 hx hy (sub_nonneg.2 h1.le) h0.le (sub_add_cancel 1 t)
    have e : (1 - t) • x + t • y = x + t • (y - x) := by module
    rw [e] at k; simp only [smul_eq_mul] at k
    rw [zero_add, zero_smul, add_zero, smul_eq_mul, le_inv_mul_iff₀ h0]; linarith
  have := ge_of_tendsto h3 h4
  linarith

/-- **Lemma 1** of truncated_regressions.rst. The tangent plane of a concave function, at a point in the cell or not, is a ceiling. -/
theorem tangent_is_ceiling {S : Set E} (hg : ConcaveOn ℝ S g) (hS : c.set ∩ M ⊆ S) {θ0 : E} (h0 : θ0 ∈ S) {G : E →L[ℝ] ℝ} (hd : HasFDerivAt g G θ0) :
    IsCeiling c M g (fun j => g θ0 + G (c.P j - θ0)) fun k => G (c.D k) := by
  intro w w' hw hM
  refine (concave_le_tangent hg h0 (hS ⟨⟨w, w', hw, rfl⟩, hM⟩) hd).trans (le_of_eq ?_)
  have e1 : ∑ j, w j * (g θ0 + G (c.P j - θ0)) = g θ0 + ∑ j, w j * G (c.P j) - G θ0 := by
    have : ∀ j, w j * (g θ0 + G (c.P j - θ0)) = w j * (g θ0 - G θ0) + w j * G (c.P j) := fun j => by rw [map_sub]; ring
    simp only [this]; rw [Finset.sum_add_distrib, ← Finset.sum_mul, hw.one]; ring
  rw [e1, map_sub, Cell.at, map_add, map_sum, map_sum]
  simp only [map_smul, smul_eq_mul]; ring

/-! ## Lemma 2 -/

/-- The steepest slope of `g` along `d`, on the cell: `s = lim g(θ + t d) / t` from every point of `C`. -/
def IsSteepest (C : Set E) (g : E → ℝ) (d : E) (s : ℝ) : Prop := ∀ θ ∈ C, Tendsto (fun t : ℝ => g (θ + t • d) / t) atTop (𝓝 s)

/-- The bound that the steepest slope gives. -/
lemma le_steepest {C : Set E} (hg : ConvexOn ℝ C g) (hl : LowerSemicontinuousOn g C) {d p θ : E} (hC : ∀ θ ∈ C, ∀ t : ℝ, 0 ≤ t → θ + t • d ∈ C)
    (hp : p ∈ C) (hθ : θ ∈ C) {s : ℝ} (hs : Tendsto (fun t : ℝ => g (p + t • d) / t) atTop (𝓝 s)) {t : ℝ} (ht : 0 ≤ t) : g (θ + t • d) ≤ g θ + t * s := by
  rcases ht.eq_or_lt with rfl | ht
  · simp
  -- points of the cell that tend to `θ + t d`, on the way from `θ` to `p + u d`
  let q : ℝ → E := fun u => (1 - t / u) • θ + (t / u) • (p + u • d)
  have tu : Tendsto (fun u : ℝ => t / u) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  have eq : ∀ᶠ u : ℝ in atTop, q u = θ + t • d + (t / u) • (p - θ) := by
    filter_upwards [eventually_gt_atTop 0] with u hu
    have : (t / u) • u • d = t • d := by rw [smul_smul]; congr 1; field_simp
    simp only [q, smul_add, this, sub_smul, one_smul, smul_sub]; abel
  have lim : Tendsto q atTop (𝓝 (θ + t • d)) := by
    have a : Tendsto (fun u : ℝ => θ + t • d + (t / u) • (p - θ)) atTop (𝓝 (θ + t • d + (0 : ℝ) • (p - θ))) := tendsto_const_nhds.add (tu.smul_const _)
    rw [zero_smul, add_zero] at a
    exact a.congr' (eq.mono fun u hu => hu.symm)
  have big : ∀ᶠ u : ℝ in atTop, 0 < u ∧ t / u ≤ 1 := by
    filter_upwards [eventually_ge_atTop t, eventually_gt_atTop 0] with u h1 h2 using ⟨h2, (div_le_one h2).2 h1⟩
  have mem : ∀ᶠ u in atTop, q u ∈ C := big.mono fun u hu =>
    hg.1 hθ (hC p hp u hu.1.le) (sub_nonneg.2 hu.2) (div_nonneg ht.le hu.1.le) (sub_add_cancel _ _)
  have bound : ∀ᶠ u in atTop, g (q u) ≤ (1 - t / u) * g θ + t * (g (p + u • d) / u) := big.mono fun u hu => by
    have := hg.2 hθ (hC p hp u hu.1.le) (sub_nonneg.2 hu.2) (div_nonneg ht.le hu.1.le) (sub_add_cancel _ _)
    simp only [smul_eq_mul] at this
    exact this.trans (le_of_eq (by ring))
  have right : Tendsto (fun u => (1 - t / u) * g θ + t * (g (p + u • d) / u)) atTop (𝓝 ((1 - 0) * g θ + t * s)) :=
    ((tendsto_const_nhds.sub tu).mul_const _).add (hs.const_mul t)
  rw [sub_zero, one_mul] at right
  by_contra hlt
  obtain ⟨y, h1, h2⟩ := exists_between (not_le.1 hlt)
  have a := (tendsto_nhdsWithin_iff.2 ⟨lim, mem⟩).eventually (hl _ (hC θ hθ t ht.le) y h2)
  obtain ⟨u, ha, hb, hc⟩ := (a.and (bound.and (right.eventually (gt_mem_nhds h1)))).exists
  linarith

/-- **Lemma 2**, first half: the steepest slope does not depend on the point. -/
theorem steepest_everywhere {C : Set E} (hg : ConvexOn ℝ C g) (hl : LowerSemicontinuousOn g C) {d p : E} (hC : ∀ θ ∈ C, ∀ t : ℝ, 0 ≤ t → θ + t • d ∈ C)
    (hp : p ∈ C) {s : ℝ} (hs : Tendsto (fun t : ℝ => g (p + t • d) / t) atTop (𝓝 s)) : IsSteepest C g d s := by
  intro θ hθ
  -- above: by the bound; below: by the bound from `θ` to `p`
  have up : Tendsto (fun t : ℝ => (g θ + t * s) / t) atTop (𝓝 s) := by
    have a : Tendsto (fun t : ℝ => g θ / t + s) atTop (𝓝 (0 + s)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const s
    rw [zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht; field_simp
  refine tendsto_order.2 ⟨fun y hy => ?_, fun y hy => ?_⟩
  · -- if the slope from `θ` were at or below `y < s` again and again, that from `p` would be too
    by_contra hno
    have often : ∃ᶠ t : ℝ in atTop, g (θ + t • d) / t ≤ y := by
      rw [Filter.not_eventually] at hno; exact hno.mono fun t h => not_lt.1 h
    -- the slope of a convex function along a line rises
    have rise : ∀ u, 0 < u → g (θ + u • d) ≤ g θ + u * y := fun u hu => by
      have ev : ∃ᶠ t : ℝ in atTop, g (θ + u • d) ≤ g θ - u / t * g θ + u * y := by
        refine (often.and_eventually (eventually_ge_atTop u)).mono fun t ⟨h1, h2⟩ => ?_
        have ht : 0 < t := hu.trans_le h2
        have k := hg.2 hθ (hC θ hθ t ht.le) (sub_nonneg.2 ((div_le_one ht).2 h2)) (div_nonneg hu.le ht.le) (sub_add_cancel 1 (u / t))
        have e : (1 - u / t) • θ + (u / t) • (θ + t • d) = θ + u • d := by
          have : (u / t) • t • d = u • d := by rw [smul_smul]; congr 1; field_simp
          rw [smul_add, this, sub_smul, one_smul]; abel
        rw [e] at k; simp only [smul_eq_mul] at k
        rw [div_le_iff₀ ht] at h1
        have : u / t * g (θ + t • d) ≤ u / t * (y * t) := mul_le_mul_of_nonneg_left h1 (div_nonneg hu.le ht.le)
        have e2 : u / t * (y * t) = u * y := by field_simp
        linarith
      have lim : Tendsto (fun t : ℝ => g θ - u / t * g θ + u * y) atTop (𝓝 (g θ - 0 * g θ + u * y)) :=
        (tendsto_const_nhds.sub ((tendsto_const_nhds.div_atTop tendsto_id).mul_const _)).add_const _
      rw [zero_mul, sub_zero] at lim
      by_contra hlt
      obtain ⟨t, h1, h2⟩ := (ev.and_eventually (lim.eventually (gt_mem_nhds (not_le.1 hlt)))).exists
      linarith
    -- so the limit from `θ` is some `s' ≤ y`, and the bound for `p` with it gives `s ≤ y`
    have bdd : ∀ u, 0 < u → g (p + u • d) ≤ g p + u * y := fun u hu => by
      let q : ℝ → E := fun v => (1 - u / v) • p + (u / v) • (θ + v • d)
      have tu : Tendsto (fun v : ℝ => u / v) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
      have lim : Tendsto q atTop (𝓝 (p + u • d)) := by
        have a : Tendsto (fun v : ℝ => p + u • d + (u / v) • (θ - p)) atTop (𝓝 (p + u • d + (0 : ℝ) • (θ - p))) := tendsto_const_nhds.add (tu.smul_const _)
        rw [zero_smul, add_zero] at a
        refine a.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with v hv
        have : (u / v) • v • d = u • d := by rw [smul_smul]; congr 1; field_simp
        simp only [q, smul_add, this, sub_smul, one_smul, smul_sub]; abel
      have big : ∀ᶠ v : ℝ in atTop, 0 < v ∧ u / v ≤ 1 := by
        filter_upwards [eventually_ge_atTop u, eventually_gt_atTop 0] with v h1 h2 using ⟨h2, (div_le_one h2).2 h1⟩
      have mem : ∀ᶠ v in atTop, q v ∈ C := big.mono fun v hv =>
        hg.1 hp (hC θ hθ v hv.1.le) (sub_nonneg.2 hv.2) (div_nonneg hu.le hv.1.le) (sub_add_cancel _ _)
      have bound : ∀ᶠ v in atTop, g (q v) ≤ (1 - u / v) * g p + (u / v * g θ + u * y) := big.mono fun v hv => by
        have k := hg.2 hp (hC θ hθ v hv.1.le) (sub_nonneg.2 hv.2) (div_nonneg hu.le hv.1.le) (sub_add_cancel _ _)
        simp only [smul_eq_mul] at k
        have := mul_le_mul_of_nonneg_left (rise v hv.1) (div_nonneg hu.le hv.1.le)
        have hv0 := hv.1.ne'
        have e2 : u / v * (g θ + v * y) = u / v * g θ + u * y := by field_simp
        exact k.trans (by linarith)
      have right : Tendsto (fun v => (1 - u / v) * g p + (u / v * g θ + u * y)) atTop (𝓝 ((1 - 0) * g p + (0 * g θ + u * y))) :=
        ((tendsto_const_nhds.sub tu).mul_const _).add ((tu.mul_const _).add_const _)
      rw [sub_zero, one_mul, zero_mul, zero_add] at right
      by_contra hlt
      obtain ⟨x, h1, h2⟩ := exists_between (not_le.1 hlt)
      have a := (tendsto_nhdsWithin_iff.2 ⟨lim, mem⟩).eventually (hl _ (hC p hp u hu.le) x h2)
      obtain ⟨v, ha, hb, hc⟩ := (a.and (bound.and (right.eventually (gt_mem_nhds h1)))).exists
      linarith
    have upy : Tendsto (fun t : ℝ => g p / t + y) atTop (𝓝 (0 + y)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const y
    rw [zero_add] at upy
    have := le_of_tendsto_of_tendsto hs upy (by
      filter_upwards [eventually_gt_atTop 0] with t ht
      rw [div_add' _ _ _ ht.ne']
      exact div_le_div_of_nonneg_right ((bdd t ht).trans (by rw [mul_comm y t])) ht.le)
    linarith
  · filter_upwards [up.eventually (gt_mem_nhds hy), eventually_gt_atTop 0] with t h1 h2
    exact (div_le_div_of_nonneg_right (le_steepest hg hl hC hp hθ hs h2.le) h2.le).trans_lt h1

/-- **Lemma 2** of truncated_regressions.rst. For a function that is convex and closed on the cell, its values at the points and its steepest slopes along the
directions are a ceiling. (Each steepest slope need be known from one point only: `steepest_everywhere`.) -/
theorem corners_are_ceiling (hg : ConvexOn ℝ c.set g) (hl : LowerSemicontinuousOn g c.set) {s : Fin c.K → ℝ}
    (hs : ∀ k, ∃ p ∈ c.set, Tendsto (fun t : ℝ => g (p + t • c.D k) / t) atTop (𝓝 (s k))) : IsCeiling c univ g (fun j => g (c.P j)) s := by
  intro w w' hw _
  have pt : ∑ j, w j • c.P j ∈ c.set := ⟨w, 0, ⟨hw.pos, fun _ => le_rfl, hw.one⟩, by simp [Cell.at]⟩
  have base : g (∑ j, w j • c.P j) ≤ ∑ j, w j * g (c.P j) := by
    simpa using hg.map_sum_le (t := Finset.univ) (fun j _ => hw.pos j) hw.one fun j _ => c.point_mem j
  -- the directions one after the other
  have key : ∀ S : Finset (Fin c.K), ∑ j, w j • c.P j + ∑ k ∈ S, w' k • c.D k ∈ c.set ∧
      g (∑ j, w j • c.P j + ∑ k ∈ S, w' k • c.D k) ≤ ∑ j, w j * g (c.P j) + ∑ k ∈ S, w' k * s k := by
    classical
    intro S
    induction S using Finset.induction_on with
    | empty => simpa using ⟨pt, base⟩
    | insert k S hk ih =>
      obtain ⟨p, hp, hs⟩ := hs k
      have e : ∑ j, w j • c.P j + ∑ i ∈ insert k S, w' i • c.D i = ∑ j, w j • c.P j + ∑ i ∈ S, w' i • c.D i + w' k • c.D k := by
        rw [Finset.sum_insert hk]; abel
      rw [e, Finset.sum_insert hk]
      refine ⟨Cell.move_mem ih.1 k (hw.pos' k), ?_⟩
      have := le_steepest hg hl (fun θ hθ t ht => Cell.move_mem hθ k ht) hp ih.1 hs (hw.pos' k)
      linarith [ih.2]
  exact (key Finset.univ).2

/-! ## Lemma 3 (b) and Theorem 1 -/

/-- **Lemma 3 (b)** of truncated_regressions.rst. If two planes are ceilings, so is any mix of them. -/
theorem mix_is_ceiling {ρ : Fin c.J → ℝ} {ρ' : Fin c.K → ℝ} (h1 : IsCeiling c M g π π') (h2 : IsCeiling c M g ρ ρ') {a : ℝ} (h0 : 0 ≤ a) (ha : a ≤ 1) :
    IsCeiling c M g (fun j => a * π j + (1 - a) * ρ j) fun k => a * π' k + (1 - a) * ρ' k := by
  intro w w' hw hM
  have k1 := mul_le_mul_of_nonneg_left (h1 w w' hw hM) h0
  have k2 := mul_le_mul_of_nonneg_left (h2 w w' hw hM) (sub_nonneg.2 ha)
  have e : ∑ j, w j * (a * π j + (1 - a) * ρ j) + ∑ k, w' k * (a * π' k + (1 - a) * ρ' k) =
      a * (∑ j, w j * π j + ∑ k, w' k * π' k) + (1 - a) * (∑ j, w j * ρ j + ∑ k, w' k * ρ' k) := by
    simp only [mul_add, Finset.mul_sum, Finset.sum_add_distrib]
    have : ∀ (n : ℕ) (x y : Fin n → ℝ) (z : ℝ), ∑ j, x j * (z * y j) = ∑ j, z * (x j * y j) := fun n x y z => Finset.sum_congr rfl fun j _ => by ring
    simp only [this]; ring
  rw [e]; linarith

/-- Ceilings add, and a weight above 0 may be put before them. -/
theorem sum_is_ceiling {ι : Type*} (s : Finset ι) {n : ι → ℝ} (hn : ∀ i ∈ s, 0 ≤ n i) {g : ι → E → ℝ} {π : ι → Fin c.J → ℝ} {π' : ι → Fin c.K → ℝ}
    (h : ∀ i ∈ s, IsCeiling c M (g i) (π i) (π' i)) :
    IsCeiling c M (fun θ => ∑ i ∈ s, n i * g i θ) (fun j => ∑ i ∈ s, n i * π i j) fun k => ∑ i ∈ s, n i * π' i k := by
  intro w w' hw hM
  refine (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (h i hi w w' hw hM) (hn i hi)).trans (le_of_eq ?_)
  simp only [mul_add, Finset.mul_sum, Finset.sum_add_distrib]
  rw [Finset.sum_comm, Finset.sum_comm (s := s) (t := Finset.univ (α := Fin c.K))]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- **Theorem 1**, the second half: with no slope above 0 the function is nowhere on the cell above the plane's largest value at a point. -/
theorem le_of_ceiling (h : IsCeiling c M g π π') (h' : ∀ k, π' k ≤ 0) {T : ℝ} (hT : ∀ j, π j ≤ T) {θ : E} (hθ : θ ∈ c.set) (hM : θ ∈ M) : g θ ≤ T := by
  obtain ⟨w, w', hw, rfl⟩ := hθ
  exact (h w w' hw hM).trans (plane_le hw h' hT)

/-! ## Theorem 3 -/

/-- **Theorem 3** of truncated_regressions.rst, the first half: if along every line in a convex set the second slope of `ℓ` is at most that of a quadratic form `N`
that is below 0 in every direction, `ℓ` is strictly concave there. -/
theorem concave_next_to_fit {S : Set E} (hS : Convex ℝ S) {ℓ : E → ℝ} {N : E → ℝ} (hN : ∀ d, d ≠ 0 → N d < 0) {d1 d2 : E → E → ℝ}
    (h1 : ∀ θ ∈ S, ∀ d, HasDerivAt (fun t : ℝ => ℓ (θ + t • d)) (d1 θ d) 0) (h2 : ∀ θ ∈ S, ∀ d, HasDerivAt (fun t : ℝ => d1 (θ + t • d) d) (d2 θ d) 0)
    (hab : ∀ θ ∈ S, ∀ d, d2 θ d ≤ N d) : StrictConcaveOn ℝ S ℓ := by
  refine GeneralBest.strictConcaveOn_of_lines hS fun x hx y hy hne => ⟨fun t => d1 (x + t • (y - x)) (y - x), fun t => d2 (x + t • (y - x)) (y - x), fun t ht => ?_⟩
  have mem : x + t • (y - x) ∈ S := by
    have := hS hx hy (sub_nonneg.2 ht.2) ht.1 (sub_add_cancel 1 t)
    convert this using 1; module
  have shift : ∀ f : E → ℝ, ∀ s, HasDerivAt (fun u : ℝ => f (x + t • (y - x) + u • (y - x))) s 0 → HasDerivAt (fun u : ℝ => f (x + u • (y - x))) s t := fun f s h => by
    have a : HasDerivAt (fun u : ℝ => u - t) 1 t := (hasDerivAt_id t).sub_const t
    have b := HasDerivAt.comp (h₂ := fun u : ℝ => f (x + t • (y - x) + u • (y - x))) t (by rw [sub_self]; exact h) a
    rw [mul_one] at b
    refine b.congr_of_eventuallyEq (Eventually.of_forall fun u => ?_)
    simp only [Function.comp_apply]; congr 1; module
  exact ⟨shift ℓ _ (h1 _ mem _), shift (fun θ => d1 θ (y - x)) _ (h2 _ mem _), (hab _ mem _).trans_lt (hN _ (sub_ne_zero.2 hne.symm))⟩

/-- **Theorem 3**, the second half: a mix of tangent planes whose slopes cancel is a number that a concave function does not exceed. -/
theorem tangent_mix_bound {S : Set E} {ℓ : E → ℝ} (hc : ConcaveOn ℝ S ℓ) {ι : Type*} (s : Finset ι) {a : ι → ℝ} (ha : ∀ i ∈ s, 0 ≤ a i) (one : ∑ i ∈ s, a i = 1)
    {x : ι → E} (hx : ∀ i ∈ s, x i ∈ S) {G : ι → E →L[ℝ] ℝ} (hd : ∀ i ∈ s, HasFDerivAt ℓ (G i) (x i)) (h0 : ∑ i ∈ s, a i • G i = 0) {θ : E} (hθ : θ ∈ S) :
    ℓ θ ≤ ∑ i ∈ s, a i * (ℓ (x i) - G i (x i)) := by
  have k : ∑ i ∈ s, a i * ℓ θ ≤ ∑ i ∈ s, a i * (ℓ (x i) + G i (θ - x i)) := Finset.sum_le_sum fun i hi =>
    mul_le_mul_of_nonneg_left (concave_le_tangent hc (hx i hi) hθ (hd i hi)) (ha i hi)
  rw [← Finset.sum_mul, one, one_mul] at k
  refine k.trans (le_of_eq ?_)
  have e : ∑ i ∈ s, a i * G i θ = 0 := by
    have := DFunLike.congr_fun h0 θ
    simpa using this
  have : ∀ i, a i * (ℓ (x i) + G i (θ - x i)) = a i * (ℓ (x i) - G i (x i)) + a i * G i θ := fun i => by rw [map_sub]; ring
  simp only [this]; rw [Finset.sum_add_distrib, e, add_zero]

/-! ## Theorems 4 and 5 -/

/-- The parameters: `b > 0`. -/
def Members (b : E →L[ℝ] ℝ) : Set E := {θ | 0 < b θ}

lemma Cell.compact_of_no_direction (c : Cell E) (h : c.K = 0) : IsCompact c.set := by
  have e : c.set = (fun w : Fin c.J → ℝ => ∑ j, w j • c.P j) '' stdSimplex ℝ (Fin c.J) := by
    ext θ; constructor
    · rintro ⟨w, w', hw, rfl⟩
      refine ⟨w, ⟨hw.pos, hw.one⟩, ?_⟩
      have : IsEmpty (Fin c.K) := by rw [h]; infer_instance
      simp [Cell.at]
    · rintro ⟨w, ⟨h1, h2⟩, rfl⟩
      exact ⟨w, 0, ⟨h1, fun _ => le_rfl, h2⟩, by simp [Cell.at]⟩
  rw [e]
  exact (isCompact_stdSimplex ℝ (Fin c.J)).image (by fun_prop)

/-- The cells without a direction and with `b > 0` at every point are in `b > 0`. -/
lemma Cell.sub_members (c : Cell E) (h : c.K = 0) {b : E →L[ℝ] ℝ} (hb : ∀ j, 0 < b (c.P j)) : c.set ⊆ Members b := by
  rintro _ ⟨w, w', hw, rfl⟩
  have : IsEmpty (Fin c.K) := by rw [h]; infer_instance
  have e : b (c.at w w') = ∑ j, w j * b (c.P j) := by simp [Cell.at]
  show 0 < b (c.at w w')
  rw [e]
  have nn : ∀ j ∈ Finset.univ, 0 ≤ w j * b (c.P j) := fun j _ => mul_nonneg (hw.pos j) (hb j).le
  refine lt_of_le_of_ne (Finset.sum_nonneg nn) fun h0 => ?_
  have z : ∀ j, w j = 0 := fun j => by
    have := (Finset.sum_eq_zero_iff_of_nonneg nn).1 h0.symm j (Finset.mem_univ j)
    exact (mul_eq_zero.1 this).resolve_right (hb j).ne'
  have := hw.one; simp [z] at this

/-- **Theorem 4 (1)** of truncated_regressions.rst. If finitely many cells cover the half-space, and each lies in a part `S` on which `ℓ ≤ T` or has a ceiling with no slope
above 0 and nowhere above `T` at its points, then `ℓ ≤ T` at every parameter value, and a fit is short of the highest value by at most `T` less its own. -/
theorem verified_gap {b : E →L[ℝ] ℝ} {ℓ : E → ℝ} {I : Type*} {cells : I → Cell E} (cover : ∀ θ, 0 ≤ b θ → ∃ i, θ ∈ (cells i).set) {S : Set E} {T : ℝ}
    (hS : ∀ θ ∈ S, ℓ θ ≤ T)
    (hc : ∀ i, (cells i).set ⊆ S ∨ ∃ π π', IsCeiling (cells i) (Members b) ℓ π π' ∧ (∀ k, π' k ≤ 0) ∧ ∀ j, π j ≤ T) :
    (∀ θ ∈ Members b, ℓ θ ≤ T) ∧ ∀ fit, ∀ θ ∈ Members b, ℓ θ - ℓ fit ≤ T - ℓ fit := by
  have main : ∀ θ ∈ Members b, ℓ θ ≤ T := fun θ hθ => by
    obtain ⟨i, hi⟩ := cover θ (le_of_lt hθ)
    rcases hc i with h | ⟨π, π', h1, h2, h3⟩
    · exact hS θ (h hi)
    · exact le_of_ceiling h1 h2 h3 hi hθ
  exact ⟨main, fun fit θ hθ => by linarith [main θ hθ]⟩

/-- **Theorem 4 (2)** of truncated_regressions.rst. If besides `S` is closed, bounded and in `b > 0`, `ℓ` is continuous there, and each cell that has a direction, or a point
with `b = 0`, has a ceiling below the value of the fit, then there is a highest point. -/
theorem verified_exists {b : E →L[ℝ] ℝ} {ℓ : E → ℝ} (hℓ : ContinuousOn ℓ (Members b)) {I : Type*} [Finite I] {cells : I → Cell E}
    (cover : ∀ θ, 0 ≤ b θ → ∃ i, θ ∈ (cells i).set) (points : ∀ i j, 0 ≤ b ((cells i).P j)) {S : Set E} (hS : IsCompact S) (hSb : S ⊆ Members b) {fit : E} (hf : fit ∈ Members b)
    (hc : ∀ i, (0 < (cells i).K ∨ ∃ j, b ((cells i).P j) = 0) →
      ∃ π π', IsCeiling (cells i) (Members b) ℓ π π' ∧ (∀ k, π' k ≤ 0) ∧ ∀ j, π j < ℓ fit) :
    ∃ best ∈ Members b, ∀ θ ∈ Members b, ℓ θ ≤ ℓ best := by
  let far : I → Prop := fun i => 0 < (cells i).K ∨ ∃ j, b ((cells i).P j) = 0
  let U : Set E := S ∪ ⋃ i ∈ {i | ¬far i}, (cells i).set
  have near : ∀ i, ¬far i → (cells i).K = 0 ∧ ∀ j, 0 < b ((cells i).P j) := fun i hi =>
    ⟨Nat.eq_zero_of_not_pos fun h => hi (Or.inl h), fun j => lt_of_le_of_ne (points i j) fun h => hi (Or.inr ⟨j, h.symm⟩)⟩
  have hU : IsCompact U := hS.union ((Set.toFinite {i | ¬far i}).isCompact_biUnion fun i hi => (cells i).compact_of_no_direction (near i hi).1)
  have hUb : U ⊆ Members b := union_subset hSb (iUnion₂_subset fun i hi => (cells i).sub_members (near i hi).1 (near i hi).2)
  -- everywhere else it is lower than the fit
  have out : ∀ θ ∈ Members b, θ ∉ U → ℓ θ < ℓ fit := fun θ hθ hn => by
    obtain ⟨i, hi⟩ := cover θ (le_of_lt hθ)
    have hfar : far i := by
      by_contra h; exact hn (Or.inr (mem_iUnion₂.2 ⟨i, h, hi⟩))
    obtain ⟨π, π', h1, h2, h3⟩ := hc i hfar
    -- the largest of the numbers at the points
    obtain ⟨w, w', hw, rfl⟩ := hi
    refine (h1 w w' hw hθ).trans_lt ?_
    have a : ∑ j, w j * π j < ∑ j, w j * ℓ fit := by
      obtain ⟨j, hj⟩ : ∃ j, 0 < w j := by
        by_contra hz; push Not at hz
        have : ∑ j, w j ≤ 0 := Finset.sum_nonpos fun j _ => hz j
        rw [hw.one] at this; linarith
      exact Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (h3 j).le (hw.pos j)) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left (h3 j) hj⟩
    have c0 : ∑ k, w' k * π' k ≤ 0 := Finset.sum_nonpos fun k _ => mul_nonpos_of_nonneg_of_nonpos (hw.pos' k) (h2 k)
    rw [← Finset.sum_mul, hw.one, one_mul] at a; linarith
  have hfU : fit ∈ U := by by_contra h; exact lt_irrefl _ (out fit hf h)
  obtain ⟨best, hb, hmax⟩ := hU.exists_isMaxOn ⟨fit, hfU⟩ (hℓ.mono hUb)
  refine ⟨best, hUb hb, fun θ hθ => ?_⟩
  by_cases h : θ ∈ U
  · exact hmax h
  · exact (out θ hθ h).le.trans (hmax hfU)

/-- **Theorem 5** of truncated_regressions.rst. If finitely many cells cover the half-space and each has a ceiling below the value at some point, or a direction along which the slope is
nowhere 0 in it, there is no highest point. -/
theorem no_highest_of_cells {b : E →L[ℝ] ℝ} {ℓ : E → ℝ} {I : Type*} {cells : I → Cell E} (cover : ∀ θ, 0 ≤ b θ → ∃ i, θ ∈ (cells i).set) {θ1 : E} (h1 : θ1 ∈ Members b)
    (hc : ∀ i, (∃ T < ℓ θ1, ∀ θ ∈ (cells i).set, θ ∈ Members b → ℓ θ ≤ T) ∨
      ∃ d, ∀ θ ∈ (cells i).set, θ ∈ Members b → ∃ s ≠ 0, HasDerivAt (fun t : ℝ => ℓ (θ + t • d)) s 0) :
    ¬∃ best ∈ Members b, ∀ θ ∈ Members b, ℓ θ ≤ ℓ best := by
  rintro ⟨best, hb, hmax⟩
  obtain ⟨i, hi⟩ := cover best (le_of_lt hb)
  rcases hc i with ⟨T, hT, h⟩ | ⟨d, h⟩
  · exact absurd (hmax θ1 h1) (not_le.2 ((h best hi hb).trans_lt hT))
  · obtain ⟨s, hs, hd⟩ := h best hi hb
    refine hs (IsLocalMax.hasDerivAt_eq_zero ?_ hd)
    have c : Continuous fun t : ℝ => b (best + t • d) := by fun_prop
    have : ∀ᶠ t : ℝ in 𝓝 0, 0 < b (best + t • d) := c.continuousAt.eventually (lt_mem_nhds (by simpa using (show 0 < b best from hb)))
    filter_upwards [this] with t ht
    simpa using hmax _ ht

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.tangent_is_ceiling
#print axioms Surpyval.TruncatedRegressions.corners_are_ceiling
#print axioms Surpyval.TruncatedRegressions.mix_is_ceiling
#print axioms Surpyval.TruncatedRegressions.sum_is_ceiling
#print axioms Surpyval.TruncatedRegressions.le_of_ceiling
#print axioms Surpyval.TruncatedRegressions.concave_next_to_fit
#print axioms Surpyval.TruncatedRegressions.tangent_mix_bound
#print axioms Surpyval.TruncatedRegressions.verified_gap
#print axioms Surpyval.TruncatedRegressions.verified_exists
#print axioms Surpyval.TruncatedRegressions.no_highest_of_cells
