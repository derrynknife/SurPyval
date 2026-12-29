import Mathlib

/-!
# One level of a quantile regression

`docs/proofs/other_measures.rst`, Theorem 23: when a level has a best answer, the duality behind its ceiling, and when the answer is the only
one. The duality of linear programmes is not quoted: a best answer is found among the points at which enough rows lie on the plane
(`corner`), and the dual there by a plane between a point and a closed bounded convex set.
-/

open Real Set Filter Topology InnerProductSpace

namespace Surpyval.OtherMeasuresQuantile

variable {ι : Type*} [Fintype ι] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The data of a level: the log ages `y`, the covariates `x` with the constant among them, the weights `a` above and `c` below, not under 0,
and `g` from the levels before. -/
structure Level (ι E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  /-- the log ages -/
  y : ι → ℝ
  /-- the covariates -/
  x : ι → E
  /-- the weight of a unit above the plane -/
  a : ι → ℝ
  /-- and below it -/
  c : ι → ℝ
  /-- the linear part, from the levels before -/
  g : E
  a_nonneg : ∀ i, 0 ≤ a i
  c_nonneg : ∀ i, 0 ≤ c i

namespace Level

variable (D : Level ι E)

/-- one term, `a t⁺ + c t⁻` -/
noncomputable def piece (i : ι) (t : ℝ) : ℝ := D.a i * max t 0 + D.c i * max (-t) 0

/-- the page's `G` -/
noncomputable def G (b : E) : ℝ := ∑ i, D.piece i (D.y i - ⟪D.x i, b⟫_ℝ) + ⟪D.g, b⟫_ℝ

/-- the page's `l`: `-c ≤ l ≤ a` and `∑ l x = g` -/
def Dual (l : ι → ℝ) : Prop := (∀ i, -D.c i ≤ l i ∧ l i ≤ D.a i) ∧ ∑ i, l i • D.x i = D.g

variable {D}

omit [Fintype ι] in
lemma piece_pos {i : ι} {t : ℝ} (h : 0 ≤ t) : D.piece i t = D.a i * t := by rw [piece, max_eq_left h, max_eq_right (by linarith)]; ring

omit [Fintype ι] in
lemma piece_neg {i : ι} {t : ℝ} (h : t ≤ 0) : D.piece i t = -D.c i * t := by rw [piece, max_eq_right h, max_eq_left (by linarith)]; ring

omit [Fintype ι] in
/-- "Each term is at least `l t`, as this is a line through 0 with a slope between the two of the term." -/
lemma piece_ge {i : ι} {l t : ℝ} (h1 : -D.c i ≤ l) (h2 : l ≤ D.a i) : l * t ≤ D.piece i t := by
  rcases le_total 0 t with h | h
  · rw [piece_pos h]; exact mul_le_mul_of_nonneg_right h2 h
  · rw [piece_neg h]; exact mul_le_mul_of_nonpos_right h1 h

omit [Fintype ι] in
/-- it is equal to the line only at 0, if the slope is strictly between -/
lemma piece_eq {i : ι} {l t : ℝ} (h1 : -D.c i < l) (h2 : l < D.a i) (h : l * t = D.piece i t) : t = 0 := by
  rcases lt_trichotomy t 0 with h0 | h0 | h0
  · rw [piece_neg h0.le] at h; nlinarith
  · exact h0
  · rw [piece_pos h0.le] at h; nlinarith

/-- "Added up, the terms in `β` cancel." -/
lemma cancel {l : ι → ℝ} (hl : ∑ i, l i • D.x i = D.g) (b : E) : ∑ i, l i * (D.y i - ⟪D.x i, b⟫_ℝ) + ⟪D.g, b⟫_ℝ = ∑ i, l i * D.y i := by
  rw [← hl, sum_inner, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by rw [inner_smul_left, conj_trivial]; ring

/-- `G ≥ ∑ l y` everywhere -/
lemma weak {l : ι → ℝ} (hl : D.Dual l) (b : E) : ∑ i, l i * D.y i ≤ D.G b := by
  rw [← cancel hl.2 b, G]
  exact add_le_add_left (Finset.sum_le_sum fun i _ => piece_ge (hl.1 i).1 (hl.1 i).2) _

/-! ## A best answer among the corners -/

/-- the slope of `G` from `b` in the direction `d`, if no row on the plane moves -/
noncomputable def tilt (D : Level ι E) (b d : E) : ℝ :=
  ∑ i, (if 0 < D.y i - ⟪D.x i, b⟫_ℝ then -D.a i * ⟪D.x i, d⟫_ℝ else D.c i * ⟪D.x i, d⟫_ℝ) + ⟪D.g, d⟫_ℝ

/-- the rows on the plane -/
def On (D : Level ι E) (b : E) (i : ι) : Prop := D.y i = ⟪D.x i, b⟫_ℝ

/-- enough rows are on the plane: a direction that moves none of them moves no row -/
def Corner (D : Level ι E) (b : E) : Prop := ∀ d, (∀ i, D.On b i → ⟪D.x i, d⟫_ℝ = 0) → ∀ i, ⟪D.x i, d⟫_ℝ = 0

/-- `G` is a line for as long as no row crosses the plane. -/
lemma straight {b d : E} (hd : ∀ i, D.On b i → ⟪D.x i, d⟫_ℝ = 0) {t : ℝ}
    (ht : ∀ i, (0 < D.y i - ⟪D.x i, b⟫_ℝ → 0 ≤ D.y i - ⟪D.x i, b⟫_ℝ - t * ⟪D.x i, d⟫_ℝ) ∧
      (D.y i - ⟪D.x i, b⟫_ℝ < 0 → D.y i - ⟪D.x i, b⟫_ℝ - t * ⟪D.x i, d⟫_ℝ ≤ 0)) : D.G (b + t • d) = D.G b + t * D.tilt b d := by
  have h1 : ∀ i, D.piece i (D.y i - ⟪D.x i, b + t • d⟫_ℝ) = D.piece i (D.y i - ⟪D.x i, b⟫_ℝ) +
      t * (if 0 < D.y i - ⟪D.x i, b⟫_ℝ then -D.a i * ⟪D.x i, d⟫_ℝ else D.c i * ⟪D.x i, d⟫_ℝ) := fun i => by
    have h2 : D.y i - ⟪D.x i, b + t • d⟫_ℝ = D.y i - ⟪D.x i, b⟫_ℝ - t * ⟪D.x i, d⟫_ℝ := by rw [inner_add_right, inner_smul_right]; ring
    rw [h2]
    rcases lt_trichotomy (D.y i - ⟪D.x i, b⟫_ℝ) 0 with h | h | h
    · rw [piece_neg ((ht i).2 h), piece_neg h.le, ite_eq_right (not_lt.mpr h.le)]; ring
    · rw [hd i (sub_eq_zero.mp h)]; simp
    · rw [piece_pos ((ht i).1 h), piece_pos h.le, ite_eq_left h]; ring
  rw [G, G, tilt, inner_add_right, inner_smul_right, Finset.sum_congr rfl fun i _ => h1 i, Finset.sum_add_distrib, ← Finset.mul_sum]; ring

lemma tilt_neg {b d : E} : D.tilt b (-d) = -D.tilt b d := by
  rw [tilt, tilt, inner_neg_right, neg_add, ← Finset.sum_neg_distrib]
  congr 1; refine Finset.sum_congr rfl fun i _ => ?_
  rw [inner_neg_right]; split_ifs <;> ring

open Classical in
/-- One move: where some row can still be brought to the plane without lifting those on it, there is a place at which `G` is no higher and more
rows are on the plane. -/
lemma move {l : ι → ℝ} (hl : D.Dual l) {b : E} (hb : ¬D.Corner b) : ∃ b', D.G b' ≤ D.G b ∧
    (Finset.univ.filter fun i => D.On b i) ⊂ Finset.univ.filter fun i => D.On b' i := by
  unfold Corner at hb
  push Not at hb
  obtain ⟨d0, hd0, k0, hk0⟩ := hb
  -- a direction of a slope of at most 0 with a row that comes nearer
  obtain ⟨d, hd, hslope, k, hk⟩ : ∃ d, (∀ i, D.On b i → ⟪D.x i, d⟫_ℝ = 0) ∧ D.tilt b d ≤ 0 ∧
      ∃ k, 0 < (D.y k - ⟪D.x k, b⟫_ℝ) * ⟪D.x k, d⟫_ℝ := by
    -- a direction in which no row comes nearer has a slope of at least 0
    have key : ∀ d, (∀ i, D.On b i → ⟪D.x i, d⟫_ℝ = 0) → (∀ k, (D.y k - ⟪D.x k, b⟫_ℝ) * ⟪D.x k, d⟫_ℝ ≤ 0) → 0 ≤ D.tilt b d := by
      intro d hd hno
      by_contra hneg
      rw [not_le] at hneg
      have h1 : ∀ t : ℝ, 0 ≤ t → D.G (b + t • d) = D.G b + t * D.tilt b d := fun t ht => by
        refine straight hd fun i => ⟨fun h => ?_, fun h => ?_⟩
        · have := nonpos_of_mul_nonpos_right (hno i) h; nlinarith
        · have : 0 ≤ ⟪D.x i, d⟫_ℝ := by by_contra hc; have := mul_pos_of_neg_of_neg h (not_le.mp hc); linarith [hno i]
          nlinarith
      set t := (D.G b - ∑ i, l i * D.y i + 1) / -D.tilt b d with ht
      have hw := weak hl b
      have ht0 : 0 ≤ t := div_nonneg (by linarith) (by linarith)
      have h2 := weak hl (b + t • d)
      rw [h1 t ht0] at h2
      have h3 : t * D.tilt b d = -(D.G b - ∑ i, l i * D.y i + 1) := by
        rw [ht, div_mul_eq_mul_div, div_eq_iff (by linarith)]; ring
      linarith
    have hne : D.y k0 - ⟪D.x k0, b⟫_ℝ ≠ 0 := fun h => hk0 (hd0 k0 (sub_eq_zero.mp h))
    -- both `d0` and `-d0` are looked at
    have hd0' : ∀ i, D.On b i → ⟪D.x i, -d0⟫_ℝ = 0 := fun i hi => by rw [inner_neg_right, hd0 i hi, neg_zero]
    by_contra hcon
    push Not at hcon
    have c1 := hcon d0 hd0
    have c2 := hcon (-d0) hd0'
    rcases le_total (D.tilt b d0) 0 with h | h
    · have h1 := le_antisymm h (key d0 hd0 (c1 h))
      have h2 := c2 (by rw [tilt_neg, h1, neg_zero]) k0
      have h3 := c1 h k0
      rw [inner_neg_right] at h2
      have : (D.y k0 - ⟪D.x k0, b⟫_ℝ) * ⟪D.x k0, d0⟫_ℝ = 0 := by linarith
      exact (mul_ne_zero hne hk0) this
    · have h0 : D.tilt b (-d0) ≤ 0 := by rw [tilt_neg]; linarith
      have h1 := le_antisymm h0 (key (-d0) hd0' (c2 h0))
      have h2 := c1 (by rw [tilt_neg] at h1; linarith) k0
      have h3 := c2 h0 k0
      rw [inner_neg_right] at h3
      have : (D.y k0 - ⟪D.x k0, b⟫_ℝ) * ⟪D.x k0, d0⟫_ℝ = 0 := by linarith
      exact (mul_ne_zero hne hk0) this
  -- to the first row that is met
  set T := Finset.univ.filter fun i => 0 < (D.y i - ⟪D.x i, b⟫_ℝ) * ⟪D.x i, d⟫_ℝ with hT
  obtain ⟨m, hm, hmin⟩ := T.exists_min_image (fun i => (D.y i - ⟪D.x i, b⟫_ℝ) / ⟪D.x i, d⟫_ℝ) ⟨k, by simp [hT, hk]⟩
  have hmpos : 0 < (D.y m - ⟪D.x m, b⟫_ℝ) * ⟪D.x m, d⟫_ℝ := (Finset.mem_filter.mp hm).2
  have hxm : ⟪D.x m, d⟫_ℝ ≠ 0 := fun h => by rw [h, mul_zero] at hmpos; exact lt_irrefl _ hmpos
  set t := (D.y m - ⟪D.x m, b⟫_ℝ) / ⟪D.x m, d⟫_ℝ with ht
  have ht0 : 0 < t := by
    rw [ht, div_eq_mul_inv, ← mul_pos_iff_of_pos_right (show 0 < ⟪D.x m, d⟫_ℝ ^ 2 by positivity)]
    have : (D.y m - ⟪D.x m, b⟫_ℝ) * (⟪D.x m, d⟫_ℝ)⁻¹ * ⟪D.x m, d⟫_ℝ ^ 2 = (D.y m - ⟪D.x m, b⟫_ℝ) * ⟪D.x m, d⟫_ℝ := by field_simp
    rw [this]; exact hmpos
  have hkeep : ∀ i, 0 < (D.y i - ⟪D.x i, b⟫_ℝ) * ⟪D.x i, d⟫_ℝ → t ≤ (D.y i - ⟪D.x i, b⟫_ℝ) / ⟪D.x i, d⟫_ℝ := fun i hi =>
    hmin i (by simp [hT, hi])
  have hst : D.G (b + t • d) = D.G b + t * D.tilt b d := by
    refine straight hd fun i => ⟨fun h => ?_, fun h => ?_⟩
    · rcases le_or_gt ⟪D.x i, d⟫_ℝ 0 with h1 | h1
      · nlinarith
      · have h2 := hkeep i (mul_pos h h1)
        rw [le_div_iff₀ h1] at h2; linarith
    · rcases le_or_gt 0 ⟪D.x i, d⟫_ℝ with h1 | h1
      · nlinarith
      · have h2 := hkeep i (mul_pos_of_neg_of_neg h h1)
        rw [le_div_iff_of_neg h1] at h2; linarith
  refine ⟨b + t • d, by rw [hst]; nlinarith, ?_⟩
  rw [Finset.ssubset_iff_of_subset]
  · refine ⟨m, ?_, ?_⟩
    · refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      show D.y m = ⟪D.x m, b + t • d⟫_ℝ
      rw [inner_add_right, inner_smul_right, ht, div_mul_cancel₀ _ hxm]; ring
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      exact fun h => hxm (hd m h)
  · intro i hi
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
    show D.y i = _
    rw [inner_add_right, inner_smul_right, hd i hi, mul_zero, add_zero]; exact hi

/-- From every place a corner that is no higher is reached. -/
lemma corner {l : ι → ℝ} (hl : D.Dual l) (b : E) : ∃ b', D.Corner b' ∧ D.G b' ≤ D.G b := by
  classical
  by_cases h : D.Corner b
  · exact ⟨b, h, le_rfl⟩
  · obtain ⟨b1, h1, h2⟩ := move hl h
    obtain ⟨b2, h3, h4⟩ := corner hl b1
    exact ⟨b2, h3, h4.trans h1⟩
termination_by Fintype.card ι - ({i | D.On b i} : Set ι).ncard
decreasing_by
  classical
  have e : ∀ b, ({i | D.On b i} : Set ι).ncard = (Finset.univ.filter fun i => D.On b i).card := fun b => by
    rw [← Set.ncard_coe_finset]; congr 1; ext i; simp
  rw [e, e]
  have h5 := Finset.card_lt_card h2
  have h6 := Finset.card_le_univ (Finset.univ.filter fun i => D.On b1 i)
  omega

/-- There are finitely many corners' heights, so one is the lowest place. -/
lemma lowest {l : ι → ℝ} (hl : D.Dual l) : ∃ b, ∀ b', D.G b ≤ D.G b' := by
  classical
  -- two corners with the same rows on the plane are level
  have hsame : ∀ b b', D.Corner b → (∀ i, D.On b i ↔ D.On b' i) → D.G b' = D.G b := fun b b' hb h => by
    have h1 : ∀ i, ⟪D.x i, b' - b⟫_ℝ = 0 := hb _ fun i hi => by
      rw [inner_sub_right]
      have h2 : D.y i = ⟪D.x i, b⟫_ℝ := hi
      have h3 : D.y i = ⟪D.x i, b'⟫_ℝ := (h i).mp hi
      linarith
    have h2 : ⟪D.g, b' - b⟫_ℝ = 0 := by
      rw [← hl.2, sum_inner]; exact Finset.sum_eq_zero fun i _ => by rw [inner_smul_left, h1, mul_zero]
    have h3 : ∀ i, ⟪D.x i, b'⟫_ℝ = ⟪D.x i, b⟫_ℝ := fun i => by have := h1 i; rw [inner_sub_right] at this; linarith
    have h4 : ⟪D.g, b'⟫_ℝ = ⟪D.g, b⟫_ℝ := by rw [inner_sub_right] at h2; linarith
    simp only [G, h3, h4]
  let V : Set ℝ := D.G '' {b | D.Corner b}
  have hfin : V.Finite := by
    let f : Set ι → ℝ := fun S => if h : ∃ b, D.Corner b ∧ {i | D.On b i} = S then D.G h.choose else 0
    refine (Set.finite_range f).subset ?_
    rintro _ ⟨b, hb, rfl⟩
    refine ⟨{i | D.On b i}, ?_⟩
    have h : ∃ b', D.Corner b' ∧ {i | D.On b' i} = {i | D.On b i} := ⟨b, hb, rfl⟩
    show (if h : ∃ b', D.Corner b' ∧ {i | D.On b' i} = {i | D.On b i} then D.G h.choose else 0) = _
    rw [dite_eq_left h]
    exact (hsame _ _ h.choose_spec.1 fun i => Set.ext_iff.mp h.choose_spec.2 i).symm
  obtain ⟨b0, hb0, -⟩ := corner hl 0
  obtain ⟨v, ⟨b, hb, rfl⟩, hmin⟩ := hfin.exists_minimalFor id V ⟨_, ⟨b0, hb0, rfl⟩⟩
  refine ⟨b, fun b' => ?_⟩
  obtain ⟨b1, hb1, hle⟩ := corner hl b'
  refine le_trans ?_ hle
  rcases le_total (D.G b) (D.G b1) with h | h
  · exact h
  · exact hmin ⟨b1, hb1, rfl⟩ h

/-! ## The dual at a lowest place -/

variable [FiniteDimensional ℝ E]

/-- At a lowest place there is an `l` with `G = ∑ l y`. -/
lemma dual_at {b : E} (hb : ∀ b', D.G b ≤ D.G b') : ∃ l, D.Dual l ∧ D.G b = ∑ i, l i * D.y i := by
  classical
  -- the slopes that each term can have there
  let lo : ι → ℝ := fun i => if 0 < D.y i - ⟪D.x i, b⟫_ℝ then D.a i else -D.c i
  let hi : ι → ℝ := fun i => if D.y i - ⟪D.x i, b⟫_ℝ < 0 then -D.c i else D.a i
  have hac : ∀ i, -D.c i ≤ D.a i := fun i => by linarith [D.a_nonneg i, D.c_nonneg i]
  have hlh : ∀ i, lo i ≤ hi i := fun i => by
    simp only [lo, hi]
    split_ifs with h1 h2 h2
    · linarith
    · exact le_rfl
    · exact le_rfl
    · exact hac i
  let m : (ι → ℝ) →ₗ[ℝ] E := ∑ i, (LinearMap.proj i : (ι → ℝ) →ₗ[ℝ] ℝ).smulRight (D.x i)
  have hmap : ∀ l, m l = ∑ i, l i • D.x i := fun l => by simp [m]
  have hcomp : IsCompact (m '' Icc lo hi) := isCompact_Icc.image (LinearMap.continuous_of_finiteDimensional m)
  have hconv : Convex ℝ (m '' Icc lo hi) := (convex_Icc lo hi).linear_image m
  have hmem : D.g ∈ m '' Icc lo hi := by
    by_contra hno
    obtain ⟨f, u, hf1, hf2⟩ := geometric_hahn_banach_closed_point hconv hcomp.isClosed hno
    set d := (toDual ℝ E).symm f with hd
    have hfd : ∀ v, f v = ⟪d, v⟫_ℝ := fun v => by rw [hd, toDual_symm_apply]
    -- the step against `d`, short enough that no row crosses the plane
    obtain ⟨t, ht0, ht⟩ : ∃ t : ℝ, 0 < t ∧ ∀ i, D.y i - ⟪D.x i, b⟫_ℝ ≠ 0 →
        t * |⟪D.x i, d⟫_ℝ| ≤ |D.y i - ⟪D.x i, b⟫_ℝ| := by
      have h1 : ∀ i, ∀ᶠ t in 𝓝[>] (0 : ℝ), D.y i - ⟪D.x i, b⟫_ℝ ≠ 0 → t * |⟪D.x i, d⟫_ℝ| ≤ |D.y i - ⟪D.x i, b⟫_ℝ| := fun i => by
        by_cases h : D.y i - ⟪D.x i, b⟫_ℝ = 0
        · exact Eventually.of_forall fun t h' => absurd h h'
        · have h2 : Tendsto (fun t : ℝ => t * |⟪D.x i, d⟫_ℝ|) (𝓝[>] 0) (𝓝 0) := by
            have : Tendsto (fun t : ℝ => t * |⟪D.x i, d⟫_ℝ|) (𝓝 0) (𝓝 (0 * |⟪D.x i, d⟫_ℝ|)) := tendsto_id.mul_const _
            rw [zero_mul] at this; exact this.mono_left nhdsWithin_le_nhds
          exact (h2.eventually (eventually_lt_nhds (abs_pos.mpr h))).mono fun t h _ => h.le
      obtain ⟨t, ht1, ht2⟩ := ((eventually_all.mpr h1).and self_mem_nhdsWithin).exists
      exact ⟨t, ht2, ht1⟩
    -- the slopes that the terms take on this step
    let l : ι → ℝ := fun i => if 0 ≤ ⟪D.x i, d⟫_ℝ then hi i else lo i
    have hl : l ∈ Icc lo hi := ⟨fun i => by simp only [l]; split_ifs; exacts [hlh i, le_rfl], fun i => by simp only [l]; split_ifs; exacts [le_rfl, hlh i]⟩
    have hterm : ∀ i, D.piece i (D.y i - ⟪D.x i, b + (-t) • d⟫_ℝ) = D.piece i (D.y i - ⟪D.x i, b⟫_ℝ) + t * (l i * ⟪D.x i, d⟫_ℝ) := fun i => by
      have h2 : D.y i - ⟪D.x i, b + (-t) • d⟫_ℝ = D.y i - ⟪D.x i, b⟫_ℝ + t * ⟪D.x i, d⟫_ℝ := by rw [inner_add_right, inner_smul_right]; ring
      rw [h2]
      have hle := neg_abs_le ⟪D.x i, d⟫_ℝ
      have hge := le_abs_self ⟪D.x i, d⟫_ℝ
      rcases lt_trichotomy (D.y i - ⟪D.x i, b⟫_ℝ) 0 with h | h | h
      · have h3 := ht i h.ne
        rw [abs_of_neg h] at h3
        have h4 : l i = -D.c i := by simp only [l, lo, hi, h, ite_true, not_lt.mpr h.le, ite_false, ite_self]
        rw [piece_neg (by nlinarith), piece_neg h.le, h4]; ring
      · rw [h, zero_add, piece_pos le_rfl, mul_zero, zero_add]
        rcases le_or_gt 0 ⟪D.x i, d⟫_ℝ with h5 | h5
        · have h4 : l i = D.a i := by simp only [l, lo, hi, h, h5, ite_true, lt_irrefl, ite_false]
          rw [piece_pos (by positivity), h4]; ring
        · have h4 : l i = -D.c i := by simp only [l, lo, hi, h, not_le.mpr h5, lt_irrefl, ite_false]
          rw [piece_neg (by nlinarith), h4]; ring
      · have h3 := ht i h.ne'
        rw [abs_of_pos h] at h3
        have h4 : l i = D.a i := by simp only [l, lo, hi, h, ite_true, not_lt.mpr h.le, ite_false, ite_self]
        rw [piece_pos (by nlinarith), piece_pos h.le, h4]; ring
    have h5 : D.G (b + (-t) • d) = D.G b + t * (f (m l) - f D.g) := by
      rw [G, G, Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_add_distrib, ← Finset.mul_sum, inner_add_right, inner_smul_right,
        hfd, hfd, hmap, inner_sum]
      have : ∑ i, ⟪d, l i • D.x i⟫_ℝ = ∑ i, l i * ⟪D.x i, d⟫_ℝ := Finset.sum_congr rfl fun i _ => by rw [inner_smul_right, real_inner_comm]
      rw [this, real_inner_comm d D.g]; ring
    have h6 := hb (b + (-t) • d)
    have h7 := hf1 _ ⟨l, hl, rfl⟩
    rw [h5] at h6
    nlinarith
  obtain ⟨l, hl, hlg⟩ := hmem
  rw [hmap] at hlg
  have hbox : ∀ i, -D.c i ≤ l i ∧ l i ≤ D.a i := fun i => by
    have h1 := hl.1 i
    have h2 := hl.2 i
    have := hac i
    simp only [lo, hi] at h1 h2
    constructor
    · split_ifs at h1 <;> linarith
    · split_ifs at h2 <;> linarith
  refine ⟨l, ⟨hbox, hlg⟩, ?_⟩
  rw [← cancel hlg b, G]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have h1 := hl.1 i
  have h2 := hl.2 i
  simp only [lo, hi] at h1 h2
  rcases lt_trichotomy (D.y i - ⟪D.x i, b⟫_ℝ) 0 with h | h | h
  · rw [ite_eq_right (not_lt.mpr h.le)] at h1; rw [ite_eq_left h] at h2
    rw [piece_neg h.le, le_antisymm h2 h1]
  · rw [h, piece_pos le_rfl]; ring
  · rw [ite_eq_left h] at h1; rw [ite_eq_right (not_lt.mpr h.le)] at h2
    rw [piece_pos h.le, le_antisymm h2 h1]

/-! ## Theorem 23 -/

/-- **Theorem 23** of other_measures.rst: a level has a best answer exactly if there is an `l` with `-c ≤ l ≤ a` and `∑ l x = g`. For any such `l`
`G ≥ ∑ l y` everywhere, so that `G(β) - ∑ l y` is a ceiling on how far `β` is above the lowest; and for the best `l` the lowest value of `G` is
`∑ l y`. -/
theorem quantile_level : ((∃ b, ∀ b', D.G b ≤ D.G b') ↔ ∃ l, D.Dual l) ∧ (∀ l, D.Dual l → ∀ b, ∑ i, l i * D.y i ≤ D.G b) ∧
    ∀ l, D.Dual l → (∀ l', D.Dual l' → ∑ i, l' i * D.y i ≤ ∑ i, l i * D.y i) → ∀ b, (∀ b', D.G b ≤ D.G b') → D.G b = ∑ i, l i * D.y i := by
  refine ⟨⟨fun ⟨b, hb⟩ => ?_, fun ⟨l, hl⟩ => lowest hl⟩, fun l hl => weak hl, fun l hl hbest b hb => ?_⟩
  · obtain ⟨l, hl, -⟩ := dual_at hb; exact ⟨l, hl⟩
  · obtain ⟨l', hl', he⟩ := dual_at hb
    exact le_antisymm (he ▸ hbest l' hl') (weak hl b)

/-- There is a best `l`. -/
theorem quantile_dual_best (h : ∃ l, D.Dual l) : ∃ l, D.Dual l ∧ ∀ l', D.Dual l' → ∑ i, l' i * D.y i ≤ ∑ i, l i * D.y i := by
  obtain ⟨l0, hl0⟩ := h
  obtain ⟨b, hb⟩ := lowest hl0
  obtain ⟨l, hl, he⟩ := dual_at hb
  exact ⟨l, hl, fun l' hl' => he ▸ weak hl' b⟩

/-- **Theorem 23** of other_measures.rst, the last sentence: the best answer is the only one if the `x_i` with `-c_i < l_i < a_i`, for the best `l`,
have full rank: only 0 is at right angles to all of them. -/
theorem quantile_only {l : ι → ℝ} (hl : D.Dual l) (hbest : ∀ l', D.Dual l' → ∑ i, l' i * D.y i ≤ ∑ i, l i * D.y i)
    (hrank : ∀ d, (∀ i, -D.c i < l i → l i < D.a i → ⟪D.x i, d⟫_ℝ = 0) → d = 0) : ∃! b, ∀ b', D.G b ≤ D.G b' := by
  obtain ⟨b, hb⟩ := lowest hl
  -- at every best answer such a row is on the plane
  have hon : ∀ b, (∀ b', D.G b ≤ D.G b') → ∀ i, -D.c i < l i → l i < D.a i → D.y i - ⟪D.x i, b⟫_ℝ = 0 := fun b hb i h1 h2 => by
    have h3 := quantile_level.2.2 l hl hbest b hb
    rw [← cancel hl.2 b, G] at h3
    have h4 := add_right_cancel h3
    have h5 := (Finset.sum_eq_sum_iff_of_le fun i _ => piece_ge (hl.1 i).1 (hl.1 i).2).mp h4.symm i (Finset.mem_univ i)
    exact piece_eq h1 h2 h5
  refine ⟨b, hb, fun b' hb' => sub_eq_zero.mp (hrank _ fun i h1 h2 => ?_)⟩
  rw [inner_sub_right]; linarith [hon b hb i h1 h2, hon b' hb' i h1 h2]

end Level

/-! ## Several answers -/

/-- the median of 1, 2, 3 and 4, as a level with the constant alone -/
noncomputable def four : Level (Fin 4) ℝ where
  y := ![1, 2, 3, 4]
  x _ := 1
  a _ := 1 / 2
  c _ := 1 / 2
  g := 0
  a_nonneg _ := by norm_num
  c_nonneg _ := by norm_num

/-- "The median of 1, 2, 3 and 4 is any number from 2 to 3." -/
theorem quantile_four (b : ℝ) : (∀ b', four.G b ≤ four.G b') ↔ 2 ≤ b ∧ b ≤ 3 := by
  have h : ∀ b, four.G b = (|1 - b| + |2 - b| + |3 - b| + |4 - b|) / 2 := fun b => by
    have h1 : ∀ i t, four.piece i t = |t| / 2 := fun i t => by
      simp only [Level.piece, four]
      rcases le_total 0 t with h | h
      · rw [max_eq_left h, max_eq_right (by linarith), abs_of_nonneg h]; ring
      · rw [max_eq_right h, max_eq_left (by linarith), abs_of_nonpos h]; ring
    simp only [Level.G, h1, Fin.sum_univ_four]
    simp [four]; ring
  simp only [h]
  constructor
  · intro h1
    have h2 := h1 2
    norm_num at h2
    constructor
    · by_contra hc; rw [not_le] at hc
      have a1 := neg_abs_le (1 - b); have a2 := le_abs_self (2 - b); have a3 := le_abs_self (3 - b); have a4 := le_abs_self (4 - b)
      have a5 := le_abs_self (1 - b)
      linarith
    · by_contra hc; rw [not_le] at hc
      have a1 := neg_abs_le (1 - b); have a2 := neg_abs_le (2 - b); have a3 := neg_abs_le (3 - b); have a4 := le_abs_self (4 - b)
      have a5 := neg_abs_le (4 - b)
      linarith
  · rintro ⟨h1, h2⟩ b'
    rw [abs_of_nonpos (by linarith : 1 - b ≤ 0), abs_of_nonpos (by linarith : 2 - b ≤ 0), abs_of_nonneg (by linarith : 0 ≤ 3 - b),
      abs_of_nonneg (by linarith : 0 ≤ 4 - b)]
    have a1 := neg_abs_le (1 - b'); have a2 := neg_abs_le (2 - b'); have a3 := le_abs_self (3 - b'); have a4 := le_abs_self (4 - b')
    linarith

end Surpyval.OtherMeasuresQuantile

#print axioms Surpyval.OtherMeasuresQuantile.Level.quantile_level
#print axioms Surpyval.OtherMeasuresQuantile.Level.quantile_dual_best
#print axioms Surpyval.OtherMeasuresQuantile.Level.quantile_only
#print axioms Surpyval.OtherMeasuresQuantile.quantile_four
