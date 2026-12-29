import SurpyvalProofs.OffsetsMixturesOnePeak

/-!
# A fit whose offset is at the first failure or at the age of a running unit

Theorem 2a of `docs/proofs/offsets_mixtures.rst`. `ℓ (m, b)` is concave, `m = b γ`. The offset `k` is held at a place where `ℓ`
may have a kink or where its range ends. Slopes in `b` with the offset held and slopes in `m` to either side at two rates `b₁`
and `b₂` bound every value of `ℓ`.

The theorem is for any concave function on any convex set that has the line of the offset `k` in it, so for the Exponential and
the Rayleigh of Theorem 2 (a) alike. The bound holds without the factor `3/2` of the page (`offset_edge_ceiling`).
-/

open Set Filter Topology

namespace Surpyval.OffsetsMixturesEdge

variable {ℓ : ℝ × ℝ → ℝ} {D : Set (ℝ × ℝ)} {k : ℝ}

/-- A slope as the limit of the rise along `b₀ + t v`, over `t`. -/
lemma rise_along {φ : ℝ → ℝ} {E b₀ : ℝ} (hE : HasDerivAt φ E b₀) (v : ℝ) :
    Tendsto (fun t : ℝ => (φ (b₀ + t * v) - φ b₀) / t) (𝓝[>] 0) (𝓝 (E * v)) := by
  have hl : HasDerivAt (fun t : ℝ => b₀ + t * v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const v).const_add b₀
  have hE' : HasDerivAt φ E (b₀ + 0 * v) := by rwa [zero_mul, add_zero]
  have h := (hasDerivAt_iff_tendsto_slope_zero.mp (hE'.comp (0 : ℝ) hl)).mono_left (nhdsGT_le_nhdsNE 0)
  refine h.congr fun t => ?_
  simp only [Function.comp, zero_add, zero_mul, add_zero, smul_eq_mul]
  rw [inv_mul_eq_div]

lemma slope_on_way {φ : ℝ → ℝ} {E b₀ : ℝ} (hE : HasDerivAt φ E b₀) (v : ℝ) :
    HasDerivAt (fun t : ℝ => φ (b₀ + t • v)) (E * v) 0 := by
  have hl : HasDerivAt (fun t : ℝ => b₀ + t • v) v 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add b₀
  have hE' : HasDerivAt φ E (b₀ + (0 : ℝ) • v) := by rwa [zero_smul, add_zero]
  exact hE'.comp (0 : ℝ) hl

/-- The same for a slope to one side, along points of that side. -/
lemma rise_side {ψ : ℝ → ℝ} {M m₀ : ℝ} {T : Set ℝ} (hM : HasDerivWithinAt ψ M T m₀) (v : ℝ) (hT : ∀ t : ℝ, 0 < t → m₀ + t * v ∈ T) :
    Tendsto (fun t : ℝ => (ψ (m₀ + t * v) - ψ m₀) / t) (𝓝[>] 0) (𝓝 (M * v)) := by
  have hl : HasDerivWithinAt (fun t : ℝ => m₀ + t * v) v (Ioi 0) 0 := by
    have : HasDerivAt (fun t : ℝ => m₀ + t * v) v 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const v).const_add m₀
    exact this.hasDerivWithinAt
  have hM' : HasDerivWithinAt ψ M T (m₀ + 0 * v) := by rwa [zero_mul, add_zero]
  have hmap : MapsTo (fun t : ℝ => m₀ + t * v) (Ioi 0) T := fun t ht => hT t ht
  have hc : HasDerivWithinAt (ψ ∘ fun t : ℝ => m₀ + t * v) (M * v) (Ioi 0) 0 := HasDerivWithinAt.comp (0 : ℝ) hM' hl hmap
  have h := hasDerivWithinAt_iff_tendsto_slope.mp hc
  have h0 : Ioi (0 : ℝ) \ {0} = Ioi 0 := diff_singleton_eq_self fun h => lt_irrefl (0 : ℝ) h
  rw [h0] at h
  refine h.congr fun t => ?_
  simp only [slope_def_field, Function.comp, zero_mul, add_zero, sub_zero]

/-- A concave function is below its tangent plane on one side of the line of the offset `k`, where the slope in `m` on that
side is `M`. -/
lemma below_side (hℓ : ConcaveOn ℝ D ℓ) (hk : ∀ b, 0 < b → (b * k, b) ∈ D) {b₀ E M : ℝ} (hb₀ : 0 < b₀)
    (hE : HasDerivAt (fun b => ℓ (b * k, b)) E b₀) {T : Set ℝ} (hM : HasDerivWithinAt (fun m => ℓ (m, b₀)) M T (b₀ * k))
    {m b : ℝ} (hy : (m, b) ∈ D) (hT : ∀ t : ℝ, 0 < t → b₀ * k + t * (m - b * k) ∈ T) (hne : m - b * k ≠ 0) :
    ℓ (m, b) ≤ ℓ (b₀ * k, b₀) + E * (b - b₀) + M * (m - b * k) := by
  set u := m - b * k with hu
  -- along the line of the offset, away from `b`
  have h1 : Tendsto (fun t : ℝ => (ℓ ((b₀ + t * -(b - b₀)) * k, b₀ + t * -(b - b₀)) - ℓ (b₀ * k, b₀)) / t) (𝓝[>] 0) (𝓝 (E * -(b - b₀))) :=
    rise_along hE _
  -- in `m` at `b₀`, half as fast as `u`
  have h2 : Tendsto (fun t : ℝ => (ℓ (b₀ * k + t * (u / 2), b₀) - ℓ (b₀ * k, b₀)) / t) (𝓝[>] 0) (𝓝 (M * (u / 2))) :=
    rise_side hM (u / 2) fun t ht => by have := hT (t / 2) (half_pos ht); rwa [show t * (u / 2) = t / 2 * u by ring]
  have h3 := ((h2.const_mul 2).sub h1).const_add (ℓ (b₀ * k, b₀))
  have hsmall : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < b₀ + t * -(b - b₀) := by
    have : Continuous fun t : ℝ => b₀ + t * -(b - b₀) := by fun_prop
    exact ((this.tendsto 0).mono_left nhdsWithin_le_nhds).eventually (lt_mem_nhds (by simpa using hb₀))
  have h4 : ℓ (m, b) ≤ ℓ (b₀ * k, b₀) + (2 * (M * (u / 2)) - E * -(b - b₀)) := by
    refine ge_of_tendsto h3 ?_
    filter_upwards [hsmall, Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with t ht ⟨ht0, ht1⟩
    -- `P` is a part `t` of the way to `(m, b)`, `Q` on the line of the offset, and halfway between them is at `b₀`
    have hx := hk b₀ hb₀
    have hQ := hk _ ht
    have hP := hℓ.1 hx hy (sub_nonneg.mpr ht1.le) ht0.le (by ring : 1 - t + t = 1)
    have c1 := hℓ.2 hx hy (sub_nonneg.mpr ht1.le) ht0.le (by ring : 1 - t + t = 1)
    have c2 := hℓ.2 hP hQ (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    have e : (1 / 2 : ℝ) • ((1 - t) • (b₀ * k, b₀) + t • (m, b)) + (1 / 2 : ℝ) • ((b₀ + t * -(b - b₀)) * k, b₀ + t * -(b - b₀)) =
        (b₀ * k + t * (u / 2), b₀) := by
      ext
      · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul, hu]; ring
      · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
    rw [e] at c2
    simp only [smul_eq_mul] at c1 c2
    have e2 : ℓ (b₀ * k, b₀) + (2 * ((ℓ (b₀ * k + t * (u / 2), b₀) - ℓ (b₀ * k, b₀)) / t) -
        (ℓ ((b₀ + t * -(b - b₀)) * k, b₀ + t * -(b - b₀)) - ℓ (b₀ * k, b₀)) / t) =
        (t * ℓ (b₀ * k, b₀) + 2 * (ℓ (b₀ * k + t * (u / 2), b₀) - ℓ (b₀ * k, b₀)) -
          (ℓ ((b₀ + t * -(b - b₀)) * k, b₀ + t * -(b - b₀)) - ℓ (b₀ * k, b₀))) / t := by field_simp; ring
    rw [e2, le_div_iff₀ ht0]; nlinarith
  linarith

/-- On the line of the offset itself. -/
lemma below_line (hℓ : ConcaveOn ℝ D ℓ) (hk : ∀ b, 0 < b → (b * k, b) ∈ D) {b₀ E : ℝ} (hb₀ : 0 < b₀)
    (hE : HasDerivAt (fun b => ℓ (b * k, b)) E b₀) {b : ℝ} (hb : 0 < b) : ℓ (b * k, b) ≤ ℓ (b₀ * k, b₀) + E * (b - b₀) := by
  have hc : ConcaveOn ℝ (Ioi 0) fun b => ℓ (b * k, b) := by
    refine ⟨convex_Ioi 0, fun x hx y hy s t hs ht hst => ?_⟩
    have := hℓ.2 (hk x hx) (hk y hy) hs ht hst
    have e : s • (x * k, x) + t • (y * k, y) = ((s • x + t • y) * k, s • x + t • y) := by
      ext
      · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; ring
      · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    rwa [e] at this
  refine GeneralBest.le_tangent hc (show b₀ ∈ Ioi (0 : ℝ) from hb₀) (show b ∈ Ioi (0 : ℝ) from hb) ?_
  exact slope_on_way hE (b - b₀)

/-- The slope in `m` at one rate, towards an earlier offset and towards a later one: `M⁻ > 0`, and `M⁺ < 0` or there is no
later offset. -/
def Between (ℓ : ℝ × ℝ → ℝ) (D : Set (ℝ × ℝ)) (k b : ℝ) : Prop :=
  (∃ M, 0 < M ∧ HasDerivWithinAt (fun m => ℓ (m, b)) M (Iic (b * k)) (b * k)) ∧
    ((∃ M, M < 0 ∧ HasDerivWithinAt (fun m => ℓ (m, b)) M (Ici (b * k)) (b * k)) ∨ ∀ p ∈ D, p.1 ≤ p.2 * k)

/-- So far the function is below the line in `b` alone. -/
lemma below_plane (hℓ : ConcaveOn ℝ D ℓ) (hD : ∀ p ∈ D, 0 < p.2) (hk : ∀ b, 0 < b → (b * k, b) ∈ D) {b₀ E : ℝ} (hb₀ : 0 < b₀)
    (hE : HasDerivAt (fun b => ℓ (b * k, b)) E b₀) (hM : Between ℓ D k b₀) {p : ℝ × ℝ} (hp : p ∈ D) :
    ℓ p ≤ ℓ (b₀ * k, b₀) + E * (p.2 - b₀) := by
  obtain ⟨m, b⟩ := p
  obtain ⟨⟨M, hM0, hM⟩, hM'⟩ := hM
  rcases lt_trichotomy (m - b * k) 0 with h | h | h
  · have := below_side hℓ hk hb₀ hE hM hp (fun t ht => by simp only [mem_Iic]; nlinarith) h.ne
    simp only; nlinarith
  · obtain rfl : m = b * k := by linarith
    exact below_line hℓ hk hb₀ hE (hD _ hp)
  · rcases hM' with ⟨M', hM1, hM'⟩ | hnone
    · have := below_side hℓ hk hb₀ hE hM' hp (fun t ht => by simp only [mem_Ici]; nlinarith) h.ne'
      simp only; nlinarith
    · exact absurd (hnone _ hp) (not_le.mpr (by simp only; linarith))

/-- **Theorem 2a** of offsets_mixtures.rst, with the factor 1 in the place of `3/2`. -/
theorem offset_edge_ceiling (hℓ : ConcaveOn ℝ D ℓ) (hD : ∀ p ∈ D, 0 < p.2) (hk : ∀ b, 0 < b → (b * k, b) ∈ D) {b₁ b₂ b' E₁ E₂ : ℝ}
    (hb₁ : 0 < b₁) (h1 : b₁ < b') (h2 : b' < b₂) (hE₁ : HasDerivAt (fun b => ℓ (b * k, b)) E₁ b₁)
    (hE₂ : HasDerivAt (fun b => ℓ (b * k, b)) E₂ b₂) (hE₁0 : 0 < E₁) (hE₂0 : E₂ < 0) (hM₁ : Between ℓ D k b₁) (hM₂ : Between ℓ D k b₂)
    {p : ℝ × ℝ} (hp : p ∈ D) : ℓ p ≤ ℓ (b' * k, b') + (E₁ - E₂) * max (b' - b₁) (b₂ - b') := by
  have hb' : 0 < b' := hb₁.trans h1
  have hb₂ : 0 < b₂ := hb'.trans h2
  have p1 := below_plane hℓ hD hk hb₁ hE₁ hM₁ hp
  have p2 := below_plane hℓ hD hk hb₂ hE₂ hM₂ hp
  set φ := fun b => ℓ (b * k, b) with hφ
  have hc : ConcaveOn ℝ (Ioi 0) φ := by
    refine ⟨convex_Ioi 0, fun x hx y hy s t hs ht hst => ?_⟩
    have := hℓ.2 (hk x hx) (hk y hy) hs ht hst
    have e : s • (x * k, x) + t • (y * k, y) = ((s • x + t • y) * k, s • x + t • y) := by
      ext
      · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; ring
      · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    rwa [e] at this
  -- `e` is the slope from `b₁` to `b'`
  set e := (φ b' - φ b₁) / (b' - b₁) with he
  have hs : (φ b₂ - φ b') / (b₂ - b') ≤ e := hc.slope_anti_adjacent (show b₁ ∈ Ioi (0 : ℝ) from hb₁) (show b₂ ∈ Ioi (0 : ℝ) from hb₂) h1 h2
  have d1 : 0 < b' - b₁ := by linarith
  have d2 : 0 < b₂ - b' := by linarith
  have e1 : φ b₁ = φ b' - e * (b' - b₁) := by rw [he]; field_simp; ring
  have e2 : φ b₂ ≤ φ b' + e * (b₂ - b') := by rw [div_le_iff₀ d2] at hs; linarith
  have l1 : e ≤ E₁ := by
    have := below_line hℓ hk hb₁ hE₁ hb'
    rw [he, div_le_iff₀ d1]; change φ b' ≤ φ b₁ + _ at this; linarith
  have l2 : E₂ ≤ e := by
    refine le_trans ?_ hs
    have := below_line hℓ hk hb₂ hE₂ hb'
    rw [le_div_iff₀ d2]; change φ b' ≤ φ b₂ + _ at this; linarith
  change ℓ p ≤ φ b₁ + _ at p1
  change ℓ p ≤ φ b₂ + _ at p2
  change ℓ p ≤ φ b' + _
  set X := max (b' - b₁) (b₂ - b') with hX
  have x1 : b' - b₁ ≤ X := le_max_left _ _
  have x2 : b₂ - b' ≤ X := le_max_right _ _
  -- the mix of the two in which the slopes in `b` cancel, times `E₁ - E₂`
  have q1 : ℓ p ≤ φ b' - e * (b' - b₁) + E₁ * (p.2 - b₁) := by linarith
  have q2 : ℓ p ≤ φ b' + e * (b₂ - b') + E₂ * (p.2 - b₂) := by linarith
  have m1 := mul_le_mul_of_nonneg_left q1 (neg_pos.mpr hE₂0).le
  have m2 := mul_le_mul_of_nonneg_left q2 hE₁0.le
  have hsum : (E₁ - E₂) * ℓ p ≤ (E₁ - E₂) * φ b' + (-E₂) * ((E₁ - e) * (b' - b₁)) + E₁ * ((e - E₂) * (b₂ - b')) := by linarith
  have y1 : (E₁ - e) * (b' - b₁) ≤ (E₁ - e) * X := mul_le_mul_of_nonneg_left x1 (by linarith)
  have y2 : (e - E₂) * (b₂ - b') ≤ (e - E₂) * X := mul_le_mul_of_nonneg_left x2 (by linarith)
  have z1 := mul_le_mul_of_nonneg_left y1 (neg_pos.mpr hE₂0).le
  have z2 := mul_le_mul_of_nonneg_left y2 hE₁0.le
  have hX0 : 0 < X := lt_of_lt_of_le d1 x1
  have key : (-E₂) * (E₁ - e) + E₁ * (e - E₂) ≤ (E₁ - E₂) ^ 2 := by nlinarith
  have key' := mul_le_mul_of_nonneg_right key hX0.le
  have hpos : 0 < E₁ - E₂ := by linarith
  refine le_of_mul_le_mul_left (a := E₁ - E₂) ?_ hpos
  nlinarith

/-- **Theorem 2a** of offsets_mixtures.rst. Let the offset be `k`, let the log-likelihood along `b` with the offset held have a
slope `E₁ > 0` at `b₁` and `E₂ < 0` at `b₂`, `b₁ < b' < b₂`, and let it fall at both to an earlier offset and to a later one (or
let there be no later one). Then no point is above the fit at `(b' k, b')` by more than `3/2 (E₁ - E₂) max(b' - b₁, b₂ - b')`. -/
theorem offset_edge_gap (hℓ : ConcaveOn ℝ D ℓ) (hD : ∀ p ∈ D, 0 < p.2) (hk : ∀ b, 0 < b → (b * k, b) ∈ D) {b₁ b₂ b' E₁ E₂ : ℝ}
    (hb₁ : 0 < b₁) (h1 : b₁ < b') (h2 : b' < b₂) (hE₁ : HasDerivAt (fun b => ℓ (b * k, b)) E₁ b₁)
    (hE₂ : HasDerivAt (fun b => ℓ (b * k, b)) E₂ b₂) (hE₁0 : 0 < E₁) (hE₂0 : E₂ < 0) (hM₁ : Between ℓ D k b₁) (hM₂ : Between ℓ D k b₂)
    {p : ℝ × ℝ} (hp : p ∈ D) : ℓ p ≤ ℓ (b' * k, b') + 3 / 2 * (E₁ - E₂) * max (b' - b₁) (b₂ - b') := by
  have h := offset_edge_ceiling hℓ hD hk hb₁ h1 h2 hE₁ hE₂ hE₁0 hE₂0 hM₁ hM₂ hp
  have h3 : 0 ≤ (E₁ - E₂) * max (b' - b₁) (b₂ - b') :=
    mul_nonneg (by linarith) ((by linarith : 0 ≤ b' - b₁).trans (le_max_left _ _))
  linarith

/-! ## The two families of Theorem 2 (a) have such a log-likelihood -/

section
open Real OffsetsMixturesNoBest OffsetsMixturesNoMemory OffsetsMixturesOnePeak
open Surpyval.LS (seenChance)

variable {ι : Type*} [Fintype ι] {rows : ι → OffRow} {x₁ : ℝ}

/-- An Exponential's row at `m = b γ`, `b` the rate. -/
noncomputable def expTerm (r : OffRow) (p : ℝ × ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => log p.2 - (p.2 * x - p.1)
    | .running x => -max (p.2 * x - p.1) 0
    | _ => 0

/-- The offsets up to `x₁`. -/
def upTo (x₁ : ℝ) : Set (ℝ × ℝ) := {p | 0 < p.2 ∧ p.1 ≤ p.2 * x₁}

lemma exp_is (h : ∀ i, Plain x₁ (rows i)) {γ rate : ℝ} (hγ : γ ≤ x₁) (hr : 0 < rate) :
    lik (expF rate) (expf rate) rows γ = ∑ i, expTerm (rows i) (rate * γ, rate) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have h2 := (h i).2
  unfold expTerm
  cases hsn : (rows i).seen with
  | failedAt x =>
    rw [hsn] at h2
    have hw : ¬x - γ < 0 := by have : x₁ ≤ x := h2; linarith
    simp only [seenChance, expf, ite_eq_right hw]
    rw [log_mul hr.ne' (exp_ne_zero _), log_exp]; ring
  | running x =>
    simp only [seenChance, expF]
    split_ifs with hw
    · rw [max_eq_right (by nlinarith)]; simp
    · rw [max_eq_left (by nlinarith), sub_sub_cancel, log_exp]; ring
  | failedBy x => rw [hsn] at h2; exact h2.elim
  | failedBetween a b => rw [hsn] at h2; exact h2.elim

lemma upTo_convex (x₁ : ℝ) : Convex ℝ (upTo x₁) := by
  intro p hp q hq s t hs ht hst
  obtain ⟨p1, p2⟩ := hp
  obtain ⟨q1, q2⟩ := hq
  constructor
  · change 0 < s * p.2 + t * q.2
    rcases hs.eq_or_lt with rfl | hs'
    · obtain rfl : t = 1 := by linarith
      simpa using q1
    · have := mul_pos hs' p1; have := mul_nonneg ht q1.le; linarith
  · change s * p.1 + t * q.1 ≤ (s * p.2 + t * q.2) * x₁
    have := mul_le_mul_of_nonneg_left p2 hs; have := mul_le_mul_of_nonneg_left q2 ht; linarith

/-- The log-likelihood of an Exponential is concave in `(b γ, b)`. -/
lemma exp_concave (h : ∀ i, Plain x₁ (rows i)) : ConcaveOn ℝ (upTo x₁) fun p => ∑ i, expTerm (rows i) p := by
  refine ⟨upTo_convex x₁, fun p hp q hq s t hs ht hst => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have hn := (h i).1
  have h2 := (h i).2
  unfold expTerm
  cases hsn : (rows i).seen with
  | failedAt x =>
    have a1 : s * log p.2 + t * log q.2 ≤ log (s * p.2 + t * q.2) := by
      simpa using strictConcaveOn_log_Ioi.concaveOn.2 (show p.2 ∈ Ioi (0 : ℝ) from hp.1) (show q.2 ∈ Ioi (0 : ℝ) from hq.1) hs ht hst
    simp only [ray_mid]
    have e : (s • p + t • q).2 = s * p.2 + t * q.2 := rfl
    rw [e]; nlinarith
  | running x =>
    simp only [ray_mid]
    set z := p.2 * x - p.1
    set w := q.2 * x - q.1
    have h1 : max (s * z + t * w) 0 ≤ s * max z 0 + t * max w 0 :=
      max_le (add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) hs) (mul_le_mul_of_nonneg_left (le_max_left _ _) ht))
        (add_nonneg (mul_nonneg hs (le_max_right _ _)) (mul_nonneg ht (le_max_right _ _)))
    nlinarith
  | failedBy x => rw [hsn] at h2; exact h2.elim
  | failedBetween a b => rw [hsn] at h2; exact h2.elim

/-- **Theorem 2a** for an Exponential: the bound on every member of the family, of the offset `k` and the rate `b'` in hand. -/
theorem exponential_edge_gap (h : ∀ i, Plain x₁ (rows i)) {k b₁ b₂ b' E₁ E₂ : ℝ} (hkx : k ≤ x₁) (hb₁ : 0 < b₁) (h1 : b₁ < b')
    (h2 : b' < b₂) (hE₁ : HasDerivAt (fun b => ∑ i, expTerm (rows i) (b * k, b)) E₁ b₁)
    (hE₂ : HasDerivAt (fun b => ∑ i, expTerm (rows i) (b * k, b)) E₂ b₂) (hE₁0 : 0 < E₁) (hE₂0 : E₂ < 0)
    (hM₁ : Between (fun p => ∑ i, expTerm (rows i) p) (upTo x₁) k b₁) (hM₂ : Between (fun p => ∑ i, expTerm (rows i) p) (upTo x₁) k b₂)
    {γ rate : ℝ} (hγ : γ ≤ x₁) (hr : 0 < rate) :
    lik (expF rate) (expf rate) rows γ ≤ lik (expF b') (expf b') rows k + 3 / 2 * (E₁ - E₂) * max (b' - b₁) (b₂ - b') := by
  rw [exp_is h hγ hr, exp_is h hkx (hb₁.trans h1)]
  exact offset_edge_gap (exp_concave h) (fun p hp => hp.1) (fun b hb => ⟨hb, mul_le_mul_of_nonneg_left hkx hb.le⟩) hb₁ h1 h2 hE₁ hE₂
    hE₁0 hE₂0 hM₁ hM₂ (p := (rate * γ, rate)) ⟨hr, mul_le_mul_of_nonneg_left hγ hr.le⟩

/-- **Theorem 2a** for a Rayleigh, whose offsets are before `x₁`. -/
theorem rayleigh_edge_gap (h : ∀ i, Plain x₁ (rows i)) (hf : ∃ i, (rows i).seen = .failedAt x₁) {k b₁ b₂ b' E₁ E₂ : ℝ} (hkx : k < x₁)
    (hb₁ : 0 < b₁) (h1 : b₁ < b') (h2 : b' < b₂) (hE₁ : HasDerivAt (fun b => ∑ i, rayTerm (rows i) (b * k, b)) E₁ b₁)
    (hE₂ : HasDerivAt (fun b => ∑ i, rayTerm (rows i) (b * k, b)) E₂ b₂) (hE₁0 : 0 < E₁) (hE₂0 : E₂ < 0)
    (hM₁ : Between (fun p => ∑ i, rayTerm (rows i) p) (cone x₁) k b₁) (hM₂ : Between (fun p => ∑ i, rayTerm (rows i) p) (cone x₁) k b₂)
    {γ sigma : ℝ} (hγ : γ < x₁) (hs : 0 < sigma) :
    lik (rayF sigma) (rayf sigma) rows γ ≤
      lik (rayF (1 / b')) (rayf (1 / b')) rows k + 3 / 2 * (E₁ - E₂) * max (b' - b₁) (b₂ - b') := by
  have hb' := hb₁.trans h1
  rw [ray_is h hγ hs, ray_is h hkx (one_div_pos.mpr hb'), one_div_one_div]
  exact offset_edge_gap (ray_strictConcave h hf).concaveOn (fun p hp => hp.1) (fun b hb => ⟨hb, mul_lt_mul_of_pos_left hkx hb⟩) hb₁ h1 h2
    hE₁ hE₂ hE₁0 hE₂0 hM₁ hM₂ (p := (1 / sigma * γ, 1 / sigma))
    ⟨one_div_pos.mpr hs, mul_lt_mul_of_pos_left hγ (one_div_pos.mpr hs)⟩

end

end Surpyval.OffsetsMixturesEdge

#print axioms Surpyval.OffsetsMixturesEdge.offset_edge_gap
#print axioms Surpyval.OffsetsMixturesEdge.exponential_edge_gap
#print axioms Surpyval.OffsetsMixturesEdge.rayleigh_edge_gap
