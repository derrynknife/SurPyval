import SurpyvalProofs.LargerFamiliesNearNormal
import SurpyvalProofs.LargerFamiliesMeans

/-!
**Theorem 6** of larger_families.rst, the ceiling of the GeneralizedGamma: numbers known at a list of shapes bound the log-likelihood of every
member.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesShapes Surpyval.LargerFamiliesCells Surpyval.LargerFamiliesGamma
open Surpyval.LargerFamiliesNearNormal Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesTypes
open Surpyval.LargerFamiliesGammaLimits Surpyval.LargerFamiliesCeilings Surpyval.LargerFamiliesOneSided

namespace Surpyval.LargerFamiliesGammaCeiling

variable {rows : List Row} {B : ℝ}

/-! ## A cell next to the Normal -/

/-- What is known of the cell `[c - w, c + w]` within `[0, q]`, `q ≤ 1/4`: the three points `x_j` at its middle, bounds `M` for the rows' slopes held, and
a shape `c ∓ s` on each side at which the members at the three points are known; and the numbers from them, at most `B`. (The program's: each
side has its own small step, a fall below 0 counts as 0, and so does a `K` below 0.) -/
structure NormalCell (rows : List Row) (B c w : ℝ) where
  (q r η s₁ s₂ : ℝ)
  A : EuclideanSpace ℝ (Fin 2) ≃ᵃ[ℝ] ℝ × ℝ
  M : Fin 3 → Row → ℝ
  hw : 0 < w
  low : 0 ≤ c - w
  high : c + w ≤ q
  hq : q ≤ 1 / 4
  three : ThreePoints rows c A r η
  held : ∀ j, ∀ row ∈ rows, RowBelow c (A (r • third j)) q (M j row) row.known
  hs₁ : 0 < s₁ ∧ s₁ < c
  hs₂ : 0 < s₂ ∧ c + s₂ < q
  after : ∀ j, gl rows c (A (r • third j)) + max (gl rows c (A (r • third j)) - gl rows (c - s₁) (A (r • third j))) 0 / s₁ * w +
    max (bendK rows q (M j)) 0 * (w * (w + s₁)) / 2 + r ^ 2 * (1 + η) ≤ B
  before : ∀ j, gl rows c (A (r • third j)) + max (gl rows c (A (r • third j)) - gl rows (c + s₂) (A (r • third j))) 0 / s₂ * w +
    max (bendK rows q (M j)) 0 * (w * (w + s₂)) / 2 + r ^ 2 * (1 + η) ≤ B

lemma step_le {v d K t w s z : ℝ} (ht : 0 < t) (htw : t ≤ w) (hs : 0 < s) (h : v + max d 0 / s * w + max K 0 * (w * (w + s)) / 2 + z ≤ B) :
    v + t / s * d + K * (t * (t + s)) / 2 + z ≤ B := by
  have a1 : t / s * d ≤ max d 0 / s * w := by
    calc t / s * d ≤ t / s * max d 0 := mul_le_mul_of_nonneg_left (le_max_left _ _) (by positivity)
      _ = max d 0 / s * t := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left htw (div_nonneg (le_max_right _ _) hs.le)
  have a2 : K * (t * (t + s)) ≤ max K 0 * (w * (w + s)) := by
    have p : 0 ≤ t * (t + s) := by positivity
    calc _ ≤ max K 0 * (t * (t + s)) := mul_le_mul_of_nonneg_right (le_max_left _ _) p
      _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul htw (by linarith) (by positivity) (ht.le.trans htw)) (le_max_right _ _)
  linarith

lemma ggLaw_density (Q : ℝ) {p : ℝ × ℝ} (hp : 0 < p.1) : IsDensity (placed (ggLaw 0 1 Q) p.1 p.2) := by
  rw [ggLaw_placed 0 Q one_pos hp]
  obtain ⟨h1, h2, h3⟩ := ggLaw_law (mu := (0 + p.2) / p.1) Q (div_pos one_pos hp)
  exact ⟨fun y => (h1 y).le, h2, h3⟩

lemma ggLaw_possible (h : ∀ row ∈ rows, row.Legal) (Q : ℝ) {p : ℝ × ℝ} (hp : 0 < p.1) : PossibleD rows (placed (ggLaw 0 1 Q) p.1 p.2) := by
  rw [ggLaw_placed 0 Q one_pos hp]
  obtain ⟨h1, h2, h3⟩ := ggLaw_law (mu := (0 + p.2) / p.1) Q (div_pos one_pos hp)
  exact fun row hr => lik_pos h1 h2 (h row hr)

/-- The log-likelihood of a member is continuous in its shape, at 0 too. -/
lemma gl_cont (h : ∀ row ∈ rows, row.Legal) {p : ℝ × ℝ} (hp : 0 < p.1) : Continuous fun Q => gl rows Q p := by
  refine continuous_iff_seqContinuous.2 fun s Q hs => ?_
  exact logLik_tendsto (fun n => ggLaw_density (s n) hp) (ggLaw_density Q hp)
    (fun y => (ggLaw_tendsto hs tendsto_const_nhds).const_mul p.1) (ggLaw_possible h Q hp)

/-- No member with a shape in the cell is above `B`. -/
theorem below_normal_cell (h : ∀ row ∈ rows, row.Legal) {c w : ℝ} (C : NormalCell rows B c w) {b : ℝ} (hb : b ∈ Icc (c - w) (c + w))
    {p : ℝ × ℝ} (hp : 0 < p.1) : gl rows b p ≤ B := by
  have hw := C.hw
  have low := C.low
  have high := C.high
  have hc : c ∈ Ioo 0 C.q := ⟨by linarith, by linarith⟩
  have inside : ∀ b ∈ Ioo (c - w) (c + w), gl rows b p ≤ B := by
    intro b hb
    have hbq : b ∈ Ioo 0 C.q := ⟨by linarith [hb.1], by linarith [hb.2]⟩
    rcases lt_trichotomy b c with hlt | rfl | hgt
    · obtain ⟨s0, s1⟩ := C.hs₂
      obtain ⟨j, hj⟩ := ggamma_near_normal (a := c + C.s₂) (θ := (c - b) / C.s₂) C.hq ⟨by linarith [hc.1], s1⟩ hbq hc
        (div_pos (by linarith) s0) (by field_simp; ring) h C.three C.held hp
      refine hj.trans (step_le (t := c - b) (by linarith) (by linarith [hb.1]) s0 (C.before j) |> le_trans (le_of_eq ?_))
      ring
    · obtain ⟨j, hj⟩ := plane_le hc.1 h C.three p
      have h1 := all_plane hc.1 h hp (C.three.places j)
      have h2 := C.after j
      obtain ⟨s0, -⟩ := C.hs₁
      have h3 : 0 ≤ max (gl rows b (C.A (C.r • third j)) - gl rows (b - C.s₁) (C.A (C.r • third j))) 0 / C.s₁ * w :=
        mul_nonneg (div_nonneg (le_max_right _ _) s0.le) hw.le
      have h4 : 0 ≤ max (bendK rows C.q (C.M j)) 0 * (w * (w + C.s₁)) / 2 :=
        div_nonneg (mul_nonneg (le_max_right _ _) (by positivity)) (by norm_num)
      linarith
    · obtain ⟨s0, s1⟩ := C.hs₁
      obtain ⟨j, hj⟩ := ggamma_near_normal (a := c - C.s₁) (θ := (b - c) / C.s₁) C.hq ⟨by linarith, by linarith [hc.2]⟩ hbq hc
        (div_pos (by linarith) s0) (by field_simp; ring) h C.three C.held hp
      refine hj.trans (step_le (t := b - c) (by linarith) (by linarith [hb.2]) s0 (C.after j) |> le_trans (le_of_eq ?_))
      ring
  have hcl : b ∈ closure (Ioo (c - w) (c + w)) := by rw [closure_Ioo (by linarith)]; exact hb
  exact closure_minimal (s := Ioo (c - w) (c + w)) (t := {b | gl rows b p ≤ B}) inside (isClosed_le (gl_cont h hp) continuous_const) hcl

/-! ## The ages reversed -/

/-- What is known of a unit when the log ages are read the other way. -/
def flip : Known → Known
  | .failedAt y => .failedAt (-y)
  | .running y => .failedBy (-y)
  | .failedBy y => .running (-y)
  | .failedBetween l r => .failedBetween (-r) (-l)

def flipRow (row : Row) : Row := ⟨flip row.known, row.n⟩

lemma flip_legal (h : ∀ row ∈ rows, row.Legal) : ∀ row ∈ rows.map flipRow, row.Legal := by
  intro row hr
  obtain ⟨⟨known, n⟩, hr', rfl⟩ := List.mem_map.1 hr
  obtain ⟨h1, h2⟩ := h _ hr'
  refine ⟨h1, ?_⟩
  cases known with
  | failedBetween l r => exact neg_lt_neg h2
  | _ => trivial

lemma flip_lik (g : ℝ → ℝ) (known : Known) : (flip known).lik (fun y => g (-y)) = known.lik g := by
  cases known with
  | failedAt y => simp only [flip, Known.lik, neg_neg]
  | running y =>
    show ∫ z in Iic (-y), g (-z) = ∫ z in Ici y, g z
    rw [integral_Ici_eq_integral_Ioi, integral_comp_neg_Iic (-y) g, neg_neg]
  | failedBy y =>
    show ∫ z in Ici (-y), g (-z) = ∫ z in Iic y, g z
    rw [integral_Ici_eq_integral_Ioi, integral_comp_neg_Ioi (-y) g, neg_neg]
  | failedBetween l r =>
    show ∫ z in Icc (-r) (-l), g (-z) = ∫ z in Icc l r, g z
    have : Icc (-r) (-l) = Neg.neg ⁻¹' Icc l r := by ext z; simp only [mem_Icc, mem_preimage]; constructor <;> rintro ⟨a, b⟩ <;> constructor <;> linarith
    rw [this]
    exact (Measure.measurePreserving_neg volume).setIntegral_preimage_emb (MeasurableEquiv.neg ℝ).measurableEmbedding g (Icc l r)

lemma flip_logLik (g : ℝ → ℝ) : logLik (rows.map flipRow) (fun y => g (-y)) = logLik rows g := by
  simp only [logLik, List.map_map]
  refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  show row.n * log ((flip row.known).lik fun y => g (-y)) = _
  rw [flip_lik]

lemma ggLaw_flip (Q w : ℝ) : ggLaw 0 1 (-Q) w = ggLaw 0 1 Q (-w) := by
  rcases eq_or_ne Q 0 with rfl | hQ
  · simp [ggLaw]
  · rw [ggLaw, ggLaw, ite_eq_right (neg_ne_zero.2 hQ), ite_eq_right hQ, ggamma_reversed, neg_zero]

/-- The member with `-Q` on the ages reversed. -/
lemma gl_flip (Q : ℝ) (p : ℝ × ℝ) : gl rows Q p = gl (rows.map flipRow) (-Q) (p.1, -p.2) := by
  rw [gl, gl, ← flip_logLik]
  congr 1
  ext y
  simp only [placed]
  rw [ggLaw_flip]; congr 2; ring

/-! ## The ceiling -/

/-- The numbers of `|Q| ≥ 1/4`: the shape `k = 1 / Q² ≤ 16` is in a cell of Lemma 3 with Theorem 4, or in the one down to 0. -/
inductive Covered (rows : List Row) (B k : ℝ) : Prop
  | zero (k₂ : ℝ) (hk : k ≤ k₂) (cell : CellBelow0 (fun k => total rows * gc k) (fun k => top (ggW rows) k - total rows * gc k) B k₂)
  | cell (k₁ k₂ : ℝ) (hk : k ∈ Icc k₁ k₂) (h0 : 0 < k₁)
      (cell : CellBelow (Ioi 0) (fun k => total rows * gc k) (fun k => top (ggW rows) k - total rows * gc k) B k₁ k₂ ∨
        CellAfter (Ioi 0) (fun k => total rows * gc k) (fun k => top (ggW rows) k - total rows * gc k) B k₁ k₂ ∨
        CellBefore (Ioi 0) (fun k => total rows * gc k) (fun k => top (ggW rows) k - total rows * gc k) B k₁ k₂)

lemma ggW_mem (rows : List Row) {p : ℝ × ℝ × ℝ} (hp : p ∈ Params) : ggamma (p.2.2 / p.2.1) (√p.1 / p.2.1) (1 / √p.1) ∈ GG := by
  have h1 : 0 < √p.1 := sqrt_pos.2 hp.1
  refine ⟨p.2.2 / p.2.1, √p.1 / p.2.1, 1 / √p.1, div_pos h1 hp.2, ?_⟩
  ext y; rw [ggLaw, ite_eq_right (by positivity)]

lemma gg_topBdd (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) : TopBdd (ggW rows) := by
  obtain ⟨K, hK2, high⟩ := Surpyval.LargerFamiliesBounded.high_bound gg_laws h hno 0
  have hN := Surpyval.LargerFamiliesBounded.total_nonneg h
  have hK0 : 0 ≤ log K := log_nonneg (by linarith)
  refine fun k hk => ⟨total rows * log K, ?_⟩
  rintro _ ⟨z, ⟨hz, -⟩, rfl⟩
  have hg := ggW_mem rows hz
  rcases le_total 0 (ggW rows z) with h0 | h0
  swap
  · exact h0.trans (mul_nonneg hN hK0)
  obtain ⟨t, ht⟩ := gg_continuous hg
  have hKt := high _ hg h0 t ht
  rw [ggW, logLik, total, ← List.sum_map_mul_right]
  refine List.sum_le_sum fun row hrow => mul_le_mul_of_nonneg_left ?_ (h row hrow).1.le
  exact log_le_log (lik_pos ht.pos ht.integrable (h row hrow)) ((Surpyval.LargerFamiliesBounded.lik_le ht row.known).trans (max_le hKt (by linarith)))

lemma below_of_covered (h : ∀ row ∈ rows, row.Legal) (hb : TopBdd (ggW rows)) {k : ℝ} (hk : 0 < k) (hc : Covered rows B k) : top (ggW rows) k ≤ B := by
  have conc := top_concave (gg_rest_concave h) hb
  have conv := gg_shape_convex h
  have zero : Tendsto (fun k => total rows * gc k) (𝓝[>] 0) (𝓝 0) := by simpa using gc_tendsto.const_mul (total rows)
  rcases hc with ⟨k₂, hk2, cell⟩ | ⟨k₁, k₂, hk2, h0, cell⟩
  · have := families_cell_below_zero conc (conv.subset (fun x hx => hx.1) (convex_Ioc 0 k₂)) zero cell hk hk2
    simpa using this
  · have cv := conv.subset (fun x hx => h0.trans_le hx.1 : Icc k₁ k₂ ⊆ Ioi 0) (convex_Icc k₁ k₂)
    rcases cell with c | c | c
    · have := families_cell_below conc cv c hk2; simpa using this
    · have := families_cell_after conc cv c hk2 hk; simpa using this
    · have := families_cell_before conc cv c hk2 hk; simpa using this

/-- One side: the shapes from 0 on. -/
structure Side (rows : List Row) (B : ℝ) : Prop where
  /-- `Q` from 0 to `1/4` is in cells of Theorem 5 -/
  near : ∀ Q, 0 ≤ Q → Q ≤ 1 / 4 → ∃ c w, Q ∈ Icc (c - w) (c + w) ∧ Nonempty (NormalCell rows B c w)
  /-- and `k = 1 / Q²` from 0 to 16 in those of Lemma 3 -/
  far : ∀ k, 0 < k → k ≤ 16 → Covered rows B k

lemma below_side (h : ∀ row ∈ rows, row.Legal) (hb : TopBdd (ggW rows)) (S : Side rows B) {Q : ℝ} (hQ : 0 ≤ Q) {p : ℝ × ℝ} (hp : 0 < p.1) :
    gl rows Q p ≤ B := by
  rcases le_total Q (1 / 4) with h1 | h1
  · obtain ⟨c, w, hm, ⟨C⟩⟩ := S.near Q hQ h1
    exact below_normal_cell h C hm hp
  · have hQ0 : 0 < Q := by linarith
    have hk : 0 < 1 / Q ^ 2 := by positivity
    have hk1 : 1 / Q ^ 2 ≤ 16 := by rw [div_le_iff₀ (by positivity)]; nlinarith
    have hs : √(1 / Q ^ 2) = 1 / Q := by rw [sqrt_eq_iff_mul_self_eq hk.le (by positivity)]; field_simp
    refine le_trans ?_ (below_of_covered h hb hk (S.far _ hk hk1))
    -- the member as one with `k`, `ρ / Q` and `a / Q`
    have hz : ((1 / Q ^ 2, p.1 / Q, p.2 / Q) : ℝ × ℝ × ℝ) ∈ Params := ⟨hk, div_pos hp hQ0⟩
    have := le_top hb hz
    refine le_trans (le_of_eq ?_) this
    rw [gl, ggLaw_placed 0 Q one_pos hp, ggW]
    simp only [hs, zero_add]
    congr 1
    ext y
    rw [ggLaw, ite_eq_right hQ0.ne']
    congr 1 <;> field_simp

lemma flip_no (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) : ¬∃ t, ∀ row ∈ rows.map flipRow, t ∈ row.known.range := by
  rintro ⟨t, ht⟩
  refine hno ⟨-t, fun row hr => ?_⟩
  have := ht (flipRow row) (List.mem_map_of_mem hr)
  obtain ⟨known, n⟩ := row
  cases known with
  | failedAt y => have h : t = -y := this; show -t = y; linarith
  | running y => have h : t ≤ -y := this; show y ≤ -t; linarith
  | failedBy y => have h : -y ≤ t := this; show -t ≤ y; linarith
  | failedBetween l r => obtain ⟨h1, h2⟩ : -r ≤ t ∧ t ≤ -l := this; exact ⟨by linarith, by linarith⟩

/-- **Theorem 6** of larger_families.rst, first half. If the numbers of the cells of Theorem 5 on `|Q| ≤ 1/4`, and those of Lemma 3 with Theorem 4 on
`|Q| ≥ 1/4` down to `k = 1 / Q² = 0`, are at most `B`, for `Q ≥ 0` on the rows and for `Q ≤ 0` on the rows with the log ages reversed, no member of
the family has a log-likelihood above `B`. (With `B` the log-likelihood of the fit and `ε`: no parameter values are above the fit by more than
`ε`.) -/
theorem ggamma_ceiling (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) (S : Side rows B)
    (S' : Side (rows.map flipRow) B) : ∀ g ∈ GG, logLik rows g ≤ B := by
  rintro g ⟨mu, s, Q, hs, rfl⟩
  have hr : 0 < 1 / s := by positivity
  have e : ggLaw mu s Q = placed (ggLaw 0 1 Q) (1 / s) (mu / s) := by
    rw [ggLaw_placed 0 Q one_pos hr]; congr 1 <;> field_simp; ring
  rw [e]
  show gl rows Q (1 / s, mu / s) ≤ B
  rcases le_total 0 Q with hQ | hQ
  · exact below_side h (gg_topBdd h hno) S hQ hr
  · rw [gl_flip]
    exact below_side (flip_legal h) (gg_topBdd (flip_legal h) (flip_no hno)) S' (by linarith) hr

/-- What is known of the limit laws: the member `g` is no lower than any under which the data are possible. -/
def AboveLimits (rows : List Row) (g : ℝ → ℝ) : Prop :=
  ∀ m r, 0 < r → (PossibleD rows (powerLaw m r) → logLik rows (powerLaw m r) ≤ logLik rows g) ∧
    (PossibleD rows (paretoLaw m r) → logLik rows (paretoLaw m r) ≤ logLik rows g)

/-- **Theorem 6**, second half: a member that is no lower than both limit laws, and than `V` where every row is one-sided, shows that there is a best
answer. -/
theorem ggamma_exists (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) {g : ℝ → ℝ} (hg : g ∈ GG)
    (hlim : AboveLimits rows g)
    (hV : (∃ row ∈ rows, Surpyval.LargerFamiliesBounded.Near row.known) ∨ OneSided rows ∧ level rows ≤ logLik rows g) :
    ∃ g, IsBest GG rows g := by
  rcases hV with hn | ⟨hs, hV⟩
  · exact (gg_best_iff h hno hn).2 ⟨g, hg, hlim⟩
  · exact Surpyval.LargerFamiliesMeans.gg_best_one_sided h hs hno hg hV hlim

end Surpyval.LargerFamiliesGammaCeiling

#print axioms Surpyval.LargerFamiliesGammaCeiling.ggamma_ceiling
#print axioms Surpyval.LargerFamiliesGammaCeiling.ggamma_exists
