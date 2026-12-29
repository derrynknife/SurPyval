import SurpyvalProofs.OtherMeasuresOffsetSlope

/-!
# Spacings with an offset: a bound on the slope at the very best limit law

`docs/proofs/other_measures.rst`, Theorem 15, and with Theorem 12 that there is no best answer. The best limit law is known to some digits only. Three slopes near by hold it in a triangle, and a slope at a point with `t < 0` then bounds the slope wanted.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetTriangle

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.GeneralLogConcave
open Surpyval.OtherMeasuresOffsetCurve Surpyval.OtherMeasuresOffsetChord Surpyval.OtherMeasuresOffsetShape Surpyval.OtherMeasuresOffsetPiece Surpyval.OtherMeasuresOffsetSlope Surpyval.OtherMeasuresOffsetBest
open Surpyval.OtherMeasuresOffsetRate (FirstKnown)

/-! ## Two tangent planes -/

/-- The product of two pairs. -/
def dot (g u : ℝ × ℝ) : ℝ := g.1 * u.1 + g.2 * u.2

/-- For a concave function the slopes at two points do not rise along the way between them. -/
lemma slopes_fall {E : Type*} [AddCommGroup E] [Module ℝ E] {f : E → ℝ} {C : Set E} (hf : ConcaveOn ℝ C f) {x y : E} (hx : x ∈ C) (hy : y ∈ C) {A B : ℝ} (hA : HasDerivAt (fun r : ℝ => f (x + r • (y - x))) A 0)
    (hB : HasDerivAt (fun r : ℝ => f (y + r • (x - y))) B 0) : 0 ≤ A + B := by
  have a := GeneralBest.le_tangent hf hx hy hA
  have b := GeneralBest.le_tangent hf hy hx hB
  linarith

/-- **Theorem 15, 1** of other_measures.rst. Where a concave function of `(a, b)` has its highest point `θ`, the slope `g` at any other point `p` has `g · (θ - p) ≥ 0`. -/
theorem best_ahead {f : ℝ × ℝ → ℝ} {C : Set (ℝ × ℝ)} (hf : ConcaveOn ℝ C f) {θ p g : ℝ × ℝ} (hθ : Highest f C θ) (hp : p ∈ C) (hg : HasDerivAt (fun r : ℝ => f (p + r • (θ - p))) (dot g (θ - p)) 0) : 0 ≤ dot g (θ - p) := by
  have a := GeneralBest.le_tangent hf hp hθ.1 hg
  linarith [hθ.2 p hp]

/-- A corner of the triangle: where two of the three products are 0. -/
noncomputable def corner (p q g h : ℝ × ℝ) : ℝ × ℝ :=
  ((dot g p * h.2 - dot h q * g.2) / (g.1 * h.2 - g.2 * h.1), (g.1 * dot h q - h.1 * dot g p) / (g.1 * h.2 - g.2 * h.1))

lemma corner_on {p q g h : ℝ × ℝ} (hd : g.1 * h.2 - g.2 * h.1 ≠ 0) : dot g (corner p q g h) = dot g p ∧ dot h (corner p q g h) = dot h q := by
  constructor
  · simp only [dot, corner]; rw [← mul_div_assoc, ← mul_div_assoc, ← add_div, div_eq_iff hd]; ring
  · simp only [dot, corner]; rw [← mul_div_assoc, ← mul_div_assoc, ← add_div, div_eq_iff hd]; ring

/-- **Theorem 15** of other_measures.rst: with 0 inside the triangle of the three slopes, the points ahead of all three are in the triangle of their corners, and a linear function of such a point is at most its highest value at a corner. -/
theorem highest_at_corner {p₁ p₂ p₃ g₁ g₂ g₃ : ℝ × ℝ} {w₁ w₂ w₃ : ℝ} (h1 : 0 < w₁) (h2 : 0 < w₂) (h3 : 0 < w₃) (e1 : w₁ * g₁.1 + w₂ * g₂.1 + w₃ * g₃.1 = 0) (e2 : w₁ * g₁.2 + w₂ * g₂.2 + w₃ * g₃.2 = 0)
    (hd : g₁.1 * g₂.2 - g₁.2 * g₂.1 ≠ 0) {θ : ℝ × ℝ} (a1 : 0 ≤ dot g₁ (θ - p₁)) (a2 : 0 ≤ dot g₂ (θ - p₂)) (a3 : 0 ≤ dot g₃ (θ - p₃)) (v : ℝ × ℝ) :
    dot v θ ≤ max (dot v (corner p₂ p₃ g₂ g₃)) (max (dot v (corner p₁ p₃ g₁ g₃)) (dot v (corner p₁ p₂ g₁ g₂))) := by
  -- all three pairs of slopes are apart
  have f1 : g₃.1 = -(w₁ * g₁.1 + w₂ * g₂.1) / w₃ := by field_simp; linarith
  have f2 : g₃.2 = -(w₁ * g₁.2 + w₂ * g₂.2) / w₃ := by field_simp; linarith
  have d23 : g₂.1 * g₃.2 - g₂.2 * g₃.1 = w₁ / w₃ * (g₁.1 * g₂.2 - g₁.2 * g₂.1) := by rw [f1, f2]; field_simp; ring
  have d13 : g₁.1 * g₃.2 - g₁.2 * g₃.1 = -(w₂ / w₃ * (g₁.1 * g₂.2 - g₁.2 * g₂.1)) := by rw [f1, f2]; field_simp; ring
  have n23 : g₂.1 * g₃.2 - g₂.2 * g₃.1 ≠ 0 := by rw [d23]; exact mul_ne_zero (by positivity) hd
  have n13 : g₁.1 * g₃.2 - g₁.2 * g₃.1 ≠ 0 := by rw [d13]; exact neg_ne_zero.2 (mul_ne_zero (by positivity) hd)
  obtain ⟨c1a, c1b⟩ := corner_on (p := p₂) (q := p₃) n23
  obtain ⟨c2a, c2b⟩ := corner_on (p := p₁) (q := p₃) n13
  obtain ⟨c3a, c3b⟩ := corner_on (p := p₁) (q := p₂) hd
  set c₁ := corner p₂ p₃ g₂ g₃
  set c₂ := corner p₁ p₃ g₁ g₃
  set c₃ := corner p₁ p₂ g₁ g₂
  have sub : ∀ g x y : ℝ × ℝ, dot g (x - y) = dot g x - dot g y := fun g x y => by simp only [dot, Prod.fst_sub, Prod.snd_sub]; ring
  rw [sub] at a1 a2 a3
  -- the three products add up to one number
  have zero : ∀ x : ℝ × ℝ, w₁ * dot g₁ x + w₂ * dot g₂ x + w₃ * dot g₃ x = 0 := fun x => by
    simp only [dot]; linear_combination x.1 * e1 + x.2 * e2
  set κ := -(w₁ * dot g₁ p₁ + w₂ * dot g₂ p₂ + w₃ * dot g₃ p₃)
  have total : w₁ * (dot g₁ θ - dot g₁ p₁) + w₂ * (dot g₂ θ - dot g₂ p₂) + w₃ * (dot g₃ θ - dot g₃ p₃) = κ := by have := zero θ; simp only [κ]; linarith
  have k0 : 0 ≤ κ := by rw [← total]; positivity
  -- two products settle a point
  have settle : ∀ x y : ℝ × ℝ, dot g₁ x = dot g₁ y → dot g₂ x = dot g₂ y → x = y := fun x y h1 h2 => by
    simp only [dot] at h1 h2
    have a : (g₁.1 * g₂.2 - g₁.2 * g₂.1) * (x.1 - y.1) = 0 := by linear_combination g₂.2 * h1 - g₁.2 * h2
    have b : (g₁.1 * g₂.2 - g₁.2 * g₂.1) * (x.2 - y.2) = 0 := by linear_combination g₁.1 * h2 - g₂.1 * h1
    exact Prod.ext (sub_eq_zero.1 ((mul_eq_zero.1 a).resolve_left hd)) (sub_eq_zero.1 ((mul_eq_zero.1 b).resolve_left hd))
  rcases k0.eq_or_lt with e | k
  · -- a single point
    have t1 := mul_nonneg h1.le a1
    have t2 := mul_nonneg h2.le a2
    have t3 := mul_nonneg h3.le a3
    have u1 : dot g₁ θ - dot g₁ p₁ = 0 := (mul_eq_zero.1 (by linarith : w₁ * (dot g₁ θ - dot g₁ p₁) = 0)).resolve_left h1.ne'
    have u2 : dot g₂ θ - dot g₂ p₂ = 0 := (mul_eq_zero.1 (by linarith : w₂ * (dot g₂ θ - dot g₂ p₂) = 0)).resolve_left h2.ne'
    rw [settle θ c₃ (by linarith) (by linarith)]
    exact (le_max_right _ _).trans (le_max_right _ _)
  · -- a mixture of the corners
    set r₁ := w₁ * (dot g₁ θ - dot g₁ p₁) / κ
    set r₂ := w₂ * (dot g₂ θ - dot g₂ p₂) / κ
    set r₃ := w₃ * (dot g₃ θ - dot g₃ p₃) / κ
    have q1 : 0 ≤ r₁ := by positivity
    have q2 : 0 ≤ r₂ := by positivity
    have q3 : 0 ≤ r₃ := by positivity
    have qs : r₁ + r₂ + r₃ = 1 := by simp only [r₁, r₂, r₃]; rw [← add_div, ← add_div, total, div_self k.ne']
    have z1 := zero c₁
    have z2 := zero c₂
    have lin : ∀ g : ℝ × ℝ, dot g (r₁ • c₁ + r₂ • c₂ + r₃ • c₃) = r₁ * dot g c₁ + r₂ * dot g c₂ + r₃ * dot g c₃ := fun g => by
      simp only [dot, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
    have m1 : w₁ * (dot g₁ c₁ - dot g₁ p₁) = κ := by rw [c1a, c1b] at z1; simp only [κ]; linarith
    have m2 : w₂ * (dot g₂ c₂ - dot g₂ p₂) = κ := by rw [c2a, c2b] at z2; simp only [κ]; linarith
    have s1 : r₁ * (dot g₁ c₁ - dot g₁ p₁) = dot g₁ θ - dot g₁ p₁ := by
      have : r₁ * κ = w₁ * (dot g₁ θ - dot g₁ p₁) := div_mul_cancel₀ _ k.ne'
      rw [← m1] at this
      exact mul_left_cancel₀ h1.ne' (by linear_combination this)
    have s2 : r₂ * (dot g₂ c₂ - dot g₂ p₂) = dot g₂ θ - dot g₂ p₂ := by
      have : r₂ * κ = w₂ * (dot g₂ θ - dot g₂ p₂) := div_mul_cancel₀ _ k.ne'
      rw [← m2] at this
      exact mul_left_cancel₀ h2.ne' (by linear_combination this)
    have e : θ = r₁ • c₁ + r₂ • c₂ + r₃ • c₃ := settle _ _ (by rw [lin, c2a, c3a]; linear_combination -s1 - dot g₁ p₁ * qs) (by rw [lin, c1a, c3b]; linear_combination -s2 - dot g₂ p₂ * qs)
    rw [e, lin]
    set M := max (dot v c₁) (max (dot v c₂) (dot v c₃))
    have b1 : dot v c₁ ≤ M := le_max_left _ _
    have b2 : dot v c₂ ≤ M := (le_max_left _ _).trans (le_max_right _ _)
    have b3 : dot v c₃ ≤ M := (le_max_right _ _).trans (le_max_right _ _)
    calc r₁ * dot v c₁ + r₂ * dot v c₂ + r₃ * dot v c₃ ≤ r₁ * M + r₂ * M + r₃ * M := by gcongr
      _ = M := by rw [← add_mul, ← add_mul, qs, one_mul]

/-! ## `V` on both sides of `t = 0` -/

variable {m l h : ℝ} {K : Law} {d : Data} {t₀ : ℝ} {σ : Fin d.k → Bool} {τ : Fin (d.k + 1) → Bool}

/-- Where `V` is a number: the linear functions for the widths and for the slopes at the ties are above 0. `t` can be below 0. -/
def Wide (m l h : ℝ) (d : Data) : Set (ℝ × ℝ × ℝ) := {q | (∀ j : Fin d.k, 0 < width m l h (d.x j.castSucc) (d.x j.succ) q) ∧ ∀ j, 2 ≤ d.n j → 0 < steep m l h (d.x j) q}

lemma wide_convex : Convex ℝ (Wide m l h d) := by
  intro q hq r hr s t hs ht hst
  have key : ∀ {f : ℝ × ℝ × ℝ → ℝ}, Straight f → 0 < f q → 0 < f r → 0 < f (s • q + t • r) := fun {f} hf h1 h2 => by
    rw [hf q r s t hs ht hst]
    rcases hs.eq_or_lt with e | e
    · have : t = 1 := by linarith
      rw [← e, this]; linarith
    · exact add_pos_of_pos_of_nonneg (mul_pos e h1) (mul_nonneg ht h2.le)
  exact ⟨fun j => key (lineOf_straight _ _) (hq.1 j) (hr.1 j), fun j hj => key (lineOf_straight _ _) (hq.2 j hj) (hr.2 j hj)⟩

/-- `V` is concave there. -/
theorem held_concave : ConcaveOn ℝ (Wide m l h d) (held m l h K d σ τ) := by
  have cv := wide_convex (m := m) (l := l) (h := h) (d := d)
  have L := law_general K
  have found : ∀ x, ConcaveOn ℝ (Wide m l h d) fun q => log (K.F (high m l h x q)) := fun x => straight_concave cv L.log_below_concave (lineAt_straight _ _) fun _ _ => mem_univ _
  have runs : ∀ x, ConcaveOn ℝ (Wide m l h d) fun q => log (1 - K.F (low m l h x q)) := fun x => straight_concave cv L.log_above_concave (lineAt_straight _ _) fun _ _ => mem_univ _
  have sd : ∀ on x, Straight (side m l h on x) := fun on x => by obtain ⟨α, β, e⟩ := side_line (m := m) (l := l) (h := h) on x; rw [e]; exact lineAt_straight _ _
  have ranges : ∀ j : Fin d.k, ConcaveOn ℝ (Wide m l h d) fun q => rangeAt m l h K (d.x j.castSucc) (d.x j.succ) (side m l h (σ j) (d.x j.castSucc) q) q := fun j => by
    refine ⟨cv, fun q hq r hr s t hs ht hst => ?_⟩
    have := L.log_range_concave.2 (show (side m l h (σ j) (d.x j.castSucc) q, side m l h (σ j) (d.x j.castSucc) q + width m l h (d.x j.castSucc) (d.x j.succ) q) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt_add_of_pos_right _ (hq.1 j))
      (show (side m l h (σ j) (d.x j.castSucc) r, side m l h (σ j) (d.x j.castSucc) r + width m l h (d.x j.castSucc) (d.x j.succ) r) ∈ {q : ℝ × ℝ | q.1 < q.2} from lt_add_of_pos_right _ (hr.1 j)) hs ht hst
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at this
    have e : width m l h (d.x j.castSucc) (d.x j.succ) (s • q + t • r) = s * width m l h (d.x j.castSucc) (d.x j.succ) q + t * width m l h (d.x j.castSucc) (d.x j.succ) r := lineOf_straight _ _ q r s t hs ht hst
    simp only [rangeAt, smul_eq_mul]
    rw [sd _ _ q r s t hs ht hst, e, show ∀ p p' A B : ℝ, s * p + t * p' + (s * A + t * B) = s * (p + A) + t * (p' + B) from fun p p' A B => by ring]
    exact this
  have ties : ∀ j, ConcaveOn ℝ (Wide m l h d) fun q => ((d.n j : ℝ) - 1) * (K.h (side m l h (τ j) (d.x j) q) + log (steep m l h (d.x j) q)) := fun j => by
    rcases (d.some_failed j).eq_or_lt with e | e
    · have : (d.n j : ℝ) - 1 = 0 := by rw [← e]; simp
      simp only [this, zero_mul]; exact concaveOn_const 0 cv
    · have n0 : 0 ≤ (d.n j : ℝ) - 1 := by have : (1:ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
                                          linarith
      exact ((straight_concave cv (log_dens_concave K) (sd _ _) fun _ _ => mem_univ _).add (straight_concave cv strictConcaveOn_log_Ioi.concaveOn (lineOf_straight _ _) fun q hq => hq.2 j e)).smul n0
  have sums : ∀ {ι : Type} [Fintype ι] {f : ι → ℝ × ℝ × ℝ → ℝ}, (∀ i, ConcaveOn ℝ (Wide m l h d) (f i)) → ConcaveOn ℝ (Wide m l h d) fun q => ∑ i, f i q := fun {ι} _ {f} hf => by
    classical
    have : ∀ s : Finset ι, ConcaveOn ℝ (Wide m l h d) fun q => ∑ i ∈ s, f i q := fun s => by
      induction s using Finset.induction_on with
      | empty => simpa using concaveOn_const (0:ℝ) cv
      | insert i s hi ih => simp only [Finset.sum_insert hi]; exact (hf i).add ih
    exact this _
  have each : ∀ c, ConcaveOn ℝ (Wide m l h d) fun q => if d.runs c then (if 0 < 1 + h * (d.age c - m) then log (1 - K.F (low m l h (d.age c) q)) else 0) else log (K.F (high m l h (d.age c) q)) := fun c => by
    by_cases h1 : d.runs c = true
    · by_cases h2 : 0 < 1 + h * (d.age c - m)
      · exact (runs (d.age c)).congr fun q _ => by simp only [h1, h2, ite_true]
      · exact (concaveOn_const (0:ℝ) cv).congr fun q _ => by simp only [h1, h2, ite_true, ite_false]
    · exact (found (d.age c)).congr fun q _ => by rw [ite_eq_right h1]
  exact ((((found _).add (sums ranges)).add (runs _)).add (sums ties)).add (sums (ι := d.C) fun c => (each c).smul (d.some_seen c).le)

/-- **Theorem 15, 2** of other_measures.rst. Let `θ` be the best limit law, `g` the slope of Theorem 14, and `(q, -ε)` with `ε > 0` a point at which `V` is a number, with the slopes `v` in `(a, b)` and `v'` in `t`. Let three points with the slopes `g₁`, `g₂`, `g₃` of the limit laws' measure have 0 inside their triangle.
Then `g` is at most `v'` and `1 / ε` times the highest value of `v · (c - q)` at the three corners `c`. -/
theorem slope_bounded (P : Piece m 0 h t₀) (ht : FirstKnown d t₀) (hr : ∀ c, d.runs c = true → 0 < 1 + h * (d.age c - m)) {θ : ℝ × ℝ} (hb : 0 < θ.2) (best : ∀ a b, 0 < b → height K m d (a, b, 0) ≤ height K m d (θ.1, θ.2, 0))
    (R : Right m 0 K d σ τ θ.1 θ.2) {g : ℝ} (hg : HasDerivAt (fun t => held m 0 h K d σ τ (θ.1, θ.2, t)) g 0)
    {q v : ℝ × ℝ} {v' ε : ℝ} (hε : 0 < ε) (hq : (q.1, q.2, -ε) ∈ Wide m 0 h d) (hv : ∀ w : ℝ × ℝ × ℝ, HasDerivAt (fun r : ℝ => held m 0 h K d σ τ ((q.1, q.2, -ε) + r • w)) (dot v (w.1, w.2.1) + v' * w.2.2) 0)
    {p₁ p₂ p₃ g₁ g₂ g₃ : ℝ × ℝ} {w₁ w₂ w₃ : ℝ} (h1 : 0 < w₁) (h2 : 0 < w₂) (h3 : 0 < w₃) (e1 : w₁ * g₁.1 + w₂ * g₂.1 + w₃ * g₃.1 = 0) (e2 : w₁ * g₁.2 + w₂ * g₂.2 + w₃ * g₃.2 = 0) (hd : g₁.1 * g₂.2 - g₁.2 * g₂.1 ≠ 0)
    (a1 : 0 ≤ dot g₁ (θ - p₁)) (a2 : 0 ≤ dot g₂ (θ - p₂)) (a3 : 0 ≤ dot g₃ (θ - p₃)) :
    g ≤ v' + 1 / ε * (max (dot v (corner p₂ p₃ g₂ g₃)) (max (dot v (corner p₁ p₃ g₁ g₃)) (dot v (corner p₁ p₂ g₁ g₂))) - dot v q) := by
  obtain ⟨G, T⟩ := ceil_touch P ht hb R
  have q0 : ((θ.1, θ.2, 0) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := ⟨hb, le_rfl, by simp [room]⟩
  have after : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  have hy : ((θ.1, θ.2, 0) : ℝ × ℝ × ℝ) ∈ Wide m 0 h d := by
    refine ⟨fun j => ?_, fun j _ => ?_⟩
    · have : place m (θ.1, θ.2, 0) (d.x j.castSucc) < place m (θ.1, θ.2, 0) (d.x j.succ) := place_lt q0 (after _) (d.ordered Fin.castSucc_lt_succ)
      simp only [place] at this
      simp only [width, lineOf]; linarith
    · simp [steep, lineOf, hb]
  -- the slope of `V` at the best is `g` in `t` and 0 in `(a, b)`
  have flat : ∀ a b, G (a, b, 0) = 0 := fun a b => by
    have s := T.slope (a, b, 0)
    have e : (fun r : ℝ => held m 0 h K d σ τ ((θ.1, θ.2, 0) + r • (a, b, 0))) =ᶠ[𝓝 0] fun r => height K m d (θ.1 + r * a, θ.2 + r * b, 0) := by
      have c : ContinuousAt (fun r : ℝ => θ.2 + r * b) 0 := by fun_prop
      filter_upwards [c.eventually_const_lt (show 0 < θ.2 + 0 * b by simpa using hb)] with r hr'
      have f1 : ((θ.1, θ.2, 0) : ℝ × ℝ × ℝ) + r • (a, b, 0) = (θ.1 + r * a, θ.2 + r * b, 0) := by simp
      rw [f1, ← ceil_at_start (K := K) P ht hr (a := θ.1 + r * a) hr']
      have same : ∀ x, low m 0 h x (θ.1 + r * a, θ.2 + r * b, 0) = high m 0 h x (θ.1 + r * a, θ.2 + r * b, 0) := fun x => by simp [low, high, lineAt]
      have sd : ∀ on x, side m 0 h on x (θ.1 + r * a, θ.2 + r * b, 0) = high m 0 h x (θ.1 + r * a, θ.2 + r * b, 0) := fun on x => by cases on <;> simp [side, same]
      simp only [held, ceil, sd, cap_same (same _)]
    have top : IsLocalMax (fun r : ℝ => height K m d (θ.1 + r * a, θ.2 + r * b, 0)) 0 := by
      have c : ContinuousAt (fun r : ℝ => θ.2 + r * b) 0 := by fun_prop
      filter_upwards [c.eventually_const_lt (show 0 < θ.2 + 0 * b by simpa using hb)] with r hr'
      simpa using best _ _ hr'
    exact top.hasDerivAt_eq_zero (s.congr_of_eventuallyEq e.symm)
  have gt : G (0, 0, 1) = g := by
    have s := T.slope (0, 0, 1)
    have e : (fun r : ℝ => held m 0 h K d σ τ ((θ.1, θ.2, 0) + r • (0, 0, 1))) = fun t => held m 0 h K d σ τ (θ.1, θ.2, t) := funext fun r => by congr 1; simp
    rw [e] at s; exact s.unique hg
  have key := slopes_fall (held_concave (K := K) (σ := σ) (τ := τ)) hq hy (hv _) (T.slope _)
  have c1 : G ((q.1, q.2, -ε) - (θ.1, θ.2, 0)) = -(ε * g) := by
    have : ((q.1, q.2, -ε) : ℝ × ℝ × ℝ) - (θ.1, θ.2, 0) = (q.1 - θ.1, q.2 - θ.2, -ε) := by simp
    rw [this, T.parts, flat, gt]; ring
  rw [c1] at key
  have c2 : dot v (((θ.1, θ.2, 0) - (q.1, q.2, -ε) : ℝ × ℝ × ℝ).1, ((θ.1, θ.2, 0) - (q.1, q.2, -ε) : ℝ × ℝ × ℝ).2.1) = dot v θ - dot v q := by simp only [dot, Prod.fst_sub, Prod.snd_sub]; ring
  have c3 : ((θ.1, θ.2, 0) - (q.1, q.2, -ε) : ℝ × ℝ × ℝ).2.2 = ε := by simp
  rw [c2, c3] at key
  have k := highest_at_corner h1 h2 h3 e1 e2 hd a1 a2 a3 v
  set M := max (dot v (corner p₂ p₃ g₂ g₃)) (max (dot v (corner p₁ p₃ g₁ g₃)) (dot v (corner p₁ p₂ g₁ g₂)))
  refine le_of_mul_le_mul_left ?_ hε
  have : ε * (v' + 1 / ε * (M - dot v q)) = ε * v' + (M - dot v q) := by field_simp
  rw [this]; linarith

/-- There always are right sides. -/
theorem right_sides (m l : ℝ) (K : Law) (d : Data) (a b : ℝ) : ∃ σ τ, Right m l K d σ τ a b := by
  classical
  refine ⟨fun j => decide (0 ≤ rangeTurn K (place m (a, b, l) (d.x j.castSucc)) (place m (a, b, l) (d.x j.succ) - place m (a, b, l) (d.x j.castSucc))), fun j => decide (0 ≤ K.h1 (place m (a, b, l) (d.x j))), fun j => ?_, fun j _ => ?_⟩
  · simp only [decide_eq_true_eq]; split_ifs with c
    · exact c
    · exact (not_le.1 c).le
  · simp only [decide_eq_true_eq]; split_ifs with c
    · exact c
    · exact (not_le.1 c).le

/-- **Theorems 12 and 14** of other_measures.rst together: if the slope of Theorem 14 is below 0 on the first piece, and all members with their offsets beyond it are below the best limit law, there is no best answer. -/
theorem no_best_with_offset {D : Family} (hD : D.logs = true) (ht : FirstKnown d t₀) (hc : Clear d t₀) (h3 : (1 ≤ d.k ∧ t₀ < d.x 0) ∨ 2 ≤ d.k) (hm : t₀ < m) (P : Piece m 0 h t₀) (hr : ∀ c, d.runs c = true → 0 < 1 + h * (d.age c - m))
    {a₀ b₀ : ℝ} (hb : 0 < b₀) (best : ∀ a b, 0 < b → height D.law m d (a, b, 0) ≤ height D.law m d (a₀, b₀, 0)) (R : Right m 0 D.law d σ τ a₀ b₀) {g : ℝ} (hg : HasDerivAt (fun t => held m 0 h D.law d σ τ (a₀, b₀, t)) g 0) (g0 : g < 0)
    (rest : ∀ q ∈ Laws m t₀, h < q.2.2 → height D.law m d q < height D.law m d (a₀, b₀, 0)) : ¬BestMember D d t₀ := by
  have q0 : ((a₀, b₀, 0) : ℝ × ℝ × ℝ) ∈ Laws m t₀ := ⟨hb, le_rfl, by simp [room]⟩
  rcases law_is (D := D) (d := d) q0 hm hD with ⟨c, -⟩ | ⟨-, mu, sigma, hs, e⟩
  · exact absurd c (lt_irrefl _)
  have lim : BestLimit D d mu sigma := ⟨hs, fun mu' sigma' h' => by rw [← e, limit_height (m := m) h']; exact best _ _ (by positivity)⟩
  rw [offset_best_iff hD ht hc h3 lim]
  rintro ⟨γ, mu', sigma', hγ, hs', le⟩
  rw [← e, member_height (m := m) hD (hγ.trans hm) hs'] at le
  have g1 : 0 < m - γ := by linarith
  set s := 1 / (m - γ) with hs2
  have s0 : 0 < s := by positivity
  rcases le_or_gt s h with c | c
  · exact absurd le (not_le.2 (first_piece_below P ht hr hb best R hg g0 (by simp only; positivity) ⟨s0, c⟩))
  · refine absurd le (not_le.2 (rest _ ⟨by simp only; positivity, s0.le, ?_⟩ c))
    have : room m (-mu' / sigma' - log s / sigma', s / sigma', s) t₀ = (t₀ - γ) / (m - γ) := by unfold room; simp only [hs2]; field_simp; ring
    rw [this]; exact div_pos (sub_pos.2 hγ) g1

end Surpyval.OtherMeasuresOffsetTriangle

#print axioms Surpyval.OtherMeasuresOffsetTriangle.best_ahead
#print axioms Surpyval.OtherMeasuresOffsetTriangle.highest_at_corner
#print axioms Surpyval.OtherMeasuresOffsetTriangle.slope_bounded
#print axioms Surpyval.OtherMeasuresOffsetTriangle.no_best_with_offset
