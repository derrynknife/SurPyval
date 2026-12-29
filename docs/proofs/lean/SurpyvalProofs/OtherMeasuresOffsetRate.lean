import SurpyvalProofs.OtherMeasuresSpacings
import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.AdditiveLines

/-!
# Spacings: an Exponential or a Rayleigh with an offset

`docs/proofs/other_measures.rst`, Theorem 10. With `z = b x - a` the offset is `a / b`, and `b` is the rate of the Exponential, or 1 over the scale of the Rayleigh. Both laws of `z` begin at 0: that is `HalfLaw`. The members
are those with `z > 0` at the first age `t₀` by which some unit is known to have failed.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetRate

open Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresSpacings
open Surpyval.FirstPageFamilies

/-! ## The two laws -/

/-- A law that begins at 0, with the chance `1 - e ^ (- H z)` to have failed by `z`, and the density `g`. -/
structure HalfLaw where
  H : ℝ → ℝ
  g : ℝ → ℝ
  ψ : ℝ → ℝ
  dens : ∀ z, 0 < z → HasDerivAt (fun z => 1 - exp (-H z)) (g z) z
  slope : ∀ z, 0 < z → HasDerivAt g (g z * ψ z) z
  pos : ∀ z, 0 < z → 0 < g z
  falls : AntitoneOn ψ (Ioi 0)
  below : ∀ z, 0 < z → ψ z * (1 - exp (-H z)) < g z
  small : ∀ z, 0 < z → g z ≤ 1
  still : ConvexOn ℝ univ fun z => H (max z 0)
  zero : H 0 = 0
  above : ∀ z, 0 < z → 0 < H z
  grow : ∀ z, 0 < z → z - 1 / 2 ≤ H z
  begins : ∀ z, 0 < z → 1 - exp (-H z) ≤ z
  bends : (∀ p, 0 < p → StrictConcaveOn ℝ (Ioi p) fun q => log ((1 - exp (-H q)) - (1 - exp (-H p)))) ∨ StrictConvexOn ℝ (Ioi 0) H

namespace HalfLaw

variable (L : HalfLaw)

/-- The chance to have failed by `z`: 0 before the law begins. -/
noncomputable def F (z : ℝ) : ℝ := 1 - exp (-L.H (max z 0))

variable {L}

lemma F_of_pos {z : ℝ} (hz : 0 < z) : L.F z = 1 - exp (-L.H z) := by rw [F, max_eq_left hz.le]

lemma F_pos {z : ℝ} (hz : 0 < z) : 0 < L.F z := by
  rw [F_of_pos hz]; exact sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (L.above z hz)))

lemma F_lt_one (z : ℝ) : L.F z < 1 := sub_lt_self _ (exp_pos _)

lemma dens' {z : ℝ} (hz : 0 < z) : HasDerivAt L.F (L.g z) z :=
  (L.dens z hz).congr_of_eventuallyEq (by filter_upwards [lt_mem_nhds hz] with y hy using F_of_pos hy)

lemma F_lt {p q : ℝ} (hp : 0 < p) (h : p < q) : L.F p < L.F q := by
  have m : StrictMonoOn L.F (Ioi 0) := strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun z hz => (dens' hz).continuousAt.continuousWithinAt) fun z hz => by
    rw [interior_Ioi] at hz; rw [(dens' hz).deriv]; exact L.pos z hz
  exact m hp (hp.trans h) h

/-- What failed between two places is at most the way between them. -/
lemma F_way {p q : ℝ} (hp : 0 < p) (h : p < q) : L.F q - L.F p ≤ q - p := by
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope L.F L.g h (fun z hz => (dens' (hp.trans_le hz.1)).continuousAt.continuousWithinAt) fun z hz => dens' (hp.trans hz.1)
  have := L.small c (hp.trans hc.1)
  rw [e, div_le_one (sub_pos.2 h)] at this; exact this

/-- The log of the density is concave. -/
lemma log_g_concave : ConcaveOn ℝ (Ioi 0) fun z => log (L.g z) := by
  have hd : ∀ z ∈ Ioi (0:ℝ), HasDerivAt (fun z => log (L.g z)) (L.ψ z) z := fun z hz =>
    ((L.slope z hz).log (L.pos z hz).ne').congr_deriv (mul_div_cancel_left₀ _ (L.pos z hz).ne')
  refine AntitoneOn.concaveOn_of_deriv (convex_Ioi 0) (fun z hz => (hd z hz).continuousAt.continuousWithinAt)
    (fun z hz => by rw [interior_Ioi] at hz; exact (hd z hz).differentiableAt.differentiableWithinAt) fun x hx y hy hxy => ?_
  rw [interior_Ioi] at hx hy
  rw [(hd x hx).deriv, (hd y hy).deriv]; exact L.falls hx hy hxy

/-- The log of the chance to have failed is strictly concave. -/
lemma log_F_concave : StrictConcaveOn ℝ (Ioi 0) fun z => log (L.F z) := by
  refine GeneralBest.strictConcaveOn_of_derivs (f' := fun z => L.g z / L.F z) (f'' := fun z => L.g z * (L.ψ z * L.F z - L.g z) / L.F z ^ 2) (convex_Ioi 0) fun z hz => ⟨(dens' hz).log (F_pos hz).ne', ?_, ?_⟩
  · exact ((L.slope z hz).div (dens' hz) (F_pos hz).ne').congr_deriv (by ring)
  · have := L.below z hz
    rw [← F_of_pos hz] at this
    exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (L.pos z hz) (by linarith)) (pow_pos (F_pos hz) 2)

/-- The ranges. -/
def ranges : Set (ℝ × ℝ) := {q | 0 < q.1 ∧ q.1 < q.2}

lemma convex_ranges : Convex ℝ ranges := by
  have e : ranges = LinearMap.fst ℝ ℝ ℝ ⁻¹' Ioi 0 ∩ (LinearMap.snd ℝ ℝ ℝ - LinearMap.fst ℝ ℝ ℝ) ⁻¹' Ioi 0 := by ext q; simp [ranges]
  rw [e]
  exact ((convex_Ioi (0:ℝ)).linear_preimage _).inter ((convex_Ioi (0:ℝ)).linear_preimage _)

/-- The log of the chance of a range is concave in its two ends. -/
lemma log_range_concave : ConcaveOn ℝ ranges fun q => log (L.F q.2 - L.F q.1) := by
  refine GeneralBest.concaveOn_of_lines convex_ranges fun x hx y hy => ?_
  let A := fun t : ℝ => x.1 + t * (y.1 - x.1)
  let B := fun t : ℝ => x.2 + t * (y.2 - x.2)
  let d1 := fun t => ((y.2 - x.2) * L.g (B t) - (y.1 - x.1) * L.g (A t)) / (L.F (B t) - L.F (A t))
  let d2 := fun t => (((y.2 - x.2) ^ 2 * (L.g (B t) * L.ψ (B t)) - (y.1 - x.1) ^ 2 * (L.g (A t) * L.ψ (A t))) * (L.F (B t) - L.F (A t)) - ((y.2 - x.2) * L.g (B t) - (y.1 - x.1) * L.g (A t)) ^ 2) / (L.F (B t) - L.F (A t)) ^ 2
  refine ⟨d1, d2, fun t ht => ?_⟩
  have m := convex_ranges hx hy (sub_nonneg.2 ht.2) ht.1 (sub_add_cancel 1 t)
  have eA : ((1 - t) • x + t • y).1 = A t := by simp only [A, Prod.fst_add, Prod.smul_fst, smul_eq_mul]; ring
  have eB : ((1 - t) • x + t • y).2 = B t := by simp only [B, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
  have hA0 : 0 < A t := eA ▸ m.1
  have hAB : A t < B t := by have := m.2; rwa [eA, eB] at this
  have hB0 := hA0.trans hAB
  have hA : HasDerivAt A (y.1 - x.1) t := (((hasDerivAt_id t).mul_const (y.1 - x.1)).const_add x.1).congr_deriv (one_mul _)
  have hB : HasDerivAt B (y.2 - x.2) t := (((hasDerivAt_id t).mul_const (y.2 - x.2)).const_add x.2).congr_deriv (one_mul _)
  have hH : HasDerivAt (fun t => L.F (B t) - L.F (A t)) ((y.2 - x.2) * L.g (B t) - (y.1 - x.1) * L.g (A t)) t :=
    (((dens' hB0).comp t hB).sub ((dens' hA0).comp t hA)).congr_deriv (by ring)
  have hG : HasDerivAt (fun t => (y.2 - x.2) * L.g (B t) - (y.1 - x.1) * L.g (A t)) ((y.2 - x.2) ^ 2 * (L.g (B t) * L.ψ (B t)) - (y.1 - x.1) ^ 2 * (L.g (A t) * L.ψ (A t))) t :=
    ((((L.slope _ hB0).comp t hB).const_mul _).sub (((L.slope _ hA0).comp t hA).const_mul _)).congr_deriv (by ring)
  have pos := sub_pos.2 (F_lt (L := L) hA0 hAB)
  refine ⟨hH.log pos.ne', (hG.div hH pos.ne').congr_deriv (by simp only [d2]; ring), div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg _)⟩
  -- the ends move at two speeds
  obtain ⟨c, hc, e⟩ := exists_ratio_hasDerivAt_eq_ratio_slope L.F L.g hAB (fun x hx => (dens' (hA0.trans_le hx.1)).continuousAt.continuousWithinAt) (fun x hx => dens' (hA0.trans hx.1)) L.g (fun z => L.g z * L.ψ z)
    (fun x hx => (L.slope x (hA0.trans_le hx.1)).continuousAt.continuousWithinAt) (fun x hx => L.slope x (hA0.trans hx.1))
  have c0 : 0 < c := hA0.trans hc.1
  have e' : L.g (B t) - L.g (A t) = (L.F (B t) - L.F (A t)) * L.ψ c := mul_right_cancel₀ (L.pos c c0).ne' (by linear_combination e)
  set α := y.1 - x.1
  set β := y.2 - x.2
  have split : (β ^ 2 * (L.g (B t) * L.ψ (B t)) - α ^ 2 * (L.g (A t) * L.ψ (A t))) * (L.F (B t) - L.F (A t)) - (β * L.g (B t) - α * L.g (A t)) ^ 2 =
      -(β ^ 2 * L.g (B t) * ((L.F (B t) - L.F (A t)) * (L.ψ c - L.ψ (B t)))) - α ^ 2 * L.g (A t) * ((L.F (B t) - L.F (A t)) * (L.ψ (A t) - L.ψ c)) - L.g (A t) * L.g (B t) * (α - β) ^ 2 := by
    linear_combination (-(β ^ 2 * L.g (B t)) + α ^ 2 * L.g (A t)) * e'
  rw [split]
  have p1 := sub_nonneg.2 (L.falls c0 hB0 hc.2.le)
  have p2 := sub_nonneg.2 (L.falls hA0 c0 hc.1.le)
  have ga := L.pos _ hA0
  have gb := L.pos _ hB0
  have : 0 ≤ β ^ 2 * L.g (B t) * ((L.F (B t) - L.F (A t)) * (L.ψ c - L.ψ (B t))) := mul_nonneg (mul_nonneg (sq_nonneg _) gb.le) (mul_nonneg pos.le p1)
  have : 0 ≤ α ^ 2 * L.g (A t) * ((L.F (B t) - L.F (A t)) * (L.ψ (A t) - L.ψ c)) := mul_nonneg (mul_nonneg (sq_nonneg _) ga.le) (mul_nonneg pos.le p2)
  have : 0 ≤ L.g (A t) * L.g (B t) * (α - β) ^ 2 := by positivity
  linarith

end HalfLaw

open HalfLaw

/-- The unit Exponential. -/
noncomputable def exponential : HalfLaw where
  H z := z
  g z := exp (-z)
  ψ _ := -1
  dens z _ := ((hasDerivAt_neg z).exp.const_sub 1).congr_deriv (by ring)
  slope z _ := (hasDerivAt_neg z).exp
  pos z _ := exp_pos _
  falls _ _ _ _ _ := le_rfl
  below z _ := by linarith
  small z hz := exp_le_one_iff.2 (by linarith)
  still := (convexOn_id convex_univ).sup (convexOn_const 0 convex_univ)
  zero := rfl
  above _ h := h
  grow z _ := by linarith
  begins z _ := by linarith [add_one_le_exp (-z)]
  bends := Or.inl fun p _ => by
    have k : StrictConcaveOn ℝ (Ioi p) fun q => -p + log (1 - exp (-(q - p))) := by
      refine ⟨convex_Ioi p, fun x hx y hy hxy s t hs ht hst => ?_⟩
      have := AdditiveLines.chance_strictConcave.2 (show x - p ∈ Ioi 0 from sub_pos.2 (show p < x from hx)) (show y - p ∈ Ioi 0 from sub_pos.2 (show p < y from hy)) (fun h => hxy (sub_left_injective h)) hs ht hst
      simp only [smul_eq_mul] at this ⊢
      rw [show s * x + t * y - p = s * (x - p) + t * (y - p) by linear_combination p * hst]
      have : s * (-p) + t * (-p) = -p := by linear_combination (-p) * hst
      linarith
    refine k.congr fun q hq => ?_
    have h : 0 < 1 - exp (-(q - p)) := sub_pos.2 (exp_lt_one_iff.2 (by have : p < q := hq; linarith))
    simp only
    rw [show 1 - exp (-q) - (1 - exp (-p)) = exp (-p) * (1 - exp (-(q - p))) by rw [mul_sub, mul_one, ← exp_add]; ring_nf, log_mul (exp_pos _).ne' h.ne', log_exp]

/-- The unit Rayleigh. -/
noncomputable def rayleigh : HalfLaw where
  H z := z ^ 2 / 2
  g z := z * exp (-(z ^ 2 / 2))
  ψ z := 1 / z - z
  dens z _ := ((((hasDerivAt_pow 2 z).div_const 2).neg.exp).const_sub 1).congr_deriv (by simp only [Pi.neg_apply]; push_cast; ring)
  slope z hz := ((hasDerivAt_id z).mul (((hasDerivAt_pow 2 z).div_const 2).neg.exp)).congr_deriv (by simp only [id, Pi.neg_apply]; push_cast; field_simp; ring)
  pos z hz := by positivity
  falls x hx y hy h := by have := one_div_le_one_div_of_le hx h; simp only; linarith
  below z hz := by
    have k := add_one_lt_exp (show -(z ^ 2 / 2) ≠ 0 by have := pow_pos hz 2; linarith [this, neg_lt_zero.2 (half_pos this)] |> fun h => h)
    have e : z * exp (-(z ^ 2 / 2)) - (1 / z - z) * (1 - exp (-(z ^ 2 / 2))) = (z ^ 2 - 1 + exp (-(z ^ 2 / 2))) / z := by field_simp; ring
    have : 0 < (z ^ 2 - 1 + exp (-(z ^ 2 / 2))) / z := div_pos (by have := pow_pos hz 2; linarith) hz
    linarith
  small z hz := by
    have k := add_one_le_exp (z ^ 2 / 2)
    have e : exp (z ^ 2 / 2) * exp (-(z ^ 2 / 2)) = 1 := by rw [← exp_add]; simp
    calc z * exp (-(z ^ 2 / 2)) ≤ exp (z ^ 2 / 2) * exp (-(z ^ 2 / 2)) := mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg (z - 1)]) (exp_pos _).le
      _ = 1 := e
  still := by
    have h : ConvexOn ℝ univ fun z : ℝ => max z 0 := (convexOn_id convex_univ).sup (convexOn_const 0 convex_univ)
    refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
    have k := h.2 (mem_univ x) (mem_univ y) hs ht hst
    simp only [smul_eq_mul] at k ⊢
    have m0 : 0 ≤ max (s * x + t * y) 0 := le_max_right _ _
    have q : (s * max x 0 + t * max y 0) ^ 2 ≤ s * max x 0 ^ 2 + t * max y 0 ^ 2 := by
      have : s * max x 0 ^ 2 + t * max y 0 ^ 2 - (s * max x 0 + t * max y 0) ^ 2 = s * t * (max x 0 - max y 0) ^ 2 := by
        obtain rfl : t = 1 - s := by linarith
        ring
      nlinarith [mul_nonneg (mul_nonneg hs ht) (sq_nonneg (max x 0 - max y 0))]
    have := pow_le_pow_left₀ m0 k 2
    linarith
  zero := by norm_num
  above z hz := by positivity
  grow z _ := by nlinarith [sq_nonneg (z - 1)]
  begins z hz := by
    rcases le_total z 1 with h | h
    · nlinarith [add_one_le_exp (-(z ^ 2 / 2))]
    · linarith [exp_pos (-(z ^ 2 / 2))]
  bends := Or.inr ⟨convex_Ioi 0, fun x _ y _ hxy s t hs ht hst => by
    simp only [smul_eq_mul]
    have : s * (x ^ 2 / 2) + t * (y ^ 2 / 2) - (s * x + t * y) ^ 2 / 2 = s * t * (x - y) ^ 2 / 2 := by
      obtain rfl : t = 1 - s := by linarith
      ring
    have : 0 < s * t * (x - y) ^ 2 / 2 := by have := sq_pos_of_ne_zero (sub_ne_zero.2 hxy); positivity
    linarith⟩

/-! ## The rows -/

variable (L : HalfLaw)

/-- The members: `(a, b)` with `b > 0` and `b t₀ - a > 0`. -/
def Members (t₀ : ℝ) : Set (ℝ × ℝ) := {p | 0 < p.2 ∧ 0 < p.2 * t₀ - p.1}

/-- What is known of the unit is of an age from `t₀` on, if it says that the unit failed. -/
def Later (t₀ : ℝ) : Seen → Prop
  | .failedAt x => t₀ ≤ x
  | .failedBy x => t₀ ≤ x
  | .running _ => True
  | .failedBetween p q => t₀ ≤ p ∧ p < q

/-- What a unit adds. -/
noncomputable def value (k : Seen) (p : ℝ × ℝ) : ℝ := log (LS.seenChance (fun x => L.F (p.2 * x - p.1)) (fun x => p.2 * L.g (p.2 * x - p.1)) k)

/-- The log-likelihood of rows. -/
noncomputable def total (rows : List Units) (p : ℝ × ℝ) : ℝ := (rows.map fun u => u.n * value L u.seen p).sum

variable {L} {t₀ : ℝ}

lemma place_pos {p : ℝ × ℝ} (hp : p ∈ Members t₀) {x : ℝ} (hx : t₀ ≤ x) : 0 < p.2 * x - p.1 := by
  have := mul_le_mul_of_nonneg_left hx hp.1.le; linarith [hp.2]

lemma members_convex : Convex ℝ (Members t₀) := by
  rintro p ⟨p1, p2⟩ q ⟨q1, q2⟩ s t hs ht hst
  have key : ∀ {A B : ℝ}, 0 < A → 0 < B → 0 < s * A + t * B := fun {A B} hA hB => by
    rcases hs.eq_or_lt with e | e
    · have : t = 1 := by linarith
      rw [← e, this]; linarith
    · exact add_pos_of_pos_of_nonneg (mul_pos e hA) (mul_nonneg ht hB.le)
  constructor
  · simpa using key p1 q1
  · have := key p2 q2
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; linarith

lemma members_open : IsOpen (Members t₀) :=
  (isOpen_lt (f := fun _ : ℝ × ℝ => (0:ℝ)) continuous_const continuous_snd).inter (isOpen_lt (f := fun _ : ℝ × ℝ => (0:ℝ)) (g := fun p => p.2 * t₀ - p.1) continuous_const (by fun_prop))

/-- The place `b x - a` is linear in `(a, b)`. -/
noncomputable def placeMap (x : ℝ) : ℝ × ℝ →ₗ[ℝ] ℝ := x • LinearMap.snd ℝ ℝ ℝ - LinearMap.fst ℝ ℝ ℝ

lemma placeMap_eq (x : ℝ) (p : ℝ × ℝ) : placeMap x p = p.2 * x - p.1 := by simp [placeMap, mul_comm]

lemma value_concave {k : Seen} (hk : Later t₀ k) : ConcaveOn ℝ (Members t₀) (value L k) := by
  cases k with
  | failedAt x =>
    have h1 : ConcaveOn ℝ (Members t₀) fun p : ℝ × ℝ => log p.2 := by
      have := strictConcaveOn_log_Ioi.concaveOn.comp_linearMap (LinearMap.snd ℝ ℝ ℝ)
      exact this.subset (fun p hp => hp.1) members_convex
    have h2 : ConcaveOn ℝ (Members t₀) fun p : ℝ × ℝ => log (L.g (p.2 * x - p.1)) := by
      have := (log_g_concave (L := L)).comp_linearMap (placeMap x)
      refine (this.subset (fun p hp => ?_) members_convex).congr fun p _ => by simp only [Function.comp_apply, placeMap_eq]
      rw [mem_preimage, placeMap_eq]; exact place_pos hp hk
    refine (h1.add h2).congr fun p hp => ?_
    simp only [Pi.add_apply, value, LS.seenChance]
    rw [log_mul hp.1.ne' (L.pos _ (place_pos hp hk)).ne']
  | failedBy x =>
    have := (log_F_concave (L := L)).concaveOn.comp_linearMap (placeMap x)
    refine (this.subset (fun p hp => ?_) members_convex).congr fun p _ => by simp only [Function.comp_apply, placeMap_eq]; rfl
    rw [mem_preimage, placeMap_eq]; exact place_pos hp hk
  | running x =>
    have := (L.still.neg).comp_linearMap (placeMap x)
    refine (this.subset (fun p _ => mem_univ _) members_convex).congr fun p _ => ?_
    simp only [Function.comp_apply, placeMap_eq, Pi.neg_apply, value, LS.seenChance, HalfLaw.F, sub_sub_cancel, log_exp]
  | failedBetween r q =>
    have := (log_range_concave (L := L)).comp_linearMap ((placeMap r).prod (placeMap q))
    refine (this.subset (fun p hp => ?_) members_convex).congr fun p _ => by simp only [Function.comp_apply, LinearMap.prod_apply, Function.prod_apply, placeMap_eq]; rfl
    simp only [mem_preimage, LinearMap.prod_apply, Function.prod_apply, placeMap_eq, ranges, mem_ofPred_eq]
    exact ⟨place_pos hp hk.1, by have := mul_lt_mul_of_pos_left hk.2 hp.1; linarith⟩

lemma total_concave {rows : List Units} (h : ∀ u ∈ rows, 0 < u.n ∧ Later t₀ u.seen) : ConcaveOn ℝ (Members t₀) (total L rows) := by
  induction rows with
  | nil => exact (concaveOn_const (0:ℝ) (members_convex (t₀ := t₀))).congr fun p _ => by simp [total]
  | cons u k ih =>
    have := ((value_concave (L := L) (h u (by simp)).2).smul (h u (by simp)).1.le).add (ih fun v hv => h v (by simp [hv]))
    exact this.congr fun p _ => by simp [total]

/-! ## Only one -/

lemma sum_between {rows : List Units} (h : ∀ u ∈ rows, 0 < u.n ∧ Later t₀ u.seen) {p q : ℝ × ℝ} (hp : p ∈ Members t₀) (hq : q ∈ Members t₀) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1)
    (some : ∃ u ∈ rows, s * value L u.seen p + t * value L u.seen q < value L u.seen (s • p + t • q)) : s * total L rows p + t * total L rows q < total L rows (s • p + t • q) := by
  have weak : ∀ u ∈ rows, s * value L u.seen p + t * value L u.seen q ≤ value L u.seen (s • p + t • q) := fun u hu => by
    simpa using (value_concave (L := L) (h u hu).2).2 hp hq hs.le ht.le hst
  have e : s * total L rows p + t * total L rows q = (rows.map fun u => u.n * (s * value L u.seen p + t * value L u.seen q)).sum := by
    unfold total
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
    congr 1; exact List.map_congr_left fun u _ => by ring
  rw [e]
  obtain ⟨u, hu, hlt⟩ := some
  exact List.sum_lt_sum _ _ (fun v hv => mul_le_mul_of_nonneg_left (weak v hv) (h v hv).1.le) ⟨u, hu, mul_lt_mul_of_pos_left hlt (h u hu).1⟩

/-- A unit found failed, one that failed between two ages, and one still running after the second: the sum is strictly concave. -/
lemma total_strict {rows : List Units} (h : ∀ u ∈ rows, 0 < u.n ∧ Later t₀ u.seen) {x y z : ℝ} (hx : t₀ ≤ x) (hxy : x < y) (hz : x < z) (h1 : ∃ u ∈ rows, u.seen = .failedBy x) (h2 : ∃ u ∈ rows, u.seen = .failedBetween x y) (h3 : ∃ u ∈ rows, u.seen = .running z) :
    StrictConcaveOn ℝ (Members t₀) (total L rows) := by
  refine ⟨members_convex, fun p hp q hq hne s t hs ht hst => ?_⟩
  simp only [smul_eq_mul]
  refine sum_between h hp hq hs ht hst ?_
  have mid : ∀ x, (s • p + t • q).2 * x - (s • p + t • q).1 = s * (p.2 * x - p.1) + t * (q.2 * x - q.1) := fun x => by
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  by_cases e : p.2 * x - p.1 = q.2 * x - q.1
  · -- the slopes differ
    have hb : p.2 ≠ q.2 := fun hb => hne (Prod.ext (by rw [hb] at e; linarith) hb)
    have other : ∀ {v : ℝ}, x < v → p.2 * v - p.1 ≠ q.2 * v - q.1 := fun {v} hv c => hb (by
      have : (p.2 - q.2) * (v - x) = 0 := by linear_combination c - e
      exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_right (sub_ne_zero.2 hv.ne')))
    rcases L.bends with B | B
    · obtain ⟨u, hu, hs2⟩ := h2
      refine ⟨u, hu, ?_⟩
      have p0 := place_pos hp hx
      have py : p.2 * x - p.1 < p.2 * y - p.1 := by have := mul_lt_mul_of_pos_left hxy hp.1; linarith
      have qy : p.2 * x - p.1 < q.2 * y - q.1 := by rw [e]; have := mul_lt_mul_of_pos_left hxy hq.1; linarith
      have := (B _ p0).2 py qy (other hxy) hs ht hst
      have my : s * (p.2 * x - p.1) + t * (p.2 * x - p.1) = p.2 * x - p.1 := by rw [← add_mul, hst, one_mul]
      simp only [smul_eq_mul] at this
      have m0 : 0 < s * (p.2 * y - p.1) + t * (q.2 * y - q.1) := add_pos (mul_pos hs (p0.trans py)) (mul_pos ht (p0.trans qy))
      rw [hs2]
      simp only [value, LS.seenChance, mid, ← e, my]
      rw [F_of_pos p0, F_of_pos (p0.trans py), F_of_pos (p0.trans qy), F_of_pos m0]
      exact this
    · obtain ⟨u, hu, hs2⟩ := h3
      refine ⟨u, hu, ?_⟩
      have pz := place_pos hp (hx.trans hz.le)
      have qz := place_pos hq (hx.trans hz.le)
      have := B.2 (show p.2 * z - p.1 ∈ Ioi (0:ℝ) from pz) (show q.2 * z - q.1 ∈ Ioi (0:ℝ) from qz) (other hz) hs ht hst
      have m0 : 0 < s * (p.2 * z - p.1) + t * (q.2 * z - q.1) := add_pos (mul_pos hs pz) (mul_pos ht qz)
      rw [hs2]
      simp only [value, LS.seenChance, mid, HalfLaw.F, sub_sub_cancel, log_exp, max_eq_left pz.le, max_eq_left qz.le, max_eq_left m0.le]
      simp only [smul_eq_mul] at this
      linarith
  · obtain ⟨u, hu, hs1⟩ := h1
    refine ⟨u, hu, ?_⟩
    have := (log_F_concave (L := L)).2 (place_pos hp hx) (place_pos hq hx) e hs ht hst
    rw [hs1]
    simp only [value, LS.seenChance, mid]
    exact this

/-! ## There is one -/

/-- No row adds more than the log of `b`, or 0. -/
lemma value_le {k : Seen} (hk : Later t₀ k) {p : ℝ × ℝ} (hp : p ∈ Members t₀) : value L k p ≤ max 0 (log p.2) := by
  cases k with
  | failedAt x =>
    have z := place_pos hp hk
    refine le_max_of_le_right ?_
    simp only [value, LS.seenChance]
    exact log_le_log (mul_pos hp.1 (L.pos _ z)) (mul_le_of_le_one_right hp.1.le (L.small _ z))
  | failedBy x => exact le_max_of_le_left (log_nonpos (F_pos (place_pos hp hk)).le (F_lt_one _).le)
  | running x =>
    refine le_max_of_le_left (log_nonpos (sub_pos.2 (F_lt_one _)).le ?_)
    have : 0 ≤ L.F (p.2 * x - p.1) := by
      rcases le_or_gt (p.2 * x - p.1) 0 with h | h
      · rw [HalfLaw.F, max_eq_right h, L.zero]; simp
      · exact (F_pos h).le
    show 1 - L.F (p.2 * x - p.1) ≤ 1
    linarith
  | failedBetween r q =>
    have z := place_pos hp hk.1
    have zz : p.2 * r - p.1 < p.2 * q - p.1 := by have := mul_lt_mul_of_pos_left hk.2 hp.1; linarith
    exact le_max_of_le_left (log_nonpos (sub_pos.2 (F_lt z zz)).le (by show L.F (p.2 * q - p.1) - L.F (p.2 * r - p.1) ≤ 1; linarith [F_pos (L := L) z, F_lt_one (L := L) (p.2 * q - p.1)]))

/-- So where the sum is not low, no single row is. -/
lemma one_row {rows : List Units} (h : ∀ u ∈ rows, 0 < u.n ∧ Later t₀ u.seen) {p : ℝ × ℝ} (hp : p ∈ Members t₀) {u : Units} (hu : u ∈ rows) :
    total L rows p - (rows.map fun u => u.n).sum * max 0 (log p.2) ≤ u.n * value L u.seen p := by
  set m := max 0 (log p.2)
  have m0 : 0 ≤ m := le_max_left _ _
  have nn : ∀ k : List Units, (∀ u ∈ k, 0 < u.n ∧ Later t₀ u.seen) → (k.map fun u => u.n * value L u.seen p).sum ≤ (k.map fun u => u.n).sum * m := fun k hk => by
    rw [← List.sum_map_mul_right]
    exact List.sum_le_sum fun v hv => mul_le_mul_of_nonneg_left (value_le (hk v hv).2 hp) (hk v hv).1.le
  obtain ⟨a, b, rfl⟩ := List.append_of_mem hu
  have ha := nn a fun v hv => h v (by simp [hv])
  have hb := nn b fun v hv => h v (by simp [hv])
  have hn := mul_nonneg (h u hu).1.le m0
  simp only [total, List.map_append, List.map_cons, List.sum_append, List.sum_cons]
  nlinarith

/-- `T log b` is in the end small beside any share of `b`. -/
lemma log_beaten {T c : ℝ} (hT : 0 ≤ T) (hc : 0 < c) : ∃ C, ∀ b, 0 < b → T * max 0 (log b) ≤ c * b + C := by
  set ε := c / (T + 1)
  have T1 : 0 < T + 1 := by linarith
  have e0 : 0 < ε := div_pos hc T1
  have eT : T * ε ≤ c := by rw [show T * ε = c * (T / (T + 1)) by simp only [ε]; ring]; exact mul_le_of_le_one_right hc.le ((div_le_one T1).2 (by linarith))
  refine ⟨T * |log ε|, fun b hb => ?_⟩
  have k := log_le_sub_one_of_pos (mul_pos e0 hb)
  rw [log_mul e0.ne' hb.ne'] at k
  have a := neg_abs_le (log ε)
  have m : max 0 (log b) ≤ ε * b + |log ε| := max_le (by positivity) (by linarith)
  calc T * max 0 (log b) ≤ T * (ε * b + |log ε|) := mul_le_mul_of_nonneg_left m hT
    _ = T * ε * b + T * |log ε| := by ring
    _ ≤ _ := by have := mul_le_mul_of_nonneg_right eT hb.le; linarith

/-- With a unit known to have failed by `t₀`, one that failed between two ages, and one still running after `t₀`, there is a highest point. -/
lemma total_highest {rows : List Units} (h : ∀ u ∈ rows, 0 < u.n ∧ Later t₀ u.seen) {x y z : ℝ} (hz : t₀ < z) (h1 : ∃ u ∈ rows, u.seen = .failedBy t₀) (h2 : ∃ u ∈ rows, u.seen = .failedBetween x y) (h3 : ∃ u ∈ rows, u.seen = .running z) :
    ∃ p, Highest (total L rows) (Members t₀) p := by
  obtain ⟨u₁, m1, s1⟩ := h1
  obtain ⟨u₂, m2, s2⟩ := h2
  obtain ⟨u₃, m3, s3⟩ := h3
  have cont := (total_concave (L := L) h).continuousOn members_open
  set p₀ : ℝ × ℝ := (t₀ - 1, 1)
  have hp₀ : p₀ ∈ Members t₀ := ⟨one_pos, by simp [p₀]⟩
  set M := total L rows p₀
  set T := (rows.map fun u => u.n).sum
  have T0 : 0 ≤ T := List.sum_nonneg fun a ha => by obtain ⟨u, hu, rfl⟩ := List.mem_map.1 ha; exact (h u hu).1.le
  have n1 := (h u₁ m1).1
  have n2 := (h u₂ m2).1
  have n3 := (h u₃ m3).1
  have hxy : t₀ ≤ x ∧ x < y := by have := (h u₂ m2).2; rwa [s2] at this
  have d0 : 0 < u₃.n * (z - t₀) := mul_pos n3 (sub_pos.2 hz)
  obtain ⟨C, hC⟩ := log_beaten T0 (half_pos d0)
  -- above: from the unit still running
  set W := (C - M) + u₃.n / 2
  have top : ∀ p ∈ Members t₀, M ≤ total L rows p → u₃.n * (p.2 * t₀ - p.1) + u₃.n * (z - t₀) / 2 * p.2 ≤ W := fun p hp hM => by
    have r := one_row (L := L) h hp m3
    have c := hC p.2 hp.1
    have zz := place_pos hp hz.le
    have g := L.grow _ zz
    have v : value L u₃.seen p = -L.H (p.2 * z - p.1) := by
      rw [s3]; simp only [value, LS.seenChance, HalfLaw.F, sub_sub_cancel, log_exp, max_eq_left zz.le]
    rw [v] at r
    have := mul_le_mul_of_nonneg_left g n3.le
    simp only [W]; linarith
  set B := W / (u₃.n * (z - t₀) / 2)
  have hB : ∀ p ∈ Members t₀, M ≤ total L rows p → p.2 ≤ B := fun p hp hM => by
    rw [le_div_iff₀ (half_pos d0)]
    have := top p hp hM; have := mul_pos n3 hp.2; linarith
  have hW : ∀ p ∈ Members t₀, M ≤ total L rows p → p.2 * t₀ - p.1 ≤ W / u₃.n := fun p hp hM => by
    rw [le_div_iff₀ n3]
    have := top p hp hM; have := mul_pos (half_pos d0) hp.1; linarith
  set G := M - T * max 0 (log B)
  have low : ∀ p ∈ Members t₀, M ≤ total L rows p → ∀ u ∈ rows, G ≤ u.n * value L u.seen p := fun p hp hM u hu => by
    have r := one_row (L := L) h hp hu
    have l : max 0 (log p.2) ≤ max 0 (log B) := max_le_max le_rfl (log_le_log hp.1 (hB p hp hM))
    have := mul_le_mul_of_nonneg_left l T0
    simp only [G]; linarith
  -- below: from the first two
  have w1 : ∀ p ∈ Members t₀, M ≤ total L rows p → exp (G / u₁.n) ≤ p.2 * t₀ - p.1 := fun p hp hM => by
    have r := low p hp hM u₁ m1
    have w := hp.2
    rw [s1] at r
    simp only [value, LS.seenChance] at r
    have k : G / u₁.n ≤ log (L.F (p.2 * t₀ - p.1)) := by rw [div_le_iff₀ n1]; linarith
    have := (exp_le_exp.2 k).trans_eq (exp_log (F_pos w))
    refine this.trans ?_
    rw [F_of_pos w]; exact L.begins _ w
  have w2 : ∀ p ∈ Members t₀, M ≤ total L rows p → exp (G / u₂.n) / (y - x) ≤ p.2 := fun p hp hM => by
    have r := low p hp hM u₂ m2
    rw [s2] at r
    simp only [value, LS.seenChance] at r
    have px := place_pos hp hxy.1
    have pxy : p.2 * x - p.1 < p.2 * y - p.1 := by have := mul_lt_mul_of_pos_left hxy.2 hp.1; linarith
    have k : G / u₂.n ≤ log (L.F (p.2 * y - p.1) - L.F (p.2 * x - p.1)) := by rw [div_le_iff₀ n2]; linarith
    have := (exp_le_exp.2 k).trans_eq (exp_log (sub_pos.2 (F_lt px pxy)))
    rw [div_le_iff₀ (sub_pos.2 hxy.2)]
    have := F_way (L := L) px pxy
    linarith
  set φ : ℝ × ℝ → ℝ × ℝ := fun q => (q.1 * t₀ - q.2, q.1)
  have cφ : Continuous φ := by fun_prop
  set K := φ '' (Icc (exp (G / u₂.n) / (y - x)) B ×ˢ Icc (exp (G / u₁.n)) (W / u₃.n))
  refine GeneralBest.exists_highest_of_bounded (K := K) ((isCompact_Icc.prod isCompact_Icc).image cφ) ?_ ?_ hp₀ ?_
  · rintro _ ⟨q, ⟨⟨a1, -⟩, a2, -⟩, rfl⟩
    refine ⟨(div_pos (exp_pos _) (sub_pos.2 hxy.2)).trans_le a1, ?_⟩
    have := (exp_pos (G / u₁.n)).trans_le a2
    simp only [φ]; linarith
  · refine cont.mono ?_
    rintro _ ⟨q, ⟨⟨a1, -⟩, a2, -⟩, rfl⟩
    refine ⟨(div_pos (exp_pos _) (sub_pos.2 hxy.2)).trans_le a1, ?_⟩
    have := (exp_pos (G / u₁.n)).trans_le a2
    simp only [φ]; linarith
  · intro p hp hM
    exact ⟨(p.2, p.2 * t₀ - p.1), ⟨⟨w2 p hp hM, hB p hp hM⟩, w1 p hp hM, hW p hp hM⟩, by simp [φ]⟩

/-! ## Theorem 10 -/

variable (d : Data)

/-- `t₀` is the first age by which some unit is known to have failed: an age of the failures, or of a unit found failed. -/
structure FirstKnown (t₀ : ℝ) : Prop where
  before : t₀ ≤ d.x 0
  found : ∀ c, d.runs c = false → t₀ ≤ d.age c
  is : t₀ = d.x 0 ∨ ∃ c, d.runs c = false ∧ d.age c = t₀

variable {d}

lemma made_later (ht : FirstKnown d t₀) : ∀ u ∈ madeUp d, 0 < u.n ∧ Later t₀ u.seen := by
  intro u hu
  have lo : ∀ j, t₀ ≤ d.x j := fun j => ht.before.trans (d.ordered.monotone (Fin.zero_le j))
  rcases (mem_madeUp d).1 hu with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl, h0⟩ | ⟨c, rfl⟩
  · exact ⟨one_pos, lo 0⟩
  · exact ⟨one_pos, trivial⟩
  · exact ⟨one_pos, lo _, d.ordered Fin.castSucc_lt_succ⟩
  · exact ⟨h0, lo j⟩
  · refine ⟨d.some_seen c, ?_⟩
    simp only [censored]
    split_ifs with h
    · trivial
    · exact ht.found c (by simpa using h)

/-- The log of the product of spacings at the offset `γ` and the rate `b` (1 over the scale of a Rayleigh). -/
noncomputable def moved (L : HalfLaw) (d : Data) (p : ℝ × ℝ) : ℝ := d.measure (fun x => L.F (p.2 * (x - p.1))) (fun x => p.2 * L.g (p.2 * (x - p.1)))

/-- The offsets before `t₀`, and the rates. -/
def Offsets (t₀ : ℝ) : Set (ℝ × ℝ) := {p | p.1 < t₀ ∧ 0 < p.2}

lemma moved_total (p : ℝ × ℝ) : moved L d p = total L (madeUp d) (p.2 * p.1, p.2) := by
  rw [moved, spacings_are_rows]
  simp only [total, value, mul_sub]

/-- **Theorem 10** of other_measures.rst. With failures at two different ages, an Exponential or a Rayleigh with an offset has exactly one best answer by spacings, and no other top. -/
theorem offset_one_best (L : HalfLaw) (ht : FirstKnown d t₀) (hk : 1 ≤ d.k) :
    ∃ best ∈ Offsets t₀, (∀ p ∈ Offsets t₀, p ≠ best → moved L d p < moved L d best) ∧ ∀ p, IsTopOf (moved L d) (Offsets t₀) p → p = best := by
  have later := made_later ht
  set j0 : Fin d.k := ⟨0, hk⟩
  have e0 : j0.castSucc = 0 := rfl
  have xlast : d.x 0 < d.x (Fin.last d.k) := d.ordered (by rw [Fin.lt_def]; simp only [Fin.val_zero, Fin.val_last]; omega)
  have h1 : ∃ u ∈ madeUp d, u.seen = .failedBy (d.x 0) := ⟨_, (mem_madeUp d).2 (Or.inl rfl), rfl⟩
  have h2 : ∃ u ∈ madeUp d, u.seen = .failedBetween (d.x 0) (d.x j0.succ) := ⟨_, (mem_madeUp d).2 (Or.inr (Or.inr (Or.inl ⟨j0, rfl⟩))), rfl⟩
  have h3 : ∃ u ∈ madeUp d, u.seen = .running (d.x (Fin.last d.k)) := ⟨_, (mem_madeUp d).2 (Or.inr (Or.inl rfl)), rfl⟩
  have h0 : ∃ u ∈ madeUp d, u.seen = .failedBy t₀ := by
    rcases ht.is with e | ⟨c, hc, e⟩
    · rw [e]; exact h1
    · exact ⟨censored d c, (mem_madeUp d).2 (Or.inr (Or.inr (Or.inr (Or.inr ⟨c, rfl⟩)))), by simp [censored, hc, e]⟩
  have strict := total_strict (L := L) later ht.before (d.ordered (show (0 : Fin (d.k + 1)) < j0.succ from Fin.succ_pos _)) xlast h1 h2 h3
  obtain ⟨m, hm⟩ := total_highest (L := L) later (ht.before.trans_lt xlast) h0 h2 h3
  -- from `(γ, b)` to `(a, b)` and back
  have go : ∀ p ∈ Offsets t₀, (p.2 * p.1, p.2) ∈ Members t₀ := fun p hp => ⟨hp.2, by have := mul_lt_mul_of_pos_left hp.1 hp.2; simp only; linarith⟩
  have m0 : 0 < m.2 := hm.1.1
  have em : (m.2 * (m.1 / m.2), m.2) = m := Prod.ext (by simp only; field_simp) rfl
  have inj : ∀ p ∈ Offsets t₀, (p.2 * p.1, p.2) = m → p = (m.1 / m.2, m.2) := fun p hp e => by
    have a := congrArg Prod.fst e
    have b := congrArg Prod.snd e
    simp only at a b
    refine Prod.ext ?_ b
    rw [← a, ← b]; have := hp.2.ne'; field_simp
  refine ⟨(m.1 / m.2, m.2), ⟨by rw [div_lt_iff₀ m0]; linarith [hm.1.2], m0⟩, fun p hp hne => ?_, fun p hp => ?_⟩
  · rw [moved_total, moved_total, em]
    exact GeneralBest.highest_lt strict hm (go p hp) fun e => hne (inj p hp e)
  · refine inj p hp.1 (GeneralBest.highest_unique strict (GeneralBest.highest_of_top strict.concaveOn ⟨go p hp.1, ?_⟩) hm)
    have b0 : p.2 ≠ 0 := hp.1.2.ne'
    have c : ContinuousAt (fun q : ℝ × ℝ => (q.1 / q.2, q.2)) (p.2 * p.1, p.2) := ContinuousAt.prodMk (f := fun q : ℝ × ℝ => q.1 / q.2) (continuousAt_fst.div continuousAt_snd b0) continuousAt_snd
    have ep : ((p.2 * p.1) / p.2, p.2) = p := Prod.ext (by simp only; field_simp) rfl
    have t : Tendsto (fun q : ℝ × ℝ => (q.1 / q.2, q.2)) (𝓝 (p.2 * p.1, p.2)) (𝓝 p) := by have := c.tendsto; simp only [ep] at this; exact this
    filter_upwards [t.eventually hp.2] with q hq hqm
    have q0 : 0 < q.2 := hqm.1
    have eq : (q.2 * (q.1 / q.2), q.2) = q := Prod.ext (by simp only; field_simp) rfl
    have := hq ⟨by simp only; rw [div_lt_iff₀ q0]; linarith [hqm.2], q0⟩
    rw [moved_total, moved_total] at this
    simp only [eq] at this; exact this

/-- After Theorem 10, the fit in hand where the best offset is the age of a unit still running: `-(l z)` with `0 ≤ l ≤ 1` is nowhere below what the unit adds, `-max z 0`, and equal to it at `z = 0`. So a point that is highest
with the one in the place of the other, and has `z = 0`, is highest. -/
theorem kink {S : Set (ℝ × ℝ)} {f z : ℝ × ℝ → ℝ} {l n : ℝ} (hl : l ∈ Icc (0:ℝ) 1) (hn : 0 ≤ n) {p : ℝ × ℝ} (hz : z p = 0) (h : Highest (fun q => f q + n * -(l * z q)) S p) : Highest (fun q => f q + n * -max (z q) 0) S p := by
  refine ⟨h.1, fun q hq => ?_⟩
  have a := h.2 q hq
  have b : l * z q ≤ max (z q) 0 := by
    rcases le_total (z q) 0 with c | c
    · exact (mul_nonpos_of_nonneg_of_nonpos hl.1 c).trans (le_max_right _ _)
    · exact (mul_le_of_le_one_left c hl.2).trans (le_max_left _ _)
  have := mul_le_mul_of_nonneg_left b hn
  simp only [hz, mul_zero, neg_zero, max_self] at a ⊢
  linarith

/-- What the two laws are: an Exponential of the rate `b` and a Rayleigh of the scale `s`, from the offset on. -/
theorem laws_moved {x γ : ℝ} (hx : γ < x) :
    (∀ b, 0 < b → exponential.F (b * (x - γ)) = 1 - exp (-(b * (x - γ))) ∧ b * exponential.g (b * (x - γ)) = b * exp (-(b * (x - γ)))) ∧
    ∀ s, 0 < s → rayleigh.F (1 / s * (x - γ)) = 1 - exp (-((x - γ) ^ 2 / (2 * s ^ 2))) ∧ 1 / s * rayleigh.g (1 / s * (x - γ)) = (x - γ) / s ^ 2 * exp (-((x - γ) ^ 2 / (2 * s ^ 2))) := by
  have h := sub_pos.2 hx
  refine ⟨fun b hb => ⟨F_of_pos (mul_pos hb h), rfl⟩, fun s hs => ?_⟩
  have e : (1 / s * (x - γ)) ^ 2 / 2 = (x - γ) ^ 2 / (2 * s ^ 2) := by field_simp
  refine ⟨?_, ?_⟩
  · rw [F_of_pos (by positivity)]; simp only [rayleigh, e]
  · simp only [rayleigh, e]; field_simp

end Surpyval.OtherMeasuresOffsetRate

#print axioms Surpyval.OtherMeasuresOffsetRate.offset_one_best
