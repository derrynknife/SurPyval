import SurpyvalProofs.CountsBetaPeak
import SurpyvalProofs.CountsCeilingStages

/-!
# The ceiling over a BetaGeometric: how far the likelihood bends

**Theorem 15b** of `docs/proofs/counts.rst`, parts (i) and (ii). The chance of a failure on one of several trials is the sum of those of each (`known_sum`). With `x` either `θ` or `φ = 1 / θ`, each chance to pass a trial, and to fail on it, is a quotient of two functions that are lines in `x`; what their logs bend
is known (`line_dips`, `line_rises`), and what that makes of a row is `betaGeo_row_bend`. `bendTheta` and `bendPhi` are the page's two `K`. The theorem itself is in `CountsCeilingBetaBest.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsCeilingBeta

open CountsDefinitions CountsTrials CountsBetaExists CountsBetaPeak CountsLaws CountsMembers

/-! ## Convex logs on a stretch -/

/-- `e ^ (α x) f x` is convex on `I` for every `α`. -/
def BendsOn (I : Set ℝ) (f : ℝ → ℝ) : Prop := ∀ α : ℝ, ConvexOn ℝ I fun x => exp (α * x) * f x

variable {I : Set ℝ}

lemma bends_of_log {f : ℝ → ℝ} (h : ConvexOn ℝ I fun x => log (f x)) (pos : ∀ x ∈ I, 0 < f x) : BendsOn I f := fun α => by
  refine ⟨h.1, fun x hx y hy a b ha hb hab => ?_⟩
  have k := h.2 hx hy ha hb hab
  have m := h.1 hx hy ha hb hab
  have v : ∀ z ∈ I, exp (α * z) * f z = exp (α * z + log (f z)) := fun z hz => by rw [exp_add, exp_log (pos z hz)]
  simp only [smul_eq_mul] at k m ⊢
  rw [v _ m, v x hx, v y hy]
  have c := convexOn_exp.2 (mem_univ (α * x + log (f x))) (mem_univ (α * y + log (f y))) ha hb hab
  simp only [smul_eq_mul] at c
  refine (exp_le_exp.2 ?_).trans c
  linarith

lemma BendsOn.log_convex {f : ℝ → ℝ} (h : BendsOn I f) (pos : ∀ x ∈ I, 0 < f x) : ConvexOn ℝ I fun x => log (f x) := by
  refine ⟨(h 0).1, fun x hx y hy a b ha hb hab => ?_⟩
  have m := (h 0).1 hx hy ha hb hab
  simp only [smul_eq_mul] at m ⊢
  rcases eq_or_ne x y with rfl | hne
  · rw [← add_mul, ← add_mul, hab, one_mul, one_mul]
  have d : y - x ≠ 0 := sub_ne_zero.2 hne.symm
  set α := (log (f x) - log (f y)) / (y - x) with hα
  have e : α * x + log (f x) = α * y + log (f y) := by rw [hα]; field_simp; ring
  have k := (h α).2 hx hy ha hb hab
  simp only [smul_eq_mul] at k
  have v : ∀ z ∈ I, exp (α * z) * f z = exp (α * z + log (f z)) := fun z hz => by rw [exp_add, exp_log (pos z hz)]
  rw [v _ m, v x hx, v y hy, ← e, ← add_mul, hab, one_mul, exp_le_exp] at k
  have : α * (a * x + b * y) = a * (α * x) + b * (α * y) := by ring
  have e' : a * (α * x + log (f x)) + b * (α * y + log (f y)) = α * x + log (f x) := by rw [← e, ← add_mul, hab, one_mul]
  linarith

lemma convex_sum {ι : Type*} (hI : Convex ℝ I) (A : Finset ι) {f : ι → ℝ → ℝ} (h : ∀ i ∈ A, ConvexOn ℝ I (f i)) : ConvexOn ℝ I fun x => ∑ i ∈ A, f i x := by
  classical
  induction A using Finset.induction_on with
  | empty => simpa using convexOn_const (0:ℝ) hI
  | insert a A ha ih =>
    refine ((h a (by simp)).add (ih fun i hi => h i (by simp [hi]))).congr fun x _ => ?_
    rw [Finset.sum_insert ha]; rfl

/-- If the log of each part bends down by no more than `κ`, so does that of their sum. -/
lemma sum_bend {ι : Type*} {A : Finset ι} (hA : A.Nonempty) {f : ι → ℝ → ℝ} {κ : ℝ} (pos : ∀ i ∈ A, ∀ x ∈ I, 0 < f i x) (h : ∀ i ∈ A, ConvexOn ℝ I fun x => log (f i x) + κ / 2 * x ^ 2) :
    ConvexOn ℝ I fun x => log (∑ i ∈ A, f i x) + κ / 2 * x ^ 2 := by
  have hI : Convex ℝ I := (h _ hA.choose_spec).1
  have each : ∀ i ∈ A, BendsOn I fun x => f i x * exp (κ / 2 * x ^ 2) := fun i hi =>
    bends_of_log ((h i hi).congr fun x hx => by simp only; rw [log_mul (pos i hi x hx).ne' (exp_pos _).ne', log_exp]) fun x hx => mul_pos (pos i hi x hx) (exp_pos _)
  have sp : ∀ x ∈ I, 0 < ∑ i ∈ A, f i x := fun x hx => Finset.sum_pos (fun i hi => pos i hi x hx) hA
  have all : BendsOn I fun x => (∑ i ∈ A, f i x) * exp (κ / 2 * x ^ 2) := fun α => by
    refine (convex_sum hI A (f := fun i x => exp (α * x) * (f i x * exp (κ / 2 * x ^ 2))) fun i hi => each i hi α).congr fun x _ => ?_
    simp only; rw [Finset.sum_mul, Finset.mul_sum]
  refine (all.log_convex fun x hx => mul_pos (sp x hx) (exp_pos _)).congr fun x hx => ?_
  simp only; rw [log_mul (sp x hx).ne' (exp_pos _).ne', log_exp]

/-! ## The log of a line -/

lemma line_deriv {a c : ℝ} {x : ℝ} (h : 0 < a * x + c) : HasDerivAt (fun x => log (a * x + c)) (a / (a * x + c)) x ∧ HasDerivAt (fun x => a / (a * x + c)) (-(a / (a * x + c)) ^ 2) x := by
  have d : HasDerivAt (fun x => a * x + c) a x := by simpa using ((hasDerivAt_id x).const_mul a).add_const c
  refine ⟨d.log h.ne', ((hasDerivAt_const x a).div d h.ne').congr_deriv ?_⟩
  field_simp; ring

/-- The log of a line bends down by at most `u`. -/
lemma line_dips {a c u : ℝ} (hI : Convex ℝ I) (pos : ∀ x ∈ I, 0 < a * x + c) (h : ∀ x ∈ I, (a / (a * x + c)) ^ 2 ≤ u) : ConvexOn ℝ I fun x => log (a * x + c) + u / 2 * x ^ 2 := by
  refine convexOn_of_hasDerivWithinAt2_nonneg (f' := fun x => a / (a * x + c) + u * x) (f'' := fun x => -(a / (a * x + c)) ^ 2 + u) hI (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
  · exact ((line_deriv (pos x hx)).1.continuousAt.add (by fun_prop)).continuousWithinAt
  · exact (((line_deriv (pos x (interior_subset hx))).1.add ((hasDerivAt_pow 2 x).const_mul (u / 2))).congr_deriv (by push_cast; ring)).hasDerivWithinAt
  · exact (((line_deriv (pos x (interior_subset hx))).2.add ((hasDerivAt_id x).const_mul u)).congr_deriv (by ring)).hasDerivWithinAt
  · linarith [h x (interior_subset hx)]

/-- One over a line: its log bends up by at least `v`. -/
lemma line_rises {a c v : ℝ} (hI : Convex ℝ I) (pos : ∀ x ∈ I, 0 < a * x + c) (h : ∀ x ∈ I, v ≤ (a / (a * x + c)) ^ 2) : ConvexOn ℝ I fun x => -log (a * x + c) - v / 2 * x ^ 2 := by
  refine convexOn_of_hasDerivWithinAt2_nonneg (f' := fun x => -(a / (a * x + c)) - v * x) (f'' := fun x => (a / (a * x + c)) ^ 2 - v) hI (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
  · exact ((line_deriv (pos x hx)).1.continuousAt.neg.sub (by fun_prop)).continuousWithinAt
  · exact (((line_deriv (pos x (interior_subset hx))).1.neg.sub ((hasDerivAt_pow 2 x).const_mul (v / 2))).congr_deriv (by push_cast; ring)).hasDerivWithinAt
  · exact (((line_deriv (pos x (interior_subset hx))).2.neg.sub ((hasDerivAt_id x).const_mul v)).congr_deriv (by ring)).hasDerivWithinAt
  · linarith [h x (interior_subset hx)]

/-! ## A row -/

lemma tele (ρ : ℕ → ℝ) (s k : ℕ) : 1 - ∏ j ∈ Finset.Ico s (s + k), ρ j = ∑ i ∈ Finset.Ico s (s + k), (∏ j ∈ Finset.Ico s i, ρ j) * (1 - ρ i) := by
  induction k with
  | zero => simp
  | succ k ih => rw [← Nat.add_assoc, Finset.prod_Ico_succ_top (Nat.le_add_right _ _), Finset.sum_Ico_succ_top (Nat.le_add_right _ _), ← ih]; ring

lemma icc_ico (s b : ℕ) (h : s ≤ b) : Finset.Icc s b = Finset.Ico s (s + (b + 1 - s)) := by ext j; simp; omega

lemma row_order {r : Row} (hr : r.Legal) (hb : r.b ≠ ⊤) : r.s ≤ r.b.toNat := by
  have := hr.order
  rw [← ENat.coe_toNat hb] at this
  exact_mod_cast this

/-- A row that ends: the sum over the trials on which its unit can have failed. -/
lemma known_sum (ρ : ℕ → ℝ) {r : Row} (hr : r.Legal) (hb : r.b ≠ ⊤) : known ρ r = ∑ i ∈ Finset.Icc r.s r.b.toNat, (∏ j ∈ Finset.Ico r.e i, ρ j) * (1 - ρ i) := by
  have o := row_order hr hb
  rw [known, ite_eq_right hb, icc_ico _ _ o, tele, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [← mul_assoc, Finset.prod_Ico_consecutive _ hr.start (Finset.mem_Ico.1 hi).1]

/-- The chance to pass trial `j`, and that to fail on it, are `num j / den j` and `fail j / den j`, all above 0. What the log of each bends: `num` down by at most `up j`, `den` by at least `dn j`, `fail` down by at most `fl j`, which does not fall with `j`. -/
structure Chart (I : Set ℝ) (ρ num den fail : ℝ → ℕ → ℝ) (up dn fl : ℕ → ℝ) : Prop where
  conv : Convex ℝ I
  num_pos : ∀ x ∈ I, ∀ j, 0 < num x j
  den_pos : ∀ x ∈ I, ∀ j, 0 < den x j
  fail_pos : ∀ x ∈ I, ∀ j, 0 < fail x j
  pass : ∀ x ∈ I, ∀ j, ρ x j = num x j / den x j
  miss : ∀ x ∈ I, ∀ j, 1 - ρ x j = fail x j / den x j
  num_bend : ∀ j, ConvexOn ℝ I fun x => log (num x j) + up j / 2 * x ^ 2
  den_bend : ∀ j, ConvexOn ℝ I fun x => -log (den x j) - dn j / 2 * x ^ 2
  fail_bend : ∀ j, ConvexOn ℝ I fun x => log (fail x j) + fl j / 2 * x ^ 2
  up_nonneg : ∀ j, 0 ≤ up j
  dn_nonneg : ∀ j, 0 ≤ dn j
  fl_mono : Monotone fl

/-- What a row can bend: the most trials passed, the fewest entered, and the failure as on the last trial. -/
noncomputable def rowBend (up dn fl : ℕ → ℝ) (r : Row) : ℝ :=
  if r.b = ⊤ then ∑ j ∈ Finset.Ico r.e r.s, up j - ∑ j ∈ Finset.Ico r.e r.s, dn j else ∑ j ∈ Finset.Ico r.e r.b.toNat, up j - ∑ j ∈ Finset.Icc r.e r.s, dn j + fl r.b.toNat

variable {ρ num den fail : ℝ → ℕ → ℝ} {up dn fl : ℕ → ℝ}

lemma sum_convex {f : ℕ → ℝ → ℝ} (hI : Convex ℝ I) (A : Finset ℕ) (h : ∀ j, ConvexOn ℝ I (f j)) : ConvexOn ℝ I fun x => ∑ j ∈ A, f j x := convex_sum hI A fun j _ => h j

lemma log_passes (C : Chart I ρ num den fail up dn fl) {x : ℝ} (hx : x ∈ I) (A : Finset ℕ) : ∑ j ∈ A, log (ρ x j) = ∑ j ∈ A, log (num x j) - ∑ j ∈ A, log (den x j) := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [C.pass x hx, log_div (C.num_pos x hx j).ne' (C.den_pos x hx j).ne']

/-- More bend is allowed. -/
lemma more_bend {f : ℝ → ℝ} {κ κ' : ℝ} (h : ConvexOn ℝ I fun x => f x + κ / 2 * x ^ 2) (hk : κ ≤ κ') : ConvexOn ℝ I fun x => f x + κ' / 2 * x ^ 2 := by
  refine (h.add ((((even_two (α := ℕ)).convexOn_pow (𝕜 := ℝ)).subset (subset_univ _) h.1).smul (show 0 ≤ (κ' - κ) / 2 by linarith))).congr fun c _ => ?_
  simp only [Pi.add_apply, smul_eq_mul]; ring

theorem betaGeo_row_bend (C : Chart I ρ num den fail up dn fl) {r : Row} (hr : r.Legal) : ConvexOn ℝ I fun x => log (known (ρ x) r) + rowBend up dn fl r / 2 * x ^ 2 := by
  by_cases hb : r.b = ⊤
  · refine ((sum_convex C.conv (Finset.Ico r.e r.s) C.num_bend).add (sum_convex C.conv (Finset.Ico r.e r.s) C.den_bend)).congr fun x hx => ?_
    simp only [Pi.add_apply]
    rw [known, rowBend, ite_eq_left hb, ite_eq_left hb, mul_one, log_prod fun j _ => by rw [C.pass x hx]; exact (div_pos (C.num_pos x hx j) (C.den_pos x hx j)).ne']
    rw [log_passes C hx]
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.sum_mul, ← Finset.sum_div]
    ring
  · have o := row_order hr hb
    have pos : ∀ i ∈ Finset.Icc r.s r.b.toNat, ∀ x ∈ I, 0 < (∏ j ∈ Finset.Ico r.e i, ρ x j) * (1 - ρ x i) := fun i _ x hx => by
      rw [C.miss x hx]
      exact mul_pos (Finset.prod_pos fun j _ => by rw [C.pass x hx]; exact div_pos (C.num_pos x hx j) (C.den_pos x hx j)) (div_pos (C.fail_pos x hx i) (C.den_pos x hx i))
    have key := sum_bend (I := I) (Finset.nonempty_Icc.2 o) (κ := rowBend up dn fl r) pos fun i hi => ?_
    · refine key.congr fun x _ => ?_
      simp only; rw [known_sum _ hr hb]
    · obtain ⟨i1, i2⟩ := Finset.mem_Icc.1 hi
      -- one trial of failure
      have k := ((sum_convex C.conv (Finset.Ico r.e i) C.num_bend).add (sum_convex C.conv (Finset.Icc r.e i) C.den_bend)).add (C.fail_bend i)
      have k' : ConvexOn ℝ I fun x => log ((∏ j ∈ Finset.Ico r.e i, ρ x j) * (1 - ρ x i)) + (∑ j ∈ Finset.Ico r.e i, up j - ∑ j ∈ Finset.Icc r.e i, dn j + fl i) / 2 * x ^ 2 := by
        refine k.congr fun x hx => ?_
        have pp : ∀ j ∈ Finset.Ico r.e i, ρ x j ≠ 0 := fun j _ => by rw [C.pass x hx]; exact (div_pos (C.num_pos x hx j) (C.den_pos x hx j)).ne'
        simp only [Pi.add_apply]
        rw [C.miss x hx, log_mul (Finset.prod_ne_zero_iff.2 pp) (div_pos (C.fail_pos x hx i) (C.den_pos x hx i)).ne', log_prod pp, log_div (C.fail_pos x hx i).ne' (C.den_pos x hx i).ne',
          log_passes C hx]
        have split : ∀ f : ℕ → ℝ, ∑ j ∈ Finset.Icc r.e i, f j = ∑ j ∈ Finset.Ico r.e i, f j + f i := fun f => by
          rw [icc_ico _ _ (hr.start.trans i1), show r.e + (i + 1 - r.e) = i + 1 by have := hr.start; omega, Finset.sum_Ico_succ_top (hr.start.trans i1)]
        rw [split, split]
        simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.sum_mul, ← Finset.sum_div]
        ring
      refine more_bend k' ?_
      rw [rowBend, ite_eq_right hb]
      have a : ∑ j ∈ Finset.Ico r.e i, up j ≤ ∑ j ∈ Finset.Ico r.e r.b.toNat, up j := Finset.sum_le_sum_of_subset_of_nonneg (Finset.Ico_subset_Ico_right i2) fun j _ _ => C.up_nonneg j
      have b : ∑ j ∈ Finset.Icc r.e r.s, dn j ≤ ∑ j ∈ Finset.Icc r.e i, dn j := Finset.sum_le_sum_of_subset_of_nonneg (Finset.Icc_subset_Icc_right i1) fun j _ _ => C.dn_nonneg j
      linarith [C.fl_mono i2]

/-- What all rows can bend. -/
noncomputable def allBend (rows : List Row) (up dn fl : ℕ → ℝ) : ℝ := (rows.map fun r => r.n * rowBend up dn fl r).sum

theorem betaGeo_rows_bend (C : Chart I ρ num den fail up dn fl) (rows : List Row) (hr : ∀ r ∈ rows, r.Legal) : ConvexOn ℝ I fun x => (rows.map fun r => r.n * log (known (ρ x) r)).sum + allBend rows up dn fl / 2 * x ^ 2 := by
  induction rows with
  | nil => simpa [allBend] using convexOn_const (0:ℝ) C.conv
  | cons r k ih =>
    refine (((betaGeo_row_bend C (hr r (by simp))).smul (hr r (by simp)).weight.le).add (ih fun q hq => hr q (by simp [hq]))).congr fun x _ => ?_
    simp only [Pi.add_apply, smul_eq_mul, allBend, List.map_cons, List.sum_cons]; ring

/-! ## The two charts -/

/-- The page's numbers in `θ`, on a range from `θ₀` to `θ₁`, with the greatest best `π`, `hi`. -/
noncomputable def upTheta (hi θ₀ : ℝ) (j : ℕ) : ℝ := (j / (1 - hi + j * θ₀)) ^ 2
noncomputable def dnTheta (θ₁ : ℝ) (j : ℕ) : ℝ := (j / (1 + j * θ₁)) ^ 2

/-- The page's `K` of (i). -/
noncomputable def bendTheta (rows : List Row) (hi θ₀ θ₁ : ℝ) : ℝ := allBend rows (upTheta hi θ₀) (dnTheta θ₁) fun _ => 0

lemma chart_theta {pi hi θ₀ θ₁ : ℝ} (h0 : 0 < pi) (h1 : pi ≤ hi) (h2 : hi < 1) (t0 : 0 ≤ θ₀) :
    Chart (Icc θ₀ θ₁) (fun θ => passes pi θ) (fun θ j => j * θ + (1 - pi)) (fun θ j => j * θ + 1) (fun _ _ => pi) (upTheta hi θ₀) (dnTheta θ₁) fun _ => 0 := by
  have nn : ∀ x ∈ Icc θ₀ θ₁, ∀ j : ℕ, 0 ≤ (j:ℝ) * x := fun x hx j => mul_nonneg (Nat.cast_nonneg j) (t0.trans hx.1)
  refine ⟨convex_Icc _ _, fun x hx j => by linarith [nn x hx j], fun x hx j => by linarith [nn x hx j], fun _ _ _ => h0, fun x hx j => ?_, fun x hx j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => sq_nonneg _, fun j => sq_nonneg _, fun _ _ _ => le_rfl⟩
  · rw [passes, add_comm (1 - pi), add_comm 1]
  · rw [one_sub_passes (t0.trans hx.1), add_comm 1]
  · refine line_dips (convex_Icc _ _) (fun x hx => by linarith [nn x hx j]) fun x hx => ?_
    have a := nn θ₀ ⟨le_rfl, hx.1.trans hx.2⟩ j
    have b := mul_le_mul_of_nonneg_left hx.1 (Nat.cast_nonneg (α := ℝ) j)
    exact pow_le_pow_left₀ (div_nonneg (Nat.cast_nonneg j) (by linarith)) (div_le_div_of_nonneg_left (Nat.cast_nonneg j) (by linarith) (by linarith)) 2
  · refine line_rises (convex_Icc _ _) (fun x hx => by linarith [nn x hx j]) fun x hx => ?_
    have a := nn x hx j
    have b := mul_le_mul_of_nonneg_left hx.2 (Nat.cast_nonneg (α := ℝ) j)
    exact pow_le_pow_left₀ (div_nonneg (Nat.cast_nonneg j) (by linarith)) (div_le_div_of_nonneg_left (Nat.cast_nonneg j) (by linarith) (by linarith)) 2
  · simpa using convexOn_const (log pi) (convex_Icc θ₀ θ₁)

/-- The page's numbers in `φ`, on a range from `φ₀` to `φ₁`, with the least best `π`, `lo`. The first trial, 0, does not bend. -/
noncomputable def upPhi (lo φ₀ : ℝ) (j : ℕ) : ℝ := if j = 0 then 0 else ((1 - lo) / ((1 - lo) * φ₀ + j)) ^ 2
noncomputable def dnPhi (φ₁ : ℝ) (j : ℕ) : ℝ := if j = 0 then 0 else (1 / (φ₁ + j)) ^ 2
noncomputable def flPhi (φ₀ : ℝ) (j : ℕ) : ℝ := if j = 0 then 0 else (1 / φ₀) ^ 2

/-- The page's `K` of (ii). -/
noncomputable def bendPhi (rows : List Row) (lo φ₀ φ₁ : ℝ) : ℝ := allBend rows (upPhi lo φ₀) (dnPhi φ₁) (flPhi φ₀)

lemma chart_phi {pi lo φ₀ φ₁ : ℝ} (h0 : 0 < pi) (h1 : lo ≤ pi) (h2 : pi < 1) (t0 : 0 < φ₀) :
    Chart (Icc φ₀ φ₁) (fun φ => passes pi (1 / φ)) (fun φ j => if j = 0 then 1 - pi else (1 - pi) * φ + j) (fun φ j => if j = 0 then 1 else 1 * φ + j) (fun φ j => if j = 0 then pi else pi * φ + 0) (upPhi lo φ₀) (dnPhi φ₁) (flPhi φ₀) := by
  have q : 0 < 1 - pi := sub_pos.2 h2
  have xp : ∀ x ∈ Icc φ₀ φ₁, 0 < x := fun x hx => t0.trans_le hx.1
  have jp : ∀ j : ℕ, j ≠ 0 → (0:ℝ) < j := fun j hj => Nat.cast_pos.2 (Nat.pos_of_ne_zero hj)
  have cc : ∀ c : ℝ, ConvexOn ℝ (Icc φ₀ φ₁) fun _ => c := fun c => convexOn_const c (convex_Icc _ _)
  refine ⟨convex_Icc _ _, fun x hx j => ?_, fun x hx j => ?_, fun x hx j => ?_, fun x hx j => ?_, fun x hx j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun i j hij => ?_⟩
  · have := xp x hx; split_ifs <;> positivity
  · have := xp x hx; split_ifs <;> positivity
  · have := xp x hx; split_ifs <;> positivity
  · have := xp x hx
    split_ifs with hj
    · simp [passes, hj]
    · have := jp j hj; rw [passes]; field_simp
  · have x0 := xp x hx
    rw [one_sub_passes (by positivity)]
    split_ifs with hj
    · simp [hj]
    · have := jp j hj; field_simp; ring
  · by_cases hj : j = 0
    · simpa [hj, upPhi] using cc (log (1 - pi))
    · simp only [hj, upPhi, ite_false]
      have := jp j hj
      refine line_dips (convex_Icc _ _) (fun x hx => by have := xp x hx; positivity) fun x hx => ?_
      have x0 := xp x hx
      refine pow_le_pow_left₀ (by positivity) ?_ 2
      have l0 : 0 < 1 - lo := by linarith
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have e1 : (1 - pi) * (1 - lo) * φ₀ ≤ (1 - pi) * (1 - lo) * x := mul_le_mul_of_nonneg_left hx.1 (by positivity)
      have e2 : (1 - pi) * j ≤ (1 - lo) * j := mul_le_mul_of_nonneg_right (by linarith) this.le
      nlinarith
  · by_cases hj : j = 0
    · simpa [hj, dnPhi] using cc 0
    · simp only [hj, dnPhi, ite_false]
      have := jp j hj
      refine line_rises (convex_Icc _ _) (fun x hx => by have := xp x hx; positivity) fun x hx => ?_
      have x0 := xp x hx
      have x1 := x0.trans_le hx.2
      exact pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_left zero_le_one (by positivity) (by linarith [hx.2])) 2
  · by_cases hj : j = 0
    · simpa [hj, flPhi] using cc (log pi)
    · simp only [hj, flPhi, ite_false]
      refine line_dips (convex_Icc _ _) (fun x hx => by have := xp x hx; positivity) fun x hx => ?_
      have x0 := xp x hx
      rw [show pi / (pi * x + 0) = 1 / x by field_simp; ring]
      exact pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_left zero_le_one t0 hx.1) 2
  · unfold upPhi; split_ifs <;> positivity
  · unfold dnPhi; split_ifs <;> positivity
  · unfold flPhi
    split_ifs with a b b
    · exact le_rfl
    · positivity
    · omega
    · exact le_rfl

end Surpyval.CountsCeilingBeta

#print axioms Surpyval.CountsCeilingBeta.betaGeo_rows_bend
