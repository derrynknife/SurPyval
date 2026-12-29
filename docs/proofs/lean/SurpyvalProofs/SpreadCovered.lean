import SurpyvalProofs.BoxHalving
import SurpyvalProofs.SpreadCeiling
import SurpyvalProofs.SpreadNormal

/-!
# `Distributional`: what the code has checked when it says "verified"

The part "The fit in hand" that follows Theorem D6 in `docs/proofs/additive_distributional.rst`. The coefficients `g` of the spread are cut into a cube, covered by boxes (Theorems D5 and D6, or the ceiling
of far off), and all that is outside it, by pieces of the faces of the cube of directions. `spread_far` is the bound far off with numbers in the place of "some `k > 0`", and `falls` those that the code has for
each law. `spread_verified`: if every number that the code worked out is at most the level, no answer is above it, and there is a best one.

`g` are here the coefficients of the log of one over the spread, for a Normal too, where the page has the other sign. The rounding of the sums, and `q` that are level only nearly, are not here.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.SpreadCovered

open SpreadLaws SpreadModel SpreadBest SpreadCeiling SpreadNormal BoxHalving

variable {ι : Type*} [Fintype ι] {p q : ℕ}

/-! ## Far off -/

/-- The numbers `a` and `k` of the code, with `log g(z) ≤ a - k |z|`. -/
noncomputable def falls : SpreadLaw → ℝ × ℝ
  | .normal | .logNormal => (1 / 2 - log √(2 * π), 1)
  | .logistic | .logLogistic => (0, 1)
  | _ => (1 / 10, 1 / 2)

/-- They do for each law. -/
theorem spread_falls (L : SpreadLaw) : 0 < (falls L).2 ∧ ∀ z, log (L.g z) ≤ (falls L).1 - (falls L).2 * |z| := by
  have hn : ∀ z : ℝ, log (exp (-z ^ 2 / 2) / √(2 * π)) ≤ 1 / 2 - log √(2 * π) - 1 * |z| := fun z => by
    rw [log_div (exp_ne_zero _) (by positivity), log_exp]
    nlinarith [sq_nonneg (|z| - 1), sq_abs z]
  have hl : ∀ z : ℝ, log ((1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)) ≤ 0 - 1 * |z| := fun z => by
    have h0 : 0 < 1 + exp (-z) := by positivity
    have e : (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹) = exp (-z) / (1 + exp (-z)) ^ 2 := by field_simp; ring
    have h1 : exp (-z) / (1 + exp (-z)) ^ 2 ≤ exp (-|z|) := by
      rw [div_le_iff₀ (by positivity)]
      rcases abs_cases z with ⟨a, _⟩ | ⟨a, _⟩ <;> rw [a]
      · nlinarith [exp_pos (-z), mul_pos (exp_pos (-z)) (exp_pos (-z)), mul_pos (exp_pos (-z)) (mul_pos (exp_pos (-z)) (exp_pos (-z)))]
      · have h2 : exp (- -z) * exp (-z) = 1 := by rw [← exp_add]; simp
        have h3 := exp_pos (- -z)
        have h4 := exp_pos (-z)
        have : exp (- -z) * (1 + exp (-z)) ^ 2 = exp (- -z) + 2 * (exp (- -z) * exp (-z)) + (exp (- -z) * exp (-z)) * exp (-z) := by ring
        rw [this, h2]; linarith
    rw [e]
    calc log (exp (-z) / (1 + exp (-z)) ^ 2) ≤ log (exp (-|z|)) := log_le_log (by positivity) h1
      _ = _ := by rw [log_exp]; ring
  have hg : ∀ z : ℝ, log (exp (z - exp z)) ≤ 1 / 10 - 1 / 2 * |z| := fun z => by
    rw [log_exp]
    rcases abs_cases z with ⟨a, _⟩ | ⟨a, _⟩ <;> rw [a]
    · -- `3 / 2 z ≤ e ^ z`
      have h1 := add_one_le_exp (z - 1 / 2)
      have h2 : (3 / 2 : ℝ) ≤ exp (1 / 2) := by linarith [add_one_le_exp (1 / 2 : ℝ)]
      have h3 : exp z = exp (z - 1 / 2) * exp (1 / 2) := by rw [← exp_add]; congr 1; ring
      have h4 := exp_pos (z - 1 / 2)
      nlinarith
    · linarith [exp_pos z]
  cases L
  exacts [⟨by norm_num [falls], hg⟩, ⟨by norm_num [falls], hg⟩, ⟨by norm_num [falls], fun z => by have := hg (-z); rwa [abs_neg] at this⟩, ⟨by norm_num [falls], hl⟩, ⟨by norm_num [falls], hl⟩,
    ⟨by norm_num [falls], hn⟩, ⟨by norm_num [falls], hn⟩]

/-- **The fit in hand**, far off, in additive_distributional.rst, for any of the laws. Let the log of the density be at most `a - k |z|`. If the failures `S` have `w ⬝ᵥ g ≥ e`, and their distances from a place, by weight, never add to less than
`X > 0`, then at `g` the log-likelihood is at most `R (log (R / (k X)) - 1 + a) - R e`. -/
theorem spread_far (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) (hc : Centred D) {a k : ℝ} (hk : 0 < k) (hak : ∀ z, log (L.g z) ≤ a - k * |z|) {S : Finset ι} (hS : ∀ i ∈ S, D.known i = .failed)
    {X : ℝ} (hX : 0 < X) (hdist : ∀ m : Fin p → ℝ, X ≤ ∑ i ∈ S, D.n i * |D.y i - m ⬝ᵥ D.x i|) {g : Fin q → ℝ} {e : ℝ} (he : ∀ i ∈ S, e ≤ g ⬝ᵥ D.w i) {b0 : ℝ} (hb : 0 < b0) (m : Fin p → ℝ) :
    lik L D b0 m g ≤ D.R * (log (D.R / (k * X)) - 1 + a) - D.R * e := by
  classical
  have hR := R_pos hD
  rw [lik_centred L hc hb]
  have hpos : ∀ i, 0 < D.b b0 g i := fun i => mul_pos hb (exp_pos _)
  have h1 : ∀ i, D.n i * L.add (D.known i) (D.b b0 g i * (D.y i - m ⬝ᵥ D.x i)) ≤
      (if D.known i = .failed then D.n i * a else 0) - if i ∈ S then k * (b0 * exp e) * (D.n i * |D.y i - m ⬝ᵥ D.x i|) else 0 := by
    intro i
    have hn := (hD.n_pos i).le
    by_cases hf : D.known i = .failed
    · have h2 := mul_le_mul_of_nonneg_left (hak (D.b b0 g i * (D.y i - m ⬝ᵥ D.x i))) hn
      rw [abs_mul, abs_of_pos (hpos i)] at h2
      rw [ite_eq_left hf, hf]
      split_ifs with hi
      · have h3 : b0 * exp e ≤ D.b b0 g i := mul_le_mul_of_nonneg_left (exp_le_exp.2 (he i hi)) hb.le
        have h4 := mul_le_mul_of_nonneg_right h3 (mul_nonneg (mul_nonneg hk.le hn) (abs_nonneg (D.y i - m ⬝ᵥ D.x i)))
        simp only [SpreadLaw.add]; linarith
      · have := mul_nonneg hn (mul_nonneg hk.le (mul_nonneg (hpos i).le (abs_nonneg (D.y i - m ⬝ᵥ D.x i))))
        simp only [SpreadLaw.add]; linarith
    · have hi : i ∉ S := fun h => hf (hS i h)
      rw [ite_eq_right hf, ite_eq_right hi, sub_zero]
      exact mul_nonpos_of_nonneg_of_nonpos hn (L.add_neg hf _).le
  have h2 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h1 i
  rw [Finset.sum_sub_distrib, Finset.sum_ite_mem, Finset.univ_inter, ← Finset.mul_sum, ← Finset.sum_filter, ← Finset.sum_mul] at h2
  have h3 := mul_le_mul_of_nonneg_left (hdist m) (show 0 ≤ k * (b0 * exp e) by positivity)
  have h4 := log_line_le hR (show 0 < k * X * exp e by positivity) hb
  have h5 : log (D.R / (k * X * exp e)) = log (D.R / (k * X)) - e := by rw [← div_div, log_div (by positivity) (exp_ne_zero _), log_exp]
  rw [h5] at h4
  unfold SpreadData.R at *
  linarith

omit [Fintype ι] in
/-- The distances from the squares, as the code has it: with every weight at least `n0`, `sum n |r|` is at least the root of `n0 sum n r ^ 2`. -/
lemma distances_from_squares {S : Finset ι} {n r : ι → ℝ} {n0 Q : ℝ} (h0 : 0 ≤ n0) (hn : ∀ i ∈ S, n0 ≤ n i) (hQ : Q ≤ ∑ i ∈ S, n i * r i ^ 2) : √(n0 * Q) ≤ ∑ i ∈ S, n i * |r i| := by
  have hs : ∀ i ∈ S, 0 ≤ n i * |r i| := fun i hi => mul_nonneg (h0.trans (hn i hi)) (abs_nonneg _)
  refine sqrt_le_iff.2 ⟨Finset.sum_nonneg hs, ?_⟩
  calc n0 * Q ≤ n0 * ∑ i ∈ S, n i * r i ^ 2 := mul_le_mul_of_nonneg_left hQ h0
    _ ≤ ∑ i ∈ S, (n i * |r i|) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i hi => ?_
      rw [mul_pow, sq_abs]
      have := mul_le_mul_of_nonneg_right (hn i hi) (mul_nonneg (h0.trans (hn i hi)) (sq_nonneg (r i)))
      linarith
    _ ≤ _ := Finset.sum_sq_le_sq_sum_of_nonneg hs

/-! ## The checks of the code -/

/-- `T` is the code's ceiling at `e = 0` from the failures `S`, whose squares from a place never add to less than `Q > 0`: for any law from the numbers `falls`, or, for a Normal or a LogNormal on failures alone, from
the page's formula. -/
def Tail (L : SpreadLaw) (D : SpreadData ι p q) (S : Finset ι) (T : ℝ) : Prop :=
  (∀ i ∈ S, D.known i = .failed) ∧ ∃ Q > 0, (∀ m : Fin p → ℝ, Q ≤ ∑ i ∈ S, D.n i * (D.y i - m ⬝ᵥ D.x i) ^ 2) ∧
    ((∃ n0 > 0, (∀ i ∈ S, n0 ≤ D.n i) ∧ T = D.R * (log (D.R / ((falls L).2 * √(n0 * Q))) - 1 + (falls L).1)) ∨
      IsNormal L ∧ (∀ i, D.known i = .failed) ∧ T = -(D.R / 2) * (log (Q / D.R) + 1) - D.R * log √(2 * π))

/-- Where every unit of `S` has `w ⬝ᵥ g ≥ e`, the log-likelihood is at most `T - R e`. -/
lemma Tail.holds {L : SpreadLaw} {D : SpreadData ι p q} (hD : D.Legal) (hc : Centred D) {S : Finset ι} {T : ℝ} (h : Tail L D S T) {g : Fin q → ℝ} {e : ℝ} (he : ∀ i ∈ S, e ≤ g ⬝ᵥ D.w i) {b0 : ℝ} (hb : 0 < b0)
    (m : Fin p → ℝ) : lik L D b0 m g ≤ T - D.R * e := by
  obtain ⟨hS, Q, hQ, hsq, ⟨n0, hn0, hn, rfl⟩ | ⟨hL, hf, rfl⟩⟩ := h
  · exact spread_far L hD hc (spread_falls L).1 (spread_falls L).2 hS (sqrt_pos.2 (mul_pos hn0 hQ)) (fun m => distances_from_squares hn0.le hn (hsq m)) he hb m
  · have := spread_normal_far hL hD hf hc (S := S) (d := -g) (ε := e) (r := 1) hQ zero_le_one (fun i hi => by rw [neg_dotProduct]; linarith [he i hi]) hsq hb m
    rw [one_smul, neg_neg] at this
    linarith

/-- The least that `w ⬝ᵥ g` can be in a box, as the code has it. -/
def leastIn (w m ρ : Fin q → ℝ) : ℝ := m ⬝ᵥ w - ρ ⬝ᵥ fun a => |w a|

lemma leastIn_le {w m ρ d : Fin q → ℝ} (h : InBox m ρ d) : leastIn w m ρ ≤ d ⬝ᵥ w := by
  have : m ⬝ᵥ w - d ⬝ᵥ w ≤ ρ ⬝ᵥ fun a => |w a| := by
    rw [← sub_dotProduct]
    refine Finset.sum_le_sum fun a _ => ?_
    have h1 := le_abs_self ((m a - d a) * w a)
    rw [abs_mul, abs_sub_comm] at h1
    exact h1.trans (mul_le_mul_of_nonneg_right (h a) (abs_nonneg _))
  unfold leastIn; linarith

/-- The check of a piece of a face of the cube of directions: failures `S` whose `w ⬝ᵥ d` is at least `e > 0` in all of it, with a ceiling that is at most `M` from `far` on. -/
def FarPiece (L : SpreadLaw) (D : SpreadData ι p q) (M far : ℝ) (m ρ : Fin q → ℝ) : Prop :=
  ∃ S T e, 0 < e ∧ Tail L D S T ∧ (∀ i ∈ S, e ≤ leastIn (D.w i) m ρ) ∧ T - D.R * e * far ≤ M

/-- The check of a box of `g`: its corners by Theorem D5, or, for a Normal or a LogNormal on failures alone, by Theorem D6, or the ceiling of far off. -/
def BoxPiece (L : SpreadLaw) (D : SpreadData ι p q) (M : ℝ) (m ρ : Fin q → ℝ) : Prop :=
  (∃ (s : ι → ℝ) (K : ℝ), ∑ i, (D.n i * s i * exp (m ⬝ᵥ D.w i)) • D.x i = 0 ∧ K = -∑ i, D.n i * s i * exp (m ⬝ᵥ D.w i) * D.y i ∧ 0 < K ∧
      ∀ v : Fin q → ℝ, (∀ a, v a = -ρ a ∨ v a = ρ a) → ∃ P : ι → ℝ, (∀ i, Caps (L.add (D.known i)) (s i * exp (-(v ⬝ᵥ D.w i))) (P i)) ∧
        D.R * log (D.R / K) - D.R + ∑ i, D.n i * (P i + bent (D.known i) * (v ⬝ᵥ D.w i) ^ 2 / 2) ≤ M) ∨
    (IsNormal L ∧ (∀ i, D.known i = .failed) ∧ ∃ Q > 0,
      (∀ v : Fin q → ℝ, (∀ a, v a = -ρ a ∨ v a = ρ a) → ∀ c, Q ≤ sumSq D (fun i => weights D (-m) i * (1 - 2 * (v ⬝ᵥ D.w i))) c) ∧ -(D.R / 2) * (log (Q / D.R) + 1) - D.R * log √(2 * π) ≤ M) ∨
    ∃ S T e, Tail L D S T ∧ (∀ i ∈ S, e ≤ leastIn (D.w i) m ρ) ∧ T - D.R * e ≤ M

lemma BoxPiece.below {L : SpreadLaw} {D : SpreadData ι p q} (hD : D.Legal) (hc : Centred D) {M : ℝ} {m ρ : Fin q → ℝ} (h : BoxPiece L D M m ρ) {g : Fin q → ℝ} (hg : InBox m ρ g) {b0 : ℝ} (hb : 0 < b0) (c : Fin p → ℝ) :
    lik L D b0 c g ≤ M := by
  rcases h with ⟨s, K, h1, h2, h3, h4⟩ | ⟨hL, hf, Q, hQ, h1, h2⟩ | ⟨S, T, e, h1, h2, h3⟩
  · have := spread_ceiling_box L hD h1 h2 h3 h4 (d := g - m) (fun a => hg a) hb (b0 • c)
    rwa [add_sub_cancel, ← lik_line L hc hb] at this
  · refine le_trans ?_ h2
    have h3 := spread_normal_box hD (-m) h1 (d := -(g - m)) (fun a => by rw [Pi.neg_apply, abs_neg]; exact hg a)
    have h4 := (spread_normal_curve hL hD hf hc (-m + -(g - m)) hQ).1 h3 b0 c hb
    rwa [show -(-m + -(g - m)) = g by abel] at h4
  · exact (h1.holds hD hc (fun i hi => (h2 i hi).trans (leastIn_le hg)) hb c).trans h3

/-- All that the code checks: the faces of the cube of directions, cut into pieces, each with a ceiling that is at most `M` from `far` on, and the cube of `g` with the half side `far`, cut into boxes. -/
def Checked (L : SpreadLaw) (D : SpreadData ι p q) (M : ℝ) : Prop :=
  ∃ far > 0, (∀ (j : Fin q) (way : ℝ), way = -1 ∨ way = 1 → Cut (FarPiece L D M far) (Pi.single j way) (Function.update 1 j 0)) ∧ Cut (BoxPiece L D M) 0 fun _ => far

/-- Every direction is a number times one on a face of the cube. -/
lemma on_face {g : Fin q → ℝ} (hg : g ≠ 0) : ∃ (j : Fin q) (way : ℝ), (way = -1 ∨ way = 1) ∧ InBox (Pi.single j way) (Function.update 1 j 0) (‖g‖⁻¹ • g) := by
  have hn : 0 < ‖g‖ := norm_pos_iff.2 hg
  haveI : Nonempty (Fin q) := by
    by_contra h
    rw [not_nonempty_iff] at h
    exact hg (Subsingleton.elim _ _)
  obtain ⟨j, hj⟩ : ∃ j, ‖g j‖ = ‖g‖ := by
    obtain ⟨j, -, hj⟩ := Finset.exists_max_image Finset.univ (fun j => ‖g j‖) ⟨Classical.arbitrary _, Finset.mem_univ _⟩
    exact ⟨j, le_antisymm (norm_le_pi_norm g j) ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => hj i (Finset.mem_univ i))⟩
  have hbox : ∀ way : ℝ, ‖g‖⁻¹ * g j = way → InBox (Pi.single j way) (Function.update 1 j 0) (‖g‖⁻¹ • g) := fun way h a => by
    by_cases ha : a = j
    · subst ha; simp [h]
    · rw [Pi.single_eq_of_ne ha, Function.update_of_ne ha, sub_zero, Pi.smul_apply, smul_eq_mul, abs_mul, abs_of_pos (inv_pos.2 hn), Pi.one_apply, inv_mul_le_iff₀ hn, mul_one, ← Real.norm_eq_abs]
      exact norm_le_pi_norm g a
  rw [Real.norm_eq_abs] at hj
  rcases abs_cases (g j) with ⟨a, _⟩ | ⟨a, _⟩
  · exact ⟨j, 1, Or.inr rfl, hbox 1 (by rw [← a, hj]; exact inv_mul_cancel₀ hn.ne')⟩
  · exact ⟨j, -1, Or.inl rfl, hbox (-1) (by rw [show g j = -‖g‖ by linarith, mul_neg, inv_mul_cancel₀ hn.ne'])⟩

/-- **The fit in hand** of additive_distributional.rst, after Theorem D6. If all checks of the code hold with the level `M`, no answer has a log-likelihood above `M`, whatever its spread, place and coefficients. -/
theorem spread_verified (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) (hc : Centred D) {M : ℝ} (h : Checked L D M) {b0 : ℝ} (hb : 0 < b0) (m : Fin p → ℝ) (g : Fin q → ℝ) : lik L D b0 m g ≤ M := by
  obtain ⟨far, hfar, hface, hcube⟩ := h
  rcases le_or_gt ‖g‖ far with hg | hg
  · obtain ⟨m', ρ', h1, h2⟩ := hcube.somewhere (d := g) fun a => by
      rw [Pi.zero_apply, sub_zero, ← Real.norm_eq_abs]; exact (norm_le_pi_norm g a).trans hg
    exact h1.below hD hc h2 hb m
  · have hn : 0 < ‖g‖ := hfar.trans hg
    obtain ⟨j, way, hw, hin⟩ := on_face (norm_pos_iff.1 hn)
    obtain ⟨m', ρ', ⟨S, T, e, he, h1, h2, h3⟩, h4⟩ := (hface j way hw).somewhere hin
    have h5 : ∀ i ∈ S, ‖g‖ * e ≤ g ⬝ᵥ D.w i := fun i hi => by
      have := (h2 i hi).trans (leastIn_le h4)
      rwa [smul_dotProduct, smul_eq_mul, ← div_eq_inv_mul, le_div_iff₀ hn, mul_comm] at this
    have h6 := h1.holds hD hc h5 hb m
    have h7 := mul_le_mul_of_nonneg_left hg.le (mul_pos (R_pos hD) he).le
    linarith

/-- What far off alone gives, and `maximum_exists` rests on: if the faces are cut into pieces that each have such failures, there is a best answer, by Theorem D2. -/
theorem spread_exists_checked [NeZero q] (L : SpreadLaw) {D : SpreadData ι p q} (hD : D.Legal) (hc : Centred D) {M far : ℝ}
    (hface : ∀ (j : Fin q) (way : ℝ), way = -1 ∨ way = 1 → Cut (FarPiece L D M far) (Pi.single j way) (Function.update 1 j 0))
    (hspan : ∀ m : Fin p → ℝ, (∀ i, D.known i = .failed → m ⬝ᵥ D.x i = 0) → m = 0) : ∃ b0 m g, IsSpreadBest L D b0 m g := by
  refine spread_best_exists L hD hc (fun d hd => ?_) hspan
  rintro ⟨m, hm⟩
  have hn : 0 < ‖d‖ := norm_pos_iff.2 hd
  obtain ⟨j, way, hw, hin⟩ := on_face hd
  obtain ⟨m', ρ', ⟨S, T, e, he, ⟨hS, Q, hQ, hsq, -⟩, h2, -⟩, h4⟩ := (hface j way hw).somewhere hin
  refine absurd (hsq m) (not_le.2 (lt_of_eq_of_lt (Finset.sum_eq_zero fun i hi => ?_) hQ))
  have h5 := he.trans_le ((h2 i hi).trans (leastIn_le h4))
  rw [smul_dotProduct, smul_eq_mul] at h5
  rw [hm i (hS i hi) (pos_of_mul_pos_right h5 (inv_pos.2 hn).le), sub_self]; ring

end Surpyval.SpreadCovered

#print axioms Surpyval.SpreadCovered.spread_falls
#print axioms Surpyval.SpreadCovered.spread_far
#print axioms Surpyval.SpreadCovered.spread_verified
#print axioms Surpyval.SpreadCovered.spread_exists_checked
