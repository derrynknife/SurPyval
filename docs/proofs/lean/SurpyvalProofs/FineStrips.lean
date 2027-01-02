import SurpyvalProofs.PiecesRare

/-!
# Fine strips

**Theorem 7** of `docs/proofs/turning_count.rst`: `fine_strip` (a), `no_level_between` (b), `fine_strip_small` (c) and `peaks_by_fine_strips` (d); and **Lemma 4**: `held_gaps` (a), `held_small` (b) and `held_slopes` (c).

`H` is the piece held, and `heldAt rows H b c` the page's `F(b, c) = ∑ W ψ (m - m_h) + A - X m_h` at the log rate `c`. At the best scale it is the slope `g` of the curve (`heldAt_eq`).
The page's ranges are sets here, that hold what they are the ranges of. For a range that is a quotient or a sum of ranges only the values that the proof needs have to be in it.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## Lemma 4 -/

/-- `D ψ`, `D = z d / dz`. -/
noncomputable def Piece.Dpsi (J : Piece) (z : ℝ) : ℝ := if J.gone then etaOf z * (1 - z - etaOf z) else -z

/-- The length of a piece, on the log scale; it counts only next to `δ`, which is 0 where there is no start. -/
noncomputable def Piece.d (J : Piece) : ℝ := log J.e - log J.s

lemma V_form {J : Piece} (h : J.Fine) {b : ℝ} (hb : 0 < b) : J.V b = 1 / b ^ 2 - J.δ b * (J.δ b + J.d) := by
  obtain ⟨hs, hse⟩ := h
  unfold Piece.V Piece.δ Piece.d tailOf
  rcases hs.eq_or_lt with e | hs
  · rw [← e, ite_eq_left rfl, ageVar_start hb]; ring
  · have hl : 0 < log J.e - log J.s := sub_pos.mpr (log_lt_log hs hse)
    have pp := (rpow_pos_of_pos hs b).ne'
    have e : J.e ^ b = J.s ^ b * exp (b * (log J.e - log J.s)) := by
      rw [rpow_def_of_pos (hs.trans hse), rpow_def_of_pos hs, ← exp_add]; congr 1; ring
    have g := (expm1_pos (mul_pos hb hl)).ne'
    unfold ageVar
    rw [ite_eq_right hs.ne', e, show J.s ^ b * exp (b * (log J.e - log J.s)) - J.s ^ b = J.s ^ b * (exp (b * (log J.e - log J.s)) - 1) by ring]
    field_simp; ring

/-- **Lemma 4 (a).** -/
theorem held_gaps {J H : Piece} (hJ : J.Fine) (hH : H.Fine) {b : ℝ} (hb : 0 < b) :
    J.m b - H.m b = (log J.e - log H.e) + (J.δ b - H.δ b) ∧ J.V b - H.V b = H.δ b * (H.δ b + H.d) - J.δ b * (J.δ b + J.d) := by
  rw [Piece.m_form hJ hb, Piece.m_form hH hb, V_form hJ hb, V_form hH hb]; constructor <;> ring

/-- **Lemma 4 (b)**, for any pieces failed in. -/
theorem held_small {Q : List Piece} {H : Piece} (hQ : ∀ J ∈ Q, J.Fine) (hH : H.Fine) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    (sumP Q fun J => J.W * etaOf (k * J.E b) * (J.m b - H.m b)) = (sumP Q fun J => J.W * (log J.e - log H.e)) + (sumP Q fun J => J.W * (J.δ b - H.δ b)) -
      (sumP Q fun J => J.W * (k * J.E b) * sigmaOf (k * J.E b) * (J.m b - H.m b)) ∧
    (sumP Q fun J => J.W * etaOf (k * J.E b)) = (sumP Q fun J => J.W) - sumP Q fun J => J.W * (k * J.E b) * sigmaOf (k * J.E b) := by
  constructor
  · rw [← sumP_add, ← sumP_sub]
    refine sumP_congr fun J hJ => ?_
    rw [eta_sigma_eq (mul_pos hk (J.E_pos (hQ J hJ) hb)), (held_gaps (hQ J hJ) hH hb).1]; ring
  · rw [← sumP_sub]
    exact sumP_congr fun J hJ => by rw [eta_sigma_eq (mul_pos hk (J.E_pos (hQ J hJ) hb))]; ring

lemma hasDeriv_sumP {P : List Piece} {F : Piece → ℝ → ℝ} {F' : Piece → ℝ} {x : ℝ} (h : ∀ J ∈ P, HasDerivAt (F J) (F' J) x) : HasDerivAt (fun x => sumP P fun J => F J x) (sumP P F') x := by
  unfold sumP
  induction P with
  | nil => exact hasDerivAt_const x 0
  | cons J P ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h J List.mem_cons_self).add (ih fun K hK => h K (List.mem_cons_of_mem _ hK))

/-- `z` along a path of the log rate. -/
lemma haz_path {J : Piece} (hJ : J.Fine) {c : ℝ → ℝ} {c' b : ℝ} (hb : 0 < b) (hc : HasDerivAt c c' b) : HasDerivAt (fun b => exp (c b) * J.E b) (exp (c b) * J.E b * (J.m b + c')) b :=
  (hc.exp.mul (hasDeriv_hazSize hJ.1 hJ.2 hb)).congr_deriv (by unfold Piece.E Piece.m; ring)

lemma psi_slope (J : Piece) {z : ℝ} (hz : 0 < z) : HasDerivAt J.psi (J.Dpsi z / z) z := by
  unfold Piece.psi Piece.Dpsi
  cases J.gone
  · simp only [Bool.false_eq_true, ite_false]; exact (hasDerivAt_neg z).congr_deriv (by have := hz.ne'; field_simp)
  · simp only [ite_true]; exact hasDeriv_etaOf hz

lemma psi_path {J : Piece} (hJ : J.Fine) {c : ℝ → ℝ} {c' b : ℝ} (hb : 0 < b) (hc : HasDerivAt c c' b) : HasDerivAt (fun b => J.psi (exp (c b) * J.E b)) (J.Dpsi (exp (c b) * J.E b) * (J.m b + c')) b := by
  have hz := mul_pos (exp_pos (c b)) (J.E_pos hJ hb)
  exact (HasDerivAt.comp b (psi_slope J hz) (haz_path hJ hb hc)).congr_deriv (by have := hz.ne'; generalize exp (c b) * J.E b = z at *; field_simp)

/-- `F` of the page. -/
noncomputable def heldAt (rows : List Row) (H : Piece) (b c : ℝ) : ℝ := (sumP (pieces rows) fun J => J.W * J.psi (exp c * J.E b) * (J.m b - H.m b)) + exactAges rows - exactly rows * H.m b

/-- `ℓ_cc`; the slope of `ℓ_c` along the line; `F_c`; and that of `F` along the line. -/
noncomputable def rateC (rows : List Row) (b c : ℝ) : ℝ := sumP (pieces rows) fun J => J.W * J.Dpsi (exp c * J.E b)
noncomputable def rateTo (rows : List Row) (φ b c : ℝ) : ℝ := sumP (pieces rows) fun J => J.W * J.Dpsi (exp c * J.E b) * (J.m b - φ)
noncomputable def heldC (rows : List Row) (H : Piece) (b c : ℝ) : ℝ := sumP (pieces rows) fun J => J.W * J.Dpsi (exp c * J.E b) * (J.m b - H.m b)
noncomputable def heldTo (rows : List Row) (H : Piece) (φ b c : ℝ) : ℝ :=
  (sumP (pieces rows) fun J => J.W * (J.Dpsi (exp c * J.E b) * (J.m b - φ) * (J.m b - H.m b) + J.psi (exp c * J.E b) * (J.V b - H.V b))) - exactly rows * H.V b

section Slopes

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {H : Piece} (hH : H.Fine)
include h

omit h in
lemma rateTo_turn (φ δ b c : ℝ) : rateTo rows (φ + δ) b c = rateTo rows φ b c - δ * rateC rows b c := by
  unfold rateTo rateC; rw [← sumP_scaled, ← sumP_sub]; exact sumP_congr fun J _ => by ring

omit h in
lemma heldTo_turn (φ δ b c : ℝ) : heldTo rows H (φ + δ) b c = heldTo rows H φ b c - δ * heldC rows H b c := by
  unfold heldTo heldC
  rw [← sumP_scaled, sub_right_comm, ← sumP_sub]
  congr 1; exact sumP_congr fun J _ => by ring

/-- `F` is the slope with the scale held for which the mean age of the piece held does not move. -/
lemma heldAt_line (b c : ℝ) : heldAt rows H b c = lineSum rows (-H.m b) b (exp c) := by
  rw [line_pieces h]; unfold heldAt; simp only [← sub_eq_add_neg]; ring

/-- **(1)**: at the best scale it is the slope of the curve. -/
lemma heldAt_eq {b c : ℝ} (h0 : rateSum rows b (exp c) = 0) : heldAt rows H b c = lineSum rows 0 b (exp c) := by
  rw [heldAt_line h]; exact line_same h0 _ _

include hH

/-- The slopes of `ℓ_c` and of `F` along any path of the log rate, whose slope there is `- φ`. -/
lemma held_path {c : ℝ → ℝ} {φ b : ℝ} (hb : 0 < b) (hc : HasDerivAt c (-φ) b) :
    HasDerivAt (fun b => rateSum rows b (exp (c b))) (rateTo rows φ b (c b)) b ∧ HasDerivAt (fun b => heldAt rows H b (c b)) (heldTo rows H φ b (c b)) b := by
  have fine := pieces_fine h
  constructor
  · have := (hasDeriv_sumP (P := pieces rows) (F := fun J b => J.W * J.psi (exp (c b) * J.E b)) (F' := fun J => J.W * J.Dpsi (exp (c b) * J.E b) * (J.m b - φ)) fun J hJ =>
      ((psi_path (fine J hJ) hb hc).const_mul J.W).congr_deriv (by ring)).add_const (exactly rows)
    exact this.congr_of_eventuallyEq (Eventually.of_forall fun b => rate_pieces h b _)
  · have mean : ∀ J : Piece, J.Fine → HasDerivAt J.m (J.V b) b := fun J hJ => hasDeriv_ageMean hJ.1 hJ.2 hb
    have := ((hasDeriv_sumP (P := pieces rows) (F := fun J b => J.W * J.psi (exp (c b) * J.E b) * (J.m b - H.m b))
      (F' := fun J => J.W * (J.Dpsi (exp (c b) * J.E b) * (J.m b - φ) * (J.m b - H.m b) + J.psi (exp (c b) * J.E b) * (J.V b - H.V b))) fun J hJ =>
      (((psi_path (fine J hJ) hb hc).const_mul J.W).mul ((mean J (fine J hJ)).sub (mean H hH))).congr_deriv (by simp only [Pi.sub_apply]; ring)).add_const (exactAges rows)).sub ((mean H hH).const_mul (exactly rows))
    exact this

omit hH in
/-- Those in `c`. -/
lemma held_inC (H : Piece) {b : ℝ} (hb : 0 < b) (c : ℝ) :
    HasDerivAt (fun c => rateSum rows b (exp c)) (rateC rows b c) c ∧ HasDerivAt (fun c => heldAt rows H b c) (heldC rows H b c) c := by
  have fine := pieces_fine h
  have psi : ∀ J ∈ pieces rows, HasDerivAt (fun c => J.psi (exp c * J.E b)) (J.Dpsi (exp c * J.E b)) c := fun J hJ => by
    have hz := mul_pos (exp_pos c) (J.E_pos (fine J hJ) hb)
    exact (HasDerivAt.comp c (psi_slope J hz) ((hasDerivAt_exp c).mul_const (J.E b))).congr_deriv (by have := (J.E_pos (fine J hJ) hb).ne'; field_simp)
  constructor
  · have := (hasDeriv_sumP (P := pieces rows) (F := fun J c => J.W * J.psi (exp c * J.E b)) (F' := fun J => J.W * J.Dpsi (exp c * J.E b)) fun J hJ => (psi J hJ).const_mul J.W).add_const (exactly rows)
    exact this.congr_of_eventuallyEq (Eventually.of_forall fun c => rate_pieces h b _)
  · exact ((hasDeriv_sumP (P := pieces rows) (F := fun J c => J.W * J.psi (exp c * J.E b) * (J.m b - H.m b)) (F' := fun J => J.W * J.Dpsi (exp c * J.E b) * (J.m b - H.m b)) fun J hJ =>
      ((psi J hJ).const_mul J.W).mul_const _).add_const (exactAges rows)).sub_const _

/-- **Lemma 4 (c)**: the slopes of `ℓ_c` and of `F` along the line `c = c₀ - φ (b - b')`, and in `c`. -/
theorem held_slopes (c₀ φ b' : ℝ) {b : ℝ} (hb : 0 < b) :
    HasDerivAt (fun b => rateSum rows b (exp (c₀ - φ * (b - b')))) (rateTo rows φ b (c₀ - φ * (b - b'))) b ∧
    HasDerivAt (fun b => heldAt rows H b (c₀ - φ * (b - b'))) (heldTo rows H φ b (c₀ - φ * (b - b'))) b ∧
    (∀ c, HasDerivAt (fun c => rateSum rows b (exp c)) (rateC rows b c) c) ∧ ∀ c, HasDerivAt (fun c => heldAt rows H b c) (heldC rows H b c) c := by
  have line : HasDerivAt (fun b => c₀ - φ * (b - b')) (-φ) b := ((((hasDerivAt_id b).sub_const b').const_mul φ).const_sub c₀).congr_deriv (by ring)
  obtain ⟨d1, d2⟩ := held_path h hH hb line
  exact ⟨d1, d2, fun c => (held_inC h H hb c).1, fun c => (held_inC h H hb c).2⟩

end Slopes

/-! ## Theorem 7 (a) and (b) -/

/-- What (a) asks for: on the shapes from `b₁` to `b₂`, and within `R` of the line `c₀ - φ (b - b')`, `- ℓ_cc ≥ μ > 0`; and on the line `|ℓ_c| ≤ μ ω`, `ω < R`. -/
structure FineStrip (rows : List Row) (b₁ b₂ b' c₀ φ μ ω R : ℝ) : Prop where
  start : 0 < b₁
  inside : b' ∈ Icc b₁ b₂
  mu : 0 < μ
  room : ω < R
  steep : ∀ b ∈ Icc b₁ b₂, ∀ c, |c - (c₀ - φ * (b - b'))| ≤ R → μ ≤ -rateC rows b c
  small : ∀ b ∈ Icc b₁ b₂, |rateSum rows b (exp (c₀ - φ * (b - b')))| ≤ μ * ω

/-- `S` is a range of `f` over the strip and the log rates within `R` of the line. -/
def RangeOver (f : ℝ → ℝ → ℝ) (b₁ b₂ b' c₀ φ R : ℝ) (S : Set ℝ) : Prop := ∀ b ∈ Icc b₁ b₂, ∀ c, |c - (c₀ - φ * (b - b'))| ≤ R → f b c ∈ S

/-- The mean value theorem from `a` to `b`, whichever is first, with slopes only inside. -/
lemma mean_inside {g : ℝ → ℝ} {S : Set ℝ} {u v a b : ℝ} (hc : ContinuousOn g (Icc u v)) (d : ∀ x ∈ Ioo u v, ∃ s ∈ S, HasDerivAt g s x) (hS : S.Nonempty) (ha : a ∈ Icc u v) (hb : b ∈ Icc u v) :
    ∃ s ∈ S, g b = g a + s * (b - a) := by
  have key : ∀ a b, a ∈ Icc u v → b ∈ Icc u v → a < b → ∃ s ∈ S, g b - g a = s * (b - a) := fun a b ha hb hab => by
    obtain ⟨z, hz, e⟩ := exists_deriv_eq_slope g hab (hc.mono (Icc_subset_Icc ha.1 hb.2)) fun x hx => by
      obtain ⟨s, -, k⟩ := d x ⟨ha.1.trans_lt hx.1, hx.2.trans_le hb.2⟩; exact k.differentiableAt.differentiableWithinAt
    obtain ⟨s, hs, k⟩ := d z ⟨ha.1.trans_lt hz.1, hz.2.trans_le hb.2⟩
    rw [k.deriv] at e
    exact ⟨s, hs, by rw [e]; have : b - a ≠ 0 := by linarith
                     field_simp⟩
  rcases lt_trichotomy a b with k | k | k
  · obtain ⟨s, hs, e⟩ := key a b ha hb k; exact ⟨s, hs, by linarith⟩
  · obtain ⟨s, hs⟩ := hS; exact ⟨s, hs, by rw [k]; ring⟩
  · obtain ⟨s, hs, e⟩ := key b a hb ha k; exact ⟨s, hs, by linarith⟩

section Strip

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {H : Piece} (hH : H.Fine)
include h hs hH

omit hH in
/-- The best log rate has a slope in the shape. -/
lemma curve_moves {u v b : ℝ} {K : ℝ → ℝ} (hu : 0 < u) (hK : ∀ b ∈ Icc u v, rateSum rows b (exp (K b)) = 0) (hb : b ∈ Ioo u v) (ne : rateC rows b (K b) ≠ 0) : ∃ c', HasDerivAt K c' b := by
  have b0 := hu.trans hb.1
  have near : ∀ᶠ x in 𝓝 b, x ∈ Icc u v := Icc_mem_nhds hb.1 hb.2
  have twice : ∀ x, 0 < x → ∀ y, HasDerivAt (fun c => rateSum rows x (exp c)) (sumRows rows fun row => row.rateTwice x (exp y)) y := fun x hx y =>
    hasDeriv_sumRows (F := fun row c => row.inRate x (exp c)) (F' := fun row c => row.rateTwice x (exp c)) fun row hr => hasDeriv_inRate_log (h row hr) hx (exp_pos y) rfl
  have e : (sumRows rows fun row => row.rateTwice b (exp (K b))) = rateC rows b (K b) := (twice b b0 _).unique (held_inC h ⟨0, 1, 0, true⟩ b0 _).1
  exact ⟨_, root_slope (F := fun b c => rateSum rows b (exp c)) (F2 := fun b c => sumRows rows fun row => row.rateTwice b (exp c))
    (near.mono hK) ((curve_continuous h hs (I := Icc u v) (fun x hx => hu.trans_le hx.1) hK).continuousAt near)
    (path_slopes h (hasDerivAt_const b (K b)) b0).2.2 (near_twice b0 h) (by simp only [e]; exact ne) ((eventually_gt_nhds b0).mono fun x hx y => twice x hx y)⟩

/-- **The slope of the slope of the curve**, `g' = F_{→b} + F_c ℓ_{c→b} / (- ℓ_cc)`. -/
lemma curve_held {u v b φ : ℝ} {K : ℝ → ℝ} (hu : 0 < u) (hK : ∀ b ∈ Icc u v, rateSum rows b (exp (K b)) = 0) (hb : b ∈ Ioo u v) (ne : rateC rows b (K b) ≠ 0) :
    HasDerivAt (fun b => lineSum rows 0 b (exp (K b))) (heldTo rows H φ b (K b) + heldC rows H b (K b) / -rateC rows b (K b) * rateTo rows φ b (K b)) b := by
  have b0 := hu.trans hb.1
  have near : ∀ᶠ x in 𝓝 b, x ∈ Icc u v := Icc_mem_nhds hb.1 hb.2
  obtain ⟨c', hc⟩ := curve_moves h hs hu hK hb ne
  have hc' : HasDerivAt K (-(φ + (-c' - φ))) b := hc.congr_deriv (by ring)
  obtain ⟨d1, d2⟩ := held_path h hH b0 hc'
  have zero := d1.unique ((hasDerivAt_const b (0:ℝ)).congr_of_eventuallyEq (near.mono hK))
  rw [rateTo_turn] at zero
  rw [heldTo_turn] at d2
  refine (d2.congr_of_eventuallyEq (near.mono fun x hx => (heldAt_eq h (hK x hx)).symm)).congr_deriv ?_
  have : rateTo rows φ b (K b) = (-c' - φ) * rateC rows b (K b) := by linarith
  rw [this]; field_simp; ring

omit hH in
/-- Next to a shape with a best rate there is one too, on both sides. -/
lemma best_beside {a c : ℝ} (a0 : 0 < a) (e : rateSum rows a (exp c) = 0) : ∃ u v, 0 < u ∧ a ∈ Ioo u v ∧ ∀ b ∈ Icc u v, ∃ c, rateSum rows b (exp c) = 0 := by
  have cont : ∀ c, ContinuousAt (fun b => rateSum rows b (exp c)) a := fun c => (path_slopes h (hasDerivAt_const a c) a0).2.2.continuousAt
  have s := best_rate h hs a0 e
  have near : ∀ᶠ b in 𝓝 a, 0 < b ∧ 0 < rateSum rows b (exp (c - 1)) ∧ rateSum rows b (exp (c + 1)) < 0 :=
    (lt_mem_nhds a0).and (((cont (c - 1)).eventually (lt_mem_nhds (s.2.1 _ (by linarith)))).and ((cont (c + 1)).eventually (gt_mem_nhds (s.2.2 _ (by linarith)))))
  obtain ⟨ε, ε0, sub⟩ := Metric.eventually_nhds_iff_ball.mp near
  have k : ∀ b ∈ Icc (a - ε / 2) (a + ε / 2), 0 < b ∧ 0 < rateSum rows b (exp (c - 1)) ∧ rateSum rows b (exp (c + 1)) < 0 := fun b hb =>
    sub b (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; exact ⟨by linarith [hb.1], by linarith [hb.2]⟩)
  refine ⟨a - ε / 2, a + ε / 2, (k _ ⟨le_rfl, by linarith⟩).1, ⟨by linarith, by linarith⟩, fun b hb => ?_⟩
  obtain ⟨b0, h1, h2⟩ := k b hb
  have cc : Continuous fun c => rateSum rows b (exp c) := continuous_iff_continuousAt.mpr fun c => (held_inC h ⟨0, 1, 0, true⟩ b0 c).1.continuousAt
  obtain ⟨x, -, hx⟩ := intermediate_value_Icc' (by linarith : c - 1 ≤ c + 1) cc.continuousOn ⟨h2.le, h1.le⟩
  exact ⟨x, hx⟩

/-- The same slope at the ends of the stretch. -/
lemma curve_held_ends {u v b φ : ℝ} {K : ℝ → ℝ} (hu : 0 < u) (hK : ∀ b ∈ Icc u v, rateSum rows b (exp (K b)) = 0) (hb : b ∈ Icc u v) (ne : rateC rows b (K b) ≠ 0) :
    HasDerivWithinAt (fun b => lineSum rows 0 b (exp (K b))) (heldTo rows H φ b (K b) + heldC rows H b (K b) / -rateC rows b (K b) * rateTo rows φ b (K b)) (Icc u v) b := by
  obtain ⟨u', v', u0, hb', ex⟩ := best_beside h hs (hu.trans_le hb.1) (hK b hb)
  have ex' : ∀ x, ∃ c, x ∈ Icc u' v' → rateSum rows x (exp c) = 0 := fun x => by
    by_cases hx : x ∈ Icc u' v'
    · obtain ⟨c, hc⟩ := ex x hx; exact ⟨c, fun _ => hc⟩
    · exact ⟨0, fun k => absurd k hx⟩
  choose M hM using ex'
  -- the best rate is one
  have same : ∀ x ∈ Icc u v, x ∈ Icc u' v' → M x = K x := fun x hx hx' => by
    have t := best_rate h hs (u0.trans_le hx'.1) (hK x hx)
    by_contra hne
    rcases lt_or_gt_of_ne hne with lt | lt
    · exact (t.2.1 _ lt).ne' (hM x hx')
    · exact (t.2.2 _ lt).ne (hM x hx')
  have e := same b hb ⟨hb'.1.le, hb'.2.le⟩
  have d := curve_held h hs hH (φ := φ) u0 hM hb' (by rw [e]; exact ne)
  rw [e] at d
  refine d.hasDerivWithinAt.congr_of_eventuallyEq ?_ (by show _ = _; simp only [e])
  filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Icc_mem_nhds hb'.1 hb'.2)] with x h1 h2
  rw [same x h1 h2]

/-- **Theorem 7 (a).** On a fine strip each shape has a best scale, just one, with its log rate `K b` within `ω` of the line. Let `FT` and `FC` be ranges of `F_{→b}` and `F_c`, let `Γ` hold every quotient of a value of `F_c` and one of `- ℓ_cc`, and `Θ` hold `F_{→b} + γ ℓ_{c→b}` for all `γ` in `Γ`.
Then the slope `g` of the curve is in both ranges of the page all over the strip, and `g'` is in `Θ` (at an end of the strip, the slope from within). -/
theorem fine_strip {b₁ b₂ b' c₀ φ μ ω R : ℝ} (S : FineStrip rows b₁ b₂ b' c₀ φ μ ω R) {FT FC Γ Θ : Set ℝ} (hFT : RangeOver (heldTo rows H φ) b₁ b₂ b' c₀ φ R FT) (hFC : RangeOver (heldC rows H) b₁ b₂ b' c₀ φ R FC)
    (hΓ : ∀ b ∈ Icc b₁ b₂, ∀ c, |c - (c₀ - φ * (b - b'))| ≤ R → RangeOver (fun x y => heldC rows H b c / -rateC rows x y) b₁ b₂ b' c₀ φ R Γ)
    (hΘ : ∀ γ ∈ Γ, RangeOver (fun b c => heldTo rows H φ b c + γ * rateTo rows φ b c) b₁ b₂ b' c₀ φ R Θ) :
    ∃ K : ℝ → ℝ, (∀ b ∈ Icc b₁ b₂, |K b - (c₀ - φ * (b - b'))| ≤ ω ∧ rateSum rows b (exp (K b)) = 0 ∧ ∀ k, 0 < k → rateSum rows b k = 0 → k = exp (K b)) ∧
      (∀ b ∈ Icc b₁ b₂, ∃ x ∈ FT, ∃ y ∈ FC, ∃ t ∈ Icc (-ω) ω, lineSum rows 0 b (exp (K b)) = heldAt rows H b' c₀ + x * (b - b') + y * t) ∧
      (∀ b ∈ Icc b₁ b₂, ∃ γ ∈ Γ, ∃ θ ∈ Θ, lineSum rows 0 b (exp (K b)) = heldAt rows H b' c₀ + γ * rateSum rows b' (exp c₀) + θ * (b - b')) ∧
      ∀ b ∈ Icc b₁ b₂, ∃ θ ∈ Θ, HasDerivWithinAt (fun b => lineSum rows 0 b (exp (K b))) θ (Icc b₁ b₂) b := by
  obtain ⟨start, inside, mu, room, steep, small⟩ := S
  have pos : ∀ b ∈ Icc b₁ b₂, 0 < b := fun b hb => start.trans_le hb.1
  have ω0 : 0 ≤ ω := by have := (abs_nonneg _).trans (small b' inside); by_contra hc; nlinarith
  -- the best rate near the line
  have ex : ∀ b, ∃ c, b ∈ Icc b₁ b₂ → |c - (c₀ - φ * (b - b'))| ≤ ω ∧ rateSum rows b (exp c) = 0 := fun b => by
    by_cases hb : b ∈ Icc b₁ b₂
    · generalize hl : c₀ - φ * (b - b') = l
      have sm := small b hb
      have st := steep b hb
      rw [hl] at sm st
      have d := fun c => (held_inC h H (pos b hb) c).1
      have cont : Continuous fun c => rateSum rows b (exp c) := continuous_iff_continuousAt.mpr fun c => (d c).continuousAt
      have tube : ∀ x ∈ Icc (l - R) (l + R), |x - l| ≤ R := fun x hx => abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩
      have mid : l ∈ Icc (l - R) (l + R) := ⟨by linarith, by linarith⟩
      have hi : l + ω ∈ Icc (l - R) (l + R) := ⟨by linarith, by linarith⟩
      have lo : l - ω ∈ Icc (l - R) (l + R) := ⟨by linarith, by linarith⟩
      obtain ⟨z1, h1, e1⟩ := mean_step (convex_Icc (l - R) (l + R)) (fun x _ => d x) mid hi
      obtain ⟨z2, h2, e2⟩ := mean_step (convex_Icc (l - R) (l + R)) (fun x _ => d x) mid lo
      have s1 := st z1 (tube z1 h1)
      have s2 := st z2 (tube z2 h2)
      have a := abs_le.mp sm
      have up : rateSum rows b (exp (l + ω)) ≤ 0 := by rw [e1]; nlinarith
      have dn : 0 ≤ rateSum rows b (exp (l - ω)) := by rw [e2]; nlinarith
      obtain ⟨c, hc, e⟩ := intermediate_value_Icc' (by linarith : l - ω ≤ l + ω) cont.continuousOn ⟨up, dn⟩
      exact ⟨c, fun _ => ⟨abs_le.mpr ⟨by linarith [hc.1], by linarith [hc.2]⟩, e⟩⟩
    · exact ⟨0, fun k => absurd k hb⟩
  choose K hK using ex
  have near : ∀ b ∈ Icc b₁ b₂, |K b - (c₀ - φ * (b - b'))| ≤ R := fun b hb => (hK b hb).1.trans room.le
  have flat : ∀ b ∈ Icc b₁ b₂, rateSum rows b (exp (K b)) = 0 := fun b hb => (hK b hb).2
  have line0 : c₀ - φ * (b' - b') = c₀ := by ring
  have tube0 : ∀ b, |c₀ - φ * (b - b') - (c₀ - φ * (b - b'))| ≤ R := fun b => by rw [sub_self, abs_zero]; linarith
  have neC : ∀ b ∈ Icc b₁ b₂, ∀ c, |c - (c₀ - φ * (b - b'))| ≤ R → rateC rows b c ≠ 0 := fun b hb c hc e => by have := steep b hb c hc; rw [e] at this; linarith
  have between : ∀ b ∈ Icc b₁ b₂, ∀ z ∈ uIcc (c₀ - φ * (b - b')) (K b), |z - (c₀ - φ * (b - b'))| ≤ R := fun b hb z hz => (abs_sub_left_of_mem_uIcc hz).trans (near b hb)
  -- the slope of the slope
  have der : ∀ b ∈ Ioo b₁ b₂, ∃ θ ∈ Θ, HasDerivAt (fun b => lineSum rows 0 b (exp (K b))) θ b := fun b hb => by
    have hb' : b ∈ Icc b₁ b₂ := ⟨hb.1.le, hb.2.le⟩
    exact ⟨_, hΘ _ (hΓ b hb' _ (near b hb') b hb' _ (near b hb')) b hb' _ (near b hb'), curve_held h hs hH start flat hb (neC b hb' _ (near b hb'))⟩
  refine ⟨K, fun b hb => ⟨(hK b hb).1, flat b hb, fun k hk e => ?_⟩, fun b hb => ?_, fun b hb => ?_, fun b hb =>
    ⟨_, hΘ _ (hΓ b hb _ (near b hb) b hb _ (near b hb)) b hb _ (near b hb), curve_held_ends h hs hH start flat hb (neC b hb _ (near b hb))⟩⟩
  · by_contra hne
    have hc : log k ≠ K b := fun e => hne (by rw [← e, exp_log hk])
    have t := best_rate h hs (pos b hb) (flat b hb)
    rcases lt_or_gt_of_ne hc with lt | lt
    · have := t.2.1 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
    · have := t.2.2 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
  · -- along the line, and then in `c`
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc b₁ b₂) (fun x hx => (held_slopes h hH c₀ φ b' (pos x hx)).2.1) inside hb
    obtain ⟨w, hw, e'⟩ := mean_step (convex_uIcc (c₀ - φ * (b - b')) (K b)) (fun x _ => (held_inC h H (pos b hb) x).2) left_mem_uIcc right_mem_uIcc
    refine ⟨_, hFT z hz _ (tube0 z), _, hFC b hb w (between b hb w hw), K b - (c₀ - φ * (b - b')), abs_le.mp (hK b hb).1, ?_⟩
    rw [← heldAt_eq h (H := H) (flat b hb), e', e, line0]; ring
  · -- the best rate at `b'`
    obtain ⟨w, hw, e1⟩ := mean_step (convex_uIcc (c₀ - φ * (b' - b')) (K b')) (fun x _ => (held_inC h H (pos b' inside) x).1) left_mem_uIcc right_mem_uIcc
    obtain ⟨w', hw', e2⟩ := mean_step (convex_uIcc (c₀ - φ * (b' - b')) (K b')) (fun x _ => (held_inC h H (pos b' inside) x).2) left_mem_uIcc right_mem_uIcc
    have t := between b' inside w hw
    have γin := hΓ b' inside w' (between b' inside w' hw') b' inside w t
    have cont : ContinuousOn (fun b => lineSum rows 0 b (exp (K b))) (Icc b₁ b₂) := fun b hb =>
      ContinuousAt.comp_continuousWithinAt (f := fun b => (b, K b)) (g := fun x : ℝ × ℝ => lineSum rows 0 x.1 (exp x.2)) (near_line (pos b hb) h 0) (continuousWithinAt_id.prodMk (curve_continuous h hs pos flat b hb))
    obtain ⟨θ, hθ, e⟩ := mean_inside cont der ⟨_, hΘ _ γin b' inside _ (tube0 b')⟩ inside hb
    refine ⟨_, γin, θ, hθ, ?_⟩
    rw [e, ← heldAt_eq h (H := H) (flat b' inside), e2]
    rw [flat b' inside] at e1
    have ne := neC b' inside w t
    have : K b' - (c₀ - φ * (b' - b')) = rateSum rows b' (exp (c₀ - φ * (b' - b'))) / -rateC rows b' w := by rw [eq_div_iff (neg_ne_zero.mpr ne)]; linarith
    rw [this, line0]; ring

omit hH in
/-- **Theorem 7 (b).** With the slope in the scale above 0 on one line and below 0 on another, and `F ≠ 0` between them all over the strip, the strip holds no level point. -/
theorem no_level_between {b₁ b₂ : ℝ} (start : 0 < b₁) {lo hi : ℝ → ℝ} (up : ∀ b ∈ Icc b₁ b₂, 0 < rateSum rows b (exp (lo b))) (down : ∀ b ∈ Icc b₁ b₂, rateSum rows b (exp (hi b)) < 0)
    (held : ∀ b ∈ Icc b₁ b₂, ∀ c ∈ Icc (lo b) (hi b), heldAt rows H b c ≠ 0) : ∀ b ∈ Icc b₁ b₂, ¬LevelAt rows b := by
  rintro b hb ⟨k, hk, f⟩
  refine Turning.no_flat_between h hs (start.trans_le hb.1) (exp_pos _) (exp_pos _) (up b hb) (down b hb) (-H.m b) (fun k hk => ?_) k hk f
  have k0 := (exp_pos _).trans hk.1
  have := held b hb (log k) ⟨(le_log_iff_exp_le k0).mpr hk.1.le, (log_le_iff_le_exp k0).mpr hk.2.le⟩
  rwa [heldAt_line h, exp_log k0] at this

end Strip

/-! ## Theorem 7 (c) -/

/-- `X + ∑ W` over the pieces failed in is the weight of the units that are known to have failed, in windows without an end. So it is 0 if and only if each such unit is in a window that ends. -/
theorem gone_balance {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : exactly rows + (sumP (pieces rows) fun J => if J.gone then J.W else 0) = 0 ↔ ∀ row ∈ rows, row.Gone → row.r ≠ ⊤ := by
  classical
  have e : exactly rows + (sumP (pieces rows) fun J => if J.gone then J.W else 0) = sumRows rows fun row => if row.Gone ∧ row.r = ⊤ then row.n else 0 := by
    unfold exactly
    rw [sumP_pieces, ← sumRows_add]
    refine sumRows_congr fun row hr => ?_
    obtain ⟨-, -, -, -, -, hkind⟩ := Row.parts (h row hr)
    rw [sumP_row]
    simp only [Bool.false_eq_true, ite_false, ite_true, ite_self, zero_add]
    suffices key : (row.Gone ∧ row.r = ⊤ → row.n * row.exact + (onEnd (fun _ => row.n) row.goneBy + onEnd (fun _ => -row.n) row.r) = row.n) ∧
        (¬(row.Gone ∧ row.r = ⊤) → row.n * row.exact + (onEnd (fun _ => row.n) row.goneBy + onEnd (fun _ => -row.n) row.r) = 0) by
      by_cases c : row.Gone ∧ row.r = ⊤
      · rw [ite_eq_left c]; exact key.1 c
      · rw [ite_eq_right c]; exact key.2 c
    unfold Row.Gone
    generalize row.goneBy = q at *
    generalize row.r = r at *
    rcases hkind with ⟨h1, rfl, -⟩ | ⟨h1, h2⟩
    · induction r <;> simp [h1, onEnd]
    · induction q with
      | top => rw [top_le_iff.mp h2]; simp [h1, onEnd]
      | coe q => induction r <;> simp [h1, onEnd]
  rw [e]
  constructor
  · intro z row hr g hc
    have : 0 < sumRows rows fun row => if row.Gone ∧ row.r = ⊤ then row.n else 0 := sumRows_pos (fun row hr => by
      split_ifs
      · exact (Row.parts (h row hr)).1.le
      · exact le_rfl) ⟨row, hr, by rw [ite_eq_left ⟨g, hc⟩]; exact (Row.parts (h row hr)).1⟩
    exact this.ne' z
  · intro w
    have : (sumRows rows fun row => if row.Gone ∧ row.r = ⊤ then row.n else 0) = sumRows rows fun row => 0 * row.n := sumRows_congr fun row hr => by rw [ite_eq_right fun c => w row hr c.1 c.2, zero_mul]
    rw [this, sumRows_scaled, zero_mul]

/-- `ψ` with its value 1 at 0 for a piece failed in; `σ` or 1; and `σ'` or 0. -/
noncomputable def Piece.psi0 (J : Piece) (z : ℝ) : ℝ := if J.gone then 1 - z * sigmaOf z else -z
noncomputable def Piece.softMoves (J : Piece) (z : ℝ) : ℝ := if J.gone then sigmaMoves z else 0

/-- `α(b, x)` and `F(b, x)`, at the rate `x K`; and their slopes in `x` and in `b`. `Z = K E`. -/
noncomputable def smallRate (rows : List Row) (K b x : ℝ) : ℝ := -sumP (pieces rows) fun J => J.W * (K * J.E b) * J.soft (x * (K * J.E b))
noncomputable def smallRateX (rows : List Row) (K b x : ℝ) : ℝ := -sumP (pieces rows) fun J => J.W * (K * J.E b) ^ 2 * J.softMoves (x * (K * J.E b))
noncomputable def smallRateB (rows : List Row) (K b x : ℝ) : ℝ := -sumP (pieces rows) fun J => J.W * (K * J.E b) * J.m b * (J.soft (x * (K * J.E b)) + x * (K * J.E b) * J.softMoves (x * (K * J.E b)))
noncomputable def smallHeld (rows : List Row) (H : Piece) (K b x : ℝ) : ℝ := (sumP (pieces rows) fun J => J.W * J.psi0 (x * (K * J.E b)) * (J.m b - H.m b)) + exactAges rows - exactly rows * H.m b
noncomputable def smallHeldX (rows : List Row) (H : Piece) (K b x : ℝ) : ℝ :=
  sumP (pieces rows) fun J => J.W * (K * J.E b) * (J.m b - H.m b) * (if J.gone then -((1 - x * (K * J.E b) * sigmaOf (x * (K * J.E b))) * (1 - sigmaOf (x * (K * J.E b)))) else -1)
noncomputable def smallHeldB (rows : List Row) (H : Piece) (K b x : ℝ) : ℝ :=
  (sumP (pieces rows) fun J => J.W * ((if J.gone then -(x * (K * J.E b) * (1 - x * (K * J.E b) * sigmaOf (x * (K * J.E b))) * (1 - sigmaOf (x * (K * J.E b)))) else -(x * (K * J.E b))) * J.m b * (J.m b - H.m b) + J.psi0 (x * (K * J.E b)) * (J.V b - H.V b))) - exactly rows * H.V b

/-- `σ + z σ' = η (1 - σ)`, also at 0. -/
lemma sigma_product {z : ℝ} (hz : 0 ≤ z) : sigmaOf z + z * sigmaMoves z = (1 - z * sigmaOf z) * (1 - sigmaOf z) := by
  rcases hz.eq_or_lt with rfl | hz
  · rw [sigmaOf_zero]; norm_num
  · have d1 := (eta_slope hz).1
    have d2 := ((hasDerivAt_id z).mul (hasDeriv_sigma hz)).const_sub 1
    have := d1.unique (d2.congr_of_eventuallyEq ((lt_mem_nhds hz).mono fun x hx => eta_sigma_eq hx))
    simp only [id, one_mul] at this
    rw [← eta_sigma_eq hz]; linarith

section Small

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {H : Piece} (hH : H.Fine) {K : ℝ} (hK : 0 < K)
include h hK

/-- `ℓ_c = x α` where every unit known to have failed is in a window that ends. -/
lemma small_rate_eq (win : ∀ row ∈ rows, row.Gone → row.r ≠ ⊤) {b x : ℝ} (hb : 0 < b) (hx : 0 < x) : rateSum rows b (x * K) = x * smallRate rows K b x := by
  have bal := (gone_balance h).mpr win
  rw [rate_pieces h]
  unfold smallRate
  have : (sumP (pieces rows) fun J => J.W * J.psi (x * K * J.E b)) = (sumP (pieces rows) fun J => if J.gone then J.W else 0) - x * sumP (pieces rows) fun J => J.W * (K * J.E b) * J.soft (x * (K * J.E b)) := by
    rw [← sumP_scaled, ← sumP_sub]
    refine sumP_congr fun J hJ => ?_
    have z := mul_pos hx (mul_pos hK (J.E_pos (pieces_fine h J hJ) hb))
    unfold Piece.psi Piece.soft
    rw [mul_assoc]
    cases J.gone
    · simp only [Bool.false_eq_true, ite_false]; ring
    · simp only [ite_true]; rw [eta_sigma_eq z]; ring
  rw [this]; linarith

lemma small_held_eq {b x : ℝ} (hb : 0 < b) (hx : 0 < x) : smallHeld rows H K b x = lineSum rows (-H.m b) b (x * K) := by
  rw [line_pieces h]
  unfold smallHeld
  have : (sumP (pieces rows) fun J => J.W * J.psi0 (x * (K * J.E b)) * (J.m b - H.m b)) = sumP (pieces rows) fun J => J.W * J.psi (x * K * J.E b) * (J.m b + -H.m b) := by
    refine sumP_congr fun J hJ => ?_
    have z := mul_pos hx (mul_pos hK (J.E_pos (pieces_fine h J hJ) hb))
    unfold Piece.psi Piece.psi0
    rw [mul_assoc x K]
    cases J.gone
    · rfl
    · simp only [ite_true]; rw [eta_sigma_eq z]; rfl
  rw [this]; ring

/-- `α` along a straight way through `(b, x)`, `x ≥ 0`. -/
lemma small_rate_way {b x : ℝ → ℝ} {b' x' t : ℝ} (hb : 0 < b t) (hx : 0 ≤ x t) (db : HasDerivAt b b' t) (dx : HasDerivAt x x' t) :
    HasDerivAt (fun t => smallRate rows K (b t) (x t)) (smallRateB rows K (b t) (x t) * b' + smallRateX rows K (b t) (x t) * x') t := by
  have fine := pieces_fine h
  have e : smallRateB rows K (b t) (x t) * b' + smallRateX rows K (b t) (x t) * x' = -sumP (pieces rows) fun J => b' * (J.W * (K * J.E (b t)) * J.m (b t) * (J.soft (x t * (K * J.E (b t))) + x t * (K * J.E (b t)) * J.softMoves (x t * (K * J.E (b t))))) +
      x' * (J.W * (K * J.E (b t)) ^ 2 * J.softMoves (x t * (K * J.E (b t)))) := by
    unfold smallRateB smallRateX; rw [sumP_add, sumP_scaled, sumP_scaled]; ring
  rw [e]
  refine (hasDeriv_sumP (P := pieces rows) (F := fun J t => J.W * (K * J.E (b t)) * J.soft (x t * (K * J.E (b t)))) fun J hJ => ?_).neg
  have dE : HasDerivAt (fun t => K * J.E (b t)) (K * (J.E (b t) * J.m (b t) * b')) t := ((hasDeriv_hazSize (fine J hJ).1 (fine J hJ).2 hb).comp t db).const_mul K
  have dz := dx.mul dE
  have z : 0 ≤ x t * (K * J.E (b t)) := mul_nonneg hx (mul_pos hK (J.E_pos (fine J hJ) hb)).le
  have ds : HasDerivAt (fun t => J.soft (x t * (K * J.E (b t)))) (J.softMoves (x t * (K * J.E (b t))) * (x' * (K * J.E (b t)) + x t * (K * (J.E (b t) * J.m (b t) * b')))) t := by
    unfold Piece.soft Piece.softMoves
    cases J.gone
    · simp only [Bool.false_eq_true, ite_false, zero_mul]; exact hasDerivAt_const t 1
    · simp only [ite_true]; exact HasDerivAt.comp t (sigma_slope z) dz
  exact ((dE.const_mul J.W).mul ds).congr_deriv (by ring)

include hH

/-- `F` along it. -/
lemma small_held_way {b x : ℝ → ℝ} {b' x' t : ℝ} (hb : 0 < b t) (hx : 0 ≤ x t) (db : HasDerivAt b b' t) (dx : HasDerivAt x x' t) :
    HasDerivAt (fun t => smallHeld rows H K (b t) (x t)) (smallHeldB rows H K (b t) (x t) * b' + smallHeldX rows H K (b t) (x t) * x') t := by
  have fine := pieces_fine h
  have mean : ∀ J : Piece, J.Fine → HasDerivAt (fun t => J.m (b t)) (J.V (b t) * b') t := fun J hJ => (hasDeriv_ageMean hJ.1 hJ.2 hb).comp t db
  have one : ∀ J ∈ pieces rows, HasDerivAt (fun t => J.W * J.psi0 (x t * (K * J.E (b t))) * (J.m (b t) - H.m (b t)))
      (b' * (J.W * ((if J.gone then -(x t * (K * J.E (b t)) * (1 - x t * (K * J.E (b t)) * sigmaOf (x t * (K * J.E (b t)))) * (1 - sigmaOf (x t * (K * J.E (b t))))) else -(x t * (K * J.E (b t)))) * J.m (b t) * (J.m (b t) - H.m (b t)) +
        J.psi0 (x t * (K * J.E (b t))) * (J.V (b t) - H.V (b t)))) +
      x' * (J.W * (K * J.E (b t)) * (J.m (b t) - H.m (b t)) * (if J.gone then -((1 - x t * (K * J.E (b t)) * sigmaOf (x t * (K * J.E (b t)))) * (1 - sigmaOf (x t * (K * J.E (b t))))) else -1))) t := fun J hJ => by
    have dE : HasDerivAt (fun t => K * J.E (b t)) (K * (J.E (b t) * J.m (b t) * b')) t := ((hasDeriv_hazSize (fine J hJ).1 (fine J hJ).2 hb).comp t db).const_mul K
    have dz := dx.mul dE
    have z : 0 ≤ x t * (K * J.E (b t)) := mul_nonneg hx (mul_pos hK (J.E_pos (fine J hJ) hb)).le
    have dm := (mean J (fine J hJ)).sub (mean H hH)
    have ds : HasDerivAt (fun t => J.psi0 (x t * (K * J.E (b t)))) ((if J.gone then -((1 - x t * (K * J.E (b t)) * sigmaOf (x t * (K * J.E (b t)))) * (1 - sigmaOf (x t * (K * J.E (b t))))) else -1) *
        (x' * (K * J.E (b t)) + x t * (K * (J.E (b t) * J.m (b t) * b')))) t := by
      unfold Piece.psi0
      cases J.gone
      · simp only [Bool.false_eq_true, ite_false]; exact dz.neg.congr_deriv (by ring)
      · simp only [ite_true]
        have d : HasDerivAt (fun z => 1 - z * sigmaOf z) (-(sigmaOf (x t * (K * J.E (b t))) + x t * (K * J.E (b t)) * sigmaMoves (x t * (K * J.E (b t))))) (x t * (K * J.E (b t))) :=
          (((hasDerivAt_id _).mul (sigma_slope z)).const_sub 1).congr_deriv (by rw [one_mul])
        rw [sigma_product z] at d
        exact HasDerivAt.comp (h₂ := fun z => 1 - z * sigmaOf z) t d dz
    refine ((ds.const_mul J.W).mul dm).congr_deriv ?_
    cases J.gone
    · simp only [Bool.false_eq_true, ite_false, Pi.sub_apply]; ring
    · simp only [ite_true, Pi.sub_apply]; ring
  refine (((hasDeriv_sumP one).add_const (exactAges rows)).sub ((mean H hH).const_mul (exactly rows))).congr_deriv ?_
  unfold smallHeldB smallHeldX; rw [sumP_add, sumP_scaled, sumP_scaled]; ring

variable (hs : ∃ row ∈ rows, row.Says)
include hs

/-- **Theorem 7 (c).** Every unit that is known to have failed is in a window that ends (`gone_balance`), so that `ℓ_c = x α` (`small_rate_eq`). Where `α(b, 0) < 0` there is no best scale. Let `α_x < 0` for `0 ≤ x ≤ 1` and `α(b, 1) < 0` all over the strip. Then at each shape of the strip with a best scale the slope `g` of the curve is in
`F(b', x') - (F_x / α_x) α(b', x') + (F_b - (F_x / α_x) α_b) (b - b')`, with ranges over the strip and `0 ≤ x ≤ 1`: `Q` holds every quotient of a value of `F_x` and one of `α_x`, `FB` the values of `F_b`, and `AB` those of `α_b`. -/
theorem fine_strip_small (win : ∀ row ∈ rows, row.Gone → row.r ≠ ⊤) {b₁ b₂ b' x₀ : ℝ} (start : 0 < b₁) (inside : b' ∈ Icc b₁ b₂) (hx₀ : x₀ ∈ Icc (0:ℝ) 1)
    (falls : ∀ b ∈ Icc b₁ b₂, ∀ x ∈ Icc (0:ℝ) 1, smallRateX rows K b x < 0) (one : ∀ b ∈ Icc b₁ b₂, smallRate rows K b 1 < 0) {Q FB AB : Set ℝ}
    (hQ : ∀ b ∈ Icc b₁ b₂, ∀ x ∈ Icc (0:ℝ) 1, ∀ c ∈ Icc b₁ b₂, ∀ y ∈ Icc (0:ℝ) 1, smallHeldX rows H K b x / smallRateX rows K c y ∈ Q)
    (hFB : ∀ b ∈ Icc b₁ b₂, ∀ x ∈ Icc (0:ℝ) 1, smallHeldB rows H K b x ∈ FB) (hAB : ∀ b ∈ Icc b₁ b₂, ∀ x ∈ Icc (0:ℝ) 1, smallRateB rows K b x ∈ AB) :
    (∀ b, 0 < b → smallRate rows K b 0 < 0 → ∀ k, 0 < k → rateSum rows b k < 0) ∧
    ∀ b ∈ Icc b₁ b₂, ∀ k, 0 < k → rateSum rows b k = 0 → ∃ q ∈ Q, ∃ f ∈ FB, ∃ a ∈ AB, lineSum rows 0 b k = smallHeld rows H K b' x₀ - q * smallRate rows K b' x₀ + (f - q * a) * (b - b') := by
  constructor
  · intro b hb neg k hk
    have e : smallRate rows K b 0 = K * startSlope rows b := by
      rw [start_pieces h]; unfold smallRate
      rw [mul_neg, ← sumP_scaled]
      refine congrArg _ (sumP_congr fun J _ => ?_)
      unfold Piece.soft Piece.half
      rw [zero_mul, sigmaOf_zero]; ring
    have := rate_below_start h hb hk win
    rw [e] at neg
    have : startSlope rows b < 0 := by by_contra hc; exact absurd neg (not_lt.mpr (mul_nonneg hK.le (not_lt.mp hc)))
    nlinarith
  · intro b hb k hk flat
    have b0 := start.trans_le hb.1
    obtain ⟨x, rfl⟩ : ∃ x, k = x * K := ⟨k / K, by rw [div_mul_cancel₀ _ hK.ne']⟩
    have x0 : 0 < x := pos_of_mul_pos_left hk hK.le
    have x1 : x < 1 := by
      by_contra hc
      have low : rateSum rows b K < 0 := by have := small_rate_eq h hK win b0 one_pos; rw [one_mul, one_mul] at this; rw [this]; exact one b hb
      have e : rateSum rows b (exp (log (x * K))) = 0 := by rw [exp_log hk]; exact flat
      rcases (not_lt.mp hc).eq_or_lt with g | g
      · rw [← g, one_mul] at flat; exact low.ne flat
      · have := (best_rate h hs b0 e).2.1 (log K) (log_lt_log hK (by nlinarith))
        rw [exp_log hK] at this; exact lt_asymm this low
    have a0 : smallRate rows K b x = 0 := by have := small_rate_eq h hK win b0 x0; rw [flat] at this; exact (mul_eq_zero.mp this.symm).resolve_left x0.ne'
    -- the straight way from `(b', x₀)` to `(b, x)`
    have B : ∀ t ∈ Icc (0:ℝ) 1, b' + t * (b - b') ∈ Icc b₁ b₂ := fun t ht => ⟨by nlinarith [mul_nonneg ht.1 (sub_nonneg.mpr hb.1), mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr inside.1)],
      by nlinarith [mul_nonneg ht.1 (sub_nonneg.mpr hb.2), mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr inside.2)]⟩
    have Xx : ∀ t ∈ Icc (0:ℝ) 1, x₀ + t * (x - x₀) ∈ Icc (0:ℝ) 1 := fun t ht => ⟨by nlinarith [mul_nonneg ht.1 x0.le, mul_nonneg (sub_nonneg.mpr ht.2) hx₀.1],
      by nlinarith [mul_nonneg ht.1 (sub_nonneg.mpr x1.le), mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr hx₀.2)]⟩
    have way : ∀ p d t : ℝ, HasDerivAt (fun t => p + t * d) d t := fun p d t => (((hasDerivAt_id t).mul_const d).const_add p).congr_deriv (one_mul d)
    have m0 : (0:ℝ) ∈ Icc (0:ℝ) 1 := ⟨le_rfl, zero_le_one⟩
    have m1 : (1:ℝ) ∈ Icc (0:ℝ) 1 := ⟨zero_le_one, le_rfl⟩
    obtain ⟨s, hs', e1⟩ := mean_step (convex_Icc (0:ℝ) 1) (fun t ht => small_rate_way h hK (start.trans_le (B t ht).1) (Xx t ht).1 (way b' (b - b') t) (way x₀ (x - x₀) t)) m0 m1
    obtain ⟨t, ht, e2⟩ := mean_step (convex_Icc (0:ℝ) 1) (fun t ht => small_held_way h hH hK (start.trans_le (B t ht).1) (Xx t ht).1 (way b' (b - b') t) (way x₀ (x - x₀) t)) m0 m1
    simp only [one_mul, zero_mul, add_zero, add_sub_cancel, sub_zero] at e1 e2
    refine ⟨_, hQ _ (B t ht) _ (Xx t ht) _ (B s hs') _ (Xx s hs'), _, hFB _ (B t ht) _ (Xx t ht), _, hAB _ (B s hs') _ (Xx s hs'), ?_⟩
    have g : lineSum rows 0 b (x * K) = smallHeld rows H K b x := by rw [small_held_eq h hK b0 x0]; exact line_same flat _ _
    have ne := (falls _ (B s hs') _ (Xx s hs')).ne
    rw [g, e2]
    rw [a0] at e1
    generalize smallRateX rows K (b' + s * (b - b')) (x₀ + s * (x - x₀)) = ax at *
    generalize smallRateB rows K (b' + s * (b - b')) (x₀ + s * (x - x₀)) = ab at *
    have : x - x₀ = -(smallRate rows K b' x₀ + ab * (b - b')) / ax := by rw [eq_div_iff ne]; linarith
    rw [this]; field_simp; ring

end Small

/-! ## Theorem 7 (d) -/

/-- A strip as in (a) with `0 ∉ Θ` and with `g ≠ 0` at both ends. -/
def SettledStrip (rows : List Row) (u v : ℝ) : Prop :=
  ∃ (H : Piece) (b' c₀ φ μ ω R : ℝ) (Γ Θ : Set ℝ), H.Fine ∧ FineStrip rows u v b' c₀ φ μ ω R ∧
    (∀ b ∈ Icc u v, ∀ c, |c - (c₀ - φ * (b - b'))| ≤ R → RangeOver (fun x y => heldC rows H b c / -rateC rows x y) u v b' c₀ φ R Γ) ∧
    (∀ γ ∈ Γ, RangeOver (fun b c => heldTo rows H φ b c + γ * rateTo rows φ b c) u v b' c₀ φ R Θ) ∧ 0 ∉ Θ ∧ ¬LevelAt rows u ∧ ¬LevelAt rows v

section Count

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says)
include h hs

/-- Such a strip has at most one level point: `g` is not level anywhere. -/
lemma settled_one {u v : ℝ} (huv : u < v) (S : SettledStrip rows u v) : OneLevel rows u v := by
  obtain ⟨H, b', c₀, φ, μ, ω, R, Γ, Θ, hH, F, hΓ, hΘ, no, lu, lv⟩ := S
  have start := F.start
  obtain ⟨K, best, -, -, der⟩ := fine_strip h hs hH F (FT := univ) (FC := univ) (fun _ _ _ _ => mem_univ _) (fun _ _ _ _ => mem_univ _) hΓ hΘ
  have pos : ∀ b ∈ Icc u v, 0 < b := fun b hb => start.trans_le hb.1
  have cont : ContinuousOn (fun b => lineSum rows 0 b (exp (K b))) (Icc u v) := fun b hb =>
    ContinuousAt.comp_continuousWithinAt (f := fun b => (b, K b)) (g := fun x : ℝ × ℝ => lineSum rows 0 x.1 (exp x.2)) (near_line (pos b hb) h 0) (continuousWithinAt_id.prodMk (curve_continuous h hs pos (fun b hb => (best b hb).2.1) b hb))
  have zero : ∀ b ∈ Icc u v, (∃ k, 0 < k ∧ FlatAt rows b k) → lineSum rows 0 b (exp (K b)) = 0 := fun b hb ⟨k, hk, f⟩ => by rw [← (best b hb).2.2 k hk f.1]; exact f.2 0
  have apart : ∀ a ∈ Icc u v, ∀ b ∈ Icc u v, a < b → (∃ k, 0 < k ∧ FlatAt rows a k) → (∃ k, 0 < k ∧ FlatAt rows b k) → False := fun a ha b hb lt fa fb => by
    obtain ⟨z, hz, e⟩ := exists_deriv_eq_zero lt (cont.mono (Icc_subset_Icc ha.1 hb.2)) ((zero a ha fa).trans (zero b hb fb).symm)
    obtain ⟨θ, hθ, d⟩ := der z ⟨ha.1.trans hz.1.le, hz.2.le.trans hb.2⟩
    rw [(d.hasDerivAt (Icc_mem_nhds (ha.1.trans_lt hz.1) (hz.2.trans_le hb.2))).deriv] at e; exact no (e ▸ hθ)
  refine ⟨start, huv, fun b hb => ⟨_, exp_pos _, (best b hb).2.1⟩, fun a ha b hb fa fb => ?_, fun k hk f => lu ⟨k, hk, f⟩, fun k hk f => lv ⟨k, hk, f⟩⟩
  rcases lt_trichotomy a b with lt | e | lt
  · exact (apart a ha b hb lt fa fb).elim
  · exact e
  · exact (apart b hb a ha lt fb fa).elim

/-- **Theorem 7 (d).** The shapes from `e 0` to `e n` are cut into strips, and each of them has no level point, by (a), (b) or (c) or in another way, or is settled. Then there are as many peaks with a shape from `e 0` to `e n` as settled strips with `g > 0` at the left end and `g < 0` at the right one. -/
theorem peaks_by_fine_strips (e : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (strips : ∀ i < n, (∀ b ∈ Icc (e i) (e (i + 1)), ¬LevelAt rows b) ∨ SettledStrip rows (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2 ∧ p.2 ∈ Icc (e 0) (e n)}.encard = {i | i < n ∧ SettledStrip rows (e i) (e (i + 1)) ∧ Rising rows (e i) ∧ Falling rows (e (i + 1))}.encard := by
  have := peaks_in_stretches (rows := rows) e hn (fun i _ => order i) (fun i => SettledStrip rows (e i) (e (i + 1)) ∧ Rising rows (e i) ∧ Falling rows (e (i + 1)))
    (fun i _ hi g => (peaks_on_one_level (φ := 0) h hs (settled_one h hs (order i hi) g.1)).1 g.2) fun i _ hi no alpha beta hp hb => by
      rcases strips i hi with k | k
      · exact k beta hb ⟨_, mul_pos hp.2.1 (rpow_pos_of_pos hp.1 _), peak_flatAt h hp⟩
      · exact (peaks_on_one_level (φ := 0) h hs (settled_one h hs (order i hi) k)).2 (fun g => no ⟨k, g⟩) alpha beta hp hb
  simpa only [Nat.zero_le, true_and] using this

end Count

end Surpyval

#print axioms Surpyval.held_gaps
#print axioms Surpyval.held_small
#print axioms Surpyval.held_slopes
#print axioms Surpyval.fine_strip
#print axioms Surpyval.no_level_between
#print axioms Surpyval.gone_balance
#print axioms Surpyval.fine_strip_small
#print axioms Surpyval.peaks_by_fine_strips
