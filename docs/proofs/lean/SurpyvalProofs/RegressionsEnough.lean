import SurpyvalProofs.RegressionsHazards

/-!
# Proportional hazards of the other baselines: Theorem 12

Theorem 12 of `docs/proofs/regressions.rst` (`haz_best`): with no way out, and `κ F(θ) > n_1 min(1, 1 - θ)` for every `θ < 1`, the likelihood has a highest point. The three cases are the page's: the law at `y1` above 1 (`case_high`), about there (`case_middle`), and far below (`case_low`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsEnough

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsHazards

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p} {y1 yK : ℝ}

/-- What the exact failures add of `log b + λ`. -/
noncomputable def exactPart (C : Curve) (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  ∑ i, (D i).n * match (D i).seen with | .failedAt x => log (θ 0) + log (C.ψ' (vOf θ x)) | _ => 0

/-- Those at `y1` and the later ones apart. -/
lemma exact_split (C : Curve) (hD : ∀ i, (D i).Legal) (θ : Fin (p + 2) → ℝ) {E1 E2 : ℝ} (h2 : 0 ≤ E2) (h1 : ∀ i, (D i).seen = .failedAt y1 → log (θ 0) + log (C.ψ' (vOf θ y1)) ≤ E1)
    (h : ∀ i x, (D i).seen = .failedAt x → x ≠ y1 → log (θ 0) + log (C.ψ' (vOf θ x)) ≤ E2) : exactPart C D θ ≤ firstWeight D y1 * E1 + exactWeight D * E2 := by
  rw [exactPart, firstWeight, exactWeight, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have n0 := (hD i).1.le
  have a := h1 i; have b := h i
  cases hs : (D i).seen <;> simp only [mul_zero, zero_mul, add_zero, le_refl]
  · rename_i x
    split
    · rename_i hx
      subst hx
      have := mul_le_mul_of_nonneg_left (a hs) n0
      have := mul_nonneg n0 h2; linarith
    · rename_i hx
      have := mul_le_mul_of_nonneg_left (b x hs hx) n0; linarith

lemma firstWeight_nonneg (hD : ∀ i, (D i).Legal) : 0 ≤ firstWeight D y1 := Finset.sum_nonneg fun i _ => by
  have := (hD i).1.le
  split
  · split <;> simp [this]
  · exact le_rfl

/-- The gain is at least that of `u2 - u1` or `u2`, as `u1` is not far below or not far above 0. -/
lemma gain_ge {N u1 u2 k : ℝ} (hN : 0 ≤ N) (hk : 0 ≤ k) : (-k ≤ u1 → N * (u2 - u1 - k) ≤ gain N u1 u2) ∧ (u1 ≤ k → N * (u2 - k) ≤ gain N u1 u2) :=
  ⟨fun h => mul_le_mul_of_nonneg_left ((le_min (by linarith) (by linarith)).trans (le_max_left _ _)) hN, fun h => mul_le_mul_of_nonneg_left ((le_min (by linarith) (by linarith)).trans (le_max_left _ _)) hN⟩

section Cases

variable {C : Curve} {κ k : ℝ} (hC : Haz C κ k) (hk : 0 ≤ k) {y2 yL : ℝ} (h12 : y1 < y2) (h2L : y2 ≤ yL)
include hC hk h12 h2L

/-- **Case `v1 ≥ 1`.** -/
lemma case_high (hD : ∀ i, (D i).Legal) (hlat : ∀ i x, (D i).seen = .failedAt x → x ≠ y1 → y2 ≤ x ∧ x ≤ yL) :
    ∃ A B : ℝ, ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → 1 ≤ vOf θ y1 → C.ψ (vOf θ yL) - C.ψ (vOf θ y2) ≤ B ∧ exactPart C D θ ≤ A + gain (firstWeight D y1 / κ) (C.ψ (vOf θ y1)) (C.ψ (vOf θ y2)) := by
  have κ0 := hC.κpos
  have g : 0 < y2 - y1 := sub_pos.2 h12
  have n1 := firstWeight_nonneg (y1 := y1) hD
  have nx := exactWeight_nonneg hD
  set ρ := 1 + (yL - y2) / (y2 - y1) with hρ
  have ρ1 : 1 ≤ ρ := by have : 0 ≤ (yL - y2) / (y2 - y1) := div_nonneg (by linarith) g.le; linarith
  refine ⟨firstWeight D y1 * (k + |log (y2 - y1)| + 3 * k / κ) + exactWeight D * (k + |log (y2 - y1)|), κ * log ρ + 2 * k, fun θ hb hv => ?_⟩
  set b := θ 0 with hbd
  have v1 : 0 < vOf θ y1 := by linarith
  have ev : ∀ x y, vOf θ y = vOf θ x + b * (y - x) := fun x y => by unfold vOf; ring
  have bg := mul_pos hb g
  have v2 : vOf θ y1 ≤ vOf θ y2 := by rw [ev y1 y2]; linarith
  have v2' : b * (y2 - y1) ≤ vOf θ y2 := by rw [ev y1 y2]; linarith
  have v2p : 0 < vOf θ y2 := by linarith
  have vL : vOf θ yL ≤ ρ * vOf θ y2 := by
    rw [ev y2 yL, hρ, add_mul, one_mul]
    have : b * (yL - y2) = (yL - y2) / (y2 - y1) * (b * (y2 - y1)) := by field_simp
    rw [this]; linarith [mul_le_mul_of_nonneg_left v2' (div_nonneg (show 0 ≤ yL - y2 by linarith) g.le)]
  have v2L : vOf θ y2 ≤ vOf θ yL := (vOf_mono hb).monotone h2L
  have l2 : log b + log (y2 - y1) ≤ log (vOf θ y2) := by rw [← log_mul hb.ne' g.ne']; exact log_le_log bg v2'
  have c1 := abs_le.1 (hC.c1 _ hv); have c2 := abs_le.1 (hC.c1 _ (hv.trans v2)); have cL := abs_le.1 (hC.c1 _ (hv.trans (v2.trans v2L)))
  have aD := neg_abs_le (log (y2 - y1))
  constructor
  · have := log_le_log (by linarith) vL
    rw [log_mul (by linarith) v2p.ne'] at this
    nlinarith
  · have E := exact_split (y1 := y1) C hD θ (E1 := log b - log (vOf θ y1) + k) (E2 := k + |log (y2 - y1)|) (by positivity)
      (fun i _ => by linarith [(abs_le.1 (hC.c2 _ hv)).2]) fun i x hx hne => by
        obtain ⟨a1, a2⟩ := hlat i x hx hne
        have w := (vOf_mono hb).monotone a1
        have := (abs_le.1 (hC.c2 _ (hv.trans (v2.trans w)))).2
        have := log_le_log v2p w
        linarith
    refine E.trans ?_
    have u1k : -k ≤ C.ψ (vOf θ y1) := by have := mul_nonneg κ0.le (log_nonneg hv); linarith [c1.1]
    have G := (gain_ge (N := firstWeight D y1 / κ) (u2 := C.ψ (vOf θ y2)) (div_nonneg n1 κ0.le) hk).1 u1k
    have G2 : firstWeight D y1 / κ * (κ * (log b + log (y2 - y1) - log (vOf θ y1)) - 3 * k) ≤ firstWeight D y1 / κ * (C.ψ (vOf θ y2) - C.ψ (vOf θ y1) - k) :=
      mul_le_mul_of_nonneg_left (by have := mul_le_mul_of_nonneg_left l2 κ0.le; linarith [c1.2, c2.1]) (div_nonneg n1 κ0.le)
    have e : firstWeight D y1 / κ * (κ * (log b + log (y2 - y1) - log (vOf θ y1)) - 3 * k) = firstWeight D y1 * (log b + log (y2 - y1) - log (vOf θ y1)) - firstWeight D y1 * (3 * k / κ) := by field_simp
    have h3 := mul_le_mul_of_nonneg_left aD n1
    rw [e] at G2
    linarith

/-- **Case `-b D / 2 ≤ v1 < 1`.** -/
lemma case_middle (hD : ∀ i, (D i).Legal) (hlat : ∀ i x, (D i).seen = .failedAt x → x ≠ y1 → y2 ≤ x ∧ x ≤ yL) :
    ∃ A B : ℝ, 0 ≤ B ∧ ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → vOf θ y1 < 1 → -(θ 0 * (y2 - y1) / 2) ≤ vOf θ y1 → C.ψ (vOf θ yL) - C.ψ (vOf θ y2) ≤ B ∧
      ∀ S, |C.ψ (vOf θ y1)| ≤ S → |C.ψ (vOf θ y2)| ≤ S → exactPart C D θ ≤ A + gain (firstWeight D y1 / κ) (C.ψ (vOf θ y1)) (C.ψ (vOf θ y2)) + (firstWeight D y1 + exactWeight D) * log (1 + (S + B)) := by
  have κ0 := hC.κpos
  have g : 0 < y2 - y1 := sub_pos.2 h12
  have n1 := firstWeight_nonneg (y1 := y1) hD
  have nx := exactWeight_nonneg hD
  set ρ := 1 + 2 * (yL - y2) / (y2 - y1) with hρ
  have ρ1 : 1 ≤ ρ := by have : 0 ≤ 2 * (yL - y2) / (y2 - y1) := div_nonneg (by linarith) g.le; linarith
  have B1 : 0 ≤ κ * log ρ + 2 * k := by have := mul_nonneg κ0.le (log_nonneg ρ1); linarith
  have B2 : 0 ≤ C.ψ ρ - C.ψ 0 := sub_nonneg.2 (C.rises.monotone (by linarith))
  set B := κ * log ρ + 2 * k + (C.ψ ρ - C.ψ 0) with hB
  set dd := (y2 - y1) / 2 with hdd
  have dd0 : 0 < dd := by positivity
  refine ⟨firstWeight D y1 * (k + |log dd| + 2 * k / κ) + exactWeight D * (k + |log dd|), B, by positivity, fun θ hb hv hv' => ?_⟩
  set b := θ 0 with hbd
  have ev : ∀ x y, vOf θ y = vOf θ x + b * (y - x) := fun x y => by unfold vOf; ring
  have bdd : 0 < b * dd := mul_pos hb dd0
  have v2 : b * dd ≤ vOf θ y2 := by rw [ev y1 y2, hdd]; linarith
  have v2p : 0 < vOf θ y2 := by linarith
  have vL : vOf θ yL ≤ ρ * vOf θ y2 := by
    rw [ev y2 yL, hρ, add_mul, one_mul]
    have : b * (yL - y2) = 2 * (yL - y2) / (y2 - y1) * (b * dd) := by rw [hdd]; field_simp
    rw [this]; linarith [mul_le_mul_of_nonneg_left v2 (div_nonneg (show 0 ≤ 2 * (yL - y2) by linarith) g.le)]
  have v2L : vOf θ y2 ≤ vOf θ yL := (vOf_mono hb).monotone h2L
  have l2 : log b + log dd ≤ log (vOf θ y2) := by rw [← log_mul hb.ne' dd0.ne']; exact log_le_log bdd v2
  have aD := neg_abs_le (log dd); have aD' := le_abs_self (log dd)
  have gap : C.ψ (vOf θ yL) - C.ψ (vOf θ y2) ≤ B := by
    rcases le_or_gt 1 (vOf θ y2) with h | h
    · have c2 := abs_le.1 (hC.c1 _ h); have cL := abs_le.1 (hC.c1 _ (h.trans v2L))
      have := log_le_log (by linarith) vL
      rw [log_mul (by linarith) v2p.ne'] at this
      nlinarith
    · have a1 := C.rises.monotone (vL.trans (mul_le_of_le_one_right (by linarith) h.le))
      have a2 := C.rises.monotone v2p.le
      linarith
  refine ⟨gap, fun S h1 h2 => ?_⟩
  have S0 : 0 ≤ S := (abs_nonneg _).trans h1
  have B0 : 0 ≤ B := by positivity
  have u1k : C.ψ (vOf θ y1) ≤ k := by
    have := C.rises.monotone hv.le
    have c := abs_le.1 (hC.c1 1 le_rfl)
    rw [log_one, mul_zero, sub_zero] at c; linarith [c.2]
  have LS1 : log (1 + S) ≤ log (1 + (S + B)) := log_le_log (by positivity) (by linarith)
  have LS0 : 0 ≤ log (1 + (S + B)) := log_nonneg (by linarith)
  have lam1 : log (C.ψ' (vOf θ y1)) ≤ k + log (1 + (S + B)) := (hC.b _ hv.le).trans (by linarith [log_le_log (by positivity) (show 1 + |C.ψ (vOf θ y1)| ≤ 1 + S by linarith)])
  -- a later exact failure
  have later : ∀ i x, (D i).seen = .failedAt x → x ≠ y1 → vOf θ y2 ≤ vOf θ x ∧ |C.ψ (vOf θ x)| ≤ S + B := fun i x hx hne => by
    obtain ⟨a1, a2⟩ := hlat i x hx hne
    have w := (vOf_mono hb).monotone a1
    have c := C.rises.monotone w; have d := C.rises.monotone ((vOf_mono hb).monotone a2)
    exact ⟨w, abs_le.2 ⟨by linarith [(abs_le.1 h2).1], by linarith [(abs_le.1 h2).2]⟩⟩
  rcases le_or_gt 1 (b * dd) with hbd | hbd
  · -- the later ages are above 1
    have v21 : 1 ≤ vOf θ y2 := hbd.trans v2
    have E := exact_split (y1 := y1) C hD θ (E1 := log b + k + log (1 + (S + B))) (E2 := k + |log dd| + log (1 + (S + B))) (by positivity)
      (fun i _ => by linarith) fun i x hx hne => by
        have w := (later i x hx hne).1
        have := (abs_le.1 (hC.c2 _ (v21.trans w))).2
        have := log_le_log v2p w
        linarith
    have G := (gain_ge (N := firstWeight D y1 / κ) (u2 := C.ψ (vOf θ y2)) (div_nonneg n1 κ0.le) hk).2 u1k
    have c2 := abs_le.1 (hC.c1 _ v21)
    have G2 : firstWeight D y1 / κ * (κ * (log b + log dd) - 2 * k) ≤ firstWeight D y1 / κ * (C.ψ (vOf θ y2) - k) :=
      mul_le_mul_of_nonneg_left (by have := mul_le_mul_of_nonneg_left l2 κ0.le; linarith [c2.1]) (div_nonneg n1 κ0.le)
    have e : firstWeight D y1 / κ * (κ * (log b + log dd) - 2 * k) = firstWeight D y1 * (log b + log dd) - firstWeight D y1 * (2 * k / κ) := by field_simp
    have h3 := mul_le_mul_of_nonneg_left aD n1
    rw [e] at G2
    linarith
  · -- `b` is bounded
    have lb : log b ≤ |log dd| := by
      have := log_le_log bdd hbd.le
      rw [log_mul hb.ne' dd0.ne', log_one] at this; linarith
    have E := exact_split (y1 := y1) C hD θ (E1 := |log dd| + k + log (1 + (S + B))) (E2 := k + |log dd| + log (1 + (S + B))) (by positivity)
      (fun i _ => by linarith) fun i x hx hne => by
        obtain ⟨w, ux⟩ := later i x hx hne
        rcases le_or_gt (vOf θ x) 1 with h | h
        · have := hC.b _ h
          have := log_le_log (by positivity) (show 1 + |C.ψ (vOf θ x)| ≤ 1 + (S + B) by linarith)
          linarith
        · have := (abs_le.1 (hC.c2 _ h.le)).2
          have := log_nonneg h.le
          linarith
    have G : 0 ≤ gain (firstWeight D y1 / κ) (C.ψ (vOf θ y1)) (C.ψ (vOf θ y2)) := mul_nonneg (div_nonneg n1 κ0.le) (le_max_right _ _)
    have : 0 ≤ firstWeight D y1 * (2 * k / κ) := by positivity
    linarith

end Cases

/-- **Case `v1 < -b D / 2`**: `b` is at most a multiple of `|ψ(v1)|`, and Lemma 4 alone is enough. -/
lemma case_low {C : Curve} {κ k : ℝ} (hC : Haz C κ k) (hk : 0 ≤ k) {y2 : ℝ} (h12 : y1 < y2) (hD : ∀ i, (D i).Legal) (h1 : y1 ∈ Ages D y1 yK) (hno : ¬ BentWayOut D y1 yK) :
    ∃ A c : ℝ, 0 < c ∧ ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → vOf θ y1 < -(θ 0 * (y2 - y1) / 2) → ∀ x ∈ Ages D y1 yK, bentLik minLaw C D θ ≤ A - c * (|C.ψ (vOf θ x)| + ‖gam θ‖) := by
  obtain ⟨A, c, c0, hc⟩ := lik_below minLaw C hD hno
  have fin : (Ages D y1 yK).Finite := speaks_finite
  have Nn := exactWeight_nonneg hD
  have gp : 0 < y2 - y1 := sub_pos.2 h12
  set N := exactWeight D
  obtain ⟨A1, A10, hA1⟩ := log_small (N := N) (d := c / 4) Nn (by positivity)
  obtain ⟨A2, A20, hA2⟩ := log_small (N := N) (d := c * (y2 - y1) / 8) Nn (by positivity)
  refine ⟨A + A1 + A2 + N * k + c / 4 * k, c / 2, by positivity, fun θ hb hv x hx => ?_⟩
  obtain ⟨xm, hxm, hmax⟩ := fin.exists_maximalFor (fun x => |C.ψ (vOf θ x)|) _ ⟨y1, h1⟩
  have hmax' : ∀ y ∈ Ages D y1 yK, |C.ψ (vOf θ y)| ≤ |C.ψ (vOf θ xm)| := fun y hy => by
    rcases le_total (|C.ψ (vOf θ y)|) (|C.ψ (vOf θ xm)|) with h | h
    · exact h
    · exact hmax hy h
  set U := |C.ψ (vOf θ xm)| with hU
  have U0 : 0 ≤ U := abs_nonneg _
  have a := hc θ hb xm hxm
  have b := exact_sum (D := D) θ C (M := k + log (1 + U)) hD fun i y hy => by
    have u1 := hmax' y ⟨i, by simp only [Speaks, hy]⟩
    rcases le_or_gt (vOf θ y) 1 with h | h
    · exact (hC.b _ h).trans (by linarith [log_le_log (by positivity) (show 1 + |C.ψ (vOf θ y)| ≤ 1 + U by linarith)])
    · have := (abs_le.1 (hC.c2 _ h.le)).2
      have := log_nonneg h.le
      have := log_nonneg (show 1 ≤ 1 + U by linarith)
      linarith
  have bg := mul_pos hb gp
  have b1 : θ 0 * (y2 - y1) ≤ 2 * (U + k) := by
    have e := hC.a (vOf θ y1) (by linarith)
    rw [abs_of_neg (by linarith)] at e
    linarith [hmax' y1 h1]
  have b3 : N * log (θ 0) ≤ c / 4 * (U + k) + A2 := by
    have t := hA2 (θ 0) hb.le
    have l := mul_le_mul_of_nonneg_left (log_le_log hb (show θ 0 ≤ 1 + θ 0 by linarith)) Nn
    have m := mul_le_mul_of_nonneg_left b1 (show 0 ≤ c / 8 by positivity)
    linarith
  have b4 := hA1 U U0
  have d1 := mul_le_mul_of_nonneg_left (hmax' x hx) c0.le
  have g0 := mul_nonneg c0.le (norm_nonneg (gam θ))
  have e : N * (log (θ 0) + (k + log (1 + U))) = N * log (θ 0) + N * k + N * log (1 + U) := by ring
  rw [e] at b
  linarith

/-- **Theorem 12** of regressions.rst (the hazards: enough). With an exact failure, two ages in what is left and no way out, let `κ F(θ) > n_1 min(1, 1 - θ)` for every `θ < 1` (written with `κ` on the other side). Then the likelihood has a highest point, and the places as good as a level are a closed and bounded set inside `b > 0`. -/
theorem haz_best {C : Curve} {κ k : ℝ} (hC : Haz C κ k) (hD : ∀ i, (D i).Legal) (hy : Ends D y1 yK) (hE : ∃ i x, (D i).seen = .failedAt x) (h2 : ∃ x ∈ Ages D y1 yK, x ≠ y1) (hno : ¬ BentWayOut D y1 yK)
    (hF : ∀ θ < 1, ((firstWeight D y1 * min 1 (1 - θ) / κ : ℝ) : EReal) < leastCost D y1 θ) :
    (∃ θ, IsSummit (bentLik minLaw C D) {θ | 0 < θ 0} θ) ∧ ∀ K0, IsCompact {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K0 ≤ bentLik minLaw C D θ} := by
  have κ0 := hC.κpos
  replace hC := hC.mono (le_max_left k 0)
  have hk : 0 ≤ max k 0 := le_max_right _ _
  generalize max k 0 = k at hC hk
  have m1 := first_mem hy hE
  -- the second age, and one not before any
  have fin : (Ages D y1 yK \ {y1}).Finite := speaks_finite.sdiff
  obtain ⟨y2, ⟨hy2, hne2⟩, hmin⟩ := fin.exists_minimalFor id _ (by obtain ⟨x, hx, hn⟩ := h2; exact ⟨x, hx, hn⟩)
  have hleast : ∀ x ∈ Ages D y1 yK, x ≠ y1 → y2 ≤ x := fun x hx hn => by
    rcases le_total y2 x with h | h
    · exact h
    · exact hmin ⟨hx, hn⟩ h
  have h12 : y1 < y2 := lt_of_le_of_ne (ages_between hy hD hy2).1 (Ne.symm hne2)
  obtain ⟨yL, ⟨h2L, hKL⟩, hlast⟩ : ∃ yL, (y2 ≤ yL ∧ yK ≤ yL) ∧ ∀ x, FoundAt D x → x ≤ yL := by
    set fa : ι → ℝ := fun i => match (D i).seen with | .failedAt x => |x| | .running _ => 0 | .failedBy x => |x| | .failedBetween _ r => |r| with hfa
    have f0 : ∀ i, 0 ≤ fa i := fun i => by simp only [hfa]; cases (D i).seen <;> simp only <;> positivity
    have fs := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => f0 i
    refine ⟨|y2| + |yK| + ∑ i, fa i, ⟨by linarith [le_abs_self y2, abs_nonneg yK], by linarith [le_abs_self yK, abs_nonneg y2]⟩, fun x ⟨i, hi⟩ => ?_⟩
    have h1 := Finset.single_le_sum (fun i _ => f0 i) (Finset.mem_univ i)
    have h2 : |x| ≤ fa i := by simp only [hfa]; rcases hi with h | h | ⟨l, h⟩ <;> simp only [h, le_refl]
    linarith [le_abs_self x, abs_nonneg y2, abs_nonneg yK]
  have hlat : ∀ i x, (D i).seen = .failedAt x → x ≠ y1 → y2 ≤ x ∧ x ≤ yL := fun i x hx hn => ⟨hleast x ⟨i, by simp only [Speaks, hx]⟩ hn, hlast x ⟨i, .inl hx⟩⟩
  -- the ceiling on the cone
  have n1 := firstWeight_nonneg (y1 := y1) hD
  obtain ⟨M, ε, M0, ε0, hcone⟩ := cone_ceiling hD hy hE ⟨y2, hy2, hne2⟩ hno (N := firstWeight D y1 / κ) fun θ hθ γ hγ => by
    have a := (hF θ hθ).trans_le (iInf₂_le γ hγ)
    rw [EReal.coe_lt_coe_iff] at a
    rwa [div_mul_eq_mul_div]
  obtain ⟨A0, hA0⟩ := lik_cone C hD hy hy2 hleast h2L hlast M0
  obtain ⟨A1, B1, h1⟩ := case_high hC hk h12 h2L hD hlat
  obtain ⟨A2, B2, B20, h2'⟩ := case_middle hC hk h12 h2L hD hlat
  obtain ⟨A3, c3, c30, h3⟩ := case_low hC hk h12 hD m1 hno
  have W0 : 0 ≤ ∑ i, (D i).n := Finset.sum_nonneg fun i _ => (hD i).1.le
  have nx := exactWeight_nonneg hD
  set W := ∑ i, (D i).n
  set B := max (max B1 B2) 0 with hB
  have B0 : 0 ≤ B := le_max_right _ _
  obtain ⟨A4, A40, hA4⟩ := log_small (N := firstWeight D y1 + exactWeight D) (d := ε / 2) (by positivity) (by positivity)
  have comp : ∀ K0, IsCompact {θ | θ ∈ {θ : Fin (p + 2) → ℝ | 0 < θ 0} ∧ K0 ≤ bentLik minLaw C D θ} := by
    refine compact_of_ceiling minLaw C hD hE m1 hy2 h12 hno (fun R => ?_) ?_
    · -- `|ψ|` grows without end
      refine ⟨max (|R| + k) (exp ((|R| + k) / κ)), fun v hv => ?_⟩
      have hR := le_abs_self R
      rcases le_total v 0 with h | h
      · exact (by linarith [hC.a v h] : |v| ≤ |R| + k).trans (le_max_left _ _)
      · refine le_trans ?_ (le_max_right _ _)
        rw [abs_of_nonneg h]
        rcases le_total v 1 with h' | h'
        · exact h'.trans (one_le_exp (by positivity))
        · have := (abs_le.1 (hC.c1 v h')).1
          have l : log v ≤ (|R| + k) / κ := by rw [le_div_iff₀ κ0]; linarith [(abs_le.1 hv).2]
          calc v = exp (log v) := (exp_log (by linarith)).symm
            _ ≤ _ := exp_le_exp.2 l
    · -- the three cases
      set c := min (ε / 8) c3 with hcdef
      have c0 : 0 < c := lt_min (by positivity) c30
      refine ⟨|A0| + W * B + |A1| + |A2| + A4 + ε / 2 * B2 + |A3| + c * B, c, c0, fun θ hb x hx => ?_⟩
      have ab := abs_nonneg A0; have ab1 := abs_nonneg A1; have ab2 := abs_nonneg A2; have ab3 := abs_nonneg A3
      have l0 := le_abs_self A0; have l1 := le_abs_self A1; have l2 := le_abs_self A2; have l3 := le_abs_self A3
      have WB : 0 ≤ W * B := mul_nonneg W0 B0
      have cB : 0 ≤ c * B := mul_nonneg c0.le B0
      have eB : 0 ≤ ε / 2 * B2 := by positivity
      rcases lt_or_ge (vOf θ y1) (-(θ 0 * (y2 - y1) / 2)) with hv | hv
      · have a := h3 θ hb hv x hx
        have : c * (|C.ψ (vOf θ x)| + ‖gam θ‖) ≤ c3 * (|C.ψ (vOf θ x)| + ‖gam θ‖) := mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity)
        linarith
      · set u1 := C.ψ (vOf θ y1) with hu1
        set u2 := C.ψ (vOf θ y2) with hu2
        set S := ‖(u1, u2, gam θ)‖ with hS
        have s1 : |u1| ≤ S := le_max_left _ _
        have s23 : ‖(u2, gam θ)‖ ≤ S := le_max_right _ _
        have s2 : |u2| ≤ S := (le_max_left _ _).trans s23
        have s3 : ‖gam θ‖ ≤ S := (le_max_right _ _).trans s23
        have S0 : 0 ≤ S := norm_nonneg _
        have le12 : u1 ≤ u2 := C.rises.monotone ((vOf_mono hb).monotone h12.le)
        have base := hA0 θ hb
        have cone := hcone u1 u2 (gam θ) le12
        change bentLik minLaw C D θ ≤ exactPart C D θ + A0 + W * (C.ψ (vOf θ yL) - u2) - _ at base
        -- in both of the other cases
        have both : C.ψ (vOf θ yL) - u2 ≤ B ∧ bentLik minLaw C D θ ≤ |A0| + W * B + |A1| + |A2| + A4 + ε / 2 * B2 - ε / 2 * S := by
          rcases le_or_gt 1 (vOf θ y1) with hv1 | hv1
          · obtain ⟨a, b⟩ := h1 θ hb hv1
            have aB : C.ψ (vOf θ yL) - u2 ≤ B := a.trans ((le_max_left _ _).trans (le_max_left _ _))
            have := mul_le_mul_of_nonneg_left aB W0
            have := mul_nonneg ε0.le S0
            exact ⟨aB, by linarith⟩
          · obtain ⟨a, b⟩ := h2' θ hb hv1 hv
            have aB : C.ψ (vOf θ yL) - u2 ≤ B := a.trans ((le_max_right _ _).trans (le_max_left _ _))
            have := mul_le_mul_of_nonneg_left aB W0
            have b' := b S s1 s2
            have l := hA4 (S + B2) (by positivity)
            exact ⟨aB, by linarith⟩
        obtain ⟨gB, up⟩ := both
        -- the size at the age `x`
        have xr := ages_between hy hD hx
        have xu : |C.ψ (vOf θ x)| ≤ S + B := by
          rcases eq_or_ne x y1 with rfl | hn
          · linarith
          · have a := C.rises.monotone ((vOf_mono hb).monotone (hleast x hx hn))
            have xL : x ≤ yL := xr.2.trans hKL
            have b := C.rises.monotone ((vOf_mono hb).monotone xL)
            refine abs_le.2 ⟨by linarith [(abs_le.1 s2).1], by linarith [(abs_le.1 s2).2]⟩
        have t1 : c * (|C.ψ (vOf θ x)| + ‖gam θ‖) ≤ c * (2 * S + B) := mul_le_mul_of_nonneg_left (by linarith) c0.le
        have t2 : c * (2 * S) ≤ ε / 8 * (2 * S) := mul_le_mul_of_nonneg_right (min_le_left _ _) (by positivity)
        have t3 : 0 ≤ ε * S := mul_nonneg ε0.le S0
        linarith
  exact ⟨bent_top_of_compact minLaw C hD comp, comp⟩

end Surpyval.RegressionsEnough

#print axioms Surpyval.RegressionsEnough.haz_best
