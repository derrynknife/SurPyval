import SurpyvalProofs.EquivalenceCover
import SurpyvalProofs.EquivalenceGammaShape

/-!
# What a cover proves: an Exponential, and a Gamma at failures alone

`docs/proofs/equivalence_ageing.rst`, Theorem 13, for the two lives whose log age has no free shape of the kind in `EquivalenceCover.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceCoverOthers

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceCeiling Surpyval.EquivalenceCover Surpyval.EquivalenceGammaShape

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## The shape held: an Exponential -/

section Held

variable {K : Law} {n : ι → ℝ} {r : ι → EquivalenceCeiling.Row} {x : ι → Fin p → ℝ} {C : ℝ → ℝ}

/-- **Theorem 13** of equivalence_ageing.rst, its first statement, with the shape held at 1 (an Exponential): the ceiling of a range is `B - S(q) + C(q)`. -/
theorem equivalence_cover_all_exponential {κ : Type*} (hn : ∀ i, 0 ≤ n i) {Q : Set ℝ} (hl : ∀ q ∈ Q, ∀ i, (r i).Legal q) {J : κ → Set ℝ} (hQ : Q ⊆ ⋃ k, J k) {T : κ → Touch p} (hT : ∀ k, (T k).Level K n r x) {fit : ℝ}
    (settled : ∀ k, ∀ q ∈ J k ∩ Q, (T k).height K n r x - (T k).S K n r x q + C q ≤ fit + 5e-7) : ∀ a g q, q ∈ Q → ell K n r x C a g 1 q ≤ fit + 1e-6 := by
  intro a g q hq
  obtain ⟨k, hk⟩ := mem_iUnion.1 (hQ hq)
  have h1 := settled k q ⟨hk, hq⟩
  have h2 := (touch_ceiling (C := C) hn (hT k) (a := a) (g := g) one_pos (hl q hq)).1
  rw [log_one, mul_zero, add_zero, one_mul] at h2
  linarith

/-- With the shape held at any number `be`. -/
lemma cover_best_held (hn : ∀ i, 0 < n i) {Q I : Set ℝ} (hIQ : I ⊆ Q) (hI : IsCompact I) (hm : Moves r C I) {T0 : Touch p} (hT0 : T0.Firm K n r x C) {be : ℝ} (hbe : 0 < be) {a0 q0 : ℝ} {g0 : Fin p → ℝ} (hq0 : q0 ∈ Q)
    (hout : ∀ a g q, q ∈ Q → q ∉ I → ell K n r x C a g be q < ell K n r x C a0 g0 be q0) : ∃ a g q, q ∈ Q ∧ ∀ a' g' q', q' ∈ Q → ell K n r x C a' g' be q' ≤ ell K n r x C a g be q := by
  set F := ell K n r x C a0 g0 be q0 with hF
  obtain ⟨R, hR⟩ := level_bounded hn hI hm hT0 F be
  set box : Set ((ℝ × (Fin p → ℝ)) × ℝ) := Metric.closedBall 0 R ×ˢ I with hbox
  have inbox : ∀ (th : ℝ × (Fin p → ℝ)) (q : ℝ), q ∈ Q → F ≤ ell K n r x C th.1 th.2 be q → (th, q) ∈ box := fun th q hq h => by
    have hqI : q ∈ I := by by_contra hc; exact absurd (hout th.1 th.2 q hq hc) (not_lt.2 h)
    have hb : ‖th‖ ≤ R := hR th be q hbe le_rfl hqI h
    exact mk_mem_prod (mem_closedBall_zero_iff.2 hb) hqI
  have cont : ContinuousOn (fun t : (ℝ × (Fin p → ℝ)) × ℝ => ell K n r x C t.1.1 t.1.2 be t.2) box := by
    have hmap : Continuous fun t : (ℝ × (Fin p → ℝ)) × ℝ => ((t.1, be, t.2) : (ℝ × (Fin p → ℝ)) × ℝ × ℝ) := by fun_prop
    have hc := cont_ell (K := K) (n := n) (x := x) hm
    refine (hc.comp hmap.continuousOn fun t ht => ?_).congr fun t _ => rfl
    exact ⟨hbe, (mem_prod.1 ht).2⟩
  have hbc : IsCompact box := (isCompact_closedBall _ _).prod hI
  have hne : box.Nonempty := ⟨((a0, g0), q0), inbox (a0, g0) q0 hq0 (le_of_eq hF)⟩
  obtain ⟨⟨th, q⟩, hin, hmax⟩ := hbc.exists_isMaxOn hne cont
  have top : ∀ (th' : ℝ × (Fin p → ℝ)) (q' : ℝ), (th', q') ∈ box → ell K n r x C th'.1 th'.2 be q' ≤ ell K n r x C th.1 th.2 be q := fun th' q' h => isMaxOn_iff.1 hmax (th', q') h
  have hin2 : q ∈ I := (mem_prod.1 hin).2
  refine ⟨th.1, th.2, q, hIQ hin2, fun a' g' q' hq' => ?_⟩
  by_cases h : F ≤ ell K n r x C a' g' be q'
  · exact top (a', g') q' (inbox (a', g') q' hq' h)
  · exact (not_le.1 h).le.trans (top (a0, g0) q0 (inbox (a0, g0) q0 hq0 (le_of_eq hF)))

/-- **Theorem 13** of equivalence_ageing.rst, its second statement, with the shape held at 1 (an Exponential). If the numbers `q` with a point as good as the fit are in a closed and bounded range inside the model, and at one place found the second derivative is definite, there is a best answer. No
failure needs to have a known age. -/
theorem equivalence_cover_best_exponential (hn : ∀ i, 0 < n i) {Q I : Set ℝ} (hIQ : I ⊆ Q) (hI : IsCompact I) (hm : Moves r C I) {T0 : Touch p} (hT0 : T0.Firm K n r x C) {a0 q0 : ℝ} {g0 : Fin p → ℝ} (hq0 : q0 ∈ Q)
    (hout : ∀ a g q, q ∈ Q → q ∉ I → ell K n r x C a g 1 q < ell K n r x C a0 g0 1 q0) : ∃ a g q, q ∈ Q ∧ ∀ a' g' q', q' ∈ Q → ell K n r x C a' g' 1 q' ≤ ell K n r x C a g 1 q :=
  cover_best_held hn hIQ hI hm hT0 one_pos hq0 hout

end Held

/-! ## A Gamma, failures alone -/

section Gamma

variable {n : ι → ℝ} {x : ι → Fin p → ℝ} {y : ι → ℝ → ℝ} {C : ℝ → ℝ}

/-- What the Gamma's variant of Theorem 11 asks of the numbers `e i`: above 0, `Σ n e = N` and `Σ n e x = Σ n x`. -/
def Balanced (n : ι → ℝ) (x : ι → Fin p → ℝ) (e : ι → ℝ) : Prop := (∀ i, 0 < e i) ∧ ∑ i, n i * e i = ∑ i, n i ∧ ∀ j, ∑ i, n i * e i * x i j = ∑ i, n i * x i j

/-- `S(q)` for them. -/
noncomputable def sumOf (n e : ι → ℝ) (y : ι → ℝ → ℝ) (q : ℝ) : ℝ := ∑ i, n i * (e i - 1) * y i q - ∑ i, n i * e i * log (e i)

/-- **Theorem 13** of equivalence_ageing.rst, its first statement, for a Gamma, failures alone. -/
theorem equivalence_cover_all_gamma [Nonempty ι] {κ : Type*} (hn : ∀ i, 0 < n i) {Q : Set ℝ} {J : κ → Set ℝ} (hQ : Q ⊆ ⋃ k, J k) {e : κ → ι → ℝ} (he : ∀ k, Balanced n x (e k)) {fit : ℝ}
    (settled : ∀ k, ∀ q ∈ J k ∩ Q, 0 < sumOf n (e k) y q ∧ (∑ i, n i) * topOf (sumOf n (e k) y q / ∑ i, n i) + C q ≤ fit + 5e-7) :
    ∀ al a g q, 0 < al → q ∈ Q → failures n x y C al a g q ≤ fit + 1e-6 := by
  intro al a g q hal hq
  obtain ⟨k, hk⟩ := mem_iUnion.1 (hQ hq)
  obtain ⟨h1, h2⟩ := settled k q ⟨hk, hq⟩
  have := equivalence_one_ceiling_gamma (C := C) hn (he k).1 (he k).2.1 (he k).2.2 hal (a := a) g q h1
  exact this.trans (h2.trans (by linarith))

/-- `α z - e^z` is bounded above, and holds `z` where it is not low. -/
lemma gamma_row {al hi c z : ℝ} (hal : 0 < al) (hh : al ≤ hi) : al * z - exp z ≤ hi ^ 2 / 2 ∧ (c ≤ al * z - exp z → -(|c| / al) ≤ z ∧ z ≤ 2 * hi + 2 * |c| + 2) := by
  have hq : 0 ≤ z → z ^ 2 / 2 ≤ exp z := fun h => by have := quadratic_le_exp_of_nonneg h; linarith
  constructor
  · rcases le_total 0 z with h | h
    · have h1 := hq h
      have h2 := mul_le_mul_of_nonneg_right hh h
      nlinarith [sq_nonneg (hi - z)]
    · have := mul_nonpos_of_nonneg_of_nonpos hal.le h
      have h2 := exp_pos z
      have h3 : 0 ≤ hi ^ 2 / 2 := by positivity
      linarith
  · intro hc
    have ez := exp_pos z
    constructor
    · rw [neg_le, le_div_iff₀ hal]; have := neg_abs_le c; linarith
    · by_contra hn
      rw [not_le] at hn
      have hc0 := abs_nonneg c
      have hz : 0 ≤ z := by linarith
      have h1 := hq hz
      have h2 := mul_le_mul_of_nonneg_right hh hz
      have h3 := neg_abs_le c
      nlinarith

/-- **Theorem 13** of equivalence_ageing.rst, its second statement, for a Gamma, failures alone. Let the numbers `q` with a point as good as the fit be in a closed and bounded range `I` inside the model, on which the log ages move continuously; let the ranges of a cover of `I` each have numbers `e` as in
Theorem 11 with `S > 0`; and let no covariate be a mix of the others and a constant (the second derivative is then definite). There is a best answer. -/
theorem equivalence_cover_best_gamma [Nonempty ι] {κ : Type*} [Fintype κ] (hn : ∀ i, 0 < n i) {Q I : Set ℝ} (hIQ : I ⊆ Q) (hI : IsCompact I) (hy : ∀ i, ContinuousOn (y i) I) (hC : ContinuousOn C I)
    (hR : ∀ th : ℝ × (Fin p → ℝ), (∀ i, shift x th i = 0) → th = 0) {J : κ → Set ℝ} (hJ : ∀ k, IsClosed (J k)) (hIJ : I ⊆ ⋃ k, J k) {e : κ → ι → ℝ} (he : ∀ k, Balanced n x (e k)) (hS : ∀ k, ∀ q ∈ J k ∩ I, 0 < sumOf n (e k) y q)
    {al0 a0 q0 : ℝ} {g0 : Fin p → ℝ} (hal0 : 0 < al0) (hq0 : q0 ∈ Q) (hout : ∀ al a g q, 0 < al → q ∈ Q → q ∉ I → failures n x y C al a g q < failures n x y C al0 a0 g0 q0) :
    ∃ al a g q, 0 < al ∧ q ∈ Q ∧ ∀ al' a' g' q', 0 < al' → q' ∈ Q → failures n x y C al' a' g' q' ≤ failures n x y C al a g q := by
  classical
  set F := failures n x y C al0 a0 g0 q0 with hFd
  set N := ∑ i, n i with hNd
  have hN : 0 < N := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  obtain ⟨CC, hCC⟩ := hI.exists_bound_of_continuousOn hC
  -- the least of `S`
  have cS : ∀ k, ContinuousOn (sumOf n (e k) y) I := fun k => (continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (hy i)).sub continuousOn_const
  have least : ∀ k, ∃ s > 0, ∀ q ∈ J k ∩ I, s ≤ sumOf n (e k) y q := fun k => by
    rcases (J k ∩ I).eq_empty_or_nonempty with h | h
    · exact ⟨1, one_pos, fun q hq => by rw [h] at hq; exact hq.elim⟩
    · obtain ⟨q, hq, hmin⟩ := (hI.inter_left (hJ k)).exists_isMinOn h ((cS k).mono inter_subset_right)
      exact ⟨_, hS k q hq, fun q' hq' => hmin hq'⟩
  choose s hs0 hs using least
  obtain ⟨s0, hs00, hs1⟩ : ∃ s0 > 0, ∀ k, s0 ≤ s k := by
    rcases isEmpty_or_nonempty κ with h | h
    · exact ⟨1, one_pos, fun k => h.elim k⟩
    · obtain ⟨k, _, hk⟩ := Finset.exists_min_image Finset.univ s Finset.univ_nonempty
      exact ⟨s k, hs0 k, fun j => hk j (Finset.mem_univ j)⟩
  have ceil : ∀ al a g q, 0 < al → q ∈ I → F ≤ failures n x y C al a g q → F - CC ≤ N * (rise al - al * (s0 / N)) := fun al a g q hal hq h => by
    obtain ⟨k, hk⟩ := mem_iUnion.1 (hIJ hq)
    have h1 : failures n x y C al a g q ≤ N * rise al - al * sumOf n (e k) y q + C q := one_line_gamma (y := y) (C := C) hn (he k).1 (he k).2.1 (he k).2.2 hal (a := a) g q
    have h2 := mul_le_mul_of_nonneg_left ((hs1 k).trans (hs k q ⟨hk, hq⟩)) hal.le
    have h3 := (le_abs_self _).trans (hCC q hq)
    have e1 : N * (rise al - al * (s0 / N)) = N * rise al - al * s0 := by field_simp
    rw [e1]; linarith
  -- so the shapes are between two numbers above 0
  obtain ⟨lo, hi, hlo, shapes⟩ : ∃ lo hi, 0 < lo ∧ ∀ al, 0 < al → F - CC ≤ N * (rise al - al * (s0 / N)) → lo ≤ al ∧ al ≤ hi := by
    set d := s0 / N with hd
    have d0 : 0 < d := div_pos hs00 hN
    set c := (F - CC) / N with hc
    refine ⟨min 1 (exp (2 * (c - rise 1))), max 1 (2 * (2 * |rise 1 - c| + 2 * |log d| + 2) / d), lt_min one_pos (exp_pos _), fun al hal h => ?_⟩
    have h1 : c ≤ rise al - al * d := by rw [hc, div_le_iff₀ hN]; linarith
    have hald := mul_pos hal d0
    constructor
    · rcases le_total al 1 with h2 | h2
      · refine (min_le_right _ _).trans ?_
        rw [← le_log_iff_exp_le hal]
        have := rise_bounds.2 al hal h2; linarith
      · exact (min_le_left _ _).trans h2
    · rcases le_total al 1 with h2 | h2
      · exact h2.trans (le_max_left _ _)
      · refine le_trans ?_ (le_max_right _ _)
        have h3 := (rise_bounds.1 al h2).2
        have h4 := log_le_sub_one_of_pos (by positivity : 0 < al * d / 2)
        rw [log_div hald.ne' two_ne_zero, log_mul hal.ne' d0.ne'] at h4
        have h5 : log 2 ≤ 1 := by have := log_le_sub_one_of_pos (zero_lt_two (α := ℝ)); linarith
        have h6 := le_abs_self (rise 1 - c)
        have h7 := neg_abs_le (log d)
        rw [le_div_iff₀ d0]; nlinarith [abs_nonneg (rise 1 - c), abs_nonneg (log d)]
  -- each place is held
  obtain ⟨G, hG⟩ := (isCompact_Icc (a := lo) (b := hi)).exists_bound_of_continuousOn (f := fun al => log (Gamma al)) fun al hal =>
    (Surpyval.GammaDirectDigamma.hasDerivAt_logGamma (hlo.trans_le hal.1)).continuousAt.continuousWithinAt
  set top := hi ^ 2 / 2 + |G| with htop
  have top0 : 0 ≤ top := by positivity
  set c : ι → ℝ := fun i => (F - CC - N * top) / n i - |G| with hcdef
  choose Y hY using fun i => hI.exists_bound_of_continuousOn (hy i)
  set Z : ι → ℝ := fun i => |c i| / lo + 2 * |hi| + 2 * |c i| + 2 + |Y i| with hZ
  have held : ∀ (al : ℝ) (th : ℝ × (Fin p → ℝ)) (q : ℝ), 0 < al → q ∈ I → F ≤ failures n x y C al th.1 th.2 q → ∀ i, |shift x th i| ≤ Z i := fun al th q hal hq h i => by
    obtain ⟨l1, l2⟩ := shapes al hal (ceil al th.1 th.2 q hal hq h)
    have g1 := abs_le.1 ((hG al ⟨l1, l2⟩).trans (le_abs_self G))
    have e1 : failures n x y C al th.1 th.2 q = ∑ i, n i * (al * (shift x th i + y i q) - exp (shift x th i + y i q) - log (Gamma al)) + C q := rfl
    have rowtop : ∀ j, al * (shift x th j + y j q) - exp (shift x th j + y j q) - log (Gamma al) ≤ top := fun j => by
      have := (gamma_row (c := 0) (z := shift x th j + y j q) hal l2).1; rw [htop]; linarith [g1.1]
    rw [e1, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)] at h
    have h2 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ.erase i) => mul_le_mul_of_nonneg_left (rowtop j) (hn j).le
    have h3 : ∑ j ∈ Finset.univ.erase i, n j * top ≤ N * top := by rw [hNd, Finset.sum_mul]; exact Finset.sum_le_univ_sum_of_nonneg fun j => mul_nonneg (hn j).le top0
    have h4 := (le_abs_self _).trans (hCC q hq)
    have h5 : (F - CC - N * top) / n i ≤ al * (shift x th i + y i q) - exp (shift x th i + y i q) - log (Gamma al) := by rw [div_le_iff₀ (hn i)]; linarith
    obtain ⟨b1, b2⟩ := (gamma_row (c := c i) (z := shift x th i + y i q) hal l2).2 (by simp only [hcdef]; linarith [g1.1])
    have b3 : |c i| / al ≤ |c i| / lo := div_le_div_of_nonneg_left (abs_nonneg _) hlo l1
    have b4 := abs_le.1 ((hY i q hq).trans (le_abs_self (Y i)))
    have b5 := le_abs_self hi
    have b6 := abs_nonneg (c i)
    have b7 : 0 ≤ |c i| / lo := by positivity
    rw [abs_le]; simp only [hZ]; exact ⟨by linarith [abs_nonneg hi], by linarith⟩
  -- and so the coefficients
  obtain ⟨R, hRb⟩ : ∃ R, ∀ th : ℝ × (Fin p → ℝ), (∀ i, |shift x th i| ≤ Z i) → ‖th‖ ≤ R := by
    let A : (ℝ × (Fin p → ℝ)) →ₗ[ℝ] (ι → ℝ) := { toFun := fun th i => shift x th i, map_add' := fun u v => by funext i; exact shift_add u v i, map_smul' := fun c u => by funext i; exact shift_smul c u i }
    have hA : LinearMap.ker A = ⊥ := LinearMap.ker_eq_bot'.2 fun th h => hR th fun i => congrFun h i
    obtain ⟨M, _, hM⟩ := A.exists_antilipschitzWith hA
    refine ⟨M * ∑ i, |Z i|, fun th h => ?_⟩
    have h1 := hM.le_mul_dist th 0
    rw [map_zero, dist_zero_right, dist_zero_right] at h1
    refine h1.trans (mul_le_mul_of_nonneg_left ?_ M.coe_nonneg)
    refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _)).2 fun i => ?_
    exact (h i).trans ((le_abs_self _).trans (Finset.single_le_sum (f := fun i => |Z i|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)))
  -- a highest point in the box
  set box : Set (ℝ × (ℝ × (Fin p → ℝ)) × ℝ) := Icc lo hi ×ˢ (Metric.closedBall 0 R ×ˢ I) with hbox
  have inbox : ∀ (al : ℝ) (th : ℝ × (Fin p → ℝ)) (q : ℝ), 0 < al → q ∈ Q → F ≤ failures n x y C al th.1 th.2 q → (al, th, q) ∈ box := fun al th q hal hq h => by
    have hqI : q ∈ I := by by_contra hc; exact absurd (hout al th.1 th.2 q hal hq hc) (not_lt.2 h)
    exact mk_mem_prod (shapes al hal (ceil al th.1 th.2 q hal hqI h)) (mk_mem_prod (mem_closedBall_zero_iff.2 (hRb th (held al th q hal hqI h))) hqI)
  have cont : ContinuousOn (fun t : ℝ × (ℝ × (Fin p → ℝ)) × ℝ => failures n x y C t.1 t.2.1.1 t.2.1.2 t.2.2) box := by
    have mq : MapsTo (fun t : ℝ × (ℝ × (Fin p → ℝ)) × ℝ => t.2.2) box I := fun t ht => (mem_prod.1 (mem_prod.1 ht).2).2
    have cq : Continuous fun t : ℝ × (ℝ × (Fin p → ℝ)) × ℝ => t.2.2 := by fun_prop
    have ca : ContinuousOn (fun t : ℝ × (ℝ × (Fin p → ℝ)) × ℝ => t.1) box := by fun_prop
    have cG : ContinuousOn (fun t : ℝ × (ℝ × (Fin p → ℝ)) × ℝ => log (Gamma t.1)) box :=
      ContinuousOn.comp (g := fun al : ℝ => log (Gamma al)) (t := Icc lo hi) (fun al hal => (Surpyval.GammaDirectDigamma.hasDerivAt_logGamma (hlo.trans_le hal.1)).continuousAt.continuousWithinAt) ca fun t ht => (mem_prod.1 ht).1
    refine ContinuousOn.add (continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ?_) (hC.comp cq.continuousOn mq)
    have cz : ContinuousOn (fun t : ℝ × (ℝ × (Fin p → ℝ)) × ℝ => shift x t.2.1 i + y i t.2.2) box := (((cont_shift i).comp (continuous_fst.comp continuous_snd)).continuousOn).add ((hy i).comp cq.continuousOn mq)
    exact ((ca.mul cz).sub cz.rexp).sub cG
  obtain ⟨⟨al, th, q⟩, hin, hmax⟩ := (isCompact_Icc.prod ((isCompact_closedBall _ _).prod hI)).exists_isMaxOn ⟨_, inbox al0 (a0, g0) q0 hal0 hq0 le_rfl⟩ cont
  have best : ∀ (al' : ℝ) (th' : ℝ × (Fin p → ℝ)) (q' : ℝ), (al', th', q') ∈ box → failures n x y C al' th'.1 th'.2 q' ≤ failures n x y C al th.1 th.2 q := fun al' th' q' h => isMaxOn_iff.1 hmax (al', th', q') h
  refine ⟨al, th.1, th.2, q, hlo.trans_le (mem_prod.1 hin).1.1, hIQ (mem_prod.1 (mem_prod.1 hin).2).2, fun al' a' g' q' hal' hq' => ?_⟩
  by_cases h : F ≤ failures n x y C al' a' g' q'
  · exact best al' (a', g') q' (inbox al' (a', g') q' hal' hq' h)
  · exact (not_le.1 h).le.trans (best al0 (a0, g0) q0 (inbox al0 (a0, g0) q0 hal0 hq0 le_rfl))

end Gamma

end Surpyval.EquivalenceCoverOthers

#print axioms Surpyval.EquivalenceCoverOthers.equivalence_cover_all_exponential
#print axioms Surpyval.EquivalenceCoverOthers.equivalence_cover_best_exponential
#print axioms Surpyval.EquivalenceCoverOthers.equivalence_cover_all_gamma
#print axioms Surpyval.EquivalenceCoverOthers.equivalence_cover_best_gamma
