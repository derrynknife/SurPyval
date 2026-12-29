import Mathlib

/-!
# General lemmas: the inequality of Prékopa and Leindler

Nothing here is a statement of a page. For weights `a, b > 0` with `a + b = 1`: if
`h (a x + b y) ≥ f x ^ a * g y ^ b` for all `x` and `y`, then `∫ h ≥ (∫ f) ^ a * (∫ g) ^ b`
(`leindler`, for functions of `n` real numbers with values from 0 to infinity). So the integral of a
function that is log-concave in all its variables together, over some of them, is log-concave in the
others (`integral_logConcave`, a theorem of Prékopa, 1973). Mathlib has neither. The inequality of
Brascamp and Lieb (1976) on variances is what this says of second derivatives.
-/

open Set Filter Topology MeasureTheory
open scoped ENNReal NNReal Pointwise

namespace Surpyval.GeneralLeindler

/-! ## Lengths of sets of numbers -/

lemma volume_affine (a : ℝ≥0) (c : ℝ) (K : Set ℝ) : volume ((fun x => a * x + c) '' K) = a * volume K := by
  have e : (fun x : ℝ => (a : ℝ) * x + c) '' K = (fun x => x + c) '' ((a : ℝ) • K) := by
    rw [← image_smul, image_image]; rfl
  rw [e, image_add_right, measure_preimage_add_right, Measure.addHaar_smul]
  simp

/-- The theorem of Brunn and Minkowski on the line, for closed and bounded sets. -/
lemma length_compact {a b : ℝ≥0} {K L C : Set ℝ} (hK : IsCompact K) (hL : IsCompact L)
    (K0 : K.Nonempty) (L0 : L.Nonempty) (h : ∀ x ∈ K, ∀ y ∈ L, a * x + b * y ∈ C) :
    a * volume K + b * volume L ≤ volume C := by
  obtain ⟨M, hM, top⟩ := hK.exists_isGreatest K0
  obtain ⟨m, hm, bot⟩ := hL.exists_isLeast L0
  set A := (fun x : ℝ => (a : ℝ) * x + b * m) '' K
  set B := (fun x : ℝ => (b : ℝ) * x + a * M) '' L
  have cB : IsCompact B := hL.image (by fun_prop)
  have dis : AEDisjoint volume A B := by
    have : A ∩ B ⊆ {a * M + b * m} := by
      rintro z ⟨⟨x, hx, rfl⟩, ⟨y, hy, e⟩⟩
      have h1 := mul_le_mul_of_nonneg_left (top hx) a.coe_nonneg
      have h2 := mul_le_mul_of_nonneg_left (bot hy) b.coe_nonneg
      simp only at e
      exact mem_singleton_iff.mpr (by simp only; linarith)
    exact measure_mono_null this (by simp)
  rw [← volume_affine a (b * m) K, ← volume_affine b (a * M) L,
    ← measure_union₀ cB.measurableSet.nullMeasurableSet dis]
  refine measure_mono (union_subset ?_ ?_)
  · rintro _ ⟨x, hx, rfl⟩; exact h x hx m hm
  · rintro _ ⟨y, hy, rfl⟩
    have := h M hM y hy
    simp only; rwa [add_comm]

/-- For any measurable sets that are not empty. -/
lemma length_sum {a b : ℝ≥0} {A B C : Set ℝ} (hA : MeasurableSet A) (hB : MeasurableSet B)
    (A0 : A.Nonempty) (B0 : B.Nonempty) (h : ∀ x ∈ A, ∀ y ∈ B, a * x + b * y ∈ C) :
    a * volume A + b * volume B ≤ volume C := by
  obtain ⟨x0, hx0⟩ := A0
  obtain ⟨y0, hy0⟩ := B0
  let I (S : Set ℝ) := {K : Set ℝ // K ⊆ S ∧ IsCompact K}
  have sup : ∀ {S : Set ℝ}, MeasurableSet S → volume S = ⨆ K : I S, volume K.1 := fun {S} hS => by
    rw [hS.measure_eq_iSup_isCompact, iSup_subtype]
    exact iSup_congr fun K => by rw [iSup_and]
  have : Nonempty (I A) := ⟨⟨∅, empty_subset _, isCompact_empty⟩⟩
  have : Nonempty (I B) := ⟨⟨∅, empty_subset _, isCompact_empty⟩⟩
  rw [sup hA, sup hB, ENNReal.mul_iSup, ENNReal.mul_iSup]
  refine ENNReal.iSup_add_iSup_le fun K L => ?_
  have := length_compact (a := a) (b := b) (C := C) (K.2.2.insert x0) (L.2.2.insert y0) (insert_nonempty _ _)
    (insert_nonempty _ _) fun x hx y hy =>
      h x (insert_subset hx0 K.2.1 hx) y (insert_subset hy0 L.2.1 hy)
  exact (add_le_add (mul_le_mul_right (measure_mono (subset_insert _ _)) _)
    (mul_le_mul_right (measure_mono (subset_insert _ _)) _)).trans this

/-! ## One variable -/

/-- The integral of a function that is at most 1, by its levels. -/
lemma levels {f : ℝ → ℝ≥0∞} (hf : Measurable f) (h1 : ∀ x, f x ≤ 1) :
    ∫⁻ x, f x = ∫⁻ t in Ioo (0 : ℝ) 1, volume {x | ENNReal.ofReal t < f x} := by
  have fin : ∀ x, f x ≠ ∞ := fun x => ne_top_of_le_ne_top ENNReal.one_ne_top (h1 x)
  have e : ∫⁻ x, f x = ∫⁻ x, ENNReal.ofReal (f x).toReal :=
    lintegral_congr fun x => (ENNReal.ofReal_toReal (fin x)).symm
  rw [e, lintegral_eq_lintegral_meas_lt volume (Eventually.of_forall fun x => ENNReal.toReal_nonneg)
    hf.ennreal_toReal.aemeasurable]
  have s : Ioi (0 : ℝ) = Ioo 0 1 ∪ Ici 1 := (Ioo_union_Ici_eq_Ioi one_pos).symm
  have z : ∫⁻ t in Ici (1 : ℝ), volume {x | t < (f x).toReal} = 0 := by
    refine (setLIntegral_congr_fun measurableSet_Ici fun t ht => ?_).trans (lintegral_zero)
    have : {x | t < (f x).toReal} = ∅ := by
      refine eq_empty_of_forall_notMem fun x hx => ?_
      have h2 : (f x).toReal ≤ 1 := by simpa using ENNReal.toReal_mono ENNReal.one_ne_top (h1 x)
      have h3 : (1 : ℝ) ≤ t := ht
      have h4 : t < (f x).toReal := hx
      linarith
    simp only [this, measure_empty]
  rw [s, lintegral_union measurableSet_Ici (by
    rw [disjoint_left]; exact fun x hx hx' => absurd hx.2 (not_lt.mpr hx')), z, add_zero]
  refine setLIntegral_congr_fun measurableSet_Ioo fun t ht => ?_
  congr 1; ext x
  exact (ENNReal.ofReal_lt_iff_lt_toReal ht.1.le (fin x)).symm

variable {a b : ℝ≥0}

lemma line_one (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) {f g h : ℝ → ℝ≥0∞} (hf : Measurable f)
    (hg : Measurable g) (hh : Measurable h) (f1 : ⨆ x, f x = 1) (g1 : ⨆ x, g x = 1)
    (H : ∀ x y, f x ^ (a : ℝ) * g y ^ (b : ℝ) ≤ h (a * x + b * y)) :
    a * (∫⁻ x, f x) + b * (∫⁻ x, g x) ≤ ∫⁻ x, h x := by
  have a0 : (0 : ℝ) < a := ha
  have b0 : (0 : ℝ) < b := hb
  have fle : ∀ x, f x ≤ 1 := fun x => f1 ▸ le_iSup f x
  have gle : ∀ x, g x ≤ 1 := fun x => g1 ▸ le_iSup g x
  have mono : ∫⁻ x, min (h x) 1 ≤ ∫⁻ x, h x := lintegral_mono fun x => min_le_left _ _
  refine le_trans ?_ mono
  have mm : ∀ {f : ℝ → ℝ≥0∞}, Measurable fun t : ℝ => volume {x | ENNReal.ofReal t < f x} := fun {f} =>
    (show Antitone fun t : ℝ => volume {x | ENNReal.ofReal t < f x} from fun s t hst =>
      measure_mono fun x hx => (ENNReal.ofReal_le_ofReal hst).trans_lt hx).measurable
  rw [levels hf fle, levels hg gle, levels (hh.min measurable_const) fun x => min_le_right _ _,
    ← lintegral_const_mul _ mm, ← lintegral_const_mul _ mm, ← lintegral_add_left (mm.const_mul _)]
  refine setLIntegral_mono mm fun t ht => ?_
  have t1 : ENNReal.ofReal t < 1 := by
    rw [← ENNReal.ofReal_one]; exact (ENNReal.ofReal_lt_ofReal_iff one_pos).mpr ht.2
  have t0 : ENNReal.ofReal t ≠ 0 := by simpa using ht.1
  have tt : ENNReal.ofReal t ≠ ∞ := ENNReal.ofReal_ne_top
  have nf : {x | ENNReal.ofReal t < f x}.Nonempty := by
    obtain ⟨x, hx⟩ := lt_iSup_iff.mp (t1.trans_eq f1.symm); exact ⟨x, hx⟩
  have ng : {x | ENNReal.ofReal t < g x}.Nonempty := by
    obtain ⟨x, hx⟩ := lt_iSup_iff.mp (t1.trans_eq g1.symm); exact ⟨x, hx⟩
  refine length_sum (measurableSet_lt measurable_const hf) (measurableSet_lt measurable_const hg)
    nf ng fun x hx y hy => ?_
  have hx' : ENNReal.ofReal t < f x := hx
  have hy' : ENNReal.ofReal t < g y := hy
  have low : ENNReal.ofReal t < f x ^ (a : ℝ) * g y ^ (b : ℝ) := by
    calc ENNReal.ofReal t = ENNReal.ofReal t ^ (a : ℝ) * ENNReal.ofReal t ^ (b : ℝ) := by
          rw [← ENNReal.rpow_add _ _ t0 tt, ← NNReal.coe_add, hab]; simp
      _ < _ := ENNReal.mul_lt_mul (ENNReal.rpow_lt_rpow hx' a0) (ENNReal.rpow_lt_rpow hy' b0)
  exact lt_min (low.trans_le (H x y)) t1

/-- One variable, bounded functions. -/
lemma line_bounded (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) {f g h : ℝ → ℝ≥0∞} (hf : Measurable f)
    (hg : Measurable g) (hh : Measurable h) (f1 : ⨆ x, f x ≠ ∞) (g1 : ⨆ x, g x ≠ ∞)
    (H : ∀ x y, f x ^ (a : ℝ) * g y ^ (b : ℝ) ≤ h (a * x + b * y)) :
    (∫⁻ x, f x) ^ (a : ℝ) * (∫⁻ x, g x) ^ (b : ℝ) ≤ ∫⁻ x, h x := by
  have a0 : (0 : ℝ) < a := ha
  have b0 : (0 : ℝ) < b := hb
  set F := ⨆ x, f x with hF
  set G := ⨆ x, g x with hG
  rcases eq_or_ne F 0 with F0 | F0
  · have : ∀ x, f x = 0 := fun x => by simpa [← hF, F0] using le_iSup f x
    simp [this, a0]
  rcases eq_or_ne G 0 with G0 | G0
  · have : ∀ x, g x = 0 := fun x => by simpa [← hG, G0] using le_iSup g x
    simp [this, b0]
  set c := F⁻¹ ^ (a : ℝ) * G⁻¹ ^ (b : ℝ) with hc
  have key := line_one ha hb hab (f := fun x => f x * F⁻¹) (g := fun x => g x * G⁻¹)
    (h := fun x => h x * c) (hf.mul_const _) (hg.mul_const _) (hh.mul_const _)
    (by rw [← ENNReal.iSup_mul, ← hF, ENNReal.mul_inv_cancel F0 f1])
    (by rw [← ENNReal.iSup_mul, ← hG, ENNReal.mul_inv_cancel G0 g1])
    (fun x y => by
      rw [ENNReal.mul_rpow_of_nonneg _ _ a0.le, ENNReal.mul_rpow_of_nonneg _ _ b0.le, hc,
        mul_mul_mul_comm]
      exact mul_le_mul_left (H x y) _)
  rw [lintegral_mul_const _ hf, lintegral_mul_const _ hg, lintegral_mul_const _ hh] at key
  have am := (ENNReal.geom_mean_le_arith_mean2_weighted a b ((∫⁻ x, f x) * F⁻¹) ((∫⁻ x, g x) * G⁻¹)
    hab).trans key
  rw [ENNReal.mul_rpow_of_nonneg _ _ a0.le, ENNReal.mul_rpow_of_nonneg _ _ b0.le,
    mul_mul_mul_comm, ← hc] at am
  have c0 : c ≠ 0 := by
    rw [hc]
    exact mul_ne_zero (by simp [ENNReal.rpow_eq_zero_iff, f1, a0.not_gt])
      (by simp [ENNReal.rpow_eq_zero_iff, g1, b0.not_gt])
  have c1 : c ≠ ∞ := by
    rw [hc]
    exact ENNReal.mul_ne_top (ENNReal.rpow_ne_top_of_nonneg a0.le (ENNReal.inv_ne_top.mpr F0))
      (ENNReal.rpow_ne_top_of_nonneg b0.le (ENNReal.inv_ne_top.mpr G0))
  exact (ENNReal.mul_le_mul_iff_left c0 c1).mp am

/-- One variable. -/
lemma line (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) {f g h : ℝ → ℝ≥0∞} (hf : Measurable f)
    (hg : Measurable g) (hh : Measurable h)
    (H : ∀ x y, f x ^ (a : ℝ) * g y ^ (b : ℝ) ≤ h (a * x + b * y)) :
    (∫⁻ x, f x) ^ (a : ℝ) * (∫⁻ x, g x) ^ (b : ℝ) ≤ ∫⁻ x, h x := by
  have a0 : (0 : ℝ) < a := ha
  have b0 : (0 : ℝ) < b := hb
  have cut : ∀ {f : ℝ → ℝ≥0∞}, Measurable f → ∫⁻ x, f x = ⨆ n : ℕ, ∫⁻ x, min (f x) n := fun {f} hf => by
    rw [← lintegral_iSup (fun n => hf.min measurable_const) fun m n hmn x =>
      min_le_min_left _ (by exact_mod_cast hmn)]
    refine lintegral_congr fun x => ?_
    have := inf_iSup_eq (f x) fun n : ℕ => (n : ℝ≥0∞)
    rw [ENNReal.iSup_natCast, inf_top_eq] at this
    exact this
  have pw : ∀ (c : ℝ) (hc : 0 < c) (u : ℕ → ℝ≥0∞), (⨆ n, u n) ^ c = ⨆ n, u n ^ c := fun c hc u =>
    (ENNReal.orderIsoRpow c hc).map_iSup u
  have bd : ∀ (f : ℝ → ℝ≥0∞) (n : ℕ), ⨆ x, min (f x) n ≠ ∞ := fun f n =>
    ne_top_of_le_ne_top (ENNReal.natCast_ne_top n) (iSup_le fun x => min_le_right _ _)
  rw [cut hf, cut hg, pw _ a0, pw _ b0, ENNReal.iSup_mul]
  refine iSup_le fun m => ?_
  rw [ENNReal.mul_iSup]
  refine iSup_le fun n => ?_
  refine line_bounded ha hb hab (hf.min measurable_const) (hg.min measurable_const) hh (bd f m) (bd g n)
    fun x y => le_trans ?_ (H x y)
  exact mul_le_mul' (ENNReal.rpow_le_rpow (min_le_left _ _) a0.le)
    (ENNReal.rpow_le_rpow (min_le_left _ _) b0.le)

/-! ## Any number of variables -/

lemma first_out {n : ℕ} {f : (Fin (n + 1) → ℝ) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ x, f x = ∫⁻ s, ∫⁻ y : Fin n → ℝ, f (Fin.cons s y) := by
  have m := (volume_preserving_piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm
  rw [← m.lintegral_comp hf]
  have me : Measurable fun z => f ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm z) :=
    hf.comp (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) 0).symm.measurable
  rw [Measure.volume_eq_prod, lintegral_prod _ me.aemeasurable]
  simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Fin.insertNth_zero]

/-- **The inequality of Prékopa and Leindler.** -/
theorem leindler (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (n : ℕ) {f g h : (Fin n → ℝ) → ℝ≥0∞}
    (hf : Measurable f) (hg : Measurable g) (hh : Measurable h)
    (H : ∀ x y, f x ^ (a : ℝ) * g y ^ (b : ℝ) ≤ h ((a : ℝ) • x + (b : ℝ) • y)) :
    (∫⁻ x, f x) ^ (a : ℝ) * (∫⁻ x, g x) ^ (b : ℝ) ≤ ∫⁻ x, h x := by
  induction n with
  | zero =>
    have e : ∀ f : (Fin 0 → ℝ) → ℝ≥0∞, ∫⁻ x, f x = f default := fun f => by
      rw [lintegral_unique]; simp [volume_pi]; exact congrArg f (Subsingleton.elim _ _)
    rw [e, e, e]
    exact (H default default).trans (le_of_eq (congrArg h (Subsingleton.elim _ _)))
  | succ n ih =>
    have mc : ∀ {f : (Fin (n + 1) → ℝ) → ℝ≥0∞}, Measurable f →
        Measurable fun p : ℝ × (Fin n → ℝ) => f (Fin.cons p.1 p.2) := fun hf =>
      hf.comp (measurable_pi_iff.mpr fun i => by
        refine Fin.cases ?_ (fun j => ?_) i
        · simpa using measurable_fst
        · simp only [Fin.cons_succ]; exact (measurable_pi_apply j).comp measurable_snd)
    rw [first_out hf, first_out hg, first_out hh]
    refine line ha hb hab (mc hf).lintegral_prod_right' (mc hg).lintegral_prod_right'
      (mc hh).lintegral_prod_right' fun s t => ?_
    refine ih ((mc hf).comp measurable_prodMk_left) ((mc hg).comp measurable_prodMk_left)
      ((mc hh).comp measurable_prodMk_left) fun x y => (H _ _).trans (le_of_eq (congrArg h ?_))
    funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp

/-- **A theorem of Prékopa.** Let `φ p x` be log-concave in the parameters `p` and the `n` numbers `x`
together: `φ p x ^ a * φ q y ^ b ≤ φ (a p + b q) (a x + b y)`. Then the log of its integral over `x` is
concave in `p`. (A box, or any convex set, in the place of all `x` is a `φ` that is 0 outside.) -/
theorem integral_logConcave {E : Type*} [AddCommGroup E] [Module ℝ E] {S : Set E} (hS : Convex ℝ S)
    {n : ℕ} {φ : E → (Fin n → ℝ) → ℝ} (nn : ∀ p x, 0 ≤ φ p x) (hφ : ∀ p ∈ S, Measurable (φ p))
    (hm : ∀ p ∈ S, Integrable (φ p))
    (hp : ∀ p ∈ S, 0 < ∫ x, φ p x)
    (H : ∀ p ∈ S, ∀ q ∈ S, ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 → ∀ x y,
      φ p x ^ a * φ q y ^ b ≤ φ (a • p + b • q) (a • x + b • y)) :
    ConcaveOn ℝ S fun p => Real.log (∫ x, φ p x) := by
  refine concaveOn_iff_forall_pos.mpr ⟨hS, fun p hp' q hq a b ha hb hab => ?_⟩
  have hr := hS hp' hq ha.le hb.le hab
  lift a to ℝ≥0 using ha.le
  lift b to ℝ≥0 using hb.le
  have ha' : 0 < a := by exact_mod_cast ha
  have hb' : 0 < b := by exact_mod_cast hb
  have hab' : a + b = 1 := by exact_mod_cast hab
  have e : ∀ p ∈ S, ∫⁻ x, ENNReal.ofReal (φ p x) = ENNReal.ofReal (∫ x, φ p x) := fun p h =>
    (ofReal_integral_eq_lintegral_ofReal (hm p h) (Eventually.of_forall (nn p))).symm
  have key := leindler ha' hb' hab' n (hφ p hp').ennreal_ofReal (hφ q hq).ennreal_ofReal
    (hφ _ hr).ennreal_ofReal fun x y => by
      rw [ENNReal.ofReal_rpow_of_nonneg (nn _ _) ha.le, ENNReal.ofReal_rpow_of_nonneg (nn _ _) hb.le,
        ← ENNReal.ofReal_mul (Real.rpow_nonneg (nn _ _) _)]
      exact ENNReal.ofReal_le_ofReal (H p hp' q hq a b ha hb hab x y)
  rw [e p hp', e q hq, e _ hr, ENNReal.ofReal_rpow_of_pos (hp p hp'), ENNReal.ofReal_rpow_of_pos (hp q hq),
    ← ENNReal.ofReal_mul (Real.rpow_nonneg (hp p hp').le _),
    ENNReal.ofReal_le_ofReal_iff (hp _ hr).le] at key
  have l1 := Real.rpow_pos_of_pos (hp p hp') a
  have l2 := Real.rpow_pos_of_pos (hp q hq) b
  have := Real.log_le_log (mul_pos l1 l2) key
  rwa [Real.log_mul l1.ne' l2.ne', Real.log_rpow (hp p hp'), Real.log_rpow (hp q hq)] at this

end Surpyval.GeneralLeindler

#print axioms Surpyval.GeneralLeindler.leindler
#print axioms Surpyval.GeneralLeindler.integral_logConcave
