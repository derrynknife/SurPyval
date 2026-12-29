import SurpyvalProofs.Separation
import SurpyvalProofs.DegradationLimits

/-!
# Directions along which the clock runs off

For stresses `s j` in finitely many dimensions, what the proofs for the Wiener and the gamma process need of the
directions `d` with `d ⬝ᵥ s j ≥ 0`: Farkas' lemma in the form in which Theorem 8 of `degradation_joint.rst` uses it
(`split_by_directions`), that a sum of exponentials with no direction in which it only falls has a least value
(`exponentials_least`), and that a sum of exponentials over stresses that span grows on every way out
(`clock_runs_off`).
-/

open Filter Topology Set Matrix

namespace Surpyval.DegradationDirections

variable {ι : Type*} {q : ℕ}

/-- `sum a j * exp (-(g ⬝ᵥ s j))` over the `j` in `G`. -/
noncomputable def expSum (G : Finset ι) (a : ι → ℝ) (s : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ :=
  ∑ j ∈ G, a j * Real.exp (-(g ⬝ᵥ s j))

lemma expSum_continuous (G : Finset ι) (a : ι → ℝ) (s : ι → Fin q → ℝ) : Continuous (expSum G a s) := by
  unfold expSum dotProduct; fun_prop

lemma expSum_nonneg {G : Finset ι} {a : ι → ℝ} (ha : ∀ j ∈ G, 0 < a j) (s : ι → Fin q → ℝ) (g : Fin q → ℝ) :
    0 ≤ expSum G a s g := Finset.sum_nonneg fun j hj => (mul_pos (ha j hj) (Real.exp_pos _)).le

lemma expSum_pos {G : Finset ι} (hG : G.Nonempty) {a : ι → ℝ} (ha : ∀ j ∈ G, 0 < a j) (s : ι → Fin q → ℝ)
    (g : Fin q → ℝ) : 0 < expSum G a s g := Finset.sum_pos (fun j hj => mul_pos (ha j hj) (Real.exp_pos _)) hG

lemma expSum_concave {G : Finset ι} {a : ι → ℝ} (ha : ∀ j ∈ G, 0 < a j) (s : ι → Fin q → ℝ) :
    ConcaveOn ℝ univ fun g => -expSum G a s g := by
  suffices h : ConvexOn ℝ univ (expSum G a s) from h.neg
  refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
  simp only [expSum, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j hj => ?_
  have h := convexOn_exp.2 (mem_univ (-(x ⬝ᵥ s j))) (mem_univ (-(y ⬝ᵥ s j))) hα hβ hαβ
  simp only [smul_eq_mul] at h
  have e : -((α • x + β • y) ⬝ᵥ s j) = α * -(x ⬝ᵥ s j) + β * -(y ⬝ᵥ s j) := by
    simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  rw [e]
  calc a j * Real.exp (α * -(x ⬝ᵥ s j) + β * -(y ⬝ᵥ s j))
      ≤ a j * (α * Real.exp (-(x ⬝ᵥ s j)) + β * Real.exp (-(y ⬝ᵥ s j))) := mul_le_mul_of_nonneg_left h (ha j hj).le
    _ = _ := by ring

/-- If every direction in which some term falls has one in which another rises, the sum has a least value. -/
theorem exponentials_least {G : Finset ι} {a : ι → ℝ} (ha : ∀ j ∈ G, 0 < a j) (s : ι → Fin q → ℝ)
    (h : ∀ d : Fin q → ℝ, (∀ j ∈ G, 0 ≤ d ⬝ᵥ s j) → ∀ j ∈ G, d ⬝ᵥ s j = 0) :
    ∃ g, ∀ g', expSum G a s g ≤ expSum G a s g' := by
  -- the directions in which nothing changes, and the rest
  let K : Submodule ℝ (Fin q → ℝ) :=
    { carrier := {d | ∀ j ∈ G, d ⬝ᵥ s j = 0}
      add_mem' := fun {x y} hx hy j hj => by rw [add_dotProduct, hx j hj, hy j hj, add_zero]
      zero_mem' := fun j _ => zero_dotProduct _
      smul_mem' := fun c x hx j hj => by rw [smul_dotProduct, hx j hj, smul_zero] }
  obtain ⟨W, hW⟩ := K.exists_isCompl
  have hc : ConcaveOn ℝ univ fun w : W => -expSum G a s (w : Fin q → ℝ) :=
    ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => (expSum_concave ha s).2 (mem_univ (x : Fin q → ℝ)) (mem_univ (y : Fin q → ℝ)) hα hβ hαβ⟩
  obtain ⟨w, -, hw⟩ := exists_highest_of_lines hc ((expSum_continuous G a s).neg.comp continuous_subtypeVal) (by
    intro d hd
    have : ∃ j ∈ G, (d : Fin q → ℝ) ⬝ᵥ s j < 0 := by
      by_contra hcon
      push Not at hcon
      have hK : (d : Fin q → ℝ) ∈ K := h d hcon
      have : (d : Fin q → ℝ) ∈ K ⊓ W := ⟨hK, d.2⟩
      rw [hW.inf_eq_bot, Submodule.mem_bot] at this
      exact hd (Subtype.ext this)
    obtain ⟨j, hj, hjd⟩ := this
    have hlim : Tendsto (fun t : ℝ => a j * Real.exp (t * -((d : Fin q → ℝ) ⬝ᵥ s j))) atTop atTop :=
      Tendsto.const_mul_atTop (ha j hj) (Real.tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const (by linarith)))
    obtain ⟨t, ht, ht0⟩ := ((hlim.eventually_gt_atTop (expSum G a s 0)).and (eventually_gt_atTop 0)).exists
    refine ⟨t, ht0, ?_⟩
    have : a j * Real.exp (t * -((d : Fin q → ℝ) ⬝ᵥ s j)) ≤ expSum G a s (t • (d : Fin q → ℝ)) := by
      have := Finset.single_le_sum (f := fun j => a j * Real.exp (-((t • (d : Fin q → ℝ)) ⬝ᵥ s j)))
        (fun i hi => (mul_pos (ha i hi) (Real.exp_pos _)).le) hj
      simpa only [expSum, smul_dotProduct, smul_eq_mul, mul_neg] using this
    simp only [Submodule.coe_smul, Submodule.coe_zero]
    linarith)
  refine ⟨w, fun g => ?_⟩
  have hg : g ∈ K ⊔ W := by rw [hW.sup_eq_top]; trivial
  obtain ⟨k, hk, v, hv, rfl⟩ := Submodule.mem_sup.mp hg
  have h1 := hw ⟨v, hv⟩ (mem_univ _)
  have h2 : expSum G a s (k + v) = expSum G a s v :=
    Finset.sum_congr rfl fun j hj => by rw [add_dotProduct, hk j hj, zero_add]
  rw [h2]
  simpa using h1

/-- Farkas' lemma as Theorem 8 needs it. One direction `d` is at least 0 on all of `F`, and the `j` of `F` at which it is
0 are just those that some mix `∑ l i • s i = 0` with weights `l i ≥ 0` has with a weight above 0; one mix has them
all. -/
theorem split_by_directions (F : Finset ι) (s : ι → Fin q → ℝ) :
    ∃ (d : Fin q → ℝ) (l : ι → ℝ), (∀ j ∈ F, 0 ≤ d ⬝ᵥ s j) ∧ (∀ j ∈ F, 0 ≤ l j) ∧ (∑ j ∈ F, l j • s j = 0) ∧
      ∀ j ∈ F, (0 < l j ↔ d ⬝ᵥ s j = 0) := by
  classical
  -- a direction that is above 0 at as many as can be
  let good : Set (Fin q → ℝ) := {d | ∀ j ∈ F, 0 ≤ d ⬝ᵥ s j}
  let count : (Fin q → ℝ) → ℕ := fun d => (F.filter fun j => 0 < d ⬝ᵥ s j).card
  have hb : ∀ d, count d ≤ F.card := fun d => Finset.card_filter_le _ _
  obtain ⟨d, hd, hmax⟩ : ∃ d ∈ good, ∀ d' ∈ good, count d' ≤ count d := by
    have hne : (count '' good).Nonempty := ⟨_, 0, fun j _ => (zero_dotProduct _).ge, rfl⟩
    have hbd : BddAbove (count '' good) := ⟨F.card, by rintro _ ⟨d, -, rfl⟩; exact hb d⟩
    obtain ⟨d, hd, he⟩ := Nat.sSup_mem hne hbd
    exact ⟨d, hd, fun d' hd' => he ▸ le_csSup hbd ⟨d', hd', rfl⟩⟩
  let G := F.filter fun j => d ⬝ᵥ s j = 0
  -- none can be made better
  have hG : ∀ d' : Fin q → ℝ, (∀ j ∈ G, 0 ≤ d' ⬝ᵥ s j) → ∀ j ∈ G, d' ⬝ᵥ s j = 0 := by
    intro d' hd' j₀ hj₀
    by_contra hne
    have hpos : 0 < d' ⬝ᵥ s j₀ := lt_of_le_of_ne (hd' j₀ hj₀) (Ne.symm hne)
    have hev : ∀ᶠ ε in 𝓝[>] (0:ℝ), ∀ j ∈ F, 0 < d ⬝ᵥ s j → 0 < (d + ε • d') ⬝ᵥ s j := by
      rw [Filter.eventually_all_finset]
      intro j _
      by_cases h0 : 0 < d ⬝ᵥ s j
      · have hc : ContinuousAt (fun ε : ℝ => (d + ε • d') ⬝ᵥ s j) 0 := by
          simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]; fun_prop
        have := hc.eventually_const_lt (show 0 < (d + (0:ℝ) • d') ⬝ᵥ s j by simpa using h0)
        filter_upwards [nhdsWithin_le_nhds this] with ε hε _ using hε
      · exact Eventually.of_forall fun ε h => absurd h h0
    obtain ⟨ε, hε, hε0⟩ := (hev.and self_mem_nhdsWithin).exists
    have hε0 : 0 < ε := hε0
    have hval : ∀ j ∈ G, (d + ε • d') ⬝ᵥ s j = ε * (d' ⬝ᵥ s j) := fun j hj => by
      rw [add_dotProduct, (Finset.mem_filter.mp hj).2, zero_add, smul_dotProduct, smul_eq_mul]
    have hin : d + ε • d' ∈ good := by
      intro j hj
      rcases eq_or_lt_of_le (hd j hj) with h0 | h0
      · have hjG : j ∈ G := Finset.mem_filter.mpr ⟨hj, h0.symm⟩
        rw [hval j hjG]; exact mul_nonneg hε0.le (hd' j hjG)
      · exact (hε j hj h0).le
    have hlt : count d < count (d + ε • d') := by
      refine Finset.card_lt_card (Finset.ssubset_iff_of_subset ?_ |>.mpr ⟨j₀, ?_, ?_⟩)
      · intro j hj
        obtain ⟨h1, h2⟩ := Finset.mem_filter.mp hj
        exact Finset.mem_filter.mpr ⟨h1, hε j h1 h2⟩
      · refine Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hj₀).1, ?_⟩
        rw [hval j₀ hj₀]; exact mul_pos hε0 hpos
      · intro h
        rw [Finset.mem_filter, (Finset.mem_filter.mp hj₀).2] at h
        exact lt_irrefl _ h.2
    exact absurd (hmax _ hin) (not_le.mpr hlt)
  obtain ⟨g, hg⟩ := exponentials_least (a := fun _ => (1:ℝ)) (fun _ _ => one_pos) s hG
  refine ⟨d, fun j => if j ∈ G then Real.exp (-(g ⬝ᵥ s j)) else 0, hd, ?_, ?_, ?_⟩
  · intro j _; dsimp only; split_ifs; exacts [(Real.exp_pos _).le, le_rfl]
  · -- the slope at the least place is 0
    have hslope : ∀ v : Fin q → ℝ, ∑ j ∈ G, Real.exp (-(g ⬝ᵥ s j)) * (v ⬝ᵥ s j) = 0 := by
      intro v
      have hder : HasDerivAt (fun x : ℝ => expSum G (fun _ => (1:ℝ)) s (g + x • v))
          (∑ j ∈ G, -(Real.exp (-(g ⬝ᵥ s j)) * (v ⬝ᵥ s j))) 0 := by
        unfold expSum
        refine HasDerivAt.fun_sum fun j _ => ?_
        have h1 : HasDerivAt (fun x : ℝ => -((g + x • v) ⬝ᵥ s j)) (-(v ⬝ᵥ s j)) 0 := by
          simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]
          simpa only [one_mul] using (((hasDerivAt_id' (0:ℝ)).mul_const (v ⬝ᵥ s j)).const_add (g ⬝ᵥ s j)).fun_neg
        have h2 := h1.exp.const_mul (1:ℝ)
        convert h2 using 1
        simp
      have hm : IsLocalMin (fun x : ℝ => expSum G (fun _ => (1:ℝ)) s (g + x • v)) 0 :=
        Eventually.of_forall fun x => by simpa using hg (g + x • v)
      have := hm.hasDerivAt_eq_zero hder
      rw [Finset.sum_neg_distrib, neg_eq_zero] at this
      exact this
    have e : ∑ j ∈ F, (if j ∈ G then Real.exp (-(g ⬝ᵥ s j)) else 0) • s j = ∑ j ∈ G, Real.exp (-(g ⬝ᵥ s j)) • s j := by
      rw [← Finset.sum_subset (Finset.filter_subset _ F) fun j _ hj => by rw [ite_eq_right hj, zero_smul]]
      exact Finset.sum_congr rfl fun j hj => by rw [ite_eq_left hj]
    rw [e]
    set u := ∑ j ∈ G, Real.exp (-(g ⬝ᵥ s j)) • s j with hu
    have h0 : u ⬝ᵥ u = 0 := by
      have e2 : u ⬝ᵥ (∑ j ∈ G, Real.exp (-(g ⬝ᵥ s j)) • s j) = 0 := by
        rw [dotProduct_sum, ← hslope u]
        exact Finset.sum_congr rfl fun j _ => by rw [dotProduct_smul, smul_eq_mul]
      exact e2
    exact dotProduct_self_eq_zero.mp h0
  · intro j hj
    dsimp only
    by_cases h0 : j ∈ G
    · rw [ite_eq_left h0]; exact ⟨fun _ => (Finset.mem_filter.mp h0).2, fun _ => Real.exp_pos _⟩
    · rw [ite_eq_right h0]
      exact ⟨fun h => absurd h (lt_irrefl _), fun h => absurd (Finset.mem_filter.mpr ⟨hj, h⟩) h0⟩

/-- Stresses with the sum 0 that no direction but 0 is 0 on: the clock `∑ t j * exp (g ⬝ᵥ s j)` grows without end on
every way out. -/
theorem clock_runs_off [Fintype ι] {t : ι → ℝ} (ht : ∀ j, 0 < t j) {s : ι → Fin q → ℝ} (h0 : ∑ j, s j = 0)
    (hs : ∀ d : Fin q → ℝ, (∀ j, d ⬝ᵥ s j = 0) → d = 0) :
    Tendsto (fun g : Fin q → ℝ => ∑ j, t j * Real.exp (g ⬝ᵥ s j)) (cocompact (Fin q → ℝ)) atTop := by
  classical
  let L : (Fin q → ℝ) →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun g j => g ⬝ᵥ s j
      map_add' := fun x y => by ext j; simp [add_dotProduct]
      map_smul' := fun c x => by ext j; simp [smul_dotProduct] }
  have hker : LinearMap.ker L = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    exact fun d hd => hs d fun j => congrFun hd j
  obtain ⟨C, hC, hL⟩ := L.exists_antilipschitzWith hker
  rw [tendsto_atTop]
  intro M
  -- where the clock is below M every entry is bounded
  choose B hB using fun j => (Real.tendsto_exp_atTop.const_mul_atTop (ht j)).eventually_gt_atTop M |>.exists_forall_of_atTop
  let b := ∑ j, |B j|
  have hbj : ∀ j, B j ≤ b := fun j => (le_abs_self _).trans (Finset.single_le_sum (f := fun j => |B j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j))
  have hb0 : 0 ≤ b := Finset.sum_nonneg fun _ _ => abs_nonneg _
  rw [Filter.Eventually, mem_cocompact]
  refine ⟨Metric.closedBall 0 (C * (Fintype.card ι * b)), isCompact_closedBall _ _, fun g hg => ?_⟩
  by_contra hlow
  simp only [mem_ofPred_eq, not_le] at hlow
  apply hg
  have h1 : ∀ j, g ⬝ᵥ s j ≤ b := by
    intro j
    by_contra hcon
    have h2 := hB j (g ⬝ᵥ s j) ((hbj j).trans (not_le.mp hcon).le)
    have h3 := Finset.single_le_sum (f := fun j => t j * Real.exp (g ⬝ᵥ s j)) (fun j _ => (mul_pos (ht j) (Real.exp_pos _)).le) (Finset.mem_univ j)
    linarith
  have h2 : ∑ j, g ⬝ᵥ s j = 0 := by rw [← dotProduct_sum, h0, dotProduct_zero]
  have h3 : ‖L g‖ ≤ Fintype.card ι * b := by
    rw [pi_norm_le_iff_of_nonneg (by positivity)]
    intro j
    change |g ⬝ᵥ s j| ≤ _
    have hcard : (1:ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.mpr ⟨j⟩
    rw [abs_le]
    constructor
    · have h4 := Finset.add_sum_erase Finset.univ (fun j => g ⬝ᵥ s j) (Finset.mem_univ j)
      have h5 : ∑ i ∈ Finset.univ.erase j, g ⬝ᵥ s i ≤ ∑ i ∈ Finset.univ.erase j, b := Finset.sum_le_sum fun i _ => h1 i
      rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, nsmul_eq_mul,
        Nat.cast_sub (Fintype.card_pos_iff.mpr ⟨j⟩), Nat.cast_one] at h5
      rw [h2] at h4
      nlinarith
    · exact (h1 j).trans (le_mul_of_one_le_left hb0 hcard)
  have h4 := hL.le_mul_dist g 0
  rw [map_zero, dist_zero_right, dist_zero_right] at h4
  rw [mem_closedBall_zero_iff]
  exact h4.trans (mul_le_mul_of_nonneg_left h3 C.2)

end Surpyval.DegradationDirections
