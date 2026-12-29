import SurpyvalProofs.Definitions

/-!
# Why the spacings do not choose the coefficients

Theorem 6 of `docs/proofs/regressions_by_moments.rst`: the product of the spacings of all units in one line
has a peak between each two neighbouring slopes at which two units change places.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsByMomentsPeaks

/-- The page's `F(w) = 1 - e^(-e^w)`: a Weibull on the log scale. -/
noncomputable def lawF (w : ℝ) : ℝ := 1 - exp (-exp w)

/-- The log of a chance, minus infinity for the chance 0. -/
noncomputable def logChance (p : ℝ) : EReal := ENNReal.log (ENNReal.ofReal p)

variable {m : ℕ}

/-- The log age of the unit `i` brought to the covariate 0 with the slope `gam`: the page's `e i`. -/
noncomputable def place (x z : Fin (m + 1) → ℝ) (gam : ℝ) (i : Fin (m + 1)) : ℝ := log (x i) - gam * z i

/-- The same in order. -/
noncomputable def inOrder (x z : Fin (m + 1) → ℝ) (gam : ℝ) : Fin (m + 1) → ℝ :=
  place x z gam ∘ Tuple.sort (place x z gam)

/-- The page's `M(gam, mu, b)`, for `m + 1` units. -/
noncomputable def lineSpacings (x z : Fin (m + 1) → ℝ) (gam mu b : ℝ) : EReal :=
  logChance (lawF (b * (inOrder x z gam 0 - mu))) +
    ∑ k : Fin m, logChance (lawF (b * (inOrder x z gam k.succ - mu)) -
      lawF (b * (inOrder x z gam k.castSucc - mu))) +
    logChance (1 - lawF (b * (inOrder x z gam (Fin.last m) - mu)))

/-- The slopes at which two units with different covariates meet. -/
noncomputable def meetings (x z : Fin (m + 1) → ℝ) : Finset ℝ :=
  (Finset.univ.filter fun q : Fin (m + 1) × Fin (m + 1) => z q.1 ≠ z q.2).image
    fun q => (log (x q.1) - log (x q.2)) / (z q.1 - z q.2)

/-- No two units agree in both the covariate and the age. -/
def AllDiffer (x z : Fin (m + 1) → ℝ) : Prop := ∀ i j, x i = x j → z i = z j → i = j

/-- The covariate explains every age. -/
def LineExplains (x z : Fin (m + 1) → ℝ) : Prop := ∃ a c : ℝ, ∀ i, log (x i) = a + c * z i

/-! ## The law -/

lemma lawF_mono {v w : ℝ} (h : v ≤ w) : lawF v ≤ lawF w := by unfold lawF; gcongr
lemma lawF_strict {v w : ℝ} (h : v < w) : lawF v < lawF w := by unfold lawF; gcongr
lemma lawF_pos (w : ℝ) : 0 < lawF w := by
  have : exp (-exp w) < 1 := exp_lt_one_iff.mpr (neg_lt_zero.mpr (exp_pos w))
  unfold lawF; linarith
lemma lawF_lt_one (w : ℝ) : lawF w < 1 := by have := exp_pos (-exp w); unfold lawF; linarith
lemma lawF_le (w : ℝ) : lawF w ≤ exp w := by
  have := add_one_le_exp (-exp w); unfold lawF; linarith
lemma one_sub_lawF_le (w : ℝ) : 1 - lawF w ≤ exp (-w) := by
  unfold lawF; rw [sub_sub_cancel]; gcongr; linarith [add_one_le_exp w]
lemma continuous_lawF : Continuous lawF := by unfold lawF; fun_prop

/-- The density is at most 1. -/
lemma lawF_gap {v w : ℝ} (h : v ≤ w) : lawF w - lawF v ≤ w - v := by
  have hd : ∀ u, HasDerivAt lawF (exp (-exp u) * exp u) u := by
    intro u
    have h1 : HasDerivAt lawF (-(exp (-exp u) * -exp u)) u :=
      ((hasDerivAt_exp u).fun_neg.exp).const_sub 1
    rwa [mul_neg, neg_neg] at h1
  have h2 : ∀ u, deriv lawF u ≤ 1 := by
    intro u
    rw [(hd u).deriv, ← exp_add]
    exact exp_le_one_iff.mpr (by linarith [add_one_le_exp u])
  have := image_sub_le_mul_sub_of_deriv_le (fun u => (hd u).differentiableAt) h2 h
  linarith

/-! ## The product -/

/-- The product of the chances for places `v` in order. -/
noncomputable def product (v : Fin (m + 1) → ℝ) (mu b : ℝ) : ℝ :=
  lawF (b * (v 0 - mu)) * (∏ k : Fin m, (lawF (b * (v k.succ - mu)) - lawF (b * (v k.castSucc - mu)))) *
    (1 - lawF (b * (v (Fin.last m) - mu)))

lemma logChance_mul {p q : ℝ} (hp : 0 ≤ p) : logChance (p * q) = logChance p + logChance q := by
  rw [logChance, ENNReal.ofReal_mul hp, ENNReal.log_mul_add]; rfl

lemma logChance_prod {κ : Type*} (s : Finset κ) (f : κ → ℝ) (hf : ∀ k ∈ s, 0 ≤ f k) :
    logChance (∏ k ∈ s, f k) = ∑ k ∈ s, logChance (f k) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [logChance]
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.sum_insert ha, logChance_mul (hf a (Finset.mem_insert_self a s)),
      ih fun k hk => hf k (Finset.mem_insert_of_mem hk)]

lemma logChance_zero : logChance 0 = ⊥ := by simp [logChance]

lemma logChance_mono {p q : ℝ} (h : p ≤ q) : logChance p ≤ logChance q :=
  ENNReal.log_monotone (ENNReal.ofReal_le_ofReal h)

section product
variable {v : Fin (m + 1) → ℝ} {mu b : ℝ}

lemma gap_nonneg (hv : Monotone v) (hb : 0 ≤ b) (k : Fin m) :
    0 ≤ lawF (b * (v k.succ - mu)) - lawF (b * (v k.castSucc - mu)) := by
  have := hv (Fin.castSucc_le_succ k)
  exact sub_nonneg.mpr (lawF_mono (by gcongr))

lemma gap_le_one (k : Fin m) :
    lawF (b * (v k.succ - mu)) - lawF (b * (v k.castSucc - mu)) ≤ 1 := by
  linarith [lawF_pos (b * (v k.castSucc - mu)), lawF_lt_one (b * (v k.succ - mu))]

lemma product_pos (hv : StrictMono v) (hb : 0 < b) : 0 < product v mu b := by
  refine mul_pos (mul_pos (lawF_pos _) (Finset.prod_pos fun k _ => ?_)) (sub_pos.mpr (lawF_lt_one _))
  have := hv (Fin.castSucc_lt_succ (i := k))
  exact sub_pos.mpr (lawF_strict (by gcongr))

lemma gaps_nonneg (hv : Monotone v) (hb : 0 ≤ b) :
    0 ≤ ∏ k : Fin m, (lawF (b * (v k.succ - mu)) - lawF (b * (v k.castSucc - mu))) :=
  Finset.prod_nonneg fun k _ => gap_nonneg hv hb k

lemma gaps_le_one (hv : Monotone v) (hb : 0 ≤ b) :
    ∏ k : Fin m, (lawF (b * (v k.succ - mu)) - lawF (b * (v k.castSucc - mu))) ≤ 1 :=
  Finset.prod_le_one₀ (fun k _ => gap_nonneg hv hb k) fun k _ => gap_le_one k

lemma product_le_first (hv : Monotone v) (hb : 0 ≤ b) : product v mu b ≤ exp (b * (v 0 - mu)) := by
  have h1 := lawF_pos (b * (v 0 - mu))
  have h2 := lawF_pos (b * (v (Fin.last m) - mu))
  have h3 := lawF_lt_one (b * (v (Fin.last m) - mu))
  have h4 := gaps_nonneg (mu := mu) hv hb
  have h5 := gaps_le_one (mu := mu) hv hb
  calc product v mu b ≤ lawF (b * (v 0 - mu)) * 1 * 1 := by
        unfold product; gcongr <;> linarith
    _ ≤ _ := by rw [mul_one, mul_one]; exact lawF_le _

lemma product_le_last (hv : Monotone v) (hb : 0 ≤ b) :
    product v mu b ≤ exp (-(b * (v (Fin.last m) - mu))) := by
  have h1 := lawF_pos (b * (v 0 - mu))
  have h2 := lawF_lt_one (b * (v 0 - mu))
  have h3 := lawF_lt_one (b * (v (Fin.last m) - mu))
  have h4 := gaps_nonneg (mu := mu) hv hb
  have h5 := gaps_le_one (mu := mu) hv hb
  calc product v mu b ≤ 1 * 1 * (1 - lawF (b * (v (Fin.last m) - mu))) := by
        unfold product
        have h6 : 0 ≤ 1 - lawF (b * (v (Fin.last m) - mu)) := by linarith
        gcongr
    _ ≤ _ := by rw [mul_one, one_mul]; exact one_sub_lawF_le _

/-- The first and the last chance together are at most `e^(-b S)`. -/
lemma product_le_width (hv : Monotone v) (hb : 0 ≤ b) :
    product v mu b ≤ exp (-(b * (v (Fin.last m) - v 0))) := by
  have h1 := lawF_pos (b * (v 0 - mu))
  have h3 := lawF_lt_one (b * (v (Fin.last m) - mu))
  have h4 := gaps_nonneg (mu := mu) hv hb
  have h5 := gaps_le_one (mu := mu) hv hb
  calc product v mu b ≤ exp (b * (v 0 - mu)) * 1 * exp (-(b * (v (Fin.last m) - mu))) := by
        unfold product
        have h6 := lawF_le (b * (v 0 - mu))
        have h7 := one_sub_lawF_le (b * (v (Fin.last m) - mu))
        have h8 : 0 ≤ 1 - lawF (b * (v (Fin.last m) - mu)) := by linarith
        gcongr
    _ = _ := by rw [mul_one, ← exp_add]; ring_nf

/-- The chance between two neighbours is at most `b` times the gap. -/
lemma product_le_gap (hv : Monotone v) (hb : 0 ≤ b) (hm : 0 < m) :
    product v mu b ≤ b * (v (Fin.last m) - v 0) := by
  have h1 := lawF_pos (b * (v 0 - mu))
  have h1' := lawF_lt_one (b * (v 0 - mu))
  have h2 := lawF_pos (b * (v (Fin.last m) - mu))
  have h3 := lawF_lt_one (b * (v (Fin.last m) - mu))
  have h4 := gaps_nonneg (mu := mu) hv hb
  let k0 : Fin m := ⟨0, hm⟩
  have h5 : ∏ k : Fin m, (lawF (b * (v k.succ - mu)) - lawF (b * (v k.castSucc - mu))) ≤
      lawF (b * (v k0.succ - mu)) - lawF (b * (v k0.castSucc - mu)) := by
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ k0)]
    refine mul_le_of_le_one_right (gap_nonneg hv hb k0) ?_
    exact Finset.prod_le_one₀ (fun k _ => gap_nonneg hv hb k) fun k _ => gap_le_one k
  have h6 : b * (v k0.castSucc - mu) ≤ b * (v k0.succ - mu) := by
    have := hv (Fin.castSucc_le_succ k0); gcongr
  have h7 := lawF_gap h6
  have h8 : v k0.succ - v k0.castSucc ≤ v (Fin.last m) - v 0 := by
    linarith [hv (Fin.le_last k0.succ), hv (Fin.zero_le k0.castSucc)]
  calc product v mu b ≤ 1 * (∏ k : Fin m, (lawF (b * (v k.succ - mu)) -
          lawF (b * (v k.castSucc - mu)))) * 1 := by unfold product; gcongr; linarith
    _ ≤ b * (v k0.succ - v k0.castSucc) := by rw [one_mul, mul_one]; linarith
    _ ≤ _ := by gcongr

/-- If two places are the same, two neighbours are, and the product is 0. -/
lemma neighbours_same (hv : Monotone v) {i j : Fin (m + 1)} (hij : i < j) (h : v i = v j) :
    ∃ k : Fin m, v k.succ = v k.castSucc := by
  have hi : i.val < m := by have := j.isLt; have : i.val < j.val := hij; omega
  refine ⟨⟨i.val, hi⟩, le_antisymm ?_ (hv (Fin.castSucc_le_succ _))⟩
  have h1 : (⟨i.val, hi⟩ : Fin m).succ ≤ j := by
    rw [Fin.le_def]; have : i.val < j.val := hij; simpa using this
  calc v (⟨i.val, hi⟩ : Fin m).succ ≤ v j := hv h1
    _ = v (⟨i.val, hi⟩ : Fin m).castSucc := by rw [← h]; rfl

lemma product_zero (hv : Monotone v) {i j : Fin (m + 1)} (hij : i ≠ j) (h : v i = v j) :
    product v mu b = 0 := by
  obtain ⟨k, hk⟩ : ∃ k : Fin m, v k.succ = v k.castSucc := by
    rcases lt_or_gt_of_ne hij with h1 | h1
    · exact neighbours_same hv h1 h
    · exact neighbours_same hv h1 h.symm
  rw [product, Finset.prod_eq_zero (Finset.mem_univ k) (by rw [hk, sub_self])]; ring

end product

/-! ## The measure is the log of the product -/

lemma inOrder_mono (x z : Fin (m + 1) → ℝ) (gam : ℝ) : Monotone (inOrder x z gam) :=
  Tuple.monotone_sort _

lemma lineSpacings_eq (x z : Fin (m + 1) → ℝ) (gam mu : ℝ) {b : ℝ} (hb : 0 ≤ b) :
    lineSpacings x z gam mu b = logChance (product (inOrder x z gam) mu b) := by
  have hv := inOrder_mono x z gam
  rw [product, logChance_mul (mul_nonneg (lawF_pos _).le (gaps_nonneg hv hb)),
    logChance_mul (lawF_pos _).le, logChance_prod _ _ fun k _ => gap_nonneg hv hb k]
  rfl

section stretch
variable {x z : Fin (m + 1) → ℝ}

lemma meet_iff {i j : Fin (m + 1)} (hz : z i ≠ z j) (gam : ℝ) :
    place x z gam i = place x z gam j ↔ gam = (log (x i) - log (x j)) / (z i - z j) := by
  rw [eq_div_iff (sub_ne_zero.mpr hz), place, place]
  constructor <;> intro h <;> linarith

lemma places_differ (hx : ∀ i, 0 < x i) (hd : AllDiffer x z) {gam : ℝ} (hg : gam ∉ meetings x z)
    {i j : Fin (m + 1)} (hij : i ≠ j) : place x z gam i ≠ place x z gam j := by
  intro h
  by_cases hz : z i = z j
  · refine hij (hd i j (log_injOn_pos (hx i) (hx j) ?_) hz)
    simp only [place, hz] at h; linarith
  · exact hg (Finset.mem_image.mpr ⟨(i, j), by simpa using hz, ((meet_iff hz gam).mp h).symm⟩)

/-- **Theorem 6** of regressions_by_moments.rst: at a slope at which two units meet the measure is minus
infinity for every `mu` and `b`. -/
theorem moments_line_bottom {gam : ℝ} (hg : gam ∈ meetings x z) (mu b : ℝ) :
    lineSpacings x z gam mu b = ⊥ := by
  obtain ⟨⟨i, j⟩, hq, hgam⟩ := Finset.mem_image.mp hg
  have hz : z i ≠ z j := by simpa using hq
  have h1 := (meet_iff (x := x) hz gam).mpr hgam.symm
  set s := Tuple.sort (place x z gam) with hs
  have hv := inOrder_mono x z gam
  have h2 : inOrder x z gam (s.symm i) = inOrder x z gam (s.symm j) := by simp [inOrder, ← hs, h1]
  have h3 : s.symm i ≠ s.symm j := fun h => hz (by rw [s.symm.injective h])
  obtain ⟨k, hk⟩ : ∃ k : Fin m, inOrder x z gam k.succ = inOrder x z gam k.castSucc := by
    rcases lt_or_gt_of_ne h3 with h | h
    · exact neighbours_same hv h h2
    · exact neighbours_same hv h h2.symm
  rw [lineSpacings, ← Finset.add_sum_erase _ _ (Finset.mem_univ k), hk, sub_self, logChance_zero]
  simp

/-- The places in the order that they have at `gam0`. -/
noncomputable def held (x z : Fin (m + 1) → ℝ) (gam0 gam : ℝ) : Fin (m + 1) → ℝ :=
  place x z gam ∘ Tuple.sort (place x z gam0)

lemma continuous_held (x z : Fin (m + 1) → ℝ) (gam0 : ℝ) (k : Fin (m + 1)) :
    Continuous fun gam => held x z gam0 gam k := by
  unfold held place; simp only [Function.comp_apply]; fun_prop

/-- On a stretch without a meeting the order stays as it is. -/
lemma held_strict (hx : ∀ i, 0 < x i) (hd : AllDiffer x z) {g1 g2 gam0 : ℝ}
    (hno : ∀ g ∈ meetings x z, ¬(g1 < g ∧ g < g2)) (h0 : gam0 ∈ Ioo g1 g2) {gam : ℝ}
    (hg : gam ∈ Ioo g1 g2) : StrictMono (held x z gam0 gam) := by
  intro k l hkl
  set s := Tuple.sort (place x z gam0) with hs
  have hne : s l ≠ s k := fun h => hkl.ne' (s.injective h)
  have hzero : ∀ g ∈ Ioo g1 g2, held x z gam0 g l - held x z gam0 g k ≠ 0 := fun g hg' =>
    sub_ne_zero.mpr (places_differ hx hd (fun h => hno g h hg') hne)
  have hpos : 0 < held x z gam0 gam0 l - held x z gam0 gam0 k :=
    lt_of_le_of_ne (sub_nonneg.mpr (Tuple.monotone_sort (place x z gam0) hkl.le)) (hzero _ h0).symm
  by_contra hcon
  have hneg : held x z gam0 gam l - held x z gam0 gam k ≤ 0 := by linarith [not_lt.mp hcon]
  have hc : Continuous fun g => held x z gam0 g l - held x z gam0 g k :=
    (continuous_held x z gam0 l).sub (continuous_held x z gam0 k)
  obtain ⟨g, hg', hg0⟩ := (convex_Ioo g1 g2).isPreconnected.intermediate_value hg h0 hc.continuousOn
    ⟨hneg, hpos.le⟩
  exact hzero g hg' hg0

lemma held_mono (hx : ∀ i, 0 < x i) (hd : AllDiffer x z) {g1 g2 gam0 : ℝ}
    (hno : ∀ g ∈ meetings x z, ¬(g1 < g ∧ g < g2)) (h0 : gam0 ∈ Ioo g1 g2) {gam : ℝ}
    (hg : gam ∈ Icc g1 g2) : Monotone (held x z gam0 gam) := by
  intro k l hkl
  have h12 : g1 ≠ g2 := (h0.1.trans h0.2).ne
  rw [← closure_Ioo h12] at hg
  exact le_on_closure (fun g hg' => (held_strict hx hd hno h0 hg').monotone hkl)
    (continuous_held x z gam0 k).continuousOn (continuous_held x z gam0 l).continuousOn hg

lemma inOrder_eq_held (hx : ∀ i, 0 < x i) (hd : AllDiffer x z) {g1 g2 gam0 : ℝ}
    (hno : ∀ g ∈ meetings x z, ¬(g1 < g ∧ g < g2)) (h0 : gam0 ∈ Ioo g1 g2) {gam : ℝ}
    (hg : gam ∈ Ioo g1 g2) : inOrder x z gam = held x z gam0 gam :=
  (Tuple.comp_sort_eq_comp_iff_monotone.mpr (held_strict hx hd hno h0 hg).monotone).symm

lemma held_meets {gam0 g : ℝ} (hg : g ∈ meetings x z) (mu b : ℝ) (hv : Monotone (held x z gam0 g)) :
    product (held x z gam0 g) mu b = 0 := by
  obtain ⟨⟨i, j⟩, hq, hgam⟩ := Finset.mem_image.mp hg
  have hz : z i ≠ z j := by simpa using hq
  have h1 := (meet_iff (x := x) hz g).mpr hgam.symm
  set s := Tuple.sort (place x z gam0) with hs
  refine product_zero hv (i := s.symm i) (j := s.symm j)
    (fun h => hz (by rw [s.symm.injective h])) ?_
  simp [held, ← hs, h1]

/-- The width of the places is above 0 on the closed stretch. -/
lemma width_pos (hexp : ¬LineExplains x z) {gam0 g : ℝ} (hv : Monotone (held x z gam0 g)) :
    0 < held x z gam0 g (Fin.last m) - held x z gam0 g 0 := by
  refine lt_of_le_of_ne (sub_nonneg.mpr (hv (Fin.zero_le _))) fun h => hexp ?_
  refine ⟨held x z gam0 g 0, g, fun i => ?_⟩
  set s := Tuple.sort (place x z gam0) with hs
  have h1 : held x z gam0 g (s.symm i) = place x z g i := by simp [held, ← hs]
  have h2 := hv (Fin.zero_le (s.symm i))
  have h3 := hv (Fin.le_last (s.symm i))
  have h4 : place x z g i = held x z gam0 g 0 := by rw [h1] at h2 h3; linarith
  rw [← h4, place]; ring

lemma continuous_product (x z : Fin (m + 1) → ℝ) (gam0 : ℝ) :
    Continuous fun q : ℝ × ℝ × ℝ => product (held x z gam0 q.1) q.2.1 q.2.2 := by
  have h1 : ∀ k, Continuous fun q : ℝ × ℝ × ℝ => lawF (q.2.2 * (held x z gam0 q.1 k - q.2.1)) :=
    fun k => continuous_lawF.comp (continuous_snd.snd.mul
      (((continuous_held x z gam0 k).comp continuous_fst).sub continuous_snd.fst))
  unfold product
  exact ((h1 0).mul (continuous_finsetProd _ fun k _ => (h1 k.succ).sub (h1 k.castSucc))).mul
    (continuous_const.sub (h1 _))

/-- **Theorem 6** of regressions_by_moments.rst: between two neighbouring slopes at which units meet the
measure has a peak, a place that is not lower than any other of that stretch. -/
theorem moments_line_peak (hx : ∀ i, 0 < x i) (hd : AllDiffer x z) (hexp : ¬LineExplains x z)
    {g1 g2 : ℝ} (h1 : g1 ∈ meetings x z) (h2 : g2 ∈ meetings x z) (h12 : g1 < g2)
    (hno : ∀ g ∈ meetings x z, ¬(g1 < g ∧ g < g2)) :
    ∃ gam mu b : ℝ, gam ∈ Ioo g1 g2 ∧ 0 < b ∧ ⊥ < lineSpacings x z gam mu b ∧
      ∀ gam' ∈ Ioo g1 g2, ∀ mu' b' : ℝ, 0 < b' →
        lineSpacings x z gam' mu' b' ≤ lineSpacings x z gam mu b := by
  have hm : 0 < m := by
    obtain ⟨⟨i, j⟩, hq, -⟩ := Finset.mem_image.mp h1
    have hz : z i ≠ z j := by simpa using hq
    rcases Nat.eq_zero_or_pos m with rfl | h
    · exact absurd (by rw [Fin.eq_zero i, Fin.eq_zero j]) hz
    · exact h
  set gam0 := (g1 + g2) / 2 with hgam0
  have h0 : gam0 ∈ Ioo g1 g2 := ⟨by linarith, by linarith⟩
  have hmono := fun g (hg : g ∈ Icc g1 g2) => held_mono hx hd hno h0 hg
  let f : ℝ × ℝ × ℝ → ℝ := fun q => product (held x z gam0 q.1) q.2.1 q.2.2
  have hf : Continuous f := continuous_product x z gam0
  have hne : (Icc g1 g2).Nonempty := ⟨g1, left_mem_Icc.mpr h12.le⟩
  have hSc : Continuous fun g => held x z gam0 g (Fin.last m) - held x z gam0 g 0 :=
    (continuous_held x z gam0 _).sub (continuous_held x z gam0 _)
  obtain ⟨ga, hga, hmin⟩ := isCompact_Icc.exists_isMinOn hne hSc.continuousOn
  obtain ⟨gb, hgb, hmax⟩ := isCompact_Icc.exists_isMaxOn hne hSc.continuousOn
  obtain ⟨gc, hgc, hlow⟩ := isCompact_Icc.exists_isMinOn hne (continuous_held x z gam0 _).continuousOn
    (f := fun g => held x z gam0 g (Fin.last m))
  obtain ⟨gd, hgd, hhigh⟩ := isCompact_Icc.exists_isMaxOn hne (continuous_held x z gam0 _).continuousOn
    (f := fun g => held x z gam0 g 0)
  set S0 := held x z gam0 ga (Fin.last m) - held x z gam0 ga 0
  set S1 := held x z gam0 gb (Fin.last m) - held x z gam0 gb 0
  set lo := held x z gam0 gc (Fin.last m)
  set hi := held x z gam0 gd 0
  have hS0 : 0 < S0 := width_pos hexp (hmono ga hga)
  have hS1 : 0 < S1 := width_pos hexp (hmono gb hgb)
  -- a value that the product has
  set c := f (gam0, 0, 1) with hc
  have hcpos : 0 < c := product_pos (held_strict hx hd hno h0 h0) one_pos
  -- outside a box it is below that value
  set b0 := c / (2 * S1) with hb0
  have hb0pos : 0 < b0 := by positivity
  set b1 := -log c / S0 with hb1
  set lft := lo + log c / b0 with hlft
  set rgt := hi - log c / b0 with hrgt
  have hbox : ∀ g ∈ Icc g1 g2, ∀ mu b : ℝ, 0 < b → c ≤ f (g, mu, b) →
      (g, mu, b) ∈ Icc g1 g2 ×ˢ Icc lft (max lft rgt) ×ˢ Icc b0 (max b0 b1) := by
    intro g hg mu b hb hcon
    have hv := hmono g hg
    refine ⟨hg, ?_⟩
    have hbb : b0 ≤ b := by
      have h3 : f (g, mu, b) ≤ b * S1 := (product_le_gap hv hb.le hm).trans (by
        have := hmax hg; simp only [mem_ofPred_eq] at this; gcongr)
      rw [hb0, div_le_iff₀ (by positivity)]; nlinarith
    have hlt : ∀ t : ℝ, f (g, mu, b) ≤ exp t → log c ≤ t := fun t ht =>
      (log_le_iff_le_exp hcpos).mpr (hcon.trans ht)
    have hbb1 : b ≤ b1 := by
      have h3 := hlt _ (product_le_width hv hb.le)
      have h4 : S0 ≤ held x z gam0 g (Fin.last m) - held x z gam0 g 0 := hmin hg
      rw [hb1, le_div_iff₀ hS0]; nlinarith
    have hc1 : log c ≤ 0 := by
      have h3 := hlt _ (product_le_width hv hb.le)
      have h4 := mul_pos hb (hS0.trans_le (hmin hg))
      linarith
    have hdiv : ∀ t : ℝ, log c ≤ b * t → log c / b0 ≤ t := by
      intro t ht
      rcases le_or_gt 0 t with h3 | h3
      · exact (div_nonpos_of_nonpos_of_nonneg hc1 hb0pos.le).trans h3
      · rw [div_le_iff₀ hb0pos]; nlinarith
    have hmu1 : lft ≤ mu := by
      have h3 := hlt _ (product_le_last hv hb.le)
      have h4 := hdiv (mu - held x z gam0 g (Fin.last m)) (by linarith)
      have h5 : lo ≤ held x z gam0 g (Fin.last m) := hlow hg
      linarith
    have hmu2 : mu ≤ rgt := by
      have h3 := hlt _ (product_le_first hv hb.le)
      have h4 := hdiv _ h3
      have h5 : held x z gam0 g 0 ≤ hi := hhigh hg
      linarith
    exact ⟨⟨hmu1, hmu2.trans (le_max_right _ _)⟩, ⟨hbb, hbb1.trans (le_max_right _ _)⟩⟩
  have hout : ∀ g ∈ Icc g1 g2, ∀ mu b : ℝ, 0 < b →
      ¬((g, mu, b) ∈ Icc g1 g2 ×ˢ Icc lft (max lft rgt) ×ˢ Icc b0 (max b0 b1)) →
      f (g, mu, b) ≤ c := by
    intro g hg mu b hb hnot
    exact (not_le.mp fun h => hnot (hbox g hg mu b hb h)).le
  have hK : IsCompact (Icc g1 g2 ×ˢ Icc lft (max lft rgt) ×ˢ Icc b0 (max b0 b1)) :=
    isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)
  have hKne : (Icc g1 g2 ×ˢ Icc lft (max lft rgt) ×ˢ Icc b0 (max b0 b1)).Nonempty :=
    ⟨(g1, lft, b0), left_mem_Icc.mpr h12.le, left_mem_Icc.mpr (le_max_left _ _),
      left_mem_Icc.mpr (le_max_left _ _)⟩
  obtain ⟨⟨gam, mu, b⟩, hq, hqmax⟩ := hK.exists_isMaxOn hKne hf.continuousOn
  have hbpos : 0 < b := hb0pos.trans_le hq.2.2.1
  have hge : c ≤ f (gam, mu, b) :=
    hqmax (hbox gam0 (Ioo_subset_Icc_self h0) 0 1 one_pos le_rfl)
  have hall : ∀ g ∈ Icc g1 g2, ∀ mu' b' : ℝ, 0 < b' → f (g, mu', b') ≤ f (gam, mu, b) := by
    intro g hg mu' b' hb'
    by_cases hin : ((g, mu', b') : ℝ × ℝ × ℝ) ∈ Icc g1 g2 ×ˢ Icc lft (max lft rgt) ×ˢ Icc b0 (max b0 b1)
    · exact hqmax hin
    · exact (hout g hg mu' b' hb' hin).trans hge
  have hin : gam ∈ Ioo g1 g2 := by
    have h3 : f (gam, mu, b) ≠ 0 := (hcpos.trans_le hge).ne'
    refine ⟨lt_of_le_of_ne hq.1.1 fun h => h3 ?_, lt_of_le_of_ne hq.1.2 fun h => h3 ?_⟩
    · subst h; exact held_meets h1 mu b (hmono _ hq.1)
    · subst h; exact held_meets h2 mu b (hmono _ hq.1)
  refine ⟨gam, mu, b, hin, hbpos, ?_, ?_⟩
  · rw [lineSpacings_eq x z gam mu hbpos.le, inOrder_eq_held hx hd hno h0 hin, logChance,
      ENNReal.log_ofReal_of_pos (hcpos.trans_le hge)]
    exact EReal.bot_lt_coe _
  · intro gam' hgam' mu' b' hb'
    rw [lineSpacings_eq x z gam mu hbpos.le, inOrder_eq_held hx hd hno h0 hin,
      lineSpacings_eq x z gam' mu' hb'.le, inOrder_eq_held hx hd hno h0 hgam']
    exact logChance_mono (hall gam' (Ioo_subset_Icc_self hgam') mu' b' hb')

/-- `(gam, mu, b)` is a peak of the measure: `b > 0`, the measure is not minus infinity there, and near it no
place is higher. -/
def IsLinePeak (x z : Fin (m + 1) → ℝ) (q : ℝ × ℝ × ℝ) : Prop :=
  0 < q.2.2 ∧ ⊥ < lineSpacings x z q.1 q.2.1 q.2.2 ∧
    ∀ᶠ q' : ℝ × ℝ × ℝ in 𝓝 q, lineSpacings x z q'.1 q'.2.1 q'.2.2 ≤ lineSpacings x z q.1 q.2.1 q.2.2

/-- **Theorem 6** of regressions_by_moments.rst: with `k` different slopes at which units meet there are at
least `k - 1` peaks. -/
theorem moments_line_many (hx : ∀ i, 0 < x i) (hd : AllDiffer x z) (hexp : ¬LineExplains x z) :
    ∃ peaks : Finset (ℝ × ℝ × ℝ), (meetings x z).card - 1 ≤ peaks.card ∧
      ∀ q ∈ peaks, IsLinePeak x z q := by
  classical
  rcases (meetings x z).eq_empty_or_nonempty with hemp | hne
  · exact ⟨∅, by simp [hemp], by simp⟩
  set M := meetings x z with hM
  -- the slope that comes next
  have hnext : ∀ g ∈ M.erase (M.max' hne), ∃ h ∈ M, g < h ∧ ∀ k ∈ M, ¬(g < k ∧ k < h) := by
    intro g hg
    obtain ⟨hg1, hg2⟩ := Finset.mem_erase.mp hg
    have hlt : g < M.max' hne := lt_of_le_of_ne (M.le_max' g hg2) hg1
    have hF : (M.filter fun k => g < k).Nonempty :=
      ⟨_, Finset.mem_filter.mpr ⟨M.max'_mem hne, hlt⟩⟩
    obtain ⟨h1, h2⟩ := Finset.mem_filter.mp (Finset.min'_mem _ hF)
    refine ⟨_, h1, h2, fun k hk hk' => ?_⟩
    exact absurd hk'.2 (not_lt.mpr (Finset.min'_le _ _ (Finset.mem_filter.mpr ⟨hk, hk'.1⟩)))
  have hpeak : ∀ g ∈ M.erase (M.max' hne), ∃ q : ℝ × ℝ × ℝ, IsLinePeak x z q ∧ g < q.1 ∧
      ∀ k ∈ M, g < k → q.1 < k := by
    intro g hg
    obtain ⟨h, hh, hgh, hno⟩ := hnext g hg
    obtain ⟨gam, mu, b, hin, hb, hbot, hall⟩ :=
      moments_line_peak hx hd hexp (Finset.mem_of_mem_erase hg) hh hgh hno
    refine ⟨(gam, mu, b), ⟨hb, hbot, ?_⟩, hin.1, fun k hk hgk => ?_⟩
    · have h1 : ∀ᶠ q' : ℝ × ℝ × ℝ in 𝓝 (gam, mu, b), q'.1 ∈ Ioo g h :=
        continuousAt_fst.eventually (Ioo_mem_nhds hin.1 hin.2)
      have h2 : ∀ᶠ q' : ℝ × ℝ × ℝ in 𝓝 (gam, mu, b), 0 < q'.2.2 :=
        (continuous_snd.snd.continuousAt).eventually (lt_mem_nhds hb)
      filter_upwards [h1, h2] with q' h1 h2 using hall _ h1 _ _ h2
    · exact hin.2.trans_le (not_lt.mp fun hkh => hno k hk ⟨hgk, hkh⟩)
  choose! f hf using hpeak
  refine ⟨(M.erase (M.max' hne)).image f, ?_, ?_⟩
  · rw [Finset.card_image_of_injOn, Finset.card_erase_of_mem (M.max'_mem hne)]
    intro g hg h hh hfgh
    have hg := hf g hg
    have hgM := Finset.mem_of_mem_erase (Finset.mem_coe.mp ‹g ∈ _›)
    have hhM := Finset.mem_of_mem_erase (Finset.mem_coe.mp hh)
    have hh := hf h hh
    rcases lt_trichotomy g h with h1 | h1 | h1
    · have h2 := hg.2.2 h hhM h1
      rw [hfgh] at h2; exact absurd h2 (not_lt.mpr hh.2.1.le)
    · exact h1
    · have h2 := hh.2.2 g hgM h1
      rw [← hfgh] at h2; exact absurd h2 (not_lt.mpr hg.2.1.le)
  · intro q hq
    obtain ⟨g, hg, rfl⟩ := Finset.mem_image.mp hq
    exact (hf g hg).1

end stretch

end Surpyval.RegressionsByMomentsPeaks

#print axioms Surpyval.RegressionsByMomentsPeaks.moments_line_bottom
#print axioms Surpyval.RegressionsByMomentsPeaks.moments_line_peak
#print axioms Surpyval.RegressionsByMomentsPeaks.moments_line_many
