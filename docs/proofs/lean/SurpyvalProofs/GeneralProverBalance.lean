import Mathlib

/-!
# Peaks and pits balance, with one parameter

`docs/proofs/general_prover.rst`, Theorem 8 for one parameter: `peaks_less_pits`. The slope `F` of a function of one parameter is above 0 at the lower end of the region and below 0 at the upper, and at each of its zeros, of which there are finitely many, it has a slope that is not 0. Then the zeros at which it falls (the peaks) are one more than those at which it
rises (the pits). With more than one parameter the theorem needs the degree of Brouwer, which Mathlib does not have.
-/

open Set Filter Topology

namespace Surpyval.GeneralProverBalance

variable {F F' : ℝ → ℝ}

/-- From a zero to the next number with the sign known, without a zero between: the slope there. -/
lemma sign_right {z b : ℝ} (hzb : z < b) (hc : ContinuousOn F (Icc z b)) (none : ∀ x ∈ Ioc z b, F x ≠ 0) (hb : F b < 0) : ∀ x ∈ Ioc z b, F x < 0 := by
  intro x hx
  by_contra hc'
  have p : 0 < F x := lt_of_le_of_ne (not_lt.mp hc') (Ne.symm (none x hx))
  obtain ⟨y, hy, e⟩ := intermediate_value_Icc' hx.2 (hc.mono (Icc_subset_Icc hx.1.le le_rfl)) ⟨hb.le, p.le⟩
  exact none y ⟨hx.1.trans_le hy.1, hy.2⟩ e

/-- With values below 0 on the right of a zero the slope there is not above 0, and with a slope below 0 there are values above 0 next to it on the left. -/
lemma falls_at {z b : ℝ} (hzb : z < b) (d : HasDerivAt F (F' z) z) (h0 : F z = 0) (ne : F' z ≠ 0) (neg : ∀ x ∈ Ioc z b, F x < 0) : F' z < 0 ∧ ∀ᶠ x in 𝓝[<] z, 0 < F x := by
  have k := hasDerivAt_iff_tendsto_slope.mp d
  have r := k.mono_left (nhdsWithin_mono z (fun x (hx : x ∈ Ioi z) => (ne_of_gt hx : x ≠ z)))
  have l := k.mono_left (nhdsWithin_mono z (fun x (hx : x ∈ Iio z) => (ne_of_lt hx : x ≠ z)))
  have le : F' z ≤ 0 := le_of_tendsto r (by
    filter_upwards [Ioc_mem_nhdsGT hzb] with x hx
    rw [slope_def_field, h0, sub_zero]; exact (div_neg_of_neg_of_pos (neg x hx) (sub_pos.mpr hx.1)).le)
  have lt := lt_of_le_of_ne le ne
  refine ⟨lt, ?_⟩
  filter_upwards [l.eventually (gt_mem_nhds lt), self_mem_nhdsWithin] with x h1 h2
  have h2 : x < z := h2
  rw [slope_def_field, h0, sub_zero] at h1
  rcases div_neg_iff.mp h1 with ⟨a, -⟩ | ⟨-, a⟩
  · exact a
  · linarith

/-- **Theorem 8, for one parameter**: the zeros of the slope at which it falls are one more than those at which it rises. -/
theorem peaks_less_pits : ∀ (n : ℕ) {a b : ℝ} (Z : Finset ℝ), Z.card ≤ n → a < b → ContinuousOn F (Icc a b) → (∀ x, x ∈ Z ↔ x ∈ Icc a b ∧ F x = 0) → (∀ z ∈ Z, HasDerivAt F (F' z) z ∧ F' z ≠ 0) → 0 < F a → F b < 0 →
    (Z.filter fun z => F' z < 0).card = (Z.filter fun z => 0 < F' z).card + 1 := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro a b Z hn hab hc hZ hd ha hb
  -- there is a zero; the last one
  have ne : Z.Nonempty := by
    obtain ⟨x, hx, e⟩ := intermediate_value_Icc' hab.le hc ⟨hb.le, ha.le⟩
    exact ⟨x, (hZ x).mpr ⟨hx, e⟩⟩
  set z := Z.max' ne with hz
  have zZ : z ∈ Z := Z.max'_mem ne
  obtain ⟨zI, z0⟩ := (hZ z).mp zZ
  have zb : z < b := lt_of_le_of_ne zI.2 fun e => by rw [← e, z0] at hb; exact lt_irrefl _ hb
  have az : a < z := lt_of_le_of_ne zI.1 fun e => by rw [e, z0] at ha; exact lt_irrefl _ ha
  have after : ∀ x ∈ Ioc z b, F x ≠ 0 := fun x hx e => absurd (Z.le_max' x ((hZ x).mpr ⟨⟨az.le.trans hx.1.le, hx.2⟩, e⟩)) (not_le.mpr hx.1)
  obtain ⟨down, left⟩ := falls_at zb (hd z zZ).1 z0 (hd z zZ).2 (sign_right zb (hc.mono (Icc_subset_Icc az.le le_rfl)) after hb)
  by_cases more : (Z.erase z).Nonempty
  · -- the one before it
    set y := (Z.erase z).max' more with hy
    have yE : y ∈ Z.erase z := (Z.erase z).max'_mem more
    have yZ := Finset.mem_of_mem_erase yE
    obtain ⟨yI, y0⟩ := (hZ y).mp yZ
    have yz : y < z := lt_of_le_of_ne (Z.le_max' y yZ) (Finset.ne_of_mem_erase yE)
    have ay : a < y := lt_of_le_of_ne yI.1 fun e => by rw [e, y0] at ha; exact lt_irrefl _ ha
    have between : ∀ x, y < x → x < z → F x ≠ 0 := fun x h1 h2 e => absurd ((Z.erase z).le_max' x (Finset.mem_erase.mpr ⟨h2.ne, (hZ x).mpr ⟨⟨ay.le.trans h1.le, h2.le.trans zb.le⟩, e⟩⟩)) (not_le.mpr h1)
    obtain ⟨c, c1, c2⟩ := (left.and (Ioo_mem_nhdsLT yz)).exists
    -- the slope of `-F` at `y`
    have cb : c ≤ b := c2.2.le.trans zb.le
    have neg := sign_right (F := fun x => -F x) c2.1 (hc.mono (Icc_subset_Icc ay.le cb)).neg (fun x hx e => between x hx.1 (hx.2.trans_lt c2.2) (neg_eq_zero.mp e)) (neg_neg_of_pos c1)
    obtain ⟨up, left'⟩ := falls_at (F := fun x => -F x) (F' := fun x => -F' x) c2.1 (hd y yZ).1.fun_neg (by simp [y0]) (neg_ne_zero.mpr (hd y yZ).2) neg
    have up : 0 < F' y := neg_neg_iff_pos.mp up
    -- a number before `y` with no zero up to `y`
    have gap : ∃ b', a < b' ∧ b' < y ∧ F b' < 0 ∧ ∀ x ∈ Z, x < y → x < b' := by
      have fin : ∀ᶠ t in 𝓝[<] y, ∀ x ∈ Z, x < y → x < t := by
        rw [Finset.eventually_all]
        intro x _
        by_cases h : x < y
        · filter_upwards [Ioo_mem_nhdsLT h] with t ht _ using ht.1
        · exact Eventually.of_forall fun t k => absurd k h
      obtain ⟨t, h1, h2, h3⟩ := (left'.and (fin.and (Ioo_mem_nhdsLT ay))).exists
      exact ⟨t, h3.1, h3.2, by linarith, h2⟩
    obtain ⟨b', ab', by', neg', last⟩ := gap
    set Z' := (Z.erase z).erase y with hZ'
    have card : Z'.card + 2 = Z.card := by
      rw [hZ', Finset.card_erase_of_mem yE, Finset.card_erase_of_mem zZ]
      have h1 := Finset.card_pos.mpr more
      rw [Finset.card_erase_of_mem zZ] at h1; omega
    have rest := ih Z'.card (by omega) (a := a) (b := b') Z' le_rfl ab' (hc.mono (Icc_subset_Icc le_rfl (by'.le.trans yI.2))) (fun x => by
      rw [hZ', Finset.mem_erase, Finset.mem_erase, hZ]
      constructor
      · rintro ⟨h1, h2, h3, h4⟩
        have xZ := (hZ x).mpr ⟨h3, h4⟩
        have h5 : x < y := lt_of_le_of_ne ((Z.erase z).le_max' x (Finset.mem_erase.mpr ⟨h2, xZ⟩)) h1
        exact ⟨⟨h3.1, (last x xZ h5).le⟩, h4⟩
      · rintro ⟨h1, h2⟩
        have h3 : x < y := h1.2.trans_lt by'
        exact ⟨h3.ne, (h3.trans yz).ne, ⟨h1.1, (h3.le.trans yI.2)⟩, h2⟩) (fun x hx => hd x (Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hx))) ha neg'
    -- the two that were taken off: one falls, one rises
    have e : Z = insert z (insert y Z') := by rw [hZ', Finset.insert_erase yE, Finset.insert_erase zZ]
    have ny : y ∉ Z' := Finset.notMem_erase y _
    have nz : z ∉ insert y Z' := by rw [hZ', Finset.insert_erase yE]; exact Finset.notMem_erase z Z
    rw [e, Finset.filter_insert, Finset.filter_insert, Finset.filter_insert, Finset.filter_insert]
    simp only [down, up, not_lt.mpr up.le, not_lt.mpr down.le, ite_true, ite_false]
    rw [Finset.card_insert_of_notMem fun h => nz (Finset.mem_insert_of_mem (Finset.mem_of_mem_filter _ h)), Finset.card_insert_of_notMem fun h => ny (Finset.mem_of_mem_filter _ h), rest]
  · have e : Z = {z} := by
      have := Finset.not_nonempty_iff_eq_empty.mp more
      rw [← Finset.insert_erase zZ, this]; rfl
    rw [e, Finset.filter_singleton, Finset.filter_singleton]
    simp [down, not_lt.mpr down.le]

end Surpyval.GeneralProverBalance

#print axioms Surpyval.GeneralProverBalance.peaks_less_pits
