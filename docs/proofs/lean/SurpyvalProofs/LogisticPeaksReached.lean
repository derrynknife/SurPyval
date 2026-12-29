import SurpyvalProofs.LogisticPeaksCurves

/-!
# The number of best scales is reached

Theorem 2 of `docs/proofs/logistic_peaks.rst`: for every `K` there are `K` rows of failures at known ages with late entry for which the numbers of Theorem 1 change sign `2 K - 1` times and `K` values of `a` are best at `b = 1`.

The rows are those of the page with `n_i = 1, 2, 4, …`: `2 ^ i` failures at `(2 i + 3) G`, seen from `(2 i + 2) G`, `i = 0, …, K - 1`, for a long `G`.
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksReached

open LogisticPeaksRows LogisticPeaksOneShape LogisticPeaksCurves

/-- `2 ^ i` failures at `(2 i + 3) G`, seen from `(2 i + 2) G`. -/
noncomputable def lateRow (G : ℝ) (i : ℕ) : AgeRow where
  seen := .failedAt ((2 * i + 3) * G)
  l := ((2 * i + 2) * G : ℝ)
  r := ⊤
  n := 2 ^ i

variable {K : ℕ} {G : ℝ}

lemma late_legal (hG : 0 < G) (i : ℕ) : (lateRow G i).Legal := by
  refine ⟨pow_pos two_pos i, ?_, le_top, trivial, fun h => absurd trivial h⟩
  change (((2 * i + 2) * G : ℝ) : WithBot ℝ) ≤ (((2 * i + 3) * G : ℝ) : WithBot ℝ)
  exact WithBot.coe_le_coe.mpr (by nlinarith)

lemma late_V : (wholeOf fun i : Fin K => lateRow G i).V = 0 := by
  have h := sum_v (fun i : Fin K => lateRow G i) fun _ => 1
  simp only [mul_one] at h
  refine h.trans (Finset.sum_eq_zero fun i _ => ?_)
  change (2 : ℝ) ^ (i : ℕ) * ((1 : ℝ) - 1) = 0
  ring

/-- The slope of the log-likelihood at `b = 1`. -/
lemma late_slope (a : ℝ) : slopeA (wholeOf fun i : Fin K => lateRow G i) 1 a = ∑ i : Fin K, 2 ^ (i : ℕ) * (sig (a - (2 * i + 2) * G) - 2 * sig (a - (2 * i + 3) * G)) := by
  rw [slope_sig, late_V, zero_sub]
  have := sum_c (fun i : Fin K => lateRow G i) fun y => sig (a - 1 * y)
  simp only [wholeOf]
  rw [this, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [one_mul]
  change -((2 : ℝ) ^ (i : ℕ) * (sig (a - (2 * i + 3) * G) + sig (a - (2 * i + 3) * G) - sig (a - (2 * i + 2) * G) - 0)) = _
  ring

lemma sig_mono : StrictMono sig := strictMono_of_deriv_pos fun x => by rw [(hasDeriv_sig x).deriv]; exact bell_pos x

lemma sig_neg (t : ℝ) : sig (-t) = 1 - sig t := by
  unfold sig; rw [neg_neg, exp_neg]; have := exp_pos t; field_simp; ring

lemma pow_sum (i : ℕ) : ∑ j ∈ Finset.range i, (2 : ℝ) ^ j = 2 ^ i - 1 := by
  induction i with
  | zero => simp
  | succ i ih => rw [Finset.sum_range_succ, ih]; ring

/-- The sum over the rows before `i`. -/
lemma sum_before (i : Fin K) : ∑ j : Fin K, (if (j : ℕ) < i then (2 : ℝ) ^ (j : ℕ) else 0) = 2 ^ (i : ℕ) - 1 := by
  rw [Fin.sum_univ_eq_sum_range (fun j => if j < (i : ℕ) then (2 : ℝ) ^ j else 0) K, ← pow_sum, ← Finset.sum_filter]
  congr 1
  ext j; simp only [Finset.mem_filter, Finset.mem_range]; have := i.2; omega

lemma sum_all : ∑ j : Fin K, (2 : ℝ) ^ (j : ℕ) = 2 ^ K - 1 := by rw [Fin.sum_univ_eq_sum_range (fun j => (2 : ℝ) ^ j) K, pow_sum]

/-- Half a `G` after its entry the slope is above 0, for each of the rows. -/
lemma late_up (hG : 0 < G) (h : 3 * sig (-(G / 2)) * 2 ^ K < 1) (i : Fin K) : 0 < slopeA (wholeOf fun i : Fin K => lateRow G i) 1 ((2 * i + 5 / 2) * G) := by
  rw [late_slope]
  set δ := sig (-(G / 2)) with hδ
  have hδ0 : 0 < δ := (sig_mem _).1
  have hhi : ∀ t, G / 2 ≤ t → 1 - δ ≤ sig t := fun t ht => by
    rw [hδ, sig_neg]; linarith [sig_mono.monotone ht]
  have hlo : ∀ t, t ≤ -(G / 2) → sig t ≤ δ := fun t ht => sig_mono.monotone ht
  have key : ∑ j : Fin K, (2 ^ (j : ℕ) * (-(3 * δ)) + (if j = i then (2 : ℝ) ^ (i : ℕ) else 0) - (if (j : ℕ) < i then (2 : ℝ) ^ (j : ℕ) else 0)) ≤
      ∑ j : Fin K, 2 ^ (j : ℕ) * (sig ((2 * i + 5 / 2) * G - (2 * j + 2) * G) - 2 * sig ((2 * i + 5 / 2) * G - (2 * j + 3) * G)) := by
    refine Finset.sum_le_sum fun j _ => ?_
    have h2 : (0 : ℝ) < 2 ^ (j : ℕ) := pow_pos two_pos _
    rcases lt_trichotomy (j : ℕ) i with hlt | heq | hgt
    · have hij : ((j : ℕ) : ℝ) + 1 ≤ (i : ℕ) := by exact_mod_cast hlt
      have hne : j ≠ i := fun e => by rw [e] at hlt; exact lt_irrefl _ hlt
      simp only [hne, hlt, ite_true, ite_false]
      have a1 := hhi ((2 * i + 5 / 2) * G - (2 * j + 2) * G) (by nlinarith)
      have a2 := (sig_mem ((2 * i + 5 / 2) * G - (2 * j + 3) * G)).2
      nlinarith
    · have e : j = i := Fin.ext heq
      subst e
      simp only [lt_irrefl, ite_true, ite_false]
      have a1 := hhi ((2 * j + 5 / 2) * G - (2 * j + 2) * G) (by nlinarith)
      have a2 := hlo ((2 * j + 5 / 2) * G - (2 * j + 3) * G) (by nlinarith)
      nlinarith
    · have hij : ((i : ℕ) : ℝ) + 1 ≤ (j : ℕ) := by exact_mod_cast hgt
      have hne : j ≠ i := fun e => by rw [e] at hgt; exact lt_irrefl _ hgt
      simp only [hne, not_lt.mpr hgt.le, ite_false]
      have a1 := (sig_mem ((2 * i + 5 / 2) * G - (2 * j + 2) * G)).1
      have a2 := hlo ((2 * i + 5 / 2) * G - (2 * j + 3) * G) (by nlinarith)
      nlinarith
  refine lt_of_lt_of_le ?_ key
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, sum_before, Finset.sum_ite_eq' Finset.univ i, ← Finset.sum_mul, sum_all]
  simp only [Finset.mem_univ, ite_true]
  nlinarith

/-- Half a `G` after its failures it is below 0. -/
lemma late_down (hG : 0 < G) (h : 3 * sig (-(G / 2)) * 2 ^ K < 1) (i : Fin K) : slopeA (wholeOf fun i : Fin K => lateRow G i) 1 ((2 * i + 7 / 2) * G) < 0 := by
  rw [late_slope]
  set δ := sig (-(G / 2)) with hδ
  have hδ0 : 0 < δ := (sig_mem _).1
  have hhi : ∀ t, G / 2 ≤ t → 1 - δ ≤ sig t := fun t ht => by
    rw [hδ, sig_neg]; linarith [sig_mono.monotone ht]
  have hlo : ∀ t, t ≤ -(G / 2) → sig t ≤ δ := fun t ht => sig_mono.monotone ht
  have key : ∑ j : Fin K, 2 ^ (j : ℕ) * (sig ((2 * i + 7 / 2) * G - (2 * j + 2) * G) - 2 * sig ((2 * i + 7 / 2) * G - (2 * j + 3) * G)) ≤
      ∑ j : Fin K, (2 ^ (j : ℕ) * (3 * δ) - (if j = i then (2 : ℝ) ^ (i : ℕ) else 0)) := by
    refine Finset.sum_le_sum fun j _ => ?_
    have h2 : (0 : ℝ) < 2 ^ (j : ℕ) := pow_pos two_pos _
    rcases lt_trichotomy (j : ℕ) i with hlt | heq | hgt
    · have hij : ((j : ℕ) : ℝ) + 1 ≤ (i : ℕ) := by exact_mod_cast hlt
      have hne : j ≠ i := fun e => by rw [e] at hlt; exact lt_irrefl _ hlt
      simp only [hne, ite_false]
      have a1 := (sig_mem ((2 * i + 7 / 2) * G - (2 * j + 2) * G)).2
      have a2 := hhi ((2 * i + 7 / 2) * G - (2 * j + 3) * G) (by nlinarith)
      have : δ < 1 := (sig_mem _).2
      have h3 : δ < 1 / 2 := by
        have := sig_mono (show -(G / 2) < 0 by linarith)
        have e : sig 0 = 1 / 2 := by unfold sig; norm_num
        rw [← e]; exact this
      nlinarith
    · have e : j = i := Fin.ext heq
      subst e
      simp only [ite_true]
      have a1 := (sig_mem ((2 * j + 7 / 2) * G - (2 * j + 2) * G)).2
      have a2 := hhi ((2 * j + 7 / 2) * G - (2 * j + 3) * G) (by nlinarith)
      nlinarith
    · have hij : ((i : ℕ) : ℝ) + 1 ≤ (j : ℕ) := by exact_mod_cast hgt
      have hne : j ≠ i := fun e => by rw [e] at hgt; exact lt_irrefl _ hgt
      simp only [hne, ite_false]
      have a1 := hlo ((2 * i + 7 / 2) * G - (2 * j + 2) * G) (by nlinarith)
      have a2 := (sig_mem ((2 * i + 7 / 2) * G - (2 * j + 3) * G)).1
      nlinarith
  refine lt_of_le_of_lt key ?_
  rw [Finset.sum_sub_distrib, Finset.sum_ite_eq' Finset.univ i, ← Finset.sum_mul, sum_all]
  simp only [Finset.mem_univ, ite_true]
  have : (1 : ℝ) ≤ 2 ^ (i : ℕ) := one_le_pow₀ one_le_two
  nlinarith

/-- A list has fewer changes of sign than numbers that are not 0. -/
lemma vars_lt (l : List ℝ) : l.signVariations ≤ (l.filter fun x => !decide (x = 0)).length - 1 := by
  rw [← List.signVariations_filter_ne_zero, List.signVariations]
  refine Nat.sub_le_sub_right ?_ 1
  refine (List.Sublist.length_le (List.destutter_sublist _ _)).trans ?_
  refine (List.length_filter_le _ _).trans ?_
  rw [List.length_map]

/-- With a slope above 0 the points next to it on the right are higher. -/
lemma up_right {f : ℝ → ℝ} {f' x : ℝ} (h : HasDerivAt f f' x) (h0 : 0 < f') : ∀ᶠ z in 𝓝[>] x, f x < f z := by
  have h1 := (hasDerivAt_iff_tendsto_slope.mp h).eventually (lt_mem_nhds h0)
  filter_upwards [h1.filter_mono (nhdsWithin_mono x fun z hz => ne_of_gt hz), self_mem_nhdsWithin] with z hz hx
  rw [_root_.slope_def_field] at hz
  have : 0 < z - x := sub_pos.mpr hx
  have := (div_pos_iff_of_pos_right this).mp hz
  linarith

/-- With a slope below 0 those on the left are. -/
lemma up_left {f : ℝ → ℝ} {f' x : ℝ} (h : HasDerivAt f f' x) (h0 : f' < 0) : ∀ᶠ z in 𝓝[<] x, f x < f z := by
  have h1 := (hasDerivAt_iff_tendsto_slope.mp h).eventually (gt_mem_nhds h0)
  filter_upwards [h1.filter_mono (nhdsWithin_mono x fun z hz => ne_of_lt hz), self_mem_nhdsWithin] with z hz hx
  rw [_root_.slope_def_field] at hz
  have h2 : z - x < 0 := sub_neg.mpr hx
  by_contra hc
  have := div_nonneg_of_nonpos (by linarith [not_lt.mp hc] : f z - f x ≤ 0) h2.le
  linarith

/-- **Theorem 2** of logistic_peaks.rst. For every `K ≥ 1` there are `K` rows of failures at known ages, each seen from an age before it and with no end of the window, for which `V, -c_1, …, -c_J` has `S = 2 K - 1` changes of sign, and at `b = 1` there are `K = (S + 1) / 2` best `a`. -/
theorem logisticPeaks_reached (hK : 1 ≤ K) :
    ∃ D : Fin K → AgeRow, (∀ i, (D i).Legal ∧ ∃ x l : ℝ, l < x ∧ (D i).seen = .failedAt x ∧ (D i).l = l ∧ (D i).r = ⊤) ∧
      (numbers (wholeOf D)).signVariations = 2 * K - 1 ∧ {a | BestA (ageLik D 1) a}.encard = K := by
  -- a long `G`
  obtain ⟨G, hG, hs⟩ : ∃ G : ℝ, 0 < G ∧ 3 * sig (-(G / 2)) * 2 ^ K < 1 := by
    have h1 : Tendsto (fun G : ℝ => 3 * sig (-(G / 2)) * 2 ^ K) atTop (𝓝 (3 * 0 * 2 ^ K)) := by
      refine (Tendsto.const_mul 3 ?_).mul_const _
      have : Tendsto (fun G : ℝ => 1 + exp (G / 2)) atTop atTop := tendsto_atTop_add_const_left _ 1 (tendsto_exp_atTop.comp (tendsto_id.atTop_div_const two_pos))
      refine this.inv_tendsto_atTop.congr fun G => ?_
      simp [sig]
    obtain ⟨G, h2, h3⟩ := ((h1.eventually (gt_mem_nhds (show 3 * 0 * (2 : ℝ) ^ K < 1 by norm_num))).and (eventually_gt_atTop 0)).exists
    exact ⟨G, h3, h2⟩
  set D : Fin K → AgeRow := fun i => lateRow G i with hDdef
  have hD : ∀ i, (D i).Legal := fun i => late_legal hG i
  have hf := hasDeriv_ageLik hD one_pos
  have hne : ¬ ∀ x ∈ numbers (wholeOf D), x = 0 := fun h => absurd (late_up hG hs ⟨0, hK⟩) (by rw [slope_zero h]; exact lt_irrefl _)
  -- a best one in each gap
  have ex : ∀ i : Fin K, ∃ a, (2 * i + 5 / 2) * G < a ∧ a < (2 * i + 7 / 2) * G ∧ BestA (ageLik D 1) a := by
    intro i
    have hlt : (2 * (i : ℝ) + 5 / 2) * G < (2 * i + 7 / 2) * G := by nlinarith
    obtain ⟨a, ha, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hlt.le) (fun x _ => (hf x).continuousAt.continuousWithinAt : ContinuousOn (ageLik D 1) (Icc ((2 * i + 5 / 2) * G) ((2 * i + 7 / 2) * G)))
    have h1 : a ≠ (2 * i + 5 / 2) * G := by
      rintro rfl
      obtain ⟨z, ⟨h5, h6⟩, h7⟩ := (((up_right (hf _) (late_up hG hs i)).and (mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hlt))).and (self_mem_nhdsWithin (s := Ioi _))).exists
      exact absurd h5 (not_lt.mpr (hmax ⟨le_of_lt h7, le_of_lt h6⟩))
    have h2 : a ≠ (2 * i + 7 / 2) * G := by
      rintro rfl
      obtain ⟨z, ⟨h5, h6⟩, h7⟩ := (((up_left (hf _) (late_down hG hs i)).and (mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hlt))).and (self_mem_nhdsWithin (s := Iio _))).exists
      exact absurd h5 (not_lt.mpr (hmax ⟨le_of_lt h6, le_of_lt h7⟩))
    have h3 := lt_of_le_of_ne ha.1 (Ne.symm h1)
    have h4 := lt_of_le_of_ne ha.2 h2
    refine ⟨a, h3, h4, logisticPeaks_best_of_localMax hD one_pos hne ?_⟩
    filter_upwards [Ioo_mem_nhds h3 h4] with y hy using hmax ⟨hy.1.le, hy.2.le⟩
  choose t ht1 ht2 ht3 using ex
  have tinj : Function.Injective t := by
    have : StrictMono t := fun i j hij => by
      have h1 : ((i : ℕ) : ℝ) + 1 ≤ (j : ℕ) := by exact_mod_cast hij
      have := ht2 i; have := ht1 j; nlinarith
    exact this.injective
  have hge : (K : ℕ∞) ≤ {a | BestA (ageLik D 1) a}.encard := by
    have h1 : (range t).encard = K := by rw [← image_univ, tinj.encard_image, encard_univ]; simp
    rw [← h1]; exact encard_le_encard (range_subset_iff.mpr ht3)
  have hle := logisticPeaks_best_count hD one_pos
  -- no more than `2 K` numbers are not 0
  have hS : (numbers (wholeOf D)).signVariations ≤ 2 * K - 1 := by
    refine (vars_lt _).trans (Nat.sub_le_sub_right ?_ 1)
    have hV : (wholeOf D).V = 0 := late_V
    have h1 : numbers (wholeOf D) = 0 :: ((wholeOf D).A.sort (· ≤ ·)).map fun y => -(wholeOf D).c y := by rw [numbers, hV]
    rw [h1, List.filter_cons]
    simp only [decide_true, Bool.not_true, Bool.false_eq_true, ite_false]
    refine (List.length_filter_le _ _).trans ?_
    rw [List.length_map, Finset.length_sort]
    calc (wholeOf D).A.card ≤ ∑ i : Fin K, 2 := by
          refine Finset.card_biUnion_le.trans (Finset.sum_le_sum fun i _ => ?_)
          have : startAge (D i).p ∪ endAge (D i).q ∪ startAge (D i).l ∪ endAge (D i).r = {(2 * (i : ℝ) + 3) * G, (2 * (i : ℝ) + 2) * G} := by
            change ({(2 * (i : ℝ) + 3) * G} ∪ {(2 * (i : ℝ) + 3) * G} ∪ {(2 * (i : ℝ) + 2) * G} ∪ ∅ : Finset ℝ) = _
            ext y; simp
          rw [this]; exact Finset.card_le_two
      _ = 2 * K := by simp [mul_comm]
  have hc : 2 * (K : ℕ∞) ≤ (numbers (wholeOf D)).signVariations + 1 := le_trans (by gcongr) hle
  have hc' : 2 * K ≤ (numbers (wholeOf D)).signVariations + 1 := by exact_mod_cast hc
  have hS' : (numbers (wholeOf D)).signVariations = 2 * K - 1 := by omega
  refine ⟨D, fun i => ⟨hD i, _, _, ?_, rfl, rfl, rfl⟩, hS', le_antisymm ?_ hge⟩
  · nlinarith
  · rw [hS'] at hle
    have e : ((2 * K - 1 : ℕ) : ℕ∞) + 1 = 2 * K := by
      have : 2 * K - 1 + 1 = 2 * K := by omega
      exact_mod_cast this
    rw [e] at hle
    exact (ENat.mul_le_mul_left_iff two_ne_zero (by decide)).mp hle

end Surpyval.LogisticPeaksReached

#print axioms Surpyval.LogisticPeaksReached.logisticPeaks_reached
