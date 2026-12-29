import SurpyvalProofs.EquivalenceGaps
import SurpyvalProofs.EquivalenceSpread
import SurpyvalProofs.EquivalenceGamma

/-!
# Ageing since a service: both ends of the number of the rate

`docs/proofs/equivalence_ageing.rst`, Theorem 8. Every row is an exact failure; an item's history is the list of its gaps. `Top b` is the highest log-likelihood at `b`, over the life's two parameters; its value is in the numbers with `±∞`.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceEnds

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceGaps Surpyval.EquivalenceSpread Surpyval.EquivalenceGammaShape Surpyval.EquivalenceGamma

variable {ι : Type*} [Fintype ι]

/-! ## The highest at each `b` -/

/-- The log of the effective age of each failure. -/
noncomputable def ages (g : ι → List ℝ) (b : ℝ) (i : ι) : ℝ := log (effAge (g i) b)

/-- What does not depend on the life's parameters: the rate at which each failure was ageing over its effective age. -/
noncomputable def known (n : ι → ℝ) (g : ι → List ℝ) (b : ℝ) : ℝ := ∑ i, n i * (b * (g i).getLastD 0 - ages g b i)

/-- The highest log-likelihood at `b` of a Weibull, a LogNormal or a LogLogistic. -/
noncomputable def highest (K : Law) (n : ι → ℝ) (g : ι → List ℝ) (b : ℝ) : EReal :=
  ⨆ p : {p : ℝ × ℝ // 0 < p.2}, ((density K n (ages g b) p.1.1 p.1.2 + known n g b : ℝ) : EReal)

/-- The same of a Gamma, over its shape and its rate. -/
noncomputable def highestGamma (n : ι → ℝ) (g : ι → List ℝ) (b : ℝ) : EReal :=
  ⨆ p : {p : ℝ × ℝ // 0 < p.1 ∧ 0 < p.2}, ((log (gammaLik n (fun i => effAge (g i) b) p.1.1 p.1.2) + known n g b : ℝ) : EReal)

/-- `Top` is `F` within a constant from some place on. -/
def Within (l : Filter ℝ) (Top : ℝ → EReal) (F : ℝ → ℝ) : Prop :=
  ∃ C : ℝ, ∀ᶠ b in l, ((F b - C : ℝ) : EReal) ≤ Top b ∧ Top b ≤ ((F b + C : ℝ) : EReal)

lemma within_top {l : Filter ℝ} {Top : ℝ → EReal} {F : ℝ → ℝ} (h : Within l Top F) (hF : Tendsto F l atTop) : Tendsto Top l (𝓝 ⊤) := by
  obtain ⟨C, h⟩ := h
  have h1 : Tendsto (fun b => ((F b - C : ℝ) : EReal)) l (𝓝 ⊤) := EReal.tendsto_coe_nhds_top_iff.2 (tendsto_atTop_add_const_right _ (-C) hF)
  exact tendsto_nhds_top_mono h1 (h.mono fun _ h => h.1)

lemma within_bot {l : Filter ℝ} {Top : ℝ → EReal} {F : ℝ → ℝ} (h : Within l Top F) (hF : Tendsto F l atBot) : Tendsto Top l (𝓝 ⊥) := by
  obtain ⟨C, h⟩ := h
  have h1 : Tendsto (fun b => ((F b + C : ℝ) : EReal)) l (𝓝 ⊥) := EReal.tendsto_coe_nhds_bot_iff.2 (tendsto_atBot_add_const_right _ C hF)
  exact tendsto_nhds_bot_mono h1 (h.mono fun _ h => h.2)

/-- What is asked of `Top`: where the log ages are spread over `d`, it is `-N log d` and the known term, within a constant. All four families have it. -/
def BySpread (n : ι → ℝ) (g : ι → List ℝ) (Top : ℝ → EReal) : Prop :=
  ∃ C : ℝ, ∀ b d, 0 < d → Apart (ages g b) d → ((-(∑ i, n i) * log d + known n g b - C : ℝ) : EReal) ≤ Top b ∧ Top b ≤ ((-(∑ i, n i) * log d + known n g b + C : ℝ) : EReal)

section Families

variable {n : ι → ℝ} (hn : ∀ i, 0 < n i) {g : ι → List ℝ}
include hn

lemma highest_bySpread (K : Law) : BySpread n g (highest K n g) := by
  obtain ⟨C, h⟩ := service_density_highest K hn
  refine ⟨C, fun b d hd hy => ?_⟩
  obtain ⟨h1, a, be, hb, h2⟩ := h _ d hd hy
  constructor
  · refine le_trans (EReal.coe_le_coe_iff.2 ?_) (le_iSup (fun p : {p : ℝ × ℝ // 0 < p.2} => ((density K n (ages g b) p.1.1 p.1.2 + known n g b : ℝ) : EReal)) ⟨(a, be), hb⟩)
    simp only; linarith
  · exact iSup_le fun p => EReal.coe_le_coe_iff.2 (by have := h1 p.1.1 p.1.2 p.2; linarith)

lemma highestGamma_bySpread [Nonempty ι] (hg : ∀ i, g i ≠ [] ∧ ∀ x ∈ g i, 0 < x) : BySpread n g (highestGamma n g) := by
  obtain ⟨C, h⟩ := service_density_highest_gamma hn
  have hN := weight_pos hn
  refine ⟨C, fun b d hd hy => ?_⟩
  obtain ⟨f0, h1⟩ := h _ d hd hy
  have hT : ∀ i, 0 < effAge (g i) b := fun i => effAge_pos (hg i).1 (hg i).2 b
  have hM := sum_ages hn (fun i => (hT i).le) ⟨Classical.arbitrary ι, hT _⟩
  have e : log (even n fun i => effAge (g i) b) = -farOf n (ages g b) := by
    rw [log_even hn hT, farOf]
    have : ∀ i, exp (ages g b i) = effAge (g i) b := fun i => exp_log (hT i)
    simp only [this]; simp only [ages]; ring
  have lp : ∀ al lam, 0 < al → 0 < lam → 0 < gammaLik n (fun i => effAge (g i) b) al lam := fun al lam ha hl => by rw [lik_eq hn hT ha hl]; exact exp_pos _
  rw [abs_le] at h1
  constructor
  · obtain ⟨al, ha, h2⟩ := topOf_eq f0
    have hl : 0 < (∑ i, n i) * al / (∑ i, n i * effAge (g i) b) := by positivity
    refine le_trans (EReal.coe_le_coe_iff.2 ?_) (le_iSup (fun p : {p : ℝ × ℝ // 0 < p.1 ∧ 0 < p.2} => ((log (gammaLik n (fun i => effAge (g i) b) p.1.1 p.1.2) + known n g b : ℝ) : EReal)) ⟨(al, _), ha, hl⟩)
    simp only
    rw [(lik_top hn hT ha).2, log_exp, e]
    have : (∑ i, n i) * (rise al + al * -farOf n (ages g b)) = (∑ i, n i) * topOf (farOf n (ages g b)) := by rw [h2]; ring
    linarith
  · refine iSup_le fun p => EReal.coe_le_coe_iff.2 ?_
    have h3 := log_le_log (lp _ _ p.2.1 p.2.2) ((lik_top hn hT p.2.1).1 _ p.2.2).1
    rw [log_exp, e] at h3
    have h4 := mul_le_mul_of_nonneg_left (le_topOf f0 p.2.1) hN.le
    have : (∑ i, n i) * (rise p.1.1 + p.1.1 * -farOf n (ages g b)) = (∑ i, n i) * (rise p.1.1 - p.1.1 * farOf n (ages g b)) := by ring
    linarith

end Families

/-! ## The spread of the log ages -/

section Spreads

variable [Nonempty ι]

lemma exists_apart (y : ι → ℝ) : ∃ d, Apart y d := by
  obtain ⟨i, _, hi⟩ := Finset.exists_min_image Finset.univ y Finset.univ_nonempty
  obtain ⟨j, _, hj⟩ := Finset.exists_max_image Finset.univ y Finset.univ_nonempty
  exact ⟨y j - y i, ⟨i, j, rfl⟩, fun a b => by linarith [hi a (Finset.mem_univ a), hj b (Finset.mem_univ b)]⟩

/-- If the ages over one common factor go to numbers above 0 and their differences times `ρ` have limits, one of them above 0, the spread of the logs is between two multiples of `1 / ρ`. -/
lemma spread_rate {y : ℝ → ι → ℝ} {V : ι → ℝ → ℝ} {rho : ℝ → ℝ} {P : ι → ℝ} {Q : ι → ι → ℝ} (hP : ∀ i, 0 < P i) (hV : ∀ i, Tendsto (V i) atTop (𝓝 (P i)))
    (hy : ∀ᶠ b in atTop, ∀ i j, y b i - y b j = log (V i b) - log (V j b)) (hr : ∀ᶠ b in atTop, 0 < rho b) (hQ : ∀ i j, Tendsto (fun b => rho b * (V i b - V j b)) atTop (𝓝 (Q i j))) (hpos : ∃ i j, 0 < Q i j) :
    ∃ c C : ℝ, 0 < c ∧ 0 < C ∧ ∀ᶠ b in atTop, ∀ d, Apart (y b) d → c ≤ rho b * d ∧ rho b * d ≤ C := by
  obtain ⟨i0, j0, h0⟩ := hpos
  have pV : ∀ᶠ b in atTop, ∀ i, 0 < V i b := eventually_all.2 fun i => (hV i).eventually (lt_mem_nhds (hP i))
  -- from below, by one pair
  have low : Tendsto (fun b => rho b * (V i0 b - V j0 b) / V i0 b) atTop (𝓝 (Q i0 j0 / P i0)) := (hQ i0 j0).div (hV i0) (hP i0).ne'
  -- from above, by all
  have up : ∀ i j, Tendsto (fun b => rho b * (V i b - V j b) / V j b) atTop (𝓝 (Q i j / P j)) := fun i j => (hQ i j).div (hV j) (hP j).ne'
  set C := ∑ i, ∑ j, (|Q i j / P j| + 1) with hC
  have hle : ∀ i j, Q i j / P j < C := fun i j => by
    have h1 : |Q i j / P j| + 1 ≤ ∑ j, (|Q i j / P j| + 1) := Finset.single_le_sum (f := fun j => |Q i j / P j| + 1) (fun _ _ => by positivity) (Finset.mem_univ j)
    have h2 : ∑ j, (|Q i j / P j| + 1) ≤ C := Finset.single_le_sum (f := fun i => ∑ j, (|Q i j / P j| + 1)) (fun _ _ => Finset.sum_nonneg fun _ _ => by positivity) (Finset.mem_univ i)
    have := le_abs_self (Q i j / P j); linarith
  have hC0 : 0 < C := (div_pos h0 (hP j0)).trans (hle i0 j0)
  have q0 : 0 < Q i0 j0 / P i0 := div_pos h0 (hP i0)
  refine ⟨Q i0 j0 / P i0 / 2, C, by positivity, hC0, ?_⟩
  filter_upwards [pV, hr, hy, low.eventually (lt_mem_nhds (half_lt_self q0)), eventually_all.2 fun i => eventually_all.2 fun j => (up i j).eventually (gt_mem_nhds (hle i j))] with b h1 h2 h3 h4 h5 d hd
  constructor
  · refine h4.le.trans ?_
    have h6 : (V i0 b - V j0 b) / V i0 b ≤ y b i0 - y b j0 := by
      rw [h3, ← log_div (h1 i0).ne' (h1 j0).ne']
      have := one_sub_inv_le_log_of_pos (div_pos (h1 i0) (h1 j0))
      rw [inv_div] at this
      calc _ = 1 - V j0 b / V i0 b := by have := (h1 i0).ne'; field_simp
        _ ≤ _ := this
    rw [mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (h6.trans (hd.2 j0 i0)) h2.le
  · obtain ⟨⟨i, j, hij⟩, _⟩ := hd
    refine le_trans ?_ (h5 j i).le
    rw [mul_div_assoc, ← hij]
    refine mul_le_mul_of_nonneg_left ?_ h2.le
    rw [h3, ← log_div (h1 j).ne' (h1 i).ne']
    have := log_le_sub_one_of_pos (div_pos (h1 j) (h1 i))
    calc _ ≤ V j b / V i b - 1 := this
      _ = _ := by have := (h1 i).ne'; field_simp

/-- So `Top` is `N log ρ` and what the known term is, within a constant. -/
lemma within_of_spread {n : ι → ℝ} (hn : ∀ i, 0 < n i) {g : ι → List ℝ} {Top : ℝ → EReal} (hT : BySpread n g Top) {s rho F : ℝ → ℝ} {c C : ℝ} (hc : 0 < c) (hC : 0 < C) (hr : ∀ᶠ b in atTop, 0 < rho b)
    (h : ∀ᶠ b in atTop, ∀ d, Apart (ages g (s b)) d → c ≤ rho b * d ∧ rho b * d ≤ C) {l : ℝ} (hF : Tendsto (fun b => known n g (s b) - F b) atTop (𝓝 l)) :
    Within atTop (fun b => Top (s b)) fun b => (∑ i, n i) * log (rho b) + F b := by
  obtain ⟨A, hA⟩ := hT
  have hN := weight_pos hn
  refine ⟨A + (∑ i, n i) * (|log c| + |log C|) + (|l| + 1), ?_⟩
  filter_upwards [hr, h, hF.eventually (gt_mem_nhds (show l < |l| + 1 by linarith [le_abs_self l])), hF.eventually (lt_mem_nhds (show -(|l| + 1) < l by linarith [neg_abs_le l]))] with b h1 h2 h3 h4
  obtain ⟨d, hd⟩ := exists_apart (ages g (s b))
  obtain ⟨h5, h6⟩ := h2 d hd
  have hd0 : 0 < d := (pos_iff_pos_of_mul_pos (hc.trans_le h5)).1 h1
  obtain ⟨h7, h8⟩ := hA (s b) d hd0 hd
  have h9 := log_le_log hc h5
  have h10 := log_le_log (hc.trans_le h5) h6
  rw [log_mul h1.ne' hd0.ne'] at h9 h10
  have a1 := neg_abs_le (log c)
  have a2 := le_abs_self (log C)
  have b1 := mul_le_mul_of_nonneg_left (by linarith [abs_nonneg (log C)] : -(|log c| + |log C|) ≤ log (rho b) + log d) hN.le
  have b2 := mul_le_mul_of_nonneg_left (by linarith [abs_nonneg (log c)] : log (rho b) + log d ≤ |log c| + |log C|) hN.le
  exact ⟨(EReal.coe_le_coe_iff.2 (by linarith)).trans h7, h8.trans (EReal.coe_le_coe_iff.2 (by linarith))⟩

end Spreads

/-! ## Sums over the gaps -/

open Classical in
lemma sum_over {l : List ℝ} {G : Finset ℝ} (h : ∀ x ∈ l, x ∈ G) (f : ℝ → ℝ) : (l.map f).sum = ∑ x ∈ G, (l.count x : ℝ) * f x := by
  rw [Finset.sum_list_map_count]
  simp only [nsmul_eq_mul]
  refine Finset.sum_subset (fun x hx => h x (List.mem_toFinset.1 hx)) fun x _ hx => ?_
  rw [List.count_eq_zero_of_not_mem fun hm => hx (List.mem_toFinset.2 hm)]; simp

/-- The gaps that are not in every list equally often. -/
def Differs (g : ι → List ℝ) (x : ℝ) : Prop := open Classical in ∃ i j, (g i).count x ≠ (g j).count x

/-- There are such gaps, a longest and a shortest one, if the lists, order apart, are not all the same. -/
lemma differs_ends {g : ι → List ℝ} (h : ∃ i j, ¬(g i).Perm (g j)) : (∃ x, IsGreatest {x | Differs g x} x) ∧ ∃ x, IsLeast {x | Differs g x} x := by
  classical
  obtain ⟨i, j, hij⟩ := h
  have hne : {x | Differs g x}.Nonempty := by
    rw [List.perm_iff_count] at hij; push Not at hij
    obtain ⟨x, hx⟩ := hij
    exact ⟨x, i, j, by convert hx⟩
  have hfin : {x | Differs g x}.Finite := by
    refine (Set.Finite.subset (Finset.finite_toSet (Finset.univ.biUnion fun i => (g i).toFinset))) fun x hx => ?_
    obtain ⟨i, j, hx⟩ := hx
    simp only [Finset.coe_biUnion, mem_iUnion, Finset.mem_coe, List.mem_toFinset]
    by_contra hc
    push Not at hc
    exact hx (by rw [List.count_eq_zero_of_not_mem (hc i (Finset.mem_univ i)), List.count_eq_zero_of_not_mem (hc j (Finset.mem_univ j))])
  obtain ⟨a, ha, h1⟩ := Set.exists_max_image _ id hfin hne
  obtain ⟨b, hb, h2⟩ := Set.exists_min_image _ id hfin hne
  exact ⟨⟨a, ha, fun x hx => h1 x hx⟩, b, hb, fun x hx => h2 x hx⟩

/-! ## Theorem 8 -/

/-- `b p + N log b` goes the way of `p`. -/
lemma line_log {p N : ℝ} (hN : 0 < N) : (0 ≤ p → Tendsto (fun b : ℝ => b * p + N * log b) atTop atTop) ∧ (p < 0 → Tendsto (fun b : ℝ => b * p + N * log b) atTop atBot) := by
  constructor
  · intro hp
    refine tendsto_atTop_mono' _ ?_ (tendsto_log_atTop.const_mul_atTop hN)
    filter_upwards [eventually_ge_atTop 0] with b hb
    have := mul_nonneg hb hp; linarith
  · intro hp
    have h1 : Tendsto (fun b : ℝ => p + N * (log b / b)) atTop (𝓝 (p + N * 0)) := ((isLittleO_log_id_atTop.tendsto_div_nhds_zero).const_mul N).const_add p
    rw [mul_zero, add_zero] at h1
    refine (tendsto_id.atTop_mul_neg hp h1).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with b hb
    simp only [id]; field_simp

section Ends

variable [Nonempty ι] {n : ι → ℝ} (hn : ∀ i, 0 < n i) {g : ι → List ℝ} (hg : ∀ i, g i ≠ [] ∧ ∀ x ∈ g i, 0 < x) {Top : ℝ → EReal} (hT : BySpread n g Top)
include hn hg hT

omit hT in
/-- The known term as `b → ∞`. -/
lemma known_right {m : ι → ℝ} (hm : ∀ i, m i ∈ g i ∧ ∀ x ∈ g i, x ≤ m i) :
    ∃ l, Tendsto (fun b => known n g b - (-(b * ∑ i, n i * (m i - (g i).getLastD 0)) + (∑ i, n i) * log b)) atTop (𝓝 l) := by
  classical
  have h1 := fun i => ((service_age_bends_up (hg i).2 (hm i).1 (hm i).2).2.2.1.const_mul (n i)).neg
  have h2 := (tendsto_finsetSum Finset.univ fun i _ => h1 i).sub_const (∑ i, n i * log ((g i).count (m i)))
  refine ⟨_, h2.congr fun b => ?_⟩
  simp only [known, ages, Finset.mul_sum, Finset.sum_mul]
  rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

omit hT in
/-- The known term as `b → -∞`, `b = -c`. -/
lemma known_left : ∃ l, Tendsto (fun c => known n g (-c) - (-(c * ∑ i, n i * (g i).getLastD 0) + (∑ i, n i) * log c)) atTop (𝓝 l) := by
  classical
  choose m hm hmax using fun i => (g i).toFinset.exists_max_image id (List.toFinset_nonempty_iff _ |>.2 (hg i).1)
  have h1 := fun i => (((service_age_bends_up (hg i).2 (List.mem_toFinset.1 (hm i)) fun x hx => hmax i x (List.mem_toFinset.2 hx)).2.2.2.comp tendsto_neg_atTop_atBot).const_mul (n i)).neg
  have h2 := (tendsto_finsetSum Finset.univ fun i _ => h1 i).sub_const (∑ i, n i * log (g i).length)
  refine ⟨_, h2.congr' ?_⟩
  filter_upwards [eventually_gt_atTop 0] with c hc
  simp only [known, ages, Finset.mul_sum, Finset.sum_mul, Function.comp, abs_neg, abs_of_pos hc]
  rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **Theorem 8** of equivalence_ageing.rst, 1: the longest gaps `m i` are not all one. As `b → ∞` the highest log-likelihood is bounded from above and below if `E = Σ n (m - s) = 0`, and goes to minus infinity if `E > 0`. -/
theorem service_far_right_apart {m : ι → ℝ} (hm : ∀ i, m i ∈ g i ∧ ∀ x ∈ g i, x ≤ m i) (hd : ∃ i j, m i ≠ m j) :
    (∑ i, n i * (m i - (g i).getLastD 0) = 0 → ∃ C : ℝ, ∀ᶠ b in atTop, ((-C : ℝ) : EReal) ≤ Top b ∧ Top b ≤ ((C : ℝ) : EReal)) ∧
      (0 < ∑ i, n i * (m i - (g i).getLastD 0) → Tendsto Top atTop (𝓝 ⊥)) := by
  classical
  have hN := weight_pos hn
  -- the spread grows as `b`
  have pair : ∀ i j, Tendsto (fun b => 1 / b * (ages g b i - ages g b j)) atTop (𝓝 (m i - m j)) := fun i j => by
    have h1 := fun i => (service_age_bends_up (hg i).2 (hm i).1 (hm i).2).2.2.1
    have h2 := ((h1 i).sub (h1 j)).add_const (log ((g i).count (m i)) - log ((g j).count (m j)))
    have h3 := (tendsto_inv_atTop_zero.mul h2).add_const (m i - m j)
    rw [zero_mul, zero_add] at h3
    refine h3.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with b hb
    simp only [ages]; field_simp; ring
  obtain ⟨i0, j0, hij⟩ : ∃ i j, 0 < m i - m j := by
    obtain ⟨i, j, h⟩ := hd
    rcases lt_or_gt_of_ne h with h | h
    exacts [⟨j, i, sub_pos.2 h⟩, ⟨i, j, sub_pos.2 h⟩]
  obtain ⟨D, hD⟩ := exists_apart m
  have hD0 : 0 < D := hij.trans_le (hD.2 j0 i0)
  have rate : ∀ᶠ b in atTop, ∀ d, Apart (ages g b) d → (m i0 - m j0) / 2 ≤ 1 / b * d ∧ 1 / b * d ≤ D + 1 := by
    filter_upwards [eventually_gt_atTop 0, (pair i0 j0).eventually (lt_mem_nhds (half_lt_self hij)),
      eventually_all.2 fun i => eventually_all.2 fun j => (pair i j).eventually (gt_mem_nhds (by linarith [hD.2 j i] : m i - m j < D + 1))] with b hb h1 h2 d hd
    constructor
    · exact h1.le.trans (mul_le_mul_of_nonneg_left (hd.2 j0 i0) (by positivity))
    · obtain ⟨⟨i, j, h⟩, _⟩ := hd
      rw [← h]; exact (h2 j i).le
  obtain ⟨l, hl⟩ := known_right hn hg hm
  set E := ∑ i, n i * (m i - (g i).getLastD 0) with hE
  have w := within_of_spread hn hT (s := id) (rho := fun b => 1 / b) (by linarith) (by linarith) (by filter_upwards [eventually_gt_atTop 0] with b hb using by positivity) rate hl
  have e : (fun b : ℝ => (∑ i, n i) * log (1 / b) + (-(b * E) + (∑ i, n i) * log b)) = fun b => -(b * E) := by
    funext b; rw [one_div, log_inv]; ring
  rw [e] at w
  constructor
  · intro h0
    obtain ⟨C, hC⟩ := w
    refine ⟨C, hC.mono fun b hb => ?_⟩
    simpa [h0] using hb
  · intro h0
    exact within_bot w (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const h0))

/-- **Theorem 8** of equivalence_ageing.rst, 2 and 3: the longest gaps are one number `m`, and `gl` is the longest gap that is not in every list equally often. As `b → ∞` the highest log-likelihood goes to infinity if `N (m - gl) ≥ E`, and to minus infinity otherwise. (If `m` itself is not in every
list equally often, `gl = m` and the condition is `E = 0`: that is 2.) -/
theorem service_far_right_one {m gl : ℝ} (hm : ∀ i, m ∈ g i ∧ ∀ x ∈ g i, x ≤ m) (hgl : IsGreatest {x | Differs g x} gl) :
    (∑ i, n i * (m - (g i).getLastD 0) ≤ (∑ i, n i) * (m - gl) → Tendsto Top atTop (𝓝 ⊤)) ∧ ((∑ i, n i) * (m - gl) < ∑ i, n i * (m - (g i).getLastD 0) → Tendsto Top atTop (𝓝 ⊥)) := by
  classical
  have hN := weight_pos hn
  have m0 : 0 < m := (hg (Classical.arbitrary ι)).2 _ (hm _).1
  set G : Finset ℝ := Finset.univ.biUnion fun i => (g i).toFinset with hG
  have inG : ∀ i, ∀ x ∈ g i, x ∈ G := fun i x hx => Finset.mem_biUnion.2 ⟨i, Finset.mem_univ i, List.mem_toFinset.2 hx⟩
  obtain ⟨⟨i0, j0, hij⟩, hmax⟩ := hgl
  have hgl0 : gl ∈ G := by
    by_contra hc
    exact hij (by rw [List.count_eq_zero_of_not_mem fun h => hc (inG i0 gl h), List.count_eq_zero_of_not_mem fun h => hc (inG j0 gl h)])
  have same : ∀ x, gl < x → ∀ i j, (g i).count x = (g j).count x := fun x hx i j => by
    by_contra hc; exact absurd (hmax ⟨i, j, by convert hc⟩) (not_le.2 hx)
  -- the ages over the factor `e^(b m) / b`
  set V : ι → ℝ → ℝ := fun i b => ((g i).map fun x => (exp (b * x) - 1) / exp (b * m)).sum with hV
  have age : ∀ b, 0 < b → ∀ i, effAge (g i) b = exp (b * m) / b * V i b := fun b hb i => by
    rw [effAge_eq (g i) hb.ne', hV, ← List.sum_map_mul_left]; congr 1
    refine List.map_congr_left fun x _ => ?_
    have := (exp_pos (b * m)).ne'; field_simp
  have cP : ∀ i, (0 : ℝ) < (g i).count m := fun i => by exact_mod_cast List.count_pos_iff.2 (hm i).1
  have lim : ∀ i j, Tendsto (fun b => exp (b * (m - gl)) * (V i b - V j b)) atTop (𝓝 ((g i).count gl - (g j).count gl)) := fun i j => by
    have e : ∀ b, exp (b * (m - gl)) * (V i b - V j b) = ∑ x ∈ G, ((g i).count x - (g j).count x : ℝ) * ((exp (b * x) - 1) * exp (-(b * gl))) := fun b => by
      simp only [hV]
      rw [sum_over (inG i), sum_over (inG j), ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun x _ => ?_
      have : exp (b * (m - gl)) = exp (b * m) * exp (-(b * gl)) := by rw [← exp_add]; congr 1; ring
      rw [this]; have := (exp_pos (b * m)).ne'; field_simp
    simp only [e]
    have t : ∀ x ∈ G, Tendsto (fun b : ℝ => ((g i).count x - (g j).count x : ℝ) * ((exp (b * x) - 1) * exp (-(b * gl)))) atTop (𝓝 (if x = gl then ((g i).count gl - (g j).count gl : ℝ) else 0)) := fun x hx => by
      have gl0 : 0 < gl := by obtain ⟨k, _, hk⟩ := Finset.mem_biUnion.1 hgl0; exact (hg k).2 _ (List.mem_toFinset.1 hk)
      have h0 : Tendsto (fun b : ℝ => exp (-(b * gl))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const gl0)
      have e2 : ∀ b : ℝ, (exp (b * x) - 1) * exp (-(b * gl)) = exp (-(b * (gl - x))) - exp (-(b * gl)) := fun b => by
        rw [sub_mul, one_mul, ← exp_add]; congr 2; ring
      rcases lt_trichotomy x gl with h | h | h
      · rw [ite_eq_right h.ne]; simp only [e2]
        simpa using ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.2 h))).sub h0).const_mul ((g i).count x - (g j).count x : ℝ)
      · subst h; rw [ite_eq_left rfl]; simp only [e2]
        simpa using (h0.const_sub 1).const_mul ((g i).count x - (g j).count x : ℝ)
      · rw [ite_eq_right h.ne', same x h i j]; simp
    have := tendsto_finsetSum G t
    rwa [Finset.sum_ite_eq' G gl, ite_eq_left hgl0] at this
  obtain ⟨c, C, hc, hC, rate⟩ := spread_rate (y := ages g) (V := V) (rho := fun b => exp (b * (m - gl))) cP (fun i => far_sum (hg i).2 (hm i).2 m0) (by
      filter_upwards [eventually_gt_atTop 0] with b hb i j
      have p := fun i => effAge_pos (hg i).1 (hg i).2 b
      have pV : ∀ i, 0 < V i b := fun i => by have := p i; rw [age b hb i] at this; exact (pos_iff_pos_of_mul_pos this).1 (by positivity)
      simp only [ages]
      rw [age b hb i, age b hb j, log_mul (by positivity) (pV i).ne', log_mul (by positivity) (pV j).ne']; ring)
    (Eventually.of_forall fun b => exp_pos _) lim (by
      rcases lt_or_gt_of_ne hij with h | h
      · exact ⟨j0, i0, by rw [sub_pos]; exact_mod_cast h⟩
      · exact ⟨i0, j0, by rw [sub_pos]; exact_mod_cast h⟩)
  obtain ⟨l, hl⟩ := known_right hn hg hm
  have w := within_of_spread hn hT (s := id) hc hC (Eventually.of_forall fun b => exp_pos _) rate hl
  set E := ∑ i, n i * (m - (g i).getLastD 0)
  have e : (fun b : ℝ => (∑ i, n i) * log (exp (b * (m - gl))) + (-(b * E) + (∑ i, n i) * log b)) = fun b => b * ((∑ i, n i) * (m - gl) - E) + (∑ i, n i) * log b := by
    funext b; rw [log_exp]; ring
  rw [e] at w
  exact ⟨fun h => within_top w ((line_log hN).1 (sub_nonneg.2 h)), fun h => within_bot w ((line_log hN).2 (sub_neg.2 h))⟩

/-- **Theorem 8** of equivalence_ageing.rst, 2 by itself: if the longest gap `m` is one, and not equally often in each, it goes to infinity if `E = 0`, and to minus infinity otherwise. -/
theorem service_far_right_often {m : ℝ} (hm : ∀ i, m ∈ g i ∧ ∀ x ∈ g i, x ≤ m) (hd : Differs g m) :
    (∑ i, n i * (m - (g i).getLastD 0) = 0 → Tendsto Top atTop (𝓝 ⊤)) ∧ (∑ i, n i * (m - (g i).getLastD 0) ≠ 0 → Tendsto Top atTop (𝓝 ⊥)) := by
  classical
  have h := service_far_right_one hn hg hT hm (gl := m) ⟨hd, fun x hx => by
    obtain ⟨i, j, hij⟩ := hx
    by_contra hc
    rw [not_le] at hc
    exact hij (by rw [List.count_eq_zero_of_not_mem fun h => absurd ((hm i).2 x h) (not_le.2 hc), List.count_eq_zero_of_not_mem fun h => absurd ((hm j).2 x h) (not_le.2 hc)])⟩
  rw [sub_self, mul_zero] at h
  have E0 : 0 ≤ ∑ i, n i * (m - (g i).getLastD 0) := Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (sub_nonneg.2 ((hm i).2 _ (by
    rw [List.getLastD_eq_getLast?, List.getLast?_eq_getLast_of_ne_nil (hg i).1]; exact List.getLast_mem (hg i).1)))
  exact ⟨fun h0 => h.1 h0.le, fun h0 => h.2 (lt_of_le_of_ne E0 (Ne.symm h0))⟩

/-- **Theorem 8** of equivalence_ageing.rst, its last statement: `gs` is the shortest gap that is not in every list equally often. As `b → -∞` the highest log-likelihood goes to infinity if the lists have equally many gaps and `N gs ≥ S = Σ n s`, and to minus infinity otherwise. -/
theorem service_far_left {gs : ℝ} (hgs : IsLeast {x | Differs g x} gs) :
    (((∀ i j, (g i).length = (g j).length) ∧ ∑ i, n i * (g i).getLastD 0 ≤ (∑ i, n i) * gs) → Tendsto Top atBot (𝓝 ⊤)) ∧
      (¬((∀ i j, (g i).length = (g j).length) ∧ ∑ i, n i * (g i).getLastD 0 ≤ (∑ i, n i) * gs) → Tendsto Top atBot (𝓝 ⊥)) := by
  classical
  have hN := weight_pos hn
  set S := ∑ i, n i * (g i).getLastD 0 with hS
  have S0 : 0 < S := Finset.sum_pos (fun i _ => mul_pos (hn i) ((hg i).2 _ (by
    rw [List.getLastD_eq_getLast?, List.getLast?_eq_getLast_of_ne_nil (hg i).1]; exact List.getLast_mem (hg i).1))) Finset.univ_nonempty
  set G : Finset ℝ := Finset.univ.biUnion fun i => (g i).toFinset with hG
  have inG : ∀ i, ∀ x ∈ g i, x ∈ G := fun i x hx => Finset.mem_biUnion.2 ⟨i, Finset.mem_univ i, List.mem_toFinset.2 hx⟩
  have posG : ∀ x ∈ G, 0 < x := fun x hx => by obtain ⟨k, _, hk⟩ := Finset.mem_biUnion.1 hx; exact (hg k).2 _ (List.mem_toFinset.1 hk)
  obtain ⟨⟨i0, j0, hij⟩, hmin⟩ := hgs
  have hgs0 : gs ∈ G := by
    by_contra hc
    exact hij (by rw [List.count_eq_zero_of_not_mem fun h => hc (inG i0 gs h), List.count_eq_zero_of_not_mem fun h => hc (inG j0 gs h)])
  have same : ∀ x, x < gs → ∀ i j, (g i).count x = (g j).count x := fun x hx i j => by
    by_contra hc; exact absurd (hmin ⟨i, j, by convert hc⟩) (not_le.2 hx)
  -- the ages over the factor `1 / c`
  set V : ι → ℝ → ℝ := fun i c => ((g i).map fun x => 1 - exp (-(c * x))).sum with hV
  have age : ∀ c, 0 < c → ∀ i, effAge (g i) (-c) = 1 / c * V i c := fun c hc i => by
    rw [effAge_eq (g i) (neg_ne_zero.2 hc.ne'), hV, ← List.sum_map_mul_left]; congr 1
    refine List.map_congr_left fun x _ => ?_
    rw [neg_mul]; field_simp; ring
  have fall : ∀ x ∈ G, Tendsto (fun c : ℝ => exp (-(c * x))) atTop (𝓝 0) := fun x hx => tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (posG x hx))
  have cK : ∀ i, ((g i).length : ℝ) = ∑ x ∈ G, ((g i).count x : ℝ) := fun i => by
    have := sum_over (inG i) fun _ => 1; simpa using this
  have cP : ∀ i, (0 : ℝ) < (g i).length := fun i => by exact_mod_cast List.length_pos_iff.2 (hg i).1
  have Vlim : ∀ i, Tendsto (V i) atTop (𝓝 (g i).length) := fun i => by
    have e : V i = fun c => ∑ x ∈ G, ((g i).count x : ℝ) * (1 - exp (-(c * x))) := by funext c; exact sum_over (inG i) _
    rw [e, cK]
    refine tendsto_finsetSum G fun x hx => ?_
    simpa using ((fall x hx).const_sub 1).const_mul ((g i).count x : ℝ)
  have logs : ∀ᶠ c in atTop, ∀ i j, ages g (-c) i - ages g (-c) j = log (V i c) - log (V j c) := by
    filter_upwards [eventually_gt_atTop 0] with c hc i j
    have p := fun i => effAge_pos (hg i).1 (hg i).2 (-c)
    have pV : ∀ i, 0 < V i c := fun i => by have := p i; rw [age c hc i] at this; exact (pos_iff_pos_of_mul_pos this).1 (by positivity)
    simp only [ages]
    rw [age c hc i, age c hc j, log_mul (by positivity) (pV i).ne', log_mul (by positivity) (pV j).ne']; ring
  obtain ⟨l, hl⟩ := known_left hn hg
  have turn : ∀ {x : EReal}, Tendsto (fun c => Top (-c)) atTop (𝓝 x) → Tendsto Top atBot (𝓝 x) := fun h => by
    simpa [Function.comp_def] using h.comp tendsto_neg_atBot_atTop
  by_cases hK : ∀ i j, (g i).length = (g j).length
  · -- equally many gaps
    have lim : ∀ i j, Tendsto (fun c => exp (c * gs) * (V i c - V j c)) atTop (𝓝 ((g j).count gs - (g i).count gs)) := fun i j => by
      have e : ∀ c, exp (c * gs) * (V i c - V j c) = ∑ x ∈ G, ((g j).count x - (g i).count x : ℝ) * exp (-(c * (x - gs))) := fun c => by
        simp only [hV]
        rw [sum_over (inG i), sum_over (inG j), ← Finset.sum_sub_distrib]
        have h0 : ∑ x ∈ G, ((g i).count x - (g j).count x : ℝ) = 0 := by rw [Finset.sum_sub_distrib, ← cK, ← cK, hK i j, sub_self]
        have h1 : ∑ x ∈ G, ((g i).count x * (1 - exp (-(c * x))) - (g j).count x * (1 - exp (-(c * x))) : ℝ) = ∑ x ∈ G, ((g j).count x - (g i).count x : ℝ) * exp (-(c * x)) := by
          rw [← sub_eq_zero, ← Finset.sum_sub_distrib, ← h0]; exact Finset.sum_congr rfl fun x _ => by ring
        rw [h1, Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => ?_
        have : exp (-(c * (x - gs))) = exp (c * gs) * exp (-(c * x)) := by rw [← exp_add]; congr 1; ring
        rw [this]; ring
      simp only [e]
      have t : ∀ x ∈ G, Tendsto (fun c : ℝ => ((g j).count x - (g i).count x : ℝ) * exp (-(c * (x - gs)))) atTop (𝓝 (if x = gs then ((g j).count gs - (g i).count gs : ℝ) else 0)) := fun x hx => by
        rcases lt_trichotomy x gs with h | h | h
        · rw [ite_eq_right h.ne, same x h i j]; simp
        · subst h; rw [ite_eq_left rfl]; simp
        · rw [ite_eq_right h.ne']
          simpa using (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.2 h))).const_mul ((g j).count x - (g i).count x : ℝ)
      have := tendsto_finsetSum G t
      rwa [Finset.sum_ite_eq' G gs, ite_eq_left hgs0] at this
    obtain ⟨c, C, hc, hC, rate⟩ := spread_rate (y := fun c => ages g (-c)) (V := V) (rho := fun c => exp (c * gs)) cP Vlim logs (Eventually.of_forall fun b => exp_pos _) lim (by
        rcases lt_or_gt_of_ne hij with h | h
        · exact ⟨i0, j0, by rw [sub_pos]; exact_mod_cast h⟩
        · exact ⟨j0, i0, by rw [sub_pos]; exact_mod_cast h⟩)
    have w := within_of_spread hn hT (s := fun c => -c) hc hC (Eventually.of_forall fun b => exp_pos _) rate hl
    have e : (fun c : ℝ => (∑ i, n i) * log (exp (c * gs)) + (-(c * S) + (∑ i, n i) * log c)) = fun c => c * ((∑ i, n i) * gs - S) + (∑ i, n i) * log c := by
      funext b; rw [log_exp]; ring
    rw [e] at w
    exact ⟨fun h => turn (within_top w ((line_log hN).1 (sub_nonneg.2 h.2))), fun h => turn (within_bot w ((line_log hN).2 (sub_neg.2 (not_le.1 fun h2 => h ⟨hK, h2⟩))))⟩
  · refine ⟨fun h => absurd h.1 hK, fun _ => ?_⟩
    push Not at hK
    obtain ⟨i1, j1, h1⟩ := hK
    obtain ⟨c, C, hc, hC, rate⟩ := spread_rate (y := fun c => ages g (-c)) (V := V) (rho := fun _ => 1) cP Vlim logs (Eventually.of_forall fun b => one_pos)
      (Q := fun i j => (g i).length - (g j).length) (fun i j => by simpa using (Vlim i).sub (Vlim j)) (by
        rcases lt_or_gt_of_ne h1 with h | h
        · exact ⟨j1, i1, by rw [sub_pos]; exact_mod_cast h⟩
        · exact ⟨i1, j1, by rw [sub_pos]; exact_mod_cast h⟩)
    have w := within_of_spread hn hT (s := fun c => -c) hc hC (Eventually.of_forall fun b => one_pos) rate hl
    have e : (fun c : ℝ => (∑ i, n i) * log 1 + (-(c * S) + (∑ i, n i) * log c)) = fun c => c * (-S) + (∑ i, n i) * log c := by
      funext b; rw [log_one]; ring
    rw [e] at w
    exact turn (within_bot w ((line_log hN).2 (neg_neg_of_pos S0)))

end Ends

end Surpyval.EquivalenceEnds

#print axioms Surpyval.EquivalenceEnds.highest_bySpread
#print axioms Surpyval.EquivalenceEnds.highestGamma_bySpread
#print axioms Surpyval.EquivalenceEnds.service_far_right_apart
#print axioms Surpyval.EquivalenceEnds.service_far_right_one
#print axioms Surpyval.EquivalenceEnds.service_far_right_often
#print axioms Surpyval.EquivalenceEnds.service_far_left
