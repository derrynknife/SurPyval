import SurpyvalProofs.SemiparametricOddsLate

/-!
# Proportional odds with late entry can have two peaks

The first example under *Two peaks* of `docs/proofs/semiparametric.rst`: one unit with `z = 0` fails at age 1, watched from the start, and four fail at age 2, having entered in between, two with `z = 1` and two with `z = 2`.

* `two_peaks_best`: the log-likelihood is at most `-5 log 4`, and that only at the coefficient 0 with the rises 1 and 2;
* `two_peaks_below`: at any other coefficient all baselines stay below that by some margin;
* `two_peaks_back`: but it comes back to the same height as the coefficient grows;
* `two_peaks_lowest`: so the profile has a lowest point at some coefficient above 0, with higher ones on both sides.
-/

open Real Finset Filter Topology
open scoped Matrix

namespace Surpyval.SemiparametricOddsLate

/-- The five units: the first, and two each with `z = 1` and `z = 2`. -/
def fiveUnits : Fin 3 → OddsRow 1 2 := ![⟨0, .failed 0, ![0], 1⟩, ⟨1, .failed 1, ![1], 2⟩, ⟨1, .failed 1, ![2], 2⟩]

/-- The part of a failure at age 2, with `A = 1 + G e` and `B = g e`, less its highest value. -/
noncomputable def ab (G g e : ℝ) : ℝ := g * e * (1 + G * e) / (1 + (G + g) * e) ^ 2

/-- The parts are the page's: `G / (1 + G) ^ 2`, and `A B / (A + B) ^ 2` twice for each `z`. -/
lemma five_lik (b G g : ℝ) : lateOdds fiveUnits (![b], ![G, g]) = log (ab 0 G 1) + 2 * log (ab G g (rexp b)) + 2 * log (ab G g (rexp (2 * b))) := by
  have g0 : SemiparametricOddsLate.G ((![b], ![G, g]) : Par 1 2) 0 = 0 := by simp [SemiparametricOddsLate.G]
  have g1 : SemiparametricOddsLate.G ((![b], ![G, g]) : Par 1 2) 1 = G := by simp [SemiparametricOddsLate.G, Finset.sum_filter]
  have g2 : SemiparametricOddsLate.G ((![b], ![G, g]) : Par 1 2) 2 = G + g := by simp [SemiparametricOddsLate.G, Finset.sum_filter, Fin.sum_univ_two]
  unfold lateOdds
  rw [Fin.sum_univ_three]
  have r0 : (fiveUnits 0).part (![b], ![G, g]) = ab 0 G 1 := by
    simp only [fiveUnits, OddsRow.part, ab, Matrix.cons_val_zero, Fin.val_zero, zero_add, g0, g1]
    simp [dotProduct]
  have r1 : (fiveUnits 1).part (![b], ![G, g]) = ab G g (rexp b) := by
    simp only [fiveUnits, OddsRow.part, ab, Matrix.cons_val_one, Matrix.cons_val_zero, Fin.val_one, g1, show 1 + 1 = 2 from rfl, g2]
    simp [dotProduct]
  have r2 : (fiveUnits 2).part (![b], ![G, g]) = ab G g (rexp (2 * b)) := by
    simp only [fiveUnits, OddsRow.part, ab, Matrix.cons_val, Matrix.cons_val_one, Matrix.cons_val_zero, Fin.val_one, g1, show 1 + 1 = 2 from rfl, g2]
    simp [dotProduct, mul_comm]
  rw [r0, r1, r2]; simp [fiveUnits]

/-- What a part lacks of `1 / 4` is the square of half of `(A - B) / (A + B)`. -/
lemma ab_eq {G g e : ℝ} (hG : 0 ≤ G) (hg : 0 < g) (he : 0 < e) : ab G g e = 1 / 4 - ((1 + G * e - g * e) / (1 + (G + g) * e)) ^ 2 / 4 := by
  have : 0 < 1 + (G + g) * e := by positivity
  unfold ab; field_simp; ring

lemma ab_pos {G g e : ℝ} (hG : 0 ≤ G) (hg : 0 < g) (he : 0 < e) : 0 < ab G g e := by unfold ab; positivity

lemma ab_le {G g e : ℝ} (hG : 0 ≤ G) (hg : 0 < g) (he : 0 < e) : ab G g e ≤ 1 / 4 := by rw [ab_eq hG hg he]; linarith [sq_nonneg ((1 + G * e - g * e) / (1 + (G + g) * e))]

/-- If a part is within `s ^ 2 / 4` of its highest, `A` and `B` are within the factor `s` of each other. -/
lemma ab_near {G g e s : ℝ} (hG : 0 ≤ G) (hg : 0 < g) (he : 0 < e) (hs : 0 ≤ s) (h : 1 / 4 - s ^ 2 / 4 ≤ ab G g e) : |e⁻¹ + G - g| ≤ s * (e⁻¹ + G + g) := by
  have p : 0 < 1 + (G + g) * e := by positivity
  rw [ab_eq hG hg he] at h
  have h2 : ((1 + G * e - g * e) / (1 + (G + g) * e)) ^ 2 ≤ s ^ 2 := by linarith
  have h3 := abs_le_of_sq_le_sq h2 hs
  rw [abs_div, abs_of_pos p, div_le_iff₀ p] at h3
  have e1 : e⁻¹ + G - g = e⁻¹ * (1 + G * e - g * e) := by field_simp
  have e2 : s * (e⁻¹ + G + g) = e⁻¹ * (s * (1 + (G + g) * e)) := by field_simp; ring
  rw [e1, e2, abs_mul, abs_of_pos (inv_pos.2 he)]
  exact mul_le_mul_of_nonneg_left h3 (inv_pos.2 he).le

lemma log_quarter : log (1 / 4) = -log 4 := by rw [one_div, log_inv]

lemma par_eq (x : Par 1 2) : x = (![x.1 0], ![x.2 0, x.2 1]) := by
  refine Prod.ext (funext fun i => ?_) (funext fun i => ?_)
  · fin_cases i; rfl
  · fin_cases i <;> rfl

/-- If the log-likelihood is within `ε` of `-5 log 4`, each of the parts is at least `exp (-ε) / 4`. -/
lemma parts_near {b G g ε : ℝ} (hG : 0 < G) (hg : 0 < g) (h : -5 * log 4 - ε ≤ lateOdds fiveUnits (![b], ![G, g])) :
    rexp (-ε) / 4 ≤ ab 0 G 1 ∧ rexp (-ε) / 4 ≤ ab G g (rexp b) ∧ rexp (-ε) / 4 ≤ ab G g (rexp (2 * b)) := by
  rw [five_lik] at h
  have p0 := ab_pos le_rfl hG one_pos
  have p1 := ab_pos hG.le hg (exp_pos b)
  have p2 := ab_pos hG.le hg (exp_pos (2 * b))
  have l0 := log_le_log p0 (ab_le le_rfl hG one_pos)
  have l1 := log_le_log p1 (ab_le hG.le hg (exp_pos b))
  have l2 := log_le_log p2 (ab_le hG.le hg (exp_pos (2 * b)))
  rw [log_quarter] at l0 l1 l2
  have e : rexp (-ε) / 4 = rexp (-ε - log 4) := by rw [exp_sub, exp_log (by norm_num)]
  have ε0 : 0 ≤ ε := by linarith
  rw [e]
  exact ⟨(le_log_iff_exp_le p0).1 (by linarith), (le_log_iff_exp_le p1).1 (by linarith), (le_log_iff_exp_le p2).1 (by linarith)⟩

/-- *So `ℓ ≤ -5 log 4`*, with equality only at the coefficient 0 with `G = 1` and `g = 2`. -/
theorem two_peaks_best {x : Par 1 2} (hx : Fine x) : lateOdds fiveUnits x ≤ -5 * log 4 ∧ (lateOdds fiveUnits x = -5 * log 4 ↔ x = (![0], ![1, 2])) := by
  have hG := hx 0
  have hg := hx 1
  have e := par_eq x
  set b := x.1 0
  set G := x.2 0
  set g := x.2 1
  rw [e]
  have l0 := log_le_log (ab_pos le_rfl hG one_pos) (ab_le le_rfl hG one_pos)
  have l1 := log_le_log (ab_pos hG.le hg (exp_pos b)) (ab_le hG.le hg (exp_pos b))
  have l2 := log_le_log (ab_pos hG.le hg (exp_pos (2 * b))) (ab_le hG.le hg (exp_pos (2 * b)))
  rw [log_quarter] at l0 l1 l2
  refine ⟨by rw [five_lik]; linarith, fun h => ?_, fun h => ?_⟩
  · obtain ⟨h0, h1, h2⟩ := parts_near (ε := 0) hG hg (by rw [h]; linarith)
    rw [neg_zero, exp_zero] at h0 h1 h2
    have n0 := ab_near le_rfl hG one_pos le_rfl (by linarith)
    have n1 := ab_near hG.le hg (exp_pos b) le_rfl (by linarith)
    have n2 := ab_near hG.le hg (exp_pos (2 * b)) le_rfl (by linarith)
    rw [zero_mul, abs_nonpos_iff] at n0 n1 n2
    have G1 : G = 1 := by rw [inv_one] at n0; linarith
    have eb : rexp b = rexp (2 * b) := inv_injective (by linarith)
    have b0 : b = 0 := by have := exp_injective eb; linarith
    have g2 : g = 2 := by rw [b0, exp_zero, inv_one] at n1; linarith
    rw [G1, b0, g2]
  · rw [h, five_lik]
    have a : ab 0 1 1 = 1 / 4 := by norm_num [ab]
    have a2 : ab 1 2 1 = 1 / 4 := by norm_num [ab]
    rw [mul_zero, exp_zero, a, a2, log_quarter]; ring

/-- *For `γ ≠ 0` it cannot be*: at any other coefficient all baselines stay below `-5 log 4` by some margin. -/
theorem two_peaks_below {b : ℝ} (hb : b ≠ 0) : ∃ ε > 0, ∀ x : Par 1 2, Fine x → x.1 0 = b → lateOdds fiveUnits x ≤ -5 * log 4 - ε := by
  -- the two `A / e` differ by `δ`, and `B / e` is one number
  set u := (rexp b)⁻¹
  set v := (rexp (2 * b))⁻¹
  have u0 : 0 < u := inv_pos.2 (exp_pos _)
  have v0 : 0 < v := inv_pos.2 (exp_pos _)
  have ne : u ≠ v := fun h => hb (by have := exp_injective (inv_injective h); linarith)
  have δ0 : 0 < |u - v| := abs_pos.2 (sub_ne_zero.2 ne)
  -- a factor `s` that is too near for both
  obtain ⟨s, s0, s1, s2⟩ : ∃ s : ℝ, 0 < s ∧ s ≤ 1 / 2 ∧ s * (4 * (u + v) + 30) < |u - v| := by
    refine ⟨min (1 / 2) (|u - v| / (2 * (4 * (u + v) + 30))), lt_min (by norm_num) (by positivity), min_le_left _ _, ?_⟩
    calc _ ≤ |u - v| / (2 * (4 * (u + v) + 30)) * (4 * (u + v) + 30) := mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity)
      _ = |u - v| / 2 := by field_simp
      _ < _ := by linarith
  have s3 : s ^ 2 < 1 := by nlinarith
  refine ⟨-log (1 - s ^ 2), neg_pos.2 (log_neg (by linarith) (by linarith [pow_pos s0 2])), fun x hx hxb => ?_⟩
  by_contra hno
  push Not at hno
  have hG := hx 0
  have hg := hx 1
  rw [par_eq x, hxb] at hno
  obtain ⟨h0, h1, h2⟩ := parts_near hG hg hno.le
  rw [neg_neg, exp_log (by linarith)] at h0 h1 h2
  have n0 := abs_le.1 (ab_near le_rfl hG one_pos s0.le (by linarith))
  have n1 := abs_le.1 (ab_near hG.le hg (exp_pos b) s0.le (by linarith))
  have n2 := abs_le.1 (ab_near hG.le hg (exp_pos (2 * b)) s0.le (by linarith))
  rw [inv_one] at n0
  set G := x.2 0
  set g := x.2 1
  change -(s * (u + G + g)) ≤ u + G - g ∧ u + G - g ≤ s * (u + G + g) at n1
  change -(s * (v + G + g)) ≤ v + G - g ∧ v + G - g ≤ s * (v + G + g) at n2
  have G3 : G ≤ 3 := by nlinarith [n0.1]
  have g3 : g ≤ 3 * (u + 3) := by nlinarith [n1.1]
  have g4 : g ≤ 3 * (v + 3) := by nlinarith [n2.1]
  have d : |u - v| ≤ s * (u + G + g) + s * (v + G + g) := by
    rw [abs_le]; constructor <;> linarith [n1.1, n1.2, n2.1, n2.2]
  have : s * (u + G + g) + s * (v + G + g) ≤ s * (4 * (u + v) + 30) := by
    rw [← mul_add]; exact mul_le_mul_of_nonneg_left (by linarith) s0.le
  linarith

/-- *But with `G = g = 1`* the log-likelihood comes back to `-5 log 4` as the coefficient grows. -/
theorem two_peaks_back : Tendsto (fun b : ℝ => lateOdds fiveUnits (![b], ![1, 1])) atTop (𝓝 (-5 * log 4)) := by
  have lim : Tendsto (fun e : ℝ => ab 1 1 e) atTop (𝓝 (1 / 4)) := by
    have t : Tendsto (fun e : ℝ => (1 + 1 * e - 1 * e) / (1 + (1 + 1) * e)) atTop (𝓝 0) := by
      have : (fun e : ℝ => (1 + 1 * e - 1 * e) / (1 + (1 + 1) * e)) = fun e => (1 + (1 + 1) * e)⁻¹ := by
        funext e; rw [one_mul, add_sub_cancel_right, one_div]
      rw [this]
      exact tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_left _ _ (tendsto_id.const_mul_atTop (by norm_num)))
    have h := tendsto_const_nhds (x := (1 / 4 : ℝ)).sub ((t.pow 2).div_const 4)
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, sub_zero] at h
    refine h.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with e he using (ab_eq zero_le_one one_pos he).symm
  have l1 := (lim.comp tendsto_exp_atTop).log (by norm_num)
  have l2 := (lim.comp (tendsto_exp_atTop.comp (tendsto_id.const_mul_atTop (two_pos : (0:ℝ) < 2)))).log (by norm_num)
  have a : ab 0 1 1 = 1 / 4 := by norm_num [ab]
  have := ((tendsto_const_nhds (x := log (1 / 4))).add (l1.const_mul 2)).add (l2.const_mul 2)
  rw [log_quarter] at this
  rw [show -5 * log 4 = -log 4 + 2 * -log 4 + 2 * -log 4 by ring]
  refine this.congr fun b => ?_
  rw [five_lik, a, log_quarter]; rfl

/-- The profile: the highest value at one coefficient. -/
noncomputable def profile (b : ℝ) : ℝ := ⨆ q : {q : ℝ × ℝ // 0 < q.1 ∧ 0 < q.2}, lateOdds fiveUnits (![b], ![q.1.1, q.1.2])

lemma fine_of (b : ℝ) (q : {q : ℝ × ℝ // 0 < q.1 ∧ 0 < q.2}) : Fine ((![b], ![q.1.1, q.1.2]) : Par 1 2) := fun j => by
  fin_cases j
  · exact q.2.1
  · exact q.2.2

lemma five_cont (q : {q : ℝ × ℝ // 0 < q.1 ∧ 0 < q.2}) : Continuous fun b : ℝ => lateOdds fiveUnits (![b], ![q.1.1, q.1.2]) := by
  have c : ∀ f : ℝ → ℝ, Continuous f → Continuous fun b => log (ab q.1.1 q.1.2 (rexp (f b))) := fun f hf => by
    have p : ∀ b, 0 < 1 + (q.1.1 + q.1.2) * rexp (f b) := fun b => by have := mul_pos (add_pos q.2.1 q.2.2) (exp_pos (f b)); linarith
    refine Continuous.log ?_ fun b => (ab_pos q.2.1.le q.2.2 (exp_pos _)).ne'
    unfold ab
    have E : Continuous fun b => rexp (f b) := continuous_exp.comp hf
    exact ((continuous_const.mul E).mul (continuous_const.add (continuous_const.mul E))).div ((continuous_const.add (continuous_const.mul E)).pow 2) fun b => pow_ne_zero 2 (p b).ne'
  simp only [five_lik]
  exact (continuous_const.add (continuous_const.mul (c _ continuous_id))).add (continuous_const.mul (c _ (by fun_prop)))

lemma profile_bdd (b : ℝ) : BddAbove (Set.range fun q : {q : ℝ × ℝ // 0 < q.1 ∧ 0 < q.2} => lateOdds fiveUnits (![b], ![q.1.1, q.1.2])) :=
  ⟨-5 * log 4, by rintro _ ⟨q, rfl⟩; exact (two_peaks_best (fine_of b q)).1⟩

instance : Nonempty {q : ℝ × ℝ // 0 < q.1 ∧ 0 < q.2} := ⟨⟨(1, 1), one_pos, one_pos⟩⟩

lemma le_profile (b : ℝ) {G g : ℝ} (hG : 0 < G) (hg : 0 < g) : lateOdds fiveUnits (![b], ![G, g]) ≤ profile b :=
  le_ciSup (profile_bdd b) ⟨(G, g), hG, hg⟩

lemma profile_top : profile 0 = -5 * log 4 := by
  refine le_antisymm (ciSup_le fun q => (two_peaks_best (fine_of 0 q)).1) ?_
  have h := (two_peaks_best (fine_of 0 ⟨(1, 2), one_pos, two_pos⟩)).2.2 (by simp only)
  rw [← h]
  exact le_profile 0 one_pos two_pos

lemma profile_below {b : ℝ} (hb : b ≠ 0) : profile b < profile 0 := by
  obtain ⟨ε, h0, h⟩ := two_peaks_below hb
  have : profile b ≤ -5 * log 4 - ε := ciSup_le fun q => h _ (fine_of b q) (by simp)
  rw [profile_top]; linarith

/-- *The profile is highest at 0, falls, and rises to the same height again. It has a lowest point in between*: some `b₁ > 0`, below a `b₂`, is at least as low as all of `[0, b₂]`, and strictly lower than both ends; and the profile is highest at 0 alone. -/
theorem two_peaks_lowest : ∃ b₁ b₂ : ℝ, 0 < b₁ ∧ b₁ < b₂ ∧ (∀ b ∈ Set.Icc 0 b₂, profile b₁ ≤ profile b) ∧ profile b₁ < profile 0 ∧ profile b₁ < profile b₂ ∧ ∀ b, b ≠ 0 → profile b < profile 0 := by
  have lsc : LowerSemicontinuous profile := lowerSemicontinuous_ciSup (fun b => profile_bdd b) fun q => (five_cont q).lowerSemicontinuous
  have l0 : profile 1 < profile 0 := profile_below one_ne_zero
  -- far out it is higher than at 1
  have l1 : profile 1 < -5 * log 4 := by rw [← profile_top]; exact l0
  obtain ⟨b₂, h1, h2⟩ := ((two_peaks_back.eventually_const_lt l1).and (eventually_gt_atTop 1)).exists
  have h3 : profile 1 < profile b₂ := h1.trans_le (le_profile b₂ one_pos one_pos)
  have one_in : (1 : ℝ) ∈ Set.Icc 0 b₂ := ⟨zero_le_one, h2.le⟩
  obtain ⟨b₁, hb, hmin⟩ := (lsc.lowerSemicontinuousOn (Set.Icc 0 b₂)).exists_isMinOn ⟨1, one_in⟩ isCompact_Icc
  have m1 : profile b₁ ≤ profile 1 := hmin one_in
  refine ⟨b₁, b₂, lt_of_le_of_ne hb.1 fun h => ?_, lt_of_le_of_ne hb.2 fun h => ?_, fun b hb' => hmin hb', by linarith, by linarith, fun b => profile_below⟩
  · rw [← h] at m1; linarith
  · rw [h] at m1; linarith

end Surpyval.SemiparametricOddsLate

#print axioms Surpyval.SemiparametricOddsLate.two_peaks_best
#print axioms Surpyval.SemiparametricOddsLate.two_peaks_lowest
