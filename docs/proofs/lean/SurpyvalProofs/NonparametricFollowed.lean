import SurpyvalProofs.NonparametricSample
import SurpyvalProofs.NelsonAalen

/-!
# Every unit followed to its failure: Nelson and Aalen's hazard at the `i`-th failure

Theorem 38 of `docs/proofs/nonparametric.rst`. Failures are counted from 0 here: `ith x i` is the page's `X_(i+1)`.
-/

open MeasureTheory ProbabilityTheory Set Filter Topology Real

namespace Surpyval.NonparametricFollowed

open Surpyval.NP NonparametricSample

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {μ : Measure ℝ} {n : ℕ} {X : Fin n → Ω → ℝ}

/-- The cumulative hazard of a continuous distribution: minus the log of the reliability. -/
noncomputable def hazard (μ : Measure ℝ) (t : ℝ) : ℝ := -log (rel μ t)

/-- The ages in their order: `ith x 0` is the first. -/
noncomputable def ith (x : Fin n → ℝ) (i : Fin n) : ℝ := x (Tuple.sort x i)

/-- Lives are found below a level of a function that falls with the age. The `i`-th one is, exactly if at most `i` units are not. -/
lemma ith_iff {g : ℝ → ℝ} (hg : Antitone g) (x : Fin n → ℝ) (i : Fin n) (c : ℝ) : g (ith x i) < c ↔ (within {t | c ≤ g t} x).card ≤ i := by
  classical
  have mono : Monotone (ith x) := Tuple.monotone_sort x
  -- count in the order
  have e : (within {t | c ≤ g t} x).card = (Finset.univ.filter fun k => c ≤ g (ith x k)).card := by
    refine (Finset.card_bij (fun k _ => Tuple.sort x k) (fun k hk => ?_) (fun a _ b _ h => (Tuple.sort x).injective h) fun j hj => ?_).symm
    · have := (Finset.mem_filter.1 hk).2; exact Finset.mem_filter.2 ⟨Finset.mem_univ _, this⟩
    · refine ⟨(Tuple.sort x).symm j, Finset.mem_filter.2 ⟨Finset.mem_univ _, ?_⟩, by simp⟩
      have := (Finset.mem_filter.1 hj).2; simpa [ith] using this
  rw [e]
  constructor
  · intro h
    have : (Finset.univ.filter fun k => c ≤ g (ith x k)) ⊆ Finset.Iio i := fun k hk => by
      rw [Finset.mem_Iio]; by_contra hki
      exact absurd ((Finset.mem_filter.1 hk).2) (not_le.2 ((hg (mono (not_lt.1 hki))).trans_lt h))
    exact (Finset.card_le_card this).trans (by rw [Fin.card_Iio])
  · intro h
    by_contra hno
    have : Finset.Iic i ⊆ Finset.univ.filter fun k => c ≤ g (ith x k) := fun k hk =>
      Finset.mem_filter.2 ⟨Finset.mem_univ k, (not_lt.1 hno).trans (hg (mono (Finset.mem_Iic.1 hk)))⟩
    have := Finset.card_le_card this
    rw [Fin.card_Iic] at this; omega

/-! ## Waiting while just `l` of `n` have failed -/

/-- The chance that at most `l` of `n` have failed when `u` of the hazard has gone by. -/
noncomputable def atMost (n l : ℕ) (u : ℝ) : ℝ := ∑ k ∈ Finset.range (l + 1), binom n (1 - exp (-u)) k

lemma hasDeriv_binom (n k : ℕ) (hk : k ≤ n) (u : ℝ) : HasDerivAt (fun u => binom n (1 - exp (-u)) k)
    ((if k = 0 then 0 else ((n : ℝ) - k + 1) * binom n (1 - exp (-u)) (k - 1)) - (n - k) * binom n (1 - exp (-u)) k) u := by
  have h1 : HasDerivAt (fun u => 1 - exp (-u)) (exp (-u)) u := by
    simpa using ((hasDerivAt_neg u).exp).const_sub 1
  have h2 : HasDerivAt (fun u => exp (-u)) (-exp (-u)) u := by simpa using (hasDerivAt_neg u).exp
  have e : ∀ u l, binom n (1 - exp (-u)) l = (n.choose l : ℝ) * (1 - exp (-u)) ^ l * exp (-u) ^ (n - l) := fun u l => by rw [binom, sub_sub_cancel]
  simp only [e]
  have h := ((h1.pow k).const_mul (n.choose k : ℝ)).mul (h2.pow (n - k))
  refine h.congr_deriv ?_
  simp only [Pi.pow_apply]
  rcases Nat.eq_zero_or_pos k with h0 | h0
  · subst h0
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn; simp
    · obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
      simp [pow_succ]; ring
  · obtain ⟨j, rfl⟩ := Nat.exists_eq_succ_of_ne_zero h0.ne'
    rw [ite_eq_right (Nat.succ_ne_zero j)]
    simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel]
    have c : ((n.choose (j + 1) : ℕ) : ℝ) * (j + 1) = n.choose j * (n - j) := by
      have := Nat.choose_succ_right_eq n j
      have hj : j ≤ n := by omega
      rw [← Nat.cast_sub hj]; exact_mod_cast this
    have s : n - j = n - (j + 1) + 1 := by omega
    rw [s]
    rcases Nat.eq_zero_or_pos (n - (j + 1)) with hz | hz
    · have hn : (n : ℝ) = j + 1 := by have : n = j + 1 := by omega
                                      exact_mod_cast this
      rw [hz]; push_cast
      rw [hn] at c ⊢; simp only [pow_zero]
      linear_combination ((1 - exp (-u)) ^ j * exp (-u)) * c
    · obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero hz.ne'
      have hn : (n : ℝ) = j + 1 + (m + 1) := by have : n = j + 1 + (m + 1) := by omega
                                                exact_mod_cast this
      rw [hm]; push_cast [Nat.succ_eq_add_one]
      simp only [pow_succ]
      rw [hn] at c ⊢
      linear_combination ((1 - exp (-u)) ^ j * exp (-u) ^ m * exp (-u) * exp (-u)) * c

/-- The more hazard has gone by the less likely; at the rate `n - l` of those left while just `l` have failed. -/
lemma hasDeriv_atMost (n l : ℕ) (hl : l ≤ n) (u : ℝ) : HasDerivAt (atMost n l) (-(((n : ℝ) - l) * binom n (1 - exp (-u)) l)) u := by
  induction l with
  | zero =>
    have := hasDeriv_binom n 0 hl u
    simp only [ite_true, zero_sub] at this
    have e : atMost n 0 = fun u => binom n (1 - exp (-u)) 0 := by funext u; simp [atMost]
    rw [e]; simpa using this
  | succ l ih =>
    have h1 := (ih (by omega)).add (hasDeriv_binom n (l + 1) hl u)
    have e : atMost n (l + 1) = fun u => atMost n l u + binom n (1 - exp (-u)) (l + 1) := by funext u; simp [atMost, Finset.sum_range_succ]
    rw [e]
    refine h1.congr_deriv ?_
    rw [ite_eq_right (Nat.succ_ne_zero l), Nat.add_sub_cancel]; push_cast; ring

lemma binom_nonneg' {n k : ℕ} {u : ℝ} (hu : 0 ≤ u) : 0 ≤ binom n (1 - exp (-u)) k := by
  have : exp (-u) ≤ 1 := by rw [exp_le_one_iff]; linarith
  unfold binom; have := (exp_pos (-u)).le
  exact mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (pow_nonneg (by linarith) _)) (pow_nonneg (by linarith) _)

lemma atMost_nonneg {n l : ℕ} {u : ℝ} (hu : 0 ≤ u) : 0 ≤ atMost n l u := Finset.sum_nonneg fun _ _ => binom_nonneg' hu

/-- The hazard that goes by while just `l` of `n` have failed is `1 / (n - l)` on average. -/
lemma integral_binom (n l : ℕ) (hl : l < n) : IntegrableOn (fun u => binom n (1 - exp (-u)) l) (Ioi 0) ∧ ∫ u in Ioi (0 : ℝ), binom n (1 - exp (-u)) l = 1 / ((n : ℝ) - l) := by
  have hnl : (0 : ℝ) < n - l := sub_pos.2 (Nat.cast_lt.2 hl)
  have hd : ∀ u ∈ Ici (0 : ℝ), HasDerivAt (fun u => -atMost n l u / (n - l)) (binom n (1 - exp (-u)) l) u := fun u _ =>
    ((hasDeriv_atMost n l hl.le u).neg.div_const _).congr_deriv (by field_simp)
  have lim : Tendsto (fun u => -atMost n l u / (n - l)) atTop (𝓝 (-0 / (n - l))) := by
    refine Tendsto.div_const (Tendsto.neg ?_) _
    have : Tendsto (fun u : ℝ => ∑ k ∈ Finset.range (l + 1), (n.choose k : ℝ) * (1 - exp (-u)) ^ k * exp (-u) ^ (n - k)) atTop (𝓝 (∑ k ∈ Finset.range (l + 1), (n.choose k : ℝ) * (1 - 0) ^ k * 0 ^ (n - k))) :=
      tendsto_finsetSum _ fun k _ => ((tendsto_exp_neg_atTop_nhds_zero.const_sub 1).pow k |>.const_mul _).mul (tendsto_exp_neg_atTop_nhds_zero.pow _)
    have z : ∑ k ∈ Finset.range (l + 1), (n.choose k : ℝ) * (1 - 0) ^ k * 0 ^ (n - k) = 0 := Finset.sum_eq_zero fun k hk => by
      rw [zero_pow (by have := Finset.mem_range.1 hk; omega), mul_zero]
    rw [z] at this
    exact this.congr fun u => Finset.sum_congr rfl fun k _ => by rw [binom, sub_sub_cancel]
  have pos : ∀ u ∈ Ioi (0 : ℝ), 0 ≤ binom n (1 - exp (-u)) l := fun u hu => binom_nonneg' (le_of_lt hu)
  refine ⟨integrableOn_Ioi_deriv_of_nonneg' hd pos lim, ?_⟩
  rw [integral_Ioi_of_hasDerivAt_of_nonneg' hd pos lim]
  have z : atMost n l 0 = 1 := by
    rw [atMost, Finset.sum_eq_single 0 (fun k _ hk => by simp [binom, hk]) (by simp)]; simp [binom]
  rw [z]; ring

/-! ## The mean -/

/-- **Theorem 38** of nonparametric.rst, the mean: the cumulative hazard at the `i`-th failure (from 0) is
`1 / n + 1 / (n - 1) + ... + 1 / (n - i)` on average. -/
theorem mean_hazard_ith (h : Lives P μ X) (i : Fin n) :
    ∫ ω, hazard μ (ith (fun j => X j ω) i) ∂P = ∑ l ∈ Finset.range (i + 1), 1 / ((n : ℝ) - l) := by
  classical
  have hP := h.prob; have hμ := h.law_prob
  have c := rel_continuous hμ h.smooth
  have anti := rel_antitone hμ
  -- the chance that a life is at a reliability of at least `s`
  have level : ∀ s : ℝ, 0 ≤ s → s ≤ 1 → μ.real {t | s ≤ rel μ t} = 1 - s := fun s h0 h1 => by
    have := congrArg (fun ν : Measure ℝ => ν.real (Ici s)) (rel_uniform hμ h.smooth)
    simp only [measureReal_def] at this
    rw [Measure.map_apply c.measurable measurableSet_Ici, Measure.restrict_apply measurableSet_Ici] at this
    have e : Ici s ∩ Icc (0 : ℝ) 1 = Icc s 1 := by ext t; exact ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, h0.trans h.1, h.2⟩⟩
    rw [e, Real.volume_Icc, ENNReal.toReal_ofReal (by linarith)] at this
    rw [measureReal_def]; exact this
  have ms : ∀ s : ℝ, MeasurableSet {t | s ≤ rel μ t} := fun s => measurableSet_le measurable_const c.measurable
  have count : ∀ s : ℝ, {ω | rel μ (ith (fun j => X j ω) i) < s} = {ω | (within {t | s ≤ rel μ t} fun j => X j ω).card ≤ i} := fun s => by
    ext ω; exact ith_iff anti _ i s
  have mc : ∀ s : ℝ, MeasurableSet {ω | rel μ (ith (fun j => X j ω) i) < s} := fun s => by
    rw [count]
    have : {ω | (within {t | s ≤ rel μ t} fun j => X j ω).card ≤ i} = ⋃ q ∈ (Finset.univ.filter fun q : Finset (Fin n) => q.card ≤ i), {ω | within {t | s ≤ rel μ t} (fun j => X j ω) = q} := by
      ext ω; simp
    rw [this]
    exact Finset.measurableSet_biUnion _ fun q _ => measurableSet_within h.measurable (ms s) q
  have mrel : Measurable fun ω => rel μ (ith (fun j => X j ω) i) := measurable_of_Iio mc
  -- how likely it is that the `i`-th failure is still to come when `u` has gone by
  have chance : ∀ u : ℝ, 0 < u → P.real {ω | rel μ (ith (fun j => X j ω) i) < exp (-u)} = atMost n i u := fun u hu => by
    have e1 : exp (-u) ≤ 1 := by rw [exp_le_one_iff]; linarith
    obtain ⟨-, hm⟩ := mean_count h (ms (exp (-u))) fun k => if k ≤ i then 1 else 0
    rw [level _ (exp_pos _).le e1] at hm
    have l : ∫ ω, (if (within {t | exp (-u) ≤ rel μ t} fun j => X j ω).card ≤ i then (1 : ℝ) else 0) ∂P = P.real {ω | rel μ (ith (fun j => X j ω) i) < exp (-u)} := by
      have : (fun ω => if (within {t | exp (-u) ≤ rel μ t} fun j => X j ω).card ≤ i then (1 : ℝ) else 0) =
          {ω | rel μ (ith (fun j => X j ω) i) < exp (-u)}.indicator fun _ => 1 := by
        funext ω; rw [count, indicator_apply]; rfl
      rw [this, integral_indicator (mc _), setIntegral_const, smul_eq_mul, mul_one]
    rw [l] at hm
    rw [hm, atMost]
    have hi := i.2
    rw [← Finset.sum_subset (Finset.range_mono (show (i : ℕ) + 1 ≤ n + 1 by omega)) fun k _ hk => by
      rw [ite_eq_right (by have := Finset.mem_range.not.1 hk; omega), mul_zero]]
    exact Finset.sum_congr rfl fun k hk => by rw [ite_eq_left (by have := Finset.mem_range.1 hk; omega), mul_one]
  -- no life is where the reliability is 0
  have zero : P {ω | rel μ (ith (fun j => X j ω) i) ≤ 0} = 0 := by
    have m0 : MeasurableSet {t | rel μ t ≤ 0} := measurableSet_le c.measurable measurable_const
    have h0 : μ {t | rel μ t ≤ 0} = 0 := by
      have := congrArg (fun ν : Measure ℝ => ν (Iic 0)) (rel_uniform hμ h.smooth)
      rw [Measure.map_apply c.measurable measurableSet_Iic, Measure.restrict_apply measurableSet_Iic] at this
      have e : Iic (0 : ℝ) ∩ Icc 0 1 = {0} := by
        ext t; simp only [mem_inter_iff, mem_Iic, mem_Icc, mem_singleton_iff]
        exact ⟨fun h => le_antisymm h.1 h.2.1, fun h => by rw [h]; norm_num⟩
      rw [e, Real.volume_singleton] at this; exact this
    refine measure_mono_null (t := ⋃ j, X j ⁻¹' {t | rel μ t ≤ 0}) (fun ω hω => mem_iUnion.2 ⟨Tuple.sort (fun j => X j ω) i, hω⟩) (measure_iUnion_null fun j => ?_)
    rw [← Measure.map_apply (h.measurable j) m0, h.law j, h0]
  have ne0 : ∀ ω, 0 ≤ hazard μ (ith (fun j => X j ω) i) := fun ω => neg_nonneg.2 (log_nonpos (rel_mem hμ _).1 (rel_mem hμ _).2)
  have mh : Measurable fun ω => hazard μ (ith (fun j => X j ω) i) := (measurable_log.comp mrel).neg
  have tail : ∀ u ∈ Ioi (0 : ℝ), P {ω | u < hazard μ (ith (fun j => X j ω) i)} = ENNReal.ofReal (atMost n i u) := fun u hu => by
    rw [← chance u hu, ofReal_measureReal]
    refine measure_congr ?_
    have : ∀ᵐ ω ∂P, ¬ rel μ (ith (fun j => X j ω) i) ≤ 0 := by rw [ae_iff]; simpa using zero
    filter_upwards [this] with ω hω
    show u < -log _ ↔ _ < exp (-u)
    rw [lt_neg, log_lt_iff_lt_exp (not_le.1 hω)]
  have int : ∀ l ∈ Finset.range ((i : ℕ) + 1), IntegrableOn (fun u => binom n (1 - exp (-u)) l) (Ioi 0) := fun l hl =>
    (integral_binom n l (by have := Finset.mem_range.1 hl; have := i.2; omega)).1
  have intA : IntegrableOn (atMost n i) (Ioi 0) := integrable_finsetSum _ int
  rw [integral_eq_lintegral_of_nonneg_ae (Eventually.of_forall ne0) mh.aestronglyMeasurable, lintegral_eq_lintegral_meas_lt P (Eventually.of_forall ne0) mh.aemeasurable,
    setLIntegral_congr_fun measurableSet_Ioi tail,
    ← ofReal_integral_eq_lintegral_ofReal intA ((ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun u hu => Finset.sum_nonneg fun k _ => binom_nonneg' (le_of_lt hu))),
    ENNReal.toReal_ofReal (setIntegral_nonneg measurableSet_Ioi fun u hu => atMost_nonneg (le_of_lt hu))]
  show ∫ u in Ioi (0 : ℝ), ∑ k ∈ Finset.range ((i : ℕ) + 1), binom n (1 - exp (-u)) k = _
  rw [integral_finsetSum _ int]
  exact Finset.sum_congr rfl fun l hl => (integral_binom n l (by have := Finset.mem_range.1 hl; have := i.2; omega)).2

/-! ## The estimate -/

/-- The rows: every unit watched from the start and followed to its failure. -/
def rowsOf (x : Fin n → ℝ) : Fin n → Watched := fun j => ⟨⊥, x j, true, 1⟩

lemma deaths_ith {x : Fin n → ℝ} (hx : Function.Injective x) (k : Fin n) : deaths (rowsOf x) (ith x k) = 1 := by
  classical
  rw [deaths, Finset.sum_eq_single (Tuple.sort x k)]
  · simp [rowsOf, ith]
  · intro j _ hj; exact ite_eq_right fun h' => hj (hx h'.2)
  · intro h'; exact absurd (Finset.mem_univ _) h'

lemma atRisk_ith {x : Fin n → ℝ} (hx : Function.Injective x) (k : Fin n) : atRisk (rowsOf x) (ith x k) = n - k := by
  classical
  have mono : StrictMono (ith x) := (Tuple.monotone_sort x).strictMono_of_injective (hx.comp (Tuple.sort x).injective)
  rw [atRisk, ← Equiv.sum_comp (Tuple.sort x)]
  have : ∀ l, (if (rowsOf x (Tuple.sort x l)).entry < ((ith x k : ℝ) : WithBot ℝ) ∧ ith x k ≤ (rowsOf x (Tuple.sort x l)).age then (rowsOf x (Tuple.sort x l)).n else 0) =
      if k ≤ l then 1 else 0 := fun l => by
    have h1 : ith x k ≤ (rowsOf x (Tuple.sort x l)).age ↔ k ≤ l := mono.le_iff_le
    by_cases hkl : k ≤ l
    · rw [ite_eq_left ⟨WithBot.bot_lt_coe _, h1.2 hkl⟩, ite_eq_left hkl]; rfl
    · rw [ite_eq_right fun h' => hkl (h1.1 h'.2), ite_eq_right hkl]
  rw [Finset.sum_congr rfl fun l _ => this l, Finset.sum_ite, Finset.sum_const, Finset.sum_const_zero, add_zero, nsmul_eq_mul, mul_one]
  have : (Finset.univ.filter fun l => k ≤ l) = Finset.Ici k := by ext l; simp
  rw [this, Fin.card_Ici, Nat.cast_sub k.2.le]

/-- With all ages different, Nelson and Aalen's estimate at the `i`-th failure is `1 / n + 1 / (n - 1) + ... + 1 / (n - i)`. -/
lemma nelson_aalen_ith {x : Fin n → ℝ} (hx : Function.Injective x) (i : Fin n) :
    stepHazard (rowsOf x) (kmShare (rowsOf x)) (ith x i) = ∑ l ∈ Finset.range (i + 1), 1 / ((n : ℝ) - l) := by
  classical
  have mono : StrictMono (ith x) := (Tuple.monotone_sort x).strictMono_of_injective (hx.comp (Tuple.sort x).injective)
  have e : (failTimes (rowsOf x)).filter (· ≤ ith x i) = (Finset.Iic i).image (ith x) := by
    ext t
    simp only [Finset.mem_filter, Finset.mem_image, Finset.mem_Iic]
    constructor
    · rintro ⟨ht, hti⟩
      obtain ⟨j, rfl⟩ : ∃ j, x j = t := by simpa [failTimes, rowsOf] using ht
      exact ⟨(Tuple.sort x).symm j, by rw [← mono.le_iff_le]; simpa [ith] using hti, by simp [ith]⟩
    · rintro ⟨k, hk, rfl⟩
      exact ⟨by simp [failTimes, rowsOf, ith], mono.monotone hk⟩
  rw [stepHazard, e, Finset.sum_image fun a _ b _ h => mono.injective h]
  have : ∀ k ∈ Finset.Iic i, kmShare (rowsOf x) (ith x k) = 1 / ((n : ℝ) - (k : ℕ)) := fun k _ => by rw [kmShare, deaths_ith hx, atRisk_ith hx]
  rw [Finset.sum_congr rfl this]
  refine Finset.sum_bij (fun (k : Fin n) _ => (k : ℕ)) (fun k hk => ?_) (fun a _ b _ h => Fin.ext h) (fun l hl => ?_) fun _ _ => rfl
  · have : k ≤ i := Finset.mem_Iic.1 hk; have : (k : ℕ) ≤ i := this; exact Finset.mem_range.2 (by omega)
  · have := Finset.mem_range.1 hl; have := i.2
    exact ⟨⟨l, by omega⟩, Finset.mem_Iic.2 (show l ≤ (i : ℕ) by omega), rfl⟩

/-- Two of the lives are the same with the chance 0. -/
lemma ae_injective (h : Lives P μ X) : ∀ᵐ ω ∂P, Function.Injective fun j => X j ω := by
  have hP := h.prob; have hμ := h.law_prob
  have two : ∀ a b, a ≠ b → ∀ᵐ ω ∂P, X a ω ≠ X b ω := fun a b hab => by
    have hj := (indepFun_iff_map_prod_eq_prod_map_map (h.measurable a).aemeasurable (h.measurable b).aemeasurable).1 (h.indep.indepFun hab)
    rw [h.law, h.law] at hj
    have md : MeasurableSet {q : ℝ × ℝ | q.1 = q.2} := measurableSet_eq_fun measurable_fst measurable_snd
    have z : (μ.prod μ) {q : ℝ × ℝ | q.1 = q.2} = 0 := by
      rw [Measure.prod_apply md]
      have : ∀ x, μ (Prod.mk x ⁻¹' {q : ℝ × ℝ | q.1 = q.2}) = 0 := fun x => by
        have : Prod.mk x ⁻¹' {q : ℝ × ℝ | q.1 = q.2} = {x} := by ext y; simp [eq_comm]
        rw [this]; exact h.smooth x
      rw [lintegral_congr this, lintegral_zero]
    rw [← hj, Measure.map_apply ((h.measurable a).prodMk (h.measurable b)) md] at z
    rw [ae_iff]; simpa using z
  have all : ∀ᵐ ω ∂P, ∀ a b, a ≠ b → X a ω ≠ X b ω := ae_all_iff.2 fun a => ae_all_iff.2 fun b => by
    by_cases hab : a = b
    · exact Eventually.of_forall fun _ h' => absurd hab h'
    · filter_upwards [two a b hab] with ω hω _ using hω
  filter_upwards [all] with ω hω a b hab
  by_contra hne; exact hω a b hne hab

/-- **Theorem 38** of nonparametric.rst. Let independent lives have the same continuous distribution, and be followed to their
failures. Then with the chance 1 Nelson and Aalen's estimate at the `i`-th failure is the mean of the cumulative hazard at the `i`-th
failure, and both are `1 / n + 1 / (n - 1) + ... `, with as many terms as failures. -/
theorem nelson_aalen_followed (h : Lives P μ X) (i : Fin n) :
    (∀ᵐ ω ∂P, stepHazard (rowsOf fun j => X j ω) (kmShare (rowsOf fun j => X j ω)) (ith (fun j => X j ω) i) = ∫ ω', hazard μ (ith (fun j => X j ω') i) ∂P) ∧
      ∫ ω, hazard μ (ith (fun j => X j ω) i) ∂P = ∑ l ∈ Finset.range (i + 1), 1 / ((n : ℝ) - l) := by
  refine ⟨?_, mean_hazard_ith h i⟩
  filter_upwards [ae_injective h] with ω hω
  rw [nelson_aalen_ith hω, mean_hazard_ith h i]

#print axioms nelson_aalen_followed

end Surpyval.NonparametricFollowed
